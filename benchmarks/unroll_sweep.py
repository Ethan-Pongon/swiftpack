import os
import csv
import time
import matplotlib
matplotlib.use("Agg")  # save plots to files without opening a window
import matplotlib.pyplot as plt
from numba import njit, prange
import numba
import numpy as np

FUSED_THREADS = 11  # best thread count for the fused loops (Baseline 8 sweep)
numba.set_num_threads(FUSED_THREADS)

# atax computes y = A^T * (A * x)
# Sweep of the unroll-and-jam factor U (rows processed together) for Baseline 10,
# the first parallel fused function that uses unroll-and-jam with row blocking

# ---------------------------------------------------------
# Baseline 10: Parallel fused (private copies) + unroll-and-jam (U rows at a time) + row blocking
# ---------------------------------------------------------
# Notes:
# - Uses Baseline 10 rather than Baseline 9, because Baseline 9 is single-threaded and the
#   sweep should run at the fused loops' best thread count (11)
# - Each factor needs its own hand-unrolled code (U separate sums t0..t{U-1}), so
#   make_atax_10 writes that code as text and compiles it. For U = 5 the generated code
#   matches Baseline 10 in the main file, apart from one variable name
# - Every factor runs with a block size of exactly 10 rows (best result from the block size
#   sweep). A block must split evenly into groups of U rows, or the leftover rows in every
#   block run one at a time, so only the factors that divide 10 are tested: 1, 2, 5 and 10
# - Each thread's row count is rounded up to a multiple of U, so its rows split evenly into
#   groups of U
# - The generated code for every U is saved to testing_output so it can be checked

BS = 10  # rows per block (best result from the block size sweep)
UNROLL_FACTORS = [1, 2, 5, 10]  # the factors that divide BS evenly

def block_size_for(U):
    assert BS % U == 0, "U must divide the block size evenly"
    return BS

def row(m):
    return "i" if m == 0 else f"i + {m}"

def slot(m):
    return "k" if m == 0 else f"k + {m}"

def make_atax_10_source(U, bs):
    name = f"atax_parallel_fused_unroll{U}_10"
    s = []
    s.append(f"def {name}(M, N, A, x, y, tmp):")
    s.append(f"    bs = {bs}  # rows per block (multiple of {U})")
    s.append(f"    nt = numba.get_num_threads()")
    s.append(f"    rows_per = ((M + nt - 1) // nt + {U - 1}) // {U} * {U}  # rows per thread, rounded up to a multiple of {U}")
    s.append(f"    y_priv = np.zeros((nt, N))  # each row is dedicated space for a single thread to write to")
    s.append(f"    for t_id in prange(nt):")
    s.append(f"        i0 = t_id * rows_per")
    s.append(f"        i1 = min(i0 + rows_per, M)")
    s.append(f"        t_blk = np.empty(bs)  # dot products for the current block of rows")
    s.append(f"        for r0 in range(i0, i1, bs):")
    s.append(f"            r1 = min(r0 + bs, i1)")
    s.append(f"            nr = r1 - r0")
    s.append(f"            rU = r0 + nr - nr % {U}  # end of the groups of {U} rows in this block")
    s.append(f"            # tmp phase for this block of rows, {U} rows at a time")
    s.append(f"            for i in range(r0, rU, {U}):")
    for m in range(U):
        s.append(f"                t{m} = 0.0")
    s.append(f"                for j in range(N):")
    s.append(f"                    xj = x[j]  # loaded once, used by all {U} rows")
    for m in range(U):
        s.append(f"                    t{m} += A[{row(m)}, j] * xj")
    s.append(f"                k = i - r0")
    for m in range(U):
        s.append(f"                t_blk[{slot(m)}] = t{m}")
    s.append(f"            for i in range(rU, r1):  # leftover rows in this block")
    s.append(f"                t = 0.0")
    s.append(f"                for j in range(N):")
    s.append(f"                    t += A[i, j] * x[j]")
    s.append(f"                t_blk[i - r0] = t")
    s.append(f"            # y phase for the same rows, re-read from cache, {U} rows at a time")
    s.append(f"            for i in range(r0, rU, {U}):")
    s.append(f"                k = i - r0")
    for m in range(U):
        s.append(f"                t{m} = t_blk[{slot(m)}]")
    s.append(f"                for j in range(N):")
    s.append(f"                    # one load and store of y_priv[t_id, j] covers all {U} rows")
    terms = " + ".join(f"A[{row(m)}, j] * t{m}" for m in range(U))
    s.append(f"                    y_priv[t_id, j] += {terms}")
    s.append(f"            for i in range(rU, r1):")
    s.append(f"                t = t_blk[i - r0]")
    s.append(f"                for j in range(N):")
    s.append(f"                    y_priv[t_id, j] += A[i, j] * t")
    s.append(f"    # combine the private copies")
    s.append(f"    for j in range(N):")
    s.append(f"        s = 0.0")
    s.append(f"        for t_id in range(nt):")
    s.append(f"            s += y_priv[t_id, j]")
    s.append(f"        y[j] = s")
    return name, "\n".join(s) + "\n"

def make_atax_10(U, bs):
    name, src = make_atax_10_source(U, bs)
    namespace = {"numba": numba, "np": np, "prange": prange}
    exec(src, namespace)
    return njit(parallel=True, fastmath=True)(namespace[name]), src

# ---------------------------------------------------------
# Execution & Benchmarking Routine
# ---------------------------------------------------------
def run_sweep(M_input, N_input):
    M = M_input
    N = N_input
    np.random.seed(42)
    A = np.random.randn(M, N) # M x N
    x = np.random.randn(N) # length N

    # Compute ground truth reference solution for correctness verification
    y_expected = A.T @ (A @ x)
    total_flops = 4.0 * M * N

    def measure(fn, warmup=True, reps=9):
        y = np.zeros(N)
        tmp = np.zeros(M)
        if warmup:
            fn(M, N, A, x, y, tmp)

        # Correctness check against reference vector y_expected
        y.fill(0.0)
        tmp.fill(0.0)
        fn(M, N, A, x, y, tmp)
        is_correct = np.allclose(y, y_expected, rtol=1e-5, atol=1e-5)

        start = time.perf_counter()
        for _ in range(reps):
            y.fill(0.0)
            tmp.fill(0.0)
            fn(M, N, A, x, y, tmp)
        elapsed = (time.perf_counter() - start) / reps
        gflops = (total_flops / elapsed) / 1e9

        return gflops, elapsed, is_correct

    results = []
    sources = []
    for U in UNROLL_FACTORS:
        bs = block_size_for(U)
        fn, src = make_atax_10(U, bs)
        sources.append(src)
        gflops, elapsed, is_correct = measure(fn)
        results.append((U, bs, gflops, elapsed, is_correct))
        print(f"  U = {U:<3} bs = {bs:<3} {gflops:8.3f} GFLOP/s  {'PASS' if is_correct else 'FAIL'}")

    return results, sources

# ---------------------------------------------------------
# Formatting and Output Execution
# ---------------------------------------------------------
if __name__ == "__main__":
    M_input, N_input = 4096, 4096

    # testing_output folder next to this script, created if it doesn't exist
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "testing_output")
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")  # so repeated runs don't overwrite each other
    base = os.path.join(out_dir, f"unroll_sweep_10_{stamp}")

    threads = numba.get_num_threads()
    print(f"\nSweeping the unroll-and-jam factor for Baseline 10 ({threads} threads), "
          f"matrix size {M_input}x{N_input}...\n")
    sweep_data, sources = run_sweep(M_input, N_input)

    # best = fastest correct result
    correct = [r for r in sweep_data if r[4]]
    best = max(correct, key=lambda r: r[2]) if correct else None

    # Table
    header = (f"| {'U (rows together)':<18} | {'bs':<4} | {'GFLOP/s':<10} | {'Time (ms)':<10} | "
              f"{'vs U=1':<8} | {'Correct':<8} |")
    divider = "-" * len(header)
    lines = [f"Baseline 10 unroll-and-jam factor sweep, M={M_input}, N={N_input}, {threads} threads",
             divider, header, divider]
    u1_elapsed = next((r[3] for r in sweep_data if r[0] == 1), None)
    for U, bs, gflops, elapsed, is_correct in sweep_data:
        vs = f"{u1_elapsed / elapsed:.2f}x" if u1_elapsed else "-"
        status = "PASS" if is_correct else "FAIL"
        mark = " <- best" if best is not None and U == best[0] else ""
        lines.append(f"| {U:<18} | {bs:<4} | {gflops:10.3f} | {elapsed * 1e3:10.3f} | "
                     f"{vs:>8} | {status:<8} |{mark}")
    lines.append(divider)
    if best is not None:
        lines.append(f"Best unroll-and-jam factor = {best[0]} (bs = {best[1]}, {best[2]:.3f} GFLOP/s)")
    table = "\n".join(lines)
    print("\n" + table)

    with open(base + ".txt", "w") as f:
        f.write(table + "\n")

    with open(base + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["unroll_factor", "bs", "gflops", "elapsed_s", "correct", "threads", "M", "N"])
        for U, bs, gflops, elapsed, is_correct in sweep_data:
            w.writerow([U, bs, gflops, elapsed, is_correct, threads, M_input, N_input])

    # the exact code that was timed for each factor
    with open(base + "_generated_code.py", "w") as f:
        f.write("# Code generated and timed by unroll_sweep.py, one function per unroll-and-jam factor\n\n")
        f.write("\n\n".join(sources))

    # Plot
    u_vals = [r[0] for r in sweep_data]
    gflops_vals = [r[2] for r in sweep_data]
    plt.figure(figsize=(10, 5))
    plt.plot(u_vals, gflops_vals, marker="o", color="navy")
    for U, g in zip(u_vals, gflops_vals):
        plt.text(U, g, f"{g:.2f}", ha="center", va="bottom", fontsize=8)
    if best is not None:
        plt.scatter([best[0]], [best[2]], s=120, facecolors="none", edgecolors="red",
                    label=f"best: U = {best[0]}")
        plt.legend()
    plt.xticks(u_vals)
    plt.xlabel("Unroll-and-jam factor U (rows processed together)")
    plt.ylabel("GFLOP/s (Higher is better)")
    plt.title(f"Baseline 10 unroll-and-jam factor sweep (M={M_input}, N={N_input}, {threads} threads)")
    plt.grid(True, ls="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(base + ".png", dpi=150)
    plt.close()

    print(f"\nSaved {base}.txt, .csv, .png and _generated_code.py")