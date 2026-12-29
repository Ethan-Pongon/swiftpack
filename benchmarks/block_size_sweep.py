import os
import csv
import time
import matplotlib
matplotlib.use("Agg")  # save plots to files without opening a window
import matplotlib.pyplot as plt
from numba import njit, prange
import numba
import numpy as np
numba.set_num_threads(11)  # same thread count as the main benchmark file

# atax computes y = A^T * (A * x)
# Sweep of bs (rows per block) for Baseline 8.5, the first non-split function with a block size

# ---------------------------------------------------------
# Baseline 8.5: Baseline 8 + 1D blocking (row blocks), with bs as a sweep parameter
# ---------------------------------------------------------
# Notes:
# - Same code as Baseline 8.5 in the main file; only bs changes
# - make_atax_8_5(bs) builds a separate compiled function for each bs. Numba treats bs
#   as a compile-time constant, so each version is compiled exactly as if bs were
#   written into the code (as it is in the main file)
# - bs = 1 is exactly Baseline 8
def make_atax_8_5(bs):
    @njit(parallel=True, fastmath=True)
    def atax_parallel_fused_blocked_8_5(M, N, A, x, y, tmp):
        nt = numba.get_num_threads()
        rows_per = (M + nt - 1) // nt  # divide rows across threads
        y_priv = np.zeros((nt, N))  # each row is dedicated space for a single thread to write to
        for t_id in prange(nt):
            i0 = t_id * rows_per
            i1 = min(i0 + rows_per, M)
            t_blk = np.empty(bs)  # dot products for the current block of rows
            for r0 in range(i0, i1, bs):
                r1 = min(r0 + bs, i1)
                # tmp phase for this block of rows
                for i in range(r0, r1):
                    t = 0.0
                    for j in range(N):
                        t += A[i, j] * x[j]
                    t_blk[i - r0] = t
                # y phase for the same rows, re-read from cache
                for i in range(r0, r1):
                    t = t_blk[i - r0]
                    for j in range(N):
                        y_priv[t_id, j] += A[i, j] * t
        # combine the private copies
        for j in range(N):
            s = 0.0
            for t_id in range(nt):
                s += y_priv[t_id, j]
            y[j] = s
    return atax_parallel_fused_blocked_8_5

# Block sizes to test (rows per block). Each row of A is N * 8 bytes (32 KB at N = 4096),
# so bs rows of A take bs * 32 KB of cache between the two passes
BLOCK_SIZES = [1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32, 48, 64]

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
    for bs in BLOCK_SIZES:
        fn = make_atax_8_5(bs)
        gflops, elapsed, is_correct = measure(fn)
        results.append((bs, gflops, elapsed, is_correct))
        print(f"  bs = {bs:<4} {gflops:8.3f} GFLOP/s  {'PASS' if is_correct else 'FAIL'}")

    return results

# ---------------------------------------------------------
# Formatting and Output Execution
# ---------------------------------------------------------
if __name__ == "__main__":
    M_input, N_input = 4096, 4096

    # testing_output folder next to this script, created if it doesn't exist
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "testing_output")
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")  # so repeated runs don't overwrite each other
    base = os.path.join(out_dir, f"block_size_sweep_8_5_{stamp}")

    threads = numba.get_num_threads()
    print(f"\nSweeping bs for Baseline 8.5, matrix size {M_input}x{N_input}, {threads} threads...\n")
    sweep_data = run_sweep(M_input, N_input)

    # best = fastest correct result
    correct = [r for r in sweep_data if r[3]]
    best = max(correct, key=lambda r: r[1]) if correct else None

    # Table
    header = f"| {'bs (rows per block)':<20} | {'GFLOP/s':<10} | {'Time (ms)':<10} | {'vs bs=1':<10} | {'Correct':<8} |"
    divider = "-" * len(header)
    lines = [f"Baseline 8.5 block size sweep, M={M_input}, N={N_input}, threads={threads}",
             divider, header, divider]
    bs1_elapsed = next((r[2] for r in sweep_data if r[0] == 1), None)
    for bs, gflops, elapsed, is_correct in sweep_data:
        vs = f"{bs1_elapsed / elapsed:.2f}x" if bs1_elapsed else "-"
        status = "PASS" if is_correct else "FAIL"
        mark = " <- best" if best is not None and bs == best[0] else ""
        lines.append(f"| {bs:<20} | {gflops:10.3f} | {elapsed * 1e3:10.3f} | {vs:>10} | {status:<8} |{mark}")
    lines.append(divider)
    if best is not None:
        lines.append(f"Best bs = {best[0]} ({best[1]:.3f} GFLOP/s)")
    table = "\n".join(lines)
    print("\n" + table)

    with open(base + ".txt", "w") as f:
        f.write(table + "\n")

    with open(base + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bs", "gflops", "elapsed_s", "correct", "threads", "M", "N"])
        for bs, gflops, elapsed, is_correct in sweep_data:
            w.writerow([bs, gflops, elapsed, is_correct, threads, M_input, N_input])

    # Plot
    bs_vals = [r[0] for r in sweep_data]
    gflops_vals = [r[1] for r in sweep_data]
    plt.figure(figsize=(10, 5))
    plt.plot(bs_vals, gflops_vals, marker="o", color="navy")
    for bs, g in zip(bs_vals, gflops_vals):
        plt.text(bs, g, f"{g:.2f}", ha="center", va="bottom", fontsize=8)
    if best is not None:
        plt.scatter([best[0]], [best[1]], s=120, facecolors="none", edgecolors="red",
                    label=f"best: bs = {best[0]}")
        plt.legend()
    plt.xscale("log", base=2)
    plt.xticks(bs_vals, [str(b) for b in bs_vals])
    plt.xlabel("bs (rows per block)")
    plt.ylabel("GFLOP/s (Higher is better)")
    plt.title(f"Baseline 8.5 block size sweep (M={M_input}, N={N_input}, {threads} threads)")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(base + ".png", dpi=150)
    plt.close()

    print(f"\nSaved {base}.txt, .csv and .png")