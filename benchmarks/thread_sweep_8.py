import os
import csv
import time
import matplotlib
matplotlib.use("Agg")  # save plots to files without opening a window
import matplotlib.pyplot as plt
from numba import njit, prange
import numba
import numpy as np

# atax computes y = A^T * (A * x)
# Sweep of the thread count for Baseline 8 (parallel fused loop: rows divided equally
# across threads up front, each thread with its own private copy of y)

# ---------------------------------------------------------
# Baseline 8: parallelize fused loop
# ---------------------------------------------------------
# Notes:
# - Same code as atax_parallel_fused_private_8 in the main file; only the thread count
#   set before each run changes
# - Rows are divided equally across threads up front (one chunk per thread), and each
#   thread writes only its own row of y_priv, so the number of private copies of y
#   grows with the thread count
MAX_THREADS = numba.config.NUMBA_NUM_THREADS  # most threads Numba can use on this machine

@njit(parallel=True, fastmath=True)
def atax_parallel_fused_private_8(M, N, A, x, y, tmp):
    nt = numba.get_num_threads()
    rows_per = (M + nt - 1) // nt # divide rows across threads
    y_priv = np.zeros((nt, N)) # each row is dedicated space for a single thread to write to
    for t_id in prange(nt):
        i0 = t_id * rows_per
        i1 = min(i0 + rows_per, M)
        for i in range(i0, i1): # a given thread works over its i0 to i1 range
            t = 0.0
            for j in range(N):
                t += A[i, j] * x[j]
            for j in range(N):
                y_priv[t_id, j] += A[i, j] * t # only save work to the row dedicated to the thread executing (t_id)
    # combine the private copies
    for j in range(N):
        s = 0.0
        for t_id in range(nt):
            s += y_priv[t_id, j]
        y[j] = s

# Thread counts to test: every count from 1 up to the number Numba can use on this machine
THREAD_COUNTS = list(range(1, MAX_THREADS + 1))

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
    old_threads = numba.get_num_threads()
    for threads in THREAD_COUNTS:
        numba.set_num_threads(threads)  # set before measuring, outside the timed loop
        gflops, elapsed, is_correct = measure(atax_parallel_fused_private_8)
        results.append((threads, gflops, elapsed, is_correct))
        print(f"  threads = {threads:<3} {gflops:8.3f} GFLOP/s  {'PASS' if is_correct else 'FAIL'}")
    numba.set_num_threads(old_threads)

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
    base = os.path.join(out_dir, f"thread_sweep_8_{stamp}")

    print(f"\nSweeping thread count for Baseline 8 (parallel fused), matrix size {M_input}x{N_input}, "
          f"1 to {MAX_THREADS} threads...\n")
    sweep_data = run_sweep(M_input, N_input)

    # best = fastest correct result
    correct = [r for r in sweep_data if r[3]]
    best = max(correct, key=lambda r: r[1]) if correct else None

    # Table
    header = f"| {'Threads':<8} | {'GFLOP/s':<10} | {'Time (ms)':<10} | {'vs 1 thread':<12} | {'Correct':<8} |"
    divider = "-" * len(header)
    lines = [f"Baseline 8 (parallel fused) thread count sweep, M={M_input}, N={N_input}",
             divider, header, divider]
    one_elapsed = sweep_data[0][2]
    for threads, gflops, elapsed, is_correct in sweep_data:
        status = "PASS" if is_correct else "FAIL"
        mark = " <- best" if best is not None and threads == best[0] else ""
        lines.append(f"| {threads:<8} | {gflops:10.3f} | {elapsed * 1e3:10.3f} | "
                     f"{one_elapsed / elapsed:11.2f}x | {status:<8} |{mark}")
    lines.append(divider)
    if best is not None:
        lines.append(f"Best thread count = {best[0]} ({best[1]:.3f} GFLOP/s)")
    table = "\n".join(lines)
    print("\n" + table)

    with open(base + ".txt", "w") as f:
        f.write(table + "\n")

    with open(base + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["threads", "gflops", "elapsed_s", "correct", "M", "N"])
        for threads, gflops, elapsed, is_correct in sweep_data:
            w.writerow([threads, gflops, elapsed, is_correct, M_input, N_input])

    # Plot
    t_vals = [r[0] for r in sweep_data]
    gflops_vals = [r[1] for r in sweep_data]
    plt.figure(figsize=(10, 5))
    plt.plot(t_vals, gflops_vals, marker="o", color="navy")
    for t, g in zip(t_vals, gflops_vals):
        plt.text(t, g, f"{g:.2f}", ha="center", va="bottom", fontsize=8)
    if best is not None:
        plt.scatter([best[0]], [best[1]], s=120, facecolors="none", edgecolors="red",
                    label=f"best: {best[0]} threads")
        plt.legend()
    plt.xticks(t_vals)
    plt.xlabel("Threads")
    plt.ylabel("GFLOP/s (Higher is better)")
    plt.title(f"Baseline 8 (parallel fused) thread count sweep (M={M_input}, N={N_input})")
    plt.grid(True, ls="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(base + ".png", dpi=150)
    plt.close()

    print(f"\nSaved {base}.txt, .csv and .png")