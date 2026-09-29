import time
import matplotlib.pyplot as plt
from numba import njit, prange
import numba
import numpy as np

# atax computes y = A^T * (A * x)

# ---------------------------------------------------------
# Baseline 0: Pure Python Naive Atax
# ---------------------------------------------------------
def atax_python_0(M, N, A, x, y, tmp):
    for i in range(M):
        for j in range(N): # 2 flops * M * N
            # A * x because x is j indexed meaning the sum for each row of each x value multiplied with each column value in the row
            tmp[i] = tmp[i] + A[i, j] * x[j] # 1 multiply + 1 add = 2 flops
        for j in range(N): # 2 flops * M * N
            # A^T * tmp because tmp is i indexed meaning the sum for each column of each tmp value multiplied with each row value in the column
            y[j] = y[j] + A[i, j] * tmp[i] # 1 multiply + 1 add = 2 flops

# ---------------------------------------------------------
# Baseline 1: Naive atax in Numba
# ---------------------------------------------------------
@njit
def atax_numba_1(M, N, A, x, y, tmp):
    for i in range(M):
        for j in range(N):
            tmp[i] = tmp[i] + A[i, j] * x[j]
        for j in range(N):
            y[j] = y[j] + A[i, j] * tmp[i]

# ---------------------------------------------------------
# Baseline 2: Loop Order Permutations
# ---------------------------------------------------------
# Notes:
# - Numpy arrays are stored in memory row by row by default
# - when we iterate over i in the inner loop then we are jumping to the next 
# row of A which can result in not having the next values from A already in 
# cache and evicting the values of A we do have from the cache before they are used
@njit
def atax_2_fused_ij(M, N, A, x, y, tmp):
    for i in range(M):
        for j in range(N):
            tmp[i] = tmp[i] + A[i, j] * x[j]
        for j in range(N):
            y[j] = y[j] + A[i, j] * tmp[i]
 
@njit
def atax_2_split_ij_ij(M, N, A, x, y, tmp):
    # tmp phase: rows of A
    for i in range(M):
        for j in range(N):
            tmp[i] = tmp[i] + A[i, j] * x[j]
    # y phase: rows of A
    for i in range(M):
        for j in range(N):
            y[j] = y[j] + A[i, j] * tmp[i]
 
@njit
def atax_2_split_ij_ji(M, N, A, x, y, tmp):
    # tmp phase: rows of A
    for i in range(M):
        for j in range(N):
            tmp[i] = tmp[i] + A[i, j] * x[j]
    # y phase: columns of A
    for j in range(N):
        for i in range(M):
            y[j] = y[j] + A[i, j] * tmp[i]
 
@njit
def atax_2_split_ji_ij(M, N, A, x, y, tmp):
    # tmp phase: columns of A
    for j in range(N):
        for i in range(M):
            tmp[i] = tmp[i] + A[i, j] * x[j]
    # y phase: rows of A
    for i in range(M):
        for j in range(N):
            y[j] = y[j] + A[i, j] * tmp[i]
 
@njit
def atax_2_split_ji_ji(M, N, A, x, y, tmp):
    # tmp phase: columns of A
    for j in range(N):
        for i in range(M):
            tmp[i] = tmp[i] + A[i, j] * x[j]
    # y phase: columns of A
    for j in range(N):
        for i in range(M):
            y[j] = y[j] + A[i, j] * tmp[i]

# ---------------------------------------------------------
# Baseline 3: Optimization Flags for Backend (fused loop and split loop)
# ---------------------------------------------------------
@njit(fastmath=True)
def atax_fused_opt_flags_3(M, N, A, x, y, tmp):
    for i in range(M):
        for j in range(N):
            tmp[i] = tmp[i] + A[i, j] * x[j]
        for j in range(N):
            y[j] = y[j] + A[i, j] * tmp[i]

@njit(fastmath=True)
def atax_split_ij_ji_opt_flags_3(M, N, A, x, y, tmp):
    # tmp phase: rows of A
    for i in range(M):
        for j in range(N):
            tmp[i] = tmp[i] + A[i, j] * x[j]
    # y phase: columns of A
    for j in range(N):
        for i in range(M):
            y[j] = y[j] + A[i, j] * tmp[i]

@njit(fastmath=True)
def atax_split_ij_ij_opt_flags_3(M, N, A, x, y, tmp):
    # tmp phase: rows of A
    for i in range(M):
        for j in range(N):
            tmp[i] = tmp[i] + A[i, j] * x[j]
    # y phase: rows of A
    for i in range(M):
        for j in range(N):
            y[j] = y[j] + A[i, j] * tmp[i]

# ---------------------------------------------------------
# Baseline 4: Parallel Loop Versions (simple)
# ---------------------------------------------------------
# Notes:
# - Cannot parallelize the fused loop without additional changes because updates to y will have a race condition
@njit(parallel=True, fastmath=True)
def atax_parallel_split_ij_ji_4(M, N, A, x, y, tmp):
    # tmp phase: rows of A
    for i in prange(M):
        for j in range(N):
            tmp[i] = tmp[i] + A[i, j] * x[j]
    # y phase: columns of A
    for j in prange(N):
        for i in range(M):
            y[j] = y[j] + A[i, j] * tmp[i]

@njit(parallel=True, fastmath=True)
def atax_parallel_split_ij_ij_4(M, N, A, x, y, tmp):
    # tmp phase: rows of A
    for i in prange(M):
        for j in range(N):
            tmp[i] = tmp[i] + A[i, j] * x[j]
    # y phase: rows of A
    for i in range(M):
        for j in prange(N):
            y[j] = y[j] + A[i, j] * tmp[i]

# ---------------------------------------------------------
# Baseline 5: Blocked (Tiled) Parallel Code
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def atax_parallel_split_blocked_5(M, N, A, x, y, tmp):
    # tmp step: parallel over rows, each thread owns tmp[i]
    for i in prange(M):
        for j in range(N):
            tmp[i] = tmp[i] + A[i, j] * x[j]
    # y step: each thread owns a block of columns y[j0:j1]
    bs = 64
    num_blocks = (N + bs - 1) // bs
    for b in prange(num_blocks):
        j0 = b * bs
        j1 = min(j0 + bs, N)
        for i in range(M):
            for j in range(j0, j1):
                y[j] = y[j] + A[i, j] * tmp[i]

# ---------------------------------------------------------
# Baseline 6: Accumulate data in local variables
# ---------------------------------------------------------
@njit(fastmath=True)
def atax_fused_local_6(M, N, A, x, y, tmp):
    for i in range(M):
        t = 0.0
        for j in range(N):
            t += A[i, j] * x[j]
        tmp[i] = t
        for j in range(N):
            y[j] = y[j] + A[i, j] * t

@njit(fastmath=True)
def atax_split_ij_ij_local_6(M, N, A, x, y, tmp):
    # tmp phase: rows of A, sum kept in a local variable
    for i in range(M):
        t = 0.0
        for j in range(N):
            t += A[i, j] * x[j]
        tmp[i] = t
    # y phase: rows of A, tmp[i] loaded once per row
    for i in range(M):
        ti = tmp[i]
        for j in range(N):
            y[j] = y[j] + A[i, j] * ti

@njit(parallel=True, fastmath=True)
def atax_parallel_split_ij_ji_local_6(M, N, A, x, y, tmp):
    # tmp phase: rows of A, sum kept in a local variable
    for i in prange(M):
        t = 0.0
        for j in range(N):
            t += A[i, j] * x[j]
        tmp[i] = t
    # y phase: columns of A, sum kept in a local variable
    for j in prange(N):
        s = 0.0
        for i in range(M):
            s += A[i, j] * tmp[i]
        y[j] = s

# ---------------------------------------------------------
# Baseline 7: Use np.dot
# ---------------------------------------------------------
@njit(fastmath=True)
def atax_fused_np_dot_7(M, N, A, x, y, tmp):
    for i in range(M):
        t = np.dot(A[i, :], x) # row i of A dotted with x
        for j in range(N):
            y[j] = y[j] + A[i, j] * t

# ---------------------------------------------------------
# Baseline 8: parallelize fused loop
# ---------------------------------------------------------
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

# ---------------------------------------------------------
# Execution & Benchmarking Routine
# ---------------------------------------------------------
def run_benchmark(M_input, N_input):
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

    # Baseline functions list
    functions = [
        ("0_python_naive", atax_python_0),
        ("1_numba_naive", atax_numba_1),
        ("2_fused_ij", atax_2_fused_ij),
        ("2_split_ij_ij", atax_2_split_ij_ij),
        ("2_split_ij_ji", atax_2_split_ij_ji),
        ("2_split_ji_ij", atax_2_split_ji_ij),
        ("2_split_ji_ji", atax_2_split_ji_ji),
        ("3_fastmath_fused", atax_fused_opt_flags_3),
        ("3_fastmath_split_ij_ji", atax_split_ij_ji_opt_flags_3),
        ("3_fastmath_split_ij_ij", atax_split_ij_ij_opt_flags_3),
        ("4_simple_parallel_split_ij_ji", atax_parallel_split_ij_ji_4),
        ("4_simple_parallel_split_ij_ij", atax_parallel_split_ij_ij_4),
        ("5_blocked_parallel_split", atax_parallel_split_blocked_5),
        ("6_local_split_ij_ij", atax_split_ij_ij_local_6),
        ("6_local_fused", atax_fused_local_6),
        ("6_local_parallel_split_ij_ji", atax_parallel_split_ij_ji_local_6),
        ("7_np_dot_fused", atax_fused_np_dot_7),
        ("8_parallel_fused", atax_parallel_fused_private_8)
    ]

    for name, fn in functions:
        gflops, elapsed, is_correct = measure(fn)
        results.append((name, gflops, elapsed, is_correct))

    return results
    


# ---------------------------------------------------------
# Formatting and Output Execution
# ---------------------------------------------------------
if __name__ == "__main__":
    M_input = 1900
    N_input = 2100

    print(f"\nRunning atax Benchmarks for Matrix Size {M_input}x{N_input}...\n")
    benchmark_data = run_benchmark(M_input, N_input)

    py_elapsed = benchmark_data[0][2]  # Reference execution time for pure Python naive

    # Table Header Formatting
    header = f"| {'Baseline Implementation':<33} | {'GFLOP/s':<10} | {'Abs Speedup':<12} | {'Rel Speedup':<12} | {'Correct':<8} |"
    divider = "-" * len(header)

    print(divider)
    print(header)
    print(divider)

    prev_elapsed = None

    for name, gflops, elapsed, is_correct in benchmark_data:
        abs_speedup = py_elapsed / elapsed
        rel_speedup = (prev_elapsed / elapsed) if prev_elapsed is not None else 1.0
        status = "PASS" if is_correct else "FAIL"

        print(f"| {name:<33} | {gflops:10.3f} | {abs_speedup:12.2f}x | {rel_speedup:12.2f}x | {status:<8} |")
        prev_elapsed = elapsed

    print(divider)

    # Plotting Output
    names = [row[0] for row in benchmark_data]
    gflops_vals = [row[1] for row in benchmark_data]

    plt.figure(figsize=(16, 6))
    bars = plt.bar(names, gflops_vals, color="skyblue", edgecolor="navy")

    for bar in bars:
        yval = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            yval + (0.02 * max(gflops_vals)),
            f"{yval:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.ylabel("GFLOP/s (Higher is better)")
    plt.title(f"Atax Benchmark Performance (M={M_input},N={N_input})")
    plt.xticks(rotation=45, ha="right")
    plt.yscale("log")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    plt.show()