import time
import matplotlib.pyplot as plt
from numba import njit, prange
import numba
import numpy as np
from scipy.linalg.blas import dgemv
# Thread counts from the thread count sweeps (my CPU has 6 performance cores);
# each parallel baseline's entry in the benchmark list sets the count it runs with
SPLIT_THREADS = 5   # split loops: best in the Baseline 4 sweep
FUSED_THREADS = 11  # fused loops: best in the Baseline 8 sweep
POOL_THREADS = 8    # work pool (Baseline 21)
numba.set_num_threads(SPLIT_THREADS)  # default for anything not given a count in the list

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
    bs = 256 # 256 > 128 > 64 > 32
    num_blocks = (N + bs - 1) // bs
    for b in prange(num_blocks):
        j0 = b * bs
        j1 = min(j0 + bs, N)
        for i in range(M):
            for j in range(j0, j1):
                y[j] = y[j] + A[i, j] * tmp[i]

@njit(fastmath=True)
def atax_split_blocked_5(M, N, A, x, y, tmp):
    # tmp step: rows of A
    for i in range(M):
        for j in range(N):
            tmp[i] = tmp[i] + A[i, j] * x[j]
    # y step: blocked over columns; each block of columns y[j0:j1] is walked row by row
    bs = 256 # 256 > 64 > 128 > 32
    for j0 in range(0, N, bs):
        j1 = min(j0 + bs, N)
        for i in range(M):
            for j in range(j0, j1):
                y[j] = y[j] + A[i, j] * tmp[i]

# ---------------------------------------------------------
# Baseline 6: Accumulate data in local variables
# ---------------------------------------------------------
# Notes:
# - Sums are kept in local variables instead of array elements
# - The split ij_ij versions keep Baseline 5's blocking of the y phase:
#   each block of columns y[j0:j1] is walked row by row, so reads of A stay along rows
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
def atax_split_ij_ij_blocked_local_6(M, N, A, x, y, tmp):
    # tmp phase: rows of A, sum kept in a local variable
    for i in range(M):
        t = 0.0
        for j in range(N):
            t += A[i, j] * x[j]
        tmp[i] = t
    # y phase: blocked over columns as in Baseline 5; tmp[i] loaded once per row
    bs = 64
    for j0 in range(0, N, bs):
        j1 = min(j0 + bs, N)
        for i in range(M):
            ti = tmp[i]
            for j in range(j0, j1):
                y[j] = y[j] + A[i, j] * ti

@njit(parallel=True, fastmath=True)
def atax_parallel_split_ij_ij_blocked_local_6(M, N, A, x, y, tmp):
    # tmp phase: parallel over rows, each thread owns tmp[i], sum kept in a local variable
    for i in prange(M):
        t = 0.0
        for j in range(N):
            t += A[i, j] * x[j]
        tmp[i] = t
    # y phase: blocked as in Baseline 5; each thread owns a block of columns y[j0:j1]
    # (race-free) and walks it row by row; tmp[i] loaded once per row
    bs = 64
    num_blocks = (N + bs - 1) // bs
    for b in prange(num_blocks):
        j0 = b * bs
        j1 = min(j0 + bs, N)
        for i in range(M):
            ti = tmp[i]
            for j in range(j0, j1):
                y[j] = y[j] + A[i, j] * ti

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
# Baseline 8.5: Baseline 8 + 1D blocking (row blocks)
# ---------------------------------------------------------
# Notes:
# - Same as Baseline 8 (parallel fused, private copies of y), but each thread works
#   through its rows in blocks of bs rows: first all their dot products, then all
#   their y updates
# - Only the rows can be blocked: each tmp[i] needs its whole row before its y update
# - bs = 1 is exactly Baseline 8; larger blocks must stay in cache between the two passes
@njit(parallel=True, fastmath=True)
def atax_parallel_fused_blocked_8_5(M, N, A, x, y, tmp):
    bs = 10  # rows per block, best value found by the block size sweep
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

# ---------------------------------------------------------
# Baseline 9: Unroll-and-jam the row loop (5 rows at a time) + row blocking from Baseline 8.5
# ---------------------------------------------------------
# Notes:
# - Unroll the outer i loop by 5, then "jam" the 5 copies of each inner j loop into one
# - Each x[j] is loaded once and used for 5 rows in the tmp phase
# - Each y[j] is loaded and stored once per 5 rows instead of once per row
# - The 5 row sums are independent, so they also act as 5 separate accumulator chains
# - Row blocking (Baseline 8.5): rows are processed in blocks of bs rows, first all their
#   dot products, then all their y updates (bs must be a multiple of 5)
@njit(fastmath=True)
def atax_fused_unroll5_9(M, N, A, x, y, tmp):
    bs = 10  # rows per block (multiple of 5)
    for r0 in range(0, M, bs):
        r1 = min(r0 + bs, M)
        nr = r1 - r0
        r5 = r0 + nr - nr % 5  # end of the groups of 5 rows in this block
        # tmp phase for this block of rows, 5 rows at a time
        for i in range(r0, r5, 5):
            t0 = 0.0
            t1 = 0.0
            t2 = 0.0
            t3 = 0.0
            t4 = 0.0
            for j in range(N):
                xj = x[j]  # loaded once, used by all 5 rows
                t0 += A[i, j] * xj
                t1 += A[i + 1, j] * xj
                t2 += A[i + 2, j] * xj
                t3 += A[i + 3, j] * xj
                t4 += A[i + 4, j] * xj
            tmp[i] = t0
            tmp[i + 1] = t1
            tmp[i + 2] = t2
            tmp[i + 3] = t3
            tmp[i + 4] = t4
        for i in range(r5, r1):  # leftover rows in this block
            t = 0.0
            for j in range(N):
                t += A[i, j] * x[j]
            tmp[i] = t
        # y phase for the same rows, re-read from cache, 5 rows at a time
        for i in range(r0, r5, 5):
            t0 = tmp[i]
            t1 = tmp[i + 1]
            t2 = tmp[i + 2]
            t3 = tmp[i + 3]
            t4 = tmp[i + 4]
            for j in range(N):
                # one load and store of y[j] covers all 5 rows
                y[j] = y[j] + A[i, j] * t0 + A[i + 1, j] * t1 \
                            + A[i + 2, j] * t2 + A[i + 3, j] * t3 \
                            + A[i + 4, j] * t4
        for i in range(r5, r1):
            t = tmp[i]
            for j in range(N):
                y[j] = y[j] + A[i, j] * t

# ---------------------------------------------------------
# Baseline 10: Parallel fused (private copies) + unroll-and-jam + row blocking
# ---------------------------------------------------------
# Notes:
# - Rows are split across threads as in Baseline 8; each thread writes only its own row of y_priv
# - Inside each thread, rows are processed in blocks of bs rows as in Baseline 8.5,
#   5 rows at a time as in Baseline 9 (bs must be a multiple of 5)
# - Each thread's row count is rounded up to a multiple of 5, so its rows split evenly into
#   groups of 5 (with 11 threads and M = 4096, an even split gives 373 rows per thread, which
#   would leave 3 rows per thread to run one at a time). 4096 is not a multiple of 5, so the
#   last thread still has 1 leftover row
# - tmp not stored: only y is checked, and the dot products are kept in t_blk (same as Baseline 8.5)
@njit(parallel=True, fastmath=True)
def atax_parallel_fused_unroll5_10(M, N, A, x, y, tmp):
    bs = 10  # rows per block (multiple of 5)
    nt = numba.get_num_threads()
    rows_per = ((M + nt - 1) // nt + 4) // 5 * 5  # rows per thread, rounded up to a multiple of 5
    y_priv = np.zeros((nt, N))  # each row is dedicated space for a single thread to write to
    for t_id in prange(nt):
        i0 = t_id * rows_per
        i1 = min(i0 + rows_per, M)
        t_blk = np.empty(bs)  # dot products for the current block of rows
        for r0 in range(i0, i1, bs):
            r1 = min(r0 + bs, i1)
            nr = r1 - r0
            r5 = r0 + nr - nr % 5  # end of the groups of 5 rows in this block
            # tmp phase for this block of rows, 5 rows at a time
            for i in range(r0, r5, 5):
                t0 = 0.0
                t1 = 0.0
                t2 = 0.0
                t3 = 0.0
                t4 = 0.0
                for j in range(N):
                    xj = x[j]  # loaded once, used by all 5 rows
                    t0 += A[i, j] * xj
                    t1 += A[i + 1, j] * xj
                    t2 += A[i + 2, j] * xj
                    t3 += A[i + 3, j] * xj
                    t4 += A[i + 4, j] * xj
                k = i - r0
                t_blk[k] = t0
                t_blk[k + 1] = t1
                t_blk[k + 2] = t2
                t_blk[k + 3] = t3
                t_blk[k + 4] = t4
            for i in range(r5, r1):  # leftover rows in this block
                t = 0.0
                for j in range(N):
                    t += A[i, j] * x[j]
                t_blk[i - r0] = t
            # y phase for the same rows, re-read from cache, 5 rows at a time
            for i in range(r0, r5, 5):
                k = i - r0
                t0 = t_blk[k]
                t1 = t_blk[k + 1]
                t2 = t_blk[k + 2]
                t3 = t_blk[k + 3]
                t4 = t_blk[k + 4]
                for j in range(N):
                    # one load and store of y_priv[t_id, j] covers all 5 rows
                    y_priv[t_id, j] += A[i, j] * t0 + A[i + 1, j] * t1 \
                                     + A[i + 2, j] * t2 + A[i + 3, j] * t3 \
                                     + A[i + 4, j] * t4
            for i in range(r5, r1):
                t = t_blk[i - r0]
                for j in range(N):
                    y_priv[t_id, j] += A[i, j] * t
    # combine the private copies
    for j in range(N):
        s = 0.0
        for t_id in range(nt):
            s += y_priv[t_id, j]
        y[j] = s

# ---------------------------------------------------------
# Baseline 11: Direct BLAS dgemv calls (via SciPy)
# ---------------------------------------------------------
# Notes:
# - Calls the BLAS library's dgemv routine directly (Accelerate on Mac)
def atax_blas_dgemv_11(M, N, A, x, y, tmp):
    At = A.T  # Fortran-ordered view of A, no copy
    dgemv(1.0, At, x, beta=0.0, y=tmp, trans=1, overwrite_y=1)  # tmp = (A^T)^T x = A x
    dgemv(1.0, At, tmp, beta=0.0, y=y, trans=0, overwrite_y=1)  # y = A^T tmp

# ---------------------------------------------------------
# Baseline 12: Baseline 10 + each thread zeroes its own row of y_priv
# ---------------------------------------------------------
# Notes:
# - np.empty allocates y_priv without zeroing it
# - Each thread zeroes only its own row, in parallel, right before using it
# - Keeps Baseline 10's row blocking and 5-row unroll-and-jam
@njit(parallel=True, fastmath=True)
def atax_parallel_fused_unroll5_12(M, N, A, x, y, tmp):
    bs = 10  # rows per block (multiple of 5)
    nt = numba.get_num_threads()
    rows_per = ((M + nt - 1) // nt + 4) // 5 * 5  # rows per thread, rounded up to a multiple of 5
    y_priv = np.empty((nt, N))  # allocated, not zeroed
    for t_id in prange(nt):
        y_priv[t_id, :] = 0.0  # each thread zeroes its own row
        i0 = t_id * rows_per
        i1 = min(i0 + rows_per, M)
        t_blk = np.empty(bs)  # dot products for the current block of rows
        for r0 in range(i0, i1, bs):
            r1 = min(r0 + bs, i1)
            nr = r1 - r0
            r5 = r0 + nr - nr % 5  # end of the groups of 5 rows in this block
            # tmp phase for this block of rows, 5 rows at a time
            for i in range(r0, r5, 5):
                t0 = 0.0
                t1 = 0.0
                t2 = 0.0
                t3 = 0.0
                t4 = 0.0
                for j in range(N):
                    xj = x[j]  # loaded once, used by all 5 rows
                    t0 += A[i, j] * xj
                    t1 += A[i + 1, j] * xj
                    t2 += A[i + 2, j] * xj
                    t3 += A[i + 3, j] * xj
                    t4 += A[i + 4, j] * xj
                k = i - r0
                t_blk[k] = t0
                t_blk[k + 1] = t1
                t_blk[k + 2] = t2
                t_blk[k + 3] = t3
                t_blk[k + 4] = t4
            for i in range(r5, r1):  # leftover rows in this block
                t = 0.0
                for j in range(N):
                    t += A[i, j] * x[j]
                t_blk[i - r0] = t
            # y phase for the same rows, re-read from cache, 5 rows at a time
            for i in range(r0, r5, 5):
                k = i - r0
                t0 = t_blk[k]
                t1 = t_blk[k + 1]
                t2 = t_blk[k + 2]
                t3 = t_blk[k + 3]
                t4 = t_blk[k + 4]
                for j in range(N):
                    y_priv[t_id, j] += A[i, j] * t0 + A[i + 1, j] * t1 \
                                     + A[i + 2, j] * t2 + A[i + 3, j] * t3 \
                                     + A[i + 4, j] * t4
            for i in range(r5, r1):
                t = t_blk[i - r0]
                for j in range(N):
                    y_priv[t_id, j] += A[i, j] * t
    # combine the private copies
    for j in range(N):
        s = 0.0
        for t_id in range(nt):
            s += y_priv[t_id, j]
        y[j] = s

# ---------------------------------------------------------
# Baseline 12.5: Baseline 12 + 5x2 microkernel in the dot-product pass
# ---------------------------------------------------------
# Notes:
# - Same as Baseline 12 (parallel fused, private copies of y zeroed per thread,
#   row blocks of bs rows, 5 rows at a time)
# - The dot products use 5 rows x 2 accumulators (even and odd j): 10 independent
#   accumulator chains, and each pair of x values is loaded once for all 5 rows
# - The y update pass is unchanged: it has no running sums, and it already vectorizes
@njit(parallel=True, fastmath=True)
def atax_parallel_fused_unroll5_microkernel_12_5(M, N, A, x, y, tmp):
    bs = 10  # rows per block (multiple of 5)
    nt = numba.get_num_threads()
    rows_per = ((M + nt - 1) // nt + 4) // 5 * 5  # rows per thread, rounded up to a multiple of 5
    n2 = N - N % 2  # largest multiple of 2 <= N
    y_priv = np.empty((nt, N))  # allocated, not zeroed
    for t_id in prange(nt):
        y_priv[t_id, :] = 0.0  # each thread zeroes its own row
        i0 = t_id * rows_per
        i1 = min(i0 + rows_per, M)
        t_blk = np.empty(bs)  # dot products for the current block of rows
        for r0 in range(i0, i1, bs):
            r1 = min(r0 + bs, i1)
            nr = r1 - r0
            r5 = r0 + nr - nr % 5  # end of the groups of 5 rows in this block
            # tmp phase for this block of rows: 5x2 microkernel
            for i in range(r0, r5, 5):
                a0 = 0.0
                b0 = 0.0
                a1 = 0.0
                b1 = 0.0
                a2 = 0.0
                b2 = 0.0
                a3 = 0.0
                b3 = 0.0
                a4 = 0.0
                b4 = 0.0
                for j in range(0, n2, 2):
                    xa = x[j]  # each x pair loaded once, used by all 5 rows
                    xb = x[j + 1]
                    a0 += A[i, j] * xa
                    b0 += A[i, j + 1] * xb
                    a1 += A[i + 1, j] * xa
                    b1 += A[i + 1, j + 1] * xb
                    a2 += A[i + 2, j] * xa
                    b2 += A[i + 2, j + 1] * xb
                    a3 += A[i + 3, j] * xa
                    b3 += A[i + 3, j + 1] * xb
                    a4 += A[i + 4, j] * xa
                    b4 += A[i + 4, j + 1] * xb
                t0 = a0 + b0
                t1 = a1 + b1
                t2 = a2 + b2
                t3 = a3 + b3
                t4 = a4 + b4
                for j in range(n2, N):  # leftover column when N is odd
                    xj = x[j]
                    t0 += A[i, j] * xj
                    t1 += A[i + 1, j] * xj
                    t2 += A[i + 2, j] * xj
                    t3 += A[i + 3, j] * xj
                    t4 += A[i + 4, j] * xj
                k = i - r0
                t_blk[k] = t0
                t_blk[k + 1] = t1
                t_blk[k + 2] = t2
                t_blk[k + 3] = t3
                t_blk[k + 4] = t4
            for i in range(r5, r1):  # leftover rows in this block
                t = 0.0
                for j in range(N):
                    t += A[i, j] * x[j]
                t_blk[i - r0] = t
            # y phase for the same rows, re-read from cache, 5 rows at a time
            for i in range(r0, r5, 5):
                k = i - r0
                t0 = t_blk[k]
                t1 = t_blk[k + 1]
                t2 = t_blk[k + 2]
                t3 = t_blk[k + 3]
                t4 = t_blk[k + 4]
                for j in range(N):
                    y_priv[t_id, j] += A[i, j] * t0 + A[i + 1, j] * t1 \
                                     + A[i + 2, j] * t2 + A[i + 3, j] * t3 \
                                     + A[i + 4, j] * t4
            for i in range(r5, r1):
                t = t_blk[i - r0]
                for j in range(N):
                    y_priv[t_id, j] += A[i, j] * t
    # combine the private copies
    for j in range(N):
        s = 0.0
        for t_id in range(nt):
            s += y_priv[t_id, j]
        y[j] = s

# ---------------------------------------------------------
# Baseline 13: Baseline 8 + per-thread zeroing of y_priv (from Baseline 12) + unroll-and-jam by 5 rows
# ---------------------------------------------------------
# Notes:
# - Same as Baseline 8 (parallel fused, private copies of y, no row blocking), but each
#   thread zeroes its own row of y_priv as in Baseline 12, and rows are processed 5 at a time
# - Unlike Baseline 12 there is no row blocking and no t_blk: each group of 5 rows does its
#   dot products and then its y update right away
# - Each x[j] and y_priv[t_id, j] is shared by 5 rows
# - Trade-offs: 5 memory streams of A per thread and more registers
@njit(parallel=True, fastmath=True)
def atax_parallel_fused_unroll5_13(M, N, A, x, y, tmp):
    nt = numba.get_num_threads()
    rows_per = ((M + nt - 1) // nt + 4) // 5 * 5  # rows per thread, rounded up to a multiple of 5
    y_priv = np.empty((nt, N))  # allocated, not zeroed
    for t_id in prange(nt):
        y_priv[t_id, :] = 0.0  # each thread zeroes its own row
        i0 = t_id * rows_per
        i1 = min(i0 + rows_per, M)
        n_rows = max(i1 - i0, 0)
        i5 = i0 + n_rows - n_rows % 5  # end of this thread's groups of 5 rows
        for i in range(i0, i5, 5):
            t0 = 0.0
            t1 = 0.0
            t2 = 0.0
            t3 = 0.0
            t4 = 0.0
            for j in range(N):
                xj = x[j]  # loaded once, used by all 5 rows
                t0 += A[i, j] * xj
                t1 += A[i + 1, j] * xj
                t2 += A[i + 2, j] * xj
                t3 += A[i + 3, j] * xj
                t4 += A[i + 4, j] * xj
            for j in range(N):
                y_priv[t_id, j] += A[i, j] * t0 + A[i + 1, j] * t1 \
                                 + A[i + 2, j] * t2 + A[i + 3, j] * t3 \
                                 + A[i + 4, j] * t4
        # leftover rows in this thread's range (only when M is not a multiple of 5; 1 row for M = 4096)
        for i in range(i5, i1):
            t = 0.0
            for j in range(N):
                t += A[i, j] * x[j]
            for j in range(N):
                y_priv[t_id, j] += A[i, j] * t
    # combine the private copies
    for j in range(N):
        s = 0.0
        for t_id in range(nt):
            s += y_priv[t_id, j]
        y[j] = s

# ---------------------------------------------------------
# Baseline 14: Baseline 8 + each thread zeroes its own row of y_priv
# ---------------------------------------------------------
# Notes:
# - Same as Baseline 8 (parallel fused, private copies of y, one row at a time)
# - np.empty allocates y_priv without zeroing it
# - Each thread zeroes only its own row, in parallel, right before using it
@njit(parallel=True, fastmath=True)
def atax_parallel_fused_ypriv_14(M, N, A, x, y, tmp):
    nt = numba.get_num_threads()
    rows_per = (M + nt - 1) // nt  # divide rows across threads
    y_priv = np.empty((nt, N))  # allocated, not zeroed
    for t_id in prange(nt):
        y_priv[t_id, :] = 0.0  # each thread zeroes its own row
        i0 = t_id * rows_per
        i1 = min(i0 + rows_per, M)
        for i in range(i0, i1):  # a given thread works over its i0 to i1 range
            t = 0.0
            for j in range(N):
                t += A[i, j] * x[j]
            for j in range(N):
                y_priv[t_id, j] += A[i, j] * t  # only this thread's row of y_priv
    # combine the private copies
    for j in range(N):
        s = 0.0
        for t_id in range(nt):
            s += y_priv[t_id, j]
        y[j] = s

# ---------------------------------------------------------
# Baseline 15: Baseline 14 + y_priv rows padded to a full cache line + row blocking
# ---------------------------------------------------------
# Notes:
# - My laptops cache lines are 128 bytes (16 doubles)
# - Rounding each row up to a multiple of 16 doubles gives every thread's row its own cache lines
# - Only the first N columns are used; the padding is never read
# - Row blocking (Baseline 8.5): each thread works through its rows in blocks of bs rows,
#   first all their dot products, then all their y updates
@njit(parallel=True, fastmath=True)
def atax_parallel_fused_padded_15(M, N, A, x, y, tmp):
    bs = 10  # rows per block
    nt = numba.get_num_threads()
    rows_per = (M + nt - 1) // nt  # divide rows across threads
    N_pad = (N + 15) // 16 * 16  # row length rounded up to a multiple of 128 bytes
    y_priv = np.empty((nt, N_pad))  # allocated, not zeroed
    for t_id in prange(nt):
        y_priv[t_id, :N] = 0.0  # each thread zeroes the part of its row it uses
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
                    y_priv[t_id, j] += A[i, j] * t  # only this thread's row of y_priv
    # combine the private copies
    for j in range(N):
        s = 0.0
        for t_id in range(nt):
            s += y_priv[t_id, j]
        y[j] = s

# ---------------------------------------------------------
# Baseline 16: Baseline 15 + row-order (contiguous) combine
# ---------------------------------------------------------
# Notes:
# - The old combine looped j outer, t_id inner: reading down columns of y_priv,
#   jumping a full row on every step
# - The new combine starts y from thread 0's row, then adds each other thread's row
#   in order: every read is contiguous, so the loop vectorizes
# - Keeps Baseline 15's padding and row blocking
@njit(parallel=True, fastmath=True)
def atax_parallel_fused_combine_16(M, N, A, x, y, tmp):
    bs = 10  # rows per block
    nt = numba.get_num_threads()
    rows_per = (M + nt - 1) // nt  # divide rows across threads
    N_pad = (N + 15) // 16 * 16  # row length rounded up to a multiple of 128 bytes
    y_priv = np.empty((nt, N_pad))  # allocated, not zeroed
    for t_id in prange(nt):
        y_priv[t_id, :N] = 0.0  # each thread zeroes the part of its row it uses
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
                    y_priv[t_id, j] += A[i, j] * t  # only this thread's row of y_priv
    # combine the private copies, one whole row at a time
    for j in range(N):
        y[j] = y_priv[0, j]
    for t_id in range(1, nt):
        for j in range(N):
            y[j] += y_priv[t_id, j]

# ---------------------------------------------------------
# Baseline 17: Baseline 12 + tiling (row blocks x column blocks)
# ---------------------------------------------------------
# Notes:
# - Same as Baseline 12 (parallel fused, private copies of y zeroed per thread,
#   row blocks of RB rows, 5 rows at a time), plus blocking over columns
# - Each block of RB rows is processed in two passes, each one column block at a time:
#   1) dot products: x[c0:c1] stays in L1 while all RB rows use it
#   2) y update: y_priv[t_id, c0:c1] stays in L1 while all RB rows add into it
# - Each row's dot product is built up across the column blocks in t_blk
# - CB = N turns the column blocking off, which is exactly Baseline 12
@njit(parallel=True, fastmath=True)
def atax_parallel_tiled_17(M, N, A, x, y, tmp):
    RB = 10    # rows per block (multiple of 5)
    CB = 1024  # columns per block
    nt = numba.get_num_threads()
    rows_per = ((M + nt - 1) // nt + 4) // 5 * 5  # rows per thread, rounded up to a multiple of 5
    y_priv = np.empty((nt, N))  # allocated, not zeroed
    for t_id in prange(nt):
        y_priv[t_id, :] = 0.0  # each thread zeroes its own row
        i0 = t_id * rows_per
        i1 = min(i0 + rows_per, M)
        t_blk = np.empty(RB)  # dot products for the current row block
        for r0 in range(i0, i1, RB):
            r1 = min(r0 + RB, i1)
            nr = r1 - r0
            r5 = r0 + nr - nr % 5  # end of the groups of 5 rows in this block
            t_blk[:nr] = 0.0  # dot products are built up across the column blocks

            # pass 1: dot products for this row block, one column block at a time
            for c0 in range(0, N, CB):
                c1 = min(c0 + CB, N)
                for i in range(r0, r5, 5):
                    s0 = 0.0
                    s1 = 0.0
                    s2 = 0.0
                    s3 = 0.0
                    s4 = 0.0
                    for j in range(c0, c1):
                        xj = x[j]  # from the L1-resident slice of x
                        s0 += A[i, j] * xj
                        s1 += A[i + 1, j] * xj
                        s2 += A[i + 2, j] * xj
                        s3 += A[i + 3, j] * xj
                        s4 += A[i + 4, j] * xj
                    k = i - r0
                    t_blk[k] += s0
                    t_blk[k + 1] += s1
                    t_blk[k + 2] += s2
                    t_blk[k + 3] += s3
                    t_blk[k + 4] += s4
                for i in range(r5, r1):  # leftover rows in this block
                    s = 0.0
                    for j in range(c0, c1):
                        s += A[i, j] * x[j]
                    t_blk[i - r0] += s

            # pass 2: add this row block into y_priv, one column block at a time
            for c0 in range(0, N, CB):
                c1 = min(c0 + CB, N)
                for i in range(r0, r5, 5):
                    k = i - r0
                    t0 = t_blk[k]
                    t1 = t_blk[k + 1]
                    t2 = t_blk[k + 2]
                    t3 = t_blk[k + 3]
                    t4 = t_blk[k + 4]
                    for j in range(c0, c1):  # y_priv slice stays in L1 for the whole block
                        y_priv[t_id, j] += A[i, j] * t0 + A[i + 1, j] * t1 \
                                         + A[i + 2, j] * t2 + A[i + 3, j] * t3 \
                                         + A[i + 4, j] * t4
                for i in range(r5, r1):
                    t = t_blk[i - r0]
                    for j in range(c0, c1):
                        y_priv[t_id, j] += A[i, j] * t
    # combine the private copies
    for j in range(N):
        s = 0.0
        for t_id in range(nt):
            s += y_priv[t_id, j]
        y[j] = s

# ---------------------------------------------------------
# Baseline 18: Baseline 17 + 5x2 microkernel in the dot-product pass
# ---------------------------------------------------------
# Notes:
# - Inside each tile, the dot products use 5 rows x 2 accumulators (even and odd j):
#   10 independent accumulator chains, and each pair of x values is loaded once for all 5 rows
# - Pass 2 (y update) is unchanged: it has no running sums, and it already vectorizes
@njit(parallel=True, fastmath=True)
def atax_parallel_tiled_microkernel_18(M, N, A, x, y, tmp):
    RB = 10    # rows per block (multiple of 5)
    CB = 1024  # columns per block
    nt = numba.get_num_threads()
    rows_per = ((M + nt - 1) // nt + 4) // 5 * 5  # rows per thread, rounded up to a multiple of 5
    y_priv = np.empty((nt, N))  # allocated, not zeroed
    for t_id in prange(nt):
        y_priv[t_id, :] = 0.0  # each thread zeroes its own row
        i0 = t_id * rows_per
        i1 = min(i0 + rows_per, M)
        t_blk = np.empty(RB)  # dot products for the current row block
        for r0 in range(i0, i1, RB):
            r1 = min(r0 + RB, i1)
            nr = r1 - r0
            r5 = r0 + nr - nr % 5  # end of the groups of 5 rows in this block
            t_blk[:nr] = 0.0  # dot products are built up across the column blocks

            # pass 1: dot products, 5x2 microkernel per tile
            for c0 in range(0, N, CB):
                c1 = min(c0 + CB, N)
                c2 = c1 - (c1 - c0) % 2  # end of the column pairs in this block
                for i in range(r0, r5, 5):
                    a0 = 0.0
                    b0 = 0.0
                    a1 = 0.0
                    b1 = 0.0
                    a2 = 0.0
                    b2 = 0.0
                    a3 = 0.0
                    b3 = 0.0
                    a4 = 0.0
                    b4 = 0.0
                    for j in range(c0, c2, 2):
                        xa = x[j]  # each x pair loaded once, used by all 5 rows
                        xb = x[j + 1]
                        a0 += A[i, j] * xa
                        b0 += A[i, j + 1] * xb
                        a1 += A[i + 1, j] * xa
                        b1 += A[i + 1, j + 1] * xb
                        a2 += A[i + 2, j] * xa
                        b2 += A[i + 2, j + 1] * xb
                        a3 += A[i + 3, j] * xa
                        b3 += A[i + 3, j + 1] * xb
                        a4 += A[i + 4, j] * xa
                        b4 += A[i + 4, j + 1] * xb
                    s0 = a0 + b0
                    s1 = a1 + b1
                    s2 = a2 + b2
                    s3 = a3 + b3
                    s4 = a4 + b4
                    for j in range(c2, c1):  # leftover column when the block width is odd
                        xj = x[j]
                        s0 += A[i, j] * xj
                        s1 += A[i + 1, j] * xj
                        s2 += A[i + 2, j] * xj
                        s3 += A[i + 3, j] * xj
                        s4 += A[i + 4, j] * xj
                    k = i - r0
                    t_blk[k] += s0
                    t_blk[k + 1] += s1
                    t_blk[k + 2] += s2
                    t_blk[k + 3] += s3
                    t_blk[k + 4] += s4
                for i in range(r5, r1):  # leftover rows in this block
                    s = 0.0
                    for j in range(c0, c1):
                        s += A[i, j] * x[j]
                    t_blk[i - r0] += s

            # pass 2: unchanged from Baseline 17
            for c0 in range(0, N, CB):
                c1 = min(c0 + CB, N)
                for i in range(r0, r5, 5):
                    k = i - r0
                    t0 = t_blk[k]
                    t1 = t_blk[k + 1]
                    t2 = t_blk[k + 2]
                    t3 = t_blk[k + 3]
                    t4 = t_blk[k + 4]
                    for j in range(c0, c1):
                        y_priv[t_id, j] += A[i, j] * t0 + A[i + 1, j] * t1 \
                                         + A[i + 2, j] * t2 + A[i + 3, j] * t3 \
                                         + A[i + 4, j] * t4
                for i in range(r5, r1):
                    t = t_blk[i - r0]
                    for j in range(c0, c1):
                        y_priv[t_id, j] += A[i, j] * t
    # combine the private copies
    for j in range(N):
        s = 0.0
        for t_id in range(nt):
            s += y_priv[t_id, j]
        y[j] = s

# ---------------------------------------------------------
# Baseline 19: Baseline 12.5 without row blocking
# ---------------------------------------------------------
# Notes:
# - Same as Baseline 12.5 (parallel fused, per-thread zeroing, 5 rows at a time, 5x2
#   microkernel), but with no row blocking and no t_blk: each group of 5 rows does its
#   dot products and then its y update right away, as in Baseline 13
@njit(parallel=True, fastmath=True)
def atax_parallel_unroll5_microkernel_19(M, N, A, x, y, tmp):
    nt = numba.get_num_threads()
    rows_per = ((M + nt - 1) // nt + 4) // 5 * 5  # rows per thread, rounded up to a multiple of 5
    n2 = N - N % 2  # largest multiple of 2 <= N
    y_priv = np.empty((nt, N))  # allocated, not zeroed
    for t_id in prange(nt):
        y_priv[t_id, :] = 0.0  # each thread zeroes its own row
        i0 = t_id * rows_per
        i1 = min(i0 + rows_per, M)
        n_rows = max(i1 - i0, 0)
        i5 = i0 + n_rows - n_rows % 5  # end of this thread's groups of 5 rows
        for i in range(i0, i5, 5):
            a0 = 0.0
            b0 = 0.0
            a1 = 0.0
            b1 = 0.0
            a2 = 0.0
            b2 = 0.0
            a3 = 0.0
            b3 = 0.0
            a4 = 0.0
            b4 = 0.0
            for j in range(0, n2, 2):
                xa = x[j]  # each x pair loaded once, used by all 5 rows
                xb = x[j + 1]
                a0 += A[i, j] * xa
                b0 += A[i, j + 1] * xb
                a1 += A[i + 1, j] * xa
                b1 += A[i + 1, j + 1] * xb
                a2 += A[i + 2, j] * xa
                b2 += A[i + 2, j + 1] * xb
                a3 += A[i + 3, j] * xa
                b3 += A[i + 3, j + 1] * xb
                a4 += A[i + 4, j] * xa
                b4 += A[i + 4, j + 1] * xb
            t0 = a0 + b0
            t1 = a1 + b1
            t2 = a2 + b2
            t3 = a3 + b3
            t4 = a4 + b4
            for j in range(n2, N):  # leftover column when N is odd
                xj = x[j]
                t0 += A[i, j] * xj
                t1 += A[i + 1, j] * xj
                t2 += A[i + 2, j] * xj
                t3 += A[i + 3, j] * xj
                t4 += A[i + 4, j] * xj
            for j in range(N):
                y_priv[t_id, j] += A[i, j] * t0 + A[i + 1, j] * t1 \
                                 + A[i + 2, j] * t2 + A[i + 3, j] * t3 \
                                 + A[i + 4, j] * t4
        # leftover rows in this thread's range (only when M is not a multiple of 5; 1 row for M = 4096)
        for i in range(i5, i1):
            t = 0.0
            for j in range(N):
                t += A[i, j] * x[j]
            for j in range(N):
                y_priv[t_id, j] += A[i, j] * t
    # combine the private copies
    for j in range(N):
        s = 0.0
        for t_id in range(nt):
            s += y_priv[t_id, j]
        y[j] = s

# ---------------------------------------------------------
# Baseline 20: Baseline 13 + parallel combine step
# ---------------------------------------------------------
# Notes:
# - The combine is split by columns: each thread sums all nt private copies for its own
#   slice of columns y[j0:j1], so no two threads write the same y[j] (race-free)
# - Inside each slice, the copies are added one whole row at a time, so every read is
#   contiguous and the loop vectorizes
# - Costs a second parallel region per call (threads are woken and synchronized again)
@njit(parallel=True, fastmath=True)
def atax_parallel_unroll5_parcombine_20(M, N, A, x, y, tmp):
    nt = numba.get_num_threads()
    rows_per = ((M + nt - 1) // nt + 4) // 5 * 5  # rows per thread, rounded up to a multiple of 5
    y_priv = np.empty((nt, N))  # allocated, not zeroed
    for t_id in prange(nt):
        y_priv[t_id, :] = 0.0  # each thread zeroes its own row
        i0 = t_id * rows_per
        i1 = min(i0 + rows_per, M)
        n_rows = max(i1 - i0, 0)
        i5 = i0 + n_rows - n_rows % 5  # end of this thread's groups of 5 rows
        for i in range(i0, i5, 5):
            t0 = 0.0
            t1 = 0.0
            t2 = 0.0
            t3 = 0.0
            t4 = 0.0
            for j in range(N):
                xj = x[j]  # loaded once, used by all 5 rows
                t0 += A[i, j] * xj
                t1 += A[i + 1, j] * xj
                t2 += A[i + 2, j] * xj
                t3 += A[i + 3, j] * xj
                t4 += A[i + 4, j] * xj
            for j in range(N):
                y_priv[t_id, j] += A[i, j] * t0 + A[i + 1, j] * t1 \
                                 + A[i + 2, j] * t2 + A[i + 3, j] * t3 \
                                 + A[i + 4, j] * t4
        # leftover rows in this thread's range (only when M is not a multiple of 5; 1 row for M = 4096)
        for i in range(i5, i1):
            t = 0.0
            for j in range(N):
                t += A[i, j] * x[j]
            for j in range(N):
                y_priv[t_id, j] += A[i, j] * t
    # combine the private copies in parallel: each thread owns a slice of columns
    cols_per = (N + nt - 1) // nt
    for c_id in prange(nt):
        j0 = c_id * cols_per
        j1 = min(j0 + cols_per, N)
        for j in range(j0, j1):
            y[j] = y_priv[0, j]
        for t_id in range(1, nt):
            for j in range(j0, j1):
                y[j] += y_priv[t_id, j]

# ---------------------------------------------------------
# Baseline 21: Baseline 12 + work pool (threads draw chunks of rows as they finish)
# ---------------------------------------------------------
# Notes:
# - Same as Baseline 12 (parallel fused, private copies of y, row blocks of bs rows,
#   5 rows at a time), but rows are split into many small chunks instead of one equal
#   chunk per thread; threads take chunks one at a time as they finish
#   (set_parallel_chunksize(1)), so faster threads process more chunks
# - Each thread adds into its own row of y_priv, chosen by numba.get_thread_id(),
#   so it stays race-free no matter which chunks a thread ends up processing
# - Zeroing stays parallel, but in its own loop: a thread can't know in advance which
#   chunks it will get, so every row of y_priv is zeroed before the work starts
# - y_priv has one row per possible thread ID (MAX_THREADS), so a thread ID can never
#   point past the end of it, whatever thread count the benchmark sets
# - Requires Numba 0.57+
MAX_THREADS = numba.config.NUMBA_NUM_THREADS  # largest possible thread ID + 1

@njit(parallel=True, fastmath=True)
def atax_parallel_fused_pool_21(M, N, A, x, y, tmp):
    bs = 10  # rows per block (multiple of 5)
    rows_per_chunk = 240  # rows per work item in the pool (multiple of bs)
    nt = MAX_THREADS  # one private y per possible thread ID (unused rows stay zero)
    n_chunks = (M + rows_per_chunk - 1) // rows_per_chunk
    y_priv = np.empty((nt, N))  # allocated, not zeroed
    for z in prange(nt):
        y_priv[z, :] = 0.0  # zero every thread's row, in parallel
    old_cs = numba.set_parallel_chunksize(1)  # hand out one chunk at a time
    for c in prange(n_chunks):
        t_id = numba.get_thread_id()  # the thread running this chunk
        i0 = c * rows_per_chunk
        i1 = min(i0 + rows_per_chunk, M)
        t_blk = np.empty(bs)  # dot products for the current block of rows
        for r0 in range(i0, i1, bs):
            r1 = min(r0 + bs, i1)
            nr = r1 - r0
            r5 = r0 + nr - nr % 5  # end of the groups of 5 rows in this block
            # tmp phase for this block of rows, 5 rows at a time
            for i in range(r0, r5, 5):
                t0 = 0.0
                t1 = 0.0
                t2 = 0.0
                t3 = 0.0
                t4 = 0.0
                for j in range(N):
                    xj = x[j]  # loaded once, used by all 5 rows
                    t0 += A[i, j] * xj
                    t1 += A[i + 1, j] * xj
                    t2 += A[i + 2, j] * xj
                    t3 += A[i + 3, j] * xj
                    t4 += A[i + 4, j] * xj
                k = i - r0
                t_blk[k] = t0
                t_blk[k + 1] = t1
                t_blk[k + 2] = t2
                t_blk[k + 3] = t3
                t_blk[k + 4] = t4
            for i in range(r5, r1):  # leftover rows in this block
                t = 0.0
                for j in range(N):
                    t += A[i, j] * x[j]
                t_blk[i - r0] = t
            # y phase for the same rows, re-read from cache, 5 rows at a time
            for i in range(r0, r5, 5):
                k = i - r0
                t0 = t_blk[k]
                t1 = t_blk[k + 1]
                t2 = t_blk[k + 2]
                t3 = t_blk[k + 3]
                t4 = t_blk[k + 4]
                for j in range(N):
                    y_priv[t_id, j] += A[i, j] * t0 + A[i + 1, j] * t1 \
                                     + A[i + 2, j] * t2 + A[i + 3, j] * t3 \
                                     + A[i + 4, j] * t4
            for i in range(r5, r1):
                t = t_blk[i - r0]
                for j in range(N):
                    y_priv[t_id, j] += A[i, j] * t
    numba.set_parallel_chunksize(old_cs)  # restore the previous chunk setting
    # combine the private copies
    for j in range(N):
        s = 0.0
        for t_id in range(nt):
            s += y_priv[t_id, j]
        y[j] = s

# ---------------------------------------------------------
# Baseline 22: Baseline 13 + software pipelining (next group's dot products during this group's y update)
# ---------------------------------------------------------
# Notes:
# - In Baseline 13, each group of 5 rows is read from main memory in the dot-product loop,
#   then re-read from cache in the y update loop, so the main-memory traffic comes in bursts
# - Here, the y update for one group and the dot products for the next group share one j loop:
#   each step reads the next group's rows from main memory and the current group's rows
#   from cache, so main-memory reads are spread evenly across the whole run
# - The total data read from main memory is unchanged: each row of A is still read from
#   main memory once
# - Trade-off: each thread reads 10 rows of A at once (5 from cache, 5 from main memory)
@njit(parallel=True, fastmath=True)
def atax_parallel_fused_unroll5_pipelined_22(M, N, A, x, y, tmp):
    nt = numba.get_num_threads()
    rows_per = ((M + nt - 1) // nt + 4) // 5 * 5  # rows per thread, rounded up to a multiple of 5
    y_priv = np.empty((nt, N))  # allocated, not zeroed
    for t_id in prange(nt):
        y_priv[t_id, :] = 0.0  # each thread zeroes its own row
        i0 = t_id * rows_per
        i1 = min(i0 + rows_per, M)
        n_rows = max(i1 - i0, 0)
        i5 = i0 + n_rows - n_rows % 5  # end of this thread's groups of 5 rows
        if i5 > i0:
            # first group: dot products on their own (nothing to overlap with yet)
            t0 = 0.0
            t1 = 0.0
            t2 = 0.0
            t3 = 0.0
            t4 = 0.0
            for j in range(N):
                xj = x[j]  # loaded once, used by all 5 rows
                t0 += A[i0, j] * xj
                t1 += A[i0 + 1, j] * xj
                t2 += A[i0 + 2, j] * xj
                t3 += A[i0 + 3, j] * xj
                t4 += A[i0 + 4, j] * xj
            for i in range(i0, i5, 5):
                nxt = i + 5  # first row of the next group
                if nxt < i5:
                    # y update for this group + dot products for the next group, in one loop
                    n0 = 0.0
                    n1 = 0.0
                    n2 = 0.0
                    n3 = 0.0
                    n4 = 0.0
                    for j in range(N):
                        y_priv[t_id, j] += A[i, j] * t0 + A[i + 1, j] * t1 \
                                         + A[i + 2, j] * t2 + A[i + 3, j] * t3 \
                                         + A[i + 4, j] * t4
                        xj = x[j]
                        n0 += A[nxt, j] * xj
                        n1 += A[nxt + 1, j] * xj
                        n2 += A[nxt + 2, j] * xj
                        n3 += A[nxt + 3, j] * xj
                        n4 += A[nxt + 4, j] * xj
                    t0 = n0
                    t1 = n1
                    t2 = n2
                    t3 = n3
                    t4 = n4
                else:
                    # last group: y update on its own (no next group to start)
                    for j in range(N):
                        y_priv[t_id, j] += A[i, j] * t0 + A[i + 1, j] * t1 \
                                         + A[i + 2, j] * t2 + A[i + 3, j] * t3 \
                                         + A[i + 4, j] * t4
        # leftover rows in this thread's range (only when M is not a multiple of 5; 1 row for M = 4096)
        for i in range(i5, i1):
            t = 0.0
            for j in range(N):
                t += A[i, j] * x[j]
            for j in range(N):
                y_priv[t_id, j] += A[i, j] * t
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
        ("2_split_ij_ij", atax_2_split_ij_ij),
        ("2_split_ij_ji", atax_2_split_ij_ji),
        ("2_split_ji_ij", atax_2_split_ji_ij),
        ("2_split_ji_ji", atax_2_split_ji_ji),
        ("3_fastmath_fused", atax_fused_opt_flags_3),
        ("3_fastmath_split_ij_ji", atax_split_ij_ji_opt_flags_3),
        ("3_fastmath_split_ij_ij", atax_split_ij_ij_opt_flags_3),
        ("4_simple_parallel_split_ij_ji", atax_parallel_split_ij_ji_4, SPLIT_THREADS),
        ("4_simple_parallel_split_ij_ij", atax_parallel_split_ij_ij_4, SPLIT_THREADS),
        ("5_blocked_split", atax_split_blocked_5),
        ("5_blocked_parallel_split", atax_parallel_split_blocked_5, SPLIT_THREADS),
        ("6_local_fused", atax_fused_local_6),
        ("6_local_split_ij_ij_blocked", atax_split_ij_ij_blocked_local_6),
        ("6_local_parallel_split_ij_ij_blocked", atax_parallel_split_ij_ij_blocked_local_6, SPLIT_THREADS),
        ("7_np_dot_fused", atax_fused_np_dot_7),
        ("8_parallel_fused", atax_parallel_fused_private_8, FUSED_THREADS),
        ("8.5_parallel_fused_blocked", atax_parallel_fused_blocked_8_5, FUSED_THREADS),
        ("9_unroll5_fused", atax_fused_unroll5_9),
        ("10_parallel_unroll5_fused", atax_parallel_fused_unroll5_10, FUSED_THREADS),
        ("12_parallel_unroll5_ypriv", atax_parallel_fused_unroll5_12, FUSED_THREADS),
        ("12.5_parallel_unroll5_microkernel", atax_parallel_fused_unroll5_microkernel_12_5, FUSED_THREADS),
        ("13_parallel_unroll5_ypriv", atax_parallel_fused_unroll5_13, FUSED_THREADS),
        ("14_parallel_fused_ypriv", atax_parallel_fused_ypriv_14, FUSED_THREADS),
        ("15_parallel_fused_padded", atax_parallel_fused_padded_15, FUSED_THREADS),
        ("16_parallel_fused_rowcombine", atax_parallel_fused_combine_16, FUSED_THREADS),
        ("17_parallel_tiled", atax_parallel_tiled_17, FUSED_THREADS),
        ("18_parallel_tiled_microkernel", atax_parallel_tiled_microkernel_18, FUSED_THREADS),
        ("19_parallel_unroll5_microkernel", atax_parallel_unroll5_microkernel_19, FUSED_THREADS),
        ("20_parallel_unroll5_parcombine", atax_parallel_unroll5_parcombine_20, FUSED_THREADS),
        ("21_parallel_fused_pool", atax_parallel_fused_pool_21, POOL_THREADS),
        ("22_parallel_unroll5_pipelined", atax_parallel_fused_unroll5_pipelined_22, FUSED_THREADS),
        ("blas_dgemv", atax_blas_dgemv_11)
    ]

    for entry in functions:
        name, fn = entry[0], entry[1]
        threads = entry[2] if len(entry) > 2 else None  # optional thread count for this entry
        old_threads = numba.get_num_threads()
        if threads is not None:
            numba.set_num_threads(threads)  # set before measuring, outside the timed loop
        gflops, elapsed, is_correct = measure(fn)
        numba.set_num_threads(old_threads)  # back to the file's default (SPLIT_THREADS)
        results.append((name, gflops, elapsed, is_correct))

    return results



# ---------------------------------------------------------
# Formatting and Output Execution
# ---------------------------------------------------------
if __name__ == "__main__":
    M_input, N_input = 4096, 4096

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