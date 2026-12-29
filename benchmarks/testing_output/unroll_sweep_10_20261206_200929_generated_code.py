# Code generated and timed by sweep_unroll_10.py, one function per unroll-and-jam factor

def atax_parallel_fused_unroll1_10(M, N, A, x, y, tmp):
    bs = 10  # rows per block (multiple of 1)
    nt = numba.get_num_threads()
    rows_per = ((M + nt - 1) // nt + 0) // 1 * 1  # rows per thread, rounded up to a multiple of 1
    y_priv = np.zeros((nt, N))  # each row is dedicated space for a single thread to write to
    for t_id in prange(nt):
        i0 = t_id * rows_per
        i1 = min(i0 + rows_per, M)
        t_blk = np.empty(bs)  # dot products for the current block of rows
        for r0 in range(i0, i1, bs):
            r1 = min(r0 + bs, i1)
            nr = r1 - r0
            rU = r0 + nr - nr % 1  # end of the groups of 1 rows in this block
            # tmp phase for this block of rows, 1 rows at a time
            for i in range(r0, rU, 1):
                t0 = 0.0
                for j in range(N):
                    xj = x[j]  # loaded once, used by all 1 rows
                    t0 += A[i, j] * xj
                k = i - r0
                t_blk[k] = t0
            for i in range(rU, r1):  # leftover rows in this block
                t = 0.0
                for j in range(N):
                    t += A[i, j] * x[j]
                t_blk[i - r0] = t
            # y phase for the same rows, re-read from cache, 1 rows at a time
            for i in range(r0, rU, 1):
                k = i - r0
                t0 = t_blk[k]
                for j in range(N):
                    # one load and store of y_priv[t_id, j] covers all 1 rows
                    y_priv[t_id, j] += A[i, j] * t0
            for i in range(rU, r1):
                t = t_blk[i - r0]
                for j in range(N):
                    y_priv[t_id, j] += A[i, j] * t
    # combine the private copies
    for j in range(N):
        s = 0.0
        for t_id in range(nt):
            s += y_priv[t_id, j]
        y[j] = s


def atax_parallel_fused_unroll2_10(M, N, A, x, y, tmp):
    bs = 10  # rows per block (multiple of 2)
    nt = numba.get_num_threads()
    rows_per = ((M + nt - 1) // nt + 1) // 2 * 2  # rows per thread, rounded up to a multiple of 2
    y_priv = np.zeros((nt, N))  # each row is dedicated space for a single thread to write to
    for t_id in prange(nt):
        i0 = t_id * rows_per
        i1 = min(i0 + rows_per, M)
        t_blk = np.empty(bs)  # dot products for the current block of rows
        for r0 in range(i0, i1, bs):
            r1 = min(r0 + bs, i1)
            nr = r1 - r0
            rU = r0 + nr - nr % 2  # end of the groups of 2 rows in this block
            # tmp phase for this block of rows, 2 rows at a time
            for i in range(r0, rU, 2):
                t0 = 0.0
                t1 = 0.0
                for j in range(N):
                    xj = x[j]  # loaded once, used by all 2 rows
                    t0 += A[i, j] * xj
                    t1 += A[i + 1, j] * xj
                k = i - r0
                t_blk[k] = t0
                t_blk[k + 1] = t1
            for i in range(rU, r1):  # leftover rows in this block
                t = 0.0
                for j in range(N):
                    t += A[i, j] * x[j]
                t_blk[i - r0] = t
            # y phase for the same rows, re-read from cache, 2 rows at a time
            for i in range(r0, rU, 2):
                k = i - r0
                t0 = t_blk[k]
                t1 = t_blk[k + 1]
                for j in range(N):
                    # one load and store of y_priv[t_id, j] covers all 2 rows
                    y_priv[t_id, j] += A[i, j] * t0 + A[i + 1, j] * t1
            for i in range(rU, r1):
                t = t_blk[i - r0]
                for j in range(N):
                    y_priv[t_id, j] += A[i, j] * t
    # combine the private copies
    for j in range(N):
        s = 0.0
        for t_id in range(nt):
            s += y_priv[t_id, j]
        y[j] = s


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
            rU = r0 + nr - nr % 5  # end of the groups of 5 rows in this block
            # tmp phase for this block of rows, 5 rows at a time
            for i in range(r0, rU, 5):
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
            for i in range(rU, r1):  # leftover rows in this block
                t = 0.0
                for j in range(N):
                    t += A[i, j] * x[j]
                t_blk[i - r0] = t
            # y phase for the same rows, re-read from cache, 5 rows at a time
            for i in range(r0, rU, 5):
                k = i - r0
                t0 = t_blk[k]
                t1 = t_blk[k + 1]
                t2 = t_blk[k + 2]
                t3 = t_blk[k + 3]
                t4 = t_blk[k + 4]
                for j in range(N):
                    # one load and store of y_priv[t_id, j] covers all 5 rows
                    y_priv[t_id, j] += A[i, j] * t0 + A[i + 1, j] * t1 + A[i + 2, j] * t2 + A[i + 3, j] * t3 + A[i + 4, j] * t4
            for i in range(rU, r1):
                t = t_blk[i - r0]
                for j in range(N):
                    y_priv[t_id, j] += A[i, j] * t
    # combine the private copies
    for j in range(N):
        s = 0.0
        for t_id in range(nt):
            s += y_priv[t_id, j]
        y[j] = s


def atax_parallel_fused_unroll10_10(M, N, A, x, y, tmp):
    bs = 10  # rows per block (multiple of 10)
    nt = numba.get_num_threads()
    rows_per = ((M + nt - 1) // nt + 9) // 10 * 10  # rows per thread, rounded up to a multiple of 10
    y_priv = np.zeros((nt, N))  # each row is dedicated space for a single thread to write to
    for t_id in prange(nt):
        i0 = t_id * rows_per
        i1 = min(i0 + rows_per, M)
        t_blk = np.empty(bs)  # dot products for the current block of rows
        for r0 in range(i0, i1, bs):
            r1 = min(r0 + bs, i1)
            nr = r1 - r0
            rU = r0 + nr - nr % 10  # end of the groups of 10 rows in this block
            # tmp phase for this block of rows, 10 rows at a time
            for i in range(r0, rU, 10):
                t0 = 0.0
                t1 = 0.0
                t2 = 0.0
                t3 = 0.0
                t4 = 0.0
                t5 = 0.0
                t6 = 0.0
                t7 = 0.0
                t8 = 0.0
                t9 = 0.0
                for j in range(N):
                    xj = x[j]  # loaded once, used by all 10 rows
                    t0 += A[i, j] * xj
                    t1 += A[i + 1, j] * xj
                    t2 += A[i + 2, j] * xj
                    t3 += A[i + 3, j] * xj
                    t4 += A[i + 4, j] * xj
                    t5 += A[i + 5, j] * xj
                    t6 += A[i + 6, j] * xj
                    t7 += A[i + 7, j] * xj
                    t8 += A[i + 8, j] * xj
                    t9 += A[i + 9, j] * xj
                k = i - r0
                t_blk[k] = t0
                t_blk[k + 1] = t1
                t_blk[k + 2] = t2
                t_blk[k + 3] = t3
                t_blk[k + 4] = t4
                t_blk[k + 5] = t5
                t_blk[k + 6] = t6
                t_blk[k + 7] = t7
                t_blk[k + 8] = t8
                t_blk[k + 9] = t9
            for i in range(rU, r1):  # leftover rows in this block
                t = 0.0
                for j in range(N):
                    t += A[i, j] * x[j]
                t_blk[i - r0] = t
            # y phase for the same rows, re-read from cache, 10 rows at a time
            for i in range(r0, rU, 10):
                k = i - r0
                t0 = t_blk[k]
                t1 = t_blk[k + 1]
                t2 = t_blk[k + 2]
                t3 = t_blk[k + 3]
                t4 = t_blk[k + 4]
                t5 = t_blk[k + 5]
                t6 = t_blk[k + 6]
                t7 = t_blk[k + 7]
                t8 = t_blk[k + 8]
                t9 = t_blk[k + 9]
                for j in range(N):
                    # one load and store of y_priv[t_id, j] covers all 10 rows
                    y_priv[t_id, j] += A[i, j] * t0 + A[i + 1, j] * t1 + A[i + 2, j] * t2 + A[i + 3, j] * t3 + A[i + 4, j] * t4 + A[i + 5, j] * t5 + A[i + 6, j] * t6 + A[i + 7, j] * t7 + A[i + 8, j] * t8 + A[i + 9, j] * t9
            for i in range(rU, r1):
                t = t_blk[i - r0]
                for j in range(N):
                    y_priv[t_id, j] += A[i, j] * t
    # combine the private copies
    for j in range(N):
        s = 0.0
        for t_id in range(nt):
            s += y_priv[t_id, j]
        y[j] = s
