# Optimizing PolyBench atax in Numba, and reproducing the key optimizations in the swiftpack compiler

This report has two parts. The first follows the manual optimization of the PolyBench atax kernel in Numba, step by step, from the original kernel to the best version, and explains why each step did or did not help. The second describes the work needed to make the `swiftpack` compiler handle the unchanged atax kernel, the new passes added to automate the most important optimizations, and how the compiler's output compares with the hand-written code.

**Summary of results** (M = N = 4096, Apple M3 Pro):
- The manual optimization took atax from 0.012 GFLOP/s in pure Python to 51.354 GFLOP/s (Baseline 13), a 4229× speedup and 76% of the roofline limit for this kernel.
- With the new passes, the `swiftpack` compiler reaches 50.82 GFLOP/s from the unchanged PolyBench kernel. This matches the hand-written version with the same structure (Baseline 14, 50.79 GFLOP/s) and is within about 1% of the best hand-written result.

## 1. Introduction

### 1.1 What atax computes

atax computes y = A<sup>T</sup>(Ax), where A is an M × N matrix and x is a vector of length N. The kernel
computes it in two parts, which this report calls the *tmp phase* and the *y phase*:

- **tmp phase:** tmp = Ax. Each `tmp[i]` is the dot product of row i of A with x.
- **y phase:** y = A<sup>T</sup>·tmp. Each row i of A, scaled by `tmp[i]`, is added into y.

The PolyBench kernel does both phases one row at a time. It computes `tmp[i]` from row i, then immediately adds row i, scaled by `tmp[i]`, into y. This *fused* loop form matters throughout the report, because the y phase re-reads a row that the tmp phase has just read, so the second read comes from cache rather than main memory. Splitting the loop into two loops, referred to as the *split* loop form, was explored during the optimization process but that line of work was ultimately discontinued.

### 1.2 What this report covers
Section 2 describes the test machine and how performance was measured. Section 3 walks through the optimization path that led to the best version, and Section 4 summarizes the other versions that were tried but were not on that path. Section 5 covers the compiler work, and Section 6 compares the best hand-written code, the compiler's code and the best library code. Section 7 provides a conclusion.

## 2. Test setup and method

### 2.1 Machine and software

All measurements were taken on an Apple M3 Pro with 12 cores (6 performance and 6 efficiency) and 18 GB of memory. Each performance core has a 128 KiB L1 data cache and the performance cores share a 16 MiB L2 cache; each efficiency core has a 64 KiB L1 cache and the efficiency cores share a 4 MiB L2 cache. Cache lines are 128 bytes. The software was Python 3.14.7 (Anaconda), Numba 0.68.1, NumPy 2.5.5 and SciPy 1.18.1.

### 2.2 Problem size, work and the roofline

All results use M = N = 4096 in float64. A is therefore 128 MiB, far larger than the cache in use, so every call has to read A from main memory. Each row of A is 32 KiB, which also means rows sit exactly a power of two apart in memory; addresses that are a power of two apart tend to compete for the same parts of a cache, which comes up again in the unroll-and-jam step of Section 3. This competition for the same parts of a cache is known as cache thrashing.

Each element of A is used for one multiply and one add in each phase, so atax does 4 flops per element and 4MN = 67.1 million flops per call. A fused version reads each element of A (8 bytes) from main memory once, giving an arithmetic intensity of 4 / 8 = 0.5 flops per byte. Versions that split the two phases into separate passes over A, and the BLAS version, read A twice, which halves the intensity to 0.25 flops per byte.

The repository's roofline tool (`demos/roofline.py`) measured a memory bandwidth of about 135 GB/s with multiple threads (the best of several thread counts) and 121 GB/s with one thread, using a test that reads two arrays and writes one. The tool also uses 135 GB/s as the limit for kernels that only read, such as atax, so the roofline model caps a fused version at about 67.5 GFLOP/s (0.5 × 135) and a version that reads A twice at about 33.8 GFLOP/s (0.25 × 135). The same byte counts give an estimate of each version's memory traffic: a fused version moves 8 bytes per 4 flops, so its estimated traffic in GB/s is 2 × its GFLOP/s, and a version that reads A twice moves 4 × its GFLOP/s. These estimates count only the reads of A from main memory.

[Roofline Model](roofline_images/roofline_atax_N4096.png)

### 2.3 How performance is measured

Every version is timed by `measure()` in [atax_bench.py](../../benchmarks/atax_bench.py). It makes one warm-up call (which also triggers Numba compilation), checks the result against NumPy's `A.T @ (A @ x)` with `np.allclose`, and then reports the average time over 9 calls. Each timed call is preceded by resetting y and tmp to zero, which is included in the timed loop. GFLOP/s is 4MN divided by that time. Each parallel version runs with the thread count set for it in the benchmark list: 5 threads for the split versions, 11 for the fused versions and 8 for the work pool (Baseline 21).

### 2.4 Run-to-run variation
 
Results vary between runs. Baseline 8 at 11 threads measured 42.07 GFLOP/s in its thread-count sweep and 47.81 GFLOP/s in the full benchmark run, and the same work order (Baseline 8.5 with one row per block) measured 44.31 GFLOP/s in the block-size sweep. The compiler demo's plain Numba version measured 14.51, 15.69 and 14.91 GFLOP/s in three runs of the same code. The same code therefore differed by up to 14% between runs, so differences of a few percent between versions are not conclusive. Comparisons inside a single sweep, where the versions run back to back, are less affected by these differences between runs.

### 2.5 Hyperparameter sweeps

Four sweeps chose the thread counts, the block size and the unroll-and-jam factor. Each sweep used the best values found by the sweeps before it.

| Script | Version swept | Parameter | Fixed settings | Best |
|---|---|---|---|---|
| [thread_sweep.py](../../benchmarks/thread_sweep.py) | Baseline 4 (split, ij_ji) | threads, 1–12 | — | 5 |
| [thread_sweep_8.py](../../benchmarks/thread_sweep_8.py) | Baseline 8 (parallel fused) | threads, 1–12 | — | 11 |
| [block_size_sweep.py](../../benchmarks/block_size_sweep.py) | Baseline 8.5 | rows per block, 1–64 | 11 threads | 10 |
| [unroll_sweep.py](../../benchmarks/unroll_sweep.py) | Baseline 10 | unroll factor 1, 2, 5, 10 | 11 threads, 10 rows per block | 5 |

Each script writes its results to `benchmarks/testing_output/` as a `.txt` table, a `.csv` file and a `.png` plot. The unroll sweep also saves the exact code it timed for each factor.

## 3. Code optimization

All versions below are in [atax_bench.py](../../benchmarks/atax_bench.py). The table shows the path to the best version. Each step is then explained with the code that changed.

| Step | Baseline | Change | GFLOP/s | Change from previous step |
|---|---|---|---|---|
| 0 | 0 | pure Python (PolyBench kernel, fused) | 0.012 | — |
| 1 | 1 | compiled with Numba | 5.042 | 415× |
| 2 | 2 | loop orders and split loops compared, fused kept | 5.042 | — |
| 3 | 3 | `fastmath=True` | 15.586 | 3.09× |
| 4 | 4, 5 | parallel and blocked split loops, split loops dropped | 8.373 (best of Baselines 4 and 5) | — |
| 5 | 6 | local accumulator | 16.257 | +4.3% (vs Baseline 3) |
| 6 | 7 | `np.dot` for the tmp phase (rejected) | 8.446 | −48% |
| 7 | 8 | parallel fused loop with private copies of y | 47.809 | 2.94× (vs Baseline 6) |
| 8 | 8.5 | row blocking, 10 rows per block | 48.399 | +1.2% |
| 9 | 10 | unroll and jam by 5 rows | 47.044 | −2.8% |
| 10 | 12 | each thread zeroes its own copy of y | 50.201 | +6.7% |
| 11 | 12.5 | 5×2 microkernel | 50.323 | +0.2% |
| 12 | 13 | row blocking and microkernel removed | **51.354** | +2.0% |

### 0- Pure Python (Baseline 0, 0.012 GFLOP/s)

```python
def atax_python_0(M, N, A, x, y, tmp):
    for i in range(M):
        for j in range(N):
            tmp[i] = tmp[i] + A[i, j] * x[j]
        for j in range(N):
            y[j] = y[j] + A[i, j] * tmp[i]
```

This is the PolyBench kernel's computation and it is already fused. The zeroing of y and tmp that the PolyBench kernel does itself is done by `measure()` before each call.

### 1- Numba (Baseline 1, 5.04 GFLOP/s, 415×)

```python
@njit
def atax_numba_1(M, N, A, x, y, tmp):
    for i in range(M):
        for j in range(N):
            tmp[i] = tmp[i] + A[i, j] * x[j]
        for j in range(N):
            y[j] = y[j] + A[i, j] * tmp[i]
```

Adding `@njit` compiles the function to machine code and removes the interpreter overhead. Without fastmath, the compiler must keep floating-point additions in their original order, so each `tmp[i] + ...` has to wait for the previous addition to finish: the whole row is one long chain of dependent additions. In the source code, `tmp[i]` is also read and written on every iteration.

### 2- Loop orders and split loops (Baseline 2)

```python
@njit
def atax_2_split_ij_ji(M, N, A, x, y, tmp):
    for i in range(M):          # tmp phase: rows of A
        for j in range(N):
            tmp[i] = tmp[i] + A[i, j] * x[j]
    for j in range(N):          # y phase: columns of A
        for i in range(M):
            y[j] = y[j] + A[i, j] * tmp[i]
```

Splitting the kernel means running the tmp phase for all rows and then the y phase for all rows, and each phase can loop over rows (ij) or columns (ji). The four split orders measured 4.91 (ij_ij), 1.07 (ij_ji), 1.00 (ji_ij) and 0.57 (ji_ji) GFLOP/s, against 5.04 for the fused kernel.

The order matters because NumPy stores A row by row in memory. Reading along a row uses every value in each 128-byte cache line that is loaded, while reading down a column needs a new cache line for every value, since neighbouring values in a column are 32 KiB apart. Each phase that reads down columns makes the version slower.

The fused kernel barely beats the best split order (5.04 vs 4.91). At this stage the chain of dependent additions limits performance, not memory, so reading A twice costs little extra yet. Two other fused variants, with the column loop on the outside or with both inner loops merged into one, are not valid: each y update would use a `tmp[i]` that has only been summed up to the current column, so only the last element of y would be correct.

### 3- Compiler flags (Baseline 3, 15.59 GFLOP/s, 3.1×)

```python
@njit(fastmath=True)
def atax_fused_opt_flags_3(M, N, A, x, y, tmp):
    ...  # same loops as Baseline 1
```

`fastmath=True` allows the compiler to reorder floating-point operations. That lets it split the dot product's single running sum into several independent partial sums and process several elements at once with vector (SIMD) instructions. It also allows fused multiply-add instructions.

The split ij_ij version gains almost as much (15.20 GFLOP/s), even though it reads A twice. The roofline measurement shows that one core can move about 121 GB/s to and from main memory, while the serial fused version at 15.59 GFLOP/s needs an estimated 31 GB/s (15.59 × 2), about a quarter of that. The serial versions are therefore not limited by memory bandwidth.

### 4- Parallel and blocked split loops (Baselines 4 and 5)

```python
@njit(parallel=True, fastmath=True)
def atax_parallel_split_ij_ij_4(M, N, A, x, y, tmp):
    ...                          # tmp phase: prange over rows
    for i in range(M):           # y phase
        for j in prange(N):      # threads started once per row
            y[j] = y[j] + A[i, j] * tmp[i]
```

Parallelizing the split loops did not work well. In the ij_ij version, the y phase can only be parallelized inside the row loop, so threads are started and synchronized 4096 times per call and it dropped to 0.37 GFLOP/s. The ij_ji version (3.42 GFLOP/s at 5 threads, the best count in its thread sweep) parallelizes over columns, so each thread reads down columns. Blocking the y phase by columns (blocks of 256 columns) improved on the column-reading versions, reaching 3.58 GFLOP/s single threaded (against 1.31 for the fastmath ij_ji split) and 8.37 in parallel (against 3.42), but stayed far below both the single-threaded ij_ij split (15.20) and the fused kernel.
 
There is also a structural reason to drop the split loops: they read A twice, so their memory limit (about 33.8 GFLOP/s) is half that of the fused kernel. The rest of the work builds on the fused loop.

### 5- Local accumulator (Baseline 6, 16.26 GFLOP/s, +4%)

```python
@njit(fastmath=True)
def atax_fused_local_6(M, N, A, x, y, tmp):
    for i in range(M):
        t = 0.0
        for j in range(N):
            t += A[i, j] * x[j]
        tmp[i] = t
        for j in range(N):
            y[j] = y[j] + A[i, j] * t
```

The dot product now sums into a local variable `t` instead of reading and writing `tmp[i]` on every iteration, and the y phase uses `t` instead of `tmp[i]`. This is the step that the compiler's LocalAccumulator pass reproduces (Section 5.4).

### 6- `np.dot` (Baseline 7, 8.45 GFLOP/s, rejected)

```python
for i in range(M):
    t = np.dot(A[i, :], x)  # row i of A dotted with x
    ...
```

Replacing the tmp phase with `np.dot` halved performance. The most likely cause is that the BLAS dot-product routine is called once per row, 4096 times per atax call, with call and setup overhead each time.

### 7- Parallel fused loop with private copies of y (Baseline 8, 47.81 GFLOP/s, 2.9×)

```python
@njit(parallel=True, fastmath=True)
def atax_parallel_fused_private_8(M, N, A, x, y, tmp):
    nt = numba.get_num_threads()
    rows_per = (M + nt - 1) // nt
    y_priv = np.zeros((nt, N))           # one private copy of y per thread
    for t_id in prange(nt):
        i0 = t_id * rows_per
        i1 = min(i0 + rows_per, M)
        for i in range(i0, i1):
            t = 0.0
            for j in range(N):
                t += A[i, j] * x[j]
            for j in range(N):
                y_priv[t_id, j] += A[i, j] * t
    for j in range(N):                   # add the private copies into y
        s = 0.0
        for t_id in range(nt):
            s += y_priv[t_id, j]
        y[j] = s
```

The fused loop cannot simply be run in parallel over rows, because every row adds into every element of y, and threads working on different rows would overwrite each other's updates. Instead, each thread takes an equal share of the rows and adds into its own private copy of y (its row of `y_priv`), and the copies are added together at the end.

This step gave the second-largest gain after compiling, close to fastmath's 3.1×. The serial fused code is not limited by memory bandwidth (see step 3- above), so running it on more cores multiplies the work done per second. At 47.8 GFLOP/s its estimated memory traffic is about 96 GB/s, 71% of the measured bandwidth.

**Thread-count sweep.** Baseline 8 measured 13.53 GFLOP/s on 1 thread, 23.41 on 2, 30.41 on 3, 34.63 on 4 and 37.93 on 5, then flattened: 40.31 on 8, 41.23 on 10, 42.07 on 11 (the best) and 41.47 on 12. The gain is already less than linear from the start (1.73× on 2 threads, 2.25× on 3). At 5 threads the estimated memory traffic is about 76 GB/s, 56% of the measured bandwidth, so by this estimate the flattening begins before the bandwidth limit is reached. The cause of the flattening was not isolated. The difference between 11 and 12 threads is within the run-to-run variation.
Results:
[table](../../benchmarks/testing_output/thread_sweep_8_20261206_195440.txt),
[csv](../../benchmarks/testing_output/thread_sweep_8_20261206_195440.csv),
[plot](../../benchmarks/testing_output/thread_sweep_8_20261206_195440.png).

### 8- Row blocking (Baseline 8.5, 48.40 GFLOP/s)

```python
for r0 in range(i0, i1, bs):          # bs = 10 rows per block
    r1 = min(r0 + bs, i1)
    for i in range(r0, r1):           # tmp phase for the whole block
        ...                           # dot product into t_blk[i - r0]
    for i in range(r0, r1):           # y phase for the same rows, re-read from cache
        ...
```

Each thread now works through its rows in blocks of 10: all 10 dot products first, then all 10 y updates. Rows of A sit one after another in memory, so the tmp phase of a block reads 320 KiB in one unbroken stretch, which the hardware prefetcher handles well. Without blocking, the reads alternate between a new row from main memory and the previous row from cache, so each unbroken read from main memory is only one row long. The cost is that each row must stay in cache until the y phase re-reads it, which now happens after 10 rows of work instead of one.

In the full run, blocking gained only 1.2%, which is within the run-to-run variation. Within the block-size sweep, where the versions run back to back, 10 rows per block was 9% faster than one row per block (48.26 vs 44.31 GFLOP/s).

**Block-size sweep.** Apart from 16 rows, results were flat from 2 to 20 rows per block (45.5–48.3 GFLOP/s, best at 10), so some blocking helps slightly but the exact size barely matters. From 24 rows, performance fell steadily (44.57 at 24, 39.44 at 32, 29.29 at 64). The likely reason is that each thread's block (rows × 32 KiB) has to stay in cache until its y phase: if 5 of the 11 threads run on efficiency cores, at 24 rows they need about 3.75 MiB together, close to the 4 MiB cache those cores share, and larger blocks get pushed out and read from main memory a second time. The result at 16 rows (29.38) is an outlier, since 14 and 20 rows were both normal.
Results:
[table](../../benchmarks/testing_output/block_size_sweep_8_5_20261206_200227.txt),
[csv](../../benchmarks/testing_output/block_size_sweep_8_5_20261206_200227.csv),
[plot](../../benchmarks/testing_output/block_size_sweep_8_5_20261206_200227.png).

### 9- Unroll and jam (Baseline 10, 47.04 GFLOP/s)

```python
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
                ...
            # y phase for the same rows, re-read from cache, 5 rows at a time
            for i in range(r0, r5, 5):
                ...
                for j in range(N):
                    # one load and store of y_priv[t_id, j] covers all 5 rows
                    y_priv[t_id, j] += A[i, j] * t0 + A[i + 1, j] * t1 \
                                     + A[i + 2, j] * t2 + A[i + 3, j] * t3 \
                                     + A[i + 4, j] * t4
```

Unrolling the row loop by 5 and merging ("jamming") the five copies of each inner loop means 5 rows are processed together in both phases. The intended benefits were that each `x[j]` is loaded once per 5 rows, each element of `y_priv` is read and written once per 5 rows, and the processor gets 5 independent sums to work on at once. The costs are that the 5 rows are read side by side, which removes the long unbroken read that blocking created, and that rows 32 KiB apart probably compete for the same parts of the L1 cache.

In the full run this version was 2.8% slower than Baseline 8.5, which is within the run-to-run variation. The unroll sweep, which runs the same blocked code with different factors back to back, shows unrolling by 5 is 9% faster than no unrolling (48.07 vs 43.96 GFLOP/s).

**Unroll-and-jam sweep.** Only factors that divide the block size of 10 were tested (1, 2, 5 and 10), otherwise every block would end with leftover rows processed one at a time. The results were 43.96, 46.81, 48.07 and 39.93 GFLOP/s. The drop at 10 is likely because 10 sums plus the loaded values need more registers than the processor has, and because 10 rows are read side by side.
Results:
[table](../../benchmarks/testing_output/unroll_sweep_10_20261206_200929.txt),
[csv](../../benchmarks/testing_output/unroll_sweep_10_20261206_200929.csv),
[plot](../../benchmarks/testing_output/unroll_sweep_10_20261206_200929.png),
[code timed](../../benchmarks/testing_output/unroll_sweep_10_20261206_200929_generated_code.py).

### 10- Each thread zeroes its own copy of y (Baseline 12, 50.20 GFLOP/s, +6.7%)

```python
y_priv = np.empty((nt, N))        # allocated, not zeroed
for t_id in prange(nt):
    y_priv[t_id, :] = 0.0         # each thread zeroes its own row
    ...
```

Baseline 10 creates `y_priv` with `np.zeros` before the main parallel loop. Numba's documentation lists `np.zeros` among the operations it runs in parallel under `parallel=True`, so the zeroing runs as its own parallel loop before the main one. Baseline 12 allocates `y_priv` with `np.empty` and each thread zeroes its own row inside the main loop, so that extra parallel loop is gone. This is most likely the source of the gain.

### 11- 5×2 microkernel (Baseline 12.5, 50.32 GFLOP/s)

```python
for j in range(0, n2, 2):
    xa = x[j]
    xb = x[j + 1]
    a0 += A[i, j] * xa             # even columns
    b0 += A[i, j + 1] * xb         # odd columns
    ...                            # same for rows i + 1 to i + 4
```

The microkernel gives each of the 5 rows two running sums, one for even and one for odd columns, so the tmp phase has 10 independent sums instead of 5. It made no measurable difference (+0.2%). Unroll and jam already provides 5 independent sums and fastmath lets the compiler add more.

### 12- Removing blocking and the microkernel (Baseline 13, 51.35 GFLOP/s, best)

```python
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
```

The best measured version is Baseline 8 plus per-thread zeroing plus unroll and jam by 5, without row blocking or the microkernel. Each group of 5 rows does its dot products and then its y update immediately, so rows only wait in cache while their own group of 5 goes through the tmp phase, rather than a whole block of 10. That is the likely reason it is slightly faster than Baseline 12.
 
At 51.354 GFLOP/s its estimated memory traffic is about 103 GB/s, 76% of the roofline limit. It is 4229× faster than pure Python, 10.2× faster than naive Numba and 3.1× faster than the fastest single-threaded version (Baseline 9, 16.38 GFLOP/s). However, the whole top group (Baselines 12, 12.5, 13, 14, 15, 16 and 19) falls between 50.2 and 51.4 GFLOP/s, inside the run-to-run variation, and Baseline 14, which has no unrolling at all, reaches 50.79. With this measurement method, Baseline 13 is the best measured result, but the top versions cannot be separated. The essential components are the parallel loop with private copies of y and per-thread zeroing.

### 13- Comparison with BLAS (21.97 GFLOP/s)

```python
def atax_blas_dgemv_11(M, N, A, x, y, tmp):
    At = A.T  # column-major view of A, no copy
    dgemv(1.0, At, x, beta=0.0, y=tmp, trans=1, overwrite_y=1)  # tmp = A x
    dgemv(1.0, At, tmp, beta=0.0, y=y, trans=0, overwrite_y=1)  # y = A^T tmp
```

The BLAS version calls SciPy's `dgemv` (using Apple Accelerate on the test machine) twice. BLAS expects column-major matrices, and `A.T` is a column-major view of the same memory, which avoids SciPy copying A on every call. The two calls read A twice, so this version's limit is about 33.8 GFLOP/s, and it reaches 65% of that. The fused hand-written loop is faster primarily because it reads A only once.

### Summary

The progression that led to the best version was:
 
1. a correct but slow Python kernel, already in fused form,
2. compiling with Numba to remove interpreter overhead,
3. keeping loop orders that read along rows, and keeping the fused loop,
4. `fastmath=True`, so the compiler can reorder and vectorize the sums,
5. a local accumulator for each row's dot product,
6. a parallel fused loop with a private copy of y per thread,
7. each thread zeroing its own copy, and
8. grouping rows (row blocking, unroll and jam), which had small effects. The best measured version uses unroll and jam by 5 without blocking.

The full results, copied from the benchmark output, are:
 
| Baseline Implementation | GFLOP/s | Abs Speedup | Rel Speedup | Correct |
| :--- | :--- | :--- | :--- | :--- |
| 0_python_naive | 0.012 | 1.00x | 1.00x | PASS |
| 1_numba_naive | 5.042 | 415.24x | 415.24x | PASS |
| 2_split_ij_ij | 4.914 | 404.68x | 0.97x | PASS |
| 2_split_ij_ji | 1.069 | 88.01x | 0.22x | PASS |
| 2_split_ji_ij | 1.005 | 82.77x | 0.94x | PASS |
| 2_split_ji_ji | 0.569 | 46.90x | 0.57x | PASS |
| 3_fastmath_fused | 15.586 | 1283.66x | 27.37x | PASS |
| 3_fastmath_split_ij_ji | 1.305 | 107.50x | 0.08x | PASS |
| 3_fastmath_split_ij_ij | 15.199 | 1251.78x | 11.64x | PASS |
| 4_simple_parallel_split_ij_ji | 3.423 | 281.89x | 0.23x | PASS |
| 4_simple_parallel_split_ij_ij | 0.368 | 30.31x | 0.11x | PASS |
| 5_blocked_split | 3.576 | 294.50x | 9.72x | PASS |
| 5_blocked_parallel_split | 8.373 | 689.58x | 2.34x | PASS |
| 6_local_fused | 16.257 | 1338.95x | 1.94x | PASS |
| 6_local_split_ij_ij_blocked | 1.786 | 147.08x | 0.11x | PASS |
| 6_local_parallel_split_ij_ij_blocked | 6.790 | 559.23x | 3.80x | PASS |
| 7_np_dot_fused | 8.446 | 695.59x | 1.24x | PASS |
| 8_parallel_fused | 47.809 | 3937.50x | 5.66x | PASS |
| 8.5_parallel_fused_blocked | 48.399 | 3986.06x | 1.01x | PASS |
| 9_unroll5_fused | 16.379 | 1348.95x | 0.34x | PASS |
| 10_parallel_unroll5_fused | 47.044 | 3874.46x | 2.87x | PASS |
| 12_parallel_unroll5_ypriv | 50.201 | 4134.52x | 1.07x | PASS |
| 12.5_parallel_unroll5_microkernel | 50.323 | 4144.57x | 1.00x | PASS |
| 13_parallel_unroll5_ypriv | 51.354 | 4229.44x | 1.02x | PASS |
| 14_parallel_fused_ypriv | 50.786 | 4182.68x | 0.99x | PASS |
| 15_parallel_fused_padded | 50.957 | 4196.73x | 1.00x | PASS |
| 16_parallel_fused_rowcombine | 50.945 | 4195.77x | 1.00x | PASS |
| 17_parallel_tiled | 45.909 | 3781.02x | 0.90x | PASS |
| 18_parallel_tiled_microkernel | 46.570 | 3835.45x | 1.01x | PASS |
| 19_parallel_unroll5_microkernel | 50.581 | 4165.83x | 1.09x | PASS |
| 20_parallel_unroll5_parcombine | 49.203 | 4052.28x | 0.97x | PASS |
| 21_parallel_fused_pool | 43.107 | 3550.26x | 0.88x | PASS |
| 22_parallel_unroll5_pipelined | 40.739 | 3355.18x | 0.95x | PASS |
| blas_dgemv | 21.965 | 1808.98x | 0.54x | PASS |
 
Note. Numbers were obtained on an Apple M3 Pro (6 performance and 6 efficiency cores, 18 GB memory)
with M = N = 4096. Abs Speedup is relative to pure Python and Rel Speedup is relative to the row
above. Split parallel versions ran with 5 threads, fused parallel versions with 11 and the work pool
(Baseline 21) with 8. The raw output is in
[file_full_output_raw.txt](../../benchmarks/testing_output/file_full_output_raw.txt).

### Why these steps worked

In the serial versions, memory bandwidth is not the limit (step 3-), and the steps that made each core's work cheaper paid off: compiling (415×) and fastmath (3.1×). Running the fused loop on all cores with private copies of y (2.9×) multiplied the work done per second, and the best versions reach an estimated 74–76% of the measured bandwidth. Per-thread zeroing (6.7%) removed a separate parallel loop that zeroed the private copies, which is most likely the source of its gain (step 10-). Changes aimed at computation or cache reuse (row blocking, unroll and jam and the microkernel) changed the full-run results by only a few percent.

## 4. Other versions tried

These versions were not on the path to the best version. Baselines 3 to 5 and 12.5 are covered in Section 3.

| Baseline | Change | GFLOP/s | Notes |
|---|---|---|---|
| 6 split (single threaded / parallel) | split loops with a local accumulator, `tmp[i]` loaded once per row, and the y phase blocked by 64 columns | 1.786 / 6.790 | slower than Baseline 5 (3.576 / 8.373), but the block size also changed (64 instead of 256 columns), so the effect of the other two changes is not known |
| 9 | single-threaded unroll and jam by 5, with row blocking (10 rows per block) | 16.379 | the fastest single-threaded version, within 1% of Baseline 6 |
| 14 | Baseline 8 + per-thread zeroing | 50.786 | top group, the structure the compiler reproduces (Section 5) |
| 15 | Baseline 14 + `y_priv` rows padded to a multiple of 128 bytes + row blocking (10 rows per block) | 50.957 | the padding changes nothing at N = 4096, which is already a multiple of 16 doubles (128 bytes), so this is Baseline 14 with row blocking |
| 16 | Baseline 15 + adding the private copies into y one whole copy at a time | 50.945 | no measurable change |
| 17 | Baseline 12 + column tiling (blocks of 1024 columns) | 45.909 | see below |
| 18 | Baseline 17 + 5×2 microkernel in the dot products | 46.570 | 1.4% above Baseline 17 |
| 19 | Baseline 12.5 without row blocking | 50.581 | top group |
| 20 | Baseline 13 + adding the private copies in a second parallel loop | 49.203 | 4.2% below Baseline 13, within the run-to-run variation |
| 21 | Baseline 12 + work pool | 43.107 | see below |
| 22 | Baseline 13 + software pipelining | 40.739 | see below |
 
**Column tiling (Baselines 17 and 18).** Baseline 17 processes each block of 10 rows in column blocks of 1024 columns, so that the slices of `x` and `y_priv` a block uses can stay in the L1 cache. With the column block size set to N, it would do the same work in the same order as Baseline 12, apart from a few extra operations per row. The drop from 50.20 to 45.91 GFLOP/s therefore most likely comes from the column tiling, which changes two things: each row's dot product is built up in 4 parts, with the partial sum stored in `t_blk` between parts, and each row is read in 8 KiB pieces instead of in one stretch.

**Work pool (Baseline 21).** The rows are split into chunks of 240, and `numba.set_parallel_chunksize(1)` asks Numba to hand the chunks out one at a time as threads finish, so that faster cores can process more chunks. Each thread adds into the private copy chosen by `numba.get_thread_id()`. It reached 43.11 GFLOP/s, 14% below Baseline 12. It also differs from Baseline 12 in three other ways:
 
- it ran with 8 threads instead of 11
- it zeroes all private copies in a separate parallel loop before the main one, because a thread cannot know in advance which chunks it will get (the same kind of loop that step 10- removed)
- its `y_priv` has one row for every possible thread, and all of them are added into y

**Software pipelining (Baseline 22).** This version does the y update for one group of 5 rows and the dot products for the next group in the same loop, to spread main-memory reads evenly instead of in bursts. Each iteration of that loop reads from 10 rows of A: 5 being re-read for their y update and 5 read for the first time. It reached 40.74 GFLOP/s, 21% below Baseline 13. Baseline 13 was already parallelized though which likely already led to spread out main-memory reads rather than doing all reads in bursts. So Baseline 22 added additional cache competition without much room for gains in the spreading of main-memory reads.

## 5. Automation

The second part of this work makes `swiftpack` handle the unchanged PolyBench atax kernel and adds passes that automate the optimizations that mattered most.

### 5.1 Search space
 
The manual optimization explored the following options:
 
| Optimization | Options | Count |
|---|---|---|
| Numba | off / on | 2 |
| Loop structure | split / fused | 2 |
| Loop order | ij-ij, ij-ji, ji-ij, ji-ji | 4 |
| fastmath | off / on | 2 |
| Parallel | off / on | 2 |
| Thread count | 1–12 | 12 |
| Local variable for the sum | off / on | 2 |
| `np.dot` | off / on | 2 |
| Per-thread zeroing | off / on | 2 |
| Row blocking | off, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32, 48, 64 | 14 |
| Column blocking | off, 64, 256 | 3 |
| Unroll-and-jam factor | 1 (off), 2, 5, 10 | 4 |
| Microkernel | off / on | 2 |
| Column tiling | off, blocks of 1024 | 2 |
| Padded `y_priv` rows | off / on | 2 |
| Adding the copies into y | element by element, one copy at a time, in parallel | 3 |
| Work scheduling | fixed shares / work pool | 2 |
| Software pipelining | off / on | 2 |
 
The total search space is 2 · 2 · 4 · 2 · 2 · 12 · 2 · 2 · 2 · 14 · 3 · 4 · 2 · 2 · 2 · 3 · 2 · 2 = 99,090,432 combinations. This is an upper bound, since not every combination is valid; for example, loop order only applies to split loops. In the data reported here, fewer than 80 configurations were measured: the 33 versions in the full benchmark run (excluding BLAS) and the 42 configurations in the four sweeps, some of which overlap. The compiler's atax schedule (Section 5.6) has a smaller space: an unroll factor for the y loop, parallelizing the y loop on or off, private copies on or off, and the thread count.

### 5.2 Goal and scope
 
The goal was to run `swiftpack` on the unchanged PolyBench kernel, changing only what atax needed but keeping every pass generic. Only the atax schedule and the demo script are specific to atax.
 
[atax_demo.py](../../demos/atax_demo.py) holds the kernel, which zeroes y and tmp itself, like the PolyBench kernel. For each schedule, the demo:

- prints which passes applied (and, with `--show-code`, the generated code)
- checks y and tmp against NumPy at 37×29, 100×100 and 130×97 with Numba's bounds checking on, so any out-of-range access raises an error instead of silently corrupting memory. None of these sizes is a multiple of 32 (the default schedule's tile and unroll size), and 29 and 97 are not multiples of 4 (the factor the demo uses to unroll the y loop)
- times the kernel like `measure()` in `atax_bench.py`: one warm-up call, then the average of 9 calls, each including the zeroing of y and tmp

The demo's "plain Numba" version is the unchanged kernel compiled with the same Numba options as the compiler's output (`parallel=True, fastmath=True`), so the passes are the only difference. It corresponds to Baseline 3, and its 14.5–15.7 GFLOP/s across three runs is within the run-to-run variation of Baseline 3's 15.59.

### 5.3 What happened on atax originally

Each pass first checks whether it is legal (several of these checks use the repository's data-dependence graph, `ddg.py`) and is skipped and logged as ILLEGAL if not. The default `AutoTileAndParallelizeScheduler` is written for matrix multiplication's loops `i`, `j` and `k`: LocalValueNumbering (LVN), exchange `j` and `k`, tile `i` by 32, unroll `j` by 32, parallelize `k`. On atax, LVN and tiling applied, exchanging `j` and `k` and parallelizing `k` were skipped (atax has no `k`), and unrolling `j` by 32 applied to both inner loops, since both are named `j`. The result was single-threaded. These problems stood in the way:

| Problem | Effect on atax |
|---|---|
| LoopUnrolling has no leftover loop | reads and writes past the end of the arrays when N is not a multiple of the unroll factor |
| Passes pick loops by name | both `j` loops always change together |
| No pass can parallelize the row loop | every row adds into all of y |
| LoopExchange on `i` and `j` | reported as applied, but nothing changed |
| After LVN, the y loop cannot be parallelized | the dependence graph treats LVN's temporary variables as carried between iterations |

### 5.4 New transformations

#### Transformation 1: LoopRename

**Description.** Gives loops that share a loop-variable name their own names, so later passes can target one loop. In atax, the two `j` loops become `j1` (tmp phase) and `j2` (y phase). It stands in for changing every pass to select loops by position. Without it, parallelizing the y loop is rejected because of the first `j` loop.

**Legality.** There must be exactly one new name per loop with that name, the new names must differ from each other and must not already be used in the function, and the old name must not appear outside those loops (Python keeps a loop variable's last value after the loop).

#### Transformation 2: LocalAccumulator

**Description.** Reproduces Baseline 6. For a loop that repeatedly updates one array element `X[idx]`, it loads `acc = X[idx]` before the loop, uses `acc` in the loop body, and stores `X[idx] = acc` after the loop. It then carries `acc` forward: the statements that follow in the same block read `acc` instead of `X[idx]`, so in atax the y loop uses the local sum instead of reading `tmp[i]` on every iteration, as in Baseline 6. LVN cannot do this, because it works on one block, such as one loop body, at a time and starts with an empty table in each one. On atax, after LoopRename and LVN, this part of the generated code is:

```python
tmp[i] = 0.0
__swiftpack_acc_0 = tmp[i]
for j1 in range(N):
    __swiftpack_lvn_1 = __swiftpack_acc_0 + A[i, j1] * x[j1]
    __swiftpack_acc_0 = __swiftpack_lvn_1
tmp[i] = __swiftpack_acc_0
for j2 in range(N):
    __swiftpack_lvn_2 = y[j2] + A[i, j2] * __swiftpack_acc_0
    y[j2] = __swiftpack_lvn_2
```

**Legality.** The loop must write `X[idx]`, every use of `X` in the loop must be exactly `X[idx]`, no variable used in `idx` (including the loop variable) may change inside the loop, and `X` itself must not be reassigned. Carrying `acc` forward stops at the first statement that writes any element of `X`, changes a variable used in `idx`, or uses `X` on its own (for example, passes it to a function). Like the rest of `swiftpack`, this assumes that arrays with different names do not share memory.

#### Transformation 3: PrivateCopyParallelism

**Description.** Reproduces Baseline 14 (Baseline 8 with per-thread zeroing). It parallelizes a loop whose iterations add into shared array elements, by giving each thread a private copy of each such array:

1. the iterations are split into one chunk per thread
2. the copies are allocated with the original array's shape and type
3. each thread zeroes its own copy, then runs its chunk with `X[idx]` replaced by `X_priv[t, idx]`
4. the copies are added into the original array with plain loops, one per index dimension, rather than whole-array additions such as `y += y_priv[t]`, which Numba may turn into a separate parallel loop for each copy.

The number of threads can be given as an option or read from Numba at run time. The copies' sizes come from the array itself (`y.shape`), not from atax's `M` and `N`, so the pass is not specific to atax. The generated code uses NumPy and Numba's thread count, which `compiler.py` now makes available to compiled functions in the same way it already provides `prange`.

**Legality.** The loop must be a `range` loop with a positive constant step and no `break` or `return`. Every array written in the loop must either be owned by each iteration (always used with the same index, one dimension of which is the loop variable plus or minus a constant, like `tmp[i]`), or only be added into (`X[idx] = X[idx] + e`, `X[idx] += e`, or the two-line form LVN produces). Additions can be regrouped, so each thread can add into its own copy and the copies can be summed at the end. The result differs only in rounding, the same kind of reordering fastmath already allows. Every scalar assigned in the loop must be private to each iteration, and at least one array must be only added into. The pass rejects loops that read a partial sum, keep a scalar running sum, read a neighbouring element (a stencil), overwrite instead of add, multiply instead of add, or contain `break`. It also rejects matrix multiplication's `i` loop, because each iteration already owns its elements of the result, so plain LoopParallelism applies.

### 5.5 Fixes to existing passes

**LoopUnrolling: leftover loop.** *Description:* the unrolled loop now stops at the last full group of iterations, `end = start + (max(0, stop - start) // (step · factor)) · (step · factor)`, and an untouched copy of the loop runs the rest, `range(end, stop, step)`. *Legality:* unchanged. `apply` now leaves loops whose step is not a positive constant unchanged, because the leftover loop cannot be computed for them. The pipeline still logs these as applied.

**LoopParallelism: private scalars and a direct array check.** *Description:* the dependence graph treats every scalar as carried by every loop, so LVN's temporary variables blocked the y loop, which is legal to parallelize. *Legality:* two changes.

- A scalar that each iteration writes before reading, and that is not read after the loop, is now treated as private and no longer blocks the loop. A scalar read before it is written, such as a running sum, still does.
- This alone wrongly allowed parallelizing the row loop `i`. Once LVN splits `y[j] = y[j] + ...` into two lines, the dependence graph no longer sees that row `i + 1` reads what row `i` wrote, because it only looks at earlier statements in program order. So a loop is now also rejected if an array written in it is accessed with an index that does not give each iteration its own element, or with two different index expressions. "Its own element" means one dimension of the index is the loop variable plus or minus a constant. Just using the loop variable is not enough, since `y[i % 3]` uses `i` but different iterations reach the same element.

On atax after LVN, the y loop is now accepted and the `i` and `j1` loops are rejected. Rejecting `i` is correct, because every row adds into all of y, so running the rows in parallel as written would let threads overwrite each other's updates (step 7-). PrivateCopyParallelism is the pass that parallelizes `i`, by giving each thread its own copy of y. On matrix multiplication (loop order `i`, `k`, `j`) after LVN, `i` and `j` are accepted and `k` is rejected. A stencil, `a[i] = a[i - 1] + 1.0`, is now rejected, while the original code accepted it.

**LoopExchange: structural check.** *Description:* on atax, exchanging `i` and `j` was reported as applied but changed nothing, because `apply` can only swap perfectly nested loops. *Legality:* the check now requires a loop over the first variable whose whole body is a single loop over the second, with an inner range that does not depend on the outer variable, so atax correctly reports ILLEGAL.

### 5.6 The atax schedule

`AtaxScheduler` applies LoopRename (`j` to `j1` and `j2`), LVN and LocalAccumulator on `j1`, with three optional extras: unrolling `j2`, parallelizing `j2`, and PrivateCopyParallelism on `i`. The demo runs six versions: plain Numba, the default schedule, the atax schedule, and the atax schedule with each extra. Three of these versions have a hand-written equivalent: plain Numba corresponds to Baseline 3, the atax schedule to Baseline 6, and the private-copies version to Baseline 14.

## 6. Performance evaluation

The final demo run (M = N = 4096, 11 threads, average of 9 calls) gave:

| Version | GFLOP/s | Correct |
|---|---|---|
| plain Numba (no passes) | 14.91 | PASS |
| default (matmul) schedule | 3.25 | PASS |
| atax schedule | 15.01 | PASS |
| atax schedule + unroll `j2` by 4 | 15.39 | PASS |
| atax schedule + parallel `j2` | 0.26 | PASS |
| atax schedule + private copies of y | 50.82 | PASS |
 
The default schedule is 4.6× slower than plain Numba. It copies both inner loop bodies 32 times and still reads and writes `tmp[i]` on every step, while tiling the row loop does not change the order of the work. A trimmed part of its generated code:
```python
for j in range(0, __swiftpack_unroll_end_0, 1 * 32):
    __swiftpack_lvn_1 = tmp[i] + A[i, j] * x[j]
    tmp[i] = __swiftpack_lvn_1
    __swiftpack_lvn_1 = tmp[i] + A[i, j + 1] * x[j + 1]
    tmp[i] = __swiftpack_lvn_1
    ...  # 32 copies in total
```

The atax schedule is level with plain Numba and 8% below Baseline 6, which was measured in a different run. Unrolling `j2` by 4 makes no measurable difference (15.39 vs 15.01). Parallelizing only `j2` puts the parallel loop inside the row loop, so a parallel loop is started 4096 times per call, which makes it the slowest version. The private-copies version is 3.4× faster than plain Numba. Its generated code is:
```python
def atax(A, x, y, tmp):
    __swiftpack_lvn_0 = A.shape
    M, N = __swiftpack_lvn_0
    for i in range(N):
        y[i] = 0.0
    __swiftpack_nt_0 = __swiftpack_get_num_threads()
    __swiftpack_iters_0 = max(0, (M - 0 + (1 - 1)) // 1)
    __swiftpack_chunk_0 = (__swiftpack_iters_0 + __swiftpack_nt_0 - 1) // __swiftpack_nt_0
    __swiftpack_priv_y_0 = __swiftpack_np.empty((__swiftpack_nt_0,) + y.shape, dtype=y.dtype)
    for __swiftpack_t_0 in prange(__swiftpack_nt_0):
        __swiftpack_priv_y_0[__swiftpack_t_0] = 0
        for i in range(0 + __swiftpack_t_0 * __swiftpack_chunk_0 * 1, min(0 + (__swiftpack_t_0 + 1) * __swiftpack_chunk_0 * 1, M), 1):
            tmp[i] = 0.0
            __swiftpack_acc_0 = tmp[i]
            for j1 in range(N):
                __swiftpack_lvn_1 = __swiftpack_acc_0 + A[i, j1] * x[j1]
                __swiftpack_acc_0 = __swiftpack_lvn_1
            tmp[i] = __swiftpack_acc_0
            for j2 in range(N):
                __swiftpack_lvn_2 = __swiftpack_priv_y_0[__swiftpack_t_0, j2] + A[i, j2] * __swiftpack_acc_0
                __swiftpack_priv_y_0[__swiftpack_t_0, j2] = __swiftpack_lvn_2
    for __swiftpack_t_0 in range(__swiftpack_nt_0):
        for __swiftpack_e0_0 in range(y.shape[0]):
            y[__swiftpack_e0_0] = y[__swiftpack_e0_0] + __swiftpack_priv_y_0[__swiftpack_t_0, __swiftpack_e0_0]
```

This has the same structure as Baseline 14: the rows are split into one equal chunk per thread, and each thread zeroes its own private copy of y and adds into it. The remaining differences are small:
 
- the generated code also writes `tmp[i]` for each row (Baseline 14 does not write `tmp`)
- it keeps the kernel's own loop that zeroes y, then adds the copies into y
- it adds one whole private copy at a time (like Baseline 16), while Baseline 14 adds all copies of each `y[j]` before moving to the next.

The comparison between the best hand-written code, the compiler's code and the best library code is:

| Implementation | GFLOP/s | Abs Speedup | Rel Speedup | Correct |
| :--- | :--- | :--- | :--- | :--- |
| best hand-written Numba code (Baseline 13) | 51.354 | 4229x | 1.00x | PASS |
| `swiftpack` (atax schedule + private copies of y) | 50.82 | 4185x | 0.99x | PASS |
| best library code (BLAS `dgemv`) | 21.965 | 1809x | 0.43x | PASS |

Abs Speedup is relative to pure Python (Baseline 0) and Rel Speedup is relative to the best hand-written code. The `swiftpack` result comes from the demo run rather than the main benchmark run, so it is subject to the run-to-run variation described in Section 2.4. Its hand-written equivalent, Baseline 14, measured 50.79 GFLOP/s.

## 7. Conclusion

The serial atax versions are not limited by memory bandwidth, and the two largest gains came from making each core's work cheaper: compiling with Numba (415×) and enabling fastmath (3.1×). Running the fused loop in parallel with a private copy of y per thread gave the next largest gain (2.9×), and per-thread zeroing added 6.7%. The best measured version reaches 51.35 GFLOP/s, 76% of the roofline limit for this kernel, although the top versions cannot be separated by these measurements. Changes aimed at computation or cache reuse changed the full-run results by only a few percent.
 
On the compiler side, `swiftpack` now handles the unchanged PolyBench kernel correctly, with fixes to three existing passes and three new generic passes. Its parallel version reaches 50.82 GFLOP/s, level with the hand-written Baseline 14 and within about 1% of the best measured result.