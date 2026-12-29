"""Runs swiftpack on the original PolyBench atax kernel (y = A^T (A x)).

For each schedule it:
  1. prints which passes were APPLIED or ILLEGAL (and the transformed code with --show-code),
  2. checks y and tmp against NumPy at sizes that are and aren't multiples of the
     unroll/tile sizes, with Numba's bounds checking on (so out-of-bounds accesses raise
     an IndexError instead of silently corrupting memory),
  3. times the compiled kernel and reports GFLOP/s (4MN flops per call).

Usage (from the repository root):
    python demos/atax_demo.py
    python demos/atax_demo.py --m 4000 --n 4000 --reps 9 --threads 11 --show-code
"""
import argparse
import ast
import inspect
import time

import numpy as np
from numba import njit, set_num_threads

from swiftpack import SwiftPackCompiler
from swiftpack.compiler import TransformationPipeline
from swiftpack.scheduler import AutoTileAndParallelizeScheduler, AtaxScheduler


# Original PolyBench atax kernel. It must be defined at module level in a .py file,
# because swiftpack reads the function's source code.
def atax(A, x, y, tmp):
    M, N = A.shape
    for i in range(N):
        y[i] = 0.0
    for i in range(M):
        tmp[i] = 0.0
        for j in range(N):
            tmp[i] = tmp[i] + A[i, j] * x[j]
        for j in range(N):
            y[j] = y[j] + A[i, j] * tmp[i]


SCHEDULES = {
    "default (matmul) schedule": AutoTileAndParallelizeScheduler(),
    "atax schedule": AtaxScheduler(),
    "atax schedule + unroll j2 by 4": AtaxScheduler(unroll_factor=4),
    "atax schedule + parallel j2": AtaxScheduler(parallel_y_loop=True),
    "atax schedule + private copies of y": AtaxScheduler(private_copies=True),
}

CHECK_SIZES = [(37, 29), (100, 100), (130, 97)]


def transformed_source(scheduler):
    """Runs the schedule's passes on the kernel and returns the transformed code as text."""
    tree = ast.parse(inspect.getsource(atax))
    transformed = TransformationPipeline(scheduler).execute(tree, verbose=False)
    return ast.unparse(transformed)


def make_inputs(M, N, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((M, N))
    x = rng.standard_normal(N)
    y = np.zeros(N)
    tmp = np.zeros(M)
    return A, x, y, tmp


def check(fn):
    """Returns a list of problems found (empty list means correct at every size)."""
    problems = []
    for M, N in CHECK_SIZES:
        A, x, y, tmp = make_inputs(M, N)
        try:
            fn(A, x, y, tmp)
        except Exception as e:
            problems.append(f"{M}x{N}: {type(e).__name__}: {e}")
            continue
        if not np.allclose(tmp, A @ x):
            problems.append(f"{M}x{N}: tmp WRONG")
        if not np.allclose(y, A.T @ (A @ x)):
            problems.append(f"{M}x{N}: y WRONG")
    return problems


def time_kernel(fn, M, N, reps):
    A, x, y, tmp = make_inputs(M, N)
    fn(A, x, y, tmp)  # first call compiles
    # Same timing method as measure() in benchmarks/atax_bench.py: average time over reps calls
    start = time.perf_counter()
    for _ in range(reps):
        fn(A, x, y, tmp)
    t = (time.perf_counter() - start) / reps
    return t, 4.0 * M * N / t / 1e9


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", type=int, default=1900)
    parser.add_argument("--n", type=int, default=2100)
    parser.add_argument("--reps", type=int, default=9)
    parser.add_argument("--threads", type=int, default=None,
                        help="number of threads Numba uses (default: Numba's own default)")
    parser.add_argument("--show-code", action="store_true",
                        help="print the transformed code for each schedule")
    args = parser.parse_args()
    if args.threads is not None:
        set_num_threads(args.threads)

    results = []

    # Reference: the same kernel compiled by Numba with no swiftpack passes
    plain = njit(parallel=True, fastmath=True)(atax)
    plain_check = njit(parallel=True, fastmath=True, boundscheck=True)(atax)
    problems = check(plain_check)
    t, gflops = time_kernel(plain, args.m, args.n, args.reps)
    results.append(("plain Numba (no passes)", problems, t, gflops))

    for name, scheduler in SCHEDULES.items():
        print("=" * 70)
        print(name)
        print("=" * 70)

        compiler = SwiftPackCompiler(scheduler, {"parallel": True, "fastmath": True})
        fn = compiler(atax)
        if args.show_code:
            print(transformed_source(scheduler))

        print("(compiling again with boundscheck=True for the correctness check)")
        check_compiler = SwiftPackCompiler(
            scheduler, {"parallel": True, "fastmath": True, "boundscheck": True})
        problems = check(check_compiler(atax))

        t, gflops = time_kernel(fn, args.m, args.n, args.reps)
        results.append((name, problems, t, gflops))

    print()
    print(f"Results at M={args.m}, N={args.n} (average of {args.reps} runs)")
    print(f"{'version':<38} {'correct':<9} {'time (ms)':>10} {'GFLOP/s':>9}")
    for name, problems, t, gflops in results:
        status = "yes" if not problems else "NO"
        print(f"{name:<38} {status:<9} {t * 1e3:>10.3f} {gflops:>9.2f}")
    for name, problems, _, _ in results:
        for p in problems:
            print(f"  {name}: {p}")


if __name__ == "__main__":
    main()