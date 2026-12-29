import ast
from typing import Any, Dict, List, Tuple, Type
from swiftpack.transformation import Transformation
from swiftpack.loop_exchange import LoopExchange
from swiftpack.loop_tiling import LoopTiling
from swiftpack.loop_parallelism import LoopParallelism
from swiftpack.loop_unrolling import LoopUnrolling
from swiftpack.lvn import LocalValueNumbering
from swiftpack.local_accumulator import LocalAccumulator
from swiftpack.loop_rename import LoopRename
from swiftpack.private_copy_parallelism import PrivateCopyParallelism

class Scheduler:
    """Analyzes the input AST and produces an ordered sequence of transformations."""

    def schedule(self, tree: ast.AST) -> List[Tuple[Type[Transformation], Dict[str, Any]]]:
        """Returns array of tuples: [(TransformationClass, kwargs_dict), ...]"""
        raise NotImplementedError



# ===========================================================================
# Concrete Schedulers
# ===========================================================================

class AutoTileAndParallelizeScheduler(Scheduler):
    """Custom schedule generator for standard Matrix Multiplication kernels."""

    def schedule(self, tree: ast.AST) -> List[Tuple[Type[Transformation], Dict[str, Any]]]:
        return [
            # 1. Apply local value numbering and optimization within each basic block
            (LocalValueNumbering, {"directive": "lvn"}),
            # 2. Reorder loops from IJK -> IKJ for cache locality
            (LoopExchange, {"target_loops": ("j", "k")}),
            # 3. Block/Tile nested iteration space
            (LoopTiling, {"target_loop": "i", "tile_size": 32}),
            # 4. Unroll loop 'j' for better instruction-level parallelism
            (LoopUnrolling, {"loop_var": "j", "factor": 32}),
            # 5. Parallelize loop 'i' loop across CPU cores
            (LoopParallelism, {"loop_var": "k"}),
        ]


class AtaxScheduler(Scheduler):
    """Custom schedule generator for the PolyBench atax kernel (y = A^T (A x))."""

    def __init__(self, unroll_factor: int = None, parallel_y_loop: bool = False,
                 private_copies: bool = False, num_threads: int = None):
        self.unroll_factor = unroll_factor
        self.parallel_y_loop = parallel_y_loop
        self.private_copies = private_copies
        self.num_threads = num_threads

    def schedule(self, tree: ast.AST) -> List[Tuple[Type[Transformation], Dict[str, Any]]]:
        plan = [
            # 1. Give the two 'j' loops their own names: j1 (dot product into tmp), j2 (update of y)
            (LoopRename, {"loop_var": "j", "new_names": ("j1", "j2")}),
            # 2. Apply local value numbering and optimization within each basic block
            (LocalValueNumbering, {"directive": "lvn"}),
            # 3. Keep tmp[i] in a local accumulator during the dot product loop
            (LocalAccumulator, {"loop_var": "j1"}),
        ]
        if self.unroll_factor is not None:
            # 4. Unroll the y update loop for better instruction-level parallelism
            plan.append((LoopUnrolling, {"loop_var": "j2", "factor": self.unroll_factor}))
        if self.parallel_y_loop:
            # 5. Parallelize the y update loop (each y[j2] is independent within one row)
            plan.append((LoopParallelism, {"loop_var": "j2"}))
        if self.private_copies:
            # 6. Parallelize the row loop 'i', giving each thread a private copy of y
            plan.append((PrivateCopyParallelism, {"loop_var": "i", "num_threads": self.num_threads}))
        return plan