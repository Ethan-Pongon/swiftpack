import ast
from swiftpack.transformation import Transformation
from swiftpack.ddg import generate_ddg, generate_ddg_with_vectors


class LoopParallelism(Transformation):
    """Parallelizes a target loop by checking DDG for loop-carried dependencies and transforming range to prange."""

    def check_legality(self, tree: ast.AST, loop_var: str = 'i') -> bool:
        """
        Verifies the legality of parallelizing a loop. A loop can be parallelized
        if and only if it carries no loop-carried dependencies. That is, for every
        dependence vector, the distance component corresponding to the target loop
        must be 0 (or loop-independent). Non-zero distances indicate cross-iteration
        hazards that cause race conditions if parallelized.
        """
        ddg = generate_ddg_with_vectors(tree)
        found_loop = False
        print(f"[LoopParallelism] Checking legality for loop variable '{loop_var}'...")
        # print ddg edges and their distance vectors for debugging
        for u, v, data in ddg.edges(data=True):
            dist = data.get('distance_vector')
            dir = data.get('direction_vector')
            print(f"Edge from {u} to {v}: distance_vector={dist}, direction_vector={dir}")

        # Scalars that each iteration of the target loop writes before reading are private
        # to that iteration (e.g., LVN temporaries), so they carry no dependence across it
        private_scalars = self.find_private_scalars(tree, loop_var)
        if private_scalars is None:
            return False

        # The DDG misses array recurrences split across statements (e.g., LVN turns
        # `y[j] = y[j] + ...` into `t = y[j] + ...; y[j] = t`), so check arrays directly
        if self.has_carried_array_dependence(tree, loop_var):
            return False

        for u, _, data in ddg.edges(data=True):
            dist = data.get('distance_vector')
            dir = data.get('direction_vector')
            node_data = ddg.nodes[u]
            loop_nest = node_data.get('loop_nest', [])

            if loop_var in loop_nest:
                found_loop = True

            if dist is None or loop_var not in loop_nest:
                continue

            if data.get('variable') in private_scalars:
                continue

            idx = loop_nest.index(loop_var)
            if idx < len(dist):
                val = dist[idx]
                # A non-zero distance at this loop depth means a loop-carried dependency exists
                if val is not None and val != 0:
                    return False

        # Fallback structural verification if no explicit edge vectors were evaluated
        if not found_loop:
            loop_vars = []
            class LoopVisitor(ast.NodeVisitor):
                def visit_For(self, node):
                    if isinstance(node.target, ast.Name):
                        loop_vars.append(node.target.id)
                    self.generic_visit(node)
            LoopVisitor().visit(tree)
            return loop_var in loop_vars

        return True

    @staticmethod
    def has_carried_array_dependence(tree: ast.AST, loop_var: str) -> bool:
        """
        Conservatively checks every loop over `loop_var` for array accesses that could
        cross iterations. For each array X written in the loop body:
          1. if no dimension of the written index is `loop_var` plus or minus a constant,
             different iterations can write the same element, so the dependence is carried
             (e.g., y[j] written inside a loop over i, or y[i % 3]);
          2. if any other access to X uses a different index expression (e.g., X[i] and
             X[i - 1]), one iteration may read or write another's element.
        Returns True if either case is found.
        """
        loops = []

        class LoopVisitor(ast.NodeVisitor):
            def visit_For(self, node):
                if isinstance(node.target, ast.Name) and node.target.id == loop_var:
                    loops.append(node)
                self.generic_visit(node)

        LoopVisitor().visit(tree)

        for loop in loops:
            accesses = {}  # array name -> list of (index node, is_write)
            for stmt in loop.body:
                for n in ast.walk(stmt):
                    if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name):
                        accesses.setdefault(n.value.id, []).append(
                            (n.slice, isinstance(n.ctx, ast.Store)))
                    if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Subscript) \
                            and isinstance(n.target.value, ast.Name):
                        accesses.setdefault(n.target.value.id, []).append(
                            (n.target.slice, True))

            for array_name, array_accesses in accesses.items():
                written = [index for index, is_write in array_accesses if is_write]
                if not written:
                    continue  # read-only arrays carry no dependence
                for w_index in written:
                    if not LoopParallelism.index_owned_by_iteration(w_index, loop_var):
                        return True  # case 1
                    for other_index, _ in array_accesses:
                        if ast.dump(other_index) != ast.dump(w_index):
                            return True  # case 2
        return False

    @staticmethod
    def index_owned_by_iteration(index: ast.AST, loop_var: str) -> bool:
        """
        Checks if an index gives each iteration of the loop over `loop_var` its own element:
        true when one dimension of the index is `loop_var`, `loop_var + c` or `loop_var - c`
        for an integer constant c (e.g., tmp[i], A[i + 1, j]); false for indices like
        y[j] or y[i % 3], where different iterations can reach the same element.
        """
        dims = index.elts if isinstance(index, ast.Tuple) else [index]
        for dim in dims:
            if isinstance(dim, ast.Name) and dim.id == loop_var:
                return True
            if isinstance(dim, ast.BinOp) and isinstance(dim.op, (ast.Add, ast.Sub)):
                left, right = dim.left, dim.right
                if isinstance(left, ast.Name) and left.id == loop_var \
                        and isinstance(right, ast.Constant) and isinstance(right.value, int):
                    return True
                if isinstance(dim.op, ast.Add) and isinstance(right, ast.Name) and right.id == loop_var \
                        and isinstance(left, ast.Constant) and isinstance(left.value, int):
                    return True
        return False

    @staticmethod
    def find_private_scalars(tree: ast.AST, loop_var: str):
        """
        Returns the set of scalar variables that are private to each iteration of every loop
        over `loop_var`, or None if a scalar carries a value from one iteration to the next.
        A scalar assigned in the loop body is private if:
          1. its first usage in the body (in source order) is an assignment, not a read, and
          2. it is not read anywhere outside the loop (its last value is not needed later).
        A scalar that is read before it is assigned (e.g., `acc = acc + ...`) carries a
        value across iterations, so the loop cannot be parallelized.
        """
        private_scalars = set()
        loops = []

        class LoopVisitor(ast.NodeVisitor):
            def visit_For(self, node):
                if isinstance(node.target, ast.Name) and node.target.id == loop_var:
                    loops.append(node)
                self.generic_visit(node)

        LoopVisitor().visit(tree)

        for loop in loops:
            # Usages of each scalar in source order (an assignment's value is read before its target is written)
            first_usage = {}
            inside_ids = set()

            class OrderVisitor(ast.NodeVisitor):
                def visit_Name(self, n):
                    inside_ids.add(id(n))
                    if n.id not in first_usage:
                        first_usage[n.id] = 'store' if isinstance(n.ctx, ast.Store) else 'load'

                def visit_Assign(self, n):
                    self.visit(n.value)
                    for target in n.targets:
                        self.visit(target)

                def visit_AugAssign(self, n):
                    # `a += b` reads a before writing it
                    if isinstance(n.target, ast.Name):
                        inside_ids.add(id(n.target))
                        first_usage.setdefault(n.target.id, 'load')
                    self.visit(n.value)
                    self.visit(n.target)

                def visit_For(self, n):
                    # A nested loop's variable is assigned before its body runs
                    self.visit(n.iter)
                    self.visit(n.target)
                    for stmt in n.body:
                        self.visit(stmt)

            visitor = OrderVisitor()
            for stmt in loop.body:
                visitor.visit(stmt)

            assigned = {name for name, usage in first_usage.items() if usage == 'store'}
            assigned_anywhere = {n.id for stmt in loop.body for n in ast.walk(stmt)
                                 if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}

            for name in assigned_anywhere:
                if name not in assigned:
                    return None  # read before assigned: value carried across iterations
                read_outside = any(isinstance(n, ast.Name) and n.id == name
                                   and isinstance(n.ctx, ast.Load) and id(n) not in inside_ids
                                   for n in ast.walk(tree))
                if read_outside:
                    return None
                private_scalars.add(name)

        return private_scalars

    def apply(self, tree: ast.AST, loop_var: str = 'i') -> ast.AST:
        """
        Applies loop parallelism by converting standard `range()` calls to parallel `prange()`
        on the targeted loop level.
        """
        class Parallelizer(ast.NodeTransformer):
            def visit_For(self, node):
                self.generic_visit(node)
                if isinstance(node.target, ast.Name) and node.target.id == loop_var:
                    if isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name):
                        if node.iter.func.id == 'range':
                            node.iter.func.id = 'prange'
                return node

        transformed = Parallelizer().visit(tree)
        ast.fix_missing_locations(transformed)
        return transformed