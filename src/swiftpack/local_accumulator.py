import ast
import copy
from swiftpack.transformation import Transformation


class LocalAccumulator(Transformation):
    """Keeps an array element that a loop repeatedly updates in a local accumulator variable."""

    def check_legality(self, tree: ast.AST, loop_var: str) -> bool:
        """
        Verifies the legality of replacing an array element with a local accumulator.
        For a loop over `loop_var`, an element X[idx] can be replaced if:
          1. the loop body writes X[idx];
          2. every use of X in the loop body is exactly X[idx] (same index);
          3. no variable used in idx is changed inside the loop (including `loop_var`);
          4. X itself is not reassigned inside the loop.
        The transformation is legal if at least one loop over `loop_var` has such an element.
        """
        candidate_found = []

        class LoopVisitor(ast.NodeVisitor):
            def visit_For(self, node):
                if isinstance(node.target, ast.Name) and node.target.id == loop_var:
                    if LocalAccumulator.find_candidate(node) is not None:
                        candidate_found.append(node)
                self.generic_visit(node)

        LoopVisitor().visit(tree)
        return len(candidate_found) > 0

    def apply(self, tree: ast.AST, loop_var: str) -> ast.AST:
        """
        Applies the local accumulator by loading X[idx] into a new variable before the loop,
        replacing every X[idx] in the loop body with that variable, and storing it back
        after the loop (e.g., transforming
        `for j in range(N): tmp[i] = tmp[i] + A[i, j] * x[j]` into
        `acc = tmp[i]; for j in range(N): acc = acc + A[i, j] * x[j]; tmp[i] = acc`).
        Loops over `loop_var` without a legal element (e.g., `y[j] = y[j] + ...`) are left unchanged.

        After the store, the accumulator is also carried forward: in the statements that follow
        the loop in the same block, reads of X[idx] are replaced with the accumulator, up to the
        first statement that writes X, changes a variable used in idx, or uses X on its own
        (e.g., `for j in range(N): y[j] = y[j] + A[i, j] * tmp[i]` then reads `acc` instead of
        reloading tmp[i] on every iteration). Like the rest of swiftpack, this assumes that arrays
        with different names do not share memory.
        """
        accumulator_counter = [0]
        stores = {}  # id of each store statement -> (array_name, index_node, acc_name)

        class Accumulator(ast.NodeTransformer):
            def visit_For(self, node):
                self.generic_visit(node)

                if isinstance(node.target, ast.Name) and node.target.id == loop_var:
                    candidate = LocalAccumulator.find_candidate(node)
                    if candidate is None:
                        return node
                    array_name, index_node = candidate

                    acc_name = f"__swiftpack_acc_{accumulator_counter[0]}"
                    accumulator_counter[0] += 1

                    # Substitute every usage of X[idx] in the loop body with the accumulator
                    class ElementReplacer(ast.NodeTransformer):
                        def visit_Subscript(self, n):
                            self.generic_visit(n)
                            if isinstance(n.value, ast.Name) and n.value.id == array_name \
                                    and LocalAccumulator.same_node(n.slice, index_node):
                                return ast.Name(id=acc_name, ctx=n.ctx)
                            return n

                    replacer = ElementReplacer()
                    node.body = [replacer.visit(stmt) for stmt in node.body]

                    # Load before the loop: acc = X[idx]
                    load_stmt = ast.Assign(
                        targets=[ast.Name(id=acc_name, ctx=ast.Store())],
                        value=ast.Subscript(
                            value=ast.Name(id=array_name, ctx=ast.Load()),
                            slice=copy.deepcopy(index_node),
                            ctx=ast.Load())
                    )
                    # Store after the loop: X[idx] = acc
                    store_stmt = ast.Assign(
                        targets=[ast.Subscript(
                            value=ast.Name(id=array_name, ctx=ast.Load()),
                            slice=copy.deepcopy(index_node),
                            ctx=ast.Store())],
                        value=ast.Name(id=acc_name, ctx=ast.Load())
                    )
                    stores[id(store_stmt)] = (array_name, index_node, acc_name)
                    return [load_stmt, node, store_stmt]

                return node

        transformed = Accumulator().visit(tree)

        # Carry each accumulator forward into the statements after its store
        class Forwarder(ast.NodeVisitor):
            def generic_visit(self, node):
                for field in ('body', 'orelse'):
                    stmts = getattr(node, field, None)
                    if isinstance(stmts, list):
                        LocalAccumulator.forward_in_block(stmts, stores)
                super().generic_visit(node)

        Forwarder().visit(transformed)
        ast.fix_missing_locations(transformed)
        return transformed

    # -------------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def same_node(a, b):
        """Checks if two AST nodes are structurally identical."""
        return ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False)

    @staticmethod
    def find_candidate(loop):
        """Returns (array_name, index_node) for the first legal element in the loop, or None."""
        body = ast.Module(body=loop.body, type_ignores=[])

        # Variables changed inside the loop (plus the loop variable itself)
        changed_vars = {loop.target.id}
        for n in ast.walk(body):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                changed_vars.add(n.id)

        for n in ast.walk(body):
            if not (isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store)
                    and isinstance(n.value, ast.Name)):
                continue
            array_name, index_node = n.value.id, n.slice

            # Condition 4: X itself is not reassigned
            if array_name in changed_vars:
                continue
            # Condition 3: the index does not change inside the loop
            index_vars = {v.id for v in ast.walk(index_node) if isinstance(v, ast.Name)}
            if index_vars & changed_vars:
                continue
            # Condition 2: every use of X is X[idx]
            if LocalAccumulator.all_uses_match(body, array_name, index_node):
                return array_name, index_node
        return None

    @staticmethod
    def all_uses_match(body, array_name, index_node):
        """Checks that every use of `array_name` in the body is exactly array_name[index_node]."""
        subscript_bases = set()
        for n in ast.walk(body):
            if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) \
                    and n.value.id == array_name:
                if not LocalAccumulator.same_node(n.slice, index_node):
                    return False  # X used with a different index
                subscript_bases.add(id(n.value))
        for n in ast.walk(body):
            if isinstance(n, ast.Name) and n.id == array_name and id(n) not in subscript_bases:
                return False  # X used on its own (e.g., passed to a function call)
        return True

    @staticmethod
    def forward_in_block(stmts, stores):
        """Replaces reads of X[idx] with the accumulator in the statements after each store in this block."""
        for k, stmt in enumerate(stmts):
            if id(stmt) not in stores:
                continue
            array_name, index_node, acc_name = stores[id(stmt)]
            index_vars = {v.id for v in ast.walk(index_node) if isinstance(v, ast.Name)}

            # Substitute reads of X[idx] with the accumulator
            class ReadReplacer(ast.NodeTransformer):
                def visit_Subscript(self, n):
                    self.generic_visit(n)
                    if isinstance(n.value, ast.Name) and n.value.id == array_name \
                            and isinstance(n.ctx, ast.Load) \
                            and LocalAccumulator.same_node(n.slice, index_node):
                        return ast.Name(id=acc_name, ctx=ast.Load())
                    return n

            for later in range(k + 1, len(stmts)):
                if LocalAccumulator.blocks_forwarding(stmts[later], array_name, index_vars):
                    break
                stmts[later] = ReadReplacer().visit(stmts[later])

    @staticmethod
    def blocks_forwarding(stmt, array_name, index_vars):
        """
        Checks if a statement could change X[idx] or its index, so the accumulator can no longer
        stand in for X[idx] from this statement on. This is the case if the statement:
          1. writes any element of X (it may be X[idx] itself);
          2. assigns X itself or a variable used in idx (including as a loop variable);
          3. uses X on its own (e.g., passes it to a function call, which could change it).
        """
        subscript_bases = set()
        for n in ast.walk(stmt):
            if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) \
                    and n.value.id == array_name:
                if isinstance(n.ctx, (ast.Store, ast.Del)):
                    return True  # condition 1
                subscript_bases.add(id(n.value))
        for n in ast.walk(stmt):
            if isinstance(n, ast.Name):
                if isinstance(n.ctx, ast.Store) and (n.id == array_name or n.id in index_vars):
                    return True  # condition 2
                if n.id == array_name and id(n) not in subscript_bases:
                    return True  # condition 3
        return False