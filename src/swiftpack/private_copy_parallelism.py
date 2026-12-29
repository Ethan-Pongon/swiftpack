import ast
import copy
from swiftpack.transformation import Transformation
from swiftpack.loop_parallelism import LoopParallelism


class PrivateCopyParallelism(Transformation):
    """Parallelizes a loop whose iterations add into shared array elements by giving each thread a private copy."""

    def check_legality(self, tree: ast.AST, loop_var: str,
                       num_threads: int = None) -> bool:
        """
        Verifies the legality of parallelizing a loop over `loop_var` with private copies.
        A loop can be transformed if:
          1. it is `for loop_var in range(...)` with a positive constant step and no
             `break` or `return` in its body;
          2. every array written in the body is either
             a) written and read only at one index expression in which one dimension is
                `loop_var` plus or minus a constant (so each iteration owns its element,
                e.g. tmp[i]; an index like H[i % 3] does not qualify), or
             b) a reduction array: every access to it is part of an addition update,
                `X[idx] = X[idx] + expr`, `X[idx] += expr`, or the two-statement form
                left by LVN, `t = X[idx] + expr` directly followed by `X[idx] = t`
                (e.g. y[j] in atax). Additions can be regrouped, so each thread can add
                into its own copy and the copies can be summed afterwards;
          3. every scalar assigned in the body is private to each iteration;
          4. at least one array is a reduction array (otherwise LoopParallelism applies).
        The transformation is legal if at least one loop over `loop_var` meets all conditions.
        """
        candidate_found = []

        class LoopVisitor(ast.NodeVisitor):
            def visit_For(self, node):
                if isinstance(node.target, ast.Name) and node.target.id == loop_var:
                    if PrivateCopyParallelism.find_reduction_arrays(tree, node) is not None:
                        candidate_found.append(node)
                self.generic_visit(node)

        LoopVisitor().visit(tree)
        return len(candidate_found) > 0

    def apply(self, tree: ast.AST, loop_var: str,
              num_threads: int = None) -> ast.AST:
        """
        Applies the transformation by splitting the loop's iterations into one chunk per
        thread, giving each thread a private copy of every reduction array (zeroed by the
        thread itself), and adding the copies into the original arrays after the loop, e.g.
        transforming `for i in range(M): ... y[j] = y[j] + e` into
            nt = number of threads
            y_priv = empty((nt,) + y.shape)
            for t in prange(nt):
                y_priv[t] = 0
                for i in (chunk t of range(M)): ... y_priv[t, j] = y_priv[t, j] + e
            for t in range(nt):
                for e in range(y.shape[0]): y[e] = y[e] + y_priv[t, e]
        The copies are added with plain loops (one loop per index dimension of the update)
        rather than `y += y_priv[t]`, because Numba may turn each whole-array operation in a
        parallel function into its own parallel loop, which would start the threads again
        for every copy.
        If `num_threads` is None, the number of threads Numba uses is read at run time.
        """
        loop_counter = [0]

        class Privatizer(ast.NodeTransformer):
            def visit_For(self, node):
                self.generic_visit(node)

                if not (isinstance(node.target, ast.Name) and node.target.id == loop_var):
                    return node
                reduction_arrays = PrivateCopyParallelism.find_reduction_arrays(tree, node)
                if reduction_arrays is None:
                    return node

                k = loop_counter[0]
                loop_counter[0] += 1
                nt_var = f"__swiftpack_nt_{k}"
                iters_var = f"__swiftpack_iters_{k}"
                chunk_var = f"__swiftpack_chunk_{k}"
                t_var = f"__swiftpack_t_{k}"
                priv_names = {name: f"__swiftpack_priv_{name}_{k}" for name in reduction_arrays}

                start, stop, step = PrivateCopyParallelism.range_args(node)

                def name(n, store=False):
                    return ast.Name(id=n, ctx=ast.Store() if store else ast.Load())

                def binop(left, op, right):
                    return ast.BinOp(left=left, op=op, right=right)

                prefix = []

                # nt = num_threads (or the number of threads Numba uses)
                if num_threads is None:
                    nt_value = ast.Call(func=name('__swiftpack_get_num_threads'), args=[], keywords=[])
                else:
                    nt_value = ast.Constant(value=num_threads)
                prefix.append(ast.Assign(targets=[name(nt_var, True)], value=nt_value))

                # iters = max(0, (stop - start + step - 1) // step)
                prefix.append(ast.Assign(
                    targets=[name(iters_var, True)],
                    value=ast.Call(
                        func=name('max'),
                        args=[ast.Constant(value=0),
                              binop(binop(binop(copy.deepcopy(stop), ast.Sub(), copy.deepcopy(start)),
                                          ast.Add(),
                                          binop(copy.deepcopy(step), ast.Sub(), ast.Constant(value=1))),
                                    ast.FloorDiv(), copy.deepcopy(step))],
                        keywords=[])))

                # chunk = (iters + nt - 1) // nt
                prefix.append(ast.Assign(
                    targets=[name(chunk_var, True)],
                    value=binop(binop(binop(name(iters_var), ast.Add(), name(nt_var)),
                                      ast.Sub(), ast.Constant(value=1)),
                                ast.FloorDiv(), name(nt_var))))

                # X_priv = __swiftpack_np.empty((nt,) + X.shape, dtype=X.dtype)
                for array_name, priv_name in priv_names.items():
                    prefix.append(ast.Assign(
                        targets=[name(priv_name, True)],
                        value=ast.Call(
                            func=ast.Attribute(value=name('__swiftpack_np'), attr='empty', ctx=ast.Load()),
                            args=[binop(ast.Tuple(elts=[name(nt_var)], ctx=ast.Load()), ast.Add(),
                                        ast.Attribute(value=name(array_name), attr='shape', ctx=ast.Load()))],
                            keywords=[ast.keyword(
                                arg='dtype',
                                value=ast.Attribute(value=name(array_name), attr='dtype', ctx=ast.Load()))])))

                # Substitute every usage of X[idx] in the loop body with X_priv[t, idx]
                class ElementReplacer(ast.NodeTransformer):
                    def visit_Subscript(self, n):
                        self.generic_visit(n)
                        if isinstance(n.value, ast.Name) and n.value.id in priv_names:
                            index = n.slice.elts if isinstance(n.slice, ast.Tuple) else [n.slice]
                            return ast.Subscript(
                                value=name(priv_names[n.value.id]),
                                slice=ast.Tuple(elts=[name(t_var)] + index, ctx=ast.Load()),
                                ctx=n.ctx)
                        return n

                # Number of index dimensions each reduction array is updated with (e.g., 1 for y[j])
                index_dims = {}
                for stmt in node.body:
                    for n in ast.walk(stmt):
                        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) \
                                and n.value.id in priv_names:
                            dims = len(n.slice.elts) if isinstance(n.slice, ast.Tuple) else 1
                            index_dims[n.value.id] = max(index_dims.get(n.value.id, 0), dims)

                replacer = ElementReplacer()
                node.body = [replacer.visit(stmt) for stmt in node.body]

                # This thread's chunk: range(start + t * chunk * step, min(start + (t + 1) * chunk * step, stop), step)
                chunk_start = binop(copy.deepcopy(start), ast.Add(),
                                    binop(binop(name(t_var), ast.Mult(), name(chunk_var)),
                                          ast.Mult(), copy.deepcopy(step)))
                chunk_stop = ast.Call(
                    func=name('min'),
                    args=[binop(copy.deepcopy(start), ast.Add(),
                                binop(binop(binop(name(t_var), ast.Add(), ast.Constant(value=1)),
                                            ast.Mult(), name(chunk_var)),
                                      ast.Mult(), copy.deepcopy(step))),
                          copy.deepcopy(stop)],
                    keywords=[])
                node.iter = ast.Call(func=name('range'),
                                     args=[chunk_start, chunk_stop, copy.deepcopy(step)],
                                     keywords=[])

                # Each thread zeroes its own private copies: X_priv[t] = 0
                zero_stmts = [ast.Assign(
                    targets=[ast.Subscript(value=name(priv_name), slice=name(t_var), ctx=ast.Store())],
                    value=ast.Constant(value=0)) for priv_name in priv_names.values()]

                thread_loop = ast.For(
                    target=name(t_var, True),
                    iter=ast.Call(func=name('prange'), args=[name(nt_var)], keywords=[]),
                    body=zero_stmts + [node],
                    orelse=[])

                # Add the private copies into the original arrays with plain loops:
                # for t in range(nt): for e0 in range(X.shape[0]): ... X[e0, ...] = X[e0, ...] + X_priv[t, e0, ...]
                combine_body = []
                for array_name, priv_name in priv_names.items():
                    elem_vars = [f"__swiftpack_e{d}_{k}" for d in range(index_dims[array_name])]
                    if len(elem_vars) == 1:
                        target_index = name(elem_vars[0])
                    else:
                        target_index = ast.Tuple(elts=[name(v) for v in elem_vars], ctx=ast.Load())
                    add_stmt = ast.Assign(
                        targets=[ast.Subscript(value=name(array_name), slice=copy.deepcopy(target_index),
                                               ctx=ast.Store())],
                        value=binop(
                            ast.Subscript(value=name(array_name), slice=copy.deepcopy(target_index),
                                          ctx=ast.Load()),
                            ast.Add(),
                            ast.Subscript(value=name(priv_name),
                                          slice=ast.Tuple(elts=[name(t_var)] + [name(v) for v in elem_vars],
                                                          ctx=ast.Load()),
                                          ctx=ast.Load())))
                    # Wrap in one loop per dimension, innermost (last) dimension first
                    loop_stmt = add_stmt
                    for d in reversed(range(len(elem_vars))):
                        loop_stmt = ast.For(
                            target=name(elem_vars[d], True),
                            iter=ast.Call(
                                func=name('range'),
                                args=[ast.Subscript(
                                    value=ast.Attribute(value=name(array_name), attr='shape', ctx=ast.Load()),
                                    slice=ast.Constant(value=d), ctx=ast.Load())],
                                keywords=[]),
                            body=[loop_stmt],
                            orelse=[])
                    combine_body.append(loop_stmt)

                combine_loop = ast.For(
                    target=name(t_var, True),
                    iter=ast.Call(func=name('range'), args=[name(nt_var)], keywords=[]),
                    body=combine_body,
                    orelse=[])

                return prefix + [thread_loop, combine_loop]

        transformed = Privatizer().visit(tree)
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
    def range_args(loop):
        """Returns (start, stop, step) of `range(...)`, or None if it is not a range with a positive constant step."""
        it = loop.iter
        if not (isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == 'range'):
            return None
        args = it.args
        if len(args) == 1:
            start, stop, step = ast.Constant(value=0), args[0], ast.Constant(value=1)
        elif len(args) == 2:
            start, stop, step = args[0], args[1], ast.Constant(value=1)
        elif len(args) == 3:
            start, stop, step = args
        else:
            return None
        if not (isinstance(step, ast.Constant) and isinstance(step.value, int) and step.value > 0):
            return None
        return start, stop, step

    @staticmethod
    def find_reduction_arrays(tree, loop):
        """Returns the set of reduction array names if the loop can be transformed, else None."""
        loop_var = loop.target.id

        # Condition 1: a range loop with a positive constant step, no break/return
        if PrivateCopyParallelism.range_args(loop) is None:
            return None
        for n in ast.walk(ast.Module(body=loop.body, type_ignores=[])):
            if isinstance(n, (ast.Break, ast.Return)):
                return None

        # Condition 3: scalars are private to each iteration
        if LoopParallelism.find_private_scalars(tree, loop_var) is None:
            return None

        # All array accesses in the body: name -> list of (index, is_write)
        accesses = {}
        for stmt in loop.body:
            for n in ast.walk(stmt):
                if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name):
                    accesses.setdefault(n.value.id, []).append(
                        (n.slice, isinstance(n.ctx, ast.Store)))

        # Arrays (or names) reassigned in the body cannot be handled
        stored_names = {n.id for stmt in loop.body for n in ast.walk(stmt)
                        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}

        reduction_arrays = set()
        for array_name, array_accesses in accesses.items():
            if not any(is_write for _, is_write in array_accesses):
                continue  # read-only arrays are shared safely
            if array_name in stored_names:
                return None

            # Condition 2a: one index expression, owned by a single iteration
            first_index = array_accesses[0][0]
            if LoopParallelism.index_owned_by_iteration(first_index, loop_var) and \
                    all(PrivateCopyParallelism.same_node(index, first_index)
                        for index, _ in array_accesses):
                continue

            # Condition 2b: every access is part of an addition update
            if PrivateCopyParallelism.all_accesses_are_updates(loop.body, array_name):
                reduction_arrays.add(array_name)
            else:
                return None

        # Condition 4: at least one reduction array
        if not reduction_arrays:
            return None
        return reduction_arrays

    @staticmethod
    def all_accesses_are_updates(body, array_name):
        """Checks that every access to `array_name` in the body belongs to an addition update."""
        same = PrivateCopyParallelism.same_node

        def is_element(node):
            return isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) \
                and node.value.id == array_name

        def uses_array(node):
            return any(isinstance(n, ast.Name) and n.id == array_name for n in ast.walk(node))

        def addition_of(value, target):
            """If value is `target + e` or `e + target` with e not using the array, returns True."""
            if not (isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add)):
                return False
            # Compare indices only: the read and the write differ in their load/store context
            if is_element(value.left) and same(value.left.slice, target.slice) \
                    and not uses_array(value.right):
                return True
            if is_element(value.right) and same(value.right.slice, target.slice) \
                    and not uses_array(value.left):
                return True
            return False

        covered = set()  # ids of Subscript nodes that belong to an allowed update
        temp_uses = {}   # temp name -> number of its uses inside allowed updates

        def check_block(stmts):
            i = 0
            while i < len(stmts):
                stmt = stmts[i]
                nxt = stmts[i + 1] if i + 1 < len(stmts) else None

                # X[idx] = X[idx] + e
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                        and is_element(stmt.targets[0]) and addition_of(stmt.value, stmt.targets[0]):
                    covered.update(id(n) for n in ast.walk(stmt) if is_element(n))
                # X[idx] += e
                elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.op, ast.Add) \
                        and is_element(stmt.target) and not uses_array(stmt.value):
                    covered.add(id(stmt.target))
                # t = X[idx] + e ; X[idx] = t   (form left by LVN)
                elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                        and isinstance(stmt.targets[0], ast.Name) and nxt is not None \
                        and isinstance(nxt, ast.Assign) and len(nxt.targets) == 1 \
                        and is_element(nxt.targets[0]) and isinstance(nxt.value, ast.Name) \
                        and nxt.value.id == stmt.targets[0].id \
                        and addition_of(stmt.value, nxt.targets[0]):
                    temp = stmt.targets[0].id
                    temp_uses[temp] = temp_uses.get(temp, 0) + 2
                    covered.update(id(n) for n in ast.walk(stmt) if is_element(n))
                    covered.add(id(nxt.targets[0]))
                    i += 2
                    continue
                else:
                    for field in ('body', 'orelse'):
                        if hasattr(stmt, field):
                            check_block(getattr(stmt, field))
                i += 1

        check_block(body)

        module = ast.Module(body=body, type_ignores=[])
        # Every access to the array must be covered by an allowed update
        for n in ast.walk(module):
            if is_element(n) and id(n) not in covered:
                return False
            if isinstance(n, ast.Name) and n.id == array_name and not any(
                    isinstance(p, ast.Subscript) and p.value is n and id(p) in covered
                    for p in ast.walk(module)):
                return False
        # A temporary used by the two-statement form must not be used anywhere else
        for temp, count in temp_uses.items():
            total = sum(1 for n in ast.walk(module) if isinstance(n, ast.Name) and n.id == temp)
            if total != count:
                return False
        return True