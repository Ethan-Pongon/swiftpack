import ast
from typing import Tuple
from swiftpack.transformation import Transformation


class LoopRename(Transformation):
    """Gives each loop that shares a loop variable name its own name, so later passes can target one loop."""

    def check_legality(self, tree: ast.AST, loop_var: str,
                       new_names: Tuple[str, ...] = ()) -> bool:
        """
        Verifies the legality of renaming loops. Renaming is legal if:
          1. there is exactly one new name for each loop over `loop_var` (in source order);
          2. no new name is already used anywhere in the function;
          3. `loop_var` is not read outside the loops being renamed (Python keeps the
             last loop value after a loop, so a later read would refer to the old name).
        """
        loops = []
        names_in_use = set()

        class LoopVisitor(ast.NodeVisitor):
            def visit_For(self, node):
                if isinstance(node.target, ast.Name) and node.target.id == loop_var:
                    loops.append(node)
                self.generic_visit(node)

            def visit_Name(self, node):
                names_in_use.add(node.id)

            def visit_arg(self, node):
                names_in_use.add(node.arg)  # function parameters

        LoopVisitor().visit(tree)

        if len(loops) == 0 or len(loops) != len(new_names):
            return False
        if len(set(new_names)) != len(new_names) or set(new_names) & names_in_use:
            return False

        # Collect every usage of loop_var that sits inside one of the target loops
        inside_ids = set()
        for loop in loops:
            for n in ast.walk(loop):
                inside_ids.add(id(n))
        for n in ast.walk(tree):
            if isinstance(n, ast.Name) and n.id == loop_var and id(n) not in inside_ids:
                return False
        return True

    def apply(self, tree: ast.AST, loop_var: str,
              new_names: Tuple[str, ...] = ()) -> ast.AST:
        """
        Applies loop renaming by replacing the loop variable of the k-th loop over `loop_var`
        (in source order) and every usage of it in that loop's body with `new_names[k]`
        (e.g., the two `for j` loops in atax become `for j1` and `for j2`).
        """
        loop_counter = [0]

        class Renamer(ast.NodeTransformer):
            def visit_For(self, node):
                if isinstance(node.target, ast.Name) and node.target.id == loop_var:
                    new_name = new_names[loop_counter[0]]
                    loop_counter[0] += 1

                    # Substitute usages of loop_var with new_name inside this loop only
                    class NameReplacer(ast.NodeTransformer):
                        def visit_Name(self, n):
                            if n.id == loop_var:
                                return ast.Name(id=new_name, ctx=n.ctx)
                            return n

                    replacer = NameReplacer()
                    node.target = replacer.visit(node.target)
                    node.body = [replacer.visit(stmt) for stmt in node.body]
                    return node

                self.generic_visit(node)
                return node

        transformed = Renamer().visit(tree)
        ast.fix_missing_locations(transformed)
        return transformed
