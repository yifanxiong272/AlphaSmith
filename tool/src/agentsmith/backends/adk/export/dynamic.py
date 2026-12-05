"""An application of dynamic nodes, as `dynamic.py` lowers a workflow.

One orchestrator per workflow runs the atoms' nodes through `ctx.run_node`: sequence, choice and loops are its own
control flow, a nested workflow runs as a node, and parallel branches and a map's instances fan out through a
parallel-worker node. An orchestrator reruns on resume, and ADK gives it again the output of each node that completed.
"""

from ....export import indent, name
from .lowering import Graph, identity


class Dynamic(Graph):
    def inline(self, node) -> list[str]:
        """Statements of an orchestrator that run the node on `state` and leave its state there."""
        kids = node.children
        if not kids:
            return [f"state = await ctx.run_node({leaf}, node_input=state)" for leaf in self.leaf(node)]
        if node.op == "sequence":
            return [*self.inline(kids[0]), *self.inline(kids[1])]
        if node.op == "choice":
            return [f'if state["{node.params["predicate"]}"]:', *indent(self.inline(kids[0])),
                    "else:", *indent(self.inline(kids[1]))]
        if node.op == "repeat":
            return [f"for _ in range({node.params['count']}):", *indent(self.inline(kids[0]))]
        if node.op == "loop":
            return [f"for _ in range({node.params['count']}):",
                    *indent([f'if not state["{node.params["predicate"]}"]:', "    break", *self.inline(kids[0])])]
        if node.op == "parallel":
            return self.branches(node)
        if node.op == "map":
            function = self.mapped(node, ["state = node_input", *self.inline(kids[0]), "return state"])
            return [f"state = await {function}(ctx, state)"]
        return [f"state = await ctx.run_node({self.nested(node)}, node_input=state)"]  # A nested workflow, a retry.

    def branches(self, node) -> list[str]:
        """Parallel branches: one parallel worker runs the branch that each of its inputs names."""
        me, worker = name(node), identity(node, "branches")
        bound = self.option["adk.concurrency"]
        limit = f", max_parallel_workers={bound}" if bound else ""
        chosen = [line for index, kid in enumerate(node.children)
                  for line in (f'{"el" if index else ""}if node_input["branch"] == {index}:',
                               *indent(self.inline(kid)))]
        self.made += ["", f"async def {me}_branch(ctx, node_input: dict):",
                      *indent(['state = node_input["state"]', *chosen, "return state"]), "",
                      f'{worker} = node({me}_branch, name="{worker}", rerun_on_resume=True, '
                      f"parallel_worker=True{limit})",
                      ""]
        written = [tuple(self.contracts[kid.uid].outputs) for kid in node.children]
        return [f'branches = await ctx.run_node({worker}, node_input=[{{"branch": index, "state": state}} '
                f"for index in range({len(node.children)})])", f"state = joined(branches, {written!r})"]

    def body(self, node, root: bool) -> list[str]:
        """The one edge of a workflow, to its orchestrator."""
        orchestrator = identity(node, "orchestrator")
        steps = self.inline(node)
        self.made += ["", "async def orchestrate(ctx, node_input: dict):",
                      *indent(["state = node_input", *steps, "return state"]), ""]
        return [f'(START, FunctionNode(func=orchestrate, name="{orchestrator}", rerun_on_resume=True))']
