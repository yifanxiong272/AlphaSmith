"""An application in the Functional API, as `functional.py` lowers a workflow.

Every atom is a task, a composite is the entrypoint's own control flow, and the composites that LangGraph runs as
tasks of their own (parallel branches, a recovery's body, a retry, a map's body, a subgraph) are tasks here too.
"""

from ....export import combined, indent
from ....specs.core import MAP_LIMIT
from .actions import Atoms, name

class Functional(Atoms):
    def __init__(self, case, analysis, option):
        super().__init__(case, analysis, option)
        self.heap = False  # Whether the application has a store; `runtime.build` says.
        self.tasks: dict[str, tuple[str, list[str]]] = {}  # A task's name -> its policies and its body.

    def task(self, node) -> str:
        """Define the node as a task of its own, once; returns the task's name. A retry's task runs its body under
        the retry policy; a task that LangGraph may serve from its cache has a cache policy; under a perturbed
        schedule an atom first waits."""
        if name(node) not in self.tasks:
            self.tasks[name(node)] = ("", [])  # Reserved: a task is defined before the tasks it calls are.
            policies, inner = [], node
            if node.op == "retry":
                policies.append(f"retry_policy=RetryPolicy(max_attempts={node.params['attempts']}, initial_interval=0, "
                                "jitter=False, retry_on=Failure)")
                inner = node.children[0]
            if self.option["langgraph.cache"] and node.uid in self.analysis.cacheable:
                policies.append("cache_policy=CachePolicy()")
            if node.children:
                body = self.inline(inner, "state") + [f"return u_{name(inner)}"]
            else:
                statements, update = self.atom(node)
                using = ["runtime = get_runtime()"] if "runtime." in "".join([*statements, update]) else []
                body = [*self.waiting(node), *using, *statements, f"return {update}"]
            if self.option["langgraph.timeout"]:
                policies.append("timeout=TIMEOUT")
            self.tasks[name(node)] = (", ".join(policies), body)
        return name(node)

    def result(self, future: str) -> str:
        """The result of a task that was started: awaited under an asynchronous API."""
        return f"await {future}" if self.asynchronous else f"{future}.result()"

    def kept(self, node, state: str) -> str:
        """A composite's update when only some of its children ran: its output fields as they now are."""
        keys = "".join(f'"{key}", ' for key in self.contracts[node.uid].outputs)
        return f"u_{name(node)} = {{key: {{**{state}, **u_{name(node)}}}[key] for key in ({keys})}}"

    def inline(self, node, state: str) -> list[str]:
        """Statements that leave the node's update in `u_<node>`, given the expression of the state it runs on."""
        me, kids = f"u_{name(node)}", node.children
        if not kids or node.op in {"retry", "subgraph"}:
            return [f"{me} = {self.result(self.task(kids[0] if node.op == 'subgraph' else node) + f'({state})')}"]
        if node.op == "sequence":
            left, right = (f"u_{name(kid)}" for kid in kids)
            return [*self.inline(kids[0], state), *self.inline(kids[1], f"{{**{state}, **{left}}}"),
                    f"{me} = {{**{left}, **{right}}}"]
        if node.op == "parallel":
            futures = ", ".join(f"{self.task(kid)}({state})" for kid in kids)
            return [f"branches = [{futures}]  # Both start from the same state.",
                    f"updates = [{self.result('branch')} for branch in branches]",
                    f"{me} = {{key: value for update in updates for key, value in update.items()}}"]
        if node.op == "choice":
            return [f'if {state}["{node.params["predicate"]}"]:',
                    *indent(self.inline(kids[0], state) + [f"{me} = u_{name(kids[0])}"]),
                    "else:", *indent(self.inline(kids[1], state) + [f"{me} = u_{name(kids[1])}"]),
                    self.kept(node, state)]
        if node.op == "repeat":
            return [f"{me} = {{}}", f"for _ in range({node.params['count']}):",
                    *indent(self.inline(kids[0], f"{{**{state}, **{me}}}") + [f"{me}.update(u_{name(kids[0])})"])]
        if node.op == "loop":
            current = f"s_{name(node)}"
            return [f"{current} = dict({state})", f"for _ in range({node.params['count']}):",
                    *indent([f'if not {current}["{node.params["predicate"]}"]:', "    break",
                             *self.inline(kids[0], current), f"{current}.update(u_{name(kids[0])})"]),
                    f"{me} = {current}", self.kept(node, state)]
        if node.op == "recover":
            started = f"{self.task(kids[0])}({state})"
            return ["try:", f"    {me} = {self.result(started)}  # The body's task bounds the failure.",
                    "except Failure:", f"    {me} = None", f"if {me} is None:",
                    *indent(self.inline(kids[1], state) + [f"{me} = u_{name(kids[1])}"]), self.kept(node, state)]
        count, index = node.params["count"], node.params["index"]  # A map.
        return [f'futures = [{self.task(kids[0])}({{**{state}, "{index}": i}}) '
                f'for i in range(max(0, min({state}["{count}"], {MAP_LIMIT})))]',
                f"updates = [{self.result('future')} for future in futures]",
                f"{me} = {{{', '.join(combined(self.contracts[kids[0].uid].outputs))}}}"]

    def definitions(self) -> list[str]:
        """The tools, the tasks and the workflow function."""
        root = self.case.program.root
        main = self.inline(root, "state")
        out, define = list(self.tools), "async def" if self.asynchronous else "def"
        for task_name, (policies, body) in self.tasks.items():
            out += [f"@task({policies})" if policies else "@task", f"{define} {task_name}(state):", *indent(body),
                    "", ""]
        return [*out, f"{define} workflow(state):", *indent(main + [f"return {{**state, **u_{name(root)}}}"]), "", ""]

    def compiled(self, checkpointer: str) -> list[str]:
        """The statement that makes the application of the workflow function."""
        arguments = ", ".join(filter(None, [checkpointer, "store=store" if self.heap else "",
                                            "cache=cache" if self.option["langgraph.cache"] else "",
                                            "timeout=TIMEOUT" if self.option["langgraph.timeout"] else ""]))
        return [f"application = entrypoint({arguments})(workflow)"]
