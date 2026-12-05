"""An application in the Functional API, as `Functional` in `js/server.mjs` lowers a workflow.

Every atom is a task, and the composites that LangGraph.js runs as tasks of their own (parallel branches, a
recovery's body, a retry, a map's body, a nested workflow) are tasks too. Every other composite is an async function
of its own, written as the tool evaluates it: how an application's control flow awaits decides the order in which
LangGraph.js sees its tasks settle, so the application keeps the tool's.
"""

from ....export import js_literal as literal, js_nest as nest, name
from .lowering import RETRIED, TIMEOUTS, Graph, combined, instances, node_name


class Functional(Graph):
    def __init__(self, case, analysis, option):
        super().__init__(case, analysis, option)
        self.tasks: dict[str, list[str]] = {}  # A task's name -> its definition.
        self.evaluations: dict[str, list[str]] = {}  # A composite's function -> its definition.

    def task(self, node) -> str:
        """Define the node as a task of its own, once; returns the task's name. An atom's task runs the atom's
        function with the run's config and store; a retry's task runs its body under the retry policy; any other
        composite's task evaluates it."""
        if (called := f"{name(node)}_task") not in self.tasks:
            self.tasks[called] = []  # Reserved: a task is defined before the tasks it calls are.
            settings = [f'name: "{node_name(node)}"']
            if not node.children:
                settings += self.cached(node, "input[0]")
                run = f"{self.action(node)}(state, {{ ...getConfig(), store: getStore() }})"
            else:
                run = self.ran(node.children[0], "state") if node.op == "retry" else f"{self.evaluated(node)}(state)"
            if self.option["langgraphjs.timeout"]:
                settings.append(f"timeout: {TIMEOUTS[self.option['langgraphjs.timeout']]}")
            if node.op == "retry":
                settings.append(f"retry: {{ maxAttempts: {node.params['attempts']}, initialInterval: 0, "
                                f"jitter: false, {RETRIED} }}")
            self.tasks[called] = [f"const {called} = task({{ {', '.join(settings)} }}, (state) => {run});", ""]
        return called

    def cached(self, node, state: str = "input") -> list[str]:
        """A task's cache policy: LangGraph.js's default key, or by option the fields that the atom reads."""
        return [policy.replace("cachePolicy: true", "cachePolicy: {}") for policy in super().cached(node, state)]

    def ran(self, node, state: str) -> str:
        """The expression that runs the node on a state: an atom's task, or a composite's evaluation."""
        return f"{self.task(node)}({state})" if not node.children else f"{self.evaluated(node)}({state})"

    def kept(self, node, state: str) -> str:
        """A composite's update when only some of its children ran: its output fields as they now are."""
        return f"only({literal(sorted(self.contracts[node.uid].outputs))}, {state})"

    def evaluated(self, node) -> str:
        """Define the function that evaluates a composite on a state and returns its update, once; returns the
        function's name."""
        if (called := f"{name(node)}_evaluated") not in self.evaluations:
            self.evaluations[called] = []  # Reserved, as a task is.
            self.evaluations[called] = [f"async function {called}(state) {{", *nest(self.evaluation(node)), "}", ""]
        return called

    def evaluation(self, node) -> list[str]:
        """The statements of a composite's function, as the tool evaluates the composite."""
        first, second = (*node.children, None)[:2]
        if node.op == "sequence":
            return [f"const left = await {self.ran(first, 'state')};",
                    f"return {{ ...left, ...await {self.ran(second, '{ ...state, ...left }')} }};"]
        if node.op == "parallel":  # Both branches start from the same state, as tasks that run side by side.
            started = ", ".join(f"{self.task(child)}(state)" for child in node.children)
            return [f"return Object.assign({{}}, ...await Promise.all([{started}]));"]
        if node.op == "choice":
            taken = f"state.{node.params['predicate']} ? {self.ran(first, 'state')} : {self.ran(second, 'state')}"
            return [f"return {self.kept(node, f'{{ ...state, ...await ({taken}) }}')};"]
        if node.op == "repeat":
            return ["let updates = {};", f"for (let index = 0; index < {node.params['count']}; index++) {{",
                    f"  updates = {{ ...updates, ...await {self.ran(first, '{ ...state, ...updates }')} }};", "}",
                    "return updates;"]
        if node.op == "loop":
            return ["let current = { ...state };",
                    f"for (let index = 0; index < {node.params['count']} && current.{node.params['predicate']}; "
                    "index++) {", f"  current = {{ ...current, ...await {self.ran(first, 'current')} }};", "}",
                    f"return {self.kept(node, 'current')};"]
        if node.op == "recover":  # The body's task bounds the failure; the handler runs outside the catch.
            return ["let update = null;", "try {", f"  update = await {self.task(first)}(state);", "} catch (error) {",
                    "  if (!failures(error)) throw error;", "}",
                    f"if (update === null) update = await {self.ran(second, 'state')};",
                    f"return {self.kept(node, '{ ...state, ...update }')};"]
        if node.op in {"retry", "subgraph"}:  # The retry's own task has the policy and evaluates the body.
            return [f"return {self.task(node if node.op == 'retry' else first)}(state);"]
        started = f"{instances(node, 'state')}.map((item) => {self.task(first)}(item))"  # A map.
        return [f"const updates = await Promise.all({started});",
                f"return {{ {combined(self.contracts[first.uid].outputs, 'updates')} }};"]

    def definitions(self) -> list[str]:
        """The tools, the atoms' functions, the tasks, the composites' functions and the function that makes the
        entrypoint, whose result is the final state's fields."""
        root = self.case.program.root
        current = f"{{ ...state, ...await {self.ran(root, 'state')} }}"
        given = ['name: "workflow"', "checkpointer", "store", *(["cache"] if self.option["langgraphjs.cache"] else [])]
        timeout = self.option["langgraphjs.step_timeout"]
        made = [f"function compile_{name(root)}(checkpointer) {{",
                *nest([f"const workflow = entrypoint({{ {', '.join(given)} }}, async (state) => {{",
                       f"  const current = {current};",
                       f"  return only({literal(sorted(self.analysis.final_schema))}, current);", "});",
                       *([f"workflow.stepTimeout = {timeout * 1000};"] if timeout else []), "return workflow;"]),
                "}", ""]
        return [*self.tools, *self.functions, *(line for task in self.tasks.values() for line in task),
                *(line for function in self.evaluations.values() for line in function), *made]
