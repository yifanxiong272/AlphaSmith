"""An application as Workflow graphs, as `lowering.py` lowers a workflow.

Every atom is a FunctionNode whose input and output are the state, and a composite adds its children's nodes and
the edges between them. A function makes each workflow, a nested one before the workflow that runs it, with nodes
of its own every time: at the start and again after a restart.
"""

from ....export import combined, indent, merged, name
from ....specs.core import MAP_LIMIT
from ..lowering import RUN_NODE, key
from .actions import Atoms


def identity(node, suffix="node") -> str:
    """A native node's name, which also names it inside the function that makes its workflow."""
    return f"n_{name(node)}_{suffix}"


class Graph(Atoms):
    def __init__(self, case, analysis, option):
        super().__init__(case, analysis, option)
        self.fields = option["adk.binding"] == "fields"  # Atoms take the state's fields as keyword parameters.
        self.functions: list[str] = []  # The node functions that refer to no node.
        self.workflows: list[str] = []  # The functions that make the workflows, nested ones first.
        self.made: list[str] = []  # The nodes of the workflow being made, and the functions that refer to them.
        self.edges: list[str] = []  # Its edges.

    # --- Nodes --------------------------------------------------------------------------------------------------------

    def make(self, made: str, expression: str) -> str:
        self.made.append(f"{made} = {expression}")
        return made

    def relay(self, node, suffix: str) -> str:
        return self.make(identity(node, suffix), f'relay("{identity(node, suffix)}")')

    def function(self, function: str, kind: str, body: list[str], bound: bool = True) -> None:
        """Define a node function over the state: its input, or by option the input's fields."""
        define = "def" if kind in {"sync", "generator"} else "async def"
        if bound and self.fields:  # ADK finds the context by its annotation.
            head = [f"{define} {function}(ctx: Context, **state):"]
        else:
            head = [f"{define} {function}(ctx, node_input: dict):", "    state = node_input"]
        self.functions += [*head, *indent(body), "", ""]

    def node(self, function: str, made: str, *settings: str, bound: bool = True) -> str:
        """A FunctionNode of a node function, with the timeout that the option gives every atom."""
        timeout = [f"timeout={self.option['adk.timeout']!r}"] if self.option["adk.timeout"] else []
        binding = ['parameter_binding="node_input"'] if bound and self.fields else []
        given = ", ".join([f"func={function}", f'name="{made}"', *binding, *settings, *timeout])
        return self.make(made, f"FunctionNode({given})")

    def retrying(self, node) -> list[str]:
        """A retry's policy: its attempts, for failures by design only, at once or after a negligible delay that
        grows by a jittered backoff."""
        delays = ("initial_delay=0.001, backoff_factor=2.0, max_delay=0.004, jitter=0.5"
                  if self.option["adk.retry_delay"] == "backoff" else "initial_delay=0, jitter=0")
        return [f"retry_config=RetryConfig(max_attempts={node.params['attempts']}, exceptions=[Failure], {delays})"]

    def leaf(self, node, *settings: str, single: bool = False) -> list[str]:
        """An atom's nodes, run in turn. A request pauses with an interrupt of its own, or with one for every pause
        of its node, which ADK matches by count. It reruns on resume and finds its reply; or, by option and unless
        the atom must be a `single` node, it pauses in a node that does not rerun, whose output ADK makes the
        reply, and a second node adds the reply to the state that the first one saved."""
        uid, me, style = node.uid, name(node), self.style(node)
        statements, update = self.atom(node)
        if node.op != "request":
            self.function(me, style, [*self.waiting(node), *statements, *self.emitted(merged(update), style)])
            rerun = ["rerun_on_resume=True"] if node.op in RUN_NODE else []
            return [self.node(me, identity(node), *rerun, *settings)]
        kind = "asyncgen" if style == "async" else style
        counter = repr(key(("pause", *uid.split("."))))
        reused = self.option["adk.interrupt_ids"] == "reused"
        asking = "yield" if kind != "sync" else "return"
        if single or self.option["adk.request"] != "answer":
            interrupt = f'"{uid}"' if reused else f'f"{uid}#{{ctx.state.get({counter}, 0)}}"'
            counted = [] if reused else [f"ctx.state[{counter}] = ctx.state.get({counter}, 0) + 1"]
            self.function(me, kind, [
                f"interrupt = {interrupt}", "if interrupt not in ctx.resume_inputs:",
                f'    {asking} RequestInput(interrupt_id=interrupt, message="{uid}")',
                *(["    return"] if kind != "sync" else []), *counted,
                'answer = ctx.resume_inputs[interrupt]["value"]', *self.waiting(node),
                *self.emitted(merged(update), kind)])
            return [self.node(me, identity(node), "rerun_on_resume=True", *settings)]
        saved = repr(key(("asked", *uid.split("."))))
        interrupt = f'"{uid}"' if reused else f'f"{uid}#{{asked}}"'
        self.function(f"{me}_pause", kind, [
            f"asked = ctx.state.get({counter}, 0)", f"ctx.state[{counter}], ctx.state[{saved}] = asked + 1, state",
            f'{asking} RequestInput(interrupt_id={interrupt}, message="{uid}")'])
        define = "async def" if style == "async" else "def"
        self.functions += [f"{define} {me}(ctx, node_input):",
                           *indent([f'state, answer = ctx.state[{saved}], node_input["value"]', *self.waiting(node),
                                    *self.emitted(merged(update), style)]), "", ""]
        return [self.node(f"{me}_pause", identity(node, "pause")), self.node(me, identity(node), bound=False)]

    # --- Composites ---------------------------------------------------------------------------------------------------

    def emit(self, node) -> tuple[str, str]:
        """Add the node's native nodes and edges; returns the nodes it starts and ends with."""
        if not node.children:
            nodes = self.leaf(node)
            self.edges += [f"({source}, {target})" for source, target in zip(nodes, nodes[1:])]
            return nodes[0], nodes[-1]
        return getattr(self, node.op)(node)

    def sequence(self, node):
        left, right = self.emit(node.children[0]), self.emit(node.children[1])
        self.edges.append(f"({left[1]}, {right[0]})")
        return left[0], right[1]

    def parallel(self, node):
        """Fan out to the branches, join them in a JoinNode, and merge the states it collected."""
        branches = [self.emit(child) for child in node.children]
        fork = self.relay(node, "fork")
        join = self.make(identity(node, "join"), f'JoinNode(name="{identity(node, "join")}")')
        written = ", ".join(f'"{exit}": {tuple(self.contracts[child.uid].outputs)!r}'
                            for (_, exit), child in zip(branches, node.children, strict=True))
        merge = self.make(identity(node, "merge"), f'merging("{identity(node, "merge")}", {{{written}}})')
        self.edges += [f"({fork}, ({', '.join(entry for entry, _ in branches)}))",
                       *(f"({exit}, {join})" for _, exit in branches), f"({join}, {merge})"]
        return fork, merge

    def router(self, node, suffix: str, state: list[str], route: str) -> str:
        """A node that routes: a plain function of its input that gives a state and a route."""
        function = f"{name(node)}_{suffix}"
        self.functions += [f"def {function}(ctx, node_input: dict):",
                           *indent([*state, *self.emitted("state" if state else "node_input", "sync", route)]), "", ""]
        return self.make(identity(node, suffix), f'FunctionNode(func={function}, name="{identity(node, suffix)}")')

    def choice(self, node):
        left, right = self.emit(node.children[0]), self.emit(node.children[1])
        router = self.router(node, "choice", [], f'node_input["{node.params["predicate"]}"]')
        join = self.relay(node, "join")
        self.edges += [f"({router}, {{True: {left[0]}, False: {right[0]}}})", f"({left[1]}, {join})",
                       f"({right[1]}, {join})"]
        return router, join

    def repeat(self, node):
        return self.loop(node)

    def loop(self, node):
        """A loop of either kind. The count of its iterations travels with the state, so that runs of one loop
        beside each other (a map's instances) each keep their own."""
        body = self.emit(node.children[0])
        counter, count = f"_agentsmith_{node.op}_{node.uid}", node.params["count"]
        going = f'state["{counter}"] < {count}'
        ticked = [f'state = {{**node_input, "{counter}": node_input["{counter}"] + 1}}']
        done = self.make(identity(node, "done"), f'counted("{identity(node, "done")}", "{counter}")')
        if node.op == "repeat":
            start = self.make(identity(node, "start"), f'counting("{identity(node, "start")}", "{counter}")')
            self.edges.append(f"({start}, {body[0]})")
        else:  # A loop may not enter its body at all.
            going += f' and state["{node.params["predicate"]}"]'
            start = self.router(node, "start", [f'state = {{**node_input, "{counter}": 0}}'], going)
            self.edges.append(f"({start}, {{True: {body[0]}, False: {done}}})")
        tick = self.router(node, "tick", ticked, going)
        self.edges += [f"({body[1]}, {tick})", f"({tick}, {{True: {body[0]}, False: {done}}})"]
        return start, done

    def mapped(self, node, instance: list[str]) -> str:
        """Define a map's functions, given what an instance does with its `node_input`: the instances run as one
        parallel worker over their states, and their outputs come in the order of the states. Returns the name of
        the map's own function."""
        me, worker = name(node), identity(node, "instances")
        bound = self.option["adk.concurrency"]
        limit = f", max_parallel_workers={bound}" if bound else ""
        items = (f'[{{**node_input, "{node.params["index"]}": index}} '
                 f'for index in range(max(0, min(node_input["{node.params["count"]}"], {MAP_LIMIT})))]')
        self.made += [
            "", f"async def {me}_instance(ctx, node_input: dict):", *indent(instance), "",
            f'{worker} = node({me}_instance, name="{worker}", rerun_on_resume=True, parallel_worker=True{limit})', "",
            f"async def {me}_map(ctx, node_input: dict):", f"    items = {items}",
            f"    updates = await ctx.run_node({worker}, node_input=items) if items else []",
            f"    return {{**node_input, {', '.join(combined(self.contracts[node.children[0].uid].outputs))}}}", ""]
        return f"{me}_map"

    def map(self, node):
        body = self.make(identity(node, "body"), f"{self.compile(node.children[0], identity(node, 'body'))}()")
        function = self.mapped(node, [f"return await ctx.run_node({body}, node_input=node_input)"])
        entry = self.make(identity(node, "map"),
                          f'FunctionNode(func={function}, name="{identity(node, "map")}", rerun_on_resume=True)')
        return entry, entry

    def nested(self, node) -> str:
        """A nested workflow, or a retry: its policy on a nested workflow, or by option on its body's one atom."""
        if node.op == "retry" and self.option["adk.retry"] == "node" and not node.children[0].children:
            return self.leaf(node.children[0], *self.retrying(node), single=True)[0]
        retry = self.retrying(node) if node.op == "retry" else []
        workflow = self.compile(node.children[0], identity(node, "workflow"), retry)
        return self.make(identity(node, "workflow"), f"{workflow}()")

    def subgraph(self, node):
        child = self.nested(node)
        return child, child

    def retry(self, node):
        return self.subgraph(node)

    # --- Workflows ----------------------------------------------------------------------------------------------------

    def body(self, node, root: bool) -> list[str]:
        """The edges of a workflow. Where atoms take fields, a node first passes on the run's message, decoded."""
        entry, _ = self.emit(node)
        if root and self.fields:
            self.edges.append(f"({self.relay(node, 'input')}, {entry})")
            entry = identity(node, "input")
        return [*self.edges, f"(START, {entry})"]

    def compile(self, node, called: str, retry: tuple = (), root: bool = False) -> str:
        """Define the function that makes the workflow of a subtree; returns the function's name."""
        outer, self.made, self.edges = (self.made, self.edges), [], []
        edges = self.body(node, root)
        bound = self.option["adk.concurrency"]
        settings = [f'name="{called}"', "edges=edges", *retry,
                    *([f"timeout={self.option['adk.timeout']!r}"] if self.option["adk.timeout"] else []),
                    *([f"max_concurrency={bound}"] if bound else [])]
        function = f"workflow_{name(node)}"
        made = [line for line, last in zip(self.made, ["", *self.made]) if line or last]  # One blank line at most.
        listed = ["edges = [", *(f"    {edge}," for edge in edges), "]"]
        self.workflows += [f"def {function}():",
                           *indent([*made, *listed, f"return Workflow({', '.join(settings)})"]), "", ""]
        self.made, self.edges = outer
        return function

    def definitions(self) -> list[str]:
        """The tools, the node functions, and the functions that make the workflows."""
        self.root = self.compile(self.case.program.root, "agentsmith", root=True)
        return [*self.tools, *self.functions, *self.workflows]
