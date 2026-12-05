"""An application in the Graph API, as `lowering.py` lowers a workflow.

Every atom is a node, and a composite adds its children's nodes and the edges between them. The subtrees that
LangGraph runs as graphs of their own (a subgraph, a map's body, a composite body of a recovery or a retry) are
compiled by functions of their own, children before the graphs that use them, and again after a restart.
"""

from ....analysis import LOOPS
from ....contracts import Type
from ....export import combined, indent
from ....specs.core import MAP_LIMIT
from .actions import Atoms, name

CHECKPOINTERS = {"inherit": None, "per-thread": True, "none": False, None: None}  # A child graph's own checkpointer.


def node_name(node, suffix="node") -> str:
    return f"{name(node)}_{suffix}"


def channel(node) -> str:
    """A node's own state channel (a loop's counter, a map's collector); fields never start with `_`."""
    return f"_agentsmith_{node.op}_{name(node)}"


class Graph(Atoms):
    def __init__(self, case, analysis, option):
        super().__init__(case, analysis, option)
        self.heap = False  # Whether the application has a store; `runtime.build` says.
        self.functions: list[str] = []  # The nodes' functions.
        self.schemas: list[str] = []  # Each graph's output schema.
        self.compilers: list[str] = []  # Each graph's compile function.
        self.children: list[str] = []  # The child graphs, in the order they are compiled.
        self.wiring: list[str] = []  # The builder calls of the graph being emitted.
        self.returning: tuple | None = None  # The node that graph returns to in its parent, and its outputs.

    # --- Nodes --------------------------------------------------------------------------------------------------------

    def define(self, function: str, body: list[str], parameters: str = "state: dict", coroutine=False) -> str:
        self.functions += [f"{'async def' if coroutine else 'def'} {function}({parameters}):", *indent(body), "", ""]
        return function

    @property
    def timeout(self) -> str | None:
        """The timeout policy of every node that runs one of the workflow's components."""
        return "TIMEOUT" if self.option["langgraph.timeout"] else None

    def finish(self, update: str, tail: bool, destination: str | None = None) -> list[str]:
        """How a node's update leaves it: as it is, with the node to go to, or, from the last node of a subgraph
        that returns directly, as the subgraph's output sent to the parent."""
        if tail and self.returning and self.option["langgraph.lowering"] == "direct-return":
            target, fields = self.returning
            keys = "".join(f'"{key}", ' for key in fields)
            return [f"successor = {{**state, **{update}}}",
                    f"return Command(update={{key: successor[key] for key in ({keys})}}, "
                    f'goto="{target}", graph=Command.PARENT)']
        return [f'return Command(update={update}, goto="{destination}")' if destination else f"return {update}"]

    def action(self, node, tail=False, destination=None, timed=True) -> str:
        """An atom as a node function; returns the function's name. A model's function is a coroutine under an
        asynchronous API, and under a timeout policy so is every node's own function: LangGraph times only those."""
        statements, update = self.atom(node)
        return self.define(node_name(node), [*self.waiting(node), *statements, *self.finish(update, tail, destination)],
                           "state: dict, runtime: Runtime", self.awaits(node) or timed and bool(self.timeout))

    def add_node(self, node: str, function: str, **keywords):
        given = "".join(f", {key}={value}" for key, value in keywords.items() if value)
        self.wiring.append(f'builder.add_node("{node}", {function}{given})')

    def add_edge(self, source: str, target: str):
        self.wiring.append(f"builder.add_edge({source}, {target})")

    def add_exit(self, node: str, tail: bool):
        self.add_node(node, self.define(node, self.finish("{}", tail)), defer=self.option["langgraph.defer"])

    def route(self, node: str, update: str, successor: str, targets: tuple):
        """A node writing `update`, then going to `successor` of the updated state: through a conditional edge, or
        through the node's own Command."""
        if self.option["langgraph.routing"] == "command":
            self.define(node, [f"written = {update}", "state = {**state, **written}",
                               f"return Command(update=written, goto={successor})"])
            self.add_node(node, node, destinations=repr(targets))
        else:
            self.add_node(node, self.define(node, [f"return {update}"]))
            self.define(f"{node}_next", [f"return {successor}"])
            self.wiring.append(f'builder.add_conditional_edges("{node}", {node}_next, {list(targets)!r})')

    def materialize(self, node) -> str:
        """What add_node takes for a subtree: an atom's function, or the subtree's compiled graph."""
        return self.action(node) if not node.children else self.child(node)

    def emit(self, node, tail=False) -> tuple[str, str]:
        """Add the node's nodes and edges to the graph being emitted; returns its entry and its exit."""
        if node.children:
            return getattr(self, node.op)(node, tail)
        cached = self.option["langgraph.cache"] and node.uid in self.analysis.cacheable
        policy = "CachePolicy()" if cached else None
        self.add_node(node_name(node), self.action(node, tail), cache_policy=policy, timeout=self.timeout)
        return node_name(node), node_name(node)

    # --- Composites ---------------------------------------------------------------------------------------------------

    def sequence(self, node, tail):
        left, right = self.emit(node.children[0]), self.emit(node.children[1], tail)
        self.add_edge(f'"{left[1]}"', f'"{right[0]}"')
        return left[0], right[1]

    def parallel(self, node, tail):
        branches = [self.emit(child) for child in node.children]
        start, end = node_name(node, "fork"), node_name(node, "join")
        self.add_node(start, self.define(start, ["return {}"]))
        self.add_exit(end, tail)
        for entry, _ in branches:
            self.add_edge(f'"{start}"', f'"{entry}"')
        self.add_edge(repr([exit for _, exit in branches]), f'"{end}"')
        return start, end

    def choice(self, node, tail):
        start, end = node_name(node, "choose"), node_name(node, "join")
        left, right = self.emit(node.children[0]), self.emit(node.children[1])
        self.add_exit(end, tail)
        self.route(start, "{}", f'"{left[0]}" if state["{node.params["predicate"]}"] else "{right[0]}"',
                   (left[0], right[0]))
        self.add_edge(f'"{left[1]}"', f'"{end}"')
        self.add_edge(f'"{right[1]}"', f'"{end}"')
        return start, end

    def repeat(self, node, tail):
        counter, count = channel(node), node.params["count"]
        start, tick, end = (node_name(node, suffix) for suffix in ("start", "tick", "done"))
        body = self.emit(node.children[0])
        self.add_node(start, self.define(start, [f'return {{"{counter}": 0}}']))
        self.add_exit(end, tail)
        self.add_edge(f'"{start}"', f'"{body[0]}"')
        self.add_edge(f'"{body[1]}"', f'"{tick}"')
        self.route(tick, f'{{"{counter}": state["{counter}"] + 1}}',
                   f'"{body[0]}" if state["{counter}"] < {count} else "{end}"', (body[0], end))
        return start, end

    def loop(self, node, tail):
        """Enter and go round while the predicate holds and the count allows, as a back edge would."""
        counter, count, predicate = channel(node), node.params["count"], node.params["predicate"]
        start, tick, end = (node_name(node, suffix) for suffix in ("start", "tick", "done"))
        body = self.emit(node.children[0])
        self.add_exit(end, tail)
        proceed = f'"{body[0]}" if state["{counter}"] < {count} and state["{predicate}"] else "{end}"'
        self.route(start, f'{{"{counter}": 0}}', proceed, (body[0], end))
        self.add_edge(f'"{body[1]}"', f'"{tick}"')
        self.route(tick, f'{{"{counter}": state["{counter}"] + 1}}', proceed, (body[0], end))
        return start, end

    def map(self, node, tail):
        """Send one task per instance to a node running the body's compiled graph; join in index order."""
        body, collector, index = node.children[0], channel(node), node.params["index"]
        graph = self.child(body)
        start, run, end = (node_name(node, suffix) for suffix in ("map", "instance", "combine"))
        cleared = "Overwrite([])" if self.option["langgraph.reset"] == "overwrite" else "None"
        update = ", ".join([*combined(self.contracts[body.uid].outputs), f'"{collector}": {cleared}'])
        self.add_node(start, self.define(start, [f'return {{"{collector}": {cleared}}}']))
        ran = f"await {graph}.ainvoke(state)" if self.asynchronous else f"{graph}.invoke(state)"
        self.add_node(run, self.define(run, [f'return {{"{collector}": [(state["{index}"], {ran})]}}'],
                                       coroutine=self.asynchronous), timeout=self.timeout)
        self.add_node(end, self.define(end, [
            f'updates = [update for _, update in sorted(state["{collector}"], key=lambda result: result[0])]',
            *self.finish(f"{{{update}}}", tail)]), defer=self.option["langgraph.defer"])
        self.define(f"{start}_next", [
            f'count = max(0, min(state["{node.params["count"]}"], {MAP_LIMIT}))',
            f'return [Send("{run}", {{**visible(state), "{index}": i}}) for i in range(count)] or "{end}"'])
        self.wiring.append(f'builder.add_conditional_edges("{start}", {start}_next, {[run, end]!r})')
        self.add_edge(f'"{run}"', f'"{end}"')
        return start, end

    def subgraph(self, node, tail):
        entry, exit = node_name(node), node_name(node, "return")
        self.add_node(entry, self.child(node.children[0], return_target=exit), timeout=self.timeout)
        self.add_edge(f'"{entry}"', f'"{exit}"')
        self.add_exit(exit, tail)
        return entry, exit

    def recover(self, node, tail):
        """The body is one node whose error handler catches the workflow's failures: an atomic handler runs in the
        error handler, and a composite one is routed to, its nodes beside the body's."""
        body, handler = node.children
        entry, exit = node_name(node), node_name(node, "recover")
        if handler.children:
            routed = self.emit(handler)
            handling, destinations = [f'return Command(goto="{routed[0]}")'], (exit, routed[0])
            self.add_edge(f'"{routed[1]}"', f'"{exit}"')
        else:
            handled = f"{self.action(handler, tail, exit, timed=False)}(state, runtime)"
            handling, destinations = [f"return {'await ' if self.awaits(handler) else ''}{handled}"], (exit,)
        recovery = self.define(f"{entry}_handler", [
            "if isinstance(error.error, BaseException) and not isinstance(error.error, Failure):",
            "    raise error.error  # Not a failure of the workflow.", *handling],
            "state: dict, error: NodeError, runtime: Runtime", not handler.children and self.awaits(handler))
        self.add_node(entry, self.materialize(body), error_handler=recovery, retry_policy="RetryPolicy(max_attempts=1)",
                      destinations=repr(destinations), timeout=self.timeout)
        self.add_edge(f'"{entry}"', f'"{exit}"')
        self.add_exit(exit, tail)
        return entry, exit

    def retry(self, node, tail):
        entry, exit = node_name(node), node_name(node, "retried")
        policy = (f"RetryPolicy(max_attempts={node.params['attempts']}, initial_interval=0, jitter=False, "
                  "retry_on=Failure)")
        self.add_node(entry, self.materialize(node.children[0]), retry_policy=policy, timeout=self.timeout)
        self.add_edge(f'"{entry}"', f'"{exit}"')
        self.add_exit(exit, tail)
        return entry, exit

    # --- Graphs -------------------------------------------------------------------------------------------------------

    def schema(self, schema_name: str, fields: dict, collectors=()) -> str:
        """A state schema: plain fields in LangGraph's default last-value channels, and a map's collector in a
        channel with a reducer."""
        reducer = "DeltaChannel(collected)" if self.option["langgraph.collector"] == "delta" else "collect"
        typed = [f'"{key}": {dtype.python_type.__name__}' for key, dtype in fields.items()]
        typed += [f'"{key}": Annotated[list, {reducer}]' for key in collectors]
        return f'{schema_name} = TypedDict("{schema_name}", {{{", ".join(typed)}}})'

    def compile(self, node, graph: str, returning: tuple | None, checkpointer: str) -> str:
        """Define the function that compiles the graph of a subtree; returns the function's name."""
        outer = self.wiring, self.returning
        self.wiring, self.returning = [], returning
        entry, exit = self.emit(node, tail=True)
        output = self.analysis.final_schema if graph == "application" else self.contracts[node.uid].outputs
        self.schemas.append(self.schema(f"Output_{name(node)}", output))
        arguments = ", ".join(filter(None, ["store=store" if self.heap else "",
                                            "cache=cache" if self.option["langgraph.cache"] else "", checkpointer]))
        timeout = self.option["langgraph.step_timeout"]
        self.compilers += [f"def compile_{name(node)}({'checkpointer=None' if graph == 'application' else ''}):",
                           f"    builder = StateGraph(State, output_schema=Output_{name(node)})",
                           *indent(self.wiring), f'    builder.add_edge(START, "{entry}")',
                           f'    builder.add_edge("{exit}", END)', f"    graph = builder.compile({arguments})",
                           *([f"    graph.step_timeout = {timeout!r}"] if timeout else []),
                           "    return graph", "", ""]
        self.wiring, self.returning = outer
        return f"compile_{name(node)}"

    def child(self, node, return_target=None) -> str:
        """Compile a subtree as a graph of its own; returns the global that holds it."""
        own = CHECKPOINTERS[self.option["langgraph.subgraph_checkpointer"]]
        returning = (return_target, self.contracts[node.uid].outputs) if return_target else None
        self.compile(node, f"graph_{name(node)}", returning, f"checkpointer={own!r}" if own is not None else "")
        self.children.append(name(node))
        return f"graph_{name(node)}"

    def definitions(self) -> list[str]:
        """The state schema, the nodes' functions and the functions that compile the graphs."""
        root, nodes = self.case.program.root, list(self.case.program.root.walk())
        self.compile(root, "application", None, "checkpointer=checkpointer")
        fields = {**self.analysis.final_schema, **{channel(item): Type.INT for item in nodes if item.op in LOOPS},
                  **{item.params["index"]: Type.INT for item in nodes if item.op == "map"}}
        state = self.schema("State", fields, [channel(item) for item in nodes if item.op == "map"])
        return [*self.tools, state, *self.schemas, "", "", *self.functions, *self.compilers]

    def compiled(self, checkpointer: str) -> list[str]:
        """The statements that compile the child graphs, then the application."""
        globals_ = [f"global {', '.join(f'graph_{child}' for child in self.children)}"] if self.children else []
        return [*globals_, *(f"graph_{child} = compile_{child}()" for child in self.children),
                f"application = compile_{name(self.case.program.root)}({checkpointer})"]
