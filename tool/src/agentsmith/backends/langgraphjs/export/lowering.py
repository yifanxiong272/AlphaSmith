"""An application as StateGraphs, as `Lowering` in `js/server.mjs` lowers a workflow.

Every atom is a node, and a composite adds its children's nodes and the edges between them. The subtrees that
LangGraph.js runs as graphs of their own (a nested workflow, a map's body, a composite body of a recovery or a retry)
are compiled by functions of their own, inside the function of the graph that uses them, and again after a restart.
"""

from ....analysis import LOOPS
from ....contracts import Type
from ....export import js_literal as literal, js_nest as nest, name
from ....specs.core import MAP_LIMIT
from .actions import Atoms

CHECKPOINTERS = {"inherit": "", "per-thread": "true", "none": "false", None: ""}  # A child graph's own checkpointer.
TIMEOUTS = {"run": "{ runTimeout: 3600000 }", "idle": "{ idleTimeout: 3600000 }"}  # Milliseconds; never reached.
RETRIED = "retryOn: (error) => failures(error) !== null"  # Only the workflow's failures are retried.


def node_name(node, suffix="node") -> str:
    return f"{name(node)}_{suffix}"


def channel(node) -> str:
    """A node's own state channel (a loop's counter, a map's collector); fields never start with `_`."""
    return f"_agentsmith_{node.op}_{name(node)}"


def combined(outputs: dict, updates: str) -> str:
    """The items of a map's update: each output field of its body, combined over the instances' updates in order."""
    return ", ".join(
        f"{key}: {updates}.reduce((all, update) => all {'||' if dtype is Type.BOOL else '+'} update.{key}, "
        f"{literal(dtype.python_type())})" for key, dtype in outputs.items())


def instances(node, state: str) -> str:
    """The expression of the states that a map's instances start from, in index order."""
    return (f"Array.from({{ length: Math.max(0, Math.min({state}.{node.params['count']}, {MAP_LIMIT})) }}, "
            f"(_, index) => ({{ ...visible({state}), {node.params['index']}: index }}))")


class Graph(Atoms):
    def __init__(self, case, analysis, option):
        super().__init__(case, analysis, option)
        self.functions: list[str] = []  # The atoms' functions.
        self.defined: set[str] = set()  # Their names.
        self.compilers: list[str] = []  # Each graph's compile function, a child's before its parent's.
        self.wiring: list[str] = []  # The builder calls of the graph being emitted.

    # --- Nodes --------------------------------------------------------------------------------------------------------

    def action(self, node) -> str:
        """An atom as a node function over the graph's state and its config; returns the function's name."""
        if node_name(node) not in self.defined:
            statements, update = self.atom(node)
            self.defined.add(node_name(node))
            self.functions += [f"async function {node_name(node)}(state, config) {{",
                               *nest(["state = visible(state);", *self.waiting(node), *statements,
                                      f"return {update};"]),
                               "}", ""]
        return node_name(node)

    def timed(self) -> list[str]:
        """The timeout policy of every node that runs one of the workflow's components."""
        timeout = self.option["langgraphjs.timeout"]
        return [f"timeout: {TIMEOUTS[timeout]}"] if timeout else []

    def deferred(self) -> list[str]:
        """Join and exit nodes may wait until nothing else is pending."""
        return ["defer: true"] if self.option["langgraphjs.defer"] else []

    def cached(self, node, state: str = "input") -> list[str]:
        """The cache policy of a node that LangGraph.js may serve from its cache: its default key, or by option the
        fields that the node's component reads."""
        if not self.option["langgraphjs.cache"] or node.uid not in self.analysis.cacheable:
            return []
        if self.option["langgraphjs.cache_key"] != "reads":
            return ["cachePolicy: true"]
        reads = literal(sorted(self.contracts[node.uid].inputs))
        return [f"cachePolicy: {{ keyFunc: ([input]) => "
                f"JSON.stringify({reads}.map((key) => {state}?.[key] ?? null)) }}"]

    def add(self, node: str, action: str, options: list[str] = ()) -> None:
        given = f", {{ {', '.join(options)} }}" if options else ""
        self.wiring.append(f'builder.addNode("{node}", {action}{given});')

    def add_edge(self, source: str, target: str) -> None:
        self.wiring.append(f"builder.addEdge({source}, {target});")

    def add_exit(self, node: str) -> None:
        self.add(node, "() => ({})", self.deferred())

    def route(self, node: str, update: str, successor: str, targets: tuple) -> None:
        """A node that writes `update`, then goes to `successor` of the updated state: through a conditional edge,
        or through the node's own Command."""
        ends = literal(list(targets))
        if self.option["langgraphjs.routing"] == "command":
            self.wiring += [f'builder.addNode("{node}", async (state) => {{', f"  const written = {update};",
                            "  state = { ...state, ...written };",
                            f"  return new Command({{ update: written, goto: {successor} }});",
                            f"}}, {{ ends: {ends} }});"]
        else:
            self.add(node, f"(state) => ({update})")
            self.wiring.append(f'builder.addConditionalEdges("{node}", (state) => {successor}, {ends});')

    def materialize(self, node) -> str:
        """What addNode takes for a subtree: an atom's function, or the subtree's compiled graph."""
        return self.action(node) if not node.children else self.child(node)

    def emit(self, node) -> tuple[str, str]:
        """Add the node's nodes and edges to the graph being emitted; returns its entry and its exit."""
        if node.children:
            return getattr(self, node.op)(node)
        self.add(node_name(node), self.action(node), [*self.cached(node), *self.timed()])
        return node_name(node), node_name(node)

    # --- Composites ---------------------------------------------------------------------------------------------------

    def sequence(self, node):
        left, right = self.emit(node.children[0]), self.emit(node.children[1])
        self.add_edge(f'"{left[1]}"', f'"{right[0]}"')
        return left[0], right[1]

    def parallel(self, node):
        branches = [self.emit(child) for child in node.children]
        start, end = node_name(node, "fork"), node_name(node, "join")
        self.add(start, "() => ({})")
        self.add_exit(end)
        for entry, _ in branches:
            self.add_edge(f'"{start}"', f'"{entry}"')
        self.add_edge(literal([exit for _, exit in branches]), f'"{end}"')
        return start, end

    def choice(self, node):
        start, end = node_name(node, "choose"), node_name(node, "join")
        left, right = self.emit(node.children[0]), self.emit(node.children[1])
        self.add_exit(end)
        self.route(start, "{}", f'state.{node.params["predicate"]} ? "{left[0]}" : "{right[0]}"', (left[0], right[0]))
        self.add_edge(f'"{left[1]}"', f'"{end}"')
        self.add_edge(f'"{right[1]}"', f'"{end}"')
        return start, end

    def repeat(self, node):
        counter, count = channel(node), node.params["count"]
        start, tick, end = (node_name(node, suffix) for suffix in ("start", "tick", "done"))
        body = self.emit(node.children[0])
        self.add(start, f"() => ({{ {counter}: 0 }})")
        self.add_exit(end)
        self.add_edge(f'"{start}"', f'"{body[0]}"')
        self.add_edge(f'"{body[1]}"', f'"{tick}"')
        self.route(tick, f"{{ {counter}: state.{counter} + 1 }}",
                   f'state.{counter} < {count} ? "{body[0]}" : "{end}"', (body[0], end))
        return start, end

    def loop(self, node):
        """Enter and go round while the predicate holds and the count allows."""
        counter, count, predicate = channel(node), node.params["count"], node.params["predicate"]
        start, tick, end = (node_name(node, suffix) for suffix in ("start", "tick", "done"))
        body = self.emit(node.children[0])
        self.add_exit(end)
        proceed = f'state.{counter} < {count} && state.{predicate} ? "{body[0]}" : "{end}"'
        self.route(start, f"{{ {counter}: 0 }}", proceed, (body[0], end))
        self.add_edge(f'"{body[1]}"', f'"{tick}"')
        self.route(tick, f"{{ {counter}: state.{counter} + 1 }}", proceed, (body[0], end))
        return start, end

    def map(self, node):
        """One task per instance runs the body's graph, and the results join in index order. The collection is
        cleared by a null, which the reducer reads as a reset, or by an Overwrite, which bypasses the reducer."""
        body, collector = node.children[0], channel(node)
        graph = f"graph_{name(body)}"
        self.wiring.append(f"const {graph} = {self.child(body)};")
        start, run, end = (node_name(node, suffix) for suffix in ("map", "instance", "combine"))
        cleared = "new Overwrite([])" if self.option["langgraphjs.reset"] == "overwrite" else "null"
        self.add(start, f"() => ({{ {collector}: {cleared} }})")
        self.add(run, f"async (state, config) => ({{ {collector}: [[state.{node.params['index']}, "
                      f"await {graph}.invoke(state, config)]] }})", self.timed())
        given = f", {{ {', '.join(self.deferred())} }}" if self.deferred() else ""
        self.wiring += [
            f'builder.addNode("{end}", (state) => {{',
            f"  const updates = [...state.{collector}].sort((a, b) => a[0] - b[0]).map(([, update]) => update);",
            f"  return {{ {combined(self.contracts[body.uid].outputs, 'updates')}, {collector}: {cleared} }};",
            f"}}{given});",
            f'builder.addConditionalEdges("{start}", (state) => {{', f"  const states = {instances(node, 'state')};",
            f'  return states.length ? states.map((item) => new Send("{run}", item)) : "{end}";',
            f"}}, {literal([run, end])});"]
        self.add_edge(f'"{run}"', f'"{end}"')
        return start, end

    def subgraph(self, node):
        entry, exit = node_name(node), node_name(node, "return")
        self.add(entry, self.child(node.children[0]), self.timed())
        self.add_edge(f'"{entry}"', f'"{exit}"')
        self.add_exit(exit)
        return entry, exit

    def recover(self, node):
        """The body is one node whose error handler handles the workflow's failures: an atomic handler runs in the
        error handler, and a composite one is routed to, its nodes beside the body's."""
        body, handler = node.children
        entry, exit = node_name(node), node_name(node, "recover")
        routed = self.emit(handler) if handler.children else None
        going = (f'return new Command({{ goto: "{routed[0]}" }});' if routed else
                 f'return new Command({{ update: await {self.action(handler)}(state, config), goto: "{exit}" }});')
        ends = literal([exit, routed[0]] if routed else [exit])
        self.wiring += [f'builder.addNode("{entry}", {self.materialize(body)}, {{',
                        *nest([*(f"{item}," for item in self.timed()), "retryPolicy: { maxAttempts: 1 },",
                               f"ends: {ends},", "errorHandler: async (state, error, config) => {",
                               "  handled(error.error);", f"  {going}", "},"]), "});"]
        self.add_edge(f'"{entry}"', f'"{exit}"')
        if routed:
            self.add_edge(f'"{routed[1]}"', f'"{exit}"')
        self.add_exit(exit)
        return entry, exit

    def retry(self, node):
        entry, exit = node_name(node), node_name(node, "retried")
        policy = (f"retryPolicy: {{ maxAttempts: {node.params['attempts']}, initialInterval: 0, jitter: false, "
                  f"{RETRIED} }}")
        self.add(entry, self.materialize(node.children[0]), [*self.timed(), policy])
        self.add_edge(f'"{entry}"', f'"{exit}"')
        self.add_exit(exit)
        return entry, exit

    # --- Graphs -------------------------------------------------------------------------------------------------------

    def compile(self, node, output: list[str], root: bool = False) -> str:
        """Define the function that compiles the graph of a subtree; returns the function's name. Static
        interrupts are the application's graph's alone."""
        outer, self.wiring = self.wiring, []
        entry, exit = self.emit(node)
        shown = ", ".join(f"{key}: Annotation()" for key in output)
        breakpoints = self.option["langgraphjs.breakpoints"]
        given = ["checkpointer", "store", *(["cache"] if self.option["langgraphjs.cache"] else []),
                 *([f'interrupt{breakpoints.capitalize()}: "*"'] if root and breakpoints != "none" else [])]
        timeout = self.option["langgraphjs.step_timeout"]
        self.compilers += [
            f"function compile_{name(node)}(checkpointer) {{",
            *nest(["const builder = new StateGraph({", "  stateSchema: Annotation.Root(channels()),",
                   f"  output: Annotation.Root({{ {shown} }}),", "});", *self.wiring,
                   f'builder.addEdge(START, "{entry}").addEdge("{exit}", END);',
                   f"const graph = builder.compile({{ {', '.join(given)} }});",
                   *([f"graph.stepTimeout = {timeout * 1000};"] if timeout else []), "return graph;"]), "}", ""]
        self.wiring = outer
        return f"compile_{name(node)}"

    def child(self, node) -> str:
        """The expression that compiles a subtree as a graph of its own: with its parent's checkpointer, with one of
        its own per thread, or with none."""
        own = CHECKPOINTERS[self.option["langgraphjs.subgraph_checkpointer"]]
        return f"{self.compile(node, sorted(self.contracts[node.uid].outputs))}({own})"

    def definitions(self) -> list[str]:
        """The tools, the graphs' channels, the atoms' functions and the functions that compile the graphs."""
        nodes = list(self.case.program.root.walk())
        self.compile(self.case.program.root, sorted(self.analysis.final_schema), root=True)
        # A map's collector is a channel with a reducer, or by option a DeltaChannel, whose checkpoints keep its
        # writes and replay them through the reducer.
        collector = ("() => new DeltaChannel((collected, reports) => reports.reduce(collect, collected))"
                     if self.option["langgraphjs.collector"] == "delta" else
                     "Annotation({ reducer: collect, default: () => [] })")
        plain = [*sorted(self.analysis.final_schema), *(channel(item) for item in nodes if item.op in LOOPS),
                 *(item.params["index"] for item in nodes if item.op == "map")]
        fields = [*(f"{key}: Annotation()," for key in dict.fromkeys(plain)),
                  *(f"{channel(item)}: {collector}," for item in nodes if item.op == "map")]
        channels = ["// The channels of every graph: the workflow's fields, and the channels of its loops and maps.",
                    "const channels = () => ({", *nest(fields), "});", ""]
        return [*self.tools, *channels, *self.functions, *self.compilers]

    def compiled(self) -> str:
        """The expression that compiles the application over a checkpointer."""
        return f"compile_{name(self.case.program.root)}"
