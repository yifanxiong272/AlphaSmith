"""An application built with WorkflowBuilder, as `lowering.py` lowers a workflow.

Every atom is an executor, and a composite adds its children's executors and the edges between them. A function
makes each workflow, a nested one before the workflow whose WorkflowExecutor runs it, with executors of its own every
time: at the start and again after a restart.
"""

from ....analysis import pauses
from ....export import indent, merged, name
from ..lowering import MARGIN, step_bound
from .actions import Atoms


def identity(node, suffix="node") -> str:
    """An executor's identity, which also names it inside the function that makes its workflow."""
    return f"n_{name(node)}_{suffix}"


class Graph(Atoms):
    def __init__(self, case, analysis, option):
        super().__init__(case, analysis, option)
        self.intercept = option["microsoft.requests"] == "intercept"  # The parent forwards a sub-workflow's requests.
        self.handlers: list[str] = []  # The atoms' handlers.
        self.workflows: list[str] = []  # The functions that make the workflows, nested ones first.
        self.made: list[str] = []  # The executors of the workflow being made.
        self.wired: list[str] = []  # Its edges.
        self.nested: list[str] = []  # Its WorkflowExecutors.
        # Whether the application keeps its WorkflowExecutors, whose workflows' state holds heap cells.
        self.kept = self.stateful and any(node.op == "subgraph" for node in case.program.root.walk())

    def make(self, executor: str, expression: str) -> str:
        self.made.append(f"{executor} = {expression}")
        return executor

    def relay(self, node, suffix: str) -> str:
        return self.make(identity(node, suffix), f'relay("{identity(node, suffix)}")')

    def edge(self, source: str, target: str) -> None:
        self.wired.append(f"builder.add_edge({source}, {target})")

    def action(self, node) -> str:
        """An atom as an executor: a function over its packet, or for a request an executor class that pauses
        through `request_info` and goes on in its response handler."""
        me, context = identity(node), "ctx: WorkflowContext[Packet]"
        statements, update = self.atom(node)
        if node.op == "request":  # Run as an agent, the workflow has its requests answered by JSON text.
            asked, answer = ("str", "json.loads(response)") if self.agent else ("int", "response")
            self.handlers += [
                f"class {name(node)}(Executor):", "    @handler",
                f"    async def pause(self, packet: Packet, {context}) -> None:",
                f'        await ctx.request_info(Pause("{node.uid}", packet), {asked})', "", "    @response_handler",
                f"    async def resume(self, original_request: Pause, response: {asked}, {context}) -> None:",
                *indent(indent([f"state, answer = original_request.packet.data, {answer}", *self.waiting(node),
                                f"await ctx.send_message(Packet({merged(update)}, self.id))"])), "", ""]
            return self.make(me, f'{name(node)}(id="{me}")')
        self.handlers += [f"async def {name(node)}(packet: Packet, {context}):",
                          *indent(["state = packet.data", *self.waiting(node), *statements,
                                   f'await ctx.send_message(Packet({merged(update)}, "{me}"))']), "", ""]
        return self.make(me, f'FunctionExecutor({name(node)}, id="{me}")')

    def emit(self, node) -> tuple[str, str]:
        """Add the node's executors and edges; returns the executors it starts and ends with."""
        if not node.children:
            executor = self.action(node)
            return executor, executor
        return getattr(self, node.op)(node)

    def sequence(self, node):
        left, right = self.emit(node.children[0]), self.emit(node.children[1])
        self.edge(left[1], right[0])
        return left[0], right[1]

    def parallel(self, node):
        """Fan out to the branches and in again; an executor after each branch names the branch its packet is of."""
        branches = [self.emit(child) for child in node.children]
        fork = self.relay(node, "fork")
        tags = [self.relay(child, "branch") for child in node.children]
        outputs = ", ".join(f'"{tag}": {tuple(self.contracts[child.uid].outputs)!r}'
                            for tag, child in zip(tags, node.children, strict=True))
        join = self.make(identity(node, "join"), f'join("{identity(node, "join")}", {{{outputs}}})')
        self.wired.append(f"builder.add_fan_out_edges({fork}, [{', '.join(entry for entry, _ in branches)}])")
        for (_, exit), tag in zip(branches, tags, strict=True):
            self.edge(exit, tag)
        self.wired.append(f"builder.add_fan_in_edges([{', '.join(tags)}], {join})")
        return fork, join

    def choice(self, node):
        """Route by the option's way: the router's own targeted send, conditional edges, or a switch-case group."""
        left, right = self.emit(node.children[0]), self.emit(node.children[1])
        me, routing = identity(node, "choice"), self.option["microsoft.routing"]
        holds = f'lambda packet: packet.data["{node.params["predicate"]}"]'
        if routing == "targeted":
            router = self.make(me, f'router("{me}", "{node.params["predicate"]}", "{left[0]}", "{right[0]}")')
            self.edge(router, left[0])
            self.edge(router, right[0])
        elif routing == "conditional-edges":  # Edge conditions are not exclusive; these two are complementary.
            router = self.relay(node, "choice")
            self.wired += [f"builder.add_edge({router}, {left[0]}, condition={holds})",
                           f'builder.add_edge({router}, {right[0]}, condition=lambda packet: not '
                           f'packet.data["{node.params["predicate"]}"])']
        else:
            router = self.relay(node, "choice")
            self.wired.append(f"builder.add_switch_case_edge_group({router}, [Case(condition={holds}, "
                              f"target={left[0]}), Default(target={right[0]})])")
        join = self.relay(node, "join")
        self.edge(left[1], join)
        self.edge(right[1], join)
        return router, join

    def repeat(self, node):
        return self.loop(node)

    def loop(self, node):
        """A loop of either kind: an executor enters it, one follows each iteration, and both count in the state."""
        body, done = self.emit(node.children[0]), self.relay(node, "done")
        start, tick = identity(node, "start"), identity(node, "tick")
        counted = f'"{start}", "{tick}", "agentsmith:{node.op}:{node.uid}", {node.params["count"]}'
        if node.op == "repeat":
            self.made.append(f'{start}, {tick} = repeating({counted}, "{body[0]}", "{done}")')
            self.edge(start, body[0])
        else:  # A loop may not enter its body at all.
            self.made.append(f'{start}, {tick} = looping({counted}, "{node.params["predicate"]}", "{body[0]}", '
                             f'"{done}")')
            self.edge(start, body[0])
            self.edge(start, done)
        for source, target in ((body[1], tick), (tick, body[0]), (tick, done)):
            self.edge(source, target)
        return start, done

    def subgraph(self, node):
        """A nested workflow, run by a WorkflowExecutor: its requests propagate to the application as its own, or
        reach the parent as messages, which an executor there forwards and answers."""
        me, workflow = identity(node, "subgraph"), self.compile(node.children[0], nested=True)
        child = self.make(me, f'WorkflowExecutor({workflow}(), id="{me}", propagate_request={not self.intercept})')
        self.nested.append(child)
        if self.intercept and any(item.op == "request" for item in node.walk()):
            interceptor = self.make(f"{me}_requests", f"{'TextInterceptor' if self.agent else 'Interceptor'}({child})")
            self.edge(child, interceptor)
            self.edge(interceptor, child)
        return child, child

    def compile(self, node, nested: bool = False) -> str:
        """Define the function that makes the workflow of a subtree; returns the function's name. The bound on the
        workflow's supersteps is the tool's: what the tree can take, each pause's activations, and a margin."""
        outer, self.made, self.wired, self.nested = (self.made, self.wired, self.nested), [], [], []
        entry, exit = self.emit(node)
        surfaced = self.agent and not nested  # Run as an agent: the input and the output are JSON text.
        sink = self.make(identity(node, "return"),
                         f'FunctionExecutor({"answered" if surfaced else "finish"}, id="{identity(node, "return")}")')
        self.edge(exit, sink)
        if surfaced:
            start = self.make(identity(node, "input"), f'FunctionExecutor(accepted, id="{identity(node, "input")}")')
            self.edge(start, entry)
            entry = start
        bound = step_bound(node) + (4 if self.intercept else 2) * pauses(node) + 1 + surfaced + MARGIN
        settings = [f"start_executor={entry}", *([self.given] if self.given and not nested else []),
                    f"max_iterations={bound}"]
        if self.option["microsoft.outputs"] == "designated":
            settings.append(f"output_from=[{sink}]")
        kept = ([f"subworkflows[:] = [{', '.join(self.nested)}]  # Their state holds heap cells."]
                if self.kept and not nested else [])
        function = f"workflow_{name(node)}"
        built = [*self.made, f"builder = WorkflowBuilder({', '.join(settings)})", *self.wired, *kept,
                 "return builder.build()"]
        self.workflows += [f"def {function}():", *indent(built), "", ""]
        self.made, self.wired, self.nested = outer
        return function

    def definitions(self) -> list[str]:
        """The tools, the handlers, and the functions that make the workflows."""
        self.root = self.compile(self.case.program.root)
        holding = ["subworkflows = []", "", ""] if self.kept else []
        return [*self.tools, *self.handlers, *holding, *self.workflows]

    def compiled(self) -> list[str]:
        """The statement that makes the application."""
        return [f"application = {self.root}()"]

    def cells(self) -> list[str]:
        """The statements that read the cells in the workflows' state: the application's from its last checkpoint,
        and each nested workflow's from the checkpoint that its WorkflowExecutor saves when asked."""
        children = (["for child in subworkflows:",
                     '    heap.update(cells((await child.on_checkpoint_save())["sub_workflow_checkpoint"].state))']
                    if self.kept else [])
        return ["if (checkpoint := application.get_last_checkpoint_id()) is not None:",
                "    heap.update(cells((await storage.load(checkpoint)).state, nested=False))", *children]
