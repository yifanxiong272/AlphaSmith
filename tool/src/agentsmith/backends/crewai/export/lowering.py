"""An application as Flows of methods, as `lowering.py` lowers a workflow.

Every node becomes methods that the completion of others triggers, so the flow's listeners are the program's control
flow: a sequence listens to its first part, a parallel's join is `and_` of its branches, a choice is a router whose
labels start its branches, and a loop is a router that sends its body's label again. The methods read and write the
flow's one state. CrewAI recovers and retries no listener, so a recovery, a retry, a map and, by option, a nested
workflow run their body as a Flow of its own inside one method.
"""

from math import prod

from ....analysis import LOOPS, pauses
from ....export import combined, indent, name
from ....specs.core import MAP_LIMIT
from ..lowering import counter
from .actions import Atoms


class Flows(Atoms):
    def __init__(self, case, analysis, option):
        super().__init__(case, analysis, option)
        self.feedback = option["crewai.feedback"] or "pause"  # How a request gets its reply.
        self.typed = option["crewai.state"] == "model"  # The flows' state is a Pydantic model, or a dict.
        self.persisted = bool(option["crewai.persist"])  # `@persist` saves the state after every method.
        self.threaded = option["crewai.methods"] == "sync"  # Methods are plain functions, run on worker threads.
        self.flows: list[str] = []  # The flow classes, nested ones first.
        self.methods: list[str] = []  # The methods of the flow being made.

    # --- Methods ------------------------------------------------------------------------------------------------------

    def held(self, key: str) -> str:
        """The expression of a key of the flow's state."""
        return f"self.state.{key}" if self.typed else f'self.state["{key}"]'

    def method(self, called: str, decorators: list[str], body: list[str]) -> str:
        """Add a method to the flow being made: a coroutine, by option run as a plain function on a worker thread,
        under `@persist` where each method has it. Returns its name, which triggers its listeners."""
        scoped = self.persisted and self.option["crewai.persist_scope"] == "methods"
        self.methods += [*(f"@{decorator}" for decorator in decorators), *(["@persist(persistence)"] if scoped else []),
                         *(["@blocking"] if self.threaded else []), f"async def {called}(self, received=None):",
                         *indent(body), ""]
        return f'"{called}"'

    def written(self, update: str) -> list[str]:
        """The statement that writes an update into the flow's state, if there is one."""
        return [f"update(self, {update})"] if update != "{}" else []

    def emit(self, node, trigger: str) -> str:
        """Add the methods that run `node` once `trigger` completes; returns the trigger of its completion."""
        if node.op == "request":
            return self.request(node, trigger)
        if node.children:
            return getattr(self, node.op)(node, trigger)
        statements, update = self.atom(node)
        return self.method(f"{name(node)}_run", [f"listen({trigger})"], [
            "state = fields(self)", *self.waiting(node), *statements, *self.written(update)])

    def request(self, node, trigger: str) -> str:
        """A method whose output is reviewed, and its listener, which writes the reply it receives: the reviewer's
        provider pauses the flow, or gives the reply while the flow waits. Or, by option, one method that asks the
        application's input provider."""
        uid, dst = node.uid, node.params["dst"]
        if self.feedback == "ask":
            return self.method(f"{name(node)}_run", [f"listen({trigger})"], [
                "state = fields(self)", f'answer = self.ask("{uid}")', *self.waiting(node),
                f'update(self, {{"{dst}": int(answer)}})'])
        provider = "Paused()" if self.feedback == "pause" else "Answering()"
        asked = self.method(f"{name(node)}_ask", [f"listen({trigger})",
                                                  f'human_feedback(message="{uid}", provider={provider})'],
                            ["await asyncio.sleep(0)"])
        return self.method(f"{name(node)}_run", [f"listen({asked})"], [
            "state = fields(self)", *self.waiting(node), f'update(self, {{"{dst}": int(received.feedback)}})'])

    # --- Composites ---------------------------------------------------------------------------------------------------

    def sequence(self, node, trigger):
        return self.emit(node.children[1], self.emit(node.children[0], trigger))

    def parallel(self, node, trigger):
        return f"and_({', '.join(self.emit(child, trigger) for child in node.children)})"

    def choice(self, node, trigger):
        labels = f'"{name(node)}_then"', f'"{name(node)}_else"'
        self.method(f"{name(node)}_route", [f"router({trigger})"], [
            f'return {labels[0]} if fields(self)["{node.params["predicate"]}"] else {labels[1]}'])
        return f"or_({', '.join(self.emit(child, label) for child, label in zip(node.children, labels))})"

    def repeat(self, node, trigger):
        return self.loop(node, trigger)

    def loop(self, node, trigger):
        """A loop of either kind: a method enters it, and a router after that method and after each iteration
        sends the body's label again or leaves. The flow's state counts the iterations."""
        count, body, done = self.held(counter(node)), f'"{name(node)}_body"', f'"{name(node)}_done"'
        entered = self.method(f"{name(node)}_enter", [f"listen({trigger})"], [f"{count} = 0"])
        holds = f' and fields(self)["{node.params["predicate"]}"]' if node.op == "loop" else ""
        after = self.emit(node.children[0], body)
        self.method(f"{name(node)}_test", [f"router(or_({entered}, {after}))"], [
            f"iterations = {count}", f"if iterations < {node.params['count']}{holds}:",
            f"    {count} = iterations + 1", f"    return {body}", f"return {done}"])
        return done

    def ran(self, flow: str, state: str) -> str:
        """The expression of a nested flow's final state from a state."""
        return f"await nested({flow}, {state}{', threaded=True' if self.threaded else ''})"

    def kept(self, node) -> str:
        """The update of a composite that ran its body as a nested flow: its output fields of the final state."""
        return f"{{key: value for key, value in final.items() if key in {tuple(self.contracts[node.uid].outputs)!r}}}"

    def map(self, node, trigger):
        """One method runs the instances as nested flows: side by side, or one after another in a plain method."""
        body = self.child(node.children[0])
        starts = (f'[{{**state, "{node.params["index"]}": index}} '
                  f'for index in range(max(0, min(state["{node.params["count"]}"], {MAP_LIMIT})))]')
        ran = (f"[{self.ran(body, 'item')} for item in starts]" if self.threaded else
               f"await asyncio.gather(*(nested({body}, item) for item in starts))")
        return self.method(f"{name(node)}_map", [f"listen({trigger})"], [
            "state = fields(self)", f"starts = {starts}", f"updates = {ran}",
            f"update(self, {{{', '.join(combined(self.contracts[node.children[0].uid].outputs))}}})"])

    def subgraph(self, node, trigger):
        """A nested workflow's methods in the flow around it, or, by option and if it cannot pause (a nested flow's
        pause is not its parent's), a Flow of its own."""
        if self.option["crewai.subgraph"] != "nested" or pauses(node):
            return self.emit(node.children[0], trigger)
        body = self.child(node.children[0])
        return self.method(f"{name(node)}_run", [f"listen({trigger})"], [
            f"final = {self.ran(body, 'fields(self)')}", f"update(self, {self.kept(node)})"])

    def retry(self, node, trigger):
        """Up to `attempts` runs of the body as a nested flow from the retry's own state, for failures by design."""
        body, attempts = self.child(node.children[0]), node.params["attempts"]
        return self.method(f"{name(node)}_attempt", [f"listen({trigger})"], [
            "state = fields(self)", f"for attempt in range({attempts}):", "    try:",
            f"        final = {self.ran(body, 'state')}", "        break", "    except Failure:",
            f"        if attempt == {attempts - 1}:", "            raise", f"update(self, {self.kept(node)})"])

    def recover(self, node, trigger):
        """A router runs the body as a nested flow: its label goes on after the recovery, or starts the handler on
        the state that the recovery began with."""
        body = self.child(node.children[0])
        ok, caught = f'"{name(node)}_ok"', f'"{name(node)}_caught"'
        self.method(f"{name(node)}_try", [f"router({trigger})"], [
            "try:", f"    final = {self.ran(body, 'fields(self)')}", "except Failure:", f"    return {caught}",
            f"update(self, {self.kept(node)})", f"return {ok}"])
        return f"or_({ok}, {self.emit(node.children[1], caught)})"

    # --- Flows --------------------------------------------------------------------------------------------------------

    def child(self, node) -> str:
        """Make the flow of a subtree, with methods of its own; returns the class's name."""
        outer, self.methods = self.methods, []
        made = self.compile(node, f"Flow_{name(node)}")
        self.methods = outer
        return made

    def compile(self, root, called: str) -> str:
        """Make a flow class; returns its name. A loop's router runs once more than its body, per run of every
        loop around it, which bounds how often any method runs, above CrewAI's default; the bound is the class's
        default, so that the flows that CrewAI restores keep it."""
        begun = self.method("r_begin", ["start()"], ["await asyncio.sleep(0)"])
        self.emit(root, begun)
        bound = max(100, prod(item.params["count"] + 1 for item in root.walk() if item.op in LOOPS))
        scoped = self.persisted and self.option["crewai.persist_scope"] == "class"
        self.flows += [*(["@persist(persistence)"] if scoped else []),
                       f"class {called}({'Flow[ProgramState]' if self.typed else 'Flow'}):",
                       *indent([f"max_method_calls: int = {bound}", "", *self.methods]), ""]
        return called

    def state(self) -> list[str]:
        """The flows' state as a model: every field that a state of the program may hold, and the loops' counts."""
        found = {field: dtype for schema in (self.analysis.final_schema, *(
            contract.inputs for contract in self.contracts.values())) for field, dtype in schema.items()}
        declared = [f"f_{field}: {dtype.value} | None = None" for field, dtype in found.items()] + [
            f"{counter(node)}: int | None = None" for node in self.case.program.root.walk() if node.op in LOOPS]
        return ["class ProgramState(FlowState):", *indent(declared), "", ""]

    def definitions(self) -> list[str]:
        """The tools, the state's model, and the flows."""
        self.root = self.compile(self.case.program.root, "ProgramFlow")
        return [*self.tools, *(self.state() if self.typed else []), *self.flows]
