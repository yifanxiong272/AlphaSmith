"""An application as Workflows of steps, as `lowering.py` lowers a workflow.

Every node becomes steps over event types of its own, so the workflow's event routing is the program's control flow:
a choice routes to one of two events, a loop sends its body's event back, a parallel or a map fans out to events that
one step joins, a recovery is a `catch_error` handler for its body's steps, and a retried atom has a retry policy.
An event carries the state and a stack of frames. A retried composite and, by option, a nested workflow or a
recovery's body that cannot pause run as Workflows of their own inside one step.
"""

from math import prod

from ....analysis import LOOPS, pauses
from ....export import combined, indent, merged
from ....specs.core import MAP_LIMIT
from ..lowering import ASKED, MEMORY, RECOVERED, inlined
from .actions import Atoms

# A retried step's wait before its next attempt: none, a negligible fixed delay, or a negligible jittered backoff.
WAITS = {"none": "wait_none()", "fixed": "wait_fixed(0.001)",
         "backoff": "wait_exponential_jitter(initial=0.001, exp_base=2, max=0.004, jitter=0.001)"}
POPPED = "outer, frame = ev.frames[:-1], ev.frames[-1]"  # A step that ends a frame takes it off the stack.


class Steps(Atoms):
    def __init__(self, case, analysis, option):
        super().__init__(case, analysis, option)
        self.join = option["llamaindex.join"] or "list"  # How fan-outs are joined.
        self.typed_events = option["llamaindex.events"] == "typed"  # Runs start and stop with `Begin` and `End`.
        self.events: list[str] = []  # The event types.
        self.workflows: list[str] = []  # The workflows with their steps, nested ones first.
        self.prefix = "r"  # The names of the workflow being made start with it.
        self.steps: list[str] = []  # Its steps.
        self.handlers: list[tuple] = []  # Its recoveries' handlers.
        self.catching: list[list[str]] = []  # The steps of each recovery whose body is being made, innermost last.

    # --- Steps and events ---------------------------------------------------------------------------------------------

    def name(self, node, role: str) -> str:
        return f"{self.prefix}__{node.uid.replace('.', '_')}__{role}"

    def event(self, called: str) -> str:
        """Declare an event type of the steps."""
        self.events.append(f"class E_{called}(State): ...")
        return f"E_{called}"

    def add(self, called: str, params: list[str], returns: str, body: list[str], retry: str | None = None) -> None:
        """Add a step to the workflow being made."""
        workers = self.option["llamaindex.workers"]
        settings = [f"workflow={self.prefix}_workflow", *([f"num_workers={workers}"] if workers not in (None,
                                                                                                        4) else []),
                    *([f"retry_policy={retry}"] if retry else [])]
        self.steps += [f"@step({', '.join(settings)})", f"async def {called}({', '.join(params)}) -> {returns}:",
                       *indent(body), "", ""]
        if self.catching:
            self.catching[-1].append(called)

    def heap(self) -> str:
        """The parameter by which a step receives the heap: an injected resource, or the run's context."""
        if self.resource:
            return "heap: Annotated[SimpleKVStore, Resource(opened)]"
        return f"ctx: Context[{self.typed.__name__}]" if self.typed else "ctx: Context"

    def collected(self, events: str, size: int) -> str:
        """A list-typed parameter that receives a fan-out of at most `size` events: whole, or as many as taken."""
        return f"Annotated[list[{events}], Collect(Take({size}))]" if self.join == "take" else f"list[{events}]"

    def instance(self, prefix: str) -> str:
        """The expression that makes a workflow, as it is made for each run of a nested one and after a restart."""
        option = self.option
        settings = [f"timeout={self.timeout!r}",
                    *(["disable_validation=True"] if option["llamaindex.validation"] is False else []),
                    *(["skip_graph_checks=set(get_args(WorkflowGraphCheck))"]
                      if option["llamaindex.validation"] == "graph" else []),
                    *(["serializer=PickleSerializer()"] if option["llamaindex.serializer"] == "pickle" else []),
                    *([f"num_concurrent_runs={option['llamaindex.runs']}"] if option["llamaindex.runs"] else [])]
        return f"{prefix}_workflow({', '.join(settings)})"

    # --- Atoms --------------------------------------------------------------------------------------------------------

    def emit(self, node, entry: str) -> str:
        """Add the steps that run `node` on `entry` events; returns the event type they end with."""
        if node.op == "request":
            return self.request(node, entry)
        if not node.children:
            return self.leaf(node, entry)
        return getattr(self, node.op)(node, entry)

    def leaf(self, node, entry: str, retry: str | None = None) -> str:
        """An atom's step. By option, it also writes the state it produced to the run's event stream."""
        done, progress = self.event(self.name(node, "done")), self.option["llamaindex.progress"]
        statements, update = self.atom(node)
        params = [f"ev: {entry}", *([self.heap()] if node.op in MEMORY else []),
                  *(["ctx: Context"] if progress and (node.op not in MEMORY or self.resource) else [])]
        body = ["state = ev.state", *self.waiting(node), *statements]
        if progress:
            body += [f"state = {merged(update)}", f'ctx.write_event_to_stream(Progress(uid="{node.uid}", state=state))',
                     f"return {done}(state=state, frames=ev.frames)"]
        else:
            body += [f"return {done}(state={merged(update)}, frames=ev.frames)"]
        self.add(self.name(node, "run"), params, done, body, retry)
        return done

    def request(self, node, entry: str, retry: str | None = None) -> str:
        """A pause for the node's reply: its step waits for the answer, or, by option, it returns the request after
        it saved its state in the run's store, and a step that takes every answer goes on from that state with the
        answer to its own request."""
        done, uid, dst = self.event(self.name(node, "done")), node.uid, node.params["dst"]
        if self.option["llamaindex.requests"] != "steps":  # What precedes the wait may run again, the rest runs once.
            self.add(self.name(node, "run"), ["ctx: Context", f"ev: {entry}"], done, [
                f'key = waiter("{uid}", ev.frames)',
                f'answer = await ctx.wait_for_event(Answer, waiter_event=Ask(uid="{uid}", waiter=key), waiter_id=key,',
                f'                                  requirements={{"waiter": key}}, timeout={self.timeout!r})',
                "state = ev.state", *self.waiting(node),
                f'return {done}(state={{**state, "{dst}": answer.value}}, frames=ev.frames)'], retry)
            return done
        self.add(self.name(node, "ask"), ["ctx: Context", f"ev: {entry}"], "Ask", [
            f'key = waiter("{uid}", ev.frames)',
            f'await ctx.store.set("{ASKED}" + key.replace(".", ":"), '
            f'{{"uid": "{uid}", "state": ev.state, "frames": ev.frames}})',
            f'return Ask(uid="{uid}", waiter=key)'], retry)
        self.add(self.name(node, "answer"), ["ctx: Context", "ev: Answer"], f"{done} | None", [
            f'asked = await ctx.store.get("{ASKED}" + ev.waiter.replace(".", ":"), default=None)',
            f'if asked is None or asked["uid"] != "{uid}":  # The answer to another request.', "    return None",
            'state = asked["state"]', *self.waiting(node),
            f'return {done}(state={{**state, "{dst}": ev.value}}, frames=asked["frames"])'])
        return done

    # --- Composites ---------------------------------------------------------------------------------------------------

    def sequence(self, node, entry):
        return self.emit(node.children[1], self.emit(node.children[0], entry))

    def choice(self, node, entry):
        left, right, done = (self.event(self.name(node, role)) for role in ("left", "right", "done"))
        self.add(self.name(node, "route"), [f"ev: {entry}"], f"{left} | {right}", [
            f'return ({left} if ev.state["{node.params["predicate"]}"] else {right})'
            "(state=ev.state, frames=ev.frames)"])
        ends = self.emit(node.children[0], left), self.emit(node.children[1], right)
        self.add(self.name(node, "join"), [f"ev: {ends[0]} | {ends[1]}"], done,
                 [f"return {done}(state=ev.state, frames=ev.frames)"])
        return done

    def repeat(self, node, entry):
        return self.loop(node, entry)

    def loop(self, node, entry):
        """A loop of either kind: a step enters it with a frame that counts its iterations, and a step after each
        iteration sends the body's event back or leaves."""
        body, done = self.event(self.name(node, "body")), self.event(self.name(node, "done"))
        count = node.params["count"]
        holds = f' and ev.state["{node.params["predicate"]}"]' if node.op == "loop" else ""
        skipped = ([f"if not ({count} > 0{holds}):", f"    return {done}(state=ev.state, frames=ev.frames)"]
                   if node.op == "loop" else [])
        self.add(self.name(node, "start"), [f"ev: {entry}"], f"{body} | {done}", [
            *skipped, f'return {body}(state=ev.state, frames=[*ev.frames, {{"uid": "{node.uid}", "count": 0}}])'])
        end = self.emit(node.children[0], body)
        self.add(self.name(node, "tick"), [f"ev: {end}"], f"{body} | {done}", [
            POPPED, 'count = frame["count"] + 1', f"if count < {count}{holds}:",
            f'    return {body}(state=ev.state, frames=[*outer, {{**frame, "count": count}}])',
            f"return {done}(state=ev.state, frames=outer)"])
        return done

    def parallel(self, node, entry):
        """Both branches start from one step and one step joins them: the fan-out returns a list of events that a
        list-typed step receives; or it sends them, and a step gathers them in a buffer of this activation of the
        parallel or takes each branch's last event as a parameter of its own."""
        left, right, done = (self.event(self.name(node, role)) for role in ("left", "right", "done"))
        fork, join = self.name(node, "fork"), self.name(node, "join")
        if self.join in ("collect", "slots"):
            frames = (["frames = ev.frames"] if self.join == "slots" else
                      [f'frames = [*ev.frames, {{"uid": "{node.uid}", "fork": uuid4().hex}}]'])
            self.add(fork, ["ctx: Context", f"ev: {entry}"], f"{left} | {right} | None", [
                *frames, f"for branch in ({left}, {right}):",
                "    ctx.send_event(branch(state=ev.state, frames=frames))"])
        else:
            self.add(fork, [f"ev: {entry}"], f"list[{left} | {right}]", [
                f"return [{left}(state=ev.state, frames=ev.frames), {right}(state=ev.state, frames=ev.frames)]"])
        ends = self.emit(node.children[0], left), self.emit(node.children[1], right)
        written = [tuple(self.contracts[child.uid].outputs) for child in node.children]
        if self.join == "collect":
            self.add(join, ["ctx: Context", f"ev: {ends[0]} | {ends[1]}"], f"{done} | None", [
                POPPED, f"events = ctx.collect_events(ev, [{ends[0]}, {ends[1]}], "
                        f"buffer_id=f\"{node.uid}:{{frame['fork']}}\")",
                "if events is None:  # The other branch has not arrived.", "    return None",
                f"return {done}(state=joined([item.state for item in events], {written!r}), frames=outer)"])
        elif self.join == "slots":
            self.add(join, [f"first: {ends[0]}", f"second: {ends[1]}"], done, [
                f"return {done}(state=joined([first.state, second.state], {written!r}), frames=first.frames)"])
        else:
            self.add(join, [f"events: {self.collected(f'{ends[0]} | {ends[1]}', 2)}"], done, [
                "branches = {type(item): item for item in events}",
                f"state = joined([branches[{ends[0]}].state, branches[{ends[1]}].state], {written!r})",
                f"return {done}(state=state, frames=branches[{ends[0]}].frames)"])
        return done

    def map(self, node, entry):
        """The instances fan out with the state before the map beside them, and one step folds their states in the
        order of their positions, which each instance carries in a frame."""
        instance, before, done = (self.event(self.name(node, role)) for role in ("instance", "before", "done"))
        fan, fold, uid, index = self.name(node, "fan"), self.name(node, "fold"), node.uid, node.params["index"]
        count = f'count = max(0, min(ev.state["{node.params["count"]}"], {MAP_LIMIT}))'
        update = ", ".join(combined(self.contracts[node.children[0].uid].outputs))
        ordered = 'key=lambda item: item.frames[-1]["index"])'
        if self.join == "collect":
            self.add(fan, ["ctx: Context", f"ev: {entry}"], f"{instance} | {before} | None", [
                count, f'activation = {{"uid": "{uid}", "fan": uuid4().hex, "of": count}}',
                f"ctx.send_event({before}(state=ev.state, frames=[*ev.frames, activation]))",
                "for index in range(count):",
                f'    ctx.send_event({instance}(state={{**ev.state, "{index}": index}}, '
                'frames=[*ev.frames, {**activation, "index": index}]))'])
            end = self.emit(node.children[0], instance)
            self.add(fold, ["ctx: Context", f"ev: {end} | {before}"], f"{done} | None", [
                POPPED, f'events = ctx.collect_events(ev, [{before}, *[{end}] * frame["of"]], '
                        f"buffer_id=f\"{uid}:{{frame['fan']}}\")",
                "if events is None:  # Instances are missing.", "    return None",
                f"updates = [item.state for item in sorted(events[1:], {ordered}]",
                f"return {done}(state={{**events[0].state, {update}}}, frames=outer)"])
            return done
        self.add(fan, [f"ev: {entry}"], f"list[{instance} | {before}]", [
            count, f"return [{before}(state=ev.state, frames=ev.frames),",
            f'        *({instance}(state={{**ev.state, "{index}": index}}, '
            f'frames=[*ev.frames, {{"uid": "{uid}", "index": index}}])', "          for index in range(count))]"])
        end = self.emit(node.children[0], instance)
        self.add(fold, [f"events: {self.collected(f'{end} | {before}', 1 + MAP_LIMIT)}"], done, [
            f"first = next(item for item in events if isinstance(item, {before}))",
            f"results = sorted((item for item in events if isinstance(item, {end})), {ordered}",
            "updates = [item.state for item in results]",
            f"return {done}(state={{**first.state, {update}}}, frames=first.frames)"])
        return done

    def nested(self, node, entry: str, workflow: str, role: str, retry: str | None = None) -> str:
        """A step that runs a workflow of its own on the state."""
        done = self.event(self.name(node, "done"))
        ran = (f"(await {workflow}.run(start_event=Begin(state=dict(ev.state)))).state" if self.typed_events else
               f"await {workflow}.run(state=dict(ev.state))")
        self.add(self.name(node, role), [f"ev: {entry}"], done, [f"return {done}(state={ran}, frames=ev.frames)"],
                 retry)
        return done

    def subgraph(self, node, entry):
        """A nested workflow's steps in the workflow around it, or, by option and if it cannot pause (a pause would
        replay it), a Workflow of its own."""
        if self.option["llamaindex.subgraph"] != "nested" or pauses(node):
            return self.emit(node.children[0], entry)
        return self.nested(node, entry, self.child(node.children[0], self.name(node, "workflow")), "run")

    def retry(self, node, entry):
        """Up to `attempts` runs of the body from the retry's own state, for failures by design only: an atom's own
        step retries, and a composite runs as a Workflow of its own inside a step that retries."""
        body, attempts = node.children[0], node.params["attempts"]
        policy = (f"retry_policy(retry=retry_if_exception(lambda exc: isinstance(exc, Failure)), "
                  f"stop=stop_after_attempt({attempts}), wait={WAITS[self.option['llamaindex.retry'] or 'none']})")
        if body.op == "request":  # A request never fails.
            return self.request(body, entry, policy)
        if not body.children:
            return self.leaf(body, entry, policy)
        if pauses(body) and not (self.contracts[body.uid].raises and attempts > 1):
            return self.emit(body, entry)  # A retry that cannot take effect runs its body once, where it can wait.
        return self.nested(node, entry, self.child(body, self.name(node, "workflow")), "attempt", policy)

    def recover(self, node, entry):
        """A `catch_error` handler covers the body's steps and goes on with the handler subtree from the state that
        the recovery began with, which a frame keeps. A body that cannot pause runs, by option, as one Workflow of
        its own, which fails once whatever fails inside it."""
        body, handler = node.children
        start, rescue, done = (self.event(self.name(node, role)) for role in ("body", "handler", "done"))
        self.add(self.name(node, "enter"), [f"ev: {entry}"], start, [
            f'return {start}(state=ev.state, frames=[*ev.frames, {{"uid": "{node.uid}", "state": ev.state, '
            '"activation": uuid4().hex}])'])
        covered: list[str] = []
        self.catching.append(covered)
        if inlined(body, self.option["llamaindex.recovery"] or "nested"):
            body_end = self.emit(body, start)
        else:
            body_end = self.nested(body, start, self.child(body, self.name(body, "workflow")), "run")
        self.catching.pop()
        self.handlers.append((self.name(node, "caught"), covered, rescue, node.uid))
        handler_end = self.emit(handler, rescue)
        self.add(self.name(node, "leave"), [f"ev: {body_end} | {handler_end}"], done, [
            f"frames = ev.frames[:-1] if isinstance(ev, {body_end}) else ev.frames",
            f"return {done}(state=ev.state, frames=frames)"])
        return done

    def caught(self, called: str, covered: list[str], rescue: str, uid: str, bound: int) -> list[str]:
        """A recovery's handler: it runs once per activation of the recovery, whose frame it finds in the frames of
        the failed step's event."""
        return [f"@catch_error(for_steps={covered!r}, max_recoveries={bound})",
                f"async def {called}(ctx: Context, ev: StepFailedEvent) -> {rescue}:",
                *indent(["if not isinstance(ev.exception, Failure):", "    raise ev.exception",
                         "frames = ev.input_event.frames",
                         f'position = max(index for index, frame in enumerate(frames) if frame.get("uid") == "{uid}")',
                         f'handled = await ctx.store.get("{RECOVERED}", default=[])',
                         'if frames[position]["activation"] in handled:  # A sibling failed in the same activation.',
                         "    return None",
                         f'await ctx.store.set("{RECOVERED}", [*handled, frames[position]["activation"]])',
                         f'return {rescue}(state=frames[position]["state"], frames=frames[:position])']),
                "", "", f"{self.prefix}_workflow.add_step({called})", "", ""]

    # --- Workflows ----------------------------------------------------------------------------------------------------

    def child(self, node, prefix: str) -> str:
        """Make the workflow of a subtree, with steps of its own; returns the expression that makes one."""
        outer = self.prefix, self.steps, self.handlers, self.catching
        self.prefix, self.steps, self.handlers, self.catching = prefix, [], [], []
        made = self.compile(node)
        self.prefix, self.steps, self.handlers, self.catching = outer
        return made

    def compile(self, root) -> str:
        """Make a workflow: a class, the steps from its start event to its stop event, and its recoveries'
        handlers, each of which may run once per iteration of every loop, retry and map around it."""
        prefix = self.prefix
        entry = self.event(f"{prefix}__entry")
        begin, end = ("Begin", "End") if self.typed_events else ("StartEvent", "StopEvent")
        self.add(f"{prefix}__start", [f"ev: {begin}"], entry, [f"return {entry}(state=dict(ev.state), frames=[])"])
        last = self.emit(root, entry)
        stopped = "End(state=ev.state)" if self.typed_events else "StopEvent(result=ev.state)"
        self.add(f"{prefix}__stop", [f"ev: {last}"], end, [f"return {stopped}"])
        bound = prod(item.params["count"] if item.op in LOOPS else item.params["attempts"] if item.op == "retry"
                     else MAP_LIMIT for item in root.walk() if item.op in {*LOOPS, "retry", "map"})
        handlers = [line for handler in self.handlers for line in self.caught(*handler, bound)]
        self.workflows += [f"class {prefix}_workflow(Workflow):", "    pass", "", "", *self.steps, *handlers]
        return self.instance(prefix)

    def definitions(self) -> list[str]:
        """The tools, the event types, and the workflows with their steps."""
        self.root = self.compile(self.case.program.root)
        return [*self.tools, *self.events, "", "", *self.workflows]
