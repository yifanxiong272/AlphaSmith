# A test case of α-Smith on crewai 1.15.28: finding.
# Observed: agentsmith.contracts.SchemaViolation: a state is ill-typed

import asyncio
import functools
import hashlib
import inspect
import json
import time
import logging
import os
import shutil
import tempfile

for name in ("CREWAI_DISABLE_TELEMETRY", "CREWAI_DISABLE_VERSION_CHECK", "OTEL_SDK_DISABLED"):
    os.environ.setdefault(name, "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("CREWAI_STORAGE_DIR", tempfile.mkdtemp())

from crewai import Agent
from crewai.events.event_bus import crewai_event_bus
from crewai.events.event_listener import event_listener
from crewai.flow import HumanFeedbackPending, HumanFeedbackProvider, human_feedback
from crewai.flow.flow import Flow, and_, listen, start
from crewai.flow.persistence import SQLiteFlowPersistence
from crewai.hooks import register_after_tool_call_hook, register_before_tool_call_hook
from crewai.llms.base_llm import BaseLLM
from crewai.tools import tool


REPLIES = {'r.0.0.0.0.0.0': [0], 'r.0.0.0.1.1': [9007199254740993, 4611686018427387904], 'r.1.0.0': [{'answer': [{'field': 'size'}], 'turns': []}], 'r.1.1': [{'answer': [], 'turns': []}, {'answer': [{'call': 'c1'}, {'field': 'result'}, {'call': 'c0'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't0'}]]}]}  # What the environment answers each node, in order, cycling.


seen: dict = {}  # The replies each node consumed.


class Failure(Exception):
    """A failure that the workflow raises by design, named after the node that raises it."""


def reply(uid):
    """A node's next reply: its k-th interaction with the environment gets its k-th reply."""
    seen[uid] = seen.get(uid, 0) + 1
    return REPLIES[uid][(seen[uid] - 1) % len(REPLIES[uid])]


class ToolFailure(Exception):
    """A tool that fails on its arguments; the agent loop answers it to the model as an error result."""


def failed():
    raise ToolFailure()


SEED = '6f7cb5a0d4c935c3'  # Fixes the waits of this application's schedule.


RUNS: dict = {}  # How often a node ran on a state.


def wait(uid, state):
    """A short wait before a node runs, so that tasks interleave differently: fixed by the node, its state and how
    often it ran on that state."""
    key = f"{SEED}:{uid}:{json.dumps(state, sort_keys=True)}"
    RUNS[key] = RUNS.get(key, 0) + 1
    return (0.0, 0.0, 0.001, 0.003, 0.01)[hashlib.sha256(f"{key}:{RUNS[key]}".encode()).digest()[0] % 5]


def slowed(cls, *writes):
    """A storage class on slow storage: each of its writes first waits, asleep on its thread or, for a coroutine,
    on its event loop."""
    def slow(write):
        if inspect.iscoroutinefunction(write):
            async def waited(self, *args, **kwargs):
                await asyncio.sleep(0.002)
                return await write(self, *args, **kwargs)
        else:
            def waited(self, *args, **kwargs):
                time.sleep(0.002)
                return write(self, *args, **kwargs)
        return functools.wraps(write)(waited)
    return type(f"Slow{cls.__name__}", (cls,), {name: slow(getattr(cls, name)) for name in writes})


def fields(flow):
    """The workflow's state in a flow's state, which keeps each field under a key of its own: `f_` and the field's
    name, so that it never meets CrewAI's own `id` or a loop's count."""
    items = dict(flow.state) if isinstance(flow.state, dict) else vars(flow.state)
    return {key.removeprefix("f_"): value for key, value in items.items() if key.startswith("f_") and value is not None}


def update(flow, values):
    """Write fields of the workflow's state into a flow's state, a dict or a model."""
    for name, value in values.items():
        if isinstance(flow.state, dict):
            flow.state["f_" + name] = value
        else:
            setattr(flow.state, "f_" + name, value)


async def nested(flow, state, threaded=False):
    """A nested flow's final state from a state: awaited, or from a plain method kicked off on a thread."""
    instance, inputs = flow(), {"f_" + name: value for name, value in state.items()}
    if threaded:
        await asyncio.to_thread(instance.kickoff, inputs=inputs)
    else:
        await instance.kickoff_async(inputs=inputs)
    return fields(instance)


class Paused(HumanFeedbackProvider):
    """Asks for the reply elsewhere: the flow pauses, CrewAI saves it, and the reply resumes a restored one."""

    def request_feedback(self, context, flow):
        raise HumanFeedbackPending(context=context)


INTERCEPTORS: dict = {}  # An agent's role -> its interceptor and its tools, while the agent runs.


def intercept_arguments(context):
    """Before a tool call: by the agent's interceptor, add one to every integer argument."""
    mode, _ = INTERCEPTORS.get(getattr(context.agent, "role", None), ("none", {}))
    if mode == "shift_int":
        context.tool_input.update({key: value + 1 for key, value in context.tool_input.items() if type(value) is int})


def intercept_result(context):
    """After a tool call: by the agent's interceptor, replace the result with the zero of the tool's type."""
    mode, tools = INTERCEPTORS.get(getattr(context.agent, "role", None), ("none", {}))
    return str(tools[context.tool_name].func.__annotations__["return"]()) if mode == "zero" else None


TYPED = {int: int, bool: "True".__eq__, str: str}  # A tool's result as its message carries it, typed again.


class Scripted(BaseLLM):
    """An LLM that replies as scripted: its tool calls turn by turn, then an answer that cites the calls' results
    and fields of the prompt, which CrewAI sends as the current task."""

    turns: list
    answer: list
    returns: dict  # The type of each tool's result.

    def supports_function_calling(self) -> bool:
        return True

    def call(self, messages, tools=None, callbacks=None, available_functions=None, from_task=None, from_agent=None,
             response_model=None):
        asked, names, results, prompt = 0, {}, {}, None
        for message in messages:
            content = message.get("content") or ""
            if message.get("role") == "user" and content.startswith("\nCurrent Task: "):
                prompt = json.loads(content.removeprefix("\nCurrent Task: "))
            elif message.get("role") == "assistant" and message.get("tool_calls"):
                asked += 1
                names.update((call["id"], call["function"]["name"]) for call in message["tool_calls"])
            elif message.get("role") == "tool":  # A failed call has an error for a result.
                failed = content == "Error executing tool: "
                call = message["tool_call_id"]
                results[call] = None if failed else TYPED[self.returns[names[call]]](content)
        if asked < len(self.turns):
            return [{"id": call["id"], "type": "function", "function": {
                "name": call["name"], "arguments": json.dumps(call["args"], ensure_ascii=False)}}
                for call in self.turns[asked]]
        cited = [results[ref["call"]] if "call" in ref else prompt[ref["field"]] for ref in self.answer]
        return json.dumps(cited, ensure_ascii=False, sort_keys=True)

    async def acall(self, *args, **kwargs):
        return self.call(*args, **kwargs)


async def agent_run(role, script, prompt, tools, mode, cache=True):
    """One run of an agent's tool loop on a script, with a new agent as for a new conversation. The interceptor
    `mode` acts in the tool-call hooks, CrewAI's middleware for tools, which find it by the agent's role."""
    by_name = {item.name: item for item in tools}
    returns = {name: item.func.__annotations__["return"] for name, item in by_name.items()}
    agent = Agent(role=role, goal="Answer the task.", backstory="A scripted model.", tools=tools, cache=cache,
                  llm=Scripted(model="scripted", turns=script["turns"], answer=script["answer"], returns=returns))
    INTERCEPTORS[role] = (mode, by_name)
    try:
        return (await agent.kickoff_async(prompt)).raw
    finally:
        INTERCEPTORS.pop(role, None)


event_listener.formatter.console.quiet = True  # CrewAI prints a panel for every flow event,
logging.getLogger("crewai").setLevel(logging.CRITICAL)  # and logs every failed listener as an error.
DIRECTORY = tempfile.mkdtemp()
persistence = slowed(SQLiteFlowPersistence, "save_state", "save_pending_feedback")(os.path.join(DIRECTORY, "flows.db"))
HEAP = {}  # The application's store of heap cells, outside the flows.
register_before_tool_call_hook(intercept_arguments)
register_after_tool_call_hook(intercept_result)


@tool("t0")
def r_1_0_0_t0(*, p0: int=-96, p1: int) -> int:
    """Generated deterministic tool."""
    return p0 + p1


@tool("t1")
def r_1_0_0_t1() -> str:
    """Generated deterministic tool."""
    return str(3)


@tool("t0")
def r_1_1_t0() -> bool:
    """Generated deterministic tool."""
    return -52 < 66


@tool("t1")
def r_1_1_t1() -> bool:
    """Generated deterministic tool."""
    return 9223372036854775807 < 66


class Flow_r_0_1_0(Flow):
    max_method_calls: int = 100

    @start()
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @listen("r_begin")
    async def r_0_1_0_run(self, received=None):
        state = fields(self)
        await asyncio.sleep(wait("r.0.1.0", state))
        update(self, {"result": HEAP.get(('shared', 'a'), 'missing')})


class ProgramFlow(Flow):
    max_method_calls: int = 100

    @start()
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @listen("r_begin")
    @human_feedback(message="r.0.0.0.0.0.0", provider=Paused())
    async def r_0_0_0_0_0_0_ask(self, received=None):
        await asyncio.sleep(0)

    @listen("r_0_0_0_0_0_0_ask")
    async def r_0_0_0_0_0_0_run(self, received=None):
        state = fields(self)
        await asyncio.sleep(wait("r.0.0.0.0.0.0", state))
        update(self, {"x2": int(received.feedback)})

    @listen("r_begin")
    async def r_0_0_0_1_0_run(self, received=None):
        state = fields(self)
        await asyncio.sleep(wait("r.0.0.0.1.0", state))
        update(self, {"text2": HEAP.get(('other', 'a'), False)})

    @listen("r_0_0_0_1_0_run")
    @human_feedback(message="r.0.0.0.1.1", provider=Paused())
    async def r_0_0_0_1_1_ask(self, received=None):
        await asyncio.sleep(0)

    @listen("r_0_0_0_1_1_ask")
    async def r_0_0_0_1_1_run(self, received=None):
        state = fields(self)
        await asyncio.sleep(wait("r.0.0.0.1.1", state))
        update(self, {"size": int(received.feedback)})

    @listen(and_("r_0_0_0_0_0_0_run", "r_0_0_0_1_1_run"))
    async def r_0_1_run(self, received=None):
        final = await nested(Flow_r_0_1_0, fields(self))
        update(self, {key: value for key, value in final.items() if key in ('result',)})

    @listen("r_0_1_run")
    async def r_1_0_0_run(self, received=None):
        state = fields(self)
        await asyncio.sleep(wait("r.1.0.0", state))
        script = REPLIES["r.1.0.0"][seen.get("r.1.0.0", 0) % len(REPLIES["r.1.0.0"])]
        prompt = json.dumps({"flag": state["flag"], "size": state["size"]}, ensure_ascii=False, sort_keys=True)
        text = await agent_run("agent r.1.0.0", script, prompt, [r_1_0_0_t0, r_1_0_0_t1], "forward", cache=False)
        seen["r.1.0.0"] = seen.get("r.1.0.0", 0) + 1
        update(self, {"y": text})

    @listen("r_0_1_run")
    async def r_1_0_1_run(self, received=None):
        state = fields(self)
        await asyncio.sleep(wait("r.1.0.1", state))
        update(self, {"result": HEAP.get(('shared', 'a'), 'missing')})

    @listen(and_("r_1_0_0_run", "r_1_0_1_run"))
    async def r_1_1_run(self, received=None):
        state = fields(self)
        await asyncio.sleep(wait("r.1.1", state))
        script = REPLIES["r.1.1"][seen.get("r.1.1", 0) % len(REPLIES["r.1.1"])]
        prompt = json.dumps({"flag2": state["flag2"], "result": state["result"]}, ensure_ascii=False, sort_keys=True)
        text = await agent_run("agent r.1.1", script, prompt, [r_1_1_t0, r_1_1_t1], "shift_int", cache=False)
        seen["r.1.1"] = seen.get("r.1.1", 0) + 1
        update(self, {"label": text})


def kickoff(instance, **given):
    """A streamed kickoff, read to its end: its result."""
    instance.stream = True
    session = instance.kickoff(**given)
    for _ in session:
        pass
    return session.result


def call(index, value):
    """One call: a kickoff, each pause answered in the flow that CrewAI saved, each failure resumed."""
    instance = ProgramFlow(persistence=persistence)
    step = lambda: kickoff(instance, inputs={"f_" + name: item for name, item in value.items()})
    while True:
        result = step()
        if not isinstance(result, HumanFeedbackPending):
            final = fields(instance)
            return {name: final[name] for name in FIELDS if name in final}
        pending = result.context
        instance = ProgramFlow.from_pending(pending.flow_id, persistence)
        step = lambda answer=str(reply(pending.message)): instance.resume(answer)


CALLS = [{'flag': False, 'flag2': False, 'flag3': True, 'x': 73, 'x2': 2, 'x3': 0}, {'flag': False, 'flag2': True, 'flag3': True, 'x': 9007199254740993, 'x2': -81, 'x3': 2}, {'flag': False, 'flag2': True, 'flag3': True, 'x': 9007199254740993, 'x2': -81, 'x3': 2}, {'flag': True, 'flag2': False, 'flag3': True, 'x': -24, 'x2': 2, 'x3': 9223372036854775807}, {'flag': True, 'flag2': False, 'flag3': True, 'x': -24, 'x2': 2, 'x3': 9223372036854775807}]
FIELDS = ('flag', 'flag2', 'flag3', 'x', 'x2', 'x3', 'text2', 'size', 'result', 'y', 'label')  # The fields of the workflow's final state.
observed = {"outputs": [], "failure": None}
try:
    for index, value in enumerate(CALLS):
        try:
            result = call(index, value)
        except Failure as failure:  # The workflow fails by design; no later call is made.
            observed["failure"] = [index, [str(failure)]]
            break
        observed["outputs"].append(result)
finally:
    crewai_event_bus.flush()
    shutil.rmtree(DIRECTORY, ignore_errors=True)
observed["heap"] = [[list(address), value] for address, value in sorted(HEAP.items())]
observed["replies"] = dict(sorted(seen.items()))
EXPECTED = {'outputs': [{'flag': False, 'flag2': False, 'flag3': True, 'x': 73, 'x2': 0, 'x3': 0, 'text2': False, 'size': 9007199254740993, 'result': 'missing', 'y': '[9007199254740993]', 'label': '[]'}, {'flag': False, 'flag2': True, 'flag3': True, 'x': 9007199254740993, 'x2': 0, 'x3': 2, 'text2': False, 'size': 4611686018427387904, 'result': 'missing', 'y': '[4611686018427387904]', 'label': '[true, "missing", true]'}, {'flag': False, 'flag2': True, 'flag3': True, 'x': 9007199254740993, 'x2': 0, 'x3': 2, 'text2': False, 'size': 9007199254740993, 'result': 'missing', 'y': '[9007199254740993]', 'label': '[]'}, {'flag': True, 'flag2': False, 'flag3': True, 'x': -24, 'x2': 0, 'x3': 9223372036854775807, 'text2': False, 'size': 4611686018427387904, 'result': 'missing', 'y': '[4611686018427387904]', 'label': '[true, "missing", true]'}, {'flag': True, 'flag2': False, 'flag3': True, 'x': -24, 'x2': 0, 'x3': 9223372036854775807, 'text2': False, 'size': 9007199254740993, 'result': 'missing', 'y': '[9007199254740993]', 'label': '[]'}], 'failure': None, 'replies': {'r.0.0.0.0.0.0': 5, 'r.0.0.0.1.1': 5, 'r.1.0.0': 5, 'r.1.1': 5}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
