# A test case of α-Smith on crewai 1.15.28: finding.
# Observed: the run ends as ok, and differs from the expected one below.

import asyncio
import functools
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
from crewai.flow.flow import Flow, listen, or_, router, start
from crewai.flow.persistence import SQLiteFlowPersistence, persist
from crewai.flow.runtime import FlowState
from crewai.hooks import register_after_tool_call_hook, register_before_tool_call_hook
from crewai.llms.base_llm import BaseLLM
from crewai.tools import tool


REPLIES = {'r.0.0.0.0': [{'answer': [{'call': 'c0'}, {'field': 'flag'}, {'call': 'c1'}, {'call': 'c2'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}], [{'args': {'p0': -9223372036854775808}, 'id': 'c1', 'name': 't1'}, {'args': {'p0': -2}, 'id': 'c2', 'name': 't1'}]]}], 'r.1.0': [-9223372036854775808]}  # What the environment answers each node, in order, cycling.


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
def r_0_0_0_0_t0(*, p0: int=-2) -> int:
    """Generated deterministic tool."""
    return 0 - p0


@tool("t1")
def r_0_0_0_0_t1(*, p0: int) -> int:
    """Generated deterministic tool."""
    return 8 - p0


class ProgramState(FlowState):
    f_flag: bool | None = None
    f_flag2: bool | None = None
    f_flag3: bool | None = None
    f_text: str | None = None
    f_x: int | None = None
    f_x2: int | None = None
    f_result: int | None = None
    r_0_1_count: int | None = None


@persist(persistence)
class Flow_r_0_0_0(Flow[ProgramState]):
    max_method_calls: int = 100

    @start()
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @router("r_begin")
    async def r_0_0_0_route(self, received=None):
        return "r_0_0_0_then" if fields(self)["flag"] else "r_0_0_0_else"

    @listen("r_0_0_0_then")
    async def r_0_0_0_0_run(self, received=None):
        state = fields(self)
        script = REPLIES["r.0.0.0.0"][seen.get("r.0.0.0.0", 0) % len(REPLIES["r.0.0.0.0"])]
        prompt = json.dumps({"flag": state["flag"], "flag2": state["flag2"]}, ensure_ascii=False, sort_keys=True)
        text = await agent_run("agent r.0.0.0.0", script, prompt, [r_0_0_0_0_t0, r_0_0_0_0_t1], "zero")
        seen["r.0.0.0.0"] = seen.get("r.0.0.0.0", 0) + 1
        update(self, {"text": text})

    @listen("r_0_0_0_else")
    async def r_0_0_0_1_run(self, received=None):
        state = fields(self)
        HEAP[('r', '0', '0', '0', '1', 'value')] = state["x2"]
        update(self, {"x": HEAP[('r', '0', '0', '0', '1', 'value')]})


@persist(persistence)
class Flow_r_0_1_0_0_0(Flow[ProgramState]):
    max_method_calls: int = 100

    @start()
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @listen("r_begin")
    async def r_0_1_0_0_0_run(self, received=None):
        state = fields(self)
        HEAP[('r', '0', '1', '0', '0', '0', 'value')] = state["x2"]
        update(self, {"x2": HEAP[('r', '0', '1', '0', '0', '0', 'value')]})


@persist(persistence)
class Flow_r_0_1_0_0(Flow[ProgramState]):
    max_method_calls: int = 100

    @start()
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @listen("r_begin")
    async def r_0_1_0_0_run(self, received=None):
        final = await nested(Flow_r_0_1_0_0_0, fields(self))
        update(self, {key: value for key, value in final.items() if key in ('x2',)})


@persist(persistence)
class ProgramFlow(Flow[ProgramState]):
    max_method_calls: int = 100

    @start()
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @router("r_begin")
    async def r_0_route(self, received=None):
        return "r_0_then" if fields(self)["flag2"] else "r_0_else"

    @listen("r_0_then")
    async def r_0_0_run(self, received=None):
        final = await nested(Flow_r_0_0_0, fields(self))
        update(self, {key: value for key, value in final.items() if key in ('text', 'x')})

    @listen("r_0_else")
    async def r_0_1_enter(self, received=None):
        self.state.r_0_1_count = 0

    @listen("r_0_1_body")
    async def r_0_1_0_run(self, received=None):
        final = await nested(Flow_r_0_1_0_0, fields(self))
        update(self, {key: value for key, value in final.items() if key in ('x2',)})

    @router(or_("r_0_1_enter", "r_0_1_0_run"))
    async def r_0_1_test(self, received=None):
        iterations = self.state.r_0_1_count
        if iterations < 1 and fields(self)["flag"]:
            self.state.r_0_1_count = iterations + 1
            return "r_0_1_body"
        return "r_0_1_done"

    @listen("r_begin")
    @human_feedback(message="r.1.0", provider=Paused())
    async def r_1_0_ask(self, received=None):
        await asyncio.sleep(0)

    @listen("r_1_0_ask")
    async def r_1_0_run(self, received=None):
        state = fields(self)
        update(self, {"result": int(received.feedback)})


async def call(index, value):
    """One call: a kickoff, each pause answered in the flow that CrewAI saved, each failure resumed."""
    instance = ProgramFlow(persistence=persistence)
    step = lambda: instance.kickoff_async(inputs={"f_" + name: item for name, item in value.items()})
    while True:
        result = await step()
        if not isinstance(result, HumanFeedbackPending):
            final = fields(instance)
            return {name: final[name] for name in FIELDS if name in final}
        pending = result.context
        instance = ProgramFlow.from_pending(pending.flow_id, persistence)
        step = lambda answer=str(reply(pending.message)): instance.resume_async(answer)


CALLS = [{'flag': False, 'flag2': True, 'flag3': False, 'text': ' ', 'x': 3, 'x2': 9007199254740993}]
FIELDS = ('flag', 'flag2', 'flag3', 'text', 'x', 'x2', 'result')  # The fields of the workflow's final state.
observed = {"outputs": [], "failure": None}


async def main():
    """The calls in order."""
    for index, value in enumerate(CALLS):
        try:
            result = await call(index, value)
        except Failure as failure:  # The workflow fails by design; no later call is made.
            observed["failure"] = [index, [str(failure)]]
            break
        observed["outputs"].append(result)


try:
    asyncio.run(main())
finally:
    crewai_event_bus.flush()
    shutil.rmtree(DIRECTORY, ignore_errors=True)
observed["heap"] = [[list(address), value] for address, value in sorted(HEAP.items())]
observed["replies"] = dict(sorted(seen.items()))
EXPECTED = {'outputs': [{'flag': False, 'flag2': True, 'flag3': False, 'text': ' ', 'x': 9007199254740993, 'x2': 9007199254740993, 'result': -9223372036854775808}], 'failure': None, 'replies': {'r.1.0': 1}, 'heap': [[['r', '0', '0', '0', '1', 'value'], 9007199254740993]]}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
