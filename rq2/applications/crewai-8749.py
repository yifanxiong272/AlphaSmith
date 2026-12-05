# A test case of α-Smith on crewai 1.15.28: passed.

import asyncio
import functools
import inspect
import json
import time
import logging
import os
import shutil
import tempfile
from functools import reduce

for name in ("CREWAI_DISABLE_TELEMETRY", "CREWAI_DISABLE_VERSION_CHECK", "OTEL_SDK_DISABLED"):
    os.environ.setdefault(name, "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("CREWAI_STORAGE_DIR", tempfile.mkdtemp())

from crewai import Agent
from crewai.events.event_bus import crewai_event_bus
from crewai.events.event_listener import event_listener
from crewai.flow.flow import Flow, listen, start
from crewai.flow.persistence import SQLiteFlowPersistence, persist
from crewai.hooks import register_after_tool_call_hook, register_before_tool_call_hook
from crewai.llms.base_llm import BaseLLM
from crewai.tools import tool


REPLIES = {'r.0': [{'answer': [{'field': 'x2'}, {'field': 'x2'}], 'turns': []}, {'answer': [{'call': 'c3'}, {'call': 'c2'}, {'call': 'c1'}, {'call': 'c5'}, {'call': 'c4'}, {'call': 'c0'}], 'turns': [[{'args': {'p0': True, 'p1': True}, 'id': 'c0', 'name': 't0'}, {'args': {'p0': True}, 'id': 'c1', 'name': 't0'}, {'args': {'p0': -1}, 'id': 'c2', 'name': 't1'}], [{'args': {'p0': 4611686018427387904}, 'id': 'c3', 'name': 't1'}, {'args': {'p0': -3}, 'id': 'c4', 'name': 't1'}, {'args': {'p0': False, 'p1': True}, 'id': 'c5', 'name': 't0'}]]}, {'answer': [{'call': 'c2'}, {'call': 'c0'}, {'call': 'c1'}, {'field': 'text'}, {'field': 'x2'}], 'turns': [[{'args': {'p0': True, 'p1': False}, 'id': 'c0', 'name': 't0'}, {'args': {'p0': True, 'p1': False}, 'id': 'c1', 'name': 't0'}, {'args': {'p0': True}, 'id': 'c2', 'name': 't0'}]]}]}  # What the environment answers each node, in order, cycling.


seen: dict = {}  # The replies each node consumed.


class Failure(Exception):
    """A failure that the workflow raises by design, named after the node that raises it."""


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


def blocking(method):
    """A coroutine method as a plain one, which CrewAI runs on a worker thread: there it runs to its end on an event
    loop of its own."""
    def run(self, received=None):
        return asyncio.run(method(self, received))
    run.__name__ = run.__qualname__ = method.__name__
    return run


async def nested(flow, state, threaded=False):
    """A nested flow's final state from a state: awaited, or from a plain method kicked off on a thread."""
    instance, inputs = flow(), {"f_" + name: value for name, value in state.items()}
    if threaded:
        await asyncio.to_thread(instance.kickoff, inputs=inputs)
    else:
        await instance.kickoff_async(inputs=inputs)
    return fields(instance)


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
register_before_tool_call_hook(intercept_arguments)
register_after_tool_call_hook(intercept_result)


@tool("t0")
def r_0_t0(*, p0: bool, p1: bool=True) -> bool:
    """Generated deterministic tool."""
    return p0 == p1


@tool("t1")
def r_0_t1(*, p0: int) -> bool:
    """Generated deterministic tool."""
    return p0 < -2147483648


class Flow_r_1_0_0_0_0_0(Flow):
    max_method_calls: int = 100

    @start()
    @persist(persistence)
    @blocking
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @listen("r_begin")
    @persist(persistence)
    @blocking
    async def r_1_0_0_0_0_0_run(self, received=None):
        state = fields(self)
        update(self, {"i": state["i"] + -3})


class Flow_r_1_0_0_1_0(Flow):
    max_method_calls: int = 100

    @start()
    @persist(persistence)
    @blocking
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @listen("r_begin")
    @persist(persistence)
    @blocking
    async def r_1_0_0_1_0_run(self, received=None):
        state = fields(self)
        update(self, {"slot": str(state["j"])})


class Flow_r_1_0_0(Flow):
    max_method_calls: int = 100

    @start()
    @persist(persistence)
    @blocking
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @listen("r_begin")
    @persist(persistence)
    @blocking
    async def r_1_0_0_0_0_map(self, received=None):
        state = fields(self)
        starts = [{**state, "i": index} for index in range(max(0, min(state["x3"], 3)))]
        updates = [await nested(Flow_r_1_0_0_0_0_0, item, threaded=True) for item in starts]
        update(self, {"i": reduce(lambda a, b: a + b, (update["i"] for update in updates), 0)})

    @listen("r_begin")
    @persist(persistence)
    @blocking
    async def r_1_0_0_0_1_run(self, received=None):
        state = fields(self)
        update(self, {"flag3": str(state["j"])})

    @listen("r_begin")
    @persist(persistence)
    @blocking
    async def r_1_0_0_1_map(self, received=None):
        state = fields(self)
        starts = [{**state, "i": index} for index in range(max(0, min(state["j"], 3)))]
        updates = [await nested(Flow_r_1_0_0_1_0, item, threaded=True) for item in starts]
        update(self, {"slot": reduce(lambda a, b: a + b, (update["slot"] for update in updates), "")})


class Flow_r_1_0(Flow):
    max_method_calls: int = 100

    @start()
    @persist(persistence)
    @blocking
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @listen("r_begin")
    @persist(persistence)
    @blocking
    async def r_1_0_map(self, received=None):
        state = fields(self)
        starts = [{**state, "k": index} for index in range(max(0, min(state["x"], 3)))]
        updates = [await nested(Flow_r_1_0_0, item, threaded=True) for item in starts]
        update(self, {"i": reduce(lambda a, b: a + b, (update["i"] for update in updates), 0), "flag3": reduce(lambda a, b: a + b, (update["flag3"] for update in updates), ""), "slot": reduce(lambda a, b: a + b, (update["slot"] for update in updates), "")})


class ProgramFlow(Flow):
    max_method_calls: int = 100

    @start()
    @persist(persistence)
    @blocking
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @listen("r_begin")
    @persist(persistence)
    @blocking
    async def r_0_run(self, received=None):
        state = fields(self)
        script = REPLIES["r.0"][seen.get("r.0", 0) % len(REPLIES["r.0"])]
        prompt = json.dumps({"text": state["text"], "x2": state["x2"]}, ensure_ascii=False, sort_keys=True)
        text = await agent_run("agent r.0", script, prompt, [r_0_t0, r_0_t1], "forward", cache=False)
        seen["r.0"] = seen.get("r.0", 0) + 1
        update(self, {"text": text})

    @listen("r_0_run")
    @persist(persistence)
    @blocking
    async def r_1_map(self, received=None):
        state = fields(self)
        starts = [{**state, "j": index} for index in range(max(0, min(state["x2"], 3)))]
        updates = [await nested(Flow_r_1_0, item, threaded=True) for item in starts]
        update(self, {"i": reduce(lambda a, b: a + b, (update["i"] for update in updates), 0), "flag3": reduce(lambda a, b: a + b, (update["flag3"] for update in updates), ""), "slot": reduce(lambda a, b: a + b, (update["slot"] for update in updates), "")})


def call(index, value):
    """One call: a kickoff of a new flow."""
    instance = ProgramFlow(persistence=persistence)
    instance.kickoff(inputs={"f_" + name: item for name, item in value.items()})
    final = fields(instance)
    return {name: final[name] for name in FIELDS if name in final}


CALLS = [{'flag': False, 'flag2': False, 'text': '{x}', 'x': 71, 'x2': 2, 'x3': -1}, {'flag': False, 'flag2': False, 'text': '{x}', 'x': 71, 'x2': 2, 'x3': -1}, {'flag': False, 'flag2': False, 'text': '{x}', 'x': 71, 'x2': 2, 'x3': -1}, {'flag': False, 'flag2': False, 'text': '{x}', 'x': 71, 'x2': 2, 'x3': -1}]
FIELDS = ('flag', 'flag2', 'text', 'x', 'x2', 'x3', 'i', 'flag3', 'slot')  # The fields of the workflow's final state.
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
observed["heap"] = []
observed["replies"] = dict(sorted(seen.items()))
EXPECTED = {'outputs': [{'flag': False, 'flag2': False, 'text': '[2, 2]', 'x': 71, 'x2': 2, 'x3': -1, 'i': 0, 'flag3': '000111', 'slot': '111'}, {'flag': False, 'flag2': False, 'text': '[false, false, true, false, false, true]', 'x': 71, 'x2': 2, 'x3': -1, 'i': 0, 'flag3': '000111', 'slot': '111'}, {'flag': False, 'flag2': False, 'text': '[true, false, false, "{x}", 2]', 'x': 71, 'x2': 2, 'x3': -1, 'i': 0, 'flag3': '000111', 'slot': '111'}, {'flag': False, 'flag2': False, 'text': '[2, 2]', 'x': 71, 'x2': 2, 'x3': -1, 'i': 0, 'flag3': '000111', 'slot': '111'}], 'failure': None, 'replies': {'r.0': 4}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
