# A test case of α-Smith on crewai 1.15.28: finding.
# Observed: agentsmith.contracts.InjectedFailure: r.1.0.1.1.0:user
# Expected: the workflow fails by design, as the last lines state.

import asyncio
import functools
import inspect
import json
import time
import logging
import os
import shutil
import sqlite3
import tempfile
from contextlib import closing
from functools import reduce
from pathlib import Path

for name in ("CREWAI_DISABLE_TELEMETRY", "CREWAI_DISABLE_VERSION_CHECK", "OTEL_SDK_DISABLED"):
    os.environ.setdefault(name, "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("CREWAI_STORAGE_DIR", tempfile.mkdtemp())

from crewai import Agent, CheckpointConfig
from crewai.events.event_bus import crewai_event_bus
from crewai.events.event_listener import event_listener
from crewai.flow import HumanFeedbackProvider, human_feedback
from crewai.flow.flow import Flow, listen, start
from crewai.flow.persistence import SQLiteFlowPersistence, persist
from crewai.hooks import register_after_tool_call_hook, register_before_tool_call_hook
from crewai.llms.base_llm import BaseLLM
from crewai.state import SqliteProvider
from crewai.tools import tool


REPLIES = {'r.0.1.0.0': [-3, 4], 'r.0.1.0.1': [{'answer': [{'call': 'c0'}, {'field': 'x'}], 'turns': [[{'args': {'p0': -2}, 'id': 'c0', 'name': 't1'}]]}, {'answer': [{'field': 'x'}, {'call': 'c4'}, {'call': 'c0'}, {'call': 'c3'}, {'call': 'c2'}, {'call': 'c1'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't1'}, {'args': {'p0': 2147483647}, 'id': 'c1', 'name': 't1'}, {'args': {}, 'id': 'c2', 'name': 't1'}], [{'args': {}, 'id': 'c3', 'name': 't1'}, {'args': {}, 'id': 'c4', 'name': 't0'}]]}], 'r.1.1': [{'answer': [{'call': 'c0'}, {'call': 'c1'}, {'call': 'c2'}], 'turns': [[{'args': {'p0': 4611686018427387904}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't0'}, {'args': {'p0': 4611686018427387904}, 'id': 'c2', 'name': 't1'}]]}, {'answer': [{'field': 'flag2'}, {'field': 'flag2'}], 'turns': []}, {'answer': [{'field': 'size'}, {'field': 'flag2'}], 'turns': []}]}  # What the environment answers each node, in order, cycling.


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


class Answering(HumanFeedbackProvider):
    """Gives the reply while the flow waits: the next reply of the node that the request's message names."""

    def request_feedback(self, context, flow):
        return str(reply(context.message))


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


def newest(checkpoint, saved):
    """The newest checkpoint of a call, as CrewAI orders them when it prunes old ones: the last file that a JSON
    provider wrote, or the last row of a SQLite provider's database."""
    if isinstance(checkpoint.provider, SqliteProvider):
        try:
            with closing(sqlite3.connect(checkpoint.location)) as connection:
                row = connection.execute("SELECT id FROM checkpoints ORDER BY rowid DESC LIMIT 1").fetchone()
        except sqlite3.OperationalError:  # No checkpoint was written: the table does not exist.
            return None
        return f"{checkpoint.location}#{row[0]}" if row else None
    latest = max(saved.rglob("*.json"), default=None, key=lambda path: path.stat().st_mtime_ns)
    return str(latest) if latest else None


event_listener.formatter.console.quiet = True  # CrewAI prints a panel for every flow event,
logging.getLogger("crewai").setLevel(logging.CRITICAL)  # and logs every failed listener as an error.
DIRECTORY = tempfile.mkdtemp()
persistence = slowed(SQLiteFlowPersistence, "save_state", "save_pending_feedback")(os.path.join(DIRECTORY, "flows.db"))
register_before_tool_call_hook(intercept_arguments)
register_after_tool_call_hook(intercept_result)


@tool("t0")
def r_0_1_0_1_t0() -> str:
    """Generated deterministic tool."""
    return '' + 'a\n\tb'


@tool("t1")
def r_0_1_0_1_t1(*, p0: int=9007199254740993) -> int:
    """Generated deterministic tool."""
    return p0 - p0


@tool("tool_r_0_1_1_0")
def tool_r_0_1_1_0(*, p0: int) -> str:
    """Generated deterministic tool."""
    return str(p0)


@tool("t0")
def r_1_1_t0(*, p0: int=34) -> bool:
    """Generated deterministic tool."""
    return p0 < p0


@tool("t1")
def r_1_1_t1(*, p0: int=-9223372036854775808) -> bool:
    """Generated deterministic tool."""
    return p0 < 9223372036854775807


@persist(persistence)
class Flow_r_0_1_1_0(Flow):
    max_method_calls: int = 100

    @start()
    @blocking
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @listen("r_begin")
    @blocking
    async def r_0_1_1_0_run(self, received=None):
        state = fields(self)
        update(self, {"y": tool_r_0_1_1_0.run(p0=state["x"])})


@persist(persistence)
class Flow_r_1_0_0_0_0(Flow):
    max_method_calls: int = 100

    @start()
    @blocking
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @listen("r_begin")
    @blocking
    async def r_1_0_0_0_0_run(self, received=None):
        state = fields(self)
        if state["flag"]:
            raise Failure("r.1.0.0.0.0")
        update(self, {"x": state["x"]})


@persist(persistence)
class Flow_r_1_0_0_0(Flow):
    max_method_calls: int = 100

    @start()
    @blocking
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @listen("r_begin")
    @blocking
    async def r_1_0_0_0_map(self, received=None):
        state = fields(self)
        starts = [{**state, "k": index} for index in range(max(0, min(state["x"], 3)))]
        updates = [await nested(Flow_r_1_0_0_0_0, item, threaded=True) for item in starts]
        update(self, {"x": reduce(lambda a, b: a + b, (update["x"] for update in updates), 0)})


@persist(persistence)
class Flow_r_1_0_1_0_0(Flow):
    max_method_calls: int = 100

    @start()
    @blocking
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @listen("r_begin")
    @blocking
    async def r_1_0_1_0_0_run(self, received=None):
        state = fields(self)
        update(self, {"y": str(state["j"])})


@persist(persistence)
class ProgramFlow(Flow):
    max_method_calls: int = 100

    @start()
    @blocking
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @listen("r_begin")
    @blocking
    async def r_0_0_run(self, received=None):
        state = fields(self)
        update(self, {"size": str(state["x2"])})

    @listen("r_0_0_run")
    @human_feedback(message="r.0.1.0.0", provider=Answering())
    @blocking
    async def r_0_1_0_0_ask(self, received=None):
        await asyncio.sleep(0)

    @listen("r_0_1_0_0_ask")
    @blocking
    async def r_0_1_0_0_run(self, received=None):
        state = fields(self)
        update(self, {"x": int(received.feedback)})

    @listen("r_0_1_0_0_run")
    @blocking
    async def r_0_1_0_1_run(self, received=None):
        state = fields(self)
        script = REPLIES["r.0.1.0.1"][seen.get("r.0.1.0.1", 0) % len(REPLIES["r.0.1.0.1"])]
        prompt = json.dumps({"x": state["x"]}, ensure_ascii=False, sort_keys=True)
        text = await agent_run("agent r.0.1.0.1", script, prompt, [r_0_1_0_1_t0, r_0_1_0_1_t1], "none", cache=False)
        seen["r.0.1.0.1"] = seen.get("r.0.1.0.1", 0) + 1
        update(self, {"text2": text})

    @listen("r_0_1_0_1_run")
    @blocking
    async def r_0_1_1_map(self, received=None):
        state = fields(self)
        starts = [{**state, "k": index} for index in range(max(0, min(state["x2"], 3)))]
        updates = [await nested(Flow_r_0_1_1_0, item, threaded=True) for item in starts]
        update(self, {"y": reduce(lambda a, b: a + b, (update["y"] for update in updates), "")})

    @listen("r_0_1_1_map")
    @blocking
    async def r_1_0_0_map(self, received=None):
        state = fields(self)
        starts = [{**state, "i": index} for index in range(max(0, min(state["x"], 3)))]
        updates = [await nested(Flow_r_1_0_0_0, item, threaded=True) for item in starts]
        update(self, {"x": reduce(lambda a, b: a + b, (update["x"] for update in updates), 0)})

    @listen("r_1_0_0_map")
    @blocking
    async def r_1_0_1_0_map(self, received=None):
        state = fields(self)
        starts = [{**state, "j": index} for index in range(max(0, min(state["x"], 3)))]
        updates = [await nested(Flow_r_1_0_1_0_0, item, threaded=True) for item in starts]
        update(self, {"y": reduce(lambda a, b: a + b, (update["y"] for update in updates), "")})

    @listen("r_1_0_1_0_map")
    @blocking
    async def r_1_0_1_1_0_run(self, received=None):
        state = fields(self)
        if state["flag2"]:
            raise Failure("r.1.0.1.1.0")
        update(self, {"x": state["x"]})

    @listen("r_1_0_1_1_0_run")
    @blocking
    async def r_1_0_1_1_1_run(self, received=None):
        state = fields(self)
        update(self, {"x3": str(state["x"])})

    @listen("r_1_0_1_1_1_run")
    @blocking
    async def r_1_1_run(self, received=None):
        state = fields(self)
        script = REPLIES["r.1.1"][seen.get("r.1.1", 0) % len(REPLIES["r.1.1"])]
        prompt = json.dumps({"flag2": state["flag2"], "size": state["size"]}, ensure_ascii=False, sort_keys=True)
        text = await agent_run("agent r.1.1", script, prompt, [r_1_1_t0, r_1_1_t1], "zero", cache=False)
        seen["r.1.1"] = seen.get("r.1.1", 0) + 1
        update(self, {"size": text})


async def kickoff(instance, **given):
    """A streamed kickoff, read to its end: its result."""
    instance.stream = True
    session = await instance.kickoff_async(**given)
    async for _ in session:
        pass
    return session.result


async def call(index, value):
    """One call: a kickoff, each pause answered in the flow that CrewAI saved, each failure resumed."""
    global resumed
    resumed = 0
    saved = Path(DIRECTORY) / f"call-{index}"
    checkpoint = CheckpointConfig(location=str(saved), on_events=['method_execution_finished'], max_checkpoints=1)
    instance = ProgramFlow(persistence=persistence, checkpoint=checkpoint)
    step = lambda: kickoff(instance, inputs={"f_" + name: item for name, item in value.items()})
    while True:
        try:
            result = await step()
        except Failure as failure:
            if resumed == RESUMES or str(failure) not in RESUMABLE:
                raise
            resumed += 1
            latest = newest(checkpoint, saved)
            if latest is None:  # The run starts over.
                instance = ProgramFlow(persistence=persistence, checkpoint=checkpoint)
                step = lambda: kickoff(instance, inputs={"f_" + name: item for name, item in value.items()})
            else:
                instance = ProgramFlow.fork(CheckpointConfig(restore_from=latest))
                instance.persistence, instance.checkpoint = persistence, checkpoint
                step = lambda: kickoff(instance)
            continue
        final = fields(instance)
        return {name: final[name] for name in FIELDS if name in final}


RESUMES = 2  # How often a failed call is resumed.
RESUMABLE = ['r.1.0.0.0.0', 'r.1.0.1.1.0']  # The failures that a call is resumed from.
CALLS = [{'flag': True, 'flag2': True, 'text': '☃', 'text2': 'null', 'x': -75, 'x2': -3}, {'flag': True, 'flag2': True, 'text': '☃', 'text2': 'null', 'x': -75, 'x2': -3}, {'flag': True, 'flag2': True, 'text': '☃', 'text2': 'null', 'x': -75, 'x2': -3}, {'flag': True, 'flag2': True, 'text': '☃', 'text2': 'null', 'x': -75, 'x2': -3}]
FIELDS = ('flag', 'flag2', 'text', 'text2', 'x', 'x2', 'size', 'y', 'x3')  # The fields of the workflow's final state.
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
observed["heap"] = []
observed["replies"] = dict(sorted(seen.items()))
EXPECTED = {'outputs': [], 'failure': [0, ['r.1.0.1.1.0']], 'replies': {'r.0.1.0.0': 1, 'r.0.1.0.1': 1}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
