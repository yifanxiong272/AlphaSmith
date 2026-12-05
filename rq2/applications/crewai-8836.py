# A test case of α-Smith on crewai 1.15.28: finding.
# Observed: agentsmith.contracts.SchemaViolation: r.0.0.0: input schema mismatch
# Expected: the workflow fails by design, as the last lines state.

import asyncio
import hashlib
import json
import logging
import os
import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

for name in ("CREWAI_DISABLE_TELEMETRY", "CREWAI_DISABLE_VERSION_CHECK", "OTEL_SDK_DISABLED"):
    os.environ.setdefault(name, "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("CREWAI_STORAGE_DIR", tempfile.mkdtemp())

from crewai import Agent, CheckpointConfig
from crewai.events.event_bus import crewai_event_bus
from crewai.events.event_listener import event_listener
from crewai.flow.flow import Flow, listen, or_, router, start
from crewai.flow.persistence import SQLiteFlowPersistence
from crewai.hooks import register_after_tool_call_hook, register_before_tool_call_hook
from crewai.llms.base_llm import BaseLLM
from crewai.state import SqliteProvider
from crewai.tools import tool


REPLIES = {'r.0.0.0': [{'answer': [{'call': 'c0'}, {'call': 'c2'}, {'call': 'c3'}, {'call': 'c1'}], 'turns': [[{'args': {'p0': -5}, 'id': 'c0', 'name': 't1'}, {'args': {}, 'id': 'c1', 'name': 't0'}, {'args': {}, 'id': 'c2', 'name': 't0'}], [{'args': {}, 'id': 'c3', 'name': 't0'}]]}, {'answer': [{'call': 'c4'}, {'call': 'c1'}, {'call': 'c0'}, {'call': 'c2'}, {'field': 'text'}, {'call': 'c3'}], 'turns': [[{'args': {'p0': -13}, 'id': 'c0', 'name': 't1'}, {'args': {}, 'id': 'c1', 'name': 't0'}, {'args': {'p0': '\r\n'}, 'id': 'c2', 'name': 't0'}], [{'args': {}, 'id': 'c3', 'name': 't0'}, {'args': {'p0': 0}, 'id': 'c4', 'name': 't1'}]]}], 'r.0.0.1.0.0': [{'answer': [{'call': 'c1'}, {'call': 'c0'}, {'call': 'c2'}, {'field': 'text'}, {'field': 'text'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't1'}, {'args': {}, 'id': 'c2', 'name': 't0'}]]}, {'answer': [{'call': 'c0'}, {'call': 'c1'}, {'field': 'x'}, {'field': 'text'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't1'}], [{'args': {}, 'id': 'c1', 'name': 't1'}]]}, {'answer': [], 'turns': []}], 'r.0.1.0.0': [{'answer': [{'call': 'c0'}, {'call': 'c1'}, {'call': 'c2'}], 'turns': [[{'args': {'p0': 2}, 'id': 'c0', 'name': 't0'}], [{'args': {}, 'id': 'c1', 'name': 't0'}, {'args': {}, 'id': 'c2', 'name': 't1'}]]}, {'answer': [{'field': 'text2'}, {'field': 'text2'}], 'turns': []}], 'r.0.1.0.1': [True, True], 'r.0.1.1': [{'answer': [{'field': 'flag2'}, {'call': 'c0'}, {'call': 'c2'}, {'call': 'c1'}, {'field': 'result'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't1'}, {'args': {}, 'id': 'c1', 'name': 't1'}, {'args': {}, 'id': 'c2', 'name': 't1'}]]}, {'answer': [{'call': 'c2'}, {'call': 'c4'}, {'field': 'flag2'}, {'field': 'flag2'}, {'call': 'c0'}, {'call': 'c1'}, {'call': 'c3'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't1'}, {'args': {}, 'id': 'c1', 'name': 't0'}, {'args': {}, 'id': 'c2', 'name': 't1'}], [{'args': {}, 'id': 'c3', 'name': 't0'}, {'args': {}, 'id': 'c4', 'name': 't0'}]]}]}  # What the environment answers each node, in order, cycling.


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


SEED = '36e44f95bcfc22d1'  # Fixes the waits of this application's schedule.


RUNS: dict = {}  # How often a node ran on a state.


def wait(uid, state):
    """A short wait before a node runs, so that tasks interleave differently: fixed by the node, its state and how
    often it ran on that state."""
    key = f"{SEED}:{uid}:{json.dumps(state, sort_keys=True)}"
    RUNS[key] = RUNS.get(key, 0) + 1
    return (0.0, 0.0, 0.001, 0.003, 0.01)[hashlib.sha256(f"{key}:{RUNS[key]}".encode()).digest()[0] % 5]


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
persistence = SQLiteFlowPersistence(os.path.join(DIRECTORY, "flows.db"))
register_before_tool_call_hook(intercept_arguments)
register_after_tool_call_hook(intercept_result)


@tool("t0")
def r_0_0_0_t0(*, p0: str='a b') -> int:
    """Generated deterministic tool."""
    return len(p0)


@tool("t1")
def r_0_0_0_t1(*, p0: int) -> str:
    """Generated deterministic tool."""
    return str(p0)


@tool("t0")
def r_0_0_1_0_0_t0(*, p0: int=-86) -> str:
    """Generated deterministic tool."""
    return str(p0)


@tool("t1")
def r_0_0_1_0_0_t1() -> int:
    """Generated deterministic tool."""
    return failed() if -2 < 0 else -2


@tool("t0")
def r_0_1_0_0_t0(*, p0: int=71) -> int:
    """Generated deterministic tool."""
    return failed() if p0 < 0 else p0


@tool("t1")
def r_0_1_0_0_t1() -> int:
    """Generated deterministic tool."""
    return len('"')


@tool("t0")
def r_0_1_1_t0() -> bool:
    """Generated deterministic tool."""
    return not False


@tool("t1")
def r_0_1_1_t1() -> int:
    """Generated deterministic tool."""
    return failed() if 36 < 0 else 36


class ProgramFlow(Flow):
    max_method_calls: int = 100

    @start()
    @blocking
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @listen("r_begin")
    @blocking
    async def r_enter(self, received=None):
        self.state["r_count"] = 0

    @listen("r_body")
    @blocking
    async def r_0_0_0_run(self, received=None):
        state = fields(self)
        await asyncio.sleep(wait("r.0.0.0", state))
        script = REPLIES["r.0.0.0"][seen.get("r.0.0.0", 0) % len(REPLIES["r.0.0.0"])]
        prompt = json.dumps({"text": state["text"], "x": state["x"]}, ensure_ascii=False, sort_keys=True)
        text = await agent_run("agent r.0.0.0", script, prompt, [r_0_0_0_t0, r_0_0_0_t1], "zero", cache=False)
        seen["r.0.0.0"] = seen.get("r.0.0.0", 0) + 1
        update(self, {"text2": text})

    @listen("r_0_0_0_run")
    @blocking
    async def r_0_0_1_enter(self, received=None):
        self.state["r_0_0_1_count"] = 0

    @listen("r_0_0_1_body")
    @blocking
    async def r_0_0_1_0_enter(self, received=None):
        self.state["r_0_0_1_0_count"] = 0

    @listen("r_0_0_1_0_body")
    @blocking
    async def r_0_0_1_0_0_run(self, received=None):
        state = fields(self)
        await asyncio.sleep(wait("r.0.0.1.0.0", state))
        script = REPLIES["r.0.0.1.0.0"][seen.get("r.0.0.1.0.0", 0) % len(REPLIES["r.0.0.1.0.0"])]
        prompt = json.dumps({"text": state["text"], "x": state["x"]}, ensure_ascii=False, sort_keys=True)
        text = await agent_run("agent r.0.0.1.0.0", script, prompt, [r_0_0_1_0_0_t0, r_0_0_1_0_0_t1], "none", cache=False)
        seen["r.0.0.1.0.0"] = seen.get("r.0.0.1.0.0", 0) + 1
        update(self, {"result": text})

    @router(or_("r_0_0_1_0_enter", "r_0_0_1_0_0_run"))
    @blocking
    async def r_0_0_1_0_test(self, received=None):
        iterations = self.state["r_0_0_1_0_count"]
        if iterations < 2:
            self.state["r_0_0_1_0_count"] = iterations + 1
            return "r_0_0_1_0_body"
        return "r_0_0_1_0_done"

    @router(or_("r_0_0_1_enter", "r_0_0_1_0_done"))
    @blocking
    async def r_0_0_1_test(self, received=None):
        iterations = self.state["r_0_0_1_count"]
        if iterations < 3:
            self.state["r_0_0_1_count"] = iterations + 1
            return "r_0_0_1_body"
        return "r_0_0_1_done"

    @listen("r_0_0_1_done")
    @blocking
    async def r_0_1_0_0_run(self, received=None):
        state = fields(self)
        await asyncio.sleep(wait("r.0.1.0.0", state))
        script = REPLIES["r.0.1.0.0"][seen.get("r.0.1.0.0", 0) % len(REPLIES["r.0.1.0.0"])]
        prompt = json.dumps({"flag3": state["flag3"], "text2": state["text2"]}, ensure_ascii=False, sort_keys=True)
        text = await agent_run("agent r.0.1.0.0", script, prompt, [r_0_1_0_0_t0, r_0_1_0_0_t1], "forward", cache=False)
        seen["r.0.1.0.0"] = seen.get("r.0.1.0.0", 0) + 1
        update(self, {"size": text})

    @listen("r_0_1_0_0_run")
    @blocking
    async def r_0_1_0_1_run(self, received=None):
        state = fields(self)
        await asyncio.sleep(wait("r.0.1.0.1", state))
        if reply("r.0.1.0.1"):
            raise Failure("r.0.1.0.1")
        update(self, {"x": state["x"]})

    @listen("r_0_1_0_1_run")
    @blocking
    async def r_0_1_1_run(self, received=None):
        state = fields(self)
        await asyncio.sleep(wait("r.0.1.1", state))
        script = REPLIES["r.0.1.1"][seen.get("r.0.1.1", 0) % len(REPLIES["r.0.1.1"])]
        prompt = json.dumps({"flag2": state["flag2"], "result": state["result"]}, ensure_ascii=False, sort_keys=True)
        text = await agent_run("agent r.0.1.1", script, prompt, [r_0_1_1_t0, r_0_1_1_t1], "none", cache=False)
        seen["r.0.1.1"] = seen.get("r.0.1.1", 0) + 1
        update(self, {"result": text})

    @router(or_("r_enter", "r_0_1_1_run"))
    @blocking
    async def r_test(self, received=None):
        iterations = self.state["r_count"]
        if iterations < 2:
            self.state["r_count"] = iterations + 1
            return "r_body"
        return "r_done"


def kickoff(instance, **given):
    """A streamed kickoff, read to its end: its result."""
    instance.stream = True
    session = instance.kickoff(**given)
    for _ in session:
        pass
    return session.result


def call(index, value):
    """One call: a kickoff, each pause answered in the flow that CrewAI saved, each failure resumed."""
    global resumed
    resumed = 0
    saved = Path(DIRECTORY) / f"call-{index}"
    checkpoint = CheckpointConfig(location=str(saved), on_events=['method_execution_finished'], provider=SqliteProvider(), max_checkpoints=1)
    instance = ProgramFlow(persistence=persistence, checkpoint=checkpoint)
    step = lambda: kickoff(instance, inputs={"f_" + name: item for name, item in value.items()})
    while True:
        try:
            result = step()
        except Failure as failure:
            if resumed == RESUMES or str(failure) not in RESUMABLE:
                raise
            resumed += 1
            latest = newest(checkpoint, saved)
            if latest is None:  # The run starts over.
                instance = ProgramFlow(persistence=persistence, checkpoint=checkpoint)
                step = lambda: kickoff(instance, inputs={"f_" + name: item for name, item in value.items()})
            else:
                instance = ProgramFlow.from_checkpoint(CheckpointConfig(restore_from=latest))
                instance.persistence, instance.checkpoint = persistence, checkpoint
                step = lambda: kickoff(instance)
            continue
        final = fields(instance)
        return {name: final[name] for name in FIELDS if name in final}


RESUMES = 2  # How often a failed call is resumed.
RESUMABLE = ['r.0.1.0.1']  # The failures that a call is resumed from.
CALLS = [{'flag': True, 'flag2': True, 'flag3': False, 'text': '😀', 'text2': ' ', 'x': -1, 'x2': 64, 'x3': 9223372036854775807}, {'flag': True, 'flag2': True, 'flag3': False, 'text': '😀', 'text2': ' ', 'x': -1, 'x2': 64, 'x3': 9223372036854775807}, {'flag': True, 'flag2': True, 'flag3': False, 'text': '😀', 'text2': ' ', 'x': -1, 'x2': 64, 'x3': 9223372036854775807}]
FIELDS = ('flag', 'flag2', 'flag3', 'text', 'text2', 'x', 'x2', 'x3', 'result', 'size')  # The fields of the workflow's final state.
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
EXPECTED = {'outputs': [], 'failure': [0, ['r.0.1.0.1']], 'replies': {'r.0.0.0': 1, 'r.0.0.1.0.0': 6, 'r.0.1.0.0': 1, 'r.0.1.0.1': 3}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
