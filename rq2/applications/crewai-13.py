# A test case of α-Smith on crewai 1.15.28: finding.
# Observed: agentsmith.contracts.InjectedFailure: r.0.1.0.0.0.0:user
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
from crewai.flow.runtime import FlowState
from crewai.hooks import register_after_tool_call_hook, register_before_tool_call_hook
from crewai.llms.base_llm import BaseLLM
from crewai.state import SqliteProvider
from crewai.tools import tool


REPLIES = {'r.0.0.0': [{'answer': [], 'turns': []}, {'answer': [{'field': 'flag3'}, {'call': 'c1'}, {'call': 'c2'}, {'call': 'c0'}, {'field': 'flag3'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't1'}, {'args': {}, 'id': 'c2', 'name': 't0'}]]}], 'r.0.1.0.0.0.0': [False, True], 'r.0.1.0.0.0.1.0': [{'answer': [{'field': 'flag2'}, {'call': 'c1'}, {'call': 'c3'}, {'call': 'c0'}, {'field': 'text'}, {'call': 'c2'}, {'call': 'c4'}], 'turns': [[{'args': {'p0': 0}, 'id': 'c0', 'name': 't1'}, {'args': {}, 'id': 'c1', 'name': 't0'}], [{'args': {}, 'id': 'c2', 'name': 't0'}, {'args': {}, 'id': 'c3', 'name': 't0'}, {'args': {'p0': -3}, 'id': 'c4', 'name': 't1'}]]}, {'answer': [{'field': 'text'}, {'call': 'c0'}, {'call': 'c1'}], 'turns': [[{'args': {'p0': -2147483648}, 'id': 'c0', 'name': 't1'}, {'args': {'p0': 26}, 'id': 'c1', 'name': 't1'}]]}, {'answer': [{'call': 'c1'}, {'call': 'c0'}, {'field': 'text'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't0'}]]}], 'r.0.1.0.0.0.1.1': [{'answer': [{'field': 'x'}, {'field': 'text'}], 'turns': []}, {'answer': [{'call': 'c1'}, {'call': 'c0'}, {'call': 'c2'}], 'turns': [[{'args': {'p0': '\\a\n\tbé\x00\x1b[0mnull中文\x00a\n\tb{"a": 1}\x1b[0m\x00a\n\tb\x00hello"a b\x00😀é</s>"☃a bhellohello hello\x00 \x00hello null 😀a bnull\x1b[0ma b\u200b\x00中文☃a b""☃ \x1b[0m\x1b[0m\u200ba\n\tb"\\é☃中文\x00😀中文a\n\tb{x}\x1b[0mhello{"a": 1}{"a": 1}\u200ba b{"a": 1}null"\r\nhello\x1b[0m\x1b[0mé\u200b\x00 null中文é\x1b[0m"a\n\tb☃\\\\{x}a\n\tb☃{"a": 1}\r\n{"a": 1}\x00nullhello \x00{"a": 1}\u200ba b😀a b{"a": 1}{"a": 1}\x1b[0m\x1b[0m\\nulla b中文a b☃\x1b[0m{x}\x1b[0m{x}éa\n\tb\u200b{x}{x}hello\r\n \x1b[0m\x1b[0m\x1b[0m{"a": 1}{x}é hello😀a ba b\u200bé nulla\n\tbnullé\x1b[0m😀😀\x00a b\r\n\r\nhello中文☃a\n\tb\x00"null☃</s>  "éa\n\tb\u200ba b ☃ \x00\x1b[0m\x1b[0m{"a": 1}{x}</s>éa\n\tba bnullnull ☃hello{"a": 1}\x00\x00é中文{"a": 1}"{"a": 1}éa b\r\n a b\r\n中文hellonullhellohello{"a": 1} a\n\tb😀\x1b[0m{"a": 1}😀\x00\x00\x1b[0m\r\na ba ba\n\tb中文\x1b[0m\x1b[0mhellonull😀a\n\tb null</s>null\x1b[0m{x}\x00</s>\x00a ba b</s></s>\u200b</s>a bhelloéa b☃a bhelloa\n\tb\x00a\n\tb\x00\x1b[0m☃null ☃\x00</s>\r\nhello\r\n😀\x1b[0ma\n\tb\x1b[0mhello 😀helloa ba\n\tb\u200b</s>\u200b\x00\x1b[0ma\n\tba\n\tb é null"中文😀 {"a": 1}\r\n\x1b[0m</s>null</s>☃é\x1b[0ma\n\tb中文</s>☃ 中文helloa b</s>中文\x00\\"a\n\tb{x}{x}"中文hello\\☃☃\r\n\x1b[0m\u200bé{"a": 1}{"a": 1}\x00\x1b[0m\x00a\n\tb\x00\x1b[0m{"a": 1}hello{"a": 1}\x1b[0m 😀\u200b😀\x1b[0m\x1b[0m中文é\u200b中文null{"a": 1}a\n\tb{"a": 1} null\u200b é éa\n\tb\u200ba\n\tb{x}\x1b[0m\r\n😀{x}中文{x}\u200b☃\r\n☃{"a": 1}hello \u200b"hello{x}hello""null😀\\☃null</s>é"{x}\r\n中文\x1b[0mnulla\n\tbnull☃\r\nhello\x1b[0m"a ba\n\tb\u200b😀中文é😀a béa\n\tb{"a": 1} a\n\tb中文a\n\tb😀</s>\r\n\x1b[0ma\n\tb\x00\x00😀</s>hello\r\n\x1b[0m😀éhelloa bé{"a": 1}\r\n"\x00\x00☃a\n\tb中文\x00{x}</s>\x1b[0m\r\n\x00</s> a b😀\r\n\x00null\r\n\x00é{"a": 1}a\n\tb</s>☃\u200b中文 </s>é\x00 中文é\x1b[0m '}, 'id': 'c0', 'name': 't1'}, {'args': {}, 'id': 'c1', 'name': 't0'}, {'args': {}, 'id': 'c2', 'name': 't0'}]]}, {'answer': [{'call': 'c2'}, {'call': 'c3'}, {'field': 'text'}, {'call': 'c1'}, {'call': 'c0'}, {'call': 'c4'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}, {'args': {'p0': '{x}'}, 'id': 'c1', 'name': 't1'}, {'args': {'p0': '\r\n'}, 'id': 'c2', 'name': 't1'}], [{'args': {'p0': ''}, 'id': 'c3', 'name': 't1'}, {'args': {'p0': ''}, 'id': 'c4', 'name': 't1'}]]}], 'r.1.1.1.0': [False, False, False]}  # What the environment answers each node, in order, cycling.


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


SEED = 'f05572ae41b6c360'  # Fixes the waits of this application's schedule.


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
HEAP = {}  # The application's store of heap cells, outside the flows.
register_before_tool_call_hook(intercept_arguments)
register_after_tool_call_hook(intercept_result)


@tool("t0")
def r_0_0_0_t0() -> str:
    """Generated deterministic tool."""
    return str(-1)


@tool("t1")
def r_0_0_0_t1(*, p0: str=' hello☃{"a": 1}\u200b{"a": 1}\x1b[0m\r\n中文"null\u200ba\n\tb中文\x00{"a": 1}é\r\na\n\tb\r\n😀中文☃a\n\tb"\x00\r\n{x}\\ éhelloa\n\tb\x00a\n\tb"a\n\tb{x}a b helloa b\r\n{x}中文\u200bnullnullhello"a b\r\n\x1b[0m\x00中文a\n\tb\u200b{"a": 1}{"a": 1}é{x}{"a": 1}😀\\ \r\n\x00"\u200b{x}☃😀</s>中文{"a": 1} ☃{"a": 1}{x}\x1b[0m\x1b[0m\x1b[0m\\') -> int:
    """Generated deterministic tool."""
    return len(p0)


@tool("t0")
def r_0_1_0_0_0_1_0_t0() -> int:
    """Generated deterministic tool."""
    return failed() if 69 < 0 else 69


@tool("t1")
def r_0_1_0_0_0_1_0_t1(*, p0: int) -> str:
    """Generated deterministic tool."""
    return str(p0)


@tool("t0")
def r_0_1_0_0_0_1_1_t0() -> int:
    """Generated deterministic tool."""
    return -31 + 1


@tool("t1")
def r_0_1_0_0_0_1_1_t1(*, p0: str) -> str:
    """Generated deterministic tool."""
    return p0 + '😀'


class ProgramState(FlowState):
    f_flag: bool | None = None
    f_flag2: bool | None = None
    f_flag3: bool | None = None
    f_text: str | None = None
    f_x: int | None = None
    f_x2: int | None = None
    r_0_1_count: int | None = None
    r_0_1_0_count: int | None = None
    r_0_1_0_0_count: int | None = None
    r_1_1_0_count: int | None = None
    r_1_1_1_count: int | None = None


class Flow_r_0_0_0(Flow[ProgramState]):
    max_method_calls: int = 100

    @start()
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @listen("r_begin")
    async def r_0_0_0_run(self, received=None):
        state = fields(self)
        await asyncio.sleep(wait("r.0.0.0", state))
        script = REPLIES["r.0.0.0"][seen.get("r.0.0.0", 0) % len(REPLIES["r.0.0.0"])]
        prompt = json.dumps({"flag3": state["flag3"], "x": state["x"]}, ensure_ascii=False, sort_keys=True)
        text = await agent_run("agent r.0.0.0", script, prompt, [r_0_0_0_t0, r_0_0_0_t1], "zero")
        seen["r.0.0.0"] = seen.get("r.0.0.0", 0) + 1
        update(self, {"text": text})


class ProgramFlow(Flow[ProgramState]):
    max_method_calls: int = 576

    @start()
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @router("r_begin")
    async def r_0_0_try(self, received=None):
        try:
            final = await nested(Flow_r_0_0_0, fields(self))
        except Failure:
            return "r_0_0_caught"
        update(self, {key: value for key, value in final.items() if key in ('text', 'x2')})
        return "r_0_0_ok"

    @listen("r_0_0_caught")
    async def r_0_0_1_run(self, received=None):
        state = fields(self)
        await asyncio.sleep(wait("r.0.0.1", state))
        update(self, {"x2": state["x2"] + -1})

    @listen(or_("r_0_0_ok", "r_0_0_1_run"))
    async def r_0_1_enter(self, received=None):
        self.state.r_0_1_count = 0

    @listen("r_0_1_body")
    async def r_0_1_0_enter(self, received=None):
        self.state.r_0_1_0_count = 0

    @listen("r_0_1_0_body")
    async def r_0_1_0_0_enter(self, received=None):
        self.state.r_0_1_0_0_count = 0

    @listen("r_0_1_0_0_body")
    async def r_0_1_0_0_0_0_run(self, received=None):
        state = fields(self)
        await asyncio.sleep(wait("r.0.1.0.0.0.0", state))
        if reply("r.0.1.0.0.0.0"):
            raise Failure("r.0.1.0.0.0.0")
        update(self, {"x2": state["x2"]})

    @listen("r_0_1_0_0_0_0_run")
    async def r_0_1_0_0_0_1_0_run(self, received=None):
        state = fields(self)
        await asyncio.sleep(wait("r.0.1.0.0.0.1.0", state))
        script = REPLIES["r.0.1.0.0.0.1.0"][seen.get("r.0.1.0.0.0.1.0", 0) % len(REPLIES["r.0.1.0.0.0.1.0"])]
        prompt = json.dumps({"flag2": state["flag2"], "text": state["text"]}, ensure_ascii=False, sort_keys=True)
        text = await agent_run("agent r.0.1.0.0.0.1.0", script, prompt, [r_0_1_0_0_0_1_0_t0, r_0_1_0_0_0_1_0_t1], "shift_int")
        seen["r.0.1.0.0.0.1.0"] = seen.get("r.0.1.0.0.0.1.0", 0) + 1
        update(self, {"text": text})

    @listen("r_0_1_0_0_0_1_0_run")
    async def r_0_1_0_0_0_1_1_run(self, received=None):
        state = fields(self)
        await asyncio.sleep(wait("r.0.1.0.0.0.1.1", state))
        script = REPLIES["r.0.1.0.0.0.1.1"][seen.get("r.0.1.0.0.0.1.1", 0) % len(REPLIES["r.0.1.0.0.0.1.1"])]
        prompt = json.dumps({"text": state["text"], "x": state["x"]}, ensure_ascii=False, sort_keys=True)
        text = await agent_run("agent r.0.1.0.0.0.1.1", script, prompt, [r_0_1_0_0_0_1_1_t0, r_0_1_0_0_0_1_1_t1], "zero")
        seen["r.0.1.0.0.0.1.1"] = seen.get("r.0.1.0.0.0.1.1", 0) + 1
        update(self, {"text": text})

    @router(or_("r_0_1_0_0_enter", "r_0_1_0_0_0_1_1_run"))
    async def r_0_1_0_0_test(self, received=None):
        iterations = self.state.r_0_1_0_0_count
        if iterations < 2:
            self.state.r_0_1_0_0_count = iterations + 1
            return "r_0_1_0_0_body"
        return "r_0_1_0_0_done"

    @router(or_("r_0_1_0_enter", "r_0_1_0_0_done"))
    async def r_0_1_0_test(self, received=None):
        iterations = self.state.r_0_1_0_count
        if iterations < 3:
            self.state.r_0_1_0_count = iterations + 1
            return "r_0_1_0_body"
        return "r_0_1_0_done"

    @router(or_("r_0_1_enter", "r_0_1_0_done"))
    async def r_0_1_test(self, received=None):
        iterations = self.state.r_0_1_count
        if iterations < 3:
            self.state.r_0_1_count = iterations + 1
            return "r_0_1_body"
        return "r_0_1_done"

    @router("r_0_1_done")
    async def r_1_route(self, received=None):
        return "r_1_then" if fields(self)["flag2"] else "r_1_else"

    @listen("r_1_then")
    async def r_1_0_run(self, received=None):
        state = fields(self)
        await asyncio.sleep(wait("r.1.0", state))
        HEAP[('shared', 'b')] = state["flag3"]

    @router("r_1_else")
    async def r_1_1_route(self, received=None):
        return "r_1_1_then" if fields(self)["flag"] else "r_1_1_else"

    @listen("r_1_1_then")
    async def r_1_1_0_enter(self, received=None):
        self.state.r_1_1_0_count = 0

    @listen("r_1_1_0_body")
    async def r_1_1_0_0_run(self, received=None):
        state = fields(self)
        await asyncio.sleep(wait("r.1.1.0.0", state))
        update(self, {"x2": len(state["text"])})

    @router(or_("r_1_1_0_enter", "r_1_1_0_0_run"))
    async def r_1_1_0_test(self, received=None):
        iterations = self.state.r_1_1_0_count
        if iterations < 2:
            self.state.r_1_1_0_count = iterations + 1
            return "r_1_1_0_body"
        return "r_1_1_0_done"

    @listen("r_1_1_else")
    async def r_1_1_1_enter(self, received=None):
        self.state.r_1_1_1_count = 0

    @listen("r_1_1_1_body")
    async def r_1_1_1_0_run(self, received=None):
        state = fields(self)
        await asyncio.sleep(wait("r.1.1.1.0", state))
        if reply("r.1.1.1.0"):
            raise Failure("r.1.1.1.0")
        update(self, {"x2": state["x2"]})

    @router(or_("r_1_1_1_enter", "r_1_1_1_0_run"))
    async def r_1_1_1_test(self, received=None):
        iterations = self.state.r_1_1_1_count
        if iterations < 3:
            self.state.r_1_1_1_count = iterations + 1
            return "r_1_1_1_body"
        return "r_1_1_1_done"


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
    checkpoint = CheckpointConfig(location=str(saved), on_events=['method_execution_finished'])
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
RESUMABLE = ['r.0.1.0.0.0.0', 'r.1.1.1.0']  # The failures that a call is resumed from.
CALLS = [{'flag': True, 'flag2': False, 'flag3': False, 'text': '\r\n', 'x': 2147483647, 'x2': 0}, {'flag': False, 'flag2': False, 'flag3': True, 'text': ' ', 'x': 70, 'x2': -97}, {'flag': False, 'flag2': False, 'flag3': True, 'text': ' ', 'x': 70, 'x2': -97}]
FIELDS = ('flag', 'flag2', 'flag3', 'text', 'x', 'x2')  # The fields of the workflow's final state.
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
EXPECTED = {'outputs': [], 'failure': [0, ['r.0.1.0.0.0.0']], 'replies': {'r.0.0.0': 1, 'r.0.1.0.0.0.0': 6, 'r.0.1.0.0.0.1.0': 3, 'r.0.1.0.0.0.1.1': 3}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
