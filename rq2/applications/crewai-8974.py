# A test case of α-Smith on crewai 1.15.28: passed.
# Expected: the workflow fails by design, as the last lines state.

import asyncio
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
from crewai.flow import HumanFeedbackProvider, human_feedback
from crewai.flow.flow import Flow, listen, start
from crewai.flow.persistence import SQLiteFlowPersistence
from crewai.flow.runtime import FlowState
from crewai.hooks import register_after_tool_call_hook, register_before_tool_call_hook
from crewai.llms.base_llm import BaseLLM
from crewai.state import SqliteProvider
from crewai.tools import tool


REPLIES = {'r.0.0.0.0.1': [2], 'r.0.0.1': [False, True, False], 'r.0.1.0.0.0': [True, True, True], 'r.0.1.0.0.1': [57], 'r.0.1.1': [88, -1], 'r.1': [{'answer': [{'call': 'c3'}, {'call': 'c2'}, {'call': 'c1'}, {'call': 'c4'}, {'call': 'c0'}], 'turns': [[{'args': {'p0': '{x}'}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't0'}, {'args': {'p0': '\r\n\r\na b hello☃null中文\u200b中文 😀\u200b{"a": 1}\x1b[0ma b{x}☃a b\x1b[0m😀\x1b[0ma\n\tb\u200b \x00a\n\tbnull{x}a b"\r\n{x}hello\x1b[0ma\n\tb\x1b[0m hello\x00a b\\é\u200bhello😀 hello\x00中文\x1b[0ma ba\n\tb\u200b😀\x1b[0m\r\na\n\tb\\a\n\tb\x00\u200b a ba\n\tb</s>☃{"a": 1}{x}\x1b[0m{"a": 1}\x00☃a\n\tb{x}中文 a b{"a": 1}\x1b[0m"\x00hello\x00"null中文 a\n\tb😀a\n\tb😀\x1b[0ma b☃  a\n\tb\r\n\r\n é {"a": 1}éa b \x1b[0m 😀"{"a": 1}a\n\tb\u200b\x00\x1b[0m☃\x00中文 \u200b a\n\tb</s>中文</s>a b中文\r\n"\x1b[0m\x00\x1b[0m{x}a b{"a": 1}a\n\tb😀中文😀a\n\tb\x00hellohelloa\n\tb\x1b[0m\x1b[0ma\n\tb\u200b😀\x00\x1b[0mhello{"a": 1}\x1b[0m\u200bhello a\n\tb "{"a": 1}\x00a\n\tba b\x00"</s>\x1b[0m😀é{"a": 1}\u200bnull\u200b\x00中文\x00\r\n nulla\n\tbhelloa ba ba b{"a": 1}\x00☃é\r\n\r\n😀\x1b[0mnull{"a": 1}😀null{x}\x00中文hellohello\x00\x1b[0m</s>\x1b[0m</s>hello\\</s>hellohello😀😀\x1b[0mnull\x1b[0ma\n\tb{x}hello\x1b[0m 中文{x}hello😀\r\n{x}中文{"a": 1}\u200b{x}中文"\r\n{x}中文\u200b\x00a b\\\r\n😀😀{x}helloa\n\tb😀\\{"a": 1}a b😀\\\x00\r\n中文\u200ba b \x00\r\na bhellohello中文a bnull中文\r\n{"a": 1}\x1b[0m\\ "中文""\r\nhello"a\n\tbnull☃a b\r\n😀\x1b[0mnull\u200b \u200b\x1b[0mnullhello</s>hello☃</s>\\é\\a b</s>中文</s>\x00{"a": 1}😀hello\x00\x00😀a\n\tb {"a": 1}\r\n \r\n\u200b{x}{"a": 1}\x1b[0ma\n\tbéé"☃a\n\tb\u200b{"a": 1}\u200b \x00null{"a": 1}</s>\x00a\n\tb☃a\n\tbhello\\\r\n{"a": 1}\\é"hello\x00\u200b中文{x}a b\x00\u200bnull\x00null a ba\n\tb \u200bé nulléhello中文</s>☃\x00\u200b\\\r\n{x}\\null☃é{"a": 1}\x00😀a b\\éa b\x1b[0ma\n\tb\u200b{x} \x00中文\x00null中文"a b\x00\x00{"a": 1}nullé\x00a\n\tbnull\x00"中文helloé😀\r\n😀a b {"a": 1}é\r\n\x00a\n\tba b{"a": 1}\r\nnull\x1b[0m☃a b中文éa b☃é a\n\tb\x1b[0m</s></s>\x00😀\\\r\n\\\x1b[0m"☃\u200b\u200b\\hello\u200b\\\u200b\u200b\\ hello中文☃helloa\n\tbhello\u200b\r\nnull\\a bhello\u200ba b\u200ba\n\tb\x1b[0m中文\r\nhello'}, 'id': 'c2', 'name': 't1'}], [{'args': {'p0': '</s>'}, 'id': 'c3', 'name': 't0'}, {'args': {'p0': '</s>'}, 'id': 'c4', 'name': 't0'}]]}, {'answer': [{'call': 'c1'}, {'field': 'flag'}, {'call': 'c2'}, {'call': 'c0'}, {'field': 'flag3'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}], [{'args': {'p0': '{x}'}, 'id': 'c1', 'name': 't1'}, {'args': {'p0': 'hello'}, 'id': 'c2', 'name': 't1'}]]}, {'answer': [{'call': 'c0'}, {'field': 'flag'}, {'field': 'flag3'}], 'turns': [[{'args': {'p0': '\x1b[0m'}, 'id': 'c0', 'name': 't0'}]]}]}  # What the environment answers each node, in order, cycling.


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
persistence = SQLiteFlowPersistence(os.path.join(DIRECTORY, "flows.db"))
HEAP = {}  # The application's store of heap cells, outside the flows.
register_before_tool_call_hook(intercept_arguments)
register_after_tool_call_hook(intercept_result)


@tool("t0")
def r_1_t0(*, p0: str='中文') -> bool:
    """Generated deterministic tool."""
    return p0 == '\x1b[0m'


@tool("t1")
def r_1_t1(*, p0: str) -> int:
    """Generated deterministic tool."""
    return len(p0)


class ProgramState(FlowState):
    f_flag: bool | None = None
    f_flag2: bool | None = None
    f_text: str | None = None
    f_x: int | None = None
    f_x2: int | None = None
    f_x3: int | None = None
    f_result: int | None = None
    f_y: int | None = None
    f_flag3: int | None = None
    f_size: str | None = None


class ProgramFlow(Flow[ProgramState]):
    max_method_calls: int = 100

    @start()
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @listen("r_begin")
    async def r_0_0_0_0_0_run(self, received=None):
        state = fields(self)
        update(self, {"result": len(state["text"])})

    @listen("r_0_0_0_0_0_run")
    @human_feedback(message="r.0.0.0.0.1", provider=Answering())
    async def r_0_0_0_0_1_ask(self, received=None):
        await asyncio.sleep(0)

    @listen("r_0_0_0_0_1_ask")
    async def r_0_0_0_0_1_run(self, received=None):
        state = fields(self)
        update(self, {"x3": int(received.feedback)})

    @listen("r_0_0_0_0_1_run")
    async def r_0_0_0_1_run(self, received=None):
        state = fields(self)
        update(self, {"y": len(state["text"])})

    @listen("r_0_0_0_1_run")
    async def r_0_0_1_run(self, received=None):
        state = fields(self)
        if reply("r.0.0.1"):
            raise Failure("r.0.0.1")
        update(self, {"y": state["y"]})

    @listen("r_0_0_1_run")
    async def r_0_1_0_0_0_run(self, received=None):
        state = fields(self)
        if reply("r.0.1.0.0.0"):
            raise Failure("r.0.1.0.0.0")
        update(self, {"x2": state["x2"]})

    @listen("r_0_1_0_0_0_run")
    @human_feedback(message="r.0.1.0.0.1", provider=Answering())
    async def r_0_1_0_0_1_ask(self, received=None):
        await asyncio.sleep(0)

    @listen("r_0_1_0_0_1_ask")
    async def r_0_1_0_0_1_run(self, received=None):
        state = fields(self)
        update(self, {"flag3": int(received.feedback)})

    @listen("r_0_1_0_0_1_run")
    async def r_0_1_0_1_run(self, received=None):
        state = fields(self)
        HEAP[('other', 'b')] = state["x3"]

    @listen("r_0_1_0_1_run")
    @human_feedback(message="r.0.1.1", provider=Answering())
    async def r_0_1_1_ask(self, received=None):
        await asyncio.sleep(0)

    @listen("r_0_1_1_ask")
    async def r_0_1_1_run(self, received=None):
        state = fields(self)
        update(self, {"flag3": int(received.feedback)})

    @listen("r_0_1_1_run")
    async def r_1_run(self, received=None):
        state = fields(self)
        script = REPLIES["r.1"][seen.get("r.1", 0) % len(REPLIES["r.1"])]
        prompt = json.dumps({"flag": state["flag"], "flag3": state["flag3"]}, ensure_ascii=False, sort_keys=True)
        text = await agent_run("agent r.1", script, prompt, [r_1_t0, r_1_t1], "forward", cache=False)
        seen["r.1"] = seen.get("r.1", 0) + 1
        update(self, {"size": text})


def call(index, value):
    """One call: a kickoff, each pause answered in the flow that CrewAI saved, each failure resumed."""
    global resumed
    resumed = 0
    saved = Path(DIRECTORY) / f"call-{index}"
    checkpoint = CheckpointConfig(location=str(saved), on_events=['method_execution_finished'], provider=SqliteProvider())
    instance = ProgramFlow(persistence=persistence, checkpoint=checkpoint)
    step = lambda: instance.kickoff(inputs={"f_" + name: item for name, item in value.items()})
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
                step = lambda: instance.kickoff(inputs={"f_" + name: item for name, item in value.items()})
            else:
                instance = ProgramFlow.fork(CheckpointConfig(restore_from=latest))
                instance.persistence, instance.checkpoint = persistence, checkpoint
                step = lambda: instance.kickoff()
            continue
        final = fields(instance)
        return {name: final[name] for name in FIELDS if name in final}


RESUMES = 1  # How often a failed call is resumed.
RESUMABLE = ['r.0.0.1', 'r.0.1.0.0.0']  # The failures that a call is resumed from.
CALLS = [{'flag': False, 'flag2': False, 'text': '"', 'x': 26, 'x2': 68, 'x3': -1}, {'flag': False, 'flag2': False, 'text': '"', 'x': 26, 'x2': 68, 'x3': -1}, {'flag': False, 'flag2': False, 'text': '"', 'x': 26, 'x2': 68, 'x3': -1}, {'flag': False, 'flag2': False, 'text': '"', 'x': 26, 'x2': 68, 'x3': -1}]
FIELDS = ('flag', 'flag2', 'text', 'x', 'x2', 'x3', 'result', 'y', 'flag3', 'size')  # The fields of the workflow's final state.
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
EXPECTED = {'outputs': [], 'failure': [0, ['r.0.1.0.0.0']], 'replies': {'r.0.0.0.0.1': 1, 'r.0.0.1': 1, 'r.0.1.0.0.0': 2}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
