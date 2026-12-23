# A test case of α-Smith on crewai 1.15.28: finding.
# Observed: agentsmith.contracts.SchemaViolation: r.0.0.0.0 paused anew 2 times in a call that runs it 1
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
from crewai.flow.persistence import SQLiteFlowPersistence, persist
from crewai.hooks import register_after_tool_call_hook, register_before_tool_call_hook
from crewai.llms.base_llm import BaseLLM
from crewai.state import SqliteProvider
from crewai.tools import tool


REPLIES = {'r.0.0.0.0': [-95], 'r.1.0.0.1': [{'answer': [{'call': 'c2'}, {'call': 'c1'}, {'call': 'c0'}], 'turns': [[{'args': {'p0': 95}, 'id': 'c0', 'name': 't0'}, {'args': {'p0': 'hellonull中文éé☃a bhello\x1b[0mé\u200b{x}\x00a\n\tb\\{"a": 1}😀☃a ba b"hello\r\n\r\na\n\tb中文é\x00{"a": 1} \u200bnullnull中文\r\nhello\\\u200b a\n\tb\r\nhello☃ ☃中文</s>" a b ☃\u200b☃\x00☃☃a\n\tba\n\tb\x1b[0m\x00☃\\\r\na\n\tbé😀\x00a\n\tb 中文\r\n\x00\\\u200bnull\\a b{x}\x1b[0m\u200b</s>'}, 'id': 'c1', 'name': 't1'}, {'args': {'p0': 'a\n\tb', 'p1': '\x00'}, 'id': 'c2', 'name': 't1'}]]}, {'answer': [], 'turns': []}]}  # What the environment answers each node, in order, cycling.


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


@tool("tool_r_1_0_0_0")
def tool_r_1_0_0_0(*, p0: int) -> str:
    """Generated deterministic tool."""
    return str(p0)


@tool("t0")
def r_1_0_0_1_t0(*, p0: int) -> int:
    """Generated deterministic tool."""
    return p0 + -3


@tool("t1")
def r_1_0_0_1_t1(*, p0: str, p1: str='☃') -> str:
    """Generated deterministic tool."""
    return p0 + p1


@persist(persistence)
class ProgramFlow(Flow):
    max_method_calls: int = 100

    @start()
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @listen("r_begin")
    @human_feedback(message="r.0.0.0.0", provider=Answering())
    async def r_0_0_0_0_ask(self, received=None):
        await asyncio.sleep(0)

    @listen("r_0_0_0_0_ask")
    async def r_0_0_0_0_run(self, received=None):
        state = fields(self)
        update(self, {"size": int(received.feedback)})

    @listen("r_0_0_0_0_run")
    async def r_0_0_0_1_0_run(self, received=None):
        state = fields(self)
        HEAP[('other', 'b')] = state["size"]

    @listen("r_0_0_0_1_0_run")
    async def r_0_0_0_1_1_run(self, received=None):
        state = fields(self)
        HEAP[('shared', 'a')] = state["size"]

    @listen("r_0_0_0_1_1_run")
    async def r_0_0_1_0_run(self, received=None):
        state = fields(self)
        if state["flag"]:
            raise Failure("r.0.0.1.0")
        update(self, {"x": state["x"]})

    @listen("r_0_0_1_0_run")
    async def r_0_0_1_1_run(self, received=None):
        state = fields(self)
        update(self, {"y": len(state["text2"])})

    @listen("r_0_0_1_1_run")
    async def r_0_1_0_run(self, received=None):
        state = fields(self)
        update(self, {"flag3": len(state["text2"])})

    @listen("r_0_1_0_run")
    async def r_0_1_1_run(self, received=None):
        state = fields(self)
        update(self, {"x": state["x"] + -3})

    @listen("r_0_1_1_run")
    async def r_1_0_0_0_run(self, received=None):
        state = fields(self)
        update(self, {"slot": tool_r_1_0_0_0.run(p0=state["x"])})

    @listen("r_1_0_0_0_run")
    async def r_1_0_0_1_run(self, received=None):
        state = fields(self)
        script = REPLIES["r.1.0.0.1"][seen.get("r.1.0.0.1", 0) % len(REPLIES["r.1.0.0.1"])]
        prompt = json.dumps({"flag": state["flag"], "flag3": state["flag3"]}, ensure_ascii=False, sort_keys=True)
        text = await agent_run("agent r.1.0.0.1", script, prompt, [r_1_0_0_1_t0, r_1_0_0_1_t1], "zero", cache=False)
        seen["r.1.0.0.1"] = seen.get("r.1.0.0.1", 0) + 1
        update(self, {"text": text})

    @listen("r_1_0_0_1_run")
    async def r_1_0_1_run(self, received=None):
        state = fields(self)
        update(self, {"x2": len(state["text2"])})

    @listen("r_1_0_1_run")
    async def r_1_1_run(self, received=None):
        state = fields(self)
        if state["flag"]:
            raise Failure("r.1.1")
        update(self, {"x2": state["x2"]})


async def call(index, value):
    """One call: a kickoff, each pause answered in the flow that CrewAI saved, each failure resumed."""
    global resumed
    resumed = 0
    saved = Path(DIRECTORY) / f"call-{index}"
    checkpoint = CheckpointConfig(location=str(saved), on_events=['flow_created', 'flow_started', 'flow_finished', 'flow_paused', 'method_execution_started', 'method_execution_finished', 'method_execution_failed', 'method_execution_paused', 'human_feedback_requested', 'human_feedback_received', 'flow_input_requested', 'flow_input_received'])
    instance = ProgramFlow(persistence=persistence, checkpoint=checkpoint)
    step = lambda: instance.kickoff_async(inputs={"f_" + name: item for name, item in value.items()})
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
                step = lambda: instance.kickoff_async(inputs={"f_" + name: item for name, item in value.items()})
            else:
                instance = ProgramFlow.from_checkpoint(CheckpointConfig(restore_from=latest))
                instance.persistence, instance.checkpoint = persistence, checkpoint
                step = lambda: instance.kickoff_async()
            continue
        final = fields(instance)
        return {name: final[name] for name in FIELDS if name in final}


RESUMES = 1  # How often a failed call is resumed.
RESUMABLE = ['r.0.0.1.0', 'r.1.1']  # The failures that a call is resumed from.
CALLS = [{'flag': False, 'text': '\x00hello</s>\r\nnull\x00☃中文  \r\nnull{"a": 1}hello\x1b[0m\x00☃a\n\tbhelloa b😀é{x}a b{x}</s>\u200b\x00a b\\\\a\n\tba b中文\\\x00\x00 \r\n\x00éa b😀</s>a\n\tb\x1b[0m中文a b😀a\n\tba\n\tba\n\tb"a\n\tb\x1b[0m\r\n"\x00a b"{"a": 1}{x}"a b\r\nhello😀 null😀中文{"a": 1}a b☃a bhello{"a": 1}\x00\u200ba\n\tb\x00a bnull</s></s>{"a": 1}\u200b😀a b中文</s> {"a": 1}{x} \x00\x1b[0m\u200b null a b😀hello\x1b[0m\r\na b{x}"é☃😀a\n\tb☃\u200b\\{"a": 1}😀\\a b"\u200b\x1b[0m\x1b[0m\\中文\x1b[0ma b</s>{"a": 1}{x}\x1b[0m\r\n😀"é☃a\n\tb😀a b中文\r\né中文éhello\x1b[0m\x00null\r\nhellohelloé\x00中文\r\na\n\tb☃a\n\tb中文\\中文a b\x1b[0ma b中文😀{x}中文 \x00a\n\tb😀 a bé\x00 \x00😀a b{x}hello{"a": 1}{x} hello中文a b☃a bééhelloa b\r\nhello\x1b[0m\u200b{"a": 1}☃a b\r\n{x}中文hello\r\na\n\tb\x00"\x1b[0mnull \u200b\x00hello\x00😀\u200b\r\n  \r\nhellohello\u200b\x00\u200b😀\r\na bé\x1b[0m\u200b\r\n\u200b\x00"\x1b[0m\r\na\n\tba ba bnull中文\x1b[0ma\n\tba b\r\nnullhello☃', 'text2': '中文', 'x': 0, 'x2': 63, 'x3': -2}, {'flag': False, 'text': '\x00hello</s>\r\nnull\x00☃中文  \r\nnull{"a": 1}hello\x1b[0m\x00☃a\n\tbhelloa b😀é{x}a b{x}</s>\u200b\x00a b\\\\a\n\tba b中文\\\x00\x00 \r\n\x00éa b😀</s>a\n\tb\x1b[0m中文a b😀a\n\tba\n\tba\n\tb"a\n\tb\x1b[0m\r\n"\x00a b"{"a": 1}{x}"a b\r\nhello😀 null😀中文{"a": 1}a b☃a bhello{"a": 1}\x00\u200ba\n\tb\x00a bnull</s></s>{"a": 1}\u200b😀a b中文</s> {"a": 1}{x} \x00\x1b[0m\u200b null a b😀hello\x1b[0m\r\na b{x}"é☃😀a\n\tb☃\u200b\\{"a": 1}😀\\a b"\u200b\x1b[0m\x1b[0m\\中文\x1b[0ma b</s>{"a": 1}{x}\x1b[0m\r\n😀"é☃a\n\tb😀a b中文\r\né中文éhello\x1b[0m\x00null\r\nhellohelloé\x00中文\r\na\n\tb☃a\n\tb中文\\中文a b\x1b[0ma b中文😀{x}中文 \x00a\n\tb😀 a bé\x00 \x00😀a b{x}hello{"a": 1}{x} hello中文a b☃a bééhelloa b\r\nhello\x1b[0m\u200b{"a": 1}☃a b\r\n{x}中文hello\r\na\n\tb\x00"\x1b[0mnull \u200b\x00hello\x00😀\u200b\r\n  \r\nhellohello\u200b\x00\u200b😀\r\na bé\x1b[0m\u200b\r\n\u200b\x00"\x1b[0m\r\na\n\tba ba bnull中文\x1b[0ma\n\tba b\r\nnullhello☃', 'text2': '中文', 'x': 0, 'x2': 63, 'x3': -2}, {'flag': True, 'text': '</s>', 'text2': '\r\n"中文\x00 a\n\tb\r\n \u200b中文\\😀中文null{x}nullhello</s> hello</s>\\helloa\n\tb\x00\u200bé\r\n\x1b[0m😀\r\n\x1b[0m\\中文\r\na ba b\x00hello中文helloa\n\tbhellohello\r\nhelloa\n\tba\n\tba b"\x1b[0m{"a": 1}é\x1b[0m\x1b[0m\x1b[0m☃😀\\é😀😀a bhello\x1b[0m{"a": 1}\x00{"a": 1}a b</s>hellohello\u200b\u200b{x}</s>a b \u200b😀null😀\x00{x}\x1b[0m \\中文a\n\tb "a\n\tb</s>a b\x1b[0m{"a": 1}\r\n☃a\n\tbhello\r\n{x}{x} \u200b"éa\n\tb\x1b[0méhellohello\x00{"a": 1}\\{x}\x1b[0mhello</s>☃\u200béa b\\😀a\n\tb☃😀\u200b\r\n</s>"null\x1b[0m\\\x00 a\n\tbé{x}☃😀😀中文é\\a b null☃"hello</s>éa b{x}中文hello{x}\x1b[0m😀😀é\r\n{x}😀\\\x1b[0m \x00\x1b[0m\r\n a b☃ \u200b\r\n中文" a\n\tb helloa b</s>中文\u200b\x1b[0m☃\x00中文 nulla\n\tba b{x}a\n\tb\r\nhello{"a": 1}a b\x00☃\r\na\n\tb \r\nhelloa\n\tb😀\\énull"null\\"\r\n\u200b😀\\{x}\\\x00hello</s>a\n\tba b\x1b[0m \\éhellohelloa ba ba b☃\r\n中文 \x1b[0m\x00😀中文nulla\n\tb中文"{"a": 1}a b"\x00null\u200b\x00a\n\tb a\n\tba\n\tb{x}</s>\u200b {x}a b\x1b[0m\r\n{"a": 1}hello☃a ba\n\tba\n\tbé</s>中文\x00\\" \x00☃</s> \x00\x1b[0mnullé\\hellohello\\hello"中文☃é\x00hello\x1b[0m\x1b[0m"é\x00hello\u200b</s>hello😀中文\u200b\x00\x1b[0mnulla\n\tbé{"a": 1}"\\😀\x1b[0ma\n\tb\r\n😀null</s>\r\na\n\tb\r\né☃éa b 中文\x1b[0m"\u200b😀a\n\tba\n\tb\x1b[0m \r\n{x} \r\na\n\tb\x1b[0m\x00\u200ba bnull\x1b[0m{"a": 1} 😀中文\x1b[0m\x00\x00\x1b[0m😀a\n\tba b\r\n</s>😀"nulla b a b\u200b\x00a\n\tb', 'x': -9007199254740993, 'x2': 0, 'x3': 100}]
FIELDS = ('flag', 'text', 'text2', 'x', 'x2', 'x3', 'size', 'y', 'flag3', 'slot')  # The fields of the workflow's final state.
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
EXPECTED = {'outputs': [{'flag': False, 'text': '["", "", 0]', 'text2': '中文', 'x': -3, 'x2': 2, 'x3': -2, 'size': -95, 'y': 2, 'flag3': 2, 'slot': '-3'}, {'flag': False, 'text': '[]', 'text2': '中文', 'x': -3, 'x2': 2, 'x3': -2, 'size': -95, 'y': 2, 'flag3': 2, 'slot': '-3'}], 'failure': [2, ['r.0.0.1.0']], 'replies': {'r.0.0.0.0': 3, 'r.1.0.0.1': 2}, 'heap': [[['other', 'b'], -95], [['shared', 'a'], -95]]}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
