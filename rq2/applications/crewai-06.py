# A test case of α-Smith on crewai 1.15.28: finding.
# Observed: agentsmith.contracts.InjectedFailure: r.1.1.0.0:user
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
from crewai.flow import HumanFeedbackPending, HumanFeedbackProvider, human_feedback
from crewai.flow.flow import Flow, listen, start
from crewai.flow.persistence import SQLiteFlowPersistence, persist
from crewai.hooks import register_after_tool_call_hook, register_before_tool_call_hook
from crewai.llms.base_llm import BaseLLM
from crewai.state import SqliteProvider
from crewai.tools import tool


REPLIES = {'r.0': [{'answer': [{'call': 'c0'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't1'}]]}, {'answer': [{'call': 'c0'}, {'field': 'flag'}, {'call': 'c1'}], 'turns': [[{'args': {'p0': 4611686018427387904}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't1'}]]}, {'answer': [{'call': 'c2'}, {'call': 'c0'}, {'call': 'c1'}, {'field': 'flag'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't1'}, {'args': {}, 'id': 'c1', 'name': 't1'}, {'args': {'p1': -9007199254740993}, 'id': 'c2', 'name': 't0'}]]}], 'r.1.0.0.0': [False, False, True], 'r.1.0.0.1': [-1, 4611686018427387904], 'r.1.1.0.0': [True, True, True], 'r.1.1.1': [43, 0]}  # What the environment answers each node, in order, cycling.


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
def r_0_t0(*, p0: int=74, p1: int=-57) -> int:
    """Generated deterministic tool."""
    return p0 - p1


@tool("t1")
def r_0_t1(*, p0: str='中文') -> str:
    """Generated deterministic tool."""
    return p0 + 'null'


class ProgramFlow(Flow):
    max_method_calls: int = 100

    @start()
    @persist(persistence)
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @listen("r_begin")
    @persist(persistence)
    async def r_0_run(self, received=None):
        state = fields(self)
        script = REPLIES["r.0"][seen.get("r.0", 0) % len(REPLIES["r.0"])]
        prompt = json.dumps({"flag": state["flag"], "x": state["x"]}, ensure_ascii=False, sort_keys=True)
        text = await agent_run("agent r.0", script, prompt, [r_0_t0, r_0_t1], "zero", cache=False)
        seen["r.0"] = seen.get("r.0", 0) + 1
        update(self, {"slot": text})

    @listen("r_0_run")
    @persist(persistence)
    async def r_1_0_0_0_run(self, received=None):
        state = fields(self)
        if reply("r.1.0.0.0"):
            raise Failure("r.1.0.0.0")
        update(self, {"x": state["x"]})

    @listen("r_1_0_0_0_run")
    @human_feedback(message="r.1.0.0.1", provider=Paused())
    @persist(persistence)
    async def r_1_0_0_1_ask(self, received=None):
        await asyncio.sleep(0)

    @listen("r_1_0_0_1_ask")
    @persist(persistence)
    async def r_1_0_0_1_run(self, received=None):
        state = fields(self)
        update(self, {"x": int(received.feedback)})

    @listen("r_1_0_0_1_run")
    @persist(persistence)
    async def r_1_1_0_0_run(self, received=None):
        state = fields(self)
        if reply("r.1.1.0.0"):
            raise Failure("r.1.1.0.0")
        update(self, {"x2": state["x2"]})

    @listen("r_1_1_0_0_run")
    @human_feedback(message="r.1.1.1", provider=Paused())
    @persist(persistence)
    async def r_1_1_1_ask(self, received=None):
        await asyncio.sleep(0)

    @listen("r_1_1_1_ask")
    @persist(persistence)
    async def r_1_1_1_run(self, received=None):
        state = fields(self)
        update(self, {"x2": int(received.feedback)})


async def call(index, value):
    """One call: a kickoff, each pause answered in the flow that CrewAI saved, each failure resumed."""
    global resumed
    resumed = 0
    saved = Path(DIRECTORY) / f"call-{index}"
    checkpoint = CheckpointConfig(location=str(saved), on_events=['method_execution_finished'], provider=SqliteProvider())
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
                instance = ProgramFlow.fork(CheckpointConfig(restore_from=latest))
                instance.persistence, instance.checkpoint = persistence, checkpoint
                step = lambda: instance.kickoff_async()
            continue
        if not isinstance(result, HumanFeedbackPending):
            final = fields(instance)
            return {name: final[name] for name in FIELDS if name in final}
        pending = result.context
        instance = ProgramFlow.from_pending(pending.flow_id, persistence, checkpoint=checkpoint)
        step = lambda answer=str(reply(pending.message)): instance.resume_async(answer)


RESUMES = 1  # How often a failed call is resumed.
RESUMABLE = ['r.1.0.0.0', 'r.1.1.0.0']  # The failures that a call is resumed from.
CALLS = [{'flag': True, 'x': 4611686018427387904, 'x2': -9007199254740993, 'x3': -9223372036854775808}, {'flag': True, 'x': 4611686018427387904, 'x2': -9007199254740993, 'x3': -9223372036854775808}]
FIELDS = ('flag', 'x', 'x2', 'x3', 'slot')  # The fields of the workflow's final state.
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
EXPECTED = {'outputs': [], 'failure': [0, ['r.1.1.0.0']], 'replies': {'r.0': 1, 'r.1.0.0.0': 1, 'r.1.0.0.1': 1, 'r.1.1.0.0': 2}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
