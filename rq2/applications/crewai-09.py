# A test case of α-Smith on crewai 1.15.28: passed.

import asyncio
import hashlib
import json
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
from crewai.flow.flow import Flow, listen, start
from crewai.flow.persistence import SQLiteFlowPersistence
from crewai.hooks import register_after_tool_call_hook, register_before_tool_call_hook
from crewai.llms.base_llm import BaseLLM
from crewai.tools import tool


REPLIES = {'r.0.0.0': [{'answer': [{'call': 'c1'}, {'call': 'c3'}, {'call': 'c2'}, {'field': 'flag'}, {'call': 'c0'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't0'}, {'args': {}, 'id': 'c2', 'name': 't0'}], [{'args': {}, 'id': 'c3', 'name': 't0'}]]}, {'answer': [], 'turns': []}, {'answer': [{'field': 'flag'}, {'field': 'flag2'}], 'turns': []}], 'r.0.0.1': [{'answer': [{'field': 'x'}], 'turns': []}, {'answer': [{'call': 'c1'}, {'call': 'c0'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}], [{'args': {'p0': -64}, 'id': 'c1', 'name': 't1'}]]}, {'answer': [{'field': 'x'}], 'turns': []}], 'r.0.1.1': [{'answer': [{'field': 'flag2'}, {'field': 'flag'}], 'turns': []}, {'answer': [{'field': 'flag'}, {'field': 'flag'}, {'call': 'c0'}], 'turns': [[{'args': {'p0': 'null'}, 'id': 'c0', 'name': 't1'}]]}, {'answer': [{'field': 'flag'}], 'turns': []}]}  # What the environment answers each node, in order, cycling.


seen: dict = {}  # The replies each node consumed.


class Failure(Exception):
    """A failure that the workflow raises by design, named after the node that raises it."""


class ToolFailure(Exception):
    """A tool that fails on its arguments; the agent loop answers it to the model as an error result."""


def failed():
    raise ToolFailure()


SEED = '975a3b39630707f4'  # Fixes the waits of this application's schedule.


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
persistence = SQLiteFlowPersistence(os.path.join(DIRECTORY, "flows.db"))
register_before_tool_call_hook(intercept_arguments)
register_after_tool_call_hook(intercept_result)


@tool("t0")
def r_0_0_0_t0() -> bool:
    """Generated deterministic tool."""
    return not True


@tool("t1")
def r_0_0_0_t1() -> int:
    """Generated deterministic tool."""
    return failed() if -2147483648 < 0 else -2147483648


@tool("t0")
def r_0_0_1_t0(*, p0: str=' ') -> bool:
    """Generated deterministic tool."""
    return 'a b中文</s>\u200ba b{x}é\x1b[0m😀\r\n\u200ba\n\tb\x00</s>\x00</s>a\n\tb{"a": 1}\x1b[0mnull😀\x00é \r\n{"a": 1}éa\n\tbhellonulla b\r\néhelloé☃ \x00\x1b[0m{"a": 1}\x00null\x00\x00\x1b[0m\\\x00中文nullé\x00\x1b[0m\u200b\x1b[0m\\a\n\tbé ☃"\u200b{"a": 1}null</s>"a b☃a b 中文hello\u200b中文{"a": 1}{x}</s>hello\r\n\u200b\x1b[0m" \r\na\n\tb{"a": 1}{"a": 1}é\r\na\n\tb é\u200b\\ {"a": 1}é </s>\u200b\x00\r\n中文\u200ba\n\tb\u200ba\n\tba\n\tb😀{"a": 1}\x00\x00\x1b[0m中文☃{x}\u200b</s>a b😀a\n\tbhello中文</s>a bé☃{x}hello\r\n☃" \u200b\r\n {"a": 1}hello中文☃ nulla b {"a": 1} "null</s>\\\x00😀\x1b[0m\x00\u200b  \\☃😀\\\x1b[0mhello\x1b[0m\x1b[0ma\n\tb\u200ba b☃\x1b[0mnull中文\u200bhello{"a": 1}😀"a b\x00"☃{"a": 1}\x00{x}😀\\\x00hello\r\n😀 \r\n \u200ba bhelloa\n\tb{"a": 1}\x00{x}a\n\tb中文\r\na b\x00{x}null\x00hello☃null"a b\\éa b{x}éhello{"a": 1}null☃{"a": 1} a bé\x1b[0m 😀</s>{"a": 1}hello "a\n\tb😀 \\éa b\\ a b中文{"a": 1}{"a": 1}\x1b[0m\x00</s>é{"a": 1}</s>中文a\n\tba\n\tbnullé{"a": 1}\x00helloa b{"a": 1}中文\x1b[0m\x00\x00nulla b\r\né \x00\x00{"a": 1}{x}é{x}"a\n\tba b\\☃a b</s></s>\r\n\x1b[0ma b☃\r\n{"a": 1}\u200b\x00a\n\tb" a b a\n\tb😀\x00\u200b中文中文hellohelloa\n\tbnull\x00helloa b中文😀</s>a b\x1b[0m{"a": 1}null 中文\x1b[0m中文\u200b{x} ☃中文😀\\☃"\x1b[0mé helloa\n\tb\\\\☃😀😀\u200ba\n\tbnullhello{"a": 1}a\n\tb\x00☃ éa\n\tbé\\a\n\tb\x00☃😀hello\x00😀</s>\r\n\u200b😀</s>😀\r\na b☃😀\r\n😀\r\n {"a": 1}null\r\n a\n\tbhellohello\x1b[0ma\n\tb {x}a\n\tb{x}helloé é😀null</s>中文{x}☃</s>hello\\\x1b[0ma b\r\n☃{x}helloa\n\tb\x1b[0méé\x00\x1b[0mhelloa b{"a": 1}{x}\\a b \x1b[0m☃\x00a\n\tb\x00é hello\x1b[0m☃éénull\r\né\u200b {x}中文\x00 </s>中文a b"\r\n{x}hello</s>a béhelloa\n\tbnull{x}é hello\x00a b\x00😀' == p0


@tool("t1")
def r_0_0_1_t1(*, p0: int=3) -> bool:
    """Generated deterministic tool."""
    return -9007199254740993 < p0


@tool("tool_r_0_1_0")
def tool_r_0_1_0(*, p0: int) -> int:
    """Generated deterministic tool."""
    return p0 + -2


@tool("t0")
def r_0_1_1_t0(*, p0: bool=False) -> bool:
    """Generated deterministic tool."""
    return True == p0


@tool("t1")
def r_0_1_1_t1(*, p0: str) -> bool:
    """Generated deterministic tool."""
    return p0 == '😀'


class Flow_r_0(Flow):
    max_method_calls: int = 100

    @start()
    @blocking
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @listen("r_begin")
    @blocking
    async def r_0_0_0_run(self, received=None):
        state = fields(self)
        await asyncio.sleep(wait("r.0.0.0", state))
        script = REPLIES["r.0.0.0"][seen.get("r.0.0.0", 0) % len(REPLIES["r.0.0.0"])]
        prompt = json.dumps({"flag": state["flag"], "flag2": state["flag2"]}, ensure_ascii=False, sort_keys=True)
        text = await agent_run("agent r.0.0.0", script, prompt, [r_0_0_0_t0, r_0_0_0_t1], "forward")
        seen["r.0.0.0"] = seen.get("r.0.0.0", 0) + 1
        update(self, {"slot": text})

    @listen("r_begin")
    @blocking
    async def r_0_0_1_run(self, received=None):
        state = fields(self)
        await asyncio.sleep(wait("r.0.0.1", state))
        script = REPLIES["r.0.0.1"][seen.get("r.0.0.1", 0) % len(REPLIES["r.0.0.1"])]
        prompt = json.dumps({"x": state["x"], "x2": state["x2"]}, ensure_ascii=False, sort_keys=True)
        text = await agent_run("agent r.0.0.1", script, prompt, [r_0_0_1_t0, r_0_0_1_t1], "zero")
        seen["r.0.0.1"] = seen.get("r.0.0.1", 0) + 1
        update(self, {"size": text})

    @listen("r_begin")
    @blocking
    async def r_0_1_0_run(self, received=None):
        state = fields(self)
        await asyncio.sleep(wait("r.0.1.0", state))
        update(self, {"flag3": tool_r_0_1_0.run(p0=-1)})

    @listen("r_begin")
    @blocking
    async def r_0_1_1_run(self, received=None):
        state = fields(self)
        await asyncio.sleep(wait("r.0.1.1", state))
        script = REPLIES["r.0.1.1"][seen.get("r.0.1.1", 0) % len(REPLIES["r.0.1.1"])]
        prompt = json.dumps({"flag": state["flag"], "flag2": state["flag2"]}, ensure_ascii=False, sort_keys=True)
        text = await agent_run("agent r.0.1.1", script, prompt, [r_0_1_1_t0, r_0_1_1_t1], "none")
        seen["r.0.1.1"] = seen.get("r.0.1.1", 0) + 1
        update(self, {"text2": text})


class ProgramFlow(Flow):
    max_method_calls: int = 100

    @start()
    @blocking
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @listen("r_begin")
    @blocking
    async def r_run(self, received=None):
        final = await nested(Flow_r_0, fields(self), threaded=True)
        update(self, {key: value for key, value in final.items() if key in ('slot', 'size', 'flag3', 'text2')})


async def call(index, value):
    """One call: a kickoff of a new flow."""
    instance = ProgramFlow(persistence=persistence)
    await instance.kickoff_async(inputs={"f_" + name: item for name, item in value.items()})
    final = fields(instance)
    return {name: final[name] for name in FIELDS if name in final}


CALLS = [{'flag': True, 'flag2': True, 'x': 4611686018427387904, 'x2': -9007199254740993, 'x3': -2147483648}, {'flag': True, 'flag2': True, 'x': 4611686018427387904, 'x2': -9007199254740993, 'x3': -2147483648}, {'flag': True, 'flag2': True, 'x': -9223372036854775808, 'x2': -24, 'x3': 3}]
FIELDS = ('flag', 'flag2', 'x', 'x2', 'x3', 'slot', 'size', 'flag3', 'text2')  # The fields of the workflow's final state.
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
EXPECTED = {'outputs': [{'flag': True, 'flag2': True, 'x': 4611686018427387904, 'x2': -9007199254740993, 'x3': -2147483648, 'slot': '[false, false, false, true, false]', 'size': '[4611686018427387904]', 'flag3': -3, 'text2': '[true, true]'}, {'flag': True, 'flag2': True, 'x': 4611686018427387904, 'x2': -9007199254740993, 'x3': -2147483648, 'slot': '[]', 'size': '[false, false]', 'flag3': -3, 'text2': '[true, true, false]'}, {'flag': True, 'flag2': True, 'x': -9223372036854775808, 'x2': -24, 'x3': 3, 'slot': '[true, true]', 'size': '[-9223372036854775808]', 'flag3': -3, 'text2': '[true]'}], 'failure': None, 'replies': {'r.0.0.0': 3, 'r.0.0.1': 3, 'r.0.1.1': 3}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
