# A test case of α-Smith on crewai 1.15.28: finding.
# Observed: the run ends as ok, and differs from the expected one below.

import asyncio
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
from crewai.flow.flow import Flow, and_, listen, or_, router, start
from crewai.flow.flow_config import flow_config
from crewai.flow.persistence import SQLiteFlowPersistence
from crewai.hooks import register_after_tool_call_hook, register_before_tool_call_hook
from crewai.llms.base_llm import BaseLLM
from crewai.tools import tool


REPLIES = {'r.0.0.1': [{'answer': [{'field': 'flag2'}], 'turns': []}, {'answer': [{'call': 'c0'}, {'call': 'c1'}, {'field': 'x2'}, {'field': 'flag2'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}, {'args': {'p0': 63}, 'id': 'c1', 'name': 't0'}]]}], 'r.0.1': [{'answer': [{'field': 'result'}, {'field': 'result'}, {'call': 'c0'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't1'}]]}, {'answer': [{'field': 'flag2'}], 'turns': []}], 'r.1.0.0.0.0': [38, 0], 'r.1.0.0.1.0': [False], 'r.1.0.0.1.1': [-2], 'r.1.0.1.0': [True, True], 'r.1.0.1.1': [False, False], 'r.1.1.1': [True, True, True]}  # What the environment answers each node, in order, cycling.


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


class Asking:
    """The application's input provider for `Flow.ask`, which answers at once with the next reply of the node that
    the question names."""

    def request_input(self, message, flow, metadata=None):
        return str(reply(message))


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
flow_config.input_provider = Asking()


@tool("t0")
def r_0_0_1_t0(*, p0: int=-9223372036854775808) -> int:
    """Generated deterministic tool."""
    return p0 + p0


@tool("t1")
def r_0_0_1_t1(*, p0: str='a\n\tb', p1: str='a b') -> bool:
    """Generated deterministic tool."""
    return p0 == p1


@tool("t0")
def r_0_1_t0(*, p0: str='{x}{"a": 1}hello {"a": 1}hellohello\r\né\x00</s>{"a": 1}a\n\tb\r\na bhello\u200ba\n\tb \u200b \r\n😀\u200b\r\n{"a": 1} a\n\tbé\x00</s> \x00\\\x1b[0mhelloa b</s>\x1b[0mnullénullhelloéa b\r\n\x00中文\x00a b null\x1b[0m{"a": 1}\u200b</s>é\u200b\u200b{"a": 1}null\x00😀\u200b\x00 😀"null中文hello😀☃nullé\x00éa\n\tbé" {x}a\n\tbé\\a b\x00a b\u200b\x1b[0mnulla b\\helloa\n\tb\u200bnullhello{x}hello\x1b[0m\x00é😀é\x1b[0m\r\n\r\nénullé{"a": 1}a b a\n\tb中文\r\né \u200bnulla\n\tb{x}hellonullnull☃\x1b[0mnullhello\x00a b\\😀\x00😀\\\x00中文a b{x}a\n\tb </s>\u200bhello\r\nnulla b😀☃中文\x00\u200ba ba\n\tba\n\tb☃\u200b hello{"a": 1}a b\x00{x}{"a": 1}{x}"a bénull"</s>😀 \x00</s>\x1b[0m中文a b☃\r\n\r\na b\u200bhelloa b\x00éa b</s>\x00😀\x1b[0m\r\néa b é\x1b[0mhello\x00\x1b[0m\x00☃éé\x1b[0m{x}{x}\\\u200b\\\r\n{"a": 1}hello\x1b[0m\x00"\x1b[0m中文\r\n{"a": 1}\u200b\\ 中文\u200b \u200bnull\x00\x00{x}a\n\tb\x00☃éa b中文hello\x1b[0m\r\na\n\tb\r\n{"a": 1}null☃\\\u200bé\r\na b"a\n\tbhello\\a b\x1b[0m\u200b😀😀{"a": 1}a\n\tb\u200bnull</s></s>a ba\n\tb\r\na\n\tb\x1b[0m{x}\r\n\x1b[0m{x}😀\\{x}\\\x00\u200b\x1b[0m\\ 中文😀a bhello{x}{"a": 1}☃nulla\n\tb☃hello</s>{x}☃ 中文hello\x00\x00hello{"a": 1}\r\na b\\{"a": 1}中文a\n\tb\\{"a": 1}</s>"a b{"a": 1}{"a": 1}"é{x}') -> bool:
    """Generated deterministic tool."""
    return p0 == p0


@tool("t1")
def r_0_1_t1() -> int:
    """Generated deterministic tool."""
    return 3 + 9007199254740993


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
        answer = self.ask("r.1.0.0.0.0")
        update(self, {"x2": int(answer)})


class Flow_r_1_0_0_1_0(Flow):
    max_method_calls: int = 100

    @start()
    @blocking
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @listen("r_begin")
    @blocking
    async def r_1_0_0_1_0_run(self, received=None):
        state = fields(self)
        if reply("r.1.0.0.1.0"):
            raise Failure("r.1.0.0.1.0")
        update(self, {"x3": state["x3"]})


class Flow_r_1_0_1_0(Flow):
    max_method_calls: int = 100

    @start()
    @blocking
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @listen("r_begin")
    @blocking
    async def r_1_0_1_0_run(self, received=None):
        state = fields(self)
        if reply("r.1.0.1.0"):
            raise Failure("r.1.0.1.0")
        update(self, {"x": state["x"]})


class Flow_r_1_1_0(Flow):
    max_method_calls: int = 100

    @start()
    @blocking
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @listen("r_begin")
    @blocking
    async def r_1_1_0_run(self, received=None):
        state = fields(self)
        update(self, {"x2": state["x2"] + -3})


class ProgramFlow(Flow):
    max_method_calls: int = 100

    @start()
    @blocking
    async def r_begin(self, received=None):
        await asyncio.sleep(0)

    @listen("r_begin")
    @blocking
    async def r_0_0_0_run(self, received=None):
        state = fields(self)
        update(self, {"x3": 0})

    @listen("r_begin")
    @blocking
    async def r_0_0_1_run(self, received=None):
        state = fields(self)
        script = REPLIES["r.0.0.1"][seen.get("r.0.0.1", 0) % len(REPLIES["r.0.0.1"])]
        prompt = json.dumps({"flag2": state["flag2"], "x2": state["x2"]}, ensure_ascii=False, sort_keys=True)
        text = await agent_run("agent r.0.0.1", script, prompt, [r_0_0_1_t0, r_0_0_1_t1], "none")
        seen["r.0.0.1"] = seen.get("r.0.0.1", 0) + 1
        update(self, {"result": text})

    @listen(and_("r_0_0_0_run", "r_0_0_1_run"))
    @blocking
    async def r_0_1_run(self, received=None):
        state = fields(self)
        script = REPLIES["r.0.1"][seen.get("r.0.1", 0) % len(REPLIES["r.0.1"])]
        prompt = json.dumps({"flag2": state["flag2"], "result": state["result"]}, ensure_ascii=False, sort_keys=True)
        text = await agent_run("agent r.0.1", script, prompt, [r_0_1_t0, r_0_1_t1], "shift_int")
        seen["r.0.1"] = seen.get("r.0.1", 0) + 1
        update(self, {"result": text})

    @router("r_0_1_run")
    @blocking
    async def r_1_0_0_0_try(self, received=None):
        try:
            final = await nested(Flow_r_1_0_0_0_0, fields(self), threaded=True)
        except Failure:
            return "r_1_0_0_0_caught"
        update(self, {key: value for key, value in final.items() if key in ('x2',)})
        return "r_1_0_0_0_ok"

    @listen("r_1_0_0_0_caught")
    @blocking
    async def r_1_0_0_0_1_run(self, received=None):
        state = fields(self)
        update(self, {"x2": 0})

    @router("r_0_1_run")
    @blocking
    async def r_1_0_0_1_try(self, received=None):
        try:
            final = await nested(Flow_r_1_0_0_1_0, fields(self), threaded=True)
        except Failure:
            return "r_1_0_0_1_caught"
        update(self, {key: value for key, value in final.items() if key in ('x3', 'x')})
        return "r_1_0_0_1_ok"

    @listen("r_1_0_0_1_caught")
    @blocking
    async def r_1_0_0_1_1_run(self, received=None):
        state = fields(self)
        answer = self.ask("r.1.0.0.1.1")
        update(self, {"x": int(answer)})

    @router(and_(or_("r_1_0_0_0_ok", "r_1_0_0_0_1_run"), or_("r_1_0_0_1_ok", "r_1_0_0_1_1_run")))
    @blocking
    async def r_1_0_1_try(self, received=None):
        try:
            final = await nested(Flow_r_1_0_1_0, fields(self), threaded=True)
        except Failure:
            return "r_1_0_1_caught"
        update(self, {key: value for key, value in final.items() if key in ('x',)})
        return "r_1_0_1_ok"

    @listen("r_1_0_1_caught")
    @blocking
    async def r_1_0_1_1_run(self, received=None):
        state = fields(self)
        if reply("r.1.0.1.1"):
            raise Failure("r.1.0.1.1")
        update(self, {"x": state["x"]})

    @router(or_("r_1_0_1_ok", "r_1_0_1_1_run"))
    @blocking
    async def r_1_1_try(self, received=None):
        try:
            final = await nested(Flow_r_1_1_0, fields(self), threaded=True)
        except Failure:
            return "r_1_1_caught"
        update(self, {key: value for key, value in final.items() if key in ('x2', 'x3')})
        return "r_1_1_ok"

    @listen("r_1_1_caught")
    @blocking
    async def r_1_1_1_run(self, received=None):
        state = fields(self)
        if reply("r.1.1.1"):
            raise Failure("r.1.1.1")
        update(self, {"x3": state["x3"]})


async def call(index, value):
    """One call: a kickoff of a new flow."""
    instance = ProgramFlow(persistence=persistence)
    await instance.kickoff_async(inputs={"f_" + name: item for name, item in value.items()})
    final = fields(instance)
    return {name: final[name] for name in FIELDS if name in final}


CALLS = [{'flag': False, 'flag2': False, 'x': -1, 'x2': 9223372036854775807, 'x3': 42}]
FIELDS = ('flag', 'flag2', 'x', 'x2', 'x3', 'result')  # The fields of the workflow's final state.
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
EXPECTED = {'outputs': [{'flag': False, 'flag2': False, 'x': -1, 'x2': 35, 'x3': 0, 'result': '["[false]", "[false]", 9007199254740996]'}], 'failure': None, 'replies': {'r.0.0.1': 1, 'r.0.1': 1, 'r.1.0.0.0.0': 1, 'r.1.0.0.1.0': 1, 'r.1.0.1.0': 1, 'r.1.0.1.1': 1}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
