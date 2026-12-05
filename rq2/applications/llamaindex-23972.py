# A test case of α-Smith on llamaindex 2.26.1: crash.
# Observed: builtins.AttributeError: 'DictState' object has no attribute 'cells'

import asyncio
import functools
import json
from typing import Any

from llama_index.core.agent.workflow import AgentWorkflow, FunctionAgent, ReActAgent
from llama_index.core.base.llms.types import ToolCallBlock
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.llms.mock import MockFunctionCallingLLM
from llama_index.core.tools import FunctionTool
from pydantic import Field
from workflows import Context, Workflow, step
from workflows.context.state_store import DictState
from workflows.events import Event, StartEvent, StopEvent


REPLIES = {'r.0.0.1.0.0': [{'answer': [{'call': 'c2'}, {'call': 'c1'}, {'call': 'c0'}], 'turns': [[{'args': {'p0': '中文'}, 'id': 'c0', 'name': 't0'}, {'args': {'p0': 2147483647}, 'id': 'c1', 'name': 't1'}], [{'args': {}, 'id': 'c2', 'name': 't1'}]]}]}  # What the environment answers each node, in order, cycling.


seen: dict = {}  # The replies each node consumed.


class Failure(Exception):
    """A failure that the workflow raises by design, named after the node that raises it."""


def reply(uid):
    """A node's next reply: its k-th interaction with the environment gets its k-th reply."""
    seen[uid] = seen.get(uid, 0) + 1
    return REPLIES[uid][(seen[uid] - 1) % len(REPLIES[uid])]


class State(Event):
    """What the steps pass on: the state, and the frames of the loops, maps, fan-outs and recoveries around the
    step (an iteration's count, an instance's position, an activation's identity, the state a recovery began with)."""
    state: dict
    frames: list


class Begin(StartEvent):
    """A start event that declares the state it carries."""
    state: dict[str, Any]


class End(StopEvent):
    """A stop event that declares the state it carries; a run that stops with it returns the event itself."""
    state: dict[str, Any]


class DictHeap(DictState):
    """A typed run state that is also a DictState: the cells in a declared field, other keys dynamic ones."""
    cells: dict[str, Any] = Field(default_factory=dict)


TYPED = {int: lambda text: int(text) if text else None, bool: "True".__eq__, str: str}  # A tool message, typed again.


async def cumulative(turn):
    """A turn streamed as cumulative messages, as LlamaIndex's mock LLM streams: the text per character, or each
    call's JSON arguments per character after the calls before it."""
    if isinstance(turn, str):
        text = ""
        for piece in list(turn) or [""]:
            text += piece
            yield ChatMessage(role=MessageRole.ASSISTANT, content=text)
        return
    done = []
    for call in turn:
        text = ""
        for piece in json.dumps(call["args"], ensure_ascii=False):
            text += piece
            yield ChatMessage(role=MessageRole.ASSISTANT, blocks=[*done, ToolCallBlock(
                tool_call_id=call["id"], tool_name=call["name"], tool_kwargs=text)])
        done.append(ToolCallBlock(tool_call_id=call["id"], tool_name=call["name"], tool_kwargs=text))


def answered(script, prompt, results):
    """A scripted answer: it cites the results of the calls (a failed call has none) and fields of the prompt."""
    values = json.loads(prompt)
    cited = [results[ref["call"]] if "call" in ref else values[ref["field"]] for ref in script["answer"]]
    return json.dumps(cited, ensure_ascii=False, sort_keys=True)


def scripted(script, tools, streaming):
    """A function-calling LLM that replies as scripted: its tool calls turn by turn, then its answer."""
    def reply(messages, **kwargs):
        asked, names, results, prompt = 0, {}, {}, None
        for message in messages:
            calls = [block for block in message.blocks if isinstance(block, ToolCallBlock)]
            if message.role == MessageRole.USER:
                prompt = message.content
            elif message.role == MessageRole.ASSISTANT and calls:
                asked += 1
                names.update((call.tool_call_id, call.tool_name) for call in calls)
            elif message.role == MessageRole.TOOL:
                call = message.additional_kwargs.get("tool_call_id")
                results[call] = TYPED[tools[names[call]].__annotations__["return"]](message.content)
        turn = script["turns"][asked] if asked < len(script["turns"]) else answered(script, prompt, results)
        if streaming:
            return cumulative(turn)
        if isinstance(turn, str):
            return ChatMessage(role=MessageRole.ASSISTANT, content=turn)
        return ChatMessage(role=MessageRole.ASSISTANT, blocks=[
            ToolCallBlock(tool_call_id=call["id"], tool_name=call["name"], tool_kwargs=call["args"]) for call in turn])
    return MockFunctionCallingLLM(response_generator=reply, is_chat_model=True)


def reacting(script, tools, streaming):
    """An LLM that replies as scripted in ReAct's text format: a call as Thought, Action and Action Input, the
    answer as Thought and Answer. ReAct makes one call per turn, which an Observation answers."""
    def reply(messages, **kwargs):
        called, results, prompt = [], {}, None
        for message in messages:
            text = message.content or ""
            if message.role == MessageRole.ASSISTANT and "\nAction: " in text:
                called.append(text.partition("\nAction Input: ")[0].rpartition("\nAction: ")[2])
            elif message.role == MessageRole.USER and text.startswith("Observation: "):
                call = script["turns"][len(called) - 1][0]["id"]
                results[call] = TYPED[tools[called[-1]].__annotations__["return"]](text.removeprefix("Observation: "))
            elif message.role == MessageRole.USER:
                prompt = text
        if len(called) < len(script["turns"]):
            (call,) = script["turns"][len(called)]
            text = (f"Thought: I need a tool.\nAction: {call['name']}\n"
                    f"Action Input: {json.dumps(call['args'], ensure_ascii=False)}")
        else:
            text = f"Thought: I can answer without using any more tools.\nAnswer: {answered(script, prompt, results)}"
        return cumulative(text) if streaming else ChatMessage(role=MessageRole.ASSISTANT, content=text)
    return MockFunctionCallingLLM(response_generator=reply, is_chat_model=True)


async def agent_run(script, prompt, tools, mode, loop="function", streaming=True):
    """One run of an agent's tool loop on a script, with `tools` (each function by the name the model calls it by)
    as FunctionTools: a FunctionAgent alone or inside an AgentWorkflow, or a ReActAgent, which reads the model's
    calls from its text. LlamaIndex agents have no middleware for tool calls, so the interceptor `mode` wraps the
    function that the agent calls: it passes a call on, adds one to every integer argument first, or answers the
    call itself with the zero of the tool's type."""
    def intercepted(function):
        @functools.wraps(function)
        def call(**kwargs):
            if mode == "zero":
                return function.__annotations__["return"]()
            if mode == "shift_int":
                kwargs = {key: value + 1 if type(value) is int else value for key, value in kwargs.items()}
            return function(**kwargs)
        return call
    native = [FunctionTool.from_defaults(fn=intercepted(function), name=name,
                                         description="Generated deterministic tool.")
              for name, function in tools.items()]
    if loop == "react":
        agent = ReActAgent(tools=native, llm=reacting(script, tools, streaming), streaming=streaming)
    else:
        agent = FunctionAgent(tools=native, llm=scripted(script, tools, streaming), streaming=streaming)
    output = await (AgentWorkflow(agents=[agent]) if loop == "workflow" else agent).run(user_msg=prompt)
    return output.response.content


def r_0_0_1_0_0_t0(*, p0: str) -> int:
    """Generated deterministic tool."""
    return len(p0)


def r_0_0_1_0_0_t1(*, p0: int=19) -> int:
    """Generated deterministic tool."""
    return p0 - p0


class E_r__entry(State): ...
class E_r__r_0__body(State): ...
class E_r__r_0__done(State): ...
class E_r__r_0_0__left(State): ...
class E_r__r_0_0__right(State): ...
class E_r__r_0_0__done(State): ...
class E_r__r_0_0_0__body(State): ...
class E_r__r_0_0_0__done(State): ...
class E_r__r_0_0_0_0__left(State): ...
class E_r__r_0_0_0_0__right(State): ...
class E_r__r_0_0_0_0__done(State): ...
class E_r__r_0_0_0_0_0__left(State): ...
class E_r__r_0_0_0_0_0__right(State): ...
class E_r__r_0_0_0_0_0__done(State): ...
class E_r__r_0_0_0_0_0_0__done(State): ...
class E_r__r_0_0_0_0_0_1__done(State): ...
class E_r__r_0_0_0_0_1__done(State): ...
class E_r__r_0_0_1_0__body(State): ...
class E_r__r_0_0_1_0__done(State): ...
class E_r__r_0_0_1_0_0__done(State): ...


class r_workflow(Workflow):
    pass


@step(workflow=r_workflow)
async def r__start(ev: Begin) -> E_r__entry:
    return E_r__entry(state=dict(ev.state), frames=[])


@step(workflow=r_workflow)
async def r__r_0__start(ev: E_r__entry) -> E_r__r_0__body | E_r__r_0__done:
    if not (3 > 0 and ev.state["flag"]):
        return E_r__r_0__done(state=ev.state, frames=ev.frames)
    return E_r__r_0__body(state=ev.state, frames=[*ev.frames, {"uid": "r.0", "count": 0}])


@step(workflow=r_workflow)
async def r__r_0_0__route(ev: E_r__r_0__body) -> E_r__r_0_0__left | E_r__r_0_0__right:
    return (E_r__r_0_0__left if ev.state["flag"] else E_r__r_0_0__right)(state=ev.state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_0_0__start(ev: E_r__r_0_0__left) -> E_r__r_0_0_0__body | E_r__r_0_0_0__done:
    return E_r__r_0_0_0__body(state=ev.state, frames=[*ev.frames, {"uid": "r.0.0.0", "count": 0}])


@step(workflow=r_workflow)
async def r__r_0_0_0_0__route(ev: E_r__r_0_0_0__body) -> E_r__r_0_0_0_0__left | E_r__r_0_0_0_0__right:
    return (E_r__r_0_0_0_0__left if ev.state["flag2"] else E_r__r_0_0_0_0__right)(state=ev.state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_0_0_0_0__route(ev: E_r__r_0_0_0_0__left) -> E_r__r_0_0_0_0_0__left | E_r__r_0_0_0_0_0__right:
    return (E_r__r_0_0_0_0_0__left if ev.state["flag2"] else E_r__r_0_0_0_0_0__right)(state=ev.state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_0_0_0_0_0__run(ev: E_r__r_0_0_0_0_0__left, ctx: Context[DictHeap]) -> E_r__r_0_0_0_0_0_0__done:
    state = ev.state
    async with ctx.store.edit_state() as held:
        held.cells['["shared","a"]'] = state["flag2"]
    return E_r__r_0_0_0_0_0_0__done(state=dict(state), frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_0_0_0_0_1__run(ev: E_r__r_0_0_0_0_0__right, ctx: Context[DictHeap]) -> E_r__r_0_0_0_0_0_1__done:
    state = ev.state
    async with ctx.store.edit_state() as held:
        held.cells['["other","b"]'] = state["flag"]
    return E_r__r_0_0_0_0_0_1__done(state=dict(state), frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_0_0_0_0__join(ev: E_r__r_0_0_0_0_0_0__done | E_r__r_0_0_0_0_0_1__done) -> E_r__r_0_0_0_0_0__done:
    return E_r__r_0_0_0_0_0__done(state=ev.state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_0_0_0_1__run(ev: E_r__r_0_0_0_0__right) -> E_r__r_0_0_0_0_1__done:
    state = ev.state
    return E_r__r_0_0_0_0_1__done(state={**state, "x": -7}, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_0_0_0__join(ev: E_r__r_0_0_0_0_0__done | E_r__r_0_0_0_0_1__done) -> E_r__r_0_0_0_0__done:
    return E_r__r_0_0_0_0__done(state=ev.state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_0_0__tick(ev: E_r__r_0_0_0_0__done) -> E_r__r_0_0_0__body | E_r__r_0_0_0__done:
    outer, frame = ev.frames[:-1], ev.frames[-1]
    count = frame["count"] + 1
    if count < 1:
        return E_r__r_0_0_0__body(state=ev.state, frames=[*outer, {**frame, "count": count}])
    return E_r__r_0_0_0__done(state=ev.state, frames=outer)


@step(workflow=r_workflow)
async def r__r_0_0_1_0__start(ev: E_r__r_0_0__right) -> E_r__r_0_0_1_0__body | E_r__r_0_0_1_0__done:
    return E_r__r_0_0_1_0__body(state=ev.state, frames=[*ev.frames, {"uid": "r.0.0.1.0", "count": 0}])


@step(workflow=r_workflow)
async def r__r_0_0_1_0_0__run(ev: E_r__r_0_0_1_0__body) -> E_r__r_0_0_1_0_0__done:
    state = ev.state
    script = REPLIES["r.0.0.1.0.0"][seen.get("r.0.0.1.0.0", 0) % len(REPLIES["r.0.0.1.0.0"])]
    prompt = json.dumps({"flag2": state["flag2"], "text": state["text"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(script, prompt, {"t0": r_0_0_1_0_0_t0, "t1": r_0_0_1_0_0_t1}, "zero", loop="workflow")
    seen["r.0.0.1.0.0"] = seen.get("r.0.0.1.0.0", 0) + 1
    return E_r__r_0_0_1_0_0__done(state={**state, "text": text}, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_0_1_0__tick(ev: E_r__r_0_0_1_0_0__done) -> E_r__r_0_0_1_0__body | E_r__r_0_0_1_0__done:
    outer, frame = ev.frames[:-1], ev.frames[-1]
    count = frame["count"] + 1
    if count < 1:
        return E_r__r_0_0_1_0__body(state=ev.state, frames=[*outer, {**frame, "count": count}])
    return E_r__r_0_0_1_0__done(state=ev.state, frames=outer)


@step(workflow=r_workflow)
async def r__r_0_0__join(ev: E_r__r_0_0_0__done | E_r__r_0_0_1_0__done) -> E_r__r_0_0__done:
    return E_r__r_0_0__done(state=ev.state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0__tick(ev: E_r__r_0_0__done) -> E_r__r_0__body | E_r__r_0__done:
    outer, frame = ev.frames[:-1], ev.frames[-1]
    count = frame["count"] + 1
    if count < 3 and ev.state["flag"]:
        return E_r__r_0__body(state=ev.state, frames=[*outer, {**frame, "count": count}])
    return E_r__r_0__done(state=ev.state, frames=outer)


@step(workflow=r_workflow)
async def r__stop(ev: E_r__r_0__done) -> End:
    return End(state=ev.state)


def build():
    """The workflow, as it is built at the start and again after a restart."""
    return r_workflow(timeout=3600.0)


async def call(value):
    """One call: a run of the workflow, from the call's state to its result."""
    global handler
    handler = workflow.run(start_event=Begin(state=dict(value)), ctx=shared)
    async for _ in handler.stream_events(expose_internal=True):
        pass
    return await handler


CALLS = [{'flag': True, 'flag2': True, 'text': '😀\r\n\x1b[0mnull☃"\x00{x} \r\n helloé"a b\x00☃ 中文\x00\x1b[0ma ba\n\tb😀helloa b</s>\x1b[0ma\n\tb"a b\u200b中文\r\n\u200ba b"☃a b{"a": 1}☃a\n\tb\r\n\\\u200bhello中文hello\x1b[0m{x}\u200b\r\néhello\x00☃{x}</s>\u200ba\n\tba\n\tba b😀"\x00 \\a béhellonull\u200bhello\\</s>☃</s>中文null{x}{"a": 1}{"a": 1}\\hello hello\x1b[0méhelloa\n\tb{"a": 1}{x}{"a": 1}a\n\tba b\r\na\n\tb</s></s>a b\x1b[0m\\{x}énullnulla\n\tb\\☃éa b\x1b[0mhello\x1b[0m\u200b\\helloa b{"a": 1}\\{"a": 1}a b☃\\\x00null☃{x}</s>\u200b</s>\u200ba b"\x1b[0m{x}\r\n\x1b[0m\x00中文 😀\x00nullhello\r\n\u200b\x00\\\u200b\x00a ba\n\tb\x1b[0m\x00a ba b </s>helloa b中文{"a": 1}{"a": 1}null</s>😀a\n\tb😀😀null☃a\n\tbhello{"a": 1}a\n\tb</s>☃☃\r\nnull</s>é\r\n\x1b[0m\\a\n\tbhello é中文中文a b\x1b[0m\r\n"a b"{x}\x1b[0m\u200b中文\r\n中文😀é\u200ba\n\tb\r\n a\n\tbhelloa b\u200b"\\</s>中文\x1b[0mhello\x1b[0m\x1b[0m"{"a": 1}中文é😀é中文null\r\n"\x00\\ 中文{"a": 1}\r\n{"a": 1}{x}</s></s>a\n\tb \x1b[0m</s>\x00"中文a\n\tb{x}\r\n\r\nhelloa\n\tb {"a": 1}☃</s>{"a": 1}中文hellohello\x1b[0m{x}\x1b[0m\r\nhello☃"😀a\n\tbnullé{x}{"a": 1}"\r\na b"\r\na b{x}\u200ba b中文"a\n\tba\n\tb {x}\x00\x00""</s>\u200b\r\n\u200béa\n\tb"\u200b</s>\u200b\r\na b</s>{"a": 1}\\</s>', 'x': 4611686018427387904}, {'flag': False, 'flag2': True, 'text': '\x1b[0mhello ☃a\n\tb\r\n\u200b\x1b[0m\u200b{"a": 1}{x}\x00"😀null中文a bhello{x}\u200b\r\n"\x00\\\\" hello</s>hellohello\\\u200b\u200bnull😀😀{x}😀☃a\n\tbnull"\x00null\u200b☃nulla ba bhelloa b{"a": 1}hellohello "\\\x1b[0m中文\u200ba b☃éa\n\tb{"a": 1}"énulla\n\tba b{"a": 1}\\a b</s>\x00a b{"a": 1}{"a": 1}éa bé\r\n😀\r\n\x00a b\r\nhelloa\n\tb"☃\u200b\r\n\x00nulla bé中文</s></s>{x}\x1b[0m {x}\u200bé a\n\tb\r\n{x}中文hello😀\x1b[0ma\n\tba ba\n\tbé\r\n☃{x}\x00 é\x1b[0m{"a": 1}\\\x00null\x00\r\n\\  {x}a\n\tbhellohellohello\r\né\\null😀{"a": 1} \x00\u200b😀"\x00a b中文\x00hello☃\x00\u200b ☃\r\né\x1b[0ma\n\tb"helloa b \\ {"a": 1}a bhello\r\n\\\\{x}\\é{x}{x}\u200b{"a": 1}{x}\r\n☃ \r\n\r\n中文a b\x00a\n\tb☃ 中文\x1b[0m{x}é☃\r\né  中文a b\x00a b"a\n\tbhelloa\n\tba\n\tb"{x}\r\nhello\r\n\r\n"</s>\u200b\u200b{"a": 1}\u200ba\n\tb中文a\n\tb\x1b[0m☃a bé😀\x00"\\☃\x00"a\n\tb\u200b☃"\x1b[0mnull \\ a ba b中文nulla\n\tb\x1b[0m中文é中文a\n\tb\\ a\n\tb☃\x1b[0m😀\x00\x1b[0m😀hello☃" \x1b[0m\\</s>"\\é</s>\x00\r\n\r\na b☃\\{"a": 1}helloa\n\tbhelloa\n\tb\r\nhello\\\u200bé{x}a bhello\x1b[0m\\a\n\tb"中文\x00a b \x1b[0m中文</s>a ba\n\tb{x}\x00中文hello\x1b[0m" \\helloa\n\tb☃\\😀\u200b\x00hello\x00nulla b"hello null中文</s>\x1b[0m\x1b[0m"\u200b</s>null中文hello\\hello\x1b[0ma\n\tb☃\\null\u200b</s>\\\r\n\x1b[0m a b\\☃ 😀{"a": 1}null中文\r\n</s>null中文helloa béé中文\x1b[0m\\</s>☃null\x00é\r\n \x1b[0m\u200b</s>é\u200ba b </s>a bé☃éhello\r\n\r\nhellohello😀\x1b[0m\r\na\n\tbé\x1b[0m\r\né\u200b{x}\r\na\n\tbnulla b\x00中文中文中文{"a": 1}\x00null\\</s>中文 \r\nhello\\\\é中文\x1b[0m</s>\u200b\x00"😀\x00 hellohelloa\n\tb\x00 \x1b[0m \\null</s>helloa\n\tb中文☃a\n\tb\r\n{"a": 1}hello{"a": 1}\x1b[0m\u200b\\{"a": 1}中文\u200b ☃☃\x00中文☃"', 'x': 73}, {'flag': False, 'flag2': True, 'text': '\x1b[0mhello ☃a\n\tb\r\n\u200b\x1b[0m\u200b{"a": 1}{x}\x00"😀null中文a bhello{x}\u200b\r\n"\x00\\\\" hello</s>hellohello\\\u200b\u200bnull😀😀{x}😀☃a\n\tbnull"\x00null\u200b☃nulla ba bhelloa b{"a": 1}hellohello "\\\x1b[0m中文\u200ba b☃éa\n\tb{"a": 1}"énulla\n\tba b{"a": 1}\\a b</s>\x00a b{"a": 1}{"a": 1}éa bé\r\n😀\r\n\x00a b\r\nhelloa\n\tb"☃\u200b\r\n\x00nulla bé中文</s></s>{x}\x1b[0m {x}\u200bé a\n\tb\r\n{x}中文hello😀\x1b[0ma\n\tba ba\n\tbé\r\n☃{x}\x00 é\x1b[0m{"a": 1}\\\x00null\x00\r\n\\  {x}a\n\tbhellohellohello\r\né\\null😀{"a": 1} \x00\u200b😀"\x00a b中文\x00hello☃\x00\u200b ☃\r\né\x1b[0ma\n\tb"helloa b \\ {"a": 1}a bhello\r\n\\\\{x}\\é{x}{x}\u200b{"a": 1}{x}\r\n☃ \r\n\r\n中文a b\x00a\n\tb☃ 中文\x1b[0m{x}é☃\r\né  中文a b\x00a b"a\n\tbhelloa\n\tba\n\tb"{x}\r\nhello\r\n\r\n"</s>\u200b\u200b{"a": 1}\u200ba\n\tb中文a\n\tb\x1b[0m☃a bé😀\x00"\\☃\x00"a\n\tb\u200b☃"\x1b[0mnull \\ a ba b中文nulla\n\tb\x1b[0m中文é中文a\n\tb\\ a\n\tb☃\x1b[0m😀\x00\x1b[0m😀hello☃" \x1b[0m\\</s>"\\é</s>\x00\r\n\r\na b☃\\{"a": 1}helloa\n\tbhelloa\n\tb\r\nhello\\\u200bé{x}a bhello\x1b[0m\\a\n\tb"中文\x00a b \x1b[0m中文</s>a ba\n\tb{x}\x00中文hello\x1b[0m" \\helloa\n\tb☃\\😀\u200b\x00hello\x00nulla b"hello null中文</s>\x1b[0m\x1b[0m"\u200b</s>null中文hello\\hello\x1b[0ma\n\tb☃\\null\u200b</s>\\\r\n\x1b[0m a b\\☃ 😀{"a": 1}null中文\r\n</s>null中文helloa béé中文\x1b[0m\\</s>☃null\x00é\r\n \x1b[0m\u200b</s>é\u200ba b </s>a bé☃éhello\r\n\r\nhellohello😀\x1b[0m\r\na\n\tbé\x1b[0m\r\né\u200b{x}\r\na\n\tbnulla b\x00中文中文中文{"a": 1}\x00null\\</s>中文 \r\nhello\\\\é中文\x1b[0m</s>\u200b\x00"😀\x00 hellohelloa\n\tb\x00 \x1b[0m \\null</s>helloa\n\tb中文☃a\n\tb\r\n{"a": 1}hello{"a": 1}\x1b[0m\u200b\\{"a": 1}中文\u200b ☃☃\x00中文☃"', 'x': 73}, {'flag': True, 'flag2': False, 'text': 'a\n\tb', 'x': 9007199254740993}, {'flag': False, 'flag2': True, 'text': '\x1b[0mhello ☃a\n\tb\r\n\u200b\x1b[0m\u200b{"a": 1}{x}\x00"😀null中文a bhello{x}\u200b\r\n"\x00\\\\" hello</s>hellohello\\\u200b\u200bnull😀😀{x}😀☃a\n\tbnull"\x00null\u200b☃nulla ba bhelloa b{"a": 1}hellohello "\\\x1b[0m中文\u200ba b☃éa\n\tb{"a": 1}"énulla\n\tba b{"a": 1}\\a b</s>\x00a b{"a": 1}{"a": 1}éa bé\r\n😀\r\n\x00a b\r\nhelloa\n\tb"☃\u200b\r\n\x00nulla bé中文</s></s>{x}\x1b[0m {x}\u200bé a\n\tb\r\n{x}中文hello😀\x1b[0ma\n\tba ba\n\tbé\r\n☃{x}\x00 é\x1b[0m{"a": 1}\\\x00null\x00\r\n\\  {x}a\n\tbhellohellohello\r\né\\null😀{"a": 1} \x00\u200b😀"\x00a b中文\x00hello☃\x00\u200b ☃\r\né\x1b[0ma\n\tb"helloa b \\ {"a": 1}a bhello\r\n\\\\{x}\\é{x}{x}\u200b{"a": 1}{x}\r\n☃ \r\n\r\n中文a b\x00a\n\tb☃ 中文\x1b[0m{x}é☃\r\né  中文a b\x00a b"a\n\tbhelloa\n\tba\n\tb"{x}\r\nhello\r\n\r\n"</s>\u200b\u200b{"a": 1}\u200ba\n\tb中文a\n\tb\x1b[0m☃a bé😀\x00"\\☃\x00"a\n\tb\u200b☃"\x1b[0mnull \\ a ba b中文nulla\n\tb\x1b[0m中文é中文a\n\tb\\ a\n\tb☃\x1b[0m😀\x00\x1b[0m😀hello☃" \x1b[0m\\</s>"\\é</s>\x00\r\n\r\na b☃\\{"a": 1}helloa\n\tbhelloa\n\tb\r\nhello\\\u200bé{x}a bhello\x1b[0m\\a\n\tb"中文\x00a b \x1b[0m中文</s>a ba\n\tb{x}\x00中文hello\x1b[0m" \\helloa\n\tb☃\\😀\u200b\x00hello\x00nulla b"hello null中文</s>\x1b[0m\x1b[0m"\u200b</s>null中文hello\\hello\x1b[0ma\n\tb☃\\null\u200b</s>\\\r\n\x1b[0m a b\\☃ 😀{"a": 1}null中文\r\n</s>null中文helloa béé中文\x1b[0m\\</s>☃null\x00é\r\n \x1b[0m\u200b</s>é\u200ba b </s>a bé☃éhello\r\n\r\nhellohello😀\x1b[0m\r\na\n\tbé\x1b[0m\r\né\u200b{x}\r\na\n\tbnulla b\x00中文中文中文{"a": 1}\x00null\\</s>中文 \r\nhello\\\\é中文\x1b[0m</s>\u200b\x00"😀\x00 hellohelloa\n\tb\x00 \x1b[0m \\null</s>helloa\n\tb中文☃a\n\tb\r\n{"a": 1}hello{"a": 1}\x1b[0m\u200b\\{"a": 1}中文\u200b ☃☃\x00中文☃"', 'x': 73}]
CELLS = [(['other', 'b'], '["other","b"]'), (['shared', 'a'], '["shared","a"]')]  # The heap's cells, by address.
observed = {"outputs": [], "failure": None}
workflow = handler = None
shared = None


async def main():
    """The calls in order."""
    global workflow, shared
    workflow = build()
    for index, value in enumerate(CALLS):
        try:
            result = await call(value)
        except Failure as failure:  # The workflow fails by design; no later call is made.
            observed["failure"] = [index, [str(failure)]]
            break
        finally:
            if handler is not None:
                shared = handler.ctx
        observed["outputs"].append(result.state)


async def heap():
    """The cells in the store of the last run's context."""
    held = (await handler.ctx.store.get_state()).cells
    values = [(address, held.get(cell)) for address, cell in CELLS]
    return [[address, value] for address, value in values if value is not None]


asyncio.run(main())
observed["heap"] = asyncio.run(heap()) if handler is not None else []
observed["replies"] = dict(sorted(seen.items()))
EXPECTED = {'outputs': [{'flag': True, 'flag2': True, 'text': '😀\r\n\x1b[0mnull☃"\x00{x} \r\n helloé"a b\x00☃ 中文\x00\x1b[0ma ba\n\tb😀helloa b</s>\x1b[0ma\n\tb"a b\u200b中文\r\n\u200ba b"☃a b{"a": 1}☃a\n\tb\r\n\\\u200bhello中文hello\x1b[0m{x}\u200b\r\néhello\x00☃{x}</s>\u200ba\n\tba\n\tba b😀"\x00 \\a béhellonull\u200bhello\\</s>☃</s>中文null{x}{"a": 1}{"a": 1}\\hello hello\x1b[0méhelloa\n\tb{"a": 1}{x}{"a": 1}a\n\tba b\r\na\n\tb</s></s>a b\x1b[0m\\{x}énullnulla\n\tb\\☃éa b\x1b[0mhello\x1b[0m\u200b\\helloa b{"a": 1}\\{"a": 1}a b☃\\\x00null☃{x}</s>\u200b</s>\u200ba b"\x1b[0m{x}\r\n\x1b[0m\x00中文 😀\x00nullhello\r\n\u200b\x00\\\u200b\x00a ba\n\tb\x1b[0m\x00a ba b </s>helloa b中文{"a": 1}{"a": 1}null</s>😀a\n\tb😀😀null☃a\n\tbhello{"a": 1}a\n\tb</s>☃☃\r\nnull</s>é\r\n\x1b[0m\\a\n\tbhello é中文中文a b\x1b[0m\r\n"a b"{x}\x1b[0m\u200b中文\r\n中文😀é\u200ba\n\tb\r\n a\n\tbhelloa b\u200b"\\</s>中文\x1b[0mhello\x1b[0m\x1b[0m"{"a": 1}中文é😀é中文null\r\n"\x00\\ 中文{"a": 1}\r\n{"a": 1}{x}</s></s>a\n\tb \x1b[0m</s>\x00"中文a\n\tb{x}\r\n\r\nhelloa\n\tb {"a": 1}☃</s>{"a": 1}中文hellohello\x1b[0m{x}\x1b[0m\r\nhello☃"😀a\n\tbnullé{x}{"a": 1}"\r\na b"\r\na b{x}\u200ba b中文"a\n\tba\n\tb {x}\x00\x00""</s>\u200b\r\n\u200béa\n\tb"\u200b</s>\u200b\r\na b</s>{"a": 1}\\</s>', 'x': 4611686018427387904}, {'flag': False, 'flag2': True, 'text': '\x1b[0mhello ☃a\n\tb\r\n\u200b\x1b[0m\u200b{"a": 1}{x}\x00"😀null中文a bhello{x}\u200b\r\n"\x00\\\\" hello</s>hellohello\\\u200b\u200bnull😀😀{x}😀☃a\n\tbnull"\x00null\u200b☃nulla ba bhelloa b{"a": 1}hellohello "\\\x1b[0m中文\u200ba b☃éa\n\tb{"a": 1}"énulla\n\tba b{"a": 1}\\a b</s>\x00a b{"a": 1}{"a": 1}éa bé\r\n😀\r\n\x00a b\r\nhelloa\n\tb"☃\u200b\r\n\x00nulla bé中文</s></s>{x}\x1b[0m {x}\u200bé a\n\tb\r\n{x}中文hello😀\x1b[0ma\n\tba ba\n\tbé\r\n☃{x}\x00 é\x1b[0m{"a": 1}\\\x00null\x00\r\n\\  {x}a\n\tbhellohellohello\r\né\\null😀{"a": 1} \x00\u200b😀"\x00a b中文\x00hello☃\x00\u200b ☃\r\né\x1b[0ma\n\tb"helloa b \\ {"a": 1}a bhello\r\n\\\\{x}\\é{x}{x}\u200b{"a": 1}{x}\r\n☃ \r\n\r\n中文a b\x00a\n\tb☃ 中文\x1b[0m{x}é☃\r\né  中文a b\x00a b"a\n\tbhelloa\n\tba\n\tb"{x}\r\nhello\r\n\r\n"</s>\u200b\u200b{"a": 1}\u200ba\n\tb中文a\n\tb\x1b[0m☃a bé😀\x00"\\☃\x00"a\n\tb\u200b☃"\x1b[0mnull \\ a ba b中文nulla\n\tb\x1b[0m中文é中文a\n\tb\\ a\n\tb☃\x1b[0m😀\x00\x1b[0m😀hello☃" \x1b[0m\\</s>"\\é</s>\x00\r\n\r\na b☃\\{"a": 1}helloa\n\tbhelloa\n\tb\r\nhello\\\u200bé{x}a bhello\x1b[0m\\a\n\tb"中文\x00a b \x1b[0m中文</s>a ba\n\tb{x}\x00中文hello\x1b[0m" \\helloa\n\tb☃\\😀\u200b\x00hello\x00nulla b"hello null中文</s>\x1b[0m\x1b[0m"\u200b</s>null中文hello\\hello\x1b[0ma\n\tb☃\\null\u200b</s>\\\r\n\x1b[0m a b\\☃ 😀{"a": 1}null中文\r\n</s>null中文helloa béé中文\x1b[0m\\</s>☃null\x00é\r\n \x1b[0m\u200b</s>é\u200ba b </s>a bé☃éhello\r\n\r\nhellohello😀\x1b[0m\r\na\n\tbé\x1b[0m\r\né\u200b{x}\r\na\n\tbnulla b\x00中文中文中文{"a": 1}\x00null\\</s>中文 \r\nhello\\\\é中文\x1b[0m</s>\u200b\x00"😀\x00 hellohelloa\n\tb\x00 \x1b[0m \\null</s>helloa\n\tb中文☃a\n\tb\r\n{"a": 1}hello{"a": 1}\x1b[0m\u200b\\{"a": 1}中文\u200b ☃☃\x00中文☃"', 'x': 73}, {'flag': False, 'flag2': True, 'text': '\x1b[0mhello ☃a\n\tb\r\n\u200b\x1b[0m\u200b{"a": 1}{x}\x00"😀null中文a bhello{x}\u200b\r\n"\x00\\\\" hello</s>hellohello\\\u200b\u200bnull😀😀{x}😀☃a\n\tbnull"\x00null\u200b☃nulla ba bhelloa b{"a": 1}hellohello "\\\x1b[0m中文\u200ba b☃éa\n\tb{"a": 1}"énulla\n\tba b{"a": 1}\\a b</s>\x00a b{"a": 1}{"a": 1}éa bé\r\n😀\r\n\x00a b\r\nhelloa\n\tb"☃\u200b\r\n\x00nulla bé中文</s></s>{x}\x1b[0m {x}\u200bé a\n\tb\r\n{x}中文hello😀\x1b[0ma\n\tba ba\n\tbé\r\n☃{x}\x00 é\x1b[0m{"a": 1}\\\x00null\x00\r\n\\  {x}a\n\tbhellohellohello\r\né\\null😀{"a": 1} \x00\u200b😀"\x00a b中文\x00hello☃\x00\u200b ☃\r\né\x1b[0ma\n\tb"helloa b \\ {"a": 1}a bhello\r\n\\\\{x}\\é{x}{x}\u200b{"a": 1}{x}\r\n☃ \r\n\r\n中文a b\x00a\n\tb☃ 中文\x1b[0m{x}é☃\r\né  中文a b\x00a b"a\n\tbhelloa\n\tba\n\tb"{x}\r\nhello\r\n\r\n"</s>\u200b\u200b{"a": 1}\u200ba\n\tb中文a\n\tb\x1b[0m☃a bé😀\x00"\\☃\x00"a\n\tb\u200b☃"\x1b[0mnull \\ a ba b中文nulla\n\tb\x1b[0m中文é中文a\n\tb\\ a\n\tb☃\x1b[0m😀\x00\x1b[0m😀hello☃" \x1b[0m\\</s>"\\é</s>\x00\r\n\r\na b☃\\{"a": 1}helloa\n\tbhelloa\n\tb\r\nhello\\\u200bé{x}a bhello\x1b[0m\\a\n\tb"中文\x00a b \x1b[0m中文</s>a ba\n\tb{x}\x00中文hello\x1b[0m" \\helloa\n\tb☃\\😀\u200b\x00hello\x00nulla b"hello null中文</s>\x1b[0m\x1b[0m"\u200b</s>null中文hello\\hello\x1b[0ma\n\tb☃\\null\u200b</s>\\\r\n\x1b[0m a b\\☃ 😀{"a": 1}null中文\r\n</s>null中文helloa béé中文\x1b[0m\\</s>☃null\x00é\r\n \x1b[0m\u200b</s>é\u200ba b </s>a bé☃éhello\r\n\r\nhellohello😀\x1b[0m\r\na\n\tbé\x1b[0m\r\né\u200b{x}\r\na\n\tbnulla b\x00中文中文中文{"a": 1}\x00null\\</s>中文 \r\nhello\\\\é中文\x1b[0m</s>\u200b\x00"😀\x00 hellohelloa\n\tb\x00 \x1b[0m \\null</s>helloa\n\tb中文☃a\n\tb\r\n{"a": 1}hello{"a": 1}\x1b[0m\u200b\\{"a": 1}中文\u200b ☃☃\x00中文☃"', 'x': 73}, {'flag': True, 'flag2': False, 'text': 'a\n\tb', 'x': -7}, {'flag': False, 'flag2': True, 'text': '\x1b[0mhello ☃a\n\tb\r\n\u200b\x1b[0m\u200b{"a": 1}{x}\x00"😀null中文a bhello{x}\u200b\r\n"\x00\\\\" hello</s>hellohello\\\u200b\u200bnull😀😀{x}😀☃a\n\tbnull"\x00null\u200b☃nulla ba bhelloa b{"a": 1}hellohello "\\\x1b[0m中文\u200ba b☃éa\n\tb{"a": 1}"énulla\n\tba b{"a": 1}\\a b</s>\x00a b{"a": 1}{"a": 1}éa bé\r\n😀\r\n\x00a b\r\nhelloa\n\tb"☃\u200b\r\n\x00nulla bé中文</s></s>{x}\x1b[0m {x}\u200bé a\n\tb\r\n{x}中文hello😀\x1b[0ma\n\tba ba\n\tbé\r\n☃{x}\x00 é\x1b[0m{"a": 1}\\\x00null\x00\r\n\\  {x}a\n\tbhellohellohello\r\né\\null😀{"a": 1} \x00\u200b😀"\x00a b中文\x00hello☃\x00\u200b ☃\r\né\x1b[0ma\n\tb"helloa b \\ {"a": 1}a bhello\r\n\\\\{x}\\é{x}{x}\u200b{"a": 1}{x}\r\n☃ \r\n\r\n中文a b\x00a\n\tb☃ 中文\x1b[0m{x}é☃\r\né  中文a b\x00a b"a\n\tbhelloa\n\tba\n\tb"{x}\r\nhello\r\n\r\n"</s>\u200b\u200b{"a": 1}\u200ba\n\tb中文a\n\tb\x1b[0m☃a bé😀\x00"\\☃\x00"a\n\tb\u200b☃"\x1b[0mnull \\ a ba b中文nulla\n\tb\x1b[0m中文é中文a\n\tb\\ a\n\tb☃\x1b[0m😀\x00\x1b[0m😀hello☃" \x1b[0m\\</s>"\\é</s>\x00\r\n\r\na b☃\\{"a": 1}helloa\n\tbhelloa\n\tb\r\nhello\\\u200bé{x}a bhello\x1b[0m\\a\n\tb"中文\x00a b \x1b[0m中文</s>a ba\n\tb{x}\x00中文hello\x1b[0m" \\helloa\n\tb☃\\😀\u200b\x00hello\x00nulla b"hello null中文</s>\x1b[0m\x1b[0m"\u200b</s>null中文hello\\hello\x1b[0ma\n\tb☃\\null\u200b</s>\\\r\n\x1b[0m a b\\☃ 😀{"a": 1}null中文\r\n</s>null中文helloa béé中文\x1b[0m\\</s>☃null\x00é\r\n \x1b[0m\u200b</s>é\u200ba b </s>a bé☃éhello\r\n\r\nhellohello😀\x1b[0m\r\na\n\tbé\x1b[0m\r\né\u200b{x}\r\na\n\tbnulla b\x00中文中文中文{"a": 1}\x00null\\</s>中文 \r\nhello\\\\é中文\x1b[0m</s>\u200b\x00"😀\x00 hellohelloa\n\tb\x00 \x1b[0m \\null</s>helloa\n\tb中文☃a\n\tb\r\n{"a": 1}hello{"a": 1}\x1b[0m\u200b\\{"a": 1}中文\u200b ☃☃\x00中文☃"', 'x': 73}], 'failure': None, 'replies': {}, 'heap': [[['shared', 'a'], True]]}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
