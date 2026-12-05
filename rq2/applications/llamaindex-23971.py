# A test case of α-Smith on llamaindex 2.26.1: crash.
# Observed: workflows.errors.WorkflowValidationError: Step 'r__r_0_0_1__join' joins event parameters that are never produced at a common stream level: 'first' (E_r__r_0_0_1_0__done) is produced at no level; 'second' (E_r__r_0_0_1_1__done) is produced at no level. A multi-slot join only fires when all of its inputs originate at the same level. To gate i

import asyncio
import functools
import json
from typing import Annotated, get_args
from uuid import uuid4

from llama_index.core.agent.workflow import AgentWorkflow, FunctionAgent, ReActAgent
from llama_index.core.base.llms.types import ToolCallBlock
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.llms.mock import MockFunctionCallingLLM
from llama_index.core.storage.kvstore import SimpleKVStore
from llama_index.core.tools import FunctionTool
from workflows import Context, Workflow, catch_error, step
from workflows.decorators import WorkflowGraphCheck
from workflows.events import Event, StartEvent, StepFailedEvent, StopEvent
from workflows.resource import Resource


REPLIES = {'r.0.0.0.0.0': [{'answer': [{'call': 'c0'}, {'call': 'c1'}], 'turns': [[{'args': {'p0': True}, 'id': 'c0', 'name': 't0'}, {'args': {'p0': True}, 'id': 'c1', 'name': 't0'}]]}, {'answer': [{'call': 'c0'}, {'call': 'c1'}, {'field': 'flag'}, {'call': 'c2'}, {'field': 'flag'}], 'turns': [[{'args': {'p0': True}, 'id': 'c0', 'name': 't0'}], [{'args': {'p0': -1}, 'id': 'c1', 'name': 't1'}, {'args': {'p0': False}, 'id': 'c2', 'name': 't0'}]]}, {'answer': [{'call': 'c1'}, {'call': 'c0'}], 'turns': [[{'args': {'p0': -39}, 'id': 'c0', 'name': 't1'}, {'args': {'p0': -9007199254740993}, 'id': 'c1', 'name': 't1'}]]}], 'r.0.0.0.0.1.0': [True, False], 'r.0.0.0.1': [False, True], 'r.0.0.1.1.0': [{'answer': [{'field': 'x2'}], 'turns': []}, {'answer': [{'call': 'c0'}, {'call': 'c1'}, {'field': 'x2'}, {'field': 'text'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't0'}]]}], 'r.1.0': [{'answer': [{'call': 'c1'}, {'call': 'c0'}, {'field': 'flag2'}, {'call': 'c2'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't1'}, {'args': {'p0': -9223372036854775808}, 'id': 'c1', 'name': 't0'}, {'args': {'p0': -31}, 'id': 'c2', 'name': 't0'}]]}, {'answer': [{'call': 'c1'}, {'call': 'c3'}, {'call': 'c5'}, {'field': 'flag'}, {'field': 'flag'}, {'call': 'c0'}, {'call': 'c4'}, {'call': 'c2'}], 'turns': [[{'args': {'p0': -3}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't1'}, {'args': {'p0': 2}, 'id': 'c2', 'name': 't0'}], [{'args': {}, 'id': 'c3', 'name': 't1'}, {'args': {'p0': 9223372036854775807}, 'id': 'c4', 'name': 't0'}, {'args': {}, 'id': 'c5', 'name': 't1'}]]}, {'answer': [{'call': 'c1'}, {'field': 'flag2'}, {'field': 'flag'}, {'call': 'c2'}, {'call': 'c0'}, {'call': 'c3'}], 'turns': [[{'args': {'p0': 0}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't1'}], [{'args': {}, 'id': 'c2', 'name': 't1'}, {'args': {}, 'id': 'c3', 'name': 't1'}]]}], 'r.1.1': [{'answer': [{'field': 'flag2'}, {'field': 'flag'}], 'turns': []}, {'answer': [{'field': 'flag2'}, {'field': 'flag2'}], 'turns': []}]}  # What the environment answers each node, in order, cycling.


seen: dict = {}  # The replies each node consumed.


class Failure(Exception):
    """A failure that the workflow raises by design, named after the node that raises it."""


def reply(uid):
    """A node's next reply: its k-th interaction with the environment gets its k-th reply."""
    seen[uid] = seen.get(uid, 0) + 1
    return REPLIES[uid][(seen[uid] - 1) % len(REPLIES[uid])]


def joined(branches, written):
    """A parallel's state from its branches' states: of each branch the fields that it writes (`written`, in the
    branches' order); no branch changes the other fields."""
    state = dict(branches[0])
    for branch, fields in zip(branches, written):
        state.update({field: branch[field] for field in fields})
    return state


class ToolFailure(Exception):
    """A tool that fails on its arguments; the agent loop answers it to the model as an error result."""


def failed():
    raise ToolFailure()


class State(Event):
    """What the steps pass on: the state, and the frames of the loops, maps, fan-outs and recoveries around the
    step (an iteration's count, an instance's position, an activation's identity, the state a recovery began with)."""
    state: dict
    frames: list


class Progress(Event):
    """An atom's report of the state it produced, written to the run's event stream."""
    uid: str
    state: dict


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


store = SimpleKVStore()


async def opened():
    await asyncio.sleep(0)
    return store


def r_0_0_0_0_0_t0(*, p0: bool) -> bool:
    """Generated deterministic tool."""
    return not p0


def r_0_0_0_0_0_t1(*, p0: int) -> int:
    """Generated deterministic tool."""
    return failed() if p0 < 0 else p0


def r_0_0_1_1_0_t0() -> bool:
    """Generated deterministic tool."""
    return not True


def r_0_0_1_1_0_t1(*, p0: str='helloa\n\tba\n\tb{"a": 1} \x00"a b中文"</s>"\r\na b☃{x}</s></s>\\中文é{x}{x}☃é☃null\x00 é😀\r\nhelloé\\中文 é😀nullnulla ba\n\tb😀\r\n😀中文☃\x00 null éa b😀\x00{"a": 1}é\x00\x00hello😀 \x1b[0m\x00é☃{x}null{x}  中文a\n\tbhellohello😀 ☃helloa\n\tb\x1b[0mé{"a": 1}中文☃helloa bé😀☃hellohelloa ba b\r\n中文\x00</s>"\\a ba\n\tb\x1b[0ma\n\tb\u200b☃\x00</s>a b\x1b[0m{x}nullé</s>☃\x1b[0m☃ \x00{"a": 1}☃\x1b[0ma b\x1b[0m{x}\u200b\r\n\x00中文 hello\\ \x00""a\n\tbhello\x1b[0m\x00é中文{"a": 1}éa\n\tb {x}a\n\tb😀\u200b\x1b[0ma\n\tbhello☃☃☃null\x1b[0m\u200b \x1b[0m\r\nnulla\n\tbhello{x}a b☃😀\x1b[0m\r\n\r\n </s>a bhello中文éhello</s>😀{x}中文\\\x1b[0m\x00☃{"a": 1}\u200b\u200bnull😀a\n\tb\x1b[0mnull\\\x1b[0ma b null</s>\x1b[0m\x1b[0m中文\x00é\x00a\n\tb中文a\n\tb\r\nnulla\n\tba bhello☃{x}\x00</s>a\n\tb{"a": 1}中文 \\\u200b</s>"\x1b[0m{x}☃中文中文\r\na b☃{"a": 1} a\n\tb"☃\x00\x00\r\na b\r\n{"a": 1}null{x}{x}a b😀中文{"a": 1}éhelloa\n\tba b😀\r\n\u200b\\\u200b"a b☃a\n\tba ba b</s>\r\nhello中文a b😀\x00nullnull </s>{"a": 1}{"a": 1}hello\x00\x1b[0m\u200b\r\na\n\tb{"a": 1}é☃ a b\x00nulla\n\tb</s>hello</s>😀 hellohello\r\nnull\x00{"a": 1}é {x}null {"a": 1}helloa b\x1b[0ma b\x00\u200b\r\n\x1b[0ma ba\n\tb\x1b[0m\r\n\r\n"helloa\n\tb\u200b\x1b[0m中文\x00hello\u200b😀é\r\n☃helloé中文\x00é\r\n\\\u200bhelloé', p1: str='a b') -> str:
    """Generated deterministic tool."""
    return p0 + p1


def r_1_0_t0(*, p0: int) -> int:
    """Generated deterministic tool."""
    return failed() if p0 < 0 else p0


def r_1_0_t1() -> int:
    """Generated deterministic tool."""
    return 2147483647 - -58


def r_1_1_t0(*, p0: int=4611686018427387904, p1: int=0) -> int:
    """Generated deterministic tool."""
    return p0 + p1


def r_1_1_t1(*, p0: str, p1: str='</s>') -> str:
    """Generated deterministic tool."""
    return p0 + p1


class E_r__entry(State): ...
class E_r__r_0_0__body(State): ...
class E_r__r_0_0__handler(State): ...
class E_r__r_0_0__done(State): ...
class E_r__r_0_0_0_0_0__done(State): ...
class E_r__r_0_0_0_0_1__body(State): ...
class E_r__r_0_0_0_0_1__done(State): ...
class E_r__r_0_0_0_0_1_0__done(State): ...
class E_r__r_0_0_0_1__done(State): ...
class E_r__r_0_0_1__left(State): ...
class E_r__r_0_0_1__right(State): ...
class E_r__r_0_0_1__done(State): ...
class E_r__r_0_0_1_0__body(State): ...
class E_r__r_0_0_1_0__done(State): ...
class E_r__r_0_0_1_0_0__done(State): ...
class E_r__r_0_0_1_1__body(State): ...
class E_r__r_0_0_1_1__done(State): ...
class E_r__r_0_0_1_1_0__done(State): ...
class E_r__r_0_1__body(State): ...
class E_r__r_0_1__done(State): ...
class E_r__r_0_1_0_0__body(State): ...
class E_r__r_0_1_0_0__done(State): ...
class E_r__r_0_1_0_0_0__left(State): ...
class E_r__r_0_1_0_0_0__right(State): ...
class E_r__r_0_1_0_0_0__done(State): ...
class E_r__r_0_1_0_0_0_0__done(State): ...
class E_r__r_0_1_0_0_0_1__done(State): ...
class E_r__r_0_1_0_1__done(State): ...
class E_r__r_1__body(State): ...
class E_r__r_1__handler(State): ...
class E_r__r_1__done(State): ...
class E_r__r_1_0__done(State): ...
class E_r__r_1_1__done(State): ...


class r_workflow(Workflow):
    pass


@step(workflow=r_workflow)
async def r__start(ev: StartEvent) -> E_r__entry:
    return E_r__entry(state=dict(ev.state), frames=[])


@step(workflow=r_workflow)
async def r__r_0_0__enter(ev: E_r__entry) -> E_r__r_0_0__body:
    return E_r__r_0_0__body(state=ev.state, frames=[*ev.frames, {"uid": "r.0.0", "state": ev.state, "activation": uuid4().hex}])


@step(workflow=r_workflow)
async def r__r_0_0_0_0_0__run(ev: E_r__r_0_0__body, ctx: Context) -> E_r__r_0_0_0_0_0__done:
    state = ev.state
    script = REPLIES["r.0.0.0.0.0"][seen.get("r.0.0.0.0.0", 0) % len(REPLIES["r.0.0.0.0.0"])]
    prompt = json.dumps({"flag": state["flag"], "text2": state["text2"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(script, prompt, {"t0": r_0_0_0_0_0_t0, "t1": r_0_0_0_0_0_t1}, "none", loop="workflow")
    seen["r.0.0.0.0.0"] = seen.get("r.0.0.0.0.0", 0) + 1
    state = {**state, "text2": text}
    ctx.write_event_to_stream(Progress(uid="r.0.0.0.0.0", state=state))
    return E_r__r_0_0_0_0_0__done(state=state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_0_0_0_1__start(ev: E_r__r_0_0_0_0_0__done) -> E_r__r_0_0_0_0_1__body | E_r__r_0_0_0_0_1__done:
    return E_r__r_0_0_0_0_1__body(state=ev.state, frames=[*ev.frames, {"uid": "r.0.0.0.0.1", "count": 0}])


@step(workflow=r_workflow)
async def r__r_0_0_0_0_1_0__run(ev: E_r__r_0_0_0_0_1__body, ctx: Context) -> E_r__r_0_0_0_0_1_0__done:
    state = ev.state
    if reply("r.0.0.0.0.1.0"):
        raise Failure("r.0.0.0.0.1.0")
    state = {**state, "x": state["x"]}
    ctx.write_event_to_stream(Progress(uid="r.0.0.0.0.1.0", state=state))
    return E_r__r_0_0_0_0_1_0__done(state=state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_0_0_0_1__tick(ev: E_r__r_0_0_0_0_1_0__done) -> E_r__r_0_0_0_0_1__body | E_r__r_0_0_0_0_1__done:
    outer, frame = ev.frames[:-1], ev.frames[-1]
    count = frame["count"] + 1
    if count < 1:
        return E_r__r_0_0_0_0_1__body(state=ev.state, frames=[*outer, {**frame, "count": count}])
    return E_r__r_0_0_0_0_1__done(state=ev.state, frames=outer)


@step(workflow=r_workflow)
async def r__r_0_0_0_1__run(ev: E_r__r_0_0_0_0_1__done, ctx: Context) -> E_r__r_0_0_0_1__done:
    state = ev.state
    if reply("r.0.0.0.1"):
        raise Failure("r.0.0.0.1")
    state = {**state, "x": state["x"]}
    ctx.write_event_to_stream(Progress(uid="r.0.0.0.1", state=state))
    return E_r__r_0_0_0_1__done(state=state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_0_1__fork(ctx: Context, ev: E_r__r_0_0__handler) -> E_r__r_0_0_1__left | E_r__r_0_0_1__right | None:
    frames = ev.frames
    for branch in (E_r__r_0_0_1__left, E_r__r_0_0_1__right):
        ctx.send_event(branch(state=ev.state, frames=frames))


@step(workflow=r_workflow)
async def r__r_0_0_1_0__start(ev: E_r__r_0_0_1__left) -> E_r__r_0_0_1_0__body | E_r__r_0_0_1_0__done:
    return E_r__r_0_0_1_0__body(state=ev.state, frames=[*ev.frames, {"uid": "r.0.0.1.0", "count": 0}])


@step(workflow=r_workflow)
async def r__r_0_0_1_0_0__run(ev: E_r__r_0_0_1_0__body, heap: Annotated[SimpleKVStore, Resource(opened)], ctx: Context) -> E_r__r_0_0_1_0_0__done:
    state = ev.state
    await heap.aput('["other","a"]', {"value": state["flag2"]}, collection="agentsmith")
    state = dict(state)
    ctx.write_event_to_stream(Progress(uid="r.0.0.1.0.0", state=state))
    return E_r__r_0_0_1_0_0__done(state=state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_0_1_0__tick(ev: E_r__r_0_0_1_0_0__done) -> E_r__r_0_0_1_0__body | E_r__r_0_0_1_0__done:
    outer, frame = ev.frames[:-1], ev.frames[-1]
    count = frame["count"] + 1
    if count < 1:
        return E_r__r_0_0_1_0__body(state=ev.state, frames=[*outer, {**frame, "count": count}])
    return E_r__r_0_0_1_0__done(state=ev.state, frames=outer)


@step(workflow=r_workflow)
async def r__r_0_0_1_1__start(ev: E_r__r_0_0_1__right) -> E_r__r_0_0_1_1__body | E_r__r_0_0_1_1__done:
    return E_r__r_0_0_1_1__body(state=ev.state, frames=[*ev.frames, {"uid": "r.0.0.1.1", "count": 0}])


@step(workflow=r_workflow)
async def r__r_0_0_1_1_0__run(ev: E_r__r_0_0_1_1__body, ctx: Context) -> E_r__r_0_0_1_1_0__done:
    state = ev.state
    script = REPLIES["r.0.0.1.1.0"][seen.get("r.0.0.1.1.0", 0) % len(REPLIES["r.0.0.1.1.0"])]
    prompt = json.dumps({"text": state["text"], "x2": state["x2"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(script, prompt, {"t0": r_0_0_1_1_0_t0, "t1": r_0_0_1_1_0_t1}, "forward", loop="workflow")
    seen["r.0.0.1.1.0"] = seen.get("r.0.0.1.1.0", 0) + 1
    state = {**state, "text2": text}
    ctx.write_event_to_stream(Progress(uid="r.0.0.1.1.0", state=state))
    return E_r__r_0_0_1_1_0__done(state=state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_0_1_1__tick(ev: E_r__r_0_0_1_1_0__done) -> E_r__r_0_0_1_1__body | E_r__r_0_0_1_1__done:
    outer, frame = ev.frames[:-1], ev.frames[-1]
    count = frame["count"] + 1
    if count < 3:
        return E_r__r_0_0_1_1__body(state=ev.state, frames=[*outer, {**frame, "count": count}])
    return E_r__r_0_0_1_1__done(state=ev.state, frames=outer)


@step(workflow=r_workflow)
async def r__r_0_0_1__join(first: E_r__r_0_0_1_0__done, second: E_r__r_0_0_1_1__done) -> E_r__r_0_0_1__done:
    return E_r__r_0_0_1__done(state=joined([first.state, second.state], [(), ('text2',)]), frames=first.frames)


@step(workflow=r_workflow)
async def r__r_0_0__leave(ev: E_r__r_0_0_0_1__done | E_r__r_0_0_1__done) -> E_r__r_0_0__done:
    frames = ev.frames[:-1] if isinstance(ev, E_r__r_0_0_0_1__done) else ev.frames
    return E_r__r_0_0__done(state=ev.state, frames=frames)


@step(workflow=r_workflow)
async def r__r_0_1__start(ev: E_r__r_0_0__done) -> E_r__r_0_1__body | E_r__r_0_1__done:
    return E_r__r_0_1__body(state=ev.state, frames=[*ev.frames, {"uid": "r.0.1", "count": 0}])


@step(workflow=r_workflow)
async def r__r_0_1_0_0__start(ev: E_r__r_0_1__body) -> E_r__r_0_1_0_0__body | E_r__r_0_1_0_0__done:
    return E_r__r_0_1_0_0__body(state=ev.state, frames=[*ev.frames, {"uid": "r.0.1.0.0", "count": 0}])


@step(workflow=r_workflow)
async def r__r_0_1_0_0_0__fork(ctx: Context, ev: E_r__r_0_1_0_0__body) -> E_r__r_0_1_0_0_0__left | E_r__r_0_1_0_0_0__right | None:
    frames = ev.frames
    for branch in (E_r__r_0_1_0_0_0__left, E_r__r_0_1_0_0_0__right):
        ctx.send_event(branch(state=ev.state, frames=frames))


@step(workflow=r_workflow)
async def r__r_0_1_0_0_0_0__run(ev: E_r__r_0_1_0_0_0__left, heap: Annotated[SimpleKVStore, Resource(opened)], ctx: Context) -> E_r__r_0_1_0_0_0_0__done:
    state = ev.state
    item = await heap.aget('["other","a"]', collection="agentsmith")
    state = {**state, "flag3": True if item is None else item["value"]}
    ctx.write_event_to_stream(Progress(uid="r.0.1.0.0.0.0", state=state))
    return E_r__r_0_1_0_0_0_0__done(state=state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_1_0_0_0_1__run(ev: E_r__r_0_1_0_0_0__right, heap: Annotated[SimpleKVStore, Resource(opened)], ctx: Context) -> E_r__r_0_1_0_0_0_1__done:
    state = ev.state
    item = await heap.aget('["shared","a"]', collection="agentsmith")
    state = {**state, "result": -7 if item is None else item["value"]}
    ctx.write_event_to_stream(Progress(uid="r.0.1.0.0.0.1", state=state))
    return E_r__r_0_1_0_0_0_1__done(state=state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_1_0_0_0__join(first: E_r__r_0_1_0_0_0_0__done, second: E_r__r_0_1_0_0_0_1__done) -> E_r__r_0_1_0_0_0__done:
    return E_r__r_0_1_0_0_0__done(state=joined([first.state, second.state], [('flag3',), ('result',)]), frames=first.frames)


@step(workflow=r_workflow)
async def r__r_0_1_0_0__tick(ev: E_r__r_0_1_0_0_0__done) -> E_r__r_0_1_0_0__body | E_r__r_0_1_0_0__done:
    outer, frame = ev.frames[:-1], ev.frames[-1]
    count = frame["count"] + 1
    if count < 1:
        return E_r__r_0_1_0_0__body(state=ev.state, frames=[*outer, {**frame, "count": count}])
    return E_r__r_0_1_0_0__done(state=ev.state, frames=outer)


@step(workflow=r_workflow)
async def r__r_0_1_0_1__run(ev: E_r__r_0_1_0_0__done, ctx: Context) -> E_r__r_0_1_0_1__done:
    state = ev.state
    state = {**state, "size": str(state["result"])}
    ctx.write_event_to_stream(Progress(uid="r.0.1.0.1", state=state))
    return E_r__r_0_1_0_1__done(state=state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_1__tick(ev: E_r__r_0_1_0_1__done) -> E_r__r_0_1__body | E_r__r_0_1__done:
    outer, frame = ev.frames[:-1], ev.frames[-1]
    count = frame["count"] + 1
    if count < 3:
        return E_r__r_0_1__body(state=ev.state, frames=[*outer, {**frame, "count": count}])
    return E_r__r_0_1__done(state=ev.state, frames=outer)


@step(workflow=r_workflow)
async def r__r_1__enter(ev: E_r__r_0_1__done) -> E_r__r_1__body:
    return E_r__r_1__body(state=ev.state, frames=[*ev.frames, {"uid": "r.1", "state": ev.state, "activation": uuid4().hex}])


@step(workflow=r_workflow)
async def r__r_1_0__run(ev: E_r__r_1__body, ctx: Context) -> E_r__r_1_0__done:
    state = ev.state
    script = REPLIES["r.1.0"][seen.get("r.1.0", 0) % len(REPLIES["r.1.0"])]
    prompt = json.dumps({"flag": state["flag"], "flag2": state["flag2"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(script, prompt, {"t0": r_1_0_t0, "t1": r_1_0_t1}, "none", loop="workflow")
    seen["r.1.0"] = seen.get("r.1.0", 0) + 1
    state = {**state, "text2": text}
    ctx.write_event_to_stream(Progress(uid="r.1.0", state=state))
    return E_r__r_1_0__done(state=state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_1_1__run(ev: E_r__r_1__handler, ctx: Context) -> E_r__r_1_1__done:
    state = ev.state
    script = REPLIES["r.1.1"][seen.get("r.1.1", 0) % len(REPLIES["r.1.1"])]
    prompt = json.dumps({"flag": state["flag"], "flag2": state["flag2"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(script, prompt, {"t0": r_1_1_t0, "t1": r_1_1_t1}, "forward", loop="workflow")
    seen["r.1.1"] = seen.get("r.1.1", 0) + 1
    state = {**state, "text2": text}
    ctx.write_event_to_stream(Progress(uid="r.1.1", state=state))
    return E_r__r_1_1__done(state=state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_1__leave(ev: E_r__r_1_0__done | E_r__r_1_1__done) -> E_r__r_1__done:
    frames = ev.frames[:-1] if isinstance(ev, E_r__r_1_0__done) else ev.frames
    return E_r__r_1__done(state=ev.state, frames=frames)


@step(workflow=r_workflow)
async def r__stop(ev: E_r__r_1__done) -> StopEvent:
    return StopEvent(result=ev.state)


@catch_error(for_steps=['r__r_0_0_0_0_0__run', 'r__r_0_0_0_0_1__start', 'r__r_0_0_0_0_1_0__run', 'r__r_0_0_0_0_1__tick', 'r__r_0_0_0_1__run'], max_recoveries=9)
async def r__r_0_0__caught(ctx: Context, ev: StepFailedEvent) -> E_r__r_0_0__handler:
    if not isinstance(ev.exception, Failure):
        raise ev.exception
    frames = ev.input_event.frames
    position = max(index for index, frame in enumerate(frames) if frame.get("uid") == "r.0.0")
    handled = await ctx.store.get("agentsmith:recovered", default=[])
    if frames[position]["activation"] in handled:  # A sibling failed in the same activation.
        return None
    await ctx.store.set("agentsmith:recovered", [*handled, frames[position]["activation"]])
    return E_r__r_0_0__handler(state=frames[position]["state"], frames=frames[:position])


r_workflow.add_step(r__r_0_0__caught)


@catch_error(for_steps=['r__r_1_0__run'], max_recoveries=9)
async def r__r_1__caught(ctx: Context, ev: StepFailedEvent) -> E_r__r_1__handler:
    if not isinstance(ev.exception, Failure):
        raise ev.exception
    frames = ev.input_event.frames
    position = max(index for index, frame in enumerate(frames) if frame.get("uid") == "r.1")
    handled = await ctx.store.get("agentsmith:recovered", default=[])
    if frames[position]["activation"] in handled:  # A sibling failed in the same activation.
        return None
    await ctx.store.set("agentsmith:recovered", [*handled, frames[position]["activation"]])
    return E_r__r_1__handler(state=frames[position]["state"], frames=frames[:position])


r_workflow.add_step(r__r_1__caught)


def build():
    """The workflow, as it is built at the start and again after a restart."""
    return r_workflow(timeout=None, skip_graph_checks=set(get_args(WorkflowGraphCheck)), num_concurrent_runs=1)


async def call(value):
    """One call: a run of the workflow, from the call's state to its result."""
    global handler
    handler = workflow.run(state=dict(value))
    return await handler


CALLS = [{'flag': False, 'flag2': True, 'text': 'a b😀☃ a b</s> a b中文\u200b☃\x00"\\{x}中文</s></s>{x}\u200b</s>{"a": 1}{x}\x1b[0ma\n\tb😀☃\x00nulla\n\tb\x00\x1b[0m\r\nhello中文☃{"a": 1}{"a": 1}é{x}hello中文\x1b[0m\x1b[0ma\n\tb\u200b\\ null</s>a ba béhello😀😀a ba bhello\x00é\x00\x00a\n\tbhello{x}\x1b[0ma\n\tb\x1b[0m{"a": 1}{"a": 1}\r\n😀</s>\\{x}😀\\{x}{x}"中文\\</s>中文 é\x1b[0m{x}</s>☃\x00\x00\x1b[0m  \r\na ba\n\tb\x1b[0m" {x}\x00null\x00中文"a b\x00\x1b[0m\\ \r\n\x1b[0m{"a": 1}\u200b😀中文\x1b[0m☃helloa\n\tb☃null \r\n\x00"\\null{"a": 1}{x}\u200b"\u200b\r\n\u200b\x00\u200bhello😀😀\x00 中文\u200b\u200b{x}hello"a b\r\n\r\nnull中文{"a": 1} \x1b[0mé\\中文 \r\na\n\tb中文"\\a b中文中文\r\nhelloé\x1b[0m"\r\na bé null"中文a\n\tb{"a": 1}null\\{"a": 1}{"a": 1}😀\x00{x}a\n\tb\x1b[0m😀\x1b[0mhello\x1b[0m\u200b中文"a b{x}\\😀a\n\tbé\u200b☃a\n\tba b中文\r\n😀\u200b☃\u200ba\n\tb\x00a b{"a": 1}a b{x}\u200b \x1b[0m null\x1b[0m\x1b[0m\x1b[0ma ba b\x1b[0m中文\u200b\r\nhello\r\n </s>中文😀😀nullhello \r\n  \u200b{"a": 1}hello\r\n☃\\☃\x00中文a\n\tb\x00\x1b[0mhello\r\n\\\r\nhello\x1b[0m{x}a\n\tb\\\x1b[0ma b\r\nnull中文{x}中文éa bhello\\"\r\n\x1b[0m中文中文helloa\n\tb\\éhelloa\n\tba b\u200ba ba\n\tbé 中文\u200b"\x00helloa\n\tb"{x}\x1b[0m😀\\"</s>"a b hello{"a": 1}null\x1b[0m😀😀a\n\tb\u200b éa\n\tb\\\u200bé\r\n{"a": 1}a bhelloa b\r\n\x00hello"\x00a\n\tb\x1b[0mnull\\"{"a": 1}\x1b[0ménullhello\u200b中文', 'text2': ' ', 'x': 47, 'x2': 2147483647, 'x3': 9007199254740993}, {'flag': True, 'flag2': True, 'text': '"', 'text2': 'é', 'x': 9007199254740993, 'x2': -2, 'x3': 54}, {'flag': True, 'flag2': True, 'text': '"', 'text2': 'é', 'x': 9007199254740993, 'x2': -2, 'x3': 54}]
CELLS = [(['other', 'a'], '["other","a"]'), (['shared', 'a'], '["shared","a"]')]  # The heap's cells, by address.
observed = {"outputs": [], "failure": None}
workflow = handler = None


async def main():
    """The calls in order."""
    global workflow
    workflow = build()
    for index, value in enumerate(CALLS):
        try:
            result = await call(value)
        except Failure as failure:  # The workflow fails by design; no later call is made.
            observed["failure"] = [index, [str(failure)]]
            break
        observed["outputs"].append(result)


asyncio.run(main())
observed["heap"] = [[address, item["value"]] for address, cell in CELLS
                    if (item := store.get(cell, collection="agentsmith")) is not None]
observed["replies"] = dict(sorted(seen.items()))
EXPECTED = {'outputs': [{'flag': False, 'flag2': True, 'text': 'a b😀☃ a b</s> a b中文\u200b☃\x00"\\{x}中文</s></s>{x}\u200b</s>{"a": 1}{x}\x1b[0ma\n\tb😀☃\x00nulla\n\tb\x00\x1b[0m\r\nhello中文☃{"a": 1}{"a": 1}é{x}hello中文\x1b[0m\x1b[0ma\n\tb\u200b\\ null</s>a ba béhello😀😀a ba bhello\x00é\x00\x00a\n\tbhello{x}\x1b[0ma\n\tb\x1b[0m{"a": 1}{"a": 1}\r\n😀</s>\\{x}😀\\{x}{x}"中文\\</s>中文 é\x1b[0m{x}</s>☃\x00\x00\x1b[0m  \r\na ba\n\tb\x1b[0m" {x}\x00null\x00中文"a b\x00\x1b[0m\\ \r\n\x1b[0m{"a": 1}\u200b😀中文\x1b[0m☃helloa\n\tb☃null \r\n\x00"\\null{"a": 1}{x}\u200b"\u200b\r\n\u200b\x00\u200bhello😀😀\x00 中文\u200b\u200b{x}hello"a b\r\n\r\nnull中文{"a": 1} \x1b[0mé\\中文 \r\na\n\tb中文"\\a b中文中文\r\nhelloé\x1b[0m"\r\na bé null"中文a\n\tb{"a": 1}null\\{"a": 1}{"a": 1}😀\x00{x}a\n\tb\x1b[0m😀\x1b[0mhello\x1b[0m\u200b中文"a b{x}\\😀a\n\tbé\u200b☃a\n\tba b中文\r\n😀\u200b☃\u200ba\n\tb\x00a b{"a": 1}a b{x}\u200b \x1b[0m null\x1b[0m\x1b[0m\x1b[0ma ba b\x1b[0m中文\u200b\r\nhello\r\n </s>中文😀😀nullhello \r\n  \u200b{"a": 1}hello\r\n☃\\☃\x00中文a\n\tb\x00\x1b[0mhello\r\n\\\r\nhello\x1b[0m{x}a\n\tb\\\x1b[0ma b\r\nnull中文{x}中文éa bhello\\"\r\n\x1b[0m中文中文helloa\n\tb\\éhelloa\n\tba b\u200ba ba\n\tbé 中文\u200b"\x00helloa\n\tb"{x}\x1b[0m😀\\"</s>"a b hello{"a": 1}null\x1b[0m😀😀a\n\tb\u200b éa\n\tb\\\u200bé\r\n{"a": 1}a bhelloa b\r\n\x00hello"\x00a\n\tb\x1b[0mnull\\"{"a": 1}\x1b[0ménullhello\u200b中文', 'text2': '[null, 2147483705, true, null]', 'x': 47, 'x2': 2147483647, 'x3': 9007199254740993, 'flag3': True, 'result': -7, 'size': '-7'}, {'flag': True, 'flag2': True, 'text': '"', 'text2': '[2147483705, 2147483705, 2147483705, true, true, null, 9223372036854775807, 2]', 'x': 9007199254740993, 'x2': -2, 'x3': 54, 'flag3': True, 'result': -7, 'size': '-7'}, {'flag': True, 'flag2': True, 'text': '"', 'text2': '[2147483705, true, true, 2147483705, 0, 2147483705]', 'x': 9007199254740993, 'x2': -2, 'x3': 54, 'flag3': True, 'result': -7, 'size': '-7'}], 'failure': None, 'replies': {'r.0.0.0.0.0': 3, 'r.0.0.0.0.1.0': 3, 'r.0.0.0.1': 1, 'r.0.0.1.1.0': 6, 'r.1.0': 3}, 'heap': [[['other', 'a'], True]]}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
