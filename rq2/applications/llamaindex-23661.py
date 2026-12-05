# A test case of α-Smith on llamaindex 2.26.1: finding.
# Observed: the run ends as ok, and differs from the expected one below.

import asyncio
import functools
import hashlib
import json
from typing import Annotated

from llama_index.core.agent.workflow import AgentWorkflow, FunctionAgent, ReActAgent
from llama_index.core.base.llms.types import ToolCallBlock
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.llms.mock import MockFunctionCallingLLM
from llama_index.core.tools import FunctionTool
from workflows import Context, Workflow, step
from workflows.collect import Collect, Take
from workflows.errors import WorkflowCancelledByUser
from workflows.events import Event, HumanResponseEvent, InputRequiredEvent, StartEvent, StopEvent, WorkflowIdleEvent
from workflows.plugins import basic_runtime


REPLIES = {'r.0.0.0.0': [{'answer': [{'call': 'c0'}, {'call': 'c1'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't1'}], [{'args': {'p0': 43}, 'id': 'c1', 'name': 't0'}]]}, {'answer': [{'call': 'c0'}, {'call': 'c2'}, {'call': 'c1'}], 'turns': [[{'args': {'p0': -3}, 'id': 'c0', 'name': 't0'}, {'args': {'p0': -2147483648}, 'id': 'c1', 'name': 't0'}, {'args': {'p0': -9007199254740993}, 'id': 'c2', 'name': 't0'}]]}], 'r.0.0.0.1.0': [9223372036854775807, -2147483648], 'r.0.0.1': [{'answer': [{'call': 'c1'}, {'call': 'c0'}], 'turns': [[{'args': {'p0': -42}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't1'}]]}], 'r.1.0': [-84, -2147483648, -86], 'r.1.1': [{'answer': [{'call': 'c1'}, {'call': 'c2'}, {'call': 'c4'}, {'call': 'c0'}, {'call': 'c3'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}, {'args': {'p0': 2}, 'id': 'c1', 'name': 't1'}, {'args': {'p0': 2147483647}, 'id': 'c2', 'name': 't1'}], [{'args': {'p0': -7}, 'id': 'c3', 'name': 't1'}, {'args': {}, 'id': 'c4', 'name': 't0'}]]}, {'answer': [{'call': 'c1'}, {'field': 'x3'}, {'field': 'x3'}, {'call': 'c0'}, {'call': 'c2'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}], [{'args': {}, 'id': 'c1', 'name': 't0'}, {'args': {'p0': 1}, 'id': 'c2', 'name': 't1'}]]}]}  # What the environment answers each node, in order, cycling.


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


SEED = '176bfc938dd9c902'  # Fixes the waits of this application's schedule.


RUNS: dict = {}  # How often a node ran on a state.


def wait(uid, state):
    """A short wait before a node runs, so that tasks interleave differently: fixed by the node, its state and how
    often it ran on that state."""
    key = f"{SEED}:{uid}:{json.dumps(state, sort_keys=True)}"
    RUNS[key] = RUNS.get(key, 0) + 1
    return (0.0, 0.0, 0.001, 0.003, 0.01)[hashlib.sha256(f"{key}:{RUNS[key]}".encode()).digest()[0] % 5]


class State(Event):
    """What the steps pass on: the state, and the frames of the loops, maps, fan-outs and recoveries around the
    step (an iteration's count, an instance's position, an activation's identity, the state a recovery began with)."""
    state: dict
    frames: list


class Ask(InputRequiredEvent):
    """A request for its node's reply; `waiter` names this activation of the node."""
    uid: str
    waiter: str


class Answer(HumanResponseEvent):
    waiter: str
    value: int


class Progress(Event):
    """An atom's report of the state it produced, written to the run's event stream."""
    uid: str
    state: dict


def waiter(uid, frames):
    """The identity of one activation of a request: its node, and the iteration of every loop around it."""
    return ".".join([uid, *(str(frame["count"]) for frame in frames if "count" in frame)])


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


def r_0_0_0_0_t0(*, p0: int) -> int:
    """Generated deterministic tool."""
    return -9007199254740993 - p0


def r_0_0_0_0_t1() -> int:
    """Generated deterministic tool."""
    return -24 - 4611686018427387904


def tool_r_0_0_0_1_1(*, p0: str='中文', p1: str) -> str:
    """Generated deterministic tool."""
    return p0 + p1


def r_0_0_1_t0(*, p0: int=61) -> bool:
    """Generated deterministic tool."""
    return p0 < p0


def r_0_0_1_t1() -> bool:
    """Generated deterministic tool."""
    return 2 < 9007199254740993


def tool_r_0_1(*, p0: str) -> int:
    """Generated deterministic tool."""
    return len(p0)


def r_1_1_t0() -> int:
    """Generated deterministic tool."""
    return -79 + 93


def r_1_1_t1(*, p0: int) -> int:
    """Generated deterministic tool."""
    return failed() if p0 < 0 else p0


class E_r__entry(State): ...
class E_r__r__left(State): ...
class E_r__r__right(State): ...
class E_r__r__done(State): ...
class E_r__r_0_0__left(State): ...
class E_r__r_0_0__right(State): ...
class E_r__r_0_0__done(State): ...
class E_r__r_0_0_0_0__done(State): ...
class E_r__r_0_0_0_1_0__done(State): ...
class E_r__r_0_0_0_1_1__done(State): ...
class E_r__r_0_0_1__done(State): ...
class E_r__r_0_1__done(State): ...
class E_r__r_1_0__done(State): ...
class E_r__r_1_1__done(State): ...


class r_workflow(Workflow):
    pass


@step(workflow=r_workflow)
async def r__start(ev: StartEvent) -> E_r__entry:
    return E_r__entry(state=dict(ev.state), frames=[])


@step(workflow=r_workflow)
async def r__r__fork(ev: E_r__entry) -> list[E_r__r__left | E_r__r__right]:
    return [E_r__r__left(state=ev.state, frames=ev.frames), E_r__r__right(state=ev.state, frames=ev.frames)]


@step(workflow=r_workflow)
async def r__r_0_0__fork(ev: E_r__r__left) -> list[E_r__r_0_0__left | E_r__r_0_0__right]:
    return [E_r__r_0_0__left(state=ev.state, frames=ev.frames), E_r__r_0_0__right(state=ev.state, frames=ev.frames)]


@step(workflow=r_workflow)
async def r__r_0_0_0_0__run(ev: E_r__r_0_0__left, ctx: Context) -> E_r__r_0_0_0_0__done:
    state = ev.state
    await asyncio.sleep(wait("r.0.0.0.0", state))
    script = REPLIES["r.0.0.0.0"][seen.get("r.0.0.0.0", 0) % len(REPLIES["r.0.0.0.0"])]
    prompt = json.dumps({"flag": state["flag"], "x": state["x"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(script, prompt, {"t0": r_0_0_0_0_t0, "t1": r_0_0_0_0_t1}, "shift_int", streaming=False)
    seen["r.0.0.0.0"] = seen.get("r.0.0.0.0", 0) + 1
    state = {**state, "size": text}
    ctx.write_event_to_stream(Progress(uid="r.0.0.0.0", state=state))
    return E_r__r_0_0_0_0__done(state=state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_0_0_1_0__run(ctx: Context, ev: E_r__r_0_0_0_0__done) -> E_r__r_0_0_0_1_0__done:
    key = waiter("r.0.0.0.1.0", ev.frames)
    answer = await ctx.wait_for_event(Answer, waiter_event=Ask(uid="r.0.0.0.1.0", waiter=key), waiter_id=key,
                                      requirements={"waiter": key}, timeout=3600.0)
    state = ev.state
    await asyncio.sleep(wait("r.0.0.0.1.0", state))
    return E_r__r_0_0_0_1_0__done(state={**state, "slot": answer.value}, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_0_0_1_1__run(ev: E_r__r_0_0_0_1_0__done, ctx: Context) -> E_r__r_0_0_0_1_1__done:
    state = ev.state
    await asyncio.sleep(wait("r.0.0.0.1.1", state))
    tool = FunctionTool.from_defaults(fn=tool_r_0_0_0_1_1, name="tool_r_0_0_0_1_1", description="Generated deterministic tool.")
    output = await tool.acall(p0=state["text"], p1=state["text2"])
    state = {**state, "flag2": output.raw_output}
    ctx.write_event_to_stream(Progress(uid="r.0.0.0.1.1", state=state))
    return E_r__r_0_0_0_1_1__done(state=state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_0_1__run(ev: E_r__r_0_0__right, ctx: Context) -> E_r__r_0_0_1__done:
    state = ev.state
    await asyncio.sleep(wait("r.0.0.1", state))
    script = REPLIES["r.0.0.1"][seen.get("r.0.0.1", 0) % len(REPLIES["r.0.0.1"])]
    prompt = json.dumps({"text": state["text"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(script, prompt, {"t0": r_0_0_1_t0, "t1": r_0_0_1_t1}, "shift_int", streaming=False)
    seen["r.0.0.1"] = seen.get("r.0.0.1", 0) + 1
    state = {**state, "text": text}
    ctx.write_event_to_stream(Progress(uid="r.0.0.1", state=state))
    return E_r__r_0_0_1__done(state=state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_0__join(events: Annotated[list[E_r__r_0_0_0_1_1__done | E_r__r_0_0_1__done], Collect(Take(2))]) -> E_r__r_0_0__done:
    branches = {type(item): item for item in events}
    state = joined([branches[E_r__r_0_0_0_1_1__done].state, branches[E_r__r_0_0_1__done].state], [('size', 'slot', 'flag2'), ('text',)])
    return E_r__r_0_0__done(state=state, frames=branches[E_r__r_0_0_0_1_1__done].frames)


@step(workflow=r_workflow)
async def r__r_0_1__run(ev: E_r__r_0_0__done, ctx: Context) -> E_r__r_0_1__done:
    state = ev.state
    await asyncio.sleep(wait("r.0.1", state))
    tool = FunctionTool.from_defaults(fn=tool_r_0_1, name="tool_r_0_1", description="Generated deterministic tool.")
    output = await tool.acall(p0='☃')
    state = {**state, "x2": output.raw_output}
    ctx.write_event_to_stream(Progress(uid="r.0.1", state=state))
    return E_r__r_0_1__done(state=state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_1_0__run(ctx: Context, ev: E_r__r__right) -> E_r__r_1_0__done:
    key = waiter("r.1.0", ev.frames)
    answer = await ctx.wait_for_event(Answer, waiter_event=Ask(uid="r.1.0", waiter=key), waiter_id=key,
                                      requirements={"waiter": key}, timeout=3600.0)
    state = ev.state
    await asyncio.sleep(wait("r.1.0", state))
    return E_r__r_1_0__done(state={**state, "x3": answer.value}, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_1_1__run(ev: E_r__r_1_0__done, ctx: Context) -> E_r__r_1_1__done:
    state = ev.state
    await asyncio.sleep(wait("r.1.1", state))
    script = REPLIES["r.1.1"][seen.get("r.1.1", 0) % len(REPLIES["r.1.1"])]
    prompt = json.dumps({"x": state["x"], "x3": state["x3"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(script, prompt, {"t0": r_1_1_t0, "t1": r_1_1_t1}, "zero", streaming=False)
    seen["r.1.1"] = seen.get("r.1.1", 0) + 1
    state = {**state, "result": text}
    ctx.write_event_to_stream(Progress(uid="r.1.1", state=state))
    return E_r__r_1_1__done(state=state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r__join(events: Annotated[list[E_r__r_0_1__done | E_r__r_1_1__done], Collect(Take(2))]) -> E_r__r__done:
    branches = {type(item): item for item in events}
    state = joined([branches[E_r__r_0_1__done].state, branches[E_r__r_1_1__done].state], [('size', 'slot', 'flag2', 'text', 'x2'), ('x3', 'result')])
    return E_r__r__done(state=state, frames=branches[E_r__r_0_1__done].frames)


@step(workflow=r_workflow)
async def r__stop(ev: E_r__r__done) -> StopEvent:
    return StopEvent(result=ev.state)


def build():
    """The workflow, as it is built at the start and again after a restart."""
    return r_workflow(timeout=3600.0, disable_validation=True)


async def asked(stream):
    """The next requests in a run's event stream, once the run is idle; none once the stream ends."""
    asks = []
    async for item in stream:
        if isinstance(item, Ask):
            asks.append(item)
        elif isinstance(item, WorkflowIdleEvent) and asks:
            return asks
    return asks


async def call(value):
    """One call: a run of the workflow, from the call's state to its result."""
    global workflow, handler, saved, start
    start = None
    handler = workflow.run(state=dict(value))
    stream = handler.stream_events(expose_internal=True)
    while True:
        if not (asks := await asked(stream)):
            return await handler
        answers = [Answer(waiter=ask.waiter, value=reply(ask.uid)) for ask in asks]
        state = basic_runtime.state_checkpoint(handler.run_id).to_dict()
        await handler.cancel_run()
        try:  # A run that failed before it was cancelled fails the call.
            await handler
        except (WorkflowCancelledByUser, asyncio.CancelledError):
            pass
        workflow = build()  # As after a restart: only what was saved survives.
        records = [record async for record in basic_runtime.journal(handler.run_id)]
        context = basic_runtime.restore(workflow, start, records).to_dict(include_state=False)
        saved = start = {**context, "state": state}
        handler = workflow.run(ctx=Context.from_dict(workflow, saved))
        stream = handler.stream_events(expose_internal=True)
        for answer in answers:
            handler.ctx.send_event(answer)


CALLS = [{'flag': True, 'text': '\r\n', 'text2': '"', 'x': 9223372036854775807}, {'flag': True, 'text': 'hello', 'text2': 'a\n\tb', 'x': 2}, {'flag': True, 'text': 'hello', 'text2': 'a\n\tb', 'x': 2}, {'flag': False, 'text': '☃中文 \x1b[0m\\ hellohellonullhelloa b\\a b ☃\\\x00a\n\tb😀hello{x}☃\x00a ba\n\tba b"{x}☃éé中文\x1b[0m\x00"{"a": 1}a b 中文😀hello\x1b[0m\\a\n\tb\x1b[0mhello{"a": 1}{x}null\x00\x1b[0ma ba b"</s>\u200ba b\x00a\n\tb☃\u200b\x1b[0m</s>中文\x00a b\r\na b\x1b[0m\r\n\r\n中文\r\n{"a": 1}\x1b[0m\\hello\x00a b\x1b[0mé😀\x1b[0m\x00{x}é\x1b[0m</s>é\x00😀☃\r\n😀</s> a\n\tbhello中文a\n\tb\x00hello\r\n"a\n\tb"é😀a\n\tbhello\\{x}é\x00{x}a bé"\u200ba\n\tb\x1b[0m{"a": 1}"\x1b[0m\u200b\r\n{x}\x00hello</s>\x00a\n\tb\x00{"a": 1}{x}\x00  ☃{"a": 1}"{x}\r\n{"a": 1}\r\n\\\x1b[0m</s>a b  "\\{x}éa b😀\u200b☃\r\n☃😀{"a": 1}a ba bé{x}\\  "{"a": 1} a ba b\u200b{x}hellohello{"a": 1}{x}\x00中文null\x00😀"\x1b[0m\x00\r\n\\\x1b[0m\r\n"\\</s>hello中文 é\u200b☃</s>a\n\tbhello\r\né\u200bhelloa b\x1b[0m\x1b[0m😀{x}a b😀\\null"😀\u200b\x00😀null\x00\x00\\☃é{x}☃{"a": 1}"😀 null</s> {x}😀\u200b\x1b[0m \r\né\r\nnull😀a b\x00{x} a\n\tb\r\na b hello☃a b😀éhelloa bénull☃a\n\tbhello{x}\u200b </s>\r\n"a b{"a": 1}\x00中文é\x1b[0m☃hellonull"\x1b[0méhello\x1b[0m\x00</s>a\n\tbnullnulla\n\tba bhellonull" \r\n\u200b\x00{"a": 1}\x1b[0méhello中文{x}éa\n\tb☃\u200béa bhello {"a": 1}\\</s>\x1b[0ma b😀a\n\tb\r\n{"a": 1} </s>\\中文\x00{x}a\n\tb☃\r\nnull\x00{"a": 1}\x1b[0m\x00"{"a": 1}中文a\n\tb\x1b[0m\x1b[0m\x1b[0m中文a bnull</s>{x}éé☃</s>é {x}"\x1b[0m😀😀\u200ba\n\tb "{x}{"a": 1}{x}中文éé中文 中文\r\n\x00hellohello\u200b\x00\u200b \x1b[0ma b😀😀</s>a\n\tb"\x1b[0m{"a": 1}a b</s>{"a": 1}\u200b☃☃\x1b[0m\x1b[0mhellonull{x}hello\r\n\x1b[0mhello"{"a": 1}中文nullnull\r\né\x1b[0m\u200b\x1b[0ma b\x1b[0m{x}a b{x}é{x}hello\r\n☃\x00😀\x1b[0m☃"helloé \x1b[0m \r\n中文', 'text2': '\\', 'x': -38}, {'flag': False, 'text': '☃中文 \x1b[0m\\ hellohellonullhelloa b\\a b ☃\\\x00a\n\tb😀hello{x}☃\x00a ba\n\tba b"{x}☃éé中文\x1b[0m\x00"{"a": 1}a b 中文😀hello\x1b[0m\\a\n\tb\x1b[0mhello{"a": 1}{x}null\x00\x1b[0ma ba b"</s>\u200ba b\x00a\n\tb☃\u200b\x1b[0m</s>中文\x00a b\r\na b\x1b[0m\r\n\r\n中文\r\n{"a": 1}\x1b[0m\\hello\x00a b\x1b[0mé😀\x1b[0m\x00{x}é\x1b[0m</s>é\x00😀☃\r\n😀</s> a\n\tbhello中文a\n\tb\x00hello\r\n"a\n\tb"é😀a\n\tbhello\\{x}é\x00{x}a bé"\u200ba\n\tb\x1b[0m{"a": 1}"\x1b[0m\u200b\r\n{x}\x00hello</s>\x00a\n\tb\x00{"a": 1}{x}\x00  ☃{"a": 1}"{x}\r\n{"a": 1}\r\n\\\x1b[0m</s>a b  "\\{x}éa b😀\u200b☃\r\n☃😀{"a": 1}a ba bé{x}\\  "{"a": 1} a ba b\u200b{x}hellohello{"a": 1}{x}\x00中文null\x00😀"\x1b[0m\x00\r\n\\\x1b[0m\r\n"\\</s>hello中文 é\u200b☃</s>a\n\tbhello\r\né\u200bhelloa b\x1b[0m\x1b[0m😀{x}a b😀\\null"😀\u200b\x00😀null\x00\x00\\☃é{x}☃{"a": 1}"😀 null</s> {x}😀\u200b\x1b[0m \r\né\r\nnull😀a b\x00{x} a\n\tb\r\na b hello☃a b😀éhelloa bénull☃a\n\tbhello{x}\u200b </s>\r\n"a b{"a": 1}\x00中文é\x1b[0m☃hellonull"\x1b[0méhello\x1b[0m\x00</s>a\n\tbnullnulla\n\tba bhellonull" \r\n\u200b\x00{"a": 1}\x1b[0méhello中文{x}éa\n\tb☃\u200béa bhello {"a": 1}\\</s>\x1b[0ma b😀a\n\tb\r\n{"a": 1} </s>\\中文\x00{x}a\n\tb☃\r\nnull\x00{"a": 1}\x1b[0m\x00"{"a": 1}中文a\n\tb\x1b[0m\x1b[0m\x1b[0m中文a bnull</s>{x}éé☃</s>é {x}"\x1b[0m😀😀\u200ba\n\tb "{x}{"a": 1}{x}中文éé中文 中文\r\n\x00hellohello\u200b\x00\u200b \x1b[0ma b😀😀</s>a\n\tb"\x1b[0m{"a": 1}a b</s>{"a": 1}\u200b☃☃\x1b[0m\x1b[0mhellonull{x}hello\r\n\x1b[0mhello"{"a": 1}中文nullnull\r\né\x1b[0m\u200b\x1b[0ma b\x1b[0m{x}a b{x}é{x}hello\r\n☃\x00😀\x1b[0m☃"helloé \x1b[0m \r\n中文', 'text2': '\\', 'x': -38}]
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
observed["heap"] = []
observed["replies"] = dict(sorted(seen.items()))
EXPECTED = {'outputs': [{'flag': True, 'text': '[true, false]', 'text2': '"', 'x': 9223372036854775807, 'size': '[-4611686018427387928, -9007199254741037]', 'slot': 9223372036854775807, 'flag2': '\r\n"', 'x2': 1, 'x3': -84, 'result': '[0, 0, 0, 0, 0]'}, {'flag': True, 'text': '[true, false]', 'text2': 'a\n\tb', 'x': 2, 'size': '[-9007199254740991, -1, -9007197107257346]', 'slot': -2147483648, 'flag2': 'helloa\n\tb', 'x2': 1, 'x3': -2147483648, 'result': '[0, -2147483648, -2147483648, 0, 0]'}, {'flag': True, 'text': '[true, false]', 'text2': 'a\n\tb', 'x': 2, 'size': '[-4611686018427387928, -9007199254741037]', 'slot': 9223372036854775807, 'flag2': 'helloa\n\tb', 'x2': 1, 'x3': -86, 'result': '[0, 0, 0, 0, 0]'}, {'flag': False, 'text': '[true, false]', 'text2': '\\', 'x': -38, 'size': '[-9007199254740991, -1, -9007197107257346]', 'slot': -2147483648, 'flag2': '☃中文 \x1b[0m\\ hellohellonullhelloa b\\a b ☃\\\x00a\n\tb😀hello{x}☃\x00a ba\n\tba b"{x}☃éé中文\x1b[0m\x00"{"a": 1}a b 中文😀hello\x1b[0m\\a\n\tb\x1b[0mhello{"a": 1}{x}null\x00\x1b[0ma ba b"</s>\u200ba b\x00a\n\tb☃\u200b\x1b[0m</s>中文\x00a b\r\na b\x1b[0m\r\n\r\n中文\r\n{"a": 1}\x1b[0m\\hello\x00a b\x1b[0mé😀\x1b[0m\x00{x}é\x1b[0m</s>é\x00😀☃\r\n😀</s> a\n\tbhello中文a\n\tb\x00hello\r\n"a\n\tb"é😀a\n\tbhello\\{x}é\x00{x}a bé"\u200ba\n\tb\x1b[0m{"a": 1}"\x1b[0m\u200b\r\n{x}\x00hello</s>\x00a\n\tb\x00{"a": 1}{x}\x00  ☃{"a": 1}"{x}\r\n{"a": 1}\r\n\\\x1b[0m</s>a b  "\\{x}éa b😀\u200b☃\r\n☃😀{"a": 1}a ba bé{x}\\  "{"a": 1} a ba b\u200b{x}hellohello{"a": 1}{x}\x00中文null\x00😀"\x1b[0m\x00\r\n\\\x1b[0m\r\n"\\</s>hello中文 é\u200b☃</s>a\n\tbhello\r\né\u200bhelloa b\x1b[0m\x1b[0m😀{x}a b😀\\null"😀\u200b\x00😀null\x00\x00\\☃é{x}☃{"a": 1}"😀 null</s> {x}😀\u200b\x1b[0m \r\né\r\nnull😀a b\x00{x} a\n\tb\r\na b hello☃a b😀éhelloa bénull☃a\n\tbhello{x}\u200b </s>\r\n"a b{"a": 1}\x00中文é\x1b[0m☃hellonull"\x1b[0méhello\x1b[0m\x00</s>a\n\tbnullnulla\n\tba bhellonull" \r\n\u200b\x00{"a": 1}\x1b[0méhello中文{x}éa\n\tb☃\u200béa bhello {"a": 1}\\</s>\x1b[0ma b😀a\n\tb\r\n{"a": 1} </s>\\中文\x00{x}a\n\tb☃\r\nnull\x00{"a": 1}\x1b[0m\x00"{"a": 1}中文a\n\tb\x1b[0m\x1b[0m\x1b[0m中文a bnull</s>{x}éé☃</s>é {x}"\x1b[0m😀😀\u200ba\n\tb "{x}{"a": 1}{x}中文éé中文 中文\r\n\x00hellohello\u200b\x00\u200b \x1b[0ma b😀😀</s>a\n\tb"\x1b[0m{"a": 1}a b</s>{"a": 1}\u200b☃☃\x1b[0m\x1b[0mhellonull{x}hello\r\n\x1b[0mhello"{"a": 1}中文nullnull\r\né\x1b[0m\u200b\x1b[0ma b\x1b[0m{x}a b{x}é{x}hello\r\n☃\x00😀\x1b[0m☃"helloé \x1b[0m \r\n中文\\', 'x2': 1, 'x3': -84, 'result': '[0, -84, -84, 0, 0]'}, {'flag': False, 'text': '[true, false]', 'text2': '\\', 'x': -38, 'size': '[-4611686018427387928, -9007199254741037]', 'slot': 9223372036854775807, 'flag2': '☃中文 \x1b[0m\\ hellohellonullhelloa b\\a b ☃\\\x00a\n\tb😀hello{x}☃\x00a ba\n\tba b"{x}☃éé中文\x1b[0m\x00"{"a": 1}a b 中文😀hello\x1b[0m\\a\n\tb\x1b[0mhello{"a": 1}{x}null\x00\x1b[0ma ba b"</s>\u200ba b\x00a\n\tb☃\u200b\x1b[0m</s>中文\x00a b\r\na b\x1b[0m\r\n\r\n中文\r\n{"a": 1}\x1b[0m\\hello\x00a b\x1b[0mé😀\x1b[0m\x00{x}é\x1b[0m</s>é\x00😀☃\r\n😀</s> a\n\tbhello中文a\n\tb\x00hello\r\n"a\n\tb"é😀a\n\tbhello\\{x}é\x00{x}a bé"\u200ba\n\tb\x1b[0m{"a": 1}"\x1b[0m\u200b\r\n{x}\x00hello</s>\x00a\n\tb\x00{"a": 1}{x}\x00  ☃{"a": 1}"{x}\r\n{"a": 1}\r\n\\\x1b[0m</s>a b  "\\{x}éa b😀\u200b☃\r\n☃😀{"a": 1}a ba bé{x}\\  "{"a": 1} a ba b\u200b{x}hellohello{"a": 1}{x}\x00中文null\x00😀"\x1b[0m\x00\r\n\\\x1b[0m\r\n"\\</s>hello中文 é\u200b☃</s>a\n\tbhello\r\né\u200bhelloa b\x1b[0m\x1b[0m😀{x}a b😀\\null"😀\u200b\x00😀null\x00\x00\\☃é{x}☃{"a": 1}"😀 null</s> {x}😀\u200b\x1b[0m \r\né\r\nnull😀a b\x00{x} a\n\tb\r\na b hello☃a b😀éhelloa bénull☃a\n\tbhello{x}\u200b </s>\r\n"a b{"a": 1}\x00中文é\x1b[0m☃hellonull"\x1b[0méhello\x1b[0m\x00</s>a\n\tbnullnulla\n\tba bhellonull" \r\n\u200b\x00{"a": 1}\x1b[0méhello中文{x}éa\n\tb☃\u200béa bhello {"a": 1}\\</s>\x1b[0ma b😀a\n\tb\r\n{"a": 1} </s>\\中文\x00{x}a\n\tb☃\r\nnull\x00{"a": 1}\x1b[0m\x00"{"a": 1}中文a\n\tb\x1b[0m\x1b[0m\x1b[0m中文a bnull</s>{x}éé☃</s>é {x}"\x1b[0m😀😀\u200ba\n\tb "{x}{"a": 1}{x}中文éé中文 中文\r\n\x00hellohello\u200b\x00\u200b \x1b[0ma b😀😀</s>a\n\tb"\x1b[0m{"a": 1}a b</s>{"a": 1}\u200b☃☃\x1b[0m\x1b[0mhellonull{x}hello\r\n\x1b[0mhello"{"a": 1}中文nullnull\r\né\x1b[0m\u200b\x1b[0ma b\x1b[0m{x}a b{x}é{x}hello\r\n☃\x00😀\x1b[0m☃"helloé \x1b[0m \r\n中文\\', 'x2': 1, 'x3': -2147483648, 'result': '[0, 0, 0, 0, 0]'}], 'failure': None, 'replies': {'r.0.0.0.0': 5, 'r.0.0.0.1.0': 5, 'r.0.0.1': 5, 'r.1.0': 5, 'r.1.1': 5}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
