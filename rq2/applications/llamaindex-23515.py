# A test case of α-Smith on llamaindex 2.26.1: inconclusive.
# Observed: agentsmith.execution.Stalled: no CPU progress for 2.0 s

import asyncio
import functools
import json
from uuid import uuid4

from llama_index.core.agent.workflow import AgentWorkflow, FunctionAgent, ReActAgent
from llama_index.core.base.llms.types import ToolCallBlock
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.llms.mock import MockFunctionCallingLLM
from llama_index.core.tools import FunctionTool
from workflows import Context, Workflow, step
from workflows.errors import WorkflowCancelledByUser
from workflows.events import Event, HumanResponseEvent, InputRequiredEvent, StartEvent, StopEvent, WorkflowIdleEvent


REPLIES = {'r.0': [{'answer': [{'field': 'x'}], 'turns': []}, {'answer': [{'field': 'x'}, {'call': 'c0'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't1'}]]}], 'r.1.0.0': [-3, -21, -9007199254740993], 'r.1.1.0.0': [-72], 'r.1.1.0.1': [0]}  # What the environment answers each node, in order, cycling.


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


def r_0_t0(*, p0: str) -> int:
    """Generated deterministic tool."""
    return len(p0)


def r_0_t1(*, p0: str='null') -> str:
    """Generated deterministic tool."""
    return p0 + '\r\n'


class E_r__entry(State): ...
class E_r__r_0__done(State): ...
class E_r__r_1__left(State): ...
class E_r__r_1__right(State): ...
class E_r__r_1__done(State): ...
class E_r__r_1_0__body(State): ...
class E_r__r_1_0__done(State): ...
class E_r__r_1_0_0__done(State): ...
class E_r__r_1_1__body(State): ...
class E_r__r_1_1__done(State): ...
class E_r__r_1_1_0__left(State): ...
class E_r__r_1_1_0__right(State): ...
class E_r__r_1_1_0__done(State): ...
class E_r__r_1_1_0_0__done(State): ...
class E_r__r_1_1_0_1__done(State): ...


class r_workflow(Workflow):
    pass


@step(workflow=r_workflow)
async def r__start(ev: StartEvent) -> E_r__entry:
    return E_r__entry(state=dict(ev.state), frames=[])


@step(workflow=r_workflow)
async def r__r_0__run(ev: E_r__entry, ctx: Context) -> E_r__r_0__done:
    state = ev.state
    script = REPLIES["r.0"][seen.get("r.0", 0) % len(REPLIES["r.0"])]
    prompt = json.dumps({"x": state["x"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(script, prompt, {"t0": r_0_t0, "t1": r_0_t1}, "shift_int")
    seen["r.0"] = seen.get("r.0", 0) + 1
    state = {**state, "result": text}
    ctx.write_event_to_stream(Progress(uid="r.0", state=state))
    return E_r__r_0__done(state=state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_1__fork(ctx: Context, ev: E_r__r_0__done) -> E_r__r_1__left | E_r__r_1__right | None:
    frames = [*ev.frames, {"uid": "r.1", "fork": uuid4().hex}]
    for branch in (E_r__r_1__left, E_r__r_1__right):
        ctx.send_event(branch(state=ev.state, frames=frames))


@step(workflow=r_workflow)
async def r__r_1_0__start(ev: E_r__r_1__left) -> E_r__r_1_0__body | E_r__r_1_0__done:
    return E_r__r_1_0__body(state=ev.state, frames=[*ev.frames, {"uid": "r.1.0", "count": 0}])


@step(workflow=r_workflow)
async def r__r_1_0_0__run(ctx: Context, ev: E_r__r_1_0__body) -> E_r__r_1_0_0__done:
    key = waiter("r.1.0.0", ev.frames)
    answer = await ctx.wait_for_event(Answer, waiter_event=Ask(uid="r.1.0.0", waiter=key), waiter_id=key,
                                      requirements={"waiter": key}, timeout=None)
    state = ev.state
    return E_r__r_1_0_0__done(state={**state, "flag2": answer.value}, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_1_0__tick(ev: E_r__r_1_0_0__done) -> E_r__r_1_0__body | E_r__r_1_0__done:
    outer, frame = ev.frames[:-1], ev.frames[-1]
    count = frame["count"] + 1
    if count < 3:
        return E_r__r_1_0__body(state=ev.state, frames=[*outer, {**frame, "count": count}])
    return E_r__r_1_0__done(state=ev.state, frames=outer)


@step(workflow=r_workflow)
async def r__r_1_1__start(ev: E_r__r_1__right) -> E_r__r_1_1__body | E_r__r_1_1__done:
    return E_r__r_1_1__body(state=ev.state, frames=[*ev.frames, {"uid": "r.1.1", "count": 0}])


@step(workflow=r_workflow)
async def r__r_1_1_0__fork(ctx: Context, ev: E_r__r_1_1__body) -> E_r__r_1_1_0__left | E_r__r_1_1_0__right | None:
    frames = [*ev.frames, {"uid": "r.1.1.0", "fork": uuid4().hex}]
    for branch in (E_r__r_1_1_0__left, E_r__r_1_1_0__right):
        ctx.send_event(branch(state=ev.state, frames=frames))


@step(workflow=r_workflow)
async def r__r_1_1_0_0__run(ctx: Context, ev: E_r__r_1_1_0__left) -> E_r__r_1_1_0_0__done:
    key = waiter("r.1.1.0.0", ev.frames)
    answer = await ctx.wait_for_event(Answer, waiter_event=Ask(uid="r.1.1.0.0", waiter=key), waiter_id=key,
                                      requirements={"waiter": key}, timeout=None)
    state = ev.state
    return E_r__r_1_1_0_0__done(state={**state, "y": answer.value}, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_1_1_0_1__run(ctx: Context, ev: E_r__r_1_1_0__right) -> E_r__r_1_1_0_1__done:
    key = waiter("r.1.1.0.1", ev.frames)
    answer = await ctx.wait_for_event(Answer, waiter_event=Ask(uid="r.1.1.0.1", waiter=key), waiter_id=key,
                                      requirements={"waiter": key}, timeout=None)
    state = ev.state
    return E_r__r_1_1_0_1__done(state={**state, "x2": answer.value}, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_1_1_0__join(ctx: Context, ev: E_r__r_1_1_0_0__done | E_r__r_1_1_0_1__done) -> E_r__r_1_1_0__done | None:
    outer, frame = ev.frames[:-1], ev.frames[-1]
    events = ctx.collect_events(ev, [E_r__r_1_1_0_0__done, E_r__r_1_1_0_1__done], buffer_id=f"r.1.1.0:{frame['fork']}")
    if events is None:  # The other branch has not arrived.
        return None
    return E_r__r_1_1_0__done(state=joined([item.state for item in events], [('y',), ('x2',)]), frames=outer)


@step(workflow=r_workflow)
async def r__r_1_1__tick(ev: E_r__r_1_1_0__done) -> E_r__r_1_1__body | E_r__r_1_1__done:
    outer, frame = ev.frames[:-1], ev.frames[-1]
    count = frame["count"] + 1
    if count < 3:
        return E_r__r_1_1__body(state=ev.state, frames=[*outer, {**frame, "count": count}])
    return E_r__r_1_1__done(state=ev.state, frames=outer)


@step(workflow=r_workflow)
async def r__r_1__join(ctx: Context, ev: E_r__r_1_0__done | E_r__r_1_1__done) -> E_r__r_1__done | None:
    outer, frame = ev.frames[:-1], ev.frames[-1]
    events = ctx.collect_events(ev, [E_r__r_1_0__done, E_r__r_1_1__done], buffer_id=f"r.1:{frame['fork']}")
    if events is None:  # The other branch has not arrived.
        return None
    return E_r__r_1__done(state=joined([item.state for item in events], [('flag2',), ('y', 'x2')]), frames=outer)


@step(workflow=r_workflow)
async def r__stop(ev: E_r__r_1__done) -> StopEvent:
    return StopEvent(result=ev.state)


def build():
    """The workflow, as it is built at the start and again after a restart."""
    return r_workflow(timeout=None, disable_validation=True)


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
    global workflow, handler, saved
    handler = workflow.run(state=dict(value))
    stream = handler.stream_events(expose_internal=True)
    while True:
        if not (asks := await asked(stream)):
            return await handler
        answers = [Answer(waiter=ask.waiter, value=reply(ask.uid)) for ask in asks]
        saved = handler.ctx.to_dict()
        await handler.cancel_run()
        try:  # A run that failed before it was cancelled fails the call.
            await handler
        except (WorkflowCancelledByUser, asyncio.CancelledError):
            pass
        workflow = build()  # As after a restart: only what was saved survives.
        handler = workflow.run(ctx=Context.from_dict(workflow, saved))
        stream = handler.stream_events(expose_internal=True)
        async for item in stream:
            if isinstance(item, WorkflowIdleEvent):
                break
        else:  # A restored run that failed before it was answered fails the call.
            await handler
        for answer in answers:
            handler.ctx.send_event(answer)


CALLS = [{'flag': True, 'x': -1, 'x2': -1, 'x3': 3}, {'flag': False, 'x': -2, 'x2': -9007199254740993, 'x3': -28}, {'flag': False, 'x': -2, 'x2': -9007199254740993, 'x3': -28}]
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
EXPECTED = {'outputs': [{'flag': True, 'x': -1, 'x2': 0, 'x3': 3, 'result': '[-1]', 'flag2': -9007199254740993, 'y': -72}, {'flag': False, 'x': -2, 'x2': 0, 'x3': -28, 'result': '[-2, "null\\r\\n"]', 'flag2': -9007199254740993, 'y': -72}, {'flag': False, 'x': -2, 'x2': 0, 'x3': -28, 'result': '[-2]', 'flag2': -9007199254740993, 'y': -72}], 'failure': None, 'replies': {'r.0': 3, 'r.1.0.0': 9, 'r.1.1.0.0': 9, 'r.1.1.0.1': 9}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
