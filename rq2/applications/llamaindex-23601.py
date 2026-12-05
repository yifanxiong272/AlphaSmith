# A test case of α-Smith on llamaindex 2.26.0: finding.
# Observed: agentsmith.contracts.InjectedFailure: r.0.0.0.0:user
# Expected: the workflow fails by design, as the last lines state.

import asyncio
import functools
import hashlib
import json
from typing import Any
from uuid import uuid4

from llama_index.core.agent.workflow import AgentWorkflow, FunctionAgent, ReActAgent
from llama_index.core.base.llms.types import ToolCallBlock
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.llms.mock import MockFunctionCallingLLM
from llama_index.core.tools import FunctionTool
from pydantic import Field
from workflows import Context, Workflow, catch_error, step
from workflows.context.state_store import DictState
from workflows.events import Event, StartEvent, StepFailedEvent, StopEvent


REPLIES = {'r.1.0.0.0': [{'answer': [{'call': 'c0'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't1'}]]}, {'answer': [{'field': 'flag2'}, {'call': 'c0'}, {'call': 'c1'}, {'field': 'flag3'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't1'}, {'args': {'p0': 26}, 'id': 'c1', 'name': 't1'}]]}]}  # What the environment answers each node, in order, cycling.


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


SEED = '0bb5f4dece05fc4d'  # Fixes the waits of this application's schedule.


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


class Progress(Event):
    """An atom's report of the state it produced, written to the run's event stream."""
    uid: str
    state: dict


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


def r_1_0_0_0_t0(*, p0: str='é') -> str:
    """Generated deterministic tool."""
    return p0 + p0


def r_1_0_0_0_t1(*, p0: int=-1) -> int:
    """Generated deterministic tool."""
    return p0 - 9007199254740993


class E_r__entry(State): ...
class E_r__r_0_0__left(State): ...
class E_r__r_0_0__right(State): ...
class E_r__r_0_0__done(State): ...
class E_r__r_0_0_0__body(State): ...
class E_r__r_0_0_0__handler(State): ...
class E_r__r_0_0_0__done(State): ...
class E_r__r_0_0_0_0__done(State): ...
class E_r__r_0_0_0_1__done(State): ...
class E_r__r_0_0_1__body(State): ...
class E_r__r_0_0_1__done(State): ...
class E_r__r_0_0_1_0__done(State): ...
class E_r__r_0_1__left(State): ...
class E_r__r_0_1__right(State): ...
class E_r__r_0_1__done(State): ...
class E_r__r_0_1_0__done(State): ...
class E_r__r_0_1_1__left(State): ...
class E_r__r_0_1_1__right(State): ...
class E_r__r_0_1_1__done(State): ...
class E_r__r_0_1_1_0__done(State): ...
class E_r__r_0_1_1_1__done(State): ...
class E_r__r_1__body(State): ...
class E_r__r_1__done(State): ...
class E_r__r_1_0__body(State): ...
class E_r__r_1_0__done(State): ...
class E_r__r_1_0_0__body(State): ...
class E_r__r_1_0_0__done(State): ...
class E_r__r_1_0_0_0__done(State): ...


class r_workflow(Workflow):
    pass


@step(workflow=r_workflow)
async def r__start(ev: Begin) -> E_r__entry:
    return E_r__entry(state=dict(ev.state), frames=[])


@step(workflow=r_workflow)
async def r__r_0_0__route(ev: E_r__entry) -> E_r__r_0_0__left | E_r__r_0_0__right:
    return (E_r__r_0_0__left if ev.state["flag"] else E_r__r_0_0__right)(state=ev.state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_0_0__enter(ev: E_r__r_0_0__left) -> E_r__r_0_0_0__body:
    return E_r__r_0_0_0__body(state=ev.state, frames=[*ev.frames, {"uid": "r.0.0.0", "state": ev.state, "activation": uuid4().hex}])


@step(workflow=r_workflow)
async def r__r_0_0_0_0__run(ev: E_r__r_0_0_0__body, ctx: Context) -> E_r__r_0_0_0_0__done:
    state = ev.state
    await asyncio.sleep(wait("r.0.0.0.0", state))
    if state["flag3"]:
        raise Failure("r.0.0.0.0")
    state = {**state, "x": state["x"]}
    ctx.write_event_to_stream(Progress(uid="r.0.0.0.0", state=state))
    return E_r__r_0_0_0_0__done(state=state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_0_0_1__run(ev: E_r__r_0_0_0__handler, ctx: Context) -> E_r__r_0_0_0_1__done:
    state = ev.state
    await asyncio.sleep(wait("r.0.0.0.1", state))
    if state["flag3"]:
        raise Failure("r.0.0.0.1")
    state = {**state, "x": state["x"]}
    ctx.write_event_to_stream(Progress(uid="r.0.0.0.1", state=state))
    return E_r__r_0_0_0_1__done(state=state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_0_0__leave(ev: E_r__r_0_0_0_0__done | E_r__r_0_0_0_1__done) -> E_r__r_0_0_0__done:
    frames = ev.frames[:-1] if isinstance(ev, E_r__r_0_0_0_0__done) else ev.frames
    return E_r__r_0_0_0__done(state=ev.state, frames=frames)


@step(workflow=r_workflow)
async def r__r_0_0_1__start(ev: E_r__r_0_0__right) -> E_r__r_0_0_1__body | E_r__r_0_0_1__done:
    if not (1 > 0 and ev.state["flag3"]):
        return E_r__r_0_0_1__done(state=ev.state, frames=ev.frames)
    return E_r__r_0_0_1__body(state=ev.state, frames=[*ev.frames, {"uid": "r.0.0.1", "count": 0}])


@step(workflow=r_workflow)
async def r__r_0_0_1_0__run(ev: E_r__r_0_0_1__body, ctx: Context[DictHeap]) -> E_r__r_0_0_1_0__done:
    state = ev.state
    await asyncio.sleep(wait("r.0.0.1.0", state))
    state = {**state, "x": (await ctx.store.get_state()).cells.get('["shared","a"]', 13)}
    ctx.write_event_to_stream(Progress(uid="r.0.0.1.0", state=state))
    return E_r__r_0_0_1_0__done(state=state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_0_1__tick(ev: E_r__r_0_0_1_0__done) -> E_r__r_0_0_1__body | E_r__r_0_0_1__done:
    outer, frame = ev.frames[:-1], ev.frames[-1]
    count = frame["count"] + 1
    if count < 1 and ev.state["flag3"]:
        return E_r__r_0_0_1__body(state=ev.state, frames=[*outer, {**frame, "count": count}])
    return E_r__r_0_0_1__done(state=ev.state, frames=outer)


@step(workflow=r_workflow)
async def r__r_0_0__join(ev: E_r__r_0_0_0__done | E_r__r_0_0_1__done) -> E_r__r_0_0__done:
    return E_r__r_0_0__done(state=ev.state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_1__fork(ctx: Context, ev: E_r__r_0_0__done) -> E_r__r_0_1__left | E_r__r_0_1__right | None:
    frames = [*ev.frames, {"uid": "r.0.1", "fork": uuid4().hex}]
    for branch in (E_r__r_0_1__left, E_r__r_0_1__right):
        ctx.send_event(branch(state=ev.state, frames=frames))


@step(workflow=r_workflow)
async def r__r_0_1_0__run(ev: E_r__r_0_1__left, ctx: Context) -> E_r__r_0_1_0__done:
    state = ev.state
    await asyncio.sleep(wait("r.0.1.0", state))
    state = {**state, "size": 13}
    ctx.write_event_to_stream(Progress(uid="r.0.1.0", state=state))
    return E_r__r_0_1_0__done(state=state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_1_1__route(ev: E_r__r_0_1__right) -> E_r__r_0_1_1__left | E_r__r_0_1_1__right:
    return (E_r__r_0_1_1__left if ev.state["flag3"] else E_r__r_0_1_1__right)(state=ev.state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_1_1_0__run(ev: E_r__r_0_1_1__left, ctx: Context[DictHeap]) -> E_r__r_0_1_1_0__done:
    state = ev.state
    await asyncio.sleep(wait("r.0.1.1.0", state))
    state = {**state, "x": (await ctx.store.get_state()).cells.get('["other","b"]', -7)}
    ctx.write_event_to_stream(Progress(uid="r.0.1.1.0", state=state))
    return E_r__r_0_1_1_0__done(state=state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_1_1_1__run(ev: E_r__r_0_1_1__right, ctx: Context[DictHeap]) -> E_r__r_0_1_1_1__done:
    state = ev.state
    await asyncio.sleep(wait("r.0.1.1.1", state))
    state = {**state, "flag": (await ctx.store.get_state()).cells.get('["shared","b"]', True)}
    ctx.write_event_to_stream(Progress(uid="r.0.1.1.1", state=state))
    return E_r__r_0_1_1_1__done(state=state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_1_1__join(ev: E_r__r_0_1_1_0__done | E_r__r_0_1_1_1__done) -> E_r__r_0_1_1__done:
    return E_r__r_0_1_1__done(state=ev.state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_1__join(ctx: Context, ev: E_r__r_0_1_0__done | E_r__r_0_1_1__done) -> E_r__r_0_1__done | None:
    outer, frame = ev.frames[:-1], ev.frames[-1]
    events = ctx.collect_events(ev, [E_r__r_0_1_0__done, E_r__r_0_1_1__done], buffer_id=f"r.0.1:{frame['fork']}")
    if events is None:  # The other branch has not arrived.
        return None
    return E_r__r_0_1__done(state=joined([item.state for item in events], [('size',), ('x', 'flag')]), frames=outer)


@step(workflow=r_workflow)
async def r__r_1__start(ev: E_r__r_0_1__done) -> E_r__r_1__body | E_r__r_1__done:
    if not (3 > 0 and ev.state["flag"]):
        return E_r__r_1__done(state=ev.state, frames=ev.frames)
    return E_r__r_1__body(state=ev.state, frames=[*ev.frames, {"uid": "r.1", "count": 0}])


@step(workflow=r_workflow)
async def r__r_1_0__start(ev: E_r__r_1__body) -> E_r__r_1_0__body | E_r__r_1_0__done:
    if not (1 > 0 and ev.state["flag"]):
        return E_r__r_1_0__done(state=ev.state, frames=ev.frames)
    return E_r__r_1_0__body(state=ev.state, frames=[*ev.frames, {"uid": "r.1.0", "count": 0}])


@step(workflow=r_workflow)
async def r__r_1_0_0__start(ev: E_r__r_1_0__body) -> E_r__r_1_0_0__body | E_r__r_1_0_0__done:
    if not (2 > 0 and ev.state["flag"]):
        return E_r__r_1_0_0__done(state=ev.state, frames=ev.frames)
    return E_r__r_1_0_0__body(state=ev.state, frames=[*ev.frames, {"uid": "r.1.0.0", "count": 0}])


@step(workflow=r_workflow)
async def r__r_1_0_0_0__run(ev: E_r__r_1_0_0__body, ctx: Context) -> E_r__r_1_0_0_0__done:
    state = ev.state
    await asyncio.sleep(wait("r.1.0.0.0", state))
    script = REPLIES["r.1.0.0.0"][seen.get("r.1.0.0.0", 0) % len(REPLIES["r.1.0.0.0"])]
    prompt = json.dumps({"flag2": state["flag2"], "flag3": state["flag3"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(script, prompt, {"t0": r_1_0_0_0_t0, "t1": r_1_0_0_0_t1}, "none")
    seen["r.1.0.0.0"] = seen.get("r.1.0.0.0", 0) + 1
    state = {**state, "text": text}
    ctx.write_event_to_stream(Progress(uid="r.1.0.0.0", state=state))
    return E_r__r_1_0_0_0__done(state=state, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_1_0_0__tick(ev: E_r__r_1_0_0_0__done) -> E_r__r_1_0_0__body | E_r__r_1_0_0__done:
    outer, frame = ev.frames[:-1], ev.frames[-1]
    count = frame["count"] + 1
    if count < 2 and ev.state["flag"]:
        return E_r__r_1_0_0__body(state=ev.state, frames=[*outer, {**frame, "count": count}])
    return E_r__r_1_0_0__done(state=ev.state, frames=outer)


@step(workflow=r_workflow)
async def r__r_1_0__tick(ev: E_r__r_1_0_0__done) -> E_r__r_1_0__body | E_r__r_1_0__done:
    outer, frame = ev.frames[:-1], ev.frames[-1]
    count = frame["count"] + 1
    if count < 1 and ev.state["flag"]:
        return E_r__r_1_0__body(state=ev.state, frames=[*outer, {**frame, "count": count}])
    return E_r__r_1_0__done(state=ev.state, frames=outer)


@step(workflow=r_workflow)
async def r__r_1__tick(ev: E_r__r_1_0__done) -> E_r__r_1__body | E_r__r_1__done:
    outer, frame = ev.frames[:-1], ev.frames[-1]
    count = frame["count"] + 1
    if count < 3 and ev.state["flag"]:
        return E_r__r_1__body(state=ev.state, frames=[*outer, {**frame, "count": count}])
    return E_r__r_1__done(state=ev.state, frames=outer)


@step(workflow=r_workflow)
async def r__stop(ev: E_r__r_1__done) -> End:
    return End(state=ev.state)


@catch_error(for_steps=['r__r_0_0_0_0__run'], max_recoveries=6)
async def r__r_0_0_0__caught(ctx: Context, ev: StepFailedEvent) -> E_r__r_0_0_0__handler:
    if not isinstance(ev.exception, Failure):
        raise ev.exception
    frames = ev.input_event.frames
    position = max(index for index, frame in enumerate(frames) if frame.get("uid") == "r.0.0.0")
    handled = await ctx.store.get("agentsmith:recovered", default=[])
    if frames[position]["activation"] in handled:  # A sibling failed in the same activation.
        return None
    await ctx.store.set("agentsmith:recovered", [*handled, frames[position]["activation"]])
    return E_r__r_0_0_0__handler(state=frames[position]["state"], frames=frames[:position])


r_workflow.add_step(r__r_0_0_0__caught)


def build():
    """The workflow, as it is built at the start and again after a restart."""
    return r_workflow(timeout=None, disable_validation=True)


async def call(value):
    """One call: a run of the workflow, from the call's state to its result."""
    global handler
    handler = workflow.run(start_event=Begin(state=dict(value)))
    async for _ in handler.stream_events(expose_internal=True):
        pass
    return await handler


CALLS = [{'flag': True, 'flag2': False, 'flag3': True, 'text': '"', 'x': -2}]
CELLS = [(['other', 'b'], '["other","b"]'), (['shared', 'a'], '["shared","a"]'), (['shared', 'b'], '["shared","b"]')]  # The heap's cells, by address.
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
        observed["outputs"].append(result.state)


async def heap():
    """The cells in the store of the last run's context."""
    held = (await handler.ctx.store.get_state()).cells
    values = [(address, held.get(cell)) for address, cell in CELLS]
    return [[address, value] for address, value in values if value is not None]


asyncio.run(main())
observed["heap"] = asyncio.run(heap()) if handler is not None else []
observed["replies"] = dict(sorted(seen.items()))
EXPECTED = {'outputs': [], 'failure': [0, ['r.0.0.0.1']], 'replies': {}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
