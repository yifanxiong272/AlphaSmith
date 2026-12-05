# A test case of α-Smith on llamaindex 2.26.1: crash.
# Observed: builtins.ValueError: Circular resource dependency detected: Compiler.resources.<locals>.heap -> Compiler.resources.<locals>.heap
# Expected: the workflow fails by design, as the last lines state.

import asyncio
import functools
import json
from functools import reduce
from typing import Annotated, get_args

from llama_index.core.agent.workflow import AgentWorkflow, FunctionAgent, ReActAgent
from llama_index.core.base.llms.types import ToolCallBlock
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.llms.mock import MockFunctionCallingLLM
from llama_index.core.storage.kvstore import SimpleKVStore
from llama_index.core.tools import FunctionTool
from workflows import Workflow, step
from workflows.decorators import WorkflowGraphCheck
from workflows.events import Event, StartEvent, StopEvent
from workflows.resource import Resource
from workflows.retry_policy import retry_if_exception, retry_policy, stop_after_attempt, wait_fixed


REPLIES = {'r.1.0.0': [True], 'r.1.0.1.0': [{'answer': [{'call': 'c0'}, {'call': 'c1'}], 'turns': [[{'args': {'p0': True}, 'id': 'c0', 'name': 't0'}, {'args': {'p0': 0}, 'id': 'c1', 'name': 't1'}]]}]}  # What the environment answers each node, in order, cycling.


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


def r_1_0_1_0_t0(*, p0: bool) -> bool:
    """Generated deterministic tool."""
    return not p0


def r_1_0_1_0_t1(*, p0: int) -> int:
    """Generated deterministic tool."""
    return p0 - 1


class E_r__entry(State): ...
class E_r__r_0__instance(State): ...
class E_r__r_0__before(State): ...
class E_r__r_0__done(State): ...
class E_r__r_0_0__instance(State): ...
class E_r__r_0_0__before(State): ...
class E_r__r_0_0__done(State): ...
class E_r__r_0_0_0__done(State): ...
class E_r__r_1__workflow__entry(State): ...
class E_r__r_1__workflow__r_1_0_0__done(State): ...
class E_r__r_1__workflow__r_1_0_1_0__done(State): ...
class E_r__r_1__done(State): ...


class r__r_1__workflow_workflow(Workflow):
    pass


@step(workflow=r__r_1__workflow_workflow)
async def r__r_1__workflow__start(ev: StartEvent) -> E_r__r_1__workflow__entry:
    return E_r__r_1__workflow__entry(state=dict(ev.state), frames=[])


@step(workflow=r__r_1__workflow_workflow)
async def r__r_1__workflow__r_1_0_0__run(ev: E_r__r_1__workflow__entry) -> E_r__r_1__workflow__r_1_0_0__done:
    state = ev.state
    if reply("r.1.0.0"):
        raise Failure("r.1.0.0")
    return E_r__r_1__workflow__r_1_0_0__done(state={**state, "j": state["j"]}, frames=ev.frames)


@step(workflow=r__r_1__workflow_workflow, retry_policy=retry_policy(retry=retry_if_exception(lambda exc: isinstance(exc, Failure)), stop=stop_after_attempt(1), wait=wait_fixed(0.001)))
async def r__r_1__workflow__r_1_0_1_0__run(ev: E_r__r_1__workflow__r_1_0_0__done) -> E_r__r_1__workflow__r_1_0_1_0__done:
    state = ev.state
    script = REPLIES["r.1.0.1.0"][seen.get("r.1.0.1.0", 0) % len(REPLIES["r.1.0.1.0"])]
    prompt = json.dumps({"flag": state["flag"], "j": state["j"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(script, prompt, {"t0": r_1_0_1_0_t0, "t1": r_1_0_1_0_t1}, "zero", streaming=False)
    seen["r.1.0.1.0"] = seen.get("r.1.0.1.0", 0) + 1
    return E_r__r_1__workflow__r_1_0_1_0__done(state={**state, "label": text}, frames=ev.frames)


@step(workflow=r__r_1__workflow_workflow)
async def r__r_1__workflow__stop(ev: E_r__r_1__workflow__r_1_0_1_0__done) -> StopEvent:
    return StopEvent(result=ev.state)


class r_workflow(Workflow):
    pass


@step(workflow=r_workflow)
async def r__start(ev: StartEvent) -> E_r__entry:
    return E_r__entry(state=dict(ev.state), frames=[])


@step(workflow=r_workflow)
async def r__r_0__fan(ev: E_r__entry) -> list[E_r__r_0__instance | E_r__r_0__before]:
    count = max(0, min(ev.state["x"], 3))
    return [E_r__r_0__before(state=ev.state, frames=ev.frames),
            *(E_r__r_0__instance(state={**ev.state, "k": index}, frames=[*ev.frames, {"uid": "r.0", "index": index}])
              for index in range(count))]


@step(workflow=r_workflow)
async def r__r_0_0__fan(ev: E_r__r_0__instance) -> list[E_r__r_0_0__instance | E_r__r_0_0__before]:
    count = max(0, min(ev.state["x"], 3))
    return [E_r__r_0_0__before(state=ev.state, frames=ev.frames),
            *(E_r__r_0_0__instance(state={**ev.state, "j": index}, frames=[*ev.frames, {"uid": "r.0.0", "index": index}])
              for index in range(count))]


@step(workflow=r_workflow)
async def r__r_0_0_0__run(ev: E_r__r_0_0__instance, heap: Annotated[SimpleKVStore, Resource(opened)]) -> E_r__r_0_0_0__done:
    state = ev.state
    item = await heap.aget('["other","b"]', collection="agentsmith")
    return E_r__r_0_0_0__done(state={**state, "j": -7 if item is None else item["value"]}, frames=ev.frames)


@step(workflow=r_workflow)
async def r__r_0_0__fold(events: list[E_r__r_0_0_0__done | E_r__r_0_0__before]) -> E_r__r_0_0__done:
    first = next(item for item in events if isinstance(item, E_r__r_0_0__before))
    results = sorted((item for item in events if isinstance(item, E_r__r_0_0_0__done)), key=lambda item: item.frames[-1]["index"])
    updates = [item.state for item in results]
    return E_r__r_0_0__done(state={**first.state, "j": reduce(lambda a, b: a + b, (update["j"] for update in updates), 0)}, frames=first.frames)


@step(workflow=r_workflow)
async def r__r_0__fold(events: list[E_r__r_0_0__done | E_r__r_0__before]) -> E_r__r_0__done:
    first = next(item for item in events if isinstance(item, E_r__r_0__before))
    results = sorted((item for item in events if isinstance(item, E_r__r_0_0__done)), key=lambda item: item.frames[-1]["index"])
    updates = [item.state for item in results]
    return E_r__r_0__done(state={**first.state, "j": reduce(lambda a, b: a + b, (update["j"] for update in updates), 0)}, frames=first.frames)


@step(workflow=r_workflow, retry_policy=retry_policy(retry=retry_if_exception(lambda exc: isinstance(exc, Failure)), stop=stop_after_attempt(3), wait=wait_fixed(0.001)))
async def r__r_1__attempt(ev: E_r__r_0__done) -> E_r__r_1__done:
    return E_r__r_1__done(state=await r__r_1__workflow_workflow(timeout=3600.0, skip_graph_checks=set(get_args(WorkflowGraphCheck)), num_concurrent_runs=1).run(state=dict(ev.state)), frames=ev.frames)


@step(workflow=r_workflow)
async def r__stop(ev: E_r__r_1__done) -> StopEvent:
    return StopEvent(result=ev.state)


def build():
    """The workflow, as it is built at the start and again after a restart."""
    return r_workflow(timeout=3600.0, skip_graph_checks=set(get_args(WorkflowGraphCheck)), num_concurrent_runs=1)


async def call(value):
    """One call: a run of the workflow, from the call's state to its result."""
    global handler
    handler = workflow.run(state=dict(value))
    async for _ in handler.stream_events(expose_internal=True):
        pass
    return await handler


CALLS = [{'flag': True, 'flag2': True, 'flag3': True, 'text': 'a\n\tb', 'text2': 'a\n\tb', 'x': 2147483647}, {'flag': True, 'flag2': True, 'flag3': False, 'text': '😀', 'text2': '\x00☃nullé☃a b\x1b[0m中文😀hello\\\x1b[0m \x00😀hello中文é\x00{x}{x}☃\x1b[0ma\n\tbé\x00😀\u200b\x1b[0ma ba b\r\n\r\n 中文helloa b😀{x}a bnull\\中文null\u200b  \\\u200b\x1b[0m☃\x00a\n\tb</s>中文\r\n"☃{x}{"a": 1} é\u200b\x1b[0m a b☃中文中文hello</s>\r\n\x1b[0m\r\n\x00😀\x1b[0m\x1b[0m中文☃hello😀null \r\n{"a": 1}\\"hello\r\n☃中文\r\n{x} \\é"null中文a\n\tbé\x1b[0m\x00 ☃hello</s>helloa b😀hello😀helloa bé\x1b[0m中文\x00a b中文a b{x}\\\x1b[0ma b 😀 {x}\u200b\x00</s>\r\na bé中文\\a\n\tb{x}😀中文a b\x00hello\x00</s>nulla b中文😀a\n\tb☃😀\r\nhello\u200ba\n\tb\u200bnull\u200ba\n\tb😀\r\n"\x1b[0m\x1b[0mé\x00 ☃😀a\n\tb\u200b中文é中文a bhello\u200bhellohello\u200bé\r\n中文hello😀{x}{x}\u200b\r\n \r\n☃a bnull\x00a b☃{"a": 1}helloa b\x00中文é"é☃\\éhello😀中文 a\n\tb\x00éa\n\tb\u200b\\\r\né\x1b[0m{x}éhellohelloa b☃\x1b[0m\u200b中文é\x1b[0mhello\x00中文"null"\\""nulla\n\tb\x00a\n\tbnull\u200ba b{"a": 1}{x}hellonulla ba b\r\né 中文☃a b{x}中文\x00中文a\n\tb {"a": 1}\x1b[0mhelloa\n\tb"a b{"a": 1}é{x}\x1b[0m\\\x00\x00\r\n\x00中文</s>{x}\x1b[0m\\\u200ba\n\tbnull\x00{"a": 1}\u200b\u200b{x}a b\u200b \x00☃', 'x': 1}, {'flag': True, 'flag2': True, 'flag3': True, 'text': 'a\n\tb', 'text2': 'a\n\tb', 'x': 2147483647}, {'flag': False, 'flag2': True, 'flag3': True, 'text': 'é', 'text2': '', 'x': 53}, {'flag': False, 'flag2': True, 'flag3': False, 'text': '\x00', 'text2': 'hello', 'x': -36}]
CELLS = [(['other', 'b'], '["other","b"]')]  # The heap's cells, by address.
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
EXPECTED = {'outputs': [], 'failure': [0, ['r.1.0.0']], 'replies': {'r.1.0.0': 3}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
