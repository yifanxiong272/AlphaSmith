# A test case of α-Smith on langgraph 1.2.18: finding.
# Observed: the run ends as ok, and differs from the expected one below.

import asyncio
import hashlib
import json
import time
import os
import tempfile
from typing import TypedDict

import aiosqlite
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import StructuredTool
from langgraph.cache.memory import InMemoryCache
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import NodeError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore
from langgraph.types import CachePolicy, Command, RetryPolicy


REPLIES = {'r.1.1': [{'answer': [{'field': 'flag'}, {'field': 'flag'}], 'turns': []}, {'answer': [{'call': 'c2'}, {'call': 'c1'}, {'call': 'c0'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't1'}], [{'args': {}, 'id': 'c2', 'name': 't0'}]]}, {'answer': [{'call': 'c1'}, {'call': 'c0'}, {'field': 'flag'}, {'field': 'text'}], 'turns': [[{'args': {'p0': -3}, 'id': 'c0', 'name': 't1'}, {'args': {'p0': -81}, 'id': 'c1', 'name': 't1'}]]}]}  # What the environment answers each node, in order, cycling.


seen: dict = {}  # The replies each node consumed.


class Failure(Exception):
    """A failure that the workflow raises by design, named after the node that raises it."""


def reply(uid):
    """A node's next reply: its k-th interaction with the environment gets its k-th reply."""
    seen[uid] = seen.get(uid, 0) + 1
    return REPLIES[uid][(seen[uid] - 1) % len(REPLIES[uid])]


class ToolFailure(Exception):
    """A tool that fails on its arguments; the agent loop answers it to the model as an error result."""


SEED = '19750ab383dd0be2'  # Fixes the waits of this application's schedule.


RUNS: dict = {}  # How often a node ran on a state.


def wait(uid, state):
    """A short wait before a node runs, so that tasks interleave differently: fixed by the node, its state and how
    often it ran on that state."""
    key = f"{SEED}:{uid}:{json.dumps(state, sort_keys=True)}"
    RUNS[key] = RUNS.get(key, 0) + 1
    return (0.0, 0.0, 0.001, 0.003, 0.01)[hashlib.sha256(f"{key}:{RUNS[key]}".encode()).digest()[0] % 5]


TYPED = {"int": int, "bool": "true".__eq__, "str": str}  # A tool's result as its message carries it, typed again.


class Scripted(BaseChatModel):
    """A chat model that replies as scripted: its tool calls turn by turn, then an answer that cites the calls'
    results and fields of the prompt."""

    turns: list
    answer: list
    returns: dict  # The type of each tool's result.

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def reply(self, messages):
        """The next turn's calls, or the answer's text."""
        asked = sum(1 for message in messages if isinstance(message, AIMessage) and message.tool_calls)
        if asked < len(self.turns):
            return self.turns[asked]
        prompt = json.loads(next(message.content for message in messages if isinstance(message, HumanMessage)))
        results = {message.tool_call_id: None if message.status == "error" else
                   TYPED[self.returns[message.name]](message.content)
                   for message in messages if isinstance(message, ToolMessage)}
        cited = [results[ref["call"]] if "call" in ref else prompt[ref["field"]] for ref in self.answer]
        return json.dumps(cited, ensure_ascii=False, sort_keys=True)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        reply = self.reply(messages)
        message = (AIMessage(content=reply) if isinstance(reply, str) else
                   AIMessage(content="", tool_calls=[{"type": "tool_call", **call} for call in reply]))
        return ChatResult(generations=[ChatGeneration(message=message)])


class Streaming(Scripted):
    """The scripted model as a streaming provider: the answer streams per character, and each call as its name and
    identity, then its JSON arguments per character."""

    streaming: bool = True  # LangChain streams invocations of a model that sets it.

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        reply = self.reply(messages)
        if isinstance(reply, str):
            for piece in list(reply) or [""]:
                yield ChatGenerationChunk(message=AIMessageChunk(content=piece))
            return
        for index, call in enumerate(reply):
            head = tool_call_chunk(name=call["name"], args="", id=call["id"], index=index)
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[head]))
            for piece in json.dumps(call["args"], ensure_ascii=False):
                part = tool_call_chunk(name=None, args=piece, id=None, index=index)
                yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[part]))


def interceptor(mode, returns):
    """A tool-call interceptor as the wrappers that a ToolNode and agent middleware take, synchronous and
    asynchronous (the agent runs one or the other as it is invoked): it passes a call on, adds one to every
    integer argument first, or answers the call itself with the zero of the tool's type."""
    def answered(request):
        content = {"int": "0", "bool": "false", "str": ""}[returns[request.tool_call["name"]]]
        return ToolMessage(content=content, name=request.tool_call["name"], tool_call_id=request.tool_call["id"])

    def rewritten(request):
        if mode != "shift_int":
            return request
        args = {key: value + 1 if type(value) is int else value for key, value in request.tool_call["args"].items()}
        return request.override(tool_call={**request.tool_call, "args": args})

    def intercepted(request, execute):
        return answered(request) if mode == "zero" else execute(rewritten(request))

    async def aintercepted(request, execute):
        return answered(request) if mode == "zero" else await execute(rewritten(request))
    return intercepted, aintercepted


def agent_graph(model, tools, wrapper=None, approval=None):
    """The documented agent loop: a model node, a ToolNode, and tools_condition between them."""
    builder = StateGraph(MessagesState)

    async def amodel(state):
        return {"messages": [await model.ainvoke(state["messages"])]}
    builder.add_node("model", RunnableLambda(lambda state: {"messages": [model.invoke(state["messages"])]}, amodel))
    builder.add_node("tools", ToolNode(tools, handle_tool_errors=(ToolFailure,), wrap_tool_call=wrapper and wrapper[0],
                                       awrap_tool_call=wrapper and wrapper[1]))
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", tools_condition)
    builder.add_edge("tools", "model")
    return builder.compile()


def paused(value, interrupts):
    """A state with the pauses pending after it."""
    if not interrupts or not (value is None or isinstance(value, dict)):
        return value
    return {**(value or {}), "__interrupt__": list(interrupts)}


def final(chunks):
    """The final state of a stream, with the pauses its chunks carried: only the root's values carry the state."""
    states = []
    for chunk in chunks:
        if isinstance(chunk, dict):  # Under version v2, a part names its mode, namespace and data.
            namespace, mode, data = chunk["ns"], chunk["type"], chunk["data"]
            data = paused(data, chunk.get("interrupts")) if mode == "values" else data
        else:
            namespace, mode, data = chunk if len(chunk) == 3 else ((), *chunk)
        if mode == "values" and not namespace:
            states.append(data)
    state, interrupts = None, []
    for position, chunk in enumerate(states):
        if chunk is None and position == 0:  # A resumed entrypoint first streams its still-empty return value.
            continue
        interrupts.extend(chunk.get("__interrupt__", ()))
        state = {key: value for key, value in chunk.items() if key != "__interrupt__"}
    if state is None:
        return {"__interrupt__": interrupts} if interrupts else None
    return {**state, "__interrupt__": interrupts} if interrupts else state


store = InMemoryStore()
cache = InMemoryCache()
PATH = os.path.join(tempfile.mkdtemp(), "checkpoints.sqlite")
connections = []


async def connect():
    return AsyncSqliteSaver(await aiosqlite.connect(PATH))


def tool_r_0_0_0_1_0_0_0_0_0(*, p0: int) -> str:
    """Generated deterministic tool."""
    return str(p0)


def r_1_1_t0() -> bool:
    """Generated deterministic tool."""
    return not True


def r_1_1_t1(*, p0: int=-99) -> int:
    """Generated deterministic tool."""
    return 1 + p0


State = TypedDict("State", {"flag": bool, "text": str, "x": int, "x2": int, "x3": int, "_agentsmith_repeat_r_0": int, "_agentsmith_repeat_r_0_0_0_0_0": int, "_agentsmith_repeat_r_0_0_0_0_0_0": int, "_agentsmith_repeat_r_0_0_0_1": int, "_agentsmith_repeat_r_0_0_0_1_0_0": int})
Output_r_0_0_0_1_0_0_0_0_0 = TypedDict("Output_r_0_0_0_1_0_0_0_0_0", {"text": str})
Output_r_0_0_0_1_0_0_0_0 = TypedDict("Output_r_0_0_0_1_0_0_0_0", {"text": str})
Output_r_0_0_0_1_0_0 = TypedDict("Output_r_0_0_0_1_0_0", {"text": str})
Output_r_0_0_0_0_0 = TypedDict("Output_r_0_0_0_0_0", {"x3": int})
Output_r_0_0_0_0 = TypedDict("Output_r_0_0_0_0", {"x3": int})
Output_r_0_0_0 = TypedDict("Output_r_0_0_0", {"x3": int, "text": str})
Output_r_1_0_0 = TypedDict("Output_r_1_0_0", {"x2": int})
Output_r = TypedDict("Output_r", {"flag": bool, "text": str, "x": int, "x2": int, "x3": int})


def r_0_0_1_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.0.0.1", state))
    item = runtime.store.get(("shared",), "b")
    return Command(update={"text": '' if item is None else item.value["value"]}, goto="r_0_0_recover")


def r_0_0_node_handler(state: dict, error: NodeError, runtime: Runtime):
    if isinstance(error.error, BaseException) and not isinstance(error.error, Failure):
        raise error.error  # Not a failure of the workflow.
    return r_0_0_1_node(state, runtime)


def r_0_0_0_1_0_0_0_0_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.0.0.0.1.0.0.0.0.0", state))
    tool = StructuredTool.from_function(tool_r_0_0_0_1_0_0_0_0_0, name="tool_r_0_0_0_1_0_0_0_0_0")
    successor = {**state, **{"text": tool.invoke({"p0": state["x3"]})}}
    return Command(update={key: successor[key] for key in ("text", )}, goto="r_0_0_0_1_0_0_0_0_return", graph=Command.PARENT)


def r_0_0_0_1_0_0_0_0_return(state: dict):
    successor = {**state, **{}}
    return Command(update={key: successor[key] for key in ("text", )}, goto="r_0_0_0_1_0_0_0_return", graph=Command.PARENT)


def r_0_0_0_1_0_0_0_return(state: dict):
    return {}


def r_0_0_0_1_0_0_start(state: dict):
    return {"_agentsmith_repeat_r_0_0_0_1_0_0": 0}


def r_0_0_0_1_0_0_done(state: dict):
    successor = {**state, **{}}
    return Command(update={key: successor[key] for key in ("text", )}, goto="r_0_0_0_1_0_return", graph=Command.PARENT)


def r_0_0_0_1_0_0_tick(state: dict):
    return {"_agentsmith_repeat_r_0_0_0_1_0_0": state["_agentsmith_repeat_r_0_0_0_1_0_0"] + 1}


def r_0_0_0_1_0_0_tick_next(state: dict):
    return "r_0_0_0_1_0_0_0_node" if state["_agentsmith_repeat_r_0_0_0_1_0_0"] < 1 else "r_0_0_0_1_0_0_done"


def r_0_0_0_1_0_return(state: dict):
    return {}


def r_0_0_0_1_start(state: dict):
    return {"_agentsmith_repeat_r_0_0_0_1": 0}


def r_0_0_0_1_done(state: dict):
    return {}


def r_0_0_0_1_tick(state: dict):
    return {"_agentsmith_repeat_r_0_0_0_1": state["_agentsmith_repeat_r_0_0_0_1"] + 1}


def r_0_0_0_1_tick_next(state: dict):
    return "r_0_0_0_1_0_node" if state["_agentsmith_repeat_r_0_0_0_1"] < 2 else "r_0_0_0_1_done"


def r_0_0_0_node_handler(state: dict, error: NodeError, runtime: Runtime):
    if isinstance(error.error, BaseException) and not isinstance(error.error, Failure):
        raise error.error  # Not a failure of the workflow.
    return Command(goto="r_0_0_0_1_start")


def r_0_0_0_0_0_0_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.0.0.0.0.0.0.0", state))
    return {"x3": state["x3"] + 1}


def r_0_0_0_0_0_0_start(state: dict):
    return {"_agentsmith_repeat_r_0_0_0_0_0_0": 0}


def r_0_0_0_0_0_0_done(state: dict):
    return {}


def r_0_0_0_0_0_0_tick(state: dict):
    return {"_agentsmith_repeat_r_0_0_0_0_0_0": state["_agentsmith_repeat_r_0_0_0_0_0_0"] + 1}


def r_0_0_0_0_0_0_tick_next(state: dict):
    return "r_0_0_0_0_0_0_0_node" if state["_agentsmith_repeat_r_0_0_0_0_0_0"] < 3 else "r_0_0_0_0_0_0_done"


def r_0_0_0_0_0_start(state: dict):
    return {"_agentsmith_repeat_r_0_0_0_0_0": 0}


def r_0_0_0_0_0_done(state: dict):
    successor = {**state, **{}}
    return Command(update={key: successor[key] for key in ("x3", )}, goto="r_0_0_0_0_return", graph=Command.PARENT)


def r_0_0_0_0_0_tick(state: dict):
    return {"_agentsmith_repeat_r_0_0_0_0_0": state["_agentsmith_repeat_r_0_0_0_0_0"] + 1}


def r_0_0_0_0_0_tick_next(state: dict):
    return "r_0_0_0_0_0_0_start" if state["_agentsmith_repeat_r_0_0_0_0_0"] < 3 else "r_0_0_0_0_0_done"


def r_0_0_0_0_return(state: dict):
    return {}


def r_0_0_0_recover(state: dict):
    return {}


def r_0_0_recover(state: dict):
    return {}


def r_0_start(state: dict):
    return {"_agentsmith_repeat_r_0": 0}


def r_0_done(state: dict):
    return {}


def r_0_tick(state: dict):
    return {"_agentsmith_repeat_r_0": state["_agentsmith_repeat_r_0"] + 1}


def r_0_tick_next(state: dict):
    return "r_0_0_node" if state["_agentsmith_repeat_r_0"] < 3 else "r_0_done"


def r_1_0_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.1.0.0", state))
    runtime.store.put(('r', '1', '0', '0'), "value", {"value": state["x2"]})
    successor = {**state, **{"x2": runtime.store.get(('r', '1', '0', '0'), "value").value["value"]}}
    return Command(update={key: successor[key] for key in ("x2", )}, goto="r_1_0_return", graph=Command.PARENT)


def r_1_0_return(state: dict):
    return {}


async def r_1_1_node(state: dict, runtime: Runtime):
    await asyncio.sleep(wait("r.1.1", state))
    script = REPLIES["r.1.1"][seen.get("r.1.1", 0) % len(REPLIES["r.1.1"])]
    model = Streaming(turns=script["turns"], answer=script["answer"], returns={'t0': 'bool', 't1': 'int'})
    agent = agent_graph(model, [StructuredTool.from_function(r_1_1_t0, name="t0"), StructuredTool.from_function(r_1_1_t1, name="t1")], interceptor("shift_int", {'t0': 'bool', 't1': 'int'}), None)
    prompt = HumanMessage(json.dumps({"flag": state["flag"], "text": state["text"]}, ensure_ascii=False, sort_keys=True))
    result = await agent.ainvoke({"messages": [prompt]})
    seen["r.1.1"] = seen.get("r.1.1", 0) + 1
    answer = result["messages"][-1].content  # Text, or the text blocks of a streamed answer.
    return {"text": answer if isinstance(answer, str) else "".join(block["text"] for block in answer)}


def r_1_join(state: dict):
    return {}


def r_1_choose(state: dict):
    return {}


def r_1_choose_next(state: dict):
    return "r_1_0_node" if state["flag"] else "r_1_1_node"


def r_join(state: dict):
    return {}


def r_choose(state: dict):
    return {}


def r_choose_next(state: dict):
    return "r_0_start" if state["flag"] else "r_1_choose"


def compile_r_0_0_0_1_0_0_0_0_0():
    builder = StateGraph(State, output_schema=Output_r_0_0_0_1_0_0_0_0_0)
    builder.add_node("r_0_0_0_1_0_0_0_0_0_node", r_0_0_0_1_0_0_0_0_0_node, cache_policy=CachePolicy())
    builder.add_edge(START, "r_0_0_0_1_0_0_0_0_0_node")
    builder.add_edge("r_0_0_0_1_0_0_0_0_0_node", END)
    graph = builder.compile(store=store, cache=cache, checkpointer=True)
    graph.step_timeout = 3600
    return graph


def compile_r_0_0_0_1_0_0_0_0():
    builder = StateGraph(State, output_schema=Output_r_0_0_0_1_0_0_0_0)
    builder.add_node("r_0_0_0_1_0_0_0_0_node", graph_r_0_0_0_1_0_0_0_0_0)
    builder.add_edge("r_0_0_0_1_0_0_0_0_node", "r_0_0_0_1_0_0_0_0_return")
    builder.add_node("r_0_0_0_1_0_0_0_0_return", r_0_0_0_1_0_0_0_0_return, defer=True)
    builder.add_edge(START, "r_0_0_0_1_0_0_0_0_node")
    builder.add_edge("r_0_0_0_1_0_0_0_0_return", END)
    graph = builder.compile(store=store, cache=cache, checkpointer=True)
    graph.step_timeout = 3600
    return graph


def compile_r_0_0_0_1_0_0():
    builder = StateGraph(State, output_schema=Output_r_0_0_0_1_0_0)
    builder.add_node("r_0_0_0_1_0_0_0_node", graph_r_0_0_0_1_0_0_0_0)
    builder.add_edge("r_0_0_0_1_0_0_0_node", "r_0_0_0_1_0_0_0_return")
    builder.add_node("r_0_0_0_1_0_0_0_return", r_0_0_0_1_0_0_0_return, defer=True)
    builder.add_node("r_0_0_0_1_0_0_start", r_0_0_0_1_0_0_start)
    builder.add_node("r_0_0_0_1_0_0_done", r_0_0_0_1_0_0_done, defer=True)
    builder.add_edge("r_0_0_0_1_0_0_start", "r_0_0_0_1_0_0_0_node")
    builder.add_edge("r_0_0_0_1_0_0_0_return", "r_0_0_0_1_0_0_tick")
    builder.add_node("r_0_0_0_1_0_0_tick", r_0_0_0_1_0_0_tick)
    builder.add_conditional_edges("r_0_0_0_1_0_0_tick", r_0_0_0_1_0_0_tick_next, ['r_0_0_0_1_0_0_0_node', 'r_0_0_0_1_0_0_done'])
    builder.add_edge(START, "r_0_0_0_1_0_0_start")
    builder.add_edge("r_0_0_0_1_0_0_done", END)
    graph = builder.compile(store=store, cache=cache, checkpointer=True)
    graph.step_timeout = 3600
    return graph


def compile_r_0_0_0_0_0():
    builder = StateGraph(State, output_schema=Output_r_0_0_0_0_0)
    builder.add_node("r_0_0_0_0_0_0_0_node", r_0_0_0_0_0_0_0_node, cache_policy=CachePolicy())
    builder.add_node("r_0_0_0_0_0_0_start", r_0_0_0_0_0_0_start)
    builder.add_node("r_0_0_0_0_0_0_done", r_0_0_0_0_0_0_done, defer=True)
    builder.add_edge("r_0_0_0_0_0_0_start", "r_0_0_0_0_0_0_0_node")
    builder.add_edge("r_0_0_0_0_0_0_0_node", "r_0_0_0_0_0_0_tick")
    builder.add_node("r_0_0_0_0_0_0_tick", r_0_0_0_0_0_0_tick)
    builder.add_conditional_edges("r_0_0_0_0_0_0_tick", r_0_0_0_0_0_0_tick_next, ['r_0_0_0_0_0_0_0_node', 'r_0_0_0_0_0_0_done'])
    builder.add_node("r_0_0_0_0_0_start", r_0_0_0_0_0_start)
    builder.add_node("r_0_0_0_0_0_done", r_0_0_0_0_0_done, defer=True)
    builder.add_edge("r_0_0_0_0_0_start", "r_0_0_0_0_0_0_start")
    builder.add_edge("r_0_0_0_0_0_0_done", "r_0_0_0_0_0_tick")
    builder.add_node("r_0_0_0_0_0_tick", r_0_0_0_0_0_tick)
    builder.add_conditional_edges("r_0_0_0_0_0_tick", r_0_0_0_0_0_tick_next, ['r_0_0_0_0_0_0_start', 'r_0_0_0_0_0_done'])
    builder.add_edge(START, "r_0_0_0_0_0_start")
    builder.add_edge("r_0_0_0_0_0_done", END)
    graph = builder.compile(store=store, cache=cache, checkpointer=True)
    graph.step_timeout = 3600
    return graph


def compile_r_0_0_0_0():
    builder = StateGraph(State, output_schema=Output_r_0_0_0_0)
    builder.add_node("r_0_0_0_0_node", graph_r_0_0_0_0_0)
    builder.add_edge("r_0_0_0_0_node", "r_0_0_0_0_return")
    builder.add_node("r_0_0_0_0_return", r_0_0_0_0_return, defer=True)
    builder.add_edge(START, "r_0_0_0_0_node")
    builder.add_edge("r_0_0_0_0_return", END)
    graph = builder.compile(store=store, cache=cache, checkpointer=True)
    graph.step_timeout = 3600
    return graph


def compile_r_0_0_0():
    builder = StateGraph(State, output_schema=Output_r_0_0_0)
    builder.add_node("r_0_0_0_1_0_node", graph_r_0_0_0_1_0_0)
    builder.add_edge("r_0_0_0_1_0_node", "r_0_0_0_1_0_return")
    builder.add_node("r_0_0_0_1_0_return", r_0_0_0_1_0_return, defer=True)
    builder.add_node("r_0_0_0_1_start", r_0_0_0_1_start)
    builder.add_node("r_0_0_0_1_done", r_0_0_0_1_done, defer=True)
    builder.add_edge("r_0_0_0_1_start", "r_0_0_0_1_0_node")
    builder.add_edge("r_0_0_0_1_0_return", "r_0_0_0_1_tick")
    builder.add_node("r_0_0_0_1_tick", r_0_0_0_1_tick)
    builder.add_conditional_edges("r_0_0_0_1_tick", r_0_0_0_1_tick_next, ['r_0_0_0_1_0_node', 'r_0_0_0_1_done'])
    builder.add_edge("r_0_0_0_1_done", "r_0_0_0_recover")
    builder.add_node("r_0_0_0_node", graph_r_0_0_0_0, error_handler=r_0_0_0_node_handler, retry_policy=RetryPolicy(max_attempts=1), destinations=('r_0_0_0_recover', 'r_0_0_0_1_start'))
    builder.add_edge("r_0_0_0_node", "r_0_0_0_recover")
    builder.add_node("r_0_0_0_recover", r_0_0_0_recover, defer=True)
    builder.add_edge(START, "r_0_0_0_node")
    builder.add_edge("r_0_0_0_recover", END)
    graph = builder.compile(store=store, cache=cache, checkpointer=True)
    graph.step_timeout = 3600
    return graph


def compile_r_1_0_0():
    builder = StateGraph(State, output_schema=Output_r_1_0_0)
    builder.add_node("r_1_0_0_node", r_1_0_0_node)
    builder.add_edge(START, "r_1_0_0_node")
    builder.add_edge("r_1_0_0_node", END)
    graph = builder.compile(store=store, cache=cache, checkpointer=True)
    graph.step_timeout = 3600
    return graph


def compile_r(checkpointer=None):
    builder = StateGraph(State, output_schema=Output_r)
    builder.add_node("r_0_0_node", graph_r_0_0_0, error_handler=r_0_0_node_handler, retry_policy=RetryPolicy(max_attempts=1), destinations=('r_0_0_recover',))
    builder.add_edge("r_0_0_node", "r_0_0_recover")
    builder.add_node("r_0_0_recover", r_0_0_recover, defer=True)
    builder.add_node("r_0_start", r_0_start)
    builder.add_node("r_0_done", r_0_done, defer=True)
    builder.add_edge("r_0_start", "r_0_0_node")
    builder.add_edge("r_0_0_recover", "r_0_tick")
    builder.add_node("r_0_tick", r_0_tick)
    builder.add_conditional_edges("r_0_tick", r_0_tick_next, ['r_0_0_node', 'r_0_done'])
    builder.add_node("r_1_0_node", graph_r_1_0_0)
    builder.add_edge("r_1_0_node", "r_1_0_return")
    builder.add_node("r_1_0_return", r_1_0_return, defer=True)
    builder.add_node("r_1_1_node", r_1_1_node)
    builder.add_node("r_1_join", r_1_join, defer=True)
    builder.add_node("r_1_choose", r_1_choose)
    builder.add_conditional_edges("r_1_choose", r_1_choose_next, ['r_1_0_node', 'r_1_1_node'])
    builder.add_edge("r_1_0_return", "r_1_join")
    builder.add_edge("r_1_1_node", "r_1_join")
    builder.add_node("r_join", r_join, defer=True)
    builder.add_node("r_choose", r_choose)
    builder.add_conditional_edges("r_choose", r_choose_next, ['r_0_start', 'r_1_choose'])
    builder.add_edge("r_0_done", "r_join")
    builder.add_edge("r_1_join", "r_join")
    builder.add_edge(START, "r_choose")
    builder.add_edge("r_join", END)
    graph = builder.compile(store=store, cache=cache, checkpointer=checkpointer)
    graph.step_timeout = 3600
    return graph


def build():
    """The application, as it is built at the start and again after a restart."""
    while connections:
        loop.run(connections.pop().close())
    saver = loop.run(connect())
    connections.append(saver.conn)
    global graph_r_0_0_0_1_0_0_0_0_0, graph_r_0_0_0_1_0_0_0_0, graph_r_0_0_0_1_0_0, graph_r_0_0_0_0_0, graph_r_0_0_0_0, graph_r_0_0_0, graph_r_1_0_0
    graph_r_0_0_0_1_0_0_0_0_0 = compile_r_0_0_0_1_0_0_0_0_0()
    graph_r_0_0_0_1_0_0_0_0 = compile_r_0_0_0_1_0_0_0_0()
    graph_r_0_0_0_1_0_0 = compile_r_0_0_0_1_0_0()
    graph_r_0_0_0_0_0 = compile_r_0_0_0_0_0()
    graph_r_0_0_0_0 = compile_r_0_0_0_0()
    graph_r_0_0_0 = compile_r_0_0_0()
    graph_r_1_0_0 = compile_r_1_0_0()
    application = compile_r(checkpointer=saver)
    application.step_timeout = 3600
    return application


def config(index, checkpoint=None):
    thread = {"thread_id": str(index), **({"checkpoint_id": checkpoint} if checkpoint else {})}
    return {"recursion_limit": 1456, "max_concurrency": 4, "configurable": thread}


def snapshot(index):
    """The call's state as the checkpointer holds it, read the way the application is run."""
    return loop.run(application.aget_state(config(index)))


def run(payload, index):
    """One invocation: a state, with the pauses it stopped at."""
    checkpoint = None

    async def chunks():
        return [chunk async for chunk in application.astream(payload, config(index, checkpoint), durability="exit", interrupt_after="*", output_keys=application.output_channels, stream_mode=["values", "tasks"])]

    return final(loop.run(chunks()))


def attempt(payload, index):
    """Run, and resume the call after a failure that the input resumes."""
    global application, resumed
    while True:
        try:
            return run(payload, index)
        except Failure as failure:
            if resumed == RESUMES or str(failure) not in RESUMABLE:
                raise
        resumed, payload = resumed + 1, None


CALLS = [{'flag': True, 'text': ' ', 'x': 0, 'x2': -9223372036854775808, 'x3': -52}]
RESUMES = 0  # How often a failed call is resumed.
RESUMABLE = []  # The failures that a call is resumed from.

observed = {"outputs": [], "failure": None}
with asyncio.Runner() as loop:
    try:
        application = build()
        for index, call in enumerate(CALLS):
            resumed = 0
            try:
                result = attempt(call, index)
                while True:
                    interrupts = (result or {}).get("__interrupt__")
                    if interrupts:
                        answers = {}
                        for item in interrupts:
                            if item.id not in answers:
                                answers[item.id] = reply(item.value["request"])
                        resume = Command(resume=answers)
                    elif snapshot(index).next:
                        resume = None  # Go on past a breakpoint.
                    else:
                        break
                    result = attempt(resume, index)
            except Failure as failure:  # The workflow fails by design; no later call is made.
                observed["failure"] = [index, [str(failure)]]
                break
            observed["outputs"].append(result)
    finally:
        while connections:
            loop.run(connections.pop().close())
observed["replies"] = dict(sorted(seen.items()))
ADDRESSES = [('r', '1', '0', '0', 'value'), ('shared', 'b')]
observed["heap"] = [[list(address), item.value["value"]] for address in ADDRESSES
                    if (item := store.get(address[:-1], address[-1])) is not None]
EXPECTED = {'outputs': [{'flag': True, 'text': ' ', 'x': 0, 'x2': -9223372036854775808, 'x3': -25}], 'failure': None, 'replies': {}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
