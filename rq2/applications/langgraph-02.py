# A test case of α-Smith on langgraph 1.2.18: crash.
# Observed: langgraph.errors.InvalidUpdateError: At key 'flag': Can receive only one value per step. Use an Annotated key to handle multiple values. For troubleshooting, visit: https://docs.langchain.com/oss/python/langgraph/errors/INVALID_CONCURRENT_GRAPH_UPDATE
# Expected: the workflow fails by design, as the last lines state.

import asyncio
import functools
import hashlib
import inspect
import json
import time
import os
import tempfile
from typing import TypedDict

import aiosqlite
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import StructuredTool
from langgraph.cache.memory import InMemoryCache
from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore
from langgraph.types import CachePolicy, Command


REPLIES = {'r.0.0.0.0': [True, False, True], 'r.0.1.0.0.0': [{'answer': [{'field': 'x'}, {'call': 'c0'}, {'call': 'c1'}], 'turns': [[{'args': {'p0': 1}, 'id': 'c0', 'name': 't1'}, {'args': {'p0': 0}, 'id': 'c1', 'name': 't1'}]]}, {'answer': [{'call': 'c0'}, {'field': 'x'}, {'field': 'x'}, {'call': 'c1'}, {'call': 'c2'}], 'turns': [[{'args': {'p0': -9223372036854775808}, 'id': 'c0', 'name': 't1'}, {'args': {'p0': 25}, 'id': 'c1', 'name': 't1'}, {'args': {'p0': 92}, 'id': 'c2', 'name': 't1'}]]}], 'r.0.1.0.1.0': [{'answer': [{'call': 'c0'}], 'turns': [[{'args': {'p0': '\x00'}, 'id': 'c0', 'name': 't1'}]]}, {'answer': [{'field': 'x'}, {'field': 'x'}, {'call': 'c1'}, {'call': 'c0'}], 'turns': [[{'args': {'p0': True, 'p1': False}, 'id': 'c0', 'name': 't0'}], [{'args': {'p0': True, 'p1': True}, 'id': 'c1', 'name': 't0'}]]}, {'answer': [{'field': 'x'}], 'turns': []}], 'r.1.0.0': [False, True, True]}  # What the environment answers each node, in order, cycling.


seen: dict = {}  # The replies each node consumed.


class Failure(Exception):
    """A failure that the workflow raises by design, named after the node that raises it."""


def reply(uid):
    """A node's next reply: its k-th interaction with the environment gets its k-th reply."""
    seen[uid] = seen.get(uid, 0) + 1
    return REPLIES[uid][(seen[uid] - 1) % len(REPLIES[uid])]


class ToolFailure(Exception):
    """A tool that fails on its arguments; the agent loop answers it to the model as an error result."""


SEED = 'add7f0322df5b054'  # Fixes the waits of this application's schedule.


RUNS: dict = {}  # How often a node ran on a state.


def wait(uid, state):
    """A short wait before a node runs, so that tasks interleave differently: fixed by the node, its state and how
    often it ran on that state."""
    key = f"{SEED}:{uid}:{json.dumps(state, sort_keys=True)}"
    RUNS[key] = RUNS.get(key, 0) + 1
    return (0.0, 0.0, 0.001, 0.003, 0.01)[hashlib.sha256(f"{key}:{RUNS[key]}".encode()).digest()[0] % 5]


def slowed(cls, *writes):
    """A storage class on slow storage: each of its writes first waits, asleep on its thread or, for a coroutine,
    on its event loop."""
    def slow(write):
        if inspect.iscoroutinefunction(write):
            async def waited(self, *args, **kwargs):
                await asyncio.sleep(0.002)
                return await write(self, *args, **kwargs)
        else:
            def waited(self, *args, **kwargs):
                time.sleep(0.002)
                return write(self, *args, **kwargs)
        return functools.wraps(write)(waited)
    return type(f"Slow{cls.__name__}", (cls,), {name: slow(getattr(cls, name)) for name in writes})


class Masked:
    """The application's cipher for EncryptedSerializer: bytes masked with a fixed key."""

    def encrypt(self, plaintext):
        return "masked", bytes(byte ^ 0x5A for byte in plaintext)

    def decrypt(self, ciphername, ciphertext):
        return bytes(byte ^ 0x5A for byte in ciphertext)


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


def ended(events):
    """The root run's output and the pauses its stream reported, from LangChain's v2 events."""
    root = [event for event in events if not event["parent_ids"]]
    chunks = [event["data"]["chunk"] for event in root if event["event"] == "on_chain_stream"]
    interrupts = [item for chunk in chunks if isinstance(chunk, dict) for item in chunk.get("__interrupt__", ())]
    return paused(next((event["data"]["output"] for event in root if event["event"] == "on_chain_end"), None),
                  interrupts)


store = slowed(InMemoryStore, 'put', 'aput')()
cache = InMemoryCache()
PATH = os.path.join(tempfile.mkdtemp(), "checkpoints.sqlite")
connections = []


async def connect():
    return slowed(AsyncSqliteSaver, 'aput', 'aput_writes')(await aiosqlite.connect(PATH), serde=EncryptedSerializer(Masked()))


def r_0_1_0_0_0_t0(*, p0: int) -> bool:
    """Generated deterministic tool."""
    return p0 == p0


def r_0_1_0_0_0_t1(*, p0: int) -> bool:
    """Generated deterministic tool."""
    return p0 < p0


def r_0_1_0_1_0_t0(*, p0: bool, p1: bool=False) -> bool:
    """Generated deterministic tool."""
    return p0 == p1


def r_0_1_0_1_0_t1(*, p0: str='{x}') -> str:
    """Generated deterministic tool."""
    return p0 + '\x00'


State = TypedDict("State", {"flag": bool, "x": int, "x2": int, "x3": int, "text2": str, "size": str, "_agentsmith_repeat_r_0_1_1": int, "_agentsmith_repeat_r_1": int})
Output_r_0_0_0_0 = TypedDict("Output_r_0_0_0_0", {"x": int})
Output_r_0_0_1_0 = TypedDict("Output_r_0_0_1_0", {"x3": int})
Output_r_0_1_0_0_0 = TypedDict("Output_r_0_1_0_0_0", {"text2": str})
Output_r_0_1_0_1_0 = TypedDict("Output_r_0_1_0_1_0", {"size": str})
Output_r = TypedDict("Output_r", {"flag": bool, "x": int, "x2": int, "x3": int, "text2": str, "size": str})


def r_0_0_0_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.0.0.0.0", state))
    if reply("r.0.0.0.0"):
        raise Failure("r.0.0.0.0")
    return {"x": state["x"]}


def r_0_0_0_return(state: dict):
    return {}


def r_0_0_1_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.0.0.1.0", state))
    return {"x3": state["x3"] + 5}


def r_0_0_1_return(state: dict):
    return {}


def r_0_0_fork(state: dict):
    return {}


def r_0_0_join(state: dict):
    return {}


async def r_0_1_0_0_0_node(state: dict, runtime: Runtime):
    await asyncio.sleep(wait("r.0.1.0.0.0", state))
    script = REPLIES["r.0.1.0.0.0"][seen.get("r.0.1.0.0.0", 0) % len(REPLIES["r.0.1.0.0.0"])]
    model = Scripted(turns=script["turns"], answer=script["answer"], returns={'t0': 'bool', 't1': 'bool'})
    agent = agent_graph(model, [StructuredTool.from_function(r_0_1_0_0_0_t0, name="t0"), StructuredTool.from_function(r_0_1_0_0_0_t1, name="t1")], interceptor("shift_int", {'t0': 'bool', 't1': 'bool'}), None)
    prompt = HumanMessage(json.dumps({"x": state["x"]}, ensure_ascii=False, sort_keys=True))
    result = await agent.ainvoke({"messages": [prompt]})
    seen["r.0.1.0.0.0"] = seen.get("r.0.1.0.0.0", 0) + 1
    answer = result["messages"][-1].content  # Text, or the text blocks of a streamed answer.
    return {"text2": answer if isinstance(answer, str) else "".join(block["text"] for block in answer)}


def r_0_1_0_0_return(state: dict):
    return {}


async def r_0_1_0_1_0_node(state: dict, runtime: Runtime):
    await asyncio.sleep(wait("r.0.1.0.1.0", state))
    script = REPLIES["r.0.1.0.1.0"][seen.get("r.0.1.0.1.0", 0) % len(REPLIES["r.0.1.0.1.0"])]
    model = Scripted(turns=script["turns"], answer=script["answer"], returns={'t0': 'bool', 't1': 'str'})
    agent = agent_graph(model, [StructuredTool.from_function(r_0_1_0_1_0_t0, name="t0"), StructuredTool.from_function(r_0_1_0_1_0_t1, name="t1")], interceptor("zero", {'t0': 'bool', 't1': 'str'}), None)
    prompt = HumanMessage(json.dumps({"x": state["x"]}, ensure_ascii=False, sort_keys=True))
    result = await agent.ainvoke({"messages": [prompt]})
    seen["r.0.1.0.1.0"] = seen.get("r.0.1.0.1.0", 0) + 1
    answer = result["messages"][-1].content  # Text, or the text blocks of a streamed answer.
    return {"size": answer if isinstance(answer, str) else "".join(block["text"] for block in answer)}


def r_0_1_0_1_return(state: dict):
    return {}


def r_0_1_0_fork(state: dict):
    return {}


def r_0_1_0_join(state: dict):
    return {}


def r_0_1_1_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.0.1.1.0", state))
    return {"x2": len(state["text2"])}


def r_0_1_1_start(state: dict):
    return {"_agentsmith_repeat_r_0_1_1": 0}


def r_0_1_1_done(state: dict):
    return {}


def r_0_1_1_tick(state: dict):
    written = {"_agentsmith_repeat_r_0_1_1": state["_agentsmith_repeat_r_0_1_1"] + 1}
    state = {**state, **written}
    return Command(update=written, goto="r_0_1_1_0_node" if state["_agentsmith_repeat_r_0_1_1"] < 1 else "r_0_1_1_done")


def r_1_0_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.1.0.0", state))
    if reply("r.1.0.0"):
        raise Failure("r.1.0.0")
    return {"x": state["x"]}


def r_1_0_1_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.1.0.1", state))
    runtime.store.put(("other",), "b", {"value": state["text2"]})
    return {}


def r_1_start(state: dict):
    return {"_agentsmith_repeat_r_1": 0}


def r_1_done(state: dict):
    return {}


def r_1_tick(state: dict):
    written = {"_agentsmith_repeat_r_1": state["_agentsmith_repeat_r_1"] + 1}
    state = {**state, **written}
    return Command(update=written, goto="r_1_0_0_node" if state["_agentsmith_repeat_r_1"] < 3 else "r_1_done")


def compile_r_0_0_0_0():
    builder = StateGraph(State, output_schema=Output_r_0_0_0_0)
    builder.add_node("r_0_0_0_0_node", r_0_0_0_0_node)
    builder.add_edge(START, "r_0_0_0_0_node")
    builder.add_edge("r_0_0_0_0_node", END)
    graph = builder.compile(store=store, cache=cache)
    graph.step_timeout = 3600
    return graph


def compile_r_0_0_1_0():
    builder = StateGraph(State, output_schema=Output_r_0_0_1_0)
    builder.add_node("r_0_0_1_0_node", r_0_0_1_0_node, cache_policy=CachePolicy())
    builder.add_edge(START, "r_0_0_1_0_node")
    builder.add_edge("r_0_0_1_0_node", END)
    graph = builder.compile(store=store, cache=cache)
    graph.step_timeout = 3600
    return graph


def compile_r_0_1_0_0_0():
    builder = StateGraph(State, output_schema=Output_r_0_1_0_0_0)
    builder.add_node("r_0_1_0_0_0_node", r_0_1_0_0_0_node)
    builder.add_edge(START, "r_0_1_0_0_0_node")
    builder.add_edge("r_0_1_0_0_0_node", END)
    graph = builder.compile(store=store, cache=cache)
    graph.step_timeout = 3600
    return graph


def compile_r_0_1_0_1_0():
    builder = StateGraph(State, output_schema=Output_r_0_1_0_1_0)
    builder.add_node("r_0_1_0_1_0_node", r_0_1_0_1_0_node)
    builder.add_edge(START, "r_0_1_0_1_0_node")
    builder.add_edge("r_0_1_0_1_0_node", END)
    graph = builder.compile(store=store, cache=cache)
    graph.step_timeout = 3600
    return graph


def compile_r(checkpointer=None):
    builder = StateGraph(State, output_schema=Output_r)
    builder.add_node("r_0_0_0_node", graph_r_0_0_0_0)
    builder.add_edge("r_0_0_0_node", "r_0_0_0_return")
    builder.add_node("r_0_0_0_return", r_0_0_0_return, defer=True)
    builder.add_node("r_0_0_1_node", graph_r_0_0_1_0)
    builder.add_edge("r_0_0_1_node", "r_0_0_1_return")
    builder.add_node("r_0_0_1_return", r_0_0_1_return, defer=True)
    builder.add_node("r_0_0_fork", r_0_0_fork)
    builder.add_node("r_0_0_join", r_0_0_join, defer=True)
    builder.add_edge("r_0_0_fork", "r_0_0_0_node")
    builder.add_edge("r_0_0_fork", "r_0_0_1_node")
    builder.add_edge(['r_0_0_0_return', 'r_0_0_1_return'], "r_0_0_join")
    builder.add_node("r_0_1_0_0_node", graph_r_0_1_0_0_0)
    builder.add_edge("r_0_1_0_0_node", "r_0_1_0_0_return")
    builder.add_node("r_0_1_0_0_return", r_0_1_0_0_return, defer=True)
    builder.add_node("r_0_1_0_1_node", graph_r_0_1_0_1_0)
    builder.add_edge("r_0_1_0_1_node", "r_0_1_0_1_return")
    builder.add_node("r_0_1_0_1_return", r_0_1_0_1_return, defer=True)
    builder.add_node("r_0_1_0_fork", r_0_1_0_fork)
    builder.add_node("r_0_1_0_join", r_0_1_0_join, defer=True)
    builder.add_edge("r_0_1_0_fork", "r_0_1_0_0_node")
    builder.add_edge("r_0_1_0_fork", "r_0_1_0_1_node")
    builder.add_edge(['r_0_1_0_0_return', 'r_0_1_0_1_return'], "r_0_1_0_join")
    builder.add_node("r_0_1_1_0_node", r_0_1_1_0_node, cache_policy=CachePolicy())
    builder.add_node("r_0_1_1_start", r_0_1_1_start)
    builder.add_node("r_0_1_1_done", r_0_1_1_done, defer=True)
    builder.add_edge("r_0_1_1_start", "r_0_1_1_0_node")
    builder.add_edge("r_0_1_1_0_node", "r_0_1_1_tick")
    builder.add_node("r_0_1_1_tick", r_0_1_1_tick, destinations=('r_0_1_1_0_node', 'r_0_1_1_done'))
    builder.add_edge("r_0_1_0_join", "r_0_1_1_start")
    builder.add_edge("r_0_0_join", "r_0_1_0_fork")
    builder.add_node("r_1_0_0_node", r_1_0_0_node)
    builder.add_node("r_1_0_1_node", r_1_0_1_node)
    builder.add_edge("r_1_0_0_node", "r_1_0_1_node")
    builder.add_node("r_1_start", r_1_start)
    builder.add_node("r_1_done", r_1_done, defer=True)
    builder.add_edge("r_1_start", "r_1_0_0_node")
    builder.add_edge("r_1_0_1_node", "r_1_tick")
    builder.add_node("r_1_tick", r_1_tick, destinations=('r_1_0_0_node', 'r_1_done'))
    builder.add_edge("r_0_1_1_done", "r_1_start")
    builder.add_edge(START, "r_0_0_fork")
    builder.add_edge("r_1_done", END)
    graph = builder.compile(store=store, cache=cache, checkpointer=checkpointer)
    graph.step_timeout = 3600
    return graph


def build():
    """The application, as it is built at the start and again after a restart."""
    while connections:
        loop.run(connections.pop().close())
    saver = loop.run(connect())
    connections.append(saver.conn)
    global graph_r_0_0_0_0, graph_r_0_0_1_0, graph_r_0_1_0_0_0, graph_r_0_1_0_1_0
    graph_r_0_0_0_0 = compile_r_0_0_0_0()
    graph_r_0_0_1_0 = compile_r_0_0_1_0()
    graph_r_0_1_0_0_0 = compile_r_0_1_0_0_0()
    graph_r_0_1_0_1_0 = compile_r_0_1_0_1_0()
    application = compile_r(checkpointer=saver)
    application.step_timeout = 3600
    return application


def config(index, checkpoint=None):
    thread = {"thread_id": str(index), **({"checkpoint_id": checkpoint} if checkpoint else {})}
    return {"recursion_limit": 416, "max_concurrency": 4, "configurable": thread}


def snapshot(index):
    """The call's state as the checkpointer holds it, read the way the application is run."""
    return loop.run(application.aget_state(config(index)))


def run(payload, index):
    """One invocation: a state, with the pauses it stopped at."""
    checkpoint = None

    async def chunks():
        return [chunk async for chunk in application.astream_events(payload, config(index, checkpoint), interrupt_before="*", output_keys=application.output_channels, version="v2")]

    return ended(loop.run(chunks()))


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
        application = build()


CALLS = [{'flag': False, 'x': 0, 'x2': 2147483647, 'x3': 0}, {'flag': False, 'x': 0, 'x2': 2147483647, 'x3': 0}, {'flag': False, 'x': 0, 'x2': 2147483647, 'x3': 0}, {'flag': False, 'x': 0, 'x2': 2147483647, 'x3': 0}]
RESUMES = 1  # How often a failed call is resumed.
RESUMABLE = ['r.0.0.0.0', 'r.1.0.0']  # The failures that a call is resumed from.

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
                    application = build()
                    result = attempt(resume, index)
            except Failure as failure:  # The workflow fails by design; no later call is made.
                observed["failure"] = [index, [str(failure)]]
                break
            observed["outputs"].append(result)
    finally:
        while connections:
            loop.run(connections.pop().close())
observed["replies"] = dict(sorted(seen.items()))
ADDRESSES = [('other', 'b')]
observed["heap"] = [[list(address), item.value["value"]] for address in ADDRESSES
                    if (item := store.get(address[:-1], address[-1])) is not None]
EXPECTED = {'outputs': [], 'failure': [0, ['r.1.0.0']], 'replies': {'r.0.0.0.0': 2, 'r.0.1.0.0.0': 1, 'r.0.1.0.1.0': 1, 'r.1.0.0': 2}, 'heap': [[['other', 'b'], '[0, false, false]']]}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
