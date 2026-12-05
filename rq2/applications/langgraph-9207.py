# A test case of α-Smith on langgraph 1.2.18: passed.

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
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import NodeError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command, RetryPolicy


REPLIES = {'r.0': [{'answer': [{'field': 'text'}, {'field': 'text'}], 'turns': []}, {'answer': [{'field': 'x2'}], 'turns': []}, {'answer': [{'call': 'c1'}, {'field': 'x2'}, {'call': 'c0'}, {'call': 'c2'}], 'turns': [[{'args': {'p0': '"', 'p1': '\\'}, 'id': 'c0', 'name': 't0'}, {'args': {'p0': '\r\n', 'p1': '\r\n'}, 'id': 'c1', 'name': 't0'}, {'args': {}, 'id': 'c2', 'name': 't1'}]]}]}  # What the environment answers each node, in order, cycling.


seen: dict = {}  # The replies each node consumed.


class Failure(Exception):
    """A failure that the workflow raises by design, named after the node that raises it."""


def reply(uid):
    """A node's next reply: its k-th interaction with the environment gets its k-th reply."""
    seen[uid] = seen.get(uid, 0) + 1
    return REPLIES[uid][(seen[uid] - 1) % len(REPLIES[uid])]


class ToolFailure(Exception):
    """A tool that fails on its arguments; the agent loop answers it to the model as an error result."""


SEED = '15b24fc6f907218f'  # Fixes the waits of this application's schedule.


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


def ended(events):
    """The root run's output and the pauses its stream reported, from LangChain's v2 events."""
    root = [event for event in events if not event["parent_ids"]]
    chunks = [event["data"]["chunk"] for event in root if event["event"] == "on_chain_stream"]
    interrupts = [item for chunk in chunks if isinstance(chunk, dict) for item in chunk.get("__interrupt__", ())]
    return paused(next((event["data"]["output"] for event in root if event["event"] == "on_chain_end"), None),
                  interrupts)


store = slowed(InMemoryStore, 'put', 'aput')()
PATH = os.path.join(tempfile.mkdtemp(), "checkpoints.sqlite")
connections = []


async def connect():
    return slowed(AsyncSqliteSaver, 'aput', 'aput_writes')(await aiosqlite.connect(PATH))


def r_0_t0(*, p0: str='\u200b', p1: str='"') -> str:
    """Generated deterministic tool."""
    return p0 + p1


def r_0_t1() -> bool:
    """Generated deterministic tool."""
    return 4611686018427387904 < 31


State = TypedDict("State", {"flag": bool, "flag2": bool, "text": str, "text2": str, "x": int, "x2": int})
Output_r_1_0_0_0_1_0_0_0 = TypedDict("Output_r_1_0_0_0_1_0_0_0", {"x": int})
Output_r_1_0_0_0_1_0_0 = TypedDict("Output_r_1_0_0_0_1_0_0", {"x": int})
Output_r_1_0_0_0_1_0 = TypedDict("Output_r_1_0_0_0_1_0", {"x": int})
Output_r_1_0_0_0_0 = TypedDict("Output_r_1_0_0_0_0", {"x2": int})
Output_r_1_0_0_0 = TypedDict("Output_r_1_0_0_0", {"x2": int, "x": int})
Output_r_1_0_0 = TypedDict("Output_r_1_0_0", {"x2": int, "x": int})
Output_r_1_0 = TypedDict("Output_r_1_0", {"x2": int, "x": int})
Output_r = TypedDict("Output_r", {"flag": bool, "flag2": bool, "text": str, "text2": str, "x": int, "x2": int})


async def r_0_node(state: dict, runtime: Runtime):
    await asyncio.sleep(wait("r.0", state))
    script = REPLIES["r.0"][seen.get("r.0", 0) % len(REPLIES["r.0"])]
    model = Streaming(turns=script["turns"], answer=script["answer"], returns={'t0': 'str', 't1': 'bool'})
    agent = agent_graph(model, [StructuredTool.from_function(r_0_t0, name="t0"), StructuredTool.from_function(r_0_t1, name="t1")], interceptor("zero", {'t0': 'str', 't1': 'bool'}), None)
    prompt = HumanMessage(json.dumps({"text": state["text"], "x2": state["x2"]}, ensure_ascii=False, sort_keys=True))
    result = await agent.ainvoke({"messages": [prompt]})
    seen["r.0"] = seen.get("r.0", 0) + 1
    answer = result["messages"][-1].content  # Text, or the text blocks of a streamed answer.
    return {"text": answer if isinstance(answer, str) else "".join(block["text"] for block in answer)}


def r_1_1_1_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.1.1.1", state))
    runtime.store.put(("other",), "a", {"value": state["flag"]})
    return Command(update={}, goto="r_1_1_recover")


def r_1_1_node_handler(state: dict, error: NodeError, runtime: Runtime):
    if isinstance(error.error, BaseException) and not isinstance(error.error, Failure):
        raise error.error  # Not a failure of the workflow.
    return r_1_1_1_node(state, runtime)


def r_1_1_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.1.1.0", state))
    if state["flag2"]:
        raise Failure("r.1.1.0")
    return {"x": state["x"]}


def r_1_1_recover(state: dict):
    return {}


def r_1_node_handler(state: dict, error: NodeError, runtime: Runtime):
    if isinstance(error.error, BaseException) and not isinstance(error.error, Failure):
        raise error.error  # Not a failure of the workflow.
    return Command(goto="r_1_1_node")


def r_1_0_0_0_1_0_0_0_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.1.0.0.0.1.0.0.0.0", state))
    if state["flag2"]:
        raise Failure("r.1.0.0.0.1.0.0.0.0")
    return {"x": state["x"]}


def r_1_0_0_0_1_0_0_0_retried(state: dict):
    return {}


def r_1_0_0_0_1_0_0_retried(state: dict):
    return {}


def r_1_0_0_0_1_0_retried(state: dict):
    return {}


def r_1_0_0_0_1_retried(state: dict):
    return {}


def r_1_0_0_0_node_handler(state: dict, error: NodeError, runtime: Runtime):
    if isinstance(error.error, BaseException) and not isinstance(error.error, Failure):
        raise error.error  # Not a failure of the workflow.
    return Command(goto="r_1_0_0_0_1_node")


def r_1_0_0_0_0_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.1.0.0.0.0.0", state))
    if state["flag2"]:
        raise Failure("r.1.0.0.0.0.0")
    return {"x2": state["x2"]}


def r_1_0_0_0_0_retried(state: dict):
    return {}


def r_1_0_0_0_recover(state: dict):
    return {}


def r_1_0_0_retried(state: dict):
    return {}


def r_1_0_retried(state: dict):
    return {}


def r_1_recover(state: dict):
    return {}


def compile_r_1_0_0_0_1_0_0_0():
    builder = StateGraph(State, output_schema=Output_r_1_0_0_0_1_0_0_0)
    builder.add_node("r_1_0_0_0_1_0_0_0_node", r_1_0_0_0_1_0_0_0_0_node, retry_policy=RetryPolicy(max_attempts=2, initial_interval=0, jitter=False, retry_on=Failure))
    builder.add_edge("r_1_0_0_0_1_0_0_0_node", "r_1_0_0_0_1_0_0_0_retried")
    builder.add_node("r_1_0_0_0_1_0_0_0_retried", r_1_0_0_0_1_0_0_0_retried, defer=True)
    builder.add_edge(START, "r_1_0_0_0_1_0_0_0_node")
    builder.add_edge("r_1_0_0_0_1_0_0_0_retried", END)
    graph = builder.compile(store=store)
    return graph


def compile_r_1_0_0_0_1_0_0():
    builder = StateGraph(State, output_schema=Output_r_1_0_0_0_1_0_0)
    builder.add_node("r_1_0_0_0_1_0_0_node", graph_r_1_0_0_0_1_0_0_0, retry_policy=RetryPolicy(max_attempts=1, initial_interval=0, jitter=False, retry_on=Failure))
    builder.add_edge("r_1_0_0_0_1_0_0_node", "r_1_0_0_0_1_0_0_retried")
    builder.add_node("r_1_0_0_0_1_0_0_retried", r_1_0_0_0_1_0_0_retried, defer=True)
    builder.add_edge(START, "r_1_0_0_0_1_0_0_node")
    builder.add_edge("r_1_0_0_0_1_0_0_retried", END)
    graph = builder.compile(store=store)
    return graph


def compile_r_1_0_0_0_1_0():
    builder = StateGraph(State, output_schema=Output_r_1_0_0_0_1_0)
    builder.add_node("r_1_0_0_0_1_0_node", graph_r_1_0_0_0_1_0_0, retry_policy=RetryPolicy(max_attempts=2, initial_interval=0, jitter=False, retry_on=Failure))
    builder.add_edge("r_1_0_0_0_1_0_node", "r_1_0_0_0_1_0_retried")
    builder.add_node("r_1_0_0_0_1_0_retried", r_1_0_0_0_1_0_retried, defer=True)
    builder.add_edge(START, "r_1_0_0_0_1_0_node")
    builder.add_edge("r_1_0_0_0_1_0_retried", END)
    graph = builder.compile(store=store)
    return graph


def compile_r_1_0_0_0_0():
    builder = StateGraph(State, output_schema=Output_r_1_0_0_0_0)
    builder.add_node("r_1_0_0_0_0_node", r_1_0_0_0_0_0_node, retry_policy=RetryPolicy(max_attempts=1, initial_interval=0, jitter=False, retry_on=Failure))
    builder.add_edge("r_1_0_0_0_0_node", "r_1_0_0_0_0_retried")
    builder.add_node("r_1_0_0_0_0_retried", r_1_0_0_0_0_retried, defer=True)
    builder.add_edge(START, "r_1_0_0_0_0_node")
    builder.add_edge("r_1_0_0_0_0_retried", END)
    graph = builder.compile(store=store)
    return graph


def compile_r_1_0_0_0():
    builder = StateGraph(State, output_schema=Output_r_1_0_0_0)
    builder.add_node("r_1_0_0_0_1_node", graph_r_1_0_0_0_1_0, retry_policy=RetryPolicy(max_attempts=1, initial_interval=0, jitter=False, retry_on=Failure))
    builder.add_edge("r_1_0_0_0_1_node", "r_1_0_0_0_1_retried")
    builder.add_node("r_1_0_0_0_1_retried", r_1_0_0_0_1_retried, defer=True)
    builder.add_edge("r_1_0_0_0_1_retried", "r_1_0_0_0_recover")
    builder.add_node("r_1_0_0_0_node", graph_r_1_0_0_0_0, error_handler=r_1_0_0_0_node_handler, retry_policy=RetryPolicy(max_attempts=1), destinations=('r_1_0_0_0_recover', 'r_1_0_0_0_1_node'))
    builder.add_edge("r_1_0_0_0_node", "r_1_0_0_0_recover")
    builder.add_node("r_1_0_0_0_recover", r_1_0_0_0_recover, defer=True)
    builder.add_edge(START, "r_1_0_0_0_node")
    builder.add_edge("r_1_0_0_0_recover", END)
    graph = builder.compile(store=store)
    return graph


def compile_r_1_0_0():
    builder = StateGraph(State, output_schema=Output_r_1_0_0)
    builder.add_node("r_1_0_0_node", graph_r_1_0_0_0, retry_policy=RetryPolicy(max_attempts=2, initial_interval=0, jitter=False, retry_on=Failure))
    builder.add_edge("r_1_0_0_node", "r_1_0_0_retried")
    builder.add_node("r_1_0_0_retried", r_1_0_0_retried, defer=True)
    builder.add_edge(START, "r_1_0_0_node")
    builder.add_edge("r_1_0_0_retried", END)
    graph = builder.compile(store=store)
    return graph


def compile_r_1_0():
    builder = StateGraph(State, output_schema=Output_r_1_0)
    builder.add_node("r_1_0_node", graph_r_1_0_0, retry_policy=RetryPolicy(max_attempts=2, initial_interval=0, jitter=False, retry_on=Failure))
    builder.add_edge("r_1_0_node", "r_1_0_retried")
    builder.add_node("r_1_0_retried", r_1_0_retried, defer=True)
    builder.add_edge(START, "r_1_0_node")
    builder.add_edge("r_1_0_retried", END)
    graph = builder.compile(store=store)
    return graph


def compile_r(checkpointer=None):
    builder = StateGraph(State, output_schema=Output_r)
    builder.add_node("r_0_node", r_0_node)
    builder.add_node("r_1_1_node", r_1_1_0_node, error_handler=r_1_1_node_handler, retry_policy=RetryPolicy(max_attempts=1), destinations=('r_1_1_recover',))
    builder.add_edge("r_1_1_node", "r_1_1_recover")
    builder.add_node("r_1_1_recover", r_1_1_recover, defer=True)
    builder.add_edge("r_1_1_recover", "r_1_recover")
    builder.add_node("r_1_node", graph_r_1_0, error_handler=r_1_node_handler, retry_policy=RetryPolicy(max_attempts=1), destinations=('r_1_recover', 'r_1_1_node'))
    builder.add_edge("r_1_node", "r_1_recover")
    builder.add_node("r_1_recover", r_1_recover, defer=True)
    builder.add_edge("r_0_node", "r_1_node")
    builder.add_edge(START, "r_0_node")
    builder.add_edge("r_1_recover", END)
    graph = builder.compile(store=store, checkpointer=checkpointer)
    return graph


def build():
    """The application, as it is built at the start and again after a restart."""
    while connections:
        loop.run(connections.pop().close())
    saver = loop.run(connect())
    connections.append(saver.conn)
    global graph_r_1_0_0_0_1_0_0_0, graph_r_1_0_0_0_1_0_0, graph_r_1_0_0_0_1_0, graph_r_1_0_0_0_0, graph_r_1_0_0_0, graph_r_1_0_0, graph_r_1_0
    graph_r_1_0_0_0_1_0_0_0 = compile_r_1_0_0_0_1_0_0_0()
    graph_r_1_0_0_0_1_0_0 = compile_r_1_0_0_0_1_0_0()
    graph_r_1_0_0_0_1_0 = compile_r_1_0_0_0_1_0()
    graph_r_1_0_0_0_0 = compile_r_1_0_0_0_0()
    graph_r_1_0_0_0 = compile_r_1_0_0_0()
    graph_r_1_0_0 = compile_r_1_0_0()
    graph_r_1_0 = compile_r_1_0()
    application = compile_r(checkpointer=saver)
    return application


def config(index, checkpoint=None):
    thread = {"thread_id": str(index), **({"checkpoint_id": checkpoint} if checkpoint else {})}
    return {"recursion_limit": 272, "configurable": thread}


def snapshot(index):
    """The call's state as the checkpointer holds it, read the way the application is run."""
    return loop.run(application.aget_state(config(index)))


def run(payload, index):
    """One invocation: a state, with the pauses it stopped at."""
    checkpoint = None

    async def chunks():
        return [chunk async for chunk in application.astream_events(payload, config(index, checkpoint), durability="sync", output_keys=application.output_channels, version="v2")]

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


CALLS = [{'flag': True, 'flag2': False, 'text': '{x}', 'text2': '\r\n \u200ba bnull\\ ☃☃\x1b[0mhellonull{"a": 1}a\n\tb\x1b[0m☃☃"中文helloa\n\tbéa\n\tbhello\u200ba b null\x1b[0m\u200b\u200béhello\x00"\u200béé\x1b[0m中文\u200b\\😀{x}\u200ba\n\tb \x1b[0m</s></s>\r\n\\☃</s>helloa\n\tb😀 😀a\n\tbhello\x1b[0ménull\u200b\x1b[0mnull{x}{"a": 1}</s>😀"\x1b[0m\\\x1b[0m☃\x00hello{x}a b{x}"\x00\\</s>{x}é"😀hello中文a\n\tb""\\hello\r\na b\x00é\r\né中文 \x00😀😀中文中文\\"helloa b\r\n\x1b[0m"a\n\tba b😀{"a": 1}中文é{"a": 1}\u200b\x1b[0m\\</s>\x00hello{x}\\😀é\\a\n\tb☃</s>☃hello☃☃"😀{x}"\x1b[0m\x00\x00中文{"a": 1}helloa\n\tb\x00helloé☃"😀a b\x1b[0ma bé\\\x1b[0m\r\né😀☃\x00"\u200b\\{"a": 1}中文\\ééhellohelloa\n\tb\r\n</s>{x}a b\x00\\\x1b[0m☃中文\x00a\n\tb{"a": 1}☃\u200bhello\x00a\n\tba\n\tbnull\x00☃a bhello  \x1b[0ma b</s>null\x1b[0ma b\x1b[0m\x00 \x1b[0mé中文中文 \u200b\r\né中文hello中文é\r\n a bnull', 'x': 0, 'x2': -9007199254740993}, {'flag': True, 'flag2': False, 'text': '{x}', 'text2': '\r\n \u200ba bnull\\ ☃☃\x1b[0mhellonull{"a": 1}a\n\tb\x1b[0m☃☃"中文helloa\n\tbéa\n\tbhello\u200ba b null\x1b[0m\u200b\u200béhello\x00"\u200béé\x1b[0m中文\u200b\\😀{x}\u200ba\n\tb \x1b[0m</s></s>\r\n\\☃</s>helloa\n\tb😀 😀a\n\tbhello\x1b[0ménull\u200b\x1b[0mnull{x}{"a": 1}</s>😀"\x1b[0m\\\x1b[0m☃\x00hello{x}a b{x}"\x00\\</s>{x}é"😀hello中文a\n\tb""\\hello\r\na b\x00é\r\né中文 \x00😀😀中文中文\\"helloa b\r\n\x1b[0m"a\n\tba b😀{"a": 1}中文é{"a": 1}\u200b\x1b[0m\\</s>\x00hello{x}\\😀é\\a\n\tb☃</s>☃hello☃☃"😀{x}"\x1b[0m\x00\x00中文{"a": 1}helloa\n\tb\x00helloé☃"😀a b\x1b[0ma bé\\\x1b[0m\r\né😀☃\x00"\u200b\\{"a": 1}中文\\ééhellohelloa\n\tb\r\n</s>{x}a b\x00\\\x1b[0m☃中文\x00a\n\tb{"a": 1}☃\u200bhello\x00a\n\tba\n\tbnull\x00☃a bhello  \x1b[0ma b</s>null\x1b[0ma b\x1b[0m\x00 \x1b[0mé中文中文 \u200b\r\né中文hello中文é\r\n a bnull', 'x': 0, 'x2': -9007199254740993}, {'flag': True, 'flag2': True, 'text': '\r\n', 'text2': '☃', 'x': -9223372036854775808, 'x2': 21}, {'flag': False, 'flag2': False, 'text': '\\', 'text2': '', 'x': -3, 'x2': -9007199254740993}, {'flag': False, 'flag2': False, 'text': '\\', 'text2': '', 'x': -3, 'x2': -9007199254740993}]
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
ADDRESSES = [('other', 'a')]
observed["heap"] = [[list(address), item.value["value"]] for address in ADDRESSES
                    if (item := store.get(address[:-1], address[-1])) is not None]
EXPECTED = {'outputs': [{'flag': True, 'flag2': False, 'text': '["{x}", "{x}"]', 'text2': '\r\n \u200ba bnull\\ ☃☃\x1b[0mhellonull{"a": 1}a\n\tb\x1b[0m☃☃"中文helloa\n\tbéa\n\tbhello\u200ba b null\x1b[0m\u200b\u200béhello\x00"\u200béé\x1b[0m中文\u200b\\😀{x}\u200ba\n\tb \x1b[0m</s></s>\r\n\\☃</s>helloa\n\tb😀 😀a\n\tbhello\x1b[0ménull\u200b\x1b[0mnull{x}{"a": 1}</s>😀"\x1b[0m\\\x1b[0m☃\x00hello{x}a b{x}"\x00\\</s>{x}é"😀hello中文a\n\tb""\\hello\r\na b\x00é\r\né中文 \x00😀😀中文中文\\"helloa b\r\n\x1b[0m"a\n\tba b😀{"a": 1}中文é{"a": 1}\u200b\x1b[0m\\</s>\x00hello{x}\\😀é\\a\n\tb☃</s>☃hello☃☃"😀{x}"\x1b[0m\x00\x00中文{"a": 1}helloa\n\tb\x00helloé☃"😀a b\x1b[0ma bé\\\x1b[0m\r\né😀☃\x00"\u200b\\{"a": 1}中文\\ééhellohelloa\n\tb\r\n</s>{x}a b\x00\\\x1b[0m☃中文\x00a\n\tb{"a": 1}☃\u200bhello\x00a\n\tba\n\tbnull\x00☃a bhello  \x1b[0ma b</s>null\x1b[0ma b\x1b[0m\x00 \x1b[0mé中文中文 \u200b\r\né中文hello中文é\r\n a bnull', 'x': 0, 'x2': -9007199254740993}, {'flag': True, 'flag2': False, 'text': '[-9007199254740993]', 'text2': '\r\n \u200ba bnull\\ ☃☃\x1b[0mhellonull{"a": 1}a\n\tb\x1b[0m☃☃"中文helloa\n\tbéa\n\tbhello\u200ba b null\x1b[0m\u200b\u200béhello\x00"\u200béé\x1b[0m中文\u200b\\😀{x}\u200ba\n\tb \x1b[0m</s></s>\r\n\\☃</s>helloa\n\tb😀 😀a\n\tbhello\x1b[0ménull\u200b\x1b[0mnull{x}{"a": 1}</s>😀"\x1b[0m\\\x1b[0m☃\x00hello{x}a b{x}"\x00\\</s>{x}é"😀hello中文a\n\tb""\\hello\r\na b\x00é\r\né中文 \x00😀😀中文中文\\"helloa b\r\n\x1b[0m"a\n\tba b😀{"a": 1}中文é{"a": 1}\u200b\x1b[0m\\</s>\x00hello{x}\\😀é\\a\n\tb☃</s>☃hello☃☃"😀{x}"\x1b[0m\x00\x00中文{"a": 1}helloa\n\tb\x00helloé☃"😀a b\x1b[0ma bé\\\x1b[0m\r\né😀☃\x00"\u200b\\{"a": 1}中文\\ééhellohelloa\n\tb\r\n</s>{x}a b\x00\\\x1b[0m☃中文\x00a\n\tb{"a": 1}☃\u200bhello\x00a\n\tba\n\tbnull\x00☃a bhello  \x1b[0ma b</s>null\x1b[0ma b\x1b[0m\x00 \x1b[0mé中文中文 \u200b\r\né中文hello中文é\r\n a bnull', 'x': 0, 'x2': -9007199254740993}, {'flag': True, 'flag2': True, 'text': '["", 21, "", false]', 'text2': '☃', 'x': -9223372036854775808, 'x2': 21}, {'flag': False, 'flag2': False, 'text': '["\\\\", "\\\\"]', 'text2': '', 'x': -3, 'x2': -9007199254740993}, {'flag': False, 'flag2': False, 'text': '[-9007199254740993]', 'text2': '', 'x': -3, 'x2': -9007199254740993}], 'failure': None, 'replies': {'r.0': 5}, 'heap': [[['other', 'a'], True]]}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
