# A test case of α-Smith on langgraph 1.2.12: finding.
# Observed: the run ends as ok, and differs from the expected one below.

import asyncio
import functools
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
from langgraph.cache.memory import InMemoryCache
from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.runtime import Runtime
from langgraph.types import Command, TimeoutPolicy, interrupt


REPLIES = {'r.0': [{'answer': [{'call': 'c1'}, {'call': 'c0'}, {'field': 'flag'}, {'call': 'c2'}], 'turns': [[{'args': {'p0': True}, 'id': 'c0', 'name': 't1'}, {'args': {}, 'id': 'c1', 'name': 't0'}, {'args': {'p0': False}, 'id': 'c2', 'name': 't1'}]]}, {'answer': [{'call': 'c2'}, {'call': 'c0'}, {'call': 'c3'}, {'call': 'c1'}], 'turns': [[{'args': {'p0': True}, 'id': 'c0', 'name': 't1'}, {'args': {'p0': False}, 'id': 'c1', 'name': 't1'}, {'args': {'p0': True}, 'id': 'c2', 'name': 't1'}], [{'args': {}, 'id': 'c3', 'name': 't0'}]]}], 'r.1.0.0': [9223372036854775807], 'r.1.0.1': [{'answer': [{'call': 'c1'}, {'call': 'c0'}, {'call': 'c2'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't0'}], [{'args': {}, 'id': 'c2', 'name': 't0'}]]}, {'answer': [], 'turns': []}]}  # What the environment answers each node, in order, cycling.


seen: dict = {}  # The replies each node consumed.


class Failure(Exception):
    """A failure that the workflow raises by design, named after the node that raises it."""


def reply(uid):
    """A node's next reply: its k-th interaction with the environment gets its k-th reply."""
    seen[uid] = seen.get(uid, 0) + 1
    return REPLIES[uid][(seen[uid] - 1) % len(REPLIES[uid])]


class ToolFailure(Exception):
    """A tool that fails on its arguments; the agent loop answers it to the model as an error result."""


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


cache = InMemoryCache()
TIMEOUT = TimeoutPolicy(run_timeout=3600)  # Never reached.
PATH = os.path.join(tempfile.mkdtemp(), "checkpoints.sqlite")
connections = []


async def connect():
    return slowed(AsyncSqliteSaver, 'aput', 'aput_writes')(await aiosqlite.connect(PATH), serde=EncryptedSerializer(Masked()))


def r_0_t0() -> bool:
    """Generated deterministic tool."""
    return -2 < 3


def r_0_t1(*, p0: bool) -> bool:
    """Generated deterministic tool."""
    return not p0


def r_1_0_1_t0() -> bool:
    """Generated deterministic tool."""
    return 3 < -9223372036854775808


def r_1_0_1_t1(*, p0: str='a\n\tb') -> bool:
    """Generated deterministic tool."""
    return '中文 a\n\tb中文中文hello\x00😀a\n\tb😀a béa b中文null\x1b[0m\u200b中文a b</s>\r\n{x}a\n\tbhello \u200b</s>\x1b[0ma\n\tb😀helloa b☃\x00hello😀</s>a\n\tb☃a ba ba\n\tb</s></s> a\n\tb</s>helloé\u200b😀\x00a\n\tb\x1b[0m\x1b[0m😀 中文中文a\n\tb中文中文"☃énull\x1b[0ma\n\tb{x}\x00\x00a\n\tb\\中文中文\u200bé\x00a b\x1b[0m\x1b[0m\x00é\x00 {"a": 1}{"a": 1}</s>\u200b\r\n"\r\n"😀😀a\n\tba b☃ \u200b\r\n\\"</s>hello\u200b\x1b[0m😀\x00a b中文中文a\n\tb😀nulléhelloa\n\tb\\é éa b\x00null中文\x1b[0m😀\x1b[0m{"a": 1}\u200b\x1b[0m中文\x00nullhello\u200bhello{x}a\n\tb\u200ba b\x00😀😀a\n\tbnull☃nullhelloa ba\n\tba b中文 a b\\{x} \\😀null\x1b[0mé</s>a b\u200b\r\n"null\r\n\x00a\n\tb中文"a ba\n\tb</s>{x}\x1b[0m\r\n"éa\n\tba\n\tba b\x00null{x}😀中文☃a b\x1b[0m\\a\n\tba b☃ a\n\tb☃\r\n😀☃😀 ☃"{x}\r\n  ☃a\n\tb"</s>{"a": 1}a\n\tb{"a": 1}😀a ba\n\tbéhello☃\x00a b"null\\\r\na b😀a ba\n\tba\n\tb中文中文a bnulla ba\n\tb\x1b[0m中文é</s>a b中文hello\r\n中文a\n\tb😀a\n\tb\x1b[0m\u200b"\x1b[0m\u200b\x00\u200bhello中文😀</s>😀null"a b' == p0


State = TypedDict("State", {"flag": bool, "text": str, "x": int, "slot": str})
Output_r_1_0 = TypedDict("Output_r_1_0", {"x": int, "slot": str})
Output_r = TypedDict("Output_r", {"flag": bool, "text": str, "x": int, "slot": str})


async def r_0_node(state: dict, runtime: Runtime):
    script = REPLIES["r.0"][seen.get("r.0", 0) % len(REPLIES["r.0"])]
    model = Streaming(turns=script["turns"], answer=script["answer"], returns={'t0': 'bool', 't1': 'bool'})
    agent = agent_graph(model, [StructuredTool.from_function(r_0_t0, name="t0"), StructuredTool.from_function(r_0_t1, name="t1")], interceptor("shift_int", {'t0': 'bool', 't1': 'bool'}), None)
    prompt = HumanMessage(json.dumps({"flag": state["flag"], "x": state["x"]}, ensure_ascii=False, sort_keys=True))
    result = await agent.ainvoke({"messages": [prompt]})
    seen["r.0"] = seen.get("r.0", 0) + 1
    answer = result["messages"][-1].content  # Text, or the text blocks of a streamed answer.
    return {"text": answer if isinstance(answer, str) else "".join(block["text"] for block in answer)}


async def r_1_0_0_node(state: dict, runtime: Runtime):
    return {"x": interrupt({"request": "r.1.0.0"})}


async def r_1_0_1_node(state: dict, runtime: Runtime):
    script = REPLIES["r.1.0.1"][seen.get("r.1.0.1", 0) % len(REPLIES["r.1.0.1"])]
    model = Streaming(turns=script["turns"], answer=script["answer"], returns={'t0': 'bool', 't1': 'bool'})
    agent = agent_graph(model, [StructuredTool.from_function(r_1_0_1_t0, name="t0"), StructuredTool.from_function(r_1_0_1_t1, name="t1")], interceptor("zero", {'t0': 'bool', 't1': 'bool'}), None)
    prompt = HumanMessage(json.dumps({}, ensure_ascii=False, sort_keys=True))
    result = await agent.ainvoke({"messages": [prompt]})
    seen["r.1.0.1"] = seen.get("r.1.0.1", 0) + 1
    answer = result["messages"][-1].content  # Text, or the text blocks of a streamed answer.
    return {"slot": answer if isinstance(answer, str) else "".join(block["text"] for block in answer)}


def r_1_0_fork(state: dict):
    return {}


def r_1_0_join(state: dict):
    successor = {**state, **{}}
    return Command(update={key: successor[key] for key in ("x", "slot", )}, goto="r_1_return", graph=Command.PARENT)


def r_1_return(state: dict):
    return {}


def compile_r_1_0():
    builder = StateGraph(State, output_schema=Output_r_1_0)
    builder.add_node("r_1_0_0_node", r_1_0_0_node, timeout=TIMEOUT)
    builder.add_node("r_1_0_1_node", r_1_0_1_node, timeout=TIMEOUT)
    builder.add_node("r_1_0_fork", r_1_0_fork)
    builder.add_node("r_1_0_join", r_1_0_join)
    builder.add_edge("r_1_0_fork", "r_1_0_0_node")
    builder.add_edge("r_1_0_fork", "r_1_0_1_node")
    builder.add_edge(['r_1_0_0_node', 'r_1_0_1_node'], "r_1_0_join")
    builder.add_edge(START, "r_1_0_fork")
    builder.add_edge("r_1_0_join", END)
    graph = builder.compile(cache=cache)
    return graph


def compile_r(checkpointer=None):
    builder = StateGraph(State, output_schema=Output_r)
    builder.add_node("r_0_node", r_0_node, timeout=TIMEOUT)
    builder.add_node("r_1_node", graph_r_1_0, timeout=TIMEOUT)
    builder.add_edge("r_1_node", "r_1_return")
    builder.add_node("r_1_return", r_1_return)
    builder.add_edge("r_0_node", "r_1_node")
    builder.add_edge(START, "r_0_node")
    builder.add_edge("r_1_return", END)
    graph = builder.compile(cache=cache, checkpointer=checkpointer)
    return graph


def build():
    """The application, as it is built at the start and again after a restart."""
    while connections:
        loop.run(connections.pop().close())
    saver = loop.run(connect())
    connections.append(saver.conn)
    global graph_r_1_0
    graph_r_1_0 = compile_r_1_0()
    application = compile_r(checkpointer=saver)
    return application


def config(index, checkpoint=None):
    thread = {"thread_id": str(index), **({"checkpoint_id": checkpoint} if checkpoint else {})}
    return {"recursion_limit": 112, "max_concurrency": 4, "configurable": thread}


def snapshot(index):
    """The call's state as the checkpointer holds it, read the way the application is run."""
    return loop.run(application.aget_state(config(index)))


def run(payload, index):
    """One invocation: a state, with the pauses it stopped at."""
    checkpoint = None
    if isinstance(payload, Command):
        checkpoint = snapshot(index).config["configurable"].get("checkpoint_id")

    async def chunks():
        return [chunk async for chunk in application.astream(payload, config(index, checkpoint), durability="sync", interrupt_after="*", output_keys=application.output_channels, stream_mode=["values", "tasks"])]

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


CALLS = [{'flag': True, 'text': '☃', 'x': 24}]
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
                    interrupts = snapshot(index).interrupts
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
observed["heap"] = []
EXPECTED = {'outputs': [{'flag': True, 'text': '[true, false, true, true]', 'x': 9223372036854775807, 'slot': '[false, false, false]'}], 'failure': None, 'replies': {'r.0': 1, 'r.1.0.0': 1, 'r.1.0.1': 1}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
