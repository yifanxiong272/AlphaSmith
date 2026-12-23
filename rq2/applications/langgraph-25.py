# A test case of α-Smith on langgraph 1.2.18: inconclusive.
# Observed: agentsmith.execution.Stalled: no CPU progress for 2.0 s

import asyncio
import functools
import hashlib
import inspect
import json
import time
import os
import sqlite3
import tempfile
from functools import reduce

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import StructuredTool
from langgraph.cache.memory import InMemoryCache
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.func import entrypoint, task
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import CachePolicy, Command


REPLIES = {'r.1': [{'answer': [{'call': 'c0'}, {'call': 'c3'}, {'call': 'c2'}, {'call': 'c1'}, {'call': 'c4'}, {'field': 'j'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't1'}, {'args': {'p0': '\x1b[0m\x00\r\né" \x00中文  a b中文☃{x}中文"{"a": 1}☃a ba\n\tb😀\x00\x00\\\x1b[0m{"a": 1} 😀a b\x1b[0m\r\nnull☃a b\r\néhello\x1b[0m\x1b[0m中文{x}</s>\x00é\x1b[0mnull \x00"éa\n\tb中文\r\n" \x1b[0mhello\x00😀 😀hello\r\n中文hello\x00a\n\tba ba b\\'}, 'id': 'c1', 'name': 't0'}], [{'args': {}, 'id': 'c2', 'name': 't1'}, {'args': {'p0': 'hello'}, 'id': 'c3', 'name': 't0'}, {'args': {}, 'id': 'c4', 'name': 't1'}]]}, {'answer': [], 'turns': []}]}  # What the environment answers each node, in order, cycling.


seen: dict = {}  # The replies each node consumed.


class Failure(Exception):
    """A failure that the workflow raises by design, named after the node that raises it."""


def reply(uid):
    """A node's next reply: its k-th interaction with the environment gets its k-th reply."""
    seen[uid] = seen.get(uid, 0) + 1
    return REPLIES[uid][(seen[uid] - 1) % len(REPLIES[uid])]


class ToolFailure(Exception):
    """A tool that fails on its arguments; the agent loop answers it to the model as an error result."""


SEED = '690eb8fd6f1b6293'  # Fixes the waits of this application's schedule.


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
PATH = os.path.join(tempfile.mkdtemp(), "checkpoints.sqlite")
connections = []


def r_1_t0(*, p0: str) -> str:
    """Generated deterministic tool."""
    return p0 + p0


def r_1_t1() -> bool:
    """Generated deterministic tool."""
    return not True


@task(cache_policy=CachePolicy())
def r_0_0_0_0_0(state):
    time.sleep(wait("r.0.0.0.0.0", state))
    return {"x": len(state["text"])}


@task(cache_policy=CachePolicy())
def r_0_0_1_0_0(state):
    futures = [r_0_0_1_0_0_0({**state, "k": i}) for i in range(max(0, min(state["x"], 3)))]
    updates = [future.result() for future in futures]
    u_r_0_0_1_0_0 = {"x": reduce(lambda a, b: a + b, (update["x"] for update in updates), 0)}
    return u_r_0_0_1_0_0


@task(cache_policy=CachePolicy())
def r_0_0_1_0_0_0(state):
    try:
        u_r_0_0_1_0_0_0 = r_0_0_1_0_0_0_0(state).result()  # The body's task bounds the failure.
    except Failure:
        u_r_0_0_1_0_0_0 = None
    if u_r_0_0_1_0_0_0 is None:
        u_r_0_0_1_0_0_0_1 = r_0_0_1_0_0_0_1(state).result()
        u_r_0_0_1_0_0_0 = u_r_0_0_1_0_0_0_1
    u_r_0_0_1_0_0_0 = {key: {**state, **u_r_0_0_1_0_0_0}[key] for key in ("x", )}
    return u_r_0_0_1_0_0_0


@task(cache_policy=CachePolicy())
def r_0_0_1_0_0_0_0(state):
    time.sleep(wait("r.0.0.1.0.0.0.0", state))
    if state["flag2"]:
        raise Failure("r.0.0.1.0.0.0.0")
    return {"x": state["x"]}


@task(cache_policy=CachePolicy())
def r_0_0_1_0_0_0_1(state):
    time.sleep(wait("r.0.0.1.0.0.0.1", state))
    return {"x": len(state["text"])}


@task(cache_policy=CachePolicy())
def r_0_1_0(state):
    futures = [r_0_1_0_0({**state, "j": i}) for i in range(max(0, min(state["x"], 3)))]
    updates = [future.result() for future in futures]
    u_r_0_1_0 = {"j": reduce(lambda a, b: a + b, (update["j"] for update in updates), 0)}
    return u_r_0_1_0


@task(cache_policy=CachePolicy())
def r_0_1_0_0(state):
    u_r_0_1_0_0 = r_0_1_0_0_0(state).result()
    return u_r_0_1_0_0


@task(cache_policy=CachePolicy())
def r_0_1_0_0_0(state):
    u_r_0_1_0_0_0 = {}
    for _ in range(3):
        u_r_0_1_0_0_0_0 = r_0_1_0_0_0_0({**state, **u_r_0_1_0_0_0}).result()
        u_r_0_1_0_0_0.update(u_r_0_1_0_0_0_0)
    return u_r_0_1_0_0_0


@task(cache_policy=CachePolicy())
def r_0_1_0_0_0_0(state):
    time.sleep(wait("r.0.1.0.0.0.0", state))
    if state["flag"]:
        raise Failure("r.0.1.0.0.0.0")
    return {"j": state["j"]}


@task
def r_1(state):
    time.sleep(wait("r.1", state))
    script = REPLIES["r.1"][seen.get("r.1", 0) % len(REPLIES["r.1"])]
    model = Streaming(turns=script["turns"], answer=script["answer"], returns={'t0': 'str', 't1': 'bool'})
    agent = agent_graph(model, [StructuredTool.from_function(r_1_t0, name="t0"), StructuredTool.from_function(r_1_t1, name="t1")], interceptor("forward", {'t0': 'str', 't1': 'bool'}), None)
    prompt = HumanMessage(json.dumps({"flag": state["flag"], "j": state["j"]}, ensure_ascii=False, sort_keys=True))
    result = agent.invoke({"messages": [prompt]})
    seen["r.1"] = seen.get("r.1", 0) + 1
    answer = result["messages"][-1].content  # Text, or the text blocks of a streamed answer.
    return {"slot": answer if isinstance(answer, str) else "".join(block["text"] for block in answer)}


def workflow(state):
    u_r_0_0_0 = {}
    for _ in range(1):
        futures = [r_0_0_0_0_0({**{**state, **u_r_0_0_0}, "j": i}) for i in range(max(0, min({**state, **u_r_0_0_0}["x"], 3)))]
        updates = [future.result() for future in futures]
        u_r_0_0_0_0 = {"x": reduce(lambda a, b: a + b, (update["x"] for update in updates), 0)}
        u_r_0_0_0.update(u_r_0_0_0_0)
    u_r_0_0_1 = {}
    for _ in range(2):
        u_r_0_0_1_0 = r_0_0_1_0_0({**{**state, **u_r_0_0_0}, **u_r_0_0_1}).result()
        u_r_0_0_1.update(u_r_0_0_1_0)
    u_r_0_0 = {**u_r_0_0_0, **u_r_0_0_1}
    futures = [r_0_1_0({**{**state, **u_r_0_0}, "i": i}) for i in range(max(0, min({**state, **u_r_0_0}["x"], 3)))]
    updates = [future.result() for future in futures]
    u_r_0_1 = {"j": reduce(lambda a, b: a + b, (update["j"] for update in updates), 0)}
    u_r_0 = {**u_r_0_0, **u_r_0_1}
    u_r_1 = r_1({**state, **u_r_0}).result()
    u_r = {**u_r_0, **u_r_1}
    return {**state, **u_r}


def build():
    """The application, as it is built at the start and again after a restart."""
    while connections:
        connections.pop().close()
    connections.append(sqlite3.connect(PATH, check_same_thread=False))
    saver = slowed(SqliteSaver, 'put', 'put_writes')(connections[-1])
    application = entrypoint(checkpointer=saver, cache=cache)(workflow)
    return application


def config(index, checkpoint=None):
    thread = {"thread_id": str(index), **({"checkpoint_id": checkpoint} if checkpoint else {})}
    return {"recursion_limit": 416, "configurable": thread}


def snapshot(index):
    """The call's state as the checkpointer holds it, read the way the application is run."""
    return application.get_state(config(index))


def run(payload, index):
    """One invocation: a state, with the pauses it stopped at."""
    checkpoint = None
    return final(application.stream(payload, config(index, checkpoint), interrupt_after="*", output_keys=application.output_channels, stream_mode=['values', 'updates', 'messages', 'custom', 'debug', 'tasks', 'checkpoints'], subgraphs=True))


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


CALLS = [{'flag': False, 'flag2': False, 'flag3': False, 'text': '\r\n☃\x00中文{x}hello\r\n"a b{x}</s>{x}\r\n"hello\u200b中文"é☃nulla b😀{x}\x1b[0m\x00\x1b[0m\r\n中文null""😀"\x00☃nullé{"a": 1}\x1b[0mé ☃\u200b\u200b\u200b\x00\r\n" ☃中文hello{x}中文\r\nhello\x1b[0mnull{x}a\n\tbénullé中文\\hello\r\n\r\n{x}{x}hello中文😀hello{x}\\😀""\x1b[0m</s> 中文\x1b[0m\u200ba bhello\r\n\r\n😀a b中文{"a": 1}\u200b é{"a": 1} \r\nhello\x00☃\x00énull</s></s>\x1b[0m</s>"\\"\u200b☃\\中文\\{x}中文éa ba\n\tb{x}\r\n  \r\nnull\x00\r\n ☃\x00\x1b[0m\x00☃{x}a ba\n\tb \x00{x}a\n\tb"\x00a bhello☃ "{x}a\n\tb\\{"a": 1}\x00"\u200b☃éhello{x}\x1b[0m</s>中文\r\n☃helloa\n\tb\x1b[0m"\x1b[0m\r\n\u200bhellohello\x1b[0m{"a": 1}</s>éhello😀é😀éhello\\{"a": 1}"é\r\na\n\tba\n\tba bé\r\n\x1b[0m\\😀a\n\tb</s>\x1b[0m\x1b[0m{x}\u200b\x00☃☃{x}</s>{"a": 1}</s>\x00\x1b[0mhello😀a b\u200b\x00a b\r\n\r\n{x}\x00\u200b\r\n😀☃a bé中文\u200b\u200b\\a\n\tba b😀{x}éhello\r\n\u200b\u200b\r\n{"a": 1}\r\n☃\\☃☃\r\n\x1b[0m☃a ba b ☃{"a": 1}{"a": 1}\u200béa b"\u200b{x}hello\u200ba\n\tb\r\n☃☃ " {"a": 1}a ba\n\tb\r\n\\\x1b[0mhello{"a": 1}', 'x': 16}, {'flag': False, 'flag2': True, 'flag3': True, 'text': '\u200b', 'x': -2147483648}, {'flag': False, 'flag2': True, 'flag3': False, 'text': '</s>', 'x': -3}, {'flag': False, 'flag2': False, 'flag3': False, 'text': '\r\n☃\x00中文{x}hello\r\n"a b{x}</s>{x}\r\n"hello\u200b中文"é☃nulla b😀{x}\x1b[0m\x00\x1b[0m\r\n中文null""😀"\x00☃nullé{"a": 1}\x1b[0mé ☃\u200b\u200b\u200b\x00\r\n" ☃中文hello{x}中文\r\nhello\x1b[0mnull{x}a\n\tbénullé中文\\hello\r\n\r\n{x}{x}hello中文😀hello{x}\\😀""\x1b[0m</s> 中文\x1b[0m\u200ba bhello\r\n\r\n😀a b中文{"a": 1}\u200b é{"a": 1} \r\nhello\x00☃\x00énull</s></s>\x1b[0m</s>"\\"\u200b☃\\中文\\{x}中文éa ba\n\tb{x}\r\n  \r\nnull\x00\r\n ☃\x00\x1b[0m\x00☃{x}a ba\n\tb \x00{x}a\n\tb"\x00a bhello☃ "{x}a\n\tb\\{"a": 1}\x00"\u200b☃éhello{x}\x1b[0m</s>中文\r\n☃helloa\n\tb\x1b[0m"\x1b[0m\r\n\u200bhellohello\x1b[0m{"a": 1}</s>éhello😀é😀éhello\\{"a": 1}"é\r\na\n\tba\n\tba bé\r\n\x1b[0m\\😀a\n\tb</s>\x1b[0m\x1b[0m{x}\u200b\x00☃☃{x}</s>{"a": 1}</s>\x00\x1b[0mhello😀a b\u200b\x00a b\r\n\r\n{x}\x00\u200b\r\n😀☃a bé中文\u200b\u200b\\a\n\tba b😀{x}éhello\r\n\u200b\u200b\r\n{"a": 1}\r\n☃\\☃☃\r\n\x1b[0m☃a ba b ☃{"a": 1}{"a": 1}\u200béa b"\u200b{x}hello\u200ba\n\tb\r\n☃☃ " {"a": 1}a ba\n\tb\r\n\\\x1b[0mhello{"a": 1}', 'x': 16}, {'flag': False, 'flag2': False, 'flag3': False, 'text': '\r\n☃\x00中文{x}hello\r\n"a b{x}</s>{x}\r\n"hello\u200b中文"é☃nulla b😀{x}\x1b[0m\x00\x1b[0m\r\n中文null""😀"\x00☃nullé{"a": 1}\x1b[0mé ☃\u200b\u200b\u200b\x00\r\n" ☃中文hello{x}中文\r\nhello\x1b[0mnull{x}a\n\tbénullé中文\\hello\r\n\r\n{x}{x}hello中文😀hello{x}\\😀""\x1b[0m</s> 中文\x1b[0m\u200ba bhello\r\n\r\n😀a b中文{"a": 1}\u200b é{"a": 1} \r\nhello\x00☃\x00énull</s></s>\x1b[0m</s>"\\"\u200b☃\\中文\\{x}中文éa ba\n\tb{x}\r\n  \r\nnull\x00\r\n ☃\x00\x1b[0m\x00☃{x}a ba\n\tb \x00{x}a\n\tb"\x00a bhello☃ "{x}a\n\tb\\{"a": 1}\x00"\u200b☃éhello{x}\x1b[0m</s>中文\r\n☃helloa\n\tb\x1b[0m"\x1b[0m\r\n\u200bhellohello\x1b[0m{"a": 1}</s>éhello😀é😀éhello\\{"a": 1}"é\r\na\n\tba\n\tba bé\r\n\x1b[0m\\😀a\n\tb</s>\x1b[0m\x1b[0m{x}\u200b\x00☃☃{x}</s>{"a": 1}</s>\x00\x1b[0mhello😀a b\u200b\x00a b\r\n\r\n{x}\x00\u200b\r\n😀☃a bé中文\u200b\u200b\\a\n\tba b😀{x}éhello\r\n\u200b\u200b\r\n{"a": 1}\r\n☃\\☃☃\r\n\x1b[0m☃a ba b ☃{"a": 1}{"a": 1}\u200béa b"\u200b{x}hello\u200ba\n\tb\r\n☃☃ " {"a": 1}a ba\n\tb\r\n\\\x1b[0mhello{"a": 1}', 'x': 16}]
RESUMES = 0  # How often a failed call is resumed.
RESUMABLE = ['r.0.1.0.0.0.0']  # The failures that a call is resumed from.

observed = {"outputs": [], "failure": None}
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
        connections.pop().close()
observed["replies"] = dict(sorted(seen.items()))
observed["heap"] = []
EXPECTED = {'outputs': [{'flag': False, 'flag2': False, 'flag3': False, 'text': '\r\n☃\x00中文{x}hello\r\n"a b{x}</s>{x}\r\n"hello\u200b中文"é☃nulla b😀{x}\x1b[0m\x00\x1b[0m\r\n中文null""😀"\x00☃nullé{"a": 1}\x1b[0mé ☃\u200b\u200b\u200b\x00\r\n" ☃中文hello{x}中文\r\nhello\x1b[0mnull{x}a\n\tbénullé中文\\hello\r\n\r\n{x}{x}hello中文😀hello{x}\\😀""\x1b[0m</s> 中文\x1b[0m\u200ba bhello\r\n\r\n😀a b中文{"a": 1}\u200b é{"a": 1} \r\nhello\x00☃\x00énull</s></s>\x1b[0m</s>"\\"\u200b☃\\中文\\{x}中文éa ba\n\tb{x}\r\n  \r\nnull\x00\r\n ☃\x00\x1b[0m\x00☃{x}a ba\n\tb \x00{x}a\n\tb"\x00a bhello☃ "{x}a\n\tb\\{"a": 1}\x00"\u200b☃éhello{x}\x1b[0m</s>中文\r\n☃helloa\n\tb\x1b[0m"\x1b[0m\r\n\u200bhellohello\x1b[0m{"a": 1}</s>éhello😀é😀éhello\\{"a": 1}"é\r\na\n\tba\n\tba bé\r\n\x1b[0m\\😀a\n\tb</s>\x1b[0m\x1b[0m{x}\u200b\x00☃☃{x}</s>{"a": 1}</s>\x00\x1b[0mhello😀a b\u200b\x00a b\r\n\r\n{x}\x00\u200b\r\n😀☃a bé中文\u200b\u200b\\a\n\tba b😀{x}éhello\r\n\u200b\u200b\r\n{"a": 1}\r\n☃\\☃☃\r\n\x1b[0m☃a ba b ☃{"a": 1}{"a": 1}\u200béa b"\u200b{x}hello\u200ba\n\tb\r\n☃☃ " {"a": 1}a ba\n\tb\r\n\\\x1b[0mhello{"a": 1}', 'x': 19332, 'j': 9, 'slot': '[false, "hellohello", false, "\\u001b[0m\\u0000\\r\\né\\" \\u0000中文  a b中文☃{x}中文\\"{\\"a\\": 1}☃a ba\\n\\tb😀\\u0000\\u0000\\\\\\u001b[0m{\\"a\\": 1} 😀a b\\u001b[0m\\r\\nnull☃a b\\r\\néhello\\u001b[0m\\u001b[0m中文{x}</s>\\u0000é\\u001b[0mnull \\u0000\\"éa\\n\\tb中文\\r\\n\\" \\u001b[0mhello\\u0000😀 😀hello\\r\\n中文hello\\u0000a\\n\\tba ba b\\\\\\u001b[0m\\u0000\\r\\né\\" \\u0000中文  a b中文☃{x}中文\\"{\\"a\\": 1}☃a ba\\n\\tb😀\\u0000\\u0000\\\\\\u001b[0m{\\"a\\": 1} 😀a b\\u001b[0m\\r\\nnull☃a b\\r\\néhello\\u001b[0m\\u001b[0m中文{x}</s>\\u0000é\\u001b[0mnull \\u0000\\"éa\\n\\tb中文\\r\\n\\" \\u001b[0mhello\\u0000😀 😀hello\\r\\n中文hello\\u0000a\\n\\tba ba b\\\\", false, 9]'}, {'flag': False, 'flag2': True, 'flag3': True, 'text': '\u200b', 'x': 0, 'j': 0, 'slot': '[]'}, {'flag': False, 'flag2': True, 'flag3': False, 'text': '</s>', 'x': 0, 'j': 0, 'slot': '[false, "hellohello", false, "\\u001b[0m\\u0000\\r\\né\\" \\u0000中文  a b中文☃{x}中文\\"{\\"a\\": 1}☃a ba\\n\\tb😀\\u0000\\u0000\\\\\\u001b[0m{\\"a\\": 1} 😀a b\\u001b[0m\\r\\nnull☃a b\\r\\néhello\\u001b[0m\\u001b[0m中文{x}</s>\\u0000é\\u001b[0mnull \\u0000\\"éa\\n\\tb中文\\r\\n\\" \\u001b[0mhello\\u0000😀 😀hello\\r\\n中文hello\\u0000a\\n\\tba ba b\\\\\\u001b[0m\\u0000\\r\\né\\" \\u0000中文  a b中文☃{x}中文\\"{\\"a\\": 1}☃a ba\\n\\tb😀\\u0000\\u0000\\\\\\u001b[0m{\\"a\\": 1} 😀a b\\u001b[0m\\r\\nnull☃a b\\r\\néhello\\u001b[0m\\u001b[0m中文{x}</s>\\u0000é\\u001b[0mnull \\u0000\\"éa\\n\\tb中文\\r\\n\\" \\u001b[0mhello\\u0000😀 😀hello\\r\\n中文hello\\u0000a\\n\\tba ba b\\\\", false, 0]'}, {'flag': False, 'flag2': False, 'flag3': False, 'text': '\r\n☃\x00中文{x}hello\r\n"a b{x}</s>{x}\r\n"hello\u200b中文"é☃nulla b😀{x}\x1b[0m\x00\x1b[0m\r\n中文null""😀"\x00☃nullé{"a": 1}\x1b[0mé ☃\u200b\u200b\u200b\x00\r\n" ☃中文hello{x}中文\r\nhello\x1b[0mnull{x}a\n\tbénullé中文\\hello\r\n\r\n{x}{x}hello中文😀hello{x}\\😀""\x1b[0m</s> 中文\x1b[0m\u200ba bhello\r\n\r\n😀a b中文{"a": 1}\u200b é{"a": 1} \r\nhello\x00☃\x00énull</s></s>\x1b[0m</s>"\\"\u200b☃\\中文\\{x}中文éa ba\n\tb{x}\r\n  \r\nnull\x00\r\n ☃\x00\x1b[0m\x00☃{x}a ba\n\tb \x00{x}a\n\tb"\x00a bhello☃ "{x}a\n\tb\\{"a": 1}\x00"\u200b☃éhello{x}\x1b[0m</s>中文\r\n☃helloa\n\tb\x1b[0m"\x1b[0m\r\n\u200bhellohello\x1b[0m{"a": 1}</s>éhello😀é😀éhello\\{"a": 1}"é\r\na\n\tba\n\tba bé\r\n\x1b[0m\\😀a\n\tb</s>\x1b[0m\x1b[0m{x}\u200b\x00☃☃{x}</s>{"a": 1}</s>\x00\x1b[0mhello😀a b\u200b\x00a b\r\n\r\n{x}\x00\u200b\r\n😀☃a bé中文\u200b\u200b\\a\n\tba b😀{x}éhello\r\n\u200b\u200b\r\n{"a": 1}\r\n☃\\☃☃\r\n\x1b[0m☃a ba b ☃{"a": 1}{"a": 1}\u200béa b"\u200b{x}hello\u200ba\n\tb\r\n☃☃ " {"a": 1}a ba\n\tb\r\n\\\x1b[0mhello{"a": 1}', 'x': 19332, 'j': 9, 'slot': '[]'}, {'flag': False, 'flag2': False, 'flag3': False, 'text': '\r\n☃\x00中文{x}hello\r\n"a b{x}</s>{x}\r\n"hello\u200b中文"é☃nulla b😀{x}\x1b[0m\x00\x1b[0m\r\n中文null""😀"\x00☃nullé{"a": 1}\x1b[0mé ☃\u200b\u200b\u200b\x00\r\n" ☃中文hello{x}中文\r\nhello\x1b[0mnull{x}a\n\tbénullé中文\\hello\r\n\r\n{x}{x}hello中文😀hello{x}\\😀""\x1b[0m</s> 中文\x1b[0m\u200ba bhello\r\n\r\n😀a b中文{"a": 1}\u200b é{"a": 1} \r\nhello\x00☃\x00énull</s></s>\x1b[0m</s>"\\"\u200b☃\\中文\\{x}中文éa ba\n\tb{x}\r\n  \r\nnull\x00\r\n ☃\x00\x1b[0m\x00☃{x}a ba\n\tb \x00{x}a\n\tb"\x00a bhello☃ "{x}a\n\tb\\{"a": 1}\x00"\u200b☃éhello{x}\x1b[0m</s>中文\r\n☃helloa\n\tb\x1b[0m"\x1b[0m\r\n\u200bhellohello\x1b[0m{"a": 1}</s>éhello😀é😀éhello\\{"a": 1}"é\r\na\n\tba\n\tba bé\r\n\x1b[0m\\😀a\n\tb</s>\x1b[0m\x1b[0m{x}\u200b\x00☃☃{x}</s>{"a": 1}</s>\x00\x1b[0mhello😀a b\u200b\x00a b\r\n\r\n{x}\x00\u200b\r\n😀☃a bé中文\u200b\u200b\\a\n\tba b😀{x}éhello\r\n\u200b\u200b\r\n{"a": 1}\r\n☃\\☃☃\r\n\x1b[0m☃a ba b ☃{"a": 1}{"a": 1}\u200béa b"\u200b{x}hello\u200ba\n\tb\r\n☃☃ " {"a": 1}a ba\n\tb\r\n\\\x1b[0mhello{"a": 1}', 'x': 19332, 'j': 9, 'slot': '[false, "hellohello", false, "\\u001b[0m\\u0000\\r\\né\\" \\u0000中文  a b中文☃{x}中文\\"{\\"a\\": 1}☃a ba\\n\\tb😀\\u0000\\u0000\\\\\\u001b[0m{\\"a\\": 1} 😀a b\\u001b[0m\\r\\nnull☃a b\\r\\néhello\\u001b[0m\\u001b[0m中文{x}</s>\\u0000é\\u001b[0mnull \\u0000\\"éa\\n\\tb中文\\r\\n\\" \\u001b[0mhello\\u0000😀 😀hello\\r\\n中文hello\\u0000a\\n\\tba ba b\\\\\\u001b[0m\\u0000\\r\\né\\" \\u0000中文  a b中文☃{x}中文\\"{\\"a\\": 1}☃a ba\\n\\tb😀\\u0000\\u0000\\\\\\u001b[0m{\\"a\\": 1} 😀a b\\u001b[0m\\r\\nnull☃a b\\r\\néhello\\u001b[0m\\u001b[0m中文{x}</s>\\u0000é\\u001b[0mnull \\u0000\\"éa\\n\\tb中文\\r\\n\\" \\u001b[0mhello\\u0000😀 😀hello\\r\\n中文hello\\u0000a\\n\\tba ba b\\\\", false, 9]'}], 'failure': None, 'replies': {'r.1': 5}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
