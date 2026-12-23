# A test case of α-Smith on langgraph 1.2.18: finding.
# Observed: agentsmith.contracts.SchemaViolation: step runs of ['r.0.1'] reported complete more than once

import hashlib
import json
import time
import os
import sqlite3
import tempfile
from typing import TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, HumanInTheLoopMiddleware, ToolErrorMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.cache.memory import InMemoryCache
from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import NodeError
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import CachePolicy, Command, RetryPolicy, interrupt


REPLIES = {'r.0.0.0.0': [2147483647, 0], 'r.0.1.0.1': [1], 'r.0.1.1': [{'answer': [], 'turns': []}]}  # What the environment answers each node, in order, cycling.


seen: dict = {}  # The replies each node consumed.


class Failure(Exception):
    """A failure that the workflow raises by design, named after the node that raises it."""


def reply(uid):
    """A node's next reply: its k-th interaction with the environment gets its k-th reply."""
    seen[uid] = seen.get(uid, 0) + 1
    return REPLIES[uid][(seen[uid] - 1) % len(REPLIES[uid])]


class ToolFailure(Exception):
    """A tool that fails on its arguments; the agent loop answers it to the model as an error result."""


SEED = 'a8275dc386c77e1b'  # Fixes the waits of this application's schedule.


RUNS: dict = {}  # How often a node ran on a state.


def wait(uid, state):
    """A short wait before a node runs, so that tasks interleave differently: fixed by the node, its state and how
    often it ran on that state."""
    key = f"{SEED}:{uid}:{json.dumps(state, sort_keys=True)}"
    RUNS[key] = RUNS.get(key, 0) + 1
    return (0.0, 0.0, 0.001, 0.003, 0.01)[hashlib.sha256(f"{key}:{RUNS[key]}".encode()).digest()[0] % 5]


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


def surfaced(exc, request):
    """A failing tool's error result for the model; any other exception propagates."""
    return "error" if isinstance(exc, ToolFailure) else None


async def asurfaced(exc, request):
    return surfaced(exc, request)


def created_agent(model, tools, wrapper=None, approval=None):
    """LangChain's agent factory, with the interceptor and the handling of tool errors as middleware. With
    `approval = (mode, uid)`, HumanInTheLoopMiddleware first asks to approve every tool call, describing it by the
    model node's identity."""
    class Intercept(AgentMiddleware):
        def wrap_tool_call(self, request, handler):
            return wrapper[0](request, handler)

        async def awrap_tool_call(self, request, handler):
            return await wrapper[1](request, handler)
    errors = ToolErrorMiddleware(on_error=surfaced, aon_error=asurfaced)
    middleware = [Intercept(), errors] if wrapper else [errors]
    if approval:
        mode, uid = approval
        middleware.insert(0, HumanInTheLoopMiddleware(
            {tool.name: {"allowed_decisions": ["approve"], "description": uid} for tool in tools}, interrupt_mode=mode))
    return create_agent(model, tools, middleware=middleware)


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


def r_0_1_1_t0(*, p0: int) -> str:
    """Generated deterministic tool."""
    return str(p0)


def r_0_1_1_t1(*, p0: int=0) -> int:
    """Generated deterministic tool."""
    return p0 + p0


State = TypedDict("State", {"flag": bool, "flag2": bool, "text": str, "text2": str, "x": int, "x2": int, "result": int})
Output_r_0_0_0_0 = TypedDict("Output_r_0_0_0_0", {"result": int})
Output_r_0_0_0 = TypedDict("Output_r_0_0_0", {"result": int})
Output_r_0_1_0 = TypedDict("Output_r_0_1_0", {"x2": int})
Output_r_0 = TypedDict("Output_r_0", {"result": int, "x2": int, "text": str})
Output_r = TypedDict("Output_r", {"flag": bool, "flag2": bool, "text": str, "text2": str, "x": int, "x2": int, "result": int})


def r_0_0_0_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.0.0.0.0", state))
    successor = {**state, **{"result": interrupt({"request": "r.0.0.0.0"})}}
    return Command(update={key: successor[key] for key in ("result", )}, goto="r_0_0_0_return", graph=Command.PARENT)


def r_0_0_0_return(state: dict):
    successor = {**state, **{}}
    return Command(update={key: successor[key] for key in ("result", )}, goto="r_0_0_return", graph=Command.PARENT)


def r_0_0_return(state: dict):
    return {}


def r_0_1_1_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.0.1.1", state))
    script = REPLIES["r.0.1.1"][seen.get("r.0.1.1", 0) % len(REPLIES["r.0.1.1"])]
    model = Streaming(turns=script["turns"], answer=script["answer"], returns={'t0': 'str', 't1': 'int'})
    agent = created_agent(model, [StructuredTool.from_function(r_0_1_1_t0, name="t0"), StructuredTool.from_function(r_0_1_1_t1, name="t1")], interceptor("forward", {'t0': 'str', 't1': 'int'}), None)
    prompt = HumanMessage(json.dumps({"flag": state["flag"], "flag2": state["flag2"]}, ensure_ascii=False, sort_keys=True))
    result = agent.invoke({"messages": [prompt]})
    seen["r.0.1.1"] = seen.get("r.0.1.1", 0) + 1
    answer = result["messages"][-1].content  # Text, or the text blocks of a streamed answer.
    return Command(update={"text": answer if isinstance(answer, str) else "".join(block["text"] for block in answer)}, goto="r_0_1_recover")


def r_0_1_node_handler(state: dict, error: NodeError, runtime: Runtime):
    if isinstance(error.error, BaseException) and not isinstance(error.error, Failure):
        raise error.error  # Not a failure of the workflow.
    return r_0_1_1_node(state, runtime)


def r_0_1_0_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.0.1.0.0", state))
    if state["flag"]:
        raise Failure("r.0.1.0.0")
    return {"x2": state["x2"]}


def r_0_1_0_1_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.0.1.0.1", state))
    return {"x2": interrupt({"request": "r.0.1.0.1"})}


def r_0_1_recover(state: dict):
    return {}


def r_0_fork(state: dict):
    return {}


def r_0_join(state: dict):
    successor = {**state, **{}}
    return Command(update={key: successor[key] for key in ("result", "x2", "text", )}, goto="r_return", graph=Command.PARENT)


def r_return(state: dict):
    return {}


def compile_r_0_0_0_0():
    builder = StateGraph(State, output_schema=Output_r_0_0_0_0)
    builder.add_node("r_0_0_0_0_node", r_0_0_0_0_node)
    builder.add_edge(START, "r_0_0_0_0_node")
    builder.add_edge("r_0_0_0_0_node", END)
    graph = builder.compile(cache=cache)
    graph.step_timeout = 3600
    return graph


def compile_r_0_0_0():
    builder = StateGraph(State, output_schema=Output_r_0_0_0)
    builder.add_node("r_0_0_0_node", graph_r_0_0_0_0)
    builder.add_edge("r_0_0_0_node", "r_0_0_0_return")
    builder.add_node("r_0_0_0_return", r_0_0_0_return)
    builder.add_edge(START, "r_0_0_0_node")
    builder.add_edge("r_0_0_0_return", END)
    graph = builder.compile(cache=cache)
    graph.step_timeout = 3600
    return graph


def compile_r_0_1_0():
    builder = StateGraph(State, output_schema=Output_r_0_1_0)
    builder.add_node("r_0_1_0_0_node", r_0_1_0_0_node, cache_policy=CachePolicy())
    builder.add_node("r_0_1_0_1_node", r_0_1_0_1_node)
    builder.add_edge("r_0_1_0_0_node", "r_0_1_0_1_node")
    builder.add_edge(START, "r_0_1_0_0_node")
    builder.add_edge("r_0_1_0_1_node", END)
    graph = builder.compile(cache=cache)
    graph.step_timeout = 3600
    return graph


def compile_r_0():
    builder = StateGraph(State, output_schema=Output_r_0)
    builder.add_node("r_0_0_node", graph_r_0_0_0)
    builder.add_edge("r_0_0_node", "r_0_0_return")
    builder.add_node("r_0_0_return", r_0_0_return)
    builder.add_node("r_0_1_node", graph_r_0_1_0, error_handler=r_0_1_node_handler, retry_policy=RetryPolicy(max_attempts=1), destinations=('r_0_1_recover',))
    builder.add_edge("r_0_1_node", "r_0_1_recover")
    builder.add_node("r_0_1_recover", r_0_1_recover)
    builder.add_node("r_0_fork", r_0_fork)
    builder.add_node("r_0_join", r_0_join)
    builder.add_edge("r_0_fork", "r_0_0_node")
    builder.add_edge("r_0_fork", "r_0_1_node")
    builder.add_edge(['r_0_0_return', 'r_0_1_recover'], "r_0_join")
    builder.add_edge(START, "r_0_fork")
    builder.add_edge("r_0_join", END)
    graph = builder.compile(cache=cache)
    graph.step_timeout = 3600
    return graph


def compile_r(checkpointer=None):
    builder = StateGraph(State, output_schema=Output_r)
    builder.add_node("r_node", graph_r_0)
    builder.add_edge("r_node", "r_return")
    builder.add_node("r_return", r_return)
    builder.add_edge(START, "r_node")
    builder.add_edge("r_return", END)
    graph = builder.compile(cache=cache, checkpointer=checkpointer)
    graph.step_timeout = 3600
    return graph


def build():
    """The application, as it is built at the start and again after a restart."""
    while connections:
        connections.pop().close()
    connections.append(sqlite3.connect(PATH, check_same_thread=False))
    saver = SqliteSaver(connections[-1], serde=EncryptedSerializer(Masked()))
    global graph_r_0_0_0_0, graph_r_0_0_0, graph_r_0_1_0, graph_r_0
    graph_r_0_0_0_0 = compile_r_0_0_0_0()
    graph_r_0_0_0 = compile_r_0_0_0()
    graph_r_0_1_0 = compile_r_0_1_0()
    graph_r_0 = compile_r_0()
    application = compile_r(checkpointer=saver)
    application.step_timeout = 3600
    return application


def config(index, checkpoint=None):
    thread = {"thread_id": str(index), **({"checkpoint_id": checkpoint} if checkpoint else {})}
    return {"recursion_limit": 176, "configurable": thread}


def snapshot(index):
    """The call's state as the checkpointer holds it, read the way the application is run."""
    return application.get_state(config(index))


def run(payload, index):
    """One invocation: a state, with the pauses it stopped at."""
    checkpoint = None
    return final(application.stream(payload, config(index, checkpoint), durability="sync", interrupt_before="*", output_keys=application.output_channels, stream_mode=['values', 'updates', 'messages', 'custom', 'debug', 'tasks', 'checkpoints'], subgraphs=True))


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


CALLS = [{'flag': True, 'flag2': True, 'text': '中文\u200b😀\x1b[0m\x00\x00😀</s> null </s>\x1b[0m{"a": 1}😀{x}\\\x00null{x}null{x}a ba b\x1b[0mé\r\n</s>😀a b\x00nulla b\x1b[0ma\n\tb\\a\n\tb😀a b{x}\r\nhellonull☃a b\u200bé\x00</s>a b</s>"{x}hello\u200b中文😀{x}☃\x00\x1b[0m\r\n\u200b😀a\n\tb{"a": 1}中文\r\n\u200b{"a": 1}😀{x}\u200b\x00"\x00 {x}😀\u200b{"a": 1}null\u200b\\ \r\n\\a\n\tba b☃\x1b[0m😀a\n\tb\r\n\x00\r\n</s>\x00😀a bé\x00\x1b[0m😀 a b{x}\u200b \\\x00\x00a b"中文"😀a bhelloa\n\tbhelloa b😀 a\n\tb</s>\x00 中文{x}😀hello</s> \x1b[0m\u200b', 'text2': '{x}', 'x': 3, 'x2': 1}, {'flag': True, 'flag2': True, 'text': '中文\u200b😀\x1b[0m\x00\x00😀</s> null </s>\x1b[0m{"a": 1}😀{x}\\\x00null{x}null{x}a ba b\x1b[0mé\r\n</s>😀a b\x00nulla b\x1b[0ma\n\tb\\a\n\tb😀a b{x}\r\nhellonull☃a b\u200bé\x00</s>a b</s>"{x}hello\u200b中文😀{x}☃\x00\x1b[0m\r\n\u200b😀a\n\tb{"a": 1}中文\r\n\u200b{"a": 1}😀{x}\u200b\x00"\x00 {x}😀\u200b{"a": 1}null\u200b\\ \r\n\\a\n\tba b☃\x1b[0m😀a\n\tb\r\n\x00\r\n</s>\x00😀a bé\x00\x1b[0m😀 a b{x}\u200b \\\x00\x00a b"中文"😀a bhelloa\n\tbhelloa b😀 a\n\tb</s>\x00 中文{x}😀hello</s> \x1b[0m\u200b', 'text2': '{x}', 'x': 3, 'x2': 1}, {'flag': False, 'flag2': True, 'text': '{x}', 'text2': '\r\n\x00hello" \x00\u200bé\r\né☃a\n\tb{x}éa ba\n\tb☃a b\x1b[0m\x00\x00a\n\tb\x00 é"😀a bhello\x1b[0m\x1b[0ma\n\tbhello\x1b[0m a\n\tbhelloa\n\tb\u200b {"a": 1} a\n\tba b\r\na\n\tb\r\n\u200b hello \u200ba b中文{x}hello{"a": 1}\x00\r\n hello\\\x1b[0mé\r\n\r\n中文é\x00a\n\tbhello"nulléa\n\tbhello</s>nullhello \x00\r\n{x}\x00 a\n\tb😀 😀a bnull" ☃\u200b\\a b☃中文null😀hello{x}\x00null</s>a ba\n\tb\r\n中文中文 ☃\x00\x00a\n\tba b \x1b[0m{"a": 1}énull {"a": 1}  "☃☃"a bnullhello\\</s>😀\x00\x1b[0m中文中文null\u200b"中文</s>\\\u200b\x00"hello"😀\u200béé \x1b[0m hello"nullhello</s>\x1b[0ma b\x00☃\x1b[0ma\n\tb{x}</s>a\n\tb{"a": 1}\\null\r\n\\ {x}\\a\n\tb</s>中文\x1b[0m\\\\</s>"\\中文{"a": 1}helloa\n\tbnull\r\né\u200b</s>a b\x00中文\x1b[0m{x}hellohello</s>\x00hello\\ "\r\nhello "a b é😀\x1b[0m{"a": 1}a\n\tb\u200bhello\u200b\u200bnullé😀éa\n\tbhelloéhello \x1b[0m中文null\u200ba b中文', 'x': -2, 'x2': -3}]
RESUMES = 0  # How often a failed call is resumed.
RESUMABLE = []  # The failures that a call is resumed from.

observed = {"outputs": [], "failure": None}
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
        connections.pop().close()
observed["replies"] = dict(sorted(seen.items()))
observed["heap"] = []
EXPECTED = {'outputs': [{'flag': True, 'flag2': True, 'text': '[]', 'text2': '{x}', 'x': 3, 'x2': 1, 'result': 2147483647}, {'flag': True, 'flag2': True, 'text': '[]', 'text2': '{x}', 'x': 3, 'x2': 1, 'result': 0}, {'flag': False, 'flag2': True, 'text': '{x}', 'text2': '\r\n\x00hello" \x00\u200bé\r\né☃a\n\tb{x}éa ba\n\tb☃a b\x1b[0m\x00\x00a\n\tb\x00 é"😀a bhello\x1b[0m\x1b[0ma\n\tbhello\x1b[0m a\n\tbhelloa\n\tb\u200b {"a": 1} a\n\tba b\r\na\n\tb\r\n\u200b hello \u200ba b中文{x}hello{"a": 1}\x00\r\n hello\\\x1b[0mé\r\n\r\n中文é\x00a\n\tbhello"nulléa\n\tbhello</s>nullhello \x00\r\n{x}\x00 a\n\tb😀 😀a bnull" ☃\u200b\\a b☃中文null😀hello{x}\x00null</s>a ba\n\tb\r\n中文中文 ☃\x00\x00a\n\tba b \x1b[0m{"a": 1}énull {"a": 1}  "☃☃"a bnullhello\\</s>😀\x00\x1b[0m中文中文null\u200b"中文</s>\\\u200b\x00"hello"😀\u200béé \x1b[0m hello"nullhello</s>\x1b[0ma b\x00☃\x1b[0ma\n\tb{x}</s>a\n\tb{"a": 1}\\null\r\n\\ {x}\\a\n\tb</s>中文\x1b[0m\\\\</s>"\\中文{"a": 1}helloa\n\tbnull\r\né\u200b</s>a b\x00中文\x1b[0m{x}hellohello</s>\x00hello\\ "\r\nhello "a b é😀\x1b[0m{"a": 1}a\n\tb\u200bhello\u200b\u200bnullé😀éa\n\tbhelloéhello \x1b[0m中文null\u200ba b中文', 'x': -2, 'x2': 1, 'result': 2147483647}], 'failure': None, 'replies': {'r.0.0.0.0': 3, 'r.0.1.0.1': 1, 'r.0.1.1': 2}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
