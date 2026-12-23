# A test case of α-Smith on langgraph 1.2.18: crash.
# Observed: langgraph.errors.ParentCommand: Command(graph='r_0_node|r_0_0_node:81ad728c-ae09-697d-a4a0-29b8cc1fe270', update={'x2': 64, 'text': '["-9007199254740993", "😀", "\\r\\n\\r\\n", 2]'}, goto='r_0_return')

import hashlib
import json
import time
import os
import sqlite3
import tempfile
from typing import TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import StructuredTool
from langgraph.cache.memory import InMemoryCache
from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import NodeError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.runtime import Runtime
from langgraph.types import CachePolicy, Command, RetryPolicy


REPLIES = {'r.0.0.1': [{'answer': [{'call': 'c0'}, {'field': 'text'}, {'call': 'c1'}, {'field': 'x'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}, {'args': {'p0': '\r\n'}, 'id': 'c1', 'name': 't1'}]]}, {'answer': [{'call': 'c0'}, {'field': 'text'}, {'call': 'c1'}, {'field': 'x'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't0'}]]}, {'answer': [{'call': 'c3'}, {'call': 'c0'}, {'call': 'c1'}, {'call': 'c2'}, {'call': 'c4'}], 'turns': [[{'args': {'p0': '\x1b[0m'}, 'id': 'c0', 'name': 't1'}, {'args': {'p0': '"'}, 'id': 'c1', 'name': 't1'}, {'args': {'p0': '</s>'}, 'id': 'c2', 'name': 't1'}], [{'args': {}, 'id': 'c3', 'name': 't0'}, {'args': {}, 'id': 'c4', 'name': 't0'}]]}]}  # What the environment answers each node, in order, cycling.


seen: dict = {}  # The replies each node consumed.


class Failure(Exception):
    """A failure that the workflow raises by design, named after the node that raises it."""


def reply(uid):
    """A node's next reply: its k-th interaction with the environment gets its k-th reply."""
    seen[uid] = seen.get(uid, 0) + 1
    return REPLIES[uid][(seen[uid] - 1) % len(REPLIES[uid])]


class ToolFailure(Exception):
    """A tool that fails on its arguments; the agent loop answers it to the model as an error result."""


SEED = 'f002ac20b3804991'  # Fixes the waits of this application's schedule.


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


cache = InMemoryCache()
PATH = os.path.join(tempfile.mkdtemp(), "checkpoints.sqlite")
connections = []


def r_0_0_1_t0() -> str:
    """Generated deterministic tool."""
    return str(-9007199254740993)


def r_0_0_1_t1(*, p0: str) -> str:
    """Generated deterministic tool."""
    return p0 + '\r\n'


def tool_r_0_0_0_1_0() -> int:
    """Generated deterministic tool."""
    return len('')


def tool_r_1_0_1_0() -> bool:
    """Generated deterministic tool."""
    return -2 == 2


State = TypedDict("State", {"flag": bool, "flag2": bool, "flag3": bool, "text": str, "x": int, "x2": int})
Output_r_0_0_0_1_0 = TypedDict("Output_r_0_0_0_1_0", {"x2": int})
Output_r_0_0_0 = TypedDict("Output_r_0_0_0", {"x2": int})
Output_r_0_0 = TypedDict("Output_r_0_0", {"x2": int, "text": str})
Output_r_1_0 = TypedDict("Output_r_1_0", {"x": int, "flag2": bool})
Output_r = TypedDict("Output_r", {"flag": bool, "flag2": bool, "flag3": bool, "text": str, "x": int, "x2": int})


def r_0_0_1_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.0.0.1", state))
    script = REPLIES["r.0.0.1"][seen.get("r.0.0.1", 0) % len(REPLIES["r.0.0.1"])]
    model = Streaming(turns=script["turns"], answer=script["answer"], returns={'t0': 'str', 't1': 'str'})
    agent = agent_graph(model, [StructuredTool.from_function(r_0_0_1_t0, name="t0"), StructuredTool.from_function(r_0_0_1_t1, name="t1")], None, None)
    prompt = HumanMessage(json.dumps({"text": state["text"], "x": state["x"]}, ensure_ascii=False, sort_keys=True))
    result = agent.invoke({"messages": [prompt]})
    seen["r.0.0.1"] = seen.get("r.0.0.1", 0) + 1
    answer = result["messages"][-1].content  # Text, or the text blocks of a streamed answer.
    successor = {**state, **{"text": answer if isinstance(answer, str) else "".join(block["text"] for block in answer)}}
    return Command(update={key: successor[key] for key in ("x2", "text", )}, goto="r_0_return", graph=Command.PARENT)


def r_0_0_node_handler(state: dict, error: NodeError, runtime: Runtime):
    if isinstance(error.error, BaseException) and not isinstance(error.error, Failure):
        raise error.error  # Not a failure of the workflow.
    return r_0_0_1_node(state, runtime)


def r_0_0_0_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.0.0.0.0", state))
    if state["flag3"]:
        raise Failure("r.0.0.0.0")
    return {"x2": state["x2"]}


def r_0_0_0_1_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.0.0.0.1.0", state))
    tool = StructuredTool.from_function(tool_r_0_0_0_1_0, name="tool_r_0_0_0_1_0")
    successor = {**state, **{"x2": tool.invoke({})}}
    return Command(update={key: successor[key] for key in ("x2", )}, goto="r_0_0_0_1_return", graph=Command.PARENT)


def r_0_0_0_1_return(state: dict):
    return {}


def r_0_0_recover(state: dict):
    successor = {**state, **{}}
    return Command(update={key: successor[key] for key in ("x2", "text", )}, goto="r_0_return", graph=Command.PARENT)


def r_0_return(state: dict):
    return {}


def r_1_1_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.1.1.0", state))
    return {"x2": len(state["text"])}


def r_1_1_1_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.1.1.1", state))
    return {"x": len(state["text"])}


def r_1_node_handler(state: dict, error: NodeError, runtime: Runtime):
    if isinstance(error.error, BaseException) and not isinstance(error.error, Failure):
        raise error.error  # Not a failure of the workflow.
    return Command(goto="r_1_1_0_node")


def r_1_0_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.1.0.0", state))
    if state["flag"]:
        raise Failure("r.1.0.0")
    return {"x": state["x"]}


def r_1_0_1_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.1.0.1.0", state))
    tool = StructuredTool.from_function(tool_r_1_0_1_0, name="tool_r_1_0_1_0")
    return {"flag2": tool.invoke({})}


def r_1_0_1_1_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.1.0.1.1", state))
    return {"x": len(state["text"])}


def r_1_recover(state: dict):
    return {}


def compile_r_0_0_0_1_0():
    builder = StateGraph(State, output_schema=Output_r_0_0_0_1_0)
    builder.add_node("r_0_0_0_1_0_node", r_0_0_0_1_0_node, cache_policy=CachePolicy())
    builder.add_edge(START, "r_0_0_0_1_0_node")
    builder.add_edge("r_0_0_0_1_0_node", END)
    graph = builder.compile(cache=cache, checkpointer=True)
    return graph


def compile_r_0_0_0():
    builder = StateGraph(State, output_schema=Output_r_0_0_0)
    builder.add_node("r_0_0_0_0_node", r_0_0_0_0_node, cache_policy=CachePolicy())
    builder.add_node("r_0_0_0_1_node", graph_r_0_0_0_1_0)
    builder.add_edge("r_0_0_0_1_node", "r_0_0_0_1_return")
    builder.add_node("r_0_0_0_1_return", r_0_0_0_1_return)
    builder.add_edge("r_0_0_0_0_node", "r_0_0_0_1_node")
    builder.add_edge(START, "r_0_0_0_0_node")
    builder.add_edge("r_0_0_0_1_return", END)
    graph = builder.compile(cache=cache, checkpointer=True)
    return graph


def compile_r_0_0():
    builder = StateGraph(State, output_schema=Output_r_0_0)
    builder.add_node("r_0_0_node", graph_r_0_0_0, error_handler=r_0_0_node_handler, retry_policy=RetryPolicy(max_attempts=1), destinations=('r_0_0_recover',))
    builder.add_edge("r_0_0_node", "r_0_0_recover")
    builder.add_node("r_0_0_recover", r_0_0_recover)
    builder.add_edge(START, "r_0_0_node")
    builder.add_edge("r_0_0_recover", END)
    graph = builder.compile(cache=cache, checkpointer=True)
    return graph


def compile_r_1_0():
    builder = StateGraph(State, output_schema=Output_r_1_0)
    builder.add_node("r_1_0_0_node", r_1_0_0_node, cache_policy=CachePolicy())
    builder.add_node("r_1_0_1_0_node", r_1_0_1_0_node, cache_policy=CachePolicy())
    builder.add_node("r_1_0_1_1_node", r_1_0_1_1_node, cache_policy=CachePolicy())
    builder.add_edge("r_1_0_1_0_node", "r_1_0_1_1_node")
    builder.add_edge("r_1_0_0_node", "r_1_0_1_0_node")
    builder.add_edge(START, "r_1_0_0_node")
    builder.add_edge("r_1_0_1_1_node", END)
    graph = builder.compile(cache=cache, checkpointer=True)
    return graph


def compile_r(checkpointer=None):
    builder = StateGraph(State, output_schema=Output_r)
    builder.add_node("r_0_node", graph_r_0_0)
    builder.add_edge("r_0_node", "r_0_return")
    builder.add_node("r_0_return", r_0_return)
    builder.add_node("r_1_1_0_node", r_1_1_0_node, cache_policy=CachePolicy())
    builder.add_node("r_1_1_1_node", r_1_1_1_node, cache_policy=CachePolicy())
    builder.add_edge("r_1_1_0_node", "r_1_1_1_node")
    builder.add_edge("r_1_1_1_node", "r_1_recover")
    builder.add_node("r_1_node", graph_r_1_0, error_handler=r_1_node_handler, retry_policy=RetryPolicy(max_attempts=1), destinations=('r_1_recover', 'r_1_1_0_node'))
    builder.add_edge("r_1_node", "r_1_recover")
    builder.add_node("r_1_recover", r_1_recover)
    builder.add_edge("r_0_return", "r_1_node")
    builder.add_edge(START, "r_0_node")
    builder.add_edge("r_1_recover", END)
    graph = builder.compile(cache=cache, checkpointer=checkpointer)
    return graph


def build():
    """The application, as it is built at the start and again after a restart."""
    while connections:
        connections.pop().close()
    connections.append(sqlite3.connect(PATH, check_same_thread=False))
    saver = SqliteSaver(connections[-1], serde=EncryptedSerializer(Masked()))
    global graph_r_0_0_0_1_0, graph_r_0_0_0, graph_r_0_0, graph_r_1_0
    graph_r_0_0_0_1_0 = compile_r_0_0_0_1_0()
    graph_r_0_0_0 = compile_r_0_0_0()
    graph_r_0_0 = compile_r_0_0()
    graph_r_1_0 = compile_r_1_0()
    application = compile_r(checkpointer=saver)
    return application


def config(index, checkpoint=None):
    thread = {"thread_id": str(index), **({"checkpoint_id": checkpoint} if checkpoint else {})}
    return {"recursion_limit": 288, "max_concurrency": 4, "configurable": thread}


def snapshot(index):
    """The call's state as the checkpointer holds it, read the way the application is run."""
    return application.get_state(config(index))


def run(payload, index):
    """One invocation: a state, with the pauses it stopped at."""
    checkpoint = None
    result = application.invoke(payload, config(index, checkpoint), durability="exit", interrupt_after="*", version="v2")
    return paused(result.value, result.interrupts)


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


CALLS = [{'flag': True, 'flag2': True, 'flag3': True, 'text': '😀', 'x': 2, 'x2': 64}]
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
EXPECTED = {'outputs': [{'flag': True, 'flag2': True, 'flag3': True, 'text': '["-9007199254740993", "😀", "\\r\\n\\r\\n", 2]', 'x': 41, 'x2': 41}], 'failure': None, 'replies': {'r.0.0.1': 1}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
