# A test case of α-Smith on langgraph 1.2.18: finding.
# Observed: the run ends as ok, and differs from the expected one below.

import asyncio
import json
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
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.runtime import Runtime
from langgraph.types import Command, RetryPolicy


REPLIES = {'r.0.0.0.0.0.0': [True, False, True], 'r.1': [{'answer': [{'call': 'c0'}, {'field': 'flag'}, {'call': 'c1'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't1'}]]}, {'answer': [], 'turns': []}, {'answer': [{'call': 'c0'}, {'call': 'c3'}, {'call': 'c1'}, {'call': 'c2'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't1'}], [{'args': {}, 'id': 'c1', 'name': 't0'}, {'args': {}, 'id': 'c2', 'name': 't1'}, {'args': {}, 'id': 'c3', 'name': 't1'}]]}]}  # What the environment answers each node, in order, cycling.


seen: dict = {}  # The replies each node consumed.


class Failure(Exception):
    """A failure that the workflow raises by design, named after the node that raises it."""


def reply(uid):
    """A node's next reply: its k-th interaction with the environment gets its k-th reply."""
    seen[uid] = seen.get(uid, 0) + 1
    return REPLIES[uid][(seen[uid] - 1) % len(REPLIES[uid])]


class ToolFailure(Exception):
    """A tool that fails on its arguments; the agent loop answers it to the model as an error result."""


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


PATH = os.path.join(tempfile.mkdtemp(), "checkpoints.sqlite")
connections = []


async def connect():
    return AsyncSqliteSaver(await aiosqlite.connect(PATH))


def r_1_t0() -> int:
    """Generated deterministic tool."""
    return len('null')


def r_1_t1() -> int:
    """Generated deterministic tool."""
    return -62 + 2147483647


State = TypedDict("State", {"flag": bool, "text": str, "x": int, "text2": str, "_agentsmith_repeat_r_0": int})
Output_r_0_0_0_0_0 = TypedDict("Output_r_0_0_0_0_0", {"x": int})
Output_r_0_0_0_0 = TypedDict("Output_r_0_0_0_0", {"x": int})
Output_r_0_0_0 = TypedDict("Output_r_0_0_0", {"x": int})
Output_r = TypedDict("Output_r", {"flag": bool, "text": str, "x": int, "text2": str})


def r_0_0_0_0_0_0_node(state: dict, runtime: Runtime):
    if reply("r.0.0.0.0.0.0"):
        raise Failure("r.0.0.0.0.0.0")
    return {"x": state["x"]}


def r_0_0_0_0_0_retried(state: dict):
    return {}


def r_0_0_0_0_retried(state: dict):
    return {}


def r_0_0_0_retried(state: dict):
    return {}


def r_0_0_retried(state: dict):
    return {}


def r_0_start(state: dict):
    return {"_agentsmith_repeat_r_0": 0}


def r_0_done(state: dict):
    return {}


def r_0_tick(state: dict):
    return {"_agentsmith_repeat_r_0": state["_agentsmith_repeat_r_0"] + 1}


def r_0_tick_next(state: dict):
    return "r_0_0_node" if state["_agentsmith_repeat_r_0"] < 3 else "r_0_done"


async def r_1_node(state: dict, runtime: Runtime):
    script = REPLIES["r.1"][seen.get("r.1", 0) % len(REPLIES["r.1"])]
    model = Streaming(turns=script["turns"], answer=script["answer"], returns={'t0': 'int', 't1': 'int'})
    agent = agent_graph(model, [StructuredTool.from_function(r_1_t0, name="t0"), StructuredTool.from_function(r_1_t1, name="t1")], interceptor("zero", {'t0': 'int', 't1': 'int'}), None)
    prompt = HumanMessage(json.dumps({"flag": state["flag"], "text": state["text"]}, ensure_ascii=False, sort_keys=True))
    result = await agent.ainvoke({"messages": [prompt]})
    seen["r.1"] = seen.get("r.1", 0) + 1
    answer = result["messages"][-1].content  # Text, or the text blocks of a streamed answer.
    return {"text2": answer if isinstance(answer, str) else "".join(block["text"] for block in answer)}


def compile_r_0_0_0_0_0():
    builder = StateGraph(State, output_schema=Output_r_0_0_0_0_0)
    builder.add_node("r_0_0_0_0_0_node", r_0_0_0_0_0_0_node, retry_policy=RetryPolicy(max_attempts=2, initial_interval=0, jitter=False, retry_on=Failure))
    builder.add_edge("r_0_0_0_0_0_node", "r_0_0_0_0_0_retried")
    builder.add_node("r_0_0_0_0_0_retried", r_0_0_0_0_0_retried)
    builder.add_edge(START, "r_0_0_0_0_0_node")
    builder.add_edge("r_0_0_0_0_0_retried", END)
    graph = builder.compile(checkpointer=True)
    graph.step_timeout = 3600
    return graph


def compile_r_0_0_0_0():
    builder = StateGraph(State, output_schema=Output_r_0_0_0_0)
    builder.add_node("r_0_0_0_0_node", graph_r_0_0_0_0_0, retry_policy=RetryPolicy(max_attempts=3, initial_interval=0, jitter=False, retry_on=Failure))
    builder.add_edge("r_0_0_0_0_node", "r_0_0_0_0_retried")
    builder.add_node("r_0_0_0_0_retried", r_0_0_0_0_retried)
    builder.add_edge(START, "r_0_0_0_0_node")
    builder.add_edge("r_0_0_0_0_retried", END)
    graph = builder.compile(checkpointer=True)
    graph.step_timeout = 3600
    return graph


def compile_r_0_0_0():
    builder = StateGraph(State, output_schema=Output_r_0_0_0)
    builder.add_node("r_0_0_0_node", graph_r_0_0_0_0, retry_policy=RetryPolicy(max_attempts=3, initial_interval=0, jitter=False, retry_on=Failure))
    builder.add_edge("r_0_0_0_node", "r_0_0_0_retried")
    builder.add_node("r_0_0_0_retried", r_0_0_0_retried)
    builder.add_edge(START, "r_0_0_0_node")
    builder.add_edge("r_0_0_0_retried", END)
    graph = builder.compile(checkpointer=True)
    graph.step_timeout = 3600
    return graph


def compile_r(checkpointer=None):
    builder = StateGraph(State, output_schema=Output_r)
    builder.add_node("r_0_0_node", graph_r_0_0_0, retry_policy=RetryPolicy(max_attempts=2, initial_interval=0, jitter=False, retry_on=Failure))
    builder.add_edge("r_0_0_node", "r_0_0_retried")
    builder.add_node("r_0_0_retried", r_0_0_retried)
    builder.add_node("r_0_start", r_0_start)
    builder.add_node("r_0_done", r_0_done)
    builder.add_edge("r_0_start", "r_0_0_node")
    builder.add_edge("r_0_0_retried", "r_0_tick")
    builder.add_node("r_0_tick", r_0_tick)
    builder.add_conditional_edges("r_0_tick", r_0_tick_next, ['r_0_0_node', 'r_0_done'])
    builder.add_node("r_1_node", r_1_node)
    builder.add_edge("r_0_done", "r_1_node")
    builder.add_edge(START, "r_0_start")
    builder.add_edge("r_1_node", END)
    graph = builder.compile(checkpointer=checkpointer)
    graph.step_timeout = 3600
    return graph


def build():
    """The application, as it is built at the start and again after a restart."""
    while connections:
        loop.run(connections.pop().close())
    saver = loop.run(connect())
    connections.append(saver.conn)
    global graph_r_0_0_0_0_0, graph_r_0_0_0_0, graph_r_0_0_0
    graph_r_0_0_0_0_0 = compile_r_0_0_0_0_0()
    graph_r_0_0_0_0 = compile_r_0_0_0_0()
    graph_r_0_0_0 = compile_r_0_0_0()
    application = compile_r(checkpointer=saver)
    application.step_timeout = 3600
    return application


def config(index, checkpoint=None):
    thread = {"thread_id": str(index), **({"checkpoint_id": checkpoint} if checkpoint else {})}
    return {"recursion_limit": 304, "configurable": thread}


def snapshot(index):
    """The call's state as the checkpointer holds it, read the way the application is run."""
    return loop.run(application.aget_state(config(index)))


def run(payload, index):
    """One invocation: a state, with the pauses it stopped at."""
    checkpoint = None
    result = loop.run(application.ainvoke(payload, config(index, checkpoint), interrupt_before="*", version="v2"))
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
        application = build()


CALLS = [{'flag': False, 'text': 'null☃中文éa b\\☃"a\n\tb</s> {x} null中文\\☃😀中文é\x00\\\x00{x}</s>\\☃é\x1b[0mhellohello {x}😀\x1b[0m\x00😀中文a\n\tb😀hello{x}\\\x00{x}\u200b\r\n\x00\u200b\r\n\u200b☃a\n\tb☃a ba\n\tb</s> a\n\tba b</s>hellohello "a bé\x1b[0m</s>helloa\n\tba ba\n\tb{x}\x1b[0m☃a\n\tb\u200ba bnull\x1b[0ma b \u200b a bnull{x}a\n\tb{"a": 1}\\</s>☃é</s>" {"a": 1}\u200ba\n\tb\r\né\u200ba b\u200b\\😀☃\u200ba b</s> \x1b[0m\\hello\u200b</s>null\r\n☃ a b\x00é中文hello"null😀\x00a b☃☃\x00\x00\\\x00☃😀 helloé😀😀\r\n☃{"a": 1}中文</s> \x00{"a": 1}a b\x00\u200ba\n\tb\x1b[0ma\n\tb\r\n☃null\x1b[0mnull"\x00中文\x00{"a": 1}"\x00éhello{x}\x1b[0m{"a": 1}\\nullé \r\n☃a bnull\x00\\\x1b[0m\x00\u200b\x1b[0m中文😀\x1b[0m\r\nhellohello\x1b[0m中文\r\néé" 中文\r\na b\x1b[0m\x00{x}</s>\u200b{"a": 1}a\n\tbhello\r\n {"a": 1}\r\né null \r\na\n\tbnull\x1b[0m\r\nnull😀\\\\\u200b{x}{"a": 1}\\helloa b中文\x00</s>\r\n\x1b[0m😀{x}null\u200ba\n\tb😀\\中文hello☃中文\x1b[0mhelloa\n\tb"\\{x}\r\n\u200b\\hello😀 \x00</s>☃\r\n\u200b{x}a\n\tb\\😀a b{"a": 1}{"a": 1}\\a ba\n\tb"  中文\x00\r\n{"a": 1}\x1b[0mé😀\u200b \x1b[0mé中文</s>{x}中文hello\x00\r\n\r\na b null😀""null\x00nullé☃☃\x00a bé</s> 中文😀\u200b\\a b☃\x00</s>\\\r\na b\x1b[0ma bhello😀😀null</s>hello\\☃\x00\r\na\n\tb\\hello\x1b[0ma\n\tb{x}☃hello{"a": 1}\x00\r\n😀</s>中文\x00nullnull\r\n中文{x} 中文{"a": 1} a b{"a": 1}\\a bhellohello\x00\\a\n\tba\n\tb中文中文a\n\tb</s>hello{"a": 1}\r\nhello😀\x00中文 \x1b[0m\r\n\u200b"\x00\x00hello\x00nulla\n\tb\x1b[0mhello☃{x}é😀\\ 中文null</s>éa\n\tb\x1b[0ma b\u200bhello\u200b é\x1b[0m\x00\u200b"中文a ba\n\tb\u200ba\n\tba\n\tb"😀\x00\x1b[0m中文"a\n\tb\x1b[0m{x}{x}a\n\tb\\ é\u200b\x1b[0ma b{"a": 1}☃\x00\x00</s>a ba b☃hello ☃😀" ', 'x': -3}]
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
observed["heap"] = []
EXPECTED = {'outputs': [{'flag': False, 'text': 'null☃中文éa b\\☃"a\n\tb</s> {x} null中文\\☃😀中文é\x00\\\x00{x}</s>\\☃é\x1b[0mhellohello {x}😀\x1b[0m\x00😀中文a\n\tb😀hello{x}\\\x00{x}\u200b\r\n\x00\u200b\r\n\u200b☃a\n\tb☃a ba\n\tb</s> a\n\tba b</s>hellohello "a bé\x1b[0m</s>helloa\n\tba ba\n\tb{x}\x1b[0m☃a\n\tb\u200ba bnull\x1b[0ma b \u200b a bnull{x}a\n\tb{"a": 1}\\</s>☃é</s>" {"a": 1}\u200ba\n\tb\r\né\u200ba b\u200b\\😀☃\u200ba b</s> \x1b[0m\\hello\u200b</s>null\r\n☃ a b\x00é中文hello"null😀\x00a b☃☃\x00\x00\\\x00☃😀 helloé😀😀\r\n☃{"a": 1}中文</s> \x00{"a": 1}a b\x00\u200ba\n\tb\x1b[0ma\n\tb\r\n☃null\x1b[0mnull"\x00中文\x00{"a": 1}"\x00éhello{x}\x1b[0m{"a": 1}\\nullé \r\n☃a bnull\x00\\\x1b[0m\x00\u200b\x1b[0m中文😀\x1b[0m\r\nhellohello\x1b[0m中文\r\néé" 中文\r\na b\x1b[0m\x00{x}</s>\u200b{"a": 1}a\n\tbhello\r\n {"a": 1}\r\né null \r\na\n\tbnull\x1b[0m\r\nnull😀\\\\\u200b{x}{"a": 1}\\helloa b中文\x00</s>\r\n\x1b[0m😀{x}null\u200ba\n\tb😀\\中文hello☃中文\x1b[0mhelloa\n\tb"\\{x}\r\n\u200b\\hello😀 \x00</s>☃\r\n\u200b{x}a\n\tb\\😀a b{"a": 1}{"a": 1}\\a ba\n\tb"  中文\x00\r\n{"a": 1}\x1b[0mé😀\u200b \x1b[0mé中文</s>{x}中文hello\x00\r\n\r\na b null😀""null\x00nullé☃☃\x00a bé</s> 中文😀\u200b\\a b☃\x00</s>\\\r\na b\x1b[0ma bhello😀😀null</s>hello\\☃\x00\r\na\n\tb\\hello\x1b[0ma\n\tb{x}☃hello{"a": 1}\x00\r\n😀</s>中文\x00nullnull\r\n中文{x} 中文{"a": 1} a b{"a": 1}\\a bhellohello\x00\\a\n\tba\n\tb中文中文a\n\tb</s>hello{"a": 1}\r\nhello😀\x00中文 \x1b[0m\r\n\u200b"\x00\x00hello\x00nulla\n\tb\x1b[0mhello☃{x}é😀\\ 中文null</s>éa\n\tb\x1b[0ma b\u200bhello\u200b é\x1b[0m\x00\u200b"中文a ba\n\tb\u200ba\n\tba\n\tb"😀\x00\x1b[0m中文"a\n\tb\x1b[0m{x}{x}a\n\tb\\ é\u200b\x1b[0ma b{"a": 1}☃\x00\x00</s>a ba b☃hello ☃😀" ', 'x': -3, 'text2': '[0, false, 0]'}], 'failure': None, 'replies': {'r.0.0.0.0.0.0': 8, 'r.1': 1}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
