# A test case of α-Smith on langgraph 1.2.18: crash.
# Observed: builtins.AttributeError: 'GraphRunStream' object has no attribute 'output' (registered projections: lifecycle, messages, subgraphs, values)
# Expected: the workflow fails by design, as the last lines state.

import asyncio
import functools
import inspect
import json
import time
from typing import TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command


REPLIES = {'r.1.0.0.0.0': [{'answer': [{'field': 'x'}, {'field': 'x'}], 'turns': []}, {'answer': [{'field': 'x'}, {'call': 'c1'}, {'call': 'c0'}, {'call': 'c2'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}], [{'args': {}, 'id': 'c1', 'name': 't0'}, {'args': {}, 'id': 'c2', 'name': 't0'}]]}, {'answer': [{'field': 'x'}, {'call': 'c1'}, {'field': 'x'}, {'call': 'c2'}, {'call': 'c3'}, {'call': 'c0'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}, {'args': {'p0': -9223372036854775808}, 'id': 'c1', 'name': 't1'}], [{'args': {'p0': 40}, 'id': 'c2', 'name': 't1'}, {'args': {'p0': 1}, 'id': 'c3', 'name': 't1'}]]}], 'r.1.0.0.1.0.1': [{'answer': [{'field': 'slot'}, {'field': 'slot'}], 'turns': []}], 'r.1.1.0.0.0.0': [True]}  # What the environment answers each node, in order, cycling.


seen: dict = {}  # The replies each node consumed.


class Failure(Exception):
    """A failure that the workflow raises by design, named after the node that raises it."""


def reply(uid):
    """A node's next reply: its k-th interaction with the environment gets its k-th reply."""
    seen[uid] = seen.get(uid, 0) + 1
    return REPLIES[uid][(seen[uid] - 1) % len(REPLIES[uid])]


class ToolFailure(Exception):
    """A tool that fails on its arguments; the agent loop answers it to the model as an error result."""


def failed():
    raise ToolFailure()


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


store = slowed(InMemoryStore, 'put', 'aput')()
saver = slowed(InMemorySaver, 'put', 'put_writes')()


def tool_r_0_0_1(*, p0: bool=True) -> bool:
    """Generated deterministic tool."""
    return not p0


def r_1_0_0_0_0_t0(*, p0: bool=True) -> bool:
    """Generated deterministic tool."""
    return not p0


def r_1_0_0_0_0_t1(*, p0: int) -> int:
    """Generated deterministic tool."""
    return failed() if p0 < 0 else p0


def r_1_0_0_1_0_1_t0() -> int:
    """Generated deterministic tool."""
    return failed() if 9223372036854775807 < 0 else 9223372036854775807


def r_1_0_0_1_0_1_t1(*, p0: int, p1: int=4611686018427387904) -> int:
    """Generated deterministic tool."""
    return p0 - p1


State = TypedDict("State", {"flag": bool, "flag2": bool, "x": int, "slot": bool, "label": bool, "size": str, "x2": int})
Output_r_0_1_0_0 = TypedDict("Output_r_0_1_0_0", {"x": int})
Output_r_0_1_0 = TypedDict("Output_r_0_1_0", {"x": int})
Output_r_1_0_0_0_0 = TypedDict("Output_r_1_0_0_0_0", {"size": str})
Output_r_1_0_0_1_0_0_0 = TypedDict("Output_r_1_0_0_1_0_0_0", {"x": int})
Output_r_1_0_0 = TypedDict("Output_r_1_0_0", {"size": str, "x": int})
Output_r_1_1_0_0_0_0 = TypedDict("Output_r_1_1_0_0_0_0", {"x": int})
Output_r_1_1_0_0 = TypedDict("Output_r_1_1_0_0", {"x": int, "x2": int})
Output_r = TypedDict("Output_r", {"flag": bool, "flag2": bool, "x": int, "slot": bool, "label": bool, "size": str, "x2": int})


def r_0_0_0_node(state: dict, runtime: Runtime):
    item = runtime.store.get(("other",), "a")
    return {"slot": False if item is None else item.value["value"]}


def r_0_0_1_node(state: dict, runtime: Runtime):
    tool = StructuredTool.from_function(tool_r_0_0_1, name="tool_r_0_0_1")
    return {"label": tool.invoke({"p0": state["flag"]})}


def r_0_1_0_0_node(state: dict, runtime: Runtime):
    if state["label"]:
        raise Failure("r.0.1.0.0")
    return {"x": state["x"]}


def r_0_1_0_return(state: dict):
    return {}


def r_0_1_return(state: dict):
    return {}


def r_1_0_0_0_0_node(state: dict, runtime: Runtime):
    script = REPLIES["r.1.0.0.0.0"][seen.get("r.1.0.0.0.0", 0) % len(REPLIES["r.1.0.0.0.0"])]
    model = Streaming(turns=script["turns"], answer=script["answer"], returns={'t0': 'bool', 't1': 'int'})
    agent = agent_graph(model, [StructuredTool.from_function(r_1_0_0_0_0_t0, name="t0"), StructuredTool.from_function(r_1_0_0_0_0_t1, name="t1")], interceptor("forward", {'t0': 'bool', 't1': 'int'}), None)
    prompt = HumanMessage(json.dumps({"x": state["x"]}, ensure_ascii=False, sort_keys=True))
    result = agent.invoke({"messages": [prompt]})
    seen["r.1.0.0.0.0"] = seen.get("r.1.0.0.0.0", 0) + 1
    answer = result["messages"][-1].content  # Text, or the text blocks of a streamed answer.
    return {"size": answer if isinstance(answer, str) else "".join(block["text"] for block in answer)}


def r_1_0_0_0_return(state: dict):
    return {}


def r_1_0_0_1_0_0_0_node(state: dict, runtime: Runtime):
    return {"x": len(state["size"])}


def r_1_0_0_1_0_0_return(state: dict):
    return {}


def r_1_0_0_1_0_1_node(state: dict, runtime: Runtime):
    script = REPLIES["r.1.0.0.1.0.1"][seen.get("r.1.0.0.1.0.1", 0) % len(REPLIES["r.1.0.0.1.0.1"])]
    model = Streaming(turns=script["turns"], answer=script["answer"], returns={'t0': 'int', 't1': 'int'})
    agent = agent_graph(model, [StructuredTool.from_function(r_1_0_0_1_0_1_t0, name="t0"), StructuredTool.from_function(r_1_0_0_1_0_1_t1, name="t1")], interceptor("zero", {'t0': 'int', 't1': 'int'}), None)
    prompt = HumanMessage(json.dumps({"flag2": state["flag2"], "slot": state["slot"]}, ensure_ascii=False, sort_keys=True))
    result = agent.invoke({"messages": [prompt]})
    seen["r.1.0.0.1.0.1"] = seen.get("r.1.0.0.1.0.1", 0) + 1
    answer = result["messages"][-1].content  # Text, or the text blocks of a streamed answer.
    return {"size": answer if isinstance(answer, str) else "".join(block["text"] for block in answer)}


def r_1_0_0_1_1_node(state: dict, runtime: Runtime):
    return {"x": state["x"] + 0}


def r_1_0_return(state: dict):
    return {}


def r_1_1_0_0_0_0_node(state: dict, runtime: Runtime):
    if reply("r.1.1.0.0.0.0"):
        raise Failure("r.1.1.0.0.0.0")
    return {"x": state["x"]}


def r_1_1_0_0_0_return(state: dict):
    return {}


def r_1_1_0_0_1_node(state: dict, runtime: Runtime):
    runtime.store.put(('r', '1', '1', '0', '0', '1'), "value", {"value": state["x"]})
    return {"x2": runtime.store.get(('r', '1', '1', '0', '0', '1'), "value").value["value"]}


def r_1_1_0_return(state: dict):
    return {}


def r_1_1_1_node(state: dict, runtime: Runtime):
    item = runtime.store.get(("other",), "b")
    return {"label": False if item is None else item.value["value"]}


def compile_r_0_1_0_0():
    builder = StateGraph(State, output_schema=Output_r_0_1_0_0)
    builder.add_node("r_0_1_0_0_node", r_0_1_0_0_node)
    builder.add_edge(START, "r_0_1_0_0_node")
    builder.add_edge("r_0_1_0_0_node", END)
    graph = builder.compile(store=store, checkpointer=False)
    graph.step_timeout = 3600
    return graph


def compile_r_0_1_0():
    builder = StateGraph(State, output_schema=Output_r_0_1_0)
    builder.add_node("r_0_1_0_node", graph_r_0_1_0_0)
    builder.add_edge("r_0_1_0_node", "r_0_1_0_return")
    builder.add_node("r_0_1_0_return", r_0_1_0_return, defer=True)
    builder.add_edge(START, "r_0_1_0_node")
    builder.add_edge("r_0_1_0_return", END)
    graph = builder.compile(store=store, checkpointer=False)
    graph.step_timeout = 3600
    return graph


def compile_r_1_0_0_0_0():
    builder = StateGraph(State, output_schema=Output_r_1_0_0_0_0)
    builder.add_node("r_1_0_0_0_0_node", r_1_0_0_0_0_node)
    builder.add_edge(START, "r_1_0_0_0_0_node")
    builder.add_edge("r_1_0_0_0_0_node", END)
    graph = builder.compile(store=store, checkpointer=False)
    graph.step_timeout = 3600
    return graph


def compile_r_1_0_0_1_0_0_0():
    builder = StateGraph(State, output_schema=Output_r_1_0_0_1_0_0_0)
    builder.add_node("r_1_0_0_1_0_0_0_node", r_1_0_0_1_0_0_0_node)
    builder.add_edge(START, "r_1_0_0_1_0_0_0_node")
    builder.add_edge("r_1_0_0_1_0_0_0_node", END)
    graph = builder.compile(store=store, checkpointer=False)
    graph.step_timeout = 3600
    return graph


def compile_r_1_0_0():
    builder = StateGraph(State, output_schema=Output_r_1_0_0)
    builder.add_node("r_1_0_0_0_node", graph_r_1_0_0_0_0)
    builder.add_edge("r_1_0_0_0_node", "r_1_0_0_0_return")
    builder.add_node("r_1_0_0_0_return", r_1_0_0_0_return, defer=True)
    builder.add_node("r_1_0_0_1_0_0_node", graph_r_1_0_0_1_0_0_0)
    builder.add_edge("r_1_0_0_1_0_0_node", "r_1_0_0_1_0_0_return")
    builder.add_node("r_1_0_0_1_0_0_return", r_1_0_0_1_0_0_return, defer=True)
    builder.add_node("r_1_0_0_1_0_1_node", r_1_0_0_1_0_1_node)
    builder.add_edge("r_1_0_0_1_0_0_return", "r_1_0_0_1_0_1_node")
    builder.add_node("r_1_0_0_1_1_node", r_1_0_0_1_1_node)
    builder.add_edge("r_1_0_0_1_0_1_node", "r_1_0_0_1_1_node")
    builder.add_edge("r_1_0_0_0_return", "r_1_0_0_1_0_0_node")
    builder.add_edge(START, "r_1_0_0_0_node")
    builder.add_edge("r_1_0_0_1_1_node", END)
    graph = builder.compile(store=store, checkpointer=False)
    graph.step_timeout = 3600
    return graph


def compile_r_1_1_0_0_0_0():
    builder = StateGraph(State, output_schema=Output_r_1_1_0_0_0_0)
    builder.add_node("r_1_1_0_0_0_0_node", r_1_1_0_0_0_0_node)
    builder.add_edge(START, "r_1_1_0_0_0_0_node")
    builder.add_edge("r_1_1_0_0_0_0_node", END)
    graph = builder.compile(store=store, checkpointer=False)
    graph.step_timeout = 3600
    return graph


def compile_r_1_1_0_0():
    builder = StateGraph(State, output_schema=Output_r_1_1_0_0)
    builder.add_node("r_1_1_0_0_0_node", graph_r_1_1_0_0_0_0)
    builder.add_edge("r_1_1_0_0_0_node", "r_1_1_0_0_0_return")
    builder.add_node("r_1_1_0_0_0_return", r_1_1_0_0_0_return, defer=True)
    builder.add_node("r_1_1_0_0_1_node", r_1_1_0_0_1_node)
    builder.add_edge("r_1_1_0_0_0_return", "r_1_1_0_0_1_node")
    builder.add_edge(START, "r_1_1_0_0_0_node")
    builder.add_edge("r_1_1_0_0_1_node", END)
    graph = builder.compile(store=store, checkpointer=False)
    graph.step_timeout = 3600
    return graph


def compile_r(checkpointer=None):
    builder = StateGraph(State, output_schema=Output_r)
    builder.add_node("r_0_0_0_node", r_0_0_0_node)
    builder.add_node("r_0_0_1_node", r_0_0_1_node)
    builder.add_edge("r_0_0_0_node", "r_0_0_1_node")
    builder.add_node("r_0_1_node", graph_r_0_1_0)
    builder.add_edge("r_0_1_node", "r_0_1_return")
    builder.add_node("r_0_1_return", r_0_1_return, defer=True)
    builder.add_edge("r_0_0_1_node", "r_0_1_node")
    builder.add_node("r_1_0_node", graph_r_1_0_0)
    builder.add_edge("r_1_0_node", "r_1_0_return")
    builder.add_node("r_1_0_return", r_1_0_return, defer=True)
    builder.add_node("r_1_1_0_node", graph_r_1_1_0_0)
    builder.add_edge("r_1_1_0_node", "r_1_1_0_return")
    builder.add_node("r_1_1_0_return", r_1_1_0_return, defer=True)
    builder.add_node("r_1_1_1_node", r_1_1_1_node)
    builder.add_edge("r_1_1_0_return", "r_1_1_1_node")
    builder.add_edge("r_1_0_return", "r_1_1_0_node")
    builder.add_edge("r_0_1_return", "r_1_0_node")
    builder.add_edge(START, "r_0_0_0_node")
    builder.add_edge("r_1_1_1_node", END)
    graph = builder.compile(store=store, checkpointer=checkpointer)
    graph.step_timeout = 3600
    return graph


def build():
    """The application, as it is built at the start and again after a restart."""
    global graph_r_0_1_0_0, graph_r_0_1_0, graph_r_1_0_0_0_0, graph_r_1_0_0_1_0_0_0, graph_r_1_0_0, graph_r_1_1_0_0_0_0, graph_r_1_1_0_0
    graph_r_0_1_0_0 = compile_r_0_1_0_0()
    graph_r_0_1_0 = compile_r_0_1_0()
    graph_r_1_0_0_0_0 = compile_r_1_0_0_0_0()
    graph_r_1_0_0_1_0_0_0 = compile_r_1_0_0_1_0_0_0()
    graph_r_1_0_0 = compile_r_1_0_0()
    graph_r_1_1_0_0_0_0 = compile_r_1_1_0_0_0_0()
    graph_r_1_1_0_0 = compile_r_1_1_0_0()
    application = compile_r(checkpointer=saver)
    application.step_timeout = 3600
    return application


def config(index, checkpoint=None):
    thread = {"thread_id": str(index), **({"checkpoint_id": checkpoint} if checkpoint else {})}
    return {"recursion_limit": 432, "configurable": thread}


def snapshot(index):
    """The call's state as the checkpointer holds it, read the way the application is run."""
    return application.get_state(config(index))


def run(payload, index):
    """One invocation: a state, with the pauses it stopped at."""
    checkpoint = None
    events = application.stream_events(payload, config(index, checkpoint), durability="sync", interrupt_before="*", output_keys=application.output_channels, version="v3")
    return paused(events.output, events.interrupts)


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


CALLS = [{'flag': True, 'flag2': True, 'x': -9223372036854775808}]
RESUMES = 0  # How often a failed call is resumed.
RESUMABLE = ['r.0.1.0.0', 'r.1.1.0.0.0.0']  # The failures that a call is resumed from.

observed = {"outputs": [], "failure": None}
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
observed["replies"] = dict(sorted(seen.items()))
ADDRESSES = [('other', 'a'), ('other', 'b'), ('r', '1', '1', '0', '0', '1', 'value')]
observed["heap"] = [[list(address), item.value["value"]] for address in ADDRESSES
                    if (item := store.get(address[:-1], address[-1])) is not None]
EXPECTED = {'outputs': [], 'failure': [0, ['r.1.1.0.0.0.0']], 'replies': {'r.1.0.0.0.0': 1, 'r.1.0.0.1.0.1': 1, 'r.1.1.0.0.0.0': 1}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
