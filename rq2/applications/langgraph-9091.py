# A test case of α-Smith on langgraph 1.2.18: crash.
# Observed: builtins.AttributeError: 'GraphRunStream' object has no attribute 'output' (registered projections: lifecycle, messages, subgraphs, values)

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
from langgraph.cache.memory import InMemoryCache
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.runtime import Runtime
from langgraph.types import Command, RetryPolicy, interrupt


REPLIES = {'r.0.0.0': [{'answer': [{'field': 'x2'}, {'call': 'c0'}, {'call': 'c1'}], 'turns': [[{'args': {'p1': 9223372036854775807}, 'id': 'c0', 'name': 't0'}], [{'args': {}, 'id': 'c1', 'name': 't0'}]]}, {'answer': [], 'turns': []}], 'r.1.0.0.0': [-46, 49, 60], 'r.1.0.1': [9007199254740993, -61]}  # What the environment answers each node, in order, cycling.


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


cache = InMemoryCache()
saver = slowed(InMemorySaver, 'put', 'put_writes')()


def r_0_0_0_t0(*, p0: int=-9223372036854775808, p1: int=4611686018427387904) -> int:
    """Generated deterministic tool."""
    return p0 - p1


def r_0_0_0_t1(*, p0: int) -> bool:
    """Generated deterministic tool."""
    return p0 == p0


def tool_r_1_1_0(*, p0: bool, p1: bool=True) -> bool:
    """Generated deterministic tool."""
    return p0 == p1


State = TypedDict("State", {"flag": bool, "flag2": bool, "text": str, "text2": str, "x": int, "x2": int, "x3": int, "flag3": str, "size": int})
Output_r_0_0 = TypedDict("Output_r_0_0", {"flag3": str})
Output_r = TypedDict("Output_r", {"flag": bool, "flag2": bool, "text": str, "text2": str, "x": int, "x2": int, "x3": int, "flag3": str, "size": int})


def r_0_0_0_node(state: dict, runtime: Runtime):
    script = REPLIES["r.0.0.0"][seen.get("r.0.0.0", 0) % len(REPLIES["r.0.0.0"])]
    model = Streaming(turns=script["turns"], answer=script["answer"], returns={'t0': 'int', 't1': 'bool'})
    agent = agent_graph(model, [StructuredTool.from_function(r_0_0_0_t0, name="t0"), StructuredTool.from_function(r_0_0_0_t1, name="t1")], interceptor("zero", {'t0': 'int', 't1': 'bool'}), None)
    prompt = HumanMessage(json.dumps({"x": state["x"], "x2": state["x2"]}, ensure_ascii=False, sort_keys=True))
    result = agent.invoke({"messages": [prompt]})
    seen["r.0.0.0"] = seen.get("r.0.0.0", 0) + 1
    answer = result["messages"][-1].content  # Text, or the text blocks of a streamed answer.
    return {"flag3": answer if isinstance(answer, str) else "".join(block["text"] for block in answer)}


def r_0_0_retried(state: dict):
    return {}


def r_0_retried(state: dict):
    return {}


def r_1_0_0_0_node(state: dict, runtime: Runtime):
    return {"size": interrupt({"request": "r.1.0.0.0"})}


def r_1_0_0_retried(state: dict):
    return {}


def r_1_0_1_node(state: dict, runtime: Runtime):
    return {"x2": interrupt({"request": "r.1.0.1"})}


def r_1_1_0_node(state: dict, runtime: Runtime):
    tool = StructuredTool.from_function(tool_r_1_1_0, name="tool_r_1_1_0")
    return {"flag2": tool.invoke({"p0": state["flag"], "p1": state["flag"]})}


def r_1_1_retried(state: dict):
    return {}


def compile_r_0_0():
    builder = StateGraph(State, output_schema=Output_r_0_0)
    builder.add_node("r_0_0_node", r_0_0_0_node, retry_policy=RetryPolicy(max_attempts=2, initial_interval=0, jitter=False, retry_on=Failure))
    builder.add_edge("r_0_0_node", "r_0_0_retried")
    builder.add_node("r_0_0_retried", r_0_0_retried, defer=True)
    builder.add_edge(START, "r_0_0_node")
    builder.add_edge("r_0_0_retried", END)
    graph = builder.compile(cache=cache, checkpointer=False)
    return graph


def compile_r(checkpointer=None):
    builder = StateGraph(State, output_schema=Output_r)
    builder.add_node("r_0_node", graph_r_0_0, retry_policy=RetryPolicy(max_attempts=3, initial_interval=0, jitter=False, retry_on=Failure))
    builder.add_edge("r_0_node", "r_0_retried")
    builder.add_node("r_0_retried", r_0_retried, defer=True)
    builder.add_node("r_1_0_0_node", r_1_0_0_0_node, retry_policy=RetryPolicy(max_attempts=2, initial_interval=0, jitter=False, retry_on=Failure))
    builder.add_edge("r_1_0_0_node", "r_1_0_0_retried")
    builder.add_node("r_1_0_0_retried", r_1_0_0_retried, defer=True)
    builder.add_node("r_1_0_1_node", r_1_0_1_node)
    builder.add_edge("r_1_0_0_retried", "r_1_0_1_node")
    builder.add_node("r_1_1_node", r_1_1_0_node, retry_policy=RetryPolicy(max_attempts=2, initial_interval=0, jitter=False, retry_on=Failure))
    builder.add_edge("r_1_1_node", "r_1_1_retried")
    builder.add_node("r_1_1_retried", r_1_1_retried, defer=True)
    builder.add_edge("r_1_0_1_node", "r_1_1_node")
    builder.add_edge("r_0_retried", "r_1_0_0_node")
    builder.add_edge(START, "r_0_node")
    builder.add_edge("r_1_1_retried", END)
    graph = builder.compile(cache=cache, checkpointer=checkpointer)
    return graph


def build():
    """The application, as it is built at the start and again after a restart."""
    global graph_r_0_0
    graph_r_0_0 = compile_r_0_0()
    application = compile_r(checkpointer=saver)
    return application


def config(index, checkpoint=None):
    thread = {"thread_id": str(index), **({"checkpoint_id": checkpoint} if checkpoint else {})}
    return {"recursion_limit": 192, "configurable": thread}


def snapshot(index):
    """The call's state as the checkpointer holds it, read the way the application is run."""
    return application.get_state(config(index))


def run(payload, index):
    """One invocation: a state, with the pauses it stopped at."""
    checkpoint = None
    if isinstance(payload, Command):
        checkpoint = snapshot(index).config["configurable"].get("checkpoint_id")
    events = application.stream_events(payload, config(index, checkpoint), durability="sync", interrupt_after="*", output_keys=application.output_channels, version="v3")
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


CALLS = [{'flag': True, 'flag2': False, 'text': '</s>hellohello"{"a": 1}😀"\r\n中文\u200b\x1b[0ma\n\tb☃a b\\\u200b{"a": 1}éé\\ a\n\tb \x1b[0m\r\na ba bhello</s>hellonulla\n\tba b\x00{"a": 1}\x00hello 中文a\n\tba\n\tb\u200b a\n\tb\x00\r\nhellohello{x}\x1b[0mnull中文\x00\x1b[0m{"a": 1}hello a\n\tbhello\x00\r\n\\\r\n{"a": 1}éé\r\n</s>a\n\tb\x00 a\n\tb😀\x1b[0m\r\na bnull\u200b</s>{x}\x00\x00\u200b\r\nhellohello😀é\x00é☃é☃ \r\n{x}é😀\x1b[0m\x00\r\n\x00a\n\tb\x00 é\u200bhellonull☃😀😀\u200b\u200ba b\u200ba b</s>{x}', 'text2': '\\', 'x': -34, 'x2': 9007199254740993, 'x3': 9223372036854775807}, {'flag': False, 'flag2': True, 'text': '\r\n\x00é\u200ba b😀</s>"中文中文\r\n{"a": 1}"a\n\tb{"a": 1}a\n\tbhello中文中文\r\nhello{"a": 1}😀{"a": 1}helloa bhello😀null 😀\u200bhello\r\n\x00\x1b[0m\r\n😀😀a b中文a\n\tba\n\tb\x1b[0m\u200b"\r\n\\\r\n{"a": 1}\r\n☃\x00中文</s>中文a\n\tb\r\n\\\x1b[0m{"a": 1}\u200b{"a": 1}"a\n\tb \x00</s>a\n\tb\\😀\x1b[0m a bnull\x1b[0m" {x}中文hello \x00"null {"a": 1}\x00😀a\n\tb  😀\u200b\r\n\r\nhellonull☃"\x00{x}中文é\\中文{"a": 1}a b☃hellohello😀☃a\n\tb"{x}☃éhello</s>hello{x}\x00\x1b[0m\x1b[0mhello☃\x1b[0m😀{x}\x1b[0mé\x00a\n\tbhelloé\\hello\x00hello\\  \x1b[0mé\x1b[0ma\n\tb\x1b[0m', 'text2': 'énullnullnull😀a\n\tba\n\tbéhello{"a": 1}\r\n😀\x00"\r\na ba\n\tb 😀{"a": 1}☃中文\\</s>hello </s>null\x00"énull\u200b"{x}hello\x00a\n\tb☃é\\☃\x1b[0m\x00hello {"a": 1} ☃\r\na\n\tb\\"\\\r\n{x}\r\né☃"a b\r\n {"a": 1}\\"éhello☃a b☃\\nullhelloa\n\tb ☃{x}\u200b \r\n中文\\ 中文a\n\tba bhelloa ba ba b\r\nhello a\n\tbé 😀a\n\tb\r\n\x00😀\x1b[0m中文\u200ba\n\tb</s>😀a\n\tb\u200b"a b中文中文hello☃☃ \\{x}\x00☃hello\x00😀nulla\n\tb\u200b\r\n\r\n\r\nhello\r\n \r\n中文😀{"a": 1}a b{x}\r\n</s> é </s>a\n\tb\r\nhelloa ba\n\tb\x1b[0ma b\x1b[0m\x1b[0m{x}中文{"a": 1} hello{x}</s>中文helloé\u200ba b中文\u200bé\r\n😀a\n\tb{x}😀☃\r\na b"null a\n\tbé{x}"☃\r\n ☃{x}null\u200bhello\r\nnull\x1b[0m\u200bnullnull\x1b[0m\x00null😀a\n\tb{"a": 1}"\r\néé中文\\\r\n\x1b[0m\u200b</s>\x00é\r\nhello a b\x00😀\x00😀</s>é\u200b"a\n\tb \u200béé{"a": 1}hello😀{x}a b\u200b中文\u200b 中文a b\r\n中文中文\x1b[0ma\n\tb{x}{"a": 1}{"a": 1}{"a": 1}é\r\n \x1b[0m\x00\x1b[0m\r\n{"a": 1}☃', 'x': -91, 'x2': 1, 'x3': -2147483648}]
RESUMES = 0  # How often a failed call is resumed.
RESUMABLE = []  # The failures that a call is resumed from.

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
observed["heap"] = []
EXPECTED = {'outputs': [{'flag': True, 'flag2': True, 'text': '</s>hellohello"{"a": 1}😀"\r\n中文\u200b\x1b[0ma\n\tb☃a b\\\u200b{"a": 1}éé\\ a\n\tb \x1b[0m\r\na ba bhello</s>hellonulla\n\tba b\x00{"a": 1}\x00hello 中文a\n\tba\n\tb\u200b a\n\tb\x00\r\nhellohello{x}\x1b[0mnull中文\x00\x1b[0m{"a": 1}hello a\n\tbhello\x00\r\n\\\r\n{"a": 1}éé\r\n</s>a\n\tb\x00 a\n\tb😀\x1b[0m\r\na bnull\u200b</s>{x}\x00\x00\u200b\r\nhellohello😀é\x00é☃é☃ \r\n{x}é😀\x1b[0m\x00\r\n\x00a\n\tb\x00 é\u200bhellonull☃😀😀\u200b\u200ba b\u200ba b</s>{x}', 'text2': '\\', 'x': -34, 'x2': 9007199254740993, 'x3': 9223372036854775807, 'flag3': '[9007199254740993, 0, 0]', 'size': -46}, {'flag': False, 'flag2': True, 'text': '\r\n\x00é\u200ba b😀</s>"中文中文\r\n{"a": 1}"a\n\tb{"a": 1}a\n\tbhello中文中文\r\nhello{"a": 1}😀{"a": 1}helloa bhello😀null 😀\u200bhello\r\n\x00\x1b[0m\r\n😀😀a b中文a\n\tba\n\tb\x1b[0m\u200b"\r\n\\\r\n{"a": 1}\r\n☃\x00中文</s>中文a\n\tb\r\n\\\x1b[0m{"a": 1}\u200b{"a": 1}"a\n\tb \x00</s>a\n\tb\\😀\x1b[0m a bnull\x1b[0m" {x}中文hello \x00"null {"a": 1}\x00😀a\n\tb  😀\u200b\r\n\r\nhellonull☃"\x00{x}中文é\\中文{"a": 1}a b☃hellohello😀☃a\n\tb"{x}☃éhello</s>hello{x}\x00\x1b[0m\x1b[0mhello☃\x1b[0m😀{x}\x1b[0mé\x00a\n\tbhelloé\\hello\x00hello\\  \x1b[0mé\x1b[0ma\n\tb\x1b[0m', 'text2': 'énullnullnull😀a\n\tba\n\tbéhello{"a": 1}\r\n😀\x00"\r\na ba\n\tb 😀{"a": 1}☃中文\\</s>hello </s>null\x00"énull\u200b"{x}hello\x00a\n\tb☃é\\☃\x1b[0m\x00hello {"a": 1} ☃\r\na\n\tb\\"\\\r\n{x}\r\né☃"a b\r\n {"a": 1}\\"éhello☃a b☃\\nullhelloa\n\tb ☃{x}\u200b \r\n中文\\ 中文a\n\tba bhelloa ba ba b\r\nhello a\n\tbé 😀a\n\tb\r\n\x00😀\x1b[0m中文\u200ba\n\tb</s>😀a\n\tb\u200b"a b中文中文hello☃☃ \\{x}\x00☃hello\x00😀nulla\n\tb\u200b\r\n\r\n\r\nhello\r\n \r\n中文😀{"a": 1}a b{x}\r\n</s> é </s>a\n\tb\r\nhelloa ba\n\tb\x1b[0ma b\x1b[0m\x1b[0m{x}中文{"a": 1} hello{x}</s>中文helloé\u200ba b中文\u200bé\r\n😀a\n\tb{x}😀☃\r\na b"null a\n\tbé{x}"☃\r\n ☃{x}null\u200bhello\r\nnull\x1b[0m\u200bnullnull\x1b[0m\x00null😀a\n\tb{"a": 1}"\r\néé中文\\\r\n\x1b[0m\u200b</s>\x00é\r\nhello a b\x00😀\x00😀</s>é\u200b"a\n\tb \u200béé{"a": 1}hello😀{x}a b\u200b中文\u200b 中文a b\r\n中文中文\x1b[0ma\n\tb{x}{"a": 1}{"a": 1}{"a": 1}é\r\n \x1b[0m\x00\x1b[0m\r\n{"a": 1}☃', 'x': -91, 'x2': -61, 'x3': -2147483648, 'flag3': '[]', 'size': 49}], 'failure': None, 'replies': {'r.0.0.0': 2, 'r.1.0.0.0': 2, 'r.1.0.1': 2}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
