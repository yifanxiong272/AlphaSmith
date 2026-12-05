# A test case of α-Smith on langgraph 1.2.18: finding.
# Observed: agentsmith.contracts.SchemaViolation: the call returned with its run unfinished

import asyncio
import functools
import hashlib
import inspect
import json
import time
from typing import TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, HumanInTheLoopMiddleware, ToolErrorMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from langgraph.errors import NodeError
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command, RetryPolicy, interrupt


REPLIES = {'r.0.1.1': [{'answer': [{'field': 'flag3'}, {'field': 'flag'}], 'turns': []}], 'r.1.0.1.1': [-2147483648, -1, -9007199254740993]}  # What the environment answers each node, in order, cycling.


seen: dict = {}  # The replies each node consumed.


class Failure(Exception):
    """A failure that the workflow raises by design, named after the node that raises it."""


def reply(uid):
    """A node's next reply: its k-th interaction with the environment gets its k-th reply."""
    seen[uid] = seen.get(uid, 0) + 1
    return REPLIES[uid][(seen[uid] - 1) % len(REPLIES[uid])]


class ToolFailure(Exception):
    """A tool that fails on its arguments; the agent loop answers it to the model as an error result."""


SEED = '15128d5c9b636219'  # Fixes the waits of this application's schedule.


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


def ended(events):
    """The root run's output and the pauses its stream reported, from LangChain's v2 events."""
    root = [event for event in events if not event["parent_ids"]]
    chunks = [event["data"]["chunk"] for event in root if event["event"] == "on_chain_stream"]
    interrupts = [item for chunk in chunks if isinstance(chunk, dict) for item in chunk.get("__interrupt__", ())]
    return paused(next((event["data"]["output"] for event in root if event["event"] == "on_chain_end"), None),
                  interrupts)


store = slowed(InMemoryStore, 'put', 'aput')()
saver = slowed(InMemorySaver, 'put', 'put_writes')(serde=EncryptedSerializer(Masked()))


def tool_r_0_0(*, p0: int=-11) -> int:
    """Generated deterministic tool."""
    return 2 - p0


def r_0_1_1_t0(*, p0: int=9223372036854775807) -> str:
    """Generated deterministic tool."""
    return str(p0)


def r_0_1_1_t1() -> str:
    """Generated deterministic tool."""
    return str(-9223372036854775808)


def tool_r_1_0_1_0_1(*, p0: str) -> bool:
    """Generated deterministic tool."""
    return p0 == p0


State = TypedDict("State", {"flag": bool, "flag2": bool, "flag3": bool, "text": str, "text2": str, "x": int, "x2": int, "size": str})
Output_r_1_0_1_0 = TypedDict("Output_r_1_0_1_0", {"x": int, "flag2": bool})
Output_r = TypedDict("Output_r", {"flag": bool, "flag2": bool, "flag3": bool, "text": str, "text2": str, "x": int, "x2": int, "size": str})


def r_0_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.0.0", state))
    tool = StructuredTool.from_function(tool_r_0_0, name="tool_r_0_0")
    return {"x": tool.invoke({})}


def r_0_1_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.0.1.0", state))
    runtime.store.put(("other",), "b", {"value": state["x"]})
    return {}


async def r_0_1_1_node(state: dict, runtime: Runtime):
    await asyncio.sleep(wait("r.0.1.1", state))
    script = REPLIES["r.0.1.1"][seen.get("r.0.1.1", 0) % len(REPLIES["r.0.1.1"])]
    model = Scripted(turns=script["turns"], answer=script["answer"], returns={'t0': 'str', 't1': 'str'})
    agent = created_agent(model, [StructuredTool.from_function(r_0_1_1_t0, name="t0"), StructuredTool.from_function(r_0_1_1_t1, name="t1")], interceptor("shift_int", {'t0': 'str', 't1': 'str'}), None)
    prompt = HumanMessage(json.dumps({"flag": state["flag"], "flag3": state["flag3"]}, ensure_ascii=False, sort_keys=True))
    result = await agent.ainvoke({"messages": [prompt]})
    seen["r.0.1.1"] = seen.get("r.0.1.1", 0) + 1
    answer = result["messages"][-1].content  # Text, or the text blocks of a streamed answer.
    return {"size": answer if isinstance(answer, str) else "".join(block["text"] for block in answer)}


def r_1_0_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.1.0.0", state))
    runtime.store.put(("shared",), "a", {"value": state["flag3"]})
    return {}


def r_1_0_1_1_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.1.0.1.1", state))
    return Command(update={"x2": interrupt({"request": "r.1.0.1.1"})}, goto="r_1_0_1_recover")


def r_1_0_1_node_handler(state: dict, error: NodeError, runtime: Runtime):
    if isinstance(error.error, BaseException) and not isinstance(error.error, Failure):
        raise error.error  # Not a failure of the workflow.
    return r_1_0_1_1_node(state, runtime)


def r_1_0_1_0_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.1.0.1.0.0", state))
    if state["flag3"]:
        raise Failure("r.1.0.1.0.0")
    return {"x": state["x"]}


def r_1_0_1_0_1_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.1.0.1.0.1", state))
    tool = StructuredTool.from_function(tool_r_1_0_1_0_1, name="tool_r_1_0_1_0_1")
    return {"flag2": tool.invoke({"p0": ' '})}


def r_1_0_1_recover(state: dict):
    return {}


def r_1_1_1_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.1.1.1", state))
    return Command(update={"x2": state["x2"] + -1}, goto="r_1_1_recover")


def r_1_1_node_handler(state: dict, error: NodeError, runtime: Runtime):
    if isinstance(error.error, BaseException) and not isinstance(error.error, Failure):
        raise error.error  # Not a failure of the workflow.
    return r_1_1_1_node(state, runtime)


def r_1_1_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.1.1.0", state))
    if state["flag"]:
        raise Failure("r.1.1.0")
    return {"x2": state["x2"]}


def r_1_1_recover(state: dict):
    return {}


def compile_r_1_0_1_0():
    builder = StateGraph(State, output_schema=Output_r_1_0_1_0)
    builder.add_node("r_1_0_1_0_0_node", r_1_0_1_0_0_node)
    builder.add_node("r_1_0_1_0_1_node", r_1_0_1_0_1_node)
    builder.add_edge("r_1_0_1_0_0_node", "r_1_0_1_0_1_node")
    builder.add_edge(START, "r_1_0_1_0_0_node")
    builder.add_edge("r_1_0_1_0_1_node", END)
    graph = builder.compile(store=store, checkpointer=True)
    graph.step_timeout = 3600
    return graph


def compile_r(checkpointer=None):
    builder = StateGraph(State, output_schema=Output_r)
    builder.add_node("r_0_0_node", r_0_0_node)
    builder.add_node("r_0_1_0_node", r_0_1_0_node)
    builder.add_node("r_0_1_1_node", r_0_1_1_node)
    builder.add_edge("r_0_1_0_node", "r_0_1_1_node")
    builder.add_edge("r_0_0_node", "r_0_1_0_node")
    builder.add_node("r_1_0_0_node", r_1_0_0_node)
    builder.add_node("r_1_0_1_node", graph_r_1_0_1_0, error_handler=r_1_0_1_node_handler, retry_policy=RetryPolicy(max_attempts=1), destinations=('r_1_0_1_recover',))
    builder.add_edge("r_1_0_1_node", "r_1_0_1_recover")
    builder.add_node("r_1_0_1_recover", r_1_0_1_recover, defer=True)
    builder.add_edge("r_1_0_0_node", "r_1_0_1_node")
    builder.add_node("r_1_1_node", r_1_1_0_node, error_handler=r_1_1_node_handler, retry_policy=RetryPolicy(max_attempts=1), destinations=('r_1_1_recover',))
    builder.add_edge("r_1_1_node", "r_1_1_recover")
    builder.add_node("r_1_1_recover", r_1_1_recover, defer=True)
    builder.add_edge("r_1_0_1_recover", "r_1_1_node")
    builder.add_edge("r_0_1_1_node", "r_1_0_0_node")
    builder.add_edge(START, "r_0_0_node")
    builder.add_edge("r_1_1_recover", END)
    graph = builder.compile(store=store, checkpointer=checkpointer)
    graph.step_timeout = 3600
    return graph


def build():
    """The application, as it is built at the start and again after a restart."""
    global graph_r_1_0_1_0
    graph_r_1_0_1_0 = compile_r_1_0_1_0()
    application = compile_r(checkpointer=saver)
    application.step_timeout = 3600
    return application


def config(index, checkpoint=None):
    thread = {"thread_id": str(index), **({"checkpoint_id": checkpoint} if checkpoint else {})}
    return {"recursion_limit": 288, "max_concurrency": 1, "configurable": thread}


def snapshot(index):
    """The call's state as the checkpointer holds it, read the way the application is run."""
    return loop.run(application.aget_state(config(index)))


def run(payload, index):
    """One invocation: a state, with the pauses it stopped at."""
    checkpoint = None

    async def chunks():
        return [chunk async for chunk in application.astream_events(payload, config(index, checkpoint), output_keys=application.output_channels, version="v2")]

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


CALLS = [{'flag': True, 'flag2': True, 'flag3': True, 'text': 'é{"a": 1}{"a": 1}\x00\x1b[0m😀\x1b[0m\r\n{"a": 1}a b😀\x00a ba\n\tba b\\a\n\tb{x}\x00😀a ba ba b</s>hello{x}</s>\r\n\r\n{x}a\n\tba b"\x00😀 </s> {x}中文\x1b[0méé"\u200b\u200b \r\n\x1b[0m😀\r\n{x}\x00{x}☃hello\u200b\x1b[0mhelloé {x}{x}\x1b[0m\\{x}中文 \x00{x}</s>{"a": 1}é\r\nnull😀 \r\n\r\n\r\n\\☃a b☃</s>é中文a\n\tbnull\u200b\x00\x1b[0m中文a b\r\nnulla\n\tba b\u200b☃null{x}a b\x1b[0m😀\u200b\r\n\r\na\n\tb\r\n{"a": 1}中文\x00</s>a b{x}\x00a\n\tb"\x00</s>"\x00"\x1b[0m\x00\\null "a ba b{x}hello\x1b[0mnull{"a": 1}{x}中文☃{"a": 1}☃</s> nullhello\\☃☃a béhello</s>\u200b \u200b\x1b[0ma\n\tb\x1b[0m😀a b\x1b[0m☃a ba\n\tba\n\tb\x00\u200b\x00éa b\x1b[0ma\n\tba ba\n\tb\x00\r\na\n\tb{x}a\n\tb\x1b[0m\\中文\x1b[0mhello \u200b"é\r\n{x}"a b😀\x1b[0m\x00a\n\tb中文{x}\r\na\n\tbé\x00☃a\n\tb\\nulla\n\tb\u200b\x00" a\n\tba b</s>{x}a\n\tba\n\tb中文a\n\tba\n\tba\n\tbnullé\x00\x00{"a": 1}{x}\u200bhello😀\\a b ☃helloa\n\tb\x1b[0m中文\\\x1b[0m{"a": 1}☃{x}null{x}hellohello{x}"\r\n"a b\\ \u200b😀☃☃\x1b[0m\r\né{"a": 1}\r\n\u200b\x1b[0m{x}', 'text2': '😀', 'x': 41, 'x2': -9223372036854775808}, {'flag': True, 'flag2': True, 'flag3': True, 'text': 'é{"a": 1}{"a": 1}\x00\x1b[0m😀\x1b[0m\r\n{"a": 1}a b😀\x00a ba\n\tba b\\a\n\tb{x}\x00😀a ba ba b</s>hello{x}</s>\r\n\r\n{x}a\n\tba b"\x00😀 </s> {x}中文\x1b[0méé"\u200b\u200b \r\n\x1b[0m😀\r\n{x}\x00{x}☃hello\u200b\x1b[0mhelloé {x}{x}\x1b[0m\\{x}中文 \x00{x}</s>{"a": 1}é\r\nnull😀 \r\n\r\n\r\n\\☃a b☃</s>é中文a\n\tbnull\u200b\x00\x1b[0m中文a b\r\nnulla\n\tba b\u200b☃null{x}a b\x1b[0m😀\u200b\r\n\r\na\n\tb\r\n{"a": 1}中文\x00</s>a b{x}\x00a\n\tb"\x00</s>"\x00"\x1b[0m\x00\\null "a ba b{x}hello\x1b[0mnull{"a": 1}{x}中文☃{"a": 1}☃</s> nullhello\\☃☃a béhello</s>\u200b \u200b\x1b[0ma\n\tb\x1b[0m😀a b\x1b[0m☃a ba\n\tba\n\tb\x00\u200b\x00éa b\x1b[0ma\n\tba ba\n\tb\x00\r\na\n\tb{x}a\n\tb\x1b[0m\\中文\x1b[0mhello \u200b"é\r\n{x}"a b😀\x1b[0m\x00a\n\tb中文{x}\r\na\n\tbé\x00☃a\n\tb\\nulla\n\tb\u200b\x00" a\n\tba b</s>{x}a\n\tba\n\tb中文a\n\tba\n\tba\n\tbnullé\x00\x00{"a": 1}{x}\u200bhello😀\\a b ☃helloa\n\tb\x1b[0m中文\\\x1b[0m{"a": 1}☃{x}null{x}hellohello{x}"\r\n"a b\\ \u200b😀☃☃\x1b[0m\r\né{"a": 1}\r\n\u200b\x1b[0m{x}', 'text2': '😀', 'x': 41, 'x2': -9223372036854775808}, {'flag': False, 'flag2': False, 'flag3': False, 'text': 'hello', 'text2': '</s>', 'x': 2147483647, 'x2': 0}, {'flag': False, 'flag2': False, 'flag3': False, 'text': 'hello', 'text2': '</s>', 'x': 2147483647, 'x2': 0}, {'flag': True, 'flag2': True, 'flag3': True, 'text': 'é{"a": 1}{"a": 1}\x00\x1b[0m😀\x1b[0m\r\n{"a": 1}a b😀\x00a ba\n\tba b\\a\n\tb{x}\x00😀a ba ba b</s>hello{x}</s>\r\n\r\n{x}a\n\tba b"\x00😀 </s> {x}中文\x1b[0méé"\u200b\u200b \r\n\x1b[0m😀\r\n{x}\x00{x}☃hello\u200b\x1b[0mhelloé {x}{x}\x1b[0m\\{x}中文 \x00{x}</s>{"a": 1}é\r\nnull😀 \r\n\r\n\r\n\\☃a b☃</s>é中文a\n\tbnull\u200b\x00\x1b[0m中文a b\r\nnulla\n\tba b\u200b☃null{x}a b\x1b[0m😀\u200b\r\n\r\na\n\tb\r\n{"a": 1}中文\x00</s>a b{x}\x00a\n\tb"\x00</s>"\x00"\x1b[0m\x00\\null "a ba b{x}hello\x1b[0mnull{"a": 1}{x}中文☃{"a": 1}☃</s> nullhello\\☃☃a béhello</s>\u200b \u200b\x1b[0ma\n\tb\x1b[0m😀a b\x1b[0m☃a ba\n\tba\n\tb\x00\u200b\x00éa b\x1b[0ma\n\tba ba\n\tb\x00\r\na\n\tb{x}a\n\tb\x1b[0m\\中文\x1b[0mhello \u200b"é\r\n{x}"a b😀\x1b[0m\x00a\n\tb中文{x}\r\na\n\tbé\x00☃a\n\tb\\nulla\n\tb\u200b\x00" a\n\tba b</s>{x}a\n\tba\n\tb中文a\n\tba\n\tba\n\tbnullé\x00\x00{"a": 1}{x}\u200bhello😀\\a b ☃helloa\n\tb\x1b[0m中文\\\x1b[0m{"a": 1}☃{x}null{x}hellohello{x}"\r\n"a b\\ \u200b😀☃☃\x1b[0m\r\né{"a": 1}\r\n\u200b\x1b[0m{x}', 'text2': '😀', 'x': 41, 'x2': -9223372036854775808}]
RESUMES = 0  # How often a failed call is resumed.
RESUMABLE = []  # The failures that a call is resumed from.

observed = {"outputs": [], "failure": None}
with asyncio.Runner() as loop:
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
                else:
                    break
                result = attempt(resume, index)
        except Failure as failure:  # The workflow fails by design; no later call is made.
            observed["failure"] = [index, [str(failure)]]
            break
        observed["outputs"].append(result)
observed["replies"] = dict(sorted(seen.items()))
ADDRESSES = [('other', 'b'), ('shared', 'a')]
observed["heap"] = [[list(address), item.value["value"]] for address in ADDRESSES
                    if (item := store.get(address[:-1], address[-1])) is not None]
EXPECTED = {'outputs': [{'flag': True, 'flag2': True, 'flag3': True, 'text': 'é{"a": 1}{"a": 1}\x00\x1b[0m😀\x1b[0m\r\n{"a": 1}a b😀\x00a ba\n\tba b\\a\n\tb{x}\x00😀a ba ba b</s>hello{x}</s>\r\n\r\n{x}a\n\tba b"\x00😀 </s> {x}中文\x1b[0méé"\u200b\u200b \r\n\x1b[0m😀\r\n{x}\x00{x}☃hello\u200b\x1b[0mhelloé {x}{x}\x1b[0m\\{x}中文 \x00{x}</s>{"a": 1}é\r\nnull😀 \r\n\r\n\r\n\\☃a b☃</s>é中文a\n\tbnull\u200b\x00\x1b[0m中文a b\r\nnulla\n\tba b\u200b☃null{x}a b\x1b[0m😀\u200b\r\n\r\na\n\tb\r\n{"a": 1}中文\x00</s>a b{x}\x00a\n\tb"\x00</s>"\x00"\x1b[0m\x00\\null "a ba b{x}hello\x1b[0mnull{"a": 1}{x}中文☃{"a": 1}☃</s> nullhello\\☃☃a béhello</s>\u200b \u200b\x1b[0ma\n\tb\x1b[0m😀a b\x1b[0m☃a ba\n\tba\n\tb\x00\u200b\x00éa b\x1b[0ma\n\tba ba\n\tb\x00\r\na\n\tb{x}a\n\tb\x1b[0m\\中文\x1b[0mhello \u200b"é\r\n{x}"a b😀\x1b[0m\x00a\n\tb中文{x}\r\na\n\tbé\x00☃a\n\tb\\nulla\n\tb\u200b\x00" a\n\tba b</s>{x}a\n\tba\n\tb中文a\n\tba\n\tba\n\tbnullé\x00\x00{"a": 1}{x}\u200bhello😀\\a b ☃helloa\n\tb\x1b[0m中文\\\x1b[0m{"a": 1}☃{x}null{x}hellohello{x}"\r\n"a b\\ \u200b😀☃☃\x1b[0m\r\né{"a": 1}\r\n\u200b\x1b[0m{x}', 'text2': '😀', 'x': 13, 'x2': -2147483649, 'size': '[true, true]'}, {'flag': True, 'flag2': True, 'flag3': True, 'text': 'é{"a": 1}{"a": 1}\x00\x1b[0m😀\x1b[0m\r\n{"a": 1}a b😀\x00a ba\n\tba b\\a\n\tb{x}\x00😀a ba ba b</s>hello{x}</s>\r\n\r\n{x}a\n\tba b"\x00😀 </s> {x}中文\x1b[0méé"\u200b\u200b \r\n\x1b[0m😀\r\n{x}\x00{x}☃hello\u200b\x1b[0mhelloé {x}{x}\x1b[0m\\{x}中文 \x00{x}</s>{"a": 1}é\r\nnull😀 \r\n\r\n\r\n\\☃a b☃</s>é中文a\n\tbnull\u200b\x00\x1b[0m中文a b\r\nnulla\n\tba b\u200b☃null{x}a b\x1b[0m😀\u200b\r\n\r\na\n\tb\r\n{"a": 1}中文\x00</s>a b{x}\x00a\n\tb"\x00</s>"\x00"\x1b[0m\x00\\null "a ba b{x}hello\x1b[0mnull{"a": 1}{x}中文☃{"a": 1}☃</s> nullhello\\☃☃a béhello</s>\u200b \u200b\x1b[0ma\n\tb\x1b[0m😀a b\x1b[0m☃a ba\n\tba\n\tb\x00\u200b\x00éa b\x1b[0ma\n\tba ba\n\tb\x00\r\na\n\tb{x}a\n\tb\x1b[0m\\中文\x1b[0mhello \u200b"é\r\n{x}"a b😀\x1b[0m\x00a\n\tb中文{x}\r\na\n\tbé\x00☃a\n\tb\\nulla\n\tb\u200b\x00" a\n\tba b</s>{x}a\n\tba\n\tb中文a\n\tba\n\tba\n\tbnullé\x00\x00{"a": 1}{x}\u200bhello😀\\a b ☃helloa\n\tb\x1b[0m中文\\\x1b[0m{"a": 1}☃{x}null{x}hellohello{x}"\r\n"a b\\ \u200b😀☃☃\x1b[0m\r\né{"a": 1}\r\n\u200b\x1b[0m{x}', 'text2': '😀', 'x': 13, 'x2': -2, 'size': '[true, true]'}, {'flag': False, 'flag2': True, 'flag3': False, 'text': 'hello', 'text2': '</s>', 'x': 13, 'x2': 0, 'size': '[false, false]'}, {'flag': False, 'flag2': True, 'flag3': False, 'text': 'hello', 'text2': '</s>', 'x': 13, 'x2': 0, 'size': '[false, false]'}, {'flag': True, 'flag2': True, 'flag3': True, 'text': 'é{"a": 1}{"a": 1}\x00\x1b[0m😀\x1b[0m\r\n{"a": 1}a b😀\x00a ba\n\tba b\\a\n\tb{x}\x00😀a ba ba b</s>hello{x}</s>\r\n\r\n{x}a\n\tba b"\x00😀 </s> {x}中文\x1b[0méé"\u200b\u200b \r\n\x1b[0m😀\r\n{x}\x00{x}☃hello\u200b\x1b[0mhelloé {x}{x}\x1b[0m\\{x}中文 \x00{x}</s>{"a": 1}é\r\nnull😀 \r\n\r\n\r\n\\☃a b☃</s>é中文a\n\tbnull\u200b\x00\x1b[0m中文a b\r\nnulla\n\tba b\u200b☃null{x}a b\x1b[0m😀\u200b\r\n\r\na\n\tb\r\n{"a": 1}中文\x00</s>a b{x}\x00a\n\tb"\x00</s>"\x00"\x1b[0m\x00\\null "a ba b{x}hello\x1b[0mnull{"a": 1}{x}中文☃{"a": 1}☃</s> nullhello\\☃☃a béhello</s>\u200b \u200b\x1b[0ma\n\tb\x1b[0m😀a b\x1b[0m☃a ba\n\tba\n\tb\x00\u200b\x00éa b\x1b[0ma\n\tba ba\n\tb\x00\r\na\n\tb{x}a\n\tb\x1b[0m\\中文\x1b[0mhello \u200b"é\r\n{x}"a b😀\x1b[0m\x00a\n\tb中文{x}\r\na\n\tbé\x00☃a\n\tb\\nulla\n\tb\u200b\x00" a\n\tba b</s>{x}a\n\tba\n\tb中文a\n\tba\n\tba\n\tbnullé\x00\x00{"a": 1}{x}\u200bhello😀\\a b ☃helloa\n\tb\x1b[0m中文\\\x1b[0m{"a": 1}☃{x}null{x}hellohello{x}"\r\n"a b\\ \u200b😀☃☃\x1b[0m\r\né{"a": 1}\r\n\u200b\x1b[0m{x}', 'text2': '😀', 'x': 13, 'x2': -9007199254740994, 'size': '[true, true]'}], 'failure': None, 'replies': {'r.0.1.1': 5, 'r.1.0.1.1': 3}, 'heap': [[['other', 'b'], 13], [['shared', 'a'], True]]}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
