# A test case of α-Smith on langgraph 1.2.18: inconclusive.
# Observed: agentsmith.execution.Stalled: no CPU progress for 2.5 s

import asyncio
import functools
import hashlib
import inspect
import json
import time

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, HumanInTheLoopMiddleware, ToolErrorMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.func import entrypoint, task
from langgraph.runtime import get_runtime
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command, RetryPolicy


REPLIES = {'r.0': [{'answer': [], 'turns': []}, {'answer': [{'call': 'c1'}, {'call': 'c2'}, {'call': 'c0'}], 'turns': [[{'args': {'p0': 'a\n\tb', 'p1': 'null""</s>é{"a": 1}\x1b[0m\\\x1b[0m☃a b{x}a\n\tbé😀a b\x00é\x1b[0m☃</s>{"a": 1}\x00a b中文</s>\u200b\x1b[0m😀😀\x00\u200b\r\na\n\tb</s>\x00null\x00 hello</s>\x00é中文\x00\x1b[0m\r\n中文é\x00\x00a\n\tb\u200ba\n\tb\x00</s>null中文a b☃\\</s>\u200bhellohellohello{x}a b☃{x}a b\\a b☃😀\\\x1b[0mhellohello\r\nnulla b\u200b\\{"a": 1}\u200ba\n\tba\n\tba b\r\n é \\a\n\tb😀\u200b\x1b[0m éhello\r\n☃{"a": 1}😀\x1b[0m{x}\x1b[0mé\r\n\\\x00\r\na b中文{"a": 1}éhelloa\n\tb{x}helloé"{x}a\n\tb中文{x}hellohello\r\néa b\\☃\u200bhello中文☃😀a b{x}{x}😀é</s>a b☃\r\na\n\tb a\n\tb😀a\n\tb{"a": 1}😀é\x1b[0ma b☃{"a": 1}\r\na b☃null\x1b[0m{"a": 1}\r\n{x}"\r\n\\ \u200b"{"a": 1}😀helloéhelloa\n\tba b{x}\x00\x00中文null\u200b \r\n\u200bnulla b☃\x1b[0m{x}😀a b\\null \x00😀\u200b\\  hellohello</s>{x}null☃a b中文a ba\n\tb{"a": 1}{"a": 1}"{"a": 1}{"a": 1}\u200b\x1b[0m{x}☃\x00a\n\tb"a ba\n\tba\n\tb中文hello</s>hello"\x00\u200b hello {"a": 1}\x1b[0m"\\</s>\u200b a bhello\x1b[0m😀hellonulla\n\tba\n\tb\x1b[0mhelloa\n\tb中文helloa\n\tb"</s>\x00\x1b[0ma b\u200b\u200ba ba b nulla\n\tb hello\x00\x1b[0m{"a": 1}null😀\u200b 中文a b\x1b[0m\x1b[0m\u200b\x00a bhello😀a\n\tb"null{x}😀\u200b\\null\r\nhelloa b \r\n\x00a bnulla\n\tb\\😀</s>é\r\n\r\né\x1b[0m"a\n\tb"a b{x}☃a bhello"\u200b\r\n\r\n \x1b[0ma\n\tb\x00nulla\n\tb </s>\u200ba\n\tb中文中文😀\\</s>{x}☃é{x}a\n\tb\r\n énull😀é'}, 'id': 'c0', 'name': 't1'}, {'args': {'p0': '☃', 'p1': ' '}, 'id': 'c1', 'name': 't1'}, {'args': {'p0': 2}, 'id': 'c2', 'name': 't0'}]]}]}  # What the environment answers each node, in order, cycling.


seen: dict = {}  # The replies each node consumed.


class Failure(Exception):
    """A failure that the workflow raises by design, named after the node that raises it."""


def reply(uid):
    """A node's next reply: its k-th interaction with the environment gets its k-th reply."""
    seen[uid] = seen.get(uid, 0) + 1
    return REPLIES[uid][(seen[uid] - 1) % len(REPLIES[uid])]


class ToolFailure(Exception):
    """A tool that fails on its arguments; the agent loop answers it to the model as an error result."""


SEED = 'caf63969497266bc'  # Fixes the waits of this application's schedule.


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


store = slowed(InMemoryStore, 'put', 'aput')()


def r_0_t0(*, p0: int) -> str:
    """Generated deterministic tool."""
    return str(p0)


def r_0_t1(*, p0: str, p1: str='\r\n') -> str:
    """Generated deterministic tool."""
    return p0 + p1


@task
def r_0(state):
    time.sleep(wait("r.0", state))
    script = REPLIES["r.0"][seen.get("r.0", 0) % len(REPLIES["r.0"])]
    model = Streaming(turns=script["turns"], answer=script["answer"], returns={'t0': 'str', 't1': 'str'})
    agent = created_agent(model, [StructuredTool.from_function(r_0_t0, name="t0"), StructuredTool.from_function(r_0_t1, name="t1")], interceptor("zero", {'t0': 'str', 't1': 'str'}), None)
    prompt = HumanMessage(json.dumps({"flag": state["flag"]}, ensure_ascii=False, sort_keys=True))
    result = agent.invoke({"messages": [prompt]})
    seen["r.0"] = seen.get("r.0", 0) + 1
    answer = result["messages"][-1].content  # Text, or the text blocks of a streamed answer.
    return {"flag2": answer if isinstance(answer, str) else "".join(block["text"] for block in answer)}


@task(retry_policy=RetryPolicy(max_attempts=1, initial_interval=0, jitter=False, retry_on=Failure))
def r_1(state):
    u_r_1_0 = r_1_0(state).result()
    return u_r_1_0


@task(retry_policy=RetryPolicy(max_attempts=3, initial_interval=0, jitter=False, retry_on=Failure))
def r_1_0(state):
    u_r_1_0_0 = r_1_0_0(state).result()
    return u_r_1_0_0


@task
def r_1_0_0(state):
    time.sleep(wait("r.1.0.0", state))
    runtime = get_runtime()
    runtime.store.put(('r', '1', '0', '0'), "value", {"value": state["x"]})
    return {"y": runtime.store.get(('r', '1', '0', '0'), "value").value["value"]}


def workflow(state):
    u_r_0 = r_0(state).result()
    u_r_1 = r_1({**state, **u_r_0}).result()
    u_r = {**u_r_0, **u_r_1}
    return {**state, **u_r}


def build():
    """The application, as it is built at the start and again after a restart."""
    application = entrypoint(store=store)(workflow)
    return application


def config(index, checkpoint=None):
    return {"recursion_limit": 96, "max_concurrency": 4}


def snapshot(index):
    """The call's state as the checkpointer holds it, read the way the application is run."""
    return application.get_state(config(index))


def run(payload, index):
    """One invocation: a state, with the pauses it stopped at."""
    checkpoint = None
    result = application.invoke(payload, config(index, checkpoint), version="v2")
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


CALLS = [{'flag': False, 'x': -7}]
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
            else:
                break
            result = attempt(resume, index)
    except Failure as failure:  # The workflow fails by design; no later call is made.
        observed["failure"] = [index, [str(failure)]]
        break
    observed["outputs"].append(result)
observed["replies"] = dict(sorted(seen.items()))
ADDRESSES = [('r', '1', '0', '0', 'value')]
observed["heap"] = [[list(address), item.value["value"]] for address in ADDRESSES
                    if (item := store.get(address[:-1], address[-1])) is not None]
EXPECTED = {'outputs': [{'flag': False, 'x': -7, 'flag2': '[]', 'y': -7}], 'failure': None, 'replies': {'r.0': 1}, 'heap': [[['r', '1', '0', '0', 'value'], -7]]}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
