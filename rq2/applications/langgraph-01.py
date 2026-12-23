# A test case of α-Smith on langgraph 1.2.18: crash.
# Observed: builtins.AttributeError: 'NoneType' object has no attribute 'items'

import asyncio
import json
import os
import tempfile

import aiosqlite
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, HumanInTheLoopMiddleware, ToolErrorMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.func import entrypoint, task
from langgraph.runtime import get_runtime
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command, RetryPolicy, interrupt


REPLIES = {'r.1.0.0': [3, -57], 'r.1.0.1': [{'answer': [{'field': 'x'}], 'turns': []}, {'answer': [{'call': 'c0'}, {'call': 'c3'}, {'call': 'c2'}, {'field': 'x'}, {'call': 'c1'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}], [{'args': {}, 'id': 'c1', 'name': 't1'}, {'args': {}, 'id': 'c2', 'name': 't1'}, {'args': {}, 'id': 'c3', 'name': 't0'}]]}, {'answer': [{'call': 'c0'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}]]}]}  # What the environment answers each node, in order, cycling.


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


store = InMemoryStore()
PATH = os.path.join(tempfile.mkdtemp(), "checkpoints.sqlite")
connections = []


async def connect():
    return AsyncSqliteSaver(await aiosqlite.connect(PATH))


def r_1_0_1_t0() -> bool:
    """Generated deterministic tool."""
    return -33 < 0


def r_1_0_1_t1() -> str:
    """Generated deterministic tool."""
    return '\x00' + '\r\n'


@task
async def r_0(state):
    runtime = get_runtime()
    runtime.store.put(('r', '0'), "value", {"value": state["x"]})
    return {"x": runtime.store.get(('r', '0'), "value").value["value"]}


@task(retry_policy=RetryPolicy(max_attempts=3, initial_interval=0, jitter=False, retry_on=Failure))
async def r_1(state):
    branches = [r_1_0_0(state), r_1_0_1(state)]  # Both start from the same state.
    updates = [await branch for branch in branches]
    u_r_1_0 = {key: value for update in updates for key, value in update.items()}
    return u_r_1_0


@task
async def r_1_0_0(state):
    return {"result": interrupt({"request": "r.1.0.0"})}


@task
async def r_1_0_1(state):
    script = REPLIES["r.1.0.1"][seen.get("r.1.0.1", 0) % len(REPLIES["r.1.0.1"])]
    model = Streaming(turns=script["turns"], answer=script["answer"], returns={'t0': 'bool', 't1': 'str'})
    agent = created_agent(model, [StructuredTool.from_function(r_1_0_1_t0, name="t0"), StructuredTool.from_function(r_1_0_1_t1, name="t1")], interceptor("shift_int", {'t0': 'bool', 't1': 'str'}), None)
    prompt = HumanMessage(json.dumps({"x": state["x"]}, ensure_ascii=False, sort_keys=True))
    result = await agent.ainvoke({"messages": [prompt]})
    seen["r.1.0.1"] = seen.get("r.1.0.1", 0) + 1
    answer = result["messages"][-1].content  # Text, or the text blocks of a streamed answer.
    return {"text2": answer if isinstance(answer, str) else "".join(block["text"] for block in answer)}


async def workflow(state):
    branches = [r_0(state), r_1(state)]  # Both start from the same state.
    updates = [await branch for branch in branches]
    u_r = {key: value for update in updates for key, value in update.items()}
    return {**state, **u_r}


def build():
    """The application, as it is built at the start and again after a restart."""
    while connections:
        loop.run(connections.pop().close())
    saver = loop.run(connect())
    connections.append(saver.conn)
    application = entrypoint(checkpointer=saver, store=store)(workflow)
    application.step_timeout = 3600
    return application


def config(index, checkpoint=None):
    thread = {"thread_id": str(index), **({"checkpoint_id": checkpoint} if checkpoint else {})}
    return {"recursion_limit": 112, "configurable": thread}


def snapshot(index):
    """The call's state as the checkpointer holds it, read the way the application is run."""
    return loop.run(application.aget_state(config(index)))


def run(payload, index):
    """One invocation: a state, with the pauses it stopped at."""
    checkpoint = None
    if isinstance(payload, Command):
        checkpoint = snapshot(index).config["configurable"].get("checkpoint_id")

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
        application = build()


CALLS = [{'flag': True, 'text': '中文', 'text2': '\\', 'x': -36}, {'flag': True, 'text': '中文', 'text2': '\\', 'x': -36}, {'flag': True, 'text': '中文', 'text2': '\\', 'x': -36}, {'flag': True, 'text': '中文', 'text2': '\\', 'x': -36}]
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
ADDRESSES = [('r', '0', 'value')]
observed["heap"] = [[list(address), item.value["value"]] for address in ADDRESSES
                    if (item := store.get(address[:-1], address[-1])) is not None]
EXPECTED = {'outputs': [{'flag': True, 'text': '中文', 'text2': '[-36]', 'x': -36, 'result': 3}, {'flag': True, 'text': '中文', 'text2': '[true, true, "\\u0000\\r\\n", -36, "\\u0000\\r\\n"]', 'x': -36, 'result': -57}, {'flag': True, 'text': '中文', 'text2': '[true]', 'x': -36, 'result': 3}, {'flag': True, 'text': '中文', 'text2': '[-36]', 'x': -36, 'result': -57}], 'failure': None, 'replies': {'r.1.0.0': 4, 'r.1.0.1': 4}, 'heap': [[['r', '0', 'value'], -36]]}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
