# A test case of α-Smith on langgraph 1.2.18: passed.

import hashlib
import json
import time
from functools import reduce

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import StructuredTool
from langgraph.cache.memory import InMemoryCache
from langgraph.func import entrypoint, task
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import CachePolicy, Command


REPLIES = {'r.1.0.0.0': [{'answer': [{'call': 'c3'}, {'call': 'c1'}, {'call': 'c2'}, {'field': 'flag2'}, {'field': 'flag2'}, {'call': 'c0'}], 'turns': [[{'args': {'p0': 95}, 'id': 'c0', 'name': 't1'}, {'args': {'p0': -9007199254740993}, 'id': 'c1', 'name': 't0'}, {'args': {'p0': -9007199254740993}, 'id': 'c2', 'name': 't1'}], [{'args': {'p0': 4611686018427387904}, 'id': 'c3', 'name': 't1'}]]}, {'answer': [{'field': 'flag2'}], 'turns': []}]}  # What the environment answers each node, in order, cycling.


seen: dict = {}  # The replies each node consumed.


class Failure(Exception):
    """A failure that the workflow raises by design, named after the node that raises it."""


def reply(uid):
    """A node's next reply: its k-th interaction with the environment gets its k-th reply."""
    seen[uid] = seen.get(uid, 0) + 1
    return REPLIES[uid][(seen[uid] - 1) % len(REPLIES[uid])]


class ToolFailure(Exception):
    """A tool that fails on its arguments; the agent loop answers it to the model as an error result."""


SEED = '892cace31fedd77c'  # Fixes the waits of this application's schedule.


RUNS: dict = {}  # How often a node ran on a state.


def wait(uid, state):
    """A short wait before a node runs, so that tasks interleave differently: fixed by the node, its state and how
    often it ran on that state."""
    key = f"{SEED}:{uid}:{json.dumps(state, sort_keys=True)}"
    RUNS[key] = RUNS.get(key, 0) + 1
    return (0.0, 0.0, 0.001, 0.003, 0.01)[hashlib.sha256(f"{key}:{RUNS[key]}".encode()).digest()[0] % 5]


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


def tool_r_0_0_0_0(*, p0: str) -> bool:
    """Generated deterministic tool."""
    return p0 == p0


def r_1_0_0_0_t0(*, p0: int) -> int:
    """Generated deterministic tool."""
    return p0 + p0


def r_1_0_0_0_t1(*, p0: int) -> bool:
    """Generated deterministic tool."""
    return p0 < -9007199254740993


@task(cache_policy=CachePolicy())
def r_0_0(state):
    u_r_0_0 = {}
    for _ in range(1):
        u_r_0_0_0 = {}
        for _ in range(2):
            u_r_0_0_0_0 = r_0_0_0_0({**{**state, **u_r_0_0}, **u_r_0_0_0}).result()
            u_r_0_0_0.update(u_r_0_0_0_0)
        u_r_0_0.update(u_r_0_0_0)
    return u_r_0_0


@task(cache_policy=CachePolicy())
def r_0_0_0_0(state):
    time.sleep(wait("r.0.0.0.0", state))
    tool = StructuredTool.from_function(tool_r_0_0_0_0, name="tool_r_0_0_0_0")
    return {"y": tool.invoke({"p0": ''})}


@task
def r_1_0_0_0(state):
    time.sleep(wait("r.1.0.0.0", state))
    script = REPLIES["r.1.0.0.0"][seen.get("r.1.0.0.0", 0) % len(REPLIES["r.1.0.0.0"])]
    model = Streaming(turns=script["turns"], answer=script["answer"], returns={'t0': 'int', 't1': 'bool'})
    agent = agent_graph(model, [StructuredTool.from_function(r_1_0_0_0_t0, name="t0"), StructuredTool.from_function(r_1_0_0_0_t1, name="t1")], interceptor("zero", {'t0': 'int', 't1': 'bool'}), None)
    prompt = HumanMessage(json.dumps({"flag": state["flag"], "flag2": state["flag2"]}, ensure_ascii=False, sort_keys=True))
    result = agent.invoke({"messages": [prompt]})
    seen["r.1.0.0.0"] = seen.get("r.1.0.0.0", 0) + 1
    answer = result["messages"][-1].content  # Text, or the text blocks of a streamed answer.
    return {"result": answer if isinstance(answer, str) else "".join(block["text"] for block in answer)}


def workflow(state):
    futures = [r_0_0({**state, "k": i}) for i in range(max(0, min(state["x"], 3)))]
    updates = [future.result() for future in futures]
    u_r_0 = {"y": reduce(lambda a, b: a or b, (update["y"] for update in updates), False)}
    u_r_1 = {}
    for _ in range(2):
        u_r_1_0 = {}
        for _ in range(2):
            u_r_1_0_0 = {}
            for _ in range(3):
                u_r_1_0_0_0 = r_1_0_0_0({**{**{**{**state, **u_r_0}, **u_r_1}, **u_r_1_0}, **u_r_1_0_0}).result()
                u_r_1_0_0.update(u_r_1_0_0_0)
            u_r_1_0.update(u_r_1_0_0)
        u_r_1.update(u_r_1_0)
    u_r = {**u_r_0, **u_r_1}
    return {**state, **u_r}


def build():
    """The application, as it is built at the start and again after a restart."""
    application = entrypoint(cache=cache)(workflow)
    application.step_timeout = 3600
    return application


def config(index, checkpoint=None):
    return {"recursion_limit": 416}


def snapshot(index):
    """The call's state as the checkpointer holds it, read the way the application is run."""
    return application.get_state(config(index))


def run(payload, index):
    """One invocation: a state, with the pauses it stopped at."""
    checkpoint = None
    events = application.stream_events(payload, config(index, checkpoint), output_keys=application.output_channels, version="v3")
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


CALLS = [{'flag': True, 'flag2': False, 'text': '</s>', 'text2': 'é', 'x': -93}, {'flag': False, 'flag2': False, 'text': '\x00', 'text2': '\x1b[0m \x00\x1b[0m"null\x1b[0m ☃\\☃</s> ☃a b\\\\😀\x00hello\x00a\n\tb</s>\x1b[0m中文☃☃a\n\tb{x}null</s>a\n\tba\n\tbhello \x00 \x00😀\x00hello\u200ba b{x}</s>éa b☃☃\x00a b\x1b[0m ☃{x}{x}{"a": 1}  \x1b[0m\r\n\r\nhello{"a": 1}中文 hellohello \x1b[0m"é</s>{x}☃éa\n\tbé{x} \\hellohello😀\r\n中文{x}\x00\r\n {x}a b</s>"hello\x1b[0m\u200b{"a": 1}\x1b[0m\r\na ba\n\tb\x1b[0méa\n\tb\x1b[0m{"a": 1}{"a": 1}☃\\a b\\☃\x1b[0méhello', 'x': 2147483647}, {'flag': True, 'flag2': False, 'text': '</s>', 'text2': 'é', 'x': -93}, {'flag': False, 'flag2': False, 'text': '\x00', 'text2': '\x1b[0m \x00\x1b[0m"null\x1b[0m ☃\\☃</s> ☃a b\\\\😀\x00hello\x00a\n\tb</s>\x1b[0m中文☃☃a\n\tb{x}null</s>a\n\tba\n\tbhello \x00 \x00😀\x00hello\u200ba b{x}</s>éa b☃☃\x00a b\x1b[0m ☃{x}{x}{"a": 1}  \x1b[0m\r\n\r\nhello{"a": 1}中文 hellohello \x1b[0m"é</s>{x}☃éa\n\tbé{x} \\hellohello😀\r\n中文{x}\x00\r\n {x}a b</s>"hello\x1b[0m\u200b{"a": 1}\x1b[0m\r\na ba\n\tb\x1b[0méa\n\tb\x1b[0m{"a": 1}{"a": 1}☃\\a b\\☃\x1b[0méhello', 'x': 2147483647}, {'flag': False, 'flag2': False, 'text': '\x00', 'text2': '\x1b[0m \x00\x1b[0m"null\x1b[0m ☃\\☃</s> ☃a b\\\\😀\x00hello\x00a\n\tb</s>\x1b[0m中文☃☃a\n\tb{x}null</s>a\n\tba\n\tbhello \x00 \x00😀\x00hello\u200ba b{x}</s>éa b☃☃\x00a b\x1b[0m ☃{x}{x}{"a": 1}  \x1b[0m\r\n\r\nhello{"a": 1}中文 hellohello \x1b[0m"é</s>{x}☃éa\n\tbé{x} \\hellohello😀\r\n中文{x}\x00\r\n {x}a b</s>"hello\x1b[0m\u200b{"a": 1}\x1b[0m\r\na ba\n\tb\x1b[0méa\n\tb\x1b[0m{"a": 1}{"a": 1}☃\\a b\\☃\x1b[0méhello', 'x': 2147483647}]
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
observed["heap"] = []
EXPECTED = {'outputs': [{'flag': True, 'flag2': False, 'text': '</s>', 'text2': 'é', 'x': -93, 'y': False, 'result': '[false]'}, {'flag': False, 'flag2': False, 'text': '\x00', 'text2': '\x1b[0m \x00\x1b[0m"null\x1b[0m ☃\\☃</s> ☃a b\\\\😀\x00hello\x00a\n\tb</s>\x1b[0m中文☃☃a\n\tb{x}null</s>a\n\tba\n\tbhello \x00 \x00😀\x00hello\u200ba b{x}</s>éa b☃☃\x00a b\x1b[0m ☃{x}{x}{"a": 1}  \x1b[0m\r\n\r\nhello{"a": 1}中文 hellohello \x1b[0m"é</s>{x}☃éa\n\tbé{x} \\hellohello😀\r\n中文{x}\x00\r\n {x}a b</s>"hello\x1b[0m\u200b{"a": 1}\x1b[0m\r\na ba\n\tb\x1b[0méa\n\tb\x1b[0m{"a": 1}{"a": 1}☃\\a b\\☃\x1b[0méhello', 'x': 2147483647, 'y': True, 'result': '[false]'}, {'flag': True, 'flag2': False, 'text': '</s>', 'text2': 'é', 'x': -93, 'y': False, 'result': '[false]'}, {'flag': False, 'flag2': False, 'text': '\x00', 'text2': '\x1b[0m \x00\x1b[0m"null\x1b[0m ☃\\☃</s> ☃a b\\\\😀\x00hello\x00a\n\tb</s>\x1b[0m中文☃☃a\n\tb{x}null</s>a\n\tba\n\tbhello \x00 \x00😀\x00hello\u200ba b{x}</s>éa b☃☃\x00a b\x1b[0m ☃{x}{x}{"a": 1}  \x1b[0m\r\n\r\nhello{"a": 1}中文 hellohello \x1b[0m"é</s>{x}☃éa\n\tbé{x} \\hellohello😀\r\n中文{x}\x00\r\n {x}a b</s>"hello\x1b[0m\u200b{"a": 1}\x1b[0m\r\na ba\n\tb\x1b[0méa\n\tb\x1b[0m{"a": 1}{"a": 1}☃\\a b\\☃\x1b[0méhello', 'x': 2147483647, 'y': True, 'result': '[false]'}, {'flag': False, 'flag2': False, 'text': '\x00', 'text2': '\x1b[0m \x00\x1b[0m"null\x1b[0m ☃\\☃</s> ☃a b\\\\😀\x00hello\x00a\n\tb</s>\x1b[0m中文☃☃a\n\tb{x}null</s>a\n\tba\n\tbhello \x00 \x00😀\x00hello\u200ba b{x}</s>éa b☃☃\x00a b\x1b[0m ☃{x}{x}{"a": 1}  \x1b[0m\r\n\r\nhello{"a": 1}中文 hellohello \x1b[0m"é</s>{x}☃éa\n\tbé{x} \\hellohello😀\r\n中文{x}\x00\r\n {x}a b</s>"hello\x1b[0m\u200b{"a": 1}\x1b[0m\r\na ba\n\tb\x1b[0méa\n\tb\x1b[0m{"a": 1}{"a": 1}☃\\a b\\☃\x1b[0méhello', 'x': 2147483647, 'y': True, 'result': '[false]'}], 'failure': None, 'replies': {'r.1.0.0.0': 60}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
