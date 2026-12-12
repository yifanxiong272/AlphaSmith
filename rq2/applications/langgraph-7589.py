# A test case of α-Smith on langgraph 1.2.12: finding.
# Observed: the run ends as ok, and differs from the expected one below.
# Expected: the workflow fails by design, as the last lines state.

import json
import os
import sqlite3
import tempfile
from typing import TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, HumanInTheLoopMiddleware, ToolErrorMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.cache.memory import InMemoryCache
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore
from langgraph.types import CachePolicy, Command, RetryPolicy


REPLIES = {'r.0.0.0.0': [True, False, False], 'r.1.0.0.0.0': [{'answer': [{'field': 'flag'}, {'call': 'c0'}, {'call': 'c1'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't0'}]]}, {'answer': [{'call': 'c2'}, {'call': 'c5'}, {'call': 'c0'}, {'field': 'flag'}, {'call': 'c4'}, {'field': 'x2'}, {'call': 'c1'}, {'call': 'c3'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't0'}, {'args': {'p0': -49}, 'id': 'c2', 'name': 't1'}], [{'args': {}, 'id': 'c3', 'name': 't0'}, {'args': {}, 'id': 'c4', 'name': 't0'}, {'args': {'p0': 2}, 'id': 'c5', 'name': 't1'}]]}]}  # What the environment answers each node, in order, cycling.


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


def approved(value):
    """The model node that a pause asks to approve tool calls for, and the answer approving them; None for any
    other pause."""
    if value.get("type") == "tool_approval":  # One call.
        return value.get("description"), {"type": "approve"}
    if isinstance(calls := value.get("action_requests"), list) and calls:  # The calls of one model turn.
        return calls[0].get("description"), {"decisions": [{"type": "approve"} for _ in calls]}
    return None


def paused(value, interrupts):
    """A state with the pauses pending after it."""
    if not interrupts or not (value is None or isinstance(value, dict)):
        return value
    return {**(value or {}), "__interrupt__": list(interrupts)}


store = InMemoryStore()
cache = InMemoryCache()
PATH = os.path.join(tempfile.mkdtemp(), "checkpoints.sqlite")
connections = []


def r_1_0_0_0_0_t0() -> bool:
    """Generated deterministic tool."""
    return -31 < -2147483648


def r_1_0_0_0_0_t1(*, p0: int) -> bool:
    """Generated deterministic tool."""
    return p0 < p0


State = TypedDict("State", {"flag": bool, "x": int, "x2": int, "x3": int, "label": str, "result": str, "_agentsmith_loop_r_0_0_0_1_0": int, "_agentsmith_repeat_r_0_1": int, "_agentsmith_repeat_r_1": int, "_agentsmith_repeat_r_1_0_0": int})
Output_r_0_0_0_1_0 = TypedDict("Output_r_0_0_0_1_0", {"x2": int})
Output_r_0_0_0 = TypedDict("Output_r_0_0_0", {"x2": int})
Output_r_1_0_0 = TypedDict("Output_r_1_0_0", {"result": str})
Output_r = TypedDict("Output_r", {"flag": bool, "x": int, "x2": int, "x3": int, "label": str, "result": str})


def r_0_0_0_0_node(state: dict, runtime: Runtime):
    if reply("r.0.0.0.0"):
        raise Failure("r.0.0.0.0")
    return {"x2": state["x2"]}


def r_0_0_0_1_0_0_node(state: dict, runtime: Runtime):
    if state["flag"]:
        raise Failure("r.0.0.0.1.0.0")
    return {"x2": state["x2"]}


def r_0_0_0_1_0_done(state: dict):
    return {}


def r_0_0_0_1_0_start(state: dict):
    written = {"_agentsmith_loop_r_0_0_0_1_0": 0}
    state = {**state, **written}
    return Command(update=written, goto="r_0_0_0_1_0_0_node" if state["_agentsmith_loop_r_0_0_0_1_0"] < 1 and state["flag"] else "r_0_0_0_1_0_done")


def r_0_0_0_1_0_tick(state: dict):
    written = {"_agentsmith_loop_r_0_0_0_1_0": state["_agentsmith_loop_r_0_0_0_1_0"] + 1}
    state = {**state, **written}
    return Command(update=written, goto="r_0_0_0_1_0_0_node" if state["_agentsmith_loop_r_0_0_0_1_0"] < 1 and state["flag"] else "r_0_0_0_1_0_done")


def r_0_0_0_1_retried(state: dict):
    return {}


def r_0_0_retried(state: dict):
    return {}


def r_0_1_0_node(state: dict, runtime: Runtime):
    item = runtime.store.get(("shared",), "a")
    return {"label": 'missing' if item is None else item.value["value"]}


def r_0_1_start(state: dict):
    return {"_agentsmith_repeat_r_0_1": 0}


def r_0_1_done(state: dict):
    return {}


def r_0_1_tick(state: dict):
    written = {"_agentsmith_repeat_r_0_1": state["_agentsmith_repeat_r_0_1"] + 1}
    state = {**state, **written}
    return Command(update=written, goto="r_0_1_0_node" if state["_agentsmith_repeat_r_0_1"] < 3 else "r_0_1_done")


def r_1_0_0_0_0_node(state: dict, runtime: Runtime):
    script = REPLIES["r.1.0.0.0.0"][seen.get("r.1.0.0.0.0", 0) % len(REPLIES["r.1.0.0.0.0"])]
    model = Scripted(turns=script["turns"], answer=script["answer"], returns={'t0': 'bool', 't1': 'bool'})
    agent = created_agent(model, [StructuredTool.from_function(r_1_0_0_0_0_t0, name="t0"), StructuredTool.from_function(r_1_0_0_0_0_t1, name="t1")], interceptor("forward", {'t0': 'bool', 't1': 'bool'}), ("per_call", "r.1.0.0.0.0"))
    prompt = HumanMessage(json.dumps({"flag": state["flag"], "x2": state["x2"]}, ensure_ascii=False, sort_keys=True))
    result = agent.invoke({"messages": [prompt]})
    seen["r.1.0.0.0.0"] = seen.get("r.1.0.0.0.0", 0) + 1
    answer = result["messages"][-1].content  # Text, or the text blocks of a streamed answer.
    return {"result": answer if isinstance(answer, str) else "".join(block["text"] for block in answer)}


def r_1_0_0_0_retried(state: dict):
    return {}


def r_1_0_0_start(state: dict):
    return {"_agentsmith_repeat_r_1_0_0": 0}


def r_1_0_0_done(state: dict):
    return {}


def r_1_0_0_tick(state: dict):
    written = {"_agentsmith_repeat_r_1_0_0": state["_agentsmith_repeat_r_1_0_0"] + 1}
    state = {**state, **written}
    return Command(update=written, goto="r_1_0_0_0_node" if state["_agentsmith_repeat_r_1_0_0"] < 3 else "r_1_0_0_done")


def r_1_0_retried(state: dict):
    return {}


def r_1_start(state: dict):
    return {"_agentsmith_repeat_r_1": 0}


def r_1_done(state: dict):
    return {}


def r_1_tick(state: dict):
    written = {"_agentsmith_repeat_r_1": state["_agentsmith_repeat_r_1"] + 1}
    state = {**state, **written}
    return Command(update=written, goto="r_1_0_node" if state["_agentsmith_repeat_r_1"] < 1 else "r_1_done")


def compile_r_0_0_0_1_0():
    builder = StateGraph(State, output_schema=Output_r_0_0_0_1_0)
    builder.add_node("r_0_0_0_1_0_0_node", r_0_0_0_1_0_0_node, cache_policy=CachePolicy())
    builder.add_node("r_0_0_0_1_0_done", r_0_0_0_1_0_done, defer=True)
    builder.add_node("r_0_0_0_1_0_start", r_0_0_0_1_0_start, destinations=('r_0_0_0_1_0_0_node', 'r_0_0_0_1_0_done'))
    builder.add_edge("r_0_0_0_1_0_0_node", "r_0_0_0_1_0_tick")
    builder.add_node("r_0_0_0_1_0_tick", r_0_0_0_1_0_tick, destinations=('r_0_0_0_1_0_0_node', 'r_0_0_0_1_0_done'))
    builder.add_edge(START, "r_0_0_0_1_0_start")
    builder.add_edge("r_0_0_0_1_0_done", END)
    graph = builder.compile(store=store, cache=cache, checkpointer=True)
    return graph


def compile_r_0_0_0():
    builder = StateGraph(State, output_schema=Output_r_0_0_0)
    builder.add_node("r_0_0_0_0_node", r_0_0_0_0_node)
    builder.add_node("r_0_0_0_1_node", graph_r_0_0_0_1_0, retry_policy=RetryPolicy(max_attempts=2, initial_interval=0, jitter=False, retry_on=Failure))
    builder.add_edge("r_0_0_0_1_node", "r_0_0_0_1_retried")
    builder.add_node("r_0_0_0_1_retried", r_0_0_0_1_retried, defer=True)
    builder.add_edge("r_0_0_0_0_node", "r_0_0_0_1_node")
    builder.add_edge(START, "r_0_0_0_0_node")
    builder.add_edge("r_0_0_0_1_retried", END)
    graph = builder.compile(store=store, cache=cache, checkpointer=True)
    return graph


def compile_r_1_0_0():
    builder = StateGraph(State, output_schema=Output_r_1_0_0)
    builder.add_node("r_1_0_0_0_node", r_1_0_0_0_0_node, retry_policy=RetryPolicy(max_attempts=3, initial_interval=0, jitter=False, retry_on=Failure))
    builder.add_edge("r_1_0_0_0_node", "r_1_0_0_0_retried")
    builder.add_node("r_1_0_0_0_retried", r_1_0_0_0_retried, defer=True)
    builder.add_node("r_1_0_0_start", r_1_0_0_start)
    builder.add_node("r_1_0_0_done", r_1_0_0_done, defer=True)
    builder.add_edge("r_1_0_0_start", "r_1_0_0_0_node")
    builder.add_edge("r_1_0_0_0_retried", "r_1_0_0_tick")
    builder.add_node("r_1_0_0_tick", r_1_0_0_tick, destinations=('r_1_0_0_0_node', 'r_1_0_0_done'))
    builder.add_edge(START, "r_1_0_0_start")
    builder.add_edge("r_1_0_0_done", END)
    graph = builder.compile(store=store, cache=cache, checkpointer=True)
    return graph


def compile_r(checkpointer=None):
    builder = StateGraph(State, output_schema=Output_r)
    builder.add_node("r_0_0_node", graph_r_0_0_0, retry_policy=RetryPolicy(max_attempts=2, initial_interval=0, jitter=False, retry_on=Failure))
    builder.add_edge("r_0_0_node", "r_0_0_retried")
    builder.add_node("r_0_0_retried", r_0_0_retried, defer=True)
    builder.add_node("r_0_1_0_node", r_0_1_0_node)
    builder.add_node("r_0_1_start", r_0_1_start)
    builder.add_node("r_0_1_done", r_0_1_done, defer=True)
    builder.add_edge("r_0_1_start", "r_0_1_0_node")
    builder.add_edge("r_0_1_0_node", "r_0_1_tick")
    builder.add_node("r_0_1_tick", r_0_1_tick, destinations=('r_0_1_0_node', 'r_0_1_done'))
    builder.add_edge("r_0_0_retried", "r_0_1_start")
    builder.add_node("r_1_0_node", graph_r_1_0_0, retry_policy=RetryPolicy(max_attempts=2, initial_interval=0, jitter=False, retry_on=Failure))
    builder.add_edge("r_1_0_node", "r_1_0_retried")
    builder.add_node("r_1_0_retried", r_1_0_retried, defer=True)
    builder.add_node("r_1_start", r_1_start)
    builder.add_node("r_1_done", r_1_done, defer=True)
    builder.add_edge("r_1_start", "r_1_0_node")
    builder.add_edge("r_1_0_retried", "r_1_tick")
    builder.add_node("r_1_tick", r_1_tick, destinations=('r_1_0_node', 'r_1_done'))
    builder.add_edge("r_0_1_done", "r_1_start")
    builder.add_edge(START, "r_0_0_node")
    builder.add_edge("r_1_done", END)
    graph = builder.compile(store=store, cache=cache, checkpointer=checkpointer)
    return graph


def build():
    """The application, as it is built at the start and again after a restart."""
    while connections:
        connections.pop().close()
    connections.append(sqlite3.connect(PATH, check_same_thread=False))
    saver = SqliteSaver(connections[-1])
    global graph_r_0_0_0_1_0, graph_r_0_0_0, graph_r_1_0_0
    graph_r_0_0_0_1_0 = compile_r_0_0_0_1_0()
    graph_r_0_0_0 = compile_r_0_0_0()
    graph_r_1_0_0 = compile_r_1_0_0()
    application = compile_r(checkpointer=saver)
    return application


def config(index, checkpoint=None):
    thread = {"thread_id": str(index), **({"checkpoint_id": checkpoint} if checkpoint else {})}
    return {"recursion_limit": 352, "max_concurrency": 4, "configurable": thread}


def snapshot(index):
    """The call's state as the checkpointer holds it, read the way the application is run."""
    return application.get_state(config(index))


def run(payload, index):
    """One invocation: a state, with the pauses it stopped at."""
    checkpoint = None
    if isinstance(payload, Command):
        checkpoint = snapshot(index).config["configurable"].get("checkpoint_id")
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


CALLS = [{'flag': True, 'x': 9007199254740993, 'x2': 66, 'x3': 9007199254740993}, {'flag': True, 'x': 9007199254740993, 'x2': 66, 'x3': 9007199254740993}, {'flag': True, 'x': 9007199254740993, 'x2': 66, 'x3': 9007199254740993}, {'flag': True, 'x': 9007199254740993, 'x2': 66, 'x3': 9007199254740993}]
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
                            asking = approved(item.value)
                            answers[item.id] = asking[1] if asking else reply(item.value["request"])
                    resume = Command(resume=answers)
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
ADDRESSES = [('shared', 'a')]
observed["heap"] = [[list(address), item.value["value"]] for address in ADDRESSES
                    if (item := store.get(address[:-1], address[-1])) is not None]
EXPECTED = {'outputs': [], 'failure': [0, ['r.0.0.0.1.0.0']], 'replies': {'r.0.0.0.0': 2}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
