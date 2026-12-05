# A test case of α-Smith on langgraph 1.2.18: finding.
# Observed: the run ends as ok, and differs from the expected one below.

import asyncio
import json
import os
import tempfile
from functools import reduce
from typing import Annotated, TypedDict

import aiosqlite
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, HumanInTheLoopMiddleware, ToolErrorMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, Overwrite, RetryPolicy, Send


REPLIES = {'r.1': [{'answer': [{'call': 'c0'}, {'call': 'c1'}, {'call': 'c2'}, {'call': 'c4'}, {'call': 'c3'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't0'}, {'args': {}, 'id': 'c2', 'name': 't1'}], [{'args': {}, 'id': 'c3', 'name': 't0'}, {'args': {}, 'id': 'c4', 'name': 't0'}]]}]}  # What the environment answers each node, in order, cycling.


seen: dict = {}  # The replies each node consumed.


class Failure(Exception):
    """A failure that the workflow raises by design, named after the node that raises it."""


def reply(uid):
    """A node's next reply: its k-th interaction with the environment gets its k-th reply."""
    seen[uid] = seen.get(uid, 0) + 1
    return REPLIES[uid][(seen[uid] - 1) % len(REPLIES[uid])]


class ToolFailure(Exception):
    """A tool that fails on its arguments; the agent loop answers it to the model as an error result."""


def collect(collected, reported):
    """A map's instance results; reporting None starts a new collection."""
    return [] if reported is None else [*collected, *reported]


def collected(collected, reports):
    """`collect` over a batch of reports, as a DeltaChannel reduces them."""
    for reported in reports:
        collected = collect(collected, reported)
    return collected


def visible(state):
    """A state's fields, without the channels that belong to the graph's own nodes."""
    return {key: value for key, value in state.items() if not key.startswith("_")}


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


def ended(events):
    """The root run's output and the pauses its stream reported, from LangChain's v2 events."""
    root = [event for event in events if not event["parent_ids"]]
    chunks = [event["data"]["chunk"] for event in root if event["event"] == "on_chain_stream"]
    interrupts = [item for chunk in chunks if isinstance(chunk, dict) for item in chunk.get("__interrupt__", ())]
    return paused(next((event["data"]["output"] for event in root if event["event"] == "on_chain_end"), None),
                  interrupts)


PATH = os.path.join(tempfile.mkdtemp(), "checkpoints.sqlite")
connections = []


async def connect():
    return AsyncSqliteSaver(await aiosqlite.connect(PATH))


def tool_r_0_1_1_0_0_0(*, p0: int) -> str:
    """Generated deterministic tool."""
    return str(p0)


def tool_r_0_1_1_1_0_0(*, p0: int=2147483647) -> bool:
    """Generated deterministic tool."""
    return p0 < p0


def r_1_t0() -> int:
    """Generated deterministic tool."""
    return -2 - 39


def r_1_t1() -> str:
    """Generated deterministic tool."""
    return str(4611686018427387904)


State = TypedDict("State", {"flag": bool, "flag2": bool, "x": int, "x2": int, "x3": int, "i": int, "text": str, "slot": int, "flag3": str, "j": int, "k": int, "_agentsmith_map_r_0_0": Annotated[list, collect], "_agentsmith_map_r_0_0_0": Annotated[list, collect], "_agentsmith_map_r_0_1_0": Annotated[list, collect], "_agentsmith_map_r_0_1_1_0_0": Annotated[list, collect], "_agentsmith_map_r_0_1_1_1_0": Annotated[list, collect]})
Output_r_0_0_0_0 = TypedDict("Output_r_0_0_0_0", {"x2": int})
Output_r_0_0_0 = TypedDict("Output_r_0_0_0", {"x2": int})
Output_r_0_1_0_0 = TypedDict("Output_r_0_1_0_0", {"i": int})
Output_r_0_1_1_0_0_0 = TypedDict("Output_r_0_1_1_0_0_0", {"text": str})
Output_r_0_1_1_0_0 = TypedDict("Output_r_0_1_1_0_0", {"text": str})
Output_r_0_1_1_1_0_0 = TypedDict("Output_r_0_1_1_1_0_0", {"flag": bool})
Output_r = TypedDict("Output_r", {"flag": bool, "flag2": bool, "x": int, "x2": int, "x3": int, "i": int, "text": str, "slot": int, "flag3": str})


def r_0_0_0_0_0_node(state: dict, runtime: Runtime):
    if state["flag"]:
        raise Failure("r.0.0.0.0.0")
    return {"x2": state["x2"]}


def r_0_0_0_0_retried(state: dict):
    return {}


def r_0_0_0_map(state: dict):
    return {"_agentsmith_map_r_0_0_0": Overwrite([])}


async def r_0_0_0_instance(state: dict):
    return {"_agentsmith_map_r_0_0_0": [(state["i"], await graph_r_0_0_0_0.ainvoke(state))]}


def r_0_0_0_combine(state: dict):
    updates = [update for _, update in sorted(state["_agentsmith_map_r_0_0_0"], key=lambda result: result[0])]
    return {"x2": reduce(lambda a, b: a + b, (update["x2"] for update in updates), 0), "_agentsmith_map_r_0_0_0": Overwrite([])}


def r_0_0_0_map_next(state: dict):
    count = max(0, min(state["x2"], 3))
    return [Send("r_0_0_0_instance", {**visible(state), "i": i}) for i in range(count)] or "r_0_0_0_combine"


def r_0_0_map(state: dict):
    return {"_agentsmith_map_r_0_0": Overwrite([])}


async def r_0_0_instance(state: dict):
    return {"_agentsmith_map_r_0_0": [(state["j"], await graph_r_0_0_0.ainvoke(state))]}


def r_0_0_combine(state: dict):
    updates = [update for _, update in sorted(state["_agentsmith_map_r_0_0"], key=lambda result: result[0])]
    return {"x2": reduce(lambda a, b: a + b, (update["x2"] for update in updates), 0), "_agentsmith_map_r_0_0": Overwrite([])}


def r_0_0_map_next(state: dict):
    count = max(0, min(state["x2"], 3))
    return [Send("r_0_0_instance", {**visible(state), "j": i}) for i in range(count)] or "r_0_0_combine"


def r_0_1_0_0_node(state: dict, runtime: Runtime):
    return {"i": state["i"] + 1}


def r_0_1_0_map(state: dict):
    return {"_agentsmith_map_r_0_1_0": Overwrite([])}


async def r_0_1_0_instance(state: dict):
    return {"_agentsmith_map_r_0_1_0": [(state["i"], await graph_r_0_1_0_0.ainvoke(state))]}


def r_0_1_0_combine(state: dict):
    updates = [update for _, update in sorted(state["_agentsmith_map_r_0_1_0"], key=lambda result: result[0])]
    return {"i": reduce(lambda a, b: a + b, (update["i"] for update in updates), 0), "_agentsmith_map_r_0_1_0": Overwrite([])}


def r_0_1_0_map_next(state: dict):
    count = max(0, min(state["x3"], 3))
    return [Send("r_0_1_0_instance", {**visible(state), "i": i}) for i in range(count)] or "r_0_1_0_combine"


def r_0_1_1_0_0_0_node(state: dict, runtime: Runtime):
    tool = StructuredTool.from_function(tool_r_0_1_1_0_0_0, name="tool_r_0_1_1_0_0_0")
    return {"text": tool.invoke({"p0": -9223372036854775808})}


def r_0_1_1_0_0_map(state: dict):
    return {"_agentsmith_map_r_0_1_1_0_0": Overwrite([])}


async def r_0_1_1_0_0_instance(state: dict):
    return {"_agentsmith_map_r_0_1_1_0_0": [(state["i"], await graph_r_0_1_1_0_0_0.ainvoke(state))]}


def r_0_1_1_0_0_combine(state: dict):
    updates = [update for _, update in sorted(state["_agentsmith_map_r_0_1_1_0_0"], key=lambda result: result[0])]
    return {"text": reduce(lambda a, b: a + b, (update["text"] for update in updates), ""), "_agentsmith_map_r_0_1_1_0_0": Overwrite([])}


def r_0_1_1_0_0_map_next(state: dict):
    count = max(0, min(state["x3"], 3))
    return [Send("r_0_1_1_0_0_instance", {**visible(state), "i": i}) for i in range(count)] or "r_0_1_1_0_0_combine"


def r_0_1_1_0_retried(state: dict):
    return {}


def r_0_1_1_1_0_0_node(state: dict, runtime: Runtime):
    tool = StructuredTool.from_function(tool_r_0_1_1_1_0_0, name="tool_r_0_1_1_1_0_0")
    return {"flag": tool.invoke({})}


def r_0_1_1_1_0_map(state: dict):
    return {"_agentsmith_map_r_0_1_1_1_0": Overwrite([])}


async def r_0_1_1_1_0_instance(state: dict):
    return {"_agentsmith_map_r_0_1_1_1_0": [(state["k"], await graph_r_0_1_1_1_0_0.ainvoke(state))]}


def r_0_1_1_1_0_combine(state: dict):
    updates = [update for _, update in sorted(state["_agentsmith_map_r_0_1_1_1_0"], key=lambda result: result[0])]
    return {"flag": reduce(lambda a, b: a or b, (update["flag"] for update in updates), False), "_agentsmith_map_r_0_1_1_1_0": Overwrite([])}


def r_0_1_1_1_0_map_next(state: dict):
    count = max(0, min(state["x"], 3))
    return [Send("r_0_1_1_1_0_instance", {**visible(state), "k": i}) for i in range(count)] or "r_0_1_1_1_0_combine"


def r_0_1_1_1_1_node(state: dict, runtime: Runtime):
    return {"slot": -7}


def r_0_1_1_1_fork(state: dict):
    return {}


def r_0_1_1_1_join(state: dict):
    return {}


def r_0_1_1_fork(state: dict):
    return {}


def r_0_1_1_join(state: dict):
    return {}


def r_0_1_fork(state: dict):
    return {}


def r_0_1_join(state: dict):
    return {}


def r_0_fork(state: dict):
    return {}


def r_0_join(state: dict):
    return {}


async def r_1_node(state: dict, runtime: Runtime):
    script = REPLIES["r.1"][seen.get("r.1", 0) % len(REPLIES["r.1"])]
    model = Scripted(turns=script["turns"], answer=script["answer"], returns={'t0': 'int', 't1': 'str'})
    agent = created_agent(model, [StructuredTool.from_function(r_1_t0, name="t0"), StructuredTool.from_function(r_1_t1, name="t1")], interceptor("shift_int", {'t0': 'int', 't1': 'str'}), ("per_call", "r.1"))
    prompt = HumanMessage(json.dumps({"flag2": state["flag2"], "slot": state["slot"]}, ensure_ascii=False, sort_keys=True))
    result = await agent.ainvoke({"messages": [prompt]})
    seen["r.1"] = seen.get("r.1", 0) + 1
    answer = result["messages"][-1].content  # Text, or the text blocks of a streamed answer.
    return {"flag3": answer if isinstance(answer, str) else "".join(block["text"] for block in answer)}


def compile_r_0_0_0_0():
    builder = StateGraph(State, output_schema=Output_r_0_0_0_0)
    builder.add_node("r_0_0_0_0_node", r_0_0_0_0_0_node, retry_policy=RetryPolicy(max_attempts=2, initial_interval=0, jitter=False, retry_on=Failure))
    builder.add_edge("r_0_0_0_0_node", "r_0_0_0_0_retried")
    builder.add_node("r_0_0_0_0_retried", r_0_0_0_0_retried, defer=True)
    builder.add_edge(START, "r_0_0_0_0_node")
    builder.add_edge("r_0_0_0_0_retried", END)
    graph = builder.compile()
    graph.step_timeout = 3600
    return graph


def compile_r_0_0_0():
    builder = StateGraph(State, output_schema=Output_r_0_0_0)
    builder.add_node("r_0_0_0_map", r_0_0_0_map)
    builder.add_node("r_0_0_0_instance", r_0_0_0_instance)
    builder.add_node("r_0_0_0_combine", r_0_0_0_combine, defer=True)
    builder.add_conditional_edges("r_0_0_0_map", r_0_0_0_map_next, ['r_0_0_0_instance', 'r_0_0_0_combine'])
    builder.add_edge("r_0_0_0_instance", "r_0_0_0_combine")
    builder.add_edge(START, "r_0_0_0_map")
    builder.add_edge("r_0_0_0_combine", END)
    graph = builder.compile()
    graph.step_timeout = 3600
    return graph


def compile_r_0_1_0_0():
    builder = StateGraph(State, output_schema=Output_r_0_1_0_0)
    builder.add_node("r_0_1_0_0_node", r_0_1_0_0_node)
    builder.add_edge(START, "r_0_1_0_0_node")
    builder.add_edge("r_0_1_0_0_node", END)
    graph = builder.compile()
    graph.step_timeout = 3600
    return graph


def compile_r_0_1_1_0_0_0():
    builder = StateGraph(State, output_schema=Output_r_0_1_1_0_0_0)
    builder.add_node("r_0_1_1_0_0_0_node", r_0_1_1_0_0_0_node)
    builder.add_edge(START, "r_0_1_1_0_0_0_node")
    builder.add_edge("r_0_1_1_0_0_0_node", END)
    graph = builder.compile()
    graph.step_timeout = 3600
    return graph


def compile_r_0_1_1_0_0():
    builder = StateGraph(State, output_schema=Output_r_0_1_1_0_0)
    builder.add_node("r_0_1_1_0_0_map", r_0_1_1_0_0_map)
    builder.add_node("r_0_1_1_0_0_instance", r_0_1_1_0_0_instance)
    builder.add_node("r_0_1_1_0_0_combine", r_0_1_1_0_0_combine, defer=True)
    builder.add_conditional_edges("r_0_1_1_0_0_map", r_0_1_1_0_0_map_next, ['r_0_1_1_0_0_instance', 'r_0_1_1_0_0_combine'])
    builder.add_edge("r_0_1_1_0_0_instance", "r_0_1_1_0_0_combine")
    builder.add_edge(START, "r_0_1_1_0_0_map")
    builder.add_edge("r_0_1_1_0_0_combine", END)
    graph = builder.compile()
    graph.step_timeout = 3600
    return graph


def compile_r_0_1_1_1_0_0():
    builder = StateGraph(State, output_schema=Output_r_0_1_1_1_0_0)
    builder.add_node("r_0_1_1_1_0_0_node", r_0_1_1_1_0_0_node)
    builder.add_edge(START, "r_0_1_1_1_0_0_node")
    builder.add_edge("r_0_1_1_1_0_0_node", END)
    graph = builder.compile()
    graph.step_timeout = 3600
    return graph


def compile_r(checkpointer=None):
    builder = StateGraph(State, output_schema=Output_r)
    builder.add_node("r_0_0_map", r_0_0_map)
    builder.add_node("r_0_0_instance", r_0_0_instance)
    builder.add_node("r_0_0_combine", r_0_0_combine, defer=True)
    builder.add_conditional_edges("r_0_0_map", r_0_0_map_next, ['r_0_0_instance', 'r_0_0_combine'])
    builder.add_edge("r_0_0_instance", "r_0_0_combine")
    builder.add_node("r_0_1_0_map", r_0_1_0_map)
    builder.add_node("r_0_1_0_instance", r_0_1_0_instance)
    builder.add_node("r_0_1_0_combine", r_0_1_0_combine, defer=True)
    builder.add_conditional_edges("r_0_1_0_map", r_0_1_0_map_next, ['r_0_1_0_instance', 'r_0_1_0_combine'])
    builder.add_edge("r_0_1_0_instance", "r_0_1_0_combine")
    builder.add_node("r_0_1_1_0_node", graph_r_0_1_1_0_0, retry_policy=RetryPolicy(max_attempts=3, initial_interval=0, jitter=False, retry_on=Failure))
    builder.add_edge("r_0_1_1_0_node", "r_0_1_1_0_retried")
    builder.add_node("r_0_1_1_0_retried", r_0_1_1_0_retried, defer=True)
    builder.add_node("r_0_1_1_1_0_map", r_0_1_1_1_0_map)
    builder.add_node("r_0_1_1_1_0_instance", r_0_1_1_1_0_instance)
    builder.add_node("r_0_1_1_1_0_combine", r_0_1_1_1_0_combine, defer=True)
    builder.add_conditional_edges("r_0_1_1_1_0_map", r_0_1_1_1_0_map_next, ['r_0_1_1_1_0_instance', 'r_0_1_1_1_0_combine'])
    builder.add_edge("r_0_1_1_1_0_instance", "r_0_1_1_1_0_combine")
    builder.add_node("r_0_1_1_1_1_node", r_0_1_1_1_1_node)
    builder.add_node("r_0_1_1_1_fork", r_0_1_1_1_fork)
    builder.add_node("r_0_1_1_1_join", r_0_1_1_1_join, defer=True)
    builder.add_edge("r_0_1_1_1_fork", "r_0_1_1_1_0_map")
    builder.add_edge("r_0_1_1_1_fork", "r_0_1_1_1_1_node")
    builder.add_edge(['r_0_1_1_1_0_combine', 'r_0_1_1_1_1_node'], "r_0_1_1_1_join")
    builder.add_node("r_0_1_1_fork", r_0_1_1_fork)
    builder.add_node("r_0_1_1_join", r_0_1_1_join, defer=True)
    builder.add_edge("r_0_1_1_fork", "r_0_1_1_0_node")
    builder.add_edge("r_0_1_1_fork", "r_0_1_1_1_fork")
    builder.add_edge(['r_0_1_1_0_retried', 'r_0_1_1_1_join'], "r_0_1_1_join")
    builder.add_node("r_0_1_fork", r_0_1_fork)
    builder.add_node("r_0_1_join", r_0_1_join, defer=True)
    builder.add_edge("r_0_1_fork", "r_0_1_0_map")
    builder.add_edge("r_0_1_fork", "r_0_1_1_fork")
    builder.add_edge(['r_0_1_0_combine', 'r_0_1_1_join'], "r_0_1_join")
    builder.add_node("r_0_fork", r_0_fork)
    builder.add_node("r_0_join", r_0_join, defer=True)
    builder.add_edge("r_0_fork", "r_0_0_map")
    builder.add_edge("r_0_fork", "r_0_1_fork")
    builder.add_edge(['r_0_0_combine', 'r_0_1_join'], "r_0_join")
    builder.add_node("r_1_node", r_1_node)
    builder.add_edge("r_0_join", "r_1_node")
    builder.add_edge(START, "r_0_fork")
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
    global graph_r_0_0_0_0, graph_r_0_0_0, graph_r_0_1_0_0, graph_r_0_1_1_0_0_0, graph_r_0_1_1_0_0, graph_r_0_1_1_1_0_0
    graph_r_0_0_0_0 = compile_r_0_0_0_0()
    graph_r_0_0_0 = compile_r_0_0_0()
    graph_r_0_1_0_0 = compile_r_0_1_0_0()
    graph_r_0_1_1_0_0_0 = compile_r_0_1_1_0_0_0()
    graph_r_0_1_1_0_0 = compile_r_0_1_1_0_0()
    graph_r_0_1_1_1_0_0 = compile_r_0_1_1_1_0_0()
    application = compile_r(checkpointer=saver)
    application.step_timeout = 3600
    return application


def config(index, checkpoint=None):
    thread = {"thread_id": str(index), **({"checkpoint_id": checkpoint} if checkpoint else {})}
    return {"recursion_limit": 304, "max_concurrency": 1, "configurable": thread}


def snapshot(index):
    """The call's state as the checkpointer holds it, read the way the application is run."""
    return loop.run(application.aget_state(config(index)))


def run(payload, index):
    """One invocation: a state, with the pauses it stopped at."""
    checkpoint = None
    if isinstance(payload, Command):
        checkpoint = snapshot(index).config["configurable"].get("checkpoint_id")

    async def chunks():
        return [chunk async for chunk in application.astream_events(payload, config(index, checkpoint), durability="sync", interrupt_after="*", output_keys=application.output_channels, version="v2")]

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


CALLS = [{'flag': False, 'flag2': True, 'x': -91, 'x2': 9007199254740993, 'x3': 1}, {'flag': False, 'flag2': True, 'x': -91, 'x2': 9007199254740993, 'x3': 1}, {'flag': False, 'flag2': True, 'x': -91, 'x2': 9007199254740993, 'x3': 1}]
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
                    interrupts = snapshot(index).interrupts
                    if interrupts:
                        answers = {}
                        for item in interrupts:
                            if item.id not in answers:
                                asking = approved(item.value)
                                answers[item.id] = asking[1] if asking else reply(item.value["request"])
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
EXPECTED = {'outputs': [{'flag': False, 'flag2': True, 'x': -91, 'x2': 81064793292668937, 'x3': 1, 'i': 1, 'text': '-9223372036854775808', 'slot': -7, 'flag3': '[-41, -41, "4611686018427387904", -41, -41]'}, {'flag': False, 'flag2': True, 'x': -91, 'x2': 81064793292668937, 'x3': 1, 'i': 1, 'text': '-9223372036854775808', 'slot': -7, 'flag3': '[-41, -41, "4611686018427387904", -41, -41]'}, {'flag': False, 'flag2': True, 'x': -91, 'x2': 81064793292668937, 'x3': 1, 'i': 1, 'text': '-9223372036854775808', 'slot': -7, 'flag3': '[-41, -41, "4611686018427387904", -41, -41]'}], 'failure': None, 'replies': {'r.1': 3}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
