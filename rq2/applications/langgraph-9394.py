# A test case of α-Smith on langgraph 1.2.18: inconclusive.
# Observed: agentsmith.execution.Stalled: no CPU progress for 2.0 s

import json
import os
import sqlite3
import tempfile
from functools import reduce
from typing import Annotated, TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, HumanInTheLoopMiddleware, ToolErrorMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.cache.memory import InMemoryCache
from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import CachePolicy, Command, Send


REPLIES = {'r.1': [{'answer': [{'field': 'flag'}, {'field': 'flag'}], 'turns': []}, {'answer': [{'call': 'c2'}, {'call': 'c4'}, {'call': 'c0'}, {'call': 'c3'}, {'call': 'c1'}, {'call': 'c5'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't1'}, {'args': {}, 'id': 'c2', 'name': 't1'}], [{'args': {}, 'id': 'c3', 'name': 't0'}, {'args': {}, 'id': 'c4', 'name': 't0'}, {'args': {}, 'id': 'c5', 'name': 't1'}]]}, {'answer': [{'call': 'c2'}, {'call': 'c0'}, {'call': 'c1'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't1'}, {'args': {}, 'id': 'c1', 'name': 't1'}, {'args': {}, 'id': 'c2', 'name': 't1'}]]}]}  # What the environment answers each node, in order, cycling.


seen: dict = {}  # The replies each node consumed.


class Failure(Exception):
    """A failure that the workflow raises by design, named after the node that raises it."""


def reply(uid):
    """A node's next reply: its k-th interaction with the environment gets its k-th reply."""
    seen[uid] = seen.get(uid, 0) + 1
    return REPLIES[uid][(seen[uid] - 1) % len(REPLIES[uid])]


class ToolFailure(Exception):
    """A tool that fails on its arguments; the agent loop answers it to the model as an error result."""


class Masked:
    """The application's cipher for EncryptedSerializer: bytes masked with a fixed key."""

    def encrypt(self, plaintext):
        return "masked", bytes(byte ^ 0x5A for byte in plaintext)

    def decrypt(self, ciphername, ciphertext):
        return bytes(byte ^ 0x5A for byte in ciphertext)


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


def final(chunks):
    """The final state of a stream, with the pauses its chunks carried: only the root's values carry the state."""
    states = []
    for chunk in chunks:
        if isinstance(chunk, dict):  # Under version v2, a part names its mode, namespace and data.
            namespace, mode, data = chunk["ns"], chunk["type"], chunk["data"]
            data = paused(data, chunk.get("interrupts")) if mode == "values" else data
        else:
            namespace, mode, data = chunk if len(chunk) == 3 else ((), *chunk)
        if mode == "values" and not namespace:
            states.append(data)
    state, interrupts = None, []
    for position, chunk in enumerate(states):
        if chunk is None and position == 0:  # A resumed entrypoint first streams its still-empty return value.
            continue
        interrupts.extend(chunk.get("__interrupt__", ()))
        state = {key: value for key, value in chunk.items() if key != "__interrupt__"}
    if state is None:
        return {"__interrupt__": interrupts} if interrupts else None
    return {**state, "__interrupt__": interrupts} if interrupts else state


cache = InMemoryCache()
PATH = os.path.join(tempfile.mkdtemp(), "checkpoints.sqlite")
connections = []


def tool_r_0_1_0(*, p0: int) -> bool:
    """Generated deterministic tool."""
    return 26 == p0


def r_1_t0() -> int:
    """Generated deterministic tool."""
    return len('"')


def r_1_t1() -> str:
    """Generated deterministic tool."""
    return str(-63)


State = TypedDict("State", {"flag": bool, "flag2": bool, "text": str, "x": int, "x2": int, "label": str, "_agentsmith_loop_r_0_0": int, "j": int, "_agentsmith_map_r_0_0_0_1": Annotated[list, collect]})
Output_r_0_0_0_1_0 = TypedDict("Output_r_0_0_0_1_0", {"x": int})
Output_r = TypedDict("Output_r", {"flag": bool, "flag2": bool, "text": str, "x": int, "x2": int, "label": str})


def r_0_0_0_0_0_node(state: dict, runtime: Runtime):
    return {"x": state["x"] + 0}


def r_0_0_0_0_1_0_node(state: dict, runtime: Runtime):
    if state["flag2"]:
        raise Failure("r.0.0.0.0.1.0")
    return {"x": state["x"]}


def r_0_0_0_0_1_1_node(state: dict, runtime: Runtime):
    return {"x": 0}


def r_0_0_0_0_join(state: dict):
    return {}


def r_0_0_0_0_choose(state: dict):
    written = {}
    state = {**state, **written}
    return Command(update=written, goto="r_0_0_0_0_0_node" if state["flag2"] else "r_0_0_0_0_1_0_node")


def r_0_0_0_1_0_node(state: dict, runtime: Runtime):
    if state["flag"]:
        raise Failure("r.0.0.0.1.0")
    return {"x": state["x"]}


def r_0_0_0_1_map(state: dict):
    return {"_agentsmith_map_r_0_0_0_1": None}


def r_0_0_0_1_instance(state: dict):
    return {"_agentsmith_map_r_0_0_0_1": [(state["j"], graph_r_0_0_0_1_0.invoke(state))]}


def r_0_0_0_1_combine(state: dict):
    updates = [update for _, update in sorted(state["_agentsmith_map_r_0_0_0_1"], key=lambda result: result[0])]
    return {"x": reduce(lambda a, b: a + b, (update["x"] for update in updates), 0), "_agentsmith_map_r_0_0_0_1": None}


def r_0_0_0_1_map_next(state: dict):
    count = max(0, min(state["x"], 3))
    return [Send("r_0_0_0_1_instance", {**visible(state), "j": i}) for i in range(count)] or "r_0_0_0_1_combine"


def r_0_0_done(state: dict):
    return {}


def r_0_0_start(state: dict):
    written = {"_agentsmith_loop_r_0_0": 0}
    state = {**state, **written}
    return Command(update=written, goto="r_0_0_0_0_choose" if state["_agentsmith_loop_r_0_0"] < 1 and state["flag"] else "r_0_0_done")


def r_0_0_tick(state: dict):
    written = {"_agentsmith_loop_r_0_0": state["_agentsmith_loop_r_0_0"] + 1}
    state = {**state, **written}
    return Command(update=written, goto="r_0_0_0_0_choose" if state["_agentsmith_loop_r_0_0"] < 1 and state["flag"] else "r_0_0_done")


def r_0_1_0_node(state: dict, runtime: Runtime):
    tool = StructuredTool.from_function(tool_r_0_1_0, name="tool_r_0_1_0")
    return {"flag": tool.invoke({"p0": state["x"]})}


def r_0_1_1_node(state: dict, runtime: Runtime):
    return {"x": state["x"] + 0}


def r_1_node(state: dict, runtime: Runtime):
    script = REPLIES["r.1"][seen.get("r.1", 0) % len(REPLIES["r.1"])]
    model = Streaming(turns=script["turns"], answer=script["answer"], returns={'t0': 'int', 't1': 'str'})
    agent = created_agent(model, [StructuredTool.from_function(r_1_t0, name="t0"), StructuredTool.from_function(r_1_t1, name="t1")], interceptor("forward", {'t0': 'int', 't1': 'str'}), ("per_call", "r.1"))
    prompt = HumanMessage(json.dumps({"flag": state["flag"], "x2": state["x2"]}, ensure_ascii=False, sort_keys=True))
    result = agent.invoke({"messages": [prompt]})
    seen["r.1"] = seen.get("r.1", 0) + 1
    answer = result["messages"][-1].content  # Text, or the text blocks of a streamed answer.
    return {"label": answer if isinstance(answer, str) else "".join(block["text"] for block in answer)}


def compile_r_0_0_0_1_0():
    builder = StateGraph(State, output_schema=Output_r_0_0_0_1_0)
    builder.add_node("r_0_0_0_1_0_node", r_0_0_0_1_0_node, cache_policy=CachePolicy())
    builder.add_edge(START, "r_0_0_0_1_0_node")
    builder.add_edge("r_0_0_0_1_0_node", END)
    graph = builder.compile(cache=cache, checkpointer=False)
    graph.step_timeout = 3600
    return graph


def compile_r(checkpointer=None):
    builder = StateGraph(State, output_schema=Output_r)
    builder.add_node("r_0_0_0_0_0_node", r_0_0_0_0_0_node, cache_policy=CachePolicy())
    builder.add_node("r_0_0_0_0_1_0_node", r_0_0_0_0_1_0_node, cache_policy=CachePolicy())
    builder.add_node("r_0_0_0_0_1_1_node", r_0_0_0_0_1_1_node, cache_policy=CachePolicy())
    builder.add_edge("r_0_0_0_0_1_0_node", "r_0_0_0_0_1_1_node")
    builder.add_node("r_0_0_0_0_join", r_0_0_0_0_join)
    builder.add_node("r_0_0_0_0_choose", r_0_0_0_0_choose, destinations=('r_0_0_0_0_0_node', 'r_0_0_0_0_1_0_node'))
    builder.add_edge("r_0_0_0_0_0_node", "r_0_0_0_0_join")
    builder.add_edge("r_0_0_0_0_1_1_node", "r_0_0_0_0_join")
    builder.add_node("r_0_0_0_1_map", r_0_0_0_1_map)
    builder.add_node("r_0_0_0_1_instance", r_0_0_0_1_instance)
    builder.add_node("r_0_0_0_1_combine", r_0_0_0_1_combine)
    builder.add_conditional_edges("r_0_0_0_1_map", r_0_0_0_1_map_next, ['r_0_0_0_1_instance', 'r_0_0_0_1_combine'])
    builder.add_edge("r_0_0_0_1_instance", "r_0_0_0_1_combine")
    builder.add_edge("r_0_0_0_0_join", "r_0_0_0_1_map")
    builder.add_node("r_0_0_done", r_0_0_done)
    builder.add_node("r_0_0_start", r_0_0_start, destinations=('r_0_0_0_0_choose', 'r_0_0_done'))
    builder.add_edge("r_0_0_0_1_combine", "r_0_0_tick")
    builder.add_node("r_0_0_tick", r_0_0_tick, destinations=('r_0_0_0_0_choose', 'r_0_0_done'))
    builder.add_node("r_0_1_0_node", r_0_1_0_node, cache_policy=CachePolicy())
    builder.add_node("r_0_1_1_node", r_0_1_1_node, cache_policy=CachePolicy())
    builder.add_edge("r_0_1_0_node", "r_0_1_1_node")
    builder.add_edge("r_0_0_done", "r_0_1_0_node")
    builder.add_node("r_1_node", r_1_node)
    builder.add_edge("r_0_1_1_node", "r_1_node")
    builder.add_edge(START, "r_0_0_start")
    builder.add_edge("r_1_node", END)
    graph = builder.compile(cache=cache, checkpointer=checkpointer)
    graph.step_timeout = 3600
    return graph


def build():
    """The application, as it is built at the start and again after a restart."""
    while connections:
        connections.pop().close()
    connections.append(sqlite3.connect(PATH, check_same_thread=False))
    saver = SqliteSaver(connections[-1], serde=EncryptedSerializer(Masked()))
    global graph_r_0_0_0_1_0
    graph_r_0_0_0_1_0 = compile_r_0_0_0_1_0()
    application = compile_r(checkpointer=saver)
    application.step_timeout = 3600
    return application


def config(index, checkpoint=None):
    thread = {"thread_id": str(index), **({"checkpoint_id": checkpoint} if checkpoint else {})}
    return {"recursion_limit": 256, "max_concurrency": 1, "configurable": thread}


def snapshot(index):
    """The call's state as the checkpointer holds it, read the way the application is run."""
    return application.get_state(config(index))


def run(payload, index):
    """One invocation: a state, with the pauses it stopped at."""
    checkpoint = None
    if isinstance(payload, Command):
        checkpoint = snapshot(index).config["configurable"].get("checkpoint_id")
    return final(application.stream(payload, config(index, checkpoint), durability="sync", interrupt_after="*", output_keys=application.output_channels, stream_mode=['values', 'updates', 'messages', 'custom', 'debug', 'tasks', 'checkpoints'], subgraphs=True, version="v2"))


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


CALLS = [{'flag': True, 'flag2': False, 'text': '</s>', 'x': 3, 'x2': -1}]
RESUMES = 1  # How often a failed call is resumed.
RESUMABLE = ['r.0.0.0.0.1.0', 'r.0.0.0.1.0']  # The failures that a call is resumed from.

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
EXPECTED = {'outputs': [{'flag': False, 'flag2': False, 'text': '</s>', 'x': 0, 'x2': -1, 'label': '[false, false]'}], 'failure': None, 'replies': {'r.1': 1}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
