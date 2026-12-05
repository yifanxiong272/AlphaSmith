# A test case of α-Smith on langgraph 1.2.18: finding.
# Observed: agentsmith.contracts.SchemaViolation: r.1.1.0: map instance update: missing ['flag2']

import asyncio
import json
from functools import reduce
from typing import Annotated, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import StructuredTool
from langgraph.cache.memory import InMemoryCache
from langgraph.channels.delta import DeltaChannel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.runtime import Runtime
from langgraph.types import CachePolicy, Command, Send, TimeoutPolicy


REPLIES = {'r.0': [{'answer': [{'call': 'c1'}, {'call': 'c0'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't0'}]]}, {'answer': [], 'turns': []}, {'answer': [{'field': 'x'}, {'call': 'c0'}, {'call': 'c1'}, {'field': 'x'}, {'call': 'c2'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}], [{'args': {'p0': 20}, 'id': 'c1', 'name': 't1'}, {'args': {}, 'id': 'c2', 'name': 't0'}]]}], 'r.1.0.1': [False, True]}  # What the environment answers each node, in order, cycling.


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
TIMEOUT = TimeoutPolicy(idle_timeout=3600)  # Never reached.
saver = InMemorySaver(serde=EncryptedSerializer(Masked()))


def r_0_t0() -> bool:
    """Generated deterministic tool."""
    return not True


def r_0_t1(*, p0: int) -> bool:
    """Generated deterministic tool."""
    return p0 == 64


State = TypedDict("State", {"flag": bool, "x": int, "slot": str, "x2": str, "flag2": str, "k": int, "j": int, "i": int, "_agentsmith_map_r_1_1": Annotated[list, DeltaChannel(collected)], "_agentsmith_map_r_1_1_0": Annotated[list, DeltaChannel(collected)], "_agentsmith_map_r_1_1_0_0": Annotated[list, DeltaChannel(collected)]})
Output_r_1_1_0_0_0 = TypedDict("Output_r_1_1_0_0_0", {"flag2": str})
Output_r_1_1_0_0 = TypedDict("Output_r_1_1_0_0", {"flag2": str})
Output_r_1_1_0 = TypedDict("Output_r_1_1_0", {"flag2": str})
Output_r = TypedDict("Output_r", {"flag": bool, "x": int, "slot": str, "x2": str, "flag2": str})


async def r_0_node(state: dict, runtime: Runtime):
    script = REPLIES["r.0"][seen.get("r.0", 0) % len(REPLIES["r.0"])]
    model = Streaming(turns=script["turns"], answer=script["answer"], returns={'t0': 'bool', 't1': 'bool'})
    agent = agent_graph(model, [StructuredTool.from_function(r_0_t0, name="t0"), StructuredTool.from_function(r_0_t1, name="t1")], interceptor("shift_int", {'t0': 'bool', 't1': 'bool'}), None)
    prompt = HumanMessage(json.dumps({"x": state["x"]}, ensure_ascii=False, sort_keys=True))
    result = await agent.ainvoke({"messages": [prompt]})
    seen["r.0"] = seen.get("r.0", 0) + 1
    answer = result["messages"][-1].content  # Text, or the text blocks of a streamed answer.
    return {"slot": answer if isinstance(answer, str) else "".join(block["text"] for block in answer)}


async def r_1_0_0_node(state: dict, runtime: Runtime):
    return {"x2": str(state["x"])}


async def r_1_0_1_node(state: dict, runtime: Runtime):
    if reply("r.1.0.1"):
        raise Failure("r.1.0.1")
    return {"x": state["x"]}


def r_1_0_fork(state: dict):
    return {}


def r_1_0_join(state: dict):
    return {}


async def r_1_1_0_0_0_node(state: dict, runtime: Runtime):
    return {"flag2": str(state["x"])}


def r_1_1_0_0_map(state: dict):
    return {"_agentsmith_map_r_1_1_0_0": None}


async def r_1_1_0_0_instance(state: dict):
    return {"_agentsmith_map_r_1_1_0_0": [(state["i"], await graph_r_1_1_0_0_0.ainvoke(state))]}


def r_1_1_0_0_combine(state: dict):
    updates = [update for _, update in sorted(state["_agentsmith_map_r_1_1_0_0"], key=lambda result: result[0])]
    return {"flag2": reduce(lambda a, b: a + b, (update["flag2"] for update in updates), ""), "_agentsmith_map_r_1_1_0_0": None}


def r_1_1_0_0_map_next(state: dict):
    count = max(0, min(state["k"], 3))
    return [Send("r_1_1_0_0_instance", {**visible(state), "i": i}) for i in range(count)] or "r_1_1_0_0_combine"


def r_1_1_0_map(state: dict):
    return {"_agentsmith_map_r_1_1_0": None}


async def r_1_1_0_instance(state: dict):
    return {"_agentsmith_map_r_1_1_0": [(state["j"], await graph_r_1_1_0_0.ainvoke(state))]}


def r_1_1_0_combine(state: dict):
    updates = [update for _, update in sorted(state["_agentsmith_map_r_1_1_0"], key=lambda result: result[0])]
    return {"flag2": reduce(lambda a, b: a + b, (update["flag2"] for update in updates), ""), "_agentsmith_map_r_1_1_0": None}


def r_1_1_0_map_next(state: dict):
    count = max(0, min(state["x"], 3))
    return [Send("r_1_1_0_instance", {**visible(state), "j": i}) for i in range(count)] or "r_1_1_0_combine"


def r_1_1_map(state: dict):
    return {"_agentsmith_map_r_1_1": None}


async def r_1_1_instance(state: dict):
    return {"_agentsmith_map_r_1_1": [(state["k"], await graph_r_1_1_0.ainvoke(state))]}


def r_1_1_combine(state: dict):
    updates = [update for _, update in sorted(state["_agentsmith_map_r_1_1"], key=lambda result: result[0])]
    return {"flag2": reduce(lambda a, b: a + b, (update["flag2"] for update in updates), ""), "_agentsmith_map_r_1_1": None}


def r_1_1_map_next(state: dict):
    count = max(0, min(state["x"], 3))
    return [Send("r_1_1_instance", {**visible(state), "k": i}) for i in range(count)] or "r_1_1_combine"


def r_1_fork(state: dict):
    return {}


def r_1_join(state: dict):
    return {}


def compile_r_1_1_0_0_0():
    builder = StateGraph(State, output_schema=Output_r_1_1_0_0_0)
    builder.add_node("r_1_1_0_0_0_node", r_1_1_0_0_0_node, cache_policy=CachePolicy(), timeout=TIMEOUT)
    builder.add_edge(START, "r_1_1_0_0_0_node")
    builder.add_edge("r_1_1_0_0_0_node", END)
    graph = builder.compile(cache=cache)
    graph.step_timeout = 3600
    return graph


def compile_r_1_1_0_0():
    builder = StateGraph(State, output_schema=Output_r_1_1_0_0)
    builder.add_node("r_1_1_0_0_map", r_1_1_0_0_map)
    builder.add_node("r_1_1_0_0_instance", r_1_1_0_0_instance, timeout=TIMEOUT)
    builder.add_node("r_1_1_0_0_combine", r_1_1_0_0_combine)
    builder.add_conditional_edges("r_1_1_0_0_map", r_1_1_0_0_map_next, ['r_1_1_0_0_instance', 'r_1_1_0_0_combine'])
    builder.add_edge("r_1_1_0_0_instance", "r_1_1_0_0_combine")
    builder.add_edge(START, "r_1_1_0_0_map")
    builder.add_edge("r_1_1_0_0_combine", END)
    graph = builder.compile(cache=cache)
    graph.step_timeout = 3600
    return graph


def compile_r_1_1_0():
    builder = StateGraph(State, output_schema=Output_r_1_1_0)
    builder.add_node("r_1_1_0_map", r_1_1_0_map)
    builder.add_node("r_1_1_0_instance", r_1_1_0_instance, timeout=TIMEOUT)
    builder.add_node("r_1_1_0_combine", r_1_1_0_combine)
    builder.add_conditional_edges("r_1_1_0_map", r_1_1_0_map_next, ['r_1_1_0_instance', 'r_1_1_0_combine'])
    builder.add_edge("r_1_1_0_instance", "r_1_1_0_combine")
    builder.add_edge(START, "r_1_1_0_map")
    builder.add_edge("r_1_1_0_combine", END)
    graph = builder.compile(cache=cache)
    graph.step_timeout = 3600
    return graph


def compile_r(checkpointer=None):
    builder = StateGraph(State, output_schema=Output_r)
    builder.add_node("r_0_node", r_0_node, timeout=TIMEOUT)
    builder.add_node("r_1_0_0_node", r_1_0_0_node, cache_policy=CachePolicy(), timeout=TIMEOUT)
    builder.add_node("r_1_0_1_node", r_1_0_1_node, timeout=TIMEOUT)
    builder.add_node("r_1_0_fork", r_1_0_fork)
    builder.add_node("r_1_0_join", r_1_0_join)
    builder.add_edge("r_1_0_fork", "r_1_0_0_node")
    builder.add_edge("r_1_0_fork", "r_1_0_1_node")
    builder.add_edge(['r_1_0_0_node', 'r_1_0_1_node'], "r_1_0_join")
    builder.add_node("r_1_1_map", r_1_1_map)
    builder.add_node("r_1_1_instance", r_1_1_instance, timeout=TIMEOUT)
    builder.add_node("r_1_1_combine", r_1_1_combine)
    builder.add_conditional_edges("r_1_1_map", r_1_1_map_next, ['r_1_1_instance', 'r_1_1_combine'])
    builder.add_edge("r_1_1_instance", "r_1_1_combine")
    builder.add_node("r_1_fork", r_1_fork)
    builder.add_node("r_1_join", r_1_join)
    builder.add_edge("r_1_fork", "r_1_0_fork")
    builder.add_edge("r_1_fork", "r_1_1_map")
    builder.add_edge(['r_1_0_join', 'r_1_1_combine'], "r_1_join")
    builder.add_edge("r_0_node", "r_1_fork")
    builder.add_edge(START, "r_0_node")
    builder.add_edge("r_1_join", END)
    graph = builder.compile(cache=cache, checkpointer=checkpointer)
    graph.step_timeout = 3600
    return graph


def build():
    """The application, as it is built at the start and again after a restart."""
    global graph_r_1_1_0_0_0, graph_r_1_1_0_0, graph_r_1_1_0
    graph_r_1_1_0_0_0 = compile_r_1_1_0_0_0()
    graph_r_1_1_0_0 = compile_r_1_1_0_0()
    graph_r_1_1_0 = compile_r_1_1_0()
    application = compile_r(checkpointer=saver)
    application.step_timeout = 3600
    return application


def config(index, checkpoint=None):
    thread = {"thread_id": str(index), **({"checkpoint_id": checkpoint} if checkpoint else {})}
    return {"recursion_limit": 176, "max_concurrency": 4, "configurable": thread}


def snapshot(index):
    """The call's state as the checkpointer holds it, read the way the application is run."""
    return loop.run(application.aget_state(config(index)))


def run(payload, index):
    """One invocation: a state, with the pauses it stopped at."""
    checkpoint = None

    async def chunks():
        return [chunk async for chunk in application.astream(payload, config(index, checkpoint), durability="sync", interrupt_before="*", output_keys=application.output_channels, stream_mode=["values", "tasks"])]

    return final(loop.run(chunks()))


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


CALLS = [{'flag': True, 'x': 23}, {'flag': True, 'x': 23}, {'flag': False, 'x': -10}, {'flag': False, 'x': -10}]
RESUMES = 1  # How often a failed call is resumed.
RESUMABLE = ['r.1.0.1']  # The failures that a call is resumed from.

observed = {"outputs": [], "failure": None}
with asyncio.Runner() as loop:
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
                result = attempt(resume, index)
        except Failure as failure:  # The workflow fails by design; no later call is made.
            observed["failure"] = [index, [str(failure)]]
            break
        observed["outputs"].append(result)
observed["replies"] = dict(sorted(seen.items()))
observed["heap"] = []
EXPECTED = {'outputs': [{'flag': True, 'x': 23, 'slot': '[false, false]', 'x2': '23', 'flag2': '232323232323232323'}, {'flag': True, 'x': 23, 'slot': '[]', 'x2': '23', 'flag2': '232323232323232323'}, {'flag': False, 'x': -10, 'slot': '[-10, false, false, -10, false]', 'x2': '-10', 'flag2': ''}, {'flag': False, 'x': -10, 'slot': '[false, false]', 'x2': '-10', 'flag2': ''}], 'failure': None, 'replies': {'r.0': 4, 'r.1.0.1': 7}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
