# A test case of α-Smith on langgraph 1.2.18: finding.
# Observed: agentsmith.contracts.SchemaViolation: a state is ill-typed

import asyncio
import functools
import hashlib
import inspect
import json
import time
from functools import reduce
from typing import Annotated, TypedDict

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
from langgraph.types import Command, Overwrite, Send


REPLIES = {'r.0.0.0.0': [False, True], 'r.1': [{'answer': [{'call': 'c2'}, {'call': 'c0'}, {'call': 'c3'}, {'call': 'c1'}, {'field': 'x3'}], 'turns': [[{'args': {'p0': 4611686018427387904}, 'id': 'c0', 'name': 't0'}], [{'args': {'p0': 6}, 'id': 'c1', 'name': 't0'}, {'args': {'p0': 2147483647}, 'id': 'c2', 'name': 't0'}, {'args': {'p0': -9223372036854775808}, 'id': 'c3', 'name': 't0'}]]}]}  # What the environment answers each node, in order, cycling.


seen: dict = {}  # The replies each node consumed.


class Failure(Exception):
    """A failure that the workflow raises by design, named after the node that raises it."""


def reply(uid):
    """A node's next reply: its k-th interaction with the environment gets its k-th reply."""
    seen[uid] = seen.get(uid, 0) + 1
    return REPLIES[uid][(seen[uid] - 1) % len(REPLIES[uid])]


class ToolFailure(Exception):
    """A tool that fails on its arguments; the agent loop answers it to the model as an error result."""


SEED = 'c911a363d3a11e26'  # Fixes the waits of this application's schedule.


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


def ended(events):
    """The root run's output and the pauses its stream reported, from LangChain's v2 events."""
    root = [event for event in events if not event["parent_ids"]]
    chunks = [event["data"]["chunk"] for event in root if event["event"] == "on_chain_stream"]
    interrupts = [item for chunk in chunks if isinstance(chunk, dict) for item in chunk.get("__interrupt__", ())]
    return paused(next((event["data"]["output"] for event in root if event["event"] == "on_chain_end"), None),
                  interrupts)


store = slowed(InMemoryStore, 'put', 'aput')()
saver = slowed(InMemorySaver, 'put', 'put_writes')()


def r_1_t0(*, p0: int) -> bool:
    """Generated deterministic tool."""
    return p0 < 2


def r_1_t1(*, p0: int=40) -> bool:
    """Generated deterministic tool."""
    return -3 == p0


State = TypedDict("State", {"flag": bool, "flag2": bool, "x": int, "x2": int, "j": int, "x3": int, "text": str, "_agentsmith_repeat_r_0": int, "_agentsmith_map_r_0_0_0_1": Annotated[list, collect]})
Output_r_0_0_0_1_0 = TypedDict("Output_r_0_0_0_1_0", {"j": int})
Output_r = TypedDict("Output_r", {"flag": bool, "flag2": bool, "x": int, "x2": int, "j": int, "x3": int, "text": str})


def r_0_0_0_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.0.0.0.0", state))
    if reply("r.0.0.0.0"):
        raise Failure("r.0.0.0.0")
    return {"x": state["x"]}


def r_0_0_0_1_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.0.0.0.1.0", state))
    item = runtime.store.get(("shared",), "a")
    return {"j": 0 if item is None else item.value["value"]}


def r_0_0_0_1_map(state: dict):
    return {"_agentsmith_map_r_0_0_0_1": Overwrite([])}


async def r_0_0_0_1_instance(state: dict):
    return {"_agentsmith_map_r_0_0_0_1": [(state["j"], await graph_r_0_0_0_1_0.ainvoke(state))]}


def r_0_0_0_1_combine(state: dict):
    updates = [update for _, update in sorted(state["_agentsmith_map_r_0_0_0_1"], key=lambda result: result[0])]
    return {"j": reduce(lambda a, b: a + b, (update["j"] for update in updates), 0), "_agentsmith_map_r_0_0_0_1": Overwrite([])}


def r_0_0_0_1_map_next(state: dict):
    count = max(0, min(state["x2"], 3))
    return [Send("r_0_0_0_1_instance", {**visible(state), "j": i}) for i in range(count)] or "r_0_0_0_1_combine"


def r_0_0_0_fork(state: dict):
    return {}


def r_0_0_0_join(state: dict):
    return {}


def r_0_0_1_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.0.0.1", state))
    item = runtime.store.get(("shared",), "b")
    return {"x3": 0 if item is None else item.value["value"]}


def r_0_start(state: dict):
    return {"_agentsmith_repeat_r_0": 0}


def r_0_done(state: dict):
    return {}


def r_0_tick(state: dict):
    return {"_agentsmith_repeat_r_0": state["_agentsmith_repeat_r_0"] + 1}


def r_0_tick_next(state: dict):
    return "r_0_0_0_fork" if state["_agentsmith_repeat_r_0"] < 2 else "r_0_done"


async def r_1_node(state: dict, runtime: Runtime):
    await asyncio.sleep(wait("r.1", state))
    script = REPLIES["r.1"][seen.get("r.1", 0) % len(REPLIES["r.1"])]
    model = Streaming(turns=script["turns"], answer=script["answer"], returns={'t0': 'bool', 't1': 'bool'})
    agent = agent_graph(model, [StructuredTool.from_function(r_1_t0, name="t0"), StructuredTool.from_function(r_1_t1, name="t1")], None, None)
    prompt = HumanMessage(json.dumps({"x": state["x"], "x3": state["x3"]}, ensure_ascii=False, sort_keys=True))
    result = await agent.ainvoke({"messages": [prompt]})
    seen["r.1"] = seen.get("r.1", 0) + 1
    answer = result["messages"][-1].content  # Text, or the text blocks of a streamed answer.
    return {"text": answer if isinstance(answer, str) else "".join(block["text"] for block in answer)}


def compile_r_0_0_0_1_0():
    builder = StateGraph(State, output_schema=Output_r_0_0_0_1_0)
    builder.add_node("r_0_0_0_1_0_node", r_0_0_0_1_0_node)
    builder.add_edge(START, "r_0_0_0_1_0_node")
    builder.add_edge("r_0_0_0_1_0_node", END)
    graph = builder.compile(store=store)
    graph.step_timeout = 3600
    return graph


def compile_r(checkpointer=None):
    builder = StateGraph(State, output_schema=Output_r)
    builder.add_node("r_0_0_0_0_node", r_0_0_0_0_node)
    builder.add_node("r_0_0_0_1_map", r_0_0_0_1_map)
    builder.add_node("r_0_0_0_1_instance", r_0_0_0_1_instance)
    builder.add_node("r_0_0_0_1_combine", r_0_0_0_1_combine, defer=True)
    builder.add_conditional_edges("r_0_0_0_1_map", r_0_0_0_1_map_next, ['r_0_0_0_1_instance', 'r_0_0_0_1_combine'])
    builder.add_edge("r_0_0_0_1_instance", "r_0_0_0_1_combine")
    builder.add_node("r_0_0_0_fork", r_0_0_0_fork)
    builder.add_node("r_0_0_0_join", r_0_0_0_join, defer=True)
    builder.add_edge("r_0_0_0_fork", "r_0_0_0_0_node")
    builder.add_edge("r_0_0_0_fork", "r_0_0_0_1_map")
    builder.add_edge(['r_0_0_0_0_node', 'r_0_0_0_1_combine'], "r_0_0_0_join")
    builder.add_node("r_0_0_1_node", r_0_0_1_node)
    builder.add_edge("r_0_0_0_join", "r_0_0_1_node")
    builder.add_node("r_0_start", r_0_start)
    builder.add_node("r_0_done", r_0_done, defer=True)
    builder.add_edge("r_0_start", "r_0_0_0_fork")
    builder.add_edge("r_0_0_1_node", "r_0_tick")
    builder.add_node("r_0_tick", r_0_tick)
    builder.add_conditional_edges("r_0_tick", r_0_tick_next, ['r_0_0_0_fork', 'r_0_done'])
    builder.add_node("r_1_node", r_1_node)
    builder.add_edge("r_0_done", "r_1_node")
    builder.add_edge(START, "r_0_start")
    builder.add_edge("r_1_node", END)
    graph = builder.compile(store=store, checkpointer=checkpointer)
    graph.step_timeout = 3600
    return graph


def build():
    """The application, as it is built at the start and again after a restart."""
    global graph_r_0_0_0_1_0
    graph_r_0_0_0_1_0 = compile_r_0_0_0_1_0()
    application = compile_r(checkpointer=saver)
    application.step_timeout = 3600
    return application


def config(index, checkpoint=None):
    thread = {"thread_id": str(index), **({"checkpoint_id": checkpoint} if checkpoint else {})}
    return {"recursion_limit": 256, "configurable": thread}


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
        application = build()


CALLS = [{'flag': True, 'flag2': False, 'x': -37, 'x2': 52}, {'flag': True, 'flag2': False, 'x': -37, 'x2': 52}, {'flag': False, 'flag2': False, 'x': -2, 'x2': 20}]
RESUMES = 2  # How often a failed call is resumed.
RESUMABLE = ['r.0.0.0.0']  # The failures that a call is resumed from.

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
                else:
                    break
                application = build()
                result = attempt(resume, index)
        except Failure as failure:  # The workflow fails by design; no later call is made.
            observed["failure"] = [index, [str(failure)]]
            break
        observed["outputs"].append(result)
observed["replies"] = dict(sorted(seen.items()))
ADDRESSES = [('shared', 'a'), ('shared', 'b')]
observed["heap"] = [[list(address), item.value["value"]] for address in ADDRESSES
                    if (item := store.get(address[:-1], address[-1])) is not None]
EXPECTED = {'outputs': [{'flag': True, 'flag2': False, 'x': -37, 'x2': 52, 'j': 0, 'x3': 0, 'text': '[false, false, true, false, 0]'}, {'flag': True, 'flag2': False, 'x': -37, 'x2': 52, 'j': 0, 'x3': 0, 'text': '[false, false, true, false, 0]'}, {'flag': False, 'flag2': False, 'x': -2, 'x2': 20, 'j': 0, 'x3': 0, 'text': '[false, false, true, false, 0]'}], 'failure': None, 'replies': {'r.0.0.0.0': 11, 'r.1': 3}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
