# A test case of α-Smith on langgraph 1.2.12: finding.
# Observed: agentsmith.contracts.SchemaViolation: r.0.1.0 paused anew 2 times in a call that runs it 1

import asyncio
import functools
import hashlib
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
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.runtime import Runtime
from langgraph.types import Command, TimeoutPolicy, interrupt


REPLIES = {'r.0.1.0': [0, 12], 'r.0.1.1': [-3, -3], 'r.1': [{'answer': [], 'turns': []}, {'answer': [{'call': 'c0'}], 'turns': [[{'args': {'p0': -42}, 'id': 'c0', 'name': 't0'}]]}, {'answer': [{'field': 'text'}, {'field': 'flag'}], 'turns': []}]}  # What the environment answers each node, in order, cycling.


seen: dict = {}  # The replies each node consumed.


class Failure(Exception):
    """A failure that the workflow raises by design, named after the node that raises it."""


def reply(uid):
    """A node's next reply: its k-th interaction with the environment gets its k-th reply."""
    seen[uid] = seen.get(uid, 0) + 1
    return REPLIES[uid][(seen[uid] - 1) % len(REPLIES[uid])]


class ToolFailure(Exception):
    """A tool that fails on its arguments; the agent loop answers it to the model as an error result."""


SEED = 'b65d104c20192587'  # Fixes the waits of this application's schedule.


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


TIMEOUT = TimeoutPolicy(run_timeout=3600)  # Never reached.
saver = slowed(InMemorySaver, 'put', 'put_writes')()


def tool_r_0_0_0_0_0_0_0(*, p0: int=0) -> bool:
    """Generated deterministic tool."""
    return -27 == p0


def r_1_t0(*, p0: int=-53) -> str:
    """Generated deterministic tool."""
    return str(p0)


def r_1_t1(*, p0: int) -> int:
    """Generated deterministic tool."""
    return -17 + p0


State = TypedDict("State", {"flag": bool, "text": str, "text2": str, "x": int, "x2": int, "x3": int, "flag2": int, "label": str, "_agentsmith_repeat_r_0_0": int, "_agentsmith_loop_r_0_0_0_0": int, "_agentsmith_repeat_r_0_0_0_0_0": int, "_agentsmith_loop_r_0_0_0_0_0_0": int})
Output_r = TypedDict("Output_r", {"flag": bool, "text": str, "text2": str, "x": int, "x2": int, "x3": int, "flag2": int, "label": str})


async def r_0_0_0_0_0_0_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.0.0.0.0.0.0.0", state))
    tool = StructuredTool.from_function(tool_r_0_0_0_0_0_0_0, name="tool_r_0_0_0_0_0_0_0")
    return {"flag": tool.invoke({})}


def r_0_0_0_0_0_0_done(state: dict):
    return {}


def r_0_0_0_0_0_0_start(state: dict):
    return {"_agentsmith_loop_r_0_0_0_0_0_0": 0}


def r_0_0_0_0_0_0_start_next(state: dict):
    return "r_0_0_0_0_0_0_0_node" if state["_agentsmith_loop_r_0_0_0_0_0_0"] < 3 and state["flag"] else "r_0_0_0_0_0_0_done"


def r_0_0_0_0_0_0_tick(state: dict):
    return {"_agentsmith_loop_r_0_0_0_0_0_0": state["_agentsmith_loop_r_0_0_0_0_0_0"] + 1}


def r_0_0_0_0_0_0_tick_next(state: dict):
    return "r_0_0_0_0_0_0_0_node" if state["_agentsmith_loop_r_0_0_0_0_0_0"] < 3 and state["flag"] else "r_0_0_0_0_0_0_done"


def r_0_0_0_0_0_start(state: dict):
    return {"_agentsmith_repeat_r_0_0_0_0_0": 0}


def r_0_0_0_0_0_done(state: dict):
    return {}


def r_0_0_0_0_0_tick(state: dict):
    return {"_agentsmith_repeat_r_0_0_0_0_0": state["_agentsmith_repeat_r_0_0_0_0_0"] + 1}


def r_0_0_0_0_0_tick_next(state: dict):
    return "r_0_0_0_0_0_0_start" if state["_agentsmith_repeat_r_0_0_0_0_0"] < 3 else "r_0_0_0_0_0_done"


def r_0_0_0_0_done(state: dict):
    return {}


def r_0_0_0_0_start(state: dict):
    return {"_agentsmith_loop_r_0_0_0_0": 0}


def r_0_0_0_0_start_next(state: dict):
    return "r_0_0_0_0_0_start" if state["_agentsmith_loop_r_0_0_0_0"] < 2 and state["flag"] else "r_0_0_0_0_done"


def r_0_0_0_0_tick(state: dict):
    return {"_agentsmith_loop_r_0_0_0_0": state["_agentsmith_loop_r_0_0_0_0"] + 1}


def r_0_0_0_0_tick_next(state: dict):
    return "r_0_0_0_0_0_start" if state["_agentsmith_loop_r_0_0_0_0"] < 2 and state["flag"] else "r_0_0_0_0_done"


async def r_0_0_0_1_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.0.0.0.1", state))
    return {"flag2": len(state["text2"])}


def r_0_0_0_fork(state: dict):
    return {}


def r_0_0_0_join(state: dict):
    return {}


def r_0_0_start(state: dict):
    return {"_agentsmith_repeat_r_0_0": 0}


def r_0_0_done(state: dict):
    return {}


def r_0_0_tick(state: dict):
    return {"_agentsmith_repeat_r_0_0": state["_agentsmith_repeat_r_0_0"] + 1}


def r_0_0_tick_next(state: dict):
    return "r_0_0_0_fork" if state["_agentsmith_repeat_r_0_0"] < 3 else "r_0_0_done"


async def r_0_1_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.0.1.0", state))
    return {"x3": interrupt({"request": "r.0.1.0"})}


async def r_0_1_1_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.0.1.1", state))
    return {"x2": interrupt({"request": "r.0.1.1"})}


def r_0_1_fork(state: dict):
    return {}


def r_0_1_join(state: dict):
    return {}


def r_0_fork(state: dict):
    return {}


def r_0_join(state: dict):
    return {}


async def r_1_node(state: dict, runtime: Runtime):
    await asyncio.sleep(wait("r.1", state))
    script = REPLIES["r.1"][seen.get("r.1", 0) % len(REPLIES["r.1"])]
    model = Streaming(turns=script["turns"], answer=script["answer"], returns={'t0': 'str', 't1': 'int'})
    agent = agent_graph(model, [StructuredTool.from_function(r_1_t0, name="t0"), StructuredTool.from_function(r_1_t1, name="t1")], None, None)
    prompt = HumanMessage(json.dumps({"flag": state["flag"], "text": state["text"]}, ensure_ascii=False, sort_keys=True))
    result = await agent.ainvoke({"messages": [prompt]})
    seen["r.1"] = seen.get("r.1", 0) + 1
    answer = result["messages"][-1].content  # Text, or the text blocks of a streamed answer.
    return {"label": answer if isinstance(answer, str) else "".join(block["text"] for block in answer)}


def compile_r(checkpointer=None):
    builder = StateGraph(State, output_schema=Output_r)
    builder.add_node("r_0_0_0_0_0_0_0_node", r_0_0_0_0_0_0_0_node, timeout=TIMEOUT)
    builder.add_node("r_0_0_0_0_0_0_done", r_0_0_0_0_0_0_done, defer=True)
    builder.add_node("r_0_0_0_0_0_0_start", r_0_0_0_0_0_0_start)
    builder.add_conditional_edges("r_0_0_0_0_0_0_start", r_0_0_0_0_0_0_start_next, ['r_0_0_0_0_0_0_0_node', 'r_0_0_0_0_0_0_done'])
    builder.add_edge("r_0_0_0_0_0_0_0_node", "r_0_0_0_0_0_0_tick")
    builder.add_node("r_0_0_0_0_0_0_tick", r_0_0_0_0_0_0_tick)
    builder.add_conditional_edges("r_0_0_0_0_0_0_tick", r_0_0_0_0_0_0_tick_next, ['r_0_0_0_0_0_0_0_node', 'r_0_0_0_0_0_0_done'])
    builder.add_node("r_0_0_0_0_0_start", r_0_0_0_0_0_start)
    builder.add_node("r_0_0_0_0_0_done", r_0_0_0_0_0_done, defer=True)
    builder.add_edge("r_0_0_0_0_0_start", "r_0_0_0_0_0_0_start")
    builder.add_edge("r_0_0_0_0_0_0_done", "r_0_0_0_0_0_tick")
    builder.add_node("r_0_0_0_0_0_tick", r_0_0_0_0_0_tick)
    builder.add_conditional_edges("r_0_0_0_0_0_tick", r_0_0_0_0_0_tick_next, ['r_0_0_0_0_0_0_start', 'r_0_0_0_0_0_done'])
    builder.add_node("r_0_0_0_0_done", r_0_0_0_0_done, defer=True)
    builder.add_node("r_0_0_0_0_start", r_0_0_0_0_start)
    builder.add_conditional_edges("r_0_0_0_0_start", r_0_0_0_0_start_next, ['r_0_0_0_0_0_start', 'r_0_0_0_0_done'])
    builder.add_edge("r_0_0_0_0_0_done", "r_0_0_0_0_tick")
    builder.add_node("r_0_0_0_0_tick", r_0_0_0_0_tick)
    builder.add_conditional_edges("r_0_0_0_0_tick", r_0_0_0_0_tick_next, ['r_0_0_0_0_0_start', 'r_0_0_0_0_done'])
    builder.add_node("r_0_0_0_1_node", r_0_0_0_1_node, timeout=TIMEOUT)
    builder.add_node("r_0_0_0_fork", r_0_0_0_fork)
    builder.add_node("r_0_0_0_join", r_0_0_0_join, defer=True)
    builder.add_edge("r_0_0_0_fork", "r_0_0_0_0_start")
    builder.add_edge("r_0_0_0_fork", "r_0_0_0_1_node")
    builder.add_edge(['r_0_0_0_0_done', 'r_0_0_0_1_node'], "r_0_0_0_join")
    builder.add_node("r_0_0_start", r_0_0_start)
    builder.add_node("r_0_0_done", r_0_0_done, defer=True)
    builder.add_edge("r_0_0_start", "r_0_0_0_fork")
    builder.add_edge("r_0_0_0_join", "r_0_0_tick")
    builder.add_node("r_0_0_tick", r_0_0_tick)
    builder.add_conditional_edges("r_0_0_tick", r_0_0_tick_next, ['r_0_0_0_fork', 'r_0_0_done'])
    builder.add_node("r_0_1_0_node", r_0_1_0_node, timeout=TIMEOUT)
    builder.add_node("r_0_1_1_node", r_0_1_1_node, timeout=TIMEOUT)
    builder.add_node("r_0_1_fork", r_0_1_fork)
    builder.add_node("r_0_1_join", r_0_1_join, defer=True)
    builder.add_edge("r_0_1_fork", "r_0_1_0_node")
    builder.add_edge("r_0_1_fork", "r_0_1_1_node")
    builder.add_edge(['r_0_1_0_node', 'r_0_1_1_node'], "r_0_1_join")
    builder.add_node("r_0_fork", r_0_fork)
    builder.add_node("r_0_join", r_0_join, defer=True)
    builder.add_edge("r_0_fork", "r_0_0_start")
    builder.add_edge("r_0_fork", "r_0_1_fork")
    builder.add_edge(['r_0_0_done', 'r_0_1_join'], "r_0_join")
    builder.add_node("r_1_node", r_1_node, timeout=TIMEOUT)
    builder.add_edge("r_0_join", "r_1_node")
    builder.add_edge(START, "r_0_fork")
    builder.add_edge("r_1_node", END)
    graph = builder.compile(checkpointer=checkpointer)
    return graph


def build():
    """The application, as it is built at the start and again after a restart."""
    application = compile_r(checkpointer=saver)
    return application


def config(index, checkpoint=None):
    thread = {"thread_id": str(index), **({"checkpoint_id": checkpoint} if checkpoint else {})}
    return {"recursion_limit": 1520, "max_concurrency": 4, "configurable": thread}


def snapshot(index):
    """The call's state as the checkpointer holds it, read the way the application is run."""
    return loop.run(application.aget_state(config(index)))


def run(payload, index):
    """One invocation: a state, with the pauses it stopped at."""
    checkpoint = None
    if isinstance(payload, Command):
        checkpoint = snapshot(index).config["configurable"].get("checkpoint_id")

    async def chunks():
        return [chunk async for chunk in application.astream_events(payload, config(index, checkpoint), durability="exit", interrupt_before="*", output_keys=application.output_channels, version="v2")]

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


CALLS = [{'flag': True, 'text': '', 'text2': '\\', 'x': -1, 'x2': -24, 'x3': -38}, {'flag': False, 'text': 'a b', 'text2': 'a b', 'x': 3, 'x2': 94, 'x3': 3}, {'flag': False, 'text': 'a b', 'text2': 'a b', 'x': 3, 'x2': 94, 'x3': 3}, {'flag': False, 'text': 'a b', 'text2': 'a b', 'x': 3, 'x2': 94, 'x3': 3}, {'flag': False, 'text': 'a b', 'text2': 'a b', 'x': 3, 'x2': 94, 'x3': 3}]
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
                        if not answers:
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
EXPECTED = {'outputs': [{'flag': False, 'text': '', 'text2': '\\', 'x': -1, 'x2': -3, 'x3': 0, 'flag2': 1, 'label': '[]'}, {'flag': False, 'text': 'a b', 'text2': 'a b', 'x': 3, 'x2': -3, 'x3': 12, 'flag2': 3, 'label': '["-42"]'}, {'flag': False, 'text': 'a b', 'text2': 'a b', 'x': 3, 'x2': -3, 'x3': 0, 'flag2': 3, 'label': '["a b", false]'}, {'flag': False, 'text': 'a b', 'text2': 'a b', 'x': 3, 'x2': -3, 'x3': 12, 'flag2': 3, 'label': '[]'}, {'flag': False, 'text': 'a b', 'text2': 'a b', 'x': 3, 'x2': -3, 'x3': 0, 'flag2': 3, 'label': '["-42"]'}], 'failure': None, 'replies': {'r.0.1.0': 5, 'r.0.1.1': 5, 'r.1': 5}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
