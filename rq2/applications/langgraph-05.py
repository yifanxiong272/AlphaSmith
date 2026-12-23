# A test case of α-Smith on langgraph 1.2.18: finding.
# Observed: agentsmith.contracts.SchemaViolation: the call returned with its run unfinished

import hashlib
import json
import time
from typing import TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command, RetryPolicy, interrupt


REPLIES = {'r.0.0.1.1': [3, 53, -2147483648], 'r.0.1.1.0.0': [{'answer': [{'field': 'flag2'}], 'turns': []}, {'answer': [{'field': 'flag2'}, {'field': 'flag2'}], 'turns': []}, {'answer': [{'field': 'flag2'}, {'call': 'c0'}, {'field': 'flag2'}, {'call': 'c2'}, {'call': 'c1'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't1'}, {'args': {}, 'id': 'c1', 'name': 't1'}, {'args': {}, 'id': 'c2', 'name': 't0'}]]}]}  # What the environment answers each node, in order, cycling.


seen: dict = {}  # The replies each node consumed.


class Failure(Exception):
    """A failure that the workflow raises by design, named after the node that raises it."""


def reply(uid):
    """A node's next reply: its k-th interaction with the environment gets its k-th reply."""
    seen[uid] = seen.get(uid, 0) + 1
    return REPLIES[uid][(seen[uid] - 1) % len(REPLIES[uid])]


class ToolFailure(Exception):
    """A tool that fails on its arguments; the agent loop answers it to the model as an error result."""


SEED = '6d2110ff31429fd0'  # Fixes the waits of this application's schedule.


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


store = InMemoryStore()
saver = InMemorySaver()


def tool_r_0_0_1_0() -> bool:
    """Generated deterministic tool."""
    return not False


def tool_r_0_1_0(*, p0: str) -> str:
    """Generated deterministic tool."""
    return p0 + p0


def r_0_1_1_0_0_t0() -> bool:
    """Generated deterministic tool."""
    return not False


def r_0_1_1_0_0_t1(*, p0: bool=True) -> bool:
    """Generated deterministic tool."""
    return not p0


State = TypedDict("State", {"flag": bool, "flag2": bool, "flag3": bool, "x": int, "x2": int, "y": int, "size": str, "x3": str, "_agentsmith_repeat_r": int})
Output_r_0_1_1_0 = TypedDict("Output_r_0_1_1_0", {"x3": str})
Output_r = TypedDict("Output_r", {"flag": bool, "flag2": bool, "flag3": bool, "x": int, "x2": int, "y": int, "size": str, "x3": str})


def r_0_0_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.0.0.0", state))
    runtime.store.put(("other",), "b", {"value": state["x"]})
    return {}


def r_0_0_1_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.0.0.1.0", state))
    tool = StructuredTool.from_function(tool_r_0_0_1_0, name="tool_r_0_0_1_0")
    return {"flag3": tool.invoke({})}


def r_0_0_1_1_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.0.0.1.1", state))
    return {"y": interrupt({"request": "r.0.0.1.1"})}


def r_0_1_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.0.1.0", state))
    tool = StructuredTool.from_function(tool_r_0_1_0, name="tool_r_0_1_0")
    return {"size": tool.invoke({"p0": '\\'})}


def r_0_1_1_0_0_node(state: dict, runtime: Runtime):
    time.sleep(wait("r.0.1.1.0.0", state))
    script = REPLIES["r.0.1.1.0.0"][seen.get("r.0.1.1.0.0", 0) % len(REPLIES["r.0.1.1.0.0"])]
    model = Scripted(turns=script["turns"], answer=script["answer"], returns={'t0': 'bool', 't1': 'bool'})
    agent = agent_graph(model, [StructuredTool.from_function(r_0_1_1_0_0_t0, name="t0"), StructuredTool.from_function(r_0_1_1_0_0_t1, name="t1")], interceptor("shift_int", {'t0': 'bool', 't1': 'bool'}), None)
    prompt = HumanMessage(json.dumps({"flag2": state["flag2"]}, ensure_ascii=False, sort_keys=True))
    result = agent.invoke({"messages": [prompt]})
    seen["r.0.1.1.0.0"] = seen.get("r.0.1.1.0.0", 0) + 1
    answer = result["messages"][-1].content  # Text, or the text blocks of a streamed answer.
    return {"x3": answer if isinstance(answer, str) else "".join(block["text"] for block in answer)}


def r_0_1_1_0_retried(state: dict):
    return {}


def r_0_1_1_retried(state: dict):
    return {}


def r_0_1_fork(state: dict):
    return {}


def r_0_1_join(state: dict):
    return {}


def r_0_fork(state: dict):
    return {}


def r_0_join(state: dict):
    return {}


def r_start(state: dict):
    return {"_agentsmith_repeat_r": 0}


def r_done(state: dict):
    return {}


def r_tick(state: dict):
    return {"_agentsmith_repeat_r": state["_agentsmith_repeat_r"] + 1}


def r_tick_next(state: dict):
    return "r_0_fork" if state["_agentsmith_repeat_r"] < 2 else "r_done"


def compile_r_0_1_1_0():
    builder = StateGraph(State, output_schema=Output_r_0_1_1_0)
    builder.add_node("r_0_1_1_0_node", r_0_1_1_0_0_node, retry_policy=RetryPolicy(max_attempts=3, initial_interval=0, jitter=False, retry_on=Failure))
    builder.add_edge("r_0_1_1_0_node", "r_0_1_1_0_retried")
    builder.add_node("r_0_1_1_0_retried", r_0_1_1_0_retried)
    builder.add_edge(START, "r_0_1_1_0_node")
    builder.add_edge("r_0_1_1_0_retried", END)
    graph = builder.compile(store=store, checkpointer=False)
    return graph


def compile_r(checkpointer=None):
    builder = StateGraph(State, output_schema=Output_r)
    builder.add_node("r_0_0_0_node", r_0_0_0_node)
    builder.add_node("r_0_0_1_0_node", r_0_0_1_0_node)
    builder.add_node("r_0_0_1_1_node", r_0_0_1_1_node)
    builder.add_edge("r_0_0_1_0_node", "r_0_0_1_1_node")
    builder.add_edge("r_0_0_0_node", "r_0_0_1_0_node")
    builder.add_node("r_0_1_0_node", r_0_1_0_node)
    builder.add_node("r_0_1_1_node", graph_r_0_1_1_0, retry_policy=RetryPolicy(max_attempts=3, initial_interval=0, jitter=False, retry_on=Failure))
    builder.add_edge("r_0_1_1_node", "r_0_1_1_retried")
    builder.add_node("r_0_1_1_retried", r_0_1_1_retried)
    builder.add_node("r_0_1_fork", r_0_1_fork)
    builder.add_node("r_0_1_join", r_0_1_join)
    builder.add_edge("r_0_1_fork", "r_0_1_0_node")
    builder.add_edge("r_0_1_fork", "r_0_1_1_node")
    builder.add_edge(['r_0_1_0_node', 'r_0_1_1_retried'], "r_0_1_join")
    builder.add_node("r_0_fork", r_0_fork)
    builder.add_node("r_0_join", r_0_join)
    builder.add_edge("r_0_fork", "r_0_0_0_node")
    builder.add_edge("r_0_fork", "r_0_1_fork")
    builder.add_edge(['r_0_0_1_1_node', 'r_0_1_join'], "r_0_join")
    builder.add_node("r_start", r_start)
    builder.add_node("r_done", r_done)
    builder.add_edge("r_start", "r_0_fork")
    builder.add_edge("r_0_join", "r_tick")
    builder.add_node("r_tick", r_tick)
    builder.add_conditional_edges("r_tick", r_tick_next, ['r_0_fork', 'r_done'])
    builder.add_edge(START, "r_start")
    builder.add_edge("r_done", END)
    graph = builder.compile(store=store, checkpointer=checkpointer)
    return graph


def build():
    """The application, as it is built at the start and again after a restart."""
    global graph_r_0_1_1_0
    graph_r_0_1_1_0 = compile_r_0_1_1_0()
    application = compile_r(checkpointer=saver)
    return application


def config(index, checkpoint=None):
    thread = {"thread_id": str(index), **({"checkpoint_id": checkpoint} if checkpoint else {})}
    return {"recursion_limit": 384, "configurable": thread}


def snapshot(index):
    """The call's state as the checkpointer holds it, read the way the application is run."""
    return application.get_state(config(index))


def run(payload, index):
    """One invocation: a state, with the pauses it stopped at."""
    checkpoint = None
    if isinstance(payload, Command):
        checkpoint = snapshot(index).config["configurable"].get("checkpoint_id")
    return final(application.stream(payload, config(index, checkpoint), durability="exit", output_keys=application.output_channels, stream_mode=['values', 'updates', 'messages', 'custom', 'debug', 'tasks', 'checkpoints'], subgraphs=True, version="v2"))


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


CALLS = [{'flag': True, 'flag2': False, 'flag3': True, 'x': 3, 'x2': 0}, {'flag': True, 'flag2': False, 'flag3': True, 'x': 3, 'x2': 0}, {'flag': True, 'flag2': False, 'flag3': True, 'x': 3, 'x2': 0}]
RESUMES = 0  # How often a failed call is resumed.
RESUMABLE = []  # The failures that a call is resumed from.

observed = {"outputs": [], "failure": None}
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
ADDRESSES = [('other', 'b')]
observed["heap"] = [[list(address), item.value["value"]] for address in ADDRESSES
                    if (item := store.get(address[:-1], address[-1])) is not None]
EXPECTED = {'outputs': [{'flag': True, 'flag2': False, 'flag3': True, 'x': 3, 'x2': 0, 'y': 53, 'size': '\\\\', 'x3': '[false, false]'}, {'flag': True, 'flag2': False, 'flag3': True, 'x': 3, 'x2': 0, 'y': 3, 'size': '\\\\', 'x3': '[false]'}, {'flag': True, 'flag2': False, 'flag3': True, 'x': 3, 'x2': 0, 'y': -2147483648, 'size': '\\\\', 'x3': '[false, false, false, true, false]'}], 'failure': None, 'replies': {'r.0.0.1.1': 6, 'r.0.1.1.0.0': 6}, 'heap': [[['other', 'b'], 3]]}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
