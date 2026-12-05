# A test case of α-Smith on adk 2.13.0: finding.
# Observed: agentsmith.contracts.SchemaViolation: step runs of ['r.0.0.1.0.1'] reported complete more than once
# Expected: the workflow fails by design, as the last lines state.

import asyncio
import functools
import inspect
import json
import time
import sys
from functools import reduce
from uuid import uuid4

from google.adk.agents import LlmAgent
from google.adk.agents.run_config import RunConfig
from google.adk.flows.llm_flows.functions import REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import FunctionTool
from google.adk.utils.streaming_utils import StreamingResponseAggregator
from google.adk.workflow import START, FunctionNode, RetryConfig, Workflow, node
from google.genai import types
from pydantic import Field


REPLIES = {'r.0.0.0.0.0': [True, True, True], 'r.1.0.0': [{'answer': [{'field': 'flag'}, {'call': 'c1'}, {'call': 'c0'}, {'field': 'i'}], 'turns': [[{'args': {'p0': -2147483648}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't1'}]]}]}  # What the environment answers each node, in order, cycling.


seen: dict = {}  # The replies each node consumed.


class Failure(Exception):
    """A failure that the workflow raises by design, named after the node that raises it."""


def reply(uid):
    """A node's next reply: its k-th interaction with the environment gets its k-th reply."""
    seen[uid] = seen.get(uid, 0) + 1
    return REPLIES[uid][(seen[uid] - 1) % len(REPLIES[uid])]


def joined(branches, written):
    """A parallel's state from its branches' states: of each branch the fields that it writes (`written`, in the
    branches' order); no branch changes the other fields."""
    state = dict(branches[0])
    for branch, fields in zip(branches, written):
        state.update({field: branch[field] for field in fields})
    return state


class ToolFailure(Exception):
    """A tool that fails on its arguments; the agent loop answers it to the model as an error result."""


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


class Scripted(BaseLlm):
    """A model that replies as scripted: its tool calls turn by turn, then an answer that cites the calls' results
    and fields of the prompt. Asked to stream, it streams as ADK's Gemini model does: provider chunks, here the
    answer per character or each call whole, go through ADK's response aggregator. Its call identities are the
    script's, qualified by the run, so that they are unique within the session, as a provider's are."""

    model: str = "agentsmith-scripted"
    turns: list
    answer: list
    run: str = Field(default_factory=lambda: uuid4().hex)

    def reply(self, contents):
        """The next turn's calls, or the answer's text."""
        asked, results, prompt = 0, {}, None
        for content in contents:
            parts = content.parts or []
            if content.role == "model":
                asked += any(part.function_call for part in parts)
            else:
                prompt = next((part.text for part in parts if part.text), prompt)
            for part in parts:
                if (response := part.function_response) is not None:  # A failed call has no result.
                    results[response.id.partition(":")[2]] = response.response.get("result")
        if asked < len(self.turns):
            return self.turns[asked]
        values = json.loads(prompt)
        cited = [results[ref["call"]] if "call" in ref else values[ref["field"]] for ref in self.answer]
        return json.dumps(cited, ensure_ascii=False, sort_keys=True)

    async def generate_content_async(self, llm_request, stream=False):
        reply = self.reply(llm_request.contents)
        if isinstance(reply, str):
            parts = [types.Part(text=piece) for piece in (list(reply) or [""] if stream else [reply])]
        else:
            parts = [types.Part(function_call=types.FunctionCall(
                id=f"{self.run}:{call['id']}", name=call["name"], args=call["args"])) for call in reply]
        if not stream:
            yield LlmResponse(content=types.Content(role="model", parts=parts))
            return
        aggregator = StreamingResponseAggregator()
        for index, part in enumerate(parts):
            chunk = types.GenerateContentResponse(candidates=[types.Candidate(
                content=types.Content(role="model", parts=[part]),
                finish_reason=types.FinishReason.STOP if index == len(parts) - 1 else None)])
            async for response in aggregator.process_response(chunk):
                yield response
        if (final := aggregator.close()) is not None:
            yield final


def agent_passes(callback_context):
    return None  # A callback that returns None leaves the run to ADK.


def request_passes(callback_context, llm_request):
    return None


def response_passes(callback_context, llm_response):
    return None


def error_passes(callback_context, llm_request, error):
    return None  # The model's error stands.


def result_passes(tool, args, tool_context, tool_response):
    return None  # The tool's response stands.


async def agent_run(ctx, name, script, prompt, tools, mode, approval=False, callbacks=False, output_key=None):
    """One run of an LlmAgent's tool loop on a script, with `tools` (each function by the name the model calls it
    by) as FunctionTools and the interceptor `mode` as the before-tool callback. With `approval`, every tool
    requires confirmation, which pauses the workflow; with `callbacks`, the agent also has agent, model and tool
    callbacks that all return None; with `output_key`, it saves its answer in the session state under that key."""
    def tool(called, function):
        function.__name__ = called  # ADK names a tool after its function.
        return FunctionTool(function, require_confirmation=approval)

    def intercept(tool, args, tool_context):
        if mode == "zero":
            return {"result": tools[tool.name].__annotations__["return"]()}
        if mode == "shift_int":  # The callback rewrites the arguments in place.
            args.update({key: value + 1 for key, value in args.items() if type(value) is int})
        return None

    def surfaced(tool, args, tool_context, error):
        """A failing tool's error result for the model; any other exception propagates."""
        return {"error": "failed"} if isinstance(error, ToolFailure) else None
    hooks = dict(before_agent_callback=agent_passes, after_agent_callback=agent_passes,
                 before_model_callback=request_passes, after_model_callback=response_passes,
                 on_model_error_callback=error_passes, after_tool_callback=result_passes) if callbacks else {}
    agent = LlmAgent(name=name, model=Scripted(turns=script["turns"], answer=script["answer"]),
                     tools=[tool(called, function) for called, function in tools.items()],
                     before_tool_callback=intercept if mode != "none" else None, on_tool_error_callback=surfaced,
                     output_key=output_key, **hooks)
    return await ctx.run_node(agent, prompt)


def slow(service):
    """A session service on slow storage: creating a session and appending an event first wait; a partial event,
    which a streaming model yields per chunk, is not saved."""
    class Slow(slowed(service, "create_session")):
        async def append_event(self, session, event):
            if not event.partial:
                await asyncio.sleep(0.002)
            return await super().append_event(session, event)
    return Slow


def collect(event, outputs, pauses):
    """Add what one event of a run tells the application: the workflow's output (an event is the output of its own
    node's run and of every workflow run that it ends), and the long-running calls that the run pauses at."""
    info = event.node_info
    if event.output is not None and info and info.output_for:
        if any("/" not in path for path in info.output_for if path != info.path):
            outputs.append(event.output)
    for part in (event.content.parts or []) if event.content else []:
        if part.function_call and part.function_call.id in (event.long_running_tool_ids or ()):
            pauses.append(part.function_call)


def answer(call):
    """The answer to a pause: the confirmation of a tool call, or the next reply of the request's node, which the
    call's identity names."""
    confirming = call.name == REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
    response = {"confirmed": True} if confirming else {"value": reply(call.id.split("#")[0])}
    return types.Part(function_response=types.FunctionResponse(id=call.id, name=call.name, response=response))


sessions = slow(InMemorySessionService)()


def r_1_0_0_t0(*, p0: int) -> int:
    """Generated deterministic tool."""
    return p0 - p0


def r_1_0_0_t1(*, p0: int=-3) -> str:
    """Generated deterministic tool."""
    return str(p0)


def tool_r_1_1_0_0(*, p0: int=1) -> int:
    """Generated deterministic tool."""
    return p0 - p0


async def r_0_0_0_0_0(ctx, node_input: dict):
    state = node_input
    if reply("r.0.0.0.0.0"):
        raise Failure("r.0.0.0.0.0")
    ctx.output = {**state, "x": state["x"]}


async def r_0_0_0_1(ctx, node_input: dict):
    state = node_input
    ctx.state['agentsmith/r/0/0/0/1/value'] = state["x"]
    ctx.output = {**state, "y": ctx.state.get('agentsmith/r/0/0/0/1/value')}


async def r_0_0_1_0_0(ctx, node_input: dict):
    state = node_input
    ctx.output = {**state, "i": state["i"] + 0}


async def r_0_0_1_0_1_0(ctx, node_input: dict):
    state = node_input
    ctx.output = {**state, "text2": 0}


async def r_1_0_0(ctx, node_input: dict):
    state = node_input
    script = REPLIES["r.1.0.0"][seen.get("r.1.0.0", 0) % len(REPLIES["r.1.0.0"])]
    prompt = json.dumps({"flag": state["flag"], "i": state["i"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(ctx, "model_tool_r_1_0_0", script, prompt, {"t0": r_1_0_0_t0, "t1": r_1_0_0_t1}, "zero", callbacks=True)
    seen["r.1.0.0"] = seen.get("r.1.0.0", 0) + 1
    ctx.output = {**state, "size": text}


async def r_1_1_0_0(ctx, node_input: dict):
    state = node_input
    ctx.output = {**state, "label": await ctx.run_node(FunctionTool(tool_r_1_1_0_0), {})}


async def r_1_1_1(ctx, node_input: dict):
    state = node_input
    ctx.state['agentsmith/r/1/1/1/value'] = state["label"]
    ctx.output = {**state, "flag2": ctx.state.get('agentsmith/r/1/1/1/value')}


def workflow_r_0_0():
    n_r_0_0_0_0_0_node = FunctionNode(func=r_0_0_0_0_0, name="n_r_0_0_0_0_0_node", retry_config=RetryConfig(max_attempts=3, exceptions=[Failure], initial_delay=0, jitter=0))
    n_r_0_0_0_1_node = FunctionNode(func=r_0_0_0_1, name="n_r_0_0_0_1_node")
    n_r_0_0_1_0_0_node = FunctionNode(func=r_0_0_1_0_0, name="n_r_0_0_1_0_0_node")
    n_r_0_0_1_0_1_0_node = FunctionNode(func=r_0_0_1_0_1_0, name="n_r_0_0_1_0_1_0_node")

    async def r_0_0_1_0_1_instance(ctx, node_input: dict):
        state = node_input
        state = await ctx.run_node(n_r_0_0_1_0_1_0_node, node_input=state)
        return state

    n_r_0_0_1_0_1_instances = node(r_0_0_1_0_1_instance, name="n_r_0_0_1_0_1_instances", rerun_on_resume=True, parallel_worker=True)

    async def r_0_0_1_0_1_map(ctx, node_input: dict):
        items = [{**node_input, "j": index} for index in range(max(0, min(node_input["x"], 3)))]
        updates = await ctx.run_node(n_r_0_0_1_0_1_instances, node_input=items) if items else []
        return {**node_input, "text2": reduce(lambda a, b: a + b, (update["text2"] for update in updates), 0)}

    async def r_0_0_1_instance(ctx, node_input: dict):
        state = node_input
        state = await ctx.run_node(n_r_0_0_1_0_0_node, node_input=state)
        state = await r_0_0_1_0_1_map(ctx, state)
        return state

    n_r_0_0_1_instances = node(r_0_0_1_instance, name="n_r_0_0_1_instances", rerun_on_resume=True, parallel_worker=True)

    async def r_0_0_1_map(ctx, node_input: dict):
        items = [{**node_input, "i": index} for index in range(max(0, min(node_input["x"], 3)))]
        updates = await ctx.run_node(n_r_0_0_1_instances, node_input=items) if items else []
        return {**node_input, "i": reduce(lambda a, b: a + b, (update["i"] for update in updates), 0), "text2": reduce(lambda a, b: a + b, (update["text2"] for update in updates), 0)}

    async def r_0_0_branch(ctx, node_input: dict):
        state = node_input["state"]
        if node_input["branch"] == 0:
            state = await ctx.run_node(n_r_0_0_0_0_0_node, node_input=state)
            state = await ctx.run_node(n_r_0_0_0_1_node, node_input=state)
        elif node_input["branch"] == 1:
            state = await r_0_0_1_map(ctx, state)
        return state

    n_r_0_0_branches = node(r_0_0_branch, name="n_r_0_0_branches", rerun_on_resume=True, parallel_worker=True)

    async def orchestrate(ctx, node_input: dict):
        state = node_input
        branches = await ctx.run_node(n_r_0_0_branches, node_input=[{"branch": index, "state": state} for index in range(2)])
        state = joined(branches, [('x', 'y'), ('i', 'text2')])
        return state

    edges = [
        (START, FunctionNode(func=orchestrate, name="n_r_0_0_orchestrator", rerun_on_resume=True)),
    ]
    return Workflow(name="n_r_0_workflow", edges=edges, retry_config=RetryConfig(max_attempts=3, exceptions=[Failure], initial_delay=0, jitter=0))


def workflow_r():
    n_r_0_workflow = workflow_r_0_0()
    n_r_1_0_0_node = FunctionNode(func=r_1_0_0, name="n_r_1_0_0_node", rerun_on_resume=True, retry_config=RetryConfig(max_attempts=3, exceptions=[Failure], initial_delay=0, jitter=0))
    n_r_1_1_0_0_node = FunctionNode(func=r_1_1_0_0, name="n_r_1_1_0_0_node", rerun_on_resume=True)

    async def r_1_1_0_instance(ctx, node_input: dict):
        state = node_input
        state = await ctx.run_node(n_r_1_1_0_0_node, node_input=state)
        return state

    n_r_1_1_0_instances = node(r_1_1_0_instance, name="n_r_1_1_0_instances", rerun_on_resume=True, parallel_worker=True)

    async def r_1_1_0_map(ctx, node_input: dict):
        items = [{**node_input, "j": index} for index in range(max(0, min(node_input["y"], 3)))]
        updates = await ctx.run_node(n_r_1_1_0_instances, node_input=items) if items else []
        return {**node_input, "label": reduce(lambda a, b: a + b, (update["label"] for update in updates), 0)}

    n_r_1_1_1_node = FunctionNode(func=r_1_1_1, name="n_r_1_1_1_node")

    async def orchestrate(ctx, node_input: dict):
        state = node_input
        state = await ctx.run_node(n_r_0_workflow, node_input=state)
        state = await ctx.run_node(n_r_1_0_0_node, node_input=state)
        state = await r_1_1_0_map(ctx, state)
        state = await ctx.run_node(n_r_1_1_1_node, node_input=state)
        return state

    edges = [
        (START, FunctionNode(func=orchestrate, name="n_r_orchestrator", rerun_on_resume=True)),
    ]
    return Workflow(name="agentsmith", edges=edges)


def build():
    """The runner, as it is built at the start and again after a restart."""
    return Runner(app_name="agentsmith", node=workflow_r(), session_service=sessions)


RUN_CONFIG = RunConfig(max_llm_calls=sys.maxsize - 1)


async def run(message):
    """One run, with a message that starts an invocation or answers its pauses: its outputs and its pauses."""
    outputs, pauses = [], []
    async for event in runner.run_async(user_id="agentsmith", session_id=session.id, run_config=RUN_CONFIG, new_message=message):
        collect(event, outputs, pauses)
    return outputs, pauses


CALLS = [{'flag': False, 'x': 3}, {'flag': False, 'x': -3}, {'flag': True, 'x': 40}, {'flag': True, 'x': 40}]
CELLS = [(['r', '0', '0', '0', '1', 'value'], 'agentsmith/r/0/0/0/1/value'), (['r', '1', '1', '1', 'value'], 'agentsmith/r/1/1/1/value')]  # The heap's cells, by address.
observed = {"outputs": [], "failure": None}


async def main():
    """The calls in order, in one session."""
    global session, runner
    session = await sessions.create_session(app_name="agentsmith", user_id="agentsmith")
    runner = build()
    for index, value in enumerate(CALLS):
        try:
            message = types.Content(role="user", parts=[types.Part(text=json.dumps(value))])
            produced, _ = await run(message)
        except Failure as failure:  # The workflow fails by design; no later call is made.
            observed["failure"] = [index, [str(failure)]]
            break
        observed["outputs"].append(produced[0])


async def heap():
    """The heap, as the session service or the artifact service holds it."""
    state = (await sessions.get_session(app_name="agentsmith", user_id="agentsmith", session_id=session.id)).state
    return [[address, state[cell]] for address, cell in CELLS if cell in state]


asyncio.run(main())
observed["heap"] = asyncio.run(heap())
observed["replies"] = dict(sorted(seen.items()))
EXPECTED = {'outputs': [], 'failure': [0, ['r.0.0.0.0.0']], 'replies': {'r.0.0.0.0.0': 9}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
