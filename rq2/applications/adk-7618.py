# A test case of α-Smith on adk 2.13.0: inconclusive.
# Observed: agentsmith.execution.Stalled: no CPU progress for 2.0 s

import asyncio
import functools
import inspect
import json
import time
import os
import shutil
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

from google.adk.agents import LlmAgent
from google.adk.agents.context import Context
from google.adk.agents.run_config import RunConfig
from google.adk.artifacts import FileArtifactService
from google.adk.events.request_input import RequestInput
from google.adk.flows.llm_flows.functions import REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import DatabaseSessionService
from google.adk.tools import FunctionTool
from google.adk.utils.streaming_utils import StreamingResponseAggregator
from google.adk.workflow import START, FunctionNode, JoinNode, Workflow
from google.genai import types
from pydantic import Field


REPLIES = {'r.0.0.0.0': [2], 'r.0.0.0.1.0': [{'answer': [{'field': 'flag2'}], 'turns': []}, {'answer': [{'call': 'c0'}, {'call': 'c1'}], 'turns': [[{'args': {'p1': 4611686018427387904}, 'id': 'c0', 'name': 't1'}, {'args': {}, 'id': 'c1', 'name': 't0'}]]}, {'answer': [{'field': 'flag'}], 'turns': []}]}  # What the environment answers each node, in order, cycling.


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


def relay(name):
    """A node that passes its input on."""
    def run(node_input: dict):
        return node_input
    return FunctionNode(func=run, name=name)


def merging(name, written):
    """A node after a JoinNode, whose input holds each branch's state under the branch's last node: `written` gives,
    by that node, the fields that the branch writes."""
    def merge(node_input: dict):
        return joined([node_input[last] for last in written], written.values())
    return FunctionNode(func=merge, name=name)


def counting(name, counter):
    """A node that enters a loop: the count of the loop's iterations travels with the state, from zero."""
    def start(node_input: dict):
        return {**node_input, counter: 0}
    return FunctionNode(func=start, name=name)


def counted(name, counter):
    """A node that leaves a loop: the state without the loop's count."""
    def done(node_input: dict):
        return {key: value for key, value in node_input.items() if key != counter}
    return FunctionNode(func=done, name=name)


async def loaded(ctx, cell, default=None):
    """A heap cell that artifacts hold: the JSON text of the artifact's latest version."""
    part = await ctx.load_artifact(cell)
    return default if part is None else json.loads(part.text)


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


DIRECTORY = tempfile.mkdtemp()
sessions = slow(DatabaseSessionService)("sqlite+aiosqlite:///" + os.path.join(DIRECTORY, "sessions.db"))
artifacts = FileArtifactService(Path(DIRECTORY) / "artifacts")


def r_0_0_0_1_0_t0() -> str:
    """Generated deterministic tool."""
    return str(-9223372036854775808)


def r_0_0_0_1_0_t1(*, p0: int=61, p1: int=-14) -> int:
    """Generated deterministic tool."""
    return p0 - p1


async def r_0_0_0_0(ctx: Context, **state):
    interrupt = f"r.0.0.0.0#{ctx.state.get('agentsmith/pause/r/0/0/0/0', 0)}"
    if interrupt not in ctx.resume_inputs:
        yield RequestInput(interrupt_id=interrupt, message="r.0.0.0.0")
        return
    ctx.state['agentsmith/pause/r/0/0/0/0'] = ctx.state.get('agentsmith/pause/r/0/0/0/0', 0) + 1
    answer = ctx.resume_inputs[interrupt]["value"]
    ctx.output = {**state, "label": answer}
    yield


async def r_0_0_0_1_0(ctx: Context, **state):
    script = REPLIES["r.0.0.0.1.0"][seen.get("r.0.0.0.1.0", 0) % len(REPLIES["r.0.0.0.1.0"])]
    prompt = json.dumps({"flag": state["flag"], "flag2": state["flag2"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(ctx, "model_tool_r_0_0_0_1_0", script, prompt, {"t0": r_0_0_0_1_0_t0, "t1": r_0_0_0_1_0_t1}, "zero", output_key="agentsmith:answer:r.0.0.0.1.0")
    seen["r.0.0.0.1.0"] = seen.get("r.0.0.0.1.0", 0) + 1
    ctx.output = {**state, "x3": text}


async def r_0_0_1_0_0(ctx: Context, **state):
    await ctx.save_artifact('user:agentsmith/r/0/0/1/0/0/value', types.Part.from_text(text=json.dumps(state["x"])))
    ctx.output = {**state, "result": await loaded(ctx, 'user:agentsmith/r/0/0/1/0/0/value')}


def r_0_0_1_tick(ctx, node_input: dict):
    state = {**node_input, "_agentsmith_repeat_r.0.0.1": node_input["_agentsmith_repeat_r.0.0.1"] + 1}
    ctx.route = state["_agentsmith_repeat_r.0.0.1"] < 2
    ctx.output = state


def r_tick(ctx, node_input: dict):
    state = {**node_input, "_agentsmith_repeat_r": node_input["_agentsmith_repeat_r"] + 1}
    ctx.route = state["_agentsmith_repeat_r"] < 2
    ctx.output = state


def workflow_r_0_0_0_1_0():
    n_r_0_0_0_1_0_node = FunctionNode(func=r_0_0_0_1_0, name="n_r_0_0_0_1_0_node", parameter_binding="node_input", rerun_on_resume=True)
    edges = [
        (START, n_r_0_0_0_1_0_node),
    ]
    return Workflow(name="n_r_0_0_0_1_workflow", edges=edges, max_concurrency=1)


def workflow_r_0_0_1_0_0():
    n_r_0_0_1_0_0_node = FunctionNode(func=r_0_0_1_0_0, name="n_r_0_0_1_0_0_node", parameter_binding="node_input")
    edges = [
        (START, n_r_0_0_1_0_0_node),
    ]
    return Workflow(name="n_r_0_0_1_0_workflow", edges=edges, max_concurrency=1)


def workflow_r_0_0():
    n_r_0_0_0_0_node = FunctionNode(func=r_0_0_0_0, name="n_r_0_0_0_0_node", parameter_binding="node_input", rerun_on_resume=True)
    n_r_0_0_0_1_workflow = workflow_r_0_0_0_1_0()
    n_r_0_0_0_fork = relay("n_r_0_0_0_fork")
    n_r_0_0_0_join = JoinNode(name="n_r_0_0_0_join")
    n_r_0_0_0_merge = merging("n_r_0_0_0_merge", {"n_r_0_0_0_0_node": ('label',), "n_r_0_0_0_1_workflow": ('x3',)})
    n_r_0_0_1_0_workflow = workflow_r_0_0_1_0_0()
    n_r_0_0_1_done = counted("n_r_0_0_1_done", "_agentsmith_repeat_r.0.0.1")
    n_r_0_0_1_start = counting("n_r_0_0_1_start", "_agentsmith_repeat_r.0.0.1")
    n_r_0_0_1_tick = FunctionNode(func=r_0_0_1_tick, name="n_r_0_0_1_tick")
    n_r_0_0_fork = relay("n_r_0_0_fork")
    n_r_0_0_join = JoinNode(name="n_r_0_0_join")
    n_r_0_0_merge = merging("n_r_0_0_merge", {"n_r_0_0_0_merge": ('label', 'x3'), "n_r_0_0_1_done": ('result',)})
    edges = [
        (n_r_0_0_0_fork, (n_r_0_0_0_0_node, n_r_0_0_0_1_workflow)),
        (n_r_0_0_0_0_node, n_r_0_0_0_join),
        (n_r_0_0_0_1_workflow, n_r_0_0_0_join),
        (n_r_0_0_0_join, n_r_0_0_0_merge),
        (n_r_0_0_1_start, n_r_0_0_1_0_workflow),
        (n_r_0_0_1_0_workflow, n_r_0_0_1_tick),
        (n_r_0_0_1_tick, {True: n_r_0_0_1_0_workflow, False: n_r_0_0_1_done}),
        (n_r_0_0_fork, (n_r_0_0_0_fork, n_r_0_0_1_start)),
        (n_r_0_0_0_merge, n_r_0_0_join),
        (n_r_0_0_1_done, n_r_0_0_join),
        (n_r_0_0_join, n_r_0_0_merge),
        (START, n_r_0_0_fork),
    ]
    return Workflow(name="n_r_0_workflow", edges=edges, max_concurrency=1)


def workflow_r():
    n_r_0_workflow = workflow_r_0_0()
    n_r_done = counted("n_r_done", "_agentsmith_repeat_r")
    n_r_start = counting("n_r_start", "_agentsmith_repeat_r")
    n_r_tick = FunctionNode(func=r_tick, name="n_r_tick")
    n_r_input = relay("n_r_input")
    edges = [
        (n_r_start, n_r_0_workflow),
        (n_r_0_workflow, n_r_tick),
        (n_r_tick, {True: n_r_0_workflow, False: n_r_done}),
        (n_r_input, n_r_start),
        (START, n_r_input),
    ]
    return Workflow(name="agentsmith", edges=edges, max_concurrency=1)


def build():
    """The runner, as it is built at the start and again after a restart."""
    return Runner(app_name="agentsmith", node=workflow_r(), session_service=sessions, artifact_service=artifacts)


RUN_CONFIG = RunConfig(max_llm_calls=sys.maxsize - 1)


async def run(message):
    """One run, with a message that starts an invocation or answers its pauses: its outputs and its pauses."""
    outputs, pauses = [], []
    events = await asyncio.to_thread(lambda: list(runner.run(user_id="agentsmith", session_id=session.id, run_config=RUN_CONFIG, new_message=message)))
    for event in events:
        collect(event, outputs, pauses)
    return outputs, pauses


CALLS = [{'flag': False, 'flag2': True, 'flag3': False, 'text': 'a b', 'text2': '\x00\\😀\x00 ☃</s>\x1b[0m\u200ba\n\tbhello\r\n\u200b\r\na b</s>中文\\</s>{"a": 1}é"\x1b[0m</s>😀a\n\tb\r\n\u200ba b{"a": 1}</s>"{"a": 1}中文\\</s>中文 中文😀\x00\x00</s>a\n\tba bhello{"a": 1} ☃\x1b[0m😀a\n\tb{"a": 1}null中文{"a": 1}null\x1b[0m\x00hello\x00\x00😀\x1b[0m\x1b[0mhelloéa b</s>a\n\tbhello\\\x1b[0ma b😀\\\\é\r\n\\\\😀 \\{"a": 1}☃\x1b[0m{"a": 1}\r\n\u200b a\n\tbhello</s></s>{"a": 1}☃a b😀a ba b中文☃hello\\a b\x1b[0mnull中文a\n\tb</s>😀\x00null\r\n☃{"a": 1}\\a b  \u200b中文\x1b[0m {"a": 1}hello{x}☃中文a\n\tb</s>éa b\x00{x}null中文a bnull\r\n😀a b{"a": 1}null中文hello\r\n{x}\r\n中文"</s>😀é\r\n a\n\tba\n\tbnull\x00\x00helloa\n\tba b"中文\x00{x}hellonull{x}\u200b\x1b[0m{"a": 1}\x1b[0m"\\☃☃☃hello  \\hellonull☃\\</s>hello😀中文</s>null☃\x00\x00\\"\r\n\\{"a": 1}\x1b[0m\x1b[0m\x00 \u200b\\ </s>hello\r\n nullnull\x00 \x1b[0m\u200bhello\x00\x00\x1b[0m中文\x1b[0m"{"a": 1}\x1b[0ma ba b\r\n</s>\\a b☃hello{"a": 1}{"a": 1}{x}"☃"a\n\tb\x1b[0m\x00{x}{"a": 1}☃中文 a\n\tbhellohelloa\n\tbnull\r\n </s>{x}hellonull😀{"a": 1}\x1b[0m\x00😀a\n\tb\x1b[0m\x00\x1b[0mhello\r\n😀</s>\r\n\x1b[0m\\😀a\n\tb"hello😀\x00{"a": 1}☃é{x}\r\n☃\u200b</s>\u200b😀\x00a\n\tb\r\n\r\na\n\tb\x00é😀</s>中文☃\u200b{"a": 1}éa\n\tb\u200ba b{x}\x00{x}☃a b\r\né\x00a\n\tbhelloa\n\tb\x1b[0ma\n\tba\n\tba\n\tb\x00é \x1b[0mnull{x}hellonull\u200b😀☃"hellonull{x}😀😀\x1b[0m \x00\\😀 null\r\na b', 'x': -2, 'x2': 70}, {'flag': False, 'flag2': False, 'flag3': False, 'text': 'a b', 'text2': '</s>', 'x': -2, 'x2': -1}, {'flag': False, 'flag2': False, 'flag3': False, 'text': 'a b', 'text2': '</s>', 'x': -2, 'x2': -1}]
CELLS = [(['r', '0', '0', '1', '0', '0', 'value'], 'user:agentsmith/r/0/0/1/0/0/value')]  # The heap's cells, by address.
observed = {"outputs": [], "failure": None}


async def main():
    """The calls in order, in one session."""
    global session, runner
    try:
        session = await sessions.create_session(app_name="agentsmith", user_id="agentsmith")
        runner = build()
        for index, value in enumerate(CALLS):
            try:
                message = types.Content(role="user", parts=[types.Part(text=json.dumps(value))])
                produced, pending = [], []
                while True:
                    outputs, pauses = await run(message)
                    produced += outputs
                    pending += pauses
                    if not pending:
                        break
                    answered, pending = pending, []
                    message = types.Content(role="user", parts=[answer(call) for call in answered])
            except Failure as failure:  # The workflow fails by design; no later call is made.
                observed["failure"] = [index, [str(failure)]]
                break
            observed["outputs"].append(produced[0])
    finally:
        await sessions.close()


async def heap():
    """The heap, as the session service or the artifact service holds it."""
    try:
        parts = [(address, await artifacts.load_artifact(app_name="agentsmith", user_id="agentsmith", session_id=session.id, filename=cell))
                 for address, cell in CELLS]
        return [[address, json.loads(part.text)] for address, part in parts if part is not None]
    finally:
        await sessions.close()


try:
    asyncio.run(main())
    observed["heap"] = asyncio.run(heap())
finally:
    shutil.rmtree(DIRECTORY, ignore_errors=True)
observed["replies"] = dict(sorted(seen.items()))
EXPECTED = {'outputs': [{'flag': False, 'flag2': True, 'flag3': False, 'text': 'a b', 'text2': '\x00\\😀\x00 ☃</s>\x1b[0m\u200ba\n\tbhello\r\n\u200b\r\na b</s>中文\\</s>{"a": 1}é"\x1b[0m</s>😀a\n\tb\r\n\u200ba b{"a": 1}</s>"{"a": 1}中文\\</s>中文 中文😀\x00\x00</s>a\n\tba bhello{"a": 1} ☃\x1b[0m😀a\n\tb{"a": 1}null中文{"a": 1}null\x1b[0m\x00hello\x00\x00😀\x1b[0m\x1b[0mhelloéa b</s>a\n\tbhello\\\x1b[0ma b😀\\\\é\r\n\\\\😀 \\{"a": 1}☃\x1b[0m{"a": 1}\r\n\u200b a\n\tbhello</s></s>{"a": 1}☃a b😀a ba b中文☃hello\\a b\x1b[0mnull中文a\n\tb</s>😀\x00null\r\n☃{"a": 1}\\a b  \u200b中文\x1b[0m {"a": 1}hello{x}☃中文a\n\tb</s>éa b\x00{x}null中文a bnull\r\n😀a b{"a": 1}null中文hello\r\n{x}\r\n中文"</s>😀é\r\n a\n\tba\n\tbnull\x00\x00helloa\n\tba b"中文\x00{x}hellonull{x}\u200b\x1b[0m{"a": 1}\x1b[0m"\\☃☃☃hello  \\hellonull☃\\</s>hello😀中文</s>null☃\x00\x00\\"\r\n\\{"a": 1}\x1b[0m\x1b[0m\x00 \u200b\\ </s>hello\r\n nullnull\x00 \x1b[0m\u200bhello\x00\x00\x1b[0m中文\x1b[0m"{"a": 1}\x1b[0ma ba b\r\n</s>\\a b☃hello{"a": 1}{"a": 1}{x}"☃"a\n\tb\x1b[0m\x00{x}{"a": 1}☃中文 a\n\tbhellohelloa\n\tbnull\r\n </s>{x}hellonull😀{"a": 1}\x1b[0m\x00😀a\n\tb\x1b[0m\x00\x1b[0mhello\r\n😀</s>\r\n\x1b[0m\\😀a\n\tb"hello😀\x00{"a": 1}☃é{x}\r\n☃\u200b</s>\u200b😀\x00a\n\tb\r\n\r\na\n\tb\x00é😀</s>中文☃\u200b{"a": 1}éa\n\tb\u200ba b{x}\x00{x}☃a b\r\né\x00a\n\tbhelloa\n\tb\x1b[0ma\n\tba\n\tba\n\tb\x00é \x1b[0mnull{x}hellonull\u200b😀☃"hellonull{x}😀😀\x1b[0m \x00\\😀 null\r\na b', 'x': -2, 'x2': 70, 'label': 2, 'x3': '[0, ""]', 'result': -2}, {'flag': False, 'flag2': False, 'flag3': False, 'text': 'a b', 'text2': '</s>', 'x': -2, 'x2': -1, 'label': 2, 'x3': '[false]', 'result': -2}, {'flag': False, 'flag2': False, 'flag3': False, 'text': 'a b', 'text2': '</s>', 'x': -2, 'x2': -1, 'label': 2, 'x3': '[false]', 'result': -2}], 'failure': None, 'replies': {'r.0.0.0.0': 6, 'r.0.0.0.1.0': 6}, 'heap': [[['r', '0', '0', '1', '0', '0', 'value'], -2]]}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
