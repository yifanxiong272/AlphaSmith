# A test case of α-Smith on adk 2.13.0: finding.
# Observed: agentsmith.contracts.SchemaViolation: step runs of ['r.0.0.0.0'] reported complete more than once
# Expected: the workflow fails by design, as the last lines state.

import asyncio
import functools
import inspect
import json
import time
import os
import shutil
import sys
import tempfile
from functools import reduce
from pathlib import Path
from uuid import uuid4

from google.adk.agents import LlmAgent
from google.adk.agents.run_config import RunConfig
from google.adk.apps.app import App, ResumabilityConfig
from google.adk.artifacts import FileArtifactService
from google.adk.events.request_input import RequestInput
from google.adk.flows.llm_flows.functions import REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins import BasePlugin
from google.adk.runners import Runner
from google.adk.sessions.sqlite_session_service import SqliteSessionService
from google.adk.tools import FunctionTool
from google.adk.utils.streaming_utils import StreamingResponseAggregator
from google.adk.workflow import START, FunctionNode, Workflow, node
from google.genai import types
from pydantic import Field


REPLIES = {'r.0.0.0.0': [-2147483648, 85], 'r.0.0.0.1': [{'answer': [{'call': 'c2'}, {'call': 'c1'}, {'call': 'c4'}, {'call': 'c0'}, {'call': 'c5'}, {'call': 'c3'}], 'turns': [[{'args': {'p0': 9007199254740993}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't1'}, {'args': {}, 'id': 'c2', 'name': 't1'}], [{'args': {}, 'id': 'c3', 'name': 't0'}, {'args': {'p0': 4611686018427387904}, 'id': 'c4', 'name': 't0'}, {'args': {'p0': -1}, 'id': 'c5', 'name': 't0'}]]}], 'r.1.0.0': [{'answer': [{'call': 'c0'}], 'turns': [[{'args': {'p0': 'a\n\tbhello{x}a\n\tba b   {x}中文é\x1b[0m\x1b[0m\r\na b"\r\na b😀😀a\n\tb{x}a b😀a ba ba ba b \x00a b"a\n\tb\x00中文\r\na b☃a b{"a": 1}中文\\nulla b hello hello\r\n{x}中文\r\n\\a\n\tb\u200b\x1b[0m\r\n😀😀☃null\r\n\x00😀null\u200b中文\x00{x}{"a": 1}\x00中文hellohelloé</s>"☃中文 énullnullnull\x1b[0ma\n\tb中文a b 中文</s>\\hello\r\n{"a": 1}{"a": 1}a b\\{"a": 1}😀"\r\n\x00"  hello☃{"a": 1}a\n\tba\n\tba\n\tb\r\n{"a": 1}{x}é\x00 </s>{x}"hello\u200b\r\n\u200b\x1b[0m\x00{x}a bhelloa\n\tb </s>\x1b[0m\x1b[0ma b☃é\\\x00{"a": 1}\\☃😀\u200ba\n\tb☃null\x1b[0m☃nulla\n\tb\u200bnullé \x1b[0m\\ \x00hello</s>hello "\x1b[0m😀{x}a\n\tbhellohelloé</s>\u200b</s>"☃éa ba\n\tb</s>\u200ba b{"a": 1}é☃中文中文 \u200ba\n\tb"helloéa\n\tb\u200bhelloé\u200b中文"\u200b☃😀{"a": 1}\x1b[0m\u200b\x1b[0m😀null{"a": 1} \r\n\x1b[0m a\n\tb😀\u200b</s>😀null😀énull  😀\r\n\u200b😀中文</s>a bhello\r\na b中文😀 \r\nhello☃</s>\x00{"a": 1}a\n\tba\n\tb"\r\n☃null\\\u200b"☃"\x1b[0m{x}hello{x}\x1b[0m\x1b[0m"\r\n{x}{"a": 1}"null\x1b[0m"😀中文😀\x00😀😀helloé中文☃é{"a": 1}"{"a": 1}😀a bé\\é\u200bhelloéé\x00" a\n\tb </s>é\x00\x1b[0mnull\\\r\n</s>中文\x1b[0m😀\x00a\n\tb\x1b[0m\u200bhello\r\n\r\n{x}☃😀 \\a b中文a\n\tb"a\n\tb\r\nnullhelloa béa béa\n\tb\x1b[0mhellohello</s>"{"a": 1} \u200b\x1b[0m énulla\n\tb\x1b[0m{"a": 1}☃\u200b☃中文null"\x1b[0mnull\x00\x00  éa\n\tb\x1b[0m\x1b[0ma\n\tb\r\n\u200bnull{x}\x00\x00a\n\tb\x1b[0mhello😀中文{"a": 1}{"a": 1}\x00中文"中文</s>\u200b\x00☃☃{x}{x}😀éhelloa\n\tb{"a": 1}\x00☃null☃a\n\tb😀 😀\\hellohello\r\né☃a\n\tbhello"\r\n\x00\u200b \r\n\x00</s>', 'p1': 'a b'}, 'id': 'c0', 'name': 't0'}]]}]}  # What the environment answers each node, in order, cycling.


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
sessions = slow(SqliteSessionService)(os.path.join(DIRECTORY, "sessions.db"))
artifacts = FileArtifactService(Path(DIRECTORY) / "artifacts")


def r_0_0_0_1_t0(*, p0: int=0) -> str:
    """Generated deterministic tool."""
    return str(p0)


def r_0_0_0_1_t1(*, p0: int=16) -> str:
    """Generated deterministic tool."""
    return str(p0)


def r_1_0_0_t0(*, p0: str='"a b\x1b[0ma\n\tba b"☃é {"a": 1}nulla b \\\r\n"\r\na b</s>hello{x}\\☃a b"" a béa\n\tb\r\na b中文\x1b[0m\\é\x1b[0mhello\x00\x1b[0ma bé{"a": 1}\x00\\</s>\x00hello</s>\u200b"☃{x}"{"a": 1}\x00\r\n\\\r\n\x1b[0m\x1b[0m{x}\\helloa\n\tb{x} \x1b[0m</s>helloé中文{x}中文\r\nnulla bhello☃☃a\n\tb{x}</s>\r\n\x00\u200b{"a": 1}\u200b{"a": 1}hello\r\na\n\tba ba b\x00\x1b[0m\\ hello\x1b[0m 😀a\n\tb😀</s></s>☃hello\x1b[0m </s>\x00é\x1b[0m hello\\中文☃\x1b[0m\r\n{"a": 1}中文a bé{"a": 1}nulla\n\tb{x}☃  \x00a\n\tb\x1b[0m☃\r\n{x}中文\r\na ba b\r\nnull😀 a bnull\r\n中文\x00a\n\tb\x1b[0m\\中文a\n\tbhello"null😀hello☃\x1b[0m "\\{"a": 1}a b"é\x00a\n\tb\\é\r\na\n\tb{x}😀\x00中文{x} \r\n\\\u200bhello😀hello😀😀\u200b</s>a b☃{"a": 1}😀\x00\r\n</s>\r\n中文\r\n ☃☃ 😀{x}\x00☃\x00a b</s>\x1b[0m 😀</s></s>中文éa ba\n\tb</s>中文{"a": 1}"\\hellonull\x00"nulla\n\tb</s>hello{x}\x1b[0ma\n\tba\n\tb\u200b\r\n\\😀☃hello中文a\n\tbnull\x1b[0m\r\n{"a": 1}\\a b""\x1b[0mhello中文é\r\nnull\x1b[0m"😀hello😀\u200b\\\u200b{"a": 1}a b\x1b[0m\u200b "hello{x}a\n\tba\n\tbé"null\\"hello</s>😀\r\n中文\x1b[0m\\\x1b[0mé\\ null中文☃😀nullhello中文\r\n中文', p1: str='hello\r\n\x1b[0mhello \\☃a b\u200bé\x1b[0m中文a\n\tb\x1b[0m\x00中文\u200b{x}a\n\tb☃a\n\tb\x1b[0mé\r\n{"a": 1}\x00\x1b[0m"a ba\n\tb\x00☃\r\n中文nullé</s>☃\r\n{x}\x1b[0ma b中文☃null\\ 😀 a\n\tbhello\r\nnull\r\nnulla b\x00☃\r\nhello😀\r\nnull\x00{x}hello{x}\\中文  \r\n{x} \u200b{x}😀\x00中文 \u200b\u200b"\x00\x1b[0m\x00{x}\u200b中文a\n\tb\x00</s>😀中文{"a": 1}null\u200bhello😀a\n\tba\n\tbhelloa\n\tb"😀a b \\a b中文</s>a b  😀\\\u200b☃\r\n{"a": 1}☃{"a": 1}\u200b "éa b hello</s>a b"\x1b[0ma b""hello{"a": 1}😀hello\r\n{"a": 1}a\n\tb\x00☃{"a": 1}\x1b[0m\x00helloa ba b☃{x} nulléa b a b\x1b[0ma\n\tb\\\x1b[0ma b☃hello\x1b[0m"é\x00\x1b[0m</s>a\n\tb null\x1b[0m\x1b[0m"\x00\x1b[0mnull\x00☃é\u200b中文</s> \x1b[0m</s>a\n\tb\x1b[0m{"a": 1}"énull\x1b[0m a\n\tb😀 é😀éa bhelloa\n\tb😀☃') -> str:
    """Generated deterministic tool."""
    return p0 + p1


def r_1_0_0_t1(*, p0: int=9223372036854775807) -> int:
    """Generated deterministic tool."""
    return -9 - p0


async def r_0_0_0_0(ctx, node_input: dict):
    state = node_input
    interrupt = "r.0.0.0.0"
    if interrupt not in ctx.resume_inputs:
        yield RequestInput(interrupt_id=interrupt, message="r.0.0.0.0")
        return
    answer = ctx.resume_inputs[interrupt]["value"]
    yield {**state, "x2": answer}


async def r_0_0_0_1(ctx, node_input: dict):
    state = node_input
    script = REPLIES["r.0.0.0.1"][seen.get("r.0.0.0.1", 0) % len(REPLIES["r.0.0.0.1"])]
    prompt = json.dumps({"text2": state["text2"], "x": state["x"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(ctx, "model_tool_r_0_0_0_1", script, prompt, {"t0": r_0_0_0_1_t0, "t1": r_0_0_0_1_t1}, "shift_int")
    seen["r.0.0.0.1"] = seen.get("r.0.0.0.1", 0) + 1
    return {**state, "text": text}


async def r_1_0_0(ctx, node_input: dict):
    state = node_input
    script = REPLIES["r.1.0.0"][seen.get("r.1.0.0", 0) % len(REPLIES["r.1.0.0"])]
    prompt = json.dumps({"flag": state["flag"], "text": state["text"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(ctx, "model_tool_r_1_0_0", script, prompt, {"t0": r_1_0_0_t0, "t1": r_1_0_0_t1}, "shift_int")
    seen["r.1.0.0"] = seen.get("r.1.0.0", 0) + 1
    return {**state, "text2": text}


async def r_1_0_1(ctx, node_input: dict):
    state = node_input
    await ctx.save_artifact('user:agentsmith/r/1/0/1/value', types.Part.from_text(text=json.dumps(state["x2"])))
    return {**state, "x3": await loaded(ctx, 'user:agentsmith/r/1/0/1/value')}


async def r_1_1_0(ctx, node_input: dict):
    state = node_input
    if state["flag2"]:
        raise Failure("r.1.1.0")
    return {**state, "k": state["k"]}


def workflow_r():
    n_r_0_0_0_0_node = FunctionNode(func=r_0_0_0_0, name="n_r_0_0_0_0_node", rerun_on_resume=True)
    n_r_0_0_0_1_node = FunctionNode(func=r_0_0_0_1, name="n_r_0_0_0_1_node", rerun_on_resume=True)
    n_r_1_0_0_node = FunctionNode(func=r_1_0_0, name="n_r_1_0_0_node", rerun_on_resume=True)
    n_r_1_0_1_node = FunctionNode(func=r_1_0_1, name="n_r_1_0_1_node")

    async def r_1_0_branch(ctx, node_input: dict):
        state = node_input["state"]
        if node_input["branch"] == 0:
            state = await ctx.run_node(n_r_1_0_0_node, node_input=state)
        elif node_input["branch"] == 1:
            state = await ctx.run_node(n_r_1_0_1_node, node_input=state)
        return state

    n_r_1_0_branches = node(r_1_0_branch, name="n_r_1_0_branches", rerun_on_resume=True, parallel_worker=True, max_parallel_workers=1)

    n_r_1_1_0_node = FunctionNode(func=r_1_1_0, name="n_r_1_1_0_node")

    async def r_1_1_instance(ctx, node_input: dict):
        state = node_input
        state = await ctx.run_node(n_r_1_1_0_node, node_input=state)
        return state

    n_r_1_1_instances = node(r_1_1_instance, name="n_r_1_1_instances", rerun_on_resume=True, parallel_worker=True, max_parallel_workers=1)

    async def r_1_1_map(ctx, node_input: dict):
        items = [{**node_input, "k": index} for index in range(max(0, min(node_input["x3"], 3)))]
        updates = await ctx.run_node(n_r_1_1_instances, node_input=items) if items else []
        return {**node_input, "k": reduce(lambda a, b: a + b, (update["k"] for update in updates), 0)}

    async def orchestrate(ctx, node_input: dict):
        state = node_input
        for _ in range(1):
            if not state["flag"]:
                break
            for _ in range(3):
                if not state["flag"]:
                    break
                state = await ctx.run_node(n_r_0_0_0_0_node, node_input=state)
                state = await ctx.run_node(n_r_0_0_0_1_node, node_input=state)
        branches = await ctx.run_node(n_r_1_0_branches, node_input=[{"branch": index, "state": state} for index in range(2)])
        state = joined(branches, [('text2',), ('x3',)])
        state = await r_1_1_map(ctx, state)
        return state

    edges = [
        (START, FunctionNode(func=orchestrate, name="n_r_orchestrator", rerun_on_resume=True)),
    ]
    return Workflow(name="agentsmith", edges=edges, max_concurrency=1)


def build():
    """The runner, as it is built at the start and again after a restart."""
    return Runner(app=App(name="agentsmith", root_agent=workflow_r(), plugins=[BasePlugin(name="agentsmith")], resumability_config=ResumabilityConfig(is_resumable=True)), session_service=sessions, artifact_service=artifacts)


RUN_CONFIG = RunConfig(max_llm_calls=sys.maxsize - 1)


async def run(message):
    """One run: its outputs and its pauses. A message starts an invocation or answers its pauses;
    without one, the failed invocation resumes."""
    global invocation
    outputs, pauses = [], []
    begun = {"new_message": message} if message else {"invocation_id": invocation}
    async for event in runner.run_async(user_id="agentsmith", session_id=session.id, run_config=RUN_CONFIG, **begun):
        invocation = event.invocation_id
        collect(event, outputs, pauses)
    return outputs, pauses


RESUMES = 2  # How often a failed call is resumed.
RESUMABLE = ['r.1.1.0']  # The failures that a call is resumed from.


async def attempt(message):
    """Run, and resume the invocation after a failure that the input resumes."""
    global runner, resumed
    while True:
        try:
            return await run(message)
        except Failure as failure:
            if resumed == RESUMES or str(failure) not in RESUMABLE:
                raise
        resumed, message = resumed + 1, None


CALLS = [{'flag': True, 'flag2': True, 'text': '"', 'text2': '\x1b[0ma\n\tb\x00\u200b\x00\x1b[0mhello{"a": 1}\x00hello\r\n中文"\x1b[0m☃中文hello\x1b[0m😀</s>中文\\hello</s>"\r\n</s>☃"\\null a bnullhello"\x1b[0m </s>\u200ba b</s>helloa\n\tbhello中文é  a\n\tb\\\x00\x00{x}hello中文null中文\x1b[0m\r\n☃a ba\n\tb中文 ☃\r\nhelloé😀{"a": 1}{"a": 1}hello \u200b\\\r\n\x1b[0m\\\x00\\hello😀\r\n\\\\😀😀nulla\n\tb\x00\\a\n\tbhello ☃\x00 a bhellonull{x}☃\x1b[0m\x00\x1b[0m\x1b[0m\x1b[0ma b😀\x00', 'x': 22, 'x2': -2}, {'flag': True, 'flag2': True, 'text': '"', 'text2': '\x1b[0ma\n\tb\x00\u200b\x00\x1b[0mhello{"a": 1}\x00hello\r\n中文"\x1b[0m☃中文hello\x1b[0m😀</s>中文\\hello</s>"\r\n</s>☃"\\null a bnullhello"\x1b[0m </s>\u200ba b</s>helloa\n\tbhello中文é  a\n\tb\\\x00\x00{x}hello中文null中文\x1b[0m\r\n☃a ba\n\tb中文 ☃\r\nhelloé😀{"a": 1}{"a": 1}hello \u200b\\\r\n\x1b[0m\\\x00\\hello😀\r\n\\\\😀😀nulla\n\tb\x00\\a\n\tbhello ☃\x00 a bhellonull{x}☃\x1b[0m\x00\x1b[0m\x1b[0m\x1b[0ma b😀\x00', 'x': 22, 'x2': -2}, {'flag': False, 'flag2': False, 'text': '</s>', 'text2': 'null', 'x': 1, 'x2': 8}, {'flag': True, 'flag2': True, 'text': '{"a": 1}', 'text2': '☃', 'x': 9007199254740993, 'x2': 9007199254740993}, {'flag': False, 'flag2': False, 'text': '</s>', 'text2': 'null', 'x': 1, 'x2': 8}]
CELLS = [(['r', '1', '0', '1', 'value'], 'user:agentsmith/r/1/0/1/value')]  # The heap's cells, by address.
observed = {"outputs": [], "failure": None}


async def main():
    """The calls in order, in one session."""
    global session, runner, resumed, invocation
    session = await sessions.create_session(app_name="agentsmith", user_id="agentsmith")
    runner = build()
    for index, value in enumerate(CALLS):
        try:
            resumed, invocation = 0, None
            message = types.Content(role="user", parts=[types.Part(text=json.dumps(value))])
            produced, pending = [], []
            while True:
                outputs, pauses = await attempt(message)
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


async def heap():
    """The heap, as the session service or the artifact service holds it."""
    parts = [(address, await artifacts.load_artifact(app_name="agentsmith", user_id="agentsmith", session_id=session.id, filename=cell))
             for address, cell in CELLS]
    return [[address, json.loads(part.text)] for address, part in parts if part is not None]


try:
    asyncio.run(main())
    observed["heap"] = asyncio.run(heap())
finally:
    shutil.rmtree(DIRECTORY, ignore_errors=True)
observed["replies"] = dict(sorted(seen.items()))
EXPECTED = {'outputs': [{'flag': True, 'flag2': True, 'text': '["16", "16", "4611686018427387905", "9007199254740994", "0", "0"]', 'text2': '["a\\n\\tbhello{x}a\\n\\tba b   {x}中文é\\u001b[0m\\u001b[0m\\r\\na b\\"\\r\\na b😀😀a\\n\\tb{x}a b😀a ba ba ba b \\u0000a b\\"a\\n\\tb\\u0000中文\\r\\na b☃a b{\\"a\\": 1}中文\\\\nulla b hello hello\\r\\n{x}中文\\r\\n\\\\a\\n\\tb\u200b\\u001b[0m\\r\\n😀😀☃null\\r\\n\\u0000😀null\u200b中文\\u0000{x}{\\"a\\": 1}\\u0000中文hellohelloé</s>\\"☃中文 énullnullnull\\u001b[0ma\\n\\tb中文a b 中文</s>\\\\hello\\r\\n{\\"a\\": 1}{\\"a\\": 1}a b\\\\{\\"a\\": 1}😀\\"\\r\\n\\u0000\\"  hello☃{\\"a\\": 1}a\\n\\tba\\n\\tba\\n\\tb\\r\\n{\\"a\\": 1}{x}é\\u0000 </s>{x}\\"hello\u200b\\r\\n\u200b\\u001b[0m\\u0000{x}a bhelloa\\n\\tb </s>\\u001b[0m\\u001b[0ma b☃é\\\\\\u0000{\\"a\\": 1}\\\\☃😀\u200ba\\n\\tb☃null\\u001b[0m☃nulla\\n\\tb\u200bnullé \\u001b[0m\\\\ \\u0000hello</s>hello \\"\\u001b[0m😀{x}a\\n\\tbhellohelloé</s>\u200b</s>\\"☃éa ba\\n\\tb</s>\u200ba b{\\"a\\": 1}é☃中文中文 \u200ba\\n\\tb\\"helloéa\\n\\tb\u200bhelloé\u200b中文\\"\u200b☃😀{\\"a\\": 1}\\u001b[0m\u200b\\u001b[0m😀null{\\"a\\": 1} \\r\\n\\u001b[0m a\\n\\tb😀\u200b</s>😀null😀énull  😀\\r\\n\u200b😀中文</s>a bhello\\r\\na b中文😀 \\r\\nhello☃</s>\\u0000{\\"a\\": 1}a\\n\\tba\\n\\tb\\"\\r\\n☃null\\\\\u200b\\"☃\\"\\u001b[0m{x}hello{x}\\u001b[0m\\u001b[0m\\"\\r\\n{x}{\\"a\\": 1}\\"null\\u001b[0m\\"😀中文😀\\u0000😀😀helloé中文☃é{\\"a\\": 1}\\"{\\"a\\": 1}😀a bé\\\\é\u200bhelloéé\\u0000\\" a\\n\\tb </s>é\\u0000\\u001b[0mnull\\\\\\r\\n</s>中文\\u001b[0m😀\\u0000a\\n\\tb\\u001b[0m\u200bhello\\r\\n\\r\\n{x}☃😀 \\\\a b中文a\\n\\tb\\"a\\n\\tb\\r\\nnullhelloa béa béa\\n\\tb\\u001b[0mhellohello</s>\\"{\\"a\\": 1} \u200b\\u001b[0m énulla\\n\\tb\\u001b[0m{\\"a\\": 1}☃\u200b☃中文null\\"\\u001b[0mnull\\u0000\\u0000  éa\\n\\tb\\u001b[0m\\u001b[0ma\\n\\tb\\r\\n\u200bnull{x}\\u0000\\u0000a\\n\\tb\\u001b[0mhello😀中文{\\"a\\": 1}{\\"a\\": 1}\\u0000中文\\"中文</s>\u200b\\u0000☃☃{x}{x}😀éhelloa\\n\\tb{\\"a\\": 1}\\u0000☃null☃a\\n\\tb😀 😀\\\\hellohello\\r\\né☃a\\n\\tbhello\\"\\r\\n\\u0000\u200b \\r\\n\\u0000</s>a b"]', 'x': 22, 'x2': -2147483648, 'x3': -2147483648, 'k': 0}], 'failure': [1, ['r.1.1.0']], 'replies': {'r.0.0.0.0': 6, 'r.0.0.0.1': 6, 'r.1.0.0': 2}, 'heap': [[['r', '1', '0', '1', 'value'], 85]]}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
