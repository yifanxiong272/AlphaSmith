# A test case of α-Smith on adk 2.13.0: finding.
# Observed: agentsmith.contracts.SchemaViolation: r.0.1.0.0 paused anew 6 times in a call that runs it 5

import asyncio
import functools
import inspect
import json
import time
import sys
from uuid import uuid4

from google.adk.agents import LlmAgent
from google.adk.agents.run_config import RunConfig, StreamingMode, ToolThreadPoolConfig
from google.adk.flows.llm_flows.functions import REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import FunctionTool
from google.adk.utils.streaming_utils import StreamingResponseAggregator
from google.adk.workflow import START, FunctionNode, Workflow
from google.genai import types
from pydantic import Field


REPLIES = {'r.0.1.0.0': [{'answer': [{'field': 'x'}, {'call': 'c4'}, {'call': 'c0'}, {'call': 'c1'}, {'call': 'c2'}, {'call': 'c3'}], 'turns': [[{'args': {'p0': '{"a": 1}'}, 'id': 'c0', 'name': 't0'}, {'args': {'p0': 'a b', 'p1': 'a b{"a": 1}</s>\u200b\\hello"{x}中文"\x1b[0m\x1b[0m \x00☃😀a bé\u200b</s>a bnull\x00\x1b[0m</s>a b {x}</s>{x} hello"a\n\tbnullhello\u200b☃a\n\tb\x00hello{x}a b\u200b\x00\\null☃\r\n{"a": 1}\r\n{x}{x}\\中文{"a": 1}a\n\tba bnull\x00\x1b[0mhello\x1b[0ma\n\tb\x00\r\n{x} 😀a\n\tb\x00</s>null\r\na\n\tb\x1b[0m\r\n\u200b\r\n😀\x00{x}a\n\tb\x1b[0m{"a": 1}☃</s>\x1b[0m😀\r\n" \r\n"a b😀\u200bé \r\na b\r\n</s>{"a": 1}☃😀中文helloa b中文\u200bnull{"a": 1}\x1b[0m{x}a b{"a": 1}中文{x}"{"a": 1}中文a ba\n\tbénull\u200ba\n\tb☃☃{"a": 1}hello😀é</s>中文\x1b[0m{"a": 1}\r\n{x}"null</s>a b{"a": 1}☃é\\a ba b\x00{"a": 1}a\n\tba\n\tb\x00{"a": 1} a b \u200b\x1b[0m{x}☃"helloé😀{"a": 1}\r\n😀{x}中文a\n\tbé"a ba b\x1b[0m中文</s>hellohello中文</s>\x1b[0m\u200b\\a\n\tb{x}{"a": 1}</s>é\\a ba\n\tb{"a": 1}</s>\r\na\n\tb\\a b\\\r\na\n\tb\u200b☃null\x00😀\\</s>hello😀\r\n☃\r\n\r\n\x1b[0m{x}a b\x00null\r\n"\x1b[0m\x00\x1b[0mnullnull中文☃a b\r\n ☃☃{x}é☃{x}😀\r\n hello中文\r\n\r\n😀nullnulla b\x00😀\r\n{"a": 1}hello☃"</s>hello\u200b☃é\x1b[0mhello\x1b[0m\u200b"{x}'}, 'id': 'c1', 'name': 't0'}, {'args': {'p0': '\u200b'}, 'id': 'c2', 'name': 't0'}], [{'args': {'p0': '</s>', 'p1': '中文'}, 'id': 'c3', 'name': 't0'}, {'args': {'p0': '\r\n'}, 'id': 'c4', 'name': 't0'}]]}, {'answer': [{'field': 'flag'}], 'turns': []}]}  # What the environment answers each node, in order, cycling.


seen: dict = {}  # The replies each node consumed.


class Failure(Exception):
    """A failure that the workflow raises by design, named after the node that raises it."""


def reply(uid):
    """A node's next reply: its k-th interaction with the environment gets its k-th reply."""
    seen[uid] = seen.get(uid, 0) + 1
    return REPLIES[uid][(seen[uid] - 1) % len(REPLIES[uid])]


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


def r_0_1_0_0_t0(*, p0: str, p1: str='hello') -> str:
    """Generated deterministic tool."""
    return p0 + p1


def r_0_1_0_0_t1() -> bool:
    """Generated deterministic tool."""
    return 2147483647 < 9007199254740993


def r_0_0_0_0(ctx, node_input: dict):
    state = node_input
    yield {**state, "y": str(state["x"])}


def r_0_0_1_0(ctx, node_input: dict):
    state = node_input
    ctx.state['agentsmith/r/0/0/1/0/value'] = state["x"]
    yield {**state, "x": ctx.state.get('agentsmith/r/0/0/1/0/value')}


async def r_0_1_0_0(ctx, node_input: dict):
    state = node_input
    script = REPLIES["r.0.1.0.0"][seen.get("r.0.1.0.0", 0) % len(REPLIES["r.0.1.0.0"])]
    prompt = json.dumps({"flag": state["flag"], "x": state["x"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(ctx, "model_tool_r_0_1_0_0", script, prompt, {"t0": r_0_1_0_0_t0, "t1": r_0_1_0_0_t1}, "shift_int", approval=True)
    seen["r.0.1.0.0"] = seen.get("r.0.1.0.0", 0) + 1
    return {**state, "y": text}


def workflow_r_0_0_0_0():
    n_r_0_0_0_0_node = FunctionNode(func=r_0_0_0_0, name="n_r_0_0_0_0_node", timeout=3600.0)

    async def orchestrate(ctx, node_input: dict):
        state = node_input
        state = await ctx.run_node(n_r_0_0_0_0_node, node_input=state)
        return state

    edges = [
        (START, FunctionNode(func=orchestrate, name="n_r_0_0_0_0_orchestrator", rerun_on_resume=True)),
    ]
    return Workflow(name="n_r_0_0_0_workflow", edges=edges, timeout=3600.0)


def workflow_r_0_0_1_0():
    n_r_0_0_1_0_node = FunctionNode(func=r_0_0_1_0, name="n_r_0_0_1_0_node", timeout=3600.0)

    async def orchestrate(ctx, node_input: dict):
        state = node_input
        state = await ctx.run_node(n_r_0_0_1_0_node, node_input=state)
        return state

    edges = [
        (START, FunctionNode(func=orchestrate, name="n_r_0_0_1_0_orchestrator", rerun_on_resume=True)),
    ]
    return Workflow(name="n_r_0_0_1_workflow", edges=edges, timeout=3600.0)


def workflow_r_0_1_0_0():
    n_r_0_1_0_0_node = FunctionNode(func=r_0_1_0_0, name="n_r_0_1_0_0_node", rerun_on_resume=True, timeout=3600.0)

    async def orchestrate(ctx, node_input: dict):
        state = node_input
        state = await ctx.run_node(n_r_0_1_0_0_node, node_input=state)
        return state

    edges = [
        (START, FunctionNode(func=orchestrate, name="n_r_0_1_0_0_orchestrator", rerun_on_resume=True)),
    ]
    return Workflow(name="n_r_0_1_0_workflow", edges=edges, timeout=3600.0)


def workflow_r_0_1_0():
    n_r_0_1_0_workflow = workflow_r_0_1_0_0()

    async def orchestrate(ctx, node_input: dict):
        state = node_input
        state = await ctx.run_node(n_r_0_1_0_workflow, node_input=state)
        return state

    edges = [
        (START, FunctionNode(func=orchestrate, name="n_r_0_1_0_orchestrator", rerun_on_resume=True)),
    ]
    return Workflow(name="n_r_0_1_workflow", edges=edges, timeout=3600.0)


def workflow_r_0():
    n_r_0_0_0_workflow = workflow_r_0_0_0_0()
    n_r_0_0_1_workflow = workflow_r_0_0_1_0()
    n_r_0_1_workflow = workflow_r_0_1_0()

    async def orchestrate(ctx, node_input: dict):
        state = node_input
        state = await ctx.run_node(n_r_0_0_0_workflow, node_input=state)
        state = await ctx.run_node(n_r_0_0_1_workflow, node_input=state)
        state = await ctx.run_node(n_r_0_1_workflow, node_input=state)
        return state

    edges = [
        (START, FunctionNode(func=orchestrate, name="n_r_0_orchestrator", rerun_on_resume=True)),
    ]
    return Workflow(name="n_r_workflow", edges=edges, timeout=3600.0)


def workflow_r():
    n_r_workflow = workflow_r_0()

    async def orchestrate(ctx, node_input: dict):
        state = node_input
        state = await ctx.run_node(n_r_workflow, node_input=state)
        return state

    edges = [
        (START, FunctionNode(func=orchestrate, name="n_r_orchestrator", rerun_on_resume=True)),
    ]
    return Workflow(name="agentsmith", edges=edges, timeout=3600.0)


def build():
    """The runner, as it is built at the start and again after a restart."""
    return Runner(app_name="agentsmith", node=workflow_r(), session_service=sessions)


RUN_CONFIG = RunConfig(max_llm_calls=sys.maxsize - 1, tool_thread_pool_config=ToolThreadPoolConfig(max_workers=4), streaming_mode=StreamingMode.SSE)


async def run(message):
    """One run, with a message that starts an invocation or answers its pauses: its outputs and its pauses."""
    outputs, pauses = [], []
    async for event in runner.run_async(user_id="agentsmith", session_id=session.id, run_config=RUN_CONFIG, new_message=message):
        collect(event, outputs, pauses)
    return outputs, pauses


CALLS = [{'flag': False, 'x': 9007199254740993}]
CELLS = [(['r', '0', '0', '1', '0', 'value'], 'agentsmith/r/0/0/1/0/value')]  # The heap's cells, by address.
observed = {"outputs": [], "failure": None}


async def main():
    """The calls in order, in one session."""
    global session, runner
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
                answered, pending = pending[:1], pending[1:]
                message = types.Content(role="user", parts=[answer(call) for call in answered])
                runner = build()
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
EXPECTED = {'outputs': [{'flag': False, 'x': 9007199254740993, 'y': '[9007199254740993, "\\r\\nhello", "{\\"a\\": 1}hello", "a ba b{\\"a\\": 1}</s>\u200b\\\\hello\\"{x}中文\\"\\u001b[0m\\u001b[0m \\u0000☃😀a bé\u200b</s>a bnull\\u0000\\u001b[0m</s>a b {x}</s>{x} hello\\"a\\n\\tbnullhello\u200b☃a\\n\\tb\\u0000hello{x}a b\u200b\\u0000\\\\null☃\\r\\n{\\"a\\": 1}\\r\\n{x}{x}\\\\中文{\\"a\\": 1}a\\n\\tba bnull\\u0000\\u001b[0mhello\\u001b[0ma\\n\\tb\\u0000\\r\\n{x} 😀a\\n\\tb\\u0000</s>null\\r\\na\\n\\tb\\u001b[0m\\r\\n\u200b\\r\\n😀\\u0000{x}a\\n\\tb\\u001b[0m{\\"a\\": 1}☃</s>\\u001b[0m😀\\r\\n\\" \\r\\n\\"a b😀\u200bé \\r\\na b\\r\\n</s>{\\"a\\": 1}☃😀中文helloa b中文\u200bnull{\\"a\\": 1}\\u001b[0m{x}a b{\\"a\\": 1}中文{x}\\"{\\"a\\": 1}中文a ba\\n\\tbénull\u200ba\\n\\tb☃☃{\\"a\\": 1}hello😀é</s>中文\\u001b[0m{\\"a\\": 1}\\r\\n{x}\\"null</s>a b{\\"a\\": 1}☃é\\\\a ba b\\u0000{\\"a\\": 1}a\\n\\tba\\n\\tb\\u0000{\\"a\\": 1} a b \u200b\\u001b[0m{x}☃\\"helloé😀{\\"a\\": 1}\\r\\n😀{x}中文a\\n\\tbé\\"a ba b\\u001b[0m中文</s>hellohello中文</s>\\u001b[0m\u200b\\\\a\\n\\tb{x}{\\"a\\": 1}</s>é\\\\a ba\\n\\tb{\\"a\\": 1}</s>\\r\\na\\n\\tb\\\\a b\\\\\\r\\na\\n\\tb\u200b☃null\\u0000😀\\\\</s>hello😀\\r\\n☃\\r\\n\\r\\n\\u001b[0m{x}a b\\u0000null\\r\\n\\"\\u001b[0m\\u0000\\u001b[0mnullnull中文☃a b\\r\\n ☃☃{x}é☃{x}😀\\r\\n hello中文\\r\\n\\r\\n😀nullnulla b\\u0000😀\\r\\n{\\"a\\": 1}hello☃\\"</s>hello\u200b☃é\\u001b[0mhello\\u001b[0m\u200b\\"{x}", "\u200bhello", "</s>中文"]'}], 'failure': None, 'replies': {'r.0.1.0.0': 1}, 'heap': [[['r', '0', '0', '1', '0', 'value'], 9007199254740993]]}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
