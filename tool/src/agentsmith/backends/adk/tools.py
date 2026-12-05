"""Native FunctionTool calls and model runs through ADK's LlmAgent tool loop.

Only the model's replies are scripted: the agent's native flow parses the calls,
runs the tools, applies before_tool_callback and returns FunctionResponses.
"""

from collections.abc import AsyncGenerator, Awaitable, Callable
from typing import Any
from uuid import uuid4

from google.adk.agents import LlmAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.tools import FunctionTool
from google.adk.utils.streaming_utils import StreamingResponseAggregator
from google.genai import types
from pydantic import Field

from ...contracts import SchemaViolation
from ...ir import Node
from ...models import ERROR
from ...tools import ToolFailure, arguments, build_callable, definition_type, shift_int, tool_name
from ..native import model_reply, pieces


ToolCall = Callable[[dict[str, Any], Any], Awaitable[dict[str, Any]]]
OUTPUT = "agentsmith:answer:"  # A model node's output key in the session state, apart from every heap cell's.


class ScriptedModel(BaseLlm):
    """A model that replays one script; every reply is derived from the request contents it receives.

    Asked to stream, it streams as ADK's Gemini model does: provider chunks, here the answer per
    character or each call whole, go through ADK's response aggregator, which yields partial responses
    and then the aggregate.

    Its call ids are the script's, qualified by the run, so that they are unique within the session, as a
    provider's are: ADK looks a confirmed call up by its id over the whole session."""

    model: str = "agentsmith-scripted"
    agent: dict
    script: dict
    run: str = Field(default_factory=lambda: uuid4().hex)

    async def generate_content_async(self, llm_request, stream=False) -> AsyncGenerator[LlmResponse, None]:
        outputs = {tool["name"]: definition_type(tool["definition"])[1] for tool in self.agent["tools"]}
        prompts, history, results, answered = [], [], {}, False
        for content in llm_request.contents:
            parts = content.parts or []
            calls = [part.function_call for part in parts if part.function_call]
            if content.role == "model":
                if calls:
                    history.append([(call.id, call.name, dict(call.args or {})) for call in calls])
                elif any(part.text for part in parts):
                    answered = True
            else:
                prompts += [part.text for part in parts if part.text]
            for part in parts:
                response = part.function_response
                if response is None:
                    continue
                result = response.response
                if (response.id in results or response.name not in outputs or not isinstance(result, dict)
                        or set(result) not in ({"result"}, {"error"})):
                    raise SchemaViolation("a tool call was answered twice or without a typed result")
                results[response.id] = (response.name, result["result"] if "result" in result else ERROR)
        if len(prompts) != 1:
            raise SchemaViolation("the model did not receive exactly one prompt")
        # A result answers a call by its full id, which names the run that made it, before the script's ids,
        # which recur across runs, are compared.
        ids = {call_id: scripted(call_id) for turn in history for call_id, _, _ in turn}
        if not set(results) <= set(ids):
            raise SchemaViolation("a tool result answers a call that the conversation does not carry")
        history = [[(ids[call_id], name, args) for call_id, name, args in turn] for turn in history]
        results = {ids[call_id]: result for call_id, result in results.items()}
        reply = model_reply(self.agent, self.script, prompts[0], history, results, answered)
        parts = ([types.Part(text=piece) for piece in (pieces(reply) if stream else [reply])] if isinstance(reply, str)
                 else [types.Part(function_call=types.FunctionCall(
                           id=f"{self.run}:{call['id']}", name=call["name"], args=call["args"])) for call in reply])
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


def scripted(call_id: str | None) -> str:
    """The script's id of a call that a ScriptedModel made."""
    return (call_id or "").partition(":")[2]


def invoke_call(node: Node) -> ToolCall:
    call = node.params["call"]
    tool = FunctionTool(build_callable(call["tool"], tool_name(node.uid)))

    async def invoke(state, ctx):
        # run_node executes the tool as a workflow node; omitted arguments use native defaults.
        return {call["dst"]: await ctx.run_node(tool, arguments(call["args"], state))}

    return invoke


def _agent_passes(callback_context):
    return None  # A callback returning None leaves the run to ADK.


def _request_passes(callback_context, llm_request):
    return None


def _response_passes(callback_context, llm_response):
    return None


def _error_passes(callback_context, llm_request, error):
    return None  # The model's error stands.


def _result_passes(tool, args, tool_context, tool_response):
    return None  # The tool's response stands.


def model_run(node: Node, approval: bool = False, callbacks: bool = False, output_key: bool = False):
    """One run of LlmAgent's native tool loop, with before_tool_callback as the interceptor. With
    `approval`, every tool requires confirmation (`require_confirmation`), which pauses the workflow. With
    `callbacks`, the agent also has before and after agent and model callbacks, a model error callback and an
    after-tool callback, all of which return None; with
    `output_key`, it saves its answer in the session state under a key of its own, which nothing reads."""
    agent = node.params["agent"]
    outputs = {tool["name"]: definition_type(tool["definition"])[1] for tool in agent["tools"]}
    tools = [FunctionTool(build_callable(tool["definition"], tool["name"]), require_confirmation=approval)
             for tool in agent["tools"]]
    mode = agent["interceptor"]

    def intercept(tool, args, tool_context):
        if mode == "zero":
            return {"result": outputs[tool.name].python_type()}
        if mode == "shift_int":
            args.update(shift_int(args))  # The callback rewrites arguments in place.
        return None

    def surfaced(tool, args, tool_context, error):
        """A failing tool's error result for the model; any other exception propagates."""
        return {"error": "failed"} if isinstance(error, ToolFailure) else None

    async def run(ctx, script, prompt):
        # A fresh agent and model per run, as for a new conversation.
        hooks = dict(before_agent_callback=_agent_passes, after_agent_callback=_agent_passes,
                     before_model_callback=_request_passes, after_model_callback=_response_passes,
                     on_model_error_callback=_error_passes, after_tool_callback=_result_passes) if callbacks else {}
        llm_agent = LlmAgent(name="model_" + tool_name(node.uid), model=ScriptedModel(agent=agent, script=script),
                             tools=tools, before_tool_callback=intercept if mode != "none" else None,
                             on_tool_error_callback=surfaced, output_key=OUTPUT + node.uid if output_key else None,
                             **hooks)
        answer = await ctx.run_node(llm_agent, prompt)
        if not isinstance(answer, str):
            raise SchemaViolation("the agent run did not end with the model's answer")
        return answer

    return run
