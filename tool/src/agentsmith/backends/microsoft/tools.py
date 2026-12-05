"""Native FunctionTools, and model runs through the native agent loop; only provider replies are scripted."""

import json
from collections.abc import Awaitable, Callable
from typing import Any

from agent_framework import (Agent, BaseChatClient, ChatMiddlewareLayer, ChatResponse, ChatResponseUpdate, Content,
                             ContextProvider, FunctionInvocationLayer, FunctionTool, Message, ResponseStream,
                             ToolApprovalMiddleware, agent_middleware, chat_middleware, function_middleware)

from ...contracts import SchemaViolation
from ...ir import Node
from ...models import ERROR, MAX_TURNS
from ...tools import ToolFailure, build_callable, definition_type, shift_int, tool_name
from ..native import model_reply, pieces


ToolCall = Callable[[dict[str, Any]], Awaitable[Any]]
REWRITING = {"shift_int"}  # Interceptors that change the arguments a tool receives.


class ObservedTool(FunctionTool):
    """Retain failure provenance before the native agent loop converts exceptions to text."""

    def __init__(self, failures, **kwargs):
        super().__init__(**kwargs)
        self.failures = failures

    async def invoke(self, *, tool_call_id=None, **kwargs):
        try:
            return await super().invoke(tool_call_id=tool_call_id, **kwargs)
        except Exception as exc:
            self.failures[tool_call_id] = (self.name, exc)
            raise


class ScriptedModel(BaseChatClient):
    """Replies follow the native conversation; tool errors retain observed invocation provenance. A
    streaming client streams the answer per character, and each call as its name and identity, then its
    JSON arguments per character with no identity, as providers stream continuations."""

    def __init__(self, agent, script, failures, streaming=False, **kwargs):
        super().__init__(**kwargs)
        self.agent, self.script, self.failures, self.streaming = agent, script, failures, streaming

    def _inner_get_response(self, *, messages, stream, options, **kwargs):
        if stream != self.streaming:
            raise SchemaViolation("the agent ran streaming differently from how it was asked to")
        if not stream:
            return self.respond(messages)
        return ResponseStream(self.updates(messages), finalizer=ChatResponse.from_updates)

    async def respond(self, messages):
        reply = self.reply(messages)
        contents = ([Content.from_text(reply)] if isinstance(reply, str) else
                    [Content.from_function_call(call_id=call["id"], name=call["name"], arguments=call["args"])
                     for call in reply])
        return ChatResponse(messages=[Message("assistant", contents)])

    async def updates(self, messages):
        reply = self.reply(messages)
        if isinstance(reply, str):
            for piece in pieces(reply):
                yield ChatResponseUpdate(role="assistant", contents=[Content.from_text(piece)])
            return
        for call in reply:
            yield ChatResponseUpdate(role="assistant", contents=[
                Content.from_function_call(call_id=call["id"], name=call["name"], arguments="")])
            for piece in json.dumps(call["args"], ensure_ascii=False):
                yield ChatResponseUpdate(role="assistant", contents=[
                    Content.from_function_call(call_id="", name="", arguments=piece)])

    def reply(self, messages):
        outputs = {tool["name"]: definition_type(tool["definition"])[1] for tool in self.agent["tools"]}
        prompts, history, results, answered = [], [], {}, False
        for message in messages:
            if message.role == "user":
                prompts += [content.text for content in message.contents if content.type == "text"]
            elif message.role == "assistant":
                calls = [content for content in message.contents if content.type == "function_call"]
                if calls:
                    history.append([(call.call_id, call.name, _arguments(call.arguments)) for call in calls])
                elif any(content.type == "text" for content in message.contents):
                    answered = True
            for content in message.contents:
                if content.type == "function_result":
                    if content.call_id in results:
                        raise SchemaViolation("a tool call was answered twice")
                    if content.exception is not None:
                        if content.call_id not in self.failures:
                            raise SchemaViolation("a tool error has no observed invocation failure")
                        name, error = self.failures[content.call_id]
                        if not isinstance(error, ToolFailure):
                            raise error
                        results[content.call_id] = (name, ERROR)
                    else:
                        results[content.call_id] = _decode(content.result, outputs)
        if len(prompts) != 1:
            raise SchemaViolation("the model did not receive exactly one prompt")
        return model_reply(self.agent, self.script, prompts[0], history, results, answered)


def _arguments(value):
    return json.loads(value) if isinstance(value, str) else dict(value or {})


def _encode(name, value):
    # Carry actual tool identity through a result format with no native name field.
    return json.dumps({"name": name, "value": value}, ensure_ascii=False)


def _decode(result, outputs):
    try:
        value = json.loads(result)
    except (TypeError, ValueError) as exc:
        raise SchemaViolation("a tool returned an invalid result encoding") from exc
    if not isinstance(value, dict) or set(value) != {"name", "value"} or value["name"] not in outputs:
        raise SchemaViolation("a tool result lost its tool identity")
    return value["name"], value["value"]


@agent_middleware
async def _agent_passes(context, call_next):
    await call_next()


@chat_middleware
async def _chat_passes(context, call_next):
    await call_next()


@function_middleware
async def _function_passes(context, call_next):
    await call_next()


PASSING = [_agent_passes, _chat_passes, _function_passes]  # Middleware of each kind that only calls the next.


class ScriptedClient(FunctionInvocationLayer, ScriptedModel):
    """The scripted model under the function invocation layer, which runs the agent's tool loop."""


class LayeredClient(FunctionInvocationLayer, ChatMiddlewareLayer, ScriptedModel):
    """The scripted client with the chat middleware layer inside the tool loop, the order MAF's chat clients
    compose their layers in, so that chat middleware (the application's, and per-call history persistence)
    runs around every model call."""


def scripted_client(agent, script, failures, streaming=False, layered=False):
    # Layers take keywords only and pass them on.
    client = (LayeredClient if layered else ScriptedClient)(agent=agent, script=script, failures=failures,
                                                            streaming=streaming)
    # Every turn of a script may call a failing tool, which the agent loop answers with an error result;
    # by default it ends the run after three consecutive turns with an error.
    client.function_invocation_configuration["max_consecutive_errors_per_request"] = MAX_TURNS
    return client


def model_run(agent, *, approval=False, stream=False, passing=False, session="none",
              provider=False) -> Callable[[dict, str], Awaitable[str]]:
    """One run of the framework's agent loop with native FunctionTools and function middleware. With
    `approval`, every tool requires approval and a ToolApprovalMiddleware rule approves every call, in
    an AgentSession as the middleware requires: no human is asked, and every call runs as without it.
    Approval binds the approved arguments, so a middleware that changes them must have the changed call
    approved again, and a rewrite on every pass never ends: only agents whose middleware keeps the
    arguments ask for approval. With `passing`, agent, chat and function middleware that only call the next
    one wrap the run, each model call and each tool call. Under `session` "fresh" every conversation runs in an
    AgentSession of its own, whose history the agent's own history provider keeps; under "per-call" that provider
    also loads and saves the history around each model call of the tool loop. With `provider`, a context provider
    whose hooks keep ContextProvider's defaults adds nothing before and after each run, in the session the agent
    then creates if the run has none."""
    outputs = {tool["name"]: definition_type(tool["definition"])[1] for tool in agent["tools"]}
    mode = agent["interceptor"]
    approval = approval and mode not in REWRITING

    @function_middleware
    async def intercept(context, call_next):
        if mode == "zero":
            context.result = _encode(context.function.name, outputs[context.function.name].python_type())
            return
        if mode == "shift_int":
            context.arguments = shift_int(context.arguments)
        await call_next()

    async def run(script, prompt):
        # A fresh agent, transcript and failure ledger per conversation; call ids may repeat between runs.
        failures = {}
        tools = [ObservedTool(failures, name=tool["name"], description="Generated deterministic tool.",
                              func=build_callable(tool["definition"]),
                              result_parser=lambda value, name=tool["name"]: _encode(name, value),
                              approval_mode="always_require" if approval else None)
                 for tool in agent["tools"]]
        middleware = (PASSING if passing else []) + ([intercept] if mode != "none" else []) + (
            [ToolApprovalMiddleware(auto_approval_rules=[lambda call: True])] if approval else [])
        # Per-call history persistence is chat middleware too, which only a client with the layer runs.
        layered = passing or session == "per-call"
        native = Agent(scripted_client(agent, script, failures, stream, layered=layered), tools=tools,
                       middleware=middleware or None,
                       context_providers=[ContextProvider("agentsmith")] if provider else None,
                       require_per_service_call_history_persistence=session == "per-call")
        conversation = native.create_session() if approval or session != "none" else None
        if stream:
            return (await native.run(prompt, stream=True, session=conversation).get_final_response()).text
        return (await native.run(prompt, session=conversation)).text

    return run


def invoke_call(node: Node, *, model_arguments=False) -> ToolCall:
    name = tool_name(node.uid)
    tool = FunctionTool(name=name, description="Generated deterministic tool.",
                        func=build_callable(node.params["call"]["tool"], name))

    async def invoke(values):
        # Preserve omitted fields; native Python binding applies defaults.
        bound = tool.input_model.model_validate(values) if model_arguments else values
        return await tool.invoke(arguments=bound, skip_parsing=True)

    return invoke
