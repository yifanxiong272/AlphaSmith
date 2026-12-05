"""Typed tools, and model runs through a native agent loop."""

from __future__ import annotations

import json

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import StructuredTool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from ...contracts import SchemaViolation, Type
from ...models import ERROR, render
from ...tools import ToolFailure, arguments, build_callable, definition_type, shift_int, tool_name
from ..native import model_reply, pieces, typed


def materialize_tool(definition, name):
    # A registered tool label is independent of the Python function identifier.
    return StructuredTool.from_function(build_callable(definition), name=name)


def decode(message: ToolMessage, definitions) -> tuple[str, object]:
    """A tool message's tool name and exact typed result, or ERROR for a tool that failed."""
    if message.name in definitions and message.status == "error":
        return message.name, ERROR
    if message.name not in definitions or message.status != "success" or type(message.content) is not str:
        raise SchemaViolation("tool node did not return a successful typed result")
    return message.name, typed(message.content, definition_type(definitions[message.name])[1])


def interceptor(definitions, mode):
    """The native tool-call wrappers of an interceptor mode, synchronous and asynchronous (the agent
    runs one or the other as it is invoked), shared by ToolNode and agent middleware."""
    def zero_result(request):
        output = definition_type(definitions[request.tool_call["name"]])[1]
        value = output.python_type()
        return ToolMessage(content=str(value).lower() if output is Type.BOOL else str(value),
                           name=request.tool_call["name"], tool_call_id=request.tool_call["id"])

    def rewritten(request):
        if mode == "shift_int":
            return request.override(tool_call={**request.tool_call, "args": shift_int(request.tool_call["args"])})
        return request

    def intercepted(request, execute):
        return zero_result(request) if mode == "zero" else execute(rewritten(request))

    async def aintercepted(request, execute):
        return zero_result(request) if mode == "zero" else await execute(rewritten(request))
    return None if mode == "none" else (intercepted, aintercepted)


def invoke(node):
    call = node.params["call"]
    tool = materialize_tool(call["tool"], tool_name(node.uid))

    def action(state, runtime):
        return {call["dst"]: tool.invoke(arguments(call["args"], state))}
    return action


class ScriptedChatModel(BaseChatModel):
    """A chat model that replays one script; every reply is derived from the messages it receives."""

    agent: dict
    script: dict

    @property
    def _llm_type(self) -> str:
        return "agentsmith-scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        reply = self.reply(messages)
        message = (AIMessage(content=reply) if isinstance(reply, str) else
                   AIMessage(content="", tool_calls=[{"type": "tool_call", "id": call["id"], "name": call["name"],
                                                      "args": call["args"]} for call in reply]))
        return ChatResult(generations=[ChatGeneration(message=message)])

    def reply(self, messages):
        definitions = {tool["name"]: tool["definition"] for tool in self.agent["tools"]}
        prompts = [message.content for message in messages if isinstance(message, HumanMessage)]
        if len(prompts) != 1 or not isinstance(prompts[0], str):
            raise SchemaViolation("the model did not receive exactly one prompt")
        history, results, answered = [], {}, False
        for message in messages:
            if isinstance(message, AIMessage):
                if message.tool_calls:
                    history.append([(call["id"], call["name"], call["args"]) for call in message.tool_calls])
                else:
                    answered = True
            elif isinstance(message, ToolMessage):
                if message.tool_call_id in results:
                    raise SchemaViolation("a tool call was answered twice")
                results[message.tool_call_id] = decode(message, definitions)
        return model_reply(self.agent, self.script, prompts[0], history, results, answered)


class StreamingChatModel(ScriptedChatModel):
    """The scripted model as a streaming provider: the answer streams per character, and each call
    streams its name and identity, then its JSON arguments per character, which LangChain merges."""

    streaming: bool  # Given as True: LangChain streams invocations of a model that sets it.

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        reply = self.reply(messages)
        if isinstance(reply, str):
            for piece in pieces(reply):
                yield ChatGenerationChunk(message=AIMessageChunk(content=piece))
            return
        for index, call in enumerate(reply):
            head = tool_call_chunk(name=call["name"], args="", id=call["id"], index=index)
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[head]))
            for piece in json.dumps(call["args"], ensure_ascii=False):
                part = tool_call_chunk(name=None, args=piece, id=None, index=index)
                yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[part]))


def agent_graph(llm, tools, wrapper, approval=None):
    """The documented agent loop: a model node, a ToolNode, and tools_condition between them."""
    builder = StateGraph(MessagesState)

    async def amodel(state):
        return {"messages": [await llm.ainvoke(state["messages"])]}
    builder.add_node("model", RunnableLambda(lambda state: {"messages": [llm.invoke(state["messages"])]}, amodel))
    builder.add_node("tools", ToolNode(tools, handle_tool_errors=(ToolFailure,), wrap_tool_call=wrapper and wrapper[0],
                                       awrap_tool_call=wrapper and wrapper[1]))
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", tools_condition)
    builder.add_edge("tools", "model")
    return builder.compile()


def surfaced(exc, request):
    """A failing tool's error result for the model; any other exception propagates."""
    return "error" if isinstance(exc, ToolFailure) else None


async def asurfaced(exc, request):
    return surfaced(exc, request)


def created_agent(llm, tools, wrapper, approval=None):
    """LangChain's agent factory, with the interceptor and the tool-error handling as middleware. With
    `approval = (mode, uid)`, HumanInTheLoopMiddleware first asks to approve every tool call, describing
    it by the model node's identity; it wraps the other middleware, as its documentation asks."""
    from langchain.agents import create_agent
    from langchain.agents.middleware import AgentMiddleware, HumanInTheLoopMiddleware, ToolErrorMiddleware

    class Intercept(AgentMiddleware):
        def wrap_tool_call(self, request, handler):
            return wrapper[0](request, handler)

        async def awrap_tool_call(self, request, handler):
            return await wrapper[1](request, handler)
    errors = ToolErrorMiddleware(on_error=surfaced, aon_error=asurfaced)
    middleware = [Intercept(), errors] if wrapper else [errors]
    if approval:
        mode, uid = approval
        middleware.insert(0, HumanInTheLoopMiddleware(
            {tool.name: {"allowed_decisions": ["approve"], "description": uid} for tool in tools}, interrupt_mode=mode))
    return create_agent(llm, tools, middleware=middleware)


AGENTS = {"graph": agent_graph, "create_agent": created_agent}


def model(node):
    """One run of the framework's agent loop; the run's script comes from the invocation context."""
    agent = node.params["agent"]
    definitions = {tool["name"]: tool["definition"] for tool in agent["tools"]}
    tools = [materialize_tool(definition, name) for name, definition in definitions.items()]
    wrapper = interceptor(definitions, agent["interceptor"])

    def start(state, runtime):
        script = runtime.context.replies.upcoming(node.uid)
        llm = (StreamingChatModel(agent=agent, script=script, streaming=True) if runtime.context.model_stream
               else ScriptedChatModel(agent=agent, script=script))
        prompt = HumanMessage(render({field: state[field] for field in agent["prompt"]}))
        approval = runtime.context.approval and (runtime.context.approval, node.uid)
        return AGENTS[runtime.context.agent](llm, tools, wrapper, approval), {"messages": [prompt]}

    def answer(result, runtime):
        # The answer is text content, or text blocks, as a model streamed under LangChain's v3 protocol returns it.
        final = result["messages"][-1]
        if not isinstance(final, AIMessage) or final.tool_calls or not (isinstance(final.content, str) or all(
                isinstance(block, dict) and block.get("type") == "text" for block in final.content)):
            raise SchemaViolation("the agent loop did not end with the model's answer")
        runtime.context.replies.delivered(node.uid)
        content = final.content
        return {agent["dst"]: content if isinstance(content, str) else "".join(block["text"] for block in content)}

    def action(state, runtime):
        loop, request = start(state, runtime)
        return answer(loop.invoke(request), runtime)

    async def asynchronous(state, runtime):
        loop, request = start(state, runtime)
        return answer(await loop.ainvoke(request), runtime)
    action.asynchronous = asynchronous
    return action
