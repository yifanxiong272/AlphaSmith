"""Native FunctionTools, and model runs through LlamaIndex's own agent loop with a scripted LLM.

The agent loop parses the model's tool calls, runs the tools and returns their results as
tool messages; only the model's replies are scripted, each derived from the conversation it
receives. LlamaIndex agents have no tool-call middleware, so the interceptor wraps each tool.
"""

import json
from ast import literal_eval
from functools import wraps

from llama_index.core.agent.workflow import AgentWorkflow, FunctionAgent, ReActAgent
from llama_index.core.base.llms.types import ToolCallBlock
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.llms.mock import MockFunctionCallingLLM
from llama_index.core.tools import FunctionTool

from ...contracts import SchemaViolation, Type
from ...models import ERROR
from ...tools import ToolFailure, build_callable, definition_type, shift_int, tool_name
from ..native import model_reply, pieces, typed


def decode(content, dtype: Type):
    """A tool message's typed result, or ERROR for a tool that failed (only int tools fail)."""
    if not isinstance(content, str):
        raise SchemaViolation("a tool message carries no text")
    if dtype is Type.INT and content == str(ToolFailure()):
        return ERROR
    return typed(content, dtype, ("False", "True"))


def scripted(agent: dict, script: dict, streaming: bool) -> MockFunctionCallingLLM:
    """A function-calling LLM replaying one script, each reply derived from the messages it receives.

    Streaming, it yields cumulative messages, as LlamaIndex's mock LLM streams: the answer grows per
    character, and each call's JSON arguments grow per character after the calls before it."""
    outputs = {tool["name"]: definition_type(tool["definition"])[1] for tool in agent["tools"]}

    def reply(messages, **kwargs):
        prompts, history, results, answered, names = [], [], {}, False, {}
        for message in messages:
            calls = [block for block in message.blocks if isinstance(block, ToolCallBlock)]
            if message.role == MessageRole.USER:
                prompts.append(message.content)
            elif message.role == MessageRole.ASSISTANT and calls:
                history.append([(call.tool_call_id, call.tool_name, _kwargs(call.tool_kwargs)) for call in calls])
                names.update((call.tool_call_id, call.tool_name) for call in calls)
            elif message.role == MessageRole.ASSISTANT and message.content:
                answered = True
            elif message.role == MessageRole.TOOL:
                call_id = message.additional_kwargs.get("tool_call_id")
                if call_id not in names or call_id in results:
                    raise SchemaViolation("a tool result answers no call, or a call twice")
                results[call_id] = (names[call_id], decode(message.content, outputs[names[call_id]]))
        if len(prompts) != 1:
            raise SchemaViolation("the model did not receive exactly one prompt")
        turn = model_reply(agent, script, prompts[0], history, results, answered)
        if not streaming:
            if isinstance(turn, str):
                return ChatMessage(role=MessageRole.ASSISTANT, content=turn)
            return ChatMessage(role=MessageRole.ASSISTANT, blocks=[
                ToolCallBlock(tool_call_id=call["id"], tool_name=call["name"], tool_kwargs=call["args"]) for call in turn])
        return cumulative(turn)
    return MockFunctionCallingLLM(response_generator=reply, is_chat_model=True)


async def cumulative(turn):
    """A turn streamed as cumulative messages: the text per character, or each call's JSON arguments per character
    after the calls before it."""
    if isinstance(turn, str):
        text = ""
        for piece in pieces(turn):
            text += piece
            yield ChatMessage(role=MessageRole.ASSISTANT, content=text)
        return
    done = []
    for call in turn:
        text = ""
        for piece in json.dumps(call["args"], ensure_ascii=False):
            text += piece
            yield ChatMessage(role=MessageRole.ASSISTANT, blocks=[*done, ToolCallBlock(
                tool_call_id=call["id"], tool_name=call["name"], tool_kwargs=text)])
        done.append(ToolCallBlock(tool_call_id=call["id"], tool_name=call["name"], tool_kwargs=text))


def reacting(agent: dict, script: dict, streaming: bool) -> MockFunctionCallingLLM:
    """An LLM replaying one script in ReAct's text format: a call as Thought, Action and Action Input, the answer as
    Thought and Answer. It reads its conversation back in that format: each earlier action, its arguments as a Python
    literal, answered by the Observation after it. ReAct makes one call per turn, which takes the turn's id."""
    outputs = {tool["name"]: definition_type(tool["definition"])[1] for tool in agent["tools"]}
    ids = [turn[0]["id"] for turn in script["turns"]]

    def reply(messages, **kwargs):
        prompts, history, results, answered = [], [], {}, False
        for message in messages:
            text = message.content or ""
            if message.role == MessageRole.ASSISTANT and "\nAction: " in text:
                head, _, given = text.partition("\nAction Input: ")
                try:
                    args = literal_eval(given)
                except (ValueError, SyntaxError) as exc:
                    raise SchemaViolation("an earlier action's arguments are unreadable") from exc
                call_id = ids[len(history)] if len(history) < len(ids) else None
                history.append([(call_id, head.rpartition("\nAction: ")[2], args)])
            elif message.role == MessageRole.ASSISTANT:
                answered = True
            elif message.role == MessageRole.USER and text.startswith("Observation: "):
                if not history or history[-1][0][0] in results:
                    raise SchemaViolation("an observation answers no action, or an action twice")
                call_id, name, _ = history[-1][0]
                results[call_id] = (name, decode(text.removeprefix("Observation: "), outputs[name]))
            elif message.role == MessageRole.USER:
                prompts.append(text)
        if len(prompts) != 1:
            raise SchemaViolation("the model did not receive exactly one prompt")
        turn = model_reply(agent, script, prompts[0], history, results, answered)
        if isinstance(turn, str):
            text = f"Thought: I can answer without using any more tools.\nAnswer: {turn}"
        else:
            (call,) = turn
            text = (f"Thought: I need a tool.\nAction: {call['name']}\n"
                    f"Action Input: {json.dumps(call['args'], ensure_ascii=False)}")
        return cumulative(text) if streaming else ChatMessage(role=MessageRole.ASSISTANT, content=text)
    return MockFunctionCallingLLM(response_generator=reply, is_chat_model=True)


def _kwargs(value):
    """A call's arguments as the conversation carries them: a mapping, or the JSON text a stream built."""
    return json.loads(value) if isinstance(value, str) else dict(value)


def intercepted_tool(name: str, definition: dict, mode: str) -> FunctionTool:
    """A registered tool; the interceptor wraps the function the agent calls with the model's arguments."""
    function, output = build_callable(definition, name), definition_type(definition)[1]

    @wraps(function)
    def call(**kwargs):
        if mode == "zero":
            return output.python_type()
        return function(**(shift_int(kwargs) if mode == "shift_int" else kwargs))
    return FunctionTool.from_defaults(fn=call, name=name, description="Generated deterministic tool.")


def model_run(agent: dict, loop: str, streaming: bool):
    """One run of the agent loop: a FunctionAgent alone or inside an AgentWorkflow, or a ReActAgent, which reads the
    model's calls from its text; streaming or not."""
    tools = [intercepted_tool(tool["name"], tool["definition"], agent["interceptor"]) for tool in agent["tools"]]

    async def run(script: dict, prompt: str) -> str:
        # A fresh agent per run, as for a new conversation.
        native = (ReActAgent(tools=tools, llm=reacting(agent, script, streaming), streaming=streaming)
                  if loop == "react" else
                  FunctionAgent(tools=tools, llm=scripted(agent, script, streaming), streaming=streaming))
        output = await (AgentWorkflow(agents=[native]) if loop == "workflow" else native).run(user_msg=prompt)
        answer = output.response
        if answer.role != MessageRole.ASSISTANT or not isinstance(answer.content, str) or any(
                isinstance(block, ToolCallBlock) for block in answer.blocks):
            raise SchemaViolation("the agent run did not end with the model's answer")
        return answer.content
    return run


def invoke_tool(node) -> FunctionTool:
    name = tool_name(node.uid)
    return FunctionTool.from_defaults(fn=build_callable(node.params["call"]["tool"], name), name=name,
                                      description="Generated deterministic tool.")
