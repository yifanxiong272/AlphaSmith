"""Native tools, and model runs through CrewAI's own agent loop with a scripted LLM.

`Agent.kickoff_async` runs the loop. The LLM calls functions natively: it replies with tool calls,
which the loop runs at once and answers as tool messages. Only the model's replies are scripted,
each derived from the conversation it receives. The interceptor is a tool-call hook, CrewAI's
middleware for tools: before a call it rewrites the model's arguments, and after it, it replaces
the result.
"""

import json

from crewai import Agent
from crewai.hooks import register_after_tool_call_hook, register_before_tool_call_hook
from crewai.llms.base_llm import BaseLLM
from crewai.tools import tool

from ...contracts import SchemaViolation, Type
from ...models import ERROR, render
from ...tools import ToolFailure, build_callable, definition_type, shift_int
from ..native import model_reply, typed


TASK = "\nCurrent Task: "  # How CrewAI opens the user message that carries the prompt.
FAILED = f"Error executing tool: {ToolFailure()}"  # How CrewAI answers a call whose tool failed.
INTERCEPTORS: dict[str, tuple[str, dict]] = {}  # Agent role -> its interceptor and tool outputs, while it runs.


def intercept_arguments(context):
    mode, _ = INTERCEPTORS.get(getattr(context.agent, "role", None), ("none", {}))
    if mode == "shift_int":
        context.tool_input.update(shift_int(context.tool_input))


def intercept_result(context):
    mode, outputs = INTERCEPTORS.get(getattr(context.agent, "role", None), ("none", {}))
    return str(outputs[context.tool_name].python_type()) if mode == "zero" else None


register_before_tool_call_hook(intercept_arguments)
register_after_tool_call_hook(intercept_result)


def decode(text: str, dtype: Type):
    """A tool result as the model reads it, or ERROR for a tool that failed (only int tools fail)."""
    if text == FAILED:
        if dtype is not Type.INT:
            raise SchemaViolation("a tool that cannot fail reported an error")
        return ERROR
    return typed(text, dtype, ("False", "True"))


class ScriptedLLM(BaseLLM):
    """Replays one script; each reply is derived from the messages CrewAI sends."""

    agent: dict
    script: dict

    def supports_function_calling(self) -> bool:
        return True

    def call(self, messages, tools=None, callbacks=None, available_functions=None, from_task=None,
             from_agent=None, response_model=None):
        outputs = {item["name"]: definition_type(item["definition"])[1] for item in self.agent["tools"]}
        prompts = [message["content"].removeprefix(TASK) for message in messages
                   if message.get("role") == "user" and message.get("content", "").startswith(TASK)]
        if len(prompts) != 1:
            raise SchemaViolation("the model did not receive exactly one prompt")
        history, results, answered, names = [], {}, False, {}
        for message in messages:
            if message.get("role") == "assistant" and message.get("tool_calls"):
                turn = [(call["id"], call["function"]["name"], json.loads(call["function"]["arguments"]))
                        for call in message["tool_calls"]]
                history.append(turn)
                names.update((call_id, name) for call_id, name, _ in turn)
            elif message.get("role") == "assistant" and message.get("content"):
                answered = True
            elif message.get("role") == "tool":
                call_id = message.get("tool_call_id")
                if call_id not in names or call_id in results:
                    raise SchemaViolation("a tool result answers no call, or a call twice")
                results[call_id] = (names[call_id], decode(message["content"], outputs[names[call_id]]))
        turn = model_reply(self.agent, self.script, prompts[0], history, results, answered)
        if isinstance(turn, str):
            return turn
        return [{"id": call["id"], "type": "function",
                 "function": {"name": call["name"], "arguments": json.dumps(call["args"], ensure_ascii=False)}}
                for call in turn]

    async def acall(self, *args, **kwargs):
        return self.call(*args, **kwargs)


def model_run(node, cache: bool):
    """One run of the agent loop, a fresh agent per run, as for a new conversation."""
    agent = node.params["agent"]
    tools = [tool(item["name"])(build_callable(item["definition"], item["name"])) for item in agent["tools"]]
    outputs = {item["name"]: definition_type(item["definition"])[1] for item in agent["tools"]}
    role = f"agent {node.uid}"

    async def run(script: dict, prompt: str) -> str:
        native_agent = Agent(role=role, goal="Answer the task.", backstory="A scripted model.", tools=tools,
                             llm=ScriptedLLM(model="scripted", agent=agent, script=script), cache=cache)
        INTERCEPTORS[role] = (agent["interceptor"], outputs)
        try:
            output = await native_agent.kickoff_async(prompt)
        finally:
            INTERCEPTORS.pop(role, None)
        if not isinstance(output.raw, str):
            raise SchemaViolation("the agent run did not end with the model's answer")
        return output.raw
    return run


def model_payload(node, compiler):
    agent = node.params["agent"]
    run = model_run(node, compiler.cache)

    async def payload(state):
        answer = await run(compiler.replies.upcoming(node.uid), render({name: state[name] for name in agent["prompt"]}))
        compiler.replies.delivered(node.uid)
        return {agent["dst"]: answer}
    return payload
