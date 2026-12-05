"""Definitions that an exported CrewAI application may hold, and everything it may import.

This file is not run by the tool. The exporter copies from it the definitions and the imports that an application
uses.
"""
# ruff: noqa: F401

import asyncio
import json
import logging
import os
import shutil
import sqlite3
import tempfile
from contextlib import closing
from functools import reduce
from pathlib import Path

from crewai import Agent, CheckpointConfig
from crewai.events.event_bus import crewai_event_bus
from crewai.events.event_listener import event_listener
from crewai.flow import HumanFeedbackPending, HumanFeedbackProvider, human_feedback
from crewai.flow.async_feedback.types import PendingFeedbackContext
from crewai.flow.flow import Flow, and_, listen, or_, router, start
from crewai.flow.flow_config import flow_config
from crewai.flow.persistence import SQLiteFlowPersistence, persist
from crewai.flow.persistence.base import FlowPersistence
from crewai.flow.runtime import FlowState
from crewai.hooks import register_after_tool_call_hook, register_before_tool_call_hook
from crewai.llms.base_llm import BaseLLM
from crewai.state import SqliteProvider
from crewai.tools import tool
from pydantic import PrivateAttr


def fields(flow):
    """The workflow's state in a flow's state, which keeps each field under a key of its own: `f_` and the field's
    name, so that it never meets CrewAI's own `id` or a loop's count."""
    items = dict(flow.state) if isinstance(flow.state, dict) else vars(flow.state)
    return {key.removeprefix("f_"): value for key, value in items.items() if key.startswith("f_") and value is not None}


def update(flow, values):
    """Write fields of the workflow's state into a flow's state, a dict or a model."""
    for name, value in values.items():
        if isinstance(flow.state, dict):
            flow.state["f_" + name] = value
        else:
            setattr(flow.state, "f_" + name, value)


def blocking(method):
    """A coroutine method as a plain one, which CrewAI runs on a worker thread: there it runs to its end on an event
    loop of its own."""
    def run(self, received=None):
        return asyncio.run(method(self, received))
    run.__name__ = run.__qualname__ = method.__name__
    return run


async def nested(flow, state, threaded=False):
    """A nested flow's final state from a state: awaited, or from a plain method kicked off on a thread."""
    instance, inputs = flow(), {"f_" + name: value for name, value in state.items()}
    if threaded:
        await asyncio.to_thread(instance.kickoff, inputs=inputs)
    else:
        await instance.kickoff_async(inputs=inputs)
    return fields(instance)


class Paused(HumanFeedbackProvider):
    """Asks for the reply elsewhere: the flow pauses, CrewAI saves it, and the reply resumes a restored one."""

    def request_feedback(self, context, flow):
        raise HumanFeedbackPending(context=context)


class Answering(HumanFeedbackProvider):
    """Gives the reply while the flow waits: the next reply of the node that the request's message names."""

    def request_feedback(self, context, flow):
        return str(reply(context.message))


class Asking:
    """The application's input provider for `Flow.ask`, which answers at once with the next reply of the node that
    the question names."""

    def request_input(self, message, flow, metadata=None):
        return str(reply(message))


INTERCEPTORS: dict = {}  # An agent's role -> its interceptor and its tools, while the agent runs.


def intercept_arguments(context):
    """Before a tool call: by the agent's interceptor, add one to every integer argument."""
    mode, _ = INTERCEPTORS.get(getattr(context.agent, "role", None), ("none", {}))
    if mode == "shift_int":
        context.tool_input.update({key: value + 1 for key, value in context.tool_input.items() if type(value) is int})


def intercept_result(context):
    """After a tool call: by the agent's interceptor, replace the result with the zero of the tool's type."""
    mode, tools = INTERCEPTORS.get(getattr(context.agent, "role", None), ("none", {}))
    return str(tools[context.tool_name].func.__annotations__["return"]()) if mode == "zero" else None


TYPED = {int: int, bool: "True".__eq__, str: str}  # A tool's result as its message carries it, typed again.


class Scripted(BaseLLM):
    """An LLM that replies as scripted: its tool calls turn by turn, then an answer that cites the calls' results
    and fields of the prompt, which CrewAI sends as the current task."""

    turns: list
    answer: list
    returns: dict  # The type of each tool's result.

    def supports_function_calling(self) -> bool:
        return True

    def call(self, messages, tools=None, callbacks=None, available_functions=None, from_task=None, from_agent=None,
             response_model=None):
        asked, names, results, prompt = 0, {}, {}, None
        for message in messages:
            content = message.get("content") or ""
            if message.get("role") == "user" and content.startswith("\nCurrent Task: "):
                prompt = json.loads(content.removeprefix("\nCurrent Task: "))
            elif message.get("role") == "assistant" and message.get("tool_calls"):
                asked += 1
                names.update((call["id"], call["function"]["name"]) for call in message["tool_calls"])
            elif message.get("role") == "tool":  # A failed call has an error for a result.
                failed = content == "Error executing tool: "
                call = message["tool_call_id"]
                results[call] = None if failed else TYPED[self.returns[names[call]]](content)
        if asked < len(self.turns):
            return [{"id": call["id"], "type": "function", "function": {
                "name": call["name"], "arguments": json.dumps(call["args"], ensure_ascii=False)}}
                for call in self.turns[asked]]
        cited = [results[ref["call"]] if "call" in ref else prompt[ref["field"]] for ref in self.answer]
        return json.dumps(cited, ensure_ascii=False, sort_keys=True)

    async def acall(self, *args, **kwargs):
        return self.call(*args, **kwargs)


async def agent_run(role, script, prompt, tools, mode, cache=True):
    """One run of an agent's tool loop on a script, with a new agent as for a new conversation. The interceptor
    `mode` acts in the tool-call hooks, CrewAI's middleware for tools, which find it by the agent's role."""
    by_name = {item.name: item for item in tools}
    returns = {name: item.func.__annotations__["return"] for name, item in by_name.items()}
    agent = Agent(role=role, goal="Answer the task.", backstory="A scripted model.", tools=tools, cache=cache,
                  llm=Scripted(model="scripted", turns=script["turns"], answer=script["answer"], returns=returns))
    INTERCEPTORS[role] = (mode, by_name)
    try:
        return (await agent.kickoff_async(prompt)).raw
    finally:
        INTERCEPTORS.pop(role, None)


class MemoryFlowPersistence(FlowPersistence):
    """A flow persistence of the application's own, in memory, as CrewAI's interface for one documents. What it
    saves goes through JSON, as on disk."""

    _states: dict = PrivateAttr(default_factory=dict)
    _pending: dict = PrivateAttr(default_factory=dict)

    def init_db(self) -> None:
        pass

    def save_state(self, flow_uuid, method_name, state_data) -> None:
        self._states.setdefault(flow_uuid, []).append(json.dumps(SQLiteFlowPersistence._to_state_dict(state_data)))

    def load_state(self, flow_uuid):
        saved = self._states.get(flow_uuid)
        return json.loads(saved[-1]) if saved else None

    def save_pending_feedback(self, flow_uuid, context, state_data) -> None:
        state = json.dumps(SQLiteFlowPersistence._to_state_dict(state_data))
        self._states.setdefault(flow_uuid, []).append(state)
        self._pending[flow_uuid] = (state, json.dumps(context.to_dict()))

    def load_pending_feedback(self, flow_uuid):
        if flow_uuid not in self._pending:
            return None
        state, context = self._pending[flow_uuid]
        return json.loads(state), PendingFeedbackContext.from_dict(json.loads(context))

    def clear_pending_feedback(self, flow_uuid) -> None:
        self._pending.pop(flow_uuid, None)


def newest(checkpoint, saved):
    """The newest checkpoint of a call, as CrewAI orders them when it prunes old ones: the last file that a JSON
    provider wrote, or the last row of a SQLite provider's database."""
    if isinstance(checkpoint.provider, SqliteProvider):
        try:
            with closing(sqlite3.connect(checkpoint.location)) as connection:
                row = connection.execute("SELECT id FROM checkpoints ORDER BY rowid DESC LIMIT 1").fetchone()
        except sqlite3.OperationalError:  # No checkpoint was written: the table does not exist.
            return None
        return f"{checkpoint.location}#{row[0]}" if row else None
    latest = max(saved.rglob("*.json"), default=None, key=lambda path: path.stat().st_mtime_ns)
    return str(latest) if latest else None
