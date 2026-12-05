"""Definitions that an exported Microsoft Agent Framework application may hold, and everything it may import.

This file is not run by the tool. The exporter copies from it the definitions and the imports that an application
uses.
"""
# ruff: noqa: F401

import asyncio
import json
import shutil
import tempfile
from dataclasses import dataclass
from functools import reduce
from types import SimpleNamespace
from typing import Any

from agent_framework import (Agent, AgentResponse, BaseChatClient, Case, ChatMiddlewareLayer, ChatResponse,
                             ChatResponseUpdate, Content, ContextProvider, Default, Executor, FileCheckpointStorage,
                             FunctionalWorkflowAgent, FunctionExecutor, FunctionInvocationLayer, FunctionTool,
                             InMemoryCheckpointStorage, InMemoryCollection, Message, ResponseStream, RunContext,
                             SubWorkflowRequestMessage, SubWorkflowResponseMessage, ToolApprovalMiddleware,
                             VectorStoreCollectionDefinition, VectorStoreField, WorkflowAgent, WorkflowBuilder,
                             WorkflowContext, WorkflowEvent, WorkflowExecutor, WorkflowRunState, agent_middleware,
                             chat_middleware, function_middleware, handler, register_checkpoint_type, response_handler,
                             step, workflow)


@dataclass
class Packet:
    """What travels through the workflow: the state, and the node it comes from."""
    data: dict[str, Any]
    origin: str = ""


@dataclass
class Pause:
    """The payload of a request: the node that pauses, and the packet to continue with."""
    uid: str
    packet: Packet


def cell(address):
    """The key of a heap cell in the workflow's state."""
    return "agentsmith:store:" + ":".join(address)


class SharedStore:
    """A collection outside the workflow that holds the shared heap."""

    def __init__(self):
        definition = VectorStoreCollectionDefinition([
            VectorStoreField("key", name="address", type_="str"),
            VectorStoreField("data", name="value"),
        ], collection_name="agentsmith")
        self.collection = InMemoryCollection(dict, definition=definition)

    @staticmethod
    def key(address):
        return json.dumps(address, ensure_ascii=False, separators=(",", ":"))

    async def open(self):
        await self.collection.ensure_collection_exists()

    async def put(self, address, value):
        await self.collection.upsert([{"address": self.key(address), "value": value}], generate_vectors=False)

    async def get(self, address, default):
        rows = await self.collection.get([self.key(address)])
        return rows[0]["value"] if rows else default

    async def snapshot(self, addresses):
        by_key = {self.key(address): address for address in addresses}
        rows = await self.collection.get(list(by_key)) if by_key else []
        return {by_key[row["address"]]: row["value"] for row in rows}


def at(uid, path):
    """A node's identity at a path: the iterations, attempts and map instances that this run of it is in."""
    return ".".join((uid, *map(str, path)))


LEAVES: dict = {}  # The steps' functions by node, for `leaf`.


@step
async def leaf(uid: str, state: dict, path: tuple, ctx: RunContext) -> dict:
    """Every leaf, where the framework derives a step's identity: a durable step, identified by its node, its state
    and its path; the path keeps iterations and map instances of one node apart."""
    return await LEAVES[uid](state, path, ctx)


def relay(name):
    """An executor that passes its packet on under its own name."""
    async def run(packet: Packet, ctx: WorkflowContext[Packet]):
        await ctx.send_message(Packet(dict(packet.data), name))
    return FunctionExecutor(run, id=name)


def join(name, outputs):
    """An executor that joins parallel branches: of each branch, named by the executor it ends with, the state
    takes the fields that the branch writes (`outputs`); no branch changes the other fields."""
    async def merge(packets: list[Packet], ctx: WorkflowContext[Packet]):
        by_origin = {packet.origin: packet.data for packet in packets}
        state = joined([by_origin[origin] for origin in outputs], outputs.values())
        await ctx.send_message(Packet(state, name))
    return FunctionExecutor(merge, id=name)


def router(name, predicate, chosen, other):
    """An executor that routes by itself: it sends its packet to one of two executors, as the state's field says."""
    async def route(packet: Packet, ctx: WorkflowContext[Packet]):
        await ctx.send_message(Packet(dict(packet.data), name), target_id=chosen if packet.data[predicate] else other)
    return FunctionExecutor(route, id=name)


def repeating(start, tick, key, count, body, done):
    """The two executors of a loop that runs its body `count` times: one enters it and one follows each iteration.
    They count the iterations in the workflow's state, which lasts across calls, so entering starts from zero."""
    async def enter(packet: Packet, ctx: WorkflowContext[Packet]):
        ctx.set_state(key, 0)
        await ctx.send_message(Packet(dict(packet.data), start))

    async def follow(packet: Packet, ctx: WorkflowContext[Packet]):
        ctx.set_state(key, ctx.get_state(key) + 1)
        await ctx.send_message(Packet(dict(packet.data), tick), target_id=body if ctx.get_state(key) < count else done)
    return FunctionExecutor(enter, id=start), FunctionExecutor(follow, id=tick)


def looping(start, tick, key, count, predicate, body, done):
    """The two executors of a loop that runs its body while the state's field holds, `count` times at most: one
    enters it and one follows each iteration, and each sends its packet to the body or past the loop."""
    def proceed(packet, ran):
        return body if ran < count and packet.data[predicate] else done

    async def enter(packet: Packet, ctx: WorkflowContext[Packet]):
        ctx.set_state(key, 0)
        await ctx.send_message(Packet(dict(packet.data), start), target_id=proceed(packet, 0))

    async def follow(packet: Packet, ctx: WorkflowContext[Packet]):
        ctx.set_state(key, ctx.get_state(key) + 1)
        await ctx.send_message(Packet(dict(packet.data), tick), target_id=proceed(packet, ctx.get_state(key)))
    return FunctionExecutor(enter, id=start), FunctionExecutor(follow, id=tick)


class Interceptor(Executor):
    """An executor of the parent that intercepts a sub-workflow's requests: it asks the application for each and
    answers the sub-workflow with the reply, as `WorkflowExecutor` documents."""

    def __init__(self, child):
        super().__init__(id=child.id + "_requests")
        self.child = child.id

    @handler
    async def forward(self, request: SubWorkflowRequestMessage,
                      ctx: WorkflowContext[SubWorkflowResponseMessage]) -> None:
        await ctx.request_info(request.source_event, request.source_event.response_type)

    @response_handler
    async def answer(self, original_request: WorkflowEvent, response: int,
                     ctx: WorkflowContext[SubWorkflowResponseMessage]) -> None:
        await ctx.send_message(SubWorkflowResponseMessage(response, original_request), target_id=self.child)


class TextInterceptor(Interceptor):
    """An interceptor of requests that are answered by JSON text, which it hands on to the sub-workflow as it came."""

    @response_handler
    async def answer(self, original_request: WorkflowEvent, response: str,
                     ctx: WorkflowContext[SubWorkflowResponseMessage]) -> None:
        await ctx.send_message(SubWorkflowResponseMessage(response, original_request), target_id=self.child)


async def finish(packet: Packet, ctx: WorkflowContext[Packet, Packet]):
    """A workflow's last executor: its packet is the workflow's output."""
    await ctx.yield_output(packet)


async def accepted(messages: list[Message], ctx: WorkflowContext[Packet]):
    """The first executor of a workflow that runs as an agent: the input is the JSON text of the user's message."""
    await ctx.send_message(Packet(json.loads(messages[-1].text), "input"))


async def answered(packet: Packet, ctx: WorkflowContext[Packet, str]):
    """The last executor of a workflow that runs as an agent: the output's JSON text is the agent's answer."""
    await ctx.yield_output(json.dumps(packet.data))


def encode(name, value):
    """A tool's result with the tool's name, which the result format has no field for."""
    return json.dumps({"name": name, "value": value}, ensure_ascii=False)


class Scripted(BaseChatClient):
    """A chat client that replies as scripted: its tool calls turn by turn, then an answer that cites the calls'
    results and fields of the prompt. Streaming, it streams the answer per character, and each call as its name and
    identity, then its JSON arguments per character with no identity, as providers stream continuations."""

    def __init__(self, turns, answer, **kwargs):
        super().__init__(**kwargs)
        self.turns, self.answer = turns, answer

    def _inner_get_response(self, *, messages, stream, options, **kwargs):
        if not stream:
            return self.respond(messages)
        return ResponseStream(self.updates(messages), finalizer=ChatResponse.from_updates)

    def reply(self, messages):
        """The next turn's calls, or the answer's text."""
        asked, results, prompt = 0, {}, None
        for message in messages:
            if message.role == "user":
                prompt = next(content.text for content in message.contents if content.type == "text")
            elif message.role == "assistant" and any(content.type == "function_call" for content in message.contents):
                asked += 1
            for content in message.contents:
                if content.type == "function_result":
                    failed = content.exception is not None
                    results[content.call_id] = None if failed else json.loads(content.result)["value"]
        if asked < len(self.turns):
            return self.turns[asked]
        values = json.loads(prompt)
        cited = [results[ref["call"]] if "call" in ref else values[ref["field"]] for ref in self.answer]
        return json.dumps(cited, ensure_ascii=False, sort_keys=True)

    async def respond(self, messages):
        reply = self.reply(messages)
        contents = ([Content.from_text(reply)] if isinstance(reply, str) else
                    [Content.from_function_call(call_id=call["id"], name=call["name"], arguments=call["args"])
                     for call in reply])
        return ChatResponse(messages=[Message("assistant", contents)])

    async def updates(self, messages):
        reply = self.reply(messages)
        if isinstance(reply, str):
            for piece in list(reply) or [""]:
                yield ChatResponseUpdate(role="assistant", contents=[Content.from_text(piece)])
            return
        for call in reply:
            yield ChatResponseUpdate(role="assistant", contents=[
                Content.from_function_call(call_id=call["id"], name=call["name"], arguments="")])
            for piece in json.dumps(call["args"], ensure_ascii=False):
                yield ChatResponseUpdate(role="assistant", contents=[
                    Content.from_function_call(call_id="", name="", arguments=piece)])


class ScriptedClient(FunctionInvocationLayer, Scripted):
    """The scripted model under the function invocation layer, which runs the agent's tool loop."""


class LayeredClient(FunctionInvocationLayer, ChatMiddlewareLayer, Scripted):
    """The scripted client with the chat middleware layer inside the tool loop, the order the framework's chat
    clients compose their layers in, so that chat middleware runs around every model call."""


@agent_middleware
async def agent_passes(context, call_next):
    await call_next()


@chat_middleware
async def chat_passes(context, call_next):
    await call_next()


@function_middleware
async def function_passes(context, call_next):
    await call_next()


async def agent_run(script, prompt, tools, mode, approval=False, stream=False, passing=False, session="none",
                    provider=False):
    """One run of the framework's agent loop on a script, with `tools` (each function by its name) as FunctionTools
    and the interceptor `mode` as function middleware. With `approval`, every tool requires approval and a rule
    approves every call, in an AgentSession; with `passing`, middleware of each kind that only calls the next wraps
    the run, each model call and each tool call; `session` and `provider` give the run an AgentSession and a
    context provider that adds nothing."""
    approval = approval and mode != "shift_int"  # Approval binds the arguments, which that interceptor changes.

    @function_middleware
    async def intercept(context, call_next):
        if mode == "zero":
            zero = tools[context.function.name].__annotations__["return"]()
            context.result = encode(context.function.name, zero)
            return
        if mode == "shift_int":
            context.arguments = {key: value + 1 if type(value) is int else value
                                 for key, value in context.arguments.items()}
        await call_next()
    native = [FunctionTool(name=name, description="Generated deterministic tool.", func=function,
                           result_parser=lambda value, name=name: encode(name, value),
                           approval_mode="always_require" if approval else None) for name, function in tools.items()]
    middleware = ([agent_passes, chat_passes, function_passes] if passing else []) + (
        [intercept] if mode != "none" else []) + (
        [ToolApprovalMiddleware(auto_approval_rules=[lambda call: True])] if approval else [])
    # Per-call history persistence is chat middleware too, which only a client with the layer runs.
    client = (LayeredClient if passing or session == "per-call" else ScriptedClient)(
        turns=script["turns"], answer=script["answer"])
    # A turn may call a failing tool; by default the loop ends a run after three turns in a row with an error.
    client.function_invocation_configuration["max_consecutive_errors_per_request"] = 8
    agent = Agent(client, tools=native, middleware=middleware or None,
                  context_providers=[ContextProvider("agentsmith")] if provider else None,
                  require_per_service_call_history_persistence=session == "per-call")
    conversation = agent.create_session() if approval or session != "none" else None
    if stream:
        return (await agent.run(prompt, stream=True, session=conversation).get_final_response()).text
    return (await agent.run(prompt, session=conversation)).text


def cells(state, nested=True):
    """The heap cells in a checkpoint's committed state, with those of nested workflows if asked: executor
    snapshots are under `_executor_state`, and a WorkflowExecutor's own under `sub_workflow_checkpoint`."""
    prefix = "agentsmith:store:"
    heap = {tuple(key.removeprefix(prefix).split(":")): value for key, value in state.items() if key.startswith(prefix)}
    for snapshot in state.get("_executor_state", {}).values() if nested else ():
        child = snapshot.get("sub_workflow_checkpoint") if isinstance(snapshot, dict) else None
        if child is not None:
            heap.update(cells(child.state))
    return heap


def paused(event):
    """The pause that a request carries: an intercepted sub-workflow request carries the sub-workflow's event."""
    data = event.data
    while isinstance(data, WorkflowEvent):
        data = data.data
    return data


@dataclass
class Surfaced:
    """A run of a workflow as an agent, read as the workflow's own run: its outputs are the JSON texts the agent
    answers with, its pending requests the ones the agent surfaced, its state the workflow's."""
    response: AgentResponse
    requests: list
    state: WorkflowRunState

    def get_outputs(self):
        return [Packet(json.loads(content.text), "output") for message in self.response.messages
                for content in message.contents if content.type == "text"]

    def get_request_info_events(self):
        return self.requests

    def get_final_state(self):
        return self.state


async def surfaced(application, stream, given, storage, message=None, responses=None, checkpoint_id=None):
    """Run a workflow as an agent (`as_agent`). A functional workflow's agent hands the input and the replies to the
    workflow as they are, and keeps the requests it surfaced; a graph workflow's agent takes the call's input as a
    user message and each reply as the function result of its request's call, both JSON text, and asks each request
    as a `request_info` call."""
    agent = application.as_agent(name="agentsmith")
    functional = isinstance(agent, FunctionalWorkflowAgent)
    saved = dict(checkpoint_id=checkpoint_id, checkpoint_storage=storage) if checkpoint_id else dict(
        checkpoint_storage=given)
    if functional:
        inputs, saved = message, {**saved, "responses": responses}
    elif message is not None:
        inputs = json.dumps(message.data)
    else:
        inputs = [Message("tool", [Content.from_function_result(call_id=request_id, result=json.dumps(reply))
                                   for request_id, reply in responses.items()])]
    running = agent.run(inputs, stream=stream, **saved)
    response = await (running.get_final_response() if stream else running)
    if functional:
        requests = list(agent.pending_requests.values())
        return Surfaced(response, requests,
                        WorkflowRunState.IDLE_WITH_PENDING_REQUESTS if requests else WorkflowRunState.IDLE)
    requests = [SimpleNamespace(request_id=content.call_id, data=content.arguments["request_event"]["data"])
                for message in response.messages for content in message.contents
                if content.type == "function_call" and content.name == WorkflowAgent.REQUEST_INFO_FUNCTION_NAME]
    return Surfaced(response, requests, application.status)
