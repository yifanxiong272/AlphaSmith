"""Lower IR structure to WorkflowBuilder topology."""

import asyncio
import json
from dataclasses import dataclass, field, replace
from typing import Any

from agent_framework import Case as RouteCase
from agent_framework import (Default, Executor, FunctionExecutor, Message, SubWorkflowRequestMessage,
                             SubWorkflowResponseMessage, WorkflowBuilder, WorkflowContext, WorkflowEvent, WorkflowExecutor,
                             handler, response_handler)

from ...analysis import LOOPS, Analysis, pauses
from ...contracts import SchemaViolation
from ...events import Trace
from ...execution import Replies
from ...functions import chosen
from ...ir import Node
from ..native import checked_span, checked_update, joined
from .actions import ACTIONS, Payload
from .memory import SharedStore


# --- Executors: what travels between them, and the ones that pause ----------------------------------------------------

@dataclass
class Packet:
    data: dict[str, Any]
    origin: str = ""


@dataclass
class Pause:
    """The request payload: the pausing node and the packet to continue with."""
    uid: str
    packet: Packet


class RequestExecutor(Executor):
    """Pause through native request_info; continue in the native response handler."""

    def __init__(self, compiler: "Compiler", node: Node, name: str, payload: Payload):
        super().__init__(id=name)
        self.compiler, self.node, self.payload = compiler, node, payload

    @handler
    async def pause(self, packet: Packet, ctx: WorkflowContext[Packet]) -> None:
        await ctx.request_info(Pause(self.node.uid, packet), int)

    @response_handler
    async def resume(self, original_request: Pause, response: int, ctx: WorkflowContext[Packet]) -> None:
        await self.answered(original_request, response, ctx)

    async def answered(self, original_request: Pause, reply: int, ctx: WorkflowContext[Packet]) -> None:
        if original_request.uid != self.node.uid:
            raise SchemaViolation(f"{self.node.uid} received the answer to {original_request.uid}")
        state = dict(original_request.packet.data)
        patch = await self.compiler.checked(self.node, self.payload, state, ctx, reply)
        await ctx.send_message(Packet({**state, **patch}, self.id))


class TextRequestExecutor(RequestExecutor):
    """A request answered by JSON text, as a workflow run as an agent is: its caller answers by a function result,
    whose text WorkflowAgent hands on as the response."""

    @handler
    async def pause(self, packet: Packet, ctx: WorkflowContext[Packet]) -> None:
        await ctx.request_info(Pause(self.node.uid, packet), str)

    @response_handler
    async def resume(self, original_request: Pause, response: str, ctx: WorkflowContext[Packet]) -> None:
        await self.answered(original_request, json.loads(response), ctx)


class Interceptor(Executor):
    """A parent executor intercepting a sub-workflow's requests: it asks the application for each
    and answers the sub-workflow with the reply, as `WorkflowExecutor` documents."""

    def __init__(self, child: WorkflowExecutor):
        super().__init__(id=child.id + "_requests")
        self.child = child.id

    @handler
    async def forward(self, request: SubWorkflowRequestMessage, ctx: WorkflowContext[SubWorkflowResponseMessage]) -> None:
        await ctx.request_info(request.source_event, request.source_event.response_type)

    @response_handler
    async def answer(self, original_request: WorkflowEvent, response: int,
                     ctx: WorkflowContext[SubWorkflowResponseMessage]) -> None:
        await ctx.send_message(SubWorkflowResponseMessage(response, original_request), target_id=self.child)


class TextInterceptor(Interceptor):
    """An interceptor of requests answered by JSON text, which it hands on to the sub-workflow as it came."""

    @response_handler
    async def answer(self, original_request: WorkflowEvent, response: str,
                     ctx: WorkflowContext[SubWorkflowResponseMessage]) -> None:
        await ctx.send_message(SubWorkflowResponseMessage(response, original_request), target_id=self.child)


# --- Composites, and the bound on a workflow's steps ------------------------------------------------------------------

def step_bound(node: Node) -> int:
    """Bound executor activations in one workflow; subgraphs get their own bound."""
    if not node.children or node.op == "subgraph":
        return 1
    children = sum(step_bound(child) for child in node.children)
    if node.op in LOOPS:
        return 2 + node.params["count"] * (children + 1)  # start, body/tick, done
    return 4 + children  # covers fork/two tags/join; sequence and choice need less


def _sequence(compiler, node):
    left, right = compiler.emit(node.children[0]), compiler.emit(node.children[1])
    compiler.commands.append(("edge", left[1], right[0]))
    return left[0], right[1]


def _parallel(compiler, node):
    branches = [compiler.emit(child) for child in node.children]
    fork = compiler.relay(compiler.name(node, "fork"))
    tags = [compiler.relay(compiler.name(child, "branch")) for child in node.children]
    contracts = [compiler.analysis.node_contracts[child.uid] for child in node.children]
    names = [tag.id for tag in tags]

    async def merge(packets: list[Packet], ctx: WorkflowContext[Packet]):
        by_origin = {packet.origin: packet.data for packet in packets}
        if len(packets) != len(names) or set(by_origin) != set(names):
            raise SchemaViolation(f"{node.uid}: fan-in received packets from {[p.origin for p in packets]}")
        state = joined(node.uid, [by_origin[name] for name in names], [contract.outputs for contract in contracts])
        await ctx.send_message(Packet(state, compiler.name(node, "join")))

    join = FunctionExecutor(merge, id=compiler.name(node, "join"))
    compiler.commands.append(("fanout", fork, tuple(entry for entry, _ in branches)))
    for (_, exit), tag in zip(branches, tags, strict=True):
        compiler.commands.append(("edge", exit, tag))
    compiler.commands.append(("fanin", tuple(tags), join))
    return fork, join


def _choice(compiler, node):
    left, right = compiler.emit(node.children[0]), compiler.emit(node.children[1])
    join, name = compiler.relay(compiler.name(node, "join")), compiler.name(node, "choice")
    if compiler.routing == "targeted":
        async def route(packet: Packet, ctx: WorkflowContext[Packet]):
            target = left[0] if chosen(node, packet.data) else right[0]
            await ctx.send_message(Packet(dict(packet.data), name), target_id=target.id)
        router = FunctionExecutor(route, id=name)
        compiler.commands.extend((("edge", router, left[0]), ("edge", router, right[0])))
    else:
        router = compiler.relay(name)
        compiler.commands.append(("choice", router, node, left[0], right[0]))
    compiler.commands.append(("edge", left[1], join))
    compiler.commands.append(("edge", right[1], join))
    return router, join


def _repeat(compiler, node):
    body = compiler.emit(node.children[0])
    done = compiler.relay(compiler.name(node, "done"))
    key = "agentsmith:repeat:" + node.uid

    async def start(packet: Packet, ctx: WorkflowContext[Packet]):
        # Shared state persists across calls and outer-loop iterations.
        ctx.set_state(key, 0)
        await ctx.send_message(Packet(dict(packet.data), compiler.name(node, "start")))

    async def tick(packet: Packet, ctx: WorkflowContext[Packet]):
        count = ctx.get_state(key) + 1
        ctx.set_state(key, count)
        target = body[0] if count < node.params["count"] else done
        await ctx.send_message(Packet(dict(packet.data), compiler.name(node, "tick")), target_id=target.id)

    entry = FunctionExecutor(start, id=compiler.name(node, "start"))
    latch = FunctionExecutor(tick, id=compiler.name(node, "tick"))
    compiler.commands.extend((("edge", entry, body[0]), ("edge", body[1], latch),
                              ("edge", latch, body[0]), ("edge", latch, done)))
    return entry, done


def _loop(compiler, node):
    """Enter and go round while the predicate holds and the count allows: targeted sends."""
    body = compiler.emit(node.children[0])
    done = compiler.relay(compiler.name(node, "done"))
    key = "agentsmith:loop:" + node.uid

    def proceed(packet: Packet, count: int):
        return body[0] if count < node.params["count"] and chosen(node, packet.data) else done

    async def start(packet: Packet, ctx: WorkflowContext[Packet]):
        ctx.set_state(key, 0)
        await ctx.send_message(Packet(dict(packet.data), compiler.name(node, "start")), target_id=proceed(packet, 0).id)

    async def tick(packet: Packet, ctx: WorkflowContext[Packet]):
        count = ctx.get_state(key) + 1
        ctx.set_state(key, count)
        await ctx.send_message(Packet(dict(packet.data), compiler.name(node, "tick")), target_id=proceed(packet, count).id)

    entry = FunctionExecutor(start, id=compiler.name(node, "start"))
    latch = FunctionExecutor(tick, id=compiler.name(node, "tick"))
    compiler.commands.extend((("edge", entry, body[0]), ("edge", entry, done), ("edge", body[1], latch),
                              ("edge", latch, body[0]), ("edge", latch, done)))
    return entry, done


def _subgraph(compiler, node):
    # The parent checkpoints its nested workflows; the child's topology is its own.
    workflow = replace(compiler, checkpoint_storage=None, commands=[], subworkflows=[], nested=True).compile(
        node.children[0])
    child = WorkflowExecutor(workflow, id=compiler.name(node, "subgraph"), propagate_request=not compiler.intercept)
    compiler.subworkflows.append(child)
    if compiler.intercept and any(item.op == "request" for item in node.walk()):  # Else it requests nothing.
        interceptor = (TextInterceptor if compiler.agent else Interceptor)(child)
        compiler.commands.extend((("edge", child, interceptor), ("edge", interceptor, child)))
    return child, child


COMPOSITES = {"sequence": _sequence, "parallel": _parallel, "choice": _choice,
              "repeat": _repeat, "loop": _loop, "subgraph": _subgraph}


# --- The compiler: a workflow tree to the framework's workflow --------------------------------------------------------

MARGIN = 2  # Supersteps beyond the derived bound, so framework bookkeeping is never mistaken for divergence.


@dataclass
class Compiler:
    analysis: Analysis
    trace: Trace
    routing: str = "switch-case"  # How a choice routes: a switch-case group, conditional edges, or targeted sends.
    model_arguments: bool = False
    approval: bool = False  # Tools in the agent loop require approval, which a rule grants every call.
    model_stream: bool = False  # The agent runs streaming, and the model streams its replies.
    middleware: bool = False  # Pass-through agent, chat and function middleware wrap the agent's run.
    session: str = "none"  # Each agent run in no AgentSession, in a fresh one, or one saving history per model call.
    provider: bool = False  # The agent has a context provider whose hooks keep ContextProvider's defaults.
    store: SharedStore | None = None
    replies: Replies | None = None  # Model scripts of this execution, in occurrence order.
    checkpoint_storage: Any = None  # Given to the builder; nested workflows are checkpointed by their parent.
    intercept: bool = False  # Sub-workflow requests reach the parent as messages it forwards, or propagate.
    designated: bool = False  # The return executor is designated with `output_from`, or every yield is output.
    # The workflow runs as an agent (`as_agent`): it takes the call's input as a user message and answers with its
    # output, both JSON text, and its requests, nested ones too, are answered by JSON text.
    agent: bool = False
    nested: bool = False  # A sub-workflow's, whose input and output stay the parent's messages.
    commands: list[tuple] = field(default_factory=list)
    subworkflows: list[WorkflowExecutor] = field(default_factory=list)  # Direct children, for heap reads.

    @staticmethod
    def name(node: Node, suffix="node"):
        return f"n_{node.uid.replace('.', '_')}_{suffix}"

    async def checked(self, node: Node, payload: Payload, state: dict, ctx, reply=None) -> dict:
        contract = self.analysis.node_contracts[node.uid]
        if self.trace.delay:
            await asyncio.sleep(self.trace.delay(node.uid, state))
        with checked_span(node.uid, contract, self.trace, state):
            return checked_update(node.uid, contract, await payload(state, ctx, reply))

    def action(self, node: Node):
        name, payload = self.name(node), ACTIONS[node.op](node, self)
        if node.op == "request":
            return (TextRequestExecutor if self.agent else RequestExecutor)(self, node, name, payload)

        async def run(packet: Packet, ctx: WorkflowContext[Packet]):
            state = dict(packet.data)
            patch = await self.checked(node, payload, state, ctx)
            await ctx.send_message(Packet({**state, **patch}, name))

        return FunctionExecutor(run, id=name)

    @staticmethod
    def relay(name):
        async def run(packet: Packet, ctx: WorkflowContext[Packet]):
            await ctx.send_message(Packet(dict(packet.data), name))
        return FunctionExecutor(run, id=name)

    def emit(self, node: Node):
        if node.op in ACTIONS:
            action = self.action(node)
            return action, action
        return COMPOSITES[node.op](self, node)

    def compile(self, node: Node):
        entry, exit = self.emit(node)

        async def finish(packet: Packet, ctx: WorkflowContext[Packet, Packet]):
            await ctx.yield_output(packet)

        async def answer(packet: Packet, ctx: WorkflowContext[Packet, str]):
            await ctx.yield_output(json.dumps(packet.data))

        async def accept(messages: list[Message], ctx: WorkflowContext[Packet]):
            await ctx.send_message(Packet(json.loads(messages[-1].text), "input"))

        surfaced = self.agent and not self.nested
        sink = FunctionExecutor(answer if surfaced else finish, id=self.name(node, "return"))
        self.commands.append(("edge", exit, sink))
        if surfaced:
            start = FunctionExecutor(accept, id=self.name(node, "input"))
            self.commands.append(("edge", start, entry))
            entry = start
        # Each pause re-activates its executor and every enclosing workflow executor once, and an
        # interceptor twice more: to forward the request and to route the answer back.
        builder = WorkflowBuilder(start_executor=entry, checkpoint_storage=self.checkpoint_storage,
                                  max_iterations=step_bound(node) + (4 if self.intercept else 2) * pauses(node)
                                  + 1 + surfaced + MARGIN, **({"output_from": [sink]} if self.designated else {}))
        for kind, *items in self.commands:
            if kind == "edge":
                builder.add_edge(*items)
            elif kind == "fanout":
                builder.add_fan_out_edges(items[0], list(items[1]))
            elif kind == "fanin":
                builder.add_fan_in_edges(list(items[0]), items[1])
            elif kind == "choice":
                source, choice, left, right = items
                if self.routing == "conditional-edges":
                    # Edge conditions are not exclusive natively; the program states complementary ones.
                    builder.add_edge(source, left, condition=lambda packet, node=choice: chosen(node, packet.data))
                    builder.add_edge(source, right, condition=lambda packet, node=choice: not chosen(node, packet.data))
                else:
                    builder.add_switch_case_edge_group(source, [
                        RouteCase(condition=lambda packet, node=choice: chosen(node, packet.data), target=left),
                        Default(target=right),
                    ])
            else:
                raise ValueError(f"unknown Microsoft lowering command: {kind}")
        return builder.build()
