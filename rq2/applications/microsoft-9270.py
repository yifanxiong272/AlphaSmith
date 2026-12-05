# A test case of α-Smith on microsoft-agent-framework 1.20.0: finding.
# Observed: agentsmith.contracts.SchemaViolation: the call returned with its run unfinished

import asyncio
import hashlib
import json
import shutil
import tempfile
from dataclasses import dataclass
from typing import Any

from agent_framework import Agent, BaseChatClient, ChatMiddlewareLayer, ChatResponse, ChatResponseUpdate, Content, ContextProvider, Executor, FileCheckpointStorage, FunctionExecutor, FunctionInvocationLayer, FunctionTool, Message, ResponseStream, ToolApprovalMiddleware, WorkflowBuilder, WorkflowContext, WorkflowEvent, WorkflowExecutor, agent_middleware, chat_middleware, function_middleware, handler, register_checkpoint_type, response_handler


REPLIES = {'r.0.0': [1], 'r.0.1.0.0': [{'answer': [{'call': 'c0'}, {'field': 'text'}, {'call': 'c2'}, {'call': 'c3'}, {'call': 'c1'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't1'}, {'args': {}, 'id': 'c1', 'name': 't0'}, {'args': {}, 'id': 'c2', 'name': 't0'}], [{'args': {}, 'id': 'c3', 'name': 't1'}]]}, {'answer': [{'field': 'text'}, {'field': 'x'}, {'call': 'c0'}, {'call': 'c1'}, {'call': 'c2'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't0'}, {'args': {}, 'id': 'c2', 'name': 't1'}]]}], 'r.0.1.1': [-71, 4611686018427387904]}  # What the environment answers each node, in order, cycling.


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


def failed():
    raise ToolFailure()


SEED = 'a312a56f1884d2ec'  # Fixes the waits of this application's schedule.


RUNS: dict = {}  # How often a node ran on a state.


def wait(uid, state):
    """A short wait before a node runs, so that tasks interleave differently: fixed by the node, its state and how
    often it ran on that state."""
    key = f"{SEED}:{uid}:{json.dumps(state, sort_keys=True)}"
    RUNS[key] = RUNS.get(key, 0) + 1
    return (0.0, 0.0, 0.001, 0.003, 0.01)[hashlib.sha256(f"{key}:{RUNS[key]}".encode()).digest()[0] % 5]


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


async def finish(packet: Packet, ctx: WorkflowContext[Packet, Packet]):
    """A workflow's last executor: its packet is the workflow's output."""
    await ctx.yield_output(packet)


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


def paused(event):
    """The pause that a request carries: an intercepted sub-workflow request carries the sub-workflow's event."""
    data = event.data
    while isinstance(data, WorkflowEvent):
        data = data.data
    return data


register_checkpoint_type(Packet)
register_checkpoint_type(Pause)
DIRECTORY = tempfile.mkdtemp()
storage = FileCheckpointStorage(DIRECTORY)


def r_0_1_0_0_t0() -> int:
    """Generated deterministic tool."""
    return failed() if -66 < 0 else -66


def r_0_1_0_0_t1() -> str:
    """Generated deterministic tool."""
    return str(9223372036854775807)


class r_0_0(Executor):
    @handler
    async def pause(self, packet: Packet, ctx: WorkflowContext[Packet]) -> None:
        await ctx.request_info(Pause("r.0.0", packet), int)

    @response_handler
    async def resume(self, original_request: Pause, response: int, ctx: WorkflowContext[Packet]) -> None:
        state, answer = original_request.packet.data, response
        await asyncio.sleep(wait("r.0.0", state))
        await ctx.send_message(Packet({**state, "x3": answer}, self.id))


async def r_0_1_0_0(packet: Packet, ctx: WorkflowContext[Packet]):
    state = packet.data
    await asyncio.sleep(wait("r.0.1.0.0", state))
    script = REPLIES["r.0.1.0.0"][seen.get("r.0.1.0.0", 0) % len(REPLIES["r.0.1.0.0"])]
    prompt = json.dumps({"text": state["text"], "x": state["x"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(script, prompt, {"t0": r_0_1_0_0_t0, "t1": r_0_1_0_0_t1}, "shift_int", passing=True, session="fresh")
    seen["r.0.1.0.0"] = seen.get("r.0.1.0.0", 0) + 1
    await ctx.send_message(Packet({**state, "slot": text}, "n_r_0_1_0_0_node"))


class r_0_1_1(Executor):
    @handler
    async def pause(self, packet: Packet, ctx: WorkflowContext[Packet]) -> None:
        await ctx.request_info(Pause("r.0.1.1", packet), int)

    @response_handler
    async def resume(self, original_request: Pause, response: int, ctx: WorkflowContext[Packet]) -> None:
        state, answer = original_request.packet.data, response
        await asyncio.sleep(wait("r.0.1.1", state))
        await ctx.send_message(Packet({**state, "x": answer}, self.id))


def workflow_r_0():
    n_r_0_0_node = r_0_0(id="n_r_0_0_node")
    n_r_0_1_0_0_node = FunctionExecutor(r_0_1_0_0, id="n_r_0_1_0_0_node")
    n_r_0_1_0_done = relay("n_r_0_1_0_done")
    n_r_0_1_0_start, n_r_0_1_0_tick = repeating("n_r_0_1_0_start", "n_r_0_1_0_tick", "agentsmith:repeat:r.0.1.0", 3, "n_r_0_1_0_0_node", "n_r_0_1_0_done")
    n_r_0_1_1_node = r_0_1_1(id="n_r_0_1_1_node")
    n_r_0_1_fork = relay("n_r_0_1_fork")
    n_r_0_1_0_branch = relay("n_r_0_1_0_branch")
    n_r_0_1_1_branch = relay("n_r_0_1_1_branch")
    n_r_0_1_join = join("n_r_0_1_join", {"n_r_0_1_0_branch": ('slot',), "n_r_0_1_1_branch": ('x',)})
    n_r_0_fork = relay("n_r_0_fork")
    n_r_0_0_branch = relay("n_r_0_0_branch")
    n_r_0_1_branch = relay("n_r_0_1_branch")
    n_r_0_join = join("n_r_0_join", {"n_r_0_0_branch": ('x3',), "n_r_0_1_branch": ('slot', 'x')})
    n_r_0_return = FunctionExecutor(finish, id="n_r_0_return")
    builder = WorkflowBuilder(start_executor=n_r_0_fork, max_iterations=25, output_from=[n_r_0_return])
    builder.add_edge(n_r_0_1_0_start, n_r_0_1_0_0_node)
    builder.add_edge(n_r_0_1_0_0_node, n_r_0_1_0_tick)
    builder.add_edge(n_r_0_1_0_tick, n_r_0_1_0_0_node)
    builder.add_edge(n_r_0_1_0_tick, n_r_0_1_0_done)
    builder.add_fan_out_edges(n_r_0_1_fork, [n_r_0_1_0_start, n_r_0_1_1_node])
    builder.add_edge(n_r_0_1_0_done, n_r_0_1_0_branch)
    builder.add_edge(n_r_0_1_1_node, n_r_0_1_1_branch)
    builder.add_fan_in_edges([n_r_0_1_0_branch, n_r_0_1_1_branch], n_r_0_1_join)
    builder.add_fan_out_edges(n_r_0_fork, [n_r_0_0_node, n_r_0_1_fork])
    builder.add_edge(n_r_0_0_node, n_r_0_0_branch)
    builder.add_edge(n_r_0_1_join, n_r_0_1_branch)
    builder.add_fan_in_edges([n_r_0_0_branch, n_r_0_1_branch], n_r_0_join)
    builder.add_edge(n_r_0_join, n_r_0_return)
    return builder.build()


def workflow_r():
    n_r_subgraph = WorkflowExecutor(workflow_r_0(), id="n_r_subgraph", propagate_request=True)
    n_r_return = FunctionExecutor(finish, id="n_r_return")
    builder = WorkflowBuilder(start_executor=n_r_subgraph, max_iterations=8, output_from=[n_r_return])
    builder.add_edge(n_r_subgraph, n_r_return)
    return builder.build()


def build():
    """The application, as it is built at the start and again after a restart."""
    application = workflow_r()
    return application


async def run(**given):
    """One run: with an input, with answers to its requests, or from a checkpoint."""
    return await application.run(checkpoint_storage=storage, **given)


CALLS = [{'flag': False, 'text': 'null', 'x': 0}]
observed = {"outputs": [], "failure": None}


async def main():
    """The calls in order, then the heap."""
    global application
    application = build()
    for index, value in enumerate(CALLS):
        try:
            result = await run(message=Packet(dict(value), "input"))
            produced = list(result.get_outputs())
            while pending := result.get_request_info_events():
                checkpoint = await application.resolve_pause_checkpoint_id(
                    {event.request_id for event in pending}, checkpoint_storage=storage)
                result = await run(checkpoint_id=checkpoint, responses={event.request_id: reply(paused(event).uid) for event in pending})
                produced += result.get_outputs()
        except Failure as failure:  # The workflow fails by design; no later call is made.
            observed["failure"] = [index, [str(failure)]]
            break
        observed["outputs"].append(produced[0].data)
    observed["heap"] = []


try:
    asyncio.run(main())
finally:
    shutil.rmtree(DIRECTORY, ignore_errors=True)
observed["replies"] = dict(sorted(seen.items()))
EXPECTED = {'outputs': [{'flag': False, 'text': 'null', 'x': -71, 'x3': 1, 'slot': '["9223372036854775807", "null", null, "9223372036854775807", null]'}], 'failure': None, 'replies': {'r.0.0': 1, 'r.0.1.0.0': 3, 'r.0.1.1': 1}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
