"""CrewAI Flows invocation lifecycle."""

import asyncio
import atexit
import json
import logging
import os
import shutil
import sqlite3
import tempfile
from contextlib import closing
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any


for name in ("CREWAI_DISABLE_TELEMETRY", "CREWAI_DISABLE_VERSION_CHECK", "OTEL_SDK_DISABLED"):
    os.environ.setdefault(name, "true")  # CrewAI sends no telemetry and checks no version online.
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
if "CREWAI_STORAGE_DIR" not in os.environ:  # Every flow opens a default memory, whose store CrewAI keeps there.
    os.environ["CREWAI_STORAGE_DIR"] = tempfile.mkdtemp(prefix="agentsmith-crewai-storage-")
    atexit.register(shutil.rmtree, os.environ["CREWAI_STORAGE_DIR"], ignore_errors=True)

import pyarrow  # noqa: F401  Loaded before workers fork, as macOS cannot initialize it in a forked child.
from crewai import CheckpointConfig
from crewai.events.event_bus import crewai_event_bus
from crewai.events.event_listener import event_listener
from crewai.flow import HumanFeedbackPending
from crewai.flow.flow import Flow, start
from crewai.flow.flow_config import flow_config
from crewai.flow.persistence import SQLiteFlowPersistence
from crewai.flow.persistence.base import FlowPersistence
from crewai.state import SqliteProvider
from pydantic import PrivateAttr

from ...analysis import Analysis, pauses, resumable, resumes
from ...execution import Defect, ExecutionContext, avoids, settings
from ...ir import Case, Registry
from ..native import Schedule, component, resumptions, slowed
from .lowering import ACTIONS, COMPOSITES, MEMORY, Asking, Compiler


event_listener.formatter.console.quiet = True  # CrewAI prints a panel for every flow event,
logging.getLogger("crewai").setLevel(logging.CRITICAL)  # and logs every failed listener as an error.

# The events a failed call's checkpoints are written on: when a method finishes, on every flow event, or on every event.
CHECKPOINT_EVENTS = {
    "finished": ["method_execution_finished"],
    "flow": ["flow_created", "flow_started", "flow_finished", "flow_paused", "method_execution_started",
             "method_execution_finished", "method_execution_failed", "method_execution_paused",
             "human_feedback_requested", "human_feedback_received", "flow_input_requested", "flow_input_received"],
    "all": ["*"],
}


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
        from crewai.flow.async_feedback.types import PendingFeedbackContext
        if flow_uuid not in self._pending:
            return None
        state, context = self._pending[flow_uuid]
        return json.loads(state), PendingFeedbackContext.from_dict(json.loads(context))

    def clear_pending_feedback(self, flow_uuid) -> None:
        self._pending.pop(flow_uuid, None)


def newest(checkpoint: CheckpointConfig, saved: Path) -> str | None:
    """The newest checkpoint of a call, as CrewAI orders them when it prunes old ones: the last file a JSON provider
    wrote, or the last row of a SQLite provider's database."""
    if isinstance(checkpoint.provider, SqliteProvider):
        try:
            with closing(sqlite3.connect(checkpoint.location)) as connection:
                row = connection.execute("SELECT id FROM checkpoints ORDER BY rowid DESC LIMIT 1").fetchone()
        except sqlite3.OperationalError:  # No checkpoint was written: the table does not exist.
            return None
        return f"{checkpoint.location}#{row[0]}" if row else None
    latest = max(saved.rglob("*.json"), default=None, key=lambda path: path.stat().st_mtime_ns)
    return str(latest) if latest else None


# The known defects of CrewAI (`execution.Defect`); `execute` holds what avoids each.
DEFECTS = (
    Defect("crewai-15", "A flow persistence written to CrewAI's documented interface cannot be restored from: "
           "restoring any checkpoint fails with \"Can't instantiate abstract class FlowPersistence\". The "
           "application's persistence also names its class as its persistence_type, under which CrewAI then finds "
           "it."),
)


@dataclass
class CrewAIBackend:
    name: str = "crewai"
    defects = DEFECTS
    avoid: frozenset[str] | None = None  # The issues of the known defects to avoid; None, all of them.
    # Framework-specific conditions (specs/core.py) its documented behavior needs: parallel listeners share one flow
    # state, and a resumed call reruns a nested flow from its start.
    conditions = frozenset({"shared-reads", "resumed-nested"})
    options = {
        "crewai.api": ("async", "sync"),  # `kickoff_async` and `resume_async`, or the blocking `kickoff` and `resume`.
        "crewai.methods": ("async", "sync"),  # Flow methods are coroutines, or functions CrewAI runs on worker threads.
        "crewai.state": ("dict", "model"),  # Unstructured state, or a Pydantic model of the program's fields.
        "crewai.subgraph": ("inline", "nested"),  # Subgraph methods in the flow, or a nested flow run by one method.
        # A request's provider raises `HumanFeedbackPending`, and the reply resumes the flow `from_pending`, or
        # the provider returns the reply while the flow waits; or the request is a method calling `Flow.ask`, which
        # the application's input provider answers.
        "crewai.feedback": ("pause", "provider", "ask"),
        "crewai.persist": (False, True),  # Whether `@persist` saves the state after every method.
        "crewai.persist_scope": ("class", "methods"),  # `@persist` on the flow class, or on each of its methods.
        "crewai.cache": (True, False),  # Whether agents cache tool results by their arguments.
        "crewai.storage": ("as-is", "slow"),  # Writes to the flows' persistence as they come, or each after a delay.
        # The flows' persistence: CrewAI's SQLite one, or the application's own implementation of its interface.
        "crewai.persistence": ("sqlite", "memory"),
        # A failed call resumes from its newest checkpoint with `Flow.from_checkpoint`, or forks it (`Flow.fork`):
        # the same restore under a new lineage and state id.
        "crewai.restore": ("checkpoint", "fork"),
        "crewai.schedule": ("as-is", "perturbed"),  # Components run as scheduled, or each after a short wait.
        # A kickoff returns the final output, or streams its frames (`stream_events`, `astream`), read to their end.
        "crewai.stream": (False, True),
        # A failed call's checkpoints: in JSON files or a SQLite database, written on some events, all kept or
        # pruned to the newest.
        "crewai.checkpoint_provider": ("json", "sqlite"),
        "crewai.checkpoint_events": ("finished", "flow", "all"),
        "crewai.max_checkpoints": (None, 1),
    }

    def __post_init__(self):
        self.version = version("crewai")

    @property
    def bindings(self):
        return {**ACTIONS, **COMPOSITES}

    def warm(self):
        """Build one flow, so that a worker opens CrewAI's default memory before its first execution: on a loaded
        machine that alone can take seconds."""
        type("Warm", (Flow,), {"begin": start()(lambda flow: None)})()

    def check_registry(self, registry: Registry):
        missing = set(registry) - set(self.bindings)
        if missing:
            raise ValueError(f"missing lowering: {sorted(missing)}")

    def effective(self, case: Case) -> dict[str, Any]:
        """The requested options, except where the program decides; an option with no effect is None."""
        option, nodes = settings(case, self.options), list(case.program.root.walk())
        ops = {node.op for node in nodes}
        # A recovery's or a retry's body runs as a nested flow, whose pause is not its parent's: a request there is
        # answered while the flow waits.
        if option["crewai.feedback"] == "pause" and any(
                node.op in {"recover", "retry"} and pauses(node.children[0]) for node in nodes):
            option["crewai.feedback"] = "provider"
        paused = "request" in ops and option["crewai.feedback"] == "pause"
        inert = {"crewai.subgraph": not any(node.op == "subgraph" and not pauses(node) for node in nodes),
                 "crewai.feedback": "request" not in ops,
                 "crewai.cache": "model" not in ops,
                 "crewai.storage": not (paused or option["crewai.persist"]),
                 "crewai.persistence": not (paused or option["crewai.persist"]),
                 "crewai.restore": not case.inputs.resumes,
                 "crewai.persist_scope": not option["crewai.persist"],
                 **dict.fromkeys(("crewai.checkpoint_provider", "crewai.checkpoint_events", "crewai.max_checkpoints"),
                                 not case.inputs.resumes)}
        return {name: None if inert.get(name) else value for name, value in option.items()}

    def execute(self, case: Case, analysis: Analysis, context: ExecutionContext) -> list[dict[str, Any]]:
        option = context.config = self.effective(case)
        # A case runs as a fresh application: no flow of an earlier case stays registered in the runtime state
        # that CrewAI's checkpoints serialize.
        crewai_event_bus.reset_runtime_state()
        if option["crewai.schedule"] == "perturbed":
            context.trace.delay = Schedule(case.digest())
        root, replies, heap = case.program.root, context.replies, {}
        if {node.op for node in root.walk()} & MEMORY:
            context.read_heap = lambda: dict(heap)
        with tempfile.TemporaryDirectory(prefix="agentsmith-crewai-") as directory:
            own = option["crewai.persistence"] == "memory"
            kind = MemoryFlowPersistence if own else SQLiteFlowPersistence
            storage = slowed(kind, "save_state", "save_pending_feedback") if option["crewai.storage"] == "slow" else kind
            # While crewai-15 stands, the application's own persistence names its class, so that a restore finds it.
            named = {"persistence_type": MemoryFlowPersistence.__name__} if avoids(self, "crewai-15") else {}
            persistence = storage(**named) if own else storage(str(Path(directory) / "flows.db"))
            compiler = Compiler(analysis, root, context.trace, replies, heap, methods=option["crewai.methods"],
                                state=option["crewai.state"], nested=option["crewai.subgraph"] == "nested",
                                feedback=option["crewai.feedback"] or "pause",
                                persistence=persistence if option["crewai.persist"] else None,
                                persist_scope=option["crewai.persist_scope"] or "class",
                                cache=option["crewai.cache"] is not False)
            flow = compiler.compile(root)
            synchronous, streamed = option["crewai.api"] == "sync", option["crewai.stream"]

            async def run(instance, method: str, *args, **kwargs):
                """A flow's `kickoff` or `resume`: awaited, or the blocking call, which runs its own event loop. A
                streamed kickoff returns its session, whose result is the output once every frame was read."""
                if streamed and method == "kickoff":
                    instance.stream = True
                    if synchronous:
                        session = instance.kickoff(*args, **kwargs)
                        for _ in session:
                            pass
                    else:
                        session = await instance.kickoff_async(*args, **kwargs)
                        async for _ in session:
                            pass
                    return session.result
                if synchronous:
                    return getattr(instance, method)(*args, **kwargs)
                return await getattr(instance, method + "_async")(*args, **kwargs)

            async def call(index: int, value: dict):
                """Kick the flow off; answer each pause by resuming the flow CrewAI saved; resume a failure from
                the flow's last checkpoint, as CrewAI documents for a run that failed."""
                # Checkpoints of this call, written whenever a method finishes, where it may be resumed.
                saved = Path(directory) / f"call-{index}"
                kept = {"max_checkpoints": option["crewai.max_checkpoints"]} if option["crewai.max_checkpoints"] else {}
                provider = {"provider": SqliteProvider()} if option["crewai.checkpoint_provider"] == "sqlite" else {}
                checkpoint = CheckpointConfig(location=str(saved), on_events=CHECKPOINT_EVENTS[
                    option["crewai.checkpoint_events"] or "finished"], **provider, **kept) if (
                    case.inputs.resumes and resumable(root) & analysis.contract.raises) else None
                instance = flow(persistence=persistence, checkpoint=checkpoint)
                step, resumed = lambda: run(instance, "kickoff", inputs=compiler.encoded(value)), 0
                for _ in resumptions(root, case.inputs.resumes):
                    try:
                        result = await step()
                    except Exception as exc:
                        if not resumes(exc, case, analysis, resumed):
                            raise
                        resumed += 1
                        latest = newest(checkpoint, saved)
                        if latest is None:  # No checkpoint was written: the run starts over.
                            instance = flow(persistence=persistence, checkpoint=checkpoint)
                            step = lambda: run(instance, "kickoff", inputs=compiler.encoded(value))
                        else:
                            restore = type(instance).fork if option["crewai.restore"] == "fork" else type(
                                instance).from_checkpoint
                            instance = restore(CheckpointConfig(restore_from=latest))
                            instance.persistence, instance.checkpoint = persistence, checkpoint
                            step = lambda: run(instance, "kickoff")
                        continue
                    if not isinstance(result, HumanFeedbackPending):
                        return {key: value for key, value in compiler.read(instance).items()
                                if key in analysis.final_schema}
                    pending = result.context
                    uid, identity = component(pending.method_name), f"{pending.flow_id}:{pending.method_name}"
                    context.trace.protocol("pause", (uid, identity))
                    instance = type(instance).from_pending(pending.flow_id, persistence, checkpoint=checkpoint)
                    context.trace.protocol("answer", identity)
                    step = lambda reply=str(replies.next(uid)): run(instance, "resume", reply)

            async def invoke_all():
                for index, value in enumerate(case.inputs.calls):
                    with context.call(index):
                        result = await call(index, value)
                        context.trace.protocol("output", result)
                        context.trace.protocol("end", False)
                        context.record(result)
                return context.outputs

            # Under `ask`, the application answers `Flow.ask` through CrewAI's global input provider, which flows
            # restored from a checkpoint and nested flows resolve as well.
            asked, flow_config.input_provider = flow_config.input_provider, (
                Asking(context.trace, replies) if option["crewai.feedback"] == "ask" else flow_config.input_provider)
            try:
                if not synchronous:
                    return asyncio.run(invoke_all())
                # The blocking API in a plain thread, as a synchronous application calls it: the driver never
                # awaits, so it runs to its end at its first step, outside any event loop.
                try:
                    invoke_all().send(None)
                except StopIteration as stop:
                    return stop.value
                raise RuntimeError("the synchronous driver awaited")
            finally:
                crewai_event_bus.flush()  # This case's event handlers, checkpoint writes included, end with it.
                flow_config.input_provider = asked
