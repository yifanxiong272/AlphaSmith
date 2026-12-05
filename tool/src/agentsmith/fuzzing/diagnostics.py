"""What a campaign exercised: components, program shapes, executed callbacks and cache activity."""

import json
from collections import Counter
from dataclasses import dataclass, field

from ..events import CacheEvent, CallEvent, NodeEvent
from ..ir import Node, Program
from ..runner import RunResult


def height(node: Node) -> int:
    return 1 + max((height(child) for child in node.children), default=0)


def _rows(counts, columns):
    return [dict(zip(columns, key), count=count) for key, count in sorted(counts.items())]


@dataclass
class Diagnostics:
    components: Counter = field(default_factory=Counter)  # Programs containing each component.
    shapes: Counter = field(default_factory=Counter)
    inputs: Counter = field(default_factory=Counter)  # Planned calls and distinct initial states, not completed calls.
    callbacks: Counter = field(default_factory=Counter)  # Payloads that actually ran, per framework.
    caches: Counter = field(default_factory=Counter)
    options: Counter = field(default_factory=Counter)  # Effective option values, per framework.
    option_pairs: Counter = field(default_factory=Counter)  # Explicitly requested values versus effective values.
    calls: Counter = field(default_factory=Counter)  # Actual invocation starts/completions/failures, per executor.
    confirmations: Counter = field(default_factory=Counter)  # Repeated executions, by earlier and judged outcomes.

    def add(self, program: Program, result: RunResult):
        ops = {node.uid: node.op for node in program.root.walk()}
        self.components.update(set(ops.values()))
        self.shapes[len(ops), height(program.root)] += 1
        calls = result.case.inputs.calls
        self.inputs[len(calls), len({json.dumps(value, sort_keys=True) for value in calls})] += 1
        observations = {**({"reference": result.reference} if result.reference is not None else {}), **result.natives}
        for executor, observation in observations.items():
            self.calls.update((executor, event.phase) for event in observation.events if isinstance(event, CallEvent))
        for framework, observation in result.natives.items():
            self.options.update((framework, key, json.dumps(value)) for key, value in observation.config.items())
            self.option_pairs.update((framework, key, json.dumps(result.case.inputs.config[key]), json.dumps(value))
                                     for key, value in observation.config.items() if key in result.case.inputs.config)
            if observation.earlier:
                self.confirmations[framework, ",".join(observation.earlier), observation.status] += 1
            for event in observation.events:
                if isinstance(event, NodeEvent) and event.phase == "start":
                    self.callbacks[framework, ops[event.uid], event.role] += 1
                elif isinstance(event, CacheEvent):
                    self.caches[framework, event.operation] += event.items

    def summary(self):
        return {
            "programs_containing": dict(sorted(self.components.items())),
            "program_shapes": _rows(self.shapes, ("nodes", "height")),
            "input_sequences": _rows(self.inputs, ("calls", "distinct_states")),
            "callback_invocations": _rows(self.callbacks, ("framework", "op", "role")),
            "cache_items": _rows(self.caches, ("framework", "operation")),
            "effective_options": _rows(self.options, ("framework", "option", "value")),
            "requested_effective_options": _rows(self.option_pairs, ("framework", "option", "requested", "effective")),
            "invocations": _rows(self.calls, ("executor", "phase")),
            "confirmations": _rows(self.confirmations, ("framework", "earlier", "judged")),
        }
