"""A test case as a LlamaIndex application.

The exporter's files mirror the backend's: `actions.py` gives the atoms, `lowering.py` the Workflows of steps, and
`runtime.py` how the application is built and driven. `parts.py` holds what applications have in common (the event
types, scripted LLMs, the agent's run and so on), copied where used.

The exporter expresses the options listed in `EXPRESSED`; a test case that runs under another one is refused, not
approximated.
"""

from pathlib import Path

from ....contracts import require
from ....export import COMMON, Parts, assembled
from . import runtime
from .lowering import Steps

PARTS = Parts(COMMON, Path(__file__).with_name("parts.py"))
# The values of each option that an exported application expresses; None is an option without effect on the test case.
EXPRESSED = {
    "llamaindex.api": {"run", "stream"}, "llamaindex.workers": {None, 4, 1},
    "llamaindex.subgraph": {None, "inline", "nested"}, "llamaindex.recovery": {None, "nested", "inline"},
    "llamaindex.resume": {None, "live", "restore", "journal"}, "llamaindex.agent": {None, "function", "workflow",
                                                                                    "react"},
    "llamaindex.streaming": {None, True, False}, "llamaindex.join": {None, "list", "collect", "take", "slots"},
    "llamaindex.context": {None, "fresh", "shared"}, "llamaindex.resource": {None, "sync", "async"},
    "llamaindex.heap": {None, "resource", "context", "typed", "typed-dict", "typed-path"},
    "llamaindex.validation": {True, False, "graph"}, "llamaindex.retry": {None, "none", "fixed", "backoff"},
    "llamaindex.progress": {False, True}, "llamaindex.serializer": {None, "json", "pickle"},
    "llamaindex.schedule": {"as-is", "perturbed"}, "llamaindex.timeout": {None, 3600.0},
    "llamaindex.runs": {None, 1}, "llamaindex.events": {"plain", "typed"},
    "llamaindex.requests": {None, "wait", "steps"},
}


def export(case, analysis, option: dict, expected: dict, avoided: list[str]) -> str:
    """The application of a test case that ran under `option`, the options in effect; no known defect that the run
    avoided (`avoided`) changes this framework's application."""
    unexpressed = {key: value for key, value in option.items() if value not in EXPRESSED.get(key, {None})}
    require(not unexpressed, f"the exported application does not express {unexpressed} yet")
    path = Steps(case, analysis, option)
    replies = {uid: list(values) for uid, values in case.inputs.replies.items()}
    return assembled(PARTS, runtime.body(path, expected, list(analysis.contract.memory.schema)),
                     {"REPLIES": replies, "SEED": case.digest()})
