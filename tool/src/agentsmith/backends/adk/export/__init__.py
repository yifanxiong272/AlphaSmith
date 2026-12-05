"""A test case as an ADK application.

The exporter's files mirror the backend's: `actions.py` gives the atoms, `lowering.py` the authoring as Workflow
graphs, `dynamic.py` the one with dynamic nodes, and `runtime.py` how the application is built and driven.
`parts.py` holds what applications have in common (a scripted model, the agent's run, slow storage and so on),
copied where used.

The exporter expresses the options listed in `EXPRESSED`; a test case that runs under another one is refused, not
approximated.
"""

from pathlib import Path

from ....contracts import require
from ....export import COMMON, Parts, assembled
from . import runtime
from .dynamic import Dynamic
from .lowering import Graph

PARTS = Parts(COMMON, Path(__file__).with_name("parts.py"))
AUTHORINGS = {"graph": Graph, "dynamic": Dynamic}
# The values of each option that an exported application expresses; None is an option without effect on the test case.
EXPRESSED = {
    "adk.authoring": set(AUTHORINGS), "adk.sessions": {"memory", "sqlite", "database"}, "adk.api": {"async", "sync"},
    "adk.resume": {None, "live", "restore"}, "adk.answers": {None, "all", "one"},
    "adk.interrupt_ids": {None, "distinct", "reused"}, "adk.concurrency": {None, 1},
    "adk.scope": {None, "session", "user", "app"}, "adk.retry": {None, "workflow", "node"},
    "adk.timeout": {None, 3600.0}, "adk.retry_delay": {None, "none", "backoff"},
    "adk.request": {None, "rerun", "answer"}, "adk.tool_threads": {None, 4}, "adk.model_stream": {None, False, True},
    "adk.tool_approval": {None, False, True}, "adk.schedule": {"as-is", "perturbed"},
    "adk.storage": {"as-is", "slow"}, "adk.plugin": {False, True}, "adk.functions": {None, "async", "sync",
                                                                                     "generator"},
    "adk.agent_callbacks": {None, False, True}, "adk.emit": {"return", "context"}, "adk.binding": {"state", "fields"},
    "adk.output_key": {None, False, True}, "adk.heap": {None, "state", "artifact"},
}


def export(case, analysis, option: dict, expected: dict, avoided: list[str]) -> str:
    """The application of a test case that ran under `option`, the options in effect; no known defect that the run
    avoided (`avoided`) changes this framework's application."""
    unexpressed = {key: value for key, value in option.items() if value not in EXPRESSED.get(key, {None})}
    require(not unexpressed, f"the exported application does not express {unexpressed} yet")
    path = AUTHORINGS[option["adk.authoring"]](case, analysis, option)
    replies = {uid: list(values) for uid, values in case.inputs.replies.items()}
    return assembled(PARTS, runtime.body(path, expected, list(analysis.contract.memory.schema)),
                     {"REPLIES": replies, "SEED": case.digest()})
