"""A test case as a LangGraph application.

The exporter's files mirror the backend's: `actions.py` gives the atoms, `lowering.py` the Graph API's authoring,
`functional.py` the Functional API's, and `runtime.py` how the application is built and driven. `parts.py` holds
what applications have in common (a scripted model, the agent loops, slow storage and so on), copied where used.

The exporter expresses the options listed in `EXPRESSED`; a test case that runs under another one is refused, not
approximated.
"""

from pathlib import Path

from ....contracts import require
from ....export import COMMON, Parts, assembled
from . import runtime
from .functional import Functional
from .lowering import Graph

PARTS = Parts(COMMON, Path(__file__).with_name("parts.py"))
AUTHORINGS = {"graph": Graph, "functional": Functional}
# The values of each option that an exported application expresses; None is an option without effect on the test case.
EXPRESSED = {
    "langgraph.authoring": set(AUTHORINGS),
    "langgraph.api": {"invoke", "stream", "stream_events", "ainvoke", "astream", "astream_events"},
    "langgraph.version": {None, "v1", "v2"}, "langgraph.stream_modes": {None, "values", "all"},
    "langgraph.checkpointer": {False, True}, "langgraph.saver": {None, "memory", "sqlite"},
    "langgraph.serde": {None, "default", "encrypted"}, "langgraph.durability": {None, "async", "sync", "exit"},
    "langgraph.agent": {None, "graph", "create_agent"}, "langgraph.model_stream": {None, False, True},
    "langgraph.tool_approval": {None, "none", "batched", "per_call"},
    "langgraph.breakpoints": {"none", "before", "after"}, "langgraph.max_concurrency": {None, 4, 1},
    "langgraph.resume": {None, "live", "restore"}, "langgraph.checkpoint": {None, "thread", "id"},
    "langgraph.answers": {None, "all", "one"}, "langgraph.interrupts": {None, "result", "state"},
    "langgraph.cache": {False, True}, "langgraph.step_timeout": {None, 3600},
    "langgraph.schedule": {"as-is", "perturbed"}, "langgraph.storage": {None, "as-is", "slow"},
    "langgraph.timeout": {None, "run", "idle"}, "langgraph.lowering": {None, "structured", "direct-return"},
    "langgraph.routing": {None, "edges", "command"}, "langgraph.defer": {None, False, True},
    "langgraph.subgraph_checkpointer": {None, "inherit", "per-thread", "none"},
    "langgraph.collector": {None, "reducer", "delta"}, "langgraph.reset": {None, "none", "overwrite"},
}


def export(case, analysis, option: dict, expected: dict, avoided: list[str]) -> str:
    """The application of a test case that ran under `option`, the options in effect; no known defect that the run
    avoided (`avoided`) changes this framework's application."""
    unexpressed = {key: value for key, value in option.items() if value not in EXPRESSED.get(key, {None})}
    require(not unexpressed, f"the exported application does not express {unexpressed} yet")
    path = AUTHORINGS[option["langgraph.authoring"]](case, analysis, option)
    replies = {uid: list(values) for uid, values in case.inputs.replies.items()}
    return assembled(PARTS, runtime.body(path, expected, list(analysis.contract.memory.schema)),
                     {"REPLIES": replies, "SEED": case.digest()})
