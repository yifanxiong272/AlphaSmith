"""A test case as a LangGraph.js application.

The exporter's files mirror the backend's: `actions.py` gives the atoms, `lowering.py` the StateGraphs,
`functional.py` the Functional API's authoring (the three as `js/server.mjs` builds them), and `runtime.py` how the
application is built and driven. `parts.mjs` holds what applications have in common (a scripted model, the agent
loop, slow storage and so on), copied where used. The backend calls back to Python for every component; the
application has them in JavaScript, where a text has its length in characters and JSON text is written as Python
writes it.

The exporter expresses the options listed in `EXPRESSED`; a test case that runs under another one is refused, not
approximated.
"""

from pathlib import Path

from ....contracts import require
from ....export import COMMON_JS, JsParts, js_assembled
from ..bridge import HERE
from . import runtime
from .functional import Functional
from .lowering import Graph

MODULES = HERE / "node_modules"  # The Node modules that an application runs with.
PARTS = JsParts(COMMON_JS, Path(__file__).with_name("parts.mjs"))
AUTHORINGS = {"graph": Graph, "functional": Functional}
# The values of each option that an exported application expresses; None is an option without effect on the test case.
EXPRESSED = {
    "langgraphjs.authoring": set(AUTHORINGS),
    "langgraphjs.api": {"invoke", "stream", "stream_events_v2", "stream_events_v3"},
    "langgraphjs.stream_modes": {None, "values", "all"}, "langgraphjs.checkpointer": {False, True},
    "langgraphjs.saver": {None, "memory", "sqlite"}, "langgraphjs.durability": {None, "async", "sync", "exit"},
    "langgraphjs.breakpoints": {"none", "before", "after"}, "langgraphjs.resume": {None, "live", "restore"},
    "langgraphjs.answers": {None, "all", "one"}, "langgraphjs.interrupts": {None, "result", "state"},
    "langgraphjs.routing": {None, "edges", "command"}, "langgraphjs.agent": {None, "graph", "react"},
    "langgraphjs.model_stream": {None, False, True}, "langgraphjs.schedule": {"as-is", "perturbed"},
    "langgraphjs.storage": {None, "as-is", "slow"}, "langgraphjs.cache": {False, True},
    "langgraphjs.cache_key": {None, "input", "reads"}, "langgraphjs.defer": {None, False, True},
    "langgraphjs.max_concurrency": {None, 1, 4},
    "langgraphjs.subgraph_checkpointer": {None, "inherit", "per-thread", "none"},
    "langgraphjs.step_timeout": {None, 3600}, "langgraphjs.timeout": {None, "run", "idle"},
    "langgraphjs.collector": {None, "reducer", "delta"}, "langgraphjs.reset": {None, "none", "overwrite"},
}


def export(case, analysis, option: dict, expected: dict, avoided: list[str]) -> str:
    """The application of a test case that ran under `option`, the options in effect; no known defect that the run
    avoided (`avoided`) changes this framework's application."""
    unexpressed = {key: value for key, value in option.items() if value not in EXPRESSED.get(key, {None})}
    require(not unexpressed, f"the exported application does not express {unexpressed} yet")
    path = AUTHORINGS[option["langgraphjs.authoring"]](case, analysis, option)
    replies = {uid: list(values) for uid, values in case.inputs.replies.items()}
    return js_assembled(PARTS, runtime.body(path, expected, list(analysis.contract.memory.schema)),
                        {"REPLIES": replies, "SEED": case.digest()})
