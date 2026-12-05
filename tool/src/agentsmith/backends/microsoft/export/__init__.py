"""A test case as a Microsoft Agent Framework application.

The exporter's files mirror the backend's: `actions.py` gives the atoms, `lowering.py` the authoring with
WorkflowBuilder, `functional.py` the functional workflow's, and `runtime.py` how the application is built and
driven. `parts.py` holds what applications have in common (a scripted chat client, the agent loop, the shared heap
and so on), copied where used.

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
    "microsoft.authoring": set(AUTHORINGS), "microsoft.routing": {None, "switch-case", "conditional-edges", "targeted"},
    "microsoft.tool_arguments": {None, "direct", "model"}, "microsoft.stream": {False, True},
    "microsoft.checkpoint": {"none", "memory", "file", "builder"},
    "microsoft.resume": {None, "live", "restore", "restore-in-place", "restore-two-step"},
    "microsoft.identity": {None, "explicit", "automatic"}, "microsoft.requests": {None, "propagate", "intercept"},
    "microsoft.outputs": {None, "implicit", "designated"}, "microsoft.tool_approval": {None, "none", "auto"},
    "microsoft.model_stream": {None, False, True}, "microsoft.middleware": {None, False, True},
    "microsoft.session": {None, "none", "fresh", "per-call"}, "microsoft.provider": {None, False, True},
    "microsoft.schedule": {"as-is", "perturbed"}, "microsoft.storage": {None, "as-is", "slow"},
    "microsoft.heap": {None, "collection", "state"}, "microsoft.surface": {None, "workflow", "agent"},
}


def export(case, analysis, option: dict, expected: dict, avoided: list[str]) -> str:
    """The application of a test case that ran under `option`, the options in effect; no known defect that the run
    avoided (`avoided`) changes this framework's application."""
    unexpressed = {key: value for key, value in option.items() if value not in EXPRESSED.get(key, {None})}
    require(not unexpressed, f"the exported application does not express {unexpressed} yet")
    path = AUTHORINGS[option["microsoft.authoring"]](case, analysis, option)
    replies = {uid: list(values) for uid, values in case.inputs.replies.items()}
    return assembled(PARTS, runtime.body(path, expected, list(analysis.contract.memory.schema)),
                     {"REPLIES": replies, "SEED": case.digest()})
