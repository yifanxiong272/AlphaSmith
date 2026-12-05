"""A test case as a CrewAI application.

The exporter's files mirror the backend's: `actions.py` gives the atoms, `lowering.py` the Flows of methods, and
`runtime.py` how the application is built and driven. `parts.py` holds what applications have in common (the access
to a flow's state, a scripted LLM, the agent's run, a persistence of the application's own and so on), copied where
used.

The exporter expresses the options listed in `EXPRESSED`; a test case that runs under another one is refused, not
approximated.
"""

from pathlib import Path

from ....contracts import require
from ....export import COMMON, Parts, assembled
from . import runtime
from .lowering import Flows

PARTS = Parts(COMMON, Path(__file__).with_name("parts.py"))
# The values of each option that an exported application expresses; None is an option without effect on the test case.
EXPRESSED = {
    "crewai.api": {"async", "sync"}, "crewai.methods": {"async", "sync"}, "crewai.state": {"dict", "model"},
    "crewai.subgraph": {None, "inline", "nested"}, "crewai.feedback": {None, "pause", "provider", "ask"},
    "crewai.persist": {False, True}, "crewai.persist_scope": {None, "class", "methods"},
    "crewai.cache": {None, True, False}, "crewai.storage": {None, "as-is", "slow"},
    "crewai.persistence": {None, "sqlite", "memory"}, "crewai.restore": {None, "checkpoint", "fork"},
    "crewai.schedule": {"as-is", "perturbed"}, "crewai.stream": {False, True},
    "crewai.checkpoint_provider": {None, "json", "sqlite"},
    "crewai.checkpoint_events": {None, "finished", "flow", "all"}, "crewai.max_checkpoints": {None, 1},
}


def export(case, analysis, option: dict, expected: dict, avoided: list[str]) -> str:
    """The application of a test case that ran under `option`, the options in effect, avoiding the known defects
    whose issues are given."""
    unexpressed = {key: value for key, value in option.items() if value not in EXPRESSED.get(key, {None})}
    require(not unexpressed, f"the exported application does not express {unexpressed} yet")
    path = Flows(case, analysis, option)
    replies = {uid: list(values) for uid, values in case.inputs.replies.items()}
    body = runtime.body(path, expected, list(analysis.contract.memory.schema), avoided)
    return assembled(PARTS, body, {"REPLIES": replies, "SEED": case.digest()}, runtime.SETUP)
