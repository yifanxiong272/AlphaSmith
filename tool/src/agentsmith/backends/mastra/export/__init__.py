"""A test case as a Mastra application.

The exporter's files mirror the backend's: `actions.py` gives the atoms and `lowering.py` the workflows (both as
`js/server.mjs` builds them), and `runtime.py` how the application is built and driven. `parts.mjs` holds what
applications have in common (a scripted model, the agent's run, a step's nested run and so on), copied where used.
The backend calls back to Python for every component; the application has them in JavaScript.

The exporter expresses the options listed in `EXPRESSED`; a test case that runs under another one is refused, not
approximated.
"""

from pathlib import Path

from ....contracts import require
from ....export import COMMON_JS, JsParts, js_assembled
from ..runtime import HERE, MastraBackend
from . import runtime
from .lowering import Steps

MODULES = HERE / "node_modules"  # The Node modules that an application runs with.
PARTS = JsParts(COMMON_JS, Path(__file__).with_name("parts.mjs"))
# The values of each option that an exported application expresses: all of them; None is an option without effect
# on the test case.
EXPRESSED = {key: {None, *values} for key, values in MastraBackend.options.items()}


def export(case, analysis, option: dict, expected: dict, avoided: list[str]) -> str:
    """The application of a test case that ran under `option`, the options in effect; no known defect that the run
    avoided (`avoided`) changes this framework's application."""
    unexpressed = {key: value for key, value in option.items() if value not in EXPRESSED.get(key, {None})}
    require(not unexpressed, f"the exported application does not express {unexpressed} yet")
    path = Steps(case, analysis, option)
    replies = {uid: list(values) for uid, values in case.inputs.replies.items()}
    return js_assembled(PARTS, runtime.body(path, expected, list(analysis.contract.memory.schema)),
                        {"REPLIES": replies, "SEED": case.digest()})
