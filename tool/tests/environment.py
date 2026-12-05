"""Which frameworks this test environment installs: CrewAI has an environment of its own (README). A framework's
distributions are looked up without importing it, since importing CrewAI starts a telemetry thread."""

from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
import shutil

import pytest

from agentsmith.backends.catalog import PROJECTS


def installed(project: str) -> bool:
    if not PROJECTS[project].packages:  # The JavaScript frameworks have no Python distribution.
        return bool(shutil.which("node") and (Path(__file__).parents[1] / "src/agentsmith/backends" / project / "js/node_modules").exists())
    try:
        return all(distribution(package) for package in PROJECTS[project].packages)
    except PackageNotFoundError:
        return False


def requires(*projects: str):
    """Skip the calling test, or the module that calls it before importing the frameworks, unless this environment
    installs every one of `projects`."""
    missing = [project for project in projects if not installed(project)]
    if missing:
        pytest.skip(f"{', '.join(missing)} not installed in this environment", allow_module_level=True)
