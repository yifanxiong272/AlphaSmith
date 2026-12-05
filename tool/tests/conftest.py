"""Stalled executions leave framework threads blocked forever, and a normal interpreter
exit would wait for them; the test process then exits directly, as the command does."""

import os
import sys
import threading


status = {}


def pytest_collection_modifyitems(config, items):
    """Skip tests of absent frameworks, declared by `project`/`projects` parameters or a `requires` marker. Other
    import errors stay failures: installing a framework with missing dependencies is not a valid test environment."""
    import pytest
    from environment import installed

    from agentsmith.backends.catalog import PROJECTS
    for item in items:
        params = item.callspec.params if hasattr(item, "callspec") else {}
        projects = (params["project"],) if "project" in params else tuple(params.get("projects", ()))
        required = tuple(project for marker in item.iter_markers("requires") for project in marker.args)
        if set(required) - PROJECTS.keys():
            raise pytest.UsageError(f"{item.nodeid}: unknown required framework {set(required) - PROJECTS.keys()}")
        projects += required
        missing = [project for project in projects if project in PROJECTS and not installed(project)]
        if missing:
            item.add_marker(pytest.mark.skip(reason=f"{', '.join(missing)} not installed in this environment"))


def pytest_sessionfinish(session, exitstatus):
    status["code"] = int(exitstatus)


def pytest_unconfigure(config):
    if any(not thread.daemon and thread is not threading.main_thread() for thread in threading.enumerate()):
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(status.get("code", 1))
