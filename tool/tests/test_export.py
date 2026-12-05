"""A test case is written as an application of each framework: well-formed source in the framework's language."""
import subprocess
from dataclasses import replace
from random import Random

import pytest
from environment import requires

from agentsmith.analysis import analyze
from agentsmith.backends.catalog import PROJECTS, select
from agentsmith.backends.reference import ReferenceBackend
from agentsmith.contracts import Invalid
from agentsmith.export import written
from agentsmith.generation import generate_program, sample_inputs
from agentsmith.ir import Case
from agentsmith.runner import Runner
from agentsmith.specs.core import REGISTRY

AUTHORINGS = [("langgraph", "graph"), ("langgraph", "functional"), ("microsoft", "graph"), ("microsoft", "functional"),
              ("adk", "graph"), ("adk", "dynamic"), ("llamaindex", None), ("crewai", None),
              ("langgraphjs", "graph"), ("langgraphjs", "functional"), ("mastra", None)]


@pytest.mark.parametrize("need", [None, "model"])
@pytest.mark.parametrize("framework, authoring", AUTHORINGS)
def test_a_test_case_is_written_as_a_well_formed_application(framework, authoring, need, tmp_path):
    requires(framework)
    backends, registry = select((framework,), REGISTRY)
    runner = Runner(registry, backends, ReferenceBackend(), 20.0, hang_oracle=False)
    written_ones = 0
    try:
        for seed in range(1, 40):
            try:
                program = generate_program(registry, Random(seed), 9, 3, need=need)
                inputs = sample_inputs(program, registry, Random(seed), 3)
                config = {f"{framework}.authoring": authoring} if authoring else {}
                case = Case(program, replace(inputs, config=config))
                analyze(case, registry)
                source = written(runner, case, registry)["application"]
            except Invalid:  # Not a valid input.
                continue
            written_ones += 1
            if PROJECTS[framework].javascript:
                path = tmp_path / f"application{seed}.mjs"
                path.write_text(source)
                assert subprocess.run(["node", "--check", str(path)], capture_output=True).returncode == 0, seed
            else:
                compile(source, f"application{seed}.py", "exec")
            if written_ones == 6:
                break
    finally:
        runner.close()
    assert written_ones == 6
