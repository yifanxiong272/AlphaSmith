import json
from dataclasses import asdict, replace
from random import Random

import pytest
from test_contracts import add, fail, make_case, node, recover
from test_runtime import runner

from agentsmith.analysis import analyze
from agentsmith.contracts import INT64, InjectedFailure
from agentsmith.events import CacheEvent, CallEvent, NodeEvent, Trace
from agentsmith.execution import Observation, observe
from agentsmith.fuzzing.campaign import Campaign, run_campaign
from agentsmith.coverage import MEASURED
from agentsmith.coverage.python import CodeCoverage
from agentsmith.fuzzing.diagnostics import Diagnostics
from agentsmith.generation import generate_program
from agentsmith.oracles import judge
from agentsmith.runner import RunResult
from agentsmith.specs.core import REGISTRY


@pytest.mark.requires("microsoft")
def test_implementation_coverage_scopes_are_declared_per_project():
    pytest.importorskip("coverage")
    from agentsmith.coverage import meter as measuring

    meter = measuring(("langgraph", "microsoft"), "statements")
    assert "langgraph/prebuilt/tool_node.py" in meter.scopes["langgraph.prebuilt"]
    assert "langchain_core/tools/base.py" in meter.scopes["langchain_core"]
    assert "langgraph/checkpoint/memory/__init__.py" in meter.scopes["langgraph.checkpoint"]
    assert "langgraph/channels/last_value.py" in meter.scopes["langgraph"]
    assert "agent_framework/_workflows/_workflow_builder.py" in meter.scopes["microsoft.workflows"]
    assert all(names for names in meter.scopes.values())


@pytest.mark.parametrize("project,package,included,excluded", [
    ("adk", "google-adk", "google/adk/models/base_llm.py", "google/adk/evaluation/"),
    ("llamaindex", "llama-index-workflows", "llama_index/core/storage/kvstore/simple_kvstore.py",
     "llama_index/core/indices/"),
])
def test_project_manifests_cover_native_resources_but_not_unrelated_subsystems(project, package, included, excluded):
    pytest.importorskip("coverage")
    from importlib.metadata import PackageNotFoundError, version

    from agentsmith.coverage import meter as measuring
    try:
        version(package)
    except PackageNotFoundError:
        pytest.skip(f"{package} is not installed")
    meter = measuring((project,), "statements")
    assert included in meter.files
    assert not any(name.startswith(excluded) for name in meter.files)
    assert set(meter.files) == set().union(*(set(v) for k, v in meter.scopes.items() if k != "all"))


def test_event_fields_are_data_and_input_snapshots_are_owned_by_the_trace():
    trace, values = Trace(), {"x": 7}
    with trace.call(3):
        with trace.node("r:handler&node", "handler", values):
            values["x"] = 12
        trace.cache("set", 4)
    assert trace.events == [
        CallEvent(3), NodeEvent(3, "r:handler&node", "handler", {"x": 7}),
        NodeEvent(3, "r:handler&node", "handler", {"x": 7}, "ok"),
        CacheEvent(3, "set", 4), CallEvent(3, "ok"),
    ]
    assert asdict(trace.events[1])["kind"] == "node"


def test_trace_records_failure_without_replacing_the_exception():
    trace, error = Trace(), InjectedFailure("r:user")
    with pytest.raises(InjectedFailure) as caught:
        with trace.call(0), trace.node("r", "node", {}):
            raise error
    assert caught.value is error
    assert trace.events[-2:] == [NodeEvent(0, "r", "node", {}, "raise"), CallEvent(0, "raise")]


def test_observation_owns_a_snapshot_even_if_an_executor_retains_its_recorder():
    class RecordingExecutor:
        def execute(self, case, analysis, context):
            self.trace = context.trace
            with context.trace.call(0):
                return [{**case.inputs.calls[0], "x": 8}]
    case, executor = make_case(add()), RecordingExecutor()
    result = observe(executor, case, analyze(case, REGISTRY), 30)
    executor.trace.cache("set")
    assert result.status == "ok"
    assert result.events == [CallEvent(0), CallEvent(0, "ok")]


def test_traces_record_actual_intermediate_inputs_and_diagnostics_count_executed_payloads():
    tree = node("sequence", {}, add(5), node("render", {"src": "x", "dst": "text"}))
    case = make_case(tree)
    result = runner().run(case)
    assert result.decision.verdict == "passed"
    for observation in result.natives.values():
        inputs = {e.uid: e.inputs for e in observation.events if isinstance(e, NodeEvent) and e.phase == "start"}
        assert inputs == {"r.0": {"x": 7}, "r.1": {"x": 12}}
    diagnostics = Diagnostics()
    diagnostics.add(case.program, result)
    assert diagnostics.components == {"sequence": 1, "add": 1, "render": 1}
    assert diagnostics.callbacks == {("langgraph", "add", "node"): 1, ("langgraph", "render", "node"): 1}
    assert diagnostics.shapes == {(3, 2): 1}


@pytest.mark.parametrize("flag", [False, True])


def test_payload_activation_is_not_inferred_from_a_configured_recovery(flag):
    case = make_case(recover(fail(), add()), flag=flag)
    diagnostics = Diagnostics()
    diagnostics.add(case.program, runner().run(case))
    handlers = sum(count for (_, _, role), count in diagnostics.callbacks.items() if role == "handler")
    assert handlers == (1 if flag else 0)


def test_cache_measurements_count_items_not_batches_and_never_infer_callbacks():
    case = make_case(add())
    events = [CacheEvent(0, "set", 3), CacheEvent(1, "hit", 2)]
    diagnostics = Diagnostics()
    diagnostics.add(case.program, RunResult(case, {}, judge({}, Observation("ok")), natives={"langgraph": Observation("ok", events=events)}))
    assert diagnostics.caches == {("langgraph", "set"): 3, ("langgraph", "hit"): 2}
    assert not diagnostics.callbacks


def test_oracles_ignore_measurements_and_compare_only_public_observations():
    reference = Observation("ok", outputs=[{"x": 8}])
    native = Observation("ok", outputs=[{"x": 8}], events=[CacheEvent(1, "hit", 7)])
    baseline = judge({"langgraph": native}, reference)
    native.events = [NodeEvent(0, "r", "handler", {}, "raise")]
    assert judge({"langgraph": native}, reference) == baseline
    assert baseline.verdict == "passed"


def test_framework_differential_compares_every_pair_of_frameworks():
    natives = {
        "a": Observation("ok", outputs=[{"x": 8}]),
        "b": Observation("ok", outputs=[{"x": 9}]),
        "c": Observation("ok", outputs=[{"x": 8}]),
    }
    decision = judge(natives, Observation("ok", outputs=[{"x": 8}]))
    assert decision.verdict == "finding"
    assert decision.framework_differential == {"a~b": "output_mismatch", "a~c": "passed", "b~c": "output_mismatch"}
    assert decision.reference_differential == {"a": "passed", "b": "output_mismatch", "c": "passed"}


def test_code_coverage_uses_a_fixed_manifest_and_does_not_affect_execution(tmp_path):
    pytest.importorskip("coverage")
    entered = tmp_path / "entered.py"
    dormant = tmp_path / "dormant.py"
    entered.write_text("def choose(flag):\n    if flag:\n        return 1\n    return 0\n")
    dormant.write_text("def untouched():\n    return 2\n")
    meter = CodeCoverage({"target/entered.py": entered, "target/dormant.py": dormant},
                         {"target": ("target/",)})
    namespace = {}
    with meter.collect():
        exec(compile(entered.read_text(), str(entered), "exec"), namespace)
        assert namespace["choose"](True) == 1
    snapshot = meter.snapshot(detail=True)
    assert snapshot["scopes"]["target"] == snapshot["scopes"]["all"]
    assert snapshot["files"]["target/dormant.py"]["covered_statements"] == 0
    assert snapshot["scopes"]["all"]["covered_statements"] < snapshot["scopes"]["all"]["statements"]
    assert snapshot["scopes"]["all"]["covered_branches"] < snapshot["scopes"]["all"]["branches"]


def test_code_coverage_progress_snapshots_are_cheap_and_omit_branch_analysis(tmp_path):
    pytest.importorskip("coverage")
    target = tmp_path / "target.py"
    target.write_text("def f(flag):\n    if flag:\n        return 1\n    return 0\n")
    meter = CodeCoverage({"t/target.py": target}, {"t": ("t/",)})
    namespace = {}
    with meter.collect():
        exec(compile(target.read_text(), str(target), "exec"), namespace)
        namespace["f"](True)
    progress = meter.snapshot()
    assert set(progress["all"]) == {"statements", "covered_statements", "covered_arcs"}
    assert 0 < progress["all"]["covered_statements"] < progress["all"]["statements"]
    detail = meter.snapshot(detail=True)["scopes"]["all"]
    assert {key: detail[key] for key in progress["all"]} == progress["all"] and detail["branches"] == 2


def test_code_coverage_checkpoints_record_each_newly_covered_statement_and_branch_once(tmp_path):
    pytest.importorskip("coverage")
    target = tmp_path / "target.py"
    target.write_text("def f(flag):\n    if flag:\n        return 1\n    return 0\n")
    meter = CodeCoverage({"t/target.py": target}, {"t": ("t/",)})
    namespace = {}
    exec(compile(target.read_text(), str(target), "exec"), namespace)

    def merged(flag):
        with meter.collect():
            namespace["f"](flag)
        meter.merge(meter.executed())
        return meter.checkpoint()

    assert merged(True) == {"t/target.py": {"lines": [2, 3], "branches": [(2, 3)]}}
    assert merged(True) == {}
    assert merged(False) == {"t/target.py": {"lines": [4], "branches": [(2, 4)]}}


def test_coverage_scopes_select_collection_preload_denominator_and_feedback(tmp_path, monkeypatch):
    pytest.importorskip("coverage")
    from pathlib import Path
    from types import SimpleNamespace

    from agentsmith.coverage import python as code_coverage

    names = ("pkg/runtime.py", "pkg/unused.py", "pkg/evaluation.py")
    (tmp_path / "pkg").mkdir()
    for name in names:
        (tmp_path / name).write_text("def value():\n    return 7\n")
    monkeypatch.setattr(code_coverage, "distribution", lambda package: SimpleNamespace(
        files=[Path(name) for name in names], locate_file=lambda entry: tmp_path / entry))
    meter = CodeCoverage.installed(("package",), {"runtime": names[:2], "detail": (names[0],)})
    assert set(meter.files) == set(names[:2])
    assert set(meter.scopes["all"]) == set().union(*(set(v) for k, v in meter.scopes.items() if k != "all"))
    imported = []
    monkeypatch.setattr(code_coverage, "import_module", imported.append)
    meter.preload()
    assert set(imported) == {"pkg.runtime", "pkg.unused"}

    functions = {}
    for name in names:
        namespace = {}
        path = tmp_path / name
        exec(compile(path.read_text(), str(path), "exec"), namespace)
        functions[name] = namespace["value"]
    with meter.execution():
        assert functions[names[0]]() == functions[names[2]]() == 7
    arcs = meter.executed()
    assert set(arcs) == {MEASURED, str(tmp_path / names[0])}  # The measurement's own entry, and the file.
    meter.merge(arcs)
    snapshot = meter.snapshot(detail=True)
    assert set(snapshot["files"]) == set(names[:2])
    assert snapshot["files"][names[1]]["covered_statements"] == 0
    assert snapshot["scopes"]["all"]["statements"] == 4  # Includes the unexecuted target, not the excluded file.
    size = snapshot["scopes"]["all"]["covered_arcs"]
    assert size > 0
    with meter.execution():
        functions[names[0]]()  # Already covered; prevents the collector's empty-run warning.
        functions[names[2]]()
    meter.merge(meter.executed())
    assert meter.snapshot()["all"]["covered_arcs"] == size  # Out-of-scope execution adds no coverage.


def test_finding_signature_names_the_framework_at_fault_not_the_whole_run():
    from agentsmith.artifacts import signature
    from agentsmith.execution import Failure
    from agentsmith.oracles import Decision
    from agentsmith.runner import RunResult

    def result(adk_status, other):
        wrong = Observation("ok", outputs=[{"x": 1}])
        natives = {"langgraph": wrong, "adk": Observation(adk_status)}
        error = Failure("pkg.Error", "m", "", [("f.py", "inner", 3)])
        if adk_status == "unexpected_exception":
            natives["adk"].error = error
        decision = Decision("finding", [] if adk_status == "ok" else ["adk"] * (adk_status != "timeout"),
                            {"langgraph": other, "adk": "passed"})
        return RunResult(make_case(add()), {}, decision, natives=natives)

    same = signature(result("ok", "output_mismatch"))
    assert signature(result("timeout", "output_mismatch")) == same  # Unrelated framework status is ignored.
    assert signature(result("ok", "heap_mismatch")) != same  # A different failure kind is a different bug.
    assert signature(result("unexpected_exception", "output_mismatch")) != same


def test_signatures_tell_violations_apart_by_form_and_mismatches_by_where_they_depart():
    from agentsmith.artifacts import signature
    from agentsmith.execution import Failure
    case, reference = make_case(add()), Observation("ok", outputs=[{"x": 8, "flag": True}])

    def violating(message):
        native = Observation("schema_violation", error=Failure("agentsmith.contracts.SchemaViolation", message, "",
                                                               [("agentsmith/protocol.py", "end", 64)]))
        return signature(RunResult(case, {}, judge({"a": native}, reference), reference=reference, natives={"a": native}))

    def returning(output):
        native = Observation("ok", outputs=[output])
        return signature(RunResult(case, {}, judge({"a": native}, reference), reference=reference, natives={"a": native}))

    twice = violating("step runs reported complete more than once: ['ns/1f2e', 'ns/9a']")
    assert violating("step runs reported complete more than once: ['ns/77']") == twice  # Run identities differ.
    assert violating("the call returned 2 outputs, not one state") == violating("the call returned 0 outputs, not one state")
    assert violating("the call returned 2 outputs, not one state") != twice  # Another invariant.
    assert violating("r: input schema mismatch") != violating("r: update schema mismatch")
    assert returning({"x": 9, "flag": True}) == returning({"x": 3, "flag": True})  # Values differ, not where.
    assert returning({"x": 9, "flag": True}) != returning({"x": 8, "flag": False})


def test_a_crash_never_hides_a_mismatch_found_with_it(tmp_path):
    from agentsmith.fuzzing.campaign import Measurements
    case, measurements = make_case(add()), Measurements(tmp_path)
    reference = Observation("ok", outputs=[{"x": 8, "flag": True}])
    for x in (8, 9):  # A worker was lost each time; its repetition answered right, then wrong.
        natives = {"langgraph": Observation("ok", outputs=[{"x": x, "flag": True}], earlier=("lost",))}
        measurements.add(case.program, RunResult(case, {}, judge(natives, reference), reference=reference,
                                                 natives=natives))
    assert measurements.buckets() == {"finding_buckets": 1, "hang_buckets": 0, "crash_buckets": 1}
    assert len(list(tmp_path.glob("finding-*/*.json"))) == 2  # Both kept, the mismatch's evidence included.


def test_signatures_do_not_depend_on_backend_order():
    from agentsmith.artifacts import signature
    case, reference = make_case(add()), Observation("timeout")
    natives = {"b": Observation("ok", outputs=[{"x": 9}]), "a": Observation("ok", outputs=[{"x": 8}])}
    results = [RunResult(case, {}, judge(order, reference), reference=reference, natives=order)
               for order in (natives, dict(reversed(list(natives.items()))))]
    assert results[0].decision.framework_differential == results[1].decision.framework_differential
    assert signature(results[0]) == signature(results[1])


@pytest.mark.parametrize("kind", ["list", "dict"])
def test_cyclic_malformed_outputs_are_saved_as_evidence(tmp_path, kind):
    from agentsmith.artifacts import dumps, load, save_finding
    cycle = [] if kind == "list" else {}
    if kind == "list":
        cycle.append(cycle)
    else:
        cycle["self"] = cycle
    case, reference = make_case(add()), Observation("ok", outputs=[{"x": 8, "flag": True}])
    natives = {"native": Observation("schema_violation", outputs=[{"x": cycle, "flag": True}])}
    result = RunResult(case, {}, judge(natives, reference), reference=reference, natives=natives)
    _, path = save_finding(result, tmp_path)
    assert load(path) == case
    payload = json.loads(path.read_text())["natives"]["native"]["outputs"][0]["x"]
    marker = payload[0] if kind == "list" else payload["self"]
    assert marker == {"unserializable": f"builtins.{kind}", "repr": "<cycle>"}
    shared = [7]
    assert json.loads(dumps([shared, shared])) == [[7], [7]]  # Aliases are not cycles.


@pytest.mark.parametrize("timeout", [float("nan"), float("inf"), -float("inf"), 0, -1])
def test_invalid_timeouts_are_rejected_before_execution(timeout):
    from agentsmith.execution import budget
    from agentsmith.runner import Runner
    with pytest.raises(ValueError, match="positive and finite"):
        Runner({}, (), None, timeout=timeout)
    with pytest.raises(ValueError, match="positive and finite"):
        with budget(timeout):
            pytest.fail("invalid budget reached execution")


@pytest.mark.parametrize("command", ["run", "replay"])
def test_cli_rejects_nonfinite_timeouts_before_loading_backends(monkeypatch, command):
    from agentsmith import cli
    monkeypatch.setattr(cli, "select", lambda *args: pytest.fail("loaded backends for an invalid timeout"))
    for value in ("nan", "inf", "-inf"):
        args = [command, "microsoft", *(["absent.json"] if command == "replay" else ["--max-cases", "1"]),
                f"--timeout={value}"]
        with pytest.raises(SystemExit) as error:
            cli.main(args)
        assert error.value.code == 2


def test_random_campaign_stops_at_its_budget_and_records_time_based_progress(tmp_path):
    config = Campaign(max_nodes=5, max_seconds=1.5, interval=0)  # A suspect case would outlast the budget.
    summary = run_campaign(runner(), config, tmp_path)
    assert summary["final"]
    assert summary["cases"] > 0 and summary["duration_s"] < 30
    assert len(summary["progress"]) == summary["cases"] + 1  # A point per case, plus the final one.
    times = [point["elapsed_s"] for point in summary["progress"]]
    assert times == sorted(times) and "revision" in summary["environment"]  # None outside a repository.
    assert json.loads((tmp_path / "summary.json").read_text())["final"]


def test_random_cases_are_reproducible_from_their_seeds_and_respect_the_switches(tmp_path, monkeypatch):
    from agentsmith.fuzzing import campaign
    seen = []
    original = campaign.generate_program
    monkeypatch.setattr(campaign, "generate_program", lambda *a, **k: seen.append(k["swarmed"]) or original(*a, **k))
    cases = []
    original_run = runner().__class__.run
    monkeypatch.setattr(runner().__class__, "run", lambda self, case, *a, **k: cases.append(case) or original_run(self, case, *a, **k))
    config = Campaign(max_nodes=6, max_cases=4, swarm=False, start_seed=7)
    summary = run_campaign(runner(), config, tmp_path)
    assert summary["generation"]["attempted"] == 4 and seen and not any(seen)
    assert all(case.inputs.config.keys() == runner().options.keys() for case in cases)  # A row of the pairwise arrays.
    first = generate_program(REGISTRY, Random(7), 6, 1)
    assert cases and cases[0].program == first


def test_random_campaign_requires_a_budget(tmp_path):
    with pytest.raises(ValueError):
        run_campaign(runner(), Campaign(), tmp_path)


def test_rejected_generation_still_refreshes_progress(tmp_path, monkeypatch, capfd):
    from types import SimpleNamespace

    from agentsmith.contracts import Invalid
    from agentsmith.fuzzing import campaign

    closed = []
    checked = SimpleNamespace(ints=INT64, registry={}, options={}, meter=None, workers=None, backends=(),
                              timeout=1, hang_oracle=False, confirmation_share=1.0, stall_window=None, close=lambda: closed.append(True))
    clock, snapshots = [0.0], []
    monkeypatch.setattr(campaign, "monotonic", lambda: clock[0])

    def reject(*args, **kwargs):
        # A summary must be visible while generation continues, not only at campaign exit.
        summary_path = tmp_path / "summary.json"
        snapshots.append(json.loads(summary_path.read_text()) if summary_path.exists() else None)
        clock[0] += 2
        raise Invalid("synthetic rejected generation")

    monkeypatch.setattr(campaign, "generate_program", reject)
    # Dataclass clock defaults hold the original callable; set the initial time explicitly.
    original_init = campaign.Measurements.__post_init__
    def initialize(self):
        original_init(self)
        self.started = self.last_point = clock[0]
    monkeypatch.setattr(campaign.Measurements, "__post_init__", initialize)
    summary = run_campaign(checked, Campaign(max_cases=4, interval=1), tmp_path,
                           progress=lambda summary: f"{summary['generation']['rejected']} rejected")
    assert summary["generation"] == {"attempted": 4, "rejected": 4}
    # Each progress point is also said where standard error was, not in the campaign's record of the frameworks.
    assert capfd.readouterr().err.splitlines() == [f"{count} rejected" for count in (1, 2, 3, 4)]
    assert (tmp_path / "stderr.log").read_text() == ""
    assert snapshots[0] is None
    assert [snapshot["generation"]["rejected"] if snapshot else None for snapshot in snapshots[1:]] == [1, 2, 3]
    assert all(not snapshot["final"] for snapshot in snapshots[1:])
    assert len(summary["progress"]) == 5 and summary["final"]
    assert summary["cases"] == 0 and not summary["harness_errors"]
    assert closed == [True]


@pytest.mark.parametrize("interrupted", [False, True])
def test_campaign_closes_its_runner_even_if_the_final_report_fails(tmp_path, monkeypatch, interrupted):
    from types import SimpleNamespace

    from agentsmith.fuzzing import campaign

    events = []
    checked = SimpleNamespace(meter=SimpleNamespace(size=0), workers=object(), close=lambda: events.append("close"))

    def explore(runner, config, measurements, *args, **kwargs):
        measurements.attempted += 1
        if interrupted:
            raise KeyboardInterrupt

    def report(self, runner, config, *, force=False):
        assert force and self.stopped == interrupted
        events.append("report")
        raise OSError("disk full")

    monkeypatch.setattr(campaign, "explore", explore)
    monkeypatch.setattr(campaign.Measurements, "point", report)
    with pytest.raises(OSError, match="disk full"):
        campaign.run_campaign(checked, Campaign(max_cases=1), tmp_path)
    assert events == ["report", "close"]


@pytest.mark.parametrize("disk_full", [False, True])
def test_campaign_lifecycle_with_an_isolated_measured_fixture(tmp_path, monkeypatch, disk_full):
    from pathlib import Path

    from agentsmith.backends import reference
    from agentsmith.fuzzing import campaign
    from agentsmith.runner import Runner

    class Fixture(reference.ReferenceBackend):
        name, version, options = "fixture", "test", {}

        def effective(self, case):
            return {}

    meter = CodeCoverage({"agentsmith/backends/reference.py": Path(reference.__file__)},
                         {"fixture": ("agentsmith/backends/reference.py",)})
    checked = Runner({"add": REGISTRY["add"]}, (Fixture(),), reference.ReferenceBackend(), meter=meter)
    run = campaign.run_campaign

    def full(*args):
        raise OSError("disk full")

    try:
        if disk_full:
            monkeypatch.setattr(campaign, "write_json", full)
            with pytest.raises(OSError, match="disk full"):
                run(checked, Campaign(max_nodes=1, max_cases=4), tmp_path)
        else:
            summary = run(checked, Campaign(max_nodes=1, max_cases=4), tmp_path)
            assert summary["final"] and summary["cases"] == 4 and not summary["harness_errors"]
            assert summary["outcomes"]["verdict"] == {"passed": 4}
        assert checked.workers.process is None and not checked.workers.incidents
        assert meter.snapshot()["all"]["covered_arcs"] > 0
    finally:
        checked.close()


def test_campaign_recovers_after_a_transient_worker_start_failure(tmp_path, monkeypatch):
    from agentsmith import isolation
    from agentsmith.backends import reference
    from agentsmith.fuzzing import campaign
    from agentsmith.runner import Runner

    class Fixture(reference.ReferenceBackend):
        version, options = "test", {}

        def effective(self, case):
            return {}

    checked = Runner({"assign": REGISTRY["assign"]}, (Fixture(name="fixture"),), reference.ReferenceBackend())
    process_type = isolation.multiprocessing.get_context("fork").Process
    start, attempts = process_type.start, []

    def failed_once(process):
        attempts.append(True)
        if len(attempts) == 1:
            raise BlockingIOError("synthetic transient startup failure")
        return start(process)

    monkeypatch.setattr(process_type, "start", failed_once)
    try:
        summary = campaign.run_campaign(checked, Campaign(max_nodes=1, max_cases=3), tmp_path)
    finally:
        if checked.workers.channel is not None:
            checked.workers.channel.close()
    assert summary["generation"] == {"attempted": 3, "rejected": 0}
    assert summary["cases"] == 2 and summary["outcomes"]["verdict"] == {"passed": 2}
    assert len(summary["harness_errors"]) == 1
    assert "BlockingIOError: synthetic transient startup failure" in summary["harness_errors"][0]["error"]
    assert summary["executions"] == {"judged": 2, "performed": 2}
    assert len(attempts) == 2
    assert summary["final"] and not summary["worker_incidents"]
    assert checked.workers.process is checked.workers.channel is None


def test_a_framework_error_wrapping_the_budget_expiry_is_a_timeout():
    from agentsmith.execution import BudgetExceeded, expired
    try:
        try:
            raise BudgetExceeded()
        except BudgetExceeded as expiry:
            raise RuntimeError("framework wrapper") from expiry
    except RuntimeError as wrapped:
        assert isinstance(expired(wrapped), BudgetExceeded)
    assert expired(RuntimeError("plain")) is None


def test_search_commands_require_a_positive_budget():
    from agentsmith.cli import main
    for argv in (["run", "langgraph"], ["run", "langgraph", "--max-cases", "0"]):
        with pytest.raises(SystemExit):
            main(argv)


def test_replay_reports_the_saved_artifact_path(tmp_path, capsys):
    from agentsmith.cli import main
    assert main(["--corpus", str(tmp_path), "replay", "langgraph", "tests/scenarios/langgraph-9202.json"]) == 1
    artifact = json.loads(capsys.readouterr().out)["artifact"]
    assert artifact.startswith(str(tmp_path)) and artifact.endswith(".json")


def test_a_swallowed_budget_expiry_fires_again():
    from agentsmith.execution import BudgetExceeded, budget
    swallowed = 0
    with pytest.raises(BudgetExceeded):
        with budget(0.05):
            while True:
                try:
                    while True:
                        pass
                except BudgetExceeded:  # As a finalizer or a framework catching BaseException would.
                    swallowed += 1
                    if swallowed == 3:
                        raise
    assert swallowed == 3


def test_waiting_without_cpu_progress_is_a_stall_but_slow_work_is_a_timeout():
    import threading
    from time import monotonic

    from agentsmith.execution import BudgetExceeded, Stalled, budget
    started = monotonic()
    with pytest.raises(Stalled):
        with budget(4):
            threading.Event().wait()  # Every thread waits, as in a deadlock.
    assert monotonic() - started < 3  # Detected after half the budget, not at its end.
    with pytest.raises(BudgetExceeded) as expiry:
        with budget(1):
            while True:
                pass
    assert not isinstance(expiry.value, Stalled)


def test_an_expiry_swallowed_until_the_body_returns_is_still_raised():
    from agentsmith.execution import BudgetExceeded, budget
    with pytest.raises(BudgetExceeded):
        with budget(0.05):
            try:
                while True:
                    pass
            except BudgetExceeded:
                pass  # Returns normally before the next tick.


def test_a_budget_never_leaves_its_alarm_at_the_default_action():
    import signal

    from agentsmith.execution import budget
    previous = signal.signal(signal.SIGALRM, signal.SIG_DFL)
    try:
        with budget(1):
            outer = signal.getsignal(signal.SIGALRM)
            with budget(1):
                pass
            assert signal.getsignal(signal.SIGALRM) is outer  # A nesting budget's handler is restored.
        # A tick another thread takes after the budget ended must find the alarm ignored, not ending the process.
        assert signal.getsignal(signal.SIGALRM) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGALRM, previous)


def test_findings_sharing_a_signature_keep_each_distinct_scenario(tmp_path):
    from test_contracts import add, make_case

    from agentsmith.artifacts import save_finding
    from agentsmith.backends.langgraph import LangGraphBackend
    from agentsmith.backends.langgraph.actions import ACTIONS
    from agentsmith.backends.reference import ReferenceBackend
    from agentsmith.runner import Runner

    # A wrong update without an exception: every such mismatch shares one coarse signature.
    actions = {**ACTIONS, "add": lambda n: lambda state, runtime: {n.params["field"]: -state[n.params["field"]]}}
    broken = Runner(REGISTRY, (LangGraphBackend(actions=actions),), ReferenceBackend(), 30)
    first, second = (broken.run(make_case(add(delta))) for delta in (1, 5))
    saved = [save_finding(result, tmp_path) for result in (first, second, first)]
    assert saved[0][0] == saved[1][0] and saved[0][1] != saved[1][1]  # One class, two scenarios.
    assert saved[2] == saved[0]  # The same scenario is kept once.
    # Every distinct scenario is kept, however many the class meets.
    for x in range(40):
        save_finding(broken.run(make_case(add(1), inputs={"x": 100 + x, "flag": True})), tmp_path)
    folder = saved[0][1].parent
    kept = {item.name for item in folder.glob("*.json")}
    assert len(kept) == 42 and (folder / "seen").read_text().split() == ["43", saved[0][1].name]
    for x in range(40):
        save_finding(broken.run(make_case(add(1), inputs={"x": 100 + x, "flag": True})), tmp_path)
    assert {item.name for item in folder.glob("*.json")} == kept  # One met again is stored once,
    assert (folder / "seen").read_text().split()[0] == "83"  # and counted again.


def test_condensed_reports_keep_the_first_and_a_seeded_draw_of_each_signature(tmp_path):
    from agentsmith.artifacts import condense
    corpus = tmp_path / "campaign"
    for signature, count in (("a", 1), ("b", 6)):
        folder = corpus / f"finding-{signature}"
        folder.mkdir(parents=True)
        for index in range(count):
            (folder / f"t{index}.json").write_text(json.dumps({"verdict": "finding"}))
        (folder / "seen").write_text(f"{count + 2} t{count - 1}.json")  # The first met need not sort first.
    rows = condense(corpus, 7)
    assert [(row["signature"], row["pick"]) for row in rows] == [
        ("a", "earliest"), ("b", "earliest"), ("b", "random"), ("b", "random")]
    assert rows[1]["test"] == "finding-b/t5.json" and len({row["test"] for row in rows}) == 4
    assert condense(corpus, 7) == rows and len((corpus / "condensed.tsv").read_text().splitlines()) == 5
    assert [row["pick"] for row in condense(corpus, 7, keep=1)] == ["earliest", "earliest"]


def test_a_cyclic_exception_chain_is_still_normalized():
    from agentsmith.execution import BudgetExceeded, expired
    looped = RuntimeError("its own cause")
    looped.__cause__ = looped
    assert expired(looped) is None
    inner = RuntimeError("inner")
    outer = RuntimeError("outer")
    inner.__context__, outer.__cause__ = outer, inner
    assert expired(outer) is None
    timed = BudgetExceeded()
    group = BaseExceptionGroup("group", [RuntimeError("other"), timed])
    group.__cause__ = group
    assert expired(group) is timed


def test_pairwise_option_sampling_meets_every_two_values_in_few_rows():
    from itertools import combinations

    from agentsmith.fuzzing.campaign import options_for, pairwise
    options = {"a": (1, 2, 3), "b": (False, True), "c": ("x", "y", "z"), "d": (None, 4)}
    rows = pairwise(tuple(options.items()))
    assert len(rows) < 3 * 2 * 3 * 2
    assert all(any(row[a] == x and row[b] == y for row in rows)
               for a, b in combinations(options, 2) for x in options[a] for y in options[b])
    assert [options_for(options, index) for index in range(len(rows))] == list(rows)
    later = pairwise(tuple(options.items()), 1)  # The next cycle: another array, covering every pair again.
    assert [options_for(options, len(rows) + index) for index in range(len(later))] == list(later)
    assert later != rows and all(any(row[a] == x and row[b] == y for row in later)
                                 for a, b in combinations(options, 2) for x in options[a] for y in options[b])


def test_frameworks_that_differ_where_the_reference_stalled_are_a_classified_finding(tmp_path):
    from agentsmith.artifacts import signature
    stalled, case = Observation("stalled", earlier=("stalled",)), make_case(add())

    def result(**natives):
        return RunResult(case, {}, judge(natives, stalled), reference=stalled, natives=natives)
    same = {"a": Observation("ok", outputs=[{"x": 1}]), "b": Observation("ok", outputs=[{"x": 1}])}
    assert judge(same, stalled).verdict == "inconclusive"
    outputs = result(a=Observation("ok", outputs=[{"x": 1}]), b=Observation("ok", outputs=[{"x": 2}]))
    heaps = result(a=Observation("ok", heap={("s", "k"): 1}), b=Observation("ok", heap={("s", "k"): 2}))
    assert outputs.decision.verdict == heaps.decision.verdict == "finding"
    assert signature(outputs) != signature(heaps)


@pytest.mark.parametrize("stop", ["INT", "TERM"])
def test_a_campaign_started_in_the_background_stops_on_a_signal_with_its_final_summary(tmp_path, stop):
    """A non-interactive shell starts background jobs with SIGINT ignored."""
    import os
    import signal
    import subprocess
    import sys
    import time
    corpus = tmp_path / "campaign"
    command = (f"nohup {sys.executable} -m agentsmith.cli --corpus {corpus} run langgraph --max-seconds 600 "
               f"--interval 1 > {tmp_path / 'out.json'} 2> {tmp_path / 'err'} < /dev/null & echo $!")
    pid = int(subprocess.run(["sh", "-c", command], capture_output=True, text=True, check=True).stdout)
    deadline = time.monotonic() + 120
    while not (corpus / "summary.json").exists() and time.monotonic() < deadline:
        time.sleep(0.5)
    os.kill(pid, getattr(signal, f"SIG{stop}"))
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.5)
    else:
        os.kill(pid, signal.SIGKILL)
        raise AssertionError("the campaign ignored the signal")
    summary = json.loads((corpus / "summary.json").read_text())
    assert summary["final"] and summary["stopped"] and summary["cases"] > 0


def test_harness_errors_make_the_exit_code_distinct_from_findings():
    from agentsmith.cli import exit_code
    summary = {"harness_errors": [], "outcomes": {"verdict": {"passed": 3}}}
    assert exit_code(summary) == 0
    assert exit_code({**summary, "outcomes": {"verdict": {"passed": 2, "finding": 1}}}) == 1
    assert exit_code({**summary, "harness_errors": [{"attempt": 0}], "outcomes": {"verdict": {}}}) == 3


def test_a_finding_with_values_json_cannot_hold_is_saved_readably(tmp_path):
    from agentsmith.artifacts import load, save_finding
    case, reference = make_case(add()), Observation("ok", outputs=[{"x": 8, "flag": True}])
    natives = {"langgraph": Observation("schema_violation", outputs=[{"x": b"8", "flag": True, "y": {("a", "b"): 1, 2: 3}}])}
    digest, path = save_finding(RunResult(case, {}, judge(natives, reference), reference=reference, natives=natives),
                                tmp_path)
    assert load(path) == case
    assert json.loads(path.read_text())["natives"]["langgraph"]["outputs"][0]["x"] == {
        "unserializable": "builtins.bytes", "repr": "b'8'"}
    assert json.loads(path.read_text())["natives"]["langgraph"]["outputs"][0]["y"] == {"('a', 'b')": 1, "2": 3}


def test_a_framework_exception_never_hides_a_finding_in_another_framework():
    from agentsmith.execution import Failure
    from agentsmith.oracles import judge
    reference = Observation("ok", outputs=[{"x": 8, "flag": True}])
    own = Observation("unexpected_exception", error=Failure("builtins.RuntimeError", "", "", []))
    wrong = {"a": own, "b": Observation("ok", outputs=[{"x": 9, "flag": True}])}
    right = {"a": own, "b": Observation("ok", outputs=[{"x": 8, "flag": True}])}
    assert (judge(wrong, reference).verdict, judge(wrong, reference).crashes) == ("finding", ["a"])
    assert judge(right, reference).verdict == "crash"


def test_reports_print_whatever_keys_a_framework_returned():
    from agentsmith.artifacts import dumps
    assert json.loads(dumps({"x": {("a", "b"): 1, 2: 3}})) == {"x": {"('a', 'b')": 1, "2": 3}}


def test_composites_without_effect_are_drawn_less_often():
    from agentsmith.generation import sample_inputs
    from agentsmith.ir import Case
    from agentsmith.ir import OpSpec
    inert = {name: replace(spec, effective=OpSpec.effective) for name, spec in REGISTRY.items()}

    def share(registry):  # Of the drawn recoveries, retries and loops, those whose body can affect them.
        effective = total = 0
        for seed in range(400):
            rng = Random(seed)
            program = generate_program(registry, rng, 10, swarmed=True)
            case = Case(program, sample_inputs(program, registry, rng, 5))
            contracts = analyze(case, REGISTRY).node_contracts
            for item in program.root.walk():
                if item.op in ("recover", "retry", "loop"):
                    total += 1
                    effective += REGISTRY[item.op].effective(None, item, (contracts[item.children[0].uid],))
        return effective / total
    assert share(REGISTRY) > share(inert) + 0.05


def test_a_campaign_resumed_at_a_later_attempt_draws_the_same_cases(tmp_path, monkeypatch):
    """A replay from attempt a draws attempt a's decisions and options, as the whole campaign does."""
    from types import SimpleNamespace

    from agentsmith.contracts import Invalid
    from agentsmith.fuzzing import campaign

    def drawn(directory, **budget):
        draws = []

        def draw(runner, config, rng, index):
            draws.append((index, rng.getrandbits(64)))
            raise Invalid("recorded")
        monkeypatch.setattr(campaign, "draw_case", draw)
        checked = SimpleNamespace(ints=INT64, registry={}, options={}, meter=None, workers=None, backends=(), timeout=1,
                                  hang_oracle=False, confirmation_share=1.0, stall_window=None, close=lambda: None)
        summary = run_campaign(checked, Campaign(start_seed=40, **budget), directory)
        return draws, summary["progress"][-1]["attempted"]

    whole, attempted = drawn(tmp_path / "whole", max_cases=6)
    assert attempted == 6
    assert drawn(tmp_path / "part", first_attempt=3, max_cases=3) == (whole[3:], 6)
    options = {"a": (1, 2, 3), "b": (True, False), "c": ("x", "y", "z")}
    campaign.CURSORS.clear()
    rows = [campaign.options_for(options, index) for index in range(60)]
    campaign.CURSORS.clear()
    assert [campaign.options_for(options, index) for index in range(40, 60)] == rows[40:]
