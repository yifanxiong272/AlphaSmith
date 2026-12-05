"""Native executions in disposable workers: the same verdicts, and suspects confirmed in a fresh process."""

import os
import sys
import tempfile
import threading
from dataclasses import replace
from pathlib import Path

import pytest
from test_contracts import add, make_case
from test_options import SCENARIOS

from agentsmith import isolation
from agentsmith.artifacts import load, save_finding, signature
from agentsmith.backends.catalog import select
from agentsmith.backends.langgraph import LangGraphBackend
from agentsmith.backends.langgraph.actions import ACTIONS
from agentsmith.backends.reference import ReferenceBackend
from agentsmith.generation import generate
from agentsmith.runner import Runner
from agentsmith.specs.core import REGISTRY


def runner(*backends, timeout=10):
    backends = backends or select(("langgraph", "microsoft"), REGISTRY)[0]
    registry = select(tuple({"langgraph": "langgraph", "microsoft-agent-framework": "microsoft"}[b.name]
                            for b in backends), REGISTRY)[1]
    return Runner(registry, backends, ReferenceBackend(), timeout, isolated=True)


@pytest.mark.requires("microsoft")
def test_isolated_executions_reach_the_same_verdicts():
    isolated = runner()
    inline = replace(isolated, isolated=False)
    for seed in range(12):
        case = generate(isolated.registry, seed, 10, 4)
        assert isolated.run(case).decision == inline.run(case).decision
    assert threading.active_count() == 1  # The checking process ran no framework code.


def test_a_suspect_that_finishes_when_confirmed_is_judged_on_the_confirming_run(tmp_path):
    flag = tmp_path / "first-attempt"

    def stalls_once(node):
        def action(state, runtime):
            if not flag.exists():
                flag.touch()
                threading.Event().wait()  # Waits forever in the first worker only.
            return {node.params["field"]: state[node.params["field"]] + node.params["delta"]}
        return action
    result = runner(LangGraphBackend(actions={**ACTIONS, "add": stalls_once})).run(make_case(add()))
    assert result.decision.verdict == "passed"
    assert result.natives["langgraph"].earlier == ("stalled",) and result.natives["langgraph"].status == "ok"


def test_a_stall_repeated_in_a_fresh_worker_is_a_hang_kept_apart_from_findings(monkeypatch, tmp_path):
    monkeypatch.setattr(isolation, "CONFIRMATION", 10.0)
    result = runner(LangGraphBackend()).run(load(SCENARIOS / "langgraph-9280.json"))  # Deadlocks every time.
    observation = result.natives["langgraph"]
    assert (observation.earlier, observation.status) == (("stalled",), "stalled")
    assert result.decision.verdict == "hang" and result.decision.hangs == ["langgraph"]
    assert not result.decision.contract_violations  # Repeatable, yet not proof that it never ends.
    assert save_finding(result, tmp_path)[1] is not None
    assert threading.active_count() == 1


def test_a_hang_signature_tells_where_the_execution_waited(monkeypatch):
    monkeypatch.setattr(isolation, "CONFIRMATION", 10.0)
    deadlocked = runner(LangGraphBackend()).run(load(SCENARIOS / "langgraph-9280.json"))
    waiting = {**ACTIONS, "add": lambda node: lambda state, runtime: threading.Event().wait()}
    blocked = runner(LangGraphBackend(actions=waiting)).run(make_case(add()))
    assert deadlocked.decision.verdict == blocked.decision.verdict == "hang"
    # A task waits on its child task, which waits for a slot.
    assert ("agentsmith/backends/langgraph/functional.py", "_resolve") in deadlocked.natives["langgraph"].waits
    assert ("agentsmith/backends/langgraph/functional.py", "_resolve") not in blocked.natives["langgraph"].waits
    assert signature(deadlocked) != signature(blocked)


def test_a_task_waits_where_its_innermost_coroutine_awaits():
    import asyncio
    import sys

    from agentsmith.execution import waiting
    steps = {}  # A framework's coroutines, as if installed.
    exec(compile("async def outer(wait):\n    await inner(wait)\n\nasync def inner(wait):\n    await wait\n\n"
                 "async def produce(wait):\n    await wait\n    yield 1\n\n"
                 "async def consume(wait):\n    await anext(produce(wait), None)\n",  # As stream drivers do.
                 "/env/site-packages/framework/steps.py", "exec"), steps)

    async def main():
        tasks = [asyncio.ensure_future(steps[name](asyncio.Event().wait())) for name in ("outer", "consume")]
        await asyncio.sleep(0)
        waits = waiting(sys._getframe())
        for task in tasks:
            task.cancel()
        return waits
    waits = asyncio.run(main())
    assert {("framework/steps.py", "inner"), ("framework/steps.py", "produce")} <= set(waits)
    assert not {("framework/steps.py", "outer"), ("framework/steps.py", "consume")} & set(waits)


def test_a_worker_killed_by_the_framework_is_a_saved_crash_and_is_replaced(tmp_path):
    crashing = {**ACTIONS, "add": lambda node: lambda state, runtime: os._exit(3)}
    checked = runner(LangGraphBackend(actions=crashing))
    result = checked.run(make_case(add()))
    observation = result.natives["langgraph"]
    assert observation.status == "unexpected_exception" and "code 3" in observation.error.message
    assert result.decision.verdict == "crash" and result.decision.crashes == ["langgraph"]
    digest, path = save_finding(result, tmp_path)  # Evidence without any Python frame.
    assert load(path) == result.case
    assert checked.run(make_case(add(), flag=False)).natives["langgraph"].status == "unexpected_exception"
    # Every worker died serving its first request: none had answered one.
    assert [incident["after"] for incident in checked.workers.incidents] == [None] * 4


def test_a_worker_lost_between_requests_is_charged_to_the_request_it_served(tmp_path):
    flag = tmp_path / "armed"

    def exits_later(node):
        def action(state, runtime):
            if not flag.exists():
                flag.touch()  # Leave work behind that kills the worker after this execution answers.
                threading.Timer(0.2, os._exit, (7,)).start()
            return {node.params["field"]: state[node.params["field"]] + node.params["delta"]}
        return action
    checked = runner(LangGraphBackend(actions={**ACTIONS, "add": exits_later}))
    first = checked.run(make_case(add()))
    import time
    time.sleep(1)  # The worker is gone before the next request.
    second = checked.run(make_case(add(5)))
    assert first.decision.verdict == second.decision.verdict == "passed"
    [incident] = checked.workers.incidents
    assert incident["exit_code"] == 7  # Replayable, with the backend that ran it:
    assert incident["after"] == {"backend": "langgraph", "case": make_case(add()).to_dict()}
    assert incident["during"] is None


def test_invalid_inputs_run_no_framework_and_add_no_coverage():
    from test_contracts import node

    from agentsmith.coverage import meter as measuring
    meter = measuring(("langgraph",), "statements")
    double = {"params": {"p0": "int"}, "defaults": {}, "body": {"op": "add", "args": [{"var": "p0"}, {"var": "p0"}]}}
    tree = node("invoke", {"call": {"tool": double, "args": {"p0": {"var": "x"}}, "dst": "x"}})
    checked = replace(runner(LangGraphBackend()), meter=meter)
    before = meter.snapshot()["all"]["covered_arcs"]
    result = checked.run(make_case(tree, inputs={"x": 2**62, "flag": False}))  # Doubling leaves 64 bits.
    assert result.decision.verdict == "invalid" and not result.natives
    assert checked.workers.executions == 0 and meter.snapshot()["all"]["covered_arcs"] == before


def test_a_worker_exits_once_its_parent_end_is_closed():
    workers = isolation.Workers((LangGraphBackend(),))
    workers.start()
    process = workers.process
    workers.channel.close()  # As when the checking process exits without stopping it.
    process.join(5)
    assert not process.is_alive()


def test_a_worker_does_not_keep_another_workers_owner_connection_open():
    first, second = isolation.Workers(()), isolation.Workers(())
    try:
        first.start()
        second.start()
        first.channel.close()
        first.process.join(5)
        assert not first.process.is_alive()
        assert second.process.is_alive()
    finally:
        first.stop()
        second.stop()


@pytest.mark.parametrize("stage", ("construct", "start", "after_start"))
@pytest.mark.parametrize("error_type", (OSError, KeyboardInterrupt))
def test_failed_worker_start_releases_resources_and_can_be_retried(monkeypatch, stage, error_type):
    context = isolation.multiprocessing.get_context("fork")
    process_type, socketpair = context.Process, isolation.socket.socketpair
    start = process_type.start
    workers, channels, processes = isolation.Workers(()), [], []
    error = error_type("synthetic startup failure")

    def tracked_pair():
        pair = socketpair()
        channels.extend(pair)
        return pair

    def construct(*args, **kwargs):
        if stage == "construct":
            raise error
        process = process_type(*args, **kwargs)
        processes.append(process)
        return process

    def failed_start(process):
        if stage == "after_start":
            start(process)
        raise error

    try:
        with monkeypatch.context() as patch:
            patch.setattr(isolation.socket, "socketpair", tracked_pair)
            patch.setattr(context, "Process", construct)
            patch.setattr(process_type, "start", failed_start)
            with pytest.raises(error_type) as caught:
                workers.start()
        assert caught.value is error
        assert workers.process is workers.channel is workers.previous is None
        assert all(channel.fileno() == -1 for channel in channels)
        assert all(not process.is_alive() for process in processes)
        workers.stop()  # Cleanup is safe even after rollback, and safe twice.
        workers.stop()
        workers.start()
        processes.append(workers.process)
        channels.append(workers.channel)
        assert workers.process.is_alive()
        workers.stop()
        assert not processes[-1].is_alive() and channels[-1].fileno() == -1
    finally:
        # Also clean up when testing the unfixed implementation's failed assertions.
        for process in processes:
            if process.pid is not None:
                if process.is_alive():
                    process.kill()
                process.join(5)
        for channel in channels:
            channel.close()


def test_measured_executions_start_fresh_and_capture_threaded_payloads():
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    from agentsmith.analysis import analyze
    from agentsmith.coverage.python import CodeCoverage

    def payload(flag):
        if flag:
            return 8
        return 6

    class Executor:
        name = "fixture"
        pool = None

        def execute(self, case, analysis, context):
            if self.pool is None:
                self.pool = ThreadPoolExecutor(max_workers=1)
            state, = case.inputs.calls
            assert self.pool.submit(lambda: True).result()  # Same pool reused inside this execution.
            return [{**state, "x": self.pool.submit(payload, state["flag"]).result()}]

    source = str(Path(__file__).resolve())
    meter = CodeCoverage({"fixture.py": Path(source)}, {"fixture": ("fixture.py",)})
    workers, runs = isolation.Workers((Executor(),), meter), []
    try:
        for flag in (True, False, True):
            case = make_case(add(), flag=flag)
            observation, arcs = workers.observe("fixture", case, analyze(case, REGISTRY), 10)
            assert observation.status == "ok"
            assert workers.process is None
            first = payload.__code__.co_firstlineno
            runs.append({arc for arc in arcs[source] if all(first <= abs(line) <= first + 3 for line in arc)})
        assert runs[0] and runs[1] and runs[0] == runs[2] and runs[1] != runs[0]
        assert not workers.incidents
    finally:
        workers.stop()


def test_measured_executions_cannot_inherit_background_coverage():
    from pathlib import Path

    from agentsmith.analysis import analyze
    from agentsmith import processes
    from agentsmith.coverage import MEASURED
    from agentsmith.coverage.python import CodeCoverage

    def delayed():
        threading.Event().wait(0.1)
        processes.owned(["true"])

    def read_heap():
        processes.owned(["true"])  # Outside measurement.
        return {}

    class Executor:
        name = "fixture"

        def execute(self, case, analysis, context):
            state, = case.inputs.calls
            if state["flag"]:
                threading.Thread(target=delayed).start()
            else:
                threading.Event().wait(0.3)
            context.read_heap = read_heap
            return [dict(state)]

    meter = CodeCoverage({"agentsmith/processes.py": Path(processes.__file__)},
                         {"fixture": ("agentsmith/processes.py",)})
    workers = isolation.Workers((Executor(),), meter)
    try:
        for flag in (True, False):
            case = make_case(add(), flag=flag)
            observation, arcs = workers.observe("fixture", case, analyze(case, REGISTRY), 10)
            assert observation.status == "ok" and arcs == {MEASURED: {True}}  # Measured, and covering nothing.
            assert workers.process is None
    finally:
        workers.stop()


def test_a_crash_the_repetition_does_not_repeat_is_kept_as_a_crash_candidate(tmp_path):
    flag = tmp_path / "crashed"

    def crashes_once(node):
        def action(state, runtime):
            if not flag.exists():
                flag.touch()
                os._exit(7)  # In a fresh worker: nothing earlier can be blamed.
            return {node.params["field"]: state[node.params["field"]] + node.params["delta"]}
        return action
    checked = runner(LangGraphBackend(actions={**ACTIONS, "add": crashes_once}))
    result = checked.run(make_case(add()))
    assert result.natives["langgraph"].earlier == ("lost",) and result.natives["langgraph"].status == "ok"
    assert result.decision.verdict == "crash" and result.decision.crashes == ["langgraph"]
    assert load(save_finding(result, tmp_path)[1]) == result.case  # Saved, replayable evidence.
    [incident] = checked.workers.incidents
    assert incident == {"after": None, "during": {"backend": "langgraph", "case": result.case.to_dict()},
                        "exit_code": 7}


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux enforces a limit on a process's data")
def test_an_execution_that_needs_more_memory_than_a_worker_may_hold_is_a_saved_crash(monkeypatch, tmp_path):
    monkeypatch.setattr(isolation, "MEMORY", 2 << 30)
    hungry = {**ACTIONS, "add": lambda node: lambda state, runtime: {"x": len(bytearray(4 << 30))}}
    result = runner(LangGraphBackend(actions=hungry)).run(make_case(add()))
    assert result.natives["langgraph"].error.exception == "builtins.MemoryError"
    assert result.decision.verdict == "crash" and load(save_finding(result, tmp_path)[1]) == result.case


def test_a_workers_temporary_files_go_once_the_worker_is_gone(tmp_path):
    record = tmp_path / "written"

    def writes(node):
        def action(state, runtime):
            if not record.exists():  # An abandoned execution's database, say.
                record.write_text(tempfile.mkdtemp())
            return {node.params["field"]: state[node.params["field"]] + node.params["delta"]}
        return action
    checked = runner(LangGraphBackend(actions={**ACTIONS, "add": writes}))
    assert checked.run(make_case(add())).decision.verdict == "passed"
    written = Path(record.read_text())
    assert written.parent.name.startswith("agentsmith-worker-") and written.exists()
    checked.close()
    assert not written.parent.exists()


def test_cleaning_up_a_worker_is_bounded_even_if_it_still_runs(monkeypatch):
    import time
    monkeypatch.setattr(isolation, "EXIT_GRACE", 0.5)
    workers = isolation.Workers((LangGraphBackend(),))
    workers.start()
    process, started = workers.process, time.monotonic()
    workers.discard()  # It is alive and waiting for input: the bounded wait ends in a kill.
    assert time.monotonic() - started < 3 and not process.is_alive()


def test_a_crash_while_confirming_a_suspect_is_kept_beside_the_suspect(tmp_path):
    attempts = tmp_path / "attempts"

    def stalls_then_crashes(node):
        def action(state, runtime):
            with attempts.open("a") as log:
                log.write(".")
            count = len(attempts.read_text())
            if count == 1:
                threading.Event().wait()  # The first attempt stalls,
            if count == 2:
                os._exit(7)  # and the confirming attempt's worker dies; its repetition passes.
            return {node.params["field"]: state[node.params["field"]] + node.params["delta"]}
        return action
    checked = runner(LangGraphBackend(actions={**ACTIONS, "add": stalls_then_crashes}))
    result = checked.run(make_case(add()))
    assert result.natives["langgraph"].earlier == ("stalled", "lost") and result.natives["langgraph"].status == "ok"
    assert result.decision.verdict == "crash" and result.decision.crashes == ["langgraph"]
    [incident] = checked.workers.incidents
    assert incident["after"] is None  # The confirming worker is new: the stalled one was discarded.


def test_an_answer_that_stops_midway_ends_at_the_attempt_deadline(monkeypatch):
    import time

    def answers_partly(channel, parents, backends, meter, scratch, owner):
        for parent in parents:
            parent.close()
        isolation.receive(channel)
        channel.sendall((1 << 20).to_bytes(8, "big") + b"partial")  # A frame that never completes.
        threading.Event().wait()
    monkeypatch.setattr(isolation, "serve", answers_partly)
    monkeypatch.setattr(isolation, "MARGIN", 0.5)
    workers = isolation.Workers((LangGraphBackend(),))
    started = time.monotonic()
    observation, _ = workers.attempt("langgraph", make_case(add()), None, 0.5)
    assert observation.status == "timeout" and time.monotonic() - started < 5
    assert workers.process is None  # A worker that did not answer in time is discarded.


def test_a_passed_deadline_is_never_extended_by_arriving_data():
    import socket
    from time import monotonic
    reader, writer = socket.socketpair()
    isolation.send(writer, "an answer already waiting")
    with pytest.raises(TimeoutError):
        isolation.receive(reader, monotonic())
    with pytest.raises(TimeoutError):
        isolation.send(writer, "a request", monotonic())


def test_without_the_hang_oracle_a_stall_stays_inconclusive_and_is_not_repeated(monkeypatch):
    unconfirmed = replace(runner(LangGraphBackend()), hang_oracle=False)
    result = unconfirmed.run(load(SCENARIOS / "langgraph-9280.json"))  # Deadlocks every time.
    observation = result.natives["langgraph"]
    assert (observation.status, observation.earlier) == ("stalled", ()) and result.decision.verdict == "inconclusive"
    assert unconfirmed.workers.executions == 1


def test_a_stall_waiting_where_confirmed_hangs_waited_is_not_repeated(monkeypatch):
    monkeypatch.setattr(isolation, "CONFIRMATION", 10.0)
    monkeypatch.setattr(isolation, "RECURRING", 1)
    checked, case = runner(LangGraphBackend()), load(SCENARIOS / "langgraph-9280.json")  # Deadlocks every time.
    assert checked.run(case).decision.verdict == "hang" and checked.workers.executions == 2
    result = checked.run(case)
    observation = result.natives["langgraph"]
    assert (observation.status, observation.earlier) == ("stalled", ()) and result.decision.verdict == "inconclusive"
    assert checked.workers.executions == 3 and checked.workers.recurring == 1


def test_a_worker_ends_on_sigterm_despite_the_campaigns_handler_and_a_blocked_thread():
    import signal

    def stopping(signum, frame):
        raise KeyboardInterrupt

    def blocks(node):
        def action(state, runtime):
            threading.Thread(target=threading.Event().wait).start()  # Non-daemon: interpreter exit waits on it.
            return {node.params["field"]: state[node.params["field"]] + node.params["delta"]}
        return action
    previous = signal.signal(signal.SIGTERM, stopping)  # As the CLI installs it before workers fork.
    try:
        workers = isolation.Workers((LangGraphBackend(actions={**ACTIONS, "add": blocks}),))
        case = make_case(add())
        from agentsmith.analysis import analyze
        from agentsmith.specs.core import REGISTRY as CORE
        observation, _ = workers.observe("langgraph", case, analyze(case, CORE), 10)
        assert observation.status == "ok"
        process = workers.process
        os.kill(process.pid, signal.SIGTERM)
        process.join(5)
        assert not process.is_alive()
        workers.stop()
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_a_campaign_ends_its_worker_when_it_ends(tmp_path):
    from agentsmith.fuzzing.campaign import Campaign, run_campaign
    checked = runner(LangGraphBackend())
    run_campaign(checked, Campaign(max_nodes=4, max_cases=2), tmp_path / "campaign")
    assert checked.workers.process is None


@pytest.mark.parametrize("measured", (False, True))
def test_a_defect_of_agentsmith_in_a_worker_is_a_harness_error_not_a_crash(measured):
    from pathlib import Path

    from agentsmith.analysis import analyze
    from agentsmith.coverage.python import CodeCoverage

    class Executor:
        name = "fixture"

        def execute(self, case, analysis, context):
            state, = case.inputs.calls
            if state["flag"]:
                context.read_heap = lambda: 5  # Observing a non-mapping fails outside executor code.
            return [dict(state)]

    meter = CodeCoverage({"fixture.py": Path(__file__)}, {"fixture": ("fixture.py",)}) if measured else None
    workers = isolation.Workers((Executor(),), meter)
    try:
        case = make_case(add())
        with pytest.raises(isolation.HarnessFault, match="TypeError"):
            workers.observe("fixture", case, analyze(case, REGISTRY), 10)
        assert workers.process is None and not workers.incidents
        case = make_case(add(), flag=False)
        for _ in range(2):
            previous = workers.process
            observation, _ = workers.observe("fixture", case, analyze(case, REGISTRY), 10)
            assert observation.status == "ok"
            if measured:
                assert workers.process is None
            else:
                assert workers.process.is_alive()
                if previous is not None:
                    assert workers.process is previous
    finally:
        workers.stop()


def test_confirmations_take_at_most_their_share_of_the_time(monkeypatch):
    monkeypatch.setattr(isolation, "CONFIRMATION", 10.0)
    bounded = replace(runner(LangGraphBackend()), confirmation_share=0.1)
    case = load(SCENARIOS / "langgraph-9280.json")  # Deadlocks every time.
    assert bounded.run(case).decision.verdict == "hang"  # Nothing confirmed yet: this one is.
    later = bounded.run(case)  # Confirming took most of the time so far: this one stays a suspect.
    assert (later.natives["langgraph"].earlier, later.decision.verdict) == ((), "inconclusive")
    assert bounded.workers.unconfirmed == 1 and bounded.workers.executions == 3


def test_confirmations_start_within_their_share_and_one_may_cross_it(monkeypatch):
    from agentsmith.execution import Observation
    clock = [0.0]
    monkeypatch.setattr(isolation, "monotonic", lambda: clock[0])
    workers, share, started = isolation.Workers((), confirmation_share=0.25), 0.25, []

    def attempt(name, case, analysis, timeout, stall=None):  # Every case stalls: 2 s, or 30 s confirming.
        confirming = timeout >= isolation.CONFIRMATION
        if confirming:
            started.append((workers.confirming, clock[0]))
        clock[0] += 30.0 if confirming else 2.0
        return Observation("stalled"), {}
    monkeypatch.setattr(workers, "attempt", attempt)
    for _ in range(500):
        workers.observe("fixture", None, None, 10)
        assert workers.confirming <= share * clock[0] + 30.0
    assert all(spent <= share * now for spent, now in started)  # Each confirmation starts within the share.
    assert workers.confirming / clock[0] == pytest.approx(share, abs=0.03)  # In the long run, the share.
    assert started[0] == (0.0, 2.0)  # The first one crosses it: 30 of the first 32 seconds.
