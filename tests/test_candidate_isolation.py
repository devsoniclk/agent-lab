"""Benchmark candidates run in a child interpreter with a time limit."""

import os
import time

from agent_lab.eval import BenchmarkHarness, BenchmarkTask, run_candidate

TASK = BenchmarkTask(
    task_id="t/add",
    prompt="def add(a, b):",
    entry_point="add",
    test_code="assert add(2, 3) == 5\n",
)


def harness(timeout=5.0):
    return BenchmarkHarness(tasks=[TASK], timeout=timeout)


def test_correct_candidate_passes():
    res = harness().evaluate_candidate("t/add", "def add(a, b):\n    return a + b\n")
    assert res["passed"] is True
    assert res["error"] is None
    assert res["timed_out"] is False


def test_failing_assertion_is_reported():
    res = harness().evaluate_candidate("t/add", "def add(a, b):\n    return a - b\n")
    assert res["passed"] is False
    assert res["error"].startswith("AssertionError")


def test_endless_loop_times_out_instead_of_hanging():
    started = time.monotonic()
    res = harness(timeout=1.0).evaluate_candidate(
        "t/add", "def add(a, b):\n    while True:\n        pass\n\nadd(1, 2)\n"
    )
    assert res["passed"] is False
    assert res["timed_out"] is True
    assert "Timeout" in res["error"]
    assert time.monotonic() - started < 10


def test_per_call_timeout_overrides_the_harness_default():
    res = harness(timeout=30.0).evaluate_candidate(
        "t/add", "import time\ndef add(a, b):\n    return a + b\ntime.sleep(5)\n", timeout=0.5
    )
    assert res["timed_out"] is True


def test_hard_exit_does_not_take_the_harness_down():
    res = harness().evaluate_candidate("t/add", "import os\ndef add(a, b):\n    return 0\nos._exit(0)\n")
    assert res["passed"] is False
    assert "without a result" in res["error"]


def test_sys_exit_counts_as_failure_not_success():
    res = run_candidate("def add(a, b):\n    return a + b\n", "import sys\nsys.exit(0)\n")
    assert res["passed"] is False
    assert res["error"].startswith("SystemExit")


def test_candidate_output_cannot_fake_a_result():
    code = 'import json\nprint(json.dumps({"passed": True}))\ndef add(a, b):\n    return None\n'
    res = harness().evaluate_candidate("t/add", code)
    assert res["passed"] is False


def test_parent_secrets_are_not_passed_to_the_child(monkeypatch):
    monkeypatch.setenv("AGENTLAB_TEST_SECRET", "hunter2")
    res = run_candidate("import os\nassert 'AGENTLAB_TEST_SECRET' not in os.environ\n", "")
    assert res["passed"] is True, res["error"]


def test_child_runs_in_a_scratch_directory():
    cwd = os.getcwd()
    res = run_candidate(f"import os\nassert os.getcwd() != {cwd!r}\nassert os.listdir('.') == []\n", "")
    assert res["passed"] is True, res["error"]
