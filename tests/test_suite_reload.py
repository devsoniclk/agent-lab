import json
import os

import pytest

from agent_lab.eval import BenchmarkHarness, BenchmarkTask

SUITE = os.path.join(os.path.dirname(__file__), "..", "benchmarks", "humaneval_mini.json")


def test_running_a_suite_file_twice_runs_it_once_each_time():
    harness = BenchmarkHarness()
    first = harness.run_suite(tasks_file=SUITE)
    second = harness.run_suite(tasks_file=SUITE)
    assert first["total"] == 10
    # Used to load the file's tasks a second time and report 20.
    assert second["total"] == 10
    assert len(harness.tasks) == 10


def test_a_suite_file_replaces_the_tasks_already_held():
    stale = BenchmarkTask(task_id="Old/1", prompt="", entry_point="f", test_code="assert False\n")
    harness = BenchmarkHarness(tasks=[stale])
    res = harness.run_suite(tasks_file=SUITE)
    assert res["total"] == 10
    assert "Old/1" not in [r["task_id"] for r in res["results"]]


def test_a_broken_suite_file_keeps_the_tasks_already_held(tmp_path):
    kept = BenchmarkTask(task_id="Keep/1", prompt="", entry_point="f", test_code="")
    harness = BenchmarkHarness(tasks=[kept])
    bad = tmp_path / "bad.json"
    # The second task has no id, so loading stops part way through.
    bad.write_text(json.dumps([{"task_id": "New/1"}, {"prompt": "no id"}]), encoding="utf-8")
    with pytest.raises(KeyError):
        harness.run_suite(tasks_file=str(bad))
    assert harness.tasks == [kept]
