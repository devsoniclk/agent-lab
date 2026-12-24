import pytest
from click.testing import CliRunner

from agent_lab.cli import main
from agent_lab.leaderboard import TokenEconomicsSimulator

CLI_MIX = {"claude-3-5-sonnet": 30, "gpt-4o": 20, "deepseek-coder-v2": 25, "gemini-1.5-flash": 25}


@pytest.mark.parametrize("tasks", [1, 7, 333, 10001])
def test_model_task_counts_add_up_to_tasks_per_day(tasks):
    rep = TokenEconomicsSimulator.simulate_workload(model_allocations=CLI_MIX, tasks_per_day=tasks)
    counts = [b["tasks_per_day"] for b in rep.model_breakdown.values()]
    # Truncating each share on its own used to drop tasks: 7 came to 5.
    assert sum(counts) == tasks


def test_leftover_tasks_go_to_the_largest_shares():
    rep = TokenEconomicsSimulator.simulate_workload(model_allocations=CLI_MIX, tasks_per_day=7)
    counts = {m: b["tasks_per_day"] for m, b in rep.model_breakdown.items()}
    # Exact shares 2.1, 1.4, 1.75, 1.75
    assert counts == {"claude-3-5-sonnet": 2, "gpt-4o": 1, "deepseek-coder-v2": 2, "gemini-1.5-flash": 2}


def test_exact_splits_are_unchanged():
    rep = TokenEconomicsSimulator.simulate_workload(model_allocations=CLI_MIX, tasks_per_day=10000)
    counts = {m: b["tasks_per_day"] for m, b in rep.model_breakdown.items()}
    assert counts == {"claude-3-5-sonnet": 3000, "gpt-4o": 2000, "deepseek-coder-v2": 2500, "gemini-1.5-flash": 2500}


def test_a_model_with_no_weight_gets_no_tasks():
    rep = TokenEconomicsSimulator.simulate_workload(
        model_allocations={"gpt-4o": 1, "gemini-1.5-flash": 0, "claude-3-5-sonnet": 2},
        tasks_per_day=5,
    )
    counts = {m: b["tasks_per_day"] for m, b in rep.model_breakdown.items()}
    assert counts["gemini-1.5-flash"] == 0
    assert sum(counts.values()) == 5


def test_cli_rows_add_up_to_the_daily_total(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_LAB_WORKSPACE", str(tmp_path))
    res = CliRunner().invoke(main, ["leaderboard", "simulate-cost", "-t", "7", "-d", "30"])
    assert res.exit_code == 0, res.output
    assert "Daily Total Tasks: 7" in res.output
    # 7 tasks of 1,500 + 500 tokens for 30 days; it used to count 5 tasks.
    assert "Total Projected Tokens: 420,000" in res.output
