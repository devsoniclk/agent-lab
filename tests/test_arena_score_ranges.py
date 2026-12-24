import json

import pytest
from click.testing import CliRunner

from agent_lab.arena import AgentMatchScore, ArenaLeaderboard
from agent_lab.cli import main
from agent_lab.mcp_server import agentlab_arena_run_match


def _score(agent_id: str, **overrides) -> AgentMatchScore:
    fields = dict(agent_id=agent_id, tasks_passed=10, total_tasks=10, pass_rate=1.0, total_tokens=1500)
    fields.update(overrides)
    return AgentMatchScore(**fields)


@pytest.mark.parametrize(
    "overrides",
    [
        {"tasks_passed": 12, "pass_rate": 1.2},
        {"tasks_passed": -1, "pass_rate": 0.0},
        {"total_tasks": -10, "tasks_passed": 0, "pass_rate": 0.0},
        {"tasks_passed": 5, "pass_rate": 0.5, "ast_score": 5.0},
        {"tasks_passed": 5, "pass_rate": 0.5, "trajectory_score": -1.0},
        {"total_tokens": -100},
    ],
)
def test_impossible_scores_are_rejected_and_change_nothing(overrides):
    lb = ArenaLeaderboard()
    with pytest.raises(ValueError):
        # These used to be recorded, several as wins over a perfect score.
        lb.record_match("a", "b", _score("a", **overrides), _score("b"))
    assert lb.ratings == {}
    assert lb.match_history == []


def test_scores_at_the_edges_are_accepted():
    lb = ArenaLeaderboard()
    zero = _score("a", tasks_passed=0, total_tasks=0, pass_rate=0.0, ast_score=0.0, trajectory_score=0.0, total_tokens=0)
    outcome = lb.record_match("a", "b", zero, _score("b"))
    assert outcome.result_a.value == "LOSS"


def test_cli_match_rejects_more_passes_than_tasks(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_LAB_WORKSPACE", str(tmp_path))
    res = CliRunner().invoke(
        main, ["arena", "match", "-a", "gpt-4o", "-b", "qwen-2.5-coder", "--passed-a", "15", "--total", "10"]
    )
    assert res.exit_code == 1
    assert "15" in res.output
    assert not (tmp_path / ".agentlab" / "arena_leaderboard.json").exists()


def test_mcp_match_rejects_an_out_of_range_ast_score():
    res = json.loads(agentlab_arena_run_match(agent_a="x-agent", agent_b="y-agent", ast_score_a=5.0))
    assert res["status"] == "error"
