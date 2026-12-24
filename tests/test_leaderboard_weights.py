import pytest

from agent_lab.leaderboard import AgentEvaluationRecord, LeaderboardEngine

FULL = dict(LeaderboardEngine.DEFAULT_WEIGHTS)


def _record(**overrides) -> AgentEvaluationRecord:
    fields = dict(
        agent_id="a",
        model_id="m",
        benchmark_suite="s",
        total_tasks=10,
        passed_tasks=5,
        pass_at_1=0.5,
        tool_f1_score=1.0,
        mean_latency_ms=0.0,
    )
    fields.update(overrides)
    return AgentEvaluationRecord(**fields)


def test_weights_left_out_keep_their_defaults():
    rec = _record()
    partial = LeaderboardEngine.calculate_composite_score(rec, 0.0, weights={"accuracy": 1.0})
    spelled_out = LeaderboardEngine.calculate_composite_score(rec, 0.0, weights={**FULL, "accuracy": 1.0})
    # Used to divide by the given weights only and come out at 100.0.
    assert partial == spelled_out
    assert partial < 100.0


def test_a_lone_weight_ranks_by_that_component_when_the_rest_are_zero():
    rec = _record()
    only_accuracy = {name: 0.0 for name in FULL}
    only_accuracy["accuracy"] = 1.0
    assert LeaderboardEngine.calculate_composite_score(rec, 0.0, weights=only_accuracy) == 50.0


def test_an_unknown_weight_name_is_rejected():
    with pytest.raises(ValueError, match="acuracy"):
        LeaderboardEngine.calculate_composite_score(_record(), 0.0, weights={"acuracy": 1.0})


def test_generate_leaderboard_scores_with_the_merged_weights():
    better_tools = _record(agent_id="tools", pass_at_1=0.4, passed_tasks=4, tool_f1_score=1.0)
    better_acc = _record(agent_id="acc", pass_at_1=0.6, passed_tasks=6, tool_f1_score=0.0)
    entries = LeaderboardEngine.generate_leaderboard([better_tools, better_acc], weights={"accuracy": 0.01})
    # With accuracy nearly ignored, tool F1 decides.
    assert [e.agent_id for e in entries] == ["tools", "acc"]
    assert all(e.composite_score < 100.0 for e in entries)
