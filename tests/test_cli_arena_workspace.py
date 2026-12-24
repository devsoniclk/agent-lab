"""`agent-lab arena` keeps its ratings in the workspace, like the rest of its state."""

from __future__ import annotations

import json
from pathlib import Path

from click.testing import CliRunner

from agent_lab.cli import main

MATCH = ["arena", "match", "-a", "gpt-4o", "-b", "qwen-2.5-coder"]


def _match_count(runner: CliRunner, out: Path) -> int:
    res = runner.invoke(main, ["arena", "export", "-o", str(out)])
    assert res.exit_code == 0, res.output
    return len(json.loads(out.read_text(encoding="utf-8"))["match_history"])


def test_arena_ratings_follow_agent_lab_workspace(tmp_path: Path, monkeypatch) -> None:
    workspace = tmp_path / "workspace"
    elsewhere = tmp_path / "elsewhere"
    workspace.mkdir()
    elsewhere.mkdir()
    monkeypatch.setenv("AGENT_LAB_WORKSPACE", str(workspace))
    monkeypatch.chdir(elsewhere)

    runner = CliRunner()
    res = runner.invoke(main, MATCH)
    assert res.exit_code == 0, res.output

    assert (workspace / ".agentlab" / "arena_leaderboard.json").is_file()
    assert not (elsewhere / ".agentlab").exists()


def test_each_workspace_has_its_own_ratings(tmp_path: Path, monkeypatch) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    runner = CliRunner()

    monkeypatch.setenv("AGENT_LAB_WORKSPACE", str(first))
    assert runner.invoke(main, MATCH).exit_code == 0
    assert _match_count(runner, tmp_path / "a.json") == 1

    monkeypatch.setenv("AGENT_LAB_WORKSPACE", str(second))
    assert _match_count(runner, tmp_path / "b.json") == 0

    monkeypatch.setenv("AGENT_LAB_WORKSPACE", str(first))
    assert _match_count(runner, tmp_path / "c.json") == 1
