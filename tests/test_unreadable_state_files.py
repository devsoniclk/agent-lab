"""A state file that cannot be read is reported, never replaced by an empty one."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from agent_lab.cli import main
from agent_lab.registry import AnchorAgentRegistryClient


def _registry_with_two_agents(path: Path) -> None:
    client = AnchorAgentRegistryClient(storage_path=str(path))
    client.register_agent(pubkey="A", name="alpha")
    client.register_agent(pubkey="B", name="beta")


def test_registry_client_refuses_storage_it_cannot_read(tmp_path: Path) -> None:
    storage = tmp_path / "registry.json"
    storage.write_text("{truncated", encoding="utf-8")
    with pytest.raises(ValueError, match="registry.json"):
        AnchorAgentRegistryClient(storage_path=str(storage))


def test_registry_register_keeps_a_file_it_cannot_read(tmp_path: Path) -> None:
    storage = tmp_path / "registry.json"
    _registry_with_two_agents(storage)
    data = json.loads(storage.read_text(encoding="utf-8"))
    data["agents"]["A"]["nickname"] = "a field this version does not know"
    storage.write_text(json.dumps(data), encoding="utf-8")
    before = storage.read_text(encoding="utf-8")

    res = CliRunner().invoke(
        main, ["registry", "register", "--pubkey", "C", "--name", "gamma", "--storage", str(storage)]
    )
    # Used to load nothing, register C and save, erasing A and B.
    assert res.exit_code == 1
    assert "Cannot read" in res.output
    assert storage.read_text(encoding="utf-8") == before


def test_registry_list_reports_a_file_it_cannot_read(tmp_path: Path) -> None:
    storage = tmp_path / "registry.json"
    storage.write_text("not json", encoding="utf-8")
    res = CliRunner().invoke(main, ["registry", "list", "--storage", str(storage)])
    assert res.exit_code == 1
    assert "No agents currently registered" not in res.output


def test_arena_match_keeps_a_ratings_file_it_cannot_read(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AGENT_LAB_WORKSPACE", str(tmp_path))
    ratings = tmp_path / ".agentlab" / "arena_leaderboard.json"
    ratings.parent.mkdir()
    ratings.write_text('{"ratings": {"gpt-4o": 1500.0', encoding="utf-8")

    res = CliRunner().invoke(main, ["arena", "match", "-a", "gpt-4o", "-b", "qwen-2.5-coder"])
    assert res.exit_code == 1
    assert "Cannot read" in res.output
    assert ratings.read_text(encoding="utf-8") == '{"ratings": {"gpt-4o": 1500.0'
