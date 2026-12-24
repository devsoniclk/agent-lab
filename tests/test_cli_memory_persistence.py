"""What one `agent-lab memory` command stores, the next one can find."""

from __future__ import annotations

import json
from pathlib import Path

from click.testing import CliRunner

from agent_lab import cli
from agent_lab.cli import main


def _fresh_process() -> None:
    # Each real CLI call is a new process. The CLI used to keep its store in
    # a module global, which only lasted as long as one process.
    if hasattr(cli, "_CLI_MEMORY_STORE_INSTANCE"):
        cli._CLI_MEMORY_STORE_INSTANCE = None


def test_stored_memory_is_found_by_a_later_search(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AGENT_LAB_WORKSPACE", str(tmp_path))
    runner = CliRunner()

    _fresh_process()
    res = runner.invoke(main, ["memory", "store", "-c", "The build is linted with ruff", "-t", "tooling"])
    assert res.exit_code == 0, res.output
    assert (tmp_path / ".agentlab" / "memory.json").is_file()

    _fresh_process()
    out = tmp_path / "hits.json"
    res = runner.invoke(main, ["memory", "search", "-q", "ruff lint", "-j", str(out)])
    assert res.exit_code == 0, res.output
    hits = json.loads(out.read_text(encoding="utf-8"))
    assert [h["entry"]["content"] for h in hits] == ["The build is linted with ruff"]
    # Stored with a count of 1, then retrieved once.
    assert hits[0]["entry"]["access_count"] == 2

    # The search's access count is kept too, so LRU eviction sees it.
    _fresh_process()
    assert runner.invoke(main, ["memory", "search", "-q", "ruff lint", "-j", str(out)]).exit_code == 0
    assert json.loads(out.read_text(encoding="utf-8"))[0]["entry"]["access_count"] == 3

    _fresh_process()
    stats = tmp_path / "stats.json"
    assert runner.invoke(main, ["memory", "stats", "-j", str(stats)]).exit_code == 0
    assert json.loads(stats.read_text(encoding="utf-8"))["total_memories"] == 1


def test_import_and_evict_are_kept(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AGENT_LAB_WORKSPACE", str(tmp_path))
    runner = CliRunner()
    backup = tmp_path / "backup.json"
    backup.write_text(json.dumps({"memories": [
        {"id": "mem_a", "agent_id": "a1", "content": "first note", "importance": 0.1},
        {"id": "mem_b", "agent_id": "a1", "content": "second note", "importance": 0.9},
    ]}), encoding="utf-8")

    _fresh_process()
    assert runner.invoke(main, ["memory", "import", "-f", str(backup)]).exit_code == 0

    _fresh_process()
    res = runner.invoke(main, ["memory", "evict", "-c", "1", "-s", "LIF"])
    assert res.exit_code == 0, res.output
    assert "Evicted 1 items" in res.output

    _fresh_process()
    exported = tmp_path / "after.json"
    assert runner.invoke(main, ["memory", "export", "-o", str(exported)]).exit_code == 0
    ids = [m["id"] for m in json.loads(exported.read_text(encoding="utf-8"))["memories"]]
    assert ids == ["mem_b"]


def test_an_unreadable_memory_file_is_reported_and_kept(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AGENT_LAB_WORKSPACE", str(tmp_path))
    store_file = tmp_path / ".agentlab" / "memory.json"
    store_file.parent.mkdir()
    store_file.write_text("{broken", encoding="utf-8")

    _fresh_process()
    res = CliRunner().invoke(main, ["memory", "store", "-c", "new note"])
    assert res.exit_code == 1
    assert "Cannot read the memory store" in res.output
    assert store_file.read_text(encoding="utf-8") == "{broken"
