import json
import time

import pytest
from click.testing import CliRunner

from agent_lab.cli import main
from agent_lab.mcp_server import agentlab_memory_clear_or_evict
from agent_lab.memory import CrossAgentMemoryStore


def _store_with(n: int) -> CrossAgentMemoryStore:
    store = CrossAgentMemoryStore()
    for i in range(n):
        store.store(content=f"note number {i}", agent_id="a1")
    return store


def test_a_negative_capacity_is_rejected_before_anything_is_removed():
    store = _store_with(3)
    # Used to remove every memory and then fail with IndexError.
    with pytest.raises(ValueError, match="target_capacity"):
        store.evict_to_capacity(target_capacity=-1)
    assert store.get_stats()["total_memories"] == 3


def test_an_unknown_strategy_is_rejected():
    store = _store_with(3)
    with pytest.raises(ValueError, match="LFU"):
        store.evict_to_capacity(target_capacity=1, strategy="LFU")
    assert store.get_stats()["total_memories"] == 3


def test_expired_memories_count_as_evicted():
    store = _store_with(2)
    store.store(content="short lived", agent_id="a1", ttl_seconds=0.01)
    time.sleep(0.05)
    assert store.evict_to_capacity(target_capacity=10) == 1
    assert store.get_stats()["total_memories"] == 2


def test_cli_evict_reports_and_keeps_expired_evictions(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_LAB_WORKSPACE", str(tmp_path))
    runner = CliRunner()
    assert runner.invoke(main, ["memory", "store", "-c", "short lived", "--ttl", "0.01"]).exit_code == 0
    time.sleep(0.05)
    res = runner.invoke(main, ["memory", "evict"])
    assert res.exit_code == 0, res.output
    assert "Evicted 1 items" in res.output

    out = tmp_path / "after.json"
    assert runner.invoke(main, ["memory", "export", "-o", str(out)]).exit_code == 0
    assert json.loads(out.read_text(encoding="utf-8"))["memories"] == []


def test_cli_evict_rejects_a_negative_capacity(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_LAB_WORKSPACE", str(tmp_path))
    runner = CliRunner()
    runner.invoke(main, ["memory", "store", "-c", "keep me"])
    res = runner.invoke(main, ["memory", "evict", "-c", "-5"])
    assert res.exit_code == 1
    assert isinstance(res.exception, SystemExit)


def test_mcp_evict_reports_a_bad_strategy():
    res = json.loads(agentlab_memory_clear_or_evict(strategy="FIFO"))
    assert res["status"] == "error"
