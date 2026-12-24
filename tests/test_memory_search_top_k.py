import json

import pytest
from click.testing import CliRunner

from agent_lab.cli import main
from agent_lab.mcp_server import agentlab_memory_search
from agent_lab.memory import CrossAgentMemoryStore


def _store_with(n: int) -> CrossAgentMemoryStore:
    store = CrossAgentMemoryStore()
    for i in range(n):
        store.store(content=f"deploy note number {i}", agent_id="a1")
    return store


def test_a_negative_top_k_is_rejected_without_touching_access_counts():
    store = _store_with(3)
    # Used to slice results[:-1]: every match but the weakest came back and
    # had its access count bumped.
    with pytest.raises(ValueError, match="top_k"):
        store.search("deploy note", top_k=-1)
    assert all(e.access_count == 1 for e in store._entries.values())


def test_a_zero_top_k_returns_nothing():
    store = _store_with(3)
    assert store.search("deploy note", top_k=0) == []


def test_cli_search_rejects_a_negative_top_k(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_LAB_WORKSPACE", str(tmp_path))
    runner = CliRunner()
    for i in range(3):
        assert runner.invoke(main, ["memory", "store", "-c", f"deploy note {i}"]).exit_code == 0
    res = runner.invoke(main, ["memory", "search", "-q", "deploy note", "-k-top", "-1"])
    assert res.exit_code == 1, res.output
    assert "top_k" in res.output
    assert "Traceback" not in res.output


def test_mcp_search_reports_a_negative_top_k_as_an_error():
    out = json.loads(agentlab_memory_search(query="anything", top_k=-2))
    assert out["status"] == "error"
    assert "top_k" in out["error"]
