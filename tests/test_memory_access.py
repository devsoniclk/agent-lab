"""PRIVATE memories stay with their author, including for callers who give no agent ID."""

import json
import time

from agent_lab.memory import CrossAgentMemoryStore, MemoryAccessLevel


def _store_with_private():
    store = CrossAgentMemoryStore()
    private = store.store(
        "alpha's private reflection on the exploit",
        agent_id="agent-alpha",
        access_level=MemoryAccessLevel.PRIVATE,
        tags=["reflection"],
    )
    shared = store.store("shared reflection for the swarm", agent_id="agent-alpha", tags=["reflection"])
    return store, private, shared


def test_unnamed_caller_cannot_read_private_memory():
    store, private, shared = _store_with_private()
    assert store.get(private.id) is None
    assert store.get(shared.id) is not None
    found = {r.entry.id for r in store.search("reflection", top_k=10)}
    assert private.id not in found
    assert shared.id in found


def test_unnamed_caller_cannot_change_or_delete_private_memory():
    store, private, _ = _store_with_private()
    assert store.update(private.id, content="overwritten") is None
    assert not store.delete(private.id)
    still = store.get(private.id, requesting_agent_id="agent-alpha")
    assert still is not None and still.content == "alpha's private reflection on the exploit"


def test_author_keeps_full_access():
    store, private, _ = _store_with_private()
    assert store.get(private.id, requesting_agent_id="agent-alpha") is not None
    found = {r.entry.id for r in store.search("reflection", requesting_agent_id="agent-alpha", top_k=10)}
    assert private.id in found
    assert store.update(private.id, content="revised", requesting_agent_id="agent-alpha").content == "revised"
    assert store.delete(private.id, requesting_agent_id="agent-alpha")


def test_housekeeping_still_removes_private_memories():
    store = CrossAgentMemoryStore(max_capacity_per_namespace=2)
    expiring = store.store("gone soon", agent_id="a", access_level=MemoryAccessLevel.PRIVATE, ttl_seconds=0.01)
    time.sleep(0.02)
    assert store.evict_expired() == 1
    assert expiring.id not in store._entries

    p1 = store.store("first private", agent_id="a", access_level=MemoryAccessLevel.PRIVATE, importance=0.1)
    store.store("second private", agent_id="a", access_level=MemoryAccessLevel.PRIVATE, importance=0.9)
    store.store("third", agent_id="a", importance=0.9)  # over capacity: evicts the weakest
    assert p1.id not in store._entries
    assert len(store._namespace_index["default"]) == 2

    store.clear(namespace="default")
    assert store._entries == {}


def test_reimport_drops_stale_index_entries():
    store = CrossAgentMemoryStore()
    entry = store.store("tagged memory", agent_id="a", tags=["old"], namespace="ns1")
    exported = json.loads(store.export_json())
    exported["memories"][0]["tags"] = ["new"]
    exported["memories"][0]["namespace"] = "ns2"

    assert store.import_json(json.dumps(exported)) == 1
    assert entry.id not in store._tag_index["old"]
    assert entry.id in store._tag_index["new"]
    assert entry.id not in store._namespace_index["ns1"]
    assert entry.id in store._namespace_index["ns2"]
