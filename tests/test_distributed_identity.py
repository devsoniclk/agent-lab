"""Per-node Ed25519 identities and connection binding for the distributed swarm."""

import asyncio
import hashlib
import time
from pathlib import Path

import pytest

from agent_lab.consensus import SwarmProposal
from agent_lab.distributed import (
    DistributedCoordinator,
    DistributedSwarmNode,
    MessageType,
    NetworkMessage,
    generate_identity,
)


class FakeSocket:
    """Feeds raw frames to the coordinator and records what it sends back."""

    def __init__(self, frames):
        self._frames = list(frames)
        self.sent = []
        self.closed = None

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._frames or self.closed is not None:
            raise StopAsyncIteration
        return self._frames.pop(0)

    async def send(self, raw):
        self.sent.append(NetworkMessage.from_json(raw))

    async def close(self, code=1000, reason=""):
        self.closed = (code, reason)


def _msg(msg_type, sender, payload=None, round_id=None, msg_id=None, timestamp=None):
    m = NetworkMessage(
        msg_id=msg_id or f"{msg_type}-{sender}-{time.time_ns()}",
        msg_type=msg_type,
        sender=sender,
        round_id=round_id,
        payload=payload or {},
    )
    if timestamp is not None:
        m.timestamp = timestamp
    return m


def _signed(key, *args, **kwargs):
    m = _msg(*args, **kwargs)
    m.sign_ed25519(key)
    return m.to_json()


@pytest.fixture
def keys():
    return {name: generate_identity() for name in ("coordinator", "alice", "bob", "mallory")}


def _coordinator(tmp_path, keys, **extra):
    return DistributedCoordinator(
        workspace_root=str(tmp_path),
        identity_key=keys["coordinator"][0],
        validator_keys={"alice": keys["alice"][1], "bob": keys["bob"][1]},
        **extra,
    )


def _drive(coordinator, frames):
    sock = FakeSocket(frames)
    asyncio.run(coordinator._handle_connection(sock))
    return sock


# ── Message signatures ────────────────────────────────────────────────────────


def test_ed25519_signature_round_trip_and_tamper(keys):
    m = _msg(MessageType.VOTE, "alice", {"decision": True})
    m.sign_ed25519(keys["alice"][0])
    assert m.verify_ed25519(keys["alice"][1])
    assert not m.verify_ed25519(keys["bob"][1])
    m.payload["decision"] = False
    assert not m.verify_ed25519(keys["alice"][1])


def test_hmac_signature_does_not_pass_as_ed25519(keys):
    m = _msg(MessageType.VOTE, "alice")
    m.sign("shared")
    assert not m.verify_ed25519(keys["alice"][1])


def test_identity_and_keys_must_come_together(tmp_path, keys):
    with pytest.raises(ValueError):
        DistributedCoordinator(workspace_root=str(tmp_path), identity_key=keys["coordinator"][0])
    with pytest.raises(ValueError):
        DistributedSwarmNode(node_id="alice", coordinator_url="ws://x", identity_key=keys["alice"][0])


# ── Coordinator in Ed25519 mode ───────────────────────────────────────────────


def test_listed_node_joins_with_configured_weight(tmp_path, keys):
    c = _coordinator(tmp_path, keys, validator_weights={"alice": 2.0})
    sock = _drive(c, [_signed(keys["alice"][0], MessageType.HANDSHAKE, "alice", {"weight": 99})])
    assert sock.closed is None
    assert c.peers["alice"].weight == 2.0
    ack = sock.sent[0]
    assert ack.msg_type == MessageType.HANDSHAKE_ACK
    assert ack.verify_ed25519(keys["coordinator"][1])


def test_unlisted_node_is_refused(tmp_path, keys):
    c = _coordinator(tmp_path, keys)
    sock = _drive(c, [_signed(keys["mallory"][0], MessageType.HANDSHAKE, "mallory")])
    assert sock.closed[0] == 4001
    assert "mallory" not in c.peers


def test_node_cannot_sign_as_another_node(tmp_path, keys):
    c = _coordinator(tmp_path, keys)
    sock = _drive(c, [_signed(keys["mallory"][0], MessageType.HANDSHAKE, "alice")])
    assert sock.closed[0] == 4001
    assert "alice" not in c.peers


def test_stale_handshake_is_refused(tmp_path, keys):
    c = _coordinator(tmp_path, keys)
    old = _signed(keys["alice"][0], MessageType.HANDSHAKE, "alice", timestamp=time.time() - 3600)
    sock = _drive(c, [old])
    assert sock.closed[0] == 4001


# ── Connection binding (every mode) ───────────────────────────────────────────


def test_connection_cannot_vote_for_another_node(tmp_path, keys):
    c = _coordinator(tmp_path, keys)
    c._active_rounds["r1"] = {}
    sock = _drive(c, [
        _signed(keys["alice"][0], MessageType.HANDSHAKE, "alice"),
        _signed(keys["bob"][0], MessageType.VOTE, "bob", {"proposal_id": "p", "decision": True}, round_id="r1"),
    ])
    assert sock.closed[0] == 4002
    assert c._active_rounds["r1"] == {}


def test_messages_before_handshake_are_refused(tmp_path):
    c = DistributedCoordinator(workspace_root=str(tmp_path), secret="s")
    c._active_rounds["r1"] = {}
    vote = _msg(MessageType.VOTE, "alice", {"proposal_id": "p"}, round_id="r1")
    vote.sign("s")
    sock = _drive(c, [vote.to_json()])
    assert sock.closed[0] == 4002
    assert c._active_rounds["r1"] == {}


def test_shared_secret_mode_binds_sender_to_connection(tmp_path):
    c = DistributedCoordinator(workspace_root=str(tmp_path), secret="s")
    c._active_rounds["r1"] = {}
    hs = _msg(MessageType.HANDSHAKE, "alice")
    hs.sign("s")
    forged = _msg(MessageType.VOTE, "bob", {"proposal_id": "p"}, round_id="r1")
    forged.sign("s")
    sock = _drive(c, [hs.to_json(), forged.to_json()])
    assert sock.closed[0] == 4002
    assert "bob" not in c._active_rounds["r1"]


def test_vote_weight_comes_from_the_peer_not_the_payload(tmp_path, keys):
    c = _coordinator(tmp_path, keys)
    c._active_rounds["r1"] = {}
    _drive(c, [
        _signed(keys["alice"][0], MessageType.HANDSHAKE, "alice"),
        _signed(keys["alice"][0], MessageType.VOTE, "alice", {"proposal_id": "p", "weight": 50}, round_id="r1"),
    ])
    assert c._active_rounds["r1"]["alice"].weight == 1.0


def test_replayed_message_is_dropped(tmp_path, keys):
    c = _coordinator(tmp_path, keys)
    hs = _signed(keys["alice"][0], MessageType.HANDSHAKE, "alice")
    hb = _signed(keys["alice"][0], MessageType.HEARTBEAT, "alice")
    sock = _drive(c, [hs, hb, hb])
    assert [m.msg_type for m in sock.sent] == [MessageType.HANDSHAKE_ACK, MessageType.HEARTBEAT_ACK]


def test_second_connection_cannot_take_over_a_node(tmp_path, keys):
    c = _coordinator(tmp_path, keys)
    first = object()
    c.connections["alice"] = first
    sock = _drive(c, [_signed(keys["alice"][0], MessageType.HANDSHAKE, "alice")])
    assert sock.closed[0] == 4009
    assert c.connections["alice"] is first


def test_slashed_node_stays_slashed_after_reconnect(tmp_path, keys):
    c = _coordinator(tmp_path, keys)
    _drive(c, [_signed(keys["alice"][0], MessageType.HANDSHAKE, "alice")])
    c.peers["alice"].status = "SLASHED"
    c.connections.clear()
    _drive(c, [_signed(keys["alice"][0], MessageType.HANDSHAKE, "alice")])
    assert c.peers["alice"].status == "SLASHED"


# ── Node side ─────────────────────────────────────────────────────────────────


def test_node_ignores_messages_not_signed_by_the_coordinator(keys):
    node = DistributedSwarmNode(
        node_id="alice",
        coordinator_url="ws://x",
        identity_key=keys["alice"][0],
        coordinator_key=keys["coordinator"][1],
    )
    real = _msg(MessageType.COMMIT, "coordinator", {"proposal_id": "p"})
    real.sign_ed25519(keys["coordinator"][0])
    fake = _msg(MessageType.COMMIT, "coordinator", {"proposal_id": "p"})
    fake.sign_ed25519(keys["mallory"][0])
    from_peer = _msg(MessageType.COMMIT, "bob", {"proposal_id": "p"})
    from_peer.sign_ed25519(keys["bob"][0])
    assert node._accept(real)
    assert not node._accept(real)  # replay
    assert not node._accept(fake)
    assert not node._accept(from_peer)


# ── End to end over real WebSockets ───────────────────────────────────────────


def test_ed25519_consensus_round_commits(tmp_path: Path, keys):
    async def run():
        c = DistributedCoordinator(
            workspace_root=str(tmp_path),
            port=0,
            quorum_ratio=0.66,
            identity_key=keys["coordinator"][0],
            validator_keys={"alice": keys["alice"][1], "bob": keys["bob"][1]},
        )
        await c.start()
        url = f"ws://127.0.0.1:{c.server_port}"
        nodes = [
            DistributedSwarmNode(
                node_id=name,
                coordinator_url=url,
                identity_key=keys[name][0],
                coordinator_key=c.public_key_pem,
                vote_callback=lambda p: (True, "ok"),
            )
            for name in ("alice", "bob")
        ]
        intruder = DistributedSwarmNode(
            node_id="mallory",
            coordinator_url=url,
            identity_key=keys["mallory"][0],
            coordinator_key=c.public_key_pem,
        )
        try:
            for n in nodes:
                assert await n.connect()
            assert not await intruder.connect()

            async def loop(n):
                while n.is_connected:
                    await n.listen_one(timeout=0.5)

            tasks = [asyncio.create_task(loop(n)) for n in nodes]
            content = b"ok = True\n"
            proposal = SwarmProposal(
                proposal_id="p1",
                proposer="coordinator",
                description="identity round",
                read_set={},
                write_set={"flag.py": hashlib.sha256(content).hexdigest()},
                file_mutations={"flag.py": content},
            )
            result = await c.broadcast_proposal(proposal, timeout=3.0)
            assert result.committed
            assert (tmp_path / "flag.py").read_bytes() == content
            await asyncio.sleep(0.3)
            assert all("p1" in n.received_commits for n in nodes)
            for n in nodes:
                await n.disconnect()
            for t in tasks:
                t.cancel()
        finally:
            await intruder.disconnect()
            await c.stop()

    asyncio.run(run())


# ── CLI ───────────────────────────────────────────────────────────────────────


def test_cli_keygen_and_validators_file(tmp_path):
    import json

    from click.testing import CliRunner

    from agent_lab.cli import _identity_options, main

    runner = CliRunner()
    for name in ("coordinator", "alice"):
        res = runner.invoke(main, ["swarm", "keygen", "--out", str(tmp_path), "--name", name])
        assert res.exit_code == 0, res.output
    assert (tmp_path / "alice.key").stat().st_mode & 0o777 == 0o600

    again = runner.invoke(main, ["swarm", "keygen", "--out", str(tmp_path), "--name", "alice"])
    assert again.exit_code != 0

    validators = tmp_path / "validators.json"
    validators.write_text(json.dumps({"alice": {"public_key": "alice.pub", "weight": 2}}))
    opts = _identity_options(str(tmp_path / "coordinator.key"), str(validators))
    c = DistributedCoordinator(workspace_root=str(tmp_path), **opts)
    assert c.auth_mode == "ed25519"
    assert c.validator_weights == {"alice": 2.0}
    assert set(c.validator_keys) == {"alice"}
