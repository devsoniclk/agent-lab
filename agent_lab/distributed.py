"""
agent_lab.distributed: Distributed WebSocket Consensus Transport for
multi-host autonomous agent swarms with Byzantine Fault Tolerance (BFT),
HMAC or per-node Ed25519 message authentication, and optimistic disk
synchronization.

Authentication modes:

* Open: no secret and no keys. Anyone who can reach the port can take part.
* Shared secret (HMAC-SHA256): proves a message came from someone holding the
  cluster secret, but every holder can sign as every other node, including
  the coordinator.
* Ed25519 identities: each node signs with its own private key and the
  coordinator only accepts the public keys (and weights) it was configured
  with. Nodes verify the coordinator's own key. Use this whenever validators
  are run by different parties.

In every mode a connection is bound to the node id of its handshake: later
messages on it must carry that sender, a node id already connected cannot be
taken over by a second connection, and repeated message ids are dropped.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import secrets
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Set, Tuple, Union

import websockets
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from agent_lab.consensus import (
    SwarmConsensusResult,
    SwarmCoordinator,
    SwarmProposal,
    SwarmVote,
)
from agent_lab.registry import AnchorAgentRegistryClient

logger = logging.getLogger("agent_lab.distributed")

ED25519_PREFIX = "ed25519:"
# Messages further than this from the receiver's clock are refused in Ed25519
# mode, which bounds how long a captured message could be replayed.
MAX_CLOCK_SKEW_SECONDS = 30.0
_SEEN_IDS_LIMIT = 4096

PrivateKeyLike = Union[Ed25519PrivateKey, bytes, str]
PublicKeyLike = Union[Ed25519PublicKey, bytes, str]


def generate_identity() -> Tuple[bytes, bytes]:
    """Return a new (private_key_pem, public_key_pem) pair for a swarm node."""
    key = Ed25519PrivateKey.generate()
    private_pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    public_pem = key.public_key().public_bytes(
        serialization.Encoding.PEM,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return private_pem, public_pem


def load_private_key(key: PrivateKeyLike) -> Ed25519PrivateKey:
    """Accept an Ed25519 private key object, PEM bytes or PEM text."""
    if isinstance(key, Ed25519PrivateKey):
        return key
    data = key.encode("utf-8") if isinstance(key, str) else key
    loaded = serialization.load_pem_private_key(data, password=None)
    if not isinstance(loaded, Ed25519PrivateKey):
        raise ValueError("Swarm identities must be Ed25519 keys")
    return loaded


def load_public_key(key: PublicKeyLike) -> Ed25519PublicKey:
    """Accept an Ed25519 public key object, PEM bytes or PEM text."""
    if isinstance(key, Ed25519PublicKey):
        return key
    data = key.encode("utf-8") if isinstance(key, str) else key
    loaded = serialization.load_pem_public_key(data)
    if not isinstance(loaded, Ed25519PublicKey):
        raise ValueError("Swarm identities must be Ed25519 keys")
    return loaded


def _new_msg_id(prefix: str) -> str:
    return f"{prefix}_{int(time.time() * 1000)}_{secrets.token_hex(4)}"


class _SeenIds:
    """Bounded memory of message ids already accepted from one sender."""

    def __init__(self, limit: int = _SEEN_IDS_LIMIT) -> None:
        self._limit = limit
        self._ids: Dict[str, None] = {}

    def add(self, msg_id: str) -> bool:
        """Record msg_id; return False if it was already seen."""
        if msg_id in self._ids:
            return False
        self._ids[msg_id] = None
        if len(self._ids) > self._limit:
            self._ids.pop(next(iter(self._ids)))
        return True


class MessageType(str, Enum):
    """Protocol message types for distributed swarm consensus."""
    HANDSHAKE = "HANDSHAKE"
    HANDSHAKE_ACK = "HANDSHAKE_ACK"
    HEARTBEAT = "HEARTBEAT"
    HEARTBEAT_ACK = "HEARTBEAT_ACK"
    PROPOSAL = "PROPOSAL"
    VOTE = "VOTE"
    COMMIT = "COMMIT"
    REJECT = "REJECT"
    SLASH = "SLASH"
    SYNC_REQ = "SYNC_REQ"
    SYNC_RESP = "SYNC_RESP"


@dataclass
class NetworkMessage:
    """Envelope for all distributed consensus protocol messages."""
    msg_id: str
    msg_type: str
    sender: str
    round_id: Optional[str] = None
    payload: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    signature: Optional[str] = None

    def canonical_bytes(self) -> bytes:
        """Deterministically serialize message attributes for HMAC signing."""
        canonical_dict = {
            "msg_id": self.msg_id,
            "msg_type": self.msg_type,
            "sender": self.sender,
            "round_id": self.round_id,
            "payload": self.payload,
            "timestamp": round(self.timestamp, 4),
        }
        return json.dumps(canonical_dict, sort_keys=True).encode("utf-8")

    def sign(self, secret: str) -> None:
        """Sign message using HMAC-SHA256."""
        if not secret:
            self.signature = None
            return
        mac = hmac.new(secret.encode("utf-8"), self.canonical_bytes(), hashlib.sha256)
        self.signature = mac.hexdigest()

    def verify(self, secret: str) -> bool:
        """Verify HMAC-SHA256 message signature."""
        if not secret:
            return True
        if not self.signature:
            return False
        expected = hmac.new(secret.encode("utf-8"), self.canonical_bytes(), hashlib.sha256).hexdigest()
        return hmac.compare_digest(self.signature, expected)

    def sign_ed25519(self, private_key: PrivateKeyLike) -> None:
        """Sign message with the sender's own Ed25519 key."""
        key = load_private_key(private_key)
        self.signature = ED25519_PREFIX + key.sign(self.canonical_bytes()).hex()

    def verify_ed25519(self, public_key: PublicKeyLike) -> bool:
        """Verify an Ed25519 signature made by the holder of public_key."""
        if not self.signature or not self.signature.startswith(ED25519_PREFIX):
            return False
        try:
            raw = bytes.fromhex(self.signature[len(ED25519_PREFIX):])
            load_public_key(public_key).verify(raw, self.canonical_bytes())
            return True
        except (ValueError, InvalidSignature):
            return False

    def is_fresh(self, now: Optional[float] = None, skew: float = MAX_CLOCK_SKEW_SECONDS) -> bool:
        """True when the message timestamp is within skew seconds of now."""
        now = time.time() if now is None else now
        try:
            return abs(float(self.timestamp) - now) <= skew
        except (TypeError, ValueError):
            return False

    def to_json(self) -> str:
        """Serialize envelope to JSON string."""
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: str) -> NetworkMessage:
        """Deserialize envelope from JSON string."""
        data = json.loads(raw)
        return cls(
            msg_id=data["msg_id"],
            msg_type=data["msg_type"],
            sender=data["sender"],
            round_id=data.get("round_id"),
            payload=data.get("payload", {}),
            timestamp=data.get("timestamp", time.time()),
            signature=data.get("signature"),
        )


@dataclass
class PeerInfo:
    """Metadata tracking a connected swarm validator node."""
    node_id: str
    weight: float = 1.0
    connected_at: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    latency_ms: float = 0.0
    status: str = "HEALTHY"  # HEALTHY, DEGRADED, SLASHED, DISCONNECTED


def serialize_proposal(proposal: SwarmProposal) -> Dict[str, Any]:
    """Convert SwarmProposal to JSON-safe dictionary with hex-encoded byte mutations."""
    mutations_hex = {k: v.hex() for k, v in proposal.file_mutations.items()}
    return {
        "proposal_id": proposal.proposal_id,
        "proposer": proposal.proposer,
        "description": proposal.description,
        "read_set": proposal.read_set,
        "write_set": proposal.write_set,
        "file_mutations": mutations_hex,
        "zk_receipt": proposal.zk_receipt,
        "timestamp": proposal.timestamp,
    }


def deserialize_proposal(data: Dict[str, Any]) -> SwarmProposal:
    """Convert JSON dictionary back to SwarmProposal restoring bytes."""
    mutations_bytes = {k: bytes.fromhex(v) for k, v in data.get("file_mutations", {}).items()}
    return SwarmProposal(
        proposal_id=data["proposal_id"],
        proposer=data["proposer"],
        description=data.get("description", ""),
        read_set=data.get("read_set", {}),
        write_set=data.get("write_set", {}),
        file_mutations=mutations_bytes,
        zk_receipt=data.get("zk_receipt"),
        timestamp=data.get("timestamp", time.time()),
    )


class DistributedCoordinator:
    """
    Central or Leader node that hosts a WebSocket server, manages validator
    swarms, handles OCC verification, collects consensus votes, and broadcasts commits.
    """

    def __init__(
        self,
        workspace_root: str,
        host: str = "127.0.0.1",
        port: int = 8765,
        secret: str = "",
        quorum_ratio: float = 2.0 / 3.0,
        registry_client: Optional[AnchorAgentRegistryClient] = None,
        identity_key: Optional[PrivateKeyLike] = None,
        validator_keys: Optional[Mapping[str, PublicKeyLike]] = None,
        validator_weights: Optional[Mapping[str, float]] = None,
    ) -> None:
        """
        Pass identity_key (the coordinator's Ed25519 private key) together with
        validator_keys (node id -> Ed25519 public key) to require per-node
        signatures. In that mode only listed nodes can join, and each node's
        weight comes from validator_weights (default 1.0), never from the
        node's own handshake.
        """
        self.workspace_root = Path(workspace_root).resolve()
        self.host = host
        self.port = port
        self.secret = secret
        if (identity_key is None) != (validator_keys is None):
            raise ValueError("identity_key and validator_keys must be given together")
        self.identity_key = load_private_key(identity_key) if identity_key is not None else None
        self.validator_keys: Optional[Dict[str, Ed25519PublicKey]] = (
            {node: load_public_key(k) for node, k in validator_keys.items()}
            if validator_keys is not None else None
        )
        self.validator_weights: Dict[str, float] = dict(validator_weights or {})
        self._seen_ids: Dict[str, _SeenIds] = {}
        self.quorum_ratio = quorum_ratio
        self.registry_client = registry_client

        self.coordinator = SwarmCoordinator(
            workspace_root=str(self.workspace_root),
            quorum_ratio=self.quorum_ratio,
            registry_client=self.registry_client,
        )

        self.peers: Dict[str, PeerInfo] = {}
        self.connections: Dict[str, Any] = {}  # node_id -> websocket
        self._server: Optional[Any] = None
        self._running = False
        self._active_rounds: Dict[str, Dict[str, SwarmVote]] = {}
        self._round_events: Dict[str, asyncio.Event] = {}
        self._round_history: List[SwarmConsensusResult] = []

    @property
    def server_port(self) -> int:
        """Return the actual bound port (useful when dynamically bound to port 0)."""
        if self._server and hasattr(self._server, "sockets") and self._server.sockets:
            return self._server.sockets[0].getsockname()[1]
        return self.port

    async def start(self) -> None:
        """Start the WebSocket consensus server."""
        self._running = True
        self._server = await websockets.serve(
            self._handle_connection,
            self.host,
            self.port,
        )
        logger.info(f"Distributed Coordinator listening on ws://{self.host}:{self.server_port}")

    async def stop(self) -> None:
        """Gracefully close all peer connections and stop server."""
        self._running = False
        for node_id, ws in list(self.connections.items()):
            try:
                await ws.close()
            except Exception:
                pass
        self.connections.clear()
        if self._server:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        logger.info("Distributed Coordinator stopped.")

    @property
    def auth_mode(self) -> str:
        if self.validator_keys is not None:
            return "ed25519"
        return "hmac" if self.secret else "open"

    @property
    def public_key_pem(self) -> Optional[bytes]:
        """The coordinator's public key, for nodes to pass as coordinator_key."""
        if self.identity_key is None:
            return None
        return self.identity_key.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )

    def _sign(self, message: NetworkMessage) -> None:
        if self.identity_key is not None:
            message.sign_ed25519(self.identity_key)
        else:
            message.sign(self.secret)

    def _authentic(self, msg: NetworkMessage) -> Tuple[bool, str]:
        """Check the signature on msg as coming from msg.sender."""
        if self.validator_keys is not None:
            key = self.validator_keys.get(msg.sender)
            if key is None:
                return False, "Unknown validator"
            if not msg.verify_ed25519(key):
                return False, "Invalid signature"
            if not msg.is_fresh():
                return False, "Stale or future timestamp"
            return True, ""
        if self.secret and not msg.verify(self.secret):
            return False, "Invalid HMAC signature"
        return True, ""

    def _first_time(self, msg: NetworkMessage) -> bool:
        seen = self._seen_ids.setdefault(msg.sender, _SeenIds())
        return seen.add(msg.msg_id)

    def _weight_for(self, node_id: str, claimed: Any) -> float:
        if self.validator_keys is not None:
            return float(self.validator_weights.get(node_id, 1.0))
        if node_id in self.validator_weights:
            return float(self.validator_weights[node_id])
        try:
            return float(claimed)
        except (TypeError, ValueError):
            return 1.0

    async def _refuse(self, websocket: Any, code: int, reason: str) -> None:
        try:
            await websocket.close(code=code, reason=reason)
        except Exception:
            pass

    async def _handle_connection(self, websocket: Any) -> None:
        """Process incoming client connections and message loop."""
        remote_node_id: Optional[str] = None
        try:
            async for raw in websocket:
                try:
                    msg = NetworkMessage.from_json(raw)
                except Exception as err:
                    logger.warning(f"Malformed message received: {err}")
                    continue

                ok, why = self._authentic(msg)
                if not ok:
                    logger.warning(f"Authentication failed for sender '{msg.sender}': {why}")
                    await self._refuse(websocket, 4001, why)
                    break

                # A connection speaks for exactly one node: the one in its handshake.
                if remote_node_id is None and msg.msg_type != MessageType.HANDSHAKE:
                    logger.warning(f"Message from '{msg.sender}' before handshake")
                    await self._refuse(websocket, 4002, "Handshake required")
                    break
                if remote_node_id is not None and msg.sender != remote_node_id:
                    logger.warning(f"Connection for '{remote_node_id}' sent a message as '{msg.sender}'")
                    await self._refuse(websocket, 4002, "Sender does not match connection")
                    break

                if not self._first_time(msg):
                    logger.warning(f"Replayed message '{msg.msg_id}' from '{msg.sender}' dropped")
                    continue

                if msg.msg_type == MessageType.HANDSHAKE:
                    if remote_node_id is not None:
                        continue
                    if msg.sender == "coordinator" or (
                        msg.sender in self.connections and self.connections[msg.sender] is not websocket
                    ):
                        logger.warning(f"Refusing second connection for '{msg.sender}'")
                        await self._refuse(websocket, 4009, "Node id already connected")
                        break
                    candidate = msg.sender
                    weight = self._weight_for(candidate, msg.payload.get("weight", 1.0))

                    if self.registry_client is not None:
                        eligible, reason = self.registry_client.verify_agent_eligibility(candidate)
                        if not eligible:
                            logger.warning(f"Rejecting ineligible peer '{candidate}': {reason}")
                            rej_msg = NetworkMessage(
                                msg_id=_new_msg_id("rej"),
                                msg_type=MessageType.REJECT,
                                sender="coordinator",
                                payload={"error": "INELIGIBLE_VALIDATOR", "reason": reason},
                            )
                            self._sign(rej_msg)
                            try:
                                await websocket.send(rej_msg.to_json())
                            except Exception:
                                pass
                            await self._refuse(websocket, 4003, reason)
                            break

                    remote_node_id = candidate
                    previous = self.peers.get(remote_node_id)
                    self.peers[remote_node_id] = PeerInfo(
                        node_id=remote_node_id,
                        weight=weight,
                        connected_at=time.time(),
                        last_seen=time.time(),
                        status="SLASHED" if previous and previous.status == "SLASHED" else "HEALTHY",
                    )
                    self.connections[remote_node_id] = websocket
                    ack = NetworkMessage(
                        msg_id=_new_msg_id("ack"),
                        msg_type=MessageType.HANDSHAKE_ACK,
                        sender="coordinator",
                        payload={"status": "CONNECTED", "quorum_ratio": self.quorum_ratio, "weight": weight},
                    )
                    self._sign(ack)
                    await websocket.send(ack.to_json())

                elif msg.msg_type == MessageType.HEARTBEAT:
                    self.peers[remote_node_id].last_seen = time.time()
                    ack = NetworkMessage(
                        msg_id=_new_msg_id("hb_ack"),
                        msg_type=MessageType.HEARTBEAT_ACK,
                        sender="coordinator",
                        payload={"server_time": time.time()},
                    )
                    self._sign(ack)
                    await websocket.send(ack.to_json())

                elif msg.msg_type == MessageType.VOTE:
                    round_id = msg.round_id or msg.payload.get("round_id")
                    if round_id and round_id in self._active_rounds:
                        vote = SwarmVote(
                            voter=remote_node_id,
                            proposal_id=msg.payload.get("proposal_id", ""),
                            decision=bool(msg.payload.get("decision", True)),
                            weight=self.peers[remote_node_id].weight,
                            signature=msg.signature,
                            reason=msg.payload.get("reason"),
                            timestamp=msg.timestamp,
                        )
                        self._active_rounds[round_id][remote_node_id] = vote
                        # Check if all active non-slashed peers have voted
                        active_voters = {
                            n for n, p in self.peers.items()
                            if p.status != "SLASHED" and n in self.connections
                        }
                        if active_voters.issubset(set(self._active_rounds[round_id].keys())):
                            event = self._round_events.get(round_id)
                            if event:
                                event.set()

                elif msg.msg_type == MessageType.SYNC_REQ:
                    # Provide state summary to reconnecting worker
                    resp = NetworkMessage(
                        msg_id=_new_msg_id("sync"),
                        msg_type=MessageType.SYNC_RESP,
                        sender="coordinator",
                        payload={
                            "committed_versions": self.coordinator.committed_versions,
                            "slashed_validators": list(self.coordinator.slashed_validators),
                            "recent_rounds": len(self._round_history),
                        },
                    )
                    self._sign(resp)
                    await websocket.send(resp.to_json())

        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            if remote_node_id and self.connections.get(remote_node_id) is websocket:
                del self.connections[remote_node_id]
                peer = self.peers.get(remote_node_id)
                if peer is not None and peer.status != "SLASHED":
                    peer.status = "DISCONNECTED"

    async def broadcast(self, message: NetworkMessage, exclude: Optional[str] = None) -> int:
        """Broadcast a message to all active peer connections."""
        self._sign(message)
        raw = message.to_json()
        count = 0
        for node_id, ws in list(self.connections.items()):
            if exclude and node_id == exclude:
                continue
            try:
                await ws.send(raw)
                count += 1
            except Exception as e:
                logger.debug(f"Failed sending broadcast to {node_id}: {e}")
        return count

    async def broadcast_proposal(
        self,
        proposal: SwarmProposal,
        timeout: float = 3.0,
    ) -> SwarmConsensusResult:
        """
        Broadcast a proposal to all connected validators, collect remote votes,
        evaluate BFT quorum and OCC constraints, and dispatch commit/reject messages.
        """
        start_time = time.time()
        round_id = f"rnd_{int(start_time*1000)}"

        self._active_rounds[round_id] = {}
        round_event = asyncio.Event()
        self._round_events[round_id] = round_event

        # 1. Broadcast Proposal message
        msg = NetworkMessage(
            msg_id=_new_msg_id("prop"),
            msg_type=MessageType.PROPOSAL,
            sender="coordinator",
            round_id=round_id,
            payload={
                "round_id": round_id,
                "proposal": serialize_proposal(proposal),
            },
        )
        await self.broadcast(msg)

        # 2. Wait for votes up to timeout
        try:
            await asyncio.wait_for(round_event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            pass

        # 3. Assemble votes and validator weights
        votes_dict = self._active_rounds.pop(round_id, {})
        self._round_events.pop(round_id, None)

        votes: List[SwarmVote] = list(votes_dict.values())
        validators: Dict[str, float] = {
            peer_id: peer.weight
            for peer_id, peer in self.peers.items()
            if peer.status != "SLASHED"
        }

        # 4. Execute atomic BFT consensus evaluation
        result = self.coordinator.run_consensus_round(
            proposal=proposal,
            votes=votes,
            validators=validators,
        )

        # 5. Broadcast slash notices if any equivocations occurred
        for slashed in result.equivocations:
            if slashed in self.peers:
                self.peers[slashed].status = "SLASHED"
            slash_msg = NetworkMessage(
                msg_id=_new_msg_id("slash"),
                msg_type=MessageType.SLASH,
                sender="coordinator",
                round_id=round_id,
                payload={
                    "slashed_validator": slashed,
                    "reason": "Equivocation double voting",
                    "slashing_receipts": result.slashing_receipts,
                },
            )
            await self.broadcast(slash_msg)

        # 6. Broadcast Commit or Reject result
        outcome_type = MessageType.COMMIT if result.committed else MessageType.REJECT
        outcome_msg = NetworkMessage(
            msg_id=_new_msg_id("res"),
            msg_type=outcome_type,
            sender="coordinator",
            round_id=round_id,
            payload={
                "round_id": round_id,
                "proposal_id": proposal.proposal_id,
                "committed": result.committed,
                "quorum_reached": result.quorum_reached,
                "applied_files": result.applied_files,
                "conflicts": result.conflicts,
            },
        )
        await self.broadcast(outcome_msg)

        self._round_history.append(result)
        return result


class DistributedSwarmNode:
    """
    Worker or Validator node that connects to a DistributedCoordinator over WebSockets,
    receives proposals, verifies local constraints, and casts signed votes.
    """

    def __init__(
        self,
        node_id: str,
        coordinator_url: str,
        secret: str = "",
        weight: float = 1.0,
        vote_callback: Optional[Callable[[SwarmProposal], Tuple[bool, Optional[str]]]] = None,
        identity_key: Optional[PrivateKeyLike] = None,
        coordinator_key: Optional[PublicKeyLike] = None,
    ) -> None:
        """
        Pass identity_key (this node's Ed25519 private key) and coordinator_key
        (the coordinator's Ed25519 public key) to sign with a per-node identity
        and accept only messages the coordinator signed.
        """
        self.node_id = node_id
        self.coordinator_url = coordinator_url
        self.secret = secret
        self.weight = weight
        self.vote_callback = vote_callback
        if (identity_key is None) != (coordinator_key is None):
            raise ValueError("identity_key and coordinator_key must be given together")
        self.identity_key = load_private_key(identity_key) if identity_key is not None else None
        self.coordinator_key = load_public_key(coordinator_key) if coordinator_key is not None else None
        self._seen_ids = _SeenIds()

        self.ws: Optional[Any] = None
        self._running = False
        self._connected = False
        self.received_proposals: List[SwarmProposal] = []
        self.received_commits: List[str] = []
        self.slashed = False

    @property
    def is_connected(self) -> bool:
        return self._connected and self.ws is not None

    def _sign(self, message: NetworkMessage) -> None:
        if self.identity_key is not None:
            message.sign_ed25519(self.identity_key)
        else:
            message.sign(self.secret)

    def _accept(self, msg: NetworkMessage) -> bool:
        """True if msg really comes from the coordinator and is new."""
        if msg.sender != "coordinator":
            return False
        if self.coordinator_key is not None:
            if not msg.verify_ed25519(self.coordinator_key) or not msg.is_fresh():
                return False
        elif self.secret and not msg.verify(self.secret):
            return False
        return self._seen_ids.add(msg.msg_id)

    async def connect(self) -> bool:
        """Connect to the coordinator and send initial handshake."""
        try:
            self.ws = await websockets.connect(self.coordinator_url)
            self._running = True

            handshake = NetworkMessage(
                msg_id=_new_msg_id("hs"),
                msg_type=MessageType.HANDSHAKE,
                sender=self.node_id,
                payload={"weight": self.weight},
            )
            self._sign(handshake)
            await self.ws.send(handshake.to_json())

            # Read handshake ack with timeout
            raw_ack = await asyncio.wait_for(self.ws.recv(), timeout=2.0)
            ack = NetworkMessage.from_json(raw_ack)
            if ack.msg_type == MessageType.HANDSHAKE_ACK and self._accept(ack):
                self._connected = True
                return True
            await self.disconnect()
        except Exception as e:
            logger.warning(f"Connection to coordinator failed: {e}")
            self._connected = False
        return False

    async def disconnect(self) -> None:
        """Disconnect cleanly from coordinator."""
        self._running = False
        self._connected = False
        if self.ws:
            try:
                await self.ws.close()
            except Exception:
                pass
            self.ws = None

    async def send_vote(
        self,
        round_id: str,
        proposal_id: str,
        decision: bool,
        reason: Optional[str] = None,
    ) -> None:
        """Cast and dispatch a signed vote to the coordinator."""
        if not self.ws or not self._connected:
            raise RuntimeError("Cannot vote while disconnected")

        vote_msg = NetworkMessage(
            msg_id=_new_msg_id("vote"),
            msg_type=MessageType.VOTE,
            sender=self.node_id,
            round_id=round_id,
            payload={
                "round_id": round_id,
                "proposal_id": proposal_id,
                "decision": decision,
                "weight": self.weight,
                "reason": reason,
            },
        )
        self._sign(vote_msg)
        await self.ws.send(vote_msg.to_json())

    async def send_heartbeat(self) -> None:
        """Send a heartbeat ping to coordinator."""
        if not self.ws or not self._connected:
            return
        hb = NetworkMessage(
            msg_id=_new_msg_id("hb"),
            msg_type=MessageType.HEARTBEAT,
            sender=self.node_id,
        )
        self._sign(hb)
        await self.ws.send(hb.to_json())

    async def listen_one(self, timeout: Optional[float] = None) -> Optional[NetworkMessage]:
        """Receive and process a single message from coordinator."""
        if not self.ws or not self._connected:
            return None
        try:
            if timeout is not None:
                raw = await asyncio.wait_for(self.ws.recv(), timeout=timeout)
            else:
                raw = await self.ws.recv()
            msg = NetworkMessage.from_json(raw)

            if not self._accept(msg):
                return None

            if msg.msg_type == MessageType.PROPOSAL:
                raw_prop = msg.payload.get("proposal", {})
                proposal = deserialize_proposal(raw_prop)
                self.received_proposals.append(proposal)

                # Automatic voting evaluation if callback registered
                round_id = msg.round_id or msg.payload.get("round_id", "")
                if self.vote_callback and round_id:
                    decision, reason = self.vote_callback(proposal)
                    await self.send_vote(
                        round_id=round_id,
                        proposal_id=proposal.proposal_id,
                        decision=decision,
                        reason=reason,
                    )

            elif msg.msg_type == MessageType.COMMIT:
                self.received_commits.append(msg.payload.get("proposal_id", ""))

            elif msg.msg_type == MessageType.SLASH:
                if msg.payload.get("slashed_validator") == self.node_id:
                    self.slashed = True

            return msg
        except (asyncio.TimeoutError, websockets.exceptions.ConnectionClosed):
            return None
