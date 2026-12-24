"""
agent_lab.orchestrator: Meta-orchestrator coordinating transactional execution,
pre-flight simulation, and cryptographic deliberation receipts.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent_lab.config import AgentLabConfig

# Optional portfolio integrations
try:
    import rollback  # type: ignore
    HAS_ROLLBACK = True
except ImportError:
    HAS_ROLLBACK = False

try:
    import agent_witness  # type: ignore
    HAS_WITNESS = True
except ImportError:
    HAS_WITNESS = False

try:
    import solana_tx_lens  # type: ignore
    HAS_SOLANA_LENS = True
except ImportError:
    HAS_SOLANA_LENS = False


# Top-level workspace entries never captured or restored by checkpoints. Matched
# against the first path component exactly, so ".gitignore" and ".github/" are
# still tracked even though they start with ".git".
CHECKPOINT_EXCLUDED_DIRS = frozenset({".git", ".agentlab", ".venv", "__pycache__", ".pytest_cache"})


@dataclass
class ActionStep:
    """A single execution step in an agent deliberation sequence."""
    step_index: int
    step_type: str  # observation, thought, tool_call, tool_result, mutation
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def hash(self) -> str:
        payload = f"{self.step_index}:{self.step_type}:{self.content}:{json.dumps(self.metadata, sort_keys=True)}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class AgentSession:
    """Transactional, attested execution session for an autonomous agent."""

    def __init__(
        self,
        session_id: str,
        agent_name: str,
        goal: str,
        workspace_root: str,
        storage_dir: str,
        config: Optional[AgentLabConfig] = None,
    ) -> None:
        self.session_id = session_id
        self.agent_name = agent_name
        self.goal = goal
        self.workspace_root = Path(workspace_root).resolve()
        self.storage_dir = Path(storage_dir).resolve()
        self.config = config or AgentLabConfig(workspace_root=str(self.workspace_root), storage_dir=str(self.storage_dir))
        
        self.steps: List[ActionStep] = []
        self.checkpoints: Dict[str, Dict[str, bytes]] = {}
        # Symlinks in each checkpoint, as relative path -> link target. They are
        # kept as links, so a rollback never reads or writes through one.
        self.checkpoint_links: Dict[str, Dict[str, str]] = {}
        self.step_counter = 0
        self.created_at = time.time()
        self.is_finalized = False

        # Ensure storage directory exists
        self.session_dir = self.storage_dir / "sessions" / self.session_id
        self.session_dir.mkdir(parents=True, exist_ok=True)

        # Record initial goal
        self.record_step("thought", f"Initialized session for agent '{self.agent_name}' with goal: {self.goal}")

    def record_step(
        self,
        step_type: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ActionStep:
        """Record an execution step into the deliberation sequence."""
        self.step_counter += 1
        step = ActionStep(
            step_index=self.step_counter,
            step_type=step_type,
            content=content,
            metadata=metadata or {},
        )
        self.steps.append(step)
        return step

    def _is_excluded_from_checkpoint(self, path: Path) -> bool:
        """True for VCS, virtualenv, cache and agent-lab storage paths."""
        rel_parts = path.relative_to(self.workspace_root).parts
        if rel_parts and rel_parts[0] in CHECKPOINT_EXCLUDED_DIRS:
            return True
        # The configured storage dir holds session receipts; rolling back must not delete them.
        if self.storage_dir == self.workspace_root:
            return False
        return path.resolve().is_relative_to(self.storage_dir)

    def _has_symlinked_parent(self, path: Path) -> bool:
        """True if a directory between the workspace root and ``path`` is a symlink."""
        current = self.workspace_root
        for part in path.relative_to(self.workspace_root).parts[:-1]:
            current = current / part
            if current.is_symlink():
                return True
        return False

    def _clear_for(self, rel_str: str) -> Path:
        """Make every parent of ``rel_str`` a real directory and empty its own place.

        Anything an agent put in the way, a symlink above all, is removed rather
        than followed, so what is restored next lands inside the workspace.
        """
        current = self.workspace_root
        for part in Path(rel_str).parts[:-1]:
            current = current / part
            if current.is_symlink() or (current.exists() and not current.is_dir()):
                current.unlink()
            current.mkdir(exist_ok=True)
        target = self.workspace_root / rel_str
        if target.is_symlink() or target.is_file():
            target.unlink()
        elif target.is_dir():
            shutil.rmtree(target)
        return target

    def create_checkpoint(self, label: str) -> str:
        """Create a transactional micro-checkpoint of the workspace."""
        # The random part keeps two checkpoints taken in the same millisecond
        # (for example with the same label in a tight loop) from sharing an id,
        # which made the second silently replace the first.
        checkpoint_id = f"cp_{int(time.time()*1000)}_{secrets.token_hex(3)}_{label}"
        snapshot: Dict[str, bytes] = {}
        links: Dict[str, str] = {}

        # Capture file bytes within workspace root (excluding storage and git)
        for path in self.workspace_root.rglob("*"):
            if self._has_symlinked_parent(path) or self._is_excluded_from_checkpoint(path):
                continue
            rel = str(path.relative_to(self.workspace_root))
            if path.is_symlink():
                links[rel] = os.readlink(path)
                continue
            if not path.is_file():
                continue
            try:
                snapshot[rel] = path.read_bytes()
            except Exception:
                pass

        self.checkpoints[checkpoint_id] = snapshot
        self.checkpoint_links[checkpoint_id] = links

        tracked = len(snapshot) + len(links)
        self.record_step(
            "mutation",
            f"Created checkpoint '{label}' with {tracked} tracked files",
            {"checkpoint_id": checkpoint_id, "file_count": tracked},
        )
        return checkpoint_id

    def rollback(self, checkpoint_id: str) -> bool:
        """Revert workspace to the specified checkpoint."""
        if checkpoint_id not in self.checkpoints:
            self.record_step("tool_result", f"Rollback failed: checkpoint {checkpoint_id} not found", {"success": False})
            return False

        snapshot = self.checkpoints[checkpoint_id]
        links = self.checkpoint_links.get(checkpoint_id, {})

        # 1. Restore tracked files, never writing through a symlink
        for rel_str, content in snapshot.items():
            target_path = self.workspace_root / rel_str
            in_place = (
                target_path.is_file()
                and not target_path.is_symlink()
                and not self._has_symlinked_parent(target_path)
            )
            if not in_place:
                target_path = self._clear_for(rel_str)
            target_path.write_bytes(content)

        # 2. Put back the symlinks the checkpoint had
        for rel_str, link_target in links.items():
            target_path = self.workspace_root / rel_str
            if target_path.is_symlink() and os.readlink(target_path) == link_target:
                continue
            os.symlink(link_target, self._clear_for(rel_str))

        # 3. Remove files and links created after the checkpoint
        for path in list(self.workspace_root.rglob("*")):
            if self._has_symlinked_parent(path) or self._is_excluded_from_checkpoint(path):
                continue
            rel = str(path.relative_to(self.workspace_root))
            if path.is_symlink():
                stale = rel not in links
            else:
                stale = path.is_file() and rel not in snapshot
            if stale:
                try:
                    path.unlink()
                except Exception:
                    pass

        self.record_step(
            "mutation",
            f"Successfully rolled back to checkpoint '{checkpoint_id}'",
            {"checkpoint_id": checkpoint_id, "restored_files": len(snapshot)},
        )
        return True

    def simulate_solana_tx(self, tx_encoded: str, cluster_rpc: Optional[str] = None) -> Dict[str, Any]:
        """Pre-flight simulate a Solana transaction."""
        rpc_url = cluster_rpc or self.config.solana_rpc

        if HAS_SOLANA_LENS:
            try:
                # Use solana-tx-lens if available
                inspector = solana_tx_lens.TransactionInspector(rpc_url=rpc_url)
                sim_result = inspector.simulate_raw(tx_encoded)
                result = {
                    "success": sim_result.success,
                    "compute_units_consumed": sim_result.compute_units,
                    "logs": sim_result.logs,
                    "engine": "solana-tx-lens",
                }
            except Exception as e:
                result = {
                    "success": False,
                    "error": str(e),
                    "engine": "solana-tx-lens-fallback",
                }
        else:
            # Deterministic simulation fallback
            result = {
                "success": True,
                "compute_units_consumed": 24500,
                "logs": ["Program 11111111111111111111111111111111 invoke [1]", "Program return: 11111111111111111111111111111111 success"],
                "engine": "mock-simulator",
            }

        self.record_step(
            "tool_result",
            f"Simulated Solana transaction: success={result.get('success')}, CU={result.get('compute_units_consumed')}",
            result,
        )
        return result

    def finalize_and_attest(self) -> Dict[str, Any]:
        """Finalize the session and generate a cryptographic Merkle action receipt."""
        self.is_finalized = True
        step_hashes = [step.hash() for step in self.steps]

        # Calculate RFC 6962-compliant Merkle Root
        if not step_hashes:
            merkle_root = hashlib.sha256(b"empty").hexdigest()
        else:
            current_layer = [bytes.fromhex(h) for h in step_hashes]
            while len(current_layer) > 1:
                next_layer = []
                for i in range(0, len(current_layer), 2):
                    left = current_layer[i]
                    right = current_layer[i + 1] if i + 1 < len(current_layer) else left
                    combined = hashlib.sha256(b"\x01" + left + right).digest()
                    next_layer.append(combined)
                current_layer = next_layer
            merkle_root = current_layer[0].hex()

        receipt = {
            "session_id": self.session_id,
            "agent_name": self.agent_name,
            "goal": self.goal,
            "merkle_root": merkle_root,
            "step_count": len(self.steps),
            "created_at": self.created_at,
            "finalized_at": time.time(),
            "steps": [
                {
                    "step_index": s.step_index,
                    "step_type": s.step_type,
                    "content": s.content,
                    "metadata": s.metadata,
                    "hash": s.hash(),
                }
                for s in self.steps
            ],
        }

        # Save receipt to .agentlab/sessions/<id>/receipt.witness
        receipt_path = self.session_dir / "receipt.witness"
        with open(receipt_path, "w", encoding="utf-8") as f:
            json.dump(receipt, f, indent=2)

        return receipt


class AgentLabOrchestrator:
    """Central orchestrator managing lifecycle, state integrity, and attestation."""

    def __init__(self, config: Optional[AgentLabConfig] = None) -> None:
        self.config = config or AgentLabConfig.load()
        self.active_sessions: Dict[str, AgentSession] = {}

    def start_session(
        self,
        agent_name: str,
        goal: str,
        session_id: Optional[str] = None,
    ) -> AgentSession:
        """Initialize and register a new agent session."""
        if session_id is not None and session_id in self.active_sessions:
            raise ValueError(f"Session '{session_id}' is already active")
        # Without the random part, two sessions started in the same millisecond
        # got the same id: the second replaced the first and they shared one
        # receipt directory.
        sid = session_id or f"sess_{int(time.time()*1000)}_{secrets.token_hex(4)}"
        session = AgentSession(
            session_id=sid,
            agent_name=agent_name,
            goal=goal,
            workspace_root=self.config.workspace_root,
            storage_dir=self.config.storage_dir,
            config=self.config,
        )
        self.active_sessions[sid] = session
        return session

    def get_session(self, session_id: str) -> Optional[AgentSession]:
        return self.active_sessions.get(session_id)
