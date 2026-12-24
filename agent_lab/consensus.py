"""
agent_lab.consensus: Multi-agent BFT Swarm Consensus Coordinator with
Optimistic Concurrency Control (OCC), on-chain staking validation, and automatic filesystem rollback.
"""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

if TYPE_CHECKING:
    from agent_lab.registry import AnchorAgentRegistryClient


@dataclass
class SwarmProposal:
    """A proposed change set submitted by an autonomous swarm agent."""
    proposal_id: str
    proposer: str
    description: str
    read_set: Dict[str, str] = field(default_factory=dict)   # path -> sha256
    write_set: Dict[str, str] = field(default_factory=dict)  # path -> sha256
    file_mutations: Dict[str, bytes] = field(default_factory=dict)  # path -> content
    zk_receipt: Optional[Dict[str, Any]] = None
    timestamp: float = field(default_factory=time.time)

    def compute_hash(self) -> str:
        payload = f"{self.proposal_id}:{self.proposer}:{sorted(self.read_set.items())}:{sorted(self.write_set.items())}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class SwarmVote:
    """A cryptographic or programmatic vote cast by a validator agent."""
    voter: str
    proposal_id: str
    decision: bool  # True = PRECOMMIT/APPROVE, False = REJECT
    weight: float = 1.0
    signature: Optional[str] = None
    reason: Optional[str] = None
    timestamp: float = field(default_factory=time.time)


@dataclass
class SwarmConsensusResult:
    """Result of a multi-agent BFT swarm consensus round."""
    round_id: str
    proposal_id: str
    committed: bool
    quorum_reached: bool
    approved_weight: float
    total_weight: float
    conflicts: List[str]
    equivocations: List[str]
    applied_files: List[str]
    reverted_files: List[str]
    duration_ms: float
    slashing_receipts: List[Dict[str, Any]] = field(default_factory=list)
    zk_report: Optional[Dict[str, Any]] = None


class SwarmCoordinator:
    """Orchestrates multi-agent consensus, guards atomic disk commits, and verifies on-chain stakes."""

    def __init__(
        self,
        workspace_root: str,
        quorum_ratio: float = 2.0 / 3.0,
        registry_client: Optional[AnchorAgentRegistryClient] = None,
        require_zk_proof: bool = False,
        zk_constraints: Optional[Any] = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.quorum_ratio = quorum_ratio
        self.registry_client = registry_client
        self.require_zk_proof = require_zk_proof
        self.zk_constraints = zk_constraints
        self.committed_versions: Dict[str, str] = {}  # path -> sha256
        self.slashed_validators: Set[str] = set()

    def resolve_in_workspace(self, rel_path: str) -> Optional[Path]:
        """Resolve rel_path under the workspace root, or None if it would escape it.

        Rejects absolute paths, '..' traversal and symlinks that point outside the
        workspace, since proposals come from untrusted swarm agents.
        """
        try:
            candidate = (self.workspace_root / rel_path).resolve()
        except (OSError, RuntimeError, ValueError):
            return None
        if candidate == self.workspace_root or not candidate.is_relative_to(self.workspace_root):
            return None
        return candidate

    def _version_key(self, rel_path: str) -> str:
        """The workspace relative POSIX path that rel_path names.

        Committed versions are keyed by this, so 'a.txt', './a.txt' and
        'sub/../a.txt' are one file for conflict detection.
        """
        resolved = self.resolve_in_workspace(rel_path)
        if resolved is None:
            return rel_path
        return resolved.relative_to(self.workspace_root).as_posix()

    def hash_file(self, path: Path) -> Optional[str]:
        """Compute SHA-256 hash of a file on disk."""
        if not path.is_file():
            return None
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def _commit_mutations(self, mutations: Dict[str, bytes]) -> List[str]:
        """Write every mutation or none of them.

        Each file is first written to a temporary file beside its target. Only
        when all of them are staged are they renamed into place, so a failure
        part way (a full disk, a permission error) leaves the workspace as it
        was instead of half changed.
        """
        staged: List[Tuple[str, Path, str, str]] = []  # rel_path, target, tmp, sha256
        try:
            for rel_path, content in mutations.items():
                target = self.resolve_in_workspace(rel_path)
                if target is None:  # unreachable: unsafe paths are rejected as conflicts above
                    raise RuntimeError(f"Refusing to write outside workspace: {rel_path}")
                target.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp")
                with os.fdopen(fd, "wb") as fh:
                    fh.write(content)
                staged.append((rel_path, target, tmp_name, hashlib.sha256(content).hexdigest()))
        except BaseException:
            for _, _, tmp_name, _ in staged:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
            raise

        applied: List[str] = []
        for rel_path, target, tmp_name, new_hash in staged:
            os.replace(tmp_name, target)
            self.committed_versions[self._version_key(rel_path)] = new_hash
            applied.append(rel_path)
        return applied

    def run_consensus_round(
        self,
        proposal: SwarmProposal,
        votes: List[SwarmVote],
        validators: Dict[str, float],  # validator_id -> weight
    ) -> SwarmConsensusResult:
        """Execute a 2-phase BFT consensus round over a proposed change set."""
        start_time = time.time()
        round_id = f"rnd_{int(start_time*1000)}"

        # 0. On-Chain Stake and Eligibility Filtering
        # A validator needs a positive, finite weight. A negative weight would
        # shrink the total and let fewer approvals reach quorum; NaN or infinity
        # would make the ratio meaningless.
        active_validators = {
            v_id: float(weight)
            for v_id, weight in validators.items()
            if isinstance(weight, (int, float))
            and not isinstance(weight, bool)
            and math.isfinite(weight)
            and weight > 0
        }
        if self.registry_client is not None:
            filtered_validators: Dict[str, float] = {}
            for v_id, weight in active_validators.items():
                eligible, _ = self.registry_client.verify_agent_eligibility(v_id)
                if eligible:
                    filtered_validators[v_id] = weight
            active_validators = filtered_validators

        # 1. Detect Equivocations (double voting by the same validator)
        equivocations: List[str] = []
        slashing_receipts: List[Dict[str, Any]] = []
        seen_votes: Dict[str, SwarmVote] = {}
        valid_votes: List[SwarmVote] = []

        for vote in votes:
            if vote.voter in self.slashed_validators:
                continue

            # A vote only counts for the proposal it was cast on; otherwise a vote
            # from an earlier round could be replayed to approve a different change.
            if vote.proposal_id != proposal.proposal_id:
                continue

            # If registry client is active, check voter eligibility
            if self.registry_client is not None:
                eligible, _ = self.registry_client.verify_agent_eligibility(vote.voter)
                if not eligible:
                    continue

            if vote.voter in seen_votes:
                prev_vote = seen_votes[vote.voter]
                if prev_vote.decision != vote.decision:
                    equivocations.append(vote.voter)
                    self.slashed_validators.add(vote.voter)

                    # Submit slashing proof to Solana Anchor registry
                    if self.registry_client is not None:
                        try:
                            from agent_lab.registry import SlashingProof
                            reporter = proposal.proposer if proposal.proposer != vote.voter else "coordinator"
                            # Ensure reporter is registered for reward distribution
                            if reporter not in self.registry_client.agents:
                                self.registry_client.register_agent(
                                    pubkey=reporter,
                                    name="Consensus Reporter",
                                    initial_stake=self.registry_client.min_stake_lamports,
                                )
                            proof = SlashingProof(
                                offender_pubkey=vote.voter,
                                reporter_pubkey=reporter,
                                proposal_id=proposal.proposal_id,
                                vote_a_decision=prev_vote.decision,
                                vote_a_sig=prev_vote.signature or f"sig_{vote.voter}_a",
                                vote_b_decision=vote.decision,
                                vote_b_sig=vote.signature or f"sig_{vote.voter}_b",
                            )
                            receipt = self.registry_client.submit_slashing_proof(proof)
                            slashing_receipts.append(receipt.to_dict())
                        except Exception:
                            pass
                # A repeated vote with the same decision is ignored so a validator's
                # weight is counted at most once per round.
                continue
            seen_votes[vote.voter] = vote
            valid_votes.append(vote)

        # 2. Compute BFT Quorum
        total_weight = sum(w for v, w in active_validators.items() if v not in self.slashed_validators)
        approved_weight = sum(
            active_validators.get(v.voter, 1.0)
            for v in valid_votes
            if v.decision and v.voter in active_validators and v.voter not in self.slashed_validators
        )

        # The tolerance only absorbs floating point error (2 of 3 equal weights
        # against a 2/3 ratio); it used to be 0.005, which let a round with
        # 0.662 of the weight pass a 2/3 quorum.
        quorum_reached = total_weight > 0 and (approved_weight / total_weight) >= (self.quorum_ratio - 1e-9)

        # 3. Path Confinement and Optimistic Concurrency Control (OCC) Check
        conflicts: List[str] = []
        unsafe_paths = sorted(
            {p for p in [*proposal.read_set, *proposal.write_set, *proposal.file_mutations]
             if self.resolve_in_workspace(p) is None}
        )
        for rel_path in unsafe_paths:
            conflicts.append(f"UNSAFE_PATH: '{rel_path}' resolves outside the workspace root")

        for rel_path, expected_hash in proposal.read_set.items():
            if rel_path in unsafe_paths:
                continue
            current_committed = self.committed_versions.get(self._version_key(rel_path))
            disk_path = self.resolve_in_workspace(rel_path)
            current_disk = self.hash_file(disk_path)

            if current_committed and current_committed != expected_hash:
                conflicts.append(f"OCC write-write conflict on '{rel_path}': expected {expected_hash[:8]}, committed {current_committed[:8]}")
            elif current_disk and current_disk != expected_hash and rel_path not in proposal.write_set:
                conflicts.append(f"OCC disk-drift conflict on '{rel_path}': expected {expected_hash[:8]}, disk {current_disk[:8]}")
            elif current_disk is None and not current_committed and expected_hash:
                # The proposal was built on a version of this file that is gone.
                conflicts.append(f"OCC missing-file conflict on '{rel_path}': expected {expected_hash[:8]}, file no longer exists")

        # The write set is what validators see; the mutations are what gets
        # written. Any hash the write set declares must match the content.
        for rel_path in sorted(proposal.write_set):
            if rel_path in unsafe_paths:
                continue
            declared = proposal.write_set[rel_path]
            if rel_path not in proposal.file_mutations:
                conflicts.append(f"WRITE_SET_MISMATCH: '{rel_path}' is declared in the write set but has no content")
                continue
            actual = hashlib.sha256(proposal.file_mutations[rel_path]).hexdigest()
            if declared != actual:
                conflicts.append(
                    f"WRITE_SET_MISMATCH: '{rel_path}' content hashes to {actual[:8]}, write set declares {str(declared)[:8]}"
                )

        # 4. Zero-Knowledge Trajectory Verification (ZK-Guarded Consensus)
        zk_report: Optional[Dict[str, Any]] = None
        if self.require_zk_proof:
            from agent_lab.zk import ZKTrajectoryEngine, ZKTrajectoryReceipt
            if not proposal.zk_receipt:
                conflicts.append("MISSING_ZK_PROOF: Proposal lacks mandatory zero-knowledge trajectory execution receipt.")
            else:
                try:
                    zk_receipt_obj = ZKTrajectoryReceipt.from_dict(proposal.zk_receipt)
                    # The receipt must be for this proposal: its session ID is the
                    # proposal ID, so one receipt cannot back several proposals.
                    report = ZKTrajectoryEngine.verify_receipt(
                        zk_receipt_obj,
                        constraints=self.zk_constraints,
                        expected_session_id=proposal.proposal_id,
                    )
                    zk_report = report.to_dict()
                    if not report.is_valid:
                        conflicts.append(f"INVALID_ZK_PROOF: {report.error_message or 'Receipt validation failed.'}")
                except Exception as e:
                    conflicts.append(f"CORRUPT_ZK_PROOF: Failed to parse or verify zk receipt: {str(e)}")

        # 5. Atomic Commit or Revert
        committed = False
        applied_files: List[str] = []
        reverted_files: List[str] = []

        if quorum_reached and not conflicts and not equivocations:
            applied_files = self._commit_mutations(proposal.file_mutations)
            committed = True
        else:
            # Revert any proposed writes (safety rollback)
            reverted_files = list(proposal.file_mutations.keys())

        duration_ms = (time.time() - start_time) * 1000.0

        return SwarmConsensusResult(
            round_id=round_id,
            proposal_id=proposal.proposal_id,
            committed=committed,
            quorum_reached=quorum_reached,
            approved_weight=approved_weight,
            total_weight=total_weight,
            conflicts=conflicts,
            equivocations=equivocations,
            applied_files=applied_files,
            reverted_files=reverted_files,
            duration_ms=round(duration_ms, 2),
            slashing_receipts=slashing_receipts,
            zk_report=zk_report,
        )
