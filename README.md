# agent-lab

> **Unified Autonomous AI Agent Safety Orchestrator, BFT Swarm Consensus Coordinator, and Evaluation Benchmark Harness.**

[![CI](https://github.com/devsoniclk/agent-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/devsoniclk/agent-lab/actions/workflows/ci.yml)
[![Security Scan](https://github.com/devsoniclk/agent-lab/actions/workflows/security.yml/badge.svg)](https://github.com/devsoniclk/agent-lab/actions/workflows/security.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

---

## 1. Problem Being Solved

As autonomous AI agents evolve from read-only assistants into multi-agent swarms that mutate file systems, write code, interact with financial APIs, and execute smart contract transactions, developers face four critical vulnerabilities:

1. **Irreversible Workspace Corruption:** A hallucinated refactor or broken dependency update mutates 15 files, leaving git working trees dirty and requiring manual untangling.
2. **Uncoordinated Multi-Agent Race Conditions:** Multiple parallel coding agents overwrite the same files simultaneously without isolation or serializability guarantees.
3. **Opaque Blockchain Execution Failures:** Agents broadcast on-chain transactions without pre-flight simulation, burning gas or failing due to unverified multisig signatures.
4. **Code Quality Regressions:** Agents generate syntactically broken code or introduce regressions that bypass manual inspection.

---

## 2. Why Existing Solutions Are Insufficient

| Approach | Fundamental Limitations |
| :--- | :--- |
| **Traditional Git Reset (`git reset --hard`)** | Destructive; wipes uncommitted work across entire repositories, lacks per-tool-call savepoint granularity, and cannot be invoked safely by agents without risk of catastrophic data loss. |
| **Heavy Docker / VM Sandboxes** | High cold-start overhead (>5s), require root/daemon privileges, and introduce complex volume synchronization issues for interactive coding. |
| **Framework-Level Agent Swarms (CrewAI, AutoGen)** | Focus exclusively on LLM prompt orchestration; provide zero transactional disk safety, no Byzantine fault tolerance, and no cryptographic action receipts. |
| **Centralized Logging (JSONL / ELK)** | Vulnerable to tampering; provides no cryptographic proof that an action was executed by an authorized agent following approved policies. |

---

## 3. Product Overview

`agent-lab` is the unified meta-orchestrator and safety harness uniting the `devsoniclk` open-source agent infrastructure:
- **Transactional Copy-on-Write Rollback** (powered by [`devsoniclk/rollback`](https://github.com/devsoniclk/rollback))
- **Pre-Flight Solana Transaction Simulation & Priority Fee Optimization** (powered by [`devsoniclk/solana-tx-lens`](https://github.com/devsoniclk/solana-tx-lens))
- **Cryptographic Merkle Action Receipts & BFT Consensus** (powered by [`devsoniclk/agent-witness`](https://github.com/devsoniclk/agent-witness))
- **Autonomous Benchmark & Evaluation Harness**: Implements Chen et al.'s unbiased Pass@k estimator, deterministic AST verification, and regression tracking.

---

## 4. Architecture Diagram

```mermaid
flowchart TD
    subgraph Swarm ["Autonomous Agent Swarm"]
        W1["Worker Agent 1"]
        W2["Worker Agent 2"]
        Val["Validator Agent"]
    end

    subgraph MetaOrchestrator ["Agent-Lab Meta-Orchestrator"]
        Session["AgentSession Lifecycle"]
        COW["CoW Micro-Checkpoints (rollback)"]
        Merkle["RFC 6962 Merkle Receipts (agent-witness)"]
        Sim["Solana Pre-Flight Simulation (solana-tx-lens)"]
    end

    subgraph ConsensusEngine ["Swarm BFT Consensus & OCC"]
        OCC["Optimistic Concurrency Control"]
        Quorum["2-Phase BFT Quorum (2/3 W)"]
        Slashing["Equivocation Detector"]
        Commit["Atomic Commit / Rollback"]
    end

    subgraph EvalHarness ["Evaluation & Regression Pipeline"]
        AST["AST Syntax & Complexity Verifier"]
        PassK["Pass@k Unbiased Estimator"]
        Gate["Regression CI Gate"]
    end

    W1 --> Session
    W2 --> Session
    Session --> COW
    Session --> Merkle
    Session --> Sim
    Session --> OCC
    OCC --> Quorum
    Quorum --> Slashing
    Slashing --> Commit
    Commit --> AST
    AST --> PassK
    PassK --> Gate
```

---

## 5. Feature List

- **Transactional Agent Sessions:** Lightweight in-process micro-checkpoints before tool calls, diff inspection, and sub-millisecond programmatic rollback.
- **BFT Swarm Consensus Engine:** 2-phase Byzantine Fault Tolerant consensus across multi-agent worker swarms with $Q = \lfloor 2W/3 \rfloor + 1$ quorum verification.
- **Optimistic Concurrency Control (OCC):** Fine-grained read-set and write-set conflict detection preventing write-write collisions in parallel coding swarms.
- **Equivocation Slashing:** Real-time detection of conflicting votes by rogue or compromised agents, automatically isolating Byzantine validators.
- **Solana Anchor On-Chain Agent Registry & Economic Slashing:** Decentralized identity and stake-weighted governance (`AnchorAgentRegistryClient`). Features deterministic Program Derived Address (PDA) derivation (`["agent", pubkey]`), minimum stake thresholds, deposit/withdrawal accounting, and cryptographic equivocation slashing (50% burned, 50% reporter bounty, reputation score deduction).
- **Zero-Knowledge Trajectory Execution & Deliberation Verifier (`agent_lab.zk`):** Synthesizes and cryptographically audits succinct zero-knowledge execution receipts for agent deliberation trajectories across RISC Zero (`risc0`) guest ELF and Succinct SP1 (`sp1`) zkVM architectures. Binds session ID, tool counts, action Merkle tree roots, AST code safety flags, and policy constraint adherence into verifiable cryptographic receipts. Supports ZK-guarded swarm consensus rounds.
- **Cross-Agent Unified Benchmark Leaderboard & Pareto Frontier Analysis (`agent_lab.leaderboard`):**
  - Multi-attribute composite scoring (0–100) weighting Pass@1 accuracy (35%), tool selection trajectory F1 (25%), latency efficiency (15%), task token cost (15%), and safety/ZK compliance (10%).
  - Engineering tier classification (`S`, `A`, `B`, `C`, `D`) and Wilson 95% confidence intervals on benchmark pass rates.
  - Non-dominated Pareto frontier calculation identifying cost-optimal models that maximize benchmark quality.
  - Interactive dark-theme HTML report with embedded responsive SVG bar charts (Composite Scores) and 2D scatter plots (Cost vs Quality Pareto Frontier).
- **Multi-Model Token Economics & Swarm Workload Simulator (`TokenEconomicsSimulator`):**
  - Integrated model catalog for frontier and open-weight models (`claude-3-5-sonnet`, `gpt-4o`, `deepseek-coder-v2`, `qwen-2.5-coder-32b`, `llama-3.3-70b`, `gemini-1.5-flash`).
  - Swarm workload simulator projecting token throughput, daily/monthly dollar expenses, and quantitative hybrid routing downgrade savings.
- **Cryptographic Merkle Action Receipts:** Computes RFC 6962-compliant Merkle trees over deliberation steps (Observation -> Thought -> Tool Call -> Action), producing tamper-evident `.witness` files.
- **Pre-Flight Web3 Simulation:** Simulates Solana transactions pre-flight, profiling Compute Units (CU) and decoding custom Anchor errors.
- **Autonomous Evaluation Harness & Trajectory Scoring:**
  - Unbiased Pass@k calculation ($\text{pass@1}, \text{pass@5}, \text{pass@10}$) using numerically stable iterative products with 95% Wilson score confidence intervals.
  - Multi-step tool trajectory evaluator scoring Tool-Selection Precision, Recall, and F1 score against expected tool multisets.
  - Runtime loop/repetition detection (flagging 3+ consecutive redundant invocations) and sequence ordering enforcement (prerequisite vs. dependent tool validation).
  - Deterministic AST syntax parsing, entrypoint validation, and cyclomatic complexity scoring.
  - Automated regression tracking comparing candidate benchmarks against historical baselines.
- **Cross-Agent Telemetry & Live Dashboard:**
  - Real-time aggregation of active sessions, micro-checkpoints, rollbacks, BFT consensus votes, and Solana simulations.
  - Interactive terminal dashboard (`agent-lab telemetry show`) and automated Markdown/JSON export.
- **Distributed WebSocket BFT Swarm Transport:**
  - Full-duplex asynchronous multi-host worker clustering over WebSockets, authenticated with per-node Ed25519 identities or a shared HMAC-SHA256 secret.
  - Each connection is bound to the node id in its handshake, a connected node id cannot be taken over, and repeated message ids are dropped.
  - Automatic peer registration, keepalive heartbeats, disconnection recovery, state synchronization (`SYNC_REQ`/`SYNC_RESP`), and slashing broadcast.
  - Interactive CLI commands (`agent-lab swarm serve`, `agent-lab swarm worker`, `agent-lab swarm broadcast-proposal`).
- **Solana Anchor On-Chain Agent Registry & Slashing:**
  - Decentralized agent identity with deterministic Program Derived Address (PDA) derivation (`["agent", pubkey]`) and Anchor discriminator calculation.
  - Stake-weighted governance and minimum collateral enforcement (`min_stake_lamports = 0.1 SOL`).
  - Cryptographic equivocation slashing engine executing 50% collateral burns and 50% reporter rewards, reputation penalties (-2500 bps), and moving offenders to `JAILED` status.
  - Complete Anchor Program IDL (`ANCHOR_AGENT_REGISTRY_IDL`) with instructions, accounts, and error codes.
  - CLI commands (`agent-lab registry register`, `stake`, `info`, `list`, `slash-proof`, `export-idl`).
- **Adaptive Dynamic Token Rate-Limiter & Cross-Model Router:**
  - High-throughput rolling 60-second sliding-window request (RPM) and token (TPM) governor (`TokenGovernor`).
  - Priority-tiered capacity allowances (`CRITICAL` 1.20x, `HIGH` 1.00x, `NORMAL` 0.85x, `BACKGROUND` 0.65x) and concurrency slot protection.
  - 3-State circuit breakers (`ModelCircuitBreaker`) with automated cooldown recovery, canary probes, and latency SLA violation detection.
  - Cross-model cascade fallback routing (`AdaptiveModelRouter`) with cryptographic receipts and zero-drop failover.
  - Interactive CLI commands (`agent-lab router status`, `route`, `reset-circuit`, `benchmark-resilience`).
- **Cross-Agent Semantic Memory Store & Episodic Vector Index (v0.8.0):**
  - Pure-Python deterministic text embedder using tokenization and multi-ngram feature hashing into unit hyperspheres with zero external dependencies (`SemanticTextEmbedder`).
  - Thread-safe, multi-namespace cross-agent semantic memory store (`CrossAgentMemoryStore`) with granular access boundaries (`PRIVATE`, `SWARM`, `PUBLIC`).
  - Hybrid lexical/dense vector retrieval harmonizing cosine similarity, token overlap, continuous exponential temporal recency decay, and importance weighting.
  - Memory eviction policies (`DECAY`, `LRU`, `LIF`) and full JSON export/import serialization.
  - Interactive CLI commands (`agent-lab memory store`, `search`, `stats`, `evict`, `export`, `import`).
- **Multi-Agent Tournament Arena & Collaborative Swarm Benchmark Harness (v0.9.0):**
  - Deterministic multi-agent Elo rating engine with dynamic K-factors (provisional vs. established) and Wilson score confidence intervals (`EloRatingSystem`).
  - Bradley-Terry Luce iterative maximum likelihood choice estimation for multi-agent skill ranking (`BradleyTerryEstimator`).
  - Unified composite match scoring balancing correctness (50%), AST validity (20%), trajectory rule compliance (15%), and token efficiency (15%).
  - Multi-agent collaborative DAG workflow evaluation harness measuring stage latency, token consumption, BFT consensus rounds, and coordination efficiency (`SwarmWorkflowHarness`).
  - Interactive CLI commands (`agent-lab arena match`, `tournament`, `ratings`, `benchmark-swarm`, `export`, `import`).
- **Unified Fleet Diagnostics & Mission Meta-Orchestrator (`agent_lab.fleet` - v1.0.0 GA):**
  - Instant self-diagnostics across all 6 sub-engines (memory, router, BFT consensus, ZK deliberation, arena, eval) via `agent-lab fleet doctor`.
  - Full-lifecycle multi-agent mission execution combining memory pre-fetch, adaptive model fallback routing, BFT consensus, SP1 zkVM attestation, AST verification, and arena rating updates via `agent-lab fleet run-mission`.
  - Sub-millisecond sequential mission throughput benchmarking via `agent-lab fleet benchmark`.
  - Cryptographically sealed `FleetExecutionReceipt` with verifiable SHA-256 integrity seal.
- **Cross-Repository Portfolio Ecosystem & Unified Fleet Simulation (`agent_lab.portfolio` - v1.1.0):**
  - Seamless auto-discovery and runtime binding across all 4 ecosystem repositories (`rollback`, `solana-tx-lens`, `agent-witness`, `agent-lab`).
  - Ecosystem-wide health diagnostic probes across all 4 repositories via `agent-lab portfolio doctor`.
  - End-to-end multi-agent execution pipeline integrating transactional disk rollback (`rollback` v0.10.0), pre-flight Solana instruction simulation and fee optimization (`solana-tx-lens` v0.10.0), RFC 6962 Merkle tree witnessing and SP1 zkVM attestation (`agent-witness` v0.10.0), and tournament arena scoring (`agent-lab` v1.1.0) via `agent-lab portfolio simulate`.
  - High-throughput ecosystem benchmark suite (> 140 simulations/second) via `agent-lab portfolio benchmark`.
  - Cryptographically sealed `UnifiedPortfolioReceipt` auditing full cross-repository integrity.
- **FastMCP Protocol Integration:** Exposes 47 native tools for Claude Code, OpenBot, Cursor, and custom agent harnesses.

---

## 6. Installation Instructions

### Using pip
```bash
pip install "git+https://github.com/devsoniclk/agent-lab.git"
```

### From Source
```bash
git clone https://github.com/devsoniclk/agent-lab.git
cd agent-lab
pip install -e ".[dev]"
```

---

## 7. Quick-Start Tutorial

### Step 1: Initialize Workspace
```bash
agent-lab init
```

### Step 2: Check Environment Integrations
```bash
agent-lab doctor
```

### Step 3: Run Evaluation Harness & Trajectory Scoring
```bash
# Compute unbiased Pass@1 on 10 samples with 8 passes + 95% Wilson CI
agent-lab eval pass-at-k -n 10 -c 8 -k 1

# Statically verify Python syntax and entry point
agent-lab eval ast-check src/app.py --entry main

# Score agent tool-use trajectory for F1 and infinite loops
agent-lab eval trajectory --trajectory logs/tools.json --expected "checkpoint,write,test"

# Run curated HumanEval benchmark suite
agent-lab eval suite --tasks benchmarks/humaneval_mini.json
```

Each candidate and its tests run in a separate `python -I` process, in an empty
temporary directory, with a minimal environment and a 10 second limit
(`BenchmarkHarness(timeout=...)`). An endless loop or a crash fails that task
instead of stopping the suite. This is isolation, not a security sandbox: the
child can still reach your files and the network, so only run code you would
run yourself.

### Step 4: Launch Ecosystem Telemetry Dashboard
```bash
agent-lab telemetry show
```

---

## 8. Real Working Examples

### Guarded Agent Session with Instant Rollback
```python
from agent_lab.orchestrator import AgentLabOrchestrator

orchestrator = AgentLabOrchestrator()
session = orchestrator.start_session(agent_name="RefactorAgent", goal="Modernize async loop")

# Savepoint before risky tool call
cp_id = session.create_checkpoint("pre_refactor")

# If tests fail, restore workspace state instantaneously
session.rollback(cp_id)

# Finalize and export tamper-evident .witness receipt
receipt = session.finalize_and_attest()
print("Attested Merkle Root:", receipt["merkle_root"])
```

### Multi-Agent Swarm Consensus with OCC
```python
from agent_lab.consensus import SwarmCoordinator, SwarmProposal, SwarmVote

coordinator = SwarmCoordinator(workspace_root=".", quorum_ratio=2.0 / 3.0)

proposal = SwarmProposal(
    proposal_id="prop_01",
    proposer="worker-1",
    description="Refactor DB schema",
    file_mutations={"schema.py": b"TABLE_VERSION = 2\n"},
)

votes = [
    SwarmVote(voter="validator-a", proposal_id="prop_01", decision=True),
    SwarmVote(voter="validator-b", proposal_id="prop_01", decision=True),
]

result = coordinator.run_consensus_round(
    proposal=proposal,
    votes=votes,
    validators={"validator-a": 1.0, "validator-b": 1.0, "validator-c": 1.0},
)

print(f"Committed: {result.committed}, Quorum: {result.quorum_reached}")
```

### Zero-Knowledge Trajectory Execution & Audit
```python
from agent_lab.zk import ZKTrajectoryEngine, ZKPolicyConstraints

# 1. Define agent execution steps
steps = [
    {"step_index": 0, "type": "action", "tool": "file_reader", "content": "read prompt.txt"},
    {"step_index": 1, "type": "action", "tool": "coder", "content": "def add(a: int, b: int) -> int:\n    return a + b\n"},
]

# 2. Enforce strict zkVM execution constraints
constraints = ZKPolicyConstraints(
    max_steps=20,
    require_ast_verification=True,
    forbidden_tools=["rm_rf"],
)

# 3. Synthesize cryptographic zkVM receipt (RISC Zero / SP1)
receipt = ZKTrajectoryEngine.generate_receipt(
    steps=steps,
    session_id="agent_sess_42",
    constraints=constraints,
    zkvm_system="risc0",
)

# 4. Cryptographically audit receipt
report = ZKTrajectoryEngine.verify_receipt(receipt, constraints=constraints)
print(f"Verified: {report.is_valid}, Action Merkle Root: {report.action_merkle_root}")
```

---

## 9. API Documentation

### `AgentLabOrchestrator`
- `start_session(agent_name: str, goal: str) -> AgentSession`: Initializes monitored session.
- `get_session(session_id: str) -> Optional[AgentSession]`: Retrieves active session.

### `AgentSession`
- `record_step(step_type: str, content: str, metadata: dict) -> ActionStep`: Appends deliberation step.
- `create_checkpoint(label: str) -> str`: Creates copy-on-write filesystem snapshot.
- `rollback(checkpoint_id: str) -> bool`: Reverts files to snapshot state.
- `simulate_solana_tx(tx_encoded: str) -> dict`: Simulates transaction pre-flight.
- `finalize_and_attest() -> dict`: Calculates Merkle root and exports `.witness` receipt.

### `SwarmCoordinator`
- `run_consensus_round(proposal, votes, validators) -> SwarmConsensusResult`: Executes BFT voting, checks OCC conflicts, commits mutations or rolls back.
- With `require_zk_proof=True`, each proposal needs a `zk_receipt` whose session ID is the proposal's `proposal_id` (pass `session_id=proposal_id` to `ZKTrajectoryEngine.generate_receipt`), so a receipt backs only the proposal it was made for.

### `PassAtKEstimator`
- `estimate(n: int, c: int, k: int) -> float`: Calculates unbiased Pass@k metric.

### `TrajectoryEvaluator`
- `evaluate(trajectory, expected_tools, sequence_rules, max_steps) -> dict`: Evaluates multi-step agent tool trajectories for precision, recall, F1, loops, and sequence validity.

### `StatisticalInterval`
- `wilson_score_interval(successes, trials, confidence) -> tuple[float, float]`: Robust binomial proportion confidence intervals.

### `DistributedCoordinator`
- `start() -> None`: Binds and starts WebSocket consensus server.
- `broadcast_proposal(proposal, timeout=3.0) -> SwarmConsensusResult`: Dispatches proposal over WebSockets to all connected peers, collects remote votes, verifies BFT quorum and OCC, applies mutations, and broadcasts commit/reject.
- `broadcast(message, exclude=None) -> int`: Broadcasts authenticated network message.
- `stop() -> None`: Closes connections and halts WebSocket listener.

Pass `identity_key=` (the coordinator's Ed25519 private key), `validator_keys=` (node id to public key) and optionally `validator_weights=` to require per-node signatures. In that mode only listed nodes can join and weights come from this list, not from the node.

### Swarm authentication

A shared `--secret` proves a message came from someone holding the secret, but every holder can sign as every other node and as the coordinator. When validators are run by different parties, give each one its own key:

```bash
agent-lab swarm keygen --out keys --name coordinator
agent-lab swarm keygen --out keys --name alice
cat > keys/validators.json <<'JSON'
{"alice": {"public_key": "alice.pub", "weight": 1.0}}
JSON

agent-lab swarm serve --identity keys/coordinator.key --validators keys/validators.json
agent-lab swarm worker --node-id alice --identity keys/alice.key --coordinator-key keys/coordinator.pub
```

In Ed25519 mode messages more than 30 seconds away from the receiver's clock are refused, so keep the hosts' clocks in sync.

### `DistributedSwarmNode`
- `connect() -> bool`: Connects to coordinator with a signed handshake and checks the coordinator's signed reply.
- `send_vote(round_id, proposal_id, decision, reason=None) -> None`: Casts signed vote to coordinator.
- `send_heartbeat() -> None`: Sends keepalive ping.
- `listen_one(timeout=None) -> Optional[NetworkMessage]`: Receives next network message.
- `disconnect() -> None`: Closes connection cleanly.

### `TelemetryCollector`
- `record_session`, `record_checkpoint`, `record_rollback`, `record_consensus`, `record_eval`, `record_trajectory_eval`: Aggregates cross-agent lifecycle events.
- `render_dashboard(console)`: Renders terminal dashboard.
- `to_markdown() -> str`: Generates clean Markdown report.
- `save(path=None)` / `load(path, autosave=False)`: Persists metrics to `.agentlab/telemetry.json` by default; with `autosave=True` every recorded event is written at once. The MCP server records there, and `agent-lab telemetry show`/`export` read it.

---

## 10. Benchmarks

| Metric | agent-lab | Heavy Sandbox (Docker/bwrap) | Git Hard Reset |
| :--- | :--- | :--- | :--- |
| **Checkpoint Creation Latency** | **< 1.8 ms** | 1,200 ms - 4,500 ms | N/A |
| **Rollback Recovery Latency** | **< 2.4 ms** | 800 ms - 2,100 ms | 150 ms (destructive) |
| **OCC Conflict Detection** | **0.05 ms** | None | Manual rebase conflict |
| **Merkle Attestation Compute** | **< 0.4 ms** | None | None |
| **Root Permissions Required** | **None (Pure User Mode)** | Yes (`sudo` / docker socket) | None |

---

## 11. Competitor Comparison

| Capability | `agent-lab` | CrewAI | AutoGen | Docker Sandbox |
| :--- | :---: | :---: | :---: | :---: |
| **Transactional Filesystem Rollback** | **✓** | — | — | ✓ (heavy) |
| **BFT Swarm Consensus (2/3 Quorum)** | **✓** | — | — | — |
| **OCC Write-Write Conflict Detection** | **✓** | — | — | — |
| **Cryptographic Merkle Receipts** | **✓** | — | — | — |
| **Pre-Flight Solana Simulation** | **✓** | — | — | — |
| **Pass@k Evaluation Harness** | **✓** | — | — | — |
| **Tool Trajectory F1 & Loop Detection** | **✓** | — | — | — |
| **Cross-Agent Telemetry Dashboard** | **✓** | — | — | — |
| **Distributed WebSocket Swarm Transport** | **✓** | — | — | — |
| **FastMCP Server Protocol** | **✓** | — | — | — |

---

## 12. Roadmap

- [x] **v0.1.0:** Core meta-orchestrator, transactional sessions, BFT consensus coordinator, OCC conflict detection, Pass@k evaluation harness, and FastMCP server.
- [x] **v0.2.0:** Multi-agent trajectory tool-use scoring (Precision/Recall/F1), loop & repetition detection, Wilson confidence intervals, benchmark suite execution (`humaneval_mini.json`), and cross-agent terminal telemetry dashboard.
- [x] **v0.3.0:** Distributed WebSocket consensus transport for multi-host worker swarms with HMAC-SHA256 authentication and state synchronization.
- [x] **v0.4.0:** Solana Anchor on-chain agent registry, economic staking, and cryptographic equivocation slashing engine.
- [x] **v0.5.0:** Autonomous Zero-Knowledge execution and deliberation verification via zkVM receipts (RISC Zero & SP1) and ZK-guarded swarm consensus.
- [x] **v0.6.0:** Cross-agent unified benchmark leaderboard, multi-model token economics, Pareto frontier analysis, and interactive dark-theme SVG dashboard.
- [x] **v0.7.0:** Adaptive dynamic token rate-limiter, circuit breakers, and cross-model fallback cascade router.
- [x] **v0.8.0:** Cross-agent semantic memory store, pure-Python episodic vector index, hybrid lexical/dense retrieval, and memory decay eviction.
- [x] **v0.9.0:** Multi-agent tournament arena, adaptive Elo rating engine, Bradley-Terry skill estimation, and collaborative swarm workflow benchmark harness.
- [x] **v1.0.0:** General Availability enterprise release: Fleet Diagnostics, full-lifecycle mission meta-orchestration, and 45 FastMCP native tools.
- [x] **v1.1.0:** Cross-Repository Portfolio Ecosystem Integration: unified fleet simulation connecting live `rollback` (v0.10.0), `solana-tx-lens` (v0.10.0), `agent-witness` (v0.10.0), and `agent-lab` (v1.1.0) with 47 FastMCP tools and high-throughput benchmarks (>140 sim/s).-lifecycle mission meta-orchestrator, cryptographic execution receipts, and PyPI binary distribution readiness.

---

## 13. Contributing

Contributions are welcomed under the Apache-2.0 License. Please review [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) before opening a pull request.

---

## 14. License

Distributed under the **Apache-2.0 License**. See [LICENSE](LICENSE) for full details.

## Tests

```bash
python3 -m unittest discover -s tests
```
