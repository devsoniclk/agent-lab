import hashlib
from pathlib import Path

import pytest

from agent_lab.consensus import SwarmCoordinator, SwarmProposal, SwarmVote


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _yes(proposal_id, voters):
    return [SwarmVote(voter=v, proposal_id=proposal_id, decision=True) for v in voters]


def test_write_set_must_match_the_content_written(tmp_path: Path):
    coord = SwarmCoordinator(workspace_root=str(tmp_path))
    validators = {"v1": 1.0, "v2": 1.0, "v3": 1.0}
    proposal = SwarmProposal(
        proposal_id="p_swap",
        proposer="w",
        description="Validators approve one content, another is written",
        write_set={"app.py": _sha(b"print('reviewed')\n")},
        file_mutations={"app.py": b"print('something else')\n"},
    )
    res = coord.run_consensus_round(proposal, _yes("p_swap", validators), validators)
    assert res.committed is False
    assert any(c.startswith("WRITE_SET_MISMATCH") for c in res.conflicts)
    assert not (tmp_path / "app.py").exists()


def test_write_set_entry_without_content_is_a_conflict(tmp_path: Path):
    coord = SwarmCoordinator(workspace_root=str(tmp_path))
    validators = {"v1": 1.0}
    proposal = SwarmProposal(
        proposal_id="p_missing",
        proposer="w",
        description="Declares a write it does not carry",
        write_set={"a.py": _sha(b"a"), "b.py": _sha(b"b")},
        file_mutations={"a.py": b"a"},
    )
    res = coord.run_consensus_round(proposal, _yes("p_missing", validators), validators)
    assert res.committed is False
    assert any("'b.py' is declared in the write set but has no content" in c for c in res.conflicts)
    assert not (tmp_path / "a.py").exists()


def test_matching_write_set_commits(tmp_path: Path):
    coord = SwarmCoordinator(workspace_root=str(tmp_path))
    validators = {"v1": 1.0, "v2": 1.0}
    content = b"x = 1\n"
    proposal = SwarmProposal(
        proposal_id="p_ok",
        proposer="w",
        description="Honest change",
        write_set={"pkg/x.py": _sha(content)},
        file_mutations={"pkg/x.py": content},
    )
    res = coord.run_consensus_round(proposal, _yes("p_ok", validators), validators)
    assert res.committed is True
    assert (tmp_path / "pkg" / "x.py").read_bytes() == content
    assert coord.committed_versions["pkg/x.py"] == _sha(content)
    assert [p.name for p in (tmp_path / "pkg").iterdir()] == ["x.py"]


def test_read_set_file_that_disappeared_is_a_conflict(tmp_path: Path):
    coord = SwarmCoordinator(workspace_root=str(tmp_path))
    validators = {"v1": 1.0}
    proposal = SwarmProposal(
        proposal_id="p_gone",
        proposer="w",
        description="Built on a file that was deleted",
        read_set={"config.toml": _sha(b"old = true\n")},
        file_mutations={"config.toml": b"old = false\n"},
    )
    res = coord.run_consensus_round(proposal, _yes("p_gone", validators), validators)
    assert res.committed is False
    assert any("missing-file conflict on 'config.toml'" in c for c in res.conflicts)


def test_quorum_needs_the_full_ratio(tmp_path: Path):
    coord = SwarmCoordinator(workspace_root=str(tmp_path), quorum_ratio=2.0 / 3.0)
    # 0.662 of the weight approves; this used to pass a 2/3 quorum.
    validators = {"yes": 0.662, "no": 0.338}
    proposal = SwarmProposal(proposal_id="p_q", proposer="w", description="Just short", file_mutations={"q.txt": b"q"})
    res = coord.run_consensus_round(proposal, _yes("p_q", ["yes"]), validators)
    assert res.quorum_reached is False
    assert res.committed is False

    # Two of three equal validators still meet 2/3 exactly.
    validators = {"a": 1.0, "b": 1.0, "c": 1.0}
    proposal = SwarmProposal(proposal_id="p_q2", proposer="w", description="Exactly 2/3", file_mutations={"q.txt": b"q"})
    res = coord.run_consensus_round(proposal, _yes("p_q2", ["a", "b"]), validators)
    assert res.quorum_reached is True


@pytest.mark.parametrize("bad_weight", [-5.0, 0.0, float("nan"), float("inf"), True, "1"])
def test_validators_with_bad_weights_do_not_count(tmp_path: Path, bad_weight):
    coord = SwarmCoordinator(workspace_root=str(tmp_path), quorum_ratio=2.0 / 3.0)
    # One honest validator votes no; without filtering, a negative weight
    # shrinks the total so the attacker's approval reaches quorum.
    validators = {"attacker": 1.0, "honest": 1.0, "odd": bad_weight}
    proposal = SwarmProposal(proposal_id="p_w", proposer="w", description="Weights", file_mutations={"w.txt": b"w"})
    votes = _yes("p_w", ["attacker", "odd"]) + [SwarmVote(voter="honest", proposal_id="p_w", decision=False)]
    res = coord.run_consensus_round(proposal, votes, validators)
    assert res.total_weight == 2.0
    assert res.approved_weight == 1.0
    assert res.committed is False


def test_failed_commit_leaves_workspace_unchanged(tmp_path: Path, monkeypatch):
    coord = SwarmCoordinator(workspace_root=str(tmp_path))
    (tmp_path / "first.txt").write_bytes(b"original\n")
    validators = {"v1": 1.0}
    proposal = SwarmProposal(
        proposal_id="p_atomic",
        proposer="w",
        description="Second write fails while staging",
        read_set={"first.txt": _sha(b"original\n")},
        file_mutations={"first.txt": b"changed\n", "second.txt": b"new\n"},
    )

    import agent_lab.consensus as consensus

    real_mkstemp = consensus.tempfile.mkstemp
    calls = {"n": 0}

    def flaky_mkstemp(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("disk full")
        return real_mkstemp(*args, **kwargs)

    monkeypatch.setattr(consensus.tempfile, "mkstemp", flaky_mkstemp)
    with pytest.raises(OSError):
        coord.run_consensus_round(proposal, _yes("p_atomic", validators), validators)

    assert (tmp_path / "first.txt").read_bytes() == b"original\n"
    assert not (tmp_path / "second.txt").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["first.txt"]
    assert "first.txt" not in coord.committed_versions


@pytest.mark.parametrize("alias", ["./shared.txt", "sub/../shared.txt", "shared.txt"])
def test_stale_read_is_caught_whatever_the_path_spelling(tmp_path: Path, alias: str):
    (tmp_path / "sub").mkdir()
    (tmp_path / "shared.txt").write_bytes(b"v0")
    coord = SwarmCoordinator(workspace_root=str(tmp_path))
    validators = {"v1": 1.0, "v2": 1.0, "v3": 1.0}

    def propose(pid: str, path: str, content: bytes) -> SwarmProposal:
        return SwarmProposal(
            proposal_id=pid,
            proposer="w",
            description="Read v0, write a new version",
            read_set={path: _sha(b"v0")},
            write_set={path: _sha(content)},
            file_mutations={path: content},
        )

    first = coord.run_consensus_round(propose("p1", "shared.txt", b"one"), _yes("p1", validators), validators)
    assert first.committed is True

    # The second proposal was built on v0 too; spelling the path differently
    # must not hide that the first one already replaced it.
    second = coord.run_consensus_round(propose("p2", alias, b"two"), _yes("p2", validators), validators)
    assert second.committed is False
    assert any("write-write conflict" in c for c in second.conflicts)
    assert (tmp_path / "shared.txt").read_bytes() == b"one"
