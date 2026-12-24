import json

import pytest
from click.testing import CliRunner

from agent_lab.cli import main


def _registry_with_two_agents(tmp_path) -> str:
    reg_file = str(tmp_path / "reg.json")
    runner = CliRunner()
    for pubkey, name in (("bad_agent", "Bad"), ("good_agent", "Good")):
        res = runner.invoke(main, [
            "registry", "register", "--pubkey", pubkey, "--name", name,
            "--stake", "200000000", "--storage", reg_file,
        ])
        assert res.exit_code == 0, res.output
    return reg_file


def _slash(reg_file: str, vote_a: str, vote_b: str):
    return CliRunner().invoke(main, [
        "registry", "slash-proof", "--offender", "bad_agent", "--reporter", "good_agent",
        "--proposal", "prop_1", "--vote-a", vote_a, "--vote-b", vote_b, "--storage", reg_file,
    ])


def _offender(reg_file: str) -> dict:
    with open(reg_file, encoding="utf-8") as f:
        return json.load(f)["agents"]["bad_agent"]


@pytest.mark.parametrize("vote_a", ["approved", "aprove", "Y"])
def test_two_approvals_or_an_unknown_word_do_not_slash(tmp_path, vote_a):
    reg_file = _registry_with_two_agents(tmp_path)
    # "approved" and "approve" are both approvals; reading the first as a
    # rejection used to jail the offender and take half its stake.
    res = _slash(reg_file, vote_a, "approve")
    assert res.exit_code == 1, res.output
    offender = _offender(reg_file)
    assert offender["status"] == "active"
    assert offender["stake_lamports"] == 200000000


def test_an_unknown_word_is_named_in_the_error(tmp_path):
    reg_file = _registry_with_two_agents(tmp_path)
    res = _slash(reg_file, "approve", "rejet")
    assert res.exit_code == 1
    assert "--vote-b" in res.output and "rejet" in res.output


@pytest.mark.parametrize("vote_a,vote_b", [("approve", "reject"), ("yes", "no"), ("1", "0"), ("APPROVED", "Rejected")])
def test_contradictory_votes_still_slash(tmp_path, vote_a, vote_b):
    reg_file = _registry_with_two_agents(tmp_path)
    res = _slash(reg_file, vote_a, vote_b)
    assert res.exit_code == 0, res.output
    assert _offender(reg_file)["status"] == "jailed"
