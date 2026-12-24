import json

import pytest
from click.testing import CliRunner

from agent_lab.cli import main
from agent_lab.eval import PassAtKEstimator
from agent_lab.mcp_server import agentlab_eval_pass_at_k


@pytest.mark.parametrize("k", [0, -1, -5])
def test_estimate_rejects_k_below_one(k):
    # pass@0 has no meaning; it used to come back as 0.0 (and pass@-1 too).
    with pytest.raises(ValueError, match="k="):
        PassAtKEstimator.estimate(n=10, c=10, k=k)


def test_compute_all_rejects_k_below_one():
    with pytest.raises(ValueError):
        PassAtKEstimator.compute_all(n=10, c=5, k_values=[0, 1])


def test_cli_pass_at_k_zero_is_an_error():
    result = CliRunner().invoke(main, ["eval", "pass-at-k", "-n", "10", "-c", "10", "-k", "0"])
    assert result.exit_code == 1
    assert "Pass@0" not in result.output


def test_mcp_pass_at_k_zero_is_an_error():
    res = json.loads(agentlab_eval_pass_at_k(n=10, c=10, k=0))
    assert res["status"] == "error"
