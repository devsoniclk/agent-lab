import json

import pytest
from click.testing import CliRunner

from agent_lab.cli import main
from agent_lab.fleet import FleetMissionRunner, MissionConfig
from agent_lab.mcp_server import agentlab_fleet_run_mission

AGENTS = ["agent-alpha", "agent-beta", "agent-gamma"]


def test_a_mission_id_cannot_place_the_target_outside_the_workspace(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    runner = FleetMissionRunner(workspace_root=str(ws))
    # The default target is src/<mission_id>_solution.py, so this id used to
    # make the runner write src/../../escaped/x_solution.py next to the workspace.
    with pytest.raises(ValueError, match="outside the workspace"):
        runner.execute_mission(MissionConfig(mission_id="../../escaped/x", goal="g", agents=AGENTS))
    assert not (tmp_path / "escaped").exists()
    assert runner.arena.match_history == []


@pytest.mark.parametrize("target", ["../outside.py", "/abs/outside.py"])
def test_an_explicit_target_outside_the_workspace_is_refused(tmp_path, target):
    ws = tmp_path / "ws"
    ws.mkdir()
    runner = FleetMissionRunner(workspace_root=str(ws))
    with pytest.raises(ValueError, match="outside the workspace"):
        runner.execute_mission(
            MissionConfig(mission_id="m1", goal="g", agents=AGENTS, target_file=target)
        )
    assert not (tmp_path / "outside.py").exists()


def test_a_mission_inside_the_workspace_still_commits(tmp_path):
    runner = FleetMissionRunner(workspace_root=str(tmp_path))
    receipt = runner.execute_mission(MissionConfig(mission_id="team/m1", goal="g", agents=AGENTS))
    assert receipt.status == "SUCCESS"
    assert (tmp_path / "src" / "team" / "m1_solution.py").is_file()


def test_cli_run_mission_refuses_an_escaping_id(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    res = CliRunner().invoke(main, ["fleet", "run-mission", "--id", "../../../../../../../../../../tmp/escaped_m"])
    assert res.exit_code == 1, res.output
    assert "Mission refused" in res.output
    assert "outside" in res.output


def test_mcp_run_mission_reports_an_escaping_id_as_an_error():
    out = json.loads(agentlab_fleet_run_mission(mission_id="../../escaped_mcp"))
    assert out["status"] == "error"
    assert "outside the workspace" in out["error"]
