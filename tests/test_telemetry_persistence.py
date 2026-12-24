"""Telemetry recorded in one process is what `agent-lab telemetry` reports in another."""

from __future__ import annotations

import json
from pathlib import Path

from click.testing import CliRunner

from agent_lab import mcp_server
from agent_lab.cli import main
from agent_lab.telemetry import TelemetryCollector, default_telemetry_path


def test_default_path_is_the_workspace_storage_dir(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AGENT_LAB_WORKSPACE", str(tmp_path))
    assert default_telemetry_path() == tmp_path.resolve() / ".agentlab" / "telemetry.json"
    saved = TelemetryCollector().save()
    assert Path(saved) == tmp_path.resolve() / ".agentlab" / "telemetry.json"
    assert not (tmp_path / ".agent_lab").exists()


def test_cli_export_reports_recorded_telemetry(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AGENT_LAB_WORKSPACE", str(tmp_path))
    recorder = TelemetryCollector(storage_path=str(default_telemetry_path()), autosave=True)
    recorder.record_session(agent_name="coder", goal="fix bug")
    recorder.record_eval(task_id="t1", passed=True)

    runner = CliRunner()
    res = runner.invoke(main, ["telemetry", "export", "--format", "json"])
    assert res.exit_code == 0, res.output
    metrics = json.loads(res.output)
    assert metrics["sessions_created"] == 1
    assert metrics["eval_tasks_run"] == 1

    res = runner.invoke(main, ["telemetry", "export", "--format", "markdown"])
    assert "- **Sessions Created:** 1" in res.output

    res = runner.invoke(main, ["telemetry", "show"])
    assert res.exit_code == 0


def test_cli_export_reads_a_given_path(tmp_path: Path) -> None:
    store = tmp_path / "elsewhere.json"
    recorder = TelemetryCollector(storage_path=str(store), autosave=True)
    recorder.record_consensus(approved=True, validators_count=3)

    res = CliRunner().invoke(main, ["telemetry", "export", "--format", "json", "--path", str(store)])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["consensus_rounds"] == 1


def test_cli_reports_an_unreadable_telemetry_file(tmp_path: Path) -> None:
    bad = tmp_path / "telemetry.json"
    bad.write_text("{not json", encoding="utf-8")
    res = CliRunner().invoke(main, ["telemetry", "export", "--path", str(bad)])
    assert res.exit_code == 1
    assert "Failed to read telemetry file" in res.output


def test_mcp_server_saves_what_it_records() -> None:
    before = TelemetryCollector.load(str(mcp_server._telemetry_path)).metrics.sessions_created
    json.loads(mcp_server.agentlab_session_start(agent_name="coder", goal="persist telemetry"))
    after = TelemetryCollector.load(str(mcp_server._telemetry_path)).metrics.sessions_created
    assert after == before + 1
