"""Rolling back never writes or deletes outside the workspace through a symlink."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from agent_lab.config import AgentLabConfig
from agent_lab.orchestrator import AgentLabOrchestrator

pytestmark = pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symlinks")


@pytest.fixture
def dirs(tmp_path: Path):
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    (outside / "victim.txt").write_text("precious", encoding="utf-8")
    try:
        os.symlink(outside / "victim.txt", tmp_path / "probe")
    except OSError:
        pytest.skip("symlinks are not permitted here")
    return workspace, outside


def _session(workspace: Path):
    config = AgentLabConfig(workspace_root=str(workspace), storage_dir=str(workspace / ".agentlab"))
    return AgentLabOrchestrator(config).start_session(agent_name="agent", goal="edit")


def test_file_replaced_by_a_symlink_is_restored_in_the_workspace(dirs) -> None:
    workspace, outside = dirs
    (workspace / "a.py").write_text("original", encoding="utf-8")
    session = _session(workspace)
    cp = session.create_checkpoint("before")

    (workspace / "a.py").unlink()
    (workspace / "a.py").symlink_to(outside / "victim.txt")
    assert session.rollback(cp)

    # Used to write "original" into the file outside the workspace.
    assert (outside / "victim.txt").read_text(encoding="utf-8") == "precious"
    assert not (workspace / "a.py").is_symlink()
    assert (workspace / "a.py").read_text(encoding="utf-8") == "original"


def test_directory_replaced_by_a_symlink_is_restored_in_the_workspace(dirs) -> None:
    workspace, outside = dirs
    (workspace / "src").mkdir()
    (workspace / "src" / "m.py").write_text("module", encoding="utf-8")
    session = _session(workspace)
    cp = session.create_checkpoint("before")

    shutil.rmtree(workspace / "src")
    (workspace / "src").symlink_to(outside, target_is_directory=True)
    assert session.rollback(cp)

    assert sorted(p.name for p in outside.iterdir()) == ["victim.txt"]
    assert (outside / "victim.txt").read_text(encoding="utf-8") == "precious"
    assert not (workspace / "src").is_symlink()
    assert (workspace / "src" / "m.py").read_text(encoding="utf-8") == "module"


def test_symlinks_are_checkpointed_as_links(dirs) -> None:
    workspace, outside = dirs
    (workspace / "shared").symlink_to(outside / "victim.txt")
    session = _session(workspace)
    cp = session.create_checkpoint("before")

    (workspace / "shared").unlink()
    (workspace / "shared").write_text("replaced by the agent", encoding="utf-8")
    (workspace / "new_link").symlink_to(outside, target_is_directory=True)
    assert session.rollback(cp)

    assert (workspace / "shared").is_symlink()
    assert os.readlink(workspace / "shared") == str(outside / "victim.txt")
    assert (outside / "victim.txt").read_text(encoding="utf-8") == "precious"
    # A link added after the checkpoint is removed, not what it points at.
    assert not (workspace / "new_link").exists() and not (workspace / "new_link").is_symlink()
    assert (outside / "victim.txt").exists()
