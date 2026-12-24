"""Keep everything the suite writes out of the directory pytest runs in.

The MCP server module builds its orchestrator and swarm coordinator at import
time on AGENT_LAB_WORKSPACE (the current directory by default), and the CLI
keeps its arena ratings under ``.agentlab/`` in the current directory. Without
this, running the tests left ``src/*.py``, ``test_target.py`` and ``.agentlab/``
behind in the checkout, and arena state carried over from one run to the next.
"""

from __future__ import annotations

import os
import shutil
import tempfile

import pytest

_WORKSPACE = tempfile.mkdtemp(prefix="agent-lab-tests-")


def pytest_configure(config: pytest.Config) -> None:
    # Set before any test module imports agent_lab.mcp_server.
    os.environ["AGENT_LAB_WORKSPACE"] = _WORKSPACE


def pytest_unconfigure(config: pytest.Config) -> None:
    shutil.rmtree(_WORKSPACE, ignore_errors=True)


@pytest.fixture(autouse=True, scope="session")
def _run_in_scratch_workspace():
    previous = os.getcwd()
    os.chdir(_WORKSPACE)
    try:
        yield _WORKSPACE
    finally:
        os.chdir(previous)
