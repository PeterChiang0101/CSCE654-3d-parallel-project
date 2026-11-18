"""Pytest configuration, dual-interpreter resolution, and dual-mode gating for 3dpar E2E tests."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
VENV_PYTHON = Path("/pscratch/sd/y/yihsinch/venv-3dpar/bin/python")


def resolve_python_bin() -> str:
    """Resolve Python interpreter capable of running torch/torchtitan & driver scripts."""
    env_py = os.environ.get("THREEDPAR_PYTHON")
    if env_py and Path(env_py).exists():
        return env_py
    if VENV_PYTHON.exists():
        return str(VENV_PYTHON)
    which_py = shutil.which("python")
    if which_py:
        return which_py
    return sys.executable


PYTHON_BIN = resolve_python_bin()


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("3dpar-e2e")
    group.addoption(
        "--live-workspace",
        action="store_true",
        default=False,
        help="Run @pytest.mark.live_workspace tests against the live 3dpar workspace (M4 Phase 1 Mode B).",
    )
    group.addoption(
        "--live-workspace-root",
        action="store",
        default=str(REPO_ROOT),
        help="Root directory of the live 3dpar workspace (default: repo root).",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "live_workspace: tests requiring M1/M2/M3 repo fixes or live results/AUDIT_SUMMARY.md/RESULTS_SUMMARY.md outputs (enabled via --live-workspace)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--live-workspace"):
        return
    kept = []
    deselected = []
    for item in items:
        if item.get_closest_marker("live_workspace") is not None:
            deselected.append(item)
        else:
            kept.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def python_bin() -> str:
    return PYTHON_BIN


@pytest.fixture(scope="session")
def live_ws_root(request: pytest.FixtureRequest) -> Path:
    return Path(request.config.getoption("--live-workspace-root")).resolve()
