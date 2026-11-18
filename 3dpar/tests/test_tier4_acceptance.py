"""Tier 4 Real-World End-to-End Acceptance Scenarios: 18 tests (AC1-AC6 x 3 modes)."""
from __future__ import annotations

from pathlib import Path

import pytest

from helpers.contracts import (
    verify_ac1,
    verify_ac2,
    verify_ac3,
    verify_ac4,
    verify_ac5,
    verify_ac6,
)
from helpers.workspace_builder import build_failing_workspace, build_passing_workspace

WS_MODES = [
    "passing_fixture",
    "failing_fixture",
    pytest.param("live_workspace", marks=pytest.mark.live_workspace),
]


def _resolve_ws(ws_mode: str, ac_id: str, tmp_path: Path, live_ws_root: Path) -> Path:
    if ws_mode == "passing_fixture":
        return build_passing_workspace(tmp_path)
    if ws_mode == "failing_fixture":
        return build_failing_workspace(tmp_path, ac_id)
    return live_ws_root


@pytest.mark.parametrize("ws_mode", WS_MODES)
def test_t4_ac1_root_cause_diagnosis_4x1_ddp_hsdp(ws_mode: str, tmp_path: Path, live_ws_root: Path) -> None:
    """AC1: Root cause of 4x1 DDP & HSDP ERROR runs documented with Slurm/log/step_env evidence."""
    ws = _resolve_ws(ws_mode, "AC1", tmp_path, live_ws_root)
    if ws_mode == "failing_fixture":
        with pytest.raises(AssertionError):
            verify_ac1(ws)
    else:
        verify_ac1(ws)


@pytest.mark.parametrize("ws_mode", WS_MODES)
def test_t4_ac2_pre_benchmark_4x1_slurm_verification(ws_mode: str, tmp_path: Path, live_ws_root: Path) -> None:
    """AC2: Pre-benchmark Slurm verification for fixed 4x1 DDP & HSDP passed before benchmarking."""
    ws = _resolve_ws(ws_mode, "AC2", tmp_path, live_ws_root)
    if ws_mode == "failing_fixture":
        with pytest.raises(AssertionError):
            verify_ac2(ws)
    else:
        verify_ac2(ws)


@pytest.mark.parametrize("ws_mode", WS_MODES)
def test_t4_ac3_fixed_4x1_benchmarks_and_qos_compliance(ws_mode: str, tmp_path: Path, live_ws_root: Path) -> None:
    """AC3: Fixed 4x1 DDP & HSDP benchmarks complete with 0 ERROR under allowed QoS & hardware pinning."""
    ws = _resolve_ws(ws_mode, "AC3", tmp_path, live_ws_root)
    if ws_mode == "failing_fixture":
        with pytest.raises(AssertionError):
            verify_ac3(ws)
    else:
        verify_ac3(ws)


@pytest.mark.parametrize("ws_mode", WS_MODES)
def test_t4_ac4_reproducible_results_audit_and_trace_overlap(
    ws_mode: str, tmp_path: Path, live_ws_root: Path, python_bin: str
) -> None:
    """AC4: Reproducible audit_results.py + trace_overlap.py inspection across all finished sweeps."""
    ws = _resolve_ws(ws_mode, "AC4", tmp_path, live_ws_root)
    req_audit = ws_mode == "live_workspace"
    if ws_mode == "failing_fixture":
        with pytest.raises(AssertionError):
            verify_ac4(ws, python_bin=python_bin, require_audit_script=req_audit)
    else:
        verify_ac4(ws, python_bin=python_bin, require_audit_script=req_audit)


@pytest.mark.parametrize("ws_mode", WS_MODES)
def test_t4_ac5_audit_summary_completeness_and_accuracy(ws_mode: str, tmp_path: Path, live_ws_root: Path) -> None:
    """AC5: AUDIT_SUMMARY.md documents all checks performed and every discovered anomaly."""
    ws = _resolve_ws(ws_mode, "AC5", tmp_path, live_ws_root)
    if ws_mode == "failing_fixture":
        with pytest.raises(AssertionError):
            verify_ac5(ws)
    else:
        verify_ac5(ws)


@pytest.mark.parametrize("ws_mode", WS_MODES)
def test_t4_ac6_anomalous_cell_remediation_and_reaggregation(
    ws_mode: str, tmp_path: Path, live_ws_root: Path, python_bin: str
) -> None:
    """AC6: QoS-feasible anomalous cells fixed, re-run, re-aggregated, and verified clean."""
    ws = _resolve_ws(ws_mode, "AC6", tmp_path, live_ws_root)
    req_audit = ws_mode == "live_workspace"
    if ws_mode == "failing_fixture":
        with pytest.raises(AssertionError):
            verify_ac6(ws, python_bin=python_bin, require_audit_script=req_audit)
    else:
        verify_ac6(ws, python_bin=python_bin, require_audit_script=req_audit)
