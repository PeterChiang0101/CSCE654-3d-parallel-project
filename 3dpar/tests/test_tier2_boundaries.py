"""Tier 2 Boundary & Corner Cases: 60 tests (5 negative/edge tests per feature F1-F12)."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from helpers.contracts import (
    parse_sbatch_directives,
    run_audit_cli,
    verify_ac3,
    verify_ac5,
    verify_ac6,
    verify_slurm_qos_policy,
)
from helpers.slurm_shims import create_slurm_shims
from helpers.workspace_builder import (
    build_passing_workspace,
    make_chrome_trace_gz,
    make_mem_rank,
    make_nsys_sqlite,
    make_rank_log,
    make_results_row,
    make_spec,
)


def _run_py(python_bin: str, args: list[str], cwd: Path, env: dict[str, str] | None = None, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run([python_bin, *args], cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout)


def _assert_audit_fails_check(
    repo_root: Path, results_dir: Path, python_bin: str, json_out: Path, expected_check_id: str
) -> list[dict]:
    proc = run_audit_cli(repo_root, results_dir, python_bin=python_bin, json_out=json_out)
    assert proc.returncode == 1, f"Expected exit 1, got {proc.returncode}: {proc.stdout}\n{proc.stderr}"
    findings = json.loads(json_out.read_text())["findings"]
    assert any(f["check_id"] == expected_check_id and f["status"] == "FAIL" for f in findings), findings
    return findings


def _parse_and_classify(python_bin: str, repo_root: Path, run_dir: Path, rc: int, timed_out: bool, nodes: int, allow_socket: bool = False) -> tuple[dict, str]:
    code = (
        "import json, sys; sys.path.insert(0, 'driver'); import run_sweep\n"
        f"p = run_sweep.parse_logs(run_sweep.Path({str(run_dir)!r}), 5)\n"
        f"st = run_sweep.classify(run_sweep.Path({str(run_dir)!r}), {rc}, {timed_out}, p, {nodes}, {allow_socket})\n"
        "print(json.dumps({'parsed': p, 'status': st}))\n"
    )
    proc = _run_py(python_bin, ["-c", code], cwd=repo_root)
    assert proc.returncode == 0, proc.stderr
    d = json.loads(proc.stdout.strip().splitlines()[-1])
    return d["parsed"], d["status"]


# =============================================================================
# F1 Boundaries (5 tests)
# =============================================================================

def test_t2_f01_01_truncated_rank0_log_without_step_env(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F1-01: Truncated rank0.log before NCCL init and missing step_env_rank0.json classifies as ERROR cleanly."""
    rdir = tmp_path / "trunc"
    rdir.mkdir()
    (rdir / "rank0.log").write_text("Traceback (most recent call last):\n  RuntimeError: init abort")
    parsed, status = _parse_and_classify(python_bin, repo_root, rdir, rc=1, timed_out=False, nodes=4)
    assert status == "ERROR"
    assert parsed["nccl_net"] is None


def test_t2_f01_02_flight_recorder_15s_sigabrt_and_sigterm(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F1-02: FlightRecorder 15000ms dump timeout + rc=134 (SIGABRT) and rc=143 (SIGTERM) classify non-OK."""
    for rc in (134, 143):
        rdir = tmp_path / f"fr_{rc}"
        rdir.mkdir()
        (rdir / "rank0.log").write_text(make_rank_log(0, steps=0, watchdog_ms=300282, flight_recorder_timeout=True))
        _, status = _parse_and_classify(python_bin, repo_root, rdir, rc=rc, timed_out=False, nodes=4)
        assert status == "ERROR"


def test_t2_f01_03_ansi_escape_codes_stripped_cleanly(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F1-03: ANSI escape sequences around step and NCCL lines do not break parse_logs()."""
    rdir = tmp_path / "ansi"
    rdir.mkdir()
    (rdir / "rank0.log").write_text(make_rank_log(0, steps=10, ansi=True, watchdog_ms=100469))
    parsed, status = _parse_and_classify(python_bin, repo_root, rdir, rc=134, timed_out=False, nodes=4)
    assert status == "ERROR"
    assert parsed["nccl_net"] == ["AWS Libfabric"]
    assert parsed["n_steady"] == 5


def test_t2_f01_04_early_steps_before_abort_never_ok(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F1-04: Run logging steps 1-2 across 4 ranks before rank 3 aborts (n_steady=0) classifies ERROR."""
    rdir = tmp_path / "early_abort"
    rdir.mkdir()
    for r in range(4):
        (rdir / f"rank{r}.log").write_text(make_rank_log(r, steps=2, watchdog_ms=100469 if r == 3 else None))
    parsed, status = _parse_and_classify(python_bin, repo_root, rdir, rc=143, timed_out=False, nodes=4)
    assert parsed["n_ranks_logged"] == 4
    assert parsed["n_steady"] == 0
    assert status == "ERROR"


def test_t2_f01_05_nonfatal_oom_warning_with_rc_zero_is_ok(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F1-05: Non-fatal 'out of memory' warning when rc=0 classifies OK, never OOM."""
    rdir = tmp_path / "oom_warn"
    rdir.mkdir()
    (rdir / "rank0.log").write_text(make_rank_log(0, steps=10, oom_warning_only=True))
    _, status = _parse_and_classify(python_bin, repo_root, rdir, rc=0, timed_out=False, nodes=1)
    assert status == "OK"


# =============================================================================
# F2 Boundaries (5 tests)
# =============================================================================

def test_t2_f02_01_test_collectives_unknown_variant_exits_2(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F2-01: test_collectives.py --variants unknown_var exits 2 with clear error message."""
    proc = _run_py(python_bin, ["driver/test_collectives.py", "--out", str(tmp_path / "ct"), "--variants", "unknown_var", "--dry-run"], cwd=repo_root)
    assert proc.returncode == 2
    assert "unknown variant" in proc.stderr.lower()


def test_t2_f02_02_test_collectives_unknown_target_exits_2(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F2-02: test_collectives.py --targets nonexistent_cfg exits 2 listing unknown target."""
    proc = _run_py(python_bin, ["driver/test_collectives.py", "--out", str(tmp_path / "ct"), "--targets", "nonexistent_cfg", "--dry-run"], cwd=repo_root)
    assert proc.returncode == 2
    assert "unknown target" in proc.stderr.lower()


def test_t2_f02_03_test_collectives_outside_slurm_skips_cleanly(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F2-03: Outside Slurm (SLURM_JOB_ID unset), multi-node targets print skip and exit 0."""
    env = {k: v for k, v in os.environ.items() if k not in ("SLURM_JOB_ID", "SLURM_JOB_NUM_NODES")}
    proc = _run_py(python_bin, ["driver/test_collectives.py", "--out", str(tmp_path / "ct"), "--dry-run"], cwd=repo_root, env=env)
    assert proc.returncode == 0
    assert "[skip-nodes]" in proc.stdout or "[skip-noslurm]" in proc.stdout


def test_t2_f02_04_test_collectives_2node_alloc_skips_4node_keeps_2node(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F2-04: In 2-node allocation, test_collectives.py skips 4-node targets and plans 2-node targets."""
    env = dict(os.environ, SLURM_JOB_ID="555", SLURM_JOB_NUM_NODES="2")
    proc = _run_py(
        python_bin,
        ["driver/test_collectives.py", "--out", str(tmp_path / "ct"), "--targets", "p3_tp_2x2_s2048,p3_ddp_4x1_s2048", "--variants", "gdrloc", "--dry-run"],
        cwd=repo_root,
        env=env,
    )
    assert proc.returncode == 0
    assert "[skip-nodes]  p3_ddp_4x1_s2048__gdrloc" in proc.stdout
    assert '"name": "p3_tp_2x2_s2048__gdrloc"' in proc.stdout


def test_t2_f02_05_bad_net_socket_classified_unless_allow_socket(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F2-05: Multi-node NET/Socket run classifies BAD_NET by default and OK with --allow-socket."""
    shims = create_slurm_shims(tmp_path, python_bin)
    env = shims["build_env"]({"SLURM_JOB_ID": "9101", "SLURM_JOB_NUM_NODES": "4", "SHIM_BEHAVIOR": "bad_net"})
    out1 = tmp_path / "bad_net_default"
    _run_py(python_bin, ["driver/run_sweep.py", "--sweep", "phase3_topology", "--only", "p3_tp_4x1_s2048", "--max-nodes", "4", "--out", str(out1)], cwd=repo_root, env=env)
    row1 = json.loads((out1 / "results.jsonl").read_text().splitlines()[0])
    assert row1["status"] == "BAD_NET"

    out2 = tmp_path / "bad_net_allowed"
    _run_py(python_bin, ["driver/run_sweep.py", "--sweep", "phase3_topology", "--only", "p3_tp_4x1_s2048", "--max-nodes", "4", "--allow-socket", "--out", str(out2)], cwd=repo_root, env=env)
    row2 = json.loads((out2 / "results.jsonl").read_text().splitlines()[0])
    assert row2["status"] == "OK"


# =============================================================================
# F3 Boundaries (5 tests)
# =============================================================================

def test_t2_f03_01_zero_steady_steps_classified_no_metrics(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F3-01: rc=0 with 0 steps past warmup=5 classifies NO_METRICS."""
    rdir = tmp_path / "no_metrics"
    rdir.mkdir()
    (rdir / "rank0.log").write_text(make_rank_log(0, steps=5))
    _, status = _parse_and_classify(python_bin, repo_root, rdir, rc=0, timed_out=False, nodes=4)
    assert status == "NO_METRICS"


def test_t2_f03_02_missing_mem_rank3_fails_verification_gate(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F3-02: Missing mem_rank3.json on 4-rank run fails verification gate."""
    shims = create_slurm_shims(tmp_path, python_bin)
    env = shims["build_env"]({"SLURM_JOB_ID": "9102", "SLURM_JOB_NUM_NODES": "4", "SHIM_BEHAVIOR": "missing_mem_rank3"})
    out_dir = tmp_path / "miss_mem"
    proc = _run_py(python_bin, ["driver/run_sweep.py", "--sweep", "phase3_topology", "--only", "p3_fsdp_4x1_s2048", "--max-nodes", "4", "--out", str(out_dir)], cwd=repo_root, env=env)
    assert proc.returncode == 0, proc.stderr
    mfiles = list((out_dir / "p3_fsdp_4x1_s2048").glob("mem_rank*.json"))
    assert len(mfiles) == 3  # < world (4)

    from helpers.contracts import verify_clean_workspace_oracle
    ws1 = build_passing_workspace(tmp_path / "ws_oracle")
    (ws1 / "results/p3_4x1_40gb/p3_fsdp_4x1_s2048_r0/mem_rank3.json").unlink()
    with pytest.raises(AssertionError, match="mem_rank"):
        verify_clean_workspace_oracle(ws1)

    ws2 = build_passing_workspace(tmp_path / "ws_ac3")
    (ws2 / "results/p3_4x1_40gb/p3_ddp_4x1_s2048_r0/mem_rank3.json").unlink()
    with pytest.raises(AssertionError, match="mem_rank"):
        verify_ac3(ws2)


def test_t2_f03_03_timeout_sets_timed_out_and_rc_minus9(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F3-03: Subprocess TimeoutExpired sets status=TIMEOUT, timed_out=True, rc=-9."""
    shims = create_slurm_shims(tmp_path, python_bin)
    env = shims["build_env"]({"SLURM_JOB_ID": "9103", "SLURM_JOB_NUM_NODES": "4", "SHIM_BEHAVIOR": "hang", "SHIM_HANG_SECONDS": "20"})
    out_dir = tmp_path / "to"
    # Invoke run_one with a 2s timeout via subprocess (cannot reach timeout=2 through CLI because auto_timeout adds step budget)
    code = (
        "import json, sys; sys.path.insert(0, 'driver'); from sweeps import SWEEPS; import run_sweep\n"
        "spec = [s for s in SWEEPS['phase3_topology']() if s['name'] == 'p3_fsdp_4x1_s2048'][0]\n"
        f"res = run_sweep.run_one(spec, run_sweep.Path({str(out_dir)!r}), timeout=2, warmup=5)\n"
        "print(json.dumps(res))\n"
    )
    proc = _run_py(python_bin, ["-c", code], cwd=repo_root, env=env, timeout=30)
    assert proc.returncode == 0, proc.stderr
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert res["status"] == "TIMEOUT" and res["timed_out"] is True and res["rc"] == -9


def test_t2_f03_04_mixed_40_80gb_mem_rank_detected(tmp_path: Path) -> None:
    """T2-F3-04: 3 ranks 40GB + 1 rank 80GB fails AC3 hardware purity check."""
    ws = build_passing_workspace(tmp_path)
    (ws / "results/p3_4x1_40gb/p3_ddp_4x1_s2048_r0/mem_rank3.json").write_text(json.dumps(make_mem_rank(3, device_name="NVIDIA A100-SXM4-80GB")))
    # verify_clean_workspace_oracle checks mem_rank*.json device purity
    from helpers.contracts import verify_clean_workspace_oracle
    with pytest.raises(AssertionError, match="Mixed hardware|40GB"):
        verify_clean_workspace_oracle(ws)


def test_t2_f03_05_nan_loss_in_curve_rejected(tmp_path: Path) -> None:
    """T2-F3-05: Null or NaN in loss_curve on OK row fails verification oracle."""
    from helpers.contracts import verify_clean_workspace_oracle

    ws1 = build_passing_workspace(tmp_path / "null_curve")
    rj1 = ws1 / "results/p3_4x1_40gb/results.jsonl"
    rows1 = [json.loads(l) for l in rj1.read_text().splitlines() if l.strip()]
    rows1[0]["loss_curve"] = [12.0, None]
    rj1.write_text("".join(json.dumps(r) + "\n" for r in rows1))
    with pytest.raises(AssertionError, match="loss_curve"):
        verify_clean_workspace_oracle(ws1)

    ws2 = build_passing_workspace(tmp_path / "nan_curve")
    rj2 = ws2 / "results/p3_4x1_40gb/results.jsonl"
    rows2 = [json.loads(l) for l in rj2.read_text().splitlines() if l.strip()]
    rows2[0]["loss_curve"] = [12.0, float("nan")]
    rj2.write_text("".join(json.dumps(r) + "\n" for r in rows2))
    with pytest.raises(AssertionError, match="loss_curve"):
        verify_clean_workspace_oracle(ws2)


# =============================================================================
# F4 Boundaries (5 tests)
# =============================================================================

def test_t2_f04_01_corrupt_eof_jsonl_skipped_by_read_jsonl_and_preserved_on_write(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F4-01: Corrupt truncated final line in results.jsonl is skipped cleanly by run_sweep.py."""
    out_dir = tmp_path / "eof_corrupt"
    out_dir.mkdir()
    r0 = make_results_row(make_spec("smoke_single", "single", 1, 1, 2048, repeat=0), status="OK")
    (out_dir / "results.jsonl").write_text(json.dumps(r0) + "\n" + '{"name": "smoke_ddp", "status": ')
    proc = _run_py(
        python_bin,
        ["driver/run_sweep.py", "--sweep", "smoke", "--max-nodes", "1", "--accept-stale-env", "--dry-run", "--out", str(out_dir)],
        cwd=repo_root,
    )
    assert proc.returncode == 0, proc.stderr
    planned = [json.loads(ln)["name"] for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    assert "smoke_single" not in planned and "smoke_ddp" in planned


def test_t2_f04_02_corrupt_mem_rank1_json_does_not_crash_parse_logs(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F4-02: Corrupt mem_rank1.json is skipped cleanly while valid mem_rank0.json is parsed."""
    rdir = tmp_path / "corrupt_mem"
    rdir.mkdir()
    (rdir / "rank0.log").write_text(make_rank_log(0, steps=10))
    (rdir / "mem_rank0.json").write_text(json.dumps(make_mem_rank(0, max_allocated_gib=6.5)))
    (rdir / "mem_rank1.json").write_text("{corrupt_json")
    parsed, status = _parse_and_classify(python_bin, repo_root, rdir, rc=0, timed_out=False, nodes=1)
    assert status == "OK"
    assert parsed["peak_alloc_gib_max_rank"] == pytest.approx(6.5)


def test_t2_f04_03_stale_sw_stack_rerun_unless_accept_stale_env(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F4-03: Stale sw row is scheduled for rerun by default, skipped with --accept-stale-env."""
    out_dir = tmp_path / "stale_sw"
    out_dir.mkdir()
    stale_sw = {"torch": "1.0.0", "cuda": "11.0", "nccl": "2.0.0"}
    row = make_results_row(make_spec("smoke_single", "single", 1, 1, 2048, repeat=0), status="OK", sw=stale_sw)
    (out_dir / "results.jsonl").write_text(json.dumps(row) + "\n")

    code = (
        "import sys; sys.path.insert(0, 'driver'); import run_sweep\n"
        "sw = run_sweep.current_sw()\n"
        f"rows = list(run_sweep.read_jsonl(run_sweep.Path({str(out_dir / 'results.jsonl')!r})))\n"
        "print('MATCH=', rows[0].get('sw') == sw)\n"
    )
    proc_cmp = _run_py(python_bin, ["-c", code], cwd=repo_root)
    assert "MATCH= False" in proc_cmp.stdout

    proc_skip = _run_py(
        python_bin,
        ["driver/run_sweep.py", "--sweep", "smoke", "--only", "smoke_single", "--accept-stale-env", "--dry-run", "--out", str(out_dir)],
        cwd=repo_root,
    )
    assert proc_skip.returncode == 0
    assert [ln for ln in proc_skip.stdout.splitlines() if ln.strip().startswith("{")] == []


def test_t2_f04_04_duplicate_step_lines_prefer_non_negative_loss(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F4-04: Duplicate step lines in rank0.log (loss=-1.0 + real loss) prefer loss >= 0."""
    rdir = tmp_path / "dup_steps"
    rdir.mkdir()
    (rdir / "rank0.log").write_text(make_rank_log(0, steps=10, duplicate_neg1_loss=True))
    parsed, status = _parse_and_classify(python_bin, repo_root, rdir, rc=0, timed_out=False, nodes=1)
    assert status == "OK"
    assert parsed["final_loss"] > 0.0
    assert all(x >= 0.0 for x in parsed["loss_curve"])


def test_t2_f04_05_multinode_without_slurm_job_id_raises_assertion(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F4-05: run_sweep.py with nodes > 1 and SLURM_JOB_ID unset fails loudly with AssertionError."""
    env = {k: v for k, v in os.environ.items() if k not in ("SLURM_JOB_ID", "SLURM_JOB_NUM_NODES")}
    proc = _run_py(
        python_bin,
        ["driver/run_sweep.py", "--sweep", "phase3_topology", "--only", "p3_ddp_4x1_s2048", "--max-nodes", "4", "--out", str(tmp_path / "no_slurm")],
        cwd=repo_root,
        env=env,
    )
    assert proc.returncode != 0
    assert "multi-node needs a Slurm allocation" in proc.stderr


# =============================================================================
# F5 Boundaries (5 tests)
# =============================================================================

@pytest.mark.live_workspace
def test_t2_f05_01_audit_rejects_malformed_jsonl_line(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F5-01 (Depends on M2): audit_results.py exits 1 with CHK_JSONL_SCHEMA on malformed JSONL line."""
    ws = build_passing_workspace(tmp_path)
    rj = ws / "results/p3_4x1_40gb/results.jsonl"
    rj.write_text(rj.read_text() + '{"broken_line": \n')
    _assert_audit_fails_check(repo_root, ws / "results", python_bin, tmp_path / "audit.json", "CHK_JSONL_SCHEMA")


@pytest.mark.live_workspace
def test_t2_f05_02_audit_rejects_duplicate_name_repeat(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F5-02 (Depends on M2): audit_results.py exits 1 with CHK_JSONL_SCHEMA on duplicate (name, repeat) rows."""
    ws = build_passing_workspace(tmp_path)
    rj = ws / "results/p3_4x1_40gb/results.jsonl"
    first = rj.read_text().splitlines()[0]
    rj.write_text(rj.read_text() + first + "\n")
    _assert_audit_fails_check(repo_root, ws / "results", python_bin, tmp_path / "audit.json", "CHK_JSONL_SCHEMA")


@pytest.mark.live_workspace
def test_t2_f05_03_audit_rejects_low_memory_misclassified_oom(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F5-03 (Depends on M2): audit_results.py flags OOM with peak_reserved < 0.7 * eff_mem_cap_gib."""
    ws = build_passing_workspace(tmp_path)
    rj = ws / "results/p6_40gb/results.jsonl"
    rows = [json.loads(l) for l in rj.read_text().splitlines() if l.strip()]
    for r in rows:
        if r["name"] == "p6_ddp_1x4_s16384":
            r["peak_reserved_gib_max_rank"] = 2.0
    rj.write_text("".join(json.dumps(r) + "\n" for r in rows))
    _assert_audit_fails_check(repo_root, ws / "results", python_bin, tmp_path / "audit.json", "CHK_OOM_TELEMETRY")


@pytest.mark.live_workspace
def test_t2_f05_04_audit_rejects_invalid_mfu_and_nan_loss(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F5-04 (Depends on M2): audit_results.py flags mfu > 95 and null final_loss on OK rows."""
    ws = build_passing_workspace(tmp_path)
    rj = ws / "results/p3_4x1_40gb/results.jsonl"
    orig_rows = [json.loads(l) for l in rj.read_text().splitlines() if l.strip()]

    bad_mfu = [dict(r) for r in orig_rows]
    bad_mfu[0]["mfu"] = 110.0
    rj.write_text("".join(json.dumps(r) + "\n" for r in bad_mfu))
    _assert_audit_fails_check(repo_root, ws / "results", python_bin, tmp_path / "audit_mfu.json", "CHK_METRICS_AND_TRACES")

    bad_loss = [dict(r) for r in orig_rows]
    bad_loss[0]["final_loss"] = None
    rj.write_text("".join(json.dumps(r) + "\n" for r in bad_loss))
    _assert_audit_fails_check(repo_root, ws / "results", python_bin, tmp_path / "audit_loss.json", "CHK_METRICS_AND_TRACES")


@pytest.mark.live_workspace
def test_t2_f05_05_audit_rejects_incomplete_p6_traces(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F5-05 (Depends on M2): audit_results.py flags profiled OK run missing rank3_trace.json.gz."""
    ws = build_passing_workspace(tmp_path)
    t3 = ws / "results/p6_40gb/p6_ddp_1x4_s2048/titan_out/profiling/traces/iteration_20/rank3_trace.json.gz"
    t3.unlink()
    _assert_audit_fails_check(repo_root, ws / "results", python_bin, tmp_path / "audit.json", "CHK_METRICS_AND_TRACES")


# =============================================================================
# F6 Boundaries (5 tests)
# =============================================================================

def test_t2_f06_01_bench_load_spec_ignores_extra_driver_keys(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F6-01: bench.load_spec() filters unknown driver keys (topo, strategy, repeat) without TypeError."""
    sf = tmp_path / "spec.json"
    sf.write_text(json.dumps(make_spec("extra_k", "ddp", 1, 4, unknown_extra_key="ignored")))
    env = dict(os.environ, BENCH_SPEC=str(sf), PYTHONPATH=str(repo_root))
    proc = _run_py(python_bin, ["-c", "from titan_recipes.bench import load_spec; s = load_spec(); print(s.name)"], cwd=repo_root, env=env)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().splitlines()[-1] == "extra_k"


def test_t2_f06_02_bench_missing_bench_spec_raises_keyerror(repo_root: Path, python_bin: str) -> None:
    """T2-F6-02: bench.load_spec() raises KeyError when BENCH_SPEC env var is absent."""
    env = {k: v for k, v in os.environ.items() if k != "BENCH_SPEC"}
    env["PYTHONPATH"] = str(repo_root)
    proc = _run_py(python_bin, ["-c", "from titan_recipes.bench import load_spec; load_spec()"], cwd=repo_root, env=env)
    assert proc.returncode != 0
    assert "KeyError" in proc.stderr


def test_t2_f06_03_bench_mem_fraction_zero_skips_cuda_cap_call(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F6-03: bench_llama3_1b() calls set_per_process_memory_fraction iff mem_fraction > 0."""
    sf0 = tmp_path / "s0.json"
    sf0.write_text(json.dumps(make_spec("mf0", "single", 1, 1, mem_fraction=0.0, out_dir=str(tmp_path / "o0"))))
    sf1 = tmp_path / "s1.json"
    sf1.write_text(json.dumps(make_spec("mf1", "single", 1, 1, mem_fraction=0.5, out_dir=str(tmp_path / "o1"))))
    code = (
        "import os, torch\n"
        "calls = []\n"
        "torch.cuda.set_per_process_memory_fraction = lambda frac, device=0: calls.append((frac, device))\n"
        "from titan_recipes.bench import bench_llama3_1b\n"
        "bench_llama3_1b()\n"
        "print('CALLS=', calls)\n"
    )
    env0 = dict(os.environ, BENCH_SPEC=str(sf0), LOCAL_RANK="2", TORCHTITAN_ROOT="/pscratch/sd/y/yihsinch/torchtitan", PYTHONPATH=str(repo_root))
    p0 = _run_py(python_bin, ["-c", code], cwd=repo_root, env=env0)
    assert p0.returncode == 0 and "CALLS= []" in p0.stdout

    env1 = dict(env0, BENCH_SPEC=str(sf1))
    p1 = _run_py(python_bin, ["-c", code], cwd=repo_root, env=env1)
    assert p1.returncode == 0 and "CALLS= [(0.5, 2)]" in p1.stdout


@pytest.mark.live_workspace
def test_t2_f06_04_bench_cudagraph_false_with_pp4_unties_embeddings(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F6-04 (Depends on M2): When cudagraph=False and pp=4, disable_cuda_graphs=True and weight tying is False."""
    sf = tmp_path / "s_pp.json"
    sf.write_text(json.dumps(make_spec("pp4_nocg", "pp", 1, 4, cudagraph=False, out_dir=str(tmp_path / "opp"))))
    env = dict(os.environ, BENCH_SPEC=str(sf), TORCHTITAN_ROOT="/pscratch/sd/y/yihsinch/torchtitan", PYTHONPATH=str(repo_root))
    code = (
        "from titan_recipes.bench import bench_llama3_1b\n"
        "cfg = bench_llama3_1b()\n"
        "assert cfg.training.disable_cuda_graphs is True\n"
        "assert cfg.model.enable_weight_tying is False\n"
        "print('OK')\n"
    )
    proc = _run_py(python_bin, ["-c", code], cwd=repo_root, env=env)
    assert proc.returncode == 0 and "OK" in proc.stdout


@pytest.mark.live_workspace
def test_t2_f06_05_audit_catches_cudagraph_false_with_recorded_log(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F6-05 (Depends on M2): audit_results.py catches spec cudagraph=False with cuda_graph=True."""
    ws = build_passing_workspace(tmp_path)
    rj = ws / "results/p6_40gb/results.jsonl"
    rows = [json.loads(l) for l in rj.read_text().splitlines() if l.strip()]
    for r in rows:
        if r["name"] == "p6_ddp_1x4_s2048_nocg":
            r["cuda_graph"] = True
    rj.write_text("".join(json.dumps(r) + "\n" for r in rows))
    _assert_audit_fails_check(repo_root, ws / "results", python_bin, tmp_path / "audit.json", "CHK_CUDAGRAPH_FIDELITY")


# =============================================================================
# F7 Boundaries (5 tests)
# =============================================================================

def test_t2_f07_01_trace_overlap_empty_trace_exits_nonzero(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F7-01: Empty traceEvents=[] exits 1 with 'no usable traces'."""
    tr = make_chrome_trace_gz(tmp_path / "empty_trace.json.gz", empty=True)
    proc = _run_py(python_bin, ["analysis/trace_overlap.py", str(tr), "--csv", str(tmp_path / "o.csv")], cwd=repo_root)
    assert proc.returncode != 0
    assert "no usable traces" in proc.stderr.lower()


def test_t2_f07_02_trace_overlap_single_profiler_step_not_dropped(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F7-02: Trace with only 1 ProfilerStep#0 uses n_steps=1 and positive window_ms."""
    tr = make_chrome_trace_gz(tmp_path / "one_step.json.gz", n_steps=1, gpu_user_annotations_per_step=0, step_dur_us=500_000, comp_dur_us=300_000, coll_dur_us=100_000)
    csv_out = tmp_path / "one.csv"
    proc = _run_py(python_bin, ["analysis/trace_overlap.py", str(tr), "--csv", str(csv_out)], cwd=repo_root)
    assert proc.returncode == 0, proc.stderr
    d = dict(zip(csv_out.read_text().splitlines()[0].split(","), csv_out.read_text().splitlines()[1].split(",")))
    assert int(d["n_steps"]) == 1 and float(d["window_ms"]) >= 500.0


def test_t2_f07_03_trace_overlap_missing_correlation_falls_back_to_cpu_step_window(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F7-03: Missing correlation IDs fall back to cpu_step_window(...) cleanly."""
    tr = make_chrome_trace_gz(tmp_path / "nocorr.json.gz", n_steps=2, gpu_user_annotations_per_step=0, include_correlations=False)
    csv_out = tmp_path / "nocorr.csv"
    proc = _run_py(python_bin, ["analysis/trace_overlap.py", str(tr), "--csv", str(csv_out)], cwd=repo_root)
    assert proc.returncode == 0, proc.stderr
    d = dict(zip(csv_out.read_text().splitlines()[0].split(","), csv_out.read_text().splitlines()[1].split(",")))
    assert d["window_source"].startswith("cpu_step_window(")


def test_t2_f07_04_trace_overlap_100pct_overlap_gives_zero_exposed_comm(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F7-04: 100% overlap between compute and NCCL yields overlap_ratio=1.0 and exposed_comm_ms=0.0."""
    tr = make_chrome_trace_gz(tmp_path / "full_ov.json.gz", n_steps=2, gpu_user_annotations_per_step=0, comp_dur_us=500_000, coll_dur_us=200_000, overlap_us=500_000)
    csv_out = tmp_path / "full.csv"
    proc = _run_py(python_bin, ["analysis/trace_overlap.py", str(tr), "--csv", str(csv_out)], cwd=repo_root)
    assert proc.returncode == 0, proc.stderr
    d = dict(zip(csv_out.read_text().splitlines()[0].split(","), csv_out.read_text().splitlines()[1].split(",")))
    assert float(d["overlap_ratio"]) == pytest.approx(1.0)
    assert float(d["exposed_comm_ms"]) == pytest.approx(0.0)


def test_t2_f07_05_trace_overlap_corrupt_sqlite_missing_table_no_crash(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F7-05: Corrupt .sqlite lacking CUPTI_ACTIVITY_KIND_KERNEL exits cleanly ('no usable traces'), no traceback."""
    sq = make_nsys_sqlite(tmp_path / "bad.sqlite", missing_kernel_table=True)
    proc = _run_py(python_bin, ["analysis/trace_overlap.py", str(sq), "--csv", str(tmp_path / "b.csv")], cwd=repo_root)
    assert proc.returncode != 0
    assert "no usable traces" in proc.stderr.lower()
    assert "OperationalError" not in proc.stderr


# =============================================================================
# F8 Boundaries (5 tests)
# =============================================================================

@pytest.mark.live_workspace
def test_t2_f08_01_audit_detects_spec_only_orphan_dir(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F8-01 (Depends on M2): audit_results.py detects extra spec.json-only orphan dir."""
    ws = build_passing_workspace(tmp_path)
    od = ws / "results/p2_ddp_40gb/p2_fsdp_orphan"
    od.mkdir(parents=True)
    (od / "spec.json").write_text("{}")
    _assert_audit_fails_check(repo_root, ws / "results", python_bin, tmp_path / "audit.json", "CHK_ORPHAN_DIRS")


@pytest.mark.live_workspace
def test_t2_f08_02_audit_flags_dir_missing_results_jsonl(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F8-02 (Depends on M2): audit_results.py flags sweep directory missing results.jsonl."""
    ws = build_passing_workspace(tmp_path)
    (ws / "results/smoke_launchpar_40gb/env").mkdir(parents=True)
    _assert_audit_fails_check(repo_root, ws / "results", python_bin, tmp_path / "audit.json", "CHK_ORPHAN_DIRS")


def test_t2_f08_03_audit_summary_validator_rejects_todo_or_missing_section(tmp_path: Path) -> None:
    """T2-F8-03: verify_ac5 rejects AUDIT_SUMMARY.md containing TODO or missing required section."""
    ws = build_passing_workspace(tmp_path)
    (ws / "AUDIT_SUMMARY.md").write_text("# Audit\nTODO: fill in orphan findings\n")
    with pytest.raises(AssertionError):
        verify_ac5(ws)


@pytest.mark.live_workspace
def test_t2_f08_04_audit_summary_vs_audit_results_consistency(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F8-04 (Depends on M2): Injected anomaly causes audit_results.py failure even if AUDIT_SUMMARY claims clean."""
    ws = build_passing_workspace(tmp_path)
    od = ws / "results/p0_40gb/orphan_leftover"
    od.mkdir(parents=True)
    (od / "spec.json").write_text("{}")
    verify_ac5(ws)  # doc looks clean
    _assert_audit_fails_check(repo_root, ws / "results", python_bin, tmp_path / "audit.json", "CHK_ORPHAN_DIRS")


def test_t2_f08_05_active_run_dirs_not_flagged_as_orphans(tmp_path: Path) -> None:
    """T2-F8-05: Active run directories present in results.jsonl are never classified as orphans."""
    ws = build_passing_workspace(tmp_path)
    from helpers.contracts import verify_clean_workspace_oracle
    info = verify_clean_workspace_oracle(ws)
    assert info["orphans"] == []


# =============================================================================
# F9 Boundaries (5 tests)
# =============================================================================

def test_t2_f09_01_p3_4x1_missing_one_repeat_fails_ac3(tmp_path: Path) -> None:
    """T2-F9-01: p3_4x1_40gb with 29/30 rows (1 repeat missing) fails AC3."""
    ws = build_passing_workspace(tmp_path)
    rj = ws / "results/p3_4x1_40gb/results.jsonl"
    lines = rj.read_text().splitlines()
    rj.write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(AssertionError, match="30 rows"):
        verify_ac3(ws)


def test_t2_f09_02_p3_4x1_one_error_among_ok_fails_ac3(tmp_path: Path) -> None:
    """T2-F9-02: Single ERROR row among 29 OK rows in p3_4x1_40gb fails AC3."""
    ws = build_passing_workspace(tmp_path)
    rj = ws / "results/p3_4x1_40gb/results.jsonl"
    rows = [json.loads(l) for l in rj.read_text().splitlines() if l.strip()]
    rows[-1]["status"] = "ERROR"
    rj.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(AssertionError):
        verify_ac3(ws)


def test_t2_f09_03_p6_oom_without_mem_telemetry_fails_ac3(tmp_path: Path) -> None:
    """T2-F9-03: p6_ddp_4x1_s16384 OOM lacking peak_reserved_gib_max_rank fails AC3."""
    ws = build_passing_workspace(tmp_path)
    rj = ws / "results/p6_40gb/results.jsonl"
    rows = [json.loads(l) for l in rj.read_text().splitlines() if l.strip()]
    for r in rows:
        if r["name"] == "p6_ddp_4x1_s16384":
            r["status"] = "OOM"
            r["peak_reserved_gib_max_rank"] = None
    rj.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(AssertionError, match="memory telemetry"):
        verify_ac3(ws)


def test_t2_f09_04_p3_4x1_80gb_contamination_fails_ac3(tmp_path: Path) -> None:
    """T2-F9-04: A100-SXM4-80GB in p3_4x1_40gb/mem_rank0.json fails AC3 40GB purity gate."""
    ws = build_passing_workspace(tmp_path)
    (ws / "results/p3_4x1_40gb/p3_ddp_4x1_s2048_r0/mem_rank0.json").write_text(json.dumps(make_mem_rank(0, device_name="NVIDIA A100-SXM4-80GB")))
    with pytest.raises(AssertionError):
        verify_ac3(ws)


def test_t2_f09_05_p3_ddp_4x1_high_cv_fails_ac3(tmp_path: Path) -> None:
    """T2-F9-05: Repeat CV=12% across _r0.._r2 fails AC3 stability gate."""
    ws = build_passing_workspace(tmp_path)
    rj = ws / "results/p3_4x1_40gb/results.jsonl"
    rows = [json.loads(l) for l in rj.read_text().splitlines() if l.strip()]
    tps_vals = [5000.0, 5000.0, 6500.0]
    idx = 0
    for r in rows:
        if r["name"].startswith("p3_ddp_4x1_s2048_r"):
            r["tps_per_gpu"] = tps_vals[idx]; idx += 1
    rj.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(AssertionError, match="High CV"):
        verify_ac3(ws)


# =============================================================================
# F10 Boundaries (5 tests)
# =============================================================================

def test_t2_f10_01_rerun_failing_unknown_cell_exits_nonzero(repo_root: Path, python_bin: str) -> None:
    """T2-F10-01: rerun_failing.py --cells unknown_cell exits non-zero."""
    proc = _run_py(python_bin, ["driver/rerun_failing.py", "--cells", "unknown_cell", "--dry-run"], cwd=repo_root)
    assert proc.returncode != 0
    assert "unknown cell" in proc.stderr.lower()


def test_t2_f10_02_rerun_failing_rejects_cached_80gb_for_40gb_cell(repo_root: Path, python_bin: str) -> None:
    """T2-F10-02: rerun_failing.already_refreshed() rejects 80GB cached row when cell expects 40GB."""
    row_80 = make_results_row(make_spec("p3_tp_2x2_s2048_r0", "tp", 2, 2), device_name="NVIDIA A100-SXM4-80GB")
    code = (
        "import json, sys; sys.path.insert(0, 'driver'); import rerun_failing\n"
        f"row = json.loads({json.dumps(json.dumps(row_80))})\n"
        "print('REUSE=', rerun_failing.already_refreshed(row, row['sw'], '40GB'))\n"
    )
    proc = _run_py(python_bin, ["-c", code], cwd=repo_root)
    assert proc.returncode == 0
    assert "REUSE= False" in proc.stdout


@pytest.mark.live_workspace
def test_t2_f10_03_audit_flags_mixed_transport_across_repeats(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F10-03 (Depends on M2): audit_results.py flags mixed gdr0 vs gdrloc within repeat group."""
    ws = build_passing_workspace(tmp_path)
    rj = ws / "results/p3_4x1_40gb/results.jsonl"
    rows = [json.loads(l) for l in rj.read_text().splitlines() if l.strip()]
    for r in rows:
        if r["name"] == "p3_tp_4x1_s2048_r2":
            r["step_env"]["nccl_env"]["NCCL_NET_GDR_LEVEL"] = "PHB"
            r["step_env"]["nccl_env"]["NCCL_NET_GDR_READ"] = "0"
    rj.write_text("".join(json.dumps(r) + "\n" for r in rows))
    _assert_audit_fails_check(repo_root, ws / "results", python_bin, tmp_path / "audit.json", "CHK_TRANSPORT")


def test_t2_f10_04_nocg_cuda_graph_true_rejected_by_ac6(tmp_path: Path, python_bin: str) -> None:
    """T2-F10-04: p6_ddp_1x4_s2048_nocg with cudagraph=False and cuda_graph=True fails AC6."""
    ws = build_passing_workspace(tmp_path)
    rj = ws / "results/p6_40gb/results.jsonl"
    rows = [json.loads(l) for l in rj.read_text().splitlines() if l.strip()]
    for r in rows:
        if r["name"] == "p6_ddp_1x4_s2048_nocg":
            r["cuda_graph"] = True
    rj.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(AssertionError, match="cudagraph mismatch"):
        verify_ac6(ws, python_bin=python_bin)


def test_t2_f10_05_aggregate_rejects_mixed_sw_without_flag(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F10-05: aggregate.py exits non-zero on mixed software stacks unless --allow-mixed-sw is passed."""
    rj = tmp_path / "mixed_sw.jsonl"
    r1 = make_results_row(make_spec("r1", "ddp", 1, 4), sw={"torch": "2.15", "cuda": "13.0", "nccl": "2.30", "torchtitan": "aaa"})
    r2 = make_results_row(make_spec("r2", "fsdp", 1, 4), sw={"torch": "2.16", "cuda": "13.2", "nccl": "2.32", "torchtitan": "bbb"})
    rj.write_text(json.dumps(r1) + "\n" + json.dumps(r2) + "\n")
    p_fail = _run_py(python_bin, ["analysis/aggregate.py", str(rj), "--out", str(tmp_path / "f1")], cwd=repo_root)
    assert p_fail.returncode != 0
    assert "mix multiple software stacks" in p_fail.stderr
    p_ok = _run_py(python_bin, ["analysis/aggregate.py", str(rj), "--allow-mixed-sw", "--out", str(tmp_path / "f2")], cwd=repo_root)
    assert p_ok.returncode == 0


# =============================================================================
# F11 Boundaries (5 tests)
# =============================================================================

def test_t2_f11_01_aggregate_empty_jsonl_exits_nonzero(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F11-01: aggregate.py exits 1 on empty JSONL input."""
    rj = tmp_path / "empty.jsonl"
    rj.write_text("\n")
    proc = _run_py(python_bin, ["analysis/aggregate.py", str(rj), "--out", str(tmp_path / "figs")], cwd=repo_root)
    assert proc.returncode != 0
    assert "no complete JSON lines" in proc.stderr


def test_t2_f11_02_aggregate_dedup_keep_last_over_error(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F11-02: aggregate.py deduplicates (name, repeat) with keep='last', replacing earlier ERROR."""
    rj = tmp_path / "dup.jsonl"
    r_err = make_results_row(make_spec("p3_ddp_4x1_s2048_r0", "ddp", 4, 1), status="ERROR", rc=134)
    r_ok = make_results_row(make_spec("p3_ddp_4x1_s2048_r0", "ddp", 4, 1), status="OK", tps_per_gpu=5100.0)
    rj.write_text(json.dumps(r_err) + "\n" + json.dumps(r_ok) + "\n")
    figs = tmp_path / "figs"
    proc = _run_py(python_bin, ["analysis/aggregate.py", str(rj), "--out", str(figs)], cwd=repo_root)
    assert proc.returncode == 0, proc.stderr
    lines = (figs / "summary.csv").read_text().splitlines()
    assert len(lines) == 2 and ",OK," in lines[1]


def test_t2_f11_03_aggregate_combine_status_worst_wins(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F11-03: aggregate.py combine_status reports ERROR when one repeat is OK and another is ERROR."""
    rj = tmp_path / "worst.jsonl"
    r0 = make_results_row(make_spec("p3_ddp_4x1_s2048_r0", "ddp", 4, 1, repeat=0), status="OK", tps_per_gpu=5100.0)
    r1 = make_results_row(make_spec("p3_ddp_4x1_s2048_r1", "ddp", 4, 1, repeat=1), status="ERROR", rc=134)
    rj.write_text(json.dumps(r0) + "\n" + json.dumps(r1) + "\n")
    figs = tmp_path / "figs"
    proc = _run_py(python_bin, ["analysis/aggregate.py", str(rj), "--out", str(figs)], cwd=repo_root)
    assert proc.returncode == 0, proc.stderr
    assert ",ERROR," in (figs / "summary.csv").read_text()


def test_t2_f11_04_aggregate_separates_40gb_and_80gb(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T2-F11-04: aggregate.py never merges 40GB and 80GB rows into one summary row."""
    rj = tmp_path / "hw.jsonl"
    r40 = make_results_row(make_spec("p2_ddp_40", "ddp", 1, 4, 2048), device_name="NVIDIA A100-SXM4-40GB", total_memory_gib=39.49)
    r80 = make_results_row(make_spec("p2_ddp_80", "ddp", 1, 4, 2048), device_name="NVIDIA A100-SXM4-80GB", total_memory_gib=79.25)
    rj.write_text(json.dumps(r40) + "\n" + json.dumps(r80) + "\n")
    figs = tmp_path / "figs"
    proc = _run_py(python_bin, ["analysis/aggregate.py", str(rj), "--out", str(figs)], cwd=repo_root)
    assert proc.returncode == 0, proc.stderr
    lines = (figs / "summary.csv").read_text().splitlines()
    assert len(lines) == 3  # header + 40GB row + 80GB row


def test_t2_f11_05_stale_results_summary_rejected_by_ac6(tmp_path: Path, python_bin: str) -> None:
    """T2-F11-05: RESULTS_SUMMARY.md retaining stale 'remaining failures' / '12 ERROR' fails AC6."""
    ws = build_passing_workspace(tmp_path)
    (ws / "RESULTS_SUMMARY.md").write_text("The remaining failures are the 4-node DDP/HSDP cells (12 ERROR).")
    with pytest.raises(AssertionError, match="Stale"):
        verify_ac6(ws, python_bin=python_bin)


# =============================================================================
# F12 Boundaries (5 tests)
# =============================================================================

def test_t2_f12_01_sweep_sbatch_without_perlmutter_env_exits_1(tmp_path: Path, repo_root: Path) -> None:
    """T2-F12-01: sweep.sbatch exits 1 with clear error when REPO_ROOT lacks env/perlmutter_env.sh."""
    empty_repo = tmp_path / "empty_repo"
    empty_repo.mkdir()
    env = dict(os.environ, REPO_ROOT=str(empty_repo), SLURM_SUBMIT_DIR=str(empty_repo))
    proc = subprocess.run(["bash", str(repo_root / "slurm/sweep.sbatch"), "smoke", str(tmp_path / "out")], env=env, capture_output=True, text=True)
    assert proc.returncode == 1
    assert "perlmutter_env.sh not found" in proc.stderr


def test_t2_f12_02_sweep_sbatch_missing_positional_args_exits_1(tmp_path: Path, repo_root: Path) -> None:
    """T2-F12-02: sweep.sbatch with < 2 positional arguments exits 1 printing usage."""
    env = dict(os.environ, REPO_ROOT=str(repo_root), SLURM_SUBMIT_DIR=str(repo_root))
    proc = subprocess.run(["bash", str(repo_root / "slurm/sweep.sbatch"), "smoke"], env=env, capture_output=True, text=True)
    assert proc.returncode == 1
    assert "Usage:" in proc.stderr


def test_t2_f12_03_sweeps_mk_rejects_bad_tp_and_degree_product(repo_root: Path, python_bin: str) -> None:
    """T2-F12-03: sweeps.mk() raises ValueError for tp > 8 or dp*tp*pp != world."""
    code = (
        "import sys; sys.path.insert(0, 'driver'); import sweeps\n"
        "for args in [('bad_tp', 'tp', 4, 4), ('bad_prod', 'hybrid', 2, 4)]:\n"
        "    try:\n"
        "        kw = {'dp_shard': 2, 'tp': 2, 'pp': 1} if args[0] == 'bad_prod' else {}\n"
        "        sweeps.mk(*args, **kw)\n"
        "        raise SystemExit('FAILED TO RAISE')\n"
        "    except ValueError:\n"
        "        pass\n"
        "print('OK')\n"
    )
    proc = _run_py(python_bin, ["-c", code], cwd=repo_root)
    assert proc.returncode == 0 and "OK" in proc.stdout


def test_t2_f12_04_launch_titan_missing_torchtitan_root_exits_2(tmp_path: Path, repo_root: Path) -> None:
    """T2-F12-04: slurm/launch_titan.sh exits 2 immediately when TORCHTITAN_ROOT does not exist."""
    env = dict(os.environ, TORCHTITAN_ROOT=str(tmp_path / "nonexistent_tt"), RUN_DIR=str(tmp_path / "r"), GPN="1", SLURM_PROCID="0", SLURM_NTASKS="1", SLURM_LOCALID="0")
    proc = subprocess.run(["bash", str(repo_root / "slurm/launch_titan.sh")], env=env, capture_output=True, text=True)
    assert proc.returncode == 2


def _fmt_wall(secs: int) -> str:
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def test_t2_f12_05_qos_validator_rejects_overtime_and_missing_account(
    tmp_path: Path, repo_root: Path, python_bin: str
) -> None:
    """T2-F12-05: Real SUT sweep budgets enforce QoS bounds, wrong account rejection, and mixed GPU HW abort."""
    p_p3 = _run_py(
        python_bin,
        ["driver/run_sweep.py", "--sweep", "phase3_topology", "--only", "p3_ddp_4x1_s2048", "--max-nodes", "4", "--repeats", "3", "--dry-run", "--out", str(tmp_path / "p3")],
        cwd=repo_root,
    )
    assert p_p3.returncode == 0, p_p3.stderr
    t_p3 = _fmt_wall(sum(int(json.loads(l)["timeout_s"]) for l in p_p3.stdout.splitlines() if l.strip().startswith("{")))
    with pytest.raises(AssertionError):
        verify_slurm_qos_policy("debug", t_p3, "m5421_g")
    with pytest.raises(AssertionError):
        verify_slurm_qos_policy("regular", t_p3, "m5421_g")

    p_full = _run_py(
        python_bin,
        ["driver/run_sweep.py", "--sweep", "phase3_topology", "--only", "4x1", "--max-nodes", "4", "--repeats", "3", "--dry-run", "--out", str(tmp_path / "full")],
        cwd=repo_root,
    )
    assert p_full.returncode == 0, p_full.stderr
    t_full = _fmt_wall(sum(int(json.loads(l)["timeout_s"]) for l in p_full.stdout.splitlines() if l.strip().startswith("{")))
    with pytest.raises(AssertionError):
        verify_slurm_qos_policy("interactive", t_full, "m5421_g")
    verify_slurm_qos_policy("regular", t_full, "m5421_g")
    with pytest.raises(AssertionError):
        verify_slurm_qos_policy("regular", "01:30:00", "m5421_g")

    sb_dirs = parse_sbatch_directives(repo_root / "slurm/sweep.sbatch")
    with pytest.raises(AssertionError):
        verify_slurm_qos_policy(sb_dirs["-q"][0], sb_dirs["-t"][0], "other_acct")

    shims = create_slurm_shims(tmp_path, python_bin)
    env = shims["build_env"]({
        "REPO_ROOT": str(repo_root),
        "SLURM_SUBMIT_DIR": str(repo_root),
        "SLURM_JOB_ID": "9125",
        "SLURM_JOB_NUM_NODES": "4",
        "SLURM_JOB_NODELIST": "nid[001001-001004]",
        "SHIM_GPU_MEM_MIB": "40960\n81920",
    })
    p_mixed = subprocess.run(
        ["bash", str(repo_root / "slurm/sweep.sbatch"), "phase3_topology", str(tmp_path / "p3_4x1_40gb"), "--only", "p3_ddp_4x1_s2048", "--max-nodes", "4", "--dry-run"],
        env=env,
        capture_output=True, text=True, timeout=60,
    )
    assert p_mixed.returncode == 1
    assert "mixed GPU memory classes" in p_mixed.stderr
