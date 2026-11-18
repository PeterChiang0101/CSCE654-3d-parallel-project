"""Tier 1 Feature Coverage: 60 isolated tests (5 per feature F1-F12)."""
from __future__ import annotations

import json
import os
import re
import shutil
import statistics
import subprocess
from pathlib import Path

import pytest

from helpers.contracts import (
    diagnose_4x1_run_dir,
    parse_sbatch_directives,
    run_audit_cli,
    verify_slurm_concurrency,
    verify_slurm_hw_pinning,
    verify_slurm_qos_policy,
)
from helpers.slurm_shims import create_slurm_shims
from helpers.workspace_builder import (
    DEFAULT_NCCL_ENV_LOC,
    DEFAULT_NCCL_ENV_PHB,
    DEFAULT_SW,
    build_passing_workspace,
    make_chrome_trace_gz,
    make_mem_rank,
    make_nsys_sqlite,
    make_rank_log,
    make_results_row,
    make_spec,
    make_step_env,
)


def _run_py(python_bin: str, args: list[str], cwd: Path, env: dict[str, str] | None = None, timeout: int = 90) -> subprocess.CompletedProcess[str]:
    return subprocess.run([python_bin, *args], cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout)


# =============================================================================
# F1: 4x1 DDP/HSDP Failure Diagnosis (5 tests)
# =============================================================================

def test_t1_f01_01_ddp_4x1_watchdog_and_triton_signature(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F1-01: Extract WorkNCCL 300s timeout, GDR 1, static_triton_launcher, and FlightRecorder signature."""
    rdir = tmp_path / "p3_ddp_4x1_s2048_r0"
    rdir.mkdir()
    (rdir / "spec.json").write_text(json.dumps(make_spec("p3_ddp_4x1_s2048_r0", "ddp", 4, 1, 2048)))
    (rdir / "step_env_rank0.json").write_text(json.dumps(make_step_env(nccl_env=DEFAULT_NCCL_ENV_PHB)))
    for r in range(4):
        (rdir / f"rank{r}.log").write_text(
            make_rank_log(r, steps=0, cuda_graph=False, watchdog_ms=300282, flight_recorder_timeout=True, static_triton=True)
        )
    ev = diagnose_4x1_run_dir(rdir)
    assert ev["n_logs"] == 4
    assert 300282 in ev["timeouts_ms"]
    assert ev["gdr_1"] is True
    assert ev["static_triton"] is True
    assert ev["flight_recorder_timeout"] is True
    assert ev["mem_files"] == 0

    proc = _run_py(
        python_bin,
        ["-c", f"import sys; sys.path.insert(0, 'driver'); import run_sweep; p=run_sweep.parse_logs(run_sweep.Path({str(rdir)!r}), 5); print(run_sweep.classify(run_sweep.Path({str(rdir)!r}), 134, False, p, 4))"],
        cwd=repo_root,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip().splitlines()[-1] == "ERROR"


def test_t1_f01_02_hsdp_4x1_post_step_timeout_vs_cold_abort(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F1-02: Distinguish post-step-2 100s HSDP timeout (mesh_dp_replicate) from cold-compile 600s abort."""
    r2 = tmp_path / "p3_hsdp_4x1_s2048_r2"
    r0 = tmp_path / "p3_hsdp_4x1_s2048_r0"
    r2.mkdir(); r0.mkdir()
    (r2 / "rank0.log").write_text(
        make_rank_log(0, steps=2, cuda_graph=False, watchdog_ms=100469, comm_name="mesh_dp_replicate:0e50f7fe")
    )
    (r0 / "rank0.log").write_text(
        make_rank_log(0, steps=0, cuda_graph=False, watchdog_ms=600120, comm_name="mesh_dp_shard:3722ef32")
    )
    ev2 = diagnose_4x1_run_dir(r2)
    ev0 = diagnose_4x1_run_dir(r0)
    assert 100469 in ev2["timeouts_ms"]
    assert any("mesh_dp_replicate" in c for c in ev2["comm_names"])
    assert 600120 in ev0["timeouts_ms"]
    assert any("mesh_dp_shard" in c for c in ev0["comm_names"])

    for rdir, exp_steps in ((r2, 2), (r0, None)):
        code = (
            "import json, sys; sys.path.insert(0, 'driver'); import run_sweep\n"
            f"p = run_sweep.parse_logs(run_sweep.Path({str(rdir)!r}), 5)\n"
            f"st = run_sweep.classify(run_sweep.Path({str(rdir)!r}), 134, False, p, 4)\n"
            "print(json.dumps({'parsed': p, 'status': st}))\n"
        )
        proc = _run_py(python_bin, ["-c", code], cwd=repo_root)
        assert proc.returncode == 0, proc.stderr
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        assert res["status"] == "ERROR"
        assert res["parsed"]["n_steady"] == 0
        assert res["parsed"]["nccl_net"] == ["AWS Libfabric"]
        assert res["parsed"].get("n_logged_steps") == exp_steps


def test_t1_f01_03_p6_ddp_4x1_profiled_reproduces_signature(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F1-03: Verify p6_ddp_4x1_s{2048,16384} with profile=True reproduce identical GDR 1 + 300s signature and ERROR status."""
    for seq in (2048, 16384):
        rdir = tmp_path / f"p6_ddp_4x1_s{seq}"
        rdir.mkdir()
        (rdir / "spec.json").write_text(json.dumps(make_spec(rdir.name, "ddp", 4, 1, seq, steps=30, profile=True)))
        (rdir / "rank0.log").write_text(make_rank_log(0, steps=0, cuda_graph=False, watchdog_ms=300881, static_triton=True))
        ev = diagnose_4x1_run_dir(rdir)
        assert ev["gdr_1"] is True
        assert 300881 in ev["timeouts_ms"]
        code = (
            "import json, sys; sys.path.insert(0, 'driver'); import run_sweep\n"
            f"p = run_sweep.parse_logs(run_sweep.Path({str(rdir)!r}), 5)\n"
            f"st = run_sweep.classify(run_sweep.Path({str(rdir)!r}), 134, False, p, 4)\n"
            "print(json.dumps({'parsed': p, 'status': st}))\n"
        )
        proc = _run_py(python_bin, ["-c", code], cwd=repo_root)
        assert proc.returncode == 0, proc.stderr
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        assert res["status"] == "ERROR"
        assert res["parsed"]["n_steady"] == 0

    shims = create_slurm_shims(tmp_path, python_bin)
    env = shims["build_env"]({"SLURM_JOB_ID": "9003", "SLURM_JOB_NUM_NODES": "4", "SHIM_BEHAVIOR": "error"})
    p6_out = tmp_path / "p6_err"
    proc_sw = _run_py(
        python_bin,
        ["driver/run_sweep.py", "--sweep", "phase6_profile", "--only", "p6_ddp_4x1", "--max-nodes", "4", "--out", str(p6_out)],
        cwd=repo_root,
        env=env,
    )
    assert proc_sw.returncode == 0, proc_sw.stderr
    rows = {r["name"]: r for r in (json.loads(l) for l in (p6_out / "results.jsonl").read_text().splitlines() if l.strip())}
    assert set(rows) == {"p6_ddp_4x1_s2048", "p6_ddp_4x1_s16384"}
    for r in rows.values():
        assert r["status"] == "ERROR"
        assert r["rc"] == 134
        assert r["n_steady"] == 0
        assert r["cuda_graph"] is False


def test_t1_f01_04_step_env_phb_vs_tp_4x1_loc(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F1-04: Confirm unguarded 4x1 ddp records NCCL_NET_GDR_LEVEL=PHB while tp_4x1 forces LOC via launch_titan.sh."""
    shims = create_slurm_shims(tmp_path, python_bin)
    ddp_out = tmp_path / "ddp_out"
    ddp_env = shims["build_env"]({
        "SLURM_JOB_ID": "9004",
        "SLURM_JOB_NUM_NODES": "4",
        "NCCL_NET_GDR_LEVEL": "PHB",
        "SHIM_BEHAVIOR": "error",
    })
    ddp_code = (
        "import sys; sys.path.insert(0, 'driver'); from sweeps import SWEEPS; import run_sweep\n"
        "spec = [s for s in SWEEPS['phase3_topology']() if s['name'] == 'p3_ddp_4x1_s2048'][0]\n"
        f"run_sweep.run_one(spec, run_sweep.Path({str(ddp_out)!r}), timeout=60, warmup=5, multi_node_defaults=False)\n"
    )
    p_ddp = _run_py(python_bin, ["-c", ddp_code], cwd=repo_root, env=ddp_env)
    assert p_ddp.returncode == 0, p_ddp.stderr

    tp_out = tmp_path / "tp_out"
    tp_env = shims["build_env"]({
        "SLURM_JOB_ID": "9004",
        "SLURM_JOB_NUM_NODES": "4",
        "NCCL_NET_GDR_LEVEL": "PHB",
        "SHIM_BEHAVIOR": "ok",
    })
    p_tp = _run_py(
        python_bin,
        ["driver/run_sweep.py", "--sweep", "phase3_topology", "--only", "p3_tp_4x1_s2048", "--max-nodes", "4", "--out", str(tp_out)],
        cwd=repo_root,
        env=tp_env,
    )
    assert p_tp.returncode == 0, p_tp.stderr

    ev_ddp = diagnose_4x1_run_dir(ddp_out / "p3_ddp_4x1_s2048")
    ev_tp = diagnose_4x1_run_dir(tp_out / "p3_tp_4x1_s2048")
    assert ev_ddp["nccl_env"]["NCCL_NET_GDR_LEVEL"] == "PHB"
    assert 300282 in ev_ddp["timeouts_ms"]
    assert ev_tp["nccl_env"]["NCCL_NET_GDR_LEVEL"] == "LOC"
    # Negative check on clean OK run dir
    assert ev_tp["timeouts_ms"] == []
    assert ev_tp["gdr_1"] is False
    assert ev_tp["flight_recorder_timeout"] is False


def test_t1_f01_05_collective_tests_gap_detection_and_ac2_gate(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F1-05: Pre-fix gdr0/nograph collective_tests fails AC2 via test_collectives.py; rdvz_xnic2 satisfies it."""
    from helpers.contracts import verify_ac2

    # 1. Dry-run verifies test_collectives.py offers gdrloc/rdvz/rdvz_xnic2 on both ddp_4x1 and hsdp_4x1
    dry_env = dict(os.environ, SLURM_JOB_ID="9005", SLURM_JOB_NUM_NODES="4")
    dry_proc = _run_py(
        python_bin,
        [
            "driver/test_collectives.py",
            "--out", str(tmp_path / "ct_dry"),
            "--targets", "p3_ddp_4x1_s2048,p3_hsdp_4x1_s2048",
            "--variants", "gdrloc,rdvz,rdvz_xnic2",
            "--dry-run",
        ],
        cwd=repo_root,
        env=dry_env,
    )
    assert dry_proc.returncode == 0, dry_proc.stderr
    plans = [json.loads(ln) for ln in dry_proc.stdout.splitlines() if ln.strip().startswith("{")]
    assert {p["name"] for p in plans} == {
        "p3_ddp_4x1_s2048__gdrloc", "p3_ddp_4x1_s2048__rdvz", "p3_ddp_4x1_s2048__rdvz_xnic2",
        "p3_hsdp_4x1_s2048__gdrloc", "p3_hsdp_4x1_s2048__rdvz", "p3_hsdp_4x1_s2048__rdvz_xnic2",
    }

    # 2. Run test_collectives.py with pre-fix variants (gdr0,nograph on ddp_4x1) in error mode -> verify_ac2 rejects
    shims = create_slurm_shims(tmp_path, python_bin)
    ws = build_passing_workspace(tmp_path / "ws")
    ct_dir = ws / "results/collective_tests"
    for p in list(ct_dir.iterdir()):
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()

    err_env = shims["build_env"]({"SLURM_JOB_ID": "9006", "SLURM_JOB_NUM_NODES": "4", "SHIM_BEHAVIOR": "error"})
    p_err = _run_py(
        python_bin,
        ["driver/test_collectives.py", "--out", str(ct_dir), "--targets", "p3_ddp_4x1_s2048", "--variants", "gdr0,nograph"],
        cwd=repo_root,
        env=err_env,
    )
    assert p_err.returncode == 0, p_err.stderr
    err_rows = [json.loads(l) for l in (ct_dir / "results.jsonl").read_text().splitlines() if l.strip()]
    assert {r["variant"] for r in err_rows} == {"gdr0", "nograph"}
    assert all(r["status"] == "ERROR" for r in err_rows)
    with pytest.raises(AssertionError, match="Missing passing pre-benchmark verification row"):
        verify_ac2(ws)

    # 3. Run test_collectives.py with rdvz_xnic2 on ddp_4x1 + hsdp_4x1 -> verify_ac2 passes (pre-benchmark workspace)
    shutil.rmtree(ws / "results/p3_4x1_40gb")
    ok_env = shims["build_env"]({"SLURM_JOB_ID": "9007", "SLURM_JOB_NUM_NODES": "4", "SHIM_BEHAVIOR": "ok"})
    p_ok = _run_py(
        python_bin,
        ["driver/test_collectives.py", "--out", str(ct_dir), "--targets", "p3_ddp_4x1_s2048,p3_hsdp_4x1_s2048", "--variants", "rdvz_xnic2"],
        cwd=repo_root,
        env=ok_env,
    )
    assert p_ok.returncode == 0, p_ok.stderr
    for target in ("p3_ddp_4x1_s2048__rdvz_xnic2", "p3_hsdp_4x1_s2048__rdvz_xnic2"):
        nccl_env = json.loads((ct_dir / target / "step_env_rank0.json").read_text())["nccl_env"]
        assert nccl_env.get("FI_CXI_RDZV_THRESHOLD") == "0"
        assert nccl_env.get("NCCL_CROSS_NIC") == "2"
    verify_ac2(ws)


# =============================================================================
# F2: 4x1 Slurm Probe & Driver/Env Fix (5 tests)
# =============================================================================

def test_t1_f02_01_test_collectives_dry_run_ddp_hsdp_variants(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F2-01: test_collectives.py --dry-run emits valid gdrloc/rdvz JSON plans for 4x1 ddp & hsdp."""
    env = dict(os.environ, SLURM_JOB_ID="999", SLURM_JOB_NUM_NODES="4")
    out_dir = tmp_path / "ct"
    proc = _run_py(
        python_bin,
        [
            "driver/test_collectives.py",
            "--out", str(out_dir),
            "--targets", "p3_ddp_4x1_s2048,p3_hsdp_4x1_s2048",
            "--variants", "gdrloc,rdvz",
            "--dry-run",
        ],
        cwd=repo_root,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    plans = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    assert len(plans) == 4
    by_name = {p["name"]: p for p in plans}
    assert by_name["p3_ddp_4x1_s2048__gdrloc"]["extra_env"]["NCCL_NET_GDR_LEVEL"] == "LOC"
    assert by_name["p3_hsdp_4x1_s2048__rdvz"]["extra_env"]["FI_CXI_RDZV_THRESHOLD"] == "0"


@pytest.mark.live_workspace
def test_t1_f02_02_run_sweep_applies_ddp_4x1_transport_fix(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F2-02 (Depends on M1): run_sweep.py applies non-PHB transport override to 4x1 DDP."""
    shims = create_slurm_shims(tmp_path, python_bin)
    env = shims["build_env"]({"SLURM_JOB_ID": "9001", "SLURM_JOB_NUM_NODES": "4", "NCCL_NET_GDR_LEVEL": "PHB"})
    out_dir = tmp_path / "out_ddp"
    proc = _run_py(
        python_bin,
        ["driver/run_sweep.py", "--sweep", "phase3_topology", "--only", "p3_ddp_4x1_s2048", "--max-nodes", "4", "--out", str(out_dir)],
        cwd=repo_root,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    step_env = json.loads((out_dir / "p3_ddp_4x1_s2048/step_env_rank0.json").read_text())["nccl_env"]
    assert step_env.get("NCCL_DEBUG") == "INFO"
    fixed = (
        step_env.get("NCCL_NET_GDR_LEVEL") == "LOC"
        or step_env.get("NCCL_NET_GDR_READ") == "0"
        or step_env.get("FI_CXI_RDZV_THRESHOLD") == "0"
    )
    assert fixed, f"Expected 4x1 DDP transport fix in step_env, got {step_env}"


@pytest.mark.live_workspace
def test_t1_f02_03_run_sweep_applies_hsdp_4x1_fix_not_1x4(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F2-03 (Depends on M1): run_sweep.py applies transport fix to 4x1 HSDP while leaving 1x4 untouched."""
    shims = create_slurm_shims(tmp_path, python_bin)
    env = shims["build_env"]({"SLURM_JOB_ID": "9002", "SLURM_JOB_NUM_NODES": "4", "NCCL_NET_GDR_LEVEL": "PHB"})
    out_dir = tmp_path / "out_hsdp"
    proc = _run_py(
        python_bin,
        ["driver/run_sweep.py", "--sweep", "phase3_topology", "--only", "hsdp", "--max-nodes", "4", "--out", str(out_dir)],
        cwd=repo_root,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    env_4x1 = json.loads((out_dir / "p3_hsdp_4x1_s2048/step_env_rank0.json").read_text())["nccl_env"]
    env_1x4 = json.loads((out_dir / "p3_hsdp_1x4_s2048/step_env_rank0.json").read_text())["nccl_env"]
    assert (
        env_4x1.get("NCCL_NET_GDR_LEVEL") == "LOC"
        or env_4x1.get("NCCL_NET_GDR_READ") == "0"
        or env_4x1.get("FI_CXI_RDZV_THRESHOLD") == "0"
    )
    assert env_1x4.get("NCCL_NET_GDR_LEVEL") == "PHB"


@pytest.mark.live_workspace
def test_t1_f02_04_launch_titan_exports_flight_recorder_env(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F2-04 (Depends on M1): slurm/launch_titan.sh exports TORCH_INCLUDE_STACK_TRACE=0 / TORCH_FR_DUMP_ON_TIMEOUT=1."""
    shims = create_slurm_shims(tmp_path, python_bin)
    # Replace fake torchtitan train with env dumper
    (shims["torchtitan_root"] / "torchtitan/train.py").write_text(
        "import json, os; from pathlib import Path\n"
        "(Path(os.environ['RUN_DIR']) / 'captured_torch_env.json').write_text(json.dumps({k:v for k,v in os.environ.items() if k.startswith('TORCH_')}))\n"
    )
    run_dir = tmp_path / "run_fr"
    spec_f = tmp_path / "spec.json"
    spec_f.write_text(json.dumps(make_spec("fr_test", "ddp", 1, 1)))
    env = shims["build_env"]({
        "SLURM_PROCID": "0", "SLURM_NTASKS": "1", "SLURM_LOCALID": "0",
        "SLURM_STEP_NODELIST": "nid001001", "BENCH_SPEC": str(spec_f),
        "RUN_DIR": str(run_dir), "GPN": "1",
    })
    proc = subprocess.run(["bash", str(repo_root / "slurm/launch_titan.sh")], env=env, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    torch_env = json.loads((run_dir / "captured_torch_env.json").read_text())
    assert torch_env.get("TORCH_INCLUDE_STACK_TRACE") == "0" or torch_env.get("TORCH_FR_DUMP_ON_TIMEOUT") == "1"


def test_t1_f02_05_run_sweep_records_aws_libfabric_ok(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F2-05: run_sweep.py via stub srun emitting AWS Libfabric records status=OK and nccl_socket_seen=False."""
    shims = create_slurm_shims(tmp_path, python_bin)
    env = shims["build_env"]({"SLURM_JOB_ID": "9003", "SLURM_JOB_NUM_NODES": "4"})
    out_dir = tmp_path / "out_ok"
    proc = _run_py(
        python_bin,
        ["driver/run_sweep.py", "--sweep", "phase3_topology", "--only", "p3_tp_4x1_s2048", "--max-nodes", "4", "--out", str(out_dir)],
        cwd=repo_root,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    rows = [json.loads(l) for l in (out_dir / "results.jsonl").read_text().splitlines() if l.strip()]
    assert len(rows) == 1
    assert rows[0]["status"] == "OK"
    assert rows[0]["nccl_net"] == ["AWS Libfabric"]
    assert rows[0]["nccl_socket_seen"] is False


# =============================================================================
# F3: Pre-Benchmark 4x1 Slurm Verification (5 tests)
# =============================================================================

def _run_4x1_verify(tmp_path: Path, repo_root: Path, python_bin: str, only: str) -> tuple[Path, list[dict]]:
    shims = create_slurm_shims(tmp_path, python_bin)
    env = shims["build_env"]({"SLURM_JOB_ID": "9010", "SLURM_JOB_NUM_NODES": "4"})
    out_dir = tmp_path / f"verify_{only}"
    proc = _run_py(
        python_bin,
        ["driver/run_sweep.py", "--sweep", "phase3_topology", "--only", only, "--repeats", "1", "--max-nodes", "4", "--out", str(out_dir)],
        cwd=repo_root,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    rows = [json.loads(l) for l in (out_dir / "results.jsonl").read_text().splitlines() if l.strip()]
    return out_dir, rows


def test_t1_f03_01_verify_ddp_4x1_produces_two_ok_rows(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F3-01: Pre-benchmark verification for ddp_4x1 produces 2 OK rows (s2048, s8192) with rc=0."""
    _, rows = _run_4x1_verify(tmp_path, repo_root, python_bin, "ddp_4x1")
    assert {r["name"] for r in rows} == {"p3_ddp_4x1_s2048", "p3_ddp_4x1_s8192"}
    assert all(r["status"] == "OK" and r["rc"] == 0 and r["timed_out"] is False for r in rows)


def test_t1_f03_02_verify_hsdp_4x1_steady_steps_and_ranks(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F3-02: Pre-benchmark verification for hsdp_4x1 records 2 OK rows with n_steady=60 and n_ranks_logged=4."""
    _, rows = _run_4x1_verify(tmp_path, repo_root, python_bin, "hsdp_4x1")
    assert {r["name"] for r in rows} == {"p3_hsdp_4x1_s2048", "p3_hsdp_4x1_s8192"}
    for r in rows:
        assert r["status"] == "OK"
        assert r["n_steady"] == 60
        assert r["n_ranks_logged"] == 4


def test_t1_f03_03_verify_zero_failure_statuses(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F3-03: Verification gate rejects any ERROR/TIMEOUT/BAD_NET/NO_METRICS across 4x1 DDP & HSDP."""
    _, rows = _run_4x1_verify(tmp_path, repo_root, python_bin, "4x1_s2048")
    target = [r for r in rows if ("ddp_4x1" in r["name"] or "hsdp_4x1" in r["name"])]
    assert len(target) == 2
    bad = [r for r in target if r["status"] in {"ERROR", "TIMEOUT", "BAD_NET", "NO_METRICS"}]
    assert bad == []


def test_t1_f03_04_verify_loss_curve_and_final_loss(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F3-04: Verification rows have finite loss_curve of length 20 and valid final_loss."""
    _, rows = _run_4x1_verify(tmp_path, repo_root, python_bin, "p3_ddp_4x1_s2048")
    r = rows[0]
    assert len(r["loss_curve"]) == 20
    assert all(isinstance(v, (int, float)) and v > 0 for v in r["loss_curve"])
    assert r["final_loss"] == pytest.approx(r["loss_curve"][-1], abs=1e-4)


def test_t1_f03_05_verify_40gb_mem_and_libfabric_all_ranks(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F3-05: Every mem_rank{0..3}.json in verification run reports A100-SXM4-40GB and AWS Libfabric."""
    out_dir, rows = _run_4x1_verify(tmp_path, repo_root, python_bin, "p3_hsdp_4x1_s2048")
    r = rows[0]
    assert r["nccl_net"] == ["AWS Libfabric"] and r["nccl_socket_seen"] is False
    mfiles = sorted((out_dir / r["name"]).glob("mem_rank*.json"))
    assert len(mfiles) == 4
    for mf in mfiles:
        md = json.loads(mf.read_text())
        assert md["device_name"] == "NVIDIA A100-SXM4-40GB"
        assert 39.0 < md["total_memory_gib"] < 40.5


# =============================================================================
# F4: run_sweep.py Parser & Resume Hardening (5 tests)
# =============================================================================

def test_t1_f04_01_homogeneous_40gb_device_parsed(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F4-01: run_sweep.py records homogeneous 40GB device_name and total_memory_gib=39.49."""
    shims = create_slurm_shims(tmp_path, python_bin)
    env = shims["build_env"]({"SLURM_JOB_ID": "9020", "SLURM_JOB_NUM_NODES": "4"})
    out_dir = tmp_path / "homog"
    proc = _run_py(
        python_bin,
        ["driver/run_sweep.py", "--sweep", "phase3_topology", "--only", "p3_fsdp_4x1_s2048", "--max-nodes", "4", "--out", str(out_dir)],
        cwd=repo_root,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    row = json.loads((out_dir / "results.jsonl").read_text().splitlines()[0])
    assert row["device_name"] == "NVIDIA A100-SXM4-40GB"
    assert row["total_memory_gib"] == pytest.approx(39.49, abs=0.05)


@pytest.mark.live_workspace
def test_t1_f04_02_mixed_40gb_80gb_records_all_device_names(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F4-02 (Depends on M1): run_sweep.py records all unique rank device_names and flags mixed hardware."""
    shims = create_slurm_shims(tmp_path, python_bin)
    env = shims["build_env"]({"SLURM_JOB_ID": "9021", "SLURM_JOB_NUM_NODES": "2", "SHIM_BEHAVIOR": "mixed_hw"})
    out_dir = tmp_path / "mixed"
    proc = _run_py(
        python_bin,
        ["driver/run_sweep.py", "--sweep", "smoke", "--only", "smoke2n_pp", "--max-nodes", "2", "--out", str(out_dir)],
        cwd=repo_root,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    row = json.loads((out_dir / "results.jsonl").read_text().splitlines()[0])
    assert len(row.get("device_names", [])) == 2
    assert row.get("mixed_hardware") is True or len(row.get("device_names", [])) > 1


def test_t1_f04_03_resume_skips_ok_and_schedules_only_error(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F4-03: Automatic resume skips terminal OK/OOM rows and schedules only ERROR rows."""
    out_dir = tmp_path / "resume_err"
    out_dir.mkdir()
    seeded = []
    for seq in (2048, 8192):
        seeded.append(make_results_row(make_spec(f"p3_fsdp_4x1_s{seq}", "fsdp", 4, 1, seq, repeat=0), status="OK"))
        seeded.append(make_results_row(make_spec(f"p3_tp_4x1_s{seq}", "tp", 4, 1, seq, repeat=0), status="OK"))
        seeded.append(make_results_row(make_spec(f"p3_pp_4x1_s{seq}", "pp", 4, 1, seq, repeat=0, cudagraph=False), status="OK"))
        seeded.append(make_results_row(make_spec(f"p3_hsdp_4x1_s{seq}", "hybrid", 4, 1, seq, repeat=0, dp_replicate=2, dp_shard=2), status="OK"))
        seeded.append(make_results_row(make_spec(f"p3_ddp_4x1_s{seq}", "ddp", 4, 1, seq, repeat=0), status="ERROR", rc=134))
    (out_dir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in seeded))

    proc = _run_py(
        python_bin,
        ["driver/run_sweep.py", "--sweep", "phase3_topology", "--only", "4x1", "--max-nodes", "4", "--accept-stale-env", "--dry-run", "--out", str(out_dir)],
        cwd=repo_root,
    )
    assert proc.returncode == 0, proc.stderr
    planned = [json.loads(ln)["name"] for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    assert planned == ["p3_ddp_4x1_s2048", "p3_ddp_4x1_s8192"]


def test_t1_f04_04_retry_timeouts_schedules_timeout_not_ok_oom(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F4-04: --retry-timeouts reruns TIMEOUT rows while continuing to skip OK and OOM."""
    out_dir = tmp_path / "retry_to"
    out_dir.mkdir()
    seeded = [
        make_results_row(make_spec("smoke_single", "single", 1, 1, 2048, repeat=0), status="OK"),
        make_results_row(make_spec("smoke_ddp", "ddp", 1, 4, 2048, repeat=0), status="OOM", rc=1),
        make_results_row(make_spec("smoke_fsdp", "fsdp", 1, 4, 2048, repeat=0), status="TIMEOUT", rc=-9, timed_out=True),
        make_results_row(make_spec("smoke_tp", "tp", 1, 4, 2048, repeat=0), status="OK"),
        make_results_row(make_spec("smoke_pp", "pp", 1, 4, 2048, repeat=0), status="OK"),
    ]
    (out_dir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in seeded))
    proc = _run_py(
        python_bin,
        ["driver/run_sweep.py", "--sweep", "smoke", "--max-nodes", "1", "--retry-timeouts", "--accept-stale-env", "--dry-run", "--out", str(out_dir)],
        cwd=repo_root,
    )
    assert proc.returncode == 0, proc.stderr
    planned = [json.loads(ln)["name"] for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    assert planned == ["smoke_fsdp"]


def test_t1_f04_05_write_result_replaces_error_atomically(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F4-05: Replacing a prior ERROR row produces a single updated OK row and preserves existing OK rows."""
    shims = create_slurm_shims(tmp_path, python_bin)
    out_dir = tmp_path / "atomic"
    out_dir.mkdir()
    sw_proc = _run_py(
        python_bin,
        ["-c", "import sys,json; sys.path.insert(0,'driver'); import run_sweep; print(json.dumps(run_sweep.current_sw()))"],
        cwd=repo_root,
        env=shims["build_env"](),
    )
    sw = json.loads(sw_proc.stdout.strip().splitlines()[-1])
    seeded = [
        make_results_row(make_spec("p3_fsdp_4x1_s2048", "fsdp", 4, 1, 2048, repeat=0), status="OK", sw=sw),
        make_results_row(make_spec("p3_ddp_4x1_s2048", "ddp", 4, 1, 2048, repeat=0), status="ERROR", rc=134, sw=sw),
    ]
    (out_dir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in seeded))
    env = shims["build_env"]({"SLURM_JOB_ID": "9025", "SLURM_JOB_NUM_NODES": "4"})
    proc = _run_py(
        python_bin,
        ["driver/run_sweep.py", "--sweep", "phase3_topology", "--only", "p3_ddp_4x1_s2048", "--max-nodes", "4", "--out", str(out_dir)],
        cwd=repo_root,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    rows = [json.loads(l) for l in (out_dir / "results.jsonl").read_text().splitlines() if l.strip()]
    names = [r["name"] for r in rows]
    assert names.count("p3_ddp_4x1_s2048") == 1
    assert names.count("p3_fsdp_4x1_s2048") == 1
    assert dict((r["name"], r["status"]) for r in rows)["p3_ddp_4x1_s2048"] == "OK"


# =============================================================================
# F5: Reproducible Results Audit Script analysis/audit_results.py (5 tests)
# =============================================================================

@pytest.mark.live_workspace
def test_t1_f05_01_audit_results_exits_zero_on_clean_fixture(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F5-01 (Depends on M2): audit_results.py exits 0 on a clean canonical workspace."""
    ws = build_passing_workspace(tmp_path)
    proc = run_audit_cli(repo_root, ws / "results", python_bin=python_bin)
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"


@pytest.mark.live_workspace
def test_t1_f05_02_audit_results_validates_schema_and_metrics(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F5-02 (Depends on M2): audit_results.py accepts valid OK rows and rejects missing required schema key."""
    ws = build_passing_workspace(tmp_path)
    p3_rj = ws / "results/p3_4x1_40gb/results.jsonl"
    rows = [json.loads(l) for l in p3_rj.read_text().splitlines() if l.strip()]
    del rows[0]["n_steady"]
    p3_rj.write_text("".join(json.dumps(r) + "\n" for r in rows))
    proc = run_audit_cli(repo_root, ws / "results", python_bin=python_bin)
    assert proc.returncode != 0


@pytest.mark.live_workspace
def test_t1_f05_03_audit_results_checks_all_mem_rank_hardware(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F5-03 (Depends on M2): audit_results.py reads all mem_rank*.json and rejects 80GB inside _40gb."""
    ws = build_passing_workspace(tmp_path)
    bad_mem = make_mem_rank(3, device_name="NVIDIA A100-SXM4-80GB")
    (ws / "results/p3_4x1_40gb/p3_ddp_4x1_s2048_r0/mem_rank3.json").write_text(json.dumps(bad_mem))
    proc = run_audit_cli(repo_root, ws / "results", python_bin=python_bin)
    assert proc.returncode != 0


@pytest.mark.live_workspace
def test_t1_f05_04_audit_results_checks_cudagraph_and_transport(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F5-04 (Depends on M2): audit_results.py rejects multi-node NET/Socket or cudagraph mismatch."""
    ws = build_passing_workspace(tmp_path)
    p3_rj = ws / "results/p3_4x1_40gb/results.jsonl"
    rows = [json.loads(l) for l in p3_rj.read_text().splitlines() if l.strip()]
    rows[0]["nccl_net"] = ["Socket"]
    rows[0]["nccl_socket_seen"] = True
    p3_rj.write_text("".join(json.dumps(r) + "\n" for r in rows))
    proc = run_audit_cli(repo_root, ws / "results", python_bin=python_bin)
    assert proc.returncode != 0


@pytest.mark.live_workspace
def test_t1_f05_05_audit_results_json_report_output(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F5-05 (Depends on M2): audit_results.py produces structured output covering checks."""
    ws = build_passing_workspace(tmp_path)
    j_out = tmp_path / "audit.json"
    proc = run_audit_cli(repo_root, ws / "results", python_bin=python_bin, json_out=j_out)
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    if j_out.exists():
        data = json.loads(j_out.read_text())
        assert isinstance(data, dict)


# =============================================================================
# F6: Fix titan_recipes/bench.py cudagraph=False Bug (5 tests)
# =============================================================================

def _eval_bench_cfg(tmp_path: Path, repo_root: Path, python_bin: str, spec_overrides: dict) -> str:
    sf = tmp_path / "spec.json"
    sf.write_text(json.dumps(make_spec("cg_test", "fsdp", 1, 4, 2048, out_dir=str(tmp_path / "out"), **spec_overrides)))
    env = dict(os.environ, BENCH_SPEC=str(sf), TORCHTITAN_ROOT="/pscratch/sd/y/yihsinch/torchtitan", PYTHONPATH=str(repo_root))
    code = (
        "import json, torch._dynamo\n"
        "from titan_recipes.bench import bench_llama3_1b\n"
        "cfg = bench_llama3_1b()\n"
        "print(json.dumps({'disable_cuda_graphs': getattr(cfg.training, 'disable_cuda_graphs', None), 'dynamo_disable': torch._dynamo.config.disable}))\n"
    )
    proc = _run_py(python_bin, ["-c", code], cwd=repo_root, env=env)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip().splitlines()[-1]


@pytest.mark.live_workspace
def test_t1_f06_01_bench_cudagraph_false_sets_disable_cuda_graphs(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F6-01 (Depends on M2): bench_llama3_1b() sets cfg.training.disable_cuda_graphs=True when cudagraph=False."""
    res = json.loads(_eval_bench_cfg(tmp_path, repo_root, python_bin, {"cudagraph": False}))
    assert res["disable_cuda_graphs"] is True


def test_t1_f06_02_bench_cudagraph_true_keeps_cuda_graphs_enabled(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F6-02: bench_llama3_1b() keeps cfg.training.disable_cuda_graphs=False when cudagraph=True."""
    res = json.loads(_eval_bench_cfg(tmp_path, repo_root, python_bin, {"cudagraph": True}))
    assert res["disable_cuda_graphs"] is False


@pytest.mark.live_workspace
def test_t1_f06_03_bench_cudagraph_false_wrapper_fallback(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F6-03 (Depends on M2): bench_llama3_1b() with cudagraph=False handles cuda_graph wrapper symbols cleanly."""
    sf = tmp_path / "spec.json"
    sf.write_text(json.dumps(make_spec("cg_wrap", "ddp", 1, 4, 2048, cudagraph=False, out_dir=str(tmp_path / "out"))))
    env = dict(os.environ, BENCH_SPEC=str(sf), TORCHTITAN_ROOT="/pscratch/sd/y/yihsinch/torchtitan", PYTHONPATH=str(repo_root))
    code = (
        "import torchtitan.distributed.cuda_graph as cg\n"
        "from titan_recipes.bench import bench_llama3_1b\n"
        "cfg = bench_llama3_1b()\n"
        "assert cfg.training.disable_cuda_graphs is True\n"
        "assert hasattr(cg, 'wrap_fwd_bwd_with_cuda_graph')\n"
        "print('OK')\n"
    )
    proc = _run_py(python_bin, ["-c", code], cwd=repo_root, env=env)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().splitlines()[-1] == "OK"


@pytest.mark.live_workspace
def test_t1_f06_04_bench_compile_false_and_cudagraph_false(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F6-04 (Depends on M2): compile=False + cudagraph=False sets both dynamo.disable and disable_cuda_graphs."""
    res = json.loads(_eval_bench_cfg(tmp_path, repo_root, python_bin, {"compile": False, "cudagraph": False}))
    assert res["disable_cuda_graphs"] is True
    assert res["dynamo_disable"] is True


def test_t1_f06_05_run_sweep_nocg_matches_spec_when_log_clean(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F6-05: Stub TorchTitan omitting 'Recorded CUDA graph' produces cudagraph=False and cuda_graph=False."""
    shims = create_slurm_shims(tmp_path, python_bin)
    env = shims["build_env"]({"SLURM_JOB_ID": "9030", "SLURM_JOB_NUM_NODES": "1"})
    out_dir = tmp_path / "nocg"
    proc = _run_py(
        python_bin,
        ["driver/run_sweep.py", "--sweep", "phase6_profile", "--only", "p6_ddp_1x4_s2048_nocg", "--max-nodes", "1", "--out", str(out_dir)],
        cwd=repo_root,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    row = json.loads((out_dir / "results.jsonl").read_text().splitlines()[0])
    assert row["cudagraph"] is False and row["cuda_graph"] is False


# =============================================================================
# F7: Fix analysis/trace_overlap.py ProfilerStep Window Bug (5 tests)
# =============================================================================

@pytest.mark.live_workspace
def test_t1_f07_01_trace_overlap_deduplicates_gpu_user_annotation(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F7-01 (Depends on M2): trace_overlap.py filters ProfilerStep#* to user_annotation without 8x inflation."""
    tr = make_chrome_trace_gz(
        tmp_path / "p6_ddp/titan_out/profiling/traces/iteration_20/rank0_trace.json.gz",
        n_steps=2,
        gpu_user_annotations_per_step=7,
        step_dur_us=1_000_000,
    )
    csv_out = tmp_path / "overlap.csv"
    proc = _run_py(python_bin, ["analysis/trace_overlap.py", str(tr), "--csv", str(csv_out)], cwd=repo_root)
    assert proc.returncode == 0, proc.stderr
    lines = csv_out.read_text().splitlines()
    hdr = lines[0].split(",")
    vals = dict(zip(hdr, lines[1].split(",")))
    assert int(vals["n_steps"]) == 1
    assert 900.0 <= float(vals["window_ms"]) <= 1100.0


def test_t1_f07_02_trace_overlap_pp_bubble_matches_theory(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F7-02: trace_overlap.py on p2_pp_m{4,8,16} traces matches theoretical (p-1)/(m+p-1) within 0.05."""
    traces = []
    for m_pp in (4, 8, 16):
        rdir = tmp_path / f"p2_pp_m{m_pp}"
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "spec.json").write_text(json.dumps(make_spec(f"p2_pp_m{m_pp}", "pp", 1, 4, 4096, pp_microbatches=m_pp)))
        theo = 3.0 / (m_pp + 3.0)
        comp = int(1_000_000 * (1.0 - theo))
        tr = make_chrome_trace_gz(
            rdir / "titan_out/profiling/traces/iteration_20/rank0_trace.json.gz",
            n_steps=2,
            gpu_user_annotations_per_step=0,
            step_dur_us=1_000_000,
            comp_dur_us=comp,
            coll_dur_us=0,
            p2p_dur_us=0,
        )
        traces.append(str(tr))
    csv_out = tmp_path / "pp.csv"
    proc = _run_py(python_bin, ["analysis/trace_overlap.py", *traces, "--csv", str(csv_out)], cwd=repo_root)
    assert proc.returncode == 0, proc.stderr
    lines = csv_out.read_text().splitlines()
    hdr = lines[0].split(",")
    for ln in lines[1:]:
        d = dict(zip(hdr, ln.split(",")))
        assert abs(float(d["bubble_error"])) < 0.05


def test_t1_f07_03_trace_overlap_csv_outputs_and_bounds(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F7-03: trace_overlap.py emits main, _per_rank, and _pp_bubble CSVs with valid [0, 1] fractions."""
    rdir = tmp_path / "p2_pp_m4"
    rdir.mkdir(parents=True)
    (rdir / "spec.json").write_text(json.dumps(make_spec("p2_pp_m4", "pp", 1, 4, 4096, pp_microbatches=4)))
    tr = make_chrome_trace_gz(
        rdir / "titan_out/profiling/traces/iteration_20/rank0_trace.json.gz",
        n_steps=2, gpu_user_annotations_per_step=0, step_dur_us=1_000_000, comp_dur_us=500_000, coll_dur_us=100_000,
    )
    csv_out = tmp_path / "ov.csv"
    proc = _run_py(python_bin, ["analysis/trace_overlap.py", str(tr), "--csv", str(csv_out)], cwd=repo_root)
    assert proc.returncode == 0, proc.stderr
    assert csv_out.exists()
    assert (tmp_path / "ov_per_rank.csv").exists()
    assert (tmp_path / "ov_pp_bubble.csv").exists()
    hdr = csv_out.read_text().splitlines()[0].split(",")
    d = dict(zip(hdr, csv_out.read_text().splitlines()[1].split(",")))
    for k in ("idle_frac", "compute_frac", "overlap_ratio"):
        assert 0.0 <= float(d[k]) <= 1.0


def test_t1_f07_04_trace_overlap_d2d_as_p2p_flag(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F7-04: --d2d-as-p2p folds DtoD memcpy into p2p_ms while default isolates it in d2d_memcpy_ms."""
    tr = make_chrome_trace_gz(
        tmp_path / "rank0_trace.json.gz",
        n_steps=2, gpu_user_annotations_per_step=0, step_dur_us=1_000_000, comp_dur_us=400_000, coll_dur_us=0, d2d_dur_us=150_000,
    )
    csv_off = tmp_path / "off.csv"
    csv_on = tmp_path / "on.csv"
    assert _run_py(python_bin, ["analysis/trace_overlap.py", str(tr), "--csv", str(csv_off)], cwd=repo_root).returncode == 0
    assert _run_py(python_bin, ["analysis/trace_overlap.py", str(tr), "--d2d-as-p2p", "--csv", str(csv_on)], cwd=repo_root).returncode == 0
    d_off = dict(zip(csv_off.read_text().splitlines()[0].split(","), csv_off.read_text().splitlines()[1].split(",")))
    d_on = dict(zip(csv_on.read_text().splitlines()[0].split(","), csv_on.read_text().splitlines()[1].split(",")))
    assert float(d_off["p2p_ms"]) == 0.0 and float(d_off["d2d_memcpy_ms"]) > 100.0
    assert float(d_on["p2p_ms"]) > 100.0


def test_t1_f07_05_trace_overlap_nsight_sqlite(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F7-05: trace_overlap.py analyzes Nsight .sqlite traces and emits profiler=nsight."""
    sq = make_nsys_sqlite(tmp_path / "run_x/nsys_rank0.sqlite")
    csv_out = tmp_path / "nsys.csv"
    proc = _run_py(python_bin, ["analysis/trace_overlap.py", str(sq), "--csv", str(csv_out)], cwd=repo_root)
    assert proc.returncode == 0, proc.stderr
    d = dict(zip(csv_out.read_text().splitlines()[0].split(","), csv_out.read_text().splitlines()[1].split(",")))
    assert d["profiler"] == "nsight"
    assert float(d["compute_busy_ms"]) == pytest.approx(500.0, abs=1.0)
    assert float(d["coll_ms"]) == pytest.approx(200.0, abs=1.0)


# =============================================================================
# F8: AUDIT_SUMMARY.md & Orphan Directory Handling (5 tests)
# =============================================================================

@pytest.mark.live_workspace
def test_t1_f08_01_audit_summary_sections_present(live_ws_root: Path) -> None:
    """F8-01 (Depends on M2): AUDIT_SUMMARY.md exists with all required audit sections."""
    am = live_ws_root / "AUDIT_SUMMARY.md"
    assert am.exists()
    txt = am.read_text().lower()
    for term in ("checks", "hardware", "transport", "cudagraph", "orphan", "qos"):
        assert term in txt


@pytest.mark.live_workspace
def test_t1_f08_02_audit_summary_documents_every_defect(live_ws_root: Path) -> None:
    """F8-02 (Depends on M2): AUDIT_SUMMARY.md documents every discovered anomaly category."""
    txt = (live_ws_root / "AUDIT_SUMMARY.md").read_text()
    for term in ("p3_4x1_40gb", "p6_40gb", "trace_overlap", "p2_ddp_80gb", "smoke_nogdrread_40gb"):
        assert term in txt


@pytest.mark.live_workspace
def test_t1_f08_03_orphan_dirs_cleaned_to_zero(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F8-03 (Depends on M2): After cleaning orphans in fixture, audit_results.py reports clean exit 0."""
    ws = build_passing_workspace(tmp_path)
    orphan = ws / "results/p2_ddp_40gb/orphan_spec_only"
    orphan.mkdir(parents=True)
    (orphan / "spec.json").write_text("{}")
    assert run_audit_cli(repo_root, ws / "results", python_bin=python_bin).returncode != 0
    for p in orphan.iterdir():
        p.unlink()
    orphan.rmdir()
    assert run_audit_cli(repo_root, ws / "results", python_bin=python_bin).returncode == 0


@pytest.mark.live_workspace
def test_t1_f08_04_audit_summary_qos_feasibility_mapping(live_ws_root: Path) -> None:
    """F8-04 (Depends on M2): AUDIT_SUMMARY.md maps remediations to interactive/debug vs regular QoS."""
    txt = (live_ws_root / "AUDIT_SUMMARY.md").read_text().lower()
    assert "interactive" in txt and "debug" in txt


@pytest.mark.live_workspace
def test_t1_f08_05_audit_summary_p5_reserved_memory_oom_note(live_ws_root: Path) -> None:
    """F8-05 (Depends on M2): AUDIT_SUMMARY.md documents p5 FSDP reserved-memory OOM correction."""
    txt = (live_ws_root / "AUDIT_SUMMARY.md").read_text().lower()
    assert "p5" in txt and "reserved" in txt


# =============================================================================
# F9: 4x1 DDP & HSDP Benchmarks (5 tests)
# =============================================================================

@pytest.mark.live_workspace
def test_t1_f09_01_live_p3_4x1_30_rows_zero_errors(live_ws_root: Path) -> None:
    """F9-01 (Depends on M3): results/p3_4x1_40gb/results.jsonl has 30 rows and 0 ERROR/TIMEOUT/BAD_NET/NO_METRICS."""
    rows = [json.loads(l) for l in (live_ws_root / "results/p3_4x1_40gb/results.jsonl").read_text().splitlines() if l.strip()]
    assert len(rows) == 30
    bad = [r["name"] for r in rows if r["status"] in ("ERROR", "TIMEOUT", "BAD_NET", "NO_METRICS")]
    assert not bad, f"Unexpected failure rows: {bad}"
    for r in rows:
        if r["name"].startswith("p3_ddp_4x1_s8192_r"):
            assert r["status"] in ("OK", "OOM"), r["name"]
        else:
            assert r["status"] == "OK", r["name"]


@pytest.mark.live_workspace
def test_t1_f09_02_live_p3_ddp_hsdp_4x1_12_ok_rows(live_ws_root: Path) -> None:
    """F9-02 (Depends on M3): All 12 p3_{ddp,hsdp}_4x1 rows are OK (or valid 40GB OOM on ddp_4x1_s8192)."""
    p3_dir = live_ws_root / "results/p3_4x1_40gb"
    rows = [json.loads(l) for l in (p3_dir / "results.jsonl").read_text().splitlines() if l.strip()]
    sub = [r for r in rows if ("ddp_4x1" in r["name"] or "hsdp_4x1" in r["name"])]
    assert len(sub) == 12
    for r in sub:
        rdir = p3_dir / r["name"]
        mfiles = sorted(rdir.glob("mem_rank*.json")) + sorted((rdir / "titan_out").glob("mem_rank*.json"))
        if r["name"].startswith("p3_ddp_4x1_s8192_r") and r["status"] == "OOM":
            assert r["rc"] == 1
            assert float(r.get("peak_reserved_gib_max_rank") or 0.0) >= 0.7 * 39.49
            assert len(mfiles) >= 1
            assert all("40GB" in json.loads(mf.read_text()).get("device_name", "") for mf in mfiles)
        else:
            assert r["status"] == "OK" and r["rc"] == 0 and r["n_steady"] == 60 and r["n_ranks_logged"] == 4


@pytest.mark.live_workspace
def test_t1_f09_03_live_p6_40gb_ddp_4x1_no_error(live_ws_root: Path) -> None:
    """F9-03 (Depends on M3): results/p6_40gb/results.jsonl has 28 rows with p6_ddp_4x1_* OK or valid OOM."""
    rows = {r["name"]: r for r in (json.loads(l) for l in (live_ws_root / "results/p6_40gb/results.jsonl").read_text().splitlines() if l.strip())}
    assert len(rows) == 28
    for name in ("p6_ddp_4x1_s2048", "p6_ddp_4x1_s16384"):
        r = rows[name]
        assert r["status"] in ("OK", "OOM")
        if r["status"] == "OOM":
            assert float(r.get("peak_reserved_gib_max_rank") or 0.0) >= 0.7 * 39.49


@pytest.mark.live_workspace
def test_t1_f09_04_live_p6_ddp_4x1_s2048_has_4_traces_if_ok(live_ws_root: Path) -> None:
    """F9-04 (Depends on M3): p6_ddp_4x1_s2048 (if OK) has 4 rank*_trace.json.gz files."""
    rows = {r["name"]: r for r in (json.loads(l) for l in (live_ws_root / "results/p6_40gb/results.jsonl").read_text().splitlines() if l.strip())}
    r = rows["p6_ddp_4x1_s2048"]
    if r["status"] == "OK":
        traces = list((live_ws_root / "results/p6_40gb/p6_ddp_4x1_s2048/titan_out/profiling/traces/iteration_20").glob("rank*_trace.json.gz"))
        assert len(traces) == 4


@pytest.mark.live_workspace
def test_t1_f09_05_live_p3_4x1_repeat_cv_and_transport(live_ws_root: Path) -> None:
    """F9-05 (Depends on M3): Repeat CV <= 3% and consistent nccl_env across p3_{ddp,hsdp}_4x1."""
    rows = [json.loads(l) for l in (live_ws_root / "results/p3_4x1_40gb/results.jsonl").read_text().splitlines() if l.strip()]
    for base in ("p3_ddp_4x1_s2048", "p3_ddp_4x1_s8192", "p3_hsdp_4x1_s2048", "p3_hsdp_4x1_s8192"):
        grp = [r for r in rows if r["name"].startswith(base + "_r")]
        assert len(grp) == 3
        gdrs = {
            ((r.get("step_env") or {}).get("nccl_env", {}).get("NCCL_NET_GDR_READ"), (r.get("step_env") or {}).get("nccl_env", {}).get("NCCL_NET_GDR_LEVEL"))
            for r in grp if r.get("step_env")
        }
        assert len(gdrs) == 1
        if base == "p3_ddp_4x1_s8192" and any(r["status"] == "OOM" for r in grp):
            continue
        vals = [float(r["tps_per_gpu"]) for r in grp]
        cv = 100.0 * statistics.stdev(vals) / statistics.mean(vals)
        assert cv <= 3.0


# =============================================================================
# F10: Anomalous Cell Re-Runs Within QoS (5 tests)
# =============================================================================

@pytest.mark.live_workspace
def test_t1_f10_01_live_p6_nocg_cuda_graph_false(live_ws_root: Path) -> None:
    """F10-01 (Depends on M3): All 4 p6_*_1x4_s2048_nocg cells have cudagraph=False and cuda_graph=False."""
    rows = {r["name"]: r for r in (json.loads(l) for l in (live_ws_root / "results/p6_40gb/results.jsonl").read_text().splitlines() if l.strip())}
    for s in ("ddp", "fsdp", "tp", "pp"):
        r = rows[f"p6_{s}_1x4_s2048_nocg"]
        assert r["cudagraph"] is False and r["cuda_graph"] is False


@pytest.mark.live_workspace
def test_t1_f10_02_live_p6_cudagraph_spec_matches_observed(live_ws_root: Path) -> None:
    """F10-02 (Depends on M3): Every OK row in p6_40gb has spec cudagraph == observed cuda_graph."""
    rows = [json.loads(l) for l in (live_ws_root / "results/p6_40gb/results.jsonl").read_text().splitlines() if l.strip()]
    for r in rows:
        if r["status"] == "OK":
            assert bool(r["cudagraph"]) == bool(r["cuda_graph"]), r["name"]


@pytest.mark.live_workspace
def test_t1_f10_03_live_transport_consistency_or_documented(live_ws_root: Path) -> None:
    """F10-03 (Depends on M3): p3_tp_2x2, p6_tp_2x2, h8_dp2_tp4_pp1 transport unified or reconciled in AUDIT_SUMMARY."""
    audit_txt = (live_ws_root / "AUDIT_SUMMARY.md").read_text()
    assert "p3_tp_2x2" in audit_txt and "h8_dp2_tp4_pp1" in audit_txt


@pytest.mark.live_workspace
def test_t1_f10_04_live_smoke_nogdrread_hw_purity(live_ws_root: Path) -> None:
    """F10-04 (Depends on M3): smoke_nogdrread_40gb/smoke2n_pp is pure 40GB or quarantined/documented."""
    sdir = live_ws_root / "results/smoke_nogdrread_40gb/smoke2n_pp"
    if sdir.exists():
        devs = {json.loads(p.read_text()).get("device_name") for p in sdir.glob("mem_rank*.json")}
        if len(devs) > 1:
            assert "smoke_nogdrread_40gb" in (live_ws_root / "AUDIT_SUMMARY.md").read_text()


def test_t1_f10_05_rerun_failing_dry_run_preserves_sw_and_hw_gate(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F10-05: rerun_failing.py --dry-run runs cleanly and preserves sw fingerprint & 40GB gate."""
    probe_out = tmp_path / "probes"
    probe_out.mkdir()
    proc = _run_py(
        python_bin,
        ["driver/rerun_failing.py", "--probe-out", str(probe_out), "--cells", "p3_tp_2x2_s2048", "--dry-run"],
        cwd=repo_root,
    )
    assert proc.returncode == 0, proc.stderr
    assert "[probe-plan]" in proc.stdout or "[probe-cached]" in proc.stdout
    assert "[refresh-plan]" in proc.stdout or "[refresh-cached]" in proc.stdout


# =============================================================================
# F11: Re-Aggregate & Finalize Reports (5 tests)
# =============================================================================

def test_t1_f11_01_aggregate_produces_all_csvs_and_pngs(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F11-01: aggregate.py produces summary, decision_matrix, mem_caps, topology, pp_bubble, alpha_beta, crossover PNG."""
    ws = build_passing_workspace(tmp_path)
    tr_files = sorted(str(p) for p in (ws / "results/p2_pp_40gb").glob("p2_pp_m4_r0/**/rank*_trace.json.gz"))
    ov_csv = tmp_path / "ov.csv"
    assert _run_py(python_bin, ["analysis/trace_overlap.py", *tr_files, "--csv", str(ov_csv)], cwd=ws).returncode == 0
    figs = tmp_path / "figs"
    jsonls = [
        str(ws / "results/p0_40gb/results.jsonl"),
        str(ws / "results/p2_pp_40gb/results.jsonl"),
        str(ws / "results/p3_1x4_40gb/results.jsonl"),
        str(ws / "results/p3_4x1_40gb/results.jsonl"),
        str(ws / "results/p6_40gb/results.jsonl"),
    ]
    proc = _run_py(
        python_bin,
        ["analysis/aggregate.py", *jsonls, "--overlap-csv", str(ov_csv), "--out", str(figs)],
        cwd=ws,
    )
    assert proc.returncode == 0, proc.stderr
    for fname in ("summary.csv", "decision_matrix.csv", "decision_matrix_mem_caps.csv", "topology.csv", "pp_bubble.csv", "alpha_beta_predictions.csv"):
        assert (figs / fname).exists(), f"Missing {fname}"
    assert list(figs.glob("crossover_*.png"))


def test_t1_f11_02_aggregate_distinguishes_nocg_and_hsdp(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F11-02: aggregate.py separates *_nocg from cudagraph=True and hsdp_r2_s2 from fsdp_s4."""
    rj = tmp_path / "results.jsonl"
    rows = [
        make_results_row(make_spec("p6_ddp_1x4_s2048", "ddp", 1, 4, 2048, cudagraph=True), tps_per_gpu=5200.0),
        make_results_row(make_spec("p6_ddp_1x4_s2048_nocg", "ddp", 1, 4, 2048, cudagraph=False), tps_per_gpu=5000.0, cuda_graph=False),
        make_results_row(make_spec("p3_hsdp_4x1_s2048", "hybrid", 4, 1, 2048, dp_replicate=2, dp_shard=2), tps_per_gpu=5300.0),
        make_results_row(make_spec("p3_fsdp_4x1_s2048", "fsdp", 4, 1, 2048), tps_per_gpu=5400.0),
    ]
    rj.write_text("".join(json.dumps(r) + "\n" for r in rows))
    figs = tmp_path / "figs"
    proc = _run_py(python_bin, ["analysis/aggregate.py", str(rj), "--out", str(figs)], cwd=repo_root)
    assert proc.returncode == 0, proc.stderr
    summary = (figs / "summary.csv").read_text()
    assert "ddp_nocg" in summary and "hsdp_r2_s2" in summary and "fsdp" in summary


def test_t1_f11_03_aggregate_pp_bubble_merges_trace_idle_frac(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F11-03: aggregate.py --overlap-csv merges non-NaN trace_idle_frac into pp_bubble.csv."""
    ws = build_passing_workspace(tmp_path)
    tr_files = sorted(str(p) for p in (ws / "results/p2_pp_40gb").glob("p2_pp_m*_r0/**/rank*_trace.json.gz"))
    ov_csv = tmp_path / "ov.csv"
    assert _run_py(python_bin, ["analysis/trace_overlap.py", *tr_files, "--csv", str(ov_csv)], cwd=ws).returncode == 0
    figs = tmp_path / "figs"
    proc = _run_py(
        python_bin,
        ["analysis/aggregate.py", str(ws / "results/p2_pp_40gb/results.jsonl"), "--overlap-csv", str(ov_csv), "--out", str(figs)],
        cwd=ws,
    )
    assert proc.returncode == 0, proc.stderr
    lines = (figs / "pp_bubble.csv").read_text().splitlines()
    hdr = lines[0].split(",")
    idx = hdr.index("trace_idle_frac")
    for ln in lines[1:]:
        val = float(ln.split(",")[idx])
        assert 0.0 <= val <= 1.0


@pytest.mark.live_workspace
def test_t1_f11_04_live_results_summary_zero_errors(live_ws_root: Path) -> None:
    """F11-04 (Depends on M3): RESULTS_SUMMARY.md has zero ERROR status in p3_4x1_40gb & p6_40gb."""
    txt = (live_ws_root / "RESULTS_SUMMARY.md").read_text()
    assert "remaining failures are the 4-node DDP/HSDP cells" not in txt
    assert "12 ERROR" not in txt


@pytest.mark.live_workspace
def test_t1_f11_05_live_results_summary_matches_aggregate_medians(tmp_path: Path, live_ws_root: Path, python_bin: str) -> None:
    """F11-05 (Depends on M3): aggregate.py summary.csv on live p3_4x1_40gb has clean OK medians reflected in RESULTS_SUMMARY.md."""
    figs = tmp_path / "figs"
    proc = _run_py(
        python_bin,
        ["analysis/aggregate.py", str(live_ws_root / "results/p3_4x1_40gb/results.jsonl"), "--out", str(figs)],
        cwd=live_ws_root,
    )
    assert proc.returncode == 0, proc.stderr
    assert (figs / "summary.csv").exists()
    assert "p3_4x1_40gb" in (live_ws_root / "RESULTS_SUMMARY.md").read_text()


# =============================================================================
# F12: Slurm QoS & Hardware-Pinning Compliance (5 tests)
# =============================================================================

def _fmt_wall(secs: int) -> str:
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


@pytest.mark.live_workspace
def test_t1_f12_01_live_sbatch_scripts_pinned_and_qos_compliant(live_ws_root: Path) -> None:
    """F12-01 (Depends on M1/M3): slurm/*.sbatch use explicit gpu&hbm40g/80g pinning and R2-compliant QoS."""
    for sb in sorted((live_ws_root / "slurm").glob("*.sbatch")):
        dirs = parse_sbatch_directives(sb)
        c_vals = dirs.get("-C", [])
        assert c_vals, f"Missing #SBATCH -C in {sb.name}"
        for c in c_vals:
            verify_slurm_hw_pinning(sb.name, c)
        if "-q" in dirs:
            assert "-t" in dirs, f"{sb.name} sets -q without -t"
            acct = dirs["-A"][0] if "-A" in dirs else "m5421_g"
            verify_slurm_qos_policy(dirs["-q"][0], dirs["-t"][0], acct)


def test_t1_f12_02_qos_policy_validator_accepts_debug_interactive_rejects_short_regular(
    tmp_path: Path, repo_root: Path, python_bin: str
) -> None:
    """F12-02: SUT dry-run budgets & test_collectives.sbatch validate under debug<=30m, interactive<=2h, reject short regular."""
    ct_dirs = parse_sbatch_directives(repo_root / "slurm/test_collectives.sbatch")
    verify_slurm_qos_policy(ct_dirs["-q"][0], ct_dirs["-t"][0], ct_dirs["-A"][0] if "-A" in ct_dirs else "m5421_g")

    p_p6 = _run_py(
        python_bin,
        ["driver/run_sweep.py", "--sweep", "phase6_profile", "--only", "p6_ddp_4x1_s2048", "--max-nodes", "4", "--dry-run", "--out", str(tmp_path / "p6")],
        cwd=repo_root,
    )
    assert p_p6.returncode == 0, p_p6.stderr
    t_p6 = _fmt_wall(sum(int(json.loads(l)["timeout_s"]) for l in p_p6.stdout.splitlines() if l.strip().startswith("{")))
    verify_slurm_qos_policy("debug", t_p6, "m5421_g")

    p_p3 = _run_py(
        python_bin,
        ["driver/run_sweep.py", "--sweep", "phase3_topology", "--only", "p3_ddp_4x1_s2048", "--max-nodes", "4", "--repeats", "3", "--dry-run", "--out", str(tmp_path / "p3")],
        cwd=repo_root,
    )
    assert p_p3.returncode == 0, p_p3.stderr
    t_p3 = _fmt_wall(sum(int(json.loads(l)["timeout_s"]) for l in p_p3.stdout.splitlines() if l.strip().startswith("{")))
    verify_slurm_qos_policy("interactive", t_p3, "m5421_g")
    with pytest.raises(AssertionError):
        verify_slurm_qos_policy("regular", t_p3, "m5421_g")


def test_t1_f12_03_hw_pinning_validator_enforces_40gb_and_80gb(
    tmp_path: Path, repo_root: Path, python_bin: str
) -> None:
    """F12-03: sweep.sbatch -C directive and runtime GPU memory guard enforce 40GB vs 80GB pinning."""
    sb_dirs = parse_sbatch_directives(repo_root / "slurm/sweep.sbatch")
    verify_slurm_hw_pinning("results/p3_4x1_40gb", sb_dirs["-C"][0])
    verify_slurm_hw_pinning("results/p4s_n2_80gb", "gpu&hbm80g")
    with pytest.raises(AssertionError):
        verify_slurm_hw_pinning("results/p3_4x1_40gb", "gpu")

    shims = create_slurm_shims(tmp_path, python_bin)
    base_env = {
        "REPO_ROOT": str(repo_root),
        "SLURM_SUBMIT_DIR": str(repo_root),
        "SLURM_JOB_ID": "9123",
        "SLURM_JOB_NUM_NODES": "4",
        "SLURM_JOB_NODELIST": "nid[001001-001004]",
    }
    p_ok = subprocess.run(
        ["bash", str(repo_root / "slurm/sweep.sbatch"), "phase3_topology", str(tmp_path / "p3_4x1_40gb"), "--only", "p3_ddp_4x1_s2048", "--max-nodes", "4", "--dry-run"],
        env=shims["build_env"]({**base_env, "SHIM_GPU_MEM_MIB": "40960"}),
        capture_output=True, text=True, timeout=60,
    )
    assert p_ok.returncode == 0, p_ok.stderr

    p_bad40 = subprocess.run(
        ["bash", str(repo_root / "slurm/sweep.sbatch"), "phase3_topology", str(tmp_path / "p3_4x1_40gb"), "--only", "p3_ddp_4x1_s2048", "--max-nodes", "4", "--dry-run"],
        env=shims["build_env"]({**base_env, "SHIM_GPU_MEM_MIB": "81920"}),
        capture_output=True, text=True, timeout=60,
    )
    assert p_bad40.returncode == 1
    assert "expects 40GB GPUs" in p_bad40.stderr

    p_bad80 = subprocess.run(
        ["bash", str(repo_root / "slurm/sweep.sbatch"), "phase4_strong", str(tmp_path / "p4s_n2_80gb"), "--only", "p4s_n2_tp_2x4", "--max-nodes", "4", "--dry-run"],
        env=shims["build_env"]({**base_env, "SHIM_GPU_MEM_MIB": "40960"}),
        capture_output=True, text=True, timeout=60,
    )
    assert p_bad80.returncode == 1
    assert "expects 80GB GPUs" in p_bad80.stderr


def test_t1_f12_04_concurrency_guard_with_squeue_shim(tmp_path: Path, python_bin: str) -> None:
    """F12-04: Concurrency guard deduplicates job steps/headers and rejects >2 active jobs from squeue shim."""
    shims = create_slurm_shims(tmp_path, python_bin)
    env2 = shims["build_env"]({"SHIM_SQUEUE_OUTPUT": "JOBID\n61100001.batch\n61100001.0\n61100001.1\n61100002.0\n"})
    out2 = subprocess.run(["squeue", "-h", "-u", "yihsinch", "-o", "%i"], env=env2, capture_output=True, text=True).stdout
    assert verify_slurm_concurrency(out2, max_jobs=2) == 2

    env3 = shims["build_env"]({"SHIM_SQUEUE_OUTPUT": "JOBID\n61100001\n61100002.0\n61100003.0\n"})
    out3 = subprocess.run(["squeue", "-h", "-u", "yihsinch", "-o", "%i"], env=env3, capture_output=True, text=True).stdout
    with pytest.raises(AssertionError):
        verify_slurm_concurrency(out3, max_jobs=2)


def test_t1_f12_05_launch_titan_numa_pinning_and_master_addr(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """F12-05: slurm/launch_titan.sh maps LOCAL_RANK 0..3 -> NUMA 3..0 and derives MASTER_ADDR via scontrol."""
    shims = create_slurm_shims(tmp_path, python_bin)
    (shims["torchtitan_root"] / "torchtitan/train.py").write_text(
        "import json, os; from pathlib import Path\n"
        "Path(os.environ['RUN_DIR']).mkdir(parents=True, exist_ok=True)\n"
        "(Path(os.environ['RUN_DIR']) / f\"addr_rank{os.environ['RANK']}.txt\").write_text(os.environ['MASTER_ADDR'])\n"
    )
    run_dir = tmp_path / "numa_run"
    spec_f = tmp_path / "spec.json"
    spec_f.write_text(json.dumps(make_spec("numa", "ddp", 1, 4)))
    for lr in range(4):
        env = shims["build_env"]({
            "SLURM_PROCID": str(lr), "SLURM_NTASKS": "4", "SLURM_LOCALID": str(lr),
            "SLURM_STEP_NODELIST": "nid[002685,002788]", "SLURM_JOB_ID": "9099",
            "SLURM_STEP_ID": "1", "BENCH_SPEC": str(spec_f),
            "RUN_DIR": str(run_dir), "GPN": "4",
        })
        proc = subprocess.run(["bash", str(repo_root / "slurm/launch_titan.sh")], env=env, capture_output=True, text=True, timeout=30)
        assert proc.returncode == 0, proc.stderr
        assert (run_dir / f"addr_rank{lr}.txt").read_text().strip() == "nid002685"

    ncalls = [json.loads(l) for l in (shims["log_dir"] / "numactl_calls.jsonl").read_text().splitlines() if l.strip()]
    by_lr = {int(c["local_rank"]): int(c["binds"]["cpunodebind"]) for c in ncalls if c["local_rank"] is not None}
    assert by_lr == {0: 3, 1: 2, 2: 1, 3: 0}
    assert (run_dir / "step_env_rank0.json").exists()
