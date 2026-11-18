"""Tier 3 Cross-Feature Pairwise Combinations: 16 end-to-end integration tests."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from helpers.contracts import run_audit_cli, verify_clean_workspace_oracle
from helpers.slurm_shims import create_slurm_shims
from helpers.workspace_builder import (
    build_passing_workspace,
    make_chrome_trace_gz,
    make_mem_rank,
    make_rank_log,
    make_results_row,
    make_spec,
)


def _run_py(python_bin: str, args: list[str], cwd: Path, env: dict[str, str] | None = None, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run([python_bin, *args], cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout)


def test_t3_01_run_sweep_dry_run_sweeps_auto_timeout(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T3-01 (F2+F4+F12): run_sweep.py --dry-run x sweeps.py x auto_timeout on p3 4x1 & p6 ddp_4x1."""
    p3_proc = _run_py(
        python_bin,
        ["driver/run_sweep.py", "--sweep", "phase3_topology", "--only", "4x1", "--max-nodes", "4", "--repeats", "3", "--dry-run", "--out", str(tmp_path / "p3")],
        cwd=repo_root,
    )
    assert p3_proc.returncode == 0, p3_proc.stderr
    p3_plans = [json.loads(ln) for ln in p3_proc.stdout.splitlines() if ln.strip().startswith("{")]
    assert len(p3_plans) == 30
    by_name = {p["name"]: p for p in p3_plans}
    assert by_name["p3_pp_4x1_s2048_r0"]["cudagraph"] is False
    assert by_name["p3_ddp_4x1_s2048_r0"]["cudagraph"] is True
    assert by_name["p3_ddp_4x1_s8192_r0"]["timeout_s"] > by_name["p3_ddp_4x1_s2048_r0"]["timeout_s"]

    p6_proc = _run_py(
        python_bin,
        ["driver/run_sweep.py", "--sweep", "phase6_profile", "--only", "ddp_4x1", "--max-nodes", "4", "--dry-run", "--out", str(tmp_path / "p6")],
        cwd=repo_root,
    )
    assert p6_proc.returncode == 0
    p6_plans = [json.loads(ln) for ln in p6_proc.stdout.splitlines() if ln.strip().startswith("{")]
    assert {p["name"] for p in p6_plans} == {"p6_ddp_4x1_s2048", "p6_ddp_4x1_s16384"}


@pytest.mark.live_workspace
def test_t3_02_run_sweep_launch_titan_fake_srun_4x1_env(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T3-02 (F2+F12, Depends on M1): run_sweep.py + launch_titan.sh propagates fixed 4x1 env, NUMA, MASTER_ADDR."""
    shims = create_slurm_shims(tmp_path, python_bin)
    env = shims["build_env"]({"SLURM_JOB_ID": "9302", "SLURM_JOB_NUM_NODES": "4", "NCCL_NET_GDR_LEVEL": "PHB"})
    out_dir = tmp_path / "t302"
    proc = _run_py(
        python_bin,
        ["driver/run_sweep.py", "--sweep", "phase3_topology", "--only", "p3_ddp_4x1_s2048", "--max-nodes", "4", "--out", str(out_dir)],
        cwd=repo_root,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    se = json.loads((out_dir / "p3_ddp_4x1_s2048/step_env_rank0.json").read_text())
    assert se["numa_prefix"] == "numactl --cpunodebind=3 --membind=3"
    nccl_env = se["nccl_env"]
    assert nccl_env.get("NCCL_NET_GDR_LEVEL") == "LOC" or nccl_env.get("NCCL_NET_GDR_READ") == "0" or nccl_env.get("FI_CXI_RDZV_THRESHOLD") == "0"


def test_t3_03_test_collectives_fake_srun_and_skip_done(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T3-03 (F2+F3+F4): test_collectives.py writes variant/base_config/step_env and skips OK on re-run."""
    shims = create_slurm_shims(tmp_path, python_bin)
    env = shims["build_env"]({"SLURM_JOB_ID": "9303", "SLURM_JOB_NUM_NODES": "4"})
    out_dir = tmp_path / "ct303"
    args = ["driver/test_collectives.py", "--out", str(out_dir), "--targets", "p3_ddp_4x1_s2048,p3_hsdp_4x1_s2048", "--variants", "gdrloc,rdvz"]
    p1 = _run_py(python_bin, args, cwd=repo_root, env=env)
    assert p1.returncode == 0, p1.stderr
    rows = [json.loads(l) for l in (out_dir / "results.jsonl").read_text().splitlines() if l.strip()]
    assert len(rows) == 4
    assert all(r["status"] == "OK" and "variant" in r and "base_config" in r and "step_env" in r for r in rows)

    p2 = _run_py(python_bin, [*args, "--dry-run"], cwd=repo_root, env=env)
    assert p2.returncode == 0
    assert p2.stdout.count("[skip-done]") == 4


def test_t3_04_sweep_sbatch_env_snapshot_and_dry_run(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T3-04 (F3+F12): sweep.sbatch sources perlmutter_env.sh, snapshots out/env/*, and runs --dry-run."""
    shims = create_slurm_shims(tmp_path, python_bin)
    out_dir = tmp_path / "sb_out"
    env = shims["build_env"]({
        "REPO_ROOT": str(repo_root),
        "SLURM_SUBMIT_DIR": str(repo_root),
        "SLURM_JOB_ID": "9304",
        "SLURM_JOB_NUM_NODES": "4",
        "SLURM_JOB_NODELIST": "nid[001001-001004]",
    })
    proc = subprocess.run(
        ["bash", str(repo_root / "slurm/sweep.sbatch"), "phase3_topology", str(out_dir), "--only", "ddp_4x1", "--max-nodes", "4", "--dry-run"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    for fname in ("pip_freeze.txt", "nvidia_smi.txt", "torchtitan_commit.txt", "sweep.sbatch"):
        assert (out_dir / "env" / fname).exists(), f"Missing {fname}"
    assert "p3_ddp_4x1_s2048" in proc.stdout


@pytest.mark.live_workspace
def test_t3_05_mixed_hw_run_sweep_and_audit_results(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T3-05 (F4+F5, Depends on M1+M2): run_sweep.py records all device_names and audit_results.py flags mixed HW."""
    ws = build_passing_workspace(tmp_path)
    shims = create_slurm_shims(tmp_path, python_bin)
    git_shim = shims["bin_dir"] / "git"
    git_shim.write_text("#!/bin/bash\necho c1522ec2372185b89e64c4a269a0b30a45e66227\n")
    git_shim.chmod(0o755)
    env = shims["build_env"]({"SLURM_JOB_ID": "9305", "SLURM_JOB_NUM_NODES": "2", "SHIM_BEHAVIOR": "mixed_hw"})
    results_root = ws / "results"
    out_dir = results_root / "smoke_nogdrread_40gb"
    p = _run_py(python_bin, ["driver/run_sweep.py", "--sweep", "smoke", "--only", "smoke2n_pp", "--max-nodes", "2", "--out", str(out_dir)], cwd=repo_root, env=env)
    assert p.returncode == 0, p.stderr
    row = json.loads((out_dir / "results.jsonl").read_text().splitlines()[0])
    assert len(row.get("device_names", [])) == 2
    assert row["status"] == "ERROR"
    j_out = tmp_path / "audit_t305.json"
    audit_proc = run_audit_cli(
        repo_root,
        results_root,
        python_bin=python_bin,
        json_out=j_out,
        extra_args=["--include-aux", "--only", "smoke_nogdrread_40gb"],
    )
    assert audit_proc.returncode == 1, audit_proc.stdout + audit_proc.stderr
    findings = json.loads(j_out.read_text())["findings"]
    assert any(
        f["check_id"] == "CHK_HW_PURITY"
        and f["status"] == "FAIL"
        and f["dir"] == "smoke_nogdrread_40gb"
        and f["details"].get("kind") == "mixed_devices"
        for f in findings
    ), findings


def test_t3_06_run_sweep_resume_over_12_error_rows_reaches_30_ok(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T3-06 (F4+F9): Seed 18 OK + 12 ERROR in p3_4x1_40gb -> run_sweep.py reruns ONLY 12 ERROR rows -> 30/30 OK."""
    shims = create_slurm_shims(tmp_path, python_bin)
    env = shims["build_env"]({"SLURM_JOB_ID": "9306", "SLURM_JOB_NUM_NODES": "4"})
    out_dir = tmp_path / "p3_4x1_40gb"
    out_dir.mkdir()
    sw_proc = _run_py(python_bin, ["-c", "import sys,json; sys.path.insert(0,'driver'); import run_sweep; print(json.dumps(run_sweep.current_sw()))"], cwd=repo_root, env=env)
    sw = json.loads(sw_proc.stdout.strip().splitlines()[-1])

    seeded = []
    for rep in range(3):
        for seq in (2048, 8192):
            for strat in ("fsdp", "tp", "pp"):
                seeded.append(make_results_row(make_spec(f"p3_{strat}_4x1_s{seq}_r{rep}", strat, 4, 1, seq, repeat=rep), status="OK", sw=sw))
            seeded.append(make_results_row(make_spec(f"p3_ddp_4x1_s{seq}_r{rep}", "ddp", 4, 1, seq, repeat=rep), status="ERROR", rc=134, sw=sw))
            seeded.append(make_results_row(make_spec(f"p3_hsdp_4x1_s{seq}_r{rep}", "hybrid", 4, 1, seq, repeat=rep, dp_replicate=2, dp_shard=2), status="ERROR", rc=134, sw=sw))
    (out_dir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in seeded))

    proc = _run_py(
        python_bin,
        ["driver/run_sweep.py", "--sweep", "phase3_topology", "--only", "4x1", "--max-nodes", "4", "--repeats", "3", "--out", str(out_dir)],
        cwd=repo_root,
        env=env,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    srun_calls = [json.loads(l) for l in (shims["log_dir"] / "srun_calls.jsonl").read_text().splitlines() if l.strip()]
    assert len(srun_calls) == 12
    final_rows = [json.loads(l) for l in (out_dir / "results.jsonl").read_text().splitlines() if l.strip()]
    assert len(final_rows) == 30 and all(r["status"] == "OK" for r in final_rows)


def test_t3_07_rerun_failing_probe_refresh_and_80gb_cache_rejection(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T3-07 (F2+F10+F12): rerun_failing.py selects probe, writes refresh_manifest.json, rejects cached 80GB row."""
    ws = tmp_path / "ws"
    ws.mkdir()
    shutil.copytree(repo_root / "driver", ws / "driver")
    shutil.copytree(repo_root / "slurm", ws / "slurm")
    (ws / "results/p3_2x2_40gb").mkdir(parents=True)

    shims = create_slurm_shims(tmp_path, python_bin)
    env = shims["build_env"]({"SLURM_JOB_ID": "9307", "SLURM_JOB_NUM_NODES": "4"})
    sw_proc = _run_py(python_bin, ["-c", "import sys,json; sys.path.insert(0,'driver'); import run_sweep; print(json.dumps(run_sweep.current_sw()))"], cwd=ws, env=env)
    sw = json.loads(sw_proc.stdout.strip().splitlines()[-1])

    # Seed r0 with wrong hardware (80GB) so already_refreshed() refuses to reuse it
    bad_cached = make_results_row(
        make_spec("p3_tp_2x2_s2048_r0", "tp", 2, 2, 2048, repeat=0),
        status="OK",
        device_name="NVIDIA A100-SXM4-80GB",
        step_env={"nccl_env": {"NCCL_NET_GDR_READ": "0"}},
        sw=sw,
    )
    (ws / "results/p3_2x2_40gb/results.jsonl").write_text(json.dumps(bad_cached) + "\n")

    probe_out = ws / "results/collective_tests"
    proc = _run_py(
        python_bin,
        ["driver/rerun_failing.py", "--probe-out", str(probe_out), "--probes", "p3_tp_2x2_s2048", "--cells", "p3_tp_2x2_s2048", "--repeats", "2"],
        cwd=ws,
        env=env,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    manifest = json.loads((probe_out / "refresh_manifest.json").read_text())
    assert manifest["chosen"]["p3_tp_2x2_s2048"] == "gdr0"
    assert manifest["refreshed"] == ["p3_tp_2x2_s2048_r0", "p3_tp_2x2_s2048_r1"]
    refreshed_rows = [json.loads(l) for l in (ws / "results/p3_2x2_40gb/results.jsonl").read_text().splitlines() if l.strip()]
    assert all("40GB" in r["device_name"] for r in refreshed_rows)


@pytest.mark.live_workspace
def test_t3_08_bench_nocg_log_parse_and_audit_results(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T3-08 (F6+F4+F5, Depends on M2): bench.py disable_cuda_graphs + clean log passes audit_results; leaky log fails."""
    sf = tmp_path / "spec.json"
    sf.write_text(json.dumps(make_spec("p6_ddp_1x4_s2048_nocg", "ddp", 1, 4, 2048, cudagraph=False, out_dir=str(tmp_path / "tt"))))
    env = dict(os.environ, BENCH_SPEC=str(sf), TORCHTITAN_ROOT="/pscratch/sd/y/yihsinch/torchtitan", PYTHONPATH=str(repo_root))
    p = _run_py(python_bin, ["-c", "from titan_recipes.bench import bench_llama3_1b; assert bench_llama3_1b().training.disable_cuda_graphs is True"], cwd=repo_root, env=env)
    assert p.returncode == 0, p.stderr

    ws = build_passing_workspace(tmp_path)
    assert run_audit_cli(repo_root, ws / "results", python_bin=python_bin).returncode == 0
    rj = ws / "results/p6_40gb/results.jsonl"
    rows = [json.loads(l) for l in rj.read_text().splitlines() if l.strip()]
    for r in rows:
        if r["name"] == "p6_ddp_1x4_s2048_nocg":
            r["cuda_graph"] = True
    rj.write_text("".join(json.dumps(r) + "\n" for r in rows))
    j_out = tmp_path / "audit_t308.json"
    audit_proc = run_audit_cli(repo_root, ws / "results", python_bin=python_bin, json_out=j_out)
    assert audit_proc.returncode == 1, audit_proc.stdout + audit_proc.stderr
    findings = json.loads(j_out.read_text())["findings"]
    assert any(f["check_id"] == "CHK_CUDAGRAPH_FIDELITY" and f["status"] == "FAIL" for f in findings), findings


@pytest.mark.live_workspace
def test_t3_09_trace_overlap_dedup_into_aggregate_pp_bubble(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T3-09 (F7+F11, Depends on M2): Live trace_overlap.py (deduped ProfilerStep#*) feeds aggregate.py --overlap-csv."""
    ws = build_passing_workspace(tmp_path)
    tr_files = sorted(str(p) for p in (ws / "results/p2_pp_40gb").glob("p2_pp_m*_r0/**/rank*_trace.json.gz"))
    ov_csv = tmp_path / "ov.csv"
    # Invoke LIVE repo's trace_overlap.py on traces with 7 gpu_user_annotation duplicates
    p_ov = _run_py(python_bin, ["analysis/trace_overlap.py", *tr_files, "--csv", str(ov_csv)], cwd=repo_root)
    assert p_ov.returncode == 0, p_ov.stderr
    figs = tmp_path / "figs"
    p_agg = _run_py(python_bin, ["analysis/aggregate.py", str(ws / "results/p2_pp_40gb/results.jsonl"), "--overlap-csv", str(ov_csv), "--out", str(figs)], cwd=repo_root)
    assert p_agg.returncode == 0, p_agg.stderr
    lines = (figs / "pp_bubble.csv").read_text().splitlines()
    hdr = lines[0].split(",")
    i_theo, i_tr = hdr.index("theoretical_bubble_frac"), hdr.index("trace_idle_frac")
    for ln in lines[1:]:
        parts = ln.split(",")
        assert abs(float(parts[i_theo]) - float(parts[i_tr])) < 0.05


def test_t3_10_remediated_rows_deduped_cleanly_by_aggregate(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T3-10 (F10+F11): Appending remediated OK rows after ERROR rows yields clean summary & decision_matrix."""
    rj = tmp_path / "remediated.jsonl"
    rows = [
        make_results_row(make_spec("p3_ddp_4x1_s2048_r0", "ddp", 4, 1, 2048, repeat=0), status="ERROR", rc=134),
        make_results_row(make_spec("p3_fsdp_4x1_s2048_r0", "fsdp", 4, 1, 2048, repeat=0), status="OK", tps_per_gpu=5400.0),
        make_results_row(make_spec("p3_ddp_4x1_s2048_r0", "ddp", 4, 1, 2048, repeat=0), status="OK", tps_per_gpu=5100.0),
    ]
    rj.write_text("".join(json.dumps(r) + "\n" for r in rows))
    figs = tmp_path / "figs"
    proc = _run_py(python_bin, ["analysis/aggregate.py", str(rj), "--out", str(figs)], cwd=repo_root)
    assert proc.returncode == 0, proc.stderr
    summary = (figs / "summary.csv").read_text()
    assert "ERROR" not in summary
    assert "fsdp" in (figs / "decision_matrix.csv").read_text()


@pytest.mark.live_workspace
def test_t3_11_orphan_cleanup_transitions_audit_to_zero(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T3-11 (F5+F8, Depends on M2): Cleaning orphan dirs transitions audit_results.py from non-zero to 0."""
    ws = build_passing_workspace(tmp_path)
    orphans = [ws / "results/p0_40gb/orphan_a", ws / "results/p2_ddp_40gb/orphan_b"]
    for o in orphans:
        o.mkdir(parents=True)
        (o / "spec.json").write_text("{}")
    j_out = tmp_path / "audit_t311.json"
    audit_proc = run_audit_cli(repo_root, ws / "results", python_bin=python_bin, json_out=j_out)
    assert audit_proc.returncode == 1, audit_proc.stdout + audit_proc.stderr
    findings = json.loads(j_out.read_text())["findings"]
    assert any(f["check_id"] == "CHK_ORPHAN_DIRS" and f["status"] == "FAIL" for f in findings), findings
    for o in orphans:
        shutil.rmtree(o)
    assert run_audit_cli(repo_root, ws / "results", python_bin=python_bin).returncode == 0


@pytest.mark.live_workspace
def test_t3_12_p5_reserved_memory_oom_audit_and_aggregate(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T3-12 (F5+F11, Depends on M2): p5 reserved-memory OOM passes audit_results.py and populates summary.csv."""
    ws = build_passing_workspace(tmp_path)
    assert run_audit_cli(repo_root, ws / "results", python_bin=python_bin).returncode == 0
    figs = tmp_path / "figs"
    proc = _run_py(python_bin, ["analysis/aggregate.py", str(ws / "results/p5_s8192_40gb/results.jsonl"), "--out", str(figs)], cwd=repo_root)
    assert proc.returncode == 0, proc.stderr
    assert "13.83" in (figs / "summary.csv").read_text()


@pytest.mark.live_workspace
def test_t3_13_p6_ddp_4x1_s16384_genuine_oom_vs_error(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T3-13 (F1+F3+F9, Depends on M2): Genuine 40GB OOM on p6_ddp_4x1_s16384 classifies OOM and passes audit."""
    shims = create_slurm_shims(tmp_path, python_bin)
    # Provide git shim so current_sw() populates sw["torchtitan"] matching DEFAULT_SW
    git_shim = shims["bin_dir"] / "git"
    git_shim.write_text("#!/bin/bash\necho c1522ec2372185b89e64c4a269a0b30a45e66227\n")
    git_shim.chmod(0o755)
    env = shims["build_env"]({"SLURM_JOB_ID": "9313", "SLURM_JOB_NUM_NODES": "4", "SHIM_BEHAVIOR": "oom"})
    ws = build_passing_workspace(tmp_path)
    p6_dir = ws / "results/p6_40gb"
    p = _run_py(
        python_bin,
        ["driver/run_sweep.py", "--sweep", "phase6_profile", "--only", "p6_ddp_4x1_s16384", "--force", "--max-nodes", "4", "--out", str(p6_dir)],
        cwd=repo_root,
        env=env,
    )
    assert p.returncode == 0, p.stderr
    rows = {r["name"]: r for r in (json.loads(l) for l in (p6_dir / "results.jsonl").read_text().splitlines() if l.strip())}
    assert rows["p6_ddp_4x1_s16384"]["status"] == "OOM"
    assert rows["p6_ddp_4x1_s16384"]["peak_reserved_gib_max_rank"] >= 0.7 * 39.49
    assert run_audit_cli(repo_root, ws / "results", python_bin=python_bin).returncode == 0


def test_t3_14_validate_fake_pg_sweeps_contract(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T3-14 (F4+F11): driver/validate.py --sweep phase3_topology --only 4x1 passes fake-PG validation."""
    shims = create_slurm_shims(tmp_path, python_bin)
    env = shims["build_env"]()
    proc = _run_py(
        python_bin,
        ["driver/validate.py", "--sweep", "phase3_topology", "--only", "4x1"],
        cwd=repo_root,
        env=env,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.count("PASS ") == 10


@pytest.mark.live_workspace
def test_t3_15_multiblock_40gb_80gb_audit_and_aggregate_separation(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T3-15 (F5+F10+F12, Depends on M2): Combined 40gb+80gb sweeps pass audit_results.py and isolate in aggregate.py."""
    ws = build_passing_workspace(tmp_path)
    assert run_audit_cli(repo_root, ws / "results", python_bin=python_bin).returncode == 0
    figs = tmp_path / "figs"
    proc = _run_py(
        python_bin,
        [
            "analysis/aggregate.py",
            str(ws / "results/p3_4x1_40gb/results.jsonl"),
            str(ws / "results/p4s_n2_80gb/results.jsonl"),
            "--out", str(figs),
        ],
        cwd=repo_root,
    )
    assert proc.returncode == 0, proc.stderr
    summary = (figs / "summary.csv").read_text()
    assert "40GB" in summary and "80GB" in summary


@pytest.mark.live_workspace
def test_t3_16_full_pipeline_audit_trace_overlap_aggregate(tmp_path: Path, repo_root: Path, python_bin: str) -> None:
    """T3-16 (F7+F11+F8, Depends on M2): audit_results.py -> trace_overlap.py -> aggregate.py end-to-end."""
    ws = build_passing_workspace(tmp_path)
    assert run_audit_cli(repo_root, ws / "results", python_bin=python_bin).returncode == 0
    traces = sorted(str(p) for p in (ws / "results/p2_pp_40gb").glob("p2_pp_m*_r0/**/rank*_trace.json.gz"))
    ov_csv = tmp_path / "ov.csv"
    assert _run_py(python_bin, ["analysis/trace_overlap.py", *traces, "--csv", str(ov_csv)], cwd=repo_root).returncode == 0
    jsonls = [
        str(ws / "results/p0_40gb/results.jsonl"),
        str(ws / "results/p2_pp_40gb/results.jsonl"),
        str(ws / "results/p3_4x1_40gb/results.jsonl"),
        str(ws / "results/p6_40gb/results.jsonl"),
    ]
    figs = tmp_path / "figs"
    assert _run_py(python_bin, ["analysis/aggregate.py", *jsonls, "--overlap-csv", str(ov_csv), "--out", str(figs)], cwd=repo_root).returncode == 0
    assert (figs / "summary.csv").exists()
    verify_clean_workspace_oracle(ws)
