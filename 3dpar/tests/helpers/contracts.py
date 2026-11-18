"""Shared opaque-box verification oracles for Tiers 1-4 (ZERO imports of project SUT internals)."""
from __future__ import annotations

import json
import math
import re
import statistics
import subprocess
import tempfile
from pathlib import Path
from typing import Any

REQUIRED_RESULT_KEYS = (
    "name", "strategy", "nodes", "gpn", "topo",
    "dp_replicate", "dp_shard", "tp", "pp",
    "steps", "compile", "cudagraph", "seq_len", "mbs",
    "status", "rc", "timed_out", "timeout_s", "wall_s",
    "world", "tokens_per_step", "nodelist", "slurm_job",
    "sw", "dp_impl", "n_steady", "cuda_graph",
    "nccl_runtime", "nccl_net", "nccl_socket_seen",
)

VALID_STATUSES = {"OK", "OOM", "TIMEOUT", "ERROR", "NO_METRICS", "BAD_NET"}

AUX_SWEEP_DIRS = {
    "collective_tests",
    "collective_tests_probe",
    "comm",
    "oom_40gb",
    "smoke_launchpar_40gb",
    "smoke_nogdr_40gb",
    "smoke_nogdrread_40gb",
}


def diagnose_4x1_run_dir(run_dir: Path) -> dict[str, Any]:
    """Opaque-box failure evidence extractor for 4x1 DDP/HSDP logs and step_env."""
    logs = sorted(run_dir.glob("rank*.log"))
    timeouts_ms: list[int] = []
    gdr_1 = False
    static_triton = False
    fr_timeout = False
    comm_names: list[str] = []
    nccl_nets: list[str] = []
    for lf in logs:
        txt = lf.read_text(errors="ignore")
        for m in re.finditer(r"Operation timed out after (\d+) ms", txt):
            timeouts_ms.append(int(m.group(1)))
        if "GDR 1" in txt:
            gdr_1 = True
        if "static_triton_launcher.py" in txt:
            static_triton = True
        if "FlightRecorderHook" in txt and "15000 ms" in txt:
            fr_timeout = True
        for m in re.finditer(r"Comm name set to ([^\s]+)", txt):
            comm_names.append(m.group(1))
        for m in re.finditer(r"NCCL INFO Using network (.+?)\s*$", txt, re.M):
            nccl_nets.append(m.group(1))

    step_env_file = run_dir / "step_env_rank0.json"
    nccl_env = {}
    if step_env_file.exists():
        nccl_env = json.loads(step_env_file.read_text()).get("nccl_env", {})

    return {
        "run_dir": str(run_dir),
        "n_logs": len(logs),
        "timeouts_ms": timeouts_ms,
        "gdr_1": gdr_1,
        "static_triton": static_triton,
        "flight_recorder_timeout": fr_timeout,
        "comm_names": comm_names,
        "nccl_nets": nccl_nets,
        "nccl_env": nccl_env,
        "mem_files": len(list(run_dir.glob("mem_rank*.json"))),
    }


def parse_sbatch_directives(path: Path) -> dict[str, list[str]]:
    """Parse #SBATCH directives from a Slurm batch script."""
    directives: dict[str, list[str]] = {}
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line.startswith("#SBATCH"):
            continue
        rest = line[len("#SBATCH"):].strip()
        parts = rest.split(None, 1)
        if not parts:
            continue
        flag = parts[0]
        val = parts[1].strip().strip('"').strip("'") if len(parts) > 1 else ""
        if "=" in flag and not val:
            flag, val = flag.split("=", 1)
            val = val.strip('"').strip("'")
        directives.setdefault(flag, []).append(val)
    return directives


def _wall_to_seconds(t_str: str) -> int:
    parts = [int(x) for x in t_str.split(":")]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return parts[0] * 60


def verify_slurm_qos_policy(qos: str, time_str: str, account: str | None) -> None:
    """Enforce R2 Slurm QoS and time limits."""
    assert account == "m5421_g", f"Expected Slurm account m5421_g, got {account!r}"
    secs = _wall_to_seconds(time_str)
    if qos == "debug":
        assert secs <= 1800, f"debug QoS max 30 min (1800s), got {time_str} ({secs}s)"
    elif qos == "interactive":
        assert secs <= 7200, f"interactive QoS max 2 hr (7200s), got {time_str} ({secs}s)"
    elif qos == "regular":
        assert secs > 7200, f"regular QoS forbidden when job fits interactive (<=2h) or debug (<=30m): {time_str}"
    else:
        raise AssertionError(f"Unexpected QoS {qos!r}")


def verify_slurm_hw_pinning(sweep_name: str, constraint: str | None) -> None:
    """Enforce R2 hardware pinning (-C gpu&hbm40g / gpu&hbm80g)."""
    assert constraint is not None, f"Missing -C constraint for {sweep_name}"
    norm = constraint.replace('"', "").replace("'", "")
    if "40gb" in sweep_name.lower():
        assert norm == "gpu&hbm40g", f"40gb sweep {sweep_name} must pin gpu&hbm40g, got {constraint!r}"
    elif "80gb" in sweep_name.lower():
        assert norm == "gpu&hbm80g", f"80gb sweep {sweep_name} must pin gpu&hbm80g, got {constraint!r}"
    else:
        assert norm in ("gpu&hbm40g", "gpu&hbm80g"), f"Unpinned constraint {constraint!r}"


def verify_slurm_concurrency(squeue_stdout: str, max_jobs: int = 2) -> int:
    """Verify active Slurm allocation count does not exceed R2 limit (max 2)."""
    job_ids: set[str] = set()
    for raw in squeue_stdout.splitlines():
        tok = raw.strip().split()[0] if raw.strip() else ""
        if not tok or tok.upper() in ("JOBID", "JOBID_RAW"):
            continue
        base_id = tok.split(".", 1)[0]
        job_ids.add(base_id)
    assert len(job_ids) <= max_jobs, (
        f"Concurrency limit {max_jobs} exceeded: {len(job_ids)} active ({sorted(job_ids)})"
    )
    return len(job_ids)


def run_audit_cli(
    ws: Path,
    results_dir: Path,
    python_bin: str,
    json_out: Path | None = None,
    extra_args: list[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Opaque-box CLI adapter for analysis/audit_results.py (inspects --help first)."""
    script = ws / "analysis/audit_results.py"
    assert script.exists(), f"Missing {script}"
    help_proc = subprocess.run([python_bin, str(script), "--help"], capture_output=True, text=True, timeout=30)
    help_txt = help_proc.stdout + help_proc.stderr

    cmd = [python_bin, str(script)]
    if "--results-dir" in help_txt:
        cmd += ["--results-dir", str(results_dir)]
    elif "--results" in help_txt:
        cmd += ["--results", str(results_dir)]
    elif "--root" in help_txt:
        cmd += ["--root", str(results_dir.parent)]
    else:
        cmd += [str(results_dir)]

    if json_out is not None:
        for flag in ("--json-out", "--out-json", "--json"):
            if flag in help_txt:
                if flag == "--json" and "store_true" in help_txt:
                    cmd += [flag]
                else:
                    cmd += [flag, str(json_out)]
                break

    if extra_args:
        cmd += list(extra_args)

    return subprocess.run(cmd, cwd=str(ws), capture_output=True, text=True, timeout=120)


def verify_clean_workspace_oracle(ws: Path) -> dict[str, Any]:
    """Shared opaque-box audit oracle across ws/results/*/results.jsonl."""
    results_root = ws / "results"
    assert results_root.is_dir(), f"Missing {results_root}"
    sweep_dirs = sorted(d for d in results_root.iterdir() if d.is_dir() and d.name != "comm")
    assert sweep_dirs, "No sweep directories found under results/"

    total_rows = 0
    seen_sw: set[str] = set()
    orphans: list[str] = []

    for sdir in sweep_dirs:
        rj = sdir / "results.jsonl"
        assert rj.exists(), f"Missing results.jsonl in {sdir}"
        raw_lines = [ln for ln in rj.read_text().splitlines() if ln.strip()]
        assert raw_lines, f"Empty results.jsonl in {sdir}"

        rows: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, Any]] = set()
        for idx, line in enumerate(raw_lines, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AssertionError(f"Corrupt JSONL at {rj}:{idx}: {exc}") from exc
            rows.append(row)
            key = (row["name"], row.get("repeat"))
            assert key not in seen_keys, f"Duplicate (name, repeat) {key} in {rj}"
            seen_keys.add(key)

            for req in REQUIRED_RESULT_KEYS:
                assert req in row, f"Missing required key {req!r} in {rj}:{idx} ({row.get('name')})"
            assert row["status"] in VALID_STATUSES, f"Invalid status {row['status']!r} in {rj}:{idx}"

            sw = row.get("sw") or {}
            if sw.get("torch"):
                seen_sw.add(f"{sw.get('torch')}|{sw.get('cuda')}|{sw.get('nccl')}|{sw.get('torchtitan')}")

            # Spec cudagraph fidelity across all sweeps (matches audit_results.py CHK_CUDAGRAPH_FIDELITY,
            # including its KNOWN_CUDAGRAPH_MISMATCHES exemption for historical collective_tests __nograph probes)
            if not (sdir.name == "collective_tests" and row["name"].endswith("__nograph")):
                if row["status"] == "OK":
                    assert bool(row["cudagraph"]) == bool(row["cuda_graph"]), (
                        f"cudagraph mismatch on OK row {row['name']} in {rj}: spec={row['cudagraph']} observed={row['cuda_graph']}"
                    )
                elif (not bool(row["cudagraph"])) and bool(row["cuda_graph"]):
                    raise AssertionError(
                        f"cudagraph=False but cuda_graph=True on {row['status']} row {row['name']} in {rj}"
                    )

            rdir = sdir / row["name"]
            if row["status"] == "OK":
                assert row.get("n_steady", 0) > 0, f"OK row {row['name']} has n_steady <= 0"
                assert row.get("n_ranks_logged") == row["world"], f"OK row {row['name']} n_ranks_logged != world"
                mfu = row.get("mfu")
                assert mfu is not None and 0 < float(mfu) <= 95.0, f"Out-of-range MFU {mfu} on {row['name']}"
                lc = row.get("loss_curve") or []
                assert lc and all(
                    isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                    for x in lc
                ), f"Non-finite or non-numeric loss_curve on {row['name']}"
                fl = row.get("final_loss")
                assert isinstance(fl, (int, float)) and not isinstance(fl, bool) and math.isfinite(fl), (
                    f"Invalid final_loss on {row['name']}"
                )
                if int(row["nodes"]) > 1:
                    assert row.get("nccl_net") == ["AWS Libfabric"], f"Unexpected multi-node nccl_net on {row['name']}: {row.get('nccl_net')}"
                    assert row.get("nccl_socket_seen") is False, f"Socket seen on {row['name']}"
                if row.get("profile"):
                    freq = int(row.get("profile_freq", 20))
                    traces = list((rdir / "titan_out" / "profiling" / "traces" / f"iteration_{freq}").glob("rank*_trace.json.gz"))
                    assert len(traces) == int(row["world"]), (
                        f"Expected {row['world']} traces for profiled OK run {row['name']}, found {len(traces)}"
                    )
            elif row["status"] == "OOM":
                mf = float(row.get("mem_fraction") or 0.0)
                tot = float(row.get("total_memory_gib") or 39.49)
                eff_cap = tot * mf if mf > 0 else tot
                resv = row.get("peak_reserved_gib_max_rank")
                assert resv is not None and float(resv) >= 0.7 * eff_cap, (
                    f"Low-memory or missing telemetry OOM on {row['name']}: reserved={resv}, eff_cap={eff_cap}"
                )
            else:
                if sdir.name not in AUX_SWEEP_DIRS:
                    raise AssertionError(f"Unexpected non-OK/OOM row {row['name']} status={row['status']} in {rj}")

            # Verify spec.json exists and agrees with results.jsonl row
            spec_path = rdir / "spec.json"
            assert spec_path.exists(), f"Missing spec.json in {rdir}"
            spec_obj = json.loads(spec_path.read_text())
            for k, v in spec_obj.items():
                if k in row:
                    assert row[k] == v, f"spec.json mismatch for {k!r} on {sdir.name}/{row['name']}: spec={v!r} row={row[k]!r}"

            # Inspect every mem_rank*.json in run dir for completeness & hardware purity
            mem_files = (
                sorted(rdir.glob("mem_rank*.json")) + sorted((rdir / "titan_out").glob("mem_rank*.json"))
                if rdir.is_dir()
                else []
            )
            if row["status"] == "OK":
                assert rdir.is_dir(), f"Missing run dir {rdir} for OK row {row['name']}"
                assert len(mem_files) == int(row["world"]), (
                    f"OK row {sdir.name}/{row['name']} has {len(mem_files)} mem_rank*.json files, expected world={row['world']}"
                )
            elif row["status"] == "OOM":
                assert rdir.is_dir(), f"Missing run dir {rdir} for OOM row {row['name']}"
                assert len(mem_files) >= 1, f"OOM row {sdir.name}/{row['name']} has 0 mem_rank*.json files"
            if mem_files:
                devs = {json.loads(mf_p.read_text()).get("device_name") for mf_p in mem_files}
                assert len(devs) == 1, f"Mixed hardware across mem_rank*.json in {rdir}: {devs}"
                dev = next(iter(devs))
                if sdir.name.endswith("_40gb"):
                    assert "40GB" in (dev or ""), f"40gb sweep {sdir.name} has {dev}"
                elif sdir.name.endswith("_80gb"):
                    assert "80GB" in (dev or ""), f"80gb sweep {sdir.name} has {dev}"

        # Orphan dir check
        row_names = {r["name"] for r in rows}
        for sub in sorted(sdir.iterdir()):
            if sub.is_dir() and sub.name != "env" and sub.name not in row_names:
                orphans.append(f"{sdir.name}/{sub.name}")

        # Repeat CV & transport check
        groups: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            if r.get("repeat") is not None and r["status"] == "OK":
                base = re.sub(r"_r\d+$", "", r["name"])
                groups.setdefault(base, []).append(r)
        for base, grp in groups.items():
            if len(grp) >= 2:
                vals = [float(x["tps_per_gpu"]) for x in grp if x.get("tps_per_gpu")]
                if len(vals) >= 2 and statistics.mean(vals) > 0:
                    cv = 100.0 * statistics.stdev(vals) / statistics.mean(vals)
                    assert cv <= 3.0, f"High repeat CV={cv:.2f}% on {sdir.name}/{base}"
                gdrs = {
                    (
                        (x.get("step_env") or {}).get("nccl_env", {}).get("NCCL_NET_GDR_READ"),
                        (x.get("step_env") or {}).get("nccl_env", {}).get("NCCL_NET_GDR_LEVEL"),
                    )
                    for x in grp
                    if x.get("step_env")
                }
                assert len(gdrs) <= 1, f"Mixed GDR transport across repeats of {base}: {gdrs}"

        total_rows += len(rows)

    assert len(seen_sw) <= 1, f"Mixed software stacks in workspace: {seen_sw}"
    assert not orphans, f"Uncleaned orphan directories found: {orphans}"
    return {"total_rows": total_rows, "sweeps": len(sweep_dirs), "orphans": orphans}


def verify_ac1(ws: Path) -> None:
    """AC1: Root cause of 4x1 DDP & HSDP ERROR runs identified and documented with Slurm/log evidence."""
    diag_docs = [p for p in (ws / "AUDIT_SUMMARY.md", ws / "DIAGNOSIS.md") if p.exists()]
    if not diag_docs and (ws / "RESULTS_SUMMARY.md").exists():
        diag_docs = [ws / "RESULTS_SUMMARY.md"]
    assert diag_docs, "No diagnostic document (AUDIT_SUMMARY.md / DIAGNOSIS.md / RESULTS_SUMMARY.md) found"
    combined = "\n".join(p.read_text() for p in diag_docs)

    assert "p3_4x1_40gb" in combined and "12" in combined, "Must document p3_4x1_40gb (12 ERROR rows)"
    assert "p6_40gb" in combined and "2" in combined, "Must document p6_40gb (2 ERROR rows)"
    assert "ddp" in combined.lower() and "hsdp" in combined.lower(), "Must name both DDP and HSDP"
    assert any(j in combined for j in ("60887205", "60990968", "61025904")), "Must cite concrete Slurm job IDs"
    assert "60887205" in combined and "61025904" in combined, "Must cite both p3 (60887205) and p6 (61025904) Slurm job IDs"
    assert "PHB" in combined, "Must cite NCCL_NET_GDR_LEVEL=PHB evidence"
    assert "tp > 1 or pp > 1" in combined or "tp>1 or pp>1" in combined, "Must cite driver/run_sweep.py (tp > 1 or pp > 1) omission"
    assert any(t in combined for t in ("300", "600", "100")), "Must cite watchdog timeout durations"
    assert (ws / "driver/run_sweep.py").exists(), "Referenced driver/run_sweep.py must exist"
    assert (ws / "results/p3_4x1_40gb").is_dir() and (ws / "results/p6_40gb").is_dir(), "Referenced result dirs must exist"


def verify_ac2(ws: Path) -> None:
    """AC2: Pre-benchmark Slurm verification for fixed 4x1 DDP & HSDP passed before benchmarking."""
    verify_dirs = [ws / "results/collective_tests", *sorted((ws / "results").glob("verify_4x1*"))]
    rows_with_dir: list[tuple[Path, dict[str, Any]]] = []
    for vd in verify_dirs:
        rj = vd / "results.jsonl"
        if rj.exists():
            for ln in rj.read_text().splitlines():
                if ln.strip():
                    rows_with_dir.append((vd, json.loads(ln)))

    assert rows_with_dir, "No pre-benchmark verification results.jsonl found"

    def _is_4x1_ok(r: dict[str, Any], strat: str) -> bool:
        if r.get("status") != "OK" or r.get("rc") != 0 or r.get("timed_out") is not False:
            return False
        if int(r.get("nodes", 0)) != 4 or int(r.get("gpn", 0)) != 1:
            return False
        name = r.get("name", "")
        if strat == "ddp":
            return r.get("strategy") == "ddp" or "_ddp_4x1" in name
        return (int(r.get("dp_replicate", 1)) > 1 and int(r.get("dp_shard", 1)) > 1) or "hsdp_4x1" in name

    ddp_ok = [(d, r) for d, r in rows_with_dir if _is_4x1_ok(r, "ddp")]
    hsdp_ok = [(d, r) for d, r in rows_with_dir if _is_4x1_ok(r, "hsdp")]
    assert ddp_ok, "Missing passing pre-benchmark verification row for 4x1 DDP"
    assert hsdp_ok, "Missing passing pre-benchmark verification row for 4x1 HSDP"

    max_verify_mtime = 0.0
    for vd, r in ddp_ok + hsdp_ok:
        assert r.get("nccl_net") == ["AWS Libfabric"], f"Verification {r['name']} bad nccl_net: {r.get('nccl_net')}"
        assert r.get("nccl_socket_seen") is False, f"Verification {r['name']} saw socket"
        rdir = vd / r["name"]
        assert rdir.is_dir(), f"Missing verification run dir {rdir}"
        spec_file = rdir / "spec.json"
        assert spec_file.exists(), f"Missing verification spec.json in {rdir}"
        mfiles = sorted(rdir.glob("mem_rank*.json")) + sorted((rdir / "titan_out").glob("mem_rank*.json"))
        assert len(mfiles) == 4, f"Expected 4 mem_rank*.json in {rdir}, got {len(mfiles)}"
        for mf in mfiles:
            assert "40GB" in json.loads(mf.read_text()).get("device_name", ""), f"Non-40GB device in {mf}"
        max_verify_mtime = max(max_verify_mtime, spec_file.stat().st_mtime)

    p3_rj = ws / "results/p3_4x1_40gb/results.jsonl"
    if p3_rj.exists() and max_verify_mtime > 0:
        p3_target_specs = [
            *list((ws / "results/p3_4x1_40gb").glob("p3_*ddp_4x1*/spec.json")),
            *list((ws / "results/p3_4x1_40gb").glob("p3_*hsdp_4x1*/spec.json")),
        ]
        if p3_target_specs:
            min_bench_mtime = min(p.stat().st_mtime for p in p3_target_specs)
            assert max_verify_mtime <= min_bench_mtime, (
                f"Pre-benchmark verification mtime ({max_verify_mtime}) must precede p3_4x1_40gb benchmark ({min_bench_mtime})"
            )


def verify_ac3(ws: Path) -> None:
    """AC3: Fixed 4x1 DDP & HSDP benchmarks complete cleanly under allowed QoS & -C pinning."""
    p3_rj = ws / "results/p3_4x1_40gb/results.jsonl"
    assert p3_rj.exists(), f"Missing {p3_rj}"
    p3_rows = [json.loads(ln) for ln in p3_rj.read_text().splitlines() if ln.strip()]
    assert len(p3_rows) == 30, f"Expected 30 rows in p3_4x1_40gb, got {len(p3_rows)}"
    bad_p3 = [r["name"] for r in p3_rows if r["status"] in ("ERROR", "TIMEOUT", "BAD_NET", "NO_METRICS")]
    assert not bad_p3, f"Non-OK/OOM rows in p3_4x1_40gb: {bad_p3}"

    ddp_hsdp_rows = [r for r in p3_rows if ("ddp_4x1" in r["name"] or "hsdp_4x1" in r["name"])]
    assert len(ddp_hsdp_rows) == 12, f"Expected 12 ddp/hsdp 4x1 rows, got {len(ddp_hsdp_rows)}"
    for r in ddp_hsdp_rows:
        rdir = ws / "results/p3_4x1_40gb" / r["name"]
        mfiles = sorted(rdir.glob("mem_rank*.json")) + sorted((rdir / "titan_out").glob("mem_rank*.json"))
        if r["name"].startswith("p3_ddp_4x1_s8192_r"):
            assert r["status"] in ("OK", "OOM"), f"{r['name']} status={r['status']}"
            if r["status"] == "OOM":
                assert r["rc"] == 1, f"{r['name']} OOM rc={r.get('rc')} != 1"
                assert float(r.get("peak_reserved_gib_max_rank") or 0.0) >= 0.7 * 39.49, (
                    f"{r['name']} OOM missing memory telemetry"
                )
                assert len(mfiles) >= 1, f"Missing mem_rank*.json in {rdir}"
                for mf in mfiles:
                    assert "40GB" in json.loads(mf.read_text()).get("device_name", "")
                continue
        else:
            assert r["status"] == "OK", f"{r['name']} status={r['status']}"
        assert r["rc"] == 0 and r["timed_out"] is False
        assert r["n_steady"] == 60, f"{r['name']} n_steady={r.get('n_steady')} != 60"
        assert r["n_ranks_logged"] == 4
        assert r.get("nccl_net") == ["AWS Libfabric"]
        assert r.get("nccl_socket_seen") is False
        assert len(mfiles) == 4, f"Missing mem_rank*.json in {rdir}"
        for mf in mfiles:
            assert "40GB" in json.loads(mf.read_text()).get("device_name", "")

    # Check repeat CV <= 3% on p3 ddp/hsdp (skip CV when genuine 40GB OOM occurs on p3_ddp_4x1_s8192)
    for base in ("p3_ddp_4x1_s2048", "p3_ddp_4x1_s8192", "p3_hsdp_4x1_s2048", "p3_hsdp_4x1_s8192"):
        grp_rows = [r for r in ddp_hsdp_rows if r["name"].startswith(base + "_r")]
        assert len(grp_rows) == 3, f"Missing 3 repeats for {base}"
        if base == "p3_ddp_4x1_s8192" and any(r["status"] == "OOM" for r in grp_rows):
            continue
        grp = [float(r["tps_per_gpu"]) for r in grp_rows]
        cv = 100.0 * statistics.stdev(grp) / statistics.mean(grp)
        assert cv <= 3.0, f"High CV {cv:.2f}% on {base}"

    # Check p6_40gb
    p6_rj = ws / "results/p6_40gb/results.jsonl"
    assert p6_rj.exists(), f"Missing {p6_rj}"
    p6_rows = [json.loads(ln) for ln in p6_rj.read_text().splitlines() if ln.strip()]
    assert len(p6_rows) == 28, f"Expected 28 rows in p6_40gb, got {len(p6_rows)}"
    bad_p6 = [r["name"] for r in p6_rows if r["status"] in ("ERROR", "TIMEOUT", "BAD_NET", "NO_METRICS")]
    assert not bad_p6, f"Unexpected failure rows in p6_40gb: {bad_p6}"
    p6_by_name = {r["name"]: r for r in p6_rows}
    for name in ("p6_ddp_4x1_s2048", "p6_ddp_4x1_s16384"):
        r = p6_by_name[name]
        assert r["status"] in ("OK", "OOM"), f"{name} bad status {r['status']}"
        if r["status"] == "OOM":
            assert float(r.get("peak_reserved_gib_max_rank") or 0.0) >= 0.7 * 39.49, f"{name} OOM missing memory telemetry"
            assert len(list((ws / "results/p6_40gb" / name).glob("mem_rank*.json"))) >= 1
        elif r.get("profile"):
            freq = int(r.get("profile_freq", 20))
            traces = list((ws / "results/p6_40gb" / name / "titan_out/profiling/traces" / f"iteration_{freq}").glob("rank*_trace.json.gz"))
            assert len(traces) == 4, f"Missing 4 traces on OK {name}"

    # Slurm QoS & pinning check across slurm/*.sbatch
    sbatch_files = sorted((ws / "slurm").glob("*.sbatch"))
    assert sbatch_files, f"No *.sbatch scripts found under {ws / 'slurm'}"
    for sb in sbatch_files:
        dirs = parse_sbatch_directives(sb)
        c_vals = dirs.get("-C", [])
        assert c_vals, f"Missing #SBATCH -C hardware constraint in {sb.name}"
        for c in c_vals:
            verify_slurm_hw_pinning(sb.name, c)
        if "-A" in dirs:
            assert dirs["-A"][0] == "m5421_g", f"{sb.name} uses wrong account {dirs['-A'][0]!r}"
        if "-q" in dirs:
            assert "-t" in dirs, f"{sb.name} sets -q {dirs['-q'][0]!r} without -t walltime"
            acct = dirs["-A"][0] if "-A" in dirs else "m5421_g"
            verify_slurm_qos_policy(dirs["-q"][0], dirs["-t"][0], acct)


def verify_ac4(ws: Path, python_bin: str = "python", require_audit_script: bool = False) -> None:
    """AC4: Reproducible audit_results.py + trace_overlap.py inspection across all finished sweeps."""
    audit_script = ws / "analysis/audit_results.py"
    if require_audit_script:
        assert audit_script.exists(), f"Missing {audit_script}"
    if audit_script.exists():
        with tempfile.TemporaryDirectory() as td:
            j_out = Path(td) / "audit.json"
            proc = run_audit_cli(ws, ws / "results", python_bin=python_bin, json_out=j_out)
            assert proc.returncode == 0, f"audit_results.py failed ({proc.returncode}): {proc.stdout}\n{proc.stderr}"

    verify_clean_workspace_oracle(ws)

    # Also verify trace_overlap.py on p6/p2 traces if present
    trace_files = sorted((ws / "results").glob("**/rank*_trace.json.gz"))[:4]
    if trace_files:
        to_script = ws / "analysis/trace_overlap.py"
        assert to_script.exists(), f"Missing {to_script}"
        with tempfile.TemporaryDirectory() as td:
            csv_out = Path(td) / "overlap.csv"
            proc = subprocess.run(
                [python_bin, str(to_script), *[str(t) for t in trace_files], "--csv", str(csv_out)],
                cwd=str(ws),
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert proc.returncode == 0, f"trace_overlap.py failed: {proc.stderr}"
            lines = csv_out.read_text().splitlines()
            assert len(lines) >= 2
            hdr = lines[0].split(",")
            idx_ns = hdr.index("n_steps")
            idx_idle = hdr.index("idle_frac")
            for row_s in lines[1:]:
                parts = row_s.split(",")
                assert int(parts[idx_ns]) <= 2, f"Inflated n_steps={parts[idx_ns]} in trace_overlap.py"
                idle = float(parts[idx_idle])
                assert 0.0 <= idle <= 1.0


def verify_ac5(ws: Path) -> None:
    """AC5: AUDIT_SUMMARY.md documents checks performed and every anomaly found."""
    audit_md = ws / "AUDIT_SUMMARY.md"
    assert audit_md.exists(), f"Missing {audit_md}"
    txt = audit_md.read_text()
    assert "TODO" not in txt and "TBD" not in txt, "AUDIT_SUMMARY.md contains unresolved TODO/TBD"
    lower = txt.lower()
    for term in (
        "p3_4x1_40gb",
        "p6_40gb",
        "cudagraph",
        "trace_overlap",
        "orphan",
        "p5",
        "reserved",
        "qos",
    ):
        assert term in lower, f"AUDIT_SUMMARY.md missing required topic {term!r}"
    assert any(s in txt for s in ("p3_tp_2x2", "p6_tp_2x2", "h8_dp2_tp4_pp1")), "Missing mixed transport findings"
    assert (
        "smoke_nogdrread_40gb" in txt
        or "smoke2n_pp" in txt
        or "mixed hardware" in lower
        or "mixed-node" in lower
    ), "Missing mixed-node hardware finding"


def verify_ac6(ws: Path, python_bin: str = "python", require_audit_script: bool = False) -> None:
    """AC6: QoS-feasible anomalous cells fixed, re-run, and verified clean in recorded results."""
    bench_py = ws / "titan_recipes/bench.py"
    assert bench_py.exists(), f"Missing {bench_py}"
    bench_txt = bench_py.read_text()
    assert "disable_cuda_graphs" in bench_txt, "titan_recipes/bench.py missing disable_cuda_graphs fix"

    p6_rj = ws / "results/p6_40gb/results.jsonl"
    assert p6_rj.exists(), f"Missing {p6_rj}"
    p6_rows = {r["name"]: r for r in (json.loads(l) for l in p6_rj.read_text().splitlines() if l.strip())}
    for s in ("ddp", "fsdp", "tp", "pp"):
        name = f"p6_{s}_1x4_s2048_nocg"
        assert name in p6_rows, f"Missing {name}"
        assert p6_rows[name]["cudagraph"] is False and p6_rows[name]["cuda_graph"] is False, (
            f"{name} cudagraph mismatch: {p6_rows[name].get('cudagraph')} vs {p6_rows[name].get('cuda_graph')}"
        )
        rdir = ws / "results/p6_40gb" / name
        if rdir.is_dir():
            for lf in rdir.glob("rank*.log"):
                assert "Recorded CUDA graph" not in lf.read_text(errors="ignore"), (
                    f"Recorded CUDA graph leaked into {lf}"
                )

    verify_ac4(ws, python_bin=python_bin, require_audit_script=require_audit_script)

    res_md = ws / "RESULTS_SUMMARY.md"
    assert res_md.exists(), f"Missing {res_md}"
    res_txt = res_md.read_text()
    assert "remaining failures are the 4-node DDP/HSDP cells" not in res_txt, "Stale ERROR text in RESULTS_SUMMARY.md"
    assert "12 ERROR" not in res_txt, "Stale 12 ERROR in RESULTS_SUMMARY.md"

    # Run aggregate.py on workspace JSONLs
    agg_script = ws / "analysis/aggregate.py"
    assert agg_script.exists(), f"Missing {agg_script}"
    jsonls = sorted(str(p) for p in (ws / "results").glob("*/results.jsonl") if p.parent.name != "collective_tests")
    with tempfile.TemporaryDirectory() as td:
        proc = subprocess.run(
            [python_bin, str(agg_script), *jsonls, "--out", td],
            cwd=str(ws),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"aggregate.py failed: {proc.stderr}"
        assert (Path(td) / "summary.csv").exists()
