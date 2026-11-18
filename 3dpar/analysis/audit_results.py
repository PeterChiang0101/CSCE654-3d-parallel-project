#!/usr/bin/env python3
"""Reproducible audit of benchmark results under results/.

Checks JSONL & spec.json schema, sweep grid completeness, orphan directories,
per-rank hardware purity (mem_rank*.json), software stack uniformity, multi-node
NCCL transport consistency, CUDA-graph fidelity, unexpected failures, repeat
consistency/CV, OOM memory telemetry, steady-step metrics, loss outliers, and
profiler trace completeness.

Exit codes:
  0: zero active FAIL findings
  1: one or more active FAIL findings
  2: invalid CLI arguments or missing --results-dir
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import json
import math
from pathlib import Path
import re
import statistics
import sys
from typing import Dict, List, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "driver"))
from sweeps import SWEEPS  # noqa: E402


ALL_CHECKS = [
    "CHK_JSONL_SCHEMA",
    "CHK_SWEEP_GRID",
    "CHK_ORPHAN_DIRS",
    "CHK_HW_PURITY",
    "CHK_SW_STACK",
    "CHK_TRANSPORT",
    "CHK_CUDAGRAPH_FIDELITY",
    "CHK_UNEXPECTED_FAILURES",
    "CHK_REPEAT_CONSISTENCY",
    "CHK_OOM_TELEMETRY",
    "CHK_METRICS_AND_TRACES",
]

VALID_STATUSES = {"OK", "OOM", "TIMEOUT", "ERROR", "NO_METRICS", "BAD_NET"}

BASE_REQUIRED_KEYS = {
    "compile",
    "cuda_graph",
    "cudagraph",
    "dp_impl",
    "dp_replicate",
    "dp_shard",
    "gpn",
    "mbs",
    "n_steady",
    "name",
    "nccl_net",
    "nccl_runtime",
    "nccl_socket_seen",
    "nodelist",
    "nodes",
    "out_dir",
    "pp",
    "rc",
    "seq_len",
    "slurm_job",
    "status",
    "steps",
    "strategy",
    "sw",
    "timed_out",
    "timeout_s",
    "tokens_per_step",
    "topo",
    "tp",
    "wall_s",
    "world",
}

CANONICAL_EXTRA_KEYS = {"repeat", "step_env"}

AUX_DIRS = {
    "collective_tests",
    "comm",
    "oom_40gb",
    "smoke_launchpar_40gb",
    "smoke_nogdr_40gb",
    "smoke_nogdrread_40gb",
    "verify_4x1_m1",
}


def _build_canonical_dirs():
    dirs = {
        "smoke_40gb": ("smoke", "40gb", 1, None),
        "p0_40gb": ("phase0_baseline", "40gb", 1, None),
        "p0_80gb": ("phase0_baseline", "80gb", 1, None),
        "p6_40gb": ("phase6_profile", "40gb", 1, None),
        "h8_40gb": ("hybrid8", "40gb", 1, None),
    }
    for strat in ("ddp", "fsdp", "tp", "pp"):
        for hw in ("40gb", "80gb"):
            reps = 3 if hw == "40gb" else 1
            dirs[f"p2_{strat}_{hw}"] = (
                "phase2_intra",
                hw,
                reps,
                lambda s, st=strat: s["strategy"] == st,
            )
    for topo in ("1x4", "2x2", "4x1"):
        dirs[f"p3_{topo}_40gb"] = (
            "phase3_topology",
            "40gb",
            3,
            lambda s, tp=topo: s["topo"] == tp,
        )
    for n in (1, 2, 4):
        for hw in ("40gb", "80gb"):
            dirs[f"p4w_n{n}_{hw}"] = (
                "phase4_weak",
                hw,
                1,
                lambda s, nn=n: s["nodes"] == nn,
            )
            dirs[f"p4s_n{n}_{hw}"] = (
                "phase4_strong",
                hw,
                1,
                lambda s, nn=n: s["nodes"] == nn,
            )
    for seq in (2048, 8192, 16384):
        for hw in ("40gb", "80gb"):
            dirs[f"p5_s{seq}_{hw}"] = (
                "phase5_memory",
                hw,
                1,
                lambda s, sq=seq: s["seq_len"] == sq,
            )
    return dirs


CANONICAL_DIRS = _build_canonical_dirs()


def _known_unexpected_failures():
    known = set()
    for s in (2048, 8192):
        for strat in ("ddp", "hsdp"):
            for r in range(3):
                known.add(("p3_4x1_40gb", f"p3_{strat}_4x1_s{s}_r{r}", "ERROR"))
    known.add(("p6_40gb", "p6_ddp_4x1_s2048", "ERROR"))
    known.add(("p6_40gb", "p6_ddp_4x1_s16384", "ERROR"))
    known.update({
        ("collective_tests", "p3_tp_2x2_s2048__nograph", "ERROR"),
        ("collective_tests", "p3_ddp_4x1_s2048__gdr0", "ERROR"),
        ("collective_tests", "p3_ddp_4x1_s2048__nograph", "TIMEOUT"),
        ("collective_tests", "p4s_tp_2x4__nograph", "ERROR"),
        ("collective_tests", "p3_tp_4x1_s2048__gdr0_gdrloc", "ERROR"),
        ("collective_tests", "p3_tp_4x1_s2048__gdr0", "TIMEOUT"),
    })
    return known


KNOWN_UNEXPECTED_FAILURES = _known_unexpected_failures()


def _known_cudagraph_mismatches():
    known = {
        ("h8_40gb", "h8_dp2_tp2_pp2"),
        ("h8_40gb", "h8_dp1_tp4_pp2"),
        ("h8_40gb", "h8_dp1_tp2_pp4"),
        ("p4s_n2_40gb", "p4s_pp_2x4"),
        ("p4s_n2_80gb", "p4s_pp_2x4"),
        ("p4s_n4_40gb", "p4s_pp_4x4"),
        ("p4s_n4_80gb", "p4s_pp_4x4"),
        ("p4w_n2_40gb", "p4w_pp_n2"),
        ("p4w_n2_80gb", "p4w_pp_n2"),
        ("p4w_n4_40gb", "p4w_pp_n4"),
        ("p4w_n4_80gb", "p4w_pp_n4"),
        ("p6_40gb", "p6_ddp_1x4_s2048_nocg"),
        ("p6_40gb", "p6_fsdp_1x4_s2048_nocg"),
        ("p6_40gb", "p6_tp_1x4_s2048_nocg"),
        ("p6_40gb", "p6_pp_1x4_s2048_nocg"),
        ("p6_40gb", "p6_pp_2x2_s2048"),
        ("p6_40gb", "p6_pp_2x2_s16384"),
        ("p6_40gb", "p6_pp_4x1_s2048"),
        ("p6_40gb", "p6_pp_4x1_s16384"),
        ("smoke_40gb", "smoke2n_pp"),
        ("smoke_nogdr_40gb", "smoke2n_pp"),
        ("smoke_nogdrread_40gb", "smoke2n_pp"),
        ("collective_tests", "p3_tp_2x2_s2048__nograph"),
        ("collective_tests", "p4s_tp_2x4__nograph"),
    }
    for s in (2048, 8192):
        for r in range(3):
            known.add(("p3_2x2_40gb", f"p3_pp_2x2_s{s}_r{r}"))
            known.add(("p3_4x1_40gb", f"p3_pp_4x1_s{s}_r{r}"))
    return known


KNOWN_CUDAGRAPH_MISMATCHES = _known_cudagraph_mismatches()

KNOWN_MIXED_TRANSPORT_GROUPS = {
    ("p3_2x2_40gb", "tp|has_tp_pp=True|2x2"),
    ("p6_40gb", "tp|has_tp_pp=True|2x2"),
    ("h8_40gb", "hybrid|has_tp_pp=True|2x4"),
}

KNOWN_REPEAT_CV_GROUPS = {
    ("p3_2x2_40gb", "p3_tp_2x2_s2048"),
    ("p3_2x2_40gb", "p3_tp_2x2_s8192"),
}


def _hw_suffix(dir_name: str) -> str:
    if dir_name.endswith("_40gb"):
        return "40gb"
    if dir_name.endswith("_80gb"):
        return "80gb"
    return "none"


def _expected_grid_names(dir_name: str) -> List[str]:
    sweep_name, _, repeats, pred = CANONICAL_DIRS[dir_name]
    specs = list(SWEEPS[sweep_name]())
    if pred is not None:
        specs = [s for s in specs if pred(s)]
    if repeats > 1:
        return [f"{s['name']}_r{r}" for s in specs for r in range(repeats)]
    return [s["name"] for s in specs]


def _is_known_finding(check_id: str, dir_name: str, run_name: str, details: dict) -> bool:
    if check_id == "CHK_UNEXPECTED_FAILURES":
        return (dir_name, run_name, details.get("status")) in KNOWN_UNEXPECTED_FAILURES
    if check_id == "CHK_CUDAGRAPH_FIDELITY":
        return (
            (dir_name, run_name) in KNOWN_CUDAGRAPH_MISMATCHES
            and details.get("cudagraph") is False
            and details.get("cuda_graph") is True
        )
    if check_id == "CHK_TRANSPORT":
        return (
            details.get("kind") == "mixed_transport"
            and (dir_name, run_name) in KNOWN_MIXED_TRANSPORT_GROUPS
        )
    if check_id == "CHK_REPEAT_CONSISTENCY":
        return (
            details.get("kind") == "high_cv"
            and (dir_name, run_name) in KNOWN_REPEAT_CV_GROUPS
        )
    if check_id == "CHK_SWEEP_GRID":
        return (
            dir_name == "p4s_n2_80gb"
            and run_name == "p4s_tp_2x4"
            and details.get("replacement") is True
        )
    if check_id == "CHK_HW_PURITY":
        return (
            dir_name == "smoke_nogdrread_40gb"
            and run_name == "smoke2n_pp"
            and details.get("kind") == "mixed_devices"
        )
    return False


def run_audit(args: argparse.Namespace) -> dict:
    results_dir = Path(args.results_dir).resolve()
    findings = []

    def add_finding(check_id: str, severity: str, dir_name: str, run_name: str,
                    message: str, details: Optional[Dict] = None):
        det = details or {}
        status = "KNOWN" if (args.allow_known and _is_known_finding(check_id, dir_name, run_name, det)) else "FAIL"
        findings.append({
            "check_id": check_id,
            "severity": severity,
            "status": status,
            "dir": dir_name,
            "run": run_name,
            "message": message,
            "details": det,
        })

    subdirs = sorted([p for p in results_dir.iterdir() if p.is_dir()], key=lambda p: p.name)
    if args.only:
        subdirs = [p for p in subdirs if args.only in p.name]

    dir_meta = {}
    dir_rows = {}
    all_rows_records = []  # list of (dir_name, is_canonical, row)

    # Check missing canonical directories when --only is not active
    if not args.only:
        present_names = {p.name for p in subdirs}
        for cname in sorted(CANONICAL_DIRS):
            if cname not in present_names:
                add_finding(
                    "CHK_SWEEP_GRID",
                    "CRITICAL",
                    cname,
                    "(dir)",
                    f"expected canonical directory {cname} is missing",
                    {"missing_dir": True},
                )

    for subdir in subdirs:
        dname = subdir.name
        is_canonical = dname in CANONICAL_DIRS
        is_aux = dname in AUX_DIRS
        if not is_canonical and not is_aux:
            add_finding(
                "CHK_ORPHAN_DIRS",
                "HIGH",
                dname,
                "(dir)",
                f"unexpected subdirectory under {results_dir.name}/ not in CANONICAL_DIRS or AUX_DIRS",
                {"unexpected_subdir": True},
            )

        kind = "canonical" if is_canonical else ("auxiliary" if is_aux else "unexpected")
        sweep_name = CANONICAL_DIRS[dname][0] if is_canonical else None
        hw_suf = _hw_suffix(dname)

        rj_path = subdir / "results.jsonl"
        superseded_path = subdir / "results_superseded.jsonl"
        extra_files = []
        if superseded_path.exists():
            extra_files.append("results_superseded.jsonl")
            add_finding(
                "CHK_ORPHAN_DIRS",
                "MEDIUM",
                dname,
                "results_superseded.jsonl",
                "superseded JSONL artifact still present in active results directory",
                {"file": str(superseded_path)},
            )

        rows = []
        parse_errors = 0
        comm_files = []
        if dname == "comm":
            for cdir in sorted([c for c in subdir.iterdir() if c.is_dir() and c.name != "env"], key=lambda p: p.name):
                add_finding(
                    "CHK_ORPHAN_DIRS",
                    "HIGH",
                    dname,
                    cdir.name,
                    "unexpected subdirectory in comm/",
                    {"unexpected_subdir": str(cdir)},
                )
            for fpath in sorted([p for p in subdir.iterdir() if p.is_file()], key=lambda p: p.name):
                if fpath.suffix != ".json":
                    extra_files.append(fpath.name)
                    add_finding(
                        "CHK_ORPHAN_DIRS",
                        "MEDIUM",
                        dname,
                        fpath.name,
                        f"unexpected non-.json file in comm/: {fpath.name}",
                        {"file": str(fpath)},
                    )
            comm_jsons = sorted(subdir.glob("*.json"))
            if not comm_jsons:
                add_finding(
                    "CHK_ORPHAN_DIRS",
                    "MEDIUM",
                    dname,
                    "(dir)",
                    "no .json files found in comm/",
                    {"missing_comm_json": True},
                )
            for jp in comm_jsons:
                comm_files.append(jp.name)
                try:
                    cobj = json.loads(jp.read_text())
                except (OSError, json.JSONDecodeError) as exc:
                    add_finding(
                        "CHK_JSONL_SCHEMA",
                        "CRITICAL",
                        dname,
                        jp.name,
                        f"invalid JSON in comm file {jp.name}: {exc}",
                        {"file": str(jp)},
                    )
                    continue
                if (
                    not isinstance(cobj, dict)
                    or not ({"world", "gpn", "nodes", "rows", "alpha_beta"} <= set(cobj.keys()))
                    or not isinstance(cobj.get("rows"), list)
                    or len(cobj["rows"]) == 0
                    or not isinstance(cobj.get("alpha_beta"), dict)
                ):
                    add_finding(
                        "CHK_JSONL_SCHEMA",
                        "CRITICAL",
                        dname,
                        jp.name,
                        f"invalid comm JSON schema in {jp.name}",
                        {"file": str(jp), "keys": sorted(cobj.keys()) if isinstance(cobj, dict) else None},
                    )
        else:
            if not rj_path.exists():
                add_finding(
                    "CHK_ORPHAN_DIRS",
                    "MEDIUM",
                    dname,
                    "(dir)",
                    "missing results.jsonl in results subdirectory",
                    {"missing_results_jsonl": True},
                )
            else:
                lines = rj_path.read_text(errors="replace").splitlines()
                for lineno, raw_line in enumerate(lines, 1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError as exc:
                        parse_errors += 1
                        add_finding(
                            "CHK_JSONL_SCHEMA",
                            "CRITICAL",
                            dname,
                            f"line:{lineno}",
                            f"invalid JSON in results.jsonl: {exc}",
                            {"line": lineno},
                        )
                        continue
                    if not isinstance(obj, dict):
                        parse_errors += 1
                        add_finding(
                            "CHK_JSONL_SCHEMA",
                            "CRITICAL",
                            dname,
                            f"line:{lineno}",
                            "JSONL line is not a JSON object",
                            {"line": lineno},
                        )
                        continue
                    rows.append(obj)

        # Orphan directory check (all subdirs except comm, ignoring env/)
        row_names = {r.get("name") for r in rows if r.get("name")}
        orphans = []
        if dname != "comm":
            child_dirs = sorted(
                [c.name for c in subdir.iterdir() if c.is_dir() and c.name != "env"]
            )
            for cname in child_dirs:
                if cname not in row_names:
                    orphans.append(cname)
                    add_finding(
                        "CHK_ORPHAN_DIRS",
                        "MEDIUM",
                        dname,
                        cname,
                        "run directory is not referenced by active results.jsonl",
                        {"orphan_dir": str(subdir / cname)},
                    )

        dir_rows[dname] = rows
        status_counts_dir = Counter(r.get("status", "UNKNOWN") for r in rows)
        dir_meta[dname] = {
            "kind": kind,
            "sweep": sweep_name,
            "hw_suffix": hw_suf,
            "rows": len(rows),
            "statuses": dict(sorted(status_counts_dir.items())),
            "orphans": orphans,
            "extra_files": extra_files,
        }
        if dname == "comm":
            dir_meta[dname]["comm_files"] = comm_files

        for r in rows:
            all_rows_records.append((dname, is_canonical, r))

        # CHK_JSONL_SCHEMA on all rows
        seen_keys = set()
        req_keys = BASE_REQUIRED_KEYS | (CANONICAL_EXTRA_KEYS if is_canonical else set())
        for idx, r in enumerate(rows):
            rname = str(r.get("name") or f"row_{idx}")
            dup_key = (r.get("name"), r.get("repeat"))
            if dup_key in seen_keys:
                add_finding(
                    "CHK_JSONL_SCHEMA",
                    "CRITICAL",
                    dname,
                    rname,
                    f"duplicate (name, repeat) entry: {dup_key}",
                    {"repeat": r.get("repeat")},
                )
            seen_keys.add(dup_key)

            missing_keys = sorted(req_keys - set(r.keys()))
            if missing_keys:
                add_finding(
                    "CHK_JSONL_SCHEMA",
                    "CRITICAL",
                    dname,
                    rname,
                    f"missing required JSONL keys: {missing_keys}",
                    {"missing_keys": missing_keys},
                )

            st = r.get("status")
            if st not in VALID_STATUSES:
                add_finding(
                    "CHK_JSONL_SCHEMA",
                    "CRITICAL",
                    dname,
                    rname,
                    f"invalid status {st!r}",
                    {"status": st},
                )

            spec_path = subdir / rname / "spec.json"
            if not spec_path.exists():
                add_finding(
                    "CHK_JSONL_SCHEMA",
                    "CRITICAL",
                    dname,
                    rname,
                    "missing spec.json in run directory",
                    {"spec_path": str(spec_path)},
                )
            else:
                try:
                    spec_obj = json.loads(spec_path.read_text())
                    mismatches = {}
                    for k, v in spec_obj.items():
                        if k in r and r[k] != v:
                            mismatches[k] = {"spec": v, "row": r[k]}
                    if mismatches:
                        add_finding(
                            "CHK_JSONL_SCHEMA",
                            "CRITICAL",
                            dname,
                            rname,
                            f"spec.json fields disagree with results.jsonl: {sorted(mismatches)}",
                            {"mismatches": mismatches},
                        )
                except (OSError, json.JSONDecodeError) as exc:
                    add_finding(
                        "CHK_JSONL_SCHEMA",
                        "CRITICAL",
                        dname,
                        rname,
                        f"failed to parse spec.json: {exc}",
                        {"spec_path": str(spec_path)},
                    )

        # CHK_SWEEP_GRID on canonical dirs
        if is_canonical:
            expected_names = set(_expected_grid_names(dname))
            missing_runs = sorted(expected_names - row_names)
            extra_runs = sorted(row_names - expected_names)
            if missing_runs or extra_runs:
                if (
                    dname == "p4s_n2_80gb"
                    and missing_runs == ["p4s_tp_2x4"]
                    and extra_runs == ["p4s_tp_2x4_r0", "p4s_tp_2x4_r1", "p4s_tp_2x4_r2"]
                ):
                    dir_meta[dname]["grid_override"] = "p4s_tp_2x4->r0..r2"
                else:
                    add_finding(
                        "CHK_SWEEP_GRID",
                        "CRITICAL",
                        dname,
                        ",".join(missing_runs or extra_runs),
                        f"sweep grid mismatch (missing={len(missing_runs)}, extra={len(extra_runs)})",
                        {"missing": missing_runs, "extra": extra_runs},
                    )

    # CHK_SW_STACK across all loaded rows + env/torchtitan_commit.txt
    sw_signatures = set()
    for dname, is_canonical, r in all_rows_records:
        if not is_canonical and not args.include_aux:
            continue
        rname = str(r.get("name") or "")
        sw = r.get("sw")
        if not isinstance(sw, dict) or not all(sw.get(k) for k in ("torch", "cuda", "nccl", "torchtitan")):
            add_finding(
                "CHK_SW_STACK",
                "HIGH",
                dname,
                rname,
                "incomplete or missing sw stack dictionary",
                {"sw": sw},
            )
            continue
        sig = (sw["torch"], sw["cuda"], sw["nccl"], sw["torchtitan"])
        sw_signatures.add(sig)

        commit_file = results_dir / dname / "env" / "torchtitan_commit.txt"
        if commit_file.exists():
            commit_txt = commit_file.read_text().strip()
            if commit_txt and commit_txt != sw["torchtitan"]:
                add_finding(
                    "CHK_SW_STACK",
                    "HIGH",
                    dname,
                    rname,
                    f"env/torchtitan_commit.txt ({commit_txt}) != row sw.torchtitan ({sw['torchtitan']})",
                    {"env_commit": commit_txt, "row_commit": sw["torchtitan"]},
                )

    if len(sw_signatures) > 1:
        add_finding(
            "CHK_SW_STACK",
            "HIGH",
            "(all)",
            "(all)",
            f"multiple software stacks detected across audited runs ({len(sw_signatures)} distinct)",
            {"stacks": [list(s) for s in sorted(sw_signatures)]},
        )

    # Remaining per-run & per-group checks
    audited_rows = [
        (dname, is_canonical, r)
        for dname, is_canonical, r in all_rows_records
        if is_canonical or args.include_aux
    ]

    transport_groups = defaultdict(list)
    repeat_groups = defaultdict(list)
    loss_groups = defaultdict(list)

    for dname, is_canonical, r in audited_rows:
        rname = str(r.get("name") or "")
        run_dir = results_dir / dname / rname
        st = r.get("status")
        world = int(r.get("world") or 0)
        nodes = int(r.get("nodes") or 1)
        tp = int(r.get("tp") or 1)
        pp = int(r.get("pp") or 1)
        steps = int(r.get("steps") or 0)

        # CHK_UNEXPECTED_FAILURES
        if st in {"ERROR", "TIMEOUT", "NO_METRICS", "BAD_NET"}:
            add_finding(
                "CHK_UNEXPECTED_FAILURES",
                "CRITICAL",
                dname,
                rname,
                f"unexpected failure status {st} (rc={r.get('rc')}, timed_out={r.get('timed_out')})",
                {"status": st, "rc": r.get("rc"), "timed_out": r.get("timed_out")},
            )

        # CHK_CUDAGRAPH_FIDELITY
        cg_spec = bool(r.get("cudagraph"))
        cg_obs = bool(r.get("cuda_graph"))
        if st == "OK" and cg_spec != cg_obs:
            add_finding(
                "CHK_CUDAGRAPH_FIDELITY",
                "CRITICAL",
                dname,
                rname,
                f"spec cudagraph={cg_spec} but rank logs observed cuda_graph={cg_obs}",
                {"cudagraph": cg_spec, "cuda_graph": cg_obs},
            )
        elif st != "OK" and (not cg_spec) and cg_obs:
            add_finding(
                "CHK_CUDAGRAPH_FIDELITY",
                "CRITICAL",
                dname,
                rname,
                f"spec cudagraph=False but rank logs observed cuda_graph=True on {st} run",
                {"cudagraph": cg_spec, "cuda_graph": cg_obs, "status": st},
            )

        # CHK_HW_PURITY
        mem_files = sorted(run_dir.glob("mem_rank*.json")) + sorted((run_dir / "titan_out").glob("mem_rank*.json"))
        mems = []
        mem_parse_errs = 0
        for mp in mem_files:
            try:
                mems.append(json.loads(mp.read_text()))
            except (OSError, json.JSONDecodeError) as exc:
                mem_parse_errs += 1
                add_finding(
                    "CHK_HW_PURITY",
                    "CRITICAL",
                    dname,
                    rname,
                    f"corrupt mem_rank json {mp.name}: {exc}",
                    {"file": str(mp)},
                )
        if st == "OK" and (len(mems) + mem_parse_errs) != world:
            add_finding(
                "CHK_HW_PURITY",
                "CRITICAL",
                dname,
                rname,
                f"OK run has {len(mems)} mem_rank*.json files, expected world={world}",
                {"mem_count": len(mems), "world": world},
            )
        if st == "OOM" and len(mems) < 1:
            add_finding(
                "CHK_HW_PURITY",
                "CRITICAL",
                dname,
                rname,
                "OOM run has 0 mem_rank*.json files",
                {"mem_count": 0},
            )
        if mems:
            devs = sorted({m.get("device_name") for m in mems if isinstance(m, dict) and m.get("device_name")})
            if len(devs) != 1 or any(not isinstance(m, dict) or not m.get("device_name") for m in mems):
                add_finding(
                    "CHK_HW_PURITY",
                    "CRITICAL",
                    dname,
                    rname,
                    f"mixed or missing device_name across ranks: {devs}",
                    {"kind": "mixed_devices", "devices": devs},
                )
            else:
                dev = devs[0]
                hw_suf = _hw_suffix(dname)
                if hw_suf == "40gb" and "40GB" not in dev:
                    add_finding(
                        "CHK_HW_PURITY",
                        "CRITICAL",
                        dname,
                        rname,
                        f"40gb directory has non-40GB device: {dev}",
                        {"device": dev, "expected_suffix": hw_suf},
                    )
                elif hw_suf == "80gb" and "80GB" not in dev:
                    add_finding(
                        "CHK_HW_PURITY",
                        "CRITICAL",
                        dname,
                        rname,
                        f"80gb directory has non-80GB device: {dev}",
                        {"device": dev, "expected_suffix": hw_suf},
                    )

        # CHK_TRANSPORT (multi-node OK rows)
        if st == "OK" and nodes > 1:
            nccl_net = r.get("nccl_net")
            sock_seen = r.get("nccl_socket_seen")
            if nccl_net != ["AWS Libfabric"] or sock_seen is not False:
                add_finding(
                    "CHK_TRANSPORT",
                    "HIGH",
                    dname,
                    rname,
                    f"invalid multi-node NCCL transport: nccl_net={nccl_net}, nccl_socket_seen={sock_seen}",
                    {"kind": "bad_net", "nccl_net": nccl_net, "nccl_socket_seen": sock_seen},
                )
            nccl_env = ((r.get("step_env") or {}).get("nccl_env") or {})
            t_tuple = (
                nccl_env.get("NCCL_NET_GDR_READ"),
                nccl_env.get("NCCL_NET_GDR_LEVEL"),
                nccl_env.get("NCCL_CROSS_NIC"),
            )
            gkey = f"{r.get('strategy')}|has_tp_pp={tp > 1 or pp > 1}|{r.get('topo')}"
            transport_groups[(dname, gkey)].append((rname, t_tuple))

        # CHK_REPEAT_CONSISTENCY (canonical repeat groups)
        if is_canonical:
            m_rep = re.match(r"^(.*)_r\d+$", rname)
            if m_rep:
                repeat_groups[(dname, m_rep.group(1))].append(r)

        # CHK_OOM_TELEMETRY
        if st == "OOM":
            tot_mem = r.get("total_memory_gib")
            mf = float(r.get("mem_fraction") or 0.0)
            peak_res = r.get("peak_reserved_gib_max_rank")
            if tot_mem is None or peak_res is None:
                add_finding(
                    "CHK_OOM_TELEMETRY",
                    "HIGH",
                    dname,
                    rname,
                    "OOM row missing total_memory_gib or peak_reserved_gib_max_rank",
                    {"total_memory_gib": tot_mem, "peak_reserved_gib_max_rank": peak_res},
                )
            else:
                eff_cap = float(tot_mem) * mf if mf > 0 else float(tot_mem)
                if float(peak_res) < args.oom_ratio * eff_cap:
                    add_finding(
                        "CHK_OOM_TELEMETRY",
                        "HIGH",
                        dname,
                        rname,
                        f"OOM peak_reserved ({peak_res:.2f} GiB) < {args.oom_ratio:.2f} * eff_cap ({eff_cap:.2f} GiB)",
                        {"peak_reserved_gib": peak_res, "eff_mem_cap_gib": eff_cap, "ratio": args.oom_ratio},
                    )

        # CHK_METRICS_AND_TRACES
        if st == "OK":
            n_ranks_logged = r.get("n_ranks_logged")
            if n_ranks_logged != world:
                add_finding(
                    "CHK_METRICS_AND_TRACES",
                    "HIGH",
                    dname,
                    rname,
                    f"n_ranks_logged={n_ranks_logged} != world={world}",
                    {"n_ranks_logged": n_ranks_logged, "world": world},
                )
            expected_warmup = 1 if dname == "oom_40gb" else args.warmup
            expected_steady = world * max(0, steps - expected_warmup)
            if r.get("n_steady") != expected_steady:
                add_finding(
                    "CHK_METRICS_AND_TRACES",
                    "HIGH",
                    dname,
                    rname,
                    f"n_steady={r.get('n_steady')} != expected {expected_steady}",
                    {"n_steady": r.get("n_steady"), "expected_steady": expected_steady},
                )
            tps = r.get("tps_per_gpu")
            if tps is None or float(tps) <= 0:
                add_finding(
                    "CHK_METRICS_AND_TRACES",
                    "HIGH",
                    dname,
                    rname,
                    f"invalid tps_per_gpu={tps}",
                    {"tps_per_gpu": tps},
                )
            mfu = r.get("mfu")
            if mfu is None or not (0.0 < float(mfu) <= 95.0):
                add_finding(
                    "CHK_METRICS_AND_TRACES",
                    "HIGH",
                    dname,
                    rname,
                    f"invalid mfu={mfu} (expected 0 < mfu <= 95)",
                    {"mfu": mfu},
                )
            lc = r.get("loss_curve")
            if (
                not isinstance(lc, list)
                or len(lc) != steps
                or any((not isinstance(x, (int, float)) or math.isnan(x) or math.isinf(x)) for x in lc)
            ):
                add_finding(
                    "CHK_METRICS_AND_TRACES",
                    "HIGH",
                    dname,
                    rname,
                    f"invalid loss_curve (len={len(lc) if isinstance(lc, list) else None}, steps={steps})",
                    {"steps": steps},
                )
            fl = r.get("final_loss")
            if fl is None or not isinstance(fl, (int, float)) or math.isnan(fl) or math.isinf(fl):
                add_finding(
                    "CHK_METRICS_AND_TRACES",
                    "HIGH",
                    dname,
                    rname,
                    f"invalid final_loss={fl}",
                    {"final_loss": fl},
                )
            else:
                lkey = (r.get("seq_len"), r.get("tokens_per_step"), steps)
                loss_groups[lkey].append((dname, rname, float(fl)))

            # Traces check when profile=True
            if r.get("profile") is True:
                pf = int(r.get("profile_freq") or 20)
                trace_dir = run_dir / "titan_out" / "profiling" / "traces" / f"iteration_{pf}"
                for rank_i in range(world):
                    tp_path = trace_dir / f"rank{rank_i}_trace.json.gz"
                    if not tp_path.exists():
                        add_finding(
                            "CHK_METRICS_AND_TRACES",
                            "HIGH",
                            dname,
                            rname,
                            f"missing profiler trace {tp_path.name}",
                            {"trace": str(tp_path)},
                        )
                        continue
                    sz = tp_path.stat().st_size
                    if sz <= 100:
                        add_finding(
                            "CHK_METRICS_AND_TRACES",
                            "HIGH",
                            dname,
                            rname,
                            f"truncated profiler trace {tp_path.name} ({sz} bytes)",
                            {"trace": str(tp_path), "size": sz},
                        )
                        continue
                    with tp_path.open("rb") as fh:
                        magic = fh.read(2)
                    if magic != b"\x1f\x8b":
                        add_finding(
                            "CHK_METRICS_AND_TRACES",
                            "HIGH",
                            dname,
                            rname,
                            f"profiler trace {tp_path.name} lacks gzip magic header",
                            {"trace": str(tp_path)},
                        )
                        continue
                    if args.verify_traces:
                        try:
                            with gzip.open(tp_path, "rt") as gz:
                                data = json.load(gz)
                            evs = data.get("traceEvents") if isinstance(data, dict) else None
                            if not isinstance(evs, list) or len(evs) == 0:
                                add_finding(
                                    "CHK_METRICS_AND_TRACES",
                                    "HIGH",
                                    dname,
                                    rname,
                                    f"profiler trace {tp_path.name} has empty/missing traceEvents",
                                    {"trace": str(tp_path)},
                                )
                        except (OSError, json.JSONDecodeError) as exc:
                            add_finding(
                                "CHK_METRICS_AND_TRACES",
                                "HIGH",
                                dname,
                                rname,
                                f"profiler trace {tp_path.name} failed gzip/JSON verification: {exc}",
                                {"trace": str(tp_path)},
                            )

    # Evaluate grouped checks: CHK_TRANSPORT
    for (dname, gkey), entries in sorted(transport_groups.items()):
        distinct = sorted({t for _, t in entries}, key=lambda x: [str(v) for v in x])
        if len(distinct) > 1:
            add_finding(
                "CHK_TRANSPORT",
                "HIGH",
                dname,
                gkey,
                f"mixed NCCL transport tuples across {len(entries)} runs: {distinct}",
                {
                    "kind": "mixed_transport",
                    "tuples": [list(t) for t in distinct],
                    "runs": {rn: list(t) for rn, t in entries},
                },
            )

    # Evaluate grouped checks: CHK_REPEAT_CONSISTENCY
    for (dname, base_name), grp in sorted(repeat_groups.items()):
        if len(grp) < 2:
            continue
        statuses = sorted({str(r.get("status")) for r in grp})
        if len(statuses) > 1:
            add_finding(
                "CHK_REPEAT_CONSISTENCY",
                "HIGH",
                dname,
                base_name,
                f"mixed statuses across {len(grp)} repeats: {statuses}",
                {"kind": "mixed_status", "statuses": statuses},
            )
        ok_tps = [float(r["tps_per_gpu"]) for r in grp if r.get("status") == "OK" and r.get("tps_per_gpu") is not None]
        if len(ok_tps) >= 2:
            mean_tps = statistics.mean(ok_tps)
            if mean_tps > 0:
                cv_pct = 100.0 * statistics.stdev(ok_tps) / mean_tps
                if cv_pct > args.cv_threshold:
                    add_finding(
                        "CHK_REPEAT_CONSISTENCY",
                        "HIGH",
                        dname,
                        base_name,
                        f"repeat throughput CV={cv_pct:.2f}% exceeds threshold {args.cv_threshold:.2f}%",
                        {"kind": "high_cv", "cv_pct": round(cv_pct, 4), "tps": ok_tps},
                    )

    # Evaluate grouped checks: loss outliers
    for lkey, entries in sorted(loss_groups.items()):
        if len(entries) < 2:
            continue
        med_loss = statistics.median(fl for _, _, fl in entries)
        for dname, rname, fl in entries:
            diff = abs(fl - med_loss)
            if diff > args.loss_tol:
                add_finding(
                    "CHK_METRICS_AND_TRACES",
                    "HIGH",
                    dname,
                    rname,
                    f"final_loss={fl:.4f} deviates by {diff:.4f} (> {args.loss_tol}) from group median {med_loss:.4f}",
                    {"final_loss": fl, "group_median": med_loss, "group_key": list(lkey)},
                )

    # Build summary dynamically
    status_totals = Counter()
    canonical_rows_count = 0
    aux_rows_count = 0
    for dname, rows in dir_rows.items():
        for r in rows:
            status_totals[r.get("status", "UNKNOWN")] += 1
        if dname in CANONICAL_DIRS:
            canonical_rows_count += len(rows)
        elif dname in AUX_DIRS:
            aux_rows_count += len(rows)

    failed_check_ids = {f["check_id"] for f in findings if f["status"] == "FAIL"}
    fail_count = sum(1 for f in findings if f["status"] == "FAIL")
    known_count = sum(1 for f in findings if f["status"] == "KNOWN")

    return {
        "schema_version": "1.0",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "results_dir": str(results_dir),
        "mode": {
            "strict": not args.allow_known,
            "allow_known": bool(args.allow_known),
            "include_aux": bool(args.include_aux),
            "verify_traces": bool(args.verify_traces),
        },
        "summary": {
            "total_subdirs": len(subdirs),
            "canonical_dirs": sum(1 for d in dir_meta.values() if d["kind"] == "canonical"),
            "aux_dirs": sum(1 for d in dir_meta.values() if d["kind"] == "auxiliary"),
            "total_rows": canonical_rows_count + aux_rows_count + sum(
                len(dir_rows[d]) for d in dir_rows if d not in CANONICAL_DIRS and d not in AUX_DIRS
            ),
            "canonical_rows": canonical_rows_count,
            "aux_rows": aux_rows_count,
            "status_counts": dict(sorted(status_totals.items())),
            "checks_passed": len(ALL_CHECKS) - len(failed_check_ids),
            "checks_failed": len(failed_check_ids),
            "fail_count": fail_count,
            "known_count": known_count,
            "pass": fail_count == 0,
        },
        "directories": dir_meta,
        "findings": findings,
    }


def _print_human(report: dict) -> None:
    s = report["summary"]
    m = report["mode"]
    print(
        f"Results Audit ({report['results_dir']}) | "
        f"mode={'ALLOW-KNOWN' if m['allow_known'] else 'STRICT'} "
        f"include_aux={m['include_aux']} verify_traces={m['verify_traces']}"
    )
    print(
        f"Inventory: {s['total_subdirs']} subdirs ({s['canonical_dirs']} canonical, {s['aux_dirs']} aux), "
        f"{s['total_rows']} rows ({s['canonical_rows']} canonical, {s['aux_rows']} aux) | "
        f"statuses={s['status_counts']}"
    )
    print(
        f"Checks: {s['checks_passed']}/{len(ALL_CHECKS)} passed, "
        f"{s['checks_failed']} failed | "
        f"findings: FAIL={s['fail_count']}, KNOWN={s['known_count']} | "
        f"OVERALL={'PASS' if s['pass'] else 'FAIL'}"
    )

    by_check = defaultdict(list)
    for f in report["findings"]:
        by_check[f["check_id"]].append(f)

    print("\nCheck Breakdown:")
    for cid in ALL_CHECKS:
        items = by_check[cid]
        nf = sum(1 for x in items if x["status"] == "FAIL")
        nk = sum(1 for x in items if x["status"] == "KNOWN")
        state = "PASS" if nf == 0 and nk == 0 else (f"KNOWN({nk})" if nf == 0 else f"FAIL({nf})" + (f", KNOWN({nk})" if nk else ""))
        print(f"  {cid:26} {state}")

    fails = [f for f in report["findings"] if f["status"] == "FAIL"]
    if fails:
        print(f"\nActive FAIL Findings ({len(fails)}):")
        for f in fails[:50]:
            print(f"  [{f['severity']}] {f['check_id']} {f['dir']}/{f['run']}: {f['message']}")
        if len(fails) > 50:
            print(f"  ... ({len(fails) - 50} more FAIL findings omitted; use --json or --json-out)")

    knowns = [f for f in report["findings"] if f["status"] == "KNOWN"]
    if knowns:
        print(f"\nAllowlisted KNOWN Findings ({len(knowns)}):")
        by_ck = Counter((f["check_id"], f["dir"]) for f in knowns)
        for (cid, dname), cnt in sorted(by_ck.items()):
            print(f"  {cid:26} {dname:24} ({cnt})")


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", default="results", help="Root results directory (default: results)")
    ap.add_argument("--only", default="", help="Substring filter on subdir names")
    ap.add_argument("--include-aux", action="store_true",
                    help="Apply strict checks to auxiliary dirs too (still exempts aux from canonical sweep grid rules)")
    ap.add_argument("--allow-known", action="store_true",
                    help="Downgrade currently tracked pre-remediation anomalies from FAIL to KNOWN")
    ap.add_argument("--verify-traces", action="store_true",
                    help="Full gzip+JSON parse of every rank*_trace.json.gz")
    ap.add_argument("--warmup", type=int, default=5, help="Expected warmup steps for canonical n_steady check (default: 5)")
    ap.add_argument("--cv-threshold", type=float, default=3.0, help="Repeat CV %% threshold (default: 3.0)")
    ap.add_argument("--oom-ratio", type=float, default=0.7, help="Min peak_reserved / eff_mem_cap ratio for OOM rows (default: 0.7)")
    ap.add_argument("--loss-tol", type=float, default=0.5, help="Max |final_loss - group_median| before flagging outlier (default: 0.5)")
    ap.add_argument("--json", action="store_true", help="Print full JSON audit report to stdout")
    ap.add_argument("--json-out", default="", help="Write full JSON audit report to PATH")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    rdir = Path(args.results_dir)
    if not rdir.exists() or not rdir.is_dir():
        print(f"ERROR: --results-dir does not exist or is not a directory: {rdir}", file=sys.stderr)
        return 2
    if args.warmup < 0 or args.cv_threshold <= 0 or not (0.0 <= args.oom_ratio <= 1.0) or args.loss_tol <= 0:
        print("ERROR: invalid numeric threshold argument", file=sys.stderr)
        return 2

    report = run_audit(args)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_human(report)

    return 0 if report["summary"]["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
