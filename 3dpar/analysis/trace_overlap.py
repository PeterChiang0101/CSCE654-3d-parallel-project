#!/usr/bin/env python
"""Compute compute-vs-communication overlap from PyTorch-profiler Chrome traces AND Nsight Systems traces.

  # PyTorch profiler Chrome traces:
  python analysis/trace_overlap.py results/p6_40gb/*/titan_out/profiling/traces/iteration_*/rank*_trace.json.gz
  # Nsight Systems SQLite or .nsys-rep files:
  python analysis/trace_overlap.py results/p6_40gb/*/nsys_rank*.sqlite results/p6_40gb/*/nsys_rank*.nsys-rep

Per GPU (rank) over the captured window:
  compute_busy      = union of non-NCCL GPU kernels
  comm_total        = union of NCCL kernels (collective vs p2p split)
  exposed_comm      = comm time NOT covered by compute  (= what actually blocks progress)
  overlap_ratio     = 1 - exposed_comm / comm_total
  idle              = window - union(all kernels)       (kernel-free GPU gaps; near 0 in PP because NCCL SendRecv spin-wait kernels fill the bubble)
  non_compute_frac  = 1 - compute_busy / window         (captures PP bubble + P2P spin-wait + exposed comm)
Writes per-rank and per-run CSVs next to the stdout summary (--csv), plus a PP bubble
validation summary when PP traces are present.
"""
import argparse, gzip, json, re, shutil, sqlite3, subprocess, sys
from pathlib import Path
import pandas as pd

KERNEL_CATS = {"kernel", "Kernel", "gpu_user_annotation_kernel"}  # kineto 'kernel' category
MEMCPY_CATS = {"gpu_memcpy", "memcpy", "gpu_memcpy_d2d"}
RUNTIME_CATS = {"cuda_runtime", "cuda_driver", "Runtime", "Driver"}
P2P_PAT = re.compile(r"SendRecv|Send|Recv", re.I)


def merge(iv):
    iv = sorted(iv); out = []
    for s, e in iv:
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return out


def total(iv):
    return sum(e - s for s, e in iv)


def intersect(a, b):  # both merged & sorted
    i = j = 0; tot = 0.0
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if e > s: tot += e - s
        if a[i][1] < b[j][1]: i += 1
        else: j += 1
    return tot


def _find_spec(path: Path) -> dict:
    """Locate spec.json in a parent run directory if present."""
    for p in [path.parent, *path.parents]:
        sf = p / "spec.json"
        if sf.exists():
            try:
                return json.loads(sf.read_text())
            except Exception:
                return {}
        if p.name == "results":
            break
    return {}


def _infer_run_and_rank(path: Path, spec: dict):
    s = str(path)
    run = spec.get("name")
    if not run:
        m = re.search(r"/([^/]+)/titan_out/", s) or re.search(r"/([^/]+)/nsys_rank\d+", s)
        run = m.group(1) if m else path.parent.name
    m_rank = re.search(r"rank(\d+)_trace", s) or re.search(r"nsys_rank(\d+)", s) or re.search(r"rank(\d+)", path.name)
    rank = int(m_rank.group(1)) if m_rank else None
    return run, rank


def _summarize_intervals(comp, coll, p2p, d2d, path: Path, source: str,
                         cpu_window_us=None, n_steps: int = 1,
                         d2d_as_p2p: bool = False):
    p2p_eff = p2p + (d2d if d2d_as_p2p else [])
    C, K, P, D = merge(comp), merge(coll), merge(p2p_eff), merge(d2d)
    allc = merge(comp + coll + p2p_eff)
    if not allc:
        return None
    comm = merge(coll + p2p_eff)
    gpu_span_us = allc[-1][1] - allc[0][0]
    # Use the larger of GPU kernel span and CPU step duration so leading/trailing
    # pipeline bubbles (GPU idle while waiting on upstream/downstream stage) are not clipped.
    window = max(gpu_span_us, cpu_window_us or 0.0)
    if window <= 0:
        return None
    comm_t = total(comm)
    exposed = comm_t - intersect(comm, C)
    spec = _find_spec(path)
    run, rank = _infer_run_and_rank(path, spec)
    pp = int(spec.get("pp", 1) or 1)
    m = int(spec.get("pp_microbatches", 1) or 1)
    theo_bubble = ((pp - 1) / (m + pp - 1)) if pp > 1 and (m + pp - 1) > 0 else None
    idle_frac = max(0.0, 1.0 - total(allc) / window)
    scale = float(max(1, n_steps))
    return dict(
        file=str(path),
        run=run,
        rank=rank,
        profiler="nsight" if path.suffix in {".sqlite", ".nsys-rep"} else "kineto",
        window_source=source,
        n_steps=n_steps,
        window_ms=(window / 1e3) / scale,
        gpu_span_ms=(gpu_span_us / 1e3) / scale,
        compute_busy_ms=(total(C) / 1e3) / scale,
        comm_total_ms=(comm_t / 1e3) / scale,
        coll_ms=(total(K) / 1e3) / scale,
        p2p_ms=(total(P) / 1e3) / scale,
        d2d_memcpy_ms=(total(D) / 1e3) / scale,
        exposed_comm_ms=(exposed / 1e3) / scale,
        overlap_ratio=(1.0 - exposed / comm_t) if comm_t > 0 else None,
        exposed_frac_of_window=exposed / window,
        idle_frac=idle_frac,
        compute_frac=total(C) / window,
        non_compute_frac=1.0 - (total(C) / window),
        pp=pp,
        pp_microbatches=m if pp > 1 else 1,
        theoretical_bubble_frac=theo_bubble,
        bubble_error=(idle_frac - theo_bubble) if theo_bubble is not None else None,
    )


def analyze_chrome(path: Path, d2d_as_p2p: bool = False):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        ev = json.load(f).get("traceEvents", [])

    # Find ProfilerStep# intervals on CPU. Because GPU kernels execute asynchronously
    # after their CPU launch, slicing GPU kernels directly by CPU timestamps [start, end]
    # includes tail kernels from step k-1 and cuts off the tail of step k (M6).
    # Instead:
    #   1. Average over all steady-state active steps (skipping the first step in a
    #      multi-step trace if >=2 steps exist, to avoid profiler warmup overhead).
    #   2. Map CPU launches inside those steps to GPU kernels via Kineto's `correlation`
    #      ID, falling back to timestamp slicing only if correlation IDs are absent.
    def _step_num(name: str) -> int:
        m = re.match(r"ProfilerStep#(\d+)", name)
        return int(m.group(1)) if m else 0

    raw_steps = [
        e for e in ev
        if e.get("ph") == "X" and e.get("dur", 0) > 0
        and str(e.get("name", "")).startswith("ProfilerStep#")
    ]
    ua_steps = [e for e in raw_steps if e.get("cat") == "user_annotation"]
    cand_steps = ua_steps if ua_steps else raw_steps
    by_name = {}
    for e in cand_steps:
        name = str(e.get("name", ""))
        ts0 = float(e["ts"])
        ts1 = ts0 + float(e["dur"])
        if name not in by_name:
            by_name[name] = [ts0, ts1]
        else:
            by_name[name][0] = min(by_name[name][0], ts0)
            by_name[name][1] = max(by_name[name][1], ts1)
    step_evs = sorted(
        ({"name": name, "ts": span[0], "dur": span[1] - span[0]} for name, span in by_name.items()),
        key=lambda e: (_step_num(e["name"]), e["ts"]),
    )
    source = "whole_trace"
    cpu_window_us = None
    n_steps = 1
    selected_evs = ev

    if step_evs:
        steady_steps = step_evs[1:] if len(step_evs) >= 2 else step_evs
        n_steps = len(steady_steps)
        cpu_start = steady_steps[0]["ts"]
        cpu_end = steady_steps[-1]["ts"] + steady_steps[-1]["dur"]
        cpu_window_us = total(merge([[s["ts"], s["ts"] + s["dur"]] for s in steady_steps]))

        # Collect correlation IDs launched on CPU during steady_steps
        corrs = set()
        for e in ev:
            if e.get("ph") != "X" or e.get("cat") not in RUNTIME_CATS:
                continue
            ts = e.get("ts", 0)
            if any(s["ts"] <= ts <= s["ts"] + s["dur"] for s in steady_steps):
                c = (e.get("args") or {}).get("correlation")
                if c is not None:
                    corrs.add(c)

        if corrs:
            corr_slice = [
                e for e in ev
                if e.get("ph") == "X"
                and (e.get("cat") in KERNEL_CATS or e.get("cat") in MEMCPY_CATS)
                and (e.get("args") or {}).get("correlation") in corrs
            ]
            if any(e.get("cat") in KERNEL_CATS for e in corr_slice):
                selected_evs = corr_slice
                source = f"correlated_steps({n_steps})"

        if source == "whole_trace":
            ts_slice = [e for e in ev if cpu_start <= e.get("ts", 0) <= cpu_end]
            if any(e.get("cat") in KERNEL_CATS for e in ts_slice):
                selected_evs = ts_slice
                source = f"cpu_step_window({n_steps})"

    comp, coll, p2p, d2d = [], [], [], []
    for e in selected_evs:
        if e.get("ph") != "X":
            continue
        s, d, n = e.get("ts", 0), e.get("dur", 0), str(e.get("name", ""))
        if d <= 0:
            continue
        cat = e.get("cat")
        if cat not in KERNEL_CATS:
            # Record DtoD memcpy separately (M5): FSDP/tensor ops emit many local DtoD
            # copies (copy_in/out, cat, view materialization) that are NOT inter-rank P2P.
            if cat in MEMCPY_CATS and ("DtoD" in n or "Device to Device" in n):
                d2d.append([s, s + d])
            continue
        if "nccl" in n.lower():
            (p2p if P2P_PAT.search(n) else coll).append([s, s + d])
        else:
            comp.append([s, s + d])

    return _summarize_intervals(
        comp, coll, p2p, d2d, path, source,
        cpu_window_us=cpu_window_us, n_steps=n_steps, d2d_as_p2p=d2d_as_p2p
    )


def analyze_nsys(path: Path, d2d_as_p2p: bool = False):
    """Analyze an Nsight Systems .sqlite export (or auto-export from .nsys-rep)."""
    sqlite_path = path
    if path.suffix == ".nsys-rep":
        sqlite_path = path.with_suffix(".sqlite")
        if not sqlite_path.exists() or sqlite_path.stat().st_mtime < path.stat().st_mtime:
            if not shutil.which("nsys"):
                print(f"WARN: {path} has no .sqlite and `nsys` is not in PATH", file=sys.stderr)
                return None
            r = subprocess.run(
                ["nsys", "export", "--type", "sqlite", "--force-overwrite", "true",
                 "-o", str(sqlite_path), str(path)],
                capture_output=True, text=True,
            )
            if r.returncode != 0 or not sqlite_path.exists():
                print(f"WARN: nsys export failed for {path}: {r.stderr.strip()}", file=sys.stderr)
                return None

    if not sqlite_path.exists():
        return None

    conn = sqlite3.connect(str(sqlite_path))
    cur = conn.cursor()
    tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
        conn.close()
        return None

    # Resolve kernel names via StringIds when present
    if "StringIds" in tables:
        q_kern = """
            SELECT k.start, k.end, COALESCE(s.value, CAST(k.shortName AS TEXT))
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            LEFT JOIN StringIds s ON k.shortName = s.id
            WHERE k.end > k.start
        """
    else:
        q_kern = """
            SELECT start, end, CAST(shortName AS TEXT)
            FROM CUPTI_ACTIVITY_KIND_KERNEL
            WHERE end > start
        """

    comp, coll, p2p, d2d = [], [], [], []
    for s_ns, e_ns, name in cur.execute(q_kern):
        # Convert nanoseconds -> microseconds to match Chrome trace units
        s_us, e_us = s_ns / 1e3, e_ns / 1e3
        n = str(name or "")
        if "nccl" in n.lower():
            (p2p if P2P_PAT.search(n) else coll).append([s_us, e_us])
        else:
            comp.append([s_us, e_us])

    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        # copyKind == 8 is CUPTI_ACTIVITY_MEMCPY_KIND_DTOD
        for s_ns, e_ns, ckind in cur.execute(
            "SELECT start, end, copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE end > start"
        ):
            if ckind == 8:
                d2d.append([s_ns / 1e3, e_ns / 1e3])

    conn.close()
    return _summarize_intervals(
        comp, coll, p2p, d2d, path, "nsys_sqlite",
        cpu_window_us=None, n_steps=1, d2d_as_p2p=d2d_as_p2p
    )


def analyze(path: Path, d2d_as_p2p: bool = False):
    if path.suffix in {".sqlite", ".nsys-rep"}:
        return analyze_nsys(path, d2d_as_p2p=d2d_as_p2p)
    return analyze_chrome(path, d2d_as_p2p=d2d_as_p2p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+", help="Chrome trace (.json/.json.gz) or Nsight (.sqlite/.nsys-rep) files")
    ap.add_argument("--csv", default="trace_overlap.csv")
    ap.add_argument("--d2d-as-p2p", action="store_true",
                    help="Count DtoD memcpy kernels as P2P comm (off by default to avoid counting FSDP local copies)")
    a = ap.parse_args()
    rows = [r for r in (analyze(Path(p), d2d_as_p2p=a.d2d_as_p2p) for p in a.traces) if r]
    if not rows:
        sys.exit("no usable traces")
    df = pd.DataFrame(rows)
    df.to_csv(a.csv, index=False)

    cols = ["window_ms", "compute_frac", "non_compute_frac", "exposed_frac_of_window", "overlap_ratio", "idle_frac"]
    ranked = df.dropna(subset=["rank", "run"]).copy()
    if len(ranked):
        ranked["rank"] = ranked["rank"].astype(int)
        per_rank = ranked.groupby(["run", "profiler", "rank"])[cols].mean().round(3)
        per_rank.to_csv(a.csv.replace(".csv", "_per_rank.csv"))
        print(per_rank.to_string())
    print(df.groupby(["run", "profiler"])[cols].agg(["mean", "min", "max"]).round(3).to_string())

    # PP bubble validation summary (Proposal Gap #2): compare measured idle_frac & non_compute_frac with (p-1)/(m+p-1).
    # Note: NCCL SendRecv spin-wait kernels stay resident on GPU during pipeline bubbles, so kernel-free idle_frac is ~0.01-0.03
    # while non_compute_frac captures the pipeline bubble + P2P spin-wait + exposed comm.
    pp_df = df[df["pp"] > 1].copy()
    if len(pp_df):
        pp_cols = ["pp", "pp_microbatches", "idle_frac", "non_compute_frac", "theoretical_bubble_frac", "bubble_error", "compute_frac"]
        pp_summary = pp_df.groupby(["run", "profiler"])[pp_cols].mean().round(4)
        pp_csv = a.csv.replace(".csv", "_pp_bubble.csv")
        pp_summary.to_csv(pp_csv)
        print("\n=== Pipeline Bubble Validation (kernel-free idle_frac & non_compute_frac [SendRecv spin-wait + bubble] vs theoretical (p-1)/(m+p-1)) ===")
        print(pp_summary.to_string())
