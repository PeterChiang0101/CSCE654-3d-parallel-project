#!/usr/bin/env python
"""Compute compute-vs-communication overlap from TorchTitan/PyTorch-profiler Chrome traces.

  python analysis/trace_overlap.py results/p6/*/titan_out/profiling/traces/iteration_*/rank*_trace.json.gz

Per GPU (rank) over the captured window:
  compute_busy  = union of non-NCCL GPU kernels
  comm_total    = union of NCCL kernels (collective vs p2p split)
  exposed_comm  = comm time NOT covered by compute  (= what actually blocks progress)
  overlap_ratio = 1 - exposed_comm / comm_total
  idle          = window - union(all kernels)       (pipeline bubble proxy for PP)
Writes per-rank and per-run CSVs next to the stdout summary (--csv).
"""
import argparse, gzip, json, re, sys
from pathlib import Path
import pandas as pd

KERNEL_CATS = {"kernel", "Kernel", "gpu_user_annotation_kernel"}  # kineto 'kernel' category
MEMCPY_CATS = {"gpu_memcpy", "memcpy", "gpu_memcpy_d2d"}
COLL = re.compile(r"AllReduce|AllGather|ReduceScatter|Broadcast|Reduce|AllToAll", re.I)


def merge(iv):
    iv = sorted(iv); out = []
    for s, e in iv:
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return out

def total(iv): return sum(e - s for s, e in iv)

def intersect(a, b):  # both merged & sorted
    i = j = 0; tot = 0.0
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if e > s: tot += e - s
        if a[i][1] < b[j][1]: i += 1
        else: j += 1
    return tot


def analyze(path: Path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        ev = json.load(f)["traceEvents"]

    # Use one steady-state iteration when ProfilerStep markers are present;
    # otherwise keep the whole trace (and say so via window_source).
    step_evs = sorted(
        (e for e in ev
         if e.get("ph") == "X" and e.get("dur", 0) > 0
         and str(e.get("name", "")).startswith("ProfilerStep#")),
        key=lambda e: e["ts"],
    )
    source = "whole_trace"
    if step_evs:
        last = step_evs[-1]
        start, end = last["ts"], last["ts"] + last["dur"]
        step_slice = [e for e in ev if start <= e.get("ts", 0) <= end]
        if any(e.get("cat") in KERNEL_CATS for e in step_slice):
            ev = step_slice
            source = "last_profiler_step"

    comp, coll, p2p = [], [], []
    for e in ev:
        if e.get("ph") != "X": continue
        s, d, n = e["ts"], e.get("dur", 0), e.get("name", "")
        if d <= 0: continue
        cat = e.get("cat")
        if cat not in KERNEL_CATS:
            # Some P2P transfers surface as device-to-device memcpy, not nccl*.
            if cat in MEMCPY_CATS and ("DtoD" in n or "Device to Device" in n):
                p2p.append([s, s + d])
            continue
        if "nccl" in n.lower():
            (p2p if re.search(r"SendRecv|Send|Recv", n, re.I) else coll).append([s, s + d])
        else:
            comp.append([s, s + d])

    C, K, P = merge(comp), merge(coll), merge(p2p)
    allc = merge(comp + coll + p2p)
    if not allc:
        return None
    comm = merge(coll + p2p)
    window = allc[-1][1] - allc[0][0]
    comm_t = total(comm)
    exposed = comm_t - intersect(comm, C)
    return dict(file=str(path), window_source=source,
                window_ms=window / 1e3, compute_busy_ms=total(C) / 1e3,
                comm_total_ms=comm_t / 1e3, coll_ms=total(K) / 1e3, p2p_ms=total(P) / 1e3,
                exposed_comm_ms=exposed / 1e3,
                overlap_ratio=(1 - exposed / comm_t) if comm_t else None,
                exposed_frac_of_window=exposed / window, idle_frac=1 - total(allc) / window,
                compute_frac=total(C) / window)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("traces", nargs="+"); ap.add_argument("--csv", default="trace_overlap.csv")
    a = ap.parse_args()
    rows = [r for r in (analyze(Path(p)) for p in a.traces) if r]
    if not rows:
        sys.exit("no usable traces")
    df = pd.DataFrame(rows)
    df["run"] = df["file"].str.extract(r"/([^/]+)/titan_out/")
    df["rank"] = pd.to_numeric(df["file"].str.extract(r"rank(\d+)_trace")[0], errors="coerce")
    df.to_csv(a.csv, index=False)

    cols = ["window_ms", "compute_frac", "exposed_frac_of_window", "overlap_ratio", "idle_frac"]
    ranked = df.dropna(subset=["rank", "run"]).copy()
    if len(ranked):
        ranked["rank"] = ranked["rank"].astype(int)
        per_rank = ranked.groupby(["run", "rank"])[cols].mean().round(3)
        per_rank.to_csv(a.csv.replace(".csv", "_per_rank.csv"))
        print(per_rank.to_string())
    print(df.groupby("run")[cols].agg(["mean", "min", "max"]).round(3).to_string())
