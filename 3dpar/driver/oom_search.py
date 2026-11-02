#!/usr/bin/env python
"""Binary-search the largest seq_len (multiple of `step`) that trains without OOM, per strategy.

  python driver/oom_search.py --strategy fsdp --nodes 1 --gpn 4 --mbs 1 --lo 4096 --hi 131072 --out results/oom
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from run_sweep import run_one       # noqa: E402
from sweeps import mk                # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--strategy", required=True)
ap.add_argument("--nodes", type=int, default=1); ap.add_argument("--gpn", type=int, default=4)
ap.add_argument("--mbs", type=int, default=1); ap.add_argument("--remat", default="selective")
ap.add_argument("--mem-fraction", type=float, default=0.0)
ap.add_argument("--lo", type=int, default=2048); ap.add_argument("--hi", type=int, default=131072)
ap.add_argument("--step", type=int, default=1024)
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

def ok(seq):
    spec = mk(f"oom_{a.strategy}_{a.remat}_b{a.mbs}_s{seq}", a.strategy, a.nodes, a.gpn, seq_len=seq,
              mbs=a.mbs, remat=a.remat, mem_fraction=a.mem_fraction, steps=8,
              global_tokens=32 * seq)   # same global batch convention as the sweeps
    r = run_one(spec, out, timeout=600, warmup=2)
    with open(out / "results.jsonl", "a") as f:
        f.write(json.dumps(r) + "\n")
    print(seq, r["status"], flush=True)
    return r["status"] == "OK"

lo, hi, best = a.lo // a.step, a.hi // a.step, 0
if not ok(lo * a.step):
    print("even lo OOMs/fails"); sys.exit(1)
best = lo
while lo < hi:                      # invariant: lo OK
    mid = (lo + hi + 1) // 2
    if ok(mid * a.step): lo = best = mid
    else: hi = mid - 1
# OOM is not strictly monotonic (allocator fragmentation), so re-test the boundary.
print(f"MAX_SEQ {a.strategy} remat={a.remat} mbs={a.mbs}: {best * a.step}")
if not ok(best * a.step):
    print("  WARNING: boundary re-test: best now fails (non-monotonic OOM)")
if best < a.hi // a.step and ok((best + 1) * a.step):
    print("  WARNING: boundary re-test: best + step also passes (non-monotonic OOM)")
