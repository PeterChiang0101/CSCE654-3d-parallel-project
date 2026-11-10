#!/usr/bin/env python
"""Binary-search the largest seq_len (multiple of `step`) that trains without OOM, per strategy.

  python driver/oom_search.py --strategy fsdp --nodes 1 --gpn 4 --mbs 1 --lo 4096 --hi 131072 --out results/oom_40gb

Peak memory depends on the microbatch (and PP schedule), not gradient accumulation,
so `global_tokens=-1` (one microbatch group per step) and `steps=4` keep long-context
probes fast and avoid mistaking a wall-clock timeout for an OOM (H6).
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from run_sweep import auto_timeout, current_sw, run_one, write_result  # noqa: E402
from sweeps import mk                                                   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--strategy", required=True)
ap.add_argument("--nodes", type=int, default=1); ap.add_argument("--gpn", type=int, default=4)
ap.add_argument("--mbs", type=int, default=1); ap.add_argument("--remat", default="selective")
ap.add_argument("--mem-fraction", type=float, default=0.0)
ap.add_argument("--lo", type=int, default=2048); ap.add_argument("--hi", type=int, default=131072)
ap.add_argument("--step", type=int, default=1024)
ap.add_argument("--steps", type=int, default=4, help="steps per probe (> warmup)")
ap.add_argument("--warmup", type=int, default=1, help="warmup steps before steady check")
ap.add_argument("--timeout", type=int, default=600, help="base timeout seconds (work part added automatically)")
ap.add_argument("--min-tps-per-gpu", type=float, default=2500)
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
sw = current_sw()


def probe(seq: int) -> bool:
    """Return True if `seq` fits in memory (OK), False on OOM, and abort on non-OOM errors."""
    spec = mk(f"oom_{a.strategy}_{a.remat}_b{a.mbs}_s{seq}", a.strategy, a.nodes, a.gpn,
              seq_len=seq, mbs=a.mbs, remat=a.remat, mem_fraction=a.mem_fraction,
              steps=a.steps, global_tokens=-1)
    timeout = auto_timeout(spec, a.timeout, a.min_tps_per_gpu)
    for attempt in range(2):
        r = run_one(spec, out, timeout=int(timeout * (1.5 ** attempt)), warmup=a.warmup, sw=sw)
        write_result(out / "results.jsonl", r)
        print(f"seq={seq} status={r['status']} peak_gib={r.get('peak_alloc_gib_max_rank')} "
              f"(attempt {attempt + 1})", flush=True)
        if r["status"] == "OK":
            return True
        if r["status"] == "OOM":
            return False
    sys.exit(f"ABORT oom_search at seq={seq}: non-OOM failure status={r['status']} "
             f"({r.get('failure_reason')}); refusing to bisect on {r['status']}")


lo, hi, best = a.lo // a.step, a.hi // a.step, 0
if not probe(lo * a.step):
    print("even lo OOMs"); sys.exit(1)
best = lo
while lo < hi:                      # invariant: lo OK
    mid = (lo + hi + 1) // 2
    if probe(mid * a.step):
        lo = best = mid
    else:
        hi = mid - 1
# OOM is not strictly monotonic (allocator fragmentation), so re-test the boundary.
print(f"MAX_SEQ {a.strategy} remat={a.remat} mbs={a.mbs}: {best * a.step}")
if not probe(best * a.step):
    print("  WARNING: boundary re-test: best now OOMs (non-monotonic OOM)")
if best < a.hi // a.step and probe((best + 1) * a.step):
    print("  WARNING: boundary re-test: best + step also passes (non-monotonic OOM)")
