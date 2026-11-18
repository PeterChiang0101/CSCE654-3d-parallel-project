"""Refresh the cross-node TP cells fixed by the GDR workarounds.

Scope is next-step 1 only.  FSDP/HSDP are deliberately left alone (their 4x1
failures are a separate, still-open issue).

Two phases, intended to run in one 4-node Slurm allocation:

  probe    Try the candidate workarounds once on the short TP configs and stop
           at the first status=OK.  Rows go to
           results/collective_tests/results.jsonl (same schema as the sweeps).
  refresh  Re-run every selected TP cell (N repeats) with the workaround chosen
           by the probe, writing into the canonical result dirs
           (results/p3_2x2_40gb, results/p3_4x1_40gb, results/p4s_n2_80gb) so
           analysis/aggregate.py picks up the refreshed rows.

Probe rows and refreshed rows are fingerprinted with the software stack, and a
refreshed row is reused only if it is OK, has the same stack and was measured on
the expected GPU class (40 GB for p3, 80 GB for p4s).  A resubmitted job
therefore resumes without mixing hardware generations.  If the chosen
workaround fails during the refresh, the next candidate is tried automatically.
Use --force-probe / --force-refresh to redo rows.

The default --cells is the 40 GB p3 set, so run this on 40 GB nodes (`-C "gpu&hbm40g"`).
Refresh the all-80 GB p4s_tp_2x4 cell in a separate 80 GB allocation (`-C "gpu&hbm80g"`).
Use `-q debug` (`<=30m`) or `salloc -q interactive -t 02:00:00` (`<=2h`); use `-q regular`
only when `debug` and `interactive` cannot finish the job:

  sbatch -A m5421_g -q debug -t 00:30:00 -C "gpu&hbm40g" slurm/rerun_failing.sbatch --probe-only
  salloc -N 4 -C "gpu&hbm40g" -q interactive -t 02:00:00 --gpus-per-node=4 -A m5421_g \
      python driver/rerun_failing.py                              # p3, 40 GB
  salloc -N 2 -C "gpu&hbm80g" -q interactive -t 00:30:00 --gpus-per-node=4 -A m5421_g \
      python driver/rerun_failing.py --cells p4s_tp_2x4 --refresh-only  # p4s, 80 GB

Note: `4x1` DDP/HSDP workarounds are handled directly in `driver/run_sweep.py`
(`multi_node_defaults=True`); re-running `p3_4x1_40gb` / `p6_40gb` via `run_sweep.py`
ensures uniform transport across all repeats.

--dry-run prints the plan.

  python driver/rerun_failing.py --dry-run
  python driver/rerun_failing.py --probe-only
  python driver/rerun_failing.py --skip-probe --refresh-only
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_sweep import (TERMINAL, auto_timeout, current_sw, read_jsonl, run_one,
                       write_result)  # noqa: E402
from sweeps import SWEEPS  # noqa: E402

# Candidate env overrides, tried in order; the first one that reaches OK wins.
# gdr0 (host-side reads) is fast but was flaky for 2x2 TP on 80 GB nodes;
# gdrloc (no cross-node GDR at all) fixed 4x1 TP.  Combo is the last resort.
CANDIDATES = [
    ("gdr0", {"NCCL_NET_GDR_READ": "0"}),
    ("gdrloc", {"NCCL_NET_GDR_LEVEL": "LOC"}),
    ("gdr0_gdrloc", {"NCCL_NET_GDR_READ": "0", "NCCL_NET_GDR_LEVEL": "LOC"}),
]

# cell -> sweep definition, canonical output dir, probe family, repeats, GPU class
CELLS = {
    "p3_tp_2x2_s2048": {"sweep": "phase3_topology", "out": "results/p3_2x2_40gb",
                        "family": "p3_tp_2x2_s2048", "repeats": 3, "hw": "40GB"},
    "p3_tp_2x2_s8192": {"sweep": "phase3_topology", "out": "results/p3_2x2_40gb",
                        "family": "p3_tp_2x2_s2048", "repeats": 3, "hw": "40GB"},
    "p3_tp_4x1_s2048": {"sweep": "phase3_topology", "out": "results/p3_4x1_40gb",
                        "family": "p3_tp_4x1_s2048", "repeats": 3, "hw": "40GB"},
    "p3_tp_4x1_s8192": {"sweep": "phase3_topology", "out": "results/p3_4x1_40gb",
                        "family": "p3_tp_4x1_s2048", "repeats": 3, "hw": "40GB"},
    "p4s_tp_2x4": {"sweep": "phase4_strong", "out": "results/p4s_n2_80gb",
                   "family": "p4s_tp_2x4", "repeats": 3, "hw": "80GB"},
}

PROBES = ["p3_tp_2x2_s2048", "p3_tp_4x1_s2048", "p4s_tp_2x4"]

# p3 is a 40 GB series; p4s is all-80 GB.  Default to the 40 GB p3 cells and
# require an explicit --cells p4s_tp_2x4 run on an 80 GB allocation so the
# refreshed rows do not reintroduce the hardware confound.
DEFAULT_CELLS = [c for c in CELLS if c.startswith("p3_")]


def load_specs():
    specs = {}
    for sweep in {v["sweep"] for v in CELLS.values()}:
        for spec in SWEEPS[sweep]():
            specs[spec["name"]] = spec
    missing = [c for c in CELLS if c not in specs]
    if missing:
        raise SystemExit(f"cells missing from sweeps: {missing}")
    return specs


def load_probe_rows(path):
    rows = {}
    for r in read_jsonl(path):
        if r.get("status") in TERMINAL:
            rows[(r.get("base_config"), r.get("variant"))] = r
    return rows


# Keys pre-exported by env/perlmutter_env.sh (absent keys default to unset).
ENV_DEFAULTS = {"NCCL_NET_GDR_LEVEL": "PHB"}


def same_env(row, env):
    have = (row.get("step_env") or {}).get("nccl_env") or {}
    if not all(have.get(k) == v for k, v in env.items()):
        return False
    all_keys = {k for _, e in CANDIDATES for k in e}
    for k in all_keys - set(env):
        if k in ENV_DEFAULTS:
            if have.get(k) not in (None, ENV_DEFAULTS[k]):
                return False
        elif k in have:
            return False
    return True


def candidate_of(row):
    ordered = sorted(CANDIDATES, key=lambda c: -len(c[1]))
    w = row.get("workaround")
    for cand, env in ordered:
        if w == cand and same_env(row, env):
            return cand
    for cand, env in ordered:
        if same_env(row, env):
            return cand
    return None


def already_refreshed(row, sw, want_hw):
    devs = row.get("device_names")
    if devs is not None:
        hw_ok = len(devs) == 1 and want_hw in devs[0]
    else:
        hw_ok = want_hw in (row.get("device_name") or "")
    return (row.get("status") == "OK"
            and (not sw or row.get("sw") == sw)
            and hw_ok
            and candidate_of(row) is not None)


def needed_families(a):
    fams = set()
    for c in a.cells.split(","):
        c = c.strip()
        if not c:
            continue
        if c not in CELLS:
            raise SystemExit(f"unknown cell: {c}")
        fams.add(CELLS[c]["family"])
    return fams


def load_cached_chosen(a, needed):
    cached = load_probe_rows(Path(a.probe_out) / "results.jsonl")
    chosen = {}
    for base in [p.strip() for p in a.probes.split(",") if p.strip()]:
        if base not in needed:
            continue
        for cand, env in CANDIDATES:
            row = cached.get((base, cand))
            if row and row.get("status") == "OK":
                chosen[base] = (cand, env)
                break
        else:
            print(f"[probe-fail]   {base}: no cached OK candidate")
    return chosen


def run_probe(specs, a, sw, needed):
    out = Path(a.probe_out)
    out.mkdir(parents=True, exist_ok=True)
    rj = out / "results.jsonl"
    cached = load_probe_rows(rj)
    chosen = {}
    probes = [p.strip() for p in a.probes.split(",")
              if p.strip() and p.strip() in needed]
    for base in probes:
        if base not in specs:
            raise SystemExit(f"unknown probe target: {base}")
        for cand, env in CANDIDATES:
            prev = cached.get((base, cand))
            fresh = (not a.force_probe and prev is not None
                     and (not sw or prev.get("sw") == sw))
            if fresh and prev.get("status") == "OK":
                print(f"[probe-cached] {base}__{cand} OK", flush=True)
                chosen[base] = (cand, env)
                break
            if fresh and prev.get("status") != "OK":
                print(f"[probe-cached] {base}__{cand} {prev['status']}", flush=True)
                continue
            if a.dry_run:
                print(f"[probe-plan]   {base}__{cand} env={env}")
                continue
            spec = dict(specs[base], name=f"{base}__{cand}")
            res = run_one(spec, out, a.probe_timeout, a.warmup, extra_env=env,
                          allow_socket=a.allow_socket, sw=sw,
                          multi_node_defaults=False)
            res["variant"] = cand
            res["base_config"] = base
            write_result(rj, res)
            print(f"[{res['status']:10}] {res['name']:34} "
                  f"tps/gpu={res.get('tps_per_gpu')} wall={res.get('wall_s')}s",
                  flush=True)
            if res["status"] == "OK":
                chosen[base] = (cand, env)
                break
        else:
            if a.dry_run:
                chosen[base] = CANDIDATES[0]
            else:
                print(f"[probe-fail]   {base}: no candidate reached OK", flush=True)
    return chosen


def run_refresh(specs, chosen, a, sw):
    done = []
    repeats = {}
    cells = [c.strip() for c in a.cells.split(",") if c.strip()]
    for base in cells:
        if base not in CELLS:
            raise SystemExit(f"unknown cell: {base}")
        cell = CELLS[base]
        family, outdir, want_hw = cell["family"], cell["out"], cell["hw"]
        reps = cell["repeats"] if a.repeats is None else a.repeats
        repeats[base] = reps
        if family not in chosen:
            print(f"[refresh-skip] {base}: probe family {family} has no working "
                  f"candidate", flush=True)
            continue
        primary = chosen[family][0]
        out = Path(outdir)
        out.mkdir(parents=True, exist_ok=True)
        rj = out / "results.jsonl"
        existing = {r.get("name"): r for r in read_jsonl(rj)}
        locked = primary
        for r in range(reps):
            name = base + (f"_r{r}" if reps > 1 else "")
            spec = dict(specs[base], name=name, repeat=r)
            prev = existing.get(name)
            if not a.force_refresh and prev is not None and already_refreshed(prev, sw, want_hw):
                locked = candidate_of(prev) or locked
                print(f"[refresh-cached] {name} OK ({locked})", flush=True)
                done.append(name)
                continue
            order = sorted(CANDIDATES, key=lambda c: c[0] != locked)
            for cand, env in order:
                timeout = auto_timeout(spec, a.timeout, a.min_tps_per_gpu)
                if a.dry_run:
                    print(f"[refresh-plan] {name} -> {outdir} ({cand}, "
                          f"timeout={timeout}s) env={env}")
                    break
                res = run_one(spec, out, timeout, a.warmup, extra_env=env,
                              allow_socket=a.allow_socket, sw=sw,
                              multi_node_defaults=False)
                res["workaround"] = cand
                write_result(rj, res)
                hw_note = ""
                if res.get("device_name") and want_hw not in res["device_name"]:
                    hw_note = f"  [HW-WARN expected {want_hw}]"
                print(f"[{res['status']:10}] {name:30} tps/gpu="
                      f"{res.get('tps_per_gpu')} wall={res.get('wall_s')}s "
                      f"({cand}){hw_note}", flush=True)
                if res["status"] == "OK":
                    locked = cand
                    break
            done.append(name)
    return done, repeats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probe-out", default="results/collective_tests")
    ap.add_argument("--probes", default=",".join(PROBES))
    ap.add_argument("--cells", default=",".join(DEFAULT_CELLS))
    ap.add_argument("--repeats", type=int, default=None,
                    help="override per-cell repeats (default: 3)")
    ap.add_argument("--timeout", type=int, default=600,
                    help="base seconds per refreshed run (work-dependent part added)")
    ap.add_argument("--min-tps-per-gpu", type=float, default=2500)
    ap.add_argument("--probe-timeout", type=int, default=360,
                    help="seconds per probe run (a hung collective aborts near 340s)")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--probe-only", action="store_true")
    ap.add_argument("--refresh-only", action="store_true")
    ap.add_argument("--skip-probe", action="store_true",
                    help="do not run missing probes; use cached OK rows only")
    ap.add_argument("--force-probe", action="store_true")
    ap.add_argument("--force-refresh", action="store_true")
    ap.add_argument("--allow-socket", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    specs = load_specs()
    needed = needed_families(a)
    sw = {} if a.dry_run else current_sw()
    if sw:
        print("software:", json.dumps(sw), flush=True)

    chosen = {}
    if a.refresh_only or a.skip_probe:
        chosen = load_cached_chosen(a, needed)
    else:
        chosen = run_probe(specs, a, sw, needed)

    if not a.probe_only:
        done, repeats = run_refresh(specs, chosen, a, sw)
        if not a.dry_run:
            manifest = {
                "sw": sw,
                "chosen": {b: cand for b, (cand, _) in chosen.items()},
                "cells": [c.strip() for c in a.cells.split(",") if c.strip()],
                "repeats": repeats,
                "refreshed": done,
            }
            mpath = Path(a.probe_out) / "refresh_manifest.json"
            mpath.write_text(json.dumps(manifest, indent=2))
            print(f"\nwrote {mpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
