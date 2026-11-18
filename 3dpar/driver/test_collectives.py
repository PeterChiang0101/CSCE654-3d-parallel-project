"""Targeted tests for the multi-node collectives that fail in p3/p4s.

Runs the failing configs once per candidate workaround, separately:

  gdr0         NCCL_NET_GDR_READ=0        (leave CUDA graphs on)
  gdrloc       NCCL_NET_GDR_LEVEL=LOC     (no GDR across nodes, both directions)
  rdvz         Slingshot rendezvous eager-message off (FI_CXI_RDZV_* = 0)
  rdvz_xnic2   rdvz + NCCL_CROSS_NIC=2
  crossnic0    NCCL_CROSS_NIC=0
  xnic2        NCCL_CROSS_NIC=2
  gdr0_gdrloc  both GDR workarounds
  gdr0_rdvz    GDR read off + rendezvous workaround
  nograph      cudagraph=False            (leave GDR on)

Results are appended to <out>/results.jsonl in the same schema as the sweeps,
so analysis/aggregate.py can read them.  Multi-node runs require a Slurm
allocation; submit slurm/test_collectives.sbatch from the repo root.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_sweep import current_sw, read_jsonl, run_one, write_result  # noqa: E402
from sweeps import SWEEPS  # noqa: E402

TERMINAL = {"OK", "OOM", "TIMEOUT"}

DEFAULT_TARGETS = ["p3_tp_2x2_s2048", "p3_ddp_4x1_s2048", "p3_hsdp_4x1_s2048",
                   "p3_tp_4x1_s2048", "p4s_tp_2x4"]
LONG_TARGETS = ["p3_tp_2x2_s8192", "p3_ddp_4x1_s8192", "p3_hsdp_4x1_s8192",
                "p3_tp_4x1_s8192"]

VARIANTS = {
    "gdr0": dict(env={"NCCL_NET_GDR_READ": "0"}, spec={}),
    "gdrloc": dict(env={"NCCL_NET_GDR_LEVEL": "LOC"}, spec={}),
    "rdvz": dict(env={"FI_CXI_RDZV_THRESHOLD": "0",
                      "FI_CXI_RDZV_EAGER_SIZE": "0",
                      "FI_CXI_RDZV_GET_MIN": "0"}, spec={}),
    "rdvz_xnic2": dict(env={"FI_CXI_RDZV_THRESHOLD": "0",
                            "FI_CXI_RDZV_EAGER_SIZE": "0",
                            "FI_CXI_RDZV_GET_MIN": "0",
                            "NCCL_CROSS_NIC": "2"}, spec={}),
    "crossnic0": dict(env={"NCCL_CROSS_NIC": "0"}, spec={}),
    "xnic2": dict(env={"NCCL_CROSS_NIC": "2"}, spec={}),
    "gdr0_gdrloc": dict(env={"NCCL_NET_GDR_READ": "0",
                             "NCCL_NET_GDR_LEVEL": "LOC"}, spec={}),
    "gdr0_rdvz": dict(env={"NCCL_NET_GDR_READ": "0",
                           "FI_CXI_RDZV_THRESHOLD": "0",
                           "FI_CXI_RDZV_EAGER_SIZE": "0",
                           "FI_CXI_RDZV_GET_MIN": "0"}, spec={}),
    "nograph": dict(env={}, spec={"cudagraph": False}),
}


def load_specs():
    specs = {}
    for sweep in ("phase3_topology", "phase4_strong", "phase6_profile"):
        for spec in SWEEPS[sweep]():
            specs[spec["name"]] = spec
    return specs


def already_done(path, sw, accept_stale, retry_timeouts=False):
    terminal = TERMINAL - ({"TIMEOUT"} if retry_timeouts else set())
    latest = {r["name"]: r for r in read_jsonl(path) if "name" in r}
    done = set()
    for r in latest.values():
        if r.get("status") not in terminal:
            continue
        if sw and not accept_stale and r.get("sw") != sw:
            continue
        done.add(r["name"])
    return done


def build_plan(targets, variants, specs, repeats=1):
    plan = []
    for r in range(repeats):
        for base in targets:
            for v in variants:
                spec = dict(specs[base])
                spec.update(VARIANTS[v]["spec"])
                spec["name"] = f"{base}__{v}" if repeats == 1 else f"{base}__{v}_r{r}"
                spec["repeat"] = r
                plan.append((spec, VARIANTS[v]["env"], v))
    return plan


def print_summary(rows, targets, variants, repeats=1):
    print("\nsummary:")
    print(f"{'config':40} {'status':10} {'tps/gpu':>10} {'mfu':>7} {'wall_s':>8}")
    index = {r["name"]: r for r in rows}
    for r_idx in range(repeats):
        for base in targets:
            for v in variants:
                name = f"{base}__{v}" if repeats == 1 else f"{base}__{v}_r{r_idx}"
                r = index.get(name)
                if not r:
                    print(f"{name:40} {'NOT RUN':10} {'-':>10} {'-':>7} {'-':>8}")
                    continue
                print(f"{name:40} {r['status']:10} {str(r.get('tps_per_gpu') or '-'):>10} "
                      f"{str(r.get('mfu') or '-'):>7} {str(r.get('wall_s') or '-'):>8}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/collective_tests")
    ap.add_argument("--timeout", type=int, default=360,
                    help="seconds per run (failing collectives abort near 340s)")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--targets", default="",
                    help="comma-separated base config names (default: DEFAULT_TARGETS)")
    ap.add_argument("--variants", default="gdr0,nograph",
                    help="comma-separated subset of " + ",".join(VARIANTS))
    ap.add_argument("--repeats", type=int, default=1,
                    help="repeats per (target, variant) pair")
    ap.add_argument("--include-long", action="store_true",
                    help="also add the s8192 p3 configs (needs more than 30 min)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--retry-timeouts", action="store_true",
                    help="rerun TIMEOUT rows")
    ap.add_argument("--accept-stale-env", action="store_true")
    ap.add_argument("--allow-socket", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rj = out / "results.jsonl"

    specs = load_specs()
    if a.targets:
        targets = [t.strip() for t in a.targets.split(",") if t.strip()]
    else:
        targets = list(DEFAULT_TARGETS)
        if a.include_long:
            targets += LONG_TARGETS
    variants = [v.strip() for v in a.variants.split(",") if v.strip()]
    for v in variants:
        if v not in VARIANTS:
            ap.error(f"unknown variant {v!r}; choose from {sorted(VARIANTS)}")
    missing = [t for t in targets if t not in specs]
    if missing:
        ap.error(f"unknown target(s): {missing}")

    sw = {} if a.dry_run else current_sw()
    done = set() if a.force else already_done(rj, sw, a.accept_stale_env, a.retry_timeouts)
    in_slurm = "SLURM_JOB_ID" in os.environ
    max_nodes = int(os.environ.get("SLURM_JOB_NUM_NODES") or 1)
    plan = build_plan(targets, variants, specs, repeats=a.repeats)

    print(f"{len(plan)} runs; {len(done)} already done; allocation {max_nodes} node(s)")
    for spec, env, v in plan:
        if spec["name"] in done:
            print(f"[skip-done]   {spec['name']}")
            continue
        if spec["nodes"] > max_nodes:
            print(f"[skip-nodes]  {spec['name']} needs {spec['nodes']} nodes, "
                  f"allocation has {max_nodes}")
            continue
        if not in_slurm and spec["nodes"] > 1:
            print(f"[skip-noslurm] {spec['name']} needs a Slurm allocation")
            continue
        if a.dry_run:
            print(json.dumps(dict(spec, variant=v, extra_env=env,
                                  timeout_s=a.timeout)))
            continue
        res = run_one(spec, out, a.timeout, a.warmup, extra_env=env,
                      allow_socket=a.allow_socket, sw=sw,
                      multi_node_defaults=False)
        res["variant"] = v
        res["base_config"] = spec["name"].rsplit("__", 1)[0]
        write_result(rj, res)
        print(f"[{res['status']:10}] {res['name']:40} tps/gpu={res.get('tps_per_gpu')} "
              f"mfu={res.get('mfu')} wall={res.get('wall_s')}s", flush=True)

    if a.dry_run:
        return 0

    rows = [r for r in read_jsonl(rj) if r.get("base_config") in targets]
    print_summary(rows, targets, variants, repeats=a.repeats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
