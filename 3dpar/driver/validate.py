#!/usr/bin/env python
"""Validate every config of a sweep WITHOUT real GPUs/NCCL, using TorchTitan's fake-process-group mode.
Catches bad degree products, TP-vs-heads divisibility, weight-tying/PP, token-divisibility errors
before you spend allocation. Needs 1 GPU, so run it inside a GPU allocation (Perlmutter login
nodes have no GPUs).

  python driver/validate.py --sweep phase2_intra [--only tp]
"""
import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from sweeps import SWEEPS

ap = argparse.ArgumentParser(); ap.add_argument("--sweep", required=True, choices=SWEEPS); ap.add_argument("--only", default="")
a = ap.parse_args()
root = os.environ["TORCHTITAN_ROOT"]; repo = str(Path(__file__).resolve().parent.parent)
bad = 0
for spec in SWEEPS[a.sweep]():
    if a.only not in spec["name"]: continue
    spec = dict(spec, steps=2, profile=False, out_dir=tempfile.mkdtemp())
    sf = Path(spec["out_dir"]) / "spec.json"; sf.write_text(json.dumps(spec))
    env = dict(os.environ, BENCH_SPEC=str(sf), NGPU=str(spec["nodes"] * spec["gpn"]), COMM_BACKEND="fake",
               MODULE="titan_recipes.bench", CONFIG="bench_llama3_1b", PYTHONPATH=f"{repo}:{root}")
    r = subprocess.run(["bash", "run_train.sh"], cwd=root, env=env, capture_output=True, text=True)
    ok = r.returncode == 0
    bad += not ok
    print(("PASS " if ok else "FAIL ") + spec["name"])
    if not ok: print("   " + "\n   ".join((r.stdout + r.stderr).strip().splitlines()[-4:]))
sys.exit(1 if bad else 0)
