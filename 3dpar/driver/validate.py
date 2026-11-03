#!/usr/bin/env python
"""Validate every config of a sweep WITHOUT real GPUs/NCCL, using TorchTitan's fake-process-group mode.
Catches bad degree products, TP-vs-heads divisibility, weight-tying/PP, token-divisibility errors
before you spend allocation. Needs 1 visible GPU (works on a login node that exposes one, e.g.
login31; otherwise run inside an allocation); nothing is trained.

  python driver/validate.py --sweep phase2_intra [--only tp]

Fake collectives "hallucinate" their results (torch/testing/_internal/distributed/fake_pg.py),
so a training step with TP/PP produces garbage and TorchTitan's non-finite-loss guard aborts.
This tool therefore stops after initialization (`--steps 0`), which is where every config
constraint is checked. Numerics and pipeline transport need a real run (or
`--comm-backend real_pp_fake_spmd` for PP, which needs one process per PP stage).
"""
import argparse, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from sweeps import SWEEPS

ap = argparse.ArgumentParser()
ap.add_argument("--sweep", required=True, choices=SWEEPS)
ap.add_argument("--only", default="")
ap.add_argument("--steps", type=int, default=0,
                help="training steps; >0 with TP/PP hits the fake-collective numerics guard")
ap.add_argument("--fake-pp-rank", type=int, default=None,
                help="PP coordinate to build (default: last stage, pp-1)")
a = ap.parse_args()
root = os.environ["TORCHTITAN_ROOT"]; repo = str(Path(__file__).resolve().parent.parent)
bad = 0
for spec in SWEEPS[a.sweep]():
    if a.only not in spec["name"]: continue
    spec = dict(spec, steps=a.steps, profile=False, out_dir=tempfile.mkdtemp())
    sf = Path(spec["out_dir"]) / "spec.json"; sf.write_text(json.dumps(spec))
    env = dict(os.environ, BENCH_SPEC=str(sf), NGPU=str(spec["nodes"] * spec["gpn"]), COMM_BACKEND="fake",
               MODULE="titan_recipes.bench", CONFIG="bench_llama3_1b", PYTHONPATH=f"{repo}:{root}")
    pp = int(spec.get("pp", 1))
    env.pop("FAKE_PP_RANK", None)
    if pp > 1:
        # Pure fake mode runs one PP stage per process; the last stage also builds
        # the loss/lm_head path.  (All stages share the same global split checks.)
        rank = pp - 1 if a.fake_pp_rank is None else a.fake_pp_rank
        if not 0 <= rank < pp:
            sys.exit(f"--fake-pp-rank {rank} outside [0, {pp}) for {spec['name']}")
        env["FAKE_PP_RANK"] = str(rank)
    r = subprocess.run(["bash", "run_train.sh"], cwd=root, env=env, capture_output=True, text=True)
    ok = r.returncode == 0
    bad += not ok
    print(("PASS " if ok else "FAIL ") + spec["name"])
    if ok:
        shutil.rmtree(spec["out_dir"], ignore_errors=True)
    else:
        log = Path(spec["out_dir"]) / "validate.log"
        log.write_text(r.stdout + r.stderr)
        print(f"   full output: {log}")
        print("   " + "\n   ".join((r.stdout + r.stderr).strip().splitlines()[-12:]))
sys.exit(1 if bad else 0)
