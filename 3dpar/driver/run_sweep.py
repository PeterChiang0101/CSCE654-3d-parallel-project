#!/usr/bin/env python
"""Run a sweep: one fresh subprocess per config, parse metrics, append to results.jsonl.

Inside a Slurm allocation (SLURM_JOB_ID set): each run is `srun -N nodes --ntasks-per-node gpn
slurm/launch_titan.sh`. Otherwise (laptop/dev box): torchrun on local GPUs (single node only).

  python driver/run_sweep.py --sweep smoke --out results/smoke
  python driver/run_sweep.py --sweep phase3_topology --out results/p3 --dry-run
Re-running skips configs already present in results.jsonl (--force to redo).
"""
import argparse, ast, hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from sweeps import SWEEPS  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
STEP_RE = re.compile(
    r"step:\s*(\d+)\s+loss:\s*(\S+)\s+grad_norm:\s*(\S+)\s+memory:\s*([\d.]+)GiB\(([\d.]+)%\)\s+"
    r"tps:\s*([\d,]+)\s+tflops:\s*([\d.,]+)\s+mfu:\s*([\d.]+|N/A)")
# "PP rank 3 is building stage_idx 3 with modules ['layers.12', ...]" (TorchTitan
# pipeline_parallel.py).  Recorded so a PP throughput point has its layer split.
PP_SPLIT_RE = re.compile(r"PP rank (\d+) is building stage_idx (\d+) with modules (\[[^\]]*\])")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
OOM_PAT = re.compile(r"CUDA out of memory|OutOfMemoryError|out of memory", re.I)


def parse_logs(run_dir: Path, warmup: int, loss_rank: int = 0):
    per_rank, pp_split = {}, {}
    for lf in sorted(run_dir.glob("rank*.log")):
        try:
            rank = int(lf.stem.replace("rank", ""))
        except ValueError:
            continue
        text = ANSI.sub("", lf.read_text(errors="ignore"))
        steps = []
        for line in text.splitlines():
            m = STEP_RE.search(line)
            if m:
                steps.append(dict(step=int(m[1]), loss=float(m[2]), mem_pct=float(m[5]),
                                  tps_per_gpu=float(m[6].replace(",", "")),
                                  tflops_per_gpu=float(m[7].replace(",", "")),
                                  mfu=None if m[8] == "N/A" else float(m[8])))
                continue
            sm = PP_SPLIT_RE.search(line)
            if sm:
                try:
                    modules = ast.literal_eval(sm[3])
                except (ValueError, SyntaxError):
                    modules = []
                pp_split.setdefault(rank, {})[int(sm[2])] = dict(
                    n_layers=sum(str(x).startswith("layers.") for x in modules)
                )
        if steps:
            per_rank[rank] = steps

    out = {}
    if per_rank:
        # Throughput: median over every rank and every steady-state step.
        steady_all = [s for steps in per_rank.values() for s in steps if s["step"] > warmup]
        # Loss: only the loss-visible rank (first rank of the last PP stage).
        src = per_rank.get(loss_rank) or per_rank[min(per_rank)]
        steady_loss = [s for s in src if s["step"] > warmup]

        out.update(n_logged_steps=sum(len(s) for s in per_rank.values()),
                   n_steady=len(steady_all), n_ranks_logged=len(per_rank))
        if steady_all:
            def med(k):
                v = sorted(s[k] for s in steady_all if s[k] is not None)
                return v[len(v) // 2] if v else None
            out.update(tps_per_gpu=med("tps_per_gpu"), tflops_per_gpu=med("tflops_per_gpu"),
                       mfu=med("mfu"))
        if steady_loss:
            out["final_loss"] = steady_loss[-1]["loss"]
    if pp_split:
        out["pp_split"] = {str(k): v for k, v in pp_split.items()}

    # Memory dumps: the recipe writes to RUN_DIR; tolerate the old titan_out location.
    mem_paths = list(run_dir.glob("mem_rank*.json"))
    mem_paths += list((run_dir / "titan_out").glob("mem_rank*.json"))
    mem = []
    for p in mem_paths:
        try:
            mem.append(json.loads(p.read_text()))
        except (OSError, json.JSONDecodeError):
            continue
    if mem:
        out["peak_alloc_gib_max_rank"] = max(m["max_allocated_gib"] for m in mem)
        out["peak_reserved_gib_max_rank"] = max(m["max_reserved_gib"] for m in mem)
        out["peak_alloc_gib_per_rank"] = {m["rank"]: round(m["max_allocated_gib"], 2) for m in mem}
        devices = {m.get("device_name") for m in mem if m.get("device_name")}
        if devices:
            out["device_name"] = sorted(devices)[0]
    return out


def classify(run_dir: Path, rc: int, timed_out: bool):
    # OOM first: a run can OOM and then hang in NCCL teardown, which would
    # otherwise be reported as TIMEOUT and lose the memory result.
    text = "".join(p.read_text(errors="ignore")[-200000:] for p in run_dir.glob("rank*.log"))
    if OOM_PAT.search(text):
        return "OOM"
    if timed_out:
        return "TIMEOUT"
    return "OK" if rc == 0 else "ERROR"


def run_one(spec: dict, out_root: Path, timeout: int, warmup: int, extra_env=None):
    run_dir = (out_root / spec["name"]).resolve()
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    spec = dict(spec, out_dir=str(run_dir / "titan_out"))
    (run_dir / "spec.json").write_text(json.dumps(spec, indent=2))
    nodes, gpn = spec["nodes"], spec["gpn"]
    world = nodes * gpn
    env = dict(os.environ, BENCH_SPEC=str(run_dir / "spec.json"), RUN_DIR=str(run_dir),
               GPN=str(gpn), **(extra_env or {}))
    env["PYTHONPATH"] = f"{REPO}:{env.get('PYTHONPATH', '')}"
    # Stable job-scoped port base: str hash() is randomized per process, so two
    # concurrent sweeps could collide.
    h = int(hashlib.sha1(spec["name"].encode()).hexdigest(), 16) % 1000
    job_id = int(os.environ.get("SLURM_JOB_ID") or 0)
    env["MASTER_PORT"] = str(29500 + job_id % 1000 + h)
    if "SLURM_JOB_ID" in os.environ:
        cmd = ["srun", "-N", str(nodes), "--ntasks-per-node", str(gpn), "--gpus-per-node", str(gpn),
               "--gpu-bind=none", "-c", "32", "--kill-on-bad-exit=1",
               str(REPO / "slurm/launch_titan.sh")]
    else:
        assert nodes == 1, "multi-node needs a Slurm allocation"
        tt_root = Path(env.get("TORCHTITAN_ROOT", ".")).resolve()
        assert (tt_root / "run_train.sh").exists(), (
            f"TORCHTITAN_ROOT={tt_root} is not a TorchTitan checkout")
        env["TORCHTITAN_ROOT"] = str(tt_root)
        cmd = ["torchrun", f"--nproc_per_node={gpn}", "--standalone", "--local-ranks-filter=0",
               "-m", "torchtitan.train", "--module", "titan_recipes.bench", "--config", "bench_llama3_1b"]
    t0, timed_out = time.time(), False
    try:
        if "SLURM_JOB_ID" in os.environ:
            rc = subprocess.run(cmd, env=env, timeout=timeout).returncode
        else:
            with open(run_dir / "rank0.log", "w") as lf:
                rc = subprocess.run(cmd, env=env, timeout=timeout, stdout=lf, stderr=subprocess.STDOUT,
                                    cwd=env["TORCHTITAN_ROOT"]).returncode
    except subprocess.TimeoutExpired:
        rc, timed_out = -9, True
    status = classify(run_dir, rc, timed_out)
    res = dict(spec, status=status, rc=rc, timed_out=timed_out,
               wall_s=round(time.time() - t0, 1), world=world,
               nodelist=os.environ.get("SLURM_JOB_NODELIST", "local"),
               slurm_job=os.environ.get("SLURM_JOB_ID"),
               dp_impl={"ddp": "fsdp2_replicate_only",
                        "fsdp": "fsdp2_shard"}.get(spec.get("strategy"), "n/a"))
    if status != "OK":
        res["failure_reason"] = {
            "OOM": "CUDA out of memory in rank log",
            "TIMEOUT": f"exceeded {timeout}s",
            "ERROR": f"process exit code {rc}",
        }[status]
    step_env_file = run_dir / "step_env_rank0.json"
    if step_env_file.exists():
        try:
            res["step_env"] = json.loads(step_env_file.read_text())
            res["nodelist"] = res["step_env"].get("step_nodelist") or res["nodelist"]
        except (OSError, json.JSONDecodeError):
            pass
    pp = int(spec.get("pp", 1))
    schedule = spec.get("pp_schedule", "1F1B")
    loss_rank = ((world // pp) * (pp - 1)
                 if pp > 1 and schedule not in {"ZBVZeroBubble", "DualPipeV"} else 0)
    res.update(parse_logs(run_dir, warmup, loss_rank))
    if res.get("tps_per_gpu"):
        res["global_tps"] = res["tps_per_gpu"] * res["world"]
    return res


def read_jsonl(path: Path):
    """Yield complete JSON lines; ignore a partially written final line."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def write_result(path: Path, res: dict):
    """Write result to results.jsonl, replacing any prior attempt with the same name."""
    prior = [r for r in read_jsonl(path) if r.get("name") != res.get("name")]
    prior.append(res)
    path.write_text("".join(json.dumps(r) + "\n" for r in prior))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True, choices=SWEEPS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--warmup", type=int, default=10, help="steps to discard")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--only", default="", help="substring filter on run name")
    ap.add_argument("--max-nodes", type=int, default=int(os.environ.get("SLURM_JOB_NUM_NODES") or 1))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--nsys", action="store_true", help="wrap ranks in nsys")
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rj = out / "results.jsonl"
    # Only skip runs that finished with a terminal benchmark outcome (OK or OOM);
    # transient ERROR / TIMEOUT runs are retried automatically on rerun.
    done = ({r["name"] for r in read_jsonl(rj) if r.get("status") in {"OK", "OOM"}}
            if not a.force else set())
    runs = [s for s in SWEEPS[a.sweep]() if a.only in s["name"] and s["nodes"] <= a.max_nodes]
    print(f"{len(runs)} configs x {a.repeats} repeats; {len(done)} already done")
    for spec in runs:
        for r in range(a.repeats):
            spec_r = dict(spec, name=spec["name"] + (f"_r{r}" if a.repeats > 1 else ""), repeat=r)
            if spec_r["name"] in done:
                continue
            if a.dry_run:
                print(json.dumps(spec_r)); continue
            res = run_one(spec_r, out, a.timeout, a.warmup,
                          extra_env={"NSYS": "1"} if a.nsys else None)
            write_result(rj, res)
            print(f"[{res['status']:7}] {res['name']:40} tps/gpu={res.get('tps_per_gpu')} "
                  f"mfu={res.get('mfu')} peak={res.get('peak_alloc_gib_max_rank')}", flush=True)


if __name__ == "__main__":
    main()
