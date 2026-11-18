#!/usr/bin/env python
"""Run a sweep: one fresh subprocess per config, parse metrics, append to results.jsonl.

Inside a Slurm allocation (SLURM_JOB_ID set): each run is `srun -N nodes --ntasks-per-node gpn
slurm/launch_titan.sh`. Otherwise (laptop/dev box): torchrun on local GPUs (single node only).

  python driver/run_sweep.py --sweep smoke --out results/smoke_40gb
  python driver/run_sweep.py --sweep phase3_topology --out results/p3_1x4_40gb --dry-run

Re-running skips configs whose last result is terminal (OK / OOM / TIMEOUT) *and* was produced
by the current software stack (torch / CUDA / NCCL / TorchTitan commit); --force redoes
everything, --retry-timeouts retries TIMEOUT rows, --accept-stale-env keeps rows from an older stack.

Statuses: OK | OOM | TIMEOUT | ERROR | NO_METRICS (exited 0 but no steady-state step was
logged) | BAD_NET (multi-node run whose NCCL used TCP sockets instead of Slingshot/OFI).
"""
import argparse, ast, hashlib, json, os, re, shutil, signal, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from sweeps import SWEEPS, tokens_per_step  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
STEP_RE = re.compile(
    r"step:\s*(\d+)\s+loss:\s*(\S+)\s+grad_norm:\s*(\S+)\s+memory:\s*([\d.]+)GiB\(([\d.]+)%\)\s+"
    r"tps:\s*([\d,]+)\s+tflops:\s*([\d.,]+)\s+mfu:\s*([\d.]+|N/A)")
# "PP rank 3 is building stage_idx 3 with modules ['layers.12', ...]" (TorchTitan
# pipeline_parallel.py).  Recorded so a PP throughput point has its layer split.
PP_SPLIT_RE = re.compile(r"PP rank (\d+) is building stage_idx (\d+) with modules (\[[^\]]*\])")
NCCL_VER_RE = re.compile(r"NCCL version (\S+)")
NCCL_NET_RE = re.compile(r"NCCL INFO Using network (.+?)\s*$")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
OOM_PAT = re.compile(r"CUDA out of memory|OutOfMemoryError|out of memory", re.I)
TERMINAL = {"OK", "OOM", "TIMEOUT"}
# Probe-verified fix for 4x1 DDP/HSDP NCCL/Slingshot hangs (keeps PHB/GDRDMA enabled).
DP_4X1_WORKAROUND = "rdvz_xnic2"
DP_4X1_ENVS = {
    "rdvz": {
        "FI_CXI_RDZV_THRESHOLD": "0",
        "FI_CXI_RDZV_EAGER_SIZE": "0",
        "FI_CXI_RDZV_GET_MIN": "0",
    },
    "rdvz_xnic2": {
        "FI_CXI_RDZV_THRESHOLD": "0",
        "FI_CXI_RDZV_EAGER_SIZE": "0",
        "FI_CXI_RDZV_GET_MIN": "0",
        "NCCL_CROSS_NIC": "2",
    },
    "gdrloc": {"NCCL_NET_GDR_LEVEL": "LOC"},
}


def parse_logs(run_dir: Path, warmup: int, loss_rank: int = 0):
    per_rank, pp_split = {}, {}
    nccl_versions, nccl_nets = set(), set()
    socket_seen = cuda_graph = False
    for lf in sorted(run_dir.glob("rank*.log")):
        try:
            rank = int(lf.stem.replace("rank", ""))
        except ValueError:
            continue
        text = ANSI.sub("", lf.read_text(errors="ignore"))
        cuda_graph |= "Recorded CUDA graph" in text
        socket_seen |= "NET/Socket" in text
        steps = []
        for line in text.splitlines():
            m = STEP_RE.search(line)
            if m:
                steps.append(dict(step=int(m[1]), loss=float(m[2]), mem_pct=float(m[5]),
                                  tps_per_gpu=float(m[6].replace(",", "")),
                                  tflops_per_gpu=float(m[7].replace(",", "")),
                                  mfu=None if m[8] == "N/A" else float(m[8])))
                continue
            if "NCCL" in line:
                vm = NCCL_VER_RE.search(line)
                if vm:
                    nccl_versions.add(vm[1])
                nm = NCCL_NET_RE.search(line)
                if nm:
                    nccl_nets.add(nm[1])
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
            # In local torchrun mode with --local-ranks-filter=0,<loss_rank>, two ranks
            # write into rank0.log; deduplicate by step number, preferring loss >= 0.
            by_step = {}
            for s in steps:
                prev = by_step.get(s["step"])
                if prev is None or (prev["loss"] < 0 and s["loss"] >= 0):
                    by_step[s["step"]] = s
            per_rank[rank] = [by_step[k] for k in sorted(by_step)]

    out = dict(n_steady=0, cuda_graph=cuda_graph,
               nccl_runtime=sorted(nccl_versions) or None,
               nccl_net=sorted(nccl_nets) or None, nccl_socket_seen=socket_seen)
    if per_rank:
        # Throughput: median over every rank and every steady-state step.
        steady_all = [s for steps in per_rank.values() for s in steps if s["step"] > warmup]
        # Loss: only the loss-visible rank (first rank of the last PP stage).  Ranks that
        # cannot see the loss log -1, so never report a negative loss.
        src = per_rank.get(loss_rank) or per_rank[min(per_rank)]
        steady_loss = [s for s in src if s["step"] > warmup and s["loss"] >= 0]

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
            # Full curve from the loss rank: compare strategies step by step (the
            # synthetic data is identical across layouts at equal tokens/step).
            out["loss_curve"] = [round(s["loss"], 5) for s in src if s["loss"] >= 0]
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
        devices = sorted({m.get("device_name") for m in mem if m.get("device_name")})
        if devices:
            out["device_names"] = devices
            out["device_name"] = (devices[0] if len(devices) == 1
                                  else f"MIXED ({', '.join(devices)})")
        totals = [m["total_memory_gib"] for m in mem if m.get("total_memory_gib")]
        if totals:
            out["total_memory_gib"] = round(min(totals), 2)
        for m in mem:
            if m.get("torch_version"):
                out["mem_sw"] = {
                    k: m[f"{k}_version"]
                    for k in ("torch", "cuda", "nccl")
                    if m.get(f"{k}_version")
                }
                break
    return out


def classify(run_dir: Path, rc: int, timed_out: bool, parsed: dict, nodes: int,
             allow_socket: bool = False):
    failed = rc != 0 or timed_out
    # OOM first among failures: a run can OOM and then hang in NCCL teardown, which
    # would otherwise be reported as TIMEOUT.  A run that exited 0 is never OOM, even if
    # some warning mentions "out of memory".
    if failed:
        text = "".join(p.read_text(errors="ignore")[-200000:] for p in run_dir.glob("rank*.log"))
        if OOM_PAT.search(text):
            return "OOM"
        return "TIMEOUT" if timed_out else "ERROR"
    if nodes > 1 and not allow_socket:
        nets = parsed.get("nccl_net") or []
        # Prefer NCCL's own "Using network X" line; fall back to NET/Socket init lines.
        uses_socket = (any("socket" in n.lower() for n in nets) if nets
                       else parsed.get("nccl_socket_seen"))
        if uses_socket:
            return "BAD_NET"
    if len(parsed.get("device_names") or []) > 1:
        return "ERROR"
    if not parsed.get("n_steady"):
        return "NO_METRICS"
    return "OK"


def _scancel_job_steps():
    """Last resort: cancel this job's numbered srun steps (never .batch / .extern)."""
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        return
    try:
        r = subprocess.run(["squeue", "-h", "-s", "-j", job, "-o", "%i"],
                           capture_output=True, text=True, timeout=30)
        for step in r.stdout.split():
            if re.fullmatch(rf"{job}\.\d+", step):
                subprocess.run(["scancel", "--quiet", step], check=False, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        pass


def _terminate(p: subprocess.Popen, use_srun: bool):
    """Stop a run so its GPUs/ports are free before the next config starts.

    SIGKILL on `srun` cannot be forwarded and may leave the job step running; two
    SIGINTs within a second make srun cancel the step.  torchrun runs in its own
    session, so the whole process group is signalled.
    """
    try:
        if use_srun:
            p.send_signal(signal.SIGINT); time.sleep(0.5); p.send_signal(signal.SIGINT)
        else:
            os.killpg(p.pid, signal.SIGTERM)
        p.wait(timeout=90)
    except (subprocess.TimeoutExpired, ProcessLookupError):
        try:
            if use_srun:
                p.kill()
                _scancel_job_steps()
            else:
                os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass


def run_one(spec: dict, out_root: Path, timeout: int, warmup: int, extra_env=None,
            allow_socket: bool = False, sw: dict = None,
            multi_node_defaults: bool = True):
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
    if nodes > 1 and env.get("NCCL_DEBUG", "").upper() != "INFO":
        # Enough NCCL logging to record which network was used (Socket vs OFI).
        env["NCCL_DEBUG"] = "INFO"
        env["NCCL_DEBUG_SUBSYS"] = "INIT,NET"
    # Stable job-scoped port base: str hash() is randomized per process, so two
    # concurrent sweeps could collide.
    h = int(hashlib.sha1(spec["name"].encode()).hexdigest(), 16) % 1000
    job_id = int(os.environ.get("SLURM_JOB_ID") or 0)
    env["MASTER_PORT"] = str(29500 + job_id % 1000 + h)
    pp = int(spec.get("pp", 1))
    tp = int(spec.get("tp", 1))
    dp_rep = int(spec.get("dp_replicate", 1))
    dp_sh = int(spec.get("dp_shard", 1))
    caller_env = extra_env or {}
    if multi_node_defaults and nodes > 1:
        if tp > 1 or pp > 1:
            # aws-ofi-nccl's GPU-Direct RDMA path hangs on cross-node TP
            # (all-reduce) and PP (send/recv) with GDR fully on: both abort or hit
            # the NCCL watchdog.  Forcing the read side through host memory
            # (NCCL_NET_GDR_READ=0) fixes cross-node PP and TP when >=2 GPUs are
            # resident per node (2x2, 2x4), but NOT the 1-GPU-per-node TP case
            # (4x1): that one times out and needs GDR disabled outright
            # (NCCL_NET_GDR_LEVEL=LOC).  See results/collective_tests.
            if tp > 1 and gpn == 1:
                # env/perlmutter_env.sh exports LEVEL=PHB, so force unless caller overrode.
                if "NCCL_NET_GDR_LEVEL" not in caller_env:
                    env["NCCL_NET_GDR_LEVEL"] = "LOC"
            else:
                env.setdefault("NCCL_NET_GDR_READ", "0")
        elif gpn == 1 and (spec.get("strategy") == "ddp" or dp_rep > 1):
            # 4x1 DDP (strategy=="ddp", dp_replicate>1) and HSDP (dp_replicate>1, dp_shard>1)
            # hang under default CXI eager rendezvous + CROSS_NIC=1; forcing rendezvous
            # (FI_CXI_RDZV_*=0) + NCCL_CROSS_NIC=2 preserves PHB/GDRDMA performance.
            for k, v in DP_4X1_ENVS[DP_4X1_WORKAROUND].items():
                if k not in caller_env:
                    env[k] = v
    schedule = spec.get("pp_schedule", "1F1B")
    loss_rank = ((world // pp) * (pp - 1)
                 if pp > 1 and schedule not in {"ZBVZeroBubble", "DualPipeV"} else 0)
    use_srun = "SLURM_JOB_ID" in os.environ
    if use_srun:
        env.pop("MASTER_ADDR", None)   # always derived from the step's nodelist
        cmd = ["srun", "-N", str(nodes), "--ntasks-per-node", str(gpn), "--gpus-per-node", str(gpn),
               "--gpu-bind=none", "-c", "32", "--cpu-bind=cores", "--kill-on-bad-exit=1",
               str(REPO / "slurm/launch_titan.sh")]
    else:
        assert nodes == 1, "multi-node needs a Slurm allocation"
        tt_root = Path(env.get("TORCHTITAN_ROOT", ".")).resolve()
        assert (tt_root / "run_train.sh").exists(), (
            f"TORCHTITAN_ROOT={tt_root} is not a TorchTitan checkout")
        env["TORCHTITAN_ROOT"] = str(tt_root)
        # Log both rank 0 and the loss-visible rank (last PP stage) so PP runs in
        # local torchrun mode do not end up with only rank 0's loss = -1.0 (M8).
        ranks_filter = "0" if loss_rank == 0 else f"0,{loss_rank}"
        cmd = ["torchrun", f"--nproc_per_node={gpn}", "--standalone",
               f"--local-ranks-filter={ranks_filter}",
               "-m", "torchtitan.train", "--module", "titan_recipes.bench", "--config", "bench_llama3_1b"]
    t0, timed_out = time.time(), False
    lf = None
    try:
        if use_srun:
            p = subprocess.Popen(cmd, env=env)
        else:
            lf = open(run_dir / "rank0.log", "w")
            p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT,
                                 cwd=env["TORCHTITAN_ROOT"], start_new_session=True)
        try:
            rc = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _terminate(p, use_srun)
            rc = -9
        except KeyboardInterrupt:
            _terminate(p, use_srun)
            raise
    finally:
        if lf:
            lf.close()

    parsed = parse_logs(run_dir, warmup, loss_rank)
    status = classify(run_dir, rc, timed_out, parsed, nodes, allow_socket)
    merged_sw = dict(parsed.pop("mem_sw", None) or {})
    if sw:
        merged_sw.update(sw)
    dp_impl = ("hsdp" if dp_rep > 1 and dp_sh > 1 else
               {"ddp": "fsdp2_replicate_only",
                "fsdp": "fsdp2_shard"}.get(spec.get("strategy"), "n/a"))
    res = dict(spec, status=status, rc=rc, timed_out=timed_out, timeout_s=timeout,
               wall_s=round(time.time() - t0, 1), world=world,
               tokens_per_step=tokens_per_step(spec),
               nodelist=os.environ.get("SLURM_JOB_NODELIST", "local"),
               slurm_job=os.environ.get("SLURM_JOB_ID"),
               sw=merged_sw,
               dp_impl=dp_impl)
    if status != "OK":
        devs = parsed.get("device_names") or []
        if status == "ERROR" and len(devs) > 1:
            reason = (f"mixed GPU hardware across ranks: {devs}"
                      if rc == 0 and not timed_out
                      else f"process exit code {rc} (mixed GPU hardware: {devs})")
        else:
            reason = {
                "OOM": "CUDA out of memory in rank log",
                "TIMEOUT": f"exceeded {timeout}s",
                "ERROR": f"process exit code {rc}",
                "NO_METRICS": f"no step logged after warmup={warmup}",
                "BAD_NET": f"multi-node NCCL used TCP sockets (nccl_net={parsed.get('nccl_net')})",
            }[status]
        res["failure_reason"] = reason
    step_env_file = run_dir / "step_env_rank0.json"
    if step_env_file.exists():
        try:
            res["step_env"] = json.loads(step_env_file.read_text())
            res["nodelist"] = res["step_env"].get("step_nodelist") or res["nodelist"]
        except (OSError, json.JSONDecodeError):
            pass
    res.update(parsed)
    if res.get("tps_per_gpu"):
        res["global_tps"] = res["tps_per_gpu"] * res["world"]
    return res


def auto_timeout(spec: dict, base: int, min_tps_per_gpu: float) -> int:
    """base (startup + compile + teardown) + all steps at a pessimistic throughput."""
    world = spec["nodes"] * spec["gpn"]
    steps = int(spec.get("steps", 20))
    return int(base + steps * tokens_per_step(spec) / (world * min_tps_per_gpu))


def current_sw() -> dict:
    """Fingerprint of the software stack the runs will use (same env as the ranks)."""
    sw = {}
    code = ("import json, torch\n"
            "v = torch.cuda.nccl.version()\n"
            "v = '.'.join(map(str, v)) if isinstance(v, tuple) else str(v)\n"
            "print(json.dumps(dict(torch=torch.__version__, cuda=torch.version.cuda, nccl=v)))")
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        if r.returncode == 0:
            sw.update(json.loads(r.stdout.strip().splitlines()[-1]))
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError, IndexError):
        pass
    tt = os.environ.get("TORCHTITAN_ROOT")
    if tt:
        try:
            r = subprocess.run(["git", "-C", tt, "rev-parse", "HEAD"], capture_output=True,
                               text=True, timeout=30)
            if r.returncode == 0:
                sw["torchtitan"] = r.stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            pass
    return sw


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
    """Write result to results.jsonl, replacing any prior attempt with the same name.

    Atomic (temp file + rename): a requeue/kill during the write cannot truncate the
    results of earlier runs.
    """
    prior = [r for r in read_jsonl(path) if r.get("name") != res.get("name")]
    prior.append(res)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in prior))
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True, choices=SWEEPS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=int, default=600,
                    help="base seconds per run (startup/compile); the work-dependent part "
                         "is added from tokens/step (see --min-tps-per-gpu)")
    ap.add_argument("--min-tps-per-gpu", type=float, default=2500,
                    help="pessimistic tokens/s/GPU used to size each run's timeout")
    ap.add_argument("--warmup", type=int, default=5, help="steps to discard")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--only", default="", help="substring filter on run name")
    ap.add_argument("--max-nodes", type=int, default=int(os.environ.get("SLURM_JOB_NUM_NODES") or 1))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="rerun everything")
    ap.add_argument("--retry-timeouts", action="store_true", help="rerun TIMEOUT rows")
    ap.add_argument("--accept-stale-env", action="store_true",
                    help="keep rows produced by a different torch/NCCL/TorchTitan stack")
    ap.add_argument("--allow-socket", action="store_true",
                    help="do not mark multi-node runs that used NET/Socket as BAD_NET")
    ap.add_argument("--nsys", action="store_true", help="wrap ranks in nsys")
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rj = out / "results.jsonl"
    sw = {} if a.dry_run else current_sw()
    if sw:
        print("software:", json.dumps(sw))
    terminal = TERMINAL - ({"TIMEOUT"} if a.retry_timeouts else set())
    done, stale = set(), 0
    if not a.force:
        latest = {r["name"]: r for r in read_jsonl(rj) if "name" in r}
        for r in latest.values():
            if r.get("status") not in terminal:
                continue
            if sw and not a.accept_stale_env and r.get("sw") != sw:
                stale += 1
                continue
            done.add(r["name"])
    runs = [s for s in SWEEPS[a.sweep]() if a.only in s["name"] and s["nodes"] <= a.max_nodes]
    print(f"{len(runs)} configs x {a.repeats} repeats; {len(done)} already done"
          + (f"; {stale} rows from a different software stack will be rerun" if stale else ""))
    # Repeat is the OUTER loop: repeats of one config are spread over the job instead of
    # running back-to-back, so run-to-run network variation shows up in the spread.
    for r in range(a.repeats):
        for spec in runs:
            spec_r = dict(spec, name=spec["name"] + (f"_r{r}" if a.repeats > 1 else ""), repeat=r)
            if spec_r["name"] in done:
                continue
            timeout = auto_timeout(spec_r, a.timeout, a.min_tps_per_gpu)
            if a.dry_run:
                print(json.dumps(dict(spec_r, timeout_s=timeout))); continue
            res = run_one(spec_r, out, timeout, a.warmup,
                          extra_env={"NSYS": "1"} if a.nsys else None,
                          allow_socket=a.allow_socket, sw=sw)
            write_result(rj, res)
            print(f"[{res['status']:10}] {res['name']:40} tps/gpu={res.get('tps_per_gpu')} "
                  f"mfu={res.get('mfu')} peak={res.get('peak_alloc_gib_max_rank')} "
                  f"net={res.get('nccl_net')}", flush=True)


if __name__ == "__main__":
    main()
