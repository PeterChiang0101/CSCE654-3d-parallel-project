"""Fake Slurm, numactl, nvidia-smi, and TorchTitan CLI shims for opaque-box E2E tests."""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any


def _make_executable(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def create_fake_torchtitan(root: Path, python_bin: str) -> Path:
    """Create a fake TORCHTITAN_ROOT with run_train.sh, tokenizer dir, and stub torchtitan.train."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "tests/assets/tokenizer").mkdir(parents=True, exist_ok=True)
    tt_pkg = root / "torchtitan"
    tt_pkg.mkdir(parents=True, exist_ok=True)
    (tt_pkg / "__init__.py").write_text('"""Stub torchtitan package for E2E shims."""\n')

    # Minimal distributed.cuda_graph stub if needed when fake TORCHTITAN_ROOT shadows real one
    dist_pkg = tt_pkg / "distributed"
    dist_pkg.mkdir(parents=True, exist_ok=True)
    (dist_pkg / "__init__.py").write_text("")
    (dist_pkg / "cuda_graph.py").write_text(
        "def wrap_fwd_bwd_with_cuda_graph(fn, *a, **kw): return fn\n"
        "def wrap_with_cuda_graph(fn, *a, **kw): return fn\n"
    )

    train_py = '''"""Stub torchtitan.train module for opaque-box E2E tests."""
from __future__ import annotations
import gzip
import json
import os
import sys
import time
from pathlib import Path


def _write_chrome_trace(path: Path, n_steps: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    events = []
    t = 1000
    for idx in range(18, 18 + n_steps):
        events.append({
            "ph": "X", "cat": "user_annotation", "name": f"ProfilerStep#{idx}",
            "ts": t, "dur": 100000, "pid": 100, "tid": 100,
        })
        events.append({
            "ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel",
            "ts": t + 1000, "dur": 100, "pid": 100, "tid": 100,
            "args": {"correlation": idx * 10 + 1},
        })
        events.append({
            "ph": "X", "cat": "kernel", "name": "void gemm_kernel()",
            "ts": t + 2000, "dur": 40000, "pid": 0, "tid": 7,
            "args": {"correlation": idx * 10 + 1},
        })
        events.append({
            "ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel",
            "ts": t + 20000, "dur": 100, "pid": 100, "tid": 100,
            "args": {"correlation": idx * 10 + 2},
        })
        events.append({
            "ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce_RING_LL()",
            "ts": t + 21000, "dur": 30000, "pid": 0, "tid": 8,
            "args": {"correlation": idx * 10 + 2},
        })
        t += 120000
    with gzip.open(path, "wt") as f:
        json.dump({"traceEvents": events}, f)


def main() -> int:
    spec_path = os.environ.get("BENCH_SPEC")
    spec = json.loads(Path(spec_path).read_text()) if spec_path and Path(spec_path).exists() else {}
    run_dir = Path(os.environ.get("RUN_DIR") or spec.get("out_dir") or ".")
    run_dir.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", spec.get("nodes", 1) * spec.get("gpn", 1)))
    behavior = os.environ.get("SHIM_BEHAVIOR", "ok")
    steps = int(spec.get("steps", 20))
    pp = int(spec.get("pp", 1))
    pp_sched = spec.get("pp_schedule", "1F1B")
    loss_rank = ((world // pp) * (pp - 1)) if pp > 1 and pp_sched not in {"ZBVZeroBubble", "DualPipeV"} else 0

    if behavior == "hang":
        time.sleep(float(os.environ.get("SHIM_HANG_SECONDS", "30")))
        return 0

    if behavior == "error":
        print("[titan] NCCL INFO Using network AWS Libfabric")
        print(f"[rank{rank}]:[E1107 05:42:34.361] WorkNCCL.cpp:372 Operation timed out after 300282 ms")
        return 134

    if behavior == "oom":
        print("[titan] NCCL INFO Using network AWS Libfabric")
        if rank == 0:
            print("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB")
        total_gib = 39.4925537109375
        mf = float(spec.get("mem_fraction", 0.0) or 0.0)
        cap = total_gib * mf if mf > 0 else total_gib
        mem_file = run_dir / f"mem_rank{rank}.json"
        mem_file.write_text(json.dumps({
            "rank": rank,
            "max_allocated_gib": round(cap * 0.94, 4),
            "max_reserved_gib": round(cap * 0.96, 4),
            "device_name": "NVIDIA A100-SXM4-40GB",
            "total_memory_gib": total_gib,
            "torch_version": "2.16.0.dev20261028+cu132",
            "cuda_version": "13.2",
            "nccl_version": "2.32.3",
            "compile": bool(spec.get("compile", True)),
            "cudagraph": bool(spec.get("cudagraph", True)),
        }))
        return 1

    # Emit NCCL network line
    if behavior == "bad_net":
        print("nid001001:100:100 [0] NCCL INFO Using network Socket")
        print("nid001001:100:100 [0] NCCL INFO NET/Socket : Using [0]hsn0")
    else:
        print("nid001001:100:100 [0] NCCL version 2.32.3+cuda13.4")
        print("nid001001:100:100 [0] NCCL INFO Using network AWS Libfabric")

    if spec.get("cudagraph", True) or behavior == "cuda_graph_leak":
        print("[titan] 2026-11-18 00:00:01,000 - torchtitan.distributed.cuda_graph - INFO - Recorded CUDA graph forward_backward")

    if pp > 1:
        print(f"PP rank {rank} is building stage_idx {rank % pp} with modules ['layers.{rank % pp}']")

    base_tps = 5250 + rank * 10
    for s in range(1, steps + 1):
        loss = -1.0 if (pp > 1 and rank != loss_rank) else max(0.5, 12.3 - 0.05 * s)
        if behavior == "nan_loss" and s == steps:
            loss_str = "nan"
        else:
            loss_str = f"{loss:.5f}"
        print(
            f"[titan] 2026-11-18 00:00:0{s % 9},000 - torchtitan.observability.metrics - INFO - "
            f"step: {s:2d}  loss: {loss_str}  grad_norm: 0.5123  "
            f"memory: 12.99GiB(32.90%)  tps: {base_tps:,}  tflops: 43.17  mfu: 13.84%"
        )

    if spec.get("profile"):
        freq = int(spec.get("profile_freq", 20))
        out_dir = Path(spec.get("out_dir") or (run_dir / "titan_out"))
        _write_chrome_trace(out_dir / "profiling" / "traces" / f"iteration_{freq}" / f"rank{rank}_trace.json.gz")

    if not (behavior == "missing_mem_rank3" and rank == 3):
        if behavior == "mixed_hw" and rank >= world // 2:
            dev = "NVIDIA A100-SXM4-80GB"
            tot = 79.249755859375
        elif os.environ.get("SHIM_DEVICE_NAME"):
            dev = os.environ["SHIM_DEVICE_NAME"]
            tot = 79.249755859375 if "80GB" in dev else 39.4925537109375
        else:
            dev = "NVIDIA A100-SXM4-40GB"
            tot = 39.4925537109375
        (run_dir / f"mem_rank{rank}.json").write_text(json.dumps({
            "rank": rank,
            "max_allocated_gib": 5.58,
            "max_reserved_gib": 12.99,
            "device_name": dev,
            "total_memory_gib": tot,
            "torch_version": "2.16.0.dev20261028+cu132",
            "cuda_version": "13.2",
            "nccl_version": "2.32.3",
            "compile": bool(spec.get("compile", True)),
            "cudagraph": bool(spec.get("cudagraph", True)),
        }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
    (tt_pkg / "train.py").write_text(train_py)

    run_train_sh = f"""#!/bin/bash
set -e
exec {python_bin} - <<'PY'
import json, os, sys
spec = json.loads(open(os.environ["BENCH_SPEC"]).read())
ngpu = int(os.environ.get("NGPU", "1"))
pp = int(spec.get("pp", 1))
tp = int(spec.get("tp", 1))
prod = int(spec.get("dp_replicate", 1)) * max(int(spec.get("dp_shard", 1)), 1) * tp * pp
if int(spec.get("dp_shard", 1)) != -1 and prod != ngpu:
    sys.stderr.write(f"Invalid degree product {{prod}} != {{ngpu}}\\n")
    sys.exit(1)
if pp > 1:
    fpr = int(os.environ.get("FAKE_PP_RANK", "-1"))
    if not (0 <= fpr < pp):
        sys.stderr.write(f"Invalid FAKE_PP_RANK={{fpr}}\\n")
        sys.exit(1)
print(f"FAKE_VALIDATE_OK name={{spec.get('name')}} comm={{os.environ.get('COMM_BACKEND')}} ngpu={{ngpu}}")
PY
"""
    _make_executable(root / "run_train.sh", run_train_sh)
    return root


def create_slurm_shims(tmp_path: Path, python_bin: str) -> dict[str, Any]:
    """Create executable fake Slurm/system CLI shims in tmp_path/bin and a fake TORCHTITAN_ROOT."""
    bin_dir = tmp_path / "shim_bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    log_dir = tmp_path / "shim_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    tt_root = create_fake_torchtitan(tmp_path / "fake_torchtitan", python_bin)

    # 1. python shim: passes through to python_bin so `python` inside launch_titan.sh resolves consistently
    _make_executable(
        bin_dir / "python",
        f'#!/bin/bash\nexec "{python_bin}" "$@"\n',
    )

    # 2. scontrol shim: expands Slurm nodelists for `scontrol show hostnames <nodelist>`
    scontrol_py = f"""#!{python_bin}
import re, sys
if len(sys.argv) >= 4 and sys.argv[1] == "show" and sys.argv[2] == "hostnames":
    nl = sys.argv[3]
    m = re.match(r"^([a-zA-Z_-]+)\\[([^\\]]+)\\]$", nl)
    if m:
        prefix, body = m.group(1), m.group(2)
        hosts = []
        for part in body.split(","):
            if "-" in part:
                a, b = part.split("-", 1)
                w = len(a)
                for idx in range(int(a), int(b) + 1):
                    hosts.append(f"{{prefix}}{{idx:0{{w}}d}}")
            else:
                hosts.append(f"{{prefix}}{{part}}")
        print("\\n".join(hosts))
    else:
        print(nl)
"""
    _make_executable(bin_dir / "scontrol", scontrol_py)

    # 3. numactl shim: records bindings and executes remaining command (or exits 0 on `true`)
    numactl_py = f"""#!{python_bin}
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
binds = {{}}
cmd = []
i = 0
while i < len(args):
    a = args[i]
    if a.startswith("--cpunodebind="):
        binds["cpunodebind"] = a.split("=", 1)[1]
    elif a.startswith("--membind="):
        binds["membind"] = a.split("=", 1)[1]
    else:
        cmd = args[i:]
        break
    i += 1

log_dir = os.environ.get("SHIM_LOG_DIR")
if log_dir and cmd != ["true"]:
    lp = Path(log_dir) / "numactl_calls.jsonl"
    with lp.open("a") as f:
        f.write(json.dumps({{
            "local_rank": os.environ.get("LOCAL_RANK"),
            "rank": os.environ.get("RANK"),
            "binds": binds,
            "cmd": cmd,
        }}) + "\\n")

if not cmd:
    sys.exit(0)
if cmd == ["true"]:
    sys.exit(0)
os.execvp(cmd[0], cmd)
"""
    _make_executable(bin_dir / "numactl", numactl_py)

    # 4. srun shim: spawns N*gpn ranks running the target command (typically slurm/launch_titan.sh)
    srun_py = f"""#!{python_bin}
import json, os, signal, subprocess, sys
from pathlib import Path

_SRUN_VALUE_FLAGS = {{
    "-c", "--cpus-per-task", "--gpu-bind", "--cpu-bind", "--kill-on-bad-exit",
    "-t", "--time", "-q", "--qos", "-A", "--account", "-C", "--constraint",
    "-J", "--job-name", "-o", "--output", "-e", "--error", "--gpus",
    "--gpus-per-task", "--mem", "--mem-per-cpu", "--mem-per-gpu",
    "-w", "--nodelist", "-x", "--exclude", "--mpi", "--network", "--export",
    "-D", "--chdir", "-p", "--partition",
}}

args = sys.argv[1:]
nodes = 1
gpn = 1
ntasks_per_node = None
ntasks = None
cmd = []
i = 0
while i < len(args):
    a = args[i]
    if a == "--":
        cmd = args[i + 1:]
        break
    if a in ("-N", "--nodes") and i + 1 < len(args):
        nodes = int(args[i + 1]); i += 2
    elif a.startswith("--nodes="):
        nodes = int(a.split("=", 1)[1]); i += 1
    elif a.startswith("-N") and a[2:].isdigit():
        nodes = int(a[2:]); i += 1
    elif a in ("-n", "--ntasks") and i + 1 < len(args):
        ntasks = int(args[i + 1]); i += 2
    elif a.startswith("--ntasks="):
        ntasks = int(a.split("=", 1)[1]); i += 1
    elif a.startswith("-n") and a[2:].isdigit():
        ntasks = int(a[2:]); i += 1
    elif a == "--ntasks-per-node" and i + 1 < len(args):
        ntasks_per_node = int(args[i + 1]); i += 2
    elif a.startswith("--ntasks-per-node="):
        ntasks_per_node = int(a.split("=", 1)[1]); i += 1
    elif a == "--gpus-per-node" and i + 1 < len(args):
        gpn = int(args[i + 1]); i += 2
    elif a.startswith("--gpus-per-node="):
        gpn = int(a.split("=", 1)[1]); i += 1
    elif a.startswith("-c") and a[2:].isdigit():
        i += 1
    elif a in _SRUN_VALUE_FLAGS and i + 1 < len(args):
        i += 2
    elif a.startswith("-"):
        i += 1
    else:
        cmd = args[i:]
        break

if ntasks_per_node is None:
    ntasks_per_node = max(1, ntasks // max(1, nodes)) if ntasks is not None else 1
world = ntasks if (ntasks is not None and ntasks_per_node * nodes != ntasks) else (nodes * ntasks_per_node)
log_dir = os.environ.get("SHIM_LOG_DIR")
if log_dir:
    lp = Path(log_dir) / "srun_calls.jsonl"
    captured = {{k: v for k, v in os.environ.items() if k.startswith(("NCCL_", "FI_CXI_", "FI_MR_", "TORCH_", "MASTER_", "BENCH_", "RUN_DIR", "GPN", "NSYS"))}}
    with lp.open("a") as f:
        f.write(json.dumps({{"argv": sys.argv[1:], "nodes": nodes, "ntasks_per_node": ntasks_per_node, "gpn": gpn, "cmd": cmd, "env": captured}}) + "\\n")

if not cmd:
    sys.exit(0)

nodelist = f"nid[001001-{{1000 + nodes:06d}}]" if nodes > 1 else "nid001001"
procs = []

def _sig_handler(signum, frame):
    for p in procs:
        try:
            p.send_signal(signal.SIGKILL)
        except Exception:
            pass
    sys.exit(128 + signum)

signal.signal(signal.SIGINT, _sig_handler)
signal.signal(signal.SIGTERM, _sig_handler)

for rank in range(world):
    local_rank = rank % ntasks_per_node
    node_id = rank // ntasks_per_node
    env = dict(os.environ)
    env.update({{
        "SLURM_PROCID": str(rank),
        "SLURM_NTASKS": str(world),
        "SLURM_NNODES": str(nodes),
        "SLURM_NTASKS_PER_NODE": str(ntasks_per_node),
        "SLURM_LOCALID": str(local_rank),
        "SLURM_NODEID": str(node_id),
        "SLURM_STEP_ID": os.environ.get("SLURM_STEP_ID", "1"),
        "SLURM_STEP_NODELIST": nodelist,
        "SLURM_JOB_NODELIST": nodelist,
        "CUDA_VISIBLE_DEVICES": str(local_rank),
    }})
    procs.append(subprocess.Popen(cmd, env=env))

rcs = [p.wait() for p in procs]
nonzero = [rc for rc in rcs if rc != 0]
sys.exit(nonzero[0] if nonzero else 0)
"""
    _make_executable(bin_dir / "srun", srun_py)

    # 5. squeue shim
    squeue_py = f"""#!{python_bin}
import os, sys
out = os.environ.get("SHIM_SQUEUE_OUTPUT", "")
if out:
    print(out)
"""
    _make_executable(bin_dir / "squeue", squeue_py)

    # 6. scancel shim
    _make_executable(bin_dir / "scancel", "#!/bin/bash\nexit 0\n")

    # 7. sbatch & salloc shims
    sbatch_py = f"""#!{python_bin}
import json, os, sys
from pathlib import Path
log_dir = os.environ.get("SHIM_LOG_DIR")
if log_dir:
    with (Path(log_dir) / "sbatch_calls.jsonl").open("a") as f:
        f.write(json.dumps({{"argv": sys.argv[1:]}}) + "\\n")
print("Submitted batch job 999001")
"""
    _make_executable(bin_dir / "sbatch", sbatch_py)
    _make_executable(bin_dir / "salloc", sbatch_py.replace("Submitted batch job 999001", "salloc: Granted job allocation 999002"))

    # 8. nvidia-smi shim (supports --query-gpu=memory.total for slurm/sweep.sbatch HW guard)
    nvidia_smi_py = f"""#!{python_bin}
import os, sys

args = sys.argv[1:]
behavior = os.environ.get("SHIM_BEHAVIOR", "ok")
raw_mem = os.environ.get("SHIM_GPU_MEM_MIB", "").strip()
if behavior == "mixed_hw":
    node_id = int(os.environ.get("SLURM_NODEID") or os.environ.get("SLURM_PROCID") or 0)
    mem_vals = [81920 if node_id > 0 else 40960]
elif raw_mem:
    mem_vals = [int(x) for x in raw_mem.replace("\\\\n", "\\n").splitlines() if x.strip()]
elif "80GB" in os.environ.get("SHIM_DEVICE_NAME", ""):
    mem_vals = [81920]
else:
    mem_vals = [40960]

query_mem = any("memory.total" in a for a in args)
if query_mem:
    fmt = next((a.split("=", 1)[1] for a in args if a.startswith("--format=")), "")
    if "noheader" not in fmt:
        print("memory.total [MiB]")
    for mem_mib in mem_vals:
        print(f"{{mem_mib}}" if "nounits" in fmt or not fmt else f"{{mem_mib}} MiB")
else:
    dev_label = "NVIDIA A100-SXM4-80GB" if mem_vals[0] >= 70000 else "NVIDIA A100-SXM4-40GB"
    print(f"GPU 0: {{dev_label}} (UUID: GPU-00000000-0000-0000-0000-000000000000)")
"""
    _make_executable(bin_dir / "nvidia-smi", nvidia_smi_py)

    # 9. torchrun shim (protects direct run_sweep.py tests when SLURM_JOB_ID is unset)
    torchrun_py = f"""#!{python_bin}
import json, os, subprocess, sys
from pathlib import Path

args = sys.argv[1:]
nproc = 1
ranks_filter = None
target = []
i = 0
while i < len(args):
    a = args[i]
    if a == "-m":
        target = args[i:]
        break
    if a.startswith(("--nproc_per_node=", "--nproc-per-node=")):
        nproc = int(a.split("=", 1)[1]); i += 1
    elif a in ("--nproc_per_node", "--nproc-per-node") and i + 1 < len(args):
        nproc = int(args[i + 1]); i += 2
    elif a.startswith("--local-ranks-filter="):
        ranks_filter = {{int(x) for x in a.split("=", 1)[1].split(",") if x.strip()}}; i += 1
    elif a == "--local-ranks-filter" and i + 1 < len(args):
        ranks_filter = {{int(x) for x in args[i + 1].split(",") if x.strip()}}; i += 2
    elif a.startswith("-"):
        i += 1
    else:
        target = args[i:]
        break

log_dir = os.environ.get("SHIM_LOG_DIR")
if log_dir:
    with (Path(log_dir) / "torchrun_calls.jsonl").open("a") as f:
        f.write(json.dumps({{"argv": sys.argv[1:], "nproc": nproc, "target": target}}) + "\\n")

if not target:
    sys.exit(0)

procs = []
for rank in range(nproc):
    env = dict(os.environ)
    env.update({{
        "RANK": str(rank),
        "LOCAL_RANK": str(rank),
        "WORLD_SIZE": str(nproc),
        "LOCAL_WORLD_SIZE": str(nproc),
        "MASTER_ADDR": os.environ.get("MASTER_ADDR", "127.0.0.1"),
        "MASTER_PORT": os.environ.get("MASTER_PORT", "29500"),
    }})
    out_dst = None if (ranks_filter is None or rank in ranks_filter) else subprocess.DEVNULL
    procs.append(subprocess.Popen(["{python_bin}", *target], env=env, stdout=out_dst, stderr=out_dst))

rcs = [p.wait() for p in procs]
nonzero = [rc for rc in rcs if rc != 0]
sys.exit(nonzero[0] if nonzero else 0)
"""
    _make_executable(bin_dir / "torchrun", torchrun_py)

    def build_env(extra: dict[str, str] | None = None) -> dict[str, str]:
        env = dict(os.environ)
        env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
        env["TORCHTITAN_ROOT"] = str(tt_root)
        env["SHIM_LOG_DIR"] = str(log_dir)
        # Ensure fake torchtitan precedes real editable torchtitan in PYTHONPATH
        pp_parts = [str(tt_root)]
        if env.get("PYTHONPATH"):
            pp_parts.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = ":".join(pp_parts)
        if extra:
            env.update(extra)
        return env

    return {
        "bin_dir": bin_dir,
        "log_dir": log_dir,
        "torchtitan_root": tt_root,
        "build_env": build_env,
    }
