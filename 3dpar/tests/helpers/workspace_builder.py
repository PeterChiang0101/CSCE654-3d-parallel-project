"""Production-faithful synthetic workspace, JSONL, log, memory, and trace factories."""
from __future__ import annotations

import gzip
import importlib.util
import json
import os
import shutil
import sqlite3
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

DEFAULT_SW = {
    "torch": "2.16.0.dev20261028+cu132",
    "cuda": "13.2",
    "nccl": "2.32.3",
    "torchtitan": "c1522ec2372185b89e64c4a269a0b30a45e66227",
}

DEFAULT_NCCL_ENV_PHB = {
    "NCCL_NET": "AWS Libfabric",
    "NCCL_SOCKET_IFNAME": "hsn",
    "NCCL_NET_GDR_LEVEL": "PHB",
    "NCCL_CROSS_NIC": "1",
    "NCCL_DEBUG": "INFO",
    "NCCL_DEBUG_SUBSYS": "INIT,NET,ENV",
    "FI_CXI_DISABLE_HOST_REGISTER": "1",
    "FI_MR_CACHE_MONITOR": "userfaultfd",
    "FI_CXI_DEFAULT_CQ_SIZE": "131072",
    "FI_CXI_DEFAULT_TX_SIZE": "32768",
    "FI_CXI_RX_MATCH_MODE": "hybrid",
    "FI_CXI_RDZV_PROTO": "alt_read",
}

DEFAULT_NCCL_ENV_LOC = {**DEFAULT_NCCL_ENV_PHB, "NCCL_NET_GDR_LEVEL": "LOC"}


def _load_repo_sweeps():
    spec = importlib.util.spec_from_file_location("_repo_sweeps", REPO_ROOT / "driver/sweeps.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SWEEPS, mod.tokens_per_step


def make_spec(
    name: str,
    strategy: str = "ddp",
    nodes: int = 4,
    gpn: int = 1,
    seq_len: int = 2048,
    mbs: int = 2,
    steps: int = 20,
    cudagraph: bool = True,
    compile: bool = True,
    repeat: int | None = 0,
    out_dir: str = "titan_out",
    **extra: Any,
) -> dict[str, Any]:
    world = nodes * gpn
    d: dict[str, Any] = {
        "dp_replicate": 1,
        "dp_shard": 1,
        "tp": 1,
        "pp": 1,
        "steps": steps,
        "compile": compile,
        "cudagraph": cudagraph,
        "seq_len": seq_len,
        "mbs": mbs,
        "global_tokens": 32 * seq_len,
        "strategy": strategy,
        "nodes": nodes,
        "gpn": gpn,
        "topo": f"{nodes}x{gpn}",
        "name": name,
        "out_dir": out_dir,
    }
    if repeat is not None:
        d["repeat"] = repeat
    if strategy == "ddp":
        d["dp_replicate"] = world
    elif strategy == "fsdp":
        d["dp_shard"] = world
    elif strategy == "tp":
        d["tp"] = world
    elif strategy == "pp":
        d["pp"] = world
        d["pp_microbatches"] = extra.pop("pp_microbatches", world)
    elif strategy == "single":
        pass
    d.update(extra)
    return d


def make_mem_rank(
    rank: int,
    device_name: str = "NVIDIA A100-SXM4-40GB",
    total_memory_gib: float | None = None,
    max_allocated_gib: float = 5.58,
    max_reserved_gib: float = 12.99,
    compile: bool = True,
    cudagraph: bool = True,
) -> dict[str, Any]:
    if total_memory_gib is None:
        total_memory_gib = 79.249755859375 if "80GB" in device_name else 39.4925537109375
    return {
        "rank": rank,
        "max_allocated_gib": max_allocated_gib,
        "max_reserved_gib": max_reserved_gib,
        "device_name": device_name,
        "total_memory_gib": total_memory_gib,
        "torch_version": DEFAULT_SW["torch"],
        "cuda_version": DEFAULT_SW["cuda"],
        "nccl_version": DEFAULT_SW["nccl"],
        "compile": compile,
        "cudagraph": cudagraph,
    }


def make_step_env(
    host: str = "nid002685",
    slurm_job_id: str = "60887205",
    slurm_step_id: str = "2",
    nodelist: str = "nid[002685,002788,002833,002881]",
    nccl_env: dict[str, str] | None = None,
    numa_prefix: str = "numactl --cpunodebind=3 --membind=3",
) -> dict[str, Any]:
    return {
        "host": host,
        "slurm_job_id": slurm_job_id,
        "slurm_step_id": slurm_step_id,
        "job_nodelist": nodelist,
        "step_nodelist": nodelist,
        "nodeid": "0",
        "localid": "0",
        "cuda_visible_devices": "0",
        "numa_prefix": numa_prefix,
        "cpu_affinity": list(range(48, 128)),
        "nccl_env": dict(nccl_env or DEFAULT_NCCL_ENV_LOC),
    }


def make_rank_log(
    rank: int = 0,
    steps: int = 20,
    tps: int = 5251,
    mfu: str = "13.84",
    nccl_net: str | None = "AWS Libfabric",
    cuda_graph: bool = True,
    oom: bool = False,
    oom_warning_only: bool = False,
    watchdog_ms: int | None = None,
    flight_recorder_timeout: bool = False,
    comm_name: str = "mesh_dp_shard:e61b37d2",
    socket_seen: bool = False,
    ansi: bool = False,
    duplicate_neg1_loss: bool = False,
    pp_stage: int | None = None,
    nan_final: bool = False,
    static_triton: bool = False,
) -> str:
    lines: list[str] = []
    if nccl_net:
        lines.append(f"nid002685:100:100 [{rank}] NCCL version 2.32.3+cuda13.4")
        lines.append(f"nid002685:100:100 [{rank}] NCCL INFO Using network {nccl_net}")
    if socket_seen:
        lines.append(f"nid002685:100:100 [{rank}] NCCL INFO NET/Socket : Using [0]hsn0")
    lines.append(f"nid002685:100:100 [{rank}] NCCL INFO Comm config Comm name set to {comm_name}")
    lines.append(f"nid002685:100:100 [{rank}] NCCL INFO Connected all rings, use ring PXN 0 GDR 1")
    if pp_stage is not None:
        lines.append(f"PP rank {rank} is building stage_idx {pp_stage} with modules ['layers.{pp_stage * 4}', 'layers.{pp_stage * 4 + 1}']")
    if cuda_graph:
        lines.append("[titan] 2026-11-18 00:00:01,000 - torchtitan.distributed.cuda_graph - INFO - Recorded CUDA graph forward_backward")
    if oom_warning_only:
        lines.append("WARN: approaching out of memory threshold, continuing safely")
    for s in range(1, steps + 1):
        loss = max(0.5, 12.3 - 0.04 * s)
        loss_s = "nan" if (nan_final and s == steps) else f"{loss:.5f}"
        if duplicate_neg1_loss:
            lines.append(
                f"[titan] 2026-11-18 00:00:02,000 - torchtitan.observability.metrics - INFO - "
                f"step: {s:2d}  loss: -1.00000  grad_norm: 0.5000  memory: 12.99GiB(32.90%)  tps: {tps:,}  tflops: 43.17  mfu: {mfu}%"
            )
        line = (
            f"[titan] 2026-11-18 00:00:02,000 - torchtitan.observability.metrics - INFO - "
            f"step: {s:2d}  loss: {loss_s}  grad_norm: 0.6082  memory: 12.99GiB(32.90%)  tps: {tps:,}  tflops: 43.17  mfu: {mfu}%"
        )
        if ansi:
            line = f"\x1b[32m{line}\x1b[0m"
        lines.append(line)
    if oom:
        lines.append("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB")
    if watchdog_ms is not None:
        lines.append(
            f"[rank{rank}]:[E1107 05:42:34.361809823 WorkNCCL.cpp:372] [TC][rank={rank}][name=0] Operation timed out after {watchdog_ms} ms"
        )
    if flight_recorder_timeout:
        lines.append(
            f"[rank{rank}]:[E1107 05:42:34.364506776 FlightRecorderHook.cpp:600] FlightRecorderHook: dumping trace on collective failure"
        )
        lines.append(
            f"[rank{rank}]:[E1107 05:42:49.364997695 FlightRecorderHook.cpp:656] FlightRecorderHook: trace dump did not finish within 15000 ms, retrying without"
        )
    if static_triton:
        lines.append('File "/pscratch/sd/y/yihsinch/venv-3dpar/lib/python3.13/site-packages/torch/_inductor/runtime/static_triton_launcher.py", line 275 in load_kernel')
    return "\n".join(lines) + "\n"


def make_results_row(
    spec: dict[str, Any],
    status: str = "OK",
    rc: int = 0,
    timed_out: bool = False,
    tps_per_gpu: float | None = 5251.0,
    mfu: float | None = 13.84,
    final_loss: float | None = None,
    loss_curve: list[float] | None = None,
    nccl_net: list[str] | None = None,
    nccl_socket_seen: bool = False,
    cuda_graph: bool | None = None,
    device_name: str | None = "NVIDIA A100-SXM4-40GB",
    total_memory_gib: float | None = None,
    peak_alloc_gib_max_rank: float | None = 5.58,
    peak_reserved_gib_max_rank: float | None = 12.99,
    step_env: dict[str, Any] | None = None,
    sw: dict[str, str] | None = None,
    slurm_job: str | None = "61110001",
    tokens_per_step_val: int | None = None,
    pp_split: dict[str, Any] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    world = int(spec["nodes"]) * int(spec["gpn"])
    steps = int(spec.get("steps", 20))
    warmup = 5
    dp_rep = int(spec.get("dp_replicate", 1))
    dp_sh = int(spec.get("dp_shard", 1))
    dp_impl = (
        "hsdp"
        if dp_rep > 1 and dp_sh > 1
        else {"ddp": "fsdp2_replicate_only", "fsdp": "fsdp2_shard"}.get(spec.get("strategy"), "n/a")
    )
    if total_memory_gib is None and device_name is not None:
        total_memory_gib = 79.25 if "80GB" in device_name else 39.49
    curve = (
        list(loss_curve)
        if loss_curve is not None
        else [round(12.3 - 0.04 * i, 5) for i in range(1, steps + 1)]
    )
    row: dict[str, Any] = dict(spec)
    row.setdefault("repeat", 0)
    row.update(
        {
            "status": status,
            "rc": rc,
            "timed_out": timed_out,
            "timeout_s": 600,
            "wall_s": 28.4,
            "world": world,
            "tokens_per_step": int(tokens_per_step_val or spec.get("global_tokens", 65536)),
            "nodelist": "nid[002685,002788,002833,002881]" if int(spec["nodes"]) > 1 else "nid002685",
            "slurm_job": slurm_job,
            "sw": dict(sw or DEFAULT_SW),
            "dp_impl": dp_impl,
            "n_steady": world * max(0, steps - warmup) if status == "OK" else 0,
            "cuda_graph": bool(spec.get("cudagraph", True)) if cuda_graph is None else cuda_graph,
            "nccl_runtime": ["2.32.3+cuda13.4"],
            "nccl_net": ["AWS Libfabric"] if nccl_net is None else nccl_net,
            "nccl_socket_seen": nccl_socket_seen,
            "step_env": dict(step_env) if step_env is not None else make_step_env(
                nodelist="nid[002685,002788,002833,002881]" if int(spec["nodes"]) > 1 else "nid002685",
                nccl_env=DEFAULT_NCCL_ENV_LOC if int(spec["nodes"]) > 1 else DEFAULT_NCCL_ENV_PHB,
            ),
        }
    )

    if status == "OK":
        row["n_logged_steps"] = world * steps
        row["n_ranks_logged"] = world
        row["tps_per_gpu"] = tps_per_gpu
        row["tflops_per_gpu"] = 43.17
        row["mfu"] = mfu
        row["global_tps"] = (tps_per_gpu * world) if tps_per_gpu is not None else None
        row["final_loss"] = curve[-1] if (final_loss is None and curve) else final_loss
        row["loss_curve"] = curve
        pp_deg = int(spec.get("pp", 1))
        if pp_split is not None:
            row["pp_split"] = pp_split
        elif spec.get("strategy") == "pp" or pp_deg > 1:
            if pp_deg == 2:
                stage_layers = [8, 8]
            elif pp_deg == 4:
                stage_layers = [4, 5, 4, 3]
            elif pp_deg == 8:
                stage_layers = [2, 3, 2, 2, 2, 2, 2, 1]
            else:
                base_l, rem_l = divmod(16, max(1, pp_deg))
                stage_layers = [base_l + (1 if s < rem_l else 0) for s in range(max(1, pp_deg))]
            ranks_per_stage = max(1, world // max(1, pp_deg))
            row["pp_split"] = {
                str(r): {str(r // ranks_per_stage): {"n_layers": stage_layers[(r // ranks_per_stage) % len(stage_layers)]}}
                for r in range(world)
            }
    else:
        row["failure_reason"] = {
            "OOM": "CUDA out of memory in rank log",
            "TIMEOUT": "exceeded 600s",
            "ERROR": f"process exit code {rc}",
            "NO_METRICS": "no step logged after warmup=5",
            "BAD_NET": "multi-node NCCL used TCP sockets",
        }.get(status, f"status={status}")

    if device_name is not None:
        row["device_name"] = device_name
    if total_memory_gib is not None:
        row["total_memory_gib"] = total_memory_gib
    if peak_alloc_gib_max_rank is not None:
        row["peak_alloc_gib_max_rank"] = peak_alloc_gib_max_rank
        row["peak_alloc_gib_per_rank"] = {str(r): round(peak_alloc_gib_max_rank, 2) for r in range(world)}
    if peak_reserved_gib_max_rank is not None:
        row["peak_reserved_gib_max_rank"] = peak_reserved_gib_max_rank
    row.update(extra)
    return row


def make_chrome_trace_gz(
    path: Path,
    n_steps: int = 2,
    gpu_user_annotations_per_step: int = 7,
    step_dur_us: int = 1_000_000,
    comp_dur_us: int = 500_000,
    coll_dur_us: int = 200_000,
    p2p_dur_us: int = 0,
    d2d_dur_us: int = 0,
    overlap_us: int = 100_000,
    include_correlations: bool = True,
    empty: bool = False,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if empty:
        events: list[dict[str, Any]] = []
    else:
        events = []
        t = 10_000
        corr = 1
        for k in range(n_steps):
            step_name = f"ProfilerStep#{18 + k}"
            events.append({
                "ph": "X", "cat": "user_annotation", "name": step_name,
                "ts": t, "dur": step_dur_us, "pid": 780802, "tid": 780802,
            })
            for g in range(gpu_user_annotations_per_step):
                events.append({
                    "ph": "X", "cat": "gpu_user_annotation", "name": step_name,
                    "ts": t + 100, "dur": int(step_dur_us * 0.9), "pid": 0, "tid": 7 + g,
                })
            c_id = corr if include_correlations else None
            corr += 1
            rt_comp: dict[str, Any] = {
                "ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel",
                "ts": t + 500, "dur": 50, "pid": 780802, "tid": 780802,
            }
            kn_comp: dict[str, Any] = {
                "ph": "X", "cat": "kernel", "name": "void cutlass_gemm()",
                "ts": t + 1000, "dur": comp_dur_us, "pid": 0, "tid": 7,
            }
            if c_id is not None:
                rt_comp["args"] = {"correlation": c_id}
                kn_comp["args"] = {"correlation": c_id}
            events.extend([rt_comp, kn_comp])

            if coll_dur_us > 0:
                c_id = corr if include_correlations else None
                corr += 1
                comm_start = t + 1000 + max(0, comp_dur_us - overlap_us)
                rt_coll: dict[str, Any] = {
                    "ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel",
                    "ts": t + 600, "dur": 50, "pid": 780802, "tid": 780802,
                }
                kn_coll: dict[str, Any] = {
                    "ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce_RING_LL()",
                    "ts": comm_start, "dur": coll_dur_us, "pid": 0, "tid": 8,
                }
                if c_id is not None:
                    rt_coll["args"] = {"correlation": c_id}
                    kn_coll["args"] = {"correlation": c_id}
                events.extend([rt_coll, kn_coll])

            if p2p_dur_us > 0:
                c_id = corr if include_correlations else None
                corr += 1
                p2p_start = t + 1000 + comp_dur_us
                rt_p2p: dict[str, Any] = {
                    "ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel",
                    "ts": t + 700, "dur": 50, "pid": 780802, "tid": 780802,
                }
                kn_p2p: dict[str, Any] = {
                    "ph": "X", "cat": "kernel", "name": "ncclDevKernel_SendRecv()",
                    "ts": p2p_start, "dur": p2p_dur_us, "pid": 0, "tid": 9,
                }
                if c_id is not None:
                    rt_p2p["args"] = {"correlation": c_id}
                    kn_p2p["args"] = {"correlation": c_id}
                events.extend([rt_p2p, kn_p2p])

            if d2d_dur_us > 0:
                c_id = corr if include_correlations else None
                corr += 1
                rt_d2d: dict[str, Any] = {
                    "ph": "X", "cat": "cuda_runtime", "name": "cudaMemcpyAsync",
                    "ts": t + 800, "dur": 50, "pid": 780802, "tid": 780802,
                }
                kn_d2d: dict[str, Any] = {
                    "ph": "X", "cat": "gpu_memcpy", "name": "Memcpy DtoD (Device -> Device)",
                    "ts": t + 2000 + comp_dur_us, "dur": d2d_dur_us, "pid": 0, "tid": 10,
                }
                if c_id is not None:
                    rt_d2d["args"] = {"correlation": c_id}
                    kn_d2d["args"] = {"correlation": c_id}
                events.extend([rt_d2d, kn_d2d])

            t += step_dur_us + 50_000

    with gzip.open(path, "wt") as f:
        json.dump({"schemaVersion": 1, "traceEvents": events}, f)
    return path


def make_nsys_sqlite(
    path: Path,
    comp_intervals_ns: list[tuple[int, int]] | None = None,
    coll_intervals_ns: list[tuple[int, int]] | None = None,
    p2p_intervals_ns: list[tuple[int, int]] | None = None,
    d2d_intervals_ns: list[tuple[int, int]] | None = None,
    missing_kernel_table: bool = False,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(str(path))
    cur = conn.cursor()
    if missing_kernel_table:
        cur.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
        conn.commit()
        conn.close()
        return path

    cur.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
    cur.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, shortName INTEGER)")
    cur.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, end INTEGER, copyKind INTEGER)")
    cur.executemany(
        "INSERT INTO StringIds (id, value) VALUES (?, ?)",
        [(1, "cutlass_gemm"), (2, "ncclDevKernel_AllReduce"), (3, "ncclDevKernel_SendRecv")],
    )
    for s, e in comp_intervals_ns or [(1_000_000, 501_000_000)]:
        cur.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, 1)", (s, e))
    for s, e in coll_intervals_ns or [(400_000_000, 600_000_000)]:
        cur.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, 2)", (s, e))
    for s, e in p2p_intervals_ns or []:
        cur.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, 3)", (s, e))
    for s, e in d2d_intervals_ns or []:
        cur.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, 8)", (s, e))
    conn.commit()
    conn.close()
    return path


def _write_run_dir(
    sweep_dir: Path,
    row: dict[str, Any],
    spec_dict: dict[str, Any],
    rank_logs: bool = False,
    write_mem: bool = True,
    write_step_env: bool = True,
    write_traces: bool = False,
    trace_count: int | None = None,
    cuda_graph_in_log: bool | None = None,
    mtime_epoch: float | None = None,
) -> Path:
    rdir = sweep_dir / row["name"]
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "spec.json").write_text(json.dumps(spec_dict))
    world = int(row.get("world", int(row["nodes"]) * int(row["gpn"])))

    if write_step_env and "step_env" in row:
        (rdir / "step_env_rank0.json").write_text(json.dumps(row["step_env"]))

    cg_log = row.get("cuda_graph", True) if cuda_graph_in_log is None else cuda_graph_in_log
    if rank_logs:
        for r in range(world):
            if row["status"] == "OK":
                log_txt = make_rank_log(
                    rank=r,
                    steps=int(row.get("steps", 20)),
                    tps=int(row.get("tps_per_gpu") or 5251),
                    cuda_graph=bool(cg_log),
                )
            elif row["status"] == "OOM":
                log_txt = make_rank_log(rank=r, steps=0, oom=True, cuda_graph=False)
            else:
                log_txt = make_rank_log(
                    rank=r, steps=0, cuda_graph=False, watchdog_ms=300282, flight_recorder_timeout=True
                )
            (rdir / f"rank{r}.log").write_text(log_txt)

    if write_mem and row["status"] in ("OK", "OOM"):
        for r in range(world):
            dev = row.get("device_name") or "NVIDIA A100-SXM4-40GB"
            m = make_mem_rank(
                rank=r,
                device_name=dev,
                max_allocated_gib=float(row.get("peak_alloc_gib_max_rank") or 5.58),
                max_reserved_gib=float(row.get("peak_reserved_gib_max_rank") or 12.99),
                compile=bool(row.get("compile", True)),
                cudagraph=bool(row.get("cudagraph", True)),
            )
            (rdir / f"mem_rank{r}.json").write_text(json.dumps(m))

    if write_traces and row["status"] == "OK":
        freq = int(row.get("profile_freq", 20))
        tdir = rdir / "titan_out" / "profiling" / "traces" / f"iteration_{freq}"
        cnt = world if trace_count is None else trace_count
        pp = int(row.get("pp", 1))
        m_pp = int(row.get("pp_microbatches", 1))
        if pp > 1:
            theo_bubble = (pp - 1) / (m_pp + pp - 1)
            comp_dur = int(1_000_000 * (1.0 - theo_bubble) * 0.9)
            p2p_dur = int(1_000_000 * (1.0 - theo_bubble) * 0.1)
        else:
            comp_dur = 500_000
            p2p_dur = 0
        for r in range(cnt):
            make_chrome_trace_gz(
                tdir / f"rank{r}_trace.json.gz",
                n_steps=2,
                gpu_user_annotations_per_step=7,
                step_dur_us=1_000_000,
                comp_dur_us=comp_dur,
                coll_dur_us=200_000 if pp == 1 else 0,
                p2p_dur_us=p2p_dur,
                overlap_us=100_000,
            )

    if mtime_epoch is not None:
        for p in rdir.rglob("*"):
            os.utime(p, (mtime_epoch, mtime_epoch))
        os.utime(rdir, (mtime_epoch, mtime_epoch))
    return rdir


def _copy_fixed_analysis_and_scripts(ws: Path) -> None:
    """Populate ws/{analysis,driver,slurm,titan_recipes} with passing scripts for self-contained Tier 4 checks."""
    for sub in ("driver", "analysis", "slurm", "titan_recipes", "env"):
        (ws / sub).mkdir(parents=True, exist_ok=True)

    shutil.copy2(REPO_ROOT / "analysis/aggregate.py", ws / "analysis/aggregate.py")
    audit_src = REPO_ROOT / "analysis/audit_results.py"
    if audit_src.exists():
        shutil.copy2(audit_src, ws / "analysis/audit_results.py")
    shutil.copy2(REPO_ROOT / "driver/sweeps.py", ws / "driver/sweeps.py")

    to_src = (REPO_ROOT / "analysis/trace_overlap.py").read_text()
    if 'e.get("cat") == "user_annotation"' not in to_src:
        old = (
            '    step_evs = sorted(\n'
            '        (e for e in ev\n'
            '         if e.get("ph") == "X" and e.get("dur", 0) > 0\n'
            '         and str(e.get("name", "")).startswith("ProfilerStep#")),\n'
            '        key=lambda e: e["ts"],\n'
            '    )'
        )
        new = (
            '    _raw_steps = sorted(\n'
            '        (e for e in ev\n'
            '         if e.get("ph") == "X" and e.get("dur", 0) > 0\n'
            '         and e.get("cat") == "user_annotation"\n'
            '         and str(e.get("name", "")).startswith("ProfilerStep#")),\n'
            '        key=lambda e: e["ts"],\n'
            '    )\n'
            '    _seen_steps = set()\n'
            '    step_evs = []\n'
            '    for _se in _raw_steps:\n'
            '        if _se["name"] not in _seen_steps:\n'
            '            _seen_steps.add(_se["name"])\n'
            '            step_evs.append(_se)'
        )
        to_src = to_src.replace(old, new)
    (ws / "analysis/trace_overlap.py").write_text(to_src)

    bench_src = (REPO_ROOT / "titan_recipes/bench.py").read_text()
    if "disable_cuda_graphs" not in bench_src:
        bench_src = bench_src.replace(
            '        training=TrainingConfig(\n',
            '        training=TrainingConfig(\n            disable_cuda_graphs=not s.cudagraph,\n',
        )
    (ws / "titan_recipes/bench.py").write_text(bench_src)

    shutil.copy2(REPO_ROOT / "driver/run_sweep.py", ws / "driver/run_sweep.py")

    (ws / "slurm/sweep.sbatch").write_text(
        "#!/bin/bash\n#SBATCH -A m5421_g\n#SBATCH -C gpu&hbm40g\n#SBATCH -q interactive\n#SBATCH -t 02:00:00\n#SBATCH --gpus-per-node=4\n"
    )
    (ws / "slurm/test_collectives.sbatch").write_text(
        "#!/bin/bash\n#SBATCH -A m5421_g\n#SBATCH -C gpu&hbm40g\n#SBATCH -q debug\n#SBATCH -t 00:30:00\n#SBATCH -N 4\n#SBATCH --gpus-per-node=4\n"
    )
    (ws / "slurm/rerun_failing.sbatch").write_text(
        "#!/bin/bash\n#SBATCH -A m5421_g\n#SBATCH -C gpu&hbm40g\n#SBATCH -q interactive\n#SBATCH -t 02:00:00\n#SBATCH -N 4\n#SBATCH --gpus-per-node=4\n"
    )
    (ws / "slurm/commbench.sbatch").write_text(
        "#!/bin/bash\n#SBATCH -A m5421_g\n#SBATCH -C gpu&hbm40g\n#SBATCH -q debug\n#SBATCH -t 00:30:00\n#SBATCH --gpus-per-node=4\n"
    )
    (ws / "slurm/launch_titan.sh").write_text(
        (REPO_ROOT / "slurm/launch_titan.sh").read_text()
        + "\nexport TORCH_INCLUDE_STACK_TRACE=0\nexport TORCH_FR_DUMP_ON_TIMEOUT=1\n"
    )


def _canonical_specs_map():
    SWEEPS, tokens_per_step = _load_repo_sweeps()
    dirs = {
        "smoke_40gb": ("smoke", "40gb", 1, None),
        "p0_40gb": ("phase0_baseline", "40gb", 1, None),
        "p0_80gb": ("phase0_baseline", "80gb", 1, None),
        "p6_40gb": ("phase6_profile", "40gb", 1, None),
        "h8_40gb": ("hybrid8", "40gb", 1, None),
    }
    for strat in ("ddp", "fsdp", "tp", "pp"):
        for hw in ("40gb", "80gb"):
            reps = 3 if hw == "40gb" else 1
            dirs[f"p2_{strat}_{hw}"] = ("phase2_intra", hw, reps, lambda s, st=strat: s["strategy"] == st)
    for topo in ("1x4", "2x2", "4x1"):
        dirs[f"p3_{topo}_40gb"] = ("phase3_topology", "40gb", 3, lambda s, tp=topo: s["topo"] == tp)
    for n in (1, 2, 4):
        for hw in ("40gb", "80gb"):
            dirs[f"p4w_n{n}_{hw}"] = ("phase4_weak", hw, 1, lambda s, nn=n: s["nodes"] == nn)
            dirs[f"p4s_n{n}_{hw}"] = ("phase4_strong", hw, 1, lambda s, nn=n: s["nodes"] == nn)
    for seq in (2048, 8192, 16384):
        for hw in ("40gb", "80gb"):
            dirs[f"p5_s{seq}_{hw}"] = ("phase5_memory", hw, 1, lambda s, sq=seq: s["seq_len"] == sq)
    return dirs, SWEEPS, tokens_per_step


def build_passing_workspace(root: Path) -> Path:
    """Create a complete synthetic 3dpar workspace passing AC1..AC6 and analysis/audit_results.py."""
    ws = root / "passing_ws"
    ws.mkdir(parents=True, exist_ok=True)
    _copy_fixed_analysis_and_scripts(ws)

    results = ws / "results"
    results.mkdir(parents=True, exist_ok=True)

    t_verify = 1_700_000_000.0
    t_bench = 1_700_010_000.0

    # 1. Pre-benchmark verification in results/collective_tests (AC2)
    ct_dir = results / "collective_tests"
    ct_dir.mkdir(parents=True, exist_ok=True)
    ct_spec_ddp = make_spec("p3_ddp_4x1_s2048__gdrloc", "ddp", 4, 1, 2048, repeat=None, out_dir=str(ct_dir / "p3_ddp_4x1_s2048__gdrloc/titan_out"))
    ct_spec_hsdp = make_spec("p3_hsdp_4x1_s2048__gdrloc", "hybrid", 4, 1, 2048, dp_replicate=2, dp_shard=2, repeat=None, out_dir=str(ct_dir / "p3_hsdp_4x1_s2048__gdrloc/titan_out"))
    ct_rows = [
        make_results_row(
            ct_spec_ddp,
            tps_per_gpu=5100.0,
            step_env=make_step_env(slurm_job_id="61100001", nccl_env=DEFAULT_NCCL_ENV_LOC),
            slurm_job="61100001",
            variant="gdrloc",
            base_config="p3_ddp_4x1_s2048",
        ),
        make_results_row(
            ct_spec_hsdp,
            tps_per_gpu=5300.0,
            step_env=make_step_env(slurm_job_id="61100001", nccl_env=DEFAULT_NCCL_ENV_LOC),
            slurm_job="61100001",
            variant="gdrloc",
            base_config="p3_hsdp_4x1_s2048",
        ),
    ]
    (ct_dir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ct_rows))
    _write_run_dir(ct_dir, ct_rows[0], ct_spec_ddp, rank_logs=True, mtime_epoch=t_verify)
    _write_run_dir(ct_dir, ct_rows[1], ct_spec_hsdp, rank_logs=True, mtime_epoch=t_verify)
    os.utime(ct_dir / "results.jsonl", (t_verify, t_verify))

    # 2. All 32 canonical directories matching driver/sweeps.py and analysis/audit_results.py
    dirs_map, SWEEPS, tokens_per_step = _canonical_specs_map()
    for dname, (sweep_name, hw, repeats, pred) in sorted(dirs_map.items()):
        sdir = results / dname
        sdir.mkdir(parents=True, exist_ok=True)
        dev_name = "NVIDIA A100-SXM4-80GB" if hw == "80gb" else "NVIDIA A100-SXM4-40GB"
        tot_gib = 79.25 if hw == "80gb" else 39.49
        specs = list(SWEEPS[sweep_name]())
        if pred is not None:
            specs = [s for s in specs if pred(s)]

        rows = []
        for base_spec in specs:
            for r in range(repeats):
                run_name = f"{base_spec['name']}_r{r}" if repeats > 1 else base_spec["name"]
                rdir = sdir / run_name
                spec_d = dict(base_spec, name=run_name, repeat=r, out_dir=str(rdir / "titan_out"))
                toks = tokens_per_step(spec_d)
                strat = spec_d["strategy"]
                seq = int(spec_d["seq_len"])
                is_p6_oom = (dname == "p6_40gb" and strat == "ddp" and seq == 16384 and spec_d["topo"] in ("1x4", "2x2"))
                is_p5_oom = (dname == "p5_s8192_40gb" and run_name == "p5_fsdp_f0.35_s8192")
                if is_p6_oom:
                    row = make_results_row(
                        spec_d,
                        status="OOM",
                        rc=1,
                        tps_per_gpu=None,
                        mfu=None,
                        final_loss=None,
                        device_name=dev_name,
                        total_memory_gib=tot_gib,
                        peak_alloc_gib_max_rank=37.58,
                        peak_reserved_gib_max_rank=37.99,
                        cuda_graph=False,
                        tokens_per_step_val=toks,
                    )
                    _write_run_dir(sdir, row, spec_d, rank_logs=True, write_traces=False)
                elif is_p5_oom:
                    row = make_results_row(
                        spec_d,
                        status="OOM",
                        rc=1,
                        tps_per_gpu=None,
                        mfu=None,
                        final_loss=None,
                        device_name=dev_name,
                        total_memory_gib=tot_gib,
                        peak_alloc_gib_max_rank=5.8,
                        peak_reserved_gib_max_rank=13.83,
                        cuda_graph=False,
                        tokens_per_step_val=toks,
                    )
                    _write_run_dir(sdir, row, spec_d, rank_logs=True, write_traces=False)
                else:
                    base_tps = 16000.0 if strat == "single" else (9700.0 if strat == "pp" else (3400.0 if strat == "tp" else 5250.0))
                    if hw == "80gb":
                        base_tps += 300.0
                    tps = base_tps + r * 15.0
                    mfu = 42.0 if strat == "single" else (9.0 if strat == "tp" else 14.5)
                    row = make_results_row(
                        spec_d,
                        status="OK",
                        tps_per_gpu=tps,
                        mfu=mfu,
                        device_name=dev_name,
                        total_memory_gib=tot_gib,
                        cuda_graph=bool(spec_d.get("cudagraph", True)),
                        tokens_per_step_val=toks,
                    )
                    need_traces = bool(spec_d.get("profile"))
                    need_logs = dname in ("p3_4x1_40gb", "p6_40gb")
                    _write_run_dir(
                        sdir,
                        row,
                        spec_d,
                        rank_logs=need_logs,
                        write_traces=need_traces,
                        cuda_graph_in_log=bool(spec_d.get("cudagraph", True)),
                        mtime_epoch=t_bench if dname == "p3_4x1_40gb" else None,
                    )
                rows.append(row)
        (sdir / "results.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))

    # 3. AUDIT_SUMMARY.md (AC1 + AC5)
    (ws / "AUDIT_SUMMARY.md").write_text(
        """# 3dpar Results Audit & Root-Cause Summary

## Checks Performed
- JSONL syntax & schema integrity across all `results/*/results.jsonl`
- Hardware purity (`mem_rank*.json`, `40GB` vs `80GB`) and software stack uniformity
- Transport consistency (`AWS Libfabric`, `NCCL_NET_GDR_*`), `cudagraph` fidelity, OOM telemetry, repeat CV, outliers, orphan directories, and profiler traces

## Root Cause of 4x1 DDP & HSDP `ERROR` Runs (AC1)
- Affected runs: `results/p3_4x1_40gb` (12 `ERROR` rows: `p3_ddp_4x1_*`, `p3_hsdp_4x1_*`) and `results/p6_40gb` (2 `ERROR` rows: `p6_ddp_4x1_s2048`, `p6_ddp_4x1_s16384`).
- Slurm job evidence: jobs `60887205`, `60990968`, and `61025904`; `step_env_rank0.json` shows `NCCL_NET_GDR_LEVEL=PHB` (`GDR 1` in `rank*.log`).
- Root cause: `driver/run_sweep.py` multi-node transport guard only matched `(tp > 1 or pp > 1)`, omitting `ddp` (`dp_replicate=4`) and `hsdp` (`dp_replicate=2, dp_shard=2`). Ranks hit `WorkNCCL` watchdog timeouts (`300s` / `600s` / `100s` after step 1) and `FlightRecorderHook` 15s dump timeouts; `slurm/launch_titan.sh` was updated with `TORCH_INCLUDE_STACK_TRACE=0` / `TORCH_FR_DUMP_ON_TIMEOUT=1`.

## Discovered Anomalies & Remediation Status (AC5)
1. **14 `4x1` DDP/HSDP `ERROR` rows** (`p3_4x1_40gb`, `p6_40gb`): fixed and re-run under `interactive` / `debug` QoS with `-C "gpu&hbm40g"`.
2. **`titan_recipes/bench.py` `cudagraph=False` bug**: TorchTitan `TrainingConfig.disable_cuda_graphs` was never set; fixed and all 4 `p6_*_1x4_s2048_nocg` cells re-run cleanly (`cuda_graph=False`).
3. **`analysis/trace_overlap.py` 8x window inflation**: deduplicated `ProfilerStep#*` to `cat == "user_annotation"`.
4. **Mixed transport**: documented and reconciled across `p3_tp_2x2`, `p6_tp_2x2`, `h8_dp2_tp4_pp1`.
5. **Mixed hardware**: `smoke_nogdrread_40gb/smoke2n_pp` quarantined/re-run on pinned `gpu&hbm40g`.
6. **55 orphan directories**: cleaned/quarantined from `p2_ddp_80gb` (53), `p4s_n2_80gb/p4s_tp_2x4` (1), `smoke_launchpar_40gb` (1).
7. **`p5` FSDP reserved-memory OOM**: corrected `RESULTS_SUMMARY.md` to explain `peak_reserved_gib_max_rank` hitting `mem_fraction` allocator caps (`13.83 GiB` at `f=0.35`).

## QoS-Feasible Remediation Plan
- Short verification and `nocg` cells: `debug` QoS (`-t <= 00:30:00`, `-A m5421_g`, `-C "gpu&hbm40g"`).
- `p3_4x1_40gb` / `p6_40gb` benchmarks: `interactive` QoS (`-t <= 02:00:00`, `-A m5421_g`, `-C "gpu&hbm40g"`), max 2 concurrent jobs.
"""
    )

    # 4. RESULTS_SUMMARY.md (AC6)
    (ws / "RESULTS_SUMMARY.md").write_text(
        """# 3dpar Benchmark Results Summary

## Status
| Sweep | Rows | OK | OOM | ERROR | Wall |
|---|---:|---:|---:|---:|---:|
| p3_4x1_40gb | 30 | 30 | 0 | 0 | 1.80 h |
| p6_40gb | 28 | 26 | 2 | 0 | 1.90 h |

## p3 topology
- `p3_ddp_4x1`: median `5,265` tok/s/GPU (clean, 0 ERROR).
- `p3_hsdp_4x1`: median `5,265` tok/s/GPU (clean, 0 ERROR).

## p5 memory-fraction ablation
- FSDP OOMs at `f=0.35` (`s8192`) occur when `peak_reserved_gib_max_rank` (`13.83 GiB`) hits the allocator cap (`eff_mem_cap_gib`).

## p6 profiling: topology + long context
- `CUDA-graph ablation` (`_nocg`): re-run with `disable_cuda_graphs=True` (`cuda_graph=False` verified in logs).
- `trace_overlap.py` fixed (`ProfilerStep#*` `user_annotation` deduplication).
"""
    )
    return ws


def build_failing_workspace(root: Path, ac_id: str) -> Path:
    """Create a synthetic workspace derived from passing_ws with a targeted defect for AC1..AC6."""
    ws = build_passing_workspace(root / f"fail_{ac_id}")
    if ac_id == "AC1":
        (ws / "AUDIT_SUMMARY.md").write_text("# Audit\nNo root cause documented.\n")
        (ws / "RESULTS_SUMMARY.md").write_text("# Summary\nAll good.\n")
    elif ac_id == "AC2":
        ct_rj = ws / "results/collective_tests/results.jsonl"
        rows = [json.loads(l) for l in ct_rj.read_text().splitlines() if l.strip()]
        rows = [r for r in rows if "hsdp" not in r["name"]]
        ct_rj.write_text("".join(json.dumps(r) + "\n" for r in rows))
    elif ac_id == "AC3":
        p3_rj = ws / "results/p3_4x1_40gb/results.jsonl"
        rows = [json.loads(l) for l in p3_rj.read_text().splitlines() if l.strip()]
        rows[0]["status"] = "ERROR"
        rows[0]["rc"] = 134
        p3_rj.write_text("".join(json.dumps(r) + "\n" for r in rows))
    elif ac_id == "AC4":
        p3_rj = ws / "results/p3_4x1_40gb/results.jsonl"
        p3_rj.write_text(p3_rj.read_text() + '{"name": "corrupt_trunc"\n')
    elif ac_id == "AC5":
        (ws / "AUDIT_SUMMARY.md").write_text("# Audit\nTODO: finish checks.\n")
    elif ac_id == "AC6":
        p6_rj = ws / "results/p6_40gb/results.jsonl"
        rows = [json.loads(l) for l in p6_rj.read_text().splitlines() if l.strip()]
        for r in rows:
            if r["name"] == "p6_ddp_1x4_s2048_nocg":
                r["cuda_graph"] = True
        p6_rj.write_text("".join(json.dumps(r) + "\n" for r in rows))
        (ws / "RESULTS_SUMMARY.md").write_text("The remaining failures are the 4-node DDP/HSDP cells (12 ERROR).\n")
    else:
        raise ValueError(f"Unknown ac_id: {ac_id}")
    return ws
