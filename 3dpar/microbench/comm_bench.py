#!/usr/bin/env python
"""NCCL collective/p2p microbenchmark -> alpha-beta (latency/bandwidth) fit per op.

`bytes` is the per-rank input size.  Bus bandwidth uses the nccl-tests
convention, applied to that per-rank size:
  all_reduce                     2(n-1)/n
  all_gather / reduce_scatter    (n-1)      [algbw = n*bytes/t]
  p2p                            1
Use the fitted t = alpha + bytes/beta to *predict* strategy crossovers and compare with measured ones.
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist


def timeit(fn, iters, warmup):
    for _ in range(warmup): fn()
    torch.cuda.synchronize(); dist.barrier()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-log2", type=int, default=10); ap.add_argument("--max-log2", type=int, default=30)
    ap.add_argument("--max-total-gib", type=float, default=0.45,
                    help="fraction of free GPU memory the buffers may use")
    a = ap.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", int(os.environ["LOCAL_RANK"])))
    r, n = dist.get_rank(), dist.get_world_size()
    free, _ = torch.cuda.mem_get_info()
    budget = a.max_total_gib * free
    rows = []
    for lg in range(a.min_log2, a.max_log2 + 1):
        nbytes = 2 ** lg
        # x + ag_out + rs_in + rs_out + y ~= (2n + 3) * nbytes per rank.
        if nbytes * (2 * n + 3) > budget:
            if r == 0:
                print(f"skip nbytes={nbytes}: exceeds {a.max_total_gib:.0%} of free memory", flush=True)
            continue
        x = torch.empty(nbytes // 2, dtype=torch.bfloat16, device="cuda")
        ag_out = torch.empty(x.numel() * n, dtype=torch.bfloat16, device="cuda")
        rs_in = torch.empty(x.numel() * n, dtype=torch.bfloat16, device="cuda")
        rs_out = torch.empty_like(x)
        iters, warm = (50, 10) if nbytes < 2**26 else (10, 3)
        ops = {
            "all_reduce": (lambda: dist.all_reduce(x), 2 * (n - 1) / n, "2(n-1)/n"),
            "all_gather": (lambda: dist.all_gather_into_tensor(ag_out, x), (n - 1), "(n-1)"),
            "reduce_scatter": (lambda: dist.reduce_scatter_tensor(rs_out, rs_in), (n - 1), "(n-1)"),
        }
        if n >= 2:
            peer_next, peer_prev = (r + 1) % n, (r - 1) % n
            y = torch.empty_like(x)
            def ring_p2p():
                ops_ = [dist.P2POp(dist.isend, x, peer_next), dist.P2POp(dist.irecv, y, peer_prev)]
                for w in dist.batch_isend_irecv(ops_): w.wait()
            ops["p2p_ring"] = (ring_p2p, 1.0, "1")
        for name, (fn, factor, formula) in ops.items():
            t = timeit(fn, iters, warm)
            t_t = torch.tensor([t], device="cuda"); dist.all_reduce(t_t, op=dist.ReduceOp.MAX)
            t = t_t.item()
            rows.append(dict(op=name, bytes=nbytes, time_s=t,
                             busbw_GBps=nbytes * factor / t / 1e9,
                             busbw_formula=f"per-rank bytes * {formula}"))
        del x, ag_out, rs_in, rs_out
        if n >= 2:
            del y
        torch.cuda.empty_cache()
    if r == 0:
        fits = {}
        for name in {x["op"] for x in rows}:
            pts = [(x["bytes"], x["time_s"]) for x in rows if x["op"] == name and x["bytes"] >= 2**20]
            b, a0 = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)  # t = a0 + b*bytes
            fits[name] = dict(alpha_us=a0 * 1e6, beta_GBps=1 / b / 1e9 if b > 0 else None)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(world=n, nodes=os.environ.get("SLURM_NNODES"),
                       nodelist=os.environ.get("SLURM_STEP_NODELIST")
                                or os.environ.get("SLURM_JOB_NODELIST"),
                       rows=rows, alpha_beta=fits), open(a.out, "w"), indent=1)
        print(json.dumps(fits, indent=1))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
