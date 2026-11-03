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


def fit_alpha_beta(rows, op_name):
    """Fit Hockney t(B) = alpha + B / beta separately in latency-bound and bandwidth-bound regimes.

    Fitting a single line only to B >= 1 MiB leaves the intercept alpha poorly
    determined (dominated by bandwidth jitter at 64M-1G, often going negative).
    Instead:
      - Fit alpha from small messages (B <= 64 KiB, where B/beta is negligible
        or linear over a small range), clamped to >= 0.5 * min(t_small).
      - Fit 1/beta from large messages (B >= 1 MiB) using the slope of
        (t - alpha) vs B through the origin: b = sum(B*(t-alpha)) / sum(B^2).
    """
    pts = sorted((x["bytes"], x["time_s"], x["busbw_GBps"]) for x in rows if x["op"] == op_name)
    if not pts:
        return dict(alpha_us=None, beta_GBps=None, bus_beta_GBps=None, peak_busbw_GBps=None)
    small = [(b, t) for b, t, _ in pts if b <= 2**16]
    large = [(b, t, bw) for b, t, bw in pts if b >= 2**20]
    if not small:
        small = [(b, t) for b, t, _ in pts[:min(4, len(pts))]]
    if not large:
        large = pts[-min(4, len(pts)):]

    min_t = min(t for _, t in small)
    if len(small) >= 2 and small[-1][0] > small[0][0]:
        _, a0 = np.polyfit([p[0] for p in small], [p[1] for p in small], 1)
        alpha_s = float(np.clip(a0, 0.5 * min_t, min_t))
    else:
        alpha_s = float(min_t)

    bs = np.array([p[0] for p in large], dtype=np.float64)
    ts = np.array([p[1] for p in large], dtype=np.float64)
    rem = np.maximum(ts - alpha_s, 1e-9)
    slope = float(np.sum(bs * rem) / np.sum(bs * bs)) if len(bs) else 0.0
    beta_GBps = (1.0 / slope / 1e9) if slope > 0 else None
    peak_busbw = max(p[2] for p in pts)
    bus_beta_GBps = float(np.median([p[2] for p in large[-min(3, len(large)):]])) if large else peak_busbw
    return dict(
        alpha_us=round(alpha_s * 1e6, 3),
        beta_GBps=round(beta_GBps, 3) if beta_GBps is not None else None,
        bus_beta_GBps=round(bus_beta_GBps, 3) if bus_beta_GBps is not None else None,
        peak_busbw_GBps=round(peak_busbw, 3),
    )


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
                             algbw_GBps=nbytes / t / 1e9,
                             busbw_GBps=nbytes * factor / t / 1e9,
                             busbw_formula=f"per-rank bytes * {formula}"))
        del x, ag_out, rs_in, rs_out
        if n >= 2:
            del y
        torch.cuda.empty_cache()
    if r == 0:
        fits = {name: fit_alpha_beta(rows, name) for name in sorted({x["op"] for x in rows})}
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(world=n,
                       gpn=int(os.environ.get("SLURM_NTASKS_PER_NODE", os.environ.get("LOCAL_WORLD_SIZE", 1))),
                       nodes=int(os.environ.get("SLURM_NNODES", 1)),
                       nodelist=os.environ.get("SLURM_STEP_NODELIST")
                                or os.environ.get("SLURM_JOB_NODELIST"),
                       rows=rows, alpha_beta=fits), open(a.out, "w"), indent=1)
        print(json.dumps(fits, indent=1))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
