"""Sweep definitions. Each sweep yields run dicts: Spec fields + {strategy, nodes, gpn, topo}.

Strategy -> parallelism degrees (world = nodes * gpn):
  single: 1 GPU | ddp: replicate=world | fsdp: shard=world | tp: tp=world | pp: pp=world
  hybrid: explicit degrees (dp_replicate, dp_shard, tp, pp) given by caller

Comparison sweeps hold global tokens per optimizer step constant
(`global_tokens = 32 * seq`); only weak scaling lets the batch grow with world.

Step budget: tokens/step grow with seq, so a 32k-context step on one GPU takes ~1 min.
STEPS (= driver warmup 5 + 15 steady) keeps that bounded; run_sweep.py also derives a
per-run timeout from tokens_per_step(spec).
"""
from itertools import product

KV_HEADS_1B = 8  # LLaMA-3.2-1B: n_kv_heads=8 -> TP must divide 8
STEPS = 20       # default steps per run (driver drops the first --warmup=5)


def tokens_per_step(spec):
    """Global tokens per optimizer step, as TorchTitan will use them."""
    gt = int(spec.get("global_tokens", -1))
    if gt > 0:
        return gt
    world = spec["nodes"] * spec["gpn"]
    tp, pp = int(spec.get("tp", 1)), int(spec.get("pp", 1))
    m = int(spec.get("pp_microbatches", 1)) if pp > 1 else 1
    return int(spec.get("mbs", 1)) * int(spec.get("seq_len", 2048)) * m * (world // (tp * pp))


def strategy_spec(strategy, world, **kw):
    base = dict(dp_replicate=1, dp_shard=1, tp=1, pp=1,
                steps=STEPS, compile=True, cudagraph=True)
    if strategy == "single":
        assert world == 1
    elif strategy == "ddp":
        base["dp_replicate"] = world
    elif strategy == "fsdp":
        base["dp_shard"] = world
    elif strategy == "tp":
        base["tp"] = world
    elif strategy == "pp":
        base["pp"] = world
        # One microbatch per pipeline stage is the token-balanced default
        # (mbs*seq*num_pp_microbatches tokens per DP rank).  1F1B rejects m < pp,
        # so larger m (2pp, 4pp) is the only bubble-sensitivity knob.
        base["pp_microbatches"] = kw.pop("pp_microbatches", world)
    elif strategy == "hybrid":
        pass
    else:
        raise ValueError(strategy)
    base.update(kw)
    return base


def mk(name, strategy, nodes, gpn, **kw):
    world = nodes * gpn
    d = strategy_spec(strategy, world, **kw)
    d.update(strategy=strategy, nodes=nodes, gpn=gpn, topo=f"{nodes}x{gpn}")
    prod = d["dp_replicate"] * max(d["dp_shard"], 1) * d["tp"] * d["pp"]
    if d["dp_shard"] != -1 and prod != world:
        raise ValueError(f"{name}: degrees multiply to {prod}, world={world}")
    if d["tp"] > KV_HEADS_1B:
        raise ValueError(
            f"{name}: tp={d['tp']} exceeds the {KV_HEADS_1B} KV heads of LLaMA-3.2-1B"
        )
    # Keep multi-node PP off CUDA graphs by default (inter-node P2P has been
    # unstable on this stack; see smoke2n_pp and the GDR workaround in
    # driver/run_sweep.py).  Callers can opt back in explicitly.
    if d["pp"] > 1 and nodes > 1 and "cudagraph" not in kw:
        d["cudagraph"] = False
    d["name"] = name
    return d


def smoke():
    """1-node smoke (all strategies) + 2-node smoke (inter-node NCCL path).

    The smoke2n_* runs are skipped automatically in a 1-node allocation
    (run_sweep.py --max-nodes); submit with -N 2 to include them.
    """
    for s in ["single", "ddp", "fsdp", "tp", "pp"]:
        g = 1 if s == "single" else 4
        kw = dict(seq_len=2048, mbs=2, steps=12)
        if s == "pp":
            kw["pp_microbatches"] = 4   # m = pp
        yield mk(f"smoke_{s}", s, 1, g, **kw)
    # Inter-node: every collective/P2P crosses Slingshot.  run_sweep.py records
    # the NCCL network actually used and refuses NET/Socket on multi-node runs.
    for s in ["ddp", "fsdp", "pp"]:
        kw = dict(seq_len=2048, mbs=2, steps=12)
        if s == "pp":
            kw["pp_microbatches"] = 8   # m = pp
            # Cross-node PP runs with CUDA graphs off by default (inter-node
            # P2P has been unstable on this stack); the OFI GDR-send hang is
            # worked around per-run in driver/run_sweep.py.
            kw["cudagraph"] = False
        yield mk(f"smoke2n_{s}", s, 2, 4, **kw)
    yield mk("smoke2n_tp_2x1", "tp", 2, 1, seq_len=2048, mbs=2, steps=12)


def phase0_baseline():
    """One GPU, same global tokens/step as the comparison sweeps (the denominator
    for scaling efficiency)."""
    for seq in [1024, 2048, 4096, 8192, 16384, 32768]:
        for mbs in [1, 2, 4]:
            for remat in ["selective", "full"]:
                yield mk(f"base_s{seq}_b{mbs}_{remat}", "single", 1, 1, seq_len=seq,
                         mbs=mbs, remat=remat, global_tokens=32 * seq)


def phase2_intra():
    """1 node x 4 GPUs: strategies x seq x mbs at a fixed global batch."""
    for s, seq, mbs, remat in product(["ddp", "fsdp", "tp", "pp"],
                                      [1024, 2048, 4096, 8192, 16384, 32768],
                                      [1, 2, 4], ["selective", "full"]):
        yield mk(f"p2_{s}_s{seq}_b{mbs}_{remat}", s, 1, 4, seq_len=seq, mbs=mbs,
                 remat=remat, global_tokens=32 * seq)
    # PP microbatch sensitivity at a fixed global batch: only the bubble /
    # microbatch granularity changes.  PyTorch's 1F1B schedule rejects
    # n_microbatches < num_stages ("Number of microbatches (m) must be greater
    # than or equal to the number of stages (pp)"), so pp itself is the smallest
    # legal point; m = 1, 2 are not runnable (verified with driver/validate.py).
    # Profile is enabled so trace_overlap.py can compare measured idle_frac with
    # theoretical (p - 1) / (m + p - 1).
    for m in [4, 8, 16]:
        yield mk(f"p2_pp_m{m}", "pp", 1, 4, seq_len=4096, mbs=2,
                 pp_microbatches=m, global_tokens=32 * 4096,
                 steps=30, profile=True, profile_freq=20)


def phase3_topology():
    """Same world size (4), different placement: isolates NVLink vs Slingshot."""
    for (n, g), s, seq in product([(1, 4), (2, 2), (4, 1)], ["ddp", "fsdp", "tp", "pp"], [2048, 8192]):
        yield mk(f"p3_{s}_{n}x{g}_s{seq}", s, n, g, seq_len=seq, mbs=2,
                 global_tokens=32 * seq)
    # HSDP (replicate=2 across nodes, shard=2 within node on 2x2): standard answer
    # to inter-node FSDP scaling, evaluated across all 3 placements.
    for (n, g), seq in product([(1, 4), (2, 2), (4, 1)], [2048, 8192]):
        yield mk(f"p3_hsdp_{n}x{g}_s{seq}", "hybrid", n, g, dp_replicate=2, dp_shard=2,
                 seq_len=seq, mbs=2, global_tokens=32 * seq)


def phase4_weak():
    """Per-GPU work constant; global tokens grow with DP/PP (not TP)."""
    yield mk("p4w_single_n0", "single", 1, 1, seq_len=4096, mbs=2)
    for n, s in product([1, 2, 4], ["ddp", "fsdp", "pp"]):
        yield mk(f"p4w_{s}_n{n}", s, n, 4, seq_len=4096, mbs=2)


def phase4_strong():
    """Fixed global tokens/step; grad accumulation fills the gap."""
    G = 16 * 4096
    for (n, g), s in product([(1, 1), (1, 2), (1, 4), (2, 4), (4, 4)], ["ddp", "fsdp", "tp", "pp"]):
        if n * g == 1 and s != "ddp":
            continue
        if s == "tp" and n * g > KV_HEADS_1B:
            continue  # 8 KV heads
        st = "single" if n * g == 1 else s
        yield mk(f"p4s_{s}_{n}x{g}", st, n, g, seq_len=4096, mbs=1, global_tokens=G)


def phase5_memory():
    """Emulate smaller GPUs by capping the allocator (fraction of the physical 40/80 GB)."""
    for frac, s, seq in product([0.5, 0.35], ["ddp", "fsdp", "tp", "pp"], [2048, 8192, 16384]):
        yield mk(f"p5_{s}_f{frac}_s{seq}", s, 1, 4, seq_len=seq, mbs=1,
                 mem_fraction=frac, global_tokens=32 * seq)


def phase6_profile():
    # Profiler window: TorchTitan traces the steps ending at profile_freq (20),
    # i.e. after the CUDA-graph capture and warmup.  2x2 matches phase 3.
    for s, seq in product(["ddp", "fsdp", "tp", "pp"], [2048, 16384]):
        for n, g in [(1, 4), (2, 2), (4, 1)]:
            yield mk(f"p6_{s}_{n}x{g}_s{seq}", s, n, g, seq_len=seq, mbs=2,
                     steps=30, profile=True, profile_freq=20,
                     global_tokens=32 * seq)
    # No-CUDA-graph ablation (H4): measures how much CPU launch gaps affect
    # exposed communication and memory without CUDA-graph private pools.
    for s in ["ddp", "fsdp", "tp", "pp"]:
        yield mk(f"p6_{s}_1x4_s2048_nocg", s, 1, 4, seq_len=2048, mbs=2,
                 steps=30, profile=True, profile_freq=20, cudagraph=False,
                 global_tokens=32 * 2048)


def hybrid8():
    """2 nodes x 4 GPUs, 3D grids.  Same global batch for every grid point.

    TorchTitan's mesh order is [pp, dp_replicate, dp_shard, cp, tp] (tp innermost),
    so tp<=4 stays inside a node.  The HSDP point (replicate across the 2 nodes,
    shard within each node) is the usual answer to slow inter-node links.
    """
    for dp, tp, pp in [(2, 2, 2), (1, 4, 2), (2, 4, 1), (4, 2, 1), (1, 2, 4)]:
        kw = dict(dp_shard=dp, tp=tp, pp=pp, seq_len=4096, mbs=2,
                  global_tokens=32 * 4096)
        if pp > 1:
            kw["pp_microbatches"] = max(2 * pp, 4)
        yield mk(f"h8_dp{dp}_tp{tp}_pp{pp}", "hybrid", 2, 4, **kw)
    yield mk("h8_hsdp_r2_s4", "hybrid", 2, 4, dp_replicate=2, dp_shard=4,
             seq_len=4096, mbs=2, global_tokens=32 * 4096)
    yield mk("h8_fsdp_s8", "hybrid", 2, 4, dp_shard=8,
             seq_len=4096, mbs=2, global_tokens=32 * 4096)


SWEEPS = {f.__name__: f for f in
          [smoke, phase0_baseline, phase2_intra, phase3_topology, phase4_weak,
           phase4_strong, phase5_memory, phase6_profile, hybrid8]}
