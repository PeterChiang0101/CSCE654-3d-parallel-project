# 3D-parallelism crossover study on Perlmutter (LLaMA-3.2-1B, TorchTitan)

Compares DDP / FSDP2 / TP / PP (and a hybrid DP×TP×PP grid) on NERSC Perlmutter A100 nodes:
throughput, MFU, peak memory, OOM boundaries, intra- vs inter-node sensitivity, and exposed-communication time.

**Written against TorchTitan `main` @ c1522ec (27 Oct 2026), which uses *Python recipes*, not TOML.**
See `RESULTS_SUMMARY.md` for benchmark results across all phases (`p0`, `p2`, `p3`, `p4w`, `p4s`, `p5`, `p6`, `h8`) and `AUDIT_SUMMARY.md` for the reproducible data-integrity, transport, and profiler-trace audit.

## Layout
| Path | Purpose |
|---|---|
| `titan_recipes/bench.py` | One recipe `bench_llama3_1b`; reads a JSON spec from `$BENCH_SPEC` (TorchTitan CLI has no `--a.b` flags) |
| `titan_recipes/synthetic.py` | Random-token dataloader (no I/O, no HF download) |
| `driver/sweeps.py` | Sweep definitions (baseline, phases 2–6, hybrid) |
| `driver/run_sweep.py` | Runs each config in a fresh subprocess; classifies OK/OOM/ERROR/TIMEOUT; parses metrics -> `results.jsonl` |
| `driver/oom_search.py` | Binary search for max sequence length per strategy |
| `driver/validate.py` | Dry-validates configs with TorchTitan's fake-comm mode (no NCCL; init only, `--steps 0`) |
| `driver/test_collectives.py`, `driver/rerun_failing.py` | Targeted multi-node NCCL/GDR collective probes and automated rerun driver |
| `slurm/sweep.sbatch`, `slurm/launch_titan.sh` | Allocation wrapper; per-task SLURM->torch.distributed env mapping, optional `nsys` |
| `slurm/commbench.sbatch`, `microbench/comm_bench.py` | NCCL latency/bandwidth by op and topology (alpha-beta fit) |
| `analysis/aggregate.py` | Summary table, crossover plots, decision matrix, scaling efficiency |
| `analysis/trace_overlap.py` | Exposed-comm / overlap / idle (bubble) from profiler Chrome traces |
| `analysis/audit_results.py` | Reproducible 11-check audit of `results/` (schema, hardware purity, transport, CUDA-graph fidelity, traces) |
| `tests/` | End-to-end test suite (`python tests/run_e2e.py`) |
| `RESULTS_SUMMARY.md`, `AUDIT_SUMMARY.md` | Benchmark results summary and audit report |
| `env/` | One-time setup + per-session environment |

## Workflow
```bash
# 0. one time (login node)
bash env/setup_perlmutter.sh         # then: source env/perlmutter_env.sh
# the NCCL transport is verified once with check_nccl_transport (see comments in env/)

# 1. validate configs without burning hours (needs one visible GPU: login31 has one, else use an allocation)
python driver/validate.py --sweep smoke
python driver/validate.py --sweep phase2_intra

# 2. smoke test: 1-node (intra-node) AND 2-node (inter-node Slingshot verification)
#    Run from the repo root: the batch scripts find env/ via $SLURM_SUBMIT_DIR.
#    Note: 1-node runs only use NVLink/SHM and never initialize NCCL NET, so a 2-node
#    smoke run is required to verify that Slingshot/OFI (not TCP NET/Socket) is used.
sbatch -A m5421_g -N 2 -q debug -t 00:30:00 slurm/sweep.sbatch smoke results/smoke_40gb
#    -> confirm check_nccl_transport results/smoke_40gb/smoke2n_ddp/rank0.log passes,
#       and MFU is plausible (single GPU ~35-50%)

# 3. communication microbenchmarks (do these before the sweeps; they calibrate alpha-beta predictions)
sbatch -A m5421_g -N 1 --gpus-per-node=4 slurm/commbench.sbatch 4 4     # NVLink, 4 GPUs
sbatch -A m5421_g -N 4 --gpus-per-node=1 slurm/commbench.sbatch 1 1     # Slingshot only, 4 GPUs on 4 nodes
sbatch -A m5421_g -N 4 --gpus-per-node=4 slurm/commbench.sbatch 4 4     # mixed, 16 GPUs

# 4. sweeps.  --repeats 3 for p2/p3 (repeats are outer-looped, so they spread across
#    time).  Every job is capped at 6 h; if one hits the cap, resubmit the same command
#    -- rows already done (_r0/_r1/_r2) are skipped and the sweep resumes.
#    Hardware is chosen by the dir suffix plus the constraint: _40gb -> -C "gpu&hbm40g",
#    _80gb -> -C "gpu&hbm80g".  40 GB now covers every phase; p0/p2/p4/p5 also have 80 GB.
sbatch -A m5421_g -N 1 -q regular -t 06:00:00 slurm/sweep.sbatch phase0_baseline results/p0_40gb

#    p2: one job per strategy (1 node x 4 GPUs; ~4-6 h each at 3 repeats).  Use a
#    separate --out per concurrent job: write_result() does an unlocked
#    read-modify-write of results.jsonl, so jobs sharing a dir can drop rows.
for s in ddp fsdp tp pp; do
  sbatch -A m5421_g -N 1 -q regular -t 06:00:00 slurm/sweep.sbatch phase2_intra \
    "results/p2_${s}_40gb" --repeats 1 --only "p2_${s}_"
done

#    p3: one job per placement (~1-2 h each at 3 repeats); -N must match the topology.
sbatch -A m5421_g -N 1 -q regular -t 06:00:00 slurm/sweep.sbatch phase3_topology results/p3_1x4_40gb --repeats 3 --only "1x4"
sbatch -A m5421_g -N 2 -q regular -t 06:00:00 slurm/sweep.sbatch phase3_topology results/p3_2x2_40gb --repeats 3 --only "2x2"
sbatch -A m5421_g -N 4 -q regular -t 06:00:00 slurm/sweep.sbatch phase3_topology results/p3_4x1_40gb --repeats 3 --only "4x1"

#    p4: split by node count so short 1-node configs don't hold/wait on 4 nodes.
sbatch -A m5421_g -N 1 -q regular -t 06:00:00 -C "gpu&hbm80g" slurm/sweep.sbatch phase4_weak   results/p4w_n1_80gb
sbatch -A m5421_g -N 2 -q regular -t 06:00:00 -C "gpu&hbm80g" slurm/sweep.sbatch phase4_weak   results/p4w_n2_80gb --only "_n2"
sbatch -A m5421_g -N 4 -q regular -t 06:00:00 -C "gpu&hbm80g" slurm/sweep.sbatch phase4_weak   results/p4w_n4_80gb --only "_n4"

sbatch -A m5421_g -N 1 -q regular -t 06:00:00 -C "gpu&hbm80g" slurm/sweep.sbatch phase4_strong results/p4s_n1_80gb --only "1x"
sbatch -A m5421_g -N 2 -q regular -t 06:00:00 -C "gpu&hbm80g" slurm/sweep.sbatch phase4_strong results/p4s_n2_80gb --only "2x4"
sbatch -A m5421_g -N 4 -q regular -t 06:00:00 -C "gpu&hbm80g" slurm/sweep.sbatch phase4_strong results/p4s_n4_80gb --only "4x4"

#    p5: split by sequence length (all 1 node x 4 GPUs; ~0.5-1 h per job).
sbatch -A m5421_g -N 1 -q regular -t 06:00:00 -C "gpu&hbm80g" slurm/sweep.sbatch phase5_memory results/p5_s2048_80gb  --only "s2048"
sbatch -A m5421_g -N 1 -q regular -t 06:00:00 -C "gpu&hbm80g" slurm/sweep.sbatch phase5_memory results/p5_s8192_80gb  --only "s8192"
sbatch -A m5421_g -N 1 -q regular -t 06:00:00 -C "gpu&hbm80g" slurm/sweep.sbatch phase5_memory results/p5_s16384_80gb --only "s16384"
sbatch -A m5421_g -N 1 -C "gpu&hbm80g" slurm/sweep.sbatch phase2_intra results/p2_ddp_80gb   # 80 GB counterpart of p2 (same configs, hardware-pinned)
sbatch -A m5421_g -N 4 -C "gpu&hbm40g" slurm/sweep.sbatch phase6_profile results/p6_40gb
sbatch -A m5421_g -N 2 -C "gpu&hbm40g" slurm/sweep.sbatch hybrid8 results/h8_40gb
python driver/oom_search.py --strategy fsdp --gpn 4 --mbs 1 --out results/oom_40gb   # inside an allocation

# 5. analysis (anywhere)
python analysis/trace_overlap.py \
  results/p6_40gb/*/titan_out/profiling/traces/iteration_*/rank*_trace.json.gz \
  results/p2_pp_40gb/p2_pp_m*/titan_out/profiling/traces/iteration_*/rank*_trace.json.gz \
  --csv figs/trace_overlap.csv
python analysis/aggregate.py results/*/results.jsonl \
  --comm-dir results/comm --overlap-csv figs/trace_overlap.csv --out figs/
```
Nsight Systems: run `phase6_profile` with `--nsys` (sets `NSYS=1`, passes `--cuda-graph-trace=node --export=sqlite` so kernels inside CUDA graphs are traced individually and exported to `nsys_rank*.sqlite`), then pass `results/p6_40gb/*/nsys_rank*.sqlite` (or `.nsys-rep`) directly to `analysis/trace_overlap.py`.

### GPU / node requirements per sweep

`slurm/sweep.sbatch` always requests `--gpus-per-node=4`, so the only sizing
choice is `-N` (nodes). The multi-node grids need:

| Sweep (command) | `-N` | GPUs per node | Why |
|---|---|---|---|
| `phase6_profile` (p6) | 4 | 4 | contains 1x4 (4 GPUs on one node), 2x2 (2/node) and 4x1 (1/node) placements, plus the `_nocg` 1x4 cells |
| `hybrid8` (h8) | 2 | 4 | fixed 2 nodes x 4 GPUs = 8-GPU hybrid grid |

Do not reduce `--gpus-per-node` for p6: the 1x4 and `_nocg` cells need all four
GPUs on a node. Subsets still work with `--only` and fewer nodes (e.g.
`--only "1x4"` needs `-N 1`; `--only "2x2"` needs `-N 2`).

### Step 3 result: communication microbenchmarks (`results/comm/`)
Ran on real Perlmutter A100 nodes (`check_nccl_transport` confirmed Slingshot/OFI, not TCP, for the multi-node cases). Peak achieved bus bandwidth and alpha-beta fit per topology:

| Topology | world | `all_reduce` busbw | `all_gather`/`reduce_scatter` busbw | `p2p_ring` busbw | all_reduce alpha |
|---|---|---|---|---|---|
| `N1_g4` — 4 GPUs, 1 node (NVLink only) | 4 | 218.2 GB/s | 203.9 / 216.8 GB/s | 81.0 GB/s | 54.4 µs |
| `N4_g1` — 4 GPUs, 4 nodes, 1 GPU/node (Slingshot only) | 4 | 18.5 GB/s | 17.8 / 18.4 GB/s | 19.2 GB/s | 52.9 µs |
| `N4_g4` — 16 GPUs, 4 nodes, 4 GPU/node (mixed NVLink+Slingshot) | 16 | 70.3 GB/s | 72.3 / 70.8 GB/s | 23.1 GB/s | 59.6 µs |

**Takeaways:**
* **NVLink is ~12x faster than Slingshot** for collective bandwidth (218 vs 18.5 GB/s all_reduce busbw), but latency (alpha) is similar (~53-60 µs) for all three topologies — collectives are bandwidth-bound at the message sizes tested, not latency-bound.
* **Mixed intra+inter-node (`N4_g4`) sits between the two single-fabric cases**, as expected for hierarchical (NVLink-then-Slingshot) ring/tree algorithms: ~3.8x faster than pure-Slingshot `N4_g1` but ~3.1x slower than pure-NVLink `N1_g4`, since every collective now has to cross the slower inter-node hop.
* These alpha-beta fits are the calibration inputs for `analysis/aggregate.py`'s crossover predictions — **DP/FSDP communication that stays intra-node should scale far better than any configuration that forces an inter-node all-reduce/all-gather**, which directly motivates Phase 3's topology sweep (1x4 vs 2x2 vs 4x1 placement at fixed world size).
* `p2p_ring` (used for PP send/recv) is far less sensitive to fabric than the collectives: Slingshot p2p (19.2 GB/s) is closer to NVLink p2p (81.0 GB/s, only ~4.2x) than the collective gap (~12x), consistent with p2p being a single point-to-point transfer rather than an all-to-all pattern that saturates multiple NVLink/NIC links at once.

## Metrics (what is reported)
* `tps_per_gpu`, `tflops_per_gpu`, `mfu` — TorchTitan's own log values (median of steady-state steps, first `--warmup` steps dropped).
  TorchTitan divides by non-data-parallel size, i.e. these are per-GPU; `global_tps = tps_per_gpu * world`.
  `final_loss` is read from the loss-visible rank (first rank of the last PP stage; rank 0 without PP).
* `peak_alloc_gib_max_rank` — from per-rank `mem_rank*.json` written at exit (PP stages differ; TorchTitan only logs one rank).
  The dump also records `device_name` / `total_memory_gib`, and 40 GB and 80 GB rows are never merged.
* `tokens_per_step` — global tokens per optimizer step (`global_tokens` when set, otherwise the gradient-accumulation group).
  Every comparison cell holds this fixed.
* OOM is a first-class result (`status == "OOM"`), detected from the rank logs before timeout, and a mixed repeat group is
  reported with its worst status plus `n_ok/n`.

## Design decisions you should review (they affect the conclusions)
1. **Standard mixed precision for every strategy.** `dtype="float32"` keeps fp32 master parameters/gradients/optimizer state,
   and `mixed_precision_param="bfloat16"` is the compute/parameter copy. The decoder is wrapped by FSDP2 on every path, so
   this is uniform. Full-bf16 storage is a separate ablation (smaller memory, different numerics) and must not be mixed into
   the main table.
2. **All strategies use an untied lm_head.** TorchTitan raises `NotImplementedError` for weight tying + PP, so untying only PP
   would give it ~+262M extra parameters (1.24B -> ~1.5B). `untie_embeddings=True` is now the default everywhere; FLOPs/token
   are unchanged, so the parameter count and memory are comparable.
3. **PP microbatches: `m >= pp`, default `m = pp`.** TorchTitan processes `mbs·seq·num_pp_microbatches` tokens per DP rank per
   step, so a fixed `m` would give PP a different global batch. PyTorch's 1F1B schedule also rejects `m < pp`
   (`Schedule1F1B: Number of microbatches must be >= number of stages`), so the PP-sensitivity sweep (`p2_pp_m*`)
   uses `m ∈ {pp, 2pp, 4pp}` at a fixed global batch; `m` below `pp` is not runnable, not merely bubble-dominated.
4. **Chunked loss (8 chunks) everywhere**, so the 128k-vocab logits do not dominate memory at long context for any strategy.
   Disable per-spec with `loss_chunks=1` if you want to study that effect.
5. **`mem_fraction`** caps the CUDA caching allocator only (not CUDA context / NCCL buffers): it emulates a smaller GPU, it is not identical to one.
   Use the 40 GB vs 80 GB nodes for the real hardware contrast.
6. **TP with sequence parallel on** (TorchTitan default) — set `sequence_parallel=False` for a plain-TP ablation. TP degree must divide
   8 KV heads, so the sweeps never emit `tp=16`, and TP appears only in strong scaling (it cannot weak-scale a fixed model).
7. **"DDP" is FSDP2 replicate-only**, not `torch.nn.parallel.DistributedDataParallel` (recorded as `dp_impl` in every result row).
8. **Strong scaling** holds `num_tokens_per_train_step` fixed (gradient accumulation makes up the difference); invalid combinations
   fail at startup and are recorded as `ERROR`. Weak scaling deliberately grows the global batch with DP/PP.
9. **Topology control.** Phase 3 holds world size = 4 and varies placement (1×4, 2×2, 4×1). Each run records the *step's*
   `SLURM_STEP_NODELIST` and NCCL environment (`step_env_rank0.json`): dragonfly group placement changes inter-node bandwidth.

## Environment & Runtime Notes
* `env/setup_perlmutter.sh` pins the TorchTitan commit and writes `env/requirements.lock.txt` (verified stack: `torch 2.16.0.dev20261028+cu132`, `cuda 13.2`, `nccl 2.32.3`, TorchTitan `c1522ec2`).
* `slurm/launch_titan.sh` maps `SLURM_PROCID`/`SLURM_LOCALID` to `RANK`/`LOCAL_RANK` and assumes `--gpu-bind=none` + `LOCAL_RANK` device selection on both 1-GPU/node and 4-GPU/node runs.
* `mfu` reports `N/A` only if TorchTitan detects quantization (not used here).
* Synthetic data uses pinned host memory (host-to-device copies still count toward step time). Attention uses `varlen`; `flex` requires per-document metadata and is not part of the sweeps.
