# Reasoning behind the `3dpar` review

> **Superseded by `FIXES_NEW.md`.** That document is the verified list and has
> been applied to the project. This file is kept for history; some conclusions
> here (notably the CPU-allocation, login-node-GPU, and MFU-denominator items)
> were dropped or corrected in the newer review.

**Status:** review only. No source files were modified.
**Companion document:** `FIXES.md` contains the concrete patches. The IDs
(`P0-1`, `P1-2`, …) are shared.

This document explains **why** each fix is needed, what was observed, and how
the proposed experiment relates to the proposal. It deliberately contains no
large code patches; those are in `FIXES.md`.

---

## 1. What was reviewed, and how

### 1.1 Inputs

* Proposal: `/global/u1/y/yihsinch/project/project proposal.pdf`
  (one page; sections “Scope and goal” and “Evaluation”).
* Code: all 16 files under `/global/u1/y/yihsinch/project/3dpar/`:
  `README.md`, `titan_recipes/{bench,synthetic}.py`,
  `driver/{sweeps,run_sweep,validate,oom_search}.py`,
  `microbench/comm_bench.py`, `analysis/{aggregate,trace_overlap}.py`,
  `slurm/{sweep.sbatch,commbench.sbatch,launch_titan.sh}`, and
  `env/{perlmutter_env.sh,setup_perlmutter.sh}`.
* Reference implementation: TorchTitan `main` at commit `c1522ec`
  (`/tmp/opencode/tt`), used to verify every imported symbol and config field.

### 1.2 Checks performed

| Check | Result |
|---|---|
| `python -m py_compile` on every `.py` file | Passed |
| `bash -n` on every `.sh` / `.sbatch` file | Passed |
| Imports/symbols against TorchTitan `c1522ec` | All exist |
| `analysis/aggregate.py` on synthetic JSONL | Three reproducible failures (below) |
| Stable PyTorch 2.13.0 vs TorchTitan HEAD API | `ImportError` (below) |
| Proposal-to-code coverage | Gaps in Table 1 |

Passing syntax checks only means the files parse. The failures below are
semantic: wrong paths, invalid configurations, and confounded comparisons.

### 1.3 Reproduced failures

**Missing memory column.** `analysis/aggregate.py:26` groups on
`peak_alloc_gib_max_rank`. If no memory file was found, the column does not
exist in the concatenated DataFrame and pandas raises:

```text
KeyError: 'peak_alloc_gib_max_rank'
```

This is not a corner case: `run_sweep.py:43` looks in the wrong directory
(P0-1), so a normal PP run produces no memory rows.

**All-NaN throughput group.** A run can be `status == "OK"` but have
`global_tps == None` (e.g. the step regex matched no steady-state line, or the
run was too short). `analysis/aggregate.py:32` calls `idxmax` on that group:

```text
ValueError: idxmax with skipna=True encountered all NA values in a group
```

**Mixed `OK`/`OOM` repeats.** `analysis/aggregate.py:23` uses
`status.mode().iat[0]`. With two `OK` repeats and one `OOM`, the mode is `OK`;
the OOM disappears from `decision_matrix.csv`. Since OOM is a first-class
result in the proposal, this is a reporting bug, not just a plotting bug.

**Stable PyTorch is too old.** With PyTorch 2.13.0:

```text
ImportError: cannot import name 'analyze_pipeline_activation_liveness'
from 'torch.distributed.pipelining'
```

TorchTitan `main` at `c1522ec` expects a newer/nightly build. `setup_perlmutter.sh`
does not pin either side, so the environment is not reproducible.

---

## 2. P0: why these change the conclusions

### P0-1 — The memory path mismatch is a data-loss bug

`run_sweep.py:65` sets the recipe's `out_dir` to `<run_dir>/titan_out`. The
recipe writes `mem_rank*.json` under that `out_dir` (`bench.py:74-75`). The
driver globs `<run_dir>/mem_rank*.json` (`run_sweep.py:43`), so it finds
nothing.

This matters more than a missing column:

* The proposal's third evaluation axis is peak memory and OOM boundaries.
  Without per-rank dumps, the analysis silently falls back to the one rank
  TorchTitan logs, which is exactly the bias the dump was added to avoid
  (PP stages have very different memory).
* `aggregate.py` then crashes on the missing column, so the whole analysis is
  blocked, not merely degraded.

The write should be keyed to `RUN_DIR`, not to the checkpoint/profiler
`out_dir`, because those are conceptually different. Globbing both locations
is a cheap backward-compatible fallback. A second, subtler issue: `atexit`
does not run when Slurm kills a step on timeout, so no memory file exists for
timed-out/OOM runs. This is why P0-2 also needs to tolerate absence, and why
P1-2 records the failure reason rather than inferring it from missing data.

### P0-2 — The analysis must encode the experiment's decision rule

There are three independent failures:

1. **Missing columns.** pandas raises before any row can be skipped. The
   analysis should create typed NaN columns, not assume every run produced
   every metric.
2. **All-NaN groups.** `idxmax` is only defined on a non-empty, non-all-NaN
   group. A “best strategy” matrix must skip cells with no throughput.
3. **Status aggregation.** `mode()` is the wrong operator for a decision
   matrix. If any repeat OOMs, the cell is not reliably feasible; reporting
   `OK` hides the failure. The worst-status rule (`ERROR > TIMEOUT > OOM > OK`)
   is conservative and matches the purpose of the matrix. Keep `n_ok/n` so a
   reader can see whether a cell was 3/3 or 2/3.

The global-batch key is also added here because the decision matrix is
otherwise “best over mbs/remat”, which compares different amounts of work. A
cell should mean “same topology, same sequence length, same memory cap, same
global tokens per step”; only then is “best strategy” meaningful.

### P0-3 — 32 CPUs per task is over-subscription, not a tuning choice

Perlmutter GPU nodes have 4 A100s and one 64-core AMD EPYC 7763. With
`--ntasks-per-node 4`, `-c 32` asks for `4 × 32 = 128` cores. Slurm may reject
the step (“More processors requested than permitted”) or, if oversubscription
is allowed, run four CPU-heavy Python processes on 64 cores. Either way the
measurement is not the intended one, and a rejected step looks like a generic
`ERROR` in `results.jsonl`.

The safe default is 16 cores per GPU task (`64 / 4`). For `gpn=1` or `gpn=2`,
16 still leaves headroom. The synthetic dataloader is not CPU-bound, so this
does not reduce data throughput; it only prevents contention with NCCL,
CUDA context setup, and the Python main thread.

### P0-4 — Pipeline microbatches control both validity and token balance

TorchTitan's `pipeline_parallel.py` warns when
`num_microbatches < num_total_stages`; it does not hard-fail, but the run is
not a meaningful 1F1B measurement. The bubble fraction for a simple schedule is

```text
bubble ≈ (pp - 1) / (m + pp - 1)
```

so `m=1, pp=4` is a ~43% bubble and `m=8, pp=16` is ~65%. A point measured in
that regime says more about the bubble than about the strategy.

The second, larger issue is token balance. In TorchTitan:

```text
tokens_per_step = microbatch_tokens × num_pp_microbatches × dp_degree
```

At fixed `mbs`, the old defaults gave:

| strategy | DP | m | global tokens/step |
|---|---:|---:|---:|
| DDP / FSDP | 4 | 1 | `4·mbs·seq` |
| TP | 1 | 1 | `mbs·seq` |
| PP | 1 | 8 | `8·mbs·seq` |

PP therefore did **twice** the work of DDP/FSDP at `world=4`, and TP did
one quarter. `global_tps` is a rate, so it does not remove this confound;
larger batches change MFU and step time. The fix is `m = pp` for pure PP and
`m = tp·pp` for hybrids, which makes per-GPU token work equal:

```text
PP:     global = mbs·seq·pp·DP,  per-GPU FLOPs ∝ global/(pp·tp) = mbs·seq
Hybrid: global = mbs·seq·(tp·pp)·DP, per-GPU ∝ mbs·seq
DDP:    global = mbs·seq·DP, per-GPU ∝ mbs·seq
```

Larger `m` remains a legitimate PP-tuning experiment, but then it must be run
with a fixed `global_tokens` (gradient accumulation absorbs the difference),
which is what the PP sensitivity sweep should do.

### P0-5 — `tp=16` is mathematically invalid for this model

The 1B flavor is:

```text
dim=2048, n_layers=16, n_heads=32, n_kv_heads=8, vocab=128256
```

TorchTitan checks `n_heads % tp == 0` and, for GQA, `n_kv_heads % tp == 0`.
Since 8 is not divisible by 16, every `world=16` pure-TP config fails. This
is not a performance result; it is a configuration error that would show up as
`ERROR` in the sweep and waste a run. The correct maximum for pure TP is 8.
If a future experiment needs 16-way model parallelism, it must combine TP with
PP (e.g. TP=8 × PP=2), not TP=16.

### P0-6 — Global tokens per step are the control variable

The proposal compares throughput, TFLOPS, and MFU “across configurations”.
Those quantities are only comparable at the same amount of work per optimizer
step, or at least with the work reported. TorchTitan's
`training.num_tokens_per_train_step` is documented as the **global** number of
input-token slots across DP ranks, pipeline microbatches, and gradient
accumulation (`configs.py:44-49`). `trainer.py:194-204` computes:

```text
num_tokens_per_dp_rank = microbatch_tokens × num_pp_microbatches
global_tokens           = num_tokens_per_train_step
grad_accum_steps        = global_tokens / (num_tokens_per_dp_rank × dp_degree)
```

so setting `global_tokens` is the correct way to hold the batch fixed. The
divisibility requirement is strict; a bad value raises a `ValueError` at
startup. `32 * seq` was chosen because it is divisible by every current
combination of `mbs ≤ 4`, `pp ≤ 16`, and `dp ≤ 16`.

A bookkeeping detail follows from this: `mbs × seq × m × dp_degree` is the
size of **one gradient-accumulation group**, not the optimizer step. When
`global_tokens` is set, the step contains `grad_accum_steps` such groups and
the correct per-step value is `global_tokens` itself. The analysis must use
the explicit field when it is positive and fall back to the group size only
when it is `-1`; otherwise it would label two runs with the same global batch
as different experiments.

Two details matter for interpretation:

* With a fixed global batch, varying `mbs` becomes a **micro-batch** ablation
  (same work, different granularity), not a batch-size sweep. That is a
  cleaner experiment, but the README/plots must say so.
* For weak scaling, global tokens **should** grow with world size; do not set
  a fixed `global_tokens` there. P0-4 makes the growth token-balanced, and
  P1-1 removes TP from the weak-scaling set because TP cannot weak-scale a
  fixed model without also growing the batch (see below).

### P0-7 — Full-bf16 is not standard mixed precision

`configs.py:106-111` is explicit:

> setting `training_dtype=bfloat16` will put all parameters, gradients, and
> optimizer states in bfloat16, without an extra copy of fp32 weights.

The default is `dtype="float32"` plus
`mixed_precision_param="bfloat16"`, i.e. fp32 master weights with bf16
compute/param copies. `bench.py` sets `dtype="bfloat16"`, so its memory
footprint is roughly half of standard mixed precision (weights 2 bytes vs 4,
optimizer state 2 bytes vs 4, etc.). The comparison across strategies is still
internally fair, but:

* The OOM boundaries are not the ones a reader would get with standard
  training; the proposal's “memory footprint” claim would be optimistic.
* Full-bf16 optimization is numerically different and can diverge; a
  throughput number from a diverged run is not a training result.
* The README itself says the choice was made because mixed precision for
  TP-only/PP-only “could not be confirmed”. That is a reason to verify, not a
  reason to silently change the memory model.

`float32` + `mixed_precision_param="bfloat16"` is the defensible default. The
full-bf16 run is a useful ablation, but it must be labelled and kept out of the
main decision matrix. A one-step probe should confirm the master weights are
fp32 for every strategy; do not assume autocast/FSDP applies identically to
TP-only and PP-only.

### P0-8 — Untied embeddings are a parameter-count confound

LLaMA-3.2-1B is a tied model: the 128256×2048 embedding matrix is reused as
the LM head. TorchTitan raises `NotImplementedError` for weight tying with PP,
so the recipe unties it for PP. That adds a separate 128256×2048 parameter
(≈262.7M parameters). At bf16 that is ≈0.49 GiB for the weight alone; with
gradients and optimizer state the per-rank difference is larger.

The current code only unties for PP (`bench.py:110`). Therefore PP's memory
curve is measured on a ~1.5B-parameter model while DDP/FSDP/TP are measured on
the ~1.24B tied model. The README acknowledges the issue but tells the user to
“add it to the sweeps”, which was never done. Making `untie_embeddings=True`
the default is the simplest like-for-like fix. The FLOPs per token are
unchanged (the LM head is applied once per token either way), so throughput is
still comparable; only parameter memory and the optimizer state change.

### P0-9 — PP loss is only visible on the last stage

TorchTitan's console logger is not rank-filtered when the recipe is launched
directly (`launch_titan.sh` calls `python -m torchtitan.train`, not
`run_train.sh`, so `--local-ranks-filter` is not in play). Every rank prints a
step line. Under 1F1B, only the last pipeline stage computes the real loss;
other stages log a zero/dummy value. Consequences:

* `n_logged_steps` and `n_steady` are multiplied by `world`.
* `final_loss = steady[-1]["loss"]` can be 0, because the last parsed line may
  come from a non-loss stage.
* The median throughput is less affected because duplicate identical values
  have the same median, but mixing ranks with different step times is still
  wrong under PP.

The robust rule is: **loss from the loss-visible rank** (last PP stage first
rank, or rank 0 without PP), **throughput from all ranks** (median over
rank-step values), and **memory from the per-rank JSON files**. The loss-rank
formula `(world // pp) * (pp - 1)` matches TorchTitan's own
`_get_metrics_rank` for non-V schedules. The recipe uses `1F1B`, so it is
valid; if a V schedule is added, the loss rank is 0.

A second-order point: `classify()` still scans all rank logs for OOM, which is
correct. Only the metric extraction changes.

---

## 3. P1: validity and operational issues

### P1-1 — TP does not weak-scale a fixed model

Weak scaling asks: “if I keep per-GPU work constant and add GPUs, does
throughput grow linearly?” For DDP/FSDP, adding a GPU adds a data replica and
the global batch grows. For PP with `m=pp`, adding a stage adds pipeline depth
and the global batch grows; per-GPU token work stays constant. For TP, adding
a GPU splits the *same* model and the *same* batch; per-GPU FLOPs fall. You can
force TP to keep per-GPU FLOPs constant only by growing the global batch, which
also grows activation memory and changes the experiment.

Therefore:

* Keep DDP/FSDP/PP in `phase4_weak`.
* Measure TP with **strong** scaling (`phase4_strong`, fixed global tokens) and
  report `global_tps / world` or efficiency vs one GPU.
* Without a single-GPU baseline there is no efficiency denominator. A
  `phase0_baseline` at the same `seq`, `mbs`, `remat`, and `tokens_per_step`
  gives the denominator:
  `efficiency = global_tps / (world × single_gpu_tps)`.

The baseline also catches a subtle problem: if the single-GPU run OOMs at a
long sequence, the corresponding multi-GPU “efficiency” is undefined, not
zero. The analysis should leave it NaN and report the OOM.

### P1-2 — OOM can look like a timeout

A CUDA OOM often leaves the process alive long enough for NCCL teardown or a
barrier to hang. If `classify` checks `timed_out` first, the run is reported as
`TIMEOUT` and the OOM is lost. OOM is the scientifically interesting result
(it defines the memory boundary), so it must take precedence. The regex should
remain specific (`CUDA out of memory`, `torch.OutOfMemoryError`) to avoid
matching unrelated “out of memory” messages.

Recording `rc`, `timed_out`, and a human-readable `failure_reason` also makes
`results.jsonl` self-describing. Without it, a failed run is only a status
string and the log must be re-read to know whether the failure was OOM, NCCL,
a bad config, or a wall-clock kill.

### P1-3 — Job nodelist is not step nodelist

`SLURM_JOB_NODELIST` describes the whole allocation. `srun -N 2` may select a
different pair of nodes for each step, and Phase 3's whole point is to measure
the effect of placement (same node vs different nodes). If the result only
records the job nodelist, two topologically different runs can look identical.
The step's own environment (`SLURM_STEP_NODELIST`, `SLURM_NODEID`,
`CUDA_VISIBLE_DEVICES`, `NCCL_*`) is the ground truth.

This is also needed to interpret the 2×2 topology: with 4 ranks on 2 nodes,
the TP group may be split across the inter-node link; the job-level topology
label `2x2` does not say which rank pairs share a node. Recording the step
environment makes that auditable after the run.

### P1-4 — Communication benchmark memory and formulas

At `n=16`, the buffers are:

```text
x        = nbytes
ag_out   = n * nbytes   (all-gather output)
rs_in    = n * nbytes   (reduce-scatter input)
rs_out   = nbytes
y        = nbytes
total    ≈ (2n + 3) * nbytes
```

With `nbytes = 2^30` (1 GiB), that is ~35 GiB per rank, before CUDA context
and NCCL internal buffers. A 40 GB A100 will OOM, and the benchmark will fail
at exactly the sizes where the alpha-beta fit matters most. The fix is a
memory budget and a per-size skip, not a smaller default that hides the
problem.

On the busbw formulas: the code is actually consistent with the nccl-tests
convention, but the docstring is easy to misread. `bytes` is the **per-rank
input** size. For all-gather, `algbw = n·bytes/t` and
`busbw = algbw·(n-1)/n = bytes·(n-1)/t`; the code's factor `(n-1)` is correct.
For reduce-scatter the same algebra holds. For all-reduce, the factor
`2(n-1)/n` is correct; for p2p, `1` is correct. The fix should therefore be
explicit documentation and an `algbw` column, not a blind multiplication by
`n`. If someone “fixes” this by changing `(n-1)` to `(n-1)/n`, the reported
bandwidth becomes `n` times too small.

### P1-5 — Job-level GPU allocation and step-local master address

`commbench.sbatch` requests `--exclusive` but no job-level GPUs. Whether the
`srun --gpus-per-node` step can see GPUs depends on the site's GRES
configuration; on Perlmutter, the job must own the GPUs. Adding
`#SBATCH --gpus-per-node=4` makes the job allocation explicit.

The documented `4 1` invocation means “4 GPUs per node, 1 task per node”.
Since `comm_bench.py` uses `LOCAL_RANK=0`, only one GPU per node is actually
used; the other three are idle. For the “4 nodes × 1 GPU” experiment, the
correct request is `--gpus-per-node=1` and `1 1`. This is an efficiency and
clarity fix, not a correctness fix, but it changes the allocation cost.

`MASTER_ADDR` is currently derived from the job nodelist outside the step.
`slurm/launch_titan.sh` correctly uses `SLURM_STEP_NODELIST`; the commbench
script should do the same. Otherwise a step scheduled on a subset that does
not include the job's first node will try to rendezvous on a host that is not
part of the step.

### P1-6 — Without OFI, “inter-node” may be TCP

Perlmutter's Slingshot fabric is exposed through libfabric/CXI. If NCCL does
not load the OFI plugin, it falls back to sockets. The throughput and latency
numbers then describe TCP over the management network, not Slingshot, and the
entire “interconnect sensitivity” axis is wrong. `NCCL_DEBUG=INFO` is the only
cheap way to see which transport was selected; the log must show OFI and must
not show `NET/Socket`. The exact `FI_CXI_*` values should be copied from the
current NERSC documentation rather than guessed; the block in `FIXES.md` is a
starting point.

### P1-7 — Perlmutter login nodes have no GPUs

The docstring and README both claim a login-node A100. This is false on
Perlmutter, and `COMM_BACKEND=fake` still builds a CUDA model (it fakes process
groups, not the device). Running `validate.py` on a login node therefore fails
at CUDA initialization, which looks like a recipe bug. It must run inside a
GPU allocation. The fake-comm mode is still the right validation strategy; it
is much cheaper than a real multi-node run.

### P1-8 — An unpinned environment makes the results irreproducible

`setup_perlmutter.sh` installs the latest nightly and only clones `main` if the
directory is absent. Three independent things can drift:

1. TorchTitan's recipe API (the code is written against `c1522ec`).
2. PyTorch's distributed/pipelining API (2.13 already lacks
   `analyze_pipeline_activation_liveness`).
3. The CUDA runtime/driver compatibility on Perlmutter.

Pinning the commit and the Torch wheel, then writing `pip freeze` and
`nvidia-smi` to `env/`, makes a run reproducible. The import check is a hard
gate: if the pipeline API is missing, the PP runs cannot work, and the failure
should happen at setup time, not after a multi-hour allocation.

### P1-9 — Phase 2 does not fit in four hours

The count is straightforward:

```text
4 strategies × 6 seq × 3 mbs × 2 remat = 144
+ 5 PP sensitivity = 149 configs
× 3 repeats = 447 runs
```

Even at one minute per run (startup + 30 steps + teardown), that is 7.5 hours.
`--repeats 3` is scientifically appropriate because Perlmutter's network is
variable, but it must be scheduled as multiple jobs or with requeue. The
driver already skips names present in `results.jsonl`, so requeue is safe as
long as the final partial line is ignored. Splitting by strategy (`--only
p2_ddp_`, etc.) also prevents one slow OOM-prone strategy from delaying the
others.

### P1-10 — “DDP” is an FSDP2 replicate path

TorchTitan's config docs say `dp_replicate > 1` with `dp_shard = 1` is DDP,
but the implementation goes through `resolve_fsdp_mesh` and
`DataParallelMeshDims(shard="dp_shard", replicate="dp_replicate")`. With
`dp_shard=1`, this is a replicate-only FSDP module, not
`torch.nn.parallel.DistributedDataParallel`. The performance characteristics
can differ (parameter wrapping, gradient bucketing, mixed-precision policy).
This is not necessarily wrong for the study, but the label must be precise.
If the proposal's “Data Parallelism” means classic DDP, add a true-DDP arm
rather than silently renaming FSDP.

### P1-11 — A guessed NSYS delay is not a profiling plan

The default `--delay 90 --duration 20` is disconnected from the actual run
length. `phase6_profile` runs 30 steps and profiles at step 20; if startup is
30 s and a step is 0.5 s, the run ends around 45 s, before NSYS starts. If
startup is 120 s, the delay lands after the run. The delay must be derived from
a pilot measurement, or the capture must be tied to a programmatic range
(`cudaProfilerApi`). The duration must cover at least a few steady-state
steps, not an arbitrary 20 s.

`NSYS_MAX_RANKS=4` also profiles ranks 0–3. For `pp=16`, that covers only the
first four stages; for a hybrid, it may cover only one PP stage. If the goal is
per-stage overlap, choose one rank per stage explicitly (`NSYS_RANKS`), or
state that the trace is partial.

### P1-12 — TorchTitan's A100 MFU uses the sparse peak

`tools/utils.py:136-138` returns `312e12` for A100. NVIDIA's 312 TFLOPS BF16
figure is the sparse number; dense BF16 is 156 TFLOPS. TorchTitan computes
`mfu = achieved_tflops / 312e12`, so the printed MFU is half of the
conventional dense MFU. A run at 20% printed MFU is at ~40% dense, which is a
plausible well-optimized number; a printed 50% would be ~100% dense and is
almost certainly a measurement artifact. Report both, or convert to dense and
say so.

---

## 4. P2: why the remaining items matter

### P2-1 — Tables must carry the control variable

If the decision matrix groups only by `topo`, `seq_len`, and `mem_fraction`,
the “best” row can be a run with a larger global batch. Adding
`tokens_per_step` makes the comparison explicit. The same applies to
`topology.csv`: `max` over `mbs`/`remat` without reporting which one won is not
interpretable.

### P2-2 — A trace window must be one steady-state iteration

TorchTitan's profiler exports a trace per profiled step, but the JSON can
contain warmup and multiple iterations depending on the schedule. Taking
`allc[-1][1] - allc[0][0]` over the whole file mixes them. The
`ProfilerStep#N` events are the natural boundaries; using the last complete
pair isolates the steady-state window. Per-rank reporting matters because PP
stage imbalance is the phenomenon the proposal wants to quantify; averaging
ranks hides it.

### P2-3 — P2P may not be an NCCL kernel

On some paths, inter-node P2P appears as a `Memcpy DtoD` event, not a kernel
whose name contains `nccl`. The current `p2p` regex then undercounts. This is a
coverage issue: validate on one PP trace that `p2p_ms` matches the expected
activation size before trusting the overlap ratio.

### P2-4 — Synthetic data must not introduce a hidden H2D benchmark

The synthetic loader deliberately removes I/O, but it leaves tensors on
pageable CPU memory. TorchTitan calls `.to(device, non_blocking=True)`, which
cannot overlap pageable copies. The H2D cost is real and is included in the
step time, but it is not the cost the proposal intends to compare. Pinning (or
explicitly reporting that H2D is included) makes the choice visible. Moving
the dataset to GPU would be worse: it would consume memory that the memory
axis is trying to measure.

The loss-token count (`n` instead of `n - n/seq`) is a small bias in the loss
normalization, not in throughput, but it is easy to fix and makes the loss
comparable to a real causal-LM run. `flex` attention without
`max_num_documents` is a coverage gap; if the sweep only uses `varlen`, say so.

### P2-5 — Relative asset paths break outside the TorchTitan root

`hf_assets_path="./tests/assets/tokenizer"` works only when the process's CWD
is the TorchTitan clone. The Slurm launcher does `cd "$TORCHTITAN_ROOT"`, so it
works there; the laptop `torchrun` path uses `TORCHTITAN_ROOT` as CWD but
defaults it to `"."`, which may be the project root. An explicit
`TORCHTITAN_ROOT/tests/assets/tokenizer` default removes the ambiguity.

### P2-6 — Port collisions are rare but expensive

`hash()` is randomized per process, so two concurrent sweeps can map different
names to the same port. A job-ID-derived base makes collisions much less
likely without affecting reproducibility of the science.

### P2-7 — `mem_fraction` is not a smaller GPU

`torch.cuda.set_per_process_memory_fraction` caps the caching allocator, but
CUDA context, NCCL buffers, and some library allocations are outside it.
A 0.5 fraction of 40 GB is not the same as a 20 GB GPU; it is a useful
sensitivity knob, not a hardware experiment. The real 40 GB vs 80 GB
comparison must use the node constraint and record the device name. Otherwise
the “memory constraint” axis mixes emulation and hardware in one table.

### P2-8 — PP split is part of the configuration

TorchTitan's default `first_stage_less_layers=1` and
`last_stage_less_layers=1` mean PP stages are not necessarily equal. At
`pp=16` and 16 layers, this can leave some stages with zero or one layer,
which changes both memory and compute balance. The split must be recorded (or
fixed) for a PP throughput point to be interpretable.

### P2-9 — OOM search must use the same batch as the main sweep

`oom_search.py` uses the same `mk` but omits `global_tokens`. The OOM boundary
is therefore measured at a different global batch from `phase2`/`phase5`, so
the “max sequence length” and the main memory curve are not directly
comparable. Passing the same `global_tokens` convention fixes that. Binary
search also assumes monotonic OOM with sequence length; re-testing the final
boundary (`ok(best)` and `not ok(best+step)`) catches a non-monotonic result
from fragmentation or a transient error.

### P2-10/P2-11 — Reproducibility and honest claims

The setup script should record the exact commit, wheel versions, driver, and
GPU type. The README should not claim a login-node GPU, a sparse-peak MFU, or
a like-for-like memory comparison that the code does not implement. These are
small edits but they determine whether a reader can reproduce or trust the
numbers.

---

## 5. Proposal-to-code gap analysis

**Table 1.** What the proposal asks for vs what the code currently measures.

| Proposal item | Current code | Gap / action |
|---|---|---|
| Compare DP, TP, PP on LLaMA-3.2-1B | `ddp`, `fsdp`, `tp`, `pp`, plus `hybrid8`; `1B` flavor matches 16 layers / 2048 dim / 32 heads / 8 KV / 128256 vocab | Model is correct. `ddp` is FSDP2 replicate, not classic DDP (P1-10). |
| Throughput: global tokens/s, TFLOPS, MFU | TorchTitan logs `tps`, `tflops`, `mfu`; `global_tps = tps_per_gpu × world` is algebraically correct | MFU denominator is sparse peak (P1-12); global batch differs across strategies (P0-6); PP loss/throughput parsing mixes ranks (P0-9). |
| Weak scaling | `phase4_weak` at 1/2/4 nodes, `mbs=2` | TP cannot weak-scale a fixed model (P1-1); PP `m=8` is not token-balanced at `pp=4` (P0-4); no single-GPU baseline (P1-1). |
| Strong scaling | `phase4_strong` with `global_tokens=16·4096` | TP=16 invalid (P0-5); PP `m=8 < pp=16` (P0-4); baseline missing. |
| Interconnect: NVLink vs inter-node | `phase3_topology` runs 1×4, 2×2, 4×1 at world 4 | Good design, but only job-level nodelist is recorded (P1-3); hybrid grids use one fixed mesh order and different token counts (P0-4/P2-1). |
| Memory footprint and OOM boundaries | `phase5_memory` uses `mem_fraction`; `oom_search.py`; per-rank mem dump | Mem dump is in the wrong directory (P0-1); full-bf16 halves memory (P0-7); PP has +262M params (P0-8); `mem_fraction` is not a real GPU (P2-7); no recorded GPU type (P2-7). |
| Communication/compute overlap | `trace_overlap.py` on PyTorch profiler traces; optional NSYS | Trace window mixes iterations (P2-2); P2P memcpy may be missed (P2-3); NSYS delay is a guess (P1-11); per-rank averaging hides stage imbalance (P2-2). |
| Decision matrix | `aggregate.py` produces `decision_matrix.csv/.txt` | Crashes on missing columns/NaN, hides OOM in mixed repeats (P0-2); groups over different global batches (P0-6/P2-1). |
| Synthetic data removes I/O confound | `SyntheticDataLoader` cycles 4 pre-generated batches | H2D is pageable and included (P2-4); loss-token count is `n` not `n−n/seq` (P2-4); `flex` lacks document metadata (P2-4). |
| 3D/hybrid parallelism | `hybrid8` grid `(dp_shard, tp, pp)` on 2×4 | `pp_microbatches` is not `tp·pp`, so token balance differs by grid point (P0-4); no `dp_replicate` hybrid arm; mesh order is fixed, so TP/PP topology is not independently varied. |
| Reproducibility | JSON spec per run, commit file, env scripts | Commit/wheel/nightly are unpinned (P1-8); setup does not check the pipeline API. |

### 5.1 What the proposal implies that the code does not yet isolate

* **Memory vs context length:** `phase2`/`phase5` vary sequence length, but the
  global batch is currently not fixed, and full-bf16/untied embeddings change
  the memory model. Fixing P0-6/P0-7/P0-8 turns this into a clean curve.
* **Interconnect vs parallelism:** Phase 3 is the right experiment, but the
  actual step placement is not recorded. Without P1-3, the 2×2 point cannot be
  interpreted.
* **Overlap:** the proposal asks for “ratio of active GPU compute time versus
  blocking collective/P2P”; `trace_overlap.py` computes exactly that, but only
  if the trace window is one steady-state iteration and P2P events are
  captured. P2-2/P2-3 are therefore not cosmetic.
* **Decision matrix:** the proposal's deliverable is a matrix that guides
  resource allocation. A matrix built on different global batches and hidden
  OOMs would be misleading even if every number were computed correctly.

---

## 6. Scientific-method view: controls and confounders

The study is a controlled systems comparison. The following variables should
be held fixed when comparing strategies, and varied only deliberately:

| Variable | Desired control | Current status |
|---|---|---|
| Global tokens per optimizer step | fixed across strategies (except weak scaling) | **Not fixed** (P0-6) |
| Micro-batch size | varied as an independent variable | Confounded with global batch (P0-6) |
| Precision / master weights | same standard mixed precision | Full bf16 (P0-7) |
| Parameter count | same tied/untied choice | PP only untied (P0-8) |
| Data | same synthetic distribution, same per-rank seed policy | Good; H2D caveat (P2-4) |
| Warmup / measured steps | discard warmup, median steady state | Good (10 warmup by default) |
| Repeats | ≥3 for network variability | README says 3; Phase 2 runtime not scheduled (P1-9) |
| Node topology | same world size, varied placement | Phase 3 good; metadata missing (P1-3) |
| NCCL transport | OFI, verified | Missing env (P1-6) |
| CPU allocation | enough, not oversubscribed | `-c 32` (P0-3) |
| Failure handling | OOM recorded, not hidden | Classification/status bugs (P0-2/P1-2) |

The most important confounders are **global batch**, **precision**, and
**parameter count**, because they change the memory and compute per step, not
just the communication pattern. A reader cannot correct for them after the
fact from a throughput number alone.

The second tier is **pipeline bubble** and **CPU/NCCL transport**. These are
performance effects that belong to the strategy, but they must be measured in
a valid regime (m ≥ pp, OFI enabled, no CPU oversubscription). Otherwise the
result is “the configuration was invalid”, not “PP is slower”.

The third tier is **presentation**: mixing ranks in the loss/throughput parse,
averaging away PP stage imbalance, or grouping over different batch sizes.
These do not change the underlying run, but they change the conclusion drawn
from it.

---

## 7. Things that should *not* be “fixed”

A few plausible-looking issues are actually correct; changing them would
introduce bugs:

1. **`global_tps = tps_per_gpu × world`.** TorchTitan divides by
   `non_data_parallel_size = world / dp`, so `tps_per_gpu` is genuinely
   per-GPU and multiplying by `world` recovers global tokens/s for DDP, TP,
   PP, and hybrids. This formula is correct; the problem is the batch size,
   not the formula.
2. **`comm_bench.py` busbw factors.** As explained in P1-4, the factors are
   correct for the per-rank `bytes` convention. The fix is documentation and
   an `algbw` column, not multiplying by `n`.
3. **The `1B` model flavor.** It matches LLaMA-3.2-1B's dimensions and vocab;
   no need to load Hugging Face weights for a systems benchmark.
4. **`pp_microbatches=8` as a *tuning* point.** It is a valid PP tuning point
   when `pp=4` and the global batch is held fixed; it is only wrong as the
   *default* comparison point. Keep it in the sensitivity sweep, not in the
   strategy baseline.
5. **`mem_fraction`.** It is a useful allocator-cap sensitivity knob; it is
   only wrong if presented as a real 20 GB/40 GB GPU. Keep it, label it.

---

## 8. Recommended interpretation after the fixes

Once P0/P1 are applied, the experiment supports statements of the form:

* “At a fixed global batch of `G` tokens/step, sequence length `S`, and
  standard mixed precision, strategy `X` has the highest `global_tps` on a
  1×4 NVLink node; the crossover to `Y` occurs at `S ≈ ...`.”
* “At fixed per-GPU work, DDP/FSDP/PP scale with efficiency `E(world)`; TP
  does not weak-scale a fixed model, but its strong-scaling efficiency is
  `E_strong(world)`.”
* “The inter-node slowdown for TP at world 4 is `t(4×1)/t(1×4)`; the step
  nodelist and NCCL transport are recorded, so the number is attributable to
  the fabric.”
* “The OOM boundary for strategy `X` at precision `P` and parameter count `N`
  is `S_max`; full-bf16 and tied-embedding variants are reported separately.”

Without the fixes, the defensible statement is weaker: “under a mixture of
batch sizes, full-bf16 storage, and a PP-only untied head, the following
throughputs were observed.” That is not the decision matrix the proposal
promises.

---

## 9. Patch-order rationale

1. **P0-1/P0-2 first** because they make the existing data analyzable and
   prevent a false `OK`.
2. **P0-3/P0-4/P0-5 next** because they make the launch and configuration set
   valid; running an invalid config wastes allocation and produces `ERROR`
   rows that look like strategy failures.
3. **P0-6/P0-7/P0-8/P0-9** because they change the scientific meaning of every
   throughput and memory number.
4. **P1-1/P1-2/P1-3** add the baseline, failure semantics, and topology
   provenance needed to interpret the curves.
5. **P1-4…P1-8** fix the communication/environment/validation layer; these are
   prerequisites for trustworthy inter-node numbers.
6. **P1-9…P1-12** make the campaign schedulable and the reported metrics
   honest.
7. **P2** improves coverage and presentation without changing the core
   conclusions.

The single most valuable early run is a **1-node smoke sweep** with P0 fixes
applied, followed by `validate.py` on a GPU node. It will catch path errors,
invalid PP/TP configs, dtype/parameter-count mistakes, and log-parsing issues
before the multi-node campaign.
