# Verified fixes for `3dpar` (v2)

**Scope:** only suggestions that were checked against the repo code, the TorchTitan source (`c1522ec`), and the NERSC Perlmutter architecture page. Items that were wrong or could not be verified were dropped; where an original suggestion was partly right, it is included here in corrected form.
**Status:** review only; no source files are modified by this document.
**Order:** `P0` changes the meaning of results or breaks a production run, so fix before spending GPU time. `P1` makes the study defensible and operable. `P2` is coverage and polish.

---

## P0 — blockers

### P0-1. Make per-rank memory files discoverable
`titan_recipes/bench.py` writes `mem_rank*.json` into `<run_dir>/titan_out/` (that is `out_dir`), but `driver/run_sweep.py::parse_logs` only globs `<run_dir>/mem_rank*.json`, so peak memory is silently missing.

In `titan_recipes/bench.py`, write the dumps at the run root (`RUN_DIR` is already exported by the driver):
```python
_register_mem_dump(os.environ.get("RUN_DIR", s.out_dir))
```
In `driver/run_sweep.py::parse_logs`, read both locations and tolerate bad files:
```python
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
```
**Acceptance:** after one smoke run, `find results/smoke/smoke_pp -name 'mem_rank*.json'` lists one file per rank, and `results.jsonl` has `peak_alloc_gib_max_rank`.

### P0-2. Harden `analysis/aggregate.py` (missing columns, NaN throughput, mixed statuses)
Current failure modes: `KeyError` when no memory dump exists; `idxmax` on an all-NaN group; a mixed OK/OOM repeat group reported as `OK` (mode).

Replace the loading/grouping/decision-matrix section with:
```python
df = pd.concat([pd.read_json(f, lines=True) for f in a.files], ignore_index=True)

for c in ["strategy", "topo", "seq_len", "mbs", "remat", "mem_fraction",
          "pp_microbatches", "tp", "pp", "world", "global_tokens"]:
    if c not in df:
        df[c] = None
for c in ["global_tps", "mfu", "tflops_per_gpu",
          "peak_alloc_gib_max_rank", "peak_reserved_gib_max_rank"]:
    if c not in df:
        df[c] = float("nan")

# Global tokens per optimizer step. TorchTitan: num_tokens_per_train_step is global; -1 means
# one gradient-accumulation group = mbs*seq*pp_microbatches*dp_degree.
num = lambda c: pd.to_numeric(df[c], errors="coerce")
df["dp_degree"] = num("world") / (num("tp").fillna(1) * num("pp").fillna(1))
group_tokens = num("mbs") * num("seq_len") * num("pp_microbatches").fillna(1) * df["dp_degree"]
gt = num("global_tokens")
df["tokens_per_step"] = gt.where(gt > 0, group_tokens)

STATUS_RANK = {"OK": 0, "OOM": 1, "TIMEOUT": 2, "ERROR": 3}
def combine_status(s):
    """Worst status wins, so one OOM repeat is never hidden by OK."""
    vals = list(s)
    return "OK" if all(v == "OK" for v in vals) else max(vals, key=lambda v: STATUS_RANK.get(v, 99))

keys = ["strategy", "topo", "seq_len", "mbs", "remat", "mem_fraction",
        "pp_microbatches", "world", "tokens_per_step"]
g = (df.assign(**{k: df[k].fillna(-1) for k in keys})
       .groupby(keys, dropna=False)
       .agg(status=("status", combine_status), n=("status", "size"),
            n_ok=("status", lambda s: int((s == "OK").sum())),
            global_tps=("global_tps", "median"), tps_std=("global_tps", "std"),
            mfu=("mfu", "median"), tflops_per_gpu=("tflops_per_gpu", "median"),
            peak_gib=("peak_alloc_gib_max_rank", "max"))
       .reset_index())
g.to_csv(out / "summary.csv", index=False)

cell = ["topo", "seq_len", "mem_fraction", "tokens_per_step"]   # compare only equal global batch
ok = g[(g.status == "OK") & g.global_tps.notna()].copy()
best = ok.loc[ok.groupby(cell)["global_tps"].idxmax()] if len(ok) else ok.iloc[0:0]
dm = best[cell + ["strategy", "remat", "global_tps", "mfu", "peak_gib"]].rename(columns={"strategy": "best"})
oom = (g[g.status == "OOM"].groupby(cell)["strategy"]
         .apply(lambda s: ",".join(sorted(set(s)))).rename("OOM_strategies"))
dm = g[cell].drop_duplicates().merge(dm, on=cell, how="left").merge(oom, on=cell, how="left").sort_values(cell)
dm.to_csv(out / "decision_matrix.csv", index=False)
(out / "decision_matrix.txt").write_text(dm.round(2).to_string(index=False))
```
Guard the plotting loop with `if len(ok):`, and name the topology ratio unambiguously:
```python
p["inter_slowdown_vs_intra"] = p["1x4"] / p["4x1"]   # >1 means inter-node is slower
```
**Acceptance:** `aggregate.py` runs on (a) real smoke output, (b) a file with an `OK` row whose `global_tps` is null plus an `OOM` row. A mixed OK/OOM repeat group must show `status == "OOM"` and `n_ok < n`.

### P0-4. Pipeline microbatches: default `m = pp`, and keep sub-pipeline `m` as an explicit experiment
`PP_MB = 8` is wrong for `pp=16` (`m < pp`), and at `pp=4` processes twice the tokens of DDP/FSDP at the same `mbs` (TorchTitan tokens/step per DP rank = `mbs*seq*num_pp_microbatches`). Use one microbatch per stage by default; do not silently clamp user-specified values, because the `m = 1, 2` points of the PP sensitivity study are intentional bubble measurements.
```python
def strategy_spec(strategy, world, **kw):
    ...
    elif strategy == "pp":
        base["pp"] = world
        base["pp_microbatches"] = kw.pop("pp_microbatches", world)   # default m = pp
```
PP-sensitivity sweep (fixed global tokens, label `m < pp` runs as bubble-dominated):
```python
    for m in [1, 2, 4, 8, 16]:
        yield mk(f"p2_pp_m{m}", "pp", 1, 4, seq_len=4096, mbs=2,
                 pp_microbatches=m, global_tokens=32 * 4096)
```
Hybrid grid: choose `pp_microbatches >= pp` (e.g. `max(2 * pp, 4)` for `pp > 1`), with `global_tokens=32 * 4096` so every point has the same batch.
**Acceptance:** every default PP spec has `pp_microbatches >= pp`; sub-pipeline specs appear only in the sensitivity sweep.

### P0-5. Never emit `tp=16`
LLaMA-3.2-1B has `n_kv_heads = 8`; TorchTitan rejects TP degrees that do not divide it. `phase4_weak` and `phase4_strong` at 4×4 GPUs currently produce `tp=16`.
```python
def phase4_weak():
    # TP does not weak-scale (see P1-1); use phase4_strong for TP.
    for n, s in product([1, 2, 4], ["ddp", "fsdp", "pp"]):
        yield mk(f"p4w_{s}_n{n}", s, n, 4, seq_len=4096, mbs=2)

def phase4_strong():
    G = 16 * 4096
    for (n, g), s in product([(1, 1), (1, 2), (1, 4), (2, 4), (4, 4)],
                             ["ddp", "fsdp", "tp", "pp"]):
        if n * g == 1 and s != "ddp":
            continue
        if s == "tp" and n * g > 8:
            continue                       # 8 KV heads
        st = "single" if n * g == 1 else s
        yield mk(f"p4s_{s}_{n}x{g}", st, n, g, seq_len=4096, mbs=1, global_tokens=G)
```
Guard in `mk` so it cannot regress:
```python
    if d.get("tp", 1) > 8:
        raise ValueError(f"{name}: tp={d['tp']} exceeds the 8 KV heads of LLaMA-3.2-1B")
```
**Acceptance:** no spec in any sweep has `tp > 8`.

### P0-6. Hold global tokens per optimizer step constant across strategies
At equal `mbs` the strategies currently process different global batches (DDP/FSDP: `4*mbs*seq`; TP: `mbs*seq`; PP: `m*mbs*seq`), so MFU and step time are not comparable. The correct knob is `training.num_tokens_per_train_step` (global; must be divisible by `mbs*seq*pp_microbatches*dp_degree`, which TorchTitan checks).

Pass `global_tokens=32 * seq` in `phase2_intra`, `phase3_topology`, `phase5_memory`, `phase6_profile`, `hybrid8`, e.g.:
```python
yield mk(f"p2_{s}_s{seq}_b{mbs}_{remat}", s, 1, 4, seq_len=seq, mbs=mbs,
         remat=remat, global_tokens=32 * seq)
```
`32 * seq` is divisible for every combination in the current sweeps (`mbs <= 4`, `m <= 16`, `dp <= 16`); increase the multiplier if you add larger values. Do **not** fix `global_tokens` in `phase4_weak` (weak scaling should grow the global batch).
**Acceptance:** within every `(seq_len, remat, topo)` cell, all strategies have the same `tokens_per_step` (column added in P0-2).

### P0-7. Use standard mixed precision (fp32 master + bf16 compute) as the main configuration
`dtype="bfloat16"` stores parameters, gradients and optimizer states in bf16, roughly halving memory versus standard mixed precision, so OOM boundaries are optimistic. In this TorchTitan the decoder is wrapped by FSDP2 with `param_dtype = training.mixed_precision_param` on every path, so `dtype="float32"` + `mixed_precision_param="bfloat16"` gives the usual recipe for all strategies.
```python
    dtype: str = "float32"          # fp32 master params/grads/optimizer; bf16 compute copy
...
        training=TrainingConfig(
            ...,
            dtype=s.dtype,
            mixed_precision_param="bfloat16",
        ),
```
Run full-bf16 only as a separately labelled ablation (separate output directory; record `dtype` in `results.jsonl`, which it already is via the spec).
**Acceptance (do this once, it is the real verification):** single-GPU run, `dtype=float32` vs `bfloat16`: the fp32-master run has clearly higher peak memory; and a 1-step probe on TP-only and PP-only confirms bf16 compute (e.g. MFU in the same range as FSDP, not far lower, which would indicate fp32 matmuls).

### P0-8. Untie embeddings for every strategy
TorchTitan forbids weight tying with PP; untying only PP adds ~262M parameters (and their fp32 grads/optimizer state) to PP alone, biasing every memory comparison.
```python
    untie_embeddings: bool = True
...
    if s.pp > 1 or s.untie_embeddings:
        model.enable_weight_tying = False
        model.tok_embeddings.param_init = {"weight": partial(nn.init.normal_, std=1.0)}
```
A tied-embedding run may be kept as a non-PP ablation, named distinctly and kept out of the main table.
**Acceptance:** logged total parameter count is identical for DDP/FSDP/TP/PP at the same `seq_len`.

### P0-9. Parse loss from the loss-visible rank under PP
TorchTitan logs metrics from the first rank of the last pipeline stage (`(world // pp) * (pp - 1)`; rank 0 for V schedules). Pass that rank to the parser so `final_loss` comes from a stage that sees a real loss.
```python
def parse_logs(run_dir, warmup, loss_rank=0):
    per_rank = {}
    for lf in sorted(run_dir.glob("rank*.log")):
        try:
            rank = int(lf.stem.replace("rank", ""))
        except ValueError:
            continue
        steps = []
        for line in ANSI.sub("", lf.read_text(errors="ignore")).splitlines():
            m = STEP_RE.search(line)
            if m:
                steps.append(dict(step=int(m[1]), loss=m[2], mem_pct=float(m[5]),
                                  tps_per_gpu=float(m[6].replace(",", "")),
                                  tflops_per_gpu=float(m[7].replace(",", "")),
                                  mfu=None if m[8] == "N/A" else float(m[8])))
        if steps:
            per_rank[rank] = steps
    if not per_rank:
        return {}
    steady_all = [s for st in per_rank.values() for s in st if s["step"] > warmup]
    src = per_rank.get(loss_rank) or per_rank[min(per_rank)]
    steady_loss = [s for s in src if s["step"] > warmup]
    out = dict(n_logged_steps=sum(len(s) for s in per_rank.values()),
               n_steady=len(steady_all), n_ranks_logged=len(per_rank))
    ...  # throughput medians over steady_all; final_loss from steady_loss; memory as in P0-1
```
In `run_one`:
```python
pp = int(spec.get("pp", 1))
loss_rank = (world // pp) * (pp - 1) if pp > 1 and spec.get("pp_schedule", "1F1B") not in {"ZBVZeroBubble", "DualPipeV"} else 0
res.update(parse_logs(run_dir, warmup, loss_rank))
```
**Acceptance:** for a PP run, `final_loss` is a plausible cross-entropy (about `ln(128256) ≈ 11.8` for random tokens), not 0. Check `n_ranks_logged` in the smoke run to see which ranks actually print step lines on your launcher; do not assume it equals `world`.

---

## P1 — validity and operational fixes

### P1-1. Define weak scaling correctly; add a single-GPU baseline and scaling efficiency
TP splits one model over more GPUs without growing the global batch, so it belongs in strong scaling only (already enforced by P0-5). Add a one-GPU baseline with the same global tokens as the comparison sweeps:
```python
def phase0_baseline():
    for seq in [1024, 2048, 4096, 8192, 16384, 32768]:
        for mbs in [1, 2, 4]:
            for remat in ["selective", "full"]:
                yield mk(f"base_s{seq}_b{mbs}_{remat}", "single", 1, 1, seq_len=seq,
                         mbs=mbs, remat=remat, global_tokens=32 * seq, steps=30)
```
(register it in `SWEEPS`). In `aggregate.py` after `g` is built:
```python
base = g[(g.strategy == "single") & (g.status == "OK")].rename(columns={"global_tps": "single_tps"})
mk_ = [k for k in ["seq_len", "mbs", "remat", "tokens_per_step"] if k in g and k in base]
g = g.merge(base[mk_ + ["single_tps"]], on=mk_, how="left")
g["scaling_efficiency"] = g["global_tps"] / (g["world"] * g["single_tps"])
g.to_csv(out / "summary.csv", index=False)
```
Note that a 1-GPU run at `32*seq` tokens uses gradient accumulation; if a single GPU OOMs at long sequence, that is itself a result.

### P1-2. Classify OOM before TIMEOUT; record why a run failed
A run that OOMs and then hangs in NCCL teardown is currently labelled `TIMEOUT`.
```python
def classify(run_dir, rc, timed_out):
    text = "".join(p.read_text(errors="ignore")[-200_000:] for p in run_dir.glob("rank*.log"))
    if OOM_PAT.search(text):
        return "OOM"
    if timed_out:
        return "TIMEOUT"
    return "OK" if rc == 0 else "ERROR"
```
Store `rc`, `timed_out`, and a short `failure_reason` in the result dict. Add `--kill-on-bad-exit=1` to the `srun` command so one failed rank tears down the step instead of hanging the others.
**Acceptance:** a synthetic OOM log with non-zero exit gives `OOM`; a timed-out run whose log contains an OOM gives `OOM`.

### P1-3. Record the step's nodelist and topology, not just the job's
`SLURM_JOB_NODELIST` is the whole allocation; the step may use a subset, and dragonfly placement affects inter-node bandwidth, the exact variable Phase 3 studies. In `slurm/launch_titan.sh`, after `mkdir -p "$RUN_DIR"`, have rank 0 write `step_env_rank0.json` with `SLURM_STEP_NODELIST`, `SLURM_JOB_NODELIST`, `SLURM_STEP_ID`, `SLURM_JOB_ID`, hostname, `CUDA_VISIBLE_DEVICES`, and all `NCCL_*` / `FI_CXI_*` variables; load it into `results.jsonl` in `run_one` and use its `step_nodelist` as the run's `nodelist`. Do the same in `comm_bench.py` (`SLURM_STEP_NODELIST` first, then the job's).
**Acceptance:** `results.jsonl` contains `step_env.step_nodelist` matching `scontrol show hostnames` for that step.

### P1-4. Bound memory in `microbench/comm_bench.py` and state the bus-bandwidth convention
At `n = 16` and the default `--max-log2 30` the buffers `x`, `ag_out` (n×), `rs_in` (n×), `rs_out`, `y` total about `(2n+3) * nbytes ≈ 35 GiB`, which OOMs on 40 GB GPUs before the CUDA context and NCCL buffers. Skip sizes that exceed a fraction of free memory and free buffers between sizes:
```python
ap.add_argument("--max-total-gib", type=float, default=0.45,
                help="fraction of free GPU memory the buffers may use")
free, _ = torch.cuda.mem_get_info()
budget = a.max_total_gib * free
for lg in range(a.min_log2, a.max_log2 + 1):
    nbytes = 2 ** lg
    if nbytes * (2 * n + 3) > budget:
        if r == 0: print(f"skip nbytes={nbytes}: exceeds budget")
        continue
    ...
    del x, ag_out, rs_in, rs_out
    if n >= 2: del y
    torch.cuda.empty_cache()
```
Also `Path(a.out).parent.mkdir(parents=True, exist_ok=True)` before writing, and document that `bytes` is the per-rank input size with nccl-tests bus-bandwidth factors (all-reduce `2(n-1)/n`; all-gather/reduce-scatter `(n-1)` applied to the per-rank shard; p2p `1`). Optionally store `algbw_GBps` and the formula name per row.
**Acceptance:** `commbench.sbatch 4 4` completes on 40 GB nodes; skipped sizes are printed.

### P1-5. Give `slurm/commbench.sbatch` a job-level GPU request and derive the master from the step
Add `#SBATCH --gpus-per-node=4` (or pass `--gpus-per-node` on the command line) and compute `MASTER_ADDR` inside the step from `SLURM_STEP_NODELIST`:
```bash
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -t 00:30:00
#SBATCH --exclusive
#SBATCH --gpus-per-node=4
...
srun --gpus-per-node="$1" --ntasks-per-node="$2" --gpu-bind=none --kill-on-bad-exit=1 bash -c '
  export MASTER_ADDR=$(scontrol show hostnames "$SLURM_STEP_NODELIST" | head -n1)
  export MASTER_PORT=29511
  export RANK=$SLURM_PROCID WORLD_SIZE=$SLURM_NTASKS LOCAL_RANK=$SLURM_LOCALID
  python microbench/comm_bench.py --out results/comm/N${SLURM_NNODES}_g${SLURM_NTASKS_PER_NODE}.json'
```
For the 4 nodes × 1 GPU inter-node case, request `--gpus-per-node=1` at submission so the other three GPUs are not held idle. Update the usage comments accordingly.

### P1-6. Fill in the Slingshot/NCCL environment block from NERSC's current docs, and verify the transport
`env/perlmutter_env.sh` currently contains only a pointer. Copy the exact recommended block (NCCL network selection, `FI_CXI_*`, GDR level) from NERSC's current PyTorch/distributed-training page rather than from memory, since these values change between software releases. Then make the transport check part of the workflow: run the smoke inter-node job once with `NCCL_DEBUG=INFO` and confirm rank 0's log shows the libfabric/OFI network and not `NET/Socket`.
**Acceptance:** the rank-0 log of a 2-node smoke run contains the OFI transport and no `NET/Socket`. Do not submit inter-node sweeps with `NCCL_DEBUG=WARN` before this has been checked once.

### P1-8. Pin TorchTitan and PyTorch
`env/setup_perlmutter.sh` installs the latest nightly and only clones `main` if the directory is absent, so a later `main` can change recipe imports and fields.
```bash
TORCHTITAN_COMMIT=${TORCHTITAN_COMMIT:-c1522ec}
if [ ! -d "$TORCHTITAN_ROOT/.git" ]; then git clone https://github.com/pytorch/torchtitan.git "$TORCHTITAN_ROOT"; fi
cd "$TORCHTITAN_ROOT" && git fetch --all --tags && git checkout "$TORCHTITAN_COMMIT"
pip install --pre torch --index-url "https://download.pytorch.org/whl/nightly/${CUDA_TAG}"   # pin the exact nightly this commit requires; record it below
pip install -r requirements.txt && pip install -e .
pip freeze > "$REPO_ROOT/env/requirements.lock.txt"
git rev-parse HEAD > "$REPO_ROOT/env/torchtitan_commit.txt"
nvidia-smi > "$REPO_ROOT/env/nvidia_smi.txt" 2>/dev/null || true
```
Install `requirements.txt` after the checkout, and add an import smoke test (`python -c "import torchtitan, torch; print(torch.__version__, torch.version.cuda)"`) at the end. Choose the torch nightly version from the pin that the selected TorchTitan commit documents; check that the wheel's CUDA runtime is supported by Perlmutter's driver.

### P1-9. Make long sweeps survive the wall-time limit
`phase2_intra` is 149 configs (447 runs at `--repeats 3`). `run_sweep.py` already skips completed names, so add requeue and split by strategy:
```bash
#SBATCH --requeue
#SBATCH --open-mode=append
# raise -t up to the regular-QOS maximum listed on NERSC's "Queues and Charges" page

for s in ddp fsdp tp pp; do
  sbatch -A <proj>_g -N 1 slurm/sweep.sbatch phase2_intra results/p2 --only "p2_${s}_" --repeats 3
done
```
Make the completed-run scan tolerant of a partially written last line:
```python
def read_jsonl(path):
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue
done = {r["name"] for r in read_jsonl(rj)} if not a.force else set()
```
**Acceptance:** a requeued job restarts at the first unfinished config; no completed config is rerun.

### P1-10. Label the "DDP" rows correctly
In this TorchTitan, `dp_replicate > 1` with `dp_shard = 1` is implemented by the FSDP2 machinery with a replicate-only mesh (`distributed/fsdp.py` builds `DataParallelMeshDims(shard=None, replicate="dp_replicate")`), not `torch.nn.parallel.DistributedDataParallel`. Record it in results and say so in tables and plot legends:
```python
res["dp_impl"] = {"ddp": "fsdp2_replicate_only", "fsdp": "fsdp2_shard"}.get(spec.get("strategy"), "n/a")
```
Label the strategy "DDP (FSDP2 replicate)". If your proposal requires classic DDP, add a separate `ddp_torch` strategy and keep it out of the `ddp` rows.

### P1-11. Make the Nsight window land in steady state
`launch_titan.sh` defaults to `--delay 90 --duration 20` while `phase6_profile` runs only 30 steps, so the capture can miss the run entirely. Expose the flag and lengthen the profile runs:
```python
ap.add_argument("--nsys", action="store_true", help="wrap ranks in nsys")
res = run_one(spec_r, out, a.timeout, a.warmup, extra_env={"NSYS": "1"} if a.nsys else None)
```
```python
def phase6_profile():
    for s, seq in product(["ddp", "fsdp", "tp", "pp"], [2048, 16384]):
        for n, g in [(1, 4), (4, 1)]:
            yield mk(f"p6_{s}_{n}x{g}_s{seq}", s, n, g, seq_len=seq, mbs=2,
                     steps=60, profile=True, profile_freq=40, global_tokens=32 * seq)
```
Set `NSYS_DELAY` from a pilot measurement (startup time + steady-state steps × step time) rather than a guess. For exact alignment, use `nsys profile --capture-range=cudaProfilerApi` and call `torch.cuda.profiler.start()/stop()` around the profiled steps.
**Acceptance:** each profiled run directory has an `nsys_rank0.nsys-rep`, and `nsys stats --report cuda_gpu_kern_sum` shows steady-state kernels.

---

## P2 — coverage and polish

### P2-1. Include the global-batch key in every grouping
Every table/plot grouping should include `tokens_per_step` (or filter to one value). For `topology.csv`, do not take `max` across different `mbs`/`remat` without saying so:
```python
p = (t3.groupby(["strategy", "seq_len", "mbs", "remat", "tokens_per_step", "topo"])
        .global_tps.max().unstack("topo"))
```

### P2-2. Make `trace_overlap.py` use one steady-state iteration and report per rank
The window currently spans every kernel in the trace (including warmup and several profiler iterations), and the printed summary averages ranks, which hides PP stage imbalance.
```python
steps = sorted(e["ts"] for e in ev if e.get("ph") == "X"
               and str(e.get("name", "")).startswith("ProfilerStep#"))
if len(steps) >= 2:
    start, end = steps[-2], steps[-1]
    ev = [e for e in ev if start <= e.get("ts", 0) <= end]
...
if not allc:
    return None
```
Write per-rank output (`groupby(["run", "rank"])`) to a second CSV and print both per-rank and per-run min/mean/max.

### P2-3. Count device-to-device memcpy as P2P in `trace_overlap.py`
Some P2P transfers show up as memcpy events instead of `nccl*` kernels:
```python
if e.get("cat") in {"gpu_memcpy", "memcpy", "gpu_memcpy_d2d"}:
    if "DtoD" in n or "Device to Device" in n:
        p2p.append([s, s + d])
    continue
```
Validate on one PP trace that `p2p_ms` is non-zero and consistent with activation size divided by link bandwidth.

### P2-4. Pin the synthetic batches
`SyntheticDataLoader` keeps batches in pageable CPU memory, so TorchTitan's `non_blocking` host-to-device copy is not asynchronous. Pin the tensors when constructing them (do not move the dataset to GPU, which would inflate the measured footprint):
```python
input=torch.randint(..., generator=g).pin_memory(),
labels=torch.randint(..., generator=g).pin_memory(),
positions=positions.clone().pin_memory(),
padding_mask=torch.zeros(n, dtype=torch.bool).pin_memory(),
```
Also: `attn_backend="flex"` currently gets `max_num_documents=None`; either supply what flex needs for per-document masking or restrict the sweeps to `varlen` and say so in the README. (Keep `loss_token_counts = n`; every synthetic label is valid.)

### P2-5. Make the tokenizer-assets path independent of the working directory
```python
hf_assets_path=os.environ.get(
    "HF_ASSETS", os.path.join(os.environ.get("TORCHTITAN_ROOT", "."), "tests/assets/tokenizer"))
```
and assert that `TORCHTITAN_ROOT` exists before the non-Slurm `torchrun` path.

### P2-6. Avoid MASTER_PORT collisions
Python string hashing is randomized per process, so the current `29500 + hash(name) % 2000` can collide between concurrent jobs. Derive a base from the Slurm job id and a stable hash:
```python
import hashlib
h = int(hashlib.sha1(spec["name"].encode()).hexdigest(), 16) % 1000
env["MASTER_PORT"] = str(29500 + (int(os.environ.get("SLURM_JOB_ID", "0")) % 1000) + h)
```
(Keep the result below 65535.)

### P2-7. Add a real 40 GB vs 80 GB comparison and record the device
`mem_fraction` caps only the PyTorch caching allocator, so it is an emulation, not a hardware comparison. Keep it, and also run `-C "gpu&hbm80g"`:
```bash
sbatch -A <proj>_g -N 1 -C "gpu&hbm80g" slurm/sweep.sbatch phase2_intra results/p2_80g --repeats 3
```
Add `device_name` and `total_memory_gib` (from `torch.cuda.get_device_properties`) to each `mem_rank*.json`, carry them into results, and group by device in `aggregate.py`. Never merge 40 GB and 80 GB rows into one OOM boundary.

### P2-8. Record the pipeline split
Log the per-stage layer counts TorchTitan prints (embedding and `lm_head` make the first/last stages heavier) into `results.jsonl` so a PP throughput point can be interpreted. If you want to tune the split, check the exact field names in `torchtitan/config/parallelism.py` (first/last-stage layer-count options) before adding them to `Spec`.

### P2-9. Make `oom_search.py` use the same batch convention as the sweeps
Pass `global_tokens=32 * seq` so the OOM boundary is measured at the same global batch as the main sweeps, and re-test the final boundary (`ok(best)` and `not ok(best + step)`) before printing it, since OOM can be non-monotonic with allocator fragmentation.

### P2-10. Record the environment with each result set
Save `pip freeze`, `nvidia-smi`, the TorchTitan commit, and the Slurm job script alongside `results/`, so any figure can be reproduced from its inputs.

### P2-11. Update README claims to match this document
* Replace "dtype = bfloat16 for every strategy" with the standard-mixed-precision default and the bf16 ablation (P0-7).
* Replace the PP "untied head" caveat with "all strategies untied" (P0-8) and describe the PP microbatch policy (P0-4).
* Label "DDP" as "DDP (FSDP2 replicate)" (P1-10).
* State that `mem_fraction` is an allocator cap, not a hardware equivalent (P2-7).
* Keep the MFU description as is: TorchTitan's A100 peak of 312 TFLOPS is the dense BF16 figure, so the logged `mfu` needs no correction.

---

## Suggested patch order
1. P0-1, P0-2: make the existing analysis run.
2. P0-4, P0-5, P0-6: make the config set valid and comparable.
3. P0-7, P0-8, P0-9: make the comparison scientifically meaningful.
4. P1-1 to P1-3: baseline, failure classification, topology metadata.
5. P1-4 to P1-6, P1-8: communication benchmark, environment, pinning.
6. P1-9 to P1-11: scheduling, labelling, Nsight.
7. P2.

## Config sanity check (run after P0-4/P0-5/P0-6)
```bash
python - <<'PY'
import sys
sys.path.insert(0, "driver")
from sweeps import SWEEPS
for name, fn in SWEEPS.items():
    for s in fn():
        world = s["nodes"] * s["gpn"]
        tp, pp, m = s.get("tp", 1), s.get("pp", 1), s.get("pp_microbatches", 1)
        assert tp <= 8, (name, s["name"], tp)
        assert tp * pp * s.get("dp_replicate", 1) * max(s.get("dp_shard", 1), 1) == world, s["name"]
        if pp > 1 and m < pp and "_m" not in s["name"]:
            raise AssertionError(f"{s['name']}: pp_microbatches {m} < pp {pp} outside the sensitivity sweep")
        gt = s.get("global_tokens", -1)
        if gt > 0:
            dp = world // (tp * pp)
            per_group = s.get("mbs", 1) * s["seq_len"] * (m if pp > 1 else 1) * dp
            assert gt % per_group == 0, (s["name"], gt, per_group)
        print(f"{name:18} {s['name']:32} world={world:2} tp={tp:2} pp={pp:2} m={m:2}")
PY
```
`driver/validate.py` run on a GPU is the final gate; it catches TorchTitan-level constraints that this script cannot.
