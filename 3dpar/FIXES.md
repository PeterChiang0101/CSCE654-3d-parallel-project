# Suggested fixes for `3dpar`

> **Superseded by `FIXES_NEW.md`.** That document is the verified list and has
> been applied to the project. This file is kept for history; some items here
> (notably the CPU-allocation, login-node-GPU, and MFU-denominator claims) were
> dropped or corrected in the newer review.

**Status:** review only. No source files were modified.
**Companion document:** `REASONING.md` contains the evidence, failure reproductions, and the scientific rationale for each item.
**IDs** (`P0-1`, `P1-2`, …) match between the two files.

Apply in the order listed. `P0` items change the meaning of the results; fix them before spending GPU time. `P1` items are needed for a defensible/operational run. `P2` items are coverage and polish.

---

## P0 — blockers: results are wrong or the first production run will fail

### P0-1. Make the per-rank memory files discoverable

`titan_recipes/bench.py` writes to `<run_dir>/titan_out/mem_rank*.json`
(`out_dir` is set at `driver/run_sweep.py:65`), but `driver/run_sweep.py:43`
only globs `<run_dir>/mem_rank*.json`.

**Patch `driver/run_sweep.py`** (replace the single `glob`):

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
        out["peak_alloc_gib_per_rank"] = {
            m["rank"]: round(m["max_allocated_gib"], 2) for m in mem
        }
```

**Also make the write location explicit** so it cannot drift again. In
`titan_recipes/bench.py:89`:

```python
    # mem dumps belong at the run root, where run_sweep.py looks for them
    _register_mem_dump(os.environ.get("RUN_DIR", s.out_dir))
```

`RUN_DIR` is already exported by `run_sweep.py:68`.

**Acceptance:** after one smoke run:

```bash
find results/smoke/smoke_pp -name 'mem_rank*.json'
python - <<'PY'
import json, pathlib
r = pathlib.Path("results/smoke/smoke_pp")
print([json.loads(p.read_text())["rank"] for p in r.glob("mem_rank*.json")])
PY
```

The ranks present should equal `world` (all ranks), and
`results.jsonl` should contain `peak_alloc_gib_max_rank`.

---

### P0-2. Harden `analysis/aggregate.py` against missing/NaN data and mixed statuses

`analysis/aggregate.py:26` raises `KeyError` when no `mem_rank*.json` was
found (which P0-1 makes common), `analysis/aggregate.py:32` raises
`ValueError: idxmax ... all NA` when a group has only `OK` rows with
`global_tps == None`, and `analysis/aggregate.py:23` reports a mixed
`OK`/`OOM` repeat group as `OK` because it takes the mode.

**Patch `analysis/aggregate.py`**, replacing lines 16–38 with the following
(or the equivalent):

```python
df = pd.concat([pd.read_json(f, lines=True) for f in a.files], ignore_index=True)

# Columns that may be absent entirely (e.g. a run with no mem dump).
for c in ["strategy", "topo", "seq_len", "mbs", "remat", "mem_fraction",
          "pp_microbatches", "tp", "pp", "world", "global_tokens"]:
    if c not in df:
        df[c] = None
for c in ["global_tps", "mfu", "tflops_per_gpu",
          "peak_alloc_gib_max_rank", "peak_reserved_gib_max_rank"]:
    if c not in df:
        df[c] = float("nan")

# Global tokens actually processed per optimizer step.  TorchTitan's
# `training.num_tokens_per_train_step` is already the global per-step count
# (gradient accumulation makes up the difference); `-1` means "use one
# microbatch group per step".  Fall back to the microbatch-group size only
# when the explicit global count is absent or -1.
df["dp_degree"] = (
    pd.to_numeric(df["world"], errors="coerce")
    / (pd.to_numeric(df["tp"], errors="coerce").fillna(1)
       * pd.to_numeric(df["pp"], errors="coerce").fillna(1))
)
micro_tokens_per_group = (
    pd.to_numeric(df["mbs"], errors="coerce")
    * pd.to_numeric(df["seq_len"], errors="coerce")
    * pd.to_numeric(df["pp_microbatches"], errors="coerce").fillna(1)
    * df["dp_degree"]
)
df["tokens_per_step"] = micro_tokens_per_group
if "global_tokens" in df:
    global_tokens = pd.to_numeric(df["global_tokens"], errors="coerce")
    df["tokens_per_step"] = global_tokens.where(
        global_tokens > 0, micro_tokens_per_group
    )

STATUS_RANK = {"OK": 0, "OOM": 1, "TIMEOUT": 2, "ERROR": 3}

def combine_status(s):
    """Worst status wins, so a single OOM repeat is never hidden by OK."""
    vals = list(s)
    if all(v == "OK" for v in vals):
        return "OK"
    return max(vals, key=lambda v: STATUS_RANK.get(v, 99))

keys = ["strategy", "topo", "seq_len", "mbs", "remat", "mem_fraction",
        "pp_microbatches", "world", "tokens_per_step"]
keys = [k for k in keys if k in df]
g = (df.assign(**{k: df[k].fillna(-1) for k in keys})
       .groupby(keys, dropna=False)
       .agg(status=("status", combine_status),
            n=("status", "size"),
            n_ok=("status", lambda s: int((s == "OK").sum())),
            global_tps=("global_tps", "median"),
            tps_std=("global_tps", "std"),
            mfu=("mfu", "median"),
            tflops_per_gpu=("tflops_per_gpu", "median"),
            peak_gib=("peak_alloc_gib_max_rank", "max"))
       .reset_index())
g.to_csv(out / "summary.csv", index=False)

# ---- decision matrix -------------------------------------------------------
# Compare only runs that actually produced throughput, and only across the
# same global tokens/step.
cell = ["topo", "seq_len", "mem_fraction", "tokens_per_step"]
ok = g[(g.status == "OK") & g.global_tps.notna()].copy()
if len(ok):
    best = ok.loc[ok.groupby(cell)["global_tps"].idxmax()]
else:
    best = ok.iloc[0:0]
dm = best[cell + ["strategy", "remat", "global_tps", "mfu", "peak_gib"]].rename(
    columns={"strategy": "best"}
)
allcells = g[cell].drop_duplicates()
oom = (g[g.status == "OOM"]
       .groupby(cell)["strategy"]
       .apply(lambda s: ",".join(sorted(set(s))))
       .rename("OOM_strategies"))
dm = (allcells.merge(dm, on=cell, how="left")
              .merge(oom, on=cell, how="left")
              .sort_values(cell))
dm.to_csv(out / "decision_matrix.csv", index=False)
(out / "decision_matrix.txt").write_text(dm.round(2).to_string(index=False))
```

**Also guard the plotting section** so a missing `topo`/`mem_fraction` cannot
crash the whole script:

```python
plot_keys = [c for c in ["topo", "mem_fraction"] if c in ok.columns]
if len(ok) and len(plot_keys) == 2:
    for (topo, mf), sub in ok.groupby(plot_keys):
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for s, d in sub.groupby("strategy"):
            d = d.loc[d.groupby("seq_len")["global_tps"].idxmax()].sort_values("seq_len")
            ax[0].plot(d.seq_len, d.global_tps, "o-", label=s)
            ax[1].plot(d.seq_len, d.peak_gib, "o-", label=s)
        ax[0].set_xscale("log", base=2); ax[1].set_xscale("log", base=2)
        ax[0].set_xlabel("sequence length"); ax[1].set_xlabel("sequence length")
        ax[0].set_title(f"global tokens/s\n{topo}, mem_fraction={mf}")
        ax[1].set_title(f"peak allocated GiB\n{topo}, mem_fraction={mf}")
        ax[0].legend(); plt.tight_layout()
        plt.savefig(out / f"crossover_{topo}_mf{mf}.png", dpi=150)
        plt.close()
```

And in `analysis/aggregate.py:55`, make the topology comparison explicit and
name the ratio unambiguously:

```python
if {"1x4", "4x1"} <= set(p.columns):
    # how many times slower inter-node is than intra-node (>1 = inter slower)
    p["inter_slowdown_vs_intra"] = p["1x4"] / p["4x1"]
```

**Acceptance:** these must not crash:

```bash
python analysis/aggregate.py results/smoke/results.jsonl --out /tmp/figs
# synthetic edge cases
python - <<'PY'
import json, pathlib
p = pathlib.Path("/tmp/agg_edge"); p.mkdir(exist_ok=True)
(p/"results.jsonl").write_text("\n".join([
    json.dumps({"name":"a","status":"OK","strategy":"tp","topo":"1x4","seq_len":1024,
                "mbs":1,"world":4,"mfu":None,"tflops_per_gpu":None,"global_tps":None}),
    json.dumps({"name":"b","status":"OOM","strategy":"pp","topo":"1x4","seq_len":1024,
                "mbs":1,"world":4}),
]))
PY
python analysis/aggregate.py /tmp/agg_edge/results.jsonl --out /tmp/figs_edge
```

The mixed `OK`/`OOM` cell must show `status == "OOM"` and `n_ok < n`.

---

### P0-3. Stop over-subscribing CPUs in `srun`

`driver/run_sweep.py:74` passes `-c 32` while also requesting
`--ntasks-per-node 4`. Perlmutter GPU nodes have **64** physical cores, so
4 × 32 = 128 requested. Depending on Slurm configuration this either fails the
step or oversubscribes it.

**Patch `driver/run_sweep.py`**, replace the `srun` command construction:

```python
    # Perlmutter GPU nodes: 64 cores / 4 GPUs.  Let the user override.
    cpus_per_task = int(os.environ.get("CPUS_PER_TASK", "16"))
    if "SLURM_JOB_ID" in os.environ:
        cmd = [
            "srun", "-N", str(nodes),
            "--ntasks-per-node", str(gpn),
            "--gpus-per-node", str(gpn),
            "--gpu-bind=none",
            "--cpus-per-task", str(cpus_per_task),
            "--kill-on-bad-exit=1",
            str(REPO / "slurm/launch_titan.sh"),
        ]
```

16 is a safe default for all `gpn` used here (1, 2, 4). If a future dataloader
is CPU-heavy, set `CPUS_PER_TASK` from `64 // gpn`. Do **not** hard-code 32.

**Acceptance:** in a 1-node debug allocation, `srun` must start without a
"More processors requested than permitted" error, and all 4 rank logs must
appear.

---

### P0-4. Balance PP microbatches with the pipeline depth (`m >= pp`)

`driver/sweeps.py:9,24` uses a fixed `PP_MB = 8`. Consequences:

* `pp=16` (`phase4_weak`, `phase4_strong`) gets `m=8 < pp`, so TorchTitan warns
  about a pipeline bubble and the run is not a valid 1F1B configuration.
* `phase2_intra` PP sensitivity uses `m=1,2`, both `< pp=4`.
* At `pp=4`, `m=8` processes **twice** as many tokens per step as DDP/FSDP at
  the same `mbs`, so the strategy comparison is confounded (see P0-6).

**Patch `driver/sweeps.py`**:

```python
# One microbatch per pipeline stage is the token-balanced default:
#   PP-only:     m = pp
#   hybrid DP×TP×PP: m = tp * pp
# Larger m is a PP-tuning experiment, not the default comparison.
# (The old fixed PP_MB = 8 is removed.)


def strategy_spec(strategy, world, **kw):
    base = dict(dp_replicate=1, dp_shard=1, tp=1, pp=1)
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
        # m < pp is a bubble-only configuration; clamp to pp.
        base["pp_microbatches"] = max(
            world, kw.pop("pp_microbatches", world)
        )
    elif strategy == "hybrid":
        pass
    else:
        raise ValueError(strategy)
    base.update(kw)
    return base
```

Then fix the PP sensitivity sweep (`driver/sweeps.py:58-59`):

```python
    # Keep global tokens/step fixed while varying bubble size.
    for m in [4, 8, 16]:  # multiples of pp=4
        yield mk(f"p2_pp_m{m}", "pp", 1, 4, seq_len=4096, mbs=2,
                 pp_microbatches=m, global_tokens=32 * 4096)
```

And fix the hybrid grid (`driver/sweeps.py:96-100`) so each PP stage carries
the same per-GPU token count as DDP/FSDP:

```python
def hybrid8():
    for dp, tp, pp in [(2, 2, 2), (1, 4, 2), (2, 4, 1), (4, 2, 1), (1, 2, 4)]:
        yield mk(f"h8_dp{dp}_tp{tp}_pp{pp}", "hybrid", 2, 4,
                 dp_shard=dp, tp=tp, pp=pp,
                 pp_microbatches=(tp * pp if pp > 1 else 1),
                 seq_len=4096, mbs=2, global_tokens=32 * 4096)
```

**Acceptance:** every PP spec has `pp_microbatches >= pp`; for a pure PP run,
`global_tps` at the same `tokens_per_step` should be in the same ballpark as
DDP/FSDP, not 2× higher.

---

### P0-5. Do not emit `tp=16` for a 1B model with 8 KV heads

`driver/sweeps.py:69` (`phase4_weak`, `nodes=4, gpn=4`) and
`driver/sweeps.py:76` (`phase4_strong`, `(4,4)`) both produce `world=16` and
therefore `tp=16`. The 1B flavor has `n_heads=32`, `n_kv_heads=8`, so TP must
divide 8; `tp=16` fails TorchTitan's `n_kv_heads % tp` check.

**Patch `driver/sweeps.py`**:

```python
def phase4_weak():
    # TP does not weak-scale here: doubling TP splits the same model over more
    # GPUs without increasing global tokens.  Use phase4_strong for TP.
    for n, s in product([1, 2, 4], ["ddp", "fsdp", "pp"]):
        yield mk(f"p4w_{s}_n{n}", s, n, 4, seq_len=4096, mbs=2)


def phase4_strong():
    G = 16 * 4096
    for (n, g), s in product([(1, 1), (1, 2), (1, 4), (2, 4), (4, 4)],
                             ["ddp", "fsdp", "tp", "pp"]):
        if n * g == 1 and s != "ddp":
            continue
        if s == "tp" and n * g > 8:
            continue          # 1B has only 8 KV heads
        st = "single" if n * g == 1 else s
        yield mk(f"p4s_{s}_{n}x{g}", st, n, g, seq_len=4096, mbs=1,
                 global_tokens=G)
```

Add a cheap guard in `mk` so a future sweep cannot silently reintroduce it:

```python
def mk(name, strategy, nodes, gpn, **kw):
    world = nodes * gpn
    d = strategy_spec(strategy, world, **kw)
    if d.get("tp", 1) > 8:
        raise ValueError(f"{name}: tp={d['tp']} exceeds 8 KV heads for LLaMA-3.2-1B")
    ...
```

**Acceptance:** `python driver/validate.py --sweep phase4_weak` and
`--sweep phase4_strong` must have no `tp=16` specs and no `FAIL`.

---

### P0-6. Hold global tokens per optimizer step constant across strategies

At fixed `mbs`, the strategies currently process different global batches:

| strategy | DP | PP microbatches | global tokens/step |
|---|---:|---:|---:|
| DDP / FSDP | 4 | 1 | `4 * mbs * seq` |
| TP | 1 | 1 | `mbs * seq` |
| PP | 1 | 8 (old default) | `8 * mbs * seq` |

`global_tps` is a rate, but a larger batch also changes MFU and step time, so
the crossover is not a like-for-like comparison. TorchTitan's
`training.num_tokens_per_train_step` is global and divisible by
`microbatch_tokens * num_pp_microbatches * dp_degree`; it is the correct knob.

**Patch `driver/sweeps.py`** to pass `global_tokens=32 * seq` in the
comparison sweeps (`phase2_intra`, `phase3_topology`, `phase5_memory`,
`phase6_profile`, `hybrid8`). For example:

```python
def phase2_intra():
    for s, seq, mbs, remat in product(
        ["ddp", "fsdp", "tp", "pp"],
        [1024, 2048, 4096, 8192, 16384, 32768],
        [1, 2, 4],
        ["selective", "full"],
    ):
        yield mk(f"p2_{s}_s{seq}_b{mbs}_{remat}", s, 1, 4,
                 seq_len=seq, mbs=mbs, remat=remat,
                 global_tokens=32 * seq)
```

```python
def phase3_topology():
    for (n, g), s, seq in product(
        [(1, 4), (2, 2), (4, 1)],
        ["ddp", "fsdp", "tp", "pp"],
        [2048, 8192],
    ):
        yield mk(f"p3_{s}_{n}x{g}_s{seq}", s, n, g,
                 seq_len=seq, mbs=2, global_tokens=32 * seq)
```

```python
def phase5_memory():
    for frac, s, seq in product(
        [0.5, 0.35], ["ddp", "fsdp", "tp", "pp"], [2048, 8192, 16384]
    ):
        yield mk(f"p5_{s}_f{frac}_s{seq}", s, 1, 4,
                 seq_len=seq, mbs=1, mem_fraction=frac,
                 global_tokens=32 * seq)
```

```python
def phase6_profile():
    for s, seq in product(["ddp", "fsdp", "tp", "pp"], [2048, 16384]):
        for n, g in [(1, 4), (4, 1)]:
            yield mk(f"p6_{s}_{n}x{g}_s{seq}", s, n, g,
                     seq_len=seq, mbs=2, steps=30, profile=True,
                     global_tokens=32 * seq)
```

`32 * seq` is chosen so every current combination is divisible:
`mbs <= 4`, `pp <= 16`, `dp <= 16`. If you add larger `mbs`/`pp`, increase the
multiplier or compute `G` from the largest microbatch in the sweep.

**Do not** apply a fixed `global_tokens` to `phase4_weak`: weak scaling is
supposed to grow global tokens with world size. P0-4 makes that growth
token-balanced (`m=pp`), and P1-1 removes TP from the weak-scaling set.

**Acceptance:** for each `(seq, remat, tokens_per_step)` cell, all strategies
must have `tokens_per_step` equal. The `tokens_per_step` column added in P0-2
makes this checkable before plotting.

---

### P0-7. Use standard mixed precision for the main memory/throughput claims

`titan_recipes/bench.py:48` sets `dtype="bfloat16"`. In this TorchTitan,
`training.dtype` is the **storage dtype for parameters, gradients, and
optimizer states**, not the usual "bf16 compute + fp32 master weights" mixed
precision. The resulting memory footprint is roughly half of standard
mixed-precision training, so the OOM boundaries are optimistic and not
comparable to common practice.

**Patch `titan_recipes/bench.py`**:

```python
    dtype: str = "float32"
    """float32 = standard mixed precision (bf16 param/compute copies, fp32 master).
    bfloat16 = full-bf16 ablation; keep only as a separately labelled run."""
```

and make the intent explicit in `TrainingConfig`:

```python
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=s.mbs * s.seq_len,
            num_tokens_per_train_step=s.global_tokens,
            max_context_length=s.seq_len,
            steps=s.steps,
            dtype=s.dtype,
            mixed_precision_param="bfloat16",
        ),
```

Then run the bf16 version as a deliberate ablation, not the default:

```bash
python driver/run_sweep.py --sweep smoke --out results/smoke_bf16 ...  # with dtype=bfloat16
```

Better: add a `precision` field to the run name so the two are never merged:

```python
    spec["name"] = f"{spec['name']}_{'bf16' if spec.get('dtype') == 'bfloat16' else 'mp'}"
```

**Acceptance:** a startup log or a one-step probe must show fp32 master
parameters and bf16 compute for every strategy. At minimum, record the
`TrainingConfig.dtype` / `mixed_precision_param` in `spec.json` and in
`results.jsonl`, then compare a single-GPU `float32` vs `bfloat16` run:
the full-bf16 peak should be clearly lower.

---

### P0-8. Untie embeddings for every strategy, not only PP

`titan_recipes/bench.py:110-114` unties `lm_head` only when `pp > 1`.
LLaMA-3.2-1B is tied; PP therefore has ~262M extra parameters (~0.5 GiB in
bf16, more with grads/optimizer state) while DDP/FSDP/TP keep the tied model.
That is a systematic memory bias against PP.

**Patch `titan_recipes/bench.py`**:

```python
    untie_embeddings: bool = True
    """TorchTitan requires untied embeddings with PP.  Untie everywhere so the
    parameter count is identical across strategies."""
```

and keep the existing condition:

```python
    if s.pp > 1 or s.untie_embeddings:
        model.enable_weight_tying = False
        model.tok_embeddings.param_init = {"weight": partial(nn.init.normal_, std=1.0)}
```

If you want a tied-embedding ablation, restrict it to non-PP runs and give it a
distinct name; do not mix it into the main table.

**Acceptance:** the model parameter count logged by TorchTitan
(`Model ... total parameters`) must be identical for DDP/FSDP/TP/PP at the same
`seq_len`.

---

### P0-9. Parse loss from the loss-visible PP rank, and throughput from all ranks

`driver/run_sweep.py:27` reads every `rank*.log`. TorchTitan's console logger
prints the step line on **all** ranks, but under 1F1B only the last pipeline
stage computes a real loss; other stages log a zero/dummy loss. Consequences:
`n_logged_steps` is inflated by `world`, and PP `final_loss` can be 0.

**Patch `driver/run_sweep.py`** with a rank-aware parser:

```python
def parse_logs(run_dir: Path, warmup: int, loss_rank: int = 0):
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
                steps.append(dict(
                    step=int(m[1]), loss=m[2], mem_pct=float(m[5]),
                    tps_per_gpu=float(m[6].replace(",", "")),
                    tflops_per_gpu=float(m[7].replace(",", "")),
                    mfu=None if m[8] == "N/A" else float(m[8]),
                ))
        if steps:
            per_rank[rank] = steps

    if not per_rank:
        return {}

    # Throughput: median over every rank and every steady-state step.
    steady_all = [s for steps in per_rank.values() for s in steps
                  if s["step"] > warmup]
    # Loss: only the last pipeline stage (or rank 0 without PP).
    loss_source = per_rank.get(loss_rank) or per_rank[min(per_rank)]
    steady_loss = [s for s in loss_source if s["step"] > warmup]

    out = dict(
        n_logged_steps=sum(len(s) for s in per_rank.values()),
        n_steady=len(steady_all),
        n_ranks_logged=len(per_rank),
    )
    if steady_all:
        def med(k):
            v = sorted(s[k] for s in steady_all if s[k] is not None)
            return v[len(v) // 2] if v else None
        out.update(
            tps_per_gpu=med("tps_per_gpu"),
            tflops_per_gpu=med("tflops_per_gpu"),
            mfu=med("mfu"),
        )
    if steady_loss:
        out["final_loss"] = steady_loss[-1]["loss"]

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
        out["peak_alloc_gib_per_rank"] = {
            m["rank"]: round(m["max_allocated_gib"], 2) for m in mem
        }
    return out
```

Compute `loss_rank` in `run_one` and pass it:

```python
    pp = int(spec.get("pp", 1))
    world = nodes * gpn
    loss_rank = (world // pp) * (pp - 1) if pp > 1 else 0
    res.update(parse_logs(run_dir, warmup, loss_rank))
```

For the V schedules (`ZBVZeroBubble`, `DualPipeV`) the loss rank is 0; this
recipe uses `1F1B`, so the formula above is correct. If you add V schedules,
branch on `spec["pp_schedule"]`.

**Acceptance:** for a PP run, `n_logged_steps` should be approximately
`steps * world` (or filter to one rank if you prefer per-rank counts), and
`final_loss` must be a plausible cross-entropy (≈`ln(128256) ≈ 11.76` for
random tokens), not 0.

---

## P1 — validity and operational fixes

### P1-1. Define weak scaling correctly; add a single-GPU baseline and efficiency

`phase4_weak` currently includes TP. TP shards one model over more GPUs without
increasing global tokens, so per-GPU work falls as world grows; that is strong
scaling, not weak scaling. Also, without a single-GPU baseline there is no
denominator for scaling efficiency.

**Patch `driver/sweeps.py`:**

```python
def phase0_baseline():
    """One GPU, same global tokens/step as the comparison sweeps."""
    for seq in [1024, 2048, 4096, 8192, 16384, 32768]:
        for mbs in [1, 2, 4]:
            for remat in ["selective", "full"]:
                yield mk(f"base_s{seq}_b{mbs}_{remat}", "single", 1, 1,
                         seq_len=seq, mbs=mbs, remat=remat,
                         global_tokens=32 * seq, steps=30)


def phase4_weak():
    """Per-GPU work constant; global tokens grow with DP/PP (not TP)."""
    for n, s in product([1, 2, 4], ["ddp", "fsdp", "pp"]):
        yield mk(f"p4w_{s}_n{n}", s, n, 4, seq_len=4096, mbs=2)
```

Add `phase0_baseline` to `SWEEPS`.

**Patch `analysis/aggregate.py`** after `g` is built:

```python
# Scaling efficiency relative to a one-GPU run with the same global batch.
base = g[(g.strategy == "single") & (g.status == "OK")].copy()
base = base.rename(columns={"global_tps": "single_tps"})
merge_keys = ["seq_len", "mbs", "remat", "tokens_per_step"]
merge_keys = [k for k in merge_keys if k in g.columns and k in base.columns]
g = g.merge(base[merge_keys + ["single_tps"]], on=merge_keys, how="left")
g["scaling_efficiency"] = g["global_tps"] / (g["world"] * g["single_tps"])
g.to_csv(out / "summary.csv", index=False)  # write again with the new columns
```

For TP, use `phase4_strong` (fixed global tokens) and report
`global_tps / world` flatness; do not put TP on the weak-scaling plot.

**Acceptance:** `summary.csv` has `scaling_efficiency`; single-GPU rows equal
1.0; DDP/FSDP/PP weak-scaling curves are plotted against world size.

---

### P1-2. Classify OOM before TIMEOUT; record the failure reason

`driver/run_sweep.py:51-57` checks `timed_out` first. A run that OOMs and then
hangs (common with NCCL teardown) is reported as `TIMEOUT`, hiding the OOM.
`run_sweep.py` also discards `rc` and the timeout flag in the result.

**Patch `driver/run_sweep.py`:**

```python
def classify(run_dir: Path, rc: int, timed_out: bool):
    text = "".join(
        p.read_text(errors="ignore")[-200_000:] for p in run_dir.glob("rank*.log")
    )
    if OOM_PAT.search(text):
        return "OOM"
    if timed_out:
        return "TIMEOUT"
    return "OK" if rc == 0 else "ERROR"
```

Include the diagnostics in the result:

```python
    res = dict(spec, status=status, rc=rc, timed_out=timed_out,
               wall_s=round(time.time() - t0, 1), world=nodes * gpn,
               nodelist=..., slurm_job=...)
    if status != "OK":
        res["failure_reason"] = {
            "OOM": "CUDA out of memory in rank log",
            "TIMEOUT": f"exceeded {timeout}s",
            "ERROR": f"process exit code {rc}",
        }[status]
```

Add `--kill-on-bad-exit=1` to `srun` (already in P0-3) and keep the result
append after every run so a requeue does not lose completed work.

**Acceptance:** a synthetic OOM log plus a non-zero exit code yields `OOM`, not
`ERROR`; a killed run with an OOM log yields `OOM`, not `TIMEOUT`.

---

### P1-3. Record the actual step nodelist and topology, not the job nodelist

`driver/run_sweep.py:92` stores `SLURM_JOB_NODELIST`, which is the whole
allocation. With `srun -N <nodes>` the step may land on a different subset, and
dragonfly group placement changes inter-node bandwidth. This is exactly the
variable Phase 3 is trying to measure.

**Patch `slurm/launch_titan.sh`** after `mkdir -p "$RUN_DIR"`:

```bash
if [ "${RANK:-0}" = "0" ]; then
  python - "$RUN_DIR" <<'PY'
import json, os, socket, sys
out = {
    "host": socket.gethostname(),
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
    "job_nodelist": os.environ.get("SLURM_JOB_NODELIST"),
    "step_nodelist": os.environ.get("SLURM_STEP_NODELIST"),
    "nodeid": os.environ.get("SLURM_NODEID"),
    "localid": os.environ.get("SLURM_LOCALID"),
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "nccl_env": {k: v for k, v in os.environ.items()
                 if k.startswith(("NCCL_", "FI_CXI_"))},
}
with open(os.path.join(sys.argv[1], "step_env_rank0.json"), "w") as f:
    json.dump(out, f, indent=2)
PY
fi
```

**Patch `driver/run_sweep.py`** after the subprocess returns:

```python
    step_env_file = run_dir / "step_env_rank0.json"
    if step_env_file.exists():
        try:
            res["step_env"] = json.loads(step_env_file.read_text())
            res["nodelist"] = res["step_env"].get(
                "step_nodelist", res.get("nodelist")
            )
        except json.JSONDecodeError:
            pass
```

Do the same for `microbench/comm_bench.py`:

```python
json.dump(dict(
    world=n,
    nodes=os.environ.get("SLURM_NNODES"),
    nodelist=os.environ.get("SLURM_STEP_NODELIST")
             or os.environ.get("SLURM_JOB_NODELIST"),
    rows=rows,
    alpha_beta=fits,
), open(a.out, "w"), indent=1)
```

**Acceptance:** `results.jsonl` contains `step_env.step_nodelist` and it
matches `scontrol show hostnames` for the step, not the job.

---

### P1-4. Bound communication-benchmark memory and document the busbw convention

At `n=16`, `microbench/comm_bench.py:33-36` allocates:

* `x`: `nbytes`
* `ag_out`: `n * nbytes`
* `rs_in`: `n * nbytes`
* `rs_out`: `nbytes`
* `y`: `nbytes`

At the default `--max-log2 30`, that is ~35 GiB per rank before CUDA context
and NCCL buffers, which OOMs on 40 GB A100s. The busbw formulas are actually
correct for the per-rank `bytes` convention, but the docstring is ambiguous
and the code does not say so.

**Patch `microbench/comm_bench.py`:**

```python
    ap.add_argument("--max-total-gib", type=float, default=0.45,
                    help="fraction of free GPU memory the buffers may use")
    ...
    free, _ = torch.cuda.mem_get_info()
    budget = a.max_total_gib * free
    for lg in range(a.min_log2, a.max_log2 + 1):
        nbytes = 2 ** lg
        # x + ag_out + rs_in + rs_out + y ~= (2n+3) * nbytes
        if nbytes * (2 * n + 3) > budget:
            if r == 0:
                print(f"skip nbytes={nbytes}: exceeds {a.max_total_gib:.0%} of free memory")
            continue
        ...
        for name, (fn, factor) in ops.items():
            t = timeit(fn, iters, warm)
            ...
            # `nbytes` is the per-rank input.  nccl-tests defines
            #   all_reduce:      algbw * 2(n-1)/n
            #   all_gather / rs: algbw * (n-1)/n, with algbw = n*nbytes/t
            # so the factor below multiplies nbytes directly.
            rows.append(dict(
                op=name, bytes=nbytes, time_s=t,
                busbw_GBps=nbytes * factor / t / 1e9,
            ))
        del x, ag_out, rs_in, rs_out
        if n >= 2:
            del y
        del ops, fn
        torch.cuda.empty_cache()
```

Also fix the output path:

```python
from pathlib import Path
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
```

If you want to remove all ambiguity, add `algbw_GBps` and a `busbw_formula`
field to each row.

**Acceptance:** `commbench.sbatch 4 4` with `--max-log2 30` completes on 40 GB
nodes; the largest tested size is printed/skipped explicitly.

---

### P1-5. Give the communication benchmark a job-level GPU allocation

`slurm/commbench.sbatch` has no `#SBATCH --gpus-per-node`, but `srun` requests
GPUs inside the step. Depending on the Slurm/GRES configuration this fails, or
the step cannot see the GPUs. Also, the documented `4 1` invocation allocates
4 GPUs per node while using only one (`LOCAL_RANK=0`).

**Patch `slurm/commbench.sbatch`:**

```bash
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -t 00:30:00
#SBATCH --exclusive
#SBATCH --gpus-per-node=4
#SBATCH -o slurm-comm-%j.out
```

and update the usage comments:

```bash
# Intra-node NVLink, 4 GPUs:
#   sbatch -A m1234_g -N 1 --gpus-per-node=4 slurm/commbench.sbatch 4 4
# Inter-node only, 4 nodes x 1 GPU:
#   sbatch -A m1234_g -N 4 --gpus-per-node=1 slurm/commbench.sbatch 1 1
# Mixed, 4 nodes x 4 GPUs:
#   sbatch -A m1234_g -N 4 --gpus-per-node=4 slurm/commbench.sbatch 4 4
```

Move `MASTER_ADDR` inside the step, derived from the **step** nodelist:

```bash
srun --gpus-per-node="$1" --ntasks-per-node="$2" --gpu-bind=none \
     --kill-on-bad-exit=1 bash -c '
  export MASTER_ADDR=$(scontrol show hostnames "$SLURM_STEP_NODELIST" | head -n1)
  export MASTER_PORT=29511
  export RANK=$SLURM_PROCID WORLD_SIZE=$SLURM_NTASKS LOCAL_RANK=$SLURM_LOCALID
  python microbench/comm_bench.py --out results/comm/N${SLURM_NNODES}_g${SLURM_NTASKS_PER_NODE}.json'
```

**Acceptance:** `srun` sees the requested GPUs, and `MASTER_ADDR` is one of the
step's hosts.

---

### P1-6. Add the Perlmutter Slingshot/NCCL environment block

`env/perlmutter_env.sh:16-21` only contains a comment; without the OFI
settings NCCL may fall back to `NET/Socket` (TCP) and every inter-node number
becomes meaningless.

**Patch `env/perlmutter_env.sh`** with the current NERSC block (verify against
the NERSC PyTorch page before a production run; these are the common values):

```bash
# --- Slingshot-11 / NCCL OFI plugin -----------------------------------------
export NCCL_NET=ofi
export NCCL_SOCKET_IFNAME=hsn
export NCCL_NET_GDR_LEVEL=PHB
export FI_CXI_DISABLE_HOST_REGISTER=1
export FI_CXI_DEFAULT_CQ_SIZE=131072
export FI_CXI_DEFAULT_TX_SIZE=2048
export FI_CXI_DISABLE_CQ_HUGETLB=1
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export NCCL_DEBUG_SUBSYS=${NCCL_DEBUG_SUBSYS:-INIT,NET}
```

Add a startup check to `slurm/launch_titan.sh` (rank 0 only):

```bash
if [ "${RANK:-0}" = "0" ] && [ "${NCCL_DEBUG:-}" = "INFO" ]; then
  echo "NCCL_DEBUG=INFO: check rank0.log for NET/OFI, not NET/Socket" >&2
fi
```

**Acceptance:** with `NCCL_DEBUG=INFO`, the rank-0 log contains the OFI
transport and not `NET/Socket`. Never submit the inter-node sweep with
`NCCL_DEBUG=WARN` only; the failure is silent.

---

### P1-7. Run `driver/validate.py` on a GPU compute node

`driver/validate.py:4` says "login nodes have one A100"; Perlmutter login nodes
have **no GPUs**. The fake-comm mode still constructs a CUDA model and will
fail on a login node.

**Patch the docstring and README:**

```python
"""Validate every config of a sweep WITHOUT real NCCL, using TorchTitan's
fake-process-group mode.  Needs one GPU, so run it inside a GPU allocation
(Perlmutter login nodes have no GPUs).

  srun -A <proj>_g -C gpu -N 1 -n 1 --gpus-per-node=1 -t 00:30:00 \
       python driver/validate.py --sweep smoke
"""
```

Add a tiny `slurm/validate.sbatch` if you prefer batch:

```bash
#!/bin/bash
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH -t 00:30:00
set -e
source "$(dirname "$(readlink -f "$0")")/../env/perlmutter_env.sh"
cd "$REPO_ROOT"
python driver/validate.py "$@"
```

Do not change the `COMM_BACKEND=fake` logic; it is the right validation path.

**Acceptance:** `validate.py --sweep smoke` passes on a compute node and does
not run on a login node.

---

### P1-8. Pin both TorchTitan and PyTorch

`env/setup_perlmutter.sh:14-17` installs the latest nightly and only clones
`main` if the directory is absent. The recipe is written against
`c1522ec`; a later `main` can change imports/fields, and stable PyTorch 2.13
lacks `torch.distributed.pipelining.analyze_pipeline_activation_liveness`
(observed `ImportError`).

**Patch `env/setup_perlmutter.sh`:**

```bash
TORCHTITAN_COMMIT=${TORCHTITAN_COMMIT:-c1522ec}
TORCH_VERSION=${TORCH_VERSION:-2.14.0}
CUDA_TAG=${CUDA_TAG:-cu128}

if [ ! -d "$TORCHTITAN_ROOT/.git" ]; then
  git clone https://github.com/pytorch/torchtitan.git "$TORCHTITAN_ROOT"
fi
cd "$TORCHTITAN_ROOT"
git fetch --all --tags
git checkout "$TORCHTITAN_COMMIT"

pip install --pre "torch==${TORCH_VERSION}" \
  --index-url "https://download.pytorch.org/whl/nightly/${CUDA_TAG}"
```

If `2.14.0` is not available in the chosen index, use the exact nightly pinned
by the TorchTitan release you selected; record it in
`env/requirements.lock.txt`:

```bash
pip freeze > "$(dirname "$0")/../env/requirements.lock.txt"
git rev-parse HEAD > "$(dirname "$0")/../env/torchtitan_commit.txt"
```

Add a hard check for the API that failed:

```bash
python - <<'PY'
from torch.distributed.pipelining import analyze_pipeline_activation_liveness
print("pipeline liveness API: OK")
PY
```

**Acceptance:** a fresh setup followed by
`python -c "import torchtitan; from torch.distributed.pipelining import analyze_pipeline_activation_liveness"`
succeeds, and `env/torchtitan_commit.txt` matches the recipe's documented
commit.

---

### P1-9. Make the Phase-2 sweep fit a job (or resume across jobs)

`phase2_intra` has 149 configs × 3 repeats = 447 runs. At even one minute per
run that is >7 hours; `slurm/sweep.sbatch:8` requests 4 hours and does not
requeue. `run_sweep.py` already skips completed names, so the cheapest fix is
a longer time limit plus requeue.

**Patch `slurm/sweep.sbatch`:**

```bash
#SBATCH -t 24:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
```

Use separate jobs per strategy, which also keeps a single failure from
dominating the wall clock:

```bash
for s in ddp fsdp tp pp; do
  sbatch -A <proj>_g -N 1 slurm/sweep.sbatch phase2_intra results/p2 \
    --only "p2_${s}_" --repeats 3
done
```

Make the `done` scan tolerant of a partially written final line:

```python
def read_jsonl(path: Path):
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue

done = {r["name"] for r in read_jsonl(rj)} if not a.force else set()
```

**Acceptance:** a job that hits the time limit requeues and starts at the first
unfinished config; no completed config is rerun.

---

### P1-10. Label the DDP path correctly

`driver/sweeps.py:16-17` sets `dp_replicate=world, dp_shard=1`. TorchTitan's
config documentation calls this DDP, but the implementation is FSDP2's
replicate module (`resolve_fsdp_mesh` builds `DataParallelMeshDims(shard="dp_shard",
replicate="dp_replicate")`; with `dp_shard=1` it is a replicate-only FSDP).
That is a different code path from `torch.nn.parallel.DistributedDataParallel`.

**Patch the result metadata** (not the strategy itself):

```python
    res["dp_impl"] = {
        "ddp": "fsdp2_replicate_only",
        "fsdp": "fsdp2_shard",
    }.get(spec.get("strategy"), "n/a")
```

and rename the table label to `DDP (FSDP2 replicate)` in `README.md` and in the
plot legends. If the proposal specifically requires classic DDP, add a separate
`ddp_torch` strategy that uses `DistributedDataParallel` and do not merge it
with `ddp`.

**Acceptance:** every result row has `dp_impl`; the paper/table does not claim
"classic DDP" for the `ddp` rows.

---

### P1-11. Make the NSYS window land in steady state

`slurm/launch_titan.sh:17-18` defaults to `--delay 90 --duration 20`, but
`phase6_profile` runs only 30 steps and profiles at `profile_freq=20`. Startup
plus 20 steps is often shorter than 90 s, so NSYS captures nothing. Conversely,
if startup is slow, 90 s may land after the run.

**Patch `driver/run_sweep.py`** to expose the flag:

```python
    ap.add_argument("--nsys", action="store_true", help="wrap ranks in nsys")
    ...
    res = run_one(spec_r, out, a.timeout, a.warmup,
                  extra_env={"NSYS": "1"} if a.nsys else None)
```

**Patch `titan_recipes/bench.py` / `driver/sweeps.py`** so the run is long
enough to contain the window:

```python
def phase6_profile():
    for s, seq in product(["ddp", "fsdp", "tp", "pp"], [2048, 16384]):
        for n, g in [(1, 4), (4, 1)]:
            yield mk(f"p6_{s}_{n}x{g}_s{seq}", s, n, g,
                     seq_len=seq, mbs=2, steps=60, profile=True,
                     profile_freq=40, global_tokens=32 * seq)
```

Then set the delay from a pilot measurement, not a guess:

```bash
# 1) run once without NSYS, read the step time from rank0.log
# 2) NSYS=1 NSYS_DELAY=<startup + 39*step_time> NSYS_DURATION=<3*step_time> \
#    python driver/run_sweep.py ...
```

If you need exact alignment, switch to a capture range:

```bash
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop ...
```

and add `torch.cuda.profiler.start()/stop()` around the TorchTitan profiler
window. Do not rely on the 90 s default.

**Acceptance:** the run directory contains `nsys_rank0.nsys-rep` and
`nsys stats --report cuda_gpu_kern_sum` shows the expected steady-state
kernels.

---

### P1-12. Correct the MFU denominator for A100

TorchTitan's `get_peak_flops("A100")` returns `312e12`, which is the
**sparse** BF16 peak. Dense BF16 is `156e12`. The logged `mfu` is therefore
about 2× the conventional dense MFU.

**Patch `analysis/aggregate.py`** after loading `df`:

```python
A100_BF16_DENSE = 156e12
A100_BF16_SPARSE = 312e12   # what TorchTitan uses
if "mfu" in df:
    df["mfu_dense"] = df["mfu"] * (A100_BF16_SPARSE / A100_BF16_DENSE)
```

Add `mfu_dense` to the summary/decision matrix and report it as the headline
number. Keep `mfu` (TorchTitan's value) in the raw CSV for traceability.

**Acceptance:** a single-GPU run with `mfu ≈ 20%` reports `mfu_dense ≈ 40%`;
a claimed `mfu=50%` is not presented as 50% of dense peak.

---

## P2 — coverage and polish

### P2-1. Include the global-batch key in every table and plot

P0-2 adds `tokens_per_step`; make sure every grouping includes it (or filters
on a single value):

```python
cell = ["topo", "seq_len", "mem_fraction", "tokens_per_step"]
```

For `topology.csv`, do not take `max` over different `mbs`/`remat` without
saying so:

```python
p = (t3.groupby(["strategy", "seq_len", "mbs", "remat", "tokens_per_step", "topo"])
        .global_tps.max().unstack("topo"))
```

### P2-2. Make `trace_overlap.py` use one steady-state iteration and report per-rank

`analysis/trace_overlap.py:59` computes the window over every kernel in the
trace, including warmup and multiple profiler iterations. `analysis/trace_overlap.py:78`
averages ranks, hiding PP stage imbalance.

**Patch `analysis/trace_overlap.py`:**

```python
    # Prefer the last complete ProfilerStep window when present.
    steps = sorted(e["ts"] for e in ev
                   if e.get("ph") == "X"
                   and str(e.get("name", "")).startswith("ProfilerStep#"))
    if len(steps) >= 2:
        start, end = steps[-2], steps[-1]
        ev = [e for e in ev if start <= e.get("ts", 0) <= end]
```

and print both aggregate and per-rank:

```python
per_rank = (df.groupby(["run", "rank"])
              [["compute_frac", "exposed_frac_of_window", "overlap_ratio", "idle_frac"]]
              .mean().round(3))
per_rank.to_csv(a.csv.replace(".csv", "_per_rank.csv"))
print(per_rank.to_string())
print(df.groupby("run")[["compute_frac", "exposed_frac_of_window",
                         "overlap_ratio", "idle_frac"]]
        .agg(["mean", "min", "max"]).round(3).to_string())
```

Also add a guard for an empty trace:

```python
    if not allc:
        return None
```

### P2-3. Include NCCL P2P memcpy events in `trace_overlap.py`

Inter-node P2P sometimes appears as `Memcpy DtoD`/`Memcpy` rather than a kernel
named `nccl...`; the current `p2p` set misses it.

```python
        if e.get("cat") in {"gpu_memcpy", "memcpy", "gpu_memcpy_d2d"}:
            if "DtoD" in n or "Device to Device" in n:
                p2p.append([s, s + d])
            continue
```

Validate on one PP trace that `p2p_ms` is non-zero and roughly matches the
expected activation size / link bandwidth.

### P2-4. Make the synthetic dataloader's token accounting and H2D path explicit

`titan_recipes/synthetic.py:52` counts all `n` tokens as loss tokens. For causal
LM, each document of length `seq` contributes `seq-1` next-token predictions:

```python
loss_token_counts=torch.tensor(n - (n // seq), dtype=torch.int64),
```

The data stays on CPU and is copied per microbatch
(`training_engine.py` uses `to(device, non_blocking=True)`), so pageable
memory makes `non_blocking` ineffective. For a fair compute benchmark either
pin the tensors:

```python
batch = TokenizedTrainingMicrobatch(...)
for name in ("input", "labels", "positions", "padding_mask"):
    setattr(batch, name, getattr(batch, name).pin_memory())
```

or keep them pageable and report that H2D is included. Do not move the whole
dataset to GPU: that would inflate the memory footprint being measured.

`attn_backend="flex"` currently gets `max_num_documents=None`; if flex needs a
document mask/block mask, either add it to `model_kwargs` or restrict the sweep
to `varlen` and document the omission.

### P2-5. Make the HF assets path independent of the launch directory

`titan_recipes/bench.py:118` defaults to `./tests/assets/tokenizer`, which is
relative to the current working directory. It works when launched from the
TorchTitan root and fails in laptop mode.

```python
hf_assets_path=os.environ.get(
    "HF_ASSETS",
    os.path.join(os.environ.get("TORCHTITAN_ROOT", "."), "tests/assets/tokenizer"),
),
```

Also assert in `driver/run_sweep.py` that `TORCHTITAN_ROOT` exists before the
non-Slurm `torchrun` path.

### P2-6. Avoid MASTER_PORT collisions between concurrent sweeps

`driver/run_sweep.py:71` uses `29500 + abs(hash(name)) % 2000`. Python's string
hash is randomized per process, and two concurrent jobs can collide. Prefer a
job/step-derived base:

```python
base = 29500 + (int(os.environ.get("SLURM_JOB_ID", "0")) % 1000)
env["MASTER_PORT"] = str(base + (abs(hash(spec["name"])) % 1000))
```

If you need reproducibility, hash with `hashlib.sha1(name.encode()).hexdigest()`.

### P2-7. Add a real 40 GB vs 80 GB comparison and record the GPU type

`phase5_memory`'s `mem_fraction` caps only the caching allocator, not CUDA
context/NCCL buffers; it is an emulation, not a hardware comparison. Keep it,
but add the 80 GB run and record the device:

```bash
sbatch -A <proj>_g -N 1 -C "gpu&hbm80g" \
  slurm/sweep.sbatch phase2_intra results/p2_80g --repeats 3
```

In `_register_mem_dump`, add these keys to the dict passed to `json.dump`:

```python
props = torch.cuda.get_device_properties(torch.cuda.current_device())
mem = {
    "rank": rank,
    "max_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
    "max_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    "device_name": props.name,
    "total_memory_gib": props.total_memory / 2**30,
}
json.dump(mem, f)
```

and group by `device_name` in `aggregate.py`. Do not merge 40 GB and 80 GB
rows in the same OOM boundary.

### P2-8. Record the pipeline schedule and the actual PP split

`titan_recipes/bench.py` uses `pipeline_parallel_first_stage_less_layers=1`
and `last_stage_less_layers=1` defaults. For a 16-layer model and `pp=16`, some
stages may get a different number of layers. Add to `Spec`/results:

```python
    pp_first_stage_less_layers: int = 1
    pp_last_stage_less_layers: int = 1
```

and pass them to `ParallelismConfig`. At minimum, log the per-stage layer
counts (TorchTitan logs the split) so a PP throughput point can be interpreted.

### P2-9. Make `phase5_memory` and `oom_search` share the same config

`driver/oom_search.py` calls `mk(...)` but does not pass `global_tokens`, so
its OOM boundary is measured at a different global batch from the main sweep.
Pass the same `global_tokens` convention:

```python
spec = mk(..., seq_len=seq, mbs=a.mbs, remat=a.remat,
          mem_fraction=a.mem_fraction, steps=8,
          global_tokens=32 * seq)
```

Also make the binary search robust to non-monotonic OOM by re-testing the
boundary (`ok(best)` and `not ok(best + step)`) before printing it.

### P2-10. Clean up `setup_perlmutter.sh` and record the environment

* Check out the pinned commit even when the clone already exists (P1-8).
* Install `requirements.txt` **after** the checkout, then `pip install -e .`.
* Write `pip freeze` and `nvidia-smi` output to `env/` so a run can be
  reproduced.
* Add `python -c "import torch; print(torch.__version__, torch.version.cuda)"`
  to the setup log (already present) and compare with the TorchTitan release
  notes.

### P2-11. Update the README's claims

The README currently says:

* “login node has 1 A100” — false; change to “run validation in a GPU
  allocation” (P1-7).
* “MFU denominator ~312 TFLOPS” — that is sparse peak; report dense MFU
  (P1-12).
* “PP models +262M params; memory slightly inflated” — with fp32 master
  weights and optimizer state the inflation is larger; quantify it or untie
  everywhere (P0-8).
* “for like-for-like set `untie_embeddings=True` in the other strategies too”
  — make it the default (P0-8).
* “dtype = bfloat16 for every strategy” — make standard mixed precision the
  default and bf16 the ablation (P0-7).

Add links to `FIXES.md` and `REASONING.md` at the top of the README.

---

## Suggested minimal patch order

1. **P0-1, P0-2** — make the analysis run at all on the existing data.
2. **P0-3, P0-4, P0-5** — make the launch/config set valid.
3. **P0-6, P0-7, P0-8, P0-9** — make the comparison scientifically meaningful.
4. **P1-1 … P1-3** — add baseline, failure classification, and topology metadata.
5. **P1-4 … P1-8** — communication benchmark, environment, validation, pinning.
6. **P1-9 … P1-12** — scheduling, naming, NSYS, MFU.
7. **P2** — coverage and presentation.

## Small verification script for the configs

After P0-4/P0-5/P0-6, this should print no invalid combinations:

```bash
python - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "driver")
from sweeps import SWEEPS

for name, fn in SWEEPS.items():
    for s in fn():
        world = s["nodes"] * s["gpn"]
        tp, pp = s.get("tp", 1), s.get("pp", 1)
        m = s.get("pp_microbatches", 1)
        assert tp <= 8, (name, s["name"], tp)
        assert pp == 1 or m >= pp, (name, s["name"], m, pp)
        assert tp * pp * s.get("dp_replicate", 1) * max(s.get("dp_shard", 1), 1) == world, s["name"]
        print(f"{name:18} {s['name']:32} world={world:2} tp={tp:2} pp={pp:2} m={m:2}")
PY
```

`validate.py` on a GPU node is the final gate; it catches TorchTitan-level
constraints that this script cannot.
