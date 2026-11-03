#!/usr/bin/env python
"""Aggregate results.jsonl -> tables, crossover plots, decision matrix.

  python analysis/aggregate.py results/p2/results.jsonl [more.jsonl ...] --out figs/
Outputs: summary.csv, decision_matrix.csv/.txt, topology.csv, and PNGs
(throughput & memory vs seq, topology bars).
"""
import argparse, json
from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--out", default="figs")
a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True, parents=True)


def read_rows(path):
    """Parse results.jsonl, skipping a partially written final line."""
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


rows = [r for f in a.files for r in read_rows(f)]
if not rows:
    raise SystemExit("no complete JSON lines in: " + ", ".join(map(str, a.files)))
df = pd.DataFrame(rows)
if "name" in df.columns:
    # Later runs of the same named config (e.g. after retrying an ERROR/TIMEOUT)
    # supersede earlier attempts.
    df = df.drop_duplicates(subset=["name"], keep="last").reset_index(drop=True)

# ---- schema: columns a run may not have produced ---------------------------
for c in ["strategy", "topo", "seq_len", "mbs", "remat", "mem_fraction",
          "pp_microbatches", "dp_replicate", "dp_shard", "tp", "pp", "world",
          "global_tokens", "device_name"]:
    if c not in df: df[c] = None
for c in ["global_tps", "mfu", "tflops_per_gpu",
          "peak_alloc_gib_max_rank", "peak_reserved_gib_max_rank"]:
    if c not in df: df[c] = float("nan")

num = lambda c: pd.to_numeric(df[c], errors="coerce")

# Distinguish 3D hybrid grids (e.g. hybrid8's (dp,tp,pp) combinations) so they
# are not collapsed into a single "hybrid" bucket during grouping or plotting.
is_hybrid = df["strategy"] == "hybrid"
if is_hybrid.any():
    dp_deg = (num("dp_replicate").fillna(1) * num("dp_shard").fillna(1).clip(lower=1)).astype(int)
    tp_deg = num("tp").fillna(1).astype(int)
    pp_deg = num("pp").fillna(1).astype(int)
    df.loc[is_hybrid, "strategy"] = (
        "hybrid_dp" + dp_deg[is_hybrid].astype(str)
        + "_tp" + tp_deg[is_hybrid].astype(str)
        + "_pp" + pp_deg[is_hybrid].astype(str)
    )

# Global tokens per optimizer step.  TorchTitan's num_tokens_per_train_step is
# already the global per-step count; -1 means one gradient-accumulation group
# (mbs*seq*pp_microbatches*dp_degree).  Use the explicit field when positive.
df["dp_degree"] = num("world") / (num("tp").fillna(1) * num("pp").fillna(1))
# pp_microbatches only applies when pipeline parallelism is enabled (TorchTitan
# forces it to 1 otherwise).
pp_active = num("pp").fillna(1) > 1
m_cfg = num("pp_microbatches").fillna(1).where(pp_active, 1)
group_tokens = num("mbs") * num("seq_len") * m_cfg * df["dp_degree"]
gt = num("global_tokens")
df["tokens_per_step"] = gt.where(gt > 0, group_tokens)

STATUS_RANK = {"OK": 0, "OOM": 1, "TIMEOUT": 2, "ERROR": 3}


def combine_status(s):
    """Worst status wins, so one OOM repeat is never hidden by OK."""
    vals = list(s)
    return "OK" if all(v == "OK" for v in vals) else max(vals, key=lambda v: STATUS_RANK.get(v, 99))


NUM_KEYS = ["seq_len", "mbs", "mem_fraction", "pp_microbatches",
            "dp_replicate", "dp_shard", "tp", "pp", "world", "tokens_per_step"]
keys = ["strategy", "topo", "seq_len", "mbs", "remat", "mem_fraction",
        "pp_microbatches", "dp_replicate", "dp_shard", "tp", "pp",
        "world", "tokens_per_step"]
if df["device_name"].notna().any():
    keys.insert(1, "device_name")   # never merge 40 GB and 80 GB points
# Missing keys use a sentinel; numeric keys stay numeric so plots/CSV behave.
filled = {k: (pd.to_numeric(df[k], errors="coerce").fillna(-1) if k in NUM_KEYS
              else df[k].astype(object).fillna("-1")) for k in keys}
g = (df.assign(**filled)
       .groupby(keys, dropna=False)
       .agg(status=("status", combine_status), n=("status", "size"),
            n_ok=("status", lambda s: int((s == "OK").sum())),
            global_tps=("global_tps", "median"), tps_std=("global_tps", "std"),
            mfu=("mfu", "median"), tflops_per_gpu=("tflops_per_gpu", "median"),
            peak_gib=("peak_alloc_gib_max_rank", "max")).reset_index())

# ---- scaling efficiency vs a one-GPU run -----------------------------------
# Strong scaling matches exact global batch (tokens_per_step); weak scaling
# (where global tokens grow with world) falls back to matching per-GPU work
# (seq_len, mbs, remat, device_name).
base = (g[(g.strategy == "single") & (g.status == "OK") & (g.mem_fraction <= 0)]
        .rename(columns={"global_tps": "single_tps"}))
merge_keys = [k for k in ["seq_len", "mbs", "remat", "tokens_per_step", "device_name"]
              if k in g.columns and k in base.columns]
base_strong = base.groupby(merge_keys, dropna=False)["single_tps"].median().reset_index()
g = g.merge(base_strong, on=merge_keys, how="left")
weak_keys = [k for k in ["seq_len", "mbs", "remat", "device_name"]
             if k in g.columns and k in base.columns]
if weak_keys and g["single_tps"].isna().any():
    base_weak = (base.groupby(weak_keys, dropna=False)["single_tps"]
                     .median().reset_index()
                     .rename(columns={"single_tps": "_single_tps_weak"}))
    g = g.merge(base_weak, on=weak_keys, how="left")
    g["single_tps"] = g["single_tps"].fillna(g.pop("_single_tps_weak"))
g["scaling_efficiency"] = g["global_tps"] / (g["world"] * g["single_tps"])
g.to_csv(out / "summary.csv", index=False)

# ---- decision matrix: best strategy per equal-work cell --------------------
cell = ["topo", "seq_len", "mem_fraction", "tokens_per_step"]
if "device_name" in g.columns:
    cell.insert(1, "device_name")
ok = g[(g.status == "OK") & g.global_tps.notna()].copy()
best = ok.loc[ok.groupby(cell)["global_tps"].idxmax()] if len(ok) else ok.iloc[0:0]
dm = best[cell + ["strategy", "remat", "global_tps", "mfu", "peak_gib"]].rename(
    columns={"strategy": "best"})
oom = (g[g.status == "OOM"].groupby(cell)["strategy"]
        .apply(lambda s: ",".join(sorted(set(s)))).rename("OOM_strategies"))
dm = (g[cell].drop_duplicates().merge(dm, on=cell, how="left")
        .merge(oom, on=cell, how="left").sort_values(cell))
dm.to_csv(out / "decision_matrix.csv", index=False)
(out / "decision_matrix.txt").write_text(dm.round(2).to_string(index=False))

# ---- throughput & memory vs sequence length, one panel per (topo, mem cap) -
if len(ok):
    for (topo, mf), sub in ok.groupby(["topo", "mem_fraction"]):
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for s, d in sub.groupby("strategy"):
            d = d.loc[d.groupby("seq_len")["global_tps"].idxmax()].sort_values("seq_len")
            ax[0].plot(d.seq_len, d.global_tps, "o-", label=s)
            ax[1].plot(d.seq_len, d.peak_gib, "o-", label=s)
        for x, t in zip(ax, ["global tokens/s (best over mbs/remat)",
                             "peak allocated GiB (max over ranks)"]):
            x.set_xscale("log", base=2); x.set_xlabel("sequence length")
            x.set_title(f"{t}\n{topo}, mem_fraction={mf}")
        ax[0].legend(); plt.tight_layout()
        plt.savefig(out / f"crossover_{topo}_mf{mf}.png", dpi=150); plt.close()

# ---- topology bars (phase 3): same world size, different placement ---------
t3 = ok[ok.topo.isin(["1x4", "2x2", "4x1"])]
if len(t3):
    p = (t3.groupby(["strategy", "seq_len", "mbs", "remat", "tokens_per_step", "topo"])
           .global_tps.max().unstack("topo"))
    if {"1x4", "4x1"} <= set(p.columns):
        p["inter_slowdown_vs_intra"] = p["1x4"] / p["4x1"]   # >1: inter-node slower
    p.to_csv(out / "topology.csv")
print(dm.round(2).to_string(index=False))
