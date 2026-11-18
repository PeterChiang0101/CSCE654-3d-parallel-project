#!/usr/bin/env python
"""Aggregate results.jsonl -> tables, crossover plots, decision matrix, PP bubble, alpha-beta predictions.

  python analysis/aggregate.py results/p2_ddp_40gb/results.jsonl [more.jsonl ...] --out figs/
Outputs:
  - summary.csv
  - decision_matrix.csv / .txt (best strategy per equal-work cell, with mbs, efficiency, OOM headroom)
  - decision_matrix_mem_caps.csv / .txt (best strategy under explicit memory caps X GiB)
  - topology.csv (intra-node NVLink vs inter-node Slingshot slowdown)
  - pp_bubble.csv (measured vs theoretical (p-1)/(m+p-1) pipeline bubble across m in {4, 8, 16})
  - alpha_beta_predictions.csv (analytical alpha-beta communication & crossover model vs measured)
  - crossover_*.png
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--out", default="figs")
ap.add_argument("--allow-mixed-sw", action="store_true",
                help="Allow aggregating rows recorded under different PyTorch/NCCL/TorchTitan versions")
ap.add_argument("--comm-dir", default="results/comm",
                help="Directory with comm_bench.py JSON files (N*_g*.json) for alpha-beta predictions")
ap.add_argument("--overlap-csv", default="",
                help="Optional trace_overlap.csv to merge measured idle_frac into pp_bubble.csv")
a = ap.parse_args()
out = Path(a.out); out.mkdir(exist_ok=True, parents=True)


def read_rows(path):
    """Parse results.jsonl, skipping a partially written final line."""
    rows = []
    src_path = str(Path(path).resolve())
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                obj["_source_file"] = src_path
                rows.append(obj)
        except json.JSONDecodeError:
            continue
    return rows


def extract_sw_key(row: dict) -> str:
    """Build a canonical software-stack fingerprint from row['sw'] or fallback fields (H3)."""
    sw = row.get("sw") if isinstance(row.get("sw"), dict) else {}
    torch_v = sw.get("torch") or row.get("torch_version") or ""
    nccl_v = sw.get("nccl") or row.get("nccl_runtime") or ""
    if isinstance(nccl_v, (list, tuple)):
        nccl_v = ".".join(map(str, nccl_v))
    tt_v = sw.get("torchtitan") or ""
    parts = [p for p in [f"torch={torch_v}" if torch_v else "",
                         f"nccl={nccl_v}" if nccl_v else "",
                         f"tt={tt_v}" if tt_v else ""] if p]
    return "|".join(parts) if parts else "unknown"


rows = [r for f in a.files for r in read_rows(f)]
if not rows:
    raise SystemExit("no complete JSON lines in: " + ", ".join(map(str, a.files)))
df = pd.DataFrame(rows)
if "name" in df.columns:
    # Later runs of the same named config (e.g. after retrying an ERROR/TIMEOUT)
    # supersede earlier attempts; keep all repeats if 'repeat' is present.
    dedup_cols = ["_source_file", "name", "repeat"] if "repeat" in df.columns else ["_source_file", "name"]
    df = df.drop_duplicates(subset=dedup_cols, keep="last").reset_index(drop=True)

df["sw_key"] = [extract_sw_key(r) for r in df.to_dict(orient="records")]
known_sw = sorted(set(df["sw_key"]) - {"unknown"})
if len(known_sw) > 1 and not a.allow_mixed_sw:
    raise SystemExit(
        "ERROR: results mix multiple software stacks (H3):\n  - "
        + "\n  - ".join(known_sw)
        + "\nRerun with a consistent environment or pass --allow-mixed-sw to keep them separated by sw_key."
    )

# ---- schema: columns a run may not have produced ---------------------------
for c in ["strategy", "topo", "seq_len", "mbs", "remat", "mem_fraction",
          "pp_microbatches", "dp_replicate", "dp_shard", "tp", "pp", "world",
          "global_tokens", "device_name", "compile", "cudagraph", "total_memory_gib"]:
    if c not in df: df[c] = None
for c in ["global_tps", "mfu", "tflops_per_gpu",
          "peak_alloc_gib_max_rank", "peak_reserved_gib_max_rank"]:
    if c not in df: df[c] = float("nan")

num = lambda c: pd.to_numeric(df[c], errors="coerce")

# Distinguish 3D hybrid grids AND HSDP (dp_replicate > 1 and dp_shard > 1) so
# h8_hsdp_r2_s4 (r=2, s=4) and h8_fsdp_s8 (r=1, s=8) are never collapsed into
# the same "hybrid_dp8_tp1_pp1" label (Gap #4).
is_hybrid = df["strategy"] == "hybrid"
if is_hybrid.any():
    dp_rep = num("dp_replicate").fillna(1).clip(lower=1).astype(int)
    dp_shd = num("dp_shard").fillna(1).clip(lower=1).astype(int)
    tp_deg = num("tp").fillna(1).clip(lower=1).astype(int)
    pp_deg = num("pp").fillna(1).clip(lower=1).astype(int)
    labels = []
    for r_i, s_i, t_i, p_i in zip(dp_rep, dp_shd, tp_deg, pp_deg):
        if r_i > 1 and s_i > 1 and t_i == 1 and p_i == 1:
            labels.append(f"hsdp_r{r_i}_s{s_i}")
        elif r_i == 1 and s_i > 1 and t_i == 1 and p_i == 1:
            labels.append(f"fsdp_s{s_i}")
        elif r_i > 1 and s_i > 1:
            labels.append(f"hybrid_r{r_i}_s{s_i}_tp{t_i}_pp{p_i}")
        else:
            labels.append(f"hybrid_dp{r_i * s_i}_tp{t_i}_pp{p_i}")
    df.loc[is_hybrid, "strategy"] = pd.Series(labels, index=df.index)[is_hybrid]

# Distinguish no-cudagraph ablations (H4) so they don't merge with cudagraph=True runs
if "cudagraph" in df.columns and df["cudagraph"].notna().any():
    nocg = df["cudagraph"].astype(str).str.lower().isin(["false", "0"])
    df.loc[nocg, "strategy"] = df.loc[nocg, "strategy"].astype(str) + "_nocg"

# Global tokens per optimizer step. TorchTitan's num_tokens_per_train_step is
# already the global per-step count; -1 means one gradient-accumulation group
# (mbs*seq*pp_microbatches*dp_degree). Use the explicit field when positive.
df["dp_degree"] = num("world") / (num("tp").fillna(1) * num("pp").fillna(1))
pp_active = num("pp").fillna(1) > 1
m_cfg = num("pp_microbatches").fillna(1).where(pp_active, 1)
group_tokens = num("mbs") * num("seq_len") * m_cfg * df["dp_degree"]
gt = num("global_tokens")
df["tokens_per_step"] = gt.where(gt > 0, group_tokens)

# Device capacity in GiB (recorded in mem_rank*.json, or inferred from device_name)
tot_gib = num("total_memory_gib")
inferred_gib = df["device_name"].fillna("").astype(str).map(
    lambda s: 80.0 if "80GB" in s else (40.0 if "40GB" in s else np.nan)
)
df["device_gib"] = tot_gib.fillna(inferred_gib).fillna(40.0)

STATUS_RANK = {"OK": 0, "OOM": 1, "TIMEOUT": 2, "ERROR": 3, "NO_METRICS": 4, "BAD_NET": 5}


def combine_status(s):
    """Worst status wins, so one OOM/ERROR repeat is never hidden by OK."""
    vals = list(s)
    return "OK" if all(v == "OK" for v in vals) else max(vals, key=lambda v: STATUS_RANK.get(v, 99))


NUM_KEYS = ["seq_len", "mbs", "mem_fraction", "pp_microbatches",
            "dp_replicate", "dp_shard", "tp", "pp", "world", "tokens_per_step"]
keys = ["strategy", "topo", "seq_len", "mbs", "remat", "mem_fraction",
        "pp_microbatches", "dp_replicate", "dp_shard", "tp", "pp",
        "world", "tokens_per_step"]
if df["device_name"].notna().any():
    keys.insert(1, "device_name")   # never merge 40 GB and 80 GB points
if len(known_sw) > 1:
    keys.insert(0, "sw_key")        # never silently merge different software stacks

filled = {k: (pd.to_numeric(df[k], errors="coerce").fillna(-1) if k in NUM_KEYS
              else df[k].astype(object).fillna("-1")) for k in keys}
g = (df.assign(**filled)
       .groupby(keys, dropna=False)
       .agg(status=("status", combine_status), n=("status", "size"),
            n_ok=("status", lambda s: int((s == "OK").sum())),
            global_tps=("global_tps", "median"), tps_std=("global_tps", "std"),
            mfu=("mfu", "median"), tflops_per_gpu=("tflops_per_gpu", "median"),
            peak_gib=("peak_alloc_gib_max_rank", "max"),
            peak_reserved_gib=("peak_reserved_gib_max_rank", "max"),
            device_gib=("device_gib", "max")).reset_index())

# Effective memory cap in GiB (respecting mem_fraction when > 0) and OOM headroom
eff_cap = np.where(g["mem_fraction"] > 0, g["device_gib"] * g["mem_fraction"], g["device_gib"])
g["eff_mem_cap_gib"] = np.round(eff_cap, 2)
g["oom_headroom_gib"] = np.round(g["eff_mem_cap_gib"] - g["peak_gib"], 2)

# ---- scaling efficiency vs a one-GPU run -----------------------------------
base = (g[(g.strategy == "single") & (g.status == "OK") & (g.mem_fraction <= 0)]
        .rename(columns={"global_tps": "single_tps"}))
merge_keys = [k for k in ["seq_len", "mbs", "remat", "tokens_per_step", "device_name"]
              if k in g.columns and k in base.columns]
if len(base) and merge_keys:
    base_strong = base.groupby(merge_keys, dropna=False)["single_tps"].median().reset_index()
    g = g.merge(base_strong, on=merge_keys, how="left")
else:
    g["single_tps"] = np.nan
weak_keys = [k for k in ["seq_len", "mbs", "remat", "device_name"]
             if k in g.columns and k in base.columns]
if len(base) and weak_keys and g["single_tps"].isna().any():
    base_weak = (base.groupby(weak_keys, dropna=False)["single_tps"]
                     .median().reset_index()
                     .rename(columns={"single_tps": "_single_tps_weak"}))
    g = g.merge(base_weak, on=weak_keys, how="left")
    g["single_tps"] = g["single_tps"].fillna(g.pop("_single_tps_weak"))
g["scaling_efficiency"] = g["global_tps"] / (g["world"] * g["single_tps"])
g.to_csv(out / "summary.csv", index=False)

# ---- decision matrix: best strategy per equal-work cell (Low #4 & Gap #6) --
cell = ["topo", "seq_len", "mem_fraction", "tokens_per_step"]
if "device_name" in g.columns:
    cell.insert(1, "device_name")

# Filter out trivial 1-strategy baseline/weak-scaling cells when multi-strategy
# comparison cells exist, so Phase 0 (1x1 single) and Phase 4 weak rows don't clutter it.
strat_counts = g.groupby(cell, dropna=False)["strategy"].nunique()
multi_cells = strat_counts[strat_counts > 1].index
g_dm = g.set_index(cell).loc[multi_cells].reset_index() if len(multi_cells) else g.copy()

ok = g[(g.status == "OK") & g.global_tps.notna()].copy()
ok_dm = g_dm[(g_dm.status == "OK") & g_dm.global_tps.notna()].copy()
best = ok_dm.loc[ok_dm.groupby(cell)["global_tps"].idxmax()] if len(ok_dm) else ok_dm.iloc[0:0]
dm_cols = cell + ["strategy", "mbs", "remat", "global_tps", "mfu",
                  "scaling_efficiency", "peak_gib", "oom_headroom_gib"]
dm = best[dm_cols].rename(columns={"strategy": "best"})
n_feas = ok_dm.groupby(cell)["strategy"].nunique().rename("n_feasible")
oom = (g_dm[g_dm.status == "OOM"].groupby(cell)["strategy"]
        .apply(lambda s: ",".join(sorted(set(s)))).rename("OOM_strategies"))
dm = (g_dm[cell].drop_duplicates()
        .merge(dm, on=cell, how="left")
        .merge(n_feas, on=cell, how="left")
        .merge(oom, on=cell, how="left")
        .sort_values(cell))
dm["n_feasible"] = dm["n_feasible"].fillna(0).astype(int)
dm.to_csv(out / "decision_matrix.csv", index=False)
(out / "decision_matrix.txt").write_text(dm.round(3).to_string(index=False))

# ---- decision matrix under explicit memory caps X GiB (Gap #6) -------------
# Using full-memory runs (mem_fraction <= 0), answer: "If the user has a GPU memory
# budget of X GiB, which (strategy, mbs, remat) achieves the highest throughput
# with peak_gib <= X?"
ok_uncapped = ok[ok["mem_fraction"] <= 0].copy()
if len(ok_uncapped):
    cap_cell = [c for c in ["topo", "device_name", "seq_len", "tokens_per_step"] if c in ok_uncapped.columns]
    # Keep multi-strategy cells if available
    sc_u = ok_uncapped.groupby(cap_cell, dropna=False)["strategy"].nunique()
    mc_u = sc_u[sc_u > 1].index
    src_u = ok_uncapped.set_index(cap_cell).loc[mc_u].reset_index() if len(mc_u) else ok_uncapped
    cap_rows = []
    for cap_gib in [16, 20, 24, 32, 40, 80]:
        feas = src_u[src_u["peak_gib"] <= cap_gib]
        if not len(feas):
            continue
        b_cap = feas.loc[feas.groupby(cap_cell)["global_tps"].idxmax()].copy()
        b_cap.insert(0, "mem_cap_gib", cap_gib)
        b_cap["headroom_gib"] = np.round(cap_gib - b_cap["peak_gib"], 2)
        cap_rows.append(b_cap[["mem_cap_gib"] + cap_cell + [
            "strategy", "mbs", "remat", "global_tps", "mfu",
            "scaling_efficiency", "peak_gib", "headroom_gib"
        ]].rename(columns={"strategy": "best"}))
    if cap_rows:
        dm_caps = pd.concat(cap_rows, ignore_index=True)
        dm_caps.to_csv(out / "decision_matrix_mem_caps.csv", index=False)
        (out / "decision_matrix_mem_caps.txt").write_text(dm_caps.round(3).to_string(index=False))

# ---- throughput & memory vs sequence length, separated by device & batch (H5)
if len(ok):
    plot_group = ["topo", "mem_fraction"]
    if "device_name" in ok.columns and ok["device_name"].notna().any():
        plot_group.append("device_name")
    if (ok["seq_len"] > 0).all():
        ok = ok.copy()
        ok["seqs_per_step"] = (ok["tokens_per_step"] / ok["seq_len"]).round(1)
        plot_group.append("seqs_per_step")
    for grp_vals, sub in ok.groupby(plot_group, dropna=False):
        if not isinstance(grp_vals, tuple):
            grp_vals = (grp_vals,)
        grp_dict = dict(zip(plot_group, grp_vals))
        # Skip single-sequence weak/strong scaling slices when plotting vs sequence length
        if sub["seq_len"].nunique() < 2 and len(ok["seq_len"].unique()) >= 2:
            continue
        topo = grp_dict["topo"]
        mf = grp_dict["mem_fraction"]
        dev = str(grp_dict.get("device_name", "")).replace(" ", "_").replace("/", "-")
        sps = grp_dict.get("seqs_per_step", "")
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for s, d in sub.groupby("strategy"):
            d = d.loc[d.groupby("seq_len")["global_tps"].idxmax()].sort_values("seq_len")
            ax[0].plot(d.seq_len, d.global_tps, "o-", label=s)
            ax[1].plot(d.seq_len, d.peak_gib, "o-", label=s)
        subtitle = f"{topo}, mem_fraction={mf}"
        if dev and dev != "-1":
            subtitle += f", {dev}"
        if sps != "":
            subtitle += f", seqs/step={sps:g}"
        for x, t in zip(ax, ["global tokens/s (best over mbs/remat)",
                             "peak allocated GiB (max over ranks)"]):
            x.set_xscale("log", base=2); x.set_xlabel("sequence length")
            x.set_title(f"{t}\n{subtitle}")
        ax[0].legend(); plt.tight_layout()
        tag = f"crossover_{topo}_mf{mf}"
        if dev and dev not in ("-1", "None"):
            tag += f"_{dev}"
        if sps != "":
            tag += f"_b{int(sps) if float(sps).is_integer() else sps}"
        plt.savefig(out / f"{tag}.png", dpi=150); plt.close()

# ---- topology bars (phase 3): same world size, different placement (H5) ----
t3 = ok[ok.topo.isin(["1x4", "2x2", "4x1"])]
if len(t3):
    topo_keys = ["strategy", "seq_len", "mbs", "remat", "tokens_per_step"]
    if "device_name" in t3.columns and t3["device_name"].notna().any():
        topo_keys.insert(1, "device_name")
    p = t3.groupby(topo_keys + ["topo"], dropna=False).global_tps.max().unstack("topo")
    if {"1x4", "4x1"} <= set(p.columns):
        p["inter_slowdown_vs_intra"] = p["1x4"] / p["4x1"]   # >1: inter-node slower
    if {"1x4", "2x2"} <= set(p.columns):
        p["mixed_slowdown_vs_intra"] = p["1x4"] / p["2x2"]
    p.to_csv(out / "topology.csv")

# ---- PP bubble validation table (Gap #2): m in {4, 8, 16} vs (p-1)/(m+p-1) -
pp_rows = g[g["strategy"].isin(["pp", "pp_nocg"]) & (g["pp"] > 1) & (g["status"] == "OK")].copy()
if len(pp_rows):
    p_deg = pp_rows["pp"].astype(float)
    m_val = pp_rows["pp_microbatches"].astype(float)
    pp_rows["theoretical_bubble_frac"] = ((p_deg - 1.0) / (m_val + p_deg - 1.0)).round(4)
    pp_rows["theoretical_util_frac"] = (m_val / (m_val + p_deg - 1.0)).round(4)
    # Estimate throughput-implied utilization relative to largest-m run in the same (strategy, topo, seq_len, mbs, remat) group
    grp_cols = [c for c in ["strategy", "topo", "device_name", "seq_len", "mbs", "remat"] if c in pp_rows.columns]
    implied_util = []
    for _, sub in pp_rows.groupby(grp_cols, dropna=False):
        idx_max_m = sub["pp_microbatches"].idxmax()
        tps_ref = sub.loc[idx_max_m, "global_tps"]
        util_ref = sub.loc[idx_max_m, "theoretical_util_frac"]
        tps_ideal = (tps_ref / util_ref) if (tps_ref and util_ref > 0) else np.nan
        for idx, r_row in sub.iterrows():
            u = (r_row["global_tps"] / tps_ideal) if (tps_ideal and tps_ideal > 0) else np.nan
            implied_util.append((idx, round(u, 4) if pd.notna(u) else np.nan,
                                 round(1.0 - u, 4) if pd.notna(u) else np.nan))
    util_df = pd.DataFrame(implied_util, columns=["_idx", "measured_util_from_tps", "measured_bubble_from_tps"]).set_index("_idx")
    pp_rows = pp_rows.join(util_df)
    if a.overlap_csv and Path(a.overlap_csv).exists():
        ov = pd.read_csv(a.overlap_csv)
        if {"pp_microbatches", "idle_frac"} <= set(ov.columns):
            ov_sub = ov[ov.get("pp", 1) > 1]
            ov_keys = ["pp", "pp_microbatches"] if "pp" in ov_sub.columns else ["pp_microbatches"]
            agg_dict = {"trace_idle_frac": ("idle_frac", "mean")}
            if "non_compute_frac" in ov_sub.columns:
                agg_dict["trace_non_compute_frac"] = ("non_compute_frac", "mean")
            ov_pp = ov_sub.groupby(ov_keys).agg(**agg_dict).reset_index()
            pp_rows = pp_rows.merge(ov_pp, on=ov_keys, how="left")
    pp_cols = [c for c in ["strategy", "topo", "device_name", "seq_len", "mbs", "remat", "pp", "pp_microbatches",
                           "global_tps", "mfu", "theoretical_bubble_frac", "measured_bubble_from_tps",
                           "trace_idle_frac", "trace_non_compute_frac",
                           "theoretical_util_frac", "measured_util_from_tps"]
               if c in pp_rows.columns]
    sort_cols = [c for c in ["topo", "device_name", "strategy", "seq_len", "mbs", "remat", "pp", "pp_microbatches"] if c in pp_cols]
    pp_rows.sort_values(sort_cols)[pp_cols].to_csv(out / "pp_bubble.csv", index=False)


# ---- Analytical alpha-beta communication & crossover model (Gap #3) --------
def load_comm_fits(comm_dir: Path) -> dict:
    """Load fitted (alpha_us, beta_GBps) per topology from comm_bench.py outputs, with Perlmutter defaults."""
    # Defaults calibrated to Perlmutter A100 NVLink-3 (4x25 GB/s/dir) and Slingshot-11 (25 GB/s NIC)
    fits = {
        "intra": {
            "all_reduce": {"alpha_us": 18.0, "beta_GBps": 75.0},
            "all_gather": {"alpha_us": 15.0, "beta_GBps": 80.0},
            "reduce_scatter": {"alpha_us": 15.0, "beta_GBps": 80.0},
            "p2p_ring": {"alpha_us": 8.0, "beta_GBps": 85.0},
        },
        "inter": {
            "all_reduce": {"alpha_us": 45.0, "beta_GBps": 11.0},
            "all_gather": {"alpha_us": 40.0, "beta_GBps": 11.5},
            "reduce_scatter": {"alpha_us": 40.0, "beta_GBps": 11.5},
            "p2p_ring": {"alpha_us": 25.0, "beta_GBps": 18.0},
        },
        "mixed": {
            "all_reduce": {"alpha_us": 35.0, "beta_GBps": 18.0},
            "all_gather": {"alpha_us": 30.0, "beta_GBps": 19.0},
            "reduce_scatter": {"alpha_us": 30.0, "beta_GBps": 19.0},
            "p2p_ring": {"alpha_us": 18.0, "beta_GBps": 22.0},
        },
    }
    if not comm_dir.exists():
        return fits
    for jf in sorted(comm_dir.glob("*.json")):
        try:
            d = json.loads(jf.read_text())
            ab = d.get("alpha_beta") or {}
            nodes = int(d.get("nodes") or 1)
            world = int(d.get("world") or 4)
            gpn = int(d.get("gpn") or (world // max(1, nodes)))
            bucket = "intra" if nodes == 1 else ("inter" if gpn == 1 else "mixed")
            for op, vals in ab.items():
                if vals.get("alpha_us") is not None and vals.get("beta_GBps"):
                    fits[bucket][op] = {
                        "alpha_us": max(1.0, float(vals["alpha_us"])),
                        "beta_GBps": float(vals["beta_GBps"]),
                    }
        except Exception:
            continue
    return fits


def predict_alpha_beta(g_df: pd.DataFrame, comm_dir: Path) -> pd.DataFrame:
    """Predict per-step communication time, pipeline bubble, and throughput using Hockney alpha-beta model.

    Llama-3 1B architecture constants (from bench.py):
      P = 1.236e9 parameters (bf16: 2 bytes/param; fp32 master/reduce where applicable),
      L = 16 transformer layers, H = 2048 hidden dim.
    Per optimizer step with global tokens T = tokens_per_step, world W, microbatch B = mbs, seq S = seq_len:
      - Compute time per step on W GPUs: T_comp = T / (W * single_tps(S, remat))
      - DDP: 1 AllReduce over gradients (2*P bytes per rank) at step end.
      - FSDP: per layer (fwd AG + bwd AG + bwd RS; with full remat, +1 fwd AG) of shard size (2*P/L)/dp_shard.
      - HSDP (r, s): FSDP collectives within shard group (intra-node NVLink) + 1 AllReduce across replicate group (inter-node).
      - TP (degree tp): per layer, 2 AllGather + 2 ReduceScatter (sequence-parallel) of activation size 2*B*S*H/tp per microstep.
      - PP (degree pp, m microbatches): P2P send/recv of 2*B*S*H bytes per boundary in fwd+bwd, plus 1F1B bubble ((pp-1)/(m+pp-1))*T_comp.
    """
    fits = load_comm_fits(comm_dir)
    P_PARAMS = 1.236e9
    N_LAYERS = 16
    HIDDEN = 2048
    BYTES_PER_ELEM = 2.0  # bf16

    # Calibrate single-GPU tokens/s per (seq_len, remat, device_name) from Phase 0 / single runs,
    # falling back to empirical ~16,200 tok/s (none) / ~12,500 tok/s (full) from smoke logs.
    single_map = {}
    for _, r in g_df[(g_df["strategy"] == "single") & (g_df["status"] == "OK")].iterrows():
        single_map[(int(r["seq_len"]), str(r["remat"]), str(r.get("device_name", "")))] = float(r["global_tps"])
        single_map[(int(r["seq_len"]), str(r["remat"]), "")] = float(r["global_tps"])

    pred_rows = []
    for _, r in g_df[g_df["world"] >= 1].iterrows():
        strat = str(r["strategy"])
        topo = str(r["topo"])
        W = max(1, int(r["world"]))
        S = max(1, int(r["seq_len"]))
        B = max(1, int(r["mbs"]))
        T = float(r["tokens_per_step"]) if r["tokens_per_step"] > 0 else float(B * S * W)
        remat = str(r["remat"])
        dev = str(r.get("device_name", ""))
        tp = max(1, int(r["tp"])) if r["tp"] > 0 else 1
        pp = max(1, int(r["pp"])) if r["pp"] > 0 else 1
        dp_rep = max(1, int(r["dp_replicate"])) if r["dp_replicate"] > 0 else 1
        dp_shd = max(1, int(r["dp_shard"])) if r["dp_shard"] > 0 else 1
        m_pp = max(1, int(r["pp_microbatches"])) if pp > 1 and r["pp_microbatches"] > 0 else 1

        # Select network tier from topology (NxG)
        try:
            n_nodes, gpn = [int(x) for x in topo.split("x")]
        except Exception:
            n_nodes, gpn = (1, W)
        net_tier = "intra" if n_nodes == 1 else ("inter" if gpn == 1 else "mixed")
        f_net = fits[net_tier]
        f_intra = fits["intra"]
        f_inter = fits["inter"]

        s_tps = (single_map.get((S, remat, dev))
                 or single_map.get((S, remat, ""))
                 or (12500.0 if remat == "full" else 16200.0))
        t_comp_s = T / (W * s_tps)

        dp_deg = max(1, W // (tp * pp))
        n_microsteps = max(1.0, T / (B * S * dp_deg))

        comm_calls = 0.0
        comm_bytes_per_rank = 0.0
        t_comm_s = 0.0
        overlap_assumed = 0.0

        # 1. Data-parallel / FSDP / HSDP communication
        if dp_rep > 1 and dp_shd == 1:
            # Pure DDP: bucketed AllReduce once per optimizer step (~4 buckets)
            n_buckets = 4.0
            b_ar = (P_PARAMS * BYTES_PER_ELEM) / (tp * pp)
            ab = f_net["all_reduce"]
            t_dp = n_buckets * (ab["alpha_us"] * 1e-6) + b_ar / (ab["beta_GBps"] * 1e9)
            comm_calls += n_buckets
            comm_bytes_per_rank += b_ar
            t_comm_s += t_dp
            overlap_assumed = 0.55
        elif dp_shd > 1:
            # FSDP2 / HSDP: per-layer AllGather (fwd + bwd) and ReduceScatter (bwd)
            ag_per_layer = 3.0 if remat == "full" else 2.0
            rs_per_layer = 1.0
            layers_local = N_LAYERS / pp
            shard_bytes = (P_PARAMS * BYTES_PER_ELEM) / (tp * pp * dp_shd)
            # In HSDP (dp_rep > 1, dp_shd > 1), shard group stays intra-node when dp_shd <= gpn
            f_shd = f_intra if (dp_rep > 1 and dp_shd <= gpn) else f_net
            ab_ag = f_shd["all_gather"]
            ab_rs = f_shd["reduce_scatter"]
            n_ag = layers_local * ag_per_layer * (1.0 if dp_shd > 1 else 0.0)
            n_rs = layers_local * rs_per_layer * (1.0 if dp_shd > 1 else 0.0)
            t_fsdp = (
                n_ag * (ab_ag["alpha_us"] * 1e-6 + shard_bytes / (ab_ag["beta_GBps"] * 1e9))
                + n_rs * (ab_rs["alpha_us"] * 1e-6 + shard_bytes / (ab_rs["beta_GBps"] * 1e9))
            )
            comm_calls += (n_ag + n_rs)
            comm_bytes_per_rank += (n_ag + n_rs) * shard_bytes
            if dp_rep > 1:
                # HSDP inter-node AllReduce on shard gradients
                ab_ar = f_inter["all_reduce"]
                b_rep = (P_PARAMS * BYTES_PER_ELEM) / (tp * pp * dp_shd)
                t_fsdp += 4.0 * (ab_ar["alpha_us"] * 1e-6) + b_rep / (ab_ar["beta_GBps"] * 1e9)
                comm_calls += 4.0
                comm_bytes_per_rank += b_rep
            t_comm_s += t_fsdp
            overlap_assumed = 0.65

        # 2. Tensor-parallel communication (blocking along critical path)
        if tp > 1:
            layers_local = N_LAYERS / pp
            # 2 AG + 2 RS per layer in fwd, 2 AG + 2 RS in bwd (+fwd recompute if full remat)
            tp_mult = 1.5 if remat == "full" else 1.0
            n_tp_coll = layers_local * 4.0 * tp_mult * n_microsteps
            act_shard_bytes = (B * S * HIDDEN * BYTES_PER_ELEM) / tp
            f_tp = f_intra if tp <= gpn else f_net
            ab_ag = f_tp["all_gather"]
            ab_rs = f_tp["reduce_scatter"]
            alpha_tp = 0.5 * (ab_ag["alpha_us"] + ab_rs["alpha_us"]) * 1e-6
            beta_tp = 0.5 * (ab_ag["beta_GBps"] + ab_rs["beta_GBps"]) * 1e9
            t_tp = n_tp_coll * (alpha_tp + act_shard_bytes / beta_tp)
            comm_calls += n_tp_coll
            comm_bytes_per_rank += n_tp_coll * act_shard_bytes
            t_comm_s += t_tp  # TP collectives are on the critical path (exposed)

        # 3. Pipeline-parallel P2P communication & 1F1B bubble
        t_bubble_s = 0.0
        if pp > 1:
            t_bubble_s = ((pp - 1.0) / (m_pp + pp - 1.0)) * t_comp_s
            n_p2p = 2.0 * m_pp * (pp - 1.0) / pp
            p2p_bytes = B * S * HIDDEN * BYTES_PER_ELEM / tp
            ab_p2p = f_net["p2p_ring"]
            t_p2p = n_p2p * (ab_p2p["alpha_us"] * 1e-6 + p2p_bytes / (ab_p2p["beta_GBps"] * 1e9))
            comm_calls += n_p2p
            comm_bytes_per_rank += n_p2p * p2p_bytes
            t_comm_s += t_p2p

        # Exposed communication combines non-overlapped DP/FSDP + critical-path TP/PP
        t_exposed_s = t_comm_s * (1.0 - overlap_assumed) if (tp == 1 and pp == 1) else (
            t_comm_s * (1.0 - 0.3 * overlap_assumed)
        )
        t_step_pred_s = t_comp_s + t_bubble_s + t_exposed_s
        pred_tps = T / t_step_pred_s if t_step_pred_s > 0 else np.nan
        meas_tps = float(r["global_tps"]) if pd.notna(r["global_tps"]) else np.nan
        rel_err = ((pred_tps - meas_tps) / meas_tps) if (pd.notna(meas_tps) and meas_tps > 0) else np.nan

        pred_rows.append(dict(
            strategy=strat, topo=topo, device_name=dev, seq_len=S, mbs=B, remat=remat,
            pp_microbatches=m_pp, tokens_per_step=int(T), net_tier=net_tier,
            comm_calls=round(comm_calls, 1),
            comm_mib_per_rank=round(comm_bytes_per_rank / (1024**2), 2),
            pred_comp_ms=round(t_comp_s * 1e3, 2),
            pred_comm_ms=round(t_comm_s * 1e3, 2),
            pred_exposed_comm_ms=round(t_exposed_s * 1e3, 2),
            pred_bubble_ms=round(t_bubble_s * 1e3, 2),
            pred_step_ms=round(t_step_pred_s * 1e3, 2),
            pred_global_tps=round(pred_tps, 1) if pd.notna(pred_tps) else np.nan,
            measured_global_tps=round(meas_tps, 1) if pd.notna(meas_tps) else np.nan,
            rel_error=round(rel_err, 4) if pd.notna(rel_err) else np.nan,
        ))
    return pd.DataFrame(pred_rows)


pred_df = predict_alpha_beta(g, Path(a.comm_dir))
if len(pred_df):
    pred_df.to_csv(out / "alpha_beta_predictions.csv", index=False)

print(dm.round(2).to_string(index=False))
