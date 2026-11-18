# Benchmark Results Audit Summary

_Audited 2026-11-18 (post-M3.4 final verification) from `/global/homes/y/yihsinch/project/3dpar/results` using `analysis/audit_results.py` and the corrected `analysis/trace_overlap.py`._

This document preserves the original **Pre-M3 Baseline Findings**, the **M1/M2/M3 Remediation**, and the **Post-M3.4 Final Verification** so that every discovered anomaly, code fix, and Slurm re-run remains traceable.

---

## 1. Executive Summary

A full reproducible audit across all finished benchmark sweeps in `results/` confirms:

- **Final inventory: `40` subdirectories (`34` canonical + `6` auxiliary), `919` rows** — `809 OK`, `104 OOM`, `4 ERROR`, `2 TIMEOUT`. All `4 ERROR` and `2 TIMEOUT` rows are historical `collective_tests` diagnostics; every canonical sweep is clean.
- **Zero canonical failures or drift**: **`896` canonical rows (`798 OK`, `98 OOM`, `0 ERROR`, `0 TIMEOUT`)** across **`34` canonical sweep directories** (`39.66 h` cumulative run wall time). Every `results.jsonl` line parses cleanly, every `spec.json` agrees with its row, and 100% of runs share the exact same software stack (`torch 2.16.0.dev20261028+cu132`, `cuda 13.2`, `nccl 2.32.3`, `torchtitan c1522ec2087dd2a59ad125228720653823f19970`).
- **All `104` `OOM` rows carry valid telemetry** (`peak_reserved_gib_max_rank >= 0.70 * eff_mem_cap_gib`); all **`148`** profiler traces (`100` in `p6_40gb`, `36` in `p2_pp_40gb`, `12` in `p2_pp_80gb`) decompress and parse cleanly with `n_steps = 1` after the `trace_overlap.py` fix.
- **Strict audit is green**: `python analysis/audit_results.py --results-dir results --verify-traces` exits **`0`** with **`11/11` checks `PASS`** and **`FAIL=0, KNOWN=0 | OVERALL=PASS`**. The auxiliary-aware `--allow-known --include-aux --verify-traces` also exits **`0`** with `FAIL=0, KNOWN=8` (the `6` historical `collective_tests` failures plus `2` historical `__nograph` cudagraph mismatches).
- **Orphan hygiene is complete**: `55` unreferenced run directories, `2` `results_superseded.jsonl` files, and `1` incomplete diagnostic directory were safely archived under `results_archive/`, leaving **`0`** orphan directories.

### 1.1 Historical Anomalies (all remediated)

1. **`14` canonical `4x1` `ERROR` rows** — `12` in `p3_4x1_40gb` DDP/HSDP (Slurm Job **`60887205`**) + `2` in `p6_40gb` DDP (Slurm Job **`61025904`**) — caused by multi-node GDR overrides in `driver/run_sweep.py` being gated only on `(tp > 1 or pp > 1)`, which omitted `ddp` (`dp_replicate=4`) and `hsdp` (`dp_replicate=2, dp_shard=2`). **Fixed in M1** with `DP_4X1_WORKAROUND = "rdvz_xnic2"` and verified before benchmarking; **re-run clean in M3**.
2. **`36` `cudagraph=False` / `cuda_graph=True` fidelity mismatches** — caused by `titan_recipes/bench.py` not wiring `TrainingConfig.disable_cuda_graphs`. **Fixed in M2** and re-run with true `cuda_graph=False` in M3.1/M3.2/M3.3.
3. **`3` mixed-transport groups and `2` `CV > 3%` repeat groups** — `p3_2x2_40gb` (`p3_tp_2x2`), `p6_40gb` (`p6_tp_2x2`), and `h8_40gb` (`h8_dp2_tp4_pp1`) mixed `NCCL_NET_GDR_READ=0` with `NCCL_NET_GDR_LEVEL=LOC`. **Unified on `('0', 'LOC', '1')` and re-run in M3.2**, dropping the `p3_tp_2x2` CVs to `0.254%` / `0.232%`.
4. **`1` masked mixed-hardware auxiliary run and historical `collective_tests` failures** — `smoke_nogdrread_40gb/smoke2n_pp` had ranks `0..3` on 40 GB and ranks `4..7` on 80 GB; `collective_tests` retains `6` historical `ERROR`/`TIMEOUT` rows. **Fixed/re-run in M3.1** (pure 40 GB) and **registered as expected `KNOWN` diagnostics**.
5. **`analysis/trace_overlap.py` ~5–8x window inflation and `7` narrative/metric inaccuracies in `RESULTS_SUMMARY.md`** — **Fixed in M2 (F7)** and **corrected in M3.4 (F11)**; see §5.

---

## 2. Inventory & Orphan Directory Hygiene (F8)

### 2.1 Post-M3.4 Active Inventory (`results/`)

- **`34` Canonical Sweep Directories (`896` rows: `798 OK`, `98 OOM`, `0 ERROR`, `0 TIMEOUT`)**:
  - `smoke_40gb` (9), `p0_40gb` (36), `p0_80gb` (36), `p2_{ddp,fsdp,tp}_40gb` (108 each), `p2_pp_40gb` (117), `p2_{ddp,fsdp,tp}_80gb` (36 each), `p2_pp_80gb` (39), `p3_{1x4,2x2,4x1}_40gb` (30 each), `p4w_n{1,2,4}_{40,80}gb` (4, 3, 3 per HW), `p4s_n{1,2,4}_{40,80}gb` (9, 4/6, 3 per HW), `p5_s{2048,8192,16384}_{40,80}gb` (8 each), `p6_40gb` (28), `h8_40gb` (7).
- **`6` Auxiliary Directories (`23` rows: `11 OK`, `6 OOM`, `4 ERROR`, `2 TIMEOUT`; plus `3` `comm/*.json` files)**:
  - `collective_tests` (9 rows: `3 OK`, `4 ERROR`, `2 TIMEOUT`, plus `refresh_manifest.json`)
  - `comm` (`3` NCCL microbenchmark JSONs: `N1_g4.json`, `N4_g1.json`, `N4_g4.json`)
  - `oom_40gb` (8 rows: `3 OK`, `5 OOM`; `steps=4, warmup=1, global_tokens=-1`)
  - `smoke_nogdr_40gb` (1 `OK` row: `smoke2n_pp`)
  - `smoke_nogdrread_40gb` (1 `OK` row: `smoke2n_pp`, pure `NVIDIA A100-SXM4-40GB`)
  - `verify_4x1_m1` (4 rows: `3 OK`, `1 OOM`; M1 pre-benchmark verification, Job `61505399`)
- **Archived**: `smoke_launchpar_40gb` and `collective_tests_probe` now live under `results_archive/`.

### 2.2 Safe Orphan Hygiene Executed

All `55` unreferenced run directories and `2` `results_superseded.jsonl` files detected by `analysis/audit_results.py` prior to cleanup were handled without modifying any active `results.jsonl` row:

| Target | Contents | Action Taken | Archive / Manifest Location |
|---|---|---|---|
| `results/p2_ddp_80gb/{p2_fsdp_*,p2_tp_*}` (`52` `spec.json`-only dirs) | Pre-split `p2_80g` `spec.json`-only debris (0 refs in `p2_ddp_80gb/results.jsonl`; 100% present in `p2_fsdp_80gb` / `p2_tp_80gb`) | Verified programmatically & deleted | `results_archive/p2_ddp_80gb_deleted_spec_only.json` |
| `results/p2_ddp_80gb/p2_fsdp_s1024_b1_selective` + `results_superseded.jsonl` | Truncated log/structured_log dir (`10` files) + superseded `52`-row JSONL | Moved | `results_archive/p2_ddp_80gb/` |
| `results/p4s_n2_80gb/p4s_tp_2x4` + `results_superseded.jsonl` | Failed pre-refresh `ERROR` logs + `comm_traces/rank_0..7` (`7.0 MB`) | Moved | `results_archive/p4s_n2_80gb_superseded/` |
| `results/smoke_launchpar_40gb/` | Aborted `NCCL_LAUNCH_MODE=PARALLEL` diagnostic lacking `results.jsonl` (`3.2 MB`) | Moved | `results_archive/smoke_launchpar_40gb/` |

Post-cleanup verification confirmed **`0`** orphan directories and **`0`** `results_superseded.jsonl` files, with all active rows intact.

---

## 3. Reproducible Audit Script (`analysis/audit_results.py`, F5)

Implemented using Python standard library only (`argparse`, `collections`, `datetime`, `gzip`, `json`, `math`, `pathlib`, `re`, `statistics`, `sys`), importing `SWEEPS` from `driver/sweeps.py`.

### 3.1 How to Run

```bash
# Strict mode across canonical dirs (exits 1 if any FAIL finding exists):
python analysis/audit_results.py --results-dir results --verify-traces --json-out /tmp/audit_strict.json

# Strict mode including auxiliary directories (collective_tests, oom_40gb, smoke_nogdr*, verify_4x1_m1):
python analysis/audit_results.py --results-dir results --verify-traces --include-aux

# Allowlist mode (downgrades documented historical anomalies to KNOWN; exits 1 on ANY new regression):
python analysis/audit_results.py --results-dir results --allow-known --include-aux --verify-traces

# Filter by subdirectory substring:
python analysis/audit_results.py --only p6 --allow-known --verify-traces
```

Exit codes: `0` = zero `FAIL` findings, `1` = one or more active `FAIL` findings, `2` = invalid CLI args or missing `--results-dir`.

### 3.2 All 11 Audit Checks & Final Post-M3.4 Status

| Check ID | Severity | Scope | Final Strict Result | `--allow-known --include-aux` |
|---|---|---|---|---|
| `CHK_JSONL_SCHEMA` | `CRITICAL` | All `results.jsonl` + `spec.json` | **PASS** (0 parse errors, 0 duplicates, 0 spec mismatches) | **PASS** |
| `CHK_SWEEP_GRID` | `CRITICAL` | 34 canonical dirs vs `SWEEPS` | **PASS** (`p4s_n2_80gb` accepts `p4s_tp_2x4_r{0,1,2}`) | **PASS** |
| `CHK_ORPHAN_DIRS` | `MEDIUM/HIGH` | All subdirs (excl. `env`, `comm`) | **PASS** (`0` orphans) | **PASS** |
| `CHK_HW_PURITY` | `CRITICAL` | All `mem_rank*.json` vs `world` & `_40gb`/`_80gb` | **PASS** (0 mixed/wrong-HW canonical runs) | **PASS** |
| `CHK_SW_STACK` | `HIGH` | All rows + `env/torchtitan_commit.txt` | **PASS** (`torch 2.16.0.dev20261028+cu132`, `cuda 13.2`, `nccl 2.32.3`, `tt c1522ec2`) | **PASS** |
| `CHK_TRANSPORT` | `HIGH` | Multi-node `OK` (`nccl_net`, `(GDR_READ, GDR_LEVEL, CROSS_NIC)`) | **PASS** (unified per strategy) | **PASS** |
| `CHK_CUDAGRAPH_FIDELITY` | `CRITICAL` | `bool(spec.cudagraph) == bool(row.cuda_graph)` | **PASS** (0 canonical mismatches) | **KNOWN(2)** (`collective_tests`) |
| `CHK_UNEXPECTED_FAILURES` | `CRITICAL` | `ERROR`, `TIMEOUT`, `NO_METRICS`, `BAD_NET` | **PASS** (0 canonical failures) | **KNOWN(6)** (`collective_tests`) |
| `CHK_REPEAT_CONSISTENCY` | `HIGH` | Canonical repeat groups (status + CV > 3%) | **PASS** (`p3_tp_2x2` CV `0.254%`/`0.232%`) | **PASS** |
| `CHK_OOM_TELEMETRY` | `HIGH` | All `OOM` rows (`peak_reserved >= 0.7 * eff_cap`) | **PASS** (`98/98` canonical OOMs) | **PASS** (`104/104` all OOMs) |
| `CHK_METRICS_AND_TRACES` | `HIGH` | `n_steady`, `mfu`, `loss_curve`, outliers, traces | **PASS** (`798/798` canonical OK; `148/148` verified traces) | **PASS** |

**Observed audit output (strict):** `Inventory: 40 subdirs (34 canonical, 6 aux), 919 rows (896 canonical, 23 aux) | Checks: 11/11 passed, 0 failed | findings: FAIL=0, KNOWN=0 | OVERALL=PASS`.

---

## 4. Detailed Findings & Anomalies (Historical → Remediation)

1. **`14` Canonical `4x1` `ERROR` Rows (`CHK_UNEXPECTED_FAILURES`)**:
   - **`p3_4x1_40gb` (12 rows, Slurm Job `60887205`)**: `p3_{ddp,hsdp}_4x1_s{2048,8192}_r{0,1,2}` (`rc=134` or `143`).
   - **`p6_40gb` (2 rows, Slurm Job `61025904`)**: `p6_ddp_4x1_s{2048,16384}` (`rc=134`).
   - Additional `collective_tests` diagnostics (Slurm Job `60990968`): `p3_ddp_4x1_s2048__gdr0` (`ERROR rc=134`) and `p3_ddp_4x1_s2048__nograph` (`TIMEOUT rc=-9`).
   - **Root cause**: `driver/run_sweep.py` multi-node transport overrides were gated on **`tp > 1 or pp > 1`**, omitting `ddp` (`dp_replicate=4`) and `hsdp` (`dp_replicate=2, dp_shard=2`). `step_env_rank0.json` for the failed runs shows **`NCCL_NET_GDR_LEVEL=PHB`**, `NCCL_CROSS_NIC=1`, and unset `FI_CXI_RDZV_THRESHOLD`; rank logs show `Connected all rings, use ring PXN 0 GDR 1` over `NET/AWS Libfabric/3/GDRDMA`, followed by `WorkNCCL.cpp:372 Operation timed out after 600182 ms` (`600` s HSDP, `300` s DDP, `100` s init) and a 15,000 ms `FlightRecorderHook` dump hang.
   - **Remediation**: M1 probes (Job `61503752`) falsified `NCCL_CROSS_NIC=0` (`2/2 TIMEOUT`) and validated `rdvz_xnic2` (`6/6 OK`, `PHB` GDRDMA preserved). `DP_4X1_WORKAROUND = "rdvz_xnic2"` was added to `driver/run_sweep.py`, verified by Job `61505399` (`results/verify_4x1_m1/`), and re-run clean in M3 Job `61516129`. Post-M3: `p3_ddp_4x1_s2048` `9,697 t/s/GPU`, `p3_hsdp_4x1_s2048` `6,141`, `p3_hsdp_4x1_s8192` `16,015`; `p3_ddp_4x1_s8192` is a genuine 40 GB `OOM` (`32.34 / 37.69 GiB`); `p6_ddp_4x1_s2048` `9,502`; `p6_ddp_4x1_s16384` genuine `OOM` (`38.08 / 38.27 GiB`).
2. **`36` `cudagraph=False` / `cuda_graph=True` Rows (`CHK_CUDAGRAPH_FIDELITY`, fixed in M2 F6)**:
   - `titan_recipes/bench.py` did not set `TrainingConfig.disable_cuda_graphs = not s.cudagraph`.
   - Impacted `4` explicit `_nocg` ablations, `30` multi-node PP/hybrid-PP runs, and `2` historical `collective_tests` `__nograph` rows.
   - **Remediation**: M2 wired the flag; M3.1/M3.2/M3.3 re-ran every affected cell with true `cuda_graph=False`. Real ablation: `p6_ddp_1x4_s2048_nocg` `16,657` (`-0.58%`), `p6_fsdp_1x4_s2048_nocg` `17,079` (`-1.64%`), **`p6_tp_1x4_s2048_nocg` `5,433` (`-53.91%`)**, `p6_pp_1x4_s2048_nocg` `9,783` (`-0.72%`). The two historical `collective_tests` `__nograph` probes remain documented `KNOWN` exemptions.
3. **`3` Mixed-Transport Groups & `2` `CV > 3%` Repeat Groups (`CHK_TRANSPORT`, `CHK_REPEAT_CONSISTENCY`)**:
   - `p3_2x2_40gb` (`p3_tp_2x2`) previously mixed `NCCL_NET_GDR_READ=0` with `NCCL_NET_GDR_LEVEL=LOC`, producing CVs `10.82%` / `15.79%`.
   - `p6_40gb` (`p6_tp_2x2`) and `h8_40gb` (`h8_dp2_tp4_pp1`) likewise mixed transport modes.
   - **Remediation**: M3.2 unified all TP/PP multi-node cells on `('0', 'LOC', '1')` and re-ran them. Post-M3 `p3_tp_2x2_s2048` `5,618` (CV `0.254%`), `s8192` `6,337` (CV `0.232%`); `p6_tp_2x2_s2048` `5,607`; `h8_dp2_tp4_pp1` `8,333`.
4. **Auxiliary Directory Findings**:
   - `smoke_nogdrread_40gb/smoke2n_pp` previously masked ranks `0..3` on `A100-SXM4-40GB` and ranks `4..7` on `A100-SXM4-80GB` because `run_sweep.py` inspected `sorted(devices)[0]`. **Remediation**: M1 hardens hardware validation to inspect all ranks' `mem_rank*.json`; M3.1 re-ran the cell on pure 40 GB (`6,974 t/s/GPU`, `18.37%` MFU).
   - `collective_tests`: `9` rows (`3 OK`, `4 ERROR`, `2 TIMEOUT`), including `p3_tp_4x1_s2048__gdr0_gdrloc` (`ERROR rc=1`). These are historical probes retained as expected `KNOWN` diagnostics.
   - `oom_40gb`: `8` FSDP binary-search rows (`3 OK`, `5 OOM`); `s35840`/`s37888` logged `n_steady=4` before OOMing at step 4.
5. **Canonical Grid Override (`CHK_SWEEP_GRID`)**:
   - `p4s_n2_80gb`: `p4s_tp_2x4` was replaced by `3` repeat rows `p4s_tp_2x4_r{0,1,2}` (`rerun_failing.py`), verified hardware-pure (`80GB`); `audit_results.py` now accepts this exact grid.

---

## 5. Corrected `trace_overlap.py` Metrics (F7) & `RESULTS_SUMMARY.md` Corrections (F11)

### 5.1 Corrected `trace_overlap.py` Across All `148` Traces

Fixing `analysis/trace_overlap.py` to filter `cat == "user_annotation"` and deduplicate by `ProfilerStep#` name eliminates the ~5–8x window inflation (`n_steps = 1`, `window_source = correlated_steps(1)` across **`148/148`** traces: `100` in `p6_40gb`, `36` in `p2_pp_40gb`, `12` in `p2_pp_80gb`). Selected per-run rank means:

| Run | `window_ms` | `compute_frac` | `non_compute_frac` | `exposed_frac_of_window` | `overlap_ratio` | `idle_frac` |
|---|---:|---:|---:|---:|---:|---:|
| `p6_ddp_1x4_s2048` | 983.4 | **0.9356** | 0.0644 | 0.0453 | 0.5022 | **0.0190** |
| `p6_ddp_1x4_s2048_nocg` *(M3.1)* | 1002.6 | 0.8670 | 0.1330 | 0.0489 | 0.4226 | **0.0842** |
| `p6_ddp_2x2_s2048` | 1376.3 | **0.6581** | 0.3419 | 0.3294 | 0.2072 | **0.0125** |
| **`p6_ddp_4x1_s2048`** *(M3.1 new)* | **1829.9** | **0.4932** | **0.5068** | **0.4958** | **0.1151** | **0.0110** |
| `p6_fsdp_1x4_s2048` | 956.3 | **0.8948** | 0.1052 | 0.0932 | 0.7292 | **0.0120** |
| `p6_fsdp_1x4_s2048_nocg` *(M3.1)* | 975.2 | 0.8966 | 0.1034 | 0.0770 | 0.7592 | 0.0265 |
| `p6_fsdp_2x2_s2048` | 1791.1 | **0.4714** | 0.5286 | 0.5230 | 0.4140 | **0.0055** |
| `p6_fsdp_4x1_s2048` | 3073.0 | **0.2616** | 0.7384 | 0.7320 | 0.2183 | **0.0064** |
| `p6_fsdp_1x4_s16384` | 7801.4 | **0.9826** | 0.0174 | 0.0156 | 0.8143 | **0.0018** |
| `p6_fsdp_2x2_s16384` | 8192.9 | **0.9289** | 0.0711 | 0.0684 | 0.7710 | **0.0027** |
| `p6_fsdp_4x1_s16384` | 10061.8 | **0.7903** | 0.2097 | 0.2083 | 0.7166 | **0.0015** |
| `p6_tp_1x4_s2048` | 1406.6 | **0.7215** | 0.2785 | 0.1865 | 0.0090 | **0.0921** |
| `p6_tp_1x4_s2048_nocg` *(M3.1)* | **3916.7** | **0.2441** | **0.7559** | **0.5482** | 0.0006 | **0.2077** |
| `p6_tp_2x2_s2048` *(M3.2 gdrloc)* | 2950.6 | 0.3437 | 0.6563 | 0.6125 | 0.0014 | 0.0439 |
| `p6_tp_4x1_s2048` | 4853.7 | **0.2087** | 0.7913 | 0.7643 | 0.0006 | **0.0270** |
| `p6_tp_1x4_s16384` | 9476.8 | 0.8432 | 0.1568 | 0.1430 | 0.0018 | 0.0137 |
| `p6_tp_2x2_s16384` | 21815.6 | 0.3591 | 0.6409 | 0.6348 | 0.0002 | 0.0061 |
| `p6_tp_4x1_s16384` | 39045.9 | **0.2002** | 0.7998 | 0.7964 | 0.0001 | **0.0034** |
| `p6_pp_1x4_s2048` | 1669.8 | 0.4533 | 0.5467 | 0.5214 | 0.0130 | 0.0252 |
| `p6_pp_1x4_s2048_nocg` *(M3.1)* | 1689.3 | 0.4338 | 0.5662 | 0.5216 | 0.0005 | 0.0446 |
| `p6_pp_2x2_s2048` *(M3.2)* | 1691.8 | 0.4324 | 0.5676 | 0.5237 | 0.0020 | 0.0439 |
| `p6_pp_4x1_s2048` *(M3.3)* | 1720.2 | 0.4279 | 0.5721 | 0.5300 | 0.0135 | 0.0421 |
| `p6_pp_1x4_s16384` | 13929.9 | 0.5352 | 0.4648 | 0.4617 | 0.0127 | 0.0031 |
| `p6_pp_2x2_s16384` *(M3.2)* | 13931.6 | 0.5316 | 0.4684 | 0.4632 | 0.0144 | 0.0052 |
| `p6_pp_4x1_s16384` *(M3.3)* | 14224.4 | 0.5210 | 0.4790 | 0.4739 | 0.0170 | 0.0051 |
| `p2_pp_m4_r{0,1,2}` (40GB mean) | 2960.8 | **0.4816** | **0.5184** | 0.5044 | 0.0119 | 0.0140 |
| `p2_pp_m8_r{0,1,2}` (40GB mean) | 2472.8 | **0.5701** | **0.4299** | 0.4118 | 0.0084 | 0.0180 |
| `p2_pp_m16_r{0,1,2}` (40GB mean) | 2226.6 | **0.6293** | **0.3707** | 0.3517 | 0.0052 | 0.0190 |

_**PP Bubble Clarification:** In PP traces, `ncclDevKernel_SendRecv` spin-wait kernels remain resident on the GPU stream during pipeline bubbles, so kernel-free `idle_frac` (`1 - union(all)/window`) stays `0.003–0.025`, while **`non_compute_frac = 1 - compute_busy/window`** captures the pipeline bubble + P2P spin-wait + stage imbalance (`0.518 / 0.430 / 0.371` across `m = 4 / 8 / 16`, approaching theoretical `(p-1)/(m+p-1) = 0.429 / 0.273 / 0.158`)._

### 5.2 `RESULTS_SUMMARY.md` Inaccuracies — All Resolved in M3.4 (F11)

1. **`p2` max CV**: corrected to median **`0.063%`**, max **`0.470%`** (`p2_ddp_40gb/p2_ddp_s4096_b1_selective`).
2. **`p2_pp_m4/8/16` scaling**: corrected to **`53.7% / 64.2% / 71.4%`** of `p0_40gb/base_s4096_b2_selective` (`20,658 t/s/GPU`).
3. **`p5` FSDP memory narrative**: distinguishes `peak_alloc_gib_max_rank` (`~5.6 GiB` FSDP/TP, `~7.6 GiB` PP) from **`peak_reserved_gib_max_rank`** (`11.39 -> 16.20 -> 22.98 GiB` across `s2048 -> s8192 -> s16384`), explaining the `3` genuine 40 GB allocator-cap OOMs at `s8192 f=0.35` (`13.83 GiB`) and `s16384 f=0.50/0.35` (`19.70 / 13.81 GiB`).
4. **`p6` vs `p3` `s2048`**: corrected to `0.01–0.48%` on intra-node/TP/PP and `2.0–3.1%` slower on cross-node DDP/FSDP (`p6_ddp_2x2` `-2.43%`, `p6_fsdp_2x2` `-2.10%`, `p6_ddp_4x1` `-2.01%`, `p6_fsdp_4x1` `-3.12%`).
5. **CUDA-graph ablation**: replaced the "throughput-neutral" claim with real `cuda_graph=False` results (`ddp 16,657 [-0.58%]`, `fsdp 17,079 [-1.64%]`, **`tp 5,433 [-53.91%]`**, `pp 9,783 [-0.72%]`).
6. **`trace_overlap.py`**: replaced the inflated `0.81–0.86` idle / `0.07–0.18` compute numbers with the corrected `148`-trace table above (`n_steps = 1`).
7. **Auxiliary directories**: documented all `9` `collective_tests` rows (including `p3_tp_4x1_s2048__gdr0_gdrloc`), `oom_40gb`, `smoke_nogdr_40gb`, `smoke_nogdrread_40gb` (now pure 40 GB), and `verify_4x1_m1`.

---

## 6. M3 Slurm Execution Summary (`0` `regular` QoS Jobs)

All M3 jobs passed **`-A m5421_g`**, explicit **`-C "gpu&hbm40g"`** or **`-C "gpu&hbm80g"`**, and ran exclusively in **`interactive`** or **`debug`** QoS (`0` `regular` QoS jobs). The original M3 plan was executed in full:

| Milestone | Scope | Slurm Jobs | QoS / Hardware | Outcome |
|---|---|---|---|---|
| **M1 probes** | `4x1` DDP/HSDP collective probes | `61503752` | `debug`, `gpu&hbm40g` | `crossnic0` `2/2 TIMEOUT`; `rdvz` `2/2 OK`; `rdvz_xnic2` `6/6 OK`; `gdrloc` `6/6 OK` (~32% slower) |
| **M1 verification** | `results/verify_4x1_m1/` | `61505399` | `debug`, `gpu&hbm40g` | `3 OK`, `1 OOM`; benchmark ordering preserved |
| **M3.1** | `p3_4x1_40gb` DDP/HSDP + `p6_40gb` `4x1` + `_nocg` + `smoke_nogdrread_40gb` | `61516129`, `61516549`, `61516604` | `interactive`/`debug`, `gpu&hbm40g` | `p3_4x1_40gb` `27 OK / 3 OOM / 0 ERROR`; `p6_40gb` `25 OK / 3 OOM / 0 ERROR` |
| **M3.2** | 2-node transport unification + true `cuda_graph=False` | `61521563`, `61521566`, `61521642` | `interactive`/`debug`, `gpu&hbm40g/80g` | `26/26 OK`; `p3_tp_2x2` CV `0.254%`/`0.232%` |
| **M3.3** | 4-node PP `cudagraph=False` cells | `61522459`, `61522473` | `debug`, `gpu&hbm40g/80g` | `12/12 OK` |
| **M3.4** | Audit tooling, `commbench.sbatch` QoS/pinning, archiving, re-aggregation, docs | — (local only) | — | `figs/*` regenerated; `collective_tests_probe` archived; `verify_4x1_m1` registered |

**Final state:** `0` remaining Slurm GPU jobs, `0` canonical `ERROR`/`TIMEOUT` rows, `11/11` audit checks `PASS`, `148/148` traces verified.
