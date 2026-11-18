# Benchmark Results Audit Summary

_Audited 2026-11-18 from `/global/homes/y/yihsinch/project/3dpar/results` using `analysis/audit_results.py` and fixed `analysis/trace_overlap.py`._

## 1. Executive Summary

A full reproducible audit across all finished benchmark sweeps in `results/` confirms:
- **Zero data corruption or software-stack drift** across all **915 baseline active rows** (**896** canonical rows across **34** canonical sweep directories + **19** auxiliary rows across **5** active auxiliary directories, plus **3** `results/comm/*.json` microbenchmark files). Every `results.jsonl` line parses cleanly, every `spec.json` agrees with its `results.jsonl` row, all 100% of runs share the exact same software stack (`torch 2.16.0.dev20261028+cu132`, `cuda 13.2`, `nccl 2.32.3`, `torchtitan c1522ec2087dd2a59ad125228720653823f19970`), all 144 profiler traces decompress and parse cleanly, and all 99 `OOM` rows satisfy `peak_reserved_gib_max_rank >= 0.70 * eff_mem_cap_gib`.
- **Pre-existing orphan debris (55 unreferenced run directories + 2 `results_superseded.jsonl` files + 1 incomplete diagnostic dir) has been safely cleaned/archived** under `results_archive/`, leaving **0** orphan directories and **0** `results_superseded.jsonl` files across all 39 baseline `results/` subdirectories while preserving 100% of the **915** baseline active `results.jsonl` rows untouched.
- **Five real anomalies / defects were uncovered** and mapped to M1/M2 code fixes and an explicit M3 Slurm re-run plan (`0` `regular` QoS jobs required):
  1. **14 canonical `4x1` `ERROR` rows** (`12` in `p3_4x1_40gb` DDP/HSDP + `2` in `p6_40gb` DDP) from missing multi-node GDR overrides for `dp_replicate > 1` (`driver/run_sweep.py`).
  2. **36 `cudagraph=False` / `cuda_graph=True` fidelity mismatches** (`32` canonical + `2` `smoke_nogdr*` + `2` `collective_tests` `__nograph` rows) caused by `titan_recipes/bench.py` not setting `TrainingConfig.disable_cuda_graphs` (now fixed in M2 F6).
  3. **3 mixed-transport canonical groups & 2 `CV > 3%` repeat groups** (`p3_2x2_40gb` `p3_tp_2x2_s2048` CV `10.82%` & `s8192` CV `15.79%`, `p6_40gb` `p6_tp_2x2`, `h8_40gb` `h8_dp2_tp4_pp1`) mixing `gdr0` (`NCCL_NET_GDR_READ=0`) and `gdrloc` (`NCCL_NET_GDR_LEVEL=LOC`).
  4. **1 masked mixed-hardware auxiliary run** (`smoke_nogdrread_40gb/smoke2n_pp`: ranks `0..3` on `40GB`, ranks `4..7` on `80GB`) plus **`collective_tests` failures** (`6` `ERROR`/`TIMEOUT` rows) and **`oom_40gb` warmup-pass OOMs** (`s35840`/`s37888`).
  5. **`analysis/trace_overlap.py` ~5–8x window inflation bug** (now fixed in M2 F7) and **7 narrative/metric inaccuracies in `RESULTS_SUMMARY.md`** (queued for M3 F11).

---

## 2. Inventory & Orphan Directory Hygiene (F8)

### 2.1 Active Inventory (`results/`)
- **34 Canonical Sweep Directories (`896` rows: `788 OK`, `94 OOM`, `14 ERROR`)**:
  - `smoke_40gb` (9), `p0_40gb` (36), `p0_80gb` (36), `p2_{ddp,fsdp,tp}_40gb` (108 each), `p2_pp_40gb` (117), `p2_{ddp,fsdp,tp}_80gb` (36 each), `p2_pp_80gb` (39), `p3_{1x4,2x2,4x1}_40gb` (30 each), `p4w_n{1,2,4}_{40,80}gb` (4, 3, 3 per HW), `p4s_n{1,2,4}_{40,80}gb` (9, 4, 3 on 40GB; 9, 6, 3 on 80GB), `p5_s{2048,8192,16384}_{40,80}gb` (8 each), `p6_40gb` (28), `h8_40gb` (7).
- **5 Active Auxiliary Directories (`19` rows: `8 OK`, `5 OOM`, `4 ERROR`, `2 TIMEOUT`; plus 3 `comm/*.json` files)**:
  - `collective_tests` (9 rows: `3 OK`, `4 ERROR`, `2 TIMEOUT`, plus `refresh_manifest.json`)
  - `comm` (3 NCCL microbenchmark JSONs: `N1_g4.json`, `N4_g1.json`, `N4_g4.json`)
  - `oom_40gb` (8 rows: `3 OK`, `5 OOM`; `steps=4, warmup=1, global_tokens=-1`)
  - `smoke_nogdr_40gb` (1 `OK` row: `smoke2n_pp`)
  - `smoke_nogdrread_40gb` (1 `OK` row: `smoke2n_pp`)
- **1 Archived Auxiliary Directory**: `smoke_launchpar_40gb` (moved to `results_archive/smoke_launchpar_40gb/`).
- _(Note: During the M2 audit window, concurrent Milestone M1 Slurm probing also created `results/collective_tests_probe/` for live `4x1` DDP workaround testing; `audit_results.py` flags directories outside the canonical/aux registry when present.)_

### 2.2 Safe Orphan Hygiene Executed
All 55 unreferenced run directories and 2 `results_superseded.jsonl` files detected by `analysis/audit_results.py` prior to cleanup were handled without modifying any active `results.jsonl` row:

| Target | Contents | Action Taken | Archive / Manifest Location |
|---|---|---|---|
| `results/p2_ddp_80gb/{p2_fsdp_*,p2_tp_*}` (`52` `spec.json`-only dirs) | Pre-split `p2_80g` `spec.json`-only debris (0 refs in `p2_ddp_80gb/results.jsonl`; 100% present in `p2_fsdp_80gb` / `p2_tp_80gb`) | Verified programmatically & deleted | `results_archive/p2_ddp_80gb_deleted_spec_only.json` |
| `results/p2_ddp_80gb/p2_fsdp_s1024_b1_selective` + `results_superseded.jsonl` | Truncated log/structured_log dir (`10` files) + superseded `52`-row JSONL | Moved | `results_archive/p2_ddp_80gb/` |
| `results/p4s_n2_80gb/p4s_tp_2x4` + `results_superseded.jsonl` | Failed pre-refresh `ERROR` logs + `comm_traces/rank_0..7` (`7.0 MB`) | Moved | `results_archive/p4s_n2_80gb_superseded/` |
| `results/smoke_launchpar_40gb/` | Aborted `NCCL_LAUNCH_MODE=PARALLEL` diagnostic lacking `results.jsonl` (`3.2 MB`) | Moved | `results_archive/smoke_launchpar_40gb/` |

Post-cleanup verification confirmed **0** orphan directories and **0** `results_superseded.jsonl` files across all 39 baseline `results/` subdirectories, with all **915** baseline active `results.jsonl` rows intact.

---

## 3. Reproducible Audit Script (`analysis/audit_results.py`, F5)

Implemented using Python standard library only (`argparse`, `collections`, `datetime`, `gzip`, `json`, `math`, `pathlib`, `re`, `statistics`, `sys`), importing `SWEEPS` from `driver/sweeps.py`.

### 3.1 How to Run
```bash
# Strict mode across canonical dirs (exits 1 if any FAIL finding exists):
python analysis/audit_results.py --verify-traces --json-out /tmp/audit_strict.json

# Strict mode including auxiliary directories (collective_tests, oom_40gb, smoke_nogdr*):
python analysis/audit_results.py --verify-traces --include-aux

# Allowlist mode (downgrades documented pre-remediation anomalies to KNOWN; exits 1 on ANY new regression):
python analysis/audit_results.py --allow-known --verify-traces

# Filter by subdirectory substring:
python analysis/audit_results.py --only p6 --allow-known --verify-traces
```
Exit codes: `0` = zero `FAIL` findings, `1` = one or more active `FAIL` findings, `2` = invalid CLI args or missing `--results-dir`.

### 3.2 All 11 Audit Checks & Observed Status

| Check ID | Severity | Scope | Canonical Strict Result | Strict + Aux Result |
|---|---|---|---|---|
| `CHK_JSONL_SCHEMA` | `CRITICAL` | All `results.jsonl` + `spec.json` | **PASS** (0 parse errors, 0 duplicates, 0 spec mismatches) | **PASS** |
| `CHK_SWEEP_GRID` | `CRITICAL` | 34 canonical dirs vs `SWEEPS` | **FAIL(1)** (`p4s_n2_80gb`: `p4s_tp_2x4` -> `p4s_tp_2x4_r{0,1,2}`) | **FAIL(1)** |
| `CHK_ORPHAN_DIRS` | `MEDIUM/HIGH` | All subdirs (excl. `env`, `comm`) | **0** baseline orphans post-hygiene _(2 on concurrent M1 `collective_tests_probe` dir)_ | **0** baseline orphans |
| `CHK_HW_PURITY` | `CRITICAL` | All `mem_rank*.json` vs `world` & `_40gb`/`_80gb` | **PASS** (0 mixed/wrong-HW canonical runs) | **FAIL(1)** (`smoke_nogdrread_40gb/smoke2n_pp`) |
| `CHK_SW_STACK` | `HIGH` | All rows + `env/torchtitan_commit.txt` | **PASS** (`torch 2.16.0.dev20261028+cu132`, `cuda 13.2`, `nccl 2.32.3`, `tt c1522ec2`) | **PASS** |
| `CHK_TRANSPORT` | `HIGH` | Multi-node `OK` (`nccl_net`, `(GDR_READ, GDR_LEVEL, CROSS_NIC)`) | **FAIL(3)** (`p3_2x2_40gb`, `p6_40gb`, `h8_40gb`) | **FAIL(4)** _(incl. concurrent `collective_tests_probe`)_ |
| `CHK_CUDAGRAPH_FIDELITY` | `CRITICAL` | `bool(spec.cudagraph) == bool(row.cuda_graph)` | **FAIL(32)** (`32` canonical/smoke `OK` rows) | **FAIL(36)** (`+2 smoke_nogdr* +2 collective_tests`) |
| `CHK_UNEXPECTED_FAILURES` | `CRITICAL` | `ERROR`, `TIMEOUT`, `NO_METRICS`, `BAD_NET` | **FAIL(14)** (`12` `p3_4x1_40gb` + `2` `p6_40gb`) | **FAIL(20)** (`+6 collective_tests`) |
| `CHK_REPEAT_CONSISTENCY` | `HIGH` | Canonical repeat groups (status + CV > 3%) | **FAIL(2)** (`p3_tp_2x2_s2048` 10.82%, `s8192` 15.79%) | **FAIL(2)** |
| `CHK_OOM_TELEMETRY` | `HIGH` | All `OOM` rows (`peak_reserved >= 0.7 * eff_cap`) | **PASS** (`94/94` canonical OOMs) | **PASS** (`99/99` all OOMs) |
| `CHK_METRICS_AND_TRACES` | `HIGH` | `n_steady`, `mfu`, `loss_curve`, outliers, 144 traces | **PASS** (`788/788` canonical OK; `144/144` verified traces) | **PASS** |

---

## 4. Detailed Findings & Anomalies

1. **14 Canonical `4x1` `ERROR` Rows (`CHK_UNEXPECTED_FAILURES`, R1 target)**:
   - `p3_4x1_40gb` (12 rows): `p3_{ddp,hsdp}_4x1_s{2048,8192}_r{0,1,2}` (`rc=134` or `143`).
   - `p6_40gb` (2 rows): `p6_ddp_4x1_s{2048,16384}` (`rc=134`).
   - Root cause: `driver/run_sweep.py` multi-node GDR overrides gated on `(tp > 1 or pp > 1)`, omitting `ddp` (`dp_replicate=4`) and `hsdp` (`dp_replicate=2, dp_shard=2`).
2. **36 `cudagraph=False` / `cuda_graph=True` Rows (`CHK_CUDAGRAPH_FIDELITY`, fixed in M2 F6)**:
   - `titan_recipes/bench.py` did not set `TrainingConfig.disable_cuda_graphs = not s.cudagraph`.
   - Impacted rows: **4** explicit `_nocg` ablations (`p6_{ddp,fsdp,tp,pp}_1x4_s2048_nocg`), **30** multi-node PP/hybrid-PP runs with `sweeps.py` auto `cudagraph=False` (`h8_40gb`: 3, `p3_2x2_40gb`: 6, `p3_4x1_40gb`: 6, `p4s_n{2,4}_{40,80}gb`: 4, `p4w_n{2,4}_{40,80}gb`: 4, `p6_40gb`: 4, `smoke_40gb`: 1, `smoke_nogdr_40gb`: 1, `smoke_nogdrread_40gb`: 1), plus **2** `collective_tests` `ERROR` rows (`p3_tp_2x2_s2048__nograph`, `p4s_tp_2x4__nograph`; `p3_ddp_4x1_s2048__nograph` timed out before step-3 graph capture).
3. **3 Mixed-Transport Groups & 2 `CV > 3%` Repeat Groups (`CHK_TRANSPORT`, `CHK_REPEAT_CONSISTENCY`)**:
   - `p3_2x2_40gb` (`tp`, `2x2`): mixes `('0', 'PHB', '1')` (`s2048_r{0,1}`, `s8192_r0`) and `(None, 'LOC', '1')` (`s2048_r2`, `s8192_r{1,2}`), producing the only canonical CVs `> 3%`: **`10.82%`** (`p3_tp_2x2_s2048`) and **`15.79%`** (`p3_tp_2x2_s8192`).
   - `p6_40gb` (`tp`, `2x2`): `p6_tp_2x2_s2048` used `('0', 'PHB', '1')` (`6,712 t/s`) vs `p6_tp_2x2_s16384` `('1', 'LOC', '1')` (`6,020 t/s`).
   - `h8_40gb` (`hybrid`, `tp>1 or pp>1`, `2x4`): `h8_dp2_tp4_pp1` used `('1', 'LOC', '1')` (`8,191 t/s`) vs `('0', 'PHB', '1')` on the other 4 TP/PP hybrid cells (`10,598–12,622 t/s`).
4. **Auxiliary Directory Findings**:
   - `smoke_nogdrread_40gb/smoke2n_pp`: ranks `0..3` ran on `A100-SXM4-40GB` (`39.49 GiB`) while ranks `4..7` ran on `A100-SXM4-80GB` (`79.25 GiB`); `run_sweep.py`'s `sorted(devices)[0]` masked the split as `40GB`.
   - `collective_tests`: `6` historical probe failures (`4 ERROR`, `2 TIMEOUT` out of `9` rows).
   - `oom_40gb`: `8` FSDP binary-search rows (`3 OK`, `5 OOM`, `steps=4, warmup=1, global_tokens=-1`); `s35840` and `s37888` logged `n_steady=4` before OOMing at step 4.
5. **Canonical Grid Override (`CHK_SWEEP_GRID`)**:
   - `p4s_n2_80gb`: `p4s_tp_2x4` was replaced by 3 repeat rows `p4s_tp_2x4_r{0,1,2}` (`rerun_failing.py`), verified hardware-pure (`80GB`).

---

## 5. Corrected `trace_overlap.py` Metrics (F7) & `RESULTS_SUMMARY.md` Corrections (F11)

### 5.1 Corrected `trace_overlap.py` Across All 144 Traces
Fixing `analysis/trace_overlap.py` to filter `cat == "user_annotation"` and deduplicate by `ProfilerStep#` name eliminates the ~5–8x window inflation (`n_steps = 1`, `window_source = correlated_steps(1)` across all **144/144** traces: `96` in `p6_40gb`, `36` in `p2_pp_40gb`, `12` in `p2_pp_80gb`). Selected per-run rank means:

| Run | `window_ms` | `compute_frac` | `non_compute_frac` | `exposed_frac_of_window` | `overlap_ratio` | `idle_frac` |
|---|---|---|---|---|---|---|
| `p6_ddp_1x4_s2048` | 983.4 | **0.9356** | 0.0644 | 0.0453 | 0.5022 | **0.0190** |
| `p6_ddp_2x2_s2048` | 1376.3 | **0.6581** | 0.3419 | 0.3294 | 0.2072 | **0.0125** |
| `p6_fsdp_1x4_s2048` | 956.3 | **0.8948** | 0.1052 | 0.0932 | 0.7292 | **0.0120** |
| `p6_fsdp_2x2_s2048` | 1791.1 | **0.4714** | 0.5286 | 0.5230 | 0.4140 | **0.0055** |
| `p6_fsdp_4x1_s2048` | 3073.0 | **0.2616** | 0.7384 | 0.7320 | 0.2183 | **0.0064** |
| `p6_fsdp_1x4_s16384` | 7801.4 | **0.9826** | 0.0174 | 0.0156 | 0.8143 | **0.0018** |
| `p6_fsdp_2x2_s16384` | 8192.9 | **0.9289** | 0.0711 | 0.0684 | 0.7710 | **0.0027** |
| `p6_fsdp_4x1_s16384` | 10061.8 | **0.7903** | 0.2097 | 0.2083 | 0.7166 | **0.0015** |
| `p6_tp_1x4_s2048` | 1406.6 | **0.7215** | 0.2785 | 0.1865 | 0.0090 | **0.0921** |
| `p6_tp_2x2_s2048` | 2470.4 | **0.4109** | 0.5891 | 0.5361 | 0.0018 | **0.0529** |
| `p6_tp_4x1_s2048` | 4853.7 | **0.2087** | 0.7913 | 0.7643 | 0.0006 | **0.0270** |
| `p6_tp_4x1_s16384` | 39045.9 | **0.2002** | 0.7998 | 0.7964 | 0.0001 | **0.0034** |
| `p2_pp_m4_r{0,1,2}` (40GB mean) | 2960.8 | **0.4816** | **0.5184** | 0.5044 | 0.0119 | 0.0140 |
| `p2_pp_m8_r{0,1,2}` (40GB mean) | 2472.8 | **0.5701** | **0.4299** | 0.4118 | 0.0084 | 0.0180 |
| `p2_pp_m16_r{0,1,2}` (40GB mean) | 2226.6 | **0.6293** | **0.3707** | 0.3517 | 0.0052 | 0.0190 |
| `p6_pp_1x4_s2048` / `s16384` | 1669.8 / 13929.9 | 0.4533 / 0.5352 | 0.5467 / 0.4648 | 0.5214 / 0.4617 | 0.0130 / 0.0127 | 0.0252 / 0.0031 |

_PP Bubble Clarification:_ In PP traces, `ncclDevKernel_SendRecv` spin-wait kernels remain resident on the GPU stream during pipeline bubbles, so kernel-free `idle_frac` (`1 - union(all)/window`) stays `0.003–0.025`, while the newly added **`non_compute_frac = 1 - compute_busy/window`** captures the pipeline bubble + P2P spin-wait + stage imbalance (`0.518 / 0.430 / 0.371` across `m = 4 / 8 / 16`, approaching theoretical `(p-1)/(m+p-1) = 0.429 / 0.273 / 0.158`).

### 5.2 `RESULTS_SUMMARY.md` Inaccuracies Queued for M3 (F11)
1. **Lines 118–119 & 169 (`p2` max CV)**: Claims `max 0.38%`; actual across 127 `p2_*_40gb` configs (excl. `p2_pp_m*`) is **`0.470%`** (`p2_ddp_40gb/p2_ddp_s4096_b1_selective`).
2. **Lines 166–168 (`p2_pp_m*` scaling)**: Quotes `61% / 73% / 81%`; actual against `p0_40gb/base_s4096_b2_selective` (`20,658 t/s/GPU`) is **`53.7% / 64.2% / 71.4%`**.
3. **Line 318 (`p5` FSDP memory narrative)**: States FSDP peaks `~5.6 GiB` regardless of `mem_fraction`; actual `peak_reserved_gib_max_rank` reaches `16.20 GiB` (`s8192`) and `22.98 GiB` (`s16384`), causing 3 genuine allocator-cap OOMs on 40 GB (`s8192 f=0.35`, `s16384 f=0.50/0.35`).
4. **Lines 119 & 362–363 (`p6` vs `p3` s2048)**: Claims `~1%` agreement; intra-node matches within `0.06–0.58%`, but cross-node `p6_ddp_2x2` (`-2.43%`), `p6_fsdp_2x2` (`-2.10%`), and `p6_fsdp_4x1` (`-3.12%`) are 2.1–3.1% slower.
5. **Lines 119–120, 392–402, 456–458 (`CUDA-graph` ablation)**: Claims CUDA graphs are throughput-neutral and `cudagraph=False` fixes nothing; invalidated by the `bench.py` bug (`p6_*_nocg` and `collective_tests/*__nograph` ran with CUDA graphs ON).
6. **Lines 403–408 (`trace_overlap.py` deferred)**: Quoted `0.81–0.86` idle / `0.07–0.18` compute from the unfixed `ProfilerStep#` window bug.
7. **Lines 5–6, 437–447 & auxiliary dirs**: `collective_tests` has 9 rows (omits `p3_tp_4x1_s2048__gdr0_gdrloc` `ERROR rc=1`), and `oom_40gb`, `smoke_nogdr_40gb`, `smoke_nogdrread_40gb` (mixed 40/80GB) are undocumented.

---

## 6. M3 Slurm QoS Re-Run Plan (`0` `regular` QoS Jobs)

All M3 jobs MUST pass **`-A m5421_g`**, explicit **`-C "gpu&hbm40g"`** or **`-C "gpu&hbm80g"`**, max **2 concurrent allocations**, and fit strictly within **`gpu_debug`** (`-q debug`, `<= 30m`, max 8 nodes) and **`gpu_interactive`** (`-q interactive`, `<= 2h`, max 4 nodes):

| Priority | Scope | Nodes & HW | Runs | Est. Wall Time | QoS |
|---|---|---|---|---|---|
| **1 (R1)** | `p3_4x1_40gb` DDP + HSDP (`s2048, s8192`, 3 repeats) | `4N` `hbm40g` | 12 | ~14–20m (`-t 00:45:00`) | `interactive` (or `debug` split) |
| **2 (R1)** | `p6_40gb` `p6_ddp_4x1_s{2048,16384}` | `4N` `hbm40g` | 2 | ~3–7m (`-t 00:15:00`) | `debug` (or bundle w/ Priority 1) |
| **3 (R3 High)** | `p6_*_1x4_s2048_nocg` (post-F6 `bench.py` fix) | `1N` `hbm40g` | 4 | ~6–8m (`-t 00:15:00`) | `debug` (`-N 1 -t 00:15:00`) |
| **4 (R3 Med)** | `smoke_nogdrread_40gb/smoke2n_pp` (clean 40GB) | `2N` `hbm40g` | 1 | ~1.5–2m | `debug` (bundle w/ Priority 5) |
| **5 (R3 Med)** | Transport unification (`gdrloc` on `p3_tp_2x2` x6 + `p6_tp_2x2_s2048` + optional `h8` TP/PP x4) | `2N` `hbm40g` | 7–11 | ~18–25m (`-t 00:45:00`) | `interactive` (`-N 2 -t 00:45:00`) |
| **6–9 (R3 Policy)** | Multi-node PP `cudagraph=False` re-runs (or reconcile `sweeps.py` policy): 40GB `2N` (16 runs, ~35–45m) & `4N` (10 runs, ~28–35m); 80GB `2N` (2 runs, ~3m) & `4N` (2 runs, ~4m) | `2N`/`4N` `hbm40g` & `hbm80g` | 30 | ~35–45m max | `interactive` (40GB) / `debug` (80GB) |

**Total Estimated M3 Compute:** `~2.0–2.8` node-hours for essential R1 + R3 (Priorities 1–5), or `~5.3–7.0` node-hours including all 30 multi-node PP `cudagraph=False` re-runs — **0 `regular` QoS jobs needed**.
