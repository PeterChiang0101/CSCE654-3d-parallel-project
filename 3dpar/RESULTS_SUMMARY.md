# Results Summary

_Generated 2026-11-18 from `results/*/results.jsonl` (post-M1/M2/M3 remediation; supersedes the 2026-11-10 draft). This revision records the fixed `4x1` DDP/HSDP cells, the true `cuda_graph=False` re-runs, the unified multi-node transports, the corrected `trace_overlap.py` metrics, and the final clean `896`-row canonical grid._

_Directory note: every canonical result directory carries a hardware suffix — `_40gb` (A100-SXM4-40GB) or `_80gb` (A100-SXM4-80GB); `results/comm` (microbenchmarks), `results/collective_tests` (historical diagnostics), `results/oom_40gb` (memory-boundary search), `results/smoke_nogdr_40gb`, `results/smoke_nogdrread_40gb`, and `results/verify_4x1_m1` (M1 pre-benchmark verification) are auxiliary directories. Phase-group names (`p2`, `p3`, `p4`, `p5`) remain shorthand for the family of suffixed dirs._

## Status

- **Complete:** all **34 canonical sweeps (`896` rows: `798 OK`, `98 OOM`, `0 ERROR`, `0 TIMEOUT`; `39.66 h`)** — `p0_40gb` (36/36), `p0_80gb` (36/36: 33 OK / 3 OOM), `smoke_40gb` (9/9), `p2_ddp_40gb`/`p2_fsdp_40gb`/`p2_tp_40gb` (36 cfg x 3 repeats), `p2_pp_40gb` (39 cfg: 36 per-seq + `m4/8/16`, all 3 repeats), `p3_1x4_40gb` (10 cfg x 3), `p3_2x2_40gb` (10 cfg x 3), `p3_4x1_40gb` (10 cfg x 3), `p4w_n{1,2,4}_{40gb,80gb}`, `p4s_n{1,2,4}_{40gb,80gb}`, `p5_s{2048,8192,16384}_{40gb,80gb}` (1 repeat each), the strategy-separated `p2_*_80gb` runs (1 repeat each: ddp/fsdp/tp/pp), `p6_40gb` (28/28: 25 OK / 3 OOM) and `h8_40gb` (7/7).
- **Auxiliary:** `collective_tests` (9 rows: 3 OK / 4 ERROR / 2 TIMEOUT, historical probes), `comm` (3 NCCL microbenchmark JSONs), `oom_40gb` (8 rows: 3 OK / 5 OOM), `smoke_nogdr_40gb` (1 OK), `smoke_nogdrread_40gb` (1 OK, pure 40 GB), and `verify_4x1_m1` (4 rows: 3 OK / 1 OOM, M1 pre-benchmark verification). Total `919` rows across `40` subdirectories.
- **Pending:** none.

| Sweep | Rows | OK | OOM | ERROR | Wall (sum of runs) |
|---|---|---|---|---|---|
| p0_40gb baseline | 36 | 26 | 10 | 0 | 2.89 h |
| p0_80gb baseline | 36 | 33 | 3 | 0 | 4.18 h |
| p2_ddp_40gb | 108 | 78 | 30 | 0 | 2.83 h |
| p2_fsdp_40gb | 108 | 99 | 9 | 0 | 3.88 h |
| p2_tp_40gb | 108 | 105 | 3 | 0 | 5.37 h |
| p2_pp_40gb | 117 | 108 | 9 | 0 | 6.86 h |
| p2_ddp_80gb | 36 | 33 | 3 | 0 | 1.30 h |
| p2_fsdp_80gb | 36 | 35 | 1 | 0 | 1.42 h |
| p2_tp_80gb | 36 | 36 | 0 | 0 | 1.90 h |
| p2_pp_80gb | 39 | 38 | 1 | 0 | 2.50 h |
| p3_1x4_40gb | 30 | 27 | 3 | 0 | 0.61 h |
| p3_2x2_40gb | 30 | 27 | 3 | 0 | 0.75 h |
| p3_4x1_40gb | 30 | 27 | 3 | 0 | 1.03 h |
| p4w_n1_80gb | 4 | 4 | 0 | 0 | 0.04 h |
| p4w_n2_80gb | 3 | 3 | 0 | 0 | 0.05 h |
| p4w_n4_80gb | 3 | 3 | 0 | 0 | 0.06 h |
| p4w_n1_40gb | 4 | 4 | 0 | 0 | 0.05 h |
| p4w_n2_40gb | 3 | 3 | 0 | 0 | 0.05 h |
| p4w_n4_40gb | 3 | 3 | 0 | 0 | 0.06 h |
| p4s_n1_80gb | 9 | 9 | 0 | 0 | 0.17 h |
| p4s_n2_80gb | 6 | 6 | 0 | 0 | 0.12 h |
| p4s_n4_80gb | 3 | 3 | 0 | 0 | 0.07 h |
| p4s_n1_40gb | 9 | 9 | 0 | 0 | 0.17 h |
| p4s_n2_40gb | 4 | 4 | 0 | 0 | 0.07 h |
| p4s_n4_40gb | 3 | 3 | 0 | 0 | 0.06 h |
| p5_s2048_80gb | 8 | 7 | 1 | 0 | 0.13 h |
| p5_s8192_80gb | 8 | 7 | 1 | 0 | 0.24 h |
| p5_s16384_80gb | 8 | 6 | 2 | 0 | 0.42 h |
| p5_s2048_40gb | 8 | 5 | 3 | 0 | 0.12 h |
| p5_s8192_40gb | 8 | 4 | 4 | 0 | 0.18 h |
| p5_s16384_40gb | 8 | 2 | 6 | 0 | 0.18 h |
| p6_40gb | 28 | 25 | 3 | 0 | 1.68 h |
| h8_40gb (2x4 hybrid) | 7 | 7 | 0 | 0 | 0.11 h |
| smoke_40gb | 9 | 9 | 0 | 0 | 0.10 h |

**Hardware:** the 40 GB block (**A100-SXM4-40GB, 39.49 GiB**) is complete for every phase — `p0`, `p2`, `p3`, `p4w`, `p4s`, `p5`, `p6`, `h8` and `smoke` — so all phases are directly comparable on 40 GB. The 80 GB block (**A100-SXM4-80GB, 79.25 GiB**) covers `p0`, `p2` and `p4w`/`p4s`/`p5`; there are no 80 GB `p3`/`p6`/`h8` runs. Absolute throughput is ~8-10% higher on 80 GB, so compare within a hardware block or normalize each block against its own single-GPU baseline (`p0_40gb` vs `p0_80gb`). Software fingerprint is unchanged: `torch 2.16.0.dev20261028+cu132`, `cuda 13.2`, `nccl 2.32.3`, `torchtitan c1522ec2`; every multi-node row reports `nccl_net=['AWS Libfabric']` (`cxi` provider, 4 NICs) and `nccl_socket_seen=false`.

## Project phases at a glance

All sweeps use TorchTitan's LLaMA-3.2-1B recipe (1.24 B params, untied lm_head, bf16 compute with fp32 master weights, chunked loss) and hold the global tokens per step fixed within each comparison. 40 GB = A100-SXM4-40GB, 80 GB = A100-SXM4-80GB; never compare absolute throughput across the two blocks.

| Phase | Question | Setup | Rows (OK/OOM/ERR) | Headline |
|---|---|---|---|---|
| `smoke` | Is the fabric really Slingshot/OFI? | 2 nodes | 9/0/0 | `AWS Libfabric` and `nccl_socket_seen=false` on every multi-node row |
| `comm` | What does the fabric cost by topology? | N1_g4, N4_g1, N4_g4 | 3 topologies | all-reduce busbw 218 / 18.5 / 70.3 GB/s; alpha ~49-60 us (p2p ~76-88 us) |
| `p0` | Single-GPU ceiling | 1 GPU, s1024-32768, mbs/remat grid | 40 GB 26/10/0; 80 GB 33/3/0 | best 21,835 (40 GB) / 24,475 (80 GB) t/s; 80 GB extends selective remat to s32768 |
| `p2` | Intra-node 4-GPU scaling | 1 node x 4, ddp/fsdp/tp/pp | 40 GB 390/51/0; 80 GB 142/5/0 | FSDP 94-98% retention, DDP 89-96%, TP 59-84%, PP 54-57% (bubble) |
| `p3` | Placement at fixed world = 4 | 1x4 / 2x2 / 4x1, 40 GB | 81/9/0 | PP placement-insensitive; 4x1 DDP/HSDP now pass via `rdvz_xnic2`; TP unified on `gdrloc` |
| `p4w` | Weak scaling | 4/8/16 GPUs, 80 GB | 10/0/0 | FSDP 100.8/90.4/88.1%; DDP 92.9/82.8/80.7%; PP 55.7/42.1/29.4% |
| `p4s` | Strong scaling (fixed 65,536 tok/step) | 1-16 GPUs, 80 GB | 18/0/0 | FSDP 94.4% at 4 and 72.8% at 16 GPUs, best from 4 GPUs up; TP 28.8% at 2x4 |
| `p5` | Allocator-cap sensitivity | 4 GPUs, f = 0.5/0.35, 80 GB | 20/4/0 | sharded FSDP/TP are cap-insensitive; DDP is the cap-sensitive one |
| `p6` | Profiling + long context + CUDA graphs | world-4 placements, s2048/s16384, 40 GB | 25/3/0 | matches p3 s2048 within 0.48% intra-node; 4x1 DDP 25.0% MFU at s2048, OOM at s16384; true `_nocg` hurts TP -53.9% |
| `h8` | Hybrid DP x TP x PP | 2 nodes x 4, s4096, 40 GB | 7/0/0 | HSDP r2/s4 18,863 t/s best; FSDP s8 17,976; TP x PP grids 33-57% slower |

### Cross-phase conclusions

1. **FSDP is the safest default.** It is the fastest intra-node strategy at every sequence length (DDP is 2-6% behind), scales best weak (88% at 16 GPUs) and strong (73% at 16 GPUs), and is the only strategy above 60% at 16 GPUs on a fixed batch (`p4s`).
2. **DDP's penalty is the node boundary.** It retains 96-97% intra-node but 81-83% at 2 nodes and 60% at 16 GPUs, because its full-gradient all-reduce crosses Slingshot at every step. At 4x1 it now runs with `rdvz_xnic2` (`9,697 t/s/GPU` at `s2048`, 58% of 1x4) but OOMs at `s8192` on 40 GB, mirroring the shard-free replication limit.
3. **TP is fabric-bound, not compute-bound.** Intra-node it is 59-84% (worst at short seq, best at long seq), but only 23-48% of 1x4 across nodes; it needs a GDR workaround to run at all and should stay inside a node.
4. **PP is bubble-bound.** Throughput tracks `m/(m+p-1)` and placement barely matters (98-100% at 2x2/4x1) because cross-node p2p is largely overlapped. Larger `m` helps (53.7 -> 64.2 -> 71.4% at m = 4/8/16) but cannot close the bubble.
5. **HSDP is the best cross-node all-reduce.** It keeps 85% (s2048) / 97% (s8192) at p3 2x2 and wins the h8 grid at 18,863 t/s (r2/s4); cross-node replication is cheaper than cross-node sharding here. At 4x1 it reaches 6,141 (s2048) / 16,015 (s8192).
6. **Long context moves the crossover.** Fixed collective costs amortize, so cross-node FSDP recovers from 31% to 80% of 1x4 (4x1) and 54% to 91% (2x2) between s2048 and s16384. Short sequences are where topology hurts most.
7. **Hardware block matters.** 80 GB is ~10% faster at the best cells and moves the OOM frontier (selective remat survives to s32768); normalize 40 GB runs against `p0_40gb` and 80 GB runs against `p0_80gb`, never across blocks.
8. **The measurements are stable.** `p2` repeats have median CV **0.063%** (max **0.470%**, `p2_ddp_s4096_b1_selective`); the profiled `p6` runs reproduce `p3` `s2048` within `0.01-0.48%` on intra-node/TP/PP but are `2.0-3.1%` slower on cross-node DDP/FSDP. CUDA graphs are **not** throughput-neutral for TP: with true `cuda_graph=False`, `p6_tp_1x4_s2048_nocg` drops **-53.91%** (`11,788 -> 5,433`), while DDP/FSDP/PP change `-0.58% / -1.64% / -0.72%`.

## p0 single-GPU baseline (tokens/s/GPU, MFU)

**40 GB (`results/p0_40gb`, 26 OK / 10 OOM):**

- Best: s2048 b4 selective = **21,835 t/s, 57.5%**; s4096 b2 selective = 20,658, 59.8%; s8192 b1 selective = 18,746, 63.9%.
- Selective remat OOMs at s16384/s32768; only **full** remat survives: 13.5-14.2k (s16384) and ~10.0-10.2k (s32768).
- OOM is genuine 40 GB exhaustion (e.g. s32768 b4 selective peaks at 38 GiB of 39.49 GiB).

**80 GB (`results/p0_80gb`, 33 OK / 3 OOM; A100-SXM4-80GB):**

- Every cell that fits is faster than its 40 GB counterpart, and **selective remat now survives to s32768 b1** (13,203 t/s, 85.9% MFU — the highest MFU in either baseline).
- Best: s4096 b4 selective = **24,475 t/s, 70.8%**; s8192 b4 selective = 22,727, 77.5%; s2048 b4 selective = 23,963, 63.1%; s16384 b2 selective = 18,347, 81.5%.
- Only three cells OOM (`s16384_b4_sel`, `s32768_b2/b4_sel`), each at ~77.6 GiB of 79.25 GiB; full remat still fits them (15,015 / 10,632 / 10,746 t/s). The 80 GB sweep is the same-hardware reference for `p2_*_80gb` scaling.

## p2 intra-node scaling (4 GPUs, 40 GB)

Median per-GPU throughput retention vs the single-GPU baseline (= scaling efficiency; 100% = linear). For PP the 4 GPUs are 4 pipeline stages (`m = pp`), so the bubble alone caps it at `m/(m+pp-1) = 57.1%`.

| seq | ddp | fsdp | tp | pp |
|---|---|---|---|---|
| 1024 | 89.0% | 93.9% | 58.5% | 54.2% |
| 2048 | 91.9% | 95.7% | 64.3% | 54.5% |
| 4096 | 93.9% | 96.2% | 68.4% | 54.4% |
| 8192 | 94.9% | 96.3% | 72.6% | 54.5% |
| 16384 | 95.9% | 97.4% | 79.0% | 56.0% |
| 32768 | 96.1% | 97.6% | 83.7% | 56.7% |

- **FSDP is fastest at every sequence length**; DDP is 2-6% behind; TP is 16-42% behind (worst at short seq); PP is bubble-bound (54-57%).
- OOM frontier: ddp = 10 configs (same as p0); fsdp = 3 (`s16384_b4_sel`, `s32768_b2/b4_sel`); tp = 1 (`s32768_b4_sel`); pp = the same 3 configs as FSDP.
- PP bubble sweep at s4096 (b2, profiling on, `p2_pp_m*`): m=4 11,086, m=8 13,270, m=16 14,744 t/s/GPU — i.e. **53.7 / 64.2 / 71.4%** of the s4096 b2 single-GPU baseline (`20,658`). Larger m pays off as predicted but does not fully close the bubble.
- Repeats are extremely stable: median CV **0.063%**, max **0.470%** (`p2_ddp_s4096_b1_selective`). Three repeats is conservative; one would nearly cut p2 wall time by 3x.
- **80 GB counterpart (normalized against the new `p0_80gb` baseline):** `p2_*_80gb` is split per strategy (`results/p2_ddp_80gb` = ddp, plus `results/p2_fsdp_80gb`/`results/p2_tp_80gb`/`results/p2_pp_80gb`; 1 repeat each). Scaling efficiency has the same shape as 40 GB and is slightly higher at long seq: ddp 88.6 / 92.1 / 94.8 / 96.7 / 97.7 / 97.7%, fsdp 91.1 / 93.7 / 95.2 / 96.1 / 97.7 / 98.1%, tp 55.6 / 60.9 / 66.7 / 72.6 / 77.6 / 83.6%, pp 54.1 / 54.0 / 53.8 / 54.0 / 55.7 / 56.5% (s1024 -> s32768). Only the expected high-memory cells OOM: ddp 3 (`s16384_b4_sel`, `s32768_b2/b4_sel`), fsdp 1, pp 1, tp 0 (all `s32768_b4_sel`).
- **Hardware is uniform:** all 117 rows in `p2_pp_40gb` are now 40 GB (the three s32768 `_r2` rows that had landed on 80 GB nodes were rerun, job 61099193).

## p3 topology (same world size = 4, mbs = 2, median of 3 repeats)

Per-GPU tokens/s. `OOM` = all repeats OOM; all cells now complete with `0 ERROR`.

| placement | seq | ddp | fsdp | hsdp | tp | pp |
|---|---|---|---|---|---|---|
| 1x4 (NVLink) | 2048 | 16,745 | 17,338 | 15,657 | 11,810 | 9,807 |
| 1x4 (NVLink) | 8192 | OOM | 19,511 | 19,021 | 15,161 | 10,717 |
| 2x2 (2 nodes) | 2048 | 12,486 | 9,354 | 13,305 | 5,618 | 9,761 |
| 2x2 (2 nodes) | 8192 | OOM | 17,712 | 18,399 | 6,337 | 10,715 |
| 4x1 (4 nodes) | 2048 | 9,697 | 5,445 | 6,141 | 3,392 | 9,600 |
| 4x1 (4 nodes) | 8192 | OOM | 15,667 | 16,015 | 3,512 | 10,488 |

- **4x1 DDP/HSDP now pass.** The M1 `rdvz_xnic2` workaround (`FI_CXI_RDZV_{THRESHOLD,EAGER_SIZE,GET_MIN}=0`, `NCCL_CROSS_NIC=2`, `NCCL_NET_GDR_LEVEL=PHB` GDRDMA preserved) resolves the pre-M3 watchdog timeouts. `p3_ddp_4x1_s2048` reaches **9,697** (57.9% of 1x4, the fastest 4x1 strategy at this shape), `p3_hsdp_4x1_s2048` 6,141, `p3_hsdp_4x1_s8192` **16,015** (84.2%); `p3_ddp_4x1_s8192` is a genuine 40 GB CUDA OOM (`32.34 / 37.69 GiB`), matching 1x4 and 2x2.
- **PP is placement-insensitive:** 2x2 and 4x1 retain 100% / 98-100% of the 1x4 result at both seq lengths. It is bubble-bound and the cross-node p2p is largely overlapped, so Slingshot adds almost nothing visible.
- **FSDP is the most placement-sensitive at short seq:** 2x2 s2048 = 54% of 1x4, 4x1 s2048 = 31%; at s8192 it recovers to 91% / 80%. Cross-node FSDP at small per-GPU work pays a large fixed collective cost.
- **HSDP is the best inter-node all-reduce strategy:** 85% at 2x2 s2048 and 97% at 2x2 s8192; at 4x1 it retains 39% (s2048) / 84% (s8192). DDP retains 75% at 2x2 s2048 and 57.9% at 4x1.
- **Cross-node TP is unified on `gdrloc` and is not viable:** 2x2 `p3_tp_2x2` uses `('0', 'LOC', '1')` for all three repeats, with CV **0.254%** (s2048, `5,618`) and **0.232%** (s8192, `6,337`); 4x1 stays at 3,392 / 3,512. Retention is 48% / 42% at 2x2 and 29% / 23% at 4x1.
- OOM behaves consistently: DDP at s8192 OOMs at 1x4, 2x2, and 4x1 (no sharding); FSDP/HSDP/TP/PP fit.

## p4w weak scaling (s4096, mbs=2, 1 repeat)

Per-GPU tokens/s; percentages are retention vs the same-hardware 1-GPU `p4w_single_n0` (40 GB: 19,352; 80 GB: 21,115). Per-GPU work is held constant, so 100% = perfect weak scaling.

**80 GB** (`p4w_n{1,2,4}_80gb`):

| strategy | 1 GPU | 4 GPU (n1, 1 node) | 8 GPU (n2, 2 nodes) | 16 GPU (n4, 4 nodes) |
|---|---|---|---|---|
| ddp | 21,115 | 19,609 (92.9%) | 17,491 (82.8%) | 17,045 (80.7%) |
| fsdp | - | 21,283 (100.8%) | 19,091 (90.4%) | 18,612 (88.1%) |
| pp | - | 11,770 (55.7%) | 8,888 (42.1%) | 6,200 (29.4%) |

**40 GB** (`p4w_n{1,2,4}_40gb`):

| strategy | 1 GPU | 4 GPU (n1, 1 node) | 8 GPU (n2, 2 nodes) | 16 GPU (n4, 4 nodes) |
|---|---|---|---|---|
| ddp | 19,352 | 18,009 (93.1%) | 16,120 (83.3%) | 15,702 (81.1%) |
| fsdp | - | 19,732 (102.0%) | 17,889 (92.4%) | 17,312 (89.5%) |
| pp | - | 11,026 (57.0%) | 8,278 (42.8%) | 5,805 (30.0%) |

- **Weak-scaling retention is hardware-insensitive:** the 40 GB and 80 GB percentages agree within ~1 point at every scale (n4: ddp 81.1 vs 80.7%, fsdp 89.5 vs 88.1%, pp 30.0 vs 29.4%); only absolute t/s are ~8% lower on 40 GB.
- FSDP n1 is essentially at parity on both node types (102.0% / 100.8%, within run-to-run noise); treat it as "no loss".
- PP n1 is near the pp=4 bubble ceiling (57.1%); n2 uses pp=8 (bubble 46.7%), so the drop to ~42% is bubble plus exposed cross-node p2p. At n4 (pp=16, bubble 30.8%) the ~30% result is essentially all bubble.
- The earlier `p4w_n4_40gb` accounting quoted 74.4/82.0/27.7% because it used the 80 GB single-GPU denominator; normalized against the same-hardware `p4w_single_n0_40gb` it is 81.1/89.5/30.0%.

## p4s strong scaling (fixed global batch = 65,536 tokens/step, s4096, mbs=1)

Per-GPU tokens/s; percentages are retention vs the same-hardware 1-GPU `p4s_ddp_1x1` (40 GB: 17,257; 80 GB: 18,892), i.e. strong-scaling efficiency (100% = no per-GPU slowdown as world grows at fixed global batch).

**80 GB** (`p4s_n{1,2,4}_80gb`):

| world / placement | ddp | fsdp | tp | pp |
|---|---|---|---|---|
| 1x1 (1 GPU) | 18,892 (100%) | - | - | - |
| 1x2 (1 node) | 17,322 (91.7%) | 16,719 (88.5%) | 14,322 (75.8%) | 12,982 (68.7%) |
| 1x4 (1 node) | 17,459 (92.4%) | 17,831 (94.4%) | 11,802 (62.5%) | 10,176 (53.9%) |
| 2x4 (2 nodes) | 14,153 (74.9%) | 14,653 (77.6%) | 5,446 (28.8%) | 7,450 (39.4%) |
| 4x4 (4 nodes) | 11,291 (59.8%) | 13,744 (72.8%) | - | 5,017 (26.6%) |

- **FSDP scales best:** 94.4% intra-node at 4 GPUs and 72.8% at 16 GPUs across 4 nodes — the only strategy that stays useful at 16 GPUs on this fixed batch.
- **DDP loses more than FSDP once it leaves one node** (92.4% -> 74.9% -> 59.8%) because its full-gradient all-reduce must cross Slingshot at every scale; FSDP's sharded collectives degrade more gently.
- **TP collapses under strong scaling** (75.8% at 2, 62.5% at 4, 28.8% at 2x4): the 2x4 point only runs with `NCCL_NET_GDR_READ=0`/`gdrloc`, and the host-side read path costs roughly half the throughput. Cross-node TP is not competitive on this fabric.
- **PP is bubble-bound**: 68.7% at pp=2, 53.9% at pp=4, 39.4% at pp=8, 26.6% at pp=16, i.e. at or near the `m=pp` bubble ceilings (66.7 / 57.1 / 46.7 / 30.8%); the small gap to the ceiling is the exposed p2p.

**40 GB** (`p4s_n{1,2,4}_40gb`):

| world / placement | ddp | fsdp | tp | pp |
|---|---|---|---|---|
| 1x1 (1 GPU) | 17,257 (100%) | - | - | - |
| 1x2 (1 node) | 15,938 (92.4%) | 15,586 (90.3%) | 13,433 (77.8%) | 11,957 (69.3%) |
| 1x4 (1 node) | 15,969 (92.5%) | 16,477 (95.5%) | 11,270 (65.3%) | 9,403 (54.5%) |
| 2x4 (2 nodes) | 12,962 (75.1%) | 13,483 (78.1%) | 5,239 (30.4%) | 6,807 (39.4%) |
| 4x4 (4 nodes) | 11,107 (64.4%) | 13,365 (77.4%) | - | 4,555 (26.4%) |

- **Same ordering as 80 GB:** FSDP is the only strategy above ~72% at 16 GPUs; DDP degrades across nodes (92.5% -> 75.1% -> 64.4%); TP collapses at 2x4 (30.4%); PP tracks the `m=pp` bubble ceilings.
- Retention is within a few points of the 80 GB series at every placement, while absolute t/s are ~8-9% lower on 40 GB. The n1/n4 40 GB runs were rerun so this is a uniform same-hardware series.

## p5 memory-fraction ablation (4 GPUs, s2048/s8192/s16384 on 40 GB and 80 GB)

`mem_fraction` caps the caching allocator only. On 40 GB, f0.5 ~= 20 GB and f0.35 ~= 13.8 GB; on 80 GB, f0.5 ~= 40 GB and f0.35 ~= 27.7 GB. `OOM` = the allocator cap was hit.

**80 GB** (`p5_s{2048,8192,16384}_80gb`):

| seq (hardware) | strategy | f=0.50 t/s/GPU | f=0.35 t/s/GPU |
|---|---|---|---|
| 2048 (80 GB) | ddp | 13,745 | OOM |
| 2048 (80 GB) | fsdp | 13,710 | 13,707 |
| 2048 (80 GB) | tp | 8,567 | 8,553 |
| 2048 (80 GB) | pp | 8,147 | 8,148 |
| 8192 (80 GB) | ddp | 19,369 | OOM |
| 8192 (80 GB) | fsdp | 19,310 | 19,300 |
| 8192 (80 GB) | tp | 13,922 | 13,924 |
| 8192 (80 GB) | pp | 10,825 | 10,831 |
| 16384 (80 GB) | ddp | OOM | OOM |
| 16384 (80 GB) | fsdp | 17,215 | 17,211 |
| 16384 (80 GB) | tp | 13,558 | 13,553 |
| 16384 (80 GB) | pp | 9,610 | 9,611 |

- **Sharding (FSDP/TP) is insensitive to the cap.** `peak_alloc_gib_max_rank` is flat at ~5.6 GiB for FSDP/TP (and ~7.6 GiB for PP), so throughput is unchanged (within 0.1%, e.g. s16384 FSDP 17,215 vs 17,211).
- **Reserved memory, however, grows with sequence length under CUDA-graph private pools.** `peak_reserved_gib_max_rank` for FSDP climbs **`11.39 -> 16.20 -> 22.98 GiB`** across s2048 -> s8192 -> s16384; PP reaches `14.25 / 17.37 / 23.44 GiB`; TP stays lowest (`7.28 / 9.32 / 12.19 GiB`). This is the correct explanation for the 40 GB allocator-cap OOMs below.
- **Replication (DDP) is the cap-sensitive one:** at s2048/s8192 it needs ~22-27 GiB and OOMs at the smaller (f0.35) cap, while its throughput when it fits is unchanged. At s16384 it OOMs at both caps even on 80 GB: peak alloc 37.5 GiB at f0.5 and 27.5 GiB at f0.35, i.e. the cap (not the device) is the limit; it needs >39.6 GiB.
- **At s16384 on 80 GB, FSDP/TP/PP all fit and are flat**; on 40 GB at the same sequence length only TP fits. PP fits at both caps at every sequence length on 80 GB.

**40 GB** (`p5_s{2048,8192,16384}_40gb`):

| seq (hardware) | strategy | f=0.50 t/s/GPU | f=0.35 t/s/GPU |
|---|---|---|---|
| 2048 (40 GB) | ddp | OOM | OOM |
| 2048 (40 GB) | fsdp | 12,695 | 12,691 |
| 2048 (40 GB) | tp | 8,067 | 8,071 |
| 2048 (40 GB) | pp | 7,354 | OOM |
| 8192 (40 GB) | ddp | OOM | OOM |
| 8192 (40 GB) | fsdp | 18,052 | OOM |
| 8192 (40 GB) | tp | 13,398 | 13,398 |
| 8192 (40 GB) | pp | 10,104 | OOM |
| 16384 (40 GB) | ddp | OOM | OOM |
| 16384 (40 GB) | fsdp | OOM | OOM |
| 16384 (40 GB) | tp | 12,973 | 12,961 |
| 16384 (40 GB) | pp | OOM | OOM |

- **The lower absolute cap moves the OOM frontier:** on 40 GB, DDP never fits; FSDP fits at s2048 (both caps) and s8192 (f0.5 only); PP fits only at f0.5 for s2048/s8192; at s16384 only TP fits. The three genuine FSDP allocator-cap OOMs are `p5_fsdp_f0.35_s8192` (`alloc 13.67 / res 13.83 GiB`), `p5_fsdp_f0.5_s16384` (`19.37 / 19.70 GiB`), and `p5_fsdp_f0.35_s16384` (`13.51 / 13.81 GiB`).
- **Where they fit, throughput is ~4-7% below the 80 GB block** (s2048 FSDP 12,695 vs 13,710; s8192 TP 13,398 vs 13,922), while the cap-insensitivity of FSDP/TP is reproduced on both node types.

**Both blocks are now complete** (`p5_s{2048,8192,16384}_{40gb,80gb}`), so the memory-cap ablation can be compared within either hardware type.

## p6 profiling: topology + long context (40 GB, mbs=2, 1 repeat)

30 steps with the profiler window at step 20. The s2048 columns reproduce the p3 s2048 medians within **0.01-0.48%** intra-node and TP/PP (e.g. 1x4 FSDP 17,364 vs 17,338; 4x1 TP 3,388 vs 3,392), so the profiled step does not perturb steady-state throughput. Cross-node DDP/FSDP are `2.0-3.1%` slower (`p6_ddp_2x2` `-2.43%`, `p6_fsdp_2x2` `-2.10%`, `p6_ddp_4x1` `-2.01%`, `p6_fsdp_4x1` `-3.12%`).

| placement | seq | ddp | fsdp | tp | pp |
|---|---|---|---|---|---|
| 1x4 (NVLink) | 2048 | 16,755 | 17,364 | 11,788 | 9,854 |
| 1x4 (NVLink) | 16384 | OOM | 16,818 | 13,843 | 9,419 |
| 2x2 (2 nodes) | 2048 | 12,183 | 9,158 | 5,607 | 9,760 |
| 2x2 (2 nodes) | 16384 | OOM | 16,004 | 6,020 | 9,410 |
| 4x1 (4 nodes) | 2048 | 9,502 | 5,275 | 3,388 | 9,595 |
| 4x1 (4 nodes) | 16384 | OOM | 13,017 | 3,363 | 9,220 |

`ddp` OOMs at s16384 in every placement because it does not shard (22.3 GiB at s2048, 37.6-38.1 GiB at s16384 of 39.49 GiB). The `4x1` DDP cells previously `ERROR` and now run via `rdvz_xnic2` (`9,502` at s2048).

- **Long context removes most of the cross-node FSDP penalty:** 2x2 retains 53% of 1x4 at s2048 but 95% at s16384; 4x1 is 31% at s2048 but 80% at s16384. Fixed collective cost is amortized by larger per-GPU work, matching p3's s2048 -> s8192 trend.
- **TP stays fabric-bound:** 4x1 is 29% (s2048) / 24% (s16384) of 1x4; 2x2 is 48% at s2048 and 43% at s16384 (both `gdrloc`). It is not competitive for cross-node use.
- **PP is placement-insensitive at both sequence lengths** (98-100%), and its s16384 value (9.2-9.4k) is close to s2048 (9.6-9.9k).
- **Memory narrative:** `peak_alloc_gib_max_rank` is flat by strategy (`~5.6 GiB` FSDP/TP, `~7.6 GiB` PP), but `peak_reserved_gib_max_rank` grows `13.0 -> 37.2 GiB`; only DDP's *allocated* memory grows with sequence length. With `cuda_graph=False`, allocated memory itself rises (`11.21 GiB` FSDP `s2048`; `13.43 -> 35.46 GiB` PP).

### CUDA-graph ablation (`_nocg`, 1x4, s2048, true `cuda_graph=False`)

| strategy | with CUDA graph | `cudagraph=False` | delta |
|---|---|---|---|
| ddp | 16,755 | 16,657 | **-0.58%** |
| fsdp | 17,364 | 17,079 | **-1.64%** |
| tp | 11,788 | **5,433** | **-53.91%** |
| pp | 9,854 | 9,783 | **-0.72%** |

**TP uniquely depends on CUDA graphs** at this shape: disabling them more than halves TP throughput and raises trace `idle_frac` from `0.0921` to `0.2077`. DDP/FSDP/PP are roughly neutral. The previous "throughput-neutral" conclusion was an artifact of `bench.py` not actually disabling graphs.

### Corrected `trace_overlap.py` (148 traces, `n_steps = 1`)

All `148` traces (`100` in `p6_40gb`, `36` in `p2_pp_40gb`, `12` in `p2_pp_80gb`) now report `n_steps = 1` after filtering `cat == "user_annotation"` and deduplicating by `ProfilerStep#` name. Selected rank means:

| Run | `compute_frac` | `non_compute_frac` | `exposed_frac_of_window` | `overlap_ratio` | `idle_frac` |
|---|---:|---:|---:|---:|---:|
| `p6_ddp_1x4_s2048` | 0.9356 | 0.0644 | 0.0453 | 0.5022 | 0.0190 |
| `p6_ddp_4x1_s2048` | 0.4932 | 0.5068 | 0.4958 | 0.1151 | 0.0110 |
| `p6_fsdp_1x4_s2048` | 0.8948 | 0.1052 | 0.0932 | 0.7292 | 0.0120 |
| `p6_fsdp_4x1_s2048` | 0.2616 | 0.7384 | 0.7320 | 0.2183 | 0.0064 |
| `p6_tp_1x4_s2048` | 0.7215 | 0.2785 | 0.1865 | 0.0090 | 0.0921 |
| `p6_tp_1x4_s2048_nocg` | 0.2441 | 0.7559 | 0.5482 | 0.0006 | **0.2077** |
| `p6_tp_2x2_s2048` | 0.3437 | 0.6563 | 0.6125 | 0.0014 | 0.0439 |
| `p6_pp_2x2_s2048` | 0.4324 | 0.5676 | 0.5237 | 0.0020 | 0.0439 |
| `p2_pp_m4` (40GB mean) | 0.4816 | 0.5184 | 0.5044 | 0.0119 | 0.0140 |
| `p2_pp_m8` (40GB mean) | 0.5701 | 0.4299 | 0.4118 | 0.0084 | 0.0180 |
| `p2_pp_m16` (40GB mean) | 0.6293 | 0.3707 | 0.3517 | 0.0052 | 0.0190 |

In PP traces, `ncclDevKernel_SendRecv` spin-wait kernels remain resident during pipeline bubbles, so kernel-free `idle_frac` stays `0.003-0.025`; `non_compute_frac = 1 - compute_busy/window` captures the bubble + p2p spin-wait + stage imbalance (`0.518 / 0.430 / 0.371` for `m = 4 / 8 / 16`).

## h8 hybrid 3D grid (2 nodes x 4 GPUs, s4096, 131,072 tokens/step, 1 repeat)

| grid (dp_shard x tp x pp) | t/s/GPU | MFU | peak alloc / reserved GiB |
|---|---|---|---|
| 2x2x2 | 11,558 | 33.44% | 9.22 / 10.09 |
| 1x4x2 | 11,190 | 32.37% | 6.52 / 6.91 |
| 4x2x1 | 10,895 | 31.52% | 2.79 / 9.27 |
| 1x2x4 | 10,272 | 29.71% | 9.52 / 10.21 |
| 2x4x1 | 8,333 | 24.11% | 2.80 / 6.75 |
| FSDP shard=8 | 17,976 | 52.00% | 2.79 / 13.05 |
| HSDP replicate=2 / shard=4 | 18,863 | 54.57% | 5.58 / 16.23 |

- **HSDP wins:** replicate=2 across the nodes and shard=4 within each node reaches 18,863 t/s/GPU (54.6% MFU), ahead of pure FSDP shard=8 (17,976) — the same advantage HSDP showed at p3 2x2. Cross-node replication is cheaper than cross-node sharding here.
- **The TP x PP grids are 33-57% slower** (8.3-11.6k): TP plus the PP bubble. The best of them is `2x2x2` (11,558); all five TP/PP grids now share `('0', 'LOC', '1')` and true `cuda_graph=False` where `pp > 1`. `fsdp_s8` and `hsdp_r2_s4` remain on `PHB`.
- **`h8_dp2_tp4_pp1` now passes on the unified `gdrloc` transport** (8,333 t/s/GPU, 24.11% MFU) rather than as a one-off fallback, so it is comparable with its neighbors.
- All rows are 40 GB at a fixed global batch; do not compare absolute values with the 80 GB `p4s` 2x4 point (65,536 tokens/step, mbs=1).

## Collective workaround tests & auxiliary sweeps

The historical `results/collective_tests/` probes remain as `9` documented rows (`3 OK`, `4 ERROR`, `2 TIMEOUT`, job `60990968`), including `p3_tp_4x1_s2048__gdr0_gdrloc` (`ERROR rc=1`) and the pre-M2 `__nograph` rows (which ran with `cuda_graph=True` before the `bench.py` fix). The M1 `4x1` diagnostic probes are archived under `results_archive/collective_tests_probe/` (job `61503752`): `crossnic0` (`2/2 TIMEOUT`), `rdvz` (`2/2 OK`), `rdvz_xnic2` (`6/6 OK`), and `gdrloc` (`6/6 OK`, ~32% slower).

M1 pre-benchmark verification lives in `results/verify_4x1_m1/` (job `61505399`, `debug`, `-C "gpu&hbm40g"`): `p3_ddp_4x1_s2048` `9,481` (24.98% MFU), `p3_ddp_4x1_s8192` `OOM` (`32.34 / 37.69 GiB`), `p3_hsdp_4x1_s2048` `6,186` (16.30%), `p3_hsdp_4x1_s8192` `15,922` (54.28%). The M3 benchmarks then re-ran the canonical cells (job `61516129`).

Other auxiliary evidence:

- `results/comm/*.json`: `N1_g4` all-reduce `218.25 GB/s`; `N4_g1` `18.52 GB/s`; `N4_g4` `70.27 GB/s` (1 KB latency ~50-60 us).
- `results/oom_40gb/` (`8` rows: `3 OK`, `5 OOM`, `steps=4, warmup=1, global_tokens=-1`): FSDP fits through `s34816` (`10,892 t/s`), OOMs from `s35840`, with `n_steady=4` logged on `s35840`/`s37888`.
- `results/smoke_nogdr_40gb/smoke2n_pp` re-run `7,007 t/s/GPU` on `('0','LOC','1')`, true `cuda_graph=False`.
- `results/smoke_nogdrread_40gb/smoke2n_pp` re-run `6,974 t/s/GPU` (`18.37%` MFU) on pure 40 GB, replacing the pre-M3 mixed 40 GB/80 GB row (`7,555`).

## Issues

1. **Multi-node PP is fully green.** The unified transport settings in `driver/run_sweep.py` make every multi-node PP cell pass (`smoke2n_pp`, `p3_pp_2x2`, `p3_pp_4x1`, `p4w_pp_n2`, `p4s_pp_*`, `p6_pp_*`), with `cudagraph=False` honored where required.
2. **Cross-node TP and 4x1 DDP/HSDP are resolved.** TP uses `gdrloc` uniformly (`p3_tp_2x2` CV `0.254%/0.232%`, `p6_tp_2x2` unified). The `4x1` DDP/HSDP watchdog was a transport-probe defect, not a node fault: `rdvz_xnic2` preserves `PHB` GDRDMA and is now the default multi-node `dp_replicate > 1` workaround. `p3_ddp_4x1_s8192` and the two `p6` DDP `s16384` cells are genuine 40 GB OOMs.
3. **Hardware parity for the 40 GB comparison is complete.** The 40 GB block covers every phase (`p0_40gb`, `p2_*_40gb`, `p3_*_40gb`, `p4w_n{1,2,4}_40gb`, `p4s_n{1,2,4}_40gb`, `p5_s{2048,8192,16384}_40gb`, `p6_40gb`, `h8_40gb`, `smoke_40gb`). The 80 GB block covers `p0_80gb`, `p2_*_80gb` and `p4w`/`p4s`/`p5`. Do not compare absolute throughput across blocks; each block has its own single-GPU baseline.
4. **`p6`/`h8` gap-fill reruns are done.** `p6_fsdp_4x1_s16384` (13,017), `p6_tp_2x2_s16384` (6,020), `p6_ddp_4x1_s2048` (9,502), and `h8_dp2_tp4_pp1` (8,333) are present on unified transports.
5. **CUDA-graph fidelity is fixed.** `titan_recipes/bench.py` now wires `disable_cuda_graphs`, so `cudagraph=False` is real. The `p6_*_nocg` ablations and all multi-node PP cells verify `cuda_graph=False`.
6. **Zero canonical failures remain.** `0 ERROR`, `0 TIMEOUT`; `98 OOM` rows are all genuine allocator/device-capacity exhaustion with valid telemetry. The only `ERROR`/`TIMEOUT` rows in the tree are the historical `collective_tests` diagnostics.

## Next steps

1. **Cross-node TP refresh — done.** All `p3_tp_2x2`/`p3_tp_4x1`/`p4s_tp_2x4`/`p6_tp_2x2` cells are uniform `gdrloc`; single-mode medians are `p3_tp_2x2` 5,618 / 6,337, `p3_tp_4x1` 3,392 / 3,512, `p4s_tp_2x4` 5,446, `p6_tp_2x2` 5,607 / 6,020.
2. **DDP/HSDP 4x1 — done.** Root cause identified (`driver/run_sweep.py` gated overrides on `tp > 1 or pp > 1`), fixed with `rdvz_xnic2` (`DP_4X1_WORKAROUND`), verified on Slurm before benchmarking, and re-run in M3. Do not re-open the single-workaround hypotheses (`crossnic0` and `cudagraph=False` were both falsified).
3. **Aggregation — done.** `analysis/aggregate.py` and the corrected `analysis/trace_overlap.py` were re-run over all sweeps and `figs/*` was regenerated (`summary.csv`, `decision_matrix*.csv`, `pp_bubble.csv`, `topology.csv`, `alpha_beta_predictions.csv`, `trace_overlap*.csv`, `crossover_*.png`).
4. **`p2_pp` repeats — done.** All 39 `p2_pp_40gb` configs (including `m4/8/16`) have 3 repeats.
5. **`p2_*_80gb` — done and complete** (`results/p2_ddp_80gb` = ddp, plus `results/p2_fsdp_80gb`/`p2_tp_80gb`/`p2_pp_80gb`; 1 repeat each), normalized against `p0_80gb`.
6. **Trace analysis — done.** The `ProfilerStep#` window bug is fixed; all 148 traces report `n_steps = 1`, and the corrected overlap metrics are recorded above and in `figs/trace_overlap*.csv`.
7. **40 GB parity — done.** Every phase is comparable on 40 GB; use `p0_40gb` as the normalizer.
8. **Documentation — done in M3.4.** `RESULTS_SUMMARY.md`, `AUDIT_SUMMARY.md`, and `README.md` reflect the final `896`-row canonical grid, the `0 ERROR` state, and the regenerated figures.
