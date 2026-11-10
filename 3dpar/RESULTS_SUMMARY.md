# Results Summary

_Generated 2026-11-10 from `results/*/results.jsonl` (supersedes the 2026-11-08 draft; adds the `p6` profiling/long-context sweep, the `h8` 2x4 hybrid grid, the 80 GB `p0_80gb` baseline, the p6/h8 gap-fill reruns, the 40 GB `p4w`/`p4s`/`p5` parity runs plus the `p2_pp_40gb` rerun, and the cross-node TP workaround refresh)._

_Directory note: every result directory carries a hardware suffix — `_40gb` (A100-SXM4-40GB) or `_80gb` (A100-SXM4-80GB); `results/comm` (microbenchmarks) and `results/collective_tests` (mixed-hardware diagnostics) are intentionally untagged. Phase-group names (`p2`, `p3`, `p4`, `p5`) remain shorthand for the family of suffixed dirs._

## Status

- **Complete:** `p0_40gb` (36/36), `p0_80gb` (36/36: 33 OK / 3 OOM), `smoke_40gb` (9/9),
  `p2_ddp_40gb`/`p2_fsdp_40gb`/`p2_tp_40gb` (36 cfg x 3
  repeats), `p2_pp_40gb` (39 cfg: 36 per-seq + `m4/8/16`, all 3 repeats), `p3_1x4_40gb`
  (10 cfg x 3), `p4w_n{1,2,4}_{40gb,80gb}`,
  `p4s_n{1,2,4}_{40gb,80gb}`,
  `p5_s{2048,8192,16384}_{40gb,80gb}` (1 repeat each), the
  strategy-separated `p2_*_80gb` runs (1 repeat each: ddp/fsdp/tp/pp), `p6_40gb`
  (28/28; the only failures are the known `ddp_4x1` pair, and the two `ddp`
  s16384 cells OOM on 40 GB) and `h8_40gb` (7/7).
- **Partial:** `p3_2x2_40gb` and `p3_4x1_40gb`: FSDP/PP and (at 2x2) DDP/HSDP are
  in, and cross-node TP now passes with the GDR workarounds (see Issues). The
  remaining failures are the 4-node DDP/HSDP cells; `p3_2x2_40gb` is otherwise
  green apart from three DDP s8192 OOMs.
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
| p3_4x1_40gb | 30 | 18 | 0 | 12 | 2.14 h |
| p4w_n1_80gb | 4 | 4 | 0 | 0 | 0.04 h |
| p4w_n2_80gb | 3 | 3 | 0 | 0 | 0.04 h |
| p4w_n4_80gb | 3 | 3 | 0 | 0 | 0.05 h |
| p4w_n1_40gb | 4 | 4 | 0 | 0 | 0.05 h |
| p4w_n2_40gb | 3 | 3 | 0 | 0 | 0.04 h |
| p4w_n4_40gb | 3 | 3 | 0 | 0 | 0.05 h |
| p4s_n1_80gb | 9 | 9 | 0 | 0 | 0.17 h |
| p4s_n2_80gb | 6 | 6 | 0 | 0 | 0.10 h |
| p4s_n4_80gb | 3 | 3 | 0 | 0 | 0.05 h |
| p4s_n1_40gb | 9 | 9 | 0 | 0 | 0.17 h |
| p4s_n2_40gb | 4 | 4 | 0 | 0 | 0.07 h |
| p4s_n4_40gb | 3 | 3 | 0 | 0 | 0.04 h |
| p5_s2048_80gb | 8 | 7 | 1 | 0 | 0.13 h |
| p5_s8192_80gb | 8 | 7 | 1 | 0 | 0.24 h |
| p5_s16384_80gb | 8 | 6 | 2 | 0 | 0.42 h |
| p5_s2048_40gb | 8 | 5 | 3 | 0 | 0.12 h |
| p5_s8192_40gb | 8 | 4 | 4 | 0 | 0.18 h |
| p5_s16384_40gb | 8 | 2 | 6 | 0 | 0.18 h |
| p6_40gb | 28 | 24 | 2 | 2 | 1.85 h |
| h8_40gb (2x4 hybrid) | 7 | 7 | 0 | 0 | 0.13 h |
| smoke_40gb | 9 | 9 | 0 | 0 | 0.10 h |

**Hardware:** the 40 GB block (**A100-SXM4-40GB, 39.49 GiB**) is now complete
for every phase — `p0`, `p2`, `p3`, `p4w`, `p4s`, `p5`, `p6`, `h8` and `smoke` —
so all phases are directly comparable on 40 GB. The 80 GB block
(**A100-SXM4-80GB, 79.25 GiB**) covers `p0`, `p2` and `p4w`/`p4s`/`p5`; there
are no 80 GB `p3`/`p6`/`h8` runs. Absolute throughput is ~8-10% higher on 80 GB,
so compare within a hardware block or normalize each block against its own
single-GPU baseline (`p0_40gb` vs `p0_80gb`). Software fingerprint is unchanged:
`torch 2.16.0.dev20261028+cu132`, `cuda 13.2`, `nccl 2.32.3`,
`torchtitan c1522ec2`; every multi-node row reports
`nccl_net=['AWS Libfabric']` (`cxi` provider, 4 NICs) and
`nccl_socket_seen=false`.

## Project phases at a glance

All sweeps use TorchTitan's LLaMA-3.2-1B recipe (1.24 B params, untied lm_head,
bf16 compute with fp32 master weights, chunked loss) and hold the global tokens
per step fixed within each comparison. 40 GB = A100-SXM4-40GB, 80 GB =
A100-SXM4-80GB; never compare absolute throughput across the two blocks.

| Phase | Question | Setup | Rows (OK/OOM/ERR) | Headline |
|---|---|---|---|---|
| `smoke` | Is the fabric really Slingshot/OFI? | 2 nodes | 9/0/0 | `AWS Libfabric` and `nccl_socket_seen=false` on every multi-node row |
| `comm` | What does the fabric cost by topology? | N1_g4, N4_g1, N4_g4 | 3 topologies | all-reduce busbw 218 / 18.5 / 70.3 GB/s; alpha ~49-60 us (p2p ~76-88 us) |
| `p0` | Single-GPU ceiling | 1 GPU, s1024-32768, mbs/remat grid | 40 GB 26/10/0; 80 GB 33/3/0 | best 21,835 (40 GB) / 24,475 (80 GB) t/s; 80 GB extends selective remat to s32768 |
| `p2` | Intra-node 4-GPU scaling | 1 node x 4, ddp/fsdp/tp/pp | 40 GB 390/51/0; 80 GB 142/5/0 | FSDP 94-98% retention, DDP 89-96%, TP 59-84%, PP 54-57% (bubble) |
| `p3` | Placement at fixed world = 4 | 1x4 / 2x2 / 4x1, 40 GB | 72/6/12 | PP placement-insensitive; FSDP 54%/31% at short seq; HSDP best inter-node all-reduce; cross-node TP needs a GDR workaround and is not viable |
| `p4w` | Weak scaling | 4/8/16 GPUs, 80 GB | 10/0/0 | FSDP 100.8/90.4/88.1%; DDP 92.9/82.8/80.7%; PP 55.7/42.1/29.6% |
| `p4s` | Strong scaling (fixed 65,536 tok/step) | 1-16 GPUs, 80 GB | 18/0/0 | FSDP 94.4% at 4 and 72.8% at 16 GPUs, best from 4 GPUs up; TP 28.8% at 2x4 |
| `p5` | Allocator-cap sensitivity | 4 GPUs, f = 0.5/0.35, 80 GB | 20/4/0 | sharded FSDP/TP are cap-insensitive; DDP is the cap-sensitive one |
| `p6` | Profiling + long context + CUDA graphs | world-4 placements, s2048/s16384, 40 GB | 24/2/2 | matches p3 s2048 within 1%; 4x1 FSDP 30% -> 77% at s16384; CUDA graphs throughput-neutral |
| `h8` | Hybrid DP x TP x PP | 2 nodes x 4, s4096, 40 GB | 7/0/0 | HSDP r2/s4 18,863 t/s best; FSDP s8 17,976; TP x PP grids 33-57% slower |

### Cross-phase conclusions

1. **FSDP is the safest default.** It is the fastest intra-node strategy at
   every sequence length (DDP is 2-6% behind), scales best weak (88% at
   16 GPUs) and strong (73% at 16 GPUs), and is the only strategy above 60% at
   16 GPUs on a fixed batch (`p4s`).
2. **DDP's penalty is the node boundary.** It retains 96-97% intra-node but
   81-83% at 2 nodes and 60% at 16 GPUs, because its full-gradient all-reduce
   crosses Slingshot at every step; at 4x1 it does not just slow down, it
   watchdog-hangs (open defect, see Issues).
3. **TP is fabric-bound, not compute-bound.** Intra-node it is 59-84% (worst at
   short seq, best at long seq), but only 23-29% of 1x4 across nodes; it needs
   the GDR workaround to run at all and should stay inside a node.
4. **PP is bubble-bound.** Throughput tracks `m/(m+p-1)` and placement barely
   matters (98-100% at 2x2/4x1) because cross-node p2p is largely overlapped.
   Larger `m` helps (61 -> 73 -> 81% at m = 4/8/16) but cannot close the bubble.
5. **HSDP is the best cross-node all-reduce.** It keeps 85% (s2048) / 97%
   (s8192) at p3 2x2 and wins the h8 grid at 18,863 t/s (r2/s4); cross-node
   replication is cheaper than cross-node sharding here.
6. **Long context moves the crossover.** Fixed collective costs amortize, so
   cross-node FSDP recovers from 30% to 77% of 1x4 (4x1) and 53% to 95% (2x2)
   between s2048 and s16384. Short sequences are where topology hurts most.
7. **Hardware block matters.** 80 GB is ~10% faster at the best cells and moves
   the OOM frontier (selective remat survives to s32768); normalize 40 GB runs
   against `p0_40gb` and 80 GB runs against `p0_80gb`, never across blocks.
8. **The measurements are stable.** p2 repeats have median CV 0.06% (max
   0.38%); p6's profiled runs reproduce p3 s2048 within ~1%, and CUDA graphs
   are throughput-neutral (+/-0.6%), so the p6 traces are usable for overlap
   analysis once the window alignment is fixed.

## p0 single-GPU baseline (tokens/s/GPU, MFU)

**40 GB (`results/p0_40gb`, 26 OK / 10 OOM):**

- Best: s2048 b4 selective = **21,835 t/s, 57.5%**; s4096 b2 selective = 20,658,
  59.8%; s8192 b1 selective = 18,746, 63.9%.
- Selective remat OOMs at s16384/s32768; only **full** remat survives:
  13.5-14.2k (s16384) and ~10.0-10.2k (s32768).
- OOM is genuine 40 GB exhaustion (e.g. s32768 b4 selective peaks at
  38 GiB of 39.49 GiB).

**80 GB (`results/p0_80gb`, 33 OK / 3 OOM; A100-SXM4-80GB):**

- Every cell that fits is faster than its 40 GB counterpart, and **selective
  remat now survives to s32768 b1** (13,203 t/s, 85.9% MFU — the highest MFU in
  either baseline).
- Best: s4096 b4 selective = **24,475 t/s, 70.8%**; s8192 b4 selective = 22,727,
  77.5%; s2048 b4 selective = 23,963, 63.1%; s16384 b2 selective = 18,347,
  81.5%.
- Only three cells OOM (`s16384_b4_sel`, `s32768_b2/b4_sel`), each at
  ~77.6 GiB of 79.25 GiB; full remat still fits them (15,015 / 10,632 / 10,746
  t/s). The 80 GB sweep is the same-hardware reference for `p2_*_80gb` scaling.

## p2 intra-node scaling (4 GPUs, 40 GB)

Median per-GPU throughput retention vs the single-GPU baseline (= scaling
efficiency; 100% = linear). For PP the 4 GPUs are 4 pipeline stages (`m = pp`),
so the bubble alone caps it at `m/(m+pp-1) = 57.1%`.

| seq | ddp | fsdp | tp | pp |
|---|---|---|---|---|
| 1024 | 89.0% | 93.9% | 58.5% | 54.2% |
| 2048 | 91.9% | 95.7% | 64.3% | 54.5% |
| 4096 | 93.9% | 96.2% | 68.4% | 54.4% |
| 8192 | 94.9% | 96.3% | 72.6% | 54.5% |
| 16384 | 95.9% | 97.4% | 79.0% | 56.0% |
| 32768 | 96.1% | 97.6% | 83.7% | 56.8% |

- **FSDP is fastest at every sequence length**; DDP is 2-6% behind; TP is
  16-42% behind (worst at short seq); PP is bubble-bound (54-57%).
- OOM frontier: ddp = 10 configs (same as p0); fsdp = 3
  (`s16384_b4_sel`, `s32768_b2/b4_sel`); tp = 1 (`s32768_b4_sel`); pp = the same
  3 configs as FSDP.
- PP bubble sweep at s4096 (b2, profiling on, `p2_pp_m*`): m=4 11,086,
  m=8 13,270, m=16 14,744 t/s/GPU — i.e. 61 / 73 / 81% of the s4096 b2 single-GPU
  baseline. Larger m pays off as predicted but does not fully close the bubble.
- Repeats are extremely stable: median CV **0.06%**, max 0.38%. Three repeats is
  conservative; one would nearly cut p2 wall time by 3x.
- **80 GB counterpart (normalized against the new `p0_80gb` baseline):**
  `p2_*_80gb` is split per strategy (`results/p2_ddp_80gb` = ddp, plus
  `results/p2_fsdp_80gb`/`results/p2_tp_80gb`/`results/p2_pp_80gb`; 1 repeat each). Scaling efficiency has
  the same shape as 40 GB and is slightly higher at long seq: ddp 88.6 / 92.1 /
  94.8 / 96.7 / 97.7 / 97.7%, fsdp 91.1 / 93.7 / 95.2 / 96.1 / 97.7 / 98.1%,
  tp 55.6 / 60.9 / 66.7 / 72.6 / 77.6 / 83.6%, pp 54.1 / 54.0 / 53.8 / 54.0 /
  55.7 / 56.5% (s1024 -> s32768). Only the expected high-memory cells OOM:
  ddp 3 (`s16384_b4_sel`, `s32768_b2/b4_sel`), fsdp 1, pp 1, tp 0 (all
  `s32768_b4_sel`).
- **Hardware is uniform:** all 117 rows in `p2_pp_40gb` are now 40 GB (the three
  s32768 `_r2` rows that had landed on 80 GB nodes were rerun, job 61099193).

## p3 topology (same world size = 4, mbs = 2, median of 3 repeats)

Per-GPU tokens/s. `OOM` = all repeats OOM; `ERROR` = all repeats failed.

| placement | seq | ddp | fsdp | hsdp | tp | pp |
|---|---|---|---|---|---|---|
| 1x4 (NVLink) | 2048 | 16,745 | 17,338 | 15,657 | 11,810 | 9,807 |
| 1x4 (NVLink) | 8192 | OOM | 19,511 | 19,021 | 15,161 | 10,717 |
| 2x2 (2 nodes) | 2048 | 12,486 | 9,354 | 13,305 | 6,730 | 9,817 |
| 2x2 (2 nodes) | 8192 | OOM | 17,712 | 18,399 | 6,235 | 10,725 |
| 4x1 (4 nodes) | 2048 | ERROR | 5,445 | ERROR | 3,392 | 9,715 |
| 4x1 (4 nodes) | 8192 | ERROR | 15,667 | ERROR | 3,512 | 10,614 |

- **PP is placement-insensitive:** 2x2 and 4x1 retain 100% / 99% of the 1x4
  result at both seq lengths. It is bubble-bound and the cross-node p2p is
  largely overlapped, so Slingshot adds almost nothing visible.
- **FSDP is the most placement-sensitive at short seq:** 2x2 s2048 = 54% of
  1x4, 4x1 s2048 = 31%; at s8192 it recovers to 91% / 80%. Cross-node FSDP at
  small per-GPU work pays a large fixed collective cost.
- **HSDP is the best inter-node all-reduce strategy where it runs:** 85% at
  2x2 s2048 and 97% at 2x2 s8192 (the 4x1 DDP/HSDP cells are among the failures).
- DDP retains 75% at 2x2 s2048; the 4x1 cells fail (see Issues).
- **Cross-node TP completes only with a GDR workaround and is not viable:**
  6,730 t/s/GPU at 2x2 s2048 (57% of 1x4) and 3,392 at 4x1 s2048 (29%); at
  s8192 it is 6,235 (41%) and 3,512 (23%). The 2x2 rows mix transports because
  `gdr0` hung on some repeats and the run fell back to `gdrloc` (gdr0
  6.7-8.1k, gdrloc 5.6-6.2k); the 4x1 rows are uniformly `gdrloc`. See
  "Collective workaround tests".
- OOM behaves consistently: DDP at s8192 OOMs at both 1x4 and 2x2 (no
  sharding); FSDP/HSDP/TP/PP fit.

## p4w weak scaling (s4096, mbs=2, 1 repeat)

Per-GPU tokens/s; percentages are retention vs the same-hardware 1-GPU
`p4w_single_n0` (40 GB: 19,352; 80 GB: 21,115). Per-GPU work is held constant,
so 100% = perfect weak scaling.

**80 GB** (`p4w_n{1,2,4}_80gb`):

| strategy | 1 GPU | 4 GPU (n1, 1 node) | 8 GPU (n2, 2 nodes) | 16 GPU (n4, 4 nodes) |
|---|---|---|---|---|
| ddp | 21,115 | 19,609 (92.9%) | 17,491 (82.8%) | 17,045 (80.7%) |
| fsdp | - | 21,283 (100.8%) | 19,091 (90.4%) | 18,612 (88.1%) |
| pp | - | 11,770 (55.7%) | 8,892 (42.1%) | 6,252 (29.6%) |

**40 GB** (`p4w_n{1,2,4}_40gb`):

| strategy | 1 GPU | 4 GPU (n1, 1 node) | 8 GPU (n2, 2 nodes) | 16 GPU (n4, 4 nodes) |
|---|---|---|---|---|
| ddp | 19,352 | 18,009 (93.1%) | 16,120 (83.3%) | 15,702 (81.1%) |
| fsdp | - | 19,732 (102.0%) | 17,889 (92.4%) | 17,312 (89.5%) |
| pp | - | 11,026 (57.0%) | 8,302 (42.9%) | 5,859 (30.3%) |

- **Weak-scaling retention is hardware-insensitive:** the 40 GB and 80 GB
  percentages agree within ~1 point at every scale (n4: ddp 81.1 vs 80.7%,
  fsdp 89.5 vs 88.1%, pp 30.3 vs 29.6%); only absolute t/s are ~8% lower on
  40 GB.
- FSDP n1 is essentially at parity on both node types (102.0% / 100.8%, within
  run-to-run noise); treat it as "no loss".
- PP n1 is near the pp=4 bubble ceiling (57.1%); n2 uses pp=8 (bubble 46.7%),
  so the drop to ~42% is bubble plus exposed cross-node p2p. At n4 (pp=16,
  bubble 30.8%) the ~30% result is essentially all bubble.
- The earlier `p4w_n4_40gb` accounting quoted 74.4/82.0/27.7% because it used
  the 80 GB single-GPU denominator; normalized against the same-hardware
  `p4w_single_n0_40gb` it is 81.1/89.5/30.3%.

## p4s strong scaling (fixed global batch = 65,536 tokens/step, s4096, mbs=1)

Per-GPU tokens/s; percentages are retention vs the same-hardware 1-GPU
`p4s_ddp_1x1` (40 GB: 17,257; 80 GB: 18,892), i.e. strong-scaling efficiency
(100% = no per-GPU slowdown as world grows at fixed global batch).

**80 GB** (`p4s_n{1,2,4}_80gb`):

| world / placement | ddp | fsdp | tp | pp |
|---|---|---|---|---|
| 1x1 (1 GPU) | 18,892 (100%) | - | - | - |
| 1x2 (1 node) | 17,322 (91.7%) | 16,719 (88.5%) | 14,322 (75.8%) | 12,982 (68.7%) |
| 1x4 (1 node) | 17,459 (92.4%) | 17,831 (94.4%) | 11,802 (62.5%) | 10,176 (53.9%) |
| 2x4 (2 nodes) | 14,153 (74.9%) | 14,653 (77.6%) | 5,446 (28.8%) | 7,498 (39.7%) |
| 4x4 (4 nodes) | 11,291 (59.8%) | 13,744 (72.8%) | - | 5,027 (26.6%) |

- **FSDP scales best:** 94.4% intra-node at 4 GPUs and 72.8% at 16 GPUs across
  4 nodes — the only strategy that stays useful at 16 GPUs on this fixed batch.
- **DDP loses more than FSDP once it leaves one node** (92.4% -> 74.9% -> 59.8%)
   because its full-gradient all-reduce must cross Slingshot at every scale;
   FSDP's sharded collectives degrade more gently.
- **TP collapses under strong scaling** (75.8% at 2, 62.5% at 4, 28.8% at 2x4):
   the 2x4 point only runs with `NCCL_NET_GDR_READ=0`, and the host-side read
   path costs roughly half the throughput. Cross-node TP is not competitive on
   this fabric.
- **PP is bubble-bound**: 68.7% at pp=2, 53.9% at pp=4, 39.7% at pp=8, 26.6% at
   pp=16, i.e. at or near the `m=pp` bubble ceilings (66.7 / 57.1 / 46.7 /
   30.8%); the small gap to the ceiling is the exposed p2p.

**40 GB** (`p4s_n{1,2,4}_40gb`):

| world / placement | ddp | fsdp | tp | pp |
|---|---|---|---|---|
| 1x1 (1 GPU) | 17,257 (100%) | - | - | - |
| 1x2 (1 node) | 15,938 (92.4%) | 15,586 (90.3%) | 13,433 (77.8%) | 11,957 (69.3%) |
| 1x4 (1 node) | 15,969 (92.5%) | 16,477 (95.5%) | 11,270 (65.3%) | 9,403 (54.5%) |
| 2x4 (2 nodes) | 12,962 (75.1%) | 13,483 (78.1%) | 5,239 (30.4%) | 6,841 (39.6%) |
| 4x4 (4 nodes) | 11,107 (64.4%) | 13,365 (77.4%) | - | 4,584 (26.6%) |

- **Same ordering as 80 GB:** FSDP is the only strategy above ~72% at 16 GPUs;
  DDP degrades across nodes (92.5% -> 75.1% -> 64.4%); TP collapses at 2x4
  (30.4%); PP tracks the `m=pp` bubble ceilings.
- Retention is within a few points of the 80 GB series at every placement, while
  absolute t/s are ~8-9% lower on 40 GB. The n1/n4 40 GB runs were rerun so this
  is a uniform same-hardware series.

## p5 memory-fraction ablation (4 GPUs, s2048/s8192/s16384 on 40 GB and 80 GB)

`mem_fraction` caps the caching allocator only. On 40 GB, f0.5 ~= 20 GB and
f0.35 ~= 13.8 GB; on 80 GB, f0.5 ~= 40 GB and f0.35 ~= 27.7 GB. `OOM` = the
allocator cap was hit.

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

- **Sharding (FSDP/TP) is insensitive to the cap:** FSDP peaks ~5.6 GiB and TP
  ~5.6 GiB at all three sequence lengths regardless of `mem_fraction`, so
  throughput is flat (within 0.1%, e.g. s16384 FSDP 17,215 vs 17,211 and TP
  13,558 vs 13,553).
- **Replication (DDP) is the cap-sensitive one:** at s2048/s8192 it needs
  ~22-27 GiB and OOMs at the smaller (f0.35) cap, while its throughput when it
  fits is unchanged. At s16384 it OOMs at both caps even on 80 GB: peak alloc
  37.5 GiB at f0.5 and 27.5 GiB at f0.35, i.e. the cap (not the device) is the
  limit; it needs >39.6 GiB.
- **At s16384 on 80 GB, FSDP/TP/PP all fit and are flat** (FSDP/TP peaks ~5.6
  GiB, PP ~7.6 GiB); on 40 GB at the same sequence length only TP fits (the f0.5
  cap is ~20 GB, so DDP/FSDP/PP all OOM). PP fits at both caps at every sequence
  length on 80 GB.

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

- **The lower absolute cap moves the OOM frontier:** on 40 GB, DDP never fits;
  FSDP fits at s2048 (both caps) and s8192 (f0.5 only); PP fits only at f0.5 for
  s2048/s8192; at s16384 only TP fits. This is consistent with the 80 GB result
  that only the replication path grows strongly with sequence length.
- **Where they fit, throughput is ~4-7% below the 80 GB block** (s2048 FSDP
  12,695 vs 13,710; s8192 TP 13,398 vs 13,922), while the cap-insensitivity of
  FSDP/TP is reproduced on both node types.

**Both blocks are now complete** (`p5_s{2048,8192,16384}_{40gb,80gb}`), so the
memory-cap ablation can be compared within either hardware type.

## p6 profiling: topology + long context (40 GB, mbs=2, 1 repeat)

30 steps with the profiler window at step 20. The s2048 columns reproduce the
p3 s2048 medians within ~1% (e.g. 1x4 FSDP 17,364 vs 17,338; 4x1 TP 3,388 vs
3,392), so the profiled step does not perturb steady-state throughput.

| placement | seq | ddp | fsdp | tp | pp |
|---|---|---|---|---|---|
| 1x4 (NVLink) | 2048 | 16,755 | 17,364 | 11,788 | 9,854 |
| 1x4 (NVLink) | 16384 | OOM | 16,818 | 13,843 | 9,419 |
| 2x2 (2 nodes) | 2048 | 12,183 | 9,158 | 6,712 | 9,807 |
| 2x2 (2 nodes) | 16384 | OOM | 16,004 | 6,020* | 9,376 |
| 4x1 (4 nodes) | 2048 | ERROR | 5,275 | 3,388 | 9,659 |
| 4x1 (4 nodes) | 16384 | ERROR | 13,017 | 3,363 | 9,259 |

`*` = this cell needed the `gdrloc` fallback after the default `gdr0` attempt
hit the 300 s watchdog; all other 2x2 TP rows used `gdr0`. `ddp` OOMs at
s16384 in every placement because it does not shard (22.3 GiB at s2048,
37.6-38.1 GiB at s16384 of 39.49 GiB).

- **Long context removes most of the cross-node FSDP penalty:** 2x2 retains
  53% of 1x4 at s2048 but 95% at s16384; 4x1 is 30% at s2048 but 77% at s16384.
  Fixed collective cost is amortized by larger per-GPU work, matching p3's
  s2048 -> s8192 trend.
- **TP stays fabric-bound:** 4x1 is 29% (s2048) / 24% (s16384) of 1x4; 2x2 is
  57% at s2048 and 43% at s16384 (the latter is `gdrloc`, so part of the drop
  is the slower transport). It is not competitive for cross-node use.
- **PP is placement-insensitive at both sequence lengths** (98-100%), and its
  s16384 value (9.2-9.4k) is close to s2048 (9.7-9.9k).
- Peak memory is flat by strategy: FSDP 5.6, TP 5.6, PP 7.6 GiB; only DDP grows
  with sequence length.

### CUDA-graph ablation (`_nocg`, 1x4, s2048)

| strategy | with CUDA graph | `cudagraph=False` | delta |
|---|---|---|---|
| ddp | 16,755 | 16,777 | +0.1% |
| fsdp | 17,364 | 17,436 | +0.4% |
| tp | 11,788 | 11,855 | +0.6% |
| pp | 9,854 | 9,845 | -0.1% |

CUDA graphs are throughput-neutral at this shape; any H4 effect must show up as
exposed communication / idle time in the traces, not steady-state tps.
Profiler traces exist for 24 of the 28 configs under
`results/p6_40gb/*/titan_out/profiling/traces/iteration_20/`, but a first
`analysis/trace_overlap.py` pass is **not yet trustworthy** (idle_frac
0.81-0.86 and compute_frac 0.07-0.18 even for DDP; measured PP idle 0.86 vs the
0.43 theoretical bubble), so overlap numbers are deferred until the
window/step alignment is fixed.

## h8 hybrid 3D grid (2 nodes x 4 GPUs, s4096, 131,072 tokens/step, 1 repeat)

| grid (dp_shard x tp x pp) | t/s/GPU | MFU | peak GiB |
|---|---|---|---|
| 2x2x2 | 12,121 | 35.1% | 3.04 |
| 1x4x2 | 11,556 | 33.4% | 3.04 |
| 4x2x1 | 12,622 | 36.5% | 2.79 |
| 1x2x4 | 10,598 | 30.7% | 3.81 |
| 2x4x1* | 8,191 | 23.7% | 2.80 |
| FSDP shard=8 | 17,976 | 52.0% | 2.79 |
| HSDP replicate=2 / shard=4 | 18,863 | 54.6% | 5.58 |

- **HSDP wins:** replicate=2 across the nodes and shard=4 within each node
  reaches 18,863 t/s/GPU (54.6% MFU), ahead of pure FSDP shard=8 (17,976) - the
  same advantage HSDP showed at p3 2x2. Cross-node replication is cheaper than
  cross-node sharding here.
- **The TP x PP grids are 33-57% slower** (8.2-12.6k): TP plus the PP bubble.
  The best of them is `4x2x1` (12,622, pp=1); the pp>1 grids lose another
  4-16%, though they also change dp/tp. `2x4x1*` used the `gdrloc` fallback and
  is the slowest point (8,191), so it is partly a transport cost.
- **`h8_dp2_tp4_pp1` passes on the `gdrloc` retry** (8,191 t/s/GPU, 23.7% MFU);
  the default `gdr0` attempt had hit the 600 s watchdog. The point is therefore
  not on the same transport as its `gdr0` neighbors and should not be read as
  the grid's intrinsic cost.
- All rows are 40 GB at a fixed global batch; do not compare absolute values
  with the 80 GB `p4s` 2x4 point (65,536 tokens/step, mbs=1).

## Collective workaround tests (2026-11-08, `results/collective_tests/`)

Targeted reruns of the failing cross-node collectives with each workaround
alone (`driver/test_collectives.py`, 360 s/run cap, 1 repeat):

| config | GDR fully on | `NCCL_NET_GDR_READ=0` | `NCCL_NET_GDR_LEVEL=LOC` | `cudagraph=False` |
|---|---|---|---|---|
| `p3_tp_2x2_s2048` (tp=4, 2 nodes) | ERROR (`NO_TRANSLATION`, send) | **OK** 6,752 probe / 6,730 refreshed t/s/GPU; hangs on ~2/6 refresh repeats | fallback used | ERROR |
| `p3_tp_4x1_s2048` (tp=4, 4 nodes) | TIMEOUT | TIMEOUT (360 s) | **OK** 3,446 probe / 3,392 refreshed t/s/GPU | — |
| `p4s_tp_2x4` (tp=8, 2 nodes) | TIMEOUT | **OK** 5,234 probe / 5,446 refreshed t/s/GPU | not needed | ERROR |
| `p3_ddp_4x1_s2048` (dp=4, 4 nodes) | TIMEOUT | ERROR (300 s watchdog) | not tested | TIMEOUT |

- **Two different cross-node TP fixes are needed.** 2x2 TP runs with
  `NCCL_NET_GDR_READ=0`, but that override is flaky: 2 of the 6 refreshed 2x2
  repeats hung (on both 40 and 80 GB nodes) and fell back to
  `NCCL_NET_GDR_LEVEL=LOC`. 4x1 TP ignores `GDR_READ=0` and needs `GDR_LEVEL=LOC`
  exclusively. `gdr0` is faster (6.7-8.1k t/s/GPU on 2x2) than `gdrloc`
  (3.4-6.2k), so the 2x2 medians mix both transports rather than measuring one
  mode.
- **`cudagraph=False` fixes nothing:** TP still aborts with the aws-ofi-nccl
  `RC: 5 NO_TRANSLATION` (send or recv), so the defect is the GDR path, not
  graph capture.
- **DDP 4x1 is a separate failure:** neither workaround helps; it still hits the
  300 s NCCL watchdog (`Operation timed out after 300514 ms`). TP and DDP do not
  share a single root cause.
- `p4s_tp_2x4` is refreshed in `results/p4s_n2_80gb/` as three 80 GB repeats
  (5,446 / 5,436 / 5,454 t/s/GPU) with `NCCL_NET_GDR_READ=0`. The p3 TP cells
  are refreshed in `results/p3_2x2_40gb`/`results/p3_4x1_40gb` as three 40 GB repeats each (job
  60995569); an earlier attempt landed on 80 GB nodes and hit a 30 min
  walltime, while the pinned `hbm40g` job finished in 54 min.

## Issues

1. **Multi-node PP is fixed and now fully green.** `NCCL_NET_GDR_READ=0` (set
   automatically in `driver/run_sweep.py` for multi-node `tp>1 or pp>1`, except
   1-GPU-per-node TP, which gets `NCCL_NET_GDR_LEVEL=LOC`)
   makes every multi-node PP cell pass: `smoke2n_pp`, `p3_pp_2x2` (s2048/s8192),
   `p3_pp_4x1` (s2048/s8192), and `p4w_pp_n2` (pp=8). The `step_env` of each row
   records `NCCL_NET_GDR_READ=0`.
2. **Cross-node TP is fixed with GDR workarounds; DDP/HSDP 4x1 still fail.**
   - `p3_tp_2x2` (s2048) aborted with `NET/OFI ... RC: 5 NO_TRANSLATION` on a
     GDR send; `p3_ddp_4x1`/`p3_hsdp_4x1`/`p3_tp_4x1` hit the 300 s (ddp/tp) or
     600 s (hsdp) NCCL watchdog, and `p4s_tp_2x4` timed out the same way.
   - `p3_fsdp_4x1`, `p3_ddp_2x2` and `p3_hsdp_2x2` pass, so the nodes and NICs
     are healthy; the failure is specific to all-reduce-heavy cross-node
     patterns.
   - **Resolved for TP (2026-11-08):** `NCCL_NET_GDR_READ=0` fixes
     `p3_tp_2x2`/`p4s_tp_2x4`, and `NCCL_NET_GDR_LEVEL=LOC` fixes `p3_tp_4x1`;
     `cudagraph=False` fixes nothing. The 2x2 refreshes mix both workarounds
     because `gdr0` hung on 2/6 repeats; 4x1 and p4s are uniform.
   - **DDP/HSDP 4x1 remains unexplained:** it still watchdog-times-out with
     either workaround, so it is a different defect from the TP GDR abort.
     Those 12 cells (2 seq x 2 strategies x 3 repeats) dominate the p3_4x1
     wall time. `p6_ddp_4x1_s2048`/`s16384` reproduce it exactly (same 300 s
     watchdog, `GDR 1` ring), confirming it is independent of the profiling
     window.
3. **Hardware parity for the 40 GB comparison is now complete.** The 40 GB
   block covers every phase (`p0_40gb`, `p2_*_40gb`, `p3_*_40gb`,
   `p4w_n{1,2,4}_40gb`, `p4s_n{1,2,4}_40gb`,
   `p5_s{2048,8192,16384}_40gb`, `p6_40gb`, `h8_40gb`, `smoke_40gb`), so all
   phases can be compared on the same node type. The 80 GB block covers
   `p0_80gb`, `p2_*_80gb` and `p4w`/`p4s`/`p5` (no 80 GB p3/p6/h8). Do not
   compare absolute throughput across the two blocks (~8-10% higher on 80 GB);
   each block now has its own single-GPU baseline.
4. ~~**No 80 GB `p0` baseline.**~~ **Resolved (2026-11-09):**
   `results/p0_80gb` provides the full 36-config 80 GB single-GPU baseline
   (33 OK / 3 OOM, all A100-SXM4-80GB), so `p2_*_80gb` can now be normalized
   against same-hardware scaling efficiency. `p4w`'s single-GPU row (s4096) is
   no longer the only 80 GB 1-GPU reference.
5. **p6/h8 gap-fill reruns are done (2026-11-09).** `p6_fsdp_4x1_s16384`
   (13,017 t/s/GPU) and `p6_tp_2x2_s16384` (6,020) are now present, and
   `h8_dp2_tp4_pp1` passes (8,191). The latter two needed the `gdrloc`
   fallback after the `gdr0` attempt hit the NCCL watchdog, so they are on a
   different transport than their `gdr0` neighbors and must not be compared to
   them as if they were one transport mode.

## Next steps

1. **Cross-node TP refresh — done for p3 and p4s; 2x2 transport is mixed.**
   The override is in `driver/run_sweep.py` for every multi-node `tp>1` run
   (FSDP/HSDP left on GDR). Refreshed medians: `p3_tp_2x2` 6,730 (s2048) /
   6,235 (s8192), `p3_tp_4x1` 3,392 / 3,512, `p4s_tp_2x4` 5,446 t/s/GPU. The
   2x2 rows mix `gdr0`/`gdrloc` (gdr0 hung on 2 of 6 repeats); 4x1 and p4s are
   uniform. If single-mode 2x2 numbers are needed, force `gdrloc` for all 2x2
   repeats (~1 h on 40 GB); otherwise report the medians with this caveat.
2. Investigate DDP/HSDP 4x1 separately (it survives `GDR_READ=0` and
   `cudagraph=False`): try `NCCL_NET_GDR_LEVEL=LOC`, `NCCL_CROSS_NIC=0`, or a
   non-GDR transport, and capture `NCCL_DEBUG_SUBSYS=NET` flight-recorder dumps.
3. Aggregate the newly completed rows (`p2_pp_40gb` repeats, the 40 GB
   `p4w`/`p4s`/`p5` runs, `p2_*_80gb`, the p3 TP refresh, the 80 GB
   `p4w_n4`/`p4s`/`p5` runs, `p6_40gb`, and `h8_40gb`) with
   `analysis/aggregate.py` and regenerate the crossover plots.
4. ~~Re-run the 5 missing `p2_pp` s32768 repeats~~ **Done:** all 39 `p2_pp_40gb`
   configs (including `m4/8/16`) now have 3 repeats.
5. **`p2_*_80gb` is split per strategy and complete** (`results/p2_ddp_80gb` =
   ddp, plus `results/p2_fsdp_80gb`/`results/p2_tp_80gb`/`results/p2_pp_80gb`;
   1 repeat each). ~~The only remaining gap is an 80 GB `p0` baseline if 80 GB
   scaling efficiency is needed.~~ **Done:** `results/p0_80gb` (36 configs,
   33 OK / 3 OOM) is now the same-hardware 80 GB baseline, so 80 GB scaling
   efficiency is computed against it (see the p2 section).
6. **Trace analysis remains:** the p6/h8 cells are now complete (24/28 p6
   configs have profiler traces); fix `analysis/trace_overlap.py`'s
   window/step alignment before quoting exposed-comm/idle numbers.
7. **40 GB parity is complete (2026-11-10).** The new `p4w_n1_40gb`/`p4w_n2_40gb`,
   `p4s_n2_40gb`, `p5_s2048_40gb`/`p5_s8192_40gb` runs plus the three rerun
   `p2_pp_40gb` s32768 rows make every phase comparable on 40 GB; use
   `p0_40gb` as the normalizer.
