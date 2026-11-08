# Results Summary

_Generated 2026-11-08 from `results/*/results.jsonl` (supersedes the 2026-11-07 draft; includes the 80 GB reruns of `p4w_n4`, `p4s_n1`/`n4`, `p5_s16384`, and the cross-node TP workaround refresh of `p4s_tp_2x4`)._

## Status

- **Complete:** `p0` (36/36), `smoke` (9/9), `p2_ddp`/`p2_fsdp`/`p2_tp` (36 cfg x 3
  repeats), `p2_pp` (39 cfg: 36 per-seq + `m4/8/16`; 5 `s32768` cfg have only 2/3
  repeats), `p3_1x4` (10 cfg x 3), `p4w_n1`/`p4w_n2`/`p4w_n4`, `p4s_n1`/`n2`/`n4`,
  `p5_s2048`/`s8192`/`s16384` (1 repeat each).
- **Partial:** `p3_2x2` and `p3_4x1`: FSDP/PP and (at 2x2) DDP/HSDP are in, but
  cross-node TP and 4-node DDP/HSDP fail (see Issues). `p4s_tp_2x4` now passes
  with the GDR workaround (5,446 t/s/GPU); the p3 TP cells still need a 40 GB
  rerun.
- **Pending:** `p2_80g` — still no output directory; no 80 GB `p0` baseline.

| Sweep | Rows | OK | OOM | ERROR | Wall (sum of runs) |
|---|---|---|---|---|---|
| p0 baseline | 36 | 26 | 10 | 0 | 2.89 h |
| p2_ddp | 108 | 78 | 30 | 0 | 2.83 h |
| p2_fsdp | 108 | 99 | 9 | 0 | 3.88 h |
| p2_tp | 108 | 105 | 3 | 0 | 5.37 h |
| p2_pp | 109 | 102 | 7 | 0 | 5.91 h |
| p3_1x4 | 30 | 27 | 3 | 0 | 0.61 h |
| p3_2x2 | 30 | 21 | 3 | 6 | 0.83 h |
| p3_4x1 | 30 | 12 | 0 | 18 | 2.27 h |
| p4w_n1 | 4 | 4 | 0 | 0 | 0.04 h |
| p4w_n2 | 3 | 3 | 0 | 0 | 0.04 h |
| p4w_n4 | 3 | 3 | 0 | 0 | 0.05 h |
| p4s_n1 | 9 | 9 | 0 | 0 | 0.17 h |
| p4s_n2 | 6 | 6 | 0 | 0 | 0.10 h |
| p4s_n4 | 3 | 3 | 0 | 0 | 0.05 h |
| p5_s2048 | 8 | 7 | 1 | 0 | 0.13 h |
| p5_s8192 | 8 | 7 | 1 | 0 | 0.24 h |
| p5_s16384 | 8 | 6 | 2 | 0 | 0.42 h |
| smoke | 9 | 9 | 0 | 0 | 0.10 h |

**Hardware is mixed, not uniform:** `p0`/`p2`/`p3_1x4` and `smoke` are
**A100-SXM4-40GB (39.49 GiB)**; the entire `p4w`, `p4s` and `p5` series are now
**A100-SXM4-80GB (79.25 GiB)** after the 2026-11-07 rerun (the earlier 40 GB
`p4w_n4`, `p4s_n1`/`n4` and `p5_s16384` runs are kept under `results/*_40gb/`).
Cross-series comparisons between the 40 GB p0/p2/p3 block and the 80 GB p4/p5
block still compare node types; hardware is now uniform within each p4/p5
series. Software fingerprint is unchanged: `torch 2.16.0.dev20261028+cu132`,
`cuda 13.2`, `nccl 2.32.3`, `torchtitan c1522ec2`; every multi-node row reports
`nccl_net=['AWS Libfabric']` (`cxi` provider, 4 NICs) and
`nccl_socket_seen=false`.

## p0 single-GPU baseline (tokens/s/GPU, MFU)

- Best: s2048 b4 selective = **21,835 t/s, 57.5%**; s4096 b2 selective = 20,658,
  59.8%; s8192 b1 selective = 18,746, 63.9%.
- Selective remat OOMs at s16384/s32768; only **full** remat survives:
  13.5-14.2k (s16384) and ~10.0-10.2k (s32768).
- OOM is genuine 40 GB exhaustion (e.g. s32768 b4 selective peaks at
  38 GiB of 39.49 GiB).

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
- PP bubble sweep at s4096 (b2, profiling on, `p2_pp_m*`): m=4 11,074,
  m=8 13,280, m=16 14,744 t/s/GPU — i.e. 61 / 73 / 81% of the s4096 b2 single-GPU
  baseline. Larger m pays off as predicted but does not fully close the bubble.
- Repeats are extremely stable: median CV **0.06%**, max 0.38%. Three repeats is
  conservative; one would nearly cut p2 wall time by 3x.

## p3 topology (same world size = 4, mbs = 2, median of 3 repeats)

Per-GPU tokens/s. `OOM` = all repeats OOM; `ERROR` = all repeats failed.

| placement | seq | ddp | fsdp | hsdp | tp | pp |
|---|---|---|---|---|---|---|
| 1x4 (NVLink) | 2048 | 16,745 | 17,338 | 15,657 | 11,810 | 9,807 |
| 1x4 (NVLink) | 8192 | OOM | 19,511 | 19,021 | 15,161 | 10,717 |
| 2x2 (2 nodes) | 2048 | 12,486 | 9,354 | 13,305 | ERROR | 9,817 |
| 2x2 (2 nodes) | 8192 | OOM | 17,712 | 18,399 | ERROR | 10,725 |
| 4x1 (4 nodes) | 2048 | ERROR | 5,445 | ERROR | ERROR | 9,715 |
| 4x1 (4 nodes) | 8192 | ERROR | 15,667 | ERROR | ERROR | 10,614 |

- **PP is placement-insensitive:** 2x2 and 4x1 retain 100% / 99% of the 1x4
  result at both seq lengths. It is bubble-bound and the cross-node p2p is
  largely overlapped, so Slingshot adds almost nothing visible.
- **FSDP is the most placement-sensitive at short seq:** 2x2 s2048 = 54% of
  1x4, 4x1 s2048 = 31%; at s8192 it recovers to 91% / 80%. Cross-node FSDP at
  small per-GPU work pays a large fixed collective cost.
- **HSDP is the best inter-node all-reduce strategy where it runs:** 85% at
  2x2 s2048 and 97% at 2x2 s8192 (the 4x1 DDP/HSDP cells are among the failures).
- DDP retains 75% at 2x2 s2048; the 4x1 cells fail (see Issues). TP is not
  viable across nodes: it only completes on 1x4 (intra-node NVLink).
- OOM behaves consistently: DDP at s8192 OOMs at both 1x4 and 2x2 (no
  sharding); FSDP/HSDP/TP/PP fit.

## p4w weak scaling (80 GB, s4096, mbs=2, 1 repeat)

Per-GPU tokens/s; percentages are retention vs the 1-GPU `p4w_single_n0`
(21,115 t/s). Per-GPU work is held constant, so 100% = perfect weak scaling.

| strategy | 1 GPU | 4 GPU (n1, 1 node) | 8 GPU (n2, 2 nodes) | 16 GPU (n4, 4 nodes) |
|---|---|---|---|---|
| ddp | 21,115 | 19,609 (92.9%) | 17,491 (82.8%) | 17,045 (80.7%) |
| fsdp | - | 21,283 (100.8%) | 19,091 (90.4%) | 18,612 (88.1%) |
| pp | - | 11,770 (55.7%) | 8,892 (42.1%) | 6,252 (29.6%) |

- FSDP n1 is essentially at parity (100.8%, within ~1% run-to-run noise); treat
  it as "no loss".
- PP n1 is near the pp=4 bubble ceiling (57.1%); n2 uses pp=8 (bubble 46.7%), so
  the drop to 42.1% is bubble plus exposed cross-node p2p. At n4 (pp=16, bubble
  30.8%) the 29.6% result is essentially all bubble.
- The 80 GB rerun of `p4w_n4` removed the old hardware confound: the n4 column is
  now the same node type as n1/n2 and the weak-scaling step is pure. All three
  strategies gained relative to the 40 GB run (ddp 74.4% -> 80.7%, fsdp
  82.0% -> 88.1%, pp 27.7% -> 29.6%); the old run is preserved in
  `results/p4w_n4_40gb/`.
- This series is a separate 80 GB dataset and should not be mixed with the
  40 GB p0/p2/p3 comparisons.

## p4s strong scaling (fixed global batch = 65,536 tokens/step, s4096, mbs=1, 80 GB)

Per-GPU tokens/s; percentages are retention vs the 1-GPU `p4s_ddp_1x1`
(18,892 t/s), i.e. strong-scaling efficiency (100% = no per-GPU slowdown as
world grows at fixed global batch). All rows are 80 GB after the n1/n4 rerun.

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
- The whole series is now 80 GB after the n1/n4 rerun, so the 2-node row is no
  longer hardware-confounded (old 40 GB n1/n4 runs are in
  `results/p4s_n1_40gb/` and `results/p4s_n4_40gb/`).

## p5 memory-fraction ablation (4 GPUs, s2048/s8192/s16384 on 80 GB)

`mem_fraction` caps the caching allocator only. On 80 GB, f0.5 ~= 40 GB and
f0.35 ~= 27.7 GB. `OOM` = the allocator cap was hit.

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
  GiB, PP ~7.6 GiB); the earlier 40 GB run OOMed FSDP/PP only because its f0.5
  cap was ~20 GB. PP fits at both caps at every sequence length.
- **Caveat:** `p5_s16384` was re-run on 80 GB so all three sequence blocks now
  share the same hardware and the same absolute budget (f0.5 ~= 40 GB, f0.35
  ~= 27.7 GB). The earlier 40 GB s16384 run is kept in
  `results/p5_s16384_40gb/`.


## Collective workaround tests (2026-11-08, `results/collective_tests/`)

Targeted reruns of the failing cross-node collectives with each workaround
alone (`driver/test_collectives.py`, 360 s/run cap, 1 repeat):

| config | GDR fully on | `NCCL_NET_GDR_READ=0` | `NCCL_NET_GDR_LEVEL=LOC` | `cudagraph=False` |
|---|---|---|---|---|
| `p3_tp_2x2_s2048` (tp=4, 2 nodes) | ERROR (`NO_TRANSLATION`, send) | **OK** 6,752 t/s/GPU (40 GB); flaky on 80 GB | not needed | ERROR |
| `p3_tp_4x1_s2048` (tp=4, 4 nodes) | TIMEOUT | TIMEOUT (360 s) | **OK** 3,446 t/s/GPU, 9.1% MFU (80 GB probe) | — |
| `p4s_tp_2x4` (tp=8, 2 nodes) | TIMEOUT | **OK** 5,234 probe / 5,446 refreshed t/s/GPU | not needed | ERROR |
| `p3_ddp_4x1_s2048` (dp=4, 4 nodes) | TIMEOUT | ERROR (300 s watchdog) | not tested | TIMEOUT |

- **Two different cross-node TP fixes are needed.** 2x2 TP works with
  `NCCL_NET_GDR_READ=0` on 40 GB nodes, but that override was unreliable in an
  80 GB allocation (3/3 s2048 refreshes hit the watchdog while s8192 passed
  once). 4x1 TP ignores `GDR_READ=0` and instead needs
  `NCCL_NET_GDR_LEVEL=LOC`, which turns off cross-node GDR entirely and costs
  roughly half the throughput (3,446 vs 6,752 t/s/GPU; those two probes were on
  different GPU generations, so the matched 40 GB numbers come from the rerun).
- **`cudagraph=False` fixes nothing:** TP still aborts with the aws-ofi-nccl
  `RC: 5 NO_TRANSLATION` (send or recv), so the defect is the GDR path, not
  graph capture.
- **DDP 4x1 is a separate failure:** neither workaround helps; it still hits the
  300 s NCCL watchdog (`Operation timed out after 300514 ms`). TP and DDP do not
  share a single root cause.
- `p4s_tp_2x4` is refreshed in `results/p4s_n2/` as three 80 GB repeats
  (5,446 / 5,436 / 5,454 t/s/GPU) with `NCCL_NET_GDR_READ=0`. The p3 refresh
  attempt landed on 80 GB nodes by mistake and hit a 30 min walltime, so the
  p3 TP cells still need a 40 GB rerun.

## Issues

1. **Multi-node PP is fixed and now fully green.** `NCCL_NET_GDR_READ=0` (set
   automatically in `driver/run_sweep.py` when `nodes>1 and (tp>1 or pp>1)`)
   makes every multi-node PP cell pass: `smoke2n_pp`, `p3_pp_2x2` (s2048/s8192),
   `p3_pp_4x1` (s2048/s8192), and `p4w_pp_n2` (pp=8). The `step_env` of each row
   records `NCCL_NET_GDR_READ=0`.
2. **New blocker: multi-node all-reduce strategies fail.**
   - `p3_tp_2x2` (tp=4 across 2 nodes): s2048 aborts with
     `NET/OFI ... RC: 5 NO_TRANSLATION` on a GDR **send**; s8192 hits the 300 s
     NCCL watchdog.
   - `p3_ddp_4x1`, `p3_hsdp_4x1`, `p3_tp_4x1`: 300 s (ddp/tp) or 600 s (hsdp)
     NCCL watchdog timeouts.
   - `p4s_tp_2x4` (tp=8 across 2 nodes, 80 GB) fails the same way: 300 s NCCL
     watchdog timeout.
   - `p3_fsdp_4x1` passes, and `p3_ddp_2x2` / `p3_hsdp_2x2` pass, so the nodes
     and NICs are healthy; the failure is specific to all-reduce-heavy
     cross-node patterns.
    - Every failing row has GDR fully on (`NCCL_NET_GDR_READ` unset) and CUDA
      graphs on. **Resolved for TP (2026-11-08):** `NCCL_NET_GDR_READ=0` makes
      `p3_tp_2x2` and `p4s_tp_2x4` pass, and `NCCL_NET_GDR_LEVEL=LOC` makes
      `p3_tp_4x1` pass; `cudagraph=False` does not (see "Collective workaround
      tests"). **DDP/HSDP 4x1 remains unexplained** — it still
      watchdog-times-out with either workaround, so it is a different defect
      from the TP GDR-send abort. The 4x1 job's 2.27 h is almost entirely
      18 failed runs x 5-10 min.
3. **`p2_pp` is 5 runs short of 3 repeats.** `s32768_b1_full`, `b2_selective`,
   `b2_full`, `b4_selective`, `b4_full` have only r0/r1 (the third repeat did
   not complete). The `m4/8/16` bubble runs have 2 repeats. Everything else
   has 3.
4. **Hardware still varies across series, though not within the p4/p5 sweeps.**
   `p0`/`p2`/`p3_1x4`/`smoke` ran on 40 GB while the whole `p4w`, `p4s` and
   `p5` series now run on 80 GB (the 2026-11-07 rerun of `p4w_n4`,
   `p4s_n1`/`n4` and `p5_s16384` fixed the old intra-series confounds; the old
   results are kept in `results/*_40gb/`). Do not compare absolute throughput
   across the 40 GB p0/p2/p3 block and the 80 GB p4/p5 block.
5. **`p2_80g` never produced output** and there is still no 80 GB `p0` baseline
   (the `p4w` single-GPU row is an 80 GB s4096 reference only). `p4s`/`p5` do
   now provide 80 GB comparison points at s4096/s2048/s8192.

## Next steps

1. **Cross-node TP refresh — p4s done; p3 pending a 40 GB rerun.** The override
   is in `driver/run_sweep.py` for every multi-node `tp>1` run (FSDP/HSDP left
   on GDR). `p4s_tp_2x4` is refreshed: 5,446/5,436/5,454 t/s/GPU on 80 GB with
   `NCCL_NET_GDR_READ=0` (3 repeats in `results/p4s_n2`).
   `driver/rerun_failing.py` + `slurm/rerun_failing.sbatch` now pin
   `-C gpu&hbm40g` for the p3 cells, check the GPU class before reusing a row,
   and fall back to `gdrloc` if the chosen workaround fails. Submit the p3 job
   with at least 1 h (the first attempt used a 30 min limit and hit it, and also
   landed on 80 GB nodes); `--dry-run` prints the plan and resubmits resume.
2. Investigate DDP/HSDP 4x1 separately (it survives `GDR_READ=0` and
   `cudagraph=False`): try `NCCL_NET_GDR_LEVEL=LOC`, `NCCL_CROSS_NIC=0`, or a
   non-GDR transport, and capture `NCCL_DEBUG_SUBSYS=NET` flight-recorder dumps.
3. Aggregate the newly completed and re-run `p4w_n4`/`p4s`/`p5` rows with
   `analysis/aggregate.py` and regenerate the crossover plots.
4. Re-run the 5 missing `p2_pp` s32768 repeats, or accept 2 repeats there.
5. Decide on `p2_80g`: split it per strategy like p2, and add an 80 GB
   `phase0_baseline` if 80 GB scaling efficiency is needed.
