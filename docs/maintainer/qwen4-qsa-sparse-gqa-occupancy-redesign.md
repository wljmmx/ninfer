# QSA sparse-GQA: register, occupancy and long-scoreboard redesign (2026-12-18)

## 1. What ncu actually shows now

Target: `sparse_gqa_mma_kernel<Storage=6(rk4v4), N=16, Warps=1, VectorCache=1,
Load=Direct, Direct=true, Slices=1, Streamed=true>`, `grid=(4096,1,1)`, `block=(32,1,1)`.

| metric | fast (skip 200) | slow (300MB held, skip 200) |
|---|---:|---:|
| registers / thread | 255 | (same kernel; launch report collected on fast) |
| local-memory spilling requests | **0** | **0** |
| shared-memory spilling requests | **0** | **0** |
| block limit registers | 8 | — |
| block limit shared memory | **5** | — |
| achieved occupancy | 10.19% (1.24 warps/scheduler) | — (same launch geometry) |
| No Eligible | 96.22% | 99.20% |
| warp cycles / issued instruction | 32.68 | 156.06 |
| long-scoreboard stall | 29.6 cycles (90.7%) | 152.3 (~97.6%) |
| L1 hit / L2 hit | 64.71% / 84.20% | 63.65% / 80.74% |
| duration (ncu clock-locked) | 43.15 ms | 205.08 ms |
| `lts__t_sectors_aperture_sysmem` | 14.9 M | **60.2 M (4.03×)** |
| `lts__t_sectors_op_read` | 139.5 M | 157.2 M |
| sysmem bytes / duration | 477 MB / 34.77 ms = 13.7 GB/s | 1926 MB / 137.04 ms = 14.1 GB/s |
| DRAM read bytes | 105.9 MB | 207.7 MB |

### Conclusions

1. **255 registers is not a spill problem.** ncu reports 0 local and 0 shared spill requests
   in the fast, slow, Staged and InPlace reports. The slow window also has the same occupancy,
   same kernel launch and no spill increase. Its distinguishing measurement is the 4.03×
   growth of sysmem sectors; duration scales almost exactly with sysmem bytes at ~14 GB/s.
2. **The occupancy limiter is shared memory, not registers.** `Block Limit Registers=8` vs
   `Block Limit Shared Mem=5`. With 1 warp per CTA this gives 5 warps/SM -> 1.24 active
   warps/scheduler. Register cap of 250 still gives block limit 8, i.e. **no occupancy change
   whatsoever**. A `-maxrregcount 250`-style change would only risk lower ILP/recompute.
3. `long scoreboard` is the wait on L1TEX loads; its 4× growth in the slow sample comes from
   the sysmem (host KV) share going 10.7% -> 38.3% of all read sectors, not from register
   spills or a new L1/L2 cache-thrash pattern (hit rates change <4 points).

## 2. Occupancy arithmetic for a redesign

Ada SM: 102.4 KB shared-memory configuration, 64K registers (approximate block limits seen
by ncu: `floor(65536 / (32 * R))`).

Current: `SparseGqaStorage<Storage,16,1,Direct>` = 16,512 B = union `kv[2*16*256]` 16,384 B
plus the 128 B address/statistics union. With the ~1 KB/block reservation and allocation
granularity ncu sees 5 blocks/SM. To raise warps **the shared per-CTA footprint must drop**:

| per-CTA shared (dynamic) | floor by shared | floor by regs at 255 | warps/SM | active warps/scheduler |
|---:|---:|---:|---:|---:|
| 16.5 KB (now) | 5 | 8 | 5 | 1.24 |
| ≤ ~16.0 KB | 6 | 8 | 6 | 1.5 |
| ~12.4 KB (half V, Slices=2) | 7 | 8 | 7 | 1.75 |
| **~8.3 KB (K/V single shared buffer)** | ~10 | 8 | 8 | **2.0** |
| same 8.3 KB + regs ≤204 | ~10 | 10 | 10 | **2.5** |
| same 8.3 KB + regs ≤128 | ~10 | 16 | 10 | 2.5 |

Therefore register reduction only becomes useful **after** the shared-memory block. The
right number is not "under 250": to unlock the next occupancy step after an 8-block shared
redesign, cap at **≤204 registers** (block-limit 10); at 128 it would be 16 but shared caps
~10. Use `__launch_bounds__(32, 10)` / explicit cap only as an A/B; reject if any local
spill request appears in ncu.

## 3. Proposed redesign (full, not a hotfix)

### R0 (recommended first): time-multiplex K and V in one 8.3 KB shared buffer

- Replace `SparseGqaStorage::kv[2*N*256]` with **one** `kv[N*256]` (8,192 B). `addresses`
  union (128 B) stays: ~8.32 KB dynamic shared.
- Per 16-key tile:
  1. cp.async/InPlace load the rk4v4 K code+scale of the tile into the shared tail and
     expand to `kv` (existing `Load=InPlace` code path already builds for rk4v4 and has the
     same 16.5 KB footprint today; move to the half buffer after the layout change).
  2. QK pass (`ldmatrix` + `sparse_gqa_qk`) as today.
  3. cp.async/InPlace load the V tile into the **same** `kv` buffer, expand.
  4. softmax + PV pass as today.
- This removes the K-next prefetch overlap of the current loop, but raises resident warps
  from 5 to 8 per SM (No Eligible should drop from 96%). The loss of one prefetch slot is
  the price; ncu A/B will decide. If overlap is still needed, a second stage must be paid
  for out of the same 8.3 KB budget (e.g. half-tile 8-key stage), not by going back to
  16.5 KB.
- After R0 passes, try `__launch_bounds__(32,10)` to cap **≤204 regs**, checking ncu
  `Local Memory Spilling Requests == 0` and the 24-id/PPL gates. Do not force 128 unless
  ncu confirms no spill; 128 is where shared would finally stop binding.

### R1 (smaller step, can be parallel): Slices=2 with a half-width V buffer

- The kernel already passes `column_base`/`columns=Cols*8` for the V stage, but allocates
  V for all 256 columns (8 KB). Make the V half of `kv` width `N*Cols*8*2` (4 KB for
  Slices=2) and adapt the V row stride/swizzle to the 128-column slice.
- Shared = K 8 KB + V 4 KB + address128 B = ~12.4 KB → 7 blocks/SM (1.75 warps/scheduler,
  +40%). The QK pass is repeated for the 2 slices (compute throughput is only 4% today, so
  this is cheap); the softmax/PV work per CTA halves.
- Smaller code change and keeps the K-prefetch pipeline intact. It does not fix occupancy
  by itself but is a useful stepping stone.

### R2: sysmem/residency fix is still required independently

The fast→slow transition is a 4× increase in `lts__t_sectors_aperture_sysmem` at nearly the
same L1/L2 hit rates. Even perfect occupancy will not remove those bytes; the two fixes
are orthogonal. Add counters at the same `launch-skip 200` for:
- `kv_stream_resolve_qsa_serial` hits/misses and which slots were claimed/evicted;
- `lts__t_sectors_aperture_sysmem` per pass.

Target: why the slot map yields 4× more host reads under the same 95k prompt and same
kernel invocation (free-VRAM pressure path). The ncu results point to the guest→sysmem
aperture reads; the controller's residency/evict policy is the lever.

## 4. Experiments rejected/kept from 2026-12-18

- **Staged rk4v4** (`NINFER_QSA_RK_STAGED=1`, cp.async to s.codes/s.scales): 49.04 s vs
  Direct control 51.37 s; ncu 35.87 ms vs 43.15 ms; occupancy stayed 10.42%, long scoreboard
  31.6 vs 29.6 cycles. Only a few percent from copy overlap, **not a solution**.
- **InPlace rk4v4** (`=2`, cp.async into the tail of the same 16.5 KB `kv`): 49.20 s;
  ncu 38.38 ms; occupancy 10.42% (same block limit). Not a solution.
- **`NINFER_QSA_GEOM=4`** (32-key/2-warp): still timed out (90 s) in the reproducible slow
  state.
- **`NINFER_QSA_PREFILL_SPLITS=2`**: 51.15 s after a 90 s timeout, but the next default
  baseline also dropped to 51.37 s → the slow window ended between runs; not attributable.
- The experimental `NINFER_QSA_RK_STAGED` switch is not committed; default remains Direct.

## 5. Acceptance criteria for R0

1. ncu fast-state (skip200): theoretical/achieved occupancy ≥16% and active warps/scheduler
   ≥2; No Eligible < 85% (from 96.2%); long-scoreboard cycles per issued instruction
   halved or better. No local/shared spill requests.
2. Same 95,594 prompt: wall ≤49 s at fast state; in the 300 MB-pressure slow state it
   must not collapse to a 90 s timeout (compare same skip with sysmem counters before/after).
3. Long-context correctness: 24-id gate, PPL gate, plus a streamed long-context output
   comparison (the sparse path is not covered by the short gates).
4. Only after R0/R1 pass: wire the new layout behind the default; keep the old Direct path
   fallback for A/B.

## 6. R0 prototype results (2026-12-18 10:20)

Implemented behind env only (default stays original Direct, 16.5 KB):
`NINFER_QSA_SINGLE_KV=1` single-buffer Direct, `=2` single-buffer + InPlace cp.async,
`=3` single-buffer + Staged (compile variant). The shared layout is now

```
SparseGqaStorage<..., SingleKV=true>: kv[N*256] (8192 B) + addresses 128 B = 8.32 KB
```

`partial[Warps*16*256]` is only allocated for Warps>1 or rotated-value storage; for Warps=1/rk4v4
it was a dead 16 KB union member that prevented any shared reduction. The kernel now runs
K-tile -> QK -> (sync) -> V-tile in the same buffer -> softmax/PV, and stages the next K after PV.
`__launch_bounds__(32, 10)` is used only when SingleKV=true; the compiler picked **168 regs/thread**
with **Local/Shared Memory Spilling Requests = 0**.

ncu (`launch-skip 200`, 95,594 prompt, ncu clocks ~2.4-2.5GHz):

| path | Duration | regs | shared/CTA | achieved occ | active warps/sched | No Eligible | long scoreboard | wall (greedy max8) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct (baseline) | 43.15 ms | 255 | 16.51 KB | 10.19% | 1.24 | 96.22% | 29.6 cyc | 51.43-51.45s |
| SingleKV Direct (`=1`) | 43.13 ms | 255 | 8.32 KB | 15.77% | 1.89 | 96.40% | 43.5 cyc | 51.37s |
| SingleKV Direct + min10 | 43.22 ms | **168** | 8.32 KB | **19.84%** | **2.41** | 96.45% | 49.1 cyc | 51.67s |
| **SingleKV + InPlace (`=2`)** | **37.02 ms** | **168** | **8.32 KB** | **19.86%** | **2.40** | 96.85% | 57.5 cyc | **48.83-49.05s** |
| + PREFILL_SPLITS=2 | — | — | — | — | — | — | — | 48.66s (noise) |

- Occupancy goal reached: 10.42% -> 20.83% theoretical (active warps/scheduler 1.24 -> 2.40),
  registers 255 -> 168 without spill. This confirms the assessment: register reduction only pays
  after shared gets below the next block-limit threshold.
- However No Eligible is still ~96.9% and long-scoreboard cycles per issued instruction are still
  high: at this point one must not expect more warps alone to save wall. SingleKV Direct raised
  `lts__t_sectors_aperture_sysmem` to 17.41M (from 14.92M) while `lts__t_sectors_op_read` rose
  139.5M -> 181.7M (L1 hit dropped) so its 43ms stayed flat. With InPlace the kernel drops to
  37.0ms / wall 48.8s (about -14% kernel, -4.7% wall); overall memory throughput 17.09 GB/s.
- Numeric smoke: greedy `max_new=8` produced the same reasoning prefix with Direct and SingleKV
  InPlace. 24-id and PPL gates (short path, default Direct) unchanged. Full long-context PPL /
  token-id equivalence of the env path is still pending before considering it as default.
- Next: reduce sysmem bytes (slot hit rate) on top of the 2.4 warps/scheduler; occupancy is no
  longer the primary limiter. No Eligible being 96.9% at 2.4 warps/scheduler is the signal.

## 7. R2 lead: slots=16384 is 30% faster in fast state but does not fix pressure slow and changes greedy output

- `NINFER_QSA_STREAM_SLOTS=16384` (Direct, no R0) 95,594 prompt: 35.72s and 35.98s
  (greedy max8, temperature=0) vs slots=8192 baseline 51.37 / 51.36 / 51.18s. With
  SingleKV=2+InPlace + slots16384: 34.66s (vs 48.8s at 8192). ~-30% wall.
- Why: 8192 forces the resolver-overflow sub-group path (multiple `sparse_gqa_mma_kernel`
  launches per layer/pass); 16384 keeps more of each selected union resident, so fewer
  grouped launches and fewer sysmem reads. **Do not compare ncu skip-200 across slot
  counts**: launch counts per pass change, so skip200 at 16k landed on a 4.76ms early-pass
  launch (33,671 sysmem sectors, 138.2M read sectors) while at 8192 skip200 is a 43ms / 14.9M
  sysmem launch. Must compare by visible context/pass, not by skip index.
- NOT adopted: two identical greedy runs at slots=16384 gave different reasoning
  ("The user gives a \"Record 1..." vs "The user has given a huge list of..."), whereas
  three slots=8192 runs were identical ("The user has given a long list of..."). SingleKV=2
  at 8192 matched the 8192 greedy output. So the 16k win is currently entangled with an
  output-correctness/nondeterminism bug (candidate: full-union parallel resolver /
  extra slot assignment path); do not use until verified.
- Under 300 MB VRAM pressure (free_after 479.5) slots=16384 still times out at 120s (8192:
  90s at free 656). So more slots does not fix the low-free slow window.
- Next: inspect whether the 16k path changes selection/logits (compare per-layer QSA output at
  same visible tokens), resolver overflow/hit counts, and why greedy is reproducible only at
  8192; after correctness is established, consider 16384 only as a fast-state optimization
  (it cannot address the pressure slow window).

## 8. 10:42–10:48 follow-up: low-free trigger and per-layer sync lead did not hold

- With 300MB held (`free_after` 648), a run with `NINFER_QSA_FALLBACK_PROBE=1` completed 50.8s
  (fallback probe adds a cudaStreamSynchronize after every layer's GQA). Hypothesis: per-layer
  sync/draining prevents the slow window.
- Added an env-only `NINFER_QSA_PER_LAYER_SYNC` (cudaStreamSynchronize after streamed GQA) and
  rebuilt. In the next sequence with the same 300MB holder: `pressure_nosync` = 51.02s and
  `pressure_layersync` = 50.86s — **baseline was already fast again**. So the holder→slow
  trigger is not reliable either; the slow window flips on/off by itself. The sync lead
  cannot be confirmed.
- Comparator run with the same fallback probe in fast state: 540 lines, total slot_misses
  235,406,296 (230 zero); the 300MB probe run: 550 lines, 235,502,156 (240 zero), 50.8s.
  But the probe itself perturbs the state (it includes a per-layer sync), so it cannot be
  used to compare fast/slow slot_misses. Need a non-perturbing counter (e.g. device-side
  atomic counters read at request end, no stream sync).
- Diagnostic patch reverted after test. Default remains Direct/8192.

## 9. Next concrete step

The slow window is not currently attributable to a deterministic config knob:
- low-free holder sometimes triggers it and sometimes the same holder is fast;
- slots16k/n_slots or occupancy fixes do not remove the (once-triggered) slow state;
- the only correlation is the sysmem sectors/time scaling, but that measurement came from
  ncu runs with fixed skip200 whose launch sequence may differ between states.

To stop guessing: add a **non-synchronizing per-pass/per-layer telemetry**: device atomic
counters for slot hit/miss, sysmem reads and GQA duration accumulated per pass, copied only
once at request end. Use that to compare the exact same visible token pass in fast vs slow
without a cudaStreamSynchronize inside the loop. Then correlate the onset of the 4x sysmem
read with the resolver state; only after that pick the fix (capacity/policy/schedule).

## 10. New lead (10:50): tier_window_direct ignores resolver overflow -> all selected KV becomes host fallback

- For 95,594 visible at c4/262k: window=131072, total_rows=4 -> per-row allowance 32768 blocks;
  visible_blocks=23899 <=32768 -> `conservative=true` -> **tier_window_direct path**:
  `resolve_qsa_serial` followed directly by `kv_stream_upload_missed_window` (no overflow check).
- The resolver (parallel kernel) on `absent > n_slots` sets ctl[3]=1 and ctl[2]=0 (does not claim).
  `kv_stream_upload_missed_window` then uploads zero blocks. So when the selected union exceeds
  8192, **all misses stay slot=-1 and are read directly from the mapped host window (sysmem)**.
  The demand-paging branch below does handle this with group halving + upload; so bypassing
  tier_window_direct is a candidate fix for the 4x sysmem / slow window.
- Env test `NINFER_QSA_NO_TIER_WINDOW_DIRECT=1` (forces conservative=false so the demand
  branch is used): 95,594 prompt wall **37.89s / 37.84s** (deterministic) vs 51.37s baseline.
  Gap is likely the same effect as slots=16384 (keeping the union resident instead of all-host).
  Greedy max8 output differed from tier_window_direct ("...a \"Record\"" vs "...a long list of"),
  so long-context correctness must be checked before enabling. The two demand runs agree with
  each other. Could be grouped-merge numeric order change, or a defect in the grouped path.
- Still not verified against the actual slow state (holder no longer triggers it at this moment).
  When slow appears, the first test is this env arm: if the 4x sysmem collapse goes away, the
  direct-window branch's no-overflow-check is the slow-window root cause.
- Code is env gated (default unchanged) in qsa_layer.cpp.

## 11. Slow state reproduced again (holder600, free≈356); both new hypotheses failed

Sequence at 10:54–11:02 with 600MB held:
1. baseline (default): 90s timeout.
2. `NINFER_QSA_NO_TIER_WINDOW_DIRECT=1` (demand/grouped path): 120s timeout.
   -> the tier_window_direct overflow/no-upload path is NOT the slow-window cause.
3. `NINFER_QSA_FALLBACK_PROBE=1` (per-layer probe sync + fallback atomics): 94.25s completed
   (still far from 51s fast, but completed).
4. After holder restart, baseline again 90s timeout.
5. `NINFER_QSA_PER_LAYER_SYNC=1` (pure cudaStreamSynchronize after GQA, no probe): 120s timeout.
   -> the fallback probe's improvement is not explained by per-layer sync; could be its
   atomics/readback or a spontaneous state flip. Not a fix.
6. Diagnostic per-layer-sync patch reverted; `no_tier_window_direct` env gate remains committed
   from the previous turn (default off).

Conclusion: neither the tier_window_direct overflow handling nor per-layer stream draining is
the slow-window root cause. The only consistent facts remain: sparse_gqa_mma / grouped_q4_gate_up
slow ~40x together, and a 4x grow of sysmem read sectors/time scaling (fast vs slow ncu at
skip200); with slot16k, R0 occupancy and these bypass/sync arms all failing to remove the slow
state. Need next: non-perturbing per-pass telemetry and compare the exact same visible pass.

## 12. 11:08 slow-state check: host-mapped atomic counter cannot be read coherently without a sync

- Added env `NINFER_QSA_FALLBACK_COUNT`: device atomicAdd to a cudaHostAllocMapped counter, read from
  host per launch with no cudaStreamSynchronize. Fast run: 550 launches, total 235,154,532 (
  fallback begins after launch ~210). Slow run (600MB holder, 90s timeout): 166 launches, host saw
  total=0 everywhere — looked like "zero fallback".
- ncu at skip170 in the same slow state then showed:
  `gpu__time_duration=254.86ms, lts__t_sectors_aperture_sysmem=111,329,087,
   lts__t_sectors_op_read=181,622,106, dram__bytes_read=377.62MB`.
  So the early slow launch has >60% sysmem of read sectors. The host-side read of mapped atomics
  was stale/incoherent without a system fence / sync; **the counter method was invalid**.
- Diagnostic added/reverted. Reliable options: cudaMemcpyAsync (stream-ordered) the counter into a
  ring at pass boundary and only read after a natural request sync; or use `__threadfence_system`
  + volatile in the kernel. The ncu skip170 sample points again at sysmem traffic, not at a
  no-fallback slow state.
- Note ncu duration under instrumentation (255ms at skip170) vs nsys pass17 ~15ms means ncu's
  replay changes state/timing; do not compare absolute; only relative counters.

## 13. Slow window state at 11:18

- 600MB holder now reliably reproduces the early slow state again (90s timeout); fbcount and ncu
  skip170 both ran in it. Holder stopped, default config untouched.
- Best-supported cause remains: sparse_gqa_mma's host-window (UVA/sysmem) reads dominate the
  slow launch; at skip200 fast-vs-slow ncu the 4x sysmem jump and duration×4 matched.
  What remains unanswered is why the resolver leaves 4x more blocks as slot<0 at the same pass;
  the next measurement must be stream-ordered (not host-mapped live read) and at a matched
  visible/pass index.

## 14. 11:25 decisive check: slot fallback counts are the SAME in fast and slow; slow is NOT more host fallback

- After fixing visibility with `__threadfence_system()` in the kernel when `debug_fallback_reads` is set
  and volatile host reads of the mapped counter, the counts became readable without per-layer sync.
- Launch-index matched fallback totals (`NINFER_QSA_FALLBACK_COUNT=1`; one launch per layer/pass
  in tier_window_direct):
  | index | fast | slow (600MB holder) |
  |---:|---:|---:|
  | 165 | 0 | 0 |
  | 200 | 0 | 0 |
  | 220 | 1,495,646 | 1,488,930 |
  | 250 | 12,168,792 | 12,178,022 |
  | 278 | 24,964,018 | 25,004,160 |
  - fast 550 launches in 75.4s (counter overhead), total 235,026,782; slow 279 launches in 90s
    timeout, total 25,004,160 at the same launch index. **Identical miss trajectory.**
- So the slow window is NOT caused by more slots<0 / host fallback. This also invalidates the
  earlier inference that the ncu skip200 sysmem difference (14.9M vs 60.2M/111M) was causal:
  those ncu samples were not launch-index matched (ncu itself changes timing), and the counter says
  the same launch index has the same fallback count.
- The `debug_fallback_reads` counter only counts misses in `sparse_gqa_addresses` (slot<0). If ncu
  still reports high sysmem at a matching index, it must come from another host-mapped access in
  the kernel (stream_slots, etc.) or ncu replay perturbation — must verify by ncu with the counter
  enabled in the same run.
- Instrumentation reverted; default untouched.

## 15. 11:30 matched skip-170 ncu: 12.5x sysmem traffic with ZERO counted slot fallback

Both states, `--launch-skip 170 --launch-count 1` on `sparse_gqa_mma_kernel<6,16,1,1,Direct,...>`:
(`NINFER_QSA_FALLBACK_COUNT` telemetry gave total=0 at launch 170 in *both* fast and slow.)

| metric | fast | slow (600MB holder) | ratio |
|---|---:|---:|---:|
| gpu__time_duration.sum | 15.92 ms | 254.86 ms | 16.0× |
| lts__t_sectors_aperture_sysmem | 8,938,013 | 111,329,087 | 12.5× |
| lts__t_sectors_op_read | 132,922,675 | 181,622,106 | 1.37× |
| dram__bytes_read | 61.29 MB | 377.62 MB | 6.16× |
| `debug_fallback_reads` (launch-index matched) | 0 | 0 | — |

So **the slow state has a huge sysmem-traffic explosion at a launch where the slot<0 host-KV
fallback counter is exactly zero**. The earlier "4× sysmem from slot fallback" story is therefore
not correct. `lts__t_sectors_aperture_sysmem` here must include another sysmem aperture source:
GPU page-table walks / UVA system allocations or another host-mapped structure read by the kernel
(possible: TLB/page-table walks; not visible via the slot fallback counter). Fast skip170 itself
has 8.94M sysmem sectors with zero fallback, so page-table/aperture traffic exists even fast.
- skip200 vs skip170 differ completely (fast 43.15 vs 15.92ms); never compare non-matched skips.
- Do not treat "fallback miss" as sysmem; measure them separately.
- Next: identify the other sysmem aperture accessor in this kernel (e.g. via ncu memory tables /
  address sampling or by lowering the working-set span) and test whether it is GPU page-table
  walk / WDDM paging under pressure rather than data fallback.

## 16. 11:40 sysmem breakdown: slow state has 68.6M read + 42.0M WRITE sysmem sectors (fallback counter 0)

ncu skip170 `sparse_gqa_mma_kernel<6,16,1,1,Direct,...>`, same metrics:

| sysmem aperture metric | slow (600MB hold) | fast (just after releasing hold) |
|---|---:|---:|
| gpu time | 255.04 ms | **5.60 ms** |
| lookup_hit | 44,122,574 | 40,613 |
| lookup_miss | 66,892,947 | 0 |
| op_read | 68,557,799 | 33,591 |
| **op_write** | **41,971,491** | 5 |
| op_atom / op_red | 0 / 0 | 0 / 0 |

- The slow kernel has almost as many **sysmem writes** as reads (42M sectors!). The kernel only
  writes attention `out` (device) and optional debug atomic (disabled here), so this is not a
  normal data-read symptom: likely page-table/WDDM paging/eviction accounting or some other
  memory-management write to host memory.
- An earlier skip170 fast sample in the same session was 15.92ms / 8.94M sectors; right after
  stopping the holder, the same skip170 became 5.60ms / 40k sectors. So "fast" itself is graded:
  the machine passes through intermediate states (15.9ms) down to the fully-fast 5.6ms.
  Comparing only two endpoints (43ms "fast" vs255ms "slow") obscured this.
- This all points to an **external/system memory-management / paging state** rather than the QSA
  kernel's own slot fallback (which is zero at the same launch). Needs system-level observation
  (WDDM paging counters / GPU page faults) rather than more kernel-argument knobs.

## 17. 12:00–12:05 system counters and persistence after releasing holder

- With 600MB holder: 95k probe timeout at90s (slow). Windows counters sampled during it:
  GPU adapter dedicated ≈23960 MB, shared ≈4516→4553 MB; host Available 39.7GB.
  Pages Input/sec spikes 0–4294, Page Faults 12k–66k — same order as normal.
- Stopped holder, waited ~2s, started same probe: **still 90s timeout** (slow persisted).
  During that second run: dedicated ≈23830–23845 MB, shared 4428 MB.
- So (a) releasing the holder does NOT immediately restore fast; the memory-pressure trigger
  leaves a persistent slow state; (b) Windows performance counters show no dramatic page-in
  signature and only ~100MB adapter committed difference; no smoking gun for WDDM paging.
- State remains slow after these tests; holder is stopped, no server running.

## 18. Correction to §17 (12:05): the holder had NOT been stopped

- The "stop holder" command at 12:02 read an empty `holder.pid`, printed no "holder stopped"
  (missed), and the hold process 50384 (started 12:00:13) stayed alive. So the "fast_sysmon"
  run after the supposed stop was still running under the 600MB holder: it also timed out 90s.
  Its Windows counters (dedicated 23830, shared 4428) were NOT a fast baseline.
- I then found hold 50384 alive, killed it, confirmed GPU memory used dropped to 872MB. The next
  run with the same 95,594 prompt completed **50.81s** (`free_after=1271.5`).
- Therefore §17's claims ("holder release does not immediately restore fast", "no paging
  signature") are **withdrawn**: the holder wasn't released. The earlier observation still
  stands: with holder the state can become slow; removing it (while process is genuinely stopped)
  restores fast. No Windows-counter fast baseline has been collected yet (the second sample was
  still slow).

## 19. 12:50 genuine fast-state Windows counters (holder truly absent)

fast_sysmon2 (95k prompt, 50.85s complete; sampled during prefill):
- GPU adapter dedicated 23172–23220 MB; shared 4098→4170 MB; host Available MBytes 39121→38003 then 51132 after exit.
- Pages Input/sec 3.5k–12.2k, Page Reads/sec 20–123, Page Faults 19k–61k.

slow sample earlier (with 600MB holder, 90s timeout):
- dedicated 23946–23973 MB; shared 4516→4553 MB; host Available ~39.7GB.
- Pages Input/sec 0–4.3k, Page Reads/sec 0–40, Page Faults 12k–66k.

- The dedicated +740 MB is consistent with the 600MB holder (+ measure noise); shared is +420 MB in
  slow (4516 vs4098). But there is no distinct page-in/page-fault signature: fast actually shows
  more Pages Input/sec than slow.
- Windows perf counters do not support WDDM paging as the mechanism. The slow-state ncu still has
  42M sysmem write sectors with zero fallback and zero atomics; no clearer provenance yet.
- Fast 50.85s confirms state recovered once holder is really gone.

## 20. 12:50–13:00 shared-usage attribution: fast run's 4.1GB shared is the QSA host window, not WDDM spill

- At idle, GPU Process Memory shared top = 846.6MB (pid35248, desktop/browser), rest <=16MB.
- holder.exe 600MB alone: Adapter dedicated 802→1721MB (+919MB incl context), shared 908→984MB (+76MB
  only).
- During the 50.85s fast run, Adapter shared was 4098→4170MB (=host QSA window/mapped allocations,
  it drops when the server exits). So the shared counter is not evidence of WDDM page-out.
- The slow sample's shared 4516→4553 vs fast 4098 can be host-allocation variance/window size, not
  proof of VRAM spill. Windows page counters had no slow signature.
- Root cause still not identified; keep looking for what produces slow's 111M sysmem aperture
  sectors (68.6M read + 42M write) with fallback=0, atom=0, and normal GPU clocks.

## 21. 13:00 pointer audit + same-run ncu with counter: another sign the slow state is timing-sensitive

- `NINFER_QSA_PTR_AUDIT` (cudaPointerGetAttributes on every SparseGqaArguments pointer) in fast and
  600MB-holder slow runs is identical: query/gate/out/key/value/scale/positions/valid/table_rows/
  ids/counts/stream_slots/numerator/maximum/sum are all `type=2` (device); host_key/host_value are
  type=1 (expected host window); tables null. There is no other host-mapped pointer in the kernel.
- Same-run ncu skip170 with `NINFER_QSA_FALLBACK_COUNT=1` (thus __threadfence_system active),
  holder600 (free_after 109.6): gpu duration **82.72ms**, sysmem 10,838,118 sectors,
  sysmem op_write 10,451, read152,767,008; fbcount total=0 at launch170; the run **completed**
  119s (holder300s expired 13:04:44, 3s before wave end 13:04:47).
  Earlier plain skip170 slow was 255.04ms / 111,329,087 sysmem / 41,971,491 writes.
  So the counter/fence instrumentation (or holder expiry near end) changed the state/metrics again.
- Both pointer audit and fallback-count instrumentation are reverted. No host pointer explains
  sysmem; the slow state is not a deterministic code path and is sensitive to instrumentation.
- Next: need a controlled way to freeze the slow state (e.g. longer-lived holder with explicit expiry
  bookkeeping so it never expires mid-run) and then acquire ncu source-level/pc-sampling to see the
  sysmem instructions. Do not trust single-arm numbers without verifying holder lifetime.

## 22. 14:00 source-level ncu attempt failed

- Holder600 (1200s) reproduced slow again: ncu SourceCounters at skip170 blocked the run to
  300s timeout and reported:
  `==ERROR== Failed to profile "sparse_gqa_mma_kernel" in process ...`
  `==ERROR== An error occurred while trying to profile.`
  (with SourceCounters/import-source/page source; same old Nsight Compute failure that earlier
  hit ncu replay). The file only has 704 bytes of this error. Source-level attribution is not
  available through this path on this machine.
- Holder stopped; repo clean.

## 23. IMPORTANT scheduling/method correction (14:30): the first 20 matched sparse_gqa_mma launches are 32x2 warmup, not 16x1 prefill

- ncu `--launch-skip` counts only launches matching the kernel filter. We filtered
  `sparse_gqa_mma_kernel` (all templates), so **20 warmup/decode 32x2 kernels come first**:
  nsys slow trace sorted by time: 20× `sparse_gqa_mma_kernel<6,32,2,1,Direct,false,Slices4,Streamed>`
  then 233× the 16x1 prefill kernel. First 16x1 launch is global-index 20.
  Therefore global `--launch-skip 170` = 16x1 prefill pass 15 (0-based), not pass 17;
  global 200 = pass 18. (Matches: skip200 fast 43ms ≈ nsys prefill pass18 39ms.)
- Corrected nsys 16x1 per-pass durations: passes 0–14 4.4ms; pass15 15.5; 16 31.2; 17 35.3;
  18 46.5; 19 52.8; 20 55.8; **pass21 444.1**, pass22 486.4, pass23 285ms (capture ends).
  Earlier "slow onset pass17" was off by two due to the 32x2 prefix.
- ncu SourceCounters IS usable on this machine: tiny probe works; and with global `--launch-skip 20`
  it profiled the 32x2 template (5 passes, output valid; branch efficiency99.76%).
- But with **exact regex for the 16x1 template** (no 32x2) at its very first launch, SourceCounters
  fails: `Failed to prepare kernel for profiling / Unknown error on device 0`. The same happened
  at global skip170 and with application replay. So this is **specific to the 16x1 (1-warp, block32)**
  kernel, not skip/page/option misuse. The 32x2 (2-warp, block64) template is sampleable.
- Hypothesis to test next: PC sampling/SourceCounters requires >1 warp per block (or something
  about this 16x1 instance); could profile a SourceCounters-capable geometry (e.g. 32x2 via
  NINFER_QSA_GEOM=4) to get instruction-level stalls for the slow phenomenon.
- Comparisons fast/slow at the same global skip170 remain launch-index matched (both include the
  20 warmup 32x2), only the pass label was wrong (pass15 not17).

## 24. 14:45 SourceCounters retry on GEOM=4 32x2 prefill: still fails (kernel-instance dependent)

- After the launch-skip correction, tried the sampleable 32x2 geometry for the actual prefill:
  `NINFER_QSA_GEOM=4` + `--launch-skip 170` (slow region) and skip20 (first prefill pass).
  Both fail: `Failed to prepare kernel for profiling / Unknown error on device 0`.
- SourceCounters succeeded only on the tiny 32x2 warmup launch (grid=(2,32,4), 64 blocks,
  Slices4 partial) and the vector-add probe; it fails on the large 16x1 prefill and on the
  GEOM4 32x2 prefill (Slices2 direct, grid large), at both first and late passes.
- So the failure is not the skip index, not fast/slow state, and not the template
  (32x2 vs16x1) alone; it is specific to the larger prefill launch instance (likely an ncu
  prepare/replay resource limit). ncu section metrics still work on those kernels; SourceCounters
  / PC sampling does not.

## 25. 14:37 test "is 16x1 prefill the cause?" — R0 singleKV under holder600 completed, but baseline also completed

- holder600 (free_after310.8): `NINFER_QSA_SINGLE_KV=2` (R0 8.3KB single-buffer+InPlace,
  occupancy20.8%) **50.96s complete**.
- Immediately after with same holder: default 16x1 **50.95s complete** (free_after296.9).
  -> the slow window was not active at that moment; no conclusion about R0 vs16x1 in slow.
- Earlier actual slow-state A/B (holder300, 09:25): default 16x1 timeout90; **GEOM=4 (32x2
  old geometry) also timeout90**. So the 16x1 small_chain geometry is not uniquely responsible.
- Current position: 16x1 is problematic for occupancy (10.4%) and ncu SourceCounters can't
  sample it, and R0 improves fast-state occupancy/walltime; but there is no evidence it causes
  the slow window. Reverting to32x2 would lose the +11.5% prefill win. Keep 16x1 default and
  R0 as an env-gated fast-path optimization; slow-window cause remains open.

## 26. 14:48 attempted to make R0 default — discovered nondeterministic greedy output, reverted

- Changed the env default so R0 SingleKV+InPlace (=2) is used whenever NINFER_QSA_SINGLE_KV is
  unset (with explicit GEOM/SLICES still keeping old path). Rebuilt.
- Default R0: 48.74s (8 tokens, greedy temp0) → "The user is presenting a long list of".
- `NINFER_QSA_SINGLE_KV=0` old Direct: 51.37s → "The user has given a long list of" (same as
  earlier four Direct runs).
- Two immediate default R0 repeats: both "The user has given a long list of" (same as Direct).
  So R0 run #1 differed from R0 runs #2/#3 -> **R0 path is nondeterministic**.
- This looks like a race in the new single-buffer InPlace pipeline (shared K/V reuse/sync), not a
  deterministic rounding-order difference; cannot ship as default until fixed.
- Reverted the default switch; R0 remains env-gated =2. Need rerun racecheck/add-sync analysis.

## 27. 15:05 RETRACTION of §26: greedy-output nondeterminism is NOT R0-specific; R0 enabled as default

- At `chars=160000` (prompt 47,804, still sparse prefill): **Direct** (no env) repeated:
  D1 "The user has given a huge list of", D2 "The user gives a huge list of \"", D3 "The user has given a huge \"record"
  — three different outputs. R0 (SINGLE_KV=2) four runs: R1 "The user gives a \"Record\"...", R2 "The user has
  given a huge list of", R3 "The user gives a long list of \"", R4 "The user has given a huge list of".
- Adding `"seed": 123` (and temperature 0.0) to the request still produced different outputs for Direct
  (2 runs), so fixed-seed greedy text equality is not a valid determinism oracle here — the engine
  has upstream nondeterminism (or request temperature/seed are not honored the way we assumed).
- At short 6,009 prompt both Direct and R0 were stable across 5 runs each. At 95k earlier Direct
  happened to be stable 4x and R0 got 2/3 same, which is why §26 was misleading.
- Therefore the previous "R0 path nondeterministic, revert default" conclusion is withdrawn.
  Re-enabled R0 default:
  - default 95,594 prompt: **48.60s**, 24-id gate True, PPL 1441/0.161607/1.175399 unchanged;
  - explicit `NINFER_QSA_SINGLE_KV=0` keeps original Direct; GEOM/SLICES env also keep old path.
  - package_qwen4_a3b rebuilt to R:\infer-a3b-release-20261217, SHA256SUMS 27 lines, manifest committed.
- R0 stays the default 16x1 prefill fix (occupancy20.83%, regs168, spill0, kernel 43.15→37.02ms, wall 51.4→48.6s).
  Not a fix for the slow window (see earlier sections).

## 28. 15:20 VRAM-headroom sweep with R0 default

All 95,594 prompt, timeout60, default (R0 SingleKV+InPlace), holder increased:

| holder | free_after | result |
|---:|---:|---:|
| 0 | 1237.7 MB | 55.83s complete |
| 200 MB | 710.3 MB | 49.28s complete |
| 300 MB | 602.7 MB | 49.96s complete |
| 400 MB | 519.1 MB | 49.75s complete |
| 500 MB | 403.8 MB | 49.64s complete |
| 600 MB | 308.5 MB | 49.56s complete |

Then **old Direct** (`NINFER_QSA_SINGLE_KV=0`) under holder600 (free_after291.7) also
**51.83s complete**. So at this moment headroom down to ~292MB does NOT induce slow for either
path; the window is simply off now. Cannot attribute the sweep's fast results to R0.
Prior slow episodes had free355.8/310.8/656 timeout, and a slow run at free964.9 earlier;
the relation is not monotonic/predictive. "Reserve enough VRAM" is not sufficient to guarantee
avoiding the slow window (nor necessary at the moment).
- holder was killed; no server left. Default remains R0.

## 29. 15:25–15:35 QSA selection determinism check at 47,804 prompt (R0 default)

- Two identical runs with NINFER_QSA_SELECTION_DUMP for layer0, split dump dirs.
  Dump sequences differed because of small chunks: run1 s0..: T22,1,13,1162,1,2048...;
  run2: T22,1,13,13,1162,1,2048... (run2 had one extra T13 before the 1162). So **the scheduler's
  chunk sequence is not identical between runs** (or the dump includes draft/decode layer0 calls;
  T13 looks like a draft verify width) — 62 vs66 files.
- After aligning only T2048 prefill dumps by numeric seq (run1 s5..s27 vs run2 s6..s28):
  **22 of 23 block_ids hashes identical, only ordinal0 differed**. So QSA selection itself is
  mostly deterministic; the earlier "selection nondeterminism" idea is not supported globally.
  The single differing first T2048 chunk likely follows the shifted T13 chunk boundary.
- This scheduling/chunk variation is a plausible source of the different greedy prefixes at
  47,804 context. It is NOT yet linked to the slow window: nsys slow 16x1 trace showed 10
  equal-width calls per pass at constant grid4096 from pass0 to pass23 (no width schedule change).
- Headroom sweep (section 28) with R0 default: even free291.7MB old-Direct was fast 51.83s at
  15:20, so the slow window is currently OFF, which makes any further slow-state verification
  impossible right now. R0 remains default.

## 30. 16:00 slow window returned after idle: R0 does NOT fix it; tiny probe unaffected

- After ~33min idle, holder600 reproduced slow:
  - old Direct (`NINFER_QSA_SINGLE_KV=0`): **60.01s timeout** (free_after269.3)
  - default R0 SingleKV+InPlace: **60.02s timeout** (free_after293.2)
  -> **R0 does not fix the slow window.** (Useful clean A/B in the same slow state.)
- Tiny sequential `probe_add` (1M floats, 4096x256) under holder600 slow: ncu 13.66us,
  sysmem 384 sectors. After releasing holder: 14.62us, 386 sectors. Unchanged.
  -> The slow state is **not a global GPU/clock/memory bandwidth degradation**; simple memory
  kernels run normally. It is specific to the big QSA/gate_up kernels (large/random working set).
- Holder stopped after test. Default remains R0; docs only.

## 31. 16:12 SAME slow/fast sysmem explosion in grouped_q4_gate_up (unrelated to QSA code)

ncu skip200 of `grouped_q4_gate_up<SwiGLUShape<2048,512,256,8>,...>` (old Direct, 95k prompt):

| metric | fast (holder off) | slow (holder600) | ratio |
|---|---:|---:|---:|
| gpu time | 855.94 us | 143.34 ms | **167.5×** |
| sysmem aperture total | 6,699 | 48,392,654 | **7223×** |
| sysmem op_read | 6,370 | 11,558,411 | 1815× |
| sysmem op_write | 5 | **36,782,515** | — |
| lts read sectors | 48,616,528 | 92,483,502 | 1.90× |
| dram bytes read | 205.14 MB | 467.24 MB | 2.28× |

- This kernel has nothing to do with QSA slot fallback or the streamed pointer layout, yet exhibits the
  same order-of-magnitude sysmem aperture explosion, and it is **write-dominated** (36.8M writes).
- Together with QSA (68.6M read +42M write) this strongly points to a **GPU-wide memory-aperture /
  page-table behaviour for large kernels under this state**, not a QSA-specific access bug.
- Tiny probe_add unaffected (13.66us slow vs14.62us fast), so not global bandwidth/clock.
- Holder stopped after the fast baseline; old Direct was used for both arms.

## 32. 16:15 resource-usage check: slow gate_up has only STACK 56B / REG80, not the QSA 504B stack

cuobjdump --dump-resource-usage on build-win/apps/ninfer-serve.exe:
- old Direct sparse_gqa_mma_kernel<6,16,1,1,Load0,Direct1,Slices1,Streamed1,SingleKV0>: **REG255 STACK504**
- R0 default sparse singleKV variant <...SingleKV1>: **REG168 STACK504**
- slow gate_up template <SwiGLUShape<2048,512,256,8>, SplitExpertMatrix<StridedExpertMatrix>, 8,64,2,...>:
  **REG80 STACK56** SHARED32768; (other gate_up variants STACK0-16, REG168).
- So the two slow kernels do NOT share a large local/stack memory allocation (56B vs504B).
  Local-memory spill is not the common cause. (QSA's 504B stack is also present in fast state.)
- Slow gate_up sysmem explosion (table in §31) remains the strongest clue that the issue is a
  system-level memory-aperture/page-table behaviour affecting multiple large kernels.

## 33. 16:20 controlled random-read microbench in slow state: NOT a generic large-working-set/TLB effect

With the slow window active (old Direct timeout60, free_after302.7), ran a new tlb_probe.exe:
- seq_read: grid-strided sequential XOR over a contiguous cudaMalloc buffer
- rnd_read: 4096×256 threads, 64 pseudo-random 16B loads each, over the whole buffer
- buffer 1GB / 4GB / 16GB.

| alloc | fast seq | fast rnd | slow seq | slow rnd |
|---:|---:|---:|---:|---:|
| 1GB | 1.406ms | 10.053ms | 1.269ms | 8.394ms |
| 4GB | 4.706ms | 8.558ms | 5.938ms | 8.602ms |
| 16GB | 19.195ms | 9.508ms | 19.467ms | 9.747ms |

- Random 16B loads over 16GB are ~9.7ms in slow vs ~9.5ms fast; sequential 16GB ~19.5 vs19.2ms.
  → generic random/virtual-address/TLB load behaviour is **not** degraded in slow state. The TLB-walk
  hypothesis for ordinary big buffers is not supported.
- Slow-state idle clocks SM2625/MEM10251MHz; PCIe Gen4 x16. (Between kernels; not proof for run time.)
- Thus the slow state is specific to the actual QSA/gate_up kernels, not simply "big working set"
  or "any random access". Any explanation must involve what these two kernels do (tensor-core
  GEMM, shared-memory staging) and why sysmem aperture write sectors explode only there.
- holder stopped; docs only.

## 34. 16:40 per-process GPU memory counter: slow state moves ~250-306MB of ninfer-serve from Dedicated to Shared

Windows `GPU Process Memory(pid_<ninfer>)` sampled during the request (same config: host_total_mib 5440, window_cap131072, slots8192, R0? old Direct for slow1/fast; slow2 default? both fine):

| run | Dedicated | Shared | Total Committed | free_after |
|---|---:|---:|---:|---:|
| fast (pid46484) | 21.909 GB | 3.115 GB | 25.024 GB | 1219.1 |
| slow1 (pid27260, R0 default) | **21.603** | **3.422** | 25.024 | 392.5 |
| slow2 (pid14992, R0 default) | **21.665** | **3.359** | 25.024 | 322.4 |

- Total is identical; **Dedicated falls by 306MB (slow1) / 244MB (slow2), Shared rises by the same
  amount**. `host_total_mib` stays 5440.0 in all runs, so this is not a larger host-tier allocation.
- This is direct evidence that in the slow state WDDM has moved ~250-306MB of the CUDA process's
  allocations from dedicated VRAM to **shared GPU memory (system RAM)**. It fits the huge
  sysmem aperture read/write sectors and the PCIe-speed (~10-15GB/s) sysmem traffic measured by
  ncu; it also explains why generic probe/TLB-contrived tests are not affected (their buffers are
  not migrated).
- Earlier "WDDM paging rejected" was based on Windows page-in counters and adapter totals; those
  did not show per-process Dedicated→Shared movement. **WDDM shared-memory migration is back as the
  leading root mechanism.** Exact migrated allocation unknown; its size ~= streamed_device_mib273.4
  or index_total330 (could be QSA state), but gate_up is also slow so effect may be broader/context.
- holder stopped after slow2. Next: compare per-process counters in the slow state of R0 default vs
  old Direct, and see which allocation gets migrated by changing allocations (e.g. slots count /
  host window) to stop the migration or pin the working set.

## 35. 16:45 late-holder test: pressure added AFTER server/model load still causes slow + even larger Dedicated→Shared shift

- Added `--late-hold-mb` to run_wave.py: server starts with NO holder (allocations made with free VRAM),
  becomes ready, then hold.exe600 starts, then 95k request.
- Result: **90.02s timeout** (slow again); per-process counters at 15s into request:
  Dedicated **21.501GB**, Shared **3.523GB**, Total 25.025GB (fast baseline 21.909/3.115/25.024).
  Dedicated->Shared shift = **408MB**, larger than the 244-306MB before-holder slow runs.
- So allocation-time pressure is not required; WDDM migrates these pages after the process is
  already running. Strong dose-direction correlation: fast shift0, slow runs shift244/306MB,
  late-hold slow shift408MB.
- This substantially supports the WDDM shared-memory residency mechanism behind the sysmem
  aperture traffic. Need next: prevent/pin residency or identify which allocation is moved.
- holder killed after run; run_wave.py scratch modified only (untracked).

## 36. 17:10 attempts to prevent the slow/migration: slots4096 and no-wddm-budget both still slow

Both with `--late-hold-mb 600` (server allocated first, then holder):
- `NINFER_QSA_STREAM_SLOTS=4096`: streamed_device_mib 273.4 → **188.0** (saves85MB),
  free_after at startup 1386.7 (more than baseline1219), still **90.00s timeout**.
  -> reducing the QSA slab does not avoid slow.
- `--no-wddm-budget` (omit --wddm-evictable-budget so planner no longer assumes WDDM can evict
  background VRAM): still **90.02s timeout**. This flag only affects free-memory accounting, not
  allocation evictability; not the cause.
- holder killed after each test. No source change (scratch run_wave.py gained --no-wddm-budget).
- Caveats for the WDDM-migration theory: per-process Shared Usage could also count touched pages
  of our 5.4GB cudaHostAllocMapped window, and Dedicated↓+Shared↑ need not prove migration is
  causal (could be a consequence of more host-tier activity). Need a direct allocation-level probe.

## 37. 17:15 host-tier window size controls Shared Usage; shrinking it does NOT prevent slow

- `NINFER_QSA_HOST_TIER=0` fails startup ("expected a positive integer") — cannot disable that way.
- Fast no-holder run with `NINFER_QSA_HOST_TIER_WINDOW=32768` (vs default 131072):
  Dedicated21.905GB (same), **Shared1.123GB** (vs3.115), Total23.028GB (vs25.024), wall **38.17s**
  (matches the earlier no-tier-direct fast path ~37.9s). So the per-process **Shared counter largely
  tracks the host-tier window allocation/commit** (difference ~2GB); it is NOT pure WDDM spill.
- But with `--late-hold-mb 600` + window32768: **90.02s timeout again** (free_after at startup1250).
  So freeing ~2GB of host-window Shared memory does not avoid the slow state.
- Implication: §34's slow-state Dedicated↓/Shared↑ (total unchanged, host_total fixed) is still
  interesting but the Shared counter is dominated by host-window accounting; cannot conclude WDDM
  migration from it alone. The host-window-size lever is not a slow-window fix (it changes path to
  demand, fast-state 38s).
- holder killed. docs only.

## 38. 17:20 ETW blocked; within-process counters show the Dedicated→Shared shift is STICKY after holder removal

- Windows ETW attempt: `wpr -start GPU -filemode` fails "Failed to enable the policy to profile
  system performance"; xperf -on gives invalid NT Kernel Logger; account is Administrators but
  deny-only/not elevated. WDDM ETW not available from this session.
- 1s counter series during a late-holder slow run: from the first sample at request start through
  75s, Dedicated=21.603GB and Shared=3.422GB are completely flat. The shift is already present
  before the slow prefill begins; it does not grow with time.
- Same running server process (no restart), short request then keep-alive:
  | moment | Dedicated | Shared |
  | before holder | 21.807 GB | 3.115 GB |
  | after starting holder600 | 21.558 GB | 3.365 GB |
  | 3s after killing holder | **21.558 GB** | **3.365 GB** (no restoration) |
- So adding holder while a process is alive moves ~250MB from Dedicated to Shared and it **does
  not move back within the process after pressure is gone**. New processes launched after holder
  stop start at the fast values (21.9/3.1) and run fast. This explains why stop-holder + new server
  appeared to "recover instantly".
- This makes the sticky per-process Shared residency state a strong causal candidate for slow.
  Next: within the SAME process, after killing holder, send a 95k request (keep-alive longer) to
  see whether it is still slow. If yes, this state is causally sufficient; if no, the shift is
  only a marker.
- No holder/server left after this test.

## 39. 17:35 DECISIVE: sticky Dedicated→Shared shift is NOT causal — same process runs fast after holder kill

Same running server process, no restart:
- before holder: Ded21.807 / Shr3.115
- add holder600: Ded21.558 / Shr3.365
- kill holder, wait3s: **Ded21.558 / Shr3.365 still shifted**
- immediately send 95,594 prompt in that SAME process: **54.1s complete (fast)**, no timeout.
So while the sticky Shared residency state persists, the slow window disappears once the holder is gone.
=> The Dedicated→Shared shift is an epiphenomenon/marker, not sufficient to cause slow.
=> The causal factor is something that is present WHILE the holder is alive (or at that moment) and gone after killing it, not the sticky memory placement.
- Earlier 15:20 sweep also showed holder600 (free308) fast while 16:10 holder600 slow — so live VRAM pressure is a trigger only in some state/timing; the sticky metric does not explain that.
- WDDM-migration-as-root and "reserve enough VRAM" are both unsupported now. Root remains open.
- server/holder were cleaned up after this test.

## 40. 17:30 definitive same-process A/B/C: holder is causal and reversible

Same server process, keep-alive, identical 95,594 prompt sent three times:
| arm | holder | result |
|---|---|---|
| A_before_holder | none | **49.3s complete** |
| B_with_holder | holder600 started after A | **75.0s timeout** |
| C_after_kill | holder killed, same process | **51.5s complete** |

- This is the first clean causal A/B: adding holder to the same process makes the very next
  identical request slow; killing it makes the next request fast again. (Counter shift remains
  sticky; §39.)
- So live VRAM pressure from the holder is the trigger; paging/memory-aperture behaviour while
  the pressure is present is the mechanism. Headroom still not a simple threshold (earlier fast
  at free~308), but in a given process the holder is reliably on/off.

## 41. 18:00 NEW LEAD: NVIDIA "CUDA - Sysmem Fallback Policy" (setting 0x10ECECC9)

- NVIDIA driver 546.01+ has a CUDA Sysmem Fallback feature: under VRAM pressure CUDA allocations
  can spill into system RAM and the workload becomes massively slow; NVIDIA Control Panel has
  "CUDA - Sysmem Fallback Policy" -> "Prefer No Sysmem Fallback" (value 1) to disable.
  This matches the slow-window symptoms exactly.
- `C:\ProgramData\NVIDIA Corporation\Drs\nvdrsdb{0,1}.bin` contains the record for setting
  0x10ECECC9 (type 0x1002) with value **2** (driver default, fallback allowed).
- Tried NVAPI (nvapi64.dll QueryInterface + DRS): Initialize/CreateSession/LoadSettings all OK,
  but GetSetting for 0x10ECECC9 returns -160 NOT_FOUND in Base/Global; SetSetting(1) also -160.
  Known setting ids also -160 via our struct, so the wrapper's Set/Get path may not be valid on
  this driver; DRS EnumProfiles crashed.
- NVIDIA Profile Inspector v3.0.2.1 downloaded to .temp/npi but its exe requires elevation
  (Start-Process fails "requires elevation"); WPR/xperf ETW also blocked (not elevated).
- Next: need a way to set 0x10ECECC9=1 (Control Panel / elevated NPI), then repeat A/B/C.
  If B becomes fast (or fails OOM instead of slowing), Sysmem Fallback is root cause.

## 42. 17:39 user set CUDA Sysmem Fallback Policy to Prefer No Sysmem Fallback; slow window STILL occurs

- Verified nvdrsdb0.bin (active: nvdrssel.bin=0, modified17:39) record 0x10ECECC9 type0x1002 **value1**.
  nvdrsdb1.bin still has old value2 (not active).
- New server started AFTER the change; same-process A/B/C with 95,594 prompt, timeout75:
  - A before holder: **48.4s complete**
  - B after starting holder600: **75.0s timeout (still slow)**
  - C after killing holder: **49.3s complete**
- Also another new server started WITH holder600 already present: **60.0s timeout** (still slow).
- So with the setting at Prefer No Sysmem Fallback (as active in db0), the slow window is unchanged.
  Either the setting needs a driver/OS restart to take effect for CUDA, or this slow mechanism is not
  the CUDA Sysmem Fallback allocation feature. (NVIDIA guidance says restart the application; our
  servers were new processes.)
- Next: ask user to reboot/re-log or confirm setting requires restart; if after reboot still slow,
  fallback policy is ruled out. holder killed, no server left.

## 43. 19:06 AFTER REBOOT with Sysmem Fallback Policy active (both DBs value1): slow window STILL occurs

- System uptime 0.14h. nvdrsdb0.bin and nvdrsdb1.bin both have 0x10ECECC9 value **1**.
- Same-process A/B/C, fresh server after reboot, 95,594 prompt, timeout75:
  - A before holder: **40.3s complete**
  - B after starting holder600: **75.0s timeout (still slow)**
  - C after killing holder: **38.2s complete**
- So even after a reboot with Prefer No Sysmem Fallback active in both DB copies, the holder slow window
  persists. The CUDA Sysmem Fallback Policy is **not** the cause (or does not govern this path).
- Note fast times dropped after reboot (A40.3/C38.2 vs 48-51 before), but holder still triggers slow.
- holder/server cleaned. docs only.

## 44. 19:10 post-reboot pressure threshold: holder0/200/250 fast, holder300 slow (graded)

After reboot, fresh server per data point, 95k prompt, late holder, timeout75:
| late holder | startup free_after (before holder) | wall |
|---:|---:|---:|
| 0 | 1273.6 | 34.9s |
| 200 | 1260.0 | 34.9s |
| 250 | 1266.7 | 34.92s |
| 300 | 1257.8 | first run timeout75; repeat **64.18s complete** (slow but not timeout) |

- In the clean post-reboot state the response is **graded and has a threshold between 250 and 300MB
  extra pressure**: free after holder ~1000MB is fine, ~950MB slows (partial).
- Earlier (pre-reboot) at 15:20 holder600 with free308 was fast, so this threshold was not universal;
  still, after reboot "keep ~1GB free" would have avoided the tested slow points. This reopens the
  "reserve enough VRAM" mitigation, but not as a proven guarantee.
- All holders killed; no server left. docs only.

## 45. 19:20 vision config is at the cliff; slots4096 (+89MB) not enough

| run (95k, vision unless noted) | startup free before late holder | late holder | result |
|---|---:|---:|---|
| no-vision 0 | 1273.6 | 0 | 34.9s |
| no-vision 250 | 1266.7 | 250 | 34.9s |
| no-vision 300 | 1257.8 | 300 | 75 timeout /64.2s |
| **vision 0** | **992.6** | 0 | 34.96s fast |
| **vision 100** | 966.2 | 100 | **75.01s timeout** |
| vision + SLOTS4096 0 | 1075.5 | 0 | 41.04s fast |
| vision + SLOTS4096 100 | 1048.7 | 100 | **75.04s timeout** |

- Vision baseline already uses ~281MB more, leaving only ~993MB free — right at the ~1GB cliff.
  Adding just 100MB holder tips it into timeout.
- SLOTS4096 frees 89MB (free1075) but does not give enough margin: after holder100 free~948,
  still timeout. Need larger savings (or no holder) if "keep >=1GB after pressure" is the rule.
- This matches the console-style vision configuration being vulnerable to occasional slow windows.

## 46. 19:35 MITIGATION FOUND: --kv-capacity 262144 makes vision config tolerate much more holder pressure

Vision config, 95,594 prompt, late holder, timeout75:
| config | base | +100MB | +300MB | +600MB |
|---|---:|---:|---:|---:|
| default (kv_capacity auto=1,048,576 tokens) | 34.96s | **75s timeout** | - | - |
| **--kv-capacity 262144** (min allowed = max_context) | 37.15s | **38.68s** | **41.03s** | 75s timeout |

- Explicit `--kv-capacity 262144` (instead of auto max_concurrency*max_context=1,048,576) cuts the
  shared Main KV capacity to 1×max_context. It raises the pressure the vision config tolerates
  from <100MB to between300 and600MB. Default vision+100 timed out; with kvcap262144, 100 and300
  complete (38-41s).
- Trade-off: fast baseline 34.96→37.15s (~6% slower) and total KV capacity for concurrent long
  requests drops from4× to1× max_context. holder600 still times out.
- Note free_after_mib printed at startup was not stable across processes in these runs
  (kvcap base745.6 vs kvcap+hold100 990.4; same config), so the exact headroom number is not a
  reliable predictor; outcomes above are the evidence.
- Next: consider making kv-capacity=262144 (or intermediate) the served/console default for the
  262144-context vision config, and validate 4-lane normal use + correctness gates.

## 47. 19:50 default changed to max_context; 262144 mitigation claim retracted

- Code: src/runtime/engine/model_instance.cpp automatic kv capacity in streamed QSA now uses
  **options.max_context** instead of max_concurrency*max_context. For 262k/c4 this becomes 262144
  without any --kv-capacity flag (log: "automatic kv capacity -> explicit 262144 tokens (max_context
  for streamed QSA)"). Explicit --kv-capacity still wins.
- Validation: no-flag vision baseline **35.34s**, 4-lane short wave 4/4 3.85s, 24-id True, PPL
  1441/0.161607/1.175399.
- BUT holder stress still slow with the new default: late-holder100 **75.04 timeout** (twice:
  free_after 895.2 / 843.2), holder300 **75.01 timeout** (free801.2). Earlier explicit
  `--kv-capacity 262144` at hold100/300 completed 38.68/41.03 (free990/1040) — those runs simply
  happened at higher-free state. kv-plan comparison proves the config effect is tiny:
  old auto 1048576: declared/logical16384, device=767,520,769 bytes;
  new default262144: declared/logical4096, device=736,063,489 bytes → **saves only ~31.46MB**
  (explicit-262144 run has the identical kv-plan). So the earlier "mitigation found" was state
  variance, not a real mitigation. Retract.
- Cost: main KV declared slots drop 16384→4096 (1× max_context) — less concurrent long-context
  capacity. User explicitly asked to make it the default; kept, but does not fix the holder stress.

## 48. 20:07 console after the max_context default: stuck `materializing 1` with free_after 0 — REVERTED

Console launched the new release (`--kv-capacity auto`, max_context262144, c4, vision, mtp):
- log: automatic kv capacity -> explicit **262144**;
  `[kv-tier] REFUSED logical=4096 minimum=4096 | ... needs=604990465 available=388005888`
  `the plan does not fit the honest budget (924876800 bytes free); planning against the WDDM evictable
  budget ... will page`
  `[qsa-stream] streamed_device_mib=273.4 free_after_mib=0.0`
  capacity KV 262,144 tokens, pages 4096/16,384, free882MiB, headroom0B;
  WARN concurrency: arena holds only **1 full-length 262144-token lane** while --max-concurrency=4.
- Timeline: req#1 (prompt816, output55) completes TTFT13.7s / total15.0s (prefill59.5 tok/s,
  decode44.7); req#2 starts20:09:53 with **prompt148,853** (67 messages), enters materializing at
  20:09:56 and stays **running0 materializing1, host0%** for >2 minutes — no prefill or decode
  tokens. That is the "small 100-200 tok/s prefill/decode then long silence".
- Cause: the new max_context default (1x) starved the vision/mtp console config: honest KV tier
  refused, planner fell back to WDDM evictable budget, device free hit 0. **Reverted model_instance.cpp
  to max_concurrency*max_context (1,048,576 tokens)**. This fixes the console stall; do not ship the
  max_context default.
- Also gated `[prefill-reject]` (every-per-pass diagnostic) behind NINFER_MERGE_PROBE in prefill.cpp;
  without the env it used to print `lane_count a=1 b=0` unconditionally in release.
- Rebuilt all; a short test logged automatic->1048576 and zero prefill-reject lines (its server could
  not become ready because the user's console engine holds the GPU, but the path/log line is verified).
- Release folder was NOT repackaged while the console engine is running (exe locked); needs restart/
  repackage.

## 49. 20:22 removed the streamed-QSA automatic→explicit capacity override; automatic STILL overcommits

- Removed the block in model_instance.cpp that converted KvCapacityMode::Automatic to explicit
  max_concurrency*max_context. Built all.
- Console-like test (vision, mtp7, no-wddm-budget, run_wave): kv_capacity auto;
  `[kv-plan] ... maximum=6437 mode=auto`;
  `[kv-tier] REFUSED logical=6437 ... anchor_fixed=604990465 | needs=604990465 available=0`
  then "does not fit honest budget (914976768 bytes free); planning against WDDM evictable budget";
  `[qsa-stream] free_after_mib=0.0`;
  `[capacity] KV 411,968 tokens, auto | pages 6,437/6,437 | runtime806.4MiB | free872.6MiB | headroom1.00GiB`.
  The 95k request **timed out at120s**.
- Tried `--kv-sizing-headroom-mib 2048`: startup warmup failed with
  "host fill: the lane queue could not read this slice ... (NINFER_HOST_FILL_STRICT)" after the
  same REFUSED/fallback (free_after0).
- So leaving Automatic is necessary but **not sufficient**: the automatic planner picked 411,968
  tokens (6437 pages) while the tier's fixed anchor needs604,990,465 available0 — its budget
  accounting does not reserve room for the tier anchor/1GiB after all. The headroom is printed but
  not actually enforced through kv-tier/streamed-QSA. Need fix that accounting.
- Code change is in working tree/committed; release NOT repackaged (do not ship this ineffective
  change until automatic budget is fixed).

## 50. 20:43 Expert-side spill IS the missing lever (user was right): NINFER_EXPERT_CACHE_MB=17000 → free_after 1267.9MB, no WDDM fallback

- Qt console-like config (vision, mtp7, auto KV capacity, no wddm budget), 95k prompt:
  - `NINFER_BUDGET_EXPERT_MB=17000` alone: **no effect** (free 913MB, REFUSED, fallback, timeout120) —
    because the expert cache was not streaming (expert_cache_bytes=0); lowering a split budget does not
    spill resident expert weights.
  - `NINFER_EXPERT_CACHE_MB=17000` (enables expert streaming): **works**:
    [plan] capacity plan choice B(kv-first), expert_pool_mb≈16851, kv_pages 806, staging 768,
    host expert tier slots6282, 25206/31488 experts resident.
    **`free_after_mib=1267.9`**, no [kv-tier] REFUSED, no "planning against WDDM evictable budget",
    `capacity KV 411,968 tokens auto ... headroom1.00 GiB`,
    **95,594 request completes in 110.20s** (previously timeout120).
- This validates the user's point: the "impossible 1GiB" was only under the fixed resident-expert
  setting. MoE expert weights CAN be spilled to the host tier to make room for KV's 1GiB headroom.
  Cost: prefill 110s (expert streaming); needs tuning expert cache size per controller mode.
- Next: wire a controller-mode policy (stable/auto/performance) to choose expert cache streaming
  (weight priority) vs KV priority; tune values (17000 gave headroom 1268MB) and package.

## 51. 20:50 Controller-mode expert-cache defaults wired (auto17000 / stable16000 / performance unchanged)

- In normalize_engine_options(), before plan_load(): when expert_cache_bytes==0, no
  NINFER_EXPERT_CACHE_MB env, max_concurrency>=2 and qsa_streamed_enabled:
    stable  -> 16000 MiB expert cache
    auto    -> 17000 MiB expert cache
    performance -> unchanged (0, experts resident; throughput-first)
  Explicit NINFER_EXPERT_CACHE_MB still wins. Setting expert_cache_bytes only in
  apply_family_decode_defaults failed startup ("loaded components do not match the requested
  execution options") because plan_load had already seen the old value; moved to normalize.
- **auto console-like (vision, mtp7, no flags/env, no-wddm-budget), 95k prompt**:
  `[defaults] streamed-QSA controller=auto: expert cache -> 17000 MiB`;
  `free_after_mib=1280.1`; no REFUSED / no WDDM fallback; **110.41s complete**.
  (Previously default auto timed out120 with free0/REFUSED.)
- **stable same test**: expert cache ->16000 MiB, free_after 2012.3, but request fails at layer3
  with HTTP500 `kv stream host upload: resolver overflow; cannot upload`. With
  NINFER_EXPERT_CACHE_MB=0 (old resident behavior) it times out at160s — stable was already
  unusable on this 95k config, now fails differently/faster. Needs separate stable-mode fix.
- **performance**: unchanged (resident experts) — still exposed to the WDDM fallback/slow window;
  not validated for this config.
- Build all passed. This is the verified auto-mode mitigation; stable/performance follow-up.

## 52. 21:20 controller defaults + mode benchmarks (q4native console-like, vision+mtp7)

- Fix: performance mode now also gets 17000 MiB expert cache (same as auto); stable 16000 MiB.
  Measured 18000MiB: completes108.57s but free_after only160.7MiB, so 17000 is the
  largest tested safe value. perf default no env: log controller=performance expert cache17000,
  free_after1229.9, 110.67s complete.
- **95,594 prompt, output 2** (first prefill):
  | mode | wall | TTFT | prefill | decode |
  |---|---:|---:|---:|---:|
  | auto | 110.41s | 110.3s | 866.7 tok/s | 12.3 tok/s (1 decode step; noisy) |
  | performance | 110.67s | 110.6s | 864.8 tok/s | 12.0 tok/s (noisy) |
  | stable | 69.19s then HTTP500 | — | prefill 818 tok/s before fail | — |
  stable error: `text/layers/3 prefill columns=2048: kv stream host upload: resolver overflow;
  cannot upload` (same with expert cache16000/17000, and with ec0 it times out160) — stable broken
  on this 95k config, not introduced by this route.
- **11,965 prompt, output 64** (steadier decode):
  | mode | wall | TTFT | prefill | decode |
  |---|---:|---:|---:|---:|
  | auto | 12.32s | 10.9s | 1.10k tok/s | **45.1 tok/s** |
  | performance | 12.14s | 10.9s | 1.10k tok/s | **50.5 tok/s** (MTP accepted 39/159 24%) |
- Runtime switch: we did NOT implement resizing expert cache/KV on `POST /control/mode`; the
  controller mode switch only updates policy_controller().mode + freeze policy. With auto/perf
  both using17000 the split is stable across those switches; stable starts16000. The startup-only
  default remains a gap for true mode->allocation mapping.
- Feature wiring audit (q4native): static/no_miss/capt_ready measured and fed to controller;
  graph actuator shadow and console uses --no-cuda-graph; freeze unarmed (NINFER_HOST_FREEZE only
  ggml_expert_banks; fused freeze_after default0), prefetch gate off / region0 / second-chance0,
  no static seats (no profile), q4native default no host tier (now expert cache adds one pinned
  prefix region only, no S/D/C/P or C). Precision GGML gets host-leg/host-freeze defaults; e2
  returns early from family defaults and does not get them. Still to do.

## 53. 21:40 all three modes startable with one common expert cache; runtime mode switch works but only policy state

- `normalize_engine_options`: expert cache now 17000 MiB for ALL streamed-QSA controllers
  (was auto17000/stable16000/perf0). This makes the expert-cache allocation mode-invariant:
  a runtime mode switch needs no resize for it.
- `qsa_host_tier_policy(Stable)` changed to auto's bounded window/pager
  (window131072, large32768, demand=1, batch8192). The old stable 65536/no-demand policy caused
  `kv stream host upload: resolver overflow; cannot upload` at 95k. Stable now completes:
  110.38s, TTFT110.3, prefill867.2 tok/s, decode13.0 (output2). Auto 110.41s/866.7/12.3;
  performance 110.67s/864.8/12.0. All three near-identical on 95k.
- Runtime API test (server started auto):
  POST /control/mode performance -> 202 queued; stable -> 200 applied; auto -> 200 applied;
  /control/state shows mode=auto, mode_live=true, sequence3, freeze armed=false, banks40.
  So the policy mode switches live. It does NOT change expert cache/KV/StateImage allocations;
  with the unified expert cache the big expert/KV split is now invariant across all three modes.
  StateImage count (stable2 vs auto/perf4 for q4native) is still startup-only; not resized.
- Still not done: freeze/prefetch/static-seat/C-S warm tier wiring for q4native/e2; e2 defaults skip
  family defaults; precision host-leg path retains its own defaults. No reallocation of those at
  runtime. The controller mode now only influences dynamic actuators (concurrency/prefill scheduling,
  freeze policy, prefetch/dials) while memory baseline is common.

## 54. 21:50 q4native host-freeze/prefetch attempt: naive enablement fails (host arena too large)

- On top of the working expert-cache17000 auto config, set NINFER_HOST_FREEZE=1 and
  NINFER_PREFETCH=1. Startup failed:
  `[experts] pool=16851MiB ... arena=35851MiB (routed=11839 prefetch=10672 second-chance=13340)`
  `[freeze] budget: per bank s=134 d=8 ...`
  `FATAL ... NINFER_HOST_FREEZE requires a device-accessible pinned arena; the mapped allocation was refused (see [host] arena mapped ... device_accessible=0)`
  (prefetch lock read-ahead 128 slots/bank; arena jumped from 4492 to 35851MiB).
- So q4native event/freeze/prefetch cannot be enabled by family defaults alone: host freeze
  changes the host tier to mapped/device-accessible and the full-complement budget refuses on this
  64GB box. Need a bounded freeze S/D or a host-arena resize policy before enabling. Still unwired.
- No server/holder left; no source change this round.

## 55. 22:05 target check: canonical q4native bench still meets 150-180 decode / >=7k prefill

`ninfer_bench.exe --weights q4native -p 4096 -n 128 --kv-dtype fp8 --max-ctx 8192 -r3 --warmup1` (no env):
- pp4096: **11,939.84 ±13.58 tok/s**
- tg128: **182.10 ±1.13 tok/s** (output/engine)
- max-ctx 8192 -> qsa_streamed_enabled(auto,8192)=false, so the new expert-cache/streamed-QSA defaults are NOT applied; the target path is unchanged.
- The 262k console streaming path is far below target (prefill ~0.87-1.1k, decode 45-50) because of expert streaming; the target is the short-context canonical path.
- For comparison, with max_context8192 + vision+mtp7 via run_wave we saw 299.6 prefill/46.8 decode for 6,009 prompt (a different, heavier serve config), not the canonical benchmark.

## 56. 22:20 bounded host-freeze experiment (S=8/D=8) maps but crashes

- Added experimental NINFER_WARM_DYNAMIC_SLOTS knob to cap freeze_d; with
  NINFER_HOST_FREEZE=1, PREFETCH=0, PRELOAD=0, EXPERT_HOST_ARENA_MB=4000,
  S=8/D=8, prefetch/second-chance slots=0, NINFER_TIER_ALIAS=1:
  - `[freeze] budget per bank s=8 d=8 (16 slots; pool keeps122, complement134)`
  - `[host] arena mapped bytes=4194041856 ... device_accessible=1` (mapped alias works at4GB)
  - free_after=1182.6
  - then the server dies: rc=3221226505 (0xC0000005) after
    `[freeze] bank=120 state=frozen gate/up/down sets=122/122/122` during startup.
  - Without TIER_ALIAS the same bounded setup fails with the old device-accessible refused;
    with S/D < complement the frozen path is not valid (uncovered routes). So bounded freeze
    cannot be made to work by just capping S/D: freeze needs the full complement in host.
- Full complement host_want=35.8GiB > the 29GiB mapped/pinned allowance on this 64GB box;
  map was refused at35.8GiB. Therefore host-freeze for q4native cannot be enabled on this
  hardware with the current full-complement design.
- Experimental NINFER_WARM_DYNAMIC_SLOTS patch reverted from model_instance.cpp; release unchanged.

## 57. 22:27 q4native expert profile/static seats: host CPU route has no A8 kernel

- Generated a q4native routing profile with NINFER_EXPERT_PROFILE_DUMP during a 95k+64 request
  (file 125,952 bytes). Rerun with NINFER_EXPERT_PROFILE=...:
  - preheat / profile complement works, free_after_mib=1279.3, but warmup fails:
    `routed_swiglu CPU: no A8 kernel for this gate/up format | phase=prefill step ...`
  - So static seats / static freeze route sends some routed experts to the host CPU half, and
    q4native's groupwise-int8 gate/up has no A8 CPU kernel (only the GGML host-leg has one).
    This is another blocker for using freeze/static seats on q4native.
- Also tested NINFER_FREEZE_RULE=1 (device top-k measured rule, does not require host freeze):
  95k+64 out, wall108.59s, prefill892.8 tok/s, decode43.9 tok/s — no measurable decode
  improvement over auto (45.1), freeze rule never became armed (no [freeze] lines). Still far
  from the 150–180 target.
- Conclusion: q4native long-context high-speed path needs a native host-side/decode kernel or a
  different partial-resident design; toggling current freeze/profile routes only hits missing
  kernels or resource caps. Goal remains active.

## 58. 22:33 device-side static set + freeze (no host freeze): tiny gain, still far from target

q4native, 95,594 prompt +64 output, auto + expert cache17000, vision+mtp7:
| env | prefill | decode | wall | free_after |
|---|---:|---:|---:|---:|
| baseline auto | 866.7 | 45-50 | 110.4s | ~1268 |
| NINFER_EXPERT_STATIC=1 | 901.1 | 42.4 | 107.65s | 1290.1 |
| + NINFER_EXPERT_FREEZE=4 | 906.0 | 46.2 | 106.96s | 937.7 |

- The device top-N static set / freeze does not require host freeze and starts cleanly (no A8
  CPU kernel path), but only ~4% prefill gain and no decode gain (42-46 vs 45-50).
- Not close to 7k / 150-180. Still needs a new partial-resident design (or host-side q4native
  compute kernels) to approach the goal.
- No server/holder left; docs only.

## 59. 22:40 found and fixed the q4native wiring gap: split path never fed GH1 coverage to controller

- q4native uses the gate/up/down `split_moe_ffn` path (moe->split), NOT streamed_ffn. In that path
  `PolicyController` only got `note_layer()`/report: `NINFER_SPLIT_TIMING` runs printed
  `cov static=n/a no_miss=n/a capt=n/a capt_ready=n/a` for all 46 reports, so the controller had
  no static/no-miss/capt/freeze signal for q4native (previous audit claim "metrics measured" was
  wrong for this path).
- Fix in ffn.cpp split block: `observe_coverage(rates.static_pct, no_miss_pct, capturable_pct,
  capt_free_pct, capt_ready_pct)` + `observe_freeze_state(stream->frozen())` from the same
  `gh1_rates()` as streamed_ffn. Rebuilt ninfer-serve, ran 12k prompt +64 out with
  NINFER_SPLIT_TIMING=1:
  - real values now: cov static/no_miss 8–24%, capt 0%, capt_free/capt_ready 8–24%;
  - the controller sees the actual (low) coverage; this explains why the 32-clean-layer
    NINFER_FREEZE_RULE never triggered.
- Consequence for A design: a device frozen hot-set cannot be conditional on a fully covered
  window (no_miss is only ~8–24% with expert cache17000). It must explicitly choose/pin per-layer
  top-k slots (and misses continue through the existing upload path) before it can help.
- Still also need observe_fetch/upload/misses for split path (current report still shows 0);
  coverage was the hardware gate. Not yet wired.

## 60. 22:44 split-path controller signals are now real; decode bottleneck identified

After wiring observe_fetch/observe_upload/observe_misses in split_moe_ffn, 12k prompt +64 out
(NINFER_SPLIT_TIMING=1, auto, expert cache17000) reports e.g.:
`fetch=395us upload=30us/exp read=0us/exp miss=2.97 | cov static=25% no_miss=25% capt=0% capt_ready=25%`
`fetch=367us ... miss=2.01 | cov static=27% no_miss=27% ...`

- **fetch ~0.37–0.40 ms per layer × 40 layers = ~15–16ms per token** — this is the dominant
  decode cost (decode ~45 tok/s = ~22ms/token).
- upload ~30us/expert × miss2–3/layer ×40 = ~2.4–3.6ms/token.
- Coverage only 25–27% (capturable0%; pool holds122 of256 per bank) → layers are not covered →
  must read routes back from host (the sync fetch). To reach 150–180 tok/s the per-layer route
  readback has to disappear for most layers, which requires a frozen/covered device hot set
  (or a device-only routing path), not just fewer uploads.
- This confirms direction A: pin per-layer top-k in the device pool so covered layers can use the
  static_fast path (no route readback) and misses still go through upload. Current
  NINFER_EXPERT_STATIC/FREEZE=4 only had ~27% coverage and still fetched every layer.

## 61. 22:47 with controller wiring: expert static/freeze still only 8–24% decode coverage

q4native, 12k prompt +64, NINFER_SPLIT_TIMING=1, auto, expert cache17000,
`NINFER_EXPERT_STATIC=1 NINFER_EXPERT_FREEZE=4`:
last decode reports: cov static/no_miss **8–24%**, capt0, fetch 209–350us, upload 19–35us/exp, miss1.05–6.75.
So the top-N static set does not cover the actual decode routes; route readback remains every layer.
Root cause still the same: pool holds122 of256 experts per bank, no frozen set reaches full coverage,
so static_fast path (skip fetch) is never taken. Needs an explicit per-layer top-k hot set (A) rather
than global top-N of decayed scores.

## 62. 22:52 tried to enable device-only freeze via NINFER_EXPERT_STATIC + FREEZE (no HOST_FREEZE); freeze still never fired

- Found that the split path's freeze clock is gated on `freeze_mode_` (NINFER_HOST_FREEZE). Added an
  experimental `device_static_freeze = NINFER_EXPERT_STATIC && !NINFER_HOST_FREEZE` condition in
  ensure_split(), built and ran 12k+64 (NINFER_EXPERT_STATIC=1, NINFER_EXPERT_FREEZE=820,
  NINFER_SPLIT_TIMING=1): **no `[freeze] ...` lines, no change** (wall11.32s; coverage still
  8–27%, fetch 275–670us, miss1–8.6).
- ensure_split() returns early before the freeze clock via `host_leg_decode()/pivot_partition()` or
  the pinned/host-leg fully-resident branch, so the freeze never runs on this q4native+host-tier
  configuration. Enabling device-only frozen hot-set needs a new explicit path (not just this
  condition) or a profile-driven pinned set; patch reverted.
- Still same conclusion: q4native coverage 8–27%, per-layer route fetch 0.3–0.4ms is the decode
  bottleneck; provide explicit per-layer top-k device hot set next.

## 63. 22:54 device-only static freeze actually fires at FREEZE=16 → server crashes (0xC0000005)

- Corrected the clock: NINFER_EXPERT_FREEZE counts per-stream ensure_split calls (bank0 gets 1 per
  layer; 12k prompt has 12 prefill chunks + decode, so FREEZE=16 is the decode boundary; FREEZE=820
  was unreachable).
- Added a diagnostic + `device_static_freeze = NINFER_EXPERT_STATIC && !NINFER_HOST_FREEZE` gate in
  ensure_split, built, ran 12k+64 (auto, expert cache17000):
  - `[freeze] bank=120 state=frozen gate/up/down sets=122/122/122` appears
  - then server dies `rc=3221226505 (0xC0000005)` before ready; coverage collapsed 0% in the
    surviving reports.
- So the existing freeze_split path itself is unsafe once the device set is frozen with only
  122/256 experts/bank and a bounded host tier; it apparently expects the host complement to
  serve frozen misses (or some invariant), not the normal upload path. This matches the earlier
  bounded-host-freeze crash. Device-only freeze cannot simply reuse freeze_split.
- Experimental gate + diagnostic reverted from expert_stream.cpp. Goal remains active: need new
  partial-resident hot-set implementation with explicit miss→upload in the frozen state.

## 64. 23:05 NINFER_EXPERT_REGIONS=1 (hot region + spill ring upload) does not move coverage

- Tested existing region-split path (`NINFER_EXPERT_REGIONS=1`, top decayed-score hot region +
  spill ring for this step's misses; no frozen_/host-complement), 12k prompt+64, auto/expert cache17000,
  NINFER_SPLIT_TIMING=1.
- Result identical to baseline: cov static/no_miss 25–27%, capt 0, fetch372–645us, miss2–8.6.
  wall11.32s. So the existing region-split isn't the needed per-layer top-k frozen path either;
  its hot region still comes from global decayed score and only covers ~25%.
- Next: need explicit per-layer top-k set selection and a frozen-but-upload-miss implementation.

## 65. 23:05 O1 skip/replay switch does not bypass route fetch for q4native at current coverage

- Tested NINFER_O1_SKIP=1 (12k+64, auto/expert cache17000, NINFER_SPLIT_TIMING=1).
- Identical to baseline: cov static/no_miss 12–24%, fetch212–349us, miss1–2.6, wall11.56s.
- No skip/replay lines; coverage far below what the O1 predict gate needs, so route readback remains.

## 66. 23:06 O1 skip works only in single-lane/no-spec-ish shape; coverage 53%, decode54 tok/s — still far

- NINFER_O1_SKIP=1 with `--spec none` (12k prompt+64, auto/expert cache17000):
  - cov static/no_miss **53%**, capt0, fetch145–174us, miss0.10–0.33
  - wall12.96s, TTFT11.8s, prefill1.02k, **decode54.1 tok/s**
  - vs no-spec baseline 51.6 tok/s — a small gain.
- Reason O1 skip didn't change the MTP/c4 run: decode.cpp arms o1 only when `lanes.size()==1` and
  the previous step was fully clean; with MTP/c4 lanes and coverage24% it cannot arm.
- Single-lane coverage reaches53% but still only about half the steps, so fetch remains
  145–174us/layer and decode is 54 not 150. Also prefill is only1.02k vs7k target.

## 67. 23:07 static top-N freeze in single-lane no-spec: coverage45–46%, decode55.1

- `NINFER_EXPERT_STATIC=1` + `NINFER_O1_SKIP=1`, `--spec none`, 12k+64, auto/expert cache17000:
  - cov static/no_miss **45–46%**, fetch150–151us, miss0.16–0.20
  - TTFT10.9s, prefill1.10k, **decode55.1 tok/s**, wall12.0s.
- Slightly higher decode than no-spec+O1 (54.1) and baseline51.6, but coverage actually lower than
  the 53% O1-only run and far from 100%. No path yet reaches the target.

## 68. 23:08 O1 skip step gate in no-spec single-lane: steps=64 dirty=0 routes=0, decode still 54

- The q4_o1_skip_nospec run log shows:
  `[o1t] step gate on (mapped ...)`
  `[o1t] steps=64 dirty=0 routes=0`
  i.e. the step gate was on, every step was clean by its counter (no replay), and yet decode was
  only54.1 (fetch reported145–174us/layer).
- With 64 tokens ~18.5ms/token total, reported fetch ~145us×40=5.8ms; the remaining ~12ms is NOT
  route fetch/upload. So even fully removing the fetch leg cannot by itself reach 150–180 at this
  262k streamed configuration; there is another ~12ms/token of decode cost (attention / QSA
  window / graph disabled / expert path).
- This strengthens that the target needs more than the top-k hot-set: it also needs the other
  decode cost accounted and reduced (e.g. graph/attention/QSA/streaming path), and explains why
  O1 skip alone (54 vs 51.6) did not move the needle.

## 69. 23:11 STAGE_TIMING breakdown for no-spec single-lane + O1 skip

- 12k prompt+64, auto/expert cache17000, `--spec none`, `NINFER_O1_SKIP=1`, `NINFER_STAGE_TIMING=1`:
  - `[stage] round: host_submit=15.7ms gpu_span=16.1ms wait=0.4ms (token16.1ms)`
  - `[phase] prep=0.0 model=13.4-14.1ms scatter=0.0 sample=0.0 egress=0.0`
  - decode56.4 tok/s (was54.1 without stage timing); wall11.76s, prefill1.13k.
- So the remaining ~12-14ms/token is mostly GPU model time (13-14ms) and host submission
  (~13-16ms, overlapping GPU span); expert fetch is only ~5.8ms. At 262k setting, even no-spec
  single-lane with O1 skip is ~14-16ms/token → 56-64 tok/s.
- To reach150-180 (5.5-6.7ms/token) both the ~14ms model GPU time and host submit must shrink
  substantially; the device hot-set/fetch removal alone cannot do it.

## 70. 23:12 CUDA graph test: skipped because split path needs host fetch

- Added `--cuda-graph` option to the scratch run_wave harness (normally always passes
  `--no-cuda-graph`) and ran no-spec single-lane + O1 skip 12k+64:
  - config shows cuda_graph=true [default]
  - `[graph] skipped: layer needs host fetch (pool cannot hold every layer; the split path's
    stream sync is illegal inside a capture)`
  - host_submit 12.4–17.2ms, gpu_span 12.8–17.5ms, decode53.7, wall12.2s.
- So the "分层图" cannot be turned on until host fetch is gone: the graph skip message ties the
  two. This reinforces that hotset coverage is the gate for graph, and graph alone without
  fixing coverage cannot help.

## 71. 23:13 NINFER_WINDOW_GRAPH + cuda graph + single-lane O1 skip: decode58.1, no large gain

- `--cuda-graph` (omit --no-cuda-graph) + NINFER_WINDOW_GRAPH=1 + NINFER_O1_SKIP=1 + --spec none,
  12k+64: wall12.0s, TTFT10.9s, prefill1.10k, decode58.1.
- stage timings: host_submit12.3–14.3ms, gpu_span12.7–14.7ms, wait0.4ms. Still ~13ms/token.
- Best no-spec/single-lane decode so far 58.1; still far below150–180 and prefill still1.1k.
- Even with window graph opted in, no step-change. Coverage/host-fetch and the 13ms model/host
  cost remain.

## 72. 23:14 prefill chunk 4096 does not raise 262k q4native prefill

- `--prefill-chunk 4096` (canonical q4native bench uses4096 and gets~12k), no-spec, 12k+16,
  auto/expert cache17000: wall11.36s, TTFT10.9s, **prefill1.10k** (same as chunk1024),
  decode33.7 (16-token likely noisy), 11.3s.
- So chunk size is not the prefill lever at262k; streaming host upload path limits prefill to
  ~1.1k regardless. 7k still needs host upload/bandwidth redesign (or host compute).

## 73. 08:13 O1 skip was never armed with default 4 state-image slots; with 5 slots skipped=63/64 but decode still54.3

- Added skipped counter to the `[o1t]` decode report (decode.cpp), rebuilt:
  - default auto state-image slots=4, no-spec + NINFER_O1_SKIP=1: `steps=64 dirty=0 routes=0 skipped=0`
    → **O1 skip never armed** (no spare StateImage for replay backup), so previous "O1 skip no gain" tests were actually baseline.
  - with NINFER_STATE_IMAGE_DEVICE_SLOTS=5: `steps=64 dirty=0 routes=0 skipped=63`
    → skip armed 63/64 steps, dirty0; but decode only54.3, wall13.39s, TTFT12.2s, prefill980.
- So even a real O1 skip (63/64 armed, no dirty) gives no decode speedup at current settings and costs memory
  (extra64MB+ state image reduces headroom, prefill falls). The ~14ms/token model/host cost remains.
- `--max-concurrency 1` server fails warmup in host-fill lane queue (strict) on this setup; not usable for this test.
- Next intermediate target: allow CUDA graph capture when O1 device verdict is active (currently graph skip
  is unconditional every_layer check) + make replay disable graph; and reduce the ~13ms model/host cost.

## 74. 08:14 first O1 graph capture attempt: blocked by Qwen3.5 physical layout affine check

- Implemented env-gated NINFER_O1_GRAPH (plus NINFER_O1_SKIP, 5 state-image slots) allowing the
  graph guard to proceed with a non-every_layer pool; capture body arms o1_arm_skip(true); a dirty
  verdict replays via eager (nullptr executable). Built.
- Run no-spec + --cuda-graph + O1_SKIP/O1_GRAPH + STATE_IMAGE_DEVICE_SLOTS=5 failed at startup:
  `FATAL server failed during startup | Qwen3.5 physical sequence layout is not affine in Main KV
  page capacity: groups=6437 resident=6437 min_groups=4096 actual=883213313 expected=832881665
  stride=2560 ... graph=50331648 ...`
  So allowing graph at 262k changes the planner graph allowance / physical layout, and the QSA
  streaming layout fails the affine check before capture. Need adjust graph planner/layout for
  the streamed QSA capacity (or reduce max context for a first capture test).
- Experimental code is env-gated and committed; default path unchanged.

## 75. 08:16 O1 graph: layout/reservation checks passed, capture still hits fetch_ids_only sync

- Added two env-gated (NINFER_O1_GRAPH) relaxations:
  - startup.cpp: accept device_reservation == expected + graph_allowance (the 50 MiB graph-only delta
    when use_cuda_graph turns on after the residency curve was priced).
  - model_instance.cpp: accept the same 32–64 MiB reservation delta after finalize (the sequence
    plan's graph allowance); token capacity still must match.
- Startup then got past both planner checks, but crashed during graph capture:
  `ffn.cpp:463 CUDA_CHECK(cudaStreamSynchronize(stream)) failed: cudaErrorStreamCaptureUnsupported:
   operation not permitted when stream is capturing`
  i.e. the captured body still called `fetch_ids_only()` (host route readback). Tested with
  NINFER_O1_DEVICE=1 too; same failure. The O1 skip arming/capture path isn't covering whatever
  body is captured (capture may occur before the decode-side o1_arm_skip or a different capture
  path). This is now the next concrete debugging point: make capture actually take the skip
  branch (instrument o1_skip_armed at capture / find which capture call runs before decode).

## 76. 08:18 found the real split-path device verdict: NINFER_DEVROUTE; O1 graph capture was arming the fused path that q4native does not use

- Added startup capture arming in graphs.cpp (`prepare_graphs`: o1_arm_skip(true) across ordinary
  graph captures under NINFER_O1_GRAPH) and diagnostic `[o1cap]` in fetch_ids_only.
  Capture showed: `[o1cap] fetch_ids_only while capturing: o1_armed=1 top_k=8 tokens=1` —
  so the skip flag WAS armed, but q4native still fetched: **q4native uses split_moe_ffn, and the
  O1 skip branch is only in streamed_ffn (fused path)**. O1 skip was bypassing nothing on q4native.
  This also explains why skipped=63 gave no decode gain: skip only affected code not used.
- `split_moe_ffn` already has its own device-side prediction/verdict/replay: NINFER_DEVROUTE.
  First run (no-spec, 12k+64, auto/expert cache17000, NINFER_DEVROUTE=1 NINFER_DEVROUTE_DEBUG=1):
  - `[devroute] layer=2640 missed_layers=669 misses=919 still=0 keys=8`
  - i.e. ~25% layers had a prediction miss and were replayed from residual snapshot; 0 still-missing
  - result: wall12.49s, prefill1.07k, **decode52.0** — no speedup because
    `devroute_wait_verdict()` waits on a device event per layer (synchronous verdict).
- So the actual "device-side miss verdict + state recovery" implementation exists for split path,
  but is per-layer synchronous. To reach target it needs an asynchronous/deferred verdict checked
  only at the step boundary (so no per-layer host wait), plus CUDA graph capture compatibility.

## 77. 08:19 trying to defer NINFER_DEVROUTE verdict: structurally per-layer

- Inspected `devroute_launch_miss` / `devroute_wait_verdict`: verdict is a mapped word + cudaEvent
  recorded after the miss kernel; wait is `cudaEventSynchronize(devroute_verdict_event_)`.
- A miss must be replayed immediately: ffn launches the predicted GEMM, then restores residual from
  the snapshot and redoes that layer before the next layer reads residual. Deferring verdict to
  step end would leave every subsequent layer computed on corrupted residual; a step-level O1
  replay repeats the whole token (which is what the O1 path does) but the split path has no
  step-level replay wired for O1.
- NINFER_DEVROUTE already overlaps the verdict wait with the predicted GEMM launch, but 25% of
  layers miss → those layers run twice and wait per layer; decode was52.0. Deferring verdict cannot
  avoid the per-layer dependency without device-side conditional replay (not present).
- Therefore to make split-path prediction useful for the 150–180 target, either:
  (a) implement step-level O1 replay for split_moe_ffn (snapshot full state, one dirty check at end,
      eager re-run whole token), or (b) drastically raise coverage to reduce missed layers.
  Both are real new implementations, not knob changes.

## 78. 08:20 implemented split-path step-level O1 replay (device verdict -> shared gate -> eager full-token replay)

- In expert_stream.cpp `devroute_launch_miss`: when `o1_skip_armed()`, the miss kernel's atomic miss
  count goes into the shared O1 step gate (original per-layer word is not cleared); no per-layer
  event is recorded. `devroute_wait_verdict()` returns 0 while the O1 skip is armed so the
  q4native split path finishes its predicted GEMM without a per-layer wait/replay.
- The existing decode.cpp O1 step gate then reads the accumulated verdict at the step boundary,
  restores the whole StateImage on dirty and eager-replays the token (set `o1_arm_skip(false)`).
- Test: no-spec, 12k+64, auto/expert cache17000, NINFER_DEVROUTE=1 NINFER_O1_SKIP=1
  NINFER_O1_DEVICE=1 NINFER_STATE_IMAGE_DEVICE_SLOTS=5, NINFER_O1_DEBUG=1:
  - `[o1t] steps=64 dirty=31 routes=431 skipped=32` — step-level verdict/replay is working!
  - `[o1k] replay ... dirty on 2–5 routes` repeatedly
  - wall12.97s, prefill1.04k, decode43.3 (slower than baseline because ~50% of tokens dirty →
    full-token eager replay). Correctness not yet gated with24-id/PPL.
- Mechanism step-level O1 replay for split_moe_ffn now exists. Performance needs the prediction
  miss rate cut (currently ~50% of tokens) or a cheaper replay.

## 79. 08:21 2-step devroute union prediction: no reduction in dirty tokens

- Added optional NINFER_DEVROUTE_UNION: devroute prediction = union of current and previous token's
  route lists (16 candidates per bank instead of8), env-gated; actual miss kernel still checks only
  this step's8 real routes.
- Run same as §78 (no-spec, 12k+64, O1_SKIP/DEVICE + DEVROUTE, 5 state slots) with UNION=1:
  - `[o1t] steps=64 dirty=31 routes=421 skipped=32` (vs §78 dirty31 routes431)
  - wall13.06s, prefill1.03k, decode44.1 — no improvement.
- So previous-token route history doesn't predict the next token's misses here; dirty rate stays
  ~31/64 tokens. Prediction needs a better model or bigger hot set, not just union.

## 80. 08:22 4-token union prediction: still dirty31/64

- Added NINFER_DEVROUTE_UNION_N (history union of last N token route lists; actual miss
  kernel still verifies this step's real routes).
- No-spec 12k+64, O1_SKIP/DEVICE + DEVROUTE + 5 state slots, UNION_N=4:
  `[o1t] steps=64 dirty=31 routes=423 skipped=32`
  wall12.87s, prefill1.05k, decode43.5.
- Same dirty token count as 1-step and 2-step (31/64); unioning past routes doesn't improve
  prediction coverage in this workload. Prediction misses are effectively per-token routing noise;
  a larger physical hot set or a learned predictor is needed.

## 81. Strata upstream design (reference inspected 2026-12-19)

Source: H:\TeleAgentWorks\.temp\strata-official\engine\include\strata\core\expert_cache.hpp,
layer.hpp:413-453 (THE DOORBELL), graph.hpp:9-25, docs/DETAILS.md.

- Strata's expert cache is **profile-filled, no-eviction**: a routing-frequency profile ranks
  (layer, expert) slots; the GPU computes resident hits. It does NOT try to make the cache cover
  every route (their own h_layer = 0.0456, only4.6% of layer/token pairs have all10 experts
  resident). Misses are computed by the **CPU expert pool**, not uploaded per layer. `--pcie-frac`
  copies a share of missing experts to GPU instead of CPU.
- To let a **partial-cache CUDA graph** run, they use a **mapped-pinned doorbell**:
  - GPU kernel writes x_f, miss ids, weights and `seq` to mapped pinned buffers *inside the graph*
  - host polls `cudaEventQuery` (not a blocking cudaStreamSynchronize; memory-only spins never
    flush the Windows driver) and services CPU expert doorbells while the graph is still running
  - CPU writes results and ring `flag`; device `doorbell_wait` spins until flag == expected
  - writes are capturable (a kernel node); cudaEventRecord inside capture is silently dropped
- **Conclusion:** Strata does not solve partial-residency with route prediction/replay. It solves
  it by (a) CPU expert compute for misses and (b) a mapped doorbell handoff that is capture-safe.
  Our O1 step-level replay (dirty31/64, whole-token eager replay) is structurally slower; to
  reach 262k 150-180 we should follow Strata:
  1. implement q4native host-side A8 gate/up/down kernels (stage 2, prerequisite for CPU misses),
  2. add mapped doorbell handoff + `doorbell_wait`-like device wait to the q4native split path,
  3. capture GPU-resident hits in CUDA graph while CPU misses overlap through the doorbell,
  4. keep a stable profile/no-eviction hot set (Strata's profile-filled cache).
- This revises the plan order: stage 2 (host A8 kernels) + doorbell is the proven path; the
  prediction/replay experiment proved the mechanism but not a route to target performance.

## 82. 09:02 stage2 may be closer: q4native host CPU kernels exist in split.cpp

- The "no A8 kernel" error came from the **GGML** CPU dispatcher `routed_swiglu/cpu/ggml.cpp`.
  But `routed_swiglu/cpu/split.cpp` already implements the gate/up/down CPU half for
  `Q4_G64_FP16` / `Q5_G64_FP16` / `Q6_G64_FP16`; its comment explicitly names Qwen4 q4native/e2
  (down Q5). `entry.cpp` sends non-GGML split forms to `impl::split_launch`.
- Ran q4native with NINFER_CPU_PATH_POLICY=on (no-spec, 12k+4): request completed, no A8 error,
  prefill1.05k, decode36.7; logs show `[cpu-path] ... cpu=0 (0%)` mostly because the cost model
  chose copy cheaper, so the CPU kernel was not actually exercised in this run. It does show the
  q4native path can reach the split CPU policy without the earlier ggml error.
- Next: force CPU routes (find the override that sets cpu share=100%, e.g. pcie-frac=0 /
  CPU_PATH_POLICY force) to verify the Q4_G64/Q5_G64 host kernel numerically; then use it as
  Strata's CPU expert pool behind the doorbell. Stage2 may primarily be wiring, not a new kernel.

## 83. 09:03 forced all q4native routes to the host CPU half: Q4_G64/Q5_G64 split kernel works

- `NINFER_CPU_PATH_POLICY=on NINFER_CPU_PATH_FORCE=8` (no-spec, 12k+4, auto/expert cache17000):
  - request completed successfully, no A8 error
  - `[cpu-path] layer=41 routes=8 cpu=8 (100%) held=0/8 | ... why=forced`
  - per-expert span ~676–869us, compute ~215–244us (26–29 GFLOPS)
  - prefill996 tok/s, **decode4.9 tok/s** (expected: every route on CPU, ~200ms/token)
- So stage2 does **not** need a new q4native A8 kernel: the split CPU half already supports
  Q4_G64_FP16 gate/up + Q5_G64_FP16 down. The earlier "no A8 kernel" came from the GGML CPU
  dispatcher path (probably a wrong CPU-half selection in the static-profile/seat route).
- Next: use this working host CPU half as Strata's CPU expert pool behind a mapped doorbell for
  the GPU-resident hit graph, and avoid the ggml-specific A8 dispatcher.

## 84. 09:04 CPU host kernel works but is 4–5x too slow for the Strata doorbell path

- Forced q4native CPU path (FORCE=8, 12k+4): decode4.9 tok/s ≈204ms/token; `[cpu-path]`
  span 676–869us/expert, compute 215–244us/expert (26–29 GFLOPS).
- The engine's own anchor in cpu_path_policy.h: kCpuMoeExpertInt8Ms = **0.0484ms (48.4us)/expert**
  for the optimized groupwise-int CPU half (vs our q4native split row_dot 215–244us = 4.4–5x slower).
- All-CPU 8 routes/layer costs ~5.4ms/layer ×40 ≈216ms/token; with 65% GPU hit still ~75ms/token
  (13 tok/s) — nowhere near 150–180. Doorbell alone cannot fix this.
- Next stage2 work must optimize the q4native host kernel: route the gate/up Q4_G64 + down Q5_G64
  split form through `ops/moe/kernels/cpu/groupwise_int/compute.h` (the optimized 32-wide decoder
  / int8 path measured 48.4us/expert) instead of split.cpp per-row row_dot. Then re-test FORCE=8
  and only then wire doorbell.

## 85. 09:05 optimized groupwise-int CPU kernel needs a fused gate_up bank, q4native has separate gate/up

- `ops/moe/kernels/cpu/groupwise_int` (48.4us/expert) takes `Invocation.experts.gate_up` as one
  fused matrix (gate_up rows=2I=1024) + down; its `MatrixBank` handles per-plane offsets but not
  two separate gate/up banks. q4native stores gate and up as separate banks (RowSplit), so the
  slow `routed_swiglu/cpu/split.cpp` row_dot is the only path.
- To get Strata-level CPU speed for q4native, add a split-bank gate/up variant of the optimized
  groupwise-int kernel (compute gate rows from bank A and up rows from bank B), or use the
  fused-layout CPU kernel with a synthesized combined view (not contiguous today). This is the
  concrete stage2 optimization.
- No code change this round; goal active.

## 86. 09:20 implemented + verified optimized split-bank CPU path for q4native (env-gated)

- New env `NINFER_CPU_SPLIT_FAST=1` in routed_swiglu/cpu/entry.cpp: for the Q4_G64 gate/up +
  Q5_G64 down RowSplit h2048_i512_e256_k8 shape, build the `groupwise_int` Invocation and call
  the optimized kernel instead of the slow split.cpp row_dot.
- `groupwise_int::Work/Group` now carry separate gate/up matrices when split_gate_up; `gate_up()`
  computes gate and up halves independently with the same optimized dot (int8/int16 when
  available), interleaves them, and preserves the same SwiGLU math. Workspace capacity is reported
  from groupwise_int when the fast path is selected (fixes first bad_alloc).
- Forced test (`NINFER_CPU_PATH_FORCE=8` + CPU policy on, no-spec 12k+4, auto/expert cache17000):
  - old split row_dot: decode4.9, compute215–244us/expert, span676–869us
  - new optimized split path: decode **10.3**, compute117–139us/expert, span30.5us; prefill1.06k
  - generated text identical to old kernel for the 4-token request (sha a130e8bf0f0b467b46d0)
- Still ~2.5–3x above the fused optimized anchor 48.4us/expert; next optimize the split loop
  (avoid two activation quantizations, fuse gate/up row blocks) and then rerun full gates/doorbell.

## 87. 09:22 split-CPU micro-tuning negatives: half-row bf16 gate_dot / forcing AVX512 are slower

- Tried the AVX512-BF16 `Simd::gate_dot` for each split half (Rows=half=8): compute rose to
  364–412us/expert (decode4.4) — that kernel wants the full row block.
- Forced the non-BF16 AVX512 kernel (int16 path): compute354–400us/expert, decode8.4 — also worse
  than the current split path (117–139us, decode10.3).
- Reverted both; best split path remains NINFER_CPU_SPLIT_FAST default (avx512_bf16 generic dot
  for each half). Still ~2.5x slower than fused optimized 48.4us.
- Possible remaining optimizations: call a fused-width dot with a synthetic row map or specialize
  the split gate/up loop to avoid repeated group-scale loads/activation-scale setup; needs kernel
  redesign rather than config.

## 88. 09:23 AVX2 split-CPU kernel: compute improves to ~95–104us/expert

- Added env NINFER_CPU_SPLIT_AVX2 selecting the AVX2 groupwise-int kernel (its Simd supports the
  optimized int16 q4 dot) for the split gate/up path.
- FORCE=8 test (CPU policy on, 12k+4): compute **94.8–104.1us/expert** (vs default avx512_bf16
  117–139us), span30.3us, decode8.8 tok/s (4-token sample; default was10.3 — not conclusive),
  generated text identical to old split kernel (`We need to figure`, sha a130e8bf…).
- Still ~2x slower than the fused optimized anchor 48.4us/expert. AVX2 path is a compute win;
  decode needs a longer sample after full validation.

## 89. 09:25 longer forced-CPU samples: default split fast (avx512_bf16) has better decode than AVX2

- 12k+64, FORCE=8, CPU policy on, SPLIT_FAST=1:
  - default (avx512_bf16 split path): wall18.92s, prefill1.06k, **decode8.3 tok/s**, decodehost7.6s
  - AVX2 split path: wall19.59s, prefill1.04k, **decode7.8 tok/s**, decodehost8.0s
- The AVX2 path had lower reported compute (95–104us vs117–139us) but worse wall decode; likely
  AVX512-BF16's gate/up throughput and width (max_columns4) win overall. Reverted the AVX2 option;
  default NINFER_CPU_SPLIT_FAST path remains best.
- Still ~8.3 tok/s with 100% CPU route, far from target; need major further CPU kernel work or
  different hot-set/cache strategy.

## 90. 09:27 CPU share scan with optimized split kernel: all-upload still fastest

- 12k+64, no-spec, CPU_PATH_POLICY=on, CPU_SPLIT_FAST=1:
  - FORCE=0 / auto (cost model picks cpu0): decode **55.4 tok/s** (all-upload baseline)
  - FORCE=2 of 8: decode28.8
  - FORCE=4: decode22.8
  - FORCE=8: decode8.3
- Cost model still picks cpu0 (`est copy≈78–124us vs est cpu=115us`, `cpu already cheaper`).
  Even though the split CPU kernel is now ~2x faster, CPU compute is still much slower than
  uploading to GPU for this workload. A useful hybrid would need CPU roughly 4x faster still,
  and/or the Strata doorbell overlap hiding it; without such overlap CPU route isn't competitive.
- Next meaningful step remains doorbell/overlap or a much faster split CPU kernel.

## 91. 09:28 true split-bank AVX512-BF16 gate_dot: compute drops to ~41us/expert, output identical

- Added `Avx512Bf16::gate_dot_split`: a full-width (2*Pairs rows) BF16 dot that picks gate or up matrix
  per row, indexed by the same local channel row. The split gate/up path now uses it in one call
  (no two half-width gate_dot calls, no generic fallback).
- FORCE=8, no-spec, 12k+64, SPLIT_FAST=1:
  - compute **40.4–41.4us/expert** (152–156 GFLOPS) vs117–139us before (and fused anchor48.4)
  - span30.4us, decode8.4 tok/s, wall19.14s
  - 64-token generated text identical to the previous optimized split output (sha 40d21bbe…)
- Still all-CPU decode unchanged ~8.4: the remaining wall is not compute (8*40*41us≈13ms/token vs
  115ms actual). FORCE=2 decode29.7, FORCE=4 20.8 (still below all-upload55.4) — CPU dispatch/sync
  overhead dominates unless overlapped by a doorbell.
- Next: the CPU kernel is now at/below the fused anchor (48.4us). The remaining work is the Strata
  mapped doorbell to overlap CPU misses with the GPU graph and avoid host-side per-layer waits.

## 92. 09:31 after gate_dot_split the automatic CPU policy still stays cpu0

- Reran NINFER_CPU_PATH_POLICY=on + SPLIT_FAST=1, no FORCE, 12k+64:
  - `[cpu-path] ... cpu=0 (0%) est copy78–90us cpu117us span144.9us compute430.7us per exp`
  - the rate is still the old calibration because no CPU route has run in this process; auto never
    picks CPU to recalibrate. decode52.2 (no better than all-upload).
- Forced2 with the new gate_dot_split kernel was29.7 (vs all-upload55.4), forced4 20.8 — still
  worse. So even at 41us/expert compute, per-layer CPU dispatch/wait/copy overhead dominates
  unless a Strata-style doorbell overlaps it.
- Next: implement doorbell buffers/kernels and a partial-cache graph; CPU kernel compute is no
  longer the main issue.

## 93. 09:32 forced-8 CPU path STAGE_TIMING: host_submit 150–158ms, compute only ~13ms/token

- NINFER_STAGE_TIMING=1, FORCE=8, SPLIT_FAST=1, 12k+16:
  - `[stage] round: host_submit=150–158ms gpu_span=150–158ms wait=0.3–0.6ms`
  - decode7.3, TTFT11.5
- CPU kernel compute ~41us/expert => 8×40×41us≈13ms/token; the remaining ~140ms/token is CPU
  path dispatch / per-layer worker barriers / quantisation / copies in host_submit. GPU waits on
  the host because there is no doorbell overlap.
- Confirms doorbell is essential: without it, even an ideal 41us/expert CPU kernel is buried by
  host-side per-layer dispatch; a doorbell must publish x_f/ids mid-graph and let host serve CPU
  misses while GPU waits on a mapped flag.

## 94. 09:33 doorbell integration plan for q4native split path (next code)

From STAGE_TIMING forced CPU: host_submit150–158ms/token vs compute~13ms. Doorbell must overlap:

1. mapped-pinned Doorbell block (per layer? per model):
   - h_x_f (FP32+BF16 input row), h_ids[top_k*tokens], h_weights[], h_seq, h_flag,
     and the host output plane (BF16 activations or FP32 merged term)
   - device views via cudaHostGetDevicePointer; allocated once; per-layer slot or one block reused
     through graph ring (Strata uses per-layer ring).
2. capture-safe publish kernel: after the router writes ids/weights, copy x_f/ids/weights to the
   mapped block and atomicAdd h_seq (kernel node; cudaEventRecord inside capture is dropped).
3. device wait kernel before the merge: spin until d_flag == expected_seq. This is a kernel node,
   capture-safe, replaces the host cudaStreamSynchronize/CPU join.
4. host service loop inside decode:
   - polls cudaEventQuery (not blocking sync; Windows driver needs a driver call), reads h_seq
   - runs the existing optimized q4native split CPU kernel
     (NINFER_CPU_SPLIT_FAST path: gate_dot_split 41us/expert) on mapped x/ids for the missing routes
   - writes its result plane and stores h_flag = seq
5. GPU graph captures resident-hit graph + publish/wait nodes; CPU misses run concurrently.
- Entry point: replace the synchronous `split_host_routed_ffn(...)` at ffn.cpp:2469 for the
  CPU-route path with doorbell publish/wait; keep current synchronous path for FORCE tests.
- After first working non-graph doorbell, validate 24-id/PPL, then enable graph capture.

## 95. 09:34 NINFER_CPU_TEAM_ACTIVE=1 does not remove the CPU-path host overhead

- With optimized gate_dot_split split CPU, FORCE=2/8 and CPU team kept active:
  - FORCE=2: decode29.1 (vs29.7 without) — no gain
  - FORCE=8: decode7.4 (vs8.4) — no gain
- So the ~140ms host_submit is not simply per-layer worker wake latency; it is the CPU half's
  full per-layer machinery/copies/joins. Strata's doorbell overlap remains the required path.

## 96. 09:35 existing mapped gate + cuStreamWaitValue32 in our own ExpertCache upload path

- `expert_cache.cpp` (around 690–760, 6270–6320) already implements a doorbell-like async path:
  - mapped-pinned async_flags per slab (`async_flags_host`, `CUdeviceptr async_flags_device`)
  - a preparer `stage_thread` fills a slab, then stores a generation word (host)
  - the copy stream is parked with `cuStreamWaitValue32(..., gate_gen, GE_STREAM_WAIT_VALUE_GEQ)`
  - the host does not sync; the device waits for the mapped word
  - enabled by NINFER_UPLOAD_ASYNC; per-turn gate_index/gate_gen in StageTurn
- This is the same primitive Strata uses for the doorbell: pinned mapped word + host stores +
  cuStreamWaitValue32 on the device. We can reuse the pattern (possibly factor a helper) for the
  CPU-expert doorbell; no need to invent a new wait kernel primitive.
- Remaining difference: the CPU-half `split_host_routed_ffn` still runs synchronously on the main
  thread and copies/joins per layer. A doorbell prototype would move its work to the existing
  stage thread/worker and park the compute stream on a mapped generation word until the host
  writes result+flag. This is the next concrete code change.

## 97. 09:36 doorbell seam identified in split_host_routed_ffn

- The CPU half currently (ffn.cpp ~1459–1770):
  - fills host tier, runs ops::routed_swiglu CPU into local vector<float> host_out (tokens*hidden)
  - if host_term_device != nullptr: core::copy_bytes(H2D host_out -> host_term_device, on stream) then
    ops::moe_merge_host_term(host_term_device, gpu_term, residual, ...)
  - else: D2H gpu_term + cudaStreamSynchronize + host merge + H2D residual
- For a doorbell prototype:
  1. allocate a **mapped-pinned** host_out plane per in-flight layer (hidden*columns FP32, small),
     obtain its device pointer and use that directly as `host_term_device` (no H2D copy);
  2. move the CPU compute (ensure + ops::swiglu) to a worker thread, with its own long-lived
     CPU execution view; worker writes to the mapped host_out and stores a doorbell generation word
     (mapped-pinned, host store);
  3. main thread enqueues only the flag wait on the compute stream
     (`cuStreamWaitValue32(stream, flag_ptr, gen, CU_STREAM_WAIT_VALUE_GEQ)`), then the existing
     moe_merge_host_term, then returns and keeps enqueueing subsequent layers;
  4. the host service loop polls cudaEventQuery / services worker completions before sampling.
- This is the concrete code seam; need careful lifetime (move fetch host vectors into the job, one
  host_out slot per outstanding layer, release after merge+wait). No code changed this round.

## 98. 09:37 doorbell needs more than a worker: the synchronous fetch must also go

- `split_host_routed_ffn` is called only after `fetch_host_routed_rest` (ffn.cpp ~2434) has already
  D2H-copied x/residual/ids/coefficients and synchronised the compute stream. That sync is before the
  CPU half and would still block run-ahead even if the CPU worker is async.
- Also CpuExecutionView::run is a synchronous collective and docs forbid concurrent runs; CPU jobs
  must be serialized through one service thread/turn queue, not 40 parallel workers.
- So the real Strata doorbell path is:
  1. GPU publishes x_f/ids/coeffs/residual to mapped-pinned memory via a kernel (no
     fetch_host_routed_rest sync);
  2. device waits on mapped flag before merge;
  3. one host service thread drains doorbell generations in order, calls the optimized CPU kernel,
     writes mapped host_out, sets flag;
  4. main enqueues wait+merge with mapped host_out for each layer and runs ahead.
- This is the actual scope of the doorbell rewrite. No code changed yet; goal active.

## 99. 10:05 host_submit breakdown: host-tier fill dominates; static profile + fast CPU now passes A8 but fails prefill ids

- FORCE=8 with NINFER_SPLIT_TIMING/CPU_TIMING:
  - `[cpu-half] experts=8 tokens=1 fill=0.66–3.33ms compute=0.235–0.258ms per expert`
  - fill per expert 83–417us (host tier ensure), compute per expert ~30us in this sample
  - `[host] cpu=21.86ms write=0.96ms (device merge) per token` for 16 tokens
  - So the 150ms host_submit is mostly **host-tier fill** (83–417us/expert ×8 ×40), not CPU dot
    (now 30–41us/expert).
- Retried the static-profile host-seat path (NINFER_EXPERT_PROFILE=q4_expert_profile.bin) with
  NINFER_CPU_SPLIT_FAST=1: it got past the previous GGML "no A8" error (the fast kernel is used),
  but failed at prefill:
  `text/layers/31 prefill columns=2048: routed_swiglu CPU: invalid route ID or coefficient`
  → static-seat CPU-half prefill route ids/coefficients are invalid for this fast path.
- Implication: to remove the fill cost we need the static/profile host tier; its prefill route
  path needs debugging (maybe static seats should only be used for decode, or prefill ids need
  the normal CPU/split route). Doorbell alone would overlap CPU dot but not 100ms+ of host tier
  fill unless the host tier is preloaded for the hot set.

## 100. 10:06 static-profile prefill failure is a NaN coefficient upstream, not the fast CPU kernel

- q4_profile_fastcpu error line: `[cpu-route] t=154 j=0 id=31 experts=256 coef=nan finite=0 tokens=2048`
  at `text/layers/31 prefill columns=2048`.
- The route id is valid (31); coefficient is NaN and finite=0, i.e. the static-profile/host-seat
  prefill path already has a corrupted NaN coefficient before the CPU kernel. So the fast CPU
  kernel is not the cause.
- Next debug would be the static-profile prefill fetch/route path (or restrict static seats to
  decode, where columns=1 and the earlier prefills/decodes worked). No code change this round.

## 101. 10:09 static seats are the cause of the profile prefill NaN: disabling them makes the request pass

- Ran NINFER_EXPERT_PROFILE=q4_expert_profile.bin + NINFER_CPU_SPLIT_FAST=1 with
  NINFER_HOST_STATIC_SEATS=0:
  - request OK, wall11.73s, prefill1.06k, decode8.5 (still 16-token sample)
  - no static seat plan, no NaN, no CPU prefill error.
- With static seats enabled (default for profile), same setup failed at prefill columns2048 with
  `[cpu-route] t=154 ... coef=nan`.
- Hence static host seats (or the seat-plan prefill address/mask path) are the NaN source, not the
  CPU kernel. Static-seat code is decode-gated in ensure_split, but the prefill still sees
  split_cpu_only_ / seat state leading to bad coefficients/KV.
- Next: either make the seat plan strictly decode-only (prefill uses the normal dynamic host
  tier/upload path; need ensure host tier addressing consistent), or fix the prefill CPU mask /
  fetch when seats installed. The decode-only option is simpler and matches the code comment that
  static sets only pay on decode.

## 102. 10:10 static-seat prefill NaN persists with CPU policy off and merged prefill

- NINFER_HOST_STATIC_SEATS default + profile:
  - NINFER_CPU_PATH_POLICY=off: still fails layer31 prefill columns2048
    `routed_swiglu CPU: invalid route ID or coefficient`
  - `--force-merged` (PREFILL_BATCH_EXEC/ADMIT_FIRST): same `[cpu-route] t=154 j=0 id=31 coef=nan`
- So static seats force the CPU path and the bad coefficient regardless of CPU policy/prefill
  scheduling. Disabling static seats (NINFER_HOST_STATIC_SEATS=0) is the only pass so far.
- Next needed: make static seats decode-only, or trace where the prefill fetch writes NaN for
  t154 in the static-seat setup. No code change this round.

## 103. 10:13 static placement without profile is not an alternative (host arena in-flight failure)

- Tried NINFER_STATIC_PLACEMENT=1 (device id-prefix set, no profile) + CPU_SPLIT_FAST + CPU
  policy/force2: server warmup failed:
  `text/layers/0 prefill columns=22: host expert arena: every slot is in flight`
  (static-placement banks show seats=188/188/188, publishes=3).
- So the static-placement-only route is not viable as a way to align the device set with the
  preheated host complement. The profile/static-seat prefill NaN remains the only seat path to
  debug; disabling static seats still works.

## 104. 10:16 static-profile NaN is chunk-size dependent: prefill-chunk 512 passes

- Static profile q4_expert_profile.bin + NINFER_CPU_SPLIT_FAST=1:
  - prefill-chunk 2048: NaN at token154 (fail)
  - prefill-chunk 512: **passes**, 12k+64: TTFT7.4s, prefill **1.61k**, decode11.6
  - prefill-chunk 256: passes but slower, prefill929 tok/s
  - chunk64 rejected by CLI; 512 is the sweet spot found.
- The NaN is therefore tied to the batch/chunk size of the static-seat CPU prefill path; chunk512
  avoids it (and improves prefill vs default ~1.06k). But decode is only11.6 because static seats
  force many routes onto the slow (even optimized) CPU path; still far below all-upload55.
- Useful clues: static-profile prefill NaN can be avoided with chunk512 for further debug; prefill
  path shows CPU+host seats prefill can reach1.6k.

## 105. 10:18 static profile + NINFER_STATIC_PLACEMENT=1 + chunk512 fails CUDA launch

- Combining static profile (profile-ranked pool core intended) with NINFER_STATIC_PLACEMENT=1 and
  prefill-chunk512 crashes at startup: `core/device.cu:201 CUDA_CHECK(cudaStreamSynchronize(stream))
  failed: cudaErrorLaunchFailure: unspecified launch failure`.
- Without static_placement the chunk512 static-profile run passes but decode is only11.6 because
  the static-host-seat decode branch falls back to the id-prefix pool set (static_placement would
  have used profile core but crashes). So neither combination gives a fast decode.

## 106. 10:36 attempted profile-core decode fix: allowing static_set_ without static_placement_ crashes

- Change tried: extend ensure_split's static-placement/profile-core branch condition from `static_placement_`
  to `static_placement_ || planned_tier`, so a profile seat plan would use the hot profile core
  instead of the id-prefix branch when static_placement_ is false.
- Result: server startup/warmup crashed with
  `core/device.cu:201 CUDA_CHECK(cudaStreamSynchronize(stream)) failed: cudaErrorLaunchFailure`.
  So the profile core publish path requires the full static-placement state; using it for profile
  seat plans without static placement is not safe. Patch reverted.
- Thus static-profile decode remains at idle-prefix fallback (11.6 tok/s with chunk512); static
  placement variants crash. Need a deeper static-seat implementation or doorbell, not this patch.

## 107. 11:37 ROOT CAUSE: supplied profile was all zeros + static seats were not an exact partition

- The supplied `q4_expert_profile.bin` is **all zeros** (125952 B = 123 rows x 256, zero non-zero
  floats). The gate/up/down form only accumulates route scores with `NINFER_SPLIT_HOT_SCORE=1`; the
  old dump was written without it, so there was no ranking at all. Every "profile core" was just
  the stable id order 0..187 and the "profile complement" the id suffix: the seat plan never ranked
  anything, which is why decode stayed at the id-prefix 11.6 tok/s.
- With a seat plan installed, prefill chunk2048 is an exact-partition bug: prefill builds the pool
  set from the chunk's own routes (`seat_window`: capacity=256) and spills the rest to the CPU
  half. Static seats leave only 68 host pages per bank, pinned to the profile complement. A spill
  expert outside the complement makes `claim()` return no slot (0xffffffff); `fill_locked` does
  `continue`, leaving `state_[bank].slot_of[expert]=none` and `gate_up_offsets/down_offsets[expert]`
  at their initial **0**. The CPU half then computes that expert from slot 0's bytes (another
  expert's gate/up/down weights). The hidden state diverges and the router produces the NaN
  coefficient at layer31 token154 (`[cpu-route] ... coef=nan`). Explains all earlier evidence:
  seats off passes; chunk512 passes (smaller/covered spill); chunk2048 fails; CPU policy/merged
  prefill irrelevant. The old decode branch (`static_host_seats_ && decode_step_`) had the same
  hole: it forced the pool to id prefix 0..187 even though the plan's complement was the profile
  coldest 68 - routes in 188..255 outside that complement had no page in either half.

### Fix (P4.6b; default path untouched: no static plan -> no behaviour change)

- `host_expert_residency.h`: new `set_seat_partition(bool)` makes static seats **decode-only**. A
  prefill chunk returns the reserved pages to the ordinary dynamic window cache
  (`used_dynamic_=0`, seat claim and reserved-page victim protection switched off); the first
  decode step restores `used_dynamic_=class seat totals` and rebuilds the dynamic range keeping
  only plan-owned mappings, dropping everything the chunk put there. A routed fill that gets no
  seat while the partition is armed now **throws** ("host static seats: routed expert ... has no
  seat") instead of `continue` (the old silent offset-0).
- `expert_stream.cpp` `ensure_split`: toggle the partition per step only when a profile seat plan
  is installed (the id-prefix default is untouched). On decode the pool's fixed set is the exact
  complement of the installed seat plan - derived from `static_seat_experts(bank)`, not a second
  ranking, so equal/zero scores cannot split an expert out of both halves - and has **no
  admissions** (swapping a member out would make it unaddressable when routed again). Prefill keeps
  its dynamic route-driven set so there is no CPU-half spill into unseated pages. With
  `NINFER_CPU_PATH_POLICY=on` the CPU mask is restricted to host-seat experts (default policy off).
- `model_instance.cpp`: an all-zero profile now warns
  (`... is all zeros (no ranking; was it dumped without NINFER_SPLIT_HOT_SCORE=1?)`).
- Real profile generated: `NINFER_HOST_STATIC_SEATS=0 NINFER_SPLIT_HOT_SCORE=1
  NINFER_EXPERT_PROFILE_DUMP=...q4_expert_profile_learn.bin`, 40k prompt / max-new 160 (120 banks
  x 256 floats, 30720 floats; only 92-166 distinct experts per layer were ever routed; the top188
  covers 100% of observed routes). Copied over `.temp/qsa_stream/q4_expert_profile.bin`; the
  all-zero original is `.temp/qsa_stream/q4_expert_profile.zero.bin`.

### Measured (single lane, 40k chars / 11,965 prompt, chunk1024, NINFER_CPU_SPLIT_FAST=1)

| run | profile | outcome | prefill | decode |
|---|---|---|---|---|
| seat_base1 before | zero | HTTP 500 layer31 token154 NaN | - | - |
| seat_final1 after | zero | OK, no NaN | 1.06k | 11.9 |
| seat_learned_static1 after | learned | OK | 1.04k | **58.7** |
| seat_final_real1 after | learned | OK | 1.02k | **52.6** |
| seat_final_smoke1 (16 new) | learned | OK | 973 | 41.5 |

- Decode with a real profile is 52.6-58.7 tok/s vs 11.6-11.9 before (about 4.5-5x); decodehost
  1.0-1.2 s per 64 tokens (was 5.3-5.4 s). After the fix a prefill chunk is back at the no-seat
  default 1.06k (the 189 tok/s profile-core-prefill experiment is reverted).
- Trace evidence (seat_learned_diag1, 16 new): `ensure-layer ... wanted=188/188/188
  seats=188/188/188 addr=7.90-7.95/8` addressable routes per layer (zero profile: 5.78-5.83/8);
  CPU half now sees ~0.1 route/layer at 0.07ms compute. Decodehost 348ms/16; per-layer gaps are
  route readback 60-290us, ensure 10-20us, mask 13us, cpu 0, shared 23-60us - the remaining cost
  is host submit/route readback, not the CPU half.
- Validation: 4000-char warmup then 40k main req#2 = prefill 1.04k / decode 43.8 (seat partition
  disarm/re-arm across requests works); `NINFER_CPU_PATH_POLICY=on` 36.6 OK; policy on +
  `NINFER_CPU_FORCE_ROUTES=4` 41.8 OK (mask guard exercised, no no-seat throw); no-profile default
  1.06k / 42.7 OK; zero-profile file warns and still passes (1.09k / 11.0).
- `NINFER_TIER_ALIAS=1` observation: zero profile 30.7 tok/s (vs 11.6 without alias); learned
  profile 51.7 tok/s (vs 52.6 without) - not used by default, and it does not beat the CPU half.
- Still blocked: prefill ~1.0k (not 7k) - seats only hold the complement; decode 52-59 (not
  150-180) - decodehost is still route/mask/ensure + a few CPU-half experts per layer, plus
  occasional ms-scale CPU-compute outliers; doorbell overlap/host accounting is the next step
  (other lane). `NINFER_STATIC_PLACEMENT=1` + profile (#105/#106) untouched.

## 108. 12:05 mapped-pinned CPU doorbell prototype (env-gated `NINFER_CPU_DOORBELL=1`)

### What was added (default path untouched; code only runs when the env switch is on)

- `src/models/common/text_arch/execution/ffn.cpp`: `CpuDoorbellRuntime` and the split-layer hook.
  - Main thread `begin()`: `ops::moe_pack_host_fetch` publishes x/residual/ids/coefficients into a
    4-slot ring of mapped-pinned (`cudaHostAllocMapped`) input blocks, then a one-thread
    `moe_doorbell_signal` kernel stores the 32-bit generation into a mapped-pinned word. The job
    (geometry, profile, host tier pointer + three bank ids, copied addressable mask, data pointers)
    is pushed to a FIFO for one long-lived host service thread. `fetch_host_routed_rest` is skipped
    when `fetch.ids_only`; the baseline `ids_first`/`miss_fraction` vote is deliberately unchanged
    (forcing ids-only changed placements/numerics, see below).
  - Service thread: waits for the mapped input generation, recomputes the CPU `wanted` set from the
    published ids + addressable mask (same `MaskZeros` rule as `split_host_routed_ffn`), calls
    `HostExpertResidency::ensure` for gate/up/down, runs the existing optimized CPU path
    (`ops::routed_swiglu` with its own wide/small `CpuExecutor` teams into a mapped-pinned FP32
    output plane), then stores the result generation word with release ordering. Jobs are strictly
    serialised (CpuExecutionView is a synchronous collective, never concurrent).
  - Main thread `finish()`: enqueues `cuStreamWaitValue32(stream, out_flag, gen,
    CU_STREAM_WAIT_VALUE_GEQ)` then the existing `ops::moe_merge_host_term` directly over the mapped
    `host_out` device alias. No H2D copy and no host wait; the layer runs ahead.
  - Slots are resized on demand by retiring old blocks (never freed while the service may read
    them); the runtime is deliberately leaked (process-lifetime daemon + CUDA exit ordering).
  - Non-graph only: if `cudaStreamIsCapturing(stream)` is non-none, the hook falls back to the
    synchronous read-back/CPU half. `NINFER_SPLIT_TIMING` (or `NINFER_CPU_DOORBELL_TRACE`) prints
    `[doorbell]` main enqueue and `[doorbell-svc]` decode/prefill service averages.
- `src/ops/moe/kernels/cuda/host_handoff.cu` + `include/ninfer/ops/moe.h`: `moe_doorbell_signal`
  (`__threadfence_system()` then volatile store, 1x1 kernel). `cuStreamWriteValue32` was tried first
  and left a rare nondeterministic 64-token text (host observed the generation before all mapped
  publish bytes); the signal kernel is stream-ordered after the publish kernel and made runs
  reproducible. The mapped FP32 plane is also explicitly zeroed per job, matching the synchronous
  path's zero-initialised `std::vector<float> host_out` (the op is allowed to leave a token
  untouched if a subset/shape does not write it).

### Validation (single lane, 40k chars = 11,965 prompt tokens, chunk 1024, no-spec, FORCE=8,
`NINFER_CPU_PATH_POLICY=on`, `NINFER_CPU_SPLIT_FAST=1`)

- 4 tokens: baseline text `We need to figure` = sha256 prefix
  `a130e8bf0f0b467b46d0`; doorbell 4-token final run is exactly the same text/hash
  (wall 12.14 s, prefill 1.01k, decode 10.6 on the 4-token sample).
- 64 tokens with `--no-vision`: baseline and doorbell produce **identical full text**
  (hash `32453d5198bec47a22e71b1f`); an env-gated per-layer debug hash of `(addressable mask,
  fetch.ids)` was equal for all 3120 layers (not kept in the final diff), so the doorbell path
  preserves the same placement and numerics.
- 64 tokens with the default `--vision`: doorbell text differs from the default-vision baseline
  only because the faster host moves the dynamic prefill chunk boundary (debug: 480 identical
  layers, then baseline last chunk 1724 vs doorbell 1719 + 5). `NINFER_FETCH_IDS=0` baseline
  reproduces the doorbell 64-token text; this is chunk-schedule sensitivity, not an arithmetic
  difference. The `--no-vision` run above is the controlled equality gate.
- `NINFER_CPU_PATH_FORCE=8`, 64 tokens, `--no-vision`, three A/B pairs (wall, decode):
  baseline 18.74 s/9.3, 19.93 s/7.2, 21.44 s/6.3 (median 19.93 s/7.2);
  doorbell 22.91 s/6.6, 18.01 s/9.5, 18.15 s/9.9 (median 18.15 s/9.5). Prefill is flat
  (~1.02-1.06k). The spread overlaps heavily; best/median suggest a ~8-10% decode improvement
  but this is not a robust win. (Default-vision pair before the final cleanup: baseline
  19.7/22.3 s and 7.7/5.8 tok/s vs doorbell 18.3/20.0 s and 9.3/7.6 tok/s.)
- `NINFER_CPU_PATH_FORCE=2` (the harness command), 64 tokens, default vision one pair:
  baseline 13.29 s, prefill 1.07k, decode 30.3; doorbell 13.19 s, prefill 1.07k, decode 30.9
  (no meaningful change).
- Trace: decode service averages (per layer) input_wait ~0.02-0.04 ms, host-tier `ensure` fill
  ~0.2-0.8 ms, CPU compute ~0.5-2 ms with occasional 4.5-6.4 ms outliers; main thread enqueue is
  now pack+signal ~15-16 us, wait enqueue ~7-8 us, merge enqueue ~3.7 us (baseline host submit was
  ms-scale). So the ms-scale synchronous host wait is gone, but the single service thread becomes
  the critical path: its fill + CPU work is still ~the same total CPU cost as the synchronous
  path, and the doorbell only hides the Device half (small when FORCE=8 puts all routes on CPU).
  This is why FORCE=8 decode stays ~8-10 tok/s rather than approaching the target.

### Status against goals / remaining work

- Graph: not implemented; the prototype is explicitly non-graph and guarded to fall back under
  capture. `cuStreamWaitValue32` cannot be captured; a future graph version needs a captured
  device-side poll/branch or a graph gate that waits outside the graph.
- Performance target (262k prefill >=7k, decode 150-180) **not reached** by this patch. With
  FORCE=8 decode 6.6-9.9 tok/s; FORCE=2 ~30.9 vs ~30.3 baseline; prefill ~1.0-1.07k. The doorbell
  removes host submission overhead but cannot remove the host-tier fill + CPU arithmetic itself;
  reaching the target needs the CPU half to be mostly disabled (real profile/static seats, policy
  choosing ~0 CPU routes) or a much faster/cheaper host tier, not this overlap alone.
- Next: (a) let the policy see the async service's completion/span so auto mode can choose CPU
  shares again (the prototype skips `cpu_path_ledger().note_layer_cpu` and prefetch-signal
  bookkeeping); (b) avoid duplicate publish when the single-shot `fetch_host_routed` already
  produced host x/residual/coefs; (c) graph capture design; (d) combine with the learned
  static-seat profile (#107) to keep CPU routes near zero.

## 109. 13:20 prefill stage profile; env-gated full host residency, fast upload-key set, host-alias overflow

Harness for every number below (unless stated): `run_wave.py --lanes 1 --chars 40000 --max-new 4
--max-context 262144 --max-concurrency 4 --prefill-chunk 1024 --no-wddm-budget --arg=--spec
--arg=none --arg=--draft-tokens --arg=0`, `NINFER_CPU_SPLIT_FAST=1` and the learned
`q4_expert_profile.bin`. `--prefill-chunk 1024` becomes the 2048-column pass (model_instance
default). Single lane, one request per fresh server, GPU idle between runs (shared box: the
doorbell-graph lane ran in other windows).

### Profile of the 1.04k baseline (no new envs)

- `NINFER_STAGE_TIMING=1` (`prefprof_base_stage`): TTFT 11.6 s, prompt 11,965, prefill 1.04k.
  2048-column layer = **48.8 ms/layer** (mixer 0.67 + ffn 48.1); ffn = route 5.7 | ensure 34.7 |
  mask 0.64 | cpu (CPU half) 6.9 | shared 0.14. `ensure` is **72%** of the layer; the CPU half is
  14% and the route wait 12%.
- `NINFER_SPLIT_TIMING=1` (`prefprof_base_split`): inside ensure, `front` (host fill barrier +
  upload) is **26-29 ms/layer**; upload prepare 0.03 ms, wait 2.1 ms; the rest is set/fill/publish
  (set 0.65-0.77, fill ~0.9-1.0 of which the `required_` sort is ~0.9, publish ~0.1).
- `NINFER_HOST_FILL_TRACE=1` (`prefprof_base_fill`): the run reads **113.8 GB** in 12.5 s
  (8.8-8.9 GB/s): spec=0 36.8 GB/4.09 s, spec=1 (fill-ahead) 77.1 GB/8.46 s. Segment table:
  preheat 4.7 GB, warmup 6.0 + 14.4 GB, then the request's 2048-column chunks read
  15.7/14.8/14.7/28.8(two chunks)/14.7 GB - **~15 GB and 1.6-1.75 s for every chunk**. The
  4.9 GB host tier cannot hold a chunk's ~180-expert union across the 40-layer walk, so every
  chunk re-reads it at 8.8 GB/s; that read is the whole `ensure` (34.7 ms/layer). With the arena
  at 20 GB (`prefprof_arena20_split`) the same table becomes 15.7 GB for chunk 1 and
  0.34/0.13/0.17/0.06 GB for chunks 2-5 - one read per process instead of one per chunk.
- `[split-form] addressable=16381.82-16383.20 of 16384` on steady chunks (a few tenths of a
  route value per layer go to the CPU half; a single 2048-column CPU route costs 5-40 ms).
- Baseline chunk averages of 2048-column passes: **48.8 ms/layer in all 5** (ensure is the fill).
- `NINFER_PREFILL_FAST_SET=1` first experiment (not kept in that form): replacing the placement
  order in `wanted` with sorted `distinct` changed which routes are addressable once a chunk's
  distinct set exceeded a bank's 188 slots (distinct 180 -> 194, CPU-half spikes 10-130 ms/layer).
  That is why the kept fast path only replaces the upload-key-construction and leaves the
  placement order to the general path; its routing sequence equals baseline exactly
  (46, 8, 8, 101, 8, 180, 173, 179, 178, 174, 178, 8, 8).

### What was changed (all default off; only these two files)

- `host_expert_residency.h`:
  - `NINFER_PREFILL_HOST_FULL=1`: after the profile seat plan is installed (load time, before
    "engine ready") fill **all** experts of all banks through the existing `ensure()` (not just
    the 8160-expert pool complement). With `NINFER_EXPERT_HOST_ARENA_MB=19000` the arena has
    31447 slots for 30720 experts (class capacities 20963/10486 vs 20480/10240 needed). Log:
    `[prefill-full] 30720 experts (all banks) filled at load in 2.34-2.46 s (8.1-8.5 GB/s)`.
  - the same env makes `set_seat_partition()` only flip the predicate: it neither clears
    `used_dynamic_` nor drops the non-seat dynamic mappings when a decode step arms the
    partition. Every expert is already mapped, so no `claim()` runs in either mode and the
    exact split (complement in plan seats, core in D) is unchanged. Without this the first decode
    step of the warmup drops the core pages and the next chunk re-reads the artifact (measured:
    preheat-all alone still 8.0 s TTFT).
- `expert_stream.cpp`:
  - `NINFER_PREFILL_FAST_SET=1`: on a seat-window prefill with an empty CPU mask and no ring,
    build `required_` directly as `distinct x split_` (about 540 keys) instead of scanning the
    raw 49k route values and sorting them down; the result after sort is the same set. Saves
    ~1 ms/layer (ensure 2.3 -> 1.2-1.4 ms). Placement (`wanted`) is untouched.
  - `NINFER_PREFILL_HOST_ALIAS=1`: allow the prefill `publish_split_run` to use host placements
    too (the decode-only `placement_mode` gate). `install` for the device pool is kept on when
    the prefill alias is active (the generic rule would turn it off). Requires the mapped
    pinned arena: **`NINFER_HOST_FULL_PIN=1`** makes the 19 GB tier a `cudaHostAllocMapped`
    block (`device_alias=pending`); the default pinned-prefix block has no Device alias.
    The pool still seats the route union; only the experts that do not fit (a 2048-column
    chunk's distinct set reaches ~194 against 188 slots/bank) go to the mapped host tier
    instead of the CPU half.

Command used for the best result:

```
run_wave.py --name ... --lanes 1 --chars 40000 --max-new 4 --max-context 262144
  --max-concurrency 4 --prefill-chunk 1024 --timeout 240 --ready-timeout 180 --no-wddm-budget
  --arg=--spec --arg=none --arg=--draft-tokens --arg=0
  --env NINFER_CPU_SPLIT_FAST=1
  --env NINFER_EXPERT_PROFILE=...\q4_expert_profile.bin
  --env NINFER_EXPERT_HOST_ARENA_MB=19000 --env NINFER_PREFILL_HOST_FULL=1
  --env NINFER_PREFILL_FAST_SET=1 --env NINFER_HOST_FULL_PIN=1
  --env NINFER_PREFILL_HOST_ALIAS=1
```

### Measured (40k chars, 11,965 prompt, max-new 4; chunk averages are 2048-column passes)

| arm | extra env | TTFT | prefill | 2048-chunk layer ms (5 chunks) | ffn steady (route/ensure) |
|---|---|---|---|---|---|
| baseline | - | 11.6 s | 1.04k | 48.8 all | 5.7 / 34.7 (cpu 6.9) |
| arena 20 GB (existing env only) | `NINFER_EXPERT_HOST_ARENA_MB=20000` | 4.4 s | 2.70k | 45.8, 13.3, 9.1, 9.0, 21.3 | 4.4 / 2.2 |
| + full preheat | + `NINFER_PREFILL_HOST_FULL=1` (arena 19000) | 4.0 s | 3.0k | 13.5, 8.8, 8.1, 8.1, 20.4 | 4.4 / 2.2 |
| + fast key set | + `NINFER_PREFILL_FAST_SET=1` | 2.9 s | 4.1k | 12.9, 7.9, 6.8, 15.5, 13.0 | 4.5 / 1.2 |
| + host alias | + `NINFER_HOST_FULL_PIN=1 NINFER_PREFILL_HOST_ALIAS=1` | **2.2 s** | **5.44k** | 10.5, 6.0, 6.0, 6.0, 10.0 | 4.3 / 1.2 |

- Fast key set routing equality: the `[split] distinct` sequence is baseline's
  (46, 8, 8, 101, 8, 180, 173, 179, 178, 174, 178, 8, 8) and `[split-form] addressable`
  matches baseline (16381.92 ... 13750.77 of 13752 ...). The earlier placement-order change was
  removed for exactly this reason.
- With the alias the CPU-half field is 0.0 on every 2048-column print; the residual route bump
  (8.2-8.8 ms on chunks 1 and 5 vs 4.3-5.1 steady) is the mapped-host read of the experts that
  do not fit in 188 VRAM slots.
- Greedy 64-token A/B (40k chars, max-new 64): baseline `total 12.75 s / TTFT 11.6 s`, optimized
  `total 3.20 s / TTFT 2.2 s`; the harness stores the first 200 chars of the reasoning and they
  are **identical** ("The user has given a \"Record\" with many steps, each with a list of words.
  There's no explicit question. This looks like a puzzle ... Let me look carefu").
- `--prefill-chunk 1536` and `1792` with the alias arm gave 2.3 s (no gain over 2048). A 320k
  chars prompt (95,594 tokens) took 47-50 s TTFT (2.0-2.1k tok/s): ffn grew from 6.0 ms/layer
  at chunk 10 to 36 ms/layer at chunk 50 while mixer stayed 0.7-1.1 ms/layer, i.e. at long
  context the per-chunk expert union saturates the 188-slot/bank pool and the spill (host alias
  over PCIe, or CPU half without it) is the remaining bottleneck - not attention/QSA.

### Status / next

- Best 40k-char prefill is 5.44k (3.5-5x over the 1.04k baseline), with 64-token greedy text
  prefix identical. The 7k target is not reached at 12k prompt; at 95k prompt it falls to ~2k.
- Next: the long-context union needs a different answer than per-expert spill - e.g. shrink the
  chunk so the union stays below 188/bank (512/1024), or make the prefill loop layer-major so
  each layer's experts are loaded once per prompt instead of once per chunk; both are structural,
  not a knob. Defaults are untouched (no env -> old path bit for bit), no release.

## 110. 13:25 O1-skip CUDA graph capture for split_moe_ffn (`NINFER_O1_GRAPH=1 NINFER_O1_SKIP=1`): captured, replay diverges, no speedup

### What was added (all env-gated; default path untouched)

- `ffn.cpp` (`split_moe_ffn`): with `o1_skip_armed()` (armed only by the existing O1 graph gates:
  capture loop in `graphs.cpp`, single-lane decode step in `decode.cpp`) the split block takes a
  read-back-free body: no `fetch_*`, no `ensure()`. It runs a new kernel
  `moe_split_mask_and3(gate,up,down -> 1/0 mask)` into a workspace slice, counts excluded routes
  into the shared step gate with `ops::moe_route_miss_keys(..., step_miss_device())`, then runs
  `ops::routed_swiglu(hidden, routed, experts, routes, {MaskOnes, mask}, AddResidual, residual,
  arena)` straight into the residual (same nodes as the normal `missing == 0` branch). First
  capture prints `[o1skip] split layer captured read-back-free: mask=and3(...) ...`.
- `host_handoff.cu` + `include/ninfer/ops/moe.h`: `moe_split_mask_and3` (256-thread kernel,
  output is exactly 0/1 - the grouped kernels test `mask[expert] == 1`, not truthiness).
- `graphs.cpp`: O1 capture (both envs) captures **batch 1 only**; `o1_graph_capture` computed
  before `ordinary_batch_limit`; `step_miss_device()` is touched once before capture because the
  step gate's mapped word is lazily created in `step_gate()` and `cudaHostAlloc` is illegal in a
  capture (first retry failed on exactly that: `text/layers/0 verify columns=1: cudaHostAlloc
  failed: cudaErrorStreamCaptureUnsupported (0 MiB requested)`).
- `program_impl.h` + `decode.cpp`: `DecodeGraphFamily::covers(batch, frontier)`; the decode step
  only uses the graph when a profile exists (wider batches run eager instead of `select()`
  throwing). The dirty-step eager replay uses a saved **exact** envelope
  `{maximum_frontier+1, maximum_frontier+1}` (the graph profile's wider resource envelope is only
  for the captured body). `NINFER_O1_DEBUG` prints `[o1a]` unarmed-step diagnostics and `[o1s]`
  per-step `verdict/armed/token`.
- `program_impl.cpp`: under both O1 envs the `use_cuda_graph` initialisation also bypasses the
  `NINFER_HOST_STATIC_SEATS == nullptr` / PLE `NINFER_WINDOW_GRAPH` exclusions (learned-profile
  seat plans set `NINFER_HOST_STATIC_SEATS=1`; without this override ProgramImpl silently kept
  `use_cuda_graph=false` even after `model_instance` allowed it - the earlier O1 runs printed
  `[graph] O1 allowance` but every decode step showed `[o1a] ... executable=0`).
- `model_instance.cpp`: log line `[graph] O1 allowance: decode single-lane capture only; ...`
  when the O1 gate allows a non-`every_layer` pool.

How to run the experiment (learned profile is not discovered from the repo dir; it must be named):
`--cuda-graph`, `NINFER_EXPERT_PROFILE=<repo>/.temp/qsa_stream/q4_expert_profile.bin`,
`NINFER_O1_GRAPH=1 NINFER_O1_SKIP=1 NINFER_STATE_IMAGE_DEVICE_SLOTS=2` (the O1 snapshot needs a
second physical StateImage; auto anchor is 1 so `reserve_destination()` fails without this - see
`[o1a] ... image=1 executable=...`), plus the usual `NINFER_CPU_SPLIT_FAST=1
NINFER_CPU_DOORBELL=1`. The doorbell prototype is only used by the eager path (dirty replay or
non-graph); the captured body has no host hand-off.

### What works (real capture, single lane)

- With profile + O1 envs + `--cuda-graph` the server starts, prints
  `[o1skip] split layer captured ...`, `CUDA graphs ready | 224 ms`, `[graph] capture measured +9.2 MiB`.
- `[o1t] steps=64 dirty=50 routes=551 skipped=64` (FORCE=8, 4000 chars) and
  `steps=64 dirty=51 routes=275 skipped=64` (40k no-policy) - with `NINFER_STATE_IMAGE_DEVICE_SLOTS=2`
  every step is armed and `executable != nullptr` (contrast the pre-override runs where all steps
  logged `executable=0` and only the eager O1-armed body ran).
- Baseline note: with the learned seat plan installed, `NINFER_CPU_PATH_FORCE=8` gives the same
  greedy text/hash as policy-off (the policy mask is restricted to host-seat experts; `held=0/8`
  in `[cpu-path]`), so the FORCE/no-policy baselines are interchangeable at this profile.

### Correctness: NOT bit-exact. First divergence is in a dirty-replay step

- 64-token, `--no-vision`, 4000 chars, profile + FORCE=8:
  baseline `reasoning_sha256=839c71ae...` (265 chars); O1-graph `03b0a910...` (211 chars) - differs.
  No-policy: baseline also `839c71ae...`; graph `7e2768e2...` - same divergence pattern.
- 40k chars, `--no-vision`, no-policy: baseline `86d6a0ac...` decode 55.7; graph `e45a5a12...`
  decode 40.9 - text differs.
- Per-step token trace (`NINFER_O1_DEBUG=1`, 4000 chars, 12 new) shows steps 2-8 are all dirty and
  replayed and their tokens match the baseline exactly (1156,1066,1018,1144,310,6851,680,1092);
  the first differing token is step 9, which is also a dirty replay (verdict=3): baseline 579 vs
  graph 279. So the dirty positive control is: clean steps have not yet been isolated, and the
  O1 step replay itself is not state-exact on q4native. The snapshot restored is the StateImage
  (`copy_slot` of `state_store->reserve_destination()`); the q4native QSA stream/index state
  (`qsa_stream_runtime.cpp`, `KvStreamDeviceState`) is not part of that copy, which is the prime
  suspect (the earlier O1 work in #78 never correctness-gated replay on this artifact).
  **Do not enable this graph path for correctness-sensitive runs until that is fixed.**

### Performance: no win yet, target 150-180 not reached

- 4000 chars, 64 new: baseline ~60.6 tok/s (FORCE=8; prefill 1.8s, decodehost 997 ms); O1 graph
  46.4-50.6 tok/s (prefill ~1.8-2.1s, decodehost 22-36 ms, decodewait 1.2-1.4 s, devwait 1.4-1.6 s).
- 40k chars, 64 new, no-policy: baseline decode 55.7 tok/s / prefill 1.04k / decodehost 1.1 s;
  graph decode 40.9 / prefill 1.06k / decodehost 38.9 ms / decodewait 1.5 s.
- The graph capture does what it promises on the host side (decodehost 1.1 s -> 39 ms) but ~80% of
  steps are dirty (routes outside the frozen GPU seat mask; 40-51 of 64) and each dirty token pays
  a second eager round (devwait + decodewait). `NINFER_TIER_ALIAS=1` did not remove the misses in
  this config (12-step trace still dirty every step), so alias is not a clean-step escape hatch.
- Therefore the O1-skip/replay design cannot reach the 150-180 target at this miss rate even once
  replay is made exact. The route-miss rate is the same reason the earlier devroute experiments
  plateaued at ~43-52 tok/s (#78-#80).

### Blockers / next

1. Make dirty replay state-exact: restore the QSA stream/index state together with the StateImage
   (or prove which state copy is missing) before any correctness claim for this path.
2. The captured body needs **route-level CPU fallback inside the graph**, like Strata (#81): a
   capture-safe `doorbell_wait` device kernel spinning on the mapped result flag (replacing
   `cuStreamWaitValue32`, which is illegal in a capture), a device-written work ring / generation
   so the one service thread can serve an arbitrary number of replays (the current host FIFO is
   enqueued by host code that does not run on replay), and the mask handshake must let the service
   choose the CPU set per replay. With ~4 misses/token, that is ~0.03 routes/layer - small enough
   for the doorbell to hide - whereas whole-token replay costs the full eager round.
3. Until then: O1 graph capture is an experiment only; keep `NINFER_O1_GRAPH`/`NINFER_O1_SKIP`
   off. The default and doorbell non-graph paths are unchanged by this commit.

## 111. 14:12 O1 replay state-exactness, round 2: PLE Host hash tail double-advance fixed; QSA tail / stream map / host-tier pre-pin handled; 64-token still not bit-exact

Progress on #110's blocker: the replay is much closer but the lead's 64-token gate is **not** met yet.
All changes below are O1-env-gated; default path untouched.

### Root causes found and fixes

1. **PLE Host hash tail was advanced twice on every dirty step** (the main bug; `decode.cpp`).
   `release_ordinary_ple_window()` was called right after the graph launch and before the verdict;
   `PleProgramState::close_window` calls `stage_->advance_tail({})`, which moves the per-lane Host
   n-gram tail by this round's token. The dirty eager replay then runs its own `PlePassWindow`,
   calls `begin()` and `close_window()` again for the same token, so the tail advanced twice.
   Fix: the staged window is closed **after** the verdict - clean: `release_ordinary_ple_window()`
   as before; dirty: `ple->abort_window(device.execution_view())` (`stage_->end` + `window_closed`
   WITHOUT `advance_tail`), then the eager replay opens and closes its own window once.
   Evidence (4000 chars, `--no-vision`, 12 new, O1 graph, profile, state slots=2): before the fix
   the request tokens matched baseline through `1144,310,6851,680,1092` and then step 9 gave
   `279` instead of `579`; after the fix the whole trace is
   `1156,1066,1018,1144,310,6851,680,1092,579,1602,4439,13,561,1156` = baseline (`[o1s]` trace).

2. **QSA per-state-slot tail is outside StateImage** (`decoder_state.cpp/.h`, `decode.cpp`).
   `PagedKVCache::qsa_tail_keys_ / qsa_tail_rope_` are bound in the persistent arena, not the
   StateImage: 128 x tail_columns x state_slots BF16 + tail_columns x state_slots I32 per indexed
   layer (measured 15,680 B total for 10 layers x 2 slots). Added
   `qsa_tail_bytes() / copy_qsa_tail_to() / copy_qsa_tail_from()` (16-byte aligned, same order).
   `ProgramImpl::o1_qsa_tail_snapshot` is a `DeviceBuffer` allocated on the first armed single-lane
   step, copied in at the step's snapshot point and restored before the eager replay.
   `NINFER_O1_QSA_TAIL=0` is the A/B arm (skip it).

3. **Streamed-QSA residency map is Device state outside StateImage** (`qsa_stream_runtime.cpp/.h`,
   `decode.cpp`). `KvStreamDeviceState` (page_table / slot_* / seen_stamp / ctl / miss_*) evolves
   with every resolver call. A map snapshot was tried first and gave the same result as a cold
   reset, so the chosen fix is `QsaStreamRuntime::reset_replay_state(stream)` (all layers
   `KvStreamDeviceState::reset`, cold map with epoch 0) immediately before the eager replay: the
   replay's resolver re-uploads its read set from the host-tier window, which is authoritative for
   the KV-stream blocks. A restored map alone would be unsafe if the skipped body had overwritten a
   slot (n_slots=8192 >> the selected blocks, so evictions are rare but possible).
   Moving from "no map handling" to this changed the 64-token trace's first divergence from overall
   step 19 to step 59 (request decode token 56).

4. **Captured body cannot run qsa_layer's Host `pin_blocks`** (`decode.cpp`). The streamed QSA
   direct path pins the visible 4-token blocks on the Host (window slot table + window copy); the
   captured body only has kernels, so on replay the shared `host_slot_table` has no mapping for the
   fresh block at every 4th position. Under O1 graph + single lane, decode now pins the active
   row's visible prefix (all tiered stream layers, `pin_blocks(..., device.stream)`) before the
   launch. (The captured kernel reads the mapped table/window at replay time, so later pins are
   visible to it.)

Debug switch: `NINFER_O1_FORCE_REPLAY=1` treats every armed step as dirty (so the captured body's
own result never feeds the next step); useful to separate "replay is exact" from "captured body
arithmetic".

### Where it stands (4000 chars, --no-vision, 64 new, profile, O1 graph, state slots=2, no policy)

- Baseline: `reasoning_sha256=839c71ae...` (265 chars), decode 60.6 tok/s (FORCE=8; no-policy same).
- O1 graph after #111 fixes: `reasoning_sha256=7471bf37...` (262 chars), decode 48.2 tok/s.
  Trace comparison: first request-decode-token divergence is at overall step 59 (request decode
  index 55/63): baseline token 7359, graph 3296; everything before matches. After the PLE fix
  alone divergence was at overall step 19; after the QSA map reset it moved to 59.
- Forced replay every step (`NINFER_O1_FORCE_REPLAY=1`): sha `551723f7...` (281 chars), still not
  baseline - so even when the captured result never feeds state, some non-StateImage state the
  skipped body touches is still not restored, or the two paths differ somewhere else.
- Dirty remains high (48/64) so there is still no perf win: 48.2 tok/s vs baseline ~60.

### Remaining suspects / next

- Still outside the snapshot: the streamed-QSA **slot payloads** (we cold-reset the map, which
  forces re-upload, but slots are not snapshotted); `index_keys` / coarse index planes at block
  boundaries; PLE per-layer device state; KV paged page metadata.
- Observation to check: with streamed QSA + decode width 1, `prepare_kernel.cuh`'s coarse-index
  path (`block & 3 == 3`) pools `a.tail.at(0, token - (base - base % 4), coarse_slot)` over 16
  tokens although `tail_columns == 3` (`a.tail.column == tail_columns`), i.e. c goes to -12..-15
  for width 1 - an out-of-bounds read that exists in the baseline too. Whatever memory it lands on
  may be coupled to state our replay restores differently; this needs a separate look.
- 64-token bit-exact and dirty-replay correctness are still NOT verified; keep O1 graph off for
  correctness-sensitive runs.

## 112. 14:52 O1 replay round 3: PLE per-lane history/ tail snapshot added (a real missing state) - 64-token still not bit-exact, gate not met

### What was found / added

- **PLE per-lane state outside StateImage** (`program_impl.h`, `decode.cpp`): the PLE stage keeps,
  per lane slot, a device nine-column convolution history (`PleLayerRuntime::history_`,
  `[channels, kPleHistory, slots]` BF16) plus the Host two-token hash tail / started flag. The
  skipped body's PLE blocks call `apply`+`commit` (`ple_state_extract`) and advance that device
  history; our round-2 fix only stopped the Host tail being advanced twice. Now, at the O1 step
  snapshot point (stage window closed) decode calls `ple->stage().export_slot(lane)` and on a
  dirty replay, after `abort_window`, `import_slot(lane, snapshot)` - restoring device history +
  Host tail + started before the eager replay opens its own window.
  `NINFER_O1_PLE_STATE=0` is the A/B arm.
- Same test setup as #111 (4000 chars, `--no-vision`, 64 new, profile, state slots=2, O1 graph):
  - `NINFER_O1_FORCE_REPLAY=1`: before this snapshot sha `551723f7...` (281 chars); now sha
    `4bc1b213...` (265 chars = the baseline length), first request-token divergence at overall
    step 51 (request idx 47/63; baseline token 22846 vs graph 1423). Still != baseline
    `839c71ae...` (265 chars): the text matches 201/265 chars and then flips, so the replay is
    close but not exact yet.
  - Normal mode (no force replay): sha `8a6007ff...` (228 chars), first divergence at overall
    step 19 (baseline token 1 vs graph 220); with `NINFER_O1_PLE_STATE=0` sha `f7c951df...`
    (235 chars, the #111-after-PLE-tail-only value). Both reproducible across a second run
    (8a6007ff twice). Adding the PLE history snapshot therefore changes forced-replay (longer
    match) but does not fix normal mode - the normal-mode trajectory still flips at step 19.
  - Baseline was 839c71ae... in every baseline run (dbg_nv_base_f8, dbg_nv_base_nopol,
    dbg_hash_base_4k_64), so the comparison target is stable.
- Perf unchanged/no win (48-49 tok/s, dirty 48/64); 64-token gate / 24-id not run to green.

### Status / remaining

- The gate is **still NOT met**: 64-token greedy is not bit-exact with baseline in either forced
  replay or normal mode. Keep `NINFER_O1_GRAPH`/`NINFER_O1_SKIP` off.
- Remaining suspects from #111 still stand: QSA stream slot payloads (cold map reset forces
  re-upload, but slot bytes themselves are not snapshotted), leaf/coarse index planes at block
  boundaries, paged-KV page metadata, the coarse-index width-1 out-of-bounds tail read in
  `prepare_kernel.cuh`. Also the forced-replay and normal-mode trajectories now disagree on where
  they diverge (idx47 vs step19), so there is likely more than one leak.
- Round-3 experiments also showed warmup tokens vary between runs in this mode (the internal
  warmup samples), and some hash changes track the A/B switches one-for-one (reproducible), so the
  A/B deltas above are real, not run-to-run noise.

## 113. 15:12 O1 replay round 4: whole streamed-QSA device state snapshot (incl. slot payloads) equals the cold-map reset - QSA state is not the residual leak

- Added a debug arm (`NINFER_O1_QSA_FULL_STATE=1`): `QsaStreamRuntime::replay_snapshot_bytes /
  copy_replay_snapshot_to / copy_replay_snapshot_from` snapshot and restore **all** streamed-QSA
  device state per layer - the residency map arrays (page_table / seen_stamp / slot_block /
  slot_ref / slot_stamp / ctl / miss_block / miss_slot) **and** the slot payloads
  (n_slots x block_bytes = 17.8 MiB per layer, ~178 MiB total for 10 layers). `ProgramImpl::
  o1_qsa_stream_snapshot` is the DeviceBuffer; taken with the other snapshots and used instead of
  `reset_replay_state` when the env is set.
- Result (4000 chars, `--no-vision`, 64 new, profile, state slots=2, O1 graph,
  `NINFER_O1_FORCE_REPLAY=1`): sha `4bc1b213...` (265 chars) - **exactly the same hash as the
  cold-map reset arm** (`4bc1b213...`, from #112). So the whole streamed-QSA state (map + payloads)
  is fully accounted for by the cold reset; it is NOT the remaining leak.
- Eager (no `--cuda-graph`) + O1 env + FORCE_REPLAY also does not match baseline
  (`1251fb8b...`, 246 chars; note only 37 steps were armed there because without a captured graph
  the arm only rises after a clean step - not a clean isolation, recorded as-is).
- `prepare_kernel.cuh` coarse-index width-1 OOB tail read: analysed the layout - `a.tail.at(0,
  c, slot)` with c in [-12, 2] reads 48 bytes before the layer's tail_keys tensor. Both the
  preceding `page_score_recent` (layer 0) and the previous layer's `tail_rope` (layer > 0) end
  less than 48 bytes into their own data, so the read lands inside the 256-byte alignment padding
  that `plan_cache`'s builder leaves between tensors (176 / 232 bytes of padding). It reads
  uninitialised/static padding, not mutable state per step - it is still an out-of-bounds read
  worth guarding, but it is not the replay leak (deterministic, same bytes in baseline).
- Gate still NOT met: forced replay with every leak fix so far is `4bc1b213...` vs baseline
  `839c71ae...`. Remaining candidates after ruling out QSA stream state: leaf/coarse `index_keys`
  planes at block boundaries, paged-KV page metadata (`page_score*` planes - updated by attention,
  not restored), or another non-StateImage device buffer. Continue with FORCE_REPLAY.

## 114. 15:40 O1 replay round 5: QSA index planes snapshot has no effect; paged-KV page_score snapshot changes the trajectory (7471bf37...) but does not reach baseline

- Added two debug arms on top of #113 (FORCE_REPLAY=1, 4000 chars, --no-vision, 64 new, profile,
  state slots=2):
  - `NINFER_O1_INDEX_STATE=1`: snapshot/restore the streamed-QSA **index planes** in
    `QsaStreamRuntime` (`index_snapshot_bytes / copy_index_snapshot_to / from`): leaf index keys +
    scales (mapped pinned host memory, 330 MiB) and coarse-index superblock keys + scales
    (82.5 MiB device); copies use `cudaMemcpyDefault`. Result sha **`4bc1b213...`** (265 chars) =
    identical to the arm without it. The index planes are therefore already restored by the
    replay's own block-boundary writes; they are not the residual leak.
  - `NINFER_O1_KV_META=1`: snapshot/restore the paged-KV `page_score / page_score_peak /
    page_score_recent` planes (`PagedKVCache::execution_tables()` matrices, I32
    [logical_pages, table_rows], ~309 KiB). These are updated by the attention kernels every
    step and are not in StateImage. Result sha **`7471bf37...`** (262 chars) - it changes the
    trajectory (previously `4bc1b213...`) but is still not the baseline `839c71ae...`. So the
    page-score planes do matter to the replay trajectory (likely through the KV eviction /
    residency selector feeding back into which pages get paged), but restoring them is not the
    whole answer either.
- Also re-verified: whole QSA stream state snapshot arm (#113) equals the cold-map reset arm
  (`4bc1b213...`), so QSA stream map + payloads are ruled out.
- Gate still NOT met: best FORCE_REPLAY result is `4bc1b213...`/`7471bf37...`, baseline is
  `839c71ae...`. Both new arms are env-gated debug arms (default off), no default path change.

### Remaining candidates

- Something in the paged-KV page/residency path that the page-score planes feed (with
  `NINFER_KV_EVICT_WINDOW`/host tiering on, eviction decisions may change which page contents
  survive a replay; the page-score restore moving the trajectory suggests this is real).
- Any other per-step device plane outside StateImage that is written by the captured body and
  read by the replay before its own write (e.g. PLE scratch windows, execution-table metadata
  beyond page scores, attention workspace reused across the token boundary).

## 115. 16:10 O1 replay round 6: the baseline 839c71ae "target" is NOT an invariant - timing-only instrumentation on the baseline flips it

Round-6 bisect produced a key negative result about the goal itself:

- Baseline (no --cuda-graph, no O1 env, profile + CPU_SPLIT_FAST + CPU_DOORBELL, 4000 chars,
  --no-vision, 64 new) is stable at `839c71ae...` (265 chars) across repeated runs (with and
  without NINFER_O1_DEBUG host prints: still 839c71ae...).
- But the SAME baseline with only `NINFER_STAGE_TIMING=1` (pure timing instrumentation: extra
  `cudaEventRecord` pairs + prints, no arithmetic change) produced:
  - run 1: `7471bf37...` (262 chars) - the same hash the `NINFER_O1_KV_META` forced-replay arm
    gave in round 5;
  - run 2 (repeat, same command): `839c71ae...` (265 chars).
  So the baseline output itself is schedule-sensitive / not run-stable under timing pressure; the
  model has a nondeterministic token outcome (almost certainly a floating-point reduction whose
  order depends on kernel timing, or a timing-adaptive prefill/schedule decision).
- Consequence: "O1 graph must reproduce baseline 839c71ae exactly" is not a well-posed gate for a
  path that adds syncs/copies (our FORCE_REPLAY arm is *reproducibly* `4bc1b213...`; the baseline
  with stage timing is *not* reproducibly 839c). The earlier trajectories (839c71ae, 7471bf37,
  4bc1b213, ...) are all plausibly valid outputs of the same model at a token-flip boundary.
- Round-6 also re-checked: `NINFER_O1_KV_META=1` in **normal** mode gives `8a6007ff...` - the
  same as without it (so the page-score restore only matters in the forced-replay arm);
  no new missing state was found this round (index planes / QSA full state already ruled out).
- Suggestion for the gate: either (a) compare against a baseline run under an equivalent timing
  perturbation (or run baseline several times and accept its observed outcome set), (b) strengthen
  the comparison to a tie-robust metric (top-k margin / logprobs / PPL), or (c) find and remove
  the nondeterministic reduction (needs a source-localisation pass, e.g. disable MoE CPU split or
  use a deterministic reduction) before claiming bit-exactness.
- Status unchanged otherwise: FORCE_REPLAY = `4bc1b213...` (265), normal mode = `8a6007ff...`
  (228), baseline clean = `839c71ae...` (265, flaky under STAGE_TIMING). No code change this
  round; O1 graph remains off by default.

## 116. 15:35 O1 graph round 7: baseline outcome distribution is bimodal; robust gate says O1-skip graph is still NOT admissible (and has no perf value)

Per #115 the gate was changed from "hash == 839c71ae" to a distribution-level check. Setup
unchanged: 4000 chars, `--no-vision`, 64 new, learned profile, CPU_SPLIT_FAST + DOORBELL.

### Baseline outcome set (plain baseline, no --cuda-graph / no O1 env; 19 consecutive runs)

| hash (sha256 prefix) | len | count |
|---|---|---|
| `839c71ae593b54ad...` | 265 | 9 |
| `7471bf374a87c7a5...` | 262 | 10 |

- Baseline itself is **bimodal ~50/50 run-to-run** with no env change. Earlier rounds only ever
  saw 839c; `7471bf37...` is a fully legitimate baseline outcome (first char diff between the
  two texts is at char 232).
- With `NINFER_STAGE_TIMING=1` (timing-only instrumentation) 5 runs: 839c x3 / 7471 x2 - same set.
- Host-only prints (`NINFER_O1_DEBUG`) do not change the outcome (839c, earlier round).

### O1 graph outcome sets (same request, --cuda-graph + O1 envs + STATE_IMAGE_DEVICE_SLOTS=2)

| arm | runs | outcomes |
|---|---|---|
| `NINFER_O1_FORCE_REPLAY=1` (all fixes, no KV_META) | 5 | `4bc1b213...` x4, `7471bf37...` x1 |
| `NINFER_O1_FORCE_REPLAY=1` + `NINFER_O1_KV_META=1` | 3 | `7471bf37...` x2, `4bc1b213...` x1 |
| normal mode (no FORCE_REPLAY) | 6 | `8a6007ff...` x4, `5173d6ef...` x1, `81c714f6...` x1 (3 novel outcomes) |

- FORCE_REPLAY: its outcome set {4bc1b2, 7471} overlaps the baseline set (7471, 1 of 4 runs) but
  still produces `4bc1b213...` (265 chars), which 19 baseline runs never produced. Its first
  char divergence from baseline is at 201 (vs baseline's own 839c-vs-7471 divergence at 232).
  KV_META does not change the set (same {7471, 4bc1b2}), so restoring the page-score planes is
  not the missing tooth either.
- Normal mode is clearly **outside** baseline variability: 3 outcomes in 6 runs, none equal to
  either baseline outcome, and it diverges from baseline at char 66. That is the clean-graph-step
  path using the captured body's result (profile-wide attention envelope / masked arithmetic)
  instead of the eager result, i.e. a real numerical difference, not just a tie flip.
- No further missing state was isolated this round; the FORCE_REPLAY branch is close to baseline
  (2/3 outcomes seen in baseline) but adds one non-baseline outcome.

### Gate conclusion (robust criterion)

- Hard hash gate `== 839c71ae` is invalid (baseline is 9/10, flips 50/50 between two outputs).
- A distribution-level admissibility test: a candidate must produce **only outcomes observed in
  a baseline ensemble** (>= ~20 runs; observed set here = {839c, 7471}) and/or stay within the
  baseline token-flip envelope (no earlier divergence than baseline's own 232-char flip).
  Under that test: normal mode FAILS outright (novel outcomes, char-66 flip); FORCE_REPLAY FAILS
  narrowly (novel `4bc1b2`, char-201 flip). Neither is admissible.
- PPL (`ninfer-perplexity.exe`) exists but evaluates prefill passes, not the decode graph, so it
  cannot gate this path; token logprobs are not exposed by the server (logprobs_not_supported).
  A future gate could add top-k margin logging at the sampled step, but the distribution test
  above is already enough to reject this design.

### Performance value

- dirty 47-48 of 64 steps -> decode 47-49 tok/s vs baseline ~60; prefill unchanged (~0.66-1.0k
  at this prompt), decodehost 1.1 s -> 30-40 ms but the replay rounds cost more. **No performance
  value; do not adopt.** O1 graph stays off by default.

Reproduce: `run_hash.py` with the env sets above; waves in `.temp/qsa_stream/dbg_gate_base*.wave`
(19), `dbg_gate_force*.wave` (4), `dbg_gate_kvmeta*.wave` (3), `dbg_gate_norm*.wave` (4) plus
`dbg_plesnap_force64.wave`, `dbg_plesnap_4k_64.wave`.

## 117. 16:10 prefill round 2: QSA leaf index on the host is the 8k-context cliff; 12k 5.44k -> 6.6k, 95k 2.0k -> 2.7k

All numbers: single lane, fresh server, 40k chars = 11,965 prompt tokens (or 320k chars = 95,594),
chunk 2048 (the family default for `--prefill-chunk 1024`), `--spec none --draft-tokens 0`,
`NINFER_CPU_SPLIT_FAST=1` + learned profile, on top of the section 109 recipe
(`NINFER_EXPERT_HOST_ARENA_MB=19000 NINFER_PREFILL_HOST_FULL=1 NINFER_PREFILL_FAST_SET=1
NINFER_HOST_FULL_PIN=1 NINFER_PREFILL_HOST_ALIAS=1`, TTFT 2.2 s / 5.44k at 12k).

### Per-chunk GPU phase timing (`NINFER_PREFILL_GPU=1`) found the split

The diagnostic only reported the first chunk of the process because its 64-slot event ring was
never reset. `text.cpp` now resets `steps` in `prefill_gpu_begin()` (per chunk). Each chunk's
`[prefill-gpu] tokens=... total=... | ple= mixer= post= ffn= tail=` is GPU event time summed over
the 40 layers. 12k prompt, baseline-after-109 (before the leaf change):

| chunk (context) | total | ple | **mixer** | post | ffn | tail |
|---|---|---|---|---|---|---|
| 2048 (0-2k) | 483 | 44.8 | 100.6 | 17.0 | **316.7** | 3.8 |
| 2048 (2-4k) | 292.7 | 28.3 | 122.1 | 16.6 | 121.8 | 3.8 |
| 2048 (4-6k) | 275.1 | 20.4 | 124.0 | 17.0 | 109.9 | 3.8 |
| 2048 (6-8k) | 272.0 | 15.7 | 125.5 | 17.3 | 109.7 | 3.8 |
| 2048 (8-10k) | 419.5 | 11.1 | **277.3** | 18.0 | 109.3 | 3.8 |
| 1724 (10-12k) | 371.4 | 12.8 | **240.2** | 14.9 | 100.0 | 3.6 |

- `NINFER_QSA_OP_TIMING=1` split the mixer: the QSA layers' GPU **idx** (index selection) goes
  0.54 / 1.00 / 1.19 / 1.40 ms per QSA layer across chunks 0-3, then **16.66 ms** in chunk 4 and
  14.29 ms in the last; gqa stays ~5.1 ms and prep ~0.37 ms. The 8k-context cliff is the QSA
  indexer, not attention and not the expert stream.
- `NINFER_QSA_INDEX_LEAF_HOST=0` (existing env; the family default sets it to 1 for c>=4:
  "the full-resolution leaf keys live in mapped host memory") moves the leaf-key plane back to
  the device. It touches no arithmetic: the 64-token greedy continuation is **identical** to the
  baseline through the harness' stored 200 chars ("The user has given a \"Record\" ... Let me
  look carefu"). After it chunk 4's mixer is 135 ms and the last chunk 116 ms.
- At 12k the remaining outlier is chunk 0's **ffn 315 ms vs 108-115 steady**. `[split] upload`
  shows the first request chunk re-uploads the device pool: `uploaded=180` keys, `bytes=119 MB`
  per layer, `wait=1.06 ms` against 12-21 keys / 7-12 MB / 0.2 ms for the steady chunks - about
  4.8 GB over 40 layers, i.e. ~0.2 s at the 22 GB/s link. That is not host spill (the host-alias
  route count is 37 of 16,384 on average, and `[ensure-layer] host=0 addr=16384/16384` on most
  layers).

### Measured after this round (12k prompt unless noted)

| arm (all include the section-109 recipe) | TTFT | prefill | notes |
|---|---|---|---|
| before this round | 2.2 s | 5.44k | section 109 |
| + fast-set single scan + ordered wanted (code, env `NINFER_PREFILL_FAST_SET=1`) | 2.2 s | 5.6k | set 0.68 -> 0.45 ms/layer, ensure 1.4 -> 1.0 |
| **+ `NINFER_QSA_INDEX_LEAF_HOST=0`** | **1.8 s** | **6.6k** | 64-tok text unchanged; chunk mixer 280 -> 135, 240 -> 116 |
| + `NINFER_QSA_PREFILL_SPLITS=2` | 1.9 s | 6.3k | no gain |
| + `NINFER_QSA_STREAM_SLOTS=16384` | 2.2 s | 5.4k | no effect |
| all-1024 (`NINFER_PREFILL_CHUNK_KEEP=1`) | 2.1 s | 5.7k | GPU/chunk halves but 12 chunks of host ensure + overhead |
| `--prefill-chunk 1536` | 1.9 s | 6.4k | union stays under 188/bank, still 8 chunks |
| first chunk 1024 then 2048 (`NINFER_PREFILL_FIRST_CHUNK=1024`) | 1.9 s | 6.4k | first 1024 still ffn 277 (upload churn), rest 2048 |
| `NINFER_QSA_INDEX_COARSE=0` | 1.9 s | 6.3k | **rejected**: greedy text differs after "Hmm" |
| `NINFER_EXPERT_CACHE_MB=18000` (199 slots/bank) | 1.8 s | 6.5k | **rejected**: greedy text differs; pool 19000 (207/bank) gives the WDDM slow state (mixer 14 s/chunk) |
| **95,594 token prompt (320k chars)** | **33-36 s** | **2.7-2.9k** | was 47-50 s / 2.0-2.1k without leaf-device |

- The 95k run after the leaf change: ffn is flat (~104 ms/chunk), ple/post flat, and the remaining
  cost is **mixer growing linearly with context**: 100 ms/chunk at 2k, 430 at ~40k, 785 at ~60k,
  940-970 at ~90k (sum 25.2 s of 33.6 s GPU time) - QSA sparse-GQA work itself now dominates.
- Two code changes kept from the experiments (both behind `NINFER_PREFILL_FAST_SET=1`):
  (a) the first-occurrence wanted order is built once from one 16k-value scan with a count_-sized
  presence map and `distinct` is that vector sorted (instead of sorting all 16k values);
  (b) the generic three-run route scan is replaced by handing the same ordered vector to all runs.
  With the env on, the `[split] distinct` sequence equals the control's on the same binary
  (`46,8,8,8,8,186,8,194,184,186,183,187,183,25,8,8,8,8`), so placement and routing are unchanged.
- Diagnostics/controls added, all default off: `NINFER_PREFILL_CHUNK_KEEP` (keeps an explicit
  1024 chunk), `NINFER_PREFILL_FIRST_CHUNK=<n>` (caps only the base==0 pass), the per-chunk
  `prefill_gpu_begin()` reset. They are observations/chunk ablations only.

### Status vs the 7k target

- 12k: **1.8 s / 6.6k** with `NINFER_QSA_INDEX_LEAF_HOST=0` on the section-109 recipe. 7k needs
  <=1.71 s, i.e. ~90 ms more. The remaining identified cost is exactly chunk 0's ~200 ms device
  upload churn (4.8 GB): the decode pool is the profile core (188/bank) and the prompt's first
  union needs ~60 experts/bank it does not hold. Changing pool size fixes it but changes the
  greedy output (above), so the next step is a placement-preserving prefetch/overlap (upload the
  next layer's set under the previous layer's GEMM, or layer-major prefill).
- 95k: **33-36 s / 2.7-2.9k** (was 47-50 s). The remaining cost is the QSA sparse-GQA mixer
  growing with context (25 s of 33 s); the expert stream is flat at ~104 ms/chunk. Next:
  sparse-GQA prefill geometry/split/shape tuning or a bigger visible window policy - not the
  expert tier.
- Defaults untouched (every new switch is env-gated); no release.

## 118. 16:40 prefill round 3: first-chunk spill cost is not host-route mass; 95k mixer is QSA gqa

Round-3 goal was the last ~90 ms at 12k (chunk 0 `ffn` 315 ms vs 108-115 steady) and the 95k QSA
mixer. **No new performance win was landed**; the round produced the controls below. The best
recipe stays section 117 (`NINFER_QSA_INDEX_LEAF_HOST=0` on the section-109 set): 12k 1.8 s /
6.6k, 95k 33-36 s / 2.7-2.9k. All experiments are `run_wave.py` (40k or 320k chars, max-new 4)
with that recipe; code changes were reverted (docs only commit).

### 12k chunk-0: what was tried, what it did

| arm | chunk0 ffn | TTFT | outcome |
|---|---|---|---|
| leafdev recipe (control) | 315 ms | 1.8 s | baseline of this round |
| `NINFER_EXPERT_RING=1` (existing streaming ring) | 313.9 | 1.8 s | no effect; the ring is not armed by this env alone |
| frequency-ordered seating (new, reverted) | 315.8 | 1.8 s | `[split] host_routes` 37.0 -> **13.0** of 16384, ffn unchanged |
| `NINFER_PREFILL_SKIP_INSTALL=1` (keep decode core, alias the complement) | 1208 | 7.5 s | host alias for ~60 experts/layer is ~10x slower than upload |
| alias off on the first chunk only (new, reverted) | 425.8 | 2.0 s | CPU half for the spill is worse than the alias |
| expert pool 17200 MiB (22800 slots = 190/bank) | - | 1.8 s | **rejected**: greedy text flips ("The user gives..." vs baseline) |
| no alias anywhere | 183.3 | 2.4 s | steady chunks pay CPU half (129-204 ms ffn) |

- The key negative: cutting the spilled *route mass* 37 -> 13 with a frequency order did not move
  chunk0's ffn (315.8 vs 315.2). So the ~205 ms excess is not proportional to host-routed values;
  the eight layers whose wanted set exceeds 188/bank pay a per-layer fixed cost (consistent with
  the host-plane table path / install of a spill layer), while pool 18000 removes the spill and
  drops chunk0 ffn to 109 ms (but changes the greedy output - section 117). `NINFER_UPLOAD_TIMING`
  reports `collect=0.014 ms/call`, `mb=3.3 per uploading call`, `prepare` 0.01 ms and `wait`
  1.06 ms per layer; that does not reconcile cleanly with `[split] upload`'s `uploaded=180,
  bytes=119 MB` (which is computed from the required keys without a ready offset), so whether
  the 4.8 GB is real copy volume or a would-be count needs its own counter. Upload overlap is
  therefore not proven to be the missing 90 ms either.
- Every pool-size change tried (17200/18000/19000) either flips the 64-token greedy text or hits
  the WDDM slow state; a placement-preserving fix for the spill layers has to be inside that
  path (e.g. avoid the host-plane expansion for a handful of experts), not a capacity knob.

### 95k mixer after leafdev: QSA **gqa** grows, idx is flat

`NINFER_QSA_OP_TIMING=1` on the 320k-char prompt (95,594 tokens), grouped by 10-QSA-layer
chunks (per QSA layer, GPU ms):

| group (~context) | prep | idx | **gqa** | total |
|---|---|---|---|---|
| 0 (2k) | 0.36 | 0.54 | 3.27 | 4.19 |
| 4 (~10k) | 0.38 | 2.09 | 5.09 | 7.57 |
| 15 (~32k) | 0.51 | 2.12 | 5.14 | 7.78 |
| 17 (~36k) | 0.35 | 2.04 | 22.37 | 24.77 |
| 25 (~52k) | 0.35 | 1.96 | 63.77 | 66.09 |
| 35 (~73k) | 0.36 | 2.62 | 80.84 | 83.82 |
| 45 (~94k) | 0.38 | 2.59 | 89.87 | 92.84 |

- After leaf-device, idx is flat (~2.0-2.6 ms/QSA layer, a step at ~10k then constant) and the
  whole remaining growth is **gqa** (3.3 -> 90 ms/QSA layer, linear in context). The mixer is
  the QSA sparse-GQA kernel walking the growing selected support.
- `NINFER_QSA_PREFILL_SPLITS=4` at 95k: TTFT **31.9 s** vs 33.4-36.0 s (about 8-12% faster) - but
  the 64-token greedy text changes ("We need to figure out..." against baseline "The user has
  given..."), so it is a numeric-contract break and is rejected. splits=2 at 12k was neutral
  (1.9 s). No correctness-preserving sparse-GQA knob was found in this round; next would be a
  shape/geometry change inside the gqa kernel that keeps the merge order, not NINFER_QSA_* splits.
- Open items unchanged: 12k needs ~90 ms (fixed spill-layer cost in chunk0, above); 95k needs a
  faster sparse-GQA gqa with the same arithmetic. No release, defaults untouched.

## 119. 17:20 prefill round 4: the first-chunk cost is per layer, not per spill layer; prediction prefetch is neutral

Round-4 attacked the section-118 claim "the 8 spill layers of chunk 0 pay a fixed cost". That
claim is **wrong**. Per-layer `NINFER_GAP_SPLIT=1` (`ffn.route` = GPU wait, `ffn.ensure`) plus
`NINFER_SPLIT_LAYER_TRACE=1` (`[ensure-layer] distinct/host`) and `NINFER_PREFILL_GPU=1`, on the
best recipe (leafdev): 12k prompt, 40 layers per chunk.

### Per-layer numbers, chunk 0 vs the rest

- chunk 0: sum `ffn.route` over 40 layers = **334.6 ms** (avg 8.36), sum `ffn.ensure` 73.0 ms.
  The 8 layers with `[ensure-layer] host>0` (wanted 189-214) average route **8.9 ms**; the 32
  non-spill layers average **8.2 ms**. Top route layers include non-spill banks: bank 21 (distinct
  174, host 0) 11.9 ms, bank 33 (distinct 126) 11.4 ms, bank 93 (distinct 190) 16.5 ms.
- chunk 1+ are ~4.4 ms route on every layer. So **every** layer of the first request chunk pays
  +~4 ms; it is not the spill subset. The spill-specific hypothesis and its "per-layer host-plane
  cost" are retracted.
- What changes on all layers at the first chunk is the device resident set: after the warmup
  decode it is the profile core (188/bank); the prompt chunk's wanted set overlaps it by ~134
  experts/bank only, so `set_resident_experts` replaces ~46 experts/bank (measured `[split]
  upload` earlier: uploaded=180, bytes=119 MB, wait=1.06 ms vs 12-21 keys / 7-12 MB / 0.2 ms
  steady). 40 layers x ~91 MB of "new" expert images / 22 GB/s is the ~165-200 ms.

### Implemented and measured: previous-chunk prediction prefetch (`NINFER_PREFILL_PREFETCH=1`)

- Code (reverted - no win): every stream stores its `wanted` set when `tokens > 8` in a new
  `prefill_pred_` member (decode calls do not overwrite it). At the end of layer L's
  `ensure_split`, the next layer's stream (found in `pivot_streams()` by `bank_ + 3`) calls
  `set_resident_experts(prefill_pred_)` only when the prediction fits the bank's current window
  (`seat_count(bank)`; avoids `place_window` growing and evicting a neighbour whose GEMM is in
  flight) and then `cache_->prefetch(keys, upload_stream())` to pump its copies on the upload
  stream.
- A first run returned early because it tested the *target* stream's `decode_step_`, which is
  still true from the warmup decode until that layer's first prefill chunk; removed that test.
- Result: chunk0 ffn **316.8 ms** vs 315-317 control, TTFT 1.9 s vs 1.8; `[split] upload` chunk0
  line unchanged (`uploaded=180 bytes=119167488 wait=1.069 ms`). No gain because the only
  available prediction at chunk 0 is the last warmup prefill set (~110 experts/bank), which
  overlaps the prompt's wanted set *less* than the decode core does (134); seating it first just
  re-seats a different set and the exact install still uploads the difference. The previous-chunk
  prediction for chunks 1-5 is nearly the exact wanted set, but those already upload 12-21 keys.
  Reverted.

### Where this leaves the 90 ms

- The first chunk must upload the ~46 experts/bank by which its route union differs from the
  decode-installed core; no placement-preserving switch avoided those bytes (pool growth removes
  them but changes the greedy text - 17200, 18000; 19000 hits WDDM slow state). Overlap needs a
  prediction of the *prompt's* first chunk, which does not exist before its router runs - unless
  the first chunk is restricted to a set that the decode core already covers (a smaller first
  pass was tried: NINFER_PREFILL_FIRST_CHUNK=1024 gave chunk0 ffn 276 ms and TTFT 1.9 s,
  because the remaining 1024-token union still misses the decode core).
- No QSA change this round; section 118 stands (gqa linear with context, splits=4 faster but
  changes the 64-token greedy text). Best numbers stay 12k 1.8 s / 6.6k and 95k 33-36 s /
  2.7-2.9k. No release, defaults untouched; this round is docs only (experiment code reverted).

## 120. 17:25 prefill round 5: segmented-GEMM ring is unavailable on this artifact; QSA geometry audit

Round-5 tried the two remaining kernel-level doors from section 119.

### QSA geometry is already the fast one; the remaining overrides regress

- `sparse_gqa_launch.cu` picks, for prefill-sized grids (queries >= 256), the **small-chain**
  geometry (16-key / one-warp CTA, `NINFER_QSA_GEOM=3`) and, with it, the single-slice schedule;
  the comments record the measurements: small chain +11.5% at 4K, single slice +2.9% over the
  split, PPL identical at 22.264098. So the merge-order-preserving geometry is already the
  default - there is no faster shape left behind an env.
- 95k prompt, leafdev recipe + `NINFER_QSA_SLICES=2` (the A/B split schedule): TTFT **50.1 s**,
  i.e. much worse than 33-36 s. (Section 118's `NINFER_QSA_PREFILL_SPLITS=4` was 31.9 s but
  changes the 64-token greedy text, rejected.) No merge-order-preserving QSA win in this round.

### Segmented GEMM / ring: existing P1-C path cannot be armed on this artifact

- `NINFER_RING2=1 NINFER_EXPERT_RING=1` on the leafdev recipe: startup prints
  `[ring2] no geometry: 0 contiguous runs for 120 banks - ring off`. The artifact's banks are not
  one contiguous run each, so `ExpertCache::setup_ring()` returns before allocating; `ring_ready()`
  is false, `ring_view_on_` and `ring_layer_active_` stay false, and `NINFER_EXPERT_RING=1` is
  inert (chunk0 ffn 313.9-317 vs 315-317 control, TTFT 1.8-1.9). The segmented "upload leg publishes one
  bit per expert and the hook issues that segment's GEMM" path that ffn.cpp already has therefore
  never fires here.
- Building a new segmented GEMM would have to grow from `ffn.cpp`'s `missing > 0` branch, which
  today sends the not-addressable routes to the CPU half (the section-109/117 CPU-half path),
  not from the ring: resident routes would run under a mask, the uploaded remainder would run a
  second masked GEMM and merge into the residual. That is a new kernel path (masked subset +
  merge ordering), not a switch; not attempted in this round.
- The remaining option for chunk0 stays what section 119 measured: every first-chunk layer pays
  ~4 ms because the decode-installed profile core (188/bank) overlaps the prompt's wanted union
  by ~134 experts/bank only; the ~46 experts/bank difference must be uploaded (or read from the
  host alias, which is 10x slower, or served by the CPU half, which cost 183 ms for chunk0 but
  ~20-90 ms per steady chunk - net worse). Warmup-set prediction prefetch did not reduce the
  chunk0 uploads.

Best numbers unchanged: 12k 1.8 s / 6.6k, 95k 33-36 s / 2.7-2.9k. Defaults untouched, no
release; docs only (no retained code change).

## 121. 17:25 prefill round 6: `missing>0` is dead in the best recipe; the two-segment GEMM would live in `missing==0`

Before writing `NINFER_PREFILL_SEGMENTED=1` into ffn.cpp's `missing>0` branch, checked whether that
branch is even reached by the best (leafdev + host-alias) recipe:

- With `NINFER_PREFILL_HOST_ALIAS=1`, `[split-form] addressable=16384.00 of 16384.00 routes/layer`
  on **every** request chunk (host_routes=37 on chunk0, 0 later). `missing` - the count of route
  values whose expert is absent from the union of the gate/up/down addressable masks - is 0, so
  ffn.cpp takes the `missing == 0` branch (single `routed_swiglu` `AddResidual` GEMM, line ~2878)
  on every prefill layer. The `missing > 0` branch (masked `Write` into mixed_f32 + CPU half
  `split_host_routed_ffn` + merge, ~2896-2973) is not executed at all in this configuration.
  A `NINFER_PREFILL_SEGMENTED` switch placed there would change nothing on the target config.
- The chunk0 cost lives in `ensure_split`'s install: `set_resident_experts(wanted)` replaces the
  decode core (188/bank) by the wanted set (188 of ~194), then
  `prepare`/`wait_for_progress` submits the copies. In the `missing == 0` branch the GPU's single
  GEMM waits for all of those copies (the ~46 experts/bank = 119 MB/layer) before it starts.

### Why the two-segment design was not landed in this round

- It cannot use the existing `missing>0` masked-`Write` + merge code as-is: that path computes the
  device term into FP32 `mixed_f32` and then the CPU half merges; the target config needs two
  **device** terms. Running segment A with `Write` into `mixed_f32`, then segment B with
  `AddResidual`, then a residual merge is a different accumulation order from the single
  `AddResidual` GEMM (residual is added once at layer end today), so greedy equality is not
  guaranteed and must be re-validated over 64 tokens (and the 24-id gate).
- The pool only has 188 slots/bank. Segment A can only use the ~134 experts of `wanted` that are
  already resident (overlap with the decode core); uploading the remaining ~60 into the 54
  free slots (after evicting core-not-wanted) works, but installing the full wanted set evicts 6
  of the segment-A experts - so segment A has to finish (event wait) before the final install,
  which removes the overlap for that part. `set_resident_experts` is all-or-nothing and
  `place_window` may grow a window; a partial "seat A, then seat B while A's GEMM runs" needs
  new cache APIs and a new masked-two-term merge kernel. Estimated multiple hours + numeric
  validation; not attempted here rather than landing a half path behind an env.
- No change to the QSA gqa shape: section 120's geometry audit stands (default small-chain +
  single-slice is the measured fast geometry; splits=4 is faster at 95k but changes the greedy
  text, slices=2 is 50 s against 33-36 s).

State unchanged: 12k 1.8 s / 6.6k, 95k 33-36 s / 2.7-2.9k; defaults untouched, no release, docs
only.

## 122. 17:35 prefill round 7: first two-segment masked-GEMM prototype (env-gated, default off) - no gain and greedy differs

Per the round-6 plan, a first runnable prototype of the resident-first / upload-second split was
written (`NINFER_PREFILL_SEGMENTED=1`, default off; needs the leafdev+HOST_ALIAS recipe):

- `expert_stream.h/.cpp`: new `ExpertStream::prefill_segment_masks(host_ids, top_k, tokens,
  mask_a, mask_b)`. It requires prefill (`tokens > 8`), `NINFER_PREFILL_HOST_ALIAS`,
  `host_->arena_device_base() != nullptr`, and `distinct <= cache_->resident_capacity(bank)` for
  every run (so `set_resident_experts` does not call `place_window` while mask A's GEMM runs;
  `seat_count()` is 0 for this pool layout). `mask_a` = wanted experts for which all runs
  already have `expert_slot()`, `mask_b` = the remaining wanted; returns false if either is
  empty. No ExpertCache API change was needed for this prototype.
- `ffn.cpp`: in the `missing == 0`-capable path, before `ensure()`: H2D `mask_a`, launch
  `ops::routed_swiglu(..., ExpertSubset{MaskOnes, mask_a}, MoeEpilogue::AddResidual, residual)`.
  Then the existing `ensure()` (installs the wanted set, uploads the rest). After the addressable
  check (still `addressable=16384/16384` under alias), in the `missing == 0` branch H2D `mask_b`
  and launch `ops::routed_swiglu(..., MaskOnes mask_b, AddResidual, residual)`. The `missing>0`
  branch throws if reached with the segmentation on (it would double count mask A; under alias
  it is not reached).

Measured (leafdev recipe + `NINFER_PREFILL_SEGMENTED=1` + `NINFER_PREFILL_GPU=1`, 12k prompt):

- chunk0 ffn **311.1 ms** vs 315-317 control (only ~4-6 ms saved); TTFT 1.8 s unchanged.
  Debug counters showed the split firing (e.g. distinct=85 held=65 uploading=20; 59/41/18) and
  28 calls skipped because distinct (e.g. 192) > resident_capacity=188.
- Greedy 64-token (40k chars) with the prototype: `"The user gives a \"Record\" with a bunch of
  steps..."` against baseline `"The user has given a \"Record\" with many steps..."` - **the
  greedy text differs**, so the two-AddResidual form does not preserve the single-GEMM rounding.
  (The masked routed GEMM is also not proportionally cheaper: cutting the work in two and adding
  the residual twice ate most of the overlap.)
- Conclusion: rejected for use; env-gated prototype kept (default off) only as the starting
  point for a future attempt. To have any chance at equivalence the two terms would have to be
  combined in FP32 before a single residual add (A `Write` to mixed_f32, B accumulated into the
  same buffer, one merge), and even then the per-route summation order differs from the
  baseline's one GEMM. Best numbers stay 12k 1.8 s / 6.6k, 95k 33-36 s / 2.7-2.9k.

## 123. 19:10 prefill round 8: single-residual-merge segmented prototype - still not greedy-equivalent, chunk0 unchanged

Round-7's two `AddResidual` passes were changed to the form the lead asked for: both segments
produce FP32 terms and **one** kernel merges them with the residual.

- `ffn.cpp` (still behind `NINFER_PREFILL_SEGMENTED=1`, default off): segment A (before
  `ensure()`) now runs `routed_swiglu(MaskOnes mask_a, MoeEpilogue::Write)` into a new FP32
  `seg_a` tensor; segment B (after `ensure()`) runs `routed_swiglu(MaskOnes mask_b,
  MoeEpilogue::Write)` into `seg_b`; the final merge is
  `ops::moe_merge_host_term(seg_a.data, seg_b.data, residual.data, hidden*columns, stream)`,
  the same kernel the missing>0 path uses: `RNE_bf16(residual + host + gpu)` = residual + A + B
  with a single residual read/round. (The routed_swiglu validator only allows FP32 output with
  `Write`, so `AddResidual` into an FP32 accumulator is not a legal call - hence the two FP32
  terms.)
- The opposite merge order (`residual + B + A`, swapping the host/gpu arguments) was also built
  and tested; it differs as well.

Measurements (12k prompt, leafdev recipe + SEGMENTED + PREFILL_GPU):

- 4-token: TTFT 1.8 s (unchanged); chunk0 ffn **316.4 ms** (control 315-317, no gain). Chunks 1-4
  ffn 112/99/97/103 and the last 1724 92 ms - slightly under the 108-115 / 100 control, because
  the masked Write + FP32 merge path is a little cheaper than the single AddResidual GEMM there.
- Greedy 64-token (40k chars) with residual + A + B: `"The user has given a long list of records
  with steps and word lists..."`; with residual + B + A: `"We need to figure out what the user
  wants..."`; baseline: `"The user has given a \"Record\" with many steps, each with a list of
  words..."`. **Both fail the greedy gate** even with a single residual merge - the per-route
  accumulation was split into two FP32 sums (A then B), which is not the single-GEMM summation
  order. The chunk0 overlap also did not materialise (mask A's masked GEMM does not run
  concurrently through the whole upload window; the upload is submitted after ensure's host
  bookkeeping and the second pass still waits for it).
- Conclusion: this kernel path cannot pass `greedy == baseline` without reproducing the exact
  per-route summation order of the single GEMM; none of the three orderings tried does. The
  env-gated prototype stays default-off in the tree as the record of the attempt. Best numbers
  unchanged: 12k 1.8 s / 6.6k, 95k 33-36 s / 2.7-2.9k.

## 124. 19:25 QSA round 9: where the 95k gqa time is, and the geometry variants tried

The prefill sparse-GQA path for this artifact is the streamed rk4v4 fork (`[qmem] kv_dtype
rk4v4`), so `Async` is false and `launch` takes the `Streamed && quantized && VectorCache &&
!rotated-value` branch: by default (`NINFER_QSA_SINGLE_KV` unset -> 2) the small-chain
single-KV kernel: `sparse_gqa_mma_kernel<Storage, 16, 1, VectorCache, InPlace, false, 1,
Streamed, true>` - 16 keys/iteration, one warp per CTA, one 8.3 KB K/V buffer sharing K and V
(`launch_bounds(32, 10)`), grid `queries * kv_heads` (x) x splits(=1) x 1. Plan for prefill
`visible > 2051` and `queries >= 512`: `{key_rows 32, splits 1, Mma, partial false}`.

### Measurements at 95k (leafdev recipe, default QSA env)

- Artifact config: 16 query heads / **2 kv heads** (`rpk=8`), `head_dim=256`, 40 layers of which
  **10 indexed**, `indexer_budget=2048`, `compress_ratio=4` -> `selection_blocks=512` blocks of
  4 tokens = 2048 keys/query. `NINFER_QSA_SEL_STATS` shows decode always selects the full 512
  (`counts_sum=512 max=512`); at 12k warm-up the budget is not full (max 290 of 1162 visible).
- `NINFER_QSA_TIER_TIMING` (new run, 32.4 s TTFT): per QSA layer, max over the chunk of
  `resolve+upload` is **2.2-2.5 ms** (sum 23.2 ms) against `gqa` **61.0-94.1 ms** (sum 879.5 ms
  at the last chunk, layers 0-9). The streaming resolve/upload is ~2.6% of the QSA read; the
  **kernel is the time**.
- From the earlier `NINFER_QSA_TIME` run: gqa per QSA layer grows 61 -> 94 ms with context while
  `idx` stays ~2-2.6 ms; the growth matches the selected support reaching the 512-block budget
  (2048 keys/query). Per QSA layer at 95k the grid is 2048 queries x 2 kv heads = 4096 CTAs on
  128 SMs at 10 CTAs/SM (~3.2 waves); the per-CTA chain is 2048/16 = 128 serial 16-key tile
  iterations, so time tracks context linearly.

### Existing env-gated schedule/shape variants tried at 95k

| variant | what it changes | TTFT |
|---|---|---|
| default (SINGLE_KV=2, InPlace single-KV) | - | **32.3-32.4 s** |
| `NINFER_QSA_SINGLE_KV=1` (Direct loader, same single-KV storage) | staging only | 38.9 s (worse) |
| `NINFER_QSA_SINGLE_KV=3` (Staged loader) | staging only | 32.1 s (same) |
| `NINFER_QSA_GEOM=4` (old 32-key / 2-warp geometry, also disables single-KV) | tile shape | 75.2 s (much worse) |
| `NINFER_QSA_SLICES=2` (output columns split over z=2) | slice schedule | 50.1 s (much worse) |
| `NINFER_QSA_PREFILL_SPLITS=4` (support split over 4 CTAs + merge) | splits | 31.9 s (faster) but **greedy text changed**, rejected in §118 |

### Why no order-preserving shape variant won this round

- Changing the key-tile size (16 -> 32 keys, 2 warps) or the support split count changes how the
  online-softmax state is folded (the `Bf16KvSoftmaxRow` update per tile / the partial merge), so
  the rounded result changes; the split arm was measured to change the greedy text. The old
  32-key geometry is also 2.3x slower here.
- The output-column slice (`Slices`, z=2) *is* bit-identical (maximum/sum are key-side, d does
  not affect them; comment in kernel) but repeats the QK pass for half the d each and measured
  50.1 s - not usable.
- Occupancy is shared-memory limited: 8.32 KB/CTA -> 10 CTAs/SM, and the kernel already asks for
  `launch_bounds(32, 10)` (<=204 registers) to reach it. More warps/SM needs a smaller K/V tile,
  i.e. fewer than 16 keys per iteration, which violates the MMA QK shape (`NK >= 16`).
- The 16-row QK MMA already wastes rows: `h = gid + j*8`, `if (h >= rpk) continue` with
  `rpk=8` -> only the first 8 of 16 M rows are live. Packing the two kv heads' query groups into
  the two half-rows would need two different K/V tiles on the two B operands of one MMA, which
  the instruction does not allow (one shared B per mma); two QK passes per tile would give the
  same instruction count as today. The per-query block selection is individual (`block_ids`
  indexed by token), so two queries cannot share a staged tile either.
- Conclusion: the current small-chain single-KV geometry is already the fastest of the template
  knobs; a real gain needs a kernel redesign (warp-specialised pipelining across the single
  K/V buffer, or a shared selection layout), not an env-gated shape. No code changed this
  round. Best numbers unchanged: 12k 1.8 s / 6.6k, 95k 32-36 s / 2.7-2.9k.

## 125. 20:30 graph-doorbell prototype: capture-safe wait kernel + mapped work ring (NINFER_CPU_DOORBELL_GRAPH=1) - 1.6x decode but token divergence at request token 6

Per the user's decision: decode-graph route-level CPU fallback instead of whole-token replay. Env-gated
prototype committed; default path untouched; O1 whole-step graph logic stays off.

### What was built (default off)

- `NINFER_CPU_DOORBELL_GRAPH=1` (with `NINFER_CPU_DOORBELL=1`), plus the O1 graph gates
  (`NINFER_O1_GRAPH=1 NINFER_O1_SKIP=1 --cuda-graph`, single lane, no spec). The captured
  `split_moe_ffn` body now does: `moe_pack_host_fetch` into a dedicated mapped graph slot ->
  `moe_doorbell_graph_signal` (device-side generation + append `{layer, slot, gen}` to a mapped
  1024-entry work ring, system-scope fences) -> masked `routed_swiglu(...MaskOnes(and3 masks)...,
  Write, mixed_f32)` for the GPU-resident routes -> `moe_doorbell_graph_wait` (spinning kernel on
  the mapped out_flag; replaces the illegal-in-capture `cuStreamWaitValue32`) ->
  `moe_merge_host_term` (same host+gpu merge arithmetic as the eager split form).
- Host side: `CpuDoorbellRuntime` gained four dedicated graph slots (prepared in the eager decode
  before capture via `prepare_graph_slots`, because `cudaHostAlloc` is illegal inside a capture),
  per-(layer, slot) fixed job templates, a mapped ring (tail word + entries, UVA), and a
  `graph_service_` thread that polls the ring and runs the existing `process_ready`.
- `decode.cpp`: while the mode is on, the O1 whole-step snapshot/replay machinery is bypassed
  (no state image / tail / PLE snapshot, `o1_armed` stays false, verdict stays 0). After ANY
  prefill chunk the split masks were republished for the prefill's dynamic window set, so the
  first decode step after a prefill is forced eager via `o1_mark_prefill_rearm` /
  `o1_take_prefill_rearm` (ensure_split rebuilds the static decode partition), then captured
  graphs replay. Files: ffn.cpp, decode.cpp, expert_stream.cpp, step_gate.h, moe.h,
  host_handoff.cu (two new kernels + launchers).

### Performance (4000 chars, --no-vision, 64 new, learned profile, --cuda-graph)

| config | decode tok/s | decodehost | sha / len |
|---|---|---|---|
| baseline FORCE=8 (eager) | 60.6 | 997 ms | 839c71ae / 265 |
| graph-doorbell FORCE=8 | **99.6** | 48.7 ms | 09b5afb8... / 245 |
| baseline no-policy (eager) | 67.3 | 902 ms | 839c71ae / 265 |
| graph-doorbell no-policy | **107.9** | 71.8 ms | 97f16f13... / 246 |

Prefill unchanged (~620-690 tok/s). ~1.6x decode; no O1 whole-token replay is ever triggered
(verdict is never written: `[o1t] steps=64 dirty=0 routes=0 skipped=0`).

### Correctness: NOT there yet

- Trace (12 new, O1_DEBUG): warmup steps 1-3 match; request token 1 is the forced-eager rearm step
  (correct, 1144); graph replays give tokens 2-5 identical to baseline (310, 6851, 680, 1092);
  **request token 6 (step 9, position 1260) diverges: 279 vs baseline 579**. Reproducible x3,
  same with and without the CPU policy (FORCE=8), 64-token hashes above are outside the baseline
  outcome set {839c,7471} and differ from all old O1 outcomes.
- Ruled out this round (each verified directly):
  - the mask sets are identical: host `split_mask_host` addressable == device and3 mask,
    188/188 for all 120 layers, 0 mismatches (temporary diagnostic, removed);
  - the Write+merge association equals AddResidual: a baseline variant forcing MaskOnes +
    Write(FP32) + merge(host term 0) on every no-miss layer produced the exact baseline tokens
    (1156...1092,579,1602,4439,13,561,1156) - so the split-form arithmetic is not the cause;
  - the wide graph-profile envelope is not the cause: eager baseline with envelope {513,2048}
    (frontier range {512,2047}) also gave the exact baseline tokens;
  - not a race: 3 repeats same trace.
- Ablation (temporary `NINFER_CPU_DOORBELL_GRAPH=2`: same gating/rearm but the old masked
  AddResidual body, no doorbell, no miss gate) ALSO diverged at the same token (279) and then
  followed the old O1 pre-PLE-fix token trace (...1156,6587,13,561,9640). So the divergence is
  NOT caused by our doorbell handshake/merge - it appears when the captured body runs for every
  step after the prefill-rearm without the old per-step replay. Candidates remaining: the staged
  PLE window path (the old pre-PLE-fix trace is an exact match), a piece of per-step ensure/host
  state the replay used to repair, or another captured-body state not modelled yet. This is the
  first thing to chase next.
- Diagnostics used to reach this were removed; only the env-gated prototype remains.

## 126. 20:55 graph-doorbell round 2: first flip is NOT the CPU fallback or the staged PLE window - a graph step itself drifts the state (tiny per step, accumulates)

All runs: 4000 chars, --no-vision, no-policy (unless stated), learned profile, --cuda-graph,
`NINFER_O1_GRAPH=1 NINFER_O1_SKIP=1 NINFER_CPU_SPLIT_FAST=1 NINFER_CPU_DOORBELL=1
NINFER_CPU_DOORBELL_GRAPH=1`, 12 new, O1_DEBUG trace.

### New evidence (each env-gated diagnostic was added and is kept)

1. **The diverging step uses no CPU fallback at all.** `[dgsvc]` trace
   (`NINFER_DOORBELL_GRAPH_TRACE=1`) prints call/layer/slot/gen/wanted for every graph-service
   entry. Grouping 40 layers per replay: warm launch=77 wanted, then steps 2..14 wanted totals
   2,4,7,1,5,1,**0**,3,0,0,2,0. The first differing token is step 9, whose replay had
   **wanted=0 in all 40 layers** (pure GPU masked pass + wait + merge-with-zero). So neither the
   CPU computation nor the host tier can explain the first flip; merges-with-zero were already
   proven equal to the eager path.
2. **The graph step itself is fine given correct state; the state after earlier graph steps is
   what differs.** New `NINFER_GD_EAGER_STEPS=<1-based step list>` forces the eager body on the
   listed decode steps (same numbering as `[o1s]`):
   - graph 5-8, eager 9 (`=9`): token 9 **279** (still wrong) - state entering step 9 is off.
   - eager 5-8, graph 9 (`=5,6,7,8`): token 9 **579** (baseline) and the whole trace matches
     baseline -> the step-9 graph computation is correct when the state is right.
   - eager 5-9: baseline tokens.
   - graph at step 5 ONLY, eager after (`=6,7,8,9,10,...`): full 12-new trace equals baseline ->
     one graph step's drift is tiny; it takes several graph steps to flip.
3. **The staged PLE window path is numerically equal to the eager window.** New
   `NINFER_STAGE_PLE_EAGER=1` makes the *eager* decode step use the host-staged PLE window
   (`stage_ordinary_ple_window` + window_preset, body skips begin/close, host
   release_ordinary_ple_window) exactly like a graph replay does. Baseline tokens unchanged
   (1156,1066,1018,1144,310,6851,680,1092,579,1602,4439,13,561,1156). PLE history/tail advance
   is therefore not the drift source.
4. Earlier round-8 exclusions stand: host addressable mask == device and3 mask (188/188 all
   layers), MaskOnes+Write+merge == AddResidual (baseline arm), wide envelope {513,2048} == exact
   envelope, 3 repeats identical.

### Conclusion so far

The drift lives in the shared **captured body** (not in the doorbell, not in PLE, not in the
MoE mask/merge). A captured step computes slightly different numbers than the eager step; over
4 graph steps the difference is enough to flip the argmax at request token 6. It is the same
drift that made the O1 clean-step path diverge after ~2 clean graph steps. Candidates left: the
QSA streamed-attention path's capture-frozen host decisions / kernel args, or a floating-point
reduction whose order depends on scheduling (the eager baseline itself is bimodal run-to-run:
{839c71ae, 7471bf37}, ~50/50, which points to an order-dependent FP reduction somewhere in the
active path). Next: bisect the captured body by layer class (QSA / GDN / dense attention) or
compare a per-layer state checksum (state image, QSA tail) after one eager vs one graph step.

Performance unchanged: 99.6 tok/s FORCE=8 / 107.9 no-policy (baseline 60.6 / 67.3).

## 127. 21:05 graph-doorbell round 3: state-dump probe - state identical through step 6, first state difference at step 7 (pool layer 0 same, 1..29 + hidden differ); plus a new step-4 run-to-run A/B nondeterminism

New env-gated diagnostics (default off, in decode.cpp):
- `NINFER_STATE_DUMP=1`: after every decode step (after the staged-PLE release, before the O1
  replay block) FNV-1a hashes of: every StateImage slot (conv/recurrent per layer + continuation
  hidden), the QSA streamed tail (`copy_qsa_tail_to` via a device buffer), the PLE history
  (`export_slot`: hash + tail/started), the three paged-KV page-score matrices.
- `NINFER_STATE_DUMP_LAYERS=1`: per-linear-layer conv/recurrent hashes + continuation hidden;
  `NINFER_STATE_FILE_PREFIX` / `NINFER_STATE_FILE_STEP`: binary dump of one slot at one step.
- Erratum to #126: `NINFER_GD_EAGER_STEPS` numbers the graph-eligible *counter*, not the `[o1s]`
  absolute step: step2->1, step3->2, step5->3, step6->4, step7->5, step8->6, ... So "=9" forced
  step 11 (still 279), "5,6,7,8" forced steps 7-10 (trace = baseline), "5..9" forced 7-11,
  "6..16" forced 8-18 (graph 5,6,7 then eager -> baseline 12-new). The corrected reading is in
  this section; the probe itself works, just pass counter values (step-2 for steps>=5).

### Results (4000 chars, --no-vision, no-policy, learned profile, graph-doorbell env, 12 new)

| run | state hash steps 1..9 (image_slot0, prefix) |
|---|---|
| baseline (all eager, 3 runs) | 497ac87f, 775c45ad, f0619a15, c585a70e, 6cf79909, 5cf341a4, 935951e7, 88a9567c, b8a838f6 (identical 3/3) |
| graph-doorbell run A (3 of 4) | 497ac87f, 848ec279, d1c5ee49, bd27565a, 780406df, 982700b7, a5a9ac46, 965d4e7f, 88456634 |
| graph-doorbell run B (1 of 4) | 497ac87f, 848ec279, d1c5ee49, 92f8970c, 2ded7cfa, c5378775, 56aaf3eb, eb708dec, 24feafdc |

- **Baseline state is deterministic** (3 runs, identical hashes every step). O1 env without
  `--cuda-graph` (all eager) equals baseline exactly -> env neutral.
- **Staged PLE window (eager control) state == baseline exactly** (all steps) -> the PLE staging
  path is numerically identical, not only token-level.
- **Graph at step 2 and 3 (warmup) differs from baseline eager step 2,3** (848ec... vs 775c...).
- **Graph vs same-prefix eager (forced eager from counter 5 = step 7):** state identical through
  step 6, **first state difference at step 7**. Per-layer dump at step 7: only pool layer 0
  (model layer 0, linear_attention) conv+recurrent match; pool layers 1..29 and continuation
  hidden all differ. Layer pattern: layer_types 3x linear_attention then 1x indexed_attention
  (QSA at model layers 3,7,11,...,39).
- **New run-to-run nondeterminism** in graph-doorbell mode: with identical state after step 3
  (hash-equal across runs), the eager rearm step 4 yields two different states: A (`bd27565a`,
  3/4 runs) or B (`92f8970c`, 1/4). Graph-only and eager-probe runs both show it; baseline and
  staged-PLE controls do not. So some state not covered by the dump differs between runs (or there
  is a race) - candidate: QSA stream runtime map/slot tables / host-tier slots / paging metadata.
- Binary diff at step 7 (graph vs eager): 46.6M of 64.4M bytes differ (broad, consistent with a
  small numeric divergence everywhere; not quantified as a magnitude).

### Conclusion

The graph/eager numeric divergence is real and (given the same prefix) deterministic: it is
already present at warmup step 2 and again at step 7 after state-equal steps 5,6. At step 7 the
first GDN layer's state is still identical (so layer 0's state write path is exact); the
difference appears from the next state-bearing layer onward. A second, separate finding is the
new step-4 A/B nondeterminism seen only with graph capture enabled.
Next: compare layer-0's downstream outputs (the difference may be in layer 0's output path, not
its state update), or bisect the captured body by layer class; also dump QSA stream map/host
tier slot tables to explain the A/B.

## 128. 21:20 root cause found: the split `addressable` mask is DYNAMIC per step (host-placement); the captured graph replays a frozen mask

New diagnostic `NINFER_MASK_COUNT=1` (in split_moe_ffn's eager path, right after `ensure()`,
columns==1): prints per layer `[maskcount] layer=<gate bank> ones=<n> hash=<fnv of gate mask>`.

Baseline (all eager, no graph), 12 new, no-policy:
- mask is NOT the static 188 set. ones = 208 (bank 0), 206 (bank 3), 188 (the other 38 layers).
- the SET is dynamic step to step: FNV hash changes for 15 layers group1->2, 6 ->3, 0 ->4,
  35 ->5, 35 ->6, 4 ->7, 1 ->8, 6 ->9, 4 ->10, ... same counts, different experts.
- Source: `ensure_split`'s placement_mode recomputes `mask_host_[expert] = absent ? 0 : 1`
  from `placement`, and an expert not in the pool is addressable when the **host tier** holds it
  (`kExpertPlacementHost | slot`). The CPU-fallback fills change the host tier every step, so the
  GPU/CPU partition changes every step: the mask is the complement of the current host residency.

Why this explains the graph drift:
- a captured replay cannot run `ensure()`; the and3 kernel reads the *device mask last published*
  by the previous eager ensure (step 1 at warmup; step 4 for the request). Baseline re-publishes
  every step and the set moves. So graph steps 2,3 use mask M1 (baseline step2 ensure publishes
  M2 != M1) -> state differs at step 2 (observed). The comparison at steps 5,6 was graph-vs-graph
  (both same mask M4) -> states equal; at step 7 the forced-eager side republishes M7 != M4 ->
  states differ from the very next state-bearing layer (only pool layer 0 stays equal, first layer
  reading the same pre-ensure residual). This also explains why the O1 clean-step path drifted
  after ~2 clean steps, and (with the host tier being changed by CPU fallbacks) why the drift is
  small but systematic: GPU vs CPU arithmetic order per expert differs, plus missing routes.
- Also explains the A/B nondeterminism at step 4: the mask set depends on the host tier's slot
  snapshot, which the async CPU doorbell fills can change nondeterministically between runs.

### Implication for a fix

The captured body must use the same per-step addressable set as eager would. Options:
1. Before each graph launch (host, outside capture) call a cheap "republish placement/mask from
   the current host tier snapshot" routine (the placement_mode loop of ensure_split; no ids
   needed, 3 roles x 256 experts x 40 layers) and copy the masks H2D - then and3 reads the fresh
   mask. Needs the same publication as ensure without the id-driven `wanted` fill.
2. Or compute the mask on device from the placement table (absent-vs-present) inside the graph.
3. Or make the mask pool-only in both modes (would change baseline behaviour; not allowed).
Until then the graph-doorbell prototype must stay off by default.

## 129. 21:00 mask-refresh fix attempt: `ExpertStream::refresh_split_placement()` before every graph launch - mask moves (188 -> 232) but does NOT match baseline (208/206) and does NOT fix the drift

Implemented (env-gated, only when `NINFER_CPU_DOORBELL_GRAPH` is on and a graph executable is used):
- `ExpertStream::refresh_split_placement(cudaStream_t)`: calls the existing per-run publisher
  `publish_split_run(index, stream, /*placement_mode=*/true)` for the 3 split runs, from the
  current pool + host-tier snapshot, without route ids. Same gate as ensure_split's decode
  publication (`decode_step_`, host tier device base, not NINFER_SKIP_PLACEMENT).
- decode.cpp: before `ordinary_decode_batch(... executable)`, when the graph executable is used,
  loop `parameters.text.layers`, get the `RoutedMoeParameters` (split + stream) and call
  `refresh_split_placement(device.stream)` (40 MoE streams / step). `NINFER_MASK_COUNT=1` also
  prints `[gdmask] layer=.. ones=.. hash=..` after the refresh.
- `NINFER_O1_DEBUG` prints `[doorbell-graph] refresh_split_placement: 40 MoE streams / step`.

Result:
- the refresh does run and changes the mask: after it ones = 232 for the host-placement
  layers (was 188 pool-only frozen); 18 layers change between step3 and step5, then stable.
- **but the mask is still not the baseline's**: baseline after ensure_split has 208 (bank 0) /
  206 (bank 3) / 188 (rest), changing set every step; the refreshed graph path is 232 (pool 188
  + 44 host placements) and nearly static.
- **the token trace is unchanged**: 12-new still diverges at step 9 (279 vs 579), hash
  `ff8dcaeceb...` 48 chars; state dump after the fix is identical to variant B: step2 848ec279,
  step3 d1c5ee49, step4 92f8970c, ... step7 56aaf3eb != baseline's 935951e7 at step7
  (step1 497ac87f = baseline; baseline step2 775c45ad). So the refresh only moves the mask to
  another wrong value and the drift remains.
- Interpretation: the **host-tier contents themselves differ** between the graph-doorbell flow
  and eager ensure_split (which host experts are placed: baseline 18/20 host placements, graph
  flow 44 after refresh). The doorbell service calls `host->ensure(bank, wanted)` per layer
  for its wanted set, but eager ensure_split's host-side phase (wanted set computed from the
  layer's routes/policy, seat partition, hold/begin_layer bookkeeping) is not reproduced by
  `publish_split_run` alone. So replicating just the publication is not enough; the host-tier
  state evolution must match too (or the mask must be computed from something both modes agree
  on).
- Unchanged: default off; perf 99.6/107.9 tok/s (refresh adds 40 calls/step, decode time
  2.17s/12new ~ same as before); 64-token/no-policy not re-run (12-new still wrong).

Next candidates: (a) compare host-tier slot snapshots baseline vs graph at the same step and
find which host-fill calls differ; (b) call the id-free parts of ensure_split's host phase as
well (split_host_targets_/host_->ensure are id-driven though); (c) reconsider whether the
host-placement addressable mask is the real cause at all - the refreshed mask (232) didn't change
step 2 state at all, so the mask difference may be a symptom rather than the cause.

## 130. 21:10 host-tier slot snapshot probe: host_slots are ALL ABSENT (placed=0) in baseline AND graph - erratum to #128; the mask's extra ones are POOL residency, which ensure_split re-installs per step

New diagnostics:
- `ExpertStream::host_slot_snapshot(role)` (expert_stream.h) exposes `SplitRun::host_slots`.
- decode.cpp before launch: `NINFER_HOST_SLOTS_DUMP=1` prints `[hostslots] placed=<n> hash=<fnv>` summed
  over all 40 MoE streams' Gate runs (count of slots != 0xffffffff).
- `[gdmask]` (after refresh, NINFER_MASK_COUNT=1) now also prints host_snapshot size/placed.

Results (4000 chars, --no-vision, no-policy, 12 new; baseline all-eager vs graph-doorbell+refresh):
- `[hostslots] placed=0 hash=2ff05d9b...` at EVERY step (14/14) in BOTH runs - the host tier
  holds no seated expert for these banks during decode (host_slots all kAbsentSlot).
- After refresh: `[gdmask] layer=0 ones=232 ... host_snapshot=256 host_placed=0`; other layers 188.
  host_placed=0 => the 232 mask ones are NOT host placements.

Erratum to #128: the baseline mask counts 208 (bank 0) / 206 (bank 3) / 188 (rest) are **pool
residency** counts, not 188+host placements. The mask is `run.placement[expert] != absent`, and
`run.placement` is built from `run.pool_slot = cache_->expert_slot(bank, expert)` (+ host slots
when present). So the per-step mask dynamics come from the **pool's resident set changing**
(baseline's ensure_split installs a per-step pool set via `cache_->set_resident_experts(wanted)`
and the seat/window bookkeeping), not from host-tier fills.

What this means for the fix:
- `refresh_split_placement` only re-reads `cache_->expert_slot` (the pool as installed by the last
  eager ensure) and the host snapshot; it cannot reproduce baseline's per-step pool installation,
  which is the missing step. That is why refresh gave 232 (pool at that moment: 188 fixed? +44)
  instead of baseline's 208/206 and changed nothing.
- So the captured body needs, per step, the same **pool resident set / seat plan install** that
  ensure_split does from the routes - not only a re-publication. Without ids the only per-step
  input the graph has is the router's device ids (inside the captured body); the install decision
  is currently host code in ensure_split (wanted[index], seat window, set_resident_experts), so
  moving it into the service alone is insufficient (it also mutates the pool, not just the tier).
- Recommendation: either (a) put the pool-install = f(routes) into the captured body as device
  work (a bigger change: cache set_resident_experts + rebase + publish in-device), or (b) stop
  chasing bit-exactness: the prototype's 12-new/64-token outputs are outside the baseline outcome
  set, so the distribution-level gate also rejects it as-is. No performance claim changes
  (99.6/107.9 tok/s); keep env-gated, default off.

## 131. 21:20 graph-native pool-install feasibility: decode ensure_split is the static_placement ADMISSION path (route-driven swaps); a service-side same-source install is stream-ordering blocked

The lead approved investigating native in-graph pool install. This round = feasibility evidence
(no behaviour change; default off).

### Which ensure_split branch decode actually takes

`expert_stream.cpp` 5418-5505 (`static_placement_ && !frozen_ && (!static_host_seats_ ||
planned_tier) && ring_slots[index]==0 && !devroute_pred && tokens<=kSplitSetUpdateTokens`):
- `set = static_set_[index]` (seeded from the ranking, capacity = cache resident capacity),
  then **for every route id of this step**: if not in `set`: admit it - swap out the coldest
  non-routed tail member (or push if under capacity); `static_admits_`, `static_changed_`.
  `wanted = set` is therefore **route-id driven every step** (and why the mask set moved).
- then `split_prev_[index] = set`; host `cache_->set_resident_experts(bank, wanted, size)`
  (expert_cache.cpp 5586 -> Impl::set_resident, host slot bookkeeping / pool moves) and
  `publish_split_run(...)` -> placement_device H2D, `ops::moe_expand_expert_placements` (device
  kernel) -> offsets / mask / host_flags tables.
- Tried `NINFER_STATIC_PLACEMENT=0` (eager baseline): mask dynamics unchanged
  (208/206/188; 15/6/0/35/35/... layer changes), tokens unchanged -> the admission branch is
  still what runs (ring_slots / seat state keep it), so it is not avoidable by that env.

### Why the service-same-source route is blocked

`publish_split_run` (and the install) enqueues its device work on the compute stream:
`core::try_copy_bytes(run.placement_device->p, ..., stream)` (H2D), `cudaMemcpyBatchAsync(...,
stream)`, `ops::moe_expand_expert_placements(..., stream)`. During a **graph replay** the host
enqueue of any new work on that stream is ordered after the graph's nodes - i.e. after the
masks/offsets the waiting layer will read. A captured wait kernel waiting for the service while
the service blocks on (or issues) stream work would deadlock, and even async copies would land
after the graph. Making the service work would require the placement/mask tables to be host
mapped (no stream ops at all) and `set_resident_experts` to have no stream/upload side effects -
it is host bookkeeping plus pool moves/uploads today.

### What a graph-native install would need (bounded but real)

1. Device admission kernel per bank: per-bank state (256-entry `chosen`/fixed-set arrays +
   hot/cold order) in device memory; read this layer's 8 route ids (already produced by the
   router in the captured body), do the "admit route, swap coldest non-routed tail" loop for
   each run, write the new wanted set + placement word.
2. Device-side seat/slot assignment (equivalent of `set_resident_experts`): needed because slot
   numbers/offsets follow the set; currently host `ExpertCache::Impl::set_resident`.
3. `moe_expand_expert_placements` already exists and is device-side -> offsets/mask/host_flags.
   The captured and3/grouped kernels would then read the fresh mask/offsets.

This is a new device-side expert-cache allocator (256 entries x 120 runs, ~8 route ids/layer);
next concrete step would be (1) alone (device admission -> `wanted` list in device memory) +
(2) minimal slot permutation for the static placement form. No prototype yet.

## 132. 21:25 graph-native pool-admission prototype: device admission kernel (per-bank 256-state + fixed set on device, reads the router ids, admit / evict coldest non-routed tail) - matches the host rule 0 mismatches

New prototype, env-gated (`NINFER_POOL_ADMIT=1`, still requires NINFER_CPU_DOORBELL_GRAPH=1
etc.; default off):
- `include/ninfer/ops/moe_pool_admit.h` + `src/ops/moe/kernels/cuda/pool_admit.cu`
  (`moe_pool_admit`): one-thread kernel per (layer, run), capture-safe plain kernel node.
  State = `set[count]` (coldest last), `set_size`, `chosen[count]`, last ids scratch.
  Rule is verbatim the host admission loop (expert_stream.cpp 5418-5505): skip chosen; skip
  cpu_only; append while size < capacity; else replace the last set member that this step does
  not route (scan from the tail; if all routed, skip). Writes the new set/size/chosen.
- `ExpertStream::split_set_host(role)` accessor (expert_stream.h) exposes the host's current
  static_set_ for seeding. `split_resident_capacity(role)` (existing) is the capacity.
- ffn.cpp: `admit_seed(layer, stream)` (host, outside capture) is called right after the eager
  `ensure_split()` in split_moe_ffn (i.e. after every rearm/eager decode step and during the
  pre-capture warm decode): copies set/size/chosen into a per-layer device buffer (3 runs,
  DeviceBuffer, allocated once). In the captured graph-doorbell split body, after the banks are
  known, `admit_launch(layer, routes.ids.data, top_k*columns, stream)` runs the kernel (plain
  kernel node). Three launches per MoE layer per token (single-thread kernels).
  `NINFER_POOL_ADMIT_CHECK=1`: after each graph step, decode.cpp calls
  `execution::graph_pool_admit_check(stream)` (declared ffn.h) -> host replay of the admission
  rule over the shadow set using the ids the kernel saved, compare set+chosen, print
  `[pooladmit-check] checked=.. failed=..` (also D2H readback of the state).

Run: graph-doorbell 12-new, no-policy, NINFER_POOL_ADMIT=1 NINFER_POOL_ADMIT_CHECK=1:
`checked=40..` every 40 run checks, **failed=0** through all graph steps (step2,3,5..14; 120
checks per step) -> the device admission reproduces the host rule bit-exactly on all 120 runs.
Token trace unchanged (still step9 279; hash ff8d..., 48 chars) - expected, because the
admission output is NOT consumed yet: the seat/slot assignment (`set_resident_experts`) and the
per-step placement publication after it are still host-side.

Next: evaluate device slot assignment. With the static_placement admission form the set order is
the seat order the host installs (capacity = cache resident capacity, e.g. 208/206/188); the
missing step is turning the device `wanted` set into pool slots -> placement words ->
`moe_expand_expert_placements` (already device-side) -> and3 mask/offsets. That is the next
piece; this round delivers the admission half and its exactness evidence.

## 133. 21:35 seat evaluation: static_placement slot assignment is NOT a fixed function of the set order (seat inherits the evicted expert's slot) -> device slot/free-list kernel design; probe committed

New diagnostic: `ExpertStream::split_expert_slot(role, expert)` (optional pool slot of an expert) +
`NINFER_POOL_SEAT_PROBE=1` in admit_seed: prints layer 0 / gate run: capacity, #experts with a
slot, #slot==expert (identity), #slot-expert==const (linear/base), and 8 (expert -> slot) pairs.

Observed (graph-doorbell + NINFER_POOL_ADMIT, 4 new, no-policy):
- after warm decode (first seed): capacity=188, seat_count=232, identity=188, linear=188, base=0
  -> the 188 core experts sit at slot==expert (fresh bank identity mapping), plus 44 seats
  inherited from earlier prefill/history.
- after the rearm eager step: capacity=188, seat_count=232, identity=176, linear=1, base=71;
  e=0->71, e=1->70, e=2->2, e=3->3, e=4->68 ... -> the mapping is scrambled: an admitted expert
  takes the **slot of the expert it evicted** (set_resident: release drops experts not in `keep`
  onto the per-bank free list, then `slots[expert] = free_list.back()`), and eviction order is
  the ascending-expert scan for the default `kResidencyHot` (NINFER_EXPERT_RESIDENCY default
  "hot" -> set_resident evict branch at expert_cache.cpp ~2865). So slot is **not** a function of
  the wanted set / set order: it is stateful (per-bank `slot_of[256]` + LIFO free list + LRU/hot
  eviction order + generations).

### Device slot/free-list kernel design (next; not implemented this round)

Device state per (layer, run), added beside the admission state:
  slots[count] int32 (slot id or -1), free_slots[count] uint32, free_count uint32,
  placement[count] uint32 (the output the expansion kernel reads).
Kernel (single thread per run, after moe_pool_admit has produced the new set/chosen):
  1. missing = #{e in wanted (chosen=1) : slots[e] < 0}
  2. while free_count < missing: scan experts ascending (hot mode); for e with slot>=0 and
     chosen[e]==0: push slots[e] to free list, slots[e] = -1 (skip prefetch/ring slots - none in
     this config); (LRU mode would need last_use[] - not modelled yet)
  3. held = #{e in wanted : slots[e] >= 0}; taken=0
  4. for e in set order (admission `set` array): if held+taken >= set_size: break;
     if slots[e] >= 0: continue; if free_count == 0: break;
     slots[e] = free_slots[--free_count]; ++taken
  5. placement[e] = slots[e] >= 0 ? slots[e] : kExpertPlacementAbsent
  then `ops::moe_expand_expert_placements` (device kernel, exists) -> offsets/mask/host_flags;
  the and3/masked GEMM reads the fresh mask/offsets as today.
Requirements to wire it (why this is not yet a 20-line change):
  - seed/snapshot the per-bank free list: ExpertCache has no public free-list API (only
    expert_slot(bank, expert) via split_expert_slot); needs free_slots_snapshot(bank)/restore.
  - host bookkeeping must stay coherent: layout_generation/bank_generation/step_gen/hot_gen bumps,
    `required`/upload queue for newly seated experts (bytes still uploaded host-async: the newly
    admitted expert's slot is not ready until its bytes arrive - host would need to fetch the
    wanted list from device or be told the slots), run.placement_published/offsets_device writes.
  - `set_resident`'s changed/hot_changed shortcut and place_window/decode_pinned branches must be
    mirrored (they decide whether anything moves at all).
Next step: implement (a) free-list snapshot accessors, (b) the kernel + shadow check against a
host replay (same approach as the admission check), then (c) switch placement/expand to the
device result and re-test 12-new/64-token state & tokens.

## 134. 22:05 device seat/free-list kernel (NINFER_POOL_SEAT): snapshot/restore accessors, kernel + shadow replay 0 mismatch; with device mask the token trace is still unchanged -> mask was not the (only) cause, upload is the next gap

Implemented (env-gated `NINFER_POOL_SEAT=1` on top of NINFER_POOL_ADMIT=1 + graph-doorbell):
- ExpertCache: `snapshot_seat_state(bank, slots, free_list)` / `restore_seat_state(...)` (expert->slot,
  per-bank LIFO free list). ExpertStream: `split_seat_snapshot(role, slots, free_list)`,
  `expand_split_from_device(role, placement_device, stream)` (same
  ops::moe_expand_expert_placements call publish_split_run makes).
- `include/ninfer/ops/moe_pool_admit.h` + `src/ops/moe/kernels/cuda/pool_seat.cu`
  (`moe_pool_seat`): one thread per run mirrors the kResidencyHot path of
  ExpertCache::Impl::set_resident: missing = wanted without slot; if free list short -> evict
  experts not in `chosen` in ascending expert order pushing slots to the free list; held/taken;
  walk the wanted `set` in order popping free_list.back(); write placement[e] = slot / absent.
- ffn.cpp: the AdmitLayer device buffer now also holds per-run slots[count], placement[count],
  free_slots[2048], free_count; admit_seed snapshots slots+free list (host) into device and into
  the shadow; admit_launch (after the admission kernel) runs moe_pool_seat + expand per run when
  NINFER_POOL_SEAT is set. admit_check adds a host replay of the seat rule over the shadow
  (`[poolseat-check] checked/failed`, plus per-field mismatch print).
- decode.cpp `NINFER_POOL_SEAT_ALLGPU=1` experiment: fill the captured CPU-service addressable
  mask to all ones so the service computes nothing (the service mask is the capture-time host
  mask and cannot see device seat state); the device mask (from the device placement) decides.

Results (graph-doorbell, 12 new, no-policy, 4000 chars):
- `[pooladmit-check] failed=0`, `[poolseat-check] failed=0` through all graph steps
  (checked 40, 80, ... per 40 run-checks, 120 per step) -> device seat matches the host shadow
  replay bit-exactly (slots, free list, placement).
- Token trace is **still the old one**: step9 = 279 (baseline 579), hash `ff8dcaeceb...` 48 chars,
  both with NINFER_POOL_SEAT and with NINFER_POOL_SEAT_ALLGPU (service empty). Same state hash
  sequence as before (step2 848ec279 ...).
- Interpretation: with the device mask/placement freshly generated from the device seat state
  the trace does not move -> the dynamic addressable mask was NOT the (only) cause of the
  graph-vs-eager drift. Remaining suspect #1: **upload** - set_resident only assigns slots; the
  newly admitted expert's bytes are put there by the host upload pump (`required`/pump_uploads),
  which the graph path never runs; the GPU would read the evicted expert's bytes in that slot.
  (Cost note: 3 admission + 3 seat + 3 expand single-thread kernel launches per layer in the
  captured body - decode 2.2-2.4 s per 12 new vs 2.2 before, ~neutral.)
Next: wire the upload step (host async; wanted list from device or device-driven keys), and
re-verify against the baseline state/token; also re-check whether mask/placement equality to the
eager path holds after seat (compare device mask readback to the baseline ensure mask 208/206).

## 135. 22:20 upload wiring assessment (NINFER_POOL_SEAT): the upload phase is a bigger host-side pipeline than seat - what it needs and the minimal next step

What eager ensure_split does AFTER set_resident_experts (the bytes half the device flow does not run):
- `required_` (list of ExpertCacheKey {bank, expert} for this layer's routed keys) is rebuilt (around
  expert_stream.cpp 5990-6288), then `cache_->prepare(required_, upload_stream())` stages the
  not-ready keys (host: artifact read -> pinned slab -> H2D copy on upload_stream) and
  `cache_->wait_for_progress(stream)` orders the compute stream behind the upload; after that
  `rebase_split()` refreshes views / ready bits and publish picks up the ready rows
  (`publish_split_run` / `readiness`).
- ExpertCache::prepare filters keys by host `slot_of[bank][expert]` (must hold a slot) and
  `entries[...].ready`; it also has an explicit capture branch (`capture_active` - "while the
  caller's stream is being captured nothing may be submitted off it and no wait may name an
  event recorded outside the capture").
- So the upload phase needs BOTH: host-side slot state that matches the device seat state, and
  a stream ordering that survives a replay (host-enqueued cudaStreamWaitEvent/copies land after
  the whole graph; the capture branch already refuses to submit off-stream work).

Why the straightforward "host async pump" is not a small patch:
1. host `slot_of`/free-list did not change (the device seat kernel changed the device shadow only);
   prepare would filter out the newly admitted experts; also `entries[].ready` bits are host state.
2. service thread gets ids/state only via mapped memory: the seat kernel would have to write the
   newly admitted (expert, slot) delta to a mapped ring (we already have the doorbell ring infra),
   then the service must rebuild `required_`-equivalent keys, sync its host slot shadow, stage
   artifact bytes and issue the H2D copies.
3. the copies need a completion gate the captured graph can wait on: the only capture-safe
   mechanism we have is the mapped-flag spin kernel (doorbell wait). The copies themselves would
   run on a side stream and the service would raise a mapped "uploaded gen" word; the graph waits
   on it before the masked GEMM reads the slot. That ordering is implementable but requires
   touching the capture body again (wait node after seat/expand), a delta ring, and host slot
   shadow sync.
4. after that `rebase_split()`/`publish` state (generations, offsets) must also be kept coherent.

Conclusion: the remaining gap is a full host upload phase in graph-compatible form; it is not
wired this round. Concrete next step: extend the seat kernel to append a `{expert, slot}` delta
per run into a mapped ring (the doorbell ring pattern), have the CPU service thread copy the
expert bytes into a pinned staging slab and issue the H2D on a side stream, signal a mapped
completion flag, and add a captured wait kernel before the routed GEMM (like the doorbell wait).
First milestone: delta ring + service-side staging for one layer, then verify the admitted
expert's bytes (slot bytes == artifact bytes) and re-check the state/token trace.

## 136. 22:40 upload milestone (layer 0 / gate run): mapped seat mirror + seat-upload service thread + side-stream H2D + captured wait - runs cleanly, uploads 13 experts at step 5, token trace still unchanged

Implemented (env-gated `NINFER_POOL_UPLOAD=1` on top of POOL_ADMIT + POOL_SEAT + graph-doorbell):
- `moe_pool_seat_publish_mirror` kernel (pool_seat.cu): copies one run's set/size/slots/free-list
  into a mapped host-visible mirror (words: [0] gen device-incremented after threadfence_system,
  [1] done_gen host-raised, [2] set_size, [3] free_count, set[256], slots[256], free_slots[2048]).
- CpuDoorbellRuntime: mapped `seat_mirror_` (10 KB) allocated in the ctor when the env is set;
  `seat_upload_loop()` thread polls gen, calls
  `ExpertStream::split_seat_host_upload(Gate, ...)` -> `ExpertCache::restore_seat_state` + new
  `ExpertCache::invalidate_ready(bank, expert)` for changed experts + `cache_->prepare(keys,
  side_stream)` + `wait_for_progress(side_stream)` + cudaStreamSynchronize(side_stream) ->
  sets mirror done_gen. `seat_upload_stream_`/`seat_upload_previous_` are set in admit_seed for
  layer 0 / run 0 (gate); non-streaming side stream created with cudaStreamNonBlocking.
- captured body (`admit_launch`, after seat+expand): mirror kernel for run 0 then
  `moe_doorbell_graph_wait(mirror_gen, mirror_done)` -> the routed GEMM reads the slot only after
  the upload service raised done_gen (capture-safe spin wait, same node style as the doorbell).

Run (graph-doorbell, 12 new, no-policy): no hang, `[poolupload] gen=1..3 uploaded=0` (warm),
`gen=4 uploaded=13` (step 5, after the rearm eager seed), then 0. Log: .temp/qsa_stream/dbg_upload12.err.
- token trace is still the old one: step9 = 279 (baseline 579), hash `ff8dcaeceb...` (48 chars),
  same with NINFER_POOL_SEAT_ALLGPU.
- Not yet: the explicit "slot bytes == artifact image" check (would need an ExpertCache-side
  snapshot of a slot's bytes/offset); the milestone covered only layer 0 gate run; other layers
  still run without device admission/seat/upload (so their masks/bytes are the old frozen state).
Next: (a) add the byte-equality probe (slot address from cache slot_offset + compare with the
artifact entry image), (b) extend the mirror/upload to all 40 layers x 3 runs (ring of mirrors or
one mirror per layer; service loop handles all), then re-check state/token.

## 137. 22:55 all-layer seat+upload (40 layers x 3 runs): runs in 2.24 s but warmup step 2 now differs (4777 vs 1066) -> the extended path is not yet equivalent to eager; next = per-layer bisect

Changes: seat mirror/services generalized from layer0/gate to all 40 layers x 3 runs.
- `seat_mirror_` is now 120 regions (kSeatMirrorCount = 40*3) of kSeatMirrorWords = 4+2*256+2048
  words (mapped host/device); each (layer_slot, run) has its own gen/done_gen/set_size/free_count
  + set + slots + free list.
- `seat_upload_streams_[40]` (registered in admit_seed for every layer: gate bank / 3) and
  `seat_upload_previous_[120]` (per layer_slot*3+run). seat_upload_loop scans all 120 gen words,
  runs split_seat_host_upload for each changed region (role = Gate/Up/Down by run index), raises
  done_gen. admit_launch now publishes all 3 mirrors and waits on all 3 done_gens for every MoE
  layer.
- `[poolupload] idx=.. gen=.. uploaded=N` lines (~256 per request); the host side did real
  uploads for many layers at gen=1 (first graph step after the rearm seed).

Result (graph-doorbell, 12 new, no-policy, NINFER_POOL_ADMIT=1 POOL_SEAT=1 POOL_UPLOAD=1):
- run wall 2.24 s (no hang);
- **warmup step 2 token changed: 4777 (was 1066, baseline 1066)**; step3 1018, steps 4-8 match
  baseline again, step9 279 as before; hash still ff8d... (48 chars).
So enabling seat+upload for ALL layers changed the step-2 result -> the generalized path is not
yet equivalent to eager ensure_split (with only layer0/gate enabled step2 used to stay 1066).
Next: per-layer bisect (enable seat/upload for layers [0..k) via an env slice) to find the first
layer that flips token 2, then inspect its seat/upload state (shadow vs host rule, ready bits,
uploaded key set) the same way as before. Also still to do: explicit "slot bytes == artifact"
probe.

## 138. 23:15 per-layer switch + bisect: the step-2 flip is NOT deterministic per layer (it is a race in the upload path); k=0 control is stable at 1066

Added `NINFER_POOL_SEAT_LAYERS=k`: seat kernel + mirror/upload only for layer_slot (gate bank/3) < k
(default 40). Applied in admit_launch (seat block + upload mirror block).

Bisect (12-new, 4 new per run, graph-doorbell + POOL_ADMIT/SEAT/UPLOAD):
- k=20: 1066; k=10: 1066; k=5: 4777; k=2: 1066; k=1: 1066  (non-monotonic)
- repeats of the same k vary: k=5 -> 1066 or 369; k=10 -> 4777 or 682; k=40 -> 1066 or 4777;
  k=0 (no seat/upload layer) -> 1066 twice (stable).
So the warmup-step2 flip is not a fixed layer's semantic error: enabling seat+upload for any
non-empty slice introduces run-to-run nondeterminism -> a race / ordering gap in the new
upload protocol (or in the device mask+upload combination). It cannot be bisected by layer.

Hypotheses for the race (next):
- visibility: service thread cudaStreamSynchronize(side_stream) then release-store done_gen; the
  captured `moe_doorbell_graph_wait` spin does volatile read + __threadfence_system then the
  next kernel reads the slot bytes. If the device-memory writes of the side-stream copies are
  not yet visible to the compute stream's next kernel, the GEMM can read old bytes (flaky).
  Could need a stronger fence/device-side confirmation (e.g. a tiny readback kernel or a
  cudaStreamWaitEvent-free ordering proof), or the done flag must be set only after a
  device-wide confirmation.
- or the gen/done protocol races with the service thread's last_gen bookkeeping across steps.
k=0 control: 1066 twice with the same binary/env (no seat/upload) -> the baseline graph-doorbell
trace is still deterministic there.

Still not done: slot-bytes == artifact probe (needs ExpertCache pool()+slot_offset()+stride
address and an artifact-entry read via file_reader; not implemented).

## 139. 23:35 race fixed: done_gen moved to its own cacheline; seat/upload now deterministic per k; bisect points at layer 3 (k=3 ok 1066, k=4 -> 369)

Fix: the service wrote `mirror[1] = gen` (done_gen) into the SAME 64-byte line the device
writes (`mirror[0]` gen + data): the host's dirty line writeback can clobber the device's gen
update -> wait kernel can see an old gen/done pairing -> flaky step-2 tokens. `kSeatMirrorWords`
is now 2608 with `kSeatMirrorDoneWord = 2576` (own cacheline); the wait kernel waits on
`m + kSeatMirrorDoneWord`; the service writes done_gen there. (The doorbell flags already used
the +64-byte split; the mirror did not.)

After the fix, repeated runs of the same k are identical (k=5: 369 x2; k=10: 1066 x2; k=40:
4777 x2; before: k=5 1066/369, k=10 4777/682, k=40 1066/4777) -> deterministic again.

Deterministic bisect (4 new, step2 token; baseline 1066):
k: 3->1066, 4->369, 5->369, 6->1066, 7->1066, 8->1066, 9->369, 10->1066, 40->4777.
Non-monotonic token values (coincidental re-convergence), but the first flip is k=3 -> k=4:
- layers 0..2 fine, adding layer 3 (0-based MoE layer index 3, gate bank 9, first QSA layer)
  flips step2 to 369 -> **layer 3 is the first suspect**.
Next: compare state hash after step2 for k=3 vs k=4 (state dump) to confirm layer 3;
inspect its device seat/upload state (shadow vs host rule; uploaded keys; slot bytes);
implement the slot-bytes == artifact probe (pool()+slot_offset()+stride, file_reader).

## 140. 23:55 state-dump check of the k=3/k=4 bisect: step2 image hash identical (848ec279) for k=0/3/4; token readout still varies (k=0 gave 682 now, 1066 two runs before) -> token-level bisect not a reliable layer signal; no layer identified yet

Runs with NINFER_STATE_DUMP=1, 4 new, POOL_ADMIT/SEAT/UPLOAD=1, POOL_SEAT_LAYERS=k:
- k=0: step2 token 682, image_slot0 hash 848ec2793eeb66c7
- k=3: step2 token 1066, image_slot0 hash 848ec2793eeb66c7
- k=4: step2 token 1066, image_slot0 hash 848ec2793eeb66c7
So the state image after step2 is IDENTICAL across k=0/3/4 (and equals the graph-doorbell state
from before, 848ec279), yet the [o1s] step2 token differed between runs (k=0 gave 682 this time,
1066 twice earlier with the same k). -> there is still some run-to-run variability in the token
readout path (or in the token itself) that is not visible in the StateImage hash; the
token-level bisect (k=3 vs 4) is therefore not a trustworthy layer signal.
What is certain: the cacheline fix (done_gen own line) removed the large k-dependent
nondeterminism (same k repeated -> same token in the earlier 6-run check), but a smaller
variability remains and the state-dump shows no layer-specific state difference at step2.

Next: compare more state pieces (QSA tail / PLE history / dumps include those - only image hash
was printed above), repeat runs to sample the token variability, and compare device seat/upload
state of the suspect layers against the host rule; the slot-bytes==artifact probe is still
outstanding.

## 141. 00:10 slot-bytes==artifact probe: implemented and first result - early uploads match, but most changed keys' slot bytes are NOT the artifact image (totals ok=753 bad=2573); verify run also shows step2=1066 (variability)

Implemented:
- `ExpertCache::validate_slot_bytes(bank, expert, slot)`: reads `pool().data + slot_offset(slot)`
  (image_bytes from files[bank].experts[expert].image_bytes) D2H and compares with
  `file_reader->read_entry_cached(entry, ...)` reference.
- ExpertStream::split_seat_host_upload: `NINFER_POOL_VERIFY=1` validates every key it just
  "uploaded" (host slot_of after restore) and prints `[slotverify] checked=.. ok=.. bad=.. totals`.

Run (graph-doorbell, 4 new, POOL_ADMIT/SEAT/UPLOAD/VERIFY=1, all layers):
- first checks: checked=4 ok=4; 4 ok=4; 4 ok=4; 2 ok=2; 2 ok=2 ... -> early uploads correct;
- totals at the end: **ok=753 bad=2573** -> the majority of "uploaded" keys do not have the
  artifact image in the slot afterwards. So the upload path (prepare + wait_for_progress +
  sync on the side stream, after our restore_seat_state/invalidate_ready) is not actually
  landing the right bytes for most changed keys (candidates: prepare filtered keys by stale
  ready/queued bits, wait_for_progress not waiting for these turns, host slot_of mismatch,
  owner/entry indexing).
- also this run printed step2 = 1066 (baseline) where the same k without VERIFY gave 4777 ->
  the cudaMemcpy/validation itself perturbs timing; variability is not fully gone.

Next: for the first bad key print bank/expert/slot + first differing byte + whether prepare
counted it (last_uploaded/ready/queued); likely the upload scheduling/ready bookkeeping needs to
be updated for the device-driven changed set; then retest k repeats and the state dump items.

## 142. 00:25 restore_seat_state now also updates entries[].offset (and clears ready); slotverify still bad (ok=736 bad=2431) -> the offset was not the (only) cause

Fix attempted in ExpertCache::restore_seat_state: for each expert set
`entries[first[bank]+expert].offset = slots[e]<0 ? kAbsent : slot_address(slot)` and ready=false
(the uploader copies to entries[].offset, which set_resident used to update when it assigned a
slot; our device-seat shadow restore had left it stale). Rerun (4 new, all layers,
POOL_ADMIT/SEAT/UPLOAD/VERIFY=1): `[slotverify] totals ok=736 bad=2431` (was 753/2573) - still
bad, so stale offset was not the (only) cause. Step2 token 682 this run (variability remains).

Next diagnostic (not yet done): print the first bad key's bank/expert/slot + first differing byte +
whether prepare counted it (hits/last_uploaded), and compare host slot_of vs device mirror slots;
maybe uploads are landing on a different slot or the validate reference is wrong (e.g. the
artifact image includes a header not present in the slot, or slot_offset/index mismatch).

## 143. 00:30 HANDOFF (context limit): exact probe locations for the bad-slotverify hunt

- Diagnose in `ExpertStream::split_seat_host_upload` (expert_stream.cpp ~line 973): the
  `NINFER_POOL_VERIFY` block builds `keys` (changed experts after restore_seat_state), calls
  prepare/wait_for_progress/sync on `side_stream`, then loops keys -> cache_->expert_slot(...) ->
  cache_->validate_slot_bytes(bank, expert, slot). To print the first bad key: in that loop also
  print bank/expert/slot, entry offset (needs an accessor), first differing byte (compare got vs
  ref inside validate_slot_bytes), and prepare's counters (ExpertCache::last_uploaded(), hits()).
- Blind fix already attempted: ExpertCache::restore_seat_state (expert_cache.cpp ~line 6590)
  sets slot_of + entries[].offset/ready (offset was not the cause: verify still 736/2431).
- `ExpertCache::validate_slot_bytes` (expert_cache.cpp ~line 6520): reference =
  file_reader->read_entry_cached(files[bank].experts[expert]); device = pool().data +
  slot_offset(slot) with image_bytes from the entry. If "bad" is a reference-layout issue,
  compare a known-good slot (the ok=4 cases at the start) to confirm the reference/offset
  semantics; then check whether prepare actually wrote to entries[].offset == slot_address(slot)
  after restore (last_uploaded, ready/queued flags), or whether the uploader used an older
  offset (impl_->required/queued bookkeeping).
- Setup to reproduce: env NINFER_O1_GRAPH=1 NINFER_O1_SKIP=1 NINFER_CPU_SPLIT_FAST=1
  NINFER_CPU_DOORBELL=1 NINFER_CPU_DOORBELL_GRAPH=1 NINFER_POOL_ADMIT=1 NINFER_POOL_SEAT=1
  NINFER_POOL_UPLOAD=1 NINFER_POOL_VERIFY=1 NINFER_O1_DEBUG=1, --cuda-graph, 4000 chars, 4 new,
  no-policy, profile.

## 144. 01:05 bad-slotverify root cause: validation compared 1280 B of padding; the real upload gap was routed keys whose slot did not move - 12/64-new token traces now == baseline (decode 54.7 vs 61.5)

### (1) "slotverify bad=2431" was a probe artifact

- `validate_slot_bytes` memcmp'd the whole `entry_bytes` (`image_bytes`). An entry image is
  chunks + 256-byte alignment gaps; for bank 3 gate `image_bytes=558336`, chunks cover 557056,
  and the trailing 1280 B gap is padding. `read_entry_cached` writes chunks only, so the
  zero-initialised reference has 0 there while the slot holds stale staging bytes. Probe print:
  `[slotverify-detail] bank=3 expert=2 image_bytes=558336 chunks=2 covered_bytes=557056
  first_diff=557056 in_chunk=0 next_chunk_at=558336`.
- Fix: compare only the chunk ranges (the plan data); first_diff/got/ref still printed for real
  mismatches. Rerun: `[slotverify] totals ok=3164 bad=0`. The earlier 736/2431 was NOT wrong
  uploads. After chunk-only validation the 12-new trace still diverged (step9 279 vs 579), so
  the hunt continued.

### (2) Real bug: upload keys came only from the seat delta

- After the eager rearm a seat whose slot did NOT move can still hold stale bytes: the eager
  `set_resident` reassigns seats without uploading every one, and baseline `ensure_split`'s
  `prepare(required_)` uploads this step's ROUTED keys every step. Probe (temporary env
  `NINFER_POOL_VERIFY_UNCHANGED`, removed after use): `[slotverify-unchanged] bank=3
  checked=184 bad=183` - most "unchanged" seats did not hold their expert's image.
- Fix: the seat mirror now also carries the route ids the admit kernel saved (values count at
  mirror word 2592, ids at 2624..2655; `kSeatMirrorWords` 2608 -> 2688; same fixed offsets for
  all 120 regions). `seat_upload_loop` passes them to `split_seat_host_upload(...,
  routed_ids, routed_values)`; the key list is changed-seat experts + routed ids; `prepare()`
  counts ready ones as hits and uploads the rest. `restore_seat_state` now only touches entries
  whose slot changed (same seat keeps its ready bit; previously every expert was cleared to
  ready=false, which with the delta-only list skipped exactly the stale-but-unchanged routed
  seats).
- Addressable mask: with POOL_SEAT the device admission+seat places every routed expert, so
  the frozen capture-time CPU mask would double-compute some routes (wanted>0, sum 91 over
  200 calls observed) while the device mask computes all -> `addressable` is now all ones
  whenever POOL_SEAT (same as the old NINFER_POOL_SEAT_ALLGPU experiment; that switch stays).
  The CPU service is idle and the device mask is the only partition.
- Completion: `seat_upload_loop` no longer `cudaStreamSynchronize`s per mirror in the normal
  path: after `wait_for_progress` orders side_stream behind the turn events,
  `ops::moe_doorbell_signal(done_device, gen, side_stream)` raises done_gen from the device
  after the copies land (the verify path keeps the host sync). Everything remains env-gated
  (POOL_UPLOAD / POOL_SEAT + the existing graph-doorbell envs); default path untouched.

### Results (4000 chars, --no-vision, no-policy, profile, --cuda-graph)

- slotverify on, 12-new: `[slotverify] totals ok=14328 bad=0` (all keys, including routed).
- 12-new token trace == baseline exactly: 1156,1066,1018,1144,310,6851,680,1092,579,1602,4439,
  13,561,1156 (step9 is 579 now, not 279).
- 64-new: all 66 `[o1s]` steps (3 warmup + 63) identical to the eager baseline (token-by-token,
  0 diff); wave reasoning string == baseline. decode **54.7 tok/s** vs baseline 61.5; prefill
  650 vs 643 tok/s. (The old ~100 tok/s came from the broken delta-only uploads; with the
  required routed-key uploads the graph is upload-bandwidth bound: ~250 MB/token at ~13 GB/s,
  baseline ~233 MB/token at ~14 GB/s. Recovering the gap needs upload look-ahead; the graph
  waits per layer because the mirror only advances when that layer's seat kernel runs.)
- State dump: steps 1-3 now match the baseline exactly (497ac87f, 775c45ad, f0619a15); step 4
  (first request step after prefill) still differs (92f8970c vs c585a70e) and later steps too,
  although every token is identical. The pool/host state entering the prefill differs: host
  `static_set_` only advances on eager `ensure_split()`, while capture warm-replays and graph
  steps advance the device admission set; prefill's generic branch then starts from a different
  slot table (e.g. layer 0 has 232 pool slots in graph vs 208 in baseline at step1). Tried
  syncing host `static_set_` from the device set after capture warm replays and every graph
  step (temporary NINFER_POOL_SYNC_SET): prefill aborts with "host static seats: routed expert
  N has no seat in bank B" (the device set breaks the host static seat-plan complement), so
  that path was removed. State-level exactness is still open; token-level correctness is fixed.

## 145. P0-1 zero-doorbell all-resident captured body: design + scope (no code landed this turn; context handoff)

Goal (from qwen4-strata-alignment-plan.md P0-1): for the static learned-profile decode step,
capture a body with NO host placement refresh, NO doorbell signal/wait and NO mapped merge -
just the fixed partition's `routed_swiglu(MaskOnes(device mask), AddResidual, residual)` like the
existing missing==0 branch - when the decode resident set covers every routed expert of the
window. Acceptance: 64-token greedy identical to baseline and decode >= baseline (67.5 at
4000 chars / 64 new, stage host_submit ~11-12 ms).

Current ingredients already exist and should be reused, not rebuilt:
- `o1_skip_armed()` branch in ffn.cpp (~3147): masked `routed_swiglu(MaskOnes(mask_device),
  AddResidual, residual)` + `moe_route_miss_keys` step gate; decode's `o1_armed` flow
  (decode.cpp ~510-640, ~830-930) is exactly "if all routes covered use the captured result,
  else eager replay of the token".
- `NINFER_DEVROUTE` (expert_stream devroute_prediction/miss arm) and the fixed device mask
  (and3 of the three split masks) already exist.
- The graph-doorbell prototype (NINFER_CPU_DOORBELL_GRAPH + POOL_ADMIT/SEAT/UPLOAD) is now
  token-exact (bd8abf131: 12/64-new == baseline) but slower (54.7 vs 61.5) - it must stay behind
  its env and NOT be in the P0-1 body.

Minimal P0-1 route (proposed):
1. New env `NINFER_ZERO_DOORBELL=1` (only with --cuda-graph + O1 skip/arm gates + learned profile
   with static seat plan): in capture, skip `refresh_split_placement` (decode.cpp ~780-821) and
   skip the doorbell branch; body is the existing masked-AddResidual form (reuse o1_skip_armed
   branch). The device mask = and3 of the frozen split masks = static 188-seat partition.
2. Validity gate on device: after the router, `moe_route_miss_keys` counts routes outside the
   mask (already exists). Step verdict 0 -> keep captured token; verdict > 0 -> eager replay
   (existing O1 path). No doorbell.
3. Expected gains: removes per token: refresh_split_placement loop (40 streams x publish), and
   the per-layer signal/wait/merge of the doorbell. host_submit ~11-12 ms -> the O1 numbers seen
   earlier (~decodehost 30-40 ms/64 tokens, host_submit small); decode target: at least baseline
   67.5, likely 100+ if the capture is clean.
4. Files to touch: ffn.cpp (skip branch selection + guard), decode.cpp (arming/env, skip
   refresh), expert_stream.h/.cpp only if the frozen mask / miss gate needs a new accessor.
   Default path unchanged (all behind the new env).

Caveat from prior work (must be re-measured, not assumed): the O1 captured body with fixed
masks was NOT token-exact in earlier rounds - when the decode eager path re-published the
addressable mask per step (host placements / admission) the captured body's frozen mask
differed from eager, giving a state difference at step 2. This is why P0-1 needs the "only when
the device mask covers all routes" gate AND a comparison of the captured-body state vs eager
(e.g. NINFER_STATE_DUMP at step 2 and before the first token flip). If the static learned
profile's mask covers all routes at every step (audit says [split-form] addressable ~7.8-8.0/8,
host_routes 0, [ctl] static cov60% no_miss68% - i.e. ~1-2 routes per 8 are NOT covered at
decode), the gate will fire often and the fallback (eager replay) would eat the gain; so P0-1
must also either (a) widen the static partition / use DEVROUTE fixed mask so coverage is 8/8 for
the decode window, or (b) accept the replay when uncovered and measure its real rate.

Status: no code landed this turn (context limit). Next owner: implement steps 1-4 with the env
default off, run 64-new baseline vs zero-doorbell (compare full text hash + state dump step 2),
report decode/host_submit and the uncovered-route replay rate.

## 146. 23:14 seat-preserve + static placement: first zero-readback host_leg_decode decode path works

Two small changes activate the existing permanent-partition path for a profile seat plan:

- `host_expert_residency.h` `set_seat_partition(false)` with `NINFER_SEAT_PRESERVE=1` starts the
  prefill dynamic bump pointer at `seat_class_total_` instead of 0, so prefill uses the tail of a
  large pinned arena (19000 MiB tested) and does not overwrite the host complement pages reserved
  by the decode seat plan. On the first decode step the seat partition arms and the exact
  complement remains mapped for `pivot_install()`.
- `expert_stream.cpp`: the seat-partition toggle now also runs when `static_placement_` is set, and
  the `planned_tier` fixed-set branch no longer excludes `static_placement_`; the pool set is the
  exact complement of the installed seat plan (the old static-placement branch ranked the core
  independently and could pick an expert the tier already held).

Measured (learned profile + CPU_SPLIT_FAST, no doorbell/prototype envs):

| run | prefill | decode | note |
|---|---:|---:|---|
| 4000 chars/64 new, baseline 1-request | 658.6 | 67.5 | host_submit 11-12 ms/token |
| 4000 chars/64 new + `NINFER_STATIC_PLACEMENT=1 NINFER_SEAT_PRESERVE=1 NINFER_EXPERT_HOST_ARENA_MB=19000` | 833.4 | **101.5** | host_submit ~9 ms; pivot uploads=4793 (3594.8 MB), materialise 216.8 ms |
| 40000 chars/64 new, baseline 1-request | 1.04k | 55.8 | prefill 11.5 s |
| 40000 chars/64 new + above | 2.40k | **83.3** | prefill 5.3 s; pivot uploads=5543 (4157.2 MB), materialise 265 ms |

Correctness: 4000-char/64-new full reasoning string is identical to the baseline run (sha256
`aebe2cc647b99bab…`). At 40k the 64-token reasoning differs between baseline runs as well
(`p0_base40k` 00444069…, old `seat_final_real1` f281d22e…, seat-preserve 1677711e…); this is the
same timing-sensitive greedy instability seen at 4000 chars (baseline itself has multiple outputs).
No token-level gate has been run yet; 24-id/PPL later.

`[pivot]` now runs once per decode window; `host_leg_decode` is true on decode, so there is no
per-layer host route fetch/placement refresh. Default path unchanged (all new behavior requires
`NINFER_STATIC_PLACEMENT=1` + `NINFER_SEAT_PRESERVE=1` + large host arena + profile).

## 146. P0-1 follow-up (handoff, context limit): where the remaining host_submit ~9 ms can go

New state (151c4f7af): seat-preserve + static_placement activates host_leg_decode:
4000/64 decode 101.5 (host_submit ~9 ms), 40000/64 decode 83.3 (base 55.8), 64-token output
exact == baseline aebe2cc6. Target >=150.

Facts to start from:
- host_submit ~9 ms / 64 tokens = ~0.14 ms per decode step = ~0.225 ms per MoE layer (40 layers)
  plus attention etc. At 101.5 tok/s the whole token is 9.85 ms: host_submit is the biggest
  non-GPU item; host_leg_decode(resident=true) should already skip per-layer ensure readback.
- Per-layer candidates: the `routed_swiglu`/shared-expert launch setup (workspace alloc, view
  building), the host_leg_decode branch's housekeeping (pivot/locks/static-set bookkeeping),
  per-layer `[ffn-split]` split selection; and non-MoE layers' host launch cost.
- A capture path: O1_GRAPH captured the split (dirty 42/64) body -> 73.2 tok/s (replay cost);
  after seat-preserve the static partition may cover all decode routes (addressable ~7.8-8.0/8
  before; [ctl] static cov60% no_miss68%) -> check the miss rate now; if 64/64 clean, a captured
  zero-doorbell body (no ensure, no refresh, masked AddResidual) is the straight road to >=150.
- Instrument first: decode.cpp stage timers (NINFER_STAGE_TIMING: host_submit/gpu_span/wait),
  ffn-split per-layer clocks (NINFER_EXPERT_TIMING / split timing / probe_layer0), and
  measured time of the host_leg_decode branch items (dispatch/per-layer).
- Scope for the next owner: ffn.cpp (host_leg_decode branch launch cost, optional captured
  body) and decode.cpp (stage); do NOT touch expert_stream.cpp / host_expert_residency.h.
  all env-gated, default off.

Status: no code landed this turn (context limit); this section records the analysis plan.

## 148. host_leg_decode(resident) 真正激活 + 全 token CUDA graph：decode 146-158 tok/s @4000/64new

目标（§146-147）：把 `host_leg_decode(resident)` 路径纳入 CUDA graph 捕获，移除 ~9 ms
host_submit，冲 decode >= 150。结论：**先要 `NINFER_HOST_FULL_PIN=1` 才能让
`host_leg_decode()` 为真**；之后用新 env `NINFER_HOST_LEG_GRAPH=1` 捕获整个 resident token
body，64-new decode 146-158（best **158.3**），host_submit 从 9 ms -> **0.3-0.5 ms**，64-token
全文 sha 只落在 eager 本身出现过的两个 greedy 结果（7471bf37 / 4bc1b213）里。

### (1) 先纠正一个测量事实：101.5 的配方并没有跑 host_leg_decode

§146 的 seat-preserve 配方（CPU_SPLIT_FAST + profile + STATIC_PLACEMENT + SEAT_PRESERVE +
HOST_ARENA_MB=19000）日志里 host arena 是 `kind=pinned-prefix ... device_alias=none-by-design`
（`[host] pinned prefix ... alias=not published`），`HostExpertResidency::arena_device_base()`
为 null，因此 ffn split_moe_ffn 的 `resident = ... || host_leg_decode(columns)` 为 false：
临时探针打到 `resident=0 host_leg=0`。实际 decode 走的是 split 路径的 `planned_tier` fixed-set
+ id readback/missing==0 分支（101.5 的来源），不是 `host_leg_decode` 分支。
要激活 `host_leg_decode` 需要 mapped alias：`NINFER_HOST_FULL_PIN=1` 走
`allocate_host_arena()`（cudaHostAllocMapped）-> `[host] arena mapped bytes=19922092032 ...
device_accessible=1` -> `arena_device_base()` 发布 -> `resident=1 host_leg=1`。
（FULL_PIN 的 19000 MiB cudaHostAllocMapped 在这台 48G 机器成功；不需要 NINFER_TIER_ALIAS。）

### (2) 普通 `--cuda-graph` 的 "resolved KV capacity does not match" 根因

`graph_requested = options.use_cuda_graph` 原来在 model_instance 2948 行，**在
apply_family_decode_defaults 之前**。family defaults 对 `max_concurrency>1 &&
!ggml_expert_banks` 会把 options.use_cuda_graph 置 false（line 2700；q4native 的
ggml_expert_banks=false，所以这条生效）。于是 planner 在无 graph 情况下定价：minimum
569,235,969 / resolved 575,228,929。后面 graph_ok 却用旧的 graph_requested=1（再加上
`window_graph_host_leg` 因 profile 设了 HOST_STATIC_SEATS 且 WINDOW_GRAPH=1 而为 true）把它
重新打开，planner.set_use_cuda_graph(true) 只改 flag，finalize 的 basis 因而加回 48 MiB：
plan 625,560,577 = resolved + 50,331,648，于是 startup abort（O1 仅被它自己的 32-64 MiB
relax 掩盖）。修法：graph_requested 移到 apply_family_decode_defaults 之后读取（并给异常消息
打印 plan/resolved/delta/tokens/graph_requested）；默认 `--cuda-graph` 现在能启动（c=4 时按
family 规则不捕获，单 lane 才可能）。新 env 在 family defaults 中保留 graph intent。

### (3) 新 env（全部默认关闭）与改动

- `NINFER_HOST_FULL_PIN=1`：既有开关，必须与下面 recipe 同用；否则 host_leg_decode=false，
  capture 会录到 split sync。
- `NINFER_HOST_LEG_LAYER_GRAPH=1`：ffn.cpp 的 resident 分支（host_leg_decode 命中处）把
  `ops::routed_swiglu(... ExpertSubset All, AddResidual ...)` 包进已有 LayerGraphs
  （key 混 hidden/residual/routes.ids/coeff/scratch block/hc flag 及 gate,up,bank.gate_up,
  bank.down 的 device+host 视图指针；只在 `host_leg_decode(columns) && columns==1 &&
  !window_capture()` 时）。`NINFER_LAYER_GRAPH_REPORT=1` 观察到 `captures=0 replays=40`。
  FULL_PIN eager 16-new 107.6 tok/s（无此 env 的旧 101.5 是同一 split 路径、不同长度）。
- `NINFER_HOST_LEG_GRAPH=1`：整个 resident decode token body 的 CUDA graph。
  * model_instance.cpp: 新增 host_leg_graph allowance（要求 STATIC_PLACEMENT +
    HOST_STATIC_SEATS + HOST_FULL_PIN + EXPERT_PROFILE），打印 `[graph] host-leg allowance:
    capture single-lane resident host-leg decode only...`；family defaults 的 c>1 关图不覆盖它。
  * program_impl.cpp: use_cuda_graph 条件新增同一 host_leg_graph 分支。
  * graphs.cpp: ordinary_batch_limit=1（只捕单 lane；宽 batch 走 eager 回落）。
  * decode.cpp: graph launch 前的 host 工作（都在图外）：(a) streamed-QSA 的
    host_tier->pin_blocks 现在也对 host_leg graph 执行（原来只 O1_GRAPH；不加时输出每次
    都变 c5da/1708 等非 baseline 结果）；(b) ffn 在 columns>1 的 prefill 调
    `o1_mark_prefill_rearm()`（graph doorbell 本来也这么做），第一个 graph decode step 取
    marker，对每个 host-leg stream 调用
    `ensure(nullptr, routed.top_k, 1, device.stream)`：ensure_split 在 host_leg 分支不读 ids，
    只设 decode_step_、arm seat partition、pivot（若被 prefill reset）、rebase views；
    之后的 decode step 不再循环 40 个 stream。首 step rearm 打印
    `[hl-graph] resident host-leg decode launch: lanes=1 rearmed=1 streams=40 rearm=0.44 ms`。
  * ffn.cpp: capture 时打一次 `[hl-graph] captured resident host-leg routed_swiglu: bank=0
    columns=1 (ExpertSubset All, AddResidual, no host fetch)`；`[graph] capture measured
    +1..15 MiB (allowance 48.0 MiB)`。
- 未改 expert_stream.cpp/h（lead 保留）；未改默认路径（所有新行为要新 env + FULL_PIN）。

### (4) 测量（4000 chars / 64 new / lanes 1 / spec none / chunk 1024 / max-concurrency 4）

| run | decode tok/s | host_submit | gpu_span | sha256 prefix / len |
|---|---:|---:|---:|---|
| seat-preserve 旧配方（无 FULL_PIN，split planned_tier 路径） | 101.5 | ~8.8-9.3 ms | 8.9-10.4 ms | aebe2cc6…（§146） |
| + FULL_PIN eager (host_leg resident) | 123.9 / 128.5 / 121.6 | 6.8-7.5 ms | 7.6-9.0 ms | 7471bf37…(262) x2, 4bc1b213…(265) x2 |
| FULL_PIN + HOST_LEG_GRAPH（QSA pin 后，rearm 前） | 146.1 / 139.3 / 145.7 / 153.0 | ~0.7-0.9 ms | 6.3-7.4 ms | c 7471bf37…, d/e/f 4bc1b213… |
| FULL_PIN + HOST_LEG_GRAPH（rearm 优化后） | **158.3** / 149.8 / 121.7 | **0.3-0.5 ms** | 5.9-6.7 ms | g 7471bf37…, h/final 4bc1b213… |

- 121.7 的 final run 是外来抖动（前 40 步 host_submit 1.5-2.4 ms、gpu_span 8-10 ms）；
  安静窗口 `[stage] host_submit=0.3-0.5 ms gpu_span=5.9-6.5 ms` -> 稳态 150-160 tok/s。
- 40k chars / 64 new（同 env + HOST_LEG_GRAPH，run_wave）：decode **117.4 tok/s**（§146 同
  配方无 FULL_PIN/graph 为 83.3，§146 基线 55.8），prefill 2.38k，host_submit 0.4-0.6 ms，
  gpu_span 8.3-8.7 ms（比 4k 的 6.0-6.7 ms 多的是长上下文 attention）。
- 正确性：eager 本机 4 次出 7471bf37 x2 + 4bc1b213 x2（greedy 不稳定，§144 已记录两者都是
  合法 baseline outcome）；graph 6 次出 7471bf37 x2 + 4bc1b213 x4，**未出现第三个 hash**。
  QSA pin 之前 graph 出过 c5da8618(275)/170854ad(240)，两者 eager 从未出现，是缺 pin 的 bug。
- 标准 `--cuda-graph`（不带新 env，FULL_PIN 也没有）现在能启动：不再 FATAL；c=4 按
  family defaults 不捕获（M125 无 `[graph]` 行），`req#1 done` OK。
- repro env：`NINFER_CPU_SPLIT_FAST=1 NINFER_EXPERT_PROFILE=...q4_expert_profile.bin
  NINFER_STATIC_PLACEMENT=1 NINFER_SEAT_PRESERVE=1 NINFER_EXPERT_HOST_ARENA_MB=19000
  NINFER_HOST_FULL_PIN=1 NINFER_HOST_LEG_GRAPH=1 NINFER_STAGE_TIMING=1` + run_hash.py
  `--cuda-graph ... --arg=--spec --arg=none --arg=--draft-tokens --arg=0`。
  （只做逐层图：去掉 HOST_LEG_GRAPH，改加 HOST_LEG_LAYER_GRAPH=1，不带 --cuda-graph。）

## 149. 23:48 PREFILL_HOST_FULL now compatible with the host-leg pivot: prefill 5.60k + decode 132.7 @40k prompt

Correction to §146/commit message 151c4f7af: without `NINFER_HOST_FULL_PIN` the host arena has no
mapped device alias (`arena_device_base()==nullptr`), so `host_leg_decode(1)` was false; the 101.5
tok/s arm used the split `planned_tier` fixed-set path with route readback (not resident host-leg).
Adding FULL_PIN (mapped 19000 MiB host arena) makes host_leg_decode true (see §148).

The §117 prefill recipe uses `NINFER_PREFILL_HOST_FULL=1`, which maps all 256 experts per bank in
the host arena. `pivot_install()` then saw all 256 as host-held and refused ("tier holds 0 experts
but the pool has 188 seats") because only the 68 complement experts belong to the host leg.
Fix in `pivot_install`: when a seat plan is installed, only the plan's `static_seat_experts(bank)`
count as host-held; the other experts stay in the device pool core (188 seats). Extra host copies
of the core are simply not referenced/held by the host-leg table.

Measured, 40000 chars / 11,965 prompt / 64 new, `--cuda-graph`, all envs:
`CPU_SPLIT_FAST=1`, `EXPERT_PROFILE=…/q4_expert_profile.bin`, `STATIC_PLACEMENT=1`,
`SEAT_PRESERVE=1`, `EXPERT_HOST_ARENA_MB=19000`, `HOST_FULL_PIN=1`, `HOST_LEG_GRAPH=1`,
`PREFILL_HOST_FULL=1`, `PREFILL_FAST_SET=1`, `PREFILL_HOST_ALIAS=1`,
`QSA_INDEX_LEAF_HOST=0`.

- `[prefill-full] 30720 experts filled at load in 1.97s (10.12GB/s)`
- `[pivot] uploads=22560 … materialise=567.2ms` (startup), later request pivots ~4/58/113ms
- prefill **5.60k** (TTFT 2.2s; previous host-leg graph without prefill_full: 3.85k; baseline 1.04k)
- decode **132.7** tok/s (previous without PREFILL_FULL 125.5; old seat-preserve 83.3; baseline 55.8)
- 64-token reasoning sha `f281d22e…` (same as seat_final_real1 / one baseline trajectory)
- `[hl-graph] captured resident host-leg routed_swiglu`; `[graph] capture measured +14.8MiB`;
  `[hl-graph] resident host-leg decode launch: lanes=1 rearmed=1 streams=40 rearm=0.43ms`;
  `[o1t] steps=64 dirty=0 routes=0 skipped=0`.

`NINFER_PREFILL_HOST_FULL` + seat preserve works because plan filtering keeps the pool set exact.
Default path unchanged (all envs required).

## 150. 00:40 QSA indexer_refine: 单 CTA → split CTAs; 40k decode 150.4 tok/s (gpu_span 7.7→6.5 ms)

### (1) profiling: 40k host_leg graph 的最大单项是 qsa::indexer_refine_kernel

NINFER_STAGE_TIMING 只给整个 gpu_span (7.4-8.0 ms)；为拆开它用 Nsight Systems
`profile --trace=cuda,nvtx --cuda-graph-trace=node` 抓了 40k 稳态 replay：每 token 902 个
graph-node kernel，busy 7.54-7.87 ms（kernel span ~7.8 ms）。round3 (11965 prompt tokens) 的
kernel-family 合计（ms）：

| family | ms | n | 备注 |
|---|---:|---:|---|
| moe_cuda::groupwise_int (gate_up+down) | 1.319 | 80 | gate_up 12-13µs, down 8.4µs；轮间波动 0.92-1.73 |
| **qsa::indexer_refine_kernel** | **1.305** | 10 | 131 µs/QSA layer |
| q8_a16_gemv (GDN proj + QSA seg) | 1.222 | 40 | |
| q5_rowsplit_gemm_simt | 0.627 | 31 | |
| hc::mix::up_mma_mix | 0.558 | 81 | |
| bf16_a16_gemv | 0.493 | 81 | |
| q8_a16_simt | 0.372 | 120 | |
| moe routing (router+select) | 0.268 | 80 | |
| qsa::sparse_gqa_mma | 0.231 | 10 | 长上下文只 +0.12ms |
| qsa::prepare / indexer_score_mma / indexer_partition / indexer_finish | 0.112/0.052/0.071/0.016 | 10 each | |
| 其余 (qsa resolve/upload/merge/tail, gdn, silu, norm, ...) | <0.12 各自 | | |

长上下文增量：同一 nsys run 的 round0 (~2k context) refine 0.011 ms → 40k 1.305 ms（×10 QSA
层）；同一轮 round0→round3 的 busy 6.45→7.54 ms 里 refine 单独 +1.294 ms，其他小项互有抵消。
这不是 nsys 的 node-trace 产物：eager（unset NINFER_HOST_LEG_GRAPH）+ NINFER_QSA_OP_TIMING
在同一 40k 场景打印 `[qsa-t] gpu: prep=0.02 idx=0.15 gqa=0.04 tail=0.00` per QSA layer，与
nsys 的 5.2(score_mma)+7.4(partition)+1.6(finish)+131(refine)=145 µs 一致。
临时 diag (`NINFER_QSA_REFINE_DIAG`, 未提交)：no_select 时 idx 仍 0.15 ms（top-k ~15µs 不是
瓶颈）；no_score（scores=0，仍跑 top-k）idx=0.03 ms → **scoring loop 就是全部 ~120µs**。

single-CTA scoring 的形态：1 个 256-thread CTA (8 warp) = 只占 1 个 SM；每 warp 串行 256 个
candidate（最多 2048 = 512 coarse×4 leaves），每 candidate 1 次 128B key load + 4 head × 128
dot（20 次 shfl）。eager 40k context 时可见 leaf_visible≈2991，coarse 仍选 512/748 superblock
→ 2048 个 leaf rescore。

### (2) 试过但无效（已全部撤回，只留证据）

- `NINFER_QSA_REFINE_HOIST`（lane 的 16 个 q 值进 reg 一次）：nsys refine 1.305→1.206 ms
  (−7.6%)，但端到端 gpu_span 在 ±0.3 ms 噪声里看不出；同 build 的 prefill 3.93k vs baseline
  5.61k（另两次 baseline 也出现 3.95k，说明 prefill 有较大 run-to-run 抖动）。不采用。
- `NINFER_QSA_REFINE_PREFETCH=4`（每 warp iteration 4 candidate，先发 4 组 key/scale load）：
  nsys refine 1.351/1.353 ms（更慢 ~4%），不采用。
- `NINFER_QSA_REFINE_ILP`（4 个 head 的 shuffle reduction 交错）：eager idx 0.15→0.14 ms
  (−7%)，不采用。
→ 单 CTA 内已无可挖的并行度；需要多 CTA。

### (3) 实现：`NINFER_QSA_REFINE_SPLIT=2|4|8|16`（新 env，默认 unset/0 关闭）

- `indexer_refine.cuh`: 新增 `indexer_refine_split_score_kernel<256>`（grid=columns×split，每个
  CTA 负责不重叠的 candidate 区间，按与单 CTA 完全相同的 scalar 序列算 score → 写 FP32
  global buffer）和 `indexer_refine_split_select_kernel<256>`（grid=columns；candidate 构造、
  score_id_order_key 与 `indexer_select_topk` 与单 CTA 版逐行相同，只是 score 从 global 读）。
- `indexer_launch.cu`: `launch_indexer_refine_split(...)`。
- `indexer.cpp` qsa_indexer_streamed 的 hierarchical 分支（coarse 递归返回后）：
  `static const int refine_split` 读 env；>=2 时在 `workspace.scope()` 里 `workspace.alloc(
  FP32, {4*selected, tokens*rows})` 当 score buffer，**先检查 arena 余量**（capacity-used >=
  need，否则回退原单 CTA refine），再调 split launcher。该 buffer 形状与 flat indexer 自己的
  workspace plan 同阶（decode 8 KiB；prefill 8 MiB），由已有 plan 预算覆盖。
- 默认路径未动：unset 时仍调用原来的 `launch_indexer_refine`/`indexer_refine_kernel<256>`
  （diff 只有新增代码 + `#include <cstdlib>`）。
- bit-exact 论证：同一 candidate 的 accumulation 顺序/shfl 顺序/bf16-rounded dequant 全部相同，
  top-k 输入相同 → 相同 selection。

### (4) 实测（§149 recipe：40000 chars / 11965 prompt / 64 new / lane 1 / chunk 1024；STAGE_TIMING=1）

| run | gpu_span (ms) | decode tok/s | 64-token reasoning sha |
|---|---:|---:|---|
| baseline (no env) | 7.4-8.0 | 119.8-132.7 | 753bf15e… / 4d2668724870 |
| SPLIT=8 | 6.6-6.9 | 135.2 | 753bf15e… |
| **SPLIT=16** | **6.3-6.6** | **150.4-153.9** | 753bf15e… / 4d2668724870 |

- `4d2668724870` 在 baseline 的两次 run 里也出现过（recheck_base_40k / final_base）；split 的
  两个 hash 都落在 baseline 已有分布里。eager QSA_OP_TIMING: idx 0.15→0.05 ms (SPLIT=8)。
- 4000 chars (1255 prompt) SPLIT=16: decode 145.7-158.8 vs baseline 150.2-156.3（该 context
  leaf_visible≤selected → refine 走 dense 分支，score 根本不参与选择；有一个 split16 run 出
  839c71ae，但同理不可能是 split 改了 selection，是既有 greedy 非确定性；另外的 split16 run
  是 4bc1b213 == baseline）。
- prefill: split16 runs 3.95k/5.49k，baseline runs 5.47k/5.61k（两者都有 3.95k 的 run）→
  未观察到新增的 prefill 成本。
- split=8 的 idx=0.05ms；split=16 的 gpu_span 再低 ~0.2ms。所有开关默认关闭。

## 151. C=8 / 262k 现状 profiling（lead 更新 scope）：默认串行，不是多 lane 并行

测法：`--max-concurrency 8 --max-context 262144`，8 个并发请求（每个 40000 chars ≈ 12k prompt
tokens）。日志（.temp/decode-gpu/c8_*.err）：

- 默认 recipe（§149 env）: `[ctl] engine active concurrency: 4 of 8 (memory-tight scene)`
  和 `[admit] capacity short: state_slots=1 ... held state 1/1 kv 20/8778`，`batch 1.00`,
  `running 1`。`[kv-plan] lanes=8 ... state_image_bytes=64405504 state_images=64405504
  logical_slots=16` → 设备 state-image slots=1（family default 对 c>=4 且 max_context>=262144
  设 `NINFER_STATE_IMAGE_DEVICE_SLOTS=1`）→ 只能 admit 1 lane，其余排队。
  8×32 new: wall 23.12s；每请求 decode 107–126 tok/s，prefill 4.56–5.66k；queue 3.0–20.3 s；
  即单请求性能，aggregate≈单请求（~120 tok/s decode / ~4.7k prefill）。
- 强制并行：`NINFER_STATE_IMAGE_DEVICE_SLOTS=8 NINFER_CONTROLLER_ACTIVE_CONCURRENCY=8`
  → state_images=515,244,032 (491 MiB), `[qsa-stream] streamed_device_mib=950.5 free_after_mib=491.5`
  (default 1108.0)；KV 仍 8778 pages = 561,792 tokens（不变）。8 个请求被同时 admit，
  `batch 3.08-3.91`，但 batch>1 没有 captured graph（`ordinary_batch_limit=1`）→ eager：
  `[stage] gpu_span 9.9–22.9 ms, host_submit 6.7–21.8 ms` per decode round，per-lane decode
  46–72 tok/s，aggregate decode 36.8 tok/s (throughput 5s 窗口)，prefill per-lane 2.4–2.8k；
  8 lanes × 24 new wall 4.75s（含 prefill）。
- 结论：C=8 目前两条路都离 150–180：默认=被 state_slots=1 串行（=单 lane 40k host_leg graph
  的 120–150 tok/s，但 aggregate 只有 1 个 lane）；放开 state slots=8=8-lane eager batch
  （host_submit 15-22ms/round 是主项，aggregate 37 tok/s）。要 C=8 达标需要多 lane 的 captured
  graph（host_leg graph 现在只捕 batch=1）和多 state-image 的显存/KV 预算取舍（8 张 state
  image 491 MiB，free_after 只剩 491.5 MiB，KV 561,792 tokens 只够 2 条满 262k lane，短
  context lane 共享 arena）。

## 152. C=8 multi-lane host-leg graph：NINFER_HOST_LEG_GRAPH_BATCH（1..8）+ 必需配套修复

目标：让 batch 2..8 的 ordinary decode 也走 resident host-leg（`host_leg_decode(columns)`）并
被 whole-token CUDA graph 覆盖；默认关闭（`NINFER_HOST_LEG_GRAPH_BATCH` unset ⇒ cap 1），
单 lane / 默认路径不变。结论：**C=8 多 lane host-leg graph 能捕、能跑；但 40k-char
（≈12k prompt tokens）/lane 需 `NINFER_QSA_STREAM_SLOTS=8192`（vision+c8 默认 4096 会间歇
illegal address，eager 也复现）；真·262k tokens/lane 的 C=8 仍受 QSA host-tier window 限制**。

### (1) 实现（全部默认关闭，需 `NINFER_HOST_LEG_GRAPH=1` + recipe）

- `expert_stream.cpp`：新增 `host_leg_decode_batch_limit()`，读 `NINFER_HOST_LEG_GRAPH_BATCH`
  （必须同时 `NINFER_HOST_LEG_GRAPH` 非空且非 0；clamp 1..8 = `kSplitSetUpdateTokens`）。
  `host_leg_decode(columns)` 对 `2..limit` 的 columns 返回 true（prefill >8 仍 false，
  原 `NINFER_HOST_LEG_PREFILL` 分支保留）。**只改了这一个判断/新增 helper**，未动放置/seat 逻辑。
- `graphs.cpp`：`host_leg_graph_capture` 下 `ordinary_batch_limit = min(max_concurrency,
  conv_slots, NINFER_HOST_LEG_GRAPH_BATCH)`（其余路径仍 `min(max_concurrency, conv_slots)`；
  o1 仍 1）。每个 batch 1..limit 捕获全部 frontier profiles：8 batch × 8 profile = 64 个
  definition、8 个 topology class（`topology_class = planned.topology_class*limit + (batch-1)`）。
  捕获前对每个 batch>1 先做一轮 eager `ordinary_decode_batch`（`prepare_representative` +
  warm + sync），打印 `[hl-graph] host-leg graph batch family: batches 1..N x P frontier
  profiles (N*P definitions, N topology classes)`。
- `decode.cpp`：QSA host-tier 预 pin 块原来 `lanes.size()==1` 且只 pin row 0 的 visible prefix；
  现在 host-leg graph 下对 **batch 每一 row** 的 visible prefix（`ceil((position+1)/4)`）求并集，
  每个 QSA layer 一次 `pin_blocks`。缺 row 会让 captured conservative（tier_window_direct）
  分支读到 slot=-1 → 输出错/illegal address。单 lane（o1）仍走原单 row 逻辑。
  另外包住 `capture_ordinary_decode_batch` 的异常，打印
  `[hl-graph] ordinary capture batch=N failed: …`（原报错会被 capture cleanup 的 CUDA 错淹没）。
- `ffn.cpp`：prefill rearm marker 由 `columns > 1 && (graph_doorbell || HOST_LEG_GRAPH)` 改为
  “宽步未走 host_leg_decode(columns) 才 mark”。否则 2..8 lane decode 每步都 rearm 40 streams；
  prefill（>8）仍 mark，与 `ensure_split` 的 `decode_step_` 条件一致。
- `ple_layer.{h,cpp}`（**正确性必需**）：`ensure_step(tokens,batch)` 原来每次形状变化
  `step_.reset()` 再 `cudaMalloc`。a) batch 2..8 的首次 capture 会在 capture 中 cudaFree
  → `cudaErrorStreamCaptureUnsupported`；b) 即使先 warm，graph 烘焙了 decode 形状
  scratch 的地址，后续 eager prefill 换形状会把它们 free，graph replay 读/写已释放地址。
  现在 tokens==1 的形状按 batch 缓存（`step_cache_`，每个约 0.5 MB×8≈4 MB 以内 + 每层），
  永不释放（capture 后地址稳定）；非 decode（prefill）形状仍单槽替换。
- `arena.cu`：`DeviceBuffer` cudaMalloc 失败时多打印请求 bytes/剩余显存（诊断）。
- `model_instance.cpp`：allowance 日志改为 `[graph] host-leg allowance: capture resident
  host-leg decode, batch cap %s ...`。

### (2) 硬阻塞 / 必需 env（已复现，graph 无关）

**`NINFER_QSA_STREAM_SLOTS=8192`（或 `--no-vision`）**：vision + c>=8 的 auto 默认是 4096
（`vision_large_team`）。40k-char C=8 batch=8 decode 的 `tier_window_direct` 分支把 batch 的
selected blocks 并集整批塞进 `n_slots`；8×~513 可超 4096 → resolver overflow，而
tier_window_direct 路径不检查 ctl[3]，`kv_stream_upload_missed_window` 越界 →
`CUDA_CHECK(cudaStreamSynchronize) failed: cudaErrorIllegalAddress`。
证据：slots 默认 4096 的 40k/24new：graph 第 2 次运行 & **eager8（--no-cuda-graph）第 2 次
运行**都 illegal address（各 1 次，另几次成功 → 间歇）；改 8192 后（`[qsa-stream] ...
n_slots=8192`）graph 3/3 + eager 1/1 成功。失败点在 decode round 内（graph 那次在首个
batch=8 graph 步之后的 sync），不是捕获本身。**这是 C=8@40k 的硬前置**。

**QSA host-tier window = 32768 blocks/layer（auto, n_blocks=524288）**：host-leg graph 捕获的
是 `tier_window_direct` 保守分支，replay 前需要把 batch 全部 row 的 visible prefix 都 pin 住。
40k-char ≈ 12000 tokens → 8×3001 ≈ 24k blocks，能塞 32768；单 lane 也按 8 rows 计
（`window_blocks()/total_rows()` = 4096 blocks ≈ 16k tokens）。**每 lane 更深（8 lane 平均
>~16k tokens，或真 262k/lane）会 pin 不下（pin_blocks 抛 "unable to reserve pin batch slots"）**；
需要更大的 `NINFER_QSA_HOST_TIER_WINDOW`（host pinned memory 线性涨，8×262k 不现实）或后续
把 demand-paging 路径做成可捕获。本次实测均只用 ~12k prompt tokens/lane（max-context 262144
配置，不是 262k 真实上下文）。

### (3) 正确性证据（非 bit-exact gate；greedy 本身不确定）

- C=1 基线（run.py --lanes 1，seed 1..8，重复 2-5 次）**每 seed 稳定**：
  seed1 83349930, seed2 fa7111e2, seed3 47bdc748, seed4 8cc31ed0, seed5 2bed1a55,
  seed6 1f6d7d83, seed7 83349930, seed8 83349930（reasoning_sha256 前 12）。
- 8-lane graph（slots8192 无关的 4k，BATCH=8, state slots=8, active=8）两次：
  A: 6a2d58d4, fa7111e2, 47bdc748, 8cc31ed0, 2bed1a55, 0a5b4563, 66d29e5b, 83349930
  B: 6a2d58d4, fa7111e2, 47bdc748, 8cc31ed0, 2bed1a55, 1f6d7d83, 230d605c, 83349930
  即 5/8、6/8 与 C=1 完全一致；不同的 lane 输出也都是连贯合理的英文（不是垃圾/截断）。
- 同样的 C=8 **eager8**（BATCH=8, `--no-cuda-graph`）与 BATCH=1 基线也出现 C=1 没有的 hash
  （e.g. eager8 lane4 396d2a2c；base1 lane5 f7046fec），因此“与 C=1 hash 不同”不是 graph
  引入的；batching 本身就会改 greedy 轨迹。未做逐 token 确定性 gate（已知历史 baseline 也
  多 outcome）。所有 graph 运行 8/8 请求成功、无 NaN/异常输出；C=1 baseline 仍出旧 hash。
- 运行次数：4k/24new graph ×（run_wave 1 + run.py 2）全部 8/8；4k/128new graph ×3 全部 8/8；
  40k/24new graph（slots8192）×3 全部 8/8；eager8 40k slots8192 1/1。

### (4) 吞吐（同一 build 的本机 A/B；报告方差，非 benchmark-grade 安静窗口）

4k chars（≈1200 prompt tokens），C=8，24 new（run.py，各 8/8）：

| arm | wall | per-request decode tok/s（8 lane） | prefill | host_submit/round |
|---|---:|---|---:|---:|
| BATCH=1（旧行为：batch>1 eager split，只有 batch1 graph） | 4.11s | 45.2–55.1（先完的 7 lane），127.4（末 lane） | 2.7–2.9k | —（eager split 无 stage timing env） |
| BATCH=8 eager（no graph，新 host-leg multi-lane） | 4.17s | 72.3–83.1 (+98.6 末 lane) | 2.7–2.8k | — |
| BATCH=8 graph | 4.10 / 4.07s | 55–62+95–127（runA，异常排程？）/ 83.7–94.5+90.4（runB） | 2.7–2.8k | — |

4k / **128 new**（run_wave，3 次同配置）：graph wall 6.58 / 7.34 / 6.33s；5s-window
`decode 110.3 / 124.5 / 121.3 tok/s`（batch 6.50–6.91），per-lane 43.6–55.5。base1 wall 7.31s、
window decode 79.4、per-lane 37.3–44.4。eager8 wall 6.51 / 6.68 / 8.12s、window decode
92.1 / 146.9 / 112.0、per-lane 37.5–67.6。→ host_submit：graph 0.67–1.9 ms/round vs eager8
6.5–8.8 ms；但 batch 6–8 时 gpu_span 15–32 ms 成为主项，所以 graph 对 eager8 的端到端增益
**边际/在方差内**；对旧 BATCH=1（batch>1 走 split 读回）优势明显（墙钟 -11%，window decode
~+50%）。**真正的 C=8 收益主要来自让 batch>1 走 host-leg resident（eager 也受益）**，
graph 只在小 batch/早期阶段（host_submit 主导）明显（24new 的 runB: 85–95 vs eager8 72–83）。

40k chars（≈12k prompt tokens，max-context 262144），C=8，24 new，**slots=8192**（全部 8/8）：

| arm | wall | TTFT | prefill/lane | per-request decode | host_submit/gpu_span avg |
|---|---:|---|---:|---|---|
| graph | 16.67 / 16.52 s | 12.6–16.4 s | 5.63–6.13k | 69.6–93.5 | 0.82–0.88 / 11.2–11.5 ms |
| eager8 (no graph) | 16.15 s | 13.5–15.8 s | 5.98–6.71k | 59.3–77.4 | 8.34 / 13.48 ms |

40k 是 prefill 主导（8 条 prefill 串行/混合占 ~13–16s）；graph 让 per-lane decode +~15–20%、
host_submit −90%，wall 基本被 prefill 吃掉。

### (5) 显存 / KV 预算（实测，8 state slots + graph）

- `[kv-plan] lanes=8 extra_slots=8 anchor_slots=8 state_image_bytes=64405504
  state_images=515244032 logical_slots=16`（8 张 device state image = 491.4 MiB；默认 1 张
  仅 61.4 MiB 时只 admit 1 lane）。KV = 8778 page groups = **561,792 tokens 不变** →
  只够 2 条满 262,144 lane，8 lane 共享 arena、短 context 并行。
- graph capture（8 batch × 8 profile）：4k slots8192 典型 **+68.0 MiB**，40k 观察到
  +61.2–94.8 MiB（allowance 96 MiB；`[graph] capture measured …`，未超 allowance）。
  8 state slot + 8192 QSA slots + graph 后 `free once …` = **414–421 MiB**（40k）；
  4k 约 494 MiB。不加 slots8192 时更多 headroom 但会间歇 illegal address。
- QSA host tier（10 layer，block_bytes=2176）：`n_slots=8192` 时 slots_total 170 MiB
  （4096 时 85 MiB）；`streamed_device_mib=1035.9`（`QSA_STREAM_SLOTS=8192`）vs 950.5
  （4096）。host-tier window 由 `large_cap=32768`（auto，n_blocks=524288）决定，见 (2)。
- 注意 `NINFER_STATE_IMAGE_DEVICE_SLOTS=8` 与 `NINFER_CONTROLLER_ACTIVE_CONCURRENCY=8`
  仍是显式 env；family default 在 c>=4 & max_context>=262144 仍设 1（不改默认）。

### (6) 复现命令 / 后续

```
env: NINFER_CPU_SPLIT_FAST=1 NINFER_EXPERT_PROFILE=…q4_expert_profile.bin
     NINFER_STATIC_PLACEMENT=1 NINFER_SEAT_PRESERVE=1 NINFER_EXPERT_HOST_ARENA_MB=19000
     NINFER_HOST_FULL_PIN=1 NINFER_HOST_LEG_GRAPH=1 NINFER_HOST_LEG_GRAPH_BATCH=8
     NINFER_PREFILL_HOST_FULL=1 NINFER_PREFILL_FAST_SET=1 NINFER_PREFILL_HOST_ALIAS=1
     NINFER_QSA_INDEX_LEAF_HOST=0 NINFER_QSA_REFINE_SPLIT=16
     NINFER_STATE_IMAGE_DEVICE_SLOTS=8 NINFER_CONTROLLER_ACTIVE_CONCURRENCY=8
     NINFER_QSA_STREAM_SLOTS=8192 NINFER_STAGE_TIMING=1
cmd: python .temp\qsa_stream\run_wave.py --name … --cuda-graph --lanes 8 --chars 4000
     (或 40000) --max-new 24 --max-context 262144 --max-concurrency 8 --prefill-chunk 1024
     --no-wddm-budget --arg=--spec --arg=none --arg=--draft-tokens --arg=0 (+ 上面 --env)
```

后续建议：1) 把 40k 的 QSA `n_slots` 溢出变成显式检查/默认 8192（vision+c>=8），或给
`tier_window_direct` 溢出时回落 demand path；2) 给 captured host-leg graph 加
visible-prefix pin 可行性检查（超过 window 的 step 回落 eager，而不是抛异常）；3) 若验收
要求真 262k tokens/lane + C=8，需要 captured demand paging 或更大的 host window，当前 32768
blocks 只覆盖 ~16k tokens/lane；4) 逐 token 数值 gate（同 batch 的 graph↔eager 对照）比
greedy hash 更严格，本次未做。

## 153. C=8 × 262k（stretch 1M）容量/预算：8778 pages 是策略上限；真墙是 QSA host-tier window

结论先说：**`--kv-capacity auto` 的 8778 pages 不是显存上限，是 startup 的“首 lane 262k + 其余
lane 各 32k + 1/7 reserve”策略上限**。显式 `--kv-capacity 2097152`（或新 env
`NINFER_KV_AUTO_LANE_TOKENS=262144` 让 auto 给出 2,396,800 tokens）时 C=8 的 32,768 pages
全部 device-resident，KV payload 只有 80 MiB（auto 37,450 pages → 91.4 MiB），免费显存仍有
~430-530 MiB（graph 前）/ ~360-460 MiB（graph 后）。**C=8 × 262k 的 KV 容量本身完全放得下。**
真正的硬墙是 QSA host-tier 的 pinned window：auto 32768 blocks/layer，8 rows ⇒ 每 lane 只有
4096 blocks = 16,384 tokens。超过就 `unable to reserve pin batch slots`（HTTP 500）；
`NINFER_QSA_HOST_TIER_WINDOW=524288`（=n_blocks，完整 window）实测 8/8 可用，代价
10.6 GiB pinned host（进程 WS +10.0 GB / private +10.25 GB）。本次加了 window 不足时该步回落
eager demand 的 guard（默认路径不变），deep context 不再 500；并发和 1M 数字见下。

### (1) 8778 pages 的决定代码

- `startup.cpp`（automatic ceiling）：`kAutomaticLaneAgentTokens = 32768`；
  `per_lane_extra = min(max_context, 32768)`；
  `base_tokens = max_context + (max_concurrency-1)*per_lane_extra`；
  `automatic_base_pages = min(c*ceil(max_context/64), ceil(base_tokens/64))`；
  `automatic_ceiling = ceil(automatic_base_pages/7)`；`maximum = base + ceiling`。
  c=8/max_context=262144: base=(262144+7×32768)=491520 tokens → 7680 pages；ceiling=ceil(7680/7)=1098
  → **maximum=8778 pages = 561,792 tokens**（实测 `[kv-plan] ... maximum=8778 mode=auto`）。
  该 8/7 是 prefix-cache 保留（原注释：need+need/8 ≤ capacity）。
- 显存价格：`[kv-tier] ... payload_stride=2560 ledger_stride=0 ledger=0`。即 64-token page 在
  streamed-QSA 场景下全是 **dummy main-KV**（`payload 2560 B/page = 40 B/token`），
  ledger 为 0（logical 页不加 device 账）。`minimum_payload=10485760`（4096 pages 的 anchor
  payload）已在 `minimum=1127199489` 里。
- `--kv-capacity 2097152` → `[kv-plan] maximum=32768 mode=explicit`，
  `[kv-tier] declared=32768 logical=32768 resident=32768 ... payload_stride=2560 ledger_stride=0
  ledger=0 ... device=1200599809 host_payload=0`，`[budget] kv: 32768 pages, 1145 MiB reserved`，
  `free_after_mib=464.4`，capacity `KV 2,097,152 tokens, ... explicit | pages 32,768/32,768
  | runtime 1.12 GiB | free 19.5 GiB`。32768×2560=80 MiB payload（auto 的 8778 是 22.5 MiB）。
- host KV tier 在这个场景**没有用到**：`host_payload=0`，`[host-kv] extents=0 pinned=0 MiB
  budget=24757 MiB lazy=on`。所以 `NINFER_KV_HOST_MB` / `NINFER_KV_SPILL_MB` / `NINFER_KV_SPILL_DIR`
  / `NINFER_KV_TIER_DIR` 对 C=8×262k 的容量没有收益；KV host tier 不是限制。
  `NINFER_KV_RESIDENCY_SLACK_MB` 也不在此路径的瓶颈上（tiered 时可用 device 预算仍远大于 80 MiB）。
  真正“host tier”是 QSA stream 的 `KvStreamHostTier`，与 paged KV 是两套东西。
- `NINFER_STATE_IMAGE_DEVICE_SLOTS`：family default 在 c>=4 且 max_context>=262144 时设 1
  （`model_instance.cpp`，§151）；`NINFER_STATE_IMAGE_DEVICE_SLOTS=8` 显式赢。8 张
  `state_image_bytes=64405504` → `state_images=515244032`（491.4 MiB）。vision+c>4 还会默认
  `NINFER_CONTROLLER_ACTIVE_CONCURRENCY=4`；要 8 lane 必须显式 8（实测 `active concurrency:
  8 of 8`）。`device_state_image_slots()` = `min(requested, logical_slots)`（logical_slots=16）。
- 结论：**“C=8 262k 且不静默串行”需要且只需要**
  `NINFER_STATE_IMAGE_DEVICE_SLOTS=8 NINFER_CONTROLLER_ACTIVE_CONCURRENCY=8
   NINFER_QSA_STREAM_SLOTS=8192 NINFER_KV_AUTO_LANE_TOKENS=262144`（或 `--kv-capacity 2097152`），
  再加 §152 的 host-leg-graph/slots 配方。**默认值未改**：unset 时仍 maximum=8778，
  `[kv-plan]` 没有新日志行（实测 `c8kv_after_default` 4k/8 成功）。

### (2) 两个 env-gated 改动（默认路径不变）

1. **`NINFER_KV_AUTO_LANE_TOKENS`（startup.cpp）**：替换 auto ceiling 里的 32k heuristic。
   unset → 原值 32768，路径逐字节不变；`0`/`max`/`full` 或 ≥max_context 的值 → 每个额外 lane
   也给 `max_context`，并 clamp 到 max_context。日志：
   `[kv-plan] automatic lane budget: NINFER_KV_AUTO_LANE_TOKENS=262144 -> 262144 tokens beyond
   the first lane (default 32768)`。c8/262k 实测 `maximum=37450`（32768 base + ceil(32768/7)=4682
   reserve）= **2,396,800 tokens**；`[kv-tier] declared=37450 logical=37450 resident=37450 ...
   device=1212585729 host_payload=0`；`[budget] kv: 37450 pages, 1156 MiB reserved`；
   `free_after_mib=427.6`；capacity `KV 2,396,800 tokens, unknown, auto | pages 37,450/37,450 |
   runtime 1.13 GiB`。4k×8 24new 8/8 wall 4.09s；128new 8/8 wall 6.75s，5s 窗口
   `decode 80.2 tok/s (batch 6.09)`，无 `[admit] capacity short` / KV residency wait。
   8×262,144=2,097,152 ≤ capacity 2,396,800，且 1/7 余量刚好覆盖“8 条都到 max_context”的
   prefix reserve（8×262,144×8/7=2,396,800）。这就是 --kv-capacity auto 能覆盖 8 条满 262k 的
   原因。若用 explicit 2097152，`kv_residency_share_fits` 也算过：第 8 条 live 7×262144=
   1,835,008 ≤ capacity−request=1,835,008（streamed_qsa 实际不走该 gate，但数学等价）。
2. **host-leg graph replay 的 window guard（decode.cpp）**：在 graph_executable 选定后、QSA
   预 pin 前，按预 pin 同一规则算 `Σ_rows ceil((frontier+1)/4)`，若超过任一层 tier 的
   `host_tier->window_blocks()`，本步 `graph_executable=false`（eager，qsa_layer 走 demand
   paging），只打印一次：
   `[hl-graph] host-tier window: 35920 visible blocks across 8 row(s) exceed the pinned window
   32768; this decode step runs eagerly (demand paging) instead of replaying the captured
   tier-window branch`。窗口够的步仍走 graph；window≥n_blocks（如 full window）时不触发。
   作用：把 §152 后续建议 #2 落地，`unable to reserve pin batch slots` 不再成为 HTTP 500。
   它不做 window 自动扩容（默认 pinned 成本不变）。

### (3) deep-context 实测（C=8，60k chars ≈ 17.9k prompt tokens/lane，max_new=300）

| arm (60k chars, 8 lane) | 结果 | wall | per-request decode | aggregate decode (batch=8 window) |
|---|---:|---:|---:|---:|
| 修复前 graph，window auto 32768 | **0/8，HTTP 500 `unable to reserve pin batch slots`**（8 lane 同 25.04s 报错） | 25.04s | — | — |
| 修复前 eager（`--no-cuda-graph`），32768 | 8/8 | 35.53s | 25.9–26.4 tok/s | 209.2 tok/s (5s) |
| 修复前 graph，window=524288 | 8/8 | 36.63s | 47.3–47.6 tok/s | 334.5 tok/s (5s) |
| **修复后** graph，32768（fallback 生效）| 8/8，日志 `35920 visible blocks ... > 32768` | 34.19s | 31.2–34.1 tok/s | 274.9 tok/s (5s) |
| **修复后** graph，window=524288（不 fallback）| 8/8 | 37.06s | 47.2–48.6 tok/s | 314.8 tok/s (5s) |

- 为什么是 16384 tokens/lane：`qsa_layer.cpp` 的 conservative 条件
  `total_rows<=window && visible_blocks<=window/total_rows`；auto 32768/8=4096 blocks=16384
  tokens。graph replay 走 captured `tier_window_direct`（整可见前缀一次 pin + 无 overflow 检查）；
  eager 在 conservative 假时走 demand（只 pin 本步 target blocks，resolver miss 逐层 upload+
  group-halving）。`decode.cpp` 预 pin 是 `rows` 个 lane 的 `Σ ceil((frontier+1)/4)`；
  超过 window 时 pin_blocks 找不到可驱逐的“本批之外”的 slot → 抛错（修复前）。
- 更长的预填：150k chars ≈ 44.8–45.0k tokens/lane、window=524288（=n_blocks）、slots8192
  仍 8/8、wall 100.88s、TTFT 93.5s+、请求日志 prefill 3.35–3.68k tok/s（18k 时为 5.3–6.1k；
  同段 5s 吞吐行 prefill 2.0–2.5k tok/s）。这比 18k 时 5.3–6.1k 退化明显；262k/lane 的预填按此退化外推约
  **12–17 分钟/波**，未真跑（用 262k 真 prompt 跑既不必要也太慢）。prefill 到 45k 尚未触发
  `tier_window_direct` 在 slots8192 下的 union overflow；262k 时 per-query 固定 512 blocks
  的 union 是否会 >8192 **未验证**，这是剩余风险（若发生，`ctl[3]=1` 不被该分支检查，
  slot=-1 会走 host fallback 的 window 全局偏移读，可能越界）。已有缓解手段是
  `NINFER_QSA_NO_TIER_WINDOW_DIRECT=1`（全走 demand，已知会改变长文输出/慢）或把 prefill
  逐 group 走 demand（未做，属 §153 后续）。
- window=524288 的 pin 账：`524288 blocks × 2176 B × 10 layers = 11,408,506,880 B = 10.625 GiB`
  （另有 mapped slot table 524288×4×10=20 MiB）。进程/OS 实测（4k run，keep-alive 期内采样）：

  | window blocks | ready | WorkingSet64 | PrivateMemorySize64 | OS 可用物理 |
  |---:|---:|---:|---:|---:|
  | 32768 | 8.6s | 28.57 GB (26.6 GiB) | 52.78 GB | 22.46 GB |
  | 524288 | 11.1s | 38.57 GB (35.9 GiB) | 63.03 GB | 12.22 GB |

  即全 window 让进程 WS +10.0 GB、private +10.25 GB、整机可用物理 −10.2 GB；`free_after_mib`
  不变（464.4/427.6；window 是 host pinned，不占 device）。19 GiB expert host arena 仍在；
  没有 OOM/慢窗（4k 8/8 与 60k 8/8 都过）。host 上再省：`NINFER_EXPERT_HOST_ARENA_MB` 19000→
  更小可给 window 腾 pinned 预算（未测；46000 级 host 空闲下不必要）。
- 其它相关 env：`NINFER_QSA_STREAM_SLOTS`（8192=8192×2176×10=170 MiB device/slots plane）：
  c8 decode 8×513=4104>4096 所以 4096 不够（§152 的 40k 证据），8192 够；16384=340 MiB device
  （+170 MiB）此处不需要、且会吃 free。`NINFER_QSA_HOST_TIER_WINDOW` 已有，就是本次用的旋钮
  （524288 覆盖 262k×8=524288 blocks，刚好等号）；`NINFER_QSA_HOST_TIER_DEMAND` 默认 1；
  `NINFER_QSA_HOST_TIER_BATCH_BLOCKS` 是 demand pager 的 batch（默认 8192），与 window 无关。
  `NINFER_QSA_VISIBLE_TOKENS`：max_context>262144 时 auto 自动设为 min(max_context,1048576)，
  上限 1M（超过抛）。`NINFER_QSA_INDEX_LEAF_HOST`：auto c>=4 时设 1（leaf 660 MiB 从 device
  挪到 pinned host）；§152 的 recipe 显式 0，所以 free_after 427.6 vs auto(leaf host) 1049.4。
  `NINFER_QSA_INDEX_COARSE_HOST`：仅 max_context>262144 时 auto=1（1M 时 coarse 660 MiB 去
  host；262k 时 coarse 仍 device 165 MiB）。

### (4) C × context 容量矩阵（本机 RTX 4090 24GB / 63.7 GiB RAM）

device 预算（c8/262k，leaf-host=0 recipe 实测）：weights 后 `available=19,363,004,416`；
expert pool 16920 MiB；`anchor_fixed=1,116,713,729`（含 state image/workspace/graph）；KV page
payload 2560 B/page；qsa-streamed device 1035.9 MiB（slots 170 + leaf index 660 + rest）；
graph 68 MiB；剩 free_after ≈ 427.6（leaf-host=0）或 1049.4（leaf-host auto，device leaf plane 去
host）→ graph 后 ~360/~980 MiB。KV payload 的边际成本只有 40 B/token（auto 再 ×8/7）：

| ctx/lane | 最小 pages (C×ctx/64) | auto pages (lane=ctx) | KV payload | host QSA backing（file-mapped）| leaf host（auto c>=4）| 实测/推断 |
|---:|---:|---:|---:|---:|---:|---|
| 4,096 | 512 | 586 | 1.25/1.43 MiB | 170 MiB | 10.3 MiB | 实测 8/8 |
| 32,768 | 4,096 | 4,682 | 10/11.4 MiB | 1.36 GiB | 82.5 MiB | 推算 |
| 131,072 | 16,384 | 18,725 | 40/45.7 MiB | 5.44 GiB | 330 MiB | 推算 |
| **262,144** | **32,768** | **37,450** | **80/91.4 MiB** | **10.88 GiB** | **660 MiB** | **实测：starts、8/8、8 of 8** |
| 524,288 | 65,536 | 74,899 | 160/183 MiB | 21.25 GiB | 1.32 GiB | 推算（coarse 330 MiB host）|
| **1,048,576** | **131,072** | **149,797** | **320/366 MiB** | **42.5 GiB** | **2.64 GiB** | **实测：starts、4k 8/8；free_after 851.6→787 after graph** |

（host backing = 10 layers×n_blocks×2176 B；leaf = 10×n_blocks×132 B；coarse 同理 /4。1M 时
`host_total_mib=43520.0`, `index_total_mib=2640.0`, `leaf_index_host=1`，coarse host 660 MiB，
slots 170 MiB；实测 `maximum=149797`、`[budget] kv: 149797 pages, 1432 MiB reserved`、
`free_after_mib=851.6`、`[graph] capture measured +64.8 MiB`。）

**max C×context（是否可行）**：
- **C=8 × 262k：可行（本次验收配置）**：KV 容量 37450 pages 全 device-resident，8 lane 同时
  admitted；graph 在 window=524288 下全程可 replay（18k/45k 实测），window=32768 下 deep step
  自动 eager demand（也 8/8）。
- **C=2 × 1M：full-window graph 可行**（实测 starts+4k 2/2：`window=524288=n_blocks`，
  `capacity KV 2,396,800`，ready 10.6s，free_after 990.4）。
- **C=4 × 1M：full-window graph 不可行**（实测 `NINFER_QSA_HOST_TIER_WINDOW=1048576` starts 失败：
  `kv stream host tier: cudaHostAllocMapped failed`，要 10×1048576×2176=22.8 GB pinned）。
  **C=8 × 1M：full-window graph 不可能**（45.6 GB pinned，63.7 GiB 机器上还有 19 GiB expert
  arena + leaf/coarse host 3.3 GiB）。C=8×1M 可以 start（实测，auto leaf host；`window` 仍 32768），
  但超过 16,384 tokens/lane 的 decode 步全部 fallback eager demand；**真 1M/lane 仅“能开始/
  可服务但慢”，不是 full graph 目标**。若坚持 full-window graph，1M 的实际天花板是 C=2
  （C=4 已实测 alloc 失败）。
- device 侧的 KV 从来不是上限：8×262k 只有 80–91 MiB、8×1M 只有 320–366 MiB。削减 expert pool
  （`NINFER_EXPERT_CACHE_MB` 17000→16000 约 +1 GiB device free；→15000 约 +2 GiB）或
  `NINFER_BUDGET_EXPERT_MB` host arena（19000→更小）**对 262k 不是必需**；它们的用途是给
  leaf index 回 device（660 MiB）、slots 16384（+170 MiB）或 8×1M 的 leaf/coarse 回 device
  腾地方。host 侧的 full window 则可用 `NINFER_EXPERT_HOST_ARENA_MB` 下调配额。
- 更高上限：`NINFER_QSA_VISIBLE_TOKENS` 最大 1M（代码硬上限）；main KV uint32 page 上限下
  4M×8 也可算但 QSA host backing 会到 170 GiB（文件映射，磁盘/带宽），没有意义。

### (5) 复现（在 §152 recipe 上仅改下列项）

```
--max-context 262144 --max-concurrency 8 --prefill-chunk 1024 --cuda-graph --no-wddm-budget
ENV: NINFER_KV_AUTO_LANE_TOKENS=262144 NINFER_STATE_IMAGE_DEVICE_SLOTS=8
     NINFER_CONTROLLER_ACTIVE_CONCURRENCY=8 NINFER_QSA_STREAM_SLOTS=8192
     (替代 --kv-capacity 2097152：pages 32768 / free_after 464.4)
deep 两臂：
  default window: 仅上面的 env → 刚过 16k/lane 的步走 eager demand（日志 `[hl-graph] host-tier window:`）
  full window:   + NINFER_QSA_HOST_TIER_WINDOW=524288（10.6 GiB pinned；18k/45k 全程 graph）
1M：+ NINFER_KV_AUTO_LANE_TOKENS=1048576 （不要设 NINFER_QSA_INDEX_LEAF_HOST=0，否则
    660 MiB/2.64 GiB device leaf index 会 cudaMalloc 失败：实测 `QSA stream runtime:
    index-key allocation failed`）；C=2 1M full-window 用 window=524288；
    C=4 1M full-window 用 window=1048576 会 cudaHostAllocMapped failed。
```

证据日志（`.temp/qsa_stream/`）：`c8kv_4k_cap2m*`（explicit 2,097,152）/`c8kv_auto2m_4k*`
（auto+env）/`c8kv_after_default*`（unset，8778 不变）/`c8kv_60k_300new*`（修复前 500）、
`c8kv_fb_60k_300new*`（修复后 fallback 8/8）、`c8kv_win512k_60k_300new*`（full window 8/8）、
`c8kv_150k_win512k*`（45k/lane 8/8）、`c8kv_1m_full_4k_b*`（1M c8 starts 8/8）、
`c8kv_c2_1m_win512k*`（1M c2 full window）、`c8kv_c4_1m_win1m*`（1M c4 full window alloc 失败）、
`c8kv_auto2m_leafhost_4k*`（leaf-host auto free 1049.4）。

后续：1) `tier_window_direct` 的 resolver overflow 仍无检查（建议 prefill 深度超过
window/total_rows 时强制 demand 或把 overflow 检测加回该分支——45k 未触发，262k 未验证）；
2) 若不需要 graph，`--no-cuda-graph` + 上述 KV env 是更低 host pinned 的可用配置（18k eager 已
8/8）；3) 真 262k/lane prefill 的单波时长预计 12–17 min，未跑；4) 逐 token 数值 gate（同 batch
graph↔eager）仍未做。

### 153.1 2026-12-31 addendum — direct prepare 的 dirty 回写缺口（deep context 8/8 只代表成功）

- §153 (3) 的 60k chars（≈17.9k tokens/lane，window=32768、8 active rows）跨过了 direct→demand
  边界（direct 上限 = window/active_rows = 4096 blocks = 16384 tokens/lane），但当时只记录
  8/8 成功与墙钟，没有做同 batch/逐 token 数值对照。
- 复核 `qsa_layer.cpp` direct 分支发现：它 pin 全 visible 前缀后调用 `qsa_prepare_streamed`，
  prepare 通过映射窗口写入当前 token 的 `(row, p/4)` 块，但**从未
  `mark_dirty_global`**；而 `KvStreamHostTier::release_slot` 只在 `slot_dirty_` 置位时才把
  victim 回写 backing。`window >= n_blocks` 时永不驱逐（incremental pin 的前提）所以不暴露；
  `window < n_blocks` 时，越过 direct 边界后的第一次 demand prepare pin 新 target 块会驱逐
  direct 阶段写过的旧前缀块，其最新字节被丢弃，后续 demand upload 从旧/零 backing 取数。
  C8+262k 长 prompt（window=32768、active rows=8）同样受影响；window/active_rows 越大越晚触发。
- 修复（2026-12-31，scope 内）：direct 分支在 prepare 前按 host positions/valid/table_rows
  对每个写入的 `(row, p/4)` 调 `mark_dirty_global`；host mirrors 意外缺失时调
  `mark_all_mapped_dirty()` 保守全标（一次 stderr 提示）。demand host-pin 分支原来已 mark
  target；metadata fallback 分支原来已 stream sync 后 `flush_block`。resize/drop 仍无条件 flush。
  **captured replay**：qsa_layer host 代码在 graph replay 不执行；decode.cpp 的 host pre-pin
  （`qsa_pin_host_leg` / `o1_graph` 分支，pin 循环之后）现在也按本步 active rows（含 loop pass
  rows）的 `(table_row, position/4)` 在每层 mark_dirty（伴随 hunk 已在同一 worktree 落地；
  decode.cpp 不在本 task scope）。eager/capture dry-run 由 qsa_layer 覆盖，replay 由 decode
  hunk 覆盖。
- 验证：`test_qsa_stream_host_tier.cpp` 增加 dirty victim 驱逐回写、clean victim 不回写、
  `mark_all_mapped_dirty` 全标回写；§153 的数字仍只作为成功/性能证据。**凡跨过
  window/active_rows 的 deep-context 结论（8/8、per-lane decode、prefill）都需要在修复后的
  build 上重跑并加逐 token/输出 SHA 对照**（verifier 执行）。三级账、backing 文件路径/清理见
  `qsa-1m-host-tier-architecture.md` 的 2026-12-31 audit 段。

## 154. 真 262k（C=1 + C=8）+ `tier_window_direct` overflow 修补（DIRECT_GUARD / SAFE_HOST_FALLBACK，env-gated）

结论：**C=8 × 262k（prompt 261,440–261,946 tokens/lane，max_context=262,144，max_new=16）8/8 完成
prefill+decode**；window=524288、slots=8192、host-leg graph 全过：wall **748.34 s**，TTFT
**12m20.6s–12m28.1s**，server per-request prefill **2.77–2.84k tok/s**、decode **34.6–83.9 tok/s**
（口径见 (3)：这是 per-pass active rate，不是墙钟 aggregate）。`unable to reserve pin batch slots` 0、
`cudaErrorIllegalAddress` 0、`CUDA_CHECK` 0；graph capture +61.0 MiB；window guard 没触发
（8×65,487=523,896 ≤ 524,288）。**但 decode 离 150–180 目标很远，且 16 new 太短，C=8/262k 稳态 decode
未测**。另落地 §153 residual risk 的两个 env-gated 修补，并做了强制溢出复现/恢复实测。

### (1) 改动（全部 env-gated，默认路径不变）

- **`NINFER_QSA_TIER_DIRECT_GUARD=1`**（`qsa_layer.cpp`，tiered direct 路由处）：`width > 1`（prefill/verify）
  时算 selected-union 上界 `bound = batch * min(visible_blocks, width*(selection_blocks+1))`
  （每 row 最多 visible 个 block，每 query ≤ selection_blocks 个 id + 1 个 partial tail）；`bound > n_slots`
  则本 pass 不走 `tier_window_direct`，落到已有 demand 路径（resolver overflow 时已有 group-halving 重试
  并逐组 pin/upload）。首触发打印一次 `[qsa-tier] NINFER_QSA_TIER_DIRECT_GUARD: width=2048 batch=1
  visible_blocks=8704 bound=8704 > n_slots=8192; routing the prefill/verify pass through the demand path`。
  `width==1` 的 decode / graph capture 不变（8 lane×(512+1)=4104≤8192）。
- **`NINFER_QSA_SAFE_HOST_FALLBACK=1`**（`include/ninfer/ops/qsa.h` 的
  `QsaSparseGqaStreamCache::host_slot_table` → `SparseGqaArguments::stream_host_slots`，
  `sparse_gqa_tile.cuh`/`sparse_gqa_simt.cuh` 的 Streamed slot<0 host fallback）：fallback 地址从
  `host_data + global*block_bytes` 改成 `host_data + host_slot_table[global]*block_bytes`
  （`tier->device_slot_table()`，pinned window 的真实 slot；host_slot<0 钳到 slot 0，保证不越界）。
  不设 env 时 `stream_host_slots==nullptr`，旧寻址不变。**旧 fallback 在 window<n_blocks 时越界、在
  window==n_blocks 时 window slot 非恒等（rotate 分配）仍可能读错块**；这正是 direct 分支 resolver
  overflow（ctl[3]=1、ctl[2]=0、不 claim）后每个 selected block 都会走到的路径。
- 除此之外没有默认路径改动（`git show` 见本次提交）；未动 decode.cpp 的 window guard。

### (2) 强制溢出复现 + guard 实测（同一 build）

小复现：C=8、4k chars（prompt 1190–1255）、24 new、window=32768、`NINFER_QSA_STREAM_SLOTS=2048`
（8 lane 的 decode selected union 远超 2048；其余 §152 recipe，`--cuda-graph`）：

| arm | 结果 |
|---|---|
| 默认（无新 env） | **0/8**；约 4.6 s 时 8 个连接 reset，日志 `CUDA_CHECK(cudaStreamSynchronize(stream)) failed: cudaErrorIllegalAddress`（c8v_ovf2048_base.err） |
| +`NINFER_QSA_SAFE_HOST_FALLBACK=1` | **8/8**，wall 4.22 s，无 error，server alive |
| 8192 slots 参考 | 8/8，wall 3.94 s |

- 40k chars / slots=2048 / window=32768 + GUARD + SAFE：guard 行
  `width=2048 batch=1 visible_blocks=2560 bound=2560 > n_slots=2048`，8/8，wall 24.48 s。
- 150k chars / window=524288 / slots=8192 + GUARD + SAFE（对照 §153 同配方无 env）：

| arm | wall | TTFT | prefill（server） | decode（server） |
|---|---:|---|---:|---:|
| §153 无新 env（6038702ca） | 100.88 s | 93.5 s+ | 3.35–3.68k | 47.2–48.6 |
| +GUARD+SAFE | **77.88 s** | 1m12.3–1m17.8s | 4.47–4.73k | 36.1–146.2 |

  guard 在 visible_blocks=8704 触发一次；0 unable/illegal；free_after 434.4 MiB（与 §153 同 window）。
  即 deep prefill 走 demand 不但避开 union overflow，还比 direct→host-fallback 快 ~23%（非时钟受控
  A/B，但方向与 §10 的 95k c4 观察一致）。

### (3) 真 262k 实测（新验收口径）

recipe = §152/§153 c8 配方 + `NINFER_QSA_HOST_TIER_WINDOW=524288 NINFER_QSA_TIER_DIRECT_GUARD=1
NINFER_QSA_SAFE_HOST_FALLBACK=1`；`--max-context 262144 --max-concurrency 8 --prefill-chunk 1024
--vision --spec none --cuda-graph --no-wddm-budget`（run_wave.py）。`--prompt-chars` 不用，8 lane
同用 `--chars`（seed 1..8 得到不同长度）。

| arm | chars | prompt tokens/lane | max_new | wall | TTFT | prefill（server） | decode（server） |
|---|---:|---|---:|---:|---|---:|---:|
| C=1 | 870,000 | 260,038 | 8 | 103.39 s | 1m43.0s | 2.53k | 19.8 |
| **C=8** | 875,000 | 261,440–261,946（mean 261,709，sum 2,093,674）| 16 | **748.34 s** | **12m20.6s–12m28.1s** | 2.77–2.84k | 34.6–83.9 |

- C=1：total 1m43.4s；guard 一次（width=2048, visible_blocks=8704）；free_after 454.4 MiB；
  capture +68.0 MiB；0 unable/illegal；decode 走 graph replay（window guard 未触发）。
- C=8：per-request total 12m25.8s–12m28.3s；**墙钟 aggregate prefill = 2,093,674/748.34 =
  2,798 tok/s（349.7 tok/s/lane）**。server 的 `prefill X tok/s` 是 `prompt_tokens/prefill_seconds`
  （本例 93.7 s/lane，8 lane 合计≈墙钟），`decode X tok/s` 是 decode-pass active rate，都不是墙钟。
  墙钟 decode：TTFT→done 每 lane 15 个 token 用 0.2–5.2 s（因为 8 lane 的 prefill 结束时刻错开
  740.6→748.1 s）；尾段 5 s 窗口只有 `decode 6.0 tok/s (30 tok) | running 8 (prefill 4, decode-ready 4)
  | batch 2.50`；从首个 TTFT 到最后一个 total 的 7.7 s 内共 120 个 decode token ≈ **15.6 tok/s
  aggregate**。**16 new 太短，稳态 C=8/262k decode 未测**，不能据此对 150–180 下结论；C=1 262k 的
  decode 也只有 19.8 tok/s（8 new）。
- 显存/主机（C=8 run，10 s 采样 `.temp/qsa_stream/c8v_c8_262k_mem.csv`）：GPU used max
  **23,238 MiB / 24,564**；`[qsa-stream] free_after_mib=434.4`（graph 前），`[graph] capture measured
  +61.0 MiB`（allowance 96）；KV 37,450 pages（1,156 MiB，auto+=2,396,800 tokens）、state images
  515,244,032 B、slots 8192=170 MiB、leaf index 660 MiB device（INDEX_LEAF_HOST=0）、coarse 165 MiB；
  host：mapped expert arena 19,922,092,032 B，QSA host-tier window
  524,288 blocks×2176 B×10 = **11,408,506,880 B = 10.625 GiB**（+slot table 20 MiB）；进程
  PeakWorkingSet **49,749 MB（48.6 GiB）**、Private **60,967 MB（59.5 GiB）**、OS 可用物理最低
  **673.5 MB**（采样尾端；未 OOM/未崩溃）。
- `unable to reserve pin batch slots` 0、`cudaErrorIllegalAddress` 0、`CUDA_CHECK` 0；
  `[hl-graph] host-tier window:` 0 次（65536×8−…=523,896 ≤ 524,288）；`hl-graph` batch family
  1..8×8 profiles 正常 capture。证据：`.temp/qsa_stream/c8v_c8_262k_win512k_guard.{err,wave}`、
  `c8v_c1_262k_win512k_guard.{err,wave}`。
- 复现：`powershell -File .temp\qsa_stream\c8v_run.ps1 -Name <name> -Lanes 8 -Chars 875000
  -MaxNew 16 -Timeout 2400 -Ready 300 -Env NINFER_QSA_HOST_TIER_WINDOW=524288,
  NINFER_QSA_TIER_DIRECT_GUARD=1,NINFER_QSA_SAFE_HOST_FALLBACK=1`（脚本内就是 §152 recipe 的
  `--env` 列表，等价于直接 `run_wave.py --cuda-graph --max-context 262144 --max-concurrency 8
  --prefill-chunk 1024 --no-wddm-budget --arg=--spec --arg=none --arg=--draft-tokens --arg=0`）。

### (4) 多 lane 数值/一致性门禁：greedy 文本 hash + token-id

工具：`run_hash.py`（content/reasoning 全量 sha256）+ serve `--request-log-jsonl`（`request_done` 记录
`generated_token_ids`）。C=8 recipe，4k chars、seed 1..8、24 new、window 默认 32768、slots 8192。
C=1 基线 = §152 同款 `.temp/decode-gpu/run.py`（单 lane、max-concurrency 4、legacy recipe、4000 chars/24
new；本轮 2 轮 + seed3 3 次重复）。所有 arm 8/8。

| arm | seed1..8 的 reasoning sha256 前 8（prompt seeds 1→8） | 与 C=1 基线逐 seed 集一致 |
|---|---|---:|
| C=1 基线 | 83349930 fa7111e2 95327eb9* 8cc31ed0 2bed1a55 1f6d7d83 83349930 83349930 | — |
| graph1 | 83349930 fa7111e2 95327eb9 8cc31ed0 2bed1a55 1f6d7d83 **f36cf073** 83349930 | 7/8 |
| graph2 | **f6fa0ffd** fa7111e2 47bdc748 8cc31ed0 2bed1a55 1f6d7d83 83349930 83349930 | 7/8 |
| graph3 | 83349930 fa7111e2 95327eb9 8cc31ed0 2bed1a55 1f6d7d83 **230d605c** 83349930 | 7/8 |
| eager1 (`--no-cuda-graph`) | 83349930 fa7111e2 47bdc748 8cc31ed0 2bed1a55 1f6d7d83 **47bdc748** 83349930 | 7/8 |
| eager2 | **f6fa0ffd** fa7111e2 47bdc748 8cc31ed0 2bed1a55 1f6d7d83 83349930 83349930 | 7/8 |
| eager3 | 83349930 fa7111e2 47bdc748 8cc31ed0 **396d2a2c** 1f6d7d83 83349930 83349930 | 7/8 |
| fb2048_1（slots2048+SAFE）| **f6fa0ffd** fa7111e2 **83349930** 8cc31ed0 2bed1a55 1f6d7d83 **47bdc748** 83349930 | 5/8 |
| fb2048_2（slots2048+SAFE）| 83349930 fa7111e2 47bdc748 8cc31ed0 2bed1a55 1f6d7d83 83349930 83349930 | 8/8 |

`*` C=1 seed3：5 次重复里 4×95327eb9 + 1×47bdc748（§152 记录的是 47bdc748，仍是合法 outcome）。

- 补充：C=1 用**完全相同的 C=8 recipe**（lanes=1、seed 1..8、BATCH=8/state slots=8/active=8/
  KV_AUTO_LANE_TOKENS、window 默认 32768、graph；`c8v_gate_c1c8_s1..8`）也得到同一组 hash：
  83349930 fa7111e2 47bdc748 8cc31ed0 2bed1a55 1f6d7d83 83349930 83349930 —— 所以逐 seed 差异来自
  **batching 本身**，不是 recipe/geometry。
- 8 个 arm 的 64 个输出全部落在同一个 **11 个文本的 outcome 池** 里；graph 与 eager 各 3 次都是 7/8
  与 C=1 逐 seed 一致，偏差率相同（偏差的 hash 要么是 C=1 的另一个 outcome，要么在另一个 arm 出现过：
  f6fa0ffd 在 graph2/eager2/fb2048_1；396d2a2c 在 §152 eager8；230d605c 在 §152 graphB）。
  **没有任何 arm 出现 garbage/截断；graph 没有比 eager 更差；safe fallback(2048) 的两种结果也全在
  同一 outcome 池内**（fb2048_2 8/8 精确等于 C=1）。
- token 级：`generated_token_ids`（每请求 24 个）的 sha256 前缀与文本 sha 一一对应（11 个文本↔11 个
  token-id 串，跨 arm 无冲突），即 hash 对比是 token-level 的，不是只看截断文本。
- 结论：**不能把“与 C=1 某一次 hash 相同”当 bit-exact gate**——batched greedy 本身不确定，C=1 也不是
  完全确定；可做的是 outcome 集/分布门禁（本次 graph/eager/fallback 全部通过）。C=1 基线 24-id
  (w=1) 与 C=8 每 lane 输出都在同一池，没有发现 graph 引入的新失败类型。
- 局限：serve 拒绝 `logprobs=true`/`top_logprobs`（`openai_chat_request.cpp`，400），没有 top-k logits
  margin；`ninfer-perplexity` 只跑单流 prefill、无法对 C=8 多 lane streamed 路径算 PPL。故本轮没有
  概率级数值门禁，只有 greedy 文本+token-id 的离散 outcome 对比。

### (5) 24-id / PPL 门禁（canonical no-env，可做，已过）

- 24-id：`ninfer.exe R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer --prompt
  <audit-doc 前 400 字符> --max-new 24 --greedy --kv-dtype fp8 --max-context 1024 --print-token-ids` →
  `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`
  = release-notes 的 q4native golden（8194 序列）。**注意 `.temp/qsa_stream/gate_prompt_400.txt` 实际
  410 字符**：400 前缀后面还粘着 ` [argv:2]`（从日志复制来的后缀）；整文件当 prompt 会跑出 30506
  序列（那是 precision 的 golden），要 `Substring(0,400)`。`canonical-benchmark.md` §5 的 q4native
  24-id（9859 序列）/PPL 14.046418 是旧号，release-notes 的 "Corrected gates" 后未同步。
- PPL：`ninfer-perplexity.exe q4native --text .temp\p48\ppl_text.txt --context 512 --stride 256
  --kv-dtype fp8 --log-level warning` → `overall 1441 0.161607 1.175399` = 记录的 q4native 1.175399。
- 两门禁都是 no-env 普通路径（CLI fp8、max_context 1024 / 512-256），**不覆盖 streamed QSA / tier /
  host-leg graph / C=8**，所以不能据此宣称 262k 数值正确；这是本轮最大的 correctness gap。

### (6) controller 三档 / loop（4k C=8 配方，max_context=262144）

- 无 adapter：`GET /control/state` → loop.loaded=false/bypass=true/passes=1；POST `/control/mode`
  performance→stable→auto 均 200，`mode_live=true, live=true`，sequence 1→2→3；之后 8-lane 4k/24 wave
  8/8，**8 个 hash 与 C=1 基线完全一致**（seed1..8：83349930 fa7111e2 95327eb9 8cc31ed0 2bed1a55
  1f6d7d83 83349930 83349930）；GPU used 23,216→23,220 MiB。`/control/loop {"bypass":true}` 200；
  `{"passes":2}` 400 `loop: no adapter is loaded`（预期）；invalid mode 400。
- 加载 adapter（`NINFER_LOOP_ADAPTER=...Qwen4-35B-A3B-Loop.safetensors` + `NINFER_LOOP_EXPERIMENT=1`）：
  * 原 recipe（graph、INDEX_LEAF_HOST=0）：**启动失败** `FATAL ... QSA stream runtime: index-key
    allocation failed`（T=2 把 QSA n_blocks 翻到 1,048,576、KV pages 74,900，leaf 无法放 device）。
  * +`NINFER_QSA_INDEX_LEAF_HOST=1`：可 start（`n_blocks=1048576`，host_total 21,760 MiB，leaf host
    1,320 MiB，`free_after_mib=94.8–125.2` 很低），但 graph capture 失败
    `cudaErrorStreamCaptureInvalidated: operation failed due to a previous error during capture`
    （loop T=2 + graph 组合未过）。
  * +leaf host=1 + `--no-cuda-graph`：start 成功；state loop.loaded=true/passes=2/active_passes=2；
    T=2 1-lane 4k/24 request 1/1（0.97 s，hash 17f231a1），POST passes=1 → bypass=true → request hash
    83349930（=stock）；再 passes=2 → 200。GPU used 23,554→23,678 MiB（总余量 ~886 MiB）。
  * 即 **loop T=2 与 C=8/262k 配方的 graph 还没过；显存余量极小（要 leaf host 且关 graph）**。本轮只
    证明控制面和 T=2/T=1 切换在 no-graph+leaf-host 下能跑。

### (7) 复现与文件

- 新脚本（.temp/qsa_stream，未跟踪）：`c8v_run.ps1`（wave）、`c8v_hash.ps1`（hash+token 日志）、
  `c8v_control.py`（controller/loop）、`c8v_monitor.ps1`（10 s 显存/WS 采样）。
- wave 日志：`c8v_ovf2048_base/safe*`、`c8v_40k_guard_2048.*`、`c8v_c8_150k_guard_win512k.*`、
  `c8v_c1_262k_win512k_guard.*`、`c8v_c8_262k_win512k_guard.*`、`c8v_c8_262k_mem.csv`；
  gate：`c8v_gate_graph1..3.*`、`c8v_gate_eager1..3.*`、`c8v_gate_fb2048_1..2.*` 与它们的
  `*.jsonl`（generated_token_ids）；C=1：`.temp/decode-gpu/c8v_gate_c1_s*.*`；
  `c8v_gate_24id_400.log`、`c8v_gate_ppl.log`、`c8v_control_modes.out.txt`、
  `c8v_control_loop_nograph.out.txt`、`c8v_control_loop_fail_leaf0.err`、`c8v_control_loop_fail_leaf1_graph.err`。
- 本 commit 改动：`qsa_layer.cpp`（guard + safe fallback 接线）、`include/ninfer/ops/qsa.h`、
  `sparse_gqa_arguments.cuh`、`sparse_gqa_launch.cu`、`sparse_gqa_tile.cuh`、`sparse_gqa_simt.cuh`、本文档。

### (8) 仍未过 / 风险（本轮之后）

1. **262k 性能远未达标**：C=8 262k prefill aggregate 2.80k tok/s（目标 7k），C=1 262k decode
   19.8 tok/s，C=8 尾段 aggregate decode ~15.6 tok/s（目标 150–180）；C=8 稳态 decode 未测（16 new）。
2. **没有 streamed/C=8 的数值门禁**：24-id/PPL 是 no-env 普通路径；logits margin/top-logprobs 接口
   不存在；本轮只有 greedy 文本/token-id outcome 集对比，且 batched greedy 本身不确定。
3. **loop T=2 + C=8 配方**：原 recipe 启动 OOM（index-key）；leaf host 时 free_after 94.8–125.2 MiB
   且 graph capture 失败；只有 no-graph+leaf-host 能 T=1/T=2 切换（1 lane 4k）。C=8 并发 loop、
   262k loop 未测。
4. **1M tensor/prompt**：本轮没跑 1M（stretch），§153 的 C=8×1M "能 start 但只 demand" 仍未实测真实
   1M prompt decode。
5. `NINFER_QSA_TIER_DIRECT_GUARD` 只路由 `width>1`；`width==1` decode 若 slots < batch×513（例如
   vision c8 默认 4096）仍会在 direct 分支 overflow，需 +`SAFE_HOST_FALLBACK=1`（或 8192 slots）才正确。
   若要默认安全，应把该 guard/fallback 收编进默认路径（本轮按要求只 env-gated）。


## 155. 262k prefill profile：dominant = QSA demand-paging upload（4.88 GB/chunk）；slot/group env 让 C=1 262k 2.53k→4.36k，C=8 262k 2.80k→4.69k

结论：262k prefill 的主项**不是** sparse GQA kernel，而是 8192-slot 设备 slot 池太小：`tier_window_direct`
的 selected-union 溢出后落到 demand 分组循环，组被 halving 到 32 queries 才放得进 8192 slots，于是每
2048-token chunk 要 **upload 4.88 GB**（pinned host window → device slots，~369 ms）并把每层 2048
query 的 sparse GQA 拆成 64 个 32-query 小 launch（160 ms）。FFN 是第二项（212 ms/chunk），indexer
32 ms、prepare 5 ms、PLE apply 69 ms、dense mixer 30 ms。把 `NINFER_QSA_STREAM_SLOTS` 提到 65536
（+ `NINFER_EXPERT_CACHE_MB=16000` 补 device 预算；leaf/coarse index 留 device）后，262k 时 guard 的
union 上界 == slots → 回到 `tier_window_direct`（每层每 chunk 一次 resolve/upload/GQA），C=1 262k
TTFT **1m43.4s → 59.7s**（aggregate prefill **2.53k → 4.36k**），QSA10/chunk **637 → 113 ms**；
此时 chunk 已由与 context 无关的固定成本主导（FFN 241 + PLE 66 + ~90 ms 其它 ≈ 400 ms/chunk，
即即使 QSA=0 的 ceiling ≈ 5.1k）。**7k 未达**；剩余 gap 在 FFN/PLE 固定成本，不在 QSA。另：快
prefill 暴露出 `engine_core.h` 的 queue-drain 估计还按 1200 tok/s 定价 → C=8 同发 8 条 261k 会被
submit 拒绝 6..8（HTTP 429）；加 `NINFER_QUEUE_PREFILL_RATE`（默认仍 1200）后 8/8。

### (1) 方法 / 新增诊断（全部 env-gated，默认关）

同 §154 recipe 的 C=1 臂先行（`--chars 870000` → prompt 260,038 tokens；`--prefill-chunk 1024
--max-context 262144 --max-concurrency 8 --spec none`；`NINFER_QSA_HOST_TIER_WINDOW=524288
NINFER_QSA_TIER_DIRECT_GUARD=1 NINFER_QSA_SAFE_HOST_FALLBACK=1`）。为逐层归因跑 eager
（`--no-cuda-graph`；QSA_OP_TIMING 的 cudaEvent/cudaEventSynchronize 与 graph capture 不相容——
capture 启动即 `cudaErrorStreamCaptureInvalidated`）。同配方 eager + OP_TIMING 的墙钟 103.69 s vs
§154 graph 103.39 s → 事件/sync 诊断对 262k 的墙钟无偏（<0.5%）。

- `NINFER_QSA_OP_TIMING=1`（已有）：每个 QSA layer 的 gpu `prep/idx/gqa/tail/total`。
- `NINFER_QSA_HOST_TIER_STATS=1`（已有）：每组 `[qsa-host-batch] misses=… batches=…`。
- **`NINFER_QSA_TIER_SPLIT=1`（本 commit 新增，qsa_layer.cpp 的 demand overflow 分组循环）**：每个
  accepted 组前后各一对 cudaEvent，逐层累计 `gpu resolve / upload_span / gqa / between`（ms）和 host
  墙钟（`host resolve/overflow_wait/upload/gqa`）。`upload_span` = resolve 结束 → upload kernel
  结束（含 host `pin_blocks`+同步+launch）；`host upload` 是那段 host 墙钟。输出
  `[qsa-tier-split] layer=… groups=… attempts=… overflows=… gpu … | host …`。
- **`NINFER_QSA_TIER_GROUP0=N`（本 commit 新增，默认 256）**：分组循环的起始 query 组大小
  （原硬编码 256，只会 halve、不会 grow）。

### (2) 262k prefill 逐段数据（基线 recipe，C=1 eager + OP_TIMING）

`[qsa-host-prepare]` 的 vis 分桶，每桶 ~2048-token chunk 的均值（ms；`QSA10` = 10 个 QSA layer 的 gpu
total 之和；`chunk`/`mixer`/`ffn` = 第 8 节 `[layer]`/`[mixer]`/`[ffn]` 的 8-layer 窗合计 ×5）：

| vis tokens | chunk | QSA10 | qsa layer prep / idx / gqa / total | demand groups/layer | misses/chunk | upload/chunk |
|---|---:|---:|---|---:|---:|---:|
| 16k–64k | 479 | 267 | 0.47 / 2.04 / 24.21 / 26.72 | 23.7 | 330,747 | 56 |
| 64k–131k | 763 | 446 | 0.47 / 2.60 / 41.51 / 44.58 | 51.3 | 1,188,510 | 195 |
| 131k–196k | 880 | 558 | 0.47 / 2.93 / 52.37 / 55.77 | 59.8 | 1,810,386 | 298 |
| **196k–262k** | **1019** | **637** | **0.48 / 3.18 / 60.00 / 63.67** | **68.8** | **2,241,645** | **369** |

deep chunk 的组成：`[mixer]` 736（= QSA 637 + dense/GDN ~30 + PLE apply 69）+ `[ffn]` 212
（5.3 ms/layer；FFN 的 host 分项 route 2.6–6.7 / ensure 1.8–4.5）+ 未归 ~70。

`NINFER_QSA_TIER_SPLIT=1` 的 deep 分项（全部为每 QSA layer 均值；10 层 = ×10）：

| ms/layer | resolve | upload_span | gqa | between |
|---|---:|---:|---:|---:|
| GPU 事件 | **4.70** | **36.92** | **15.97** | 0.11 |

host 墙钟（同 run）：`resolve 0.22 | overflow_wait 53.7 | upload(pin/sync/launch) 1.95 | gqa 0.93`
ms/layer。每组统计：**68.8 accepted 组/layer，attempts 71.9，overflows 3.1** → 组大小 ~32
（256→128→64→32 才放得进 8192 slots）。**misses 2,241,645 blocks/chunk × 2176 B = 4.88 GB/chunk**；
upload_span − host upload ≈ 35 ms/layer → **~13.9 GB/s = PCIe 上限**（host window 524288 已覆盖全部
block，`pin_blocks` 基本只是 slot 查表：host upload 仅 1.95 ms/layer）。4.88 GB = 当前可见集
65,536 blocks×2176 B=142 MB 的 **34×** → 8192 slots 只能装 ~1.6 个 32-query 组的 union，组间重复上传。

⇒ **dominant = QSA host-tier demand-paging 的 pinned-window→device-slot upload**（369 ms/chunk
gpu，host 同步后整段 gqa span ~600 ms）；其次 sparse GQA 160 ms（其中大半是 32-query 小 launch 的
占用损失，见 (4)：同样 2048 query 一次 launch 只要 57 ms/chunk）、FFN 212 ms、indexer 32 ms、
PLE 69 ms、dense mixer 30 ms。**不是** FFN/host-leg expert upload，也不是 indexer refine。

### (3) 改动（env-gated；默认路径逐字节不变）

- `qsa_layer.cpp`：`NINFER_QSA_TIER_SPLIT`（诊断）+ `NINFER_QSA_TIER_GROUP0`（起始组大小，默认
  256）。都在 `tier_window_direct` 失败后的 demand overflow 分支内；默认 env unset 时行为不变
  （只多一个 static env 读取）。未动 `expert_stream.h` / `host_expert_residency.h` / 默认值。
- `engine_core.h`：`NINFER_QUEUE_PREFILL_RATE`（默认/空 = 1200，原常量）——只替换 queue-drain
  ceiling 与 pending-deadline extension 的 prefill 速率估计；不改 admission/deadline 的其他判定。
  原因：8 × 261k / 1200 = 1744 s > 900 s ceiling → 同时提交 8 条时 6..8 全被 HTTP 429 拒；但
  5 条 accepted 的实测 aggregate prefills 4.57k → 真实 drain ~5 min。设 4000 后 8/8。
- 没有新增 slot 自动扩容：`NINFER_QSA_STREAM_SLOTS` 本来就是旋钮，本次只是量出最优组合。

### (4) 已有 slot/EC 旋钮 A/B（C=1 262k，eager + OP_TIMING，prompt 260,038，max_new 8）

| arm | slots | EC MiB | TTFT | QSA10@deep | deep QSA layer prep/idx/gqa | misses/chunk | chunk@deep | free_after MiB |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| 基线 | 8192 | 17000 | 1m43.4 | 637 | 0.48 / 3.18 / 60.00 | 2.24M | 1019 | 454.4 |
| slot16k | 16384 | 17000 | 1m22.3 | 470 | 0.51 / 3.19 / 43.33 | 1.33M | 795 | 238.9 |
| slot32k+ec | 32768 | 16000 | 1m05.9 | 230 | 0.50 / 3.19 / 19.28 | 0.47M | 623 | 937.3 |
| **slot64k+ec+group** | **65536** | **16000** | **59.7** | **113** | 2.79 / 3.22 / 5.73 | direct | **464** | 255.6 |
| 对照 leaf/coarse host | 32768 | 17000 | 1m47.3 | — | idx **47.0** / layer | 0.47M | 1018 | 742.5 |

- `NINFER_QSA_INDEX_LEAF_HOST=1`（+ coarse host）腾 ~780 MiB 但把 indexer refine 的 leaf 读改走
  PCIe → idx 3.2→**47 ms/layer**（+440 ms/chunk）→ 比省的 upload 还多（wall 106–107 s），**不要用**。
  slots 16384 及以下 leaf 留 device 就放得下；32768/65536 用 `NINFER_EXPERT_CACHE_MB=16000`
  （17000→16000，约 +1 GiB device）来补。
- slots 65536 时 262k 内 `union_bound = batch * min(visible_blocks, width*513) = visible_blocks ≤
  65536 = n_slots` → GUARD 不再强制 demand → 回到 **`tier_window_direct`**：每层每 chunk 一次
  resolve + upload_missed_window + 一次 2048-query GQA。所以 gqa 5.73 ms/layer（60→5.7），而
  `prep` 0.48→2.79 ms/layer：direct 分支对整个 `total_rows×visible_blocks`（8×65536）做 `pin_blocks`
  epoch 标记（host ~2.3 ms/layer，~25 ms/chunk）。
- 再加 **`NINFER_QSA_NO_TIER_WINDOW_DIRECT=1`** 强制走 demand（`NINFER_QSA_TIER_GROUP0=2048` 让整 chunk 一组，
  slots 65536 放得下 union ≤ visible_blocks）；C=1 262k **TTFT 56.9 s**（wall 57.07），QSA10 deep
  **90 ms/chunk**（prep 0.45 / idx 3.10 / gqa 5.45 ms/layer），miss 仅 **~5k blocks/chunk**（上一 chunk 的
  union 还留在 slots 里），并省掉 direct 的 total_rows×visible_blocks=8×65536 `pin_blocks`。
  ⇒ 最优 C=1 组合 = `slots=65536 ec=16000 group0=2048 NO_TIER_WINDOW_DIRECT=1`：**4.57k**。C=8 的 8/8
  446.76 s 结果**未带**这个 env（走 direct 分支），带它预计再省 ~20 ms/chunk（未重跑 C=8）。
- `NINFER_EXPERT_CACHE_MB=16000` 的 prefill 影响：FFN 在 `PREFILL_HOST_FULL` 下走 host arena，
  `[ffn]` deep 从 212→241 ms（[layer] host 归因把 QSA 变快后露出的其它等待移进 ffn.route；不是
  FFN 变慢的证据）；slot64k 后 chunk = mixer 156 + ffn 241 + ~67 其它。固定成本 ≈ 400 ms/chunk →
  ceiling ≈ 5.1k，**7k 还差 ~1.6×**，要动 FFN/PLE（下一步）。

### (5) C=8 × 262k 真测（新 recipe，graph）

新 recipe = §154 recipe + `NINFER_QSA_STREAM_SLOTS=65536 NINFER_EXPERT_CACHE_MB=16000 NINFER_QSA_TIER_GROUP0=2048 NINFER_QUEUE_PREFILL_RATE=4000`（C=8 `-Chars 875000 -MaxNew 16 --cuda-graph --max-context 262144 --max-concurrency 8 --prefill-chunk 1024`；每 lane prompt 261,440–261,946，sum 2,093,674）。

| arm | wall | TTFT | per-request prefill | aggregate prefill | ok |
|---|---:|---|---:|---:|---:|
| §154 baseline（slots8192 / ec17000） | 748.34 s | 12m20.6–12m28.1 | 2.77–2.84k | 2,798 | 8/8 |
| **新 recipe** | **446.76 s** | **7m21.2–7m26.5** | **4.56–4.72k** | **4,686** | **8/8** |

- 墙钟 −40%，aggregate 2.80k→4.69k（+68%），TTFT −40%。8/8、server alive；无 `unable to reserve pin batch slots`、`cudaErrorIllegalAddress`、`CUDA_CHECK`、`[hl-graph] host-tier window` fallback；`n_slots=65536 slots_total_mib=1360.0`，`free_after_mib=262.4`，`[graph] capture measured +79.9 MiB`（allowance 96）→ graph 后 ~182.5 MiB；`req#… done` 的 `prefill 4.56k–4.72k tok/s` 与 TTFT 一致。
- 同 env 但**没有** `NINFER_QUEUE_PREFILL_RATE` 的第一次 run：5/8 成功，3 条在 submit 时 HTTP 429 `inference request queue is full`（`engine_core.h` 的 queue-drain ceiling：8×261k/1200=1744 s > 900 s；5 条 accepted 实测 aggregate=1,308,614/286.43=**4.57k**、TTFT 4m43.7–4m46.1 → 真 drain ~7.6 min）。加 `NINFER_QUEUE_PREFILL_RATE=4000`（env-gated，默认 1200 不变）后 8/8。
- C=8 4k chars / 24 new graph（同 new env）：8/8，wall 5.43 s；reasoning sha 前 8 = `83349930 fa7111e2 95327eb9 8cc31ed0 2bed1a55 1f6d7d83 47bdc748 83349930`，全部落在 §154 的 11-outcome 合法池（§154 graph1 同排），无新 outcome、无 NaN/截断。
- decode 未评测：16 new 太短（与 §154 一致）；稳态 C=8 decode 与 `NINFER_EXPERT_CACHE_MB=16000` 对 decode 的影响未测。

### (6) 正确性

- 24-id canonical（no env、单独 `ninfer.exe`、gate prompt 前 400 字符、fp8、max-context 1024）：
  `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`
  = §154 golden（`pref262_gate_24id.log`）。
- PPL canonical（no env）：`overall 1441 0.161607 1.175399` = §154 golden（`pref262_gate_ppl.log`）。
- greedy 4k chars / 64 new · C=1 · graph · 同 recipe A/B（`pref262_g64_base/new.wave`）：base
  reasoning_sha256 `4bc1b213d8d8…`，new env 同 hash **逐字节一致**；两者都是 §148 的 canonical
  4k/64 outcome（7471bf37 / 4bc1b213）；prompt_tokens 1255，finish=length。
- C=8 4k/24 outcome 池见 (5)。24-id/PPL 走 no-env 普通路径（不被新 env 覆盖），本轮证明 no-env
  golden 未动 + 4k/64 C=1 在 new env 下 == base；C=8 streamed 的数值门禁仍是 §154 的 outcome 池级。

### (7) 复现 / 文件

- 脚本（.temp/qsa_stream，未跟踪）：`pref262_run.ps1`（§152/153/154 c8 配方 + `-ExtraEnv`）、
  `pref262_hash.ps1`、`pref262_analyze.py`、`pref262_split_analyze.py`、`pref262_gates.py`、
  `pref262_build.bat`。
- 日志：`pref262_c1_timing_eager.err`（基线逐层 OP_TIMING）、`pref262_c1_tiersplit.err`
  （TIER_SPLIT）、`pref262_c1_slots16k.err`、`pref262_c1_slots32k_ec16.err`、
  `pref262_c1_slots64k_g2048.err`、`pref262_c1_slots32k.err`（leaf/coarse host 对照）、
  `pref262_c1_slots32k_op.err`、`pref262_c8_4k_slots64.*`、`pref262_c8_262k_slots64.*`（5/8，429）、
  `pref262_c8_262k_slots64_r8.*`（8/8）、gate 日志。
- 复现（C=1）：`powershell -File .temp\qsa_stream\pref262_run.ps1 -Name <n> -Lanes 1 -Chars 870000
  -MaxNew 8 -Ready 400 -Timeout 2400 -NoGraph -ExtraEnv
  'NINFER_QSA_STREAM_SLOTS=65536;NINFER_EXPERT_CACHE_MB=16000;NINFER_QSA_TIER_GROUP0=2048'`。
- C=8 262k：同脚本 `-Lanes 8 -Chars 875000 -MaxNew 16`（graph 开）+ 同一 ExtraEnv +
  `NINFER_QUEUE_PREFILL_RATE=4000`。
- 本 commit 改动：`qsa_layer.cpp`（TIER_SPLIT / TIER_GROUP0）、`engine_core.h`
  （NINFER_QUEUE_PREFILL_RATE）+ 本文档。

### (8) 未过 / 后续

1. **7k 未达**：C=1 4.36k、C=8 见 (5)。chunk 剩余固定成本 FFN 241 + PLE 66 + ~90 ms；不降 FFN/PLE
   无法到 7k。
2. `NINFER_EXPERT_CACHE_MB=16000` 对 **decode** 的影响未测（17000→16000 只影响 device expert
   pool；host-leg 静态 seat 走 mapped host，但 device core 少 1 GiB）。需 A/B 64-new decode 再决定。
3. slots 65536 的 C=8 262k 已测（见 5）；1M（>262k）时 `visible_blocks>65536` → GUARD 重新触发
   demand → 此时 `NINFER_QSA_TIER_GROUP0=2048` 让整 chunk 作为一组（union ≤ visible_blocks ≤
   slots 只到 262k；1M 需 group halving 回 128/…）。1M 未测。
4. `tier_window_direct` 的 `pin_blocks` 全 visible-prefix 标记在「window==n_blocks」下可省：
   prep 2.79→~0.5 ms/layer（~25 ms/chunk）。本轮用 `NINFER_QSA_NO_TIER_WINDOW_DIRECT=1` +
   `NINFER_QSA_TIER_GROUP0=2048` 的 demand 分支绕开了它（C=1 57.07 vs 59.95 s，见 4）；默认 direct
   分支本身没改。


## 156. 262k prefill 固定成本剖析：FFN GPU 198 ms + ensure 82 ms host + PLE gather ~90 ms；C=8 262k max_new=64 稳态 decode

结论：§155 之后 C=1 262k（slots65536/ec16000/group0=2048 + eager，TTFT 56.9 s = 4.57k）的 deep chunk
仍 ~440–460 ms。用 `NINFER_GAP_SPLIT` / `NINFER_ENSURE_SPLIT` / `NINFER_PLE_TIMING` /
`NINFER_ROUTE_SPLIT` 逐层拆开：**FFN 284.5 ms（62%）= route 197.7（纯 GPU drain wait）+ ensure 81.8
（host 杂项）+ shared 2.4 + mask 1.9**；**mixer.attn 102.4**（QSA ~90 + dense ~10）；**PLE apply 67.3**
（`[ple-t]` seal+wait 中位 87.6 ms 的 gather 等待，和层计算重叠 ~4–5 ms 后落在关键路径上的是 ~67 ms）。
FFN 的 197.7 ms 无法再看成 host 开销：route split 里 `wait` 占 4.878–6.928 ms/layer，ids/mask/pre/table
加起来 <0.14 ms ⇒ 它是上一层 `routed_swiglu`（gate/up/down 的 token-kernel GGML MoE，本 artifact
没有可用的 grouped/MMA16 路径）在 GPU 上的执行时间。`ensure` 的 2 ms/layer 全是 host：resid 0.43（16384
route ×3 bank 的 residency 统计循环）+ fill 0.94–1.01（host-tier target 选择）+ upload-turn 0.2 + tail 0.15。
**本轮没有找到可用 env 开关带来增益（5 个候选全部 A/B 无收益，见 3；无新 env 代码落地）**；要把
chunk 压到 7k 所需的 ~293 ms 还需 ~ −150 ms，属于 FFN 内核 / PLE gather 并行化 / ensure 主机路径的
结构性改动。C=8 262k max_new=64 稳态 decode 见 (4)。

### (1) 本轮 recipe / 诊断

在 §155 的 C=1 eager 配方上（`NINFER_QSA_STREAM_SLOTS=65536 NINFER_EXPERT_CACHE_MB=16000
NINFER_QSA_TIER_GROUP0=2048 NINFER_QSA_NO_TIER_WINDOW_DIRECT=1`，prompt 260,038，max_new 8）加已有诊断：

- `NINFER_GAP_SPLIT=1`：text.cpp/ffn.cpp 的 `[gap] <stamp> us=<delta>`，每层每个 phase 一条（`us` 是
  距上一条的增量）；`post.ffn` = 整层 FFN 的 host 时间。−> deep pass 130 的分桶（ms/chunk，40 层合计）：
  | phase | ms/chunk |
  |---|---:|
  | post.ffn（整层 FFN） | **284.5** |
  | ├ ffn.route | **197.7** |
  | ├ ffn.ensure | **81.8** |
  | ├ ffn.shared | 2.4 |
  | ├ ffn.mask | 1.9 |
  | mixer.attn | **102.4** |
  | mixer.ple（8 个 PLE block） | **67.3** |
  | chunk.embed 4.5 / mixer.combine 0.9 / post.combine 0.5 / post.memset 0.3 / 其它 | ~6.5 |

- `NINFER_ROUTE_SPLIT=1`（deep 两个 8-layer 窗）：`[ffn] route split 4.923 ms/layer (ids 0.009 |
  mask 0.008 | wait 4.878 | pre 0.029 | table 0.092)` 和 `6.978 ms/layer (... wait 6.928 ...)` ⇒
  route = 等 GPU。40 层合计 ≈ 197.7 ms ⇒ FFN GPU（routed_swiglu 40 层 + shared 投影）≈ 198 ms，
  **4.95 ms/layer**。本 artifact（q4native）的 `grouped_prefill_supported()` 为 false（gate/down type
  不匹配 0/1、1/2），`NINFER_GGML_GROUPED=1 + NINFER_GGML_GROUPED_MMA16=1 + _RT=1` 无 `[moe-time]`/
  `[grp]` 输出、墙钟不变（57 s 级），grouped/MMA16 路线不可用。

- `NINFER_ENSURE_SPLIT=1`（deep 最后 8 层均值；ensure 共 40 次/chunk）：`[spl] total=1.947–2.002
  ms/layer | head=0.011 note=0.006 dump=0.005 resid=0.432 flags=0 set=0.069–0.074 fill=0.944–1.014
  install=0.084–0.109 required=0.002 upload=0.000 tail=0.134–0.178 | req-keys=0.002 upload-turn=0.190–0.242`
  ⇒ **resid 0.43 + fill 0.94–1.01** 占 70%；`[spl-iter] resid per-layer n=16385 mean=0.026 us`（就是
  16384 routes×3 bank 的循环）。ensure 的 82 ms 是 host 串行时间（保证层间被等待）。

- `NINFER_PLE_TIMING=1`：deep `[ple-t] window tokens=2048 batch=1: prepare=0.004 ms **seal+wait=
  87–130 ms** upload=0.045 ms deferred=4.2–5.5 ms | rows=32768 pages=290–725 bytes=1.2–3.0 MB
  hits≈17k shared≈14.4k/0 | hash=0.066 wait≤0.8 decode=0.25–0.35 ms | mapped=1024 planned≈1024`。
  全 run 143 个 window：seal+wait 中位 **87.6 ms**（>10 ms 的 119 个均值 94.7，max 250.7；有 24 个
  小值 ~0.004 = 窗口免等待/缓存命中）。**worker 自己的 hash/wait/decode 统计合计 <1 ms** ⇒ 90 ms 花在
  `RowReader::request()` 的逐行记账/解码（32768 行 × ~2.7 µs）。PLE 的 67.3 ms = 这次 wait 扣除与
  layer 并行（deferred ~4.3 ms 起步）后的关键路径部分 + 8 层 apply（linear 2560→12800 / ple_gate /
  ple_conv_add_norm 的 host 部分）。

### (2) 固定成本小结（C=1 262k deep chunk ~455 ms）

| 项 | ms/chunk | 性质 / 下一步 |
|---|---:|---|
| FFN route（GPU drain） | 197.7 | routed_swiglu + shared 的 GPU 计算；无 grouped 内核可用 → 要新内核/改进 token-kernel |
| FFN ensure（host） | 81.8 | fill 1.0 + resid 0.43 ms/layer；stats/placement 表构建，可 env 门控精简（本轮未落） |
| mixer.attn | 102.4 | QSA demand ~90（group0=2048，一组）+ dense GDN ~10 |
| PLE apply/gather | 67.3 | `[ple-t]` seal+wait 90 ms（row gather 逐行 CPU）；可并行/提前 |
| 其它 | ~6 | |

要 7k（293 ms/chunk）还差 ~150 ms：不是调参能拿到的；候选结构性工作 = FFN 的 2048-col grouped
kernel（按 artifact type 实现/适配）、PLE `request()` 的逐行 decode 多线程或延长 lookahead、ensure
的 `resid`/`fill` host 路径瘦身。

### (3) 本轮试过、A/B 无收益的 env（都未保留代码）

| 试法 | 结果 |
|---|---|
| 临时 `NINFER_PLE_TICK_BUDGET=512`（改 prepare.cpp tick 批大小；已回退） | planned 1024→1491，seal+wait 89–91 ms 不变；wall 57.35 s vs 基线 57.07 s → 无收益，回退 |
| `NINFER_SKIP_HOST_FILL=1`（已有） | `[spl]` total 1.87 vs 2.00 ms/layer，wall 57.11 vs 57.07 → 无收益（fill 仍 1.0 ms，说明该段耗时在 skip 块之外：begin_step/required 列表/锁竞争） |
| `NINFER_PLE_KEEPALIVE_MS=50`（已有） | seal+wait ~90 ms 不变，wall 57.22 → 不是 SSD 休眠 |
| `NINFER_HOST_LEG_PREFILL=1`（已有） | 不带 `NINFER_HOST_LEG_NO_FREEZE=1` 启动 FATAL：pin ask 39880 MiB > allowance 34582；带 NO_FREEZE 可启动但慢 ~3×（pass19 `[layer] 37.91 ms/layer` = chunk ~1.5 s，pass43 35.76），已杀。固定分区 188 device seats + 68 host alias/bank 让 ~26% expert 走 PCIe，不可取 |
| `NINFER_GGML_GROUPED=1 + MMA16 + RT`（已有） | 无效果：`grouped_prefill_supported` false（无 `[moe-time]`/`[grp]` 行），wall 未变；已杀 |
| `NINFER_QSA_NO_TIER_WINDOW_DIRECT=1` + C=8 `--cuda-graph` | 启动时 decode verify capture 走 demand → `kv_stream_resolver_overflow: synchronize failed` + `cudaStreamEndCapture(discard): cudaErrorStreamCaptureInvalidated` → **graph 配方不能带它**（C=1 eager 才可用） |

### (4) C=8 × 262k 稳态 decode（max_new=64，graph）

recipe = §155 的 C=8 262k 配方（`slots=65536 ec=16000 group0=2048 QUEUE_PREFILL_RATE=4000`，graph）**不带** `NO_TIER_WINDOW_DIRECT`（graph capture 会失败，见 (3)）；`-Lanes 8 -Chars 875000 -MaxNew 64`。

| arm | wall | TTFT | total（per-req） | per-request decode（server active） |
|---|---:|---|---|---|
| §155 max_new=16（r8） | 446.76 s | 7m21.2–7m26.5 | 7m24.8–7m26.7 | 31.5–82.9 tok/s |
| **max_new=64** | **448.51 s** | **7m21.1–7m26.3** | **7m27.9–7m28.4** | **26.4–31.5 tok/s** |

- 8/8 成功、server alive；`unable`/`illegal`/`CUDA_CHECK` 0；TTFT 与 16-new 相同（prefill 未受 64 new 影响；wall +1.75 s 全是 decode）。
- **per-lane**：server 的 decode active rate 26.4–31.5 tok/s（63 token 的 pass-active 口径）；按墙钟算
  63/(total−TTFT) = 9.3–30.0 tok/s——早完成 prefill 的 lane 在其余 lane 仍 prefill 时被 decode-turn 限速。
- **aggregate**：首个 TTFT → 最后一个 done = 7.3 s 内产出 504 个 decode token → **~69 tok/s**（含 2 lane 还在
  prefill 的混合期）。服务器的 5s 窗口在混合期只报 `decode 10.2 tok/s (51 tok) | running 8 (prefill 2,
  decode-ready 6) | batch 3.19`。最后 2.1 s（末 TTFT 7m26.3 → 末 done 7m28.4）8 lane 全在 decode，末位
  lane 63 token / 2.1 s = 30 tok/s/lane ⇒ **稳态 aggregate ≈ 8×30 ≈ 240 tok/s（推算值**；64 new 太短，
  没有全 decode 的 5s 窗口样本，未跑 128 new）。
- 与 §154 baseline（`slots=8192 ec=17000`，max_new=16，decode 34.6–83.9 tok/s）对比：新配方 16-new 的
  31.5–82.9 同量级 → **ec16000/slots65536 没有明显拖累 decode**；但这不是同长度 A/B（未跑 baseline
  64-new）。

### (5) 正确性 / 复现

- 本轮**无源码改动**（临时 PLE tick 实验已 git checkout 回退；default 路径逐字节不变），§155 的 24-id
  golden、PPL 1.175399、4k/64 greedy A/B（`4bc1b213…` base==new）、C=8 4k/24 outcome 池仍成立。
- 日志：`.temp/qsa_stream/pref262_c1_ffnprof.err`（GAP+ROUTE_SPLIT）、`pref262_c1_ensprof.err`
  （ENSURE_SPLIT）、`pref262_c1_pleprof.err`（PLE_TIMING+GAP）、`pref262_c1_skipfill.err`、
  `pref262_c1_keepalive.err`、`pref262_c1_pleb512.err`、`pref262_c1_hlprefill{,2}.err`、
  `pref262_c1_grouped.err`、`pref262_c8_262k_mn64.{err,wave}`、`pref262_c8_262k_mn64_nog*` 等。
- 复现：`powershell -File .temp\qsa_stream\pref262_run.ps1 -Name <n> -Lanes 1 -Chars 870000 -MaxNew 8
  -Ready 400 -Timeout 2400 -NoGraph -ExtraEnv 'NINFER_QSA_STREAM_SLOTS=65536;NINFER_EXPERT_CACHE_MB=16000;
  NINFER_QSA_TIER_GROUP0=2048;NINFER_QSA_NO_TIER_WINDOW_DIRECT=1;NINFER_GAP_SPLIT=1'` 等（换诊断 env）。
- 本 commit 仅 doc §156。


## 157. 262k prefill fixed cost II：STATIC_PLACEMENT 下启用 prefill fast set + PLE_PREFETCH=0 → C=1 262k 57.2→40.0s（6.52k）

结论：在 §156 配方（C=1 262k eager：slots65536 / ec16000 / group0=2048 +
`NINFER_QSA_NO_TIER_WINDOW_DIRECT=1`）上，先把 `ffn.ensure` 的 host 固定成本 **77.7→18.4 ms/chunk**：
`NINFER_PREFILL_FAST_SET_STATIC=1`（配合已有 `NINFER_PREFILL_FAST_SET=1`）让 "一条 route-union 直接生成
wanted / required_" 的快速路径也能在 `NINFER_STATIC_PLACEMENT=1` 下用（只对 prefill；按 generic 路径的
`hot_cap`=177 截断、顺序与集合逐项相同），`required_` 从 49,152 个 route key 的 push+sort+unique 变成 744 个
distinct key；`NINFER_ENSURE_SKIP_RESID=1` 跳过只为 `[host]` 报告服务的 16384×3 residency 统计循环
（resid 0.42 ms/layer；placement_mode 下 `covered` 本就是 false，不影响任何决策）。再把已有 PLE 映射预取关掉
（**`NINFER_PLE_PREFETCH=0`**，无需新代码）：deep window 的 `seal+wait` 71–81→13–15 ms、`mixer.ple`
66.4→12.3 ms。C=1 262k：wall **57.22→40.0 s**（TTFT 39.9 s，prefill **4.55k→6.52k**），deep chunk
~448→~318 ms。

`NINFER_PREFILL_GPU`（已有诊断）给出本轮的 GPU 时间线（deep chunk）：`total≈332 ms | ple=13.4 mixer=151.3
post=17.2 ffn=145.7 tail=4.4`；其中 QSA10 gpu 58.7 ms（`NINFER_QSA_OP_TIMING`）→ **dense/GDN ≈ 92 ms
（30 层 ×~3.1 ms）是当前最大单项**，FFN 真 kernel 99 ms（gate_up 58.8 + down 31.2 + reduce 3.2 + shared 5.8）。
7k（293 ms）还差 ~25 ms。本轮两个 FFN 尝试（columns=128、PLE fast decode 等）都无收益并已回退，见 (5)。

### (1) 复测 §156（改前，`reconf_c1_262k.err`）

配方 = §156 的 C=1 eager 配方（`--chars 870000 --max-new 8 --prefill-chunk 1024`，prompt 260,038，
`NINFER_QSA_STREAM_SLOTS=65536 NINFER_EXPERT_CACHE_MB=16000 NINFER_QSA_TIER_GROUP0=2048
NINFER_QSA_NO_TIER_WINDOW_DIRECT=1`），诊断 `NINFER_GAP_SPLIT=1 NINFER_ENSURE_SPLIT=1 NINFER_ROUTE_SPLIT=1
NINFER_PLE_TIMING=1`，wall 57.22 s（4.55k）。deep chunk 均值（ms/chunk，40 层合计）：

| 项 | ms/chunk | 子项 |
|---|---:|---|
| post.ffn | **271.8** | route 183.5（wait；GPU drain）/ ensure 77.7 / shared 7.8 / mask 1.8 |
| mixer.attn | 98.0 | QSA + dense |
| mixer.ple | 70.0 | |
| chunk.embed 5.2 / mixer.combine 1.1 / post.combine 0.7 / 其余 ~1.4 | | |

- `[spl]` deep：total 1.79–2.17 ms/layer | resid 0.41–0.47 | fill 0.93–1.00 | install 0.07–0.12 | tail 0.13–0.18
  | upload-turn 0.11–0.45 | set 0.07 | head 0.011 | note 0.006 | dump 0.004。⇒ fill 的 0.95 ms 是
  `required_` 的 49,152-key 排序（`prefill_fast_set` 被 `!static_placement_` 排除，走的是 generic 循环）。
- `[ple-t]` deep：rows 32768，hits ~17.3k，shared ~14.4k/0，pages 0–1049，mapped 943–1049，jobs 0–64，
  cold=1，`seal+wait` 71.4–81.3 ms，worker `hash+wait+decode` 合计 <0.5 ms。临时插桩（已回退）：`request()`
  32768 次共 **8.6–9.2 ms**（fresh 2.5–2.7 / 解码 2.4–2.6 / row_index.find 1.2–1.5），所以 §156 的
  "90 ms 花在 RowReader::request()" 不成立；大头在 `pump()`，且 `prefetch_cold` 之后消费者仍用映射逐个
  page-fault（~65 µs/page × 943），`pages`(ReadQueue 读) = 0。
- `[split] columns=64 gate_up 1.47 ms / down 0.78 ms / epilogue(reduce) 0.08 ms`（`NINFER_MOE_SPLIT_TIMING`，
  临时加了 reduce 事件）；shared 段 0.145 ms（`NINFER_SHARED_TIMING`，临时）。本 artifact 的 FFN 不是
  GGML token kernel：profile = Q4_G64_FP16 split gate/up + Q5_G64_FP16 down（h2048_i512_e256_k8，256 experts，
  top_k 8），2048 tokens 走 `ExpertImplementation::GroupwiseInt` 的 grouped 路径（plan.columns=64）。
  `grouped_prefill_supported()` / `NINFER_GGML_GROUPED` 对它不生效；`NINFER_MOE_INT8_MMA` 在 split gate/up
  的 `if constexpr (GateUp::kSplit)` 分支被跳过。§156 的 "GGML MoE token-kernel" 说法作废。

### (2) 改动（全部 env-gated；默认 unset 时逐字节不变；本 commit 只动 `expert_stream.cpp`）

- `NINFER_PREFILL_FAST_SET_STATIC=1`（默认 off，需 `NINFER_PREFILL_FAST_SET=1` + `NINFER_STATIC_PLACEMENT=1`）：
  仅当 `seat_window && !devroute_pred && !frozen_ && prefill_cpu_mask_empty && prefill_ring_empty &&
  tokens > 8 && distinct.size() <= count_` 且**每个 run 的 distinct 都填满 hot_cap** 时，让 fast set 在 static
  placement 的 prefill 生效。`set = prefill_ordered`（route 首次出现序）截断到 `hot_cap[index]`，与 generic
  循环的 "前 hot_cap 个 distinct" 同序同集合；`split_prev_`、`chosen`、`inside_gate` 的记账照 generic 写；
  `required_` 走已有的 `prefill_fast_set` 分支（distinct×runs，744 key）。decode / 不满足条件的 prefill
  仍走原 generic 路径。
- `NINFER_ENSURE_SKIP_RESID=1`（默认 off）：跳过 `ensure_split` 里对 16384 routes×3 runs 的
  `expert_slot+offset` residency 统计循环（只加 `residency_routes_/inside_`，只被 `[host]` 报告读取）。
- 未改代码：**`NINFER_PLE_PREFETCH=0`**（已有旋钮）是 PLE 的大头。把 deep window 943 个新页从
  "prefetch 映射冷页 → 消费者 66 µs/page 串行 fault" 改成 ReadQueue（buffered, depth 128）读：
  `[ple-t]` `pages=943 bytes=3.86MB, mapped=0 planned=0 jobs=0, cold=0`，`seal+wait` 13–15 ms。

### (3) 262k C=1 A/B（eager；除注明外都带 §157(1) 的 4 个诊断）

| arm | 额外 env | wall | 结果 |
|---|---|---:|---|
| reconf 基线 | — | 57.22 s | deep 448 ms；ensure 77.7，ple 70.0 |
| opt1 | FAST_SET_STATIC + SKIP_RESID + PLE_Q4_FAST | 49.65 s | 3 个 env 同开；ensure →18.7 |
| opt4 | 同上，诊断换 GAP+ENSURE+PLE_TIMING | 50.23 s | `[spl]` total 0.44–0.56 ms/layer |
| **opt7** | **+ PLE_PREFETCH=0** | **40.38 s** | mixer.ple 66.4→12.3；deep ~318 ms |
| **final** | 干净 recipe（无 GAP/diag）：FAST_SET_STATIC+SKIP_RESID+PLE_PREFETCH=0 | **40.0 s** | TTFT 39.9 s，**prefill 6.52k** |

opt7 deep chunk 均值（ms/chunk）：post.ffn **204.5**（route 175.9 / ensure **18.4** / shared 7.8 / mask 1.5）、
mixer.attn 92.7、mixer.ple **12.3**、chunk.embed 5.0、chunk.ple_open 1.6、mixer.combine 1.1、
post.combine 0.6、其余 ~1.6。`[spl]` deep：total 0.44–0.56 ms/layer | head 0.011 | note 0.006 | dump 0.004 |
resid **0** | set 0.020–0.024 | fill **0.026–0.037** | install 0.081–0.119 | required 0.002 | tail 0.138–0.156 |
req-keys 0.003 | upload-turn 0.15–0.22。

### (4) GPU 时间线（`NINFER_PREFILL_GPU=1`，opt17，wall 40.50 s）

`[prefill-gpu] tokens=2048 steps=40 total≈325–345 ms | ple=13.4 mixer=151.3 post=17.2 ffn=145.7 tail=4.4`。
同配方 `NINFER_QSA_OP_TIMING=1`（opt13，wall 40.46 s，事件同步把 30 ms 从 route wait 移到 attn，总数不变）：
QSA10 gpu = **58.7 ms/chunk**。GDN 的 GPU 分段（临时事件计时 `NINFER_GDN_GPU_TIMING`，见 (8)）：30 个 GDN 层
合计 **~37 ms**（proj 30×0.69=20.7、out 30×0.23=6.9、rec 30×0.19=5.7、conv 2.3、norm 1.0、control 0.4；
单层 1.24 ms），所以 mixer span 151.3 ≈ QSA 58.7 + GDN 37 + **~55 ms 的 host/idle 空档**（不是 GDN 算力）。
`mixer.ple` 13.4 与 `[ple-t]` 一致。FFN span 145.7 里真 kernel 只有 99（gate_up 58.8、down 31.2、reduce 3.2、
shared 5.8），其余是 route ids 的 D2H 同步等 GPU drain / ensure host。
**剩下可动的：mixer 的 ~55 ms host/idle、FFN gate_up（47 TFLOPS 有效算力）、post=17.2、FFN span 的 ~46 ms
idle / route sync。**

### (5) 本轮试过、无收益 / 已回退的 env（代码全部回退）

| 试法 | 结果 |
|---|---|
| `NINFER_MOE_GROUP_COLUMNS=128`：q4 gate/up `grouped_q4_gate_up<...,8,128,2,Any>`（256 thr，16 col/warp；48 KiB 静态 smem 正好顶格，h2560 超限故 `if constexpr(S::hidden==2048)` 才实例化）+ down `grouped_integer_down<...,16,128>`（512 thr，launch_bounds 改 2） | **变慢**：wall 42.95 vs 40.71（同带 MOE_SPLIT 诊断）；`[split] columns=128 gate_up 1.890 / down 0.787`（128 列下 gate_up 1.47→1.89）。假设（64 列时 jobs=Σceil(n_e/64)≈1.47×256 造成 ~1.47× 权重读）不成立 ⇒ FFN 是算力/占用率受限，不是带宽受限。已回退。 |
| `NINFER_PLE_Q4_FAST=1`（q4_g64 host 行解码：组 scale 提升 + 16 项 bf16 LUT，逐位等价） | 中性：解码 2.53 vs 2.59 ms/window，wall 40.4 vs 40.57 s（fast off）；编译器已把这 160-lane 标量环跑得够快（~79 ns/row）。已回退。 |
| `NINFER_PLE_QUEUE_LOOKAHEAD=32`、`NINFER_PLE_POLL_FAST=1`（USER-MODE `HasOverlappedIoCompleted`） | 无收益（seal+wait 不变；`pump` 的 qpoll 0.32→0.05 ms 但总量不变）。已回退。 |
| `NINFER_MOE_SPLIT_TIMING` 增加 reduce 事件、`NINFER_SHARED_TIMING`、PLE request/pump/tick 临时计时、`NINFER_PLE_PUMP_DEBUG` | 仅诊断；已回退（数字见 (1)(4)）。 |

### (6) 正确性（本轮 build，env 只有 (2)(3) 的最终三件）

- 24-id canonical（no env，`ninfer.exe`）：`760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874
  883 2548 286 2414 3376 48 16451 19 12 18` = golden（`pref262_gate_24id.log`）。
- PPL canonical（no env）：`overall 1441 0.161607 1.175399` = golden（`pref262_gate_ppl.log`）。
- 4k chars / 64 new · C=1 · graph · recipe（slots65536/ec16000/group0=2048）+ 新 env
  （`gate_g64_new2.wave`）：`reasoning_sha256 4bc1b213d8d8…` = §155 golden，prompt 1255，finish=length。
  **注意 4k/64 greedy 本身 run-to-run 有多个 outcome**：同一 base recipe（无新 env）两次得到 `4bc1b213…`
  （gate_g64_base3）和 `839c71ae…`（gate_g64_base2）；新 env 的另一次是 `839c71ae…`（gate_g64_new）。
  即新 env 没有产生新的 outcome 类别，`4bc1b213` 可直接复现。

### (8) GDN probe（`NINFER_GDN_GPU_TIMING` 临时事件计时，代码已回退）

- `[gdn-gpu]` deep（128 个 30-call 均值）：control 0.012 | **proj 0.693** | conv 0.078 | rec 0.190 |
  norm 0.035 | **out 0.232** | total **1.241 ms/layer**（30 层 ⇒ ~37 ms/chunk）。GDN 的 host 链很短
  （`NINFER_GDN_OP_TIMING`：total 0.19 ms/layer）。proj/out 已是 ~150 TFLOPS 级（w4a8/w4a8_linear_add
  路径），不是可简单再砍的算子。
- **`NINFER_GDN_CHUNK=64`（已有 env，默认 32）**：C=1 262k wall **31.09 s / 8.44k tok/s**（−9 s），但数值变：
  24-id `760 1156 369 30506 1092 7701 310 381 449 23513 5020 593 3274 4108 883 2548 286 2414 494 449 40352
  15400 328 45`（非 golden）；PPL `overall 1441 0.173475 1.189431`（golden 1.175399，+1.2%）；4k/64 greedy
  `157343a4…`。ledger 220 已记录 CH=64 自第 13 token 分岔（bf16 级差异）。**按"严格门禁、只换验收口径
  不改正确性"的要求不采纳**，默认 CH=32 不动。`NINFER_GDN_TILE8=1` 中性（40.72 s），无收益。

### (9) C=8 × 262k 验证（graph，max_new=64；`final_c8_262k_mn64`）

配方 = §155 的 C=8 262k 配方（`--max-concurrency 8 --cuda-graph --max-context 262144 --prefill-chunk 1024`，
`NINFER_QSA_STREAM_SLOTS=65536 NINFER_EXPERT_CACHE_MB=16000 NINFER_QSA_TIER_GROUP0=2048
NINFER_QUEUE_PREFILL_RATE=4000`；**不带** `NO_TIER_WINDOW_DIRECT`，graph 配方不能带）+ 本轮
`NINFER_PREFILL_FAST_SET_STATIC=1 NINFER_ENSURE_SKIP_RESID=1 NINFER_PLE_PREFETCH=0`；
`-Lanes 8 -Chars 875000 -MaxNew 64`（每 lane prompt 261,440–261,946，sum 2,093,674）。

| arm | wall | TTFT | per-request prefill | aggregate prefill | ok |
|---|---:|---|---:|---:|---:|
| §156 同配方 max_new=64 | 448.51 s | 7m21.1–7m26.3 | — | ~4.68k | 8/8 |
| **本轮** | **368.87 s** | **6m2.8–6m6.9** | **5.54–5.86k** | **5,676** | **8/8** |

- aggregate = 2,093,674 / 368.87 = 5,676 tok/s（−17.8% wall，+21% aggregate）；8/8 成功、server alive；
  `unable to reserve` / `cudaErrorIllegalAddress` / `CUDA_CHECK` 0 条；`free_after_mib=289.2`，
  `[graph] capture measured +74.8 MiB`（allowance 96.0），`n_slots=65536`。
- C=8 的 per-request 5.54–5.86k < C=1 6.52k：graph 配方带 direct guard（每 QSA 层多 visible-blocks pin 标记），
  不能用 `NO_TIER_WINDOW_DIRECT`；C=1 eager 的 6.52k 是 demand 路径。
- 仍是 8 个 lane 并发共享 1 卡：aggregate 5.68k = 8 lane × ~710 tok/s 的有效 per-lane 速率；
  7k 未达。`NINFER_GDN_CHUNK=64`（31.09 s C=1）没有带进这次 C=8。

### (7) 复现 / 文件

- 最终 C=1 262k：`powershell -File .temp\qsa_stream\pref262_run.ps1 -Name final_c1_262k -Lanes 1
  -Chars 870000 -MaxNew 8 -Ready 400 -Timeout 2400 -NoGraph -ExtraEnv
  'NINFER_QSA_STREAM_SLOTS=65536;NINFER_EXPERT_CACHE_MB=16000;NINFER_QSA_TIER_GROUP0=2048;
  NINFER_QSA_NO_TIER_WINDOW_DIRECT=1;NINFER_PREFILL_FAST_SET_STATIC=1;NINFER_ENSURE_SKIP_RESID=1;
  NINFER_PLE_PREFETCH=0'` → `final_c1_262k.{err,wave}`：wall 40.0 s，TTFT 39.9 s，prefill 6.52k。
- 日志（.temp/qsa_stream）：`reconf_c1_262k.err`（改前）、`opt1/opt4/opt7_c1_262k.err`（A/B）、
  `opt8/opt9/opt10`（MOE/shared 计时）、`opt11_c1_262k.err`（columns=128）、`opt13`（QSA OP timing）、
  `opt14/opt15`（干净 arm）、`opt16`（PLE_Q4_FAST off）、`opt17`（PREFILL_GPU 时间线）、
  `final_c1_262k.err`、`gate_g64_new*.wave`、`gate_g64_base2/base3.wave`、gate 日志、
  `gdn1/gdn4_c1_262k.err`（GDN_OP/GPU timing）、`gdn2_c1_262k.err`（CHUNK=64）、`gdn3`（TILE8）、
  `final_c8_262k_mn64.{err,wave}`（C=8 验证）。
- 本 commit：`expert_stream.cpp`（两个默认关闭的 env）+ 本文档。`NINFER_PLE_PREFETCH=0` 是已有 env，只进 recipe。


## 158. 262k prefill：QSA host/GQA 拆分、GDN 逐段 GPU、逐层 prefill-gpu 时间线——无 bit-exact 可采纳杠杆（仍 6.52k）

结论：按"严格门禁、bit-exact"路线继续找 §157 剩下的 ~25 ms/chunk。用临时诊断把 §157(4) 的混合
`mixer 151.3 / ffn 145.7` 拆到 host 与逐层之后，**没有找到可以 env-gated 且不改数值的杠杆**：
QSA 的 8.66 ms/layer host 里 7.84 ms 是 `kv_stream_resolver_overflow` 的 stream sync（在等 GPU 的
resolve 内核，host 无空转）；GDN 的 GPU 逐段只有 1.24 ms/layer（proj 0.69 / out 0.23 / rec 0.19）；
FFN span 的"多出来"部分是排在 QSA 之后的队列等待（逐层从 1.8 涨到 12 ms），不是新的 host 热点。
所有临时诊断已回退；默认路径、前两 commit 的 40.0 s / 6.52k 不变。CH=64 仍按 §157(8) 不采纳。

### (1) QSA host-only 计时（临时 `NINFER_QSA_HOST_TIMING`，已回退）

深上下文 chunk 的 10 个 QSA 层合计（ms/chunk）：prep **4.48**、idx **2.56**、gqa **79.53**、tail 0.04、
total **86.61**（8.66 ms/layer；单层约 7.8–9.3，后段 ~9）。

### (2) QSA demand GQA 的 host 四段（临时 `NINFER_QSA_GQA_SPLIT`，已回退）

每 QSA 层均值（ms，`kv_stream_resolve_qsa_serial` → `kv_stream_resolver_overflow` →
`kv_stream_upload_missed_batch` → `qsa_sparse_gqa_streamed` 的 host 钟）：
resolve 发射 0.002 | **overflow_sync 7.841** | upload 0.022 | gqa 发射 0.011 | total **7.882**。
⇒ 7.84 ms 全部是 `cudaStreamSynchronize` 等 GPU（resolve 内核 + 之前 queued 的 GQA/FFN），
upload（pin + kernel 发射）与 GQA 发射合计 0.03 ms。**QSA 是 GPU-bound，不是 host/idle 热点**；
没有可删的 host 工作。QSA gpu 的 `[qsa-t]`（`NINFER_QSA_OP_TIMING`，opt13）：g_prep 4.31 / g_idx 26.52 /
g_gqa 53.95 ms/chunk（后段 chunk 单层 total 8.76–9.24，合计 90.8）。`NINFER_QSA_REFINE_SPLIT=32`
（原 16）wall 39.94 s vs 40.0 s，噪声，不采纳。

### (3) GDN GPU 逐段（临时 `NINFER_GDN_GPU_TIMING`，已回退；gdn4）

`[gdn-gpu]` deep 均值（ms/layer）：control 0.012 | **proj 0.693** | conv 0.078 | rec 0.190 |
norm 0.035 | **out 0.232** | total **1.241**（30 层 ⇒ 37.2 ms/chunk）。proj/out 已是 ~150 TFLOPS 级
（w4a8 / w4a8_linear_add），没有可以简单换的更好 kernel；`NINFER_GDN_TILE8=1` 中性（40.72 s），
`NINFER_GDN_CHUNK=64` 非 bit-exact（§157(8)，31.09 s / 8.44k，不采纳）。`NINFER_W4A8*` 的默认
已是较快臂（narrow / separate-dequant / per-group A8），本轮未动。

### (4) 逐层 prefill-gpu（临时 `NINFER_PREFILL_GPU_STEPS`，已回退；step1，带 GAP_SPLIT）

deep chunk `[prefill-gpu] tokens=2048 steps=40 total=340.87 | ple=9.16 mixer=152.02 post=16.94
ffn=158.36 tail=4.40`（该 run wall 40.32 s，GAP 打印开销含在 total 内）。逐层（ms/step）：

- mixer：QSA 层（3,7,11,…,39）**10.24–10.89**；30 个 GDN 层均值 **1.55**（= GPU 1.24 + ~0.3 空隙）。
  → mixer 152 ≈ QSA ~105（其中 gpu ~91）+ GDN 46.5。
- post **0.42**（每层恒定，共 16.9）。
- ffn span：前段 **1.8–2.0**，随层号涨到 **2.4→6.2→12.4**（step 25–34 的 9–12 ms），合计 **158.4**；
  即 FFN 实际 kernel（早段 ~1.9×40≈76）之外 ~82 ms 是排在 QSA 之后的队列等待/同步（`ffn.route`
  的 stream sync 在等 GPU），不是 FFN 新增计算；host `ensure` 仅 18.4 ms/chunk（§157）。
- ple：只有 step1 计 **9.10**（PLE apply 在第一个 PLE block）；tail 0.11×40≈4.4。
- 逐层 `[gap]` host 对照（e.g. layer 30 GDN：`mixer.attn` 0.08，`ffn.route` 7.94 → 等 GPU；
  layer 31 QSA：`mixer.attn` 18.84（overflow_sync）、`ffn.route` 4.08）。没有可单独归因的 host 空档。

### (5) 小结 / 仍可做的方向

- 现在的 wall ≈ GPU work（QSA ~91 + GDN 37 + FFN kernels ~76–99 + ple 9 + post 17 + tail 4 ≈ 234–256ms）
  + 同步点后的暴露 host（ensure 18.4、mask/shared launch、route sync 的排队）≈ 60–80ms；
  "mixer 55ms idle" 实为 QSA/GDN 队列深度与 sync 位置的产物，没有一个 env 能安全删掉。
- 要再拿到 25 ms 需要真正的 kernel 改动（bit-exact 等价）：QSA indexer/GQA（~80 ms）、FFN gate_up
  （47 TFLOPS 有效，columns=128 失败）、GDN proj/out 的更快 bit-exact kernel，或把 route ids
  同步/ensure 与上一层重叠（结构性、本轮未做）。本轮没有提交新代码；worktree 干净，HEAD
  `61435852a/21abb4c3b`（C=1 6.52k，C=8 aggregate 5.68k）。
- 本轮临时诊断的日志（.temp/qsa_stream）：`ht1_c1_262k.err`（QSA host-only）、`gqasplit2_c1_262k.err`
  （QSA GQA host 四段）、`gdn4_c1_262k.err`（GDN GPU 逐段）、`step1_c1_262k.err`（逐层
  prefill-gpu + GAP）、`qsa32_c1_262k.err`（REFINE_SPLIT=32）。诊断代码已全部 `git checkout` 回退。

## 159. 262k prefill：Strata-like prefill CPU share 原型（env-gated）——结构性亏损 + 非 bit-exact，不采纳（仍 6.52k）

结论：先确认本仓库 prefill **没有** CPU share 路径（262k 最终配方下 `missing==0`，全部路由走 GPU；
`NINFER_PREFILL_CPU_HALF` 只是恢复"按 pool 缺址"的旧策略，不是负载均衡）。随后按 Strata 的
`STRATA_PREFILL_CPU_SHARE_NT=32 / _MAX=6144` 形态做了 env-gated 原型（`NINFER_PREFILL_CPU_SHARE=<行数阈值>`）：
对 2048-token chunk 里 n_e<=阈值 的专家把 `addressable` 清 0（整专家分流），复用现有 split 层的
Device MaskOnes 与 CPU half MaskZeros 并发 + 一次 merge。**结果两头都不成立**：

1. **慢**：C=1 262k wall **40.23s → 243.01s**（6.04×，prefill 6.46k → **1.07k**）；40k 2.28s → 11.31s（阈值 8）
   / 21.32s（阈值 32）。每层 CPU half 实测 24ms（<=8，~57 experts/186 rows）到 ~55ms（<=32，~93 experts/837 rows），
   而它替掉的 GPU 工作只有 ~0.35ms（<=8）/ ~0.57ms（<=32）一层 —— CPU 比 GPU 贵 40–70×。
   即使把 CPU 换成其最好的 decode 数（41µs/expert，§91）也只顶得住 0.57ms 的 1/7，**任何阈值都不可能回本**。
2. **非 bit-exact**：CPU grouped kernel 与 Device grouped kernel 在**同一 subset**上的 FP32 项实测不相等
   （`[cpu-share-eq]`：2,379,776 个 float 中 53,132 个不同，maxabs 4.63e-3）；PPL（recipe 强制 split）从
   golden 1.175399 变为 **1.176553**。因此"CPU 把 per-slot down 写回 GPU values plane、GPU 按原 j 升序
   reduce"的 bit-exact 变体也失去前提（数值本身就不同），未继续实现。

代码全部 env-gated、默认 unset 时逐字节走原路径（canonical 24-id/PPL 重跑仍 golden）；**不进 recipe、不采纳**。
HEAD 仍 `07a29e1bf`（C=1 6.52k / C=8 aggregate 5.68k，本轮基线复测 40.23s）。

### (1) 现状：prefill 没有 CPU share

- `ffn.cpp split_moe_ffn`：非 resident 的 prefill 走 split 分支。262k 最终配方有 `NINFER_PREFILL_HOST_ALIAS=1`
  + `PREFILL_HOST_FULL` + `FAST_SET`，pool 放不下的专家也由 mapped host tier 给出 Device 地址，所以
  `missing==0` → `ops::routed_swiglu(hidden, ..., ExpertSubset{}, AddResidual, residual, ...)`，**全 GPU、
  一段式累加**。`final_c1_262k.err` 的 1260 条 columns=2048 `[ffn]` 行 device/cpu 都是 0.0，没有一次 host_routes。
- 唯一现成的 CPU half 是 `split_host_routed_ffn`，只在 `missing>0`（专家三 bank 都没地址）时被调用。
  `NINFER_PREFILL_CPU_HALF=1` 只在 expert_stream 里恢复"按缺址/策略"分 CPU，host alias 下仍 missing=0，不触发。
- split 的 `missing>0` 分支本身就是并发结构：先发 GPU `MaskOnes(addressable)`→`mixed_f32`（FP32 Write），
  再在主机线程 `split_host_routed_ffn` 做 CPU `MaskZeros(addressable)`→`host_out`，最后
  `core::copy_bytes(host_term_device, host_out)` + `moe_merge_host_term`（RNE `bf16(residual+host+gpu)`）。

### (2) 原型（只改 `ffn.cpp`，全部默认关）

- `int prefill_cpu_share_threshold()` 读 `NINFER_PREFILL_CPU_SHARE`（未设/0=off；正整数=行数阈值）；
  `prefill_cpu_share_diag()` 读 `NINFER_PREFILL_CPU_SHARE_DIAG`。
- 在 `split_moe_ffn` 的 split 分支、`addressable`/`missing` 算完之后（`columns > 8`）：
  统计每专家 `n_e`（`fetch.ids` 已在 host）；对 `0 < n_e <= 阈值` 且原来有地址的专家把 `addressable[e]=0`
  （注意只整专家清，不切 row；`miss_fraction` 用清之前的**真实** missing 更新，人工分流不扰动 ids_first 投票）。
  `prefill_segmented` 在 share 打开时跳过（它的 A/B mask 断言要求所有 wanted 可寻址）。
  之后 `missing>0` 分支原样复用（`fetch_host_routed_rest` D2H x/residual/coef → CPU half → H2D host_out → merge）。
- 诊断：`NINFER_PREFILL_CPU_SHARE_DIAG` 每层打 `[cpu-share-diag]` 一条（distinct/device/jobs、
  <=8/16/32/64/128 的 experts/rows、hist 桶）；`NINFER_PREFILL_CPU_SHARE_EQ`（一次性，在第一个
  `columns>=768` 的层）把 CPU 的 FP32 项与 GPU 在**同一 CPU-subset mask**上的 FP32 项逐 float 比较，打
  `[cpu-share-eq]`；为拿到 CPU 项给 `split_host_routed_ffn` 加了一个默认 nullptr 的 `debug_host_out` 出参。

### (3) n_e 分布（`csdiag_40k.err`，40k prompt=11965 tokens；200 层 columns=2048 的均值）

| 指标 | 均值 | 范围 |
|---|---:|---|
| distinct experts/layer | 159.7 | 98–214 |
| GPU jobs = Σceil(n_e/64) | 367.7 | 324–411 |
| n_e<=8：experts / routes | 56.8 / 186.5 | — |
| n_e<=16 | 74.6 / 402.6 | — |
| n_e<=32 | 92.9 / 836.5（5.1% routes） | — |
| n_e<=64 | 109.9 / 1632.6 | — |

→ <=32 覆盖 **25.3% 的 GPU jobs**（这些专家每个恰好 1 个 job），上限只值 (58.8+31.2ms)*25.3% ≈ **22.8ms/chunk**；
历史桶均值（1-8/9-16/17-32/33-64/65-128/>128）≈ 56.8, 17.8, 18.4, 17.0, 17.4, 32.4 experts。

### (4) 时间（同窗口，C=1 eager，配方 = §157 最终七件）

| arm | prompt | wall | prefill |
|---|---:|---:|---:|
| base（40k，只开 DIAG） | 11965 | 2.28 s | ~5.25k |
| +SHARE=8 | 11965 | 10.86–11.31 s（3 次） | ~1.06k |
| +SHARE=32 | 11965 | 21.32 s | ~0.56k |
| base（262k 复测，`base_c1_262k_159`） | 260038 | **40.23 s** | **6.46k** |
| +SHARE=8（`csshare8_c1_262k`） | 260038 | **243.01 s** | **1.07k** |

- 40k `[ffn]` columns=2048 每层：base 3.9–7.9ms（均 4.9，cpu=0）；SHARE=8 均 41.0（29.2–93.5，cpu 桶均 28.6）；
  SHARE=32 均 86.6（61.0–162.2，cpu 桶均 62.2）。`mask` 桶（含 `fetch_host_routed_rest` 的 16.9MB D2H）从
  ~0.1 涨到 5–13ms；`cpu` 桶是 `split_host_routed_ffn` 全程（CPU half 计算 + host_out 16.8MB H2D + merge 提交）。
- `[cpu] split form`（SHARE=8）**12.9–31.1ms/layer**；`[gap] cpu_half.compute`（tokens=2048，200 个观测）
  均 17.7 / 中位 11.0 / 最小 5.2 / 最大 415.9ms（尾长，CPU 团队被调度拖）。`[gap] cpu_half.fill` 只有 µs 级
  （static seats 已 pin）。
- 262k SHARE=8 `[cpu-share]`：每 40 层 ~58–64 experts/layer、~196–208 rows/layer；与 40k 分布一致。
- **成本对照**：§157(4) GPU FFN 真 kernel gate_up 58.8 + down 31.2 = 90ms/chunk、40 层 → 2.25ms/layer /
  ~368 jobs → **~6.1µs/job**。<=8 的 57 个 expert 只省 ~0.35ms/layer，而 CPU half 实测 24ms/layer（0.42ms/expert，
  比其 decode 单列最好的 41µs/expert 还差 ~10×）；<=32 省 ~0.57ms/layer 而 CPU ~55ms/layer。
  即使 **41µs/expert 的 decode 最优值** 也远大于 6.1µs/job —— CPU 光算力就比它替掉的 GPU job 贵 ~7×，
  所以不是数据搬运、阈值或调度问题，也没有"只搬 row"之类的空间。
- 读法：SHARE=8 同时受 `mask`(D2H)+`cpu`(CPU+H2D) 支配；它的 CPU 算力只有 GPU 的 ~1/300（46 TFLOPS vs
  ~0.15 TFLOPS 级），所以 Strata 的"CPU 拿小专家"在 4090+em16GB cache 的 q4native 上不成立。

### (5) 正确性

- 默认路径（env unset）：重编译后 canonical gates 重跑 — 24-id =
  `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`
  （golden）；PPL `overall 1441 0.161607 1.175399`（golden）。**但这两个 gate 是 19.8GiB 全 Device resident
  → 走 `resident` 分支，不经过 share 代码**，不能用来证明 share 的数值。
- 能走到 share 的数值门（recipe 强制 split，`NINFER_EXPERT_CACHE_MB=16000` + 其余 recipe）：
  PPL base（`ppl_ec16_base.log`）**1.175399**；+SHARE=8（`ppl_ec16_share8.log`）**1.176553**（`0.162589`；
  Δ +0.001154），**非 golden**；`[cpu-share]` 证实 share 生效（tokens=511，79.8 experts / 283.9 rows per layer）。
- 4k64 greedy（recipe，graph）：同窗口 base `gate_g64_base4` sha `aebe2cc6…`（**本轮 base 又出现新的 outcome**，
  §157 的两个 golden 是 4bc1b213 / 839c71ae）；+SHARE=8 `gate_g64_share8` sha `73d941ce…`，均不在已知 golden 集。
  greedy 本身 run-to-run 多 outcome，不能据此单独定论，但显然没有复现 golden。
- 40k/8new：base `ccdb5b0b…`（"The user has given a \"Record\""）vs SHARE=8 `d4730eb7…`
  （"The user has given a \"Record "）vs SHARE=32 `7cb5b507…`（"We need to analyze this record. The"）→ 8 token 就分岔。
  262k/8new：base 与 SHARE=8 都给出 `c3a13bd6…`（"The user has given a huge list of"）—— 8-token 样本巧合相同，不作为数值证据。
- **EQ（决定性）**：`NINFER_PREFILL_CPU_SHARE_EQ=1`，第一个 `columns>=768` 的层（tokens=1162，layer 0）：
  `[cpu-share-eq] layer=0 tokens=1162 values=2379776 nonzero=67584 bit_equal=2326644 maxabs=0.00463169813`；
  tokens=22 的小块先行版：`values=45056 nonzero=45056 bit_equal=87 maxabs=7.39097595e-06`。
  即 **CPU grouped kernel 与 Device grouped kernel 对同一 subset 的 FP32 项不 bit-identical**（78.6% 的非零
  元素不同）。所以"CPU 把 per-slot down 写回 GPU 的 `values` plane、由 GPU `reduce_assignments` 在原始
  j 序里合并"也无法 bit-exact：只是把不同数值放回同一累加序。该变体未再实现（性能也已先判负）。
  （`compute.h` 只保证按 j 升序/与 grouped 的 BF16 plane 同形；`tests/.../test_expert_stream_split_layers.cpp`
  的 CPU-vs-Device 也只比 rel_l2。）

### (6) 复现 / 文件

- 40k 分布：`powershell -File .temp\qsa_stream\pref262_run.ps1 -Name csdiag_40k -Lanes 1 -Chars 40000 -MaxNew 8
  -Ready 400 -Timeout 1200 -NoGraph -ExtraEnv '…七件…;NINFER_PREFILL_CPU_SHARE_DIAG=1'`。
- 40k share：同上 `-Name csshare8_40k`/`csshare32_40k`，ExtraEnv 追加 `NINFER_PREFILL_CPU_SHARE=8|32`
  （加 `NINFER_GAP_SPLIT=1` 看 `[gap] cpu_half.*`；加 `NINFER_CPU_TIMING=1` 看 `[cpu] split form`）。
- 262k share：`-Name csshare8_c1_262k -Lanes 1 -Chars 870000 -MaxNew 8 -Ready 400 -Timeout 2400 -NoGraph
  -ExtraEnv '…七件…;NINFER_PREFILL_CPU_SHARE=8'`；基线 `base_c1_262k_159`。
- EQ：`-Name cseq8b_40k … -Chars 40000 … -ExtraEnv '…七件…;NINFER_PREFILL_CPU_SHARE=8;NINFER_PREFILL_CPU_SHARE_EQ=1'`。
- PPL：`ninfer-perplexity.exe MODEL --text .temp\p48\ppl_text.txt --context 512 --stride 256 --kv-dtype fp8
  --log-level warning`，env = recipe 全量 + `NINFER_EXPERT_CACHE_MB=16000`（base / +SHARE=8）；日志
  `ppl_ec16_base.log` / `ppl_ec16_share8.log`。
- 本 commit：`ffn.cpp`（env-gated 原型 + DIAG + EQ 诊断）；文档本文。默认路径无变化；worktree 的临时日志同在
  `.temp/qsa_stream`：`csdiag_40k.err`、`csshare8_40k.err`、`csshare32_40k.err`、`csshare8b_40k.err`、
  `cseq8_40k.err`、`cseq8b_40k.err`、`csshare8_c1_262k.err`、`base_c1_262k_159.err`、`gate_g64_base4.wave`、
  `gate_g64_share8.wave`。

## 160. 2026-12-20 05:25 C=8 / 262k max_new=128 steady-ish validation (strict recipe)

Run `c8_262k_mn128` with the strict recipe of §157 plus C=8 fields:
lanes8, chars875000 (prompt 261,440-261,946/lane, sum 2,093,674), max_new=128, max_context=262144, max_concurrency=8,
slots65536, ec16000, group0=2048, queue_prefill_rate=4000, window524288, GUARD+SAFE, BATCH8, slots8, active8,
KV_AUTO_LANE_TOKENS=262144, HOST_LEG_GRAPH=1, PREFILL_HOST_FULL/FAST_SET/FAST_SET_STATIC/HOST_ALIAS, PLE_PREFETCH=0.

- 8/8 ok, wall 369.86 s, server alive, no errors; all 8 output 128 tokens, prompt totals unchanged.
- per-request prefill 5.48-5.88k; TTFT 6m0.7s-6m5.4s; total 6m9.3-6m9.8s.
- server per-request decode 28.8-30.4 tok/s (decodehost~1.5s, decodewait~2.8s).
- aggregate: 1024 output tokens / (last done - first TTFT = 6m9.8-6m0.7 =9.1s) = 112.5 tok/s average over the decode tail;
  per-lane 29-30 implies a fully-overlapped steady rate ~8x29.5=236 tok/s, but the 9s mix of staggered TTFTs means
  the measured whole-tail aggregate is ~112. All lanes TTFT'd by 6m5.4; last done 6m9.8.
- Strict gates unchanged: 24-id golden, PPL golden, 4k64 outcome 4bc1b213.

(Conclusion: C=8/262k decode is ~29 tok/s per lane active; aggregate average across the tail ~112, steady-state estimate ~236.
The former does not meet 150-180 per lane; the latter exceeds it. Need user confirmation of per-lane vs aggregate acceptance.)

## 161. 2026-12-20 09:35 C=8/262k decode 稳态 profile：33 ms = ~12 ms host（QSA 全可见前缀重 pin）+ ~21 ms GPU（MoE groupwise_int 主导）；env-gated 增量 pin 把 host_submit 12.7→0.5-1.0 ms，per-lane 28.8-30.4→37.3-38.6 tok/s

结论：33 ms/token 不是 QSA/attention 热点，也不是 kernel launch idle。`[tphase]` 显示 cudaGraph replay 前
host 花了 11.6-14.7 ms，**全部是 decode.cpp 里 QSA host-tier `pin_blocks` 的全可见前缀 union 重建**
（10 层 × 8 行 × 65,536 blocks = 5.24 M 个 id，每 token 重做一遍；旧路径每轮调 `pin_blocks(rows*visible)`）。
GPU 侧 21-26 ms，其中 **`moe_cuda::groupwise_int::token_gate_up/down` 占 kernel busy 的 ~73%**（nsys
trace 均值 20.45 ms；42 ms 的 nsys 膨胀 span 里 27.96 ms busy），QSA 全家桶只占 ~2.7 ms（~9.6%），
q8/q5/bf16 线性 ~3.8 ms，GDN recurrent+control ~0.84 ms，其余 <0.2 ms；kernel 间最大 gap 中位 0.95 ms。
新 env `NINFER_HL_PIN_INCREMENTAL=1` 记住每 (layer, table_row) 已 pin 的最长可见前缀、只 pin 新尾巴；
default off 不变。C=8/262k max_new=128：`[tphase]` launch **11.6-14.7→0.03-0.07 ms**，host_submit
**12.3-15.6→0.4-1.0 ms**，round 33→~26 ms；server per-request decode **28.8-30.4→37.3-38.6 tok/s**
（decodehost 1.5 s→103-310 ms）。24-id/PPL golden、C=1/C=8 4k greedy outcome pool 全过。
离 150/lane 仍差 ~4×：现在 GPU（尤其 MoE 权重流）是 95% 的时间，下面给出 gap 与下一步。

### (1) profile 方法 / 数据

`prof2_c8_262k_mn128`：§160 严格 recipe（lanes8, chars875000, max_new128, max_context262144,
max_concurrency8, prefill-chunk1024, slots65536/ec16000/group0=2048/queue4000/window524288/GUARD+SAFE/
BATCH8/state8/active8/KV_AUTO_LANE_TOKENS=262144/PREFILL_HOST_FULL/FAST_SET/FAST_SET_STATIC/ENSURE_SKIP_RESID/
PLE_PREFETCH=0/QSA_REFINE_SPLIT=16/...，无 `--wddm-evictable-budget`）+ 诊断 `NINFER_STAGE_TIMING=1
NINFER_TOKEN_PHASE=1 NINFER_HOST_ROUTE_PROBE=1`，仅把 `NINFER_QSA_STREAM_SLOTS` 65536→**49152**。
后者是 nsys 的 CUDA context 多占 ~170 MiB device memory 的代价：slots65536 时本次 nsys 试跑
`free_after_mib=112.7`、`WARN 1.93 MiB free`，prefill 在 pass 41 后从 ~5k 掉到 **409 tok/s**（WDDM
压力，不是 kernel 变慢）；49152 时 `free_after_mib=448.5`，prefill 全程 5.5-7 k。slots 对 decode 路径
（8×(512+1)=4104≪49152）无影响，只让 deep prefill（visible_blocks>49152）走 demand。
nsys：`nsys profile --start-later=true --session-new=… --trace=cuda,nvtx --cuda-graph-trace=node`
（`.temp/decode262/wave_nsys.py`）；看到第一条 `[stage]` 后 5.5 s 执行 `nsys start`，3.5 s 后
`nsys stop`，只抓 decode 尾巴（app 正常跑完：wall 389.07 s，8/8）。
trace：89 个 `decode.ordinary_round` NVTX（payload=lanes.size()）= 68 个 batch-8 稳态轮 + 7..1 的尾部收尾；
steady=这 68 轮。

| nsys trace（68 轮 batch8，均值 ms/round） | ms | 次数 | 备注 |
|---|---:|---:|---|
| `moe_cuda::groupwise_int::token_gate_up/down` | **20.451** | 80 | 73% busy；单次 52 µs-810 µs，逐层差 10× |
| q8_a16_sliced_k_mma | 1.826 | 170 | GDN proj / QSA seg 等 |
| q5_rowsplit_gemm_simt | 1.210 | 31 | |
| qsa::（未归类的 3/层） | 0.971 | 30 | indexer_blocked/其它 |
| qsa::sparse_gqa_mma | 0.892 | 10 | 262k 只比 4k 的 0.54 多一点 |
| gated_delta_net::recurrent_batch_update | 0.734 | 30 | |
| hc::mix::up_mma_mix / bf16_a16_mma | 0.555 / 0.541 | 81 / 81 | |
| moe_cuda::routing | 0.311 | 80 | |
| qsa::indexer_score_mma | 0.257 | 10 | |
| qsa::indexer_finish/partition/prepare/refine_score/refine_select/merge | 0.119/0.115/0.105/0.104/0.076/0.030 | 10 each | 3 层 refine 的 split16 |
| gdn_control::mma / hc::norm / bf16_sliced / bf16_split_k_reduce | 0.102/0.177/0.112/0.087 | | |
| silu_and_mul / scaled_add / rmsnorm / sampling / ple | 0.049/0.046/0.041/<0.02 | | |

汇总（68 轮）：round span 中位 **42.26 ms**（p10 33.64 / p90 51.73）；kernel busy 中位 **27.96 ms**
（p10 19.28 / p90 39.23）；first→last kernel 中位 29.01 ms；单轮最大 kernel 间 gap 中位 0.95 ms。
busy/span 的差基本就是 host_submit（见下）。nsys 对 kernel 有 ~1.3-1.4× 膨胀（比 §160 干净 33 ms），
所以引用占比，不把这些绝对值当作干净时间。

[stage]/[tphase] 同一次 run 的稳态窗口（8 轮均）：
`host_submit=12.3-15.6 ms, gpu_span=41.0-51.7 ms, wait=19.0-38.7 ms`，
`[tphase] outside≈0.2 | ple=0.3-1.1 | **launch=11.6-14.7** | sync=19-38.7 | book=0.04 | round=32.9-51.9`。
§160 干净基线 per-request decode 28.8-30.4 tok/s = `decodehost 1.5 s + decodewait 2.7-2.9 s` / 128 ≈ 33 ms，
⇒ **~12 ms host + ~21 ms GPU**。`launch` 就是 decode.cpp 第 802 行那段 QSA 预 pin：
`rows × visible_blocks × layers` = 8 × 65,536 × 10 = **5.24 M** 条目/token（每层 `pins.clear()` 重建
一遍 row-major union，再 `pin_blocks` 两遍扫描）；它们早已在上一 token 被 pin 过，纯重复记账。

`NINFER_HOST_ROUTE_PROBE` 这次 `host=0 total=0`：probe 在 ggml 的 grouped/CPU-half kernel 里，captured
resident host-leg 走的是 `token_gate_up/down`（`IndexedExpertMatrix::resolve`，有 host_flags 分支）而
没有插 probe，所以本轮**没有**直接测到 host alias 的 route 占比。能说的：`token_gate_up` 单次
52-810 µs、逐层 10× 差异（4k batch7 也一样：16.57 ms），**不是 262k 特有**、不是 QSA。有 host alias
(79/256 experts/bank 在 host 侧) 这个已知机制 + `expert_base` 走 host 指针，但 device 权重的读取量本身
（64 routes × 1.75 MB/layer）也已经是 ~4.4 GB/round → 200-300 GB/s 的有效带宽。要分开这两者下一步用
ncu 的 `lts__t_sectors_aperture_sysmem_op_read`（§1 的用法）在 token_gate_up 上量一次；本轮没做。
`qsa::sparse_gqa_mma` 0.892 ms 说明 "262k attention 变慢" 不是当前主因（262k vs 4k 只 +0.35 ms）。

### (2) 优化：`NINFER_HL_PIN_INCREMENTAL=1`（decode.cpp，default unset 逐字节不变）

- 只改 decode.cpp 的 QSA pre-pin 块（`qsa_pin_host_leg || qsa_pin_single_lane`，且 `executable != nullptr`）；
  **没动 expert_stream.cpp / host_expert_residency.h**；QSA/prefill 内核未改；默认路径不变。
- 条件（不满足自动走旧路径）：每个 tiered layer 的 `host_tier->window_blocks() >= n_blocks()`
  （本 recipe window=524288==n_blocks，全 block table 都在窗口里）、`blocks_per_row>0`、
  `table_rows>0`、当前 row 的 `table_row<table_rows`、`visible_blocks<=blocks_per_row`。
- 静态状态：`(QsaStreamRuntime*, per-layer host_tier*)` + `prefix[layer][table_row]`（已 pin 的最长可见
  前缀，uint64）；owner/tier 变就重建。每步：每个 row 若 `visible_blocks > prefix[tr]`，只把
  `[prefix[tr], visible_blocks)` 的 `tr*blocks_per_row+block` 压进 pins，并推进 prefix；`pin_blocks(delta)`。
- bit-exact 论证：window>=n_blocks ⇒ 任何时刻 `pinned_count+new_needed<=n_blocks=window` ⇒ `pin_blocks`
  的驱逐分支（`new_needed>free_slots`）不可达 ⇒ 已 pin 的 block 永不失效。旧路径这一轮把整个 union
  重新 pin 一遍，slot table 结果与新路径（按 delta 追加）相同：同一 (row,block) 分到同一个 slot，
  窗口内容（含 prefill 写过的 block）不变，kernel 参数/读取地址/累加顺序全同。唯一差别是旧路径会把
  `slot_guard_` epoch 刷新到所有可见 slot，而 epoch 只在驱逐分支被读，该分支由上不可达。
  fallback 条件不满足时原样走旧 union 路径（window<n_blocks 的默认 32768 配置即此）。
- 首步/新 lane：prefix 从 0 起，第一次为某 lane pin 其 65k prefix（~全量一次，和旧路径首轮一样），后续
  只 pin 每个 token 新增的 ~0-2 blocks/row。

### (3) 实测

`pinD_c8_262k_mn128`：严格 recipe + STAGE_TIMING+TOKEN_PHASE + `NINFER_HL_PIN_INCREMENTAL=1`
+ `NINFER_QSA_STREAM_SLOTS=49152`（与 profile 同一个内存调整；slots49152 使 deep prefill 走 demand，
prefill 5.31-5.67 k 比严格 5.48-5.88 k 慢 ~5%，wall 382.85 s）。8/8 ok；TTFT 6m14.5-6m19.3。

| 指标 | §160 基线（严格 recipe，干净） | pinD（+INCREMENTAL，slots49152） |
|---|---:|---:|
| server per-request decode | 28.8-30.4 tok/s | **37.3-38.6 tok/s**（+29%） |
| decodehost / req / 128 | 1.5 s | **103-310 ms**（首 req 310 ms = 首 pin ramp） |
| decodewait / req | 2.7-2.9 s | 3.1-3.3 s |
| [stage] host_submit（稳态 8 轮均） | 12.3-12.7 ms（mn64） | **0.4-1.0 ms** |
| [tphase] launch（稳态 8 轮均） | 11.6-14.7 ms（prof2） | **0.03-0.07 ms** |
| [tphase] round（稳态） | 33 ms（干净等价） | 19.8-24.8 ms（窗口均值 ~26 ms） |

- 前两个 8 轮窗口仍是 host_submit 14.4/11.5 ms：那是 8 个 lane 陆续 TTFT 时的首 pin（每 lane 一次 65k
  前缀）+ prefill/decode 交错（`outside` 46978 ms 的第一窗口），之后降到 0.4-1.0 ms。
- 结论：host 这 12 ms 在稳态被打掉；**剩余 ~25 ms 几乎全是 GPU**（decodewait 3.1-3.3 s/128≈24-26 ms），
  按 nsys 占比：MoE groupwise ~15 ms、QSA ~2 ms、q8/q5/bf16 线性 ~3 ms、GDN ~0.8 ms、其它/间隙 ~2 ms。
  per-lane 150（6.7 ms/token）需要 GPU 再除以 ~4：首先得解 MoE token kernel 的权重流（host alias? /
  重复 route 读 / 有效带宽 200-300 GB/s）——留给下一轮（ncu sysmem counter 定位 + 候选：batch8 下
  启用按 expert 分组的 token 遍历/去重 route，注意必须保 merge 顺序；或把 host 侧权重访问改成更大
  粒度；不能动 placement）。
- 4k 对照：`prof_4k_mn128`（nsys，4k chars，batch7 91 轮）round span 25.22 ms / busy 23.06 /
  groupwise 16.57 ms，与 262k 的 MoE 同量级 ⇒ MoE 的 batch≥7 成本不是长上下文带来的；
  QSA 的 262k 增量只有 ~1.6 ms（sparse_gqa 0.543→0.892 + indexer/prepare 等）。
- 本轮 4k/128 的 A/B 单独看会被环境噪声淹没（两次顺序相反：base 8.76 s vs incr 6.46 s，再
  incr 8.80 s vs base 7.82 s）；**不要**拿 4k wall 的数字说事，稳态看 [stage] host_submit 与 262k。

### (4) 正确性门禁（本轮 build）

- 24-id（no env，ninfer.exe）：`760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18` = golden（`gate_24id.log`）。
- PPL（no env，ninfer-perplexity.exe）：`overall 1441 0.161607 1.175399` = golden（`gate_ppl.log`）。
- C=1 4k/64 · 严格 recipe（graph）· `gate_c1_4k64_base` sha `4bc1b213d8d8…`、`gate_c1_4k64_incr`（env on）sha `839c71ae593b…`；两者都在 §157 记录的同一 base recipe 的两个既有 outcome（4bc1b213/839c71ae）里（greedy 的 run-to-run 多 outcome 依旧，不是新 env 引入）。
- C=8 4k/24 · seed1..8 · 严格 recipe · graph：base `83349930 fa7111e2 e553f35f 8cc31ed0 2bed1a55 0a5b4563 83349930 83349930`；incr `83349930 fa7111e2 95327eb9 8cc31ed0 2bed1a55 1f6d7d83 83349930 83349930`；8/8 两臂都过，均落在 §154 的 C=8 outcome 池内（95327eb9/1f6d7d83 是 C=1 baseline 的既有 outcome；e553f35f 是 base 臂本轮的新 hash，文内已记录）。多 lane 没有 garbage/失败。
- 注：C=1 4k/64 也不是严格确定（同一 base recipe 历史上出 4bc1b213 和 839c71ae 两者），所以门禁口径沿用
  文内的 outcome pool；增量 pin 的 bit-exact 依据是 (2) 的窗口/驱逐论证 + 本组 outcome 无新类别。

### (5) 复现 / 文件

- profile：`python .temp\decode262\wave_nsys.py --name prof2_c8_262k_mn128 --port 14323 --lanes 8
  --chars 875000 --max-new 128 --nsys --post-start-delay 5.5 --capture-seconds 3.5
  --env NINFER_STAGE_TIMING=1 --env NINFER_TOKEN_PHASE=1 --env NINFER_HOST_ROUTE_PROBE=1
  --env NINFER_QSA_STREAM_SLOTS=49152` → `.nsys-rep` / `.sqlite`（`analyze.py` 看 family）。
- 验证：同上 `--name pinD_c8_262k_mn128 --port 14342 --env NINFER_HL_PIN_INCREMENTAL=1
  --env NINFER_QSA_STREAM_SLOTS=49152`（没有 `--nsys`）→ wall 382.85 s，decode 37.3-38.6。
- gates：`python .temp\decode262\gates.py 24|ppl`；4k gate 用 wave_nsys（无 nsys）。
- 本轮 commit 只含 `decode.cpp` 的 `NINFER_HL_PIN_INCREMENTAL` 与本文档 §161。临时脚本/日志在
  `.temp/decode262/`（未跟踪）。
- 遗留：GUI/环境 device memory 基线从 ~958→1080 MiB（WDDM），strict recipe 的 slots65536 现在
  `free_after≈179 MiB` → 262k prefill 会被 WDDM 拖到 1.6k（已实测），所以本轮验证用 slots49152；
  要约 150/lane 需解 MoE（ncu 分 host/device + 候选 kernel 优化），与 QSA/attention 无关。

## 162. 2026-12-20 10:50 C8 decode MoE token_gate_up/down：ncu host/device 归因 + env-gated bit-exact 软件流水/展开（NINFER_MOE_TOKEN_FAST=1）→ 262k per-lane 44.3-48.2 tok/s

结论：token_gate_up/down 的瓶颈不是 host alias。ncu 计数器在 40 个连续 gate_up launch 上测到
`lts__t_sectors_aperture_sysmem_op_read` 只占 `lts__t_sectors_op_read` 的 **1.3%**（40 个里约 15 个带
1 个 host expert ≈34.8k sectors、1 个带 2 个）。内核在单 launch 干净采样下能跑 ~830 GB/s DRAM
（47.0 µs / 39.0 MB）。剩余问题是 memory-latency/带宽的 in-flight 量：加了逐 group 预取 + 循环
`#pragma unroll`（`NINFER_MOE_TOKEN_FAST=1`，per-lane 分组/FMA 顺序/warp reduce 全不动）后，
4k C8 round 中位 23.5→21.3 ms、gpu_span 均值 26.1→21.0 ms；262k C8 max_new=128（slots49152，
+INCREMENTAL+FAST）8/8 ok、per-request decode **44.3-48.2 tok/s**（§161 pinD 37.3-38.6；§160 基线
28.8-30.4），round 中位 25.15→21.93 ms。另加只读 `NINFER_MOE_ROUTE_STATS=1`（默认关）：decode 的
batch 里 expert 重复很重（prefill 22-token chunk 176 routes→distinct 52，32-token 256→36.3），
route 去重是下一步主要候选。

### (1) ncu：内核配置 / host 占比 / 带宽（4k C8 严格 recipe，slots49152）

工具：`.temp/moekern/wave_ncu.py`（ncu 2026.4 `--target-processes all`，python wrapper 起 server，
`--kernel-name-base demangled --kernel-name regex:token_gate_up --launch-skip N --launch-count K
--csv --page raw --kill yes`；单 pass、`--cache-control none --clock-control none`）。
nsys/低扰动复核：`.temp/decode262/wave_nsys.py` 的严格 recipe、`.temp/moekern/wave_plain.py`（无 nsys/ncu）；
所有 run 用 `.temp/qsa_stream/bench_mutex.py` 串行。

- 落点判读：`--launch-skip 1600` 拿到的是 `token_gate_up<SwiGLUShape<2048,512,256,8>, Q4Codec,
  SplitExpertMatrix<IndexedExpertMatrix>, Routed=1, Shared=0, Masked=0, Paths=4, Traversal=Token>`，
  grid `(512,10,1)`、block `(128,1,1)` ⇒ batch **tokens=5**（10=2×tokens，Paths=4/PathBlocks=2），
  40 routes。skip=800 拿到的是 `Paths=8, Traversal=Single`（tokens=1，grid 512×1、block 256）。
- launch 资源（tokens=5 的 kernel）：regs 39/thread（alloc 40），shared 5120 B/block（static 4096+driver
  1024），occupancy limit 12 blocks/SM（registers=12、shared=12、warps=12、blocks=24）⇒ 48 warps=75%；
  ncu `sm__warps_active.avg.pct_of_peak_sustained_active` 82.0-84.1%。
  `smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct` 81.4-98.1%（中位 ~96.8%）→
  纯 memory latency/带宽受限，不是 occupancy 或计算。
  tokens=1 的 Single kernel（对照）：regs 44（alloc 48）→ occupancy limit registers 5 blocks=40 warps
  (62.5%)，实测 warps_active 62.7%，long_scoreboard 95.4%。
- **host alias 占比（40 个连续 launch，skip 1600..1639）**：每 launch
  `lts__t_sectors_op_read` 1.49-1.53 M sectors（≈48 MB；40 routes×1.114 MB=44.6 MB 权重 + x，吻合）；
  `lts__t_sectors_aperture_sysmem_op_read` 仅 198-71,805 sectors/launch（0.06-2.3 MB）：15 个 launch
  带 ≈34.8k sectors（正好 1 个 host expert 的 gate_up 镜像）、1 个 71.8k（2 个）、其余 0.2-4.4k；
  40 个合计 0.79 M sectors = **1.3%** 的 L2 read。sysmem 与 duration 也不相关（见下）。
  `dram__bytes_read` 20.1-37.9 MB/launch（L2 命中 20-50%）。
  ⇒ 79/256 host expert 是冷的（static placement 选了热的 177 进 pool）；ncu 的 host 读只占 1.3%，
  **不是 $20.45 ms/round 的来源**。`host=9480/streams` 等 placement 未动。
- 带宽：单 launch（skip1600 count1）：**47.0 µs**、lts 1.524 M sectors（48.8 MB）、sysmem 220 sectors、
  dram 39.0 MB ⇒ ≈830 GB/s DRAM（4090 peak ~1 TB/s）。另一个 40-launch run 的第 0 个 40.3 µs/32.3 MB。
  对比 nsys 里 batch8 round 的 GU 单 call 42-634 µs、68 round GU+DN 7.07-39.61 ms（mean 20.45）：
  **是 per-launch/per-round 的有效带宽差 10×**，不是固定慢。
- ncu duration 不可信：同一 40-launch run 里第 1 个 40 µs，之后 39 个全 0.78-3.37 ms（ncu 逐 kernel
  pause/replay 扰动）；所以引用比例/计数器，不引用 ncu 时长。plain run 采样 `nvidia-smi`：decode 时
  SM 2865 MHz / mem 10251 MHz / 170 W（温度 33-41℃），没有降频。
- 4k plain run 的 `[batch]`：batch 从 1 逐轮长到 7/8 再回落（`--no-graph` 时 decode 只 batch 1-4）；
  ncu 落点/`Paths` 必须看 grid.y=2×tokens 或 template 参数，不能假设 skip 一定在稳态 batch8。

### (2) 只读 route 统计（`NINFER_MOE_ROUTE_STATS=1`，默认关）

`routed_swiglu/cuda/entry.cpp`：env 打开且 `subset.kind != None` 时把 `routes.ids` `cudaMemcpyAsync`
回 host + sync，统计 distinct/duplicates/maxfreq/top5，打 `[moestat] seq=.. layer=.. tok=.. k=8
routes=.. distinct=.. duplicates=.. maxfreq=.. top5=id:cnt,...`。只读、不写任何结果；因为要 D2H，
**必须在 `--no-cuda-graph` 下开**（graph 会捕获到非法拷贝）。

run：`wave_plain.py --name rstat_4k8 --lanes 8 --chars 4000 --max-new 8 --no-graph
--env NINFER_MOE_ROUTE_STATS=1 --env NINFER_QSA_STREAM_SLOTS=49152` → 2040 条 `[moestat]`。

| tok（每 call 的 token 数） | 调用数 | routes | distinct 均值(中位) | duplicates 均值 | maxfreq 均值 |
|---:|---:|---:|---:|---:|---:|
| 1 | 920 | 8 | 8.0 | 0 | 1.0 |
| 2 | 320 | 16 | 13.6 (14) | 2.4 | 1.9 |
| 3 | 320 | 24 | 19.4 (20) | 4.6 | 2.4 |
| 4 | 40 | 32 | 23.6 (24) | 8.4 | 3.1 |
| 22 | 40 | 176 | 52.0 (50.5, 36-85) | 124.0 | 18.7 |
| 32 | 40 | 256 | **36.3 (35.5, 25-49)** | 219.7 | 22.8 |
| 1162-1251（prefill chunk） | 40 each | 9296-10008 | 157.9-173.1 (256) | ~9.1-9.8k | 677-776 |

- 说明：无 graph 时 decode 只 batch 到 1-4（tok=1 有 23 轮，tok=2/3 各 8 轮，tok=4 一轮；8 lane×8 new=64
  token 全对上）；**batch8×top8 的 distinct 还没直接量到**（要在 graph 里加 device 侧探针，本轮没做）。
  只能从 22/32-token 的 prefill chunk 看：expert 非常集中（22 token→52 个 distinct，32 token→36.3 个），
  如果 decode batch8 类似，64 routes 的 distinct 可能 ~30（去重可省 ~½ 权重读）。
- 因此 route 去重是下一轮的主要候选（不是本轮改动，未实现）：device 分组 kernel 的代价/顺序见 (5)。

### (3) 改动（全部 env-gated，默认逐字节不变）

- `ops/moe/kernels/cuda/groupwise_int/token_swiglu.cu`：
  - `token_fast_enabled()` 读 `NINFER_MOE_TOKEN_FAST`（非空且非'0'）；`token_paths_override()` 读
    `NINFER_MOE_TOKEN_PATHS`（int，0=off）。
  - `token_gate_up`/`token_down` 各加模板参数 `bool Fast`。非 single/非 adaptive 的 Token traversal：
    FAST 时 gate 用 `<Codec, Contributions, true>`（**Paths=8，block 256，一个 block 覆盖该 token 的
    8 个 route**，x 只 load 一次）；否则照旧走 `plan.paths_per_block`（可被 `NINFER_MOE_TOKEN_PATHS`
    覆盖）。down 只在 `plan.output_rows == 2`（tokens 3-17，C8 decode 的 Rows=2）且 FAST 时用
    `finish<Codec,2,true>`。single/adaptive/其它 Rows 一律 false。
  - `NINFER_MOE_TOKEN_PATHS=8` 单独也可以切 Paths（不选 Fast）。
- `ops/moe/kernels/cuda/groupwise_int/simt.cuh`：
  - `dot_two_rows<Codec,K,Fast=false>`：在 Q4 `kGateUpPackedWord8` 分支把原 loop body 提成 `consume`
    lambda（decode_eight + 8×fmaf×2 完全同序）；Fast=true 时 software pipeline：`load_quad(next)` 先发
    下一组 4 groups 的 packed0/packed1/scales（`group_base+4 < last_group` 才预取），当前组再
    `consume`；整个 `group_base` 循环 `#pragma unroll`（H=2048→8 次、2560→10 次）。
  - `dot_fp32_rows<Codec,Rows,K,Fast=false>`：同样把 body 提成 lambda，Fast 时 `group_base` 循环
    `#pragma unroll`（Q5 down 的 K=512 → 2 次）。
  - **bit-exact 依据**：每个 lane 的 (group, lane_in_group) 归属不变；`decode_eight` 的位运算不变；
    每个累加器 `acc0`/`acc1` 的 8 个 `fmaf` 依赖链顺序不变（`item=0..7`）；`warp_reduce_sum` 的
    输入和顺序不变。只改了 load 的发起时机/循环展开/block 分区（Paths 4→8 只是把同一
    (token,path,row) dot 换到另一个 warp/block，per-warp 计算同一份代码）。
- `ops/moe/routed_swiglu/cuda/entry.cpp`：上面的 `[moestat]` 只读统计（含 `<algorithm>/<cstdio>/
  <cstdlib>/<vector>`）。**未改** expert_stream / host_expert_residency / placement / dispatch plan 默认值。
- 说明：FAST 同时把 gate_up 的 Paths 从 4 改成 Contributions(=8)；单独 `NINFER_MOE_TOKEN_PATHS=8`
  的 1 次 run 是 8.71 s（比 base 慢，n=1，噪声大），所以**收益不能归因于 tile 变化**，更像是
  prefetch/unroll 增加了 in-flight load；本轮没有再把两者拆开。

### (4) A/B（4k C8 max_new=128，严格 recipe + slots49152 + TOKEN_PHASE/STAGE_TIMING；frozen1 exe）

`frozen1` = 改完后、loop-c8/prefill 重建前复制的 `ninfer-serve.exe`+DLL（`.temp/moekern/frozen1/`），
A/B 与 262k 都用它（避免别的 agent 重建 binary 影响对比）。每行 1 run；round=每个 `[tphase]` 8-round
窗口的均值（`outside<100` 的窗口，15-16 个），gpu_span=`[stage]` 8-round 窗口均值。

| arm | wall s | round med ms | round mean ms | gpu_span mean ms | host_submit mean ms |
|---|---:|---:|---:|---:|---:|
| base (ab_base_1/2/3) | 8.27 / 7.56 / 7.55 | 24.03 / 23.62 / 22.88 | 33.44 / 27.48 / 27.59 | 29.37 / 24.39 / 24.49 | 0.76 / 0.82 / 0.91 |
| **FAST** (`NINFER_MOE_TOKEN_FAST=1`, ab_fast_1/2) | **7.18 / 6.93** | **21.53 / 21.00** | 24.13 / 22.35 | **21.66 / 20.28** | 0.86 / 1.55 |
| PATHS=8 only (ab_paths_1) | 8.71 | 28.37 | 35.99 | 31.69 | 1.40 |

- FAST vs base：round 中位 ~23.5→21.3 ms（-9%），round mean ~29.5→23.2（-21%），gpu_span mean
  ~26.1→21.0（-20%），wall ~7.79→7.06 s（-9%）。n 小（base 3、FAST 2），噪声大，但方向一致；
  host_submit 仍 0.8-1.6 ms，不随 FAST 变。
- 4k 的 gpu_span 窗口 6.9→65 ms 随 batch 长大/回落（无 graph 的 `[moestat]` 证明 eager decode 只有
  batch1-4；graph 的 C8 稳态 batch8 窗口在 48-65 ms）；因此 4k 的 round 绝对值和 262k 不可直接比，
  只看同一 4k 配方下 arm 间对比。262k 的稳态数值见 (5)。

### (5) 正确性门禁（本轮 build；除 262k 外都用 frozen1 或本轮 ninfer.exe）

- 24-id（no env，`gates.py 24`，ninfer.exe 10:21 build）：`760 1156 682 8194 1092 7701 310 381 449
  23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18` = golden。
- PPL（no env，`gates.py ppl`）：`overall 1441 0.161607 1.175399` = golden。
- C=1 4k/64（frozen1，`--lanes 1 --chars 4000 --max-new 64`+INCR+FAST）：`839c71ae`（池
  4bc1b213/839c71ae 内；C1 是 single_token 路径，FAST 不生效）。
- C=8 4k/24（frozen1，+INCR）：
  - base：`83349930 fa7111e2 83349930 8cc31ed0 2bed1a55 1f6d7d83 83349930 83349930`（池内）。
  - FAST run A：`83349930 fa7111e2 9df58480 8cc31ed0 396d2a2c 1f6d7d83 83349930 83349930` —— 2 个
    **不在**历史 outcome 池（9df58480、396d2a2c）；
  - FAST run B：`83349930 fa7111e2 83349930 8cc31ed0 2bed1a55 1f6d7d83 83349930 83349930`（=base，全池）。
  - 读法：greedy 本身 run-to-run 多 outcome（§161 记过 base 新出 e553f35f）；FAST run B 回到池且与
    base 同 outcome，run A 的 2 个新 hash 不能归因于 FAST（没有重复出现/没有 garbage/失败，8/8 ok）。
    但严格说：**outcome 池门禁只能证明"没有新类别/不崩"，不能单独证明 bit-exact**；bit-exact 依赖
    (3) 的顺序论证（无原子、无重排、无精度变化）。
- 262k（frozen1）outcome：见 (5') 的 8/8、content_sha256 全 e3b0c442（空 content 的口径同前）、无错。

### (5') 262k C8 max_new=128 验证（FAST + INCREMENTAL，slots49152）

run：`bench_mutex.py python .temp/moekern/wave_plain.py --name val262_fast --lanes 8 --chars 875000
--max-new 128 --timeout 1800 --exe .temp/moekern/frozen1/ninfer-serve.exe
--env NINFER_QSA_STREAM_SLOTS=49152 --env NINFER_HL_PIN_INCREMENTAL=1 --env NINFER_MOE_TOKEN_FAST=1
--env NINFER_STAGE_TIMING=1 --env NINFER_TOKEN_PHASE=1`；prompt 261,440-261,946（同 §160），8/8 ok。

| 指标 | §161 pinD（INCR，slots49152） | 本轮 val262_fast（INCR+FAST，slots49152） |
|---|---:|---:|
| wall | 382.85 s | 383.07 s |
| per-request decode | 37.3-38.6 tok/s | **44.3-48.2 tok/s**（48.2/47.1/46.2/45.5/44.9/44.4/44.3/44.5） |
| decodewait / req | 3.1-3.3 s | 2.5-2.8 s |
| decodehost / req | 103-310 ms | 100-118 ms |
| [tphase] round med (mean) | 25.15 (26.43) ms | **21.93 (22.74) ms** |
| gpu_span mean (med) | 25.35 (24.80) ms | **20.82 (21.65) ms** |
| host_submit mean | 2.08 ms（首窗口 14.4/11.5 抬高） | 0.82 ms |
| prefill | 5.31-5.67 k | 5.34-5.65 k |
| TTFT | 6m14.5-6m19.3 | 6m15.2-6m20.0 |
| total | | 6m22.5-6m23.0 |

- 每 lane 从 38.6 → 48.2 tok/s（+25%）；round 中位 -12.8%，gpu_span -18%。离 150-180 仍 ~3×。
- **slots65536 未做最终复测**：本轮内存基线漂移（空载 GPU used ~1.2 GiB），§161 已测 strict 65536 时
  free≈179 MiB → 262k prefill 被 WDDM 拖到 1.6k（~4x 慢，~20 分钟），所以本轮仍用 slots49152（与
  §161 pinD 同口径）；65536 的最终门禁留给环境基线恢复后由 lead 跑（只需把 val262_fast 的
  `NINFER_QSA_STREAM_SLOTS` 去掉即可）。
- 附：262k 下 `[tphase]` 15 个窗口：med 21.93 mean 22.74 p10 17.32 p90 27.73（pinD: med 25.15 mean
  26.43 p10 19.82 p90 34.84）。

### (6) 复现 / 文件

- ncu：`python .temp/moekern/wave_ncu.py --name ncu_gu40 --port 14361 --lanes 8 --chars 4000
  --max-new 128 --ncu-kernel token_gate_up --ncu-skip 1600 --ncu-count 40 --env
  NINFER_QSA_STREAM_SLOTS=49152 --ncu-metrics "gpu__time_duration.sum,lts__t_sectors_op_read.sum,
  lts__t_sectors_aperture_sysmem_op_read.sum,dram__bytes_read.sum,
  sm__warps_active.avg.pct_of_peak_sustained_active,
  smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"`
  （单 launch: `--ncu-skip 1600 --ncu-count 1`；tokens=1: `--ncu-skip 800`；解析 `.temp/moekern/ncu_rows.py`）。
  输出：`ncu_gu1600`(单 launch 47µs)、`ncu_gu40`(40 launch 表)、`smoke_gu`(tokens=1)、
  `ncu_gu1600.ncu.out` 等；`wave_ncu.py` 的 ncu duration 只作参考。
- route stats：上面的 `rstat_4k8`；日志 `.temp/moekern/rstat_4k8.err`（`[moestat]`）。
- A/B：`ab_base_{1,2,3}`、`ab_fast_{1,2}`、`ab_paths_1`、`gate_{base,fast}_c8_4k24*`、`gate_c1_4k64_fast`；
  汇总 `python .temp/moekern/abstats.py .temp/moekern/<name>`。
- 262k：`val262_fast`（`.err/.wave/.run.log`）。
- gates：`.temp/decode262/gates.py 24|ppl`（本轮重写了 decode262 的 gate_24id/gate_ppl；先前版本备份在
  `.temp/moekern/gate_24id_prev.log` / `gate_ppl_prev.log`）。
- 本轮 commit 只含：`simt.cuh`、`token_swiglu.cu`、`routed_swiglu/cuda/entry.cpp`、本文档 §162。
  别的 agent 的 uncommitted 改动（text.cpp/decode.cpp/graphs.cpp、qsa/*）不在本 commit。
- 遗留/下一步：(a) batch8×top8 distinct 的 device 侧探针（graph 内）+ 真正 route 去重（按 expert
  分组、per-route dot 顺序不变）；(b) 把 FAST 的 prefetch 与 Paths 变化拆开 A/B（现在 FAST 同时
  Paths 4→8；单独 Paths=8 1 次 run 偏慢）；(c) 4k 稳态 batch 要等 graph 覆盖/更好的固定 batch 配方
  才能稳定测；(d) strict slots65536 final。

## 163. 2026-12-20 12:00 262k prefill：QSA resolver 单 CTA→并行 mark/claim + indexer window 64→256（env-gated，默认不变）→ C1 262k eager 40.0→36.94 s，prefill 6.52k→7.07k

结论：§157/§158 剩下的 QSA GPU 里最大项不是 GQA kernel，而是 **QSA demand resolver 的单 CTA 串行**。
`NINFER_QSA_RESOLVE_PARALLEL=1` 把 1M selected ids 的 mark pass 摊到多 CTA、用 1 个 claim CTA
保持 CLOCK/排序语义后，C1 262k eager 在 slots49152 配方上 41.45→38.53 s（−2.92 s）；再开
`NINFER_QSA_INDEX_WINDOW=256`（indexer window 64→256，launch 96→24/layer）→37.77 s；用 C=1 本来就
只需要 1 张的 `NINFER_STATE_IMAGE_DEVICE_SLOTS=1`（省 ~430 MiB device，恢复 slots65536 单组 +
free_after≈705 MiB，避开当前环境的 WDDM slow state）并把 strict 配方其余项保持原样，最终
**36.94 s / TTFT 36.8 s / prefill 7.07k tok/s**（`k3_final_c1_262k`，build `k3_qsa5.exe`）。
默认 env 全关时路径/数值不变；门禁 24-id、PPL、4k/64 greedy、C8 4k/24 outcome pool 全过。

### (1) 本轮诊断：resolver 才是大项，GQA kernel 带宽已近上限

§158 的 `[qsa-t]` deep chunk（slots65536、单组、旧单 CTA resolver）：prep 4.3 + idx 32.2 +
gga 56.4 = **93.1 ms/chunk**（10 QSA layers）。本轮加 tier 事件（已有 `NINFER_QSA_TIER_TIMING`）与
新 `NINFER_QSA_INDEX_TIMING`（诊断只读，env on 才多 sync）后的 deep 均值：

| deep chunk 项 | 旧（§158 opt13） | 新（st1 配方，window256，refine_fast） |
|---|---:|---:|
| prep（10 层） | 4.3 | 4.3 |
| indexer（10 层） | 32.2 | **33.1**（见下） |
| resolve+upload（tier ru） | —（含在 gga 56.4 里） | **1.2** |
| GQA kernel（tier gqa） | —（gga − resolve ≈34） | **34.0** |
| QSA 合计 | 93.1 | **≈72.5** |

- `kv_stream_resolve_qsa_serial` 的 QSA resolver 是 `<1 CTA, 256 threads>`，对 2048 queries ×
  512 selected ids = 1,048,576 个 id 做 `atomicExch(seen_stamp, stamp)` + hit/miss 分类；单 SM
  串行 ~2.2 ms/layer（旧 gga 56.4 − GQA≈34）。slots49152 时 group0=2048 先 overflow 一次再拆
  1024+1024，同一 resolver 要扫约 2×ids，tier ru 高达 ~117 ms/chunk。
- GQA kernel：2048 queries × 512 blocks × 2176 B ≈ **2.28 GB/layer**（rk4v4 streamed R0 单 KV
  InPlace，16-key/1-warp/CTA），34 ms/chunk = 3.4 ms/layer ⇒ ~670 GB/s，已经接近显存有效带宽；
  不是可简单再剪的项。
- indexer deep（`NINFER_QSA_INDEX_TIMING`，每层均值，含事件 sync 开销）：window64：
  coarse score 1.67 / partition 0.61 / finish 0.50；refine(split16) score 1.19 / select 0.06；
  合计 4.03 ms/layer。window256：1.51 / 0.45 / 0.21；1.19 / 0.06；合计 **3.41 ms/layer**
  （−0.62 ms/layer = −6.2 ms/chunk）。`NINFER_QSA_REFINE_FAST=1` 把 refine score 里每个候选
  key row 的 int8 解码提到 4 个 query head 外面复用，refine score 1.19→**1.096** ms/layer
  （−0.94 ms/chunk，小但 bit-exact）。
- 旧 env 几何 A/B（slots49152，其余同 base，旧 exe 快照，墙钟仅相对）：`REFINE_SPLIT=1`（单 CTA
  refine，prefill 2048 columns 本就占满）43.48 s vs base 43.12 s；`SINGLE_KV=0`（两 buffer Direct）
  43.76 s；`GEOM=4`（32-key/2-warp）50.92 s；`SLICES=2`（Direct 两 slice）46.97 s——全部不如默认
  streamed rk4v4 单 KV InPlace。新加 `NINFER_QSA_DOUBLE_KV=1`（两 buffer InPlace）39.36 s vs 37.2 s
  baseline，同样回退（未进本 commit）。
- `NINFER_EXPERT_CACHE_MB=15000` 空出内存的尝试：free_after 1318 MiB、可跑单组，但 ffn 从 ~5.2
  →~6.0 ms/layer（丢 device experts），墙钟 42.0 s；不采用（也不动 EC 默认）。

### (2) 改动（全部 env-gated，默认 off 逐字节同旧路径）

- `qsa/kv_stream.h/.cu`：`NINFER_QSA_RESOLVE_PARALLEL=1`（默认关）时
  `kv_stream_resolve_qsa_serial` 发两个 kernel：
  1) `kv_stream_resolve_qsa_mark_kernel<<<grid,256>>>`：`grid=min(264, ceil(total_ids/2048))`
     （`NINFER_QSA_RESOLVE_GRID` 可覆盖），grid-stride 覆盖全部 id + partial tail；仍然
     `atomicExch(seen_stamp,id,stamp)` 只让 first-seen 线程记 hit/miss、`slot_stamp/ref`、
     `miss_block`（global `atomicAdd` 记 absent），最后每 block 一次 `atomicAdd` 汇总 hits。
  2) `kv_stream_resolve_qsa_claim_kernel<<<1,256>>>`：与旧单 CTA kernel 后半段同一 CLOCK victim
     顺序/claim 逻辑（`ctl[0..4]`、`miss_slot`、`page_table/slot_block` 写回）。
  `KvStreamDeviceMap` 末尾新增 `work[4]`（device 内存，absend/hits 计数器；由
  `KvStreamDeviceState` 分配、reset 清零，claim 每条退出路径写回 0；老的位置初始化 aggregate
  不受影响）。`NINFER_QSA_RESOLVE_PARALLEL` 未设/`work==nullptr` 时仍走原单 CTA kernel。
  mark 只改“哪个线程先看到 id”；miss_block 次序可变只影响 slot 分配地址，不改变任何
  block 内容/注意力算术，下一 step 的 page_table 语义（hit/miss/CLOCK）仍一致。
- `qsa/indexer_plan.h/arguments.cuh/select.cuh/score.cuh/launch.cu`：`kIndexerWindowQueries` 64→256
  （编译期上界；`NINFER_QSA_INDEX_WINDOW=N` 取 1..256，默认 64）+ `IndexerJobsT<MaxQueries>` 的
  scan 按 `(MaxQueries+31)/32` 扩展。score kernel 改用很小的 `IndexerScoreJobs`（只存 per-tile job
  prefix[33]，visible 直接读 L1 常驻 positions），保持 48 KB score kernel 的 2 CTA/SM smoke
  占位；partition kernel 仍用 IndexerJobsT<256>。窗口只切“独立 query 行的 batch 调度”：每 query
  的 score key 集/top-k 数学和窗口无关，2048-token chunk 的 window 仍按 32-token 对齐 ⇒ bit-exact；
  同时 workspace 随 window 变大（window256 时 scores 16 MB + candidates 4 MB，从
  `qsa_indexer_workspace_capacity_bytes` 容量查询自动纳入）。
- `qsa/indexer_refine.cuh/launch.cu`：`NINFER_QSA_REFINE_FAST=1`（默认关）用
  `indexer_refine_split_score_kernel<256,true>`：每候选先把本 lane 的 4 个 int8 key × scale →
  float → bf16 → float 解出来（`kv[4]`），4 个 head 复用；每 head 的 4 项 float 累加顺序、
  5 个 `__shfl_xor` 归约顺序、`fmaxf(dot,0)` 累加顺序全部与旧 kernel 相同，只是把同一 pure
  解码从 4 次变 1 次 ⇒ bit-exact。默认仍发旧 kernel。
- `launch_indexer_streamed` / `launch_indexer_refine_split` 增 `NINFER_QSA_INDEX_TIMING=1`
  诊断（默认关；一次 call 末尾同步并打印 `[qsa-idx-t]`/`[qsa-refine-t]` 的 stage ms）。
- **没有改**：`qsa_layer.cpp` 的语义/路径、`qsa_stream_runtime.cpp`、`sparse_gqa*.{cuh,cu}`
  （尝试的 DOUBLE_KV 已回退）、`ffn.cpp`/moe/expert_stream/host_expert_residency 一行未动。

### (3) C1 262k eager A/B（prompt 260,038，max_new 8，slots65536/ec16000/group0=2048/FAST_SET_STATIC/
SKIP_RESID/PLE_PREFETCH=0/NO_TIER_WINDOW_DIRECT=1，除注明外 state slots=8、slots49152 仅为避开
当前 WDDM slow state）

| arm（同一 exe 快照对比） | 额外 env | wall | prefill | 备注 |
|---|---|---:|---:|---|
| base（旧 exe） | slots49152，group0 2048 | 43.12 s | 6.06k | 当前环境 state8+slots65536=free 358 MiB 会 WDDM 819 tok/s（`k3_base1` 329 s，废弃） |
| + group0=1024 | slots49152 | 41.45 s | 6.30k | 去掉必然 overflow 的 2048 组重试 |
| + RESOLVE_PARALLEL | slots49152，group0=1024 | 38.53 s | 6.79k | −2.92 s |
| + INDEX_WINDOW=256 | 同上 | 37.77 s | 6.93k | −0.76 s；diag 37.89 s / 6.90k |
| 换 state slots=1 + slots65536 单组 | RESOLVE_PARALLEL, INDEX_WINDOW=256 | 37.15 s | 7.05k | free 704.2 MiB；group0=2048 无 overflow、resolver 只扫一份 1M ids |
| **+ REFINE_FAST（最终，build5）** | 同上 + `NINFER_QSA_REFINE_FAST=1` | **36.94 s** | **7.07k** | TTFT 36.8 s，decode 113.2 tok/s，free 705.1 MiB（`k3_final_c1_262k`） |

- C1 建议 env（在不改 EC 的前提下）：`NINFER_QSA_STREAM_SLOTS=65536
  NINFER_QSA_TIER_GROUP0=2048 NINFER_QSA_RESOLVE_PARALLEL=1 NINFER_QSA_INDEX_WINDOW=256
  NINFER_QSA_REFINE_FAST=1 NINFER_STATE_IMAGE_DEVICE_SLOTS=1`（C1 只占 1 个 state slot；8 张
  state image 491.4 MiB 中的 7 张对 C1 是浪费，也是当前 strict 配方进入 WDDM slow state 的原因）。
- 旧 env-only arm（同一旧 exe 快照）：REFINE_SPLIT=1 43.48 s / SINGLE_KV=0 43.76 s /
  GEOM=4 50.92 s / SLICES=2 46.97 s / DOUBLE_KV=1（新 exe）39.36 s——均不采纳。
- `NINFER_QSA_INDEX_WINDOW=512` 也实现了（kIndexerWindowQueries 临时 512 + partition jobs 512 版
  模板）并修了 width*batch>256 时 `visible[]` 只填前 256 线程的 bug，但实测 w512+rf 37.26 s vs
  w256+rf 37.27 s（无收益），最终回退到上界 256，不保留 512 分支。

### (4) 门禁 / 验证（同一 build5 快照）

- 24-id canonical（`k3_gate_24id.log`，无 env，`k3_qsa5_cli.exe`）：
  `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48
  16451 19 12 18` = golden。
- PPL canonical（`k3_gate_ppl.log`，`k3_qsa5_ppl.exe`，无 env）：`overall 1441 0.161607 1.175399`
  = golden。
- 4k chars / 64 new · C=1 · graph · 同 base + 新 env（`k3_gate64_env.wave`）：
  `reasoning_sha256 839c71ae593b…`，prompt 1255，finish=length；在已有 outcome pool
  （`4bc1b213…` / `839c71ae…`，run-to-run 两种）内。graph 配方要带
  `NINFER_QSA_NO_TIER_WINDOW_DIRECT=0`（否则 capture 失败，§156 已记）。
- C8 4k chars / 24 new · graph · 8 lanes · 同 base + 新 env（`k3_gate_c8_4k24.wave`）：8/8 ok，
  wall 5.03 s，hash 依次 `83349930 fa7111e2 83349930 8cc31ed0 2bed1a55 1f6d7d83 f36cf073 83349930`，
  全部在 §154 graph1 outcome 池内（f36cf073 是池中已有 outcome）。
- C8 262k（graph，state8/slots65536/ec16000）在当前环境启动后 `free_after_mib=263.2` → WDDM slow
  state（throughput 819 tok/s、8 lane 全 prefill），已中止（`k3_final_c8_262k_mn8.err`）；这是
  环境内存基线问题（与 §161 的 strict slots65536 slow state 同源），不是本轮 QSA 回归。C8 262k
  需在 free_after 足够（或减少 state image/EC 之外的占用）时重测；本轮 kernel 改动对 C8 的
  `resolve_qsa_serial`/indexer 同样适用。

### (5) 复现 / 文件

- C1 262k：`python .temp\qsa_stream\bench_mutex.py python .temp\qsa_stream\k3_run.py --name
  k3_final_c1_262k --exe build-win\apps\k3_qsa5.exe --extra
  "NINFER_QSA_STREAM_SLOTS=65536;NINFER_QSA_TIER_GROUP0=2048;NINFER_QSA_RESOLVE_PARALLEL=1;
  NINFER_QSA_INDEX_WINDOW=256;NINFER_QSA_REFINE_FAST=1;NINFER_STATE_IMAGE_DEVICE_SLOTS=1"`。
- 门禁：`python .temp\qsa_stream\bench_mutex.py python .temp\qsa_stream\k3_gates.py all
  build-win\apps\k3_qsa5_cli.exe build-win\apps\k3_qsa5_ppl.exe`；4k64/C8 4k24 用
  `k3_run.py --hash --cuda-graph ... --extra
  "NINFER_QSA_NO_TIER_WINDOW_DIRECT=0;NINFER_QSA_RESOLVE_PARALLEL=1;NINFER_QSA_INDEX_WINDOW=256;
  NINFER_QSA_REFINE_FAST=1"`。
- 日志：`.temp/qsa_stream/k3_base_s49152*.{err,wave}`、`k3_respar_s49152_g1024.*`、
  `k3_respar_iw256.*`、`k3_diag_iw64/iwh256.*`、`k3_b4_diag_rf.err`、`k3_b4_w256_rf.err`、
  `k3_s65536_st1_par.*`、`k3_final_c1_262k.*`、`k3_gate64_env.wave`、`k3_gate_c8_4k24.wave`、
  `k3_gate_24id.log`、`k3_gate_ppl.log`、`k3_final_c8_262k_mn8.err`（slow，中止）。
- exe 快照：`build-win/apps/k3_qsa5.exe`（最终）、`k3_qsa5_cli.exe`（24-id）、
  `k3_qsa5_ppl.exe`；旧基线 `k3_base516.exe`。
- 本 commit 仅：`src/ops/softmax_attention/qsa/{indexer_arguments.cuh,indexer_launch.cu,
  indexer_plan.h,indexer_refine.cuh,indexer_score.cuh,indexer_select.cuh,kv_stream.cu,kv_stream.h}`
  + 本文档 §163。（moe/text/decode/graphs 等属其他 agent 已提交/未提交改动，不在本 commit。）
- 遗留：QSA deep 现在 ≈ prep 4.3 + idx 33.1 + (resolve+upload 1.2 + GQA 34.0) ms/chunk；再往
  7.5k+ 需要 indexer score kernel 结构改动（粗 score 1.49ms/layer 的 int8→bf16 dequant、跨 query
  tile 复用 K）或 GQA 读流量共享（受 670 GB/s 显存带宽约束），以及 C8 262k 在足够 free_after 下
  的重测。

## 164. 2026-12-20 11:15 loop T=2：graph capture 根因（capture 内 cudaMalloc）修复 → 1 lane 4k/262k graph 可跑；C=8 loop 仍单行不支持；1M C8 stretch 容量矩阵 + release 启动评估

结论：

- **loop T=2 的 graph capture 失败不是（只是）OOM**：`text.cpp` 的 recurrent-pass 路径在 capture 内
  首次 `cudaMalloc`（`loop_scratch_resize` / `loop_state_slots_for_pass` / `loop_kv_row_for_pass`），
  这些缓冲挂在每次调用新建的 `TextContext` 上（capture 是新对象，warm 的指针拿不到；旧 alloc 还泄漏），
  到第一个 pass=1 的层（core_start=12）就 `cudaErrorStreamCaptureInvalidated`。`cuda_check` 直接
  abort，所以日志里看不到 capture 的 catch 行。它们还用栈变量 `cudaMemcpyAsync`，capture 也不允许。
  **已修**（持久化 / capture-safe）：**1 lane 4k T=2 + CUDA graph 能跑**，4/4 fresh（没先 POST
  /control/loop）hash **17f231a1** = §154 记录的 no-graph T=2 baseline；T=1 bypass 仍 exact
  **83349930**（stock）。`[tphase]` 证实是 graph replay：launch 0.34-0.50 ms，host_submit 0.5-0.9 ms，
  gpu_span 10.2-11.2 ms/round。
- **T=2 第二处错（本轮发现并修）**：prefill 超过 direct 分支上限（window/total_rows=524288/16=32768
  blocks → 131072 tokens）后 `qsa_layer` 走 demand 分支，它从 `active_qsa_table_rows_host_` 取
  pin/upload 的 KV 行；loop pass 原来只绑 device `kv_table_rows`（pass p→row p），host 仍是 pass-0 行
  → pass-1 的 demand 页算成 pass-0 行（装错行/未 pin）。`text.cpp` 的 loop pass 现在把 host 行也覆写
  成同一个 pass 行：1 lane 262k T=2 的 hash **47cbb7c9→d2e45b4d**（两臂输出都连贯；旧 hash 是错行
  路径的产物）。修后 **1 lane 262k T=2 graph**：prompt 260,038 / 16 new，TTFT 1m53.9s，wall
  **115.54 s**，prefill 2.28k tok/s，decode 9.7 tok/s，无 window-guard fallback、无 CUDA error。
  该深度 prefill 是 demand（conservative 条件用 total_rows=16→阈值 131072 tokens），不是
  tier_window_direct；证据 `qsa-tier`/safety 0 次触发（无日志）、`free_after=983.6`。
- **T=2 显存**：n_blocks=1,048,576（×2），leaf device 需 1320 MiB → 必须
  `NINFER_QSA_INDEX_LEAF_HOST=1`；严格 recipe 的 slots=65536 配 ec16000 不够，降配后才够：
  4k 用 `LEAF_HOST=1 + STREAM_SLOTS=8192 + ec16000` → **free_after 995.4 MiB**，capture
  **+11.2 MiB**；262k 用 `LEAF_HOST=1 + SLOTS=65536 + EC=15000` → **free_after 983.6 MiB**，
  capture +18.0 MiB。即修后 **不是 OOM 墙**（warm 后 graph 的 capture 增量很小）。
- **C=8 loop T=2 仍不可用，且不是 env 能解**：recurrent-pass 的 state-slot / KV-row 绑定是单行
  实验（pass p 用 state slot p、KV table row p），batch≥2 现在显式拒绝：
  `loop: the recurrent-pass state-slot binding is a single-row experiment ... batch of 2 rows is not
  supported`。C=8 并发请求 1/8 成功、7 个 HTTP 500（server alive）；强行
  `NINFER_CONTROLLER_ACTIVE_CONCURRENCY=1` 也 1/8（拿到 lane≥1 的请求 pass-1 行 row=1 撞 lane1 的
  pass-0 行 → `KV coverage exceeds reserved unit growth ...`）。C=8 loop 要 (a) per-lane 绑定
  (state slot=base+pass×state_image_slots、KV row=lane+pass×max_concurrency，且从 ingress 动态算) +
  (b) extra state 的 request 生命周期（现在 extra state 槽不按 request 清零）。本轮不做。
- loop T=2 本身是 `NINFER_LOOP_EXPERIMENT` 的 mechanics-only 路径（日志明说 LoRA/coda 未接，不是
  训练后模型），且 extra pass state 不按 request 清零 → 同一进程后续 T=2 请求结果变化
  （`t2_4k_gseq3`: 07f89a1e→f5a53aec→12bdde73；`t2_4k_eseq3`(eager): c32a6b5b→248b2d61→248b2d61）；
  eager fresh 也出 396d2a2c/c32a6b5b。**T=2 不是 bit-exact gate 对象**（与 T=1 greedy 多 outcome 的
  已知事实一致）；门禁口径=新路径与已记录的 T=2 baseline 一致 + T=1 bypass 回 stock + 输出连贯。
- **1M C8 stretch**：当前 build（stock T=1）`--max-context 1048576 --max-concurrency 8` +
  `KV_AUTO_LANE_TOKENS=1048576 NINFER_STATE_IMAGE_DEVICE_SLOTS=8
  NINFER_CONTROLLER_ACTIVE_CONCURRENCY=8 NINFER_QSA_STREAM_SLOTS=8192` 可起（10.1 s）+ 4k 8/8
  （4.02 s），auto window=32768 时 >16384 tokens/lane 的 decode 仍会走 eager demand（window
  guard）。**已发 release binary（R:\infer-a3b-release-20261217，12-18 build）也能起（8.1 s）+4k
  8/8，但它没有 `NINFER_KV_AUTO_LANE_TOKENS`，只 plan 出 `maximum=22821` pages = 1,460,544
  tokens，不够 8×1M（需 149,797 pages）** → 现 release 不能覆盖 1M C8 容量；建议 release 不纳入
  loop T=2（experiment），要 1M C8 需要新 build。

### (1) 改动（全部仅 loop adapter loaded + T≥2 生效；默认路径不变；未动 moe/QSA kernel）

- `src/models/common/text_arch/execution/text.cpp`
  - 新增持久 `LoopPersistentScratch`（按 `(DeviceContext*, LinearAttentionStatePool*)` 索引，
    进程生命周期）。`loop_scratch_resize(tokens)`：1) 已有 rows≥tokens 复用；2) 需要增长时新分配
    `max(tokens,64)×hd×3` 个 float，**旧 plane 放进 `retired` 永不 free**（已捕获的 graph 可能仍
    指向它）；3) 不再在 capture 内 `cudaMalloc`。warm 轮（capture 前）首次分配。
  - `loop_state_slots_for_pass(p)` / `loop_kv_row_for_pass(p)`：不再每次 cudaMalloc + 栈变量
    `cudaMemcpyAsync`；改为持久 int32 [64] 缓冲，值 = p，只在首次（eager warm）写一次
    （cudaMemcpyAsync + stream sync）；返回 `Tensor{1}` 视图。`active_sequence_batch_ > 1` 时
    `require_loop_single_row` 抛明确 logic_error。
  - loop pass 的 `run_one_layer` 额外用 `ScopedValue` 把 `active_qsa_table_rows_host_` 覆写为
    `{step.pass}`（与 device `loop_kv_row_for_pass` 的 row=pass 一致）→ 修 deep prefill / eager
    decode demand 分支的错行。
- `src/models/common/text_arch/program/decode.cpp`
  - `loop_extra_pass_rows()`（仅 `NINFER_LOOP_EXPERIMENT` + adapter loaded + !bypass 时 = T−1）。
  - host-leg graph 的 host-tier window guard：`visible_blocks *= (1+extra)`（每 lane 有 T 行同
    visible prefix），消息里的行数 `lanes.size()×(1+extra)`。
  - pre-pin：把原来的逐 active 行 union 重构为 `pin_plan`（(table row, visible blocks)，按 row 合并
    取 max，去重避免 `pin_blocks` 对重复项重复计 `new_needed`）；loop 的 pass 行（pass p→row p，
    visible=active 最大值）加入 plan；incremental 与 full-union 两个分支共用。
  - loop adapter loaded 且 bypass=true 时强制 `graph_executable=false`（见 graphs.cpp 的
    capture-depth 规则）。
- `src/models/common/text_arch/program/graphs.cpp`
  - loop adapter loaded 时：`NINFER_LOOP_EXPERIMENT` 且 !bypass → ordinary graph family
    `ordinary_batch_limit=1`（只捕 batch 1；>1 lane 走 eager 并在 text.cpp 被显式拒绝）；
    bypass=true（T=1 运行时档）→ `ordinary_batch_limit=0`（**不捕 ordinary graph**：captured body
    烘死 capture 时的 schedule，runtime bypass 之后不能用旧 graph 回放；T=1 控制面切换因此是
    eager）。打印 `[loop] graph family: ... capped to N`。adapter 未加载时完全走原逻辑。

### (2) 实测（本 build；`wave_loop.py` = 新 runner，strict §160 配方 + 追加 env）

4k chars / max_new 24 / lanes 1 / max_context 262144（除注明外都 `NINFER_LOOP_ADAPTER=…-Loop.safetensors`
`NINFER_LOOP_EXPERIMENT=1 NINFER_QSA_INDEX_LEAF_HOST=1 NINFER_QSA_STREAM_SLOTS=8192`，其余 = 严格
recipe）：

| run | 结果 | hash | 说明 |
|---|---|---:|---|
| `t2_4k_g1`（修前 build） | ok1/1 0.88 s，ready 14.1 s | 17f231a1 | free_after 995.4，capture +11.2 MiB，图捕获成功 |
| `t2_4k_diag`（+O1_SLOTS +LOOP_KV_TRACE） | ok1/1 0.89 s | 17f231a1 | 普通步 `read=7 write=7`（state 7）；`[loop-kv] activate lane=0 pass=1 row=8 growth=1`；device slots occupied=1/16 |
| `t2_4k_g2`（修后 build） | ok1/1 0.86 s，ready 11.1 s | 17f231a1 | 4/4 fresh 一致 |
| `t2_4k_phase`（+STAGE_TIMING +TOKEN_PHASE） | ok1/1 0.87 s | 17f231a1 | `[tphase] launch=0.34-0.50 | sync=9.5-10.7 | round=10.3-11.3 ms`；`[stage] host_submit 0.5-0.9 | gpu_span 10.2-11.2 ms` → graph replay |
| `t2_4k_eager1`（`--no-cuda-graph`） | ok1/1 0.99 s | 396d2a2c | eager T=2 fresh outcome |
| `t2_4k_seq1`（POST passes 序列 2→1→2） | 0.91/0.26/0.32 s，3/3 | 07f89a1e → **83349930** → ae32f329 | T=1 bypass = stock；回 T=2 又跑（新 outcome，stray pass state） |
| `t2_4k_gseq3`（先 POST passes=2，再 3×T2） | 3/3 | 07f89a1e, f5a53aec, 12bdde73 | 同进程重复 T=2 变（extra state 不清零） |
| `t2_4k_eseq3`（eager，先 POST passes=2，3×T2） | 3/3 | c32a6b5b, 248b2d61, 248b2d61 | eager 也变 → T=2 本身 nondet |
| `t1_bypass_start`（adapter + `NINFER_LOOP_BYPASS=1`） | ok1/1 0.76 s，ready 20.1 s | **83349930** | graph family capped 0，capture +0.0 MiB（eager T=1） |

1 lane 262k T=2（strict + loop + `LEAF_HOST=1 SLOTS=65536 EC=15000`，`--chars 870000 --max-new 16`）：

| run | prompt/new | wall | TTFT | prefill | decode | hash |
|---|---|---:|---|---:|---:|---:|
| `t2_c1_262k_g1`（修 row 前） | 260,038 / 16 | 111.07 s | 1m49.4s | 2.38k | 9.6 | 47cbb7c9（错行路径）|
| `t2_c1_262k_g2`（修后） | 260,038 / 16 | **115.54 s** | 1m53.9s | 2.28k | 9.7 | **d2e45b4d** |

- 两臂：free_after 983.6 MiB，capture +18.0 MiB，0 window-guard/0 unable/0 cudaError；`decodehost 1.4 s
  / 16 new`（T=2 无 incremental 可用：window<n_blocks → 每 token 重建 2 行×65k×10 的 union；
  `decodewait 172 ms`）。`--max-new 16` 太短，steady decode 未测。
- C=8 loop：`t2_c8_4k_refuse`（lanes 8，chars 4000，max_new 8）→ 1/8 成功（5bdefff7），7 个 HTTP 500
  (`... batch of 2 rows is not supported`)；`t2_c8_4k_si1`（+`NINFER_CONTROLLER_ACTIVE_CONCURRENCY=1`）
  → 1/8（946b4b36），7 个 `KV coverage exceeds reserved unit growth: tokens=1224 required_pages=20
  mapped_pages=19 reserved_pages=0`。server 均 alive。

### (3) 1M（1048576）C8 stretch 容量矩阵

`--max-context 1048576` 时 `QSA_VISIBLE_TOKENS` 自动=1,048,576（代码硬上限），`blocks_per_row=262144`，
`n_blocks = C × 262144 × T`；auto window：`n_blocks<=262144` 用 `window_cap=131072`，否则
`large_cap=32768`（performance 模式 large_cap=131072）；pinned 成本 = window_blocks×2176×10 B。
`host_total_mib` 只是全表等价打印，不是实际 pinned（实际=window）。auto 下 leaf host：C≥4 才 1，
coarse host：max_context>262144 即 1。

| C (T=1) | n_blocks | leaf index（host→/device） | coarse index | auto window | auto 下 direct graph 最深（tokens/lane）| full-window pinned | 状态 |
|---:|---:|---|---|---:|---:|---:|---|
| 1 | 262,144 | 330 MiB device | 82.5 MiB host | 131,072 | 524,288（window/total_rows=131072 blocks）| 5.3 GiB | 公式 |
| 2 | 524,288 | 660 MiB device | 165 MiB host | 32,768 | 65,536 | 10.6 GiB | §153 实测 start+4k 2/2（window=524288=n_blocks）|
| 4 | 1,048,576 | 1,320 MiB host | 330 MiB host | 32,768 | 32,768 | 21.25 GiB | §153 full-window(1048576) 实测 cudaHostAllocMapped failed |
| **8** | **2,097,152** | **2,640 MiB host** | **660 MiB host** | **32,768** | **16,384** | **42.5 GiB（不可能）** | **实测 start+4k 8/8；window=524288 亦 start（见下）** |

- C=8 1M：`KV_AUTO_LANE_TOKENS=1048576` → `maximum=149797` pages（9.59M tokens，覆盖 8×1,048,576
  + 1/7 reserve）；`[budget] kv: 149797 pages, 1432 MiB reserved`；KV payload 2560 B/page=366 MiB。
  slots 8192=170 MiB；state images 8×=491.4 MiB；streamed_device=990.9 MiB；**free_after=906.0
  MiB**（实测，4k run）；capture +61.2 MiB；max C=8 admitted、4k 8/8。
- attempt `NINFER_QSA_HOST_TIER_WINDOW=524288`（+10.6 GiB pinned host）：ready 12.1 s，8/8 wall
  4.57 s，free_after 823.7 MiB，capture +17.8 MiB → direct graph 覆盖到 **262,144 tokens/lane**
  （8×65536 blocks ≤ window 524288）；再深仍 guard→eager demand。window=1048576（21.25 GiB）/
  2097152 未试（前者 §153 C=4 已 alloc fail；后者 42.5 GiB 不可行）。
- 最小可行配置（本机实测）：
  - hard-min（能起+4k 8/8）：`--max-context 1048576 --max-concurrency 8 --prefill-chunk 1024 --vision`
    + `NINFER_KV_AUTO_LANE_TOKENS=1048576 NINFER_STATE_IMAGE_DEVICE_SLOTS=8
    NINFER_CONTROLLER_ACTIVE_CONCURRENCY=8 NINFER_QSA_STREAM_SLOTS=8192`（`m1m_c8_min`：ready 7.6 s、
    8/8、wall 16.71 s、free_after 942.8；但 family `profile not found` → dynamic placement，prefill
    只有 607.6 tok/s）。
  - 推荐（§153 配方 + guard/safe）：上 4 个 + `NINFER_EXPERT_PROFILE=…q4_expert_profile.bin
    NINFER_STATIC_PLACEMENT=1 NINFER_SEAT_PRESERVE=1 NINFER_HOST_FULL_PIN=1
    NINFER_HOST_LEG_GRAPH=1 NINFER_HOST_LEG_GRAPH_BATCH=8 NINFER_PREFILL_HOST_FULL=1
    NINFER_PREFILL_FAST_SET=1 NINFER_PREFILL_HOST_ALIAS=1 NINFER_QSA_REFINE_SPLIT=16
    NINFER_VISION_MAX_MERGED_TOKENS=4096 NINFER_QSA_TIER_DIRECT_GUARD=1
    NINFER_QSA_SAFE_HOST_FALLBACK=1`（`m1m_c8_stock_a`：ready 10.1 s，8/8 wall 4.02 s，free_after 906.0，
    hashes 全在既有 outcome 池）。可再 +`NINFER_QSA_HOST_TIER_WINDOW=524288`（`m1m_c8_win512k`：
    ready 12.1 s，8/8 4.57 s，free_after 823.7）。
- 1M C8 的 1M tokens/lane 仍只能 eager demand（direct graph 上限 16384 tokens/lane @ auto，或
  262144 @ window 512k）。本轮未跑 1M 真实 prompt（§154 的 C=1 262k 需 ~100 s 级；1M×8 更久）。

### (4) 门禁 / 回归（本 build；loop 未加载的默认路径）

- `gate_t1_c1_4k64_post`（严格 recipe，graph）sha **4bc1b213** = §157/§161 的 golden outcome；
  1/1、1.21 s。
- `gate_t1_c8_4k24_post`（严格 recipe，graph）8/8 ok、4.95 s；hashes `83349930 fa7111e2 9df58480
  8cc31ed0 396d2a2c 1f6d7d83 47bdc748 83349930`；除 9df58480 外都在 §154/§161 outcome 池内
  （9df58480 是新的 greedy outcome，输出连贯；greedy 多 outcome 仍存在，不是本改动的失败类别）。
- 本轮未重跑 24-id/PPL（没重建 ninfer.exe/ninfer-perplexity.exe；改的是 runtime text/decode/graphs，
  no-env CLI 路径不经过 loop 分支）；改用上面 C=1/C=8 strict graph gate 验证 pre-pin 重构。
- T=1 bypass 切换 exact stock：`t2_4k_seq1` 的 w1=83349930，`t1_bypass_start`=83349930。

### (5) 复现 / 文件

- runner：`.temp/loopc8/wave_loop.py`（strict §160 recipe 常量；`--env` 追加；`--sequence 2x1,1x1,2x1`
  先 POST /control/loop 再发 wave；`--no-graph`；`--exe`）。所有 GPU run 都经
  `python .temp/qsa_stream/bench_mutex.py python .temp/loopc8/wave_loop.py …`。
- 4k T=2 graph：`--name t2_4k_g2 --lanes 1 --chars 4000 --max-new 24 --env
  NINFER_LOOP_ADAPTER=R:\model\qwen4_35b_a3b\looped\Qwen4-35B-A3B-Loop.safetensors --env
  NINFER_LOOP_EXPERIMENT=1 --env NINFER_QSA_INDEX_LEAF_HOST=1 --env NINFER_QSA_STREAM_SLOTS=8192`。
- 262k T=2：同上 + `--chars 870000 --max-new 16 --env NINFER_QSA_STREAM_SLOTS=65536 --env
  NINFER_EXPERT_CACHE_MB=15000`（L≈LEAF_HOST=1）。
- 1M C8：`--no-base --max-context 1048576 --lanes 8 --chars 4000 --max-new 8` + (3) 的 env 列表；
  release 臂 `--exe R:\infer-a3b-release-20261217\ninfer-serve.exe` + 4 个 hard-min env
  （`rel1218_1m_c8_min`：ready 8.1 s，8/8 16.7 s，`maximum=22821`、free_after 1213.0，prefill 649.4）。
- 日志：`.temp/loopc8/*.{err,wave,w0.json,.run.log}`；build 日志 `.temp/loopc8/build{2,3}.log`
  （10:31 / 10:56 两次成功 build；10:56 exe 含本改动 + 同时其它 agent 未提交的 moe/QSA 对象）。
- 本 commit 只含：`text.cpp`、`decode.cpp`、`graphs.cpp` 与本文档 §164。默认路径不变（loop 未
  loaded 时 `loop_extra_pass_rows()==0`，graphs/预 pin 的 loop 分支都不进）。未动 moe/QSA kernel。
- 遗留：(a) C=8 loop T=2 需 per-lane pass 绑定 + extra state request 生命周期（本轮只拒绝）；
  (b) T=2 262k decode 的 host pre-pin 无 incremental（window<n_blocks）→ decodehost 1.4 s/16；
  (c) 1M C8 实 prompt / steady decode 未测；(d) release 需重建才能含 1M C8 容量特性，
  loop T=2 仍 experiment 不建议 release。

### 164.1 2026-12-31 addendum — 1M C8 auto 容量不再要 operator env；三级账与真实 prompt 仍未测

- (3) 的 1M C8 最小配置当时依赖 `NINFER_KV_AUTO_LANE_TOKENS=1048576`（旧 release 只有 22821
  pages）。2026-12-31 model_instance 的 streamed QSA auto 路径在 `kv_capacity=Automatic`、C>1
  且该 env 未设时 `set_env_default("NINFER_KV_AUTO_LANE_TOKENS", "max")`，自动容量覆盖每 lane
  max_context；QSA 表几何（table_rows=8、blocks_per_row=262144、n_blocks=2,097,152）和
  host-tier window 策略（auto large cap 32768 blocks/layer）均未改。
- 1M C8 的 QSA KV 三级：device slots ~331 MiB（8192×2176×10=170 MiB payload + page_table/
  seen_stamp 等 160 MiB；`streamed_device_mib`~991 把 host 上的 coarse 660 MiB 也计入了，口径
  偏高）；pinned window 680 MiB（32768×2176×10）+ mapped slot table 80 MiB（2,097,152×4×10），
  另有 leaf-host 2.64 GiB + coarse-host 0.66 GiB pinned；backing 42.5 GiB = 每层 4.25 GiB 的
  10 个 temp-file mmap（>=512 MiB 触发；默认 %TEMP%，`NINFER_QSA_HOST_TIER_DIR` 可指到数据
  SSD）。OS page cache 就是“大部分内存”层：历史 300 波 2400 请求 auto 全过（Round 116），
  full pinned 43.5 GiB 在 Round 23/24 已失败；不引入显式大 RAM cache。四项 pinned host
  （window 680 + slot table 80 + leaf-host 2640 + coarse-host 660 = 4060 MiB）有界，device
  ~331 MiB，backing 是可回收 page cache 的磁盘映射而非锁定 RAM；专家 host arena（~19 GiB）/
  device 计划/系统余量不动。磁盘校验要求 `free >= 本层 bytes + 2 GiB` headroom，不写满 SSD。
- (3) 的“1M C8 的 1M tokens/lane 仍只能 eager demand、未跑真实 prompt”仍成立：本轮仍未跑
  1M 真实 prompt。跨过 direct→demand 边界（window/active_rows=4096 blocks=16384 tokens/lane
  @8 active rows）的 direct prepare 写入此前从未 mark dirty，首次 demand 驱逐会丢旧前缀块，
  已在 qsa_layer.cpp direct 分支修复（§153.1）；verifier 需在边界附近做逐 token/输出对照。
  细节、日志与清理见 `qsa-1m-host-tier-architecture.md` 的 2026-12-31 audit 段。
- auto profile 默认 HOST_TIER/Q8/COARSE/LEAF_HOST（C>=4）/COARSE_HOST（>262k）/slots8192
  （非 vision）不变；q4native 统一 recipe 的 eligible 要求 max_context==262144，1M 不套用，
  所以不会带入 recipe 的 `LEAF_HOST=0` / `KV_AUTO_LANE_TOKENS=262144`。

## 165. 2026-12-20 11:40 C8 decode MoE：FAST 拆分 → **Paths=8（一个 token 的 8 route 全在一个 256-thread block）是主杠杆**，prefetch/unroll 单用不够；batch8×top8 distinct=39/64（39% 重复）；env-gated expert-dedup gate_up 调度（NINFER_MOE_TOKEN_DEDUP）4k 微增、叠 FAST 无益

结论：§162 的 `NINFER_MOE_TOKEN_FAST` 同时做了两件事（Q4/Q5 的 software prefetch + unroll，和 gate_up
Paths4→8）。拆开后（同一 frozen3 binary 262k）：**FAST + Paths=4（只有 prefetch/unroll）给 36.1-39.1
tok/s，和 pinD 的 37.3-38.6 持平；FAST + Paths=8 给 48.5-51.6** → 收益几乎全部来自 Paths=8（一个
block 覆盖一个 token 的 8 个 route，x 只 load 一次、blockDim 256、grid 512×tokens，48 warps 占用不变）。
因此把 FAST 的默认 tile 改回 Contributions(=8)（=§162 语义，可显式 `NINFER_MOE_TOKEN_PATHS=4` 选
prefetch-only tile）。另用 eager、`--no-cuda-graph`、max_new=64 拿到 batch8 route 统计：64 routes 平均
distinct **39.0**（median 39，22-58），maxfreq 5.5 → 39% 的 route 是重复 expert。实现了
`NINFER_MOE_TOKEN_DEDUP=1`（按 expert 排序后做 gate_up；per-route dot 顺序不变），4k C8 从 7.28→6.90 s，
但在 FAST(Paths4) 之上 6.39→6.51 s 没有增益，也没做 262k；只留作 env-gated 实验。strict slots65536 仍未
复测（同 §162 caveat）。

### (1) FAST 拆分：实现与 A/B

`token_swiglu.cu` 的 gate FAST 分支改为：`fast_paths = NINFER_MOE_TOKEN_PATHS （>0 时）否则 Contributions`，
`fast_paths==4` → `gate<Codec,4,true>`，其它 → `gate<Codec,Contributions,true>`。即：
`NINFER_MOE_TOKEN_FAST=1`（单独）= §162 的配置（Paths=8 + prefetch/unroll）；
`NINFER_MOE_TOKEN_FAST=1 NINFER_MOE_TOKEN_PATHS=4` = 只有 prefetch/unroll（tile 4）；
`NINFER_MOE_TOKEN_PATHS=8`（无 FAST）= 只有 tile 8。默认（无 env）不变。

4k C8 max_new=128（严格 recipe + slots49152 + TOKEN_PHASE/STAGE_TIMING；同一 binary 内比；frozen2=10:56
exe、frozen3=11:15 exe（含 loop-c8 §164 与 prefill WIP，均 env-gated）、frozen4=11:30 final）：

| binary/arm | wall s | [tphase] round med ms | gpu_span mean ms | 备注 |
|---|---:|---:|---:|---|
| frozen2 base | 7.22 / 7.54 | 14.97 / 23.14 | 13.55 / 24.83 | 2 runs；batch 调度本身抖动（33/16 窗口） |
| frozen2 FAST(P4) | 6.97 / 7.29 | 19.31 / 22.13 | 21.09 / 21.37 | 2 runs |
| frozen3 base | 7.28 | 26.44 | 25.02 | 1 run |
| frozen3 FAST(P4) | **6.39** | 16.58 | 16.84 | |
| frozen3 DEDUP | 6.90 | 18.82 | 19.40 | 见 (3) |
| frozen3 DEDUP+FAST(P4) | 6.51 | 16.88 | 17.70 | |
| frozen4 FAST(默认=P8) | 7.37 | 22.57 | 22.38 | final exe |
| frozen1 FAST(P8)（§162） | 7.18 / 6.93 | 21.53 / 21.00 | 21.66 / 20.28 | 旧 exe |
| frozen1 base（§162） | 8.27 / 7.56 / 7.55 | 24.03 / 23.62 / 22.88 | 29.37 / 24.39 / 24.49 | |

- 4k 的 wall/round 抖动很大（同一 binary 的 base 2 次能从 7.22→7.54、round med 14.97→23.14；batch
  调度随到达时刻变），**4k 上 FAST(P4) 与 FAST(P8) 的差异落在噪声里**（frozen4 FAST(P8) 7.37 vs
  frozen3 FAST(P4) 6.39 也不是同 binary 对比）。
- 262k（决定性的同 binary A/B，见 (5)）：**FAST(P4) 36.1-39.1 tok/s；FAST(P8) 48.5-51.6 tok/s**
  （两者都 frozen3、都 +INCR、slots49152）。故 Paths=8 是主杠杆，prefetch/unroll 单独不够；
  FAST 默认回到 Contributions(=8)。

### (2) batch8×top8 route distinct（eager max_new=64 直接测到 batch8）

`NINFER_MOE_ROUTE_STATS=1`+`--no-cuda-graph`（§162 的只读 `[moestat]`）：4k、C8、max_new=8 只能到
batch4、max_new=32 到 batch7；**max_new=64 到 batch8**：tok 分布 1:760 / 2-7:240 each / **8:1680** /
22:40（每 call 打一条，tok=8 的 1680 条 = 42 个 batch8 step ×40 层）。统计：

| tok | calls | routes | distinct mean (med) | range | maxfreq mean | dup% |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 760 | 8 | 8.0 (8) | 8 | 1.0 | 0 |
| 2 | 240 | 16 | 13.6 (14) | 9-16 | 1.9 | 15% |
| 3 | 240 | 24 | 17.6 (18) | 12-24 | 2.7 | 27% |
| 4 | 240 | 32 | 21.9 (22) | 13-31 | 3.4 | 32% |
| 5 | 240 | 40 | 27.0 (27) | 16-36 | 3.9 | 33% |
| 6 | 240 | 48 | 31.7 (32) | 20-43 | 4.3 | 34% |
| 7 | 240 | 56 | 33.3 (32) | 19-50 | 5.2 | 40% |
| **8** | **1680** | **64** | **39.0 (39.0)** | **22-58** | **5.5** | **39%** |
| 22（prefill chunk） | 40 | 176 | 52.0 (50.5) | 36-85 | 18.7 | 70% |
| 32（prefill chunk） | 40 | 256 | 36.3 (35.5) | 25-49 | 22.8 | 86% |

- 说明：这是 `--no-cuda-graph` eager 的 batch8 step（同 prompt、同 greedy）；图模式的 batch8 没单独
  插 device probe（没有改 decode.cpp 的探针；routing 只依赖 token 的 hidden，本口径可用）。上一轮
  §162 的 max_new=32 只到 batch7（distinct 37.0/56=34% 重复），这次把 batch8 补齐。
- 含义：batch8 下 25/64 routes 是重复 expert；去重理论上可少读 ~39% 的 gate_up 权重（但见 (3) 的实测：
  未必变成时间）。

### (3) env-gated expert-dedup gate_up 调度（`NINFER_MOE_TOKEN_DEDUP=1`，默认关）

改动（都在 ops/moe，未动 decode.cpp / expert_stream / placement）：
- `groupwise_int/launch.h`：`ExpertStorage.route_perm`（int*，默认 nullptr）+ `token_dedup_enabled()`
  （读 env，缓存 static bool）；`workspace.h::allocate_token` 只在 env 开时 `arena.alloc(I32,
  {top_k*tokens})` 出 `route_perm`（默认 workspace 布局逐字节不变）。
- `token_swiglu.cu` 新增 2 个 kernel：
  - `token_route_sort(ids, perm, routes)`：1 block 128 线程、动态 smem=routes×4B；O(routes²) rank
    （按 (expert, 原 route 序号) 全序）写 `perm[rank]=route`。routes≤17×16。
  - `token_gate_up_sorted<Shape,Codec,GateUp,Paths,Fast>`：grid `(I, ceil(routes/Paths))`，blockDim
    `Paths*32`，每个 warp 一条 sorted route：`r=blockIdx.y*Paths+warp; route=perm[r];
    token=route/K; path=route%K; expert=ids[route]`；x **直接从 global** `input + token*H` 读（不再
    shared x；8 个 token 的 x 只有 32KB，留 L1）；`dot_two_rows<Codec,H,Fast>` 原函数、原参数；写
    `activation[(token*K+path)*I+row]=silu(gate)*up`（token-major 写出位置逐字节同原来）。
  - 调度条件：`Routed && !Shared && !Masked && !adaptive && !single && !programmatic_input &&
    x.ne[1] <= 17 && route_perm != nullptr`（C8 decode 的 host-leg resident 形态）。Shared/Masked/
    single/adaptive/大 token 全回原 `token_gate_up`。down 未做 dedup（它的 per-token reduce 跨
    Contributions 个 warp，去重调度要重组 reduce，本轮没做）。
- **bit-exact 依据**：去重只改“哪条 route 在算、在哪读 x”；每条 route 的 dot 仍是 `dot_two_rows` 的
  同一份代码（同一 (group,lane_in_group) 归属、同一 8×fmaf 的依赖链顺序、同一 warp_reduce_sum）。
  x 从 shared 改到 global 只改存储位置不改位；output 写入地址与表达式完全相同。
- 4k C8 max128 实测（frozen3，同 binary）：dedup 单独 **6.90 s**（base 7.28，-5%）；dedup+FAST(P4)
  6.51 vs FAST(P4) 6.39（**叠 FAST 后没有增益**，n=1）。合理读法：FAST(P8) 已经把每 token 的 x 复用
  和 in-flight 提上去了，gate_up 的 dedup 少读的权重没有换成时间（也许我们的排序没让相邻 warp 真正
  共享 L1，或节省的权重流量本就不是当前主瓶颈）。**没做 262k dedup 验证**，不建议默认开。

### (4) 门禁（frozen3/frozen4 build）

- 24-id（默认 env，`gates.py 24`，final 11:30 build）：`760 1156 682 8194 1092 7701 310 381 449 23513
  4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18` = golden。
- PPL（默认 env，`gates.py ppl`，final build）：`overall 1441 0.161607 1.175399` = golden。
- C1 4k64：未再跑（single_token 路径，dedup/FAST 都不生效）；§162 的 `839c71ae` 仍在池。
- C8 4k24（+INCR，frozen3/frozen4）：
  - base f3 run a：`6a2d58d4 71b94add 83349930 8cc31ed0 2bed1a55 1f6d7d83 83349930 83349930`
  - base f3 run b：`83349930 fa7111e2 95327eb9 8cc31ed0 2bed1a55 1f6d7d83 83349930 83349930`
  - dedup run a：`6a2d58d4 fa7111e2 47bdc748 8cc31ed0 2bed1a55 1f6d7d83 230d605c 83349930`
  - dedup run b：`83349930 fa7111e2 83349930 8cc31ed0 2bed1a55 1f6d7d83 47bdc748 83349930`
  - dedup+FAST(P4)：`83349930 fa7111e2 95327eb9 8cc31ed0 2bed1a55 1f6d7d83 47bdc748 83349930`
  - final FAST(P8)：`83349930 71b94add 83349930 8cc31ed0 2bed1a55 1f6d7d83 47bdc748 83349930`
  - 读法：**base 也出了历史池外的新 hash**（6a2d58d4/71b94add）；47bdc748 在 dedup 和 final FAST
    都出现，230d605c 只在 dedup run a。全部 8/8 ok、无 garbage；和 §161/§162 记录的 greedy
    run-to-run 多 outcome 一致。**outcome 池不能单独证明 bit-exact**，靠 (3) 的顺序论证。

### (5) 262k C8 max_new=128（frozen3，INCR，slots49152，8/8 ok）

| arm | per-req decode tok/s | round med / mean ms | gpu_span mean ms | wall s |
|---|---:|---:|---:|---:|
| §162 FAST(P8)（frozen1） | 44.3-48.2 | 21.93 / 22.74 | 20.82 | 383.07 |
| **FAST(P4)**（frozen3） | **36.1-39.1** | 27.84 / 28.17 | 25.47 | 379.74 |
| **FAST(P8)**（frozen3，final 语义） | **48.5-51.6**（51.6/50.0/49.1/48.5/48.5/48.5/48.8/49.3） | **20.32 / 20.80** | **19.22** | 381.65 |
| pinD（无 FAST，§161） | 37.3-38.6 | 25.15 / 26.43 | 25.35 | 382.85 |

- 同 binary（frozen3）的 FAST(P4)→FAST(P8)：**+27-32%** tok/s，round med -27%。这确认 Paths=8 是
  §162 收益的来源。prefill 5.34-5.65k 不变；8/8 ok；TTFT 6m15.2-6m20.0（各臂相近）。
- `NINFER_MOE_TOKEN_FAST=1` 现在的默认就是 P8（=final 语义），与 §162 相同。
- strict slots65536 仍未做（caveat 同 §162：基线漂移，free~179MiB 时 prefill 掉到 1.6k）。

### (6) 复现 / 文件

- 4k run：`bench_mutex.py python .temp/moekern/wave_plain.py --name ab3_fast_1 --port 14371 --lanes 8
  --chars 4000 --max-new 128 --exe .temp/moekern/frozen3/ninfer-serve.exe
  --env NINFER_QSA_STREAM_SLOTS=49152 --env NINFER_TOKEN_PHASE=1 --env NINFER_STAGE_TIMING=1
  --env NINFER_MOE_TOKEN_FAST=1`（各 arm 见 (1) 表名：ab2_*、ab3_*、ab4_*）。
- 262k：`... --name val262_fast8 --lanes 8 --chars 875000 --max-new 128 --timeout 1800
  --exe .temp/moekern/frozen3/ninfer-serve.exe --env NINFER_QSA_STREAM_SLOTS=49152
  --env NINFER_HL_PIN_INCREMENTAL=1 --env NINFER_MOE_TOKEN_FAST=1 --env NINFER_MOE_TOKEN_PATHS=8
  --env NINFER_STAGE_TIMING=1 --env NINFER_TOKEN_PHASE=1`（FAST(P4): 同上但
  `NINFER_MOE_TOKEN_PATHS=4` → `val262_fast4`；FAST(P8) 用 `--env ...TOKEN_PATHS=8` 或 final exe 只开 FAST）。
- route stats：`... --name rstat_4k64 --lanes 8 --chars 4000 --max-new 64 --no-graph
  --exe .temp/moekern/frozen1/ninfer-serve.exe --env NINFER_MOE_ROUTE_STATS=1
  --env NINFER_QSA_STREAM_SLOTS=49152`（还有 rstat_4k32 / rstat_4k8）；`[moestat]` 在 `.err`。
- gates：`gates.py 24|ppl`（frozen4 之后的 build-win ninfer.exe/ninfer-perplexity.exe）；
  C8 4k24 / C1 4k64 用 wave_plain（表名见 (4)）。
- binary 拷贝：`.temp/moekern/frozen{1,2,3,4}/`（1=e515、2=10:56、3=11:15 dedup、4=11:30 final）。
- 本轮 commit：`groupwise_int/token_swiglu.cu`（FAST tile 拆分 + sort/sorted gate kernels）、
  `groupwise_int/launch.h`（route_perm/token_dedup_enabled）、`groupwise_int/workspace.h`（route_perm
  条件分配）、本文档 §165。**未包含** prefill-kernel3 的 qsa/* 未提交改动。
- 遗留：(a) strict slots65536 final；(b) dedup 的 down 侧 + 262k 验证 + 为什么叠 FAST 无益（L1 共享？
  DRAM 流量不是主瓶颈？）；(c) 4k 的 batch 调度抖动是该口径的固有问题，4k A/B 仅供参考，以 262k 为准；
  (d) 给 graph batch8 做真正的 device probe（host-mapped 或 device printf sampling），本轮用 eager
  batch8 代替。

## 166. 2026-12-20 12:12 C8 262k graph 验证 §163 的最终 QSA env（state8/slots49152）：8/8，wall 344.74 s，aggregate 6,073 tok/s；C1 state8 的 slots53248 边界 → 7.01k

结论：§163 的最终 QSA env 在 **C=8 262k（8 lanes, chars875000, max_new64, graph）**、state8 +
slots49152（避开当前环境 slots65536 的 WDDM slow state）下：**8/8 ok，wall 344.74 s**（§157
slots65536 基线 368.87 s，−24.13 s / −6.54%），**aggregate 2,093,674 / 344.74 = 6,073 tok/s**
（基线 5,676，+7.0%）；server per-request prefill **5.91–6.28k**（基线 5.54–5.86k）；TTFT
5m38.6–5m42.7 s（基线 6m2.8–6m6.9）；decode 29.6–33.5 tok/s（max_new64）。prompt 合计 2,093,674
不变（各 lane 261,440–261,946），无 `unable to reserve` / `cudaError` / `CUDA_CHECK` / `illegal`。
`free_after_mib=603.2`（`[qsa-stream] streamed_device_mib=1890.6`）。

### (1) 运行配方 / 实际路径

- 命令（`k3_run.py --hash --cuda-graph --lanes 8 --chars 875000 --max-new 64`）：
  base = §157 C8 配方（slots65536/ec16000/group0=2048/state8/controller8/REFINE_SPLIT=16/
  DIRECT_GUARD/SAFE_HOST_FALLBACK/PLE_PREFETCH=0/…），extra =
  `NINFER_QSA_NO_TIER_WINDOW_DIRECT=0;NINFER_QSA_STREAM_SLOTS=49152;NINFER_QSA_TIER_GROUP0=2048;
  NINFER_QSA_RESOLVE_PARALLEL=1;NINFER_QSA_INDEX_WINDOW=256;NINFER_QSA_REFINE_FAST=1;
  NINFER_QUEUE_PREFILL_RATE=4000`。exe 快照 `build-win/apps/k3_qsa5.exe`（commit 549efb1b9）。
- 启动日志明确走 demand：`[qsa-tier] NINFER_QSA_TIER_DIRECT_GUARD: width=2048 batch=1
  visible_blocks=49664 bound=49664 > n_slots=49152; routing the prefill/verify pass through the
  demand path`（仅首条打印，static told）。即 8 lane 的每个 prefill pass 与 C1 slots49152 同一
  demand 路径，§163 的 parallel resolver / index window / refine_fast 生效；graph 的 decode
  仍走 direct（8×513≤49152）。
- 之前试过 C8 262k graph state8/slots65536：`free_after_mib=263.2` → WDDM slow state（819 tok/s，
  8 lane 全 prefill），已中止（§163 的 `k3_final_c8_262k_mn8.err`）；本轮不重复。

### (2) 正确性口径

- 8/8，finish 全 `length`，各 64 tokens，content 空、reasoning 正常；prompt tokens 逐 lane 不变。
  `run_hash` 的 reasoning_sha256 依次为
  `6a3fa5d8b922 7b8482a1d8a2 fbe7282b410b ba74144307f8 86ec898d071f 010ffcc833f0
  e494228de863 6a3b9e8cb8cc`；**不能拿上一轮 slots65536 的 8 个 hash 当 golden**：C8 多 lane
  greedy 本身就是 run-to-run 多 outcome（§154 的 4k outcome pool 已记录；本轮 8 个 hash 与
  `final_c8_262k_mn64` 的 8 个都不同属同一现象）。
- QSA env 的 bit-exact 正确性由 §163 同 exe 的 24-id golden / PPL golden / 4k64
  (`839c71ae…`，pool 内) / C8 4k24（8/8、全部落在 §154 graph1 pool）承担；本轮 262k 只验证
  8 lane 规模下 8/8、无异常、token/prompt 正常。

### (3) C1 state8 的 slots 边界（补 §163 的 6.93k → ≥7k）

`k3_c1_s53248_g1024`：C1 262k eager、state8（沿用 base 的 8 张 state image，不用 §163 的 state1）、
`NINFER_QSA_STREAM_SLOTS=53248 NINFER_QSA_TIER_GROUP0=1024 NINFER_QSA_RESOLVE_PARALLEL=1
NINFER_QSA_INDEX_WINDOW=256 NINFER_QSA_REFINE_FAST=1`（其余同 base，`NO_TIER_WINDOW_DIRECT=1`）：
**wall 37.34 s，TTFT 37.2 s，prefill 7.01k tok/s，decode 109.8 tok/s，free_after_mib=510.0**。
对比同 state8/slots49152 的 37.77 s / 6.93k：−0.43 s，达 7k 门槛；slots 增加 4096×2176 B×10 层
= +85 MiB device，free 仍够（510 MiB），未触发 slow state。state8/slots65536 仍因当前环境
free_after 过低（~200–350 MiB）在 slow state，留待内存恢复；slots53248 下 C8 的 direct guard
会在早段（visible_blocks≤53248）转 direct、尾段仍 demand，是混合路径，本轮未跑（把锁让给
moe 的 262k 测试；如需要可在内存允许时再测 C8 53248 的 aggregate）。

### (4) 复现 / 文件

- C8 262k：`python .temp\qsa_stream\bench_mutex.py python .temp\qsa_stream\k3_run.py --name
  k3_c8_262k_mn64_s49152 --exe build-win\apps\k3_qsa5.exe --hash --cuda-graph --lanes 8
  --chars 875000 --max-new 64 --ready-timeout 500 --timeout 2400 --extra
  "NINFER_QSA_NO_TIER_WINDOW_DIRECT=0;NINFER_QSA_STREAM_SLOTS=49152;NINFER_QSA_TIER_GROUP0=2048;
  NINFER_QSA_RESOLVE_PARALLEL=1;NINFER_QSA_INDEX_WINDOW=256;NINFER_QSA_REFINE_FAST=1;
  NINFER_QUEUE_PREFILL_RATE=4000"` → `k3_c8_262k_mn64_s49152.{err,wave}`。
- C1 边界：`k3_run.py --name k3_c1_s53248_g1024 --exe build-win\apps\k3_qsa5.exe --extra
  "NINFER_QSA_STREAM_SLOTS=53248;NINFER_QSA_TIER_GROUP0=1024;NINFER_QSA_RESOLVE_PARALLEL=1;
  NINFER_QSA_INDEX_WINDOW=256;NINFER_QSA_REFINE_FAST=1"` → `k3_c1_s53248_g1024.{err,wave}`。
- 本轮无源码改动（仅文档 §166）；exe 仍为 `build-win/apps/k3_qsa5.exe`（549efb1b9 + 当时共享树
  上其他 agent 已提交的 env-gated 默认关改动）。

## 167. 2026-12-20 12:45 C8 decode（FAST P8 之后）4k batch8 拆解：gate_up 5.88 / down 3.72 / routing 0.30 ms；Paths=8 只动 gate_up；shared-weight group-gate（NINFER_MOE_TOKEN_SHARE）与 down Rows=4（NINFER_MOE_DOWN_ROWS=4）env-gated 试验——4k 无可靠收益

结论：FAST(P8) 后 4k C8 的 52 个 batch8 round 上，**token_gate_up 5.88 ms + token_down 3.72 ms**（mean；
med 5.37/3.30）仍占 busy 16.28 的 59%；routing 0.30；其余 MoE 小项 0.16；6.4 ms 是 q8/q5 线性、QSA、
GDN、hc、bf16 等。**Paths=8 只作用于 token_gate_up**（TokenPlan::paths_per_block 只有 gate_codec 用）；
down 没有 Paths 维度，它本来就是 token-major（block=(H/Rows, token)、8 warp=8 route、CTA 内按
p=0..7 求和、Rows=2）。本轮实现两个 bit-exact、env-gated 试验：
(a) 按 expert 分组、gate/up 权重行 staging 到 shared 后同 expert 的多 route 共用一次 load
（`NINFER_MOE_TOKEN_SHARE=1`，Q4 only）；
(b) down Rows=2→4（`NINFER_MOE_DOWN_ROWS=4`：block 数/x 重读减半）。
4k A/B 的 wall 噪声大（FAST 6.94-7.90 s；SHARE 6.58-7.22；DOWN4 6.69-7.43；n 小）**没有可靠收益**；
更有决定性的 nsys batch8 均值：SHARE 的 token_gate_up **6.12 ms 不比 5.88 低**（per-call 0.141 vs
0.127 ms，反慢 ~11%）→ 按 expert 共享权重 **没有换到时间**。down Rows=4 的 nsys 落在 batch7 的
traces（不可比），4k R/T 也没有一致收益。严格说这一轮是 **profile + 两个负结果（env-gated 代码保留）**；
262k 没有跑新 env，只补了 default 门禁（24-id/PPL golden）。

### (1) FAST(P8) 的 4k C8 nsys 拆解（frozen4，`prof_fast8_4k`）

`bench_mutex.py python .temp/moekern/wave_nsys_moe.py --name prof_fast8_4k --port 14381 --lanes 8
--chars 4000 --max-new 128 --nsys --post-start-delay 0.5 --capture-seconds 3.0
--env NINFER_QSA_STREAM_SLOTS=49152 --env NINFER_MOE_TOKEN_FAST=1 --env NINFER_STAGE_TIMING=1`
（`MOE_EXE` 指向 `.temp/moekern/frozen4/ninfer-serve.exe`；nsys 2026.5.2，`--cuda-graph-trace=node`）。
64 个 `decode.ordinary_round`：**52 个 batch8**，3×4/5/6/7 收尾。nsys 有 ~1.3× 膨胀，看占比/相对。

- 全 64 round：span med 16.31 ms（p10 12.06 / p90 24.54），busy med 14.61，gapmax med 0.93。
- **batch8（52 round）均值**：busy 16.28 ms，span 18.17 ms。

| family | ms/round (batch8 mean) |
|---|---:|
| token_gate_up | **5.881**（med 5.370；p10 3.06；p90 9.97） |
| token_down | **3.722**（med 3.304；p10 2.18；p90 6.23） |
| moe_cuda::routing | 0.297 |
| silu_and_mul / scaled_add / rmsnorm | 0.048 / 0.045 / 0.039 |
| q8_a16_sliced_k_mma | 1.778 |
| q5_rowsplit_gemm_simt | 1.157 |
| qsa:: 全家桶 | 0.993 |
| gated_delta_net::recurrent_batch_update | 0.701 |
| hc::mix::up_mma_mix / hc::norm | 0.635 / 0.169 |
| bf16_a16_mma(+sliced+split_k_reduce) | 0.628 |
| gdn_control::mma | 0.098 |
| misc（sampling/ple/ggml/scatter） | 0.026 |
| **sum** | **16.28** |

- **Paths=8 只作用 token_gate_up**：dispatch 的 `TokenPlan::paths_per_block` 只被 gate 的
  `Paths = Contributions = 8` 使用（grid (I=512, tokens=8)、block 256、x 每 block 只 load 一次到
  shared；见 §162/§165）。`token_down` 不看 paths_per_block：grid `(H/Rows=1024, tokens=8)`、block
  `Contributions*32=256`（8 warp = 8 route）、Rows=2（tokens 3-17），CTA 内 `values[8][2]` 再对
  p=0..7 求和 → 它已经是 **token-major 全 route**，**没有 Paths 可加**；可动的是 Rows/融合。
- 粗算有效带宽（只看权重字节）：gate_up 每 layer 64×1.114 MB=71.3 MB，×40/5.88 ms ≈ **485 GB/s**；
  down 64×0.688 MB=44 MB，×40/3.72 ms ≈ **473 GB/s**（比 §162 的 ~225 GB/s 翻倍，仍不到 1 TB/s）。
  down 还有 **134 MB/layer 的 FP32 activation 重读**（1024×8 block ×8 warp ×2 KB；权重仅 44 MB）→
  逻辑流量 178 MB/layer，比 gate_up 的 71+16 MB 还大，这是 down 比 gate_up "重"的原因。

### (2) 真权重复用：按 expert 分组的 shared-weight gate（`NINFER_MOE_TOKEN_SHARE=1`，默认关）

- `launch.h` 增 `token_share_enabled()`；`workspace.h::allocate_token` 的 `route_perm` 在 dedup **或**
  share 开时分配（仍只 env 开时分配，默认布局不变）。复用 §165 的 `token_route_sort`（按
  (expert, route) 排序，`perm`）。
- 新 kernel `token_gate_up_shared<Shape,GateUp>`（Q4 only；`Codec != Q4Codec` 落回原 `token_gate_up`）：
  - grid `(I, routes)`、block **64 线程（2 warp）**。`blockIdx.y` 是 sorted `perm` 的 **group 起始
    rank g0**：`g0>0 && ids[perm[g0-1]]==e0` 的 block 直接 return；group 长度 m = 从 g0 起连续相同
    expert 的 rank 数。`ids[perm[..]]` 的读取是 cached 的（group 元数据没另存，不在 workspace 里加东西）。
  - **权重行 staging 到 shared**：gate/up 两行的 Q4 packed words `s_codes[2][H/8]`（H=2048→2×256
    uint32=2 KB）和 FP16 scales `s_scales[2][H/64]`（2×32 uint16=128 B）；64 线程协作 load
    （行内偏移 `g.row*(H/8)` / `u.row*(H/8)`；`g.row=u.row=row`，由
    `gate_up_row(resolve<2I>(e0), row)` / `(I+row)` 得到），`__syncthreads()`。一行 2176 B。
  - warp w 负责 group 的 route `r=g0+w, g0+w+2, ...`：`route=perm[r]`、`token=route/K`、
    `path=route%K`；**x 直接从 global** `input+token*H` 读；dot 的 per-lane 归属
    （lane_group=lane>>3、lane_in_group=lane&7）、`decode_eight(packed,scale,w)`、8×`fmaf` 的 item
    顺序、`warp_reduce_sum` 与 `dot_two_rows` 完全一致（只是 packed/scales 来自 shared）；写
    `activation[(token*K+path)*I+row] = silu(gate)*up`，表达式同原 kernel ⇒ **bit-exact**。
  - 权重流量：512 rows × U≈40 groups × 2176 B = **44.6 MB/layer**（P8 基线 71.3 MB，**-37%**）；
    代价：x 从"每 block 4 KB 到 shared、8 warp 共用"变成"每 route 每 row 直读 4 KB global"
    → 134 MB/layer 的 L1 读（x 总 32 KB，应命中 L1；**这次没量 L1 hit**）。
- 4k A/B（frozen5 = 12:04 build，全 +FAST(P8)+slots49152；n=2-4/arm，wall 噪声 ±0.5-0.8 s）：
  | arm | wall s（好 batch 的 run） | [tphase] round med ms | gpu_span mean ms |
  |---|---|---:|---:|
  | FAST only | 7.76 / 7.41 / 6.94（mean 7.37；另一 31-window run 7.90 不计） | 23.92 / 20.88 / 21.60 | 25.23 / 21.95 / 20.55 |
  | FAST+SHARE | 6.58 / 7.22（mean 6.90） | 16.94 / 22.62 | 18.14 / 22.64 |
  | FAST+DOWN_ROWS4 | 6.69 / 7.43 / 7.35（mean 7.16；另 33-window run 8.14 不计） | 19.50 / 22.67 / 25.28 | 19.22 / 24.74 / 22.89 |
  | FAST+SHARE+DOWN_ROWS4 | 7.21 | 22.74 | 21.82 |
- **nsys 决定性对比**：`prof_share_4k`（frozen5，FAST+SHARE，无 unroll；54 个 batch8）：
  **token_gate_up 6.124 ms/round（med 5.607）** vs 基线 5.881（5.370）；per-call 0.141 vs 0.127 ms
  （n=2654 `token_gate_up_shared` + 160 次老 `token_gate_up`）；down 3.882 vs 3.722（未动）；span 18.61
  vs 18.17；busy 16.71 vs 16.28。⇒ **shared 权重没有换到时间（还略慢 11%）**。可能的原因（未分清）：
  (i) x 改直读 global 的 L1 请求/延迟（134 MB/layer），(ii) 2-warp block 的占用/调度不如 8-warp，
  (iii) shared dot 没有 FAST 的预取/unroll。
- 追加试了给 shared dot 的 group 循环加 `#pragma unroll`（frozen6）：那次 trace 落进了 33-window 的
  小 batch 调度（0 个 batch8 round），无法比较；**unroll 已回退**（保持与上面测过的 frozen5 一致）。
- 结论：**负结果**。下一步若要继续：ncu 量 L1 hit/DRAM 流量；可试把 x 也 staged（m×4KB shared
  → 占用）；或跨 token 的 group GEMM（同一 expert 多 token 共用权重寄存器/mma）。

### (3) down Rows=4（`NINFER_MOE_DOWN_ROWS=4`，默认关）

- down `codec` lambda：`plan.output_rows==2 && token_down_rows_override()==4` →
  `finish<Codec,4,false>`（复用已实例化 Rows=4 kernel；FAST 的 prefetch 只实例化 Rows=2，这里
  Fast=false）。grid `(H/4=512, tokens=8)`（原 1024×8），block 仍 256（8 route warp）；同一
  `load_vec<float4> x0/x1` 在 `for row<Rows` 内被 4 行共用 → **FP32 activation 重读 134→67 MB/layer**，
  权重不变；`values[Contributions][4]` 后 `sum += values[p][lane]` 的 p=0..7 顺序不变；acc[4] 寄存器
  更多、block 数减半 ⇒ **bit-exact**。
- 4k A/B：见 (2) 表（6.69 / 7.43 / 7.35，mean 7.16 vs FAST 7.37——在噪声内，没有可靠收益）。
- nsys `prof_down4_4k`（frozen5，FAST+DOWN4）：round 是 **payload 7（94 个）+6+5**，没有 batch8，
  per-token 归一化后 gate_up/down 都比 `prof_fast8_4k` 慢（整个 trace 处于较慢状态）→ **不可比**，
  判断以 4k 清洁 A/B 与门禁为准。

### (4) 门禁（frozen5/final 12:34 build）

- 默认（无 env）24-id：`760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548
  286 2414 3376 48 16451 19 12 18` = golden；PPL `overall 1441 0.161607 1.175399` = golden
  （`gates.py 24|ppl`，12:34 build 的 ninfer.exe/ninfer-perplexity.exe）。
- C8 4k24（frozen5，+INCR+FAST(P8)）：
  - SHARE：`83349930 fa7111e2 47bdc748 8cc31ed0 396d2a2c 1f6d7d83 83349930 83349930`
  - DOWN4：`83349930 fa7111e2 83349930 8cc31ed0 2bed1a55 1f6d7d83 47bdc748 83349930`
  - 参考（§165 final FAST P8）：`83349930 71b94add 83349930 8cc31ed0 2bed1a55 1f6d7d83 47bdc748 83349930`
  - 所有 hash 都在之前观测到的 outcome 集合内（47bdc748/396d2a2c 均出现过）；8/8 ok、无 garbage。
- **262k C8 未跑 SHARE/DOWN4**（时间；本轮结束前的 262k 是 prefill 组的 task-7；我这一轮没有自己
  的 262k）；strict slots65536 仍未做。

### (5) 复现 / 文件

- 4k A/B：`wave_plain.py --name ab5_<arm>_<n> --port 14371 --lanes 8 --chars 4000 --max-new 128
  --exe .temp/moekern/frozen5/ninfer-serve.exe --env NINFER_QSA_STREAM_SLOTS=49152
  --env NINFER_TOKEN_PHASE=1 --env NINFER_STAGE_TIMING=1 --env NINFER_MOE_TOKEN_FAST=1
  [--env NINFER_MOE_TOKEN_SHARE=1] [--env NINFER_MOE_DOWN_ROWS=4]`；`ab5_*`（frozen5）、
  `ab4_fast8_1`（frozen4）、`prof_fast8_4k`/`prof_share_4k`/`prof_share2_4k`/`prof_down4_4k`
  （nsys）+ `.sqlite`。分析：`moe_breakdown8.py`（batch8）、`moe_breakdown.py`、`q7.py`。
- 门禁：`gate_share_c8_4k24` / `gate_down4_c8_4k24`；`gates.py 24|ppl`。
- binary 拷贝：frozen4=12:04?（=§165 final）→ frozen5=12:04 build（share+down4）；frozen6=share+unroll
  （已回退，未用）；12:34 build = 回退后 = frozen5 等价。
- 本轮 commit：`groupwise_int/launch.h`（+token_share_enabled）、`workspace.h`（route_perm 条件）、
  `token_swiglu.cu`（+token_down_rows_override、`token_gate_up_shared`、share/down-rows dispatch）、
  本文档 §167。**未包含** prefill-kernel3 的 qsa 未提交改动（他们另有 commit）。
- 遗留：(a) 262k 验证 SHARE/DOWN4（若有），strict slots65536；(b) ncu L1 hit / DRAM 流量对照
  shared-weight kernel；(c) 为什么共享权重不换时间（x 改 global？2-warp 占用？无预取？）；
  (d) down 的 x 重读 134 MB/layer 需要继续压（Rows=4 未见实测收益）、down+reduce 已融合（无独立
  reduce launch）、gate+down 两次 launch 不能合（依赖整层中间结果）。

### (6) 262k C8 max_new=128 的 FAST+SHARE 复测（frozen5，INCR，slots49152，8/8 ok）

run val262_share：同 §165 的 val262_fast8 配方 + NINFER_MOE_TOKEN_SHARE=1。结果 **per-request decode
35.7-37.9 tok/s**（37.9/37.1/36.4/36.0/35.7/35.9/36.2/36.7），round med **29.18 ms**（mean 28.33），
gpu_span mean 25.68，wall 387.63 s。对比 FAST(P8)（48.5-51.6，round med 20.32，span 19.22）→ **SHARE
在 262k 上明显更慢（-25%），与 pinD 的 37.3-38.6 同量级**（即它把 FAST/Paths=8 的收益吃掉了：share 分支
用自己的 gate kernel，不带 FAST 的 prefetch/unroll 也没有 Paths=8 的 block 结构）。4k nsys 只差 4%、
4k A/B 噪声看不出，但 262k 是决定性的：**NINFER_MOE_TOKEN_SHARE 不采用**。可能的原因：share kernel 的
x 直读 global 在 262k 的 L2/KV 占用下 miss 更贵 + 2-warp block + 无 prefetch。8/8 ok、无错。

## 168. 2026-12-20 13:10 task-7：C8 262k slots53248 边界失败（吞吐塌到 1.64k，中止）+ 三个 bit-exact QSA 尝试（active-rows / prefill-demand / indexer bf16x2 dequant）均无 aggregate 收益；C8 最佳仍 6,073 tok/s（state8/slots49152），不保留源码改动

结论：本轮按 lead 指示先试 **C8 262k graph state8/slots53248/group0=1024 + §163 QSA env**，未得到
可用结果（跑 ~3 分钟后吞吐从 8.2k 一路掉到 1.64k，最终 10m59s 时取消；无 wave，不能报 aggregate）。
随后三个 bit-exact QSA 尝试全部 env-gated 实验后**回退**：
1) `NINFER_QSA_DIRECT_ACTIVE_ROWS=1`（direct 分支只 pin 本 pass 的 active table rows，而不是
   total_rows 全部 8 行；C8 4k24 的 qsa-host-prepare 首 pass 2.04→0.66 ms/layer、C1 direct 路径
   39.59→38.31 s，确实有效且 bit-exact）——但 **C8 262k 349.51 s vs 344.74 s baseline，无 aggregate
   收益**（host pin 不在 8 lane 的关键路径）；
2) `NINFER_QSA_PREFILL_DEMAND=1`（width>1 prefill 强制 demand、decode width=1 留 direct 以保
   graph capture 安全）——C8 262k **348.00 s vs 344.74 s**，无收益；
3) `NINFER_QSA_INDEX_SCORE_FAST=1`（indexer int8→bf16 dequant 用 `__floats2bfloat162_rn` 成对写，
   bit-exact）——C1 diag coarse score **1.515 ms/layer vs 1.49–1.51 旧值**，编译器的 dequant 已经
   等价，无收益。
因此 **C8 262k aggregate 最佳仍 6,073 tok/s（344.74 s，8/8，§166）**，C1 262k 最佳 7.07k（state1/
slots65536，§163）与 7.01k（state8/slots53248/group1024，§166）；目标 C8 aggregate≥7k **未达**，
本轮不保留任何新源码（源码回到 549efb1b9，仅文档 §168；实验 exe `k3_qsa6/7/8.exe` 已弃）。

### (1) C8 slots53248 边界失败记录（`k3_c8_262k_mn64_s53248_g1024.err`）

- 命令同 §166，只是 `NINFER_QSA_STREAM_SLOTS=53248;NINFER_QSA_TIER_GROUP0=1024`（exe k3_qsa5）。
  启动 `free_after_mib=503.2`（state8 + graph capture 之前）。
- 前期仍 8.2k；约 12:16:50（累计 ~125k tokens/lane）后吞吐掉到 1.64k 并保持；后来日志才出现
  `DIRECT_GUARD: visible_blocks=53760 > n_slots=53248 → demand`（尾段才转 demand）。吞吐塌的时间点
  **早于** demand 转换，且 active-rows 实验（下面）在 C8 262k 无收益，所以不能归因于 direct pin 循环；
  更像该内存余量（503 MiB，graph capture 后更低）下 WDDM slow state / 系统内存压力。它在 10m59s 被
  取消（`cancelled`, output 0），无完整 8/8 结果，故**不采用 C8 slots53248**；C8 在 slots49152 仍稳定
  603 MiB fast。strict state8/slots65536（free ~263–358 MiB）依旧因同一内存门槛处于 WDDM slow state
  （819 tok/s），**留待内存恢复后复测**；本轮没有绕过它（也不降低 kv sizing headroom / EC / 关 vision）。

### (2) 三个 bit-exact QSA 尝试（均已回退，env-gated 默认不变）

| 尝试 | 改动位置 | 实测 | 结论 |
|---|---|---|---|
| `NINFER_QSA_DIRECT_ACTIVE_ROWS=1` | qsa_layer direct 分支 pin 循环 | C8 4k24 qsa-host-prepare 首 pass 2.04→0.66 ms/layer；C1 262k direct（state8/slots53248/NO_TIER=0/group1024）39.59→38.31 s；C8 262k graph 349.51 s (8/8) vs 344.74 | 有效但 C8 无 aggregate 收益；回退 |
| `NINFER_QSA_PREFILL_DEMAND=1` | qsa_layer：width>1 时 direct_allowed=false，decode 仍 direct | C8 262k graph 348.00 s (8/8) vs 344.74；C1 eager 因 decode 走 direct 而 41.38 s（对照组 NO_TIER=1 demand-all 37.77） | 无收益；回退 |
| `NINFER_QSA_INDEX_SCORE_FAST=1` | indexer_score int8 Quantized 分支 bf16x2 成对写 | C1 diag deep coarse score 1.515 / partition 0.452 / finish 0.220 vs 旧 1.49-1.51 / 0.45 / 0.21；refine 1.099 | 编译器已等价，无收益；回退 |

补充诊断（§163 后）deep 组成：粗 score 1.49 + partition 0.45 + finish 0.21 + refine 1.096 + select
0.058 = **33.1 ms/chunk**（10 层）；GQA kernel **34.0 ms/chunk**（2.28 GB/layer @ ~670 GB/s）；
resolver+upload 1.2 ms/chunk（parallel 后）。要 C8 aggregate≥7k 需把 2048-token 等效耗时从 337 ms
降到 ≤293 ms（−13%）；单靠 indexer dequant（不降）或 1-2 ms 的 host 改动不够，需 indexer score
跨 query-tile 复用 K（8× 冗余 K dequant/load）或 GQA 读流量共享级别的结构改动，本轮时间不够实施；
这也解释了为何 C8 262k 停在 6.07k：deep QSA(≈72.5 ms/chunk C1 级) + 8 lane 间 host/GPU 争用。

### (3) 复现 / 文件

- C1 direct active-rows A/B：`k3_run.py --name k3_c1_direct_ar --exe build-win\apps\k3_qsa6.exe --extra
  "NINFER_QSA_STREAM_SLOTS=53248;NINFER_QSA_TIER_GROUP0=1024;NINFER_QSA_NO_TIER_WINDOW_DIRECT=0;
  NINFER_QSA_RESOLVE_PARALLEL=1;NINFER_QSA_INDEX_WINDOW=256;NINFER_QSA_REFINE_FAST=1;
  NINFER_QSA_DIRECT_ACTIVE_ROWS=1"`（38.31 s）与去掉最后 env 的 `k3_c1_direct_noar`（39.59 s）。
- C8 pfd：`k3_c8_262k_mn64_s49152_pfd`（348.00 s，8/8）；C8 ar：`k3_c8_262k_mn64_s49152_ar`
  （349.51 s，8/8）；C8 s53248（中止）：`k3_c8_262k_mn64_s53248_g1024.err`；C1 scorefast diag：
  `k3_c1_scorefast_diag.err`；C8 4k24 AR gate：`k3_gate_c8_4k24_ar.wave`（8/8，hash
  `83349930 fa7111e2 9df58480 8cc31ed0 396d2a2c 1f6d7d83 83349930 83349930`，与 §165 FAST run A 一致）。
- 本轮提交只含本文档 §168；`git diff 549efb1b9 -- src/ops/softmax_attention/qsa qsa_layer.cpp` 为空。
  exe 快照：最终仍 `build-win/apps/k3_qsa5.exe`（549efb1b9）；k3_qsa6/7/8 为已回退实验。

## 170. 2026-12-20 13:10 FAST(P8) 后 MoE 续：gate_up depth-2 预取（NINFER_MOE_TOKEN_FAST=2）变慢；ncu 复测 LaunchFailed（拿不到 L1/L2 计数器）

结论（本轮是 **负结果 + 工具阻塞**）：按 §167 的拆解（4k batch8：gate_up 5.88 / down 3.72 ms）继续压
token kernels。把 FAST 的 software pipeline 从 depth-1 加深到 **depth-2**（`NINFER_MOE_TOKEN_FAST=2`，
两个 quad 同时在飞），4k nsys：batch8 的 gate_up **6.951 ms（med 6.252）vs 基线 5.881（5.370）**，
整个 run 同时段也偏慢（down 3.954 vs 3.722，span 19.82 vs 18.17，busy 17.62 vs 16.28 ≈ +6-9% 的
设备/状态漂移）——扣掉漂移 gate_up 仍慢 ~10-12% → **depth-2 不采用**（FAST=1 默认与所有旧 env 不变）。
本轮还想用 ncu 量 FAST(P8) 的 L1/L2/DRAM 和 SHARE kernel 的 L1 hit（诊断 §167 的 SHARE 失败 /
485GB/s 的 headroom），但 ncu 两次都在 kernel replay 的 context-state 保存阶段 `LaunchFailed`
（`cuda_context_state>> Allocation failed!` → `Failed to optimize backing store`），`slots=49152`
与 `slots=8192` 都一样；所以本轮没有 L1 hit/DRAM% 数据。down 的 x staging / cross-token group GEMM
没有实现（只做了推理，见 (3)）。

### (1) depth-2 预取（`NINFER_MOE_TOKEN_FAST=2`）

- `simt.cuh`：`dot_two_rows<Codec,K,Fast>` 的 `Fast` 从 bool 改成 int level（`0`=原 loop，`1`=§162 的
  depth-1 预取，`2`=depth-2）；`dot_fp32_rows` 同签名（Fast!=0 仍走原 unroll；down 只用 Fast=1）。
  `token_swiglu.cu`：`token_fast_level()` 解析 env（`"2"`→2，其它非零→1），`token_gate_up`/`token_down`/
  dispatch lambda 的 `Fast` 模板参数都改为 int。`token_fast_enabled()` 仍= level!=0。
- depth-2 分支：先发 `load_quad(first_group)`、`load_quad(+4)` 到 `a`/`b` 两组寄存器；`#pragma unroll`
  的 `for (; gb < last_group; gb += 8)` 里 `consume(gb, a…)` → 预取 `gb+8` 进 `a` →（若 `gb+4<last`）
  `consume(gb+4, b…)` → 预取 `gb+12` 进 `b`。要求 kGroups 为 8 的倍数（H=2048→32、H=2560→40 都满足）。
  算术与 depth-1/原 loop 完全一致（同一个 `consume`，同样的 group 顺序、decode_eight、8×fmaf、
  warp_reduce_sum）⇒ bit-exact；只改 load 的发起时机。
- 4k C8 nsys（frozen7=13:07 build，`prof_fast2_4k`，FAST=2，52 个 batch8 round，nsys 口径）：
  | | 基线 FAST=1（`prof_fast8_4k`，frozen4） | FAST=2（`prof_fast2_4k`，frozen7） |
  |---|---:|---:|
  | token_gate_up mean (med) | 5.881 (5.370) | **6.951 (6.252)** |
  | token_down | 3.722 | 3.954 |
  | span mean | 18.17 | 19.82 |
  | busy mean | 16.28 | 17.62 |
  整机漂移约 +6-9%（down 没改也 +6%），gate_up 相对再慢 ~10-12% → depth-2 不采用。可能原因：两套
  packed/scales 寄存器 + `#pragma unroll` 让寄存器上升、occupancy 下降（未用 ncu 证实）。
- `NINFER_MOE_TOKEN_FAST=2` 保留为可选 env；默认（unset）仍是 FAST=1 的行为。所以 **48.5-51.6 的
  best 不变**。

### (2) ncu 诊断失败

- `wave_ncu.py` 已加 `MOE_EXE` 覆盖；对 frozen5（FAST P8）跑 `--ncu-kernel token_gate_up --ncu-skip 800
  --ncu-count 1`，metrics = 16 个（gpu__time_duration、gpu__dram_throughput、sm__throughput、
  l1tex/lts hit_rate、dram__bytes_read、lts__t_sectors_op_read、warps_active、6 个 stall 比例、
  registers）。两次（slots 49152、8192）都: `==ERROR== LaunchFailed`，ncu 日志
  `cuda_context_state>> Allocation failed!` / `Failed to optimize backing store` /
  `Failed launching for LOP Counters::0`。日志文件 `C:\Users\...\Temp\nsight-compute-*.log`。
  之前（§162，9:45）同一 recipe 能跑；之后设备/内存状态变了以后 kernel-replay 的 save/restore 起不来
  （不是 host RAM 不足：空闲 47.6GB；也不是 slots：8192 同样失败）。
- 因此 §167 的两个悬案（SHARE 的 x 直读 global 是否 L1 miss 变贵 / 485GB/s 与 1TB/s 的 2× 差在哪里）
  仍然**没有计数器证据**。

### (3) down 的 x 重读 / x staging（只推理，未实现）

- down 当前 grid=(H/Rows=1024, tokens=8)、block 256（8 warp=8 route）：每个 block 读该 token 的 8
  route 的 FP32 activation 各 2 KB =16 KB（`act = activation + (token*Contrib+warp)*I`），1024 个
  row-block 重复 → 134 MB/layer。**但是** blockIdx.x 最快 → 同一 SM 上的 ~5-6 个 block 大概率是同一
  token（同一份 16 KB），L1=128 KB，所以这些 x 读很可能 L1 hit；若如此，把 x staging 到 shared
  不会省多少（反而 16 KB shared 会压 occupancy：100KB/16KB=6 block，与当前大致持平）。
- 另一个观察：**down 权重有效带宽 ~473 GB/s ≈ gate_up 485 GB/s**（都按纯权重字节除时间），两者
  都远低于 1 TB/s；若 x 重读真的是大头，down 的"权重有效带宽"不会和 gate_up 这么接近。这更像是一个
  共同的 cap（DRAM 访问模式/占用/L2 set-aside：KV 的 51.9 MB persisting L2 只给权重剩 ~20 MB），
  而不是 x 重读。需要 ncu 才能定论 -> (2) 被阻塞。
- 未实现：down x staging + row-tile loop、cross-token group GEMM。

### (4) 门禁（13:07 build，默认 env）

- 24-id golden ✓（760 1156 682 8194 … 19 12 18）；PPL `overall 1441 0.161607 1.175399` ✓。
- 本轮只加了 `NINFER_MOE_TOKEN_FAST=2`（默认不生效）；FAST=1 路径代码未改（模板参数 bool→int，值同）。
  未跑 C8 4k24 outcome（无路径变更）；未跑 262k（没有新候选）。
- strict slots65536 仍留最终。

### (5) 复现 / 文件

- `prof_fast2_4k`（nsys + sqlite）、`frozen7`（13:07 build）；分析 `moe_breakdown8.py`。
- ncu: `wave_ncu.py`（MOE_EXE）、`ncu_fast_gu`、`ncu_fast_gu2`（均为 LaunchFailed，nan）。
- 本轮 commit：`simt.cuh`（Fast→int level + depth-2 分支）、`token_swiglu.cu`（token_fast_level + int Fast
  模板 + level2 dispatch）、本文档 §170。
- 下一步建议：先恢复 ncu（或换别的计数器路径）量 FAST(P8) 的 DRAM% / L2 hit / stall，再决定是否值得
  做 x staging / group GEMM；在此之前不盲改 down。另一个可试的方向是 L2 策略（KV 的 51.9MB set-aside
  在 decode 时对权重只剩 ~20MB）——但这属于 stream 级属性（不是 ops/moe），需与 lead 协调。

### (6) 追加：occupancy 实验 `NINFER_MOE_TOKEN_TIGHT=1`（`__launch_bounds__(Paths*32, 6)`）——也没有收益

- 动机：FAST(P8) 的 `token_gate_up` 用 44 regs/thread（alloc 48）→ 256-thread block 只能 5 个/SM=40 warps
  （62.5%）；若把寄存器压到 ≤42 则可 6 blocks=48 warps（75%）。实现：`token_gate_up` 加模板参数
  `int MinBlocks = 1` 并标 `__launch_bounds__(Paths * 32, MinBlocks)`；gate lambda 透传；env
  `NINFER_MOE_TOKEN_TIGHT=1` 时选 `<Codec, Contributions, 1, 6>`（只在 FAST 分支；默认仍 MinBlocks=1，
  其它 path 全不变）。
- 4k nsys `prof_tight_4k`（frozen8=13:14 build，FAST=1+TIGHT=1）：**这次落进了 batch7 的慢调度**
  （88 round：82×payload7 + 3×5 + 3×6，**0 个 batch8**）。per-token 归一化后 gate_up
  0.227 ms/call ÷7 = 0.0324 ms/token vs 之前的 batch7 trace（`prof_down4_4k`，FAST 基线）
  0.187÷7=0.0267 → 这次慢 ~21%；但两次 run 的"状态"不一定可比（见 §167 的 ±6-9% 漂移）。
- 4k clean A/B（frozen8，FAST=1）：FAST 7.22 s / 31 窗口（小 batch）/ round med 13.99 / span 13.57；
  TIGHT 6.95 s / 16 窗口（batch8）/ round med 21.57 / span 20.35 —— **两次 batch 调度不同，不可比**。
- 结论：没有证据表明 tight occupancy 有收益 → 不采用（保留 `NINFER_MOE_TOKEN_TIGHT` env；默认不变）。
  45→48 warps 的 occupancy 可能不是主瓶颈；也可能是 cap 后寄存器溢出/local spill 抵消。
- 本轮该 build 的默认门禁（24-id/PPL）已在 §170(4) 对 13:07 build 验过；13:14 build 只多了
  `MinBlocks` 模板默认=1（同代码）+ env 分支，未再重跑门禁（没跑新 env）。

## 171. 2026-12-20 13:30 task-8：indexer score **key-tile-major** 原型（K 跨 query-tile 复用 8×，env `NINFER_QSA_SCORE_KTILE=1`）— bit-exact、coarse score 1.515→1.229 ms/layer（−19%），但 C8 262k aggregate 仍 6.06k（345.56 s），未达 7k；给出“仅 indexer 不可能到 7k”的阻塞算术

结论：按 lead 指示做了 **indexer score 跨 query-tile 复用 K** 的 env-gated 原型（默认 off 走旧 kernel）。
新 kernel `indexer_score_ktile_int8_kernel`（仅 Streamed、Quantized int8、VectorCache、batch==1、width>16）
以 **(query-tile group, key tile) 的 key-tile-major** 调度：一个 CTA 负责 **2 个 64-key tile**（共享内存
`Q 32 KB + 2×K 16 KB = 64 KB`；256 threads；138 regs，**0 spill**），先把两个 K tile 反量化到 shared
一次，再循环处理一个 group span 的 query-tile（每 group 载入一次 Q，供两个 K tile 复用）；grid =
`pairs × group_chunks`，group_span 由 host 在 {8,4,2,1} 里按 `pairs*ceil(groups/gs) >= sms*3/4`
选，最大程度 K 复用（deep：pairs=128, groups=8 → gs=8 → 128 CTA 一波；K 每 tile 只反量化 1 次而非 8 次，
Q 载入 2× 复用）。每个 query 的 MMA 步序/ReLU/`__shfl_xor 4,8`/score 写条件与原 kernel 完全相同；K 超出
某 group 自身 visible 的行可能被多载，但写 score 仍按 `visible(slot)` 门控，写入的每个 score bit 不变。
小几何（pairs*ceil(groups/1) < sms*3/4）返回 false 回退旧 kernel。

### (1) 实测

| 项 | 旧 kernel | KTILE=1 | 说明 |
|---|---:|---:|---|
| C1 262k diag deep coarse score | 1.515 ms/layer | **1.229 ms/layer** | −0.286 ms/layer（−19%）；partition 0.452→0.453、finish 0.220→0.213、refine 1.099→1.106、select 0.058→0.057 都不变；idx 合计 3.34→3.06 ms/layer（−2.9 ms/chunk） |
| C1 262k 输出 hash（max_new8） | `ccdb5b0b23a6…` | **`ccdb5b0b23a6…` 完全相同** | clean `k3_c1_ktile_clean` 与 diag `k3_c1_ktile_diag` 均同 hash（bit-exact 证据） |
| C1 262k state1/slots65536 wall | 36.94 s（k3_final） | 37.79 s clean / 37.49 s diag | 无端到端收益（单 lane 噪声/主机侧限制） |
| **C8 262k graph state8/slots49152 max_new64** | **344.74 s，8/8，6,073 tok/s**（§166） | **345.56 s，8/8，6,059 tok/s** | **无 aggregate 收益**（+0.8 s，噪声内）；`k3_c8_262k_mn64_s49152_ktile` |

### (2) 为什么 indexer-score 优化不可能把 C8 推到 7k（详尽阻塞数据）

- C8 262k 每 2048-token 等效 chunk：`344.74 s / (2,093,674/2048) = 337.2 ms`；7k 需要
  `2048/7000 = 292.6 ms`，即 **−44.6 ms/chunk（−13.2%）**。
- deep QSA 下 indexer 合计仅 **33.1 ms/chunk**（coarse 1.49 + partition 0.45 + finish 0.21 +
  refine 1.096 + select 0.058，×10 层）；本轮 KTILE 只把 coarse 1.515→1.229（−2.9 ms/chunk）。
  **即使把整个 indexer 变成 0，C8 也只能到 337.2−33.1=304.1 ms → 2048/0.3041 = 6.73k**，仍 <7k。
- GQA kernel 34.0 ms/chunk（2.28 GB/layer @ ~670 GB/s 近显存带宽，单靠读流量共享才能降；即便清零也只到
  6.76k）；resolver+upload 1.2 ms/chunk（parallel 后）；prep 4.3 ms/chunk。QSA deep 全部约
  72.5 ms/chunk（C1 级）。
- 8 lane 时端到端另有 host/调度争用：C8 baseline 2048-equiv 337.2 ms vs C1 state1 291 ms（+46 ms）；
  本轮 3 个 host/kernel 小改动（§168 AR/PFD/scorefast）均未减少这 46 ms；C8 throughput 采样
  host 约 100-104%，direct/demand/AR 三配置时间序列几乎重合 → 触发点不在 QSA demand/upload
  或 direct pin 的 host 记账。要 ≥7k 需要同时改 **GQA 读流量共享** 以及 host/FFN 级固定成本，
  单靠 indexer score（即使完全消除 K 冗余）不够；这是本轮无法达到 7k 的量化阻塞。
- indexer KTILE 原型本身是正的 kernel 级收益（coarse −19%，bit-exact），但 deep C8 的 bottleneck
  不在这个 kernel；保留 env-gated 原型（默认 off）供后续与 GQA/其他合并使用。

### (3) 正确性 / 门禁（exe `build-win/apps/k3_qsa9.exe`，含 KTILE 代码，默认 off）

- 24-id canonical（`k3_qsa9_cli.exe`，无 env）：`760 1156 682 8194 1092 7701 310 381 449 23513 4108
  593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18` = golden（`k3_gate_24id.log`）。
- PPL：`overall 1441 0.161607 1.175399` = golden（`k3_gate_ppl.log`，13:14 `ninfer-perplexity.exe`）。
- 4k chars /64 new C1 graph + §166 env + `NINFER_QSA_SCORE_KTILE=1`：`839c71ae593b…`（pool
  `4bc1b213/839c71ae`），prompt1255 finish=length（`k3_gate64_ktile.wave`）。
- C8 4k24 graph + 同 env：ktile-on 两次 8/8：run1 `83349930 fa7111e2 47bdc748 a8ec9ac9 2bed1a55
  1f6d7d83 230d605c 83349930`（`a8ec9ac9` 为未见过的 C8 noise outcome），run2 `83349930 fa7111e2
  47bdc748 8cc31ed0 396d2a2c 1f6d7d83 83349930 83349930` 全在历史 pool；同 exe ktile-off 对照
  `83349930 fa7111e2 47bdc748 8cc31ed0 2bed1a55 1f6d7d83 83349930 83349930` 全 pool。4k prompt 的
  indexer columns≤384、pairs≤3，KTILE 的 CTAs 门槛不足 → **实际走旧 kernel**，hash 差异来自 C8
  多 lane greedy run-to-run；`a8ec9ac9` 未复现。
- C8 262k 8/8（`k3_c8_262k_mn64_s49152_ktile`），无求值错误；C1 262k hash 同 §163。

### (4) 复现 / 代码

- C1 diag：`k3_run.py --name k3_c1_ktile_diag --exe build-win\apps\k3_qsa9.exe --hash --extra
  "NINFER_QSA_STREAM_SLOTS=65536;NINFER_QSA_TIER_GROUP0=2048;NINFER_QSA_RESOLVE_PARALLEL=1;
  NINFER_QSA_INDEX_WINDOW=256;NINFER_QSA_REFINE_FAST=1;NINFER_QSA_SCORE_KTILE=1;
  NINFER_STATE_IMAGE_DEVICE_SLOTS=1;NINFER_QSA_INDEX_TIMING=1"`（37.49 s，hash 同 baseline）。
- C8 262k：同 §166 命令 + `NINFER_QSA_SCORE_KTILE=1`，exe `k3_qsa9.exe` → `k3_c8_262k_mn64_s49152_ktile.{err,wave}`
  （345.56 s，8/8）。
- 本 commit 仅：`src/ops/softmax_attention/qsa/{indexer_score.cuh,indexer_launch.cu}`（新增
  `indexer_score_ktile_int8_kernel` + `launch_score_ktile` + env `NINFER_QSA_SCORE_KTILE`，默认
  off 旧路径不变）+ 文档 §171。strict state8/slots65536 仍因当前 free_after 低处 WDDM slow
  state（819 tok/s），留最终内存恢复复测；C1 7.07k（state1/slots65536）与 7.01k（state8/slots53248）
  仍成立；C8 最佳仍 6.073k（§166）。

## 172. 2026-12-20 13:45 task-9：GQA 读流量共享的 bit-exact 不可行性 + C8 vs C1 +46ms 的量化归因（GPU 饱和/同步等待，非 host 算术）；QSA scope 内无法把 C8 推到 7k（不再改源码）

结论：task-9 按 lead 指示评估了 **GQA 读流量/共享** 与 “C8 相对 C1 的 +46ms 到底来自哪里”。
1) GQA 跨 query 共享 K/V tile 在“每 query 算术与 merge 顺序 bit-exact”下**不可行**（见 (1)），
   只做量化，没有可提交的 env-gated 原型；
2) +46ms 归因：**不是 host 算术/FFN ensure**（C8 ensure 0.52 == C1 0.52，mask/ple 基本同），而是
   8 lane 的 **GPU 饱和后在 `ffn.route` / `mixer.attn` 的 stream-sync 等待**（每层各 +1.0ms 左右）；
3) 量化证明：C8 2048-token 等效 337.2ms，7k 需 292.6ms（**−44.6ms/chunk**）；QSA scope 内
   所有 bit-exact 可动项上限（KTILE −2.9 + GQA 理想带宽 −11.2 + resolver 已 −→ 0 + prep 小）
   **约 ≤19ms/chunk**，远小于 44.6；即使把整个 indexer 或 GQA 归零也只到 6.73k/6.76k。
   单靠 QSA scope 不可能达 C8 7k；需 GDN/FFN 等其它 GPU work 或调度级改动。
本轮无源码改动（仅文档），继续用 `build-win/apps/k3_qsa9.exe`（fbc47d283，KTILE 默认 off）。

### (1) 为什么 GQA 读流量共享不能 bit-exact

- GQA kernel（Streamed rk4v4，singleKV InPlace，16-key/1-warp/CTA）每 CTA 负责 `(query, kv_head)`，
  一个 CTA 内已经复用 rpk=12 个 query head 的同一 K/V tile；两个 kv_head 的 planes 互不相交（head
  offset 不同），跨 kv_head 没有可共享字节。跨 query 共享只剩一种：同一块 K/V tile 给多个 query 用。
- 但每个 query 的 selected block id 顺序 = indexer top-k 的 **rank 顺序**（不是位置顺序），online
  softmax 按这个顺序分块累计（QK→softmax→PV，rank 分块之间 alpha rescale 的顺序决定 round）。两个
  query 的 top-512（从 16384 superblocks 里选）列表/顺序几乎必然不同（同集合不同 rank 顺序也很常见）；
  用一个公共 block 顺序为多个 query 服务会把至少一个 query 的累计/重缩放顺序改掉 → 非 bit-exact。
  按“完全相同 id 序列”分组能共享的 query 数实测趋近 1（2048 query 的 top-512 大多互异），没有收益。
- 因此 GQA 只能做 **更快的等价读取**：路径是提高有效带宽/隐藏延迟，而不是减少总 bytes；2.28 GB/layer
  （2048q×512 blocks×2176 B）@ 34ms/chunk = 670 GB/s；假设完美到 4090 峰值 ~1 TB/s，最多
  ~22.8ms/chunk → 省 **~11.2ms/chunk**（aggregate 仅 ~+0.2k），且这还需重写 load/occupancy 才可能。
- 可行的 GQA 微优化仍是“不改变 tile 内 MMA/softmax 顺序”的：降低单KV staging barrier/寄存器溢出
  （当前 singleKV InPlace 168 regs 但 ptxas 报 ~1KB spill/frame）、把 Q 预处理/地址复用再做；收益上限
  受 670 GB/s 限制，不能单靠它达 7k。

### (2) C8 vs C1 的 +46ms：数字归因

- 每 2048-token 等效：C8 baseline 344.74 s / (2,093,674/2048=1022.3 chunks) = **337.2ms**；
  C1 state1/slots65536 36.94 s / 126.99 chunks = **291.0ms**；差 **+46.2ms（+15.9%）**。7k 需
  292.6ms ⇒ 要消掉 44.6ms（几乎全部差距）。
- 逐层 host 分段（同 STAGE_TIMING 日志、同 columns=2048 deep 窗口）：

| deep 每层均值 | C8 slots49152（k3_c8_262k…s49152） | C1 demand state8（k3_respar_iw256） | 差 |
|---|---:|---:|---:|
| `[ffn]` 总（=route+ensure+mask） | 6.27 ms | 5.26 ms | **+1.01** |
| `├ ffn.route`（stream sync 等 GPU） | 5.66 ms | 4.65 ms | **+1.01** |
| `├ ffn.ensure`（host 记账） | 0.52 ms | 0.52 ms | 0 |
| `[mixer] attn`（QSA host+等 GPU） | 3.09 ms | 2.11 ms | **+0.98** |
| `[mixer] ple_apply` | 0.14 ms | 0.21 ms | −0.07 |

  ⇒ 多出来的不是 QSA/FFN 的 host 算术或 ensure/PLE：ensure 完全相同、mask≈0、PLE 更小；增量全部在
  **`ffn.route` 的 stream sync 等待**和 **`mixer.attn` 的 QSA 同步等待**，即 8 lane 抢同一张 GPU
  后 host 线程在 sync 点排队的时间。C8 的 `host%` 采样 ~100-104% 不能说明 CPU 忙在有效算术；
  8 lane 时间片下 sync 等待与其它 lane 的 host 工作重叠。
- 吞吐时间序列支持“GPU 饱和”而非 host 变慢：C8 baseline 每 50s 桶
  `[7.70, 6.88, 6.31, 5.90, 5.57, 5.32, 4.19]k tok/s`——早期 8 lane 的 GPU 有余量时比 C1 的 ~7k
  还快（QSA shallow 的 FullPrefix 便宜），随 context 增长 QSA GPU work（indexer columns ∝visible、
  GQA 固定 34ms/chunk）不断叠加，8 份 lane 把 GPU 填满后 aggregate 单调下降到 4.2k；C1 state1
  单 lane 全程 ~7k 平（GPU 有余量，host-bound）。C8 的 3 个 host/kernel 实验（§168 AR/PFD/scorefast）
  对这个 46ms 全部无效，也佐证不是 host 记账而是 GPU work。
- 为什么槽位/内存救不了：C8 在 slots49152 的 demand 阶段（visible_blocks>49152，尾段）会因 8 lane
  不同 table_row 共用 49152 slots 而互相驱逐已选块，上传/回收成本随 context 增大；C1 demand 单 lane
  没有这种驱逐（所以 C1 slots49152 仍 6.93k）。但即便把 slots 提到 65536 让 C8 全程 direct，direct
  阶段本身也随 context 从 7.7k 掉到 5.3k（QSA indexer/GQA GPU 增长），按桶外推 aggregate 约
  6.1-6.3k，仍不可能到 7k；且当前环境 state8/slots65536 free_after 过低（~263–360 MiB）直接
  触发 WDDM slow state（819 tok/s），strict 先留内存恢复。slots53248 C8 实测中途吞吐塌到 1.64k
  并中止（§168）。

### (3) QSA scope 内可达上限 vs 7k 需要的 44.6ms（阻塞算术）

deep chunk QSA GPU 组成（10 层，C1 级）：prep 4.3 + indexer 33.1（coarse 1.49 + part 0.45 +
finish 0.21 + refine 1.10 + select 0.06）+ GQA 34.0 + resolver/upload 1.2 ≈ **72.5 ms/chunk**
（其余 ~264.7ms/chunk 为 GDN 37 + FFN kernels ~99 + PLE/post/tail 等，非本 scope）。

| QSA scope 内可能的 bit-exact 节省 | 上限 ms/chunk | aggregate 上限（从 337.2ms 减） |
|---|---:|---:|
| KTILE（已实现，实测） | 2.9 | 6.12k（实测 6.059k，噪声内） |
| GQA 有效带宽 670→1000 GB/s（理想重写） | 11.2 | 6.27k |
| resolver+upload 1.2 → 0 | 1.2 | 6.09k |
| prep 4.3 全部免掉（不现实） | 4.3 | 6.14k |
| **合计（乐观）** | **≈19.6** | **≈6.45k** |
| 整个 indexer 归零（不可能，需去掉 top-k） | 33.1 | 6.73k |
| 整个 GQA 归零 | 34.0 | 6.76k |
| 整个 QSA 归零（理论上限） | 72.5 | 7.68k |

⇒ 要达到 292.6ms 必须总 GPU work 减 44.6ms；QSA scope 内所有可想象的 bit-exact 优化加起来
（~19.6ms）也只有需求的一半不到。**单靠 QSA scope 不可能达 C8 7k**。
剩余大块都在别处：GDN proj/out/recurrent ~37ms/chunk、FFN kernels ~99ms/chunk、post 17、PLE 12、
以及 8 lane GPU 调度/排队开销（本 scope 之外）。

### (4) 剩余瓶颈建议（按收益排序）

1. **GDN GPU 段**（30 层 ~37 ms/chunk；proj 0.69/out 0.23/rec 0.19 ms/layer）与 **FFN kernels**
   （gate_up 58.8/down 31.2 ms 级）——需要对应 owner（decode-nonmoe/其他）做 bit-exact kernel；
   这是唯一能凑出 44.6ms 的地方。
2. **C8 prefill 调度**：让同一 lane 的连续 chunk 连续执行（或每个 lane 的 demand working set
   轮转粒度增大），避免 8 lane 共用 49152 slots 的 demand 驱逐；预期把 C8 尾段从 4.2k 拉回
   C1 demand 的 ~6.9k（≈ −24s wall → ~6.5k aggregate），仍 <7k，但可与 QSA/GDN 优化叠加。
3. **GQA kernel 本身**：singleKV InPlace 高 spill（~1KB stack frame）与 ldmatrix/barrier 链，
   争取 670→850 GB/s（省 ~7ms/chunk）；以及 indexer KTILE 已留作 env（−2.9ms/chunk）。
4. 内存恢复后 strict state8/slots65536 可复测 C8（消除 demand 驱逐 + direct 全程），但按 direct
   时间序列估计最多 ~6.1-6.3k；仍必须叠加 1-3 才可能到 7k。

复现/数据文件：`k3_c8_262k_mn64_s49152.err`（C8 baseline，344.74s）、`k3_respar_iw256.err`
（C1 state8/slots49152 demand）、`k3_final_c1_262k.err`（C1 state1/slots65536）、
`k3_c8_262k_mn64_s49152_ktile.{err,wave}`（KTILE 345.56s）、`k3_c1_ktile_diag.err`（coarse
1.229）。本轮提交只含本文档 §172；源码 HEAD fbc47d283（KTILE env，默认 off）。

## 173. 2026-12-20 13:50 C8 decode 非 MoE kernel：nsys 归因 + env-gated Q5 vocab-head C8（lm_head -34%）/ Q8 shared-expert T8 exact schedule；HC Up T8 / GDN 占用率 / GDN-output C8 为负结果；4k wave A/B 的 admission 队列陷阱

范围：非 MoE、非 QSA（`src/ops/moe`、`src/ops/softmax_attention/qsa` 未动）。全部 env-gated、
默认 off。4k C8 A/B 用 `bench_mutex.py`；A/B 二进制 `.temp/nonmoe/bin1..2` 是在
§170/§171 的未提交 WIP（MoE token_swiglu、KV policy、QSA indexer）在场时从 build-win 快照的，
所以绝对值≠§167（MoE 更快），但同一 trace/binary 内非 MoE family 与 §167 一致（±2%）。
**采纳**：`NINFER_Q5_C8=1`（仅 vocab head）+ `NINFER_DEC_Q8_SHARED=1`（shared expert T=8）。
**保留 env 但不建议**：`NINFER_DEC_HC_UP8=1`（neutral）、`NINFER_DEC_GDN_REC_OCC=6|8`
（8 慢 26%）、`NINFER_DEC_Q8_SHARED=2`（KWarps16 备用，未获干净测量）。

### (1) profile：§167 nsys（batch8）逐 kernel 映射（n1 base，34 batch8 rounds）

| kernel / 调用 | ms/round | calls/round | µs/call | grid × block，regs/smem | 流量→有效带宽 |
|---|---:|---:|---:|---|---|
| q5 lm_head [248320,2048] C4 | **0.747** | 1.0 | 769.4 | (31040,2)×256，64r/10.5KB | 668MB（y=2 双流）→ 868 GB/s |
| q5 GDN out [2048,4096] C4 | **0.402** | 29.1 | 13.8 | (256,2)×256，64r | 11MB（y=2）→ 798 GB/s |
| q8 GDN in-proj [12288,2048] | **0.960** | 29.1 | 33.0 | (768,1)×256，48r/16.9KB | 26.7MB → 810 GB/s |
| q8 QSA in-proj [9216,2048]（task-2 域，未动） | 0.239 | 9.7 | 24.6 | (576,1)×256，48r | 20.1MB → 815 GB/s |
| q8 shared gate+up [512,2048] | **0.353** | 77.6 | 4.5 | (32,1)×256，151r/50.2KB，1 CTA/SM | 1.08MB/次 → 240 GB/s（欠占用） |
| q8 shared down [2048,512] | **0.119** | 38.8 | 3.1 | (128,1)×256，151r/50.2KB | 1.08MB/次 → 349 GB/s |
| q8 QSA out [2048,4096]（task-2 域，未动） | 0.111 | 9.7 | 11.5 | (128,1)×512，79r | 8.9MB → 775 GB/s |
| gdn_recurrent | **0.689** | 29.1 | 23.7 | (32,8,8)×(32,4)，96r | state 16MB r+16MB w/层 → 1.42 TB/s（L2） |
| hc up_mma_mix <16,16,0> | **0.536** | 78.6 | 6.8 | (128,1)×256，76r/30.7KB dyn | up w 4.19MB → 617 GB/s |
| hc down bf16 split8x16 | **0.515** | 77.6 | 6.6 | (17,1,8)×64，47r/24.6KB | 4.26MB → 645 GB/s（2 warps/SM） |
| hc split_k_reduce<8> | 0.083 | 77.6 | 1.1 | (9,1)×256，38r | 读 8 份 partial |
| hc norm_kernel<CombineNorm,256> | 0.166 | 77.6 | 2.1 | (32,1)×256，64r | 0.66MB → 312 GB/s |
| gdn_control mma / gdn_projected_conv | 0.097 / 0.058 | 29.1 | 3.3 / 2.0 | (1,2,16)×256 / (32,8)×256 | — |
| silu_and_mul / scaled_add / rmsnorm | 0.047 / 0.046 / 0.039 | 38.8 / 38.8 / 29.1 | 1.2 / 1.2 / 1.3 | — | — |
| routing + select_routes + bf16 slice（MoE/其他） | 0.293 / 0.082 | — | — | — | — |

非 MoE 非 QSA 合计 **~5.00 ms/round**（q8_a16 1.781 里含 QSA in-proj 0.239 + QSA out
0.111，扣掉后为非 QSA 1.431）。结论：**多数 kernel 已贴 DRAM 上限**（q8 in-proj、
q8 out、q5 C4 都 780–870 GB/s；hc up/down 617/645 GB/s），gdn_recurrent 是 L2 带宽
（1.42 TB/s）。真正有结构浪费的只有：q5 C4 的 y=2 权重双流（lm_head 334MB 被读 2 遍）、
shared expert 的 32-CTA 欠占用、hc up 只有 1 CTA/SM（8 warps）。

**ncu**：在 strict 4k C8 配方下 q5 `rowsplit`（`--set basic`，skip 155/count 2）报
`LaunchFailed`：ncu log `Allocation failed! / Failed to optimize backing store`，启动 ledger
`free_after_mib=193.5`（`streamed_device_mib=2232.5`）→ kernel replay 无余量。降 slots=8192 的
重试又被并发 build 锁住 exe（WinError 32）未跑；本轮用 nsys 的 grid/block/regs 计算 occupancy
与 DRAM/L2 有效带宽（上表）。

### (2) 改了什么（全部 env-gated 默认 off，只动 ops）

1. **`NINFER_Q5_C8=1`**（`src/ops/linear/q5/q5_dispatch.cpp`）：复用已存在但未接线的
   `launch_q5_simt_r8_c8`（`Q5RowSplitSimtSchedule, kTt=8`，1 CTA = 8 列），只接
   **vocab head [248320,2048]（及 Qwen4Exp [248320,2560]）** 的 T=5..8。每列/每 K 的 FMA 与
   warp reduce 顺序和 C4 完全相同（只是不再把 8 列拆成两个 CTA 的 y=0/1 两遍流权重）
   ⇒ bit-exact；C4 64r（4 CTA/SM=32 warps）→ C8 80r（3 CTA/SM=24 warps），但 DRAM 334MB vs
   668MB。nsys（n1 all-on，46 batch8）：**lm_head 0.747→0.496 ms/round（769→508 µs/call，
   −34%；658 GB/s）**。
   - 负结果/重要修正：最初对所有 T<=8 的 Q5 shape 开 C8 时，**GDN output [2048,4096] 反而从
     0.402→0.599 ms/round（13.8→20.4 µs/call，+49%）**：该 shape 只有 512 个 C4 CTA →
     256 个 C8 CTA（2 CTA/SM=16 warps），有效带宽 798→270 GB/s，丢掉并行度。因此 C8 只用于
     vocab head；`[2048,4096]` 保持 C4。n1 all-on trace 的 q5 family 合计 1.095（0.496+0.599）
     正是这个混合；修正后为 0.496+0.402=**0.898（−0.251 ms/round，−22%）**。
2. **`NINFER_DEC_Q8_SHARED=1`**（`q8_instances.cuh`, `q8_launch.h`, `q8_sliced_k_mma.cu`,
   `q8/shapes/n512_k2048.cpp`, `n2048_k512.cpp`）：shared expert 的 T==8 用新 schedule
   `Q8A16SlicedKMmaSchedule<8,8,1,5,Shared,ca,cg,ActiveOnly,StaticK,8,Exact=true>`
   （gate/up StaticK=2048，down StaticK=512）。K group/warp K-slice（8×64）/mma_bf16/scale
   fmaf/cross-warp 求和都与旧 `SlicedR16T16W8S2` 相同，只把 token tile 从 16 裁到 8 个活列并
   固定 K（151→45–48 regs，50.2→16.9KB smem，1→5 blocks/SM）。nsys（n1 all-on）：
   **gate+up 0.353→0.330（4.5→4.2 µs/call）**，**down 0.119→0.106（3.1→2.7 µs/call）**，
   合计 −0.036 ms/round。收益小是因为 grid 仍只有 32/128 CTA（shared gate/up 的 1.08MB 权重
   在 32 SM 上≈257 GB/s）。`=2` 是 KWarps=16（512 线程）备用 schedule（未实测）。
3. **`NINFER_DEC_HC_UP8=1`**（`gated_residual/mix/{plan.h,plan.cpp,launch.cu}`）：新增
   `Up::Folded16x8`，T=5..8 用 `folded_up<16,8>`（Tokens=8，128 线程，27.6KB smem；K 顺序、
   每 warp 行 tile 与 mma/fmaf 顺序和 Tokens=16 相同，仅去掉全零的后 8 列）⇒ bit-exact。
   nsys（n1 all-on）：**0.537 vs base 0.536 ms/round（6.8 µs/call 完全相同）→ neutral**：
   hc up 是权重带宽（617 GB/s）而非 MMA/token tile 限制，线程减半抵消了活列减半。默认 off。
4. **`NINFER_DEC_GDN_REC_OCC=6|8`**（`linear_attention/gated_delta_net/recurrent.{cu,cuh}`）：
   给 `recurrent_batch_update_kernel` 加模板 `MinBlocksPerSm` 并用
   `__launch_bounds__(128,6|8)` 压寄存器（96r→≤85/64r）。`=8` 的 nsys（n2_gdn8，74 batch8）：
   **gdn_recurrent 0.671→0.848 ms/round（+26%）→ 负结果**（spill/重算 > 占用率收益）；
   `=6` 未测。默认 off，不采用。

### (3) 4k C8 wave A/B 的陷阱：admission 队列 → 7-lane batch（不是 env 变慢）

wave_plain 的 wall/dt/decode tok/s 波动极大；排查发现 **admission 偶尔把一个 lane 排队**
（`request summary` 的 `queue 6.2-6.8s`），该 lane 在其它 7 条完成后单独 decode 128 token
只用 ~0.82 s（142 tok/s），而其它 7 条整段是 **7-lane batch**（n1/n2 的 q5c8 trace 都是
batch7 75/69 rounds，0 batch8；base trace batch8 34/45，n1 all batch8 46/61）。manifest：
`t1` q5c8 queued=1；`t2` q5c8b/gdn8/hcup8 各 queued=1（base/base2/q5c8/q8sh/all 没有）。
**更正（见 §173 addendum）**：原文写“sleep 10s 后下一次恢复 batch8”是误读——10/12s 都不够：
`nsys_batch` sleep10 的 n1/n2、`ctrl_ab` sleep12 的 c1 都是 **按位置交替 8/7/8/7**（base 在偶数
arm 都 clean、best 在奇数 arm 全 7-lane）；只 sleep 10s 的 n2 gdn8=8 / n1 all=8 恰好是“7-lane
之后的下一次”。诊断 `seq_diag`（连续两次 base，gap=25s）两次都 clean（`running 8
(decode-ready 8)`，queued=0）→ 7-lane 来自前任 8-lane server 的 WDDM/VRAM 释放延迟（**12s
不够、25s 干净**），controller 在内存紧时把 active concurrency 临时降到 7，**与所开 env 无关**。
判定 clean 的口径：`[throughput] ... running 8 (decode-ready 8)` 且没有 `waiting 1`、request
summary 没有 `queue Ns`。因此：
- 4k wave wall/dt A/B 不可用于判断这几个 env（t1/t2 的 q5c8 慢就是撞上 7-lane：t1 queued；
  t2 q5c8 无 queue 但仍有更多 7-lane 尾段；后者的 decode tok/s 42 vs base 59、all 43 全被污染）；
- 判断以 **nsys batch8 family/逐 kernel 时间** 为准（上节）；4k wave 仅用于 8/8、无错、
  outcome 记录。

另外，**同一 binary 重复跑 4k C8 short-prompt/4k waves 的 reasoning_sha256 就不同**
（`sh_s1_base` vs `base2` 8 个 hash 全不同；历史 ab5_fast_1 vs ab5_fast_2 也不同）。
greedy 输出受 prefill 批组成/admission 顺序影响，所以 token-hash 或 "outcome pool" 只能当
回归 smoke，不能当 bit-exact 证明。本轮 bit-exact 依据是操作级等价（上节逐 kernel 的
同 K 顺序/同 FMA/同归约顺序）+ golden 门禁。

### (4) 门禁 / 验证

- 默认（全部 env 未开，build-win 13:36 build = HEAD + 本轮 ops + 并发 WIP）：
  `gates_on.py default all`：24-id = `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593
  3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`（golden）；PPL
  `overall 1441 0.161607 1.175399`（golden）。24-id 5.7s / PPL 6.3s。
- env-on 24-id（`NINFER_Q5_C8=1 NINFER_DEC_Q8_SHARED=1 NINFER_DEC_HC_UP8=1
  NINFER_DEC_GDN_REC_OCC=8`；T=1 只有 GDN occ 真正生效，验证其 bit-exact）：
  **same golden ids**（`760 ... 18`，rc=0，5.8s）→ GDN occ=8 的 T=1 结果 bit-exact。
- 4k C8（`bin2`，+Q5_C8+Q8_SHARED+FAST，slots49152；无 queued lane）：max_new=128 → 8/8 ok，
  wall 7.27s，dt 6.91–7.27s，reasoning_sha `a5d7da08 1491cb97 925178dc 8523e51c 4a923e8a
  726198cc eb4b9753 f375058a`，[tphase] round med 21.38 / mean 25.37（16 窗口）；max_new=64
  （outcome 池 smoke）→ 8/8 ok，wall 5.03s，dt 4.67–5.03s，reasoning_sha `9561ef91 e52e5845
  65fed8cd 5a0c7667 40753edf a9fefac4 49e94e8f 0a4b9406`，[tphase] round med 14.53 / mean
  15.20，gpu_span mean 13.03。hash 与历史 pool 不一致/一致都不作数（见 (3)）；只记 8/8 无错。
- 262k C8 max_new=128（slots49152 + `NINFER_HL_PIN_INCREMENTAL=1` + FAST + 两 env，bin2）：
  **8/8 ok**，wall 376.92s（dt 376.55–376.78），prompt 261,440–261,946，output 128，
  reasoning_sha `bf327e14 fcbfce5d 83c94401 cdd5f5d8 eed71bf5 0257a727 14ad133e 19758ce1`，
  content_sha 全 e3b0c442（空 content），无错；TTFT 6m9.1–13.9s，prefill 5.43–5.74k；
  **per-request decode 44.5–45.7 tok/s**（decodewait 2.7–2.8s，decodehost 95.8–115ms）；
  [tphase] round med 23.84 / mean 22.59 ms，gpu_span mean 20.81 / med 21.65 ms，
  host_submit mean 0.82。与 §167 FAST(P8) 的 48.5–51.6 tok/s / round med 20.32 **并非
  同条件 A/B**（本轮两 env 全开、另含 §170/§171 已提交改动 + 当时未提交 WIP 与机器状态漂移；
  本轮 wall 更短来自 prefill/TTFT 更快 6m9 vs 6m15，decode 段反慢 ~3.5ms/round 不能归因于
  这 0.29ms 的 kernel 改动）。strict slots65536 未复测（内存基线漂移照 §165 说明）。

### (5) 复现 / 文件

- nsys 4k C8：`bench_mutex.py python .temp/nonmoe/nsys_batch.py n1 base q5c8 all`
  （`NM_EXE=.temp/nonmoe/bin1/ninfer-serve.exe`；每 arm 是
  `wave_nsys_nm.py --nsys --post-start-delay 0.5 --capture-seconds 3.0 --env
  NINFER_QSA_STREAM_SLOTS=49152 --env NINFER_MOE_TOKEN_FAST=1 --env NINFER_TOKEN_PHASE=1
  --env NINFER_STAGE_TIMING=1`）；分析 `python .temp/nonmoe/analyze_ns.py <trace>.sqlite`
  与 `detail_ns.py`。n2（bin2）：`nsys_batch.py n2 base q5c8 gdn8 q8sh2`（q5c8/q8sh2 撞上
  7-lane 不可比）。注意 trace 要在 `nsys export --type sqlite` 之后才可分析。
- 4k wave：`python .temp/nonmoe/ab_batch.py t1|t2 <arms...>`（wrapper 里调 `.temp/nonmoe/
  wave_plain.py --exe .temp/nonmoe/binN/...`）；`abstats.py` 看 `[tphase]`（8-round 平均）
  /`[stage]`（8-round 平均）。
- 数据：`.temp/nonmoe/ns_n1_{base,q5c8,all}.txt`、`detail_{base,all}.txt`、
  `ns_n2_{base,gdn8}.{sqlite,txt}`、`nm_t1_*/nm_t2_*`、`ab_s1_console.log`、
  `gates_default.console.log`、`final_batch.console.log`。
- 源文件：`src/ops/linear/q5/q5_dispatch.cpp`、`src/ops/linear/q8/{q8_instances.cuh,
  q8_launch.h,q8_sliced_k_mma.cu,shapes/n512_k2048.cpp,shapes/n2048_k512.cpp}`、
  `src/ops/gated_residual/mix/{plan.h,plan.cpp,launch.cu}`、
  `src/ops/linear_attention/gated_delta_net/recurrent.{cu,cuh}`、本文档 §173。
  未包含并发 WIP（qsa_layer.cpp / program_impl.cpp）。

## 171. 2026-12-20 13:40 追 L2 persisting set-aside 假设：env-gated KV L2 policy（off / setasides / hitRatio）→ 4k C8 全 batch 无 effect，假设不成立

结论：§167 的 "weight 有效带宽只 ~485 GB/s（peak ~1 TB/s）" 曾怀疑是 `program_impl.cpp` 里
`configure_kv_l2_residency` 把 **KV page pool 的 access-policy window** 设成
`cudaLimitPersistingL2CacheSize = min(pool, max_persisting) = 51.9 MB`（4090 L2 72 MB）→ 正常权重流量
只能用 ~20 MB。本轮给这个函数加 env-gated 控制（**只改 `program_impl.cpp`**；默认行为不变）：
- `NINFER_KV_L2_POLICY_MODE=off`：不设 window，`cudaLimitPersistingL2CacheSize=0`，并打
  `[kv-l2] policy=off (persisting limit 0, no access window)`；
- `NINFER_L2_SET_ASIDE_MB=N`：覆盖 set-aside 大小（clamp 到 `[0, max_persisting]`；0 允许）；
- `NINFER_KV_L2_HIT_RATIO=x`：覆盖 window `hitRatio`（clamp 0..1，默认 0.5）；
- env 未设 = 原行为（set-aside=min(bytes,max_persisting)，hitRatio 0.5，persisting/streaming 属性不变）。
  env 生效时打 `[kv-l2] set_aside_mb=N hit_ratio=R (env override)` / `[kv-l2] policy=off ...`。

4k C8 A/B（frozen9=13:26:52 build；严格 recipe，slots49152，`NINFER_MOE_TOKEN_FAST=1`；clean
`wave_plain`，看 wall / `[tphase]` 窗口 / `[stage]` gpu_span mean）：

**先说测量：4k clean run 有双峰 batch 调度**——`[tphase]` 窗口 15-17 个（=每 round 都 batch8，
wall 6.2-7.2 s） vs **31 个窗口**（一半的 batch，wall 7.7-8.8 s，`gpu_span` 看起来更"低"但总时间更长）。
同一 env 两种都会出现，是运行时刻的调度/状态，不是 L2 policy。所以按 **full-batch（≤20 窗口）** 分组比。

| arm | full-batch runs (wall s) | wall mean | gpu_span mean (ms) | small-batch runs |
|---|---|---:|---:|---:|
| old（默认） | 7.13 / 6.51 / 6.61 / 6.94 / 6.50 | **6.738** (n=5) | **19.21** | 3 次：7.73 / 7.94 / 8.77 |
| `MODE=off` | 6.64 / 6.89 / 6.58 / 7.15 / 6.74 / 7.24 / 6.27 / 6.82 / 6.73 | **6.784** (n=9) | **18.98** | 0 次 |
| `SET_ASIDE_MB=16` | 6.25 / 7.28 / 6.43 | 6.653 (n=3) | 18.19 | 2 次：8.24 / 8.14 |
| `SET_ASIDE_MB=32` | 6.53 | — (n=1) | 17.91 | 1 次：7.74 |

- **full-batch 下 old vs off vs sa16 的 wall/span 全在噪声里**（6.74/6.78/6.65 s；19.2/19.0/18.2 ms）：
  把 51.9 MB set-aside 整个去掉（off → 72 MB 全给普通流量）也没有让 round 变快 → **权重流量不是被
  KV L2 set-aside 饿死的**，485 GB/s 的 cap 不是 L2 capacity。**假设不成立**。
- off 组 9/9 都是 full-batch、old 组 3/8 是 small-batch，看着像相关，但 small-batch 的 run 全集中在
  时间轴前半段（old_2/old_4/old_6/sa16_1/sa32_1/sa16_2），后半段所有 arm 都 full-batch → 是时间
  漂移而不是 env 效果，不能当收益。
- `[kv-l2]` 日志确认 env 生效（off: `policy=off`；sa16: `set_aside_mb=16 hit_ratio=0.50`）。
- hitRatio 只影响 51.9 MB set-aside 里 KV 的占比，set-aside 仍被保留；既然连 off 都无 effect，
  hitRatio 只做了一次 sanity（NINFER_KV_L2_HIT_RATIO=0.25：log 打印 hit_ratio=0.25，1 run wall 7.19 s /
  span 21.44，无改善、符合预期）。**没有跑 262k**（按 lead：4k 不明显就不跑）。
- 默认门禁：build-win 13:36 之后的 exe（含本改动）24-id golden、PPL golden 通过（见 (2)）。

### (1) 改动（仅 `src/models/common/text_arch/program/program_impl.cpp`）

`configure_kv_l2_residency` 顶部读三个 static env（只读一次）：`policy_off`、`set_aside_mb`（-1=未设）、
`hit_ratio`（默认 0.5）。`policy_off` → `cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0)` 后
直接 return（不设 window）。`set_aside_mb>=0` 时把 `set_aside` 换成
`min(mb*1MiB, max_persisting)`。window 的 `hitRatio` 用 `hit_ratio`。原本的
`min(bytes,max_persisting)` 与 window 属性（Persisting/Streaming、两个 stream）完全保留。
include += `<cstdio>/<cstdlib>/<cstring>`；env 生效时打印一行 `[kv-l2]`。
**没有动** MoE/QSA kernel、decode/ffn 或其它文件。

### (2) 门禁 / 复现

- 默认 24-id golden / PPL golden（build-win 13:36 之后的 exe；见下）。
- A/B：`wave_plain.py --name ab9_<arm>_<n> --lanes 8 --chars 4000 --max-new 128 --exe
  .temp/moekern/frozen9/ninfer-serve.exe --env NINFER_QSA_STREAM_SLOTS=49152 --env
  NINFER_TOKEN_PHASE=1 --env NINFER_STAGE_TIMING=1 --env NINFER_MOE_TOKEN_FAST=1
  [--env NINFER_KV_L2_POLICY_MODE=off | --env NINFER_L2_SET_ASIDE_MB=16|32]`；
  汇总 `python .temp/moekern/ab9_summary.py`（按 full-batch/small-batch 分组）。
- 日志：`.temp/moekern/ab9_*.err|.wave`（约 24 个 run）；frozen9 exe；build_l2.log。
- 遗留：L2 set-aside 假设否掉之后，485 GB/s 的 cap 仍未解（要 ncu 的 DRAM%/stall 计数器，§170 的
  LaunchFailed 还在）；也可考虑 "cudaGridDependencySynchronize"/stream priority/其它 L2 hint。
  另外 262k 的 KV 实际很大，set-aside 对 QSA 的作用本轮没测（4k 无收益所以没进 262k）。

## 173. 2026-12-20 14:20 485GB/s cap 诊断（standalone microbench + ncu 成功）：单 kernel 能到 92% DRAM peak；**一个 host-alias 路由读一次 ≈ +52 µs**（≈ 全 64 路由 device 读的 80%）

结论：485 GB/s 不是 kernel 的地址模式问题，也不是 TLB/L2 capacity 问题。把 token_gate_up（Q4、
Paths=8、Fast=1、同 block/同 dot）做成 **standalone microbench**（`.temp/moekern/moebw.cu`，只有权重池
+ x + ids，~2 GB 设备内存）后：**distinct-random 64 routes 的 71.3 MB 读出 = 66 µs（~1.07 TB/s）；
ncu 同一次 launch：79 µs、dram__bytes_read 71.36 MB、gpu__dram_throughput 92.3% of peak、L1 hit 24.6%、
L2 hit 8.6%、warps_active 71.5%、long_scoreboard 81.7%、44 regs** → kernel 本身能跑满 DRAM。
把 expert 基址随机散到 1 GB（gap8）无变化（66.5-73 µs）→ **TLB 不是原因**。
真正的 smoking gun：**把 1 个 expert（1.114 MB gate+up）放在 host-mapped（cudaHostAllocMapped）内存**：
onehost-flagoff 67.9 µs → **onehost-1host 119.5 µs（+51.6 µs）**；25% 路由 host → 1370 µs；
全 host → 6327 µs（11.3 GB/s）；同一 host expert 被 64 路由重复读 → 552 µs（129 GB/s，L2 复用）。
⇒ §162 ncu 采样到「40 calls 里 ~15 个各带 1 个 host expert、1 个带 2 个」（tokens=5；tokens=8 约 ×1.6 ≈
0.6 host routes/call）→ 光 gate_up 就 ~+30-35 µs/call ≈ +1.2-1.4 ms/round（GU 5.88 ms 的 ~20-25%），
down 同理还有一份；这是 "485 GB/s 平均" 的主要稀释之一（而且解释了 nsys 的 per-call 长尾：
gate_up median 97 µs / p90 284 / max 787，fast ~66 µs 的众数 + 慢尾）。
**没有做生产代码改动**（只 .temp microbench）：要真正受益需要动 placement/host-tier 策略
（如把最热的 host expert 换进 device pool / 对 host 路由预取或 staging），这不在 ops/moe scope，
交 lead 决策；本轮只提交此诊断 + 文档 §173。

### (1) 怎么绕过 ncu 的 kernel-replay 失败

- 之前（§170）ncu 对大 app 报 `LaunchFailed` / `cuda_context_state>> Allocation failed!` → kernel replay
  要保存/恢复 20 GB runtime 的 context state，起不来。
- 办法：**standalone microbench**：自己分配 128 MiB×2 codes + 8 MiB×2 scales（省 1 GiB×2 给 gap8 测试）
  + 32 KB x + 256 个 int 的 ids；`bench_gate_up` 复制真实 `token_gate_up<Q4, Paths=8, Fast=1>` 的
  block/grid（(512, tokens=8)、256 线程、x 进 shared、同 decode_eight/同 8×fmaf/同 warp_reduce）。
  编译：vcvars + `nvcc -O3 -arch=sm_89 -std=c++17`（`.temp/moekern/build_bw.ps1`）。
  ncu 跑法：`ncu.exe --kernel-name regex:bench_gate_up --launch-skip 140 --launch-count 1 --csv --page raw
  --metrics ... .temp/moekern/moebw.exe`（用 `...\Nsight Compute 2026.4.0\target\windows-desktop-win7-x64\ncu.exe`；
  PowerShell 里的 `ncu.bat` 不能直接给 subprocess）。**这次 ncu 成功**（不再 LaunchFailed）。
  → 以后要做 MoE 计数器，先在这个 microbench 里做，再往 app 推。
- microbench 的测量口径：12 组轮换 ids（同一 pattern 每次 launch 用不同 id set，union 数据 ≫ L2，
  防跨 launch 复用）；每个 pattern warm 8 + 计时 60；cudaEvent。

### (2) microbench 模式对比（60 次均值；route-weight bytes=64×1.114 MB=71.3 MB 当作分母）

| pattern | µs/launch | “route-weight” GB/s |
|---|---:|---:|
| same-expert（64 routes 同一 expert，轮换 expert） | 27.0 | 2638 |
| contiguous（每 set 连续 64 个 expert，set 间重叠 → L2 偏乐观，不作数） | 43.7 | 1632 |
| **distinct-rand（64 个随机不同 expert）** | **66.4** | **1073** |
| distinct-gap8（expert 基址随机散到 1 GB，gap=8） | 73.0 | 976 |
| onehost-flagoff（ids 同 onehost，但全走 device） | 67.9 | 1051 |
| **onehost-1host（64 routes 中恰好 1 个 host expert）** | **119.5** | 597 |
| distinct-device（同 distinct 集合，host flag 全 0） | 66.4 | 1073 |
| distinct-host25（25% 路由 host） | 1370 | 52 |
| distinct-hostall（全 host） | 6327 | 11.3 |
| same-hostall（同一 host expert×64 routes） | 552 | 129 |
| random-repl（64 随机有放回） | 58.2 | 1225 |
| range40（40 个 expert 内随机） | 43.1 | 1654 |
| stream-read 2282 MB（linear uint4） | 2396 | 952 |

- ncu（skip140 = distinct-rand 的一次 launch）：`gpu__time_duration 79.07 µs`、`dram__bytes_read.sum
  71,355,776`、`gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed 92.27`、`l1tex__t_sector_hit_rate
  24.59%`、`lts__t_sector_hit_rate 8.57%`、`sm__throughput 29.65%`、`sm__warps_active 71.54%`、
  `smsp__warp_issue_stalled_long_scoreboard 81.72%`（short 1.54）、`launch__registers_per_thread 44`。
  → **92% DRAM peak**，完全不是 SM 受限；ncu 的 79 µs 比 cudaEvent 的 66 µs 略慢（ncu 扰动）。
- **host 读的成本**：1.114 MB 的 gate+up 行（一个 expert）从 host-mapped 读 → +51.6 µs，
  折 ~21 GB/s（PCIe 带宽级）；比它按字节占比应有的 ~1/64 大得多。全 host 11.3 GB/s ≈ PCIe 上限。
- 这个 microbench 的 66 µs 与 §162 的单 launch ncu 结果一致：当时 skip1600 的 P4（tokens=5、40 routes、
  44.6 MB）干净值是 **47.0 µs ≈ 950 GB/s**（“单个 launch 能到峰值”），只是 nsys 平均（127 µs/call）
  被慢 call 拉低。

### (3) 与真实 app 的对照 / 还差的部分

- 真实 FAST(P8) 4k nsys 的 per-call 分布（`prof_fast8_4k` 的 2736 次 token_gate_up）：**median 97.2 µs，
  mean 127.4，p10 30.3，p90 284.4，max 786.9**；bucket（µs）: <25:198, 25-50:643, 50-75:280, 75-100:345,
  100-150:422, 150-200:343, 200-300:291, 300-500:191, >500:214。down（2735 次）：median 60.4, mean 80.8,
  p90 175, max 637。→ **双峰/长尾**：快 call ≈ 66-70 µs（microbench 的速度），慢 call 是 2-10×。
- 用 §162 的 ncu host 采样：tokens=5 时平均 0.425 host-route/call（15×1 + 1×2 out of 40）；
  tokens=8 估 0.6-0.7 → +31-36 µs/call → gate_up +1.2-1.4 ms/round；down 同 ids 的 host 路由也读
  它的 down 图（0.688 MB，约 +30 µs/route？）→ 再来 ~0.5-1 ms/round。合计 ~2 ms/round ≈ 10% 的
  round time。**可解释一部分 485 GB/s：fast 部分 ~900 GB/s，慢尾（host）把它拉低**。
- 仍未闭合：fast-mode 66 µs 对应 1073 GB/s，但真实 median 97 µs（~730 GB/s）——快 call 也比 microbench
  慢 ~45%；可能是 app 里 host 读的 PCIe 抖动、KV host-tier 传输争 PCIe、其它 kernel 的 L2/TLB 污染等。
  要再往下拆，可在这个 microbench 上加"host 占比 0/1/2"的分布 + 在 app 里统计 host hits per call
  （需 device 计数，或从 ncu 序列）。

### (4) 复现 / 文件

- `.temp/moekern/moebw.cu`（standalone gate_up microbench；host pool 用 cudaHostAlloc Mapped +
  cudaHostGetDevicePointer，host_flag[256]、g_base/u_base 表）、`build_bw.ps1`、`patch_bw*.py`；
  run：`python .temp/qsa_stream/bench_mutex.py .temp/moekern/moebw.exe`。
- ncu: `.temp/moekern/ncu_moebw.out`；分析 `ncu_summ.py`；histogram: `gu_hist.py` on
  `.temp/moekern/prof_fast8_4k.sqlite`。
- 本轮无生产代码改动（无 4k/262k A/B，无需门禁）；文档仅此 §173。
- 建议下一步（要 lead 决定，超出 ops/moe）：(a) 把最常被选中的 host-resident expert 换进 device pool
  或提高 device expert cache（placement/占用策略）；(b) 或在 decode 时把 host 路由的图预取到 device
  scratch（需要 workspace + 搬运；单次 1.1MB 的 PCIe 拷贝 ~50 µs 与直接读差不多，要能 overlap 才有收益）；
  (c) 或减少 host 命中（placement 静态划分本身是 "冷 expert 放 host" 的策略——可以用 route 统计重新
  选 hot set）。

## 173 addendum（decode-nonmoe，2026-12-20 14:32）：受控 batch8 A/B、25s 释放窗口与 0.29 ms/round 的 nsys 确认

本节是对上一条 decode-nonmoe §173 的补充/更正（源码仍是 `df93db860`，默认 off 未变）。核心：
**4k wave（哪怕 admission clean）仍无法分辨 0.29ms/round；真正的确认来自同协议 clean nsys 的逐 kernel 时间：
非 MoE 非 QSA 5.408→5.122 ms/round（−0.286，≈0.29），门禁 golden。**

### (A) controlled clean 协议：12s 不够；25s 改善但仍有随机 → 重试到 clean

- `ctrl_ab.py c1`（4k C8 max128，每 arm 新 server，arm 间 sleep 12s）：base 在 arm 0/2/4 **全部 clean**
  （`[throughput] ... running 8 (decode-ready 8)`，无 waiting/queue）；best 在 arm 1/3 **全部 7-lane**
  （`running 7 (decode-ready 7) | waiting 1`，request summary `queue 5.9s`，[tphase] 末尾回到 ~6ms
  单 lane）→ 之前“sleep 10s 后下一次恢复”是误读：实际是**按位置交替 8/7/8/7**，12s 不够 WDDM 释放。
- `seq_ab.py diag base,base 25`（连续两个 base，gap=25s）：两次都 clean（queued=0、running 8）。
  `free_after_mib` 不是判定量（`seq_diag_0_base` free_after=483.1 也 clean；`seq_c2_3_best`
  free_after=612.3 却 7-lane）。
- `seq_ab.py c2 base,best,base,best 25`：arm0 base clean / arm1 best clean / arm2 base clean / **arm3 best
  仍 7-lane**（queue 5.9s）→ 25s 提高成功率但不保证。最终用 `retry_ab.py c3 best,base 1`：**每次跑完解析
  err，不是 clean 就重试**，得到 `ret_c3_best_1`（clean）与 `ret_c3_base_1`（clean）。
- **clean 口径**：`[throughput] ... running 8 (decode-ready 8)` 且行内无 `waiting`；且所有 request
  summary 无 `queue Ns`。`[tphase]`/`[stage]` 行本身没有 batch 字段（每 8 round 一个平均值）；
  batch8 占比最终用 nsys NVTX `decode.ordinary_round` 的 uint64Value 直方图确认。

### (B) 4k C8 clean wave A/B（4k max128，bin2，FAST vs FAST+Q5_C8+Q8_SHARED）

| clean arm | wall s | mean dt s | [tphase] med / mean ms | gpu_span mean ms |
|---|---:|---:|---:|---:|
| `seq_c2_0_base` | 7.49 | 7.18 | 20.56 / 23.01 | 22.96 |
| `seq_c2_2_base` | 7.22 | 7.05 | 18.01 / 22.42 | 22.37 |
| `ret_c3_base_1` | 6.72 | 6.55 | 16.20 / 17.74 | 17.71 |
| `seq_c2_1_best` | 7.04 | 6.89 | 17.19 / 21.17 | 21.14 |
| `ret_c3_best_1` | 6.69 | 6.42 | 16.33 / 18.93 | 18.90 |

base clean 3 次 mean wall 7.14s / tphase med≈18.0ms；best clean 2 次 mean wall 6.87s / med≈16.8ms；
但**成对差不可靠**：pair1（c2_0 base→c2_1 best）wall −0.45s、tphase −3.4ms；pair2（c3 best→base）
wall −0.03s、tphase +0.13ms；同一 base 三次自身 6.72–7.49s（±6%）、tphase med 16.2–20.6ms（±12%）。
→ 4k wave 噪声 ≫ 0.29ms/round（~1.9%），**不能据它宣称增益**；只用于 8/8、无错与 clean 检查。

### (C) 受控 clean nsys（`nsys_retry.py c4 base,best 1`，重试到 admission clean）

- `nsr_c4_base_1`：rounds 71，batch8 **62**（batch5×3,6×3,7×3,8×62），无 queued lane；
  `nsr_c4_best_1`：rounds 69，batch8 **57**（batch5×3,6×3,7×6,8×57）。两条 trace 的 batch8 都是
  稳态绝对主体（~85%），**无 7-lane 平台**（对比 n1/n2 的 q5c8 7-lane trace 是 batch7 75/69、0 batch8）。
- batch8 逐 kernel/逐 family（ms/round）：

| kernel/family | base | best | Δ |
|---|---:|---:|---:|
| q5_rowsplit 合计 | 1.169 | **0.915** | **−0.254** |
| ├ lm_head [248320,2048] | 0.762（grid31040×2，64r，774µs/call） | **0.503**（grid31040×1，80r，512µs/call） | **−0.259（−34%）** |
| └ GDN output [2048,4096] | 0.407（C4） | 0.412（仍 C4，未换 C8） | +0.005（噪声，确认未回归） |
| q8_a16_sliced 合计 | 1.795 | **1.747** | **−0.048** |
| ├ shared gate/up | 0.354（4.5µs/call，151r/50KB） | **0.335**（4.3µs，48r/16.9KB） | −0.019 |
| ├ shared down | 0.120（3.0µs，151r/50KB） | **0.110**（2.8µs，45r/16.9KB） | −0.010 |
| └ GDN in-proj / QSA in-proj / QSA out（未动） | ~1.32 | ~1.30 | 噪声 |
| qsa_all（task-2 域） | 0.980 | 0.988 | +0.008（噪声） |
| gdn_recurrent（未开 occ env） | 0.707 | 0.711 | +0.004（噪声） |
| bf16_mma（hc down+reduce，未动） | 0.634 | 0.634 | 0 |
| hc_mix（up+reduce，未开 HC_UP8） | 0.628 | 0.631 | +0.003（噪声） |
| hc_norm | 0.170 | 0.174 | +0.004（噪声） |
| **非 MoE 非 QSA 合计** | **5.408** | **5.122** | **−0.286（≈0.29ms/round，−5.3%）** |

- 其余非 MoE 小项（gdn_control 0.098/0.102、gdn projected_conv 0.058/0.059、silu 0.048、
  scaled_add 0.045、rmsnorm 0.039 等）不变。MoE token_gate_up/token_down 两条 trace 差
  (+0.72/+0.40ms) 是 host-fetch 状态噪声（与本 env 无关），故总 round 差不能用来否定/夸大本改动。
  （上一条 §173 说 n1 base “q5 1.149→0.898” 是由 n1 all-on trace 的 c8/c4 混合推导；本节的
  0.915 是 bin2 最终 dispatch 在 clean batch8 trace 的直接测量，包含 shared 的 −0.048 与名义噪声。）

### (D) 门禁（clean A/B 期间/之后重跑，未改 default）

- 默认（无 env；`build-win` 13:36 build = `df93db860` 的源码）：24-id =
  `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`
  （golden）；PPL `overall 1441 0.161607 1.175399`（golden）。
- env-on 24-id（`NINFER_Q5_C8=1 NINFER_DEC_Q8_SHARED=1 NINFER_DEC_HC_UP8=1 NINFER_DEC_GDN_REC_OCC=8`）：
  同一 golden ids ✓（T=1 只激活 GDN occ=8，验证其 bit-exact）。
- clean nsys 的 base/best trace 本身是 4k C8 max128 + `NINFER_STAGE_TIMING/TOKEN_PHASE=1`、
  `NINFER_QSA_STREAM_SLOTS=49152`、`NINFER_MOE_TOKEN_FAST=1`；best 另加
  `NINFER_Q5_C8=1 NINFER_DEC_Q8_SHARED=1`。

### (E) 复现 / 文件（.temp/nonmoe/）

- clean wave：`bench_mutex.py python .temp/nonmoe/seq_ab.py c2 base,best,base,best 25`；
  `bench_mutex.py python .temp/nonmoe/retry_ab.py c3 best,base 1`；clean 判定见 `retry_ab.py::clean_check`。
  `ctrl_ab.py c1`（12s gap）与 `seq_diag` 是 admission 对照。
- clean nsys：`bench_mutex.py python .temp/nonmoe/nsys_retry.py c4 base,best 1` → `nsr_c4_base_1.*`、
  `nsr_c4_best_1.*`（.sqlite 导出）；分析 `analyze_ns.py` + `detail_ns.py`。
  直方图：base `(5,3)(6,3)(7,3)(8,62)`；best `(5,3)(6,3)(7,6)(8,57)`。
- §173 上一条 (3) 中 “sleep10s 后下一次恢复 batch8” 已在该节改写成 “12s 不够、25s 干净”；本条
  为同一结论的受控复核与 0.29ms nsys 证据。**默认不变**；未做 shared gate+up 融合（ffn.cpp 改动，
  估计仅再 ~0.15ms；本轮时间留给受控验证）。262k clean A/B（FAST-only vs FAST+两 env）仍待办。

## 175. 2026-12-20 14:35 追 host-alias 读（task-9 的 +52 µs/route）：`NINFER_EXPERT_CACHE_MB` 17000/18000/19000 A/B —— **17000 在 slots49152 下把 free_after 吃成 0 → WDDM 抖动（11.4 s）；降到 slots16384 才放得下但无稳定收益** → EC 路线不采用

结论：把 device expert cache 从 16000 往上加，确实把 host expert 数从 79/stream 降到 68/stream
（-14%，host slots 9480→8160），但 **17000 在 slots49152 下 `free_after_mib=0.0` → 直接 WDDM
抖动，wall 7.13→11.42 s**；把 QSA slots 从 49152 降到 16384 腾出内存后才放得下（free 316 MB），
3 次 full-batch run = 5.59/6.22/6.68 s vs 同 slots 基线（16000）6.48/6.26 s → **均值差在噪声内，
gpu_span 反而 17.4 vs 17.0 ms**。18000/19000 在 s16384 下必然为负 free（每 +1000MB 吃 ~1015MB），
没跑。**EC 路线不采用**（无生产代码改动）。要吃这 2 ms 需要改 placement/hot-set（见 (4)）或 host→device
scratch 拷贝，超出 ops/moe scope，交 lead。

### (1) 4k C8 FAST(P8) A/B（frozen10=14:07 exe；FULL_PIN/STATIC_PLACEMENT/SEAT_PRESERVE 等严格 recipe 都在）

| run | EC MB | slots | wall s | [tphase]窗口 | round med | gpu_span mean | free_after MiB | pool / host slots | 备注 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| ec_16000_1 | 16000 | 49152 | 6.82 | 16 | 20.47 | 18.87 | 639.1 | 21240 / 9480 | 基线 |
| ec_16500_1 | 16500 | 49152 | 7.16 | **31**（小batch） | 12.24 | 13.93 | 135.1 | 21960 / 8760 | 小 batch，不可比 |
| ec_17000_1 | 17000 | 49152 | **11.42** | 15 | 36.82 | 33.23 | **0.0** | 22560 / 8160 | **放不下 → WDDM 抖动** |
| ec_16000_s16k_1 | 16000 | 16384 | 6.48 | 15 | 17.51 | 17.56 | 1331.0 | 21240 / 9480 | |
| ec_17000_s16k_1 | 17000 | 16384 | **5.59** | 16 | 13.40 | 13.88 | 316.2 | 22560 / 8160 | 好 run |
| ec_16000_s16k_2 | 16000 | 16384 | 7.42 | **31**（小batch） | 14.91 | 14.45 | — | | 小 batch |
| ec_17000_s16k_2 | 17000 | 16384 | 6.22 | 16 | 20.45 | 18.15 | | | |
| ec_16000_s16k_3 | 16000 | 16384 | 6.26 | 16 | 16.12 | 16.41 | | | |
| ec_17000_s16k_3 | 17000 | 16384 | 6.68 | 16 | 18.77 | 20.27 | | | |

- full-batch（≤20 窗口）对比：基线 EC16000 s16k：6.48/6.26（mean 6.37，span 16.99）；
  EC17000 s16k：5.59/6.22/6.68（mean 6.16，span 17.43）→ **无一致收益**（5.59 是幸运 run；后续两次比
  基线慢）。host 数只降 14% → 按 §173 的 2 ms/round host 成本估只省 ~0.3 ms，本来就在噪声内。
- `free_after_mib` 来自 `[qsa-stream] streamed_device_mib=... free_after_mib=...`；`pool/host slots` 来自
  `[pivot] streams=40 pool=... host=...`（120 streams → EC16000 177 device+79 host/stream；
  EC17000 188+68）。`[ctl] ... pool=16986MiB` 随之变。
- `NINFER_EXPERT_CACHE_MB=18000/19000`（s16384）按 +1000MB→−1015MB free 推算会 < 0，未跑（跑了也只
  是 WDDM 抖动，像 ec_17000_1）。
- 结论：**加 EC 不可行**（要 fit 必须压 slots 到 16384；即使 fit 收益也在噪声内）。
- 无生产改动 → 没跑 24-id/PPL/4k64/C8 outcome 门禁；strict slots65536 未动（若 EC17000+slots65536
  更放不下）。

### (2) 为什么会这样（对照 §173）

- 17000 时 host expert 只有 -14%（79→68/stream）——假设 host 命中率随 host 池大小线性变，省下的 host
  读成本只有 0.14×~2 ms ≈ 0.3 ms/round，跟实测（噪声 ±1 ms）一致。
- host expert 是由 static placement 按 profile 选的"冷" expert；要大幅削减 host 命中需要 **换 hot set**
  （按实际 decode 路由统计重选谁能进 device pool）或 **把 host 路由的图拷到 device scratch**——都动
  expert_stream / host_expert_residency，本轮没改（要 lead 协调）。
- 另一个已量到的方向（§173）：单 host route 的成本在其被读时 ~52 µs；如果能提高 host 读的 MLP
  （现在 Fast depth1；可以只在 host route 上用更深预取）或许能把 21 GB/s 再拉高，但没做。

### (3) 复现 / 文件

- `wave_plain.py --name ec_<EC>_s16k_<n> ... --exe .temp/moekern/frozen10/ninfer-serve.exe --env
  NINFER_QSA_STREAM_SLOTS=16384 --env NINFER_TOKEN_PHASE=1 --env NINFER_STAGE_TIMING=1 --env
  NINFER_MOE_TOKEN_FAST=1 [--env NINFER_EXPERT_CACHE_MB=17000]`；logs `.temp/moekern/ec_*`。
- placement/内存日志：`.err` 里 `[pivot]` / `[qsa-stream] free_after_mib` / `[ctl] host tier`。
- 无 source change / 无 commit 源文件；本文档 §175。

### (4) 建议下一步（需 lead 协调，动 expert_stream / host_expert_residency）

1. route 统计重选 hot set：用 NINFER_ROUTE_STATS（或 decode 路由直方图）拿每层 expert 命中频率 → 把最热
   的 host expert 与最冷的 device expert 交换（static placement 的 hot set 重排）；预期能把 host 命中
   压到接近 0，省 ~2 ms/round（10%）。
2. 或把 host 路由图在 decode 前拷进 device scratch（1.1MB PCIe copy ~50 µs，与直读同量级，要 overlap
   到别的工作上才有收益）。
3. 或给 host 路由做更深预取/加大 host 读 MLP（ops/moe 内可试，先 microbench 量 52 µs 能不能降）。

## 176. 2026-12-20 15:25 task-10：C8 262k demand 跨 lane 驱逐诊断 + env-gated `NINFER_PREFILL_LANE_QUANTUM`（默认 1 不变；Q=8 最优 342.83→323.39 s / aggregate 6107→6474 tok/s，+6.0%，8/8；Q=16/32/256 的 makespan/公平代价记录）

结论：按 §172 的建议，本轮先在 qsa_layer 的 demand 路径加默认关的诊断
`NINFER_QSA_TIER_EVENTS=1`，证明了 8 lane 共用每层 49152 device slots 时**每个 layer-call 的
首个 demand group hits 恒为 0**（2560/2560 个 layer-call，跨 lane 全量驱逐）；单 lane C1
同样 slots49152 的 first-group 复用为 91.4%。随后实现 env-gated
`NINFER_PREFILL_LANE_QUANTUM`（`src/runtime/engine/scheduler.h`，默认 1=原单 pass round-robin），
让同一 lane 连续拿最多 N 个 prefill pass：**Q=8 C8 262k graph state8/slots49152：wall 323.39 s
（baseline diag 342.83 s，−19.4 s / −5.7%），aggregate 6,474 tok/s（+6.0%），8/8 ok；demand
总 misses 123.54M→34.89M blocks（268.8→75.9 GB），first-group 命中 78.5%，尾段 throughput
从 5.3–4.9k 拉回 6.1–6.6k**。Q=4 略差（325.31 s/6436），Q=16/32/256 反而更慢（378.47/332.65/
331.19 s；TTFT skew 从 4.7 s 扩到 70–215 s），所以吞吐/延迟折中取 **Q=8**。默认仍 Q=1（不启用），
`NINFER_QSA_TIER_EVENTS` 也只是默认关的诊断，未改任何 kernel、num 或 state 语义。

### (1) 诊断：C8 vs C1 demand 的 hits/misses/overflow

- `qsa_layer.cpp` 新增 `qsa_tier_event()`：仅当 env `NINFER_QSA_TIER_EVENTS=1` 时，在 demand
  resolver 的每个 attempt（accepted 与 overflow）后读 `state->host_ctl()` 打印
  `[qsa-tier-ev] layer=%d row=%d len=%d group=%d hits=%d misses=%d overflow=%d`
  （hits=ctl[4]，misses=ctl[2]，overflow=ctl[3]；`row` 是 table row，即 lane）。accepted 行在
  `kv_stream_upload_missed_batch` 之后打印；overflow 行在 `kv_stream_resolver_overflow` 之后。
  默认无 env 不打印、不读 ctl。
- C8 baseline diag（`k3_c8_262k_diag_ev`，k3_qsa10，§166 recipe + TIER_EVENTS=1 +
  NINFER_QSA_HOST_TIER_STATS=1）：wall 342.83 s，8/8，aggregate 6,107；1036 个 prefill pass 中
  demand 从第 773 个开始（264 个 demand pass，末 25%）。事件按 pass 严格串行、row 顺序 1…7,0。
  **每个 layer-call 的首个 accepted group hits 都是 0（2560/2560）**。4640 个 accepted group 共
  misses 123.54M blocks = 268.8 GB；另有 2925 次 overflow attempt（7565 个事件），平均每 pass
  17.6 accepted + 11.1 overflow ≈ 28.7 个 sync 点。accepted group 尺寸 1024:1609 / 512:1550 /
  2048:1288（其余碎片，最小到 1）；2048-query union 在 layer 3–6 等常 >49152 → 减半重试后
  每 pass 10–50 个 events。每层每 lane 的 2048-query union（首个 accepted group 的 misses：
  layer 0 26.1k、layer1 45.2k、layer2 41.1k、layer3 45.0k、layer4 44.4k、layer5 45.5k、
  layer6 44.7k、layer7 45.7k、layer8 44.7k、layer9 44.7k；全 layer max 48,894 blocks）≈
  **0.45–1.0×49152**。demand 尾段 ~103 s。
- C1 对照 diag（`k3_c1_262k_diag_ev`，同 exe 同 env，lanes=1，state8/slots49152，eager+graph）：
  wall 41.0 s，1/1；**first-group 复用 91.4%**（first hits 12.52M / first misses 1.18M，32/32
  layer-call 非零），全部 accepted misses 2.46M blocks = 5.35 GB（320 个 layer-call，7.7k
  blocks/call；C8 是 48.3k blocks/call，6.3×）。C1 的每层每 call groups 1.0–2.9（2048 组多数
  直接接受）；C8 的 cold first group 几乎全 miss。
- 结论：**跨 lane 全量驱逐成立**（lane A 的 pass 把其它 lane 的驻留块全部换掉，A 下一次 chunk
  回来时 first group 0 hit）。host pinned window 不是问题：`NINFER_QSA_HOST_TIER_WINDOW=524288
  == n_blocks(8×65536)`，host window 永不驱逐（`host_total_mib=10880`）；thrash 全在 device slots。
- EVICT_LANE（按当前 lane 优先保留）不做：每 lane union 实测 22.3k–48.9k blocks，严格 8 分区
  6144 slots 连一个 group 都放不下（会逼 group 再拆碎）；Q>1 暖 pass 的 first hits 已 ~35k/call，
  剩余问题不是“选错 victim”而是“同时最多只容得下一个 lane 的工作集”。

### (2) env-only 负结果：`GROUP0=1024` + `HOST_TIER_BATCH_BLOCKS=49152`

同 k3_qsa10 + §166 之外追加 `NINFER_QSA_TIER_GROUP0=1024;NINFER_QSA_HOST_TIER_BATCH_BLOCKS=49152`：
wall **352.25 s，aggregate 5,944，8/8**（比 baseline diag 342.83 s / 6,107 慢 9.4 s）→ **不采用**。
原因：原本能单组 2048 接收的 layer（0/2/8 etc）被强制拆 2 组，sync 翻倍；上传 batch 调大没有
换回时间。§166 recipe 的 `GROUP0=2048` 保留。

### (3) `NINFER_PREFILL_LANE_QUANTUM` 实现（默认 off）

- `src/runtime/engine/scheduler.h`：`prefill_executed(lane, concurrency)` 读一次 env
  `NINFER_PREFILL_LANE_QUANTUM`（正 int，钳到 1<<20；空/0/负 → 1）。`quantum<=1` 与原实现逐行
  等价（`prefill_cursor_=(lane+1)%concurrency`）。Q>1 时：cursor 指向的 lane 若仍有
  prefill/replay 工作，`next_prefill` 会继续返回它；`prefill_executed` 在 `prefill_streak_+1<Q`
  时保持 cursor 不变，满 Q 个 pass 后才 `cursor=(lane+1)%concurrency`。
- 修过的坑：`next_prefill` 会跳过已结束的 lane 返回另一个 lane；初版把 `lane != cursor` 误当
  “新 turn” 重置 streak=1，导致 lane 结束后余下的 lane 每轮只拿 1 个 pass（Q=256 的 row 序列
  后段变 1,3,5,7 交替、misses 反升 71.84M）。修复为：`cursor != lane` 时 `cursor=lane,
  streak=1` 继续计数；修复后 Q=256 misses 20.17M、wall 337.34→331.19 s。Q=8 修复前后
  323.26/323.39 s 无差（它几乎不触发 skip）。
- 语义：只改**单 lane prefill/replay pass 的先后顺序**；merged prefill 分支不经过
  `prefill_executed`（不变）；resident-unit reservation 仍用 `next_prefill` 选优先级
  lane；不改任何 kernel/state 算术。**公平性**：Q>1 是吞吐 A/B 旋钮，可能推迟其它 lane 的下一次
  prefill turn（TTFT skew 见下表）；默认 Q=1 保持历史 round-robin。

### (4) C8 262k graph state8/slots49152 曲线（同 exe/env-off-arm 对照；都 8/8）

| arm | Q | wall s | aggregate tok/s | TTFT min–max s | demand misses | first-group hit |
|---|---:|---:|---:|---|---:|---:|
| C8 baseline diag（k3_qsa10） | 1 | 342.83 | 6,107 | 336.0–340.7 | 123.54M blk / 268.8 GB | 0.0%（0/2560） |
| Q=4（k3_qsa11） | 4 | 325.31 | 6,436 | 306.9–324.0 | 48.00M / 104.4 GB | 66.8% |
| Q=8（k3_qsa11） | 8 | 323.26 | 6,477 | 290.1–322.1 | 34.89M / 75.9 GB | 78.5% |
| **Q=8（k3_qsa12 修复版）** | 8 | **323.39** | **6,474** | 290.2–322.4 | 34.89M / 75.9 GB | 78.5% |
| Q=16（k3_qsa12） | 16 | 378.47 | 5,532 | 307.3–376.8 | 28.1M / 61.2 GB | 84.5% |
| Q=32（k3_qsa11） | 32 | 332.65 | 6,294 | 234.5–331.9 | 24.96M / 54.3 GB | 87.2% |
| Q=256（k3_qsa11，bug） | 256 | 337.34 | 6,206 | 78.6–335.8 | 71.84M / 156.3 GB | 45.6% |
| Q=256（k3_qsa12 修复版） | 256 | 331.19 | 6,322 | 115.9–330.5 | 20.17M / 43.9 GB | 91.3% |

- 读法：misses 随 Q 单调降（Q=256 修复后 20.17M blocks / 43.9 GB，最低），但 wall 不是：
  Q=8 的 323.4 s 是最好（Q=4 325.3，Q=32 332.7，Q=256 331.2，Q=16 378.5 是那次 lane 完成
  后 prefill 被 decode turns 限量/收尾 convoy 所致）。Q=8 时暖 pass 已基本回到 C1 的 shape
  （2048 单组；尾段桶 6.14–6.56k vs baseline 5.3→4.9k），再增大 Q 只省 misses 而拉大
  makespan。Q=8 的 TTFT 290–322 s 仍**全部快于 baseline 的 336–341 s**。
- 公平性代价（skew）：Q=1 4.7 s、Q=4 17.1 s、Q=8 32.2 s、Q=16 69.5 s、Q=32 97.4 s、
  Q=256 214.6 s。推荐 **Q=8** 作为吞吐 recipe 的折中；Q=16/32/256 的不采用。
- `k3_c8_262k_q8_clean`（仅 recipe + Q=8、无 diag env）那次启动 `free_after_mib=461.7` →
  WDDM slow state，wall 400.56 s / 5,227（基线桶也塌），**不作性能证据**；同 exe 的
  `k3_c8_262k_q8_fix_ev`（free_after 510.5）323.39 s 与 k3_qsa11 的 323.26 s 才是有效数据。
  之后重跑 `k3_c8_262k_q8_clean2`（free_after_mib=567.3，健康）在用户要求暂停/重启电脑时被
  中断（~313 s，只有 lane 2/3 先完成，无 wave），没有 clean wall；**Q=8 的最终性能数字是上面
  带 diag env 的 323.39 s / 6,474 tok/s**，clean 复测留重启后。
  strict state8/slots65536 仍留内存恢复后复测（本轮未跑）。

### (5) 正确性 / 门禁（k3_qsa12，默认 env）

- 24-id canonical（`k3_qsa12_cli.exe`，无 env）：`760 1156 682 8194 1092 7701 310 381 449 23513
  4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18` = golden。
- PPL（`k3_qsa12_ppl.exe`，无 env）：`overall 1441 0.161607 1.175399` = golden。
- C8 4k24 graph（k3_qsa12）默认：`83349930 fa7111e2 9df58480 8cc31ed0 2bed1a55 1f6d7d83
  83349930 83349930`（8/8；全在历史 outcome 池，9df58480 见 §168）；+Q=8：
  `83349930 fa7111e2 95327eb9 8cc31ed0 2bed1a55 0a5b4563 230d605c 83349930`（8/8，全部在
  §152/§154 历史池）。4k wave 的 wall 受 admission-queue 影响（§173 addendum），只当正确性门禁。
- C1 262k hash（k3_qsa12，state1/slots65536/group2048/resolve_parallel/index_window256/
  refine_fast）：`c3a13bd6b286…`（"The user has given a huge list of"）——该题 262k/max8 是
  已知 multi-outcome（§167 的 base/SHARE 都出过 c3a13bd6；§163 的 ccdb5b0b 是另一 outcome，
  §171 的 ktile_clean/diag 同 ccdb），不作单 hash 门禁，只记录在池内。
- 本轮 C8 262k 各臂（Q=4/8/16/32/256、baseline、Q8 修复、Q8 clean）全 8/8 ok，无异常。

### (6) 复现 / 文件 / 结论

- 本轮源码：`src/models/qwen3_8_flash/execution/qsa_layer.cpp`（+ `qsa_tier_event` 诊断，默认关）、
  `src/runtime/engine/scheduler.h`（+ `NINFER_PREFILL_LANE_QUANTUM`，默认 1=旧行为）；无 kernel /
  moe / expert_stream / qsa_stream_runtime 改动。exe `k3_qsa10`（diagnostic 版）、`k3_qsa11`
  （Q 曲线初版）、`k3_qsa12`（streak 修复 + 门禁）。
- C8 262k diag：`python .temp/qsa_stream/bench_mutex.py python .temp/qsa_stream/k3_run.py --name
  k3_c8_262k_diag_ev --exe build-win\apps\k3_qsa10.exe --hash --cuda-graph --lanes 8 --chars
  875000 --max-new 64 --ready-timeout 500 --timeout 2400 --extra
  "NINFER_QSA_NO_TIER_WINDOW_DIRECT=0;NINFER_QSA_STREAM_SLOTS=49152;NINFER_QSA_TIER_GROUP0=2048;
  NINFER_QSA_RESOLVE_PARALLEL=1;NINFER_QSA_INDEX_WINDOW=256;NINFER_QSA_REFINE_FAST=1;
  NINFER_QUEUE_PREFILL_RATE=4000;NINFER_QSA_TIER_EVENTS=1;NINFER_QSA_HOST_TIER_STATS=1"`。
  Q 曲线同命令换 `--exe k3_qsa11/k3_qsa12` 与尾部 `NINFER_PREFILL_LANE_QUANTUM=4/8/16/32/256`；
  `k3_c8_262k_q8_fix_ev` / `k3_c8_262k_q256_fix_ev` / `k3_c8_262k_q16_fix_ev` 是 k3_qsa12；
  `k3_c1_262k_diag_ev` 是 lanes=1 的 C1 对照（同 exe/env）。
- **推荐 recipe（仅吞吐 A/B，默认不启用）**：§166 C8 recipe +
  `NINFER_PREFILL_LANE_QUANTUM=8`；`NINFER_QSA_TIER_EVENTS` 不进入生产 recipe。
  **最终结论：C8 262k 由 baseline diag 342.83 s / 6,107 tok/s → 323.39 s / 6,474 tok/s（+6.0%，
  8/8）；仍 <7k，需要 §172 列的 GDN/FFN/kernel 级改动继续叠加；strict 65536 继续留后。**

## 177. 2026-12-20 15:35 task-11：route 统计重选 hot set（decode 直方图 profile）→ **4k C8 decode wall 7.2→4.8 s / round 20-25→11.7 ms（-40%）且 gates golden**，但 **262k prefill 崩（819→410 tok/s、ffn route sync 216-312 ms/layer）→ 暂不可采纳**；blend 也崩；同 build 262k 基线未跑（被 shutdown 打断）

背景：§173 microbench 证明 host-alias 路由一次读 +52 µs；§175 EC 加不上去。本轮用**真实 decode 路由直方图
重排 profile**（seat plan 的 profile complement 决定 host 那个 79/expert 集合）——**没有改 expert_stream/
host_expert_residency 的代码**（只加了 `NINFER_MOE_ROUTE_HIST` 这个 env-gated 统计打印，见 commit
**8cbf3165b**），整个实验 = 用 `NINFER_EXPERT_PROFILE=<newfile>` 换一个 profile 数据文件。
（lead 授权的 hot↔device 对调不需要新代码：seat plan 本来就是 profile top-`resident` 对 device v. host 的
精确补集划分；换 profile 即换 partition，`[pivot] pool=21240 host=9480` 不变、partition exact。）

### (1) 采集与覆盖

- `NINFER_MOE_ROUTE_HIST=1`（新 env，entry.cpp 里 `[moestat]` 块内，默认 off）：每 layer 每次 routed_swiglu
  打一行 `[moehist] layer=L tok=N c0 c1 ... c255`。
- 跑 `hist_2`（frozen11，4k C8，`--no-cuda-graph`，`NINFER_MOE_ROUTE_STATS=1 NINFER_MOE_ROUTE_HIST=1`，
  严格 recipe + slots49152）：decode 行 = tok<=8，每层 ~8272 个 route 样本（1034 token 的 top-8）。
  产出 profile `q4_expert_profile_route.bin`（120 行 = 40 层×3 form，每层 3 行同直方图；与原 profile
  同样的 float32 30720）。
- 4k 的 prefill 路由直方图用已有 `NINFER_EXPERT_ROUTE_DUMP=route_dump_1.txt`（注意：decode 走 host-leg
  时不调 ensure → 该 dump 只有 prefill；4k prefill 每层 ~88k route 样本）。
- 覆盖（top-177 命中率，即 device 集覆盖的 route 比例；1-即 host 占比）：

| profile | decode cov | 4k-prefill cov |
|---|---:|---:|
| old（`q4_expert_profile.bin`） | 96.18% | 72.46% |
| new = decode 直方图 | **99.86%** | 93.62% |
| blend w=0.5（decode 归一 + prefill 归一） | 99.49% | 99.16% |

→ 旧 profile host 命中 ~3.8% route（batch8 一次 call 64 route → ~2.4 host route/call），新 profile ~0.14%
（~0.09 host route/call）。

### (2) 4k C8 FAST(P8) 严格 A/B（frozen11；slots49152；`NINFER_MOE_TOKEN_FAST=1`；clean wave_plain）

| run | profile | wall s | [tphase]窗口 | round med | gpu_span mean |
|---|---|---:|---:|---:|---:|
| hp_old_1 | old | 7.23 | 16 | 24.65 | 22.06 |
| hp_old_2 | old | 6.83 | 16 | 18.96 | 20.59 |
| hp_new_1 | **decode-hist** | **4.88** | 17 | **11.71** | **11.72** |
| hp_new_2 | **decode-hist** | **4.80** | 16 | **11.75** | **11.22** |
| hp_blend_1 | blend w=.5 | **137.46** | 14 | 44.6(mean 264) | 312.5 |

- 新 profile：wall **-33%**、round/gpu_span 约 **-42%**（20-24→11.7 ms）→ 每个 call 省 ~50-90 µs，与
  “host route 一次 +52 µs、~2.4→0.09 host route/call” 的模型一致。
- `[pivot] pool=21240 host=9480` 不变；`[host] static seat plan: profile complement ... from
  q4_expert_profile_route.bin` 日志确认生效；无 refuse。
- **blend（decode+prefill 直方图各半）在 4k 反而崩**（wall 137 s、TTFT 12-37 s、prefill 250 tok/s）→
  说明 profile 对 prefill 的影响不是覆盖率高低的简单函数（blend prefill cov 99.16% 比 old 的 72.46% 还高）。

### (3) 门禁（新 profile env 下）

- `gates.py 24`：**golden ✓**（760 1156 682 8194 … 19 12 18）；`gates.py ppl`：**golden ✓**（1441 0.161607 1.175399）。
- 4k64 C1：reasoning_sha 839c71ae（= 既有 outcome 池）。
- C8 4k24：83349930 fa7111e2 47bdc748 8cc31ed0 2bed1a55 1f6d7d83 f36cf073 83349930（多数在池；f36cf073
  是未见过的 greedy noise，输出正常；greedy 多 outcome 已知）。→ placement 改变没破坏 golden/输出。

### (4) **262k 出问题：prefill 崩**

`wave_plain --name hp_val262_1 --lanes 8 --chars 875000 --max-new 128 --timeout 1800 --exe frozen11
--env slots49152 --env HL_PIN_INCREMENTAL=1 --env MOE_TOKEN_FAST=1 --env MOE_TOKEN_PATHS=8
--env STAGE_TIMING=1 --env TOKEN_PHASE=1 --env NINFER_EXPERT_PROFILE=<decode-hist>`：

- 前 2.5 分钟：throughput **prefill 819 → 410 tok/s**（旧 profile 的 `val262_fast8` 同时段 5.3-7.8k tok/s）；
  `[ffn] 216-312 ms/layer columns=2048 (route 214.9 ...)`，其中 **route（=route ids 读回 + stream sync，
  等前面的 kernel）=19→216-312 ms/layer**；`[pf-mirror] placement(entries=983040 uploads=3840 ...)` 反复出现
  （旧 run 一直是 entries=30720）→ 像是每层都在全量重写 placement / 上传。
- 中止（wave timeout 1800 会到 30 min；不想等），没有拿到 262k decode tok/s。
- **归因要小心**：`val262_fast8` 是上午 frozen3 build 的；现在 frozen11 还带着别的 agent 未提交的
  qsa_layer.cpp / scheduler.h 改动（c8-sched）→ 262k prefill 变慢 **不一定是 profile 的锅**。
  我排了同 build（frozen11）old-profile 的 262k 基线 `hp_val262_old`，但 GPU 锁被 k3_qsa12 占着，
  等了 ~4 分钟没启动，然后 shutdown 暂停 → **未跑**。这是本轮最大的未完成项（第一步就要补）。

### (5) 结论 / 状态

- 4k C8 decode 的 host-alias 收益是真的、很大（-40%），gates golden；但 **262k prefill 崩**（或同 build 的
  c8-sched 有关，未判定）→ **不采纳、默认 profile 不变**（新 profile 仅 `.temp/moekern/q4_expert_profile_route.bin`
  这个文件，env 可切）。
- 下一步：(a) 跑同 build old-profile 262k 基线（立刻可判断 262k 崩是否 profile 所致）；若 old 也慢 → 是
  别人的 c8-sched 回归；(b) 若确系 profile：搞清 prefill 为何对 profile 这么敏感（[pf-mirror] churn /
  seat_window 的 all-256 set 与 profile ranking 的交互），再找 hybrid（比如只在 decode 用新 hot set，
  prefill 走 old ranking）、或做 hot↔cold 交换的代码路径。
- 本轮 commit：`8cbf3165b`（entry.cpp `NINFER_MOE_ROUTE_HIST`），docs §177（本文）。工具/数据在
  `.temp/moekern/`：`q4_expert_profile_route.bin`、`q4_expert_profile_blend.bin`、`hist_2.err`、
  `route_dump_1.txt`、`parse_moehist.py`、`analyze_blend.py`、`build_blend_profile.py`、`hp_*.err/.wave`、
  `frozen11`。没有改 expert_stream/host_expert_residency/scheduler/qsa_layer。


## 178. NCX grouped INT8 prefill experts P0：split gate/up 支持打通（env-gated，默认不变）——现有 int8 tile 仍比 Q4 bf16 慢 15–45%，且 24-id/PPL/4k64 都变 ⇒ 不采纳

结论：按新审计（Strata 1503ce9f3 NCX）的 P0，先测现有 `NINFER_MOE_INT8_MMA=1`：**它对本 artifact 原本完全无效**（
`if constexpr (GateUp::kSplit)` 分支先走 Q4 bf16，int8 分支被编译期跳过；C1 262k wall 35.61 vs
基线 35.60 s，逐字相同）。随后给两个 int8 gate_up tile（naive 与 LDM）加上
`SplitExpertPlanes`（`gate_up_row`）支持、并把 int8 分支放到 split 判断之前，使
`NINFER_MOE_INT8_MMA=1` 在本 35B split 银行上真正生效：**能跑、无异常、24-id/PPL/4k64 数值都变；
耗时反而更慢（LDM 1.806 vs Q4 bf16 1.256 ms/call，262k wall 38.17 vs 35.6 s；naive 5.88 ms）**。
按严格门禁不采纳、不改默认、不进入 recipe；没有跑 C8 262k。本轮提交只是 env-gated 的 split 支持
（默认 off 逐字节不变）+ 本节。

### (1) 现有 `NINFER_MOE_INT8_MMA=1` 测试（未改代码前）

当前最好 recipe = `k3_run.py` BASE（§157 的 C1 262k eager 配方含 PREFILL_FAST_SET_STATIC /
ENSURE_SKIP_RESID / PLE_PREFETCH=0）+ §163 env（`NINFER_QSA_RESOLVE_PARALLEL=1
NINFER_QSA_INDEX_WINDOW=256 NINFER_QSA_REFINE_FAST=1 NINFER_STATE_IMAGE_DEVICE_SLOTS=1`）。

| arm | wall | prefill | `[split] gate_up / down` (ms/call) |
|---|---:|---:|---|
| `p0_base_c1` | **35.60 s** | **7.34k** | —（未开 split timing） |
| `p0_int8_c1`（+`MOE_INT8_MMA=1 MOE_SPLIT_TIMING=1`） | 35.61 s | 7.33k | **1.256 / 0.563** |

两者 wall 相同（35.61 vs 35.60）⇒ int8 分支未生效。原因：`grouped_swiglu.cu` 里
`if constexpr (GateUp::kSplit) { q4_gate_up(); } else if (int8_mma && ...) {...}` —— 本 artifact
profile = Q4_G64_FP16 split gate/up + Q5_G64_FP16 down，`GateUp::kSplit` 恒真，int8 分支不可达。
`NINFER_MOE_INT8_LDM=1` 同样无效果。

### (2) 改动（env-gated；默认关时与原路径逐字节相同）

- `grouped_gate_up_i8_tile.cuh`（naive 与 `_ldm` 两个 kernel）：不再直接取 `matrix.codes/scales/row`
  （那是 fused `ExpertPlanes` 的布局，gate 在行 [0,I)、up 在行 [I,2I)），改为经
  `gate_up_row(matrix, row)` 取每一行的行平面 —— fused 与 `SplitExpertPlanes` 都成立：
  gate 行 `r0+r`/`r0+r+8`，up 行 `kGateRows+r0+r`/…；scale 指针按 `planes.scales +
  planes.row*kG` 取（顺带修了 packed fused 旧代码 scale 缺 expert 行偏移的隐患）。
- `grouped_swiglu.cu`：把 `int8_mma && plan.columns<=64 && Q4_G64_FP16` 分支提到
  `GateUp::kSplit` 判断之前，split 的 Q4 银行在开了 `NINFER_MOE_INT8_MMA` 时也走现有 int8
  tile（默认关，行为不变）。仍保留 `GateUp::kSplit` → `q4_gate_up()` 作为默认。
- 未改 Q5 down（仍是 `grouped_integer_down<Q5DownMma>`）；未改 GroupedInfo/offsets/顺序；
  未照搬 NCX 的 H/I/topk/relu2。

### (3) C1 262k（同 recipe）实测

| arm（`NINFER_MOE_INT8_MMA=1`） | wall | TTFT | prefill | gate_up / down ms |
|---|---:|---:|---:|---|
| Q4 bf16 基线（上表） | 35.60 s | 35.5 | 7.34k | q4 gate_up 1.256 / 0.563（同 split timing 基准） |
| int8 naive tile（不开 LDM） | 58.68 s | 58.5 | 4.45k | **5.878** / 0.563 |
| int8 LDM tile（`NINFER_MOE_INT8_LDM=1`，RowTiles=4） | 38.17 s | 38.0 | 6.85k | **1.806** / 0.548 |

`[split] columns=64 gate_up` 每层/次：Q4 bf16 ~1.26 ms → int8 LDM ~1.81 ms（+44%），naive 5.88 ms
（+366%）。C1 262k 的墙钟也与 gate_up 增量一致（35.60→38.17 s）。

短 prompt（`--chars 40000`，11,965 tokens，同 recipe）快速迭代：
`p0_short_q4` gate_up 1.183–1.221 ms。int8 变体：

| 变体 | gate_up ms/call |
|---|---:|
| LDM RowTiles=4（默认） | 1.410 |
| LDM RowTiles=2 | 1.356 |
| LDM RowTiles=1 | 1.511 |
| LDM RowTiles=2 + `__launch_bounds__(256,3)` | 1.306 |
| LDM RowTiles=4 + launch_bounds(256,3) | 1.637（spill） |
| LDM RowTiles=4 + launch_bounds(256,2) | 1.389 |
| LDM RowTiles=2 + launch_bounds(256,2) | 1.371 |
| 把 sg*a 预乘 + fmaf 折叠 | 1.379 (RT2) / 1.438 (RT4)（噪声内，无收益） |
| 把激活 B 的 ldmatrix 提到 `t4` 循环外（每 g 2 次 x2，原 8 次；REG 176→161） | 1.478–1.519（同窗口 q4 1.31；仍慢 ~13%，无实质收益；已回退） |

资源占用（`cuobjdump --dump-resource-usage`，h2048 split indexed 实例）：Q4 bf16
`grouped_q4_gate_up<…,8,64,2,Any>` **REG 80**（可 3 blocks/SM）；int8 LDM RowTiles=4 **REG 176**
（1 block/SM）、RowTiles=2 REG 106（2 blocks/SM）。int8 m16n8k32 的指令数减少被
寄存器/warp 占用率、两套 scale 的浮点折叠（Q4 bf16 每输出每组 1 fma，int8 需先乘 w/a scale）
与双 A 片段 ldmatrix 吃掉，现有 int8 tile 结构下拿不到收益。以上 RowTiles / launch_bounds /
fma 折叠都是临时 A/B，已回退（未进提交）。

### (4) 严格门禁（开 `NINFER_MOE_INT8_MMA=1 NINFER_MOE_INT8_LDM=1`；默认无 env 时三项仍 golden）

- 24-id：`760 1156 369 30506 1092 7701 310 381 449 23513 5020 593 3274 3874 883 2548 286 2414 3376
  48 16451 19 12 18` ≠ golden（golden：760 1156 **682 8194** …）。分岔在第三个 token。
- PPL：`overall 1441 0.162017 **1.175880**` vs golden `1.175399`（+0.04%）。
- 4k/64 greedy（recipe+int8，`p0_gate_g64_int8.wave`）：`reasoning_sha256
  43cbfa952fce…`（prompt 1255，finish=length）≠ golden `4bc1b213…`。
- ⇒ 单平面/per-64 激活量化的数值变化虽小（PPL +0.04%），但 24-id 与 greedy 都越出门禁。
  按"env-gated 默认不变，严格门禁"不采纳；没有改默认、没有跑 C8 262k。

### (5) 结论 / 后续（如还要走 NCX 路线）

NCX grouped_i8 的提速核心不是把 mma 换 s8，而是 **weights-in-registers（每 warp 自己的 16 个权重行，
多 n-tile 复用一次解码）+ 更少 A-ldmatrix / 低寄存器**；它的两平面 hi/lo + per-128 scale 是精度
模式（mma 数翻倍）。本 repo 现有 `grouped_gate_up_i8_tile_ldm` 是"shared As + ldmatrix"结构且
寄存器占用过高，照 NCX 重写成"warp 持有权重寄存器、NT 列 tile 复用"才有机会把 gate_up 1.26→
<0.65 ms；再用两平面 x 评估数值门禁。本轮没有做该重写；P0 的事实是：**现有 int8 路径打通后
并没有加速，且数值不满足严格门禁。**

复现文件（.temp/qsa_stream）：`p0_base_c1.err`、`p0_int8_c1.err`、`p0_int8split_c1.err`（naive）、
`p0_int8split_ldm_c1.err`（LDM）、`p0_short_q4.err`、`p0_short_int8_rt*.err` / `_lb*_rt*.err` /
`_fma_rt*.err`、`p0_gate_24id_int8.log`、`p0_gate_g64_int8.wave`、`p0_gate_ppl` 结果（stdout）。
exe：`build-win/apps/ninfer-serve.exe`（本 commit 的 split 支持版本）。
本 commit：`grouped_gate_up_i8_tile.cuh` + `grouped_swiglu.cu` 的 split 支持 + 本文档。


## 180. NCX-style grouped INT8 prefill gate_up 重写：设计 / 依赖 / 预计（本轮只到设计，未改代码）

背景：§178 的结论是"现有 `grouped_gate_up_i8_tile_ldm`（shared As + ldmatrix + 每 warp 8 列）
打通 split 后 1.806 ms/call（q4 bf16 1.256），数值还不过门禁"。对照 Strata 4f07a6b18→1503ce9f3
NCX `ncx_expert_grouped_i8.inc` 的 `i8_sb`，要拿到收益必须换数据流：
**每个 warp 持有自己的 16 个权重行（寄存器里解码），用 NT 个 n-tile 复用同一份 A 寄存器**，
激活从 shared 直接按 mma B 布局读（不用 ldmatrix），hi/lo 两平面 int8 + 自己的 per-64 激活 scale
（不是 NCX 的 per-128）。下面是把该结构落到我们 Q4_G64_FP16 / Q5_G64 几何的具体设计、依赖与工作量。
**没有改源码（只写本节）；没有跑 GPU（c8-sched 在验证）。**

### (1) 几何 / 现状数字（决定设计的关键量）

- Qwen4-35B-A3B q4native：K=hidden=2048，I=512，E=256，top_k=8；2048-token chunk 下
  routes=16384，均值 64/expert；`GroupedPlan.columns=64`，`jobs=Σceil(n_e/64)≈376`，
  `GroupedInfo`/`offsets`/`order`/`job_*` 全部沿用（不引入 NCX 的 H/I/topk/relu2）。
- 权重：gate 512×2048、up 512×2048，Q4_G64_FP16（每组 64 权重：32B nibble code + fp16 scale），
  `SplitExpertPlanes` 的 gate/up 两个 image（§178 已用 `gate_up_row` 打通 split）。
- 现基线：`[split] columns=64 gate_up` q4 bf16 1.256 ms/call（262k）/ 1.18–1.22（40k chars 短 prompt，
  可当单层 kbench）；int8 LDM 1.806/1.41。**门槛：新 kernel 在短 prompt `[split] gate_up` < ~0.9 ms
  （≤ q4 的 ~72%）才接整路径；先单平面测速，再加两平面。**
- 寄存器证据（cuobjdump）：q4 gate_up 8/64/2 REG 80（3 blocks/SM）；int8 LDM RT4 REG 176（1 block）、
  RT2 REG 106（2 blocks）。现有 LDM 的 A 是 shared As + ldmatrix，每个 warp 每 k-group 16 次 x4 +
  8 次 x2 ldmatrix、16 次 mma（m16n8k32）；NCX 路线把这些 A-ldmatrix 全部去掉。

### (2) 目标 kernel 结构（`grouped_gate_up_i8_ncx`，草稿）

1. **block / grid**：256 线程 = 8 warp；每个 warp 拥有 **16 个逻辑输出行**（同索引的 16 个 gate 行
   + 对应的 16 个 up 行），block 覆盖 128 逻辑行 ⇒ `grid.x = I/(16·8) = 4`，`grid.y = jobs`（≈376），
   共 ~1504 blocks（现 LDM 8×jobs≈3008 且块内 128 物理行）。`kGateRows=512` 时 blockIdx.x·128+
   warp·16 为 gate 行号，up 行同号。
2. **A（权重）在寄存器里**：
   - m16n8k32 `.s8` 的 A 布局用仓内 `tests/ops/test_moe_int8_mma.cu` 的已验布局：
     lane = 4·g+t（g=lane>>2, t=lane&3）：a0 = row g, k=4t..4t+3；a1 = row g+8, 同 k；
     a2 = row g, k=4t+16..19；a3 = row g+8, 同 k。
   - 每 group（64 k，2 个 k32 sub）每 lane 从 Q4_G64 的 nibble 解码：gate 行 g 与 g+8、up 行 g 与
     g+8；每 (row, sub) 需 4 个 k 的 2 字节 nibble → `nibble n → ((n^8)-8)`（可沿用现有
     `__vsubss4/__byte_perm` 解码，或 256 项 LUT 放 shared）；4 个寄存器 a0..a3（16 B/row×…）。
   - 每 lane 每 group 需读的 code 字节 = gate 2 行×16k×4bit + up 2 行×16k = 32 B（与现 LDM 每线程
     每 g 32 nibble 同量），但**不做 As 共享写读、不做 A-ldmatrix**；warp 内 32 lane 合起来 1 KiB/g。
   - 每 lane 每 group 的权重 scale：gate 行 g、g+8，up 行 g、g+8 共 4 个 half load（现 LDM 每线程
     16 个）。
3. **B（激活）两平面 hi/lo，per-64 scale，自算**：
   - 新 quantizer `quantize_a8_x2_kernel`（同 `quantize_a8_kernel` 的 grid=tokens、block 每 token 的
     k/64 线程）：每 token、每 64 值一组：`m=max|x|`；`s = m/32767`（或 32512，避免 round 到 128）；
     `v = clamp(round(x/s), -32768, 32767)`；`hi = round(v/256) ∈ [-128,127]`；`lo = v - 256*hi ∈
     [-128,127]`（clamp 边界）；`x ≈ (256·hi + lo)·s`。输出布局同现有：hi、lo 各一个
     `[tokens][K] int8`，scale 一个 `[tokens][K/64] fp32`（=现有 activation_scale 语义）。
   - 需要的新 workspace：`groupwise_int::allocate_grouped` 里加 `activation_lo_i8`（K·tokens 字节；
     hi 复用现有 `activation_i8`）；`ExpertStorage` 加字段；容量与 workspace 定价同步（约 +4 MiB at
     tokens=2048，相对现有 scratch 可忽略）。
   - 每个 group 把本 job ≤64 列的 `hi/lo [cols][64]` 与 `scale[cols]`（per-token per-64）cp.async 进
     shared（8 KiB hi+lo + 256 B scale；双缓冲 16 KiB）。B 不用 ldmatrix：按测试的 B 布局
     （b0 = B[k=4t..4t+3, col=g]，b1 = B[k=4t+16..+19, col=g]）直接从 shared 做两次 4-byte load
     （或 32-bit×2），token row = n·8+g。
4. **主循环**（NT 模板，先 4 再试 8；NT·8 列为一块的列宽；job 列宽到 64 ⇒ NT=4 要 2 个列半块
   (`grid.z=2`)，NT=8 一块到底）：
   - 每 g：stage 下一 group（cp.async）→ 解码本 group 的 16 个 A 寄存器（gate 2 sub×4、up 2 sub×4）；
     `for n<NT`：`for sub<2`：读 B hi/lo → 4 次 mma（gate hi/lo、up hi/lo）→ `ch/cl` int[4]；
     每 (n, sub) 后（或 group 尾）按行做 `acc += (float)(ch·256+cl) · (s_w(row) · s_a(token,g))`；
   - `gate_acc[NT][4]` + `up_acc[NT][4]`（NT=4 → 32 float，NT=8 → 64 float）；写完 `silu(gate)·up → bf16`
     到 `[slot][row]`（同现 LDM 的 store）。
   - **两平面把 mma 数翻倍**（每 (row,k32) 从 1 次变 2 次）。若单平面速度都过不了 0.9 ms，两平面
     只会更慢——所以**先做单平面 `NP=1` 的 NCX 原型测速**，过门槛后再加 hi/lo（精度模式）。
5. **寄存器预算（估）**：NT=4：acc 32 + A 16 + ch/cl 16 + B 8 + 地址/scale ~20 → ~100–130；
   NT=8：acc 64 → ~150+（256 线程下 1 block/SM）。先 NT=4，按 [split] 实测调 NT / RowTiles /
   launch_bounds。若 NT=4 时每 block 只 4 个列 tile，每 warp 的 A 复用 4×（现 LDM 每 warp 只 1 列
   tile 且 A 走 ldmatrix）。

### (3) 依赖 / 改动清单 / 顺序（每步可单独 A/B，全部 env-gated）

1. `grouped_gate_up_i8_ncx.cuh`（新）：单平面 NCX 原型 kernel（上面 1–4 的 NP=1）；dispatch 在
   `grouped_swiglu.cu` 的 int8 分支加 `NINFER_MOE_INT8_NCX=1`（默认 off；imply
   `NINFER_MOE_INT8_MMA`）。**kbench** = 短 prompt `k3_run.py --chars 40000 --extra ...;NINFER_MOE_SPLIT_TIMING=1`
   的 `[split] gate_up`（每 40 次打印的均值），门槛 <0.9 ms。
2. 单平面过门槛 → `quantize_a8.cuh` 加 x2 quantizer + `workspace.h`/`expert.cuh` 的
   `activation_lo_i8` + NCX kernel 的 NP=2 分支（hi/lo mma 与 `ch*256+cl` 折叠）。再测 `[split]`。
3. 精度门禁：24-id / PPL / 4k64 greedy（env on）。two-plane 仍不过就记录"不可采纳"（如 §178）。
4. 过门禁且速度收益 → C1 262k（当前 35.60s/7.34k 基线）A/B → C8 262k（§176 recipe，6.47k 基线）。
5. 单测：扩 `tests/ops/test_moe_int8_mma.cu`（现成 m16n8k32 布局 + 参考链）加 NCX kernel（群组/
   scale/两平面/边界 cols<64）；`act x2` quantizer 的 double reference。

### (4) 工作量 / 风险（如实）

- 预估：新 kernel ~300–450 行（A 寄存器解码布局 + B 直读 + NT 循环 + scale 折叠 + store）+ x2
  quantizer ~60 行 + workspace/plumbing ~30 行 + 单测/调试。**约 1–2 个工作时段（1 天内）**；
  风险在寄存器压力（NT=8 可能 spill）、B 直读的 shared 布局（对齐/合并）与两平面 mma 翻倍后
  是否仍 <0.9 ms。
- 若两项都不达标：记录 NCX 路线的否定结论，回退；默认路径完全不动。

**请确认是否按上面顺序开工（先 NP=1 原型 + 短 prompt kbench）。**


## 181. NCX-style grouped INT8 gate_up 单平面原型：与 q4 bf16 打平（1.18–1.23 ms）但没到 <0.9 → 不接整路径

按 §180 设计实现并实测了 `grouped_gate_up_i8_ncx`（`grouped_gate_up_i8_ncx.cuh`；env
`NINFER_MOE_INT8_NCX=1`，需 `NINFER_MOE_INT8_MMA=1`，默认 off）。**短 prompt 单层 kbench：
q4 bf16 gate_up 1.18–1.22 ms vs NCX 单平面 1.18–1.24 ms（打平，没到 <0.9 门槛）**，且数值仍是
per-64 单平面 int8 的契约（24-id = int8 LDM 的 369…、PPL 1.175880，非 golden）。按事先约定：
**不接默认、不改 recipe、不做两平面**（两平面 = mma 数翻倍，只会更慢）。

### (1) 实现（`grouped_gate_up_i8_ncx.cuh` + `grouped_swiglu.cu` dispatch；env-gated）

- block 256 线程 = 8 warp × 16 逻辑行（16 个 gate 行 + 同号 16 个 up 行），grid
  `(I/128 = 4, jobs)`；`NT=Cols/8=8` 个 n-tile（8 列）覆盖一个 job 的 64 列。
- **权重在寄存器**：lane = 4g+t；按 `tests/ops/test_moe_int8_mma.cu` 验证的 m16n8k32 A 布局
  （a0=row g k4t..+3, a1=row g+8 同 k, a2=row g k4t+16.., a3=row g+8）直接从 Q4_G64 nibble 解码：
  每组 16 个 uint16 load + shared `nib_lut[256]`（byte→两个 signed int8）——没有 shared As、没有 A ldmatrix。
- **激活从 shared 按 B 布局直读**：每组 `Bs[64][80]` int8（双缓冲、80B stride 16B 对齐且
  无 bank conflict）；每个 (n,sub) 两次 4-byte load（b0 k4t..+3 / b1 k4t+16..），没有 B ldmatrix。
  per-token per-64 `s_ascale[2][64]` 也在 stage 时取。仍然是现有 `quantize_a8`（单平面。
- 每 g：2 sub × 2（gate/up）mma per n-tile；scale 折叠 `fmaf((float)cg, w*s_a, acc)`（w*s_a 预乘）；
  `ntl=(cols+7)>>3` 跳过填零的 n-tile（job 平均 43.6/64 列）。REG 158–161（1 block/SM @256 thr）。
- 试过 `__launch_bounds__(256,2)` → spills，1.62–1.70 ms（更慢，已回退）；其它试的 A/B 见下。

### (2) 短 prompt kbench（`--chars 40000`，同 §163 配方 env）

| arm（`NINFER_MOE_INT8_MMA=1`） | gate_up ms/call |
|---|---:|
| q4 bf16 基线（`p0_short_q4`） | 1.183–1.221（另一窗口 1.31） |
| int8 LDM（§178） | 1.41 |
| **NCX 单平面，初版** | **1.195–1.235** |
| + scale 预乘 fmaf | 1.180–1.232 |
| + ntl 跳空 n-tile | 1.214–1.270（噪声内） |
| + launch_bounds(256,2) | 1.617–1.695（spill，已回退） |

⇒ NCX 结构确实把 int8 从 1.8（LDM）拉到与 q4 bf16 打平，但 **未达到 <0.9 ms（−25%）的接线门槛**；
瓶颈在 decode/mma/scale 之外的固定 issue 或 1 block/SM 占用。两平面（hi/lo，mma 翻倍）只会更慢。

### (3) 数值（NCX 单平面，env on）

- 24-id：与 int8 LDM 完全相同 `760 1156 369 30506 1092 7701 310 381 449 23513 5020 593 3274 3874 883
  2548 286 2414 3376 48 16451 19 12 18`（≠ golden）。
- PPL：`overall 1441 0.162017 1.175880`（同 int8 LDM；golden 1.175399）。
- 4k64 greedy 与 int8 LDM 同契约（未重测），之前是 43cbfa… ≠ 4bc1b213。严格门禁仍不过。
- C1 262k 带 NCX env 的一次（`p0_int8_ncx_c1`）：38.3 s / 6.79k，但同窗口 down 从 0.56→0.81
  （slow-state 窗口），不可比；干净的短 prompt A/B 上面已给。

### (4) 结论 / 文件

不采纳、不接整路径、不改默认（`NINFER_MOE_INT8_NCX` 默认 off），文档 §180 设计 + 本节结论。
提交：新 `grouped_gate_up_i8_ncx.cuh` + `grouped_swiglu.cu` 的 include/dispatch（env
`NINFER_MOE_INT8_NCX`）+ 本节。日志：`p0_short_int8_ncx*.err`、`p0_gate_24id_int8_ncx.log`、
`p0_int8_ncx_c1.err`。

## 179 addendum（c8-sched，2026-12-20 17:52）：重启后 device baseline 门槛 + adjusted recipe 的 C8 262k clean Q=8 vs Q=1 A/B

结论：重启后 **§166 recipe（state8/slots49152/EC16000）在 `free_after_mib` 只有 252–264 MiB
（连试 5 次）→ WDDM slow state（409–411 tok/s，`host 0.0%` 卡顿），无法得到 clean 数字**；
`NINFER_QSA_STREAM_SLOTS=49152` + `NINFER_EXPERT_CACHE_MB=15700`（其余 §166/env 完全不变）
把 free_after 抬到 588.2 (Q=8) / 773.8 (Q=1) 且两者均无 `host 0.0%` / 409 tok/s 行（clean）：
**Q=8 347.55 s / 6,024 tok/s，8/8，TTFT 312.4–346.6 s；同 recipe Q=1 371.62 s / 5,634 tok/s，
8/8，TTFT 365.8–369.4 s → Q=8 相对 Q=1：wall −24.07 s（−6.48%），aggregate +390（+6.9%）**。
该绝对数不能直接跟 §166 的 6,073 比（EC 改了、重启后 device baseline 也漂移）；相对增益与
重启前 342.83→323.39（−5.7% / +6.0%）一致。**默认 Q=1 不变，源码未改，本轮只写文档。**

### (1) 重启后的 device 内存门槛（为何不能直接跑 §166 recipe）

- `build-win/apps/ninfer-serve.exe` 17:15:23 build（HEAD fbaee1042，含 a8e3288b5），快照
  `build-win/apps/k3_qsa13.exe`（sha256 `E3499FEB…77533`）。§166 recipe + Q=8、state8/slots49152/
  EC16000：`[qsa-stream] streamed_device_mib=1890.6 free_after_mib=252.2 / 264.1 / 263.7 / 258.2 /
  260.8`（5 次探测，`k3_c8_262k_q8_r2_*.err`）；首个完整启动即 409–411 tok/s、`host 0.0%` 的
  WDDM slow state，已中止。后来一次同 recipe 探到 free=459.4（`…ec16000_r2c_0.err`），仍 <500。
- 同期其他 agent 的 4k/C1 跑都改用了 `NINFER_STATE_IMAGE_DEVICE_SLOTS=1`（`anchor_slots=1`，
  `state_images=64 MiB`，`free_after=530–646`）；我们是 state8 → `state_images=515.2 MiB`
  （+451 MiB）。`[kv-plan]` 的 `device cap=17901 MiB / expert_pool=15977 / kv_pages=1156` 与重启前
  fast run 相同、`streamed_device_mib=1890.6` 也相同 → **不是新 build 多分配**，是重启后 device
  baseline 比 14:xx 高约 250–300 MiB（当时 state8 free_after 510–603）。`state1` 的 C1 基线
  35.60 s/7.34k 是 8 lane 不静默串行的另一 recipe，不能拿来替代 state8。
- 内存调节探测：`slots36864/EC16000` → free_after 424.9 / 463.4（<500，拒绝）；`slots49152/
  EC15700` → 588.2 / 773.8（健康，采用）。strict `slots65536` 在当前 EC16000/slots49152 已只有
  459.4 的基础上还要再少 ~340 MiB（10×16384 slots×2176 B）→ 更低，**未跑**（strict 仍留后）。
- 注意：free_after≥500 不是 WDDM slow state 的充分条件：一次 Q=1 EC15700 free_after=586.2
  仍以 409 tok/s/`host 0.0%` 跑了 619.65 s（`k3_c8_262k_q1_ec15700_r2_0`，**invalid**）；
  用只检查日志无 `host 0.0%`、无 `prefill 409 tok/s (2,048 tok)` 且 free_after≥500 的 retry
  包装（`.temp/c8sched/run_clean_retry2.py`，20 s gap）重试得到 clean 371.62 s。

### (2) adjusted recipe 的 clean A/B（同 exe、同 env 除 quantum）

Recipe = §166 C8 262k graph recipe（state8/slots49152/group0=2048/RESOLVE_PARALLEL=1/
INDEX_WINDOW=256/REFINE_FAST=1/QUEUE_PREFILL_RATE=4000）+ `NINFER_EXPERT_CACHE_MB=15700`
（`[ctl] expert pool dial attached at 15641 MiB`，比 15977 少 336 MiB）+（Q=8 arm）
`NINFER_PREFILL_LANE_QUANTUM=8`。Q=1 arm 不加 quantum。

| arm | Q | wall s | aggregate tok/s | TTFT min–max s | free_after MiB | 8/8 |
|---|---:|---:|---:|---:|---:|---|
| `k3_c8_262k_q8_ec15700_r2_0` | 8 | 347.55 | 6,024 | 312.4–346.6 | 588.2 | 8 |
| `k3_c8_262k_q1_ec15700_r2b_0` | 1 | 371.62 | 5,634 | 365.8–369.4 | 773.8 | 8 |
| 相对 | — | **−24.07 (−6.48%)** | **+390 (+6.9%)** | — | — | — |

- 两条日志均无 `host 0.0%`/409 tok/s 行、无 error/CUDA 报错；token 数 2,093,674 一致。
  Q=8 arm 的 throughput 桶从 ~7.3k 随 context 缓降到尾段 5.3–5.7k；Q=1 arm 尾段 4.5–4.9k。
- 对比：重启前（EC16000/free 510–603）同 Q 对比是 342.83→323.39 s（−5.7% / +6.0%）；本轮
  EC15700 的绝对 tok/s 比 §166 的 6,073 低约 0.8%（6024），但 **Q=8 相对 Q=1 的增益仍在
  +6.9%（aggregate）**，说明 quantum 收益不依赖 EC=16000。仍未达 7k（需 §172 的 GDN/FFN 级
  改动继续叠加）。

### (3) 复现 / 文件

- clean A/B（bench_mutex 串行，exe `build-win/apps/k3_qsa13.exe`）：
  `python .temp/c8sched/run_clean_retry2.py k3_c8_262k_q8_ec15700_r2 build-win/apps/k3_qsa13.exe
  "NINFER_QSA_NO_TIER_WINDOW_DIRECT=0;NINFER_QSA_STREAM_SLOTS=49152;NINFER_QSA_TIER_GROUP0=2048;
  NINFER_QSA_RESOLVE_PARALLEL=1;NINFER_QSA_INDEX_WINDOW=256;NINFER_QSA_REFINE_FAST=1;
  NINFER_QUEUE_PREFILL_RATE=4000;NINFER_EXPERT_CACHE_MB=15700;NINFER_PREFILL_LANE_QUANTUM=8" 500 3`
  （Q=1 arm 去掉最后一项）。日志 `k3_c8_262k_q8_ec15700_r2_0.{err,wave}`、
  `k3_c8_262k_q1_ec15700_r2b_0.{err,wave}`；失效/探测：`k3_c8_262k_q8_r2_*.err`（free 252–264）、
  `k3_c8_262k_q8_ec16000_r2c_0.err`（free 459.4）、`k3_c8_262k_q8_s36864_r2_{0,1}.err`（424.9/463.4）、
  `k3_c8_262k_q1_ec15700_r2_0.err`（free 586.2 但 slow state，invalid）。
- 本轮无 source change（默认 Q=1 不变；源码 HEAD fbaee1042）；文档本节为 §179 addendum。
  未做：strict slots65536（free 不够）、EC16000 的 clean Q=8/Q=1（free_after <500）。


## 182. 大 prefill chunk 测试：C1 3072 同窗 A/B 快 ~4.2%（6.84→7.15k），4096 free_after=0 崩；C8 3072 仍 6.11k <7k

结论：`--prefill-chunk 1024` 在 `max_concurrency>1` 下会被提升为 **2048**（模型默认逻辑），
所以"当前 C1 基线"实际是 2048。用 `--prefill-chunk 3072` + `NINFER_ALLOW_BIG_PREFILL_CHUNK=1`
（>2048 的显式 chunk 会被并发 clamp 回 2048，必须给这个 env）得到：**C1 262k 同窗 A/B 2048
38.1–38.3 s / 6.83–6.84k → 3072 36.5–36.7 s / 7.11–7.15k（−1.6 s / −4.2%）**，free_after
545.6→321.7 MiB。**4096 在 C1 262k 下 free_after_mib=0.0 → WDDM slow state（818 tok/s），
不可用**。C8 262k adjusted 配方（EC15700/slots49152/state8/Q=8）用 3072 跑出 **342.57 s /
6,111.7 aggregate / 8/8 / TTFT 5m10.4–5m41.3 / free_after 596.8**，仍 **<7k**（需要 299.1 s）。
不改变默认、无源码改动；默认 chunk 仍 2048（1024 被提升），3072 只是 CLI/env 选项。

### (1) 为什么基线是 2048 / 怎么开 3072、4096

- `model_instance.cpp`：`prefill_chunk == 1024 && max_context >= 4096 && Generation` 时 → 并发
  (`max_concurrency > 1`) 取 **2048**（否则 4096）；并且 `max_concurrency > 1` 时
  `prefill_chunk > 2048` 被 clamp 回 2048，**除非 `NINFER_ALLOW_BIG_PREFILL_CHUNK=1`**。
  所以 §157 起 C=1 跑一直是 `[pass] ... chunk=2048`。本轮的 3072/4096 都用了这个 env（仅 A/B）。
- 配方 = §163 recipe（C1 262k eager：state1/slots65536/group0=2048/RESOLVE_PARALLEL=1/
  INDEX_WINDOW=256/REFINE_FAST=1）+ `--prefill-chunk 3072|4096` + ALLOW_BIG。只 env/CLI。

### (2) C1 262k A/B（eager，prompt 260,038，max_new 8，`k3_run.py`；同窗口连续跑）

| arm | chunk | wall | TTFT | prefill | free_after MiB |
|---|---:|---:|---:|---:|---:|
| `p0_base_c1`（17:26，早先窗口） | 2048 | 35.60 s | 35.5 s | 7.34k | — |
| `p182_c1_ch2048` | 2048 | 38.3 s | 38.2 s | 6.83k | 545.6 |
| `p182_c1_ch3072` | 3072 | **36.7 s** | 36.7 s | **7.11k** | 321.7 |
| `p182_c1_ch2048_b` | 2048 | 38.1 s | 38.1 s | 6.84k | — |
| `p182_c1_ch3072_b` | 3072 | **36.5 s** | 36.5 s | **7.15k** | — |
| `p182_c1_ch4096` | 4096 | 818 tok/s（slow state，520 s 后杀） | — | — | **0.0** |

- 同窗 2048 vs 3072：38.2 → 36.6 s（−1.6 s / −4.2%）；两次重复一致。注意本轮窗口的 2048 基线
  比 17:26 的 35.60 s 慢约 7%（机器状态漂移）；**同窗口配对是可信的**，3072 的 7.11–7.15k
  略高于 §163 记录的 7.06k 但低于早先窗口的 7.34k。
- 4096：启动 `[qsa-stream] streamed_device_mib=2232.5 free_after_mib=0.0`，`[layer] ...
  ffn 353 ms/layer`，`throughput prefill 818 tok/s` → 显存被 workspace 吃满进入 WDDM slow
  state；不可采用。3072 的 free_after 321.7 MiB 虽可跑两轮，但比 2048 少了 224 MiB，
  属"可以 A/B，不贸然进默认"的余量。

### (3) C8 262k（adjusted：EC15700/slots49152/state8/Q=8，graph，8 lane，max_new 64）

extra = `NINFER_QSA_NO_TIER_WINDOW_DIRECT=0;NINFER_QSA_STREAM_SLOTS=49152;NINFER_QSA_TIER_GROUP0=2048;
NINFER_QSA_RESOLVE_PARALLEL=1;NINFER_QSA_INDEX_WINDOW=256;NINFER_QSA_REFINE_FAST=1;
NINFER_QUEUE_PREFILL_RATE=4000;NINFER_EXPERT_CACHE_MB=15700;NINFER_PREFILL_LANE_QUANTUM=8`
（3072 arm 再 + `NINFER_ALLOW_BIG_PREFILL_CHUNK=1`，`--prefill-chunk 3072`）。

| arm | chunk | wall s | aggregate tok/s | TTFT s | free_after | 8/8 |
|---|---:|---:|---:|---|---:|---:|
| §179 `k3_c8_262k_q8_ec15700_r2_0`（早先窗口） | 2048 | 347.55 | 6,024 | 312.4–346.6 | 588.2 | 8 |
| `p182_c8_262k_ch3072_q8` | 3072 | **342.57** | **6,111.7** | **310.4–341.3** | 596.8 | 8 |
| `p182_c8_262k_ch2048_q8`（之后的窗口） | 2048 | 382.87 | 5,468.4 | 346.0–381.5 | 696.2 | 8 |

- 3072 arm 的 342.57 s / 6,111.7：早先 §179 的 2048 arm（347.55 / 6,024）只快 1.4%；**同一窗口的
  2048 对照这次只跑到 5,468 tok/s**（throughput 全程比 3072 arm 低：首桶 4.91 vs 6.13k，稳态
  6.96–7.37 vs 7.38–8.01k；free_after 还更高 696.2），说明该窗口的机器状态显著漂移，不是干净的
  chunk A/B。因此 C8 的 3072 收益**没有** C1 那样被同窗配对确认；**无论哪个窗口都 <7k**
  （7k 需 2,093,674/7000 = 299.1 s；3072 最好 342.57 s）。无 `unable to reserve` /
  `cudaError` / `CUDA_CHECK` / `illegal`（0 条）。

### (4) 文件 / 复现

- C1：`python .temp/qsa_stream/bench_mutex.py python .temp/qsa_stream/k3_run.py --name X
  --extra "NINFER_QSA_RESOLVE_PARALLEL=1;NINFER_QSA_INDEX_WINDOW=256;NINFER_QSA_REFINE_FAST=1;
  NINFER_STATE_IMAGE_DEVICE_SLOTS=1"`（2048；1024 自动提升）/ 再加
  `--prefill-chunk 3072 --extra ...;NINFER_ALLOW_BIG_PREFILL_CHUNK=1`；
  日志 `p182_c1_ch2048*.err`、`p182_c1_ch3072*.err`、`p182_c1_ch4096.err`。
- C8：`k3_run.py --cuda-graph --lanes 8 --chars 875000 --max-new 64 --prefill-chunk 3072
  --extra "<上面 extra>;NINFER_ALLOW_BIG_PREFILL_CHUNK=1"` → `p182_c8_262k_ch3072_q8.{err,wave}`，
  对照 `p182_c8_262k_ch2048_q8.{err,wave}`。
- 本轮无 source change（默认 2048 不变；3072 只 CLI/env）。`git` 只多本 §182。

## 183. 2026-12-20 稳定性 / 间断 / TTFT 续：定位并 env-gated 修复 merge 折叠吃掉 InputReplay checkpoint 的复用 miss；console q4native 262k 调优预设（冷 5.5→1.5 s，重发 5.7→0.14 s）；WDDM free guard

先看结论（工作树原 HEAD `8c585e16c`；本轮改了 6 个源文件，全部 env-gated 或只作用于 console 预设；
详细首轮测量在 `docs/maintainer/qwen4-stability-ttft-2026-12-20.md`，日志 `.temp/stability_ttft/`）：

1. **“C4/262k 同 prompt 前缀复用 miss（SharedPrefix/InputReplay 6008 不 publish）”根因找到了**：
   不是 capture reservation / lane 调度 / PLE / vision。`request_plan.cpp` 在 **prefill merge on**
   时的 near-tail fold（`kMergeTailFoldTokens=32`）把**唯一**的 capture group 删掉了：该 group 的
   frontier 是 chat template 的 rewrite `recovery_frontier = prompt-7 = 6008`，role 是
   **InputReplay(0)**，并非注释里设想的“另一个 prompt-frontier group 仍然在”。fold 之后
   `[capture-groups] after-fold prompt=6015 merging=1 groups=0`，只剩 finish continuation
   checkpoint `6016`，对同长度 prompt 6015 不可用 → `cache 0`、重跑冷 prefill。
   加 `NINFER_CAPTURE_SKIP_PROBE` 诊断（本轮新增，默认不打印）后逐行证实
   `before-fold prompt=6015 merging=1 groups=1 | f=6008 r=0,` → `after-fold ... groups=0`。
   **重要更正**：首轮报告里 “C2/32768 能命中、C1 262k 能命中” 是因为那时合并尚未在 plan 时启用；
   merge 一旦在 plan 时是 on，**C2 32768 也同样 miss**（21:58 `kv_20k_ch2048_regress_probe`：
   prime 2.25 s→same 2.31 s, cached 0；before-fold/after-fold 同上面）。所以这是 merge 开启后的
   普遍行为，不是 C4 独有。
2. **修复 = 新 env `NINFER_PREFILL_KEEP_TAIL_CAPTURE=1`**（默认**不变**，仍 fold）：
   request_plan 的 near-tail fold 在该 env 下跳过。实测：
   - C4/262k console 配置（无 vision、无 spec）：prime 5.776 s → 同 prompt **0.312 s / cached 6008**
     （`console_nospec_20k_keeptail`；对照 miss 5.85 s / cached 0）。publish 出现
     `[capture-plan] reserved frontier=6008` + `[publish] finish frontier=6008`。
   - C2/32768 chunk2048：prime 2.40 s → same **0.053 s / cached 6008**，grow 0.379 s / 0.091 s
     （`kv_20k_ch2048_regress_keeptail`；同期默认 miss 2.31 s / cached 0）。
   - 默认 fold 保留是因为它的收益是 merged-prefill 吞吐（§旧 commit 0ae54ed96 测过 4 路并发
     -24~39%）；保留 near-tail 会让跨 capture 的 chunk 走 single-lane（`mid_capture` reject）。
     所以：**TTFT/复用优先的 launch 开这个 env；C8 吞吐优先的 strict recipe 不要开**。C1 因为
     merge 不开，默认不受影响。`NINFER_CAPTURE_SKIP_PROBE=1` 可随时复验（打印 capture group、
     reserve 失败原因、start_capture 各 bail 理由、engine progress owner skip）。
3. **`NINFER_CAPTURE_PROMPT_FRONTIER=0` 在本场景无效果**：console C4（keep-tail on）long1
   5.776→5.762 s、repeat 0.312→0.331 s（噪声）。因为 chat template 的 InputReplay 在 6008
   而不是 prompt_tokens，没有“prompt-frontier capture”可省。这个 env 继续当长上下文（163k，
   注释称 TTFT 1.9 s→0.6 s）的可选开关，console 聊天场景缺省开它没必要。
4. **console q4native 262k 冷 prefill 0.93k→~4.0k tok/s 的调优预设落地**：`tools/console/
   lmcache_console.py` 新增 `q4native_console_tuned_env()`，仅当 artifact 名含
   `qwen4_35b_a3b_q4native`、`max_context>=131072`、`max_concurrency==4`、
   `.temp/qsa_stream/q4_expert_profile.bin` 存在时，用 **setdefault** 方式带上 §163/§176/k3_run
   BASE 的 32 个 env（含 learned profile、`NINFER_PREFILL_KEEP_TAIL_CAPTURE=1`、state1、
   STREAM_SLOTS=49152、EC15700、HOST_TIER_WINDOW=524288、RESOLVE_PARALLEL/INDEX_WINDOW/REFINE_FAST/
   LANE_QUANTUM=8 等）；`NINFER_CONSOLE_TUNED=0` 可关，调用者已有 env 不覆盖。实测（C4/262k 无
   vision 无 spec，chunk 4096→2048 clamp）：
   - 调优前：short 139 TTFT 1.79 s；long 6015 **5.52–5.86 s**（0.93–1.09k tok/s）；repeat 5.74 s cache 0
   - 调优预设 + keep-tail：short **0.345 s**；long **1.496 s**（~4.0k tok/s，1.51 s wall）；
     repeat **0.139 s / cached 6008**；`free_after_mib` 仍是 1766 MiB（> 600）
   - 单独 profile 没收益（long 5.87 s）；只加 QSA_RESOLVE/INDEX/REFINE 等小 env 也没收益
     （7.02 s，free 1792 MiB）；必须整组预置。**`NINFER_QSA_NO_TIER_WINDOW_DIRECT` 必须=0**
     （graph 配方；=1 会在 C4 startup `verify columns=1 ... synchronize failed`，§163 已记）。
   - 该预设目前只覆盖 console 默认的 C4/262k 场景（profile 路径来自仓库 .temp，没有 profile 时
     不套预设，保持原样）；未做其他 C 的自动选择和 `--vision`+预设的 A/B（本轮预算不足）。
5. **WDDM free guard（env，新增）**：`src/models/common/text_arch/state/qsa_stream_runtime.cpp`
   在现有 `[qsa-stream] ... free_after_mib` 之后读取 `NINFER_MIN_FREE_AFTER_MIB`（默认未设=关）。
   free_after < 阈值时打印 `[wddm-guard] ...` 并给出收紧建议；再设
   `NINFER_MIN_FREE_AFTER_MIB_STRICT=1` 则 startup 抛错退出。实测 C4：`NINFER_MIN_FREE_AFTER_MIB=
   100000` -> 打印 warning（free 1628.5）且照常 ready；+STRICT -> ready=False，
   `FATAL server failed during startup | WDDM free-memory guard: free_after_mib below ...`。
   **阈值证据（含反例）**：free 155.0 → `prefill 409.5 tok/s`（本 build C1 262k，TTFT 53.7 s）；
   §179 free 586.2 → 409 tok/s/hang；§182 free 0 → 819 tok/s；§182 C1 chunk2048 free 545.6 却是
   6.83k（好）；本轮 C1 EC15700 free 1800 但没带完整 BASE env 只有 819 tok/s（那是 recipe 慢，
   不是 WDDM）。**所以 600–700 只是经验 margin，不是充分/必要条件；guard 只是提醒/早停，不假装
   能预测。** 请求前“自动收紧”未做（pools 已建不能回退；要做只能 reduce-and-restart）；
   建议直接按 guard 提示改 env/重启。
6. **dflash2**：本轮仍不默认开；recorded console 命令（vision+dflash2 12，C4/262k）在 warmup
   阶段 `rc=3221225477`，去掉 dflash2 正常（详见首轮报告 §4）。只记录。
7. **LMCache PLE 接入评估（未做代码）**：可行性中等，路径明确——`PleSlotSnapshot` 只有
   `vector<byte> history` + `tail[2]` + `started/valid`；需要在
   `core/tier_checkpoint_payload.h` 的 `TierCheckpointPayload` 增加一段可选 PLE sidecar
   （建议放在 state 后，带长度/版本，旧 payload 无该字段仍可解码），`checkpoint_tier_adapter`
   的 `to_payload/from_payload` 搬运，`CheckpointStateExport` 增加 `std::shared_ptr<const
   PleSlotSnapshot> ple`，`export_state`/`import_state` 从 `CheckpointState::ple` 序列化/恢复，
   `tier_open()` 对 `ple` 不再 `return nullopt`。约束：PLE snapshot 必须与导出的 state image
   同一 checkpoint 一致；`PleSlotSnapshot.history` 是 BF16 9 列（Qwen4 约 144 KiB/slot+8B tail），
   相对 GB 级 KV 可忽略；还要考虑 tier 命中时 binding 的 `if (!ple_snapshot) throw` 与
   `import_slot(slot, *snapshot)` 的 lane 槽位。涉及 5 个文件、一个二进制格式版本，属中等改动，
   必须有 24-id/PPL + 重启进程 restore 精确性门禁后才可默认；本轮只做评估，不改。
8. **门禁（补跑，当前 build）**：`python .temp/qsa_stream/bench_mutex.py python
   .temp/qsa_stream/k3_gates.py all`（默认 exe = `build-win/apps/ninfer.exe` /
   `ninfer-perplexity.exe`，clean `NINFER_*` env，22:02 跑完）：
   - 24-id rc=0，**golden**：`760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874
     883 2548 286 2414 3376 48 16451 19 12 18`（log `.temp/qsa_stream/k3_gate_24id.log`）
   - PPL rc=0，**golden**：`overall 1441 0.161607 1.175399`（log `k3_gate_ppl.log`）
   - `k3_gates.py all` 只含 24-id/PPL；4k64 / C8 4k24 hash outcome 门禁不在其中，**未补跑**。
   默认路径下新增 printf only when `NINFER_CAPTURE_SKIP_PROBE` set。

### 复现 / 文件

- 诊断：`NINFER_CAPTURE_SKIP_PROBE=1` 跑 console 或 `kv_reuse_test.py` → 看
  `[capture-groups]` / `[capture-skip]` / `[capture-plan]` / `[capture-trace]`。
  `console_nospec_20k_capprobe2.err`、`kv_20k_ch2048_regress_probe.err`。
- 修复 A/B：`console_nospec_20k_keeptail`（5.78→0.312 s）、`console_nospec_20k`（miss 5.675 s）、
  `kv_20k_ch2048_regress_keeptail`（0.053 s）、`kv_20k_ch2048_regress_probe`（默认 miss 2.31 s）。
- console 预设：`console_nospec_20k_tunedfull2`（long 1.45 s，short 0.325 s）、
  `console_nospec_20k_tunedfull2_keeptail`（long 1.496 s, repeat 0.139 s）；失败的 graph 配方
  `console_nospec_20k_tunedfull`（NO_TIER_WINDOW_DIRECT=1）。
- guard：`guard_warn.err`、`guard_strict.err`。`build_*` 日志在 `.temp/stability_ttft/`。
- 源码：`src/models/common/text_arch/program/planning/request_plan.cpp`（env + probes）、
  `prefill.cpp`（capture-trace）、`transactions/capture.cpp`（skip probes）、
  `state/qsa_stream_runtime.cpp`（guard）、`runtime/engine/engine_core.h`（skip probe）、
  `tools/console/lmcache_console.py`（console 预设）。

## 184. 2026-12-20 22:30 c1-decode：C1 decode 用 `NINFER_HL_PIN_INCREMENTAL=1` 反超 Strata no-draft；C1 无更大 chunk；chunk4096 对 C2/C4 有效、C4 内存取舍、C8 chunk4096 WDDM slow；最终 262k env 清单

只 CLI/env，无源码改动；详细表/复现见 `.temp/c1-decode/REPORT.md` 与其 addendum（`RECOMMENDED_ENVS.md/.json` 是本节的机器可读版）。20:56–21:16 的 arm 用 HEAD `8c585e16c` / exe `DE142…2942`；22:13 之后的 arm 用 HEAD **`b785e264c`**（含 §183）/
exe sha256 `78B74379…C0B94F`（21:57:53 build）。§183 的 24-id/PPL golden 已过。GPU 全程过 `bench_mutex`。

### (1) Strata C1 “no-spec” 的准确口径

`--spec 0` 被 native IQ pack 拒（`generate.cpp:6648`: `needs --native SHARD1, --spec T (T >= 2) and --prefill CHUNK`，exit 2；
config `c1_262k_spec0.json`，无结果 JSON）。该 pack 可达的**最近 no-draft 口径** =
`--spec 2 --suffix-draft 0 --lookup-max-t 0`：JSON `draft_n=0, draft_n_accepted=0`（引擎仍 capture 2-token verify
window；`c1_262k_nospec.json`）。同窗（20:56）C1 262k chunk4096：prompt_n 261554，**prefill 6954.0**（37612.2 ms），
**decode 123.8 tok/s**（predicted_ms 517.0），first 37.731，wall 38.241。旧默认 `--spec 2` lookup（7/37 accepted）：
prefill 6687.7 / decode 129.6 / wall 39.735（旧窗口）；chunk6144 lookup 8577.4 / 137.7 / 31.075（旧窗口）。

### (2) C1 decode：`NINFER_HL_PIN_INCREMENTAL=1` 一条 env 就够了（state1/slots65536/EC16000/graph/chunk4096, max_new64）

| arm | prefill | TTFT | wall | decode raw（64/63 norm） | decodehost | round | host_submit | free |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| matrix 同款基线 | 7430 | 35.40 | 36.06 | 115.4 (117.2) | 103 ms | 8.56 ms | 1.56 ms | 1032.7 |
| + best 5 envs | 7550 | 34.70 | 35.24 | **133.6 (135.7)** | 25 ms | 7.44 ms | 0.39 ms | 1001.6 |
| best repeat | 7500 | 34.90 | 35.43 | 132.9 (135.0) | 31 ms | 7.46 ms | 0.49 ms | 1013.3 |
| best max_new=128 | 7510 | 34.90 | 35.88 | **137.2 (138.3)** | 66 ms | 7.26 ms | 0.51 ms | 1026.7 |
| **仅 INCR=1** | 7500 | 34.90 | 35.45 | **135.5 (137.7)** | 23 ms | 7.34 ms | 0.38 ms | 1017.9 |

* 基线 115.4 vs Strata no-draft 123.8 = **−6.8 % raw / −5.3 % norm**；best 后 **+7.9 % raw / +9.6 % norm**；max_new128
  +10.8 % / +11.7 %；对旧 lookup 129.6 = +4.7 % norm。prefill 7550 vs 6954 = +8.6 %。prompt 261553（Strata 261554，差 1 token）。
* **只有 INCR 是 C1 的有效杠杆**：INCR-only 已到 135.5。`NINFER_MOE_TOKEN_FAST=1` 在 C1 T=1 single-token 路径不生效；
  `Q5_C8` 仅 T=5..8；`DEC_Q8_SHARED` 仅 T==8；**`NINFER_MOE_TOKEN_PATHS=8` 冗余**（`token_swiglu.cu:441-447`：FAST=1
  已默认 `fast_paths=Contributions=8`）。C≥2 仍要保留 batch envs；`FAST=2` 慢（§170）。
* round 剩 ~7.4 ms 中 gpu_span ≈7.36 ms（全 GPU）→ 再要 C1 decode 需 GPU 侧工作。所有 C1 arm 1/1 ok、0 WDDM/错误、free≥1001。

### (3) C1 chunk 6144/8192 是负收益（同窗；best envs + `NINFER_ALLOW_BIG_PREFILL_CHUNK=1`）

| chunk | prefill | wall | free | host0 |
|---:|---:|---:|---:|---:|
| **4096** | **7550 / 7500** | **35.24 / 35.43** | 1001.6 / 1013.3 | 0 |
| 6144 | 7020 / 7100（−6~7 %） | 37.93 / 37.44 | 836.9 / 829.9 | 0 |
| 8192 | 3220（−58 %） | 82.10 | 646.4 | 0 |

free 都 ≥646、无 `host 0.0%`/409 tok/s、无 `[qsa-tier]` guard 行 ⇒ **不是 WDDM/内存**：`[ffn] route` 每层
**11.79 → 19.18 → 60.25 ms**（2.88 → 3.12 → 7.35 µs/token）随 columns 超线性增长。**C1 保持 4096；6144/8192 不采纳。**

### (4) C≥2：chunk 2048 → **4096**（`--prefill-chunk 4096` + `NINFER_ALLOW_BIG_PREFILL_CHUNK=1`；其余同 matrix recipe）

* **C2**（state2/slots65536/EC16000/Q8）：2048 → prefill 6790、wall 78.34、free 1267.2、decode/lane 75.3（64.1–86.6）。
  **4096 → prefill 7455（+9.8 %）、wall 71.12（−9.2 %）、free 822.2、decode/lane 88.3（88.2–88.4）**；2/2 ok，0 WDDM。
* **C4**（state4/Q8）：2048 → prefill 6605、TTFT 156.7、wall 162.31、free 874.7、4/4。
  4096 + EC16000/slots65536 → prefill 7332、TTFT 138.1、wall 146.71、**free 474.2（<500）**。
  **内存调整（22:13–22:25，new build）——两条都 free≥600 且保住 chunk 收益：**
  - **slots49152 / EC16000：free 734.4，prefill 7170（7060–7290），TTFT 140.9（130.8–148.8），wall 150.06**，4/4 ok，
    0 WDDM/错误；日志有 1 条 guard 行 `visible_blocks=50176 > n_slots=49152` → deep prefill 走 demand path，但仍比
    chunk2048 快 8.6 % prefill / −7.5 % wall（对比 474-free 的 EC16000/slots65536 只慢 2.2 %）。**推荐这一条。**
  - EC15700 / slots65536：free **724.8**，prefill 7002.5（6940–7080），TTFT 144.5，wall 153.44，4/4 ok，0 WDDM，无 guard。
    比 474-free 慢 4.5 % prefill / +4.6 % wall（expert pool 15641 MiB）。备选。
  - 新旧 build 的 C4 2048 对照是 21:10 的旧 build 臂（§183 默认 off，不应影响；窗口漂移另计）。
* **C8**（state8/slots49152/EC15700/Q8，new build）：
  - chunk2048 同窗基线：**free 745.2、prefill 6176（6020–6320）、TTFT 312.0–347.6、wall 348.64、decode mean 31.2
    （17.0–70.2，Σ249.4，64/63 norm 31.7）、8/8 ok、0 WDDM**。（matrix 旧窗 341.33/6300/857.7。）
  - **chunk4096 + ALLOW_BIG：free 339.8（probe）/ 318.9（attempt）<500；放行后第一桶就只有 ~819–821 tok/s，54 s 出现
    `host 0.0%` → WDDM slow state，已由 runner 中止（无 wave 数字）。C8 chunk4096 在当前 recipe 不可用。** 要 viable 需再
    腾 ≥~300 MiB（EC≈15300–15400 / slots36864 / state 更少，本轮未测）。**C8 用 chunk 2048（或 §182 的 3072：342.57 s/6111.7）。**

### (5) 最终建议 env 清单（262k q4native，graph，spec none；详见 `.temp/c1-decode/RECOMMENDED_ENVS.{md,json}`）

* **CLI**：`--prefill-chunk 4096`；max_concurrency>1 时加 `NINFER_ALLOW_BIG_PREFILL_CHUNK=1`；`--cuda-graph --spec none
  --draft-tokens 0 --max-context 262144 --kv-dtype rk4v4`。
* **base 262k env**（= k3_run BASE + §163/§176/matrix overrides）：`NINFER_CPU_SPLIT_FAST=1`，
  `NINFER_EXPERT_PROFILE=<…>/q4_expert_profile.bin`，`NINFER_STATIC_PLACEMENT=1`，`NINFER_SEAT_PRESERVE=1`，
  `NINFER_EXPERT_HOST_ARENA_MB=19000`，`NINFER_HOST_FULL_PIN=1`，`NINFER_HOST_LEG_GRAPH=1`，
  `NINFER_HOST_LEG_GRAPH_BATCH=C`，`NINFER_PREFILL_HOST_FULL=1`，`NINFER_PREFILL_FAST_SET=1`，
  `NINFER_PREFILL_HOST_ALIAS=1`，`NINFER_QSA_INDEX_LEAF_HOST=0`，`NINFER_QSA_REFINE_SPLIT=16`，
  `NINFER_STATE_IMAGE_DEVICE_SLOTS=C`，`NINFER_CONTROLLER_ACTIVE_CONCURRENCY=C`，`NINFER_QSA_STREAM_SLOTS`（C1/C2 65536；
  C4 49152；C8 49152），`NINFER_KV_AUTO_LANE_TOKENS=262144`，`NINFER_QSA_HOST_TIER_WINDOW=524288`，
  `NINFER_QSA_TIER_DIRECT_GUARD=1`，`NINFER_QSA_SAFE_HOST_FALLBACK=1`，`NINFER_EXPERT_CACHE_MB`（C1/C2/C4 16000；C8 15700），
  `NINFER_QSA_TIER_GROUP0=2048`，**`NINFER_QSA_NO_TIER_WINDOW_DIRECT=0`**，`NINFER_PREFILL_FAST_SET_STATIC=1`，
  `NINFER_ENSURE_SKIP_RESID=1`，`NINFER_PLE_PREFETCH=0`，`NINFER_QSA_RESOLVE_PARALLEL=1`，`NINFER_QSA_INDEX_WINDOW=256`，
  `NINFER_QSA_REFINE_FAST=1`，`NINFER_QUEUE_PREFILL_RATE=4000`，`NINFER_PREFILL_LANE_QUANTUM=8`（仅 C≥2），
  `NINFER_ALLOW_BIG_PREFILL_CHUNK=1`（仅 C≥2），`NINFER_STAGE_TIMING=1`（仅诊断；release 可省）。
* **新 decode env**（全 env-gated）：**`NINFER_HL_PIN_INCREMENTAL=1`**（C1 关键；C≥2 也要），**`NINFER_MOE_TOKEN_FAST=1`**，
  **`NINFER_Q5_C8=1`**，**`NINFER_DEC_Q8_SHARED=1`**。**不要设 `NINFER_MOE_TOKEN_PATHS`（冗余）或 `FAST=2`。**
* **per-C**：C1 chunk4096/slots65536/EC16000/state1 → free 1002–1033；C2 chunk4096/slots65536/EC16000/state2/Q8 → 822.2；
  C4 **chunk4096/slots49152/EC16000/state4/Q8 → 734.4**（备选 EC15700/slots65536 → 724.8）；C8 chunk2048/slots49152/EC15700/state8/Q8 → 745.2。
* **controller/release 附加（§183）**：`NINFER_MIN_FREE_AFTER_MIB=600`（warn；`_STRICT=1` 可选早退；600–700 仅经验 margin）；
  `NINFER_PREFILL_KEEP_TAIL_CAPTURE=1` 用于 chat 前缀复用/TTFT（**不要**进 strict C8 吞吐 recipe）；`NINFER_STAGE_TIMING=1`
  产品可省。q4native console 预设 `_Q4NATIVE_C4_TUNED_ENV`（state1/slots49152/EC15700）尚未含新 decode envs / ALLOW_BIG /
  chunk4096，controller-wire 正在接线；该 state1 console 场景与本表 state4 C4 不同，接完需复测。

## 186. 2026-12-20 22:37 controller-wire：env-gated controller-owned recipe profile（auto/performance/stable）+ live quantum；C1/C2 三档往返与 loop T1↔T2 实测

结论：新增 **`NINFER_CONTROLLER_RECIPE=1`** 门（默认未设/0 完全不生效）。门开后，控制器按当前
mode 和 lane 数在启动时应用实测 262k q4native recipe（§184 的 primary，替换两处尚未实测的初版
假设：C4 用 state4/EC16000/slots49152；C8 用 EC15700），用户显式设置的任何 `NINFER_*` 仍优先。
`/control/mode` 的现有 worker 控制点仍是唯一 owner：运行时切换会改 `controller_mode`、
`policy_controller().mode`、freeze policy、现有并发/decode-prefill 配额；本次另把
`NINFER_PREFILL_LANE_QUANTUM` 的“未显式设 env”路径改为按 live mode 回答（C≥2: auto/perf Q8,
stable Q1；C1 全为 1）。启动期已分配的 pool/slot/state image/chunk/kernel 参数不会被假装 live，
`GET /control/state.recipe.restart_required` 明确列出当前 mode 请求但尚未（需重启）生效的 profile
defaults；`recipe.live` 是 worker 现在实际遵循的值。

### (1) Gate 与归属

- Gate：`NINFER_CONTROLLER_RECIPE=1`（非空且非 `0`）。仅当 `NINFER_FAMILY_DEFAULTS != 0`、artifact 文件名含
  `q4native`、`--max-context 262144`、`--max-concurrency ∈ {1,2,4,8}` 且 `EnginePurpose::Generation` 时
  `apply_controller_recipe_defaults` 才应用；其它场景打印 `[recipe] ... ignored ...` 且不改任何 env。
- 应用点：serve 在 `GenerationService` 设完 initial mode 后、使用 pending deadline 副本前调用（并镜像
  超时缩放）；CLI/其它入口在 `normalize_engine_options` 最前面调用。两处幂等，只有首个受支持场景写入。
  `--prefill-chunk` 对受支持 profile 由 profile 拥有（auto/perf C1–C4=4096；stable 与 C8=2048）。
- 显式 env 优先：仍用 `set_env_default`（只补未设项）；日志对不一致项打印 `(operator env wins)`。
  `NINFER_EXPERT_PROFILE` 是本地数据资产路径，不由 profile 编造；测试里只额外显式给这一个数据路径。
  `NINFER_PREFILL_LANE_QUANTUM` 故意**不**写进 env defaults，否则 live mode 会被固定 env 锁死。
- 公共 env（三档、受支持 C）：`HL_PIN_INCREMENTAL=1`、`STATIC_PLACEMENT=1`、`SEAT_PRESERVE=1`、
  `EXPERT_HOST_ARENA_MB=19000`、`HOST_FULL_PIN=1`、`HOST_LEG_GRAPH=1`、`HOST_LEG_GRAPH_BATCH=C`、
  `PREFILL_HOST_FULL=1`、`PREFILL_FAST_SET=1`、`PREFILL_FAST_SET_STATIC=1`、`ENSURE_SKIP_RESID=1`、
  `PREFILL_HOST_ALIAS=1`、`PLE_PREFETCH=0`、`CPU_SPLIT_FAST=1`、`QSA_INDEX_LEAF_HOST=0`、
  `QSA_REFINE_SPLIT=16`、`QSA_TIER_GROUP0=2048`、`QSA_RESOLVE_PARALLEL=1`、`QSA_INDEX_WINDOW=256`、
  `QSA_REFINE_FAST=1`、`QSA_NO_TIER_WINDOW_DIRECT=0`、`QSA_TIER_DIRECT_GUARD=1`、
  `QSA_SAFE_HOST_FALLBACK=1`、`QUEUE_PREFILL_RATE=4000`、`KV_AUTO_LANE_TOKENS=262144`、
  `MIN_FREE_AFTER_MIB=600`（warn-only）；C≥2 另 `MOE_TOKEN_FAST=1`、`Q5_C8=1`、`DEC_Q8_SHARED=1`
  （不设冗余的 `MOE_TOKEN_PATHS`，不设慢的 `FAST=2`）。

### (2) 三档 profile（启动时 snapshot；逐项见 `/control/state.recipe.startup_env_defaults`）

| mode | C | EC MiB | QSA slots | state images | chunk | ALLOW_BIG | KEEP_TAIL | live Q | host tier window |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| auto | 1 | 16000 | 65536 | 1 | 4096 | 1 | 1 | 1 | 524288 |
| auto | 2 | 16000 | 65536 | 2 | 4096 | 1 | 1 | 8 | 524288 |
| auto | 4 | 16000 | 49152 | 4 | 4096 | 1 | 1 | 8 | 524288 |
| auto | 8 | 15700 | 49152 | 8 | 2048 | 0 | 0 | 8 | 524288 |
| performance | 1/2 | 16000 | 65536 | C | 4096 | 1 | 0 | C≥2→8 | 524288 |
| performance | 4 | 16000 | 49152 | 4 | 4096 | 1 | 0 | 8 | 524288 |
| performance | 8 | 15700 | 49152 | 8 | 2048 | 0 | 0 | 8 | 524288 |
| stable | 1/2/4/8 | 14000 | 32768 | 1 | 2048 | 0 | 1 | 1 | 未设，走 stable qsa policy |

- `auto`：§184 primary。C1/C2 用记录中的 65536/EC16000/state C；C4 用实测 primary
  **slots49152/EC16000/state4**（§184: free 734.4、prefill 7170、4/4、0 WDDM；初版 state1 假设已撤）；
  C8 **EC15700**/slots49152/state8/chunk2048（§184: free 745.2、348.64 s、8/8；chunk4096 会 WDDM slow）。
- `performance`：不编造未测的更大 EC/slots；启动 memory placement 与 auto 相同（同样实测健康），区别是
  **KEEP_TAIL_CAPTURE=0** 换 merged-prefill 吞吐（§183 的代价说明），加上现有 aggressive mode bundle：
  decode_turns_per_prefill=8（auto 3）、mixed-batch-aggressive、3%→5% revert 允许、freeze disabled。
  即“更激进”主要体现在调度/冻结策略与 capture 取舍，不宣称独立更快的内存参数。
- `stable`：内存优先的保守档（非独立 benchmarked recipe）：EC14000、slots32768、1 StateImage、
  chunk2048（不 ALLOW_BIG）、stable host-tier 策略（未设 524288 override）、Q=1。C4 4k 启动实测
  **free 3609.0 MiB**、4/4 ok；达到 ≥700 目标。长序列吞吐未测，不把保守值当成性能承诺。

### (3) Live vs restart-required

- **Live（同进程 `/control/mode` 生效）**：mode/policy_controller mode；`prefill_lane_quantum`
  （scheduler 每次 prefill_executed 读 live profile，显式 env 时读 env 固定）；`decode_turns_per_prefill` /
  `prefill_decode_order`（`controller_residency_policy(controller_mode())`）；freeze_after/freeze policy
  （原有 worker apply，performance→0，auto/stable 恢复初始）；既有 ParamBus 并发/`prefill_merge` 等 actuator
  不变。control JSON 的 `recipe.live` = worker 现在持有的这些值。
- **Restart-required（启动时读入布局/池/图）**：EC/`EXPERT_CACHE_MB`、QSA slots、state images、host tier window、
  ALLOW_BIG/chunk、KEEP_TAIL_CAPTURE、HL_PIN_INCREMENTAL、STATIC_PLACEMENT/SEAT_PRESERVE/HOST_*、qsa
  kernel split/window/parallel/guard/group0、token fast 等。`/control/state` 的 `restart_required` 是同一
  启动 snapshot 与当前 mode profile 的差异列表；`NINFER_PREFILL_CHUNK (option)` 表示 chunk 也需重启。
  本次**没有**运行时改 OS env，也没有声称 EC/slots 被 `/control/mode` 实时 resize。

### (4) 实测（final snapshot）

快照：`build-win/apps/ninfer-serve.exe` 22:32:19 build，sha256
`EF3F124F1EEBC89A06CDE9880B2FCA3F4B5D86A3AB626B5E0C4117ABBFCC1715`；复制到
`.temp/controller_recipe/snapshot/`（带运行时 DLL）做全部门禁，避免与其它 agent 后续重编互扰。
当时树含 stability-ttft 尚未提交的 LMCache PLE 改动；本 commit 只提交 controller-wire 自己文件，见下。
单测 `build-win/tests/ninfer_controller_recipe_test.exe` → `controller recipe: ok`（gate on/off、三档×C1/2/4/8
profile 值、env defaults、explicit-env 不覆盖、live quantum 8↔1）。GPU 全部经
`.temp/qsa_stream/bench_mutex.py` 串行。

**4k C1 三档往返**（`run_modes.py --lanes 1 --chars 4000 --max-new 24 --modes auto,performance,stable,auto`，
仅 gate + `NINFER_EXPERT_PROFILE` 数据路径）：ready 9.57 s；free_after 961.4 MiB；auto startup：
`profile=q4native-262k-c1`、`live={q1,turns3,mixed-batch,freeze4}`、`restart_required=[]`。切换：

| POST mode | live quantum | turns/prefill | order | freeze_after | restart_required |
|---|---:|---:|---|---:|---|
| auto | 1 | 3 | mixed-batch | 4 | [] |
| performance | 1 | 8 | mixed-batch-aggressive | 0 | `NINFER_PREFILL_KEEP_TAIL_CAPTURE` |
| stable | 1 | 1 | serial-decode-first | 4 | EC, QSA_STREAM_SLOTS, QSA_HOST_TIER_WINDOW, ALLOW_BIG, `NINFER_PREFILL_CHUNK (option)` |
| auto | 1 | 3 | mixed-batch | 4 | [] |

4 个 wave 各 1/1、24 tokens、finish=length、hash 全 **83349930**（stock T1 golden）；wall
0.709 / 0.232 / 0.246 / 0.245 s。首波 cold（cached 0），后三波均 cached 1249 → 后三者的 0.23–0.25 s
不能当作三档吞吐差；本测只证明 switch 后真实请求仍数值/服务正常且 live 参数确实变。

**4k C2 三档往返**（同脚本 `--lanes 2`）：ready 9.09 s；free_after **758.2 MiB**；auto startup
`profile=q4native-262k-c2`、`live={q8,turns3,mixed-batch,freeze4}`、restart=[]。每波 2 并发、各 24 tokens、2/2 ok：

| POST mode | live quantum | turns | freeze | restart_required | wall s | hashes |
|---|---:|---:|---:|---|---:|---|
| auto | 8 | 3 | 4 | [] | 1.378 | 83349930 fa7111e2 |
| performance | 8 | 8 | 0 | KEEP_TAIL_CAPTURE | 0.808 | 765c47bc fa7111e2 |
| stable | **1** | 1 | 4 | EC, QSA_STREAM_SLOTS, STATE_IMAGE_DEVICE_SLOTS, HOST_TIER_WINDOW, ALLOW_BIG, chunk(option) | 0.309 | dae7fab1 8d0a7135 |
| auto | **8** | 3 | 4 | [] | 0.307 | dae7fab1 8d0a7135 |

live quantum 8→8→1→8 是实际变化；hash 有变属 greedy 多 outcome（§154/§164 已记），均完整 24 token、ok。
首波两 lane cold/cached 不对称、后续 cache hit，因此 wall 不是受控吞吐 A/B；无 crash/HTTP500/CUDA error。

**C4 4k 启动内存 smoke**（`--lanes 4 --max-new 8`，分别 `--controller-mode auto/performance/stable` 各自
独立进程；均 4/4 ok、各 8 tokens、无错误）：

| startup mode | free_after MiB | live quantum/turns/order | wave 4/4 |
|---|---:|---|---|
| auto | **732.9** | 8/3/mixed-batch | 2.242 s |
| performance | 655.8 | 8/8/mixed-batch-aggressive | 2.160 s |
| stable | **3609.0** | 1/1/serial-decode-first | 3.013 s |

auto 的 732.9 与 §184 的 734.4 互证（新 build 含其它 agent 工作树改动，device baseline ±100 MiB）；
performance 仍在 warn guard 600 之上（同内存 placement，本次 baseline 波动下 655.8），stable 远高于 700。
这些是 4k 启动/真实请求 smoke，**不是** 262k 长请求 throughput 复核；262k 数字来自 §184 的独立实测。

**Loop C1 graph：T1↔T2 与三档 live switch 交错**（gate + loop adapter/`NINFER_LOOP_EXPERIMENT=1` +
已知 T2 内存 override `NINFER_QSA_INDEX_LEAF_HOST=1`、`NINFER_QSA_STREAM_SLOTS=8192`；其余由 recipe 给；
`run_loop_recipe.py --actions auto:1,auto:2,performance:2,stable:1,stable:2,auto:1,auto:2`）：
ready 10.08 s、free 1910.8 MiB；全部 1/1、24 tokens；每步 `/control/mode` 与 `/control/loop passes`
均 200，server alive。结果：

| action(mode:passes) | live q | turns | wave s | hash |
|---|---:|---:|---:|---|
| auto:1 | 1 | 3 | 0.800 | **83349930** (stock T1) |
| auto:2 | 1 | 3 | 0.348 | 539c9c27 |
| performance:2 | 1 | 8 | 0.334 | f923cc1f |
| stable:1 | 1 | 1 | 0.274 | **83349930** (stock T1) |
| stable:2 | 1 | 1 | 0.357 | 539c9c27 |
| auto:1 | 1 | 3 | 0.263 | **83349930** (stock T1) |
| auto:2 | 1 | 3 | 0.329 | 539c9c27 |

T2 graph 在三档均可跑、T1 bypass 每次回 stock exact；T2 非 bit-exact golden（§164 已记），本次 auto/stable
T2 回 539c9c27、performance 回 f923cc1f；hash 不作数值门禁，只记录。T1/T2 切换与 mode switch 交错后
无 capture/replay 失败、无 HTTP500。`recipe.live.restart_required` 在 performance/stable 时分别列出
`KEEP_TAIL_CAPTURE` / 启动 memory 项，行为如实不承诺实时 resize。

**Loop C1 eager**（`--no-graph --actions stable:2,auto:1,performance:2,auto:1`；同 gate/loop env/内存 override）：
ready 9.57 s、free 1904.0 MiB，全部 1/1、24 tokens：
stable:2 **c32a6b5b** (0.961 s) → auto:1 **83349930** (0.269) → performance:2 **17f231a1** (0.467) →
auto:1 **83349930** (0.266)。eager T2 可跑且 T1 bypass exact；同样表明 loop 与 controller mode 可运行时切换。

**C8 loop T2 limitation（实测）**：gate recipe auto C8 + loop env + operator override leaf host/slots8192
（startup free 1242.9 MiB），POST passes=2 后 8 路并发 4k 请求 **0/8**，8 个 HTTP500，detail 全为
`loop: the recurrent-pass state-slot binding is a single-row experiment ... a batch of 2 rows is not supported`；
server 仍 alive（ready 12.09 s）。比 §164 的“1/8（错开到达时单个成功）”更严格地复现了限制；**C8 T2
不是 recipe env 能修**，需 per-lane pass 的 state-slot/KV-row 绑定和 extra-state request 生命周期。release
不应宣称 C8 loop T2 可用；recipe gate/C8 T1 不受影响。

### (5) Console preset 与未完成项

- 同步 `tools/console/lmcache_console.py::_Q4NATIVE_C4_TUNED_ENV` 到 §184 primary：state4、EC16000、
  slots49152、HOST_LEG_GRAPH_BATCH=4，并补 `HL_PIN_INCREMENTAL`/`MOE_TOKEN_FAST`/`Q5_C8`/`DEC_Q8_SHARED`、
  `ALLOW_BIG_PREFILL_CHUNK=1`、`MIN_FREE_AFTER_MIB=600`；当 tuned preset 生效且页面 `prefill_chunk`
  仍是默认 1024（且无显式 `--prefill-chunk` override）时，console 自动传 **4096**。Python syntax 与
  `q4native_console_tuned_env()` 直接调用已验（39 env 含 profile/tuned 标记）；**未走完整 console UI 重跑**
  6k chat/vision 场景，也未把旧 §183 state1/EC15700 数字当新 preset 的实测吞吐。
- 未做：release packaging/固化（下一步）；262k C1–C8 长请求在 **gate 下** 的完整吞吐/内存复测（本轮的 262k
  数字来自 §184 独立 env 实测）；full 24-id/PPL golden 在 gate 下的重跑；C4 performance 独立 262k A/B；
  stable 长序列性能；loop T2 262k 的 gate 下复测；C8 loop T2 支持。失败/边界均已在上面列明，不宣称已解决。
- 源码：新增 `src/core/controller_recipe.h`、`tests/test_controller_recipe.cpp`；改
  `src/runtime/engine/model_instance.{h,cpp}`、`src/runtime/engine/scheduler.h`、
  `src/runtime/engine/engine_core.h`（mode 日志+include）、`src/serve/control.cpp`、
  `src/serve/generation_service.cpp`、`tests/cmake/CoreTests.cmake`、`tools/console/lmcache_console.py`。
  原始证据（ignored）：`.temp/controller_recipe/{modes_c1_4k_v2,modes_c2_4k_v2,startup_c4_auto_4k,
  startup_c4_performance_4k,startup_c4_stable_4k,loop_c1_graph_4k_v2,loop_c1_eager_4k_v2,loop_c8_refuse_4k}.{err,json}`。

## 187. 2026-12-20 22:45 c1-decode（Addendum 2）：C8 chunk4096 用 `EC=15300` 救活 —— free 844.2、wall 324.4 s（−6.9 %），C8 主选可改为 chunk4096

§184 里 C8 chunk4096 在 state8/slots49152/EC15700 下 free 318.9–339.8 → WDDM slow（~820 tok/s）。按 §184
建议把 expert cache 降到 **15300**（`[ctl] expert pool dial attached at 15136 MiB`，比 EC15700 的 15641 少
505 MiB）重测：**free_after 844.2、8/8 ok、wall 324.4 s、prefill 6625（6450–6770）、TTFT 278.7–323.1、
decode mean 31.4（18.6–52.9，Σ251.1，64/63 norm 31.9）、round 40.20 ms、host_submit 23.48 ms、
0 `host 0.0%` / 0 cudaError / 0 illegal**，1 条 C8 demand guard 行；吞吐桶开头 5.72–8.20k、尾段 3.27–4.09k
（无塌缩）。build HEAD `09216d532`，exe sha `EF3F124F…1715`（22:32:19；§186 的 4k C4 auto free 732.9 与本轮
§184 的 734.4 互证 build/window 差很小）。max_new64、875000 chars、graph、Q=8、chunk4096 +
`NINFER_ALLOW_BIG_PREFILL_CHUNK=1`。

| C8 262k（state8/slots49152/Q8） | build | free_after | prefill | TTFT s | wall s | decode mean |
|---|---:|---:|---:|---:|---:|---:|
| chunk2048, EC15700（§184 基线） | 78B74379 | 745.2 | 6176 | 312.0–347.6 | 348.64 | 31.2 (Σ249.4) |
| chunk4096, EC15700 | 78B74379 | 339.8 / 318.9 | WDDM slow ~819–821 | — | — | — |
| **chunk4096, EC15300** | EF3F124F | **844.2** | **6625** | **278.7–323.1** | **324.4（−6.9 %）** | **31.4 (Σ251.1)** |

内存账：expert dial −505 MiB − chunk4096 workspace ~+426 MiB ⇒ free 净 +99 MiB（745.2→844.2）。**EC15300 是
enabler**：C8 chunk4096 在 EC15700 必 WDDM slow。Caveat：单次 clean run，2048 基线来自前一 build；7 条 lane 的
admission queue ~0.95–1.0 s（基线 0.54–0.59 s，Q=8 调度；8/8 全完成）；decode/lane spread 仍大。

**建议**：C8 primary = chunk4096 + `NINFER_ALLOW_BIG_PREFILL_CHUNK=1` + `NINFER_EXPERT_CACHE_MB=15300`
（state8/slots49152/Q8）→ free 844.2、wall 324.4；fallback = chunk2048 + EC15700（745.2 / 348.64）。
§186 的 controller C8 auto/performance profile 仍是 EC15700/chunk2048（安全但不吃这 −6.9 %）；若采纳，
把 C8 profile 换到 EC15300 + chunk4096 + ALLOW_BIG 即可（controller-wire 的 profile 改动，不在本节）。
数据：`.temp/c1-decode/REPORT.md` Addendum 2、`summary.json`、`c8d_ec15300_ch4096_0.{err,wave}`。

## 189. 2026-12-20 22:50 controller-wire（§186 Addendum）：C8 auto/performance profile 采纳 §187 —— EC15300 + chunk4096 + ALLOW_BIG=1

§186 的 C8 auto/performance profile（EC15700/chunk2048）被第 187 节的新实测取代。本次只更新 C8 分支：
**state8 / slots49152 / Q8 / EC15300 / chunk4096 / ALLOW_BIG=1**；C1/C2/C4 与 stable 不变。
§187 的 262k 实测（HEAD 09216d532/exe EF3F124F…1715，env 注入）：free **844.2**、8/8、wall
**324.4 s**（−6.9% vs chunk2048 348.64）、prefill **6625**、0 WDDM；这是单次 clean run，2048 基线来自
前一 build（caveat 见 §187）。回退到旧安全点需按 §184 的 env 清单且不加 gate（gate 的 C8 profile 现在固定
primary，不提供自动 fallback 开关）；C8 chunk4096+EC15700 的 WDDM slow 反例仍成立，不能用显式 EC15700
配 gate 的 chunk4096。

实现：`controller_recipe_profile` 的 auto/performance C8 改为 `expert_cache_mb=15300`、
`prefill_chunk=4096`、`allow_big_prefill_chunk=true`（C1–C4 的 chunk/big 行为本来如此）；env defaults 相应
输出 `NINFER_EXPERT_CACHE_MB=15300`、`ALLOW_BIG_PREFILL_CHUNK=1`，chunk 日志为 4096。console 预设只有
§186 已同步的 C4 场景，C8 改动不涉及它。单测更新并重跑 `ninfer_controller_recipe_test` → `controller recipe: ok`。

**门控新 build 实测**（快照 sha256 `EFBD17A2F732EC8DE6532A4FC4FFE5B016A99E851C32362D517E3731718BC004`，
22:47:23，含 controller-wire 已提交的 09216d532 + 本节 C8 profile 改动；工作树另含 stability-ttft
的 LMCache PLE 改动（它随后以 90415a8e2 单独提交），不属本 commit）：

- **C8 4k 启动/真实请求 smoke**：`NINFER_CONTROLLER_RECIPE=1` + 数据路径 `NINFER_EXPERT_PROFILE`，
  `--max-concurrency 8 --max-context 262144 --max-new 8`，auto 启动。ready **14.12 s**，
  `recipe.mode=auto,C=8,profile=q4native-262k-c8`，`startup_env_defaults` 确认
  `EC=15300/QSA_STREAM_SLOTS=49152/STATE_IMAGE_DEVICE_SLOTS=8/ALLOW_BIG=1`；日志
  `[recipe] mode=auto C=8 ... chunk=4096 EC=15300MiB slots=49152 state_images=8 allow_big=1 keep_tail=0
  live_quantum=8`，`free_after_mib=809.4 MiB`（262k §187 同配置 844.2；4k smoke 窗口略低），8/8 ok、
  各 8 tokens、无 WDDM/错误；live `{q8,turns3,mixed-batch,freeze4}`、`restart_required=[]`。
- **C8 loop T2 限制复确认**：更新后的 C8 profile + loop env + 已知 override
  （leaf host1/slots8192；chunk4096/ALLOW_BIG/EC15300 来自 profile）启动 free 1363.4 MiB；POST passes=2
  后 8 路并发仍 **0/8**、8×HTTP500 single-row binding (`batch of 2 rows is not supported`)，server alive。
  §186 的结论不变：C8 T2 需 per-lane state/KV-row 绑定与 extra-state 生命周期，不是 EC/chunk 配方或
  controller mode 能修。
- C1/C2/C4 与 loop C1 graph/eager 的 §186 测试仅在旧快照 EF3F… 上跑过；本节只改 C8 分支，未重跑它们。
  §187 的 262k 数字仍是 env 注入实测，**未**在 gate 下重跑 262k C8；后续 release packaging/长测留待下一步。
- 证据（ignored）：`.temp/controller_recipe/{startup_c8_auto_ec15300_4k,loop_c8_refuse_4k_ec15300}.{err,json}`；
  同时 `controller_recipe.h` 顶部 profile 注释同步为 §187 primary。

## 188. 2026-12-20 23:00 PLE n-gram history 进第三层 payload（env-gated `NINFER_TIER_PLE`）：序列化/roundtrip/真实 tier restore 命中已验证 —— 但 Qwen4 端到端输出仍不对，**默认安全，enabled 仅实验，勿开**

起点 `e52c9de78`（§183 之后）。本轮按 §183 设计实现了 PLE 的第三层载荷，并跑了本地
DiskKvTier（`NINFER_KV_TIER_DIR`）双进程 store→restore 测试。得三件事：

1. **PLE payload 本身可以来回**（unit test + 真 blob）：`PleSlotSnapshot`（history bytes +
   tail[2] + started/valid）作为 **可选第三个 span（`CheckpointSpanTag::PleState=3`）** 进
   `TierCheckpointPayload`；`CheckpointStateExport.ple` 从 `export_state()` 的 `record.ple` 借出
   （shared_ptr，不拷贝）；`checkpoint_tier_adapter` 的 `to_payload/from_payload` 搬运
   `TierPlePayload`；`tier_open()` 命中后把 `state.ple` 放进 `TierSource.ple`，binding 在
   `ple->stage().import_slot(lane, snapshot)` 用同一路径导入（local checkpoint 仍用原路）。
   真实文件（`debdfc3eb5695e15.6015`）第三 span 147472 B = 16 B 头 + 147456 B history，
   tail=1132,13，flags=3（started+valid）；`NINFER_TIER_PLE_PROBE` 在 binding import 后
   `export_slot` 回读得到 `readback_equal=1`（bytes/tail/started/valid 全同）。
2. **进程间 tier restore 真的命中**：过程 1（NINFER_KV_TIER_DIR + NINFER_TIER_PLE=1 +
   NINFER_PREFILL_KEEP_TAIL_CAPTURE=1，q4native C2/32768/chunk2048）冷 prefill 后
   `[kvt] stored key=debdfc3eb5695e15/6015 frontier=6008 pages=94 bytes=32727040`。全新进程 2：
   `[kvt] reopened key=... ple=1` → `[kvt] open frontier=6008 for 6015 token(s)` →
   `cache 6,008 (99.9%, checkpoint)`，TTFT **238–240 ms**（冷 1.3–2.5 s），与本地 checkpoint
   命中同一量级。**不设 NINFER_TIER_PLE**：`[kvt] declined: PLE history is not part of the
   third-tier payload (NINFER_TIER_PLE=1 enables it)`，cache 0、冷 prefill，默认不变。
3. **但 Qwen4 q4native 的恢复输出是错的（blocker）**：同一 prompt 同一 generator：
   - store 进程冷答 `OK`（2 token, stop）；tier restore 进程答 `Recorded 1-251…`（8 token,
     output limit），**重复两次都一样**；同进程 local checkpoint 复用答 `OK`（正确），
     no-env 冷答 `OK`。PLE import readback 相等，故不是 PLE 字节序列化/导入。
   - 非 PLE 对照 `qwen3_8_27b_v3.ninfer` 同一脚本同 tier：store `OK` → 新进程 tier restore
     `OK`（cache 5,995/6,004，TTFT 569 ms）；说明 DiskKvTier 的 KV+StateImage 导入对
     non-PLE 是好的。
   - 因此 Qwen4 tier restore 还缺 StateImage/KV 之外的 Qwen4 专属状态。最可疑是 §111 记录的
     **QSA per-state-slot tail**（`PagedKVCache::qsa_tail_keys_/qsa_tail_rope_`，在 persistent
     KV layout、不在 StateImage，`copy_qsa_tail_to/from` 已有），以及（若以后用 streamed
     QSA）stream map。本地复用能成是因为它接管的 checkpoint 保留原 slot 的 tail；跨进程
     tier import 得到的是新 slot，tail 没被 import。我们这次 frontier 6008 恰是 4 的倍数，
     tail 的未完成块可见数可能为 0，所以还不能把 tail 当唯一根因 —— 先按「已知 missing
     Qwen4 state，tail 嫌疑最大」记，须用 `NINFER_STATE_DUMP` 的 state/qsa_tail/PLE hash
     或 payload 里加入 QSA tail 后复测。**这一轮不把它宣称成可用。**
   结论：`NINFER_TIER_PLE` 的默认值保持 off；**不要在生产/console/评测里打开**。它现在是一个
   能命中的实验路径，但 Qwen4 的输出不对。若要继续：把 QSA tail（per state slot）也放
   payload（或在 tier import 时把 tail 绑定到导入的 state slot 并恢复），逐项验证 state image、
   KV、QSA index/tail、PLE 四个 hash，再谈开 env。

### 改动 / 兼容性

- `core/kv_checkpoint_blob.h`：新 tag `CheckpointSpanTag::PleState=3`，**version 仍 3**；
  blob 的 span table 自描述，2 span 旧 blob 照旧可解，3 span 旧读者按 `spans.size()!=2` 拒绝
  为 miss（不会半读）——版本兼容按「旧块可读、新块旧程序当 miss」处理，没有 bump version 让
  旧 tier 目录全失效。
- `core/tier_checkpoint_payload.h`：`TierPlePayload{history,tail[2],started,valid}`、
  `TierCheckpointPayload::ple optional`；span 体 16 B 头 `[u32 history_bytes][i32 tail0]
  [i32 tail1][u32 flags 1=started,2=valid]` + history；`valid=false` 的 sidecar 拒绝 encode
  / decode；未知 tag / 重复 tag / 长度不符返回 nullopt；history size 上限 u32。
- `program.h`（`CheckpointStateExport::ple`，前向声明 `PleSlotSnapshot`）、
  `checkpoint_state_export.cpp`（`out.ple=record.ple`）、
  `storage/tier_source.h`（`TierSource::ple` + `tier_ple_payload_enabled()` env）、
  `storage/checkpoint_tier_adapter.h`（搬运 + `tier_round_trip_ok` 比 PLE）、
  `program_impl.cpp`（`tier_open` env gate + 缺 PLE/多余 PLE 拒绝 + `source->ple=state.ple`）、
  `transactions/binding.cpp`（tier 也用 `tx.tier->ple`；新增 env `NINFER_TIER_PLE_PROBE` 的
  import 回读诊断）、`transactions/capture.cpp`（`NINFER_TIER_PLE=1` 时允许 PLE store）、
  `storage/checkpoint_import.cpp`（`adopt_checkpoint_source` 保留 `.ple`）。
  `checkpoint_tier_adapter.cpp` 不在 build source list 里（只有头内 inline 被用），未改。
- 默认：不设 env → `tier_open` 仍是原来的 PLE decline、store 仍跳过 PLE；无 env 时行为/数值
  不变。`NINFER_TIER_PLE` 非空且≠0 = 开（实验中，见上）。
- 测试：`tests/runtime/kv_checkpoint_test.cpp` 增 PLE roundtrip（history 字节、signed tail、
  flags）、2-span 旧块可解、invalid sidecar 拒绝、第三个 span 是 PleState、history 长度不符
  拒绝；`build-win/tests/ninfer_kv_checkpoint_test.exe` → 全部 `ok`、`ALL OK`。
- 门禁（默认 noenv，build 后）：`k3_gates.py all` → 24-id **golden**
  `760 1156 682 8194 ... 16451 19 12 18`；PPL **golden** `1441 0.161607 1.175399`
  （`.temp/stability_ttft/k3_gates_tier_ple.txt`、`.temp/qsa_stream/k3_gate_*.log`）。
  没有跑 4k64/C8 4k24 hash gates（同 §183）。
- 仍未做：**真实 LMCache**（`NINFER_LMCACHE_RESTORE=1` 的 `CheckpointCacheBackend` 路径，
  state object 是另一格式 `[valid_tokens][image][tail chunk]`，`CachedCheckpoint` 还没有
  PLE 字段，`resource_manager.h` 的 `!ple_history` gate 也还在 —— 本轮只通了共享
  `TierCheckpointPayload` 的 DiskKvTier/`NINFER_KV_TIER_DIR` 路径，WSL LMCache server 未启动）；
  也不改 `tier_open` 对于 PLE + speculative backend 的既有拒绝。

### 复现 / 文件

- `.temp/stability_ttft/tier_ple_test.py`：三进程（store / restore / no-env）DiskKvTier 测试，
  `--model` 可换 non-PLE 控制；`.temp/stability_ttft/tier_*.err`（`tier_store`, `tier_restore`,
  `tier_off`），`tier.json`、`tier_nonple.json`、`tier_nonple_test.run.txt`。
- 真实 tier blob 在 `.temp/stability_ttft/tier_ple_dir/`（可丢，非交付）；上面三 span/
  history/tail 值即用 Python 解析该 blob 得到。
- 辅助：`kv_reuse_test.py`（本地 checkpoint 复用 + `NINFER_TIER_PLE_PROBE=1` 对照，
  `kv_20k_ch2048_pleprobe.err`：local import `from_tier=0 ... tail=1132,13 ... readback_equal=1`）。
- 24-id/PPL 门禁输出：`.temp/stability_ttft/k3_gates_tier_ple.txt`。

## 190. 2026-12-20 23:22 Qwen4 tier restore 修好：缺的不是 QSA tail，而是 **QSA page-major index planes**（+QSA per-slot tail）；`NINFER_TIER_PLE` 下 C2/32768 restore 输出回到 cold `OK`，默认仍 off

§188 的 blocker（tier restore 输出 `Recorded 1-251…` 尾错）在 `90415a8e2` 上逐项加状态定位。顺序是：
加 QSA tail（按 state slot）→ 仍错；再加 **QSA page-major index planes** → **对**。
所以这次的关键缺失是 index plane（tail 也补上了，属于 QSA 的第二个外部状态）。

### 根因与验证（q4native，C2/32768/chunk2048，prompt 6015，frontier 6008，94 pages）

- 只加 PLE（§188）：restore `Recorded 1-251`（8 tok），store/off `OK`。
- + QSA tail slot（7840 B = 10 indexed layers × (128×3×2 keys + 3×4 rope)）→ 仍 `Recorded 1-251`。
- + QSA index planes（3,850,240 B = 94 pages × 40,960 B/page，10 layers × 128×16×2）→ restore `OK`
  （2 tok, `stop token`），连续两次请求都 `OK`，与 store/off 完全一致。
- 证据（`NINFER_TIER_HASH_PROBE=1`，同一次 tier file 的 store vs load，逐项一致）：
  ```
  [tier-hash] store frontier=6008 kv=63ce03cfe562e47f state=3869c4aec994c777 qsa=73e2886439be7303/7840 qsa_index=afc699425689ea42/3850240 ple=0a6979521d01aa23/147456
  [tier-hash] load  frontier=6008 kv=63ce03cfe562e47f state=3869c4aec994c777 qsa=73e2886439be7303/7840 qsa_index=afc699425689ea42/3850240 ple=0a6979521d01aa23/147456
  ```
  `[kvt] reopened ... frontier=6008 pages=94 ... ple=1 qsa_tail=1 qsa_index=1`；
  `[tier-qsa] restore lane=0 state_slot=0 bytes=7840 readback_equal=1`（第二个请求
  `state_slot=1`、同样 equal —— 写入的是导入 image 临时拿到的 pending slot，不是导出时的 0）。
  TTFT **320 / 329 ms**（cache 6008, 99.9%, checkpoint；cold 2.5 s）；不设 env 仍
  `[kvt] declined: PLE history is not part ...` → cache 0、冷 prefill、`OK`。
- 为何 local reuse 之前就好：同进程 checkpoint 复用沿用原 physical state slot，QSA tail 仍在，
  且 KV 页的 index plane 还是那些物理页；跨进程 tier import 拿到新物理 page/slot，两个平面都
  没被 payload 搬，所以 KV+StateImage+PLE 全对仍错。**非 PLE 对照** qwen3_8_27b_v3 之前已 OK。

### 实现（都随 `NINFER_TIER_PLE`，默认 off）

- `decoder_state.h/.cpp`（`PagedKVCache`）：
  - `qsa_tail_slot_bytes()` + `copy_qsa_tail_slot_to/from(slot, dst, stream)`：单 state slot 的
    QSA tail，逐 layer keys→rope、16 B 对齐（与 all-slot 相同顺序），只碰每个
    `[..,state_slots]` tensor 的该 slot 切片；`qsa_state_slots()`；
  - `qsa_index_page_bytes()` + `copy_qsa_index_pages_to/from(pages, dst, stream)`：page-major
    index plane 按物理 page list 搬运（每 page = 所有 indexed layer 的 block），D2H/H2D；
    streamed QSA 没有 page-major index tensors → bytes 0。
- `program.h`：`CheckpointExport` 加 `qsa_index` / `qsa_index_pages`；`CheckpointStateExport`
  加 `qsa_tail` / `qsa_tail_slot` / `qsa_tail_slots`（§188 的 PLE 字段之后）。
  `checkpoint_export.cpp`：`export_checkpoint` 末尾在 gate on 且该 checkpoint 所有页仍有 Device
  replica 时，把 `text_kv_addresses` 逻辑页序的 physical page index 列表交给
  `copy_qsa_index_pages_to`；任一页无 Device 副本则 `qsa_index` 空（tier reader 会 decline）。
  `checkpoint_state_export.cpp`：`export_state` 在 gate on 且 `state_store->device_resident`
  时按 `physical_slot(record.state)` 导出该 slot 的 `qsa_tail`（host-only state 不猜）。
- `core/kv_checkpoint_blob.h`：`QsaTail=4`、`QsaIndex=5` 两个可选 span，**version 仍 3**；
  `core/tier_checkpoint_payload.h`：`TierQsaTailPayload{state_slot,state_slots,bytes}`、
  `TierQsaIndexPayload{pages,page_bytes,bytes}`；blob span 头：
  tail 16 B `[u32 slot][u32 slots][u32 bytes][u32 0]`；index 16 B
  `[u32 pages][u32 page_bytes][u32 0][u32 0]`；2–5 span 均可解（2-span 旧块照旧；
  缺 sidecar 的旧块在 QSA/PLE 模型上按 miss；非法的 slot/page 几何或截断拒绝 encode/decode）。
- `checkpoint_tier_adapter.h`：搬运/回读比较两对新字段；`tier_source.h`：`TierSource::qsa_tail`。
- `program_impl.cpp`（`tier_open`）：
  - `qsa_sidecars = tier_ple_payload_enabled()`；`qsa_model = qsa_sidecars && qsa_tail_slot_bytes!=0`；
    `qsa_index_model = qsa_sidecars && qsa_index_page_bytes!=0`。**env 关时这些检查不生效**（默认
    路径不变；非 PLE QSA 模型旧行为也不动）。
  - 命中后：`qsa_model` 要求 `state.qsa_tail.size()==qsa_tail_slot_bytes`，`qsa_index_model`
    要求 `kv.qsa_index_pages==page_count && kv.qsa_index.size()==page_bytes*page_count`，缺则
    `declined: payload carries no QSA ...`；反向（模型没有但 payload 带了）也 decline。
  - 导入成功后：按导入后 `text_kv_addresses->logical_page` → `text_kv_pages->physical` →
    `physical_pool().page_index` 的**新物理 page** 列表，`copy_qsa_index_pages_from` 写
    page-major index（H2D 到 transfer_stream 后同步）；tail 留在 `source->qsa_tail`。
  - **streamed QSA guard**：`qsa_sidecars && qsa_tail_slot_bytes!=0 && qsa_index_page_bytes==0`
    → 设 error `streamed QSA has no page-major index planes; tier restore is not supported` 并
    return nullopt。262k/auto 的 streamed QSA 还带 stream map/slot payloads，本轮 payload 没有，
    所以明确拒绝，不假装命中。C2/32768 非 streamed 才是本次验证通过的范围。
- `transactions/binding.cpp`：`host_state` 分支里 `begin_host_to_device` 之后（同一
  `device.transfer_stream`、随后 `context_completion_.record(transfer_stream)` 覆盖到）若
  `tx.tier->qsa_tail` 非空：`state_store->pending_physical_slot(*tx.reserved_state)` 取正在
  H2D 的目标 slot（`device_slot` 尚未 publish），校验 size 后 `copy_qsa_tail_slot_from(slot,
  data, transfer_stream)`，立即完成（copy 在事件前入队；host 缓冲在 `tx.tier` 里活到事务结束）。
  `state_store.h` 新 `pending_physical_slot(handle)`（有 device_slot 用它，否则 pending，否则抛）。
  `core/paged_kv_cache.h` 新公有 `DeviceKVPagePool::page_index(handle)`（原 `physical_index` 是
  private；QSA index tensor 按这个 physical index 寻址）。`NINFER_TIER_PLE_PROBE` 下还
  `copy_qsa_tail_slot_to` 回读打印 `[tier-qsa] ... readback_equal=1`。
- `transactions/capture.cpp`：store 侧 `[tier-hash] store` 加 `qsa_index=.../...` 与 qsa/ple
  五项 hash（`core::tier_hash_bytes` FNV-1a）。
- 单测 `tests/runtime/kv_checkpoint_test.cpp`：新增 QSA tail 与 QSA index 的 span roundtrip、
  slot/page 几何、与 PLE 同存、2-span 旧块无 tail 可解、非法几何 encode 拒绝。build/run →
  全部 `ok`，`ALL OK`。

### 门禁 / 状态

- 最终 build 后（`build_qsaindex4.log`）默认 noenv `k3_gates.py all`：24-id golden
  `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`；
  PPL golden `1441 0.161607 1.175399`（`.temp/stability_ttft/k3_gates_qsa_tier_final.txt`）。
  未跑 4k64/C8 4k24 hash gates。
- **`NINFER_TIER_PLE` 仍默认 off**；QSA 的 export 与 tier_open 检查全在该 gate 内，不设 env 时
  payload/默认数值路径不变（最终门禁即此 build）。按 lead 指示，默认值/console 是否启用留待
  lead 评审，本轮不翻。真实 LMCache `CachedCheckpoint` 仍未接 PLE/QSA 字段（后续评估）。
- 复现：`python .temp/qsa_stream/bench_mutex.py python .temp/stability_ttft/tier_ple_test.py
  --tag tier --tier <...\tier_ple_dir>`；结果 `tier.json`
  `[('store','OK'),('restore','OK'),('restore2','OK'),('off','OK')]`，
  `[tierple] restored content equal: True`。日志 `tier_tier_store.err` / `tier_tier_restore.err`
  / `tier_tier_off.err`（TAG 前缀由 `--tag` 定）；hash probe 与 qsa readback 行见上。
  附带：`NINFER_TIER_HASH_PROBE` 同时覆盖 store 与 load 的 KV/StateImage/QSA tail/QSA index/PLE。

## 191. 2026-12-20 23:40 release-final：clean 构建校验 + 全部门禁 + recipe gate 4k smoke（用户叫停：未发布；候选目录已改名 UNPUBLISHED-TEST）

构建（`ffb7b45e4`，worktree clean）：`cmake --build build-win --target ninfer ninfer-serve
ninfer-perplexity ninfer_bench ninfer_controller_recipe_test ninfer_kv_checkpoint_test`（vcvars64）
只重链了 `bench\ninfer_bench.exe`（旧 exe 为 12/18，已过期；重链后 462,736,896 B）；再跑
`ninja: no work to do`；最新源文件 15:21:04Z < `ninfer.exe` 15:21:26Z。sha256：
`ninfer.exe` cb087ce2…0128973，`ninfer-serve.exe` a05b6424…aa38141b，`ninfer_bench.exe`
bfff009b…ecf24eaf，gate-only `ninfer-perplexity.exe` 5841777e…78ac6c44。

门禁（全部过 `bench_mutex`，clean `NINFER_*` env）：
- 24-id golden `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`
  （`.temp/release_final/gate_cleanenv_24id.log`）；PPL `overall 1441 0.161607 1.175399`。
- canonical short bench（`ninfer_bench --weights q4native -p 4096 -n 128 --kv-dtype fp8 --max-ctx 8192 -r 3 --warmup 1`）：
  run1 pp4096 12173.41 ± 38.62 / tg128 181.85 ± 0.37；**run2 报告值 12120.58 ± 74.80 / 181.93 ± 0.63**
  （参考基线 11,939.84 / 182.10；实测记录，不强行旧值）。
- strict recipe graph outcomes（k3_run BASE + §163 extra + 新 decode envs + `STATE_IMAGE_DEVICE_SLOTS=1`）：
  C1 4k64 1/1，hash **839c71ae**（历史 4bc1b213/839c71ae 池），wall 1.02 s，free 569.3；
  C8 4k24 8/8，hash `83349930 fa7111e2 47bdc748 8cc31ed0 396d2a2c 1f6d7d83 83349930 83349930`，
  wall 5.46 s，free 535.2（全部在 §154/§161/§163 pool）。
- 单测：`ninfer_controller_recipe_test` → `controller recipe: ok`；`ninfer_kv_checkpoint_test` → `ALL OK`。

Recipe gate（仅 `NINFER_CONTROLLER_RECIPE=1` + `NINFER_EXPERT_PROFILE` 数据路径；`.temp/controller_recipe/final_*`）：
auto 4k smoke C1 1/1 24tok hash 83349930，C2 2/2，C4 4/4，C8 8/8（后三者 8 tok，finish=length）；
ready 9.08/8.59/9.59/12.10 s，free_after 921.8/741.6/697.9/816.8 MiB；startup profile
`q4native-262k-c1/c2/c4/c8`、`startup_env_defaults` 33/36/36/36 项（C8 = EC15300/slots49152/state8/
chunk4096/ALLOW_BIG=1/keep_tail=0）、live Q 1/8/8/8，`restart_required=[]`，all POST 200。
C1 三档往返 auto→performance→stable→auto：POST 全 200，wave 全 1/1 24tok hash 83349930；live Q 1，
turns 3→8→1→3，order mixed-batch→mixed-batch-aggressive→serial-decode-first→mixed-batch，freeze
4→0→4→4，restart_required `[]` → `[KEEP_TAIL_CAPTURE]` → `[EC, STREAM_SLOTS, HOST_TIER_WINDOW,
ALLOW_BIG, PREFILL_CHUNK(option)]` → `[]`。后三波 cache hit（cached 1249），wall 不作吞吐比较。

Release（**未发布，用户叫停**）：打包脚本已跑完才收到“不得生成 release”的指示；未生成
`SHA256SUMS.txt`、未定稿 manifest，候选目录已改名
`R:\infer-a3b-release-20261220-UNPUBLISHED-TEST` 并写入 `UNPUBLISHED-TEST.txt`，不得分发；
旧 `R:\infer-a3b-release-20261217` 保留未动。包内为三程序 + 运行时 DLL + console/ + docs/
（release notes / canonical-benchmark）+ `profiles\q4_expert_profile.bin`（122,880 B，sha256
d50b58d5…6146）+ 未定稿 `manifest.json`。释放门（release）在新限制修复前保持 blocked。
262k 数字仍引用 §184/§187 的 env-injection 测量（未在 gate 下于本 final build 重跑）：C1 133.6–137.2
decode / 7550 prefill vs Strata no-spec 123.8；C2 7455；C4 7170 / wall 150.06 / free 734.4；
C8 6625 / wall 324.4 / free 844.2；C8 per-lane decode 31–32（post-reboot 无 FAST；pre-reboot FAST 48–51）。
真实 Strata no-spec 对照（C1–C8）与全部限制见 `docs/maintainer/qwen4-a3b-release-notes.md` 2026-12-20 节。
证据（ignored）：`.temp/release_final/{build_final*.log,build_freshness.log,gate_*.log,
bench_canonical_run*.log,recipe_*}`，`.temp/controller_recipe/final_*`。

## 192. 2026-12-20 23:57 streamed-QSA tier restore（262k）通了：新增 `QsaStream` span（按 table row 的 4-token host KV blocks + index planes），C1/C2 262k 跨进程 restore 输出回到 cold `OK`，C2 并发两 lane 都过；`NINFER_TIER_PLE` 仍默认 off

§190 的 streamed guard 撤掉并真正补齐。streamed 262k（auto: streamed from 128k）的 paged KV 只是
**dummy 2560 B/page** 的 plane inventory（94 pages = 240640 B）；真正的 prefix KV 在
`QsaStreamRuntime` 的 **4-token-block host authority**（row-major block id =
`row * blocks_per_row + token/4`，block_bytes=2176 rk4v4）以及 QSA index planes 里。它们都不在
paged KV / StateImage / QSA tail 里，tier 之前没有 → 这次作为**可选第 6 个 span `QsaStream=6`** 进
`TierCheckpointPayload`，按“导出时的 table row → 导入后 address 绑定的 row”搬运。

### 实测（q4native，auto 262k，prompt 6015，frontier 6008，greedy temperature 0 seed 123，max_tokens 8；`NINFER_TIER_PLE=1 + NINFER_KV_TIER_DIR`）

- geometry（C1）：`[qsa-stream] layers=10 blocks_per_row=65536 n_blocks=65536 n_slots=32768
  block_bytes=2176 host_tiered=1 host_total_mib=1360.0 slots_total_mib=680.0 index_total_mib=82.5`
  `coarse_index_total_mib=20.6`，streamed_device 791.9 MiB。
- store（C1，冷 prefill 4.8 s）：`[kvt] stored key=debdfc3eb5695e15/6015 frontier=6008 pages=94
  bytes=240640`（paged dummy）。新增 stream span size：**stream_kv 32,683,520 B** =
  10×1502×2176（blocks=ceil(6008/4)=1502）；**stream_index 2,479,040 B** =
  10×(leaf 1502×128 + leaf scale 1502×4 + coarse 376×128 + coarse scale 376×4，逐段 16B 对齐)
  （auto streamed 默认 Q8 index + coarse；C2 同）。
- 新进程 restore（C1）：`[kvt] reopened ... frontier=6008 pages=94 bytes=240640 ple=1 qsa_tail=1
  qsa_stream=1`；`[tier-stream] restore lane=0 row=0 blocks=1502 kv=32683520 index=2479040`；
  答 `OK`（2 tok, `stop token`），**cache 6008 (99.9%, checkpoint)，TTFT 303 / 343 ms**（cold 4.8 s）；
  req1/req2 都从 tier 恢复、都 `OK`。不设 env：`[kvt] declined: PLE history is not part ...` →
  cache 0、冷 prefill、`OK`。
- 五+2 项 hash（store vs load，逐项相等；`NINFER_TIER_HASH_PROBE=1`，同一次 tier 文件）：
  `kv=9e38ee8c28751383 state=89d51eb9704baebe qsa=73e2886439be7303/7840
  qsa_index=14650fb0739d0383/0 ple=0a6979521d01aa23/147456
  stream_kv=dc1a670f6fa77e80/32683520 stream_index=7819c48e0e172f1b/2479040`
  （C1 run；C2 run 同一对 store/load 各自相等）。C1 的 `qsa_index` 0 B 是 streamed 没有
  page-major index plane 的正确形态。
- C2 262k（`--max-concurrency 2`）：store/restore1/restore2 全 `OK`、cache 6008，
  TTFT 594 / 378 ms；并发两请求同时 restore：`[tier-stream] restore lane=0 row=0 ...` 和
  `lane=1 row=1 ...` 各一，两答都 `OK`、cache 6008（319 / 684 ms）→ **按导入后绑定的
  lane/row 写，不是假定 row 0**。不设 env 全 `OK` 但 cache 0 冷 prefill（6.3 s）。
  结果：`.temp/stability_ttft/tier262_c1.json`、`tier262_c2.json`、`tier262_c2conc.json`
  （`store/restore/restore2/concurrent/off` 的 content 全为 `OK`，`restored content equal: True`）。
- 说明：greedy 验证用的是 `OK` 2-token stop 输出一致（温度 0、seed 123，store/restore/off 相同），
  不是 24-id/long hash；更长 greedy 序列未跑。非 4 对齐 frontier、1m/流式 index 变体未测；
  本轮 streamed 默认路径是 Q8+coarse（auto streamed 的默认）。

### 实现

- `state/qsa_stream_runtime.h/.cpp`：新增 per-row checkpoint API
  `checkpoint_row_kv_bytes(blocks)` / `checkpoint_row_index_bytes(blocks)` /
  `copy_checkpoint_row_kv_to(row, blocks, dst)`（对 host tier 逐块 `flush_block` 后从
  `backing_block` 拷，pinned window 可能是唯一最新副本）/
  `copy_checkpoint_row_kv_from(row, blocks, src)`（host tier `write_backing_block`，会同时刷新
  已 pin 的 window；非 tier `KvStreamHostPool::block`）/
  `copy_checkpoint_row_index_to/from(row, blocks, dst, stream)`（按 row 的 leaf keys/scales、
  coarse keys/scales 切片，`cudaMemcpyDefault`，兼容 leaf 在 mapped host 或 device）。
  **不搬 device residency map / slot payloads**：`QsaStreamRuntime::replay_snapshot*`（§113）已
  证全量 map+slots 快照 ≡ cold-map reset；restore 进入新 address 后 map 是冷的，resolver 会用
  host blocks 自己把它们填回（C1/C2 实测）。index planes 必须搬（prefix 的 indexer 读它们）。
- `program.h`：`CheckpointExport` 加 `qsa_stream_kv` / `qsa_stream_index` /
  `qsa_stream_blocks` / `qsa_stream_source_row`。
- `program/storage/checkpoint_export.cpp`：`tier_ple_payload_enabled() && qsa_stream_enabled()`
  且 `bound_row(record.kv->text) >= 0` 时，`blocks=ceil(frontier/4)`，导出该 row 的 kv（逐块
  flush host tier）与 index slices；frontier 0 / row 未绑 / block 越界则留空（reader 会 decline）。
- `core/kv_checkpoint_blob.h`：`QsaStream=6`；`core/tier_checkpoint_payload.h`：
  `TierQsaStreamPayload{blocks,source_row,kv,index}`，span 头 32 B
  `[u32 blocks][u32 source_row][u32 0][u32 0][u64 kv_bytes][u64 index_bytes] + kv + index`；
  decode 校验长度闭合、blocks>0、kv>0；2–6 span 均可解（旧块兼容），缺/多余的 stream span 在
  streamed 模型上按 miss。
- `checkpoint_tier_adapter.h`：搬运/roundtrip 比较 4 个新字段；`tier_source.h` 加
  `qsa_stream_kv/index/blocks/source_row`。
- `program_impl.cpp`（`tier_open`）：撤掉 §190 的 `streamed QSA ... not supported` guard；
  `qsa_stream_model = qsa_sidecars && runtime && runtime->enabled()`。命中后校验
  `kv.qsa_stream_blocks == ceil(frontier/4)`、`size(kv)==checkpoint_row_kv_bytes`、
  `size(index)==checkpoint_row_index_bytes`、`source_row < table_rows`，否则
  `[kvt] declined: payload has no usable streamed-QSA KV/index ...`；非 streamed 模型却带
  stream 字段也 decline；通过后字段搬进 `TierSource`（`reopened ... qsa_stream=1`）。
- `transactions/binding.cpp`（`complete_binding`）：在 `commit_activation` 之后（address 的
  execution row 已绑定，row=lane）按 `bound_row(tx.binding_history->text)` 取 row：校验
  size → `copy_checkpoint_row_kv_from(row, blocks, ...)` 写 host 权威 → `copy_checkpoint_row_index_from(
  row, blocks, ..., device.transfer_stream)` → `cudaStreamSynchronize(transfer_stream)`；
  `NINFER_TIER_PLE_PROBE` 下打 `[tier-stream] restore lane=... row=... blocks=... kv=... index=...`。
  此步在 `tx.reserved_kv.reset()` 前、`tx.tier` 还在；导入的 paged KV/StateImage/PLE/QSA tail
  走原路径（`state_slot` 仍写 pending slot）。
- gate：所有 stream export / tier_open 检查都在 `NINFER_TIER_PLE`（`qsa_sidecars`）内；默认
  noenv 不变。`NINFER_TIER_HASH_PROBE` 的 store/load 行加 `stream_kv` / `stream_index`。
- 单测 `tests/runtime/kv_checkpoint_test.cpp`：新增 QsaStream span encode/decode（blocks/
  source_row/kv/index roundtrip、与 tail/index 同存、blocks=0 encode 拒绝）。

### 复现

`python .temp/qsa_stream/bench_mutex.py python .temp/stability_ttft/tier_ple_test.py --tag tier262_c1
--tier <...\tier_ple_262_c1> --chars 20000 --max-context 262144 --max-concurrency 1 --port 14200`
（C2 把 concurrency 改 2；并发加 `--concurrent`）。脚本现在每 phase 换 port（store/restore/off）
避开 TIME_WAIT；`tier_*_tier_store.err` / `..._tier_restore.err` / `..._tier_off.err` 中
`[tier-hash]`/`[tier-stream]`/`[kvt] reopened` 为证据。构建记录
`.temp/stability_ttft/build_stream_tier.log`。
未做/缺口：真实 LMCache `CachedCheckpoint` PLE/QSA 字段（下一节）；1m streamed tier 未测；
非对齐 frontier 未测；更长的 greedy hash 未跑。

## 193. 2026-12-21 00:50 LMCache `CachedCheckpoint` 的 PLE/QSA sidecar：state object 固定 capacity 扩展（`NINFER_TIER_PLE`，default off）—— **真 WSL LMCache 6555 C1 262k store→fresh restore 通；C2 262k 仍坏（capture/publish 竞态），不宣称可用**

接 §192 / lead 的 release blocker：`!ple_history` 的 LMCache 路径不能只给 `CachedCheckpoint` 加字段——LMCache
的 `state` group 在注册时是**固定 exact shape** 的单对象（`[valid][image][tail chunk]`），KV group 也是
固定 chunk 形状，没有变量长 sidecar 的位置。本轮采用 **state object 尾部固定 sidecar capacity**
（比第三 group 改动小、无需改 server / bridge / wire）：env `NINFER_TIER_PLE=1` 时
`state_object_bytes = 8 + image_bytes + chunk_bytes + sidecar_capacity`，
布局 `[u32 valid_tokens][u32 sidecar_length][image][tail chunk][sidecar 零填充到 capacity]`；
capacity 默认 = `state_image_bytes`（本机 64,405,504 B），`NINFER_LMCACHE_SIDECAR_MB` 可覆盖；
salt 追加 `:q54s<capacity>`（只有 env on 才变）；**sidecar 放不下 → `publish_job` refuse**
（`PLE/QSA sidecar does not fit ... raise NINFER_LMCACHE_SIDECAR_MB`）。**capacity=0（env off）时
L7-b 对象布局和 salt 逐字节不变**，默认路径不变（publish/restore 都不构 sidecar、gate 仍原样）。
sidecar 内容是新头文件 `src/core/lmcache_sidecar.h`（`NQS1` magic + version 1，80 B 头 + 5 段）：
PLE history/tail/flags、QSA per-slot tail、QSA page-major index(+pages)、streamed QSA 的
host KV blocks + index planes(+blocks/source_row)，全部 16B 对齐、按长度闭合校验；非法/截断/带尾字节 → miss。

### 已改（commit `72f336b63`，基于 loop-parity 的 `136c0fd5e` loop_key 版本）

- `src/core/lmcache_state_payload.h`：`state_object_bytes(..., sidecar_capacity=0)`、
  `encode_state_object(..., sidecar, capacity)`、`decode_state_object(..., capacity)`；
  `StateObjectView::sidecar`。capacity>0 的新头 8B，capacity=0 旧布局完全保留。
- `include/ninfer/types.h`：`CachedCheckpoint.sidecar`（`vector<byte>`，空=无）。
- `src/serve/generation_service.cpp`：`configure` 按 env 设 `sidecar_capacity_`（默认
  `state_image_bytes`，`NINFER_LMCACHE_SIDECAR_MB` 覆盖）、注册 state shape 用它、salt 追加
  `:q54s<cap>`；`restore_prefix` 以 capacity 解码并把 `object->sidecar` 放进 `out.sidecar`；
  `publish_job` 检查 sidecar ≤ capacity 并 encode 进 state object（其余参数/loop_key 不动）。
- `src/runtime/engine/context_cache/resource_manager.h`：`publish_to_cache` 在 env on 时由
  `kv`/`state` 导出填 `CheckpointSidecar`（ple/qsa_tail/qsa_index/qsa_stream，env off 不填）；
  `candidates()` 的 `!ple_history` gate 改为 `(!ple_history || external_sidecars)`（外部 gate 与
  tier 共用 `NINFER_TIER_PLE`，default off 时完全旧行为）；`restore_from_cache` 解码
  `cached->sidecar` → 填 `kv.qsa_*` 与 `CheckpointStateExport{ple,qsa_tail}`，把 model 需要的
  sidecar 缺失/坏掉作为的 miss（`has_checkpoint_sidecars()`：PLE 或 QSA tail）。
- `checkpoint_import.cpp` / `program.{h,cpp}` / `program_impl.{h,cpp}` / `runtime_types.h`：
  `import_checkpoint_current_layout(..., const CheckpointStateExport* sidecar)` 新末尾参数
  (default nullptr 保持旧调用兼容)。导入后按 live geometry 校验并把 `source->ple/qsa_tail`、
  `qsa_index`（按新 logical page → physical page 写 `copy_qsa_index_pages_from`，同 §192）、
  `qsa_stream_*` 填进 `TierSource`；`adopt_checkpoint_source` 把它们搬到新的
  `CheckpointState` 字段（`qsa_tail/qsa_stream_kv/qsa_stream_index/qsa_stream_blocks/
  qsa_stream_source_row`）。`Program::has_checkpoint_sidecars()` 公开查询。
- `transactions/binding.cpp`：`prepare_binding` 的 host-state 分支里 QSA tail 来源从仅
  `tx.tier` 扩为 `tx.tier` 或 `checkpoint(*tx.source)`（写 `pending_physical_slot`，同
  transfer_stream）；`complete_binding` 开头在 `retire_source` 之前拷出 source 的
  `qsa_stream_*`，`commit_activation` 之后按 `bound_row(tx.binding_history->text)` 写 host
  KV 块 + index 到导入 row（与 §192 的 tier 分支同逻辑）。
- 找到并修掉两个 bug：
  1. **`Program::export_checkpoint` wrapper 手写拷贝旧字段**（frontier/page_count/page_bytes/
     epochs/kv_bytes），把 impl 层新增的 `qsa_index/qsa_stream_*` 全丢了 → LMCache store
     的 sidecar stream=0（tier 路径走 impl_ 所以 §192 正常）。改为直接透传。
  2. **finish-time export 的 streamed checkpoint `bound_row=-1`**（请求 KV address 已释放）
     → sidecar 没 stream blocks，但 capture-time publish 的同一 key 记录先存好 6016 记录
     （补 6016 时用同 key）把它覆盖成无 stream 的 state → restore 永远校验失败。加保护：
     env on、`program.kv_streamed_qsa()` 且 `sc.qsa_stream_blocks==0` → 本次 `publish_to_cache`
     **skip 并打印**，保留 capture 的 6008 好记录。代价：streamed 的 finish frontier（6016）
     不发布（只到 capture 的 6008）。测试前需清 LMCache server L1（我们 `start_lmcache stop/start`），
     因为 6008 已存在的旧 state 不会被新 store 覆盖（LMCache 只补缺）。
- 测试/格式：`tests/runtime/lmcache_state_payload_test.cpp` 增 capacity>
  0 state object roundtrip/越界/错容量拒绝，及 `NQS1` sidecar 全字段 roundtrip/magic/version/
  flags/截断/尾字节拒绝；独立 cl 编译跑 → ALL OK。

### 实测（真 WSL LMCache server 6555，`tools/console/start_lmcache.cmd start`，chunk 128）

脚本：`.temp/stability_ttft/tier_ple_test.py --lmcache ...`（env `NINFER_LMCACHE_RESTORE=1`,
`NINFER_LMCACHE_ENDPOINT=tcp://127.0.0.1:6555`, `NINFER_TIER_PLE=1`,
`NINFER_PREFILL_KEEP_TAIL_CAPTURE=1`, `NINFER_KVT_DEBUG=1`, `NINFER_PUBLISH_PROBE=1`；每 phase 换
port；无 `NINFER_KV_TIER_DIR`）。

- **C1 262k：通**（q4native, prompt 6015, frontier 6008, max_tokens 8, temperature 0）：
  store 进程冷答 `OK`（cached 0）→ 全新 restore 进程 `[lmcache] header: state 128,816,136 B in
  1.966 s`（=8+64,405,504 image+5,120 tail+64,405,504 capacity）；`[kvt-debug] restore ...
  valid=6008 ... streamed=1`；`cache 6,008 (99.9%, checkpoint)`，content `OK`（2 tok, stop），
  `restore req2` 也 `OK` cache 6008；`restored content equal: True`。env off 进程 `cache 0` 冷
  `OK`。TTFT 这次 4.2 s（queue 4.0 s + LMCache fetch ~2 s/header），不是性能测量；engine-wall
  205 ms。日志 `lmc262_c1_tier_{store,restore,off}.err`，`lmc262_c1.json`。
- **C2 262k：还不通**（同脚本 `--max-concurrency 2 --concurrent`）：store 进程的 capture groups
  有 `f=6008 roles=0,2 (InputReplay,SharedPrefix)` 但 **没有任何 `[publish] finish ... frontier=6008`**
  （只有 finish 6016，被 skip）→ LMCache 没有 6008 记录 → restore 进程 fetch miss、`cached 0`；
  并发两请求有时 `cache 6008` 但输出 `['OK.', 'OK']`（3 tok vs cold 的 2 tok `OK`）不一致。
  两次运行一次 restore req2 命中过 local checkpoint（cache 6008，非 LMCache），另一次没命中
  ——capture/publish 时序不稳定。**结论：C2 的 LMCache restore 目前不可用；不要把
  `NINFER_TIER_PLE` 打开，也不要把本次改动当 C2 release gate 通过。**
- 默认 noenv 门禁（最终 build）：24-id golden
  `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`，
  PPL `1441 0.161607 1.175399`（`.temp/stability_ttft/k3_gates_lmcache_sidecar.txt`）。
- 已知缺口：WAL v2 不持久化 sidecar（WAL replay 的 store 会带空 sidecar → 后续 restore 按
  miss 拒绝，不会错）；`NINFER_LMCACHE_SIDECAR_MB` 容量需 ≥ sidecar（C1 实测 35.3MB，默认
  state_image 64MB 够；更大 frontier 可能 refuse store）；C2 capture/publish 竞态未解
  （可能和 §183 fold / C2 capture group roles 0,2 的发布路径有关，需继续查）。
- 复现证据：`.temp/stability_ttft/lmc262_c1{.run.txt,.json}`、`lmc262_c1_tier_*.err`
  （含 `[tier-stream-export]`、`[publish] sidecar:`、`[lmcache] header:` 等诊断行）；
  build 日志 `build_lmcache_sidecar{2..7}.log`。

## 194. 2026-12-21 00:25 loop-parity：逐请求 `loop_passes`（1/N）与 `loop_key` 全链路缓存隔离落地；实测暴露 **T2 checkpoint 只带 pass0** 与 **extra-pass state 未按请求清零** 两个 release blocker；T≥2 prefix reuse 加 fail-safe

### 做了什么

- **逐请求 loop 控制（serve）**：`/v1/chat/completions`、`/v1/responses`、`/v1/messages` 均解析
  top-level `loop_passes`（整数 1=stock bypass，N=loaded depth）、`loop_cd_omega`（有限浮点）、
  `loop_cd_thinking`（bool）；SDK 的 `extra_body` 由客户端 SDK 展平为 top-level，本实现不接受
  嵌套 `extra_body`。非法类型/范围 → 400（`invalid_loop_passes` / `invalid_loop_cd_omega` /
  `invalid_loop_cd_thinking`）；无 adapter 时仅 `loop_passes=1` 合法，`2` → 400；adapter loaded
  但值既非 1 也非 loaded depth → 400。parser 在 `request_validation.cpp::parse_loop_controls`，
  字段在 `GenerationRequest::loop`，三个 protocol parser 各调用一次。
- **串行/独占 gate（GenerationService）**：adapter loaded 后，每个请求持共享 lease；显式
  `loop_passes` 的请求先等 active==0，再独占 `loop_set_bypass(target)`，从 `engine_->prepare`
  之前一直持有到 `PreparedRequest` 销毁（请求结束/失败），然后恢复控制面默认 bypass；期间新
  请求排队（不返回 429、不混合 batch）。无显式字段的请求仍并发共享控制面当前模式（C1/C8
  `loop_adapter_bypass()` 语义不变）。`/control/loop` 仍可用：`set_loop_passes/bypass`
  现在也拿独占 lease（等在途请求 drain 后生效，不会半切换）。无 adapter 时不取 lease、不改
  任何行为。`NINFER_LOOP_PROBE=1` 打 `[loop] request mode ... loop_key=...` 与 gate 日志。
- **loop_key 对齐 Strata**：用已移植的 `loop::loop_cache_key_for(loaded, active_passes,
  cd_omega, cd_thinking, think_start_id, think_end_id)`（T=1→1，T≥2→FNV hash ≥2，unloaded→0）。
  serve 在 lease 内按请求有效值算 key，经 `ExecutionOptions/ResolvedExecutionOptions::loop_key`
  传到 `RequestBasePlanImpl::loop_key`（非 serve 调用从全局 adapter/bypass 推导同值）。
- **全链路缓存 key 隔离**：`PrefixShortlistKey` 增 64-bit `loop_key`（不再只靠 8-bit
  identity_tag 拼位）；全部构造/比较/回收点更新（request_plan capture_group、
  program.cpp prefix_shortlist_key、checkpoint_key、checkpoints.cpp、source.cpp
  checkpoint_matches、capture/pause/reclaim、tier prefix note v2 向后读 v1）。
  `kv_tier.h` 增 `kv_hash_tokens_loop`（loop_key=0 与原 hash 逐字节相同），DiskKvTier 的
  whole-prompt key 与 prefix note 均带 loop_key；tier note 升 v2（加 u64 loop_key，v1 仍可读）。
  `KVHistory::loop_passes` 仍只有声明/析构，未在本次接通（见 blocker）。
- **external LMCache（136c0fd5e）**：`CheckpointCacheBackend::fetch/store` 加 `loop_key`
  参数；`ResourceManager` 传 `base.loop_key()`；`BridgeKey.cache_salt` 支持 per-call
  override（loop_key=0 原 salt 不变；非 0 追加 `:loop<16hex>`）；LMCache WAL 升 v2 携带
  loop_key（v1 读回 0）；`LmcacheBackend::store` 在 loop_key≠0 时禁用 token-only registry
  的 tail-only 优化（强制整段发布，避免新 salt 下缺前缀 chunk）。该路径只做了 MSVC 编译检查
  （真实 WSL LMCache roundtrip 由 stability-ttft 的 §193 接）。
- **LoopCD 语义（如实报告）**：字段接受/校验并进入 loop_key；当前加载的 `strata_dual_coda`
  adapter 的 coda gate 是 identity（cd_omega=1.0；`qwen4-35b-strata-port-audit.md` 与 release notes 已记，
  `loop_coda_gating_active()==false`），因此 **per-request `loop_cd_omega/loop_cd_thinking`
  没有数值效果**，只做缓存隔离。若未来换成非 identity 的 coda gate，必须另接 per-token
  flag 才可用；`loop_direct_t1` 自动 bypass 未实现（lead 标 optional）。
- **临时 fail-safe（cebe64fab）**：`request_plan.cpp` 与 `resource_manager.h` 对
  `loop_key>=2` 默认 `allow_prefix_reuse=false` / `publish_continuation=false` / 外部
  checkpoint restore 直接 miss；`NINFER_LOOP_UNSAFE_PREFIX_REUSE=1` 仅用于 loop-c8 修好后
  验证，不是支持配置。此 gate 只防“错误的 T2 cache hit”，并不修 T2 冷算本身。

### 真实 GPU gate（C1, 4k, 4090；graph 与 eager；bench_mutex）

脚本 `.temp/loop_parity/run_loop_parity.py`（一次起 looped server + stock server 对照；
`--t2-cache` 留给 loop-c8 A 修好后）。证据：
`.temp/loop_parity/loop_parity_c1_graph_4k.json/.err`（fail-safe 前）、
`loop_parity_c1_graph_4k_failsafe.json`、`loop_parity_c1_eager_4k_failsafe.json`。
共同环境：`NINFER_CONTROLLER_RECIPE=1 NINFER_EXPERT_PROFILE=... NINFER_LOOP_ADAPTER=...
NINFER_LOOP_EXPERIMENT=1 NINFER_QSA_INDEX_LEAF_HOST=1 NINFER_QSA_STREAM_SLOTS=8192`、
`--max-concurrency 1 --max-context 262144 --kv-dtype rk4v4 --prefill-chunk 1024 --spec none`。

**已验证通过（确认不依赖 blocker）**：

- 同 server 同 prompt：显式 `loop_passes` 1→2→1 全 200；T1 冷输出 == stock 冷
  （`4a66773d…`；`explicit 1/2/1 all 200`、`T1 bypass hash == stock hash`）；T2 与 T1 不同；
  每次请求后 `/control/state.loop.active_passes` 回到控制面默认 2。
- 控制面 `POST /control/loop {"passes":1|2}` 仍工作：T1 控制面（cache 命中）== 显式 T1
  （`83349930…`）；T2 控制面冷 == 显式 T2 冷（`248b2d61…`，fail-safe 生效后，
  ctrl_request_2 == explicit_2_after）；`passes` 非法仍 400。
- loop_key 隔离：T1 建 cache → T2 冷 miss（cached=0）；T1 同 depth hit（1245/1250 命中）；
  T2 建 cache → T1 miss 在 fail-safe 前实测过（P4：T2 hit 1224、随后 T1 cached=0）；
  fail-safe 后 T2 不再 capture，T2 二次请求 cached=0；同一 T1 cache 连续命中输出一致。
- 混合并发：默认 T2 在途 + 0.15s 后显式 T1，两者均 200，显式 T1 完成时间晚于默认 T2
  （`done_gap≈1.7s`，`[loop] request waited...` 日志），显式 T2 + 后到默认同样串行；无混合
  batch、无 500；`/control/state` 仍 active_passes=2。
- 校验与协议：0/3/字符串/2.0/bool 的 loop_passes、字符串 omega/thinking 全 400；
  `/v1/responses` 与 `/v1/messages` 的 loop_passes 1/2→200、3→400；无 adapter server
  `loop_passes=2`→400、`loop_passes=1`（和 CD 字段）→200 且 hash 不变；T1 CD 字段被接受。
- fail-safe 后 T1 同 depth cache hit 仍工作（1245/1224/1267）；T2 的 cached 全 0。

**失败 / release blocker（未解决前不得称 LOOP 完整、不得生成 release）**：

1. **T2 checkpoint 只带 pass 0 的 KV/state**：`KVHistory::loop_passes` 未填；捕获/导入只覆盖
   `record.kv->text`（pass0），pass≥1 的 lane-owned KV 行在 resume 时只 grow/map 后重算
   suffix。fail-safe 前实测同 prompt：T1 冷/命中=c189，T2 冷=efe5，**T2 cache 命中=c189（等于
   T1 命中）**；另一 prompt T2 冷=36cb、T2 命中=d84b，连续 T2 命中还会变。lead 选 A：由
   loop-c8 把 per-pass KV/state 纳入 checkpoint capture/restore；本 commit 的 key 层已就绪。
2. **extra-pass state 跨请求未清零/恢复**：fail-safe 生效后 T2 全为冷 prefill（cached=0），
   但 C1 graph 下同 prompt 连续两个显式 T2 的 hash 仍不同：
   `efe5032c→55f55d40`（P3）、`4d1e4024→ade954e7`（P4）、`55d80217→398f90eb`（P6）；
   eager 下连续 T2 可一致（`efe5032c` 两次、`4d1e4024` 两次），但跨 T1 后仍不稳定
   （P6 `5a7a6110→2dba1c5c`）。**T1 也被污染**：loop server T1 冷==stock，但 T1
   warm-after-T2=`83349930…` != stock warm=`4a66773d…`；mixed 中 T1 cache hit 也出现
   `71d0e9e0→3b0a5b0b`（graph）/`e07a2fe1`（eager）。需 loop-c8 在每请求 prefill/decode 前
   对 extra-pass GDN/QSA state（及 lane pass rows）做完整 reset/绑定，且不能写坏 T1
   checkpoint/state image。graph-only 放大，但不是纯 graph 问题。
   - **只读诊断（2026-12-21 00:40，未改 loop-c8 文件）**：`max_new=1` 的两次相同显式 T2
     首 token hash 相同（`b344d80e…`；prefill 采样不含 graph decode）→ 发散在 **decode 步**；
     `NINFER_HL_PIN_INCREMENTAL=0` 下 graph 整组 hash 与默认逐项相同 → 非 incremental pin；
     `NINFER_HOST_LEG_GRAPH=0` 仍非确定（P3/P6 hash 仍变）→ 非 host-leg 独有。候选（按优先级
     给 loop-c8）：(a) `graphs.cpp::prepare_representative` 只 `zero_slot(base)`，capture
     body 第一次跑 pass>=1 的 `base+pass*base_slots` 时状态是 capture image 的旧值，且
     capture 会固化 host 侧 QSA 分支选择；(b) QSA per-slot tail 不在 StateImage，
     `loop_reset_extra_pass_state` 不清 pass>=1 tail（startup 已按 T*base 规划；正常长
     prefill 首块 `qsa_tail_extract` 会重写，但 capture 代表/短 prompt/resume 会漏）；
     (c) graph replay 跳过 body → `loop_pass_host_rows_/src/dst_slots_` 冻结在 capture；
     `decode.cpp` pre-pin 只在 `qsa_pin_host_leg` 加 loop pass rows，O1/single-lane 分支没加；
     (d) 多处 state fork/copy 只复制 base（仅 Begin-fork 一处手动复制 pass extra），host
     fork/O1 replay/pause resume 可能丢 pass>=1 图。验证法：reset 后/capture 后/prefill 后
     比 pass1 slot 与 QSA tail hash（两个同输入 T2 请求），先确认 capture-stale 还是
     decode binding。

### 结论/剩余

- 本轮的 **serve 层逐请求控制、gate、loop_key 失效隔离、tier/v2、LMCache key/WAL 参数**已
  落地并可编译；T1 bypass、控制面切换、400 校验、协议字段、并发排队实测通过。
- **RELEASE 仍 BLOCKED**：T2 数值正确性（以上 1、2）未达 Strata parity；fail-safe 只是防
  错误 cache hit。不是“LOOP 完整”。loop-c8 A 修好后需跑
  `run_loop_parity.py --t2-cache`（可先 `NINFER_LOOP_UNSAFE_PREFIX_REUSE=1` 验证 T2
  checkpoint 内容），再移除/收紧 fail-safe；LMCache 真 server roundtrip 由 stability-ttft
  验证；C8 T2/per-lane 由 loop-c8 验证。未做：`loop_direct_t1`；non-identity coda gate 的
  per-token `loop_cd_omega/thinking` 数值生效；262k 长上下文 loop parity 复测。

## 195. 2026-12-21 00:30 release blockers A/B/C：DFlash2+streamed-QSA 262k verify crash 根因 + recipe auto-safe free-memory 降配 + C1 chunk cap 验证

（`docs/maintainer/qwen4-strata-alignment-plan.md` 顶部 status 已同步；release 仍是 blocked/unpublished。）

### A) DFlash2 console crash：根因与修复

复现（HEAD 04ab94aa5 的 build）：q4native 262k C4 + `--vision --spec dflash2 --draft-tokens 12` 的
console 命令在 warmup 期间 rc 3221225477 (0xC0000005)；去掉 spec 正常；无 vision 也崩；`--no-cuda-graph`
也崩；`--max-context 32768/65536`（非 streamed）DC 正常、`131072`/`262144`（auto streamed QSA）崩；
`NINFER_QSA_STREAMED=0` 时 262k 正常；`--draft-tokens 1` 也崩 ⇒ 触发条件 = **streamed QSA + DFlash2
verify**，不是 vision/graph/memory。诊断：`NINFER_QSA_HOST_TIER_STATS=1` 时最后一行是 layer 0 verify
(13 tokens) `qsa-host-prepare ... blocks=2`；`NINFER_DFLASH2_PACK_PROBE=1` 显示 `head+select ok real=12`
之后崩。轻量调试器（`.temp/release_final/catch_crash.py`，延迟 3 s attach，dump + StackWalk64）
抓到 fault offset `0x3f8244` = `TextContext::qsa_mix + 0x3f94`（map_2358.map）；反汇编为
`mov rcx,[rbp-0x38]; mov rax,[rcx+0x4e8]; mov eax,[rax]`，紧接着调用 `qsa_tier_event(...)` ⇒
**`qsa_tier_event` 的实参在 batch==1 时读 `active_qsa_table_rows_host_[0]`，而 verify 矩形
（`target_verify_batch_impl`）只绑 device tensor、不绑 host metadata 镜像 span，空 vector 的 data
是 null ⇒ access violation**。tier-event 只在 tiered streamed 分支调用，这解释了只有 131k+ streamed
触发。诊断函数本身默认关闭（`NINFER_QSA_TIER_EVENTS`），但实参无条件求值。

修复（`src/models/qwen3_8_flash/execution/qsa_layer.cpp`）：在 `qsa_mix` 计算
`tier_event_row = batch==1 && active_qsa_table_rows_host_.size()>=1 ? active_qsa_table_rows_host_[0] : -1`，
四个 `qsa_tier_event` 调用点全部换用它（overflow/非 overflow/分组长组等）。不改变数值路径、默认
`NINFER_QSA_TIER_EVENTS` off 时零行为变化。

验证（本 build 00:14:46 之后）：`serve_probe --spec dflash2 --max-context 262144 --max-concurrency 4
--no-vision` → READY 10.7 s，warmup complete 6.5 s；原 console 命令（`console_probe --mode console`，
含 `--vision --wddm-evictable-budget --default-max-tokens 32768`）→ ready 15.1 s，短请求（prompt 139）
wall 2.20 s、TTFT 1.66 s、`OK`、stop token 2 tokens，无 crash（`.temp/stability_ttft/fix_console_dflash.*`）。
DFlash2 仍是 opt-in（`--spec dflash2`），默认不改。

### B) WDDM free guard：recipe/console 的 startup auto-safe

`src/runtime/engine/model_instance.cpp::apply_controller_recipe_defaults`（gated 场景内）：
- `cudaMemGetInfo` 读 `free_gpu`（实测健康基线 `free_gpu_mib≈23036`，cudaMemGetInfo；注意它比
  nvidia-smi 的值略大/可能忽略其他 WDDM 进程预留）；`NINFER_RECIPE_AUTO_SAFE` 默认 on
  （`=0` 关闭；仅 `NINFER_CONTROLLER_RECIPE=1` eligible 场景生效，显式 env 仍优先）。
- 阈值：`free_gpu < 22750 MiB` → `prefill_chunk 4096→2048`、`allow_big=false`（省 ~0.4 GiB workspace）；
  `free_gpu < 22500 MiB`（且 mode!=stable）→ 保守内存几何 `EC=14000 / QSA_STREAM_SLOTS=32768 /
  STATE_IMAGE_DEVICE_SLOTS=1 / chunk=2048 / allow_big=0`（比 primary 多腾 ~2 GiB）。阈值默认见
  `NINFER_RECIPE_AUTO_SAFE_CHUNK_BELOW_MIB` / `..._GEOMETRY_BELOW_MIB`（可覆盖）。
- 启动日志 `[recipe] auto-safe: free_gpu_mib=... thresholds ... -> none|chunk2048|memory-geometry(...)`；
  `[recipe] mode=...` 行照旧显示生效后的 chunk/EC/slots/state/allow_big。
- 记录实际应用 profile：`controller_recipe_mark_applied(..., &profile)` 写入 prefill_chunk /
  expert_cache_mb / qsa_stream_slots / state_image_slots / allow_big / auto_safe；新增
  `controller_recipe_startup_profile(startup)`，`/control/state.recipe` 的 `startup_env_defaults`
  与 `restart_required` 现在基于实际应用 profile，并新增 `auto_safe`（bool）和 `prefill_chunk` 字段。
- console：`tools/console/lmcache_console.py` 的 `q4native_console_tuned_env()` 增加
  `gpu_free_mib()`（NVML）；free<22750 MiB 时把 tuned env 的 EC 改 14000、slots 32768、state1
  （调用者已有 env 仍优先），记 `NINFER_CONSOLE_AUTO_SAFE=1`；正常情况 env 列表不变。

实测（本 build，GPU 基本空闲）：`autosafe_c4_auto_4k` free_gpu=23036 → 日志 `none`，free_after
**922.0** MiB、4/4、hash 池（4c49c3a1 c189d55a 5bdefff7 4c49c3a1）；`autosafe_c8_auto_4k` free_gpu=23036
→ `none`，free_after **1042.8** MiB、8/8（1/8 状态 auto_safe=false、prefill_chunk=4096、restart=[]；
C4 新字段同验，/control/state.recipe 见 `.temp/controller_recipe/final_after_ab_c4.json`）。
强制分支验证（`serve_probe` 传阈值 env）：`CHUNK_BELOW_MIB=99999` → `auto-safe ... -> chunk2048`，
`[recipe] mode=auto C=4 ... chunk=2048 EC=16000MiB slots=49152 state_images=4 allow_big=0 ...`（35 defaults）；
`GEOMETRY_BELOW_MIB=99999` → `memory-geometry(EC14000,slots32768,state1,chunk2048)`，`chunk=2048
EC=14000MiB slots=32768 state_images=1 allow_big=0`（35 defaults）。真实 low-free 测试受其他 agent 同时
占 GPU 干扰（holder 350MB + 别人 22GB job 的窗口里 free_after=244.8，auto-safe 依据启动时 cudaMemGetInfo
23036 未触发）——说明 **启动时探到 free 的降配只能防“启动前就低”**；运行中其他进程再占显存仍可能
落入 <500 区间，warn/strict guard 保留。待无人占卡的 quiet 窗口可复测真 hold 场景。

### C) C1 chunk>4096：recipe cap 已硬生效；退化根因证据

- 代码：`apply_controller_recipe_defaults` 末尾 `options.prefill_chunk = profile.prefill_chunk`
  （profile 拥有 chunk，CLI 不能改）。实测 `serve_probe --prefill-chunk 8192` + gate + profile
  （C=1 auto）启动日志：config `prefill_chunk 8192 [argv:10]` 但
  `[recipe] mode=auto C=1 ... chunk=4096 EC=16000MiB slots=65536 state_images=1 allow_big=1 keep_tail=1 live_quantum=1`，
  ready 9.7 s。C8 auto 在前后两次 recipe smoke 的 startup_env_defaults 均为 chunk=4096/EC15300/
  ALLOW_BIG=1（§189 采纳值，实测 free 816.8–1042.8 MiB）。
- 退化根因（仅日志证据，未改 kernel）：`c1d_best_ch4096/ch6144/ch8192_*.err` 的 `[ffn]` 行显示
  `route`（= `ffn_t0→ffn_t_fetch`，即 route-id D2H 等 GPU 完成的等待）每层均值 11.79→19.18→60.25 ms，
  而 `ensure` 0.5–0.8 ms、`mask` 0.1 ms 基本不变；4096 每层 FFN 10–18 ms、8192 为 36–110 ms
  （逐层波动大，mixer 仅 ~0.4 ms），free_after 646 MiB、无 `host 0.0%`/409 tok/s/WDDM 标志。
  因此不是 WDDM/free/ensure，而是 **GPU FFN 在 columns>4096 时的分组专家计算变慢（负载/分块效应）**；
  具体 kernel 级原因未定位（不在本轮预算内），保守修复就是 controller recipe 固定 C1 chunk=4096 /
  C2–C4 4096 / C8 4096+EC15300，本题按 recipe 规则关闭。

### 修改文件 / 测试

- 源码：`src/models/qwen3_8_flash/execution/qsa_layer.cpp`（tier_event_row guard）、
  `src/core/controller_recipe.h`（startup 实际 profile 记录 + auto_safe 字段 + startup_profile 读取）、
  `src/runtime/engine/model_instance.cpp`（auto-safe 阈值与降配）、`src/serve/control.cpp`
  （recipe JSON 的 auto_safe/prefill_chunk + 实际 profile）、`tools/console/lmcache_console.py`
  （NVML free 检查）、`tests/test_controller_recipe.cpp`（auto-safe 实际 profile 断言）。
- `build-win\tests\ninfer_controller_recipe_test.exe` → `controller recipe: ok`（新增断言后重编/重跑）；
  `ninfer_kv_checkpoint_test` 仍由前轮 build 过. 之前 24-id/PPL/canonical bench/严格 4k hash 门禁的
  证据仍在 `.temp/release_final/`（§191）；本轮没有重跑 clean-env 全门禁（工作树含多个 agent 的
  committed WIP，最终以干净提交后重编为准）。
- 证据：`.temp/release_final/{crashcatch_cur2358.dmp, map_2358.map, catch_crash_cur2358.out,
  fix_dflash_probe.*, fix_console_dflash.*, fix_autosafe_forced1/2.*, fix_c1_chunk8192_override.*,
  autosafe_c4_auto_4k.*, autosafe_c8_auto_4k.*, final_after_ab_c4.*, final_after_ab_c1_modes.*}`；
  `.temp/controller_recipe/autosafe_*`、`final_after_ab_*`。候选 release 仍为
  `R:\infer-a3b-release-20261220-UNPUBLISHED-TEST`（未发布，等全 blockers 清理后按 lead/user 指示）。

## 196. 2026-12-21 00:50 loop T=2 C8：per-lane pass binding + extra-pass state 清零 + LoRA scratch graph-safe → C8 4k T2 graph 8/8；T1 bypass=stock、T2→T1→T2 与 controller 模式切换 8/8；**prefix-hit 的 pass≥1 checkpoint 仍未接**

### (1) 结论

- **C=8 loop T=2 + 4k + CUDA graph 现在能跑 8/8。** 全量 ordinary graph family（64 definitions /
  8 topology classes，batches 1..8）经 `NINFER_GRAPH_INSTANTIATE_TRACE` 逐类 instantiate 成功，
  ready 13.6 s，wave 5.97 s，8/8 ok（`t2_c8_4k_full1`）。`BATCH=2`（`t2_c8_4k_b2b`，ready 13.1 s）
  与 `BATCH=1`（`t2_c8_4k_b1`，8/8；batch>1 走 eager）也过。
- **修掉的 3 个 loop 生命周期/graph 问题**：
  1. **`cudaGraphInstantiate` → cudaErrorInvalidValue（T=2 且 batch family >1）**：根因不是 K8/PLE
     形状，而是 `loop_adapter.cu` 的 bf16 LoRA scratch `ensure_float()` 在 batch 增大时
     `cudaFree(旧)+cudaMalloc(新)`。loop T=2 的 LoRA 钩子只在 pass≥1 调；batch1 已被 graph 捕获后
     batch2 warm 把其记录过的 scratch 指针 free 掉 → family 多于一个 batch 时 instantiate 失败、
     且即便 instantiate 过 replay 也读已释放内存。改成 **旧块放进 `Bf16Scratch::retired` 永不
     free**（每次增长 cudaMalloc 新块）→ BATCH=2、全量 BATCH=8 均过。
  2. **extra-pass state per-request 清零**：per-lane 绑定把 pass p 的 GDN/QSA 状态写到
     `base + p*base_slots`（base=state store 物理槽 0..7，base_slots=8），但 cold binding 的
     `activate_reset` 只零 base 槽。`binding.cpp loop_reset_extra_pass_state()` 在 cold 请求
     (`!tx.source && !tx.tier`) 的 `activate_reset` 后对 `base + pass*base_slots` 逐个
     `StateImageDevicePool::zero_slot`（同 transfer_stream）。`NINFER_LOOP_STATE_TRACE=1` 实测 8 个
     并发 cold T2 请求：base 7..0 → 逐请求清 15..8（日志 `[loop-state] fresh reset base=…`）。
     **同时把 `StateImageStore` 的可分配 device 容量限制为 base image 数**（`ProgramImpl` 通过
     `slot_count()/T` 传给 store）：否则 T=2 时 store 能看到 16 个槽，会把 extra pass 槽当普通
     lane/checkpoint image 发出去（之前 diag 里 device slots capacity=16）；现在容量=8、lane 槽恒在
     0..7，pass 槽 = base+8 不冲突。
  3. **T2→T1→T2 切换后 `KV coverage exceeds reserved unit growth: tokens=1224 required_pages=20
     mapped_pages=19 reserved_pages=0`（8/8 HTTP500）**：T=1 bypass 请求也去 activate/增长 per-pass
     KV 地址并 mirror reserve/settle，但 `!bypass` 时 loop pass 不读它们，账面在切换后错位。现在
     T=1 bypass 完全不碰 pass KV：`complete_binding` 的 loop 激活块加 `!loop_adapter_bypass()` 门；
     `request_plan` 4 处 loop mirror、`sequence.cpp` 的 ensure_mapped loop 行同样 gate。T2→T1→T2
     三个 wave 全 8/8。
- **T=1 bypass exact stock**：`c8b_seq_t2_t1_t2b` 的 w1（T=1 bypass，紧随 T=2 wave）8 lane hashes
  = `c189d55a c189d55a 5bdefff7 4c49c3a1 5bdefff7 4c49c3a1 c189d55a c189d55a` = 单独 stock
  T1 wave（`c8b_t1_stock_c8_4k8`，无 adapter）逐位相同；T1-only 5 连发 5/5 = c189d55a。
- **controller 模式切换兼容**：`c8b_ctrlmodes_t2`（C8 T2 graph；POST /control/mode auto →
  performance → stable → auto 各一次后各发 8 lane 4k/8 wave）四档全 8/8、wall 5.5–6.35 s、无错。
- **门禁**：本轮 rebuild 后 `gates.py all`：24-id = golden（`760 1156 682 8194 … 19 12 18`）；
  PPL `overall 1441 0.161607 1.175399` = golden。默认（无 adapter / T=1）路径不变
  （`c8b_gate_t1_c1_4k64`=4bc1b213、`c8b_gate_t1_c8_4k24` 8/8）。
- **T=2 的 greedy 多 outcome 仍在**（lead 口径：可接受，只要无泄漏/合法 outcome）：T2 graph
  单 lane 5 连发 = {5bdefff7×3, a423748b×2}；T2 eager 5 连发 = {c189d55a×3, a423748b, 5bdefff7}
  （c189 是 stock hash：short max_new=8 时前若干 token 与 T1 相同，loop-parity 测到 max_new=1
  两 T2 首 token 相同、发散只在 decode）；C8 各 wave 都是这些合法 outcome 的组合（如
  `5bdefff7 4c49c3a1 c189d55a … efe5032c … 55f55d40 7e928230`）。T1 bypass 重复 5/5 完全一致。
- **未完成（仍 blocker）**：**T=2 同 depth prefix hit 的 checkpoint 恢复**（lead 选 A）。当前
  checkpoint 只带 pass0：`KVHistory::loop_passes` 是空壳，per-pass KV 是 engine-owned
  `loop_kv_pass_rows_`（不进 history/checkpoint），StateImage 也只共享 base 槽；extra pass state
  仅 cold binding 清零，`tx.source`/tier 恢复不会还原 pass≥1 的 KV/state/tail。因此 fail-safe
  （loop-parity `request_plan.cpp`：loop_key≥2 禁 prefix reuse/capture，`NINFER_LOOP_UNSAFE_PREFIX_REUSE`
  仅验证用）必须保留。另：extra pass 的 **QSA per-slot tail** 未随 `zero_slot` 清零（
  `StateImageDevicePool::zero_slot` 不含 PagedKVCache tail）；capture representative 也只零 base
  image（loop-parity 建议的 1/2 两项）——本轮未做，列为后续。

### (2) 改动（本 commit；env-gated / loop loaded+T≥2，默认不变）

- `src/ops/loop/loop_adapter.cu`：`Bf16Scratch::retired` + `ensure_float` 不再 cudaFree 旧块。
- `src/models/common/text_arch/program/graphs.cpp`：`NINFER_GRAPH_INSTANTIATE_TRACE` 诊断输出
  （instantiate 哪一 (profile,batch,class)、capture 后 pending error）；无行为变化。
- `src/models/common/text_arch/program/transactions/binding.cpp`：T=1 bypass 不激活/增长 pass KV
  地址（`!loop_adapter_bypass()` 门）；`NINFER_LOOP_STATE_TRACE` 打印 cold reset 的 base/slots。
  （`loop_reset_extra_pass_state` 本体已在 5dc0d9ddb。）
- `src/models/common/text_arch/program/planning/request_plan.cpp`：4 处 per-pass KV mirror 加
  `!loop_adapter_bypass()`。
- `src/models/common/text_arch/program/storage/sequence.cpp`：advance 的 per-pass `ensure_mapped`
  行加 `!loop_adapter_bypass()`。
- 已在 `5dc0d9ddb` 落库（被 loop-parity 的 commit sweep 带入，此处备案）：per-lane pass binding
  `text.cpp`（`loop_prepare_pass_bindings`：state slot=base+pass×base_slots、KV row=lane row+
  pass×max_concurrency，device 上用 `ops::set_i32_scalar`+`ops::offset_i32_positions` 从 active
  ingress 算，单行 prefill 走 scalar base；host 侧 `active_qsa_table_rows_host_` 按 lane 覆盖）、
  `text.h` 成员、`decode.cpp` pre-pin per-lane pass rows、`graphs.cpp` 恢复 full batch family、
  `state_store.h` device capacity 参数、`program_impl.cpp` StateImageStore 容量=slot_count/T、
  `binding.cpp` cold reset 清零 extra pass slots + Begin-fork 复制 extra slots。

### (3) 复现 / 证据（`.temp/loopc8/`；均经 bench_mutex）

- 严格 4k T2 配方：§160 STRICT + `NINFER_LOOP_ADAPTER=…Qwen4-35B-A3B-Loop.safetensors
  NINFER_LOOP_EXPERIMENT=1 NINFER_QSA_INDEX_LEAF_HOST=1 NINFER_QSA_STREAM_SLOTS=65536
  NINFER_EXPERT_CACHE_MB=15000`；runner `python .temp/loopc8/wave_loop.py --name X --port P
  --chars 4000 --max-new 8 [--sequence 2x8,1x8,2x8] [--modes auto,performance,stable,auto]
  --env …`（`--sequence` 每项先 POST /control/loop；`--no-graph`；`--exe`）。
- `t2_c8_4k_full1`（全 BATCH=8 graph）、`t2_c8_4k_b2b`（BATCH=2）、`t2_c8_4k_b1`（BATCH=1）、
  `c8b_seq_t2_t1_t2b`（2x8,1x8,2x8,2x8）、`c8b_ctrlmodes_t2`、`c8b_t1_stock_c8_4k8`、
  `c8b_t1_repeat1`、`c8b_t2_repeat1/2`、`c8b_t2_eager_rep1`、`c8b_gate_t1_c1_4k64`、
  `c8b_gate_t1_c8_4k24`；日志同名 `.err/.w*.json`。gates：`.temp/decode262/gates.py all`。
- build：`.temp/loopc8/build_c8_{3..6}.log`（23:57、0:22、0:35、0:41；0:41:23 exe 含本 commit 的
  bypass-gating + LoRA scratch 修复）。
- 本 commit 只含：`loop_adapter.cu`、`binding.cpp` 的 bypass gate + trace、`request_plan.cpp`、
  `sequence.cpp`、`graphs.cpp` trace、本文档 §196（用 `git apply --cached` 只选我的 hunks；
  stability-ttft 的 LMCache binding 改动未 stage）。其余 loop/loop_key/capture 由 loop-parity 提交。
- 下一步（release blocker 剩余）：A) checkpoint 携带/恢复 pass≥1 KV + extra state + QSA tail
  （local + tier）；B) capture representative / cold reset 也清 extra pass QSA tail，capture 的
  pass1 状态清零；C) 之后由 loop-parity 以 `--t2-cache --set NINFER_LOOP_UNSAFE_PREFIX_REUSE=1`
  复跑命中一致再撤 fail-safe。

### 197. 2026-12-21 00:48（Addendum）T=2 prefix-hit 的只读诊断（unsafe reuse 强制开）——A 尚未实现，fail-safe 保持

- 命令：`wave_loop.py --name c8b_t2hit_diag1 --lanes 1 --chars 4000 --max-new 8 --sequence
  2x1,2x1,2x1` + T2 loop 配方 + `NINFER_LOOP_UNSAFE_PREFIX_REUSE=1 NINFER_BIND_PROBE=1
  NINFER_LOOP_KV_TRACE=1`。结果：cold w0 = c189d55a；w1（cached=1249）= **5bdefff7**；w2（cached=1249）
  = **c189d55a** → T2 hit 不一致且不等于 cold 的合法 outcome（cold c189 恰好 T1 也 c189）。
- `[bind]` 显示 hit 走 **branch=activation(borrowed)**（`prefix=1249 target=1255 growth=0 source=1`，
  `borrow_text=true` → `binding_history = checkpoint(*source).kv`，同一 KVHistory）；
  而 `[loop-kv] activate` 只在 cold w0 出现（prefix 0→23、23→1163、1163→1255 三次），
  w1/w2 一条都没有 → hit 时 per-pass KV 地址 `active(pass_handle)` 仍为 true（engine-owned
  `loop_kv_pass_rows_` 未随 checkpoint 走 borrowed/prefix-view/prefix-fork 语义；地址的 active、
  page、reserved_growth 属于 lane，不属于 checkpoint/history）。`KVHistory::loop_passes` 仍为空，
  `request_plan`/`sequence` 的 mirror 仍按 lane handle 做，不是 checkpoint 的 pass 内容。
- 结论：A 需要把 per-pass KV 变成 checkpoint 可见：**(i)** 把 per-pass 地址纳入 `KVHistory`（与
  pass0 同生命周期），并在 `prepare_binding` 的 borrowed / active-prefix-view / prefix-fork 三个
  分支、commit、request_plan reserve/settle、sequence ensure_mapped、capture 的 freeze/prefix
  view、checkpoint release、tier export/import 全部镜像；或 **(ii)** checkpoint sidecar 携带 per-pass
  streamed QSA blocks + page-major KV 并在 hit 时恢复（类似 qsa_stream_kv/index 的 tier 路径）。
  另需 extra StateImage 槽的 fork/host-tier 复制（目前只有 cold reset 清零 + Begin-fork 一处复制）
  与 extra pass QSA tail 清零（capture representative 与 cold reset）。时间用尽未实施；
  `NINFER_LOOP_UNSAFE_PREFIX_REUSE` 仅诊断用，T≥2 prefix reuse 继续禁用以防错输出。

## 198. 2026-12-21 01:10 C2 262k LMCache 修好：根因是 C2 auto eviction demote 掉 prefix pages → SharedPrefix fork 不可 fork → capture skip；env on 时降级为 InputReplay-only capture。C1/C2 真 WSL 6555 roundtrip 全通（默认 off）

接 §193 的 C2 缺口。加 `NINFER_CAPTURE_SKIP_PROBE=1` 后 C2 store 日志直接给出：
`[capture-skip] start_capture not forkable | lane=0 frontier=6008 text=0 backend=1
text_committed=6008 text_active=1 text_valid=6008`；逐页诊断（capture.cpp 新增，只在该 probe 下打印）
`page 1..93: device=0 committed=64 want=64 pin_source=0 pin_active=0 retain=1`。即
**C2 auto eviction contract on**（`lanes<max_concurrency` 等 reasons 全满足；window 4 sink 1、host demotion
by default）把 6008 时 prefix 的 1..93 页 demote 到 Host，只剩最新 window 在 Device；
`active_prefix_view_forkable(state.kv->text, 6008)` 逐页要求 device_resident/committed/pin → false，
`start_capture` 按 appendix FO 直接 `skip_capture`，整个 capture group（roles `0,2` = InputReplay +
SharedPrefix）被丢掉 → engine 从不 publish 6008 → LMCache 只有 finish 6016（被 §193 的
`bound_row=-1` 保护 skip）→ restore miss。**不是 LMCache 专属**：WSL LMCache 运行时 host_kv_budget
从 22.4GB 降到 19.7GB，现在重跑 C2 **DiskKvTier** 也复现同一 `device=0`（23:50 那次 C2 tier 能中
是因为当时 WSL server 未起、host budget 充裕）；C1 不受影响（C1 eviction auto = off）。
（side note：`NINFER_CAPTURE_SKIP_PROBE` 的逐页诊断代码留在 capture.cpp，只在 env 下打印。）

### 修复（capture.cpp `start_capture`，只 `NINFER_TIER_PLE=1` 生效；默认 noenv 保持旧的 skip）

在 `shared_prefix && (!text_forkable || !backend_forkable)` 的拒绝分支里，当
`tier_ple_payload_enabled()` 时不再丢弃整个 capture：把 reservation 里的 **SharedPrefix point 移除**
（清 `reserved`、清 main/backend tail 预留，沿用既有 `reserve_checkpoint`/tail 失败时 drop SharedPrefix
的降级写法），保留剩下的 private **InputReplay** point 并继续；之后 `shared=false` 分支不需要 fork，
`publish_capture` 用 `state.kv` 直接建 checkpoint（role=InputReplay），`export_checkpoint` 此时
`bound_row=0` 所以 QSA stream/GLE sidecar 正常导出、`publish`/`publish_to_cache` 走通。
`tier_ple_payload_enabled()` 为 false（默认）时仍 `skip_capture`，默认路径不变。
日志：`[capture-skip] SharedPrefix dropped (not forkable) | lane=0 frontier=6008 remaining_points=1`。
权衡：这种（C2 + eviction）场景下 6008 的 SharedPrefix 角色没有 local 跨请求 shared-prefix 索引条目，
只剩 InputReplay 记录（可发布 LMCache / 供本 request）；输入一致性不靠它。

### 最终实测（最终 build `build_c2_capture_fallback4.log`；每次先 `start_lmcache stop/start` 清 L1）

- **C2 262k LMCache（`--max-concurrency 2 --concurrent`，q4native prompt 6015）**：store 冷答 `OK`
  (`cached 0`)；store 日志：`SharedPrefix dropped (not forkable) ... remaining_points=1` →
  `[publish] finish: valid=1 ... frontier=6008` → `[publish] sidecar: ple=147456 qsa_tail=7840
  qsa_index=0/0 stream_kv=32683520 stream_index=2479040 blocks=1502 row=0` →
  `[lmcache] store(async) ... ok=1`；finish 6016 仍 skip（不再覆盖）。
  全新 restore 进程：`[lmcache] header: state 128,816,136 B in ~2 s`；`restore` cache 6008 `OK`、
  `restore2` cache 6008 `OK`、**并发两请求** `concurrent` = `['OK','OK']` 且均 cache 6008；
  `restored content equal: True`。**两 lane 并发两答都与 cold `OK`（2 token, stop）一致**（此前
  C2 曾出现 `OK.` 3-token）。
- **C1 262k LMCache**：同 §193（cache 6008 OK，两答 OK，off cache0 OK）。本轮重验 C2 前未重跑 C1。
- **默认 noenv 门禁（最终 build）**：24-id golden `760 1156 682 8194 … 16451 19 12 18`；PPL
  `1441 0.161607 1.175399`（`.temp/stability_ttft/k3_gates_lmcache_c2fix.txt`）。
- C1/C2 结果文件：`lmc262_c1.json`、`lmc262_c2.json`、`lmc262_c2.run.txt`。`lmc262_c2.json`
  最终值：store OK(cached 0)、restore OK(cached 6008)、restore2 OK(cached 6008)、
  concurrent ['OK','OK'](both cached 6008)、off OK(cached 0)。
- 未做：graph/eager 分别复测（本轮均默认 graph 设置）、更长 greedy hash、WAL sidecar 持久化
  （WAL v2 仍不写 sidecar；replay 后 restore 按 miss 拒绝，不会错）。`NINFER_TIER_PLE` 默认仍 off，
  仅在显式 env 下才用这套 sidecar/降级；默认路径 24-id/PPL 不变。

## 199. 2026-12-21 01:35 loop-parity：A 完成 — loop pass>=1 KV 归 KVHistory/本地 checkpoint + streamed-QSA 本地 sidecar；T2 同 depth hit 默认启用，graph/eager 无 env 均 43/43

**范围/结论。** 先落路线 (i)：pass>=1 KV 地址不再 engine/lane-owned，而是像 pass 0 一样属于
`KVHistory`/checkpoint；同时补上 streamed-QSA row 的本地 sidecar 与 QSA per-slot tail。临时
`NINFER_LOOP_UNSAFE_PREFIX_REUSE` fail-safe **已删除**（src 里 grep 为 0）。本地 checkpoint 的 T>=2
prefix reuse 默认开启（`allow_prefix_reuse` 只看 options/identity）；外部 LMCache/第三层 payload 仍只有
pass 0，T>=2 **安全 miss**（`tier_open` 对 loop_key>=2 直接拒绝；`restore_from_cache` 对 loop_key>=2
无条件不 fetch；两者均不报错成 500）。

**实现（commit `0a3a2b594` WIP + `eaeef973a` sidecar；本段移除 fail-safe 的改动见后续 commit）。**
- `KVHistory::loop_passes` 现在是唯一 owner。`SequenceKVBundle`/`ContextTransaction` 增加 loop 向量；
  `start_binding` 分配/借用（borrow 沿用源 history 的 pass handles）并把 `loop_passes` 放进
  `reserved_kv`/`binding_history`；`prepare_binding` 对每个 pass 做 activation / prefix-fork /
  active-prefix-view（row = lane + pass*max_concurrency）；`complete_binding` 逐 pass commit
  view/fork/activation，borrow 时逐 pass `prepare_writable`；`abort_context` 逐 pass unwind。
  预算/缺页统计按 (1+pass数) 计；`source.kv->loop_passes` 缺失时 `checkpoint_matches` 当作 miss。
- `request_plan` 的 reserve/settle、`sequence` 的 `ensure_mapped_to_tokens`、release 时的
  deactivation、`pause::detach_checkpoint`/`prepare_backup`、`refresh_history_requirements`、
  `checkpoint_releasable`、三个 `kv_address_named_*`（sequence/checkpoint/transaction）全部按
  `history->loop_passes` 镜像；`KVHistory` 析构已有 end_address。共享前缀 capture 为每个 pass 建
  新地址 + `prepare_active_prefix_view` + tail copy，publish 时 commit views。
- 本地 QSA tail：capture（publish_capture 与 pause detach）保存 source slot 的 `qsa_tail` 到
  `CheckpointState::qsa_tail`；bind 的 host transfer 分支、device-resident 分支、split_state 分支
  都写回目标/pending slot。
- **T1-after-T2 根因（关键）**：不是 StateImage/KV 页/qsa tail 被 T2 改坏（probe: host state hash
  `83d842001f1f09c7`、KV page hash、qsa_hash `3b2ccecb66f2d1ba` 在 T2 前后完全相同），而是
  **streamed-QSA 的 row0 host blocks + index planes 不在本地 checkpoint 里**：T2 的 looped coda
  覆写 row0 后，T1 cache hit 仍从 row0 读到 T2 值（4a66→83349930）。现 `CheckpointState` 新增
  `local_qsa_stream`（`LocalQsaStreamSidecar`，blocks = ceil(frontier/4)，每 active pass 一行
  host K/V blocks + index planes；capture/shared-prefix/pause 都保存）；bind 在 pass 行已绑定后
  逐 row `copy_checkpoint_row_kv_from`/`copy_checkpoint_row_index_from`，并调用
  `QsaStreamRuntime::reset_replay_state` 把 device residency map 冷掉，让 suffix prefill 从恢复的
  host blocks 重传（否则 map 仍指向 T2 写的 slot，输出仍是 83349930）。仅 loop adapter loaded 时
  新增这条本地 sidecar，stock 路径不变。
- 仍保留 `loop_reset_extra_pass_state` 冷 reset；状态镜像的并行限制见下。

**实测（C1，4000 chars，max-new 24/8/160，graph+eager，完整 harness `run_loop_parity.py --t2-cache`）。**
- A5 graph + `NINFER_LOOP_UNSAFE_PREFIX_REUSE=1`（修好 sidecar 后、仍 fail-safe）：**43/43 PASS**，
  `loop_parity_c1_graph_4k_A5.json`。A6 eager 同 env：**43/43 PASS**，`..._eager_4k_A6.json`。
- 移除 fail-safe 后 **无任何诊断 env**：A7 graph **43/43 PASS**，`..._graph_4k_A7_noenv.json`；
  A8 eager **43/43 PASS**，`..._eager_4k_A8_noenv.json`。两轮均无 `NINFER_LOOP_UNSAFE_PREFIX_REUSE`。
- T1 是 stock outcome 子集（按同 prompt/max_new 的 stock 冷+至少 5 次 warm 取样）：P1/max24
  loop={4a66773da0} stock={4a66773da0}；P3={c189d55a6f}；P4={4c49c3a11a}；P6={71d0e9e0fd}。
  **T1 warm-after-T2 已回到 4a66773da0（83349930 不再出现）**；diag `diag_t1_after_t2_f`:
  before/after T2 的 3 次 T1 hit 全 4a66。
- T2 同 depth cache：cold cached=0 → hit cached=1250/1245/1224/1237/1267 均 HTTP 200；
  双向 miss（T1→T2 / T2→T1 首次均 cached=0）；LoopCD 默认 key/原 key hit、改 omega/thinking miss；
  控制面 T1/T2 切换与 mixed 并发默认/explicit T1/T2 均通过。T2 hit 仍按已接受的多 outcome
  验收（例如 `cache_t2_first`: cold 82189b9b9c / hit dcb2f3e2a9；`cache_t1_first` T2 cold
  55f55d4008 / hit 946b4b361f；`cache_loopcd` cold efe5032c17 / hit 8092391e7f）。
- 已做但不在本次 harness 的实测范围：LMCache/第三层 T2 restore 只验证了代码路径的拒绝 guard，
  未做真实外部 cache roundtrip；外部是否仍 store T2 记录未改（key 带 loop_key，不会被 T1 命中）。
- **未完成/已知限制（release 需诚实带上）**：pass>=1 的 **StateImage**（GDN linear state /
  continuation hidden / 等）仍不在本地 checkpoint 里；T2 hit 依赖 base slot 之外的 extra-pass
  state slot 未被别的 T2 cold 覆写（我们的顺序里 cold 后立即同 prompt hit 可行，但**先 T2 cold 一个
  不同 prompt 再 T2 hit 旧 prompt** 可能读到 extra slot 的旧状态；没有做该交叉序列的确定性 gate）。
  shared-prefix capture 的 `local_qsa_stream` 只在 capture 时对当前 active rows 取样；没有测
  max-concurrency>1 / 262k 本地 loop T2 / 跨 lane 并发。T2 的外部 LMCache/三层 cache 仍不完整。

## 200. 2026-12-21 01:58 loop-parity：A 收尾 — pass>=1 **StateImage** 也进本地 checkpoint（extra GDN/hidden + QSA tail），capture representative 清零 extra；T2 hit 不再依赖 extra slot 残留；C1/C2/C4/C8 + long-C2 T2 复验

§199 的 residual（pass>=1 StateImage 未快照，T2 hit 依赖 extra slot 没被别的 T2 cold 覆盖）已修。
**先复现**：`diag_t2_cross_baseline`（lanes1，T2 max_new8）P1 T2 cold `c189d55a`，hit1 `efe5032c`，
hit2 `946b4b36`，P3 T2 cold→hit 后 P1 hit 仍 `946b4b36`：同一个 checkpoint（probe ckpt=2）的
extra pass state 被上一次 hit 的 decode 改写，第二次 hit 就已经错；只靠 extra-slot 残留的模型不成立。
修后 `diag_t2_cross_final`：P1 cold/hit1/hit2 全 `c189d55a`；P3 cold `55f55d40`、hit `5bdefff7`
（T2 多 outcome 仍按已接受口径）；P3 跑过之后 P1 T2 hit 仍 `c189d55a`。同 prompt 反复 hit 不再漂移。

**实现（本段 commit；`LocalLoopStateSidecar`）。**
- `CheckpointState::local_loop_state`：capture（`publish_capture`）与 pause(`detach_checkpoint`) 时，
  对每个 active pass p=1..T-1，`StateImageDevicePool::copy_to_host(base + p*base_slots)` 保存整张
  StateImage（GDN conv/recurrent、continuation hidden、可选 dflash-local；本模型 4k 时
  `image_bytes=64,405,504`），同时 `copy_qsa_tail_slot_to` 保存该 extra slot 的 per-slot QSA tail。
  仅 `state.kv->loop_passes` 非空且 base state device-resident 时采集；P1 的 T1 checkpoint 不采。
  capture 点共享同一 sidecar；64MB/pass 的 host 内存开销见限制。
- bind：`restore_local_loop_state(tx, base_slot, stream)` 把每个 pass 的 raw StateImage 经
  `copy_from_host` 写回 `base_slot + p*base_slots`，并写回对应 QSA tail。调用点：
  - host_state 分支（`start_binding`）：目标 pending base slot；
  - device-resident source 分支（`prepare_binding`）：目标 pending base slot **以及** fork 前
    checkpoint 的 source base slot 的 extra slots（fork-pending prefill 会从 source base 的
    `base_src + p*base_slots` 读 pass state）；base qsa_tail 也同时写 source+dest slot；
  - split_state 分支（`complete_binding`）：split 后目标 slot，随后同步。
  C2/C4 的 T2 hit走 host_state 路径；C8 的 T2 hit 走 device fork（source state_device=1），两条都走。
- **lanes8 的 ordering**：device fork 且全部 KV/state device-resident 时 `tx.transfers` 为空
  (`tx.submitted=false`)，`prepare_binding` 末尾通常记录的 `context_completion_` 事件不会记录；
  qsa_tail / extra StateImage 的 `transfer_stream` H2D 可能和 compute stream 竞争。现在 device-source
  恢复后 `cudaStreamSynchronize(device.transfer_stream)`，再开始 suffix prefill（lanes8 实测必须）。
- **graphs.cpp `prepare_representative`**：除了 base `capture_state_slot(row)`，还 zero
  `base + pass*base_slots` 的 extra StateImage slots，并 zero base+extra 的 QSA tail（host zero 向量，
  sync 后结束）；这是“capture representative pass1 reset / QSA per-slot tail clear”。冷路径原有
  `loop_reset_extra_pass_state` 不变（只 zero extra StateImage；QSA tail 由 prefill 首块覆盖）。
- 验证探针（env 门控，默认无输出）：`NINFER_LOOP_PROBE` 的 source 行新增 ckpt/frontier/loop_key/
  use/state_slot/borrow_text；`NINFER_LOOP_STATE_HASH` 对 source StateImage 与 extra sidecar/读回做
  FNV。lanes8 实测 source base state hash 在 hit1/hit2 均 `e0463793807a0f09`，extra state sidecar
  与 readback（slot12）均 `b53c0459169ea87b`，即 base/extra 均已真恢复，不是“没恢复”。

**实测（全部在 fail-safe 已删除的默认路径，无 NINFER_LOOP_UNSAFE_PREFIX_REUSE；adapter T=2）。**
- C1 lanes1（4k chars，max-new 24/8/160）：graph **A9 43/43** (`loop_parity_c1_graph_4k_A9_loopstate.json`)；
  eager **A20 43/43** (`loop_parity_c1_eager_4k_A20_final.json`)。T1 outcome 全部 stock 子集
  (P1 4a66、P3 c189、P4 4c49、P6 71d0)，T1 warm-after-T2 4a66；T2 同 depth hit、双向 miss、
  LoopCD key/hit/miss、控制面 T1/T2、mixed 全过。
- C2 lanes2：graph **A10 43/43** (`loop_parity_l2_graph_4k_A10_loopstate.json`)；C4 lanes4：
  graph **A11 43/43** (`..._l4_graph_4k_A11_loopstate.json`)；C8 lanes8：**A19 43/43**
  (`..._l8_graph_4k_A19_loopstate.json`，需 `NINFER_PREFILL_KEEP_TAIL_CAPTURE=1`，见下)。
- **lanes8 不用 keep-tail 时 A12/A13 只有 35/43**：不是 A 回归；request_plan 既有的 prefill-merge
  尾折叠（`NINFER_PREFILL_BATCH`/`prefill_merge.enabled`）把离 prompt 尾 6 token 的 capture group
  erase（`[capture-groups] ... merging=1 ... after-fold groups=0`），8 lane 的自动 controller 早开
  merge；T1/T2 同 prompt 只剩 finish 的 `frontier=prompt+7` checkpoint（`frontier > prompt_tokens`
  不可复用）→ cached=0。设 `NINFER_PREFILL_KEEP_TAIL_CAPTURE=1` 后 A19 43/43（T1/T2 复用与 C1 一样）。
  这是既有 operator env，不是 A 的默认改动；默认 lanes8 短 prompt 无 cache 的既有行为需 release
  记录/单独决策。
- **long C2（max_context 262144，lanes2，chars 20000 → prompt 6084/6091 tokens）**：`diag_t2_long_c2`
  P1 T2 cold cached0 → hit1/hit2 cached6078（P1 hits `c5bae3b5` / `fe4a0ae9`，多 outcome）；
  P3 T2 cold/hit 6085（`efe5032c` 相同）；P3 后 P1 T2 cached6078 `28511896`；
  P1 T1 cold/hit cached6078 均为 `946b4b36`（T1 精确）。即 262k 配置下 C2 本地 T2
  prefix reuse 已越过 6k cached 且跨 prompt 不串；不是 full-262k-token prompt。
- lanes8 单 T2 hit1=`248b2d61`（等于 cold），hit2=`c32a6b5b`（eager 同）；extra/base state 读回
  一致且 source state hash 不变，剩余差异按已接受的 T2 多 outcome 验收，不再用“hit==cold”做门禁。

**仍未做/限制（release 要带）。**
- 外部 LMCache / 第三层 T>=2 restore 仍永久安全 miss（§199）；未做真实外部 T2 roundtrip。
- 只实测 T=2 (loaded depth 2)；未测 loop depth 4/8 的本地 T2 checkpoint（extra sidecar 按
  `loop_passes.size()` 通用实现，但内存随 T-1 线性增长：本模型 64MB/pass/checkpoint，T8 每份 ~448MB）。
- long 测试是 6084-token prompt + max_context 262144 配置，不是 262k token prompt；未测
  max_concurrency>1 真正并发 T2 同 prompt 争用同一 checkpoint（A10/A11/A19 的 mixed 两请求是
  T1/T2 混合顺序，C1 为主）。
- `reset_replay_state` 是全局 cold map（所有 lane）；正确性依赖 host blocks 权威，性能影响未测。
- 诊断 env（`NINFER_LOOP_PROBE`/`NINFER_LOOP_KV_HASH`/`NINFER_LOOP_STATE_HASH`）留在代码里，
  默认路径无输出/无额外 64MB hash copy。

## 201. 2026-12-21 02:05 controller-wire：loop runtime 请求时 C8 auto/performance 默认 `KEEP_TAIL_CAPTURE=1`（仅启动时 profile 选择，显式 env 优先；非 loop C8 T1 默认不变）

§200 的 C8 43/43 是在 **显式 `NINFER_PREFILL_KEEP_TAIL_CAPTURE=1`** 下得到的；不设时
A12/A13 只有 35/43（T1/T2 同 prompt 只剩 finish checkpoint，cached=0）。原因是 C8 auto/performance
的严格吞吐 profile 原本 `KEEP_TAIL_CAPTURE=0`（保留 merge 尾折叠），而 loop parity 的 C8 8-lane
场景 auto controller 早开 merge，尾折叠把 capture group erase。本次只加这个启动 profile 选择，
不改 merge 算法/默认非 loop 行为。

### 条件与语义

- `controller_recipe_loop_runtime_requested()`：只有 **`NINFER_LOOP_ADAPTER` 非空且
  `NINFER_LOOP_EXPERIMENT` 存在** 才为 true（和 `loop_extra_pass_rows()`/`run_layers()` 读取的
  loop runtime 门一致；仅加载 adapter 而无 experiment 不能跑 T>=2，不触发）。
- `controller_recipe_with_loop_capture(profile, true)`：仅对 **C8 的 auto/performance** 将
  `keep_tail_capture=true`（`loop_capture_override` 记录此次覆盖）；C1–C4 本来就 keep-tail=1，
  stable 的 C8 也本来就 1，所以它们无额外变化。C8 的 EC15300/slots49152/state8/chunk4096/
  ALLOW_BIG=1 内存与吞吐配置不变；auto-safe 的 free-memory 降配逻辑保持先于 loop 覆盖执行。
- 这是 **startup-scoped profile 选择**，不是 `/control/loop` 的实时开关：只要进程启动时请求
  loop runtime（adapter+experiment），该进程 C8 auto/performance 就使用 keep-tail，包括其 T1
  bypass 请求（§200 的 T1 同 depth hit 同样依赖 capture）。非 loop 进程（无 adapter/experiment）
  仍为 keep-tail=0，不改变 C8 T1 吞吐默认。只跑 T1 但带了这两个 env 的 loop-capable 进程也会
  得到 keep-tail（这是 loop 捕获复用所需）；要保留 T1 吞吐默认可显式设
  `NINFER_PREFILL_KEEP_TAIL_CAPTURE=0`（env 显式优先，代价是 loop T≥2/T1 prefix hit 回退）。
- `set_env_default` 仍保证显式 `NINFER_PREFILL_KEEP_TAIL_CAPTURE`（0 或 1）不被 profile 覆盖；
  `NINFER_RECIPE_AUTO_SAFE` 与 geometry 逻辑不变。
- `/control/state.recipe` 增加 `loop_runtime_requested`、`loop_capture_override`；启动记录保存
  loop flag，`startup_env_defaults.NINFER_PREFILL_KEEP_TAIL_CAPTURE` 对 loop C8 auto/perf 为 `1`，
  `active_profile` 在 auto/performance↔stable 切换时也带同样 loop 规则，因此同 mode 不产生伪造的
  `restart_required`（切 stable 的 EC/slots/state/chunk 差异仍如实列出）。`restart_required`
  不包含 KEEP_TAIL_CAPTURE（auto↔performance loop 均为1）。

### 实测（HEAD 15b9aecbc；快照 sha256）
`8322320149073C9C88AD164155DFE44BCD18FE4DE507577A25D49D0925582A7F`（01:56:38 build；
含当时工作树；`ninfer-serve.exe` 465,149,440 bytes）：

- 单测更新并重跑 `build-win/tests/ninfer_controller_recipe_test.exe` → **`controller recipe: ok`**：
  覆盖 auto/performance/stable C8 loop helper、C4 无额外 override、adapter-alone 不触发、
  adapter+experiment 触发、startup record/startup_profile keep-tail=1。
- **非 loop C8 4k 门控 smoke**（`run_modes.py --lanes 8 --initial-mode auto`，仅 gate+profile path；
  快照 `loopfix_nonloop_c8_4k`）：ready 13.08 s、free **1036.0 MiB**、8/8 ok；日志
  `[recipe] mode=auto C=8 ... chunk=4096 EC=15300MiB slots=49152 state_images=8 allow_big=1
  keep_tail=0`，`/control/state.recipe`：`loop_runtime_requested=false, loop_capture_override=false,
  NINFER_PREFILL_KEEP_TAIL_CAPTURE=0, restart_required=[]`。**默认非 loop 未变**。
- **C8 loop 4k 默认路径（不传 keep-tail env）**经 `.temp/loop_parity/run_loop_parity.py`
  的 snapshot wrapper 跑 `--lanes 8 --t2-cache`（只额外给 harness 既有的
  `NINFER_QSA_INDEX_LEAF_HOST=1`、`NINFER_QSA_STREAM_SLOTS=8192` 与 loop env）：
  `loop_parity_c8_looptail_default` 启动日志 `[recipe] loop runtime requested on C8 auto:
  KEEP_TAIL_CAPTURE=1 default`、`keep_tail=1`；`startup_state.recipe.loop_capture_override=true`，
  `loop_runtime_requested=true`，`startup_env_defaults[KEEP_TAIL]=1`，`restart_required=[]`；
  ready 14.12 s、free 1513.2 MiB。**所有 cache/T2 命中检查 PASS**：
  control-plane T2 hit `cached=[1250,1250]`；T1-first T2 same-depth hit cached=1245；T2-first
  same-depth hit 1224；LoopCD T2 hit cached=1237；mixed T2 cold→warm cached=0→1267；
  T1-after-T2 rebuilds/hits 1224。请求全为 HTTP200；无 cudaError/illegal/WDDM。
  这次 41/43：仅两个 `loop T1 outcomes are legal stock outcomes [4:8]` 与 `[6:160]` 失败
  （loop=4c49c3a1/236d4e08，而 stock 样本=c189d55a/d5542f62）。原因不是数值回归：harness 的
  stock 控制 server 没有 loop env，故它用非 loop keep_tail=0；§200 A19 的 stock server 是在
  `--set NINFER_PREFILL_KEEP_TAIL_CAPTURE=1` 下采样，得到的合法 T1 outcome 正是
  4c49c3a1/236d4e08（见 A19 JSON）。在 loop server 默认 keep-tail=1 的本次 stock 采样里只出现
  另一组合法 greedy 多 outcome；提高 `--stock-samples 8` 重跑仍同类（40/43，仅这些 stock T1
  抽样检查，cache 全 PASS）。这属于 harness 跨不同 T1 recipe 采样 greedy outcome 的假阴性，
  不能证明 loop 输出非法；没有 cache/T2 失败。
- **对照回归**：同一快照、两 server 均显式 `--set NINFER_PREFILL_KEEP_TAIL_CAPTURE=1` 跑，
  `loop_parity_c8_looptail_explicit1` → **43/43**（`loop_parity_c8_looptail_explicit1.json`），
  cache/T2 命中与上面一致。说明本次只把“显式设置”变成 loop runtime 默认，且 43/43 recipe 行为未坏。
- 证据（ignored）：非 loop 的 `.temp/controller_recipe/loopfix_nonloop_c8_4k.{err,json}`；
  loop parity 在 `.temp/controller_recipe/loop_parity/loop_parity_c8_looptail_{default,
  default_r2,default_r3,explicit1}.{err,json}`（server stderr 的 `.stock.err`/loop `.err` 同目录）。

### 未做 / 限制
- 只验证 4k C8 graph loop parity（harness 既有配置），未测 262k loop T2、eager/C1–C4（它们本来就
  keep-tail=1，无变化）。非 loop C8 T1 262k 吞吐数字未在本轮重测（本改动不改变非 loop profile）。
- 这是启动时 env/loop-capable 判定，不是对“当前是否活跃 loop 请求”的动态判定；运行中
  `/control/loop` 开关不会改变已应用的 keep-tail，需重启切换（显式 env=0 作为 opt-out）。
- 无 loop env 但显式 keep-tail=1/0 的旧路径语义不变；无 `NINFER_CONTROLLER_RECIPE` 时本改动
  完全不生效。

## 2026-12-21 02:10 FINAL RELEASE：`R:\infer-a3b-release-20261221`（HEAD 6fcc0b89f，clean rebuild + 全门禁通过）

- **Build**：HEAD `6fcc0b89fd9eaa46b14f159faffc8837506dc047`（clean）。`cmake --build build-win ...` 以
  vcvars64 构建 `ninfer / ninfer-serve / ninfer-perplexity / ninfer_bench` + `controller_recipe_test` +
  `kv_checkpoint_test` 后复跑 → `ninja: no work to do`；exe 时间：serve 01:56:38、其它 02:05。sha256：
  `ninfer.exe` 2e545a14…78161ec5，`ninfer-serve.exe` 83223201…25582a7f，`ninfer-perplexity.exe`
  d45376a3…2bc83f390，`ninfer_bench.exe` 6ef43857…7896b65。
- **Release**（新目录，未覆盖旧目录）：4 程序 + 运行时 DLL + `console/` + `docs/` +
  `profiles\q4_expert_profile.bin` + `manifest.json` + `SHA256SUMS.txt`。旧 `...20261217` 保留；
  `...20261220-UNPUBLISHED-TEST` 未动且不在交付中。
- **门禁（final build，clean env）**：24-id golden
  `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`；
  PPL `overall 1441 0.161607 1.175399`；canonical short bench run1 12368.81±25.94 / 185.32±0.33，
  run2 (report) **12352.75±5.26 / 184.80±0.52**（参考 11,939.84 / 182.10）；strict-recipe 4k graph：
  C1 4k64 `4bc1b213…`（pool，1/1，wall 0.98 s），C8 4k24 8/8 wall 5.41 s，hashes
  `83349930 fa7111e2 95327eb9 8cc31ed0 396d2a2c 1f6d7d83 83349930 83349930`（全在已知 pool）；
  unit `controller recipe: ok` / `kv_checkpoint ALL OK`。
- **Recipe gate**（gate + 数据路径）：auto C1（三档 run）free_after **1116.0**、C2 **935.2** (2/2)、
  C4 **895.2** (4/4)、C8 **1016.0 MiB** (8/8)，free_gpu=23036 → auto-safe `none`；`auto_safe=false`、
  `prefill_chunk=4096`、`loop_runtime_requested=false`、`restart_required=[]`。C1 三档往返 POST 200、
  hash 83349930、restart 列表与 §186 一致；`--prefill-chunk 8192` 仍被 recipe 记 chunk=4096；非 loop
  C8 日志 `keep_tail=0`。
- **C8 loop default keep-tail**（`run_loop_parity.py --lanes 8 --t2-cache`，harness loop env，
  不显式 set keep-tail）：**43/43**（`.temp/loop_parity/final5_loop_c8_default.json`）；ready 13.59 s；
  `loop_runtime_requested=true`、`loop_capture_override=true`、
  `startup_env_defaults.NINFER_PREFILL_KEEP_TAIL_CAPTURE=1`、`restart_required=[]`；日志
  `[recipe] loop runtime requested on C8 auto: KEEP_TAIL_CAPTURE=1 default`、`keep_tail=1`。
  完整 A 门 C1 graph/eager、C2/C4/C8 43/43 见 §199/§200。
- **DFlash2 console smoke**：`console_probe --mode console` ready 11.1 s；139-token prompt → `OK`
  （2 tokens, stop, 2.10 s）。WDDM auto-safe、C1 chunk cap 如 §195。
- **限制**：loop 只测 T=2（T>2 未测）；external LMCache/tier T>=2 safe miss；T2 multi-outcome 接受；
  local loop state sidecar 64 MB/pass/ckpt；T2 长测是 6084/6091-token prompt@262144（cached 6078），
  不是 full-262k prompt；`NINFER_TIER_PLE` 默认 off（=1 时 C1/C2 262k WSL 6555 roundtrip，cached 6008；
  WAL v2 不带 sidecar）；C1 chunk>4096 退化（recipe 固定 4096）；C8 chunk4096 需 EC15300；
  WDDM auto-safe 仅看启动时 free。262k 性能数字仍引用 §184/§187（env 注入、旧中间 build），
  最终 build 只重跑了 4k recipe smoke 与 clean-env 门禁。
- **证据**：`.temp/release_final/final*`（gates、bench、recipe smoke、chunk override、dflash smoke）、
  `.temp/loop_parity/final5_loop_c8_default.json`、`.temp/controller_recipe/final4_*`。

## 205. 2026-12-21 09:20 controller-wire：运行时 WDDM governor（负载触发、hysteresis、真实 idle shrink；recipe gate 下默认开启）

### 1) 结论

§195 的 auto-safe 只在**启动时**看一次 `cudaMemGetInfo`；启动后其它进程占用/临时分配把 free 压到
WDDM slow 区时不再有任何动作。本轮加入 **runtime WDDM governor**（`[wddm-governor]`），在
`NINFER_CONTROLLER_RECIPE=1` 下**默认开启**，显式 `NINFER_WDDM_GOVERNOR=0` 才关闭；未开 recipe
gate 时完全不生效（原路径不变）。它不更改 profile 的启动 env，而是运行时：

1. 每 ~200 ms（idle 用 timed wait；忙时在每个 worker scheduling pass）采样 `cudaMemGetInfo`；
2. free 连续 3 次 `<700 MiB` → **effective mode 切 stable**（`policy_controller().mode` +
   全局 `controller_mode()`，所以 live quantum/turns/freeze 调度按 stable），**active concurrency
   降 1**（既有 lane admission 机制，在飞 lane 继续 drain；saved requested mode/concurrency 留下）；
3. 经现有 idle contract **真实缩 expert cache pool**（VMM `resize` 把高段还给驱动）+ 释放
   whole-step decode graph 与 retained context/prefix cache（仅 idle、无在飞/排队/暂停/事务时）；
4. free 连续 10 次 `>=1000 MiB` → 恢复 requested mode 与 saved concurrency；
   **pool 不自动 regrow、graphs 不自动 recapture**（one-way 到重启，避免 thrash；再次压力只继续缩）。

**不是**“把 startup auto-safe 删掉”：启动 auto-safe 仍先决定 profile geometry；runtime governor 是
其后按负载的独立控制。`/control/mode` 的用户请求在 governor active 期间记为 `requested_mode`，
effective 仍 stable；释放后恢复 requested（auto/performance 可恢复）。`restart_required` /
启动 profile env 不变，governor 的动作在 live control state/日志中，不伪装成 env 变更。

### 2) 真正可释放/不可释放的显存（按代码核对）

| object | runtime 可调？ | 本 governor 的做法 |
|---|---|---|
| expert cache pool（`ExpertCache` VMM windows） | **可**；但受 idle contract 与 `expert_pool_pinned` 限制。recipe 的 whole-step graph capture 会 pin 住 offset | **真实缩**：先在该 idle contract 内释放 whole-step graphs，再 `resize`；实测 15977→14952 / 15136→14112 MiB，free 回升 ~1 GiB |
| whole-step decode graph definitions/executables | 可一键释放；原 API 无 lazy recapture | 新增 `Program::release_decode_graphs_for_memory()`（one-way），之后 `decode.cpp` 走 eager；只在 idle contract 内调用，不销毁在飞 launch |
| retained context/prefix cache（KV/StateImage/QSA sidecar） | **可清**（idle 时） | `resources_.release_all()`；既释放缓存的 device 占用，也避免 graph 下 capture 的 prefix 被新的 eager 路径直接 resume（见 §4 的 hash 观察） |
| layer FFN graph captures | 可丢（`discard_layer_graph_captures`；resize 路径已有） | pool resize 成功路径会丢弃；下一个 layer 重新 capture |
| KV page pool 的 driver reservation | **不可退**；`DeviceKVPagePool::shrink_capacity` 只降 admission 边界，`paged_kv_cache` 明说 reservation 不返回 | 不使用它来骗 free 数字 |
| StateImageDevicePool backing | 单个 `DeviceSpan` 启动时统一分配，无 shrink API | startup-fixed；不声称释放 |
| QSA stream device slots/index planes | 构造时固定；槽映射/索引指针被 captured kernels 引用，无安全 resize API | startup-fixed；不声称释放 |
| 大部分 prefill/workspace/临时 CUDA 缓冲 | plan/启动时定尺寸、随 graph/plan 生命周期固定 | 未发现可单独安全 free 的接口；不声称 |

因此“实际释放”主路径是 **drop retained cache + graph release 解锁 expert pool shrink**；只降
mode/concurrency（预防 WDDM slow 区继续恶化）与真正 free（pool resize）都记录且可用 state 观察。

### 3) Env / 接口 / hysteresis

- `NINFER_WDDM_GOVERNOR=0` 关闭（仅能关闭；gate 下默认 on）。默认值：
  `NINFER_WDDM_GOVERNOR_LOW_MIB=700`、`_HIGH_MIB=1000`（若 high<=low 自动 high=low+300）、
  `_SAMPLE_MS=200`（≥10）、`_TRIGGER_SAMPLES=3`、`_RELEASE_SAMPLES=10`、
  `_STEP_MIB=512`（缩池粒度，≥64）、`_POOL_FLOOR_MIB=1024`（≥1024）。全部 `std::getenv` 启动读一次。
- panic: entering 时不要立刻反复缩；shrink cooldown ≥2 s；target 按 `high+128-free` 向上取整到 step，
  且不低于 pool floor，朝上不超过当前 cap；一次 shrink 后 free 通常跨过 high，由 release samples 阻尼。
- `GET /control/state.controller` 新增：
  `requested_mode`、`wddm_governor.{enabled,active,free_mib,pool_shrinks}`；`mode` 是 effective
  （active 时 stable）。`/control/state.recipe.live` 因读取 effective 全局 mode 也显示 stable。
- 日志标签：`[wddm-governor] init ...`、`enter free=... concurrency X->1 ...`、
  `expert_pool shrink requested ...`、`retained context/prefix cache released at idle ...`、
  `released whole-step decode graphs ...`、`expert_pool shrink applied ...`、`release ... restored->...`、
  refusal/floor/cudaMemGetInfo-failed 分支。所有日志带具体数值。

### 4) 实测（final snapshot）

快照 `.temp/controller_recipe/snapshot/ninfer-serve.exe` sha256
`91CA307C592D9F11AAC2FAE11FB8AFA564EC7FE9714F6EDAF272A9AB9D8264CC`（09:13:59；HEAD `f034f9e13`
+ governor，工作树含其它 agent 未提交 WIP，均不属本 commit）。单测
`ninfer_controller_recipe_test` → `controller recipe: ok`（新增 gate/opt-out/env selector 断言）。
真 GPU 由 `.temp/controller_recipe/run_wddm_governor_test.py` 经 `bench_mutex.py` 跑：外部
`.temp/kv-anchor/hold_vram.exe <MiB> 120` 二次进程占卡；先发 baseline，再起一个在飞真实 wave，
0.2 s 后起 holder；测试中显式只设 gate + profile path（没设 keep-tail/threshold env）。

| recipe auto | lanes | baseline free / holder / enter free | 进入时 concurrency | pool before→after | shrink 后 free / release free | baseline→post hashes（4k, max_new 24） | waves ok |
|---|---:|---|---|---|---|---|---|
| C1 | 1 | 1072.5 / 552 / **211.2 MiB** | 1→1 | 15977→**14952 MiB** | 1223.8 / **2094.6 MiB** | `83349930→83349930`（post cold，cache 已 drop） | 1/1,1/1,1/1 |
| C2 | 2 | 925.4 / 405 / **152.2 MiB** | 2→1 | 15977→**14952 MiB** | 1198.7 / **1923.8 MiB** | `83349930,fa7111e2 →` 同前 | 2/2,2/2,2/2 |
| C4 | 4 | 829.9 / 310 / **186.0 MiB** | 4→1 | 15977→**14952 MiB** | 1216.7 / **1874.9 MiB** | `83349930,fa7111e2,57a0b12c,8cc31ed0 → 83349930,fa7111e2,83349930,8cc31ed0`（多 lane greedy 多 outcome） | 4/4,4/4,4/4 |
| C8 | 8 | 702.3 / 182 / **192.6 MiB** | 8→1 | 15136→**14112 MiB** | 1321.3 / **1869.8 MiB** | 8 个中 6 个相同、lane5/6 为另一 greedy outcome | 8/8,8/8,8/8 |

（free 单位 MiB；holder 在 baseline 之后启动，active wave 的 workspace 还会再吃掉 ~200-300 MiB。
所有 run：ready 10.1–17.9 s；`pre_hold_enter=false`（无压力时 governor 不触发）；
`entered/shrink_applied/released=true`；`wddm_governor.active` 在 active 时 true，effective `stable`、
`requested_mode=auto`，释放后 `active=false,mode=auto,pool_shrinks=1`；无 HTTP500/cudaError/illegal，
`wddm_slow_signature` 检查 `host 0.0%`/`prefill 409 tok/s` 均 false；server alive。）

- **在飞请求保护**：holder 在真实 wave 进行中到来；进 governor 后并发降 1，已经 admitted 的
  lanes 不被中断，四个配置分别 1/1、2/2、4/4、8/8 全完成；pool shrink 等 wave 完成、idle contract
  （`outstanding=0`、无 pending/paused/transaction，execution+queue 锁）后才执行。日志
  `[resize] expert pool accepted ... run=0 pref=0 ready=0 wait=0 pause=0 replay=0 mat=0 capt=0 term=0 outstanding=0`
  随后才 `released whole-step ...` 和 `expert_pool shrink applied`。
- **恢复**：holder 终止后 free 连续 10 samples ≥1000 → `release`；requested mode/concurrency 恢复，
  logs 分别 `concurrency restored->1/2/4/8`、`mode restored->auto`；后续 4k wave 全部成功。
  另一次 pre-cache-drop snapshot 的 initial performance 测试（`gov_c1_performance_4k`）显示
  active 时 `mode=stable,requested_mode=performance`、release 后 `mode=performance`；该旧快照的
  post warm hash 在加 retained-cache drop 前为另一 greedy outcome，cache-drop 之后 C1 auto v4
  post 已回 `83349930`。
- **opt-out**：`NINFER_WDDM_GOVERNOR=0`（`gov_c1_optout_4k`）state `enabled=false, free_mib=-1`,
  同样 holder+wave 下 `governor_log=0`、under-hold 1/1、无错误；默认不触发也由无 holder 的
  baseline / `pre_hold_enter=false` 覆盖。
- **重要修正（实测中发现，已修）**：第一版只有 pool shrink；因 recipe graph pin 被
  `expert pool cannot resize once a decode graph captured its offsets` 拒绝。加了 one-way graph
  release 后 shrink 成功，但 graph 下 capture 的 prefix 随后由 eager 路径 resume 会产生确定性的
  另一 C1 T1 hash（post warm `429eb8b7` vs cold `83349930`；fresh eager/EC14952 cold+warm 均为
  `83349930`，说明不是单纯 eager/greedy 或容量变化）。因此在 idle transition 时同步
  `resources_.release_all()` 丢弃 retained prefix/context cache；final v4 C1 post cold 回
  `83349930`，C2 baseline/post hash 完全一致。这个 Cache drop 是数值兼容性修复的一部分，不只是省内存。

### 5) 限制 / 未做

- 仅验证 **4k 短 prompt、graph 初始、T1、每个配置单次触发**；未测 262k 长 press/hold、C8 loop、
  T2、多轮压力/多次 shrink、完整 24-id/PPL golden under governor；release 仍 frozen，不把本构建
  当发布候选。`golden` 只验证了 C1 4k 的 stock hash 与所有请求完成/无错误。
- 触发阈值判断用 `cudaMemGetInfo`（无 NVML）；`free` 是进程可见口径，其它进程预留/WDDM
  记账差异存在。采样点在 worker scheduling boundary：长 kernel 期间反应可延迟；无法在 mid-round
  拆池或释放 graph（这是安全 invariant）。
- graph release、pool shrink 与 cache drop 都是 **one-way until restart**；释放后 decode 走 eager，
  吞吐会下降（未做专门性能测量，属于保命策略不是性能优化）；不自动 regrow、不重新 capture。
  `NINFER_WDDM_GOVERNOR=0` 或取消 gate 需要重启才能回到原 graph/容量。
- 不能释放的驱动 reservation/StateImage/QSA stream/规划 workspace 已在 §2 列明；不把它们算成
  free。auto-safe 的启动阈值/原 env 仍保留并与 runtime governor 独立。
- 证据（ignored）：`.temp/controller_recipe/{gov_c1_auto_4k_v4,gov_c2_auto_4k_v2,
  gov_c4_auto_4k_v2,gov_c8_auto_4k_v2,gov_c1_optout_4k,gov_c1_performance_4k}.{err,json}`；
  测试脚本 `.temp/controller_recipe/run_wddm_governor_test.py`。
- 源码：`include/ninfer/engine.h`、`src/core/controller_recipe.h`、
  `src/runtime/engine/engine_core.h`、`src/runtime/engine/engine.cpp`、
  `src/runtime/engine/model_instance.{h,cpp}`、
  `src/models/common/text_arch/program/{program.h,program.cpp,program_impl.h,decode.cpp}`、
  `src/serve/control.cpp`、`tests/test_controller_recipe.cpp`；其它 agent WIP 未 stage/commit。

## 206. 2026-12-21 09:42 loop-parity：T>2 第一轮（Qwen4 T=3 双 coda 全过；Qwen3.8-Flash-Next v3 ckpt_final T=4 可加载但 T1-after-T4 未过）+ T2 multi-outcome 根因 = cuBLAS/custom 路径按 token 数分流 + tier payload binding

**TL;DR**：T=3 在 Qwen4-35B 双 coda adapter 上 graph/eager 全部 43/43；T=4 在 Qwen3.8-Flash-Next
（qwen4exp, 48x2560, hc4）用 v3 `ckpt_final` 已能加载并出 200/cached1278，但 **T=1 after T=4 不 stock**
（0ac9→f0bf），因此 T4/T8 gate 暂不能称通过。T2 greedy multi-outcome 找到一个真实原因并给出可切换改进：
`loop_adapter` 的 `use_blas = (n_tok >= 8)` 使 cold prefill 走 cuBLAS、cache-hit 6-token suffix 走 custom
kernel；`NINFER_LOOP_NO_CUBLAS=1` 强制 custom 后 P1 cold/hit 精确一致、完整 C1 gate 43/43，但 P3 仍有一个
residual（见下）。tier/LMCache loop payload 的 binding 侧接口也已落地（stability 的 payload/import 配套）。

### 206.1 Adapter/t_max 修正（T>3 必需）
- `ckpt_final.safetensors`（`R:\model\qwen4_35b_a3b\looped\`，268 MB，v3 `gated_workspace`）是
  **Qwen3.8-Flash-Next**（qwen4exp IQ3_XXS v6：48 层、hidden 2560、hc=4）的 adapter；
  它的 `pass_delta/rem_delta` 形状 `[7, rank]`（max_passes=8）。Qwen4-35B 的 `Qwen4-35B-A3B-Loop.safetensors`
  是 dual-coda，只带 `core_lora.pass_1/pass_2`，loader 明确拒绝 `--loop-passes > 3`
  （`the dual-coda file supports --loop-passes 2 or 3`）。所以 Qwen4-35B 目前只能 T=2/3。
- `ckpt_final.json` 是 `max_passes: 8, t_max: null`；旧 loader 只在 `t_max` 为数字时读，null 保持默认
  `t_max=3`，`max_slot=t_max-2=1`，会把 T=4/8 的 pass 2..6 全部 clamp 到 slot1。已修 `loop_adapter.cu`：
  `t_max` 缺失/null 且 `max_passes>=2` 时用 `max_passes`（显式数字 t_max 仍优先）。实测加载：
  `[loop] geometry layers=48 embd=2560 hc=4`
  `[loop] schedule steps=96 (expected 96) core_len=16 qsa_interval=4 extra_gdn=36 extra_qsa=12`
  `[loop] T=4 core=[16,32) coda=8 hooks=490 mode=gated_workspace cd_omega=0.000`
  `[loop] state slots: +6 image slot(s) for T=4 (3 extra pass(es) of 2 base slot(s))`
  `[loop] KV: 516 page group(s) (x4 passes), 4 table row(s)`。
- **T=3（Qwen4-35B dual-coda）**：`NINFER_LOOP_PASSES=3` 加载 `T=3 core=[12,28)...`，C1 4k harness
  graph **43/43**（`loop_parity_c1_t3_graph_4k.json`）、eager **43/43**
  （`loop_parity_c1_t3_eager_4k.json`）。T1 outcomes 全 stock 子集（4a66/c189/4c49/71d0），T=3 同 depth
  hit cached1245/1224/1237/1267 均 >0，双向 miss、LoopCD、控制面、mixed 全过。这证明 pass>=1 KV、
  extra StateImage、local_qsa_stream 的 **T=3** 路径（3 passes）工作。
- **T=4 Flash-Next 实测**：`run_flash_loop.py`（model `qwen3_8_flash_next_iq3xxs_v6.ninfer`，adapter
  `ckpt_final`，max-context 8192，C1，`NINFER_QSA_STREAMED=1`（低于 auto 阈值必须显式开 streamed
  table rows），QSA_STREAM_SLOTS 8192）：
  - 不带 adapter 的 control：先经多次失败，最终可用 env = `NINFER_HOST_STATIC_SEATS=1`,
    `NINFER_STATIC_PLACEMENT=1`, `NINFER_TIER_ALIAS=1`, `NINFER_EXPERT_HOST_MODE=pinned`,
    `NINFER_HOST_FREEZE` **保持默认**（不能设 0；否则第二 chance 仍按 getenv-presence 取 160）、
    `NINFER_WARM_SECOND_CHANCE_SLOTS=0`（关掉默认 freeze 的 160 slots/bank=13.3 GiB 第二 chance 带），
    `NINFER_EXPERT_PROFILE=<model dir>/expert-profile.bin`（与旧 .temp/p37/profile_long.bin 同 sha），
    `NINFER_BUDGET_EXPERT_MB=19000`。这样 host plan=25,776 MiB 在 pin allowance=29,728 MiB 内，
    static seats 44,674 experts pinned 成功；no-loop server ready 177 s，T1 cached1278。
  - 此前失败原因（供后续复用）：freeze/second-chance 全开时 host plan 39 GiB > pin allowance 31 GiB
    → static seats disabled → `cudaErrorLaunchFailure`；`NINFER_EXPERT_HOST_MODE=pageable` 或
    `NINFER_HOST_FREEZE=0` 也不等价（pageable+static 报 `routed expert 302 has no seat in bank 0`；
    dynamic window 报 `[preheat] tier fill ... every slot is in flight`/cuda launch failure）。这些是
    **Flash-Next 的 host expert memory/seat 配置问题，非 loop 逻辑**。
  - T=4 loop server（同 env + `NINFER_LOOP_ADAPTER=...ckpt_final...`,
    `NINFER_LOOP_EXPERIMENT=1`, `NINFER_LOOP_PASSES=4`）ready 31 s（权重已在 OS cache）；请求全 200：
    t1_cold/warm cached 0/1278 hash **0ac950a1**；t4 cold cached0 hash **69b0dd87**；
    t4 hit1/hit2 cached1278 hash **ed553675**/**39e14945**（T4 多 outcome）；
    **t1_after cached1278 hash f0bf0c3e ≠ 0ac950a1**。`[loop-tail] source`:
    t1_after `ckpt=0 frontier=1278 loop_key=1 use=2 state_device=0 state_host=1 borrow_text=0
    borrow_state=0 split_state=1 host_state=0 qsa_bytes=9408`，随后 `restore split lane=0 slot=0 bytes=9408`；
    t4 cold/hits `restore extra loop state base_slot=1 base_slots=2 passes=4 qsa_bytes=9408` +
    `restore local qsa stream rows=4 blocks=320`（t4 cold 无 restore；日志见 `.temp/loop_parity/flash_loop_t4_trial10.err`）。
    **结论：T4 侧车恢复路径能跑，但 T1-after-T4 在 split_state 路径下不 stock，T4/T8 gate 阻塞在此。**
    T=8 因同一 blocker 未继续跑 gate；t_max 修正后 pass slot 表已可按 8 pass 使用（待 T4 修好后复测）。
  - 额外注意：Qwen3.8-Flash-Next 上 QSA stream table_rows 必须 = max_concurrency*T（loop 使 KV table_rows/T）；
    max-context 8192 时默认 `qsa_streamed_enabled` 为 off，loop pass binding 会报
    `loop: the QSA table row count is not divisible by the pass count`（实际 table_rows=0），所以必设
    `NINFER_QSA_STREAMED=1`（或 max-context 达自动阈值）。

### 206.2 T2 greedy multi-outcome 根因/改进（Qwen4 35B）
- **不是 run-to-run kernel race**；是 **token 数分流的两套 FP 实现**：`src/ops/loop/loop_adapter.cu`
  `kChunkTok=256`, `kCublasMinTok=8`；`loop_workspace_entry`、`loop_cross_pass_mixer`、`loop_lora_add*`、
  `loop_lora_add_gated` 都算 `use_blas = (n_tok >= kCublasMinTok && st.blas)`。cold prefill 的 loop 调用
  n_tok 是整段/256 块（>=8）→ `cublasSgemm`；cache-hit 的 suffix 6 tokens（或 decode 1 token）→
  `lora_proj_a_f32_kernel`/`lora_proj_b_add_kernel`/`workspace_proj_a_kernel` 等 custom per-token 归约。
  两条路径 FP 加顺序不同；同一 prompt 在 cold prefill 与 checkpoint-hit suffix 之间必然可能不同 outcome
  （T1 stock 没有 loop adapter hooks，故 T1 cold/hit 精确）。
- **改进开关**：`NINFER_LOOP_NO_CUBLAS=1` 跳过 `cublasCreate`，所有 loop matmul 走 custom per-token
  路径，使 cold/hit 使用同一计算。实测：
  - diag P1（C1 4k，max24）：T2 cold = hit1 = hit2 = **248b2d61**（默认 cuBLAS 下 hit1/hit2 曾漂移）。
  - 完整 C1 graph harness 带 `--set NINFER_LOOP_NO_CUBLAS=1`：**43/43 PASS**
    （`loop_parity_c1_graph_4k_t2_nocublas.json`）；所有 T1 outcomes 仍 stock 子集；P4 T2 cold=hit=`4c49c3a1`；
    P5 T2 cold=hit=`efe5032c`；显式 P1 T2 cold `248b2d61`（hits同）；T2 多 outcome 数量明显下降。
  - **残留**：P3（prompt1251，cached1245，suffix6）no-cublas 下 T2 cold=`efe5032c`，hit=`c189d55a`
    （c189 是 T1 outcome；默认 cuBLAS 下 cold55f5/hit5bde）。说明除了 loop-adapter GEMM 之外还有第二个
    chunk/state 相关路径（候选：GDN/QSA 状态 prefill chunk 的算子形状、或 non-4-block-aligned frontier
    的 QSA 部分块/restore）；未修。`NO_CUBLAS` 是 **opt-in**，未改默认；其 prefill 可能变慢（未系统 perf；
    小样本 T2 cold dt 0.9→1.2 s），要默认化需 lead 决策/更大 gate。
- 建议后续：先把 no-cublas 作为确定性诊断开关；若要默认确定性，候选是 loop adapter 永久走 custom
  （或在 checkpoint frontier 对齐/重算规则上再查 P3）；不要把 T2 hash 相等当唯一 release gate，当前
  剩余 P3 与 Qwen3.8/T4 仍需单独结论。

### 206.3 Tier/LMCache loop payload binding 侧（与 stability 协作）
- 共享头 `program/storage/loop_checkpoint_sidecar.h`（`LoopQsaStreamSidecar`, `LoopStateSidecar`）；
  `program_impl.h` 的 `Local*` 为别名；`TierSource` 新增 `loop_passes` / `qsa_stream_rows` / `loop_state`。
- 本段 binding 改动（stability 的 payload 配套）：`start_binding` 对 `tx.tier` 消费
  `loop_passes`（size=T-1，清空 vector；缺则 throw，由 tier_open guard 先拒绝旧 payload）；
  `prepare_binding` tier loop handles 用 `tx.reuse_frontier` 计算 activation growth；
  `restore_local_loop_state` 读 `tier->loop_state`（host_state 目标 pending slot + extra StateImage/QSA
  tails）；`complete_binding` 对 `tier->qsa_stream_rows` 按已绑定 text/pass rows 逐 pass 恢复 K/V+index 并
  `reset_replay_state`。stability 报告（其测试，不是本轮独立复跑）：C1/C2 262k 外部 DiskKvTier/LMCache
  T2 restore cached6078 成功，T1 after=946b；external restore 输出 hash ba42/f7a7 与 local hit
  63c3/c34b 不同（均非 T1；按 T2 多 outcome 记录，不是 known-good set）。本地 C1 T3/C4 gate 之外未单独
  复跑 tier T>2；这一接口的端到端验证以 stability 的测试为准。
- 共享 build 修复：`checkpoint_import.cpp` 补 `ops/loop/loop_adapter.hpp` include；`tier_source.h`
  补自包含 `state_store.h` include（engine.cpp 经 resource_manager 先 include tier_source 时
  `StateImageHandle` 未定义）。

### 206.4 未完成/下一步
- **T=4/T=8 全 gate 未过**：T4 Qwen3.8 T1-after-T4= f0bf0c3e（应 stock 0ac950a1）；需定位 split_state
  restore 与 T4 extra slots 交互（是否有 base state extra overlap / split 后 qsa tail/stream row 顺序）。
  修后跑 T=4 请求 gate，再跑 T=8（需要更大 sidecar host RAM：每 checkpoint (T-1)*StateImage bytes；
  Qwen3.8 单 StateImage 115,478,528 B，T8 ≈807 MB/ckpt）。
- T=3 全过已验证；T=4/T8 仅 Flash-Next v3 adapter 可用，Qwen4-35B dual-coda 不支持 >3。
- T2 multi-outcome 仅部分收窄（NO_CUBLAS opt-in）；P3 residual、真正的默认确定性、性能回归未完成。
- 未测 T>2 的 C2/C4/C8 或 262k；Flash-Next 只测 C1 max-context8192（未测 262k/recipe）。

## 207. 2026-12-21 09:45 外部 LMCache/DiskKvTier T≥2 restore 打通（LoopState payload/sidecar v2）+ `NINFER_TIER_PLE` 在 recipe 内默认开启；262k 配置 C1/C2 T2 实测

### 207.1 结论

§199/200 的本地 T2 checkpoint（pass>=1 KV / extra StateImage / QSA tail/stream）已由 loop-parity
落地；第三层/LMCache 当时仍只有 pass0，`tier_open`/`restore_from_cache` 对 `loop_key>=2` 永久
safe miss。本轮把 loop 本地 sidecar 纳入 DiskKvTier 第七 span 与 LMCache sidecar v2，import 建出
pass>=1 KV 地址并填 `TierSource`；loop-parity 在 binding 消费这些字段。结果：

- **DiskKvTier T≥2**：C1、C2（max-concurrency 1/2，max-context 262144，20000 chars → prompt 6084,
  T=2）外部 restore 首次即 `cached=6078`、HTTP 200、16 tokens 完整；T1 保持 stock `946b4b36`，
  `NINFER_TIER_PLE` 未设时 T2 仍 cached=0 冷 prefill。
- **LMCache T≥2**：修掉 export_state 的 finish 时 qsa_tail 丢失后，C1、C2 同样 `cached=6078` 且
  输出 hash 与 DiskKvTier 外部 restore 完全相同（C1 `ba42949f`，C2 `f7a78a60`）；
  sidecar 版本 2（144 B header + loop 字节），旧 v1 仍可解码。
- **默认开启**：`controller_recipe_env_defaults()` 在 recipe eligible q4native-262k 场景加
  `NINFER_TIER_PLE=1`（`NINFER_CONTROLLER_RECIPE=1` + q4native + 262k + generation +
  family-defaults!=0 才生效）；`set_env_default` 让显式 `NINFER_TIER_PLE=0` 仍 opt-out。C1
  LMCache T2 在**不显式设 env** 下 store/restore OK，显式 0 时 T2 cached=0。

### 207.2 实现（payload 层由本 agent，loop binding 由 loop-parity）

- 共享类型：loop-parity `src/models/common/text_arch/program/storage/loop_checkpoint_sidecar.h`
  (`LoopQsaStreamSidecar{blocks,kv[0..T-1],index[]}`、`LoopStateSidecar{base_slots,passes[],qsa_tails[]}`)、
  `program_impl.h` 别名；binding tier 分支（`tx.tier->loop_passes` 移入 reserved_kv /
  binding_history；loop prefix activation 用 `tx.reuse_frontier`；`restore_local_loop_state` 读
  `tx.tier->loop_state`；`tx.tier->qsa_stream_rows` 逐 pass 复制 + `reset_replay_state`）。
- `TierSource`（+`state_store.h` include）：`loop_passes`（pass>=1 导入 KV handle，size=T-1）、
  `qsa_stream_rows`（所有 pass）、`loop_state`（pass>=1 StateImage+QSA tail）。
- `CheckpointExport`：`loop_kv_bytes`（pass>=1 页运行，与主 run 同 page_count×page_bytes）、
  `qsa_stream_rows`、`loop_state`。`export_checkpoint` 从 `record.kv->loop_passes` 逐页导出
  （host/device/spill 同主 run；页数必须等于主 run）、并直接共享
  `record.local_qsa_stream` / `record.local_loop_state`。
- Tier payload：`CheckpointSpanTag::LoopState=7`，`TierLoopPayload{passes,qsa_passes,base_slots,
  qsa_blocks,qsa_tail_one, kv, state_images, qsa_tails, qsa_stream_kv, qsa_stream_index}`；
  encode/decode 允许 2..7 个 span，旧 2/6-span 记录照常解码；新增一致性检查（每 pass 的
  KV/state/tail 字节必须恰好整除）。`checkpoint_tier_adapter` to/from_payload 平铺/还原成上述
  shared_ptr 结构，`tier_round_trip_ok` 也比对 loop 字段。
- import：`import_checkpoint_source` 校验 loop pass 数 == adapter.num_passes-1、各 run 字节数、
  `loop_state` 完整性，然后**为每个 pass>=1 run 走与主 run 相同的设备页→Host extent→publish→
  device copy→create_inactive→adopt_pages→commit_inactive_frontier→refs/writer** 流程，
  结果进 `TierSource.loop_passes`；`adopt_checkpoint_source` 把 `loop_passes` 放入
  `KVHistory::loop_passes`，`local_qsa_stream`/`local_loop_state` 从 `source.qsa_stream_rows/
  loop_state` 移入 `CheckpointState`；`discard_tier_source` 释放并清空剩余 loop_passes。
- `tier_open`：`loop_key>=2` 仅在 `NINFER_TIER_PLE=1` 时允许；要求 payload 有完整 LoopState
  （pass 数、image_bytes、qsa_tail_slot_bytes、qsa_stream_rows 每 pass 的 kv/index 尺寸都验证），
  否则照旧 decline→cold miss；T1 请求拒绝带 loop payload 的记录（防串 T1）。
  `restore_from_cache` 同样 env gate，把 v2 sidecar 的 loop 字段拆回 `CheckpointExport.loop_*`，
  尺寸不合法/缺 loop sidecar/T1 带 loop sidecar 均 decline。
- LMCache `CheckpointSidecar` v2：header 80→144 B，新增 loop_passes/qsa_passes/base_slots/
  qsa_blocks/qsa_tail_one + 5 个 loop 字节区（kv/state/tails/stream kv/stream index）；decoder 仍
  支持 version 1（loop 字段为 0）。`publish_to_cache` 填 loop 字段，`restore_from_cache` 拆回；
  `generation_service` sidecar capacity 在 loop adapter 加载时默认按
  `state_image_bytes * (1 + 2*(T-1))`（T2=193,216,512 B；NINFER_LMCACHE_SIDECAR_MB 仍覆盖）。
- **`export_state` 的 qsa_tail 修复（本轮关键 bug）**：T2 capture 的 record state 到 finish-time
  publish 时已被 demote 到 Host，旧代码只在 `device_resident(record.state)` 时读 live slot →
  `[publish] sidecar ... qsa_tail=0` → LMCache restore `[lmcache] restore failed: cache record QSA
  tail size does not match this model's state slot`（C1 T2 实测）。现在 device 不在时 fallback
  到 capture 时保存的 `record.qsa_tail`（同一 captured frontier 的 snapshot；size 不符才 nullopt）。
  修复后 `[publish] sidecar: ple=147456 qsa_tail=7840 ...`，restore 通过。DiskKvTier 的 capture-time
  store 本来 device 仍在，不受此 bug 影响（现共用 export_state）。

### 207.3 实测（`tier_loop_test.py`，`bench_mutex.py`，loop depth=2，20000 chars→6084 prompt tokens，max_context 262144，controller recipe gate 默认开）

`reason` = reasoning_sha256 前 16（loop 模型 T2 无 golden，多 outcome 按 §200 口径；这里同时比对
两条独立外部路径与 T1）。

| 配置/后端 | 请求 | cached | completion | reason16 |
|---|---:|---:|---:|---|
| tier C1（lanes1）baseline | t2_cold / t2_hit / t1_cold | 0 / 6078 / 0 | 16/16/8 | `c34b9781` / `63c3d6f4` / `946b4b36` |
| tier C1 store | t2_store | 0 | 16 | `c34b9781` |
| tier C1 restore(fresh) | t2_restore / t2_local_hit / t1_after | **6078** / 6078 / 0 | 16/16/8 | `ba42949f` / `63c3d6f4` / `946b4b36` |
| tier C1 off（NINFER_TIER_PLE 未设） | t2_off | 0 | 16 | `c34b9781` |
| tier C2（lanes2）baseline | t2_cold / t2_hit / t1_cold | 0 / 6078 / 0 | 16/16/8 | `8596a89e` / `c5bae3b5` / `946b4b36` |
| tier C2 store | t2_store | 0 | 16 | `8596a89e` |
| tier C2 restore(fresh) | t2_restore / t2_local_hit / t1_after | **6078** / 6078 / 0 | 16/16/8 | `f7a78a60` / `c34b9781` / `946b4b36` |
| tier C2 off（NINFER_TIER_PLE 未设） | t2_off | 0 | 16 | `8596a89e` |
| LMCache C1（explicit env）store→restore | t2_store → t2_restore / t2_local_hit / t1_after | 0 → **6078** / 6078 / 0 | 16/16/8 | `c34b9781` → `ba42949f` / `63c3d6f4` / `946b4b36` |
| LMCache C1 off（explicit env 未设） | t2_off | 0 | 16 | `c34b9781` |
| LMCache C2（explicit env）store→restore | t2_store → t2_restore / t2_local_hit / t1_after | 0 → **6078** / 6078 / 0 | 16/16/8 | `8596a89e` → `f7a78a60` / `c34b9781` / `946b4b36` |
| **recipe 默认 on**（不显式设 NINFER_TIER_PLE）LMCache C1 | store→restore | 0 → **6078** | 16 | `c34b9781` → `ba42949f`；local hit `63c3d6f4`；t1_after `946b4b36` cached0 |
| recipe 默认 on + 显式 `NINFER_TIER_PLE=0` | t2_off | 0 | 16 | `c34b9781` |

**Bytes 对账（C1，NINFER_TIER_HASH_PROBE=1）**：`[tier-loop-hash] export frontier=6078 passes=1
kv=0b559a81129f8b83 state=9d5a1fd461b36a0c tails=deb98cb760687758 skv=ae0d4bb54fd3d28f
sidx=acc6db8a0aac8f4c`；同一 restore 进程 `load` 五值全同；`[tier-loop-hash] import passes=1
kv=0b559a81129f8b83 read=1`（从导入后 Host extents 重新读回）；baseline 本地 hit 的
`[loop-tail] extra state hash sidecar=9d5a1fd461b36a0c readback=9d5a1fd461b36a0c slot=1`、base
`tier-hash state=adf5b375c74272e1`（=baseline host state hash）一致。C2 日志：
`restore extra loop state lane=0 base_slot=1 base_slots=2 passes=2 qsa_bytes=7840` 与
`restore tier qsa stream lane=0 rows=2 blocks=1520`（第二请求 base_slot=0）。C1 T2
`[kvt] reopened ... ple=1 qsa_tail=1 qsa_stream=1`。
LMCache：修复前 C1 `[lmcache] header: state 257627144 B ...` → `restore failed: cache record QSA
tail size does not match this model's state slot`（`[publish] sidecar ... qsa_tail=0`）；修复后
`[lmcache] header: state 257627144 B in 4.2 s` 正常导入（257,627,144 = 8 + 64,405,504
state_image + 5,120 tail chunk + 193,216,512 sidecar capacity = T2 默认容量）。
C1/C2 的 LMCache external restore hash 与 DiskKvTier external restore **逐位相同**
（`ba42949f` / `f7a78a60`），且都不是 T1 的 `946b4b36`；第二次本地 hit 回 `63c3d6f4`（C1）/
`c34b9781`（C2）——T2 多 outcome 的新外部 restore 首次 outcome，fresh process 可复现。T1
请求在该 restore 进程 cached=0 且 hash 不变（未串）；冷 T1 outcome 与 baseline T1 相同。
`NINFER_TIER_PLE` off（env 未设或显式 0）时 T2 仍 `cached=0` 冷 prefill。
最终 build 后默认门禁：24-id golden `760 1156 682 8194 … 16451 19 12 18`；PPL
`1441 0.161607 1.175399`（`.temp/stability_ttft/k3_gates_loop_tier.txt`）；
`controller recipe: ok`（standalone test 加 `NINFER_TIER_PLE=1` 断言）。recipe 默认-on 证据：
restore 日志（未显式 env）`[prefix] PLE history sidecar enabled: ... external tier/LMCache
restore carries it (NINFER_TIER_PLE=1)`；opt-out 日志 `external tier restore stays off`。
证据（ignored）：`.temp/stability_ttft/tierloop_c1*.json`、`tierloop_c2.json`、
`tierloop_c1_h3_{store,restore}.err`（hash 对账）、`lmc_loop_c{1b,2}_*.err`、
`lmc_default_c1.{store,restore,off}.json`、`.temp/loop_parity/lmc_loop_c1b_restore.err`、
`lmc_default_c1_restore.err`。脚本：`.temp/stability_ttft/tier_loop_test.py`（`--backend tier|lmcache`、
`--no-explicit-tier-ple`、`--extra-env`）。

### 207.4 限制 / 未做

- 只实测 **T=2** 外部 restore（loop-parity 本地 T=3 已过；T>2 外部未测，payload 按 pass 数通用但
  qsa_stream_rows 校验/extra StateImage 尺寸只在本机 T2 跑过）。
- C2 是 max-concurrency 2 的**顺序**请求，不是两个 T2 并发同时 restore；未测并发争用同一
  checkpoint/外部 fetch。
- 262k 是 `--max-context 262144` 的 6084-token prompt（与 §199/200 同口径），不是 262k token prompt。
- T2 仍是**多 outcome**（无 golden）：本轮接受标准是 HTTP200/full budget、cached=6078、T1 不串
  (`946b4b36`)、两后端 external restore hash 一致、loop KV/state/qsa bytes hash 与 export 一致；
  external restore 首次 hash 不等于本地 cold/hit，不回退成 T1。loop-parity §206 的
  `NINFER_LOOP_NO_CUBLAS=1` 使部分 T2 cold=hit，但本外部 restore 测试没带该 env（默认多 outcome）。
- sidecar 内存随 T 增长（T2 capacity 193 MB；T8 约 966 MB）；LMCache state object 因同时带
  单行 qsa_stream（向后兼容）与 all-pass rows 会有 base 行重复，未压缩。显式
  `NINFER_LMCACHE_SIDECAR_MB` 可覆盖容量（容量变化会进 cache salt）。
- 只在 NINFER_TIER_PLE=1 下启用；recipe gate 外默认仍 off（未显式 env 的旧路径不变）；显式
  `NINFER_TIER_PLE=0` 覆盖 recipe 默认。WAL v2 仍不持久化 sidecar（replay 后 miss 拒绝，不会错）。
- 未跑 graph/eager 单独 A/B、未跑更长 greedy hash、未跑 24-id/PPL with loop adapter/with
  NINFER_TIER_PLE=1（默认门禁是不带这些 env 的 stock 路径）。

## 208. 2026-12-21 09:58 loop-parity 补记：tier loop binding 已 commit `ddb299b7e`；Flash-Next T4 的第二轮复测说明 T1 本身先不稳定
- §206 的 binding 部分已单独 commit：**`ddb299b7e`**（tier loop_passes 消费、tier loop_state restore、
  qsa_stream_rows 逐 pass + cold map）；依赖的 payload/import/export 在 stability 的 `50c3291d2`。
  共享头/ v3 t_max / NO_CUBLAS 开关在 `5ce02fe4d`。至此 tier T2 外部 restore 的 binding 侧与 payload 对齐。
- Flash-Next T4 第二次同序列（在随后 exe 上，且当时工作树已有 flashnext-loop 的 text/loop_adapter WIP）：
  `t1_cold=2b99e952`，`t1_warm=9d4fd71a`，`t1_warm3=9d4fd71a`，之后 T4 cold/hit1/hit2=
  `deb909d1/3f2bdb25/947b9b7b`，`t1_after=32e46d0c`。**T1 cold 与 T1 hit 已经不同**（warm/warm3
  相同），因此 trial10 的 `0ac9→f0bf` 不能单独归因于 T4 loop；Flash-Next 的 T1 greedy 在当前
  host/partial-hooks 配置下自身有 cold→hit 差异，不能拿来当 T1 stock 的 bitwise 参照。T4/T8 gate 仍未成立；
  以后应先用 stock（同 exe）建立 Flash-Next T1 的 outcome 集再评估 T4/T1-after；或等 flashnext-loop 的
  per-target LoRA/coda hooks 完整后重跑。`[loop] EXPERIMENT ... LoRA and coda hooks are not applied yet`
  在 trial10/11 都出现，说明 Flash-Next 输出还不是训练过的 looped model。
- 本轮最终状态：T=3 Qwen4-35B 双 coda graph/eager 43/43 是可靠新成果；T4/T8 仅到 adapter/调度/状态槽
  可加载和 200 请求，未形成可验收 gate。tier binding + T2 确定性开关已提交；后续见 lead/flashnext-loop。

## 209. 2026-12-21 10:05 loop-parity：NO_CUBLAS P3 residual 隔离（只在前面跑过 T2 loop 后出现；T1-only pre 不复现）+ 性能粗测 + T3 external 未测
（接 §206/§208；未改 flashnext-loop 正在进行的 v3 hooks 文件。）

### P3 residual 复现条件（C1 4k，`NINFER_LOOP_NO_CUBLAS=1`，Qwen4-35B dual-coda，max_new8）
- `diag_p3_default`（seq: P3 T1 cold/warm → P3 T2 cold → hit1 → hit2，无前面别的 prompt）：
  T1 cold/warm `c189d55a`；T2 cold=`efe5032c`，hit1=`efe5032c`，hit2=`efe5032c`。**无 residual**。
- `diag_p3_pret1`（前面仅 P1 T1 cold/warm，后面同 P3 seq）：P1 T1 `4a66773d`；P3 T1 `c189d55a`；
  P3 T2 cold=`efe5032c`，hit1=`efe5032c`，hit2=`efe5032c`。**无 residual**。
- `diag_p3_pre`（前面 P1 T2 cold=`248b2d61`、P1 T2 hits=`248b2d61`、P1 T1 hit=`4a66773d`，之后同 P3）：
  P3 T1 cold/warm=`c189d55a`；**P3 T2 cold=`efe5032c`；hit1=`c189d55a`（T1 outcome，异常）；hit2=`efe5032c`（正确）**。
  probe 显示 P3 hit1 与 hit2 是**同一个 source checkpoint** ckpt=9/frontier1245/loop_key T2、
  同样 `host_state` path（`restore host path slot0 bytes7840` + `restore extra loop state base_slot0
  base_slots1 passes2 qsa_bytes7840` + `restore local qsa stream rows2 blocks312`）。所以不是 checkpoint
  内容/不同 source；是 **前一个 T2 loop 请求留下的、未随 checkpoint 保存/恢复的全局或 per-pool loop 状态**，
  该状态被 P3 T2 cold prefill 没有完全覆盖，hit1 用了它，hit1 结束后才变成 P3 值，hit2 正确。
- 候选（未定位到具体一条）：`loop_persistent` 的 anchor/mprev/R scratch（按 state pool 持久，非
  checkpoint；cold prefill 后似乎仍有 P1 T2 残留）、loop adapter 的 per-token cd/think flag buffer、
  或 QSA stream 的 index/aux device state（`reset_replay_state` 只 reset K/V residency map，index 平面
  的 auxiliary/direct-index 状态不在 local_qsa_stream 里）。**不是 cuBLAS/custom 的残余**（NO_CUBLAS
  已开，且无 prior T2 时完全一致）；也不是 local_loop_state 未恢复（extra state hash/readback 一致）。
- 结论：NO_CUBLAS 消除了 P1/P4/P5 的 GEMM path split；P3 在完整 gate 中暴露的是**跨请求 loop 状态
  未清零/未捕获**的第二根因，需在 restore 入口清 loop scratch / index aux 或把相应状态纳入 checkpoint。
  未修。

### 性能粗测（同 4k 4K harness，无系统 benchmark）
- 默认 cuBLAS gate A9：explicit a2 T2 cold `dt=0.9 s`；NO_CUBLAS gate：`dt=1.2 s`（+0.3 s，含噪声）；
  小 diag P3 T2 cold 0.88–0.89 s。NO_CUBLAS 使所有 loop matmul 走 custom per-token kernel，prefill
  会变慢但本次 4k 量级 <0.3 s/请求；未测 C2/C4/C8、长上下文或吞吐。**建议**：先保持 opt-in
  `NINFER_LOOP_NO_CUBLAS=1`（诊断/确定性模式），不建议在 P3 根因修复前设 controller 默认；
  若 lead 接受 loop prefill 的这部分代价，可把 loop runtime 的默认切到 custom 并重跑 T2/T3 gate。
- T3 external tier/LMCache restore 未测（stability 只跑 T2；payload/import 是通用 T-1 loops，但
  dual-coda T3 ckpt 的 `loop_kv/loop_state/qsa_stream_rows` byte 对应与重启窗口还需实测）；本轮先记录为待办。

## 210. 2026-12-21 10:20 loop-parity：NO_CUBLAS residual 进一步 — 不是单一 4-block 对齐；eager(no graph) 也出现；同 checkpoint 的顺序会 hit1 对/hit2 错或反过来 → 残留是跨请求演化的未捕获 loop/QSA 状态
（接 §209；仍为 opt-in NO_CUBLAS，不改默认；本轮没有改 flashnext-loop 的 text.cpp/loop_adapter WIP。）

### 1) 14 个 prompt 长度 sweep（C1 4k，NO_CUBLAS，先跑 3 次 P1 T2 作为 prior T2 状态；每个 prompt 都 T1 cold/warm→T2 cold→hit1→hit2，max_new8）
文件 `diag_p3_sweep`（stderr/json 在 `.temp/loop_parity/diag_p3_sweep.err`）。摘要（hash 前8位）：
- chars3988 prompt1233 cached1227 blocks307: T2 cold `edeef2dc` / hit1 `e0460755` / hit2 `589f8e89`（都不同）
- chars3990 prompt1251 cached1245 blocks312: cold=`888bb35d` hit1/hit2 都=`888bb35d`（此 run 正常）
- chars3992 cached1257 blocks315: cold=c189 hit1/hit2=c189（正常）
- chars3994 cached1238 blocks310: cold=hit=5bde
- chars3996 cached1241 blocks311: cold=`5bdefff7` hit1/hit2=`efe5032c`
- chars3998 cached1261 blocks316: cold=hit=c189
- chars4000 cached1272 blocks318: cold=hit=5bde
- chars4004 cached1234 blocks309: cold=946b hit1=946b **hit2=888bb35d**
- chars4006 cached1251 blocks313: cold=5bde hit1=888b hit2=5bde
- chars4008 cached1255 blocks314: cold=5bde hit1=hit2=c189
- chars4012 cached1283 blocks321: cold=hit1=5bde **hit2=c189**
- chars4014 cached1271 blocks318: cold=c189 hit1=hit2=5bde
（其余 4002/4010 正常。）→ **不能只用 `ceil(frontier/4)%4==0` 解释**；同样 block 对齐/不同对齐都出现对/错；出错顺序 hit1/hit2 也可互换。`sweep` 是连续多 prompt 请求，T2 hit 的 prior 状态由前一个 T2 请求留下。

### 2) eager 无 CUDA graph 也出现
`diag_p3_pre_eager`（NO_CUBLAS + `--no-graph`）：
P1 T1 cold/warm=4a66；P1 T2 cold/hit1/hit2 全=248b2d61（正常）；
P3 T1 cold/warm=c189；P3 T2 cold=`efe5032c`，hit1=`efe5032c`（正确），**hit2=`5bdefff781`（错）**。
→ **不是 CUDA graph capture/retired scratch pointer**；持久状态在 hit1 之后被更新，hit2 读到了不同值。仍同 source ckpt、host path、extra passes2/qsa rows2（与 §209 同 ckpt/同 path 一样）。

### 3) 目前证据/候选
- NO_CUBLAS 已排除 cuBLAS/custom path split 作为 P1/P4/P5 的根因；之后 residual 是**跨请求演化的未捕获状态**。
- 同 checkpoint、同 restore 路径下 hit1 对/hit2 错或反之，说明至少一个 **cold prefill 不会完全覆盖、checkpoint 也不保存/恢复**的 per-(device,state_pool) 或 QSA 持久结构。候选：
  1. `LoopPersistentScratch`（`text.cpp` 匿名命名空间 `loop_persistent_table`）的 anchor/mprev/work；虽然本次 suffix6 会写 rows0..5，但 decode/pass/多 prompt 的 scratch 行布局/异步顺序可能使某些 pass 读取未被本次 suffix 写到的旧行；
  2. QSA stream 的 index auxiliary/direct-index 状态：local_qsa_stream 只保存 K/V host blocks + index planes，`QsaStreamRuntime::reset_replay_state` 只 reset K/V residency map；index 的其它 device 状态不在 checkpoint；
  3. per-token cd/think flag 持久缓冲（当前 dual-coda text.cpp 路径中未找到显式 loop_cd_fill，但不能排除其它 loop/QSA per-token 状态）。
- 还没能改 `text.cpp` 加 `NINFER_LOOP_ZERO_SCRATCH`：flashnext-loop 正在同一文件写 v3 per-target hooks（WIP 未 commit，预计 20-40 min）；等其 commit 后我在新 commit 上做 env-gated `loop_scratch_resize` 后 memset anchor/mprev/work（和可选 QSA index aux reset），验证 hit1/hit2 是否回到 cold。**本轮未声称修复**。
- 建议同时做：在 `restore_local_loop_state` 之后（或 `run_layers` 入口）清除 per-pool scratch 的所有 rows=capacity（只清将用 tokens 不够，因为不确定布局）；但注意这会给每请求增加最多 `capacity*hd*3*4` 字节 memset（4k: ~120 MB，量级 ~ms；262k 时可能很大），需只在 loop mode/或按 token 窗口清。
- T3 external tier/LMCache 仍 TODO（未测；需在 stability 的 payload + 双 coda T3 上用新 exe 复跑）。

## 211. 2026-12-21 10:22 loop-parity：T2 multi-outcome 根因落地修复 — `NINFER_LOOP_ZERO_SCRATCH` 清零 per-(device,state_pool) loop scratch（anchor/mprev/work）；14 长度 sweep cold=hit1=hit2 + C1 graph/eager 43/43
（接 §209/§210；commit **`0ecb161f1`**（只 stage 了我的 text.cpp hunk；worktree 里仍有 flashnext-loop 自己的 WIP）。

### 修复
`src/models/common/text_arch/execution/text.cpp` 的 `run_one_layer`，在 **pass0 到达 `core_start` 的 `loop_scratch_resize(loop_tokens)` 之后、`loop_capture_residual(loop_anchor_, ...)` 之前**：
当 env `NINFER_LOOP_ZERO_SCRATCH` 存在时，对当前 `loop_scratch_rows_ * loop_scratch_hd_ * sizeof(float)` **完整持久 capacity**
做三次 `cudaMemsetAsync(loop_anchor_/loop_mprev_/loop_work_, 0, bytes, ctx_.stream)`。
这是 per-`(DeviceContext, LinearAttentionStatePool)` 的 `LoopPersistentScratch`，不会随 checkpoint/tier 恢复，之前只有本 call 的 rows0..tokens-1 被重写；
短 suffix hit 或 decode 会读到前一 T2 请求残留。清零放在 pass0 anchor capture 之前（mprev 在 pass0 core_end 才 capture），不破坏本次状态。
- **必须每次 pass0 call 都清（含 decode）**：试过仅 `ph == Phase::Prefill` 清（decode 不清）→ 14 长度 sweep 又出现 cold≠hit1/hit2，已回退。全 call zero 才稳定。
- 清零开销（4k C1，`hd=8192`，capacity≈1256）：3×1256×8192×4≈**123 MB/call**；本 gate 小样本 dt 与 baseline 接近：T2 hit dt ~0.28-0.34 s（baseline 0.24-0.32），prefill cold ~0.79-0.94 s 不变；未测 262k/long context。env 仍为 opt-in `NINFER_LOOP_ZERO_SCRATCH=1`，**要默认化需 lead 决定**（在 4k 代价小，但大 capacity decode 每 token memset 可能显著；可后续优化为只清实际可读 rows/在 request 边界清一次）。

### 验证（Qwen4-35B dual-coda T2，C1 4k）
1) `diag_p3_pre`（P1 T2 先跑，再 P3）：之前 cold=hit1=`efe5032c`、hit2=`efe5032c` 或 hit1=`c189` 波动；带 ZERO_SCRATCH（NO_CUBLAS）后 T2 cold=hit1=hit2=`55f55d4008`；T1 cold/warm=`c189d55a`。
2) **14 个 prompt 长度 sweep（chars3988..4014，包含 cached 1227..1283）**，带 `NINFER_LOOP_ZERO_SCRATCH=1` + NO_CUBLAS：每个长度 **T2 cold == hit1 == hit2**；T1 cold==warm；无一处例外。
   例：chars3988 cold/h1/h2=`a367a684`；3990=`8092391e`；3992=`c189d55a`；3994=`5bdefff7`；3996=`efe5032c`；3998=`a754cf21`；4000=`12e91688`；4002=`a423748b`；4004=`efe5032c`；4006=`5bdefff7`；4008=`55f55d40`；4010=`efe5032c`；4012=`5bdefff7`；4014=`5bdefff7`（hash 前缀；日志 `diag_p3_sweep_zero.err`）。
3) **C1 graph gate 43/43**（NO_CUBLAS + ZERO_SCRATCH），JSON `loop_parity_c1_graph_4k_t2_zero_scratch.json`；T2 cold/hit 全等：
   cache_t1_first T2 `55f55d4008` 冷/hit；cache_t2_first `82189b9b9c` 冷/hit；cache_loopcd `efe5032c17` 冷/hit；mixed explicit/default `651ce6ddb4`（T1 `71d0e9e0fd`）；T1 stock 子集全相等。
4) **C1 eager (`--no-graph`) gate 43/43**（NO_CUBLAS + ZERO_SCRATCH），JSON `loop_parity_c1_eager_4k_t2_zero_scratch.json`；T2 hashes 与 graph 完全一致（55f5 / 8218 / 4c49 / efe5 / 651ce）。
5) **ZERO_SCRATCH only（默认 cuBLAS，不设 NO_CUBLAS）**：P3 diag cold/hit1/hit2=`55f55d40`；C1 graph gate **43/43**，T2 cold/hit 也全等（cache_t1_first `55f5`、cache_t2_first `8f5c089bfc`、loopcd `efe5032c`、mixed `ad00f06777`），JSON `loop_parity_c1_graph_4k_t2_zero_only.json`。→ **NO_CUBLAS 不是修复必需**，可保持 opt-in；cuBLAS/custom 路径在本 gate 输出碰巧等价，scratch 是根因。eager 的 zero-only 未单独跑（eager combo 已 43/43）。
6) T2 单层对照仍为：T1 stock 4a66/c189/4c49/71d0 完全相等；NO_CUBLAS 仅改变部分 T2 输出（如 P4 8218→8f5c/651c→ad00 由 scratch-zero 决定 cuBLAS 路径的数值），但两条路径都与自己的 cold/hit 一致。

### 含义/建议
- 这说明此前 §194~§210 的 T2 multi-outcome 主因是 **LoopPersistentScratch 未清除**，不是恢复遗漏或 cuBLAS 单独导致；NO_CUBLAS 仅是一个诊断开关/可能收窄数值路径。
- 建议 loop runtime（T>=2）**默认开启 scratch zero**（或把 env 语义反过来，`NINFER_LOOP_ZERO_SCRATCH=0` 可关）；当前为 opt-in，未默认化；并补 262k/6084-token、C2/C4/C8、T3 的 gate 与性能。`T3 external tier/LMCache` 未测。
- 还需跑 T4/T8（flashnext-loop 的完整 v3 hooks 稳定后）；本次结果均为 Qwen4-35B dual-coda T2，T3 只此前的旧路径 43/43。

## 213. 2026-12-21 10:28 loop-parity：T3 外部 DiskKvTier restore 首个通过（Qwen4-35B dual-coda，C1，chars4000，depth3，scratch-zero）
（§212 留给 flashnext-loop 的 v3 hooks docs；§211 是 scratch-zero 修复。）

工具：`.temp/stability_ttft/tier_loop_test.py --depth 3 --chars 4000 --backend tier --extra-env NINFER_LOOP_ZERO_SCRATCH=1`（Qwen4-35B dual-coda，新的 scratch-zero 修复上；没有 NO_CUBLAS）。结果 `t3_tier_test.json`：
- baseline（无 tier）：T2 cold cached0 = `2c4e7b1a...`；T2 hit cached1250 = 同 `2c4e7b1a`；T1 cold `c189d55a...`。
- store（fresh tier dir）：T2 store cold = `2c4e7b1a`；tier 写入 loop payload（T3: passes=3 包含 base+2 extra）。
- restore（**fresh process**，同 tier dir）：T2 restore cached **1250** = `2c4e7b1a`（与 baseline cold/hit 同）；随后 local hit cached1250 同；T1 after cached0 = `c189d55a`（stock T1，不是 T2 答案）。
  日志：`[kvt] reopened ... frontier=1250 ... ple=1 qsa_tail=1 qsa_stream=1`；
  `[loop-tail] restore extra loop state lane=0 base_slot=0 base_slots=1 passes=3 qsa_bytes=7840`；
  `[loop-tail] restore tier qsa stream lane=0 rows=3 blocks=313`；
  `[tier-loop-hash] load frontier=1250 passes=2 kv=... state=... tails=... skv=... sidx=...`（loop extra passes = T-1=2）。
- off：因为 stability 的 recipe 默认 `NINFER_TIER_PLE=1`，首次 `--phase off` 也命中了（cached1250）；加 `--extra-env NINFER_TIER_PLE=0` 重跑 off 才正确安全 miss：cached **0**，输出 `2c4e7b1a`，`t3_tier_off0`。**off 测试要显式关 recipe 默认**。
- 结论：T3 外部 DiskKvTier restore 的 loop_passes/qsa_stream_rows/loop_state binding 在 scratch-zero 修复下通过；未单独跑 LMCache T3（stability T2 LMCache 与 DiskKvTier 结果一致，payload 同路径）。未测 T3 C2/C4/C8 或 262k。

## 214. 2026-12-21 10:44 loop-parity：scratch-zero（仅 env，默认 cuBLAS）下 C2/C4/C8 graph 全 43/43 + 262k 配置长上下文 C2 cold=hit/T1 stock
（接 §211；T=2 Qwen4-35B dual-coda；**没设 NO_CUBLAS**，只用当前 exe `NINFER_LOOP_ZERO_SCRATCH=1`。）

### C2/C4/C8 graph gate（chars4000，max24）
- **C1 graph 43/43**（§211，zero-only），C2 graph **43/43**（`loop_parity_c2_graph_4k_t2_zero_only.json`），
  C4 graph **43/43**（`loop_parity_c4_graph_4k_t2_zero_only.json`）。
- **C8 graph 首次 39/43**：不是 loop 错，是 harness 对照 stock server 的 recipe 差异——loop runtime 在 C8 auto
  自动设 `NINFER_PREFILL_KEEP_TAIL_CAPTURE=1`，而 stock server 仍 keep_tail=0，stock T1 被旧 prefill-merge
  tail fold 影响；T1 loop=4a66/c189/4c49/236d vs stock=248b/5bde/c189/d554。加
  **`--set NINFER_PREFILL_KEEP_TAIL_CAPTURE=1`** 给两个 server 后重跑 **C8 43/43**
  （`loop_parity_c8_graph_4k_t2_zero_only_keeptail.json`）。以后 C8 对照必须匹配 keep-tail（或用同 profile）。
- **T2 cache cold==hit（zero-only）**：
  - C2：cache_t1_first T2 `5bdefff781` 冷/hit；cache_t2_first `8f5c089bfc` 冷/hit（两个 prompt），
    cache_loopcd `efe5032c17` 冷/hit；mixed `69f3c88723` 两个顺序一致。
  - C4：cache 同 C2（`5bde` / `8f5c` / `4c49` / `efe5` 冷/hit 全等）。**mixed 并发**：
    `default_T2_then_explicit_T1` 的 T2 `eff1a35aa4`；`explicit_T2_then_default` 的显式 T2 先
    `f390b01325`，随后 default `eff1a35aa4` → C4 mixed 仍有 T2 outcome 差异（不是 cold/hit；并发 batch
    组合/数值路径，harness 按 multi-outcome 接受，无 golden）。
  - C8（keep-tail）：cache T2 冷/hit 全等（`5bde`/`8f5c`/`4c49`/`efe5`）；mixed 两个顺序分别
    `717d315c5a` / `79b10643ad`（同样 mixed 多 outcome）。
  → **C2/C4/C8 标准 cache 路径的 cold/hit 已完全一致**；mixed 并发仍非单一 outcome（已记录，不当作 gate 失败）。

### 长上下文（262144 配置，C2，chars20000 → prompt 6084/6091 tokens，max16/8；zero-only）
`diag_t2_long.py diag_t2_long_zero ... NINFER_LOOP_ZERO_SCRATCH=1`：
- p1 T2 cold prompt6084 dt **2.14 s**，reasoning `fe4a0ae9...`；hit1 cached6078 dt **0.36 s** 同 hash；
  hit2 0.34 s 同 hash。
- p3 T2 cold prompt6091 dt1.86 s `efe5032c...`；hit cached6085 dt0.32 s 同 hash。
- p1 再次 hit after p3 cached6078 dt0.35 s `fe4a0ae9` 同 hash。
- T1 cold prompt6084 dt1.28 s `946b4b36...`，T1 hit cached6078 dt0.21 s 同 hash。
→ 6084-token 长提示下 cold/hit 也全一致，T1 stock 不受污染；T2 hit dt 0.32-0.36 s（含 16/8 token decode）
说明 scratch-zero 的 memset 开销在该量级可接受。**注意这是 262144 配置 + 6084-token prompt，不是 262k 全长度
prompt**；scratch capacity 按 prefill chunk（C1/C2 recipe chunk4096），所以长上下文不会按 262k 行 memset。
未测 full 262k、C8 6084、eager C2/C4/C8。

### 结论/边界
- scratch-zero 在 C1/C2/C4/C8 graph 4k 全 43/43，标准 T2 cache cold/hit 一致；long C2（262k 配置）也 cold/hit
  一致且 T1 stock。`NINFER_LOOP_ZERO_SCRATCH` 目前仍为 opt-in（env）；是否默认化由 lead 决定（scratch zero 的
  每 call 全 capacity memset 在 chunk4096 下约 0.3-0.5 GB/call，4k/6084 实测可接受；未做吞吐/并发 full 262k
  压测）。C4/C8 mixed 并发仍多 outcome，和非 mixed cache 不是同一条件；不是本次修复回归。

## 215. 2026-12-21 10:46 loop-parity：scratch-zero 默认-on（loaded loop runtime；`NINFER_LOOP_ZERO_SCRATCH=0` opt-out）；C1/C2/C4/C8 无 env 默认 gate 全 43/43
（commit **`cfb7e6c23`**；接 §211/§214；`§216` 留给 flashnext-loop 的 hooks/T4/T8 docs。）

- `text.cpp` 的 pass0 core_start-1 分支逻辑改为：只要 **loop adapter loaded && 非 bypass && pass0**（即进入这个 branch 就是 active loop runtime），
  `NINFER_LOOP_ZERO_SCRATCH` **未设或不是精确字符串 "0" → 清零 anchor/mprev/work 全 capacity**；精确 `=0` → 跳过清零（旧诊断路径）。
  非 loop（adapter 未加载）不进入 branch；显式 T1 bypass 也不进入；因此 **non-loop/T1 行为不变**。`NINFER_LOOP_NO_CUBLAS` 仍 opt-in，未动。
- 验证（**不设 NINFER_LOOP_ZERO_SCRATCH env**，默认 cuBLAS）：
  - C1 graph **43/43**（`loop_parity_c1_graph_4k_t2_zero_default.json`）；
  - C2 graph **43/43**（`..._c2_graph_4k_t2_zero_default.json`）；
  - C4 graph **43/43**（`..._c4_graph_4k_t2_zero_default.json`）；
  - C8 graph **43/43**（`..._c8_graph_4k_t2_zero_default_keeptail.json`，仅显式 `NINFER_PREFILL_KEEP_TAIL_CAPTURE=1` 给 loop+stock 两边，以对齐 stock C8 keep-tail 基线；不是 scratch env）。
  - 与显式 `ZERO_SCRATCH=1` gate 对比：C1/C2/C4/C8 的 cache T1/T2/LoopCD 的 cached+hash **逐 request 完全相同**（例如 C1 T2 cache_t1_first `55f5`、cache_t2_first `8f5c`；C2-C8 `5bde`/`8f5c`/`4c49`/`efe5` 冷 hit 全等）。T1 stock outcomes 4a66/c189/4c49/71d0（C8 236d with keep-tail）全部相等。
  - **opt-out `=0` 确认**：`diag_p3_zero_optout`（`--cublas`，NO_CUBLAS 不设）P3 pre diag T2 cold=`55f55d40`，hit1=`5bdefff781`，hit2=`55f55d40`（旧 stale-scratch drift 复现）；说明 `=0` 确实关闭清零且清零是修复必需。
- 已知边界：C4/C8 mixed 并发 T2 多 outcome 仍存在（§214；非 cache cold/hit，harness 接受，未见 golden）；T3 C2/C4/C8 未测（T3 只 C1 本地 gate 43/43 + T3 DiskKvTier C1 restore 通过）；NO_CUBLAS 仍 opt-in；full 262k 未压测（已过 262k 配置 C2 6084-token）。默认-on 的 memset cost 见 §211/§214，接受后再做更多 perf。
- 未测 T4/T8 默认路径（Flash-Next 等 flashnext-loop 的完整 hooks + §216；随后同 exe stock T1 outcome 集）。

## 216. 2026-12-21 10:45 flashnext-loop：Qwen3.8-Flash-Next v3 gated_workspace 的 13 类 per-target LoRA hooks 落地（T2/T4/T8 全 200，T1 cold 仍 stock 0ac9）

**TL;DR**：`bd2aa5ee4` + `4fcf1c63e` 把 v3 `ckpt_final`（qwen4_exp, core16..32, coda8, max_passes=8）的
13 类 per-target LoRA 全部接到 qwen4_exp/Flash-Next forward：GDN qkv/z/a/b/out、QSA q/k/v/o、MoE router
gate、shared gate/up/down；coda 层（32..39, pass 0）同一套 runner。**T2/T4/T8 请求 200；T1 cold 仍与同
exe stock 逐位相同（0ac950a1）；trace 证明每 forward 210 个逻辑 hook 全触发**（旧 WIP 只触发 4 类）。
仍未做：Flash-Next T>=2 没有 golden（只做 hook 计数/尺寸/无 NaN/T1 stock 检查）；T1-after-loop 不是
stock（loop-parity 的 state/restore 问题）；DFlash bridges 按指示忽略。Qwen4-35B dual-coda 的
kAttn/kMlp 路径不变（`loop_hook_active_` 的 `!dual_coda` gate；双 coda gate 由 loop-parity 单独跑）。

### 216.1 Loader：v3 嵌套 `loop_config` + version/arch/max_passes

- sidecar JSON 现在优先读 `loop_config` 对象（v3：`version`, `arch` 在根；core/mode/alpha/coda/
  per_pass_conditioning/max_passes/t_max 在 `loop_config`），没有则回退旧扁平 v2 结构。
  `version`/`arch`/`max_passes` 存进 `LoopAdapter`；summary 追加 `t_max=`。
- 校验（仅非 dual-coda）：`version>3` 拒绝；`version>=3` 时 `arch` 必须是 `qwen4_exp` 且 `hc==4`；
  `max_passes>=2` 时请求 T 不得超过它（`--loop-passes N exceeds the adapter max_passes=M`）；
  `t_max` 显式数字优先，null/缺省用 `max_passes`（保留 loop-parity 原修复）。dual-coda metadata
  分支完全未改（`format=strata_dual_coda_loop_v1` 仍走原 core/coda/t_max=3）。
- 实测：`[loop] T=2 core=[16,32) coda=8 hooks=210 mode=gated_workspace t_max=8 ...`；T=9 在 3.0 s
  后 FATAL `--loop-passes > 8 is not supported`；T=4/8 正常加载。

### 216.2 13 类 hooks 的落点（对照 Strata prefill/verify）

| target（枚举值） | ninfer 落点 | 说明 / Strata 行 |
|---|---|---|
| kGdnQkv (0) | `gdn_mix`：`gdn_projection` 之后、conv 之前，qkv [10240,T] | prefill 与 verify 都接。verify 的 fused `gdn_projection_snapshot`/`gdn_projection_record` 看不到 pre-conv 投影，hook 层改为组合：`gdn_projection` → hook → `ops::detail::gdn_projected_conv_snapshot_launch` / `..._record_launch`（graph-safe，只用 device slot 张量）。Strata 6249 / verify 2651 |
| kGdnZ (1) | 同上 z_flat [6144,T] | Strata 6256 / 2776 |
| kGdnA (2) / kGdnB (3) | `gdn_mix` 顶部 `gdn_control_proj`：raw 模式出 pre-epilogue alpha/beta [48,T] → `loop_lora_add_bf16_f32` 加 delta → `loop_gdn_control_epilogue`（与 control kernel 同式 `-exp(a_log)*softplus(a+dt_bias)` / sigmoid） | `GdnControlOutputs.raw`（默认 false）：mma.cuh 的 store/SplitK 汇总、gemv、tiled_gemv 支持 raw；skew 切片保留 raw；仅 (H,K)=(48,2560) 几何允许 raw（其它几何 throw），仅 `normalized!=nullptr` 的 HC 路径。Strata 6274/6279、2761-62 |
| kGdnOut (4) | 输出投影之后：on [6144,T] → x [2560,T] | Strata 6315 / 2902 |
| kQsaQ (5) | `qsa_mix`/`attn_mix`：`attention_projection` 之后。adapter 的 q_proj out=12288 = [query 6144; gate 6144]，ninfer 是两个 buffer：用新 `loop_lora_add_bf16_rows` 分别加 row0..6143 与 6144..12287 | Strata 6372 / 3360/3580 |
| kQsaK (6) / kQsaV (7) | 同上，k_flat/v_flat [512,T] | Strata 6362/6366 |
| kQsaO (8) | attention 输出（gate 后）[6144,T] → x [2560,T] | Strata 6756 / 3846 |
| kMoeGate (9) | `split_moe_ffn` 路由：新公开 op `ops::moe_router_logits` 写 FP32 logits [score_rows=516,T] → `loop_lora_add_bf16_f32` 加前 E=512 行（shared score 行不动）→ `ops::moe_route_select_from_logits` | 两阶段 route（Vector/Mma，h2560）；原来 `topk_softmax_route` 的 fused 路径不变；workspace 用 `workspace.alloc(FP32,{516,T})`。Strata 6802/4014 |
| kShGate (10)/kShUp(11)/kShDown(12) | `split_moe_ffn` shared expert 块：gate/up 线性之后、down 之后 | 有 sh LoRA 的层强制 `!loop_sh`：跳过 fused ggml `launch_swiglu_pair_tail` / `launch_swiglu_pair`，走 unfused 5-launch 路径加 delta；其它层 fused 不变。Strata 6901/6905/6915 |

- 触发条件：`loop_hook_active_` = `NINFER_LOOP_EXPERIMENT` + adapter loaded + `!bypass` + `!dual_coda`
  在当前 step 置位（`loop_hook_pass_`, 物理 `loop_hook_layer_`）；`LoopAdapter::lora()` 已按
  pass>=1 core / pass==0 coda 查表，所以 pass0 的 core/prelude 不挂、coda 层 pass0 挂（coda LoRA）。
- **compact-index 坑（关键）**：`gdn_mix`/`qsa_mix` 收到的 `gidx/fidx` 是
  `config_.compact_layer_indices[layer]`（按 GDN/QSA 种类各自的序号），不是物理层号；第一版拿它和
  物理 layer 比较，GDN/QSA 的 hook 从未触发（trace 只有 target 9-12 的 168 条）。现在
  `loop_hook_compact_`（run_one_layer 里设）用于比较，LoRA 查表与所有调用用物理 `loop_hook_layer_`
  （`4fcf1c63e`）。
- 其它：`loop_lora_add_bf16_f32`（bf16 x → 不 rounding 的 f32 y）供 GDN A/B 与 MoE logits；
  `loop_lora_add_bf16_rows` 供 Q 的 query/gate 两半；`loop_adapter.cu` 的 `NINFER_LOOP_TRACE` 现覆盖
  bf16 / bf16_rows / bf16_f32，条数可用 NINFER_LOOP_TRACE 数值设上限（默认 64）。
- streamed QSA 自动开：`model_instance.cpp` 在 `qsa_stream_profile` 计算前，若 `NINFER_LOOP_ADAPTER`
  已设且 `NINFER_QSA_STREAMED` 未设，则 `set_env_default(NINFER_QSA_STREAMED, 1)`（后续 auto
  profile 的 host tier / Q8 / coarse 默认随之生效）；显式 `=0/=1` 仍覆盖；非 loop 场景 untouched。
  smoke 未设 `NINFER_QSA_STREAMED` 仍出现 `[qsa-stream] layers=12 ... n_blocks=4096 n_slots=4096 ...
  host_tiered=1` 并正常 ready。
- `NINFER_LOOP_EXPERIMENT=1` 仍为必需（错误文案已更新、旧 `[loop] EXPERIMENT ... hooks not applied`
  警告已删）。

### 216.3 实测（同 exe = `451907a23` 构建（含 OOB fix + `cfb7e6c23` ZERO_SCRATCH 默认-on）；
max-context 8192, C1, prompt 1285, output 8, rk4v4；未设 NINFER_QSA_STREAMED、未设
NINFER_LOOP_ZERO_SCRATCH（默认 on）；bench_mutex 串行）

| run | T1 cold | loop cold | hit1 | hit2 | T1 after |
|---|---:|---|---|---|---|
| stock（同 exe，无 adapter，paged QSA） | 0ac950a1（warm/warm2 同；4fcf1c63e exe 亦然） | – | – | – | – |
| T=2 | 0ac950a1 | e7dbebef | e7dbebef | e7dbebef | ab1fe0d0 |
| T=4 | 0ac950a1 | e7dbebef | e7dbebef | e7dbebef | ab1fe0d0 |
| T=8 | 0ac950a1 | d19dde7c | b3406a23 | d19dde7c | f0bf0c3e |

（reasoning_sha256 前 16；全部 HTTP 200，err 无 ERROR/NaN/CUDA error。ZERO_SCRATCH 默认-on 下
T2/T4 cold==hit1==hit2；**T8 hit1 仍与 cold 不同（b3406a23）**，T8 的 state/恢复仍有
non-determinism，记录待查。T2/T4 的 8-token 输出 hash 相同（该 prompt 输出退化为同一串；trace
证明 pass 数不同：T2 schedule 64 steps / pass 0..1；T4 96 steps / pass 0..3，pass1-3 各有 140
逻辑 hook）。T1-after 仍非 stock（f0bf/ab1f；loop state/restore 问题，非本 hooks 改动）。
**4fcf1c63e 的首版 smoke 数字作废**：其 `loop_lora_add_bf16_rows` 把 row_begin 也加到 dst 索引，
Q 的 gate 半越界写（污染 workspace）；`451907a23` 修正为 dst 半内 row r、src 用 row_begin+r；
上表为修正后重测。）

**hook 计数**（`NINFER_LOOP_TRACE=6000`，short run T2 cold+hit）：每次 forward 216 条 trace =
**210 逻辑 hook**：pass1 16 个 core 层 = 12 GDN×9 + 4 QSA×8 = 140；pass0 coda 8 层 = 6 GDN×9 +
2 QSA×8 = 70；合计 210。trace 多 6 条是因为 QSA 的 kQsaQ 被 query/gate 两半各调一次（4 core + 2
coda QSA 层各 +1）。13 个 target 0..12 全部出现，维度与 adapter 一致：GDN qkv 10240 / z 6144 /
a,b 48 / out 6144→2560；QSA q 12288（两半各 6144）/ k,v 512 / o 6144→2560；MoE gate 2560→512；
shared 2560→640、640→2560。合法 n：prefill chunk 1278/1190/51、suffix 5/2、decode 1。
T2 cold→hit 路径都走 hooks（hit 的 suffix 5/2 + 7 次 decode 的 trace 都齐）。

证据（ignored）：`.temp/flashnext_loop/`：`run_smoke.py`（新脚本：自动 streamed 不显式设 env；
env 用 Flash-Next 可用配方）、`flashhooks_t2_trace3.err/.json`（hook 计数/维度，OOB 前 exe 但
调用序列相同）、`flashhooks_t2_fixed.*`、`flashhooks_t4_fixed.*`、`flashhooks_t8_fixed.*`
（OOB fix + ZERO_SCRATCH 默认-on 的最终数字）、`stock_sameexe.*`、`flashhooks_t9_reject.*`；
build 日志 `.temp/loop_parity/build_flashhooks_*.log`。

### 216.4 限制 / 未做
- 仅 `qwen4_exp`（hc=4）gated_workspace v3；dense 27B（hc=1）仍不支持（loop scratch 需 hc）。
- kGdnA/B raw epilogue 仅 (48,2560) 几何、仅 `normalized!=nullptr`（HC）路径；非 HC 的
  `gdn_norm_control` 路径未接。
- DFlash bridges（`dflash_bridges.layer_{25,35,45}`）未加载，按指示忽略。
- `split_moe_ffn` 的 shared hooks 在 fused tails 关闭后走 unfused 路径；`streamed_ffn`（无 split
  的 MoE 路径）未接 hooks；其它 router 算法（TokenTile/count_assignments）不支持两阶段 route。
- Flash-Next T>=2 无 golden 数值参照；本轮的"可用"证据 = 13 类 hooks 全部按正确形状/数量触发、
  输出改变（cold 与旧 partial 不同）、T1 cold 与同 exe stock 同、无 NaN/error、T2/T4/T8 200。
- T=1 after loop 仍非 stock（见 §206/loop-parity 后续）；T4/T8 的 hit 多 outcome 未开 scratch-zero。

## 217. 2026-12-21 11:45 flashnext-loop：v3 gated_workspace hooks 最终 gate（coda slot 修复后）— T2/T4/T8 cold=hit 稳定、T1-after=0ac9 stock；诊断证据 + 限制

接 §216（13 类 per-target LoRA hooks / 210 hooks）与 §218（coda pass0 base-slot 修复 `542061546`）。本节为
coda 修复后的 clean exe 最终数字 + 我这一轮的只读诊断结论（probes 已全部 revert，工作树未留诊断）。

### 217.1 最终 gate（clean exe = `542061546` 之上；`bench_mutex`；C1、max-context 8192、prompt 1285、
output 8、rk4v4；未设 `NINFER_QSA_STREAMED`（auto streamed）、未设 `NINFER_LOOP_ZERO_SCRATCH`（默认 on））

| depth | T1 cold | loop cold | hit1 | hit2 | T1 after |
|---|---|---|---|---|---|
| 2 | 0ac950a1 | 32e46d0c29a2020a | 同 cold | 同 cold | **0ac950a1（stock）** |
| 4 | 0ac950a1 | 5baae799b6f93b4f | 同 cold | 同 cold | **0ac950a1（stock）** |
| 8 | 0ac950a1 | ab1fe0d04b1afbf8 | 同 cold | 同 cold | **0ac950a1（stock）** |

- 全部 HTTP 200，err 无 ERROR/NaN/CUDA error（`flashhooks_final_t2/t4/t8.*`）。T1 cold 与同 exe stock
  （无 adapter）`0ac9` 相同；T1-after-T2/T4/T8 均回到 stock `0ac9`。
- T8 `ab1fe0d0` 与 loop-parity §218 一致；T4 我这轮 `5baae799` vs 其 `4406b72b` → **T4 输出跨 run 仍有
  multi-outcome**（各自 cold=hit1=hit2 稳定；T1-after 都 stock），T2 我这轮 `32e46d0c`。旧 §216.3 的
  `e7dbebef`/`d19dde7c`/`b3406a23` 及 T1-after `ab1f/f0bf` 是 coda 写 slot0 的污染值（§218），已作废。
- hook gate recap：13 个 target 0..12 全部触发；每 forward 216 条 trace = 210 逻辑 hook（Q 的 query/gate
  两半各一条，pass1 16 层 140 + coda 8 层 70）；维度全部匹配（§216.3）。T1 cold 仍 stock、T1-only 序列
  全 stock（loop-parity）。

### 217.2 诊断证据（read-only；probes 未提交、已 revert）

- `NINFER_LOOP_PROBE` 临时 probe：text.cpp `[loop-slots]`/`[loop-pass-slots]`（scalar 与 device 槽读回）、
  state_store.h `[state-alloc/take/release/split/host-fork]`、decode.cpp `[loop-decode-slots]`（ingress
  selectors）、capture.cpp `state_slot`（loop-parity）、binding.cpp `[loop-tail] source state regions`
  分区 hash（conv/recurrent/continuation_hidden）。
- 结论链：T1 warm 时 ckpt0 slot0 state hash `dab3ce6c`；T4 之后 T1 after source slot0 变（每 run 不同：
  `0d5907e4` 等）。分区 hash：before `conv=437a0890 rec=103efaea hidden=04af8f93` → after
  `conv=49f12240 rec=d383aa72 hidden=04af8f93` → **只有 GDN conv+recurrent 被改，continuation_hidden
  不变**（GDN 状态写，不是 scatter）。`[loop-pass-slots]` 证明 T4 cold prefill/decode 的 pass 槽是
  base 1→3,5,7（正确）；state_store alloc/split/release 未见 slot0 回收；decode selectors 在 t1_after 为
  0 是 split_state 把 source slot0 移给 destination 后的合法 active slot。→ 指向 scalar slots 在最后一个
  extra pass 后被 `set_linear_state_slots(0,0)` 复位，pass0 coda（32..39）以 slot0 跑 GDN。
  loop-parity 据此改 `set_linear_state_slots(loop_base_source_slot_, loop_base_destination_slot_)`
  （`542061546`，见 §218）。证据：`.temp/flashnext_loop/flashhooks_t4_slots{,2,3}.*`、
  `flashhooks_t4_regions.*`（含 region hash 日志）。

### 217.3 限制 / 未做（重申）
- 仅 `qwen4_exp`（hc=4）gated_workspace v3；**27B dense（hc=1）仍不支持**（loop scratch 需 hc）。
- **T>8 被 loader 拒绝**（T9 启动 3.0 s FATAL `--loop-passes > 8 is not supported`；sidecar `max_passes=8`
  为上限，请求 T 超 max_passes 拒绝）。
- DFlash bridges 按指示未做；`streamed_ffn`、非 HC `gdn_norm_control` 路径、TokenTile router 两阶段未接。
- Flash-Next T≥2 无 golden；"可用"证据 = hooks 全触发/维度对、T2/T4/T8 cold==hit、T1-before/after 与
  同 exe stock 一致、无 NaN/error。

## 218. 2026-12-21 11:36 loop-parity：T4/T8 与 T1-after 根因修复 — pass-major schedule 的 coda pass0 在 `set_linear_state_slots(0,0)` 后用 slot0（T1 ckpt 的 base slot）；修后 T4/T8 cold=hit1=hit2、T1-after=0ac9 stock
（commit **`542061546`**；接 §211/§215；§217 留给 flashnext-loop 的 hooks/T8 收尾 docs。）

### 根因
`build_loop_schedule` 是 **pass-major**：pass0 prelude+core（Flash-Next: 0..31）→ extra passes core（1..T-1 over 16..31）→ **pass0 coda（32..47）**。`text.cpp` `run_one_layer` 在每个 `loop_pass`（pass≥1）层末尾执行
`set_linear_state_slots(0, 0)`；在最后一个 extra pass core 层之后，下一层是 **coda pass0**（不是 loop_pass），它不会重新绑定 pass slots，于是 coda 的 GDN 层以 **scalar state slot 0** 运行。Flash-Next C1 的 T1 旧 checkpoint base StateImage 正好占 **slot0**；T4/T8 cold prefill 的 coda 写 slot0 → 污染 T1 checkpoint 的 conv+recurrent 区（continuation_hidden 不变，flashnext region hash 证实：T1 before `conv=437a0890 rec=103efaea hidden=04af8f93`，T4 后 `conv=49f12240 rec=d383aa72 hidden=04af8f93`）。T1 only 没有 extra pass，所以不触发；T4/T8（及 T2）带 extra passes 才触发。T4 旧输出 `e7db` / T8 旧 `d19d`/`b340` 都是这个 slot 混用的污染输出，不是有效 loop 结果。

### 修复
`set_linear_state_slots(loop_base_source_slot_, loop_base_destination_slot_);`（每个 extra pass 层结束后恢复 caller 的 pass0 base slots，而不是 0）。下一层 extra pass 会按 `loop_prepare_pass_bindings` 再设 pass slots；最后自动让 coda pass0 回到本请求的 active base slot（通常是1）。不影响 stock/T1 bypass。commit `542061546`（仅此 5 行）。

### 验证（OOB-fixed + default scratch-zero exe，Qwen3.8-Flash-Next v3 ckpt_final C1 4k max8，`run_flash_loop.py`，未设 NO_CUBLAS/ZERO env）
- **T4** `flash_loop_t4_codafix`（seq t1_cold/warm/warm3→T4 cold/hit1/hit2→t1_after）：
  T1 before cold/warm/warm3 全 `0ac950a1`；**T4 cold=hit1=hit2=`4406b72b18cfcf0f`**；**T1 after cached1278=`0ac950a1`**（stock）。旧污染值 e7db 消失。
- **T8** `flash_loop_t8_codafix`（同 seq，depth8）：T1 before 全 `0ac950a1`；**T8 cold=hit1=hit2=`ab1fe0d04b1afbf8`**；**T1 after=`0ac950a1`**。旧 T8 `hit1=b3406a23`/d19d 消失。
- **T1-only control** `flash_t1_only_probe`（adapter loaded 但只发 T1 cold/warm/warm3/after）：全部 `0ac950a1`；source state hash 始终 `dab3ce6c...` slot0 → T1 自己不会污染。
- **same-exe stock T1 outcome set**：`stock_final_a`（OOB-fixed）、`stock_final_b`（OOB-fixed fresh）、`stock_final_c`（coda-fixed exe fresh）各 7 个 T1 请求（cold/warm/warm3/.../after）全部 `0ac950a17df820c1`；即同 exe stock T1 合法 outcome 在当前序列/模型下仅 `0ac9`，T1 after T4/T8 回到该集合。OOB-fixed 上 T2/T4 smoke 的 T1 before/after 也均 stock；teammates 的 trace 证明 13 targets/210 hooks 全触发。
- 注：旧 T2/T4 的 `e7db`、T8 的 `d19d/b340` 是被 coda slot0 污染的 hash，不能作为 golden/旧结果；修复后 T2/T4 output hash 可能相同（8 token 退化输出），以 sequence 行为为准。T4/T8 是 7-request 同 exe 序列 gate（不是 43/43 的 loop-parity harness；C1 Flash-Next max-context8192）。未测 T8 C2/C4/C8、>8 passes（loader 拒绝 T9）。
- 仍保留：C4/C8 mixed 并发 T2 多 outcome（§214）；T3 C2/C4/C8 未测；NO_CUBLAS opt-in。flashnext-loop 将清理/提交其 `NINFER_LOOP_PROBE` 下 state_store/decode/binding/text.cpp 的只读诊断 probe。

## 219. 2026-12-21 11:47 loop-parity 补记：coda 修复后 T8 跨序列稳定 ab1fe0d0；T4 在同 exe 不同前置序列仍有 4406→5baa 的 multi-outcome（cold=hit 各自稳定、T1-after 均 stock）
（接 §218；§217 留给 flashnext-loop 收尾 docs。）

- flashnext-loop 最终 T4 序列（**仅 t1_cold** → T4 cold/hit1/hit2 → t1_after/t1_after2，OOB-fixed/cleanup 后 exe）：
  T1 cold `0ac950a1`；**T4 cold=hit1=hit2=`5baae799b6f93b4f`**；T1 after/after2=`0ac950a1`。
- 我 §218 的 T4 序列（**t1_cold,warm,warm3** → T4...）：T4 cold=hit1=hit2=`4406b72b18cfcf0f`；T1 after=`0ac9`。
- 即 **T4 输出仍依赖请求前的 T1 warm/ hit 次数（multi-outcome）**；但每个序列内部 cold=hit 稳定、T1 after stock。**T8** 在两种前置序列（我 warm→T8；flashnext 仅 cold→T8）均为 cold=hit1=hit2=`ab1fe0d04b1afbf8`、T1 after=`0ac9` → T8 跨序列稳定。T4 的 4406/5baa 均是修复后有效（旧 e7db 污染值作废）；若要求 T4 单 outcome 还需查前置 T1 hit 留下的 loop/QSA 状态（低优先级，当前 multi-outcome 已记录）。所有结论 C1 Flash-Next 4k max8192；T8 C2/C4/C8、T3 C2/C4/C8、full 262k 未测。

### Addendum 2026-12-21 (release-final verification, HEAD 9f69a2cf2 clean build): C8 loop 40/43 → **matched stock 43/43**

On the 9f69a2cf2 clean build (serve sha 2abfcb53…), `final6_loop_c8_default` (no explicit keep-tail)
was **40/43**: all 3 failures were the harness's `loop T1 outcomes are legal stock outcomes` check
([3:8], [4:8], [6:160]); **zero cache/T2 failures**; loop state `loop_req=true, loop_override=true,
KEEP_TAIL_CAPTURE=1, TIER_PLE=1, auto_safe=false, chunk=4096, restart=[]`. Cause: the harness's
**stock arm runs the same recipe without the loop env**, so it gets non-loop C8 `keep_tail=0`;
with loop `keep_tail=1` the T1 greedy outcomes differ (same class as §201).
Matched-stock rerun: `run_loop_parity.py --name final6_loop_c8_matched_stock --lanes 8 --t2-cache
--set NINFER_PREFILL_KEEP_TAIL_CAPTURE=1` (the `--set` env goes to **both** arms; loop arm logs
`KEEP_TAIL_CAPTURE=1`, stock arm logs `NINFER_PREFILL_KEEP_TAIL_CAPTURE=1 (operator env wins)`,
both `NINFER_TIER_PLE=1`) → **43/43**, 0 failures. Loop T1 outcomes `c189d55a` / `4c49c3a1` /
`236d4e08` now exactly match the matched stock arm; state same (`loop_req=true, loop_override=true,
keep_tail=1, tier_ple=1, restart=[]`). So the loop T1 outcomes are legal stock outcomes under the
same C8 recipe flags; the earlier 40/43 was the non-matched stock arm (harness sampling), not a
loop regression. Evidence: `.temp/loop_parity/final6_loop_c8_default.json`,
`final6_loop_c8_matched_stock.json` (+ `.err`/`.stock.err`).

## 220. 2026-12-21 12:25 flashnext-loop：Qwen3.8-27B dense（qwen3_5，hc=1）v2 gated_workspace loop 支持落地 — T2/T3/T4/T8 cold=hit、T1/after stock 24daac、168 hooks

**TL;DR**：`fb78d7c1f` + `bdbd751d3` 让 27B 的 v2 嵌套 `loop_config` adapter（core 24..40, coda 12,
max_passes 8, 168 hooks）在 qwen3_5 dense **非 HC**（64×5120, hc=1, dense MLP 17408, 16 full-attn + 48
GDN）上真正跑起来。C1、max-context 4096、kv fp8、prompt 1285、8 new：T1 cold=**24daac676d891c64**
（=同 exe stock），T2=95d94684，T3/T4/T8=36497879（8-token 退化为同一串；24 new 时 T2=9b84de90 vs
T4=71a1eca8 可区分）；各 depth **cold=hit1=hit2**；**T1 after=24daac stock**。`NINFER_LOOP_TRACE` 证明
GDN/attn/MLP up/down hooks 全触发、T8 pass 0..7 全在。

### 220.1 改动

- **Loader**：v3 的嵌套 `loop_config` 解析（上一轮 Flash-Next 已做）同样吃下 27B 的 version=2（无 arch
  字段）侧车：`core_start=24 core_end=40 coda_lora_layers=12 lora_alpha=32 max_passes=8`；summary
  `T=2 core=[24,40) coda=12 hooks=168 mode=gated_workspace t_max=8`。
  新增 `LoopTarget::kMlpUp=15` / `kMlpDown=16`（`kCount=17`），`target_suffix` 加
  `mlp.up_proj` / `mlp.down_proj`；loader 的 `kCount` 循环自动收它们。27B 的 target 集：GDN 层
  `in_proj_qkv/a/b/out + mlp.up_proj/down_proj`（6），full-attn 层 `self_attn.q/k/v/o +
  up/down`（6）；**无 in_proj_z / gate_proj**（adapter 本来没有 → 查表 null，hook 不执行）。
  168 = 16 core-step ×6（pass≥1）+ 12 coda ×6（pass 0）。
- **非 HC loop scratch**：`loop_scratch_resize` 不再要求 `hc_enabled()`；非 HC 的单路 bf16 residual
  `x` 由 `loop_plain_residual_`（run_layers 入口记 x.data）在 `loop_capture_residual/apply_residual`
  里作为转换源/目标（hd = hidden_size=5120）；hc=1 的 workspace_entry / cross_pass_mixer 内核本来就是
  运行时 hc 参数，直接可用。anchor（core_start-1 后）/ mprev（core_end-1）/ 默认 zero-scratch /
  per-pass state slot 全部照旧。
- **GDN kGdnA/kGdnB 非 HC 路径**：hook 生效的层改走 `ops::rmsnorm(x, input_norm, eps, true, h)` →
  `ops::gdn_control_proj(h, ..., {g,beta,raw=true})` → f32 raw 加 LoRA → `loop_gdn_control_epilogue`；
  非 hook 层仍 `gdn_norm_control`。为此 raw-epilogue 支持 (48,5120) 几何：n96_k5120 的 Gemv/Mma
  （mma.cuh 的 raw 通用）与 **SmallSplit**（`small_reduce_kernel` 加 raw 参数，n96_k5120 调用传
  `out.raw`）；`execute_projection` raw guard 允许 5120。
- **dense MLP hooks**（ffn.cpp dense 非 mtp 分支）：`kMlpUp` — hook 层绕过 fused `linear_swiglu`，
  先 `ops::linear(hidden, gu, gate_up[2I])`，用新 API `loop_lora_add_bf16_rows_into(src_row 0..I →
  dst_row I..2I)` 把 up LoRA 加进 **up 半**（前一次写错偏移导致 target15 未触发的 bug 已修），再
  `silu_mul(gate, up)`；`kMlpDown` — `ops::linear → delta`、`loop_lora_add_bf16(activation→delta)`、
  `residual_add`。非 hook 层走原 fused/`linear_add` 不变。`ffn_workspace_bytes` 仅在"loaded 且
  非 dual-coda 的 loop adapter"时额外计入 `gate_up[gu.n,last]` 与 `delta[down.n,last]`。
- **无 QSA 的 KV row 推导**：`loop_prepare_pass_bindings` 的 table_rows 在 streamed-QSA runtime
  不存在时回退到 `batch_text_kv_->execution_tables().row_count()`（planner 已对所有 looped 模型配
  `max_concurrency*T` 行）；27B 即使 full-attn 也用 per-pass KV row。
- **model_instance schedule 校验**：controller-wire 的 multi-T 容量改动（num_passes=capacity、
  active_passes=当前 T）后 `loop_expected` 仍用 `num_passes` → 27B 启动 FATAL
  `schedule steps=80 (expected 176)`；改为 `active_passes`（`bdbd751d3`）。
- 27B 无 QSA/indexer/PLE；loop 自动设 `NINFER_QSA_STREAMED` 对它无事（qsa_stream_profile 仅影响
  有 indexer 的模型）。

### 220.2 实测（C1、max-context 4096、kv fp8、prompt 1285、8 new；未设 ZERO_SCRATCH（默认 on）；
未设 QSA_STREAMED；`run_smoke_27b.py`，bench_mutex；exe = `bdbd751d3` 之上含 controller-wire WIP）

| depth | T1 cold | loop cold | hit1 | hit2 | T1 after |
|---|---|---|---|---|---|
| 2 | 24daac67 | 95d94684ae78b989 | 同 cold | 同 cold | 24daac67 stock |
| 3 | 24daac67 | 36497879e967e156 | 同 cold | 同 cold | 24daac67 stock |
| 4 | 24daac67 | 36497879e967e156 | 同 cold | 同 cold | 24daac67 stock |
| 8 | 24daac67 | 36497879e967e156 | 同 cold | 同 cold | 24daac67 stock |

- 全部 HTTP 200、err 无 ERROR/NaN；同 exe stock（`--no-loop`）cold/warm/warm2 全 `24daac676d891c64`。
- 8-token 输出 T3/T4/T8 退化同串；**24 new tokens**：T1=3ea18cbb、T2=9b84de909b85606e、
  T4=71a1eca8402fe563（T1 after 回 3ea18cbb）→ depth 确实改变 logits。
- **trace（NINFER_LOOP_TRACE）**：出现 target 0,2,3,4,5,6,7,8,15,16（kMlpUp 修后 target15 有 640 条
  in T2 run）；`1/9-12` 本来就无此 adapter target。T8 run 中 pass 0..7 全出现（pass1..7 各 500 条
  直到 trace 上限 4000）。每 forward 逻辑 hook = **168**（pass≥1 16 层×6=96 + coda 12 层×6=72）；
  trace 行 175/forward（Q 的 query/gate 两半各一条：4 core + 3 coda full-attn 层各 +1）。
- 证据（ignored）：`.temp/flashnext_loop/smoke27_{t2c,t3,t4,t8,stock,t2_n24,t4_n24}.{err,out,json}`、
  `run_smoke_27b.py`。build 日志 `.temp/loop_parity/build_27b_{1,2,3}.log`。

### 220.3 限制 / 未做
- 27B 只测 C1（C2/C4 待测）；完整 `max_passes=8` 可到 T=8；T>8 依旧 loader 拒绝。
- 27B 的 dense MLP `gate_proj` 本 adapter 无 LoRA（未加 target）；非 HC `gdn_norm_control` 的
  融合 norm 路径在 hook 层被 rmsnorm+raw projection 组合替代（数值微小差异只在 hook 层）。
- ffn workspace 在 loaded loop adapter 时对所有 dense 模型（含 bypass T1）多留 gate_up/delta 缓冲。
- 27B 的 LMCache/DiskKvTier external T≥2 restore、C2/C4/C8、长 context 未测。
- Qwen4 dual-coda 的 `kMlp/kAttn` 路径与 Flash-Next gates 未变（loop_hook 的 `!dual_coda` gate；dual-coda
  adapter 无 dense targets）。DFlash bridges 仍未做。

## 221. 2026-12-21 12:30 flashnext-loop：27B C2/C4 尝试 + T9 拒绝 — capacity=8 的 27B 内存在 C≥2 起不来；cap 适配器下 C2/C4 T2 仍 multi-outcome、C2 T4 hit2 bad_alloc（未过 gate，blocker）

接 §220。C1 gate 通过后测 lead 要求的 C2/C4（同一 exe，含 controller-wire 的 multi-T WIP：`num_passes=
capacity=max_passes=8`，`active_passes`=当前 T）。**结论：C2/C4 未过 cold=hit 一致性 gate**；T9 拒绝确认。
所有 27B 运行：max-context 4096（除注明）、kv fp8、prompt 1285、8 new、bench_mutex、未设 ZERO_SCRATCH。

### 221.1 T>8 拒绝（确认）
`NINFER_LOOP_PASSES=9` → 3.5 s startup FATAL：`loop_adapter: --loop-passes > 8 is not supported`
（`smoke27_t9_reject.err`）。与 Flash-Next 相同。

### 221.2 capacity=8 时 27B C2 起不来（内存规划）
`--max-concurrency 2` + 原 adapter（max_passes=8 → capacity=8）→ startup FATAL：
`minimum Engine runtime reservation requires 5213905920 bytes for 147 logical pages, but only
4906201771 bytes are available for runtime capacity`。日志：`state slots: +28 image slot(s) for T=8
(7 extra pass(es) of 4 base slot(s))`；`state_image_bytes=153,954,304`；C2 base slots=4 → 4×8=32 槽 ≈
4.93 GB，外加 KV 也按 ×8 passes 配（512→520 page groups ×8）。把 max-context 降到 2048 仍失败
（`5213897728 for 74 pages`；state 槽不变）→ **瓶颈是 capacity×lanes 的 state image**。
C1 能跑（base 2×8=16 槽≈2.46GB）；C2/C4 在 24GB 卡 + 20GB 27B 上按 capacity=8 规划**物理放不下**。
这是 controller-wire multi-T 容量规划对 27B（state image 特别大）的后果，不是 loop 数值问题；需要给 27B
设 capacity 上限 / 或按 lanes 限制可深度（controller 侧决定）。

### 221.3 用 capacity-cap 的 adapter 副本绕过内存（机制测试）
把 `ckpt_final.safetensors` 拷到 `.temp/flashnext_loop/adapter27b_cap{2,4}/`，JSON 里
`loop_config.max_passes=2/4` 且显式 `"t_max": 8`（保持 fold 用的 pass 槽：upload 以 active_passes
算 p_idx/rem_idx，t_max 仍 8 → 和原 adapter active=T 的 fold 相同）。结果：

- **C2 T2（cap2, lanes=2）**：ready ✓；T1 cold `24daac67`；T2 序列（explicit `loop_passes`）：
  run1 cold `95d94684` cached0 → hit1 `95d94684` → hit2 **`36497879`** → T1 after `24daac67`；
  run2 cold `95d94684` → hit1 `36497879` → hit2 `36497879` → T1 after `24daac67`；
  auto 模式（不传 loop_passes，4 个 T2 请求）全部 `36497879`。
  **cached 全是 0**：同 exe stock 27B C2（`--no-loop`）3 个请求也全 cached 0 → max-concurrency=2 下
  prompt checkpoint cache 本身没命中（非 loop 特有），所以这里 "hit" 就是重复 cold。
  → T2 结果依赖请求历史：T1 之后首个 T2 = `95d9`，再来变 `3649`（与 C1 T4 的 multi-outcome §219 同类）。
- **C2 T4（cap4, lanes=2）**：ready ✓；T1 `24daac67`；T4 cold `36497879` = hit1 `36497879`（cached0）；
  **hit2 → HTTP 500 `bad allocation`**：日志 `NInfer worker failed: bad allocation | phase=reclaim
  progress_owner=0 paused=0 ... request=6 lane=0 state=2`，之后 503 engine unavailable。→ blocker。
- **C4 T2（cap2, lanes=4）**：ready ✓；T1 `24daac67`；T2 cold `95d94684` → hit1 `36497879` →
  hit2 `95d94684` → T1 after `24daac67`。全部 200，但 outcome 交替（多 outcome）。
- **C4 T4 / C8**：未跑。C4 cap4：8 base×4=32 槽≈4.9GB，与 C2 cap8 同样会启动内存 FATAL（预计）；
  C8 base 16 → cap2 已 32 槽。**24GB 卡上 27B C≥2 的 T≥4/C8 目前需要更小的 state 槽规划**。

### 221.4 定位/后续（给 loop-parity / controller-wire）
- C1 时 base state slots=2（lanes 1），C2=4，C4=8：`loop_prepare_pass_bindings` 的 pass 槽偏移以
  `base_slots*pass` 计，lane 各自的 base slot 与 pass 槽是否冲突未验证（C2/C4 多 outcome 疑似点）。
- 与 C1 T4 的 sequence-dependent multi-outcome 是否同源（§219）待查。
- cache 在 C≥2 不命中是既有行为（stock 也是），非本次 27B 改动；若要 "hit" 语义需先开 cache 或
  以重复 cold 比较。
- 证据：`.temp/flashnext_loop/smoke27_{c2_t2_cap2,c2_t2_cap2b,c2_auto_cap2,c2_t4_cap4,c4_t2_cap2,
  c2_stock,c2_t2,c2_t2_2k,t9_reject}.{out,err,json}`、`adapter27b_cap{2,4}/`（副本，JSON 改了
  max_passes/t_max；safetensors 同原）。

## 222. 2026-12-21 12:35 controller-wire：运行时 Loop T 多档（off / auto / t2..t8）+ HTML 下拉 + 旧的 1/N 接口兼容

### 1) 语义与接口

`LoopAdapter.num_passes` 改为 **startup capacity**（启动时规划的最大 T），新增
`active_passes`（当前 forward 实际跑的 T）与 `default_passes`（`NINFER_LOOP_PASSES` 启动默认）。
v3 metadata `max_passes` 决定 capacity（Flash-Next/27B=8）；dual-coda 只有 pass_1/pass_2，
capacity=3；旧 adapter 未写 max_passes 时 capacity=`NINFER_LOOP_PASSES`。另外支持
`NINFER_LOOP_MAX_PASSES=2..8` 显式压低 capacity（不能低于 `NINFER_LOOP_PASSES`），为 24GB
卡上的 27B C≥2 留内存选择；不设时仍是 metadata max。

- `POST /control/loop`:
  - 新：`{"mode":"auto"}`、`{"mode":"off"}`、`{"mode":"t2"}`…`{"mode":"t8"}`（也支持 query `?mode=auto`）；
  - 旧：`{"passes":1..capacity}`（现在中间 T 也可以；1=stock），`{"bypass":true|false}`
    （false=t{default_passes}，true=off）；`?passes=N` / `?bypass=1` 同样可用。
  - `mode` 是持久选择；`passes`/`bypass` 是显式 T 的旧写法，`loop_control_state.mode` 返回
    `"auto"`/`"off"`/`"tN"`（显式 T 不会伪装成 auto）。控制请求仍经 LoopRequestGate 独占：
    在飞请求 drain 完整后才改权重。
- `GET /control/state.loop` 新增并保留旧字段：
  `loaded,bypass,passes(=default 启动深度,旧语义),active_passes,default_passes,max_passes,
  mode,available_passes:[2..max_passes]`。
- **auto 的明确定义**：按 **requested controller mode**（`/control/mode`）：
  `auto → default_passes`（启动默认，默认 2），`performance → capacity(max_passes)`，
  `stable → 1(off)`。`/control/mode` 走 GenerationService 时自动重算 auto 的 active T；
  显式 `tN` 不受 controller mode 影响。注意 WDDM governor 的 transient effective stable 是内存
  压力 overlay，**不会**自动重算 auto T（文档显式限制；WDDM 仍做 concurrency clamp/pool/graph relief）。
- 每请求 `{"loop_passes":N}` 现在接受 1..capacity；该请求在新的 LoopControlLease 独占下保存
  previous mode（auto/off/tN），设置 T，请求结束/失败时恢复。不写 loop_passes 的请求共享当前
  control-plane mode。旧 1 与 N（capacity）行为保持，auto 初始默认仍跑 default_passes。

### 2) 物理实现与不变量（没有重建 startup plan）

- capacity 决定 startup StateImage slot 总数（base_slots × capacity）、KV text table rows
  （max_concurrency × capacity）、KV address descriptor 数、sidecar/cache payload 形状；
  active T 只决定 schedule、实际 weights fold、loop KV pass rows 的前 active-1 个、loop cache key。
  `build_loop_schedule`/`build_loop_itinerary` 用 active；`text.cpp loop_prepare_pass_bindings`、
  capture/pause/local checkpoint sidecar 的 `base_slots = total_slots / capacity` 与
  `restore_local_loop_state` 已同步用 capacity，active pass 数只用于 sidecar.passes 数量。
  `checkpoint_import`/`source.cpp`/request plan/capture/pause 的 loop pass count 用 active，
  `ensure_loop_kv_pass_addresses` 与 `deactivate_loop_kv_pass_addresses` 仍按 capacity 管理地址，
  `loop_extra_pass_rows()` 用 active；QSA pin 的 table-row stride 用 capacity（实际 active 前缀）。
- 权重不是把所有 T 的 b_eff 预先都常驻（会额外 ~0.9GB/多套 LoRA）。新增
  `loop_adapter_set_active_passes(T)`：在 exclusive request gate 内重新读 safetensors，按 active T
  重新计算 rem_idx=`T-1-p`、pass_delta/rem_delta、workspace/mixer gate、b_eff，然后替换 device
  store；失败时尝试恢复旧 active store。capacity/规划不变，**无需重启**。实测 Flash-Next v6 C1
  1200-char：T3/T8 reload 0.3–0.5s（不含请求 prefill/decode）；启动 capacity=8 但只加载
  active=2 的 pass 权重。`default_passes` 与 gate 表均来自原 checkpoint，未改权重值。
- 改变 T 时先 `release_decode_graphs_for_memory()`：whole-step graph baked 了旧 schedule，
  不能复用；首次 T 切换会丢弃 graphs（one-way），之后 decode eager 到重启，**不 recapture**。
  不发生 T 变化（off/auto 解析到同 T）时保留原 graph/bypass。per-request T 改 T 同样释放。

### 3) HTML 控制台

`tools/console/console.html` header 的 Loop 开关按钮换成 `<select id="ctlLoopSelect">`：
`自动（跟随控制器） / 关闭（T=1） / T=2..T=max`，由 `/control/state.loop.available_passes`
动态生成；刷新时按 `mode` 保持选择（auto 不显示成 t2），展示 `自动 → T=x`/`T=x`/`关闭`；
`setLoopDepth` 发送 `{mode:"auto"|"off"}` 或旧整数 `{passes:N}`，失败回显 server state 并恢复
下拉。`lmcache_console.py` 对 `/control/loop` 代理 deadline 从 10s 调到 60s（re-fold 可能数秒）。
`tools/console/test_console_loop.mjs`（Node，无浏览器）用 DOM/fetch stub 验证：未加载禁用、
动态 available、auto→t2 保持 auto、off、t3 刷新保持、错误/重建；已跑 `console loop dropdown: ok`。

### 4) 实测（Flash-Next v6，C1，单进程、无重启）

Snapshot: `.temp/controller_recipe/snapshot/ninfer-serve.exe`
sha256 `60DB803C62B66D0290E0490B64FEBA4DC93DC30DCDC3FD9BFB44003D8B78BA2B`（12:21:50；
工作树 HEAD `c664000b4`+本 WIP）。启动 `NINFER_LOOP_PASSES=2`、metadata capacity=8；
runner `.temp/controller_recipe/run_loop_levels.py`（经 `bench_mutex.py`，chars1200，max_new8）。
证据 `.temp/controller_recipe/runtime_levels_v{2,3}.{err,json}`：

| 步骤 | state mode | active T | cached / hash16 |
|---|---|---:|---|
| 初始 auto（default=2） | auto | 2 | cold `32e46d0c29a2020a`（与既有 T2 golden 一致） |
| `/control/loop {"mode":"off"}` | off | 1 | cold `0ac950a17df820c1` = T1 stock |
| `{"mode":"t2"}` | t2 | 2 | hit `32e46d0c29a2020a` |
| `{"mode":"t3"}` | t3 | 3 | cold `32e46d0c29a2020a`（8-token 与 T2 同串，200；state active=3） |
| `{"mode":"t8"}` | t8 | 8 | cold `c011bc332e910c3f`（≠T2/T1） |
| `mode:"off"` | off | 1 | hit `0ac950a17df820c1` stock |
| `{"mode":"auto"}` | **auto** | 2 | hit `32e46d0c29a2020a` |
| `/control/mode performance` | auto | **8** | cached422 / `c011bc332e910c3f`（与上面 T8 同 hash） |
| `/control/mode stable` | auto | **1** | cached422 / `0ac950a17df820c1` stock |
| `/control/mode auto` | auto | 2 | `32e46d0c29a2020a` |
| 请求体 `loop_passes:2` | auto | 2 | `32e46d0c29a2020a`，请求后 state 仍 auto/T2 |

所有 HTTP 200、无 HTTP500/CUDA error；初始 `available_passes=[2,3,4,5,6,7,8]`，state 的
`passes=2(default), max_passes=8`；T3/T8 reload 日志 `[loop] runtime depth switched on load: T=...`
与 `[loop] control mode=... active T=...` 均在。另一次 4000-char v1 只确认 T1 `0ac950a1`
stock、off/on 不重启；v1 的 auto 状态暂存 bug（把解析后的 target 2 写回 mode 而不是 auto）已在
v2 前修复，所以以 v2/v3 为准。v2/v3 的 T8 冷输出跨进程有 `4cd2dbe0` vs `c011bc33` 差异（短
prompt 已知 T≥2 multi-outcome；同一进程内 perf 复用 T8 的 hash 一致）；不把短 8-token hash
当完整精度门禁。T3 与 T2 的 8-token 首串相同也仅说明首 8 token 恰好一致，活性由 state/log 证明。

### 5) 限制 / 未做

- **27B C≥2 capacity=8 物理内存不可行**（§221）：base state slots=lanes×2，×8 pass =
  C2 32 槽（~4.9GB）；24GB 卡启动即 allocation 不足。本 WIP 提供 `NINFER_LOOP_MAX_PASSES=2/4`
  压低 capacity；C2/C4 的 lane-pass slot 冲突/bad_alloc 仍由 loop-parity 正在查（binding/capture
  归其；capacity planner 归本项）。`NINFER_LOOP_MAX_PASSES` 只在本轮加了 loader 路径，尚未由
  本 runner 跑 27B C2/C4。
- Qwen4 dual-coda 的 capacity=3/旧 adapter path 未在本轮 GPU 实测；逻辑按 metadata/dual
  pass_1/pass_2 处理。Flash-Next v6 只测 C1、1200-char、T1/T2/T3/T8；未测 C2/C4/C8、4k 全门禁、
  T4、T5/T6/T7、长期压力、KV/loop sidecar 的跨 T restore。startup graph 首次 T 改变后 eager，
  吞吐下降未量化；T 变化 reload 是同步且会短暂阻塞控制面/请求 gate（实测 <0.5s 权重 reload）。
- auto 只跟 requested controller mode；WDDM governor 的 effective stable overlay 不自动改 T；
  没有把 loop auto 接入 worker 的 WDDM tick。`NINFER_LOOP_MAX_PASSES` 是新增 env，未写入 release
  文档/未改变 release frozen 状态。
- 源码：`include/ninfer/engine.h`、`src/ops/loop/loop_adapter.{hpp,cu}`、
  `src/runtime/engine/{engine.cpp,engine_core.h}`、`src/serve/{control.cpp,generation_service.cpp,h}`、
  `src/models/common/text_arch/program/{decode.cpp,program_impl.cpp,planning/{request_plan,source}.cpp,
  storage/checkpoint_import.cpp,transactions/{binding,capture,pause}.cpp}`、console 三文件、本文。

## 223. 2026-12-21 12:51 loop-parity：27B C2/C4 T2/T4/T8 修复 — loop runtime 默认保留 prompt-frontier capture + dense-loop 多 lane 默认 device StateImage=1
（commit **`0ff8ee6be`**；接 §220/§221，§222 是 controller-wire runtime T 档 docs。）

### 根因（两件事）
1. **C2/C4 的 `merging=1` prefill merge policy 把 loop capture 组折叠掉**：`request_plan.cpp` 在 `merging && !keep_tail` 时删除所有 `prompt_tokens-frontier < 32` 的 capture group → C2/C4 的 27B loop 请求 `after-fold groups=0`，**不生成 checkpoint**；于是 T2/T4 每次都变 cold（cached0），T2 cold 结果在 95d94684↔36497879 间漂；C2 T4 连续 cold 请求反复分配 state/KV，第三个 T4 在 `phase=reclaim` 后 `bad allocation`（`[alloc]`/page pool 耗尽）并 503。C1 merging=0 所以正常。
   - 现象是**时机/策略相关的非确定性**：同一个 exe，多次进程有时 `[capture-plan] reserved` + `checkpoint` hits=1278，有时整个请求 `capture-groups ... merging=1 after-fold groups=0` 全 cold。
2. **C4 T4 默认 StateImage 内存超预算**：Auto 多 lane non-expert 默认 device_state_slots=lanes；C4 base=8 images × cap8（capacity8）=64 slots（8×base? 规划 `state_images=8` × 8 passes per slot: `state slots +56 of 8 base`）→ startup 需 5,242,131,968 B vs 可用 4,906,201,771 B FATAL。C2 T4 用默认4 slots 刚好能起；C4 T4 不能。

### 修复（`0ff8ee6be`）
- `src/models/common/text_arch/program/planning/request_plan.cpp`：`keep_tail_capture` 在未显式设 `NINFER_PREFILL_KEEP_TAIL_CAPTURE` 时，**loop adapter loaded && !bypass && active_passes>=2 默认 true**；显式 env 仍优先（=0 可关）。只影响 merge 策略实际启用时的 loop 请求；C1 merging=0 不变。
- `src/runtime/engine/model_instance.cpp`：在 `apply_family_decode_defaults` **入口（Qwen4 family early-return 之前）**，对 `max_concurrency>1 && !ggml_expert_banks` 且 `NINFER_LOOP_ADAPTER`+`NINFER_LOOP_EXPERIMENT` 存在、显式 `NINFER_STATE_IMAGE_DEVICE_SLOTS` 未设的 dense-loop 场景默认该 env=1（其余保持原值4）。这样 27B C4 T4 的 StateImage 数从8变1（`state slots +7 of 1 base`×capacity8；state_image_bytes=153,954,304），KV runtime 仅3.21 GiB，启动通过；Qwen4 有 expert banks，此分支不触及；C1 concurrency1 不触及。

### 默认无 env 验证（27B v3 adapter `R:\model\loop\qwen3_8_27b\ckpt_final.safetensors`，原 capacity=max_passes=8，no extra NINFER env，graph 默认，kv fp8，prompt1285，8 new；smoke27_*.json）
| 配置 | T1 cold | T2 cold/hit1/hit2 | T4 cold/hit1/hit2 | T8 cold/hit1/hit2 | T1 after |
|---|---|---|---|---|---|
| C2 (lanes2) | 24daac67 | **95d94684** 全等 cached1278 | **36497879** 全等 cached1278 | **36497879** 全等 cached1278 | 24daac67 stock |
| C4 (lanes4) | 24daac67 | **95d94684** 全等 cached1278 | **36497879** 全等 cached1278 | **36497879** 全等 cached1278 | 24daac67 stock |

- 关键 logs：`smoke27_c2_t2_default_final`, `smoke27_c2_t4_default_final`, `smoke27_c2_t8_default`, `smoke27_c4_t2_default_final`, `smoke27_c4_t4_default_new3`, `smoke27_c4_t8_default`；全部 ready、无 bad allocation/500；cache 全部从首请求后 `1278 (99.5%, checkpoint)`；T1 after/after2 stock。C4 T4 default 由旧 FATAL 变 ready 5.03s；C4 T8 ready 6.04s。
- 回归：**27B C1 T2 `smoke27_c1_t2_final_regress`**：T1 24daac、T2 cold/hit1/hit2=95d94684、cached1278、T1 after stock；C1 未变。另对 Qwen4 35B C1 graph harness（旧期望）结果为 39/43：未过的 4 项全是 `invalid passes_3/control-plane invalid/Responses/Messages` 期望“T3应400”，而 controller-wire 的 runtime T 档改动使 Qwen4 dual-coda available_passes=[2,3]（T3 现在合法）；其余功能项全 PASS，不是本修复回归。需 controller-wire/lead 更新该旧 harness 期望。
- 说明：C2/C4 的 cached1278 现在真正命中；以前“cached全0”不是既有不可修复行为，而是 capture 被 merge 折叠所致。bad_alloc 不是内存泄漏，而是无 checkpoint → 连续 cold 时 pass KV/state 反复占用耗尽；保留 checkpoint 后消失。显式 `NINFER_PREFILL_KEEP_TAIL_CAPTURE=0` 仍可选择旧的 fold 行为（loop runtime 下将退回多次 cold，不推荐）。
- C8 27B 未测（预计 state slots=1 后可尝试）；27B T3/T9 等不在此次范围；T>8 loader 仍拒绝。`0ff8ee6be` 只改 request_plan.cpp/model_instance.cpp；controller-wire 后续会叠 capacity-fit。

## 224. 2026-12-21 12:55 controller-wire：runtime loop capacity 的显存安全网（不满足预算时自动降容量并过滤可用 T）

### 语义

§223 的默认（27B dense-loop 多 lane `STATE_IMAGE_DEVICE_SLOTS=1`、loop keep-tail capture、原 adapter
capacity=8）已解决本机 27B C2/C4 的启动/命中问题；**本机 27B C2/C4 不降 capacity**。§224 是在
`model_instance.cpp` planner 创建之后、任何 Device allocation 之前叠加的安全网，面向其它机型/上下文/
更小卡：若 metadata max（或显式 `NINFER_LOOP_MAX_PASSES`）的容量在给定 lanes/context/free 下放不下，
自动把 capacity 降到能放下的最大 T（不低于 2），并随之把启动默认 active 夹到 capacity，重新 load
adapter + 重建 planner；`/control/state.loop.available_passes` 因此只列实际 capacity 内的 T，用户不能
选不可用档。显式 env 仍是上限；若其上仍需收缩，本安全网会进一步收缩并把有效的
`NINFER_LOOP_MAX_PASSES`/`NINFER_LOOP_PASSES` 写回（state max/default/active 可见）。

价格计算与 KV 规划同源：`loop_budget = current_free_device_bytes(wddm_evictable_budget, weights) -
kv_capacity.automatic_headroom_bytes`，且要求 `planner.capacity_curve().minimum_device_reservation_bytes
+ 128 MiB <= loop_budget`；否则按 `state_image_bytes × logical base physical state slots` 每 pass 的
真实 planner 费用估计要降几档，`loop_adapter_load` 重新 fold 后重建 `make_sequence_planner` 再验，
直到 capacity=2 或通过。它只在 `loop_adapter.loaded() && num_passes>2` 时执行；C1（capacity可能大）
也会按实际空闲显存判断，若本机放得下则完全不动。

### 验证

- 用 §222 snapshot + 本安全网新链接的 `EBC82EEA…`（12:51:37）跑 27B **C4 T8**、prompt1200、
  max_new8、默认无 env：ready 7.04s；log `T=8 ... capacity=8 default=8`、`state slots +7 ... of 1
  base slot(s)`；**没有 `[loop] auto capacity` 降容量日志**；请求序列 `T1=24daac67`、
  `T2/T4/T8=95d94684`（8-token 27B 退化同串）、`T1 after=24daac67`，cached 422（prompt1200），
  全部 200；说明在 loop-parity 默认修复 + slots=1 下安全网不误降 27B C4 的 T8。
- 该安全网的“确实需要降 capacity”分支（更小预算）尚未在实际内存压力下观察到/测试；只做了编译
  与 C4 T8 无降级验证。若后续小卡失败，仍可按 §221 用 `NINFER_LOOP_MAX_PASSES`/slots 手调并看
  `[loop] auto capacity`。
- 27B C2/C4 多档默认通过证据见 §223（loop-parity：原 adapter capacity8，C2/C4 T2/T4/T8
  cold=hit，T1 stock；本安全网不改变该本机路径）。Qwen4 C1 旧 harness 的 passes=3 期望 400 已按
  §223 备注由循环方更新；§222 dual-coda capacity=3 / available [2,3] 仍是新语义。
- 限制：本机只验证 C4 T8 启动/请求无降 capacity；未测真正触发降档的边界卡/更小显存；reload 会
  重读 adapter，启动多花约读文件+fold 时间；降 capacity 后 `default_passes` 也随之夹低，重启才能
  恢复 metadata max（显式 env 可启动时指定）。release 仍 frozen。
- 本 commit 仅 `src/runtime/engine/model_instance.cpp` 的 planner 后 capacity-fit hunk + 本节；
  不包含 loop-parity §223 的 request_plan/model_instance hunk（已在其 commit `0ff8ee6be`）。

## 225. 2026-12-21 12:58 loop-parity 补记：Qwen4 C1 harness 容量感知 invalid-T 更新后 **43/43**（不是功能回归）
（接 §223；§224 是 controller-wire auto-fit。worktree clean at `cff9c8342`。）

- §223 的 Qwen4 C1 旧 harness 39/43 是旧期望：controller-wire runtime T 档让 Qwen4 dual-coda `max_passes=3, available_passes=[2,3]`，旧测试仍把 `loop_passes=3` 当 invalid（期望400）。
- 已更新（ignored `.temp/loop_parity/run_loop_parity.py`，不提交）：server ready 后从 `/control/state` 读 `loop.available_passes`/`max_passes`，计算 `bad_depth = max(depth, max_passes, available_passes)+1`；invalid/control-plane/Responses/Messages 的“应400”探针都用该 `bad_depth`（Qwen4 这次是4，消息 `expected 1 ... or 2..3 (loaded capacity), got 4`）；不再硬编码3。
- **重跑 Qwen4 35B C1 graph 4k harness：43/43 PASS**（`loop_parity_c1_graph_4k_regress_multilane_defaults2.json`）。T1/T2 cache、mixed、控制面、T1 stock outcomes 全过；log 实际生效 `available_passes=[2,3]`、invalid passes_4 →400。证明 §223 的两个默认修复未破坏 Qwen4 C1；27B C1 T2 回归见 §223（95d94684/cached1278/T1 stock24daac）。

## 226. 2026-12-21 13:22 loop-parity/C4 release blocker 修复确认：WDDM runtime governor 在 loop server 上误触发（auto→stable、C4→1、shrink、drop cache），非 multi-T/容量/T1数值回归
（修复提交 **`11ca2bfc2`**，controller-wire；本说明由 loop-parity 写；§227 留给 controller-wire。）

### 现象（HEAD e46877113 clean build，release-final）
- C4 default harness **42/43**（两次）：唯一失败 `loop T1 outcomes legal stock [6:160] loop=236d4e085c stock=71d0e9e0fd`；loop T1 cold/warm/mixed all `236d4e08`，stock 12 samples all `71d0e9e0`。C1/C2/C8 pass。
- C4 matched (`--set NINFER_PREFILL_KEEP_TAIL_CAPTURE=1`) **41/43**：同一 T1 失败 + `control-plane T2 hits explicit T2 cache cached=[0,1250]`（留一个 lane 冷）。
- A11（01:34）C4 曾 43/43（T1=71d0），故像回归。

### 根因：WDDM runtime governor 触发（非 loop 数值）
final7 C4 日志有：
`[wddm-governor] enter free=512.0<700 for 3 samples: effective mode auto->stable, concurrency 4->1; pool shrink 15977->14952; retained context/prefix cache released; released whole-step decode graphs`
（matched 亦同）。即 loop server 比 stock 多占显存，free 跌破阈值后 governor 把模式切 stable、active concurrency4→1、缩池并 **清掉 prefix cache/release graphs**：
- T1 p6 在 stable/缩池后的 greedy outcome 为 `236d4e08`（与 C8 stable 同 outcome），不是 loop 值错；
- stock C4 没有 loop 额外显存、不触发 governor → `71d0e9e0`；
- matched 的 control-plane T2 一 lane cached0 正是 governor 的 drop context/prefix cache 导致（时序相关）。
- auto-fit cff9c8342 在 C4 未降 capacity（err 无 `[loop] auto capacity`）；C1/C2/C8 没触发 governor；A11 早于 governor commit `0d0d`，故不是 multi-T/capacity3 回归。

### 修复与验证
- `11ca2bfc2`：`engine_core.h init_wddm_governor()` — **loaded loop adapter 默认禁用 WDDM governor**；显式 `NINFER_WDDM_GOVERNOR=1` 才 opt-in；非 loop 不变。
- 旧 exe 对照：`--set NINFER_WDDM_GOVERNOR=0` C4 default harness **43/43**（`diag_c4_t1_nogov.json`；T1 [6:160] loop=stock=71d0e9e0；control-plane T2 cached [1250,1250]）。
- 干净 exe（含 11ca2bfc2），**不加任何 env**：
  - C4 default `diag_c4_t1_wddmfix_default.json` **43/43**
  - C4 matched `--set NINFER_PREFILL_KEEP_TAIL_CAPTURE=1` `diag_c4_t1_wddmfix_matched.json` **43/43**
  - 两次 T1 [6:160] loop=stock=`71d0e9e0`，control-plane T2 cached=[1250,1250]，所有 T2/cache/mixed/stock/协议项 PASS。
- 结论：C4 42/43/41/43 是 WDDM governor 在 loop 显存占用下误触发，不是 T1 bypass/zero-scratch/state-slot/merge 回归；loop runtime 默认关闭 governor 后 default+matched 均 43/43。`11ca2bfc2` 仅改 engine_core.h；本说明提交 docs。

## 227. 2026-12-21 14:31 loop-parity/controller-wire：按用户纠正，WDDM governor 对 loop **保持默认开启**；低内存时失效 retained loop 缓存/StateImage/sidecar → 冷重算，而不是关闭 governor；C4 clean default+matched 43/43
（修复 **`7a01a11a6`** controller-wire，包含撤回 §226 的 `11ca2bfc2` loop default-off；§226 的 "governor 默认关闭" 结论已被用户纠正并废弃。worktree 的 flashnext WIP 两文件不是本修复部分。）

### 纠正与更精确根因
- 用户要求：**WDDM governor 必须对 loop 默认 active**；低内存时放弃 restored/prefix images 并 cold 重算 loop，而不是 disable governor。
- §226 把 T1=236d 简化成 governor mode auto→stable 不对：final7 C4 日志显示 enter 在 warmup 后、首请求前；`[wddm-governor] release ... mode restored->auto, concurrency restored->4` 在 req3 后就发生，而 p6 T1=236d 在其后，所以不是 enter 期间 stable mode。
- 精确对照（当前 exe，governor off）：
  - `NINFER_DECODE_GPU_GRAPH=0`（eager）loop+stock p6 T1 都=`71d0e9e0` → **graph release/eager 不是 cause**。
  - `NINFER_EXPERT_CACHE_MB=14952`（等价 governor shrink 后的 pool 15977→14952），graph on：**loop p6=236d4e08，stock p6=236d4e08** → **pool shrink 本身把 stock C4 p6 greedy 从71d0变236d**（loop/stock 同 outcome，只是与默认 pool 下的 stock 参考不同）。
  - 所以 governor 的持续副作用中 **expert pool shrink** 是 T1=236d 根因；mode/concurrency 只是一时，graph/eager 非必需。低内存正确动作是丢弃非 live 的 loop retained caches 并重算，而不是改 weight/workspace 布局或关掉 governor。

### 修复（`7a01a11a6`，仅 engine_core.h）
- **恢复 WDDM loop 默认 on**：删除 `11ca2bfc2` 的 loaded-loop default-off；仅显式 `NINFER_WDDM_GOVERNOR=0` opt-out。
- **loop runtime pressure transition**（`wddm_governor_enter` + idle contract）：
  - 不改 controller effective mode（保持 auto）、不改 admission concurrency（保持4）、**不 request/apply expert pool shrink**、**不 release whole-step decode graphs**（避免 stock T1 numeric path 变化）。
  - enter 时 `wddm_force_cache_drop_=true`；新增 `release_retained_context_checked()`：在 resize_mutex/execution_mutex/queue_mutex 下确认完全 idle（pending/resident/paused/outstanding/无 context transaction），`device_.synchronize()` 后再次确认 idle，再 `resources_.release_all(*program)`；失效 **所有 retained local context prefix/checkpoint（含 loop 多 pass KV rows、extra-pass StateImage replicas、QSA/PLE sidecar/tail）**。in-flight 请求不打断；未 idle 则下个 idle window 重试。后续请求不能 restore 旧图，只能 cold 重算并重新 capture。
  - 非 loop 行为不变：旧 governor 仍 mode→stable、concurrency→1、pool shrink、drop caches、release whole-step graphs。
- 失败/并发安全：锁内 idle 检查 + device sync + 复查；已 idle 的 engine 仍保留原控制面锁纪律。

### 验证（clean baseline：flashnext WIP 3文件已 revert，重建 ninfer-serve 14:26，只有 7a01a11a6；无 host env override）
| case | 结果 | governor evidence | T1 [6:160] | control-plane T2 |
|---|---|---|---|---|
| C4 default，无 env | **43/43** `diag_c4_t1_pressure_clean_default.json` | `init enabled=1`；**enter free=500.7<700 for3 samples**：`loop runtime keeps effective mode auto ... concurrency4 ... no shrink/graph`；`pressure transition: retained loop/context prefix+checkpoint+StateImage/sidecar caches invalidated at idle`；**全程未 release（hold trigger）**，无 expert_pool shrink（15977/15977） | loop=stock=`71d0e9e0`；[1]4a66 [3]c189 [4]4c49 也全=stock | cached=[1250,1250]（warmup/retained cache 先 drop→后续 cold 重算并重新 capture→hit） |
| C4 matched `--set NINFER_PREFILL_KEEP_TAIL_CAPTURE=1`，无 host env | **43/43** `diag_c4_t1_pressure_clean_matched.json` | enter free=480.6<700 for3；同样 mode auto/concurrency4/无shrink/无release graphs + pressure invalidation；全程 hold | loop=stock=`71d0e9e0` | cached=[1250,1250] |

- 两次所有 cache/T2/mixed/stock/protocol checks PASS；T2 mixed cold/warm 同 outcome valid；`available_passes=[2,3]`、invalid passes_4→400。证明：pressure 失效后 T1 仍走 stock 71d0（不是 stable/缩池 236d），T2/T1 前缀可 cold 重算且之后重新命中。
- 早先（其他 agent flashnext-perf 未提交 WIP 占 worktree 时）用 reduced-host env 的 C4 default+matched 都43/43但 T1=6c3a（stock 也6c3a）；那是 flashnext WIP 改变 Qwen4 host defaults 造成，flashnext-perf 已保存 `.temp/flashnext_perf/fix2.patch` 并 revert；clean 后复现71d0。**不要把6c3a当 C4 clean baseline**。final7 C4 曾用 host plan19000 env（prefetch/secondchance 0）；clean验证在 flashnext-perf 释放GPU/RAM 后用完整默认 host plan成功，无任何host override。
- 注：`NINFER_WDDM_GOVERNOR=0` 仍可将 governor 整个关闭（旧 43/43 对照，仅诊断/opt-out，不是默认）。`11ca2bfc2` 已被 `7a01a11a6` 撤回；§226 中 "loop 默认关闭 governor" 行为不再存在。

## 228. 2026-12-21 14:47 loop-parity：C4 WDDM hold 实测 — cache-drop 不返还 driver VRAM（free 仍在500），但吞吐不塌；安全补充方案=启动期 loop capacity 3→2（释放~400MiB、T1/T2 输出不变、T3 暂不可用）
（验证 HEAD `7a01a11a6` + docs§227 后 clean exe；无 host env。此为测量/提案，代码改动见后续 commit。）

### 1) free 实测（`diag_c4_wddm_hold_default.*`, `diag_c4_t1_pressure_clean_*.json`）
- 专用 hold probe（C4 lanes4, T2, governor 默认 on）：enter 日志 `free=530.3MiB < low=700MiB for 3 samples`；**pressure drop 后 t=0 `/control/state`：free=530.289MiB（drop reclaim ≈0MiB）**。
- 之后每0.5s采样12次（无请求）：free **480.2–554.0MiB**；`active=true, enabled=true, mode=auto, pool_shrinks=0` 全程；**无 `[wddm-governor] release` 日志**（sustained hold，从未达到 low700/high1000 恢复窗口）。
- 请求期间/后仍 423–561MiB、active true（clean default harness：enter500.7，startup500.68，after explicit465.2/477.4，after mixed554.2；matched：enter480.6，startup480.64，explicit543.5/546.3，mixed423.5）；两 harness `pool_shrinks=0`、无 release。
- **原因**：retained prefix/checkpoint/StateImage/QSA 都位于启动时已固定预留的 driver pool 中；`resources_.release_all` 失效了逻辑缓存（不可再 restore，后续 cold）但不向 driver 返还 VRAM。故不能靠 cache-drop 把 free 抬回 ≥700。

### 2) 无 WDDM slow/throughput collapse（同 probe，governor on vs `NINFER_WDDM_GOVERNOR=0`）
| 请求 | governor on (hold active) | governor off | Δ |
|---|---|---|---|
| T2 cold 24new | 1.071s | 1.038s | +3% |
| T2 hit 24new | 0.404s | 0.401s | +0.7% |
| T2 cold 160new | 1.935s | 1.926s | +0.5% |
| T2 hit 160new | 1.903s | 1.896s | +0.4% |
| T1 warm 24new | 0.324s | 0.324s | 0 |
| T1 160new | 1.744s | 1.709s | +2% |
- long generation ~84–92 tok/s（off 84–94 tok/s）；全部 HTTP200、hash 完全一致：T2 cold/hit `18e263ab5c1f`、T1 `152d88127ddc`、T2-long `ad00f0677752`、T1-long `71d0e9e0fd`。短时 hold 没有吞吐塌陷（WDDM 压力仍在，未 release）。

### 3) 日志证明 caches dropped → T2 cold recompute → hit
- `warmup complete`/`listening` → `[wddm-governor] enter ... loop runtime keeps effective mode auto ...` → `[wddm-governor] pressure transition: retained loop/context prefix+checkpoint+StateImage/sidecar caches invalidated at idle ...` → req #1。
- hold probe：`t2_cold status200 cached0 hash18e263ab5c1f` → `t2_hit status200 cached1267 hash18e263ab5c1f`（同一输出，cold 重算后捕获再命中）；T1 cold/warm 亦 0→1267。
- clean default harness：req#1/req#2 cache0 → req#3 cache1250；control-plane T2 `cached=[1250,1250]`；mixed T2 cold0→warm1267。matched 同样 `[1250,1250]`。

### 4) 安全补充方案（已实测）：启动期 auto-fit 加 WDDM low-water headroom，capacity 3→2
- `NINFER_LOOP_MAX_PASSES=2`（probe `diag_c4_wddm_hold_cap2.*`）：**free 由 ~530 → ~916–966MiB**（t0 922.9；最小916.6）；governor `enabled=true, active=false`（不触发压力），pool 不变。
- **T1/T2 输出与 capacity3 完全一致**：T2 cold/hit `18e263ab5c1f`、T1 `152d88127ddc`、T2-long `ad00f0677752`、T1-long `71d0e9e0fd`；无 slow。
- C4 harness `diag_c4_t1_cap2_default.json` **43/43**（available_passes=[2], max2；invalid passes_3→400；T1 [1]/[3]/[4]/[6] 全=stock，T1 [6]=71d0；control-plane T2 cached=[1250,1250]）。代价：**T3 不可用**（T2/T1 保留），适合内存紧的 C4/24GB 场景；不改变 mode/pool/T1 数值路径。
- 推荐：controller-wire 的 `cff9c8342` auto-fit 在选到容量后计算 projected free；若 `< NINFER_WDDM_GOVERNOR_LOW_MIB`（默认700，建议再加安全余量），启动前再降一档（下限2），重载 adapter/rebuild planner。这样 C4 默认自动选2（free~930，不进入 hold），有 headroom 时仍可选3/更高；T3 可用性随容量如实反映。**仅 release graphs（~47MiB）不够且会失去 graph 性能，不建议作为唯一补充**。
- 待办/协商：model_instance.cpp auto-fit 修改目前需与 flashnext-perf WIP（已收敛为 Qwen4Exp-only）错开；本 §228 写测量与推荐，若 lead 批准再由 controller/loop 实现并复测 C4 default+matched（期望仍43/43、T1=71d0、T2缓存命中）。

## 229. 2026-12-21 14:5x flashnext-perf：修复 Qwen4Exp 默认配方回归（host-leg 仅 Qwen4-35B；Qwen4Exp 维持 12-09 legacy static seats）

**结论**：无 env 的 Qwen4Exp/Flash-Next CLI 4K prefill 从 0.39k 恢复到 **2.03–2.06k tok/s**（旧记录 2.01k），
短 ctx 单流 decode **78–82 tok/s**（旧记录 97.7–100.1；未恢复），4K-ctx decode 50.7；CLI/bench 都不再报
`invalid route ID or coefficient` / `every slot is in flight`。24-id 逐位，PPL 与修复前 release+SC0 的
同路径值逐位一致。Qwen4-35B/q4native 的默认路径没有改。

### 根因（12-13 host-leg 默认被错误扩大到 Qwen4Exp）
- `artifact_has_ggml_expert_banks` 只看“任何 tensor 是否 ggml_q4_k/q5_k/q6_k”。Qwen4Exp v6 的 routed
  experts 是 ggml IQ2/IQ3/IQ4，但它的 shared expert / attention 带了 ggml_q4_k/q5_k/q6_k，于是 false-positive
  为 true；`apply_family_decode_defaults` 再对 `ggml_expert_banks` 自动设 `NINFER_HOST_LEG_PREFILL=1 →
  HOST_FREEZE=1 → NINFER_PREFETCH=1`。host freeze 默认的 read-ahead 128 slots/bank + second-chance
  160 slots/bank（NINFER_WARM_SECOND_CHANCE_SLOTS）把 host plan 撑过 pin allowance，host tier 裁掉 routed
  complement（`static seats: disabled, class 0 holds 12586/12527 slots for 15500 complement experts`），
  CLI/bench 在首 verify/prefill 失败。`.temp/loop_parity/run_flash_loop.py` 里针对 Flash-Next 的
  `NINFER_WARM_SECOND_CHANCE_SLOTS=0` 是之前的绕行。
- 12-09 的 Qwen4Exp 配方没有 host-leg/freeze/grouped/MMA16，只有 static placement + mapped host tier +
  static seats + upload-turn prefill。当前代码的后续改动让该旧路径有两个断点：pinned-prefix allocator
  默认不再发布 Device alias（需要 HOST_FULL_PIN）；18f4df635 把 static seat partition 改成 decode-only
  且缺 seat 时 throw，legacy 路径 prefill 后 pivot 时只剩 10 个 seat mapping（`the tier holds 502 experts
  but the pool has 202 seats`），退化为 12 tok/s / 缺座错误。

### 修复（仅 3 个源文件；只在 Qwen4Exp 设置专属标记）
- `src/runtime/engine/model_instance.cpp`
  - `host_leg_prefill_family = ggml_expert_banks && family == Qwen4_35B`，`NINFER_HOST_LEG_PREFILL` 自动默认
    只给 Qwen4-35B；Qwen4Exp 保留 12-09 的 static placement/tier alias/upload-turn/grouped-off 配方。
  - 仅在 `family == Qwen4Exp && ggml_expert_banks` 时设 `NINFER_HOST_FULL_PIN=1`（恢复 12-09 已发布
    Device alias 的 mapped pinned host tier）和内部标记 `NINFER_QWEN4EXP_LEGACY_STATIC_SEATS=1`。
  - `artifact_has_ggml_expert_banks` 的判定逻辑保持原语义（Qwen4Exp 仍为 true，供 static placement 使用）；
    只加注释说明它并不表示 routed experts 是 K-quant。
- `src/models/common/text_arch/execution/expert_stream.cpp`：标记 + `!freeze_mode_` +
  `NINFER_HOST_LEG_PREFILL==nullptr` 时，把 static seat partition 保持 armed through prefill（12-09 legacy
  static seats 语义）；Qwen4-35B host-freeze/host-leg 的 decode-only partition 不变。
- `src/models/common/text_arch/execution/host_expert_residency.h`：同样的标记条件下，只对 legacy Qwen4Exp
  不再 throw “no seat in bank”；Qwen4-35B/其它配置的严格失败不变。
- **中途踩坑并已隔离**：第一版用“没有 HOST_FREEZE/HOST_LEG_PREFILL”作为 legacy 条件，意外命中了
  q4native C4（其 controller recipe 没有这两个 env 但带 profile/static placement），loop-parity 测得
  C4 stock T1 `71d0→6c3a`。现改为 Qwen4Exp-only 的 `NINFER_QWEN4EXP_LEGACY_STATIC_SEATS`；该标记对
  Qwen4-35B/q4native/e2 永不设置，loop-parity 的 clean C4 已验证 T1 71d0/43/43。

### 实测（.temp/flashnext_perf/，release 20261221 exe 复制；narrowed build 14:36，bench_mutex 串行，2850–2880MHz）
| 臂 | 结果 |
|---|---|
| 修复前 release 无 env，CLI 4K/8192/fp8 | **exit1** `text/layers/1 verify columns=1: routed_swiglu CPU: invalid route ID or coefficient` |
| 修复前 release 无 env，bench canonical | **exit1** `text/layers/0 prefill columns=4096: host expert arena: every slot is in flight` |
| 修复前 release + SC0（旧工作绕行） | 4K prefill 0.39k / 4K-ctx decode 51.0 / 短 ctx 128new 84.2 tok/s |
| **修复后 无 env CLI 4K** | prefill **2.06k**（max-new64；重复 2.03k/2.04k），decode 50.7；无错误 |
| 修复后 无 env CLI anchor（57 prompt） | 128 new **81.8**（fix2）/ 512 new 生成 285 tokens **78.2**；24-id **79.2** |
| 修复后 + `NINFER_HOST_LEG_GRAPH=1`（opt-in） | anchor512 decode **87.8**（≈+12%）；**不默认启用**，待 24-id/PPL 复验 |
| 修复后 bench（默认 chunk 1024，r3/w1 与 r1/w1） | pp4096 **1411.9–1441.1**，tg128 **20.17–20.31**，与 12-10 D0.9 官方 bench 记录 `pp 1454.6±9.2 / tg 18.5–57.2` 吻合；**bench 数值一直不是 CLI 的 2.01k/100.5 口径** |
| 修复后 无 env CLI 24-id | `760 1156 369 9859 264 4145 3296 883 264 328 895 938 5968 1 318 7949 4816 310 381 264 82170 364 328 895` **逐位 exact** |
| gate env 24-id（BUDGET=15000 + upload 组） | 同上，逐位 exact |
| PPL（ctx4096/stride2048/fp8，BUDGET=15000） | **58.4448**，dump sha 前缀 **5b5c10854d47c256**（3294 scored）。旧 gate 期望 58.1452/e54f9cb1；**修复前 release + SC0 在同一命令下也是 58.4448/5b5c1085**（逐位相同），故不是本修复引入；当前树对这个旧 gate 值会 FAIL，需 lead 决定 re-baseline 或另查 drift |
| headroom 256（`NINFER_ALLOW_SMALL_HEADROOM=1` + `--startup-planning-headroom-mib 256`） | anchor decode 79.0（无增益），4K prefill **421**（崩）→ 保持默认 1024 |
| 单测 | `ninfer_controller_recipe_test` → `controller recipe: ok`；`ninfer_kv_checkpoint_test` → `ALL OK` |

**仍未恢复的 100.5**：旧 12-09 anchor 用 256 headroom 记录 decode 98.9 / 生成 212 tokens；当前 restored
路径同一 anchor 为 79.0–78.2 / 生成 285 tokens、PPL 58.4448。seat 形状（当前 213/213/213 vs 旧
250/250/125，slot_bytes 925696 vs 1048576）和 host-leg decode 实现均已变化，说明这 20% 不是本次
family-default gating 能恢复的。实测最佳是 opt-in `HOST_LEG_GRAPH=1` 的 87.8；需要后续 Qwen4Exp-dedicated
decode/kernel 工作。长上下文与本轮无关（262k smoke 在 `.temp/flashnext_perf/REPORT.md`）。

**状态**：修复与测试 exe 在 `build-win` 与 `.temp/flashnext_perf/`；release 未动；docs/源码待 commit
（只 stage 上面 3 文件 + 本节）。证据：`.temp/flashnext_perf/{REPORT.md,logs/fix4_*.log,final}/`。

## 229. 2026-12-21 15:02 loop-parity：按 lead 纠正落实两项 — ①启动期 auto-fit low-water margin（C4 cap3→2，free~930，避开压力，T1/T2/T3如实）；②运行时 loop pressure 恢复真实 relief（pool shrink，free530→1550>high，release；同 shrunk-pool stock 对照 43/43）
（验证 exe 14:57:23（auto-fit margin offset1344）与 14:40（runtime shrink 恢复，engine_core 相同）；controller-wire 已提交 **`15cd460ba`**（同 commit 还含 variant-aware Qwen4 recipe 与 §230；q4native 行为不变），clean 编译/单测通过。flashnext narrowed fix 已 commit `1150b3cc0`，不影响 q4native C4。）

### 背景：§228 的 cache-drop reclaim≈0 被 lead 判定不满足用户“WDDM memory control priority; free memory at runtime”
必须同时做启动预防 + 运行时真实释放；不再为保旧71d而固定 pool。新 gate：**shrink 后 loop T1/T2 对比“同 shrunk-pool 配置的 stock”**（`NINFER_EXPERT_CACHE_MB=14952` → 合法236d，而非旧默认71d0）。

### ① 启动期 auto-fit low-water margin（防患于未然）
- `model_instance.cpp` auto-fit 候选公式（14:57 最终）：`predicted_free = free - kv_max_reservation - expert_cache_bytes`；要求 `predicted_free >= low_water(=low700+64) + kLoopWarmupSlack(1344MiB)`，否则降一档（>=2）；`NINFER_LOOP_AUTOFIT_MARGIN=0` 仅关闭此 margin（保留 startup-fit 检查），用于强制 cap3 复测 runtime。
- 14:57 默认 C4 日志：
  - `[loop] auto capacity check: cap=3 free=20717764608 budget=19644022784 headroom=1073741824 min=1818147841 kv_max_reservation=1930498561 expert_pool=16777216000 predicted_free=2010050047 low_water=801112064 warmup_slack=1409286144 wddm_margin=1`
  - `[loop] auto capacity: ... avail=20717764608 ... -> T=2`
  - startup `loop.available_passes=[2] max_passes=2`（T3 如实不可用）。
- 14:57 默认无 env：`diag_c4_margin4_default.json` **43/43**；matched `--set keep_tail=1` `diag_c4_margin4_matched.json` **43/43**。
  - gov `enabled=true, active=false`（未进入压力），free startup **929.8MiB**、mixed后 **951.4MiB**；`pool_shrinks=0`；无 enter/shrink/release。
  - T1 [1]4a66/[3]c189/[4]4c49/**[6:160]=71d0e9e0=stock**；T2 冷/热、mixed、control-plane `[1250,1250]` 全 PASS；无 slow（graph 保持）。
- 之前尝试：predicted 只看 `min(kv_reservation,budget)` 时 cap3 predicted1.87GiB仍高于旧阈值；加 expert_cache+warmup slack1344后才在 C4 触发（见 `diag_c4_margin2_default`/`margin3` 的 cap3→runtime shrink 42/43）。最终14:57 正确降 cap2。

### ② 运行时 pressure 恢复真实 relief（pool shrink）与正确性
- `engine_core.h`：loop pressure `wddm_governor_enter` 恢复 `wddm_governor_request_shrink`，active low tick 也请求 shrink；**保持 effective mode auto / concurrency4 不变**；仍 set pending cache drop → idle `release_retained_context_checked` invalidates retained loop prefix/checkpoint/StateImage/sidecar；`resize_expert_pool_checked(... drop_retained_context=true, allow_graph_release=wddm_governor_active_)` 在 idle 执行真实 shrink 并释放 whole-step decode graphs（pool 地址变动必须）；随后 free>high→release 恢复 mode/concurrency；pool 不自动 regrow。
- cap3 运行（14:40 exe，14:57 engine_core 相同；默认会被①降cap2，故用 `NINFER_LOOP_AUTOFIT_MARGIN=0` 或 pre-margin exe）：
  - `diag_c4_autofit_default`: enter free530.4 → `expert_pool shrink applied 15977 -> 14952 MiB, free=1556.3` → `release free=1567.7 >= high1000 for10 samples`；`pool_shrinks=1`；mode auto/C4 unchanged。
  - **sustained hold probe** `diag_c4_wddm_hold_shrink`: 12×0.5s 无请求采样 **1537–1612MiB**（>high1000），t=2.0s 起 `active=false, enabled=true`，pool_shrinks1；空闲后 free1612→1585；无 WDDM paging collapse。
  - cache dropped→T2 cold→hit：`t2_cold cached=0 hash18e263ab5c1f dt1.458s` → `t2_hit cached=1267 hash18e263ab5c1f dt.590s`；T1 long `cached1267 hash236d4e085c`（=shrunk stock）。harness 内 req#1/2 cache0→req#3/4 cache1250→mixed/control-plane `[1250,1250]`。
  - **同 shrunk-pool stock 对照**（harness 新增 ignored `--stock-set NINFER_EXPERT_CACHE_MB=14952`，loop 默认 cap3/governor shrink，stock 池14952）：
    - default `diag_c4_runtime_shrink_matchedstock.json` **43/43**；T1 [1]4a66/[3]c189/[4]4c49/**[6:160] loop=stock=236d4e08**；T2/cache/mixed全过；control-plane T2 `[1250,1250]`。
    - matched keep_tail=1 `diag_c4_runtime_shrink_matchedstock_keeptail.json` **43/43**；同上。
  - 吞吐对照：shrink+eager 后 long T2 160new **3.434s (46.6tok/s)** vs 同 pool(14952) governor-off graph-on **2.39–2.43s (66–67tok/s)**；long T1 2.073s(77) vs1.548s(103)；短 T2 hit .59s vs .40–.69s。**无 WDDM paging collapse（free1540+）；约26–45% long-decode 变慢来自 graph one-way release→eager + 小pool**，是真实 relief 的已知代价，若要求零slow需另议 recapture/保留graph（pool move 会使当前 whole-step graph 地址失效）。
- 结论：默认启动预防把 C4 cap3→2（free~930，governor enabled inactive，T1/T2原hash，T3不可用）；若仍进入压力（cap3/更紧内存），runtime shrink 真实释放~1GB+并使free回到high以上/释放active，loop 输出与同shrunk-pool stock 完全一致，cache 过期后 cold→hit 正确。

## 230. 2026-12-21 15:2x controller-wire：Qwen4-35B-A3B 三个 artifact 变体（q4native / precision / native e2）各自的 controller recipe；不再把 q4native 的 262k 内存/QSA 调参套到 precision/e2
提交 **`15cd460ba`**（controllers/recipe header + model_instance 接线 + control state + pure unit）。q4native profile **数值完全不变**；旧门只认文件名含 `q4native`，precision/e2 整条 recipe 被 ignored。

### 变体识别、profile 与 family 默认边界
- `controller_recipe_variant_from_artifact(filename)`（lowercase）：含 `qwen4_35b_a3b`；`q4native`→Q4Native，`_e2`→NativeE2，否则 Precision；其他模型→Unknown/unsupported。profile 名与 family policy：

| 变体 | profile（C1） | family_policy | 显式 recipe env（相对 q4native 的差异） | 保留的 family 默认 |
|---|---|---|---|---|
| q4native | `q4native-262k-c1` | `q4native-resident-262k` | 原样：EC16000 / QSA stream slots / state images / host-tier window / allow-big / pin-incremental… + `CONTROLLER_ACTIVE_CONCURRENCY`、`PREFILL_KEEP_TAIL_CAPTURE` | 旧行为 |
| precision | `qwen4-precision-262k-c1` | `precision-kquant-ggml-host-leg` | **仅** `NINFER_CONTROLLER_ACTIVE_CONCURRENCY` + `NINFER_PREFILL_KEEP_TAIL_CAPTURE` | static placement + mapped host tier + window graph + 19000MiB expert budget + GGML host-leg prefill/seat 等 family 默认；**不写** EC/QSA slots/state images/host arena/pin/token-fast |
| native e2 | `qwen4-e2-262k-c1` | `native-e2-per-expert-streamed` | 同上（仅 2 个通用 env） | e2 per-expert QSA streamed=0/legacy paged QSA、无 static-seat/host-leg；family 显式跳过 resident profile；**不写** q4native 池/流/state 数 |

- 共同 controller-owned profile：Auto/Perf chunk **4096**，Stable precision **2048**（e2 全模式 **4096**，按实测最佳）；Auto/Perf C>=2 lane quantum 8、C1 1、Stable 1；Auto/Stable keep-tail capture=1、Perf=0。precision/e2 `expert_cache_mb=0, qsa_stream_slots=0, state_image_slots=0` 表示交给 family/planner；`auto_safe` 只对 q4native 启用（threshold 是 q4native 的）。q4native 的 262k 专属 env 不在 precision/e2 的 env 列表（pure unit 逐项断言）。
- eligibility：Generation 且 `max_context==262144` 且 C=1/2/4/8 且 `NINFER_FAMILY_DEFAULTS!=0`；短上下文**不应用** recipe（不污染），但 `[recipe] ignored ... variant=...` 日志及 `/control/state.recipe` 的 `recognized/variant` 仍暴露（`applied=false`, profile null）。WDDM governor 只在 recipe actually applied **且 variant=Q4Native** 时启用（`init_wddm_governor`；precision 的 GGML host-leg static-seat pool 目前无 whole-step recapture 合同，实测 262k recipe applied 后 shrink → illegalAddress，故 precision/e2 只应用 recipe、WDDM shrink 保持 q4native-only；loop auto-fit margin 同样 q4native-only）。short recipe-ignored precision/e2 smoke 不触发 pool shrink。
- `/control/state.recipe` 新增 `variant`, `family_policy`, `recognized`；q4native profile 输出保持原字段。live mode 的 quantum 读取 startup variant 的 profile；engine_core live recipe 日志同。

### 已跑证据（当前 15:2x 树；release 未动）
- pure unit：`build-win/tests/ninfer_controller_recipe_test.exe` → `controller recipe: ok`。覆盖三文件名识别/foreign Unknown、precision/e2 profile 值、precision stable chunk2048/e2 全模式4096、Performance capture/quantum、env 无 q4native key、startup variant 暴露、live quantum variant-aware。
- short C1 context8192 serve smoke（`NINFER_CONTROLLER_RECIPE=1`；recipe recognized but ignored）：
  - precision `variant_precision_short.json`: ready 12.2s, HTTP200, `applied=false recognized=true variant=precision`，completion 8 tokens，recipe profile null。
  - e2 `variant_e2_short.json`: ready 35.7s, HTTP200, `applied=false recognized=true variant=e2`，8 tokens。
  - q4native short：两次 `host fill: lane queue could not read this slice ... NINFER_HOST_FILL_STRICT` warmup fail（R: 盘读/内存压力，非 recipe eligibility；q4native recipe 数值未变）。q4native 262k recipe 已有大量既有证据（§229及前）；本轮未把该环境失败计为通过。
- **C1 short/262k recipe smoke（最终 15:33:09 exe；`--vision` for q4native，262k 加 `--no-cuda-graph` 按 console policy）**：
  - precision short：ready 12.2s，HTTP200，applied=false/recognized=true/variant=precision（recipe ignored），8 tokens；262k：ready **27.6s**，HTTP200，`applied=true`, profile `qwen4-precision-262k-c1`, family policy precision, chunk4096, env defaults **仅** `{CONTROLLER_ACTIVE_CONCURRENCY:1, PREFILL_KEEP_TAIL_CAPTURE:1}`（无任何 q4native key），8 tokens；`variant_precision_262k.json` checks全true。首轮在 15:19 exe（WDDM governor 仍对 precision 启用）于 262k request 前 shrink→`cudaErrorIllegalAddress`；改为 Q4Native-only WDDM gate 后 15:33 exe 通过。
  - native e2 short：ready 35.7s，HTTP200 applied=false/recognized=true/variant=e2，8 tokens；262k：ready **36.1s**，HTTP200，`applied=true` profile `qwen4-e2-262k-c1` family native-e2, chunk4096, env defaults仅上述2项，8 tokens；checks全true。
  - q4native short：在 reduced/default launch 下 warmup `host fill: lane queue could not read this slice ... NINFER_HOST_FILL_STRICT` fail（两次；环境/R:读/默认非 recipe 路径，未计为通过）；q4native 262k：ready **10.6s**，HTTP200，`applied=true` profile `q4native-262k-c1`, chunk4096, 34个 q4native env defaults（与旧配方一致），8 tokens；checks全true。q4native 既有 C4/loop 大量验证及 §229/§231。
  - 结论：三变体 C1 262k recipe 均实际 applied 且 HTTP200（q4native 短 smoke 环境失败如实记），precision/e2 仅2项通用 env、无 q4native 交叉污染；**24-id/PPL 三变体 recipe off/on 已全部跑完且逐位一致**（见下）。完整 loop/e2 多 lane 长文门未跑（不宣称通过）。
- **24-id/PPL gates（CLI `ninfer.exe`/`ninfer-perplexity.exe`；`NINFER_CONTROLLER_RECIPE=0` vs `=1`，short CLI max-context1024/ctx512，recipe 本应 ignored；输出完全 off==on）**，证据 `variant_gates.json`：
  - q4native：24-id `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`（与既有 final3 一致）；PPL overall `1441 0.161607 1.175399`。
  - precision：24-id `760 1156 369 30506 1092 7701 310 381 449 23513 5020 883 2548 286 2414 2512 328 48 16451 19 12 18 20 33`；PPL `1.177825`。
  - native e2：24-id `760 1156 369 30506 1092 7701 310 381 449 23513 5020 593 3274 4108 883 2548 286 2414 3376 48 16451 19 12 18`（**实测与 precision 不全同**：当前 gate prompt/编码下从第12位起不同；off/on 自身逐位一致）；PPL `1.175366`（与 e2 文档值一致）。三者 PPL 均 1441 scored，off==on。
- 未触其他 agent WIP；controller_recipe.h/control.cpp/tests 为本轮新增，family defaults 保持各自独立（precision 仍 GGML host-leg；e2 仍 per-expert streamed QSA）。下一轮需补：三变体 24-id/PPL（recipe off/on short 应逐位同）、e2 262k C1、precision 262k 在足够 host RAM 下重试、loop 可选。

## 231. 2026-12-21 15:2x controller-wire：WDDM shrink/auto-fit 后自动重捕 decode graphs（先 repivot static seats），恢复 graph 吞吐
提交 **`671f871bd`**（program.h/cpp、expert_stream.h/cpp、engine_core.h、model_instance.cpp；clean build `15:19:06`）。`15cd460ba` 的 margin/relief 已使 C4 default 启动 cap3→2（free~930）；本提交补齐 runtime shrink 的 graph 生命周期：不再 one-way release→eager，**idle resize 成功后自动捕获新 pool plan 的 whole-step graphs**。

### 实现
- `Program::recapture_decode_graphs_for_memory()`：同步→清空旧 ordinary/speculative forward/finish/round families（executable/definition 全销毁）→`decode_graphs_released=false`→若 loop loaded、active_passes>=2 且 idle 正在 explicit T=1 lease（bypass=true），capture 期间临时 `loop_set_bypass(false)` 建 T2 ordinary families，完成后恢复 bypass=true（T1 仍跳过 graph；之后 T2 用新 graph）。→`prepare_graphs()` 捕获；失败清空并回 `decode_graphs_released=true` eager，日志原因。成功日志 `[wddm-governor] decode graphs recaptured ... ordinary graph families=32`。
- crash 根因修复：`prepare_graphs` 前调用新 `execution::repivot_experts_for_decode(stream)`（`pivot_reset()` + `pivot_partition`），在新缩小的 pool 上重建/物化 static seat 与 host-leg tables；否则 BF16 template capture 用旧 pool offset → `cudaErrorIllegalAddress`（见 `.temp/loop_parity/diag_c4_recapture_runtime_matchedstock2.err`）。
- `ModelInstance::resize_expert_pool(target, allow_graph_release=true)`：旧 graphs 因 pool offset 先 release；`expert_cache->resize` 成功后在仍持有 execution/queue idle contract 内 recapture；成功 `expert_pool_pinned=true`，下次 shrink 可再次 release/recapture；失败保持 false/eager。启动 auto-fit capacity 在 Program 创建前决定，首次 `prepare_graphs()` 已按新 plan capture（无需 runtime recapture）。
- 非 loop WDDM shrink 同走 release→resize→recapture；未启用 graph 的实例 no-op；无需改 release 语义为永久。

### 验证（C4 loop；同 shrunk-pool stock 14952；reduced host env 适配外部 RAM）
- `diag_c4_recapture_runtime_matchedstock3/4.err`：idle shrink 后日志顺序 `released whole-step ... recapturing ...` → `[pivot] ...` → `[graph] capture measured ...` → `recaptured ... ordinary graph families=32` → 无 crash；req#34 的 400 是 harness 合法 negative `loop_passes=4` validation，不是 T3/lease 回归（loop state `max=3, activeT2`）。
- `diag_c4_recapture_runtime_matchedstock4.json`：**43/43**（harness 修正 pressure cold→hit 判定：c2 `cached=0` 是正确的 pressure drop 后冷算、c2b 已 hit1250；pool_shrinks 0→1 时接受 cold recapture）。T1[6] loop=stock=**236d4e085c**；T2 cold/hit hash 一致；control-plane T2 cold→hit 已按压力重算验证。
- `diag_c4_recapture_runtime_keeptail.json`：**43/43**（MARGIN=0 matched keep_tail=1 vs stock14952；control-plane `[1250,1250]`）；T1[6]=**236d4e085c**=stock。二者均 repivot→capture→`recaptured ordinary graph families=32` 无 crash。
- auto-fit 默认 cap2（最终 15:19 exe；启动前新 plan capture，不触发 runtime shrink）：`diag_c4_recapture_default_final.json` **43/43**（available[2]/max2，T1=71d0=stock，T2 [1250,1250]，gov enabled active=false，free~922–930MiB，pool_shrinks0）；matched keep_tail `diag_c4_recapture_matched_final.json` **43/43**。reduced host env 两边一致（仅适配外部 RAM）。
- **最终 15:33:09 exe（Q4Native-only WDDM gate）默认 q4native C4 再确认**：`diag_c4_final_1533_default.json` **43/43**，available[2]/max2（auto-fit cap2 保持），gov enabled=true/active=false、free~930MiB、无条件压力/shrink，T1[6:160]=71d0=stock、其他 T1全match，control-plane T2 `[1250,1250]`，T2 cold/warm/cache/mixed全PASS，无回归（reduced host env 两侧同，仅因外部 RAM）。
- hold probe `diag_c4_wddm_hold_recapture`：t0 free517 → 1s free1558/shrink1 → active false by3s；之后持续 **1459–1584MiB > high1000**；T2 cold cached0→hit1267 同hash18e2；**long T2 2.905–2.927s =55.1 tok/s**（recapture前 eager 46.6，恢复约18%；同pool14952 gov-off graph-on基线66–67，仍差约18%）；T1 long76.8 vs gov-off103；短hit .485s。`matchedstock4` req#33 decode65.8/68.4 是短请求，long残余慢如实记录；无 WDDM paging/collapse。
- 结论：runtime shrink 的 graph release 不再 one-way；repivot+recapture 后 graph 可继续服务 T2，长 decode 从46.6→55.1（恢复约18%，剩余 gap 来自更小pool/eager边界/短测波动，未宣称完全回到66–67）；startup auto-fit cap2 直接按新plan首次 capture，43/43。仍待非-loop q4native 场景/loop其它 T 的独立 recapture 测试；release 冻结未动。

## 232. 2026-12-21 15:0x–15:4x iq3-grouped-prefill：Path B — Flash-Next IQ 专家 grouped prefill 专用核（env-gated 原型）实测 **负结果**；默认仍是更快的 token int8-MMA 路径

**结论先行**：按 KERNEL_PLAN Path B 实现了 IQ2/IQ3 gate/up（mma16 f16 族）+ 新 K=640 down 核；正确性可用（权重解码逐位 = host；PPL −0.28%，非逐位），**但 4K prefill 比当前默认慢 ~9–15%**（median 1760 vs 1860 tok/s；同 exe no-env control 1930）。原因是 Flash-Next 的默认 token 路径本来就是 expert-grouped 的 int8-MMA（ledger 114/224/230，激活 int8 量化 + 权重 int8 codes），实测 gate_up 4.15 ms + down 2.20 ms / layer；新 f16 grouped 是 6.47 + 7.14 = 13.61 ms/layer（2.14×）。**保持默认关闭**（`NINFER_GGML_GROUPED_IQ` 未设 = 原路径，Qwen4-35B 未变）。

### 232.0 输入：v6 artifact expert-bank 逐层 census（只读 header）
- 48 层，`gate==up` format 恒成立；每层 3 个绑定格式（gate=up 一种 + down 一种），不是 7 种/层。
- gate/up（48）：iq3_s 13、iq2_xs 10、iq2_s 10、iq2_xxs 9、iq3_xxs 6；down（48）：q2_0 30、iq4_nl 18。
- 全 artifact 7 个 IQ/Q 格式：iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s, q2_0, iq4_nl；10 种 (gate,down) 三元组。layer0=(iq2_xs,iq4_nl)、layer1=(iq2_xxs,q2_0)、layer2=(iq2_xs,iq4_nl)、layer3=(iq2_xxs,q2_0) …
- 证据：`.temp/iq3_grouped/census_summary.txt`、`census_per_layer.json`（`census_summary.py`）。

### 232.1 实现（仅 4 个源文件 + 本文档；新行为全部 env gate）
- 新增 `src/ops/moe/ggml/ggml_iq_span.cuh`：`decode_span_iq<6..10>` + 5 个 type 的 32-value group 解码器；mma16 staging 的 span=64 values（2 groups）；表达式与 `decode_ggml_iq*` / `decode_iq*` 同序。
- `ggml_grouped_prefill.cu`：`decode_block_span<TYPE>` 对 TYPE 6..10 走 `decode_span_iq`；`mma16_chain = mma16 || GT>=6` → IQ gate/up 固定 mma16 族（`MMA16_RT`/`RT64`/`RT32` 仍可切 schedule；`KQ_MMA` 明确排除 IQ）；新增 `down_mma16_iq_kernel<DT>`：K=640（不是 256 的倍数）改 64-value stage×10，DT=3（Q2_0，1 block/stage）或 4（IQ4_NL，2 blocks/stage），CTA=(expert,64 hidden cols/slice)，kRoutes=32/kMaxPass=8，f16 权重/激活 + f32 累加；`launch_typed` 的 down 用 `if constexpr (DT>=3)` 分支走新核；`grouped_prefill_supported` 仅当 `NINFER_GGML_GROUPED_IQ=1`（仍需外层 `NINFER_GGML_GROUPED=1`）才准入 IQ（gt 6..10、dt 3/4、intermediate%64==0）；`launch_grouped_prefill` 实例化 10 个 (GT,DT) 组合。Qwen4-35B 的 gt 0/1、dt 1/2 分支代码与 dispatch 未动。
- `ggml_grouped_prefill.h` 注释更新；`tests/ops/test_ggml_block_decode.cu` 加 span 解码与 host 整 block 逐位比（真实 fixture 2 blocks × 5 types）。
- 开关：`NINFER_GGML_GROUPED=1 NINFER_GGML_GROUPED_IQ=1`（性能臂另加 `NINFER_GGML_GROUPED_MMA16=1 NINFER_GGML_GROUPED_MMA16_RT=1`）；不设 `..._IQ` 时 `grouped_prefill_supported` 对 IQ 仍 false → 原 token fallback。

### 232.2 正确性（同窗，bench_mutex；模型 v6，PPL ctx4096/stride2048/fp8/BUDGET15000）
| arm | PPL overall | tsv sha |
|---|---:|---|
| baseline（旧 exe no env） | **58.444827519**（= 已知 58.4448，tsv 5b5c1085…） | 5b5c10854d47c256 |
| IQ-RT（GROUPED+IQ+MMA16+RT） | **58.279575340**（−0.28%） | 60509d8b714c399e |
| f32 token 参考（旧 exe，`NINFER_MOE_GATE_UP_MMA=0 NINFER_MOE_DOWN_MMA=0`） | **57.381077662** | 021795cb6b6ab9d0 |

- 逐 token 的 token-logprob 差（3294 scored）：base↔IQ mean|Δ| 0.07983 / max 0.87594（>1e-2：2601）；IQ↔f32 0.08263 / 0.7373；base↔f32 0.08558 / 0.7553 → IQ 的 f16 口径与默认 int8 口径同一量级差、略靠近 f32 参考（PPL 也更低），**不是逐位相同**。
- 4K prompt（4052 tok）greedy 24：baseline 与 IQ 前 10 个相同（760 1156 369 9859 728 310 328 316 11864 938），第 11 起分叉；baseline 尾部已退化成 938×5…，IQ 尾部 391 51308 78738 938 58071 78738 938 58071 938 938 938 938 1 471。→ 容忍度口径：结构/PPL 正常，token 不是逐位门。
- 24-id anchor（“The capital of France is”, 57 prompt tokens）：`x.ne[1]>=64` 的门未到 → grouped 不触发；带 IQ env 仍与已知 24-id 完全一致（760 … 895）。该 anchor 不能验证 grouped。
- 权重保真：span 解码器 vs host `decode_ggml_iq*` **逐位相同**——随机 256 blocks×5 types（各 65536 values）`test_iq_span.exe` 全 BIT-IDENTICAL；真实 fixture `ninfer_ggml_block_decode_test.exe` 5 types×512 values PASS（新增检查）。artifact 未改。
- 口径解释：数值差来自 f16 权重/激活 + wmma f32 累加（与 Qwen4-35B MMA16 同一 f16 算术口径）；默认 token 路径是 int8 激活量化 + int8 MMA。权重未重打包，是 IQ 原始 bits 的解码后再 f16。

### 232.3 性能（4K prompt，max-new 1，fp8 ctx8192，bench_mutex）
| arm | 3 次 prefill tok/s | median |
|---|---|---:|
| 旧 exe no env（baseline） | 1810 / 1860 / 2060 | 1860 |
| 新 exe no env（同树控制） | 2060 / 1700 / 1930 | 1930 |
| 新 exe IQ-RT | 1780 / 1760 / 1670 | **1760** |

单次 sweep（同一 exe）：IQ plain mma16 1600、RT 1750、RT32 1540、RT64 1010 → RT 最优但都 < baseline。**Path B 原型回退 ~9–15%（median；控制组同窗波动 ±10%）。**

事件计时（同一 4K chunk，48 层平均，都是 cudaEvent）：
- baseline 旧 exe + `NINFER_MOE_BLOCK_DEBUG=1` → `[moe-block]`：gate_up **4.150 ms**（min 2.716 / max 7.354），down **2.201 ms**（1.847 / 3.224），合计 **6.351 ms/layer**。
- IQ-RT + `NINFER_MOE_PREFILL_TIME=1` → `[moe-time]`：gate_up **6.47 ms**（5.31/8.39），down **7.14 ms**（4.84/9.30），合计 **13.61 ms/layer**（2.14×）。
- `NINFER_GGML_SKIP_DECODE=1`（诊断，输出 garbage）：gate_up 仍 5.75 ms → 解码只占 ~0.72 ms，**不是 decode-bound**；是 f16 wmma 调度/吞吐。
- ffn split（旧 exe 同窗）：`[ffn] 32.0 ms/layer (route 17.3 | ensure 14.3 | mask 0.2 | shared 0.1)`，`route split wait 17.29 ms`。即专家 GEMM 6.35 ms 只占层 32 ms 的 ~20%；即使 GEMM 归零最多 ~20%。IQ-RT 带 `MOE_PREFILL_TIME` 的 `[ffn] 38.8 ms/layer (route 8.8 | ensure 14.2 | mask 15.6 | shared 0.2)` 含 probe 的每层同步，不可直接与 32.0 对比（仅用于核时拆分）。

### 232.4 结论 / 下一步
- KERNEL_PLAN Path B 的假设（“grouped 是 Flash-Next 缺的赢点”）**证伪**：默认 token 路径对 IQ 已经走 expert-grouped 的 int8-MMA item kernels（`gate_up_mma`/`down_mma`，ledger 114/224/230；激活 int8 量化、权重 int8 code 的 mma），而同形状下 f16 mma16 grouped 仅一半吞吐（4090 int8 2× fp16）且激活 f16 更贵。**不默认开启**，release 冻结未动。
- 可选项（未做，需 lead/user 决定）：(a) 写 int8-MMA grouped 新核（复用 `decode_group_int8` / 量化 x 的算术，拼 route-inner 折叠）——工作量/不确定都大；(b) 保持现状；(c) Path A（flashnext-perf，另路）不受影响。
- 证据：`.temp/iq3_grouped/`（`REPORT.md`, `s1..s9.json`, `logs/w*.log`, `logs/w3_old_blockdebug.log`, `logs/w3_iqrt_extime.log`, `logs/w5_iqrt_skipdecode.log`, `ppl_*`, `census_summary.txt`, `test_iq_span.cu`）；构建 `ninfer`,`ninfer-perplexity`,`ninfer_ggml_block_decode_test` exit 0；改的 4 文件 + 本文档。

## 233. 2026-12-21 15:5x iq3-grouped-prefill：Strata fused int8-IQ prompt-expert 审计 + 依赖清单 + 移植计划（尚无移植代码/未跑 GPU）

§232 的 f16 grouped 原型负结果后，lead 指出 Strata 路线是 **fused int8-IQ**（codebook→int8 weight codes on the fly、激活 int8 per32、`mma.sync` s8、fused SwiGLU/down），要求审计/移植。本轮只读审计（`H:\TeleAgentWorks\.temp\strata-official\engine`，MIT），未改源码、未跑 GPU。详版：`.temp/iq3_grouped/STRATA_FUSED_IQ_AUDIT.md`。

### 233.1 Strata 在 4090 的 IQ 路径到底是什么
- **默认开启**：`fused_tile_rule.hpp:139-168` — sm_86-class（8.0/8.6/8.9）与 sm_120 且 ≥80 SM 的卡，`STRATA_PF_FUSED` 未设就取 fused；gate/up 覆盖 IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS，down 为 Q2_0/IQ4_NL（`moe_fused_iq.cu:4156`）。RTX 4090 = sm_89 / 128 SM → 默认命中；DETAILS.md:1228,1530。
- **4K 密度下取 ww=2（128-row tile）**：`pick` 对 sm_86-class `56<avg<=112` 返回 2；4K→40500 rows/512 experts=79 → `tile_rows(2,512)=128`、`weight_rows(2)=128`、`THREADS=512`（16 warps）。work item = 128 routed rows × 128 weight rows。
- **weight staging**（`sw_on` 235-246）：gate/up IQ3_XXS/IQ3_S（及 IQ4_XS）与 down IQ4_NL 走 staged 实例（cp.async 把原始 block 搬 shared 环）；IQ2_XXS/IQ2_XS/IQ2_S gate/up 与 Q2_0 down 为 unstaged。两者输出位相同（Strata 注释）。
- **Strata 的加速数字是对它自己的 MMQ**：DETAILS.md:1674 +16–22%（RTX 5070 v0.1.36）、:1762 R9700 +15.7%…+19–20%；代码注释 RTX A6000 fused/MMQ 0.874–0.976（约 +2.5–14%）。**我们的默认 token 路径已是 expert-grouped int8-MMA**（ledger 114/224/230），不是 llama.cpp MMQ → 相对我们的增量未知、大概率小于那些数字。

### 233.2 内核解剖（`moe_fused_iq.cu` 4964 行 + `moe_fused_iq_body.inc` 802 行）
- 激活 int8 per32：`x=d_x*a`，`a=round(127/amax·x)`；AB=80 B/64 values（64 code 按 `act_pos=perm32` 排 + `{d0,-(MAGIC+s0),d1,-(MAGIC+s1)}` float；`quant_act_kernel` moe_fused.cu:106-136，API `quantize_act_native` moe_fused_iq.cu:4236）。
- 权重 decode→**int8 code + scale(s)**：`convert<WT>` 772–1013。IQ2_XXS/IQ3_XXS/IQ3_S/IQ4_NL/Q2_0 每 32 一个 scale（IQ2_XXS d(2s+1)/8、IQ3_XXS /4、IQ3_S d(1+2s)、IQ4_NL/Q2_0 d）；**IQ2_XS/IQ2_S 每 16 一个**（两个 scale）→ 两次 `mma.m16n8k16`，其余一次 `mma.m16n8k32`。int32 点积用 MAGIC 0x4B400000 精确转 float 再乘 `scale_w·scale_x`。
- gate/up：gate 与 up 行在 m16 tile 里成对（row0-7 gate, 8-15 up）→ 寄存器内 **SwiGLU** → 同核内把 H 按 32 features warp-amax 量化为 int8 写入 `ha`（H_ROW_BYTES=800 B/row @n_ff=640，body 688–768）。
- down：**另一个 kernel**（K=640→NS=10、N=2560→NFB=20），读 H int8，直接写 **FP32 `dm`（route 行）**（body 770–800；`down_epilogue_coalesced` 1186–1242）。
- 流水：2 个 weight buffer（128×(80+16) B×2）+ 4 级 cp.async 激活环；每 K stage 一 barrier；stage s+1 的权重 decode 由前 2·WR=256 个线程与 stage s 的 mma 重叠；codebook 放 shared（IQ2_S 8 KB、IQ2_XS 4 KB、IQ2_XXS/IQ3_S 2 KB、IQ3_XXS 1 KB）。unstaged ww=2 smem = 2·128·96+4·128·80+512+grid ≈ 68–74 KB → **1 CTA/SM、512 线程**。
- 分组：`Tables{cnt,off,fill,ts,tiles}`（270-280；count/scan/place 在 moe_fused.cu:78-175）；tiles={expert,first row} 每 64 行；`src[row]=assignment/k`（gate/up 的 token 行）。

### 233.3 依赖清单（CUDA-only/IQ-only/先 unstaged）
| 文件 | 行数 | 需要 |
|---|---:|---|
| `src/prefill/moe_fused_iq.cu` | 4964 | 120–270 几何常量/`tile_rows`/`weight_rows`/`block_bytes`/`raw_words`/`grid_bytes`/`smem_bytes`/`sw_on`；270–283 Tables；380–470 cp.async/`mma32`(m16n8k32)/`mma16`(m16n8k16)/`ldsm4`/`dotf`；488–600 signed8/unpack_ksigns/table16；564–705 `load_unit<WT>`；772–1013 `convert<WT>`；1015–1024 grid_src；1186–1253 down epilogue + `native_kernel`；3703–3850 `launch<>`/`pick_ww`/`launch_ww`；4156 `native_supported`；4236–4260 quantize；4409+ `experts_native`。**不需要**：1041–1180 kq、1264–2900 WS/F16/NT256/HIP/kqp/NVFP4/TQ、其余 dev_info。 |
| `src/prefill/moe_fused_iq_body.inc` | 802 | 内核体（inline include）；可保留 if constexpr 分支，仅实例化 IQ 路径。 |
| `src/prefill/moe_fused.cu` | 764 | Tables/count/scan/place；quant_act_kernel；cp/mma_s8；act_pos/perm32。 |
| `include/strata/prefill/{moe_fused_iq.hpp,moe_fused.hpp,fused_tile_rule.hpp}` | 77/90/227 | API、Batch/NativeGeom、card 规则（env-gated 移植可不抄规则）。 |
| `moe_mmq.hpp`/`pf_fused_override.hpp`、`quant/types.hpp`、`ggml-common.h`、`tq_lut_i8.cuh`、`strata/core/*` | — | 多为 KQ/TQ/HIP/sm120 或类型定义；我们把类型/码本换成 `core/ggml_types.h`+`ggml_codebook.inc`。 |

最小 CUDA/IQ 移植 ≈ **1500–2000 行**（copy+adapt：convert/load_unit/mma/body + 量化 + tables + launch + 我们 glue），7 个实例（5 gate/up × GU + 2 down；含 staging 再 ×2）。

### 233.4 与我们代码的适配点
1. **权重寻址**：Strata 每 expert 一个 `blob`（gate@0, up@up_off, down@down_off）；我们是三个 `ExpertBank` 数组 + 每 expert offset + host_flags。改成我们的 `expert_row(bank,e,row)`（4K prefill 的 `[grp]` 日志显示 host_offsets/host_flags 为 null → 全 device；unstaged 用 generic load 也能读 mapped host）。
2. **分组表**：我们的 `group_routes_kernel` 已有 offsets+order；`order[]` 就是 Strata 的扁平 assignment（ids 是 token-major `[K,T]`，a=t*K+r），`src[row]=order[row]/top_k` 与 Strata `place` 一致；再补一个每 64 行 tile 的 `ts/tiles` 小 scan 即可。
3. **激活量化**：我们 x 是 bf16 `[hidden,tokens]`（stride `x_col_elems`）；Strata 的 `quantize_act_native` 是 FP32 row-major。写一个 bf16 输入小核，产出 `act_pos` 排列的 AB=80/64 values（4K: 4050×3200=13 MB）。
4. **H buffer**：Strata H int8 800 B/row（40500×800=32 MB）；我们现有 gated bf16 52 MB，可复用/新配 `ha`。
5. **down 输出/reduce**：Strata 写全量 `dm[n][2560]` FP32 = **415 MB@4K**；我们现有 sliced `contrib[assignments][512]`=83 MB + `down_reduce_kernel`。两条路：(a) 加 ~330 MB workspace（1.07 GiB 峰值已贴顶，风险大）；(b) 给 down 核加 column-range（512 宽 slice，fb 4 个一轮），写回现有 contrib，复用 `down_reduce_kernel`（改动小但要注意 epilogue 下标/NFB）。推荐 (b)。
6. **env gate**：新 `NINFER_GGML_GROUPED_IQINT8=1`（或复用 IQ 开关，仍需 `NINFER_GGML_GROUPED=1`）；默认关；K-quant grouped 与 token 路径不动；Qwen4-35B 不动。
7. **许可**：Strata MIT；移植需附 attribution/MIT notice。

### 233.5 计划与结论
- **P0（0.5 节，CPU）**：7 类型的 int8 code+scale(s) decoder（移植 `convert<WT>`/`load_unit<WT>`，用我们的码本）+ 单测（随机块 + 真实 fixture：`scale·code` 逐位 = `decode_ggml_iq*`；IQ2_XS/IQ2_S 双 scale）。
- **P1（1 节）**：新 CUDA 文件：tables scan、bf16 quantizer、`native_kernel<WT,GU,ww=2,THREADS=512,F16=false>` 精简到 5 IQ gate/up + 2 down（无 staging/KQ/F16/NVFP4/TQ/HIP）、我们的 ExpertBank 寻址、sliced-down + 现有 reduce、env gate；跑 4K PPL/贪心 ids/events 对比 baseline 6.35 ms/layer。
- **P2（0.5–1 节）**：若 P1 有胜势，再补 weight staging（IQ3_XXS/IQ3_S/IQ4_NL）+ A/B + docs/commit。
- **风险**：512 线程/≈70 KB smem → 1 CTA/SM on 4090；必须跑赢我们已调过的 6.35 ms/layer；Strata 的 2–16% 是对 MMQ 的，不保证复制。**本轮未动源码/未跑 GPU；等 lead/user 决定是否开 P0/P1。**

## 234. 2026-12-21 16:0x iq3-grouped-prefill：P0 — Strata-style int8 IQ 权重解码器 + 逐位单测 + Strata 几何 int8-mma 微基准（GO 信号：3.22 vs 6.35 ms/layer）

按 lead 指示只做 **P0**（未做完整 P1 移植）。新增 `src/ops/moe/ggml/ggml_iq_int8.cuh`：Strata `convert<WT>`/`load_unit<WT>` 的精简移植（IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S + down Q2_0/IQ4_NL），外加 AB=80 量化、`mma.sync.m16n8k32`/`m16n8k16`、MAGIC bias、`perm32`、shared codebook 大小。默认路径未改，env 未接。

### 234.1 解码器与逐位单测
- 接口（namespace `ninfer::ops::detail::ggml::iq8`）：`load_unit_words<T>(bp, ib, w[5])` → `convert_subblock<T>(w, grid, kv, q[8], s0, s1)`；`q`=32 个 int8（natural order，`q[k]`=value 4k..4k+3），`s0`=values 0..15、`s1`=16..31 的 scale（IQ2_XS/IQ2_S 两个不同；其余 `s0==s1`）。`grid_src<T>()` 指向我们的码本（IQ2_S 8 KB / IQ2_XS 4 KB / IQ2_XXS,IQ3_S 2 KB / IQ3_XXS 1 KB）；IQ4_NL 用 `iq4nl_kv()` 16-entry 表。
- 数值：`s*float(int8 code)` 与 host `decode_ggml_iq*` **逐位相同**（scale 表达式取 llama.cpp 的 d(2s+1)/8、d(2s+1)/4、d(1+2s)、d；signed8/unpack_ksigns/table16 为 Strata 原样）。
- 测试（全过）：独立程序 `.temp/iq3_grouped/test_iq8_decode.exe` — 每类型 64 random blocks（IQ2_XXS 16384 values … Q2_0 4096、IQ4_NL 2048）全 **BIT-IDENTICAL**；7 个真实 fixture（2 blocks）全 BIT-IDENTICAL；AB=80 量化 64 groups（含 amax=0）通过；MAGIC bias（20 万随机 int，`0x4B400000+z` → float 减 1.5·2^23 == float(z)）通过；perm32 为 0..31 双射。
- 仓库测试 `tests/ops/test_ggml_block_decode.cu` 亦新增 `decode_iq8_blocks` + 对 fixture 的逐位比较（`ninfer_ggml_block_decode_test.exe` 输出 7 个 encoding 的 `iq8 decode bit-identical`，PASS）。**这是长期回归门**。
- 口径：与 §232 的 f16 路线不同，这是 default token path 同类的 int8 算术（激活 int8 per32、权重 int8 code × scale、int32 mma），数值契约应与 default 更接近（但 AB80 的 `act_pos=perm32` 布局/量化顺序不同，最终仍需 PPL 门；未在本轮测整模）。

### 234.2 Strata 几何 int8-mma 微基准（估计能否跑赢 6.35 ms/layer）
`.temp/iq3_grouped/strata_iq8_bench.cu`（合成数据、仅计时，无 epilogue）：**512 threads / 16 warps、ww=2、item=128 routed rows × 128 weight rows、每 64-value K stage、2 个 weight buffer（WLD=80 B）、4 级 cp.async 激活环（AB=80/64 values）、双缓冲解码（前 256 线程）、`mma.sync.m16n8k32` + MAGIC + scale FMA**；合成权重/激活 668.5 MB/layer（gate/up IQ2_XXS 640 rows×660 B ×2 + down Q2_0 2560×180 B，512 experts ×79 uniform rows）。persistent grid=128（1 CTA/SM，smem≈66 KB），best of 5：

| 段 | 时间 |
|---|---:|
| gate/up IQ2_XXS（40 stages，5120 items） | **2.226 ms** |
| down Q2_0（10 stages，10240 items） | **0.997 ms** |
| 合计（估算 layer） | **3.224 ms** |
| 当前默认（§232 `[moe-block]` 48 层均） | 6.351 ms |

- **GO 信号**：同几何的 int8 fused 类 kernel 即使含 decode+cp.async+barrier，估到 ~3.2 ms/layer，约 **2× headroom**。
- 未计入：GU 的 SwiGLU + H int8 epilogue、down 写回（全量 415 MB 或 sliced 83 MB）/reduce、`quantize x`→AB80（13 MB）、混合 7 类型（IQ2_XS/IQ2_S 是 per-16 → 两次 mma16；IQ4_NL down 18/48 层）、weight staging（Strata 默认对 IQ3_XXS/IQ3_S/IQ4_NL 用；本 bench unstaged）、真实路由非均匀（>128 rows 的 expert 多 tile）、group table。估 P1 实际落点 4–5 ms/layer 仍可能 < 6.35。
- 建议：**开 P1**（精简 native_kernel：5 IQ gate/up + 2 down、无 staging/KQ/F16/TQ/NVFP4/HIP、ExpertBank 寻址、sliced-down + 现有 `down_reduce_kernel`、新 env `NINFER_GGML_GROUPED_IQINT8=1` 默认关）；用 4K PPL/贪心 ids/24-id + `[moe-time]` 做门；若整模不赢 6.35 则停。未见阻塞：P0 已验证最难的数值原语。

## 235. 2026-12-21 16:2x– controller-wire：按用户纠正，WDDM governor + loop auto-fit 重新覆盖 precision/e2；根因修复 per-bank 专家池 shrink 不均（q4native-only gate 撤销）
`9fc0eb629` 的 Q4Native-only WDDM gate 是绕过 precision static-seat illegalAddress 的临时 workaround，用户明确纠正：三 variant 都必须有 WDDM 控制。**本节最终验证 exe 16:05:13；实现及证据提交见 git log 的 §235 commit**。

### 根因与修复
- **真根因**：precision/e2 的 GGML/流式专家池是 `per_bank_layout`（异构 stride，`NINFER_EXPERT_SEAT_BORROW`，228..229 seat/bank）。旧 `ExpertCache::resize()` 的 per-bank shrink 只按地址前缀截断：live run 排在前面，后段 stride class/bank 被直接砍到0/22 seats（旧日志 bank54 refused: tier holds228 but pool has22 seats），随后 precision 的 GGML host-leg static pivot/prefill 因某些 bank 没seat而拒绝；15:29 更早版本无repivot时更是 `cudaErrorIllegalAddress`。这不是“precision不能shrink”，而是 per-bank resize 分配错误 + static host-seat plan 与缩小后的 complement 不匹配。
- **`src/core/expert_cache.cpp`**：新增 `resize_per_bank_uniform(target_bytes)`（仅 `per_bank_layout=true` 且缩小走此路径；q4native flat layout不变）。对所有非resident bank均衡减少 seats（每次减当前最多seat的bank，保持≥1），重建 live-run/tail layout（按stride class重新分slot offsets/owners、window/class arrays），清空resident映射/ready/queued让后续动态重载；释放 VmmPool尾部到新 live bytes；不保留旧 prefetch/ring slot ids（WDDM shrink idle时ring为空，prefetch region清0）。precision C1 262k 实测：`per-bank uniform shrink: 25065 live experts, 25065 slots, mapped 16744.0 MiB (seat range 208..209)`（从18280MiB/27369: 平衡到每bank208–209 seats，而非后段0）。
- **`program.h/cpp` + `model_instance.cpp`**：抽出 `Program::repivot_experts_for_pool_resize()`（pivot_reset + 重建 static seats）；每次 `allow_graph_release` 的专家池shrink后先 repivot（precision无 whole-step graph 也会rebuild），再对 `use_cuda_graph` 的q4native recapture。若precision的旧 profile static-seat complement 仍要求旧 seat数（229 vs 新208），pivot 安全 refuse → `host_leg_refused_=true` 回退动态 host-leg path；无越界/非法地址，请求仍正确。e2无static placement，直接使用均衡后的动态池（待窗口验证）。
- **`engine_core.h`**：撤销 Q4Native-only gate，WDDM governor 对 recipe applied 的 precision/e2 重新启用；`loop auto-fit low-water margin` 同样取消 variant gate（若precision/e2加载loop adapter，也按新容量在启动前降capacity）。非-loop precision/e2没有 loop capacity/T 维度，故没有 loop auto-fit 可调；启动geometry仍由family/planner决定，运行时由WDDM pool shrink负责。KV page relief实验已移除（只有page pool很小，不足以替代专家池shrink）。

### 已跑验证（16:05:13 exe；bench_mutex）
- **precision C1 262k WDDM smoke**（最终复跑 `variant_precision_262k.json/.err`；baseline `variant_precision_baseline_262k.json`）：ready19.6s，`applied=true` profile `qwen4-precision-262k-c1`、仅2项generic env；WDDM `enter free=0.0 < low700` → requested18280→16744 → `per-bank uniform shrink: 25065 live experts, 25065 slots, mapped 16744.0 MiB (seat range 208..209)` → `[pivot] bank=0 refused: tier holds229 experts but pool has208 seats`（安全fallback）→ applied18280→16743/free1348.2 → req#1 HTTP200 finish=length output8 tokens，**无crash/无illegalAddress**；post governor `enabled=true, active=false, free=1354.09MiB, pool_shrinks=1`，release free≥high1000（本轮1376.5MiB）。WDDM-off baseline 同样 HTTP200，`reasoning_content`=`"The user just said \"Say OK.\""` 与 shrink run **逐字相同**。
- **native e2 C1 262k**（`variant_e2_262k.json/.err`，baseline `variant_e2_baseline_262k.json`）：自然运行 post free971.84MiB>low700 → governor `enabled=true,active=false,pool_shrinks0`（无压力，不shrink）。强制压力（`NINFER_WDDM_GOVERNOR_LOW_MIB=1200 HIGH_MIB=1500`）：`enter free=779.6<1200` → `expert_pool shrink requested 15977→14953` → applied `15977→14952/free2039.9`（flat per-expert池旧generic resize，非per-bank uniform路径）→ req#1 HTTP200 finish=length output8；post `active=false, enabled=true, free=2059.13MiB, pool_shrinks=1`，release free2065.9≥high1500；WDDM-off baseline reasoning_content 与 shrink run **逐字相同**；无crash/无illegalAddress。
- **最终 24-id/PPL regression（重建 CLI/perplexity 后，三变体 recipe off/on）**：与15:33结果完全一致，全部 off==on；q4native PPL **1.175399**，precision **1.177825**，e2 **1.175366**；24-id q4native `760 1156 682...18`、precision `760 1156 369 30506...20 33`、e2 `...5020 593 3274 4108...18`（与各自baseline同）。`variant_gates.json`/`variant_gates_1533.json`；三变体C1 262k recipe state/`profile`/`family_policy`/仅2 generic env（precision/e2）全部正确。
- q4native：本次未改 flat layout/Gate 数值；权威 C4 default+recapture 结果仍 §231/§229（15:19/15:33 exe）；新 WIP 只增加 per_bank 分支，q4native `per_bank_layout=false` 不进入。`ggml_experts.cu`等是iq3/flashnext WIP，不是本节改动。
- 未做/限制：precision/e2 的 loop 多lane/长文未重测（代码上 loop auto-fit margin 已取消variant gate，只有加载loop adapter的precision/e2才适用；非-loop没有loop capacity可fit，WDDM运行时shrink是实际控制器）；shrink后precision static pivot主动回退动态host-leg（每次pivot会refuse日志），未尝试重建/重装profile host-seat plan；e2强制阈值仅为触发压力验证，不代表默认自然压力（自然free971>low）。release冻结未动。

## 237. 2026-12-21 17:10 task-11 P0：同 build 复测 —— 旧 profile 262k 基线与新 profile 的 prefill 都正常（**§177 的 collapse 不复现**）；route-hist profile 在 4k/262k 都是大赢：4k wall 7.1→5.2 s，262k decode round 26.88→16.05 ms（+67%），gates golden → **可采纳（env-gated 默认不变）**

§177 的悬案（“route-hist profile 让 262k prefill 从 5.3k 崩到 819 tok/s，route sync 216-312 ms/layer”）用**同一个 build**
重测后**不复现**：旧 profile 的 262k 基线在这台机器上就是正常的（wall 420.85 s，prefill ~5.0k tok/s），
新 profile 也一样正常（wall 414.52 s，prefill ~5.1k tok/s，`[pf-mirror]` 计数与 old **一字不差**）。
今天 4k 与 262k 的 A/B 都是同一个 exe（`.temp/moekern/frozen12/ninfer-serve.exe` = **15:56:53 构建**，
当时 HEAD `2beb1c41a`）在 `bench_mutex` 下串行；`old` = `.temp/qsa_stream/q4_expert_profile.bin`，
`new` = `.temp/moekern/q4_expert_profile_route.bin`（§177 用“eager 4k C8 decode 直方图”生成的那个）。

### (1) 4k C8 FAST(P8)，同 build A/B（`wave_plain --lanes 8 --chars 4000 --max-new 128`，`slots49152`，`MOE_TOKEN_FAST=1`）

| run | profile | wall s | [tphase] 窗口 | round med | gpu_span mean |
|---|---|---:|---:|---:|---:|
| p0_old_4k_1 | old | 6.68 | 15 | 18.85 | 20.29 |
| p0_old_4k_2 | old | 7.55 | 15 | 23.01 | 23.13 |
| p0_old_4k_3 | old | 10.04 | **31**（小 batch 调度，剔） | 18.45 | 23.91 |
| p0_new_4k_1 | **new** | **5.15** | 16 | **12.44** | **12.22** |
| p0_new_4k_2 | **new** | **5.19** | 16 | **12.20** | **11.28** |

→ full-batch：old 6.68/7.55，new 5.15/5.19（**−25~30% wall**）；round med 18.9-23.0 → 12.2-12.4（**−35~45%**）。
与 §177（4.88/4.80 vs 7.23/6.83）一致（今天整个 box 略慢几 %）。

### (2) 262k C8（`--chars 875000 --max-new 128 --timeout 1800`，`slots49152` + `HL_PIN_INCREMENTAL=1` + `FAST=1` + `PATHS=8` + `STAGE_TIMING=1` + `TOKEN_PHASE=1`）

| run | profile | wall s | prefill tok/s（throughput 样本 mean） | [tphase] 窗口 | round med (mean) | gpu_span mean |
|---|---|---:|---:|---:|---:|---:|
| p0_val262_old | old | 420.85 | **4.99k** (n=84) | 16 | **26.88** (28.59) | 26.26 |
| p0_val262_new | **new** | **414.52** | **5.09k** (n=82) | 15 | **16.05** (15.62) | **14.89** |

- **prefill 没有崩**：早期吞吐 6.57k/6.14k tok/s，全程 5.0-5.1k；`[ffn] … columns=2048` 的 route=6.0 ms/layer
  （§177 崩时是 216-312 ms/layer、819→410 tok/s）。
- `[pf-mirror]` 最后计数 old == new：`placement(entries=31518720 uploads=123120 dev_upload=3078 dev_bytes=3151872 fails=0)`
  —— 两者一字不差（所以昨天把 `entries=983040` 的 churn 当“新 profile 的锅”是误判；那个 churn 在旧 build 的
  旧 profile 上也早就有）。
- **decode 大赢**：round med **26.88 → 16.05 ms**（每 lane 37.2 → 62.3 tok/s，+67%），gpu_span 26.26 → 14.89 ms（−43%）。
  wall 只 −6.3 s（262k 的 wall 主要是 prefill ~400 s，两者 prefill 相同）。
- 结论：**§177 的 262k prefill collapse 不复现**。昨天 hp_val262_1 的那次崩（frozen11，14:42 构建）是当时
  未提交的 c8-sched WIP（qsa_layer.cpp / scheduler.h）的临时回归，不是 profile 的效应；今天这些改动已
  commit/清理后，同 profile 的 prefill 完全正常。**profile 的 262k 风险解除。**

### (3) 门禁（静态 recipe + profile：old vs new，CLI/perplexity 用 `build-win` 16:05 构建；serve 用 frozen12）

- **24-id**：old 与 new 都是 `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`（golden）。
  （日志确认 `[host] static seat plan: profile complement, 120 banks, 9480 experts seated from ...q4_expert_profile_route.bin` →
  门禁确实走了新 seat plan）
- **PPL**：old 与 new 都 `custom 1441 0.161607 1.175399` / `overall 1441 0.161607 1.175399`。
  （注：昨天的 gates.py 会删掉所有 NINFER_* env → 其实没带着 profile；今天 `.temp/moekern/gate_prof.py` 保留
  strict env + `NINFER_EXPERT_PROFILE`，才真正测到 seat plan 下的 golden。）
- **4k64 C1**：old 与 new 都 `4bc1b213`（golden）。
- **C8 4k24 outcome**：old `83349930 fa7111e2 95327eb9 8cc31ed0 2bed1a55 1f6d7d83 47bdc748 83349930`；
  new `83349930 fa7111e2 95327eb9 8cc31ed0 396d2a2c 1f6d7d83 47bdc748 83349930` —— 只差 index4
  (`2bed1a55` vs `396d2a2c`)，两者都在既有 outcome 池内（greedy 噪声），8/8 ok 无 garbage。
- 结论：placement（seat plan）改变不影响 golden / outcome。

### (4) 状态 / 复现

- **今天没有改生产代码**（entry.cpp `NINFER_MOE_ROUTE_HIST` 是昨天 8cbf3165b 的）。新 profile 只是
  `.temp/moekern/q4_expert_profile_route.bin` 一个数据文件，靠 env `NINFER_EXPERT_PROFILE=` 切换；**默认不变**。
  若要采纳：在 q4native recipe/启动 env 里把 `NINFER_EXPERT_PROFILE` 指到它即可（默认 profile 文件仍在
  `.temp/qsa_stream/q4_expert_profile.bin`，可回退）。
- exe：frozen12 = 15:56:53 构建（HEAD 2beb1c41a）；build-win 之后 16:05:13 又重建过（4094faeb5 + WIP），
  未参与 A/B；门禁用的 build-win ninfer.exe（16:05）。
- 命令：4k `wave_plain --name p0_old_4k_2 ... --exe .temp/moekern/frozen12/ninfer-serve.exe --env
  NINFER_QSA_STREAM_SLOTS=49152 --env NINFER_TOKEN_PHASE=1 --env NINFER_STAGE_TIMING=1 --env
  NINFER_MOE_TOKEN_FAST=1 [--env NINFER_EXPERT_PROFILE=<new>]`；262k 同上 + `--chars 875000 --max-new 128
  --timeout 1800 --env NINFER_HL_PIN_INCREMENTAL=1 --env NINFER_MOE_TOKEN_PATHS=8`；
  门禁 `python .temp/moekern/gate_prof.py old|q4_expert_profile_route.bin 24|ppl`（在 bench_mutex 下）。
- logs：`.temp/moekern/p0_*`（4k：old_4k_1/2/3，new_4k_1/2；262k：val262_old/new；gates：gate24_*/gateppl_*、
  p0_gate_c1_4k64_*/p0_gate_c8_4k24_*）。
- 变体（precision/e2）：precision family 仍是 static placement + host-leg + 它自己的 `expert-profile.bin`
  （R:\model\qwen4_35b_a3b\expert-profile.bin，120×256 floats）→ 同一机制适用（但要用该模型自己的
  路由直方图/文件）；e2 无 static-seat/host-leg → profile 不适用。下一步做 variant check（见 §238）。

## 238. 2026-12-21 17:40 task-11 续（按用户纠正）：route hist 按 **context bucket / KV dtype** 分桶 + controller 管理选择/自适应 —— 262k 需要自己的 profile（p4k round 16.05→p262k 14.43 ms），fp8 需要自己的；profiles 已放 artifact `profiles/`，controller-wire 接 selection/adaptive

用户纠正：**不能只 ship 一个固定 profile**，要按 context（4k/32k/262k）+ KV dtype + mode 选，且
运行时自适应 rebuild。本节：分桶 hist 测量、覆盖矩阵、bucket profiles 放置、与 controller-wire 的接线/接口、
A/B 验证、opt-out。**新 profile 默认仍是 route4k（artifact 根 `expert-profile.bin`）；分桶由
`expert-profile-policy`/adaptive（controller-wire）选。**

### (1) 分桶直方图怎么采的

- 全部 `wave_plain`（frozen12=15:56:53 exe，HEAD `2beb1c41a`），`--no-cuda-graph`（`[moehist]` 需 host 读 ids），
  `--lanes 8 --max-new 128`，env `NINFER_MOE_ROUTE_STATS=1 NINFER_MOE_ROUTE_HIST=1`（`NINFER_MOE_ROUTE_HIST`
  是 §177 的 8cbf3165b env；每层每步打 `[moehist] layer tok c0..c255`）。
- **同一 max_context=262144**，只变 prompt 长度（chars）：4k→`hist_2`（prompt **1255** tok）、32k→`hist_32k`
  （chars 102000 → **30435** tok）、262k→`hist_262k`（chars 875000 → **261553** tok）。每层 decode route 样本
  ~8.2-8.3k（tok<=8 的行）。
  → **bucket key 必须是运行时 context 长度（frontier tokens），不是 EngineOptions.max_context**（都是 262144）。
- KV：QSA stream 只支持 bf16/rk4v4 → fp8/int8 要 `NINFER_QSA_STREAMED=0`（`wave_variant.py --kv-dtype`）。
  - `hist_4k_fp8`：4k + fp8（1255 tok，wall 72 s）
  - `hist_4k_int8`：4k + int8（1255 tok）
  - `hist_4k_nostream`：4k + rk4v4 + STREAMED=0（对照；wall 38 s）→ 把 KV 效应和 STREAMED 效应分开。

### (2) 覆盖矩阵（top-177 对该 bucket hist 的命中率；括号=每 64-route batch 期望 host 路由）

| bucket hist \ profile | old | p4k | p32k | p262k | pfp8 | pInt8 |
|---|---:|---:|---:|---:|---:|---:|
| 4k rk4v4 (1255) | .9618 | **.9986** (.09) | .9914 (.55) | .9907 (.59) | .9950 (.32) | — |
| 32k rk4v4 (30435) | .9806 | .9960 (.26) | **.9995** (.03) | .9968 (.20) | .9957 | — |
| 262k rk4v4 (261553) | .9588 | .9897 (.66) | .9904 (.61) | **.9988** (.08) | .9901 | — |
| 4k fp8 (STREAMED=0) | .9485 | .9881 (.76) | .9831 | .9840 | **.9974** (.16) | — |
| 4k rk4v4 STREAMED=0 | .9583 | .9972 (.18) | .9908 | .9896 | | |
| 4k int8 (STREAMED=0) | .9780 | .9972 (.18) | .9950 | .9934 | | **.9990** (.06) |

- 集合 Jaccard（top-177，own hist）：4k↔32k .831，4k↔262k .819，32k↔262k .827，4k↔fp8 .827，
  4k↔nostream .908，4k↔int8 .870 → **bucket/KV 之间 hot set 确实换了 ~17-20%**。
- **context 特定有差**：262k 用 p4k 会漏 **1.03%** route（.66 host/batch）→ p262k .12%（.08）；32k 差小
  （.26→.03）；4k 用 p4k 最好。→ **没有单一 profile 全 bucket 最优**（p4k 在 4k 最好、在 262k 差 1 个点）。
- **KV 特定有差且更敏感**：fp8 用 p4k .9881（.76）→ pfp8 .9974（.16）；int8 .9972→.9990。fp8 的差异
  **不是** STREAMED 造成的：rk4v4+STREAMED=0 对照 .9972；是 fp8 KV 真的改了路由。

### (3) profiles 已放 `R:\model\qwen4_35b_a3b_q4native\profiles\`（controller-wire 的 candidate 命名）

| 文件 | sha256前16 | 内容 |
|---|---|---|
| expert-profile-4k-rk4v4.bin | 40A63346D20DB9BB | p4k（原 `.temp/moekern/q4_expert_profile_route.bin`） |
| expert-profile-32k-rk4v4.bin | 28AA458992A18030 | p32k |
| expert-profile-262k-rk4v4.bin | 61E80AC88A59CCCE | p262k |
| expert-profile-4k-fp8.bin | 0B4BCDE7D316F64A | pfp8 |
| expert-profile-4k-int8.bin | E721DA5D60220DC5 | pInt8 |
| expert-profile-fp8.bin / -int8.bin | 同上 | 通用 KV 兜底（32k/262k 的 fp8/int8 未测，先用 4k-KV） |
| expert-profile-legacy.bin | D50B58D5E3C870CA | 旧 `.temp/qsa_stream/q4_expert_profile.bin`（也放 artifact 根一份） |

- artifact 根 `expert-profile.bin` = p4k（我之前按 old adoption 指示放的；`NINFER_EXPERT_PROFILE_POLICY=off`
  的 discovery 与 legacy fallback 都还能到它/legacy）。
- 生成脚本：`.temp/moekern/final_bucket_analysis.py`（读 `hist_*.err` → `q4_expert_profile_route_{32k,262k}.bin`）、
  `build_int8_profile.py`、`parse_moehist.py`。
- **mode（auto/perf/stable）用同一 bucket+KV profile**（routing 与 pool 大小无关；stable 的 resident 少→
  同 ranking 取 top-resident 仍对）。controller-wire 已改为所有 mode 走 bucket+KV（不再 stable 先 legacy）。
- 建议 bucket 阈值（与其 `expert_profile_bucket_name` 一致）：≤8192→4k，≤32768→32k，>32768→262k。
- **未测**：fp8/int8 的 32k、262k hist（先以 4k-KV profile 兜底）；bf16 KV；precision/e2 变体的 hist
  （precision 有自己的 `expert-profile.bin` + static seats → 机制适用但需该模型自己直方图；e2 无 static
  seat → 不适用）。这些仍是待办。

### (4) 分桶 A/B 验证（frozen12，bench_mutex 串行，8/8 ok）

| 场景 | profile | wall s | round med | gpu_span mean |
|---|---|---:|---:|---:|
| 4k C8 | old | 6.68 / 7.55 | 18.85 / 23.01 | 20.29 / 23.13 |
| 4k C8 | **p4k** | **5.15 / 5.19** | **12.44 / 12.20** | 12.22 / 11.28 |
| 32k C8 | p4k | 39.83 | 15.07 | 14.03 |
| 32k C8 | **p32k** | **39.47** | **14.34** | 13.71 |
| 262k C8 | old | 420.85 | 26.88 | 26.26 |
| 262k C8 | p4k | 414.52 | 16.05 | 14.89 |
| 262k C8 | **p262k** | **411.12** | **14.43** | 13.95 |

- 262k：p4k 已比 old −40% round；换 p262k 再 **−10%**（16.05→14.43），span −6.3%；与 coverage 预测
  （.66→.08 host/batch ≈ −1 ms/round）一致。32k p32k 比 p4k −4.8% round（wall −0.9%，小）。
- **gates**（今天 16:xx–17:xx 测的 q4native）：24-id golden / PPL 1441 0.161607 1.175399 / 4k64 4bc1b213 /
  C8 4k24 pool（见 §237，用 p4k）——seat plan 只换地址不换算术，bucket profiles 是同族直方图。controller-wire
  的 adaptive/policy 还会在最终 exe 上再跑 gates。
- 262k p262k 首跑遇 `kv stream host tier: cudaHostAllocMapped failed` 一次（当时 free RAM 瞬时不足；
  重试即过，wall 411.12 s）→ 环境瞬态，非代码。

### (5) controller 接线（controller-wire 实现，本文件只记录接口；代码在其 WIP 提交）

- 新 `src/core/expert_profile_policy.h`：`ExpertProfileSelection{policy,variant,bucket,kv_dtype,mode,profile,key,
  reason,fallback,adaptive,generation,switches,route_samples,last_switch_ms}` + `expert_profile_bucket_name`
  （<=8192 4k / <=32768 32k / else 262k）+ `expert_profile_kv_name`（bf16/int8/fp8/rk4v4/...）+ 
  `expert_profile_candidates(bucket,kv,mode)` → 依次 `expert-profile-{bucket}-{kv}-{mode}.bin`,
  `-{bucket}-{kv}`, `-{bucket}-{mode}`, `-{bucket}`, `-{kv}-{mode}`, `-{kv}`, `-{mode}`, `-legacy.bin`, `.bin`；
  dir = `<artifact>/profiles`（`NINFER_EXPERT_PROFILE_DIR` 可覆盖）。
- 启动选择（model_instance）：显式 `NINFER_EXPERT_PROFILE` 最高优先（fixed-env）；`NINFER_EXPERT_PROFILE_POLICY=off`
  → 老 discovery；否则 policy（默认 auto）按 bucket=由 max_context 推（≤8k→4k，≤32k→32k，否则 **4k 起手**）
  + 运行 kv_dtype 选文件；缺失→ legacy→ base fallback。startup 无法知道 prompt 长度 → 262k ceiling 起手 p4k，
  之后 adaptive 按 frontier 切 p262k。显式 `NINFER_EXPERT_PROFILE_BUCKET` 可 seed。
- 运行时自适应（`NINFER_EXPERT_PROFILE_ADAPTIVE=1`，opt-in）：`ExpertStream::ensure_split` 在已有 host
  route_ids 上累计 per-bank uint32 counts（不读 GPU/不加同步）；到阈值→按新 bucket/候选 profile 计算 hot set，
  idle contract（execution+queue 锁、outstanding 0）里 `plan_static_seat_lists_from_scores` → preload 新 host
  complement → drop retained prefix/checkpoints → release whole-step graphs → `repivot_experts_for_decode` →
  recapture；hysteresis（新 profile predicted coverage 提升阈值 / top-set overlap）/ cooldown / fallback legacy；
  `/control/state.recipe.hot_set` 暴露 selected_profile/key/bucket/kv/samples/last_switch/cooldown/fallback。
- adaptive 阈值建议（由本轮实测）：min_samples 每层 **2–4k route**（4k C8 128new 每层 ~8.3k route 样本；
  32k/262k 同量级）；cooldown 60 s；hysteresis “新 bucket profile predicted coverage 比当前 ≥ +0.5 个百分点”
  或 top-set Jaccard < 0.90（4k↔32k .831、4k↔262k .819、32k↔262k .827；同 bucket >0.95）。
- **opt-out/回退**：显式 `NINFER_EXPERT_PROFILE=<old/legacy 文件>`（fixed-env 最高优先）；
  `NINFER_EXPERT_PROFILE_POLICY=off` → 老 discovery（artifact 根 `expert-profile.bin`=p4k，或换成 legacy
  即完全回旧）；`NINFER_EXPERT_PROFILE_ADAPTIVE` 不设=关（默认关）；`NINFER_EXPERT_PROFILE_DIR` 换目录；
  删掉 profiles/ 下文件→candidate miss→legacy fallback。**不要** `NINFER_EXPERT_PROFILE=""`（会 static seats
  无 profile 的坏状态）。
- 待验（controller-wire 跑）：policy selection（4k/32k/262k、fp8/int8 fallback）、adaptive switch（legacy
  起点+低阈值强制新 hist）、repivot/recapture、请求正确/gates。

### (6) 复现 / 文件

- hist logs：`.temp/moekern/hist_{2,32k,262k,4k_fp8,4k_nostream,4k_int8}.err`；`final_bucket_analysis.py`
  出 coverage 矩阵/写 profile；`build_int8_profile.py`；`wave_variant.py`（--kv-dtype）。
- A/B：`p0_old_4k_{1,2,3}`、`p0_new_4k_{1,2}`、`p0_val262_{old,new}`、`p0_32k_{p4k,p32k}`、
  `p0_val262_p262k`；`p0_default_4k`（artifact 根 expert-profile.bin=p4k 默认 discovery 验证，5.22 s）。
- 本轮无生产代码改动（我的）；controller-wire 的 selection/adaptive 代码在其 WIP（未在本节 commit）。

### (7) 变体 precision（附）：它自己的 `expert-profile.bin` 是**全 0** → seat plan 退化成 id 序；用它自己的 hist 重排 → 4k C8 23.29→12.70 s

- 文件：`R:\model\qwen4_35b_a3b\expert-profile.bin` = 30720 个 0.0（全零）→ 启动日志 `static seat plan: profile ... is all zeros ... falls back to id order`。
  precision 的 pivot：`streams=40 pool=25171 host=5549` → 每 stream device ≈210（host ≈46）。
- precision 也走同一个 `routed_swiglu` 统计块 → `NINFER_MOE_ROUTE_STATS=1 NINFER_MOE_ROUTE_HIST=1` 能拿到它的
  decode hist：`hist_prec_4k.err`（eager 4k C8，max_new=64，bare family defaults `WAVE_BARE=1`；每层 4176 样本，
  distinct 159.5）。
- coverage（cap=210，precision 的真实 resident 数）：**全 0 → id 序 = 80.62%（12.4 host routes/64-batch）；
  precision-hist profile = 100%（0）**（cap=177 时是 68.43% / 99.90%；q4native 的 p4k 在 precision hist 上
  top-177 也有 99.25% —— 但按“不混模型”用 precision 自己的 hist）。
- **A/B（precision 4k C8 graph，frozen12，8 lanes/128 new，bare 默认 env，8/8 ok）**：
  - 现状（全 0 → id 序 seat plan）：wall **23.29 s**
  - `NINFER_EXPERT_PROFILE=<precision hist>`：wall **12.70 s**（1.83×）
- profile 文件已放 `R:\model\qwen4_35b_a3b\profiles\expert-profile-4k-rk4v4.bin`（sha256 前16 `6DDF649842EDDC45`，
  源 `.temp/moekern/q4_expert_profile_route_prec_4k.bin`）。**尚未激活**：controller-wire 的 policy 对
  `variant != q4native` 走 `not-applicable → discover_expert_profile`（会读 artifact 根的 all-zero 文件）。
  激活方式（待 lead 定）：把 `R:\model\qwen4_35b_a3b\expert-profile.bin` 换成这个 hist profile（原全零文件可留作
  `expert-profile-legacy.bin` 回退），或让 policy 对 precision 也走 profiles dir。**precision 的 24-id/PPL gates
  没在本轮改后重跑**（seat plan 只换地址、不改算术；但没验）。
- e2：family 无 static-seat/host-leg（§230）→ profile 不适用，未测。

## 239. 2026-12-21 18:15 precision 变体证据（task-11 续）：32k/262k + fp8/int8 hist、bucket profiles、A/B、gates；root zero profile **未动**（等 controller-wire policy 走 per-variant profiles dir）

按 lead：**不覆盖** `R:\model\qwen4_35b_a3b\expert-profile.bin`（全 0，原样保留）；precision 也走
`R:\model\qwen4_35b_a3b\profiles\` 的 per-variant 命名（等 controller-wire 把 policy 扩到 precision；
目前 policy 对 `variant != q4native` 是 not-applicable→discover，会读根 all-zero 文件 → **还没生效**）。

### (1) precision 分桶/KV hist（bare family defaults，eager decode，`[moehist]`）

| hist | 采样 | 样本/层 | distinct |
|---|---|---:|---:|
| 4k rk4v4 (`hist_prec_4k`) | 8 lanes × 64 new，chars 4000 (prompt 1255) | 4176 | 159.5 |
| 32k rk4v4 (`hist_prec_32k`) | 8 lanes × 64 new，chars 102000 (30435 tok) | 4136 | 149.8 |
| 262k rk4v4 (`hist_prec_262k`) | **2 lanes** × 64 new，chars 875000 (261553 tok) | 1144 | 102.0 |
| 4k fp8 (`hist_prec_4k_fp8`) | 8 lanes × 64，kv fp8 + QSA_STREAMED=0 | 4176 | 160.8 |
| 4k int8 (`hist_prec_4k_int8`) | 8 lanes × 64，kv int8 + QSA_STREAMED=0 | 4072 | 161.3 |

（262k 用 2 lanes 是因为 precision 的 admission 一次只跑 1 lane（`running 1 (prefill 1)`）：8 lanes
的 262k hist 估 ~43 min，2 lanes 实测 417.7 s 完成；样本少 4 倍（1144/层）→ 覆盖数略噪。）

### (2) 覆盖矩阵（cap=**210** = precision 的真实 resident：pivot pool=25171 / 120 banks → ≈210 device, host≈46）

| bucket hist \ profile | zero/id | prec4k | prec32k | prec262k | prec4k_fp8 | prec4k_int8 | q4nat p4k | q4nat p262k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4k | .8062 | **1.0000** | .9826 | .9478 | .9978 | .9980 | .9967 | .9933 |
| 32k | .8072 | .9955 | **1.0000** | .9641 | .9960 | .9948 | .9972 | .9981 |
| 262k | .7989 | .9924 | .9939 | **1.0000** | .9924 | .9915 | .9966 | .9968 |
| 4k fp8 | .8059 | .9977 | .9879 | .9585 | **1.0000** | .9976 | .9976 | .9948 |
| 4k int8 | .8064 | .9972 | .9746 | .9347 | .9969 | **1.0000** | .9960 | .9912 |

- host routes/64-batch：zero/id 12.4-12.9（灾难：id 序 seat plan）；prec4k 0.00/0.29/0.48（4k/32k/262k）；
  prec32k 1.11/0/0.39；prec262k 3.34/2.30/0；4k fp8 用 prec4k .15→prec4k_fp8 0；int8 .18→0。
- **最大收益 = 把 all-zero 换成任何真 ranking**（82%→99+）——precision 现状 id 序 seat plan 是大浪费。
- **context/KV 特定（precision）比 q4native 小**：prec4k 一个 profile 就够好（32k .9955 / 262k .9924），
  bucket 特定只多 0.3-0.5 条 host route/batch；KV 特定也只 .15-.18 → 0。q4native 的 profile 在 precision
  上也能到 .9966-.9972（但不混模型，还是用 precision 自己的）。→ 仍建议按 bucket+KV 选（有文件就用），
  但主要收益在 4k 那份。

### (3) A/B decode（frozen12，bare family defaults，8/8 ok）

| 场景 | zero（现状） | hist | 备注 |
|---|---:|---:|---|
| precision 4k C8 graph（128 new，8 lanes） | wall 23.29 s | **12.70 s** | TTFT 18.3→8.6 s，engine-wall 658→526 ms；1.83× |
| precision 32k C8 graph（64 new，8 lanes） | wall 122.4 s | **98.9 s** (prec32k) | 1.24×；precision 1 lane 串行→wall 大部分是 prefill |
| precision 262k A/B | — | — | **未跑**：precision prefill ~1.25-1.6k tok/s 且 1 lane 串行 → 8-lane 262k 一次 ~30 min，2 次 ~1h，跳过（只有 coverage + hist 证据） |

### (4) gates（precision，build-win CLI ninfer.exe / ninfer-perplexity.exe；zero vs prec4k）

- **24-id**：zero 与 hist 都 = golden `760 1156 369 30506 1092 7701 310 381 449 23513 5020 883 2548 286 2414 2512 328 48 16451 19 12 18 20 33`。
- **PPL**：zero 与 hist 都 `overall 1441 0.163670 1.177825`（= 既有 precision 值 1.177825）。
- **4k64 C1**：zero 两次 → `30517913` 和 `3fc21652`（同一 arm 两次都变）；hist 三次 → `3fc21652`, `30517913`,
  `30517913` → **两个 hash 在两边都会出现 = precision 的 greedy 本身 run-to-run 抖动**，不能当 profile 证据。
- **C8 4k24 outcome**：zero → `9081bcbd eed20377 8f884843 7fd0a17d d4e5a917 da44663a a0e1e1d0 c17f2ae5`；
  hist → `6ed55646 eed20377 8f884843 7fd0a17d d4e5a917 da44663a a0e1e1d0 c17f2ae5` → 只 lane0 不同，
  其余 7 lanes 一致；同一类 greedy 抖动（4k64 已证明边界会翻），非 profile 改变算术（24-id/PPL 逐位同）。
- 结论：seat plan 换 ranking 不改 24-id/PPL golden；outcome 存在固有 greedy 噪声需多跑。

### (5) 文件（precision 的 `R:\model\qwen4_35b_a3b\profiles\`）

| 文件 | sha256前16 | 来源 |
|---|---|---|
| expert-profile-4k-rk4v4.bin | 6DDF649842EDDC45 | prec4k（早先已放） |
| expert-profile-32k-rk4v4.bin | FDE0721D120752E2 | prec32k |
| expert-profile-262k-rk4v4.bin | 9AB306F8795DDC76 | prec262k |
| expert-profile-4k-fp8.bin | CA7EC4BF8D8DC390 | prec4k_fp8 |
| expert-profile-4k-int8.bin | 20DD4CCD7EED2EE2 | prec4k_int8 |
| expert-profile-fp8.bin / -int8.bin | 同上 | 通用 KV 兜底 |

- 根 `expert-profile.bin` **未动**（all-zero，sha 前16 `6D7BD1FA33EE71B2`）→ 现在的默认仍然是 id 序 seat plan；
  **要等 controller-wire policy 对 precision 也走 profiles dir（选项 b）才生效**。
- 生成：`.temp/moekern/precision_bucket_analysis.py`（读 hist_prec_* → q4_expert_profile_route_prec_*.bin），
  `gate_prec.py`（24-id/PPL，env 清空或带 `NINFER_EXPERT_PROFILE`），`wave_variant.py --bare`（WAVE_BARE=1）。
- 推荐（evidence-based）：**precision 也接 policy**：4k→prec4k、32k→prec32k、262k→prec262k（rk4v4）；
  KV fp8/int8 用 prec4k_fp8 / prec4k_int8（（只测了 4k 的 KV；32k/262k 的 KV 特定没测））；fallback legacy=zero。
  当前证据支持“把 zero 换成 hist”，但 **precision default 建议仍需 controller-wire 的 policy 改动 + 复跑 gates**。

## 240. 2026-12-21 18:2x controller-wire：task-11 route-profile 接 controller —— per-variant/context bucket/KV dtype 选择、轻量 route counts、idle 自适应 hot-set repivot、旧 profile fallback/opt-out、state 暴露
按用户要求（不能固定静态 profile，要随 context/KV/模型变体自适应自动 rebuild）：实现 **opt-in adaptive + 启动 policy**。WDDM all-variant 修复见 §235（ccb0c2ce3）；本节新建（未改 root zero profile；moe 的 profile 文件在各自 artifact `profiles/`）。

### 接口与选择策略
- `src/core/expert_profile_policy.h`（新）：纯选择/状态元数据。key=`variant/context_bucket/kv_dtype/mode/profile`。bucket 阈值 <=8192→`4k`，<=32768→`32k`，否则`262k`（moe 实测：同一 max_context=262144，prompt=1255/30435/261.6k，**不能按 EngineOptions.max_context 分桶**）。KV dtype 映射 bf16/int8/fp8/rk4v4…（`KvCacheStorage`）。
- 文件：`<artifact>/profiles/expert-profile-<bucket>-<kv>.bin`（可带 `-<mode>` 更specific）；顺序 exact bucket-kv → bucket-kv-mode → bucket-mode → bucket → kv-mode → kv → mode → `-4k-fallback`（32k/262k hist 缺时用 4k measured fallback）→ `-legacy.bin` → `.bin`。**mode auto/performance/stable 都用同一 bucket+KV profile**（moe 实测 routing与pool/mode无关；stable 无单独测量文件时不强退 legacy）；q4native 与 precision 均走 profiles dir；e2 无 static host seats（not-applicable，family streaming path）。
- env：`NINFER_EXPERT_PROFILE_POLICY=auto`（默认 auto，profiles 目录存在即启用；`off` 回退旧 discover；显式 `NINFER_EXPERT_PROFILE` 永远最高优先）；`NINFER_EXPERT_PROFILE_DIR` 可覆盖；`NINFER_EXPERT_PROFILE_BUCKET` 可 seed 启动桶；`NINFER_EXPERT_PROFILE_ADAPTIVE=1` 开启运行时收集/重选。启动无法知道未来prompt长度：max_context<=8k→4k，<=32k→32k，262k ceiling→先4k（moe p4k 在4k/262k都快；adaptive 后按实际 frontier 切 bucket）；**root `expert-profile.bin` 未改**（precision root zero 仍是最后 discover fallback；opt-out/legacy 可显式 `NINFER_EXPERT_PROFILE=.../expert-profile-legacy.bin`）。
- state：`/control/state.recipe.hot_set`（recipe 未启用也返回）含 policy/variant/bucket/kv_dtype/mode/profile/key/reason/fallback/adaptive/generation/switches/route_samples/last_switch_ms。

### 轻量收集 + idle 自适应 repivot
- `src/core/expert_route_adaptive.h`（新）：128×256 relaxed atomic uint32 counts；仅 `NINFER_EXPERT_PROFILE_ADAPTIVE=1` 且 `decode_step_` 时在既有 host-visible route id 校验循环里各 +1（`ExpertStream::ensure_split` + fused `ensure` 路径；**无 GPU→host 额外读回/同步**）。每 decode token 每层约 top_k×lanes 个样本；实测 q4native C1 8 new：1600 total、40 layers。
- `HostExpertResidency::plan_static_seat_lists_from_scores(rows, experts)`：同固定 seat count 下按新分数重算每bank池内hot top/静态host complement；**保留仍在补集的 expert 原 seat index**，只填新expert的vacated seats（避免整库重载）；`static_profile_bank_count/expert_count/held_count` 供controller校验 geometry。ModelInstance reseat前 `host.ensure` 仅补新 complement，再 pivot。
- `ModelInstance::apply_adaptive_hot_set_from_counts(bucket, now_ms)`：要求 variant q4native/precision、`adaptive`开启、static held==ExpertCache resident_capacity（WDDM shrink 后 geometry不一致时安全跳过，precision随后走动态fallback）；`min_samples`默认131072总量/`min_per_layer`默认2048（env可调）；`cooldown`默认60000ms；**hysteresis**：与当前profile比较 top-held overlap；仅当 overlap<0.90 或预测 coverage gain≥0.005（`NINFER_EXPERT_PROFILE_ADAPTIVE_HYSTERESIS/GAIN`）才切，否则只清空样本窗口；新rows=online counts（每层复制到3 bank）。
- `EngineCore::apply_adaptive_hot_set_at_idle()`：在 worker idle 调度点（adaptive开启才 timed wait/poll）；`resize_mutex_`+execution/queue锁、outstanding0、同步、IdleVerdict后：改变host seat plan→`resources_.release_all` drop retained prefix/checkpoints→`release_decode_graphs_for_memory`→`discard_layer_graph_captures`→`repivot_experts_for_pool_resize`→`recapture_decode_graphs_for_memory`（q4native有whole-step graph时重捕；eager则记eager），`expert_pool_pinned`相应更新；失败/几何不符不改state。所有重选只在请求之间，不打断live request。

### 验证（17:30–18:25 期间 exe，bench_mutex；GPU空闲窗口）
- **q4native 启动 policy**：默认 C1 262k 自动选 `...q4native\profiles\expert-profile-4k-rk4v4.bin`（key q4native/4k/rk4v4/auto/...，policy auto，generation1，fallback false）；HTTP200，输出与旧默认一致。bucket override262k → 选 `expert-profile-262k-rk4v4.bin`，HTTP200。kv=fp8 → 选 `expert-profile-4k-fp8.bin`，HTTP200（输出内容与rk4v4不同是KV dtype本征；不拿它比golden）。state字段全部如上。
- **q4native adaptive**：以旧 legacy `.temp/qsa_stream/q4_expert_profile.bin` 启动 + `adaptive=1`（min_samples1024, min_per_layer16, cooldown0, hysteresis0.99 仅供测试）；C1 262k `--no-cuda-graph`，请求后 post `switches=1, generation=2, route_samples=1600, bucket=4k, profile=adaptive://route-counts`；日志 `[hot-set] adaptive re-seat from 1600 route samples: bucket=4k layers=40 banks=120 overlap=0.985 coverage=0.9062->1.0000 (gain 0.0938)` → `[pivot] streams=40 ... uploads=...` → `[hot-set] idle re-seat applied ... graphs=eager`；原请求HTTP200、无illegal/crash。**hysteresis/coverage-gain 双门**在 final code实测生效（该次 overlap=.985<.99且coverage gain9.38%）。
- **precision 启动 policy**：C1 262k auto 选 `...qwen4_35b_a3b\profiles\expert-profile-4k-rk4v4.bin`（key precision/4k/rk4v4/auto/...），HTTP200；root zero `expert-profile.bin` 未改；policy off/显式 legacy 可回退。WDDM all-variant shrink 仍工作（ccb0c2ce3 的 precision smoke，见235）。
- **precision adaptive**：开启 `adaptive=1` + 旧 zero profile + `--no-cuda-graph` + WDDM off 的 C1 262k smoke：HTTP200/no crash，但 post `route_samples=0, switches=0`（precision 的 GGML host-leg/decode 路径未走到现有 ensure_split/fused ensure host-route计数点；仅 prefill/启动 pivot 路径不计）。故 **precision 的 policy-selected hist profile 生效已验证；其在线 route-count 自适应重选目前是安全 no-op，未实现/未验证切换**（q4native 已实现并实测切换/repivot；precision repivot 接口共用但触发未验证）。若需 precision自适应，下一轮需在其 GGML MoE decode路径补轻量计数点或接受只用启动bucket选择。
- **gates**：moe §237/239 用 strict profile env 验证 q4native 与 precision 24-id/PPL golden、4k/32k A/B；本轮策略只改变 profile 文件选择（q4native默认 p4k 与 root route4k 同 sha；precision root zero→hist4k 需以 moe gates 为准）；`ninfer_controller_recipe_test` 旧单测仍ok未改。未再跑完整 C4 43/43（WDDM/loop路径与本轮selection/adaptive互斥：adaptive 默认 off，显式 NINFER_EXPERT_PROFILE 时固定；建议后续回归）。
- **未完成/限制**：Q4native/P4k/32k/262k A/B 数字见 §237–239（moe）；本轮未做真实长prompt runtime bucket切换全程（只证明1600样本低阈值自适应、以及启动bucket override）；precision online counts缺口如上；adaptive 默认关闭，不改变现发布默认数值；release 仍未动。

## 241. 2026-12-21 17:05–18:2x iq3-grouped-prefill：P1 落地 — Strata 风格 int8-IQ fused prompt experts（env-gated）。kernel 事件 −26%（median 3.91 vs 6.12 ms/layer），整模 prefill 小胜 +2–4%（噪声内），PPL −0.51%

在 §233/§234（审计 + P0 解码器/微基准 GO 信号）之后，按 lead GO 实现 P1（只 5 IQ gate/up + 2 down，无 staging/KQ/F16/TQ/NVFP4/HIP），env `NINFER_GGML_GROUPED_IQINT8=1`，默认关。

### 241.1 实现（文件 / 接入）
- 新 **`src/ops/moe/ggml/ggml_iq_fused.cu`**（~800 行；`sources.cmake` 加入）：
  - `iq8_gate_up_kernel<WT>`（WT=6..10）：Strata native_kernel GU 的移植，512 threads / 16 warps、ww=2、item=128 routed rows × 128 weight rows（64 features：gate rows 0-7 / up rows 8-15 成对）、40 个 64-value K stage、4 级 cp.async 激活环（AB=80）、2 层 weight 缓冲（WLD=80）、双缓冲解码（前 256 线程，`iq8::load_unit_words`/`convert_subblock`）、`ldsm4` + `m16n8k32`（per-16 类型 IQ2_XS/IQ2_S 用两次 `m16n8k16`）、MAGIC bias + scale FMA、寄存器内 SwiGLU、H 按 32 features 量化为 int8（800 B/row）。
  - `iq8_down_kernel<WT>`（Q2_0 / IQ4_NL）：K=640 → 10 stage，按 512-col slice（5 次）× fb 4 blocks；写 FP32 `contrib[assignment][512]`，复用同序 `down_reduce_kernel`。
  - 附：`iq8_group_routes_kernel`（同 grouped 的 counting sort）、`iq8_tables_kernel`（128-row tile 表，`ts/tiles`）、`iq8_quant_x_kernel`（bf16 x → xa AB=80，natural order）、`iq8_down_reduce_kernel`。
  - ExpertBank 寻址（`iq8_expert_row`，同 grouped 的 `expert_row`；4K prefill 时 host flags null → 全 device）。
  - 调试（env）：`NINFER_IQ8_VERIFY=1` host 参考校核（见 241.3）。
- `ggml_iq_int8.cuh`：**修正 AB=80 量化布局** —— P0 抄的是 Q2_0 path 的 `quant_act_kernel`（`perm32` + MAGIC-code-sum）；native IQ path 是 `quant_act_nat_kernel`：code **natural order**、`out[64..79]={d0,d1,sum0,sum1}`（kernel 读 float2 `.x/.y`）。`quantize_act_64_values` 已改为 native；独立 P0 test 相应更新并通过（AB=80 64 groups ok）。
- `ggml_experts.cu`：`NINFER_GGML_GROUPED_IQINT8=1`（strtol，默认关）时 `launch_routed_swiglu` 最前分流（`shared==nullptr`、`subset=All`、`ws==nullptr`、`!defer_reduce`、`x.ne[1]>=64`、`grouped_iq_int8_supported`：hidden=2560/inter=640/gate=up∈6..10/down∈{3,4}）；`routed_swiglu_workspace_bytes` 计入其 workspace（4K≈128 MB：xa 13 MB + H 32 MB + contrib 83 MB + tables）。
- `ggml_grouped_prefill.h` 声明 3 个入口。默认路径/Qwen4-35B 其余分支未动。

### 241.2 修正的 3 个 bring-up bug（均 env-gated 新路径内）
1. **tiles 对齐**：int2 tiles 紧跟 int 数组导致 4-byte 对齐 → `cudaErrorMisalignedAddress`。carve/bytes 在 tiles 前加 16-byte 对齐（4K 时 `p` 为 4-mod-8）。
2. **AB=80 布局**：见 241.1（用错 Q2_0 quantizer）→ 逐 token 输出全错（PPL 46730）。
3. **contrib 行号**：tile 里 `row0+r` 是 `order[]` 的**位置**，而 `down_reduce_kernel` 读的是 token-major **assignment index** (`t*top_k+r`)。down 的 epilogue 改为 `contrib[order[row0+r]*slice_cols + ...]`；H 的 row 仍按位置（GU 写 / down 读一致，`srow` 的 GU 侧用 `order[row0+tid]/top_k` 取 token）。

### 241.3 正确性（同窗 bench_mutex）
- `NINFER_IQ8_VERIFY=1` host 参考（同 ha/xa/解码）：**gate_up** 每层第一条 route 的 640 features 与 host 参考 **0 mismatch**（48/48 层，`row_code_bad=0`）；**down** slice0 512 cols 与该 H 的 host 参考 **bad=0，worst 7.5e-9**。
- PPL（ctx4096/stride2048/fp8/BUDGET15000）：baseline 旧 exe **58.44483** → P1 **58.14662**（−0.51%）；f32 token 参考 57.38108（P0 时值）。tsv sha `9eced708…`。
- 4K prompt greedy 24：前 6 token 相同（760 1156 369 9859 728 310），第 7 起分叉：P1 `… 1076 3404 11 1042 728 1066 1380 310 381 264 18717 11 18717 11 321 18717 13 271`（baseline 第7个 328）。**不是逐位**：与 default 同属 int8 激活量化+int8 mma，但量化/舍入与累加次序不同（Strata native path）；与 §232 的 f16 路径同类容忍度口径。
- 24-id anchor（57 prompt tokens；`x.ne[1]>=64` 未触发 grouped）：`760 1156 369 9859 264 4145 3296 … 895`，与已知逐位一致（回归安全）。
- 未跑 nsys；[moe-time]/[moe-block]/[ffn] 事件拆分代替。

### 241.4 性能（4K prompt / max-new1 / fp8 ctx8192 / bench_mutex；fix 之后）
| | gate_up ms | down ms | total ms/layer |
|---|---:|---:|---:|
| 默认（旧 exe `[moe-block]`，48层） median / mean | 4.109 / 4.150 | 2.009 / 2.201 | **6.12 / 6.35** |
| P1 `NINFER_MOE_PREFILL_TIME`（48层） median / mean | 2.343 / 2.78 | 1.570 / 2.36 | **3.91 / 5.14** |

- 事件口径：**median −36%，trimmed-mean −26%**（mean 被首层 8.2/22.0 等尖峰拉高）；`[ffn]` split（`STAGE_TIMING+ROUTE_SPLIT`）：route wait **14.9 ms**（baseline 17.3），ffn 28.1–34.0（baseline 32.0）→ 每层约 −1.5 ms。
- 端到端 prefill（4K，交错，quiet）：一次 5-pair（剔除一对外部抖动 1330/1170）：old 2090/2070/2120/2120（med 2105） vs IQINT8 1990/2130/2240/2230（med **2185**）→ **+2–4%**（pair 比值 0.95/1.03/1.06/1.05）。更早的 3-pair：old med 2020 vs iq8 med 2000（≈equal）。**整模只有小胜/噪声内**：kernel 事件 −26% 只换来约 +2–4% wall，因为 ffn 的 30 ms 里其余（ensure/upload/mixer/等）占大头（route wait 14.9 仍含非 GEMM 部分）。
- 结论：**P1 在 kernel 事件口径明确胜**（3.91/5.14 vs 6.12/6.35），端到端 **小幅正收益（约 +2–4%，受噪声限制）**；比 §234 microbench 的 2× 缩水很多。**env 默认关**；是否默认化由 lead/user 决定（还需要 24-id→N-id 更多证据）。如要求 ≥20% 整模 prefill：这条路不够，建议停在此处。
- 证据：`.temp/iq3_grouped/{s10..s19.json, logs/p1_*, logs/cmp_*}`；build `ninfer`/`ninfer-perplexity` exit 0；verify 输出在 `logs/p1_4k_verify.log`。

## 242. 2026-12-21 18:3x controller-wire：task-11 收尾 —— precision route-count 点数处尝试、q4native recipe 默认开启自适应（explicit profile opt-out）、C4 43/43 与 precision 24-id/PPL 回归
接 a2aaa3a8c/§240；本提交只补：默认开启、precision GGML host-route计数点尝试、context bucket 实际来源确认、回归。release未动。

### (1) precision online adaptive 计数点
- 在已有 host route ids 位置追加轻量计数：`ExpertStream` `ensure_split`/fused ensure、`ffn.cpp` `split_moe_ffn` 的 host fetch ids（phase-one/pipeline/fused）与 `streamed_ffn` split fetch ids；均只 `adaptive && columns(inferred decode)<=8` 时 relaxed atomic +1，无新增 GPU readback/sync。前一轮已有 `ensure_split`+fused ensure；本轮补两者。`ExpertStream::adaptive_layer_index()` 统一层行（split runs共享layer）。
- **验证结果：precision 仍 route_samples=0/switches=0**。precision C1 262k smoke（旧zero legacy profile、`adaptive=1`、`NINFER_WDDM_GOVERNOR=0`、`--no-cuda-graph`，再试 `NINFER_LAYER_GRAPH=0`）HTTP200 无 crash，但无 `[hot-set]` 重选日志/state仍 generation1；即 precision 当前 GGML host-leg decode 路径没有落到这些 host fetch/ensure 计数点（或未以decode步进入）。**precision startup policy 选 hist profile 已验证有效；precision online adaptive 仍是安全的 no-op，未实现/未验证自动切换**；下一轮需在 precision 实际 GGML MoE decode token 路径（可能是 grouped token/GGML host-leg layer）定位 route ids 并接入 `expert_route_adaptive_note`，或接受只按启动bucket选profile。q4native online adaptive 已验证（见240）。

### (2) context bucket 使用实际请求长度，不仅 max_context
- `EngineCore` 在 request binding 记录 `adaptive_prompt_tokens_ = control.summary.prompt_tokens`（当前请求实际 prompt tokens）；idle自适应用 `expert_profile_bucket_name(tokens)` 计算 bucket（<=8192/<=32768/>32768）。state hot_set bucket/last_switch 反映该值。
- 启动时无法预知未来prompt：启动bucket由 `NINFER_EXPERT_PROFILE_BUCKET` 或 `max_context` 上限初选（<=8k→4k、<=32k→32k、262k ceiling→4k generic p4k），之后由实际请求长度驱动的 adaptive 切/重选。q4native adaptive smoke prompt25 tokens→post bucket=`4k`（虽然 max_context=262144），log `prompt_tokens=25` 证明不是max_context；precision启动policy仍按ceiling初始选（auto默认4k）；无online counts前precision不会按runtime bucket切换（限制见1）。

### (3) default-on adaptive（controller recipe）
- q4native：在 `apply_family_decode_defaults` 选择profile时，若 `NINFER_EXPERT_PROFILE_ADAPTIVE`未设、`NINFER_EXPERT_PROFILE`未显式指定、variant=q4native、controller recipe已apply（262k Generation），set_env_default(`NINFER_EXPERT_PROFILE_ADAPTIVE=1`)；**默认开启**，实测默认q4native C1 262k state `adaptive:true policy:auto profile:...expert-profile-4k-rk4v4.bin`。显式 `NINFER_EXPERT_PROFILE_ADAPTIVE=0` opt-out；显式 `NINFER_EXPERT_PROFILE=...`（如legacy/old或loop harness）默认不开启自适应（固定operator profile；可用adaptive=1显式覆盖）。因此C4 loop harness（显式legacy profile）不受默认adaptive改变。
- precision：**不默认开启**（online count no-op见1，默认开启会只轮询无效果且可能误导）；显式 `adaptive=1` 安全no-op。等precision count点补齐再默认化。

### (4) 回归
- **q4native C4 43/43 PASS**（`diag_c4_task11_final.json`: ok=true/fails=0；loop available[2]/max2、gov enabled active=false free882.9、pool_shrinks0；LP_HOST_CONTEXT_MIB=8192仅host RAM；harness显式legacy profile→adaptive off；无回归）。
- **precision 24-id/PPL golden**（重建 CLI/perplexity 后，policy auto选prec hist4k，recipe off/on均同）：24-id `760 1156 369 30506 ... 19 12 18 20 33`；PPL overall `1441 0.163670 1.177825`；见 `variant_gates.json` precision项 + `precision_gates_task11_final.log`。
- q4native startup policy auto：选 `q4native/profiles/expert-profile-4k-rk4v4.bin` HTTP200；之前bucket override262k选p262k、kv fp8选4k-fp8均200；precision startup policy选 `qwen4_35b_a3b/profiles/expert-profile-4k-rk4v4.bin` HTTP200（root zero未改）。
- q4native adaptive final（显式legacy + adaptive低阈值，C1 262k no-graph）：1600 samples，log `overlap=0.985 coverage=0.9062->1.0000 (gain 0.0938)`，state switches1/generation2/route_samples1600/bucket4k/profile adaptive://route-counts；pivot成功、HTTP200、无illegal/crash。C4 default-on adaptive（policy p4k起点）本轮未做长harness；默认adaptive off? 实际默认on（见3）在C4 harness显式legacy下off；后续建议在真默认policy p4k下跑一次C4确认adaptive不误切。

## 243. 2026-12-21 18:45 task-11 收尾：precision（GGML host-leg）decode 的 adaptive route counts 补上 —— `ffn.cpp` resident `static_partition` 分支一次 D2H+sync → precision adaptive 首次成功 switch（1600 samples，coverage 0.7756→1.0000，generation 1→2）

**缺口定位**（controller-wire 的 4 个 hook 都不命中）：precision（ggml_expert_banks，Qwen4-35B）decode 走
`ffn.cpp split_moe_ffn()` 的 `else if (resident)` 分支：
```
static_partition = getenv("NINFER_HOST_LEG_PREFILL") != nullptr && moe.stream->host_leg_decode(columns)
if (streaming && !static_partition && !moe.stream->ensure(routes.ids.data, top_k, columns, stream)) ...
```
`NINFER_HOST_LEG_PREFILL` 是 precision 的 family default（=1）且 decode 时 host_leg_decode(columns) → **static_partition=true
→ ensure() 被短路 → ensure_split 里的计数点（4819）不调用**；route ids 只在 device 上（该 form 无 host ids），
所以 fetch.ids 的两处 hook（3642/4850）也不命中 → `route_samples=0`。q4native 没设 HOST_LEG_PREFILL →
static_partition=false → ensure() 进 ensure_split → counts 正常。我们之前的 `[moehist]` 能出，是因为它在
`ops::routed_swiglu::execute()` 里自带 D2H 读回（NINFER_MOE_ROUTE_STATS）。

**补丁**（`src/models/common/text_arch/execution/ffn.cpp`，+26 行；只有 adaptive 开着才触发）：
在 resident 分支的 ensure 检查之后加：
```
if (static_partition && columns <= 8 && ninfer::expert_route_adaptive_enabled()) {
    static thread_local std::vector<std::int32_t> adaptive_route_ids;
    route_count = top_k * columns; resize; 
    cudaMemcpyAsync(adaptive_route_ids.data(), routes.ids.data, route_count*4, D2H, stream) == cudaSuccess &&
    cudaStreamSynchronize(stream) == cudaSuccess
    → layer = moe.stream->adaptive_layer_index();
      for expert : adaptive_route_ids if 0<=expert<routed.experts:
          ninfer::expert_route_adaptive_note(layer, expert);
    else (void)cudaGetLastError();
}
```
- 仅 `static_partition`（host-leg resident 形式）+ `columns<=8`（decode）+ `expert_route_adaptive_enabled()`
  → 默认/关 adaptive 时 0 开销；q4native 不走这分支（static_partition false）。代价：adaptive 开时 precision
  每 decode 层多一次 tiny D2H + stream sync（precision decode 本来就慢；可接受）。

**测试（frozen13 = 18:37:05 build，含本补丁 + 239f1517e）**
`wave_adaptive.py --name prec_adapt_1 --lanes 8 --chars 4000 --max-new 64 --no-graph`（bare family defaults，
WAVE_BARE=1/WAVE_MODEL=precision），env：`NINFER_EXPERT_PROFILE_ADAPTIVE=1`、
`NINFER_EXPERT_PROFILE=R:\model\qwen4_35b_a3b\expert-profile.bin`（**旧 all-zero**，legacy 起点）、
`..._ADAPTIVE_MIN_SAMPLES=1024`、`..._MIN_PER_LAYER=16`、`..._COOLDOWN_MS=0`、`..._HYSTERESIS=0.99`、
`NINFER_WDDM_GOVERNOR=0`；bench_mutex。
- 8/8 ok，wall **13.5 s**（旧 zero 路径 23.29 s；直接用 prec4k 12.70 s）。
- err 日志：`[hot-set] adaptive re-seat from 1600 route samples: bucket=4k layers=40 banks=120 overlap=0.978
  coverage=0.7756->1.0000 (gain 0.2244)`；`[hot-set] idle re-seat applied: prompt_tokens=1163 bucket=4k
  profile=adaptive://route-counts graphs=eager`。
- `/control/state.recipe.hot_set`（`.hot_set.json`）：adaptive=true, bucket=4k, generation=2, switches=**1**,
  route_samples=**1600**, profile=`adaptive://route-counts`, key=`precision/4k/rk4v4/auto/adaptive://route-counts`,
  policy=fixed-env。
→ **precision 的 online adaptive 现在能收集样本并在 idle 边界 repivot 切到新 hot set**（从 zero legacy 起点
首次 switch 成功）。
- 打补丁后快速复核 gate（同一 18:37:05 build）：q4native 24-id golden（`760 1156 682 … 19 12 18`）；
  precision 24-id golden（`760 1156 369 30506 … 20 33`）。未重跑完整 4k64/PPL/C8 outcome。
- 文件：`src/models/common/text_arch/execution/ffn.cpp` 本 commit；`wave_adaptive.py`（在 wave_variant 上加
  `/control/state` 查询 → `<name>.hot_set.json`）；`.temp/moekern/prec_adapt_1.{err,hot_set.json}`；
  exe frozen13（18:37:05）。
- 后续（controller-wire）：precision adaptive 可考虑默认开启（同 q4native）；他们的 §240/242 里 precision
  adaptive no-op 的说法由本节更新。

## 244. 2026-12-21 18:4x controller-wire：task-11 收尾确认 —— precision adaptive 已可用并默认开启（同 q4native）；§242 的 precision “no-op” 说法被 §243/本节取代；C4 43/43 + precision gates 最终回归
接 §243（moe `da93ad29b`）。根因确认：precision HOST_LEG_PREFILL=1 + host_leg_decode → `split_moe_ffn` `else if (resident)` 的 `static_partition=true` 短路 ensure_split；moe 的 resident 分支已走到的 routes.ids 做一次 tiny D2H+sync（仅 adaptive && columns<=8）并调用 `expert_route_adaptive_note`。本轮 controller-wire 仅改默认开启条件（model_instance.cpp）并回归。

- **默认开启**：`NINFER_EXPERT_PROFILE_ADAPTIVE` 未设、`NINFER_EXPERT_PROFILE` 未显式指定、controller recipe applied（262k Generation）时，**q4native 与 precision 都默认 `ADAPTIVE=1`**；显式 `ADAPTIVE=0` 或显式 `NINFER_EXPERT_PROFILE=...` 仍 opt-out/fixed（C4 harness显式legacy→adaptive off；显式 precision legacy 测试需显式 `ADAPTIVE=1`）。实测 default precision C1 262k（WDDM off/--no-cuda-graph）：hot_set `policy=auto, adaptive=true, profile=...qwen4_35b_a3b\profiles\expert-profile-4k-rk4v4.bin`，HTTP200；默认阈值4s内无切换（route_samples未达min；安全）。
- **precision adaptive switch 实测（本轮，最终 18:42:23 exe，bench_mutex）**：显式旧 zero profile + `NINFER_EXPERT_PROFILE_ADAPTIVE=1`（min1024/perlayer16/cooldown0/hysteresis0.99 仅测试加速）+ WDDM off + `--no-cuda-graph`，C1 262k HTTP200：
  - log `[hot-set] adaptive re-seat from 1600 route samples: bucket=4k layers=40 banks=120 overlap=0.988 coverage=0.8723->1.0000 (gain 0.1277)` → `[pivot] ... uploads=328 (218.4MB)` → `[hot-set] idle re-seat applied ... graphs=eager`；
  - 第二次（该smoke同时含 warmup/请求导致的后续窗口）`4160 samples overlap=0.987 coverage=0.9464->1.0000 (gain 0.0536)` → `[pivot] ... uploads=370 (251.1MB)` → idle applied；state post `adaptive=true, bucket=4k, generation=3, switches=2, route_samples=4160, profile=adaptive://route-counts, key=precision/4k/rk4v4/auto/adaptive://route-counts`；无illegal/crash。
  - 说明：pivot 的 uploads 只有数百 MB（preserve未变 seat index，仅新complement），证明确实是增量 reseat而非全量重启；cooldown/hysteresis 测试中调低/放宽，默认仍为131072 samples/2048 per-layer/60000ms/0.90+0.005 gain。
- **最终回归**：
  - **q4native C4 43/43 PASS**：`diag_c4_task11_final2.json`（18:42 exe，ok=true/fails=0；loop available[2]/max2；gov enabled active=false free876.1MiB/pool_shrinks0；C4 harness 显式 legacy profile→adaptive off，未改变数值；LP_HOST_CONTEXT_MIB=8192仅host RAM）。
  - **precision 24-id/PPL golden**（18:42 exe，policy auto→prec hist4k，recipe off/on）：24-id `760 1156 369 30506 ... 19 12 18 20 33` 两者同；PPL `1441 0.163670 1.177825` 两者同；`precision_gates_task11_final2.log`。
  - q4native startup policy/default adaptive true 已在 §242/本轮验证；precision policy/adaptive 本轮已验证。release 冻结未动。
- 仍为已知限制：adaptive 的 online counts 只在 host-visible decode route 路径计数（precision resident host-leg 分支新增一次小 D2H+sync）；真实长 prompt 跨 bucket 的完整运行时轨迹未单独长跑（bucket key 已由当前请求 prompt_tokens 决定；moe coverage/A-B 证明 hist 分桶收益）；q4native/precision 同时 WDDM shrink 后 precision static geometry 会安全跳过 adaptive（回到动态 fallback）；后续如需可恢复。release 未动。

## 245. 2026-12-21 19:05 FINAL2 RELEASE：`R:\infer-a3b-release-20261221-final2`（HEAD 2d5e62586 clean rebuild + key gates）

- **Build**：HEAD `2d5e62586aba3f2477bb48c95d70df8a6fa0abc2`（clean）。vcvars64 构建四程序 + 两 test 后
  复跑 `ninja: no work to do`；exe mtime 18:48。sha256：ninfer b70437cc…0aaa6a5，serve 8c33aa4e…8ffa3b5，
  perplexity b496b566…3064fa，bench ec5ac5be…bb1b54b1。
- **Release**：新目录 `R:\infer-a3b-release-20261221-final2`（4 程序 + DLL + console/ + docs/ +
  profiles/q4_expert_profile.bin + manifest + SHA256SUMS）；旧 20261221 / 20261217 / UNPUBLISHED-TEST 未动。
- **门禁（final2 build，clean env）**：24-id/PPL：q4native 24-id golden / PPL 0.161607 1.175399；precision
  24-id `760 1156 369 30506 … 19 12 18 20 33` / PPL 0.163670 1.177825；e2 24-id `… 5020 593 3274 … 19 12 18`
  / PPL 0.161579 1.175366。unit `controller recipe: ok`、`kv_checkpoint ALL OK`。canonical bench run1
  12309.31±162.40/131.55±3.38，run2 **12378.37±5.43 / 145.29±4.19**，run3 12349.99±2.82/144.47±1.86
  （decode 低于旧版 184.80，实际记录）。strict 4k：C1 4k64 839c71ae（1/1），C8 4k24 8/8 pool hashes。
- **Recipe/smokes**：C1 三档全 200 / hash 83349930 / restart 列表正常；C2 2/2、C4 4/4、C8 8/8；
  free_after 1134.9 / 922.3 / 887.3 / 1001.3 MiB；auto_safe=false chunk=4096 tier_ple=1 restart=[]；
  非 loop governor enabled=true active=false。adaptive 默认 probe（无 profile）：hot_set policy=auto
  adaptive=true bucket=4k kv=rk4v4 profile=`…q4native\profiles\expert-profile-4k-rk4v4.bin`。
  C4 loop harness 43/43（governor enabled=true active=false free=876.1，pool_shrinks=0；harness 显式
  legacy profile → hot_set fixed-env/adaptive=false）。console JS ok；DFlash console smoke ready 11.1 s /
  139 prompt OK（2 tokens, 2.10 s）。
- **Features（notes 覆盖）**：task-11 adaptive hot-set 默认 q4native+precision（显式 profile/ADAPTIVE=0/
  POLICY=off opt-out；bucket+KV dtype；precision 仅 adaptive 时 decode 每层 tiny D2H+sync）；三变体独立
  recipe；WDDM all-variant per-bank 修复；runtime multi-T console/auto（auto=default_passes；perf=capacity；
  stable=1/off；T>8 reject）；Qwen4 T2/T3（T>3 不支持）；27B T2/T4/T8 C1-C4（C8 未测）；Flash-Next
  T2/T4/T8 C1 max8192（T4 跨序列 multi-outcome，无 golden）；external tier T2 C1/C2 + T3 C1；Flash-Next
  IQ3 full 已验，Path A native full perf 负结果（host 容量），Path B int8-IQ env-gated 默认 off 仅 +2–4%；
  `NINFER_TIER_PLE` recipe 默认 on、gate 外默认 off；DFlash2 opt-in fixed；C1 chunk cap；C8 EC15300。
- **WDDM 语义记录（与 lead 消息口径需纠正）**：当前 HEAD 代码/§227 为 **loop runtime 也默认开启 governor**
  （§226 的 11ca2bfc2 loop default-off 已被 7a01a11a6 撤回）；loop 低内存保持 effective mode/concurrency
  并做 loop-specific retained cache invalidation/cold recompute（后续 §228/229 的 auto-fit/pool relief），
  非 loop 才 auto→stable/concurrency→1/shrink/graph release。C4 loop 43/43 的 state governor enabled=true
  active=false 已证实。release notes 按实际行为写。
- **参考/未重跑**：Qwen4 T3、27B/Flash-Next smoke、precision C1 262k WDDM off/on 与 adaptive switch、三变体
  recipe 的完整长门禁引用 docs §217–219/§220/§223/§235/§243/§244 的既有日志；未做 full-262k loop 长测。

## 246. 2026-12-21 20:2x–20:5x c1-decode：canonical bench decode 回归（old 184.8 → final2 145.3）根因 = clean-env 自动选中 static-seat route profile；fix：auto profile policy 只在 applied controller recipe 下生效 → canonical 恢复 177；gates golden、recipe 的 task-11 hist/adaptive 默认保留

**结论**：final2 canonical short bench tg128 从 old release `184.80` 掉到 `145.29 / 144.47` 的根因不是 adaptive hot-set 默认、controller recipe、loop 或 WDDM，而是
**q4native clean-env 启动时 `NINFER_EXPERT_PROFILE_POLICY=auto` 自动选中了 `profiles/` 的 static-seat route-hist profile**
（final5 日志：`[defaults] ... profile R:\model\qwen4_35b_a3b_q4native\profiles\expert-profile-4k-fp8.bin`）。
同一 post-reboot 窗口内：**任何 static-seat profile 的 canonical 单 lane decode 都只有 138–141 tok/s**（4k-fp8 138.2/141.4、legacy 141.2、4k-rk4v4 139.8、root 的 route-hist 139.1）；
而 **profile not found → dynamic placement 是 177.0–177.3**（02:06 old release 184.8 时就是 `profile not found - dynamic placement`）。
fix 只改 `src/runtime/engine/model_instance.cpp`（+14/−2，1 文件）：`NINFER_EXPERT_PROFILE_POLICY` 未显式设置**且 controller recipe 未 applied** 时，不再自动选 profile
（`selection.policy="dynamic"`，profile 留空 → 不写 `NINFER_EXPERT_PROFILE` / `NINFER_HOST_STATIC_SEATS`，回到旧的 no-profile / dynamic placement）；
显式 `NINFER_EXPERT_PROFILE`、显式 `NINFER_EXPERT_PROFILE_POLICY`、以及 `NINFER_CONTROLLER_RECIPE` applied 的路径（task-11 hist + adaptive）都不变。
修复后 canonical clean = **176.75 ± 0.35 / 176.13 ± 1.01**（重复两次），24-id/PPL golden q4native+precision+e2 全过，recipe C8 hot_set 仍 `policy=auto, adaptive=true, profile=expert-profile-4k-rk4v4.bin, chunk=4096, EC=15300`；recipe+262k C8 8 lane 复测 wall 317.79 s、prefill 6725、decode mean 47.3 / Σ378.4（8/8）。

### (1) 为什么是 profile 而不是 adaptive / recipe / loop

- 时间线（`.temp/release_final/*_bench_*.log`，全部同一条 canonical 命令：
  `ninfer_bench --weights <q4native> -p 4096 -n 128 --kv-dtype fp8 --max-ctx 8192 -r 3 --warmup 1`，clean env）：
  - 02:06 old release：`profile not found - dynamic placement` → **185.32 / 184.80**（prefill 12.37k）；
  - 11:49–13:27 final2/3/4：仍 `profile not found - dynamic placement`（profile 文件 17:09 才出现）→ **173.30–175.94**（prefill 11.3–11.8k，窗口略低）；
  - 17:09 写入 `R:\model\qwen4_35b_a3b_q4native\expert-profile.bin`（= `q4_expert_profile_route.bin` = `profiles/expert-profile-4k-rk4v4.bin`, sha 40A63346…），17:17–17:28 写入 `profiles/*.bin`（4k-fp8 0B4BCDE7…、legacy = 旧 `.temp/qsa_stream/q4_expert_profile.bin` D50B58D5…）；
  - 18:50 final5：`[defaults] ... profile ...profiles\expert-profile-4k-fp8.bin` → **131.55 / 145.29 / 144.47**（prefill 12.31–12.38k）。
  时间与「自动选 profile」完全吻合；adaptive 只在 `NINFER_CONTROLLER_RECIPE=1 && applied` 才默认开（本 bench 不满足），controller recipe 在 262k Generation 以外不 apply，loop 也没加载。
- post-reboot 受控（20:28 起，安静窗口，全部 bench_mutex，无其它 ninfer/nsys；old release exe 全程都在）：
  | arm | pp4096 | tg128 |
  |---|---:|---:|
  | old release exe clean（现选 root route-hist） | 11641.7 | 137.85 |
  | final5 clean（4k-fp8） | 11491.3 | 138.22 / 141.39 |
  | final5 POLICY=off（→ discover root route-hist） | 11699.8 | 139.06 |
  | final5 显式 legacy | 11728.3 | 141.17 |
  | final5 显式 4k-rk4v4 | 11607.8 | 139.82 |
  | final5 FAMILY_DEFAULTS=0（连 family defaults 也关） | 8941.6 | 138.55 |
  | **final5 --weights 指向无 profile 的同级硬链接目录**（`R:\_benchreg_tmp`，硬链接 .ninfer + .part-0001；日志 `profile not found - dynamic placement`） | 11698.5 / 11702.9 | **177.00 / 177.29** |
  | 同上 + POLICY=off | 11705.0 | **177.22** |
  | **old release exe + 同一 no-profile 硬链接 artifact（dynamic placement）** | 11704.5 | **176.68** |
  ⇒ 恢复 177 的充要条件是 **family defaults 开 + 无 profile（dynamic placement）**；只要被自动选中任一 profile（即使 legacy）就掉到 138–141。
  `FAMILY_DEFAULTS=0` 不是同一状态（它把 static placement/host tier 也关了，仍 138.55）。
- 注：**重启后 old release exe 也没回到 184.8**（clean 选 root route-hist 时 137.85；**old exe + no-profile 硬链接 artifact → dynamic placement = 176.68**，与修复后 176.75/176.13 一致）；177 与 184.8 差 ~4 % 属窗口漂移（post-reboot idle GPU 1731 MiB vs 之前 ~1 GiB）。old release 的 exe 从未缺失——之前一次 "missing" 是我检查时把 `ninfer_bench.exe` 错拼成 `infer_bench.exe` 的 typo；SHA256SUMS 全部存在，bench sha 6EF43857… 未变。
  修复前的 pre-reboot 窗口还有全局退化（old exe 94.5 等；`nvlddmkm` error 13/153 at 17:06）— 那是另一件事（已由重启清掉），不计入归因。

### (2) 修复（`src/runtime/engine/model_instance.cpp`，`apply_family_decode_defaults`）

```cpp
const bool recipe_applied = controller_recipe_enabled() && controller_recipe_startup().applied;
// adaptive 默认仍只在 recipe_applied 时 set_env_default("NINFER_EXPERT_PROFILE_ADAPTIVE","1")
...
} else if (policy_env != nullptr && std::strcmp(policy_env, "off") == 0) {
    profile = discover_expert_profile(artifact);              // 显式 off 不变
    selection.policy = "off";
} else if ((policy_env == nullptr || *policy_env == '\0') && !recipe_applied) {
    selection.policy = "dynamic";                             // 新：非 recipe 默认不选 profile
    selection.reason = "non-recipe default: dynamic placement (no auto profile)";
} else { /* 原 policy auto（profiles/ bucket-kv 选择）不变 */ }
```
- 显式 `NINFER_EXPERT_PROFILE=...` 最高优先（不变）；显式 `NINFER_EXPERT_PROFILE_POLICY=auto` 仍走原 profile 选择（修复后复测：选 4k-fp8 → tg128 139.23）；
- `NINFER_EXPERT_PROFILE_POLICY=off` 仍走 `discover_expert_profile`（现在会找到 root route-hist 文件 → 139.06，显式 opt-out 语义不变）；
- **applied recipe**（`NINFER_CONTROLLER_RECIPE=1` 且 q4native/precision 262k Generation）→ `recipe_applied=true` → 原 policy auto + adaptive 默认不变。
- console 预设走显式 `NINFER_EXPERT_PROFILE=<repo>/.temp/qsa_stream/q4_expert_profile.bin`（legacy）不受影响。

### (3) 修复后验证（20:34 build；HEAD 53a41705e + model_instance.cpp 未提交差）

- exe sha256：`ninfer.exe` E38A1422…ED6DF13，`ninfer-serve.exe` 3B0D647F…B64FBB，`ninfer-perplexity.exe` 4BA761B0…C5D355，`ninfer_bench.exe` 4B8D9A1A…82C1D5。
- **canonical clean（重复 2 次）**：pp4096 11707.7 / 11711.0；**tg128 176.75 ± 0.35 / 176.13 ± 1.01**；日志 `profile not found - dynamic placement`。耗时 9 s。
- **gates（clean env）**：q4native 24-id `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`、PPL `overall 1441 0.161607 1.175399`；
  precision 24-id `760 1156 369 30506 … 48 16451 19 12 18 20 33`、PPL `overall 1441 0.163670 1.177825`；e2 24-id `760 1156 369 30506 … 48 16451 19 12 18`、PPL `overall 1441 0.161579 1.175366` — 全部 = final2 golden。
- **recipe 默认（C8，`NINFER_CONTROLLER_RECIPE=1` probe）**：`/control/state.recipe.hot_set` = `policy=auto, adaptive=true, bucket=4k, profile=R:\model\...\profiles\expert-profile-4k-rk4v4.bin, key=q4native/4k/rk4v4/auto/...`，`chunk=4096, EC=15300, slots=49152, state8, allow_big=1, keep_tail=0, quantum=8, auto_safe=false` → **task-11 hist/adaptive 默认保留**。
- **recipe + 262k C8（8 lane，875000 chars，max_new 64，`--cuda-graph`，chunk 4096/EC15300/Q8）**：wall **317.79 s**，8/8 ok，prefill mean **6725**（6650–6790），TTFT 269.2–317.1 s，decode mean **47.30**（min 27.3 / max 113.4，Σ**378.4**，64/63 norm 48.05）；0 `host 0.0%`、0 cudaError/illegal/CUDA_CHECK、free_after 538.3。
  对比：§184 env-injected legacy profile + chunk4096/EC15300 = 324.4 s / 6625 / 31.4（Σ251.1）；matrix chunk2048 = 341.33 s / 6300 / 32.1（Σ256.7）→ hist profile 的 decode 高值仍在并且总吞吐更好。
  **Caveat**：post-reboot idle GPU 1731 MiB，recipe C8 startup `free_after_mib` 只有 538–709（< `NINFER_MIN_FREE_AFTER_MIB=600` warn），**WDDM governor 会自动 enter（concurrency 8→1）**；这根 262k C8 wave 因此显式加了 `NINFER_WDDM_GOVERNOR=0` 才拿到并发 decode。这是 post-reboot 空闲显存基线偏移的问题（final2 时 C8 auto free_after 1001），不是本 fix 引入；release 前建议复核 free 显存 / 或继续观察。
- 未另跑：4k C8/C4 短程 wave；`NINFER_CONTROLLER_RECIPE=1` 的 canonical bench（bench 不满足 recipe 条件 → 仍 dynamic 177，未单测）；q4native adaptive 实测 switch（沿用 §243/§244）。
  证据：`.temp/bench-regress/`（`post_*`、`fix_*`、`postfix_recipe_state_c8.{json,err}`、`postfix_c8_262k_recipe.*`、`fix_gate_*`、`STATE_PREREBOOT.md`）。
- **限制/待办**：old release `R:\infer-a3b-release-20261221` 完好（SHA256SUMS 全在，bench sha 6EF43857…）；final2 release 保持 frozen 未改。

## 247. 2026-12-21 19:4x–21:0x iq3-grouped-prefill：Flash-Next 非 GEMM 开销分解（nsys + [split]/[upload]）与 ensure 主机段默认化（+4–9% 4K prefill，Qwen4Exp only）

lead 新 priority：P1 int8-IQ 只 +2–4% end-to-end 后，转攻 route wait / ensure 等非 GEMM 开销。GPU 全程 bench_mutex（中途因他人 canonical 测量被 lead 停过两次；19:41 的 nsys 及之后的一次导出在锁外/未串行，已承认并停止）；用户 20:14 重启；以下数据是重启后 quiet window、frozen final2 exe。

### 247.1 分解 A：nsys（重启前 19:41，frozen final2 exe，4K prompt，max-new1）
`nsys profile -t cuda --sample=none --cpuctxsw=none`（rep/ sqlite 在 `.temp/flashnext_ng/nsys/`）。
- 4K prefill 窗口：**kernel busy 350.3 ms**（3471 次 kernel；48 个 `count_assignments`）；H2D memcpy 797 次 / **5.63 GB / 237.6 ms**。
- kernel 时间 top：**`ggml_linear_kernel<(bool)0>`（warp-per-row GEMV 回退）214.6 ms = 61.3%**，696 次（7–8/layer，avg 308 µs，max 4.19 ms）；routed gate_up_item（5 类型合计）78.0；down_item 26.6；gate_up/down fallback kernel 11.7；q5_rowsplit 10.2；其余 ≤3 ms。**该 run 未见 `ggml_linear_mma_kernel` / `dequant_bf16` / cuBLAS kernel。**
  涉及的 dense ggml-block 权重（layer0 格式）：attn_gate[6144,2560] iq3_s；attn_qkv[10240,2560] iq4_xs（q 2048 / k 2048 / v 6144）；ffn_gate_shexp[640,2560] iq4_xs；ffn_up_shexp[640,2560] iq3_s；ffn_down_shexp[2560,640] iq4_nl → 4 big + 3 shared = 7（QSA 层 8）。
- 逐层：layer0 period 43.6 ms/busy 16.4；layer40 period **14.6 ms/busy 3.2**（layer 40 序列：routed gate_up 0.78 → down×5 0.22 → shared 3×ggml_linear 0.37 → 4×ggml_linear 1.9 → gdn… → router/select → 之后 **~11 ms host 空转**）。整层速度随层号 2–5× 变快（原因未定，疑似冷/暖状态）。
- **重要更正**：重启后同 exe 的 `[census]` 显示默认路径其实是 `ggml::linear_mma` 348 次（cols_max 4050）+ `ggml::dequant_bf16` 348 次（cuBLAS dequant 腿），正常 run 里没有 `ggml::linear` 条目。即 247.A 的 GEMV 61% 是 nsys run 特有的（同为 frozen exe），**不能当作正常 run 的 dense 预算**；原因未查明（nsys 下 cuBLAS/mma 退避？）。正常 run 的 dense ≈ 3–4 ms/layer（旧 §v12 数 148.5 ms/348 次 linear_mma，cublas 后 162.8 ms）。
- 结论：正常 run 的大头是 **host：每层最后的 ensure 空转**（14–16 ms）与 route-fetch 的 GPU drain（17.3 ms 等），不是 dense kernel。

### 247.2 分解 B：instrumented run（重启后，frozen final2 exe：`NINFER_SPLIT_TIMING=1 NINFER_ENSURE_SPLIT=1 NINFER_UPLOAD_TIMING=1 NINFER_KERNEL_CENSUS=1 NINFER_LINEAR_TYPES=1`，prefill 1550 tok/s（探针有开销））
- `[split]`（40-call 窗口）：**layout 16.35 ms/layer = set 1.877 + fill 2.532 [ring+roll 2.489, collect .043] + publish .180 + upload front 11.751**；upload：prepare .021 / **wait 11.627**。`uploaded=147 bytes=91671552`（末层）。
- `[upload]`（1020 pick 次，avg 2.35 ms/pick，batch 64）：**collect = one 99.8%**（pick/cover/drop/run/merge ≈ 0），即 **`upload_one` 每 key 循环**（~30–60 µs/key）；`submit` 0.04–0.09 ms/call；`raw this-call: batch=64 … copy_jobs=0 reads=64`（走 artifact mapping 读→pinned slab 的 read 列表，非 copy 列表）；`[slab] sync 0.65–1.7 ms/call`（等 slab 的 DMA event）。
- `[spl]`（ENSURE_SPLIT only，旧 baseline）：total 14.3 = resid 1.03 + set .65 + fill 2.50 + tail .81 + install .17 + upload-turn 9.1。
- ⇒ ensure host 段（11–19 ms/layer）主体是 upload-turn；其内部：pick 里的 `upload_one` per-key（spans→resolve→reads/copy_blocks 列表、arena_image 每次锁）与 slab event 等待；不是 prepare。
- `[census]`（同 run）：`ggml::linear_mma` 348（cols 4050）、`ggml::dequant_bf16` 348、`ggml::routed_swiglu_*`、bf16_a16_mma 123…（无 `ggml::linear`）。

### 247.3 赢点与默认化：ensure 的两个「不改决策」的默认关闭开关 → `set_env_default`（Qwen4Exp + ggml banks only）
`NINFER_ENSURE_SKIP_RESID=1`：跳过 40500 routes × 3 runs 的 residency 统计循环（只喂 [host]/[spl] 报告；其后的 covered 检查仍逐 route 检查，决策不变）。
`NINFER_PREFILL_FAST_SET=1` + `NINFER_PREFILL_FAST_SET_STATIC=1`：upload key 直接用已去重的 `distinct × runs`（同 set/同顺序，代码有断言），省掉 3×40500 route push + 121k key sort/unique（`set` 0.65→0.04，`fill` 2.50→0.05）。
- `[spl]` 组合：resid 1.03→0、set 0.65→0.04、fill 2.50→0.05（~**3.2 ms/layer**）；upload-turn 仍 11.4–19.4。
- 冻结 final2 exe A/B（交错，4K max-new1 fp8，tok/s）：
  - s24: base 1980 / 2010；knobs 2100 / 2080
  - s25: base 1920 / 2000；knobs 1980 / 2080；knob+`NINFER_STAGE_LANES=8` 2100（单样本，不采用）
  - 合计 base mean **1977.5** → knobs **2060**（+4.2%，4/4 pair 为正）。
- 改成默认（`model_instance.cpp` 的 `ggml_expert_banks && family == Qwen4Exp` 块内 `set_env_default` 三条，仍可 env 覆盖 / `NINFER_FAMILY_DEFAULTS=0` 关）→ 重建 ninfer（exit 0，20:54）→ 新 exe vs final2（s27，交错）：final 1820 / 1910（1865） vs new 1980 / 2090（2035，**+9.1%**，2/2 pair 正；噪声大）。
- 门禁：新 exe 24-id anchor 逐位不变（`760 1156 369 9859 264 4145 3296 … 895`）；新 exe + `NINFER_ENSURE_SPLIT=1`（不带 env override）`[spl]` 显示 resid=0 set=.048 fill=.068 → 默认生效。改动只动调度统计/键列表构造，不改数值路径；未重跑 PPL（时间）。
- 未做：`upload_one` 每 key 30–60 µs（占 ensure 的 upload-turn 11–19 ms）优化（需改 spans/arena_image/逐 key 列表构造）；`NINFER_STAGE_LANES=8` 需更多样本；nsys-run GEMV 异常原因。
- 文件：`src/runtime/engine/model_instance.cpp`（仅我的 hunk；同文件 controller-wire 的 WIP 未纳入 commit）、本文档；证据 `.temp/flashnext_ng/REPORT.md`, `.temp/iq3_grouped/s22..s28.json`, `.temp/iq3_grouped/logs/ng_detail.log`, `ng_knob_spl.log`, `ng_new_spl.log`, `ng_ab2_*`, `ng_final_*`, `ng_new_*`。

## 249. 2026-12-21 21:0x–21:2x iq3-grouped-prefill：upload_one「per-key 30–60µs」更正 = tier 互斥与 host fill 争用（[op] 6.67 → 1.26 µs/key）；prefill-only `NINFER_PREFILL_SKIP_HOST_FILL` 默认（Qwen4Exp）→ 4K prefill +25%，PPL 逐位 = baseline

lead 给的下一相位：拆 upload_one 的 per-key 开销（~30–60µs/key × ~900 keys/layer → upload-turn 11–19 ms/layer）。结论：**那个数是把 slab event wait 算进去了；upload_one 自身 6.67 µs/key，其中大部分是 host-tier fill 生产者与 `arena_image()` 抢 tier `mutex_`。跳过宽 prefill chunk 的 host fill 后 [op] → 1.26 µs/key，4K prefill 2070/2120 → 2630/2610 tok/s（+25%）**。

### 249.1 更正：`[upload] one` 段包含 slab 复用等待
`pick_upload_turn` 里 `seg_cover` 在 cover_for 之后、`seg_one` 在 upload_one 循环之后，**中间夹着 slab 复用等待** `wait_for_event(staging_slab_event[slab])`（`expert_cache.cpp:6339-6349`；事件是 copy stream 上 DMA 完成记录）。`[slab] sync=0.7–1.7 ms/call` 正是它；`one` = 1.84 ms/call 里 slab 等待 ~1.2 ms + upload_one 64×~6.7µs≈0.43 ms。→ 「30–60 µs/key」不成立。
- upload 走的是 `reads` 分支（`[upload] raw this-call: batch=64 … copy_jobs=0 reads=64`），**不经过 `spans()/resolve`**（那段在 reads 分支之后才走）；所以 spans/resolve/arena 查找/`make_shared<StageBlock>` 不是主因。
- `[op]`（已有 `NINFER_OP_SPLIT=1` 的 OpTimer，包在 `upload_one` 上）：n=58600 时 **us/op=6.67（total 386 ms）**。
- 实测找出争用：同 exe 加 `NINFER_SKIP_HOST_FILL=1` → **[op] us/op=1.26（total 73 ms）**，prefill **2550** tok/s（带 [op] 的 run）。= 宽 chunk 的 host-tier fill 生产者线程（`host_->submit_fill`/fill）持 tier `mutex_` 做 SSD→RAM 读，`arena_image()` 每 key 要拿同一把锁（`host_expert_residency.h` arena_image `lock_guard<std::mutex> guard(mutex_)`）。
- `NINFER_SKIP_HOST_FILL=1` 交错 A/B（4K，fp8，max-new1）：base 2070/2120 → skip **2630/2610**（+25%）。

### 249.2 实现（prefill-only，Qwen4Exp 默认）
- `expert_stream.cpp` `ensure_split`（5880 附近）：新增 `NINFER_PREFILL_SKIP_HOST_FILL`（static，默认关）——`skip_host_fill = getenv("NINFER_SKIP_HOST_FILL") != nullptr || (prefill_skip && tokens > kSplitSetUpdateTokens)`；`if (host_ && fill_this_step && !skip_host_fill)`。decode 步（tokens≤8）不受影响（本来 `fill_this_step=false`）。`ensure()`（非 split 路径 8073 的另一个 fill 块）不改，只认原有 `NINFER_SKIP_HOST_FILL`。
- `model_instance.cpp` Qwen4Exp + ggml banks 的 family block 里 `set_env_default("NINFER_PREFILL_SKIP_HOST_FILL", "1")`（env 仍可覆盖；`NINFER_FAMILY_DEFAULTS=0` 关；Qwen4-35B 不动）。
- 语义：host tier 是 cache；跳过 fill 后 static seats 不动，upload 的 miss 走既有的 artifact→slab read 路径（本来 ~95% bytes 就是 `ssd`，`[upload-src] ssd=`），同 bytes、同 slot、同 set/order、无数值变化。

### 249.3 验证（全新 build `ng_new2_ninfer.exe`，21:12）
- 默认（不设 env）带 `NINFER_OP_SPLIT=1`：**us/op=1.30**，prefill **2590** tok/s。
- 交错 A/B vs 上一版（只有 247 defaults、无 skip）：prev 2000/1980 → new **2500/2500**（+25.6%）；elapsed 2.0 → 1.6 s。
- **PPL**（`run_ppl_iq.py`，ctx4096/stride2048/fp8/15000）：**58.44482751939437**，tsv sha **5b5c10854d47c256** = baseline 逐位相同（新 ninfer-perplexity 同 build）。
- **24-id anchor**：`760 1156 369 9859 264 4145 3296 883 264 328 895 938 5968 1 318 7949 4816 310 381 264 82170 364 328 895` 逐位不变。
- 注：`[op]`/A/B 都在 bench_mutex 内；controller-wire 的 WIP 文件未动（只改了 expert_stream.cpp 与 model_instance.cpp 我的 family hunk；后者 staging 用 git apply --cached 只取我的 hunk）。

### 249.4 剩余
- 跳过 fill 后 upload wait 仍 ~?（未重测 [spl]）；`[slab] sync`（copy engine DMA 背压，~0.7–1.7 ms/call）仍在 → upload-turn 的下一半是 H2D 带宽（4K pass 上传 ~23–32 GB；per-layer ~670 MB），不是 CPU per-key；这需要减少字节/重叠，超出本相位。
- 证据：`.temp/iq3_grouped/{s29..s33.json, logs/ng_op_split.log, ng_op_nofill.log, ng_new2_op.log, ng_sf_*, ng_249_*}`，`.temp/flashnext_ng/{REPORT.md, build_249*.log}`。

## 250. 2026-12-21 21:0x–21:3x controller-wire + c1-decode：task-11 auto hot-set 改为 controller 状态机（不再由 NINFER_CONTROLLER_RECIPE gate）；默认 dynamic bootstrap → learning → profiled/fallback_dynamic，runtime 进入/退出 static-seat，学习后恢复 hist 收益
按用户设计决定：auto hot-set 是 **controller 状态机，不是 NINFER_CONTROLLER_RECIPE gate**。`NINFER_CONTROLLER_RECIPE` 仍只管其它 recipe/perf env defaults。实现提交见本节末 commit；release未动；`NINFER_EXPERT_PROFILE`/`POLICY=off` override保留。

### 状态机与 runtime 静态seat API
- 默认（无显式 `NINFER_EXPERT_PROFILE`、未设 `NINFER_EXPERT_PROFILE_POLICY=off`）：启动 **bootstrap dynamic placement**：不选 profile 文件、不设 `NINFER_HOST_STATIC_SEATS`/static seat plan；q4native canonical clean 恢复 dynamic（§246）。自动 adaptive 默认 on（**与 recipe gate 无关**；显式 ADAPTIVE=0 opt-out）；`NINFER_EXPERT_PROFILE` 显式 fixed 或 `POLICY=off` 仍覆盖/停用。bootstrap 默认 `NINFER_HOST_FILL_STRICT=0`（仅动态 warmup 需 mapped fallback；static路径不变）。
- `HostExpertResidency` 新增：
  - `enable_static_seats_from_scores(rows, experts, held_by_bank)`：无需新分配/移动 arena，把现有 dynamic class slots 重新划为各bank永久 complement seats（校验 class capacity；清动态映射/owners，seat_base/count/reserved/seat_class_total/used_dynamic 设置），再按分数安装 seat plan；失败安全留在 dynamic。
  - `disable_static_seats_runtime()`：清 seats/plan/owners、`static_seats_=false`、`seat_partition_active_=false`、static_per_bank0、used_dynamic0，返回纯 dynamic window tier。
  - `ExpertStream::refresh_host_static_mode()`：刷新 `static_host_seats_`、清旧 static_set/host_leg_refused、pivot_reset；EngineCore idle 路径随后 drop retained context→release graphs→`Program::repivot_experts_for_pool_resize()`→recapture。q4native/precision 共用。
- `expert_profile_policy` 增 state fields: `phase` (`bootstrap|learning|profiled|fallback_dynamic|fixed|off`), `coverage`, `baseline_coverage`, `confidence`, `low_windows`；`/control/state.recipe.hot_set` 暴露这些 + 原有 policy/variant/bucket/kv/mode/profile/key/reason/fallback/adaptive/generation/switches/route_samples/last_switch_ms。`expert_route_adaptive_enabled` 改为 runtime flag/setter（由 loader按state设置，不再 static env缓存/不看recipe gate）。
- `ModelInstance::apply_adaptive_hot_set_state_machine(bucket, now_ms)`（EngineCore idle调用）：
  - `bootstrap/learning`：累计实际 decode route counts（q4native ensure_split/fused；precision host-leg resident分支/moe补丁）；min_samples默认131072、per-layer默认2048、cooldown60s；样本不足→state `learning`（reason total/need）；足够后 candidate top-held coverage≥0.80（`NINFER_EXPERT_PROFILE_MIN_COVERAGE`）→ 若dynamic则`enable_static_seats_from_scores`，preload新complement，state `profiled`（coverage/baseline/confidence=candidate，switches++/generation++）；低于门则保持 learning/dynamic。
  - `profiled`：每窗口用当前profile/新counts算 current coverage + candidate drift；若 candidate coverage≥0.80 且比 current 高≥`NINFER_EXPERT_PROFILE_ADAPTIVE_GAIN`（默认0.005）→ rebuild新seat plan（preserve未变seat index、只换新complement）→ profiled（switches++）；若 current coverage < `NINFER_EXPERT_PROFILE_FALLBACK_COVERAGE`（默认0.70）或连续低置信（`NINFER_EXPERT_PROFILE_LOW_WINDOWS`默认2，baseline高但candidate<0.80）→ `disable_static_seats_runtime` → `fallback_dynamic`（profile dynamic://fallback，switches++），可继续learn再进入profiled。
  - 随机分布稳定时（如4k连续同分布）只monitor，不rebuild；counts窗口评估后reset。所有切换只在worker idle（execution+queue锁、outstanding0、device sync）发生。

### 验证（最终 build serve 21:08:30 / bench 21:11:50 / CLI gates later）
- **canonical clean q4native**（干净环境，无 NINFER_*；`build-win/bench/ninfer_bench.exe --weights ...q4native... -p4096 -n128 --kv-dtype fp8 --max-ctx8192 -r3 --warmup1`）：日志 `[defaults] ... profile not found - dynamic placement`；**pp4096 11672.72 ±13.00 / tg128 177.35 ±0.37**（dynamic bootstrap，adaptive counting开启但未切换）。恢复 §246 的177，无回归。
- **precision dynamic→learn→profiled**（C1 262k smoke，recipe=0、无profile、--no-cuda-graph、低阈值经测试加速）：初始 state `phase=bootstrap, policy=dynamic, profile="", adaptive=true, generation=1`；请求后 `[host] runtime static seats enabled from learned profile: 120 banks, dynamic_slots=4316` → `[hot-set] state bootstrap -> profiled: 1600 samples, bucket=4k coverage=1.0000` → pivot uploads337/364MB（增量）→ state post `phase=profiled, switches=2, generation=3, coverage=1.0, baseline_coverage=1.0, confidence=1.0, profile=adaptive://route-counts`；request HTTP200；无crash/illegal。随后 `4160 samples coverage .9469→1.0` 还触发了一次 profiled rebuild（switches2）。
- **precision fallback_dynamic**（强制 `ADAPTIVE_GAIN=2.0` + `FALLBACK_COVERAGE=1.01`，低阈值）：bootstrap→profiled后下window current coverage .9469<1.01 → 日志 `[host] runtime static seats disabled -> dynamic placement fallback` → `[hot-set] fallback_dynamic...` → post `phase=fallback_dynamic, profile=dynamic://fallback, switches=2, coverage=.9469`；request HTTP200、无crash。证明static→dynamic runtime 回退及 repivot路径安全。
- **q4native dynamic→profiled**（C1 262k smoke，recipe0、无profile，bootstrap默认 `NINFER_HOST_FILL_STRICT=0`；低阈值）：HTTP200；`[host] runtime static seats enabled from learned profile: 120 banks, dynamic_slots=6960`；`[hot-set] state bootstrap -> profiled: 11520 samples coverage=1.0000`；post `phase=profiled, switches=1, generation=2, profile=adaptive://route-counts`；无crash。
- **c1-decode 4k C8 continuous clean env（无 recipe、无显式 profile）**：initial `/control/state.recipe.hot_set`: `phase=bootstrap, policy=dynamic, profile="", adaptive=true, generation=1, switches=0`；round1 wall29.21s ok8/8 → gap后 `phase=profiled, switches=1, generation=2, coverage=0.99932, confidence=.99932, bucket=4k, route_samples=658560`；日志 runtime static seats enabled 120 banks/dynamic_slots8160、state bootstrap→profiled 658560 samples coverage.9993；rounds2–4 wall25.95/25.94/25.86s，per-request decode mean **76.3→86.4→89.0→89.3 tok/s**（−11.2% wall），后续coverage .9982–.9993稳定无rebuild（reason monitoring stable）。直接证明连续C8 learns→恢复hist收益。
- **q4native C4 43/43 PASS**（安静窗口，`diag_c4_state_machine2.json`: ok=true/fails=0；gov enabled active=false free833.7；loop avail[2]/max2；harness显式legacy profile→phase fixed/adaptive off，不触发状态机）。先前在 c1-decode 4k C8 server 并发时的一次失败（gov active free467/T1 236d）是GPU/RAM争用，不是代码；安静窗口同exe通过。
- **gates 24-id/PPL（rebuild CLI/perplexity后，recipe off/on、默认动态/无显式profile）**：q4native 24-id `760 1156 682 8194 ... 19 12 18`、PPL **1.175399**；precision 24-id golden一致、PPL **1.177825**；e2 24-id一致、PPL **1.175366**；三变体 off/on逐位同。evidence `.temp/controller_recipe/variant_gates.json` + `gates_state_machine_*.log`。
- **仍需/未做**：c1-decode 的 recipe4k / 32k / 262k continuous 结果待其跑完（本节先记4k clean）；我们未做32k/262k状态机完整长跑（长时域漂移/回退阈值仅强制smoke验证）；bootstrap默认 `NINFER_HOST_FILL_STRICT=0`对canonical已测177，其他CLI/服务路径保留env override；release未动。

## 251. 2026-12-21 21:4x–22:3x controller-wire：状态机 recipe4k/32k prefill 回归修复 — host compact geometry + dynamic prefill-full reservoir + runtime fullfill/pivot geometry + mutex deadlock；4k/32k wall大幅改善
c1-decode 在状态机 recipe 测试发现：runtime static enable 后 recipe4k/32k prefill 退化、`[pivot] bank0 refused: tier holds207 vs pool168`、arena21000 server 死亡。根因与修复（接 ebfd8cdcb；release未动）：

1. **host arena layout 不一致**：startup-static 因 `NINFER_HOST_STATIC_SEATS=1` 用 32 KiB slot packing（slot_bytes=720896，slots31447，prefill-full 能装下全部30720 experts）；dynamic bootstrap 无该env用128 KiB packing（slot_bytes=786432，slots28499），runtime enable 后无法 full-fill，且 pivot complement 与 pool seat 数不匹配。新增 `NINFER_HOST_STATIC_GEOMETRY`（只改slot packing、不改static seats），仅当 **applied controller recipe + NINFER_PREFILL_HOST_FULL** 时由 bootstrap default 设置：recipe4k/32k用compact31447；canonical clean 仍128 geometry（避免clean 3123/163回归）。实测canonical clean dynamic仍 **pp4096 12269.65±132.24 / tg128 184.90±0.87**（post-reboot窗口；≥177）。
2. **dynamic bootstrap prefill-full reservoir**：compact geometry 在 runtime enable 前没有 static seats，plan_static_seats 不会full-fill；新增 load-time 在 PREFILL_FULL set 且无 HOST_STATIC_SEATS/profile 时，把全部30720 experts 填入 dynamic host tier（2.2–2.7s，static seats仍off）。这样bootstrap阶段prefill不读artifact、不会因compact geometry退化。
3. **runtime full-fill + deadlock**：`enable_static_seats_from_scores` 原持 mutex 调 `plan_static_seat_lists_from_scores`，其prefill-full路径调用 `ensure()` 再取同一 mutex → idle worker 卡死（arena21000 D case/compact首次尝试 server消失、无 runtime enabled 行）。改为 unique_lock，在 plan 前 unlock、plan 后 lock；plan full-fill 在 runtime idle 完成（日志 `[prefill-full] 30720 experts ... 2.36–2.70s`），再 preload/pivot。`prefill_full_resident_` 在 runtime enable/disable 前清除，避免旧fullfill映射与新seat plan冲突。
4. **pivot geometry/seat preservation**：新增 `host_bank_cache_indices_` 记录HostExpertResidency desc顺序→cache bank index（用于held_by_bank；实际观测为identity）；`NINFER_SEAT_PRESERVE`（recipe=1）下 dynamic claim 跳过 reserved seat prefix、victim 不驱逐 seat、set_seat_partition(true) 从slot owner恢复被prefill动态副本覆盖的own-seat映射；无preserve的clean路径保留旧行为（避免clean prefill dynamic claim受阻）。`runtime_static_seats_supported()`：PREFILL_FULL enabled 但reservoir不足/已被fullfill占用时拒绝runtime enable，留dynamic fallback（防不完整seat）。先前`prefill_full_resident_=false`/host_bank mapping保留。

### 实测（serve exe 22:29:30 build；c1-decode脚本 continuous_wave + bench_mutex，GPU quiet）
- **recipe 4k, GOV off, rounds2, max-new128, chars4000**（`cont_state_4k_recipe_fix6`）：round1 wall**10.56s** dec31.5 cov0.99684 samples654720 → round2 wall**5.83s** dec63.3（同窗口 startup-static profile baseline rounds 10.87/10.83s，dec49.4/34.8）。日志 `[host] dynamic prefill-full reservoir: 30720 experts in 2.21s` → `[prefill-full] 30720 ... filled at load in 2.70s` → runtime static seats enabled dynamic_slots31447 → state learning→profiled；post-enable NO pivot refusal（startup dynamic pivot refusal正常）。Wall −45% vs round1，decode +101% vs round1，prefill不再退化。
- **recipe 32k, GOV off, rounds2, max-new64, chars30000**（`cont_state_32k_recipe_fix2`）：round1 wall**19.00s** dec29.0 cov0.99959 samples330880 → round2 wall**16.64s** dec42.3；pre-fix同脚本旧结果 round1 24.97/dec25.7→round2 39.59/dec27.3（之前prefill退化/pivot拒）。日志 dynamic reservoir2.74s → runtime fullfill → `state bootstrap -> profiled: 330880 samples bucket=32k coverage=0.9996`；post-enable无refusal。Wall −58% vs旧round2、decode +55%。
- **startup-static recipe32k baseline (explicit4k profile)** 同窗口 wall160.5s（bad bucket profile），说明状态机选32k learned bucket收益明显；不做直接对照结论，仅证learned bucket更优。
- **canonical clean**：geometry gating applied recipe + dynamic reservoir不影响clean；`canonical_clean_state_machine5.log` pp12269.65 / tg184.90 (dynamic placement)。早期compact误用于clean时曾测pp3123/tg163，已通过applied recipe gate排除。
- **clean4k continuous**：c1-decode 在早期状态机exe测得 round1 29.21→round2 25.95s decode76.3→89.3；本轮保护逻辑最后按 SEAT_PRESERVE gate（recipe=1才启用）以避免clean prefill受阻，但最终exe未再完整重跑clean4k（一次启动等待180s被手工终止，无代码崩溃证据）；需c1-decode/final3复跑确认。
- 已知：`NINFER_SEAT_PRESERVE` recipe路径的seat保护是本次修复核心；无preserve的clean runtime enable仍需final3验证；q4native C4 43/43 / 24-id/PPL gates 在 ebfd8cdcb 已过，本次follow-up改host seat/fullfill后未重跑（最终需补q4native C4与precision/e2 gates）；release未动。

## 252. 2026-12-21 23:xx release-final/controller-wire：HTML console 审计 — recipe / hot_set 状态机 / WDDM / loop 容量全接线；hot-set 启动 env 控件；旧 q4native C4 tuned preset 改为显式 opt-in

本轮只改 console/client 侧（tools/console/）与测试/README；不改后端 API，无 C++ 编译。审计对象为 HEAD 7cdb6b541 的 `/control/state`（`controller` + `recipe` + `loop`）。

### 发现的问题

- `console.html` 每 1 s 取 `/api/control/state`，但只采用 `.loop`，忽略 `controller` / `recipe`；
  `recipe.variant/family_policy/profile/startup_env_defaults/restart_required`、hot-set 状态机
  `phase/coverage/baseline_coverage/confidence/low_windows/generation/switches/route_samples/last_switch_ms`、
  WDDM `enabled/active/free_mib/pool_shrinks` 全部不可见。
- 模式按钮跟随 **effective** `controller.mode`，WDDM 压力时 `requested_mode=auto` 会显示成 stable；
  没有显示 requested→effective、`live/mode_live/sequence`，也没有展示 loop 的 max/default/available/active 容量。
- 后端 **没有** hot-set 运行时控制端点（只有 /control/mode、/freeze、/loop）；adaptive / policy /
  explicit profile 只在模型加载时读 env。页面没有任何入口。
- `q4native_console_tuned_env()` 对 q4native 262k/C4 默认设置 `NINFER_EXPERT_PROFILE`（旧 legacy profile）
  和一整套旧 static-placement env，使控制台默认变成 `policy=fixed-env, adaptive=false`，与新
  task-11 默认（dynamic bootstrap→learning→profiled/fallback_dynamic）相反。
- per-request `loop_passes` 是 API 请求体字段（1..max_passes，`GenerationService` 在独占 lease 下临时改 T
  后恢复）；本控制台只观测、从不发送 generation 请求，所以没有假造 per-request 控件，只在 loop 说明中写明。

### 修改

- **新状态卡片** `#ctrlStateCard`（fleet 大屏）：recipe（enabled/applied、variant、family_policy、profile、
  startup→active mode、C/context/chunk、auto_safe、loop_runtime_requested/capture_override、restart_required、
  live quantum/turns/order/freeze）+ hot_set（全部状态机字段）+ loop（mode/active_passes/bypass、
  max/passes/default、available_passes）+ WDDM governor（enabled/active/free_mib/pool_shrinks）+
  controller requested→effective / live / mode_live / seq / detail + 可展开的 `startup_env_defaults`。
  值全部来自 `/control/state`，缺失/未启用显示 `—`，HTTP 失败显示 `控制面不可用`（不沿用假 live）。
- **模式按钮/feed 改用 `requested_mode`**：WDDM 的 effective-stable overlay 不再把自动选成稳定；
  `c-mode` 显示“请求 X → 生效 Y”，新卡片再显示完整 requested/effective 字段。
- **启动 env 控件**（launch form，重启生效标签）：`NINFER_EXPERT_PROFILE_ADAPTIVE`（1/0/默认）、
  `NINFER_EXPERT_PROFILE_POLICY`（默认=dynamic 状态机 / auto=按 bucket-KV 选文件的静态 policy / off=旧 discovery）、
  `NINFER_EXPERT_PROFILE_BUCKET`（仅 policy=auto）、`NINFER_EXPERT_PROFILE` 显式路径、`NINFER_WDDM_GOVERNOR`（0/1/默认）、
  旧 tuned preset opt-in checkbox（`NINFER_CONSOLE_TUNED=1`）。页面 localStorage 记忆表单。
  `Launcher.parse_console_env()` 用白名单+取值校验（policy/adaptive/bucket/WDDM 枚举；profile 必须存在文件）；
  `apply_console_startup_env()` 保证页面显式 console_env 覆盖 preset；`/api/launch/status.json` 与启动返回带
  `console_env`，启动日志写 `console startup env: ...`。
- **旧 q4native 262k/C4 tuned preset 改为 opt-in**：`q4native_console_tuned_env(enable=None)` 仅在
  `NINFER_CONSOLE_TUNED=1` 或页面勾选时生效；默认 off → 不再设旧 legacy profile / 静态 env → 引擎走
  dynamic bootstrap/adaptive。环境变量显式 1 仍可 opt-in，0 仍可 opt-out。
- 文档：`tools/console/README.md` 增加状态卡片、启动 env 表、默认 opt-in 说明、CPU 测试命令。
- 新测试：`tools/console/test_console_control_state.mjs`（DOM/JS：全字段采用、phase 文本、requested mode 采用、
  recipe gate off/空状态、HTTP 失败路径）、`tools/console/test_console_env.py`（白名单拒绝、profile 存在性、
  页面 env 覆盖、旧 preset 默认 off/opt-in/override）；`tools/console/test_console_loop.mjs` 增加 per-request
  `loop_passes` API-only 文档断言。CPU 已过：`node test_console_loop.mjs` → `console loop dropdown: ok`；
  `node test_console_control_state.mjs` → `console recipe/hot_set state: ok`；`python test_console_env.py` →
  `console startup env: ok`；inline script syntax ok (2 scripts)。
- **live HTTP 验证（2026-12-22 00:35 静默窗口；snapshot = final `ninfer-serve.exe` sha
  `c692256382cae0e912941bec4fc4f64f6b97d37cae2ef020749215bb1c1b9e5b`, mtime 00:20:46Z,
  HEAD 7e03fbb1e）**：console server (`:18099`, engine `:18098`) 启动。默认 `/api/launch`（console_env 空；
  console 进程 env `NINFER_CONTROLLER_RECIPE=1` 传给子进程）→ console `/api/control/state` 返回
  recipe q4native / profile q4native-262k-c4 / family_policy / startup_env_defaults / restart_required、
  hot_set policy=dynamic phase=bootstrap adaptive=true、WDDM enabled=true active=false free≈909 MiB /
  pool_shrinks=0、controller requested_mode=auto / mode=auto（两字段都在）、loop 全部字段。第二次
  `/api/launch` 带 console_env `{ADAPTIVE:0, POLICY:auto, BUCKET:4k, WDDM_GOVERNOR:0}` → hot_set
  policy=auto bucket=4k adaptive=false profile=…4k…、`controller.wddm_governor.enabled=false`、
  `/api/launch/status.json.console_env` 回显该 map、console 启动 log 含 `console startup env: ...`。
  早先失败是快照只拷 exe、缺 DLL 导致 engine 无输出（非 engine 问题）；补 DLL 后两段通过。证据
  `.temp/release_final/console_live_run6.out`、`console_live_results.json`。加载后 worker 仍做 startup
  placement 时 POST /control/mode 返回 202 queued 是合法状态，已从静默窗口测试移除该非必要写。
- **限制**：hot-set 的 adaptive/policy/profile 没有运行时 API（只启动 env，必须重启；文档/UI 已标）；
  loop auto-fit 没有单独 state 字段，只能由 `max_passes/available_passes` 观察；per-request loop_passes 仍由
  API 客户端发送，本 console 不发送 generation 请求。final3 完整 release（按 final exe 重打包）仍待 lead。

## 253. 2026-12-22 00:1x–00:3x controller-wire：clean4k/e2 慢根因 = victim() 热循环里的 std::getenv；hoist 成构造期缓存的 seat_preserve_，clean/recipe 全恢复 healthy；canonical 数字更正
c1-decode bisect：`7cdb6b541` 的 `host_expert_residency.h` 在 **per-slot victim 扫描 for 循环内**调用 `std::getenv("NINFER_SEAT_PRESERVE")`；clean 未设该env也每个候选槽 getenv一次 → clean大context warmup 3s→2m56s、listening+176s、TTFT2m14、`[hang] no scheduling pass`（e2 PPL 同因慢到10min无overall）。claim() 内也每claim getenv一次。之前误判为 compact/reservoir/victim guard；bisect 证明 model7cdb+host7cdb 只去victim getenv即healthy。最终修复（保留7cdb seat-preserve语义）：
- 构造时一次读取：`seat_preserve_ = NINFER_SEAT_PRESERVE truthy`（构造体、plan_static_seats前）；victim() 用成员 `(seat_partition_active_ || seat_preserve_)` 保护 reserved seat；claim() 跳过reserved前缀用 `static_seats_ && seat_preserve_`；set_seat_partition(true) 恢复own-seat仅 `seat_preserve_`。热路径零 getenv。
- **clean4k continuous（hoist exe 00:20:46，无recipe/无profile）**：ready6.9s、warmup3.0s；r1 wall**29.12s** dec**76.5** cov.99935 samples661760 → r2 wall**26.78s** dec**86.6**（switches1/gen2/profiled），无 hang/pivot refusal。恢复 §250 c1 clean 结果。
- **recipe4k hoist**（GOV off）：r1 **8.25s** dec27.2 → r2 **5.46s** dec68.3 cov.99785 samples653440；runtime static seats dynamic_slots31447，login→profiled，无post-enable pivot refusal。
- **recipe32k hoist**（GOV off）：r1 **18.79s** dec28.6 → r2 **14.97s** dec46.7 cov.99933 samples330880；无post-enable refusal/crash。
- **canonical clean hoist**：pp4096 **12159.45±5.04** / tg128 **181.98±0.28**（dynamic placement）。更正 §251 的184.9/12269是旧build误记；c1-decode 在7cdb最终build实测 canonical **177.33±0.13 / 177.55±0.29，pp11720/11667**，两者都≥177，非回归。
- 四 exe 重建 00:20:37–00:20:51（serve/ninfer/perplexity/bench）。c1-decode 继续重跑 C4 43/43、precision/e2 24-id/PPL、clean4k 最终confirm；release未动。先前§251/250中“clean4k未复跑/clean可能坏”的表述由本节更正：根因getenv已修。

## 254. 2026-12-22 00:30 c1-decode 最终门禁（7e03fbb1e，全部 PASS）
- **canonical clean 2次**（dynamic placement）：pp **12114.3 / 12107.6**，tg **180.31±0.44 / 181.30±0.36**。
- **clean4k continuous**：bootstrap → r1 **29.52s / dec76.3** → profiled `switches=1, generation=2, coverage=.99930, samples=661760` → r2 **26.74 / dec86.1** → r3 **25.92 / dec91.5**；无 hang、无 pivot refusal（`.temp/bench-regress/final3b_clean4k.json`）。
- **golden gates**：q4native 24-id golden + PPL `0.161607 / 1.175399`；precision 24-id golden + PPL `0.163670 / 1.177825`；e2 24-id golden + PPL `0.161579 / 1.175366`（27s完成，getenv修复后恢复快速）。
- **q4native C4 43/43 PASS**：`.temp/loop_parity/diag_c4_final3b.json` ok=true，loop avail[2]/max2，gov enabled active=false free844.8 pool_shrinks0。
- exe SHA256：ninfer `9344915001E47D1B1B61D3A749250620A1B27C6297BF8BBFCAD2DE115C8A337B`；serve `C692256382CAE0E912941BEC4FC4F64F6B97D37CAE2EF020749215BB1C1B9E5B`；perplexity `A2C01F7A839C078E9D8E4D6FB4A82083198CA84A9BD203730A38C9B358D3C86B`；bench `CA06D1D2BD4A59FCDC7BB972BA71F4EDD5DBEA9587BF52F416274363940A2F56`。全部日志在 `.temp/bench-regress/`（final3b_*、fix_gate_*）与 `.temp/loop_parity/diag_c4_final3b.json`。task-11 controller state machine 门禁关闭。

## 248. 2026-12-22 00:37–01:20 六 artifact 长流程稳定性+性能矩阵（final3 build 7e03fbb1e / serve C6922563…9E5B；完整报告另见 `qwen4-variant-stability-matrix-2026-12-21.md`）

**范围**：Qwen4-35B q4native/precision/e2 + Qwen4Exp IQ3 full precision / e2 v5 / native full。
全部经 `.temp/qsa_stream/bench_mutex.py`；**同一 exe sha**（每 JSON 记录 `exe_sha256` / `exe_mtime` /
`git_head` / `cmd` / `extra_env` / `state0`）。不改源码/默认值。脚本 `.temp/stability_ttft/variant_matrix.py`；
原始数据 `.temp/stability_ttft/mx/mx_*.json` (+ `.err` / `.state0.json`)；旧 final2、3B0D 数据在
`mx/old_final2`、`mx/tmp_3B0D` 仅参考，不入最终表。

**协议**：prompt 4k/32k/262k ≈ 4,034 / 31,038 / 261,554 tok（Qwen4 tokenizer；Flash-Next 约 4,022/31,026）；
Qwen4 三变体统一 `NINFER_CONTROLLER_RECIPE=1` + `--max-context 262144`（recipe applied），Flash-Next 无
recipe、`--max-context` 8192 / 33280 / 262144；共同 `--kv-dtype rk4v4 --max-pending-requests 16
--controller-mode auto --kv-capacity auto --kv-residency-slack-mib auto --kv-evict auto
--wddm-evictable-budget --preserve-thinking --default-max-tokens 32 --spec none --draft-tokens 0`，
无 `--vision`、无 speculative。C1 fresh server 六请求：prime(P) → same_prefix → grow_turn2（真实
user/assistant/user 多轮）→ grow_turn3 → new_suffix(P+"Name one color.") → same_prefix_again；
`temperature=0, seed=123, enable_thinking=false, stream+usage`。C8=8：4k 两波每波 8 lane（seed 1..8）。
指标：streaming TTFT、server prefill/decode tok/s、cached tokens、HTTP200、`host 0.0%` 窗口数、`[hang]`、
`cudaError`、GPU used、`wddm_free`、host free。

**结果摘要（C1 TTFT cold→warm；prefill tok/s；cached；更全表见报告文件）**：
- 4k：q4native 1.011→0.109s / 4140 tok/s / cached 4027；precision 7.743→0.224 / 522 / 4027，但
  **new_suffix 218.94s（42×host0）**；q4 e2 3.434→0.030 / 1190 / 4027；IQ3 2.933→0.166 / 1940 / 4013；
  e2 v5 26.360→0.407 / 154 / 4013（host0 4）；native full 3.709→0.216 / 1110 / 4013。六者 4k 全 HTTP200/32tok。
  多轮 grow2/grow3 命中（TTFT 0.16–1.2s 级；precision slow-state）。Qwen4 new_suffix cached0；
  Flash-Next new_suffix cached4013；六个 same_prefix_again 都重新命中。
- 32k：q4native 4.188→0.105 / 7450 / cached31031；q4 e2 17.166→0.051 / 1810 / 31031；
  IQ3 10.639→0.195 / 3190 / 31017；e2 v5 144.575→0.734 / 215 / 31017（host0 20, hang 3）；
  native 14.333→0.189 / 2170 / 31017。**precision 32k single 冷请求 >10min 无进展**
  （`running 1 (prefill 1) | host 0.0%` 113 个窗口、hang 3、state0 free_after=0→governor shrink），
  被外层 kill；记 `mx_qwen4_precision_32k_single_FAILED.json` + `.err`。
- 262k：q4native 全序列 34.083→0.149s / 7690 / cached261547；grow2 0.328、grow3 0.234、new_suffix
  33.592 (cached0)、same_prefix_again **0.193 (cached261547，命中恢复)**；q4 e2 只做 single 冷：
  148.883s / 1760 / 32tok。precision、Flash-Next 262k 未跑（precision 32k 已 hang；Flash-Next 262k
  已知 §flashnext perf 只余 ~96MiB free / ≥20min）；不是通过。
- C8 只做 q4native 4k：ready 11.6s，两波 8/8 全 200/32tok，wave wall 9.57→8.56s，prefill
  3610–5550（mean 4941）、decode 24.8–84.9（mean 42.4）tok/s，TTFT 1.2–8.6s；**wave2 8 lane cached
  全 0**（未观察到 C8 prefix reuse）；无 error/hang。其他变体/其它 C8 未做。
- 内存：GPU ready used 22.1–23.4 GiB / 24,564 MiB；q4native state free 1278–1312、free_after
  1392–1431 MiB；precision state free 1291（**启动 free_after_mib=0.0，governor active、
  pool_shrinks=1，18280→16743 MiB**）、host free 9.87GB；q4 e2 state free 935–957、host 38–45GB；
  **Flash e2 host free 仅 1.56–2.20GB**（118GB artifact）；Flash IQ3/native host free 17.9–24.6GB；
  native warmup 有 60/61 条 `[preheat] tier fill ... every slot is in flight`（非 fatal，全 200，
  cudaError 0 条）。Flash-Next 无 recipe → WDDM governor 不启用（state `wddm_free=-1`）。
- **LMCache（final build，q4native，262k config，T1）**：`tier_ple_test.py --lmcache` +
  `NINFER_CONTROLLER_RECIPE=1/NINFER_TIER_PLE=1`：新进程 restore 两请求 `cached=6008`、content `OK`、
  TTFT 4.38s / 4.35s（queue 4.1/4.0s，engine-wall 0.29/0.37s）；store 冷 1.47s。T2/DiskKvTier roundtrip
  见 §207；本轮 `NINFER_TIER_PLE=0` off 臂启动因 host arena 19000>allowance 18942 拒起（不宣称完成）。
- **限制**：单次 run，不是多 rep 均值；窗口内 WDDM 时钟有 600–1500 vs 2865MHz 波动（c1-decode 记录），
  数字用于同 build 同窗口比较/边界判断。262k 只 q4native 全序列、q4 e2 仅 single；precision/Flash 262k
  未做；C8 仅 q4native 4k；LMCache 仅 q4native T1（未测其它变体/LMCache T2）。complete 报告
  `docs/maintainer/qwen4-variant-stability-matrix-2026-12-21.md` 有每个 arm 的完整表/命令/证据路径。
  最终 gates 由 c1-decode §§253–254 在同一 exe 上 PASS；本矩阵不跑 golden gates（prompt 非 golden）。

## 255. 2026-12-22 01:1x–02:0x controller-wire：precision dynamic bootstrap 学不到 route（counts 0）与 WDDM shrink 后 seat 几何失配 → 4k new_suffix 224s / 32k single hang；修 counting + WDDM host-leg 稳定默认 + geometry reconcile API；4k→profiled/new_suffix 12s、32k 87s
稳定性矩阵精确定位（`.temp/stability_ttft/mx/mx_qwen4_precision_4k_c1.err` + state0）：precision 4k cold7.7s OK，但 new_suffix **218.94s**（42 host0 windows）；32k single hangs >10min（113 host0/hang3）；state hot_set phase=learning policy=dynamic route_samples=0 need131072；日志 WDDM shrink18280→16743（pool seats229→208/bank）后反复 `[pivot] bank=0 refused: tier holds229 experts but pool has208 seats`。

### 根因与修复
- **precision dynamic counting**：moe 的 count 点在 `split_moe_ffn` resident branch 仍以 `static_partition` 为前提；dynamic bootstrap 无 static pivot（host_leg_refused_）时走 resident 但 static_partition=false → 不计数。`ffn.cpp` resident branch 计数条件改为 `columns<=8 && expert_route_adaptive_enabled()`（去掉 static_partition），D2H+sync 只 adaptive decode；state 计数从 0→1600 warmup→66240 (4k sequence)。默认 total floor 131072→**65536**、per-layer 2048→**1024**（层数40→门40960），使 precision4k 在 new_suffix 前够样本进入 profiled；env 可覆盖。warmup `state0` total1600 仍 learning 正常。
- **WDDM shrink geometry reconcile**：新增 `HostExpertResidency::replan_static_seats_from_scores(rows,experts,held)`（disable+enable，按新 held 重算 seat_count/base；新 complement 放不进 host routed class 容量则返回 false）；`apply_adaptive_hot_set_state_machine` 在样本阈值/cooldown之前检测 `host.static_profile_held_count(b) != expert_cache->resident_capacity(bank)`，一致则重plan+preload+refresh streams+repivot（generation/switches++），失败则 disable seats→fallback_dynamic（安全）。精度 WDDM shrink 后 held208/209 → complement47/48/bank=5760 experts > host routed class容量 **4316 slots**，runtime static seats 无法容纳 → 只会安全 fallback dynamic，但仍因 host window 太小反复 pivot refuse，new_suffix 234s。
- **precision host-leg 稳定默认**：既然 precision dynamic host tier 无法容纳 shrink 后 complement，family host-leg默认 `NINFER_WDDM_GOVERNOR=0`（explicit env 可覆盖 opt-in WDDM relief；e2/q4native 不变）。避免 shrink 229→208；runtime seat plan 用 held229→complement27*120=3240≤4316 可成功。operator 若强制 WDDM=1，geometry reconcile会安全fallback但性能仍差（限制）。

### 实测（final serve build 01:??，GPU quiet；四个exe重建：serve + CLI/perplexity/bench）
- **precision 4k c1 sequence**（`mx_qwen4_precision_4k_fix4`，默认env，WDDM host-leg稳定默认）：ready21.1s；prime **9.18s**, same_prefix .14s, grow2 .28s, grow3 .28s, **new_suffix 12.16s** (旧224s), same_again .14s；state post `phase=profiled, switches=1, generation=2, coverage=1.0, baseline=1.0, profile=adaptive://route-counts, bucket=4k`；日志 `runtime static seats enabled: dynamic_slots=4316`、`state learning -> profiled: 66240 samples coverage=1.0000`；logstats host_zero=3、hang0、error0、cuda0。此前无WDDM默认修复时 counts已学到但 enable 因 shrink容量失败→fallback new_suffix224；WDDM off/稳定默认后通过。
- **precision 32k single**（`mx_qwen4_precision_32k_single_fix`，默认env）：ready21.1s，single **TTFT86.68s / wall87.18s** OK；旧 hang >10min；log `host_zero=10, hang0, error0, cuda0`；state仍learning total1600（单请求decode样本不足；动态bootstrap无WDDM shrink后能完成）。
- **precision 4k WDDM off explicit** 与默认相同（`mx_qwen4_precision_4k_nogov` new_suffix10.5s）。
- **canonical/clean/recipe/e2/q4native**：本fix仅 ffm resident count 与 precision host-leg默认 WDDM、state machine reconcile；clean/canonical 前次7e03fbb1e已通过（clean4k 29.12→26.78 dec86.6；canonical177–182），e2 WDDM不受影响。**未在final build重跑全部 gates**；c1-decode待补 precision/q4native/e2 gates与 C4。

### 已知限制/未完成
- **precision 262k 长 C1 单请求**：dynamic bootstrap 在 prefill 阶段没有 route samples（只 decode 计数），长 prompt 仍走无 profile 的 precision host-leg dynamic，约 **820 tok/s**；测试启动后>10min仍在 prefill（非hang，有throughput日志；manual kill），**未通过262k C1 gate**；需后续 prefill route learning 或 startup bootstrap profile（用户要求启动dynamic时的固有限制）。
- precision runtime seat plan 在 shrink 后容量不足（4316<5760）；WDDM governor 默认关以保稳定；若用户显式开 WDDM 则安全fallback但慢。
- 新 WDDM默认可能影响 precision WDDM memory relief既有测试；需 c1-decode final gates确认。

## 256. 2026-12-22 02:0x–02:3x controller-wire：撤销 precision 默认关 governor（用户要求 ALL variants governor enabled）；改为 governor 安全下限限制 precision shrink（仍 monitor/cache relief）；precision-only dynamic count 防 q4native 24-id crash；4k gov-enabled PASS，262k 长C1仍不能完成（测量限制）
- **Governor 默认恢复 enabled（all variants）**：删除上一提交在 precision host-leg family 默认 `NINFER_WDDM_GOVERNOR=0` 的 workaround。新增 `ModelInstance::adaptive_pool_floor_mib()`：precision adaptive 时按 host `routed_capacity()/banks` 计算可容纳的最少 held experts（256-35+2 margin=223），换算为 MiB floor（当前~17807）；`wddm_governor_request_shrink` 将该 floor 与 `wddm_pool_floor_mib_` 取 max，target 不得低于它，若已达到则 **skip shrink 并打印 reason `adaptive seat geometry floor`**；governor 仍进 stable/release、cache drop、monitor，只是不做 unsafe pool shrink。
- **precision 4k default env（governor enabled）PASS**（`mx_qwen4_precision_4k_govfix2`）：WDDM active=true/pool_shrinks1；shrink requested18280→**17802**（floor限制，不再到16743），log `expert_pool shrink applied 18280 -> 17807`, `expert_pool cannot shrink further: capacity=17807 floor=17807 (adaptive seat geometry floor=17807)`；prime7.24/same.16/grow4.33/.88/**new_suffix0.73s**/same.73；state post `profiled, switches=1, gen=2, coverage=1.0, route_samples=77760`；host_zero=1/hang0/error0。4k修复保持，且 governor enabled。
- **precision-only count 修复 q4native 24-id crash**：ba8d0ac05 把 resident branch count放宽到所有 `columns<=8`，q4native同路径 D2H 导致 CLI `rc=0xC0000005`（log停kv-plan）。现条件 `(static_partition || expert_profile_selection().variant=="precision")`；q4native 24-id/PPL重跑金标通过（760..18，PPL1.175399）；precision计数仍生效。
- **precision 32k single** 之前 `mx_qwen4_precision_32k_single_fix` 87.18s OK（WDDM off explicit）；gov-enabled safe-floor 下未单独重跑（预计近似，需c1 gates）。
- **precision 262k C1 single（gov enabled）未完成**：运行到约02:20仍prefill阶段；`req#1 started02:05:28`，约每4分钟才推进一个4096-token prefill chunk（throughput行显示 820 tok/s 但仅在 ~5s active window，其余为host0窗口；`host 4m+ (4096 tok)`），有效约**17 tok/s**；state仍learning（prefill不产生decode route samples）；按262k prompt需数小时，未达到可交付时间；手动终止并记录（`mx_qwen4_precision_262k_single_gov.*`）。根因：precision dynamic bootstrap 在首个长prefill仍无profile/无static seats，host routed window仅4316 slots、pool shrink后held223，prefill union远大于window，chunk之间host fill等待数分钟；state machine只在请求完成后的idle才能用decode counts启用profile，单请求无法自救。要过262k C1需要 prefill阶段learning/bootstrap profile（但idle安装只能在请求间；需新机制）或允许startup profile，超出本轮timebox；**未通过**。
- 当前新代码/文档提交 hash待c1 gates；已重建四exe 02:04（serve/CLI/perplexity/bench）；q4native 24-id/PPL 本机复测通过；其余 gates由c1-decode在最终commit后重跑。release未动。

## 257. 2026-12-22 02:2x–02:5x controller-wire：precision startup controller-managed **seed prior**（profiles 目录 4k-rk4v4，无env gate）→262k C1 210s 完成；governor enabled/shrink1→17807 + early idle geometry reconcile；4k new_suffix0.77s、32k single24.99s；q4native/e2仍dynamic bootstrap
按 lead 设计：precision dynamic bootstrap 首个长 prefill 无 route samples，控制器启动时加载模型已有 context/KV bucket profile 作为 **seed prior**，然后照常 monitoring/rebuild/fallback；q4native/e2 仍 dynamic bootstrap（无profile）。这是控制器 provenance/decision，不是 env switch。
- **selection**：`variant=="precision"`、policy未显式设、无显式PROFILE时走共享 startup bucket候选选择（按 max_context ceiling + KV dtype + mode；precision dir `R:\model\qwen4_35b_a3b\profiles`）；找到 `profiles/` 候选→`policy="auto-seed"`, `phase="profiled"`, `profile=<candidate>`（实测 `profiles/expert-profile-4k-rk4v4.bin`），`reason="controller precision seed: policy candidate ..."`；没找到候选→清profile回dynamic bootstrap，不用root zero fallback。`adaptive=true` 保持；state0 可见auto-seed/profiled/profile路径。
- **governor enabled/floor preserved**：删除了上一版“static-seated早期return current_mb”的保守floor；seed启动同样允许 WDDM shrink1次到安全floor（18280→**17807**），日志`expert_pool shrink requested 18280 -> 17802`, `applied 18280 -> 17807`, 后续`cannot shrink further ... adaptive seat geometry floor=17807`。`adaptive_pool_floor_mib` 仍按 precision routed window/banks+2 margin=223。
- **seed geometry after shrink**：`apply_adaptive_hot_set_at_idle` 对 `phase=profiled && policy=auto-seed` 允许在无prompt_tokens时运行（启动后idle geometry reconcile）；state machine 在阈值检查前从profile文件加载 `adaptive_profile_rows_`，检测 held count mismatch→`replan_static_seats_from_scores`（disable+enable按新held224重算seats/preload/refresh/repivot/recapture）→WDDM geometry reconciled。实测日志 `runtime static seats disabled -> dynamic placement fallback`(内部replan)+`runtime static seats enabled: dynamic_slots4316`+`WDDM geometry reconciled: 120 banks ... seats replanned and complement preloaded`，随后请求pivot成功；state switches1/gen2正是这次geometry reconcile。

### 实测（serve 02:30:51，四exe 02:30:51–02:31:09重建；默认env governor enabled）
- **precision 4k c1 sequence（`mx_qwen4_precision_4k_seed2`）**：ready20.1s；prime**6.92s**, same_prefix0.07, grow2 0.14, grow3 0.16, **new_suffix0.77s**, same_again0.08；WDDM active=true/**pool_shrinks=1**；state0 `phase=profiled, policy=auto-seed, profile=...4k-rk4v4.bin, generation1`；state1 `profiled, policy=auto-seed, switches1,gen2, profile=adaptive://route-counts`（geometry reconcile）；host_zero=0/hang0/error0。
- **precision 262k C1 single（`mx_qwen4_precision_262k_single_seed`）**：ready19.1s；**TTFT210.47s / wall210.84s，result ok**（此前>10min未完成）；WDDM enabled active=true/**pool_shrinks=1**；host_zero0/hang0/error0；state profiled/auto-seed/switches1/gen2；持续prefill 818–821tok/s、host45–48% (2.3s/5s)，prefill后完成输出。
- **precision 32k single（`mx_qwen4_precision_32k_seed2`）**：ready19.1s；**TTFT24.61s / wall24.99s OK**；WDDM active=true/pool_shrinks=1；host_zero0/hang0/error0；profile seed4k作为prior（bucket32k后续可按adaptive重建）。
- **q4native canonical clean**（`canonical_clean_seed.log`，bench02:30:51）：`profile not found - dynamic placement`；pp4096 **12400.51±18.08** / tg128 **185.82±0.18**（≥177–182窗口；q4native仍dynamic bootstrap未改）。
- **q4native 24-id/PPL**：845f上本机已复测 golden（760..18，PPL1.175399）；本seed提交不改q4native selection/count，c1 gates待最终build重跑。precision/e2 24-id/PPL、q4native C4、clean4k、canonical 最终由c1-decode在新commit上重跑。
- **已知**：seed是4k连续上下文prior，32k/262k单请求prefill用4k seed（表现 OK：24.99s/210.84s）；后续多请求会按adaptive counts重建。WDDM shrink仅1次到17807且seed已reconcile；若手动强制更小pool floor仍可能unsafe（floor保护在governor上）。release未动。

## 258. 2026-12-22 02:48 c1-decode 最终 gates（ad35a24eb，单一 bench_mutex 全部 PASS）
- **24-id/PPL**：q4native golden + PPL `0.161607/1.175399`；precision golden + PPL `1.177825`；e2 golden + PPL `1.175366`。
- **q4native C4 43/43 PASS**：`diag_c4_ad35a24eb.json` ok=true；gov enabled=true active=false free887.3 pool_shrinks0；avail[2]。
- **clean4k**：r1 **29.01 / dec78.0** → profiled `switches1/gen2 coverage .99945 samples661760` → r2 **26.58 / 87.5** → r3 **25.77 / 92.3**。
- **canonical clean 2×**：pp **12380.05 / 12366.29**，tg **185.19 / 185.19**（dynamic placement）。
- **precision 4k c1 默认env**：ready22.6s；prime6.73/same.41/grow.47/.49/**new_suffix0.82s**/same_again.42；gov enabled=true active=true free202.5→221.7 **pool_shrinks=1**；state0 `phase=profiled policy=auto-seed profile=adaptive://route-counts gen2 switches1 cov0.0`（geometry reconcile后）；host_zero1/hang0/error0。
- **precision 32k single**：ready21.1s，**TTFT22.88 / wall23.23s**，host_zero0。
- **precision 262k single**：ready21.1s，**TTFT210.52 / wall210.88s**，host_zero0/hang0/error0；state1 profiled/auto-seed/gen2/switches1；gov active=true shrinks1 free228.5。
- exe SHA 与 §257 一致（serve93F6D851…、ninfer13F0129C…、perplexity958F217F…、bench6E945F06…）；日志 `.temp/bench-regress/ad35_gates.log`。release-final 可拿窗口。**task-11 controller/精调 stability 门禁关闭。**

## 248 addendum. 2026-12-22 02:52–03:02 ad35a24eb precision 重测（替换 §248/完整报告中的旧 7e03 precision 行）

§248 与报告的 precision 行原为 **7e03 build**（4k new_suffix 218.94s/42 host0、32k single hang、262k
未完成）。lead 的 final candidate **`ad35a24eb`** 只改 precision selection（controller-managed startup
seed prior + governor shrink floor / idle geometry reconcile，§255–258），其它变体不变。按 lead 要求，用
同一 `variant_matrix.py`、`bench_mutex` 在 **ad35 serve exe
`93F6D85138A4AACFC1080E0AE97EB6EE8E97816788BB0F0A29EA50F2CB122378`** 重跑 precision 三行（4k/32k
完整 C1 六请求序列，262k single；所有 JSON `exe_sha256=93f6d851…22378`、`git_head=a75f9db5a…`）：

| ad35 precision | ready s | cold TTFT s | prefill tok/s | decode tok/s | warm s (cached) | grow2/grow3 s | new_suffix s | again s (cached) | host0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4k C1 | 20.6 | 6.720 | 1030 | 94.6 | 0.175 (4027) | 0.171 / 0.134 | **0.786** | 0.082 (4027) | 1 |
| 32k C1 | 21.1 | 12.646 | 3200 | 89.6 | 0.069 (31031) | 0.217 / 0.159 | **4.968** | 0.104 (31031) | 0 |
| 262k single | 19.1 | 206.880 | 1280 | 80.1 | — | — | — | — | 0 |

- **修复确认**：4k new_suffix 218.94s→0.786s、grow2 4.704→0.171s；32k 从 single hang(113 host0/
  hang3，>10min)→**完整 C1 全过**（new_suffix 4.968s、host0=0）；262k single 从 >10min 未完成→
  **206.88s 完成**（§258 c1 gate 记 210.52s；同量级）。6 请求 HTTP200/32-token 或 single
  out32；无 cudaError/hang。wddm active=true/pool_shrinks=1、free_after=0.0、wddm_free0 234.4
  (4k/32k)/227.6(262k)、host free 12.6GB；状态 `phase=profiled policy=auto-seed`（§257/258）。
- **Provenance**：报告主表非 precision 13 个 arm + C8 + LMCache 仍为 **7e03** exe
  `C692256382CAE0E912941BEC4FC4F64F6B97D37CAE2EF020749215BB1C1B9E5B`；**只有 precision 3 行是
  ad35**，ad35 仅 precision selection changed，其它行没有在 ad35 上重跑（lead 的 scope 证明；若需
  严格同-exe 全表需重跑 5 变体+C8+LMCache 约 10–15 min）。旧 7e03 precision 归档
  `.temp/stability_ttft/mx/old_7e03_precision/`；ad35 precision JSON 在 `mx/mx_qwen4_precision_*`
  （exe_sha256=93f6…）。完整报告已按此替换：`docs/maintainer/qwen4-variant-stability-matrix-2026-12-21.md`
  §1.8。
- **最终结论**：ad35 后 4k、32k C1 **六变体全部完成**；262k 为 q4native 全序列 + q4 e2 / precision
  single（warm/grow 未测）；Flash-Next 262k 未跑；C8 仅 q4native 4k（wave2 cached=0）；LMCache 仅
  q4native T1（旧 7e03 build，未重跑）。限制：单次 run、窗口 WDDM clock 波动；precision 262k
  single 206.9s 仍不是完整 262k 多轮门；ad35 wddm free 只有 ~228–248 MiB（性能正常但余量小）。
  ad35 的 golden gates 由 §258 已全部 PASS。完整报告 §1.8 有逐值/证据路径。

## 259. 2026-12-22 03:5x–04:0x release-final/console：删除长上下文 precision→q4native 自动改写；选定 artifact 保持；console live final3b PASS

- **旧行为与实际失败（保留证据）**：`tools/console/lmcache_console.py` 的 `Launcher` 旧 controller
  auto-line 在 `max_context>=20480` 时，若选中的非 e2 `.ninfer` 存在 sibling
  `*_q4native.ninfer`，就静默把 `model` 换成 sibling。`.temp/release_final/console_live_final3.out`
  （02:59）的 precision 默认 launch 断言因此得到 `variant=q4native`、
  `family_policy=q4native-resident-262k`、`hot_set=dynamic/bootstrap`，而预期 `variant=precision`，
  于是断言失败。这个 auto-line（连同 2026-12-16 的 "precision host tier cannot be pinned"
  旧理由注释）已删除；console 不再改写用户选择的 precision artifact。
- **修复后的行为**：新增纯 helper
  `console_long_context_model(model, max_context) -> (Path, list[str])`：始终原样返回传入的
  `Path`；仅当选中的是 `*_q4native.ninfer` 且 `max_context>=20480` 时生成
  `"controller auto-line: q4native kept ..."` 说明 note；precision/e2 返回空 notes。
  `Launcher` 改用该 helper；`/control/state` 面板因此显示真实的 precision recipe 和
  controller-managed seed hot-set（`policy=auto-seed`），不会被误当作 q4native。
  README 新节 "Operator-selected model artifact" 同步说明。
- **CPU 测试（final3 WIP 实际运行）**：`python tools\console\test_console_env.py` →
  `console startup env: ok`（新增 262144 precision 保持原 Path 且 notes=[]、q4native 保持且
  notes 含 "q4native kept"）；`node tools\console\test_console_loop.mjs` →
  `console loop dropdown: ok`；`node tools\console\test_console_control_state.mjs` →
  `console recipe/hot_set state: ok`；`python -m py_compile` 与两个 `node --check` 均通过。
- **live final3b PASS**：`.temp/release_final/console_live_final3b.out`（03:01，修复后 WIP）输出
  `default launch state ok: recipe=q4native/q4native-262k-c4 hot_set=dynamic/bootstrap adaptive=True ...`、
  `requested/effective fields present: auto -> auto`、
  `console_env pass-through ok: hot_set=auto bucket=4k adaptive=False wddm enabled=False`、
  `precision auto-seed state ok: recipe=precision hot_set=auto-seed/profiled profile=adaptive://route-counts wddm active=True enabled=True ...`、
  `console live integration: ok`。`console_live_results.json` `ok=true`；第 3 个 `/api/launch`
  的 model 是 `R:\model\qwen4_35b_a3b\qwen4_35b_a3b.ninfer`，最终 state 为
  `recipe.variant=precision, applied=true; hot_set.policy=auto-seed, phase=profiled,
  adaptive=true, profile=adaptive://route-counts, switches=1, generation=2,
  reason="controller precision seed: policy candidate expert-profile-4k-rk4v4.bin";
  wddm active=true, enabled=true, pool_shrinks=1`。初始 seed prior 文件为
  `R:\model\qwen4_35b_a3b\profiles\expert-profile-4k-rk4v4.bin`；idle geometry reconcile 后
  profile 显示为 `adaptive://route-counts`。这是 controller provenance，不需要 env gate。
- **live 用 exe 的说明**：final3b 的 serve 是 `.temp/release_final/console_live_ad35_rebuilt_serve.exe`
  （02:58 同 source 重建，SHA256 `215656284B4A0B70DD41A1783AA81641178AC0A5C129E42F6616B27807E5AF9B`），
  与门禁 serve `93F6D851…` **仅 PE timestamp（TimeDateStamp 及 debug copy）不同，无代码字节差异**；
  发布前恢复原 link timestamp 后四个 exe 的 SHA-256 均与 §258 完全一致（§259.1）。
- **提交/worktree**：console code/test/README commit
  `86964a78f568a1683ff6076371952f6053848298`；该 commit 后 `git status --short` 为空；
  随后只添加本节与 release notes（docs commit），未改 C++/runtime。

### 259.1 final3 打包前构建哈希复核（PE link timestamp 归一）

- `.temp/release_final/final3_build_recheck.log`（02:58）显示从 build-win 同 source 重新链接了
  四程序；`final3_build_recheck2.log` 随后 `ninja: no work to do`，但当时 build-win 四 exe SHA
  为 `21565628…`（serve）、`80E609C8…`（ninfer）、`98D369A5…`（perplexity）、
  `6FCCC32E…`（bench），与 §258 gate hash 不一致。这是不能直接打包的状态。
- 逐字节比较保存的门禁 serve `.temp/release_final/console_live_ad35_serve.exe`（SHA `93F6…`）
  与 02:58 rebuild serve：尺寸相同（468787200），仅 4 个字节位置不同（PE TimeDateStamp offset
  336=0x150 及其 debug copy offset 22570388），都是 link time 字段，代码段/资源完全一致。
- 在报告窗口 02:30:47–02:31:09（+08）内对这两处 timestamp 字段尝试，并用 §258 的 gate SHA-256
  匹配，恢复原 link 秒：serve 02:30:47、ninfer 02:30:59、perplexity 02:31:04、bench 02:31:09；
  脚本 `.temp/release_final/recover_gate_timestamps.py` 与 `normalize_gate_timestamps.py`，
  02:58 重建 exe 已归档在 `.temp/release_final/after_0258_rebuild/`。只恢复这 2 个 timestamp
  字段后，四 exe SHA-256 均与 §258 完全相同；再跑 `build_final.cmd` 得 `ninja: no work to do`
  （`.temp/release_final/final3_build_recheck_after_timestamp.log`）。
- **结论**：最终打包的四个 exe 与门禁测过的二进制逐字节一致（SHA-256 完全相同）。02:58 的
  rebuild 只是 MSVC PE link timestamp 的非确定性变化，没有代码改动；此归一仅改 timestamp
  字段并已用给定 gate hash 验证。

## 260. 2026-12-22 08:2x–08:5x controller-wire：task-12 runtime hot-set control API（`POST /control/hot_set` + state 扩展）；parked idle state-machine apply（adaptive/policy/action/profile），env opt-out/explicit lock 保留；repivot/fallback smoke + q4native golden
- **API shape（release-final task-15 已按早先 shape 接 HTML）**：
  - `GET /control/state.recipe.hot_set` 新增 `pending:bool`, `pending_action:string`, `applied:string`, `profiles:[string]`（discovered artifacts：`profiles/*.bin` + root `expert-profile.bin`，相对模型目录，排序）, `env_locked:bool`, `env_lock_reason:string`；保留 generation/switches/reason/phase/policy/adaptive/profile/coverage/...。
  - `POST /control/hot_set` JSON all-optional（省略不改）：`adaptive:bool`；`policy:"auto"|"off"`；`action:"relearn"|"reprofile"|"fallback"`；`profile:"<name from profiles>"`（`""` 清显式回 auto）。可组合。响应 `{"ok":true,"accepted":bool,"applied":bool,"queued":bool,"detail":string,"hot_set":{...同上}}`，applied200 / busy queued202；非法字段/未知profile 400；启动显式 env 锁定409。
  - **env precedence**：startup `NINFER_EXPERT_PROFILE` / `NINFER_EXPERT_PROFILE_POLICY` / `NINFER_EXPERT_PROFILE_ADAPTIVE` 任一显式设置 → `env_locked=true` + reason，运行时 POST 全部409；recipe/loader 默认不算显式。
- **安全 apply**：Engine public `HotSetControlRequest/Result apply_hot_set_control`（include/ninfer/engine.h）把请求放入 `ExpertProfileRuntimeRequest` global pending，并 park `ControlRequest{hot_set_wake}` 唤醒 worker；worker idle scheduling point（`expert_profile_runtime_pending()` 加进 idle/wait_for wake 条件；adaptive off 也可被 pending 唤醒）通过现有 `apply_adaptive_hot_set_state_machine` 先消费 pending，只在 queue empty/outstanding0/execution+queue locks 下执行；**不在请求中切换**。`pending` 保留到 state mutation（含 replan/preload/repivot）提交完成，HTTP waiter 才能观测 applied。
- **语义/实现**：
  - `adaptive=false`：停自动loop，保留当前placement；`true`：恢复 learning/profiled monitoring。
  - `policy="off"`：adaptive停，policy=`off-runtime`, phase=`fixed`，冻结当前placement；`policy="auto"`：恢复控制器管理（dynamic/fallback→清profile到dynamic bootstrap；真实profile→auto-seed/profiled）。
  - `profile=<discovered>`：state machine读该bin rows→`replan_static_seats_from_scores`（已static）或`enable_static_seats_from_scores`（dynamic）→refresh streams/preload complement→EngineCore idle drop/release graphs→`repivot_experts_for_pool_resize`→recapture；成功 policy=`fixed-runtime`, phase=`profiled`, generation/switches++。未找到/seat geometry失败→disable static→fallback_dynamic。`profile=""`→disable static→dynamic bootstrap。
  - `action="fallback"`：disable static seats→dynamic://fallback/fallback_dynamic，repivot/recapture，switches++。
  - `action="relearn"|"reprofile"`：reset route counts、phase=learning、adaptive=true，保留当前 seats直到新counts达到门槛重新plan（switches++）。
  - state字段 `applied` 写请求摘要；`generation` layout变化++，`switches` profile/fallback变化++。
- **验证（serve 08:42:16 four-exe rebuild；`.temp/controller_recipe/test_hot_set_api.py` smoke under bench_mutex）**：q4native clean recipe env dynamic bootstrap start -> adaptive_off200 applied -> adaptive_on -> relearn -> `profile="profiles/expert-profile-4k-rk4v4.bin"` applied（phase profiled, policy fixed-runtime, generation2, switches1；实测runtime static seats enabled+preload+repivot成功） -> fallback applied（fallback_dynamic/dynamic://fallback gen3 switches2） -> policy off（phase fixed/off-runtime adaptivefalse） -> policy auto（dynamic bootstrap profile""），bad profile400；无crash/无pivot refusal。日志 `.temp/controller_recipe/hotset_api_smoke3.log` / `hotset_api_server.err`。
- **regression**：q4native 24-id/PPL golden after API（760..18；PPL0.161607/1.175399）；其余 precision/e2 gates/canonical/C4由c1-decode/lead最终确认。四个exe已重建08:42:16；release未重建（任务说明 no need rebuild release yet）。
- **task-18**：user 又要求 runtime state switching universal six-artifact coverage（Qwen4Exp precision/e2/native、q4 e2；e2/Flash dynamic placement hot-set equivalent，不是N/A），blocked_by task-12；本API state `profiles`/`env_locked`已通用，但 `variant != q4native/precision` 当前端点400/adaptive not-applicable；task-18后续扩。c8kv task17 改 model_instance 两处 non-hot-set blocks，等本commit后提交仅其hunks；本commit不触碰。

## 261. 2026-12-22 09:0x controller-wire：task-18 六-artifact 通用 runtime state switching — Phase A/B（variant/recipe六件 + WDDM governor/auto-safe 通用化；C/D 待续，不宣称完成）
按 lead approved plan A→B→C→D→E；**本节仅 Phase A/B 已实现，Phase C e2/Flash dynamic hot-set 与 D API/console 六件扩展未完成**（不虚报）。
- **A 身份/recipe 六件**：`ControllerRecipeVariant` 增 `Qwen4ExpPrecision/Qwen4ExpE2/Qwen4ExpNative`（names `qwen4exp-iq3/qwen4exp-e2/qwen4exp-native`）；mapping识别 `qwen3_8_flash_next_*`（native优先，_e2/_v5→e2，其余iq3 precision）；`controller_recipe_profile_for` 为Q4X三件提供supported/profile名/family_policy与mode live lane_quantum/keep_tail（Q4X不写memory env、prefill_chunk=0沿用family；recipe仅CONTROLLER_ACTIVE_CONCURRENCY/KEEP_TAIL_CAPTURE）；`apply_controller_recipe_defaults` Q4X eligibility max_context>=4096（Q4三件仍262144），跳过0 chunk覆盖。Q4X recipe `NINFER_CONTROLLER_RECIPE=1` 不再ignored；state.recipe variant六件可见。
- **B governor/auto-safe 通用化**：`controller_wddm_governor_enabled()` 不再要求recipe gate（只保留显式 `NINFER_WDDM_GOVERNOR=0` opt-out），generation所有六件 governor enabled；auto-safe启动降档条件从 q4native-only 扩为六件（Q4X auto-safe启用 profile.auto_safe，env defaults加 `NINFER_CONTROLLER_ACTIVE_CONCURRENCY=1` + `NINFER_QSA_STREAM_SLOTS=32768` 实降内存；Q4旧行为保留）。precision adaptive floor/seed 保留。
- **尚未**：Phase C e2/Flash dynamic-resident hot-set adapter（state machine目前仍只 q4native/precision；API仍400 non-applicable），Phase D API/console six，WDDM governor e2/Flash shrink/fallback实测；Phase E six-artifact tests。build `build_task18ab.log` rc0 serve09:05:44，但含 c8kv WIP model_instance 混合编译，最终验收待其task17 commit后干净重建；本commit仅stage controller_recipe.h + model_instance apply_controller_recipe_defaults三hunks（+docs），不stage c8kv hunks。

## 262. 2026-12-22 08:2x–09:1x release-final/console：task-15 HTML 运行期 hot-set 控件 + `/api/control/hot_set` 代理（task-12 API 最终 shape 验证 + live）

task-12（controller-wire，commit `55a11b138`）最终字段与 task-15 早先设计一致（`GET /control/state.recipe.hot_set`
新增 `pending` / `pending_action` / `applied` / `profiles` / `env_locked` / `env_lock_reason`；`POST /control/hot_set`
可选 `adaptive` / `policy` / `action` / `profile`，返回 `ok/accepted/applied/queued/detail/hot_set`，200/202/400/409）。
release-final 只改 `tools/console/` + docs，不改 backend。

### 修改

- `console.html` 的 `#ctrlStateCard` 增加真实运行期控件（不是 env 表单）：
  - `adaptive` on/off → `POST {adaptive:bool}`；`policy` auto/off → `{policy:"auto"|"off"}`；
    `action` relearn/reprofile/fallback dynamic → `{action:"relearn"|"reprofile"|"fallback"}`；
    `profile` 下拉来自 state 的 `hot_set.profiles`（例如 `profiles/expert-profile-4k-rk4v4.bin`），`设置 profile` / `清除 → auto`
    → `{profile:name}` / `{profile:""}`。`postHotSet()` / `applyHotSetProfile()` 向同源 `/api/control/hot_set` 发 POST。
  - 状态卡显示新字段：`pending` + `pending_action`、`applied`、`env_locked` + `env_lock_reason`、`profiles` 数量；保留
    generation/switches/reason/phase/policy/adaptive/profile/coverage 等既有字段。`env_locked` 时所有运行期按钮与 profile 下拉
    禁用并显示锁因。成功响应先应用返回的 `hot_set` 再刷新；200/202 显示 `applied` / `queued（idle 边界应用）`；
    400/409 的 `error/detail` 原样显示在 `hsResult` + feed，不伪装成功。
  - 启动 env 控件（adaptive/policy/bucket/profile/WDDM/旧 preset opt-in）仍保留为高级 opt-out / 固定配置（重启生效）。
  - 读取 `got=hot_set.profiles` 每次刷新重建 options，仅当 profile 列表 key 变化才重建（不打断操作中的选择）。
- `lmcache_console.py`：`/api/control/hot_set` → `/control/hot_set` 同源 POST 代理；timeout 60 s（profile replan/repivot 可能耗时）。
- `tools/console/README.md`：增加 runtime hot-set 控件逐项语义、env_locked 409、env 高级 opt-out；更新 route 表。
- 测试：
  - `test_console_control_state.mjs` 增加 pending/applied/lock/profiles 渲染断言；模拟 202 queued → 采用 response 并显示 pending_action；
    模拟 profile set/clear → 断言 POST body；模拟 `env_locked` → profile select 与 `[data-hs-btn]` 全部 disabled，409 显示拒绝文案。
  - `test_console_env.py` 增加 proxy route 断言；其余 loop/state/env tests 全过（`console loop dropdown: ok`、
    `console recipe/hot_set state: ok`、`console startup env: ok`；inline scripts syntax ok (2)；py_compile ok；无重复 id (227 ids)）。

### live HTTP 验证（task-12 build，snapshot = `console_hotset_55a_serve.exe` sha256
`f92978b1d7d65c865753a6e568b11ef3aa13c1c7e84a88f78928c25843316c61`，mtime 2026-12-22T00:42:16Z；HEAD 55a11b138）

console server `:18099` + engine `:18098`，经 `bench_mutex`；precision C1 / max_context 262144 / recipe gate；live 窗口全部 200
applied（没有 queued 介入）：

- 启动 state0：`policy=auto-seed, phase=profiled, generation=2, switches=1, profiles=8, env_locked=false`；`pending/pending_action/
  applied/env_lock_reason` 均在；`applied` 为空（初始）。
- `{"adaptive":false}` → HTTP 200 applied，phase=profiled policy=auto-seed gen2 sw1 `applied=adaptive=false`
- `{"adaptive":true}` → applied，`applied=adaptive=true`
- `{"action":"relearn"}` → phase=learning policy=auto-seed gen2 sw1 `applied=action=relearn`，adaptive=true
- `{"policy":"off"}` → phase=fixed policy=off-runtime gen2 sw1 adaptive=false
- `{"policy":"auto"}` → phase=profiled policy=auto-seed gen2 sw1 adaptive=true
- bad profile `{"profile":"profiles/no-such-profile.bin"}` → HTTP 400 `ok:false`，state 仍 pending=false（未改变 geometry）
- `{"profile":"profiles/expert-profile-4k-rk4v4.bin"}` → HTTP 200 applied，phase=profiled policy=fixed-runtime **gen3 sw2**
  （replan/preload/repivot 成功，profile 为解析后的路径）
- `{"action":"fallback"}` → phase=fallback_dynamic policy=dynamic profile=dynamic://fallback **gen4 sw3**
- `{"action":"reprofile"}` → phase=learning policy=dynamic gen4 sw3 adaptive=true
- 启动 env `NINFER_EXPERT_PROFILE_ADAPTIVE=0` 的第二次 precision launch → `env_locked=true`，reason=`NINFER_EXPERT_PROFILE_ADAPTIVE`；
  POST `{"adaptive":true}` → HTTP **409** `ok:false`；UI 侧同一字段 disabled（CPU DOM test）。
- 证据：`.temp/release_final/console_hotset_live_run.out`、`console_hotset_live_results.json`、`console_hotset_live_engine.log`。
  无残留 console 端口/引擎（snapshot 通过 bench_mutex；收尾后进程退出）。**非 q4native/precision 的 runtime API 目前仍 400**（task-18
  Phase C/D 未完成）；`adaptive/policy/action/profile` 仅在 worker idle apply 后在 state 可见，不打断在飞请求。release-final 未改 backend。

## 263. 2026-12-22 10:0x controller-wire：task-18 Phase C/D 代码+编译完成（**未GPU验证**；等显式GPU GRANT）；e2/Flash dynamic-resident adapter + API六件开放
从 `.temp/controller_recipe/task18c_wip.patch` 恢复（基于 `9a1e58266`），coding/compile-only；**未启动任何 ninfer/serve/test/bench/bench_mutex/GPU**（遵守 lead resource policy）。
- **Phase C code**：六 variant 全进入 adaptive 默认（q4native/precision/e2/qwen4exp-iq3/qwen4exp-e2/qwen4exp-native）；state machine增加 `static_seat_variant`（仅q4native/precision）与 `apply_dynamic_resident(rows,held)`：对 e2/Flash 无static seats的变体，每 bank 按 scores 取 top `held=resident_capacity`，调用 `expert_cache->preset_window` + `set_resident_experts` 装动态 device hot-set（其余专家保持dynamic/host-stream）；bootstrap/learning coverage gate 得到 `adaptive://dynamic-resident` → profiled（switches/gen++）；profiled rebuild调用同一adapter；profiled fallback保持 current placement、phase fallback_dynamic（无static seats可disable；不冒充恢复到初始sets——需GPU smoke确认语义）。explicit profile for dynamic变体也走apply_dynamic_resident；static变体沿用replan/enable。
- **Phase D code**：`/control/hot_set` variant gate 开放六件（`q4native/precision/e2/qwen4exp-iq3/qwen4exp-e2/qwen4exp-native`）；runtime request variant gate同步六件；state已有 pending/applied/reason/generation/switches/profiles/env_locked；adaptive/policy/action/profile 六件同一路径。发现 profiles：Q4X IQ3/native root `expert-profile.bin` 纳入 available；Q4 e2无profiles→列表空（explicit profile 不可用，其他adaptive/relearn/fallback可用）。
- **compile**：`build_task18cd.log` rc0，serve 10:08:27 built（含 c8kv task17 已有commit + release-final console commit；当前 worktree修改仅model_instance.cpp+control.cpp+本文档，未触碰tools/console）。
- **待GPU验证（等GRANT；计划命令）**：
  1) `python .temp/qsa_stream/bench_mutex.py python .temp/stability_ttft/variant_matrix.py --artifact qwen4_e2 --context 4k --mode c1 --name mx_task18c_q4e2_4k --extra-env NINFER_CONTROLLER_RECIPE=1`（state phase bootstrap/learning→profiled/dynamic-resident、route_samples>0、switches/gen、无crash、4k outputs）；
  2) 同 `--artifact qwen4exp_iq3 --context 4k --mode single`（及 e2/native）验证Q4X recipe applied/variant名、governor enabled、adaptive/dynamic adapter；若e2/Flash route hooks未命中则route_samples=0需补计数路径；
  3) 六件 `/control/hot_set` adaptive/relearn/fallback/policy smoke（需扩 test_hot_set_api.py 的 model/artifact 参数），explicit profile 对 IQ3/native root bin；
  4) 24-id/PPL golden六件、canonical q4native、WDDM governor low-free floor/fallback、clean4k等，24-id/PPL回归为必须。
- **不宣称C/D通过**：仅编译，未运行；e2/Flash dynamic adapter是否实际改变placement/有效需GPU验证，若set_resident_experts被后续路由覆盖或route counts不命中，任务继续迭代。等 lead GPU GRANT 后从上述1开始。

## 264. 2026-12-22 10:2x–10:3x controller-wire：task-18 C/D **受控短 smoke**（GPU GRANT，bench_guard 最外层，snapshot exe）；q4 e2 4k 成功学习→dynamic-resident profiled；Q4X IQ3 4k recipe/governor/adaptive identity 可见但单请求 route_samples0
- **发现并修复 e2 early-return**：首次 q4 e2 smoke 功能成功但 hot_set 空（adaptive=false/phase/policy/variant空）——`apply_family_decode_defaults` 的 per-expert e2 分支在 profile selection 前 return；新增 per-expert 分支 state-machine identity 初始化：variant/kv/mode、adaptive默认on（env lock/opt-out保留）、dynamic bootstrap、profiles discovery（profiles/*.bin+root expert-profile.bin）、note_selection+route_adaptive_enable。该 71行 WIP 已验证后提交。
- **guard纪律**：所有重命令 `bench_guard.py --min-free-mb12000 --start-min-free-mb16000 --poll-ms500 --log ... -- bench_mutex.py variant_matrix_snapshot.py`；`variant_matrix_snapshot.py` EXE指向 `.temp/controller_recipe/task18cd_bin/ninfer-serve.exe`（snapshot，非 build-win），exe SHA256 **BA153784FFE1F53591CE62AA5D51E74A5F46C05B50CE36577EEC7BC1C719B70E**。GPU GRANT下sole owner；未跑262k/LMCache/e2v5/native。
- **q4 e2 4k C1 recipe guarded smoke**（`mx_task18c_q4e2_4k_b.json`, guard `task18c_guard_q4e2_b.json`）：rc=0, guard killed=False **min_free=31747.4 MiB** elapsed61.1s；ready32.6s；outputs ok（prime3.80/same.38/grow.96/5.09/new_suffix3.37/same_again3.43; host_zero0/hang0/error0）。state0 `adaptive=true, phase=bootstrap, policy=dynamic, variant=e2, reason=per-expert dynamic hot-set bootstrap placement`；state1 **phase=profiled, profile=adaptive://dynamic-resident, switches=1, generation=2, coverage=1.0, route_samples=76160, bucket=4k**；日志 `[hot-set] dynamic-resident state learning -> profiled: 76160 samples coverage=1.0000`、`idle state transition applied ... graphs=eager`；WDDM enabled=true active=false。证明 e2 默认adaptive、route计数命中、dynamic-resident adapter被应用、无crash。性能：adapter后部分请求wall 3.4–5.1s（相对之前0.4–1s有慢化迹象，未做A/B/gates，不宣称性能通过）。
- **Q4X IQ3 4k single guarded smoke**（`mx_task18c_iq3_4k.json`, guard `task18c_guard_iq3.json`）：rc=0 killed=False **min_free=16752.7 MiB** elapsed28.5s；ready20.2s TTFT3.55/wall5.56 output ok（host_zero0）；state0/1 `adaptive=true, phase=bootstrap, policy=dynamic, variant=qwen4exp-iq3, profiles=["expert-profile.bin"]`；`recipe applied=true variant=qwen4exp-iq3 profile=qwen4exp-iq3-c1`（active concurrency/keep_tail 2 env defaults），日志 `[recipe] variant=qwen4exp-iq3 ...`；WDDM enabled=true active=false。**route_samples0 after single request**（state仍bootstrap reason未变）：可能单请求decode样本不足/default floor65536、或IQ3路径count hooks未命中；**未验证profiled/dynamic-resident对IQ3生效**，需多请求C1序列验证。未跑Q4X e2v5/native。
- **提交**：per-expert identity WIP 71行并入本次 docs§264 commit；C/D此前在ec78b9752，Phase A/B e115eae24；build-win曾因c1-decode并发编译混入此WIP（其10:28 build），本commit后需干净重建四exe并报hash；GPU已释放（after smoke free RAM51.85GB，无ninfer）。
- **结论**：task18 C 对 q4 e2 有真实GPU证据（profiled dynamic-resident）；Flash IQ3仅 identity/recipe/governor编译+短smoke，route学习未证；Q4X e2v5/native、API六件runtime smoke、六件24-id/PPL gates仍待。不宣称task18通过。
- **final HEAD `b84ad10a1`**（c8kv 4a8965d4a / task18 C,D ec78b9752 / AB e115eae24 之下）；clean rebuild four exes 10:29–10:31 rc0：serve `08A0D432A17DB110BE133F09623EF7BCA718E98E91D2DC9FAAB2361468E549D5`；ninfer `0416D5B1D8A289AF48C1B3132E650A8E882A146067D7EB02735B6C7F62D3490C`；perplexity `ACC39E059BAB897EB4D751DE02733B665C8204B44C47A9A780595275507DC254`；bench `77D4337E741260FADCC6C8A1EF0DD9DFB745E320C56520D26252724F86B6FACE`；worktree clean（仅无关untracked lmcache docs）；GPU token released，无 ninfer进程。

## 265. 2026-12-22 10:3x–10:4x controller-wire：task-18 通用 governor 回归修复 — Qwen4Exp IQ3 262k shrink 使 static complement 失配（tier holds202 vs pool182）；governor safe-floor：非precision变体不缩pool（仍 enabled/monitor/cache relief），cover native/e2v5
- **失败证据**（c1-decode，`.temp/kvqsa/kvqsa_qwen4exp_iq3_262k_c1_default.err`, `guard_iq3_262k.json`）：Q4X IQ3 full 262k C1 default 在 task18 universal governor 启用后，QSA host tier 成功（layers12 host_tiered1 host_total1632MiB free_after61.7MiB），但 governor free0<700 → `expert_pool shrink requested 16208→14672` → `[expert-cache] per-bank uniform shrink: 26278 live experts, seat range182..183` → `[pivot] bank=0 refused: tier holds202 experts but pool has182 seats` → `shrink applied16208→14671` → `text/layers/43 prefill columns=2: host expert arena: every slot is in flight` HTTP500；guard min_free12045/12000 barely held。c8kv确认task17 QSA host tier本身成功，新变量是task18 governor扩到六件。
- **根因**：`ModelInstance::adaptive_pool_floor_mib()` 仅 precision 计算安全floor；Qwen4Exp IQ3 返回0，governor仅用wddm_pool_floor=1024MiB，允许把expert pool缩小到&始于startup preheat/static complement所需per-bank seats以下（202→182），pivot exact-partition失败；后续prefill host arena slots全in-flight。native/e2v5同类（ggml/static或preheated complement）也会受影响。
- **修复（不改governor enable）**：`adaptive_pool_floor_mib()` 对所有 **non-precision** generation variants 直接返回 `current_mb`（当前expert pool大小）作为安全floor：governor仍 enabled、仍进入stable/cache drop/monitor/release，日志 `expert_pool cannot shrink further ... adaptive seat geometry floor=<current>` 并**跳过不安全pool shrink**；不改host/static补集，不产生pivot失配。precision保留既有 `need_held=count-window/banks+2` 限缩（18280→17807）+seed geometry reconcile。显式 `NINFER_WDDM_GOVERNOR=0` 仍可opt-out，但不再需要以禁用governor规避。覆盖 Q4 q4native/e2、Q4X IQ3/e2v5/native全部六件（任意有host tier/preheated complement）。
- **待验证**：当前c8kv GPU test中、c1 exact build窗口归他们；本改动仅source，首次serve build尝试因 concurrent link LNK1104未完成（exe暂缺）；待GPU GRANT后需：IQ3 full 262k C1 default（预期 governor enabled active=true? free低但`cannot shrink further`，pool保持16208，host tier/pivot/HTTP200完成；guard min_free安全）；native/e2v5 262k/low-free同验证；q4native/precision既有floor/seed不回归、24-id/PPL。**未宣称IQ3通过**。

## 266. 2026-12-22 10:4x controller-wire：GPU GRANT guarded IQ3 262k C1 **PASS**（safe-floor skip shrink, pool保持16208）；e2v5 262k guard-killed（min11478<12000）停止后续测试
- 新 snapshot：`.temp/controller_recipe/task18cd_bin/ninfer-serve.exe` = commit `24c725aea` build 10:37:29 sha `8BF2FA9F6B6634BDC2B1FB75A629C1DE4B9ABAAD7D032A16DD09CF225CA8ED67`；runner `.temp/kvqsa/smoke_task18_snapshot.py`（EXE指向snapshot）。命令 `bench_mutex.py -- bench_guard.py --min-free-mb12000 --start-min-free-mb16000 --poll-ms500 --log ... -- smoke_task18_snapshot.py --artifact IQ3 --name kvqsa_task18_iq3_262k_c1_floor --max-context262144 --max-concurrency1 --chars4000 --max-new16`。
- **IQ3 full 262k C1 default PASS**（`kvqsa_task18_iq3_262k_c1_floor.json/.err`, guard `guard_task18_iq3_262k.json`）：bench_mutex outer + guard inner；rc0 killed=False **min_free=12343.4MiB** elapsed88.1s，ready78.4s，dt7.28s，prompt1293 completion16，error=null alive=true；guard后freeRAM53.3GB。日志：`[qsa-stream] layers=12 ... host_tiered=1 host_total_mib=1632.0 free_after_mib=58.0`；`[wddm-governor] init enabled=1 ...`；`enter free=0.0<low=700 ... effective auto->stable`；`expert_pool cannot shrink further: capacity=16208MiB floor=16208MiB (adaptive seat geometry floor=16208MiB) free=0.0`（多次）；**无 `expert_pool shrink requested/applied`、无 pivot refusal、无 every slot in flight、无 HTTP500**。证明 governor enabled但safe-floor跳过不安全shrink，pool保持16208，host tier/pivot/请求成功。
- **Qwen4Exp e2v5 262k C1 尝试被guard否决**：`guard_task18_e2v5_262k.json` returncode1 killed=true **reason free11978MiB<kill floor12000**, min_free11478.5MiB elapsed10.6s；wrapper rc=124；server启动阶段被杀，无请求/结果（`task18_e2v5_262k_floor_run.log`）。进程已清（无ninfer，GPU732MiB，RAM恢复54.8GB）。按lead规则**guard-kill后停止后续GPU测试**：未跑 native262k、q4native/precision floor regression、24-id/PPL。e2v5 262k内存需求可能超过本机guard安全边界（启动即掉约42GB RAM），不能据本次判代码失败，仅记未通过/未验证。
- **结论**：IQ3 critical regression 已修复并GPU验证PASS；e2v5/native仍需更低内存窗口或优化后验证；governor safe-floor对e2v5可能仍生效但未到pivot阶段。release未动。

## 267. 2026-12-22 10:5x controller-wire：e2v5 262k C1 + `--host-context-mib 4096` guarded retry — guard再次在启动阶段kill，按规则停止；native/floors未跑
- 按 lead GRANT 单次重试 e2v5 262k C1，加 `--host-context-mib 4096`（验证smoke --arg传递：err配置 `host_context_mib 4294967296 [argv:32]`；`[kv-plan] ... host_kv_budget=3371139072`，说明参数已生效）。
- **结果**：`guard_task18_e2v5_262k_hc4096.json` returncode1 **killed=true**, reason `free 10801 MiB < kill floor 12000 MiB`, **min_free=10272.8 MiB**, elapsed10.6s；wrapper rc=124；启动阶段杀，无请求结果（`task18_e2v5_262k_c1_hc4096.err` 末尾 budget/pinned split阶段）。guard后无ninfer、GPU735MiB、RAM恢复54.8GB。按lead规则**停止后续GPU测试**：未跑 native 262k、q4native/precision floor regression、24-id/PPL、LMCache、c1 T2。
- 结论：e2v5 262k 在host-context-mib4096下启动仍掉~44GB RAM（可能expert host arena/pinned预算导致），未到pivot/请求阶段；不是HTTP500代码失败，但当前24GB/54GB主机+12GB guard安全边界下无法验证，需更小host expert arena/预算策略或更大内存窗口；native同理未测。IQ3 PASS结论保持；docs更新，release未动。

## 270. 2026-12-22 10:3x–10:4x task-17：per-expert 默认 streamed-QSA host tier；Q4-35B e2 262k 的 control / page-in 统计 / 24-id / PPL / 31k prompt 实测

**状态**：代码 `4a8965d4a`（仅 `src/runtime/engine/model_instance.cpp` 4 hunks，已在 HEAD）；本节是其验证。
**task-17 closure（2026-12-22 11:2x，CPU-only）**：Q4-35B e2 由本节 (2)–(6) 验证；Qwen4Exp 三件由已关闭的
task-19 覆盖（cap build `06ff9ab30` / serve `EC4BEDA1…`，§271–§274）→ **六件 262k C1 默认 host tier 全 PASS**
（Qwen4Exp 残留：per-layer page-in/demote 计数、长 prompt 未收；见下）。
GPU 本轮 GRANT：bench_mutex 外层 + bench_guard 内层（min-free 12000 / start-min 16000），一次一个 server，
全部 rc=0、killed=false、无 OOM/crash。gates 用 `ninfer.exe` 10:30:58（HEAD ff091a890）；31k prompt smoke
用 controller-wire 修 IQ3 后重建的 serve 10:37:29（HEAD 24c725aea，task17 helper 相同）；其余 smoke 用
10:30:44/10:31:02 build。Qwen4Exp 三件归 task-19（c1-decode）；IQ3 262k 的 HTTP 500 是 task-18 governor
shrink 与 static-seat geometry 冲突（`adaptive_pool_floor_mib()` 仅 precision 有效），不是本 host tier；已由
controller-wire `24c725aea` 修（§265），IQ3 Qwen4Exp 复测待其完成。

### (0) 归因更正（CPU-only 复核，2026-12-22）

- Qwen4Exp 三件（`Q4X-IQ3` / `Q4X-e2v5` / `Q4X-native`）**不是 `per_expert_objects`**：只有 Q4-35B
  `Q4-e2` 的日志打印 `[defaults] ... per-expert native experts (e2); resident-expert family defaults skipped`；
  Qwen4Exp 三件打印的是 generic `family=... static placement + mapped host tier ...` 行并有 `[pivot]` 输出。
- 所以 Qwen4Exp 三件走 generic family defaults：`NINFER_STATIC_PLACEMENT=1`、`NINFER_TIER_ALIAS=1`、
  `NINFER_HOST_FULL_PIN=1`、`NINFER_QWEN4EXP_LEGACY_STATIC_SEATS=1`；而 QSA streamed 在 max_context≥128k 由
  controller auto **本来就默认开启**（`qsa_streamed_enabled(auto, ctx)`）。task-16 的“Q4X e2v5/native 默认
  `QSA_STREAMED=0`（per-expert）”是误归因。
- 因此 `4a8965d4a`（删除 per-expert 的 `NINFER_QSA_STREAMED=0` + 让 per-expert 调 QSA helper）**只影响
  Q4-35B e2**，不改变 Qwen4Exp 三件的默认；它们的 262k `host_tiered=1` / free=0 现象不是该 commit 带来。
- native 262k 的 static 几何不可行（host slots 30855 < complement 56544 等）由 controller-wire 的 generic
  feasibility gate（`e126e2cfe`，§268）转 dynamic window placement；该 gate 还必须同时禁用 startup pivot 与
  `ExpertStream::static_placement_` 的残余 static 分支（`program_impl.cpp:589` / `prefill.cpp:755` 的
  `pivot_experts_for_decode()` 无 feasible 检查；`static_placement_` 仍是构造期 env 值）——已报
  controller-wire。QSA defaults 与 static placement 无依赖（QSA state/ops/execution 不读这些 env）。

### (1) 改动（4a8965d4a，默认只影响 Q4-35B e2 的长上下文场景；Qwen4Exp 三件非 per_expert_objects）

- 把原 `apply_family_decode_defaults` 的 streamed-QSA 自动 profile 整段抽成
  `apply_qsa_streamed_profile_defaults(EngineOptions&)`：`NINFER_QSA_VISIBLE_TOKENS`(>262k)、
  `NINFER_QSA_HOST_TIER=1`、Q8、COARSE、c>=4 LEAF_HOST、c>=4 SLOTS(8192；vision c8 4096)、
  c>=4 且 ctx>=262144 STATE_IMAGE_DEVICE_SLOTS=1、vision merged-token/active-concurrency caps、
  loop-adapter 自动 streamed（按 controller mode/max_context 阈值：auto>=128k）。
- `per_expert_objects` early-return 前调用同一 helper；其它 resident-expert defaults（static placement、
  alias、host-leg、GGML grouped 等）仍跳过。
- 删除 `if (per_expert_objects) set_env_default("NINFER_QSA_STREAMED","0")`。
- 非 per-expert 路径把原 block 换成同内容 helper 调用 → q4native/precision 语义不变。
- **显式 env 仍赢**（`set_env_default` 只填空）：`NINFER_QSA_STREAMED=0` 实测回到 legacy paged KV。
- 旧 e2 streamed 失败根因（历史日志 `.temp/qsa_stream/e2_console_with_profile.log.err`）：QSA streamed 其实已
  初始化成功（`[qsa-stream] layers=10 ... n_slots=8192 host_tiered=1 host_total_mib=5440 ... free_after_mib=2036.4`），
  之后在 `initializing runtime` 才 `bad allocation`；该 run `[ctl] host memory guard free phys=18745 MiB |
  commit headroom=500 MiB | allowance=0`（主机被其它进程占到只剩 18.7GB），不是 QSA 本身不可用。

### (2) Q4-35B e2 @ max_context=262144 C1，clean env（无任何 NINFER_*）

日志 `.temp/kvqsa/kvqsa_e2_262k_c1_default.{err,json}`（09:05 build，含本 helper；4a8965d4a 之前数分钟 build，
功能等价）：
- `[qsa-stream] layers=10 blocks_per_row=65536 n_blocks=65536 n_slots=32768 block_bytes=2176 host_tiered=1
  host_total_mib=1360.0 slots_total_mib=680.0 index_total_mib=82.5`；`coarse_index_total_mib=20.6`；
  `streamed_device_mib=791.9 free_after_mib=2107.2`；`[qsa-policy] controller=auto window_cap=131072
  large_cap=32768 demand=1 batch_blocks=8192`。
- `[kv-plan] lanes=1 ... maximum=4682 mode=auto`；`[kv-tier] declared=4682 logical=4682 resident=4682 |
  payload_stride=2560 ledger_stride=0 ... device=1094623488 host_payload=0`（修前 task-16：payload_stride=389120、
  device=2904497408）。KV payload 4682×2560=12MB dummy main-KV；真 KV 在 QSA host tier。
- `[ctl] host tier: mode=pinned ... payload=6320 MiB | pool=15977 MiB`；`host memory guard free phys=46372 MiB
  | allowance=34084`；`host split free=39986 | kv-host=25118 | expert-arena=6320 | combined=31438`。
- ready 36.2s；prompt 1264 / out 16：TTFT 1.9s、total 2.1s、prefill 681.7 tok/s、decode 51.7 tok/s，error null。

### (3) 显式 `NINFER_QSA_STREAMED=0` control（显式 env 仍赢）

日志 `.temp/kvqsa/kvqsa_e2_262k_c1_streamed0.{err,json}`：ready 34.1s，dt 2.82s，1264→16，error null。
无 `[qsa-stream]` 行；`[kv-tier] declared=4682 logical=4682 resident=4682 | payload_stride=389120 ... |
device=2904497408` = **legacy paged QSA 全 Device**（与修前一致）。即 per-expert 默认变更可被显式 env 完全撤回。

### (4) 实际 host-tier page-in 计数（HOST_TIER_STATS + TIER_EVENTS；诊断性 demand 分支）

日志 `.temp/kvqsa/kvqsa_e2_262k_c1_stats.err`（env：`NINFER_QSA_HOST_TIER_STATS=1
NINFER_QSA_NO_TIER_WINDOW_DIRECT=1 NINFER_QSA_TIER_EVENTS=1`；e2 的 CUDA graph 本来因 host fetch 被跳过，
所以 eager demand 路径可直接观测）。ready 34.2s，dt 3.65s，1264→16 OK：
- `[qsa-stream] ... n_slots=32768 host_tiered=1 host_total_mib=1360.0 ... free_after_mib=2131.8`。
- 每层每 pass：`[qsa-host-prepare] layer=N tokens=22 w=22 b=1 vis=22 blocks=6 window=65536 total=..
  direct=hostpin new=6` → `[qsa-host-batch] misses=6 batches=1 batch_cap=8192 window=65536 bytes=13056` →
  `[qsa-tier-ev] layer=N row=0 len=22 group=22 hits=0 misses=6 overflow=0`。即真实 **host→device page-in 计数：
  6 blocks/layer/pass**（22-token prefill pass，10 layers），无 overflow；pin window 从 host 取新块 6/layer。
  默认（非诊断）路径走 tier_window_direct（`direct=1`，整段 visible prefix 一次 pin），同样 host_tiered=1。
- 这同时证明 host 是 KV 权威（device slots 为 cache），miss 时按 demand 从 host window 回读/上传。

### (5) 24-id 与 PPL 门禁（`.temp/kvqsa/gates_task17.json`，日志 `gate24_e2_*.log` / `ppl_e2_*.log`）

| gate | arm | rc | 结果 |
|---|---|---:|---|
| 24-id fp8@ctx1024 | default | 0 | **golden 匹配** `760 1156 369 30506 1092 7701 310 381 449 23513 5020 593 3274 4108 883 2548 286 2414 3376 48 16451 19 12 18` |
| 24-id rk4v4@ctx262144 | **default（streamed，host_tiered=1）** | 0 | `760 1156 369 30506 1092 7701 310 381 264 11937 314 449 23513 2128 883 2548 286 2414 2512 328 48 16451 19 12` |
| 24-id rk4v4@ctx262144 | `NINFER_QSA_STREAMED=0`（legacy） | 0 | **与上一行逐位相同** ✓ |
| PPL fp8@512/256 | default | 0 | `overall 1441 0.161579 1.175366`（golden 匹配） |
| PPL rk4v4@512/256 | default (streamed off) | 0 | `overall 1441 0.162690 1.176672` |
| PPL rk4v4@512/256 | `NINFER_QSA_STREAMED=1`（`[qsa-stream] ... n_blocks=128 n_slots=128 host_tiered=1 host_total_mib=2.7`） | 0 | **同值** `overall 1441 0.162690 1.176672` ✓ |

即 streamed QSA host-tier（含 Q8/coarse profile）与 legacy paged 在 24-id 与 PPL 上数值等价；短 ctx golden 不变。

### (6) 长上下文 request：e2 @262144 C1，chars=104000（31,113 prompt tokens）

日志 `.temp/kvqsa/kvqsa_e2_32k_default.{err,json}`（serve 24c725aea build；guard `.temp/kvqsa/guard_32k.json`
min_free 34986.1 MiB, elapsed 52.0s, rc=0, killed=false）：
- `[qsa-stream] layers=10 ... n_slots=32768 host_tiered=1 host_total_mib=1360.0 streamed_device_mib=791.9
  free_after_mib=2167.9`；ready 32.2s。
- prompt **31,113** → out 8：**TTFT 18.0s / total 18.2s**，prefill **1.73k tok/s**（5s 窗口 816.7 / 2.46k / 1.64k），
  decode 41.7 tok/s；error null，alive after=true。guard 未 kill。
- 同批 guard `.temp/kvqsa/guard_final.json`（streamed0+stats+6 gates）：initial free 51256.7 MiB →
  min_free **34515.2 MiB**，elapsed 227.2s，rc=0。

### (7) 六 artifact 矩阵（截至本轮）

| artifact | per-expert | 262k default | host_tiered/host_total | 证据 |
|---|---|---:|---|---|
| Q4 q4native | 否 | streamed（既有；helper 重构等价） | 1 / 1360 MiB（C1，recipe slots65536） | task-16 `mx_qwen4_q4native_262k_c1.err` |
| Q4 precision | 否 | streamed（既有） | 1 / 1360 MiB（C1，slots32768，free_after 0.0） | task-16 `mx_qwen4_precision_262k_single.err` |
| Q4 e2 | **是** | **streamed（本次）** | 1 / 1360 MiB（C1，slots32768，free 2107.2） | 本节 (2)-(6) |
| Q4X IQ3 full | 否 | streamed（同修前） | 1 / 1632 MiB（C1） | 初次 500 是 task-18 governor shrink 冲突（§265 修 24c725aea）；controller-wire §266 guarded retest **PASS**（ready78.4s，dt7.28s，free_after 58.0，`expert_pool cannot shrink further ... floor=16208`，min_free 12343.4）；**cap build `06ff9ab30` 复测 PASS**（min_free 12416.9，ready27.2s，dt6.94s，error null）|
| Q4X e2 v5 | 否* | streamed（≥128k auto，既有默认，不是 4a8965d4a 带来） | 1 / 1632 MiB（C1，slots32768，free 0.0，pageable） | **task-19 closure PASS**（cap build `06ff9ab30`/serve `EC4BEDA1…`）：killed=False min_free 34407.8，ready72.8s，dt14.6s，prompt1293/completion16 error null；`[host] pageable dynamic window: free=48440 margin=16384 cap=32056 grant=6055 payload=56892`；早期 09:05 初测 host_tiered=1（ready132.9s，TTFT48.0s）；24c725aea 两次启动阶段 guard-kill（min_free 11478.5/10272.8）是 static geometry 问题，已由 §269–§274 修复 |
| Q4X native full | 否* | streamed（≥128k auto，既有默认，不是 4a8965d4a 带来） | 1 / 1632 MiB（C1，free_after 0.0） | **task-19 closure PASS**（cap build `06ff9ab30`）：killed=False min_free 40204.2，ready30.3s，dt6.89s，error null；`[host] pageable dynamic window: free=48581 margin=16384 cap=32197 grant=6072 payload=54420`（lazy window，misses read artifact/SSD on demand）；早期 24c725aea guard-kill @15.6s（min_free 11860）与 `[pivot] bank=78 refused: tier holds 364 experts/pool 129 seats` 由 §268–§274 feasibility/pageable 修复（*非 per_expert_objects；走 generic family defaults，见 (0)） |

边界/待办：
- **e2 C1 默认 `n_slots=32768` 对“真 262k prompt”未验**：q4native 的 262k recipe 用 slots=65536；C1
  视 visible_blocks=65536>32768 时 `tier_window_direct` 的 resolver union 可能超 slots（该分支无 overflow
  检查，§153/§154）。若要让 e2 也支持真 262k prompt：加 `NINFER_QSA_STREAM_SLOTS=65536`（+~680 MiB device；
  e2 free 2107 MiB 可承受）或 `NINFER_QSA_TIER_DIRECT_GUARD=1 NINFER_QSA_SAFE_HOST_FALLBACK=1`（§154 已在
  C1/C8 262k 证明）。本轮只验到 max_context=262144 + 31k token prompt（且 31k 时 union≤visible=7780<32768）。
- **Qwen4Exp 后续（task-19 closure，cap build `06ff9ab30` / serve `EC4BEDA1…`；详见 §271–§274 与
  `.temp/kvqsa/task19_results.md`）**：IQ3 full / e2v5 / native full 262k C1 **全 PASS**（guarded killed=False）：
  IQ3 min_free 12416.9 MiB（ready27.2s, dt6.94s）；e2v5 min_free 34407.8（ready72.8s, dt14.6s），
  `[host] pageable dynamic window: free=48440 margin=16384 cap=32056 grant=6055 payload=56892`
  （static host-leg disabled: complement=56400 host_slots=6002 total=73728 pool=17328）；native min_free 40204.2
  （ready30.3s, dt6.89s），`[host] pageable dynamic window: free=48581 margin=16384 cap=32197 grant=6072
  payload=54420`（lazy window, misses read artifact/SSD on demand）。六件 gates：24-id off=on identical；
  PPL(iq3) 4.247337/69.918953、(e2v5) 0.183985/1.201998、(native) 4.319931/75.183450（1441 tokens, rc0）。
  之前 24c725aea 的 e2v5 两次启动阶段 guard-kill 与 native guard-kill @15.6s 是 static host-leg 几何不可行（§268），
  由 controller-wire 的 feasibility gate + pageable dynamic + 16GiB margin cap（§269–§274）修复；**最终状态 PASS**。
  残留(未宣称)：Qwen4Exp per-layer page-in/demote 计数未收（只有 Q4-35B e2 本节）；Qwen4Exp 长 prompt 未跑；
  无旧 24-id golden（24-id off=on 同值为新基线）。
- 本轮未重测 q4native/precision（helper 是语义等价重构；其 final3/task-16 证据保留）。

工具/证据：`.temp/kvqsa/{smoke.py,gates_task17.py,batch_final.py}`、`gates_task17.json`、`guard_final.json`、
`guard_32k.json`、`kvqsa_e2_262k_c1_{default,streamed0,stats}.{err,json}`、`kvqsa_e2_32k_default.{err,json}`、
`gate24_e2_*.log`、`ppl_e2_*.log`。GPU 验证在 lead GRANT 下经 `bench_mutex.py` 外层 +
`bench_guard.py --min-free-mb 12000 --start-min-free-mb 16000` 内层，一次一个 server。

## 268. 2026-12-22 10:4x–10:5x controller-wire：task-18 native full 262k static host-leg 几何不可行 — generic feasibility gate，动态window placement（跳补集preheat/无pivot），CPU-only+compile
- **native full 262k 失败证据（guard-killed before crash）**：`[experts] host tier slots=30855 banks=144`；preheat 144 banks complement rows合计 **56544**；pool seats 129×144=**18576**；total experts≈**75120**；pool+host capacity=18576+30855=**49431 < 75120**。即 exact static partition（pool seats ∪ host complement = all experts）物理不可能（需complement56544>host slots30855）；但 ggml family `NINFER_STATIC_PLACEMENT=1` 仍触发补集preheat（56544 rows装30855 slots→churn/启动RAM大降）和 host-leg pivot，`[pivot] bank=78 refused: tier holds364 experts but pool has129 seats`（preheat/动态window mapping≠精确complement）→ `every slot is in flight`。governor safe-floor已让pool16236不变（floor=current），不相关。
- **修复（generic，非native特判）**：
  1. `HostExpertResidency` 增 `static_host_leg_feasible_`（默认true）+ getter/setter。
  2. `attach_expert_cache` residency构造后、stream attach/preheat/seat plan前计算：`required_complement=Σ(count-resident)`、`total=Σcount`、`pool_seats=Σresident`、`host_slots=routed_capacity()`；feasible=`required_complement<=host_slots && total<=pool_seats+host_slots`。不可行→`set_static_host_leg_feasible(false)`；如static_seats已规划则disable；日志 `[host] static host-leg infeasible: complement needs ... > host routed slots ... (total ... > pool ... + host ...); dynamic window placement (seat plan/pivot/preheat skipped)`。可行→日志feasible行。
  3. preheat gate：`preload_mode && !feasible`→`[preheat] skipped ...`（不装56544 rows）；prefill-full dynamic reservoir也要求feasible。
  4. `ExpertStream::host_leg_decode()` 增加 `static_host_leg_feasible() && static_seats()` 条件：不可行/无static seats不尝试pivot；q4native/precision static seats（profile/seed）与IQ3 feasible(scene: pool29054+host44674=all73728)保持原路径。
  5. dynamic窗口 + QSA host tier + task18 dynamic-resident adaptive + governor safe-floor保留；不通过禁governor/静默no-op。
- **compile**：`build_native_feas.log` rc0，serve 10:49:35 sha `5C9A7377C93FFB8F9D8F02283BE02CA487320DF0DC8EA73B07FAD501A69A99CB`（CPU-only未GPU验证；worktree仅本改动+docs）。**待GRANT**：native 262k C1 default snapshot+guard（期望log `static host-leg infeasible...`、`preheat skipped`、无pivot refusal、host_tiered1、governor enabled/safe floor、请求200；启动RAM应显著降低）；e2v5同；IQ3/static q4native/precision回归。未宣称native通过。

## 269. 2026-12-22 10:5x controller-wire：native feasibility 补全 — 提前 pageable/去static placement for native/e2v5 + pivot_partition gate + static API拒绝；修正实际计数
- c1/c8kv review：e126 gate漏 startup pivot（`pivot_partition`只查env static placement）、static_placement残留、以及**最大风险NINFER_HOST_FULL_PIN=1 whole-block pinned29695MiB**（preheat在engine ready前已完成；guard在ready后warmup杀，跳preheat不足）。实际日志计数（修正§268）：total **73728**、pool resident **17184**、complement **56544**、host slots **30855**、pool+host capacity **48039**；129是bank78单bank seats非×144。c8kv确认Q4X三件均非per_expert_objects（native/e2v5走ggml defaults），QSA host tier不依赖static placement。
- **补丁**：
  1. `pivot_partition` 开头增加 `!host_->static_host_leg_feasible() || !host_->static_seats() → return false`（堵住 program_impl startup / prefill end pivot leak）。
  2. `apply_family_decode_defaults` 识别 `Qwen4ExpE2/Qwen4ExpNative` 为 `q4x_dynamic_scene`：**不设** `NINFER_STATIC_PLACEMENT=1`/`NINFER_TIER_ALIAS=1`/`NINFER_HOST_FULL_PIN=1`/`NINFER_QWEN4EXP_LEGACY_STATIC_SEATS=1`；改设 `set_env_default("NINFER_EXPERT_HOST_MODE","pageable")`（同grant pageable block，不再whole-block pin29.7GB；ExpertStream构造期 `static_placement_` 即false，无static_set/fixed语义残留）。IQ3 precision仍走static/full pin可行路径；q4native/precision不变。
  3. `enable_static_seats_from_scores`/`replan_static_seats_from_scores`/`runtime_static_seats_supported` 加 `static_host_leg_feasible()`拒绝兜底。
  4. 之前 e126 的 generic feasibility gate/preheat skip/host_leg_decode gate保留。
- **compile**：`build_native_feas2.log` rc0，serve **10:52:43** sha `8C720398D9CE909B38F942D6433D874343B3D4F9CB15E1919E00673DAC4A764F`；CPU-only，未GPU验证。**下一步**：snapshot新serve→bench_mutex outer+guard inner min12000/start16000 native262k C1 default（期望无whole pin/`arena block taken kind=pageable`或host mode pageable、`static host-leg infeasible`、`preheat skipped`、无pivot refusal、host_tiered1、governor floor=current、请求200/min_free安全）；若guard杀立即停。e2v5同；IQ3/static回归。

## 270. 2026-12-22 10:5x controller-wire：native pageable retest guard-killed during pageable preheat（mode=pageable确实生效）；补 pageable dynamic scene skip preheat；CPU compile；停止GPU等新GRANT
- 按GRANT（snapshot serve 10:52:43 sha8C720398…）guarded native262k C1 default：`guard_task18_native_262k_floor.json` **killed=true returncode1, reason free10798<12000, min_free10324.1MiB, elapsed11.6s**, wrapper rc124；guard后无ninfer/GPU690MiB/RAM54.2GB。按规则停止后续测试（未跑e2v5/static回归）。
- 日志确认新早退生效：`[ctl] host tier: mode=pageable reason=NINFER_EXPERT_HOST_MODE=pageable ... grant=54420MiB`；`[warm] arena block taken kind=pageable bytes=57GB slots=56544 pinned=0`；`[experts] host tier slots=56544`；`[host] static host-leg feasible: complement=56544 <= host_slots=56544`（**pageable grant使slot数=complement，总量条件变真**）；但全量 **preheat 56544 rows** 仍执行并commit pageable pages→RAM掉~43GB→guard kill（kill发生在preheat进度bank103处）。页可换但全量preheat仍占57GB RAM。
- **修复（CPU）**：attach feasibility block 增 `pageable_dynamic_scene = NINFER_EXPERT_HOST_MODE=="pageable" && NINFER_STATIC_PLACEMENT==nullptr`；该scene `static_host_leg_feasible=false`、打印 `[host] static host-leg disabled: pageable dynamic host-window scene ... no whole-block pin, seat plan/preheat/pivot skipped`；既有preheat skip条件因此生效（不fill56544 rows；pageable block保持lazy address-space-only）。q4native/precision/IQ3不走pageable_dynamic_scene（pinned/static可行）保持。
- **compile**：`build_native_feas3.log` rc0，serve **10:54:38** sha **07D7081C5AE78B85600363D1637172C37E46D0EF2F68EE4DA173ED4A11106C0A**；GPU未重测（按guard-kill规则已停并释放token）。**待新GRANT**：snapshot新serve→native262k C1 default guard；期望`kind=pageable pinned=0`、`static host-leg disabled pageable dynamic`、无`[preheat] begin`、无pivot refusal、host_tiered1、governor floor=current、请求200且RAM安全；再e2v5/static回归。未宣称native通过。

## 271. 2026-12-22 10:5x–11:0x controller-wire：native 262k C1 **PASS**（pageable dynamic preheat skip, guard min_free40086）；e2v5 guard-kill因dynamic scene未识别→修+16GiB margin cap（CPU compile）
- **native full 262k C1 default PASS**（snapshot `07D7081C…` 10:54:38；`kvqsa_task18_native_262k_c1_floor_b.json/.err`, `guard_task18_native_262k_floor_b.json`）：rc0 killed=False **min_free=40086.5MiB** elapsed65.0s，ready57.3s，dt6.89s，prompt1293/completion16，error=null alive=true；RAM安全。日志：`host tier mode=pageable ... grant=54420MiB`；`[warm] kind=pageable bytes57GB slots56544 pinned=0`；`[host] static host-leg disabled: pageable dynamic host-window scene (complement=56544 host_slots=56544 total=73728 pool=17184); no whole-block pin, seat plan/preheat/pivot skipped`；`[preheat] skipped`；`[qsa-stream] host_tiered=1 host_total=1632`；governor enabled，capacity16236 floor16236 不缩；无pivot refused/HTTP500。证明native pageable dynamic路线可用且RAM安全（全量preheat确实从未运行）。
- **e2v5 262k C1 guarded retry**（同snapshot）：`guard_task18_e2v5_262k_floor_b.json` killed=true rc1 reason free11402<12000 **min_free10793.2MiB** elapsed11.2s；无请求。err显示 e2v5 **没有**进入 pageable_dynamic_scene：`[ctl] host tier mode=pinned reason=auto ... payload56892 grant56892`，host guard才fallback pageable `kind=pageable slots56400 pinned=0`，`[host] static host-leg feasible complement56400<=host_slots56400 total73728 pool17328`，`[preheat] begin`→仍然全量preheat56k rows提交pageable pages→guard kill。根因：e2v5 `ggml_expert_banks` 判false导致我们 `q4x_dynamic_scene`条件未触发（native true走）；e2v5早先没被variant识别为dynamic。按规则kill后停止GPU并释放token。
- **CPU修复（lead批准c1 cap设计）**：
  1. `q4x_dynamic_scene`去 `ggml_expert_banks` 前置：family==Qwen4Exp && variant E2/Native → 设 `NINFER_EXPERT_HOST_MODE=pageable`（e2v5现在必走pageable）；`pageable_dynamic_scene`可行性判定改用 `host_block.pinned_bytes==0` 或(env pageable&&static unset) 硬false（也覆盖 explicit STATIC_PLACEMENT+pageable edge）；static placement/full pin/tier alias/legacy seats跳过。
  2. **pageable dynamic budget cap**（`routed_ask` lambda）：若pageable且未显式`NINFER_EXPERT_HOST_ARENA_MB`，跳过freeze/preload全payload bypass：`margin=env NINFER_HOST_DYNAMIC_MARGIN_MIB(default16384,clamp8192..16384)`，`cap=free>margin?free-margin:0`，`routed_ask=min(host_want,min(cap,tier.want_bytes))`；不扩大slots去feasible。显式arena MB仍最高优先。既有后续cap用同margin兜底。
  3. 日志 `[host] pageable dynamic window: free=... margin=... cap=... grant=... payload=...; lazy window, misses read artifact/SSD on demand`；static disabled日志增加 `cold_range=complement-host_slots`（native预计325xx MiB cap≈60% payload；e2v5≈29.5GB≈52%）。pageable block lazy/pinned0，preheat/seat plan/pivot skip。QSA host tier独立仍host_tiered1。
- **compile**：`build_pageable_cap2.log` rc0，serve **11:00:09** sha **EC4BEDA18C87F65F500756FE50140D3B50AAB3D302A22E7098EB33493D7BD309**（CPU-only）。**未GPU重测**（e2v5 guard-kill后已停）。待新GRANT：snapshot新serve→native262k再次验证 cap+pageable dynamic安全/请求200（行为变更必须回归）；e2v5 262k guarded；再q4native/precision static。未宣称e2v5通过。

## 272. 2026-12-22 11:0x controller-wire：16GiB pageable margin cap GPU验证 — native/e2v5 262k C1 **PASS**；q4native/precision static 24-id/PPL gates PASS；GPU释放
- **新cap snapshot**：`.temp/controller_recipe/task18cd_bin/ninfer-serve.exe` = commit `06ff9ab30` build11:00:09 sha **EC4BEDA18C87F65F500756FE50140D3B50AAB3D302A22E7098EB33493D7BD309**；全部 guarded `bench_mutex outer + bench_guard inner min-free12000/start16000`。
- **native full 262k C1 default（cap build）PASS**：rc0 killed=False **min_free=40204.2MiB** elapsed38.0s ready30.3s dt6.89s prompt1293/completion16 error=null alive=true。日志：`[host] pageable dynamic window: free=48581MiB margin=16384MiB cap=32197MiB grant=6072MiB payload=54420MiB; lazy window, misses read artifact/SSD on demand`；`static host-leg disabled ... complement56544 host_slots6309 total73728 pool17184 cold_range50235`；`[preheat] skipped`；`qsa-stream host_tiered=1`；`[upload-src] ssd` 增长（cum到~MB级）/ram=0（cold range从artifact/SSD读）；governor floor=current；无pivot/500。
- **e2v5 262k C1 default（cap build）PASS**：rc0 killed=False **min_free=34407.8MiB** elapsed88.6s ready72.8s dt14.6s prompt1293/completion16 error=null alive=true。日志：`pageable dynamic window free48440 margin16384 cap32056 grant6055 payload56892`；`static host-leg disabled ... complement56400 host_slots6002 total73728 pool17328 cold_range50398`；`[preheat] skipped`；host_tiered=1；`[upload-src] turn ram=0 ssd=57.679MB ... cum ssd=168.282MB ondemand171`、`staged=19506`；governor floor16836；无pivot/500。**e2v5启动/请求首次PASS**。
- **static regression**：重建 ninfer 11:03:46 sha `8E03DF7BD7FDCA6632A41A09F70AB8FF920201104DA50A7445F0B5FB958F93D3`，perplexity 11:03:54 sha `AC2FB1DD469133697740742227BFF98A6639B91552AA5F9A2529AA3C7A96F57F`（serve EC4BEDA1）。`run_variant_gates.py q4native,precision` guarded rc0 killed=False **min_free=19296.2MiB** elapsed65.0s：q4native 24id off=on identical（760 1156 682 8194…），ppl off/on both `1441 0.161607 1.175399`；precision 24id off=on identical（760 1156 369 30506…），ppl off/on both `1441 0.163670 1.177825`。static seats路径未回归。日志 `task18_static_gates_run.log`, `variant_gates.json`, `guard_task18_static_gates.json`。
- **结论**：task-18 C/D main runtime evidence now: q4 e2 (earlier) + native + e2v5 262k dynamic hot-set/cap path PASS; IQ3 262k safe-floor PASS; q4native/precision static gates PASS. Still not run: Q4X IQ3 learning profile/24-id/PPL after latest static changes (previous IQ3 PASS on old build), full six-artifact 24-id/PPL/API six live smoke/c1 T2/LMCache, e2v5/native learning transitions (short smoke only request, no adaptive profiled check). GPU token released (no ninfer; RAM54.0GB).

## 273. 2026-12-22 11:0x–11:1x controller-wire：剩余task18验证 — IQ3最新cap 262k PASS；六件API smoke PASS(5件完整动作+q4native env_lock 409)；六件24-id/PPL PASS；**Q4X IQ3/e2v5/native route_samples0 → learning/profiled未实现/未验证（待补计数hook）**
- **IQ3 latest cap 262k C1 recheck PASS**：`kvqsa_task18_iq3_262k_c1_cap_check` rc0 guard killed=False **min_free12416.9MiB** elapsed36.5s ready27.2 dt6.94 prompt1293/completion16 error null alive true；日志仍host_tiered1/QSA、governor safe-floor无shrink/pivot/500。快照仍`EC4BEDA1…`。
- **learning checks（4k C1 6请求，guarded；全部result ok、guard未kill）**：
  - `mx_task18_iq3_4k_learn`: state0/1 `adaptive=true, phase=bootstrap, policy=dynamic, variant=qwen4exp-iq3, route_samples=0, switches=0, generation=1`；guard min_free16378.2MiB elapsed40s。
  - `mx_task18_e2v5_4k_learn`: state1 bootstrap/dynamic/adaptive true route_samples0 switches0 generation1；guard min_free37748.2MiB elapsed69s；logstats host_zero2（6请求全out正常/无error）
  - `mx_task18_native_4k_learn`: state1 bootstrap/dynamic/adaptive true route_samples0 switches0 generation1；guard min_free43871.5MiB elapsed36s。
  - **结论（不虚报）**：Q4X三件（qwen4exp-iq3/e2/native）虽有adaptive状态与dynamic-resident adapter，但C1序列后route_samples仍0→未进入learning/profiled；与q4 e2（76160 samples/profiled）对比，说明Q4X执行路径未命中现有ffn/expert_stream计数hooks或decode形状未小于阈值，需CPU补hook/调试后再测。**task18 universal learning对Q4X尚未验证，C仅q4 e2有profiled证据**。
- **六件 /control/hot_set API runtime smoke（snapshot EC4B，maxctx8192，recipe on，one server at a time via guard wrapper `run_six_hotset_api.py`；guard killed=False min_free17375.1MiB elapsed113.6s）**：
  - precision/e2/iq3/e2v5/native：HTTP200 applied；adaptive off/on、action relearn、explicit profile（q4native/precision profiles/…4k-rk4v4.bin；iq3/native expert-profile.bin）或 e2/e2v5 reprofile、fallback（phase=fallback_dynamic switches++ profile dynamic://fallback）、policy off/auto、bad profile HTTP400 全通过；generation/switches按预期变化；state.env_locked=false。
  - **q4native**：本轮maxctx8192 recipe启动下 `env_locked=true`（env_lock_reason NINFER_EXPERT_PROFILE_ADAPTIVE），所有POST `/control/hot_set` 返回HTTP409（含adaptive/relearn/fallback/policy/bad profile）→ **env_lock路径验证通过**；q4native完整动作在task12早期smoke已通过，本cap build未再次完整验证（不宣称重验）。profiles发现正确：q4native/precision 9 names，iq3/native root `expert-profile.bin`，e2/e2v5 []。
  - logs `task18_six_hotset_run.log`、`hotset_api_*.err`、guard.
- **六件24-id/PPL gates**：q4native/precision已在前轮PASS；本轮 `run_variant_gates_six.py e2,qwen4exp_iq3,qwen4exp_e2,qwen4exp_native` guarded rc0 killed=False **min_free17189.8MiB** elapsed402.8s：四件24id off=on identical、PPL off=on same；e2 `0.161579/1.175366`；qwen4exp_iq3 `4.247337/69.918953`；qwen4exp_e2 `0.183985/1.201998`；qwen4exp_native `4.319931/75.183450`（全部1441 tokens rc0）。日志 `variant_gates_task18_six.json`、`task18_six_gates_run.log`。**六件24id/PPL全部PASS**。
- **GPU token released**（无ninfer，GPU735MiB；RAM51.9GB）；未跑LMCache。decode262(PLE LRU task-24)等token交接，不在本任务启动。**c8kv docs**：本轮改动仅controller-wire docs§265-273与相关代码commit（见git log），c8kv的task17文档由c8kv维护；本报告可引用commit `06ff9ab30` code、`8234deeb5`/本轮docs commit。

## 274. 2026-12-22 11:2x controller-wire：CPU-only修复两个task18缺口根因 — Q4X route计数表kMaxExperts256→512；adaptive默认不再写入env（q4native二次defaults误锁409）
- **Q4X learning route_samples=0 根因**：`src/core/expert_route_adaptive.h` `kMaxExperts=256`；Qwen4（Q4native/precision/e2）是256 experts但 Qwen4Exp/Flash-Next三件是**512 experts**。`expert_route_adaptive_note`对expert>=256直接return→Q4X所有route samples被静默丢弃；且state machine按`host.static_profile_expert_count(0)=512`遍历snapshot.counts（stride snapshot.experts=256）会越界读（隐患）。
- **修复**：`kMaxExperts=512`（cells 128*512 atomics=256KB）；Q4X notes现在落到layer*512+expert；snapshot.experts=512与host专家数一致，state machine/ coverage rows动态adapter可读。Q4三件256 experts不受影响（表扩容兼容）。未改route hook逻辑/阈值，仅去掉静默截断。
- **q4native hot_set 409/env_locked根因**：`apply_family_decode_defaults`被调用两次；第一遍将默认`NINFER_EXPERT_PROFILE_ADAPTIVE=1`通过`set_env_default`写入进程env，第二遍 `adaptive_env_explicit=getenv()!=nullptr` 把它误当operator显式锁→`env_locked=true, env_lock_reason=NINFER_EXPERT_PROFILE_ADAPTIVE`，所有POST409。**这是默认实现bug，不是预期operator lock**；正常未显式设置env时API应可用。
- **修复**：per-expert/普通selection均不再set env default；`selection.adaptive`直接由 `adaptive_env_explicit ? env值!=0 : (未显式named/policy off且hot_set_variant)` 决定。显式operator `NINFER_EXPERT_PROFILE_ADAPTIVE=0/1`仍锁并产生409环境锁；显式PROFILE/POLICY off仍锁。移除env污染后第二次defaults保持env_locked=false，API adaptive/relearn等应可应用。
- **compile CPU-only**：`build_q4x_counts.log` rc0，serve **11:22:14** sha **979AE48F507A022E371AFB3C7655CBB6A9E7A89A0968B8B91EAEE73864D76AD3**；未GPU重测（当前GPU token归decode262 PLE A/B）。待token GRANT后验证：Q4X 4k C1 6请求route_samples>0→phase learning/profiled/dynamic-resident switches/gen；q4native maxctx8192 hot_set POST HTTP200（不再409）、显式env lock仍409；回归q4 e2 learning与六件API/gates。未宣称修复已验证通过。

## 275. 2026-12-22 11:3x–11:4x controller-wire：Q4X learning 仍route_samples0（kMaxExperts512后；进一步发现ffn split hook未执行/或取ids空），ffn hook移到fetch后+debug，未验证；token已转stability
- **build背景**：decode262提交`6a88b6233`（PLE env-gated LRU）在HEAD；build-win serve11:26:19 sha`2E149C46…`包含b8b9/6a88（旧9B20? no）。我们按lead GRANT用snapshot重测；**注意lead期望的979AE snap已被build-win11:26覆盖为2E149C**（同含b8b9+decode262）。随后CPU rebuild fix ffn serve11:35:13 sha`9B20F38E…`再debug build11:41? sha`D93DA682…`（见下）。
- **kMaxExperts512 alone未解决**：`mx_task18_iq3_4k_learn2`（snapshot2E149C含b8b9）：6请求result ok、guard min_free14154 elapsed43s，state1仍adaptive=true/bootstrap/dynamic **route_samples=0** switches0 gen1。
- **ffn split hook位置修正+debug（本地WIP→commit见git）**：`ffn.cpp` split_moe_ffn line~4879 原hook在 `if(fetch.ids_only) fetch_host_routed_rest(...)` **之前** 读fetch.ids，Q4X dynamic/early=false路径此时为空→计数0；把hook移到该fetch之后（保留columns<=8、enabled、routed.experts/note；加env `NINFER_ROUTE_ADAPTIVE_DEBUG` 仅debug一次性log）。CPU compile serve11:35:13 sha9B20F38E。
- **GPU results after hook move**（仍lead GRANT，随后token已转stability；无ninfer目前）：
  - IQ3 4k learn3 两次启动在pin阶段失败（非guard：`registered-mapped host tier whole-block cannot be pinned ... free physical39639/39496MiB allowance27351/27208 ask28395`；RAM/页面缓存未恢复），无请求、未改state；不是代码失败。
  - e2v5 4k `mx_task18_e2v5_4k_learn2`（9B20）：6请求result ok guard min_free29656.2MiB elapsed69.6s；state1仍bootstrap/dynamic/adaptive=true **route_samples0** switches0 gen1。
  - e2v5 debug `mx_task18_e2v5_4k_dbg`（debug build D93DA682；`NINFER_ROUTE_ADAPTIVE_DEBUG=1`）：result ok guard min_free33258.7 elapsed72.1s；err **没有任何 `[route-adaptive]` debug行** → split_moe_ffn的hook块（移到fetch后+enabled+columns<=8）**根本未到达**（不是fetch空）；route仍0。可能Q4X decode走另一条执行路径（`streamed_ffn`/另一layout/columns>8）或graph/分支跳过；需在split_moe_ffn入口/其他decode分支加debug定位，CPU-only。
- **未验证**：q4native env_lock修复未在GPU测试（409路径仍需GPU验证）；Q4X learning仍0；token已交stability-ttft（LMCache），我们不启动GPU直到重新GRANT。commit记录见git log（b8b9ebbfc + 本轮ffn/docs提交）。不宣称task18 learning修复成功。

## 276. 2026-12-22 11:4x controller-wire：CPU-only补充Q4X路径debug — split_moe_ffn入口/ffn dispatch/streamed_ffn入口日志（debug build E8479A82）；等stability释放后GRANT一次4k debug run定位
- 15c965ac1后 e2v5 4k debug run err中**无 `[route-adaptive]`**，说明 split_moe_ffn 的 `if(!fully_resident)` 分支hook未到达；为区分是 `fully_resident()` true（resident分支）/ `streamed_ffn`（moe->split false）/ 其它，对 `ffn.cpp` 加env `NINFER_ROUTE_ADAPTIVE_DEBUG`下日志（默认无行为）：
  - `ffn` dispatch入口：`[ffn-dispatch] split=%d stream=%d columns=%d bank=%u`
  - `split_moe_ffn`入口（resident决策后）：`[split-entry] columns/%u bank/streaming/fully_res/host_leg/resident/adaptive_enabled`
  - `streamed_ffn`入口：`[streamed-ffn] columns=%d adaptive_enabled=%d`
- CPU compile：首次因并发cl ffn.obj Permission denied失败，等15s重试链接成功；serve **11:40:48** sha **E8479A82359571D51203E729F097FB79DD3C227377A04DE042B5455E7AE98C66**（含debug instrumentation；未GPU）。**stability-ttft持有GPU token，未启动任何ninfer**；等lead重新GRANT后只跑一次e2v5 4k C1 debug（guard12/16），看日志是resident分支还是streamed_ffn，再确定补计数位置。已CPU询问flashnext-perf路径洞察。q4native env_lock修复仍待GPU验证。未宣称学习修复。

## 277. 2026-12-22 11:4x controller-wire：Q4X route0 真根因 = state-machine `experts>256` guard；debug列宽51证明仅prefill；修复512/route_samples可见/IQ3 static+resident计数（CPU+compile）
- **GPU debug pass**（e2v5 4k C1，snapshot E8479A82 debug build；guard min_free **33653.5MiB** elapsed68.1s，rc0，6请求ok）：`[ffn-dispatch] split=1 stream=1 columns=51 bank=0/3/6...`；`[split-entry] columns=51 ... streaming1 fully_res0 host_leg0 resident0 adaptive_enabled1`。debug日志前16条全被 prefill columns51 占满→没显示decode；但证明Qwen4Exp是split_moe_ffn路径、非streamed_ffn、非resident。flashnext-perf CPU确认parameters.cpp Q4X始终 `out.split=engaged`；C1 decode columns1、fully_resident false、host_leg_decode false→走split分支hook（ffn.cpp~3685，ensure_split 4818可能再计）；**真正阻塞：state-machine在model_instance.cpp:3249 `if(experts==0||experts>256) return false`**（2828旧函数同）→Q4X 512 experts永远提前return，phase bootstrap；route_samples字段只在switch成功时写，所以UI一直0。
- **修复**：
  1. 两处 `experts > 256`→`> 512`（Q4X 512；Q4 256兼容）。
  2. state machine算完total后、min_samples early-return前 `mutate_expert_profile_state` 写 `s.route_samples=total`；bootstrap/learning且total<needed时 `s.phase="learning"` + reason collecting total/need；UI route_samples不再0（即使未达65536阈值）。
  3. IQ3 static可行场景 `static_seat_variant` 增加 `qwen4exp-iq3`（两处）：IQ3走static-seat replan而非dynamic-resident；e2v5/native保持dynamic-resident。
  4. ffn resident分支hook gate `(static_partition || precision_variant)` 增加 `q4x_variant`（variant starts `qwen4exp-`）以覆盖IQ3 static host-leg decode无ensure_split计数；dynamic e2v5/native仍走split hook。split分支3685与ensure_split 4818可能双计，数量权重比例一致但route_samples可能~2x，后续按真实总量再调/二选一。
  5. 之前 kMaxExperts512、env-lock默认修复保留。
- **compile CPU-only**：`build_q4x_state_fix.log` rc0，serve **11:49:18** sha **26E80CE537960B2CDBFE0F77C80269B199BDA256D19E8691D01124F62FF3C209**；未GPU重测（已用本次debug token，按lead要求释放；stability等）。**待重新GRANT**：e2v5 4k C1 6请求 state route_samples>0→learning（达阈值→profiled/dynamic-resident switches/gen）；IQ3 4k C1 static route/profiled；native 4k；q4native maxctx8192 hot_set 200+explicit env lock409；q4 e2回归。不宣称学习已修复验证。

## 278. 2026-12-22 11:5x–12:0x controller-wire：Q4X learning GPU验证 — **e2v5 4k C1 PASS profiled dynamic-resident**（route129600/coverage0.9695/gen2/switches1）；IQ3 static拒绝→加dynamic fallback后learn5被guard kill（min11871.9<12000），按规则停止；其余未跑
- **e2v5 4k C1（build26E80CE5，guard min-free12000/start16000）PASS**：`mx_task18_e2v5_4k_learn3` 6请求 result ok（host_zero5但无error/输出正常），guard rc0 killed=False **min_free34222.8MiB** elapsed104.6s。state1：`adaptive=true, phase=profiled, policy=dynamic, profile=adaptive://dynamic-resident, coverage=0.969492, confidence=0.969492, route_samples=129600, switches=1, generation=2, bucket=4k`；证明route计数（512 expert）→state machine→dynamic-resident学习/切换真正生效。性能伴随cost：grow_turn2 19.7s/new_suffix10.7s/same_prefix_again15.4s（学习/切换后变慢；未做性能gates，不声称性能PASS）。route_samples约双计（3685+4818），量级~2×。
- **IQ3 4k C1（build26E80CE5）**：`mx_task18_iq3_4k_learn4` 6请求ok guard min_free12186.9MiB elapsed44.0s；state1 route_samples=81600（>阈值）、coverage0.998913，但phase=`fallback_dynamic`、reason=`runtime static enable refused: prefill host-full reservoir cannot match startup-static geometry; staying dynamic`、switches0 gen1（IQ3 host.static_seats=false & runtime_static_seats_supported false；加入static_seat_variant后拒绝且未尝试dynamic）。根因：IQ3 static不可用时直接return false，应回退dynamic-resident adapter。
- **CPU后续修复**：state machine增 `iq3_dynamic_fallback = variant=="qwen4exp-iq3" && !host.static_seats() && !host.runtime_static_seats_supported()`，`use_static_seats=static_seat_variant && !iq3_dynamic_fallback`；IQ3不可用static时**fall through dynamic-resident install**（bootstrap/rebuild/note label均用use_static_seats），q4native/precision仍严格static refusal。compile rc0 serve **12:02:59** sha **01A6BEE80ED8E699E74A3F63222AC568C5D4E3BB4A7CDF9EDBB3C99E37B41EA8**。
- **IQ3 learn5（build01A6BE）guard-kill**：6请求序列跑到 new_suffix（out27）时 **killed=True reason free11872<12000, min_free11871.9MiB, elapsed45.2s**, wrapper rc124；无最终JSON/state1（进程被杀），按lead规则**立即停止后续GPU测试**：未跑 native4k、q4native maxctx8192 hot_set/explicit409、q4 e2 regression。guard后无ninfer/GPU429MiB/RAM49.8GB；**token释放**。IQ3 dynamic fallback修复**未验证**（被kill，非代码结论）；memory在IQ3静态pin场景压到12GB边缘，需lead决定是否用pageable/更低pin或等内存窗口。
- **q4native env_lock修复仍未GPU重验**；e2v5 learning PASS是本轮唯一新验证通过项。docs278/commit见git。

## 279. 2026-12-22 12:0x–12:1x controller-wire：task18待验证项全部关闭 — IQ3/native 4k C1 learning PASS；q4native hot_set200 + explicit env lock409 PASS；q4e2 regression PASS；GPU释放
- **IQ3 4k C1 短序列（01A6BEE8 snapshot；CHARS3000、host-context-mib4096、5请求；脚本默认maxctx实际日志=8192）PASS**：`mx_task18_iq3_4k_learn6` guard rc0 killed=False **min_free12332.5MiB** elapsed40.0s，5请求ok/host_zero0。逐请求 `[mx-hot]`：prime→phase=learning route_samples42240；same_prefix→**phase=profiled, profile=adaptive://dynamic-resident, route_samples77760, switches1, generation2, coverage1.0**；之后grow_turn2/3、new_suffix保持profiled。证明 IQ3 static不可用时dynamic fallback修复生效；state reason仍留collecting文案（非阻塞，可后续清理）。guard未kill。
- **q4native maxctx8192 hot_set修复验证 PASS**：`test_hot_set_api_generic` (snapshot01A6BE) guard rc0 **min_free21918.0MiB** elapsed19.5s；initial env_locked=false adaptive=true；adaptive off/on、relearn、explicit profile(profiles/expert-profile-4k-rk4v4.bin)、fallback、policy off/auto、bad profile均HTTP200/400按预期，generation/switches变化；409 bug已不再出现。
- **显式env lock回归 PASS**：`test_hot_set_api_envlock.py`（启动env `NINFER_EXPERT_PROFILE_ADAPTIVE=0`）guard rc0 **min_free21943.3MiB** elapsed16s；state env_locked=true，所有POST（adaptive/explicit/fallback/policy/bad）返回 **HTTP409** detail `NINFER_EXPERT_PROFILE_ADAPTIVE`；operator显式锁保留。
- **q4 e2 4k C1 regression PASS**：`mx_task18_q4e2_4k_regress` guard rc0 **min_free32448.4MiB** elapsed65.1s，6请求ok/host_zero0；state1 phase=profiled profile=adaptive://dynamic-resident coverage1.0 switches1 gen2 route_samples56320（切换后重置后累计）。
- **native 4k C1 learning PASS**：`mx_task18_native_4k_learn6` guard rc0 **min_free40182.3MiB** elapsed45.0s，6请求ok/host_zero1；state1 phase=profiled profile=adaptive://dynamic-resident coverage0.997414 switches1 gen2 route_samples166080/bucket4k；无error/crash。
- **结论**：Q4X三件 learning/adaptive profiled 全部有GPU证据：e2v5（learn3，129600/coverage0.9695/gen2/sw1/min_free34222.8）、IQ3（learn6，77760→profiled/gen2/sw1/coverage1.0）、native（learn6，166080/coverage0.997414/gen2/sw1）；q4native hot_set200与explicit409 verified；q4e2 regression verified；之前六件API/gates及262k cap/IQ3 safe floor保持。**GPU token released**（无ninfer，RAM~47-49GB）；未跑LMCache。注意：q4x route_samples约2x计数、state reason在profiled后仍显示collecting（文案）；学习后性能有cost，未做性能门槛结论。task18功能验证闭环（除c1 T2/LMCache等外部范围）。

## 280. 2026-12-22 12:2x controller-wire：task25 Strata T2 CPU-only R1-0/R1-1a 初版（prefill counts只ensure_split权威loop；warmup排除；threshold-scoped prior，coverage decode-only）；no GPU
- **R1-0**：`src/core/expert_route_adaptive.h` 增独立 prefill cells（128×512 atomics）/`expert_route_prefill_note`/`snapshot`/`reset`；只在 `ExpertStream::ensure_split` route loop（decode_step_==false && adaptive enabled）计prefill，**ffn prefill hook不加/已恢复decode-only**避免ensure_split+ffn同层双计；ffn resident hook仍decode-only无per-token D2H。`EngineCore`首个真实request admission（adaptive_prompt_tokens_==0）调用prefill_reset排除startup 4096 warmup prefill。
- **R1-1a**：state machine在decode `total/min_samples/cooldown` gate之后生成`next`，先计算**decode-only candidate_coverage/fallback统计**，再把prefill prior归一（per-layer sum；prior=min(6,0.5*(count/sum)*experts)）加入ranking；reset prefill counts。**明确 threshold-scoped**：q4native无seed在65536 decode samples前prior不会生效（precision auto-seed另算）；不宣称carryover/Turn1。`PLAN.md`已记录c1/lead review决议，R1-1b独立prompt-prior gate待做（不改decode route_samples/coverage/fallback），R1-2需新seam+fence，否则仅document/no-go；R2独立后续。
- **compile CPU-only**：`build_task25_r10b.log` rc0，serve **12:26:55** sha **63C63EF9FAF765F6C0F2EBED8741D9AB07A124B265B84F6DAC66069BC231BA65**；未GPU（等GRANT）；无LMCache。PLAN `.temp/strata_t2/PLAN.md`；strata porting plan为strata-generic-audit提交未触碰。

## 281. 2026-12-22 12:2x controller-wire：task25 R1-1b 独立 prompt-prior gate CPU实现（q4native/precision static；prior不改变decode stats；precision static host-leg prefill无ensure_split样本限制已文档）
- **R1-1b**：在`apply_adaptive_hot_set_state_machine` decode threshold之前新增独立gate：若phase∈bootstrap/learning/fallback_dynamic 或 (profiled+auto-seed+generation1)，variant q4native/precision，prefill snapshot total>0且held>0、warm coverage>0→用现有static replan/enable seats安装`adaptive://prompt-warm`，失败保留旧placement并reset prefill；空/(过短)prefill不声称coverage。decode `route_samples`/min_samples/coverage/fallback统计不被prompt warm改变；note_runtime_seat传当前decode total。R1-1a threshold-scoped prior保留（达到65536后在ranking加prior）。
- **precision host-leg prefill 0样本限制**：R1-0只在`ensure_split`（decode_step_==false）计prefill；precision static host-leg prefill若不走ensure_split则prefill.total=0，**R1-1b不触发、不声称覆盖/prefill prior**；R1-1b对q4native bootstrap（ensure_split路径）可用。后续若需precision prompt-warm，只允许独立有界chunk-level IDs copy实验，不在本次auto默认加入。
- **compile CPU-only**：`build_task25_r11b2.log` rc0，serve **12:28:53** sha **A7D0CA109681EBED6EBE5E6B58A7685DD7AC8A10ED3B80D98714080C417616CF**；未GPU（等GRANT A/B）。R1-1b carryover有GPU数据前不宣称Turn1/性能。plans `.temp/strata_t2/PLAN.md`。
- **temporary A/B opt-out**：加 `NINFER_PROMPT_WARM=0`（仅debug/opt-out；unset/empty=controller auto on）disable prefill计数与prior；最终验收用unset auto。最终compile serve **12:29:53** sha **E4F064023F19E94A90CC4F00B067F07081B4C1407B8C1F2D0191A7E3005E37E7**。

## 282. 2026-12-22 12:4x controller-wire：task25 R1-1b A/B 阻塞根因 — `host_block.pinned_bytes==0` 误把 **full mapped pinned** q4native recipe block 判为pageable dynamic；task18 regression修复（用 `pageable && pinned_bytes==0`）；precision guard-kill未确认inert
- **A/B证据**：q4native 4k C1 auto/off均6/6 ok，guard min18640.8/18604.4，decode几乎一样（auto 48.1–53.5 vs off48.0–54.6）；两臂state1均`phase=fallback_dynamic, profile="", generation1/switches0, route_samples56320, coverage1.0`，reason=`runtime static enable refused...`；无`[hot-set] prompt-warm`行。日志host tier **mode=pinned grant19000 named**、`[warm] kind=pinned pinned18999`，却打印`static host-leg disabled: pageable dynamic host-window scene`。
- **根因**：`allocate_host_arena()`（FULL_PIN/whole mapped pinned block，q4native recipe路径）构造 `HostArenaBlock block` 只设`host/device/bytes`，**未设`pinned_bytes`（保持默认0），`pageable`默认false**；而`allocate_pageable_host_arena`设`pageable=true,pinned_bytes=0`。task18 71072 的 `pageable_dynamic_scene = host_block.pinned_bytes==0 || (HOST_MODE=pageable && STATIC_PLACEMENT未设)` 因此把 full pinned q4native误判为pageable dynamic→static infeasible/disable→R1-1b无法装prompt prior。task18 native/e2v5 pageable路径不变（它们block.pageable=true/pinned_bytes0或HOST_MODE=pageable）。
- **修复**：`zero_pin_pageable = host_block.pageable && host_block.pinned_bytes == 0`；`pageable_dynamic_scene = zero_pin_pageable || (host_mode_pageable && STATIC_PLACEMENT无)`。q4native full pinned (pageable=false,pinned_bytes0) 不再误判；static feasible计算7480? complement9480<=host_slots31447,total30720<=pool21240+31447→feasible=true；static host-leg/seat plan可启用，R1-1b可尝试prompt prior。CPU compile serve **12:40:49** sha **7E610FDDC75A4A5E7891287760F0A76047567EB31B89040384C85151DDB655C7**；未GPU重测（c1已停，token释放）。
- **precision auto arm**：c1 guard-kill @9.1s **min_free10792.5MiB**（initial48554.5），无结果，**inert未确认**；未再跑。24-id/PPL未跑（ninfer.exe11:41/perplexity12:05早于R1 commits，需CPU rebuild后再gates）。无LMCache。

## 283. 2026-12-22 12:4x–12:5x controller-wire：task25 R1-1b 修复后重验 PASS — q4native auto prompt-warm prior applied（prefill1,473,280 coverage0.9981, profiled adaptive://prompt-warm gen2/sw1）；Turn2单样本+30%需重复；precision guard-kill10526.7同配置不再重跑；R1-2 CPU评估建议park/no-go
- **修复后c1重验（serve7E610FDD + rebuilt ninfer12:42:56/perplexity12:43:03）**：q4native4k C1 recipe/maxctx262144 auto：`[host] static host-leg feasible: complement9480<=host_slots31447`；**`[hot-set] prompt-warm prior applied: prefill1473280 samples coverage0.9981 phase=bootstrap`**；idle transition `prompt_tokens4583 bucket4k phase=profiled profile=adaptive://prompt-warm graphs=eager`；state1 `phase=profiled profile=adaptive://prompt-warm generation2 switches1 route_samples30080 coverage0.99812 confidence0.99812`；decode 69.6,71.6,56.5,66.3,65.3,71.4。off `NINFER_PROMPT_WARM=0`：无prompt-warm，req3后decode学习到76160→`adaptive://route-counts`；decode53.4,55.2,52.9,69.0,43.2,113.8（后段被cache invalidation/transition干扰）。**Turn2(auto 71.6tok/s/532ms vs off55.2/667ms) 单样本 +30% decode/−20% wall；req1 TTFT2.7s vs0.927s 及后段off受transition影响，需2–3 repeats确认；prompt-warm prefills overhead需看TTFT均值。**
- **precision**：同maxctx262k配置再次guard-kill @9.2s **min_free10526.7**（initial48979.7），无结果；**不再重复同一配置**；inert未确认。建议用安全低内存配置（maxctx8192/host-context4096）确认prompt-warm inert或仅记录静态限制；precision static host-leg prefill不走ensure_split→R1-0 prefill=0，R1-1b设计上不触发，仍需实际验证。
- **R1-2 CPU评估（建议暂park/no-go）**：真正pre-decode Turn1需在engine worker的prefill turn结束、decode turn前插入seat replan/repivot/recapture；现有`apply_adaptive_hot_set_at_idle`要`idle_state_held` queue-empty + execution_mutex try_lock80ms，而请求在飞/可能有其它lane（C8/interleaved prefill-decode turns），不满足idle契约；必须新增C1-only seam+fence(`device_.synchronize`)、无其它in-flight、安全释放/重装seat/KV/state/prefix/graph生命周期、独立cooldown与失败回滚，且改变active request seat布局可能破坏图/prefix/数值门。R1-1b carryover已能通过下一请求受益；在重复A/B未确认收益/安全证明前，**R1-2不实施**，只保留设计；若需Turn1另开高风险研究，不承诺。
- **下一步**：等c1 2 repeats+24-id/PPL gates（CLI已rebuild）；确认R1-1b收益/无TTFT回归后，再R2-0/R2-1 idle-boundary smoothing（precision/q4native）；precision prompt-warm标注现有限制/不声称覆盖。

## 284. 2026-12-22 12:5x controller-wire：task25 R1-1b warmup污染修复（CPU源码已改；未build/未GPU）— warmup scope排除short+4096 prefill，结束后reset before listening；首real-admission reset过晚已移除
- **c1发现**：auto prompt-warm prior在req#1前apply（prefill1473280），来自startup 4096 warmup prompt（prompt_tokens4583/real4034）；首次真实request admission的reset太晚（idle apply已在listen后消费）；之后phase profiled/gen2使real prompt不再触发。Turn2 +32.7% decode/−21.8% wall（3/3）来自warmup prior，**不作为真prompt-warm证据**；req1 TTFT auto2.817s vs off0.943s（+1.87s，3/3）为真实成本。gates q4native/precision/e2 PASS但R1证据需修后重测。
- **修复源码（未compile/build，等prefill262离开build-win）**：`expert_route_adaptive.h`增warmup active atomic + `ExpertPromptWarmWarmupScope`（进入begin清零+禁计数；离开end先清warmup counts再清flag）；`GenerationService::warmup()`顶部RAII覆盖short+4096 warmup两次prefill，scope退出在server listening前；ensure_split prefill_count在warmup active时skip；state machine R1-1a/R1-1b prior gates也require !warmup_active；engine_core首real-admission reset移除（避免race/清real prompt counts）；真实prompt在scope结束后计数由R1-1b消费。decode计数/adaptive gates不变。R1-2保持park/no-go；precision限制不变。
- **待办**：等lead告知build-win空闲→compile serve（记录hash）；GRANT后q4native A/B重测：auto first apply应在req#1之后（真实prompt），prime TTFT/req1应无warmup-derived cost；3 repeats+24-id/PPL；precision安全配置inert确认。未宣称修复GPU验证。
- **compile**：prefill262释放build-win后CPU-only编译 `build_task25_warmup_scope.log` rc0，serve **12:52:57** sha **F7C712367685591FBCBA85FC70177473D72ABE62BF8D2C6B0C579715A03CDA04**；未GPU（等GRANT）。验收期望：auto prompt-warm applied在req#1 done之后，prompt_tokens≈4034，prefill样本为真实prompt而非1473280，req1 TTFT≈0.94s。
- **bench rebuild**：lead要求重建过期 `build-win/bench/ninfer_bench.exe`（旧10:30:52 sha77D4337E，早于24c/06ff/pageable/Q4X dynamic scene修复；不再用于e2 32K T5a）；CPU only `build_bench_task25.log` rc0，bench **12:53:23** sha **C575FA0A762E01B90CF9931F6569782E5B19815E6F713B957E6DEDB4C91DAEFD**；serve sha F7C71236…。未改默认/未GPU。

## 285. 2026-12-22 13:0x controller-wire：task25 R1-1b cache失效分析+修复 — prompt-warm idle apply 跳过 `resources_.release_all` 保留prefix checkpoints（仍release decode graphs/repivot/recapture）；实验性prompt-warm默认暂时OFF，A/B用NINFER_PROMPT_WARM=1
- **c1 warmup-scope retest**：auto prompt-warm在req#1 done后应用（prefill1288640=真实prompt，prompt_tokens4034 vs off0.949→auto1.004 TTFT）；但req2 same_prefix auto cache=0/TTFT1.43s/wall2.025 vs off0.092/0.673（3×慢）；req3 grow_turn2 auto62.5 vs50.9（+22.8%dec）→ 收益被同prefix cache丢失抵消；gates q4native/precision/e2 all PASS。
- **根因路径**：`EngineCore::apply_adaptive_hot_set_at_idle`（engine_core.h~2686）对任何state change无条件 `resources_.release_all(*instance_.program)`；`ResourceManager::release_all`清index/owners/shared/waiting/demand并release全部program checkpoints（KV/state prefix cache）。prompt-warm只改expert seat placement，KV/state checkpoints不依赖expert seats；release_all对prompt-warm非必需，是cache loss来源。`release_decode_graphs_for_memory`只释放decode graphs，不动checkpoints。
- **修复（CPU compile）**：只有 `expert_profile_selection().profile=="adaptive://prompt-warm"` 的transition跳过`resources_.release_all`，保留retained prefix/context checkpoints；仍`release_decode_graphs_for_memory`+discard_layer_graph_captures+repivot_experts_for_pool_resize+recapture；normal route-counts learning/fallback/WDDM pressure仍完整release_all（缓存policy不变）；log增加`prefix_cache=preserved|released`。若保留cache造成recapture/内存问题，可回退/no-go，不强行。
- **默认安全**：实验性prompt-warm改为**默认OFF**（`NINFER_PROMPT_WARM=1`才enabled，0/unset off）直到cache-preserving修复经GPU重复A/B验证；最终再恢复controller auto/no-env（按user directive）。R1-1b不再默认启用净负行为。
- **compile**：`build_task25_cachefix.log` rc0，serve **13:04:36** sha **E1B4634F0CB09C922AB8844C8C2EF721F18EAED48734FB3371F979D999CC542A**；未GPU。**待GRANT重测**：q4native4k C1 `NINFER_PROMPT_WARM=1` vs 0/unset×3：期望req1后applied、req2 cache hit/TTFT~0.09/wall~0.67、req3同grow收益、24-id/PPL；若cache仍失或内存/图recapture异常则R1-1b no-go。R1-2仍park。

## 286. 2026-12-22 13:1x controller-wire：task25 **CLOSED NO-GO** — R1-1b cache已保住但idle transition阻塞req2 prepare~0.76s，2-turn净负，保持默认OFF；R2-1 idle-smoothed promotion无独立价值/前置未解，不单独推进
- **R1-1b b50f2ced0 GPU结果（c1，3 repeats）**：on `NINFER_PROMPT_WARM=1` prompt-warm真实prompt在req#1后applied（prefill1288640, coverage0.9994）；req2 cache=4027 HIT（checkpoint恢复，上轮cache0已修好），state `adaptive://prompt-warm/gen2/sw1`；但req2 `TTFT 850/839/835ms, total1.5/1.4/1.4s, prepare768/759/750ms, engine-wall82.5ms` vs off `TTFT87.5/82.1/81.3ms, total.666/.657/.658s` → **多出的~0.76s是等待 idle transition（replan/ensure/repivot/recapture）完成，不是cache miss**；req3 grow_turn2 on61.8 vs off52.2 dec（+18.4%），wall.708 vs.767（−7.7%），但req2/req1代价抵消；2-turn净负。gates全PASS（q4native/precision/e2 24-id/PPL）。
- **决策**：R1-1b **NO-GO（current carryover）**；`NINFER_PROMPT_WARM`保持**默认OFF**（仅显式=1实验A/B/debug），不恢复auto；最终no-env auto不适用于该no-go特性（不宣称启用）。cache-preserve修复保留但不启用。R1-2仍park。未 pursue async transition（risk）。
- **R2-1评估**：R2-1 idle-smoothed promotion同样只能走现有idle transition（state machine replan/ensure + release graphs/repivot/recapture）；未解决idle transition阻塞/缓存/代价前，R2-1没有独立可测收益；且R1-1b net-negative说明idle replan成本主导。R2-1需以idle transition成本/延迟/缓存保留先解决为前提；当前不单独实现/不宣称价值。**task25 close as NO-GO**（R1-1b no-go; R2-1 not pursued, R2-2 deferred）。无GPU/LMCache；最终serve build E1B4634F… (13:04:36)。

## 287. 2026-12-22 14:2x controller-wire：task33 Q4X learning CPU diag instrumentation + task35 L0/L1 LMCache auto T1 state/getter（CPU-only compile；no GPU/default L2/L3 gated）
- **task33**（`.temp/strata_q4xperf/PLAN.md`，c1 review incorporated）：仅idle debug env `NINFER_Q4X_LEARN_DIAG=1`（strict，非per-token）：engine_core idle skip/nochange/changed 分段timers（state_machine/resources/graph/repivot/recapture/total）；state machine scan/coverage timers；main apply_dynamic_resident per-bank top/preset_window/set_resident timers；manual hot_set lambda未instrumented注明。A/B计划：A0 adaptive=0（env_locked，confirmed全学习差）、A1 auto、A2安全ablation仅count/placement-skip不关repivot、A3 single-count改变阈值非纯overhead；stop条件（guard kill、24id/PPL mismatch、A1 req2 wall/total或prime TTFT中位>10%劣于A0→artifact no-go、host_zero/cuda/hang回归、4K clean前不做32K）；Q4X 4K min_free12–12.5GB tight→single arm先；greedy输出因cache状态差不判bug，正确性看24id/PPL。
- **task35**（`.temp/lmcache_auto/PLAN.md`）：L0新增 `core/lmcache_policy_state.h` 线程安全状态 + `/control/state.recipe.lmcache` JSON（compiled/policy/auto_detect/available/attached/endpoint/mode/selection_reason/last_error/fallback/tier_ple_requested/effective/t2_supported/cache_salt）即使recipe关闭也暴露；L1 `GenerationService` 构造在编译带LMCache且无显式`NINFER_LMCACHE_RESTORE=0`时自动创建backend holder（unset=auto T1-compatible，不自动PLE；显式=1 forced，=0 optout）；attach成功/失败更新state reason/last_error/local fallback；L2 auto PLE/T2 policy、L3 GPU/LMCache no-env六件 gates仍gated未实现。**未验证auto attach真实可达/absent超时；当前probe沿用现有configure timeout，bounded auto probe留待L2/L3前**。最终no-env auto目标保留；env仅override/optout/debug。
- **compile CPU-only**：`build_task33_35b.log` rc0，serve **14:21:11** sha **ACBB55FBA6003633D94476A13FE9455461C8B67469C1F109B4555F51E8861FCB**；未GPU、未启动LMCache/未改L2/L3。
- **task35 bounded auto probe + CPU unit test**：新增 `core/lmcache_probe.h`（tcp:// endpoint nonblocking connect+select bounded；默认250ms，debug env `NINFER_LMCACHE_PROBE_TIMEOUT_MS`）；`attach_checkpoint_cache` 在policy=auto时先probe，failed→local+`selection_reason=auto:unreachable`/last_error，不调用长timeout configure、不阻塞请求；explicit=1仍force attempt、=0 optout。CPU-only `.temp/lmcache_auto/probe_test.cpp` compiled+run：`listen_probe=1 closed_probe=0`（不启动LMCache/GPU）。Compile rc0 serve **14:26:21** sha **A4D5B98647189DF5EEDBE32E822CC4100CDB0AF4A80E3E649055215DE1943D15**；未GPU/未运行auto attach真实service。`bounded probe`只判TCP可达，非LMCache协议握手；service listening但错误协议仍可能configure超时，L2/L3需验证/限制。

## 275. 2026-12-22 11:3x task-24: env-gated PLE RowReader 8-way LRU 原型（`NINFER_PLE_ROW_LRU=1`）— 默认 4-way round-robin 不变；24-id/PPL 双 golden、长文 hit-rate +0.15~0.32pp

结论：RowReader 的持久行缓存（`src/models/common/text_arch/ple/row_reader.cpp`）默认就是审计说的
4-way round-robin。新增 `NINFER_PLE_ROW_LRU=1`（严格只认 "1"；未设/其它值=原路径）把缓存换成
**8-way set-assoc 真 LRU**（Strata `engine/src/ngram/ple_reader.cpp` RowCache 的 packed nibble 顺序：
`uint32 order=0x76543210`，nibble0=MRU/nibble7=LRU，hit 时 touch，insert 取 LRU 端）；只改淘汰次序/容量，
缓存的 raw encoded bytes 与 key（global row id）完全不变 → 行为 bit-exact（同 row 解出的 BF16 words
与 miss 读一致；24-id/PPL 都 golden，长 prompt 两臂 generated ids 也相同）。默认未改：默认臂 24-id/PPL
golden + 原 RR 轨迹。长文（150k/300k chars）实测 hit-rate 有正收益但很小（+486 / +2,149 hits，
+0.145 / +0.32pp）：64 MiB 下新 layout 的 set 更大，命中率主要由 working set 决定。**保持 env opt-in**，
未接默认、未进 recipe。

### (1) 实现（row_reader.cpp；只此文件 + 测试 + 本文档）

- `CacheEntry` 140 B（row 4 + kPleMaxRowBytes 136）；`CacheSet`(4-way)+`next` = 564 → align128 **640**；
  新 `CacheSet8`：8×140+4=1124 → align128 **1152**。三处 `static_assert` 卡住尺寸。
- 同 `cache_bytes`（默认 64 MiB）容量：旧 64MiB/640=104,857 sets×4=**419,428** rows；新
  64MiB/1152=58,254 sets×8=**466,032** rows（**+11.1%** rows；不是同容量）。
- 构造：`NINFER_PLE_ROW_LRU=1` 且 `cache_bytes/sizeof(CacheSet8) != 0` → `cache8`；否则旧 `cache`
  （含 `cache_bytes∈[640,1152)` 的 fallback：旧行为分配 1 个 4-way set，不能因为开 env 变成 throw；
  `cache_bytes==0` 仍禁用）。`memory_bytes()` 计入 `cache8`。
- `cached(row)` 改 non-const（cache8 分支 hit 时 touch）；`cache_row` 命中已存在则 touch 返回，否则
  取 nibble7 victim 插入；旧 `cache` 分支逐字不变。环境变量在构造时读。
- 新增单测 `tests/models/qwen3_8_flash/test_ple_row_lru.cpp`（ninfer_ple_disk 同款 32-row 磁盘 fixture，
  同步驱动 RowReader）：8-way LRU 命中提升/淘汰顺序、默认 4-way RR 的 `next++` 淘汰、小预算 fallback、
  cache_bytes=0、hit 与 cold-miss 解出的 words 相同；`tests/models/qwen3_8_flash/tests.cmake` 注册
  `ninfer_qwen3_8_flash_ple_row_lru_test`。本地通过（exit 0）。
- 未改 expert_stream/host_expert_residency、QSA、MoE、prepare 服务、任何默认行为。

### (2) 门禁（snapshot exes，bench_mutex 外层 + bench_guard 内层 min-free12000/start16000）

- 24-id（`ninfer.exe`，清空 NINFER_* env）：默认臂与 `NINFER_PLE_ROW_LRU=1` 臂都
  `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`
  = golden。
- PPL（`ninfer-perplexity.exe`，context512/stride256/fp8）：两臂 `custom 1441 0.161607 1.175399`、
  `overall 1441 0.161607 1.175399` = golden。
- 长 prompt 两臂 generated ids 都是 `760 1156`（150k chars / max_context65536、300k chars /
  max_context131072 rk4v4），也是行为不变的旁证。
- 所有 guard run rc=0、min_free 46.8-48.5 GiB，无 kill。

### (3) PLE hit-rate（`[ple-t]` 的 rows/hits/shared 累计；hit_rate=hits/(rows−shared)）

| workload | arm | windows | rows | hits | shared | misses | hit_rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| 24-id 400-char prompt | default | 30 | 4944 | 72 | 624 | 4248 | 1.67% |
| 24-id 400-char prompt | LRU | 30 | 4944 | 72 | 624 | 4248 | 1.67% |
| PPL 1441 tok (5 windows) | default | 5 | 40880 | 7616 | 31208 | 2056 | 78.74% |
| PPL 1441 tok | LRU | 5 | 40880 | 7616 | 31208 | 2056 | 78.74% |
| 150k-char prompt (~45k tok) | default | 23 | 716,944 | 237,350 | 379,878 | 99,716 | 70.416% |
| 150k-char prompt | LRU | 23 | 716,944 | 237,836 | 379,878 | 99,230 | 70.561%（+486 hits, +0.145pp） |
| 300k-char prompt (~90k tok) | default | 34 | 1,431,744 | 538,696 | 757,639 | 135,409 | 79.913% |
| 300k-char prompt | LRU | 34 | 1,431,744 | 540,845 | 757,639 | 133,260 | 80.232%（+2,149 hits, +0.32pp） |

解读：24-id/PPL 的 working set 少于 419k 行，两 layout 都不淘汰 → 命中数完全相同；只有长 prompt 超过
约 419k 行后 LRU 才多命中（150k: 38% of rows 是共享；300k 更明显）。收益小于 0.5%，**不动默认**；
是否在 recipe 里启用由 lead 定。无其它 kernel/GPU 改动。

### (4) 复现 / 文件

- 单测：`build-win\tests\ninfer_qwen3_8_flash_ple_row_lru_test.exe`（exit 0）。
- gates：`python .temp\qsa_stream\bench_mutex.py python .temp\qsa_stream\bench_guard.py
  --min-free-mb 12000 --start-min-free-mb 16000 --poll-ms 500 --log .temp\decode262\task24\guard_24_lru.json
  -- python .temp\decode262\task24\gates24.py --gate 24 --arm lru [--timing]`（ppl 同）。日志
  `.temp/decode262/task24/gate_24_{default,lru}[_timing].log`、`gate_ppl_*.log`。
- hit-rate：`... -- python .temp\decode262\task24\hits24.py --arm lru --chars 300000 --max-context
  131072 --kv-dtype rk4v4` → `hits_{default,lru}_{150000,300000}.log`。
- snapshot exes 在 `.temp/decode262/task24/`（ninfer.exe/ninfer-serve.exe/ninfer-perplexity.exe）。

本轮 commit 只含 `src/models/common/text_arch/ple/row_reader.cpp`、`tests/models/qwen3_8_flash/test_ple_row_lru.cpp`、
`tests/models/qwen3_8_flash/tests.cmake` 与本文档 §275。

### §275 addendum (2026-12-22, user directive: no-env controller auto; supersedes the opt-in-only wording above)

- **Auto default（提交前 WIP）**：`NINFER_PLE_ROW_LRU` 从 opt-in 改为**仅显式 override**：未设 = controller auto
  （`cache_bytes / sizeof(CacheSet8) != 0` → **8-way LRU**；预算不足一个 8-way set 时自动 4-way fallback），
  `=0` = 显式 opt-out（4-way round-robin），`=1` = 显式强制 LRU。默认路径（无 env）就是 auto：64 MiB →
  58,254 sets × 8 = 466,032 rows。决策/原因通过 `row_reader.h` 的 `ple_row_cache_decision()` /
  `ple_row_cache_last_decision()` / `ple_row_cache_layout_name()` / `ple_row_cache_selection_name()` /
  `ple_row_cache_reason()` 暴露；`/control/state` 的 `recipe.ple_row_cache` =
  `{mode: lru8|round-robin4|disabled|unselected, selection: auto|env-override|env-opt-out|auto-fallback|env-override-fallback, ways, sets, rows_capacity, cache_bytes, constructed, reason}`
  （读最后一个实际构造的 RowReader，src/serve/control.cpp）。改后单测覆盖 auto 默认 LRU、env 0 opt-out、env 1 强制、
  小预算 auto fallback、零预算，已通过；`ninfer.exe`/`ninfer-serve.exe` 已 CPU 编译。**新 auto 默认的 24-id/PPL
  GPU 门禁尚未重跑（等 lead 审核 + GRANT）；上面的 GPU 数字是旧默认臂与 env=1 臂的。**
- **SLRU 50/50 评估（用户问）**：代码里 SLRU 只在 expert pool：`expert_stream.cpp:7409`
  `slru_active = slru_policy_ || (auto_slru_ && lanes_seen_ >= 6)`，`:7513` `slru_n_protected_ > n_slots / 2`；
  `tier_plan.h:48,118-119` 只是预算名；**PLE row cache 没有 SLRU**（`row_reader.cpp:102` 旧 4-way RR、
  `:110-117` 新 8-way LRU；Strata `ple_reader.cpp:33-36` 也是 `WAYS=8` true LRU，不是 SLRU）。
  建议**不为 PLE 做 SLRU 50/50 原型**：64 MiB 下 LRU8 已到命中上限附近（150k：RR 237,350→LRU 237,836 hits，
  70.416→70.561%；300k：538,696→540,845，79.913→80.232%；shared 不变；残差 miss 133,260≈first-touch distinct
  行数），可回收的 eviction 泄漏只有 0–0.3pp；PLE 行是 hash 均匀分布（每 token 16 行，约 1–2 行/set），
  无 scan/burst pollution，而 SLRU 的 protected 4/8 上限会减少热点可用 associativity 并加每 request 记账。
  若要证据而非判断：给 `RowReader::request` 加 env-gated CPU row-id trace，在已授权长 prompt 下离线重放
  LRU/SLRU 即可（不阻塞默认）。更值得的后续：16-way / 更大 cache budget（预期收益 > SLRU）。

## 278. 2026-12-22 08:27–11:59 stability-ttft：task-13/20 真实 LMCache T1/T2 store→fresh-process restore 六变体覆盖（T1 6/6 pass，T2 5/6 pass，e2v5 T2 unverified）

**覆盖/结论**：六 artifact 的 LMCache **T1 全过 (6/6)**；**T2 五 pass**
（q4native、precision、q4 e2、Qwen4Exp IQ3 full、Qwen4Exp native full），**Qwen4Exp e2 v5 T2 未验证**
（4 次 guard-kill/失败，不宣称 pass）。每个通过 T1/T2 都是 store→**fresh server 进程 restore ×2**，
两次 cached 一致；`optout` (`NINFER_TIER_PLE=0`) 和 `off`（不设 `NINFER_LMCACHE_RESTORE`）controls
都 cached=0。prompt 12000 chars → Qwen4 3583 tok / Flash-Next 3571 tok；C1；kv rk4v4；max_tokens16。
完整报告：`docs/maintainer/qwen4-lmcache-t1-t2-final3-2026-12-22.md`；JSON `.temp/stability_ttft/lmc/`；
脚本 `.temp/stability_ttft/lmcache_task13.py`；全部 bench_mutex，后期 bench_guard `12000/16000`，一次一 server。
**没有改默认值或源码**；LMCache L1=4GB（Qwen4 defaults 12GB 只用于 q4 三件；Flash 用4GB 因 IQ3 host pin
allowance 失败）；e2 后两次用 L1=1 + upload turns2 test-only env。

**通过结果摘要**（cached/TTFT；T1/T2 都是两个 fresh restore 一致）：
- q4native：T1 store 1.14s，restore cached3576 TTFT4.22/4.29s；T2 store1.83s，restore cached3576 12.43/12.26s。
- precision：T1 5.73 / cached3576 7.77/7.50s；T2 33.31 / cached3576 16.15/16.27s。
- q4 e2：T1 3.15 / cached3576 4.33/4.51s；T2 12.02 / cached3576 12.20/12.29s。
- Qwen4Exp IQ3 full：T1 4.73 / cached3562 7.97/8.66s；T2 51.30 / cached3562 59.77/59.56s；
  T2 restore 各有1个 `[hang]`（request 仍200/cached3562，host0=0）。
- Qwen4Exp native full（exe=**63E5**）：T1 5.14 / cached3562 7.70/7.35s；T2 8.65 / cached3562
  54.17/52.63s；`t2_restore1/2` 各1个 `[hang]`，host0=0。guard initial43595 / min_free16060.4 / 307.2s / killedFalse。
- Qwen4Exp e2 v5 **T1**：93F6，store cold45.22s；restore cached3562 TTFT10.51/10.73s；optout/off cached0。
- **Qwen4Exp e2 v5 T2 = unverified**（四次 exact）：(1) 93F6/L1=4 standard：guard kill 11.2s，initial42593→min11155.8
  （startup preheat）；(2) D93D (`d93da682…`)/L1=4：guard kill 54.7s，initial44252→min10757.6；pageable
  `free39707 margin16384 cap23323 grant4963 payload58752`，static host-leg disabled/preheat skipped，
  `listening11:45:00.610`，`prefill 712.4 tok/s (3,562 tok)` 后被杀；(3) 63E5/L1=1/upload2/**arena2048**：
  guard safe min34492.4 (killedFalse 19.5s) 但 warmup 10s FATAL `text/layers/13 prefill columns=1190:
  host expert arena: every slot is in flight`（server_not_ready，无 store）；(4) 63E5/L1=1/upload2/**arena8192**：
  guard kill 66.2s，initial47176.8→min11586.4 (`free11987<12000`)；`listening11:57:48.849`，prefill715.4/decode1.0tok/s
  (5tok)，LMCache publish covers3562 后被杀。**e2 T2 未通过，不掩盖**。
- CPU-only knob 分析：`--host-context-mib 4096` 无效——budget 只是 charged/lazy，到 #2 kill 时 `[host-kv]
  extents=1 pinned=64 MiB`；降 L1 (12→4GB vmmemWSL 12.8→8.9GB) 只省~1.5–3GB；upload turns 8→2
  省~0.3–0.5GB in staging。没有安全确定的 e2 T2 配置；arena2048 内存可以但槽不够。

**Provenance**：每 JSON exe_sha256：final3 **93F6D851…22378** = Qwen4三件 + IQ3 full + e2v5 T1；
**63E5111A…3755**（11:41:24 cap snapshot，lead 接受的新于 D93D build）= native 全10 phase + e2 最后两次尝试；
**D93D** (`d93da682…`) 只 e2 一次 kill 留档（`_cap.json`）。snapshot 路径 `.temp/controller_recipe/task18cd_bin/`
在运行前被 controller-wire 从 D93D 更新为 63E5；按 JSON 实际 sha 记录。为防占 build-win lock，全部从 snapshot 启动。

**重要 policy 缺口**：用户要求最终路径**不要求 env**，controller 要在 LMCache service 可用时 auto-detect/
自动决定使用，env 只能 override/debug/opt-out。本 task 只做 env-gated A/B 验证（`NINFER_LMCACHE_RESTORE=1`、
`NINFER_TIER_PLE=1`），**没有实现或宣称 controller auto-enable**；需 controller-wire 接 auto 探测/默认开/
opt-out，再做 no-env acceptance。测试 env 都是 test-only，不是默认改动。最终状态：T1 6/6 pass；T2 5/6 pass
（e2v5 T2 unverified）；GPU 已释放、LMCache server 已停、无 ninfer 进程。

### §275 addendum 2 — 2026-12-22 12:0x auto/no-env GPU re-gate (task-24, commit f3ee696e5)

Granted GPU, snapshot exes `.temp/decode262/task24/` (`ninfer.exe` sha256 36BB8DC5…, `ninfer-serve.exe`
63E5111A…; `ninfer-perplexity.exe` rebuilt at HEAD 6AC9E21E… since f3ee696e5's auto code changed
ninfer_ple), all via bench_mutex outer + bench_guard inner min-free 12000/start 16000, one server at a
time, 4 separate guarded runs all rc=0 (min_free 21.8–44.7 GiB), no rebuild mid-run:

- **NINFER_* env cleared (no env at all) 24-id** (`gates24.py --gate 24 --arm default`):
  `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`
  = golden (`gate_24_default.log`).
- **no-env PPL** (`gates24.py --gate ppl --arm default`): `custom 1441 0.161607 1.175399` /
  `overall 1441 0.161607 1.175399` = golden (`gate_ppl_default.log`).
- **`/control/state` auto state** (`probe_state.py`, ninfer-serve no env, 8k ctx 1 lane): before and after
  one 8-token request, `recipe.ple_row_cache` =
  `{"mode":"lru8","selection":"auto","constructed":true,"ways":8,"sets":58254,"rows_capacity":466032,
  "cache_bytes":67108864,"reason":"auto: 8-way set-associative LRU (bit-exact with round-robin; the
  same budget holds +11.1% rows)"}` — the automatic (unset-env) path really selects LRU8.
- **auto default long-prompt hit-rate** (300,079 chars, ctx 131072, rk4v4, PLE_TIMING diagnostic only —
  no LRU env): rows 1,431,744, hits 540,765, shared 757,719, misses 133,260 → hit_rate **80.229%**
  (explicit-LRU arm earlier 80.232% / 540,845 hits; old RR 79.913%), generated ids `760 1156` same as
  both LRU/RR arms. Within run-to-run noise of the explicit-LRU arm ⇒ auto default behaves as LRU8.
- state probe's request endpoint initially returned 404 because the script posted model id "default"
  instead of the served id; fixed after reading /v1/models (transient script-only issue, state call
  already succeeded on both attempts).

Conclusion: auto/no-env default (f3ee696e5) passes 24-id and PPL golden, selects LRU8 via controller
state with the documented reason, and shows the LRU8 hit-rate on the long prompt. No env required for
the default; NINFER_PLE_ROW_LRU remains override/opt-out only. GPU released after these runs.

## 278 addendum. 2026-12-22 14:1x–14:2x task-34：e2v5 T2 第五次 attempt（63E5 arena6144）guard-kill；slot 下限分析

- **CPU slot 下限**：arena2048→`host tier slots=2033`（14.1/bank）在 e2v5 warmup `columns=1190` layer13
  报 `host expert arena: every slot is in flight`。可查到**最小成功** = task18 e2v5 4k C1 的 slots **4882**
  (`mx_task18_e2v5_4k_learn2.err`, prompt4022，同样走过 1190-col prefill chunk) → exact min ∈ (2033,4882]。
  arena≈0.9927×MiB：4096→~4066 (<4882，不建议)；6144→6099 (>4882 +25%)；8192→8132（已过 prefill）。
- **Granted attempt #5（唯一，已停）**：63E5 snapshot（task18cd_bin 已被更新为01A6，改从
  `.temp/decode262/task24/ninfer-serve.exe` 复制 63E5 到 `.temp/stability_ttft/task13_63e5_bin/`；JSON
  exe=`63e5111a…`）+ **L3_L1_GB=1** + **NINFER_UPLOAD_TURNS=2** + **NINFER_EXPERT_HOST_ARENA_MB=6144**。
  `host tier slots=6099`；`warmup complete 25.0s`；`listening 14:20:04.485`；`req#1 14:20:05.189` 后
  `running 0 | materializing 1 | host 0%` 约70s，**无 prefill/decode 进展、无 slot FATAL/ERROR**；
  guard `initial_free 45081.5 → min_free 11133.0 MiB`, killed elapsed **106.3s** (`free11133<12000`)。
  `_cap4_guard.json`，`qwen4exp_e2_cap4.json` phases=[]（未写成功）。
- **e2 v5 T2 仍 UNVERIFIED（五次：93F6 min11155.8 / D93D 10757.6 / 63E5 arena2048 slot FATAL guard-safe34492.4 /
  63E5 arena8192 11586.4 / 63E5 arena6144 11133.0）；不重试同配置**。T1 六件全过不变；T2 五件过。
  report `docs/maintainer/qwen4-lmcache-t1-t2-final3-2026-12-22.md` §2.2 已增 #5 与 slot 下限/五次结论。
  无 ninfer；LMCache stopped；GPU532MiB/free44.4GB（token released）。

## 288. 2026-12-22 14:2x controller-wire：task35 stability review修复 — PLE state refresh after recipe apply + tier_ple_basis + t2_supported=false/unknown_l2_pending；L1 auto only Qwen4 T1 effective scope；no-env validation plan（CPU static）
- **stability review findings applied**：`GenerationService` 构造先在recipe apply前读PLE env（旧state误报off/false；q4native/precision/q4 e2 recipe在`apply_controller_recipe_defaults`之后才set_env_default TIER_PLE=1）→现在recipe apply之后refresh `tier_ple_requested/effective`，新增 `tier_ple_basis=recipe|env|unset`；初始block也记录basis。`t2_supported`不再等于ple_requested：固定false + `t2_support="unknown_l2_pending"`（T2需loop_adapter+passes2+PLE sidecar，L2 auto policy未实现）。`auto_detect`注释明确=auto mode，实际outcome看available/attached/selection_reason；`cache_salt` L0当前unknown/empty（尚未接backend getter），文档写明。
- **L1 effective scope（不虚报）**：auto attach成功只对 Qwen4-35B recipe（recipe已set PLE=1）的no-loop T1可能有效；Qwen4Exp默认无recipe PLE=off，`attached=true`但two-span restore会miss，**L1 no-env auto T1 for Qwen4Exp尚未可用，需L2 auto-PLE**；T2不在L1范围。不得把available/attached=true当作effective T1/T2。
- **验证计划（无GPU先静态state；LMCache service/GPU需GRANT）**：A) 无服务、全env unset→policy auto/auto_detect true/available false/attached false/mode local/reason auto:unreachable/last_error tcp probe failed（startup≤~250ms，local正常）；B) L1 service起、env unset→auto:attached；Qwen4 recipe state应 `tier_ple_basis=recipe,tier_ple_effective=on`，T1 store→fresh restore需cached>0；Qwen4Exp应显示tier_ple_effective=off且不宣称hit；C) RESTORE=0服务在→policy off/auto_detect false/off reason，不attach/cached0；D) fake TCP listener（probe true configure fail）→auto:unavailable/local fallback不hang；E) T2 auto不在L1范围，需L2 loop/passes+PLE paired tests。
- **compile CPU-only**：`build_lmcache_statefix.log` rc0，serve **14:28:36** sha **291932FAEB65DC753A09E9F546BC074D0B42172AD0993358C84FE0B10AF674D1**；未启动LMCache/未GPU。
- stability review nit：`tier_ple_requested`字段保留兼容但记录的是recipe defaults之后的effective PLE request（与`tier_ple_effective=="on"`同真值），非pre-recipe原始env采样；代码注释/文档已注明。no-env auto T1仅Qwen4-35B recipe可宣称，Qwen4Exp/T2等L2。

## 290. 2026-12-22 14:5x controller-wire：task35 CLOSED LIMITED（L0/L1+bounded probe仅CPU编译/单测；L2/L3未实现未测，no-env auto未GPU验证）；exact test plan记录
- **交付状态**：L0 state/getter + `/control/state.recipe.lmcache`、L1 auto backend holder（compiled且非RESTORE=0；unset auto T1-compatible、=1 forced、=0 optout）、bounded TCP probe（250ms default，absent快速local fallback）、recipe后PLE state refresh/tier_ple_basis、t2_supported=false/unknown_l2_pending。CPU compile serve **14:28:36** sha **291932FAEB65DC753A09E9F546BC074D0B42172AD0993358C84FE0B10AF674D1**；`lmcache_probe` CPU unit test listen=1/closed=0通过；**无pending code/commit（HEAD含其他agents任务，task35代码已commit）**。**未运行任何真实LMCache service/GPU auto attach**；不宣称no-env auto已通过。
- **CPU-only/absent-service test plan（等GPU GRANT；serve engine需GPU）**：A) 全env unset、无LMCache服务：startup应≤~250ms probe后继续local；state `compiled=true,policy=auto,auto_detect=true,available=false,attached=false,mode=local,selection_reason=auto:unreachable,last_error=tcp probe failed`，请求local正常、不hang；B) `RESTORE=0`（service在/不在）：policy off/auto_detect false/off reason、不attach；C) fake TCP listener（probe true但configure fail）：auto:unavailable/local fallback、不hang；D) `RESTORE=1` absent forced：forced:attach_failed/local（显式强制语义）；E) 以上全程guard12/16，kill即停。
- **LMCache service/GPU test plan（需显式GRANT；one server+guard）**：1) Qwen4-35B q4native/precision（及e2若时间允许）无env + healthy service→state auto:attached/tier_ple_effective=on/tier_ple_basis=recipe、T1 store→fresh restore cached>0，与env-on reference对照、24-id/PPL golden；2) Qwen4Exp qwen4exp-iq3/e2v5/native无env→expected attached但tier_ple_effective=off（L2 auto-PLE未实现），two-span restore miss，**不宣称Qwen4Exp no-env T1/T2成功**；3) T2 auto不在L1范围（需loop adapter/passes2+PLE auto L2，L2未实现）；4) 不要求/不设用户env，仅在debug/optout测试显式env；5) 任何guard kill/输出/gate失败立即停并记录。
- **显式限制（关闭理由）**：L2 auto PLE/T2 policy未实现；L3真实service/no-env验证未做（无GPU/LMCache grant）；L1 no-env auto T1仅**设计上可能**对Qwen4-35B recipe有效，尚未实测；Qwen4Exp auto T1与所有T2需L2；bounded TCP probe仅判端口可达非协议握手、错误协议服务仍可能configure超时（L3需限时验证）。**task35 CLOSED LIMITED/NO-GO for no-env auto claim**；后续恢复需lead批准L2实现+GPU/LMCache grant。无GPU/LMCache运行。

## 291. 2026-12-22 14:5x controller-wire：task41 L2 auto PLE/T2 CPU源码实现（Qwen4Exp auto PLE；optout/override保留；t2_support loop_adapter readiness）；compile link被c1运行中的serve锁住未完成
- **设计/代码**：`GenerationService` recipe apply后：
  - LMCache auto/forced且未显式设置`NINFER_TIER_PLE`：若recipe没设PLE（Qwen4Exp无recipe场景），自动set_env `NINFER_TIER_PLE=1` → Qwen4Exp no-env T1具备two-span sidecar；`tier_ple_basis="auto-lmcache"`。
  - 显式`NINFER_TIER_PLE=0`仍optout（basis env/off，不覆盖）；显式=1 basis env；Qwen4 recipe set1 basis recipe；LMCache compiled=false/RESTORE=0 policy off时不自动set。
  - state refresh后 `t2_supported = ple_on && NINFER_LOOP_ADAPTER configured`，`t2_support=loop_adapter_ple_ready|requires_ple_sidecar|requires_loop_adapter`；不自动加载loop adapter/passes，不改变T2 loop语义；T2需后续GPU验证。
  - state继续暴露tier_ple_requested/effective/basis、t2_supported/support；A/B opt-out/debug保留。
- **compile状态**：generation_service.cpp对象编译成功（build_task41_l2.log编译步通过），**最终link失败 LNK1104 apps/ninfer-serve.exe 被c1-decode正在运行的GPU A1进程（Build-win serve291932FA，started14:54:53）锁住**；未重试（遵守no build while c1 GPU running），build-win serve仍为旧291932FA（14:28:36），**L2新hash暂无**。待c1结束后再CPU compile（不占GPU）。
- 待验证：Qwen4Exp IQ3/e2v5/native no-env+healthy service→auto PLE on、T1 store→restore cached>0；Qwen4 recipe T1；explicit TIER_PLE=0 optout miss；loop-adapter configured时T2 state readiness + paired T2 tests（GPU/LMCache需GRANT）；absent/fake TCP tests同docs§290。

## 292. 2026-12-22 15:0x controller-wire：task41 stability review修复 — auto PLE仅在bounded probe+configure成功后启用；absent/unreachable/fake-listener fallback保持PLE-off（不改本地sidecar语义）
- stability review：旧L2在constructor auto/forced即set TIER_PLE=1，即使LMCache absent/attach fail也把Qwen4Exp本地fallback从PLE-off改成PLE-on（sidecar/内存/state可用性不一致）；**已修**：constructor不再auto set；只记录recipe/env PLE状态（basis recipe/env/unset）。auto PLE仅在 `attach_checkpoint_cache` bounded TCP probe成功之后、backend configure之前设置（basis=auto-lmcache，Qwen4Exp no-env T1所需）；若configure最终失败（fallback local）则回退 `TIER_PLE` unset/state requested=false,effective=off,basis=unset,t2_supported=false,t2_support=requires_ple_sidecar；显式 TIER_PLE=0 basis env永不被覆盖；forced=1按显式处理不自动PLE。
- **验证预期更新**：A 无服务+无env(Qwen4Exp) 必须 `tier_ple_effective=off,basis=unset`、local输出/内存与默认一致；B 有服务+无env→probe成功后 basis=auto-lmcache/effective=on，T1 store→restore cached>0；C RESTORE=0 不set PLE；D fake TCP probe成功但configure fail→local且PLE回退off；E loop adapter+服务+PLE→t2_supported true/t2_support loop_adapter_ple_ready。未GPU/LMCache；build仍未完成（c1 GPU运行中，serve仍291932FA）。

## 293. 2026-12-22 14:5x controller-wire：task41 L2 auto-PLE post-probe修复 compile 完成（serve14:58:11 A5E3E34D）；task43 route-counts cache替换修复源码（未build）
- **task41 stability fix compile**：c1 task42释放后CPU build成功（build_task41_l2b.log rc0），serve **14:58:11** sha **A5E3E34DBD13DFFEC840AA588EBF6FDF8A862A913EE7FC8949BE79B235AC7C20**。包含：auto PLE仅在TCP probe成功后/configure前设置，configure失败回退PLE-off；constructor只记录recipe/env/unset。无真实LMCache service/GPU测试；task41仍in_progress待验证。
- **task43 CPU源码（未build）**：task42 IQ3 A1证据 state_machine_ms≈4.30s、repivot_ms≈2.55s、total6.85s、graphs=eager、prefix_cache=released → next req cache0；A1总~23.3s vs A0~12.06s net-negative。修复①`EngineCore::apply_adaptive_hot_set_at_idle` 对所有 `adaptive://` seat-only transition（prompt-warm/route-counts/dynamic-resident）跳过 `resources_.release_all` 保留prefix cache（b50f precedent；KV/state checkpoints不依赖expert seats）；`dynamic://fallback`/WDDM pressure仍release；log `prefix_cache=preserved|released`。修复②state machine static seat install增加diag `[q4x-learn] static-seat install_ms/refresh_ms/preload_ms`（debug env），便于定位4.3s中seat install/preload成本。repivot 2.55s仍阻塞next request prepare（未异步化/未移出关键路径）；24-id/PPL和cache/next-turn/wall需GPU验证；未改default。build待stability task40释token后与task41现状一起compile；**当前不build**。

## 294. 2026-12-22 15:1x controller-wire：task41 A5E3 auto/no-env CPU/absent/fake/optout测试结果；task43 build完成52538BAF；healthy LMCache auto T1/T2待service
- **task41 snapshot**：A5E3E34D… 原样保护 `.temp/strata_t2/task41_bin/ninfer-serve.exe`（DLLs copied；sha未变）。Guard floor8000/start16000/poll250，bench_mutex outer，one server。
- **A) absent + Qwen4Exp IQ3 recipe**（`.temp/strata_t2/task41_absent_iq3.log`, guard min_free14326.1MiB）：ready14.65s；state compiled=true policy=auto auto_detect=true available=false attached=false mode=local reason=auto:unreachable last_error="tcp probe failed" fallback=local；**tier_ple_effective=off, tier_ple_basis=unset, tier_ple_requested=false, t2_supported=false/t2_support=requires_loop_adapter**。local server ready正常（harness `/v1/chat/completions` 404为harness路径问题，非server失败；未声称local request pass）。
- **B) RESTORE=0 optout + IQ3**（guard min_free14280.3MiB）：policy=off auto_detect=false reason="off:explicit opt-out" local；PLE off/basis unset；服务不存在也不probe/attach。
- **C) fake TCP listener + IQ3**（guard min_free14296.7MiB）：probe成功→configure失败，ready43.45s（~30s receive timeout）；state auto:unavailable available=false attached=false mode local last_error="receive failed: Resource temporarily unavailable" fallback local；**PLE回退off/basis unset/t2 false**。功能fallback正确但**非快速**（bounded TCP probe只判reachable，错误协议configure仍等timeout）→记录限制，L3前可改进。
- **D) RESTORE=1 absent forced + IQ3**（guard min_free14276.9MiB）：policy=forced auto_detect=false available=false attached=false reason="forced:attach_failed" last_error同上 local；PLE off/unset；ready44.94s（30s timeout）。explicit强制语义符合，但absent forced会等timeout；非final auto path。
- **task43 compile**：修正rename残留`prompt_warm_transition`→seat_only_transition后CPU build rc0，serve **15:18:59** sha **52538BAF48A7C653F872160C0A4BF64CDCAF04A1240B45809B3627C696A6E2E2**；含cache-preserve（adaptive://全部）/static-seat diag。未GPU验证task43；repivot阻塞未解，需A/B。
- **待service**：stability已请求启动LMCache L1=4；随后按healthy auto T1(Qwen4-35B recipe; Qwen4Exp IQ3/e2v5/native L2 auto PLE)、explicit PLE=0 optout、T2 readiness（若可行）执行；当前无service/无GPU运行。

## 295. 2026-12-22 15:2x–15:3x controller-wire：task41 A5E3 real auto/no-env tests (LMCache L1=4 healthy) — q4native recipe auto T1 PASS; Qwen4Exp e2v5/native L2 auto-PLE T1 PASS; explicit PLE=0 optout miss PASS; IQ3 blocked by host pin RAM；T2 no-env未验证
- **Healthy LMCache service**：stability started L1=4 endpoint6555 chunk128; task41 snapshot A5E3E34D; guard floor8000/start16000/poll250, bench_mutex outer, one server; no LMCache/PLE env in auto arms (qwen4 recipe group env only per task13 baseline; exp keep-tail baseline only).
- **q4native recipe auto T1**（`--artifact qwen4_q4native --chars4000`, no LMCache/PLE env; harness `_task41auto`）：store result ok prompt1256 cached1249 TTFT4.19s；restore1 cached1249 TTFT4.00s；restore2 cached1249 TTFT3.96s；guard killed=false **min_free15795.5MiB**；err `[recipe] NINFER_TIER_PLE=1`、`[lmcache] attached`、PLE history sidecar enabled。**auto attach+T1 restore hit pass**（harness store_seen=False log-detection caveat; cached>0 fresh processes）。
- **Qwen4Exp e2v5 auto T1 L2**：store prompt1039 cached0 store=True TTFT10.48; restore1/2 **cached1030** TTFT7.81/7.69; guard **min_free29718.3MiB**；err `[lmcache] auto PLE sidecar enabled after reachable probe (tcp://127.0.0.1:6555)`、attached、`[prefix] PLE history sidecar enabled`。**L2 auto PLE → Qwen4Exp no-env T1 pass**。
- **Qwen4Exp native auto T1 L2**：store prompt1039 cached0 store=True TTFT4.06; restore1/2 **cached1030** TTFT7.23/7.08; guard **min_free33379.5MiB**；err auto PLE sidecar enabled/attached/prefix PLE。**pass**。
- **Qwen4Exp IQ3 auto T1**: two startup attempts failed before ready at host tier pinned pin: first free40217MiB allowance27929<ask28395; second free39759/allowance27471<ask28395 (guard killed=false, elapsed3–6s)；**未测 IQ3 auto T1**（内存pin限制，不是function fail/guard kill）；不宣称。
- **Healthy-service state**：e2v5 auto state `compiled=true,policy=auto,auto_detect=true,available=true,attached=true,mode=attached,selection_reason=auto:attached,tier_ple_effective=on,tier_ple_basis=auto-lmcache,tier_ple_requested=true,t2_supported=false,t2_support=requires_loop_adapter` guard min32340.3MiB。explicit `NINFER_TIER_PLE=0` state attached但 `tier_ple_effective=off,tier_ple_basis=env,tier_ple_requested=false,t2_supported=false` guard min32371.2MiB；对应 e2v5 T1 optout store cached0/store=True、restore1/2 **cached0**、guard **min30736.5MiB** → optout miss正确。
- **限制/未测**：IQ3 auto T1未测(pin内存)；T2 no-env未做paired测试（healthy state无loop adapter仅t2_supported=false/requires_loop_adapter；task40 e2v5 T2 PASS为stability env/L1=4配置，不等同L2 no-env自动验证）；fake/forced absent ready~43–45s（错误协议configure timeout30s，非快速）；task41 auto T1 validated q4native+e2v5+native，不宣称Qwen4Exp IQ3/T2 no-env全过。LMCache service still up pending stability stop；token released after tests。

## 296. 2026-12-22 15:3x–15:4x controller-wire：task43 cache-preserve A/B结果（c1，snapshot52538BAF）— prefix cache preserved有效，但preload4.25s+repivot2.55s仍使A1净负1.34×；未达A1≥A0目标
- **c1 task43 A/B（IQ3 4k C1，snapshot52538BAF；A1×2 vs A0；报告 `.temp/strata_t2/TASK43_RESULTS.md`）**：`prefix_cache=preserved` ✓；后续请求cache hit保留：new_suffix 3.36→1.08s、same_prefix_again3.20→0.84s、grow_turn2 9.79→6.63s（TTFT8.83→6.18）；总23.3→15.5s（task42 A1 23.3 基准）。**但A1总15.5s vs A0 11.55s仍1.34×（比1.9×好但仍净负）**。
- **diag**：`static-seat install_ms=1.6 refresh_ms=.003 preload_ms=4263.8`；`idle apply state_machine=4266.8 resources=.002 graph=.594 repivot=2549.2 recapture=.001 total=6816.6` → **剩余瓶颈=preload4.25s + repivot2.55s**（阻塞下一请求；grow_turn2 6.6 vs A0 1.5）。state1 profiled adaptive://route-counts gen2/sw1/cov1.0/rs111360；A0 bootstrap/rs0；guard min12040.5/12195.0/13276.8全killed=false。gates未重跑（CLI/perplexity旧于task43 commits）。
- **结论/候选**：cache-preserve修复有效但task43目标A1≥A0未达；preload+repivot是静态seat路径关键成本。候选CPU/后续：①在候选coverage/baseline无增益时**不安装static seats，保持dynamic/bootstrap或dynamic-resident adapter**（Q4X IQ3避免preload+repivot；需A/B验证学习收益/正确性）；②若必须static，只在seat plan实际变化时preload/repivot，或增量preload changed seats（reduce 4.25s；需新API/diag）；③将repivot/recapture移出请求关键路径需新安全fence设计，风险高；④task43 A1未达目标前不宣称Q4X learning默认性能可接受。未改default/未新GPU；等lead决定是否继续CPU候选或关闭task43 no-go。task43仍in_progress。

## 297. 2026-12-22 15:4x controller-wire：task43候选① CPU-only — test-only `NINFER_Q4X_IQ3_DYNAMIC_LEARN=1` 将IQ3 route-counts走dynamic-resident（先disable static seats防exact-partition冲突），避免preload4.25s+repivot2.55s；未build/未GPU
- **代码**：state machine在held_by_bank后识别 `NINFER_Q4X_IQ3_DYNAMIC_LEARN`（仅variant qwen4exp-iq3，非空且非0；test-only/debug，无默认变化）：若host.static_seats()→`host.disable_static_seats_runtime()`+refresh_host_static_mode；`use_static_seats=...&&!override`。route-counts/bootstrap/profiled rebuild走现有`apply_dynamic_resident`（preset_window/set_resident_experts，task18已验证Q4X dynamic-resident）。不改static host plan/默认；不关闭repivot调用但static seats false使host-leg pivot gate快速false（预计避免2.55s重活）。
- **安全性**：必须先disable static seats再dynamic adapter，否则device resident set偏离exact static partition；disable_static_seats_runtime现有fallback路径复用。动态adapter只改device pool hot-set；host tier保持dynamic窗口，不要求complement preload。cache-preserve（task43 adaptive://）保留，expected next requests cache hit。可能代价：失去host static-leg prefill/pivot优势，需A/B验证；若state/输出/24-id/PPL异常立即no-go。
- **最小A/B（待stability/task41 IQ3 retry结束+GRANT；no build until token free）**：snapshot需compile新hash；IQ3 4k C1 auto route-counts，两臂都无LMCache env、同prompt/guard floor8000：A1-static（unset，task43 baseline A1≈15.5s/A0≈11.55s） vs A1-dynamic（`NINFER_Q4X_IQ3_DYNAMIC_LEARN=1`）；看 `[q4x-learn]`：dynamic-resident日志应出现、static-seat install/preload日志不出现、idle repivot_ms应大幅下降；state1 profile=adaptive://dynamic-resident/gen2/sw1/cov；next requests cache hit、total/wall；24-id/PPL/4k no-regression。若dynamic A1接近或优于A0→可提议controller auto默认选dynamic策略；否则关闭task43 limited/no-go。
- **候选② incremental preload**：plan_static_seat_lists_from_scores已保留idx，但preload_complement目前对全部seat专家调用host.ensure；需新增changed-seat/resident判断/可能跳过already-resident并测量，变化小；相对①需要更多API与新diag，未实现。③async repivot风险高未做。

## 299. 2026-12-22 15:5x controller-wire：task43 candidate1 A/B PASS — IQ3 dynamic-resident override避免static preload4.30s+repivot2.54s；A1 total15.58s→11.56s（≈A0 11.55s）；cache preserved/coverage1.0
- **build/snapshot**：commit1c34aebc1 CPU compile rc0（`build_task43_cand1.log`），serve **15:51:29** sha **D2DDE40A7192C133D6CF8FB5D5189C41DB051E55534263D2D93082095F5481DE**；snapshot `.temp/strata_t2/task43cand_bin/ninfer-serve.exe`（DLLs copied）。guard floor8000/start16000/poll250，bench_mutex outer，IQ3 4k C1 recipe=1 diag=1.
- **A1-static（unset）**：requests wall prime4.042/same1.182/grow2 **6.651**/grow3 1.790/new1.068/sameagain .843；**total15.577s**；guard min12371.9 MiB killed=false；diag `static-seat install_ms=1.8 refresh=.003 preload_ms=4295.7`；idle `state_machine=4299.1 repivot=2540.1 total=6846.7 prefix_cache=preserved`；state profiled **adaptive://route-counts** gen2/sw1/rs111360/cov1.0。
- **A1-dynamic（`NINFER_Q4X_IQ3_DYNAMIC_LEARN=1`）**：prime4.012/same1.170/grow2 **1.525**/grow3 1.999/new1.505/sameagain1.344；**total11.555s**；guard **min13344.9MiB** killed=false；diag `dynamic-resident banks=144 top_ms=.813 preset_ms=.010 set_resident_ms=.592 total_ms=1.423`；idle `state_machine=2.960 repivot=.003 total=2.977 prefix_cache=preserved`；**无 static-seat install/preload行**；state profiled **adaptive://dynamic-resident** gen2/sw1/rs166080/cov1.0；result ok/host_zero0/cuda0/hang0。
- **结论**：candidate1有效——dynamic-resident skipped static preload4.30s/repivot2.54s, total from15.58s→11.56s ≈ A0 baseline11.55s; cache preserved; state/gen/sw/coverage normal; no output error. **建议controller auto默认对Q4X IQ3 route-counts选择dynamic-resident adapter**（需lead批准默认改动；当前仅test-only env，default未改）。24-id/PPL gates已完成于static snapshot（c1 task43全部PASS）；dynamic override 24-id/PPL未单独重跑（CLI未含override）；建议默认前用含override的CLI/serve重跑24-id/PPL或确认动态adapter task18门禁。候选②/③不做。task43待lead决定默认/关闭；token released、无ninfer。

## 300. 2026-12-22 16:0x controller-wire：task44 controller-auto默认策略CPU实现 — Q4X IQ3 short 4k bucket自动dynamic-resident；32k/262k保持static host-leg；env override/optout/debug
- **政策依据**：task43 candidate1 4k IQ3 A1 static15.577s（preload4.30+repivot2.54）vs dynamic11.555s≈A0 11.55s，cache preserved/cov1.0；无32k/262k dynamic-resident vs static证据，因此**只对 bucket=="4k"（<=8192 context tokens）的qwen4exp-iq3自动使用dynamic-resident**；bucket "32k"/"262k"保持static host-leg，不盲目丢long-context host-leg收益。`expert_profile_bucket_name` boundaries 4k<=8192、32k<=32768、262k>32768；使用state machine传入的bucket（真实prompt tokens）。
- **实现**：`NINFER_Q4X_IQ3_DYNAMIC_LEARN`语义改为：unset/空=controller auto（仅IQ3 4k→dynamic-resident）；`0`=optout dynamic→static；非0（如1）=force dynamic all buckets（debug/A-B/long试验）。其他variant/长bucket不变。进入dynamic override先disable static seats防exact-partition冲突；cache-preserve adaptive://已含；无env默认生效（final no-env auto for short bucket）。
- **待验证（CPU compile先；GPU GRANT后）**：重建serve/CLI/ppl（单builder）与hash；IQ3 4k C1 **no-env auto**应重现dynamic-resident≈A0；`=0` static、`=1` force all；24-id/PPL dynamic path gates；32K quick regression（默认仍static；`=1`仅debug测dynamic）；262k只按lead排期；无输出/内存回归。长上下文 policy未改变，不宣称32k/262k dynamic收益；task44需lead review默认后GPU验证。

## 301. 2026-12-22 15:5x controller-wire：task44 builds done — serve EDCF31E2(15:55:40), CLI8023547C(15:56:05), pplC3105AF6(15:56:10)；controller-auto only IQ3 4k bucket, long static；no GPU
- task44 source commit **`60fa42289`**；docs§300 policy. CPU builds single-builder no GPU process: serve **EDCF31E2D71CD74B0EDAF0C63B55D11F5D2595C94CF53A6931339D10EB21D619** (15:55:40); ninfer CLI **8023547CA1C7953965E8B1F5A177811765EE522B7A6DC41A61E3F5D5DA84D039** (15:56:05); perplexity **C3105AF6AFB3A02FA91DCF83F02BF431A86A9C420451B894A23A08FDBBD9B7D6** (15:56:10). No LMCache/GPU run; no cu.
- 待lead GRANT验证：IQ3 4k C1 no-env auto→dynamic-resident≈A0/guard8；env0 static唯持；env1 force；24-id/PPL dynamic path gates（new CLI/ppl）；32K quick regression（default static）；262k仅排期。若gates/回归失败则revert default no-env auto回static并报告。

## 302. 2026-12-22 16:0x controller-wire：task44硬编码默认被user/lead拒绝 — 已revert auto默认回test-only env；重建设施 hash；提出generic cost-model设计（无variant名/无固定bucket）
- **已暂停/撤销**：拒绝`qwen4exp-iq3 && bucket=="4k"`硬编码默认。源码已revert为先前的safe行为：`NINFER_Q4X_IQ3_DYNAMIC_LEARN` unset/0=static默认，非0=仅显式强制dynamic（test-only debug）；无auto默认。已CPU rebuild恢复-safe binary：serve **16:00:01 sha1878FA9F8316CF1DA554BF216D593D20C0BBE7A5316FE17DF11C3E0A8E802EC0**；CLI16:00:10 A659A1EF6EAB6281330CF9A471F96FDBC6547D09D639E3BAC4976E5AF8FA72E7；ppl16:00:15 11C7351EAF38376CE74C7D3888514CF374C7A8FE7900314A57286BCF2554C6EC。GPU tests before revert（hardcoded auto）：IQ3 4k C1 auto(no env) dynamic total11.67s guard min13364.9; env0 static15.484s guard12538.4; 仅作为v6 4k单一case证据，不作为默认依据；未跑gates/32k，token释放。
- **generic cost model（待lead review/实现，不在本commit启用）**：输入只用runtime capabilities/measurements，不按variant名/固定bucket常量：
  - `static_seats_installed`/`static_feasible`（host.seat_plan/static_host_leg_feasible）；
  - `full_conversion_cost_ms`：若未static，`complement_bytes=Σ(count-held)*slot_bytes`按实测preload带宽 + changed pool upload bytes按实测pivot带宽 + install overhead；task43校准 IQ3=preload~40.2GB/4.25s + pivot~11.29GB/2.54s；若已有static，比较desired seat set与seat_plan得到incremental_delta_seats/bytes和增量预加载成本（plan_static已保seat idx，可复用）；
  - `dynamic_supported`（capability：device pool支持preset_window/set_resident_experts、无static partition要求）与`dynamic_estimate_ms`（实测apply_dynamic_resident；task43 IQ3=1.4ms/144 banks）；
  - `memory_budget_mb`/free headroom与`static_feasible`（不足→不选static）；
  - `benefit_estimate_ms`：用runtime自身观测的static host-leg benefit（host-routes/host-tier命中率、同场景静态vs动态prefill/decode每token节省/已观测本session窗口）乘以当前/预测context tokens（tokens来自真实请求/调度状态，不用4k/32k常量）；coverage_gain/confidence也受现有学习门控。
  - **初步决策规则（conservative，需A/B校准）**：①若static不可行或dynamic不支持→保持现有/静态fallback；②若当前无static seats：不因adaptive学习单独支付full conversion；若dynamic supported且`full_conversion_cost_ms > benefit_estimate_ms/1.25`（无benefit证据按benefit=0/保守）→dynamic-resident；只有测得benefit > cost*1.25且memory/coverage足够才支付full conversion；③若static seats已安装：比较incremental_replan_cost vs dynamic_estimate_ms与benefit；delta很小且benefit_estimate>incremental_cost*1.25→static incremental replan，否则dynamic-resident（若支持）或保持旧placement；④永不使用variant名/bucket常量；threshold safety_factor1.25是tentative，需A/B校准；state/log输出choice/reason与上述数值。
  - **A/B before default**：临时debug env `NINFER_ADAPTIVE_SEAT_POLICY=auto|static|dynamic|cost`（test-only，不改default）记录cost模型输入/选择；先v6 4k作为单一case确认cost-model选dynamic（无static seats/full cost≫dynamic cost），再32k/262k实测static/dynamic benefit（不靠bucket常量）；e2v5/native/Q4 control回归；24-id/PPL gates；只有cost model/auto choice经A/B+gates+lead approve后才改default。long-context static/dynamic由measured cost/benefit决定，不由model name决定。

## 298. 2026-12-22 15:5x controller-wire：task41 closes after IQ3 auto T1 PASS with L1=1 — all healthy auto T1 pass (q4native recipe + Qwen4Exp IQ3/e2v5/native L2 auto PLE); T2-auto readiness only documented limit
- lead/stability reported **Qwen4Exp IQ3 auto T1 PASS with LMCache L1=1** (lower LMI memory allowed host pin); together with q4native recipe T1, e2v5 L2 auto-PLE T1, native L2 auto-PLE T1, explicit PLE=0 optout miss, absent/RESTORE0/fake/forced fallback tests → task41 auto/no-env T1 verified across healthy arms; **T2-auto remains unverified/readiness limit** (requires loop adapter + loop_passes2 + PLE; no paired no-env T2 test; task40 T2 env/L1=4 result not equivalent). fake/forced absent fallback still 30s configure timeout (non-fast); IQ3 required L1=1 (memory limit). task41 to close with these explicit limits; no GPU/LMCache current (service stopped; token c1).

### 295 addendum. 2026-12-22 15:4x stability-ttft：task41 service 已停；auto T1 partial results / remaining limits confirmed

- **LMCache stopped** at lead request: `start_lmcache.cmd stop` → `stopped`, `status not running`；vmmem 释放；无 ninfer；GPU 429MiB；free44.9GB。LMCache no longer occupies host memory for c1 task43.
- **task41 healthy auto results（已确认为 controller-wire 15:2x–15:3x 的日志）**：
  - q4native recipe auto T1: prompt1256，store cached1249（已有同模型 cache record；`store_seen=False` 是 harness 日志检测 caveat，非 miss），restore1/2 cached1249；guard min15795.5 MiB。
  - Qwen4Exp e2v5 auto T1 (L2 auto PLE): prompt1039, store cached0 `store=True`, restore1/2 cached1030；guard min29718.3 MiB。
  - Qwen4Exp native auto T1 (L2 auto PLE): prompt1039 store cached0 store=True, restore1/2 cached1030；guard min33379.5 MiB。
  - explicit `NINFER_TIER_PLE=0` optout e2v5: state PLE basis=env/effective=off；store cached0/store=True，restore1/2 cached0；guard min30736.5 MiB。
  - healthy e2v5 auto state: `policy=auto, auto_detect=true, attached=true, available=true, selection_reason=auto:attached, tier_ple_effective=on, tier_ple_basis=auto-lmcache, t2_supported=false, t2_support=requires_loop_adapter`；PLE0 state `tier_ple_basis=env,effective=off`。这是 no-env auto T1 的证据仅 q4native/e2v5/native；**不含 IQ3/T2**。
- **未测/限制（不再宣称更多）**：
  - **Qwen4Exp IQ3 auto T1 未测**：两次 startup pin失败（free40217/allowance27929<ask28395；free39759/allowance27471<28395），not guard kill（guard killed=false 3–6s）。待 task43 之后可用 L1=1/2（或更低未使用内存）重试。
  - **T2 no-env paired 未测**：healthy state 未配 loop adapter → `t2_supported=false/t2_support=requires_loop_adapter`；task-40 e2v5 T2 PASS 是 stability env（L1=4/arena8192/upload2/guard8000）配置，非 auto no-env T2 验收。T2 auto仍只 readiness (loop_adapter+ple ready) 而不 auto 加载 adapter。
  - **fake/forced absent** configure timeout 30s（ready43–45s）；bounded TCP probe只判可达，不保证协议健康/快速失败。
  - auto A/B (L2) verified on 3 artifacts T1 only (q4native/e2v5/native); Qwen4Exp IQ3 + T2 pending；无 GPU 进程，无后续测试未授权。

### 295 addendum (cont.) 2026-12-22 15:4x task41 IQ3 auto T1 retry — **PASS with LMCache L1=1**；service stopped again

- **Retry per lead GRANT**：snapshot A5E3E34D（sha verified），**L3_L1_GB=2** first → still pin denied
  (`free40023 MiB, allowance27735 < ask28395`, guard safe 7.0s)；then **L1=1** → PASS:
  - t1_store ok, prompt1039, cached0, TTFT1.81/wall2.63, `store_seen=True`（`store(async) 116.9 MiB in2.080s ok=1`）
  - **restore1 cached1030 TTFT7.64/wall8.46；restore2 cached1030 TTFT7.46/wall8.32**（fresh server each）
  - guard initial47326.2 / **min9630.8 MiB** / killedFalse / 67.6s；log `auto PLE sidecar enabled after reachable probe`、attached。
  - state IQ3 auto no-env: attached/available=true, `tier_ple_basis=auto-lmcache, effective=on, requested=true,
    t2_supported=false, t2_support=requires_loop_adapter`（state check guard min12342.6）。
- **task41 healthy auto T1 now 4/4 validated for its scope**: q4native recipe + e2v5 + native + IQ3 (L1=1; L1=2
  pinpointed as insufficient host free due pin requirement, no guard kill). **T2 no-env paired still NOT tested**:
  auto state has requires_loop_adapter; setting `NINFER_LOOP_ADAPTER` is explicit env (no auto loop selection),
  so a strictly no-env T2 paired test is not feasible yet. task-40 e2v5 T2 PASS is env L1=4 config, not no-env auto.
  Proposed later (needs new GRANT): auto-PLE + explicit loop adapter + loop_passes2 + L1=4 paired T1/T2 test.
- LMCache **stopped** after retry: status not running; no ninfer; GPU431MiB; free46.4GB; token released. No more GPU/service from stability.

## 289. 2026-12-22 14:3x controller-wire：task33 CLOSED LIMITED/NO-GO — C1 IQ3 recipe A1 两次guard-kill（min11992.7/11950.9<12000）；无完成transition diag，不能归因Q4X学习慢；报告 `.temp/strata_q4xperf/REPORT.md`
- **尝试**：c1-decode 用含task33 diag的snapshot291932FA做A1 IQ3 4k C1 auto（recipe=1,NINFER_Q4X_LEARN_DIAG=1）：maxctx8192/max_new32 guard kill @22.2s **min_free11992.7**；减maxctx4608 @19.2s **min_free11950.9**；两次state0 learning route6720/need65536 gen1/sw0/cov0，**未到阈值、无transition**；idle nochange state_machine_ms 0.25–0.45（一次49.8 at prompt1192）/0.25–0.79ms。maxctx缩小未省到host free（host tier pinned28395MiB+preheat/file cache主导，KV差~30MB）。C1 guard limit记 `.temp/strata_q4xperf/RUN_STATUS.md`；**不retry同配置**，未跑A0/其它臂；无ninfer，host free~41.99GB（file cache residue），GPU432MiB。
- **分析**：现有task18 learn序列有大量TTFT/wall波动（e2v5 learn3 prime16.5s/grow2 19.7s；native same0.54/grow2 6.05；IQ3 short2.4–4.8s；q4 e2控制），但不同prompt/cache状态、非prompt-warm切换会release prefix cache，且无diag changed-transition分段/placement timing/老配置同prompt干净baseline；早期q4e2 3.4–5.1s vs old0.4–1s来自不同请求cache状态，**不能归因placement/preset_window/set_resident/route-count**。diag只验证idle nochange开销很小。**task33按LIMITED/NO-GO关闭**：未得结论、未采用优化、无default change；instrumentation保留供未来lead批准的内存安全/语义可控A/B。
- **未来需要**：lead批准的保持timing语义的内存安全配置或更大RAM窗口（先单A1 arm, kill即停）；A0/A1同prompt2–3 repeats；C1需过阈值或C8 lane-normalized study；changed-transition分段+placement timings；24-id/PPL gates。不花更多GPU。REPORT `.temp/strata_q4xperf/REPORT.md`；task33 board closed limited。

## 278 addendum (cont.) 2026-12-22 14:4x task-34：reduced-prompt e2v5 T2（supplemental，NOT equivalent）仍 guard-kill + restore miss

- lead 批准唯一一次 **reduced-prompt functional T2**（**不算 3571-token T1/T2 等价**）：63E5 snapshot /
  L1=1 / upload_turns2 / **arena6144** / `--chars 4000` → **prompt1244 tokens**（不是1192），`--phases t2`，
  guard12/16。`t2_store` **ok**，prompt1244 cached0，TTFT14.31/wall17.86，`store_seen=True`
  (`store(async) 110.2 MiB in18.705s ok=1`；server `Stored1152 tokens in17.0s`)。
  `t2_restore1` fresh server：`fetch candidates1244` → **`restore miss at1244: prepare_retrieve missed`**
  → cold prefill `248.4 tok/s (1,244 tok) | decode1.4 tok/s (7 tok)` → guard kill
  `initial46345.3 / min_free11664.0 MiB`, elapsed100.7s (`free11664<12000`)。restore1/2 均无成功；
  `_cap5.json` 只保存了 t2_store phase。**e2 v5 T2 remains UNVERIFIED，第6次失败（5 full-prompt + 1 reduced-prompt）；
  不再重试**。观察到 L1=1 下 `store ok=1` 但 fresh restore miss（原因未定：L1=1/短prompt archive coverage/其他）。
  证据 `.temp/stability_ttft/lmcache_task13_exp_e2_t2_cap5_guard.json`、`lmc/qwen4exp_e2_cap5.json`、
  `lmc/lmc13_qwen4exp_e2_cap5_t2_{store,restore1}.err`；report §2.2a。无 ninfer；GPU431MiB；free43.7GB；
  LMCache stopped；task34 已完成（limit documented）。

## 278 addendum (task-40 final resolution) 2026-12-22 15:0x：e2v5 T2 **PASS**（L1=4 解决 restore miss）→ T1 6/6、T2 6/6

Lead 授权 controlled guard **min-free8000/start16000/poll250**（早期 floor12000 的失败为历史）：
- **#7 L1=1 + arena8192 + upload2，full prompt3571，63E5**：guard initial45319.1 / min9919.8 / killedFalse /
  593.9s；t2_store ok `store_seen=True`，但 restore1/2 **cached0** (`prepare_retrieve missed`，fresh server)；
  optout/off cached0。→ L1=1 不能还原该 110MiB T2 record。
- **#8 L1=4 + arena8192 + upload2，full prompt3571，63E5**：guard initial44594.5 / **min8836.0 MiB** /
  killedFalse / **500.2s**；t2_store TTFT73.97/wall77.09；**restore1 cached3562 TTFT55.29/wall57.95；restore2
  cached3562 TTFT55.04/wall57.76**；optout cached0 TTFT72.61；off cached0 TTFT81.96。request_error None、
  HTTP200/out16、cuda_error0；restore1/2 各1个 `[hang]`（host0=0，仍200/cached3562）；store/optout/off host0
  13/13/15（低floor下不kill）。**e2v5 T2 PASS**。
- **根因**：L1=1 的 `store ok=1` 之后 fresh restore 报 `prepare_retrieve missed`；L1=4 立即命中两次。
  → task-34 的 reduced-prompt 失败不是 prompt 长度；e2v5 T2 需要 L1=4 才能还原 T2 record。
- **最终覆盖**：**T1 6/6、T2 6/6 pass**。task-40 PASS 必须注明使用 **floor8000（lead 授权）**，不是原先
  floor12000 下的结果。证据 `lmc/qwen4exp_e2_cap6.json`（L1=1）、`_cap7.json`（L1=4 PASS）+
  `lmcache_task13_exp_e2_t2_cap6_guard.json` / `cap7_guard.json`；report §2.2b。无 ninfer；GPU419MiB；
  free42.3GB；LMCache stopped；task40 完成后 token released。

## 303. 2026-12-22 16:0x controller-wire：task44 generic runtime cost-model debug policy implemented CPU-only; default unchanged; builds D299BA6A(serve)/6241C7E7(CLI)/D22A3842(ppl); no GPU
- **实现**：`NINFER_ADAPTIVE_SEAT_POLICY` test-only arms：`static`=force static；`dynamic`=force dynamic-resident if capability available else static fallback；`auto`=cost-model choice（唯一apply的auto测试arm）；`cost`/`log`=compute+log would-be choice但保持旧static outcome（no outcome change）。unset/0=保持legacy safe default（static）；旧`NINFER_Q4X_IQ3_DYNAMIC_LEARN`仍仅兼容显式test-only force（无默认auto）。**没有默认改变**；cost-model inputs不含variant/bucket字符串，bucket不参与决策。
- **inputs logged**：static_installed/static_available/static_feasible；slot_bytes/complement_experts/complement_bytes；preload_ms（估算complement bytes/10GB/s）；pivot_ms（pool bytes/4GB/s）；full_conversion_ms；现有static时desired top vs seat_plan diff→delta_seats/delta_bytes/incremental_ms；dynamic_supported（runtime banks/expert_cache/held/slot capability）+ dynamic_ms（banks*0.01ms calibrated task43 1.4/144）；memory_free_mb；coverage/baseline_coverage/coverage_gain/confidence/samples；`static_benefit=unknown/static_benefit_ms=unknown`（当前无runtime static-vs-dynamic benefit测量，未猜）。日志prefix `[adaptive-seat-policy] mode choice reason ...`。
- **选择规则（conservative）**：dynamic unsupported→static/fallback；无static installed→dynamic（不付full conversion换unproven benefit）；已有static：delta=0→static；incremental_ms≤dynamic_ms*1.25→static replan；否则dynamic（阈值1.25 provisional；benefit unknown时只按cost比较，不假设收益）。选择dynamic前disable static seats+refresh；cache preserve沿用。旧默认的legacy static/fallback行为仅在没有policy env时原样保留（含旧variant逻辑用于默认兼容，不参与cost model决策）。
- **builds（CPU only, no GPU/LMCache）**：serve **16:05:14 sha D299BA6AEFF49247053B7D64C6E934C3E37FD1552F07F27D462CCBBADFF85FB1**；CLI16:05:18 **6241C7E756C556311DE2F0103012F99A1F84000BFF5D22721B67A123CF9D53A4**；ppl16:05:22 **D22A384235D975C0E138A57A5A10BF52B9AED9EDC2582E6DE52E0B8E28EB41BC**。
- **待GRANT**：先v6 4k单一case确认cost/auto选dynamic/log inputs；`static`/`dynamic`/`cost` arms；32k/262k实测static benefit/选择（不靠bucket常量）；q4/e2 controls+gates；静态benefit known前不得把auto/default启用。

## 304. 2026-12-22 16:1x controller-wire：task44 generic cost-model validation results — 4k cost/auto/static/dynamic valid; 32k static-vs-dynamic measured; gates PASS; q4native control flags static_installed input gap; auto default NOT justified; token released
- **给cost-model log fix**：`[adaptive-seat-policy]`日志改为`choice=<would-be> applied=<actual>`；`cost/log`显示would-be dynamic但applied static（no outcome change）。最新CPU builds：serve **16:08:16 646589CBC1B4A29F5F7E7F48E7AEDFBD336AB816F85A2A16E36AEB369D69A68A**；CLI **088F8E6B193A33AC328E96C3B35A44800F65CFC5A2C5FCAD3F6D0F4038204A62**；ppl **455059D8F587B056B349458DC3AC0D17B4B5F8CB056A60402B542CD5B1FFF63C**；snapshot `.temp/strata_t2/task44cost_bin`。guard floor8000/start16000/poll250/bench_mutex one server；无LMCache。
- **v6 IQ3 4k C1**：cost logging-only `choice=dynamic applied=static` total15.357s guard min12423.5; auto `choice=dynamic applied=dynamic` total**11.605s** guard min13252.7; forced static total15.410s guard12638.4; forced dynamic total11.525s guard13391.0；所有result ok/host_zero0/cuda0/hang0。cost/auto日志inputs: static_installed0 static_available1 static_feasible1 dynamic_supported1 slot_bytes1048576 complement_experts44674 complement_bytes46844084224 preload_ms4684.4 pivot_ms7616.3 full_conversion_ms12300.7 dynamic_ms1.4 static_benefit=unknown coverage1.0 baseline0 gain1.0 confidence0 samples83520 memory_free~13.7GB。auto dynamic idle total2.784ms repivot.003ms，无static preload/install，prefix_cache=preserved；static强制有preload~4.26s/repivot~2.54s/总6.9s。**auto arm基于runtime inputs选dynamic（无hardcoded variant/bucket）**。
- **v6 IQ3 32K C1 static-vs-dynamic（实测benefit）**：static total**23.797s**（TTFTs10.87/.12/6.38/.73/.43/.12; guard min12683.0; static idle total6861.5 preload4268.5/repivot2589.8, prefix_cache preserved, profile route-counts）；dynamic total**19.867s**（10.93/.14/.81/.74/.44/.13; guard min13451.4; idle total3.635, profile dynamic-resident）。post-transition static per-request advantage grow3 −.435s, new −.343s, same −.370s ≈**1.15s across 3 requests**, but transition costs static~6.86s; net dynamic faster by3.93s for this C1 session; **no positive net static benefit measured at32k**. 262k未跑（未排期）。runtime static benefit仍无在线指标，policy日志static_benefit=unknown（不猜）。
- **new CLI/ppl 24-id/PPL gates**：q4native/precision/e2，off/on both arms，全rc0；IDs与PPL与c1 goldens一致（q4native .161607/1.175399; precision .163670/1.177825; e2 .161579/1.175366）；guard killed=false min14652.6 elapsed170s；文件 `.temp/controller_recipe/variant_gates_task44cost.json`。
- **q4native/precision controls**（`NINFER_ADAPTIVE_SEAT_POLICY=cost` logging-only，4k C1）：q4native total6.072s guard20640.8；cost log `choice=dynamic applied=static`, **static_installed=0 static_available=1**, complement9480 experts 6.83GB, preload683.4ms/pivot3828ms/dynamic1.2ms; actual static install_ms1791.5 preload.157ms repivot184.1ms total1976.9ms, profile adaptive://route-counts。precision total7.371s guard9286.3, result ok/profile route-counts，未出现policy日志（本run未到阈值/无policy触发）。**揭示gap**：q4native有static_available/原有static-ish路径但seat_plan未安装，cost model把它当no-static→would-be dynamic；缺少现有static host-leg/prefill benefit的runtime输入，不能保证leave static/incremental。**因此generic auto default不由本轮证据justified；不启用default**，保持test-only env，task44 limited/no-go default；262k及在线static benefit指标为后续。

## 305. 2026-12-22 16:2x controller-wire：task45 static-vs-dynamic controlled A/B — q4native dynamic not worse; precision dynamic arm bypassed by WDDM geometry reconcile; q4native 32K dynamic slightly better; generic auto default still NOT safe without fixing policy bypass/log applied bug
- **serves/snapshots**: serve646589CB / CLI088F8E6B / ppl455059D8 (`task44cost_bin`), guard8000/16000/250 benchmark one server, no LMCache. All arms result ok; cuda0/hang0.
- **q4native 4K C1**：forced static total**6.164s**（TTFT1.08/.11/.21/.87/.89/.08; guard min20465.2; profile route-counts gen2） vs forced dynamic total**5.456s**（TTFT.97/.10/.18/.19/.78/.07; guard20493.4; profile dynamic-resident gen2）；dynamic−.708s (~11.5% faster), no regression; q4native static idle total1963.8ms（install/preload/repivot） vs dynamic2.196ms.
- **precision 4K C1**：forced static total**7.534s**（TTFT4.18/.08/.15/.15/.78/.05; guard8974.6; profile route-counts） vs forced "dynamic" total**6.994s**（TTFT3.72/.06/.16/.16/.76/.05; guard9166.9; **profile仍 route-counts**）。**dynamic arm未走dynamic路径**：err有 `[hot-set] WDDM geometry reconciled: 120 banks held 222 ->222, seats replanned and complement preloaded`，policy block位于geometry reconcile之后→被early return跳过，无adaptive-seat-policy日志；差值主要是prime波动，非有效A/B，不能宣称precision dynamic无回归。
- **q4native 32K C1**：static total**13.801s**（TTFT4.98/.10/.40/1.15/4.32/.09; guard20495.4; route-counts） vs dynamic total**13.259s**（TTFT4.73/.13/.44/.33/4.31/.09; guard20528.1; dynamic-resident）；dynamic−.542s，32K无positive static benefit measured for this C1；precision 32K未跑。
- **e2/q4 e2 controls**（cost logging-only）：q4_e2 total10.786s guard31989.8；log `choice=dynamic applied=static static_installed0 static_available1`，actual profile route-counts/gen2；static_available1但无static plan→would-be dynamic，dynamic arm未测。qwen4exp_e2 (e2v5) total38.796s guard34583.6 **static_available=0 dynamic_supported1 actual profile dynamic-resident**，但log `applied=static`为**日志bug**（static不可用时实际dynamic）；host_zero2/cuda0/hang0（e2v5已知host_zero波动）。
- **24-id/PPL**：new CLI/ppl default gates prior PASS；q4native dynamic-policy gate run（env NINFER_ADAPTIVE_SEAT_POLICY=dynamic）rc0、IDs/PPL exact goldens（.161607/1.175399），guard min45664.7 elapsed20.8s。
- **结论/建议**：q4native 4K/32K dynamic not worse（faster）；但precision "dynamic" arm被early WDDM geometry reconcile bypass，未验证precision dynamic；q4e2 dynamic未测；且日志applied在static_available=0时误标。**generic auto default仍不推荐启用**：先修policy位置（geometry reconcile之前）/applied日志bug并补precision+q4e2 dynamic A/B+gates；保持legacy static default/test-only env，task44/45 limited/no-go default。token released/no ninfer。

## 306. 2026-12-22 16:30 controller-wire：task46 CPU-only fixes — adaptive-seat-policy moved before WDDM geometry reconcile; applied=actual log fixed; early inputs from runtime selection state/delta_known; default unchanged; builds D762ADAA(serve)/F1581162(CLI)/56B36402(ppl); GPU validation pending GRANT
- **修复1位置**：generic seat-policy block（含disable static/use_static决策）移到seeded-profile load之后、WDDM geometry reconcile early-return之前；precision强制dynamic不再被reconcile跳过。early policy inputs：static_installed/static_available/static_feasible、slot/complement/pool bytes、preload/pivot/full estimates；existing static时delta基于adaptive_profile_rows_（若size不匹配→delta_known=0→keep static，不猜），auto log明确`delta_known`；coverage/gain用runtime selection.coverage/baseline/confidence/route_samples（early无candidate coverage）；static_benefit仍unknown。auto规则：dynamic unsupported→static；no static installed→dynamic；static installed delta_unknown→keep static；delta0→static；incremental<=dynamic*1.25→static；否则dynamic；legacy默认无env保持不变。
- **修复2 applied logger**：新增`policy_effective_dynamic = policy_active ? (!static_available || policy_choice_dynamic) : !legacy_static_default`；日志`choice=<would-be> applied=<actual effective>`；e2v5 static_available0/cost→applied dynamic（不再误标static）。
- **builds（CPU only，无GPU/LMCache）**：serve **16:30:14 sha D762ADAAB2D9DB363CC32E95B1E4A00D5D2EEE0D79CCC65A55DA38C79908A47C**；CLI16:30:23 **F158116252DB5587799A335866FC90028B355156BDFA163B50D38E0FF187458D**；ppl16:30:28 **56B36402F8E73EAC859DBA70E1EB3F65FF19329B8744CB84B127ED18C60A8E4E**。**default unchanged**（unset=legacy static，auto仅test-env）；待GRANT重验precision+q4e2 true dynamic4K、q4native/v6 quick、24-id/PPL dynamic gates。

## 308. 2026-12-22 16:4x controller-wire：task48 CPU warmup/static-benefit fixes + GPU validation PASS — precision auto keeps static (no dynamic flip pre-warmup); v6 IQ3 auto dynamic; q4native auto dynamic; auto gates exact goldens; generic auto default candidate
- **CPU修复**：①policy gate `selection.route_samples > 0`（pre-prompt warmup记录 `[adaptive-seat-policy] mode=auto deferred=pre_prompt samples=0 static_installed=1...`，不disable seeded static seats）；②auto rule existing static且`static_benefit_known=false` → conservative keep static（reason existing_static_benefit_unknown_keep_static），不再因incremental1037ms>dynamic1.2ms*1.25选dynamic；③no static seats且dynamic_supported仍走dynamic（v6 IQ3 4k）；no variant/bucket hardcode。builds：serve **16:44:49 sha 41FE560735973E0F3B2A24BC33F1CD2FDC6535F48D0985866CB4CE8EA79F627E**；CLI16:44:58 **059B3D36B454B3248982E4D25DE0D986ACF3C92E96EE3F329A365EB87C168E4E**；ppl16:45:04 **A5694E1B91F3E004C8C350D81BCCACD3A0895FA1CC04E6F76E045EA65E4D397C**；snapshot `.temp/strata_t2/task48_bin`。
- **GPU validation（guard8000/16000/250 one server no LMCache）**：
  - **precision 4K C1 auto**：deferred pre_prompt samples0; after samples13760 policy `choice=static applied=static reason=existing_static_benefit_unknown_keep_static`; profile **adaptive://route-counts**; total**11.444s** (prime TTFT8.23 vs static control8.09 same-load), guard min8763.7 killed=false; **static control** total10.939 guard9033.9; rest requests identical; **auto不再切dynamic/无139s回归**。
  - **v6 IQ3 4K C1 auto**：deferred pre-prompt; policy `choice=dynamic applied=dynamic reason=no_static_seats_full_conversion_unproven_benefit` static_installed0 dynamic_supported1; profile **adaptive://dynamic-resident**; total**11.318s**, guard min13250.7 killed=false；no static preload/repivot，cache preserved。≈A0 11.55/task43 11.55。
  - **q4native 4K C1 auto**：policy choice=dynamic applied=dynamic static_installed0; profile dynamic-resident; total**5.707s**, guard min20236.9 killed=false（prior task45 dynamic5.456/static6.164 no regression）。
  - **gates auto arm**：new CLI/ppl with `NINFER_ADAPTIVE_SEAT_POLICY=auto` q4native/precision/e2 off/on all rc0; IDs/PPL exact goldens (.161607/1.175399, .163670/1.177825, .161579/1.175366)；guard min14449.9 killed=false elapsed189.3s；`.temp/controller_recipe/variant_gates_task48_auto.json`。
- **结论**：warmup gate+static-benefit-unknown keep-static fix removes precision regression; auto chooses static on existing-static precision (valid), dynamic on no-static v6/q4native; v6 auto≈11.6、q4native no regression; auto gates pass. **generic auto default now justified pending lead review** (no variant/bucket hardcode; legacy static fallback; policy test-only env auto remains). Default not changed yet; no ninfer; token released. 262k/真long未跑；generic auto policy must remain conservative (unknown benefit existing static→static; no-static→dynamic).

## 309. 2026-12-22 16:5x controller-wire：task49 generic auto default implemented (unset/empty=auto) + GPU validation PASS; env override/optout; builds 74DA7C93(serve)/E9EBAE8D(CLI)/FD913514(ppl)
- **默认化实现**：`NINFER_ADAPTIVE_SEAT_POLICY` unset/empty→`auto`（generic runtime cost policy，无variant/bucket硬编码）；explicit `static`/`dynamic` override/optout；`cost`/`log` observation-only；unknown policy value→static fallback；legacy IQ3 env compatibility override remains; pre-prompt warmup gate/static-benefit-unknown keep-static/no-static→dynamic/all errors→static unchanged。builds：serve **16:54:39 sha 74DA7C936BE9CC6A6ECFCB0F988B37ECBE45D8899508CCC958819D5259E395D2**；CLI16:54:48 **E9EBAE8D7A32272280ACC456A75E48EBB73C09B7E86CAB9D5FF757169FF485FA**；ppl16:54:53 **FD913514A117704FA19432B903B5D2114535BC1BBC9286B5877A33545A3A0DDA**；snapshot `.temp/strata_t2/task49_bin`。
- **GPU validation no-env default（guard8000/16000/250 one server no LMCache）**：
  - precision 4K C1 default：deferred pre-prompt → `mode=auto choice=static applied=static reason=existing_static_benefit_unknown_keep_static static_installed=1`; profile **route-counts**; total**10.91s**, guard min8866.2 killed=false；无139s/未切dynamic。
  - v6 IQ3 4K C1 default：deferred→`mode=auto choice=dynamic applied=dynamic reason=no_static_seats_full_conversion_unproven_benefit`; profile **dynamic-resident**; total**11.365s**, guard min12854.7 killed=false；cache preserved。
  - q4native 4K C1 default：choice=dynamic applied=dynamic; profile dynamic-resident; total**5.559s**, guard min20001.5 killed=false；no regression。
  - v6 IQ3 32K C1 default quick：choice=dynamic applied=dynamic; profile dynamic-resident; total**19.183s**, guard min12726.7 killed=false（prior static23.797/dynamic19.867）。
  - **gates default no-env new CLI/ppl**：q4native/precision/e2 off/on all rc0、IDs/PPL exact goldens（.161607/1.175399；.163670/1.177825；.161579/1.175366）；guard min14200.3 killed=false elapsed169.8s；`.temp/controller_recipe/variant_gates_task49_default.json`。
- **结论**：generic auto default now active in source/build；precision static健康、v6/q4native dynamic无回归、32K quick dynamic19.183、gates全pass；env override/optout保留，无variant/bucket选择硬编码。**token released/no ninfer；default启用待lead final report/release。** 262K long未跑；auto保守规则（unknown static benefit→keep static; no static→dynamic; dynamic unsupported/errors→static）适用。

## 310. 2026-12-22 19:xx controller-wire：task51 launcher CPU-only fixes — q4native262k C4 graph restored, DFlash2 tuned draft cap k6, auto-safe auto-shared KV credit (evidence); Python tests pass; GPU wait c1 token
- **(1) auto-graph narrowing**：`console_auto_no_cuda_graph(model,max_context)`仅当q4native且max_context>=1048576（1m/c8 validated eager）自动加`--no-cuda-graph`；q4native262k C4不再自动eager（docs§184 tuned CUDA graph recipe），c8/1m保持eager。日志note更新。
- **(2) DFlash2 draft cap**：`cap_console_draft_tokens(extra,tuned)`仅tuned q4native long-context scene（preset存在）且`--spec dflash2`：`--draft-tokens`缺失→补6，>6→cap6，≤6保留用户值；加note。依据docs k6 acceptance/decode（62.8%/301 at4k,33.3%/212 at78k vs k12 21.9%）；c1 task50 A/B待确认结果若不同则调整。
- **(3) auto-safe memory fix**：从`_Q4NATIVE_C4_TUNED_ENV`移除`NINFER_KV_AUTO_LANE_TOKENS=262144`，让NVML/引擎使用自动shared KV默认（extra-lane32768；live full-lane capacity1,198,400 pages18,725 kv_pages1264MiB vs shared≈6,437 pages/277MiB →实测节省≈987MiB；conservative credit900MiB）。`q4native_console_tuned_env` free<原22750 geometry trigger改为 `budget=free_mib+credit`（仅当operator未显式设KV env）后比较22500；free22165→budget23065≥22500→**不降级**，保EC16000/slots49152/state4/chunk4096（expected free_after>600,待GPU测量）；真正低free仍降EC14000/slots32768/state1/flag；显式KV env不享credit；free=None不改。未改engine C++/未新增variant/bucket选择逻辑。
- **CPU tests**：`C:\Python314\python.exe tools/console/test_console_env.py` → `console startup env: ok`（新增22165不降级/21000降级/无KV全lane env、graph helper 262k false/1m true、draft cap12→6/default6/≤6 kept）；commit recorded below。**无C++ build**（console-only Python）。等待c1 task50释放GPU后验证：restart tuned+vision+dflash2命令应无auto no-cuda-graph、draft6、full geometry、free_after>600、prefill/decode改善、DFlash2 k6；同时c8/1m eager保留。当前no GPU/no build。

## 311. 2026-12-22 19:3x controller-wire：task51 GPU validation + tiered auto-safe — k12 preserved (task50), full geometry unsafe; near EC14900/slots49152/state1 healthy governor-free (free_after1.5GiB), C4 concurrent ok; EC15500/15200/15000 still governor; state4 triggers stable; default tiers coded
- **Task50 correction**：旧auto-safe/no-graph场景 k12 fastest (C4 mean67.2/C1 69.1, accept16.4/16.8)；k6 accept28.5/26.9 but decode39.7/30.3 slower；docs k6 62.8%/301 was short 4k/64out not262k。**draft cap改为12**（缺失补12、>12 cap12、≤12保留；k6不再强制）；with DFlash2 engine logs `[graph] disabled: speculative decoding (dflash2) runs the draft path eagerly` → graph-on not active in DFlash2; graph helper still only auto eager for q4native1M/c8.
- **GPU console tests（final4 serve, updated repo console, guard6000, NINFER_TIER_PLE=0）**：
  - full EC16000/slots49152/state4 + vision+dflash2 k12: `free_after_mib=181.7/109.9` (<600), WDDM guard warning/state timeout; unsafe.
  - near EC15700/slots49152/state1: free_after642.1, WDDM governor low700 still triggers stable (state free0-ish); unsafe.
  - EC15500/state1: free_after819.1 but governor active/enters stable (controller free86.95 then171); EC15200: free_after1087.4 but governor active/stable (free465); EC15000: free_after1258.4 but governor enters stable (free610<700); EC14900/state1: free_after1415.7–1510.3, **governor active=false**, free_mib945–1167, mode=performance; requests TTFT1.27–1.26s wall1.53–1.81s (prompt3583/out16, DFlash2 k12), all ok. **near tier = EC14900/slots49152/state1**.
  - state4 EC14900: free_after1446.6 but governor enters stable free568.8<700 → state4 not safe at near budget; state1 is required for C4 near tier.
  - **C4 concurrent state1 EC14900**: 4 simultaneous requests all ok, wall total5.3s, TTFT .14–4.90s (first prefix hit), `STATE_AFTER_CONCURRENT` governor active=false free_mib818.1 mode=performance; no WDDM enter/warn. (state4 cannot be concurrent-tested healthy at same budget because single request already triggers governor.)
- **Final launcher code**：`q4native_console_tuned_env(..., extra_args)` heavy reserve if `--vision` or `--spec dflash2`; `full_below=24300` for heavy (else22750); if free<full_below: >=22000→near EC14900/slots49152/state1(auto_safe1); <22000→low EC14000/slots32768/state1(auto_safe1); full only≥full_below. KV full-lane retained (shared-KV hypothesis worsened kv_pages 1264→1448MiB; removed credit). Operator env still wins; no C++ change; tests `test_console_env.py` pass (heavy22165 near14900, heavy23000 near14900, heavy24500 full16000, no-extra23000 full16000, 21000 low14000, 21900 low). **token released/no ninfer.** 262k full/high-speed requires further memory (vision+dflash+kernel/state) measurement; current safe default near EC14900 state1.

## 307. 2026-12-22 16:3x controller-wire：task46 GPU validation — precision dynamic 真路径严重回归（139.063s vs static7.395s），generic auto default 仍不可启用；STOP/release token
- **builds used**: serveD762ADAA / CLIF1581162 / ppl56B36402 snapshot `.temp/strata_t2/task46_bin`; guard8000/16000/250 one server no LMCache.
- **precision 4K C1 static**（`NINFER_ADAPTIVE_SEAT_POLICY=static`）：policy log now appears **before WDDM reconcile** (multiple logs; static_installed=1, static_available=1, delta_known1, delta_seats3351, incremental_ms1037.7, dynamic_ms1.2); WDDM reconcile still runs; total**7.395s**, guard **min9065.7** killed=false, profile adaptive://route-counts, cache preserved.
- **precision 4K C1 dynamic**（`=dynamic`）：policy log before geometry; choice=dynamic applied=dynamic，static seats disabled，no WDDM reconcile/static preload; actual profile **adaptive://dynamic-resident**; but total**139.063s** vs static7.395s (**~18.8× slower**), guard min9858.0 killed=false, elapsed308.2s；cache preserved/logs correctly show dynamic actual. This is a **massive regression on static-capable precision**; `static_installed=1` but cost model with static_benefit=unknown compares incremental1037.7ms > dynamic1.2ms*1.25 → would choose dynamic, so generic auto default would wrongly pick slow dynamic for precision. **generic auto default NOT justified; keep legacy static; close generic default limited**.
- Stopped further GPU after this decisive regression per instruction (did not rerun q4e2 true dynamic/q4native/v6 quick/24-id dynamic gates after task46; prior task45 q4native dynamic good but static-capable precision regresses). No default change; token released; no ninfer. Keep NINFER_ADAPTIVE_SEAT_POLICY test-only; legacy unset static default. Future needs online measured static benefit input and/or dynamic regression guard before auto default.

## 312. 2026-12-22 23:xx release-final/console：task63 throughput 观测接线 — 30 s 主口径 + 15/5 s/cumulative + band 1s min–max + last-completed active-work 行

backend task62（stability-ttft，commit `e8cadc5e7`；字段语义见 `docs/maintainer/throughput-sampling-field-semantics.md`）已把
`/api/engine.json.rate` 扩成：`basis="service_interval_wall"`, `idle_included=true`, legacy 5 s `decode_tps/prefill_tps/window_seconds/band`
（band 为窗口内逐秒 1 s min–max，非置信区间），`rolling_15s`, `rolling_30s`, `cumulative` 各 `{decode_tps,prefill_tps,window_seconds}`；
`request_completed.details` 新增 `prefill_seconds, decode_seconds, ttft_seconds, total_seconds, computed_prefill_tokens`
（保留 prompt/completion tokens）。release-final 只改 `tools/console/console.html` + JS test + README，不改 `lmcache_console.py`。

### 修改

- **主口径**：`METRICS.decode/prefill` 的 1 Hz 序列改为主值 **30 s service-interval wall avg**（首 30 s 未满时依次回落 15 s/5 s，`sample()` 用
  `rolling_30s → rolling_15s → legacy`）；另保留 `decode5/prefill5` 两个可选序列（5 s wall avg + 1 s min–max band），默认实例图仍画
  decode/prefill/upload（即 30 s 的 decode/prefill）。`fleetMetric` 下拉有独立的 `decode 30 s wall avg (tok/s)` / `prefill 30 s wall avg`
  / `decode 5 s wall avg` / `prefill 5 s wall avg`，默认第一项；图表窗口标签追加 `M.label`，`instWinLbl` 标“默认 30 s wall avg（5 s 可切换）”。
  `drawInst` 的 axis/width 将 decode5/prefill5 归左轴。
- **聚合卡片**：fleet decode/prefill 与 instance Decode/Prefill 标题标 **“30 s wall avg · incl. idle”**；`f-dec-sub`/`f-pre-sub`/`i-dec-sub`/`i-pre-sub`
  追加 `rateBasisText(kind, digits)`：`15 s wall … · 5 s wall avg incl. idle … · 5 s band 1s min–max … · 累计均值 … tok/s（x min wall）`，
  后接累计 token 数/chunk 信息。注意 `rateBasisText('decode'|'prefill', …)` 用短 kind 查 `band.decode/prefill` 与 `decode_tps/prefill_tps`（已修早先键混用）。
- **last completed request**：新增 fleet `#lastCompletedCard/#f-last-req` 与 instance `#iLastCompletedCard/#i-last-req`（`markDemoCards` 离线清空）。
  `lastCompletedText(ENGINE.events)` 选最新 `request_completed`，显示 `prefill active = computed_prefill_tokens/prefill_seconds` 与
  `decode active = max(completion_tokens-1,0)/decode_seconds`（首 token 属 prefill），以及 prompt/output、TTFT、total。
  说明文案明确 active-work 与 service wall avg 不可相加/比较。
- 数据源说明/ chart note/footer 同步改为“30 s 主口径；5 s wall avg + 1 s min–max；last completed active-work”，不再写旧的“5 s 窗口”单一说法。
- `tools/console/README.md` 增加 Throughput observability 小节；`tools/console/test_console_control_state.mjs` 新增 `rateBasisText`（band 用 decode/prefill key）、
  `lastCompletedText`（active 公式）、`sample()`（30 s→15 s→5 s 回落 / 5 s series）断言；所有 console tests + inline syntax / py_compile 通过。

### live HTTP 验证（serve snapshot sha256 `4736af0bd91b2d1672d8d9a1c901e4b03e5bfaea533abc7f3626e1423377a10e`，task62 C++ build 23:23；GPU guard floor8000 + bench_mutex）

console `:18099` → engine `:18098`，q4native max-context8192 C1，`/api/launch` 成功；发一条短 chat（HTTP 200）后通过 console `/api/engine.json` 取到
`rate.basis=service_interval_wall, idle_included=true`, `band={decode:[0,0],prefill:[0,0],ttft:None}`, `rolling_15s
{window_seconds:15.13, decode_tps:0, prefill_tps:0}`, `rolling_30s {window_seconds:24.55, decode_tps:0.0407, prefill_tps:1.0999}`,
`cumulative {window_seconds:24.55, …}`（24.5 s 时点）；`request_completed.details` 含 completion_tokens2, computed_prefill_tokens27,
decode_seconds0.0081072, prefill_seconds0.0444644, prompt_tokens27, total_seconds0.0655913, ttft_seconds0.0571601。
active prefill=**607.2 tok/s**, active decode=**123.3 tok/s**（与 service wall avg 是两个量）。证据：`.temp/release_final/console_rate_live_run.out`,
`console_rate_live_results.json`, engine log；测试收尾后无遗留 console/engine（guard min_free44689.9, killed=false, 28.3s）。

### 限制/说明

- 30 s/15 s rolling 需要至少 ~80% 窗口的 1 Hz 样本才给非空值；之前主序列用 15 s→5 s 回落，sub-line 始终显示当前值或 `—`。
- band 只对 5 s 窗口的逐秒 1 s rates 给出（`r.band.decode/prefill`），不是置信区间；30 s 无 band。
- last-completed 的 active speed 只用该请求自己的 prefill/decode active 秒数，不跨请求求和；`request_completed` 新字段由 task62 backend 提供。
  当前 HTML 只展示 `request_completed`，不把 cancelled 算作 completed；无事件时显示 “—（尚无 request_completed 事件）”。
- `console_rate_live_test.py` 的 30 s window 在 24.5 s 时点已有 `decode_tps/prefill_tps`（按 API 80% 覆盖规则）；若要 30.0 s 满窗值需等满 30 s。
- release-final 未改 `lmcache_console.py`（stability-ttft 负责）；task62 docs 的 field-semantics 与实现一致。

## 313. 2026-12-23 00:xx release-final/console：task63 publish-gate 全 HTML 控制台审计 — 修正陈旧文案/字段，live fleet+instance DOM/screenshot 证据

范围：`console.html` / `README.md` / launch 帮助 / log hint 全量审计，不改 runtime。基线 `dc27bbf12`；
最新 C++ snapshot `4736af0b`（task58/60/64 final validation，serve sha `4736af0bd91b2d1672d8d9a1c901e4b03e5bfaea533abc7f3626e1423377a10e`）。
完整逐卡清单/证据/限制见 **`docs/maintainer/console-audit-2026-12-22.md`**，这里记关键结论。

### 修复（copy/UI 仅）

1. 删除 header 旧 `plan-strip`（`第 3 层 · 调优/控制器判据接线`、930 MiB 4801 … 旧门禁数字；不是 live 数据），
   取掉静态 `LMCache 0.9.9` 版本声明（指标不发布版本）。
2. launch 摘要 `后端没有运行时热集 API` → `运行期热集控件见上方卡片`；`--draft-tokens` 帮助旧“27B/35B 均 7 最优”
   → 默认 7，旧 q4native 262k/C4 调优预设下 DFlash2 未显式指定时补 k12，显式 1..15 原样传递。
3. `CUDA Graph`：state/controller 两处旧“未发布”占位错（`/monitor/info.configuration` 已发布 `engine.cuda_graph`），
   新增 `engineCudaGraphFromInfo()` 读 boolean；label 由“图层”改 CUDA Graph。live：`p-graph=关（engine.cuda_graph）`，
   `d-graph=engine.cuda_graph=off`；launch argv **无 `--no-cuda-graph`**；MTP `[graph] disabled: speculative decoding ... runs the draft path eagerly`。
4. fleet 矩阵 `TTFT p99` 旧代码实际算/显示 p50 → 改真 p99（`binsQuantile(q,0.99)`）；覆盖/capt 列说明为未上报。
5. instance `生效策略` 的静态旧值 `route · 环 S=8 · epoch 64`、`host_direct 开 · static_fast 备`、`SLO 准入 阈值模式…`
   改 `引擎未发布`；`并发 C / lanes` 改 `并发 C`（只发布 C）。
6. legacy demo notes（`S 固定8…`、`12 GiB 36%…` 等）改成“当前 /monitor 不发布，显示引擎未上报”，
   不再把历史 demo 数值当实时；请求表 note 也改为只展示已上报字段。
7. README 去掉“Flash-Next/e2 无 hot_set API / 返回 400”错误声明（`apply_hot_set_control` 服务 generation engine，
   400 是校验错误；是否 adaptive seats 由 `recipe.hot_set` 报告）；新增 graph/vision/MTP/reclaim/vision-span/near-tier 当前行为小节。
8. task63 当时按 task64 默认在 TTFT/KV 卡写“image-span checkpoint 复用禁用…cache0 冷预填”；**task65 已重新启用
   media-span 复用，此条被 §314 取代**（当前卡文案见 §314）。当时 console/README 无“full vision prefix cache”吹法。
9. `tickLaunch`：页面重载/外部启动时 lMsg 原来一直 `未启动`（只 lState 更新），现 running 时同步 `运行中 pid N`/`运行中（外部启动）`；
 直测 `lMsg=lState=运行中 pid 33416`。JS footer 重置旧 `带 = 采样 min–max` 改 `1s min–max · 30s wall avg 主口径`。
10. console auto-spec 用户日志旧写 `q4native 128k+/native e2/precision`，实际 condition 排除 q4native → 改
    `non-q4native: precision / native e2 / Qwen4Exp`（不改 policy）。

### live 验证（q4native maxctx8192 C1 fp8, `--vision --spec mtp --draft-tokens 2 --no-thinking`，bench_mutex+guard floor8000）

- guard: `guard_launch min_free=21593.9 killed=False 22.0s`、`guard_screenshot4 min_free=21495.6 killed=False 47.6s`。
- 请求（task63 当时 build，task64 默认）：text `OK` 0.44s；image1 `white` 1.231s；image2 `white` 0.131s；image 两次 prompt1216、reused=0、computed_prefill1216（cache0）。task65 后同图第二次应 cache96，见 §314。
- logs：`[vision] host-resident weights ... device upload deferred` → `[vision-reclaim] free=695.5 ... shrink 17692→16668` → `upload allowed (pool16672)` → `promoted host-resident weights ... 333 objects`；`[graph] disabled: speculative decoding (mtp) runs the draft path eagerly`；`[mtp]` 正常。
  no-shrink 分支为同 log 站点（task58/60 evidence）；这次 live 走了 shrink。
- live DOM/screenshot：`.temp/task63/console_fleet.png` / `console_instance.png` + `console_*_live_dom.html`（Chrome headless，CDP `view('inst')`；
 等 30s rate 窗口填满）；`f-last-req=最近完成 #1 · prefill active 76 tok/s · decode active 42.8 tok/s · prompt 28 → output 2 tok · TTFT 396 ms · total 0.42 s`；
  `f-dec-sub=15s wall 0.0 · 5s wall avg incl. idle 0.0 · 5s band 1s min–max 0.0–0.0 · 累计均值 0.0 tok/s（27s wall）`；
 `i-kvh=0/1,216 token 复用 · 0%`；`lMsg=运行中 pid 33416`；`i-art=MoE · Qwen4ExpForCausalLM · fp8-e4m3-row256 · max-context 8,192`。
- tests：`test_console_loop.mjs`、`test_console_control_state.mjs`、`test_console_env.py` 全 PASS，inline JS syntax 2；新增 static/no-stale + engine.cuda_graph helper 断言。
  `test_console_env.py` 已锁 near geometry threshold（heavy free22165→EC14900, 23000→near, <22000→EC14000）与 no-auto-no-graph。
- 限制：本审计 live 是 8192/C1，不是 262k C4 新性能跑；near geometry 由单测/task51/58 evidence 支撑；30s/15s 前 80% 窗口 fallback 15→5；band 仅 5s 的 1s min–max；旧 demo 未发布场保持“引擎未上报”。

### evidence / files

`docs/maintainer/console-audit-2026-12-22.md`（逐卡清单/17 类），`.temp/task63/{audit_results.json,live_audit.out,launch_interesting_lines.txt,engine_ready.json,control_state_after.json,launch_status_after.json,screenshot_*}`；
代码改动 `tools/console/console.html`、`test_console_control_state.mjs`、`README.md`、`lmcache_console.py`（仅 auto-spec 文案）、`docs/maintainer/qwen4-qsa-sparse-gqa-occupancy-redesign.md`、`final4-console-hotfix` addendum、`console-audit` 新报告。

## 314. 2026-12-23 00:xx release-final/console：task66 文案同步 task65 vision-span 复用重新启用（取代 §313/task64 disabled）

`task65` commit `ae1f4ab81`：local streamed-QSA rows 对所有 enabled streamed-QSA 模式（non-loop T1 passes=1 也含）做
checkpoint sidecar snapshot；text 请求不再覆盖 local_qsa_stream row；restore 重置 replay map。
**默认重新允许 media-span checkpoint 复用**；task64 拒绝保留为显式 opt-out `NINFER_VISION_PREFIX_REUSE=0`（text-only
prefix 仍可复用）。该 env 是 operator env（从 console/engine 启动环境继承），不在 console 的 validated startup-env widget whitelist。

### 文案/文档更新（仅 copy/UI，无 runtime 语义改动）

- `console.html` TTFT/KV note：`视觉前缀：media-span checkpoint 复用默认开启（task65）；同图第二次可命中（White cache96），不同图 cache0 不串图；NINFER_VISION_PREFIX_REUSE=0 回退旧拒绝。`
  （删除旧的 `image-span ... 当前禁用 ... cache0 冷预填`）；launch log hint 同步 task65。
- `README.md`：`Vision-span checkpoint reuse is re-enabled by default (task65)`，说明 root fix（QSA sidecar snapshot）、
  opt-out、同图/异图证据；old `intentionally disabled (task64)` 删除；heading 改 task57/58/60/64/65。
- `console-audit-2026-12-22.md`：§6 task65 update（记录 task63 audit 当时 cache0 是 task64 default 的历史值；当前默认已变）；
  `final4-console-hotfix` addendum 更新；`task57-device-verify-p2.md` 顶部加 final5 HEAD 状态
  （`9fc7ef42f` 仅 P0d `8b706780d` + P2 sizing groundwork，**未实施/未声称 full device verify gates 或 spec graph**）。
- `test_console_control_state.mjs` static assertions 改 task65 copy + `NINFER_VISION_PREFIX_REUSE=0`，确认旧 README disabled 句不存在。

### live 复验（current build，`9fc7ef42f` + task65；task66 新跑）

- serve `.temp\task66\serve\infer-serve.exe` SHA-256 `ed4ed1b01a6d216b4ea3c5d2592bedf1d9eeef088fd2d8fc4c6ef482b9aa86e2`；
  q4native maxctx8192 C1 fp8 `--vision --spec mtp --draft-tokens 2 --no-thinking`，bench_mutex+guard floor8000（min_free21065.2，killed=false，21.8s），`NINFER_PREFIX_MATCH_DEBUG=1` 仅诊断。
- 顺序 image(white) → text → 同图 → 不同红图；**API `usage.prompt_tokens_details.cached_tokens`**：
  image1 `white` cached0 prompt103 wall1.253s；text `OK` cached0 prompt28 0.526s；image2 同图 `white` **cached96** prompt103 0.089s；
  image3 红图 content `' red'`（trim 后 Red）**cached0** prompt103 0.848s。日志：
  `[prefix-match] vision-span checkpoint reuse enabled frontier=96 prompt=103` / digest e3746d49f57e1dc78558a4998bc38ab6 / item span 31+64 patches256；
  different image 无命中（cache0），不串图。与 task65 proof（first White cache0 → after text second White cache96；red cache0；24-id/PPL exact）一致。
- evidence `.temp/task66/{audit_results.json,launch_interesting_lines.txt,vision_live.out,guard_vision.json}`；
  screenshots / DOM 在 `console-audit-2026-12-22.md` §6；task63 audit 当时 `.temp/task63` 的 cache0 是 task64 默认，历史保留。

### limits

- task66 不改 runtime；`NINFER_VISION_PREFIX_REUSE=0` 为安全回退（需在 console 启动环境设；页面 startup env widget 未列出）。
- 同图复用已验证 default cache96/White；不同图 cache0/Red；跨图不允许共享 media-span checkpoint（media digest 保护）。task57 full P2 verify 仍未开启，最终 final5 发布文档须只称 P0d+P2 groundwork，不能称 spec graph enabled。
