# QSA streamed 1m host tier architecture — working design (2026-12-15)

## Hard problem

On RTX 4090 24GiB + 64GiB host with `q4native` (~20.1GiB GPU weights), the streamed QSA runtime
currently allocates:

- host authority: `layers=10 * table_rows * ceil(context/4) * 2176` bytes (full pinned UVA)
- GPU direct index keys: `layers=10 * table_rows * ceil(context/4) * 128 * 2` bytes
- GPU slot pool: 32768 blocks * 2176 B * 10 = 680 MiB (fixed)

At 1m: c2 host 10,880 MiB / index 1,280 MiB; c4 21,760 / 2,560; c8 43,520 / 5,120.
Measured:
- c4/1m can start after removing old page-major QSA index planes, but 4x16k prefill stalls at
  ~68 tok/s aggregate with 20s scheduling gaps; c1/1m 3717-token prompt is normal
  (TTFT489ms/prefill7.65k/decode174). No-graph and managed-host variants do not help.
- c8/1m fails `cudaHostAllocMapped` for the 43.5GiB pool; even slots=4096 and a temporary
  `cudaMallocManaged` host-pool experiment fail.
- Pinned host allocation is OS-memory-state dependent: c2/1m previously succeeded at free≈42GiB
  and later failed when free fell to≈21GiB.
- Host paging is therefore required for c4/c8 at1m and likely for c4/1m prefill latency.

## Existing reusable infrastructure (old paged path)

- `src/core/host_context_arena.*`, `host_kv_arena.*` — pinned page-extent arena.
- `src/core/kv_spill_file.*` — page-group spill file with LRU slots.
- `src/models/common/text_arch/program/storage/host_kv_store.h` — logical page → host extent /
  spill policy.
These operate on 64-token page groups and assume callers copy pages through CPU / normal GPU
paged paths. QSA streamed kernels require a GPU-visible **linear UVA pointer for each 4-token
block** in `qsa_prepare_streamed`, `kv_stream_upload_missed` and the host fallback in
`sparse_gqa_tile.cuh`/`sparse_gqa_simt.cuh`. They cannot directly consume a sparse page/file store
without a mapping layer.

## Proposed design (phased)

### Phase A — pinned working window + remap table
- Replace full `KvStreamHostPool` linear allocation with:
  - `std::vector<Block>` pageable backing (file-backed/mmap optional) holding all n_blocks *
    block_bytes.
  - a fixed pinned UVA window of W blocks per layer (e.g. W=32768 →68MiB/layer, 680MiB total)
    with an LRU mapping global_block→window_slot.
- Host block access in Ops takes `(pinned_base, mapped_slot_table[global])`. If a required block
  is not in the window, CPU loads it from backing and writes mapping; no GPU kernel may
  dereference an unmapped global block.
- This needs changes to prepare/upload loaders and the sparse fallback pointer selection.

### Phase B — remove direct host writes from prepare/upload
- `qsa_prepare_streamed` must not write pageable host memory via GPU. Options:
  - write new KV rows to a per-layer device staging buffer, then asynchronous D2H to pageable
    backing / file; or
  - write directly to a pinned staging block for the current partial block and spill on block
    completion.
- `kv_stream_upload_missed` must consume blocks through a pinned staging copy (CPU/async
  `cudaMemcpyAsync`), not arbitrary UVA host addresses. Resolver's miss list needs either a
  small readback per step or a host-driven staging protocol; the readback cost must be measured
  against the no-MTP ≥100 tok/s target.

### Phase C — GPU index memory and scan cost
- GPU direct index keys are BF16 [n_blocks][128]: 2.5GiB at c4/1m, 5GiB at c8/1m. Even with
  Phase A/B, c8/1m requires reducing this below ~2.5GiB (empirically c4/1m fits with 2.56GiB
  index). Candidate: quantized index keys (e.g. int8/FP8 with per-block scale, or 4-bit packed
  + scale) with an indexer kernel dequantizing into shared BF16 before MMA; this changes top-k
  selection and requires PPL/selection quality validation. Alternative: chunked/spilled index
  scan is bandwidth-bound (5.4GB/step at c8/1m) and cannot meet 100 tok/s.
- 1m prefill indexer columns=262144 also needs chunked/hierarchical scan; fixed envelope scans
  even early chunks unless prefill uses host-known pass_visible (experiment was neutral because
  host pressure dominated).

## Acceptance gates to add
1. `NINFER_QSA_HOST_MANAGED` experiment is not a product path; remove/avoid.
2. Default 262k, max 1m c2/c4/c8 startup must not depend on OS free physical RAM; allocation
   failure must be explanatory, not silent truncation (visible-ceiling guard already added).
3. Long-run (≥1h) c2/c4/c8 at 262k and 1m; no host OOM/page thrash.
4. No-MTP ≥100 tok/s per lane at262k~1m; MTP/DFlash2 single-lane ≥200 at supported shapes.
5. Keep parity/soak evidence; no production claim before all gates.

## Current status (round 18)
Phase A scaffold landed in `src/ops/softmax_attention/qsa/kv_stream_host_tier.{h,cpp}`:
- pageable backing for all n_blocks (CPU malloc, not yet file-backed/spill-policy);
- bounded pinned UVA working window (default min(n_blocks,32768)) + CPU slot table and device mirror;
- pin/flush/evict mapping with clock replacement, flush writes window back to backing;
- `device_slot_table()` + `window_device_base()` for future kernel remapping;
- unit test `tests/ops/softmax_attention/qsa/test_qsa_stream_host_tier.cpp` (registered as
  `ninfer_qsa_stream_host_tier_test`) verifies mapping, eviction, flush, device table/window view.
Not yet wired into QSA prepare/upload/sparse kernels; that requires Phase B device staging and
host-driven async upload/prefetch. Existing pinned pool remains the production path for now.
Round 19 addendum: `KvStreamHostTier::upload_blocks_to_device` now pins a selected batch and
queues pinned-host -> device-slot cudaMemcpyAsync (count must fit the window); unit test verifies
uploaded slot bytes and rejects an over-window batch. Still a standalone helper, not wired into
resolver/qsa_layer yet.
Round 20 addendum: `kv_stream_upload_missed_host` bridges a resolver-produced miss list to the
host tier (stream sync, ctl/miss-list readback, overflow/window checks, upload_blocks_to_device,
copy sync). Unit test `ninfer_qsa_kv_stream_host_upload_test` passes; qsa_layer integration and
prepare write path remain to be done.
Round 23 addendum: env-gated `NINFER_QSA_HOST_TIER=1` is now wired through runtime/qsa_layer
(tiered prepare via host_window/host_slot_table with per-call device metadata readback+pin+flush;
tiered resolver via kv_stream_resolve_qsa_host_step). `KvStreamHostTier` uses a disk temp-file
mapping for >=512MiB backing (avoids c4/1m 22.8GB commit bad_alloc). With `--no-cuda-graph`:
c4/4k smoke passes; c4/1m four ~16k prompts complete (16 tokens each, no errors) in ~286s,
TTFT254-286s, prefill229-233tok/s, decode30-51tok/s — functional prototype but unusable perf
due per-layer syncs/cold I/O. c8/1m still needs GPU index compression (5.12GiB).
Round 24 addendum: host tier + disk backing lets c8/1m startup succeed (ready7.0s, n_blocks
2,097,152, index_total5120MiB, KV pages131072/131072 resident, runtime1.00GiB, free2.16GiB)
where the old pinned pool failed cudaHostAllocMapped. c1/1m 3717-token prompt with host tier is
fast (TTFT514ms, prefill7.28k, decode118.1). c4/1m 16k prefill remains slow (per-layer syncs/
cold upload) and is the next optimization target.
Round 26 addendum: conservative prefill pre-pin range + GPU window upload fast path now avoids
per-layer host readback/sync when `table_rows*ceil(visible/4)<=window_blocks`: c4/1m four~16k
prompts improved from~286s total to17.5–17.8s, TTFT15.2–17.6s, prefill3.71–3.88k, decode59.9–69.2.
New `kv_stream_upload_missed_window` reads host_slot_table/window on GPU; dirty window blocks are
flushed on eviction; fallback host-driven path remains for decode/oversized visible ranges.

Round 84 (2026-12-16) addendum — mapped miss-list batch pager, mailbox removed:
- `KvStreamHostTier` no longer starts a background pager or exposes 256 GPU mailboxes. The
  resolver's `ctl`/`miss_block`/`miss_slot` now live in mapped pinned memory; after one stream sync
  `kv_stream_upload_missed_batch` pins each batch (new `pin_blocks`, pre-reserving victims and
  guarding already-mapped members of the same batch) and launches a range upload kernel per batch
  (`kv_stream_upload_missed_window_range`). A window-release event is recorded after the last
  reading kernel; `pin_blocks` waits only when it must evict. `tier_window_dirty` was removed.
- Controller policy: stable demand=0/batch=1, auto demand=1/batch=8192, performance
  demand=1/batch=16384. Old idle-us/prefetch fields and env knobs (`_PAGER_IDLE_US`,
  `_PREFETCH_BLOCKS`) are gone; `NINFER_QSA_HOST_TIER_BATCH_BLOCKS` overrides the batch size.
- The previous batch-pin bug (evicting an already-mapped member of the incoming batch -> -1
  host-slot during upload -> corrupted outputs on some lanes) is fixed and covered by unit tests.
- 1m慢例复查：`[qsa-tier-t]`（`NINFER_QSA_TIER_TIMING=1`）显示 resolve+upload ~1.2ms，
  GQA本身随visible增长且受n_slots影响（1m几何8k prompt: slots 16384 -> 6–9s; 24576 ->
  6–9s; 32768 -> 38–48s）。同时 `NINFER_QSA_VISIBLE_TOKENS=1m` 下 use pass_visible for the
  indexer envelope（dynenv）把 indexer 从30–38ms降到~1–4ms，4x8k 1m geometry 从超时到
  38–48s完成，但仍未达7–8k prefill目标。下一步是查GQA/n_slots与overflow host-fallback。

Round 85 correction — 1m slow case = WDDM overcommit, not n_slots/GQA:
- Repeating slots 24576/32768 in sequence gave slow and fast runs for BOTH values (24576 117–156s
  then later fast; 32768 33–55s then 7.7–13s). The round-84 “n_slots cliff” was system-state noise.
- Device memory account at 1m/c4: after 19.8GiB weights only 2175 MiB free (NINFER_DEVICE_PROBE);
  kv runtime reservation 861.9 MiB (persistent 340.8 + workspace 437.1 etc) leaves ~1313 MiB,
  while `QsaStreamRuntime` allocates ~3320 MiB: index_keys BF16 2560 MiB + slots 680 MiB + maps
  ~80 MiB. That is ~2 GiB over the card. Slow runs show GPU util 99%, ~100 W, ~2865 MHz, memory.used
  ~24084/24564 MiB with free ~55 MiB: textbook WDDM paging. Fast runs are the same code with
  ~500 MiB leftover. 262k geometry only needs ~1320 MiB -> usually fits, which is why it worked.
- `NINFER_EXPERT_CACHE_MB=16000` frees device memory (weights 2.62GiB + pool 15977 + host arena 6320)
  but the host-expert streaming cost made ~900-token 4-lane prompts 4–14 s and an 8k run aborted;
  not adopted. `NINFER_BUDGET_EXPERT_MB` had no effect on this artifact path.
- Next required step: shrink streamed QSA device footprint by ≥2 GiB, primarily the index-key plane
  (quantize/pack INT8/FP4 with per-block scale, dequant in the indexer tile load). Host-tier
  window/pager/controller tuning cannot stabilize 1m while the streams themselves overcommit VRAM.
- Added `[qsa-stream] streamed_device_mib=... free_after_mib=...` logging plus a WDDM-paging
  warning when post-allocation free device memory is below 512 MiB.

Round 86 addendum — INT8 index keys (`NINFER_QSA_INDEX_Q8=1`, default off):
- prepare writes symmetric int8 blocks (128 values, per-block float scale = amax/127); the
  streamed indexer dequantizes during the key-tile load and keeps the same BF16 MMA/selection.
- Device index plane shrinks 2560→1320 MiB (+40 MiB scales) at c4/1m; `streamed_device_mib`
  3324→2084 MiB. c4/1m~8k prompts now finish in 4.45–5.89 s; ~16k prompts in 29.9–37.1 s
  (previously >120 s / stuck ~409 tok/s), with default expert budget and window/slots defaults.
- Short-context smoke passes with coherent text; BF16 runs also vary across runs (so the hash
  comparison alone cannot attribute a change to quantization) — fixed-seed/unit parity and PPL
  validation still required. The earlier `free_after_mib<512 => WDDM paging`
  warning was removed: Q8 runs report free_after=0 and are fast, so that number is not a verdict.
- Remaining gap: ~2k aggregate prefill at 1m 16k prompts vs 7k+ at 16k ctx; decode/MTP/DFlash2
  and soak untested.

Round 87 addendum — Q8 measured matrix:
- c1 1m (Q8): 7.5k/15.9k/78k prompts → decode 116.3 / 112.2 / 118.6 tok/s, prefill 7.35k / 7.53k
  / 5.26k, TTFT 1.0 / 2.1 / 14.9 s. c1 no-MTP ≥100 is met on these points.
- c4 1m 16k prompts max_new8: TTFT 31.8–35.9 s, aggregated prefill ~7.4k, per-lane decode
  69.2–104.5 tok/s. c8 1m 8k prompts is still ~63 s (streamed_device 3484 MiB; another ~1.3 GiB
  reduction needed before c8/1m is usable).
- DFlash2 k6 c1 4k prompt361 max_new64: 268.1 tok/s (>=200), accepted 49/78. MTP3 same config:
  189.0 tok/s (<200), accepted 38/75; no strict-fill warmup FATAL in this Q8/host-tier run.
- Q8 path is still an env opt-in and needs numeric parity/PPL validation.

Round 88 addendum — packed INT4 index keys (`NINFER_QSA_INDEX_Q4=1`, supersedes Q8 when both set):
- two signed nibbles per byte (even value in low nibble), per-block scale amax/7, same
  dequant-in-indexer design. index_total: c4 680 MiB, c8 1360 MiB; streamed_device 1444 / 2204 MiB.
- c8 1m 8×8k prompts: all 8 lanes 11.8–25.8 s (Q8 62–64 s) → c8/1m prefill unblocked.
- c4 1m 4×16k prompts: 7.81–8.76 s (matches ~16k-ctx baseline); c1 1m 8k decode 123.2 tok/s.
- Quality/PPL/top-k parity for INT4 not yet measured; opt-in only; not production.

Round 89 addendum — quality gate:
- Context4096/stride2048 wikitext00 PPL (streamed QSA, rk4v4): BF16 8.053885; Q8 8.063648
  (+0.12%); Q4 per-block 8.661252 (+7.5%); Q4 group32 8.407379 (+4.4%); group16 8.467139 (reverted).
  The context512 PPL is identical for all (complete selection — quantization not exercised).
- Q4 now uses one scale per 32-value group (4 scales/block): index 80 B/block, c8 index 1600 MiB,
  streamed_device 2444 MiB. c8 1m 8×8k repeat 11.4–21.4 s, but a preceding run hit a 119 s outlier;
  still occasionally slow. Q8 is the near-lossless candidate; Q4 remains an experimental opt-in and
  cannot be treated as parity.

Round 90 addendum — FP8 E4M3 indexer tried and rejected:
- Added experimental `NINFER_QSA_INDEX_FP8=1` (key_bits=1; 132 B/block, same as Q8). Per-block
  amax/448-scaled E4M3 gave PPL 10.045252 (+24.7% vs BF16 8.053885) at context 4096/stride 2048.
  Following the vLLM Qwen4 comment ("plain e4m3 without scales: Q and compressed K are RMSNormed
  before quantization") and writing a direct E4M3 cast gave 9.481286 (+17.7%) — still bad.
  Q8 int8 remains the only near-lossless format (8.063648, +0.12%).
- Next lever is algorithmic hierarchy (HISA/LIGER-style coarse superblock screen + high-precision
  key refinement), not lower-bit keys. FP8 stays opt-in only.

Round 91 addendum — c8 Q8 cannot be rescued by chunk/slots:
- Q8 c8 1m 8×8k prompts: default 62–64 s; chunk1024 86–310 s; slots8192
  (streamed_device 2971 MiB, index still 2640) 85–140 s. Fast reference points: c4 Q8
  (2084 MiB) and c8 Q4g32 (2444 MiB). GPU index must fall to ≲1.6 GiB at c8, so the next
  implementation is hierarchical (coarse superblock keys ~660 MiB on GPU + high-precision
  refinement of candidate child blocks, original Q8 keys held on host).

Round 92 addendum — coarse superblock keys built:
- `NINFER_QSA_INDEX_COARSE=1` (Q8 only, blocks_per_row % 4 == 0): runtime allocates
  `n_blocks/4` superblock keys (128B int8 + float scale; c8 660 MiB, c4 330 MiB). In prepare,
  when leaf `block&3==3` the warp averages the four dequantized leaf keys and Q8-quantizes the
  mean into the coarse slot. c4/4k Q8+COARSE smoke is identical hashes to Q8; not yet consumed by
  the indexer (next: coarse screen + leaf refinement).

Round 93 addendum — coarse screen + leaf refine prototype and recall:
- `indexer_refine.cuh` scores up to 2048 leaf candidates (512 coarse superblocks x 4) with the
  original Q8 leaf keys and radix-selects top-512; hierarchy is skipped (flat leaf path) when
  max coarse visible <= selected.
- Recall vs flat Q8 selection (c1, count-normalized id set overlap): 9.3k-token prompt 98.49%
  (but coarse visible 580, top-512 keeps 88% — nearly all); 15.9k-token prompt only 76.9–78.3%
  (min 64.5%). A 2-leaf coarse variant was much worse (46.6–80.5% at 9.3k) and was reverted.
- Conclusion: mean-of-4 coarse keys with a 512-superblock budget are not enough. Next: larger
  coarse candidate budget (separate from kIndexerSelectedMax=512), stronger coarse summaries, or
  low-bit full-resolution screen + Q8 host-key refinement.

Round 94 addendum — race fix + deterministic refine + PPL:
- The coarse key was racing with other CTAs' leaf-key writes. Now it is computed directly from the
  16 raw index projections (mean, bf16, norm_rotate with the superblock's first rope) then Q8.
  Candidate expansion is deterministic (rank*4+child, out-of-range leaf = INT_MAX/zero key).
- Recall at 15.9k prompt is now 97.78–99.78% per pruned pass (min per-query 89.3%), not 77%.
- PPL context16384/stride8192 wikitext00: BF16 7.701007, Q8 flat 7.687510 (stable twice),
  Q8+COARSE 7.504789 (stable twice). At context4096 hierarchy is skipped and equals flat Q8
  exactly (8.063648). The improvement is surprising and needs more corpora/benchmarks; id order
  alone changed the atomic-order range (7.208–7.229) vs deterministic 7.504789.
- Leaf Q8 keys are still on device in this prototype (coarse adds 660 MiB at c8); moving leaf keys
  to host for candidate-only reads is required before c8 memory is addressed.

Round 95 addendum — mapped-host leaf keys:
- `NINFER_QSA_INDEX_LEAF_HOST=1` (with COARSE=1) allocates the leaf index keys and scales with
  cudaHostAllocMapped; c8 streamed_device drops 3484→1503.8 MiB (coarse 660 MiB stays on GPU,
  host pinned leaf 2640 MiB).
- c8 1m 8×~8k prompts: repeat run all 8 lanes 3.97–9.03 s (vs 62–64 s Q8 flat); one earlier run
  had 4 lanes complete 3.86–4.80 s and 4 lanes fail with HTTP 500 sample_from_hidden requires
  BF16 [hidden,1] right after a tiny tail pass — intermittent, must be investigated.
- c1 1m ~16k prompt: host-leaf hierarchy decode 88.5 tok/s (<100), device-leaf hierarchy 109.7,
  flat Q8 112.2. Host candidate reads hurt decode; c1 should keep leaf on device.
- All hierarchy flags remain opt-in experiments; default BF16/Q8 flat, goal still active.

Round 96 addendum — more concurrency points:
- c8 1m 8×16k prompts (host-leaf hierarchy): 8/8 success 11.47–24.49 s; three further 8×8k runs
  all 8/8 success (3.49–9.03 s). c4 1m 4×16k: 4/4 10.42–12.14 s.
- c8 262k (default geometry) 8×8k: hierarchy+leaf-host one run 4/8 success with HTTP 500
  "sample_from_hidden requires BF16 [hidden,1]" at ~4.6 s, retry 8/8 (3.96–8.83 s); flat Q8
  control 8/8 (3.96–8.66 s). The intermittent 500 follows a tiny tail pass and remains
  unexplained — a blocker for concurrent-stability claims.

Round 97 addendum — state-image count as the likely lever:
- `model_instance.cpp` defaults `NINFER_STATE_IMAGE_DEVICE_SLOTS=4` for this family, so an 8-lane
  c8 run has only 4 device state images (anchor_slots=4) and demotes/reloads states. The failing
  zero-suffix path samples `sequence.tail_hidden`, which is a view of the state image's
  continuation hidden slot — a plausible invalidation point.
- Setting `NINFER_STATE_IMAGE_DEVICE_SLOTS=8` (anchor_slots=8, state_images 515 MB, +245 MiB):
  c8 262k 8×8k two runs 8/8 (7.01–8.84 s, 6.83–9.00 s); c8 1m 8×8k two runs 8/8
  (7.81–9.86 s, 7.55–20.41 s). No 500 in these 4 runs; prior default-4 runs had 2 failures.
  Hypothesis supported but needs longer soak.

Round 98 addendum — matrix with state images=8 (Q8+COARSE+LEAF_HOST, 1m):
- c8 8×16k prompts max_new=8: 8/8 success, total 63.3–70.2 s, TTFT ≈60 s, per-lane decode
  70.8–76.2 tok/s; c2 2×16k: 2/2 5.32–5.70 s; c4 4×16k: 4/4 10.34–12.04 s.
- No HTTP500 in six c8/c2/c4 runs since SI=8 (default-4 had ~2/6 c8 failures). Longer soak,
  real 1m-token prompts, MTP≥200, strict layer parity remain open.

Round 99 addendum — real 927k-token prompt at c1/1m:
- With default prefill_chunk=2048 the run fails at visible≈526k with `kv stream batch upload:
  resolver overflow; cannot upload`: the conservative direct path only covers visible_blocks up to
  the pinned window (131072 blocks = 524288 tokens); past that, the demand resolver's union of
  selected blocks over a 2048-query pass exceeds n_slots=32768. slots=65536 and chunk=512 still
  overflowed at ~536k.
- With `QSA_PREFILL_CHUNK=128` + slots32768 + device-leaf hierarchy, prompt 927,469 tokens completed:
  TTFT/total 6m49.3s, prefill 2.27k tok/s, output `The` (hash b344…). This is the first real
  near-1M-token prompt completion. Prefill is slow and chunk128 is mandatory >524k tokens until
  the resolver is made to resolve/upload in smaller query groups.

Round 100 addendum — chunk256 also passes:
- Same 927,469-token prompt (c1, 1m, Q8+COARSE device leaf, slots32768) with
  QSA_PREFILL_CHUNK=256: TTFT/total 4m24.6 s, prefill 3.51k tok/s, output `The` (b344…).
  That is ~35% faster than chunk128 (6m49.3 s, 2.27k tok/s). chunk512 still hit resolver overflow
  at ~536k. Recommended workaround for >524k-token prompts is chunk256 until the resolver can
  resolve in query groups.

Round 101 addendum — window262144 alternative:
- Same 927,469-token prompt with default chunk2048 and NINFER_QSA_HOST_TIER_WINDOW=262144:
  completes (conservative direct path for the whole 927k prefix), TTFT/total 6m22.3 s,
  prefill 2.43k tok/s, output `The` (b344…). It pins ~5.44 GiB of host window and re-pins the
  whole visible prefix every pass, so it is slower than chunk256 (4m24.6 s, 3.51k tok/s).
- Feasible 1m-prompt configurations: chunk256 (best), chunk128, or chunk2048+window262144;
  all still work around the unbatched demand resolver.

Round 102 addendum — c8 soak and prefix reuse:
- Single-process soak (c8, 1m, ~8.9k prompt, max_new=8, Q8+COARSE+LEAF_HOST+SI8): with prefix reuse
  on, 8 waves (64 requests) passed, wave 9 got 8x WinError 10054 and the server died:
  `[host-context] pinned 64 MiB extent refused ... cudaErrorAlreadyMapped` then
  `scalar.cu:11 CUDA_CHECK(cudaGetLastError()) failed: cudaErrorAlreadyMapped`. Host pinned memory
  is exhausted by accumulating prefix contexts on top of the 2.64 GiB leaf-host plane and the
  host-tier window.
- With `--no-prefix-reuse`: 10 waves x 8 = 80 requests all succeeded in 190.5 s
  (17.9–19.2 s per wave, faster than the 30 s prefix-reuse waves). Recommended for c8 long runs.
  Still only a 3-minute soak, not hourly evidence.

Round 103 addendum — multi-concurrency soak (no-prefix-reuse):
- c2 10 waves x2 = 20/20 (26.5 s, 2.08–2.47 s/wave); c4 10x4 = 40/40 (46.4 s, ~4 s/wave);
  c8 20x8 = 160/160 (326.9 s, 17.4–19.0 s/wave). With the earlier c8 10-wave run, c8 is 240/240
  since no-prefix-reuse. No HTTP500, no pinned exhaustion, no server death.
- Prompts are ~7.5–9k tokens each; 1m is the max-context geometry, not per-request text length.
- Still pending: hour-scale/diverse-request soak, MTP≥200, strict layer parity, batched resolver.

Round 104 addendum — MTP draft tuning at the 4k gate:
- MTP draft2 198.0, draft3 189.0, draft4 183.9, **draft5 200.0 / 201.2 / 200.6 tok/s**
  (accepted 43/94). DFlash2 k6 268.1. So MTP5 marginally meets ≥200; DFlash2 passes comfortably.
- Overall: most numeric targets now have passing points, but hour-scale soak and strict layer
  parity are still missing, the 1m real-text path needs chunk256 workaround, and all upgrades remain
  env opt-in. Goal left active; not production-ready.

Round 105 addendum — adaptive demand-resolver fallback:
- `kv_stream_resolver_overflow()` probes ctl[3] after a synchronized resolve. On overflow,
  qsa_layer retries per single batch-row token group (start 256, halve down to 64 on further
  overflow), using sliced contiguous views of query/gate/attention/positions/ids/counts and running
  resolve → upload → sparse GQA for each group before advancing.
- 927,469-token prompt, c1, 1m, Q8+COARSE device leaf, slots32768, default chunk2048 (no WINDOW):
  succeeds, TTFT/total 4m9.1 s, prefill 3.73k tok/s, output `The` (b344…). The overflow no longer
  aborts the default-chunk long prompt.

Round 106 addendum — automatic 1m profile:
- With controller auto and NINFER_QSA_STREAMED + NINFER_QSA_VISIBLE_TOKENS>262144, model_instance
  now defaults host-tier, Q8 index keys, coarse hierarchy, leaf-host for max_concurrency>=4
  (device leaf for c1), and 8 state images for 8-lane auto. Explicit env values win.
- Minimal-env checks: c8 1m 8×8k prompts 8/8 (9.56–11.92 s) with host_tiered=1, index 2640(Q8),
  coarse 660, leaf_index_host 2640, anchor_slots=8; c1 1m 16k prompt decode 107.1 tok/s
  (Q8+COARSE device leaf, no leaf-host). Also fixed two swapped diagnostic conditions.

Round 107 addendum — 16384 slots for the 8-lane 1m profile:
- A 40-wave soak at 32768 slots flipped into WDDM slow state from wave 0 (~2m12 TTFT, 410 tok/s,
  no errors): streamed_device 1503.8 MiB with free_after 0. Auto profile now defaults
  NINFER_QSA_STREAM_SLOTS=16384 for max_concurrency>=8 (explicit env wins), lowering
  streamed_device to 1161.9 MiB.
- With 16384 slots: 20 waves x8 = 160/160 in 167.5 s (8.0–8.1 s/wave); 40 waves x8 = 320/320 in
  328.8 s; c8 1m 8×16k prompts 8/8 20.83–25.16 s. Still a 5.5-minute soak, not hour-scale.

Round 108 addendum — automatic profile soak:
- QSA_AUTO=1 soak sets only STREAMED + VISIBLE_TOKENS; model_instance defaults produce slots=16384,
  host_tiered=1, Q8 index (2640), coarse 660, leaf-host (2640), anchor_slots=8,
  streamed_device 1161.9 MiB. c8 10 waves 80/80 in 87.3 s; 30 waves 240/240 in 247.7 s
  (~8.0–8.9 s/wave); c4 40/40 46.4 s; c2 20/20 25.8 s. Requires --no-prefix-reuse.

Round 109 addendum — automatic profile also covers the default 262k ceiling:
- Default 262k with only STREAMED enabled previously took the no-host-tier path
  (KvStreamHostPool cudaHostAlloc 10.9 GiB at c8) and failed startup. The auto-profile trigger is
  now STREAMED && controller=Auto (not only VISIBLE>262144).
- Minimal-env default 262k checks: c8 8×8k prompts 8/8 (7.00–9.07 s; host_tiered=1, index 660 Q8,
  coarse 165, leaf-host 660, anchor_slots=8, streamed_device 888.8 MiB with slots 32768);
  c4 4/4 (786.2 MiB); c1 16-token decode 101.5 tok/s (791.9 MiB, device leaf).

Round 110 addendum — intermittent slow regime still hits the auto profile:
- A 100-wave auto-profile c8 1m soak (16384 slots auto, no-prefix-reuse) ran waves 0–5 at
  7.96–8.03 s, then wave 6 took 63.55 s and wave 7 150.66 s. Requests still succeeded with no
  errors; GPU used 23802 MiB / free 337 MiB, util 99%, power ~115 W. Same config had previously
  passed 30 waves in 247.7 s (and explicit-profile 40 waves in 328.8 s).
- The slow regime is state-dependent/intermittent; root cause not yet found. "Long-time stable"
  is not established; goal stays active.

Round 112 addendum — 100-wave telemetry soak healthy:
- With per-wave nvidia-smi telemetry, the auto profile (c8 1m, slots16384, no-prefix-reuse)
  completed 100 waves x8 = 800/800 requests in 814.4 s (13.6 min), 8.0–8.98 s/wave. SM clock
  stayed 2835–2850 MHz, power 288.6–327 W (avg 312.1), temp <=62 C, GPU used/free ~23830/305 MiB.
  The earlier non-telemetry slow run drew only ~115 W; sampling may help keep boost clocks, or it
  was simply a healthy state window. Still no deterministic slow-state trigger/recovery.

Round 113 addendum — prefix reuse no longer requires --no-prefix-reuse:
- Prefix reuse at 16384 slots/SI8 filled Device memory by wave 8 (`cudaMalloc failed: insufficient
  Device memory`) and a refused cudaMallocHost left a sticky cudaErrorAlreadyMapped that poisoned
  later CUDA_CHECKs. PinnedHostBuffer now clears the latched error before rethrowing so the arena
  can fall back to pageable backing.
- Auto 8-lane defaults changed to 8192 stream slots and 4 state images, leaving ~718 MiB free.
  With prefix reuse ON (no --no-prefix-reuse): c8 1m auto profile 30 waves x8 = 240/240 (250.2s),
  explicit 8192/SI4 40 waves x8 = 320/320 (330.7s); c8 262k 10 waves 80/80; c4 1m 10 waves 40/40.
  slots16384+SI4/SI8 or 8192+SI8 OOMed; the combination 8192+SI4 is the fix.

Round 114 addendum — slow regime no longer reproduced after headroom increase:
- With slots8192/SI4 (free ~718 MiB), default prefix reuse: 60 waves x8 = 480/480 in 490.6 s with
  an external 5 s GPU monitor (active samples all >=200 W) and, with no monitor or telemetry at
  all (QSA_NO_TELEMETRY=1), another 60 waves x8 = 480/480 in 491.7 s (8.0–8.16 s/wave).
- The earlier slow regime occurred only with the old 16384-slot/SI8 defaults (~300 MiB free).
  Since lowering to 8192/SI4, many long soaks (30/40/60/60 waves) have not reproduced it.

Round 116 addendum — 300-wave (2400-request) soak with default auto profile + prefix reuse:
- Only NINFER_QSA_STREAMED + NINFER_QSA_VISIBLE_TOKENS=1048576 + controller auto; no
  --no-prefix-reuse, no index/tier/slot/state overrides, no telemetry/monitor.
- 300 waves x8 = 2400/2400 requests succeeded in 2432.6 s (40.5 min), avg 8.09 s/wave, max 8.86 s;
  no errors/OOM/HTTP500/exit. Final long-run evidence.

Round 117 addendum — NINFER_QSA_STREAMED is controller-owned:
- qsa_streamed_default(mode,max_context): auto >=128k, stable >=262k, performance >=64k; below
  the threshold the legacy paged QSA path stays default. NINFER_QSA_STREAMED unset = controller
  default, "0" = force off, any other non-empty value = force on.
- plan_cache, QsaStreamRuntime and the model_instance QSA auto-profile all call
  qsa_streamed_enabled(controller_mode(), max_context). No-env checks: auto@262k c8 8/8 streamed
  (n_slots8192, host tier/Q8/coarse/leaf-host auto); auto@4096 legacy with no qsa-stream log
  (DFlash2 k6 383.4 tok/s); stable@262k c8 8/8 (anchor_slots2); performance@262k c8 8/8
  (anchor_slots8).
- Also auto-raises NINFER_QSA_VISIBLE_TOKENS to min(max_context,1048576) when unset and
  max_context>262144 under a controller-enabled streamed scene. No-env auto@1m c8 8/8:
  n_blocks2097152, n_slots8192, anchor_slots4, leaf-host2640, streamed_device990.9 MiB.

Round 118 fix — e2 is a scene where streamed stays off by default:
- Native per-expert e2 artifacts skip the family QSA profile (apply_family_decode_defaults
  returns early for per_expert_objects). Controller auto@262k had enabled streamed there,
  causing console startup failure: "kv stream host pool: cudaHostAllocMapped failed" /
  "kv stream device state: cudaMalloc slots failed". model_instance now sets
  NINFER_QSA_STREAMED=0 by default for per-expert e2 before family defaults; explicit =1 still
  overrides (e2+streamed with profile env was measured bad allocation, so not recommended).
- Console-command verification on repo build: e2, maxctx262144, c4, chunk4096, rk4v4,
  kv-capacity auto, wddm-evictable-budget, vision, no QSA env -> starts and listens.

Round 119 fix — console must launch the right model:
- The old console log (previous release in R: recycle bin) shows the stable startup was the
  q4native artifact at maxctx262144/c4/chunk4096/rk4v4. A 2026-12-15 console auto-line was
  redirecting q4native long-context launches to the precision artifact, which now fails at the
  registered-mapped host-tier pin (commit headroom < 4 GiB after 22.8 GiB precision weights; ask
  13320 MiB), independent of QSA streamed (same failure with NINFER_QSA_STREAMED=0).
- tools/console/lmcache_console.py: q4native is kept for long contexts; a persisted precision
  selection with a sibling q4native maps back to q4native; long-context q4native (>=131072) drops
  speculative flags (dflash2 draft12 hung at warmup); e2 remains legacy QSA. E2E console POST
  with precision -> status model q4native and listening.

Round 120 correction — match the actual c8/1m soak command, don't just change routing:
- The 300-wave soak used q4native, max-context1048576, c8, chunk2048, rk4v4,
  --kv-capacity 8388608, --no-cuda-graph, no --vision, no spec.
- Console's legacy form sent --kv-capacity auto (legacy auto cap 1,460,544 tokens only),
  --vision (~430MiB; free_after 0 and 8-lane wave 271s vs 9s without it), graph on (c8/1m launch
  not listening in 80s) and had spec flags. model_instance now converts auto kv capacity to
  explicit max_concurrency*max_context whenever controller-owned streamed QSA is active (plan is
  the validated explicit plan: minimum785103616, device1078704896, free_after201MiB with console
  extras). Console auto-adds --no-cuda-graph and drops --vision for q4native long-context, besides
  the earlier no-spec/q4native-route fixes.
- E2E console c8/1m wave: capacity 8,388,608 tokens /131072 pages, ok=8/8, wall 9.0s.

Round 121 addendum — vision/DFlash are required, so auto-drop is reverted:
- Console keeps `--vision` and `--spec/--draft-tokens` for long-context q4native (no auto-vision
  or auto-spec drop). Single-lane 1m vision+dflash2 draft12: listening + 7538-token prompt /
  max_new8 in 2.5 s.
- Hard limit: dflash2 pack-native is single-sequence (`pack_drafter.h`: Batch > 1 refused);
  c8 concurrent with it throws `pack-native DFlash2 appends one sequence at a time`. Ordinary
  decode fallback and scheduler serialization were tried and reverted (crash / slow prefill).
  c8 concurrent with DFlash2 acceleration requires multi-sequence drafter work (unresolved).
- Vision-only c8 text wave with NINFER_QSA_STREAM_SLOTS=4096 + SI2 runs 9.7 s ok=8/8; with
  default 8192/SI4 it was 271.4 s (slow regime) because vision costs ~430 MiB.

## Round 2026-12-31 audit — C8+1M auto three tiers, dirty flush contract, backing path

Scope: `kv_stream_host_tier.{h,cpp}`, `qsa_layer.cpp`, `qsa_stream_runtime.{h,cpp}` plus this
document and the §153/164 addenda. No window-policy, slot-count or auto-capacity policy change
here (the automatic KV per-lane budget is owned by model_instance.cpp).

### Auto profile actually enables the host tier

`apply_qsa_streamed_profile_defaults` (model_instance.cpp) runs for `qsa_streamed_enabled(auto, 1M)`
and `set_env_default`s: `NINFER_QSA_VISIBLE_TOKENS=1048576`, `NINFER_QSA_HOST_TIER=1`,
`NINFER_QSA_INDEX_Q8=1`, `NINFER_QSA_INDEX_COARSE=1`, `NINFER_QSA_INDEX_LEAF_HOST=1` (C>=4),
`NINFER_QSA_INDEX_COARSE_HOST=1` (max_context>262144) and `NINFER_QSA_STREAM_SLOTS=8192`
(non-vision; vision C>=8 keeps 4096). The unified q4native recipe is NOT applied at 1M
(`apply_controller_recipe_defaults` requires max_context==262144), so its `LEAF_HOST=0` /
`KV_AUTO_LANE_TOKENS=262144` env defaults do not leak into this scene. `QsaStreamRuntime` reads
`NINFER_QSA_HOST_TIER` positively; `host_tiered=1` is therefore the default at C8+1M auto.
`qsa_host_tier_policy(auto)` gives `large_geometry_window_cap=32768` for n_blocks=2,097,152.
An explicit `NINFER_QSA_HOST_TIER=0` still selects the legacy full-pinned `KvStreamHostPool`
(43.5 GiB pinned at C8+1M), which fails `cudaHostAllocMapped` on this host; do not disable the
host tier at long context.

### The three tiers (10 indexed layers, block_bytes=2176, n_blocks=8*262144=2,097,152)

- **Device slots** — `KvStreamDeviceState` per layer: 8192 slots * 2176 B = 17.0 MiB payload,
  page_table + seen_stamp = 2 * 8 MiB, plus small slot/miss arrays. Total ~331 MiB for 10 layers.
  `[qsa-stream] streamed_device_mib` prints ~991 MiB because it also prices the coarse index plane
  (660 MiB) even when `NINFER_QSA_INDEX_COARSE_HOST=1` has moved it to pinned host memory; that
  log figure is an upper-bound accounting convention, not the device footprint.
- **Pinned host working window** — 32768 blocks * 2176 B * 10 = **680 MiB**, plus the mapped
  slot table n_blocks*4 * 10 = **80 MiB** (760 MiB pinned). Leaf-host index planes add 2.64 GiB
  and coarse-host 0.66 GiB of pinned host memory; those are index storage, not KV window.
- **Backing store** — 2,097,152 * 2176 * 10 = **42.5 GiB**. Every layer's backing is >=512 MiB,
  so `KvStreamHostTier` maps one temp file per layer (`%TEMP%\ninfer_qsa_tier_<pid>_<n>.bin`,
  `DELETE_ON_CLOSE`) instead of committing 42.5 GiB of pageable RAM.

### "Mostly in memory" is the OS page cache, not a fixed RAM buffer

The file mapping is the RAM-backed tier: touched pages live in the Windows file cache / process
working set as long as physical RAM is available, and the memory manager trims them to the SSD
file under pressure. This is deliberate and follows the measured history:

- Round 23/24: the old full 43.5 GiB pinned `KvStreamHostPool` failed `cudaHostAllocMapped` on
  c8/1m; the temp-file backing let c8/1m start (ready 7.0 s) and complete.
- Round 97/113/116: c8 1m auto profile with prefix reuse passed 300 waves x 8 = 2400/2400
  requests (40.5 min) with only the bounded window pinned.
- The pinned-host budget on this 64 GiB host is already ~4 GiB (window + slot table + leaf/coarse
  host); a fixed larger pinned or anonymous RAM cache would evict the expert-page-cache that the
  host-expert fill depends on. The 30 GiB host-pin experiments in the Strata audit made fill
  slower (6.44 vs 12.85 GB/s); the same mechanism applies here.

Conclusion: **do not add an explicit RAM-backed portion or a fixed malloc budget.** Keep OS page
cache as the RAM tier and the SSD file as overflow; an operator can still force a pure-RAM
pageable backing with `NINFER_QSA_HOST_TIER_FILE=0` (not recommended for 1M; it commits 42.5 GiB).

### Bounded RAM/VRAM headroom (2026-12-31 user requirement)

- QSA never allocates an unbounded RAM cache or a fixed large malloc. At C8+1M auto the pinned host
  allocations are bounded: window 680 MiB + mapped slot table 80 MiB + leaf-host index 2640 MiB +
  coarse-host index 660 MiB = **4060 MiB (~4.0 GiB) total**. Device QSA storage is ~331 MiB.
  The 42.5 GiB backing is a **file mapping, not locked RAM**: resident pages are OS page cache
  (standby/modified list) that the memory manager trims to the SSD under pressure; the cold tail
  takes no commit charge. So the "most in memory" part is reclaimable, and the pinned part stays
  small and fixed.
- The rest of the deployment keeps its own reserve: the expert host arena (~19 GiB) and the
  engine's host-pin guards are untouched, the weights/expert/state-image device plans leave their
  planned `free_after` headroom, and the OS/pagefile keeps the remaining physical RAM. QSA asks
  only for its bounded pinned set; if a pinned allocation fails the constructor retries a smaller
  window down to 32768 blocks or fails with the allocation error instead of taking more RAM. The
  auto policy's large-geometry window cap stays 32768 blocks (never the 262144-block full window);
  raising `NINFER_QSA_HOST_TIER_WINDOW` is an explicit operator override that adds
  `window_blocks*2176*layers` pinned bytes (10.6 GiB at 524288 for C8+1M).
- Disk reserve: every backing-file creation requires `free >= this layer's bytes + 2 GiB` (see
  below), so the backing volume is never filled to the last byte and Windows/pagefile/other
  workload keep room.

### Dirty flush contract (bug fixed in this round)

`qsa_prepare_streamed` writes only through the mapped pinned window (`prepare_cache.cuh`,
`stream_host_window + host_slot_table[block]`). `KvStreamHostTier::release_slot` flushes a victim
to backing only when its slot is marked dirty; read-only upload victims stay clean so eviction
does not write every demand-page miss back to disk. The **direct branch in qsa_layer.cpp pinned
the full visible prefix and called prepare without ever marking the written blocks dirty**. While
`window >= n_blocks` nothing is ever evicted, so the missing mark was latent. With
`window < n_blocks` (C8+1M auto: 32768 blocks, 8 active rows -> direct is allowed only up to
4096 blocks = 16384 tokens/lane) the first demand-path prepare pins new target blocks, evicts the
old direct-written prefix, and dropped their latest token bytes (stale/zero backing on later
demand uploads). §153's 60k-char (17.9k tokens/lane) run crossed exactly this boundary; it only
reported 8/8 success, not a numeric comparison, so the loss was not attributed.

Fix (qsa_layer.cpp direct branch, before launch): mark each written `(table_row, position/4)`
block from the host position/valid/table-row mirrors with `mark_dirty_global`; if the mirrors are
unexpectedly absent (the direct branch normally requires them for `pass_visible_host`), fall back
to `mark_all_mapped_dirty()` (one-time stderr warning). The demand host-pin prepare already marks
its target blocks, and the metadata-fallback branch already syncs and calls `flush_block` after
prepare. Resize/drop flush unconditionally as before.

Captured replay: qsa_layer's host code marks blocks only when it executes (eager and capture);
during a CUDA graph replay the captured prepare kernel writes the current token block without any
host `mark_dirty_global`. decode.cpp's host pre-pin (`qsa_pin_host_leg` / `o1_graph`, after the
`pin_blocks` loops in the decode graph launch) marks each active row's current
`(table_row, position/4)` block (plus loop pass rows) dirty on every tiered layer; this companion
hunk landed in the same 2026-12-31 worktree (decode.cpp is outside this task's write scope).
Eager decode and capture dry-run are covered by the qsa_layer fix, replay by the decode hunk.
The same worktree also covers the MTP/DFlash captured verify replay: `pre_pin_qsa_verify()`
now takes each row's `first_positions` (MTP `base_frontiers`, DFlash `execution_frontiers`) and
marks the written `[first, last]` block range dirty after pinning, including the loop T>=2 pass
rows (`table_row + pass * max_concurrency`), before the graph launch.

Unit coverage (`test_qsa_stream_host_tier.cpp`): kernel-written victim marked dirty is flushed on
`pin_blocks` eviction; an unmarked clean victim is not flushed; `mark_all_mapped_dirty` flushes
every mapped evicted block; missing explicit backing dir is rejected with its path before any
allocation.

### Backing file: path, size, cleanup

- Size is `layers * n_blocks * block_bytes` (42.5 GiB at C8+1M) and `SetEndOfFile` on NTFS
  allocates the full length at startup (measured: a 256 MiB `SetLength` dropped C: free by
  256 MiB even without writes). Startup therefore needs 42.5 GiB plus the 2 GiB headroom below
  free on the chosen volume even for a 4k-token request.
- Directory: `NINFER_QSA_HOST_TIER_DIR` (UTF-8, must already exist) overrides the OS temp
  directory; unset keeps `GetTempPathW()` (typically `C:\Users\<user>\AppData\Local\Temp`, i.e.
  the system SSD). The constructor checks `GetDiskFreeSpaceExW` and throws a message naming the
  directory, required MiB, 2048 MiB disk headroom and available MiB when free space is below this
  layer's backing bytes plus the 2 GiB headroom (constant `kBackingDiskHeadroomBytes`); file
  create/resize/mapping errors carry the path and Win32 error.
- Stale files: normal destruction and process termination close the `DELETE_ON_CLOSE` handles, so
  the files disappear. Round 77 recorded 10 files / 21.2 GiB still held after a killed server and
  before its process fully exited; startup now warns (does not delete) when
  `ninfer_qsa_tier_*.bin` files exist in the backing directory, splitting live vs stale PIDs.
  After confirming no ninfer process is alive, remove them explicitly (PowerShell:
  `Remove-Item "$env:TEMP\ninfer_qsa_tier_*.bin"`), or point the next run at
  `NINFER_QSA_HOST_TIER_DIR` on the data SSD.
- `QsaStreamRuntime` now logs the actual tier once:
  `[qsa-stream] host_tier window_blocks=32768..32768 pinned_window_mib=680.0..680.0
  slot_table_mib=80.0 leaf_host_mib=2640.0 coarse_host_mib=660.0
  pinned_host_total_mib=4060.0 backing=file path=<dir>\ninfer_qsa_tier_<pid>_0.bin`.
  The first file tier (`n == 0`) logs `[qsa-tier] backing=file path=... bytes=... free_before=...`.
  On Windows it is followed by `[qsa-stream] host_mem avail_phys_mib=... total_phys_mib=...
  qsa_pinned_host_mib=...` (and a warning when less than 1 GiB physical memory remains), so the
  system/expert/host headroom is visible in the startup log without changing the allocations.

### Verified vs open (2026-12-31)

- Verified by prior measurements: C8+1M auto starts (host_tiered=1, Q8+COARSE+LEAF_HOST+COARSE_HOST,
  slots 8192, window 32768), 4k 8/8, 300-wave soak at ~8k-token prompts with prefix reuse.
- Not measured: a real ~1M-token prompt at C8 (the c1 927k completion used chunk256/auto
  overflow-splitting; C8 x 1M per-lane full prefill/decode remains unmeasured). The demand path
  handles deep context via resolver overflow splitting (`ctl[3]` -> per-query groups) and the
  direct->demand boundary is now flushed correctly, but 1M C8 throughput/stability is not claimed.
- The dirty fix changes numerical behaviour for prompts that cross `window/active_rows` blocks
  (>16384 tokens/lane with 8 active rows); verifier should compare outputs/tokens around the
  boundary (e.g. C8+262k or C8+1M, ~17-18k tokens/lane) against a build without the fix and
  confirm the previously lost prefix blocks now match.
- `ninfer_qsa_stream_host_tier_test` covers host-tier mapping/resize/drop/dirty paths;
  `ninfer_qsa_eager_pin_test` covers the incremental prefix helper; the verifier owns the build
  and GPU numeric gate.
