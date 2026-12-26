# task-41 — QSA host-tier demand batching for merged prefill: what is shared, what cannot be, and the safe part implemented

Date: 2026-12-27. Source HEAD: `29337a246` + working-tree changes below. Owner: `qsa-demand-owner`.
Live PID93244 was not restarted and no GPU command was run; only `resource_gate.py build` was used.
No change to `prefill.cpp`, `expert_stream.*`, controller policy, QSA slots, the host-tier window or
E/C settings.

## 1. What the merged prefill path actually does with QSA demand

- `ProgramImpl::advance_prefill_batch` (`src/models/common/text_arch/program/prefill.cpp:420`)
  executes all merged lanes in one `execution::prefill_batch_pass`, one rectangle
  `width x batch` (DFlash2 row cap 1024; `prefill_batch_fit` caps the rectangle at the 4096-column
  chunk class, so a C4 pass is at most 4x1024 and a C8 pass at most 8x512).
- `TextContext::prefill_batch` (`execution/text.cpp:2659`) binds the pass's host spans:
  `active_qsa_positions_host_ = positions`, `active_valid_columns_host_ = valid_columns`,
  `active_qsa_table_rows_host_ = kv_table_rows` (`text.cpp:2725-2730`), `active_sequence_batch_ =
  batch`, `active_sequence_width_ = width`. `qsa_mix` (`qwen3_8_flash/execution/qsa_layer.cpp:200`)
  therefore runs **once per layer with the whole rectangle**, `batch = lanes`.
- At 189k tokens (262k ceiling, 65536 blocks/row) the host-tier "conservative" direct branch is
  false (visible blocks ~47k > window/rows), so the demand branches are taken.
- **Already shared before task-41 — the prepare-stage pin.** `qsa_layer.cpp:489-543` builds
  `blocks` from every lane's `positions x valid_columns`, sorts/dedupes it, and calls
  `KvStreamHostTier::pin_blocks` **once per layer for the whole rectangle** before
  `qsa_prepare_streamed`. Nothing per-lane here: a C4 pass pins the union of all four lanes' new
  blocks in one call.
- **Not shared — the post-indexer sparse read demand.** After the indexer
  (`qsa_layer.cpp:780`): one whole-rectangle `kv_stream_resolve_qsa_serial` is attempted; if it
  overflows (`ctl[3]=1`, map untouched) the code enters `qsa_layer.cpp:846-...`'s split loop:
  for each lane `sb`, for each `t0`, `len = min(group, width - t0)`:
  resolve(1 lane, len queries) → sync/overflow check → `kv_stream_upload_missed_batch`
  (sync + host `pin_blocks` pageable→pinned-window copies + window→slot upload kernel) →
  `qsa_sparse_gqa_streamed`. `group` halves on overflow and never grows back.

### Geometry facts (live log `H:\repo-current\.temp\task119\task147-ec14000-qsaauto.log`)

```
[qsa-stream] layers=10 blocks_per_row=65536 n_blocks=524288 n_slots=16384 block_bytes=2176
             host_tiered=1 host_total_mib=10880.0 slots_total_mib=340.0 index_total_mib=660.0
[qsa-policy] controller=auto window_cap=131072 large_cap=32768 demand=1 batch_blocks=8192
[wddm-governor] QSA host-tier runtime resize available: slots=16384 window=32768-32768 rows=8
[recipe] NINFER_QSA_TIER_GROUP0=2048, NINFER_QSA_RESOLVE_PARALLEL=1,
         NINFER_QSA_TIER_DIRECT_GUARD=1, NINFER_QSA_SAFE_HOST_FALLBACK=1
```

`rows=8` at the C4 launch is `max_concurrency(4) x loop_kv_passes(2)` (`planning/startup.cpp:246`)
— this is what makes the live auto policy pick the large-geometry window cap 32768 rather than
131072. The 16384 slots are the q4native-C4/262k recipe knee
(`core/controller_recipe.h:196 controller_recipe_qsa_stream_slots_default`: only
concurrency==4 && max_context==262144 returns 16384).
For **C8** the same function returns 0, so `QsaStreamRuntime`'s default applies
(`state/qsa_stream_runtime.cpp:243`): `n_slots = min(n_blocks, 32768) = 32768`, and with
`rows = 8 x loop_passes` the auto window cap stays the large-geometry 32768
(`core/controller_mode.h:275`). Neither number is changed here; QSA16K for the live C4 scene is
untouched, and E/C is untouched.

## 2. Why "merge lanes' missing blocks per layer into one resolve/upload" is not a win as stated

The slot pool and the residency map are **per layer, shared by every table row**:
`QsaStreamLayerRuntime` owns one `KvStreamDeviceState` for all lanes, and the demand resolver maps
`id = table_rows[b] * blocks_per_row + local`. Two merged lanes have different table rows, so
their block ids are **disjoint**: a union gives no dedup and has size = sum of the lanes. The
resolver commits only when the *distinct union of the whole call* fits `n_slots`; a single lane's
window already fills that pool (live: 16384 slots, 513 ids per query ⇒ a fitting window of tens
of queries). Therefore:

- Combining lanes into one resolve can only shrink the per-lane window by up to `batch` (the
  shared pool is still 16384), so the number of accepted windows per layer stays the same (or
  grows when selection overlap within a lane is exploited today). It does not reduce
  `kv_stream_upload_missed_batch` calls, host pinning bytes or the sync count.
- "Dedup across lanes" is a no-op because the id namespaces differ.
- `prepare` pinning is already the only place a lane union is meaningful, and it is already shared.

A true cross-lane demand batch would need a new device resolver over a column window across lanes
(the selection tris `[cap][width][batch]` are laid out `q = b*width + t`, so a `[t0,t0+len)` window
across lanes is strided) plus stride support in the streamed sparse-GQA fork, and would still be
bound by the same per-layer pool arithmetic. It is not implemented; the safe parts are below.

## 3. What was implemented (safe, host-side, no QSA slot/window/EC change)

The measurable waste in the demand split loop is the **search for the fitting window**:

- `group` starts at `NINFER_QSA_TIER_GROUP0` (live: 2048, clamped to the pass width: 1024 for a
  C4/C8 lane) **in every indexed layer**. At 16K slots the halving probe is typically
  1024→512→256→128→64→32, i.e. ~1984 queries' selections resolved and rejected (each ~513 ids)
  per layer before any accepted window; the rejected resolve also synchronises the stream. Only
  the first lane of the layer drives this (the local `group` is then shared by the remaining
  lanes in that `qsa_mix` call), but the next layer starts over at 2048.
- On top of that the whole-rectangle attempt (width x batch queries: 4096 for a C4 pass) is
  tried and overflows per layer; it is left in place (it is the fast path when a whole rectangle
  does fit, e.g. short tails).
- Every accepted window also paid two stream synchronisations: one in
  `kv_stream_resolver_overflow`, then one at the top of `kv_stream_upload_missed_batch`.

Changes:

1. **`src/ops/softmax_attention/qsa/kv_stream_demand_plan.h` (new, host-only).**
   `KvStreamDemandGroupSizer` remembers the last accepted window for the current
   `(n_slots, selected_blocks)` geometry and resets on a geometry change (slot resize, different
   model/cap). `begin(config, width)` returns that window clamped by the operator ceiling and the
   pass width (first pass of a geometry: the previous start, unchanged behaviour). `accepted()`
   never lowers the remembered window (a narrow tail must not shrink the next wide pass);
   `overflow(len, full_window)` still halves exactly like the old `len / 2` and only lowers the
   hint for a real full-window overflow. Also exposes the guaranteed-fit bound
   `kv_stream_demand_safe_group = n_slots / (selected_blocks + 1)` for reference/tests; a window
   at or below it cannot overflow by count. The object is lane-count agnostic: the window is a
   per-lane query extent because the pool is per layer, and one sizer is shared across layers and
   lanes of the pass.
2. **`src/models/qwen3_8_flash/execution/qsa_layer.cpp`**
   - demand split loop seeds `group` with `sizer.begin(...)` instead of `tier_group0`;
   - overflowing windows go through `sizer.overflow(len, len == group)`; accepted full windows
     record `sizer.accepted(group)` (short-tail acceptances do not);
   - the split loop and the whole-rectangle branch use the new combined
     `kv_stream_upload_missed_batch_or_overflow` so an accepted window pays one host sync, not
     two (a refused one still pays the same single sync as before);
   - `NINFER_QSA_TIER_EVENTS` now also prints a `[qsa-demand-group] layer= width= batch= slots=
     start_group= hint=` line so a GPU window can confirm that only the first layer of a geometry
     probes and that later layers reuse the window (grep/compare per layer).
3. **`src/ops/softmax_attention/qsa/kv_stream.h/.cu`**
   - `kv_stream_upload_missed_batch` is split into host-check → sync → one shared body
     (`kv_stream_upload_missed_batch_after_sync`), and the new
     `kv_stream_upload_missed_batch_or_overflow` returns `false` when `ctl[3] != 0` (map
     untouched, nothing uploaded) and uploads otherwise — one sync in both paths. Hard errors
     still throw. `kv_stream_resolver_overflow` is unchanged for other callers/tests.
4. **`tests/ops/softmax_attention/qsa/test_qsa_demand_group_plan.cpp` (new host test, registered
   in `tests/ops/softmax_attention/qsa/tests.cmake` as `ninfer_qsa_demand_group_plan_test`)** —
   checks the per-query cap/safe bound, first-pass start, cross-layer remembering, narrow-tail
   non-shrink, overflow halving & stale-hint retry, geometry reset, operator-ceiling clamp, and a
   C1..C8 merged model (4096/batch width) at 8192/16384/32768 slots: every pass covers the full
   lane width, layer 2..N has zero overflows/resolves equal accepted windows, C8's 512-column
   lane window completes in a bounded number of windows.

No device kernel code, resolver policy, upload kernel, pin/eviction policy or controller value
was changed. QSA16K (live C4 recipe), EC14000, stream slots, 32768 host window and WDDM
resize/recovery all remain as they are. Diagnostic note: with the combined sync the
`NINFER_QSA_TIER_SPLIT` host "upload" bucket folds into "overflow_wait" (the upload kernel span
event pair now has ~zero length); the env-gated diagnostic only, no production path reads it.

### A true cross-lane demand window (not landed — design only)

1. Resolver: add a query-window form of `kv_stream_resolve_qsa_serial` that takes the full
   rectangle (`tokens=width, batch`) plus `t0, len` and walks `q = b*width + t` for
   `t in [t0, t0+len)` instead of the contiguous `q = b*len + t` (both the single-CTA
   `kv_stream_resolve_qsa_parallel_kernel` and the opt-in multi-block mark/claim pair that live
   uses via `NINFER_QSA_RESOLVE_PARALLEL=1` would need it).
2. GQA: the streamed fork indexes queries contiguously (`SparseGqaArguments::work` divides by
   `tokens`); a `[t0,t0+len)` slice of the rectangle is strided for `batch>1`. Either add a
   `query_start/query_stride` argument or keep one GQA launch per lane (as the loop does now).
3. Then group = (column window across lanes) whose union fits `n_slots`; this gives the same
   window count as the per-lane loop (the per-layer pool is the budget), so the expected gain is
   only fewer host syncs per k lanes, not less pin/upload work. Needs GPU numerics (hash/PPL)
   because it changes which queries share a resolver call (victim choice is not required to be
   identical) — not attempted in this window.

## 4. Expected effect / what it does not fix

- Removes the per-layer window search after the first layer for each geometry: for the live
  10-indexed-layer model, 9 of 10 layers (and all later chunks) skip ~1984 reject-resolved queries
  per lane-window search; every accepted window also drops one `cudaStreamSynchronize`.
- Does **not** reduce the demand work itself: per-lane accepted windows, host `pin_blocks`
  pageable→window copies, window→slot upload and sparse-GQA calls are unchanged. If host CPU is
  still saturated during two 189k prefills after this, the next measurements to look at are
  `NINFER_QSA_HOST_TIER_STATS` (`[qsa-host-batch] misses/batches/bytes`),
  `NINFER_QSA_TIER_TIMING`, `NINFER_QSA_TIER_SPLIT` and `NINFER_QSA_TIER_EVENTS`
  (with the new `[qsa-demand-group]` line) on a GPU window — not attempted here (live PID93244
  must not be disturbed).
- The whole-rectangle attempt per merged layer remains. Skipping it when the worst-case
  `batch*width*(selected_blocks+1) > n_slots` is unsafe as a policy: the live small-width
  `tier_direct_guard` precedent shows the bound is an upper bound only, and a window whose overlap
  makes it fit would lose its single-shot fast path. A principled follow-up is to have the
  resolver publish the distinct count (`ctl[5] = absent` on the overflow path is currently lost)
  so the next window can be derived from the real union instead of a power-of-two halving.

## 5. Verification done (no GPU, gate only)

- `python .temp/task131/resource_gate.py build -- cmd /c .temp/task41/build_test.cmd`
  (target `ninfer_qsa_demand_group_plan_test`) → rc 0;
  `build-win/tests/ninfer_qsa_demand_group_plan_test.exe` → `OK qsa_demand_group_plan (0 failures)`.
- `... build_runtime.cmd` (target `ninfer_model_runtime`) → rc 0, compiled `qsa_layer.cpp` and
  linked the new `kv_stream.*` symbols; `ninfer-serve` target reports no work to do after the
  0:10:40 rebuild of `build-win/apps/ninfer-serve.exe` over the new model-runtime lib.
- Existing QSA host-tier tests are not touched; `ninfer_qsa_stream_host_tier_test` and
  `ninfer_qsa_kv_stream_host_upload_test` targets were left to their owners. No GPU test ran.

## 6. For the GPU acceptance window (task-43) — what to capture

- Run the merged C4 (and C8) long-prompt arms with `NINFER_QSA_TIER_EVENTS=1
  NINFER_QSA_HOST_TIER_STATS=1 NINFER_QSA_TIER_TIMING=1` (diagnostic only; none change defaults).
- Confirm `[qsa-demand-group]` shows the same `start_group` for layer>=1 as layer 0's settled
  group (no 1024/512/... probe sequence in later layers), and that `[qsa-tier-ev]` overflow
  counts collapse to layer 0 only.
- Compare prefill tok/s, host% and `[qsa-host-batch]` misses/bytes per merged pass vs the
  pre-patch binary; check hashes/acceptance/determinism unchanged (the accepted windows and their
  order are identical to the old halving result: the remembered hint equals the window the old
  search settled on in the previous layer, and any overflow still halves from the window actually
  tried).
- C8: slots default 32768, window 32768 (auto; large-geometry cap), rows 16 if LOOP auto loads
  passes=2 else 8; no QSA shrink/grow, EC unchanged, WDDM governor unchanged. 24-id/PPL run to
  confirm numerics (the demand window schedule is identical, so hashes should match the merged
  pre-patch decomposition; if they differ, first suspect merge/capture changes from task-40).

## 7. Files

- `src/ops/softmax_attention/qsa/kv_stream_demand_plan.h` (new)
- `src/models/qwen3_8_flash/execution/qsa_layer.cpp`
- `src/ops/softmax_attention/qsa/kv_stream.h`, `kv_stream.cu`
- `tests/ops/softmax_attention/qsa/test_qsa_demand_group_plan.cpp` (new)
- `tests/ops/softmax_attention/qsa/tests.cmake`
- `docs/maintainer/task41-qsa-shared-demand.md` (this file)
