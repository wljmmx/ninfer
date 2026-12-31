# DFlash2 Tree-16 task-56: QSA dense-subset integration, attention-layer KV precheck, GPU plan

Date: 2026-12-31. Task `task-56` (final special round). Baseline: ninfer HEAD `1630c2efb`.
Collaborator delivery: task-55 (qsa-prompt) — `ops/softmax_attention/qsa/qsa_tree16.h` with
`qsa_tree16_device_ready = true`, `qsa_tree16_dense_subset_visible_limit(selection_blocks) = 4*S`,
`qsa_tree16_plan_within_dense_subset`; new `qsa_tree16_ops.h/.cu`
(`qsa_tree16_acquire_scratch`, `qsa_tree16_gather_kv_columns`, `qsa_tree16_commit_index_tail`);
`qsa_mix` tree verify path inside `qwen3_8_flash/execution/qsa_layer.cpp`.

## Summary

The QSA tree-aware **dense-equivalent BF16 non-streamed paged** subset is now integrated into the
gate/draft/accept flow, and the attention-layer KV storage precheck is host-side for every model
class. Default stays **OFF** (`NINFER_DF2_TREE16_CAL`); with the gate inactive every new branch is
skipped and chain/T1/T2 are unchanged.

Eligible tree rounds after this round (all conditions required):

- env `NINFER_DF2_TREE16_CAL` (or alias) on; round is **not captured**; greedy, no grammar;
- `plan_fits`: PackDrafter tree frame built for every row (columns == width) and the state plan is
  valid;
- **attention KV precheck** (host, per round): every non-linear layer (`layer_types` !=
  LinearAttention; dense FullAttention and IndexedAttention) has
  `batch_layer_view(compact).storage == KvCacheStorage::BFloat16`;
- **indexed (QSA) layers**: `qsa_tree16_device_ready` true (yes for the dense subset), **non-streamed**
  (`qsa_streamed_enabled(controller_mode(), text_cache.max_context()) == false`; e.g.
  `NINFER_QSA_STREAMED=0`), and every row satisfies `frontier + live_T <= 4 * selection_blocks`
  (dense-equivalent: QSA selects all blocks; `selection_blocks = indexer.budget / compress_ratio`,
  512 -> 2048 visible tokens). rk4v4 / streamed / longer prefixes stay on the chain verifier.
- GDN: `tree16_gdn_geometry(config.gdn).valid` (registered profiles) -> `gdn_tree_supported`.
- PLE: `ple_tree_supported = true` (task-51 interface).
- VRAM grant: `state.execution.tree16_scratch_headroom_bytes` (TierBudgetPlan startup grant) >=
  `plan.total_scratch_bytes`; HBM-only, RAM/SSD 0, band [1200,1300] MiB preserved.

So a 35B-style QSA + GDN + PLE pack can become active for greedy decode rounds whose visible prefix
stays within the dense-subset token cap (< ~2K tokens) when run with BF16 non-streamed QSA and
eager (no CUDA graph). Longer contexts stay chain (not a regression: the full sparse QSA tree path
is not implemented).

## 1. Integration changes (task-56)

### 1.1 Gate / draft capability

- `draft.cpp` includes `ops/softmax_attention/qsa/qsa_tree16.h` and sets
  `facts.indexed_tree_supported = qsa_tree16_device_ready && tree16_attention_kv_supported(
  attention_kv_bf16, qsa_streamed) && dense_subset_ok`.
- Per-round dense-subset check: reads each row's live T from `PackDrafter::tree16_verify_frame(
  lane).valid_nodes` (eager D2H, only when env_on) and evaluates
  `tree16_qsa_dense_subset_supported(execution_frontiers, live_T, batch, selection_blocks)` in
  `execution/tree16_state.h` (helper mirrors `qsa_tree16_dense_subset_visible_limit`; 4*S, 0 when
  no indexer). Over-cap rounds set `indexed_tree_supported = false` -> `IndexedAttention` chain.
- qsa-prompt's `qsa_mix` enforces the same condition from the binding and throws `logic_error` on a
  violation; the gate should make that unreachable.

### 1.2 Attention-layer KV storage precheck (host, all model classes)

- `draft.cpp` now enumerates `tree_text.layer_types`: skips `LinearAttention`, and checks
  `state.text_cache.batch_layer_view(compact_attention_ordinal).storage == KvCacheStorage::BFloat16`
  for every other layer. `facts.dense_kv_bf16_supported = tree16_attention_kv_supported(
  attention_kv_bf16, false)`; a false result yields `KvStorageUnsupported` (dense) or
  `IndexedAttention` (indexed) in the gate, keeping the round on chain **before any kernel runs**
  (replaces the previous runtime throw in `attn_mix` for GDN/PLE packs; `attn_mix` keeps its
  runtime BF16 guard as a belt-and-braces check).
- Geometry fix: KV scratch layers are now counted from non-linear `layer_types` (compact attention
  ordinals), and the post-accept KV commit loop iterates the same compact attention ordinals
  (`state.text_cache.batch_layer_view(compact)`, scratch at `compact * kv_layer_stride_bytes`,
  skipping GDN layers). This matters for GDN + PLE packs, whose layer indices are not all attention
  layers.

### 1.3 QSA accept-path commit wiring

- `draft.cpp` includes `ops/softmax_attention/qsa/qsa_tree16_ops.h`. After the accepted-path KV
  commit and the GDN fold commit, guarded by `if constexpr (qsa_tree16_device_ready)` and
  `indexed_attention_layers != 0`, it calls `qsa_tree16_commit_index_tail(args, stream)` once per
  indexed layer: `args.layer = compact attention ordinal (qsa_mix fidx)`, `path = tree_path.data`,
  `licensed_counts`, `table_rows`, `index = {qsa_index_layer(compact), cache.block_tables}`,
  `before/after = {slot.raw_keys, slot.first_rope, state_sources/state_destinations}` with
  `slot = qsa_tail_layer(compact)`. Only the accepted path's completed index-leaf blocks and raw
  tail are written; no coarse plane for the non-streamed BF16 profile. KV is committed once by the
  existing `df2_tree16_commit_kv_bf16` loop (indexed layers included). Failure throws a
  `logic_error` ("QSA index/tail commit failed").
- Because the branch is `if constexpr`, with `qsa_tree16_device_ready == false` the call is not
  odr-used; with the current `true` it compiles against the delivered header and links
  `qsa_tree16_ops.cu` (registered in qsa/sources.cmake by qsa-prompt).

### 1.4 Unchanged constraints

- `facts.env_on = tree16_enabled() && !capturing`; captured rounds stay chain (tree verify, accept,
  PLE/GDN/QSA commits all require host readbacks).
- QSA scratch is QSA-owned (~4-8 MiB lazy VRAM in `qsa_tree16_acquire_scratch`); no binding or
  PackDrafter scratch-plan change. Per-lane KV column scratch (`tr.kv_k/kv_v` at
  `fidx * kv_layer_stride_bytes`) is reused for gathered QSA K/V and committed by the dense-tree KV
  commit kernel.
- KV/GDN/PLE/QSA tree intermediates never touch persistent authority during verify; only the
  accepted path is committed after accept.

## 2. GPU verification plan for the lead (not run here)

Chain baseline vs tree round (DFlash2 artifact, greedy, eager, BF16 non-streamed QSA):

```powershell
# baseline: chain (env unset)
$env:NINFER_DF2_TREE16_CAL = $null; $env:NINFER_QSA_STREAMED = "0"
ninfer.exe ... --spec dflash2 --draft-tokens <k> --kv-dtype bf16 --greedy --no-cuda-graph `
  --max-context 2048 --max-new 64 --prompt-file prompt.txt > chain.out 2> chain.err
# tree
$env:NINFER_DF2_TREE16_CAL = "1"
ninfer.exe ... --spec dflash2 --draft-tokens <k> --kv-dtype bf16 --greedy --no-cuda-graph `
  --max-context 2048 --max-new 64 --prompt-file prompt.txt > tree.out 2> tree.err
```

(Use the same artifact/flags for both; the prompt must be short enough that every round's
`frontier + live_T <= 4 * selection_blocks` (<= 2048 with S=512) — e.g. a few hundred tokens and
`--max-new` kept within the cap; for contexts beyond 2048 the tree gate falls back to chain and the
outputs must equal chain.)

Expected logs / checks:

- `[tree16]` readiness/scratch logs (gate active, scratch granted bytes = plan total; no
  `tree16_scratch_blocked_chain`); `[qsa-stream]`/streamed state absent (BF16 non-streamed);
  `[tier-plan]` shows the tree16 workspace reservation; free VRAM reserve >= 1200 MiB.
- 24-id gate: compare first 24 generated ids (and full greedy output/PPL with a fixed prompt set)
  between chain and tree; expect identical greedy ids (QSA dense-equivalent subset; dense BF16
  rounding before the output gate may cause small logit/PPL differences vs the sparse kernel — if
  the 24-id gate diverges, record and keep default OFF).
- With `NINFER_DF2_TREE16_CAL=1` but `NINFER_QSA_STREAMED=1` or `--kv-dtype rk4v4` (or prefix > 4*S),
  the gate must stay chain (IndexedAttention fallback): outputs bit-identical to chain and no tree
  kernel logs.
- Captured run (`--no-cuda-graph` omitted): tree gate inactive (`!capturing`), chain outputs
  identical.
- Run under `compute-sanitizer`/`cuda-gdb` if available for the first tree round, and check
  `nvidia-smi`/`[tier]` telemetry stays within the reserved scratch.

## 3. Remaining gaps

1. **QSA residuals (task-55)**: only the dense-equivalent BF16 non-streamed subset
   (`frontier + live_T <= 4*S`) is supported; rk4v4, streamed host-tier QSA, other storages and
   longer prefixes stay chain. Full tree-masked sparse indexer/selection and explicit-cell sparse
   GQA are not implemented; coarse index planes are N/A for this profile. Dense BF16 rounding
   before the output gate may differ slightly from the sparse kernel.
2. **GPU validation**: none run in this round; the 24-id/PPL and log checks above are for the lead.
3. **GDN width-16 caveat**: tree GDN uses the T=1 sequential recurrence; the chain width-16 route is
   chunked (allowed accumulation-order difference per `tree16_gdn.h`), single-path parity is the
   host-tested reference.
4. **Dense KV precheck** relies on `layer_types` ordering matching `batch_layer_view(compact)`
   ordinals (verified by construction in `run_layers`/attn_mix call with compact fidx). Configs
   without `layer_types` fall back to cache-wide BF16 storage.
5. **TierBudgetPlan**: grant is still 0 unless startup solved the C8 x 16 dense-only
   (`74,096,640 B`) candidate with env on and the band/reserve/KV/EC intact; 0 -> BudgetBlocked ->
   chain. QSA scratch is outside the plan (~4-8 MiB QSA-owned lazy VRAM) and should be included in
   telemetry/budget later.
6. **Captured rounds** remain chain by construction.

## 4. Validation (no GPU, no full build, no commit)

- g++ 16.2.0 `-std=c++17 -O2 -Wall -Wextra -I src -I src/ops/dflash2`:
  `test_tree16_state` OK (1,078,412 checks incl. QSA dense-subset helpers, BF16/streamed precheck,
  QSA/GDN/PLE readiness); `test_tree16_verify_frame` OK.
- MSVC 14.52 `cl /std:c++latest` (project flags, CUDA 13.5 includes, temp output):
  `execution/draft.cpp` exit 0 with `qsa_tree16_device_ready == true` and the QSA commit branch
  compiled/linked against `qsa_tree16_ops.h`.
- qsa-prompt reports: `nvcc 13.5.37 -std=c++20 -arch=sm_89 -c qsa_tree16_ops.cu` exit 0;
  `g++ -fsyntax-only` on `qsa_layer.cpp` exit 0; `test_qsa_tree16` host PASS.
- `git diff --check` exit 0.

## 5. Files changed by this integration

- `src/models/common/text_arch/execution/draft.cpp` (QSA dense-subset per-round check, attention
  layer KV precheck via `layer_types`, compact attention layer indexing for KV scratch/commit,
  QSA `commit_index_tail` call).
- `src/models/common/text_arch/execution/tree16_state.h` (`tree16_attention_kv_supported`,
  `tree16_qsa_dense_subset_visible_limit`, `tree16_qsa_dense_subset_supported`).
- `tests/ops/dflash2/test_tree16_state.cpp` (QSA/BF16/streamed/subset readiness tests).
- `docs/maintainer/dflash2-tree16-t56-qsa-integration.md` (this file).

qsa-prompt's files (`qsa_tree16.h`, `qsa_tree16_ops.{h,cu}`, `qsa_layer.cpp`, qsa sources/tests)
were not edited here. Other agents' in-flight changes (longchat/tier-ssd/ada-mtp/ada-gdn) were not
touched. No commit.
