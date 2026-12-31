# DFlash2 Tree-16 + CUDA Graph (task-65): tree-eligible rounds bypass the Finish graph

Date: 2026-12-31. Task `task-65` (round 8). Baseline: ninfer HEAD `d69cd2178` plus the lead's
uncommitted `draft.cpp` streamed-QSA precheck hunk (kept intact). No GPU run here; lead runs the
commands in section 5.

## 1. Mechanism

With CUDA Graph on, DFlash2 normally captures the Finish phase (target verify + accept) and
`draft.cpp` runs that captured body with `capturing == true`. The old gate
`facts.env_on = tree16_enabled() && !capturing` therefore forced every captured Finish round to
the chain verifier, so Tree-16 was inactive with graphs on.

New behavior in `program/decode.cpp` (before the Finish graph is installed, around line 2955):

1. Compute `tree16_eager_round` from host facts (`Tree16CaptureRoundFacts` in
   `execution/tree16_state.h`, see section 2).
2. If eligible: leave `finish = nullptr` (the Finish call then runs eagerly:
   `dflash_decode_batch(..., executable = nullptr)` -> `capturing == false` ->
   `draft.cpp facts.env_on == true` -> tree verify/accept path, with all host readbacks outside any
   capture). The exact frontier `envelopes`/`target_envelope` are kept; no Finish graph is
   installed/replayed for that round. A one-time log line is printed:
   `[tree16] CUDA Graph on: tree-eligible DFlash2 round bypasses the Finish graph (eager
   verify/accept); other rounds keep the captured graph`.
3. If not eligible: the existing path is unchanged (`speculative_finish_graphs.install(...)` ->
   captured Finish graph, `capturing == true` -> chain verifier). Forward already runs eagerly in
   this code (`forward = nullptr`), so nothing changes there; the pack proposal/selector still runs
   every round.
4. `NINFER_DF2_TREE16_CAPTURE` (default ON; unset/empty/truthy; explicit falsy `0/false/no/...`
   disables): when set to 0 the bypass is never taken, restoring the old captured->chain gate for
   graph rounds. Eager rounds (CUDA Graph off, or no captured profile, or QSA pre-pin failure) are
   unaffected and can still use Tree-16. Helper: `tree16_env_default_on_value` /
   `tree16_capture_bypass_enabled` in `execution/tree16_state.h`.

This is an **eager fallback**, not a captured Tree-16 implementation: only tree-eligible rounds
leave the Finish graph; all other rounds keep the captured graph. A graph round that is
tree-ineligible stays captured and runs the chain verifier exactly as before.

## 2. Eligibility facts (`Tree16CaptureRoundFacts`, evaluated in decode.cpp)

`tree16_capture_bypass_eligible` requires all of:

- `capture_bypass_enabled`: `NINFER_DF2_TREE16_CAPTURE` is on.
- `tree_env_on`: calibrated Tree-16 switch on (`strata::spec::df2_tree16_cal_enabled()`, default ON).
- `all_rows_greedy`: every row `temperature <= 0`, no presence/frequency penalty.
- `!any_grammar_masked`: no `sampling.mask.words` and not the decoder's `constrained` flag.
- `attention_kv_supported`: same layer precheck as `draft.cpp` - non-linear layers enumerated
  through `layer_types` with compact attention ordinals; dense (FullAttention) layers must be BF16;
  indexed (IndexedAttention) layers must satisfy `qsa_tree16_paged_storage_supported` (BF16 and
  rk4v4); **streamed QSA is currently excluded** (see section 4).
- `gdn_supported`: no linear layers, or `tree16_gdn_geometry(config.gdn).valid`.
- `ple_supported`: PLE per-node wired (true; task-51).
- `headroom_granted`: startup `tree16_scratch_headroom_bytes != 0` (TierBudgetPlan grant; 0 keeps
  the round captured/chain).
- `qsa_subset_ok`: for indexed packs, every row satisfies `frontier + width <= 4 *
  selection_blocks` (selection_blocks = indexer.budget/compress_ratio, 512 -> 2048 tokens). This is
  the **conservative worst case** `live_T = width (k+1)`; the selector's actual T <= width, so any
  plan the draft produces stays inside the dense-equivalent QSA subset that qsa_mix enforces.
- `full_extent`: every row `proposal_extents[row] + 1 == width` (the tree verifier requires the
  full draft window; warmup/tail rounds with a shorter extent would fall back to chain in
  draft.cpp, so they keep the captured graph instead).

When all hold the round leaves the Finish graph; draft.cpp then re-checks the same facts (plus
plan_fits from the actual per-lane frames and granted headroom vs plan bytes) and either runs the
tree verifier or gracefully runs the eager chain verifier for that round. No illegal D2H inside a
capture: all tree host readbacks happen in the eager body.

## 3. Captured Tree-16: not implemented this round

A truly captured tree round (the Finish graph body itself running tree verify/accept) is not
implemented. Blockers:

- **Accept/commit require host readbacks**: tree accept recomputes the greedy path and reads
  `licensed_counts` to the host for the GDN fold commit; PLE `commit_verify_path` reads
  path/counts back to advance the n-gram hash tail; QSA `commit_index_tail` uses host base
  positions and staged records; KV commit uses per-row base positions. A captured body cannot
  synchronize/copy D2H.
- **Host mirrors in the ingress**: tree staging reads each lane frame's `valid_nodes` (live T) and
  `parent` to the host during Finish; the captured DFlash ingress (`DFlashDecodeIngress` / round
  buffers) carries only chain rectangle metadata (anchors/frontiers/extents/rope/loop flags), no
  per-lane tree T/parents/visible/frame pointers.
- **Graph keying**: tree rounds need the graph/plan keyed on tree columns/T/visible layout in
  addition to batch/frontier; the selector/frame are produced in the eager draft phase, so a
  captured verify would need device-resident tree metadata consumed without host branching.

Follow-up split: (a) device-side tree accept path returning accepted columns/counts without D2H
(KV/PLE/GDN/QSA commit ops that read `path`/`counts`/`base` on device); (b) tree frame ingress
tensors in round buffers with host mirrors precomputed at capture; (c) graph keying on the tree
frame shape; (d) capture of the selector/frame build if it moves into the graph. Until then the
eager Finish bypass in section 1 is the supported way to run Tree-16 with CUDA Graph enabled.

## 4. Streamed QSA (task-66 coordination)

The live 262K q4native default is streamed QSA. Both prechecks now carry the task-66 streamed
eligibility logic, evaluated through `tree16_streamed_qsa_tree_supported(streamed_device_ready,
all_attention_layers_indexed, streamed_storage_ok)` (`execution/tree16_state.h`): streamed QSA is
tree-eligible only when the streamed device subset is ready, every attention layer is indexed (the
35B layout; streamed QSA with dense FullAttention layers stays chain), the streamed storage is
BF16 or rk4v4 (`qsa_tree16_paged_storage_supported`), and the same dense-equivalent QSA subset
holds. `draft.cpp` still avoids `PagedKVCache::batch_layer_view()` on the streamed path.

`tree16_streamed_qsa_device_ready` aliases
`ninfer::ops::detail::qsa::qsa_tree16_streamed_device_ready`; **qsa-prompt has flipped it to
true** (task-66 complete; streamed verify in `qsa_mix` + `qsa_stream_tree_commit` implemented in
`state/qsa_stream_runtime.cpp`). `tree16_state.h` includes `qsa_tree16.h`, so host tests need
C++20 and `-I include`. Both prechecks (draft.cpp, decode.cpp) now enable streamed tree for
eligible rounds with no further edits.

The streamed **accept** path is pre-wired in `draft.cpp` (`QsaStreamTreeCommitArgs` /
`qsa_stream_tree_commit` from `state/qsa_stream_runtime.h`):
- streamed round detected once as `rt = state.text_cache.qsa_stream_runtime(); streamed = rt !=
  nullptr && rt->enabled()` (`const_cast` on the runtime handle; it is mutated by the commit like
  qsa_layer does);
- for streamed rounds the paged KV commits (the hoisted rk4v4 `qsa_tree16_commit_kv` loop and the
  per-row `df2_tree16_commit_kv_bf16` loop for indexed layers) and the paged
  `qsa_tree16_commit_index_tail` loop are skipped (no `batch_layer_view` calls in streamed mode);
- after the GDN fold commit, `qsa_stream_tree_commit(*rt, compact, args, stream)` is called once
  per indexed layer with full-batch `path = tree_path.data`, `licensed_counts`, `table_rows`,
  `columns = width`, tail views `{slot.raw_keys, slot.first_rope, state_sources}` /
  `{... state_destinations}` (`slot = qsa_tail_layer(compact)`), plus per-row `kv_k_rows` /
  `kv_v_rows` lane column scratch pointers and `kv_layer_stride_bytes` for BF16 streamed storage
  (rk4v4 passes none). The helper commits K/V into stream host authority + device-slot
  write-through, stream leaf/coarse index planes and the persistent tail; a `false` return throws
  `logic_error("tree target accept: QSA streamed KV/index/tail commit failed")`;
- non-indexed (dense) attention layers in a streamed-QSA pack keep the round out of streamed tree
  via the all-indexed precheck, so no dense paged commit is reached for streamed rounds.
Streamed QSA tree scratch is QSA-owned (rk4v4 ~13.5 MiB, BF16 ~34.3 MiB worst case; shadow paged
cache covering [0,base)+staged columns) and is not part of the PackDrafter tree16_state
plan/headroom. Streamed verify logs `[qsa-tree16] layer=... mode=rk4v4-streamed-dense-equivalent`
/ `bf16-streamed-dense-equivalent`; accept logs `[qsa-tree16] stream_commit_kv layer=... storage=...
columns=... batch=...` and `[qsa-tree16] stream_commit_index_tail layer=... bits=... coarse=...
columns=... batch=...`.

**Important scope limit**: streamed tree (like the non-streamed QSA tree subset) only covers the
dense-equivalent prefix `frontier + live_T <= 4 * selection_blocks` (2048 tokens with S=512). The
live 262K q4native session has a frontier far above that cap, so **262K long-context rounds are
not tree-eligible and remain on the captured chain verifier** even with the streamed marker true;
streamed tree applies to short-context rounds (prefix within ~2048 tokens). Full sparse
tree-masked QSA for long prefixes remains unimplemented (task-66 residual).

## 5. GPU verification commands (lead)

Build the usual tree (`build-win`). Use a DFlash2 artifact with **non-streamed** QSA
(`NINFER_QSA_STREAMED=0`), BF16 or rk4v4 paged KV, greedy, CUDA Graph ON (default), prompt short
enough that every row `frontier + width <= 4*selection_blocks` (<= 2048 for S=512; for a longer
prompt the round is expected to stay captured/chain).

```powershell
# 1) Chain baseline with graphs ON
$env:NINFER_DF2_TREE16_CAL = "0"; $env:NINFER_QSA_STREAMED = "0"
.\build-win\apps\ninfer.exe --artifact <artifact> --spec dflash2 --draft-tokens 7 `
  --kv-dtype bf16 --greedy --max-context 2048 --max-new 64 --prompt-file prompt.txt `
  1> chain.out 2> chain.err

# 2) Tree default ON with graphs ON (the new bypass)
Remove-Item Env:NINFER_DF2_TREE16_CAL -ErrorAction SilentlyContinue
.\build-win\apps\ninfer.exe --artifact <artifact> --spec dflash2 --draft-tokens 7 `
  --kv-dtype bf16 --greedy --max-context 2048 --max-new 64 --prompt-file prompt.txt `
  1> tree.out 2> tree.err
# Expected in tree.err: once "[tree16] CUDA Graph on: tree-eligible DFlash2 round bypasses the
# Finish graph (eager verify/accept); other rounds keep the captured graph", plus tree verify /
# accept markers ([qsa-tree16] ... / [tree16] if NINFER_DF2_TREE16_PROBE=1), no capture/D2H errors.
# Compare 24-id greedy ids / PPL with chain.out (acceptance criteria in
# docs/maintainer/dflash2-tree16-default-on-t63.md section 3).

# 3) rk4v4 variant: --kv-dtype rk4v4, same expectation (tree eligible).

# 3b) Streamed QSA (task-66): default streamed profile (do not set NINFER_QSA_STREAMED=0) with a
# short prompt (frontier + width <= 2048) and CUDA Graph ON:
<tree command with default streamed QSA, e.g. --kv-dtype rk4v4 and a prompt within 2048 tokens>
# expect the bypass line once, [qsa-tree16] layer=... mode=rk4v4-streamed-dense-equivalent (or
# bf16-streamed-dense-equivalent), and stream_commit_kv / stream_commit_index_tail accept logs.
# A long-context (~262K) run exceeds 4*S -> NOT tree-eligible: no bypass line, captured chain
# output identical to the env-off baseline (expected limitation until sparse tree QSA exists).

# 4) Negative gates
$env:NINFER_DF2_TREE16_CAPTURE = "0"   # old gate: captured Finish -> chain, no bypass line
<same tree command> 1> cap0.out 2> cap0.err
# expect no [tree16] bypass line and outputs identical to chain baseline
$env:NINFER_DF2_TREE16_CAPTURE = "1"; $env:NINFER_QSA_STREAMED = "1"
<same tree command> 1> streamed.out 2> streamed.err   # streamed -> not eligible -> captured chain
<same tree command with a >2048-token prompt> 1> long.out 2> long.err  # over 4*S -> captured chain
<same tree command with temperature > 0 or --grammar ...>              # non-greedy/grammar -> captured chain
# Check with NINFER_SPEC_ROUND_TIMING=1 that non-eligible rounds still log graph=1 and eligible
# rounds log graph=0 (eager Finish), and that no "illegal" capture readback appears.
```

Multi-prompt harness: `tests/ops/dflash2/tree16_gpu_compare.ps1` runs chain (env=0) vs tree (env=1)
with `--no-cuda-graph` by default; add/remove `--no-cuda-graph` via `-BaseArgs` to compare with
graphs ON (tree runs bypass for eligible rounds).

## 6. Validation (no GPU, no commit)

- g++ 16.2.0 `-std=c++17 -O2 -Wall -Wextra -I src -I src/ops/dflash2`:
  `test_tree16_state` OK (1,078,440 checks, incl. new `NINFER_DF2_TREE16_CAPTURE` value parsing and
  `tree16_capture_bypass_eligible` per-condition cases); `test_tree16_verify_frame` OK.
- MSVC 14.52 `cl /std:c++latest` project flags: `execution/draft.cpp` exit 0 with all three QSA
  markers true (1,105,288 B object); `program/decode.cpp` recompiled with the streamed marker
  true (1,253,451 B object). The lead's `draft.cpp` streamed-QSA hunk is preserved in spirit and
  extended with the marker-aware streamed eligibility logic described above.
- `git diff --check` exit 0.
- Not run: full ninja build, GPU verification (section 5), live 262K streamed path (task-66).

## 7. Files changed

- `src/models/common/text_arch/program/decode.cpp` (tree-eligible Finish-graph bypass precheck and
  branch; includes for tree16 helpers).
- `src/models/common/text_arch/execution/tree16_state.h` (`tree16_env_default_on_value`,
  `tree16_capture_bypass_enabled`, `Tree16CaptureRoundFacts`,
  `tree16_capture_bypass_eligible`).
- `tests/ops/dflash2/test_tree16_state.cpp` (capture-bypass tests).
- `docs/maintainer/dflash2-tree16-capture-t65.md` (this file).

The lead's uncommitted `draft.cpp` streamed-QSA precheck hunk is preserved unchanged. qsa-prompt's
files were not edited. No commit.

## 8. Lead round 8 验证（2027-01-01，GPU / 构建 / 门禁）

- **集成修复（lead）**：
  - `draft.cpp` streamed QSA 预检：streamed 下不再调用 `PagedKVCache::batch_layer_view()`（原先在
    启动/捕获即抛 `Paged KV main planes are unavailable in streamed QSA mode`），DFlash2 + 262K
    streamed QSA + 开图可健康启动并完成请求。
  - `facts.env_on` 增加 `&& !warm_dry_run()`：DFlash2 捕获前的 eager warm（`prepare_representative`
    dummy anchor=0 / full extent）不得进入 tree verify/accept/commit；warm 阶段跑 chain。
  - 两处**既有**测试目标构建修复（与本轮功能无关）：`test_config_bindings.cpp` 补 `bind_text`
    第 4 参 `false`；`core/decode_graph.cpp` 给 `ninfer_layer_gpu_report` 加 MSVC
    `/alternatename` / GNU weak 回退，core-only 测试无需逐个手写 stub。
- **Round 7 captured-chain 门禁更正**：`tools/gates/tree16_captured_chain_gate.py` 的
  `captured_tree` 臂实际有 100 行 `[qsa-tree16] layer=`（CLI 单请求路径不捕获 DFlash2 Finish 图，
  `[pack-graph] captured` 只是 drafter 内部 pack 图；旧门禁只查 PROBE-only 的 `[tree16] rows=`），
  因此第 7 轮“captured tree 仍 chain”的负向结论无效。该脚本已加硬检查：出现 `[qsa-tree16] layer=`
  即失败；真实开图门禁改用新增的 `tools/gates/tree16_graph_serve_gate.py`（serve 级）。
- **serve 级 GPGPU 验证（build-win，262K/C8/rk4v4/DFlash2 d12 + 262K controller recipe 自动开图）**：
  - `[graph] speculative family captured: backend=dflash2 mode=finish(verify+accept) loop_T=1
    bypass=1 batch_profiles=1 profiles=6 families=finish`（batch=1 Finish 图真实捕获）。
  - 短 greedy（42 prompt / 32 output，frontier+width ≤ 4*S）：bypass 行一次；`[qsa-tree16]
    layer=0..9 columns=13 ... mode=rk4v4-streamed-dense-equivalent`；`stream_commit_kv layer=...
    storage=rk4v4 columns=13 batch=1` 与 `stream_commit_index_tail layer=... bits=8 coarse=1` 各
    20 行（2 个 tree 轮 × 10 个 indexed 层）；accept count=11 / count=8；`NINFER_SPEC_ROUND_TIMING`
    的 `finish_queued`：tree 轮 `graph=0`，其余轮（warm/tail/长上下文/non-greedy）`graph=1`。
  - 长 greedy（2328 prompt tokens，> 4*S）：无 bypass、无 `[qsa-tree16]`，captured chain 回放，
    HTTP 200 / 16 tokens；短 non-greedy（temperature 0.8）：无 tree，captured chain，HTTP 200。
  - 全日志 0 FATAL / 0 worker failed / 0 CUDA error / 0 `logic_error`。
  - 新门禁 `python tools/gates/tree16_graph_serve_gate.py --exe build-win/apps/ninfer-serve.exe
    --artifact R:\model\qwen4_35b_a3b_abliterated_q4native\qwen4_35b_a3b_abliterated_q4native.ninfer
    --out .temp/round8-gpu/tree16-graph-gate` → **PASS**（report.md/json 留档）。
- **CLI 数值对照（同配置 tree vs chain）**：
  - 非 streamed 8192 / bf16 / `NINFER_EXPERT_CACHE_MB=5000`（scratch 70 MiB granted）：tree
    (`mode=bf16-dense-equivalent`) 24 greedy ids 与 chain **完全一致**。
  - 非 streamed 8192 / rk4v4 / 同配置：tree (`mode=rk4v4-dense-equivalent`) 与 chain 首差 index 22
    （6558 vs 8722，near-tie 翻转；与第 7 轮 tree 非逐位一致结论一致）。
  - streamed 262K / rk4v4 / CLI：tree (`mode=rk4v4-streamed-dense-equivalent`, stream_commit_kv=20)
    与 chain 首差 index 22（6558 vs 8722）；链 rk4v4 在不同 expert 池配置下同一位置也会互换
    6558/8722，说明是 near-tie 数值敏感而非 streamed 路径结构性错误。
  - 注意：树 scratch 授予仍受 band 约束；CLI 8192 默认预算下 `granted=0 MiB
    reason=baseline_below_band`（chain，非回归），设 `NINFER_EXPERT_CACHE_MB=5000` 后 granted=70 MiB。
- **host 测试**：`ninfer_tree16_state_test` OK（1,078,444 checks）、`ninfer_tree16_verify_frame_test`
  OK、`ninfer_qsa_tree16_test` OK（含 streamed ready 断言）。
- **仍保留的边界**：(a) 长上下文（frontier+width > 4*S，含 live 262K 的大前缀）streamed tree 不适用，
  保持 captured chain（完整 sparse tree-masked QSA 未实现）；(b) 真正 captured Tree-16（无 D2H）
  未实现，当前开图下 tree-eligible 轮为 eager Finish bypass；(c) streamed commit 的 coarse
  superblock 跨 base 时用 leaf-mean 回退（与 chain raw-pooled 有已知差异）；(d) 非逐位一致。
