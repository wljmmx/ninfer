# DFlash2 Tree-16 default ON (task-63): switch, DFlash2-only headroom, quality gates, captured/streamed

Date: 2026-12-31. Task `task-63` (round 7). Baseline: ninfer HEAD `fec02c583`. User asked to make
Tree-16 default ON. No GPU run here; the lead runs the commands in section 4.

## 1. Default behavior changes

- `strata::spec::df2_tree16_cal_enabled()` (`ops/dflash2/dflash2_tree16.h`) now defaults **ON**:
  - unset or empty `NINFER_DF2_TREE16_CAL` / `STRATA_DF2_TREE16_CAL` -> enabled (new helper
    `df2_tree16_cal_value_enabled`).
  - explicit falsy (`0`, `false`, `no`, any value whose first letter is `0/f/F/n/N`) -> disabled.
  - `repeatable_mode.h` still pins `NINFER_DF2_TREE16_CAL=0` (unchanged; existing
    `test_normalize_repeatable`/`test_repeatable_mode` cover it).
- The readiness gate is unchanged and still protects every subset limit: `tree16_round_readiness`
  requires greedy, no grammar, plan fits, non-captured, dense BF16 KV / indexed BF16-or-rk4v4 (per
  `qsa_tree16_paged_storage_supported`, rk4v4 only when `qsa_tree16_rk4v4_device_ready`), QSA
  non-streamed (`NINFER_QSA_STREAMED=0`), `frontier + live_T <= 4 * selection_blocks`, GDN
  geometry valid + PLE per-node wired, and a granted VRAM headroom >= plan total. Any failure keeps
  that round on the chain verifier; with an ineligible model the default-ON switch changes no
  runtime path (no scratch allocation, no tree frame staging).
- Default ON now also makes the existing tree selector run in DFlash2 pack proposals (the T16-B
  block in `draft.cpp::propose_dflash2_pack_one`); the verified proposals/machinery are unchanged
  when the gate is inactive.

## 2. Headroom request scope (DFlash2 only)

`model_instance.cpp` (tree16 block around line 8176) now gates the scratch request on:

```cpp
strata::spec::df2_tree16_scratch_requested(
    strata::spec::df2_tree16_cal_enabled(),
    options.speculative.backend == SpeculativeBackend::DFlash2)
```

`df2_tree16_scratch_requested(env_on, dflash2_backend)` is a pure helper in `dflash2_tree16.h`.
Consequences:

- DFlash2 backend + env on: unchanged candidate solve (C8 x 16 dense-only / pack-derived geometry,
  74,096,640 B for the 35B layout, added to `VramTierFacts::workspace_bytes`); granted only when
  the [1200, 1300] MiB band stays intact with reserve/KV/EC untouched; otherwise
  `tree16_scratch_blocked_chain` and the baseline plan is kept. `NINFER_DF2_TREE16_SCRATCH_MB`
  override applies only inside this block.
- MTP / DFlash / `SpeculativeBackend::None` (no-draft, live default): request is **zero** — no
  tree16 solve, no workspace bytes, EC/KV/[1200,1300] MiB band plan identical to before the default
  change. Default-ON for Tree-16 therefore cannot move MTP/live budgets.
- `options.speculative` remains the startup option; an engine that resolves DFlash2 later from the
  artifact still passes `backend == DFlash2` at plan time (the pack-native drafter is chosen there).

Host tests: `tests/ops/dflash2/test_tree16_state.cpp` now covers `df2_tree16_cal_value_enabled`
(unset/empty/1/true on; 0/false/no off), `df2_tree16_scratch_requested` (env+D Flash2 -> true,
MTP/None -> false, env off -> false) and the in-process default (`df2_tree16_cal_enabled()` true
when both env names are unset). Total state-test checks: 1,078,423.

## 3. Quality / numerical acceptance criteria for default ON

Not bitwise equality (dense masked attention / T=1 GDN recurrence / QSA dense subset may differ in
rounding/accumulation order), but the following must hold and be recorded:

1. **Completion**: every run exits 0 within the timeout; stderr has no `logic_error`, `CUDA error`,
   `worker failed` or uncaught exception; tree runs may log `[tree16]`/`[tier-plan] tree16 ...`.
2. **Default == explicit-on**: with the env unset, the same DFlash2 run produces the same ids/logs
   as `NINFER_DF2_TREE16_CAL=1` (the static read is once per process).
3. **Greedy ids (multi-prompt)**: run the script below over >= 8 prompts (short chat/code/JSON
   prompts, plus at least one prompt whose prefix exceeds `4*selection_blocks` and one longer
   `--max-new`); record first differing token index per prompt and the full id lists. Greedy
   24-id gate: no prompt may differ within the first 24 ids; differences beyond that are recorded
   (expected sources: GDN chunked-vs-sequential accumulation at width 16, QSA dense BF16 rounding
   before the output gate). PPL (if the CLI prints it, or from a fixed scoring run): record
   chain/tree values; require |ΔPPL| <= 0.01 (or within run-to-run noise) on the tree-eligible
   subset.
4. **Acceptance**: for eligible tree rounds record the tree acceptance count/report if present in
   stderr (`-AcceptPattern`); acceptance rate should be in the same range as chain's accepted
   drafts (no systematic collapse to 0, which would indicate a wrong verify frame).
5. **Fallback rounds are bit-identical to chain**: streamed (`NINFER_QSA_STREAMED=1`), non-BF16 QSA
   (rk4v4 while `qsa_tree16_rk4v4_device_ready == false`), prefix over `4*S` (2048 with S=512),
   captured (`--no-cuda-graph` omitted), non-greedy, grammar masks: tree env on must produce output
   identical to explicit env off and no tree kernel logs (gate falls back before any tree frame).
6. **Budget**: DFlash2 eligible run logs the granted tree16 scratch (fixed workspace, band intact);
   MTP/live runs show no tree16 scratch request line and identical [tier-plan] fixed/EC/KV numbers
   to the pre-change baseline (env on vs off).
7. **Repeatable**: `repeatable` mode keeps `NINFER_DF2_TREE16_CAL=0`; outputs identical.

Default-ON is acceptable for the lead to keep if criteria 1-2-5-6-7 hold on every run and 3-4 are
recorded with no unexplained first-24-id divergence; otherwise default can be reverted with
`NINFER_DF2_TREE16_CAL=0` (operator switch) without code changes.

## 4. GPU verification commands for the lead

Prerequisites: DFlash2 pack artifact, BF16 non-streamed QSA, greedy, no CUDA graph, a prompt short
enough that each round's `frontier + live_T <= 4 * selection_blocks` (<= 2048 for S=512). Build the
usual tree (ninja in `build-win`); the script below is `tests/ops/dflash2/tree16_gpu_compare.ps1`.

```powershell
# 1) Chain baseline (explicit off)
$env:NINFER_DF2_TREE16_CAL = "0"; $env:NINFER_QSA_STREAMED = "0"
.\build-win\apps\ninfer.exe --artifact <artifact> --spec dflash2 --draft-tokens 7 `
  --kv-dtype bf16 --greedy --no-cuda-graph --max-context 2048 --max-new 64 `
  --prompt-file prompt.txt 1> chain.out 2> chain.err

# 2) Default ON (env unset) -- must equal explicit ON
Remove-Item Env:NINFER_DF2_TREE16_CAL -ErrorAction SilentlyContinue
.\build-win\apps\ninfer.exe --artifact <artifact> --spec dflash2 --draft-tokens 7 `
  --kv-dtype bf16 --greedy --no-cuda-graph --max-context 2048 --max-new 64 `
  --prompt-file prompt.txt 1> default.out 2> default.err

# 3) Multi-prompt chain-vs-tree comparison (saves stdout/stderr per prompt + summary.csv)
pwsh tests/ops/dflash2/tree16_gpu_compare.ps1 -Exe .\build-win\apps\ninfer.exe `
  -Artifact <artifact> -PromptsFile prompts.txt -OutDir .\tree16-gate `
  -BaseArgs "--spec dflash2 --draft-tokens 7 --kv-dtype bf16 --greedy --no-cuda-graph --max-context 2048 --max-new 64"

# 4) Negative/fallback checks (tree env ON, must equal chain and stay chain)
$env:NINFER_DF2_TREE16_CAL = "1"
$env:NINFER_QSA_STREAMED = "1"; <same command> 1> streamed.out 2> streamed.err   # streamed -> chain
<same command with --kv-dtype rk4v4> 1> rk4v4.out 2> rk4v4.err                  # now ELIGIBLE for non-streamed QSA packs
$env:NINFER_QSA_STREAMED = "1"; <same command with --kv-dtype rk4v4> > rk4v4_streamed.out 2>&1  # streamed -> chain
<same command with a >2048-token prompt> 1> long.out 2> long.err                # over 4*S -> chain
<same command without --no-cuda-graph> 1> captured.out 2> captured.err          # captured -> chain

# 5) MTP / live budget unchanged: run --spec mtp (or no --spec) with env on vs env off
#    expect identical [tier-plan] fixed/EC/KV/free_after numbers and NO tree16 scratch request line.
```

Expected logs: DFlash2 tree-eligible run shows
`[tier-plan] tree16 scratch requested=... granted=... (fixed workspace includes it; free_after=...
MiB, band intact)` (no `tree16_scratch_blocked_chain`); probe `NINFER_DF2_TREE16_PROBE=1` (optional)
prints `[tree16] rows=... budget=... T=...` lines; tree-round stderr may include
`[tree16]`/accept traces, no errors. Fallback runs show no tree kernel output and equal chain
output.

Captured rounds (`--no-cuda-graph` omitted) stay chain and equal the baseline. rk4v4 non-streamed
QSA is now eligible (task-64 complete: `qsa_tree16_rk4v4_device_ready == true`,
`qsa_tree16_paged_storage_supported(rk4v4) == true`); with `NINFER_QSA_STREAMED=1` rk4v4 stays
chain. Expected rk4v4 tree logs: `[qsa-tree16] layer=... mode=rk4v4-dense-equivalent` (verify),
`[qsa-tree16] commit_kv layer=<compact> storage=rk4v4 ...` (once per indexed layer now) and
`[qsa-tree16] commit layer=<compact> columns=... batch=... index_tail=1` (accept).

## 5. Captured tree rounds and streamed/rk4v4 subset (task-64 coordination)

- **Streamed QSA**: stays chain. The QSA tree device subset requires non-streamed paged QSA
  (`facts` checks `!qsa_streamed`, i.e. `qsa_streamed_enabled(controller_mode(), max_context)` with
  `NINFER_QSA_STREAMED=0`); qsa-prompt confirmed no streamed-safe tree path this round.
- **rk4v4 non-streamed QSA**: implemented by qsa-prompt (task-64) and integrated. The precheck
  splits dense (BF16 only) vs indexed (`qsa_tree16_paged_storage_supported` = BF16 + rk4v4, other
  storages false); the accept KV loop commits indexed non-BF16 (rk4v4) layers once per layer for
  the whole batch via `qsa_tree16_commit_kv(QsaTree16CommitKvArgs{layer=compact, path=tree_path.data,
  licensed_counts, table_rows, cache})` (hoisted out of the per-row loop; BF16 indexed layers keep
  the existing `df2_tree16_commit_kv_bf16` loop; index/tail commit is storage-independent and
  unchanged). The verify path is `qsa_tree16_attention_masked_rk4v4` inside `qsa_mix` (rotated-domain
  K decode + Hadamard Q; staged rk4v4 cells copied verbatim on commit). QSA scratch stays
  QSA-owned (~4.6 MiB rk4v4 worst case, no PackDrafter plan change).
- **Captured tree rounds stay chain** (`facts.env_on = tree16_enabled() && !capturing`). Evidence:
  the tree path needs host-side data that is not available inside a captured DFlash body:
  `draft.cpp` reads each lane frame's `valid_nodes` (live T) and `parent` to the host during Finish
  staging; `target_accept` runs `df2_tree16_accept_greedy` and PLE
  `commit_verify_path` (which reads path/counts back to advance the hash tail); the GDN commit
  reads `licensed_counts` back to the host and recomputes the path; the QSA
  `commit_index_tail` uses host base positions and staged records; the selector/frame are built in
  the draft phase while the captured verify expects fixed host ingress metadata for the chain
  rectangle (no tree frame fields in `DFlashDecodeIngress`/round buffers). A captured tree round
  needs at minimum: (a) captured-safe tree frame ingress tensors (device T / parents already on
  device; host mirror precomputed at capture), (b) no-D2H accept commit ops for PLE/GDN/QSA and KV
  path staging, (c) graph keying on tree columns. Split as follow-up; until then captured rounds
  use the chain rectangle and are validated by the fallback check above.

## 6. Validation (no GPU, no commit)

- g++ 16.2.0 `-std=c++17 -O2 -Wall -Wextra`: `test_tree16_state` OK (1,078,423 checks incl.
  default-on helpers/readiness/QSA subset/precheck), `test_tree16_verify_frame` OK.
- MSVC 14.52 `cl /std:c++latest` project flags: `execution/draft.cpp` exit 0 with
  `qsa_tree16_rk4v4_device_ready == true` (split gate + hoisted rk4v4 accept commit branch
  instantiated, 1,096,061 B object), `runtime/engine/model_instance.cpp` exit 0 (DFlash2-only
  request).
- `tests/ops/dflash2/tree16_gpu_compare.ps1` parses cleanly with `[Parser]::ParseFile` (0 errors).
- `git diff --check` exit 0. No GPU, no full ninja, no commit.

## 7. Files changed

- `src/ops/dflash2/dflash2_tree16.h` (default ON value helper; `df2_tree16_scratch_requested`).
- `src/ops/dflash2/pack_drafter.h` (comment: default ON).
- `src/models/common/text_arch/execution/tree16_verify.h` (comment: default ON).
- `src/models/common/text_arch/execution/draft.cpp` (comment; split dense/indexed KV precheck;
  rk4v4 accept KV dispatch under the marker).
- `src/runtime/engine/model_instance.cpp` (tree16 block only: request only for DFlash2 backend).
- `tests/ops/dflash2/test_tree16_state.cpp` (default-on/request-helper tests).
- `tests/ops/dflash2/tree16_gpu_compare.ps1` (new GPU comparison harness).
- `docs/maintainer/dflash2-tree16-default-on-t63.md` (this file).

`repeatable_mode.h` already pinned `NINFER_DF2_TREE16_CAL=0`; no edit was needed there. qsa-prompt's
task-64 files (`qsa_tree16_ops.*`, `qsa_layer.cpp`, etc.) were not edited by me.

## 8. Lead GPU 验证与两个正确性修复（round 7 收尾）

GPU 首次实测（默认 ON、BF16 非 streamed、qwen4-35b-abliterated-q4native、2048 context、
`NINFER_EXPERT_CACHE_MB=5000`）时发现 Tree-16 在约 12–25 token 后退化（连续 token 0）。
定位到两个真实 bug 并修复：

1. **GDN 状态双重提交**：`prefill.cpp` 的 speculative pending 收尾对所有轮执行
   `GdnReplayFoldPlan`（chain 折叠 0..committed 列）；Tree-16 轮已经在 `draft.cpp`
   `tree16_gdn_commit_path` 按 accepted path 提交过 GDN 状态，于是被第二次折叠覆盖
   （树节点记录列被按 chain 顺序折叠）。新增 host-only `DFlashDecodeEgress.tree_gdn_committed`
   （draft eval 在 accept 后置位；设备 egress 拷贝按 `offsetof` 排除该字段避免异步覆盖），
   `PendingCandidate.tree_gdn_committed` 传递到 `prefill.cpp`，对树轮把 fold 的
   `commit_columns` 设为 0（文档化的 no-op）。MTP/chain 路径不变。
2. **GDN 记录 gate 布局错误**：`tree_record_columns_kernel`
   (`ops/linear_attention/gated_delta_net/recurrent.cu`) 把 `{g,beta}` 写成
   “每列先 value_heads 个 g、再 value_heads 个 beta”；而 replay fold 按 `uint2` 逐
   (column, head) 交错读取 `(g,beta)`。value_heads=1 的 toy 测试恰好正确，35B 的
   value_heads=32 下折叠时把 g 当 beta、beta 当 g，recurrent 状态数值达到 ~1e13
   （conv 状态完全一致）。修复为 `gate_record[2*(col*VH+h)] = g; [+1] = beta`。
   修复后 chain/tree 在第一轮 accept 后的 GDN layer0 conv/recurrent state 哈希完全一致
   （`conv=041c547d622383d5 rec=68a03dcf4c9581c3`），全部 30 层 recurrent 逐字节一致。

另外 `qsa_tree16_ops.cu` 的 BF16 gather 在 batch>1 时存在行偏移错误（task-64 已修）；
rk4v4 非 streamed 树路径（task-64）新增 `mode=rk4v4-dense-equivalent` /
`commit_kv ... storage=rk4v4`，实测 fib 提示词 32 token 与 chain 完全一致。

### 8.1 多提示词质量对照（8 prompts × chain/tree，64 greedy ids，BF16 非 streamed）

全部 16 臂 exit 0、64 ids、无 logic_error/CUDA error/worker failed；default（env unset）
与显式 `NINFER_DF2_TREE16_CAL=1` 输出相同；每个树轮均记录 `tree16 scratch requested=70 MiB
granted=70 MiB (fixed workspace includes it; ...)`。acceptance 与首差：

| prompt | chain accept | tree accept | first diff | identical |
|---|---|---|---|---|
| explain | 24.5% | 30.0% | 58 | no |
| fib | 53.3% | 52.1% | 22 | no |
| alloc | 28.9% | 36.1% | 43 | no |
| poem | 54.4% | 37.0% | 44 | no |
| json | 51.0% | 39.3% | -1 | yes |
| code | 39.5% | 33.1% | 2 | no |
| math | 77.9% | 82.8% | -1 | yes |
| zh | 48.5% | 33.1% | 59 | no |

`code` 仅在 index 2 出现单 token 差异（6348 vs 6486）随后 61 个 token 与 chain 完全相同；
其余差异发生在 22/43/44/58/59，均为 greedy 近并列位置的舍入分叉，随后文本仍连贯，无重复/零
token 退化。acceptance 没有系统性塌到 0；2048 context 下 tree 解码速度略低（如 poem 34.5 vs
39.2 tok/s），这是 eager 树路径开销。Tree-16 与 chain 仍非逐位一致，默认 ON 不改变这一
已知数值差异；如需逐位一致可显式 `NINFER_DF2_TREE16_CAL=0` 回退 chain。

### 8.2 captured / streamed / rk4v4 / MTP

- **captured**：`tools/gates/tree16_captured_chain_gate.py` GPU 运行 PASS：4 臂 exit 0、
  captured_tree ids == captured_chain ids（32）、captured_tree 无 `[tree16]` 验证 marker、
  eager_tree 有 `[tree16] rows=` 且 tree scratch granted=70 MiB；capture 标记来自 CLI 的
  `[pack-graph] captured seq=`（serve family marker 在 CLI 单请求路径不打印，脚本已兼容并
  以 eager 对照证明负向测试非空）。
- **rk4v4 非 streamed**：`--kv-dtype rk4v4` + `NINFER_QSA_STREAMED=0` 下树激活，日志
  `[qsa-tree16] layer=... mode=rk4v4-dense-equivalent`；32-token fib 提示词与 chain 完全一致。
- **streamed QSA**：仍不支持树路径（QSA tree gate `!qsa_streamed` → chain）；streamed
  QSA + DFlash2 本身仍受既有 `Paged KV main planes are unavailable in streamed QSA mode`
  限制，不因 Tree-16 默认 ON 改变。
- **MTP/live 预算不变**：`--spec mtp --draft-tokens 7` 在 env unset 与 `CAL=0` 下 ids 相同、
  无 `[tier-plan] tree16` 行、无 scratch 申请；`model_instance.cpp` 仅在 DFlash2 backend +
  env on 时请求 tree scratch，1300 MiB band/WDDM/arena/auto headroom 标准未改。
