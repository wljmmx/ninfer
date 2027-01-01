# Tree-16 默认 ON 短 greedy 成本优化 — Round 10（task-73）

- 日期：2027-01-01。基线：round 9 `61b435851`（master）/ 工作树 `H:\repo-current`（junction 到
  `H:\TeleAgentWorks\ninfer-4090-port\ninfer`；`git rev-parse HEAD` = `e13f1312c`，round 9 关键文件与
  master 一致）。build-win 的 CMake 源根是 `H:/TeleAgentWorks/.temp/r`（同一 junction 目标，即同一批文件）。
- 写范围：`src/models/qwen3_8_flash/execution/qsa_layer.cpp`、
  `src/models/common/text_arch/state/qsa_stream_runtime.cpp`、
  `src/models/common/text_arch/execution/tree16_state.h`、`tests/ops/dflash2/*`、本文档。
  `draft.cpp` / `pack_drafter.cu` / `dflash2_tree16.*` / `linear_topk` 未改（见 §4 方案，交 lead/dflash-tree）。
- **未跑 GPU、未运行 serve、未 commit**（lead 在 clean worktree 提交）。改动默认生效但不改任何默认开关
  （只去掉重复的 host 读回/同步/上传，语义不变）；新增的诊断 env 默认关闭。

## 1. 结论（先给答案）

Round 9 短 greedy 42/128（DFlash2 d12）实测：Tree ON 90.6–93.6 tok/s，accept 24.7%（93/377），
43.3 ms/round、4.08 tok/round；Tree OFF（`NINFER_DF2_TREE16_CAL=0`）122.7 tok/s，29.7%，
38.2 ms/round、4.65 tok/round。成本 = **每轮 +5.1 ms** + **每轮 -0.57 token**。

1. **每轮更慢的最明确、可安全消除项：QSA tree verify 与 streamed tree accept 的 per-layer
   D2H + `cudaStreamSynchronize`。** 两者都对同一轮的每个 indexed layer（35B 10 层）重复读同一组
   batch 元数据并同步：
   - `qsa_layer.cpp` tree verify 分支：每层 `2*batch+1` 个 D2H + 1 次 `cudaStreamSynchronize`，
     然后每层 3 个 H2D upload + 1 个 `cudaMemsetAsync`（scratch block table / stage positions /
     base positions / offsets）→ **10 次 sync + 40 次上传/轮**。
   - `qsa_stream_runtime.cpp::qsa_stream_tree_commit`：每层 3 个 D2H + 1 次
     `cudaStreamSynchronize` → **10 次 sync/轮**；并每层重新建/排序 targets。
   这两处同步每次都 drain 当前 stream 上已提交的全部 GPU 工作：verify 的每层同步让下一层的
   `qsa_prepare`/indexer/attention 必须等上一层算完才提交（10 个流水线气泡）；accept 的每层同步把 10 层
   commit kernels 串行化（每层 commit 完才发下一层）。所以收益不止 host 时间。
   本轮已实现 round cache：**verify 10→1 次、accept 10→1 次元数据读回+同步；verify 上传 40→4 次/轮**。
2. **每轮 token 更少（接受率 24.7% vs 29.7%）最可疑且与上游有直接差异的来源：Tree-16 selector 以
   `log_z_tail = nullptr`（即 `p_in_top = 1.0`）运行。** `pack_drafter.cu:1312-1320` 明确写
   “No log_z_tail producer exists in ninfer yet (linear_topk returns only the top-16 scores)”。
   上游 Strata 默认 `tail_sink = true`（`engine/include/strata/core/dflash2.hpp:237,242,408`），每轮先跑
   `df2_logits_tail_sink` 算全词表 excluded-tail log partition（`tree_verify_kernels.hpp:16-20`、
   `tree_verify_kernels.cu:62-160`），注释直指症状：“secondary-fork chimeras whose true depth>=2 child
   fell outside top-16 are **crushed instead of normalized to 1.0**”。缺 tail mass 时每行 top-16 概率被
   重新归一化为 1，selector 把预算花在 target 几乎不会走的次叉（chimera）上；13 列预算 = anchor + 12
   节点，任何分支都会把主脊最大深度压到 < rows（d12 时 rows=12、width=13），于是 greedy walk 沿主脊
   匹配到的 accepted 变短 → accepted/round 与“accept 率”一起下降。这是 port 文档已标注的
   calibration-fidelity gap（`docs/maintainer/dflash2-tree16-v0247-port.md` §gaps）。
   证据链见 §4.2；修复在 `pack_drafter.cu`/`linear_topk`（非本轮写范围），方案见 §4.3。
3. **其余成本大头（非 QSA、非本轮写范围）**：tree verify 的 streamed shadow prefix copy
   （每层 pin+cop+release）、`qsa_prepare` 写 scratch、每层 gather、`O(base)` reference 掩码注意力、
   tree GDN per-node verify（4-copy DFS）+ accept 再跑一遍 GDN fold path（a+1 tokens）、PLE per-node
   history；以及 `draft.cpp` 的 Finish per-row 同步与 `pack_drafter.cu` 重复投影 GEMM。清单见 §4.1。

## 2. 本轮改动

### 2.1 `tree16_state.h`：`Tree16RoundMetaCache<Payload>`

纯 host 模板（`hits/store/touch`）：`hits(ordinal)` 仅在 `valid && ordinal > last_ordinal` 为真；
`store()` 才推进 `last_ordinal`；`touch()` 用于命中后推进。契约：
- 同一轮内每层以严格递增的 compact ordinal 调用 → 首层 miss 并 store，后续层命中；
- 新一轮从 ordinal 0 开始（各模型首个 attention 层的 compact ordinal 也 ≤ 上一轮末层值）→ 一定 miss；
- 同一 ordinal 重复调用（重试/重入）→ 不命中；失败层不 store，不污染下次；
- 调用方另做自己的 key 比较（指针/几何），不匹配即重读。

compact ordinal 来源：`text.cpp:4577` `compact = dimension(config_.compact_layer_indices[layer])`，
传给 `qsa_mix(..., compact, ...)`（`text.cpp:4675`）；同一 pass 内随 layer 严格递增，新 pass 重新开始。
`qsa_stream_tree_commit` 的 `layer` 参数是 draft.cpp commit 循环里同源的 compact ordinal
（`draft.cpp:2635-2683`）。Tree verify 仅在 `!capturing` 时进入（`draft.cpp:1535,2005`），因此 cache/sync
不会出现在 CUDA graph capture 中。

### 2.2 `qsa_layer.cpp`：verify 元数据 + scratch 上传 round cache，及 `NINFER_QSA_TREE_TIMING`

- 新增 `QsaTree16VerifyMeta`（key：`&tb`、batch、width、streamed、rk4v4、`kv_table_rows.data`、每行
  `cache_positions/valid_nodes` 指针；值：`base_host/live_host/table_rows_host`；另存已上传的
  scratch 指针 `block_tables/stage_positions/base_positions/offsets_zero`、`logical_pages`、
  `table_rows_cap`）。
- `meta_hit` 时直接用 host 缓存值（仍逐层执行原有合法性校验与几何计算/scratch acquire/
  `qsa_tree16_record_layer_meta` 每层调用）；否则执行原 D2H + 同步并 `store(fidx, payload)`。
- `scratch_match = meta_hit && 上传缓存指针/几何一致` 时跳过 3 个 H2D + offsets memset；否则按原样上传。
  已核对 `offsets_zero` 只被 `prepare_kernel.cuh:17` 读取（`a.offsets[b]`），`qsa_prepare` 不写它；
  base positions / stage positions / block tables 在本轮内也只读，因此每轮上传一次即可。
- 原有 `qsa_tree16_record_layer_meta(fidx, ...)` 仍每层调用（各层 indexer 权重不同）。
- 新增 `NINFER_QSA_TREE_TIMING=1`（默认关，仅诊断）：每层打印
  `[qsa-tree-t] layer=.. batch=.. width=.. meta=.. upload=.. prefix=.. prepare=.. gather=.. attn=.. out=.. total=.. ms meta_reused=0|1 streamed=0|1`
  （host `steady_clock` 分段；`meta` 在 miss 时包含 D2H+sync，命中时≈0）。
- 未改动配置默认、链 verify、prefill/decode 路径；`meta_hit` 只影响 tree verify 分支。

### 2.3 `qsa_stream_runtime.cpp`：accept commit 元数据 round cache + 同一 timing env

- `QsaStreamTreeCommitMeta`：key `runtime/stream/licensed_counts/table_rows/info.base_positions/batch/
  columns/blocks_per_row` + `layer > last_layer`；值 host 拷贝 `base/counts/rows` 与派生的
  `targets`（tiered window 目标 4-token blocks，已 sort/unique）。
- miss：执行原 3 个 D2H + `cudaStreamSynchronize` + 原校验 + targets 计算，成功才 `store(layer, payload)`；
  任一校验失败仍 `return false`（与原来一致，且不写入缓存）。
- hit：`touch(layer)`，跳过 D2H+sync 与重建 targets；**每个 layer 仍各自调用自己的
  `sl.host_tier->pin_blocks(targets)` / `mark_dirty_global` / `pin_blocks(...)` → 各层 host_tier 独立，
  未跨层共享 pin**；`commit_kv` / `commit_index_tail` / `record_window_release` 与原来逐字一致。
- 命中时不再逐层重复校验缓存值（这些值在 miss 时已验证通过，且 key 未变）；若元数据真变了，
  key（指针）或新的 round（layer 0）会触发重读。
- 同一 `NINFER_QSA_TREE_TIMING=1` 打印
  `[qsa-tree-commit-t] layer=.. batch=.. columns=.. meta=.. pin=.. kv=.. tail=.. release=.. total=.. ms meta_reused=0|1 targets=N`。
- 未改非 streamed/paged 路径、`QsaStreamRuntime` 结构、默认值。

### 2.4 测试

- 新增 `tests/ops/dflash2/test_tree16_round_cache.cpp`（纯 host，65 checks）：同轮 10 层只读一次、
  第二轮重读、单层 round 每轮重读、同 ordinal 重复/乱序/touch/低 ordinal 重读、payload 值透传；
  并在 `tests/ops/dflash2/tests.cmake` 注册 `ninfer_tree16_round_cache_test`（`LIBRARIES ninfer_ops`）。

## 3. 构建与测试（实测）

- `g++ -std=c++20 -fsyntax-only -I src -I include -I third_party -I <CUDA include>`：
  `qsa_layer.cpp`、`qsa_stream_runtime.cpp` 均 0 error。
- build-win（MSVC，同一 junction 源码）：`ninfer_model_runtime` 的
  `qsa_layer.cpp.obj` / `qsa_stream_runtime.cpp.obj` 已按新源码编译（字节搜索确认含
  `qsa-tree-t` / `meta_reused` / `qsa-tree-commit-t` 字符串）；
  `ninja -C build-win ninfer_tree16_round_cache_test` 成功。
- 运行通过：
  - `build-win/tests/ninfer_tree16_round_cache_test.exe`：OK（65 checks）。
  - `ninfer_tree16_state_test.exe`：OK（1,078,454 checks）。
  - `ninfer_tree16_plan_test.exe`：OK（slot roundtrip + sentinel/cutoff + best spine）。
  - `ninfer_tree16_verify_frame_test.exe`：OK（chain + branching mask + non-monotone positions + random bands + SpeculativeTree parity + tail/clamp + slots ref + gate）。
- `git diff --check` 对我改的 5 个文件：0（仅 LF/CRLF 提示）。
- **未跑 GPU**：实际 tok/s 与 ms 收益需 lead A/B（§5）。

## 4. 进一步分析与建议（按负责范围）

### 4.1 每轮成本的完整清单与归属

| 项 | 位置 | 归属 | 状态/建议 |
|---|---|---|---|
| verify 每层 D2H+sync（10/轮）+ 4 上传/层 | `qsa_layer.cpp` tree 分支 | qsa-prompt | **本轮已缓存（10→1 sync、40→4 上传）** |
| accept 每层 D2H+sync（10/轮）+ targets 重建 | `qsa_stream_runtime.cpp` commit helper | qsa-prompt | **本轮已缓存（10→1 sync）** |
| Finish proposal `valid_nodes` D2H+sync/row；verify setup `live`+`parents` 每 row 两次 sync；GDN counts D2H+sync | `draft.cpp:2193-2197, 2255-2262, 2566-2570` | dflash-tree / lead | 可 batch async + 1 次 sync；proposal 的 `live_pre` 可复用给 setup；GDN counts 与 commit meta 同源（helper 缓存已有 host counts/rows/base，可返回或接受 host_counts 参数） |
| `select_tree16` 重复 `df2_quant_rows` + `hidden_projection` GEMM（每 lane 每轮一次，rank=256，k=12） | `pack_drafter.cu:1291-1296` vs `draft.cpp:1195-1204` 已 `project()` | dflash-tree / lead | 共享投影/量化结果（或把 `projected` 传入 `select_tree16`；注意 quant 输入 `i.fn_` 与 `projected` 的量化格式） |
| streamed tree verify shadow prefix copy：每层 `pin_blocks` + copy kernel + `record_window_release` | `qsa_layer.cpp` tree 分支 `streamed` 块 | qsa-prompt | 每层 host_tier 独立，不能跨层共享 pin；短上下文量小；更长 base 可考虑合并 chunk 或缓存 globals |
| `qsa_prepare` 写 scratch、每层 gather KV 列 | `qsa_layer.cpp` tree 分支 | qsa-prompt | scratch 几何按 `4*S`（S=512 → 32 pages/row）；短贪心 base 小、开销有限；`logical_pages` 是 4*S 上限但 attention 只遍历 `base` |
| masked dense tree attention 是 `O(base)` reference kernel（每 query head×列重读 key；源码注释自称 “correctness-first building block, not the tiled production attention”） | `dflash2_tree16.cu:720-724` | dflash-tree / lead | 42/128 token 上下文很小；base 接近子集上限 4*S=2048 时估算 keys/round ~3.3GB（13 列×12 头×base×D×2B×K+V×10 层），需 profiling；可做 tiled/multi-query KV-outer 或 QSA sparse GQA 复用 |
| tree GDN verify（per-node 4-copy DFS）+ accept `tree16_gdn_commit_path` 对 a+1 tokens 再过一遍 GDN 层；PLE per-node rebuild；accept QSA commit kernels | `tree16_gdn.cpp:204-226`、text.cpp tree GDN 分支、draft.cpp accept | dflash-tree / lead | Tree 模式固有额外 GPU 工作；用 `NINFER_DFLASH_TIMING=1` 的 verify/accept ms 与 chain 对照定量 |
| tree verify frame/plan 缓存、selector 只在需要时跑 | `draft.cpp:1414-1490`（round 9 已有 pre-gate/invalidate） | dflash-tree / lead | 已做 |

### 4.2 接受率 24.7% vs 29.7% 的分析

- **结构**：d12 时 tree `nodes = min(16, real_columns+1) = 13`，与链 verify width=13 相同；tree 13 列 =
  anchor + 12 节点。accepted 是 greedy walk 沿树边匹配 target token 的边数（`df2_tree16_accept_greedy_kernel`,
  `dflash2_tree16.cu:542-582`；host 参考 `walk_tree16_greedy`，`dflash2_tree16.h:278-300`），
  emitted = accepted + 1。13 个节点一旦分叉，主脊最大深度 < 12，所以**树只要把节点分给分支，就降低
  单条主脊可接受的最大长度**；只有分支带来的额外正确路径能补偿。
- **校准缺口（代码级证据）**：
  - `pack_drafter.cu:1312-1320`：`df2_select_tree16_calibrated(..., /*log_z_tail=*/nullptr)`；
  - kernel：`dflash2_tree16.cu:140-164` `if (log_z_tail != nullptr) {...} else pit=1.0`，随后
    `inv_z = p_in_top / z`（每行 top-16 重新归一化）；
  - 上游：`set_tree16_mode(bool on, bool tail_sink = true)`（`strata-official/engine/include/strata/core/dflash2.hpp:242`，
    `tree_sink_ = true` 在 :408）；`df2_logits_tail_sink`（`tree_verify_kernels.hpp:16-20`，`tree_verify_kernels.cu:62-160`，
    含 2-stage `part_scratch`）；上游每轮在 `tree_sink_` 为真时计算 `d_lzt` 并传入 tree16 selector
    （`dflash2.cpp:1258-1300, 3123-3140`）；`tree_verify_parity.cpp:241` 测试“log_z_tail >> max(sc) 时
    reach[1] 被压到 <0.01”。
  - 机理：某行真正的高概率续接落在 top-16 之外时（unary top-16 之外），该行的真实 top-16 质量远小于 1；
    没有 tail mass 时它被当成 1，次叉的 reach 被高估 → best-first 扩张把节点投给次叉（chimera）而不是主脊。
    主脊变短 + 分支命中率低 → accepted/round 下降、tokens/round 下降，正好对应 3.21 vs 3.86 accepted/round。
  - `row_alpha`：GPU kernel 内已由 `log_z_tail` 计算 `p_in_top`（`dflash2_tree16.cu:4057-4074` 对应 port
    的 140-164）；host 参考 `select_tree16_calibrated_host` 的 `row_alpha` 也可由相同量得到；ninfer 无需再传。
- **快速验证假设的 A/B**：`NINFER_DF2_TREE16_PROBE=1` 每轮打印
  `[tree16] rows=.. budget=.. T=.. anchor=.. spine=N first=..`；若 `spine` 明显小于 `rows`（如 6–8 vs 12），
  即树预算大量花在分支而不是主脊 → 与“chimera”一致。进一步可临时让 selector 只在 root 行展开（近似链）
  或调小 `beta0/beta_deep`/增大 `tau` 做 sensitivity；正式修见 §4.3。
- **其他已排除/低嫌疑**：
  - frame kernel（`dflash2_tree16.cu:501-540`）positions = base+depth、visible = (anc|self)&live_mask、
    tail 列 inert；accept kernel 沿 parent 匹配 target_tokens，逻辑自洽（已静态核对）。
  - QSA tree verify 是 dense-equivalent 子集（base+live ≤ 4*S，indexer 会选全部 blocks），掩码与链
    sparse 注意力在数学上等价；本轮未发现掩码浪费。
  - GDN/PLE per-node、QSA shadow prefix 的数值正确性有前几轮 GPU 测试覆盖；若接受率仍低，需要
    `NINFER_DF2_TREE16_PROBE` + 一段 `NINFER_DUMP`/EDGE_DUMP 离线复核树路径与 target 的对齐（dflash-tree 范围）。

### 4.3 log_z_tail 生产者的推荐修法（交 dflash-tree / lead，非本轮写范围）

1. **首选：扩展 `ops::linear_topk` 同时输出 per-column 全词表 logsumexp（或 `log_z_tail`）**。ninfer 的
   `linear_topk` 是 fused full-vocab 头，明确“no dense vocabulary-logit tensor is an observable
   intermediate”（`include/ninfer/ops/linear_topk.h:30-42`），所以不能直接套上游对 logits 物化的
   `df2_logits_tail_sink`。在 top-k 已有全词表行扫描里加 online logsumexp（行分块最大值 + 重缩放和，
   CTA 间归约）输出 `log_z_all[U]`，再用 `log_z_tail = log(exp(log_z_all) - Z_top16)` 或直接提供
   `log_z_tail`（上游 kernel 就是这样从 `topval` 与全词表 `s_all` 求 tail）。`linear_topk` 的输出新增一个
   tensor 参数或新重载（影响 `draft.cpp`/`startup.cpp` workspace 尺寸）。
2. 或者：在物化 logits 的路径（`NINFER_DFLASH2_PACK_HEAD=linear` / `tier0_head` 等，draft.cpp:1320+）
   提供 logits 指针后移植上游 `df2_logits_tail_sink`（1-stage 与 2-stage 版本；注意 full-vocab 读取
   成本约 n_vocab×4B×rows = 248k×4×12 ≈ 12MB/lane/轮，短 greedy 可接受但需单独 GEMM/logits buffer）。
3. `PackDrafter::select_tree16` 增加 `const float* log_z_tail` 参数并透传给
   `df2_select_tree16_calibrated` 已有的 `log_z_tail` 形参（kernel 分支已实现）；`Implt` 加一块
   `rows` float 的 device 缓冲（或复用 out 空间）。A/B：默认 tail_sink ON vs 旧 nullptr，观察
   `NINFER_DF2_TREE16_PROBE` spine 与 accept 率；同时可对照 `NINFER_DF2_TREE16_CAL=0` 链基线。
4. 可选：移植上游宽度策略 `select_tree16_width_policy` / `CalibratedEv`（基于 draft confident /
   `--draft-conf` 默认 0.35，`<=0` 用 FullCap；`dflash2_tree16.h:388-423`），按置信度裁剪树宽度以省 verify
   成本——ninfer 目前没有 `--draft-conf`/EV 路径。

### 4.4 Strata 上游已核对的相关实现（audit-3 另有全面审计，此处只列 tree 成本/接受率）

- tail-sink 默认 ON：`set_tree_mode(bool on, bool tail_sink = true)`、`set_tree16_mode(bool on, bool tail_sink = true)`
  （`engine/include/strata/core/dflash2.hpp:237,242`；成员 `tree_sink_ = true` :408）。
- `df2_logits_tail_sink`（`engine/include/strata/kernels/tree_verify_kernels.hpp:16-20`；
  `engine/src/kernels/cuda/tree_verify_kernels.cu:62-160`）：exact excluded-tail log partition，
  1-stage 与 2-stage（`part_scratch`，`kTailParts=16`）；测试 `engine/tests/cuda/tree_verify_parity.cpp:202-241`。
- 上游 calibrated Tree-16 kernel（`dflash2.cu:3925+`）在 `log_z_tail != nullptr` 时计算
  `p_in_top`（:4057-4074）；调用方 `dflash2.cpp:1258-1300`（fork 到第二 stream `cs2_` 与链 selector
  `df2_select` 并行；tree_sink→tree16 selector 顺序）与 `:3123-3140`（两 branch 各算 lzt）。
  并行 fork 只能隐藏 draft 段的 selector 时间，不改变 verify 成本。
- 宽度策略：上游 `Tree16WidthPolicy` / `select_tree16_width_policy`（ninfer 的移植头
  `src/ops/dflash2/dflash2_tree16.h:388-423`）；`draft-conf 0.35` 默认，`<=0` FullCap。
- 上游树预算 `min(16, TreePlan16::kMaxT, kWindowMaxT)`（`dflash2.cpp:3132`），与 ninfer `nodes=min(16, real_columns+1)=13` 同量级。

## 5. Lead GPU A/B 与验证建议

统一：短 greedy 42/128（DFlash2 d12，q4native rk4v4 262K/C8），对比 Round 9 数字
（Tree ON 90.6–93.6 / accept 24.7% / 43.3 ms/round；CAL=0 122.7 / 29.7% / 38.2 ms/round）。

1. **本轮改动验证（默认即生效，无新 env 开/关）**：
   - 开 `NINFER_DFLASH_TIMING=1` + `NINFER_QSA_TREE_TIMING=1`（tree verify 是 eager，`!capturing`，
     graph 开关不影响 tree 路径；可先用 `--no-cuda-graph` 排噪音）。
   - 期望：`[qsa-tree-t]` 每轮仅 `layer=首个 compact` 的 `meta_reused=0`（meta 含一次 D2H+sync），
     其余 9 层 `meta_reused=1` 且 `meta≈0.00x`、`upload≈0`；`[qsa-tree-commit-t]` 每轮仅首个
     `meta_reused=0`，其余 `meta_reused=1`、`meta≈0`；`targets` 每层相同。
   - 看 `NINFER_DFLASH_TIMING` CSV 的 `verify_ms`、`accept_ms` 中位数相对 Round 9 的下降；
     预期 verify 下降来自 9 次 sync 消除 + 每层 4 次上传消除，accept 下降来自 9 次 sync 消除。
     若 `meta_reused` 不是每轮恰好一次 `0` 或 `total` 没降，先查调用顺序/compact ordinal。
   - 冒烟正确性：accept 率/tokens/round 应与 Round 9 逐位一致（缓存只省重复 host 读回，不改
     元数据取值）；若出现差异，优先查 `qsa_stream_tree_commit` 的 key 是否误命中了不同 round
     （特别是同 ordinal 重入）。
2. **接受率诊断**：
   - `NINFER_DF2_TREE16_PROBE=1`：记录每轮 `[tree16] rows=12 budget=13 T=.. spine=..` 分布；
     `spine` 均值明显 < 12 → 分支/主脊假设成立。
   - `NINFER_DF2_TREE16_CAL=0` 对照链（已有基线）；若 dflash-tree 落地 `log_z_tail`，A/B
     `tail_sink` ON vs `nullptr`（同 `NINFER_DF2_TREE16_CAL=1`），看 accept 率、tokens/round、spine。
   - `NINFER_DFLASH_TRACE=1`（`[dfl] accept done`）/ `NINFER_DFLASH2_EDGE_DUMP`（selector 分数离线定价树）。
3. **进一步成本拆分（按需）**：
   - `NINFER_DFLASH_TIMING=1` 的 draft/verify/accept 三段对比 Round 9；tree 额外 verify（GDN/PLE/
     masked attention/prefix copy）和 accept（accept kernels + GDN fold path + QSA commit）各占多少。
   - `NINFER_QSA_OP_TIMING=1`（已有，tree 分支在 gather/after attention/end 打点）看 `[qsa-t]` 的
     gpu prep/idx/gqa 段（tree 分支的 idx 段为空、gqa 段即 masked attention）。
   - `NINFER_QSA_TREE_TIMING=1` 的 `gather/attn/out/prepare` host 段；`meta_reused=1` 时 `attn` 若在
     base 很大时增长，验证 §4.1 的 O(base) 掩码注意力成本。
4. **不改变默认的后续候选（需其他 owner 改动）**：draft.cpp Finish 同步合并；select_tree16 投影
   复用；`log_z_tail` 生产者；上游宽度策略/并行 selector fork；masked attention tiled 化。

## 6. 残余/未决

- **未跑 GPU**：本轮只给代码/测试/静态论证；实际 ms/tok/s 收益必须由 lead A/B 确认。
- 缓存正确性依赖“同一 pass 内每个 indexed layer 调用一次且 compact ordinal 严格递增、新 pass 从
  ≤ 上次末层 ordinal 的值开始”的调用约定（当前 `text.cpp` / `draft.cpp` 满足）；若未来有只调用较高
  ordinal 子集的 pass 且指针不变，可能错误复用——建议后续在 API 增加显式 round epoch 参数，或保持
  现有首层重载约定并在调用方文档化。
- verify 的 `meta_hit` 依赖 `&tb`（`tree16_attention_` 指针）+ 每行指针 + `kv_table_rows.data`；
  若 binding 在栈上重建但行指针/表指针相同，仍会按缓存值复用（同一轮内值必须相同，新一轮 ordinal 0
  会 miss，故安全）。
- `qsa_stream_tree_commit` 缓存不跨 runtime/stream；`batch` 放宽为任意（用 vector），`targets` 仅按
  元数据派生，不含 layer 相关量；非 tiered 层也计算 targets（≤128 项，可忽略）。
- Tree 接受率的具体改进幅度取决于 `log_z_tail` 修复效果（以及可能存在的 GDN/PLE 数值问题）；
  本轮只完成代码级定位与可执行方案。
