# Strata v0.2.45 可移植优化落地：P0 / P1 与 P2/P3 结论

日期：2026-12-30。基线：`29b0623de`。本次只落地可验证的 P0（运行期自适应 MTP 窗口）与 P1（两级 draft 提议词表，opt-in）；P2/P3 经源码与行为核对后不直接移植，记录证据与后续门槛。

## 1. 结论摘要

| 项 | 状态 | 默认行为 | 说明 |
|---|---|---|---|
| P0 自适应 MTP 窗口 | 已实现、已验证 | 关闭（opt-in） | 同时规划宽/窄两套 MTP 帧；按接受率与延迟在轮间切换；loop T≥2 默认守卫在宽帧 |
| P1 两级 draft 词表 | 已实现、已验证 | 关闭（opt-in） | 身份 proposal head 的前缀缓存 + hold 回退全头；Flash-Next full artifact 没有独立 draft 词表 |
| P2 GDN_TC / GDN_CONVL2 | 评估完成，不移植 | 无变化 | NInfer 已有 TC chunked GDN、融合输入投影+卷积、融合 conv+SiLU 及 GDN 内 L2 norm |
| P3 QSA prompt / prefill no-borrow 等 | 评估完成，不移植 | 无变化 | 与 NInfer 的 QSA stream 和静态 host-leg 架构不同，需独立 profiling 立项 |

## 2. P0：运行期自适应 MTP 窗口

### 2.1 实现

- `src/models/common/text_arch/program/round_buffers.h/.cpp`：在 `RoundStateSpec`/`RoundStateLayout` 增加 `adaptive_draft_window` 与第二套 `MtpDecodeState`（低帧）；低帧有独立布局、持久化区与每 lane 的 `MtpDecodeState`。
- `src/models/common/text_arch/program/planning/startup.h/.cpp`：`SequencePlanningInputs`/`SequencePlanImpl` 传入 `adaptive_draft_window`，为低宽单独规划 `GdnReplayRecordLayout`（`replay_records_low`）和 ReplaySSM fold。P0 环境变量在进程启动时静态读取：
  - `NINFER_MTP_ADAPTIVE=1`：开启第二帧；low 默认 `wide/2`；
  - `NINFER_MTP_ADAPTIVE_LOW=N`：显式设置低宽，必须满足 `1 <= N < draft_window`；
  - `NINFER_MTP_ADAPTIVE_LOW_ONLY=1`：始终用低帧（调试/对照）；
  - `NINFER_MTP_ADAPTIVE_LOOP=1`：允许 T≥2 loop 请求也使用自适应（默认禁用，见限制）；
  - `NINFER_MTP_ADAPTIVE_LOG=1`：打印每轮策略状态。
- `src/models/common/text_arch/program/program_impl.h`、`execution_context.h`：保存 `adaptive_draft_window`；`MtpBatchContext` 使用低/宽帧指针，低宽复用同一套 MTP batch 路径。
- `decode.cpp`：`decode_mtp_batch` 按 batch 严格多数选择本轮窗口（单 lane 即自己的选择；混合 batch 以多数票决定）；host ingress/egress、QSA tail、验证/接受、统计和 `pending.mtp_window` 都按选中宽度接线。低宽强制 eager；只有宽帧且 `mtp_round_graph_enabled()` 时可安装合并的 Round 图。
- `prefill.cpp`：`resolve_pending_raw` 根据 `PendingCandidate.mtp_window` 选择对应帧、低宽 `ReplaySSM` 记录与 `replay_fold_low`，并校验同一 pending batch 的宽度一致；接受 token 的 `width` 使用 `pending_window + 1`。
- `decode.cpp` 的 `install_sampling`：每个新请求调用 `mtp_adaptive_init` 重置统计与 `mtp_tier0_hold`。

### 2.2 运行期策略

- 宽、窄两帧各先探索 4 轮（每轮给对应帧的 EWMA 延迟赋值）；之后用「期望 licenced token 数 / EWMA 秒」比较。期望 token 数为 `1 + Σ position(accepted/offered)`，未见位置使用 0.5 的保守先验。
- 延迟为 `0.8*old + 0.2*new` 的 EWMA；两侧比值差距超过 5% 才切换；每 32 次决策强制探索另一帧一次，避免接受率漂移后锁死。
- `LOW_ONLY` 覆盖所有决策；loop 守卫在 `mtp_adaptive_init` 与 `observe` 中都检查 `execution::loop_extra_pass_rows() > 0`，未显式设置 `NINFER_MTP_ADAPTIVE_LOOP` 时关闭自适应。

### 2.3 验证结果

测试脚本 `.temp/flashnext-fix/loop_e2e.py`，模型 Qwen3.8-Flash-Next full，T2/arena 32300 或 T1/arena 30400（T1 需 `--extra-env NINFER_LOOP_PASSES=2` 才进入 loop 语义；注意脚本子进程不继承 PowerShell 环境变量，必须用 `--extra-env` 传入）。

| 运行 | 关键设置 | 结果 |
|---|---|---|
| `p0_mtp_wide` vs `p0_mtp_adapt2` | T2, draft=8, graph | HTTP200；宽 17.296s / 自适应 15.871s；输出 144 / 148 字符（不同 draft 宽度导致轨迹不同，非正确性要求逐字同宽） |
| `p0_mtp_lowonly` vs `p0_mtp_d4_eager` | T2, eager, adaptive low=4 | 均 HTTP200，输出均 196 字符且逐字一致（验证窄帧 verify/accept/ReplaySSM 路径正确） |
| `p0_mtp_t1_d8` / `p0_mtp_t1_d4` / `p0_mtp_t1_adapt` | T1, eager | 输出均 293 字符，逐字一致；自适应 13.243s 快于对照 13.808–14.729s |
| `p0_mtp_adapt_loopguard` | T2, loop, adaptive 默认守卫 | 按宽帧输出（144 字符），与固定宽一致方向；确认未自动切换 |

### 2.4 限制

- 默认 opt-in；T2+ loop 默认不启用自适应：原生 MTP 在不同 draft 宽度下贪心轨迹本就不同，自适应切换宽度会改变最终文本，无法满足 loop 既有的逐字一致性门禁。T1（非多 pass loop）可 opt-in 使用。
- 低宽帧只走 eager，不走捕获图；混合 batch 以多数票整批选帧，不做每 lane 独立图。
- 当前策略为原型级（探索/EWMA/迟滞/周期重探），只做两类窗口，不做更细的候选宽度搜索。

## 3. P1：两级 draft 提议词表（opt-in）

### 3.1 背景

Flash-Next full artifact 没有 `text.proposal` 的独立 draft 词表/行映射，MTP 提议直接复用完整 `output_head`（Q5，`n=248320, k=2560`）。因此这里的「两级」是同一身份 head 的 **前 N0 行（tier0）与完整 248320 行（全头）**，不是 Strata 那种带 `draft_vocab` 独立子词表的三态实现。

### 3.2 实现

- `src/models/common/text_arch/execution/text.cpp`：`mtp_tier0_prefix_head` 在进程生命周期内缓存 proposal head 的前 `N0` 行。要求 `QuantLayout::RowSplit`、Q5、`k=2560`、`N0 % 64 == 0`、`N0 < w.n` 且非 CUDA 图捕获期；用 `weight_geometry` 计算 code/high/scale 平面字节，逐平面 D2D 拷贝到新分配显存，构造后缀 `LinearParameters`。缓存按源 `qdata` 指针、完整行数、k、N0、qtype、layout 去重，不释放（进程级缓存）。
- `text.cpp` 的 `TextContext` 构造函数在 `execution::mtp_tier0_vocab_enabled()` 且存在 MTP 时构建前缀；只有身份 proposal head（`proposal_head_ids_ == nullptr`）才构建。`set_mtp_tier0_active` 后 `proposal_argmax`、`mtp_propose_topk`、`mtp_propose_topk_strided` 使用 tier0 前缀 logits 和前缀行数。
- `src/ops/linear/q5/q5_dispatch.cpp`：对 k=2560 扩展 Q5 通用路由，支持任意 64 行整数倍前缀（`t<=8` 用 `launch_q5_simt_r8_c4`，否则 `launch_q5_mma_r64_c128`）；未匹配形状保持原有诊断。
- `src/models/common/text_arch/execution/layer_capture.h`：`mtp_tier0_vocab_enabled()`、`mtp_tier0_vocab_rows()`（默认 12800）、`mtp_tier0_hold_rounds()`（默认 32）；`mtp_round_graph_enabled()` 在 tier0 启用时返回 false，打印 `[spec-graph] ... keeping the VerifyAccept capture + eager Draft path`。
- `graphs.cpp`：`mtp_tier0_split` 仅在 MTP + tier0 启用 + 非映射 proposal head 时阻止 merged Round 捕获，并修正日志中的实际 mode。`decode.cpp`/`mtp.cpp`/`execution_context.h`：`MtpBatchContext.mtp_tier0_active` 传给 Draft 阶段；`decode_mtp_batch` 计算 `tier0_eligible`（无 token_ids、rows<public_token_count），batch 中任一 lane `mtp_tier0_hold != 0` 本轮所有 lane 用全头。每个 lane 检查本轮全部 licensed tokens：若任一 `token >= rows` 则把 hold 置为 `mtp_tier0_hold_rounds()`，否则若 hold>0 则递减。`NINFER_MTP_TIER0_LOG=1` 打印 `[mtp-tier0] hold set/cleared`。
- 环境变量（均须进程启动前设置）：`NINFER_MTP_TIER0_VOCAB=1`、`NINFER_MTP_TIER0_ROWS`（默认 12800；已验证 65536）、`NINFER_MTP_TIER0_HOLD`（默认 32）、`NINFER_MTP_TIER0_LOG`。

### 3.3 图路径说明

启用 tier0 时 merged Round 捕获被禁用（verify 与 draft 被烘焙在同一图内会烘焙单一 proposal head）。但是当前 `decode_mtp_batch` 只有 `mtp_round_graph_enabled()` 为真才会选择捕获图；该谓词在 tier0 下为 false，所以 **tier0 在运行期实际执行 eager VerifyAccept + eager Draft**。`graphs.cpp` 仍按既有 split 逻辑捕获/预热 `speculative_round_graphs` 里的 VerifyAccept profile，但 MTP decode 不安装它们（此行为与 `NINFER_MTP_GRAPH_ROUND=0` 的既有路径一致）。P1 的收益只来自草稿头行数减少，且会失去 merged Round 图带来的 decode 加速，因此默认关闭；后续若要取得端到端增益，需要把 VerifyAccept 捕获路径真正接回 split 发射，或在块内只捕获 verify。

### 3.4 验证结果

所有正确性对照固定 `NINFER_WDDM_GOVERNOR=0`（禁用 WDDM 降池/降 QSA slots），贪心 `--greedy`，T1 带 `--extra-env NINFER_LOOP_PASSES=2`：

| 对照 | 设置 | 结果 |
|---|---|---|
| 短英文 | T1, no-graph, draft=4, tier0 rows=12800 vs 全头 | 均 HTTP200，输出均 235 字符且逐字一致（accepted 95/128 vs 96/124） |
| 中文，无 presence penalty | T1, no-graph | 输出 101 字符逐字一致（accepted 59/141） |
| 中文，presence=1.5 | T1, no-graph | 输出 101 字符逐字一致（accepted 38/94） |
| 短英文，presence=1.5 | T1, no-graph | 输出 235 字符逐字一致（accepted 95/128） |
| T2, graph 开启 | T2, draft=4, tier0 rows=12800 vs 全头 split | 均 HTTP200，输出均 132 字符逐字一致（accepted 46/67）；因上方图路径说明，二者运行期均为 eager |
| 计数 prompt | T1, no-graph, rows=65536 vs 全头 | 均 HTTP200，输出均 242 字符一致；tier0 9.53s / 全头 8.987s，且 hold 已触发；说明大前缀可行，但本 prompt 含 >=65536 的合法 token，触发 hold 后回全头 |

验证过程中曾出现 `tier0` 235 字符 vs 全头 293 字符的差异；定位原因是默认 WDDM governor 在本机启动时动态收缩显存池（pool 14322→12792 MiB、QSA slots 8192→4096）改变路由/接受，非 tier0 的贪心偏差（`p1_tier0_eager2` 日志确认了缩容；禁用 governor 后所有同条件对照逐字一致）。另外曾误以为通过 PowerShell `$env:NINFER_MTP_TIER0_VOCAB=1` 对 harness 生效，实际 loop_e2e 子进程环境不继承，须用 `--extra-env` 重测；本文件所有 tier0 结论来自修正后的 `p1_tier0real_*` / `p1_tier0_*` 正确传参运行。

### 3.5 限制与建议

- 默认 opt-in，默认 12800 覆盖有限：长输出/计数/中文等常触发 hold（一旦任意 licensed token 行号 >= rows 就整批回全头 32 轮）；65k 前缀虽能扩大覆盖，仍会因个别高行 token 触发 hold，且显存占用与行数成正比（12800 行日志显示头缓存约 105 MiB）。
- 没有独立 `draft_vocab` 子词表：无法像 Strata 用较小中间词表覆盖绝大多数 token 行；只有身份前缀与全头两级。若未来获得模型的 draft 词表或者支持稳定的前缀概率校准，可再做真正的三态/两级词表。
- 因 merged Round 图被禁用且当前 split 捕获未被使用，tier0 的端到端优势会被图损失抵消；本次定位为 opt-in 正确性/机制验证，不作为默认性能开关。
- hold 统计在 batch 内任一 lane 触发即整批回全头；尚未做更细粒度的 per-lane 头选择（单张输出头会被某 lane hold 强制全批完整计算）。

## 4. P2/P3：证据化评估结论（不移植）

| Strata v0.2.45 项 | NInfer 现状证据 | 结论 |
|---|---|---|
| `GDN_TC`（Ada/Ampere 默认，f16x3 分解 tensor-core scan） | `src/ops/linear_attention/gated_delta_net/gated_delta_net.cpp` 在宽度达到 `chunked::kMinTokens` 时走 chunked prepare+recurrence；`chunked/recurrence.cu` 已在状态扫描中使用 `mma_bf16`（315/334/434 等行）和 `mma_tf32_bits`（139/169/309/312/342 等行）做 tensor-core 矩阵乘；现有数值路径已通过本仓库门禁测试 | 已有等价的 TC chunked 路线，Strata 的 f16x3 是另一套数值分解，不是空白优化；直接替换会引入新的精度/性能验证面，本次不移植 |
| `GDN_CONVL2`（融合卷积+SiLU+L2） | `src/models/common/text_arch/execution/gdn.cpp` 使用 `gdn_input_proj_conv_snapshot` / `gdn_input_proj_conv_record`（预填充/记录路径的投影+卷积融合）；`src/ops/wrapper/causal_conv1d_silu.cpp` 与 `text.cpp:3826,3862` 的 `causal_conv1d_silu_split` 提供融合 conv+SiLU；GDN chunked 的 `normalize_qk` 在 GDN 路径内部处理 QK 归一化 | 融合路径已存在且覆盖 prefill snapshot/decode；Strata 的独立 conv+L2 融合针对其拆分结构，NInfer 无对应未融合热点证据，本次不移植 |
| QSA prompt bank-conflict 内核调优 | NInfer QSA 使用自有 QSA stream/设备状态实现，并不是 Strata 的 QSA GEMM 内核；未发现可直接照搬的同构 kernel | 不适用，若 NInfer QSA prompt 有独立 profile 热点应单独立项，不在本次移植范围 |
| prefill AUTO / no-borrow 专家缓存 | NInfer 静态 host-leg/专家驻留与 Strata 的统一缓存借用策略架构不同；此前调研已明确无可直接移植的公共接口 | 不适用，不移植 |

## 5. 构建与证据位置

- 构建目录：`build-win`（Ninja，Release）；目标：`ninfer`、`ninfer-serve`、`ninfer-perplexity`，产物在 `build-win/apps/`。
- 本轮代码改动：15 个已跟踪文件（见 `git show --stat` 对应提交）；P0/P1 均默认关闭，未改变既有默认运行路径。
- 临时测试脚本与结果（不入库）：`.temp/flashnext-fix/loop_e2e.py`、`.temp/flashnext-fix/p0_*.result.json`、`p1_*.result.json` 及各自 `*.engine.log`；正式门禁用仓库既有回归脚本与模型基线。
- 最终构建与回归记录见提交说明；文档提交后默认运行配置不变。
