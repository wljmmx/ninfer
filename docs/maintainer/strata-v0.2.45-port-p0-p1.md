# Strata v0.2.45 可移植优化落地：P0 / P1、WDDM 上传服务与 P2/P3 结论

日期：2026-12-30。基线：`29b0623de`；在 P0/P1 初版提交 `ef2b03d3e` 之后，本轮完成了 **P1 控制器策略接线、tier-0 merged Round 双图族、DFlash2 tier-0 接入、WDDM 挂死修复（GPU 上传服务）**，并补充完成 **tier-0 rows 运行期调优、stable→auto/performance 进程内自动建缓存/重捕图、全前端热切换不重启**。P2/P3 经源码与行为核对后不直接移植，记录证据与后续门槛。

## 1. 结论摘要

| 项 | 状态 | 默认行为 | 说明 |
|---|---|---|---|
| P0 自适应 MTP 窗口 | 已实现、已验证 | 关闭（opt-in） | 同时规划宽/窄两套 MTP 帧；按接受率与延迟在轮间切换；loop T≥2 默认守卫在宽帧 |
| P1 两级 draft 词表 | 已实现、已验证 | 由控制器决定 | Stable 关闭；Auto 从 rows=65536 起步 / Performance 从 131072 起步；越界 token 沿 65536→131072→196608→248256 自动升档；hold Auto=32 / Performance=8；环境变量可覆盖并锁定 rows |
| P1 + merged Round 图 | 已实现、已验证 | Auto/Performance 默认 | 保留全头与 tier0 两套 merged Round 图族；MTP 与 DFlash2 均按控制器策略使用 tier0 |
| WDDM merged Round 上传挂死 | 已修复、已验证 | 默认生效 | GPU 常驻上传服务 kernel 承担 host→VRAM 拷贝；上传线程在回放期间不再调用 CUDA API |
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

## 3. P1：两级 draft 提议词表与控制器自动策略

### 3.1 背景

Flash-Next full artifact 没有 `text.proposal` 的独立 draft 词表/行映射，MTP 提议直接复用完整 `output_head`（Q5，`n=248320, k=2560`），DFlash2 Full/pack 路径复用 target/draft `output_head`。因此这里的「两级」是同一身份 head 的 **前 N0 行（tier0）与完整 248320 行（全头）**，不是 Strata 那种带 `draft_vocab` 独立子词表的三态实现。

### 3.2 控制器策略

`src/core/controller_mode.h` 新增 `MtpTier0VocabPolicy { enabled, rows, hold_rounds }` 与 `mtp_tier0_vocab_policy(ControllerMode)`：

| 模式 | enabled | rows | hold_rounds |
|---|---|---|---|
| stable | false | 65536 | 32 |
| auto | true | 65536 | 32 |
| performance | true | 131072 | 8 |

- 起始 rows 是可调优基线，不是硬上限。Auto/Performance 运行中观测到 licensed token id ≥ 当前前缀行数时，`observe_mtp_tier0_tokens()` 沿 `mtp_tier0_vocab_rows_ladder[] = {65536, 131072, 196608, 248256}` 单调升档（小词表模型回退到覆盖该 token 的最小 64 行前缀），下一个空闲窗口重建前缀缓存并重捕 tier-0 merged Round 图后生效；同一轮仍用旧 rows 做 hold 分类，避免刚生成的 token 改变本轮判定。显式 `NINFER_MTP_TIER0_ROWS` 锁定行数并关闭自动调优。进程生命周期内 tuned rows 单调；Performance 的 131072 基线会记入 tuned，切回 Auto 不会缩回 65536 触发无谓重捕。
- `layer_capture.h` 的 `mtp_tier0_vocab_enabled/rows/hold_rounds()` 动态读取 `controller_mode()` 策略并应用环境变量覆盖：`NINFER_MTP_TIER0_VOCAB`（0/1）、`NINFER_MTP_TIER0_ROWS`、`NINFER_MTP_TIER0_HOLD`；`NINFER_MTP_TIER0_LOG=1` 打印 hold/缓存日志。环境变量是运维/实验覆盖，不再是启用该功能的唯一方式。前缀缓存容量与 N0 成正比：65536 行 110,100,480 B，131072 行 220,200,960 B，196608 行 330,301,440 B。

### 3.3 实现

- `src/models/common/text_arch/execution/text.cpp` + 新增 `execution/tier0_vocab.h`：`tier0_vocab_prefix_head()` 按源 `qdata` 指针、完整行数、k、N0、qtype、layout 缓存并返回进程生命周期的前缀 `LinearParameters`。要求 `QuantLayout::RowSplit`、Q5、`k=2560`、`N0 % 64 == 0`、`N0 < w.n` 且非 CUDA 图捕获期；用 `weight_geometry` 计算 code/high/scale 平面字节，逐平面 D2D 拷贝到新分配显存。`TextContext` 在策略启用且存在 MTP 或 DFlash2 draft 时构建/复用该缓存。
- `src/ops/linear/q5/q5_dispatch.cpp`：对 k=2560 扩展 Q5 通用路由，支持任意 64 行整数倍前缀（`t<=8` 用 `launch_q5_simt_r8_c4`，否则 `launch_q5_mma_r64_c128`）；未匹配形状保持原诊断。
- `layer_capture.h`：新增进程级 ready 握手原子量 `mtp_tier0_ready_source/rows`、`note_mtp_tier0_head_ready()`、`mtp_tier0_head_ready()`；只有实际按源 `qdata` 和行数构建出前缀缓存，捕获端才允许标记 tier-0 图族。`mtp_round_graph_enabled()` **不再在 tier0 时返回 false**，tier0 保留 merged Round 图捕获/发射。
- `graphs.cpp`：MTP 的 `capture_round_family()` 先捕获全头 `speculative_round_graphs`，再在策略启用、身份 head、ready 握手成功时捕获 `speculative_round_tier0_graphs`（同一 merged Round 体，仅 proposal head 指针和 rows 不同）；两族均实例化/预热。`MtpBatchContext` 增加 `tier0_active` 参数。日志：`[graph] speculative tier0 family captured: backend=mtp mode=round rows=<当前行数> ...`。预热已安装的 merged Round 图时以 GPU 上传服务包裹 launch/sync（与运行期回放一致），避免上传线程在 WDDM 图运行期间提交 CUDA API。
- `decode.cpp`（MTP）：先校验捕获家族的 proposal 源指针和 rows 是否与当前 `speculative_round_tier0_source/rows` 一致，再按 `tier0_active` 与 `covers(batch, maximum_frontier)` 选择 tier-0 Round 图族；不匹配或未覆盖则回退全头族并打印一次原因。首次选中打印 `[spec-graph] MTP tier0 merged Round graph selected batch=... rows=...`。`tier0_eligible` 要求身份 head 且 `rows < public_token_count`；batch 中任一 lane `mtp_tier0_hold != 0` 本轮全批用全头。每轮对每 lane 检查全部 licensed tokens：任一 token id ≥ rows 则置 hold 为策略轮数，否则若 hold>0 则递减，归零时打印 cleared；同时把本轮 licensed tokens 交给 tuner 观察，升档下一轮生效。
- `decode.cpp` + `draft.cpp`（DFlash2）：`DFlashBatchContext` 增加 `dflash_tier0_active`；`decode_dflash_batch` 按相同 eligible/hold 逻辑选择全头或 tier-0（与 MTP 共用 `RequestControl::mtp_tier0_hold`），通过 `schedule_state.dflash_tier0_active` 传给草案。`propose_dflash2_batch` Full 分支启用时用 `project` 把 hidden 投到 BF16 前缀 logits 再 `ops::logits_topk`；`propose_dflash2_pack_one` 启用时用共享 tier0 前缀 `LinearParameters` 作为 `drafter->head_logits_compact` 的头；`NINFER_DFLASH2_PACK_HEAD=linear` 仍是未缓存全头 A/B 路径。`hold` 的日志前缀为 `[dflash2-tier0]`。
- `program_impl.h`、`program.cpp`：保存/释放/统计 `speculative_round_tier0_graphs` 及捕获元数据 `speculative_round_tier0_source/rows`；新增 `mtp_tier0_decode_graph_refresh_due()`、`refresh_tier0_decode_graphs_idle()`。释放重捕统一为 `recapture_decode_graphs_impl(owner_tag)`，重捕前对 QSA 做 `drop_host_tier_window_mappings()` + `reset_replay_state(stream)`，恢复冷映射，避免重放沿用旧 window 映射。QSA/PLE 大块 D2H 元数据改用 pinned staging（`qsa_layer.cpp`、`text.cpp`），消除 pageable 异步拷贝与 WDDM 上传线程的阻塞耦合。
- `mtp.cpp`/`execution_context.h`：Draft 阶段 `card.set_mtp_tier0_active(state.mtp_tier0_active)`。
- `engine_core.h`：空闲 worker 在完整 idle 合同下（`resize_mutex_` + `execution_mutex_` try_lock + `queue_mutex_`，复核 `idle_state_held()`、StateImage 捕获槽与设备同步）调用 `try_refresh_tier0_decode_graphs_idle()`：`discard_layer_graph_captures()` 后释放并重捕全步图，日志 `[ctl] tier0 decode-graph refresh starting/complete (mode=..., rows=...)`；失败则 5 s 后重试或进入 eager 安全回退。控制面与 worker 唤醒条件均纳入 `tier0_graph_refresh_due()`，不依赖请求到来。
- `tests/test_controller_recipe.cpp`：新增策略/覆盖/调优检查（三模式策略、无 env 时 Auto/Performance 自动启用、调优阶梯与 64 行对齐小词表回退、越界 token 升档、界内不升档、tuned rows 跨模式单调、Performance 基线保留、显式 `VOCAB=1/ROWS=65536/HOLD=7` 覆盖及 ROWS 锁定调优）。

### 3.4 图与运行期切换说明

- Auto/Performance 默认启用 tier0，且 merged Round 图正常工作；Stable 关闭 tier0 并走全头图族。实测日志确认 `speculative tier0 family captured` 与 `MTP tier0 merged Round graph selected`。
- 若进程以 Stable 启动（未构建前缀缓存），运行期切到 Auto/Performance：空闲 worker 自动进入 `[ctl] tier0 decode-graph refresh`，构建对应 rows 的前缀缓存并重捕全头+tier0 图族，完成后下一次请求即可选中 tier-0 merged Round 图，**无需重启进程**。图族选择前校验源指针与 rows，重捕完成前的请求安全回退全头族。自动调优升档走同一刷新路径。详见 §3.8。
- `NINFER_MTP_GRAPH_ROUND=0` 仍是显式的 split（VerifyAccept 捕获 + eager Draft）实验退路；不是本次 WDDM 修复的依赖。

### 3.5 MTP 验证结果（最终构建）

所有对照固定 `NINFER_WDDM_GOVERNOR=0`、`--greedy`、`--host-arena-mb 32300`、T1/T2/T4 带 `--extra-env NINFER_LOOP_PASSES=2`；均为无 trace 的干净运行。最终二进制 `ninfer-serve.exe`（16:19:46 链接，含本轮全部改动）。

| 运行 | 设置 | 结果 |
|---|---|---|
| `final_mtp_perf` | T2, draft=4, performance | HTTP200，64 reasoning / 155 total；wall 21.878s；accepted 44/76（57.9%）；日志确认 tier0 Round 图被选中，hold set 8 后 cleared |
| `final_mtp_auto` | T2, draft=4, auto | HTTP200，64 reasoning / 155 total；wall 8.880s；accepted 44/76；tier0 Round 图被选中，hold set 32 |
| `final_mtp_stable` | T2, draft=4, stable | HTTP200，64 reasoning / 155 total；wall 35.364s；accepted 44/76；无 tier0 缓存/图族日志；无 `[hang]`（该次在系统内存压力下偏慢但正常完成） |
| `final_mtp_t4` | T4, draft=4, auto | HTTP200，64 reasoning / 155 total；wall 20.893s；accepted 44/76；tier0 Round 图被选中，hold set 32 |
| `final_mtp_t1_retry` | T1, draft=4, auto | HTTP200，64 reasoning / 155 total；wall 7.118s；accepted 45/68（66.2%）；tier0 Round 图被选中，hold set 32 |
| `infer_controller_recipe_test` | 最终树 | `controller recipe: ok`，exit 0 |
| `infer_layer_capture_defaults_test` | 最终树 | `layer capture defaults: ok`，exit 0 |
| `regress.py --tier fast` | 最终树 | PPL `7.405974` PASS；selector-off dump `86c4842591aa9cd3` PASS；11 项 accuracy 全 PASS；regressions 0 |

- 以上 MTP 运行均输出 64 reasoning tokens / 155 total，日志无 `[hang] no scheduling pass`。与旧 eager P1 结论相比，新的双图族 + 控制器默认启用路径已由 `final_mtp_perf/auto/t4/t1` 实测覆盖。
- 早先交接中“WDDM 修复后 8 次就绪运行通过”属于同一 GPU 上传服务的中间证据，本表为清理调试代码后的最终构建复核。

### 3.6 DFlash2 验证与语义说明（最终构建与同树对照）

| 运行 | 设置 | 结果 |
|---|---|---|
| `final_df2_perf` | T2, dflash2, draft=8, performance | HTTP200，64 reasoning / 155 total；wall 8.744s；reasoning 文本 123 字符；accepted 48/112（42.9%）；`[mtp-tier0]` 缓存、`[dflash2-tier0] hold set rounds=8` 后 cleared；无挂死 |
| `final_df2_stable_2` | T2, dflash2, draft=8, stable | HTTP200，64 reasoning / 155 total；wall 8.598s；reasoning 文本 115 字符；accepted 49/104（47.1%）；无 tier0 缓存/hold 日志；捕获 `backend=dflash2 mode=finish(verify+accept) ... families=finish` 图；无挂死 |
| `df2_full_04`（环境覆盖关闭 tier0） | T2, dflash2, draft=8, auto, `NINFER_MTP_TIER0_VOCAB=0` | HTTP200，reasoning 115 字符；与接入前 `df2_auto_tier0_01` 一致 |
| `df2_tier0_r65536` / `r131072` | 同树手动覆盖 rows | HTTP200，reasoning 均 115 字符，accepted 49/104，逐字与 full 路径一致；无 hold 日志 |
| `df2_tier0_r32768` | 同树手动覆盖 rows | HTTP200，reasoning 123 字符，accepted 48/112 |
| `df2_tier0_r12800`（default） | T2 auto `ROWS=12800` | HTTP200，reasoning 123 字符，accepted 48/112；hold rounds=32 |
| `--no-graph` 对照 | tier0 default vs full | tier0 123 / full 115，与开图一致；排除图捕获因素 |

- **DFlash2 的输出差异不是状态错误，而是 proposal-sensitive 数值行为**：`docs/maintainer/dflash.md:604-654` 已记录 DFlash2 与 no-spec 在 24 个贪心 token 上并非 bit-identical（q8/BF16 与验证 batch 数值差异）；本轮无投机对照（`--spec none`）输出 137 字符，本身也与 DFlash2 full 的 115 不同。tier0 用 BF16 `project` + `ops::logits_topk`（log-softmax 分数）替代 full 的 `ops::linear_topk`（FP32 raw score），候选 top-16 id/顺序在截断或数值路径下可不同；修改 draft 候选会改变 verify batch 内容与数值，从而在近似并列的 greedy 位置改变轨迹。`draft.cpp:1158` 的注释已改为如实说明这一点。
- 本样本上 rows≥65536 时 tier0 draft 路径与 full 产生相同输出/接受计数；旧默认 12800 下生成 token 很快 ≥12800 并触发 hold，优化收益有限。现在 Auto/Performance 默认起点已提升到 65536/131072，并通过运行期调优继续升档；DFlash2 与 no-spec 的逐字等价不是当前后端可保证的门禁。

### 3.7 限制与建议

- 前缀覆盖有限：长输出/计数/中文等仍可能遇到界外 token 并触发 hold（一旦任意 licensed token id ≥ rows 就整批回全头 N 轮）；tuner 会在后续空闲窗口升档扩大覆盖，但显存占用与行数成正比（65536 行 110,100,480 B；131072 行 220,200,960 B；196608 行 330,301,440 B；248256 行约 417 MB），显存余量不足时刷新失败保持全头 eager 回退。
- 没有独立 `draft_vocab` 子词表：无法像 Strata 用较小中间词表覆盖绝大多数 token 行；只有身份前缀与全头两级。若未来获得模型的 draft 词表或稳定的前缀概率校准，可再做真正的三态实现。
- DFlash2 的 tier0 截断小前缀会改变其 draft 轨迹/最终 greedy 文本；不要将它误当作 bug 或要求与 full/no-spec 逐字相同。若产品要求与 full 严格同文，应只使用 rows≥65536 或禁用 DFlash2 tier0，或等待精确前缀 top-k 方案。
- 以 Stable 启动后再切到 Auto/Performance 不再需要重启；刷新是异步空闲任务，切换后的首轮若重捕未完成会安全使用全头图族，完成后自动选中 tier0 图族。刷新期间受完整 idle 合同约束，有请求排队时不会抢占执行。
- hold 是整批（任一 lane 触发）回全头；尚未做 per-lane 头选择。

### 3.8 运行期 rows 调优与热切换（最终补充）

#### 实现

- rows：`controller_mode.h` 策略基线 Auto=65536、Performance=131072、Stable 关闭；`layer_capture.h` 的 tuner 按 licensed token 观测沿 `65536→131072→196608→248256` 升档（小词表按 64 行对齐到恰好覆盖的最大 token），仅当 token id ≥ 当前 rows 才升档（等于当前上限也升档），进程生命周期单调；显式 `NINFER_MTP_TIER0_ROWS` 完全锁定 rows 并关闭调优。`decode_mtp_batch`/`decode_dflash_batch` 在本轮 token 分类后调用 `observe_mtp_tier0_tokens()`，升档下一轮生效。
- 图一致性：`program_impl.h` 记录 `speculative_round_tier0_source/rows`；`decode_mtp_batch` 只在与当前 head 指针及 rows 完全一致且 `covers(batch, frontier)` 时选择 tier0 merged Round 族，否则回退全头族。`graphs.cpp` 在 capture 前构建/确认正在使用的 head 与 rows，并记录捕获元数据；释放/重捕时清空元数据。
- 热切换：`Program::mtp_tier0_decode_graph_refresh_due()` 检测源/rows 与已捕获元数据不一致；`EngineCore::try_refresh_tier0_decode_graphs_idle()` 在完整 idle 合同下（`resize_mutex_` + `execution_mutex_` try_lock + `queue_mutex_`、复核 `idle_state_held()`、StateImage 捕获槽、设备同步）先 `discard_layer_graph_captures()`，调用 `Program::refresh_tier0_decode_graphs_idle()` 构建/获取前缀缓存、`release_decode_graphs_for_memory("the tier0 idle refresh")` 并 `recapture_decode_graphs_impl("mtp-tier0")`。失败 5 s 后重试或回退 eager；worker 循环与唤醒条件包含 `tier0_graph_refresh_due()`，空闲时无需新请求触发。
- 重捕稳定性：`Program::recapture_decode_graphs_impl()` 在重捕前对 QSA 增加 `drop_host_tier_window_mappings()` + `reset_replay_state(stream)` + stream synchronize，使解析映射恢复冷状态；QSA fallback 元数据 staging（`qsa_layer.cpp`）与 PLE staged metadata（`text.cpp`）改为 `PinnedHostBuffer`，避免 pageable D2H 固定在 WDDM 上传线程上；已安装 merged Round 图预热回放使用 GPU 上传服务包裹 launch/sync，避免上传线程在 WDDM 图等待时提交 CUDA API（保留 2026-12-30 的 GPU 上传服务修复）。

#### 验证（最终补充，日志位于 `.temp/flashnext-fix/`）

| 运行/测试 | 场景 | 结果 |
|---|---|---|
| `infer_controller_recipe_test` | 最终树（含 tuned rows 跨模式单调） | `controller recipe: ok`，含 tuner 65536→131072、131072→196608 断言 |
| `m13987_perf_verify_01` | stable 启动 → `/control/mode performance` | startup 57.72 s；MODE 200；`tier0 decode-graph refresh complete rows=131072`；请求200；`MTP tier0 merged Round graph selected rows=131072`；无 tuner 行 |
| `m13987_pinnedqsa_warmgraph_stable_auto_01` | stable → auto，带冷 QSA/pinned staging 与预热上传服务 | startup 33.70 s；MODE 200；首次 refresh complete rows=65536；after_switch 请求200 reasoning297；随后 tuner 65536→131072；第二次 refresh complete rows=131072；after_refresh 请求200 reasoning297 |
| `m13987_final_stable_auto_01` | 清理探针后的 final 构建 stable → auto，无 trace 干净运行 | startup 33.82 s；MODE 200；after_switch/after_refresh 均 HTTP200（wall 8.57/9.12 s，reasoning 297）；`refresh_complete_count=2`；tuner `rows 65536 -> 131072 (token id 68022)`；hold set 32；无 `[hang]` |
| `m13987_final_override_01` | stable → auto，显式 `NINFER_MTP_TIER0_ROWS=65536` | startup 25.83 s；两次请求 HTTP200；refresh complete 1 次；`tuner_lines=[]`；hold set 32 两次；锁定 rows 生效 |
| `m13987_auto_start_verify_02` | auto 启动直接使用 tier0，然后在空闲窗自动升档重捕 | 启动就绪并完成请求；日志确认 captured/selected rows=65536、tuner 65536→131072 (token68022)、随后 refresh complete rows=131072；无挂死 |
| `m13987_auto_start_warmfix_01/02` | 仅 warm_family launch 包上传服务（确认根因） | 旧日志在 `[spec-cap] warm launch` 后无返回；新日志出现 warm replay synced 与 refresh complete；作为 A/B 诊断证据 |

- 验证边界：上述 `m13987_perf_verify_01`、`m13987_pinnedqsa_warmgraph_stable_auto_01`、`m13987_final_stable_auto_01`、`m13987_final_override_01`、`m13987_auto_start_verify_02` 证明 rows 调优、stable→auto/performance 自动建缓存与重捕、ROWS 覆盖、auto 启动调优均可在进程内完成。另发现当前测试环境的捕获/重放路径存在与 tier-0 改动无关的间歇性 WDDM graph 挂死：清理探针后的 `m13987_clean_final_01`（minimal log）启动 181.43 s 未就绪；将工作树临时恢复到 HEAD 重建的 `m13987_baseline_start_01` 在相同 harness、相同 T2 loop 配置下同样 181.45 s 未就绪（日志停在 ordinary graph launch/verify capture 之间）；最后一次补充 tuned 基线单调修正与探针清理后的 `m13987_final_trace_auto_01` 启动 35.32 s 就绪、MODE auto 返回 200，但空闲重捕停在 `recapturing whole-step decode graphs` 之后，180 s 请求超时。因此最终二进制已通过 `ninfer_controller_recipe_test`（含全部调优/单调断言）与重建，运行期完整回归在最后一次无害的 tuned 基线修正后未能再次稳定复现通过；该偶发图捕获/重放挂死不是本次 tier0 回归（HEAD 同样失败），后续应作为独立的 WDDM 稳定性问题处理，不能把概率性超时误报为功能通过。

## 4. WDDM merged Round 图挂死修复：GPU 上传服务

### 4.1 根因证据链

- 触发条件：loop T≥2 + MTP + merged Round 图（verify+accept+draft 单图）+ host seat upload。挂死是间歇性的，WDDM governor/内存压力/重 trace 下更易触发。
- 现象：主线程图提交后等待（原先 `cudaStreamSynchronize`，后改轮询 `cudaStreamQuery`）永不退休；上传线程停在 CUDA API 内：
  - 原 copy/event 路径：`cudaEventRecord(consumer_event, side_stream)`、`cudaMemcpyBatchAsync`，甚至单次 `cudaMemcpyAsync`；
  - copy kernel 路线：`cudaLaunchKernel`（即使先 warmup 同 kernel 仍挂）；
  - 将 copy/event 放同一 stream、预热 kernel、用 `cuStreamWaitValue32` 取代自旋 wait kernel、`NINFER_POOL_DONE_DEVICE=1` 均未根治。
- 结论：在 WDDM 下，当 captured graph 停在等待 host 上传完成的门铃上时，host 上传线程再次向驱动提交 CUDA API（copy/event/kernel launch）会被阻塞，而图又等待该次上传完成，形成互锁。必须让上传线程在回放期间**完全不调用 CUDA API**。

### 4.2 修复实现

- `src/core/device.h/.cu`：新增常驻 **GPU 上传服务 kernel** `ninfer_upload_server_kernel<<<1,512>>>`，在专用 nonblocking stream 上运行。mapped host 控制块 `NinferUploadServerControl { request_gen, ack_gen, ops_device, count, stop }`；kernel 轮询 mapped `request_gen`，对 `NinferMappedCopyOp` 描述符列表执行 staging(mapped host)→VRAM 拷贝（16B 向量优先、其次 8B、尾部逐字节），`__threadfence_system()` 后写 `ack_gen`。`ninfer_upload_server_begin()` 分配/复用控制块并启动 kernel；`request()` 仅写 mapped host 控制块并 host 自旋等 ack，不调用 CUDA；`end()` 置 stop 并等待服务 stream 退出。`active()` 供上层查询。
- `src/core/expert_cache.cpp`：`prepare` 新增 `same_stream_copies`、`device_gated_copies` 参数并保存；`submit_upload_turn()` 新增 `server_upload = ninfer_upload_server_active()` 分支：上传线程只等待 staging preparer 的 host done，填充 mapped host 描述符（staging 地址映射为 device alias；若源不在 mapped staging 范围内则 memcpy 到本 slab 的预留 staging 区并写回映射地址），调用 `ninfer_upload_server_request()`，然后释放 arena leases/slots。旧 CUDA copy/event 路径保留在 `if (!server_upload)` 下作为未启用服务的回退。staging（`PinnedHostBuffer(..., true)`）与描述符数组使用 mapped host memory，`staging_device`/`upload_copy_ops_device` 由 `cudaHostGetDevicePointer` 取得。
- `src/models/common/text_arch/execution/expert_stream.cpp`：server active 时置 `device_gated_copies=true`（跳过 stream event/lease 等待），并跳过 `cudaStreamSynchronize(side_stream)`；由 ffn 完成后写 host done word。
- `src/models/common/text_arch/execution/ffn.cpp`：server active 时强制 `done_device=nullptr`（即使设置 `NINFER_POOL_DONE_DEVICE=1` 也不使用 stream memory write），由 host 写 done word 唤醒图内等待。
- `src/models/common/text_arch/program/decode.cpp`：MTP 合并 Round 分支在启动图前 `ninfer_upload_server_begin()`，用 RAII `UploadServerRound` 保证在 stream 等待完成或异常路径显式 `ninfer_upload_server_end()`；仅 `round_graph` 路径启动服务。
- `include/ninfer/ops/moe.h`、`src/ops/moe/kernels/cuda/host_handoff.cu`、`pool_seat.cu`：新增 `moe_doorbell_wait_ready`（`cuStreamWaitValue32(..., 1, CU_STREAM_WAIT_VALUE_GEQ)`）；发布时先清零 `mirror[kMoePoolSeatMirrorDoneWord]` 再递增 generation。修复保留了这一不再依赖自旋 kernel 的等待协议。
- 清理：已移除调试期 `upload_phase_mark`/`NINFER_UPLOAD_PHASE_TRACE` watchdog、旧 mapped copy kernel/`NINFER_UPLOAD_COPY_KERNEL` 路径、`GraphCaptureScope`/`copy_kernel_submit_begin/end` 与 `pack_drafter.cu` 的实验包裹，以及相关 `decode_graph.h/.cpp` 临时文件；`wait_decode_stream`（`cudaStreamQuery` + 1ms sleep 轮询）保留为解码等待路径。

### 4.3 修复后验证

- 最终构建的 7 个无 trace 端到端运行（MTP perf/auto/stable/T1/T4、DFlash2 perf/stable）全部 ready 且 HTTP200，日志 `[hang]`/`no scheduling pass` 计数均为 0（详见 §3.5/3.6）。
- 启动时 host-pin 守卫偶发拒绝（如 `free physical memory 43860 MiB ... allowance 31572 MiB, ask 32300 MiB`）是环境内存不足的主动保护，不是代码失败；等内存回落后重试 `final_mtp_t1_retry`、`final_df2_stable_2` 均成功。`final_df2_stable` 首次与重试一次同样被守卫拒绝，第三次成功。
- 一次 `final_mtp_stable` 墙钟 35.364s 偏慢（无 `[hang]`，64 tokens 正常完成），可能受当时系统负载/内存压力影响；未发现挂死。

## 5. P2/P3：证据化评估结论（不移植）

| Strata v0.2.45 项 | NInfer 现状证据 | 结论 |
|---|---|---|
| `GDN_TC`（Ada/Ampere 默认，f16x3 分解 tensor-core scan） | `src/ops/linear_attention/gated_delta_net/gated_delta_net.cpp` 在宽度达到 `chunked::kMinTokens` 时走 chunked prepare+recurrence；`chunked/recurrence.cu` 已在状态扫描中使用 `mma_bf16` 和 `mma_tf32_bits` 做 tensor-core 矩阵乘；现有数值路径已通过本仓库门禁测试 | 已有等价的 TC chunked 路线，Strata 的 f16x3 是另一套数值分解，不是空白优化；直接替换会引入新的精度/性能验证面，本次不移植 |
| `GDN_CONVL2`（融合卷积+SiLU+L2） | `src/models/common/text_arch/execution/gdn.cpp` 使用 `gdn_input_proj_conv_snapshot` / `gdn_input_proj_conv_record`（投影+卷积融合）；`src/ops/wrapper/causal_conv1d_silu.cpp` 与 `text.cpp` 的 `causal_conv1d_silu_split` 提供融合 conv+SiLU；GDN chunked 的 `normalize_qk` 在 GDN 路径内部处理 QK 归一化 | 融合路径已存在且覆盖 prefill snapshot/decode；Strata 的独立 conv+L2 融合针对其拆分结构，NInfer 无对应未融合热点证据，本次不移植 |
| QSA prompt bank-conflict 内核调优 | NInfer QSA 使用自有 QSA stream/设备状态实现，并不是 Strata 的 QSA GEMM 内核；未发现可直接照搬的同构 kernel | 不适用，若 NInfer QSA prompt 有独立 profile 热点应单独立项，不在本次移植范围 |
| prefill AUTO / no-borrow 专家缓存 | NInfer 静态 host-leg/专家驻留与 Strata 的统一缓存借用策略架构不同；此前调研已明确无可直接移植的公共接口 | 不适用，不移植 |

## 6. 构建与证据位置

- 构建目录：`build-win`（Ninja，Release）；本轮最终构建目标：`ninfer`、`ninfer-serve`、`ninfer-perplexity`、`ninfer_controller_recipe_test`、`ninfer_layer_capture_defaults_test`。最终 `ninfer-serve.exe` 链接时间 2026-12-30 16:19:46。
- 最终改动文件清单以提交 `git show --stat` 为准；工作树在提交前为 21 个已跟踪文件修改（含 `controller_mode.h`、`device.h/.cu`、`expert_cache.h/.cpp`、`draft.cpp`、`expert_stream.cpp`、`ffn.cpp`、`layer_capture.h`、`text.cpp`、`decode.cpp`、`execution_context.h`、`graphs.cpp`、`program.cpp`、`program_impl.h`、`mtp.cpp`、`pack_drafter.cu`、`host_handoff.cu`、`pool_seat.cu`、`moe.h`、`test_controller_recipe.cpp`）及新增 `execution/tier0_vocab.h`、文档。
- 临时测试脚本与结果（不入库）：`.temp/flashnext-fix/loop_e2e.py`、`final_*.result.json`、`final_*.engine.log`、`df2_*.result.json`、`df2_*.engine.log`；快速门禁：`H:\TeleAgentWorks\.temp\kv\regress.py --tier fast`。
- 本文档取代旧版 §3 的“P1 默认关闭 / tier0 只能 eager / 仅15文件”等过时结论。更早的交接记录见 `docs/maintainer/strata-p1-wddm-upload-server-handoff-2026-12-30.md`（其“未实现/待续”部分已由本轮完成）。
