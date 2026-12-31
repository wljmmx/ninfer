# Strata S4.5 批处理 MTP 自动策略评估与 ninfer C2/C4 方案

状态：只读评估与实施方案（task-10）。本文只新增本文件；未改任何 `src/`、`controller_recipe.h`、`build-win/`、`release/`、`live/` 或既有文档，未运行构建与 GPU。

- ninfer 基线：`HEAD b5ff43ab7`（`feat(strata): port 0.2.47 WDDM/memory and Ada MTP improvements`）。
- Strata 基线：提交 `009bb3212`（S4.5 引入处）及 v0.2.47 `03bfd7fa6`。
- 行号说明：本文 ninfer 行号按 `HEAD b5ff43ab7` 取；当前共享工作树已有 task-6/task-8 等并行任务的未提交修改（`decode.cpp`、`startup.cpp`、`mtp_cost_window.h`、`draft.cpp` 等），行号会漂移，实际修改时请同时按函数名定位。

## 0. 结论（TL;DR）

1. **S4.5 不是一个可单独移植的“批处理 MTP 能力”**。它只是把 Strata 已有的 `--batch-mtp`（每个 batch slot 每轮验证 **1 个** MTP proposal，窗口 2 行/slot）在 solo-GPU、2–4 chats、显存和默认条件满足时自动打开。Strata 的普通 batch slot 默认**不做** MTP draft；ninfer 的 MTP 是启动级 backend：`--spec mtp` 下所有 decode-ready lane 本来就进入同一个批量 MTP round（每 lane 自己的 draft，共享模型权重），不存在 `batch_mtp` 开关，也不存在“batch slot 默认无 draft”的路径。因此 S4.5 的“自动开启”动作在 ninfer 没有同一个开关可拨。
2. **C2/C4 在机制上已经具备获得同类收益的结构，但当前默认不保证复现 Strata 的幅度**。ninfer 的批量 MTP 天然在多个 lane 间摊薄权重读取；`k=1` 时每个 lane 的 verify 窗口正好是 2 行，与 Strata batch-MTP 等价。但 ninfer 的常见 MTP 默认是宽窗口（console UI 默认 k7，`tools/console/console.html:3935`）、Ada 默认 `NINFER_MTP_SPEC_COST=1` 会选低帧而低帧目前**只能 eager**，且 MTP 合并 Round 图只有在 seat capacity 覆盖 `top_k × (k+1) × batch` 时才捕获；C4+k7 通常不覆盖。这些条件会让“开启 MTP”与“拿到收益”不是一回事，现有文档也没有同口径的 C2/C4 MTP vs 无 MTP 现代测量。
3. **建议下一轮**：先做 **0.5–1 人日 P0 实测**（`--spec none` vs `--spec mtp --draft-tokens 1/3/7`，C2/C4，图/自适应开关对照）；若 k1/k3 明显胜出且逐位一致，再实施一个**最小的 opt-in 批处理窗口/低帧图策略**（约 1–4 人日，取决于是否给低帧批量图）以及可选的**启动时自动选择 preset**（1–2 人日，默认关）。**不移植** Strata 的 per-slot drafter / `slot_drafter_fit`，**不把 S4.5 阈值写进 `controller_recipe.h` 默认**，**不动 C8**。若只能先做一处，优先 C2（Strata 记录 +31.5%，且 k7 图覆盖比 C4 更容易）。

## 1. Strata `009bb3212` S4.5 逐条拆解

### 1.1 自动策略本体

文件与函数：`engine/src/program/generate.cpp` 的 `serve` 启动策略段，提交 `009bb3212` 行 `10745-10765`；v0.2.47 `03bfd7fa6` 为 `11009-11029`。

```cpp
// 009bb3212:engine/src/program/generate.cpp:10745-10765（摘录）
// S4.5 (v0.2.45): solo-GPU CUDA per-chat MTP drafts auto-on for 2 chats (>=14 GiB ...)
// and 2..4 chats (>=22 GiB ...); Off at >=8 chats; STRATA_BATCH_MTP=0 disables;
// slot_drafter_fit() below automatically drops per-slot drafters if VRAM is tight.
if (!batch_mtp_off_explicit && !batch_df2_wanted && !strata::qwen_defaults_026() &&
    stages.empty() && !multi_gpu && o.serve && !o.mtp.empty() && o.spec >= 2 &&
    o.batch >= 2 && o.batch <= 4 && !split_same && !(o.draft == "dflash2" && !o.draft_auto)) {
    cudaDeviceProp s45_dp{};
    if (cudaGetDeviceProperties(&s45_dp, 0) == cudaSuccess) {
        const uint64_t vram0 = (uint64_t) s45_dp.totalGlobalMem;
        if (vram0 >= (22ULL << 30) || (vram0 >= (14ULL << 30) && o.batch == 2))
            s45_auto_solo_batch_mtp = true;
    } ...
}
bool batch_mtp = o.batch_mtp || (batch_mtp_env != nullptr && ... != '0') ||
                 batch_df2_wanted || g3_auto_piped_mtp || s45_auto_solo_batch_mtp;
```

| 条件 | 代码含义 / 备注 |
|---|---|
| `!batch_mtp_off_explicit` | 显式 `STRATA_BATCH_MTP=0` 可关闭；unset/非 0 不关闭 |
| `!batch_df2_wanted`、`!(o.draft == "dflash2" && !o.draft_auto)` | 避开 DFlash2 的 slot drafting 与显式 `--draft dflash2` |
| `!strata::qwen_defaults_026()` | 避开 `STRATA_DEFAULTS=026` 旧默认（`defaults_026.hpp:27-30`） |
| `stages.empty() && !multi_gpu && !split_same` | 仅 solo GPU、无 layer split/多卡；`cudaGetDeviceProperties` 也只查 device 0 |
| `o.serve && !o.mtp.empty() && o.spec >= 2` | 仅 serve、已加载 MTP、`--spec >= 2` |
| `o.batch >= 2 && o.batch <= 4` | 仅 2–4 slots。**C5–C7 同样不会自动开启**；“≥8 off”是“≤4”限制的结果，不是单独的 ≥8 分支 |
| `vram0 >= 22 GiB` 或（`vram0 >= 14 GiB && o.batch == 2`） | 用 `totalGlobalMem`（不是 free）；4090 24 GiB 两条路径都满足；A4000 16 GiB 只满足 2 chats |
| 非 HIP、非 Metal | `#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)`；**没有** sm 版本白名单，只要 CUDA 且满足其余条件即可 |

注意：本策略只设置 `batch_mtp` 布尔量；真正的 per-slot drafter 创建、显存 fit、图与窗口选择都在后面的既有 `--batch-mtp` 路径中。S4.5 这一项没有新增单测（`009bb3212` 中 S4.5 只改 `generate.cpp` 这段逻辑；相关单测仍是既有的 `slot_drafter_fit_test`、`batch_groups_test`）。

### 1.2 被自动打开后的 `batch_mtp` 实际做什么

**选项语义**：`--batch-mtp` / `STRATA_BATCH_MTP=1` 是 opt-in，早在 S4.5 之前就存在（`009bb3212:engine/src/program/generate.cpp:1557,4934`；帮助文字 `:1894`）。注释明确写“每个 slot 每窗口再验证一个 MTP proposal”（`:10683-10686`），窗口是 **2 行/slot**（该 slot 的 token + 1 个 proposal；`:10686,18929,25108`）。

**适用门禁**（`009bb3212:generate.cpp:10774-10806`）：需要 `--batch >= 2`、`--mtp`、`--spec >= 2`、`--serve`；layer split 每 stage 各自 GPU；带 pipelined slot groups（`--batch-groups > 1`）时默认管线优先、关闭 batch-MTP（`batch_groups.hpp:5-12,183-196`；`STRATA_BATCH_MTP_SERIAL=1` 或 `--batch-groups 1` 可保留串行方案）。本 S4.5 只覆盖 solo GPU、`stages.empty()`，所以不涉及这些多卡/pipelined 分支。

**per-slot drafter**（`009bb3212:generate.cpp:11928-11977`）：

- 为每个 slot 建一个 `MtpDrafter`，共享 solo drafter 的**权重**，各自拥有私有 K/V state 和 buffers（日志见 `:11960`：“sharing solo weights”）。
- `set_max_drafts(piped_mtp ? pm_drafts : (kqp_slim_mtp ? 3 : 1))`（`:11953`）。标准 solo CUDA（非 kqp_ring、非 piped）下每 slot 最多 **1 个** draft。`kqp_slim_mtp` 是 `kqp_parallel_or_amd_batch()` 的 AMD/专有批处理路径，不适用于 4090。
- 窗口组装时 `slot_extra` 对这个 slot 取 `extra = ... ? 1 : 0`（`:25398`），`stage_slot` 把 `q.x` 和 `q.draft[0..extra)` 放进同一 verify 窗口（`:25341-25359`）；若一个 live slot 没有 draft，报“batch MTP: a live slot has no draft”（`:25342`）。

**显存 fit**（`009bb3212:generate.cpp:11275-11311`；纯函数 `engine/include/strata/core/slot_drafter_fit.hpp:17-34`）：

- 只有当 `batch_mtp && !batch_df2_wanted && !o.mtp.empty() && stages.empty() && !multi_gpu && fit >= 2 && bytes > 0 && !slot_kv_elastic && !slot_gdn_elastic && !use_shared_k` 才检查。
- 单 slot drafter 估算：`per_slot_draft = qsa_state_bytes(g, o.max_context, false, mtp_ring) + 24 MiB`（`:11289`）；`mtp_ring` 在 `o.mtp_window > 0 && < max_context` 时取 `mtp_window + 4*pm_drafter_rows() + 64`（`:11283-11284`）。
- `keep_free = solo_draft_b(1088 MiB) + head_b(512 MiB 当 native head) + pf_min_b + res_b(max(reserve, 300 MiB)) + min_cache_b(384 MiB 当 expert cache)`（`:11292-11298`）。
- `slot_drafter_fit(fit, bytes, per_slot_draft, free_for_slots, keep_free, true)` 的 `drop_slot_drafters = fit * (slot_bytes + per_slot_draft) > max(0, free_bytes - keep_free)`（`slot_drafter_fit.hpp:29-32`）。若为真，打印警告，并将 `batch_mtp=false; kqp_ring_batch_mtp=false`（`:11301-11310`）——**所有** slot 一起回到无 per-slot draft 的普通 batch，slot 数不减少。

**默认语义与收益证据**：

- Strata v0.2.47 文档明确：普通 batch slot 默认“**without MTP drafts**（one token per window）”；`--batch-mtp` 才让每个 slot 同时验证一个 proposal（`03bfd7fa6:docs/BATCHING.md:196-197`）。S4.5 的自动策略就是在满足条件时把这两行行为从“无 draft”切到“有 draft”。
- S4.5 注释报告：2 chats A4000（16 GiB）+16.2%、2 chats RTX 4090 +31.5%、4 chats RTX 4090 +12.2%，并称“100% bit-exact parity”（`009bb3212:generate.cpp:10745-10747`）。
- 同文档的其它测量说明了边界：2x RTX 3080 20 GB 单组串行的 `--batch-mtp` 聚合 89.2 vs 无 draft 串行 77.3 tok/s（约 +15.4%），但“两卡且专家全在 VRAM 时 2x R9700 80.2 → 62.7 tok/s（−21.9%）”，结论是“只在专家不能全部放进 VRAM 时划算”（`03bfd7fa6:docs/BATCHING.md:72-94`）；该文档还注明文字相等是短 prompt 比较，不是 bit-exactness 证明（`:101-102`）。因此 **+12%～+31% 不能直接外推到 ninfer 的任意模型、上下文和显存层**。

### 1.3 与 ninfer 对照后最关键的一点

Strata 的 `batch_mtp` 是“**batch 路径原本没有 MTP，现在额外加 1 个 draft**”；ninfer 是“**选了 MTP backend，整条路径本来就在 batch 中做 MTP**”。所以 S4.5 的等价问题在 ninfer 不是“如何自动打开 batch-MTP”，而是：

1. `--spec mtp` 下 C2/C4 的批量 MTP 是否真的比 `--spec none` 快；
2. 若宽 MTP 在 C2/C4 不划算，是否要引入一个**批处理专用/可选的窄窗口**（最接近 Strata 的是 k=1 或 k=3）并保证它走图。

## 2. ninfer 当前 MTP lane/batch 实现（HEAD `b5ff43ab7`）

### 2.1 调用链

1. **启动期选定 backend**：`SpeculativeOptions` 默认 `backend=None`、`draft_tokens=0`（`include/ninfer/types.h:136-147`）；`--spec` schema 默认 `none`（`src/product/config/schema.cpp:75`）；MTP 要求 `--draft-tokens` 在 `[1,15]`（`src/product/speculative_options.h:46-47`；schema 字段 `schema.cpp:77`）。`ProgramImpl::speculative_backend` 是 `const`（`src/models/common/text_arch/program/program_impl.h:666`），由 `load_options` 在启动时拷贝 backend（`src/models/load_options.h:68-75`）；**没有按请求或按 batch 切换 backend 的开关**。
2. **调度器把全部 decode-ready lane 放进同一个 round**：`Scheduler::build_round_membership` 遍历 `lane < max_concurrency`，把所有 `is_decode_ready()` 且非 `capture_pending` 的请求加入同一 `RoundMembership`（`src/runtime/engine/scheduler.h:68-96`）。引擎 worker 用 `scheduler_.build_round_membership(slots_, max_concurrency_)` 取成员（`src/runtime/engine/engine_core.h:8556`），`run_decode_round` 把整组成员交给 program（`engine_core.h:7178-7195`）。`active_concurrency` 只是准入上限（`engine_core.h:2410-2427` 等），不把已就绪的 decode lane 从 round 里剔除。
3. **统一入口**：`transactions/commit.cpp:109` 调用 `decode_raw(lane_span, budgets, ...)`；`ProgramImpl::decode_raw` 在 backend 为 `Mtp` 时直接 `return decode_mtp_batch(lanes, ...)`，**没有 batch size 上限或“仅 batch=1 才 draft”的开关**（`src/models/common/text_arch/program/decode.cpp:3149-3191`，MTP 分支 `:3189`）。
4. **批量 MTP round**：`ProgramImpl::decode_mtp_batch`（`decode.cpp:2028-2631`）以 `lanes.size()` 为 `batch`，逐 lane 填 ingress、逐行 accept/egress。
5. **设备 body**：`execution::mtp_decode_batch` → `mtp_decode_batch_body`（`src/models/common/text_arch/program/speculative/mtp.cpp:125-622`；公开入口 `:616-622`）。

### 2.2 批量 MTP 的具体数据流（证明“每 lane 有 draft”已是现有行为）

- **每 lane ingress**：`decode_mtp_batch` 的 `for (row < lanes.size())` 把每 lane 的 anchor、frontier、budget、extent、当前 drafts、RoPE 位置、text/MTP KV 表行、state source/destination、PLE slot、sampling/mask 写进 `MtpDecodeIngress`（`decode.cpp:2194-2272`）。`current_extents[row] = min(sequence.mtp_draft_count, chosen_window, ...)`（`:2201-2203`），即每个 lane 独立决定实际验证的 draft 数。
- **批量 verify**：`MtpDecodeIngress` 是“并发 MTP decode”的固定格式（`src/models/common/text_arch/program/round_buffers.h:77-116`）；`mtp_decode_batch_body` 把 verify 切片成 `[width, batch]`（`mtp.cpp:178-208,222-275`），`target_verify_forward` 处理 `batch` 行；`target_accept` 逐行接受（`:292-315`）。
- **verify/accept 的批处理半层**：`target_verification.cpp:22-51` 的 `target_verify_forward` 把整批 `TargetVerifyFrameView`（`execution_context.h:145`）交给 `target_verify_batch`；`target_verification.cpp:53-107` 的 `target_accept` 用整批 `proposal_q/current_extents` 调 `speculative_accept_greedy_drafts`，再对每行 `accepted_drafts` 做 hidden 选择与 PLE `licensed_counts` 提交。这里没有 batch=1 限制；即 C2/C4 的 accept/状态提交已经按行设计。
- **批量 draft/AR**：alignment 用 `mtp_forward_decode_batch(alignment_ids, target_hidden, ..., alignment_hidden)`（`mtp.cpp:444-447`）；top-16 step0（`:528-532`）；`for (step+1 < k)` 里每步都对 `batch` 行调用 `mtp_forward_decode_batch`，并做 `ar_hidden = next_hidden`（`:533-563`）；`proposal_q`/`candidate_ids` 维度均为 `[16, k, batch]`（`:502-515`）。因此共享的 draft block 权重按 batch 复用，每 lane 有自己的 AR 状态与候选。
- **每 lane 状态与可选 QSA**：`MtpDecodeState` 的 state source/destination、`mtp_kv_table_rows` 都是按行传入（`mtp.cpp:185-189`；host ingress 填充在 `decode.cpp:2237-2245`）；`NINFER_MTP_QSA=1` 时，`phase==Draft` 逐行对 MTP cache 做 tail snapshot/restore（`mtp.cpp:449-485,577-601`），这也是每 lane 独立的证据。QSA MTP 目前是实验开关（`startup.cpp:295-313`；`mtp_round_graph_enabled` 对它拒绝捕获，`layer_capture.h:179-208`）。
- **每 lane egress/策略**：`decode.cpp:2522-2612` 逐行校验 `licensed_counts/accepted_drafts/next_extents`，更新 `request.speculative_stats`，并调用 `mtp_adaptive_observe(...)`（`:2598-2601`）。`next_drafts/next_extents` 在 commit 路径写回每个 sequence 的 `mtp_drafts/mtp_draft_count`（`prefill.cpp:1158-1168`）。

### 2.3 自适应窗口、图与批量路径的交互

1. **低帧规划**：`adaptive_mtp_draft_window`（`startup.cpp:1639-1688`，规划入口 `:1781-1790`）在 `NINFER_MTP_SPEC_COST=1`（或旧 `NINFER_MTP_ADAPTIVE=1`）且 `wide > 1` 时规划 `low = wide/2`（可由 `NINFER_MTP_ADAPTIVE_LOW` 覆盖）。`NINFER_MTP_SPEC_COST=1` 在 Ada sm_89 且 SM≥64 时由 `model_instance.cpp:6953-6965` 默认设置（显式 env 优先；RTX 4090 命中）。k=1 时 `wide <= 1`，该路径直接返回 0，即“无自适应”。
2. **按 lane 投票选择帧**：`decode_mtp_batch` 里 `adaptive = adaptive_draft_window != 0 && io.mtp_decode_low.has_value()`；若 `low_votes * 2 > lanes.size()` 则 `chosen_window = adaptive_draft_window`（`decode.cpp:2068-2088`）。`mtp_adaptive_observe` 每行更新下一轮窗口（`:2598-2601`），因此不同 lane 可以处在不同窗口，但整批只能选一个。
3. **低帧只能 eager**：注释明确“The narrow frame is eager-only; the captured family keeps covering the configured wide window”（`decode.cpp:2068-2071`）；捕获条件还要求 `chosen_window == draft_window`（`:2119`）。代码确实只有 `mtp_decode`（宽帧）的 Round family 捕获，捕获 lambda 固定使用 `draft_window` 和 `*io.mtp_decode`（`graphs.cpp:1030-1035`）；低帧 state 虽在 `round_buffers.cpp:232-235` 规划了，但未被捕获成图。若 C2/C4 多数 lane 投低帧，整批会走 eager。
4. **图覆盖受 seat capacity 限制**：`capture_round_family` 对 `batch=1..max_concurrency` 逐个检查 `spec_capture_covered(batch)`，覆盖条件是 `spec_verify_device_columns_covered(parameters, (draft_window+1)*batch)`（`graphs.cpp:1177-1180,1211-1266`）。该函数对每个 routed MoE（text 各层和 MTP draft block）要求每个 per-bank role 的 `split_resident_capacity(role) >= need`，其中 `need = min(top_k * columns, stream.count())`（`ffn.cpp:5963-6006`，关键式 `:5982-5991`）；`NINFER_SPEC_VERIFY_UNION_BOUND` 默认 0，采用最坏情况。覆盖失败的 batch 不捕获，round 在运行期 `round == nullptr` 走 eager（`decode.cpp:2144-2190,2450-2498`）。
5. **图是默认能力**：`mtp_round_graph_enabled` 由 `NINFER_SPEC_GRAPH` 控制，`NINFER_MTP_GRAPH_ROUND=0` 只作为 split 路径 opt-out（`layer_capture.h:179-208`；`decode.cpp:2119-2133`）。`graphs.cpp` 对 MTP 捕获完整头部家族及（满足条件时的）tier-0 头部家族（`:1267-1271`）。所以只要 seat capacity 覆盖，C2/C4 的宽帧默认会捕获；未覆盖时不是“默认 eager”，而是被覆盖率规则拒绝。
6. **tier-0 与图谱**：tier-0 词表族只替换 proposal head 指针，不改变“每 lane 一个 draft”的批量模型（`graphs.cpp:1195-1210,1268-1271`；`decode.cpp:2137-2147`）。`decode.cpp:2093-2110` 仍按 lane 的 `mtp_tier0_hold` 决定是否整批使用 tier-0。

### 2.4 round buffers 与显存布局

- `MtpDecodeIngress/Egress` 使用 `kMaximumConcurrency * kMtpDecodeMaximum{Drafts,Width}` 的固定数组（`round_buffers.h:79-116`；`kMtpDecodeMaximumDrafts=15`、width=16，`:19-22`）。
- `begin_round_state_layout` / `complete_round_state_layout` 用 `plan.max_concurrency` 作为 `batch_capacity`（`startup.cpp:482-498`，`:486`）；MTP 的 verify/logits/hidden/alignment/AR 等 tensor 都按 `{..., batch}` 分配（`round_buffers.cpp:147-236`，ctor `:300-379`）。**只要跑 MTP backend，这些批量缓冲在启动时就按 `max_concurrency` 大小分配**；C2 与 C4 的增量不在 buffer 结构，而在 MTP KV 页、图捕获和运行期支持。
- MTP KV 额外页：`mtp_extra_pages = max_concurrency * ceil((draft_window - 1) / 64)`（`startup.cpp:224-232`；页大小 `kPagedKVPageSize=64`，`src/core/paged_kv_cache.h:20`），并随 Loop pass 数翻倍（`:249-250`）。k=1 时为 0 页；k=2..64 时每 lane 1 页；所以 k1 的额外 KV 成本最低。
- `NINFER_MTP_RESIDENT_EXPERTS=2` 由统一 recipe 默认设置（`controller_recipe.h:582`；MTP 专用图环境在 `:617-627` 才加），其私有 resident draft experts 是 MTP backend 的固定成本（task-72 记录转码后 816 MiB 级，见 `docs/maintainer/task72-mtp-resident-draft-experts.md`），**不是每 chat 复制一份**。

### 2.5 serve 并发路径

- 请求发起后，decode-ready lane 的成员由 `build_round_membership` 决定（`scheduler.h:68-96`）；C 个并发请求若都处于 decode-ready 且不是 `capture_pending`，round 的 `batch` 就是实际活跃 lane 数，而不是配置的 `max_concurrency`。图选择使用这个实际 `batch`（`decode.cpp:2121,2144-2147`），所以 C4 测试必须真的让 4 个 lane 同时处于 decode-ready（4 个 prompt 并发、都有剩余预算），否则 batch 3/2/1 会命中各自的家族，不能代表 C4。
- 当有 prefill/replay 穿插时，某些 lane 暂时不在 decode 成员里，batch 会变小；这不会触发 S4.5 式的“按 chat 数关闭”逻辑，ninfer 也**没有**“`batch >= 5/8` 自动关 MTP”的代码（与 S4.5 的 `batch <= 4` 相对）。C8 按任务约定不在本轮改动范围。

## 3. C2/C4 能否获得同类收益

### 3.1 机制对应关系

Strata batch-MTP 的收益来源可以拆成两点：

1. 每 slot 只加 **1 个** draft，verify 窗口为 2 行/slot，新增计算小；多个 slot 一起跑时，目标模型和 draft 的权重读取被摊薄。
2. slot 不共享 K/V state，但共享权重；每个 slot 的 draft 状态是轻量的 KV ring + buffers（相对模型权重小）。

ninfer 的对应关系：

| Strata 情形 | ninfer 最接近的配置 | 说明 |
|---|---|---|
| `--batch-mtp` solo CUDA，每 slot 1 draft | `--spec mtp --draft-tokens 1` | verify 宽度 `k+1=2`，每 lane 2 行；MTP 额外 KV 页为 0；无自适应低帧（`wide<=1`） |
| 每 slot 多 proposal（piped/kqp 才 3+） | `--spec mtp --draft-tokens 3`（或 7） | 每 lane 4（或 8）行；k3 C4 图覆盖需 capacity ≥128（按 top_k=8 的示例） |
| 普通 batch（无 draft） | `--spec none --max-concurrency N` | ninfer 的普通 batch round（`decode_ordinary_batch`），或 `--spec dflash/dflash2` 是另一套 backend |

因此，**“C2/C4 能否获得同类收益”的正确答案不是“缺少 per-chat draft，所以不能”**：ninfer 的 MTP 在 C2/C4 已经会批量给每 lane 做 draft；**待验证的是，在 ninfer 当前宽窗口/自适应/图覆盖条件下，它是否相对无 MTP 有净收益**。从机制上，k1 批量 MTP 与 Strata 的 2 行/slot 方案等价；若 experts 主要来自 host/流式层（ninfer 262K 场景的典型情况），权重/专家搬运占主导，额外 draft 行价格较低，方向上有获得类似收益的空间。但 Strata 的百分比是在其自身引擎、短上下文、A4000/4090 特定配置下测得的；不能直接等价到 ninfer 的 Qwen4 35B、QSA、262K 或 WDDM 路径。

### 3.2 当前 ninfer 的四个具体限制

1. **图覆盖**：见 `ffn.cpp:5982-5991` 与 `graphs.cpp:1177-1180,1214-1257`。以 `top_k=8` 为例，`need=min(8*(k+1)*batch, expert_count)`：

   | k | C1 | C2 | C4 | C8 |
   |---:|---:|---:|---:|---:|
   | 1 | 16 | 32 | 64 | 128 |
   | 3 | 32 | 64 | 128 | 256 |
   | 7 | 64 | 128 | 256 | 512→256 |

   实际 per-bank capacity 需从启动日志 `[pool]`/`split_resident_capacity` 读取；历史 near 配置曾记录约 164 seats/bank（`docs/maintainer/task57-device-verify-p2.md`）。按这个量级，k1/k3 的 C2/C4 可覆盖，k7 的 C2 可覆盖、**C4 通常不覆盖**（k7 C4 需要 256）。capacity 会随 EC、静态/动态池、模型和 MTP draft bank 变化，不能用历史值硬编码；但“k7+C4 容易掉到 eager、k1/k3 更稳”这一结构性风险成立。
2. **Ada 默认低帧 eager**：RTX 4090 上 `NINFER_MTP_SPEC_COST=1` 默认开（`model_instance.cpp:6953-6965`），k7 时 low=3。低帧若被多数 lane 选中，`chosen_window != draft_window`，Round graph 直接不选（`decode.cpp:2119` 要求宽帧），整轮走 eager；而 eager 在 WDDM 上的提交开销可能吃掉 MTP 的节省。C2/C4 上“低帧多数票”的概率需要实测；`NINFER_MTP_SPEC_COST=0` 可作对照，但 k7 C4 仍可能被 seat capacity 拒绝图。
3. **历史负结果与证据缺口**：`task57` 的旧 build 中，MTP k3 eager 在 C4 明显慢于 no-spec（wall 25.22s vs 14.61s，per-request 50.9/71.5/72.0/46.4 vs 74.3/123.6/109.2/68.4 tok/s；同文档 MTP C4 图因 `hc_mix`/shape 失败未能测）。后续 task133/final7 修复了 batch>1 捕获路径、让 MTP Round graph 默认化，并验证 C1/C4 token hash 逐位一致（`docs/maintainer/task133-controller-base-capabilities-release.md`；`final-report-2026-12-25-final7-update.md` 的 Vision+MTP C4 PASS），但**没有留下 MTP vs no-spec 的 C2/C4 现代表**。所以当前只能说“capability 已就绪、旧负结果不能代表新 build、新收益尚未同口径证明”。
4. **C2 与 C4 的非对称**：C2 用 k7 也只需 128 覆盖（示例容量 164 下可图），且 Strata 记录的 C2 收益（+31.5%）大于 C4（+12.2%）；C4 用 k7 往往无图，只有 k1/k3 或给低帧做图才能接近 Strata 的“小 draft 窗口”条件。若人力有限，P0 应先 C2 再 C4。

### 3.3 结论

- **有 path**：`--spec mtp` 的 C2/C4 在 ninfer 中本来就是每 lane 批量 draft，不需要先补一个“batch MTP”能力；`--draft-tokens 1` 是最贴近 S4.5 机制的试验臂，且不需要改代码。
- **有条件的 similar benefit**：若 P0 在相同显存/上下文/并发下看到 k1 或 k3 在 C2/C4 相对 `--spec none` 的净收益（且逐位一致、无 WDDM），就说明 ninfer 复现了 Strata 的机制；当前不能凭 Strata 的数字宣称一定有 +12%～+31%。
- **当前不应改默认**：在 P0 前把 MTP 自动打开或把 k7 默认用于 C2/C4，风险是落入“宽帧无图/低帧 eager/WDDM 开销”区间，反而回归。

## 4. 最小 opt-in 设计与工作量

### 4.1 方案 A（推荐先做，0 行引擎改动）：P0 对照实验

同一 binary、同一 artifact、同一 `max_context`/EC/host arena/min-free、固定 prompt 与 greedy，C2 与 C4 分别跑：

| 臂 | 启动参数（示例） | 验证目的 |
|---|---|---|
| A | `--spec none --max-concurrency C` | 普通 batch decode 基线（默认图） |
| B | `--spec mtp --draft-tokens 1 --max-concurrency C` | 2 行/lane，最接近 Strata batch-MTP；MTP 额外 KV 0 页；自适应不启用 |
| C | `--spec mtp --draft-tokens 3 --max-concurrency C` | 中等窗口；C4 图覆盖按 capacity≥128（top_k=8）预期更稳；同时跑 `NINFER_MTP_SPEC_COST=0` 与默认（low=1，低帧 eager） |
| D | `--spec mtp --draft-tokens 7 --max-concurrency C` | 现 console 常用窗口；C2 宽帧图可能覆盖、C4 通常不覆盖；同时跑 `NINFER_MTP_SPEC_COST=0` 与默认（low=3） |

建议记录：`NINFER_GRAPH_TRACE=1` 的 `[graph] speculative family captured: backend=mtp ...`、`[spec-verify] ... batch=...`、`[spec-mtp] ... graph=0/1`、`NINFER_SPEC_TRACE=1`（可定位 batch/round）、`NINFER_MTP_SPEC_COST_LOG=1`（低/宽选择）、最终 `free_after` 与 WDDM governor 是否进入。指标：C2/C4 聚合 tok/s、每请求 decode tok/s、wall、TTFT、接受 token/轮、free VRAM；每个臂重复到能分辨 run-to-run 噪声（当前项目常见 4% 左右）。

**正确性硬门禁**：greedy 下每个请求的 token hash 与 A 臂逐位一致（MTP 是 speculative verify，不能改变贪心结果）；对 q4native 与 precision 各跑 24-id/PPL 门禁；C2/C4 所有 lane 状态不串（尤其 MTP KV/state source-destination、不同 `mtp_draft_count`、混合窗口）。`tests/ops/test_mtp_round.cpp:136-137` 目前只覆盖 k1/B1 与 k5/B3，k1 的 B=3/4 应在 P0 前补一条纯 op 测试。

**建议决策规则**（供 lead 定，不是现有项目门禁）：只有 B 或 C 在目标并发下相对 A 的聚合吞吐有稳定正向收益（例如多次重复的中位数 ≥5%，且每请求无明显回退）、逐位一致、无 WDDM，才进入下面的 P1；否则记录“不做”，保留手动 `--spec none`。

### 4.2 方案 B（P0 正面时才做）：批处理窗口/帧策略

#### B1（最小，0.5–1 人日）：批处理不再因低帧投票掉进 eager

- 如果 P0 显示“宽帧有图时好、低帧 eager 时坏”：在 `decode_mtp_batch` 的 batch>1 情况强制 `chosen_window = draft_window`（宽帧），或在低帧投票时仍走宽帧图、只是把 `current_extents` 截到低窗口大小。前者改 `decode.cpp:2068-2088` 与 2119 的选帧条件；后者需要确认 `MtpDecodeIngress.current_extents` 截断是否等价（现有 per-lane extent 已支持小于 width，理论上可行，需数值 gate）。
- 估算 20–50 行 + 单测/回归；**只对宽帧能图覆盖的 k/C 有效**（C2+k7、C2/C4+k1/k3），对 C4+k7 无帮助。
- 与 task-8 冲突：task-8 正在改 `decode.cpp`/`mtp_cost_window.h`，必须等它提交或由同一 owner 在 task-8 之后做。

#### B2（2–4 人日）：低帧批量图（或批处理专用窄帧）

- 需要让 `graphs.cpp` 的捕获循环为低帧 `io.mtp_decode_low`/`adaptive_draft_window` 捕获 batch 家族（当前捕获 lambda 固定 `draft_window` 与 `*io.mtp_decode`，`graphs.cpp:1030-1035`；`capture_round_family` 只调用一次，`:1267-1271`），并在 `decode.cpp` 用对应低帧 family 选图；或为 batch 2–4 定义一个独立于 `adaptive_draft_window` 的窄帧（只在这几个 batch 使用）。
- 风险：图家族数量/启动捕获时间与显存上升；`init` 的 capture 预算、`spec_verify_device_columns_covered`、PLE window 的 `prepare_step`、Loop LoRA scratch（`graphs.cpp:1051-1073`）都要按新矩形预热；不能引入隐式 cudaMalloc。必须先限制需要捕获的 batch（建议只 2..4 或按 C2/C4 实测结果），并保留 `NINFER_MTP_GRAPH_ROUND=0` 回退。
- 若只为了 C2/C4 的窄 draft 而放弃 C1 的宽 MTP，也可以先用命令行 `--draft-tokens 1/3` 解决，不一定要做动态按 batch 切帧；B2 只有在“C1 要保持 k7、C2/C4 又要 k1/k3 图”时才值得。

#### 不做的方案 B3

- 不移植 Strata 的 `slot_mtp` per-slot drafter、`slot_drafter_fit`、`MTP` 专属 slot 状态复制。ninfer 的共享 PagedKVCache + 每 lane 行已经提供状态隔离；再叠 N 份 drafter 状态会增加显存与图复杂度，且没有对应的“batch 无 draft”路径可切换。

### 4.3 方案 C（真正的 S4.5 自动策略类比，1–2 人日，可选）：启动时 opt-in 自动选择

如果产品目标是“C2–C4 默认就有 MTP 收益”，最小实现不是在引擎内部逐请求切 backend（当前 `SpeculativeBackend` 是 `Program` 生命期常量，`program_impl.h:666`；运行期切换还要处理 MTP KV/状态与 DFlash2 互斥，风险大），而是在**启动配置/console preset**层做一次启动时选择：

1. 新增显式 opt-in（建议 env 如 `NINFER_MTP_BATCH_AUTO=1`，默认 0；或只写在某个 preset 里），在 `--spec`/`--draft-tokens` 都**未显式指定**时才生效；任何显式 `--spec none|mtp|dflash|dflash2`、`--draft-tokens` 或 `NINFER_MTP_BATCH_AUTO=0` 优先。
2. 镜像 S4.5 的粗条件：serve、solo GPU、MTP 组件存在、`max_concurrency`（配置上限）在 2..4、设备 `totalGlobalMem >= 22 GiB` 或（`>= 14 GiB` 且 C=2）、非 DFlash2、非 legacy defaults。ninfer 目标 4090 24 GiB 会满足 C2–C4；A4000 16 GiB 只满足 C2。建议**再增加**启动完成后自由显存/最小 reserved 检查（不能只看 total），不过这项检查应在 planner 之后做，超出最小 preset 的范围。
3. 自动选定的 draft 窗口应由 P0 决定：若 B 胜出，选 k1（最接近 S4.5、额外 KV 0、无低帧 eager）；若 C 胜出，选 k3（需图覆盖）。不要自动选 k7。
4. 落点优先 `tools/console/lmcache_console.py`/启动 preset 或 `src/product/config` 层；不改 `src/core/controller_recipe.h` 的默认，除非 lead 在拿到 P0 后明确要求统一 recipe。实现 + 单测约 100–200 行，1–2 人日；需区分“用户显式 none”与“未设”，当前 schema 默认 `none`，实现时要读 assignment source 或显式标记，否则会把用户 `--spec none` 覆盖掉——这是方案 C 的主要工程细节。

### 4.4 工作量与拆分建议

| 项 | 内容 | 文件（建议） | 估算 | 依赖/备注 |
|---|---|---|---:|---|
| P0 | C2/C4 × A/B/C/D × 自适应开关的测量与精确性 | 无源码；脚本/日志放 `.temp`，不改 release/live | 0.5–1 人日（GPU 窗口） | 先做；需 lead/GPU token；补 k1 B=3/4 op 单测（0.5 人日内含） |
| B1 | batch>1 强制宽帧图或等效截断 | `program/decode.cpp`（选帧）、`program/round_buffers.h`（若截断） | 0.5–1 人日 | 等 task-8 完成；仅宽帧有图覆盖时有效 |
| B2 | 低帧批量图/批处理专用窄帧 | `program/graphs.cpp`、`program/decode.cpp`、`program/planning/startup.cpp`、`program/round_buffers.*`、测试 | 2–4 人日 | 图家族/捕获预算风险；与 task-8 的 `decode.cpp`/`startup.cpp` 改动错开 |
| C | 启动时 opt-in preset/自动选择（S4.5 类比） | `tools/console/lmcache_console.py` 或 `src/product/config/*`、测试 | 1–2 人日 | 仅在 P0 和产品决定后；默认关；不覆盖显式参数 |
| 不做 | per-slot drafter/`slot_drafter_fit` 移植 | — | 0 | 架构不匹配 |

## 5. 显存条件

### 5.1 Strata 与 ninfer 的显存计价对照

| 项目 | Strata S4.5（009bb3212） | ninfer HEAD b5ff43ab7 |
|---|---|---|
| per-chat draft 权重 | 共享 solo drafter 权重；每 slot 私有 K/V ring + buffers（`generate.cpp:11928-11977`） | 无 per-slot drafter 对象；draft block 权重共享，MTP KV 是共享 PagedKVCache 的每 lane 行（`startup.cpp:258-269`；`decode.cpp:2239-2240`） |
| 每 slot 的状态成本 | `per_slot_draft = qsa_state_bytes(max_context, false, mtp_ring) + 24 MiB`（`generate.cpp:11289`） | MTP 额外页 `max_concurrency*ceil((k-1)/64)`×Loop passes（`startup.cpp:224-232,249-250`）；k1 为 0 页、k≥2..64 每 lane 1 页/pass |
| batch 增量缓冲 | slot 窗口每 slot 2 行；窗口由 verifier 分配 | 已在启动时按 `max_concurrency` 分配 ingress/egress 与 `{...,batch}` tensors（`startup.cpp:486`；`round_buffers.cpp:147-236`）；C2/C4 不新增结构，只新增图与 KV 页 |
| 自动/回退规则 | 总显存阈值；再 `slot_drafter_fit` 用 free VRAM；不够则整个 batch-MTP off，slot 不减少（`generate.cpp:11275-11311`） | 无 S4.5 阈值；由启动规划、`min_free_after`（recipe 默认 600 MiB，`controller_recipe.h:604`）、WDDM governor（LOW/HIGH 850/1100 MiB，见 `qwen4-c8-1m-auto-three-tier-kv-2026-12-31.md` 表）与图捕获预算控制；覆盖失败该 batch 走 eager |
| 固定成本 | solo drafter 1088 MiB + native head 512 MiB 等计入 `keep_free`（`generate.cpp:11292-11298`） | MTP resident draft experts（recipe `NINFER_MTP_RESIDENT_EXPERTS=2`，`controller_recipe.h:582`；task-72 记录 816 MiB 级）+ MTP KV 页 + 图 executable；与活跃 chat 数无关 |

### 5.2 对 ninfer C2/C4 的结论

- **不需要引入 Strata 的 14/22 GiB 规则作为引擎默认**。ninfer 的 C2/C4 成本不是 per-slot drafter，而是 MTP backend 既有的固定 MTP 权重/状态 + `max_concurrency` 的 KV/缓冲 + 图。按 24 GiB 4090，S4.5 的总显存阈值会无条件放行 C2–C4；但它无法防止图/池/WDDM 压力，因此比现有 `min_free`/governor 弱。
- 若做方案 C 的 opt-in 自动选择，可保留 total VRAM 作为粗门槛（便于和 S4.5 对齐、也避免在 12–14 GiB 卡上误开），但必须同时打印/检查启动后的自由显存与是否落入 WDDM；不能降低 `NINFER_MIN_FREE_AFTER_MIB`、`NINFER_EXPERT_HOST_ARENA_MB=19000`、`NINFER_HOST_FULL_PIN=1` 等既有默认（`controller_recipe.h:577-578,604`）。
- k1 的额外 KV 页为 0、且不启用低帧，是显存上最保守的批量 MTP 臂；k3/k7 会多 1 页/lane/pass（并加大 verify tensor/图矩形）。因此在 P0 中若 k1 与 k3 性能接近，优先 k1。

## 6. 风险清单

| 风险 | 说明 | 缓解/门禁 |
|---|---|---|
| 数值/状态串扰 | C2/C4 多 lane 共享 draft block，状态按行隔离；MTP KV 行、state source/destination、不同 extent、低/宽混合、next_drafts 写回都可能出错 | greedy 与 `--spec none` 逐位一致；C2/C4 全响应 hash；24-id/PPL；保留现有 task57/task70 状态隔离测试与 `tests/ops/test_mtp_round.cpp` |
| 图覆盖/回退导致收益消失 | seat capacity 不足或低帧投票 → eager；C4+k7 是典型 | P0 记录 `[graph]`/`[spec-verify]`/`[graph=0]`；B1/B2；不放宽 `spec_verify_device_columns_covered`（其注释明确未实现 device drop 检查/rollback，`ffn.cpp:5965-5970`） |
| 低帧 majority 与每 lane 策略耦合 | 整批只选一个窗口，低帧 eager；C2/C4 多数票可能落在低帧 | 跑 `NINFER_MTP_SPEC_COST=0` 对照；B1 强制宽帧或 B2 低帧图；不要用 k7 低帧单独下结论 |
| WDDM/显存 | 图捕获、MTP resident experts、KV 页与并发峰值叠加；WDDM 下 eager launch 更贵 | 保持 min-free 600 与 WDDM governor 默认；记录 free_after、governor 进入/退出；C2 先于 C4；不做无证据的默认放大 |
| Strata 证据不可迁移 | 不同模型/引擎/上下文；BATCHING.md 记录两卡全驻留时 −21.9% | 只把 Strata +12%～+31% 当方向参考；以 ninfer 同口径 A/B 为唯一依据 |
| 自动策略误覆盖用户选择 | `--spec none` 与未指定在 schema 默认值相同；自动 k 选择会影响 C1 或模型加载 | 方案 C 默认 OFF，显式参数优先；单测覆盖“显式 none”“显式 dflash2”“显式 draft-tokens”“C1/C5–C8”“低显存/多卡” |
| 与并行任务冲突 | task-8 改 `decode.cpp`/`startup.cpp`/`mtp_cost_window.h`，task-6 改 `draft.cpp`/`dflash2` | 本文不碰源码；B1/B2 等 task-8 提交或由其 owner 接手；`graphs.cpp` 的 B2 需要与 lead 排期 |
| C8/Loop T2/DFlash2 回归 | 本次 C8 不做；Loop T2 下 MTP 有 `NINFER_MTP_ADAPTIVE_LOOP` 保护（`decode.cpp` 的 adaptive 逻辑） | 改动后跑 C1/C2/C4 现有 gate；确认 DFlash2 路径 untouched；不引入 C8 自动策略 |

## 7. 测试门禁

### 7.1 已有测试与可直接复用的入口

- `tests/ops/test_mtp_round.cpp`：k=1/B=1、k=5/B=3 的 `mtp_prepare_next_round` 对齐/extent/AR 位置验证（`:136-137`）；P0 前建议增加 k=1、B=3/4 用例，覆盖“2 行/lane 的纯 op 路径”。
- `tests/runtime/test_scheduler.cpp:333` 的 `test_decode_and_control_membership`：验证成员收集；C2/C4 应另加 4-lane 成员断言（C2/C4 的 `build_round_membership` 需 4 个 ready slot）。
- `tests/runtime/test_mtp_cost_window.cpp`（SPEC_COST 纯策略）与 `tests/core/test_mtp_resident_policy.cpp`（resident experts 策略）保持通过。
- `tests/README.md:239-245`：`NINFER_TEST_SPECULATIVE=mtp NINFER_TEST_BATCH=2` 的 prefix/attention 集成入口；`NINFER_TEST_DRAFT_TOKENS` 可设 1/3/7（默认 MTP3）。这是现成的 C2 MTP 集成门禁；C4 若 harness 允许用 batch=4 或实际并发请求跑。

### 7.2 下一轮改动的验收清单（建议）

1. **精确性**：同一 prompt 集，C2/C4 下 B/C/D 臂每个请求的 greedy token hash 与 A（`--spec none`）**逐位相同**；多轮重复请求、请求完成顺序变化下仍一致；MTP KV/状态无跨 lane 污染。q4native 与 precision 的 24-id/PPL 保持既有期望值。
2. **图/日志**：对目标 C 看到对应 batch 的 MTP family captured（`[graph] speculative family captured: backend=mtp ...`）；没有目标 batch 的 `[spec-verify] ... exceeds ...` 或 `[spec-graph] MTP round batch=... has no captured ...`；记录 `graph=1/0`、wide/low 选择；若目标 batch 只能 eager，则把它作为限制而不是静默接受。
3. **性能**：同 binary/同 artifact/同显存配置，A/B（k1）、A/C（k3）在 C2/C4 各重复测量；报告聚合与每请求 tok/s、wall、TTFT、acceptance、free_after；采用标准由 lead 设定（建议 ≥5% 稳定正向且无单请求显著回退）。C2 先决，C4 单独判定，不能用 C2 结果替代 C4。
4. **资源**：无 WDDM governor enter/shrink（目标场景）；free_after 不低于既定 600 MiB 和 WDDM 带；图捕获不超预算；MTP resident experts、KV 页和 git 版本日志可追溯。
5. **显式覆盖/回归**：`--spec none`、`--spec dflash2`、显式 `--draft-tokens`、`NINFER_MTP_SPEC_COST=0`、`NINFER_MTP_GRAPH_ROUND=0` 行为不变；若做方案 C，C1 与 C5–C8、低于 14/22 GiB 阈值、多卡/layer split、无 MTP 组件 artifact 均不自动启用；单测覆盖阈值边界与显式优先级。
6. **C8**：本轮不加入自动策略；改动后只确认现有 C8 配置不走新分支（`--spec` 仍显式），C8 性能不在验收范围。

## 8. 给 lead 的最终建议

- **task-10 结论**：S4.5 **不值得按字面移植**（没有可单独移植的“自动开启 batch-MTP”开关；Strata 的 per-slot drafter 与 fit 机制在 ninfer 无对应需求）。**值得做的是下一轮的 P0 测量与条件化的窄批量 MTP 图策略**，因为 ninfer 现有代码已经让 C2/C4 每 lane 都参与批量 MTP，只差用数据确认哪种窗口/图路径在本机有净收益。
- **默认建议**：`--spec` 默认保持 `none`；`--draft-tokens` 仍需显式给出；`controller_recipe.h` 不新增 MTP 并发自动开关；不改 `NINFER_MIN_FREE_AFTER_MIB=600`、host arena 19000 MiB、WDDM 预留。若 P0 通过，先以**文档化/console preset/显式 opt-in env** 提供 `NINFER_MTP_BATCH_AUTO`（默认 0）与 k1/k3 选择，不做全局默认。
- **下一步（建议按顺序）**：
  1. lead/GPU token holder 跑 §4.1 的 P0（C2 优先；C4 必须真正 4 lane）；同步补 k1 B=3/4 的 op 单测。
  2. 若 k1/k3 在目标并发有稳定净收益：由 task-8 owner（避免 `decode.cpp` 冲突）实现 B1；仅当需要“C1 保持宽 MTP、C2/C4 用窄帧图”时再做 B2；每步都跑 §7 门禁。
  3. 若 P0 无收益或只在某个上下文/配置成立：记录负结果，保持手动 `--spec`，不进入默认；不新增 Strata 风格 per-slot drafter 代码。
