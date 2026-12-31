# Strata 0.2.47 chunk-4 0436（`0bcab671d`）long-chat / determinism / telemetry 移植评估

- 任务：`task-23`（chunk-4 中-高候选 `0436 0bcab671d` 的可移植子项 S1 / S2 / S5 / N5 / N7）。
- 审计日期：2026-12-31。
- Strata 参考：`0bcab671d`（父 `43b22c4ca`；`docs/DETERMINISM.md` 为本提交新增）。
- NInfer 审计基线：**`a91bb9083`**。审计期间共享工作树 HEAD 已被其他任务推进到 `10f47533c`，且
  `draft.cpp`、`qsa_layer.cpp`、`qsa_stream_runtime.*`、`kv_stream*`、`model_instance.cpp`、
  `host_arena_budget.h` 等有未提交修改；**本文所有 ninfer 行号均按 `a91bb9083` 的
  `git show a91bb9083:<path>` 核对**，不依赖当时工作树。
- 本任务**未运行构建 / GPU / 服务 / 单测**；除本文档外只新增两个独立新文件（见 §6），未修改任何现有
  `src`、`controller_recipe.h`、`build-win`、`release`、`live`，未提交。
- 多卡 G1-G3、`STRATA_BATCH_WINDOW_PLANNER=2`、N4 release grid 与 ninfer 单卡设计无关，按任务说明

> **后续状态（覆盖 §4/§6 中“未接线”的表述）**：N5 的 `repeatable_mode.h` 已在后续任务中落地并
> 扩展为三层固定策略（task-31），并在 task-38 接入 `normalize_engine_options()`（默认 OFF，
> `NINFER_REPEATABLE=1/true` 触发，20 项 env 覆盖 + draft clamp≤7 + `[tier-plan]` 日志）。
> 最新策略/遥测说明以 `docs/maintainer/three-tier-telemetry-2026-12-31.md` 为准；本文保留
> chunk-4 审计证据与 S1/S2/S5/N7 结论。
  不展开。

## 0. 结论速览

| 子项 | Strata 机制 | NInfer 对应 | 结论 | 工作量 | 风险 | 默认建议 |
|---|---|---|---|---|---|---|
| S1-a `--conversation-spill-persist` + cache=0 直写 SSD | 打开 conversation SSD tier，RAM 预算 0 时 snapshot 直接写盘 | QSA streamed host tier 大 backing 自动文件映射；legacy paged KV 自动 lazy SSD spill | **已等效覆盖**（机制不同，无需 CLI 移植） | 0 | 无 | 不移植；保持现状 |
| S1-b ≤4K 侧请求原地保留长对话 KV | `conversation_kv_restore_prefix_inplace` / `conversation_session_zero_prefix`，只保存/清零 `[0, min(len,4096))` 前缀 | ninfer 无 conversation/session 复用；侧请求是独立 lane/request；长对话持久化靠 checkpoint detach（**整行** streamed-QSA sidecar 拷贝） | **无直接对应；不建议本轮移植** | 2–4 周（若真做） | 高（lane/continuation/context-cache 所有权） | 不移植；先 profile detach sidecar 成本 |
| S2 连续 system turn 的 root checkpoint | 在最后一个连续 system turn 结束处取 root；非全驻留且 chunk>0 时按 chunk 对齐，`STRATA_ROOT_CKPT_EXACT` 覆盖 | `leading_instruction_boundary` 已经遍历连续 `System/Developer` 并在同一边界给 SharedStablePrefix opportunity；但 OpenAI/Anthropic adapter 关闭 engine automatic opportunity | **部分已覆盖；OpenAI/Anthropic 存在 opt-in 缺口** | 1–2 天 | 低-中（mid-prompt capture 可能使 merged prefill 退化为单 lane pass，TTFT 变差） | 默认关；opt-in 新 env，先测 TTFT |
| S5 `lm_run` 跳过重复 KV H2D staging | layer-major prefill 连续子块同段同层时跳过再次上传 `[0,p0)`（`STRATA_LM_KV_SKIP` 默认开） | prefill 是每 chunk 全模型 pass；QSA streamed KV 由 prepare 直接写 host window，读侧只按选中 block demand-upload | **不适用**（无 `[0,p0)` 全量 staging 路径） | 0 | 无 | 不移植 |
| N5 统一 `--deterministic` / `STRATA_REPEATABLE=1` | 64 overflow slots、verify ≤8 行、禁自适应 swap/CPU spill、`PREFILL_CPU_SHARE=0` 等 | 无 repeatable 模式；heat policy 默认开；Ada MTP 的 SPEC_COST 默认开；CPU share/segmented 默认关；verify 行数 = draft_tokens+1 | **可移植，需 opt-in 统一开关**；本次交付纯策略核心 `repeatable_mode.h` + host 测试（未接线） | env-only 约 2–3 天；加 CLI +0.5–1 天；per-request `cpu_experts` +2–4 天 | 中（关 SPEC_COST 会丢掉 262K/C8 实测大收益；spill ring 会压缩热区；CPU 回退随驻留变化） | 默认 OFF；先 env-only + 单聊天 repeat 验证 |
| N7 key=value start / DONE / BDONE 遥测 | `telemetry_format.hpp` 纯格式化 + start summary/warnings + DONE/BDONE 追加 `drafter=… rounds=…` | 无 DONE/BDONE；ninfer 有严格 typed logging 契约：spdlog pretty 行 + 独立 JSONL `request_done` / `throughput` + `engine ready` startup；部分字段已存在 | **不移植 Strata 文本格式**；缺少的字段应加到 typed JSONL | 已有字段 0；补 draft_ms/kv_in_vram/cpu_experts 约 2–3 天 | 低（logging 测试覆盖） | 不改格式；仅按需补 typed 字段 |

---

## 1. S1：long-chat 侧请求原地保留 + conversation spill persist

### 1.1 Strata 原机制（`0bcab671d`）

- 新增函数（`engine/src/core/conversation_snapshot.cpp`）：
  - `conversation_kv_restore_prefix_inplace`（:997）：只把 `[0, upto)` 的前缀 K/V（data/value/scales/value_scales/pooled）写回仍在原地的长对话，然后
    `sync_ring_positions(st, total_tokens, total_tokens)` 并 `refresh_residency(st, g, total_tokens)`，即整个
    `total_tokens` 的驻留状态重新刷新。
  - `conversation_session_zero_prefix`（:1045）：重置 GDN/deferred GDN、PLE history，只 `cudaMemsetAsync` 清
    `[0, prefix_cells)` 的 K/V 行、indexer tail/pooled/E12 shadow，保留 `[prefix_cells, long_tokens)` 不动。
- `generate.cpp`：
  - `--conversation-spill-persist` 允许在 cache 预算 0 时打开 SSD tier（:19589），`spill_direct`（:19829 起）让 park/slot/spill 走直接 SSD。
  - S1 Part 2（:29690 起）：当 `STRATA_SIDE_REQ_INPLACE`（默认开，:29709）且存在 ≥4096 token 的 live 长对话、来一个
    `<4096` token 的无关侧请求（无 media、无 batch、无 `from_live`/resume、cache>0、非 shared_kv 等）时：
    1. 保存 running checkpoint（`conversation_checkpoint_save`）与 `[0, min(live,4096))` 的 prefix KV
       （`conversation_kv_save(..., include_index=true)`），有 MTP 时再保存 draft KV；
    2. 跳过完整 park / `kvg_trim` / host shrink；
    3. 用 `conversation_session_zero_prefix` 代替 `session_zero` 准备侧请求的 session（:30343）；
    4. DONE 后若 `side_end <= save_upto - 32`，用 `conversation_kv_restore_prefix_inplace` + draft
       `conversation_kv_restore` + `conversation_checkpoint_restore` 恢复（:37371 起），否则放弃原地 hold、下一次长对话重算；
    失败则回退到正常 park。
- 目标：长对话不用按 ~1.7 GB 整体 park/恢复，只保存约 75 MB 的被覆盖前缀；日志 `0 evictions`。

### 1.2 NInfer 映射

**S1-a（SSD 层）已由两条既有机制等效覆盖：**

1. **QSA streamed host tier 的磁盘 backing**：`src/ops/softmax_attention/qsa/kv_stream_host_tier.cpp`
   - `backing_bytes() >= 512 MiB` 且 `NINFER_QSA_HOST_TIER_FILE` 未显式置 0 时，Windows 上把 host tier
     backing 直接映射到临时文件（:177–180，路径选择 :65–90，`NINFER_QSA_HOST_TIER_DIR` 可指向数据 SSD，
     否则系统 temp；:254 打印 `[qsa-tier] backing=file path=…`）。文件是 DELETE_ON_CLOSE 的进程内 backing，
     不是跨重启快照。
   - host tier 与窗口的关系、C8+1M 的三层 KV 实测见 `docs/maintainer/qsa-1m-host-tier-architecture.md`（2026-12-31 audit 节）
     和 `docs/maintainer/qwen4-c8-1m-auto-three-tier-kv-2026-12-31.md`。
2. **legacy paged KV 的自动 lazy SSD spill**：见 `docs/maintainer/kv-spill-legacy-three-tier-2026-12-31.md` §1–§2。
   `src/core/kv_spill_file.*` + `storage/host_kv_store.h` + `program_impl.cpp` 的策略/挂载；`NINFER_KV_SPILL_MB`
   未设时自动、首次真正 spill 才建文件；`NINFER_KV_SPILL_DIR` 选目录；不作用于 QSA stream 的 4-token-block
   host authority。

因此 ninfer 不需要 `--conversation-spill-persist` / `--conversation-cache-mib 0` 这类 CLI：大 KV 的 SSD 层在
QSA 场景有 host tier backing、在 legacy paged 场景有自动 KVSpillFile。风险差异：ninfer 的文件是进程内临时文件，
进程退出即失效；如果未来需要“重启后仍命中长对话 KV”，要另做持久化格式，不属于本提交移植范围。

**S1-b（≤4K 侧请求原地保留长对话 KV）没有直接对应实现：**

- ninfer 的请求模型不是“一个 conversation session 里轮流跑长/短请求”。每个请求有自己的 lane / state slot /
  KV 页与 continuation 记录（`docs/maintainer/resource-scheduling-and-context-cache.md` §4、§7、§8；
  `src/runtime/engine/engine_core.h` 的 `RequestRecord`/`EngineRequestState`，`request_record.h:101-111, 124-134`）。
  侧请求是独立请求，不会复用长对话那个 lane，也就没有 Strata 的 `session_zero` 把长对话 KV 清掉的失效模式。
- 长对话在轮次之间的持久化走 **checkpoint 发布**：
  - 完成提交时 `commit.cpp:540` `if (request.publish_continuation) out.checkpoint = detach_checkpoint(sequences[lane]);`
  - 暂停时 `pause.cpp:307` `saved->snapshot = detach_checkpoint(state);`
  - `detach_checkpoint`（`src/models/common/text_arch/program/transactions/pause.cpp:19-95`）对 streamed QSA
    会把该 lane 的整段 streamed QSA 行复制到 `LocalQsaStreamSidecar`：
    `stream->copy_checkpoint_row_kv_to(row, blocks, …)` / `copy_checkpoint_row_index_to(…)`（:79–84），其中
    `blocks = (frontier + 3) / 4`，按 pass 分配（:68–74）。这相当于 Strata 的“整段 park”成本，但发生在
    **每次轮次结束/暂停**，与是否来了侧请求无关；侧请求之后长对话下一轮从 checkpoint import（可能整段回读）。
- 侧请求对长对话的唯一干扰是 host tier 的 pinned window 竞争：长对话的 block 仍在 host backing（权威）里，
  窗口换入换出只触发 dirty flush / 重新 pin，不会丢 KV（`qsa_stream_runtime.cpp:841-842, 867-869`；
  `qsa_layer.cpp:892` 只上传 missed selected blocks）。在 C1、长对话仍 live 时，侧请求按调度规则排队；
  仅当容量压力触发抢占时才 `start_pause`（`pause.cpp:242-315`），有 snapshot 就保住 KV、没有就 release
  并走 replay（:307-311）。

**如果一定要移植 S1-b（仅作为后续设计，不建议本轮做）：**

- 目标点应放在 ninfer 的 streamed-QSA checkpoint/恢复路径，而不是 Strata 的 `SessionState`：当 C1 上已发布
  长对话 checkpoint 且下一请求是 `<4096` token 的短请求时，避免 `detach_checkpoint` 的整段 sidecar 拷贝 +
  import，改为保留该 lane 的 QSA 行，只保存 `ceil(4096/4)=1024` 个 block 的 row/index 前缀 + running state，
  侧请求在同一 lane 内以重置后的 GDN/conv/PLE/index tail 运行，结束后只回写前缀 block 并恢复 state。
- 需要改动/新增：`program/transactions/pause.cpp`（临时 hold 与恢复）、`engine_core.h` 的 admission/continuation
  所有权、`context_cache/resource_manager.h` 的 checkpoint/引用计数与 retention 记账、QSA
  `qsa_stream_runtime` 的前缀保存接口，以及 C1/C2 与 loop T≥2 的 pass 行处理。风险高（KV 页引用、共享页、
  StateImage 身份、取消/抢占路径），且 ninfer 的收益只落在“C1 + 长对话已 checkpoint + 短侧请求”场景。
- 建议先做只读测量：在 262K / C1 的长对话结束与下一轮恢复上 profile `detach_checkpoint` 的 sidecar 拷贝
  （`pause.cpp:64-90`）与 checkpoint import 时间；若确为瓶颈再立项，否则维持 checkpoint 设计。

**结论**：S1-a 不移植（既有机制等效覆盖）；S1-b 不移植/不排期，保留设计说明与先测建议。

---

## 2. S2：连续 system turn 的 prompt-cache checkpoint 对齐

### 2.1 Strata 原机制

`engine/src/program/generate.cpp:33089-33118`：

- 只在 `prompt_cache > 0 && turn_token >= 0 && prompt_cache_root > 0 && (read_from == 0 || resumed_from0)` 时寻根。
- `sys_role = (ids[0] == turn_token && n > 1) ? ids[1] : -1`；从 `i = 1` 走到 `last_turn`，对每个
  `ids[i] == turn_token` 记录 `last_sys_end = i`；若 `ids[i+1] == sys_role`（连续 system turn）继续，否则 break。
  即 **root 取在最后一个连续 system turn 的结束位置**。
- 若 `last_sys_end >= prompt_cache_root`：
  - 非全驻留（`!all_experts_resident`）且 `prefill_chunk > 0` 且未设 `STRATA_ROOT_CKPT_EXACT=1` 时，
    取 `(last_sys_end / prefill_chunk) * prefill_chunk`（不低于 `prompt_cache_root`）作为 root，避免 spilled card
    上在 chunk 中间取 checkpoint 引起冷 prefill 退化；
  - 否则 `root_at = last_sys_end`。
- `STRATA_CACHE_MESSAGE_BOUNDARY=1` 的 message-boundary checkpoint 路径本提交只验证 parity（`message_checkpoint`
  原逻辑未改）。

### 2.2 NInfer 现状与缺口

**已经存在“连续 system turn”的语义**：`src/models/common/text_arch/frontend/frontend.cpp`

- `leading_instruction_boundary`（:394-401）遍历开头连续的 `ChatRole::System || ChatRole::Developer`，
  返回连续个数 `leading`；这正是 Strata 的“连续 system turn”位置。
- `prepare_context_cache` 在 `allow_engine_automatic_shared_prefixes` 为真时（:512-525），把该边界
  `message_boundaries[*leading_boundary]` 作为 `PromptCacheMarkerKind::SharedStablePrefix`、
  `SharedCandidateEvidence::EngineStructural` 的 opportunity（:519-524）；有 tools 时还会加 ToolBoundary opportunity
  （:731-739）。
- 默认 `ContextCacheHints::allow_engine_automatic_shared_prefixes = true`（`include/ninfer/types.h:764`；serve 侧
  `src/serve/request.h:196` 也默认 true）。
- opportunities 变成实际 checkpoint：`program/planning/request_plan.cpp:229-237` 为每个 opportunity 建
  capture group（`SharedPrefix` / `LongAnchor`）。ninfer 的 checkpoint 保存机会来自实际输入恢复点、显式锚点、
  共享 marker、生成终点与实际抢占快照（`resource-scheduling-and-context-cache.md` §5.1），**按精确 token frontier
  保存，不存在 Strata 的 `prefill_chunk` 对齐回退**，因此也没有 `ROOT_CKPT_EXACT` 对应物。

**缺口**：OpenAI 与 Anthropic adapter 关闭了 engine 自动 opportunity：

- `src/serve/openai_common.cpp:179` `request.allow_engine_automatic_shared_prefixes = false;`
  OpenAI 自己的自动目标只选“最后一个含 content/tool_calls 的消息的内容末端”（:129-142），并不包含
  `leading_boundary`。对“system+tools 相同、user 内容不同”的请求，默认 OpenAI 路径不会在连续 system turn 结束处
  生成共享 root checkpoint。
- `src/serve/anthropic_messages_request.cpp:969` 同样置 false。
- `generation_service.cpp:2620-2629` 合并 serve 配置与协议 marker 时，只有两边都允许才保留 engine automatic。

**为什么 ninfer 不应“照搬 chunk 对齐”**：ninfer 捕获组在 prompt 中间时，prefill 必须在该边界停一次（单 lane pass），
merged prefill 会以 `mid_capture` 拒绝整段多 lane pass（`request_plan.cpp:213-237` 的注释与近尾折入
`:283-288`）。Strata 的 chunk 对齐是为了避免 spilled card 上额外冷 prefill；ninfer 的对应风险是
**在 prompt 中段加 capture group 会让 merged prefill 退化**。因此如果启用以 system 边界为 root 的 checkpoint，
必须同时测 C2/C4/C8 merged prefill 的 TTFT 与 cached tokens；不宜默认开。

### 2.3 可落地 opt-in 方案

- 新 env（建议 `NINFER_CACHE_LEADING_INSTRUCTION=1`，默认 OFF）或给 OpenAI adapter 增加一个显式 marker 开关；
  实现位置二选一：
  - **方案 A（最小）**：在 `src/serve/openai_common.cpp` 的 `apply_openai_prompt_cache_policy` 末尾，当新 env 为真且
    策略不是 `mode=explicit` 时保留 `allow_engine_automatic_shared_prefixes = true`；并在
    `src/serve/anthropic_messages_request.cpp` 的 `apply_anthropic_prompt_cache_policy` 同样处理。
    engine 已会自动加 tool + leading 两个 opportunity，且同点去重（frontend.cpp:486-502）。
  - **方案 B（更精确）**：在 adapter 里显式 push 一个 `PromptCacheMarker{SharedStablePrefix, Explicit?/DefaultAutomatic?,
    location=MessageBoundary, after_message_count=<连续 System/Developer 个数>}`，不改 engine automatic 总开关。
    需在 `src/serve/translate.cpp:292-305` 或 request 解析时能拿到 roles。
- 测试：`tests/models/qwen3_5/test_frontend.cpp`（注意该目录已退役/可能不编译，主测试在 `tests/models/qwen3_8_flash/`）
  或新增 host 测试断言 OpenAI 请求在 env 开/关时 `context_cache.opportunities` 是否包含 leading 边界；不要改默认断言。
- 验证：C1 单聊天 "system+tools → user1 → assistant → user2"（user1≠user2）观察第二/第三轮 `cache` 命中与 TTFT；
  C2/C4/C8 merged prefill 对照 TTFT/吞吐；确认 explicit 模式 `prompt_cache_options.mode=explicit` 仍不自动保存。
- 工作量：1–2 天（含测试）；风险：低-中，主要是性能/额外 checkpoint 内存；默认建议：**OFF，先测量**。

---

## 3. S5：`prefill.cpp` `lm_run` 跳过重复 KV H2D staging

### 3.1 Strata 原机制

`engine/src/prefill/prefill.cpp`（`0bcab671d`）：

- `STRATA_LM_KV_SKIP` 默认开（:13451-13455，`e == nullptr || e[0] == '\0' || e[0] != '0'`）。
- 在 layer 循环内维护 `kv_staged_seg` / `kv_staged_end`（:13457-13458）；当 `st.kv_mode == 1`（host-staged QSA KV）
  且上一个子块的 `kv_staged_end == p0 && p0 > 0` 且 `kv_staged_seg == sub.seg` 时，跳过
  `kv_stage_from_host(... (p0 + page_size - 1)/page_size ...)`，因为 layer-major 迭代里同一 layer 上上一个子块的
  `kv_append` 已经让 `m.stage` 持有 `[0, p0)`（:13781-13790）。
- 提交说明：128K、驻留 <45% 时 staging 量 21.5 GB → 2.1 GB。

### 3.2 NInfer 映射：不适用

- ninfer prefill 不是 layer-major 子块循环：`src/models/common/text_arch/program/prefill.cpp:78-124` 的
  `prefill_batch_pass` / `prefill_text_chunk` 调 `TextContext::prefill_batch/prefill_chunk`，每个 chunk 是一次完整
  模型前向（每层各执行一次）。
- QSA streamed 路径没有单独的 device staging 区：prepare kernel 直接把 KV/index 写到 host 窗口或 host pool 指针：
  - `qsa_layer.cpp:577-580`（direct branch）、`:633-636`（host-pin demand）、`:699-702`（demand fallback）设置
    `stream_prepare.host_window = tier->window_device_base()` 并调用 `ops::qsa_prepare_streamed`；
  - `src/ops/softmax_attention/qsa/prepare_cache.cuh:355-358`：`if (a.stream_host_slot_table != nullptr &&
    a.stream_host_window != nullptr) host = a.stream_host_window + host_slot * block_bytes;` —— 写入直接落在
    （mapped pinned / 磁盘 backing 的）host 窗口，没有 `[0, p0)` 的 H2D 重传。
  - 读侧只按本 pass 选中的 block 上传 miss：`kv_stream.cu:504-559`（`kv_stream_upload_missed_window_range` /
    `kv_stream_upload_missed_window`），由 `qsa_layer.cpp:892`（direct 分支）与 `:912-932`（demand 分支）调用；
    不存在把整段历史 KV 从 host 再拷到 device staging 的步骤。
- 容易混淆的 `NINFER_PREFILL_HOST_STAGE`（`expert_stream.cpp:4950` 附近，observation 结构
  `core/runtime_policy_observation.h:86-115` 的 `PrefillStageObservation`）是 **专家权重** 的 prefill host
  staging，不是 QSA KV，不能作为 S5 的对应物。
- 结论：无端口可植；若将来引入 layer-major 多子块 prefill 调度，再参照 Strata 增加 `(segment, layer)` 的
  staging 游标与 skip 判定；当前架构下该重复上传不存在。

---

## 4. N5：统一 `--deterministic` / `STRATA_REPEATABLE=1`

### 4.1 Strata 原机制（`0bcab671d`）

- `generate.cpp:4627-4672`：`--deterministic` / `STRATA_DETERMINISTIC=1` / `STRATA_REPEATABLE=1` 统一成一个
  `g_deterministic` + `g_repeatable` 模式：
  - 强制/默认环境（`set_env_var(k, v, overwrite)`）：
    `STRATA_PREFILL_CPU_SHARE=0`（`auto` 也覆盖）、`STRATA_PREFILL_GROUP_GATHER=0`、
    `STRATA_SPEC_FIXED=1`（不覆盖显式值）、`STRATA_ADAPT_OVERLAP=0`、`STRATA_ADAPT_ASYNC=0`、
    `STRATA_ADAPT_FETCH=0`、`STRATA_FS_SLOTS=0`、`STRATA_Q4S_TIER_PCIE=1`；
    `STRATA_KQP_SPILL=1` 与 `STRATA_KQP_SPILL_EXACT=1`（不覆盖显式值）→ `verify.cpp:1630`
    `staging_blobs_ = 64`（`kStagingBlobs` 默认值较小）。
  - `generate.cpp:6013-6024`（旧行号附近）：`--pcie-frac` 未给则 1.0；`adapt_async=0`、`adapt_swaps=0`、
    `adapt_every=0`（显式给出则保留）；`batch>1` 仍可能因到达时序不同而不同。
  - `generate.cpp:6474-6487`：`lookup_max_t > 8 → 8`，`mtp_max_t > 8 → 8`，`spec > 8 → 8`。
  - `generate.cpp:37286-37298`：`req_cpu_experts = drive.d.multi_entries` 的请求内增量，deterministic 下 stderr 打印
    `strata deterministic: request cpu_experts=…`；DONE 遥测带 `cpu_experts=`。
  - `docs/DETERMINISM.md`：按卡型给出 lossless-drafting 承诺表，明确 sm_89 上 MTP/DFlash2 从 T≥3 起 batched
    GEMM 舍入顺序与 T=1 不同，因此 deterministic 的核心目标是 **同一配置/同一卡上单聊天逐 token 可重复**，
    而不是跨卡或跨 T 的位一致。

### 4.2 NInfer 对应路径与当前默认

| Strata N5 项 | NInfer 对应开关/代码（`a91bb9083`） | 当前默认 |
|---|---|---|
| `PREFILL_CPU_SHARE=0` | `NINFER_PREFILL_CPU_SHARE`，`execution/ffn.cpp:3144-3155`（阈值≤0 即 off；:4184-4192、:4319 说明 mask 语义） | 未设 = 0（off） |
| `PREFILL_GROUP_GATHER=0`（驻留相关分组） | 最接近 `NINFER_PREFILL_SEGMENTED`：`ffn.cpp:4172-4192`；`expert_stream.cpp:4734, 4970` | 未设 = off |
| `SPEC_FIXED=1` / 自适应窗口 | `NINFER_MTP_SPEC_COST`（`program/speculative/mtp_cost_window.h:51-54`）；`NINFER_MTP_ADAPTIVE`（`planning/startup.cpp:1639, 1664`）；`decode.cpp:2100` 的 `adaptive`；`NINFER_MTP_SPEC_COST_PROBS` / `_PERSIST` | **Ada sm_89 ≥64 SM 的 MTP 默认由 `model_instance.cpp:6953-6966` 自动设 `NINFER_MTP_SPEC_COST=1`**（实测 262K/C8 54.2→76.5 tok/s） |
| `ADAPT_*` / `FS_SLOTS` 自适应 swap | heat policy：`core/expert_heat_policy.h:25-38`（`enabled=true`、`configured_swaps=192`）、`:131-145`（`NINFER_HEAT_POLICY`）、`:212`（`NINFER_HEAT_SWAP_BUDGET`）；`model_instance.cpp:4339-4340` `heat_path = selection.adaptive && heat_cfg.enabled`；`:5298, 5763, 6471, 6809` 使用点；`/control/state` 的 `swap_budget` 见 `serve/control.cpp:86-92`。另有 `NINFER_EXPERT_PROFILE_ADAPTIVE`（`model_instance.cpp:6452-6493, 6784-6787`） | heat policy **默认开**，swap budget 192 |
| `Q4S_TIER_PCIE=1` / 禁 CPU expert spill | ninfer 无单一 pcie-frac；CPU 计算腿：`NINFER_CPU_PATH_POLICY`（`execution/cpu_path_policy.h:31, 104-108`，默认 off）、`NINFER_CPU_LEG_ACT=on`（`expert_stream.cpp:6043-6048`，默认 off）、`NINFER_KV_CPU_PARTITION`（int8 `host_partial.h:177-190`，`-1`=off）；**真正的 CPU 回退**在 pool+host tier 都不可寻址时由 `ffn.cpp:4285-4307 / 4586 / 5180 / 5879` 的 `split_host_routed_ffn` / `host_routed_ffn` 执行，不能靠 env 关掉 | CPU 腿默认 off；真实未命中回退始终存在 |
| 64 GPU overflow staging slots | 最接近 `NINFER_EXPERT_SPILL_SLOTS`：`expert_stream.cpp:8155-8186` 的每 bank step spill ring；默认 `spill_slots(capacity) = min(8, max(2, capacity/3))`（:1148-1157），受 `capacity/2` 上限；`NINFER_EXPERT_SPILL_PCT` 优先于 `SLOTS`（:8162/8173，且百分比会赢） | 默认 8（按 capacity 可低至 2） |
| verify ≤8 行 | NInfer verify 矩形宽 = `draft_window + 1`（`program/decode.cpp:2753`）；`SpeculativeOptions` 注释 `include/ninfer/types.h:144-149`：MTP 1..5，DFlash/DFlash2 1..15；`product/speculative_options.h:46-56` 校验 ≤15 | 按用户/recipe；DFlash/DFlash2 可到 15（16 行） |
| DFlash2 Tree-16（>8 行） | `NINFER_DF2_TREE16_CAL`（`ops/dflash2/dflash2_tree16.h:45-51`；`pack_drafter.cu:1264`；`draft.cpp:1405-1406`） | 默认 false（opt-in） |
| per-request `cpu_experts` | 无逐请求计数；只有 `ffn.cpp:2964-2966` 的静态 `cpu_half_calls` 每 8 次节流打印 | 无 |

另外：`product/config/schema.cpp:77` 的 `--draft-tokens` 目前没有 `--deterministic` 这类 flag；ninfer 也没有
`NINFER_REPEATABLE` / `NINFER_DETERMINISTIC`。

### 4.3 结论与建议的 opt-in 设计

- **统一开关**：新增 `NINFER_REPEATABLE=1`（可由 `--deterministic` 置位；两者语义相同），默认 OFF。
  读取/解析/覆盖集合在 §6 的 `src/runtime/engine/repeatable_mode.h` 中；当前未接线。
- **环境覆盖**（统一在 `normalize_engine_options()` 里 `apply_controller_recipe_defaults(options)` 之后、
  `model_instance.cpp:3383` 之后立即写入，确保覆盖 recipe 的 `set_env_default`；并早于 Ada SPEC_COST
  自动默认 `model_instance.cpp:6953-6966`，后者只在 env 为空时设置，因此会被强制值挡住）：
  `NINFER_PREFILL_CPU_SHARE=0`、`NINFER_PREFILL_SEGMENTED=0`、`NINFER_MTP_SPEC_COST=0`、
  `NINFER_MTP_ADAPTIVE=0`、`NINFER_MTP_SPEC_COST_PROBS=0`、`NINFER_MTP_SPEC_COST_PERSIST=0`、
  `NINFER_DF2_TREE16_CAL=0`、`NINFER_HEAT_POLICY=0`、`NINFER_HEAT_SWAP_BUDGET=0`、
  `NINFER_EXPERT_PROFILE_ADAPTIVE=0`、`NINFER_CPU_PATH_POLICY=off`、`NINFER_CPU_LEG_ACT=off`、
  `NINFER_KV_CPU_PARTITION=-1`、`NINFER_EXPERT_SPILL_SLOTS=64`。
  这些 env 在 ninfer 中都是“首次使用时读一次”或每次 config 读取；`normalize_engine_options` 在任何
  Program/执行路径之前，所以写入时机有效。头文件里对 `NINFER_EXPERT_SPILL_PCT` 同时设置会赢过 `SLOTS`
  的冲突给出 `expert_spill_pct_present` 标记，建议接线时在 startup log 里警告或由 lead 决定是否清掉。
- **verify 行数裁剪**：`options.speculative.draft_tokens = min(draft_tokens, 7)`；MTP 的 1..5 不变，只有
  DFlash/DFlash2 的 8..15 会被裁到 7（8 行 verify）。树模式（`NINFER_DF2_TREE16_CAL`）强制关。
  注意：Strata 是 `spec`/`lookup-max-t`/`mtp-max-t` 三个选项都裁，ninfer 的采样侧没有 prompt-lookup drafting
  （`SpeculativeBackend` 只有 None/Mtp/DFlash/DFlash2），只有 `draft_tokens` 一个入口。
- **64 overflow slots 的差异必须明说**：Strata 的 64 是 `verify.cpp` 的额外 staging blob，不占驻留专家容量；
  ninfer 的 `NINFER_EXPERT_SPILL_SLOTS` 是每 bank 从同一 resident capacity 里切出的 spill ring（会缩小 hot 区），
  上限 `capacity/2`，且 freeze 模式/纯 SLRU 下 `spill_cap=0`（`expert_stream.cpp:8155-8159`）。把 64 当作
  “verify 宽度≤8 时最坏 8×top_k 的未命中能被设备侧吸收”的近似，而不是严格等价；在小组件/pin 较低的
  recipe 上 64 会被 clamp，且可能降低 decode 命中率。建议先按默认 ring 跑 repeat 测试并用 CPU 回退计数验证；
  若仍有 CPU 回退，再单独开 `NINFER_EXPERT_SPILL_SLOTS=64` 做 A/B，不作为 deterministic 的硬承诺。
- **CPU 回退无法纯靠 env 归零**：`ffn.cpp` 的 split 形式在“pool 无地址且 host tier 也无该 expert”时把 route 交给
  CPU half。要让确定性模式下 `cpu_experts=0`，前提是 host tier 覆盖整个 expert complement（例如
  `NINFER_PREFILL_HOST_FULL=1`，见 `core/controller_recipe.h:585` 的 recipe 默认与 `expert_stream.cpp:4434,
  5675` 的使用）且设备侧有足够地址；否则只能像 Strata 一样在验证里计数并暴露。Strata 的 64 staging +
  `pcie-frac=1` 也是为了让未命中尽量留在 GPU；ninfer 没有同等的 overflow 暂存。
- **per-request `cpu_experts`**：Strata 在单聊天引擎里用 `drive.d.multi_entries` 的请求内差分即可；ninfer 的
  C1..C8 请求可在同一 batch 的同一 kernel 里同时执行，CPU half 是 worker 共享路径。全局原子差分只在
  C1（或隔离的 unit）下精确；要在 C>1 下逐请求归属，需要把计数按 lane/请求携带进执行上下文或回传
  per-lane counter，工作量约 2–4 天。建议第一版先做“C1 确定性门禁”的全局计数并明确标注限制。
- **默认建议**：整体 OFF。接线后的推荐验证：
  1. 默认未设 env/flag：`resolve_repeatable_policy(false, …)` 必须 `active=false`，无 env 改写；
  2. `NINFER_REPEATABLE=1` 下同一 prompt + greedy、fresh start ×2、prefix-cache 命中、反序请求（不同的历史请求）
     逐 token 一致，且 `cpu_experts`（C1 计数版）为 0；
  3. MTP/DFlash/DFlash2 的窗口宽度实际值 ≤8 行；DFlash2 Tree-16 不生效；
  4. 性能对照：关掉 `NINFER_MTP_SPEC_COST` 后 262K/C8 的 decode 会从实测 76.5 回落到 54.2 tok/s 量级
     （见 `model_instance.cpp:6953-6960` 注释），需在文档/启动日志中明示“确定性换速度”；只承诺单聊天可重复，
     不承诺并行聊天可重复（与 Strata 相同）。
- 工作量：env-only + 头文件接线 + 启动日志 + 单测约 2–3 天；`--deterministic` CLI + 0.5–1 天（`schema.cpp:77`
  附近加选项、`options.cpp:446` 附近解析、EngineOptions 增加 bool、`normalize_engine_options` 传入）；
  逐请求 `cpu_experts` 再加 2–4 天。风险：中（性能回归、spill ring 容量 clamp、CPU 回退随驻留变化）。

---

## 5. N7：结构化 start / DONE / BDONE 遥测

### 5.1 Strata 原机制

- 新头文件 `engine/include/strata/program/telemetry_format.hpp`（160 行，纯格式化，无 GPU）：
  - `StartSummary` + `format_start_summary`（`strata start: engine=… file=… win=…/… prompt_fused=… drafter=…
    switches=… vram_free_mib=… slots=opened/planned/total reserve_mib=…(source) kv=format/cells/mode
    experts_ram_gib=… experts_ssd_gib=… pcie_frac=… link_gbps=… cores=…`）；
  - `start_warnings`：opened < 90% planned、opened < 1000 slots、实测 PCIe 链路 < 预期 50%、模型带 draft layer
    却没启用 MTP/DFlash2；
  - `RequestTelemetry` + `format_done_telemetry`：追加 ` drafter=… list=… rounds=… draft_ms=… kv_in_vram=…
    copies_declined=… hit_rate=… [cpu_experts=…]`；
  - `sanitize_token` 把空白替换为 `_`，避免破坏空格分隔解析；`hit_rate_pct` 夹到 0..100。
- `generate.cpp:22741-22795`：start 时组装 `StartSummary` 打印 `strata start:` 与 warnings；
  `:24792-24807` 的 `bdone_telemetry_text`、`:37337-37350` 的 DONE 组装 + `format_done_telemetry`；
  各 BDONE printf 末尾追加该字符串；`bs` slot 增加 `rounds` / `draft_ms` / cache 基线计数；`cpu_experts`
  取请求内 `multi_entries` 增量（:37286-37298）。
- 单测 `engine/tests/program/telemetry_test.cpp`：逐字符断言 4 个 warning、DONE 带/不带 `cpu_experts` 的完整字符串、
  sanitize 与 hit_rate 边界。

### 5.2 NInfer 对应与差异

ninfer **没有** `DONE` / `BDONE` 协议行，也没有可自由追加 `key=value` 的 stderr 结果行；它的运行日志有明确契约
（`docs/maintainer/logging.md`）：

- 运维 pretty 输出（spdlog）只供人读、**不可解析**（logging.md:53-73）；机器测量走独立 typed JSONL / JSON
  writer（:15-17, :118-121）；`engine-startup` 是 typed 事件层级，`Engine-ready` 是合并摘要（logging.md:148-158）。
- 因此 N7 **不能**照搬 Strata 的 `strata start:` / `DONE … drafter=…` 文本并约定解析它；只能把字段映射到现有
  typed 事件，缺的字段加到 typed 结构 + 两个 renderer（pretty + JSONL 都从同一 typed 值取数）。

字段对照（ninfer `a91bb9083`）：

| Strata 字段 | NInfer 现有 | 结论/缺口 |
|---|---|---|
| start: engine/file/win/prompt_fused/drafter/switches | `product/logging/startup_log.cpp:301-320` 只输出 `engine ready \| model \| total \| weights \| CUDA sync`；debug load detail；启动阶段 typed 事件 `StartupPhase`（`include/ninfer/types.h:146-188`）；`/control/state` 的 recipe/staging/heat 观察（`serve/control.cpp:34-145`）；`[plan]` 诊断（`core/tier_plan.h:216-259`、`model_instance.cpp` 的 `[plan]` 行） | 无单一“start summary”汇总行；字段分散在 startup/debug/control。若要加，建议作为 typed startup/observation 字段，而不是新 stderr 文本 |
| start warnings（slots/residency/PCIe/draft layer） | 专家 slot 计划与 `[plan]` 日志、`/control/state` 的 controller/heat/stage 观察、`core/runtime_policy_observation.h`；PCIe 链路探测在 `expert_path_control.h`（`PolicyController::link_gbps`）/`model_instance.cpp` 的 `[plan] transfer leg`；draft layer 检测无统一入口 | 没有等价的标准 warning 集；可在 `/control/state` 增加派生字段或用 typed startup 事件；低优先 |
| DONE/BDONE `drafter` | JSONL `speculative.backend`（`serve/request_log.cpp:336-345` `speculative_json`）；`GenerationMetrics::speculative_backend`（`serve/generation_service.h:47-53`） | 已有 |
| `list`（lookup sizes） | ninfer 无 prompt-lookup drafting backend（`SpeculativeBackend` 无 Lookup） | 不适用 |
| `rounds` | JSONL `speculative.rounds`；throughput JSON `decode_batch.rounds`（`request_log.cpp:784`）；`SpeculativeStats::rounds`（`types.h:1134-1144`） | 已有 |
| `draft_ms` | `GenerationMetrics` 无 draft-only 时间；只有整体 timings/engine timing | 缺；需在 MTP/DFlash draft 路径加计时并加入 `SpeculativeStats`/`GenerationMetrics` + 两个 renderer |
| `kv_in_vram` | 无字段；是否 streamed QSA 由 controller/`NINFER_QSA_STREAMED` 决定；`/control/state` 有部分观察 | 缺；`GenerationMetrics` 增 bool/enum 并从 QSA 层带出 |
| `copies_declined` | 无逐请求对应；专家 host/KV 侧有拒绝/失败统计但不在请求记录里 | 缺；需要定义 ninfer 侧“拒绝的专家搬运”计数来源 |
| `hit_rate` / cache hits/lookups | pretty `cache N (x%, checkpoint)` 由 `prefix_cache_hit_tokens / prompt_tokens` 算（`serve/operational_log.cpp:264-272`）；JSONL 有 `prefix_cache_hit_tokens`、`prefix_reuse_path`（`request_log.cpp:696-698`） | 部分已有；无 `cache_lookups`/`hit_rate` 独立 JSON 字段，可由 hit/prompt 推 |
| `cpu_experts` | 无逐请求计数（见 §4.2；`ffn.cpp:2964-2966` 只有全局节流计数）；`request_record.h` 无字段 | 缺；需新增 counters（C1 全局差分可先做，C>1 归属难） |
| DONE/BDONE 的 `draft_ms`/`rounds` 汇总与 per-slot 归属 | `engine_core.h` 已有 decode round / per-request speculative stats；pretty `req#<id> done` 在 `operational_log.cpp:242-330`（含 speculative drafted/accepted 简述 :323-330）；BDONE 角色由 `request_done` JSONL + 周期 throughput JSON（`:739-810`）承担 | 不新增 BDONE；如需要 per-request 汇总，扩展 `request_done` JSON |

### 5.3 建议

- **不移植** `telemetry_format.hpp` 的文本格式与 BDONE 追加（与 ninfer logging.md 冲突，且会引入第二套可解析文本）。
- 如果运维确实需要这些字段：只在 `request_done` JSONL / pretty renderer 这一条 typed 链路补 `draft_ms`、
  `kv_in_vram`（以及 C1 版 `cpu_experts`）；start summary/warnings 若需要，作为 `/control/state` 或 startup
  typed 事件字段，不做 stderr 文本。
- 工作量：已有字段 0；补 2–3 个缺失字段（计时 + 结构 + renderer + `tests/test_request_log.cpp`/`test_pretty_logging.cpp`
  更新）约 2–3 天；风险低，默认行为不变（只增字段）。
- Strata `telemetry_format.hpp` 的纯函数思路可借鉴（如 `sanitize_token`、hit_rate 夹取），但不需要以新文件落库。

---

## 6. 本次新增代码（独立新文件，未接线、未编译）

1. `src/runtime/engine/repeatable_mode.h`（新）：
   - 纯头文件（仅标准库，C++17 可用；MSVC `/W4` 下对 `std::getenv` 的 C4996 做了局部抑制）；
   - `kRepeatableMaxVerifyRows = 8`、`kRepeatableMaxDraftTokens = 7`、`kRepeatableOverflowSlots = 64`；
   - `RepeatablePolicy resolve_repeatable_policy(bool deterministic_flag, uint32_t requested_draft_tokens,
     RepeatableEnvLookup lookup = nullptr, void* context = nullptr)`：读取 `NINFER_REPEATABLE`（可注入 fake env），
     默认 OFF 时 `active=false`、`overrides` 为空、`draft_tokens` 原样返回；
   - `apply_repeatable_overrides(policy)`：Windows `_putenv_s` / POSIX `setenv(...,1)` 覆盖写，返回写入数；
     `policy.active=false` 时什么都不写；
   - `expert_spill_pct_present` 暴露 `NINFER_EXPERT_SPILL_PCT` 与 64-slot 覆盖的冲突。
   - 头文件注释内写明 Strata→ninfer 的逐项映射与源行号、以及未接线状态。
2. `tests/runtime/test_repeatable_mode.cpp`（新，独立 host 测试）：
   - 覆盖：默认 OFF 不改任何东西、`NINFER_REPEATABLE=1` 打开并列出 14 个覆盖、15 drafts→7 与 8→7 的
     verify 行裁剪、MTP 5 不变、flag 对 env=0 的优先、env 解析边界（空/0/off/OFF/false/no/1/on/true/yes/auto/空白）、
     `NINFER_EXPERT_SPILL_PCT` 冲突上报。
   - 未写入 `tests/cmake/RuntimeTests.cmake`（不改现有构建文件）。接线时只需加：

     ```cmake
     ninfer_add_test(ninfer_repeatable_mode_test
       SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_repeatable_mode.cpp")
     ```

   - 手工 host 编译示例（**本次未执行**，仅供 lead 复核）：
     `cl /nologo /std:c++20 /EHsc /W4 /I src tests\runtime\test_repeatable_mode.cpp`
     或 `g++ -std=c++17 -Wall -Wextra -Isrc tests/runtime/test_repeatable_mode.cpp -o repeatable_mode_test`。

**N5 接线清单（供 lead 实施，未改任何现有文件）：**

1. `src/runtime/engine/model_instance.cpp`：`EngineOptions` 增加 `bool deterministic_requested = false`
   （或由 product 层把 `--deterministic` 转成 env `NINFER_REPEATABLE=1`；env-only 可省这一步），在
   `normalize_engine_options()` 的 `apply_controller_recipe_defaults(options);`（`a91bb9083:3383`）之后插入：

   ```cpp
   const auto repeatable = ninfer::runtime::resolve_repeatable_policy(
       options.deterministic_requested, options.speculative.draft_tokens);
   if (repeatable.active) {
       (void)ninfer::runtime::apply_repeatable_overrides(repeatable);
       options.speculative.draft_tokens = repeatable.draft_tokens;
   }
   ```

   此处早于 Ada `NINFER_MTP_SPEC_COST=1` 自动默认（`model_instance.cpp:6953-6966`）——后者只在 env 为空时
   设置，强制值会挡住；也早于 Program 构造与任何 static 一次读（ffn.cpp/prefill share、cpu_path_policy、
   expert_stream 的 CPU_LEG_ACT 等）。
2. `src/product/config/schema.cpp:77` 附近 / `options.cpp:446` 附近：如需 `--deterministic` CLI，新增 bool 字段
   并解析进 `EngineOptions::deterministic_requested`；serve 选项同步（`RequestOptions`/`ServeOptions` 不需要，
   这是启动期策略）。
3. 启动日志（可选）：在 `normalize_engine_options` 或 startup 阶段用 product logger 打一行“repeatable mode ON”
   摘要（列出被强制的 env 与裁剪后的 draft_tokens），不要用可解析文本约定；如 `expert_spill_pct_present`
   为真则提示 `NINFER_EXPERT_SPILL_PCT` 会盖过 64-slot。
4. per-request `cpu_experts`：`ffn.cpp:745 host_routed_ffn`、`:2835 split_host_routed_ffn`（或调用点 :4586/
   :5180/:5879）增加计数；`RequestRecord`（`runtime/engine/request_record.h`）在准入/结束时记录基线差值；
   C1 下全局原子即可，C>1 需按 lane/请求归属（另算 2–4 天）。DONE/遥测侧按 §5 加 typed JSON 字段。

## 7. 验证计划

- 新增头文件/测试：按 §6 命令单独编译运行 `test_repeatable_mode`；接入 `RuntimeTests.cmake` 后跑 ctest 名
  `ninfer_repeatable_mode_test`。本次未运行。
- N5 接线后（lead/verifier GPU）：
  - 默认环境不设任何新 env：启动日志/`/control/state` 的 heat/adaptive 状态与当前 `a91bb9083` 一致，输出逐 token
    与基线一致（证明默认 OFF 无影响）。
  - `NINFER_REPEATABLE=1`：单聊天 greedy，fresh start ×2、prefix-cache 命中、反序请求（先跑其它分支请求）输出一致；
    24-id gate/PPL 不劣化；`cpu_experts`（C1）为 0；确认 verify 宽 ≤8、DFlash2 Tree 关闭、MTP_SPEC_COST/HEAT 关闭
    生效（日志或 `/control/state`）。
  - 记录性能代价（尤其 Ada MTP SPEC_COST 关闭后的 262K/C8 decode）并写进确定性文档；不把单聊天承诺外推到
    并行聊天。
- S2 opt-in（如实现）：OpenAI Chat 请求 `system+tools + user` 在 env 开/关下 `context_cache.opportunities`
  是否含 leading 边界；C1 第二轮不同 user 前缀命中；C2/C4/C8 merged prefill TTFT/吞吐对照；`mode=explicit`
  仍不自动保存。默认保持 OFF。
- S1：不改代码，无需回归；若后续做 profile，只读记录 262K/C1 checkpoint detach/import 的耗时与
  `LocalQsaStreamSidecar` 字节量（`pause.cpp:64-90`）。
- N7：不移植文本，无回归；若补 typed 字段，更新 `tests/test_request_log.cpp`/`tests/test_pretty_logging.cpp`
  的期望字段并跑对应 ctest。

## 8. 后续建议（按优先级）

1. **N5（推荐下一轮做）**：把 §6 的 `repeatable_mode.h` 按接线清单接入 `normalize_engine_options`（先 env-only，
   默认 OFF），加 C1 `cpu_experts` 计数与 repeat harness；之后再决定是否加 `--deterministic` CLI 和 C>1 归属。
   这是本提交最自包含、收益（可验证的确定性承诺）最明确的一项。
2. **S2（条件做）**：仅当线上有“共享 system+tools、user 不同”的 OpenAI 长会话且 root checkpoint 命中不足时，
   加 opt-in leading-instruction marker 并测 merged-prefill TTFT。
3. **N7（按需）**：不要搬文本格式；若 operator 需要诊断，补 typed JSONL 的 `draft_ms` / `kv_in_vram` /
   C1 `cpu_experts`。
4. **S1-b（不排期）**：先 profile checkpoint detach/import；真要做是跨 lane/continuation 的大改，另立任务。
5. **S5**：不适用，无动作。

## 附：证据与复核命令

- Strata diff：
  - `git -C <strata> show 0bcab671d --stat`（19 files，+1618/−146）
  - `git show 0bcab671d -- engine/src/prefill/prefill.cpp`
  - `git show 0bcab671d -- engine/src/core/conversation_snapshot.cpp`
  - `git show 0bcab671d -- engine/src/program/generate.cpp`（S1 Part 2、S2 root、N5 env/clamp、N7 formatter 调用）
  - `git show 0bcab671d:engine/include/strata/program/telemetry_format.hpp`
  - `git show 0bcab671d:engine/tests/program/telemetry_test.cpp`
  - `git show 0bcab671d:docs/DETERMINISM.md`
- NInfer（按 `a91bb9083`）：
  - `git show a91bb9083:src/models/common/text_arch/frontend/frontend.cpp`（:394-401、:512-525、:731-739）
  - `git show a91bb9083:src/serve/openai_common.cpp`（:129-179）、`src/serve/anthropic_messages_request.cpp:969`
  - `git show a91bb9083:src/models/common/text_arch/program/planning/request_plan.cpp`（:213-288）
  - `git show a91bb9083:src/models/qwen3_8_flash/execution/qsa_layer.cpp`（:577-580、:633-636、:699-702、:892、:912-932）
  - `git show a91bb9083:src/ops/softmax_attention/qsa/prepare_cache.cuh`（:355-358）、`kv_stream.cu:504-559`、
    `kv_stream_host_tier.cpp:65-90, 177-254`
  - `git show a91bb9083:src/models/common/text_arch/program/transactions/pause.cpp`（:19-95、:242-315）、
    `commit.cpp:540`
  - `git show a91bb9083:src/runtime/engine/model_instance.cpp`（:3041、:3203、:3383、:4339-4340、:6953-6966）、
    `src/core/expert_heat_policy.h:25-38, 131-145, 212`、`src/models/common/text_arch/execution/ffn.cpp:2964,
    3144-3155, 4172-4192, 4285-4307`、`expert_stream.cpp:1148-1157, 6043-6048, 8155-8186`
  - `git show a91bb9083:src/models/common/text_arch/program/decode.cpp:2753`、`startup.cpp:1639-1690`、
    `speculative/mtp_cost_window.h:51-60`、`include/ninfer/types.h:144-149, 743-764, 1134-1144`
  - `git show a91bb9083:src/serve/request_log.cpp:336-345, 686-726, 784`、
    `src/serve/operational_log.cpp:242-330`、`src/product/logging/startup_log.cpp:301-320`、
    `docs/maintainer/logging.md`、`docs/maintainer/resource-scheduling-and-context-cache.md`、
    `docs/maintainer/qsa-1m-host-tier-architecture.md`、`docs/maintainer/kv-spill-legacy-three-tier-2026-12-31.md`
