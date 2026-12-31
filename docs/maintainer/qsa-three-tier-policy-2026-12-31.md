# QSA 三层策略（direct/demand、预算内 slots/window、A7 分层回退）— task-28

- **task-42 更新（2026-12-31）**：本文件 §3.2 的 Layer 2 pageable-window 设计与 §3.3 的 Layer 3 Program
  重规划设计随后续 task-42 落地：实现与 `model_instance.cpp` 精确 patch 见
  `docs/maintainer/qsa-a7-layer2-layer3-pageable-replan-2026-12-31.md`；本文件其余结论仍适用。
- 日期：2026-12-31。工作树 `H:\TeleAgentWorks\ninfer-4090-port\ninfer`，HEAD `27f7ba00d`（工作树含
  其他 task 的未提交改动；本任务只改本文件 §6 列出的文件）。
- 依据：`docs/maintainer/three-tier-memory-design-2026-12-31.md` §3.1（QSA 关键策略）与 §4（统一预算
  求解器）。前置：task-9（INT8 NO-GO，§4.0 记录于 qsa-rk4v4-int8 plan 文档）、task-22（A3 分块 + A7
  device-resident；本任务把它改为三层策略）。
- 未运行构建/GPU、未提交、未改 `model_instance.cpp` / `controller_recipe.h` / `build-win` /
  `release` / live。4 个 host 测试用独立 g++ 编译运行通过（§5）；`qsa_layer.cpp`、
  `qsa_stream_runtime.cpp` 通过 g++ `-fsyntax-only`。

## 0. 结论速览

| 项 | 实现 | 状态 |
|---|---|---|
| direct 资格 | 仅 `pinned window 覆盖 visible 前缀` 且 `union_bound ≤ n_slots` 时 direct；否则默认 demand 分组路径。`qsa_tier_policy.h:82 qsa_decide_direct`；`qsa_layer.cpp:467` | **已实现**（默认规则，替换 opt-in guard） |
| 正常路径禁 slot<0 UVA fallback | direct 被拒 → demand 分组 resolve+upload（所有块进 device slots）；captured width-1 decode 保留 direct 例外（demand 不能在捕获内 host sync），未解析块仍只走 `SAFE_HOST_FALLBACK` 正确性兜底并计数 | **已实现**（捕获例外见 §7） |
| A3 保留 opt-in | `NINFER_QSA_OVERFLOW_CHUNK=1` 才允许 direct + chunk 循环；默认不再 chunk（避免 878 vs 1613 退化） | **已实现**（`qsa_tier_policy.h:109-126`） |
| n_slots/window 预算内自动选择 | `qsa_plan_stream_residency`：n_slots 显式 env 优先，否则在历史 32768 下限之上按 VRAM 预算向 visible demand 提升；window 显式 env 优先，auto/stable 沿用 `qsa_host_tier_window_cap(mode)`，performance 在显式 pinned 预算内可提高 | **已实现**（`qsa_stream_runtime.cpp:293-359`），budget 由 env / cudaMemGetInfo 推导；task-33 TierBudgetPlan 可直接注入预算（§2.3） |
| A7 分层回退 | ① 缩 window：阶梯 262144→…→**4096**（新增 16384/8192/4096，floor `kQsaTierWindowFloorBlocks=4096`）；② pageable/file host tier：backing 已是 file/pageable（≥512MiB 默认 file mapping），**无 pinned 的 pageable window 模式未实现**（§3.2 给设计）；③ Program 重规划非 streamed paged KV：**仅给 model_instance 精确 patch 设计**（§3.4）；全 VRAM device-resident 仅在 `free ≥ needed + reserve(默认1300MiB)` 时允许，`NINFER_QSA_DEVICE_RESIDENT=1` 可强制、`=0` 禁止自动 | ①③④ 已实现/已设计；②为设计缺口 |
| 计数/日志 | `qsa_tier_stats.h`：direct/chunked/demand/demand_window_hits/demand_overflows/demand_groups/device_resident/host_pool/slot_misses/fallback_passes；`[qsa-tier-plan]`、`[qsa-route]`、`[qsa-tier]`、`[qsa-chunk]`、`[qsa-fallback]`、`[qsa-tier-stats]`、`[qsa-time-sum]` | **已实现**（§4） |
| task-29 hook | `qsa_mix(..., bool state_only = false)`：prepare+tail_extract+KV dumps 后收尾 timer early return（`qsa_layer.cpp:206-207,737-772`）；`NINFER_QSA_KV_DUMP` 的 main_key/main_value/\*_scale/index_key（非 streamed）+ tail_keys 保留 | **已实现**（按 prefill-opt 约定） |

## 1. direct 资格与 demand 默认（§3.1 第一/三条）

- 纯规则 `qsa_tier_policy.h`：
  - `qsa_stream_read_cap(selected_blocks) = selected_blocks + 1`（每 query 选中 ids + partial tail 的
    精确读集上界，与 `kv_stream.cu:101-133`、`kv_stream_demand_plan.h` 一致）。
  - `qsa_stream_union_bound(batch,width,visible_blocks,selected_blocks) = min(batch*width*read_cap,
    batch*visible_blocks)`：整个 resolve+GQA pass 的选中块并集上界。
  - `qsa_decide_direct(inputs)`：`window_covers_prefix && !NINFER_QSA_NO_TIER_WINDOW_DIRECT &&
    union_bound ≤ n_slots` → direct (`reason=ok`)；否则 `union_over_slots` /
    `window_not_covered` / `direct_disabled` → **由调用方走 demand 路径**。`window_covers_prefix`
    仍由原 `conservative`（`total_rows ≤ window`、`visible_blocks ≤ window/total_rows`）提供。
  - `NINFER_QSA_OVERFLOW_CHUNK=1`：union_bound > n_slots 但 `kv_chunk = n_slots/(cap+2) ≥ 1` 且
    `kv_chunk * read_cap ≤ n_slots` 时重新允许 direct 并标记 `chunked`（`kv_chunk` 行/块）→ 走 A3
    chunk 循环；否则 `no_safe_chunk` 仍走 demand。旧 `NINFER_QSA_TIER_DIRECT_GUARD` 语义被新默认
    规则覆盖（新规则对 width==1 也生效，严格不弱于旧 guard），env 不再需要，recipe 里保留无害。
  - `capture_decode = window_capture() && width == 1`：捕获内不能 host sync，捕获 decode 在
    union>slots 时保留旧 direct 例外（`reason=capture_decode`），并由计数/`SAFE_HOST_FALLBACK` 兜底。
- `qsa_layer.cpp` 接入：prepare 阶段的 tiered 分支构造 `QsaDirectInputs` 并调用
  `qsa_decide_direct`（`:452-482`）；`direct_allowed` 决定 prepare 是 "pin 可见前缀 + 写 mapped
  window"（direct）还是"按写入块 pin + paged window"（demand 风格 prepare）。随后 GQA 阶段：
  `tier_window_direct` 且 single → direct 单次 resolve+upload+GQA；`direct_decision.chunked`（仅
  `NINFER_QSA_OVERFLOW_CHUNK=1`）→ A3 chunk 循环；否则进入已有 demand 分支
  （`kv_stream_resolve_qsa_serial` 整矩形 → `kv_stream_upload_missed_batch_or_overflow`，overflow 则
  `KvStreamDemandGroupSizer` 分组/减半重试，每组 resolve+upload+GQA）。
- 262K bench 含义（n_slots=32768、select=512、C1 chunk 4096）：C1 262K 深 chunk 的 union_bound =
  visible_blocks（≤65536）> 32768 → 默认路由 demand（不再 266ms host UVA）；若预算把 n_slots 提到
  ≥65536 → direct `ok`（零 miss 的 12.26ms/layer 路径）；C8 262K（batch=8）union_bound 至少
  8*visible_blocks → 即使 65536 slots 也走 demand + window（§3.1 "C8 大上下文走 demand+window"）。
  decode C8 union=4104：n_slots≥4104 时 direct；4096 slots 时默认 demand（旧代码可 overflow 到 UVA），
  捕获 decode 例外保留。

## 2. n_slots / window 自动选择（§3.1 第二条、§4.2）

### 2.1 纯函数 `qsa_plan_stream_residency(inputs)`（`qsa_tier_policy.h:171`）

输入：`n_blocks, blocks_per_row, block_bytes, layers, mode(Auto/Stable/Performance),
explicit_slots, explicit_window, mode_window_cap, vram_budget_bytes, pinned_budget_bytes,
historical_default_slots(32768)`。输出：`slots, window_blocks, visible_need, slots_bytes,
window_bytes, slots_cover_visible, slots_source, window_source`。

- `visible_need = min(n_blocks, blocks_per_row)`（一整行 max_context 的可见块数）。
- **slots**：显式 `NINFER_QSA_STREAM_SLOTS` 优先（clamp 到 n_blocks，source=explicit）；否则
  `chosen = max(历史 32768 下限, min(预算块数, visible_need))`，其中 `预算块数 =
  vram_budget_bytes / (block_bytes*layers)`：预算只在 32768 之上提升（不降默认），最高到 visible_need
  （source=vram_budget；未提升时 default）。`slots_bytes = slots*block_bytes*layers`。
- **window**：显式 `NINFER_QSA_HOST_TIER_WINDOW` 优先（explicit）；否则 mode cap =
  `min(n_blocks, qsa_host_tier_window_cap(controller_mode, n_blocks))`（auto/stable 沿用
  `controller_mode.h` 的 131072/32768 策略）；**performance** 且给了 `pinned_budget_bytes` 时
  `window = min(n_blocks, max(mode_cap, pinned_budget/(block_bytes*layers)))`（source=pinned_budget），
  可在剩余 pinned 预算内提高。auto/stable 不受 pinned 预算上调。
- `qsa_device_resident_fits(needed, free, reserve)`：`free ≥ needed + reserve`（无溢出）。

### 2.2 `QsaStreamRuntime` 接入（`qsa_stream_runtime.cpp:293-359`）

- 解析 mode：controller_mode() → Auto/Stable/Performance。
- 预算来源（显式 env 优先；task-33 可直接传）：
  - `NINFER_QSA_SLOT_BUDGET_MIB`：所有层 device slots 的显式 VRAM 预算；未设时用
    `cudaMemGetInfo` free − (`NINFER_QSA_TIER_RESERVE_MIB` 默认 1300 + 1024 MiB auto-KV headroom)
    作为自动预算；free 为 0/失败则预算 0（不提升，保持历史 32768）。
  - `NINFER_QSA_PINNED_BUDGET_MIB`：performance 提高 window 的显式 pinned 预算（未设 0 = 不提）。
  - `NINFER_QSA_TIER_RESERVE_MIB`：reserve 带，默认 1300 MiB（也用于 device-resident fit 检查）。
  - `NINFER_QSA_STREAM_SLOTS` / `NINFER_QSA_HOST_TIER_WINDOW` 显式优先（行为不变，非法值仍抛）。
- 输出启动日志（总打印）：
  `[qsa-tier-plan] mode=... slots=... slots_source=explicit|vram_budget|default slots_mib=...
  visible_need_blocks=... slots_cover_visible=0|1 window=... window_source=explicit|mode_cap|
  pinned_budget window_mib=... vram_budget_mib=... pinned_budget_mib=... reserve_mib=...
  demand_expected=0|1`（`demand_expected=1` 表示宽 prefill 将按并集走 demand 路径）。
- 与原行为差异：默认（无 env、无可用 free 预算）slots/window 与旧版完全一致；仅当 `free − 2300MiB`
  足够提升 slots 时才会升到 visible_need（例如 bench 场景 free 足够则 262K C1 自动变
  `slots=65536 source=vram_budget` → direct；live 262K/C8 留给 demand+window，或由 recipe 显式
  `NINFER_QSA_STREAM_SLOTS` 决定）。task-33 `TierBudgetPlan` 落地后应把求解出的 QSA slots/window 预算
  通过上述两个 env（或直接调用 `qsa_plan_stream_residency` 传入 inputs）接入，取代 cudaMemGetInfo
  临时推导。

## 3. A7 分层回退（§3.1 第四条）

### 3.1 已实现：缩 pinned window → 全 VRAM 仅预算允许

- 缩小阶梯扩展：`next_tier_window` 由 `262144,131072,65536,32768` 扩为再加 `16384,8192,4096`；
  最小 floor `kQsaTierWindowFloorBlocks = 4096`（`qsa_tier_policy.h:38`）。构造失败为
  `KvStreamHostPinRefused` 时先逐级减半并打印
  `[qsa-stream] host-tier window=... failed on layer=...; retrying with window=...`；4096 仍失败才进入
  下一层。4096 blocks × 2176B × 10 层 ≈ 85 MiB pinned（slot table 另计），比原 32768 floor 的 ~680 MiB
  显著缩小 pinned 需求；backing 本来就是 pageable/file（≥512MiB 默认 `NINFER_QSA_HOST_TIER_FILE`
  文件映射，小 backing 为 malloc），属于"pageable/file-backed host tier"的 backing 部分。
- 全 VRAM device-resident 回退的 VRAM 预算门（`qsa_stream_runtime.cpp:430-465`）：
  `needed = layers*n_blocks*block_bytes`（`kv_stream_device_resident_bytes`）；自动重试要求
  `qsa_device_resident_fits(needed, cudaMemGetInfo.free, tier_reserve_bytes)`，否则**不**重建，抛出
  `QSA stream runtime: host pin refused (...); device-resident KV needs X MiB + 1300 MiB reserve,
  free Y MiB; all-VRAM fallback denied (...). Use the demand+window host tier, or replan to
  non-streamed paged KV (host KV + SSD spill) at the Program planning layer`。
  - C1-like 262K（2 table rows）：131072 blocks ×2176×10 ≈ **2720 MiB**；需要 free ≥ 4020 MiB
    （即需先腾 EC/降低 EC；真实 4090 场景 EC 16000MiB 时 free 通常 < 1300 MiB → 自动回退会被拒绝）。
  - C8-like 262K（16 table rows）：1048576 blocks ×2176×10 ≈ **21760 MiB** + 1300 reserve > 24GB 卡的
    实际 free（~20GiB）→ 明确不可行，自动回退拒绝，走错误/重规划层。
  - `NINFER_QSA_DEVICE_RESIDENT=1/true/on/force`：强制从构造起 device-resident（不经预算门，显式
    operator override；分配失败会显示 OOM/合并错误）。
  - `NINFER_QSA_DEVICE_RESIDENT=0/false/off/no`：禁止自动 device-resident 重试（显示
    `disabled by NINFER_QSA_DEVICE_RESIDENT=0`）。
  - `NINFER_QSA_HOST_PIN_FALLBACK=0`：禁止 pin 拒绝后的自动回退（只保留窗口减半与报错）；显式
    `NINFER_QSA_STREAM_SLOTS`/`NINFER_QSA_HOST_TIER_WINDOW` 时自动回退仍被抑制（§3.3 task-22 规则
    不变）。

### 3.2 缺口：无 pinned 的 pageable window host tier（设计，未实现）

ninfer 现行 `KvStreamHostTier` 把 window 与 slot table 都放在 `cudaHostAllocMapped` 上，GPU 直接
读写（prepare 写 mapped window、upload kernel 读 mapped window、GQA fallback 读 mapped window）。
pin 被拒时除了缩小 window 没有"纯 pageable/file window"模式。设计（下一步，~150–200 行，风险中）：

1. `KvStreamHostTier` 增 `bool pageable_window_`：window_host_ = `malloc(window_bytes)`（pageable），
   另分配 `window_mirror_` = `cudaMalloc(window_bytes)` 作为 `window_device_base()`；slot table 同理
   （host malloc + device mirror，`publish_mapping()` 做 H2D 拷贝）。
2. 写路径：`pin_block/pin_blocks` 在 CPU 拷贝 backing→window_host 后 enqueue H2D
   window_host→mirror（`pin_blocks(stream)` 用 stream 异步；`pin_block` 同步），再让 upload kernel
   从 mirror 读；prepare 仍写 `window_device_base()`（mirror）。
3. 读/回写路径：`release_slot`/`flush_block`/`flush_all`/`drop_window_mappings`/`resize_window`
   在读取 window 前须先 D2H mirror→window_host（在这些点 GPU 已由 window-release event 等待/空闲
   契约保证完成）；resize 重建 host+mirror 并回灌 retained slots。
4. `KvStreamDeviceState` 的 ctl/miss 数组目前也 mapped pinned；pageable 模式需 device-only 控制块 +
   host-driven upload 前显式 D2H（或保留小规模 mapped 分配，仅允许其 pin 成功）。
5. 该模式只用于 pin 拒绝后的第二层降级与性能退化场景，默认不启用；本轮未实现，原因是 D2H/H2D 同步点
   多、会触碰 host tier 热路径与 capture 契约，建议在 task-33 的 TierBudgetPlan 给出 pinned 预算后
   再评估是否值得（若缩到 4096 window 已能让 pinned 分配成功，则很少需要）。

### 3.3 层 3：Program 重规划为非 streamed paged KV — 给 model_instance 的精确 patch 设计（本任务不改）

目标：当 streamed QSA 运行时构造发生 `KvStreamHostPinRefused` 且窗口减半/回退都不行、device-resident
预算也不允许时，不 abort，而是把 Program 重规划为**非 streamed paged KV**（`NINFER_QSA_STREAMED=0`
语义：legacy paged KV VRAM + `HostKVExtentStore`/`KVSpillFile` 的 host KV + SSD spill），符合 §3.1
"不是无条件全 VRAM KV"。现状：streamed 决策在 `model_instance.cpp`（`qsa_streamed_enabled(
controller_mode, max_context)` + `NINFER_QSA_STREAMED`）与 Program/`QsaCacheLayout` 规划时固化；
`PagedKVCache` 构造（`state/decoder_state.cpp:252`）才 `make_unique<QsaStreamRuntime>`，此处失败时
Program 已按 streamed 布局分配（paged main KV 只剩 dummy 平面），因此**层 3 必须在 Program 规划层
重试**，不能在 `QsaStreamRuntime` 内部完成。建议 patch（属 `model_instance.cpp`，本任务禁止修改，
交 lead / wddm-pin task-33 实施）：

1. 在 model_instance 构建 Program/`QsaCacheLayout` 的流式决策点（`model_instance.cpp:6202` 附近 set
   `NINFER_QSA_HOST_TIER=1` 之后、`:7501` 读取之前）记录是否**显式**设置 `NINFER_QSA_STREAMED`/
   `NINFER_QSA_HOST_TIER`（显式 operator env 优先，不自动改写）。
2. 用一个失败原因分类收口：把 `QsaStreamRuntime` 构造的 `KvStreamHostPinRefused`（或带
   `all-VRAM fallback denied` 的 `runtime_error`）向上包装成 typed error（例如
   `ProgramPlanError{reason=ram_pin_refused}`），不要直接 terminate；捕获点在规划 streamed 布局之后、
   设备分配之前（若已有半成品 PagedKVCache/decoder state，先释放其 QSA runtime 与相关 buffer）。
3. 自动重试一次：以内部标志 `force_non_streamed = true`（等价 `NINFER_QSA_STREAMED=0`，但仅本次进程
   规划、不覆盖 operator env）重新走同一规划：`qsa_streamed_enabled` 返回 false → Program 分配 legacy
   paged KV + host KV + spill 布局；重算预算（task-33 `TierBudgetPlan` 需重新求解：paged KV device
   resident cap 1 lane max_context、host KV 预算 `later_host_bytes`、SSD spill 目标），并在 `[tier-plan]`
   输出 `fallbacks=[ram_pin_refused->non_streamed_paged_kv]` 原因码。
4. 可行性门：重规划前估算 paged KV VRAM（C8/262K/2kv/rk4v4 ≈ 11.4 GiB，C1 ≈ 1.4 GiB）是否满足
   `total − fixed − EC − state − reserve`；C8 放不下则不要盲目重试，直接报原 pin 错误 + 重规划不可行
   原因（明确文本），由 operator 选 `NINFER_QSA_HOST_TIER=0` / 降低 EC / 缩小上下文。
5. 显式 operator env：`NINFER_QSA_STREAMED=1` 或 `NINFER_QSA_DEVICE_RESIDENT=1` 显式要求 streamed/
   device-resident 时不自动重规划，直接报错（"显式 operator env 优先"）；`NINFER_QSA_HOST_PIN_FALLBACK=0`
   同样禁止自动重规划。
6. 重试成功后需保证所有已生成的 graph/cache 句柄按新布局重建（现有 Program rebuild 路径），并在日志
   打印 `[qsa-stream] pinned host tier refused -> replanned non-streamed paged KV`。

## 4. 计数 / 日志 / env 速查

`qsa_tier_stats.h`（host-only atomics，always on；`qsa_tier_stats_tick()` 每层 pass 调一次）：
`direct_passes, chunked_passes, demand_passes, demand_window_hits, demand_overflows,
demand_groups, device_resident_passes, host_pool_passes, slot_misses, fallback_passes, layer_passes`。
- slot_misses/fallback_passes：在 `NINFER_QSA_FALLBACK_PROBE=1` 的 `[qsa-fallback] slot_misses=`
  读出后累加（`sparse_gqa_launch.cu`）；精确值需要 probe（每 GQA 一次 H2D 读+sync，仅诊断）。
- 日志：
  - `[qsa-tier-plan]`（启动一次，§2.2）。
  - `[qsa-tier] route=demand width=... union_bound=... n_slots=... reason=union_over_slots|...`（首次
    被降级到 demand，`qsa_layer.cpp`；不依赖 env，默认最多一次）。
  - `[qsa-route]`（`NINFER_QSA_TIER_EVENTS=1`，前 512 pass）：`layer width batch n_slots
    visible_blocks union_bound route=direct|direct-capture|direct-chunked|demand|demand-split|
    device-resident|host-pool[ -chunked ] direct_ok reason device_resident window`。
  - `[qsa-chunk]`（`NINFER_QSA_TIER_EVENTS=1`，A3 opt-in 时前 64 条）。
  - `[qsa-tier-stats]`（`NINFER_QSA_TIER_STATS=1`，每 64 层 pass 一条累计行）。
  - `[qsa-time-sum] calls=N total_ms=... avg_ms=...`（`NINFER_QSA_TIME=1`，每 256 次 GQA launch）。
- env 总表：`NINFER_QSA_OVERFLOW_CHUNK`（A3 opt-in，默认 off）；`NINFER_QSA_SLOT_BUDGET_MIB`；
  `NINFER_QSA_PINNED_BUDGET_MIB`；`NINFER_QSA_TIER_RESERVE_MIB`（默认 1300）；`NINFER_QSA_STREAM_SLOTS`
  / `NINFER_QSA_HOST_TIER_WINDOW`（显式优先）；`NINFER_QSA_TIER_DIRECT_GUARD`（已冗余，可留）；
  `NINFER_QSA_NO_TIER_WINDOW_DIRECT`；`NINFER_QSA_DEVICE_RESIDENT`（1 强制/0 禁止自动）；
  `NINFER_QSA_HOST_PIN_FALLBACK`（0 禁止自动回退）；`NINFER_QSA_TIER_EVENTS` / `NINFER_QSA_TIER_STATS`
  / `NINFER_QSA_FALLBACK_PROBE` / `NINFER_QSA_TIME`。`NINFER_QSA_SAFE_HOST_FALLBACK=1`（recipe 默认）
  仍是 slot<0 host window 读取的正确性兜底（映射 host_slot_table），正常路径应计数为 0。

## 5. 测试

### 5.1 已运行（host，独立 g++，不入库）

```
test_qsa_tier_policy            -> OK qsa_tier_policy (direct eligibility + demand routing, A3 chunk
                                   opt-in, budget slots/window, C1 262K device-resident fits / C8 262K denied)
test_qsa_kv_stream_pin_fallback -> OK ... DEVICE_RESIDENT forces ... C1 262K=2720.0 MiB C8 262K=21760.0 MiB
test_qsa_kv_stream_chunk_plan   -> OK ... 32768/512 -> 63 rows, 4096 rows -> 66 chunks, threshold 131072 tokens
test_qsa_rk4v4_i8               -> OK（未改，回归）
g++ -fsyntax-only qsa_layer.cpp / qsa_stream_runtime.cpp -> exit 0
```

`test_qsa_tier_policy.cpp`（新，注册 `ninfer_qsa_tier_policy_test`）覆盖：union bound（C1 262K、
C8 262K、C8 decode 4104）；direct ok / window_not_covered / direct_disabled / union_over_slots /
overflow_chunk (kv_chunk=63、chunk bound≤pool) / no_safe_chunk / capture_decode；C8 262K 65536 slots
仍 demand；residency 默认/预算提升/预算不降默认/显式优先/perf pinned 提升/auto 忽略 pinned/C8 slots
cap；device-resident fits（C1 262K ± reserve、20GiB free 拒绝 C8 21.8GiB）；counters smoke。
`test_qsa_kv_stream_pin_fallback.cpp` 增补 `device_resident_disabled`（0/false/off/no）断言。

### 5.2 待 lead 构建/验证

1. 编译 qsa 新头 + `qsa_layer.cpp` + `qsa_stream_runtime.cpp` + `sparse_gqa_launch.cu` +
   `kv_stream_pin_fallback.h` 改动；运行 `ninfer_qsa_tier_policy_test`、`ninfer_qsa_kv_stream_pin_fallback_test`、
   `ninfer_qsa_kv_stream_chunk_plan_test`。
2. 回归 GPU：`ninfer_qsa_streamed_gqa_test`（bit-identical 参考臂）、`ninfer_qsa_streamed_layer_test`、
   `ninfer_qsa_sparse_gqa_plan_test`、`tests/models/qwen3_8_flash/test_qsa_stream_runtime_resize.cpp`
   （含 device-resident 臂）。行为变化：默认下宽 pass 在 union>slots 时改走 demand（结果不变，路径不同），
   direct-eligible pass 保持原样；需要确认 qsa_layer 相关 GPU 测试在默认环境下通过。
3. 262K bench（见 §6）。

## 6. lead 的 262K bench 命令（q4native / rk4v4 / --no-cuda-graph；不改 recipe 默认）

共同诊断 env：`NINFER_QSA_TIME=1 NINFER_QSA_TIER_EVENTS=1 NINFER_QSA_FALLBACK_PROBE=1
NINFER_QSA_TIER_STATS=1`（`NINFER_QSA_TIME` 会 sync，仅诊断；统计分母另跑不带 `NINFER_QSA_TIME` 的）。
```
# A) 默认策略：slots=32768（除非 free 足够自动提升）→ 262K 深 chunk 走 demand 分组；slot_misses 必须为 0
NINFER_QSA_TIME=1 NINFER_QSA_TIER_EVENTS=1 NINFER_QSA_FALLBACK_PROBE=1 NINFER_QSA_TIER_STATS=1 `
  .\ninfer_bench.exe --weights <262K q4native artifact> --max-ctx 266240 --kv-dtype rk4v4 `
  --spec none --prefill-chunk 4096 -p 262144 -n 8 -r 1 --warmup 1 --no-cuda-graph 2> qsa_tier_default.err
# 预期：[qsa-tier-plan] slots=32768 slots_source=default slots_cover_visible=0 demand_expected=1
#       [qsa-tier] route=demand ... reason=union_over_slots（首条）
#       [qsa-route] ... route=demand|demand-split，direct_ok=0；[qsa-fallback] slot_misses=0（全部）
#       [qsa-tier-stats] demand_passes>0, direct=0, slot_misses=0

# B) 预算内提高 slots → 262K C1 direct（零 miss 的 12.26ms/layer 路径）
#    1536 MiB = 65536 slots * 2176 B * 10 层；需 device free 足够（如降低 EC / 空载 bench）
$env:NINFER_QSA_SLOT_BUDGET_MIB="1536"
# 若希望显式固定：$env:NINFER_QSA_STREAM_SLOTS="65536"（等价但走 explicit；Budget env 走 vram_budget）
# 若实际 free 不足会由 slots_cover_visible=0 暴露；可配合 NINFER_EXPERT_CACHE_MB 下调腾 VRAM
... 同 A 命令重跑 -> qsa_tier_slots.err
# 预期：[qsa-tier-plan] slots=65536 slots_source=vram_budget slots_cover_visible=1 demand_expected=0
#       [qsa-route] ... route=direct direct_ok=1 reason=ok；[qsa-fallback] slot_misses=0
#       [qsa-time-sum] 总 GQA kernel 时间 ≈ 640×12.3ms≈7.9s/pass（vs 旧 UVA 69.8s）
Remove-Item Env:NINFER_QSA_SLOT_BUDGET_MIB

# C) A3 opt-in 对照（保留诊断；已知 878 tok/s vs 1613，不应作为默认）
$env:NINFER_QSA_OVERFLOW_CHUNK="1"
... 同 A 命令 -> qsa_tier_chunk.err
# 预期：[qsa-tier-plan] slots=32768 ...；[qsa-route] route=direct-chunked；
#       [qsa-chunk] ... kv_chunk=63；[qsa-fallback] slot_misses=0；[qsa-time-sum] 累计
Remove-Item Env:NINFER_QSA_OVERFLOW_CHUNK

# D) C8 262K（若可用 8 路 bench）：预期 demand+window；slot_misses=0；65536 slots 也不 direct
# E) A7 回退：正常不触发；若需验证 device-resident GPU 测试臂：NINFER_QSA_DEVICE_RESIDENT=1
#    跑 test_qsa_stream_runtime_resize（小几何），不要在 262K/C8 live 场景打开。
```
判读：A 与 B 的 `[qsa-fallback]` 必须全为 `slot_misses=0`；若出现非零，检查 `[qsa-route]` 是否落入
`direct-capture`（捕获例外，仅 width==1）或 direct 资格是否被绕过。`[qsa-time-sum]` 取末值作 pass 总
GQA kernel 时间；与 TTFT 一起和旧基线（1612.96 tok/s、pass2 74.36s 中 69.77s 来自 fallback）对比。
注意 bench 若通过 console 应用 controller recipe，会带 `NINFER_QSA_TIER_DIRECT_GUARD=1`（现冗余无害）
与 `NINFER_QSA_HOST_TIER=1`，但不会设置 `NINFER_QSA_OVERFLOW_CHUNK`/`NINFER_QSA_SLOT_BUDGET_MIB`。

## 7. 风险 / 缺口 / 下一步

- 自动 VRAM slot 预算目前由 `cudaMemGetInfo` free − 2300 MiB 推导（构造时点）；WDDM 下 free 读数可能
  为 0/偏低 → 保守不提升（保持默认 32768 → demand 路由）。task-33 `TierBudgetPlan` 落地后应改为
  显式预算输入（`NINFER_QSA_SLOT_BUDGET_MIB` / `NINFER_QSA_PINNED_BUDGET_MIB` 或直接调用
  `qsa_plan_stream_residency`），并在 model_instance 规划层统一处理 EC/KV/slots 的腾挪（如 C1 262K
  device-resident 2.72GiB 需先腾 EC）。
- 捕获 decode 例外：`window_capture() && width==1` 且 union>slots 时仍走 direct（demand pager 需要
  host sync，不能在捕获内执行），未解析块依赖 `SAFE_HOST_FALLBACK` 兜底并计数；live recipe 的显式
  slots（8192/16384）一般覆盖 decode 的 8×513=4104。若把 capture 也强制 demand 需要 decode 图的
  host-pin 预解析（decode.cpp）改造，属后续。
- 非 tiered 旧路径（显式 `NINFER_QSA_HOST_TIER=0`，full-pinned host pool）不走 demand；overflow 仍按
  旧行为（`kv_stream_upload_missed_host` 抛错 / A3 opt-in chunk）。live 默认 tiered。
- 层 2 pageable window 未实现（§3.2 设计）；层 3 Program 重规划需 model_instance 改动（§3.3 patch 设计，
  含需释放半成品 runtime、重算 paged KV/EC 预算、显式 env 优先、C8 不可行直接报错）。
- demand 路径吞吐尚未实测：A3 chunk（878 tok/s）与旧 UVA 基线（1613）之间的差距说明"每层多次小 GQA
  launch"本身有代价；demand 分组（`KvStreamDemandGroupSizer` 记住 hint）可能仍低于 direct 零 miss。
  真正最快的默认是 **B) 预算内 slots≥visible → direct 零 miss**；建议 lead 用 §6 A/B/C 数据决定是否
  让 controller recipe / task-33 为 262K C1 类场景预留 QSA slots 预算（不默认改 recipe）。
- `NINFER_QSA_TIER_DIRECT_GUARD` 已冗余（新默认规则覆盖且更严）；未删除 recipe 默认（不在本任务
  写范围）。

## 8. 改动文件（本任务）

- 新增：`src/ops/softmax_attention/qsa/qsa_tier_policy.h`、`qsa_tier_stats.h`、
  `tests/ops/softmax_attention/qsa/test_qsa_tier_policy.cpp`、本文件。
- 修改：`src/ops/softmax_attention/qsa/kv_stream_pin_fallback.h`（`device_resident_disabled`/
  `DEVICE_RESIDENT=0` 语义、off 字符串解析）、`sparse_gqa_launch.cu`（slot_misses/fallback counters 累加）、
  `src/models/qwen3_8_flash/execution/qsa_layer.cpp`（direct 资格 + demand 默认 + A3 opt-in + stats/
  route 日志 + task-29 `state_only` hook）、`src/models/common/text_arch/state/qsa_stream_runtime.cpp`
  （residency plan 接入 + tier-plan 日志 + window floor/阶梯 + device-resident VRAM fit 门）、
  `tests/ops/softmax_attention/qsa/test_qsa_kv_stream_pin_fallback.cpp`、`tests/.../tests.cmake`。
- 未改：`controller_recipe.h`、`model_instance.cpp`、`build-win`、`release`、live；其他队友文件未碰
  （`text.h`/`text.cpp` 的 `state_only` 声明与 L39 调用点由 prefill-opt task-29 负责）。
- 行号（当前工作树）：`qsa_tier_policy.h:38,42,50,82,171,243`；`qsa_tier_stats.h:18,49,75`；
  `qsa_layer.cpp:206-207,375,467,737-772,932,1004-1042,1213,1286,1324-1363`；
  `qsa_stream_runtime.cpp:108,293-359,398-411,430-465`建议以 `git diff` 为准。
