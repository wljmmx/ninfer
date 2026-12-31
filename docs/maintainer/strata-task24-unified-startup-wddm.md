# task-24：Unified startup pass 与 WDDM 低优先健壮性评估

- 任务：`task-24`（wddm-pin），ninfer 基线 HEAD `a91bb9083`。
- 参考 Strata 提交：`4cca98245`（chunk-1 seq 0101，unified startup pass）、`177e1136f`（chunk-8 seq 0803，F21）、`965ae966b`（chunk-8 seq 0810，#8817）、`3c6f02830`（chunk-8 seq 0797，F14/F19）。
- 写范围：`src/runtime/engine/host_arena_budget.h`、`src/runtime/engine/model_instance.cpp`、`tests/runtime/test_host_arena_budget.cpp`、本文件。`src/core/expert_cache.cpp`、`controller_recipe.h`、`storage/**`、`qsa/**`、build-win/release/live 未改；未运行构建/GPU，未提交。
- 默认标准不变：`NINFER_EXPERT_HOST_ARENA_MB=19000`、`NINFER_HOST_FULL_PIN=1`、~1300 MiB WDDM 稳态阈值均未触碰。

## 1. `4cca98245` unified startup pass —— 已评估，本轮不移植（精确方案与风险见下）

### Strata 做了什么

- `engine/include/strata/core/expert_source.hpp:824` 新增 `FileExpertSource::GpuFillFn`，`pin_cache_complement(..., const GpuFillFn* gpu_fill = nullptr)` 多一个回调参数。
- `engine/src/core/expert_source.cpp:4244`：`gpu_fill` 非空时跳过“GPU cache 已满”入口检查；`:5039` 读取整层三块 role region 的 wave buffer 后、在复制 RAM complement 之前调用 `gpu_fill(layer, bufs, skips)`；`:5038` 的 wanted-layer 集合因此也包含“全部专家已 GPU 驻留”的层。
- `engine/src/program/generate.cpp:12912` 起：`STRATA_UNIFIED_STARTUP` 默认开（仅 `=0` 关）；门控为单 GPU、unbuffered 文件层、whole-layer region、`!per_layer`、非 nibble、resident RAM mode、无 remote cache、有 profile。先按 profile 顺序 `xcache.admit` 占位，再由 `pin_cache_complement` 的 region 读通过 `fill_slot_queued_parts` + `sync_queued` 填 GPU slot，末尾补安全网（未确认的 pair 逐 blob 补填）并做 slot-0 回读。
- 收益来源：Strata 的 GPU profile fill 本来已经读过 GPU 驻留专家的磁盘字节，随后 RAM complement 的 whole-layer region 读又会再读同一层全部专家一次；unified pass 用同一份区域读同时喂 GPU cache 与 RAM arena，消除 GPU-cached 专家的第二次磁盘读。

### ninfer 的映射与结论

- ninfer 的 host 预填在 `model_instance.cpp` `attach_expert_cache` 的 `preheat` 块（`:2127-2190`）：逐 bank 调用 `HostExpertResidency::ensure(bank, complement)`（`:2159`），读取的只是 **Device pool 之外的 complement 专家**（`descs[b].resident..count` 或 profile complement，`:2135-2150`），不是整层 region。
- GPU pool 的填充在首次 prefill/静态 pivot 时按需发生；`ExpertCache` 上传源优先取已 attach 的 host arena（`expert_cache.cpp:4239-4270`，`attach_arena` 在 `model_instance.cpp:1978`）。host preheat 只持有 complement 专家，pool 驻留专家不在 host 中（`HostExpertResidency::holds` 仅对已 seat 的 complement 专家为真），因此：
  - complement 专家：startup 由 host preheat 从磁盘读一次；之后 GPU 上传从 host arena 取（`arena_lease_image`/`arena_image_copy`），不再读盘；
  - pool 驻留专家：startup 不读；首次 prefill 上传时从磁盘读一次；
  - 两个集合不相交，合计覆盖每个专家恰好一次。**ninfer 现状不存在 Strata 那种“GPU profile fill 读一次 + whole-layer region 再读一次”的重复磁盘读**，unified pass 没有可消除的重复 I/O。
- `every_layer` 情形（`model_instance.cpp:8010-8011` 调 `ExpertCache::preload_all()`）只发生在 pool 能容纳全部专家时；那时 `short_pool=false`，host tier 根本不会分配，也没有 RAM complement 可同时填充。
- 结论：**不做代码移植**。强行做成“整层只读一次同时填 GPU cache 与 RAM complement”需要：
  1. 在 `HostExpertResidency::ensure`/文件读取层增加 whole-layer region 读取与回放（`src/models/common/text_arch/execution/host_expert_residency.h` 不在 task-24 写范围）；
  2. GPU 侧建立启动期 slot 占位/回填计划与同步（ninfer 的 `ExpertCache` 是路由驱动、按需占槽，没有 Strata 的 profile admit/fill_slot_queued_parts/sync_queued API；`preload_all` 只支持“全部专家可驻留”的退路）；
  3. 在 `model_instance.cpp` 为统一 pass 从 host 预填切换到 GPU 预填，并处理静态 pivot/prefill host-full 的互斥。
  在没有重复磁盘读的前提下，这只会把 pool 驻留专家的首次 prefill 读盘提前到启动期（启动变慢、首 token 变快），不减少总 I/O，反而引入 host tier 与 GPU pool 的同步耦合风险，因此不强行实现。
- 补充：`NINFER_PREFILL_HOST_FULL=1`（recipe 默认）会在 `model_instance.cpp:1932-1950` 对每个 bank 调 `ensure(bank, 0..count)`，由 host 窗口逐个读专家；若 host slot 容量小于整 bank 专家数，可能出现被挤出后的重复读盘。这条路径若要优化，适合和 Strata unified pass 一起评估（仍需要 host_expert_residency.h 的整层/分块读取与 GPU profile admit），本任务不动其默认行为。
- 如果未来 ninfer 引入“GPU profile 预热 + whole-layer 读”或 pool 驻留专家也被 host 预填（例如 `NINFER_PREFILL_HOST_FULL` 填 all 后再由 GPU 读 host），应重新评估：可复用 `ExpertCache::prepare/prefetch` 或新增 queue/sync API，并加 golden/首 token 延迟/磁盘读字节计数验证。

## 2. `177e1136f` F21 —— 已实现 opt-in（默认关闭）

- Strata 改动：`engine/src/program/generate.cpp:32050` 在 `#if defined(STRATA_Q4_LITE) && defined(_WIN32) && !STRATA_USE_HIP && !STRATA_GPU_METAL` 下，对 `exact <= 0 && o.prefill_auto && !o.prefill_head_alias && (kv_stage_end > 100000 || n > 100000)` 把自动 chunk 压到 `STRATA_WIN_LONG_CHUNK`（默认 2048）。
- ninfer 映射：并发档已在 `model_instance.cpp:6648-6658` 把 >2048 的 chunk 压到 2048；单请求在 `apply_family_decode_defaults`（`:6602-6621`）默认选 4096，262K 实测可用。因此默认开启 F21 会改变已实测的 4096 单请求行为，按任务要求做成 **opt-in**。
- 实现：
  - 纯策略/环境解析在 `host_arena_budget.h:480-526`：`kWddmWinLongContextTokens=100000`、`kWddmWinLongChunkDefault=2048`、`wddm_win_long_chunk_env_cap`（`auto`→2048；数字需 ≥512；unset/0/非法值→0 关闭）、`wddm_win_long_prefill_chunk`（仅 Windows、Generation、`max_context > 100000` 且 env cap>0 才生效，只降不升）。
  - 调用点在 `model_instance.cpp:7106-7135`（`apply_family_decode_defaults` 之后、graph/planner 之前）：读取 `NINFER_WIN_LONG_CHUNK`，命中时打印 `[defaults] Windows WDDM long-context prefill chunk X -> Y (...)`；未设置时不进入任何分支，默认行为逐字节不变。
- 验证建议：Windows 4090、262K/C1 单请求设 `NINFER_WIN_LONG_CHUNK=2048` 与不设做 A/B，观察上述日志、WDDM stall/Event 153、吞吐与 golden；并发 C8 设置时因本来已 2048 不应改变。

## 3. `965ae966b` #8817 —— 纯策略 helper + 测试，wiring 在写范围外

- Strata 改动：
  - `engine/src/core/verify.cpp:9407`：Windows WDDM CUDA 下 `Verifier::instantiate_evicting` 实例化新 graph 前若 `cudaMemGetInfo` free < **192 MiB**，循环 `evict_batch_graph`/`evict_window_graph` 直到 free ≥192 MiB；
  - `engine/src/program/generate.cpp:30434`：会话恢复前若任一卡 free < **256 MiB**，直接设置 `wddm_tight_restore` 跳过 restore，避免恢复后 verify graph capture 把 WDDM 推到 Event 153 TDR。
- ninfer 映射：graph 实例化在 `src/core/decode_graph.cpp:193-201`（`cudaGraphExecutable::instantiate` → `cudaGraphInstantiate`）及 `src/models/common/text_arch/program/graphs.cpp:96-144`（`instantiate_graph_family`，失败回退 eager；`program.cpp:568` 有 `release_decode_graphs_for_memory`）；restore 准入在 `src/runtime/engine/context_cache/resource_manager.h:587-597`（`[lmcache] restore declined`）。这些文件都不在 task-24 写范围（`storage/**` 被明确禁止），因此本轮不改运行路径。
- 已实现的纯策略（`host_arena_budget.h:556-562` + 单测）：`wddm_graph_needs_eviction(free, windows_host)`（free<192 MiB 且 Windows）、`wddm_restore_vram_ok(free, windows_host)`（非 Windows 恒 true；Windows 需 free≥256 MiB），阈值常量 `kWddmGraphEvictFloorBytes=192 MiB`、`kWddmRestoreVramFloorBytes=256 MiB`。
- 后续接线方案（需要写权限的任务/lead）：
  1. 在 `decode_graph.cpp::instantiate` 或 `program/graphs.cpp::instantiate_graph_family` 调 `cudaGraphInstantiate` 前查询 free；若 `wddm_graph_needs_eviction(free, true)`，调用 `Program::release_decode_graphs_for_memory("wddm graph headroom")` 或其他可驱逐 LRU 后重查；避免驱逐正在执行/刚需要的 graph；
  2. 在 `context_cache/resource_manager.h` 的 restore 准入处，在原有 page/预算检查前增加“任一目标卡 free <256 MiB → 记录并 skip restore”（读 `cudaMemGetInfo`，仅 `_WIN32` 生效），不要影响后续请求重试；
  3. 用 `[graph-instantiate]`/`[lmcache] restore declined` 日志与 WDDM Event 153 计数验证；对 non-Windows 行为应逐位不变（helper 已保证）。
- 风险：在 decode 热路径查询 `cudaMemGetInfo` 有开销，应在 graph instantiate/restore 这类低频点做；驱逐 graph 需避免破坏已捕获图的引用与后续重捕获状态机；不能把该 floor 当成通用 `--vram-reserve` 替代。

## 4. `3c6f02830` F14/F19 —— F19 已实现；F14/regrow 提供纯算术但未接线

### F19（已实现）

- Strata 改动：`generate.cpp:14144` 在 startup 载入循环里 `free_b = device_free_bytes()` 后若 `free_b < 16 MiB`，按 `{50,100,200}` ms 睡眠 + `cudaDeviceSynchronize` + 重读最多 3 次，恢复则打印 `transient low-VRAM read recovered...`；`generate.cpp:14170` 起若之前为 OOM 缩过 cache 且 free 反弹到 `want + 512 MiB` 以上，按 `min(orig, current + (free - want - 128 MiB))` 一次性回涨（需 > current+256 MiB）。
- ninfer 实现：
  - `model_instance.cpp:3030-3073` 新增 `read_device_free_sample(low_threshold_bytes)`：第一次 `cudaMemGetInfo`；若状态成功且 free ≥ 阈值直接返回（正常路径无睡眠、无额外查询）；否则在启用重试时按 `host_arena_budget.h:484` 的 `kWddmTransientRetryDelaysMs={50,100,200}` 重试（每次 `cudaDeviceSynchronize` + 重读）；恢复到阈值打印 `[device] transient low-VRAM read recovered to ... MiB free after retry (was ... MiB)`。默认 Windows 开启，非 Windows 默认关闭；`NINFER_WDDM_TRANSIENT_RETRY=0` 关闭，非零在其它平台显式开启。
  - 接线 1：`attach_expert_cache` 的 pool split 读取（`model_instance.cpp:439-455`），原来 `cudaMemGetInfo` 失败或 `free_bytes==0` 立即 `throw "expert cache sizing cannot read device memory"`；现在先经阈值为 16 MiB 的重试，重试后仍失败/为 0 才按原样抛错。
  - 接线 2：`current_free_device_bytes`（`model_instance.cpp:3075-3086`），原来 `CUDA_CHECK(cudaMemGetInfo(...))` 直接返回可能瞬时 0；现在经重试（`wddm_evictable_budget=true` 的乐观估算只在 0/失败时重试，避免在正常低 free 的 WDDM 机器上每次多等 350 ms；其它调用阈值 16 MiB）。
- 行为差异：仅当读取结果 <16 MiB 或 `cudaMemGetInfo` 失败时才有额外最多 ~350 ms 延迟；正常 >=16 MiB 路径完全不变。

### F14 / 缩容后回升（纯算术 + 测试，未接线）

- Strata：`generate.cpp:14112` 的启动 OOM 重试把 `failed<16` 的 15/16 步进扩展到 `failed<32`（前 16 次 15/16，后 16 次 3/4，最多 32 次）；`generate.cpp:14170` 为缩容后的反弹回涨（见上）。
- ninfer 现状：没有 Strata `generate.cpp` 的启动 OOM 迭代缩容循环。`attach_expert_cache` 的失败路径是一次性 `CapacityRebindRequest` 重算（`model_instance.cpp` `plan_capacity_bet`/rebind，KV 让出字节后再 attach），`construct_model` 的兜底是 resident→streamed 重试；运行期 pool resize/grow 由 controller 的 bus/adaptive 策略与 `resize_expert_pool` 管理，不在 startup 单点重试。因此把 F14 的“多缩几轮”或“缩后自动回涨”硬接到 `attach_expert_cache` 会与现有容量下注/控制器策略冲突，且没有等价的状态机（`sized_slots`/`orig_expert_cache` 等 Strata 变量在 ninfer 不存在）。
- 为便于未来若引入 load-retry 循环，已在 `host_arena_budget.h` 提供并测试：
  - `wddm_oom_shrink_next(current_bytes, failed_attempts)`（L528-537）：0..15 次 15/16，16..31 次 3/4，>=32 返回 0（预算耗尽）；用整数分解避免 `current*15` 溢出并保持与 `current*15/16` 相同的向下取整；
  - `wddm_expert_cache_regrow_target(free, want, current, original)`（L540-554）：仅当 `free > want+512 MiB`、`current<original` 且 target > `current+256 MiB` 时返回 `min(original, current + free - want - 128 MiB)`，否则 current。
  - 两者只被单测引用，不影响运行路径；若以后接入，需同样做 opt-in 并与 controller 的 pool grow 冲突检查。

## 5. 环境开关与默认

| 开关 | 默认 | 作用 |
|---|---|---|
| `NINFER_WIN_LONG_CHUNK` | 未设置（关闭） | F21 opt-in：`auto`=2048 或数字 token cap（≥512）；仅在 Windows + Generation + `max_context>100000` 时把大于 cap 的 `prefill_chunk` 压到 cap；0/非法值忽略并打日志。 |
| `NINFER_WDDM_TRANSIENT_RETRY` | Windows 开，非 Windows 关 | F19 瞬时低显存读取 50/100/200 ms 重试；`0` 关闭；非零在非 Windows 也开启。 |

既有开关与本任务前序改动（`NINFER_WDDM_PIN_CAP`、`NINFER_WDDM_SHARED_RESERVE_MIB`、`NINFER_HOST_KV_EXPERT_RESERVE` 等）不变；`19000 MiB` / full-pin / ~1300 MiB 标准不变。

## 6. 测试与验证

- 已运行（独立 MSVC，非 build-win）：`tests/runtime/test_host_arena_budget.cpp` 以 `/std:c++latest /W4` 编译并运行，输出 `ok`（exit 0）；`model_instance.cpp` `cl /Zs` 语法检查通过。
- 新增单测覆盖：`test_wddm_win_long_chunk_env_and_cap`（env 解析 0/<512/512/2048/auto/非法/溢出；Windows/非 Windows、Generation、100000 边界、不增不减）、`test_wddm_transient_low_vram_and_retry_schedule`（0/<16 MiB/==16 MiB、50/100/200 序列）、`test_wddm_oom_shrink_and_regrow_arithmetic`（F14 16 次/3-4 档/上限、regrow 阈值/上限/最小增益）、`test_wddm_graph_and_restore_headroom`（192/256 MiB 边界与非 Windows 不生效）。
- 建议 GPU/运行验证（lead）：
  1. Windows 4090 q4native 262K/C1 默认（不设 `NINFER_WIN_LONG_CHUNK`）：确认无 `[defaults] Windows WDDM long-context` 日志、prefill 行为/golden 不变；
  2. 设 `NINFER_WIN_LONG_CHUNK=auto`（或 2048）重跑：确认日志 `X -> 2048`、吞吐/稳定性与 Event 153 计数；C8 不应变化（本来已夹 2048）；
  3. `NINFER_WDDM_TRANSIENT_RETRY=0` 对照：确认正常 >=16 MiB 路径不受影响（无重试日志）；如能制造短暂 free<16 MiB/读取失败，确认恢复日志与不再直接抛 `expert cache sizing cannot read device memory`；
  4. #8817 与 F14/regrow 的 wiring 未改代码，按第 3/4 节方案由有写权限的任务落地后再做 graph capture/restore/Event 153 与 OOM backoff 的实测。

## 7. 未覆盖/风险

- unified startup pass 未实现：见 §1 的不适用理由；若后续产品需要启动期 GPU 预热（非减少磁盘读），应作为单独特性评估启动时间/首 token 延迟权衡，不与本 commit 混同。
- F21 阈值是静态 `max_context > 100000`，而 Strata 在运行期还检查 `kv_stage_end`/`n`（实际请求长度/已驻留上下文）；ninfer 的 opt-in 对长上下文配置的短请求也会压低 chunk（cap 只在显式 env 下，且 262K 默认不启用，故默认无影响）。若未来要更贴近 Strata，可在 prefill 运行期按实际 position 动态判断，但需触及 prefill 调度文件（不在本任务范围）。
- #8817 的两个阈值目前只有 helper/测试，没有运行时效果；在接线前不应把它视为已修复 WDDM Event 153。
- F19 重试在 `current_free_device_bytes` 中被多次调用的启动路径上，若机器持续真实 <16 MiB，最多每次多 ~350 ms（可 `NINFER_WDDM_TRANSIENT_RETRY=0` 关闭）；`cudaDeviceSynchronize` 失败时不会吞掉最终 `cudaMemGetInfo` 错误状态，最终仍按原路径处理失败/0。
- `NINFER_WIN_LONG_CHUNK` 的 `auto` 解析接受任何以 'a'/'A' 开头的字符串（文档约定为 `auto`），数字必须 ≥512，避免误设 1 导致 chunk=1。
