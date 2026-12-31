# 三层 repeatable 策略与遥测 schema（2026-12-31）

- 任务：`task-31`（初版策略/遥测）+ `task-38`（repeatable 接入 `normalize_engine_options` +
  集成测试）+ `task-39`（补齐 `/control/state.tiers` 的 vram target、RAM expert/pinned/pageable、
  QSA host 开销与 QSA/spill/checkpoint 计数）+ `task-43`（补齐最后 5 个 unobserved 字段：
  `vram.used_mib`、`vram.reserve_mib`、`ram.expert_pinned_mib`/`pageable_mib`、
  `counters.kv_spill_need`；见 §2.2 的 task-43 行）。
  设计依据：`docs/maintainer/three-tier-memory-design-2026-12-31.md` §2、§3.2、§6、§7。
- 写入日期：2026-12-31。
- **未运行项目构建 / GPU / 服务**，未提交 commit；用独立 g++ 17 编译并运行了纯头
  `test_repeatable_mode`（通过，含新增 banner/warning 断言）。`test_normalize_repeatable` 需要
  `ninfer_engine` 链接，未在本轮独立构建中执行（注册与验证命令见 §4）。
- 改动范围：`src/runtime/engine/repeatable_mode.h`、`src/runtime/engine/model_instance.cpp`
  （仅 `normalize_engine_options` 内 task-38 接线小块）、`src/serve/**`、`tests/runtime/**`、`docs/**`。
  `execution/**`、`qsa/**`、`dflash2/**`、`program/storage/**`、`controller_recipe.h`、`build-win`、
  `release`、`live` 未触碰。
- 基线：task-31 开始时 HEAD `fc65705a1`；task-38 接线基于 HEAD `224ccabdd`，先前插入
  `model_instance.cpp` 的位置为 `normalize_engine_options()` 内
  `apply_controller_recipe_defaults(options);` 之后（当时 `:3453`）与 Ada MTP SPEC_COST
  auto-default（`:7026-7040`）之前。task-36 同时在改 `model_instance.cpp` 的 budget/attach
  区域；本文的接线锚点同时给出函数名与调用文本，按文本匹配为准。
- 默认路径不变：repeatable 默认 OFF；pretty 运维日志、`runtime_control_json()` 字段、现有
  JSONL 字段均未改；`request_done` 仅**新增**字段（schema 26 → 27）。

## 0. 改动清单

| 文件 | 改动 |
|---|---|
| `src/runtime/engine/repeatable_mode.h` | 扩展为三层 repeatable 策略：`RepeatableTierPlan` 标志 + 覆盖 14 → 20 个 env；draft clamp ≤7 与 `NINFER_EXPERT_SPILL_PCT` 冲突报告保留；task-38 新增纯格式化 `format_repeatable_banner()` / `format_repeatable_spill_conflict_warning()` |
| `src/runtime/engine/model_instance.cpp` | task-38：`normalize_engine_options()` 内仅 `normalize` 接线小块（include + recipe 默认之后、Ada SPEC_COST 默认之前）调用 resolver/覆盖/draft clamp/`[tier-plan]` 日志；未改 budget/attach 区域 |
| `src/serve/control.h` / `control.cpp` | 新增 `TierStateObservation` / `tier_state_json()`（纯函数）与 `GET /control/state.tiers` 字段；handler 用现有 Engine getter 填充可观测字段，其余 null 并列入 `unobserved` |
| `src/serve/generation_service.h` / `.cpp` | `GenerationMetrics` 新增 `speculative_draft_ms`、`kv_in_vram_bytes`、`copies_declined`、`cpu_experts`、`tier_fallback`；`run()` 填 `kv_in_vram_bytes` 与 serve 侧可推导的 `tier_fallback` |
| `src/serve/request_log.cpp` | `request_done` 增 `speculative.draft_ms`、`memory.kv_in_vram_bytes`、`memory.copies_declined`、`cpu_experts`、`tier_fallback` |
| `src/serve/request_log.h` | `kRequestLogSchemaVersion` 26 → 27 |
| `docs/serving.md` | request log 版本 26 → 27、`request_done` 行与新字段说明（契约同步） |
| `tests/runtime/test_repeatable_mode.cpp` | 断言三层 plan 标志与 20 个覆盖条目；默认 OFF 时 `tier_plan.fixed=false`；task-38 增加 `[tier-plan]` banner 与冲突 warning 的精确字符串断言 |
| `tests/runtime/test_normalize_repeatable.cpp`（新） | task-38 集成测试：调用真实 `normalize_engine_options()`，覆盖默认 OFF/`NINFER_REPEATABLE=0`、`=1`/`=true`、20 项 env、draft clamp（15/8→7、5→5）、显式值被覆盖、`NINFER_EXPERT_SPILL_PCT` 冲突保留并上报 |
| `tests/runtime/test_three_tier_telemetry.cpp`（新） | `/control/state.tiers` JSON 形状/null/unobserved 与 `request_done` 新字段（含默认 null、schema 27）host 测试 |
| `tests/cmake/ProductTests.cmake`（**未改**，片段见 §4） | 需要 lead 加 `ninfer_three_tier_telemetry_test` 注册 |

`tests/cmake/RuntimeTests.cmake` 中的 `ninfer_repeatable_mode_test` 已由 lead 在前一轮接入；
task-38 新测试的注册片段见 §4.1（本任务未改 cmake）。

---

## 1. 三层 repeatable 策略（`repeatable_mode.h`）

### 1.1 语义边界

repeatable 模式冻结的是**三层策略变体**，不是预算数字：

- **不改**：VRAM/RAM/SSD 预算（expert arena 19000 MiB、host KV、QSA slots/window、EC、1300 MiB
  稳态带、KV/state 逐字节内容、checkpoint 身份）。显式 tier 几何 env（`NINFER_EXPERT_HOST_ARENA_MB`、
  `NINFER_QSA_HOST_TIER_*`、`NINFER_KV_SPILL_*`、`NINFER_QSA_STREAM_*` 等）保持 operator 优先。
- **改为固定**：禁止任何会把一层计算在 VRAM、RAM、CPU half 之间搬移、或改变 verify/overflow
  形状的自适应/投机变体。固定 plan 的结果在 `policy.tier_plan`（`RepeatableTierPlan`）中显式列名。

`RepeatablePolicy` 新增 `RepeatableTierPlan tier_plan`，激活时 `fixed=true`，以下 `allow_*` 全为
false（默认 OFF 时 `fixed=false`、`overrides` 为空、`draft_tokens` 原样返回）：

`allow_adaptive_swaps`、`allow_adaptive_profile`、`allow_adaptive_prefetch`、`allow_cpu_expert_spill`、
`allow_cpu_prefill_share`、`allow_prefill_segmented`、`allow_adaptive_verify_window`、
`allow_tree16_verify`、`allow_cpu_kv_partial`。

### 1.2 覆盖 env 表（激活时按 overwrite 语义写入，顺序即以下列表）

| # | Env | 值 | 层 | 归属代码/行（当前工作树） | 作用 |
|---:|---|---|---|---|---|
| 1 | `NINFER_PREFILL_CPU_SHARE` | `0` | VRAM/CPU | `execution/ffn.cpp:3144-3155` | 禁 prefill 专家按路由数分流到 CPU half（默认已 0） |
| 2 | `NINFER_PREFILL_SEGMENTED` | `0` | VRAM/RAM | `ffn.cpp:4172-4192`；`expert_stream.cpp:4734,4970` | 禁驻留/分组相关的分段 prefill |
| 3 | `NINFER_PREFILL_CPU_HALF` | `0` | VRAM/CPU | `expert_stream.cpp:5785-5790`（default off） | 禁 prefill 的 CPU half 策略 |
| 4 | `NINFER_MTP_SPEC_COST` | `0` | verify | `speculative/mtp_cost_window.h:53-56`；Ada 默认见 `model_instance.cpp:~7026-7040` | 关 cost-aware 自适应 verify 窗口（**Ada sm_89 MTP 默认由 model_instance 自动开**，此覆盖早于该默认写入，会挡住它） |
| 5 | `NINFER_MTP_ADAPTIVE` | `0` | verify | `planning/startup.cpp:1639,1664`；`program/decode.cpp:2100` | 关 wide/low 两帧自适应切换 |
| 6 | `NINFER_MTP_SPEC_COST_PROBS` | `0` | verify | `decode.cpp:397` 注释、`mtp_cost_window.h` | 关概率桶校准 |
| 7 | `NINFER_MTP_SPEC_COST_PERSIST` | `0` | verify | `mtp_cost_window.h`；`program_impl.h:797` | 关跨请求成本表持久化 |
| 8 | `NINFER_DF2_TREE16_CAL` | `0` | verify | `execution/draft.cpp:1405`；`ops/dflash2/dflash2_tree16.h:45-51` | 关 Tree-16（>8 行 verify） |
| 9 | `NINFER_HEAT_POLICY` | `0` | VRAM/RAM 驻留 | `core/expert_heat_policy.h:131-145`；`model_instance.cpp:4339-4340` | 关 heat 自适应 swap（默认 enabled=true） |
| 10 | `NINFER_HEAT_SWAP_BUDGET` | `0` | VRAM/RAM 驻留 | `expert_heat_policy.h:212`（默认 192/round） | 双保险，即使 heat 路径被别处打开也零 swap |
| 11 | `NINFER_EXPERT_PROFILE_ADAPTIVE` | `0` | VRAM/RAM | `model_instance.cpp:6452-6493,6784-6787` | 关学习 profile 的 pivot |
| 12 | `NINFER_EXPERT_LAYER_WINDOW` | `0` | VRAM/RAM | `expert_cache.cpp:2259-2261`；`expert_stream.cpp:5352-5354` | 固定 seat partition（关逐层滚动窗口） |
| 13 | `NINFER_PREFETCH` | `0` | RAM/VRAM prefetch | `execution/param_bus.h:347,414-420` | 关 controller prefetch region 开关 |
| 14 | `NINFER_PRED_RING` | `0` | RAM/VRAM prefetch | `expert_stream.cpp:2543-2547` | 关预测 ring（默认 auto；0 显式关） |
| 15 | `NINFER_HOST_FILL_AHEAD` | `0` | RAM fill prefetch | `expert_stream.cpp:6758-6766` | 关 host tier 投机 read-ahead（默认 `prev`） |
| 16 | `NINFER_HOST_FILL_ASYNC` | `0` | RAM fill prefetch | `expert_stream.cpp:6578-6581` | 关 prefill host fill 异步化（0 = serial） |
| 17 | `NINFER_CPU_PATH_POLICY` | `off` | CPU leg | `execution/cpu_path_policy.h:104-108` | 关 CPU 路径成本策略 |
| 18 | `NINFER_CPU_LEG_ACT` | `off` | CPU leg | `expert_stream.cpp:6043-6048` | 关 CPU leg 主动留 miss |
| 19 | `NINFER_KV_CPU_PARTITION` | `-1` | KV CPU partial | `ops/softmax_attention/dense/causal_cache/int8/host_partial.h:177-190` | `-1` = off（`>=0` 才 arm） |
| 20 | `NINFER_EXPERT_SPILL_SLOTS` | `64` | VRAM overflow | `expert_stream.cpp:8155-8186`；默认 `spill_slots()` `:1148-1157` = min(8, max(2, cap/3)) | Strata 64 overflow slots 的最近类比：每 bank step spill ring |

**残留 CPU 回退**：ninfer 的 split/fused FFN 在 pool 与 host tier 都不含某专家时仍会经
`ffn.cpp:745 host_routed_ffn` / `:2835 split_host_routed_ffn` 在 CPU half 计算（调用点
`:4586 / :5180 / :5879`），没有 env 能关掉。要让 `cpu_experts==0` 需要 host tier 覆盖完整
complement（`NINFER_PREFILL_HOST_FULL=1`，见 `core/controller_recipe.h:585` 的 recipe 默认）且设备侧可寻址。
repeatable 头文件不做任何“保证 0”的承诺，只提供 `tier_plan.allow_cpu_expert_spill=false` 与
JSON `cpu_experts` 计数（引擎侧 patch 见 §3.3）。

**`NINFER_EXPERT_SPILL_PCT` 冲突**：`expert_stream.cpp:8162/8173` 中 `PCT` 优先于 `SLOTS`，若
operator 设置了 `NINFER_EXPERT_SPILL_PCT`，`NINFER_EXPERT_SPILL_SLOTS=64` 不生效。
`resolve_repeatable_policy()` 通过注入 lookup 读取该 env 并置 `expert_spill_pct_present=true`；
头文件不尝试 unset（无标准可移植方式）。接线日志必须显式警告，或由 lead 决定在 repeatable 模式
下拒绝启动/忽略该 env。

### 1.3 `normalize_engine_options` 接线（**task-38 已应用**）

锚点（按文本匹配；`model_instance.cpp` 有 task-36 并发修改，行号会漂移）：

- `void apply_controller_recipe_defaults(EngineOptions& options)`；recipe env 默认用
  `set_env_default` 写入（显式 operator 值优先）。
- `EngineOptions normalize_engine_options(EngineOptions options)` 内紧接
  `apply_controller_recipe_defaults(options);` 的位置（task-38 插入时在 `:3453`）。
- Ada `NINFER_MTP_SPEC_COST=1` 自动默认在 `construct_model_once` 内（task-38 时在 `:7026-7040`，
  只在 env 为空时写）。

已应用代码（`src/runtime/engine/model_instance.cpp`，仅这一小块 + 顶部 include）：

```cpp
#include "runtime/engine/repeatable_mode.h"   // 与 host_arena_budget.h / tier_budget.h 同区
...
    apply_controller_recipe_defaults(options);
    // task-38: opt-in repeatable three-tier policy (NINFER_REPEATABLE=1/true; default OFF).
    // Runs AFTER the recipe's env defaults (set_env_default, where an explicit operator value
    // wins, so the repeatable guarantees must overwrite them here) and BEFORE the Ada MTP
    // SPEC_COST auto-default in construct_model_once (which only writes when the env is empty,
    // so the forced "0" below wins). Inactive: no env write, no option change, no log line.
    {
        const auto repeatable = ninfer::runtime::resolve_repeatable_policy(
            /*deterministic_flag=*/false, options.speculative.draft_tokens);
        if (repeatable.active) {
            (void)ninfer::runtime::apply_repeatable_overrides(repeatable);
            options.speculative.draft_tokens = repeatable.draft_tokens;
            const std::string banner = ninfer::runtime::format_repeatable_banner(repeatable);
            if (!banner.empty()) { std::fprintf(stderr, "%s\n", banner.c_str()); }
            const std::string conflict =
                ninfer::runtime::format_repeatable_spill_conflict_warning(repeatable);
            if (!conflict.empty()) { std::fprintf(stderr, "%s\n", conflict.c_str()); }
            std::fflush(stderr);
        }
    }
```

`format_repeatable_banner()` 输出：

```text
[tier-plan] mode=repeatable fixed_tier_plan=1 draft_tokens=<D> verify_rows=<D+1> overrides=20 spill_pct_conflict=<0|1>
```

冲突时再输出一行：

```text
[tier-plan] warning: NINFER_EXPERT_SPILL_PCT is set and wins over NINFER_EXPERT_SPILL_SLOTS=64; unset it for the repeatable overflow slot count
```

**触发条件（当前为 env-only）**：`NINFER_REPEATABLE=1`/`true`（resolver 还接受 `on`/`yes`/任意非
`0`/非 `off`/`false`/`no` 值；`0`/空/`off`/`false`/`no` 为 OFF）。`EngineOptions` 目前**没有**
`deterministic_requested` 字段（`git grep` 无此成员），本任务按写范围未改
`include/ninfer/types.h`，因此传 `deterministic_flag=false` 并在调用点注释：若 lead 将来加
`EngineOptions::deterministic_requested`（并映射 `--deterministic`/env），只需把该实参由 `false`
改为 `options.deterministic_requested`；`--deterministic` CLI 的 product config patch 见 task-31
版本文档/提交历史（`schema.cpp` 的 `Field::DraftTokens` 附近、`options.cpp:446` 附近）。

**为什么不会改动默认路径**：resolver 在未设 truthy `NINFER_REPEATABLE` 且 flag=false 时返回
`active=false`、空 `overrides`、原样 `draft_tokens`；`if` 不进入，没有 env 写入、没有 option
改动、没有 stderr 行（集成测试 `test_normalize_repeatable` 断言 env 与 draft width 均不变）。

**为什么必须在 recipe 默认之后**：recipe 的 `set_env_default` 只在 env 为空时写，显式 operator
值优先；repeatable 的保证必须覆盖 recipe/operator 对“数值相关自适应开关”的设置，所以用
`apply_repeatable_overrides()`（`_putenv_s`/`setenv(...,1)`）在其后覆盖。对 Ada 自动
`NINFER_MTP_SPEC_COST=1` 而言，`env` 此时已是非空 `"0"`，自动默认不会覆盖（集成测试在
`NINFER_CONTROLLER_RECIPE=0` 的 host 路径下断言强制值为 `"0"`；Ada 默认本身只在真实
model_instance 构造路径触发，未在 host 测试执行）。

**何时读 env**：`NINFER_CPU_PATH_POLICY` 等是首次使用时 `static` 缓存；`normalize_engine_options`
在 Program 构造与任何执行之前，写入时机有效。

---

## 2. `/control/state.tiers`（已实现，纯函数 host 可测）

### 2.1 响应位置与形状

`GET /control/state` 顶层新增 `"tiers"`（与 `"runtime"` 并列；`runtime_control_json()` 字段不变，
`tests/test_runtime_control.cpp` 的 exact-key 断言不受影响）：

```json
{
  "vram": {
    "used_mib": null, "free_mib": null, "target_free_mib": null, "reserve_mib": null,
    "expert_pool_mib": 12224.0, "kv_device_mib": 592.0, "qsa_slots": 16384,
    "qsa_slot_mib": 34.0, "state_images_mib": 992.0, "workspace_mib": 512.0,
    "graphs_mib": 256.0
  },
  "ram": {
    "expert_arena_mib": null, "expert_pinned_mib": null, "expert_pageable_mib": null,
    "host_kv_mib": 23373.0, "host_kv_used_mib": 1024.0, "qsa_window_mib": 680.0,
    "qsa_slot_table_mib": null, "qsa_index_host_mib": null, "state_host_mib": 64.0,
    "staging_mib": 216.0
  },
  "ssd": {
    "dir": null, "free_mib": null, "headroom_mib": null,
    "qsa_capacity_mib": null, "qsa_allocated_mib": null, "qsa_written_mib": null,
    "spill_capacity_mib": null, "spill_allocated_mib": null, "spill_written_mib": null,
    "stale_files": null
  },
  "policy": {
    "mode": "auto", "source": "controller", "repeatable": false,
    "fallbacks": [], "explicit": []
  },
  "counters": {
    "qsa_slot_misses": null, "qsa_window_hits": null, "qsa_backing_reads": null,
    "kv_spill_need": null, "kv_spill_freed": null, "kv_restored": 3,
    "checkpoint_replica_dropped": null, "kv_fetched_pages": 3, "kv_spilled_pages": 2,
    "kv_fetched_bytes": 196608, "kv_spilled_bytes": 131072
  },
  "unobserved": ["vram.used_mib", "..."]
}
```

- 所有 gauge 单位 MiB（`qsa_slots` 为块数整数）；未知字段一律 JSON `null`，并在
  `unobserved` 数组中给出路径，**不用 0 伪装未观测**。
- 纯格式化函数：`ninfer::serve::tier_state_json(const TierStateObservation&)`（`control.h` 声明、
  `control.cpp` 定义）；handler 只负责从现有 Engine getter 填 observation。

### 2.2 字段来源（handler 已填，`control.cpp` `register_control_routes` 内）

| 字段 | 来源（均为现有 API） | 说明 |
|---|---|---|
| `vram.free_mib` | `control.wddm_free_mib`（`>=0` 时） | WDDM/Engine 最近一次采样空闲；不是实时 `cudaMemGetInfo` |
| `vram.expert_pool_mib` | `service_->expert_pool_capacity_bytes()` | EC 容量（非占用） |
| `vram.kv_device_mib` | `memory_summary().kv_payload_bytes` | Device 侧 KV payload（streamed QSA 下是 legacy 辅助平面，主 KV 在 host tier） |
| `vram.qsa_slots` / `qsa_slot_mib` | `qsa_stream_capacity().slots_after` / `slot_bytes_after` | 未启用 streamed 时 0 |
| `vram.state_images_mib` | `state_image_active_base_slots × cache_geometry().state_image_bytes` | 活跃弹性 base slots；不含 retained/replica |
| `vram.workspace_mib` | `memory_summary().workspace.capacity_bytes` | 统一 workspace 容量 |
| `vram.graphs_mib` | `memory_summary().cuda_graph->rebuild_estimate_bytes` | 无 graph 时为 null；是 capture 成本估计，不是 live 占用 |
| `ram.host_kv_mib` | `memory_summary().host_context_capacity_bytes` | **共享 Host context 容量**（State+KV 共用 backing），不是纯 KV 预算 |
| `ram.host_kv_used_mib` | `memory_summary().host_kv_occupied_bytes` | legacy host KV 占用 |
| `ram.qsa_window_mib` | `qsa_stream_capacity().window_blocks_after_min × block_bytes × layers` | 用各层最小 window 估算 pinned window；max 未暴露 |
| `ram.state_host_mib` | `memory_summary().host_state_occupied_slots × state_image_bytes` | host State 占用估算 |
| `ram.staging_mib` | `prefill_stage_observation().arena_bytes` | prefill host stage arena（`runtime_policy_observation.h`） |
| `policy.mode` | `control.mode` | 控制器在跑模式（auto/stable/performance） |
| `policy.source` | repeatable 激活时 `"repeatable"`，否则 `"controller"` | 与 resolver 当前请求一致 |
| `policy.repeatable` | `resolve_repeatable_policy(false, 0).active` | NINFER_REPEATABLE 的请求状态（接线前也反映 env 请求） |
| `policy.explicit` | repeatable 激活时 20 个 override 的 env 名 | 未激活为空数组 |
| `policy.fallbacks` | `Engine::tier_policy_fallbacks()`（ModelInstance 启动事件 + 实时 Program/QSA/进程事件） | task-48/58：只发布实际发生的事件；无事件时为空数组；token 见 §2.4 |
| `counters.kv_restored` | `memory.kv_fetched_pages` | 现有 live fetch 计数，作为 restore 页数的等价代理 |
| `counters.kv_fetched_pages/spilled_pages/fetched_bytes/spilled_bytes` | `MemorySummary` 同名字段 | 真实 live 计数（扩展字段） |
| `vram.target_free_mib` | `Engine::tier_memory_observation()` ← `kTierVramBandHighBytes`（`tier_budget.h`） | task-39：VRAM gate 的 facts 始终把 target_free 留 0，solver 用默认高带 1300 MiB；这是 plan 的真实 target |
| `ram.expert_arena_mib` | `Engine::tier_memory_observation()` ← `ModelInstance::tier_plan`（`core::TierPlan`）的 `HostExpertArena + HostReadahead + HostSecondChance` 三行 grant 之和 | task-39：正是 attach 构建 expert tier 的 arena 字节（routed/预取/second-chance 三项）；无 expert tier 时 0 是真实值 |
| `ram.qsa_slot_table_mib` | `Program::qsa_host_tier_bytes().slot_table_bytes`（`program.cpp`） | task-39：每个 tiered layer 的映射 slot table `n_blocks × sizeof(int32)` 之和；device-resident/legacy host pool 0 |
| `ram.qsa_index_host_mib` | `Program::qsa_host_tier_bytes().host_index_bytes`（`program.cpp`） | task-39：按各层实际 host 标志与几何（BF16 256B/block、int8 128B、int4 64B；int8/int4 scale；coarse n/4×132B）求和 |
| `counters.qsa_slot_misses` | `Engine::tier_memory_observation()` ← `ops::detail::qsa::qsa_tier_counters().slot_misses` | task-39：GPU `slot<0` host-fallback 读取计数（进程级原子；0 为真实） |
| `counters.qsa_window_hits` | `Engine::tier_memory_observation()` ← `qsa_tier_counters().demand_window_hits` | task-39：demand 路径首次整矩形 resolve 被接受的次数（现有最接近 window-hit 的计数；不是 pinned-window 命中计数） |
| `counters.qsa_backing_reads` | `Engine::ssd_tier_observation()` ← `SsdTierStats.counters.qsa_backing_reads` | task-39：host tier backing 读回计数（经 `QsaStreamRuntime::ssd_counters()` 汇总） |
| `counters.kv_spill_freed` | `Engine::ssd_tier_observation()` ← `Program::kv_spill_status().spilled_bytes` | task-39：已 spill 到 SSD 文件的逻辑字节（=由 spill 归还 host arena 的字节）；单位 bytes；未 spill 过为真实 0 |
| `counters.checkpoint_replica_dropped` | `Engine::tier_memory_observation()` ← `Program::state_replica_counts().host_backed_device_replicas_dropped` | task-39：host-backed checkpoint 的冗余 Device replica 累计丢弃数（host 副本保留） |
| `vram.used_mib` | `Engine::tier_memory_observation()` ← `device_memory_snapshot(impl_->options.device)` 的 `total_bytes - free_bytes` | task-43：一次实时 `cudaMemGetInfo`（读前切换设备、读后恢复）；读失败或 `total<free` 时保持 unobserved，不造假 0 |
| `vram.reserve_mib` | `Engine::tier_memory_observation()` ← `ModelInstance::tier_vram_reserve_bytes()` | task-43：`construct_model_once()` 最终 `solve_tier_budget()` 的 `tier_plan.vram.reserve_bytes`（gate 赋值之后）持久化到 `tier_vram_reserve_bytes_`；仅遥测，无策略读取 |
| `ram.expert_pinned_mib` / `expert_pageable_mib` | `Engine::tier_memory_observation()` ← `HostExpertResidency::pinned_bytes()` / `arena_bytes()` | task-43：`pinned = min(pinned_bytes, arena)`，`pageable = arena - pinned`；无 host expert tier 时 0/0 是真实 0 |
| `counters.kv_spill_need` | `Engine::ssd_tier_observation()` ← `SsdTierStats.counters.spill_need` | task-43：`HostKVExtentStore::spill_redundant()` 在拿到 spill 文件后累计一次 need 事件（等价于 `[spill] need=...` 日志条数）；经 `Program::ssd_tier_stats()` 覆盖进 `SsdCounters.spill_need`；未 spill 过为真实 0；`kv_spill_freed` 同处覆盖为 `KVSpillFile::spilled_bytes()` |

task-43 之后，仍未观测（JSON null + `unobserved`）的只剩：

- 无 SSD store 时 `ssd.*` 字节字段（`free/headroom/qsa_*/spill_*/stale_files`）与无 graph 时的
  `vram.graphs_mib`：确实没有对象/来源，保持 null；ssd counters 只要 Program 存在仍可观测。
- `vram.used_mib`：仅当 `device_memory_snapshot()` 抛错（`cudaMemGetInfo` 失败）或瞬时 `total < free`
  时保持 null。不存在“未测却报 0”的路径。

### 2.3 剩余字段的引擎侧精确 patch（task-43 已应用前四项；`policy.fallbacks` 由 task-48/58 应用）

| 目标字段 | 引擎侧来源/改法 |
|---|---|
| `vram.used_mib` | **已由 task-43 应用**：`Engine::tier_memory_observation()` 调 `device_memory_snapshot(impl_->options.device)` 计算 `total-free`；`control.cpp` 在 `vram_used_observed` 时填入 |
| `vram.reserve_mib` | **已由 task-43 应用**：`construct_model_once()` 最终 solve 后写 `ModelInstance::tier_vram_reserve_bytes_`，getter `tier_vram_reserve_bytes()`；Engine 读取并转 MiB |
| `ram.expert_pinned_mib` / `expert_pageable_mib` | **已由 task-43 应用**：`HostExpertResidency` 新增 `arena_bytes()`/`pinned_bytes()` 只读 getter；`Engine::tier_memory_observation()` 计算 `pinned` 与 `arena-pinned` |
| `counters.kv_spill_need` | **已由 task-43 应用**：`HostKVExtentStore` 新增 `spill_need_count()`（`spill_redundant` 持有 spill 文件时每次 need 事件 +1）；`Program::ssd_tier_stats()` 覆盖 `SsdCounters.spill_need`/`spill_freed`；Engine 设 `kv_spill_need_observed=true`。注意：这是 need **事件次数**，不是字节数 |
| `policy.fallbacks` | **已由 task-48/58 应用**：`Engine::tier_policy_fallbacks()` 汇总启动期 `ModelInstance::tier_policy_fallbacks_`、实时 Program/QSA 信号和进程级 `tier_policy_events` 计数；`control.cpp` 每帧转发到 `TierStateObservation::policy_fallbacks`。无实际事件时为空数组，不造假 |

### 2.4 `policy.fallbacks` 实际事件来源（task-48 / task-58）

#### 启动期（ModelInstance，`model_instance.cpp`）

`construct_model()` 在入口清空 thread-local 事件缓冲，`record_tier_policy_fallback()` 去重并保序，
成功返回时由 `finish_with_fallbacks` 写入 `ModelInstance::tier_policy_fallbacks_`。只在事件真实
发生时记录：`vram_fixed_tight_baseline`、`vram_tight_baseline`、`kv_device_lowered`、`ec_reduced`、
`vram_reserve_lowered`、`vram_below_band`、`tree16_scratch_blocked_chain`、`ssd_store_capped`、
`ssd_store_refused`、`ssd_qsa_backing_grow_refused`、`ssd_spill_grow_refused`、
`f14_expert_cache_shrink`、`f19_expert_cache_regrow`、`graph_capture_skipped`、
`program_kv_min_capacity_recovery`、`qsa_non_streamed_paged_kv`、`routed_experts_streamed`、
`routed_experts_host_ram`、`routed_experts_artifact`。

#### 实时与进程级（`Engine::tier_policy_fallbacks()`）

| token | 实际来源 |
|---|---|
| `graph_released_for_memory` | `Program::decode_graphs_released()`（内存释放后 decode 永久走 eager，或重捕获失败） |
| `graph_eager_fallback` | `Program::decode_graphs_enabled() && !has_captured_decode_graphs()`（graphs 可用但没有安装任何 family） |
| `ssd_store_refused` | `Program::ssd_tier_stats()` 的 QSA/spill refusal_count>0 或 refusal 为拒绝原因 |
| `ssd_qsa_backing_grow_refused` / `ssd_spill_grow_refused` | 对应 grow-refusal 计数 > 0 |
| `qsa_pageable_tier_fallback` | 进程级 `qsa_tier_counters().pageable_fallbacks > 0` |
| `qsa_resize_ssd_refused` | engine-core 的 QSA resize SSD 拒绝快照 > 0（task-57） |
| `graph_family_evicted` | **task-58**：`graphs.cpp::evict_graph_family_for_wddm()` 实际清空一个非空 graph family（由 `wddm_graph_admission_gate()` 在 instantiate 前 free < 192 MiB 时触发；正在实例化的 active family 受保护） |
| `restore_skipped_low_vram` | **task-58**：`context_cache/resource_manager.h::wddm_restore_admission_detail::allowed()` 中 `wddm_restore_vram_ok()` 返回 false（Windows 任一设备 free < 256 MiB）时，`restore_from_cache` 返回 cache miss 并回退 prefill |

`graph_family_evicted` / `restore_skipped_low_vram` 的计数定义在 `tier_budget.h` 的
`tier_policy_events` 命名空间（inline 函数内 static atomic，跨 TU 单实例、进程级、事件发生前为 0），
由事件现场立即 `fetch_add(1)`；`Engine::tier_policy_fallbacks()` 末尾调用
`append_process_fallbacks()` 追加 token。`tier_vram_admission()` 的
`evict_graphs_before_instantiate` / `allow_restore` 只是准入决策，不是已发生的事件，不能单独作为
fallback 发布。计数是进程级（与 QSA 计数同语义），多 engine 进程里可能反映其他 engine 的实际事件；
没有回退时 `fallbacks` 保持空数组 `[]`。

---

## 3. `request_done` JSONL（schema 27）与引擎侧 patch

### 3.1 新增字段（typed，追加，不删改旧字段）

| JSON 路径 | 类型 | 当前来源（已实现） | 未观测时 |
|---|---|---|---|
| `speculative.draft_ms` | number \| null | `GenerationMetrics::speculative_draft_ms`（`generation_service.h`；引擎 patch 后由 `result.speculative.draft_ms` 填） | `null` |
| `memory.kv_in_vram_bytes` | integer | `engine_->memory_summary().kv_payload_bytes`（请求完成时 gauge） | 恒为整数；无 Device KV 时为 `0`（真实 0） |
| `memory.copies_declined` | integer \| null | `GenerationMetrics::copies_declined`（引擎 patch 后填） | `null` |
| `cpu_experts` | integer \| null | `GenerationMetrics::cpu_experts`（引擎 patch 后填；`0` 是真实值） | `null` |
| `tier_fallback` | string | serve 侧从已有 typed outcome 推导（见下）；引擎 token 到达后优先 | `"none"` |

`tier_fallback` serve 推导优先级（`generation_service.cpp::run()`，已实现）：

1. `scheduling.replay_restores != 0` → `"replay_restore"`
2. `scheduling.snapshot_restores != 0` → `"snapshot_restore"`
3. `scheduling.direct_restores != 0` → `"direct_restore"`
4. `admission.fallback_reason == CapacityLimit` → `"admission_capacity"`
5. 否则 `"none"`

保留的引擎精确 token：`"qsa_demand"`、`"host_uva"`、`"spill_restore"`（由 §3.3 的 patch 提供；
到达后由 `generation_service.cpp` 覆盖 serve 推导值）。

- `kv_in_vram_bytes` 是**完成时引擎 gauge**（`MemorySummary.kv_payload_bytes`），不是严格按请求
  归属；C>1 并发时为共享读数，务必按 schema 说明解读。streamed QSA 下主 KV authority 在 host tier，
  该字段只覆盖 legacy/paged 设备平面。
- pretty 运维日志（`operational_log.cpp::render_request_done/render_throughput`）**未改**：没有新增
  pretty 字段、没有改变分组/文本契约；新信息只在 JSONL。
- `server_start` / `startup_config` / `throughput` 的 JSON 结构未改。

### 3.2 引擎侧 patch：`draft_ms`、`copies_declined`、`cpu_experts`、引擎 `tier_fallback`

**A. `speculative.draft_ms`**

1. `include/ninfer/types.h` `SpeculativeStats`（`:1134`）加：
   `double draft_ms = 0.0; ///< per-request draft wall/event ms (0 = not measured)`
   并同步 `gateway` 的 `generation_service.cpp` 映射。
2. `src/models/common/text_arch/program/decode.cpp`：
   - MTP round 在 `:2507-2556` 的 `round_graph` 分支/`SpeculativePhase::Draft` 分支外包
     `std::chrono::steady_clock`（或 CUDA event）：在 `execution::mtp_decode_batch(...)` 前后取
     时间差，累加到本批每个 lane 的 `request.speculative_stats.draft_ms`（与 `:2666` / `:3209`
     的 `accepted_per_position` 累加同一位置）。
     **注意**：`round_graph=true`（`NINFER_MTP_ROUND_GRAPH` 默认开启的 merged Round）把
     verify+accept+draft 融在一个 graph 里，host 括号只能测整个 fused round；要么该路径不细分
     （可记 `null`/仅计 eager Draft 分支），要么在 graph 内加 CUDA event 精确切分，二者需在 schema
     说明中写清。
   - DFlash/DFlash2 draft 调用在 `:2944`、`:3125` 的 `execution::dflash_decode_batch`；可同样括时间，
     或复用 `execution/draft.cpp:1969` 已有的 `cudaEventElapsedTime(draft_ms, timer.begin, timer.split)`。
3. `engine_core.h`：`request->speculative_stats` 已在完成/中止路径 `std::move` 进
   `result.speculative`（`:1248` 等），无需额外传递。
4. `src/serve/generation_service.cpp`（serve 侧，本任务可在引擎字段就绪后加一行）：
   `outcome.metrics.speculative_draft_ms = result.speculative.draft_ms;`
   （当前故意不设 → JSON `null`。）

**B. `memory.copies_declined`**

- 语义建议：本请求三层路径上**被拒绝的专家/KV 拷贝数**（host tier seat claim/pin 拒绝、prefill
  host-stage refusal、checkpoint 导出/恢复拷贝拒绝）。Strata 的 `cache_refused` 是 KQP cache
  拒绝拷贝计数，ninfer 没有同名逐请求量。
- 落地：
  1. `include/ninfer/types.h`：`SpeculativeStats` 或新 `GenerationTierStats` 加
     `std::uint64_t copies_declined = 0;`；`GenerationResult` 带出。
  2. 计数点：`execution/expert_stream.cpp:4839`（`PrefillStageObservation.refused` 已计数）；
     host-tier seat claim/pin 拒绝处（`expert_stream.cpp:6323` 注释描述的
     “host->ensure() declined it (claim returns no slot)”、`host_expert_residency.h:3312` spill
     routes with no seat）；`host_leg_refused_` 置位处（`expert_stream.cpp:4541/4581/4586/4605/4657/4674`）
     视语义计入“拒绝的搬运”；checkpoint 拷贝拒绝点由 task-35 范围决定。
  3. `engine_core.h` 在提交/中止时把 per-request 值带出；`generation_service.cpp`：
     `outcome.metrics.copies_declined = result.speculative.copies_declined;`（引擎字段就绪后加）。
- 在语义与计数点未定前 JSON 保持 `null`，不伪造 0。

**C. `cpu_experts`（per request，C>1 尽量分 lane）**

1. 计数源：`execution/ffn.cpp` 的 CPU half 调用 `host_routed_ffn`（`:745`）与
   `split_host_routed_ffn`（`:2835`）。在两函数入口/路由循环处按 CPU 实际计算的 route/expert 数
   累加一个进程原子计数（可放在 `partition_counters.h` 的 `partition_detail` 或新 header；
   现有 `:2964` 的 `static cpu_half_calls` 只是节流打印，不可复用）。
2. 逐请求归属：
   - **C1（单 lane）**：`engine_core.h` 的 `RequestRecord` 在准入时记录 `cpu_experts_begin`，完成/
     中止时取差值写入 `GenerationResult` 新字段 `cpu_experts`；`generation_service.cpp` 设
     `outcome.metrics.cpu_experts = result.cpu_experts;`。
   - **C>1**：同一 batch 多请求共享 CPU half，全局差分无法归属；需把 lane/请求上下文传进
     ffn/ExpertStream（如 per-lane 原子数组），或先只在 C1 发布、C>1 保持 `null`（或标记
     `cpu_experts_scope: "process"` 的额外字段）。建议第一版 C1-only 并在 schema 说明。

**D. `tier_fallback` 的引擎精确 token**

- `qsa_demand`：`qsa_layer.cpp` 的 demand 分支（`:600` `demand_paging_enabled()` 分支、`:652-719`
   fallback D2H 分支；`tier_window_direct=false`）置 per-request 标志/计数，经
  `QsaStreamRuntime`/`text_arch` 请求统计带出。
- `host_uva`：`NINFER_QSA_SAFE_HOST_FALLBACK` 的 slot<0 host window 读（`qsa_layer.cpp:883-905`
  的 `stream_gqa.host_slot_table` 路径；`kv_stream.cu` 未解析 host fallback）置标志。
- `spill_restore`：`host_kv_store.h` 的 `restore` 路径 / `checkpoint_import` 从 spilled 页恢复时置标志。
- plumbing：在 `include/ninfer/types.h` 的 per-request 统计（`SpeculativeStats` 或新
  `GenerationTierStats`）加 `std::uint32_t tier_fallback_mask`/string；`engine_core.h` 带出到
  `GenerationResult`；`generation_service.cpp` 在 serve 推导值之后若引擎给出非空 token 则覆盖。
  这些点在 `execution/**`、`qsa/**`、`program/storage/**`，不在本任务写范围。

### 3.3 schema 版本与消费者镜像（**需要 lead/其他任务补一处**）

`kRequestLogSchemaVersion` 已升到 27（`src/serve/request_log.h`），`docs/serving.md` 已同步到 v27。
但 `tools/bench/run_serve_corpus.py:90` 仍镜像 26：

```python
SERVER_LOG_SCHEMA_VERSION = 26
SERVER_LOG_SCHEMA_VERSIONS = frozenset({23, 24, 25, SERVER_LOG_SCHEMA_VERSION})
```

`tools/` 不在本任务写范围，**未修改**。真实 `run_serve_corpus.py` 运行会以
`schema_version in {23,24,25,26}` 拒绝 v27 日志；需在 `tools/bench/run_serve_corpus.py` 改成：

```python
SERVER_LOG_SCHEMA_VERSION = 27
SERVER_LOG_SCHEMA_VERSIONS = frozenset({23, 24, 25, 26, SERVER_LOG_SCHEMA_VERSION})
```

并同步 `tools/bench/README.md:210` 的说明与 `tools/bench/ttft/README.md`（如列了版本）。不修改
tools 时，`tests/test_serve_corpus.py` 因用同一 `corpus.SERVER_LOG_SCHEMA_VERSION` 合成夹具仍自洽。

### 3.4 兼容性

- 旧 JSONL 消费者会把新字段视作未知而忽略；`null` 表示“引擎尚未发布该测量”，不是 0。
- pretty 日志：无变化。
- `/control/state`：新增兄弟键 `tiers`；`controller`/`recipe`/`loop`/`runtime` 均未改。
- 显式 operator env：除 §1.2 的 20 个数值相关自适应开关（repeatable 激活时被固定）外，预算与
  几何配置不受影响。

---

## 4. 测试与验证

### 4.1 host 单测与集成测试（已写）

纯头 `tests/runtime/test_repeatable_mode.cpp` 已用
`g++ -std=c++17 -Wall -Wextra -Werror -I src tests/runtime/test_repeatable_mode.cpp` 独立编译
运行通过（`test_repeatable_mode: all checks passed`，含 task-38 新增的 `[tier-plan]` banner /
warning 精确字符串断言）。`test_normalize_repeatable.cpp` 需要链接 `ninfer_engine ninfer_core`
与项目构建，`test_three_tier_telemetry.cpp` 需要链接 `ninfer_serve`，本次未编译运行；其余 ctest
也未运行。

- `tests/runtime/test_repeatable_mode.cpp`（已注册 `ninfer_repeatable_mode_test`，
  `tests/cmake/RuntimeTests.cmake:104-105`）：`tier_plan.fixed`/各 `allow_*` 断言、20 项覆盖
  精确匹配、默认 OFF 的 `tier_plan.fixed=false`；task-38 新增 `format_repeatable_banner`
  （`[tier-plan] mode=repeatable fixed_tier_plan=1 draft_tokens=7 verify_rows=8 overrides=20
  spill_pct_conflict=0`）与 `format_repeatable_spill_conflict_warning` 的精确断言。
- `tests/runtime/test_normalize_repeatable.cpp`（新，task-38 集成测试）：
  - 调用真实 `ninfer::runtime::normalize_engine_options()`（`artifact_path` 为空、`NINFER_CONTROLLER_RECIPE=0`、
    `context_cache.host_capacity_bytes=0`，避免任何 CUDA 查询与 Host 预算派生）；
    `EnvBackup` 在 main 结束恢复全部相关 env。
  - 默认 OFF：`NINFER_HEAT_POLICY=1`/`NINFER_MTP_SPEC_COST=1` 等既有值不被改，draft 15 不变，
    无新 env 写入。
  - `NINFER_REPEATABLE=0`：同 OFF。
  - `NINFER_REPEATABLE=1`：draft 15→7、20 项 env 精确值（heat/CPU/prefill/verify/prefetch/spill
    slots=64）。
  - `NINFER_REPEATABLE=true`：draft 8→7、MTP 5→5。
  - 显式 operator/recipe 值（`NINFER_HEAT_POLICY=1`、`NINFER_HEAT_SWAP_BUDGET=192`、
    `NINFER_MTP_SPEC_COST=1`、`NINFER_PREFETCH=1`）被 repeatable 覆盖为 `0`。
  - `NINFER_EXPERT_SPILL_PCT=50`：不被 unset，`NINFER_EXPERT_SPILL_SLOTS` 仍写 `64`，resolver
    报 `expert_spill_pct_present`，banner 含 `spill_pct_conflict=1`。
- `tests/runtime/test_three_tier_telemetry.cpp`（新）：
  - `tier_state_json` 默认形状：`vram/ram/ssd/policy/counters/unobserved` 存在；无来源字段为 null；
    `unobserved` 列出相应路径；policy 默认 `mode=auto/source=controller/repeatable=false`。
  - 填充观测：MiB 数值、`qsa_slots` 整数、policy explicit 数组、kv counters、已观测字段离开
    `unobserved`。
  - `format_request_done_json`：schema_version == 27 且等于 `kRequestLogSchemaVersion`；
    `speculative.draft_ms=12.5`；`memory.kv_in_vram_bytes=4194304`、
    `memory.copies_declined=7`；`cpu_experts=0`（真实 0 不为 null）；`tier_fallback="snapshot_restore"`；
    默认 outcome 时 `draft_ms/copies_declined/cpu_experts` 为 null、`kv_in_vram_bytes=0`、
    `tier_fallback="none"`。
  - task-39：新增 `vram.target_free_mib=1300`、`ram.expert_arena_mib`、`ram.qsa_slot_table_mib`、
    `ram.qsa_index_host_mib`、`counters.qsa_slot_misses=0`（真实零）/`qsa_window_hits`/
    `qsa_backing_reads`/`kv_spill_freed`/`checkpoint_replica_dropped` 的填充断言；
  - task-43：默认观测下 `vram.reserve_mib`/`ram.expert_pinned_mib`/`expert_pageable_mib`/
    `counters.kv_spill_need` 仍为 null；填充观测新增 `vram.used_mib=20480`、`vram.reserve_mib=700`、
    `ram.expert_pinned_mib=16000`、`ram.expert_pageable_mib=3000`、`counters.kv_spill_need=4` 的断言，
    并断言这 5 项离开 `unobserved`（仍留 `ssd.qsa_capacity_mib` 等无来源字段）。

**注册片段（需加到 `tests/cmake/ProductTests.cmake`，与 `:65-67` 的
`ninfer_runtime_control_test` 同区；本任务未改该文件）：**

```cmake
ninfer_add_test(ninfer_three_tier_telemetry_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_three_tier_telemetry.cpp"
  LIBRARIES ninfer_serve)
```

**task-38 normalize 集成测试注册片段（需加到 `tests/cmake/RuntimeTests.cmake`，与
`ninfer_sampling_defaults_test` 的 `LIBRARIES ninfer_engine ninfer_core` 同型；本任务未改 cmake）：**

```cmake
ninfer_add_test(ninfer_normalize_repeatable_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_normalize_repeatable.cpp"
  LIBRARIES ninfer_engine ninfer_core)
```

（`test_repeatable_mode.cpp` 的注册已在 `tests/cmake/RuntimeTests.cmake`：）

```cmake
ninfer_add_test(ninfer_repeatable_mode_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_repeatable_mode.cpp")
```

### 4.2 验证命令（由 lead/verifier 执行；本次未运行）

```powershell
# 1) host 单测（构建目录按现场 CMakePresets 选择；以下是已注册/注册后的 ctest 名）
cmake --build build-win-tests --target ninfer_repeatable_mode_test ninfer_normalize_repeatable_test ninfer_three_tier_telemetry_test ninfer_request_log_test ninfer_runtime_control_test
ctest --test-dir build-win-tests -R "ninfer_(repeatable_mode|normalize_repeatable|three_tier_telemetry|request_log|runtime_control)_test" --output-on-failure

# 1b) repeatable 启动日志（真实引擎，lead/verifier 用）：
#     NINFER_REPEATABLE=1 <serve 启动> 2>&1 | findstr /C:"[tier-plan]"
#     期望：[tier-plan] mode=repeatable fixed_tier_plan=1 draft_tokens=<D> verify_rows=<D+1> overrides=20 spill_pct_conflict=0
#     若 NINFER_EXPERT_SPILL_PCT 同时设置，额外出现 warning 行且 spill_pct_conflict=1；
#     未设 NINFER_REPEATABLE 时不得出现 [tier-plan] 行，draft_tokens 与基线一致（逐位不变）。

# 2) 启动 serve 后查 tiers（端口按启动参数）
curl.exe -s http://127.0.0.1:18500/control/state | python -c "import json,sys; t=json.load(sys.stdin)['tiers']; print(json.dumps(t,indent=2)); assert t['policy']['repeatable'] in (True,False)"
# 断言：vram/ram/ssd/policy/counters/unobserved 五段存在；未观测字段为 null 且在 unobserved 中

# 3) 打开 JSONL，跑一个请求后检查 request_done
#    serve ... --request-log-jsonl R:/tmp/req.jsonl
python -c "import json; [print(json.dumps({k:r.get(k) for k in ('schema_version','tier_fallback','cpu_experts')}, ensure_ascii=False), r.get('memory'), r.get('speculative',{}).get('draft_ms')) for r in map(json.loads, open(r'R:/tmp/req.jsonl',encoding='utf-8')) if r.get('event')=='request_done']"
# 断言：schema_version==27；memory.kv_in_vram_bytes 为整数；draft_ms/copies_declined/cpu_experts 在
#       引擎 patch 前为 null；tier_fallback 为允许 token
# 4) pretty 对照：req#<id> done 行与改动前逐字段一致（未新增 pretty 字段）
```

### 4.3 未完成 / 需 lead 决策

1. §1.3 接线已应用（task-38，env-only，默认 OFF）；是否默认开启 `NINFER_REPEATABLE` 仍由 lead
   在 A/B 后决定——本任务建议默认 OFF。
2. 是否补 `EngineOptions::deterministic_requested` + `--deterministic` CLI（env-only 已足够；
   CLI 需 `include/ninfer/types.h` + product config 改动，本任务写范围外；接线处已留注释，
   将来把 `resolve_repeatable_policy(false, ...)` 的第一个实参改为该字段即可）。
3. 预算数字是否/何时由 task-33 的 TierBudgetPlan 接管；本任务未改任何预算。
4. `tools/bench/run_serve_corpus.py` 的 schema 27 镜像（§3.3）。
5. 引擎侧 §2.3/§3.2 patch 的归属与排期（均未应用）。
6. 是否在 `ProductTests.cmake` 注册 `ninfer_three_tier_telemetry_test`（片段见 §4.1）。
7. 是否在 `RuntimeTests.cmake` 注册 `ninfer_normalize_repeatable_test`（片段见 §4.1）；注册后
   lead/verifier 需跑一次以确认 `normalize_engine_options` 的 host-only 路径（无 CUDA 查询）。
