# task-36：TierBudgetPlan 硬门禁与 #8817 / F14 运行期接线

- 任务：`task-36`（wddm-pin），基线 HEAD `224ccabdd`（已含 task-33/38 等 53b86d8f1 的三层轮次）。
- 设计依据：`docs/maintainer/three-tier-memory-design-2026-12-31.md` §4/§8；`docs/maintainer/strata-task-33-three-tier-budget.md`。
- 写范围：`src/runtime/engine/model_instance.cpp`、`host_arena_budget.h`、`tier_budget.h`、`src/core/decode_graph.cpp`、`src/models/common/text_arch/program/graphs.cpp`、`src/runtime/engine/context_cache/resource_manager.h`、`tests/runtime/`、`docs/maintainer/`。
- 未触碰：`qsa/**`、`execution/**`、`serve/**`、`program/storage/**`、`dflash2/**`、`controller_recipe.h`、`build-win/release/live`、`decode_graph.h`、`program_impl.h`、`model_instance.h`、`engine_core.h`。未跑 GPU/构建，未提交 commit。
- 默认标准不变：Auto expert-pool 稳态空闲带 **1300 MiB（[1200,1300]）**、WDDM governor LOW/HIGH **850/1100 MiB**、auto KV headroom **1024 MiB**、host expert arena **19000 MiB**、**full-pin=1**、SSD 2 GiB headroom、QSA window policy、显式 operator env 优先。

## 1. VRAM 从账本变为硬门禁

### 1.1 真实 EC floor（`expert_cache_window_floor_bytes`，model_instance.cpp:359）

`entry_bytes = probe.max_entry_bytes`（`describe_expert_cache(specs, capacity_bytes=256)`）与 `widest = max(spec.count)`；floor = `entry_bytes * widest`（一个完整 bank 窗口，与 `attach_expert_cache()` 中 `capacity/entry >= widest` 的 floor 同源）。spec 收集逻辑与 attach 一致（text layers + MTP，fused/split 三矩阵）；入口在 attach 之前调用，并在 attach 内用既有 `entry * widest` 复核。

### 1.2 预算阶段门禁（model_instance.cpp:8125–8426）

在 KV resolution 与 LOOP graph EC trim 之后、`attach_expert_cache` 之前，用 settled plan 构造 `VramTierFacts`：

- `free_bytes = conservative`（权重后实测，WDDM optimistic 预算时与原 planner 同一口径），`weights = storage_stats().device_capacity_bytes`；
- `workspace = anchor_fixed - state`（anchor_fixed = `minimum_device_reservation_bytes - minimum_pages*payload_stride`，已含 state_image_vmm_bytes/workspace/graphs/persistent 非 payload）；`state = min(state_image_bytes*anchor_state_slots, anchor_fixed)`；
- `other = kv_ledger`（`runtime_reservation_bytes - anchor_fixed - device_kv_payload_bytes`）；
- `kv_request = resolution.device_kv_payload_bytes`；`kv_min = min(kv_request, payload_stride)`（tiered auto；即一份 residency page）；否则 `kv_min = kv_request`；
- `kv_explicit = (kv_capacity.mode != Automatic) || kv_device_locked`；
- `ec_request/ec_explicit`：0 → 0/explicit；`kExpertCacheAuto` → auto（`ec_min = expert_cache_floor_bytes`）；其它 → explicit；`ec_min = expert_cache_floor_bytes`。

求解顺序（纯策略 `solve_vram_tier`，已由单测覆盖）：EC 降至 floor → KV device 降至 floor（仅 auto tiered）→ reserve 从 1300 降到 WDDM LOW 850 → 拒绝。门禁在 model_instance 中执行：

1. `solve_vram_tier` 返回 `rejected` → 打印 `[tier-gate] VRAM rejected: reason=... deficit=... MiB (...)`，抛 `std::invalid_argument("tier-plan VRAM hard gate rejected: ...")`，启动在分配 pool 前明确失败（不再继续）。`NINFER_ALLOW_OVERSIZED_POOL=1` 保留既有显式 oversubscription 逃生口：跳过拒绝与 EC 改写，只打 `[tier-gate] VRAM plan would reject ... keeps the request`。
2. `kv_reduced`（仅 `kv_capacity == Automatic && tiered_mode`）：按缺口向上对齐 payload_stride 计算 `release`，调用 `plan_kv_at(conservative - release, resolution.automatic_headroom_bytes)` 重新求解 KV；仅当 `resolved_tokens >= max_context && device_kv_payload_bytes <= gate.kv_device_bytes` 才接受，并保留 `available_after_startup_bytes`；日志 `[tier-gate] KV device lowered X -> Y MiB ... (host KV budget unchanged)`。最多 6 轮；重新求解失败/会降 token 时锁 KV（`kv_device_locked=true`，`kv_min=kv_request`）并重新求解，后续只能降 EC/降 reserve/拒绝。**KV 的运行期几何与门禁结果一致**（resolution 被替换并用于后续 finalize/attach）。
3. 最终 `ec_reduced` / explicit EC：当 `options.expert_cache_bytes` 是显式值且 `gate.ec_bytes < options.expert_cache_bytes`，把 `options.expert_cache_bytes` 改为 solver grant 并打印 `[tier-gate] expert cache X -> Y MiB ... applied before attach_expert_cache`（不是静默改写）。auto EC 不改 sentinel，由 `attach_expert_cache` 重复门禁决定。
4. 门禁最终 `vram_gate` 覆盖到 `[tier-plan]` 的 `vram:` 字段（`ec_min` 现在打印真实 floor；`kv_min` 打印一份 residency page 或锁定请求）。

### 1.3 attach_expert_cache 二次门禁（model_instance.cpp:561–611）

在 `plan_device_split`/named clamp 之后、`capacity`/capacity bet 之前，用实际 `free_bytes`（`read_device_free_sample(16MiB)`）与真实 `entry*widest` 再跑 `solve_vram_tier`：

- `fixed=0, kv_request=kv_min=kv_reserve_bytes, kv_explicit=true`（KV 计划已 settled，attach 内不改 KV）；
- `ec_request=requested, ec_min=entry*widest, ec_explicit=true`。

结果：

- `rejected` → `std::invalid_argument("tier-plan expert cache rejected: reason=... deficit=... bytes (free=..., kv=..., ec_request=..., ec_floor=...)")`；不再进入 capacity==0 的泛化错误。
- `ec_bytes < requested` → `[tier-gate] expert cache X -> Y MiB (free=... kv=... ec_floor=... reserve=... reason=... fallback=...)`，并把 `requested` 降到 grant，后续 `capacity_limit`/capacity bet/pool 都按该值构建，和 `plan_device_split` 使用同一个 free 读数。
- `NINFER_ALLOW_OVERSIZED_POOL` 存在时跳过该门禁（保持既有“命名预算不二度猜测”的逃生口）。
- 新参数 `requested_out`（默认 nullptr）输出门禁后的请求，供 F14 OOM shrink 重试。

### 1.4 显式 env 与默认路径

| 输入 | 行为 |
|---|---|
| 显式 EC（`--expert-cache`/`NINFER_EXPERT_CACHE_MB`/recipe profile 值） | 只降到 solver grant（不低于真实 EC floor）；`[tier-gate]` 明确记录 X→Y。若连 floor 都放不下（与 KV + WDDM LOW 冲突）→ 启动拒绝并给 deficit。`NINFER_ALLOW_OVERSIZED_POOL=1` 保持原请求。 |
| 显式 `--kv-capacity`（`KvCapacityMode::Explicit`） | `kv_explicit=true`，solver 不会降 KV；`ec` 先降到 floor，reserve 到 850，仍不足则 `reason=explicit_kv_vram_low` 拒绝。 |
| auto KV（tiered） | solver 先降 EC 到 floor，再降 KV device（重解 resolution，保 max_context）；再 reserve；最后拒绝。 |
| `--host-context-mib` / `NINFER_EXPERT_HOST_ARENA_MB` / `NINFER_HOST_FULL_PIN` | 与 task-33 相同：显式 host KV 不 cap；`later_host_bytes` 默认生效；arena/pin 只报告不静默改写。 |
| `NINFER_QSA_HOST_TIER_WINDOW` / QSA | 见 §2；plan 不再缩窗。 |

默认路径：task-33 实测默认 262K/C8/MTP 的 `[tier-plan]` 为 `kv_grant=2669 ec_grant=12224 used=20934 free_after=3116 rejected=0`（plan-time free_after，运行期状态/图/QSA 等额外分配后稳态 free≈1344.6 MiB）。求解器在该基线下保留 3116 MiB > 1300，**不会改写默认 12224 MiB EC**；`attach_expert_cache` 门禁（free≈18000 MiB 量级、KV reserve≈5.6 GiB、EC 12224）同样留出 >1300，不触发 `[tier-gate]`。只有 plan-time solver 的 free_after 真的落到 [850,1300) 时，显式 EC 才会被降到能留 1300（或 auto EC 由 attach 同式求解）；连 WDDM LOW 850 都不能满足则拒绝。GPU 默认回归仍需 lead 用实测 A/B 确认（见 §5）。

## 2. QSA window 估算与运行期一致性

- `tier_budget.h` 修正 `solve_ram_tier`：`window_floor = qsa_window_explicit ? request : min(qsa_window_floor_bytes, request)`；只在 `[floor, request]` 内缩窗；**不再有 plan-only 强制缩窗**（旧代码在 `window > room` 时直接把 grant 改写成 `room`）。窗口本身大于可用 RAM 时仅标 `qsa_window_below_floor`、reason `qsa_window_below_floor`，保持请求不变。
- `model_instance.cpp` 的 QSA 估算（L7740 附近）把 `qsa_window_floor_bytes` 设为 `qsa_pinned_window_bytes`（保守不缩）。因此 `[tier-plan]` 中 `qsa_window=grant/request` 相等；若 QSA window 挤压 arena/host KV，plan 报 `arena_spills` / `host_kv_grant` 下降 / `ram_pin_refused`，**不会出现 plan 缩窗而 runtime 仍用大 window 的不一致**。真正按预算缩窗（task-28 的 `qsa_stream_runtime` resize）落地后，调用方可把 floor 设为策略下限（如 32768 blocks），届时 plan 与运行期需一起使用该 floor。
- 新单测 `test_ram_qsa_window_never_shrinks_below_floor`：floor==request、explicit window、窗口大于可用 RAM 三种情况都不改写窗口；`test_ram_qsa_window_shrinks_before_host_kv` 仍覆盖允许缩到策略 floor 的纯策略路径。

## 3. #8817 运行期接线

### 3.1 graph 实例化前 <192 MiB 驱逐旧 graph

- `host_arena_budget.h:569–587` 新增线程局部 scoped hook：`WddmGraphAdmissionGate = bool(*)(void*, uint64_t)`、`wddm_graph_admission_gate/context`、`WddmGraphAdmissionScope`（构造安装、析构恢复，支持嵌套）。保持 `decode_graph.h` 公共签名不变（未改该头文件）。
- `src/core/decode_graph.cpp:202–236`：`DecodeGraphExecutable::instantiate()` 在 Windows、`cudaMemGetInfo` 成功且 `wddm_graph_needs_eviction(free, true)`（free < **192 MiB**）时，读取当前 thread-local hook；存在则调用它驱逐旧 graph，打印 `[graph] wddm admission: free=... < 192 MiB; evicting older graphs before instantiate` 与 `evicted=... free=... after eviction`。无 hook/非 Windows/读取失败保持原行为。
- `src/models/common/text_arch/program/graphs.cpp:101–158`：`WddmGraphAdmissionContext{ProgramImpl*, active_family}` + `wddm_graph_admission_gate()` + `evict_graph_family_for_wddm()`。Windows 下先 `cudaDeviceSynchronize()`，在 free <192 MiB 时按顺序驱逐 **非 active** 的旧 family：ordinary → speculative tier0 round → speculative forward → speculative finish → speculative round，直到 free ≥192 MiB；每驱逐一个打印 `[graph] wddm admission: evicted older <name> graph family; free=... MiB` 并清空其 profiles/definitions/topologies（`DecodeGraphExecutable` 析构即 cudaGraphExecDestroy）。被驱逐 family 的缺失是安全的 eager 回退（decode 用 `covers()` 预检；`ordinary_graphs` 缺失时对应 batch 走 eager）。tier0 family 被驱逐时同时清空 `speculative_round_tier0_source/rows`。
- 调用点（三处）：ordinary（L962）、MTP/DFlash round（L1328）、DFlash finish（L1389）都在 `instantiate_graph_family` 外层用 `WddmGraphAdmissionScope` 安装 hook，作用域结束即恢复。
- 默认路径：free ≥192 MiB 时 hook 完全不被调用（仅一次 `cudaMemGetInfo`），无日志、无驱逐；`NINFER_GRAPH_TRACE` 等不变。

### 3.2 restore 前 <256 MiB 跳过

- `src/runtime/engine/context_cache/resource_manager.h:38–85`：`wddm_restore_admission_detail::allowed("before conversation-cache restore")`。Windows 下 `cudaGetDeviceCount` 后逐卡 `cudaSetDevice + cudaMemGetInfo`，任一卡 `!wddm_restore_vram_ok(free, true)`（free < **256 MiB**）→ 打印 `[lmcache] restore declined: WDDM admission before conversation-cache restore (device=D free=... MiB < 256 MiB)` 并返回 false；退出前恢复原 current device。非 Windows / 无卡 / 查询失败（CPU host 测试）→ 放行（unknown != tight）。
- 调用点（L501–504）：`restore_from_cache()` 在 `loop_restore_enabled` 与空 prompt 检查之后、cache fetch/transfer 之前调用；返回 `std::nullopt` 是普通 cache miss，后续走 normal prefill，不会 500、不会触发 export/失败路径。
- 默认路径：free ≥256 MiB 或非 Windows 无行为变化；host 单测无 GPU 时查询失败放行。

## 4. F14 OOM shrink / regrow 运行期接线

### 4.1 OOM shrink（model_instance.cpp:8446–8562）

在 `construct_model_once` 的 `attach_expert_cache` 调用外增加重试循环：

- 识别分配失败：`std::bad_alloc`，或 `std::exception::what()` 含 `vmm_pool` / `out of memory` / `OutOfMemory` / `CUDA_ERROR_OUT_OF_MEMORY` / `cudaErrorMemoryAllocation`；逻辑错误（`invalid_argument` 等）不重试。
- 每次失败用 `wddm_oom_shrink_next(current, oom_attempts)`：前 16 次 15/16，之后 3/4，最多 32 次（`kWddmOomShrinkMaxAttempts`）；`current` 优先取 attach 通过 `requested_out` 输出的门禁后请求（auto split 也拿到实际值），否则取命名 `options.expert_cache_bytes`。
- 计算 `floor = expert_cache_window_floor_bytes(*instance)`；`next == 0` 或 `next < floor` → 打印 `[tier-gate] expert cache OOM at ...; shrink target is empty or below the ... MiB window floor - giving up` 并回抛原异常。
- 成功缩容则 `options.expert_cache_bytes = next`，`instance->expert_cache.reset()` 清理半成品，打印 `[tier-gate] expert cache allocation failed at X MiB (...); shrinking to Y MiB (attempt n/32, floor F MiB)`，重新进入 attach（`attempted_request=0`）。命名与 auto 预算在真实 OOM 下均走此路径（有日志，非静默）；`NINFER_ALLOW_OVERSIZED_POOL` 只跳过 tier gate，不跳过 OOM shrink。

### 4.2 regrow（model_instance.cpp:8564–8605）

- 记录首次 OOM shrink 前的请求 `original_oom_request`；attach 成功后、Program/任何 decode graph 创建前，若 `cudaMemGetInfo` 成功，调用 `wddm_expert_cache_regrow_target(free_bytes, 1300 MiB band high, current, original)`：只有 free > want+512 MiB 且回涨增益 >256 MiB 才给出目标（保留 128 MiB）。
- 目标大于当前时调用 `instance->resize_expert_pool(target, /*allow_graph_release=*/false)`（此时无 Program/无 graph，静态 host seat 路径会自行 replan）；成功更新 `options.expert_cache_bytes` 并打印 `[tier-gate] F19 expert cache regrow X -> Y MiB (free=..., original request=...)`；失败/租约忙 catch 后打印 `[tier-gate] F19 expert cache regrow deferred: ...`，保留可用的小 pool，不失败启动。
- 运行期 WDDM 压力后的池恢复仍由既有 `engine_core.h` 的 `apply_pending_wddm_recovery()` 把 pool 恢复到 pre-pressure baseline（`resize_expert_pool_checked(plan.pool_bytes)`），未改 engine_core；F14/F19 的 startup 一次性 shrink/regrow 不改变该路径。若未来要把 regrow 接入运行期 idle governor，应在 engine_core 的恢复回调中按同一 helper 条件调用，并同步静态 seat replan（不在本 task 写范围）。

## 5. 测试与验证

已执行（独立 MSVC，非 build-win）：

```text
test_tier_budget.cpp /std:c++latest /W4 -> ok (exit 0, 25 tests including new QSA conservative test)
test_host_arena_budget.cpp /std:c++latest /W4 -> ok (exit 0, includes new WddmGraphAdmissionScope test)
model_instance.cpp cl /TP /Zs ... -> exit 0 (also /W4: no C4477/C4473 format warnings)
decode_graph.cpp cl /TP /Zs ... -> exit 0
program/graphs.cpp cl /TP /Zs ... -> exit 0
tests/runtime/test_resource_manager.cpp cl /TP /Zs ... -> exit 0
git diff --check -> 0
```

新增/变更测试覆盖：

- `test_tier_budget.cpp::test_ram_qsa_window_never_shrinks_below_floor`：floor==request / explicit window / 窗口大于可用 RAM 都不改写 window，标 `arena_spills` 或 `qsa_window_below_floor`；原 `test_ram_qsa_window_shrinks_before_host_kv` 仍验证允许缩到 floor 的纯策略。
- `test_host_arena_budget.cpp::test_wddm_graph_admission_hook_scope`：默认 null、安装、嵌套覆盖、析构恢复。
- 硬门禁（model_instance/attach/decode_graph/resource_manager）无 GPU 单测，靠单 TU 编译 + 已有纯策略测试覆盖算法；GPU 默认回归需 lead 执行。

需 lead 执行的回归/验证：

1. 默认 262K/C8/T1（q4native recipe）：启动应看到 `[tier-plan] ... plan: rejected=0 reason=ok`；若出现 `[tier-gate] expert cache X -> Y` 或 `[tier-gate] KV device lowered`，记录 X/Y 与 A/B（这是 1300 带严格化）；确认无意外启动拒绝。
2. 显式 `--expert-cache`/`NINFER_EXPERT_CACHE_MB` 紧预算：验证 `[tier-gate] expert cache X -> Y ... applied before attach_expert_cache`、pool capacity 与实际 free_after 落 [1200,1300]（或 WDDM LOW 850 约束）；`NINFER_ALLOW_OVERSIZED_POOL=1` 应保持请求。
3. 显式 KV auto/explicit 的边界：降 KV device 日志 + resolved tokens 仍 ≥ max_context；显式 KV 不可行应明确 `tier-plan VRAM hard gate rejected` 而不是继续。
4. QSA：`[tier-plan] ... qsa_window=grant/request` 应始终相等（本任务保守不缩）；`[tier-plan] qsa_window_reduced=0`；与 `[qsa-stream] host_tier` 实际 window 对比一致。
5. #8817：在 Windows 上人工把某卡压到 <192 MiB 后触发 graph recapture，确认 `[graph] wddm admission ... evicted older ... family` 且无 Event 153；把 free 压到 <256 MiB 时发起 conversation cache restore，确认 `[lmcache] restore declined: WDDM admission ...` 且请求按 cold prefill 成功（不是 500）。
6. F14：可在测试桩/实验注入 `vmm_pool` OOM 或 `std::bad_alloc`（非生产 GPU 路径）验证 shrink 日志与 15/16→3/4 序列、floor 保护、重试后成功；regrow 条件（free >1300+512MiB）在 startup OOM 后验证一次性回涨日志或 `regrow deferred`。

## 6. 风险与边界

- **硬门禁对默认 EC 的严格化**：gate 用 `free - KV - EC - 1300` 判定；task-33 默认基线 plan-time free_after=3116，因此默认 EC=12224 不会被降。若某些场景 plan-time free_after 落在 [850,1300)，显式 EC 会被下调至留出 1300（可能几十至几百 MiB），或在 auto EC 下由 attach 同式求解；这是“保留 1300 带”的直接结果，但可能改变 pool 大小与性能；需 lead 以 24-id/PPL/吞吐 A/B 确认。`NINFER_ALLOW_OVERSIZED_POOL=1` 可保留旧行为做对照。若确认要保留 [1200,1300] 内的 1200 下限而不改写 EC，可把 reserve target 改为 band low 或让 solver 先降 reserve 到 1200；本轮按 lead 的“EC→KV→reserve，保留 1300 带”保持严格。
- **KV 重解可能改变 logical/resident 分布**：`[tier-gate] KV device lowered` 通过 `plan_kv_at` 重解，保证 tokens ≥ max_context 且 payload ≤ gate grant；host KV budget 不变。如果 host budget 无法承载多出来的 host pages，`plan_kv_at` 会降 logical；我们的检查拒绝该重解并锁 KV，最后可能拒绝启动/降 EC。默认场景不应触发（EC 12 GiB 与 KV 基线下通常 fit）。
- **EC floor 重复实现**：`expert_cache_window_floor_bytes` 与 attach 内的 specs 构建目前手工同步；若未来改 `ExpertBankSpec` 构造/角色集合，需同步两处（更彻底做法是把 attach 的 spec 构建抽成公共 helper，但本 task 为避免大改 attach 采用重复+同 probe 调用）。floor 只用于 admission，不改变 slot 计算。
- **attach 门禁只看 `free_bytes` 与 `kv_reserve_bytes`**：不把 `startup_planning_headroom_bytes` 单独当 reserve 之外再加；reserve=1300 替代了原先的 startup headroom 作为下限，但 `plan_device_split` 仍用 startup headroom 算 auto/named 初始值，随后 gate 再收紧；两者口径在日志中分别可见（`[budget][split]` 与 `[tier-gate]`）。若某 run 的 startup_planning_headroom 配置大于 1300（如 2048），gate 的 1300 可能比原 headroom 更松，导致 pool 比旧逻辑略大；此属有意（1300 标准 vs 可配置 planning headroom），但需 A/B。可把 solver reserve target 设为 `max(1300, options.startup_planning_headroom_bytes)` 若要严格不放大旧 headroom；本轮未做，以免改变标准。
- **OOM 重试范围**：仅 `attach_expert_cache` 调用层；Program 创建阶段的 `DeviceAllocationError` 仍走既有 recovery（最小 KV capacity），不触发 EC OOM shrink。若 VMM OOM 发生在构造 `ExpertCache` 之后、host arena 分配等后续步骤，重试会重新做 attach（`instance->expert_cache.reset()` 已清理，host 资源在函数内局部清理）；host arena 已分配但抛出的罕见路径不在本次保证内（未实测）。
- **regrow 只在 startup 一次性**：需要 Program 之前 free 反弹 >1300+512MiB；正常运行期压力后的 pool 恢复依赖 engine_core 既有 WDDM recovery（恢复到 shrink 前 baseline，未改）。`resize_expert_pool(target,false)` 若被静态 seat/租约拒绝会 `regrow deferred`；不改变默认启动。
- **#8817 graph 驱逐会清空整个 family**：只驱逐非 active 的旧 family，decode 用 `covers()` 安全回退 eager；但在同时需要 ordinary fallback + speculative 的低显存场景，驱逐 ordinary 会让相应 batch 走 eager（性能换安全），不会用错图。`speculative_forward_graphs` 当前在 decode 中基本未直接使用；驱逐安全。
- **restore 检查成本**：每次 restore 尝试会 `cudaGetDeviceCount` + 逐卡 `cudaMemGetInfo`（Windows）；GPU 已初始化时开销很小但非零。host 无 GPU 测试查询失败立即放行；若多卡且某卡被其它进程压到 <256MiB，会跳过 restore（符合 Strata 语义）。
- **未提交**：所有改动为工作树修改/新增；当前 HEAD 仍 `224ccabdd`（收尾轮前）。`three-tier-memory-design-2026-12-31.md` 等 lead 文件未改。
