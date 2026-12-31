# task-33：三层统一预算求解器（VRAM + RAM）与 WDDM 准入

- 任务：`task-33`（wddm-pin），基线 HEAD `27f7ba00d`。
- 设计依据：`docs/maintainer/three-tier-memory-design-2026-12-31.md` §4（TierBudgetPlan 求解器）、§8（task-33 行）。
- 写范围：`src/runtime/engine/tier_budget.h`（新）、`src/runtime/engine/host_arena_budget.h`（复用，未改）、`src/runtime/engine/model_instance.cpp`（仅预算/normalize）、`tests/runtime/test_tier_budget.cpp`（新）、本文件。
- 未触碰：`qsa/**`、`execution/**`、`serve/**`、`controller_recipe.h`、`build-win/release/live`、`tests/cmake/**`、`program/**`、`context_cache/**`、`core/decode_graph.cpp`。未运行构建/GPU，未提交 commit。
- 默认标准不变：Auto expert-pool 稳态空闲带 **1300 MiB（[1200,1300]）**、WDDM governor LOW/HIGH **850/1100 MiB**、auto KV sizing headroom **1024 MiB**、host expert arena **19000 MiB**、**full-pin=1**、QSA window policy（auto/stable 131072；>262144 blocks 32768；performance large 131072）、SSD 每 store **2 GiB headroom**、显式 operator env 永远优先。

## 1. 纯策略头 `src/runtime/engine/tier_budget.h`

头文件只做算术（无 CUDA/OS 调用），复用 `host_arena_budget.h` 的 `host_pin_allowance`、`wddm_auto_pin_cap`、`host_kv_budget_ceiling`、`wddm_graph_needs_eviction`、`wddm_restore_vram_ok`。入口：

```cpp
TierBudgetInput in;       // vram / ram / ssd facts（请求 + 只读快照）
TierBudgetPlan plan = ninfer::runtime::solve_tier_budget(in);
```

`TierBudgetPlan` 包含 `vram`、`ram`、`ssd` 三个 grant 结构、`mode`、`rejected`、`reason`。所有 `reason`/`fallback` 为字符串字面量（`const char*`），日志和单测都按值比较字符串。

### 1.1 VRAM 求解（`solve_vram_tier`，tier_budget.h:158）

输入（`VramTierFacts`，:86）：`total_bytes`/`free_bytes`（之一）、`weights_bytes`、`workspace_bytes`、`state_bytes`、`graphs_bytes`、`other_fixed_bytes`；`kv_request_bytes`/`kv_min_bytes`/`kv_explicit`；`ec_request_bytes`/`ec_min_bytes`/`ec_explicit`；`target_free_low/high_bytes`、`wddm_low/high_bytes`、`auto_kv_headroom_bytes`、`windows_host`。

容量口径：`free_bytes != 0` 时 `capacity = free + weights`（`free` 是权重已载入后的实测值，不会把别的进程占用算进来）；否则用 `total_bytes`。`fixed = weights+workspace+state+graphs+other`；`available = capacity - fixed`。

确定性顺序：

1. 固定项：`fixed > capacity` → `rejected`，`reason=vram_fixed_exceeded`，给出 `deficit_bytes`。
2. 目标空闲带：`reserve_target = target_free_high`（默认 1300 MiB）；`reserve_floor = windows_host ? wddm_low(850) : 0`；`budget = available - reserve`。
3. 变量项：auto KV 先按 `kv_request` 占位，auto EC 取 `budget` 剩余（不低于 `ec_min`）；explicit EC 作为上限（`ec_explicit`），explicit KV 不可静默改。
4. 不足时依次：
   - **降 EC** 至 `ec_floor`（`min(ec_min, ec_request)`），标 `ec_reduced`、`reason=ec_reduced_vram`、`fallback=ec_to_floor`；
   - **降 KV device** 至 `kv_floor`（`min(kv_min, kv_request)`；auto KV 才允许），标 `kv_reduced`、`reason=kv_device_reduced`、`fallback=kv_to_host_demand`（host/demand 承载差额）。explicit KV 不会进入此步；
   - **降 reserve**：先从 band 1300 降到 1200 以下（仍不低于 WDDM LOW 850），标 `reserve_lowered`/`below_band`，`reason` 视情况为 `vram_reserve_lowered` 或 `vram_below_band`；
   - **拒绝**：无可用杠杆时 `rejected`，`reason=vram_low`（explicit KV 时为 `explicit_kv_vram_low`），`deficit_bytes` = 相对 WDDM floor plan 的差额；`fallback=reject`。
5. 成功时输出 `kv_device_bytes`、`ec_bytes`、`used_bytes`、`free_after_bytes`、`reserve_bytes`（实际空闲）及 `wddm_low_ok`/`wddm_high_ok`/`auto_kv_headroom_ok`/`below_band`。`free_after < 850 MiB`（Windows）或 `< 0`（非 Windows）即使无请求也按 `vram_low` 拒绝（固定项/图/工作区需要调用方再降）。

### 1.2 RAM 求解（`solve_ram_tier`，tier_budget.h:391）

输入（`RamTierFacts`，:321）：`total_phys_ram_bytes`、`avail_host_ram_bytes`（**0 = 不可测**，不是空箱）、`commit_avail_bytes`/`commit_known`、`is_windows`、`wddm_shared_budget/usage_bytes`、`wddm_pin_reserve_bytes`、`os_reserve_bytes`；`host_arena_bytes`（19000 或 explicit）、`host_arena_explicit`、`host_arena_pinned_bytes`；`host_kv_auto_budget_bytes`（派生默认）、`host_kv_request_bytes`/`host_kv_explicit`；`qsa_pinned_window_bytes`、`qsa_slot_table_bytes`、`qsa_host_index_bytes`、`qsa_window_floor_bytes`、`qsa_window_explicit`；`state_host_bytes`、`staging_bytes`。

顺序与规则：

1. `fixed_other = state_host + staging + qsa_slot_table + qsa_host_index`；`fixed_host = fixed_other + qsa_window_grant`。`avail=0` 时全部保持请求（不 clamp、不拒绝）。
2. QSA pinned window 先于 arena/KV：当 `window + arena + host_kv_min > avail - fixed_other` 时先缩 window，直到 `qsa_window_floor_bytes`（不自动低于 floor；floor 本身都放不下时标 `qsa_window_below_floor`，`reason=qsa_window_below_floor`）。`reason=qsa_window_reduced`、`fallback=qsa_window_shrink`。
3. host KV ceiling：对 `avail - fixed_host` 调 `host_kv_budget_ceiling`（tier_budget.h:506）：`later_host_bytes = host_arena_bytes` 始终参与 fit/spill（full experts fit → `avail - arena - 2GiB`；否则 40% spill share），再叠加 Windows commit（`commit_avail - os_reserve`）与 WDDM shared（`budget - usage - 3GiB`，DXGI 不可用用 `total/2 - 3GiB`）。
4. host KV grant：
   - `host_kv_explicit`：`grant = request`（不静默改写）；若 `known && request > ceiling` 标 `host_kv_over_ceiling`、`reason=explicit_host_kv_over_ceiling`、`fallback=explicit_override`；`later_host_applied=false`。
   - auto：`grant = min(auto_budget or ceiling, ceiling)`；`capped = grant < auto_budget`；`reason=later_host_cap`（arena 参与时）/`host_kv_capped`。
5. arena 可承载量：`arena_backed = min(arena_request, avail - fixed_host - host_kv_grant)`；`arena_spills = arena_request > arena_backed`（4-tier spill/SSD 路径，不拒绝启动）。
6. pin 计划：`HostMemoryFacts{phys_avail=avail, commit_headroom=(commit_avail-1GiB when known)}` → `host_pin_allowance`（phys−12GiB / commit_headroom−4GiB）；Windows 再用 `wddm_auto_pin_cap`（DXGI measured 或 29GiB fallback）→ `pin_room`。`pinned_request = qsa_window_grant + slot_table + host_index + min(arena, arena_pinned)`；`pinned_grant=min(request,pin_room)`；不足标 `pin_refused`、`reason=ram_pin_refused`、`fallback=pageable_tail`，并输出 `qsa_pinned_bytes`、`host_arena_pinned_bytes`、`pageable_tail_bytes`（保证 pinned 总量不越 WDDM/commit 许可，剩余 pageable）。
7. `fixed_other > avail` → `rejected`、`reason=ram_fixed_exceeded`、`fallback=reject`、`deficit_bytes` 精确。

### 1.3 SSD 请求求解（`solve_ssd_tier`，tier_budget.h:617）

输入（`SsdTierFacts`，:587）：`volume_free_bytes`/`volume_known`、`qsa_backing_request_bytes`/`qsa_backing_explicit`、`legacy_spill_request_bytes`/`legacy_spill_explicit`、`headroom_bytes`（0→2 GiB）。

- `pool = free - headroom`（vol known），**显式请求先服务**（explicit operator env 优先，不静默缩小），随后自动 store 按 QSA backing → legacy spill 分配 `min(request, pool)`。
- auto 请求可被 cap：`qsa_reduced/spill_reduced`、`reason=ssd_free_low_auto_capped`、`fallback=store_capped`（不拒绝启动）。
- explicit 请求不足：`refused=true`、`grant=0`、`deficit=request-pool`、`rejected=true`、`reason=ssd_free_low`、`fallback=reject_store`（不写满卷、不静默改容量）。
- volume unknown：保留请求、`reason=ssd_free_unknown`、不拒绝（把判断留给真正建文件时的 free 检查）。
- 该头只做请求记账，sparse/lazy、目录优先级、GC、实际配额执行属于 task-34/QSA/KVSpillFile，本任务不改磁盘实现。

### 1.4 WDDM 准入谓词

`tier_vram_admission(free_device_bytes, windows_host)`（tier_budget.h:745）打包已有策略：`evict_graphs_before_instantiate = wddm_graph_needs_eviction`（Windows 且 free < **192 MiB**）、`allow_restore = wddm_restore_vram_ok`（非 Windows 恒 true；Windows 需 free ≥ **256 MiB**），并给 `reason=wddm_graph_evict_below_192mib` / `wddm_restore_below_256mib` / `ok`。阈值常量与 `wddm_oom_shrink_next` / `wddm_expert_cache_regrow_target` 仍在 `host_arena_budget.h:480-563`，未改。

## 2. model_instance.cpp 接入

### 2.1 normalize（`normalize_engine_options`）

- 仅更新注释与日志（model_instance.cpp:3547-3581）：`[host-context] budget: ... (pre-arena figure - the tier-plan re-solves it with the host arena/QSA claims at construct; --host-context-mib overrides it)`。派生逻辑本身（`max(4GiB, free/2)` 再经 `host_kv_budget_ceiling(later_host=0)`，floor 4GiB，`host_context_budget_was_derived=true`）不变；显式 `--host-context-mib` 仍不进入派生分支。

### 2.2 construct 预算阶段（model_instance.cpp:7549 起）

在 KV/EC 预算段之前构造 `TierBudgetInput`：

- RAM facts：`avail=current_free_host_bytes()`、`total=current_total_physical_bytes()`、`commit=current_commit_available_bytes()`、Windows DXGI shared（`current_wddm_shared_segment_for_cuda_device()`）、`state_host=host_state_reserve(8×state_image_bytes)`、`staging=216 MiB`（Generation 时）、`host_arena_bytes=(NINFER_EXPERT_HOST_ARENA_MB MiB)`、`host_arena_pinned_bytes=arena if NINFER_HOST_FULL_PIN truthy else 0`。
- QSA pinned 估算（pre-Program，按 `qsa_stream_runtime.cpp` 同一规则）：`qsa_layers = indexed_attention_layers or full_attention_layers`；`blocks_per_row=(max_context+3)/4`；`table_rows=max_concurrency`；`n_blocks=table_rows*blocks_per_row`；`block_bytes=2176`（rk4v4 4-token block 实测）；`window_blocks=env NINFER_QSA_HOST_TIER_WINDOW 或 min(n_blocks, qsa_host_tier_window_cap(mode,n_blocks))`；auto floor=min(window,32768)，explicit floor=window；`slot_table = layers*n_blocks*4`；host index 按 QSA q8+coarse 与 `NINFER_QSA_INDEX_LEAF_HOST`/`_COARSE_HOST` 规则计 `layers*n_blocks*132` 与 `layers*(n_blocks/4)*132`；backing 请求 `layers*n_blocks*2176`（仅 ≥512MiB 且 `NINFER_QSA_HOST_TIER_FILE != 0` 时记为 SSD 请求）。精确几何在 Program 构造后由 `[qsa-stream] host_tier ...` 打印；tier-plan 中的 QSA 字段是构造前估算。
- host KV：`host_kv_auto_cap = host_context_budget_was_derived && base_host_kv_budget != 0 && NINFER_HOST_KV_EXPERT_RESERVE != "0"`。eligible 时 `host_kv_auto_budget_bytes=base_host_kv_budget`；否则 `host_kv_explicit=true, host_kv_request_bytes=base_host_kv_budget`（显式 `--host-context-mib` 或 `NINFER_HOST_KV_EXPERT_RESERVE=0` 均不自动降）。
- 调用 `solve_tier_budget`；若 eligible 且 `ram.host_kv_grant_bytes < base_host_kv_budget`：
  - `unified_host_kv_cap_applied=true`，`host_kv_budget = ram.host_kv_grant_bytes`；
  - 打印 `[host-context] tier-plan host pre-reservation: host expert arena %llu MiB first (later_host_bytes always effective; NINFER_HOST_KV_EXPERT_RESERVE=0 opts out); derived host KV budget %llu -> %llu MiB (tentative; falls back if max_context cannot be backed; ram.reason=... fallback=...)`；
  - 既有 tentative 逻辑保留：`compute_resolution()` 失败或 `resolution.resolved_tokens < max_context` 时打印 `[host-context] tier-plan host pre-reservation cannot back this plan ... restoring the derived default host KV budget ...` 并恢复 `base_host_kv_budget` 重新求解。成功则打印 `[host-context] tier-plan host pre-reservation kept ...`。

**默认生效的变化**：移除 `NINFER_HOST_KV_EXPERT_RESERVE` 的 opt-in 条件；默认 q4native recipe 下 `NINFER_EXPERT_HOST_ARENA_MB=19000` 进入统一求解的 `later_host_bytes`，并同时先扣 QSA pinned window/slot table/host index、staging 216 MiB、state host 512 MiB（固定 host claims）。若 cap 后仍能支撑 `max_context`，host KV 预算取 cap 值（只影响规划上限，不改变实际按 logical pages 分配的 payload）；若不能支撑，恢复派生 base（与改动前一致）。`19000 MiB/full-pin=1/1300 MiB` 标准及 WDDM governor 均未改。

### 2.3 `[tier-plan]` 启动日志（model_instance.cpp:8094 起）

在 KV resolution 与 LOOP graph EC trim 之后、`attach_expert_cache` 之前，最终求解 `solve_tier_budget` 并打印一行 key=value（全部 MiB）：

- VRAM 输入来自 settled plan：`weights=storage_stats().device_capacity_bytes`；`free=conservative`；`anchor_fixed=minimum_device_reservation_bytes - minimum_pages*payload_stride`（startup.cpp 的 `device_reservation_bytes` 已含 `persistent.state_image_vmm_bytes`，所以 state 只从 anchor_fixed 拆出一次，不重复相加）；`state=min(state_image_bytes*anchor_state_slots, anchor_fixed)`；`workspace_graphs=anchor_fixed-state`（persistent 非 payload + workspace + graph allowance）；`other=kv_ledger`（`runtime_reservation_bytes - anchor_fixed - device_kv_payload_bytes`，控制/账本字节）；`kv_req=resolution.device_kv_payload_bytes`、`kv_min=minimum_pages*payload_stride`、`kv_explicit=(kv_capacity.mode != Automatic)`；`ec_req=options.expert_cache_bytes`（0=无池 explicit；`kExpertCacheAuto`=auto；其它=explicit），`ec_min=0`（真实 EC 下限 `entry*widest` 只在 attach_expert_cache 内部确定，纯头支持 `ec_min_bytes`）。band/WDDM/headroom 用默认 1300/1200/850/1100/1024。
- RAM 字段来自 solver（含 `host_kv_grant`、`host_kv_ceiling`、`host_kv_applied=host_kv_budget`、`arena_backed`、`pin_*`、`qsa_window=grant/request`）。
- SSD 字段：QSA backing 请求 + 显式 `NINFER_KV_SPILL_MB` 请求；卷空闲用 `std::filesystem::space` 读取 `NINFER_QSA_HOST_TIER_DIR`/`NINFER_KV_SPILL_DIR`/temp（异常→`known=0`）；legacy 自动 spill 容量需 Program 内部 logical KV 信息，此处不猜（`spill_req=0`）。
- `admission` 字段：`tier_vram_admission(conservative, Windows)` 的 `evict_graphs`/`restore_ok`/`reason`（启动期无旧 graph；这是给运行期接线与日志对照的同一契约）。
- 示例（由单测健康 C8+1M 合成，非 GPU 实测）：

```text
[tier-plan] mode=auto | vram: cap=24576 fixed=23245 (weights=21504 workspace_graphs=1024 state=512 other=0) avail=1331 band=[1200,1300] wddm=[850,1100] reserve=1300 kv_req=0 kv_min=0 kv_grant=0 ec_req=31 ec_min=0 ec_grant=31 used=23276 free_after=1300 ec_explicit=0 kv_explicit=0 ec_reduced=0 kv_reduced=0 reserve_lowered=0 below_band=0 wddm_low_ok=1 wddm_high_ok=1 auto_kv_headroom_ok=1 rejected=0 deficit=0 reason=ok fallback=none | ram: avail=51200 fixed_host=4788 (qsa_window=680/680 slot_table=80 index=3300 state=512 staging=216) arena_req=19000 arena_backed=19000 arena_pinned=19000 pageable_tail=0 host_kv_req=24576 host_kv_grant=24576 host_kv_ceiling=25364 host_kv_applied=24576 later_host=1 capped=0 over_ceiling=0 pin_allow=29184 pin_req=23060 pin_grant=23060 pin_refused=0 qsa_window_reduced=0 arena_spills=0 rejected=0 deficit=0 reason=ok fallback=none | ssd: free=51200 known=1 qsa_req=43520 qsa_grant=43520 spill_req=717 spill_grant=717 headroom=2048 free_after=6963 rejected=0 deficit=0 reason=ok fallback=none | admission: free_now=3072 evict_graphs=0 restore_ok=1 reason=ok | plan: rejected=0 reason=ok
```

### 2.4 显式 env 优先级（本任务相关）

| 输入 | 行为 | 日志/字段 |
|---|---|---|
| `--host-context-mib N` / `NINFER_HOST_CONTEXT...`（`cache.host_capacity_bytes` 显式） | `host_context_budget_was_derived=false`；不进入 auto cap，`host_kv_budget=base` 不变；solver 以 `host_kv_explicit=1` 报告请求，若超过 ceiling 标 `over_ceiling=1`、`reason=explicit_host_kv_over_ceiling`，不改写 | `[tier-plan] ... later_host=0 capped=0 over_ceiling=? host_kv_applied=N` |
| `NINFER_HOST_KV_EXPERT_RESERVE=0` | 显式 A/B opt-out：`host_kv_auto_cap=false`，不应用 `[host-context] tier-plan` cap；实际 host KV 保持 base | `[host-context]` 不再打印 tier-plan cap；`[tier-plan]` 以 explicit 显示 `over_ceiling` 差额 |
| `NINFER_EXPERT_HOST_ARENA_MB`（recipe 默认 19000 / explicit） | 作为 `later_host_bytes` 计入 ceiling；若 arena 超过可用 RAM，`arena_backed < arena_req`、`arena_spills=1`；若 pinned 请求超许可，`pin_refused=1`、`pageable_tail>0`；均不静默改写 named 值 | `arena_req/arena_backed/arena_pinned/pageable_tail` |
| `NINFER_HOST_FULL_PIN=1`（默认） | `host_arena_pinned_bytes=arena`，因此 `pin_req = qsa_pinned + arena`；实际 pinned prefix 仍由既有 attach 的 guard 决定，solver 报告 pageable tail | `pin_req/pin_grant/pin_refused/pageable_tail` |
| `NINFER_QSA_HOST_TIER_WINDOW` | 估算窗口取该值（clamp 到 n_blocks）；`qsa_window_explicit=1`、floor=window（不静默缩小显式窗口）；超过 RAM 时 solver 仍优先缩到 floor 并报告 | `qsa_window=grant/request qsa_window_reduced` |
| `NINFER_KV_SPILL_MB` | 正数作为 SSD explicit 请求：先服务；卷不足时 `spill_refused=1 grant=0 deficit=...`，不改写容量；0 不请求；未设时自动 spill 由 Program 决定（tier-plan 估算 `spill_req=0`） | `ssd ... spill_req/spill_grant/rejected/deficit` |
| `NINFER_QSA_HOST_TIER_DIR` / `NINFER_KV_SPILL_DIR` | 用于 `std::filesystem::space` 的卷空闲探测，不改目录选择逻辑 | `ssd free/known` |
| `NINFER_QSA_HOST_TIER_FILE != 0` | QSA backing ≥512MiB 且未显式关闭时计入 SSD 请求；`=0` 时 `qsa_req=0` | `qsa_req` |

## 3. 第二优先：#8817 / F14 VRAM 准入

已在写范围内完成：`host_arena_budget.h:480-563` 的既有 helper（`wddm_graph_needs_eviction` 192MiB、`wddm_restore_vram_ok` 256MiB、`wddm_oom_shrink_next`、`wddm_expert_cache_regrow_target`）、`tier_budget.h:745` 的 `tier_vram_admission` 打包，以及 `[tier-plan] admission:` 启动日志；单测覆盖 191/192/255/256MiB 与非 Windows。**运行期 graph 实例化/restore/OOM 循环的接线仍在写范围外，未改运行行为。** 精确接线方案：

### 3.1 `src/core/decode_graph.cpp`（graph 实例化前）— 跨文件

`DecodeGraphExecutable::instantiate`（decode_graph.cpp:193-201）在 `cudaGraphInstantiate` 前无法访问 Program 的 graph 家族。把 eviction 回调从调用方传入：

```cpp
// src/core/decode_graph.h
using GraphAdmissionFn = bool (*)(void* context, std::uint64_t free_bytes); // true = freed older graphs
void instantiate(const DecodeGraphDefinition& definition,
                 GraphAdmissionFn admit = nullptr, void* admit_context = nullptr);
```

```cpp
// src/core/decode_graph.cpp, before cudaGraphInstantiate:
if (admit != nullptr) {
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
#if defined(_WIN32)
        constexpr bool windows = true;
#else
        constexpr bool windows = false;
#endif
        const auto admission = ninfer::runtime::tier_vram_admission(free_b, windows);
        if (admission.evict_graphs_before_instantiate) {
            (void)admit(admit_context, static_cast<std::uint64_t>(free_b));
            std::fprintf(stderr, "[graph] wddm admission: free=%llu MiB <192 MiB; evicted older graphs before instantiate\n", ...);
        }
    }
}
```

调用侧 `src/models/common/text_arch/program/graphs.cpp`（构造/替换 graph family 处）传入一个遍历其他 family（`ordinary`/`speculative_*`）调用现有 `release_family` 或 `Program::release_decode_graphs_for_memory("wddm graph admission")`（program.cpp:568-593）的回调。风险：`release_decode_graphs_for_memory` 释放所有 decode graph，不能在已有正在重放的 graph 时调用；需在 capture 前、且只驱逐非当前 family 的旧 graph；如果无法安全释放（有活跃 graph），记录并退回 eager 路径而不是继续实例化。

### 3.2 `src/runtime/engine/context_cache/resource_manager.h`（restore 准入）— 跨文件

restore 入口（resource_manager.h:587-597 附近，LMCache restore 决策处）在调用 `restore` 前查询所有可见卡的 free（Windows）：

```cpp
// task-33 / #8817: skip restore when any card has <256 MiB free (post-restore graph capture
// needs the headroom). Non-Windows is always allowed.
std::uint64_t min_free = std::numeric_limits<std::uint64_t>::max();
int devices = 0; cudaGetDeviceCount(&devices);
for (int d = 0; d < devices; ++d) {
    std::size_t f = 0, t = 0;
    if (cudaSetDevice(d) == cudaSuccess && cudaMemGetInfo(&f, &t) == cudaSuccess) {
        min_free = std::min<std::uint64_t>(min_free, f);
    }
}
if (min_free != std::numeric_limits<std::uint64_t>::max() &&
    !ninfer::runtime::tier_vram_admission(min_free, /*windows_host=*/#ifdef _WIN32 true #else false #endif)
         .allow_restore) {
    std::fprintf(stderr, "[lmcache] restore declined: wddm admission free=%llu MiB <256 MiB\n", ...);
    // fall through to normal prefill; do not export/fail the request
}
```

风险：需要恢复当前 CUDA device（RAII guards 已有）；`cudaMemGetInfo` 在 CUDA 初始化前不可用；多卡场景要用所有卡的最小 free；不能把 skip 当成错误 500。

### 3.3 F14 OOM shrink / regrow — 需要外部接线

`attach_expert_cache` 目前是“一次容量赌注重算 + resident→streamed 兜底”，没有 Strata 的 32 次加载缩容循环；`wddm_oom_shrink_next(cur, failed)`（15/16 前 16 次、3/4 后 16 次）与 `wddm_expert_cache_regrow_target(free, want, cur, orig)`（free > want+512MiB 且增益 >256MiB 时一次性回涨、保留 128MiB）已提供纯算子与单测。建议接线点（不在本 task 写范围）：

- 在外层 `construct_model_once` 的 `attach_expert_cache` 调用（model_instance.cpp:8010 附近）包一层循环：捕获 CUDA OOM/`CapacityRebindRequest` 后的 `cudaErrorMemoryAllocation`，仅当 `pool_from_split`（auto pool，命名预算不自动缩）且 `!NINFER_ALLOW_OVERSIZED_POOL` 时，`requested = wddm_oom_shrink_next(requested, failed)`；`failed++` 到 32 次仍失败才抛出原错误；每次重试前释放旧 pool（`reset`/析构）并重新 `attach_expert_cache(..., rebind_allowed=false)`。风险：当前单次 rebind 契约、pool slot 对齐（向下取整到 `entry*widest`）、显式 `--expert-cache` 不能自动缩、以及 release 顺序。
- regrow 只能在运行期 idle/governor tick（`expert_path_control.h` / `program.cpp` 的 idle pool resize）中调用，不能在启动期；需满足 `free > want+512MiB`、当前 free ≥ WDDM LOW 850MiB 且目标不破 1300MiB 带；带外显式 pin/`NINFER_ALLOW_OVERSIZED_POOL` 不参与。接入前不改变默认 1300 带与专家缓存上限。

## 4. 测试与验收

### 4.1 已执行（独立 MSVC，非 build-win）

```text
cl.exe /std:c++latest /EHsc /W4 /I <repo>/src test_tier_budget.cpp  -> ok (exit 0)
cl.exe /std:c++latest /EHsc /W4 /I <repo>/src test_host_arena_budget.cpp -> ok (exit 0)
cl.exe /TP /Zs ... src/runtime/engine/model_instance.cpp -> syntax-exit=0 (also /W4: no C4477/C4473 format warnings)
git diff --check -- <written files> -> exit 0
```

`test_tier_budget.cpp`（24 个测试函数，`tests/runtime/test_tier_budget.cpp`）覆盖：

- VRAM：auto 填满 1300 带、EC 降到 floor 优先于 KV、EC 后再降 KV、KV floor 后降 reserve 到 1024MiB（低于 1200 带、高于 850 LOW）、explicit KV 不可行时拒绝并给 850MiB deficit、fixed 超容量拒绝、unknown capacity、1200/1199/850/849 边界与 WDDM HIGH/LOW、kv_min>request 不发明 grant。
- RAM：健康 C8+1M 全量（19000 arena + 4060 QSA pinned + 512 state + 216 staging，QSA window 680/slot 80/index 3300，base host KV 24576 未被 cap，全 pin，ceiling 25364）、`later_host` fit 分支 cap（36864 avail 下 fixed host 1488、ceiling 14328，base 24576→grant 14328，reason=later_host_cap）、spill 分支（32GiB 盒 os reserve 4GiB，ceiling 4096，arena_backed 10240，pin_refused，pageable_tail 16952）、显式 host KV 超 ceiling 不改写、auto 预算默认取 ceiling、QSA window 先缩到 floor、RAM 不可测保留全部请求且 29GiB pin cap、fixed host 超 RAM 拒绝。
- SSD：50GiB 卷 42.5GiB QSA + 0.7GiB spill 均 fit（free_after 6963）；44GiB 卷 pool 42GiB auto cap 到 QSA 43008、spill 0、余 2048；显式 spill 在 4GiB 卷上被 refusal（grant 0、deficit 5120）而 auto QSA 仍拿 2048；显式优先级（48GiB pool 显式 spill 7168 先得，auto QSA 41984）；unknown volume 保留请求；master 汇总与 rejected 传播。
- `tier_vram_admission`：191/192MiB（evict 边界但都 <256 restore 拒绝）、255/256MiB（restore 边界）、非 Windows 不受限。

### 4.2 需 lead 处理 / GPU 验证

1. 新测试文件尚未注册到 CMake（`tests/cmake/RuntimeTests.cmake` 不在 task-33 写范围）；建议添加：

```cmake
ninfer_add_test(ninfer_tier_budget_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_tier_budget.cpp")
```

2. 默认 262K/C8 T1 GPU 启动：确认出现一行 `[tier-plan] ... plan: rejected=0 reason=ok`（或 `vram_*` 仅说明账本），检查 `vram.free_after` 落在 [1200,1300]、`ram.host_kv_applied` 与既有 `[kv-tier]`/`[host]` 行一致；无新的 `[host-context] tier-plan` 恢复日志时启动行为应与基线一致。
3. 显式对照：`--host-context-mib <N>` 应显示 `later_host=0`，`[host-context]` 不打印 tier-plan cap；`NINFER_HOST_KV_EXPERT_RESERVE=0` 应保持旧行为（host KV=base）；`NINFER_QSA_HOST_TIER_WINDOW`/`NINFER_KV_SPILL_MB` 被截断时检查对应 `reduced/refused/deficit` 字段。
4. 低 RAM 盒：`rem` 不足时确认 `[host-context] tier-plan host pre-reservation` 先出现，成功则 `kept`，若 `resolved_tokens < max_context` 则出现 `cannot back this plan` 并恢复 base（不导致启动失败/回归）。
5. #8817/F14 接线后按 §3 做 graph capture/restore/OOM 实测；本轮仅纯策略与日志。

## 5. 风险与边界

- **VRAM 求解当前是账本/日志，不是分配驱动**：`[tier-plan]` 的 EC/KV grant 不会直接改写 `attach_expert_cache` 的 `plan_device_split` 或 capacity bet；显式 KV/EC 与 auto 的运行时分配仍由现有 planner/attach 决定。纯头已实现“EC floor → KV device → 拒绝”的顺序并测试，供 lead 后续把 `vram.grant` 作为硬上限接入（接入时需把真实 `entry*widest` 作为 `ec_min_bytes`、把 `startup_planning_headroom`/state 重算清楚）。因此 `vram.rejected=1` 时当前不会阻止启动，仅日志可见；是否拒绝由现有路径决定。
- **QSA pinned 估算**：`block_bytes=2176` 是 q4native rk4v4 4-token block 的实测值；bf16 或不同 kv_heads 的真实 block bytes 可能不同。tier-plan 是 Program 构造前估算，精确值由 `[qsa-stream] host_tier ... pinned_host_total_mib` 给出；若 QSA runtime 因 pin 拒绝缩 window/走 A7 device-resident，plan 中的 `qsa_window_grant` 仍是策略请求值（`pin_refused` 会提示）。QSA window/slot/index 只计入 RAM 账本，不改 `qsa/**`。集成调用 `host_kv_min_bytes=0`，因此 plan 只在窗口挤压 arena 时缩 window；若以后要让窗口先为 host KV 预算让路（§4.2 回退顺序），调用方应把 base host KV 作为 `host_kv_min_bytes` 传入并同步 task-28 的 QSA window resize，否则 plan 与真实运行时窗口大小会不一致。
- **host KV cap 的新默认行为**：默认路径下 `NINFER_EXPERT_HOST_ARENA_MB=19000` 现在总是作为 `later_host_bytes` 参与 ceiling（之前只有 opt-in env 才参与）；另外先扣 QSA pinned/staging/state。若 cap 使 `max_context` 不可支撑，既有 tentative 回退会恢复 base（行为不变）；只有 cap 仍能支撑 `max_context` 时才保留更低的 host KV 预算——此时实际 host KV payload 由 logical pages 决定，通常不改变分配，只让预算不再高估。低 RAM 盒若 `host_kv_min` 为 0，cap 可能到 0 后触发回退，需关注多一次计算日志。
- **staging 216MiB 固定计入 Generation RAM**：若 prefill 未实际启用 host staging，plan 仍保守计 216MiB，可能在边缘机器上比旧默认更早触发 host KV cap→回退；可加开关（本任务未加）或后续按实际启用条件收窄。
- **`NINFER_QSA_HOST_TIER_FILE`**：tier-plan 用 `!= "0"` 判断是否请求 SSD backing；若目录不存在/不可写，实际 `[qsa-tier]` 可能回退 RAM backing，plan 的 `ssd.qsa_grant` 只是卷空间许可，不是实际映射保证。
- **legacy spill 自动容量未估算**：自动容量 = logical KV + host payload 需 Program 内部布局，tier-plan 仅列显式 `NINFER_KV_SPILL_MB`；task-34/Program 接线时需把 `ssd.spill_req` 补全。
- **SSD 显式请求先服务**：与现有 `ProgramImpl` 的创建顺序（QSA backing 先于 legacy spill）可能不同；本头只给出请求优先级/许可，不改变实际创建顺序；若显式 spill 先占 pool 导致 auto QSA backing 被 cap，真实启动时由实际目录 free 检查决定（tier-plan 会标 `qsa_reduced`）。
- **WDDM #8817/F14 未接线**：graph 实例化/restore/OOM 循环在写范围外，当前仅有 pure helpers + admission 日志 + §3 精确 patch；不要把本轮视为已修复 Event 153/OOM 缩容。
- **`std::filesystem::space`**：非 Windows 或异常路径 `volume_known=false`，plan 保留请求并标 `ssd_free_unknown`，不阻止启动。
- **未提交**：所有改动为工作树修改/新增，HEAD 仍是 `27f7ba00d`；`docs/maintainer/three-tier-memory-design-2026-12-31.md`（lead 未跟踪文件）未被修改。
