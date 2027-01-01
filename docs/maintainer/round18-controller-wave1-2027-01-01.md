# Round 18 Wave 1：C1–C8 controller 对称性（P0-R1/R2/R3 + P2-R5/R6）与 task-103 dummy 全驻留

- 工作树：`H:\TeleAgentWorks\perf-regress`（未 commit）；源码/测试同步到 `H:\repo-current`
  （sm75-2080ti 工作树，未 commit/reset），`ninfer-serve` 已增量链接。
- 未跑 GPU（由 lead 串行验证）；R4a（small-band leaf 切 mapped host）/R4b（compact active-row
  QSA index planes）**未做**，等 GPU A/B 与后续 wave。
- 审计背景：`docs/maintainer/round18-controller-c1c8-audit.md`。

## 1. 已实现内容

### P0-R1 canonical restore target（state-profile Construction band）
- `core/controller_recipe.h`：
  - 新增 `controller_recipe_qsa_restore_slots_default(startup, concurrency, max_context,
    enable_vision)`：纯 recipe/scene 函数，不看 operator 物理 state override。
    C8 near vision（`startup.state_image_slots>=8`）→ 16384；C4/C3 → 16384；C5..C7 → vision 16384
    / 非 vision 8192；C8 full/low 或非 vision → 4096/8192。
  - ~~保留启动期 16K opt-out~~（**已由 §7 撤销**：C8 near vision 在 operator state override
    使 effective < 8 时启动期也使用 16K knee 16384；显式 `NINFER_QSA_STREAM_SLOTS` env 仍优先）。
- `core/controller_mode.h`：
  - 新增 `qsa_state_profile_restore_window_blocks(mode,n_blocks)`（当前 mode 的
    `qsa_host_tier_window_cap` 并 clamp 到 n_blocks）。
  - 新增 `qsa_state_profile_target_for_scene(mode, state_base_slots, loop_capacity, blocks_per_row,
    n_blocks, canonical_slots)`：small band 1..2 保持 32768/131072；construction band 用 canonical
    slots + 当前 mode window。
- `runtime/engine/engine_core.h`：
  - 新增成员 `enable_vision_`、`startup_state_base_slots_`、`qsa_restore_slots_`、
    `qsa_restore_window_blocks_`；启动记录 canonical restore（`qsa_restore_slots_` 0 时回退实际
    construction slots）；`state_profile_qsa_targets()` 改用新 scene helper 与当前 mode window。
  - 若 canonical slots 与启动实际 slots 不同，启动打印 `[state-profile] QSA canonical restore
    target slots=... window=... (startup construction slots=...)`。

### P0-R2 S1（EC ceiling 固定为启动 baseline）
- `expert_path_control.h`：新增 `state_ec_fixed_pool_ceiling_mb(default, baseline)` 与
  `state_ec_s1_pool_ceiling_mb(default, baseline, active, high_water, credit)`（后三参数被显式忽略：
  active/high-water/credit 不改变结果）。
- `engine_core.h`：
  - 构造时记录 `startup_state_base_slots_ = device_state_image_slots(max_concurrency +
    device_state_slots.value_or(max_concurrency))`，即启动有效物理 StateImage base slots。
  - pool attach 改用 `startup_state_base_slots_` 调 `controller_recipe_pool_growth_ceiling_mb`
    （修正 8641-8644 传 VMM 地址空间 max 的错误），并将 hi 固定为
    `min(pool_limit_mb, startup pool_mb)`（S1 baseline）。
  - `refresh_state_ec_pool_credit()` 使用 `state_ec_s1_pool_ceiling_mb`，不再把 ceiling 抬到 VMM；
    `state_ec_credit_bytes_` 仅作 telemetry/日志；高水位 reclaim 仍用
    `state_ec_highwater_pool_ceiling_mb`（回 baseline 后再 grow state）。
  - 日志 `[state-slot-major] state<->EC dynamic eligible: ... startup_state_base_slots=...
    default_ceiling=... (S1 fixed startup baseline; state credit telemetry only ...)` 与
    `[ctl] expert pool dial ceiling ... (startup baseline; ...)`。
- 行为：8→1 与 1→8 在 state=1 都保持 EC baseline（C8 12782）且不再被 state 释放 credit 吸走
  → free 预期 ~2.3–2.5 GiB（待 GPU 实测确认）；WDDM shrink 后仍可恢复到 baseline。

### P0-R3 记账 / 可观测性
- `qsa_stream_runtime.h/.cpp`：
  - `CapacitySnapshot` 增 `active_table_rows`、`index_leaf_bytes`、`index_coarse_bytes`、
    `index_device_bytes`、`index_host_bytes`；`qsa_stream_capacity(active_base_slots=0,
    loop_passes=0)` 计算实际 active rows（Program 传入 live active base slots 与 loop passes），
    index 字节按层 leaf keys/scales + coarse keys/scales 及 host/device flag 累加。
- `program.h/.cpp`：`QsaStreamResizeReport` 增同名字段；`Program::qsa_stream_capacity()` /
  `resize_qsa_stream_capacity()` 传入 active base slots 与 loop passes 并填充。
- `include/ninfer/engine.h`、`engine.cpp`、`serve/generation_service.h`：
  - `QsaStreamResizeState` 增同名字段并透传；新增
    `Engine::state_image_bytes_per_base_slot()`（Program 现有 accessor）及 service 透传。
- `serve/control.h/.cpp`：
  - `/control/state.tiers.vram.state_images_mib` 改为真实 VMM mapped：
    `active_base_slots × state_image_bytes_per_base_slot`（C8 T=2：state8=1152、state1=144 MiB）；
    旧逻辑值保留为 `state_images_logical_mib`（=active_base × checkpoint image bytes）。
  - 新增 `vram.qsa_index_mib`（leaf+coarse 总字节）、`vram.qsa_index_device_mib`、
    `vram.qsa_table_rows`、`vram.qsa_active_table_rows`；原 `ram.qsa_index_host_mib` 保留。
- `program_impl.cpp`：`resize_state_image_slots` grow/shrink 日志增加绝对 `total_mapped=...
  active_slots=%u/%u`（仍保留 delta mapped/released）。
- `model_instance.cpp`：tier-plan QSA `table_rows` 改为 `max_concurrency × loop_passes`
  （与 startup.cpp loop_kv_rows 一致），slot table/backing/window 记账随之修正；新增启动日志
  `[tier-plan] qsa memory (outside fixed; startup geometry): table_rows=... n_blocks=... slot_table=...
  pinned_window=... window_blocks=... | index_leaf=... index_coarse=... index_device=... index_host=...
  | backing_logical=...`；最终 `[tier-plan] ... fixed=...` 文案标注 `(startup snapshot; ...)`。

### P2-R5 recipe 扩到 C=1..8
- `controller_recipe.h`：
  - `controller_recipe_name` 增加 c3/c5/c6/c7；`controller_recipe_profile_for` 支持 q4native
    1..8（非 q4native 仍只 1/2/4/8）；0/9 等仍 unsupported。
  - Full：EC = C<=4 ? 16000 : 15300；state_images = C；C3 同 C4，C5..C7 同 C8 阶梯。
  - Auto-safe Near：C1/C2 EC14900/state1；C3/C4 EC14000/state1；**C5..C8 EC12800/state=C**
    （true-C near）；Low：全 C EC14000/state1；Stable：EC14000/state1/chunk2048。
  - Auto/Perf chunk4096+ALLOW_BIG、lane_quantum c>=2→8、keep_tail c<=4→1/c>4→0；LOOP override
    对 c>4 且非 Stable 生效（C5..C8）；token_fast c>=2；ACTIVE=c；HOST_LEG_GRAPH_BATCH=c。
  - `controller_recipe_qsa_stream_slots_default` 泛化到 C3/C4 → 16384；
    `controller_recipe_c8_qsa_stream_slots_default` 泛化到 C5..C8 near vision true-C → 16384；
    新增 `controller_recipe_q4native_stream_slots_default`（启动实际值）：
    C3/C4→16384；C5..C7→vision 16384 / 非vision 8192；C8→near vision 16384（**§7 起不再受
    operator state override 影响**），否则 vision 4096 / 非vision 8192。
- `model_instance.cpp`：QSA 默认块改用 `controller_recipe_q4native_stream_slots_default`；
  C3 现在也写 `NINFER_QSA_STREAM_SLOTS=16384`；C5..C7 vision 写 16384 / 非 vision 8192；C8 near
  vision 启动默认 16384（§7 起 effective state slots=1 不再 opt-out 为 4096）。
- 测试：`tests/test_controller_recipe.cpp` 原 C=3 unsupported 改为 1..8 supported，并逐 C 断言
  Auto/Perf/Stable、near/low、名称、env、QSA 默认与 restore target、dummy 规则等。

### P2-R6 console 对齐
- `tools/console/lmcache_console.py`：`unified_q4native_console_scene` 的 C 集合改为
  `1 <= max_concurrency <= 8`；`Launcher.start` 的 `max_concurrency` 校验 1..64 → 1..8。
  draft 默认、expert profile、prefill staging 注入经 unified 函数自动扩到 1..8。
- 同步：`repo-current/tools/console/lmcache_console.py` 与 release
  `R:\infer-a3b-release-20261224-final7\console\lmcache_console.py`（release 副本与 perf-regress
  仅原 2 行差异，allowlist 改动保留，已覆盖同步；release 的 `test_console_env.py` 未覆盖）。
- `tools/console/test_console_env.py`：C=3 的断言改为支持；循环 1..8；另外 3 处**既有**
  stale 期望（DFlash2 默认 draft=12）更新为当前代码常量 `_Q4NATIVE_DFLASH2_LONG_DRAFT_DEFAULT=7`
  （否则 console 测试在进入本轮新增断言前即失败）。

### task-103：streamed-QSA dummy paged-KV 全驻留规则
- `controller_recipe.h`：
  - `kDefaultKvDummyResidentMaxBytes = 192 MiB`（初版 16 MiB，GPU 实测后按 lead 反馈上调；
    见 §5）；
    `controller_recipe_kv_dummy_resident_max_bytes()` 读 `NINFER_KV_DUMMY_RESIDENT_MAX_MIB`
    （未设/空/非法/负 → 192 MiB；0 允许，表示仅 extra=0 才全驻留）。
  - `controller_streamed_qsa_dummy_kv_device_resident(all_full_attention_layers_indexed,
    extra_page_groups, payload_bytes_per_page_group, max_extra_bytes,
    startup_effective_state_base_slots)`：纯判定；all indexed、startup 有效物理 state base
    slots 1..2（见 §6）且 `extra * payload <= max_extra_bytes` → true（不设 resident_cap）；
    否则 false（保留旧 cap）。
- `model_instance.cpp`（原 `if (!loop_graph_full_kv)` 内）：
  - 在 streamed-QSA + Automatic + tiered + host-tier on 条件下，额外页数 =
    `capacity_curve.maximum_main_page_groups - capacity_curve.minimum_main_page_groups`；
    all-indexed = `full_attention_layers != 0 && indexed_attention_layers == full_attention_layers`。
  - 判定 true 时**不设置** `strides.resident_cap_page_groups`（保持 resident=logical、
    host_payload=0）；false 时保留原 `resident_cap_page_groups = minimum_main_page_groups`。
    `startup_state_slots` 与 `EngineCore::startup_state_base_slots_` 同源
    （`device_state_image_slots(max_concurrency + device_state_slots.value_or(max_concurrency))`）。
  - 启动日志：`[kv-tier] streamed-QSA dummy KV: all %u full-attention layers indexed, extra=...
    page(s) x ... B = ... B <= ... B ...; keep all logical pages device-resident (host_payload=0;
    graph capture allowed)` 或 `... keep minimum resident cap (...)`。
- 保留 `!loop_graph_full_kv` 与 qsa_host_tier_on 等原条件。

## 2. 测试与构建结果

- g++（perf-regress）：
  - `tests/test_controller_recipe.cpp` → `controller recipe: ok`（exit 0）。
  - `tests/core/test_state_ec_dynamic.cpp` → `state<->EC dynamic: generic any-model/any-C policy OK`（exit 0）。
  - `tests/ops/softmax_attention/qsa/test_qsa_eager_pin.cpp` → `QSA eager pin cursor: PASS`（exit 0）。
- MSVC（repo-current，vcvars64 + ninja 增量；未触发 CMake 重配）：
  - 构建目标 `ninfer_controller_recipe_test ninfer_state_ec_dynamic_test
    ninfer_controller_headroom_test ninfer_qsa_eager_pin_test ninfer_three_tier_telemetry_test`
    → exit 0（146 steps，含 header 影响到的 ops/model/engine/serve libs）。
  - 运行：`controller recipe: ok`、`state<->EC dynamic: generic any-model/any-C policy OK`、
    `controller headroom: all checks passed`、`QSA eager pin cursor: PASS`、
    `test_three_tier_telemetry: all checks passed`，全部 exit 0。
  - `ninja -C build-win ninfer-serve` → exit 0；`build-win/apps/ninfer-serve.exe` 2027-01-01
    **21:14:00**，475,470,848 bytes（最后一次为 log 格式修正重链）。
  - 新增 `tests/runtime/test_three_tier_telemetry.cpp` 断言：state_images_mib=1152 / logical=571、
    qsa_index_mib=1650 / index_device_mib=1320 / table_rows=16 / active_table_rows=2 → PASS。
- Python（perf-regress 与 repo-current）：`python tools/console/test_console_env.py` →
  `console startup env: ok`（exit 0）。release 副本仅同步 `lmcache_console.py`。
- `git diff --check`（perf-regress）exit 0；perf-regress 与 repo-current 的 20 个改动文件哈希一致；
  release console 脚本与 perf-regress 完全一致。

## 3. 待 GPU 验证 / 已知与预期不一致处

1. **R1 验收**：state=1 启动 C8 应打印 `[state-profile] QSA canonical restore target slots=16384
   window=32768`；1→8 后 `[state-profile] QSA restore construction` 目标应为 16384/32768（Auto）
   或 16384/131072（Performance，运行中切 mode 也应跟随）。8 启动构造仍 16384/32768。
2. **R2 验收**：8→1 与 1→8 在 state=1 都不应再出现 ceiling=15999/VMM 增长；日志应显示
   `S1 fixed startup baseline`、`pool_ceiling=...baseline...`；free 预期都 ~2.3–2.5 GiB、无 WDDM
   enter；1→8 前 still reclaim 到 baseline（`[state-slot-major] state<->EC reclaim ...`）。
3. **R3 验收**：`/control/state.tiers.vram.state_images_mib` 在 state8=1152、state1=144；
   `state_images_logical_mib` 571/71；`qsa_index_mib`=1650、`qsa_index_device_mib`=1320、
   `qsa_table_rows`=16、`qsa_active_table_rows`=2(state1)/16(state8)（C8 T=2，leaf device）；
   `[state-slot-major] manual/idle/active shrink ... active_slots=2/16 total_mapped=144.0 MiB`；
   `[tier-plan] qsa memory` 行显示 table_rows=16/326/... 与 index_device=1650（C8）。
   `[tier-plan] fixed=... (startup snapshot; ...)`。
4. **task-103 重要偏差（需 lead 决定）**：
   - C1 auto：按当前代码 `maximum=4682/minimum=4096 → extra=586 × payload`（T=2 下 payload
     2560 或 5120 B → 1.43/2.86 MiB）≤16 MiB → **会全驻留**，`[kv-tier] resident=logical
     host_payload=0`，图可捕获。符合预期。
   - **C8/262k auto（初版 16 MiB 阈值时的偏差，已在 §5 用 192 MiB 默认解决）**：当前 recipe 下发
     `NINFER_KV_AUTO_LANE_TOKENS=262144`（`controller_recipe.h`），且
     `apply_qsa_streamed_profile_defaults` 对未设 env 的 streamed C>1 也会置 `max`；按
     startup.cpp，`maximum_main_page_groups` 实际为 **37450**（round17 文档亦记录
     `maximum=37450`），`minimum_main_page_groups=4096` → extra **33354 页**（不是 4096）。
     按 2560 B/页 = 81.4 MiB、按 round17 文档的 5120 B/页 = **162.9 MiB**，均 **>16 MiB** →
     初版 16 MiB 默认下 C8/262k 仍会设置 `resident_cap=minimum`，**不会** host_payload=0/图捕获。
     要得到 lead 期望的 C8/262k 全驻留，需要至少 `NINFER_KV_DUMMY_RESIDENT_MAX_MIB=192`
     （或 256）并接受 +163 MiB（若 stride 5120）设备占用；或改 recipe 的
     `NINFER_KV_AUTO_LANE_TOKENS`/逻辑容量（会改变 KV capacity 语义）。C8/1M 默认（kv budget
     `max`，extra≈133413 页，325/650 MiB）在 192/256 MiB 阈值下仍保持 cap；但 C8/1M 若显式
     `KV_AUTO_LANE_TOKENS=262144`（extra 28672 页，70/140 MiB）则可能被 192 MiB 阈值放开——
     需按实际 payload_stride 选择阈值或单独规则。**本轮按 lead 明确要求实现默认 16 MiB 纯阈值
     规则与对应 host 单测，未擅自改默认值。** GPU 启动日志会打印实际 extra bytes 与 threshold，
     可直接核对 stride。
5. **R5 新并发**：C3/C5/C6/C7 为新几何，需 GPU 逐 C 短/长/并发验证（EC/state/QSA/window/
   ACTIVE/token_fast）；C8 保持原实测配置。C5..C7 near 为 true-C（state=c/EC12800）。
6. **未做**：R4a（small-band leaf/coarse 切 mapped host）与 R4b（compact active-row index）。
   当前 C8 state1 与 8 启动 QSA index 仍为 16 行 1650 MiB（device leaf），本 wave 未改变
   index 行数；slots/window/pool/free/telemetry 对称性由上述改动解决。

## 4. 改动文件清单（perf-regress）

源码（15）：
- `src/core/controller_recipe.h`
- `src/core/controller_mode.h`
- `src/runtime/engine/engine_core.h`
- `src/runtime/engine/model_instance.cpp`
- `src/models/common/text_arch/execution/expert_path_control.h`
- `src/models/common/text_arch/state/qsa_stream_runtime.h`
- `src/models/common/text_arch/state/qsa_stream_runtime.cpp`
- `src/models/common/text_arch/program/program.h`
- `src/models/common/text_arch/program/program.cpp`
- `src/models/common/text_arch/program/program_impl.cpp`
- `src/runtime/engine/engine.cpp`
- `include/ninfer/engine.h`
- `src/serve/control.h`
- `src/serve/control.cpp`
- `src/serve/generation_service.h`

测试（4）：`tests/test_controller_recipe.cpp`、`tests/core/test_state_ec_dynamic.cpp`、
`tests/runtime/test_three_tier_telemetry.cpp`、`tools/console/test_console_env.py`
脚本（1）：`tools/console/lmcache_console.py`（另同步 release 副本）

## 5. 追加：GPU 实测后的两个默认值（2027-01-01 21:2x，lead 反馈）

### 5.1 dummy KV 默认阈值 16 MiB → 192 MiB
- 依据 lead GPU 实测：C8/262k auto 实际 `maximum=37450 / minimum=4096`，extra=33354 页；
  5120 B/页时 **162.9 MiB**（2560 B/页时 81.4 MiB）。192 MiB 阈值下、且 startup 有效物理
  state base slots 为 1..2 时 C8/262k auto 走 dummy 全驻留（+~163 MiB device：state1
  free≈2385→~2222），no-spec C8 state1 整步图可捕获；startup state>=3 保持 minimum cap
  （见 §6），C8/1M 默认 extra≈650 MiB 仍保持 cap。
- 已改：`kDefaultKvDummyResidentMaxBytes = 192ULL << 20`；`NINFER_KV_DUMMY_RESIDENT_MAX_MIB`
  覆盖保留（0/非法/负/未设语义不变：0 仅 extra=0 全驻留，非法/负/未设→192 MiB）。
- 单测更新：586×2560 pass；33354×5120 pass（162.9 MiB）与 33354×2560 pass；28672×2560
  pass（70 MiB）；C8/1M 默认 133413×5120≈650 MiB fail、133413×2560≈326 MiB fail；192 MiB
  边界 78643×2560 pass / 78644×2560 fail；显式 16 MiB 边界（6553 pass/6554 fail）仍保留；
  env override "8"→8 MiB、invalid/unset→192 MiB。
- 启动日志不变：`[kv-tier] streamed-QSA dummy KV: ... extra=... page(s) x ... B = ... B <=/> ... B ...`，
  其中阈值打印 192 MiB（201326592 B），并打印 `startup_state_slots=...`。

### 5.2 通用框架默认 `NINFER_HEAT_SWAP_BUDGET=8192`（不是 q4native recipe 特例）
- 依据 lead GPU 实测（state1 C8 recipe + 显式 kv262144 + 显式 profile+ADAPTIVE=1、spec none、
  42-token chat prompt、同 prompt 连续 128-token 请求）：
  - 默认 swap budget 192：round1 swaps=192、coverage 0.786→0.837、decode 56–70 tok/s；
  - `NINFER_HEAT_SWAP_BUDGET=8192`：swaps=4143、coverage 0.7874→0.9882、`[decode-gpu]` mean
    14.0→**8.0 ms**、decode **116.9/115.2/123.1 tok/s**；交替两种 prompt 时第一族
    120.4/117.9、第二族 84–88；re-seat 后 `[graph] ordinary family captured` 重新出现。
- **最终实现（按用户指示从 recipe 迁到通用框架层）**：`src/core/expert_heat_policy.h` 的
  `Config::configured_swaps` 默认值 **192 → 8192**（所有模型/variant/场景统一）；
  `config_from_env()` 仍用 `NINFER_HEAT_SWAP_BUDGET` 覆盖（非负整数；未设/空/非法/负回退
  8192，0 是合法显式值），`smooth_swap_budget` 通用公式不动（C1=configured；
  C2..C3=min(configured,96)；C4..C15=min(configured,64)；C16+=min(configured,32)）。
- `controller_recipe.h` 的 q4native 分支已**删除** `add("NINFER_HEAT_SWAP_BUDGET", "8192")`
  及注释；recipe env 计数恢复原值：Auto/Perf DFlash2 C1=35、C2/C4/C8=38；Stable C1=34、
  C2/4/8=37；MTP 再 +9。recipe 测试移除该 env 断言，并新增
  `env_value(full_env, "NINFER_HEAT_SWAP_BUDGET") == nullptr`，锁定 heat 默认由通用层提供、
  不是 q4native 特例。
- adaptive hot-set 默认确认：`expert_heat_policy.h` 的 `env_policy_enabled()` 默认 true；
  `model_instance.cpp` q4native 选择逻辑（约 7073-7079）中 `heat_auto_seed = heat_cfg.enabled
  && hot_set_variant && !policy_off && !adaptive_env_off`，因此即使显式
  `NINFER_EXPERT_PROFILE` 给出固定 seed，只要未显式 `NINFER_EXPERT_PROFILE_ADAPTIVE=0` 或
  `NINFER_HEAT_POLICY=0`，`selection.adaptive` 仍为 true、phase=profiled（controller heat
  policy active）；console 的 `default_console_expert_profile` 只注入 `NINFER_EXPERT_PROFILE`，
  不设置 ADAPTIVE/HEAT_POLICY/HEAT_SWAP_BUDGET（仅在 operator 已显式设置这些 env 时跳过注入），
  故 live console 场景会使用通用默认 8192 且 adaptive 保持开启；只有显式
  ADAPTIVE=0 / HEAT_POLICY=0 才关闭。`repeatable` 模式的后续覆盖
  （HEAT_SWAP_BUDGET=0/ADAPTIVE=0）保持原顺序。
- 测试：`tests/test_controller_recipe.cpp` 新增通用 heat policy 用例（`#include
  "core/expert_heat_policy.h"`）：`Config{}.configured_swaps == 8192`；未设
  `NINFER_HEAT_SWAP_BUDGET` 时 `config_from_env().configured_swaps == 8192` 且 `enabled == true`；
  env `0`→0、`100`→100、`8192`→8192；`bogus`/`-1`/空/`12x`→8192；测试后恢复 unset。
  `smooth_swap_budget(8192, 1)==8192`、`(8192,2/3)==96`、`(8192,4/15)==64`、`(8192,16)==32`，
  并保留 192/50/0 的公式回归断言。g++ 运行输出 `controller recipe: ok`。

### 5.3 本轮附加构建/测试（repo-current）
- 同步 `controller_recipe.h`、`expert_heat_policy.h`、`model_instance.cpp`（§6 gate）、
  `tests/test_controller_recipe.cpp` 到 repo-current 后：
  `ninfer-serve` 增量构建 exit 0，`build-win/apps/ninfer-serve.exe` **2027-01-01 21:57:03**，
  475,470,848 bytes。
- 重建并运行 `ninfer_controller_recipe_test`（`controller recipe: ok`）、
  `ninfer_state_ec_dynamic_test`（OK）、`ninfer_controller_headroom_test`（all checks passed）、
  `ninfer_three_tier_telemetry_test`（all checks passed）、`ninfer_qsa_eager_pin_test`
  （`QSA eager pin cursor: PASS`）；全部 exit 0。
  另重建并运行引用 heat env 的 `ninfer_repeatable_mode_test`（all checks passed）与
  `ninfer_normalize_repeatable_test`（all checks passed），均 exit 0（它们显式写
  `NINFER_HEAT_SWAP_BUDGET=0/192` 的覆盖语义不受通用默认 8192 影响）。
  `python tools/console/test_console_env.py` → `console startup env: ok` exit 0。

## 6. 再次追加：dummy 全驻留限定 startup 有效物理 state base slots 1..2（2027-01-01 21:52 GPU 反馈）

- **GPU 实测依据（new build 21:25）**：
  - C8 state=8 启动（active_lanes=8）auto no-spec：dummy 全驻留后图捕获 batches=8 profiles=64；
    decode req1/2/3 = 80.6/51.0/40.1（r18_arm short probes）；ADAPTIVE=0 仍 90.9/53.5/40.6；
    每请求前 5–6 轮图快（host_submit 1.1–1.4ms、gpu 9–14ms），随后变慢 eager（host_submit
    8–14ms、gpu 20–40ms）。同 build `NINFER_KV_DUMMY_RESIDENT_MAX_MIB=16`（旧 cap、图跳过）→
    87.9/64.7/55.7，与修复前 s8_nospec_short 86.8/67.7/57.9 一致 → state=8 图捕获反而拖慢。
  - C8 state=1 启动（operator override 1）auto：全驻留=37450、图捕获；no-spec 交替请求
    72.7/88.4/118.2/84.6/117.7（热集自适应后 118），k12 state1 121–128；C1 auto no-spec
    113–132。→ 这是想要的 small-state 收益。
- **规则变更**：`controller_streamed_qsa_dummy_kv_device_resident(..., max_extra_bytes,
  startup_effective_state_base_slots)` 现要求 `startup_effective_state_base_slots ∈ [1,2]`；
  `<=2` 的 small-state band（C1/C2、state-profile small band、operator override 1–2）且
  all-indexed 且 extra_bytes≤threshold 才不设 resident_cap；startup state>=3（C5–C8 near
  state=c 或默认 C8 state8）即使 extra 很小也保留 minimum cap（图跳过、eager）。slots=0（未知）
  也保留 cap。
- **传参/日志**：`model_instance.cpp` 用与 `EngineCore::startup_state_base_slots_` 相同的
  `device_state_image_slots(max_concurrency + device_state_slots.value_or(max_concurrency))`
  计算 `startup_state_slots`（operator `NINFER_STATE_IMAGE_DEVICE_SLOTS` 生效后：C8 启动 8、
  C8 --state-slots 1 为 1、C1 为 1、C4 near state1 为 1、C5–7 near state=c 为 c），传入纯函数；
  两条 `[kv-tier] streamed-QSA dummy KV: ...` 日志均打印 `startup_state_slots=...`（cap 分支
  在 slots>2 时追加 `state>=3 keeps minimum cap`）。
- **单测更新**（tests/test_controller_recipe.cpp）：C8/262k extra 33354×5120B(162.9MiB) +
  startup slots 8 → false（仍 cap）、slots 3 → false；slots 1/2 → true；C1 586 页 + slots1 →
  true；C8/1M 133413×5120B(~650MiB) slots1/8 → false；28672×2560B(~70MiB) slots1 → true、
  slots8 → false；extra=0 也只在 slots1 且 threshold0 时 true、slots8 → false；slots0 → false；
  阈值边界/显式16MiB 边界保留。
- **构建/测试**：同步 `controller_recipe.h`、`model_instance.cpp`、`tests/test_controller_recipe.cpp`
  到 repo-current 后，重新增量构建 `ninfer-serve` 与 recipe/state_ec/headroom/telemetry/qsa
  eager pin 测试并运行，全部 exit 0；exe 时间与大小同 §5.3（2027-01-01 21:57:03，
  475,470,848 bytes）。heat 默认改通用层后 recipe 测试新增的 heat 用例也在同一构建中通过。

## 7. 再追加：C8 near vision 启动 QSA 默认统一 16K（2027-01-01 22:18 GPU 定位）

- **问题**：C8 q4native near vision（262k recipe applied）在 operator state override
  （`NINFER_STATE_IMAGE_DEVICE_SLOTS=1` 等，effective_state_base_slots < 8）时，启动期
  QSA 默认被 `controller_recipe_c8_qsa_stream_slots_default` 的
  `effective_state_image_slots < startup.concurrency` 条件 opt-out，回退到 4096
  （`[qsa-tier-plan] slots=4096 slots_source=explicit`；state-profile small growth 到
  idle 才改 32768/131072）。若首请求在 growth 前到达，prefill 用 4096 且
  `slots_cover_visible=0`，可能退化。
- **修复（通用，小改）**：`controller_recipe_c8_qsa_stream_slots_default` 的 near+vision
  分支不再要求 `effective_state_image_slots >= startup.concurrency`；参数保留（API 兼容）。
  即 C8 near vision（auto-safe near、state_image_slots>=8、262k、vision）启动默认恒为
  **16384 / 32768（Auto window）**，与 state-profile canonical construction restore 目标
  一致；随后 small-band growth 到 32768/131072（state1/C1/C2 等效）。不再出现 4096 瞬态。
  保持：non-vision 8192、full/low 4096；显式 `NINFER_QSA_STREAM_SLOTS` env 仍优先
  （set_env_default 不覆盖 operator env）。
- **依据（lead GPU 定位）**：prefill 回归主因不是 QSA/decode 改动而是 DFlash2 k12 的
  16-row pack（workspace +95MiB；k5 行=8）：state1 long 108K spec none adaptive on prefill
  3.95k/4.21k、adaptive off 4.05k/4.30k、adaptive off+KV cap16 4.06k/4.29k；DFlash2 k5
  3.89k/4.12k；DFlash2 k12 **3.45k/3.63k**（live k12 同样 3.42/3.62）→ 后续 live 改回 k5
  保 prefill。state8 16K 实测 prefill 3.79–3.95k 达标。
- **测试更新**（`tests/test_controller_recipe.cpp`）：原 effective=1 opt-out 4096 断言改为
  16384；新增 C8 near vision effective slots 1..7 循环均 16384（c8 helper 与 q4native
  helper 各一组）；保留 effective=8 → 16384、non-vision（8/1）→ 8192/0(c8 helper)/8192、
  full（8/1）→ 0、low(1) → 4096、C3/C4 16K、C5..C7 vision16K/nonvision8192、其它 context
  (131072/1048576) → 0、其它 variant、未 applied recipe 等用例。g++ 运行
  `controller recipe: ok`。
- **模型注释**：`controller_recipe.h`（c8 helper、q4native helper、restore helper 注释）与
  `model_instance.cpp`（QSA 默认块注释）更新：operator state override 不再 opt-out 启动
  16K；首请求前不再有 4096 瞬态。
- **构建/测试（repo-current）**：同步 `controller_recipe.h`、`model_instance.cpp`、
  `tests/test_controller_recipe.cpp` 后增量构建：
  - `ninfer-serve` exit 0，`build-win/apps/ninfer-serve.exe` **2027-01-01 22:20:38**，
    475,470,848 bytes。
  - PASS exit 0：`ninfer_controller_recipe_test`（controller recipe: ok）、
    `ninfer_three_tier_telemetry_test`（all checks passed）、`ninfer_qsa_eager_pin_test`
    （QSA eager pin cursor: PASS）、`ninfer_state_ec_dynamic_test`（OK）、
    `ninfer_controller_headroom_test`（all checks passed）。
  - 预期 live 日志：operator override state1 下 `[defaults] q4native C8/262k ... QSA stream
    slots -> 16384 ... (task-102/R5 ladder / task-56 16K knee; NINFER_QSA_STREAM_SLOTS env
    wins)`，随后 `[qsa-tier-plan] ... slots=16384 slots_source=explicit ...`（非 GPU 运行，
    待 lead GPU 核对）；显式 env 仍显示 operator 给定 slots。

## 8. 再追加：deferred pool-graph recapture 永久 skip 重试循环修复（2027-01-01 22:28）

- **live 现象**：DFlash2 k5/k12、C8 state1 auto、整步图已捕获、adaptive hot-set re-seat 后：
  `[ctl] deferred pool-graph recapture starting: capacity 12782 MiB ...` →
  `[wddm-governor] recapturing whole-step decode graphs ...` →
  `[spec-finish] host-complement gate: T=1 captured Finish disabled` →
  `[graph] speculative family NOT captured` →
  `[graph/wddm] decode graph recapture skipped: no decode graph family captured (eager until restart)`
  每 5 s 重试；期间 QSA 小状态生长一直 `deferred: reason=capturing`。
- **根因**：`Program::recapture_decode_graphs_impl` 的两处永久 skip 分支
  （`host_leg_graph_mode && !repivoted` 的 static host-leg partition unavailable；
  `!has_captured_decode_graphs()` 的 prepare_graphs 未捕获任何 family）只置
  `decode_graphs_released=true`，未置 `graph_recapture_disabled`（即
  `decode_graph_recapture_disabled()`）。engine 的 `try_recapture_deferred_pool_graphs_idle`
  每 5 s 重跑 `resize_expert_pool_checked`，resize 仍返回 released → `pending` 保留 →
  永久循环；`state_profile_qsa_capturing()` 因 `pool_graph_recapture_pending_` 为真持续阻断
  QSA 小状态生长。
- **实现（通用，无模型特例）**：
  - `src/models/common/text_arch/program/program.cpp`：上述两处永久 skip 分支在
    `clear_all(); decode_graphs_released=true;` 后同时置
    `impl_->graph_recapture_disabled = true`，保留原日志。`decode_graph_recapture_disabled()`
    语义（one-way eager until restart，WDDM recovery 保持 baseline/backoff、
    apply_pending_vision_recapture 清 pending、note_recapture_pending_if_released 不排 pending）
    不变。transient 分支不置位：QSA host-tier flush refused（headroom 返回后重试）、
    StateImage capture-slot 等待、host reserve/异常 catch 仍保持可重试。
  - `src/runtime/engine/pool_graph_recapture_policy.h`（新，host-testable 纯逻辑）：
    `should_schedule_pending(released, disabled)`、`after_attempt(...)`（返回
    pending/retry_at/completed/stopped_permanently_disabled；disabled+released → 清
    pending、retry_at=0、stopped，且以后不再排 5 s 重试）与
    `qsa_state_profile_capturing(pending, vision_pending, any_capture_decision)`。
  - `src/runtime/engine/engine_core.h`：
    - `try_recapture_deferred_pool_graphs_idle()`：入口若 program
      `decode_graph_recapture_disabled()` 为真则清 `pending/retry_at`（released 时打印
      `[ctl] deferred pool-graph recapture stopped: decode graph recapture permanently disabled
      (eager until restart)`）；resize 后经 `after_attempt`：若仍 released 且 disabled → 清
      pending/retry_at 并打印同一 stopped 日志（不再设 now+5000）；catch 分支同样在
      disabled+released 时清 pending/打印 stopped，否则保留 5 s 重试。
    - `note_recapture_pending_if_released` 改用 `should_schedule_pending`；
      active headroom resize（~4739）、resize 异常路径（~4782）、slow-dial pool resize（~6090）
      的 set-pending 点均加 disabled 守卫。
    - `state_profile_qsa_capturing()` 改用纯 helper；pending 清除后 QSA resize 不再被
      `reason=capturing` 阻塞（仍需 vision pending / capture decision 为 false）。
  - `program_impl.h` / `program.h` 注释同步说明永久 skip 会置位、transient 不置位。
- **测试**：`tests/runtime/test_qsa_resize_refusal.cpp` 新增 deferred recapture 纯策略用例：
  released+enabled 才排 pending；released+disabled 不排；transient 保留 pending 且
  retry=now+5000；永久 skip 清 pending/retry_at=0 且后续 now 不再重排 5 s；captured →
  completed 清 pending；QSA capturing gate 在 pending 时 true、清除后 false，vision pending/
  capture decision 仍 true。g++ 与 MSVC exe 均输出 `qsa_resize_refusal: ALL PASS`。
- **构建/测试（repo-current）**：同步 `pool_graph_recapture_policy.h`、`engine_core.h`、
  `program.cpp`、`program.h`、`program_impl.h`、`test_qsa_resize_refusal.cpp` 后增量构建：
  - `ninfer-serve` exit 0，`build-win/apps/ninfer-serve.exe` **2027-01-01 22:31:21**，
    475,471,360 bytes。
  - PASS exit 0：`ninfer_qsa_resize_refusal_test`（ALL PASS）、`ninfer_controller_recipe_test`
    （controller recipe: ok）、`ninfer_three_tier_telemetry_test`、`ninfer_qsa_eager_pin_test`、
    `ninfer_state_ec_dynamic_test`、`ninfer_controller_headroom_test`、
    `ninfer_wddm_recovery_test`（WDDM pressure recovery state machine: all checks passed）。
- **未做**：GPU 实机验证（待 lead 在 adaptive on、k5 下确认：无 5 s 循环、QSA growth 正常、
  hot-set 生效、prefill 3.8–4.1k、短/长 decode）。R4b 未动（另派 agent）。
