# Round 18 / task-102：C1–C8 控制器 recipe 审计 + state 8↔1 对称性（内存 / QSA index / pool headroom / 构造几何）

- 工作树：`H:\TeleAgentWorks\perf-regress` HEAD `c8ca1d8ea`（未 commit）。
- 本轮**只读审计**：未改任何源码、未跑 GPU、未 commit；唯一写入是本文件。
- 输入用户观测（2027-01-01 20:32）：C8 启动 `fixed=5399`、QSA `n_blocks=1M`、`table_rows=16`、
  `index=1320MiB`；8→1 后 QSA index 仍 16 行、fixed/statemapped 偏大、free≈1.2GiB；
  state=1 启动 `fixed=4391`、1→8 时 QSA restore 到 `4096/32768` 而非 `16384/32768`。
- 相关实测背景见 `round18-summary-2027-01-01.md`、`round17-wddm-longrun-stability-2027-01-01.md`。

## 0. 结论摘要（先看这一节）

1. **C3/C5/C6/C7 当前完全落不到统一 recipe**（`controller_recipe_profile_for` 只接受 1/2/4/8，
   `controller_recipe.h:346-348`）。CLI/schema 允许 1..8（`src/product/config/schema.cpp:410`，
   `kMaximumConcurrency=8`），console 甚至允许 1..64（`tools/console/lmcache_console.py:1525`）。
   C=3/5/6/7 启动时日志会打印 `[recipe] gate=... ignored ... requires ... C in 1/2/4/8`，
   **全部 recipe env（Auto/Perf DFlash2 下 C1=35、C2/4/8=38）一个都不下发**：回落到 streamed-QSA c>=2 的 EC=17000 MiB 默认
   （`model_instance.cpp:3629-3640`）、无 `HL_PIN_INCREMENTAL`、无 token_fast、无 MTP/
   active/leg 等；console 的 `unified_q4native_console_scene` 同样排除它们，固定 expert profile、
   prefill staging、DFlash2 k7 默认也不下发。**这是把非调优并发数静默降级成 legacy 配置。**
2. **1→8 restore 4096 的根因**：`qsa_construction_slots_` 记录的是**启动时实际 QSA capacity**
   （`engine_core.h:8707-8715`），而 C8 的 16K QSA 启动默认依赖
   `effective_state_image_slots >= 8`（`controller_recipe.h:704-716`、`model_instance.cpp:6572-6576`）。
   state=1 启动（`NINFER_STATE_IMAGE_DEVICE_SLOTS=1`）时 effective=1 → 16K 被 opt-out，construction
   记成 4096/32768；8 启动记成 16384/32768。state>=3 时 state-profile 直接回退到
   `qsa_construction_*`（`controller_mode.h:494-508`、`engine_core.h:3161-3163`），于是 1→8
   restore 成 4096/32768。**state-profile 的"恢复目标"必须是场景/recipe 的规范目标，而不是被启动
   override 改过的实际值。**
3. **QSA index/coarse planes 不随 active rows 变化**：`QsaStreamLayerRuntime` 构造时按
   `n_blocks = table_rows × blocks_per_row`（table_rows = max_concurrency × loop passes = 16）一次性
   分配 leaf keys/scales + coarse keys/scales（`qsa_stream_runtime.cpp:182-277, 305-339`；
   `decoder_state.cpp:251-255`、`startup.cpp:240-249`）；`resize_capacity` 只重建 host window 与
   device slot pool（`qsa_stream_runtime.cpp:983-1124`）。C8 T=2 + Q8/coarse（live 默认）时
   **leaf 1320 MiB + coarse 330 MiB = 1650 MiB 设备显存恒为 16 行**，state=1/2 仍是 16 行。
   **注意：state=1 启动并不会让 QSA index 变小**（max_concurrency 仍为 8、T=2 capacity 仍 16 行）；
   只有 C=1 或 loop-off 才更小。lead 问题里的"state1 启动 QSA index 较小？"答案为：对 C8
   `STATE_IMAGE_DEVICE_SLOTS=1` 启动，**index 与 8 启动相同（1320+330 MiB）**。
4. **fixed=5399 vs 4391 的 1008 MiB 差 = StateImage VMM 映射容量差**（8 张 vs 1 张物理 image ×
   2 loop passes）：`fixed` 分解见 §2.2。StateImage VMM 尾部**在缩小到 1 时确实会释放**：
   `resize_state_image_slots` → `state_slot_major_arena->shrink_to`（`program_impl.cpp:1871-1930`），
   T=2 时每 base 144 MiB（2×75,497,472 B），8→1 共释放 1008 MiB。`[state-slot-major] ... mapped=`
   与 `[tier-plan] fixed=` 都只在启动打印一次；`/control/state.tiers.state_images_mib` 用
   `active_base_slots × geometry.state_image_bytes`（≈71.4 MiB/base）**漏掉 loop passes 和 slot
   对齐**（`control.cpp:623-625`）：state8 报 ~571 MiB（实际映射 1152），state1 报 ~71 MiB（实际 144）。
   因此"缩到1后 statemapped 仍偏大"**要么是读了启动日志/旧 telemetry，要么 state 缩容没有真正走到
   active=1**（见 §2.5 的 60s/步冷却与 idle 条件）。
5. **pool headroom 的 8→1 与 1→8 不对称（最可能解释 free 1.2 vs 2.3–2.5 GiB）**：
   `state_ec_dynamic_active_pool_ceiling_mb` 用历史高水位 `high_water > active` 时把 EC 上限抬到
   VMM 上限（`expert_path_control.h:507-516`；`engine_core.h:4308-4338`）。8 启动缩到 1 时
   `high_water=8, active=1` → EC ceiling 从 12782 抬到 ~15999 MiB，加上 state 释放的 1008 MiB，
   空闲 free 被池扩张吸走；而 state=1 启动时 engine 把 **`state_image_max_base_slots()`（恒为 8）**
   传给 `controller_recipe_pool_growth_ceiling_mb`（`engine_core.h:8641-8644`），错误地始终套用
   C8 true-8 限制（`controller_recipe.h:672-690` 要求 effective base slots，文档明确说 operator
   state override <8 应 opt out），所以 1 启动的 EC ceiling 一直卡在启动值 12782，free 留在
   2.3–2.5 GiB。这是一条**依赖启动历史/地址空间容量的策略**，不是当前 state 的纯函数。
6. **QSA state-profile 的 window 目标也来自启动记录**：`qsa_construction_window_blocks_` 是启动
   mode 下的值（Auto/Stable large geometry cap=32768，Performance=131072）；运行时切 mode 后
   state>=3 restore 仍用旧值（`engine_core.h:3161-3163`）。应改为当前 mode 的
   `qsa_host_tier_window_cap(mode, n_blocks)` 推导。
7. **tier-plan 的 QSA 记账不一致**：`tier_input.ram` 用 `table_rows = max_concurrency`（未乘 loop
   passes，`model_instance.cpp:7865-7867`），而真实 runtime 是 `max_concurrency × loop_kv_passes`
   （`startup.cpp:248-249`）→ C8 T=2 的 QSA slot table/backing 记账少一半（20 vs 40 MiB；
   10.4 vs 20.8 GiB logical backing）；QSA leaf/coarse 设备显存（1650 MiB）完全不在 planner/fixed 里
   （round17 文档亦已注明 live outside persistent layout）；`fixed` 是构造时快照。

---

## 1. C1–C8 实际 recipe / 环境默认

### 1.1 门控与支持集合

- 统一 recipe gate：`NINFER_CONTROLLER_RECIPE` unset/空 = default（仅 q4native）；`0`=off；
  其它非空=on（全部识别 variant）。见 `controller_recipe.h:117-147`。
- 场景资格（`model_instance.cpp:3257-3275`）：`EnginePurpose::Generation`、q4native/precision/e2
  的 `max_context == 262144`（qwen4exp 为 >=4096）、`profile.supported`、
  `NINFER_FAMILY_DEFAULTS != 0`、artifact 名识别成功。
- `controller_recipe_profile_for`：`concurrency` 必须在 {1,2,4,8}，否则返回 `supported=false`
  （`controller_recipe.h:346-348`）；名字 `q4native-262k-unsupported`，其余字段为 0。
  单测明确断言 C=3 不支持（`tests/test_controller_recipe.cpp:572-580`）。**这是当前设计，不是
  偶发 bug；问题在于 CLI/console 暴露了 1..8 而没有拒绝或补齐。**
- 不被 recipe 支持的 C：`apply_controller_recipe_defaults` 直接 return（`3257-3275`），
  `controller_recipe_note_variant` 已置 recognized=true，但 `applied=false`；
  `init_wddm_governor` 在 default gate 下仍会启用（只有显式 gate 且未 applied 才 disable，
  `engine_core.h:7995-8006`）。

### 1.2 受支持 C 的 recipe 矩阵（q4native 262k）

Auto 模式（`controller_recipe_profile_for` + `controller_recipe_apply_auto_safe`）：

| C | Auto Full（free≥heavy 24300 / light 22750） | Auto Near（≥22000） | Auto Low（<22000） | QSA slots（引擎实际） | QSA window Auto | chunk / ALLOW_BIG | keep_tail | token_fast | ACTIVE | HOST_LEG_GRAPH_BATCH |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | EC16000, state1 | EC14900, state1 | EC14000, state1 | auto：32768..65536（T=2 n_blocks=131072，visible_need=65536，随 VRAM budget 上浮） | 131072 | 4096 / 1 | 1 | 无 | 1 | 1 |
| 2 | EC16000, state2 | EC14900, state1 | EC14000, state1 | auto：32768..65536（n_blocks=262144） | 131072 | 4096 / 1 | 1 | 有 | 2 | 2 |
| 4 | EC16000, state4 | EC14000, state1 | EC14000, state1 | 16384（`controller_recipe_qsa_stream_slots_default`，所有 mode） | 32768 | 4096 / 1 | 1 | 有 | 4 | 4 |
| 8 | EC15300, state8 | EC12800, state8（仅 vision true-8 near；否则见注） | EC14000, state1 | near+vision+effective state≥8 → 16384；否则 vision 4096 / 非 vision 8192 | 32768 | 4096 / 1 | 默认 0；发现 LOOP adapter 时 1 | 有 | 8 | 8 |

注：
- `qsa_stream_slots` recipe 字段恒为 0（q4native 不拥有），上表"QSA slots"是 `model_instance.cpp`
  的引擎默认：`<4` 走 `QsaStreamRuntime` auto（`qsa_tier_policy.h:179-206`：历史默认 32768，若
  VRAM budget 足够可上浮到可见需求 `blocks_per_row`，262K 即 65536）；`>=4` 由
  `apply_qsa_streamed_profile_defaults` 显式 `set_env_default(NINFER_QSA_STREAM_SLOTS, ...)`
  （`model_instance.cpp:6569-6602`）：C8 near vision true-8 由
  `controller_recipe_c8_qsa_stream_slots_default` 给 16384（需 recipe applied、auto_safe Near、
  vision、C8、262k、startup.state_image_slots≥8、effective device state slots≥8）；C4 由
  `controller_recipe_qsa_stream_slots_default` 给 16384；其余 vision C>=8 4096、其它 8192。
- QSA window 由 `qsa_host_tier_policy` 决定：Auto/Stable `window_cap=131072`、large geometry
  （n_blocks>262144）`32768`；Performance large `131072`；C4/C8 n_blocks 524288/1048576 → Auto
  32768；C1/C2 ≤262144 → 131072。
- 自动 QSA 预算上浮（C1/C2/C3；C1 的 max_base=1 不参与 state-profile）会与 state-profile
  small 目标 32768 交互：若构造时 auto 选了 65536，state-profile（C2/C3 等 max_base≥2 的场景）
  会把 slots 缩回 32768（见 §2.4 注）。
- Performance：EC/state 与 Auto 经同一 auto-safe tier 表（`controller_recipe_auto_safe_tier`
  仅对 Stable 强制 Full）；`keep_tail=0`（发现 LOOP adapter 时 C8 由
  `controller_recipe_with_loop_capture` 改 1）、`ALLOW_BIG=1`、`lane_quantum` C>=2 为 8、
  QSA window 大几何用 131072。
- Stable：EC14000、state1、chunk2048、ALLOW_BIG=0、keep_tail=1、lane_quantum=1；QSA slots 同
  引擎默认（C4 仍 16384，C8 4096/8192），C8 Stable window large cap 32768。
- `keep_tail` C8 实际值取决于 startup 是否发现 loop adapter：`discover_loop_adapter_for_artifact`
  先于 recipe 执行（`model_instance.cpp:3572-3583`），发现 adapter 即设 `NINFER_LOOP_ADAPTER`，
  `controller_recipe_loop_runtime_requested()` 为 true → C8 Auto/Performance keep_tail=1
  （`controller_recipe.h:490-510`）。live（自动发现 looped adapter）应视为 keep_tail=1。

### 1.3 不受支持 C 的实际回落（Auto，重场景/262k，console 默认启动）

| C | recipe | EC | state_images（物理） | QSA slots | QSA window Auto | chunk | ACTIVE_CONCURRENCY | leaf index | token_fast |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 未应用 | **17000 MiB**（streamed-QSA C≥2 默认；未设 env 时）；tier gate 可能再按 grant 裁剪 | 6（Auto/Perf；logical=2c=6，policy 8 被 clamp）/ Stable 2 | auto 32768..65536（n_blocks=6×65536=393216） | 32768 | 4096（console 默认 1024 经 family 提升，`model_instance.cpp:6934-6945`） | 3 | device | 无 |
| 5 | 未应用 | 17000 | 1（`model_instance.cpp:6621-6622` c>=4&262k 的默认） | 8192（C5-7 引擎默认） | 32768 | 4096 | 5（非 vision）/ 4（vision，`6631-6636`） | host mapped（c>=4 默认 `LEAF_HOST=1`，`6533-6534`） | 无 |
| 6 | 未应用 | 17000 | 1 | 8192 | 32768 | 4096 | 6 / vision 4 | host mapped | 无 |
| 7 | 未应用 | 17000 | 1 | 8192 | 32768 | 4096 | 7 / vision 4 | host mapped | 无 |

说明：
- C3 无 `NINFER_QSA_STREAM_SLOTS`（<4），走 auto；C5-7 走 c>=4 显式 8192。
- QSA Q8+coarse 默认由 `apply_qsa_streamed_profile_defaults` 设置（`6525-6532`）；C4/C8 因
  recipe 先写 `NINFER_QSA_INDEX_LEAF_HOST=0`（`set_env_default` 只检查 getenv 是否存在，
  `model_instance.cpp:6402-6410`），引擎的 C>=4 `LEAF_HOST=1` 默认被挡住 → **C4/C8 设备 leaf**；
  C5-7 无 recipe → **host mapped leaf**（host pinned，PCIe 读）。同样的"recipe 值挡住后续
  default"也发生在 `STATE_IMAGE_DEVICE_SLOTS`（recipe 值挡住 `6621` 的 1）和
  `CONTROLLER_ACTIVE_CONCURRENCY`（recipe=c 挡住 vision 的 4），这是预期/需明确的交互。
- 无 recipe 时 n_blocks 仍按 max_concurrency×loop_passes 计算（C3=6 行、C5=10 行、C6=12 行、C7=14 行）。
- C3/5/6/7 console 不在 `unified_q4native_console_scene`（`lmcache_console.py:983-1000`），
  因此也没有 console 的 `NINFER_EXPERT_PROFILE`、`NINFER_PREFILL_HOST_STAGE=1`、DFlash2 k7
  draft 默认。
- QA：console `--max-concurrency` 接受 1..64（`1525`），engine schema 1..8（`schema.cpp:410`）；
  C>8 会在 engine 启动被拒（`model_instance.cpp:3673-3675`），C3/5/6/7 则静默降级。

### 1.4 recipe env 列表（q4native DFlash2 / 非 MTP，按 `controller_recipe_env_defaults`）

- **始终下发（34 项，受支持 C）**：`NINFER_DFLASH2_PACK_GRAPH=1`、`NINFER_EXPERT_CACHE_MB`、
  `NINFER_STATE_IMAGE_DEVICE_SLOTS`、`NINFER_CONTROLLER_ACTIVE_CONCURRENCY`、
  `NINFER_KV_AUTO_LANE_TOKENS=262144`、`NINFER_HL_PIN_INCREMENTAL=1`、
  `NINFER_STATIC_PLACEMENT=1`、`NINFER_SEAT_PRESERVE=1`、`NINFER_EXPERT_HOST_ARENA_MB=19000`、
  `NINFER_HOST_FULL_PIN=1`、`NINFER_UPLOAD_ARENA_LEASE=1`、`NINFER_MTP_RESIDENT_EXPERTS=2`、
  `NINFER_HOST_LEG_GRAPH=1`、`NINFER_HOST_LEG_GRAPH_BATCH=<c>`、`NINFER_PREFILL_HOST_FULL=1`、
  `NINFER_PREFILL_FAST_SET=1`、`NINFER_PREFILL_FAST_SET_STATIC=1`、`NINFER_ENSURE_SKIP_RESID=1`、
  `NINFER_PREFILL_HOST_ALIAS=1`、`NINFER_PLE_PREFETCH=0`、`NINFER_CPU_SPLIT_FAST=1`、
  `NINFER_QSA_INDEX_LEAF_HOST=0`、`NINFER_QSA_REFINE_SPLIT=16`、`NINFER_QSA_TIER_GROUP0=2048`、
  `NINFER_QSA_RESOLVE_PARALLEL=1`、`NINFER_QSA_INDEX_WINDOW=256`、`NINFER_QSA_REFINE_FAST=1`、
  `NINFER_QSA_NO_TIER_WINDOW_DIRECT=0`、`NINFER_QSA_TIER_DIRECT_GUARD=1`、
  `NINFER_QSA_SAFE_HOST_FALLBACK=1`、`NINFER_QUEUE_PREFILL_RATE=4000`、
  `NINFER_MIN_FREE_AFTER_MIB=600`、`NINFER_PREFILL_KEEP_TAIL_CAPTURE=<0|1>`、`NINFER_TIER_PLE=1`。
- **Auto/Performance 额外 +1**：`NINFER_ALLOW_BIG_PREFILL_CHUNK=1`（Stable 不发）。
- **C≥2 额外 +3（token_fast）**：`NINFER_MOE_TOKEN_FAST=1`、`NINFER_Q5_C8=1`、
  `NINFER_DEC_Q8_SHARED=1`（C1 不发；C3/5/6/7 无 recipe）。
- **MTP backend 额外 +9**：`NINFER_SPEC_GRAPH`、`NINFER_CPU_DOORBELL`、`NINFER_CPU_DOORBELL_GRAPH`、
  `NINFER_POOL_ADMIT`、`NINFER_POOL_SEAT`、`NINFER_POOL_UPLOAD`、`NINFER_AHEAD_BARRIER`、
  `NINFER_SKIP_DRAFT_AHEAD`、`NINFER_PUBLISH_FILL_WINDOW`（全 =1；DFlash2/none 不发）。
- 计数：Auto/Perf DFlash2：C1=35、C2/C4/C8=38；Stable：C1=34、C2/4/8=37；MTP 再 +9（C2/4/8
  Auto MTP=47）。C3/5/6/7=0（全部缺失）。
- **不发的关键项**：`NINFER_QSA_STREAM_SLOTS`（q4native 永远不拥有，见 §1.2）、
  `NINFER_QSA_HOST_TIER_WINDOW`（policy 所有）、`NINFER_PREFILL_LANE_QUANTUM`（live 所有）、
  `NINFER_EXPERT_PROFILE`（recipe 不发；console 对 unified 场景额外注入
  `NINFER_EXPERT_PROFILE` 与 `NINFER_PREFILL_HOST_STAGE=1`，`lmcache_console.py:1009-1055,
  1711-1726`）。
- 其他引擎默认（recipe 之后）：`NINFER_QSA_STREAMED`、`NINFER_QSA_HOST_TIER=1`、
  `NINFER_QSA_INDEX_Q8=1`、`NINFER_QSA_INDEX_COARSE=1`、`NINFER_QSA_VISIBLE_TOKENS`（>262k）、
  `NINFER_KV_AUTO_LANE_TOKENS`（C>1 无 set 时置 `max`，`6646-6654`）、C>=4 的
  `NINFER_QSA_STREAM_SLOTS`、vision C>=8 的 `VISION_MAX_MERGED_TOKENS=4096` /
  `NINFER_CONTROLLER_ACTIVE_CONCURRENCY=4`（仅无 recipe 值时生效）等。

### 1.5 发现的问题（F1–F8）

| 编号 | 级别 | 发现 | 证据 |
|---|---|---|---|
| F1 | 高 | C3/C5/C6/C7 合法但 recipe 被忽略；EC 回落 17000 MiB、无全部 recipe env、无 token_fast/HL_PIN/leg 等，性能与内存几何都非受测配置 | `controller_recipe.h:346-348`、`model_instance.cpp:3257-3275,3629-3640`、`schema.cpp:410` |
| F2 | 高 | console 统一场景/默认 profile/staging/draft 默认均排除 C3/5/6/7；console concurrency 允许 1..64 与 engine 1..8 不一致 | `lmcache_console.py:983-1000,1525,1711-1726` |
| F3 | 高 | C8 16K QSA 启动默认依赖 operator 的物理 state 覆盖（effective_state_image_slots>=8），并被当作 restore 目标；导致 1→8 restore 4096/32768 | `controller_recipe.h:704-716`、`model_instance.cpp:6572-6576`、`engine_core.h:8707-8715,3161-3163` |
| F4 | 高 | QSA index/coarse planes 固定 16 行、不随 active rows 释放/重建；C8 state1/2 仍占 1650 MiB 设备显存（recipe leaf device=0） | `qsa_stream_runtime.cpp:182-277,983-1124`、`controller_recipe.h:597` |
| F5 | 高 | pool headroom 的 C8 true-8 cap 用 `state_image_max_base_slots()`（恒 8）而非 effective 物理 slots，违反 helper 自己的契约；high_water 历史规则使 8→1 提升 EC ceiling 到 VMM、1 启动不提升 → free 1.2 vs 2.3–2.5 GiB 不对称 | `engine_core.h:8641-8644`、`expert_path_control.h:507-526`、`controller_recipe.h:672-690` |
| F6 | 中 | state-profile Construction band 直接回退 `qsa_construction_*`：1）被启动 override 污染（F3）；2）window 不随运行时 mode 变化；3）未区分 canonical 与 startup | `engine_core.h:3161-3163`、`controller_mode.h:494-508` |
| F7 | 中 | 记账/可观测性：`fixed` 与 `[state-slot-major] mapped` 仅启动打印；`tiers.state_images_mib` 漏 loop passes（571 vs 1152 / 71 vs 144）；tier-plan QSA 用 max_concurrency（少一半 slot table/backing）；QSA index/coarse 不在 fixed/tier-plan | `control.cpp:623-625`、`model_instance.cpp:7865-7867,8711-8750`、`control.cpp:621-636` |
| F8 | 中 | QSA auto slots 非确定（32768..65536 随 VRAM budget）；state-profile small 目标固定 32768，会 shrink 被 auto 抬高的 C2/C3 pool；推荐显式钉住或统一规范目标 | `qsa_tier_policy.h:179-206`、`controller_mode.h:408-427`、`engine_core.h:3152-3167` |

---

## 2. state 8→1 与 1→8 对称性审计

### 2.1 机制梳理（谁在什么时机改什么）

1. **state image**：`ProgramImpl::resize_state_image_slots`（`program_impl.cpp:1871-1930`）在 idle/active
   安全点 grow/shrink `StateImageVmmBlockArena` 的尾部映射并 `set_active_slots`，grow 时 zero 新
   slot；`active_base_slots = slot_count / loop_passes`（`1936-1946`）。缩容由
   `try_active_state_ec_shrink` / `try_idle_state_ec_shrink`（`engine_core.h:4345-4599`）驱动：
   峰值需求 < active、sustained low ≥20s、距上次 state change ≥60s（`kStateEcChangeCooldownMs`）
   → 每步只降 1 个 base slot，最低 1；T≥2 loop-active 时必须 idle（`program_impl.cpp:2122-2132`），
   T=1 bypass 可 active-safe。**8→1 需要 7 步、默认至少约 7 分钟**（除非需求长期低且每次冷却到）。
   grow 在 admission 前由 `try_resize_state_images_before_admission`（`engine_core.h:5180-5556`）
   按 queued demand 执行，先按需 reclaim EC 到高水位 ceiling（`5387-5410`）。
2. **EC pool**：attached 时 `controller_recipe_pool_growth_ceiling_mb` 给 `expert_pool_mb` hi；运行中
   state 变化触发 `refresh_state_ec_pool_credit`（`4308-4339`）→ `retune_hi` 到
   `state_ec_dynamic_active_pool_ceiling_mb`。无 state 变化时 headroom 增长由
   `slow_pool_headroom_step`/`try_active_expert_pool_headroom_growth` 按 free band [low,high] 执行。
3. **QSA 几何**：state-profile 由 `request_state_profile_qsa_resize`（`3335-3460`）与
   `apply_state_profile_qsa_resize`（`3462-3630`）驱动，只在 Auto/Performance 默认开启
   （Stable 关闭，除非 `NINFER_STATE_PROFILE_QSA=1`）；band：lanes 1..2 = small → 32768/131072；
   lanes ≥3 = construction → `qsa_construction_*`。resize 走 `resize_qsa_stream_capacity_checked`
   （`2718-2847`）：先 `release_all` retained caches（slots/window 真变化时）、释放整步图与层图捕获、
   重建每层 host window + device slot pool、重建图、刷新 free。**只改 slots/window，不改 index/coarse
   planes、n_blocks、table_rows。**
4. **WDDM**：pressure 对 QSA 只做 slots shrink / window 按 policy cap 收窄；release 恢复 baseline
   （`2905-2972`）。与 state-profile 有互斥/暂停规则（`3358-3378`、`3484-3508`）。

### 2.2 启动几何 / `fixed` 分解（C8 262k、q4native、near、heavy=vision/DFlash2、T=2 capacity）

关键常量：`blocks_per_row = 262144/4 = 65536`；`table_rows = max_concurrency × loop_passes = 8×2 = 16`；
`n_blocks = 16×65536 = 1,048,576`；`block_bytes(rk4v4,2KV heads)=2176`；
`state image slot_bytes = 75,497,472`（72 MiB）；`state_image_bytes = 74,891,264`（71.4 MiB）；
per base slot（T=2）= `2×75,497,472 = 150,994,944` = 144 MiB。

| 项目 | 8 启动（`NINFER_STATE_IMAGE_DEVICE_SLOTS=8`） | 1 启动（operator 覆盖为 1） | 差 |
|---|---|---|---|
| physical state images（base） | 8 | 1 | −7 |
| `state_image_vmm_bytes` = base × passes × slot_bytes | 16×72 = **1152 MiB** | 2×72 = **144 MiB** | **−1008 MiB** |
| anchor_state_slots（`device_state_image_slots(logical=16)`） | 8 | 1 | −7 |
| `[tier-plan] state` = anchor_slots × 74,891,264 | 571 MiB | 71 MiB | −500 MiB |
| `[tier-plan] workspace_graphs`（含未计入 state 的 VMM 差 581 vs 73） | 2414 MiB | 1907 MiB | −507 MiB |
| `fixed` = weights + workspace_graphs + state（+other=0） | **5399 MiB** | **4391 MiB** | **−1008 MiB** |
| QSA index + coarse（设备，leaf device） | 1320 + 330 = **1650 MiB**（不在 fixed） | **1650 MiB** | 0 |
| QSA device slots（构造默认） | 16384 → 340 MiB | 4096 → 85 MiB | −255 MiB |
| QSA window（Auto） | 32768 blocks（pinned host 680 MiB） | 32768（680 MiB） | 0 |
| EC pool 实得（near） | 12782 MiB | 12782 MiB | 0 |

- 推算：weights 2413 + state 571 + workspace_graphs 2414 = 5398（日志 5399 为取整）；state1：
  2413+71+1907=4391。`fixed` 的 1008 差**恰好等于 StateImage VMM 的映射差**；`state` 与
  `workspace_graphs` 只是把 1152/144 拆成 571/581 与 71/73 两个标签。
- **QSA index 1320 MiB 在两种启动下相同**；state1 启动并不会让 index 更小。
- QSA 的 leaf/coarse 是 `cudaMalloc`（或 `cudaHostAlloc`）在 `QsaStreamLayerRuntime` 构造时直接
  分配，不走 persistent layout，故不在 `fixed`/tier-plan。round17 实测 C8 启动
  `QSA streamed_device=2071.9 MiB` = slots 340 + index 1320 + coarse 330 + 表/杂项 ≈82。

### 2.3 QSA index planes 按行/按 state 的账（T=2，Q8+coarse，leaf device）

公式（`qsa_stream_runtime.cpp:182-277`）：每层 leaf keys = `n_blocks×128 B`，scales =
`n_blocks×4 B`；coarse keys = `(n_blocks/4)×128 B`，scales `(n_blocks/4)×4 B`；10 层。
`n_blocks = table_rows×65536`，当前固定 16 行 → 每层 132 MiB leaf + 33 MiB coarse；10 层 =
**1320 + 330 = 1650 MiB**（BF16 leaf 时 256 MiB/layer 更高，Q8 是默认）。

| 实际 active base slots（T=2） | active rows = slots×2 | 若按 active rows 紧凑分配（n_blocks=rows×65536） | leaf+coarse 设备显存 | 相对 16 行节省 |
|---|---|---|---|---|
| 1 | 2 | 131,072 | 165 + 41.25 = **206.25 MiB** | 1443.75 MiB |
| 2 | 4 | 262,144 | 330 + 82.5 = **412.5 MiB** | 1237.5 MiB |
| 4 | 8 | 524,288 | 660 + 165 = **825 MiB** | 825 MiB |
| 8 | 16 | 1,048,576 | 1320 + 330 = **1650 MiB** | 0 |

- 当前实现：**固定 16 行（1650 MiB）**，`resize_capacity` 不触碰。8→1 后仍付 1650；1→8 也一直
  1650；C8 state1 启动同样 1650。
- 行号不是连续前缀：active lanes = s、passes = 2、max_concurrency = 8 时，active rows 为
  `{0..s-1} ∪ {8..8+s-1}`（如 state1 → rows 0,1,8,9）。若只做"按最高行号截断"的简单分配（不改
  kernel 寻址），state1 需覆盖到 row 9 → 10 行 = 825+206.25 = **1031.25 MiB**（只省 618.75）；
  state2 覆盖到 row 10 → 11 行 = **1134.4 MiB**（只省 515.6）。真正按 active rows 需要紧凑行映射
  （见 §3 R4）。
- 若只想立刻释放设备显存：把 leaf 放到 mapped pinned host（`NINFER_QSA_INDEX_LEAF_HOST=1`）可省
  1320 MiB 设备、增 1320 MiB pinned host；coarse host 再省 330 device。代价是 indexer/refine 走
  PCIe（v1.4.0 的 host-leaf 只在 T>=2 图形计划下启用，见 `model_instance.cpp:3551-3559`）。

### 2.4 QSA slots/window 轨迹（Auto，T=2；small band 目标 32768/131072）

设备 slot 显存（10 层×2176 B×slots）：4096=**85 MiB**、8192=170、16384=**340**、32768=**680**；
host pinned window（10 层×2176 B×window）：32768=**680 MiB**、131072=**2720 MiB**。

| 路径 | 构造 | 到 state1/2（small band） | 回到 state8（≥3） | 备注 |
|---|---|---|---|---|
| **8 启动**（C8 near vision true-8） | 16384/32768（340 MiB slots，680 pinned） | 目标 32768/131072：slots **+340 MiB**，window pinned **+2040 MiB**（host） | restore construction 16384/32768 | 4 个 dwell/quiet 默认 30/60/5s；live 置 0 时 shrink 完成后立即执行 |
| **1 启动**（operator state=1） | 4096/32768（85 MiB slots，680 pinned；16K QSA 默认被 effective=1 opt-out） | 目标 32768/131072：slots **+595 MiB**，window pinned **+2040 MiB** | restore construction **4096/32768**（BROKEN：应为 16384/32768） | 1 启动用 4096 起步，增长到 small 目标比 8 启动多花 255 MiB 瞬时增量；稳态相同 32768 |
| **修复后目标** | 8 启动 16384/32768；1 启动仍 4096/32768（启动期允许省内存） | 32768/131072 | **两者都 16384/32768**（C8 near vision；非 vision 8192/32768；C8 full 按 canonical） | window 由当前 mode cap 推导（Auto/Stable 32768，Performance 131072） |

- 1 启动的 "4096" 是合法启动期 opt-out（`tests/test_controller_recipe.cpp:541-542` 明确测试
  effective state1 opts out of C8 16K），**要修的是恢复到满 state 时的目标**，不是取消启动 opt-out。
- 若 C8 Auto 下运行中 mode 切到 Performance：8 启动原本 window=131072；1 启动若按启动记录恢复仍是
  32768 → 需按当前 mode 计算 restore window。
- 稳态 state=1 时两条路径的 QSA slots/window 已相同（32768/131072），前提是 8 启动已走完 state
  shrink（≤2 lanes）+ small-band QSA 生长；过渡期不同。
- C2/C3 的 auto slots 可能被 VRAM budget 抬到 65536，而 small 目标固定 32768 → state-profile 会
  shrink 到 32768；如需确定性几何，建议显式 `NINFER_QSA_STREAM_SLOTS` 或让 small 目标不低于构造
  auto 选择（本审计建议至少记录/日志明确）。

### 2.5 StateImage 实际映射 vs telemetry / "statemapped 偏大"

- 8→1：`resize_state_image_slots` 每步释放 1 base × passes × 72 MiB = **144 MiB**（T=2），
  从 16 slots 降到 2 slots 共 **1008 MiB**；日志为
  `[state-slot-major] manual shrink base=8->7 active=16->14 released=144.0 MiB`（或
  `idle/active shrink ... released=...`）；最终 `active_slots=2`，实际映射 144 MiB。VMM arena 的
  `reserved` 仍是 16 slots 的地址空间（1152 MiB），但只有前缀 mapped；`pool.max_slots=16` 不代表
  1152 MiB 都被占用。
- 若 live 在 `state_lanes=1` 时仍看到 mapped=1152/statemapped 很大：先确认是否读的是启动日志
  （`[state-slot-major] pool ... reserved=1152.0 MiB mapped=1152.0 MiB` 只打印一次），或
  `/control/state.tiers.state_images_mib`（只报 `active_base×71.4`，state1=71、state8=571，永远小于
  实际映射 144/1152，不会显示"偏大"）。若 `/control/state.runtime.state_image_active_base_slots`
  仍 >1，则缩容未完成（T≥2 loop-active 需 idle；每步 60s 冷却；tail slot 被 retained checkpoint
  副本/占用卡住时 `active shrink deferred: tail StateImage slot is in use/pinned`）。
- **建议的观测修正**：`tiers.state_images_mib` 改为 `active_base × slot_bytes × loop_passes`
  （或同时输出 vmm_mapped 与逻辑 image 两个字段）；`resize_state_image_slots` 成功后在日志打印
  `active_slots/mapped_bytes`；`[tier-plan] fixed` 应标注 "startup construction"。

### 2.6 pool headroom / EC 不对称（关键）

1. **cap 参数错误**：`engine_core.h:8641-8644`
   ```
   const std::uint32_t state_base_slots = instance_.program->state_image_max_base_slots();
   const double pool_limit_mb = controller_recipe_pool_growth_ceiling_mb(startup, state_base_slots, ...);
   ```
   `state_image_max_base_slots()` 是 VMM 保留地址空间容量（C8 恒 8），不是"实际持有的物理
   StateImage 数"。`controller_recipe_c8_true8_pool_growth_capped` 的参数和注释（
   `controller_recipe.h:661-678`）要求 `effective_state_image_base_slots`，并说 operator
   override <8 应 opt out；但 engine 传 max 后 **C8 state1 启动也被套上 true-8 限制**
   （`pool_limit_mb = min(vmm, 12782)`，hi=12782）。
2. **high_water 历史规则**：`refresh_state_ec_pool_credit`（`engine_core.h:4308-4338`）在每次
   grow/shrink 后调用 `state_ec_dynamic_active_pool_ceiling_mb(default, baseline, vmm, active,
   high_water, credit)`；该函数（`expert_path_control.h:507-516`）在 `high_water > active` 时直接
   返回 `vmm_ceiling_mb`。
   - 8 启动缩到 2/1：high_water=8、active<8 → ceiling 抬到 VMM 上限（round17 日志实测
     `ceiling 15999`、`pool headroom up 12782 -> 13134`）。
   - 1 启动：high_water=1；即使状态曾长到 8 再缩回，high_water 会变成 8，之后也会抬 ceiling →
     **同一 1 启动也会随历史变化**。
3. **释放 1008 MiB + 抬 ceiling 的净效果**：8→1 后 state VMM 释放 ~1008（若已到 1）、QSA small
   生长 +340，空闲 free 本应显著上升；但 ceiling 抬到 ~15999 使 pool headroom dial 把空闲吸进
   EC（Auto band [1200,1300]、trigger≈1364，或 small-state floor 1400 生效时 band [1400,1500]、
   trigger≈1564），直到 free 回到 band 高边。1 启动因 cap=12782 无池增长，free 留在 2.3–2.5 GiB。
   观测 free≈1.2 GiB（启动 8→1）vs 2.3–2.5 GiB（1 启动）与"EC 增长吸走 ~1.1–1.3 GiB"吻合。
   若小态 QSA headroom floor（`NINFER_STATE_PROFILE_QSA_HEADROOM_FLOOR_MIB`，默认 1400，
   `engine_core.h:3113-3119, 3409-3414`，仅在 `request_state_profile_qsa_resize` 的
   **at_target** 分支/lanes≤2 且非 WDDM 时设置）生效，growth band 会抬到 [1400,1500]；观察 free
   仍 ~1.2 GiB 说明 growth 可能发生在 floor 生效前（或 QSA profile 未 at_target/被 defer），
   需用日志确认（见 §4）。
4. **修复方向（二选一，须 lead 拍板）**：
   - **S1（推荐，C8 true-8）**：C8 applied recipe 的 EC 上限始终 = 启动 baseline（如 12782），
     不随 shrink/grow 改变，不把 state 释放字节转成 EC；high_water 只保留 telemetry。
     这样 8→1 与 1 启动在 state1 都是 EC≈12782、free≈2.3–2.5 GiB；state8 都是 state 1152 +
     EC12782（free 由 state/QSA 决定，一致）。风险：EC 不再利用释放的 state 内存，低并发时
     空闲 headroom 变大；但 WDDM 安全边际更好，符合 round18 state1 live 成功经验。
   - **S2（credit 纯函数）**：credit = `(recipe_state_capacity − active) × slot_bytes × passes`
     （不依赖 high_water），ceiling = `min(vmm, baseline + credit)`，C8 也套用；则 1 启动在
     state1 也会被允许增长到约 13790（credit 1008），两条路径对称但 free 也会降到 ~1.5 GiB
     （floor 1400 时）或 1.2–1.3 GiB（floor 未生效时）。**若采用 S2 必须同时修正
     `engine_core.h:8641-8644` 参数为 effective 物理 slots 并让 floor 在 small band 始终生效。**
   - 无论 S1/S2，`state_ec_dynamic_active_pool_ceiling_mb` 的 `high_water>active → vmm` 分支都要移除
     或改为基于 recipe capacity/active 的纯函数；`state_ec_released_credit_bytes` 的 high_water 输入
     也应替换为 recipe capacity（或按 S1 直接 0）。
5. 过渡期：8→1 的 state shrink 是 7 步（每步 60s 冷却），而 1→8 是 admission 时按需一步 grow；
   定义"同 state 一致"时应以稳态（所有 timer 结束、QSA profile at_target）为准，或在
   transition 日志中明确中间态。若要求快速缩容，可评估 cooldown 参数，但当前是常量不可配。

### 2.7 graph / workspace / recapture

- `resize_qsa_stream_capacity_checked`：实际 slots/window 变化会先 `resources_.release_all`
  （checkpoint/prefix epoch 失效）、`release_decode_graphs_for_memory()`、
  `discard_layer_graph_captures()`，再 resize，最后 `recapture_decode_graphs_for_memory()` 并刷新
  free（`engine_core.h:2754-2844`）。state image grow/shrink 同样释放并重捕获（`5519-5546`；
  idle shrink 走 `resize_state_image_slots_checked`）。所以每次 state/QSA 过渡都有图释放→重建，
  重建后的 graph pool 大小由当前列数/族决定。`fixed` 里的 graph allowance 是构造 anchor 的预留，
  不是实时占用。两条路径如果最终 state/QSA 一致，捕获后的 workspace/graph 也应一致；差异主要来自
  过渡期重捕获次数与是否有 retained context 触发。
- 1→8 grow 前会 `release_decode_graphs_for_memory` + need-reclaim EC（`5387-5456`），所以
  1 启动在首次 8 并发冷启动时会有额外的图重建/EC reclaim 时间（round18 summary 观测首次 8 并发
  4.6s 完成 state 1→8 + QSA restore）。这是过渡成本，不是稳态差异。

### 2.8 host-tier / tier-plan 的 fixed 侧

- QSA host pinned window 随 small/construction 在 32768↔131072 之间变化：host pinned 每层
  2176 B×blocks，10 层合计 680 MiB ↔ 2720 MiB（+2040 MiB host RAM，不是 VRAM）。窗口 resize 由
  `KvStreamHostTier::resize_window` 原子完成，release 侧 `resize_capacity` 会 rollback 失败层。
  `state_profile_qsa_headroom` 对 window 增长要求 `delta + 1 GiB` 可用物理内存
  （`engine_core.h:3261-3266`），不是 VRAM。
- tier-plan 的 host QSA 记账：`qsa_n_blocks = table_rows × blocks_per_row`，但 table_rows 取
  `max_concurrency`（`model_instance.cpp:7865-7867`），漏乘 loop passes → slot table/backing 记账
  少 2×（C8 T=2：slot table 20 vs 实际 40 MiB；backing logical 10.4 vs 20.8 GiB；实际运行
  `QsaStreamRuntime` 用 16 行）。window 记账用请求 window（默认 32768），state-profile 运行期长到
  131072 后 planner 不重算（但 headroom 预检按 delta 另算）。
- QSA leaf/coarse 设备显存（1650 MiB，state1 同样是 1650）不在 planner/fixed；固定 QSA slot table
  (40 MiB) 是 mapped pinned host（UVA），不占 VRAM；host-tier backing 是文件映射。
- 因此"QSA/state 几何的 fixed"必须区分：VRAM fixed（weights+workspace+state VMM+graphs）、
  QSA runtime device（slots+index+coarse+tables，构造后动态/固定）、host pinned（window+table）、
  file backing。把三者混在一个 `fixed` 数字里比较会得到错误结论。

### 2.9 对称性矩阵（Auto，C8 near vision true-8，steady state）

| 字段 | 8→1 后 state=1 | 1 启动 state=1 | 8 启动 state=8 | 1→8 后 state=8 | 当前对称？ | 修复后 |
|---|---|---|---|---|---|---|
| StateImage VMM mapped | 144 MiB（若缩到 1） | 144 MiB | 1152 MiB | 1152 MiB（grow 后） | ✅（稳态） | 同 |
| `fixed` 启动日志 | 5399（启动记录） | 4391 | 5399 | 4391（启动记录） | ❌ 但只是启动账 | 标注 startup / 或动态账 |
| QSA index+coarse device | 1650 MiB | 1650 MiB | 1650 MiB | 1650 MiB | ✅（都 16 行） | 可选按 active rows |
| QSA slots/window | 32768/131072（small band） | 32768/131072 | 16384/32768 | **4096/32768（错）** | ❌ state8 | 16384/32768（canonical） |
| EC pool/ceiling | ceiling 可升到 ~15999，pool 可能 >12782 | ceiling 12782，pool 12782 | 12782（回收后） | 12782（回收后） | ❌ state1 | S1 全 state=12782 或 S2 对称 credit |
| free（观测） | ≈1.2 GiB | ≈2.3–2.5 GiB | ~1.2 GiB | ~1.2 GiB（预计） | ❌ state1 | 同 state 相同 |
| state_images_mib telemetry | 71（漏 passes） | 71 | 571 | 571 | 都少报 | 输出真实 mapped |

---

## 3. 可实施修复方案（按优先级；本轮不修改源码）

### P0-R1：canonical 构造恢复目标 + 当前 mode 的 window

- 目标：state-profile 的 Construction band（lanes≥3）恢复目标 = **场景/recipe 的规范 QSA 几何**，
  而不是被启动 operator state override 影响的 `qsa_construction_slots_`。
- 建议做法：
  1. 在 `controller_recipe.h` 增加纯函数（或扩展现有 helper 参数），输入 applied startup
     (variant/mode/concurrency/context/vision/auto_safe_tier/`startup.state_image_slots`，**不含**
     runtime `NINFER_STATE_IMAGE_DEVICE_SLOTS` override)，返回规范 slots：
     - C8 262k vision near + `startup.state_image_slots>=8` → 16384；
     - C4 262k → 16384；
     - 其它 C8 vision → 4096；C8 非 vision → 8192；C5-7 等按扩展后的规范表（见 R5）。
     现有 `controller_recipe_c8_qsa_stream_slots_default` 的 `effective_state_image_slots` 参数继续
     作为**启动期默认** gate（保持 effective=1 opt-out 单测），另加 canonical 版本供 restore 使用，
     或给该 helper 增加 `bool for_restore` 语义。
  2. `engine_core.h` 在启动记录两个值：`qsa_construction_slots_`/`qsa_construction_window_blocks_`
     （实际构造值，供 WDDM pressure baseline/日志）与新增 `qsa_restore_slots_`/
     `qsa_restore_window_blocks_`（canonical）。
  3. `state_profile_qsa_targets`（3161-3163）把 canonical 作为 construction fallback 传入；
     `target_window` 用 `min(n_blocks, qsa_host_tier_window_cap(current_policy_mode, n_blocks))`，
     若禁止超过实际可分配/构造窗口则再 clamp。small band（1..2）逻辑不变（32768/131072）。
  4. `qsa_state_profile_log_at_target` 的 "construction profile (C4/C8 QSA16K knee)" 文案按实际
     canonical 打印。
- 测试（host，`tests/test_controller_recipe.cpp` 或新 pure helper 测试）：
  - 同一 C8 near vision 场景：8-start canonical = 1-start canonical = 16384；
  - 1-start 启动值仍可为 4096（opt-out 保留）；
  - 非 vision C8 → 8192；C8 full → 4096；C4 → 16384；
  - Auto restore window 32768、Performance 131072（mode 切换）；
  - 现有 small band / C1/C2 目标断言不变。
- 风险：低。若某些场景实际上无法恢复到 canonical（pin/SSD 不足），resize 会按现有 backoff 重试，
  不会破坏；需要 GPU 验证 1→8 实际 restore 日志。

### P0-R2：pool/headroom 纯状态策略

- 修正 `engine_core.h:8641-8644` 传参：传**启动时有效物理 StateImage base slots**（例如从
  `options` 构造时记录的 `effective_state_image_slots`，或在 Program 暴露
  `state_image_initial_base_slots()`/`physical_state_images()`），不能传
  `state_image_max_base_slots()`。这样 helper 的 "operator override <8 opts out" 契约生效。
- 按 lead 决策实现 S1 或 S2（见 §2.6）：
  - S1：`state_ec_default_pool_ceiling_mb_`（C8 true-8 = baseline 12782）在所有 state 保持；
    `refresh_state_ec_pool_credit` 不把 ceiling 抬到 vmm（可保留 `state_ec_credit_bytes_` 仅
    telemetry）；`state_ec_dynamic_active_pool_ceiling_mb` 删除 `high_water>active → vmm` 分支或
    在调用点传 0 credit/默认 ceiling。`state_ec_highwater_pool_ceiling_mb` 仍用于 1→8 前 reclaim
    （确保回到 baseline）。
  - S2：新增纯函数 `state_ec_capacity_credit_bytes(recipe_state_capacity, active, slot_bytes,
    passes)`；`state_ec_dynamic_active_pool_ceiling_mb` 不再读 high_water；启动时
    `state_ec_base_pool_bytes_`/`default_ceiling` 按 effective slots 正确计算；`controller_recipe_c8
    _true8_pool_growth_capped` 仅在 recipe 真的持有 8 个物理 image 时生效（S2 下 C8 state1 也
    被 credit 放开，但仍与 8→1 对称）。
  - 若保留 headroom floor 1400：确保 small-state band（lanes≤2）在 `request_state_profile_qsa_resize`
    **每 pass**都设置 `headroom_sync.floor_mib`（不只在 at_target），且 QSA profile disabled/deferred
    时也明确 floor 语义；否则 EC 增长可能在 floor 生效前吸走 free。
- 测试：
  - engine/host 纯策略新增：给定相同 active=1 与 applied C8 recipe，8→1 与 1 启动的 ceiling 相同
    （S1: baseline；S2: baseline+credit）；active=8 时都回到 default ceiling；不依赖 high_water。
  - controller_recipe_c8_true8_pool_growth_capped 传 effective=1 返回 false（契约测试已有？补）。
  - 日志字段：`[state-slot-major] state<->EC credit` 输出当前 policy 决策（ceil/credit）。
- 风险：中（改 EC 水位会影响 WDDM/free，需要 GPU A/B）；S1 对 C8 最安全且与 round18 state1
  live 结果一致；S2 需重新测 free 与 WDDM 触发。

### P0-R3：可观测性 / 记账修正（低风险，先做）

- `src/serve/control.cpp:623-625`：`tiers.state_images_mib` 改为实际 VMM mapped：
  需要 `slot_bytes` 与 `loop_passes`（可在 Program 暴露 `state_image_mapped_bytes()` =
  `active_slots × slot_bytes`），或新增 `state_images_mapped_mib` 同时保留逻辑值。否则 state8 报
  571 而实际 1152、state1 报 71 而实际 144，永远对不上 `[state-slot-major] pool`。
- `ProgramImpl::resize_state_image_slots` 成功路径打印 `mapped=... active_slots=.../max_slots=...`；
  `[tier-plan] fixed` 文案加 `(startup)`。
- `QsaStreamRuntime::CapacitySnapshot`（`qsa_stream_runtime.h:268-277`）增加
  `index_keys_bytes / index_scales_bytes / coarse_bytes / active_table_rows`（或汇总
  `index_plane_bytes`）；`/control/state.tiers` 输出 `qsa_index_mib` 与 `qsa_table_rows`；
  `[qsa-stream]` 构造日志已打印 index_total/coarse，补 `table_rows` 与 active rows。
- tier-plan `model_instance.cpp:7865-7867` 的 `table_rows` 乘上 `loop_kv_passes`
  （与 startup.cpp:248-249 一致：`loop_adapter().loaded() && num_passes>=2 ? num_passes : 1`），
  避免 QSA slot table/backing host 预算少一半；若预算需要，将 QSA index/coarse device 计入
  `other_fixed`/告警（至少记录，不要静默漏 1650 MiB）。

### P1-R4：QSA index/coarse 按 active rows 分配（内存对称的核心；较大改动）

分两步：

**R4a 桥接（低风险，先释放 VRAM）**
- 在 state-profile small band（active≤2）或任意 active < max_concurrency 时，把 leaf index planes
  从 device 切到 mapped pinned host（复用已有 `NINFER_QSA_INDEX_LEAF_HOST=1` 路径：
  `QsaStreamLayerRuntime` 用 `cudaHostAlloc(cudaHostAllocMapped)` 分配），或至少对 leaf 做切换；
  返回 ≥3 时切回 device。也可同时把 coarse 切 host（`NINFER_QSA_INDEX_COARSE_HOST`）。
- 实现位置：`QsaStreamRuntime::resize_capacity` 扩展为同时处理 index placement（或用新方法
  `resize_index_placement(bool leaf_host, bool coarse_host)`），在现有 idle 契约内执行：先确保
  graphs/captures 已释放（`resize_qsa_stream_capacity_checked` 已做），分配新 plane、复制现有
  index 数据（D2H/H2D/D2D，`cudaMemcpyDefault`），释放旧 plane，再 recapture。注意所有持有
  `stream_layer->index_keys` 指针的 Tensor/捕获（qsa_layer.cpp:995、1450-1456 的
  `stream_index`）都必须重建。
- 预期：state1/2 设备显存 −1320 MiB（leaf）或 −1650 MiB（leaf+coarse），改为主机 pinned
  +1320/1650 MiB；state8 恢复 device leaf（免 PCIe 读）。需要 GPU A/B：长上下文 prefill/decode
  的 indexer/refine 是否因 PCIe 读回退；可直接用现有 `NINFER_QSA_INDEX_LEAF_HOST=1` 在 state1
  启动上做对照实验，先看收益/代价再决定是否做动态切换。
- **R4a 仍是 32768 slots 的 state1 上设备 QSA ≈ slots 680 + coarse 330(+misc) ≈ 1.1 GiB，
  而非 0.2 GiB；只解决 index plane 的"16 行固定"大部分。**

**R4b 紧凑 active-row 分配（真正按 active rows；中高风险，需要 kernel 改动）**
- 设计：保持 KV/host-tier/slot state 的全局 block id = `row×blocks_per_row + block` 不变（否则
  host-tier backing/flush/checkpoint/slot state 全要改），**仅 index planes** 改成 compact 行
  寻址。行映射：
  `compact_row = (row / max_concurrency) × active_lanes + (row % max_concurrency)`，
  `row_base = compact_row × blocks_per_row`；active_lanes = 当前 active base slots（每个 pass 的
  有效 lane 数，1..max_concurrency）。full state 时 compact_row==row（当 active_lanes==
  max_concurrency），寻址退化为现状。仅对 `lane = row%max_concurrency < active_lanes` 的行有效，
  其它行在 state-profile 下不应被 kernel 访问（host 侧 active rows 契约）。
- 分配：`QsaStreamRuntime::resize_capacity` 增加 active_lanes 输入（或新方法
  `resize_index_rows(active_lanes)`），按 `active_rows×blocks_per_row` 重新分配 leaf/coarse
  planes（state1: 2 行=206.25 MiB，state2: 4 行=412.5，state4: 8 行=825，state8: 16 行=1650），
  并把 active 行数据从旧 plane 复制到新布局（leaf/coarse 是持久 index，不能只丢弃；旧→新地址
  映射不同，逐行/逐层 copy，或用 10 层 kernel/async memcpy）。同时更新
  `QsaStreamRuntime::CapacitySnapshot`、`checkpoint_row_index_to/from`（内部按 row→compact
  换算，checkpoint 文件格式仍是 logical row）、`visit_index_planes`（大小按 compact rows）。
- Kernel 改动点（所有用 global block 直接寻址 index plane 的地方）：
  - `src/ops/softmax_attention/qsa/prepare_kernel.cuh`（43-148：leaf/coarse 写；把
    `block = table_rows[b]*blocks_per_row + p/4` 改成 compact block，需新增 kernel args
    `stream_max_concurrency`/`stream_active_lanes` 或 `stream_row_base` 指针）；
  - `src/ops/softmax_attention/qsa/prepare_arguments.cuh`、`prepare_launch.cu`（传参）；
  - `indexer_*.cuh`/`indexer_launch.cu`（leaf/coarse 读：`indexer_score.cuh`、`indexer_refine.cuh`
    等按 block 取 key/scale；同一 remap）；
  - `qsa_tree16_ops.cu`（`stream_index_commit_kernel`/coarse fixup 用 block 寻址，863-1000、
    1679-1770）；
  - `qsa_layer.cpp`（把 active_lanes/max_concurrency 传入 prepare/indexer 缓存视图）；
  - 其余引用 index_keys/scales 的调试/快照路径按新大小处理。
- 同步：`state_profile_qsa_headroom` 的 preflight（`engine_core.h:3198-3267`）目前只计算
  slots/window 的 device delta；R4b 还需加 index plane 的净 delta + 过渡峰值（新 plane 先分配再释放
  旧 plane → 峰值约 +new bytes），并计入 device_ok；window growth 的 host 预算不变。
- 对 1→8 与 8→1 的对称性：两边 state-profile 目标（slots/window/index rows）都由当前 active
  state 决定，可彻底消除 index 固定的历史差。若 R4b 暂不做，至少完成 R4a 并在文档/日志中接受
  state1 仍有 1650−1320=330 或 1650 MiB device 的固定 index 成本。
- 测试：host 纯函数测 row→compact 映射（max_concurrency 8、passes 2、active 1/2/4/8；
  验证 `compact_row < active_rows` 且 full 时 identity）；`tests/ops/softmax_attention/qsa` 数值
  测试覆盖 prepare/indexer 在小 state 的寻址（可用现有 GPU 测试框架）；checkpoint row index
  round-trip；GPU A/B 验证长上下文 acceptance/hash 一致（index 读写必须 bit-exact）。

### P2-R5：补齐 C3/C5/C6/C7 的 recipe（或显式拒绝）

- **立即可做（不改变数值）**：在 `apply_controller_recipe_defaults` 对 q4native 262k 且 C∈
  {3,5,6,7} 时打印**显著警告**（含将回落到 EC=17000/无 recipe），console 页面限制/提示；
  `engine` 也可选 `NINFER_RECIPE_STRICT_CONCURRENCY=1` 下直接拒绝，避免静默退化。
- **完整修复（推荐）**：扩展 `controller_recipe_profile_for` 支持 1..8。以下为**建议初值**
  （按"足迹不超过已测的大 C 锚点"推导：C3 ≤ C4、C5-7 ≤ C8；需 GPU A/B 验证后再作为默认）：
  | C | Full EC/state | Near EC/state | Low EC/state | QSA slots 默认（vision / 非 vision） | Auto window |
  |---|---|---|---|---|---|
  | 3 | 16000 / 3 | 14000 / 1 | 14000 / 1 | 16384 / 16384（C4 16K knee；或保持 auto） | 32768 |
  | 5 | 15300 / 5 | 12800 / 5 | 14000 / 1 | 16384 / 8192 | 32768 |
  | 6 | 15300 / 6 | 12800 / 6 | 14000 / 1 | 16384 / 8192 | 32768 |
  | 7 | 15300 / 7 | 12800 / 7 | 14000 / 1 | 16384 / 8192 | 32768 |
  - 复制其它 profile 字段：Auto/Performance chunk4096+ALLOW_BIG、lane_quantum（c>=2→8）、
    keep_tail（C<=4→1；C5-8→0，发现 LOOP→1）、token_fast（c>=2→true）、ACTIVE=c、
    HOST_LEG_GRAPH_BATCH=c、EC/mode/auto-safe 规则按上表。
  - `controller_recipe_qsa_stream_slots_default` / `c8_qsa_stream_slots_default` 相应泛化：
    对 C3 给 16K；对 C5-7 按表给 vision 16K / 非 vision 8192（首版若求稳可先用现状 8192，
    再按 GPU A/B 决定是否升 16K）。注意 C8 full 仍是 vision 4096/非 vision 8192，保持现状。
  - `controller_recipe_name`/`name_for` 增加 `q4native-262k-c3/5/6/7`；`controller_recipe_c8_
    true8_pool_growth_capped` 保持 `concurrency>=8`（C5-7 走通用 credit 策略，由 R2 定义）。
  - 单测：把 `C=3 unsupported` 改为 1..8 supported；逐 C 断言 EC/state/chunk/ACTIVE/token_fast/
    QSA 默认与窗口；auto-safe tier 对 C5-7 的 EC/state；console `unified_q4native_console_scene`
    接受 1..8（`lmcache_console.py:997`）。
  - 风险：中高（未实测并发的内存/吞吐）；先以 host 单测 + GPU 逐 C 短/长/C 并发验证，默认启用前
    可临时用 env 回退或先只发非内存字段。若 lead 不想新测几何，**最低限度必须让 C3/5/6/7 显式
    报错/告警，而不是静默用 EC=17000 + 缺全部 recipe env 的 legacy 路径**。

### P2-R6：console 对齐

- `Launcher.start` 的 `max_concurrency` 校验从 1..64 改为 1..8（与 engine 一致，或明确告知 >8
  不支持）；`unified_q4native_console_scene` 与 `unified_recipe_draft_default` 的 C 集合扩为
  1..8（等 R5 落地后）。
- console 默认 prefill_chunk=1024 只对受支持/扩展后的 q4native 生效；对于 recipe 不适用的
  C（当前 3/5/6/7）family 提升到 4096 但 Stable 应为 2048，属于无 recipe 的偏差；R5 统一后消失。
- console 注入的 `NINFER_EXPERT_PROFILE`、`NINFER_PREFILL_HOST_STAGE=1`、DFlash2 k7 draft 默认
  目前也只在 unified 场景生效；R5 扩集合后同步覆盖。
- 文档：可在 `docs/maintainer/` 增加 C 标定表；当前无需改代码的部分仅记录。

---

## 4. 验证清单

### Host（不改 GPU，先做）
1. `tests/test_controller_recipe.cpp`：
   - 现有 C=3 unsupported 断言按 R5 更新（或保留 unsupported 并新增 R5 断言）；
   - 新增状态 profile restore 目标测试：构造 `ControllerRecipeStartup`（C8 near vision，
     state_image_slots=8，effective=1 vs 8）验证 canonical 目标 16384；Auto/Performance window。
2. `tests/models/qwen3_8_flash/test_qsa_stream_runtime_resize.cpp`（或新增 host 测试）：
   - row→compact 映射纯函数（max_concurrency=8，passes=2，active=1/2/4/8）；
   - `state_images_mib` 公式（active × slot_bytes × passes）。
3. `tests/core/test_controller_headroom.cpp`（或现有 expert_path_control 测试）：
   - 相同 active 不同 high_water 下 ceiling/credit 相同（S1/S2）；
   - `controller_recipe_c8_true8_pool_growth_capped` 传 effective=1 → false。
4. `tests/ops/softmax_attention/qsa`：prepare/indexer index-row remap 数值测试（R4b 时）。
5. `git diff --check`、`ninfer_qsa_eager_pin_test` 保持 PASS。

### GPU（lead 串行，11439）
1. **A/B 对称性**：fresh serve、`--max-concurrency 8 --max-context 262144 --vision --spec dflash2`、
   q4native 262k、Auto、控制 dwell/quiet=0：
   - Arm A：`NINFER_STATE_IMAGE_DEVICE_SLOTS=1` 启动，发 8 并发/足够请求让 state 1→8，记录
     `[tier-plan] fixed`（期望 4391）、`[state-slot-major] manual grow`（base 1→8，+1008 MiB）、
     `[state-profile] QSA restore construction` 目标（期望 **16384/32768** 而不是 4096）；
     state8 稳态 free 与 `[qsa-stream]`（slots 16384, index 1320, coarse 330）。
   - Arm B：默认 state=8 启动（fixed 5399），空闲等待 state 8→1（或注意 60s/步冷却，约 7 分钟后
     看 `shrink base=1`），记录 `[state-slot-major] state<->EC credit`、`[ctl] pool headroom`、
     `total free`、`/control/state.tiers.state_images_mib` 与 `runtime.state_image_active_base_slots`。
   - 对比稳态：同 state 下 state_images_mib/mapped、QSA slots/window/index、EC pool、free、
     WDDM 是否 enter；修复后应逐项相等（允许 startup fixed 日志不同，已标注）。
2. **pool/headroom 回归**：S1 vs S2 各跑长上下文 108K cached + 4–8 连续请求 + WDDM 压力场景，
   观察 free 最低值、WDDM enter、retained cache、tok/s；S1 期望 state1 free≈2.3–2.5 GiB 保持，
   S2 预期 state1 free 下降但不触发 WDDM。
3. **QSA index 释放（R4a）A/B**：state1 启动下 `NINFER_QSA_INDEX_LEAF_HOST=1`（+可选
   `COARSE_HOST=1`）vs 默认；测 `[qsa-stream]` device 变化、长上下文 prefill/decode tok/s、hash；
   确认是否可用于 small-band 动态切换。
4. **R4b/R5 上线前**：小 state prepare/indexer 数值 hash 逐 token 对比；C3/5/6/7 逐 C 短/长/并发
   prefill/decode、accept、free/WDDM、无 crash；不达标则保持 R5 仅告警/拒绝。

### 关键日志（用于定位 8→1 free 1.2 GiB）
`[state-slot-major] idle/active shrink base=... released=...`、
`[state-slot-major] state<->EC credit: state=... pool_ceiling=... baseline=... default_ceiling=...
high_water=...`、`[ctl] pool headroom up ... (free ..., band [...], trigger ..., ceiling ...)`、
`[ctl] pool headroom floor ... -> ... (state-profile QSA small-state)`、
`[state-profile] QSA ... slots ... window ... free_before/free_after`、
`[state-profile] QSA resize deferred: reason=...`、`[wddm-governor] enter/release`、
`[tier-plan] ... fixed=... state=...`（仅启动）。

---

## 5. 代码索引（本审计引用，HEAD `c8ca1d8ea`）

- `src/core/controller_recipe.h`：support 346-348；q4native profiles 401-433；auto-safe 435-484；
  env defaults 517-637；c8 pool cap 661-690；c8 qsa 16K default 692-716；startup 记录 803-878。
- `src/core/controller_mode.h`：policy 218-234；host-tier policy 245-279；active rows 357-384；
  state-profile target 392-427；band/env/headroom/floor 429-526；streamed default 599-628。
- `src/runtime/engine/model_instance.cpp`：recipe apply/eligibility 3224-3430；auto-safe 3296-3378；
  loop discovery 3493-3566；normalize/EC 17000 3629-3640；QSA profile defaults 6465-6656；
  c8 QSA slots 6569-6602；chunk promote 6934-6945；tier-plan QSA 7854-7909；
  fixed facts 8368-8421；tier-plan log 8711-8750。
- `src/runtime/engine/engine_core.h`：WDDM/QSA resize 2712-3028；state-profile 3030-3630；
  construction recording 8042-8050/8704-8716；pool attach/cap 8610-8678；state-EC refresh 4308-4339；
  shrink 4345-4599；state grow/reclaim 5180-5556；EC cap helper 672-690（recipe）。
- `src/models/common/text_arch/execution/expert_path_control.h`：constants 203-208；shrink targets
  363-399；credit/ceiling 470-526；headroom policy 601-653；plan 668-689；state-profile hold/floor
  1764-1851。
- `src/models/common/text_arch/program/program_impl.cpp`：state VMM arena 464-507；
  resize_state_image_slots 1871-1930；base slots accessor 1936-1966；preserves graphs 2122-2132。
- `src/models/common/text_arch/program/planning/startup.cpp`：loop_kv_rows 240-249；
  decoder_spec 259-270；state VMM bytes 343-370；device_reservation 1535-1540。
- `src/models/common/text_arch/state/decoder_state.cpp`：streamed QSA runtime 创建 251-255。
- `src/models/common/text_arch/state/qsa_stream_runtime.cpp`：ctor table_rows/n_blocks 305-339；
  index/coarse alloc 163-291；capacity log 704-737；resize 983-1124；index visitor 1247-1310；
  checkpoint row index 1434-1523。
- `src/models/common/text_arch/state/state_image_slot_layout.h`：VMM plan 549-578；
  arena grow/shrink 689-749。
- `src/ops/softmax_attention/qsa/qsa_tier_policy.h`：stream residency 171-239。
- `src/ops/softmax_attention/qsa/prepare_kernel.cuh`：stream index write 42-151；
  `prepare_arguments.cuh` 71-86；`prepare_launch.cu` 165-178；`indexer_arguments.cuh` 23-25；
  `indexer_refine.cuh` 68,137；`indexer_score.cuh` 55-76,175；`qsa_tree16_ops.cu` 863-1000,1679-1770。
- `src/runtime/engine/model_instance.cpp` tier-plan QSA table_rows 7865-7867；
  `src/serve/control.cpp` tiers telemetry 621-639。
- `tools/console/lmcache_console.py`：unified scene 983-1000；expert profile default 1009-1033；
  prefill stage default 1036-1055；recipe compat 1202-1214；STARTUP_ENV_SPECS 1283-1297；
  start() concurrency 1512-1531；launch env defaults 1660-1734。
- 观测数据来源：round17-wddm-longrun-stability §1（fixed=5399、QSA streamed 2071.9、mapped 1152、
  state shrink 8→7→6）；round18-summary §1/§4（state1 fixed=4391、free 2.3–2.5 GiB、1→8 restore
  4096/32768）；round18-nospec-130-analysis（C1 QSA slots drift、index 165/1320）。
