# Round 12 / task-84：1-state 配置为何未切换 + staging-guard 放宽评估与 A/B

日期：2027-01-01。基线：v1.4.4（`a446db6f3`，round 11）。未跑 GPU、未 commit、未部署；本任务只
加 env 开关 + 纯函数测试，默认值保持现行（待 lead GPU 数据决定）。写范围：`engine_core.h`、
`prefill_staging_policy.h`、`tests/runtime`、本文档；未改 `controller_mode.h` / `qsa_layer.cpp` /
`ffn` / `decode` / `graphs` / `draft` / `pack_drafter`。

---

## 1. 结论（先回答用户质问）

**只有一个 state 时没切到 1-state 配置，直接原因不是 state-profile 逻辑缺失，而是
round 10/11 的 staging-keep 守卫在 free≈1373–1600 时必然 defer：**

- state-profile 目标计算是正确的：`state_image_active_base_slots <= 2` → small band
  (`controller_mode.h::qsa_state_profile_band` L470–474) → `qsa_state_profile_target_for`
  (L495–512) → `qsa_state_profile_target` (L409–433)：
  `band_slots=2`, `effective_rows=2*1=2`, `effective_blocks=min(1048576, 2*65536)=131072`,
  `window_cap=qsa_host_tier_window_cap(auto,131072)=131072`, `window=131072`,
  `slots=min(131072,32768)=32768` → 目标 **slots 32768 / window 131072**（C1/C2-equivalent）。
- 但 `apply_state_profile_qsa_resize()`（engine_core.h L3462 起）先跑
  `state_profile_qsa_headroom()`（L3207 起）：当前 16384→32768，
  `unit=block_bytes(2176)*layers(10)=21760 B`，
  `delta=16384*21760=356,515,840 B=340 MiB`，
  `old_layer=16384*21760/10=35,651,584 B=34 MiB`，
  `keep=reserve(978)+granted_arena+margin(320)` = **1530 MiB（arena 232）** 或
  **1514 MiB（arena 216）**（round11 live/`runs_round11_growth/defer_arm/serve.log`
  L242 `arena on: 216 MiB`，L270/L302 `staging_keep_mib=1514`），
  device reserve = `max(wddm_low 850 + device_margin 100 = 950, keep)` = keep，
  `need_device = 340+34+1530/1514 = 1904/1888 MiB`（`1996488704` / `1979711488` B）。
  live 空闲 free≈1373–1600 MiB（lead v1.4.4 lanes 4 时 1483–1564；round11 live 1373–1537；
  round11 defer_arm 1330→1558）**始终 < 1888/1904** → `device_ok=false` →
  gate 返回 `DeviceHeadroom` → `[state-profile] QSA preflight refused: free=... need_device=...
  staging_keep_mib=1530/1514 ...`，并进入 5→10→20→40→60 s 退避重试（task-83），
  几何保持 `qsa_stream_slots=16384 / window_blocks=32768` → 1-state target 永远不应用。
- 用户观察到的 lanes 8→7→…→4 只是缩容尚未走到 small band：state-slot-major idle shrink
  需要 `idle >= kStateEcIdleShrinkDelayMs=20000 ms` 且距上次变化
  `>= kStateEcChangeCooldownMs=60000 ms`（expert_path_control.h L205–207、L371–394），
  即约每 60 s 减 1 个 state slot；8→1 约需 6–7 分钟空闲。到 lanes≤2 才进入 small band，
  而即使到了 lanes≤2，staging-keep 守卫也会把它 defer（见下）。

**守卫现在可能过度保护**：round 10/11 之后（task-77），staging arena 已从 200→232 MiB
（+32 slack；defer_arm 配置为 216 MiB），`prefill_host_stage_ensure()` 只在
`arena.device==nullptr || arena.capacity<need` 时才做 `cudaMemGetInfo`/cudaMalloc；live 的
每层 worst need=208 MiB ≤ arena 216/232，**已授予的 arena 不再重建、不再查 free**；
且 denied 已可重试（3s）、旧 arena 保留、cudaMalloc 失败不再永久 sticky。现场
`prefill host staging budget denied` 计数为 0（round11 defer_arm/growth_arm 与 v1.4.4 live
均 0）。因此当初为防“free 被 growth 拉到 1219 后触发 staging 被拒 + 永久 sticky”而设的
1530/1514 MiB 守卫，在 arena 已覆盖 need 时可以放宽；放宽后 device reserve 退回
`wddm_low+100=950`，need=340+34+950=**1324 MiB**，live free 1373–1600 ≥ 1324 → growth 可
应用（free_after 约 1060–1500，见 §3/§4 的实测与估算；user/lead 估算 ~1200），geometry 变为
32768/131072，1-state 配置生效。

**已存在的正向证据**（v1.4.4 round11 GPU）：
- `growth_arm`（`STATE_IMAGE_DEVICE_SLOTS=2` + `QSA_STREAM_SLOTS=16384`，EC 默认12800，
  `.temp/perf/runs_round11_growth/growth_arm/serve.log`）：start free=2211.2；
  L241 `arena on: 232 MiB`；L271 `QSA small-state growth (C1/C2-equivalent) state_lanes=1 ...
  slots 16384 -> 32768, window 32768 -> 131072 (free_before=2125.6 free_after=2015.0)`；
  L300 req#1 59,538 prompt `prefill 3.84k tok/s | decode 121.7 tok/s | accepted 5/6`，
  denied=0。→ 1-state geometry 本身可用，prefill 仍快。
- `defer_arm`（`STATE_IMAGE_DEVICE_SLOTS=2` + `QSA_STREAM_SLOTS=16384` + `EC=13700`）：
  start free=1330.3、pool=13623、L242 `arena on: 216 MiB`；L270 free=1555.6
  `need_device=1979711488 (1888 MiB) staging_keep_mib=1514 ... backoff=5000 ms refusals=1`，
  L302 free=1470.6 `backoff=10000 ms refusals=2`，几何保持 16384/32768；req#1 prefill 4.03k
  decode 124.4；denied=0。→ live 形状必然 defer。
- lead v1.4.4 live：lanes 4、geometry 16384/32768、short greedy 128 decode 152.4/153.9 tok/s
  （>130）；free 1483–1564，pool 12782→13199。用户“解码应约 130 tok/s”在当前 live 已超过，
  1-state geometry 对 decode 的净效果需 GPU A/B 判定（见 §4/§6）。

---

## 2. 触发链与代码位置（v1.4.4）

1. **state 缩容**：`state<->EC dynamic`（expert_path_control.h L199–244）允许 C≥2 elastic
   store 逐 slot 缩容；`kStateEcIdleShrinkDelayMs=20000`、`kStateEcChangeCooldownMs=60000`
   （L205–207），shrink 判定 L371–394。每步释放 144 MiB，credit 提高 EC pool ceiling
   （v1.4.4 live：`state<->EC credit ... pool_ceiling=15999.5`；pool headroom 12782→13199→
   13632 等）。**state lane 缩容本身不改 QSA geometry**；geometry 只由 state-profile QSA
   resize 改。
2. **small band 目标**：`request_state_profile_qsa_resize()`（engine_core.h L3335 起）每 idle
   pass 调用；`lanes=state_image_active_base_slots()`；`state_profile_qsa_targets`
   （L3125 附近→`qsa_state_profile_target_for`）得到 target 32768/131072（计算见 §1）。
   `qsa_state_profile_mode_enabled`：Auto/Performance 默认开；`NINFER_STATE_PROFILE_QSA=0`
   可关；Stable 默认关。
3. **settle/门控**：`state_profile_qsa_settling()` 要求 band 已持续
   `NINFER_STATE_PROFILE_QSA_SMALL_DWELL_MS`（默认 30000）且距 state 变更/启动
   `NINFER_STATE_PROFILE_QSA_STATE_QUIET_MS`（默认 60000）；随后 gate 检查
   wddm/capturing/cooldown/retry/idle，然后 park pending → `apply_state_profile_qsa_resize()`。
4. **headroom preflight**：`state_profile_qsa_headroom()`：
   `device reserve = max(wddm_low(850)+DEVICE_MARGIN(100), state_profile_qsa_prefill_keep_mib())`；
   `need_device = delta_slots*unit + old_layer + keep`（`qsa_growth_need_device_bytes`）；
   `device_ok = free >= need_device`。window growth 另需 host delta + 1 GiB（现场
   `need_host=3212836864 B = (131072−32768)*21760+1 GiB`）。
5. **defer/backoff**：`device_ok=false` 或 `host_ok=false` → `QsaStateProfileDefer::DeviceHeadroom`
   /`HostHeadroom` → `state_profile_qsa_log_defer` + `QSA preflight refused ...`（v1.4.4 追加
   `backoff=... ms refusals=N`），`state_profile_qsa_headroom_refusals_` 递增并按
   `qsa_state_profile_retry_delay_ms` 退避（5→10→20→40→60 s 上限，task-83）；计数在成功/
   at_target/禁用/restore/SSD/异常/WDDM resume 清零。defer 期间 `hold` 只约束 EC headroom
   120 s（`NINFER_STATE_PROFILE_QSA_HEADROOM_HOLD_MS`），到期后 EC 可按 normal band[1200..1300]
   增长（round11 live 13341→13632）；floor 只在 at_target 后生效（task-96/76，round11 已
   论证符合预期）。growth 因 free 永远 < need 而持续 defer（EC 不会缩容资助 growth）。

---

## 3. 方案评估（a/b/c）与推荐

### a) 取消/放宽 staging-keep 守卫（`NINFER_STATE_PROFILE_QSA_STAGING_GUARD=0`，off）

- 行为：staging 开启但 guard=off → keep=0 → device reserve=max(950,0)=950；16384→32768
  `need_device=1324 MiB`（`1388314624 B`）；live free 1373–1600 ≥1324 → **growth 应用**
  （32768/131072）。4096→32768 需 `delta 595+old 8.5+950=1553.5 MiB`。
- 优点：实现最简单；任何 idle free≥1324（高于 WDDM low 850 约 474 MiB）就切到 1-state
  geometry；在 round10/11 arena 已授予且覆盖 need208 时不会造成 staging 重建/denied。
- 风险：即使 arena 尚未授予/太小（例如 slack=0 的 200 MiB < 208，或启动 tight 未 grant），
  也会放行 growth，把 free 降 ~340 MiB；虽 task-77 的 retry/keep-old 不会永久 sticky，但宽层
  可能短时 alias、WDDM pressure 风险增加。适合作为 A/B 的“最大放宽”对照。
- 默认不建议直接选 a；如果 GPU 显示 b 与 a 在 live 无差别且想最少分支，可选 a。

### b) 按 arena 是否已授予且覆盖 need 拆 guard（`=granted`/`arena`/`b`/`2`；**推荐候选**）

- 行为：新增 `NINFER_STATE_PROFILE_QSA_STAGING_GUARD=granted|arena|b|2`；由
  `state_profile_staging_arena_covers(observed_arena, cover_mib, sticky_refused)` 判定：
  - `cover_mib` 默认 **208 MiB**（live worst-case per-layer need；env
    `NINFER_STATE_PROFILE_QSA_STAGING_ARENA_COVER_MIB` 可覆盖；0 = 任意已授予 arena），
  - sticky `refused`（cudaMalloc/表失败）永不算 covered，
  - `state_profile_staging_keep_applies(ArenaCovered, covers)`：covered → 不应用 staging keep
    （keep=0，reserve=950，need=1324）；未覆盖 → 仍按 Full（keep=978+arena+320，need 1904/1888）。
- live：arena 232（或 round11 的 216）≥208 → covered → keep=0 → need 1324 < free 1373–1600 →
  **1-state growth 应用**，free_after≈1060–1300（实际可用增长日志看；growth_arm 实测
  free_before 2125.6→free_after 2015.0，Δ110.6，因为 resize 同时释放 retained context/cache；
  live 低 free 时预期约 −110~−340）。staging arena 已在 warmup 授予，ensure 不再查 free；
  denied 预期 0。
- 安全：arena 未授予/太小（如 slack=0 → 200<208）或 sticky refused 时仍保护（need 1904/1888，
  defer），不会在 staging 不能覆盖 need 时把 free 吃穿。**这正是 lead 提出的“仅在未授予/
  需要重建时保护”**。
- 推荐：**GPU A/B 验证后把默认值设为 b（ArenaCovered）**；实现已留
  `kDefaultStateProfileStagingGuard` 常量，lead 数据确认后一行切换即可（当前默认仍 Full，
  不改行为）。

### c) 1-state 配置还有其他部分吗？（审计结论）

- 真正 C1/C2 启动（`--max-concurrency 1/2`）的 recipe（`controller_recipe_profile_for` +
  auto-safe near，controller_recipe.h L401–476）：
  - `expert_cache_mb=14900`（C1/C2 near 上限；C4=14000，C8=12800）；
  - `state_image_slots=1`；
  - `prefill_chunk=4096`、`allow_big_prefill_chunk=true`；
  - `lane_quantum=1`（C1）/8（C2）；`token_fast=concurrency>=2`（C2 true，C1 false）；
  - `keep_tail_capture=true`（concurrency<=4）；
  - `qsa_stream_slots` 不发射（0）→ engine/QsaStreamRuntime 默认：C1/C2 context 262k 时
    `n_slots=min(n_blocks,32768)=32768`；构造 window=auto cap 32768（large geometry），随后
    state-profile small band target 把 window 增到 **131072**（此时 slots 已 32768，window-only
    growth：`delta_slots=0`，need_device=0，仅 host preflight）。
- 运行时 state-profile（task-87）**只切换 QSA stream slots/window**（C1/C2-equivalent
  effective-row table）；engine_core.h L3038–3048 注释明确 “no state lane moves, no EC trade”。
  live C8 引擎即使 active state=1：EC pool 仍是 C8 的 12782→13199–13632（非 C1/C2 的 ~14882），
  keep_tail 仍是 C8 recipe 0（非 C1/C2 的 1），lane quantum 仍 8，token_fast 等也是 C8 启动
  值；这些是 startup-scope/max_concurrency/recipe 选择，不能由 state-profile 在运行时改。
  若用户要完整 C1/C2 recipe，需要重启并 `--max-concurrency 1/2`（或另做运行时 EC/recipe
  切换功能，不在本任务范围）。
- 用户提到的“1-state 配置逻辑（state-profile QSA small-state target slots=32768 window=131072，
  C1/C2-equivalent）”正好就是上述 QSA geometry；其他 C1/C2 字段与本次“为什么没切”无关。
  decode 约 130 tok/s：live v1.4.4 lanes4 short greedy 128 已 152.4/153.9 tok/s，高于 130；
  growth_arm long prompt output8 decode 121.7（cold 长 prompt 的 decode 样本不同）；geometry
  对 short decode 的净影响需 lead 的 `perf_round12_state.py`（warmup/short_a 128/short_b 128/
  long_cold）实测，不能仅凭 state lanes 推断为固定 130。

**推荐**：默认候选 **b（ArenaCovered，cover 208 MiB）**；a 作为放宽对照/回退；c 仅说明差异，
不做运行时 EC/recipe 切换。最终默认值等 lead GPU A/B 数据确认后设
`kDefaultStateProfileStagingGuard = ArenaCovered`（或按数据选 Off）。

---

## 4. 已落地的 env 开关与实现（默认不变）

文件：`src/models/common/text_arch/execution/prefill_staging_policy.h`、
`src/runtime/engine/engine_core.h`、`tests/runtime/test_prefill_staging_policy.cpp`（未改
controller_mode.h / qsa_layer.cpp / 其他）。

1. `prefill_staging_policy.h` 新增（L157 起）：
   - `enum class StateProfileStagingGuard : uint8_t { Full=0, Off=1, ArenaCovered=2 }`；
   - `kDefaultStateProfileStagingGuard = StateProfileStagingGuard::Full`（**当前默认不变**；
     lead 数据后改这一行即可，所有 `auto`/未设 env 跟随）；
   - `parse_state_profile_staging_guard(const char*)`：
     - 未设/空/`auto` → 默认常量（现 Full）；
     - `1`/`on`/`full` → Full；
     - `0`/`off`/`false` → Off（方案 a）；
     - `granted`/`arena`/`b`/`2` → ArenaCovered（方案 b）；
     - 其他值 → 默认（保守 Full）。
   - `state_profile_staging_arena_covers(observed_mib, cover_mib, sticky_refused)`；
   - `state_profile_staging_keep_applies(mode, arena_covers)`；
   - `state_profile_staging_guard_name(mode)`（日志用）。
2. `engine_core.h::state_profile_qsa_prefill_keep_mib()`（L3065 起）：
   - staging off → 0（原行为）；
   - 读 `NINFER_STATE_PROFILE_QSA_STAGING_GUARD` 与
     `NINFER_STATE_PROFILE_QSA_STAGING_ARENA_COVER_MIB`（默认 208）；`observed =
     max(obs.arena_bytes, obs.peak_arena_bytes)>>20`；`sticky_refused = (obs.status=="refused")`；
     `covers = arena_covers(observed, cover, sticky_refused)`；
     `if (!keep_applies(mode, covers)) return 0;`；
   - 否则沿用 task-83：`keep = prefill_keep_mib(reserve, observed, budget, margin)`
     （978+arena+320；未观测时回退 384→1682）。
   - 因此 Off / ArenaCovered+covered 时 keep=0，headroom 的
     `device reserve = max(wddm_low+device_margin=950, 0)=950`；
     `need_device = qsa_growth_need_device_bytes(current, target, unit, layers, 950)`：
     16384→32768 = 340+34+950 = **1324 MiB（1388314624 B）**；
     4096→32768 = 595+8.5+950 = 1553.5 MiB。
   - Full / uncovered 维持原值（1530/1514，need 1904/1888）。
3. **一次性 guard 日志**（`state_profile_qsa_headroom()` L3249 附近，首次 slot growth preflight）：
   `[state-profile] QSA staging guard=%s arena=%llu MiB cover=%llu MiB covers=%d
   staging_keep_mib=%llu effective_keep_mib=%llu need_device=%llu`
   - Full/arena232：`guard=full arena=232 cover=208 covers=1 staging_keep_mib=1530
     effective_keep_mib=1530 need_device=1996488704`；
   - Full/arena216：`guard=full arena=216 ... staging_keep_mib=1514 effective_keep_mib=1514
     need_device=1979711488`（与 round11 defer_arm 一致）；
   - b/arena232 或 216：`guard=arena-covered arena=232 cover=208 covers=1 staging_keep_mib=0
     effective_keep_mib=950 need_device=1388314624`；
   - b/arena200：`guard=arena-covered arena=200 cover=208 covers=0 staging_keep_mib=1498
     effective_keep_mib=1498 need_device=1872 MiB(1962934272 B)`（预期仍 defer）；
   - off：`guard=off ... staging_keep_mib=0 effective_keep_mib=950 need_device=1388314624`。
4. floor 影响：`state_profile_qsa_headroom_floor_mib()` 仍为 `max(configured 1400, keep)`；
   当 guard off/covered 使 keep=0 时，at_target floor=**1400**（原 1530/1514；显式
   `NINFER_STATE_PROFILE_QSA_HEADROOM_FLOOR_MIB` 仍优先）。预期 growth 后
   `[ctl] pool headroom floor 0 -> 1400 MiB`（而 Full 是 1530/1514）。free_after ~1060–1300
   已低于 1400，因此 floor 不会触发进一步 EC 增长，只会阻止增长。
5. 默认行为：**未设任何新 env 时与 v1.4.4 完全相同（Full）**。`NINFER_STATE_PROFILE_QSA=0`
   仍可整体关闭 state-profile；`NINFER_PREFILL_HOST_STAGE=0` 仍使 keep=0（原行为）。
6. 纯函数测试（`test_prefill_staging_policy.cpp` 追加）：
   - 解析：未设/auto/空→默认常量；`1/on/full`→Full；`0/off`→Off；`granted/arena/b/2`→
     ArenaCovered；`bogus`→默认；
   - cover：232/216≥208 →true；200<208/0→false；cover 300 时232→false；cover 0 时200→true；
     sticky refused 时232→false；
   - keep_applies：Full 始终 true；Off 始终 false；ArenaCovered covered→false、uncovered→true；
   - 放宽后 need：`qsa_growth_need_device_bytes(16384,32768,21760,10,950) == 1388314624`
     （1324 MiB）且 < live 最低 free 1373 MiB。
7. 验证结果：
   - g++ `-std=c++20 -Wall -Wextra -Wpedantic -Werror -I src tests/runtime/test_prefill_staging_policy.cpp`
     → `prefill_staging_policy: ALL PASS`（exit 0）；
   - g++ `-fsyntax-only` `src/runtime/engine/engine.cpp` → exit 0；
   - MSVC build-win（vcvars64）：仅构建 `ninfer_prefill_staging_policy_test` 与
     `src/runtime/CMakeFiles/ninfer_engine.dir/engine/engine.cpp.obj`（未整体 ninja/serve 链接，
     draft.cpp WIP 无关）→ exit 0，测试 ALL PASS；
   - `build-win\apps\ninfer-serve.exe` 时间戳保持 10:48:44 未变；`git diff --check` clean；
     未 commit、未部署。

---

## 5. GPU A/B 臂（交 lead；可加到 `.temp/perf/perf_round12_state.py` 的 ARMS）

前置：lead 重链含本 env 的 `build-win\apps\ninfer-serve.exe`（或者 lead 的发布二进制）。沿用
`perf_round12_state.py` 的 clean_env（清外部 `NINFER_*`；内置 `NINFER_PREFILL_HOST_STAGE=1`、
`NINFER_GRAPH_TRACE=1`、`NINFER_EXPERT_PROFILE` 若存在）与 BASE_ARGS（d7、tree off、hybrid
off、vision、`--max-concurrency 8`、262144）。请求：warmup → short_a 128 → short_b 128 →
long_cold ~59,538 tokens/8（脚本已实现），记录 short decode、long prefill/decode/accept、
arena line、denied count、growth/preflight lines、runtime 字段。

### 5.1 现有 `perf_round12_state.py` 四臂（先跑，几何对照）

| arm | env | 预期 |
|---|---|---|
| `fresh_default` | `{}` | 启动 lanes8、16384/32768、arena 232；short decode 基线（lead v1.4.4 152–154 暖） |
| `s1_geom16k` | `STATE_IMAGE_DEVICE_SLOTS=1` + `QSA_STREAM_SLOTS=16384` + `QSA_HOST_TIER_WINDOW=32768` | state=1 固定 construction 几何；pure geometry 对照（无 growth） |
| `s1_geom32k` | `STATE_IMAGE_DEVICE_SLOTS=1` + `QSA_STREAM_SLOTS=32768` + `QSA_HOST_TIER_WINDOW=131072` | state=1 固定 1-state 目标几何；与 geom16k 比较 short decode/long prefill |
| `s1_auto` | `STATE_IMAGE_DEVICE_SLOTS=1`（自动 slots 默认=4096/32768，state=1 free 高） | small band 目标 4096→32768；full guard need 2133.5 MiB，free 可能 ~2400–2600 → 预期 growth 放行（需日志确认）；测自动切换路径 |
（`s1_geom32k` 与 `s1_geom16k` 的 short decode 差值即 geometry 对 decode 的净影响；`s1_auto`
验证 free 高时现有 full guard 也能切。）

### 5.2 新增 env 臂：live-like（state=1 + 16384/32768 + EC=13700，free≈1450–1550）

校准依据：growth_arm（state=2、slots=16384、EC=12800）start free=2211.24；state=1 多释放
144 MiB，EC 13700 比 12800 多 ~841–900 MiB（defer_arm pool13623 vs 12782）→ 预期 free≈
1455–1514 MiB（实测用 `/control/state`；若偏离按 ΔEC=free_measured−target 调整，目标 1400–1600，
需 ≥1324 才允许放宽后 growth）。这些臂直接回答“live 低 free 下 1-state 目标能否生效”。

| arm | extras | 预期（关键日志/观测） |
|---|---|---|
| `s1_live_full`（defer 基线） | `STATE_IMAGE_DEVICE_SLOTS=1`, `QSA_STREAM_SLOTS=16384`, `EXPERT_CACHE_MB=13700`（不设新 guard env，默认 Full） | `[state-profile] QSA staging guard=full arena=232/216 cover=208 covers=1 staging_keep_mib=1530/1514 effective_keep_mib=1530/1514 need_device=1996488704/1979711488`；arena on 232/216；排队等待后 `QSA preflight refused: free=~14xx need_device=... staging_keep_mib=1530/1514 ... backoff=5000 ms refusals=1`（随后 10/20/40/60s）；geometry 仍 `n_slots=16384/window32768`；req prefill ~4.0k（defer_arm 4.03k），denied 0 |
| `s1_live_guard_b`（推荐方案 b） | 同上 + `NINFER_STATE_PROFILE_QSA_STAGING_GUARD=granted` | guard 行 `guard=arena-covered arena=216/232 cover=208 covers=1 staging_keep_mib=0 effective_keep_mib=950 need_device=1388314624`；随后 `QSA small-state growth (C1/C2-equivalent) ... slots 16384 -> 32768, window 32768 -> 131072 (free_before=~14xx free_after=~11xx–13xx)`；`[qsa-stream] runtime resize: slots 16384 -> 32768, window 32768-32768 -> 131072-131072`；`[ctl] pool headroom floor 0 -> 1400 MiB`；无 preflight refused；几何 32768/131072；short_a/short_b decode 与 long prefill 与 full 对照（期望 prefill ≥3.2–4.0k；decode 变化由数据判断）；denied 0 |
| `s1_live_guard_a`（方案 a） | 同上 + `NINFER_STATE_PROFILE_QSA_STAGING_GUARD=0` | guard 行 `guard=off ... staging_keep_mib=0 effective_keep_mib=950 need_device=1388314624`；后续 growth/resize 同 b（live arena 已覆盖，a/b 预期一致）；prefill/decode 同 b；对照确认 a/b 在 live 无差异 |
| `s1_guard_b_arena200`（b 安全边界） | `s1_live_guard_b` + `NINFER_PREFILL_HOST_STAGE_SLACK_MIB=0` | 旧 200 MiB arena（或更小）< cover208 → guard 行 `guard=arena-covered arena=200 cover=208 covers=0 staging_keep_mib=1498 effective_keep_mib=1498 need_device=1962934272`（1872 MiB，或按实际 arena 计算）；free~14xx <1872 → `QSA preflight refused ... staging_keep_mib=1498`，geometry 保持 16384/32768；证明 b 在 arena 不覆盖时仍保护 |
| `s1_guard_b_cover300`（可选） | `s1_live_guard_b` + `NINFER_STATE_PROFILE_QSA_STAGING_ARENA_COVER_MIB=300` | 232/216<300 → `covers=0`，keep 1530/1514，need 1904/1888 → defer；验证 cover env 生效 |
| `s1_guard_a_arena200`（可选，区分 a/b） | `s1_live_guard_a` + `SLACK_MIB=0` | a 无视 arena：keep=0 need=1324 <free~14xx → growth 仍放行（32768/131072）；与 b 的 defer 形成对照 |

### 5.3 真实现场路径确认（C8 启动 → idle 缩到 lanes≤2，较长 ~6–7 min）

- Launch 默认 C8 console 参数（d7/tree off/hybrid off，EC 默认/自动），加
  `NINFER_STATE_PROFILE_QSA_STAGING_GUARD=granted`（或 `=0`），不要设 STATE_IMAGE_DEVICE_SLOTS
  （让 8→1 自然缩容），等待 idle ~6–7 min 至 `state_image_active_base_slots<=2`，观察：
  - 预期 guard 行出现在首次 small-band growth preflight：`guard=arena-covered arena=232/216
    cover=208 covers=1 staging_keep_mib=0 effective_keep_mib=950 need_device=1388314624`；
  - 若此时 free ≥1324（live v1.4.4 free 1373–1600；round11 live 1373–1537）→ growth：
    `slots 16384 -> 32768, window 32768 -> 131072 free_before≈13xx–16xx free_after≈10xx–13xx`；
    `runtime resize`；floor 0→1400；geometry 32768/131072；随后发 short greedy 128 与 cold
    60k prompt 记录 decode/prefill；
  - 对照：同一路径 `STAGING_GUARD=1`（或旧 v1.4.4 无 env）→ 同现场 `preflight refused
    free≈14xx need_device=1904/1888 keep=1530/1514 ... backoff`，geometry 保持 16384/32768
    （即 lead 当前 live 现象）。
  - 风险：若自然 idle 期间 EC pool 进一步增长/其他分配使 free <1324，growth 仍会 defer
    （这是 950 reserve 的底线）；此时可降低 EC（如 `EXPERT_CACHE_MB=13000` 或 13400）或看
    free 采样；GPU 测试应记录 `/control/state` 的 pool/free/state_base_slots。

### 5.4 验收判定

- 1-state 目标生效：geometry runtime/qsa-tier 显示 `slots=32768, window=131072`，
  日志有 `QSA small-state growth ... slots 16384 -> 32768`、`[qsa-stream] runtime resize`；
  `[stage] prefill host staging arena on: 232/216 MiB`；`budget denied` 0；
  prefill ≥3.2–4.0k；short greedy 128 decode 记录并与 `s1_geom16k`/`fresh_default` 对比；
  WDDM governor enter/recovery 计数与 free 最低点记录。
- 方案 b 安全性：arena200 臂仍 defer（无 denied）；默认 Full 臂仍 defer（行为未变）。
- 用户默认“最优速度”：若 b 臂 prefill/decode 均不低于 Full/default，即可把
  `kDefaultStateProfileStagingGuard` 改为 `ArenaCovered`（一行），或由 lead 指示改 `Off`。

---

## 6. 残余风险 / 待决

1. **默认仍是 Full**：本任务按 lead 要求不先改默认；用户要求“默认按最优速度”，需 lead 用
   GPU A/B 数据决定后把 `kDefaultStateProfileStagingGuard` 改为 `ArenaCovered`（推荐）或
   `Off`。`auto`/未设 env 会跟随该常量；`NINFER_STATE_PROFILE_QSA_STAGING_GUARD=1/full`
   可保留保守回退。
2. **cover 阈值 208 MiB 是经验值**：live arena 232（margin 24）/216（margin 8）覆盖 208；
   若其他模型/配置的每层 worst staging need 更大（或 static-seat 重排使 need >216/232），
   b 的 `observed>=208` 可能误判 covered；expert_stream 会有 retry/keep-old 保护，但宽层会
   短时 alias。可将 `NINFER_STATE_PROFILE_QSA_STAGING_ARENA_COVER_MIB` 调高，或后续给
   `PrefillStageObservation` 增加 last/peak worst-need 字段做精确判定（不在本次范围）。
3. **free_after / WDDM**：放宽后 free_after 约 1060–1500（取决于 resize 释放的 retained
   cache/graphs；growth_arm 实测 Δfree 110.6，live 低 free 可能 Δ~340）。prefill workspace
   ~270–320 MiB 可能把 free 推到 ~800–900，接近/低于 WDDM low 850；WDDM 采样若累计 3 次
   <low 会在 idle contract 上触发 shrink/recovery（不打断活跃 prefill）。GPU A/B 需记录
   prefill 速度、WDDM enter/recovery、denied count；若 WDDM 导致二次变慢，可考虑在 b 的
   covered 分支仍保留一个较小的最低 free 门槛（介于 950 与 1530），但当前证据先按 950/1324
   验证。
4. **decode“约 130 tok/s”**：live short greedy 128 已 152–154；growth_arm long cold output8
   decode 121.7；decode 受 prompt/output 长度、batch/lanes、draft accept、GPU 暖机影响。
   本任务不改 decode/recipe；只有 QSA geometry 变化。完整 C1/C2 recipe（EC14900、keep_tail=1、
   lane quantum=1、token_fast 等）是启动/并发选择，运行时 state-profile 不做 EC trade、不搬
   state lanes；若用户要真实 C1/C2 全配置需重启 `--max-concurrency 1/2`，或另立任务。
5. **state-profile growth 会释放 retained context/prefix cache、invalidating checkpoint epoch**
   （既有行为）；growth 后下一请求 cache 可能 miss，这是既有设计，不是本次引入；A/B 时
   long_cold 在 growth 后已预期 cache 0。
6. **s1_auto（STATE_IMAGE_DEVICE_SLOTS=1 仅）**：启动 QSA slots 默认=4096（vision C≥8 回退；
   c8_default 要求 effective state images≥8），free 高时 full guard 仍可放行（need 2133.5）；
   若实测 free 不够会 defer，需看 guard 行；此臂用于确认高 free 下自动切换路径，不替代
   live-like 低 free 臂。
7. 未 commit、未部署、未跑 GPU；serve exe 时间戳保持 10:48:44（未整体 ninja/重链，避免
   draft.cpp WIP 阻塞与其他 round12 改动干扰）。改动仅新增 env/纯函数/日志/测试与本文档。
