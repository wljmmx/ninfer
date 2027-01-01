# Round 10 / task-77：prefill host staging arena 拒绝粘滞修复 + 自适应 seat 日志限频

日期：2027-01-01。基线：`perf-regress-2027-01-01`（v1.4.2）。未跑 GPU、未 commit、未部署。
关联：`docs/maintainer/prefill-after-idle-round10.md`（task-76 定因：空闲后冷 prefill 2.3k
vs 3.68k 的直接原因是 staging arena 一次性 free-VRAM 准入被拒 + `arena.refused` 永久 sticky）。

本轮把最终修复落到代码：`expert_stream.cpp` 的 staging arena 准入/重试/扩容 + 纯函数单测，
并附带 `[adaptive-seat-policy]` idle 刷屏日志限频。

---

## 1. 改动摘要

### 1.1 新纯头文件 `src/models/common/text_arch/execution/prefill_staging_policy.h`（121 行）

无 CUDA、无 I/O，供 `expert_stream.cpp` 和 host 测试共用：

- 常量：`kDefaultRetryMs = 3000`、`kDefaultSlackMiB = 32`、`kArenaAlignBytes = 8 MiB`。
- `retry_ready(now_ms, next_retry_ms)`：`next_retry_ms == 0`（未布防）或 `now >= next` 才允许
  再次尝试；`next_retry_at(now, retry_ms)` 计算下一次重试时刻。
- `denied_log_due(now_ms, last_log_ms, interval_ms)`：首次拒绝必打日志，之后同状态最多每
  `interval_ms` 打一次（默认等于 retry_ms，3000 ms）。
- `slack_bytes(need, slack_mib, slack_pct)`：取 `max(slack_mib << 20, need * slack_pct / 100)`；
  默认固定 32 MiB（`NINFER_PREFILL_HOST_STAGE_SLACK_MIB=32`，
  `NINFER_PREFILL_HOST_STAGE_SLACK_PCT=0`，env 可调便于 A/B）。
- `arena_capacity(need, slack, budget_bytes)`：`align8MiB(need + slack)`；若结果超
  `budget_bytes`（非 0）则夹到 budget（按 8 MiB 向下取整，但不低于 need）；`need > budget`
  返回 0（调用方按 process-budget 超限做 sticky 拒绝）。budget=0 视为无上限。
- `budget_allows_replacement(used_bytes, current_capacity, new_capacity, budget_bytes)`：进程级
  跨线程预算检查，**先减去本线程当前 arena 的占用**（旧 buffer 在分配新 buffer 后才释放），
  只把其它线程的占用 + 新容量计入 budget；budget=0 放行。
- `free_allows(free_bytes, capacity, reserve_bytes)`：`free >= capacity + reserve`。

### 1.2 `src/models/common/text_arch/execution/expert_stream.cpp`

行号基于当前工作树（任务前与 perf 分支一致）：

- `PrefillHostStageArena`（L4794–4806）新增：
  - `std::uint64_t next_retry_ms = 0;`（0 = 现在可试；free 拒绝/cudaMalloc 失败后布防）
  - `std::uint64_t last_denied_log_ms = 0;`（拒绝日志限频）
- 新增 `prefill_stage_now_ms()`（L4859–4864，`std::chrono::steady_clock` 毫秒）。
- `prefill_host_stage_ensure`（L4866 起）重写准入/扩容流程：
  1. `if (arena.refused) return false;` 保留（仅 process budget 超限/表分配失败才 sticky）。
  2. 需要重建/扩容时先 `retry_ready(now_ms, arena.next_retry_ms)`；冷却中直接返回 false
     （**不调用 cudaMemGetInfo/cudaMalloc，不刷日志**）。若本层 `need <= arena.capacity`，
     不会进入该分支，旧 arena 继续服务这些层。
  3. 读 env：budget（默认 384）、reserve（默认 978，**未改**）、
     `NINFER_PREFILL_HOST_STAGE_RETRY_MS`（默认 3000）、
     `NINFER_PREFILL_HOST_STAGE_SLACK_MIB`（默认 32）、
     `NINFER_PREFILL_HOST_STAGE_SLACK_PCT`（默认 0）。
  4. exact 路径容量 = `arena_capacity(need, slack_bytes(...), budget_bytes)`；非 exact 仍用
     原 `max(need+need/4, 64 MiB)` 后对齐（不再叠 slack）。
     **启动 200 MiB need → 232 MiB capacity**；后续 static-seat 重排的 208 MiB ≤ 232 MiB，
     不再触发重建/free 检查。budget 仍默认 384 MiB 不变。
  5. `capacity == 0`（need 超 budget）或 `budget_allows_replacement` 失败 → sticky
     `arena.refused=true` + `budget denied` 日志（原因写明 used（不含自身）/need MiB）。
  6. `cudaMemGetInfo` + `free_allows(free, capacity, reserve)`：
     - 失败：**不动旧 arena**（不 sync、不 cudaFree）；`next_retry_ms = now + retry_ms`；
       日志限频（`denied_log_due`），文案为
       `[stage] prefill host staging budget denied: free VRAM X MiB below arena Y MiB + reserve Z MiB (retry in R ms) - staying on host alias`；
       `budget_denied` 计数按实际尝试递增（受 retry 冷却限制）；返回 false（本层 alias）。
     - `cudaMemGetInfo` 失败（非 cudaSuccess）：沿用旧 permissive 路径继续尝试 cudaMalloc。
  7. cudaMalloc **在旧 buffer 仍存活时**分配新 buffer；失败：保留旧 arena、布防 retry、
     限频 `refused` 日志（`cudaMalloc ... failed (retry in R ms)`），返回 false（**不再 sticky**）。
  8. cudaMalloc 成功：先 `cudaStreamSynchronize(stream)` 再 `cudaFree(旧 arena)`（防止上一层
     GEMM/copy 还在读旧区域），再 `fetch_sub(old capacity)`、`fetch_add(new capacity)`、
     更新 `arena.device/capacity`、清 `next_retry_ms/last_denied_log_ms`、更新 observation
     `arena_bytes/peak_arena_bytes`，打印 `[stage] prefill host staging arena on: <capacity> MiB`
     （默认启动现在是 232 MiB）。
  9. offset tables 分配逻辑不变（失败仍 sticky `refused`）。
- 未改：`reserve 978` 默认、`budget 384` 默认、WDDM low/high、free band [1200,1300]、19000
  host arena/full pin、staging 的 routed/worst 计算、staging 拷贝/GEMM 路径。

### 1.3 `src/runtime/engine/model_instance.cpp`（附带小修，仅日志）

`apply_adaptive_hot_set_state_machine` 的 `[adaptive-seat-policy] mode=%s choice=%s ...`
打印块（当前工作树 L4696–L4800 左右；含 task-74 改动的基础上仅动该日志块）：

- 新增函数内 `thread_local AdaptiveSeatPolicyLogState`，记录上次打印的：
  `mode/choice/applied/reason/static_installed/static_available/static_feasible/
  dynamic_supported/delta_known/benefit_known/slot_bytes/complement_experts/delta_seats`。
- 仅当**首次**或上述状态（决策/reason/seat 几何）发生变化时打印；相同 idle 决策只打印一次。
  原字段、格式、首行完全保留，便于 grep。
- 可选周期刷新：`NINFER_ADAPTIVE_SEAT_POLICY_LOG_PERIOD_MS`（默认 0 = 只首次/变化；例如
  60000 则同状态每 60s 补一行）。`deferred=pre_prompt samples=0` 那条未在该块内，未改。
- 策略行为、`policy_active/policy_choice_dynamic/policy_effective_dynamic`、应用逻辑
  （disable/enable static seats 等）**未改变**。task-74 的 hybrid Finish 改动原样保留。

### 1.4 `src/runtime/engine/engine_core.h`

task-76 已有改动保留不变（+54/−5）：`state_profile_qsa_prefill_keep_mib()` 默认
978+384+320=1682 MiB；`state_profile_qsa_headroom()` device reserve 取
`max(wddm_low+100, 1682)`；`state_profile_qsa_headroom_floor_mib()` 在 staging 启用且操作员
未显式设置时取 max(1400,1682)。本轮未再改 engine_core.h。

### 1.5 测试

- 新增 `tests/runtime/test_prefill_staging_policy.cpp`（110 行）：覆盖
  - retry/backoff（默认 3000 ms、边界 3999/4000）、denied 日志限频；
  - capacity/slack：200 need +32 → 232 MiB；208 need +32 → 240；slack 0 → 200（A/B）；
    200+1 字节 → 208（8 MiB 对齐）；370+32 → clamp 384；390 need → 0（sticky）；
    12% slack → 224 MiB（24 MiB）；固定 32 MiB 优先于 12%；
  - budget replacement：232→272 within 384；232→400 拒；首个 232 通过；其它线程 68+272 通过；
    168+200 通过；168+232 拒；budget 0 放行；
  - free admission（reserve 978）：live 771 < 232+978 拒；armC 1004 < 1210 拒；
    1210 边界通过；armA 1877 通过；legacy 1178/1177 边界。
- `tests/cmake/RuntimeTests.cmake` 追加 `ninfer_prefill_staging_policy_test`（纯 header，无库依赖）。

---

## 2. 构建与测试结果（host；未跑 GPU）

- 独立 g++：
  - `g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror -I src tests/runtime/test_prefill_staging_policy.cpp` → exit 0，运行 `prefill_staging_policy: ALL PASS`。
  - `g++ -std=c++20 -Wall -Wextra -fsyntax-only ... src/models/common/text_arch/execution/expert_stream.cpp` → exit 0。
  - `g++ -std=c++20 -Wall -Wextra -fsyntax-only ... src/runtime/engine/model_instance.cpp` → exit 0。
- build-win（MSVC 14.52，`call H:\vs_ide\VC\Auxiliary\Build\vcvars64.bat && ninja -C build-win <target>`）：
  - 重新配置（`NInfer target: rtx4090 (sm_89)`）成功；`ninfer_prefill_staging_policy_test`：
    `[1/5] Scanning ... [4/5] Linking tests\ninfer_prefill_staging_policy_test.exe`，exit 0；
    运行 `prefill_staging_policy: ALL PASS`（exit 0）。
  - `ninfer_dflash2_finish_graph_hybrid_test` + `ninfer_qsa_resize_refusal_test` 构建（33 步）：
    重新编译 `src\models\CMakeFiles\ninfer_model_runtime.dir\common\text_arch\execution\expert_stream.cpp.obj`
    与 `ninfer_engine`（含 `model_instance.cpp.obj`，其 engine_core.h/engine.cpp 重编译）；
    `ninfer_model_runtime.lib`、`ninfer_engine.lib`、两个测试 exe 链接成功，exit 0；无
    error C/LNK/fatal error，无针对我们文件的 warning。
  - **`build-win\apps\ninfer-serve.exe` 时间戳保持 01/01/2027 09:43:45 未变**（未重链 serve）。
- 既有/新增 host 测试运行（build-win\tests）：
  | 测试 | 结果 |
  |---|---|
  | `ninfer_prefill_staging_policy_test.exe` | `prefill_staging_policy: ALL PASS` (exit 0) |
  | `ninfer_qsa_resize_refusal_test.exe` | `qsa_resize_refusal: ALL PASS` (exit 0) |
  | `ninfer_dflash2_finish_graph_hybrid_test.exe` | `dflash2 finish graph hybrid: ok` (exit 0) |
  | `ninfer_prefill_merge_throughput_test.exe` | `prefill merge throughput: measured gate OK` (exit 0) |
  | `ninfer_prefill_host_tier_serial_test.exe` | `prefill host-tier serial: C8 policy and scheduler simulation OK` (exit 0) |
  | `ninfer_cache_prefix_publish_test.exe` | `cache_prefix_publish: ALL PASS` (exit 0) |
  | `ninfer_tree16_captured_chain_test.exe` | `tree16_captured_chain: ALL PASS` (exit 0) |
- `git diff --check`：clean。未 commit、未部署。

---

## 3. 机制回顾与本修复如何闭环（对应 task-76 证据）

现场链（v1.4.2 旧二进制，console.log L139677）：启动 warmup 分配 arena 200 MiB（L246）；
空闲后 state 8→1、state<->EC credit 让专家池 12782→13588（+806 MiB）、小状态 QSA growth
slots 16384→32768（+340 MiB，free 1559.3→1219.3）、WDDM 4 轮 pressure/recovery（L139623–139670）
并把 static seats 从 13680 重排到 14040；staging 每层 worst_bytes 200→208 MiB > 旧 arena 200 →
req#6 某层 ensure 先 `cudaFree(旧200)`，再 `cudaMemGetInfo` 得 free 771 < 208+978=1186 →
`arena.refused=true` 永久 sticky → req#6/7/9/10 全 alias，2.28–2.35k（启动 3.68k）。

新逻辑对同一场景：

1. 启动 need 200 MiB + slack 32 → capacity **232 MiB**（进程预算 384 内），`arena on: 232 MiB`。
2. 空闲后 static-seat 重排 need 208 ≤ 232 → `arena.capacity < need` 不成立，**根本不进入
   free 检查**，不重建、不释放旧 arena；即使随后 free 降到 771，staging 仍按旧/现有 232 MiB
   arena 工作 → 冷 prefill 保持快路径（预期 ≥3.2–3.7k）。
3. 极端情况下若某层 need > 232（更激进 seat 重排）：
   - free 不足时只让该层退回 alias（旧 232 arena 保留给其它层），`next_retry_ms=now+3000`，
     3s 后才再试；拒绝日志最多每 3s 一条，不再每层/每请求刷屏；
   - 下次 free 足够时，先 `cudaMalloc` 新 buffer 成功、再 sync+free 旧 buffer，旧 arena 不丢；
   - 即使 `cudaMalloc` 失败也保留旧 arena 并重试；只有 process budget 超限/表分配失败 sticky。
4. 配合 task-76 的 `engine_core.h` 守卫（small-state growth 需 free_before ≥ delta+old+1682；
   floor 1682），默认 Auto 场景下空闲 free 不会再被 growth 吃到 <~1500；slack 与守卫互为补充：
   守卫防"没 grant"，slack+retry 防"grant 后 need 长一点就永久失去"。

arm 数据（lead）：G1 default（16384/32768，lanes8）arena on 200 → 3.22k；G3（16384/131072）
arena on → 3.23k（window 非主因）；G2（32768/32768）free 1032 → denied → 2.16k；armC（32768/
131072）free 1004 → denied → 2.15k；armA（state2→4096，arena on）2.61k，resize 32768/131072
后 3.56k；armB（profile off，4096）2.51k。即慢 = 空闲占用增长 + 一次性/粘滞 denied。本修复
针对"一次性/粘滞 denied"：让 default/console 场景在启动时拿到带 slack 的 arena，并在后续
瞬时 denied 时可恢复而不是永久降级。

---

## 4. GPU 验证步骤（交 lead；我未跑 GPU）

前置：等当前 hybrid capture/接受率 A/B 结束、按 lead 允许重新链接 `ninfer-serve`
（`ninja -C build-win ninfer-serve` 或 lead 的常规构建）；运行前确认新 exe 时间戳更新。每个
臂用干净 env/相同参数（q4native 35B-A3B，262K/C8，rk4v4，dflash2 d12，controller auto）。

### 4.1 主验证（默认启动 + 空闲状态转换后首个冷长 prompt）

1. 新 exe 默认启动（同 console 参数），记录启动日志：应出现
   `[stage] prefill host staging arena on: 232 MiB`（旧为 200 MiB；若显式设
   `NINFER_PREFILL_HOST_STAGE_SLACK_MIB=0` 则为 200 MiB，用于 A/B）。
2. 触发/等待状态转换（可复用 armA 的 `NINFER_STATE_IMAGE_DEVICE_SLOTS=2` + 60s idle 让
   state-profile growth 发生，或真实 console 8h 空闲/WDDM 周期）。
3. 发一个 cold 长 prompt（64.5k–75.6k tokens，cache 0，prompt 与旧现场可比）。预期：
   - serve.log 中**不再出现** `[stage] prefill host staging budget denied`；
   - 持续出现 `[stage] prefill host staged: ... MiB/layer`；
   - `req# done` 的 prefill ≥ **3.2–3.7k tok/s**（default 启动附近 ~3.2k，state-profile grown
     附近 ~3.56k），TTFT 不再 29–38s（回到 ~14–21s）；
   - 后续冷请求（req#7/9/10 等价）同样保持快路径。
4. `/control/state` 的 prefill stage observation（serve/control.cpp 使用
   `prefill_stage_observation()`）：`status=active`、`arena_bytes=232 MiB`（或 224/240 视
   slack env）、`refused=0`、`budget_denied=0`（若中途偶发 denied，应随后被重试成功且
   `arena_bytes/peak` 更新；不再是永久 refused）。

### 4.2 对照/负面臂

| 臂 | 操作 | 预期 |
|---|---|---|
| 旧二进制 | 同一现场/armC 场景运行旧 exe（不改 env） | 首次 wide layer（need 208）出现 `budget denied: free ... below arena 208 + reserve 978`，之后全部 2.3k 左右；证明基线复现 |
| `NINFER_PREFILL_HOST_STAGE=0` | 新 exe，显式关 staging | 始终 host alias，prefill ~2.1–2.5k（即使 free 高）；用于量化 host-alias 代价，非修复缺陷 |
| `NINFER_PREFILL_HOST_STAGE_SLACK_MIB=0` | 新 exe，slack 回 0 | 启动 arena on 200 MiB；若 static-seat 重排到 need 208 且 free 低（<208+978=1186），出现一次 `budget denied ... (retry in 3000 ms)`，旧 200 MiB 保留；后续每 3s 重试（日志限频），free 足够后重建成功、不再永久 alias；若 free 一直不足则仅 need>200 的层走 alias，need≤200 的层仍 staging |
| `NINFER_PREFILL_HOST_STAGE_SLACK_PCT=12` + `SLACK_MIB=0` | 百分比 slack A/B | 200 MiB need + 24 MiB → align8 → 224 MiB；208 MiB ≤224 → 同样吸收重排；观察 `arena on: 224 MiB` |
| `NINFER_PREFILL_HOST_STAGE_RETRY_MS=1000` / `=5000` | 重试节奏 A/B | denied 日志频率随 retry 间隔（000 更密但不每层刷屏）；free 恢复后 1000 更快重建 |
| armC（强制 `NINFER_QSA_STREAM_SLOTS=32768`+`NINFER_QSA_HOST_TIER_WINDOW=131072`，state=8） | 新 exe | 注意：启动 arena 需要 232+978=1210 MiB，armC 启动检查时 free=1004 → **仍会 denied**（几何 slot +340 MiB 所致，且 armC 不是默认 Auto 路径，engine_core 守卫不约束 env 强制几何）。这是预期；该臂只用于对照"几何挤压 free"。若要 armC 也快，用 `NINFER_PREFILL_HOST_STAGE_RESERVE_MIB=700`（1004≥232+700=932）临时验证，或减少启动 slots/window |

### 4.3 自适应 seat 日志验证

- 新 exe 空闲 2–3 分钟：`[adaptive-seat-policy] mode=auto choice=static applied=static
  reason=existing_static_benefit_unknown_keep_static ...` 应只在首次 idle policy_ready 后打印
  1 行；之后同决策/reason/seat 几何不重复打印（相比旧 console~80 MB/139k 行）。
- 触发决策/seat 几何变化（如 WDDM 把 static seats 13680→14040 或 `complement_experts`
  改变）：应补打 1 行新值；设 `NINFER_ADAPTIVE_SEAT_POLICY_LOG_PERIOD_MS=60000` 时同状态每
  60s 补 1 行。策略行为（applied=static/是否切换 dynamic）不变，可用既有 `test_q4x`/控制面
  对照（本任务只改日志）。

---

## 5. 残余风险 / 未验证点

1. **GPU 未跑**：主验证 §4.1 与对照 §4.2 由 lead 执行；若新 exe 冷 prefill 仍 <3.2k，先查
   `[stage] arena on` 是否为 232、有没有 `budget denied`，再查 geometry/slots。
2. **slack 32 MiB 的启动成本与边界**：默认 arena 从 200→232 MiB（device 预算 +32 MiB），
   进程 budget 仍 384；若启动 free 落在 [1178,1210) MiB（旧 200+978 可过、新 232+978 不过），
   新逻辑首次会 denied 并每 3s 重试（不再 sticky），旧 arena 若已有则保留；在正常 q4native
   启动 free≈1285–2300 的 margin 下可过。若现场启动 free 更紧，可设
   `NINFER_PREFILL_HOST_STAGE_SLACK_MIB=16`（仍使 200→216≥208）或检查显存预算。
3. **need 超过 232 MiB 的极端重排**：旧 232 arena 保留但宽层落 alias 直到 free 足够；重试
   间隔 3s、单次 prefill 内最多每 3s 尝试一次（受 layer 调用时机影响）。如必须覆盖更大
   重排，将 slack 调到 ≤384−200=184 MiB 内（如 64→264 MiB）或依赖 task-76 的 1682 floor。
4. **process budget 超限/offset table 分配失败仍 sticky**：这是有意保留（资源永久性约束/
   分配器失败）；日志在首次打印。cudaMalloc 失败改为可重试（默认 3s）。
5. **staging-keep 守卫（engine_core.h, 1682）未在 GPU 验证**：task-76 已交付，保留；本轮
   expert_stream slack/retry 是独立兜底，两者同时生效。若 lead 想单独评估守卫，可用
   `NINFER_STATE_PROFILE_QSA_HEADROOM_FLOOR_MIB=0`/`NINFER_STATE_PROFILE_QSA_PREFILL_MARGIN_MIB=0`
   做 A/B，但不要同时改 reserve 978/WDDM low-high 默认（本任务未改）。
6. **adaptive-seat-policy 日志为 thread_local change-only**：若以后多个引擎线程各自调用，
   每个线程首行会打印一次；被抑制行里的 `memory_free_mb`/`samples` 是上次打印时的值
   （不是实时值）；需要实时采样用 `NINFER_ADAPTIVE_SEAT_POLICY_LOG_PERIOD_MS` 周期刷新。
7. 仅改了 `expert_stream.cpp`、`model_instance.cpp`（日志块）、`engine_core.h`（task-76 遗留）、
   新增 `prefill_staging_policy.h`/测试/文档与 `RuntimeTests.cmake`；未动
   `qsa_stream_runtime.cpp`、`controller_mode.h`、`decode.cpp`、`graphs.cpp`，未改 live 配置。
   `model_instance.cpp` 中 task-74（hybrid Finish）差异原样保留；本任务只在其上追加日志限频块。
