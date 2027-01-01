# Round 11 / task-83：state-profile QSA growth defer 现场复现与 1682→1530 MiB 守卫校正

日期：2027-01-01。基线：v1.4.3（`a61f46290`，round 10 修复：task-76 `engine_core.h` staging-keep
守卫 + task-77 `expert_stream.cpp` 232 MiB slack/重试/保留旧 arena + seat 日志去重）。
未跑 GPU、未 commit、未改 live；GPU 复现命令给 lead。

---

## 1. 结论

1. **现场场景（EC/pool 13632 + free 1373–1509、state lanes=1）已自然复现 defer**：
   v1.4.3 live 引擎（79888，d7/tree off/hybrid off）空闲 state 8→1 过程中 pool
   12782→12850→13341→13632，lanes≤2 后 `state-profile QSA` 进入 small band，先 `settling`
   defer，随后 `reason=device-headroom`，5 次 `QSA preflight refused`（free=1509.6 / 1436.2 /
   1372.7 / 1431.3 / 1400.2 MiB，`need_device=2155872256`、`need_host=3212836864`、
   `staging_keep_mib=1682`）→ 几何保持 `qsa_stream_slots=16384 / window=32768`；随后冷
   59,538-token prompt prefill **4.01k tok/s**、TTFT 15.4s、cache 0%，`[stage] prefill host
   staging arena on: 232 MiB`，`prefill host staging budget denied` **0 次**。证据见 §2。
2. **守卫公式与现场日志完全一致**：`need_device=2155872256 B = 2056 MiB = slots delta
   (32768−16384)×2176×10 = 340 MiB + old_layer 34 MiB + keep 1682 MiB`；
   `need_host=3212836864 B = (131072−32768)×21760 + 1 GiB`。
3. **floor/retry 结论（符合预期，无需修复）**：
   - pool 涨到 13632 **不受** 1682 floor 限制是设计使然：task-96/76 的 floor 只在
     `at_target`（small-state profile 已应用）分支生效（`engine_core.h` L3354–3364）；defer
     路径永远到不了 `at_target`，只受 pending-growth `hold`（默认 120 s）约束。hold 到期
     L383 `hold off` 后，pool 按正常 band [1200..1300]/trigger 1364 从 13341 长到 13632
     （L384，free 1509.6）。free 1373–1509 远低于 2056，即使不涨 EC 也无法支撑 growth
     （EC 永不缩容来资助 growth），此时压住 EC 只会白损专家缓存，不会让 growth 生效。
     prefill 安全由启动时已授予的 232 MiB arena（need 208≤232，不再触发 free 检查）与
     task-77 的可重试/保留旧 arena 保证；现场 denied=0、4.01k 即证据。
   - **defer 后持续重试（v1.4.3 为固定 5 s；task-83 按 lead 批准改为指数退避）**：现场
     日志是 `state_profile_qsa_retry_at_ms_ = now + 5000` 的每 ~5 s 一轮：L386 refused →
     L387 retry-backoff → L388 device-headroom → L389 refused（free 1436.2）→ … 共 5 次；
     请求中 L403/410/418 `non-idle`（不跑 preflight），请求结束后 L425–L427 恢复。
     task-83 改为复用 `qsa_state_profile_retry_delay_ms` 的 **5→10→20→40→60 s（上限
     60 s）** 退避：独立计数 `state_profile_qsa_headroom_refusals_`（成功/at_target/禁用/
     restore/WDDM 恢复清零），`retry-backoff` 每个退避周期只打一次，preflight refused 追加
     `backoff=... ms refusals=N`。长期 idle 日志由 ~3 行/5 s 降为 ~3 行/退避间隔（60 s
     上限时约 3 行/分钟）。没有死锁；`small-state growth`/`[qsa-stream] runtime resize`
     均 0 次（唯一含 "runtime resize" 的 L225 是 `[wddm-governor] ... runtime resize
     available` 能力声明）。
4. **发现并修复一个守卫过阻的缺口（armA 小几何启动）**：round 10 armA 日志的启动几何是
   **4096/32768**（`NINFER_STATE_IMAGE_DEVICE_SLOTS=2` 使 `device_state_image_slots()<8`，
   按 `controller_recipe_c8_qsa_stream_slots_default`（controller_recipe.h L704–716）的
   true-8 条件不成立，vision C≥8 默认回落到 4096，见 model_instance.cpp L6547–6579）。
   对 4096→32768，1682 守卫要求
   `delta 595 + old_layer 8.5 + 1682 = 2285.5 MiB`，而 armA 的 `free_before=2170.6` 不满足 →
   **1682 守卫会把 armA 的 growth 也拒掉**（几何留 4096/32768，prefill 只有 ~2.5–2.6k），
   这与 lead 所述"armA free 2170 ≥ 2056 → growth 仍发生 → 3.56k"不一致：2056 MiB 只对应
   `current_slots=16384`（显式 `NINFER_QSA_STREAM_SLOTS=16384`，或 pre-guard 旧日志）。
   **已修复**（见 §3）：keep 改为按**实际授予的 arena**（232 MiB）而不是进程 budget 上限
   (384 MiB) 计算 → keep=978+232+320=**1530 MiB**；
   - live 16384→32768：need=340+34+1530=**1904 MiB** > free 1373–1509 → **仍 defer**；
   - armA 4096→32768：need=595+8.5+1530=**2133.5 MiB** ≤ free 2170.6 → **growth 允许**；
   - armA（显式 slots=16384）→32768：need=**1904 MiB**，free≈2021–2089 → 允许；
   - 启动第一次 staging 观察之前（或 budget 无上限且未观察）仍回退 384 MiB cap → 1682 MiB。
   现场日志是 v1.4.3 旧公式（1682/2056）；重编后同一场景会打印 `staging_keep_mib=1530`、
   `need_device=1996488704`，仍拒绝（1904 > 1509.6 最大 free）。
   **lead 已接受该默认变化（2027-01-01）**：默认 keep/floor=1530；1682 仅作为无观测回退。
   若需临时回到旧值，可设 `NINFER_STATE_PROFILE_QSA_PREFILL_MARGIN_MIB=472`
   （978+232+472=1682）。

---

## 2. 现场证据（lead live 日志副本，行号）

日志：`H:\repo-current\.temp\perf\live_round10_stateprofile_console.log`（428 行 / 48,571 B；
原始 console 日志的副本）。引擎 10:20 启动，d7/tree off/hybrid off，console 默认参数：
`--max-context 262144 --max-concurrency 8 --prefill-chunk 4096 --kv-dtype rk4v4 --spec dflash2
--draft-tokens 7 --vision --wddm-evictable-budget ... --controller-mode auto`。

| 行号 | 内容 |
|---|---|
| L184 | `[qsa-tier-plan] mode=auto slots=16384 slots_source=explicit slots_mib=340.0 visible_need_blocks=65536 slots_cover_visible=0 window=32768 window_source=mode_cap window_mib=680.0 ...` |
| L187 | `[qsa-stream] layers=10 blocks_per_row=65536 n_blocks=1048576 n_slots=16384 ... slots_total_mib=340.0 ...` |
| L191 | `[qsa-stream] host_tier window_blocks=32768..32768 pinned_window_mib=680.0..680.0 ... pinned_host_total_mib=720.0 window_mode=pinned` |
| L220 | `[state-slot-major] state<->EC dynamic eligible: ... state=8/8 pool_baseline=12782.25 MiB vmm_ceiling=15999.49 MiB default_ceiling=12782.00 MiB ...` |
| L221 | `[ctl] expert pool dial ceiling 12782 MiB (C8 true-8 reservation: state_images=8, EC growth above the startup capacity disabled)` |
| L245 | **`[stage] prefill host staging arena on: 232 MiB`**（v1.4.3 task-77 slack：200→232） |
| L252–256 | req#1（42 tokens，warmup 后短请求）prefill 81.2，decode 131.0 |
| L268/L270 | state=7/8 credit=144.0；`idle shrink base=8->7 ... released=144.0 MiB` |
| L287 | req#2（55,940 tokens，cold）：prefill **3.89k**、TTFT 15.1s、cache 0% |
| L300 | `[ctl] pool headroom up 12782 -> 12850 MiB (free 1368.8, band [1200..1300], trigger 1364, step 68, ceiling 15999) mode=auto worker` |
| L312–315 | state=6/8 credit=288；idle shrink 7→6；`pool headroom step accepted 12782 -> 12849 MiB (free 1647.5...)` |
| L321 | `pool headroom up 12849 -> 13341 MiB (free 1792.0, ..., step 492, ceiling 15999)` |
| L334/L338–340 | shrink 5→4、4→3；`pool headroom step accepted 12849 -> 13341 (free 1447.5)`；`up 13341 -> 13632 (free 1591.9, step 291, ceiling 15999)` |
| L350–353 | state=2/8 credit=864；`idle shrink base=3->2 ... idle=289923 ms`；`[state-profile] QSA resize deferred: reason=settling state_lanes=2 band=small(1..2) target(slots=32768 window=131072)`；`[ctl] pool headroom hold on (reserved for pending profile growth) (state-profile QSA; existing EC not shrunk)` |
| L354–382 | settling defer（5 s 限频）；L369 state=1/8 credit=1008；L370 `idle shrink base=2->1 ... idle=350038 ms`；之后 `reason=settling state_lanes=1` |
| L383 | `[ctl] pool headroom hold off (profile target reached/disabled/expired; growth resumes) (state-profile QSA; existing EC not shrunk)`（120 s hold 到期） |
| L384 | `[ctl] pool headroom step accepted 13341 -> 13632 MiB (free 1509.6, band [1200..1300], worker, mode=auto)` |
| L385 | `[state-profile] QSA resize deferred: reason=device-headroom state_lanes=1 band=small(1..2) target(slots=32768 window=131072)` |
| **L386** | **`[state-profile] QSA preflight refused: free=1509.6 MiB need_device=2155872256 need_host=3212836864 staging_keep_mib=1682 state_lanes=1 target(slots=32768 window=131072)`** |
| L387–388 | `reason=retry-backoff`；`reason=device-headroom` |
| **L389** | `QSA preflight refused: free=1436.2 MiB need_device=2155872256 need_host=3212836864 staging_keep_mib=1682 state_lanes=1 ...` |
| L391–392 | device-headroom；refused **free=1372.7 MiB** |
| L394–395 | device-headroom；refused **free=1431.3 MiB** |
| L397 | `10:27:39.697 INFO req#4 started | openai-chat non-stream | 1 message | max output 8 | thinking template default` |
| L400–420 | `[stage] prefill host staged: 162.1 ... 159.9 MiB/layer, 282.2 ... 278.4 host experts/layer`（req#4 持续 staging）；L403/410/418 `QSA resize deferred: reason=non-idle` |
| **L424** | **`10:27:55.217 INFO req#4 done | openai-chat | output limit | prompt 59,538 | output 8 | cache 0 (0.0%) | TTFT 15.4s | ... | prefill 4.01k tok/s | decode 136.5 tok/s | dflash2 accepted 5/6 (83.3%)`** |
| L425–427 | 请求结束后：device-headroom；`QSA preflight refused: free=1400.2 MiB ...`；retry-backoff（持续重试） |

计数（Select-String）：`prefill host staging budget denied` = **0**；`prefill host staging arena on`
= 1（232 MiB）；`QSA preflight refused` = 5；`reason=device-headroom` = 5；
`reason=retry-backoff` = 5；`reason=non-idle` = 3；`QSA small-state growth` = 0；
`[qsa-stream] runtime resize` = 0。几何全程保持 `n_slots=16384` / `window_blocks=32768..32768`
（L187/L191；runtime 状态由 lead 确认 qsa_stream_slots=16384、window=32768、state_base_slots=1、
pool 13632、free≈1373–1537）。

验证的公式（`engine_core.h::state_profile_qsa_headroom`）：
- `slots_growth = 32768 > 16384`；`unit = block_bytes(2176) * layers(10) = 21760 B`；
  `delta = 16384 * 21760 = 356,515,840 B = 340 MiB`；
  `old_layer = 16384 * 21760 / 10 = 35,651,584 B = 34 MiB`；
  `keep = max(850+100, 1682) = 1682 MiB`；
  `need_device = 340+34+1682 = 2056 MiB = 2,155,872,256 B` ✓（与 L386/L389/L392/L395/L426 一致）。
- `window_growth`: `delta = (131072−32768)*21760 = 2,139,095,040 B`；`need_host =
  delta + 1 GiB = 3,212,836,864 B` ✓。
- 现场 free 均 < 1904（更 < 2056），所以无论旧公式还是任务 83 校正后的 1530 公式都会 defer。

---

## 3. 守卫/floor/retry 代码结论与缺口修复

### 3.1 pool 13632 与 floor 1682（符合预期）

- `request_state_profile_qsa_resize()`（engine_core.h L3289 起）：
  - `at_target == true` 时才设置 `headroom_sync.floor_mib = state_profile_qsa_headroom_floor_mib()`
    （L3354–3364），即 task-96 的 steady-free floor 只在小状态 profile **已应用**后生效。
  - growth pending 时只设置 `hold`（L3369–3379），`NINFER_STATE_PROFILE_QSA_HEADROOM_HOLD_MS`
    默认 120000 ms；到期后 `hold_headroom_=false`（L3383–3384 一带），以“dial 不被永久饿死”。
- 本次 defer 路径：L353 hold on（lane 3→2 进入 small band）→ L383 hold off（120 s 后）→
  L384 pool 按正常 band [1200..1300]、trigger 1364 从 13341 长到 13632（free 1509.6）。
  之后 free 1373–1509，growth 需要的 1904/2056 永远不满足（EC 不会 shrink 来资助 growth），
  所以 growth 永久 defer，地板不施加也不影响结论。若强行在 pending 时压 EC，也只会丢
  ~300–500 MiB 专家缓存而不使 growth 可行；prefill 快路径由 arena 232 + task-77 兜底保证。
- 结论：**符合设计预期，不需要改 floor/hold**。若要降低 defer 时的 idle 日志，可另立
  小任务给 preflight refusal 做 5s→60s 退避或仅在 retry 周期打印（当前 5s 一次、每次 2–3 行，
  已远小于 round 10 前的 adaptive-seat 刷屏）。

### 3.2 defer 后重试与退避（v1.4.3 固定 5 s → task-83 指数退避）

- v1.4.3 提交版：`apply_state_profile_qsa_resize()` 在 gate 返回 `DeviceHeadroom/HostHeadroom`
  时设 `state_profile_qsa_retry_at_ms_ = now + 5000` 并 return（pending 已清）；现场 L386 →
  L389 → L392 → L395 → L426 共 5 次，间隔约 5 s。请求中 gate 返回 `non-idle`（不跑
  preflight），请求结束后 L425–L427 恢复。没有死锁/一次性失效。
- task-83 改进（lead 批准）：新增独立计数 `state_profile_qsa_headroom_refusals_`；每次
  preflight refusal `++counter` 并调用 `ninfer::qsa_state_profile_retry_delay_ms(counter)`
  （5,000 → 10,000 → 20,000 → 40,000 → 60,000 → 60,000… ms），
  `state_profile_qsa_retry_at_ms_ = now + backoff_ms`。成功 resize、`at_target`、profile
  禁用/不可用、restore-to-construction、SSD refused、异常和 WDDM resume 都把该计数清零，
  下一轮从 5 s 重新开始；resize 失败/SSD 继续用原有 `state_profile_qsa_failures_` + 同一
  ladder。
- 日志：`state_profile_qsa_log_defer` 对 `RetryBackoff` 只在 reason 变化时打印一次（同一
  退避周期内每个 idle pass 不再每 5 s 重打）；下一次实际尝试 reason 变为
  `DeviceHeadroom`/`HostHeadroom` 并打印 refused。preflight refused 行末尾追加
  `backoff=%llu ms refusals=%u`，可直接确认 5→10→20→40→60 递增。退避到 60 s 上限后长期
  idle 约每 60 s 3 行（device-headroom / preflight refused / retry-backoff），相比旧
  ~3 行/5 s 降 12 倍。其他 reason（settling 等）仍保留 5 s 限频。

### 3.3 发现的缺口：4096 启动的 armA 被 1682 过阻（已修复）

代码事实：
- `NINFER_STATE_IMAGE_DEVICE_SLOTS=2` 时 `device_state_image_slots()=min(2,logical=8)=2`
  （startup.h L49–59），`controller_recipe_c8_qsa_stream_slots_default(...)` 要求
  `effective_state_image_slots >= 8`（controller_recipe.h L704–716），否则返回 0；
  vision C≥8 的默认回落 `qsa_slots = vision_large_team ? 4096 : 8192`（model_instance.cpp
  L6547–6579）。因此 armA 旧日志（round10_idle，`NINFER_STATE_IMAGE_DEVICE_SLOTS=2` 唯一
  extras）启动几何为 **4096/32768**，`[qsa-tier-plan] slots=4096 slots_source=explicit`。
- 1682 公式下 armA growth（current=4096 → target=32768）：
  `delta=(32768−4096)*21760=623,902,720 B=595 MiB`；`old_layer=4096*21760/10=8,912,896 B=8.5 MiB`；
  `need=595+8.5+1682=2285.5 MiB`（2,396,520,448 B）> `free_before=2170.6` → **defer**，
  几何保持 4096/32768 → prefill 只有 ~2.5–2.6k（armB 形状），不是 lead 认为的 3.56k。
- `need_device=2056` 只在 `current_slots=16384` 时成立。因此 lead 所说的 armA 验证
  （free 2170 ≥ 2056 → growth 仍发生 → 3.56k）若要在 v1.4.3 复现，必须显式
  `NINFER_QSA_STREAM_SLOTS=16384`（或使用 pre-guard 旧二进制/旧日志）；仅 state=2 不会有
  2056 的 need。⚠ 这条需要在验收里更正。

修复（task-83 写范围内）：
- `src/models/common/text_arch/execution/prefill_staging_policy.h` 新增纯函数：
  - `prefill_keep_mib(reserve_mib, arena_mib, budget_cap_mib, workspace_margin_mib)`：
    用**实际授予/观测到的 arena**（`max(obs.arena_bytes, obs.peak_arena_bytes)`，v1.4.3 为
    232 MiB）代替进程 budget cap 384；`arena_mib==0`（首次 staging 观察之前）回退
    `budget_cap_mib`（默认 384）；若 budget_cap≠0 则 clamp；返回 reserve+arena+margin。
  - `qsa_growth_need_device_bytes(current_slots, target_slots, unit_bytes, layers, keep_mib)`：
    `(target−current)*unit + current*unit/layers + keep<<20`，target≤current 返回 0；
    与 `state_profile_qsa_headroom` 原式逐字节一致（saturating add 防溢出）。
- `src/runtime/engine/engine_core.h`：
  - 引入 `models/common/text_arch/execution/prefill_staging_policy.h`（L31）。
  - `state_profile_qsa_prefill_keep_mib()`（L3065 起）：仍读 reserve（978）、budget cap（384）、
    margin（320，env 可调）、staging 开关；若 staging 关闭返回 0；改为返回
    `prefill_keep_mib(reserve, observed, budget, margin)`。默认场景 keep=978+232+320=**1530 MiB**；
    slack=0 的旧 arena 200 → 1498；未观察到 arena → 1682（回退，保持旧保守值）。
  - `state_profile_qsa_headroom()`（L3211–3220 附近）：`keep_mib = max(wddm_low+device_margin,
    state_profile_qsa_prefill_keep_mib())`；`need_device_bytes =
    qsa_growth_need_device_bytes(current_slots, target_slots, unit, layers, keep_mib)`；
    `device_ok = have_free && free_bytes >= need_device_bytes`。
  - `state_profile_qsa_headroom_floor_mib()` 自动跟随 keep：默认 floor 由 1682 → 1530 MiB
    （≥ 原 1400；显式 `NINFER_STATE_PROFILE_QSA_HEADROOM_FLOOR_MIB` 仍优先，含 0）。
  - preflight refused 日志格式不变：`staging_keep_mib=%llu`，重编后 live 同一场景将打印
    `staging_keep_mib=1530 need_device=1996488704`（原 v1.4.3 为 1682 / 2155872256）。
- 效果对照：
  | 场景 | current→target | 1682 公式 need | 1530 公式 need | free | 结果（1530） |
  |---|---|---|---|---|---|
  | live 现场（v1.4.3） | 16384→32768 | 2056 MiB | **1904 MiB** | 1373–1509 | **defer**（仍 <1904） |
  | armA（state=2, 默认 4096） | 4096→32768 | 2285.5 MiB | **2133.5 MiB** | ~2170.6（v1.4.3 或 −32≈2138.6） | **允许**（旧 1682 会 defer） |
  | armA（state=2 + 显式 slots=16384） | 16384→32768 | 2056 MiB | **1904 MiB** | ~2021–2089 | 允许 |
- **注意 armA 4096 路径余量很紧**：v1.4.3 arena 232 比旧 armA 200 多 32 MiB，若 free≈2138.6，
  相对 2133.5 仅 ~5 MiB 余量（且自由估算有 ±50–100 波动）。因此：
  - 推荐正向 growth 验证用显式 `NINFER_QSA_STREAM_SLOTS=16384`（need 1904，free ~2020–2090，
    余量 116–186 MiB）；
  - 若坚持跑 4096 默认启动路径且实测 free <2133.5，可临时 `NINFER_EXPERT_CACHE_MB=12700`
    （+100 free）或 `NINFER_STATE_PROFILE_QSA_PREFILL_MARGIN_MIB=300`（keep 1510，need
    2113.5）；验证后再恢复默认。

---

## 4. 确定性 env 复现命令（GPU 交 lead；不自动运行）

通用前提：按 lead 现有 round10 隔离臂方式启动——干净 env + perf base env
（`round10_idle_ab.py` 的 `clean_env`：清掉外部 `NINFER_*`，内置
`NINFER_PREFILL_HOST_STAGE=1`、`NINFER_GRAPH_TRACE=1`、若存在
`NINFER_EXPERT_PROFILE=R:\.temp\qsa_stream\q4_expert_profile.bin`），BASE_ARGS：
`--host 127.0.0.1 --port 11438 --max-context 262144 --max-concurrency 8 --prefill-chunk 4096
--kv-dtype rk4v4 --controller-mode auto --kv-capacity auto --kv-residency-slack-mib auto
--kv-evict auto --wddm-evictable-budget --preserve-thinking --max-pending-requests 16
--default-max-tokens 65536 --vision --spec dflash2 --draft-tokens 7`（v1.4.3 默认 d7；旧
harness d12 也可，但 free 基线可能差 ~几十 MiB）。**直接启动 ninfer-serve 时必须显式设
`NINFER_PREFILL_HOST_STAGE=1`**（console 默认设置；未设则 keep=0，守卫不生效且 staging off）。
exe 用 lead 当前 release/重链后的 `infer-serve.exe`（v1.4.3 提交版或含 task-83 校正的最新构建）。
`NINFER_EXPERT_CACHE_MB`、`NINFER_STATE_IMAGE_DEVICE_SLOTS`、`NINFER_QSA_STREAM_SLOTS` 都是
`set_env_default` 的显式 env，**operator env 覆盖 recipe/family 默认**（recipe 日志会带
`(operator env wins)`；QSA slots 不在 q4native recipe env 列表里，由
`apply_qsa_streamed_profile_defaults` 的 `set_env_default` 写入，已设则跳过）。

### 4.1 主臂：确定性 defer（predicted free≈1439 MiB）

```powershell
# 在 lead 的 arm 启动器 clean_env 基础上追加（或作为环境变量）：
$env:NINFER_PREFILL_HOST_STAGE   = '1'
$env:NINFER_STATE_IMAGE_DEVICE_SLOTS = '2'
$env:NINFER_QSA_STREAM_SLOTS     = '16384'
$env:NINFER_EXPERT_CACHE_MB      = '13450'
# 其余 NINFER_* 清空（clean env）；若 profile 存在：$env:NINFER_EXPERT_PROFILE='R:\.temp\qsa_stream\q4_expert_profile.bin'
# 启动 R:\...\infer-serve.exe <artifact> <BASE_ARGS>（端口按 lead 当前空闲端口调整）
```

顺序与预期：
1. 等 `/health` ok，`GET /control/state` 记录 `runtime`：
   - `qsa_stream_slots=16384`，`qsa_stream_window_blocks=32768`，
     `state_image_active_base_slots=2`，`state_image_max_base_slots=8`，
     `expert_pool_mib≈13432.25`（= EC 13450 − 17.75），`free_mib≈1390–1500`（见 §4.3 校准）。
   - serve.log 应含：`[stage] prefill host staging arena on: 232 MiB`；
     `[qsa-tier-plan] mode=auto slots=16384 slots_source=explicit ... window=32768 window_source=mode_cap ...`；
     `[qsa-stream] layers=10 ... n_slots=16384 ...`；
     `[recipe] NINFER_EXPERT_CACHE_MB=13450 (operator env wins)`；
     `[recipe] NINFER_STATE_IMAGE_DEVICE_SLOTS=2 (operator env wins)`。
2. 空闲等待 65–90 s（`NINFER_STATE_PROFILE_QSA_SMALL_DWELL_MS` 默认 30 s、
   `..._STATE_QUIET_MS` 默认 60 s；state=2 从启动即 small band）。预期出现：
   - `[state-profile] QSA resize deferred: reason=settling state_lanes=2 ...`（前 ~30–60 s）；
   - `[state-profile] QSA preflight refused: free=~14xx.x MiB need_device=... need_host=3212836864
     staging_keep_mib=... state_lanes=2 target(slots=32768 window=131072)`；
     - 在 v1.4.3 提交二进制（`a61f46290`）上：`need_device=2155872256`、`staging_keep_mib=1682`；
     - 在含 task-83 校正的新二进制上：`need_device=1996488704`、`staging_keep_mib=1530`。
   - 随后 `reason=retry-backoff` / `reason=device-headroom` / 再次 refused：
     - v1.4.3 旧二进制：每 ~5 s 一轮；
     - 含 task-83 退避的新二进制：第 N 次 refused 行末尾带
       `backoff=5000/10000/20000/40000/60000/60000 ms refusals=1/2/3/4/5/6...`，间隔按
       ladder 拉长；`retry-backoff` 每个周期只出现一次。新构建仍拒绝（1904 > free~1439）。
   - `/control/state` 仍 `qsa_stream_slots=16384`、`qsa_stream_window_blocks=32768`，
     pool 仍 ~13432–13476（state=2 期间 hold on；若再等 >120 s 或 shrink 2→1 后 EC 可按
     normal band 微涨几十 MiB，属预期）。
3. 发一个 cold 长 prompt（复用 harness 的 `QSA_DOC` slice，约 55–60k tokens；`temperature=0,
   max_tokens=8, stream=false`）。预期 `req#N done`：
   - `cache 0 (0.0%)`，`prefill ≥ 3.2–4.0k tok/s`（参考 live 4.01k@59,538、G1 3.22k），
     TTFT ~15–18 s；
   - `[stage] prefill host staged: ... MiB/layer` 持续出现；
   - **无** `[stage] prefill host staging budget denied`；arena 仍 232 MiB；
   - 请求结束后再等 10 s：`device-headroom` → `QSA preflight refused`（free≈14xx）→
     `retry-backoff` 恢复循环；几何仍 16384/32768。
4. 可等待 state-slot-major `idle shrink base=2->1`（需持续低占用 ≥20 s 且距上次 change ≥60 s；
   live/armA 常见），之后 preflight 日志的 `state_lanes` 变 1，结论不变。

### 4.2 对照臂

| 臂 | 在上表 extras 上改动 | 预期（用于证明守卫/对照） |
|---|---|---|
| A 主 defer | （如上） | preflight refused（need 1904/2056），几何 16384/32768，prefill ≥3.2–4.0k，denied 0 |
| B profile off | `NINFER_STATE_PROFILE_QSA=0` | 无 preflight/small-state growth；几何保持 16384/32768；prefill 快；说明 defer 后的快 prefill 与 profile 无关 |
| C staging off | `NINFER_PREFILL_HOST_STAGE=0` | keep=0 → reserve=max(950,0)=950 → need=340+34+950=**1324 MiB** < free≈1439 → **growth 放行**：`[state-profile] QSA small-state growth ... slots 16384 -> 32768, window 32768 -> 131072`，free_after≈1100；但 staging 关闭 → host alias prefill ~2.1–2.5k。证明守卫以 staging 为门控，且别名路径慢 |
| D floor=0 | `NINFER_STATE_PROFILE_QSA_HEADROOM_FLOOR_MIB=0` | defer 路径 floor 本就不生效 → 与 A 相同（preflight refused、几何 16384、prefill 快、EC 仍可在 hold 后小涨）。floor 只影响 growth 已应用后的 at_target steady-free（见 E） |
| E margin=0 | `NINFER_STATE_PROFILE_QSA_PREFILL_MARGIN_MIB=0` | 校正版 keep=978+232+0=1210 → need=1584 MiB；若 free≈1439<1584 仍 defer；把 free 调高到 >1584（EC 更低）或再加 `NINFER_PREFILL_HOST_STAGE_RESERVE_MIB=800`（keep=800+232=1032，need=1406）才会放行 → 用于证明 320 margin 与 978 reserve 的贡献 |
| F old binary | 用 v1.4.2 旧 exe（`61b435851`，无 slack/守卫）跑 A 的 env | 无 preflight（need 仅 1324<free）→ growth **放行**，几何 32768/131072，free_after~1090–1160；arena on 200（无 slack），若后续 WDDM static-seat 重排 need 208 且 free<1186 才 denied 粘滞 → 2.3k（旧 bug）。短臂可能仍快 3.5k；核心差异是“不 defer” |
| G armA 正向 growth（校正后） | `NINFER_STATE_IMAGE_DEVICE_SLOTS=2` + `NINFER_QSA_STREAM_SLOTS=16384`（EC 默认 12800） | 校正版 need=1904 MiB，free≈2020–2090 → **growth 放行**：`QSA small-state growth ... slots 16384 -> 32768, window 32768 -> 131072 free_before=~20xx free_after=~17xx`，floor 0→1530；prefill ~3.5–4.0k。v1.4.3 旧 1682 下 need=2056，free 若 <2056 会 defer（可把 EC 降 100–200 以确认放行） |
| H armA 旧缺口确认（v1.4.3 旧公式） | 仅 `NINFER_STATE_IMAGE_DEVICE_SLOTS=2`（不设 QSA_STREAM_SLOTS，EC 默认 12800） | 启动几何 4096/32768；旧 1682 公式 need=2285.5 > free≈2138–2170 → **preflight refused**（`need_device=2396520448 staging_keep_mib=1682`），几何保持 4096/32768，prefill ~2.5–2.6k → 复现并确认 §3.3 缺口；校正版 need=2133.5，若 free≥2133.5 则放行（余量紧，见 §3.3） |

### 4.3 free 估算与 EC 校准

基于 live v1.4.3 日志 L300（state=7/8、pool 12782.25、slots 16384/win 32768、arena 232、
free=1368.8 MiB）：
- 目标 env = state=2（比 state=7 少 5 个活跃 state slot ×144 MiB = **+720 MiB free**）、
  slots/window/arena/vision 相同；EC 显式值 E 使 runtime pool≈E−17.75（default EC12800 →
  pool 12782.25）。
- 估算 `free(E) ≈ 1368.8 + 720 − (E − 12800) = 14888.8 − E`（MiB）。

| `NINFER_EXPERT_CACHE_MB` | 预测 free (MiB) | 说明 |
|---|---|---|
| 13350 | ~1539 | 区间上沿 |
| **13400** | **~1489** | 推荐（若想更接近 1450 用 13450） |
| **13450** | **~1439** | 主推荐（live 中等拒绝 free 1436.2 附近） |
| 13500 | ~1389 | 仍 >1210 启动 guard |
| 13588 | ~1301 | lead 建议值；仍 defer（<1904/2056），arena 检查前 free≈1533>1210 可授予，prefill 时 free≈1000 仍 >850；余量较薄 |
| 13636 | ~1253 | 更低余量；仍 defer，但接近 WDDM 850 band，不建议作为主臂 |

- 误差 ±50–100 MiB：若实测启动 free（/control/state）为 F，按 `ΔE = F − F_target` 调整
  （F 偏高就增大 E，偏低就减小 E；1 MiB EC ≈ −1 MiB free）。例如实测 1700、想 1450 →
  E=13450+(1700−1450)=13700；实测 1300、想 1450 → E=13150。调整后重启引擎再看 state。
- 约束：启动 arena 授予要求 free_before_arena ≥ 232+978=1210 MiB（free_after_arena ≈
  free_before−232），故 EC 过高（>~13600–13700 视实际值）可能导致启动 `[stage] budget denied`
  （task-77 可重试但不理想）；主推荐 13400–13450 留 ~200–280 MiB 余量。
- 该估算不含 state=2 时 pool ceiling 限制（C8 true-8 ceiling=startup pool≈E−17.75；state=2
  期间 hold on（growth pending）前 120 s 不涨，之后 shrink 2→1 的 credit 144 可让 pool 小涨
  ≤144；不影响 defer 结论）。

---

## 5. Host 测试与构建（未跑 GPU）

- 纯函数测试：`tests/runtime/test_prefill_staging_policy.cpp` 新增 task-83 用例：
  - `prefill_keep_mib`：granted 232 → 1530；slack=0 arena 200 → 1498；无观测 0 → 回退 384 →
    1682；budget=0 无观测 → 1682；observed 300 clamp budget 256 → 1554。
  - `qsa_growth_need_device_bytes`：
    - live 16384→32768, unit 21760, layers 10, keep 1682 → **2155872256**（=2056 MiB，匹配
      v1.4.3 现场日志）；keep 1530 → **1996488704**（=1904 MiB）> 1509.6/1436.2 → 仍 defer。
    - armA 4096→32768 keep 1682 → **2396520448**（=2285.5 MiB）> 2170.6 → 旧公式过阻；
      keep 1530 → **2237136896**（=2133.5 MiB）≤ 2170.6 → 校正后放行。
    - same-slots target → 0。
  - `qsa_state_profile_retry_delay_ms`（task-83 退避复用）：refusal 1→5000、2→10000、
    3→20000、4→40000、5→60000、6→60000、100→60000 ms。
- g++：`g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror -I src tests/runtime/test_prefill_staging_policy.cpp`
  → `prefill_staging_policy: ALL PASS`（exit 0）；`g++ -fsyntax-only` 对
  `src/runtime/engine/engine.cpp`（include `engine_core.h`）exit 0。
- MSVC build-win（vcvars64 + ninja）：
  - `ninja -C build-win ninfer_prefill_staging_policy_test` → 重建并运行
    `prefill_staging_policy: ALL PASS`（exit 0；加入 task-83 退避用例后再次重建运行仍
    ALL PASS，serve 时间戳保持 10:15:51）。
  - 另外尝试 `ninfer_qsa_resize_refusal_test` 时，ninja 在无关的 round 11 进行中文件
    `src/models/common/text_arch/execution/draft.cpp(82): error C2512:
    strata::spec::Tree16EvSelector 没有合适的默认构造函数` 停下（非本任务改动；本任务未触
    draft.cpp）；`ninfer_qsa_resize_refusal_test.exe` 旧 exe 运行 `qsa_resize_refusal: ALL PASS`。
  - 单独编译 `ninja -C build-win src/runtime/CMakeFiles/ninfer_engine.dir/engine/engine.cpp.obj`
    → exit 0（10:37:01 更新 `engine.cpp.obj`），验证 `engine_core.h` 改动用 MSVC 可编译；
    无 error/fatal。
  - `build-win\apps\ninfer-serve.exe` 时间戳保持 10:15:51 未变（未重链 serve）。
- `git diff --check` clean。未 commit、未部署。工作树中 `engine_core.h` 另有 round 10 的
  task-76 改动（+task-83 小改）；`prefill_staging_policy.h`、`test_prefill_staging_policy.cpp`
  在 sm75 HEAD 下是 untracked，但内容基于 `a61f46290` 的 round 10 版本。

---

## 6. 残余风险 / 说明

1. **GPU 未验证**：§4 命令由 lead 跑；主 defer 臂（EC=13450）预期 free≈1439，若实测偏离用
   §4.3 公式按 1:1 调 EC。若 free 实测高于 1904（重编后）/2056（v1.4.3）则 growth 会放行，
   需增大 EC 后再试。
2. **armA 4096 默认路径余量紧**（见 §3.3）：推荐正向验证用显式 `NINFER_QSA_STREAM_SLOTS=16384`
   （need 1904）；若测 plain state=2 且 free<2133.5，临时降 EC 100–200 MiB 或
   `NINFER_STATE_PROFILE_QSA_PREFILL_MARGIN_MIB=300`，再恢复默认。
3. **默认值变化（lead 已接受，2027-01-01）**：无观测回退/显式 budget 不变；有 232 arena 时
   keep/floor 从 1682 → 1530（少预留 152 MiB = 384−232）。这是把“进程级 budget cap”改为
   “实际授予 arena”，不改变 staging 合同（978+232+320=1530）。默认 1530 已获 lead 批准，
   不加 opt-in 开关；如操作员显式设置
   `NINFER_PREFILL_HOST_STAGE_BUDGET_MIB`/`..._RESERVE_MIB`/
   `NINFER_STATE_PROFILE_QSA_PREFILL_MARGIN_MIB` 仍按 env；临时回到 1682 可设
   `NINFER_STATE_PROFILE_QSA_PREFILL_MARGIN_MIB=472`（978+232+472=1682）。
4. **live v1.4.3 现场日志**是旧 1682 公式产物（`need_device=2155872256`、
   `staging_keep_mib=1682`）；新构建同场景预期 `1996488704` / `1530`，仍会 refused（1904 >
   1509.6）。验收 grep 时按二进制版本区分。
5. **defer 状态 floor 不生效**（§3.1）：pool 在 hold 到期后按 normal band 从 13341→13632；
   之后 growth 永久不可行（除非 WDDM 释放/EC 变化）。prefill 快由 232 arena 保证；若未来
   static-seat 重排使 needs>232，expert_stream 的 slack/retry/keep-old 仍兜底（但会短时宽层
   alias）。若要更激进保 headroom，可另立任务把 staging 需求纳入 EC credit/state-profile
   pending 保护，但当前证据优先保证 EC 正常使用，无需改。
6. **defer 后日志（已加退避）**：task-83 已把重试改为 5→10→20→40→60 s 退避并把
   `RetryBackoff` 限为每周期一次；长期 idle 在 60 s 上限时仍约 3 行/分钟
   （device-headroom / preflight refused / retry-backoff），远小于旧 3 行/5 s 及更早
   adaptive-seat 80 MB 刷屏；若未来需要完全静默可再加“仅状态变化/限总条数”上限，本任务
   未做。
7. 未改：expert_stream.cpp、qsa_stream_runtime.cpp、controller_mode.h、decode.cpp、graphs.cpp、
   model_instance.cpp；未触碰他人 round 11 改动；`draft.cpp` 当前编译错误与本任务无关，已
   报告给 lead（需要负责该文件的 agent 修复后整体 ninja 才能通过）。
