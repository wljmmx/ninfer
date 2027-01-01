# Round 17 / task-92：长期运行显存/WDDM/内存稳定性根因与最小修复

- 工作树：`H:\TeleAgentWorks\perf-regress`（HEAD `64e1413be`，未 commit）。按要求未跑 GPU、
  未做 MSVC 工程构建（仅 `cl /Zs` 语法检查 + 独立纯策略测试），lead 负责构建/GPU 验证。
- 现场日志：`R:\infer-a3b-release-20261224-final7\console\console.log`。**注意**：17:23:40 重新
  拉起 live v1.4.8（pid 98980）时 console.log 已被覆盖；17:14–17:20 旧事件以 lead/task-92 摘录
  为准，17:23 新日志复现了同一条 vision-reclaim 路径（见 §1）。
- 本轮改动文件（仅内存/WDDM/controller 侧；未碰 `ffn.cpp`，该文件是 tier-ssd 的 task-93 修复）：
  - `src/runtime/engine/engine_core.h`
  - `src/models/common/text_arch/execution/expert_path_control.h`
  - `tests/core/test_controller_headroom.cpp`（在既有 controller host 测试中新增断言/块；该文件
    不在 task-92 初列写范围的 `tests/runtime` 下，但它就是 headroom 策略的 host 测试，特此说明）

## 0. 结论

1. **WDDM 阶梯级联的直接原因**：`wddm_governor_enter` 在保存 baseline 后立即
   `wddm_force_cache_drop_=true` **并且立刻** `wddm_governor_request_shrink(free=0.0)` +
   `request_qsa_pressure_resize(true)`。free=0.0 时 shrink 一步算出
   `units=ceil((1100+128-0)/512)=3` → `13180 − 1536 = 11644`；每次 shrink 都走
   `resize_expert_pool_with_static_replan`：`vision-reclaim ... static_host_seats=replanned,
   graphs=none` → 30720 experts 重填 4–5s → repivot/QSA 缩容 3–5s。而 retained
   context/prefix/checkpoint/StateImage/LMCache 设备副本约 **2.25 GiB** 直到释放前仍占着显存
   （lead 证据：`release free=6858` 比 shrink 释放的 4609 MiB 多约 2249 MiB），于是 free 仍低、
   下一 tick 又排一个 1536 MiB shrink，形成 13180→11644→10107→8571 三次级联 + QSA 16384→8192
   + release 后 recovery 8571→13180（17.7s repivot）+ QSA 恢复。
2. **pool headroom dial 在 free 只略高于 band 时继续 grow 是放大器**：auto band [1200,1300]、
   hysteresis 64 → trigger=1364。17:23 新日志 `free 1652.5 → pool headroom up 12782→13134
   (+352 MiB)`，一步之后 free≈1300，却触发一次 `[vision-reclaim] expert pool 12782.2→13134.0,
   static_host_seats=replanned, graphs=none` + 30720 experts refill 2.26s + pivot（43ms）。
   旧 live 更是在 idle free 回升时继续 12782→13180→14204；每步都做全量 static-seat 重排/重填。
   一旦后续长会话累积 ~2 GiB retained caches，1300 余量被吃穿 → free→0。
3. **修复（默认生效，均有 A/B env）**：
   - **WDDM enter 先释放 retained caches、刷新 free 样本，再决定是否 shrink/QSA**；
     shrink/QSA 请求以 `wddm_force_cache_drop_` 为闸门，drop 未完成不再 park。
   - **提前 retained-cache 释放**：free 低于 `low + margin`（默认 margin=150 MiB，即 <1000 MiB）
     就置 `wddm_force_cache_drop_`，在下一 idle contract 释放并在 drop 完成后刷新 free 样本；
     长会话在 free 尚有余量时就把 ~2 GiB retained 设备副本还回，避免滑到 850/0。
   - **pool headroom 增长保留安全余量**：`PoolHeadroomPolicy.reserve_mib` 默认 **384 MiB**；
     trigger = high+hysteresis+reserve（auto=1748 MiB），且一步落点保留 `high+reserve`（1684 MiB），
     不再把 free 压到裸 1300。live 17:23 的 1652.5 样本因此不再触发 grow/vision-reclaim。
   - 用户规则未动：低频目标仍 ~1300（实际稳态更高由 reserve 保证）、band [1200,1300]、
     WDDM low=850/high=1100、KV SSD 余量、QSA host-tier 控制器策略（auto/perf/stable）全部保留；
     QSA pressure resize 仍在释放缓存后 free 仍 <low 时执行。
4. **host RAM**：旧 17:14 日志已被覆盖，无法逐项核对长跑 pinned extents 增长；17:23 新日志与
   lead 现场实测显示：`[host-context] budget 24288 MiB (1/2 of 48577 MiB free physical RAM)`，
   `[host] arena allocated 19000 MiB`（pinned+mapped），`[ledger] ram used=19162 cap=24288`
   （实际占用 19000 arena + 162 kv-host；**24288 是 lazy cap，不是已提交 24 GB**）。lead 实测
   engine PrivateMemorySize64=50,896 MB / WS=28,875 MB、主机 free RAM 18.9 GB（64 GB 总内存）。
   因此“内存全部占用没有余量”在当前观测点不成立（仍有 ~18.9GB free；主要占用是 19GB host
   expert arena + QSA pinned 720MB + token embedding 273MB + media/LMCache/Windows/CUDA
   driver）；但 host-context 的 1/2 派生规则 + 19GB arena 合计 43.5GB 的**上限**确实会在长会话
   pinned extents/checkpoint sidecar 增长时压缩余量。本轮**不改**默认 host budget/arena
   （涉及 tier-plan/KV 容量与 19000MiB 配方，需独立 GPU A/B 与用户确认），仅把它列为 §5 的
   后续可选项/监控项；证据不足以在“内存占用”上做默认收紧。

## 1. 17:23 live 复现（新日志）

启动（pid 98980）：`[host-context] budget: 24288 MiB (derived: 1/2 of 48577 MiB free physical RAM)`；
`[tier-plan] ... fixed=5399 (weights=2413 workspace_graphs=2414 state=571) ... ec_req=12800 ...
free_after=5832`；`[qsa-stream] streamed_device_mib=2071.9 free_after_mib=2701.1`；
`[state-slot-major] pool max_slots=16 active_slots=16 slot_bytes=75497472 reserved=1152.0 MiB
mapped=1152.0 MiB`；`[dflash2] pack-native drafter ...`（首次使用加载）；`[stage] prefill host
staging arena on: 232 MiB`（warmup 首次 prefill）；`[pack-graph] captured seq=0 rows=8`。
17:23 live 默认 CAL/EV/TRIM off：启动日志**没有** `[tier-plan] tree16 scratch ...` 行，
workspace_graphs=2414（比 round14/15 CAL on 的 2484 少 70 MiB）→ 默认 live 不分配 tree scratch。

warmup 后 idle：
```
L259  [ctl] pool headroom up 12782 -> 13134 MiB (free 1652.5, band [1200..1300], trigger 1364, step 352, ceiling 15999) mode=auto worker
L260  [resize] expert pool accepted
L261  [host] runtime static seats disabled -> dynamic placement fallback
L262  [prefill-full] 30720 experts (all banks) filled at load in 2.26 s (8.82 GB/s)
L263  [host] runtime static seats enabled from learned profile: 120 banks, dynamic_slots=31447
L264  [pivot] streams=40 pool=17040 host=13680 uploads=1556 (1167.0 MB) ... total=43.5 ms
L265  [vision-reclaim] expert pool 12782.2 -> 13134.0 MiB, static_host_seats=replanned, graphs=none (no whole-step families), target=13134.0 MiB
L266  [ctl] expert pool 12782 -> 13134 MiB (controller slow dial, idle window)
```
随后 state lanes 8→7→6 自动收缩（每次释放 144 MiB credit）：
`[state-slot-major] manual shrink base=8->7 active=16->14 released=144.0 MiB`、
`base=7->6 active=14->12 released=144.0 MiB`；17:25:27 短请求 decode 128.4/132.8 tok/s 正常。
即：**启动 1 分钟内就因 352 MiB 的 headroom grow 触发了一次完整的 static-seat replan/30720
experts 重填**；若长期 idle free 回升，dial 会继续 13134→…（旧 live 为 12782→13180→14204）。

## 2. 显存内存账（live v1.4.8 / 8-state construction；单位 MiB）

已知/日志实测：
- `cap=24051`；`fixed=5399`（weights 2413 + workspace_graphs 2414 + state 571）+ EC pool
  12782（req 12800，规划 12782）+ KV payload min 20；规划 `reserve=5832`、`free_after=5832`。
- QSA stream 设备实际 **2071.9**（slots 340 + index 1320 + coarse 330 + 表/杂项 ≈82；planner
  未计价，注释明确“live outside the persistent KV/StateImage layout the startup planner prices”）。
  QSA 末尾一次 `cudaMemGetInfo` 采样：`free_after_mib=2701.1`（round14/15 为 3056–3092，
  差异来自运行基线）。
- QSA 采样点之后仍有持久分配（代码顺序：ProgramImpl ctor `decoder` 之后才映射 state pool；
  drafter 首次 draft 使用创建；staging arena 首次 prefill 创建）：
  - StateImage slot-major pool **1152**（16×75,497,472B = 16×72MiB；`[kv-plan] state_images=599130112`
    =8×74,891,264=571.4 MiB，只计价 8 张；与 loop T=2 `+8 image slot(s) for T=2` 的 pass 对
    一致，差 **~581 MiB** 未在 fixed 中）。
  - DFlash2 pack drafter **~519 MiB**：blob_ 405,410,816B（386.6 MiB）+ tmp_ 127,139,840B
    （121.2 MiB，bf16 codebook）+ rings/小缓冲 ~10 MiB（pack 文件 405,419,008B，81 tensors；
    `pack_drafter.cu:329/755/761/892`；`draft.cpp:346` 首次使用创建）。live 默认 CAL off 不代表
    drafter 不加载：DFlash2 常规 drafter 首次 draft 即加载。
  - tree16 scratch：live 默认 CAL off → 0（无 70MiB grant）；若开启 CAL/EV 则 tier-plan grant 70MiB
    （已计 fixed），运行时 `PackDrafter::ensure_tree16_scratch` 懒分配（d7≈52.8MiB）。
  - prefill host staging arena **232 MiB**（200 need + 32 slack，8 MiB 对齐；`expert_stream.cpp:4810-4994`；
    admission free≥capacity+978，首次 prefill 一次性分配后常驻）。`[stage] ... MiB/layer` 是每 40 次
    累计的拷贝流量，不是占用。
  - 还可能有 pack-graph/layer-graph capture、QSA tree scratch（small）、LMCache/state 设备
    staging、KV resident 等余量（round15 估 0.25–0.43 GiB；无逐项 free 采样日志）。
  以上 `2701.1 − (1152+519+232) = 798 MiB`，再叠加长会话 retained 设备副本等即跌破 850；state
  lanes 自动收缩每次 +144 MiB 会解释 live idle 时见到的 free ~1300–1650 波动。
- **长会话 retained caches ~2.25 GiB 的实测证据**（lead 摘录旧 live 17:17–17:20）：
  WDDM enter at free=0.0 → shrink 13180→11644→10107→8571（共释放 4609 MiB）+ 释放 retained
  context/prefix cache 之后 `release free=6858 MiB`；`6858 − 4609 = 2249 MiB` 只能是 retained
  context/prefix/checkpoint/StateImage/LMCache 设备副本在长 agent 会话中累积并最终被释放的部分。
  这 2249 MiB 不是 base 常驻，而是**长跑增长项**；它把 ~1300 的余量压到 0。
- 旧 live enter 时 pool=13180（17:15:46 已 +398）；QSA 16384→8192 压力缩容每次 enter 都排队；
  shrink 目标 `desired_free=high+128=1228`、`units=ceil((1228-free)/512)`：free=0 → 3×512=1536，
  恰好等于 13180−11644；之后 free 仍低再排下一次（13180→11644→10107→8571 = 3×1536 = 4609），
  对应 lead 记录的三次级联。

### 2.1 为什么 idle 时 free=0.0
1) base 常驻在 QSA 采样后仍被上表持久分配吃掉 ~1.9 GiB（live free_after 2701 → ~800 左右）；
2) 长 agent 会话（req#1–#4 87k→88k prompt，output 323/228/666，checkpoint/LMCache 复用）累积
   ~2.25 GiB retained context/prefix/checkpoint/LMCache 设备副本，idle 前未释放；
3) 控制器 pool headroom 在 idle free 回升时把 pool 从 12782 抬到 13180（+398）甚至 14204（+1422），
   每次还触发 vision-reclaim/static-seat 重排 + 30720 experts 重填；headroom 目标只盯裸
   [1200,1300]，未给这些可增长常驻项留 cushion。
三者叠加 free 跌到 0，WDDM enter 后旧逻辑又立即以 free=0 排 1536 MiB shrink + QSA 缩容，
每步触发完整 static replan/refill/repivot → 长停顿与 decode 25 tok/s（17:16:55/17:17:00
throughput 24.8/11.4 tok/s 是 prefill/idle 窗口，不是稳态 decode 能力；req#2 decodehost
5.3s/323 ≈61 tok/s、req#3 ≈65、req#4 ≈86）。

## 3. 本轮改动（最小修复）

### 3.1 `src/runtime/engine/engine_core.h`
1) `wddm_governor_enter`：保留 baseline 保存、pending growth 取消、非 loop 模式/并发降级不变；
   **不再立即调用 `wddm_governor_request_shrink` 与 `request_qsa_pressure_resize(true)`**；
   只置 `wddm_force_cache_drop_=true`。日志改为“先失效 retained loop prefix/checkpoint/
   StateImage/sidecar 缓存并刷新 free 样本；仅当新样本仍 <low 才 shrink/QSA pressure”。
2) `wddm_governor_tick`：
   - active 且 free<low 分支：仅当 `!wddm_force_cache_drop_`（drop 已完成）才调用
     `wddm_governor_request_shrink` + `request_qsa_pressure_resize`（使用
     `execution::wddm_shrink_allowed(...)`）；
   - inactive 分支：在累计 low_count 之前，若
     `wddm_early_cache_drop_due(free_mib, low, early_margin)` 且未置 drop，则置
     `wddm_force_cache_drop_=true` 并打印
     `[wddm-governor] early retained-cache drop requested: free=... < low=850 + margin=150
     (idle contract; no pressure entry yet)`。默认 margin=150 MiB；env
     `NINFER_WDDM_EARLY_DROP_MARGIN_MIB`（0 关闭，负/非法回退 default）。
3) `apply_pending_pool_resize`：当 `wddm_force_cache_drop_` 且无 pending pool shrink 时释放
   retained context；成功后除清标志外，新增 `refresh_device_free_sample_after_resize()` 刷新
   `wddm_free_mib_`、`wddm_low_count_=0`，打印
   `[wddm-governor] retained cache drop complete: free=... (low=... high=...);
   pressure shrink/QSA are gated on this fresh sample`。
4) 新增成员 `wddm_early_drop_margin_mib_ = 150.0`，在 `init_wddm_governor()` 解析 env。
5) 未改变：WDDM low/high/step/trigger/release 采样参数、pool floor、QSA pressure target、
   recovery 状态机（仍会恢复 baseline）、非 loop 模式/并发降级、idle contract 锁纪律。

### 3.2 `src/models/common/text_arch/execution/expert_path_control.h`
1) `PoolHeadroomPolicy` 新增 `reserve_mib`（默认 0 保持旧纯函数语义）；`trigger_mib() =
   high + hysteresis + reserve`；`plan_pool_headroom_growth` 的 `step = min(1024,
   free − high − reserve, ceiling − pool)`，即一次生长后至少保留 `high+reserve`（auto
   1300+384=1684 MiB）空闲，不再落到裸 1300。
2) 新增 `kDefaultPoolHeadroomReserveMib=384.0`、`pool_headroom_reserve_mib_from_env()`：
   env `NINFER_POOL_HEADROOM_RESERVE_MIB`，未设默认 384，`0` 恢复旧行为（A/B）。
   `pool_headroom_policy_for(mode, wddm_high_mib, reserve_mib=0.0)`（旧两参调用保持原行为）；
   `PolicyController::pool_headroom_policy()` 改用 from_env 的 reserve，因此 engine 两条
   headroom 路径（host-split slow_pool_step、worker slow_pool_headroom_step）和
   `try_active_expert_pool_headroom_growth`/parked resolve 全部生效。
   live 17:23 样本 1652.5 < trigger 1748 → 不 grow；free 1900 时 step=216 → target 12998，
   落点 free 1684。
3) 新增纯策略 helper（供 host 测试/engine 共用）：
   - `wddm_shrink_allowed(bool cache_drop_pending)`：drop 未完成时禁止 shrink/QSA；
   - `wddm_early_cache_drop_due(free, low, margin)`：`margin>0 && free>=0 && free < low+margin`。
4) Stable 不增长；Performance band/trigger 仍按原 1400–1500 + 32 等（reserve 同样适用）。
   QSA 控制器策略未触碰。

### 3.3 未改/未验证项（明确边界）
- 未改 `ffn.cpp`（tier-ssd 的 35B CLI 空指针修复在途）、tree16/draft、GDN replay。
- 未改 host-context 1/2 RAM 派生、19GB host arena 或 tools/console 环境（见 §5）。
- 未改静态座重排本身（pool resize 仍会 vision-reclaim/replan；本轮通过减少/避免错误 resize
  来消除级联，而不是重写 vision/static-seat 架构）。

## 4. 测试

- `cl /Zs`（与 build-win 同 flags，include/src/tests/third_party/CUDA 路径）：
  - `tests/core/test_controller_headroom.cpp` exit 0；
  - `src/runtime/engine/engine.cpp`（包含修改后的 `engine_core.h`）exit 0（仅既有 C4834 警告）。
- 独立纯策略测试（临时 TU 仅 include `expert_path_control.h`）：输出
  `task92 policy pure: ok`：校验 auto reserve384 trigger=1748、free 1652.5 不 grow、
  free 1900 → step216/target12998、at-trigger 1748 → step64、ceiling 12790 → 不 grow、
  reserve0 恢复 trigger1364、`wddm_shrink_allowed` 与 `wddm_early_cache_drop_due` 边界。
- `tests/core/test_controller_headroom.cpp` 新增 host 断言（本次未编译工程 target，因明确要求
  不做 MSVC 构建；lead 需 `ninja -C build-win ninfer_controller_headroom_test` 并运行）：
  - 文件开头 `_putenv_s("NINFER_POOL_HEADROOM_RESERVE_MIB","0")` 使既有 legacy 断言保持
    bare-band；新块用显式 reserve=384 校验上述数值与 WDDM helper 边界；之后 PolicyController
    块读 env=0 继续验证旧行为。
  - 注意：若 CI 单独运行其它使用默认 reserve 的 PolicyController 测试，默认 384 会生效（预期新行为）；
    A/B 可用 env=0。
- `git diff --check` exit 0。未跑 GPU、未 commit。

## 5. 默认影响与风险

- **free 更高/更稳**：默认 384 MiB reserve 后，pool headroom 只在 free≥1748 时才增长，且增长后
  保留 ≥1684 MiB free（相对用户 ~1300 要求是更高余量，不是降低目标）；EC pool 可能比旧版小
  0–1024 MiB，代价是 miss 稍增/长上下文性能需 GPU A/B 确认（旧 live 的 pool grow 本身每次都
  触发 2–5s 静态座重排/重填，且随后 free 被压到 0）。env=0 可复现旧行为做 A/B。
- **更早 drop retained caches**：free<1000 时在 idle contract 释放 retained loop/prefix/
  checkpoint/StateImage/sidecar 缓存；长期运行可把 ~2 GiB 还给 free。代价是下次请求 prefix
  cache 命中可能下降（cold recompute，TTFT 增加），这是既有 WDDM enter 已会发生的动作，只是
  提前到 free 尚安全时；live 稳态 free≈1300 不触发，不影响正常短/中请求。
- **enter 先 drop 后重采样**：free=0 的旧样本不再直接换算 1536 MiB shrink；如果 drop 后 free
  仍 <low，governor 仍会按新样本计算 shrink（并按既有 step/cooldown 执行），安全底线不变。
  recovery/baseline 状态机不变，QSA 压力缩容仍会在真实低 free 时执行。
- **host RAM**：本轮未改默认。17:23 live 实况 host free RAM 18.9 GB（64GB 总内存），
  host-context 24.3GB 是 lazy cap（ledger used 19.16GB，其中 19GB 是 pinned host expert
  arena），并非 24GB 已全部占用；私有提交 50.9GB 主要来自 19GB arena + CUDA/Windows/LMCache/
  media。若产品要求更大主机余量，后续可评估：NINFER_EXPERT_HOST_ARENA_MB 降低（19000→如
  16000/17000，会减少 host slots/冷专家覆盖）、或 host-context 派生公式保留显式 4–8GiB 余量/
  显式 --host-context-mib；均需 GPU/prefill A/B 与用户确认，不在本轮盲改。建议监控
  `[host-kv] extents/pinned` 与 `ledger ram used/cap`；旧 17:14 日志已覆盖，无法核对长跑
  pinned extents 实际增长量。

## 6. lead GPU 验证步骤（下一轮）

1. 构建 `ninfer-serve` 与 `ninfer_controller_headroom_test`；先跑 host 测试（含新增 task-92
   断言）。若需要旧行为对照，加 `NINFER_POOL_HEADROOM_RESERVE_MIB=0` 启动。
2. 长 agent 复现脚本（与 17:14 live 同参数）：cold 87,894 prompt（客户端可取消）→ 87,908 cold
   → 88,246 cache 99.6% → 88,628 cache 99.6% → 再 idle 观察 ≥2 分钟。监控：
   - 启动 idle：期望不再出现 `pool headroom up 12782 -> 13xxx (free~1652)` / `[vision-reclaim]
     static_host_seats=replanned`；pool 保持 12782（或 free≥1748 时才小步增长且落点 ≥1684）。
   - 长会话期间/结束后：`[wddm-governor] early retained-cache drop requested`（若 free<1000）→
     `retained cache drop complete: free=...`；期望 free 被拉回 >1000–2000，不出现 `enter
     free=0.0`、不出现 13180→11644→10107→8571 级联、不出现三次 vision-reclaim/30720 experts
     refill、不出现 17.7s recovery repivot；QSA 保持 16384/32768（或仅真实低 free 时缩到 8192）。
   - decode：短 greedy 42→128 期望 ~120–135 tok/s（对照 17:23 新 run 128.4/132.8）；长会话
     期间 decode 不受 prefill/idle 窗口影响时不应掉到 25 tok/s。
   - host：`ledger ram used/cap`、`host-kv extents/pinned`、Windows free RAM；A/B `env
     NINFER_POOL_HEADROOM_RESERVE_MIB=0` 与 `NINFER_WDDM_EARLY_DROP_MARGIN_MIB=0` 验证各项贡献。
3. 回归：round15/16 的短 greedy、冷/暖长 prompt（cache 命中）、并发 2 短请求、QSA 1-state 自动
   切换；确认 QSA host-tier 控制器策略/恢复、KV SSD 余量、~1300 free 目标未变。
4. 风险观察：384 MiB reserve 使 EC 增长更保守，若长上下文 decode/命中明显下降（>3–5%），
   可试 256/0 或仅保留 early-drop + drop-first 两项（分别用 env 对照）；若 prefix cold recompute
   代价过高，可调 `NINFER_WDDM_EARLY_DROP_MARGIN_MIB=50/0`。

## 7. 后续可选（不阻塞本轮）

- 给 `[mem-trace]` 增加 phase free 采样（engine ready/warmup/首次 drafter/tree/arena 后、请求
  前后），闭合 base 常驻账（round15 已建议；本轮无 GPU 日志验证故未加代码）。
- StateImage slot-major 第二 pass ~581 MiB：让 tier-plan 如实计入或按 loop T=2 需求懒映射
  （需 planner/loop owner + GPU 验证）。
- host RAM：给派生 host-context 增加显式 4–8GiB 系统余量（host_arena_budget/model_instance），
  或 console 暴露 NINFER_EXPERT_HOST_ARENA_MB/--host-context-mib 调优；需旧 live 长跑 pinned
  extents 日志复现后再定默认值。


## 追加修正（lead，用户质询后）

用户指出把 trigger 1364 MiB 改成 1748 MiB 改变了默认显存预留标准。确认：默认 `reserve_mib` 已改回
**0**（`kDefaultPoolHeadroomReserveMib = 0.0`），auto trigger 恢复为 **1364 MiB**，pool headroom
增长落点恢复为 **~1300 MiB**（[1200,1300] band 不变）；`NINFER_POOL_HEADROOM_RESERVE_MIB` 仅作为
opt-in（>0 时 trigger=high+hyst+reserve、落点 high+reserve）。task-92 的真正修复保留为：
wddm enter 先 drop retained caches 并刷新 free 再决定 shrink/QSA；free < low+150MiB 提前 drop；
pool 增长不再改变默认预留标准。此前报告中默认 384MiB/trigger 1748/落点 1684 的数值仅代表初版
（已撤回）。
