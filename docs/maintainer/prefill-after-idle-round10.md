# Round 10（task-76）：空闲后冷 prefill 2.3k vs 启动 3.68k 定因

日期：2027-01-01。release 基线：`perf-regress-2027-01-01`（v1.4.2，`61b435851` + docs `a5cab64b9`）。
现场：v1.4.2 二进制 `ninfer-serve.exe`（pid 82652，console 85776 干净 env），q4native 35B-A3B，
262K/C8，rk4v4，DFlash2 d12，streamed QSA，CUDA graph on，controller auto。

**结论先行：不是旧会话 env，不是 `[adaptive-seat-policy]` 日志本身，不是 hot-set 64-expert
swap，也不是 prefill merge gate。直接原因是 prefill host staging arena 在空闲后第一次冷
prefill 被 `budget denied`，且 `arena.refused` 是 thread_local 永久 sticky：此后整个进程的
冷 prefill 全部退回 host alias（mapped pinned host UVA 直接 PCIe 读 host-resident experts），
从 3.68k 掉到 2.28–2.35k tok/s（−36%）。**

空闲期间 state-slot-major 8→1 释放的 state slot 被 `state<->EC` 信用让专家池从 12782 涨到
13588 MiB（+806 MiB VRAM）；叠加小状态 QSA growth（slots 16384→32768，+340 MiB device；
window 32768→131072 是 +2040 MiB **pinned host**，不占 device free），以及 WDDM governor
在 free<850 时反复 shrink/recovery（最后一次把 static seat 从 13680 重排到 14040，使 staging
worst-case 每层需要从 200→208 MiB），把 prefill 时 free 压到 771 MiB，低于 staging 分配门槛
`208 + 978 = 1186 MiB` → 拒绝 + 永久 sticky。

> 本轮 lead 的隔离臂把"QSA 几何本身导致 prefill 慢"的假设修正为"**几何通过挤压 free VRAM
> 让 staging 被拒**"：armC（强制 32768/131072，staging 被拒）2.15k；armA 空闲后同样长成
> 32768/131072 但 staging 仍 active → 3.56k；armB（`NINFER_STATE_PROFILE_QSA=0`，staging
> active，4096/32768）2.51k。详见 §1.2。

---

## 1. 证据链

### 1.1 现场 console.log 时间线（`R:\infer-a3b-release-20261224-final7\console\console.log`）

启动/快速期（同一引擎）：

| 行号 | 内容 |
|---|---|
| L184 | `[qsa-tier-plan] mode=auto slots=16384 slots_source=explicit slots_mib=340.0 visible_need_blocks=65536 slots_cover_visible=0 window=32768 window_source=mode_cap window_mib=680.0 vram_budget_mib=3908.0 ... demand_expected=1` |
| L187 | `[qsa-stream] layers=10 blocks_per_row=65536 n_blocks=1048576 n_slots=16384 block_bytes=2176 ... slots_total_mib=340.0 index_total_mib=1320.0` |
| L189 | `index_planes leaf=device coarse=device`（v1.4.2 修复正常） |
| L191 | `host_tier window_blocks=32768..32768 pinned_window_mib=680.0..680.0 slot_table_mib=40.0 ... pinned_host_total_mib=720.0 window_mode=pinned` |
| L220–222 | `state<->EC dynamic eligible C=8 state=8/8 pool_baseline=12782.25`；`expert pool dial ceiling 12782 MiB (C8 true-8 reservation...)` |
| L246 | `[stage] prefill host staging arena on: 200 MiB`（全日志**唯一**一次 arena on；warmup 首次分配成功） |
| L658–691 | req#1（prompt 74,752）prefill **3.68k tok/s**，TTFT 21.0s；日志有连续 `[stage] prefill host staged: 78.2/157.1/.../163.3 MiB/layer, 136.3..289 host experts/layer` |
| L692–726 | req#2（prompt 72,105）prefill **3.68k tok/s**，TTFT 20.3s |
| L1582–1589 | req#3 短请求 decode 93.6；req#4 cache 74,746 (100.0%) TTFT 853ms decode 75.4 |
| L1592–1594 / L1892–1894 | `[hot-set] idle state transition applied: ... graphs=eager prefix_cache=preserved`（64 experts seat swap + repivot，seat 数不变） |

空闲期转换（01:35:31 探针结束后 → 09:2x）：

| 行号 | 内容 |
|---|---|
| L227…L2175 | `[state-profile] QSA state_lanes=8/7/6/5/4/3 band=construction(3..): geometry already at target slots=16384 window=32768 (no resize needed...)` |
| L220、L351、L645、L809、L1872、L2173、L2460、L2771 | `[state-slot-major] state<->EC credit: state=N/8 credit=N*144.0 MiB pool_ceiling=15999.5 baseline=12782.2`；`state 8→7→…→1` |
| L542 | `[ctl] pool headroom up 12782 -> 13400 MiB (free 1918.6, band [1200..1300], trigger 1364, step 618, ceiling 15999)` |
| L715 | `[ctl] pool headroom step accepted 12782 -> 13399 MiB (free 1264.6...)` |
| L2176 | `[ctl] pool headroom up 13399 -> 13588 MiB (free 1490.6, band [1200..1300], trigger 1364, step 190, ceiling 15999)` |
| L2458–2463 | `idle shrink base=3->2 ... released=144.0 MiB`；`[state-profile] QSA resize deferred: reason=settling state_lanes=2 band=small(1..2) target(slots=32768 window=131072)`；`[ctl] pool headroom hold on (reserved for pending profile growth)` |
| L3078–3086 | `pool headroom hold off`；`pool headroom step accepted 13399 -> 13588 MiB (free 1559.3...)`；`[wddm-governor] retained context/prefix cache released at idle before QSA geometry change (slots 16384 -> 32768, window 32768 -> 131072; retained checkpoint epoch invalidated, LMCache row records remain restorable)`；`[qsa-stream] runtime resize: slots 16384 -> 32768, window 32768-32768 -> 131072-131072 (layers=10)`；**`[state-profile] QSA small-state growth (C1/C2-equivalent) state_lanes=1 ... free_before=1559.3 MiB free_after=1219.3 MiB`**；`[ctl] pool headroom floor 0 -> 1400 MiB (state-profile QSA small-state...)` |
| L138262…、L138301–138311、… | WDDM governor 压力周期（共 4 轮 shrink/recovery）：`pressure baseline saved: pool=13588 MiB, QSA slots=32768 window=131072 ... static_host_seats=1`；`expert pool shrink requested 13588 -> 12564`；`[host] runtime static seats disabled -> dynamic placement fallback`；`[host] runtime static seats enabled from learned profile: 120 banks, dynamic_slots=31447`；`[pivot] streams=40 pool=16680 host=14040 uploads=16680`；recovery 恢复 `pool=13588, QSA slots=32768 window=131072` |

最后一次压力周期（紧邻 req#6 前）：

| 行号 | 内容 |
|---|---|
| L139623 | `pressure baseline saved: pool=13588 MiB, QSA slots=32768 window=131072 (enabled=1), static_host_seats=1` |
| L139624 | `enter free=713.1MiB < low=850MiB for 3 sample(s)` |
| L139625 | `expert_pool shrink requested 13588 -> 12564 MiB` |
| L139628–139632 | `retained context/prefix cache released at idle before graph/pool transition`；`static seats disabled -> dynamic placement fallback`；`[host] runtime static seats enabled from learned profile: 120 banks, dynamic_slots=31447`；`[pivot] streams=40 pool=16680 host=14040 uploads=16680 (12510.0 MB)` |
| L139653–139670 | release free=2058.2 ≥ high=1100 for 10 samples → recovery queued：pool 12564→13588、QSA slots 16384→32768、window 131072；`[host] runtime static seats disabled -> ...`；`static seats enabled ... 120 banks, dynamic_slots=31447`；`[pivot] streams=40 pool=16680 host=14040 uploads=0`；`[vision-reclaim] expert pool 12564.0 -> 13588.5 MiB, static_host_seats=replanned`；`recovery: expert pool 12564 -> 13588 ...`；`recovery: QSA host tier slots 16384 -> 32768, window 131072 -> 131072`；`pressure recovery complete: pool=13588 MiB, QSA slots=32768 window=131072, decode graphs=captured` |
| L139671–139672 | `[state-profile] QSA resumed after WDDM; dwell/cooldown 30000 ms`；`pool headroom floor 0 -> 1400 MiB` |

09:2x 第一次冷 prefill：

| 行号 | 内容 |
|---|---|
| L139673 | `09:26:14.346 INFO req#6 started | openai-chat non-stream | 1 message | max output 8 | thinking template default` |
| L139676 | `[stage] prefill host staged: 148.0 MiB/layer, 257.8 host experts/layer`（calls%40==0 的周期统计；之后下一层 ensure 失败） |
| **L139677** | **`[stage] prefill host staging budget denied: free VRAM 771 MiB below arena 208 MiB + reserve 978 MiB - staying on host alias`**（全日志仅此一条 budget denied） |
| L139697 | req#6（prompt 64,555）done：`prefill 2.34k tok/s`，TTFT 29.6s，cache 0 |
| L139709 | req#7（prompt 4,246，thinking high）done：`prefill 2.03k tok/s`，decode 83.4 |
| L139710–139716 | req#8 同 4,246 prompt，`cache 4,240 (99.9%, checkpoint) TTFT 166ms`，decode 50.0（cache 命中不走全 prefill，正常） |
| L141257 | req#9（prompt 72,120）done：`prefill 2.35k tok/s`，TTFT 31.3s |
| L141306 | req#10（prompt 75,612）done：`prefill 2.28k tok/s`，TTFT 38.5s，prepare 4.7s |

`/control/state` 09:2x：`qsa_slots=32768, qsa_window=131072, state_image_active_base_slots=1,
expert_pool=13588.5, free=1087.5 MiB, reserve=5693.88, qsa_slot_mib=680, wddm_governor
pool_restores=4 pool_shrinks=4 qsa_restores=4`。

### 1.2 Lead 隔离臂（同一 v1.4.2 二进制，干净 env，`.temp/perf/round10_idle/`）

| 臂 | 配置 | 启动/空闲后几何 | free | staging | prefill |
|---|---|---|---|---|---|
| armC `armC_geom32k_w131k` | `NINFER_QSA_STREAM_SLOTS=32768` + `NINFER_QSA_HOST_TIER_WINDOW=131072`（state lanes=8） | 32768/131072 | healthy 1275.1 → 检查时 **1004** | **budget denied**（L242：`free VRAM 1004 MiB below arena 200 MiB + reserve 978 MiB`） | req#1 41,733 prompt：**2.15k**（L272） |
| armA `armA_small2_default` | `NINFER_STATE_IMAGE_DEVICE_SLOTS=2`，state-profile 默认开 | 启动 4096/32768 → 空闲 60s 后 growth 到 32768/131072（L570–572：`free_before=2170.6 free_after=1877.6`） | idle 2307.7 → 1877.9 | **active**（L242 arena on 200 MiB；L611–L634 持续 `[stage] prefill host staged`） | fresh 64,718 prompt：**2.61k**（L295）；growth 后 61,011 prompt：**3.56k**（L638） |
| armB `armB_small2_noprofile` | `NINFER_STATE_IMAGE_DEVICE_SLOTS=2` + `NINFER_STATE_PROFILE_QSA=0` | 4096/32768 保持不变 | idle 2325.9 → 1568.3（L437 `pool headroom up 12782 -> 13806 MiB (free 2325.9)`） | **active**（L240 arena on；L796–L808 `[stage] prefill host staged: 156.4 ... 153.5 MiB/layer`） | fresh 74,380：**2.64k**（L292）；after_idle 60,321：**2.51k**（L814） |

关键推论：

1. **armA 空闲后 32768/131072 几何 + staging active = 3.56k**：几何本身不慢；小状态 QSA ladder
   相对 armA fresh（4096/32768，staging 也 active）2.61k 反而 **+36%**。ladder 是收益，不是 bug。
2. **armC 同样几何但 staging 被拒 = 2.15k**：armC 的慢是 staging 被拒（L242），不是 window
   131072 让 prefill 计算路径变慢。lead 原先"QSA 几何本身导致 33% 慢"应修正为"几何占用
   device free，使 staging 预算检查失败"。
3. **armB 禁用 state-profile = 2.51k**：默认关 `NINFER_STATE_PROFILE_QSA` 不能恢复 C1 prefill，
   只会保留小几何（4096/32768）下的 2.5k 慢；不建议作为最终修复。
4. **决定快慢的是 prefill 时 free 是否 ≥ staging 门槛**：console/armC `771/1004 <
   arena(200–208)+reserve(978)=1178–1186` → 拒；armA/B idle free `1877.9/1568.3`，扣掉
   prefill 工作区 ~270–320 后仍 ≥1250 → 通过。
5. **console 与 armA 的差距 ≈ EC growth**：armA idle post-growth free=1877.6（pool=12782.25）
   vs console idle 1087.5（pool=13588.5），差 ~790–806 MiB ≈ 专家池增长 805.75 MiB。
   console 启动后 state slot 释放（+1008 MiB）被 EC 增长吃掉 ~806 MiB，是最大的单一抢占项。

---

## 2. 机制与源码位置（release `perf-regress-2027-01-01`）

### 2.1 Prefill host staging：快路径、预算拒绝与永久 sticky

`src/models/common/text_arch/execution/expert_stream.cpp`：

- L4790–4812 `PrefillHostStageArena { device, capacity, tables_dev, tables_host, refused }`；
  `thread_local PrefillHostStageArena arena`（每线程一个，engine worker 线程长期存活）。
- L4814–4821 `prefill_stage_env_mib`；L4823–4833 `prefill_stage_note_limits`：
  - `NINFER_PREFILL_HOST_STAGE_BUDGET_MIB` 默认 **384**（进程级 staging cap）；
  - `NINFER_PREFILL_HOST_STAGE_RESERVE_MIB` 默认 **978**（注释：WDDM low band 850 + 128 margin；
    arena 分配后 free 不得低于此）。
- L4835–4847 `prefill_stage_refuse`：`budget-denied` 计入 observation 并打印
  `[stage] prefill host staging %s: %s - staying on host alias`。
- L4853–4943 `prefill_host_stage_ensure`：
  - L4855 `if (arena.refused) return false;`（**永久短路**）；
  - L4856–4865 当 `arena.device == nullptr || arena.capacity < need`：先 `cudaStreamSynchronize`
    → `cudaFree(arena.device)` → 把旧 arena 置空（**先销毁旧 arena，再检查新容量**）；
  - L4870–4873 `capacity = align8MiB(exact ? need : max(need+need/4, 64MiB))`；
  - L4880–4889 超 384 MiB budget → `arena.refused = true` + `budget denied`；
  - L4890–4901 `cudaMemGetInfo`；若 `free_bytes < capacity + reserve(978 MiB)` →
    **`arena.refused = true`** + `budget denied` 并 `return false`；
  - L4902–4910 `cudaMalloc` 失败 → `arena.refused = true`；
  - L4917 `[stage] prefill host staging arena on: %.0f MiB`（成功分配时打印）。
- L4947–4969 `stage_prefill_host_layer` 入口：`mode = getenv("NINFER_PREFILL_HOST_STAGE")`
  （空/0=off，auto=2，其他非 0=on）；L4966 检查 split/host/arena 基础；L4971–4972
  `auto& arena = prefill_host_stage_arena(); if (arena.refused) { return; }`（**不重试**）。
- L5044–5047 每层调 `prefill_host_stage_ensure(arena, max(total_bytes, worst_bytes), stream,
  exact_capacity=true)`：`total_bytes` = 本层实际路由到的 host-flagged experts 字节；
  `worst_bytes` = 本层**所有** host-flagged experts 字节（三个 run 合计）→ 决定 arena 容量。
- L5118–5137：成功后 `++calls`（thread_local 静态，跨请求累计），每 40 次打印
  `[stage] prefill host staged: %.1f MiB/layer, %.1f host experts/layer`（打印的是 routed
  `experts_staged`，不是 worst_bytes）。**因此 L139676 的打印只说明计数到 40，不代表 req#6
  全程 staging 工作**；紧随其后某层 `worst_bytes > 200` 触发重建 → L139677 拒绝。
- 语义：staging 把 routed host-flagged experts 用 `cudaMemcpyAsync` H2D 拷到 VRAM scratch，
  GEMM 在 VRAM 算（快）；拒绝/失败则 "staying on host alias" —— 直接按 mapped pinned host
  UVA 从 host 读 experts，走 PCIe，慢 ~35%。decode 不走 prefill staging；cache 命中请求也不走
  整段 prefill，所以短 decode（67–104 tok/s）与 req#8（TTFT 166 ms）正常。
- **sticky 后果**：req#6 mid-request 失败后 `arena.refused=true` 且旧 arena 已被释放；req#7、
  req#9、req#10 全部 host alias，直到进程重启。没有恢复路径，即使 free 后来回升。

### 2.2 空闲期 free VRAM 的三笔支出

1. **state-slot-major 8→1**（engine_core.h，L2458–2463、L2771）：每释放一个 state base slot
   `144 MiB`；8→1 共 7×144=1008 MiB。`state<->EC dynamic` 信用把 ceiling 从 default
   `12782` 抬高到 `15999`；`pool headroom` 随之增长 `12782→13400→13399→13588`（L542/L715/
   L2176/L3079），净吃掉 **+806 MiB** device VRAM。state 仍保留 1 个 slot（144 MiB）。
2. **state-profile small-state QSA growth**（engine_core.h::apply_state_profile_qsa_resize，
   L3363–3517）：`state_lanes=1` 进入 small band（`qsa_state_profile_target_for` →
   `qsa_state_profile_target`，controller_mode.h L409–433 / L495–512）。目标
   `slots=32768, window=131072`。实测 `free_before=1559.3 → free_after=1219.3`（−340 MiB
   device，对应 `[qsa-tier-plan] slots_mib 340→680`，356.5 MB；L3082/L3083）。
   `window 32768→131072` 增量是 **pinned host**：`pinned_window_mib 680→2720`（+2040 MiB），
   对应 `[qsa-tier-plan] window_mib 2720.0`；它减少 host pinned KV 预算（armC tier-plan
   `host_kv_grant=16601` vs 默认 `19535`，`qsa_window=2720/2720` vs `680/680`），**不占
   device free**。因此 window 不是 device-free 下降的原因；slot +340 MiB 是。
3. **WDDM governor 压力/recovery 循环**（engine_core.h，4 轮）：`free < low=850` 触发
   （最后一次 L139624 `enter free=713.1MiB < low=850MiB`）；保存的 baseline 是**已增长后的**
   `pool=13588, QSA slots=32768 window=131072`，shrink 到 pool 12564/slots 16384 后 recovery
   再恢复回 grown baseline（不是启动的 12782/16384/32768）。每轮会：
   - `retained context/prefix cache released at idle`（invalidates checkpoint epoch）；
   - release/re-capture decode graphs（`decode graphs=captured`）；
   - 关闭/重新打开 static seats，用 learned profile 重排 `120 banks, dynamic_slots=31447`，
     `[pivot] streams=40 pool=16680 host=14040`（启动/快速期为 `pool=17040 host=13680`）。
     host-flagged experts 从 13680→14040（+360），于是 staging 每层 `worst_bytes` 从
     **200 MiB → 208 MiB**（L139677 的 "arena 208 MiB"）。这是触发 req#6 重新分配 arena 的
     直接扳机：如果 arena 一直是启动时的 200 MiB 且 need≤200，ensure 直接返回 true，根本不会
     再做 free 检查（旧 arena 不会被释放）。
   - 循环结束后 idle free=1087.5，graphs captured；req#6 开始后 prefill 工作区/激活占用
     ~316 MiB（armC 同样观测 1275.1→1004 = 271 MiB），free 到 **771**。
4. **小状态 QSA 的 headroom precheck 不足**（核心缺陷）：
   `engine_core.h::state_profile_qsa_headroom`（L3143–3180）只要求
   `free >= delta(slots) + old_layer + (wddm_low + margin=100) = 340+34+950 ≈ 1324 MiB`。
   console `free=1559.3 ≥ 1324` → 允许 growth，落点 1219.3。它没有预留给 prefill staging：
   staging 需要 idle free ≥ `reserve 978 + arena 208 + first-chunk workspace ~320 ≈ 1506 MiB`
   （更保守按 staging budget 上限 384 则 ~1682）。growth 后 1219.3 已低于该值；随后的
   `[state-profile] QSA post-resize` 只检查 `post_free < wddm_low=850`（L3496–3502），1219
   不会告警。
   `qsa_state_profile_headroom_floor_mib` 默认 **1400**（controller_mode.h L449–457），也低于
   staging 所需 ~1500–1680；且 floor 仅在已经 at_target 的小状态期间生效（L3314–3316），
   对已分配好的 EC 池（13588）不能回收。

### 2.3 为什么 armC 的"几何本身慢"其实是 staging 被拒

- armC 启动 `free=1275.1`（idle state）→ 第一次 prefill 检查时 `free=1004`（扣掉 ~271 MiB
  prefill workspace）；检查 `1004 < 200 + 978 = 1178` → L242 `budget denied`。arena 从未分配，
  整段 41,733 prompt 走 host alias → 2.15k（L272）。
- 几何对 device free 的影响：slots 32768 vs 默认 16384 多 ~340 MiB（`slots_mib 680 vs 340`）；
  window 2720 MiB 是 host pin。armC `free 1004` 比默认启动（lead 报 ~1644）低 ~640 MiB，
  其中 slots 增长 ~340 MiB 是可精确归因部分，其他为 run/初始状态差异（state lanes=8 vs 默认
  01:34 的 active=3、graphs/workspace 等）。
- [qsa-tier] 路由行：console L241、armC L237 都是
  `[qsa-tier] route=demand width=13 batch=1 visible_blocks=0 union_bound=0 n_slots=... reason=window_not_covered`，
  每个进程只在启动处出现一次，**没有 per-prefill 路由切换证据**。因此不能把慢归因于
  direct/demand 分支翻转。真正差别是 staging active vs alias。
- lead 计划的拆解臂预测（用于验证）：
  - `32768/32768`（只放大 slots）：device free ≈ armC（~1004，window 是 host）→ staging 被拒
    → 仍 ~2.15k。
  - `16384/131072`（只放大 window）：slots 回 16384 释放 ~340 MiB → 检查 free ≈1344 ≥1178
    → staging active → 应恢复到 ~3.5–3.7k。
  - 若实测不符，再检查 host-pin 对 WDDM 共享段/主机内存回收的间接影响。

### 2.4 为什么 state-profile ladder 应该保留

- controller_mode.h L386–433：small band（state base slots 1..2）的 C1/C2-equivalent 目标：
  `effective_rows = state_base_slots(按 2) * loop_capacity`；`effective_blocks =
  min(n_blocks, effective_rows * blocks_per_row)`；`window = min(effective_blocks,
  qsa_host_tier_window_cap(mode, effective_blocks))`（auto/performance 下为 131072）；
  `slots = min(effective_blocks, 32768)`。
- 物理上：slots 是 device 侧 QSA KV slot 池（32768 slots × 2176 B × 10 layers = 680 MiB device
  池），window 是 pinned host 侧窗口（131072 blocks × 2176 B × 10 = 2720 MiB）。state=1/2 时
  active 表行少，C1/C2 等效表需要更大窗口/槽位以覆盖长 prompt 的工作集，避免 prefill 期间
  demand paging；构造期 C4/C8 的 16384/32768 是 QSA16K knee。
- armA 实测支持：staging active 下，armA fresh（4096/32768, state=2）2.61k → growth 后
  （32768/131072, state=1）3.56k；armB（profile off, 4096/32768, state=1）仅 2.51k。
  因此**不能通过关闭 state-profile 或限制 target 来"修复"**；应保证 growth 与 staging 的
  headroom 共存。

### 2.5 已排除项

- **旧 console env**：重启后的干净 console/engine（pid 82652）在空闲 8h 后仍复现；同一 v1.4.2
  二进制 armC 也复现，且可由 `NINFER_PREFILL_HOST_STAGE_RESERVE_MIB` / free 水平直接翻转。
- **`[adaptive-seat-policy]` 刷屏**：`model_instance.cpp::apply_adaptive_hot_set_state_machine`
  （release L4467–4730）在 idle 的每次 scheduling 调用打印，`static_benefit_known=false`，
  reason=`existing_static_benefit_unknown_keep_static`、`applied=static`，不改变布局；只是
  ~80 MB/139k 行的独立日志缺陷（建议节流/仅变化打印），不是慢 prefill 原因。它显示
  `complement_experts=13680→14040`，与 static-seat 重排一致，间接佐证 need 200→208。
- **hot-set idle state transition**（L1592–1594、L1892–1894）：换 64 个 experts + repivot，
  `graphs=eager prefix_cache=preserved`，不改变 QSA/EC/state lanes；非主因。
- **prefill merge throughput epoch reset**（`[ctl] prefill merge throughput: epoch reset (state
  active shrink)` / `(expert pool resize)` → `re-warmup (3 merged)`）：state shrink/pool resize
  后重置测量门，armA fresh 也出现 epoch reset 但 idle 后仍 3.56k；只影响 warmup 探测，
  不解释 36% 差距。
- **decode**：短 decode 67–104 tok/s 正常；staging 仅 prefill 路径。

---

## 3. 已落地修复（engine_core.h，task-76 写范围内）

文件：`src/runtime/engine/engine_core.h`（当前工作树相对 `perf-regress-2027-01-01` 仅此一处
差异；`src/core/controller_mode.h` 未改）。改动要点：

1. 引入 `#include "core/runtime_policy_observation.h"`。
2. 新增 `state_profile_qsa_prefill_keep_mib()`（成员函数）：
   - 仅当 `NINFER_PREFILL_HOST_STAGE` 非空且非 `"0"` 时生效（staging on/auto）；
   - `reserve` = `prefill_stage_observation().reserve_mib`，未初始化时读 env
     `NINFER_PREFILL_HOST_STAGE_RESERVE_MIB`，默认 **978 MiB**；
   - `budget` = observation 的 `budget_bytes >> 20`（进程级 cap），未初始化时读 env
     `NINFER_PREFILL_HOST_STAGE_BUDGET_MIB`，默认 **384 MiB**；若 budget=0（unbounded）则用
     `max(obs.arena_bytes, obs.peak_arena_bytes)>>20 + 32`；
   - `margin` = env `NINFER_STATE_PROFILE_QSA_PREFILL_MARGIN_MIB`，默认 **320 MiB**（首个
     prefill chunk 的 workspace/激活占用；来自 console 1087.5→771=316.5、armC
     1275.1→1004=271.1 两次观测）；
   - 返回 `reserve + budget + margin`，默认 **978+384+320 = 1682 MiB**。
3. `state_profile_qsa_headroom()`（L3143–3180）：
   `keep = max(wddm_low + device_margin(100) = 950, prefill_keep=1682) = 1682 MiB`；
   `need_device = delta(slots) + old_layer + keep`。
   - console 场景：`delta=340 + old_layer=34 + 1682 = 2056 MiB > free 1559.3` →
     **defer（DeviceHeadroom）**，不再把 free 拉到 1219；geometry 保持 16384/32768。
     日志新增 `staging_keep_mib=1682`：
     `[state-profile] QSA preflight refused: free=1559.3 MiB need_device=... need_host=...
     staging_keep_mib=1682 state_lanes=1 target(slots=32768 window=131072)`；5s 重试退避。
   - armA 场景：`free_before=2170.6 ≥ 2056` → **仍允许 growth** → 32768/131072，保持 3.56k。
4. `state_profile_qsa_headroom_floor_mib()`：当 staging 启用且操作员**未显式设置**
   `NINFER_STATE_PROFILE_QSA_HEADROOM_FLOOR_MIB` 时，floor 取
   `max(configured=1400, keep=1682) = 1682 MiB`；显式设置（含 `0`）仍按操作员值。
   效果：小状态 profile 激活时，EC 池的 `pool headroom` 增长不再把 free 吃到 1400 以下
   （`pool_headroom_policy` 的 band low 被抬高到 1682，high=low+width），给 prefill staging
   留出 `reserve + arena + workspace` 的余量。
5. 未改：`qsa_state_profile_target*/qsa_state_profile_target_for`（保持 C1/C2 ladder 收益）、
   window cap、WDDM governor、model_instance.cpp / decode.cpp / graphs.cpp /
   qsa_stream_runtime.cpp / expert_stream.cpp。

验证（host，无 GPU/无提交/无部署）：

- `g++ -std=c++20 -Wall -Wextra -fsyntax-only -I src -I include -I third_party -isystem
  "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\include"
  src/runtime/engine/engine.cpp` → exit 0（engine.cpp L15 直接 include engine_core.h）。
- `git diff --check -- src/runtime/engine/engine_core.h` → clean。
- `git diff --stat`：`src/runtime/engine/engine_core.h | 53 +++++++++++++++++++++++++++++---`
  （+50 −3，含上述注释/helper/floor/headroom/log）。

预期效果（待 lead GPU 验证）：

- 现场 console 场景（idle 后 state=1, pool 13588, free_before ~1559）：patch 后 growth 被
  defer，geometry 保持 construction 16384/32768；floor 提高阻止 EC 继续吃空闲内存；已有
  200 MiB arena（启动 warmup 分配，host seats 未再重排）继续生效 → 冷 prefill 应保持
  ~3.6–3.7k，而不是 2.3k。若之后 WDDM 重排让 need 208>200，因 idle free ~1559（≥1502）检查
  时扣掉 workspace 后 ~1243 ≥ 208+978=1186，仍能成功重建 arena。
- armA 场景（free_before 2170.6）：growth 仍应用，32768/131072 + floor 1682 → 3.56k 保留。

---

## 4. 建议的写范围外修复（expert_stream.cpp，需 lead 分派/授权）

本任务写范围只覆盖 engine_core.h / controller_mode.h / docs；以下是对根因更直接、建议一并
落地的加固（`expert_stream.cpp`，release 行号见 §2.1）：

1. **预算拒绝不要永久 sticky**：把 `prefill_host_stage_ensure` L4891–4901 的
   `cudaMemGetInfo free < capacity+reserve` 分支改为**不置 `arena.refused=true`**（只
   `prefill_stage_refuse("budget-denied", ...)` 并返回 false），并在 `PrefillHostStageArena`
   加 `next_retry_ms` 退避（如 `NINFER_PREFILL_HOST_STAGE_RETRY_MS`，默认 5000–30000，或每个
   新请求/新 prefill frontier 允许一次重试）；`stage_prefill_host_layer` L4972 相应改为
   "refused 且未到重试时间才 return"。`cudaMalloc` 失败/超 384 MiB budget 可保留 sticky。
2. **先确认负担得起再销毁旧 arena**：L4856–4865 当前先 `cudaFree` 旧 arena 再
   `cudaMemGetInfo`；改为先算 `want capacity` 并查询 free，只有
   `free >= want + reserve`（或 budget 允许）才 sync+free+malloc；否则保留旧 arena 返回 false
   （本层退回 alias，但其他层/后续请求仍可用旧 arena）。
3. **容量留 slack，吸收 static-seat 重排**：`exact_capacity=true` 时当前
   `capacity = align8(need)`；本例 200（启动 host=13680）在 WDDM 重排 host=14040 后 need
   变 208 → 触发重建。建议 `capacity = align8(max(need, need + 32 MiB))`（或在 384 MiB budget
   内 +12.5%），启动即分配 232 MiB，后续 208 不需重建 → 即使 free=771 也保持 staging active
   （现有 arena 不再触发 free 检查）。这是成本最低、对现场最直接的单点修复。
4. 若允许：把 staging 的最低 free 需求（reserve+budget+workspace）也纳入全局
   pool-headroom/state<->EC credit 增长守卫与 WDDM recovery 后的 free 汇报，避免任何路径
   在 `NINFER_PREFILL_HOST_STAGE=1` 场景把 idle free 降到 ~1500 以下。

不建议的"修复"：

- 默认关 `NINFER_STATE_PROFILE_QSA`：armB 表明 C1 小几何仍 2.51k，失去 armA 的 +36%；
  且 armB idle EC 仍会从 12782 涨到 13806（free 2325→1568），不解决 free 挤压。
- 把 small-state window 限回 32768：window 是 pinned host，不是 device free 下降原因，
  且可能损失 C1/C2 收益；armC 的慢已由 staging denial 解释。
- 仅调 WDDM governor/merge gate/adaptive-seat-policy：与 36% 差距无直接因果。
- 临时 env `NINFER_PREFILL_HOST_STAGE_RESERVE_MIB=700` 可降低门槛（1004≥900），能让 armC
  立即验证 staging 假设，但现场 free=771 仍低于 200+700=900 → 不能单独治好 live；需配合
  释放 free（EC 不涨/回收、降低 QSA slots 或关闭 profile）或上述 staging 修复。

---

## 5. 实验矩阵（GPU 由 lead 执行；建议按序）

所有臂：release v1.4.2 二进制、干净 env、同一 q4native 262K/C8 rk4v4 dflash2 场景；记录
`/control/state`（qsa_slots/qsa_window/state_base_slots/pool/free）与 serve.log 关键行
（`[stage] prefill host staging ...`、`[state-profile] QSA ...`、`[ctl] pool headroom ...`、
`req# done ... prefill ... tok/s`）。每个 prefill 前确保同一 cold prompt（cache 0）且无其他
请求；如需触发 idle 转换用 `NINFER_STATE_IMAGE_DEVICE_SLOTS=2` 快进（注意它会把启动
QSA 几何变成 4096/32768，与 console 的 16384/32768 不同，比较时需注明）。

### A. 先验证机制（现有二进制，无需 patch）

| # | env/操作 | 预测（若 staging 机制正确） | 观测重点 |
|---|---|---|---|
| A1 | armC 配置 + `NINFER_PREFILL_HOST_STAGE_RESERVE_MIB=700`（或 `=0`） | free 1004 ≥ 200+700=900 → arena 200 分配成功 → **~3.5–3.7k**（对照 armC 2.15k） | `[stage] arena on: 200 MiB` 出现、无 budget denied；`[qsa-tier] route` 不变 |
| A2 | `NINFER_QSA_STREAM_SLOTS=16384` + `NINFER_QSA_HOST_TIER_WINDOW=131072`（window-only） | slots 少 340 MiB → 检查 free ~1344 ≥1178 → staging active → ~3.5–3.7k | 验证 window 131072 本身不慢；注意 host_kv_grant 仍较低 |
| A3 | `NINFER_QSA_STREAM_SLOTS=32768` + `NINFER_QSA_HOST_TIER_WINDOW=32768`（slots-only） | device free ≈1004 → budget denied → ~2.15k（与 armC 同） | 区分 slots vs window：慢随 slots/device-free 而非 window |
| A4 | armC + `NINFER_PREFILL_HOST_STAGE=0` | 明确 host alias → ~2.1–2.3k（即使 free 高） | 量化 alias 路径 ~−35%，作为 A1 的负对照 |
| A5 | armA 配置，延长 idle（>2–5min）或 `NINFER_STATE_PROFILE_QSA_HEADROOM_FLOOR_MIB=0` 让 EC 池继续 `pool headroom up` 到 13806/更高，再 cold prefill | 当 idle free 降到 ~1200 以下、且 need 仍 200–208 → 某次 ensure 触发 budget denied（free < 1178/1186）→ 后续 prefill 掉到 ~2.3k | 直接复现 console 的 EC-growth 路径；观察 `[ctl] pool headroom` 与 `[stage] budget denied` 先后 |
| A6 | 现场式复现：默认启动（state 8→1 idle 4–8h）已有；或 `NINFER_STATE_IMAGE_DEVICE_SLOTS=2` + `NINFER_EXPERT_CACHE_MB=13588` 近似 pool 13588 的 idle free | idle free ≈1559 → growth 允许后 1219 → WDDM 压到 <850 → 重排 static seats（need 208）→ 首次 prefill 检查 ~771 <1186 → 拒绝 → 2.3k | 复现链完整；但 8h/WDDM 4 轮较慢，可先用 A1/A3/A5 |

### B. 验证 patch（把 engine_core.h 改动 build 进新二进制）

| # | 配置 | 预测（patch 后） | 关键日志/断言 |
|---|---|---|---|
| B1 | armA 配置（`NINFER_STATE_IMAGE_DEVICE_SLOTS=2`，默认 profile） | free_before 2170.6 ≥ 2056 → growth 仍应用为 32768/131072；floor 1682；prefill **~3.56k**（不倒退） | growth 日志 `free_before=2170.6 free_after=1877.6`；floor 日志 `0 -> 1682 MiB`；无 budget denied |
| B2 | A6 式现场复现（console 同参，或 armA + pool 13588，free_before ~1559） | `state-profile QSA preflight refused: free=~1559 need_device=~2056 staging_keep_mib=1682` → growth defer，geometry 保持 16384/32768；floor 1682 阻止 EC 继续涨；后续 cold prefill staging active → **~3.6–3.7k**（对照旧二进制 2.3k） | 无 `[stage] budget denied`；有 `[stage] prefill host staged` 连续行；`state_profile_qsa_headroom_floor` 生效；`QSA state_lanes=1 ... geometry already at target slots=16384 window=32768`（若 growth 被 defer） |
| B3 | B2 + `NINFER_STATE_PROFILE_QSA=0` | 仅作为对照：profile off → 几何 16384/32768（若启动 state=8）或 4096/32768（armA 快进）；预期 B2 不差于 B3 且小状态长上下文时 B2 可能更好 | 比较 prefill/TTFT；确认 growth 是可选而非必需 |
| B4 | B2 + `NINFER_STATE_PROFILE_QSA_PREFILL_MARGIN_MIB=0` 或 `NINFER_STATE_PROFILE_QSA_HEADROOM_FLOOR_MIB=0` | 放宽 headroom 守卫 → 复现 growth 放行/EC 增长 → 应重现慢（反证 patch 生效）；恢复默认 → 快 | 负对照，确认新 env/floor 生效 |

### C. 观测与判定

- `GET /control/state` 的 prefill stage observation（`env_mode/status/arena_bytes/
  peak_arena_bytes/refused/budget_denied`；见 serve/control.cpp 使用
  `prefill_stage_observation()`）与 `/control/state` 的 runtime 字段
  （qsa_slots/qsa_window/pool/free/state_base_slots）。
- serve.log grep：`\[stage\] prefill host staging`、`\[stage\] prefill host staged`、
  `\[state-profile\] QSA (preflight refused|small-state growth|resize deferred)`、
  `\[ctl\] pool headroom`、`req#\d+ done .*prefill`。
- 判定标准：快 prefill（~3.5–3.7k）⇒ staging active 且 free≥threshold；若 prefill 慢且
  出现 budget denied → host alias；若 prefill 慢但 staging active → 检查 QSA slots 是否
  ≥16384（4096 会 ~2.5k）与 state lanes。

---

## 6. 残余风险 / 未验证点

1. **Patch 未在 GPU 实机验证**：预期 B1/B2 需 lead 编译 + 跑臂确认；尤其"geometry 保持
   16384/32768（state=1）时 prefill 是否仍 ≥3.5k"未直接测过（console 启动 state≈3/16384 时
   3.68k、armA growth 32768/131072 时 3.56k 是现有最接近证据）。若 B2 仅 ~2.5–3.0k，需要
   进一步实测 state=1 + 16384/32768 + staging active，再决定是否保留 growth（改为在 headroom
   足够时再允许）。
2. **EC 池已过量时 floor 不能回收**：若在进入 small band 之前 EC 已把 idle free 吃到
   <~1500（如更早的 state shrink/其他工作负载），本 patch 的 floor 只阻止继续增长，不能
   shrink EC；此时仍需 `expert_stream.cpp` 的 keep-old/retry/slack 或允许 WDDM/headroom 回收
   EC。现场 console idle free 推算 ~1559（未 growth 时）≥1502，因此 patch 预期有效。
3. **320 MiB workspace margin 是两次实测（316.5/271.1）的中上界**；更大 prefill chunk、
   其他模型/多请求并发可能更高。已暴露 `NINFER_STATE_PROFILE_QSA_PREFILL_MARGIN_MIB` 可调；
   默认取 320 偏保守。
4. **384 MiB budget 作为 arena 预留**：这是 staging 进程级 cap（默认 384），不是每次
   arena 实际值（现场 200–208）；用它做 growth/floor 的 headroom 更保守（1682 vs 实际
   1506），会延迟 growth 直到 free_before≥2056。armA（2170.6）仍通过；更紧的场景可能因此
   放弃 growth（保持 construction 几何），属于以吞吐换稳定的保守取舍，可在 B2/B3 量化。
5. **显式 env 优先**：若操作员显式设 `NINFER_STATE_PROFILE_QSA_HEADROOM_FLOOR_MIB=1400`，
   patch 不会覆盖（保持操作员语义）；需要文档/console 提示更新默认。
6. **静态 seat 重排仍可能让 need 超过 200**：若没有 slack 修复（§4.3），need 208 仍会触发
   重建；patch 保证 idle free≥1682 时重建可通过，但如果 grow 已 defer、free 仅 ~1559 且
   WDDM 仍重排 → 检查时 ~1243 ≥1186 仍通过。极端情况下若 free 再低，建议一起落地 slack。
7. **`[adaptive-seat-policy]` 日志刷屏**（约 80 MB/139k 行）仍存在，本任务未改；建议另开
   小任务：仅在策略/布局实际变化时打印或按时间/样本数限频（它本身会拖慢日志/占用磁盘）。
8. 未提交、未部署、未跑 GPU；仅修改 `src/runtime/engine/engine_core.h` 并新增本文件。
   工作树在 `H:\repo-current`（sm75-2080ti checkout，但 engine_core.h 修改前与
   `perf-regress-2027-01-01` 完全一致；controller_mode.h 已是 perf 分支内容、本次未动）。
   lead 如需应用到 release 分支，直接取 `git diff -- src/runtime/engine/engine_core.h` 即可。

---

## 7. 一句话总结

空闲后冷 prefill 变慢的根因不是 QSA 几何本身，而是**空闲期 state-slot 释放被专家池增长
（12782→13588 MiB）和小状态 QSA slot 增长（+340 MiB）占用，叠加 WDDM static-seat 重排使
staging worst-case 200→208 MiB**，在第一次冷 prefill 时 free=771 MiB 低于
`arena 208 + reserve 978 = 1186 MiB`，`prefill_host_stage_ensure` 预算拒绝并把
`arena.refused` 永久置 true，之后全部冷 prefill 退回 host alias（3.68k→2.28–2.35k）。
修复方向：保留小状态 QSA ladder 的收益，但让它的 headroom preflight/floor 预留
prefill staging 合同（reserve+budget+workspace，默认 1682 MiB；已改 engine_core.h），
并建议 expert_stream.cpp 的 staging arena 改为可重试/先分配后释放/容量留 slack。
