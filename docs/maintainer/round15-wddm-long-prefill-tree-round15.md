# Round 15 / task-91：长 prompt Tree-16 EV 的 WDDM 低点（708.9 / 840.2 MiB）根因核实与缓解评估

工作树：`H:\TeleAgentWorks\perf-regress`（HEAD `4f27316ee`，未 commit）。日志来自
`H:\repo-current\.temp\perf\runs_round14_verify\{ev_d7,ev_d12,evtrim_d7,evtrim_d12}\serve.log`
以及 `runs_round10*` / `runs_round11_ev` / `runs_round13_c1` / `runs_round14_verify3` 的对照日志。
本轮**未改源码、未跑 GPU、未做 MSVC 构建、未 commit**。

## 0. 结论（先给答案）

1. **不改码**。没有充分且低风险的证据支持改默认显存预留 / WDDM 阈值 / prefill staging /
   QSA host-tier 策略；维持现状：默认 `low=850 MiB`、`high=1100 MiB`、启动 band `[1200,1300]`、
   `NINFER_PREFILL_HOST_STAGE_RESERVE_MIB=978`、KV SSD 余量与 QSA 控制器策略全部不变，
   由 WDDM governor 按既有 idle contract 安全处理（保存 baseline、shrink 请求、QSA pressure
   resize、retained cache 失效、release 后恢复）。
2. **709–840 MiB 不是 Tree-16 scratch，也不是长 prefill 的 162 MiB/layer staging 或 2.1 GB
   pivot upload 造成的瞬时分配**。它是 *启动后期一次性/常驻分配完成后的稳态基线余量* 偏低：
   在 QSA stream 的 `free_after_mib` 采样点（`ev_d7 3092.4` / `ev_d12 3056.4`）之后，代码
   还会实际分配/常驻约 **1.95 GiB**：
   - StateImage slot-major pool **1152 MiB**（16 slots × 75,497,472 B = 1,207,959,552 B）；
     而 `[tier-plan] fixed state=571` 只按 8 张 StateImage（8×74,891,264 = 599,130,112 B = 571.4 MiB）
     计价，**少计约 581 MiB**（与 loop T=2 capacity 的 pass 对 / `state slots: +8 image slot(s)`
     一致；是否本应由 state↔EC 动态额度承担需 planner/loop owner 确认）。
   - DFlash2 pack-native drafter 首次使用加载：`blob_` 405,410,816 B（386.6 MiB）+ `tmp_`
     127,139,840 B（121.2 MiB）+ 每序列 K/V rings/激活约 10 MiB ⇒ **约 519 MiB**（pack 文件
     405,419,008 B，81 个 tensor，index 8180 B；两项 codebook 是最大 tensor 127,139,840 B）。
   - Tree-16 scratch：`[tier-plan]` 已把 **70 MiB（74,096,640 B，C8×16 上限）计入 fixed
     workspace 并 grant**（band intact）；运行时由 `PackDrafter::ensure_tree16_scratch` 在首个
     active tree 轮懒 `cudaMalloc`，d7（width 8）实际约 **52.8 MiB**、d12（width 13）约
     **53.2 MiB**（`lanes=8`、`copies=3`；公式见 `tree16_state.h`），之后宽度不变则复用，仅在
     total 增大时 free+malloc。它已在启动 grant 账户里，**不是长 prompt 的额外分配**；本 run
     的 9,963-token prompt 已回退 chain，根本未使用它。
   - Prefill host staging arena：首次 prefill 时一次性懒分配 **232 MiB**（200 MiB need + 32 MiB
     slack，8 MiB 对齐；admission `free >= capacity + 978` ⇒ 当时至少需 free≥1210 MiB，已满足）。
     `[stage] prefill host staged: 78.6/162.4/156.5 MiB/layer, 136.9/283.0/272.7 host experts/layer`
     是**每 40 次调用累计字节/专家数再除以 40 的平均拷贝流量**（不是占用；每层只复用同一块 232 MiB
     arena），不是 162.4×40 的显存分配。
   - 剩余约 **0.25–0.43 GiB**（ev_d7 约 0.42 GiB、ev_d12 约 0.25 GiB）为未被逐项计量的运行期小项：
     pack-graph/layer-graph 捕获内存、QSA tree16 scratch（~2 MiB 级）、LMCache/checkpoint 设备
     staging/replica、loop adapter buffer、KV resident pages 等，以及运行间基线差（本轮四臂
     `free_after_mib` 3056.4–3180.4，差 124 MiB；同几何历史臂 3056–3593，差 ~537 MiB）。
     当前日志没有 engine-ready/请求边界的 free 采样，无法把这部分再逐字节闭合；建议下一轮加
     诊断采样（见 §6），不改变行为。
   按此账本，`free_after` 锚点 3092.4 −（1152 + 519 + ~53 + 232）≈ 1136 MiB，再减上述 0.25–0.43 GiB
   余量正好落到 WDDM 观测的 **708.9–840.2 MiB**；这也解释了为何同脚本的非 Tree/eager 臂出现同样的
   低点（见 §3 表）。
3. **ev_d7 的 708.9 发生在 req#6 冷 9,963-token prefill 期间；ev_d12 的 840.2 不在长 prompt**，
   而在 req#4 短 prompt（42 tokens，output 128）的 Tree-16 EV d12 decode 尾段（该请求有 29 行
   `[tree16] rows=12 ... trim=13 ... ev=8`）。ev_d12 的 req#6 长 prompt 是 9,957/9,963（99.9%）
   LMCache/checkpoint 命中，engine-wall 254 ms，无冷 prefill、无 `[stage]` 行、无 enter。因此
   “708.9/840.2 都是长 prompt prefill 造成”的前提不成立。
4. **evtrim_d7/d12 未触发 enter 是缓存命中混淆**：两臂的 req#6 长 prompt 同样是 9,957/9,963
   （99.9%，checkpoint）命中（`[lmcache] fetch 0 KV + 142005296 state bytes`、`v2 restore`、
   `header: 77 chunks -> 156 pages`），没有冷 prefill；且两臂 `free_after` 比未 trim 臂高
   60–124 MiB（3180.4/3116.4 vs 3092.4/3056.4），稳态余量可能刚好在 850 上方。**不能用这两臂
   断言 trim 消除了长 prompt 压力**，需要清缓存后的冷跑对照（§6）。
5. **`[pivot] uploads=2903 (2177.2 MB)` 不新增显存**：它发生在 req#6 的 WDDM enter 之后
   （prefill→decode handoff，`expert_stream.cpp:4703`），是把 2903 个专家（×768 KiB≈2.1 GB）
   重新拷贝进**启动时已分配的 12782 MiB EC pool**。启动 pivot 本身就是 `uploads=17040 (12780.0 MB)`
   （L199），此后几乎每个请求都有 0.4–4.7 GB 的 `[pivot] uploads=...` 行；总数接近 free 差值只是
   巧合（2177.2 MB = 2076.4 MiB）。
6. WDDM governor 的处理是安全的、且仅在 idle 生效：两条 enter 日志对应的 shrink 请求分别为
   `12782 -> 11758`（ev_d7，2×512 MiB）和 `12782 -> 12270`（ev_d12，1×512 MiB），计算与
   `engine_core.h:8053-8104` 的 `desired_free=high+128=1228 MiB`、`units=ceil(deficit/512)` 完全吻合；
   两臂都在请求结束后出现 `[resize] expert pool accepted:`（ev_d7 L1786、ev_d12 L1660）再执行
   retained cache 释放，没有 error、异常或吞吐崩塌（ev_d7 req#6 prefill 3.32k tok/s、decode 120.5；
   ev_d12 req#4 decode 104.9 tok/s）。

## 1. ev_d7：708.9 MiB 事件的精确位置与上下文

- 几何：`[tier-plan] mode=auto | vram: cap=24051 fixed=5469 (weights=2413 workspace_graphs=2484
  state=571 other=0) avail=18581 band=[1200,1300] wddm=[850,1100] reserve=5761 kv_req=20
  ec_req=12800 ec_grant=12800 used=18289 free_after=5761`（L136）；`tree16 scratch requested=70
  granted=70 (fixed workspace includes it; free_after=5761, band intact)`（L133）。
- QSA stream 采样：`[qsa-stream] streamed_device_mib=2071.9 free_after_mib=3092.4`（L189）。
  该 `free_after` 是 `QsaStreamRuntime` 构造末尾的一次 `cudaMemGetInfo`（`qsa_stream_runtime.cpp:839`），
  它发生在 `ProgramImpl` 构造的 `decoder` 创建阶段（`program_impl.cpp:297`），**早于**
  state-slot-major VMM arena 的映射（`program_impl.cpp:487-497`，日志 L190 在 L189 之后）、
  drafter 首次加载（L233）和 prefill staging arena（L243）。
- req#6（L1623 `13:41:23.674 req#6 started`，L1638 `13:41:26.974 req#6 done`）：
  `prompt 9,963 / output 8 / cache 0 (0.0%) / TTFT 3.2s / total 3.3s / engine-wall 3.1s /
  prefill 3.32k tok/s / decode 120.5 tok/s`。
  事件顺序（同一日志）：
  - L1627 `[stage] prefill host staged: 78.6 MiB/layer, 136.9 host experts/layer`
  - L1628 `[stage] prefill host staged: 162.4 MiB/layer, 283.0 host experts/layer`
  - L1629 `[wddm-governor] pressure baseline saved: pool=12782 MiB, QSA slots=16384 window=32768, static_host_seats=1`
  - L1630 `[wddm-governor] enter free=708.9MiB < low=850MiB for 3 sample(s) ...`
  - L1631 `[wddm-governor] expert_pool shrink requested 12782 -> 11758 MiB ...`
  - L1632 `[stage] prefill host staged: 156.5 MiB/layer, 272.7 host experts/layer`
  - L1633 `[host-kv] extents=1 pinned=64 MiB budget=22216 MiB lazy=on`
  - L1634 `[lmcache] publish covers 9957 of 9963 token(s) (77 of 78 chunk(s)) + the 101-token tail`
  - L1635 `[pivot] streams=40 pool=17040 host=13680 uploads=2903 (2177.2 MB) ... total=65.1 ms`
  - L1636/L1637 `[tree16] host egress flag rows=1 flag=0`；L1638 done。
- req#6 期间**没有任何 `[tree16] rows=` 行**（前面 req#2–#5 的短 prompt 才有 rows=7/8/…、accept、
  observe、pending fold）；长 prompt 只有末尾的 host egress flag=0。与 code gate 一致：
  Tree-16 QSA dense subset 要求 `base_host[b] + live_host[b] <= 4*selection_blocks`（`qsa_layer.cpp:551-557`
  的 `qsa_tree16_dense_subset_visible_limit`；默认 selection_blocks 下上限 2048），9,963 远超，
  `draft.cpp:2348-2355` 的 `qsa_subset_ok` 为 false，proposal/verify 走 chain 回退。因此
  **长 prompt 既没有 tree scratch 的额外分配/增长，也没有 tree verifier 的显存压力**。
- 长时间低样本：WDDM tick 每 200 ms 采样一次 `cudaMemGetInfo`（`engine_core.h:8280`），连续
  3 个低样本才 enter；req#6 的 engine-wall 3.1 s 足以连续采到 3 个；而 req#2–#5 的短请求
  engine-wall 只有 0.29–0.35 s（`total` 含客户端等待/队列 1.7–1.8 s），不一定凑满 3 个连续低样本。
  这解释了“为什么 ev_d7 是长 prompt 才看到 enter”，但低水位本身来自 §2 的稳态账本，而不是
  prefill 的瞬时分配。

## 2. 为什么 QSA `free_after` 不能直接代表运行期 free：逐项账本

`[tier-plan] free_after=5761` 是规划值：`cap=24051 − fixed 5469 − EC 12782 − KV payload 20`（四舍五入）。
QSA streamed device **2071.9 MiB 是显式在 persistent KV/StateImage 布局之外、启动 planner 未计价的**
（`qsa_stream_runtime.cpp` 的注释："QSA streamed allocations live outside the persistent KV/StateImage
layout the startup planner prices"）。所以规划 free 5761 → QSA stream 后实测 3092.4 已下降 2669 MiB
（其中 2071.9 是 QSA；余下 ~597 MiB 为未逐项打印的 persistent/CUDA driver/运行基线差；本轮四臂
同几何 `free_after` 就有 124 MiB 波动，历史同几何臂 3056–3593 波动 ~537 MiB，故不宜把 ~597 硬归因）。
随后发生的持久分配（代码顺序 + 日志行号均可核对）：

| 项目 | 实际大小 | 证据 / 代码 | 备注 |
|---|---:|---|---|
| StateImage slot-major pool | **1152.0 MiB**（16×75,497,472 B） | `[state-slot-major] pool max_slots=16 active_slots=16 slot_bytes=75497472 reserved=1152.0 mapped=1152.0`（ev_d7 L190）；`program_impl.cpp:487-497`；`[loop] state slots: +8 image slot(s) for T=2` | tier-plan `fixed state=571`（`kv-plan state_images=599130112`=8×74,891,264=571.4 MiB）只计 8 张；**差额 ~581 MiB 未在 fixed 中** |
| DFlash2 pack drafter | **~519 MiB**（`blob_` 386.6 + `tmp_` 121.2 + rings/act ~10） | pack 文件 405,419,008 B，index 8180 B，81 tensors，`total=405,410,816`，max tensor=127,139,840（两个 bf16 `candidate_selector.*_codebook`）；`pack_drafter.cu:329/755/761/892`；`draft.cpp:346` 注明首次使用创建 | logs L233 `[dflash2] pack-native drafter ...`；K/V rings 每 seq ~10 MiB，并发 lane 才会多分配（ev_d7 req#7/8 才出现 seq=1 capture） |
| Tree-16 scratch | **~52.8 MiB**（d7 width8；上限 70.66 MiB / grant 70 MiB） | `pack_drafter.cu:1499-1534` 的 `ensure_tree16_scratch` 懒 `cudaMalloc`，宽度不变复用；`tree16_state.h` 的 C8×16=74,096,640 B；`draft.cpp:2361`；`model_instance.cpp:8587-8615` grant 进 fixed workspace | d12 width13 ≈ 53.2 MiB；已计入 fixed workspace 账户，本 run 长 prompt 走 chain 不使用 |
| Prefill host staging arena | **232 MiB**（200+32 slack） | `expert_stream.cpp:4810-4849`（reserve 978、slack 32）、`:4994` arena on、`:5210` 每 40 次统计；`prefill_staging_policy.h` | 首次 prefill 一次性分配；req#6 的 162.4 MiB/layer 是流量/40 平均；req#6 未再打印 arena on（无 realloc） |
| 余量：pack/layer graph capture、QSA tree scratch、LMCache/state staging、loop buffer、KV resident、基线差 | **~0.25–0.43 GiB** | 日志无逐项 free 采样；pack-graph 捕获见 ev_d7 L236/L1674（`[pack-graph] captured seq=0/1 rows=8`）；主 decode graph 被 skip（L171） | 需下一轮增加 free 采样诊断才能闭合；不影响“非 tree/非 staging/非 pivot 分配”的结论 |

**合计**：1152 + 519 + ~53 + 232 ≈ **1956 MiB**；`3092.4 − 1956 ≈ 1136 MiB`，再减余量
0.25–0.43 GiB 即 708.9–840.2 MiB 的观测区间。

对照 ev_d12：`[qsa-stream] free_after_mib=3056.4`（L189），同样固定的 state pool 1152 / drafter
~519 / tree scratch ~53 / stage arena 232（L243），加余量 ~0.25 GiB，稳态 ≈ 840 MiB，与 req#4
观测 840.2 一致。round10 eager（无 Finish graph、无 Tree-16 EV）`free_after=3177.0`、stage arena
200 MiB、同 state pool/drafter，稳态 ≈ 800 MiB，与 801.3/815.9 一致；round10b v_eager_default
`3070.0` → 727.5 亦同。说明这是**该 8-state / EC12782 / QSA16K 配置的稳态基线问题**，与
Tree-16 EV / trim / 长 prompt 无关。

## 3. 非 Tree / 非 prefill 臂同样出现 700–840 MiB 低点

| run / arm | 配置（摘要） | `[qsa-stream] free_after` | WDDM enter（首次/后续） | 备注 |
|---|---|---:|---|---|
| round14 verify `ev_d7` | C8, EC12782, QSA 16384/32768, fixed 5469 | 3092.4 | 708.9（req#6 冷 9,963 长 prompt） | 本任务主事件 |
| round14 verify `ev_d12` | 同前，fixed 5537 | 3056.4 | 840.2（req#4 短 prompt Tree-16 EV d12） | 29 行 `[tree16] rows=12 ... trim=13 ev=8`；req#6 cache hit 9957/9963 |
| round14 verify `evtrim_d7` | 同前 | 3180.4 | **无 enter** | req#6 cache hit 9957/9963，无冷 prefill |
| round14 verify `evtrim_d12` | 同前 | 3116.4 | **无 enter** | req#6 cache hit 9957/9963，无冷 prefill |
| round10 `eager_default`（无 Tree-16 EV、spec_finish=None、graph_captured=None） | C8, fixed 5537, workspace_graphs 2552 | 3177.0 | 801.3（req#3 附近，短 prompt 后）、815.9（req#5 64k cache-hit） | 同脚本同样低点 |
| round10b `v_eager_default` | 同上 | 3070.0 | 727.5（req#2，prompt 42→128） | 无 tree |
| round10b `v_d7_tree_on` | 同上 | 3122.6 | 838.1、834.5 | short 与 long 都有 |
| round11 ev `ev_d12` | C8, fixed 5537 | 3326.7 | 794.3 | |
| round14 verify3 `ev_d12` | C8, fixed 5537 | 3138.3 | 838.2 | 838 量级复现 |
| sink `sink0_d12` / `sink1_d12` | 同 8-state 配置 | — | 814.3 / 810.0 | |

结论：低点值域（709–840）与“有无 tree、是否长 prefill、是否 trim”无单调关系；8-state 配置下
稳态 free 本来就在 0.7–0.9 GiB，WDDM 只是在活跃请求期间采到它。

## 4. WDDM governor 的计算与 idle 合同（无需改动）

- 规则：`init enabled=1 low=850MiB high=1100MiB sample=200ms trigger=3 release=10 step=512MiB
  pool_floor=1024MiB`（ev_d7 L222）；enter = 连续 3 个 200 ms 采样 free < 850（`engine_core.h:8280-8300`）。
- shrink 目标（`engine_core.h:8053-8104`）：`desired_free = high + 128 = 1228 MiB`；
  `units = ceil((desired_free − free)/512)`；`target = floor(max(floor, cap − units*512))`。
  - ev_d7：deficit = 1228 − 708.9 = 519.1 → units=2 → `12782 − 1024 = 11758`（日志一致）。
  - ev_d12：deficit = 1228 − 840.2 = 387.8 → units=1 → `12782 − 512 = 12270`（日志一致）。
- enter 同时 `wddm_force_cache_drop_=true`（下一 idle 失效 retained loop prefix/checkpoint/
  StateImage/sidecar）、`request_qsa_pressure_resize(true)`（QSA slots 16384→8192 压力目标）。
- 两臂的 shrink 都在请求全部结束后才由 idle contract 应用：ev_d7 `[resize] expert pool accepted:`
  L1786，ev_d12 L1660；随后 `[wddm-governor] retained context/prefix cache released at idle ...`。
  round10/14-verify3 日志可见 release→recovery（pool 12270→12782、QSA 8192→16384）的完整闭环。
- 无错误/崩溃/超时/吞吐崩塌；`summary_*.json` 的 `errors` 里 ev_d7 仅含该 enter 文本本身
  （`[wddm-governor] enter ...`），无 CUDA/HTTP error。

## 5. 已评估但不采纳的低风险“缓解”

1. **长 prompt/chain 回退时释放 70 MiB tree scratch**：不采纳。它是 tier-plan 已 grant 并计入
   fixed workspace 的常驻规格（上限 70.66 MiB，实际 d7/d12 约 53 MiB），短请求高收益；长 prompt
   本来就不用它，释放也补不上到 850 的缺口（且会引入 cudaFree 同步/重分配与长度变化风险）。
2. **降低/取消 prefill staging arena、预约 reserve 或修改 admission**：不采纳。arena 只在
   `free >= capacity + 978 MiB` 时分配，首次分配点在启动高 free 时刻（232 MiB 一次性）；此后
   每层只是复用。req#6 的 `[stage]` 行是字节流量统计，不是占用；事件发生时 arena 早已常驻
   232 MiB。调低 reserve 会削弱对 WDDM 低带与 QSA grow 的保护（也是 round12 的 1-state guard
   结论所依赖的约束）。
3. **修改 WDDM low/high 或启动 band / reserve**：不采纳。降低 low 只是掩盖压力（本机实测
   WDDM slow state 在几百 MiB free 出现）；提高 low/预留会压缩 EC/KV 可用量，违反本任务
   “不改变默认显存预留标准/约 1300 MiB free、KV SSD 余量、QSA host-tier 控制器策略规则”的要求。
   且默认值 850/1100、band [1200,1300] 是既有产品/控制器契约，需独立 GPU A/B 与发布评审。
4. **pivot 上传优化/限制**：不采纳为本事件缓解。它是对已分配 EC pool 的重新 materialise
   （pool=17040×768KiB=12780 MiB 启动已分配；启动 pivot uploads=17040）；2.1 GB 是 PCIe/拷贝
   流量与耗时（~65 ms），不是 free 下降项。改它不会提高稳态 free。
5. **真正可能有效但非低风险的方向（本轮不做，留给后续 owner）**：
   - StateImage slot-major 第二 pass 的 ~581 MiB：默认 loop 是 `T=1 bypass`，但 capacity T=2
     使 16 张 image（2 pass×8 base）全部 mapped=1152 MiB，而 planner fixed 只计 8 张。可评估
     “按需映射第二 pass / 由 loop T=2 显式请求时再 grow”，或至少让 tier-plan 如实计入这 581 MiB。
     涉及 loop T=2 语义、StateImage VMM 映射、state↔EC 动态额度与启动 band，需 planner/loop
     与 GPU 验证，不能作为本轮低风险改动。
   - 8-state vs 1-state / EC 权衡：round12/13 已有数据（1-state + EC≈13700/14800 或 QSA
     32768/131072 时稳态 free 更高，round13 186k prompt 无 enter、请求后 free≈1014）。这是
     配置/产品取舍（接受更小并发状态/更大 EC 的得失），不是本轮可自动切换的默认值。
6. **低风险后续（建议下一轮做）**：仅增加**诊断** free 采样（不改分配/阈值）。在
   engine-ready、warmup 完、首次 drafter/tree/arena 分配后，以及每请求边界打印
   `cudaMemGetInfo`（例如 `[mem-trace] phase=... free_mib=...`，默认 off 或仅日志），闭合
   §2 余量 0.25–0.43 GiB 与运行间基线差，并验证稳态 free 是否长期低于 high=1100（见风险）。

## 6. 后续 GPU 验证建议（下一轮）

1. **冷缓存重跑 trim A/B**：`evtrim_d7` / `evtrim_d12` 必须清 LMCache/checkpoint 存储
   （独立 `NINFER_LMCACHE_*` 路径/命名空间或临时目录；或禁用 LMCache 对该长 prompt 的命中），
   确认 req#6 为 `cache 0 (0.0%)` 且日志出现 `[stage] prefill host staged:` 后，再与
   ev_d7/ev_d12 对比 `[wddm-governor] enter`、`[resize] expert pool accepted` 与稳态 free。
   否则“trim 臂未触发”只是 cache-hit 假象（本 run 四个臂的长 prompt 文本相同，ev_d7 先冷跑
   并发布 9,957-token checkpoint，后三臂全部命中）。
2. **固定基线对照**：四臂 `free_after_mib` 已有 124 MiB 差异（3056.4–3180.4），做 A/B 时至少
   记录每臂 QSA `free_after_mib`，必要时重复 3 次取范围；避免把基线波动当成 trim 效果。
3. 若开启 §5.6 的 `[mem-trace]` 诊断，走一遍短 greedy / 冷 9,963 长 prompt / 并发 2 短请求，
   采集每个 phase 的 free 与 governor 状态；观察是否出现 enter→idle shrink→release→
   recovery→再次 enter 的循环（round10 eager 已见）。
4. 监测 `[wddm-governor] expert_pool shrink applied` / `recovery complete` 的频率与每次
   retained-cache 失效/repivot（~0.4 s）对 TTFT/长 prefill 的影响；当前 9,963 冷 prefill 与
   decode 指标未见崩塌。

## 7. 风险与未决

- **稳态余量风险**：8-state 配置实际稳态 free ~0.7–0.9 GiB，低于 high=1100；活跃请求下
  governor 可能反复 enter/release。每次 enter 会令 retained loop/prefix/checkpoint/StateImage/
  sidecar 缓存失效（cold recompute）、在 idle 触发 pool shrink/repivot，并临时把 QSA slots
  降到 8192；release 后恢复。当前未见错误，但若外部 GPU 占用/运行基线再低 ~100–200 MiB，
  就会更频繁触发，影响重复性与长上下文 prefill。这属于既定低余量配置的固有行为，需 lead
  决定是否在后续用 1-state/EC/QSA 配置或 state 第二 pass 映射策略换取余量（需 GPU A/B、
  不在本轮默认改动范围）。
- **未闭合项**：QSA free_after 与 plan free_after 的 ~597 MiB 差、以及稳态分解中 ~0.25–0.43 GiB
  余量，当前日志无法逐字节归因（无 engine-ready/阶段 free 采样；同几何运行间 free_after 已
  有 ~124–537 MiB 波动）；结论“非 tree scratch、非 staging 流量、非 pivot 分配”由代码顺序、
  分配大小与跨臂对照充分支持，不受该余量影响。
- **状态账本疑点（需 owner 确认）**：`[tier-plan] fixed state=571` vs state-slot-major
  `reserved/mapped=1152 MiB`（~581 MiB 差），是否应由 state↔EC 动态信用/loop pass 计价覆盖；
  本轮未改任何 planner/loop/state 源码。
- **evtrim 结论未成立**：见 §0.4/§6.1，需冷跑后再评估 trim 对长 prompt 的 WDDM 压力。

## 8. 本轮交付

- 新建本报告：`docs/maintainer/round15-wddm-long-prefill-tree-round15.md`。
- **未改任何源码/测试/配置**（因此无编译/测试可跑；本工作树按要求未做 MSVC 构建、未跑 GPU、
  未 commit）。
- 已核对日志与源码：`expert_stream.cpp`（prefill staging arena/reserve/slack、stage 统计、
  pivot 日志与 `pivot_partition`）、`prefill_staging_policy.h`、`engine_core.h`（WDDM
  tick/enter/shrink/release/recovery）、`program_impl.cpp`（workspace_storage / decoder /
  state-slot-major pool 的顺序）、`qsa_stream_runtime.cpp`（free_after 采样位置）、
  `qsa_layer.cpp`（QSA tree dense subset 2048 门禁）、`draft.cpp` / `pack_drafter.cu` /
  `tree16_state.h`（tree scratch 懒分配与大小）、`model_instance.cpp`（tree16 headroom
  grant 与 fixed workspace 计价）、`tier_budget.h`（tree16 scratch 公式）。
