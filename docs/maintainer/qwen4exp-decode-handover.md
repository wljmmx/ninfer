# Qwen4exp decode 移植与优化 — 交接文档（2026-12-08）

> 用途：本文件是跨会话/跨执行者的**唯一交接入口**。状态、证据、可执行计划、操作规范都在这里；
> 详细技术结论在 `qwen4exp-decode-p4-capture-design.md`（§5 历史 + **§6 当前路线**）、
> `qwen4exp-decode-port-register.md`（逐项登记）、`qwen4exp-decode-rank-tiering.md`（静态座/profile）、
> `qwen4exp-decode-launch-fusion.md`（P5 发射合并）、`qwen4exp-decode-strata-port-plan.html`（HTML 计划）。

## 0 一句话状态

qwen4exp 单流 decode 当前最好实测：**512-token wg（窗口图）96.0 tok/s**（2026-12-09 00:1x，PLE 唤醒修复后，9.3–9.9 ms/token；96-token wg 84.6、96 真 eager 77.9），
96-token 门禁口径 35.8 tok/s（含 pivot 摊销），**默认臂 gate3 GATE OK**（qwen4exp 21.9–23.3 / moe35b 218–240 /
dense27b 46.6–49.6 / PPL 58.1452、dump `e54f9cb14ec24e33`）。距离 100 tok/s 还差 ~0.5 ms/token。

**2026-12-09 00:1x P4.4a（gap 归因第一刀）完成并门禁全绿**：`[ple-t] polls=1 slept=13.055 ms` 揭示 `ensure_ready` 的 `sleep_for(200µs)` 在本机 Windows 计时器粒度下实际睡 1–15.6 ms（worker 本身 0.01–1.3 ms）⇒ `PlePrepareService` 加条件变量 `status_cv` + `wait(PleTicket, timeout_us)`，`ensure_ready` 改事件等待。实测：96 wg 58.0→**84.6**、512 wg 61.1→**96.0** tok/s（submit 4.6–5.0→0.1–0.4 ms）、96 真 eager 58.1→**77.9**；ids 全逐位（`631CC9FD…EDE`/`4BAF6CB2…CCA0`）；`gate3 -Model all -Ppl` **GATE OK**（24.0/230.4/50.8、PPL 58.1452）、`gate_tests` 6/6、audit 0。详见 host-budget §16、登记 P4.4a。A/B 口径：`NINFER_WINDOW_GRAPH=0` 仍算设了变量（真 eager 必须不设）。

**2026-12-09 上午 P4.4b（复测与重排优先级，纯测量）**：**真基线 env 修正**——默认 budget 16000
（不覆盖 `NINFER_BUDGET_EXPERT_MB/HOST_ARENA_GIB/HOST_PIN_GIB`）实测 **97.3–98.3（mean 97.59）**、
`[stage]` tail3 token 9.4–9.5 ms、ids 逐位，比 handover §1 的旧 env（15000/32/29）快 ~1.5–2 tok/s
（旧 env 14 次里 3 次早期 `0xC0000409`，默认 env 14/14 正常）。`NINFER_FUSED_ROUTE` 逐对 n=6
**Δ=+0.03±0.45 tok/s ⇒ 否证**（a4 残局的 +1.3 是单次噪声），保持 opt-in。默认多线程 preheat
**4.70 s (6.08 GB/s)** vs 单线程 30–32 s ⇒ P4.2f 遗留 A/B 关闭（不要再设 `FILL_THREADS=1`）。
新 nsys（512 臂）：busy 9.3–9.8 ms、稳态 MoE 2.16 ms；**新发现 decode 前 ~120 token 的 MoE 斜坡**
（gate_up 1.80→1.25、down 2.07→0.91 ms，其余 kernel 持平；eager 臂同样存在）⇒ `decode speed` 97.7
是尾部稳态（9.4–9.5 ms ≈ **105–106 tok/s**）被斜坡摊薄，**斜坡是当前最大可动项**。a2 计划修正：
ledger 224–233 是 prefill MMA（decode 不走），decode MoE 仍有余量（311 GB/s = 31% roofline；
bit-exact 方向：down slot ILP / gate_up 2-row warp / `dot32` 向量化）。详见 host-budget §17、登记 P4.4b。

**2026-12-09 上午续（P4.4c / P4.2g）**：expert pool **17500** 的逐对 A/B（n=4 对完整）**Δ=+1.85±0.37 tok/s**
（pool 17455 vs 15758、gpu experts 28428 vs 26156、host tier 27047 vs 28282 MiB、prefill 69.8→74.3 tok/s；
改善集中在前段窗口 ⇒ 预热斜坡减弱）⇒ 下一候选优化项，待补 n=6 + 96/512 ids + gate3。同一 A/B 第 6 对在
`[preheat] bank 70/144` 触发**卡死复发**：进程进入 **STATUS_PROCESS_IS_TERMINATING（0xC000010A）** 僵尸
（GPU 22.7/24.5 GiB 上下文未释放、taskkill/`TerminateProcess` 均无效，本机须重启）；缺口 =
`fill_parallel` 的 worker 异常逃出 std::thread → `std::terminate`（P4.2f 的 fail-fast 因此打不出
`[preheat] fatal:`）。修复已在工作区（每 worker 异常 → `exception_ptr`，join 后主线程 rethrow；类型保留），
补丁归档 `.temp/p48/p42f-fill-failfast-wip.patch`；因僵尸锁住 `build-win\apps\ninfer.exe`（LNK1104）待
重启后编译+实测。

**2026-12-09 09:0x（重启后第二轮，P4.2g 修复现场验证）**：P4.2g 修复已编译（build OK）；重启后先跑
1 次基线（decode 95.2、tail3 9.8–10.0 ms、ids `4BAF6CB2…` 逐位）+ 4 次 pool-A/B（17500 继续领先：
pair1 +1.1、pair2 +1.6），第 6 次启动在 `[preheat] bank 44/144` 打出
`[preheat] fatal: ... lane read did not complete within 60000 ms` ⇒ **修复在失败路径生效**（旧行为是
std::terminate、无 fatal 行）。但 R: 盘呈"累计读量退化"（前 5 个引擎 ~130 GB 正常，第 6 个起读极慢、
robocopy 256 MB 读也超时，Windows 无磁盘错误事件），且失败进程 teardown 仍卡在 pending I/O
（3.5 GB WS + GPU 5.68 GiB 残留、不可杀）⇒ 仍需重启。**下一轮重启后的顺序**：① build + 1 次基线 +
**先跑门禁**（gate3/gate_tests/audit，盘新鲜时完成）；② 盘不稳期 A/B 用 `NINFER_HOST_PRELOAD=0` lazy tier
（`.temp/p48/ab_preload.py`）或低并发 fill（`NINFER_HOST_FILL_THREADS/DEPTH`，`.temp/p48/ab_fill.py`）；
**2026-12-09 10:1x（第二次重启后，WIP 构建门禁全绿并提交）**：
① **P4.2h 退出期 `cudaFreeHost` 噪音根因钉死并修复**：两条固定报错来自 `ffn.cpp::RouteIdsPipeline`
（`static thread_local` 在引擎 worker 线程上，含 2 个 `PinnedHostBuffer` slot）；worker 线程退出时
thread_local 析构，此时 CUDA runtime 的线程本地状态已拆 ⇒ `cudaErrorDevicesUnavailable`。证据：
两条都在 worker 线程（≠主线程）、`(0 MiB buffer)`、且在主线程其它 pinned free 之前（后者全成功）⇒
设备本身可用，只是 thread-local 析构时序。修复：析构时 `release()` 两个 slot 不 free（同
`host_partial.h` 先例）。24/96/512/PPL 四次运行 `CUDA cleanup failed` 全 0。
② **门禁（同一 WIP 构建）**：`gate3.ps1 -Model all` **PASS**（qwen4exp 23.2 / moe35b 236.5 /
dense27b 46.9，ids exact）；PPL 按 gate3 的 `PplGate` 原命令/env/期望手动复跑 → **58.1452**、
dump `e54f9cb14ec24e33…` 命中；96 臂 sha256 `631CC9FD…DAEDE` 逐位（decode 89.1）、512 臂
`4BAF6CB2…CCA0` 逐位（decode 94.5）；`gate_tests` 6/6、audit 0。本 boot 共 8 次引擎启动、**无 stall**
（preheat 3.84–4.26 s）。注意本 boot 稳态偏慢（512 tail ~9.9–10.2 ms，历史最好 9.4–9.5），A/B 必须逐对交替。
③ 已提交：P4.2g fill fail-fast、P4.2h 噪音修复 + `NINFER_PIN_TRACE`、MoE down ILP opt-in（默认关，
A/B 待跑）、`[moe-block]` decode 计数字段。**下一步**：pool-17500 A/B 补 n=6（`.temp/p48/ab_budget.py`；
盘退化时切 `ab_preload.py`/`ab_fill.py`）→ MoE down ILP A/B（`ab_downilp.py`）→ 决定 static 臂 recipe。
**2026-12-09 11:0x（P4.4c 应用 / P4.2i）**：pool-17500 确认 A/B 在新 boot 又完成 5 对
（+1.90/+1.50/+1.60/+1.10/+0.40；有效 n=4 均值 **+1.15±0.54**，ids 全逐位），**跨 3 个 boot 累计 10/10 对为正
（≈+1.4–1.5 tok/s）⇒ 按用户决定直接应用**：static 臂 canonical recipe 固定 `NINFER_BUDGET_EXPERT_MB=17500`
（§1 已更新；不改代码默认），host-budget §18 A、登记 P4.4c 已记。第 6 对 big 在 `[preheat] bank 105/144`
再次 stall 且**无 `[preheat] fatal:`**（P4.2i：P4.2g 的 lane-read 超时路径不覆盖；候选是无界 mapped fallback
`copy_slice`/`spans()` 的 page-in、或 `read_exact` 同步 ReadFile）——引擎进 terminating 僵尸，GPU 上下文约
20 min 后释放但 ~21 GB 物理内存仍被占，static pin 被 P4.2e 守卫拒绝 ⇒ **下一次 GPU 测量前必须重启**。
**下一步（计划顺序）**：① **MoE down ILP A/B**（`NINFER_MOE_DOWN_ILP=1` vs base，n=6，ids 硬门禁，
`.temp/p48/ab_downilp.py`）→ 过则默认开启并记录；② 斜坡归因（`[moe-block]` decode GB/s 已可读）；
③ **P4.2i 硬化**（preheat 禁 mapped fallback / sync ReadFile 改 overlapped+有界等待），否则 2×n=6 这类
多引擎测量无法稳定完成——建议先于/并行于 ①。
**2026-12-09 11:3x–11:4x（下一项：MoE down ILP + startup-headroom，本 boot 29 次引擎 0 stall）**：
低并发 fill（`NINFER_HOST_FILL_THREADS=2`/`DEPTH=8`）preheat 4.06–4.36 s，与本 boot 默认 8×32 相同
（fill 是盘带宽瓶颈）⇒ 多引擎 A/B 改用该设置。① **P4.4d MoE down ILP 否证**：n=6 逐对
−0.50/−0.60/−0.60/−1.80/−1.10/−0.20 ⇒ **mean −0.80±0.54 tok/s（6 对全负，ids 逐位）**，开关保持默认关。
② **P4.4e startup-headroom 应用**：ask 19000 + `--startup-planning-headroom-mib 256` ⇒ pool **18223**
（gpu experts 29966 vs 28428），n=6 逐对 +0.70/+0.30/+1.00/+0.00/+0.80/+0.80 ⇒ **mean +0.60±0.37**
（5 正 1 平，ids 逐位）；新 recipe 锚点 96 `631CC9FD…`、512 `4BAF6CB2…`、decode **97.1**（本 boot 最高）。
canonical recipe 已更新（§1）。③ **斜坡归因第一轮**：eager `[moe-block]` 探针（24 token）显示 decode
token 1–24 字节恒定、GB/s early/late 无系统差异 ⇒ **没有"早期 host 读更多"信号**；wg 臂 12.9→9.8 ms 斜坡
更像 pivot 后 GPU 时钟/功耗回升（待 200 ms 时钟采样确认）。**下一步**：① 时钟采样确认斜坡（1 引擎）→
确认后降级为环境瞬态；② 下一个优化项候选（按收益/风险）：q5 小 GEMV 占用率（36 次/token、约 0.5 ms、
316 GB/s；bit-exact 方案 = 减小 kRowsPerBlock 增 CTA 数，split-K 会改归约顺序不能做）/ `gate_up` 2-row ILP /
a2；③ P4.2i 硬化（preheat 无界 mapped/sync 路径）。
**2026-12-09 11:5x（q5 小 GEMV CTA 宽度 + 机器状态漂移）**：① **P4.4f q5 r4 中性否证**：36 次/token
[2560,6144] T=1 GEMV 的 CTA 宽度减半（640 vs 320，逐位不变）n=6 逐对 Δ = −0.08±0.26 tok/s ⇒ 默认关、
代码保留。② **同 boot 机器状态漂移**：同 recipe 在 11:36 是 decode 95.7–97.1/tail 9.80–9.93，11:52
变成 **decode 100.8–101.4 / tail 9.40–9.53**（+4.5%，持续负载 ~40 min 后升频）⇒ 绝对数必须标注状态，
A/B 只看配对 Δ，今后先 warm-up 2–3 个引擎再记对；**升频状态下 canonical recipe 已达 decode 101 /
稳态 ≈105–106 tok/s（100 tok/s 目标在升频状态达成）**。**下一步**：P4.2i 硬化（preheat 无界 mapped/sync
路径，防多引擎测量再撞 stall）→ 之后按 §6 计划继续 kernel 优化（a2/gate_up 等）或决定收口。
**2026-12-09 13:2x–13:3x（① P4.2i 硬化 + ② 斜坡归因第二轮）**：① **P4.2i 完成并提交 `b2322fa30`**：
`fill_parallel` 两条无界读都处理了——cached job（跨 part chunk）改走**有界 lane 队列**（不再在 phase 3 用
同步 `read_entry_cached`）；lane 队列读失败后的 **mapped memcpy fallback 默认拒绝**（变成干净的
`[preheat] fatal`，`NINFER_HOST_FILL_STRICT=0` 只给常驻内存映射源留后门）。健康卷验证：512 preheat 4.20 s、
ids `4BAF6CB2…` 逐位、fatal/cleanup 0；门禁全绿：gate3 -Model all PASS（22.6/228.5/46.3 ids exact）、
PPL 58.1452 / dump `e54f9cb1…`、gate_tests 6/6、audit 0。② **斜坡归因第二轮**：120 ms 时钟采样+日志 tail
的实验把那次跑成 decode 69.8（时钟全程 2850）⇒ **作废**，不能当升频证据。nsys 逐 kernel（canonical recipe、
212 decode tokens、187k launches，前 15% vs 后 40%）：**慢点集中在 MoE 路径**——`router_vector`
**+1.208 ms/token**（35.8→10.5 µs/次，3.4×）、`ggml_linear_group` +0.656、`routed_swiglu_down` +0.577、
`ggml_linear_kernel` +0.165、其余 <0.35，合计 ≈ **+3.0 ms/token**（对齐 stage 窗口 12.4→9.4 ms）。
**缩放不均匀（1.2×–3.4×）⇒ 不是纯时钟 ramp**，指向早期 token 的路由在静态座位计划里服务更差
（host-tier 驻留/冷覆盖），与"更大 pool 缩小斜坡"一致。**下一步**：route 加 host/pool 每 token 计数确认
（1 次引擎）→ 改 seat plan/profile 覆盖或 prompt 前缀预落座；之后按 §6 计划继续 kernel 优化（a2/gate_up）
或决定收口。本 boot 累计 ~51 次引擎、0 stall。
**2026-12-09 16:3x（② 收口：SM 时钟排除 + host-route 探针）**：① 新增 `NINFER_HOST_ROUTE_PROBE`
（默认关，device 计数器 + `[stage]` 窗口 take/reset）实测：host-tier 路由占比早期 **0.6–0.8%** → 窗口 16 后
**≈0%**，绝对量仅 20–32/3840 条/窗口 ⇒ host 驻留只解释斜坡一小部分。② 低开销时钟测量（单个
`nvidia-smi --loop-ms=200` + 100 ms 日志 tail，无每样本 spawn）：engine-ready 已 2625 MHz、decode 首窗口
即 **2850 MHz（最大）**且全程不升（power 176→298 W）⇒ **SM 时钟 ramp 排除**；外部 booster 两组预热实验
作废（与 decode 竞争/触发功耗限制，decode 37–72）。剩余 = 功耗/电压/显存 P-state 瞬态 + band 捕获尖峰
（该次窗口 7 孤立 +1.2 ms）；全程斜坡代价 ≈ **0.4–0.6 tok/s** ⇒ **P4.4g 收口，不做专项优化**（若以后要收：
启动期预捕获所有 window-graph band + GPU 功耗状态预热）。探针代码与文档已随门禁提交：gate3 -Model all
PASS、PPL 58.1452 / dump `e54f9cb1…`、gate_tests 6/6、audit 0。**下一步**：按计划进入 kernel 优化项
（a2 / gate_up 等），或按"升频态 decode 101 tok/s、稳态 ≈105–106 tok/s"收口整理。
**2026-12-09 17:0x–17:3x（kernel 项第一轮 + P6.5 重开）**：① **口径对账**：`cur512` nsys 的 decode 段
4.52 s vs 真机 2.16 s ⇒ profiler 把 decode 跑慢 ~2.1×，均值 kernel 时间被放大；改 **median×calls** 得
真机稳态预算：`linear_group 1.61 ms` > `gate_up 1.20` > `down 0.90` ≈ `up_mma 0.88` > `bf16 gemv 0.80`
> `pair_tail 0.73` > `qsa 0.55` > `q5 simt 0.53` … ≈8.0 ms + ~2 ms 间隙 = 10.2 ms（host-budget §23 A）。
② **ILP 方向关闭**：gate/up 两行/warp（−1.8/−1.6）、linear_group GEMV 两行/warp（修行索引 bug 后逐位，
−2.4/−2.7）、旧 down 两 slot（−0.80）三次一致回归 ⇒ 该 kernel 族满占用下不是 MLP 不足，多链寄存器/指令
代价 > 延迟收益；后续只走 ncu/结构性改动（coalescing、一次 dequant、occupancy、tiling）。③ **P6.5 重开
（用户改判走 GEMV/GEMM 提速）**：27B q56 96-token nsys 目标定位 —— `folded_swiglu_high_mma` **46.9%**
（Q5/Q6 FFN 折叠 gate/up+Swiglu，1584 次×476.8 µs）、`q5_rowsplit_gemv<5120,17408,16,2>` 14.2%、
`q4_linear_swiglu_gemv_pair` 7.5%、`q5_a16_gemv` 6.7%；q56 复测 28.3 tok/s（旧 29.1 同档）。
**2026-12-09 17:5x 已提交 `956f8dc43`：q5/q6 gate|up 的 T=1 decode GEMV** —— 新增 `q56_linear_swiglu_gemv.cu`（每 warp 一行、激活行 staged、codes/high/scales 走 cp.async；q5 HB=8 / q6 HB=16；路由 `cols==1` 且 exact problem，`NINFER_Q56_SWIGLU_GEMV=0` 关回 folded）。27B q56：decode **29.40 → 47.10 tok/s（+60%）**，96-token ids 同 `a57139521ca6b1c8`；120-token 第二提示 token 74 起分叉（张量核 vs 逐组求和），但 PPL 121.8623 两臂相同 ⇒ near-tie 舍入、非质量退化。门禁：gate3 all PASS（23.5/223.6/49.7 ids exact）、qwen4exp canonical 512 逐位（`4BAF6CB2…`, decode 96.0）、gate_tests 6/6、audit 0。**剩余 P6.5**：q5_rowsplit_gemv 大 N/K 形状（14.2%）、q4/q5 a16 GEMV；若要逐位一致需张量核等价累加路线。**19:0x 收口**：新路由下 nsys 的稳态内核除 q8 MMA 外全部 73–91% 峰值带宽（新 q5 GEMV 870、q4 pair 873、q6 GEMV 912、down 731 GB/s），整步 825 GB/s（82% 峰值）⇒ **P6.5 速度目标达成**（q56 47.1 tok/s ≈ 原生 47.8–49.7），剩余理论余量 ≤+5%、ROI 低，不再排期；下一项回到 qwen4exp 的 kernel 预算（linear_group 1.61 ms / gate_up 1.20 ms）。**2026-12-09 19:4x 核实**：①"启动期预捕获所有 band"候选**已天然满足**——`prepare_graphs()` 启动期就按 ordinary_graph_profiles 的 3 个 band × batch 逐个 capture+install（含 PLE 窗口 staging），早前记在 decode 早段的 3 次 capture 是归因错误；该候选退休。②qwen4exp 剩余未归因账 = 内核合计 ≈8.2 ms vs tail 9.8 ms ⇒ **~1.6 ms/token（16%）非内核**（发射/PLE/斜坡/ILP 均已关）。**已用 cur512 trace 的 gap 普查定位**（零新增引擎）：gap 集中在 `sampling_group_finalize_sample_kernel` → 下一 token `gather_kernel` 之间——finalize 后 +1.8 µs 有 一次 32 B D2H（采样结果），随后 **1.15 ms GPU 空闲**、只有三次 4 B H2D，直到 +1151 µs gather 才 launch ⇒ 这是 **host 侧 token 边界回合**（读采样→更新状态→stage 下一 token→发 gather），折算真机 ≈0.9 ms/token。可吃的最后一块 = **device 侧采样 + device 侧 embedding gather**（host 异步回读、滞后一拍，即 P4.4''(b) 最小形态），预估 +6–10%（96 → ~102 常态）。host-budget §25 D。**19:5x 实测否证该读法**：`NINFER_TOKEN_PHASE=1` 的 host 相位计时（1 次引擎）显示 token 边界 host 腿只有 ≈0.2–0.4 ms（outside 0.05–0.11、PLE 0.09–0.76、launch 0.02–0.07、book 0.01 ms），`sync` 才是 10.2–13.1 ms 的主体；nsys 的 1.15 ms gap 是**多 stream 节点按 start 排序的假 gap**。⇒ device 侧采样+gather 最多回收 ~0.4 ms（<4%），**P4.4''(b) 最小形态退休**；gpu_span 与 kernel 中位数合计之间的 ~2 ms 是图内节点间隔（需单 stream 口径）。host-budget §25 E/F。P4.4 系列到此为可交付稳态。

**2026-12-09 20:0x 收官**：P4 线可交付稳态 = canonical recipe（static + window graph + pool 18223 + low-fill）decode **96.0（普通态）/ ≈101（升频态）**、tail 9.7–9.9 ms（最佳 9.4–9.5）；P6.5 完成（q56 +60%）。计划页 `docs/maintainer/qwen4exp-decode-strata-port-plan.html` 顶部已加收官横幅。未完成项 = P2.8b/c、P2.9、P3、P7、P8、P9.1、P10、P11（见计划页横幅）。**2026-12-09 20:xx P2 收口（`3e1f056b7`）**：P2.7 完成——共享引擎命名空间 `ninfer::models::qwen3_5` → `ninfer::models::text_arch`（228 文件/862 处，纯改名），家族间 include = 0；P2.6 核实完成（common/text_arch 对家族符号引用 = 0、registry 唯一派发）；P2.5 契约收口到 `src/models/common/qsa.h`（不反向依赖家族目录）。门禁全绿。

**2026-12-09 20:1x P2 全部关闭**：P2.6 经核实收口（`common/` 对家族符号引用 = 0，`config.cpp`/`load.cpp` 只 include 中性头，P2.8b 后 loader 转接已下沉到 `text_arch/load/ple`，`registry.cpp` 只剩 config 解析与 identity/binding 两表）；P2.8b/c、P2.9 此前已在登记册（`qwen4exp-decode-port-register.md`）以证据收口。⇒ **P2 线全部关闭**，下一阶段 = P3.2/P3.3 + P4.6a/P4.1b/P4.8 的“静态可寻址 + rank 分层 + 预测环”合并工程，其后 P5（发射合并）、P6（decode 验收）、P7（prefill 重叠与 ≥3000）。

**环境注记（2026-12-09 20:0x）**：R: 卷（ZHITAI TiPlus9100）在本轮 PLE 证据复跑中再次降级——preheat 第 137/144 bank stall，`[preheat] fatal: … lane read did not complete within 60000 ms` 后进程停在 `finalizing target`（~9 min），`taskkill /F` 成功但进程对象仍以 terminating 僵尸持有 ~3.5 GB RAM / 5.6 GB VRAM。按既有记录需**重启**恢复；此后不再启动引擎。
路线已按用户 m11486 更正：Strata 参考从 hy4（**混元4，引错**）改为**主引擎 verify-window graph**；
新 v6 artifact 已重转并逐位验证通过（见 §1）。
**P4.2e 启动内存守卫已完成并 GPU 实测通过**（2026-12-08 重启恢复后）：默认臂守卫行
`free phys=45504 MiB | commit=48205 MiB | allowance=33216 MiB | ask=31146 MiB` → 放行，96-id sha `631CC9FD…EDE` 逐位；
static 臂 `46333 / 48932 / 34045 / 29073` → 放行（`static seats: 49024 … refused=0`），96-id 同 sha 逐位；
`gate3 -Model all -Ppl` → **GATE OK**（20.9 / 217.1 / 49.4 exact，PPL 58.1452 dump `e54f9cb1…`）；`gate_tests` 5/5、
audit 0、无残留进程、无卡死。提交 `6685e21ba`。**P4.2b 已实现（opt-in，§5.13）**：pivot 前移到 prefill 解析之后（`expert_stream.{h,cpp}` 自由函数 + `prefill.cpp::resolve_pending_raw` 单 lane 分支；merged 多 lane 保留旧路径），24-token gate **default 22.3 / static 56.7 tok/s、同 sha16 `A424D7AA…` 逐位**；96-token static prefill 26.0 / decode 47.9；`PLACE_STATIC`×永久划分互斥防护（同开 prefill 5.5 tok/s）。**reboot 后复核（2026-12-08 20:00）**：guard 臂（`PLACE_STATIC=1` 与永久划分同开）正常退出——互斥防护打印 `NINFER_PLACE_STATIC ignored`，24-token static **prefill 28.4 / decode 45.7**、sha16 `A424D7AA…` 逐位；`gate3 -Model all` **GATE OK**（qwen4exp 22.4 / moe35b 224.5 / dense27b 49.6 exact）。`gate3 -Ppl` 在重跑 qwen4exp 模型臂阶段再次 wedge：僵尸 PID 13612 占 21 GiB、12 分钟 0 日志、`taskkill` 报成功但对象残留 ⇒ 平台级问题、非本改动（默认路径为 env-gated no-op，三模型 exact ids 已证）。**PPL 复核待下一次干净 boot 首跑**（每 boot ≤2 个引擎进程）；工作区 4 源文件 + 4 文档按 gate3 models PASS 证据提交，PPL 门禁补录后进 P4.2d → P4.3''/P4.4''。**P4.3''（2026-12-08 21:00–21:45，opt-in `NINFER_WINDOW_GRAPH=1`）**：窗口图实现并实测——96/512 ids 与 eager 臂**逐位一致**（`631CC9FD…EDE` / `4BAF6CB2…CCA0`）、launch 48+→1、`host_submit` 10.0–19.3 → 2.1–7.9 ms；但同口径稳态 tail6 **17.8(WG) vs 17.0(eager) ms 未降**（gpu_span 15.6–21.4、wait 4–13 ms）⇒ **瓶颈已从发射转为 GPU kernel 时间**。两个根因修复：① 捕获 dry-run 污染 lane0 的 PLE Host 哈希尾/设备历史（eager warm 窗 + warm replay）→ warm 后逐 lane `reset_slot()`；② 非 PLE 模型 `ple->stage()` 空 `stage_` 解引用（gate3 moe35b/dense27b `0xC0000005`）→ 全部 `present()` 守卫。遗留：捕获期多付一次 2.33 s pivot（应改用启动期静态 seat 计划）；下一步先做 GPU kernel census/occupancy 再进 P4.4''。

**2026-12-08 22:37 第三次整机卡死 + V13-AU 修复**：22:15:53 static 512 臂（与 40 分钟前成功的 96 臂同二进制、同 env）在 `[host] arena mapped …` 后 0 日志挂死，13 线程 Wait、`taskkill /F` 报成功但进程对象/PID 36936 与 GPU 20.9 GiB 上下文残留（boot 仍为 20:18:42，桌面未重启），第三次「只能硬关机」。根因：`src/artifact/file_io.cpp` 的 `GetOverlappedResult(…,TRUE)` 无限等待 + `DirectReadState` 析构无限 join，卷短暂不完成 I/O 时线程永久阻塞在驱动。已实现有界 join（`NINFER_IO_JOIN_TIMEOUT_MS` 默认 60 s / 超时 `CancelIoEx` + `ArtifactTimeoutError`）、析构有界+泄漏、`fill_entries_deep` 超时先 cancel 再重抛、preheat fail-fast + `[preheat] bank i/N` 进度（详见 host-budget §15、登记 P4.2f），`ninfer` 重编 EXIT=0、audit 0。**重启后第一件事**：`NINFER_HOST_FILL_THREADS=1 NINFER_IO_JOIN_TIMEOUT_MS=15000` 跑 static 96 smoke（等 `[preheat] bank 144/144` 与 `[preheat] tier fill` 总行）→ 512 → `gate3 -Model all -Ppl`；确认 96/512 ids 逐位后登记 P4.2f 完成（2026-12-08 23:0x 重启后已全绿）：96 smoke `[preheat] bank 144/144`、decode 58.8、ids `631CC9FD…`；512 臂 decode 61.1、tail6 15.6 ms、ids `4BAF6CB2…` 逐位（此前同配置挂死，现正常退出）；`gate3 -Model all -Ppl` GATE OK（22.4/216.5/42.2 exact、PPL 58.1452）、`gate_tests` 6/6 ⇒ **P4.2f 完成**。注意 `HOST_FILL_THREADS=1` preheat 30–32 s，默认多线程待 A/B。下一步回 P4.4'(a)：Q6_K 512/gate3 验收已完成，进 a2（MoE 两个 kernel，census 3.83 ms/token）
## 1 仓库 / 环境 / 产物

- 仓库：`H:\TeleAgentWorks\repo`（junction → `H:\TeleAgentWorks\ninfer-4090-port\infer`）。
  守卫提交 = `6685e21ba`（fix(runtime): 启动内存准入守卫；含本会话文档/登记/HTML 改动，工作区干净）。其前三条：
  `4fb98d6e6`（pivot-at-commit 否证 + prefill 上传源证据）、`322f55373`（gate3 指向新 v6）、
  `af14b2dfa`（新 v6 PPL 验证）。P4 推进提交：`2b2208fc7`（P4.2b pivot 移到 prefill 解析后）、`ba65d70b4`（P4.2d profile 工具）、`1a1614d29`（P4.3'' token-window 捕获基线）；P4.3'' 修复集（PLE lane 重置 + `present()` 守卫 + 文档）见最新提交 `1ef56d783`（`fix(moe): reset PLE lanes after the token-graph capture dry run`）。 后续提交：`99dddeffe`（`perf(linear): make the Q6_K decode dot branch-free`，bench 位级 PASS、96 臂 decode 45.8→55.8）、`a1552c803`（`fix(artifact): bound every overlapped read join and fail fast on a stalled volume`，V13-AU/P4.2f）、`46b2bf98e`（P4.2f 重启验证文档）、`d0bd6fdb4`（wg96 kernel 预算）、`eb1207a9d`（a2 范围修正/否证）。本次提交 = P4.4a（`perf(ple): wake the window waiter instead of polling with sleep`，含 host-budget §16、登记 P4.4a、HTML chip、本交接更新）。
- 构建（Windows，必须先进 vcvars64）：
  `cmd /c "call H:\vs_ide\VC\Auxiliary\Build\vcvars64.bat > nul && cmake --build build-win --target ninfer -j 12"`
  → `build-win\apps\ninfer.exe`。`build-win\apps\ninfer.map` 可用于栈地址解析。
- 门禁：
  - `tools\gate3.ps1 -Model all -Ppl`（24-token：qwen4exp/moe35b/dense27b 三模型 + PPL；**PPL 必须带 `--token-topk 8`**，否则口径不同，见 §5.11）
  - `tools\gate_tests.ps1`（库移动后必须跑；普通 gate3 看不见测试目标断链）
  - `tools\audit_model_boundaries.ps1`（0 violation 才算过）
- 模型 artifact：
  - 默认臂（门禁用）：`R:\model\qwen4exp\qwen4exp-iq3_xxs-v6.ninfer`（71.36 GiB，旧 v6）
  - **新 v6（本次重转，用户 m11486 指定）**：`R:\model\qwen3_8_flash_next_iq3xxs\qwen3_8_flash_next_iq3xxs_v6.ninfer` + `.part-0001/0002`。
    首版（1072 objects、12 层 attention 融合）加载失败 `q8 linear: unsupported shape n=512 k=2560 t=1`：引擎融合形态只登记
    dense `{6144,5120}` / MoE `{4096,2048}` 几何（`src/ops/weight_input.cpp:120-143`），Qwen4Exp 的 `{6144,512}x2560`
    必须走 separate-parent 路径。已修 converter：融合按 `FUSED_ATTENTION_GEOMETRIES` 决定、`filter_uses` 同时校验两端组件。
    **第二版（1096 objects、70.59 GiB、12 层 kept separate）已验证**：8-token smoke EXIT=0；24-token gate 24-id 逐位；
    96-token sha256 `631CC9FD…DAEDE` 与旧 v6 逐位一致；PPL **58.1452**、token-logprob dump sha256 **`e54f9cb14ec24e33…`**
    与门禁期望一致（3,294 tokens、222.0 tok/s）；decode 33.2 / prefill 37.9 tok/s。
  - v5 参考件：`R:\model\qwen3_8_flash_next_v5\qwen3_8_flash_next_v5_e2.ninfer`（作 `--config-from/--resources-from/--uses-from`）
  - GGUF 源：`R:\model\qwen4exp\IQ3_XXS\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-0000{1,2}-of-00002.gguf`
- 单次运行模板：
  `build-win\apps\ninfer.exe <artifact> --prompt "The capital of France is" --max-new 512 --greedy --kv-dtype fp8 --max-context 2048 --print-token-ids`
- static 臂环境（**当前 canonical recipe，2026-12-09 11:4x = P4.4c + P4.4e 应用**；96/512 A/B 与 P4.4
  基线的口径）：
  `NINFER_EXPERT_PROFILE=.temp\p37\profile_long.bin`、`NINFER_TIER_ALIAS=1`、`NINFER_HOST_STATIC_SEATS=1`、
  `NINFER_STATIC_PLACEMENT=1`、`NINFER_UPLOAD_TURNS=8`、`NINFER_UPLOAD_STAGE=1`、
  `NINFER_EXPERT_LAYER_WINDOW=1`、`NINFER_MOE_ROW_BLOCK=64`、`NINFER_BUDGET_EXPERT_MB=19000`、
  `NINFER_WINDOW_GRAPH=1`、`NINFER_STAGE_TIMING=1`，**CLI 加 `--startup-planning-headroom-mib 256`**
  （planner 落 pool **18223**；vram 计划 = kv 443 + pool 18223 + safety 256 = free 18922）。多引擎 A/B
  再用 `NINFER_HOST_FILL_THREADS=2` + `NINFER_HOST_FILL_DEPTH=8`（preheat 不变 4.1–4.4 s，本 boot 29 引擎无 stall）。
  **不要**再覆盖 `NINFER_HOST_ARENA_GIB/HOST_PIN_GIB`（旧 32/29 配方实测慢 ~1.5–2 tok/s、且偶发早期 terminate）。
  A/B 记账：pool 17500 相对 16000 跨 3 boot 10/10 对为正（≈+1.4–1.5 tok/s，已应用）；startup-headroom
  256（pool 18223 vs 17455）逐对 n=6 **+0.60±0.37**（5 正 1 平，已应用）；新配方锚点 96 ids
  `631CC9FD…DAEDE`、512 ids `4BAF6CB2…CCA0`、decode 512 97.1（早期状态；同 recipe 升频状态 101，见 host-budget §20 F）、cleanup/fatal 0。
  关 host 腿加 `NINFER_HOST_LEG=0`（static+wg 下不支持，会 0xC0000409）；层内 MoE 图加 `NINFER_LAYER_GRAPH=1`；
  opt-in：`NINFER_MOE_DOWN_ILP=1`（P4.4d，**已否证：n=6 −0.80±0.54**，默认关）、`NINFER_PIN_TRACE=1`。
- 临时文件全部放 `.temp\<task>\`（已 gitignore，不提交；任务结束清理可回收项）。

## 2 P4 逐项现状（详见登记册）

| 项 | 状态 | 一句话结论 |
|---|---|---|
| P4.0 | 完成 | host_submit 44–56 ms 是杠杆；别名可用；两级容量恰好全覆盖 |
| P4.1 / P4.1c / P4.1d | 完成（默认关） | 静态座位可用；池 churn 不是杠杆；稳态 host 分解已量 |
| P4.1b 静态落座 | 完成（opt-in） | n=9 中位 35.90→37.50（+4.5%）；`changed=1–3`、`decode_pubs=4`、`host_submit=9.8–13.6 ms`；96-id 逐位 |
| P4.2 单独发布 host 腿 | 改判→P4.2a | 单独发布不成立（3 个阻塞）；正确形态 = 永久划分 |
| P4.2a 永久划分 | 完成（opt-in） | 24,704 pool + 49,024 host；decode 0 上传 0 ids 回读；pivot 1.16–1.17 s；稳态 75.7 tok/s（匹配 profile） |
| P4.2b prefill 收尾 | **完成（启动期划分，§6.8）** | 永久划分改在 `program_impl.cpp` 启动期安装（对标 Strata 加载期 `load_experts_tiered`），prefill/decode 全程在划分上：96 prefill **28.8/26.9→53.2**、512 prefill **26.6→52.4**、512 tail6 **14.3 ms**；96/512 ids 逐位；gate3 GATE OK（20.9/207.0/46.8、PPL 58.1452）。遗留：启动期划分 2.46 s、prompt 完成后仍有 0.44 s 重划分（prefill `ensure_split` 的 `pivot_reset`）、二次请求 re-pivot 未验 |
| P4.2c 锁定预算 | 完成（opt-in） | static 臂 mapped 29,073 MiB、默认臂全 pin；`cudaHostRegisterMapped` ≤ BAR1≈32 GiB |
| P4.2d profile 覆盖 | 发现，协议**待做** | 长生成劣化 = profile 覆盖不足：france96 profile 对 france256 生成只覆盖 84.34%；profile_long 自洽 99.44% |
| **P4.2e 启动内存守卫** | 完成（`6685e21ba`，GPU+PPL 门禁通过） | 29 GiB pin 在空闲 RAM/commit 不足时是整机死锁源（两次硬关机）：`host_arena_budget.h` 准入算术 + `model_instance.cpp` `admit_pin`；mapped alias/命名尺寸 → 明确拒绝，plain → pageable 回退；健康 50 GiB 时 allowance 38 GiB 不改变布局；单测 13 组 `ok`、引擎重编译通过 |
| P4.3' 每层 MoE 图 | 完成（中性） | `NINFER_LAYER_GRAPH=1` captures=48/replays=1920、ids 逐位、tail 13.3 vs 13.8 ms（无收益） |
| 整层 strip 图 | **否证**（§5.11） | layer0 capture 内撞 `expert upload wait`（`expert_cache.cpp:647-655`）⇒ 层内不能有 host 等待 |
| P4.3'' window graph | **完成（opt-in，性能中性；§6.6）** | 96/512 ids 逐位、launch 48+→1、host_submit 2–8 ms；同口径稳态 17.8 vs 17.0 ms 未降 ⇒ 瓶颈 = GPU kernel 时间。捕获 dry-run 污染 PLE lane（已修 reset_slot）；非 PLE `stage_` 空指针（已修 present 守卫）；捕获期 2.33 s pivot 遗留 |
| P4.4'' 异步发射 + doorbell（**改判二：先削 kernel，再异步**） | 新（§6.7 实测驱动） | §6.7 census：真机 17.0–17.8 ms 中 GPU busy≈14 ms（eager 13.92 / wg 14.29）、nsys inter-kernel idle 10.63→1.20 ms ⇒ 独立发射收益上界 ≈3 ms，100 tok/s 的缺口在 kernel。顺序：(a) 削 kernel——lm_head `q5_simt`≈1.17、MoE `gate_up`+`down`≈3.83、`lin_group`≈3.86、`hc_mix`/`gemv`/`pair_tail` 各≈1 ms；(b) 再按 Strata `verify.cpp` 形态做异步发射/重叠 |
| P4.6a 别名/静态帧 | Slice A 完成，Slice C 正确但无收益 | alias +4.8%（默认关）；静态帧 10.9 tok/s（正确但慢）；stale 长链见登记册 |
| P4.4b 复测/重排优先级 | 发现（2026-12-09 上午；纯测量） | 真基线 env = **默认 budget 16000**（不覆盖 budget/arena/pin）→ decode **97.3–98.3**、tail3 9.4–9.5 ms、ids 逐位；旧 env（15000/32/29）96.0–97.0 且 14 次里 3 次早期 `0xC0000409`。`NINFER_FUSED_ROUTE` 逐对 n=6 **Δ=+0.03±0.45** ⇒ 否证；默认多线程 preheat **4.70 s** vs 单线程 30–32 s ⇒ P4.2f 遗留关闭。新 nsys：busy 9.3–9.8 ms、稳态 MoE 2.16 ms；**新发现 decode 前 ~120 token 的 MoE 斜坡**（gate_up 1.80→1.25、down 2.07→0.91，其余 kernel 持平；eager 同样）⇒ 97.7 与稳态 ~105–106 的差额全在斜坡；a2 重开（ledger 224–233 是 prefill MMA）。下一步：斜坡归因 + MoE bit-exact。详见 host-budget §17、登记 P4.4b |
| P4.7 / P4.8 | 否证 | DEVROUTE stage2 无收益；预测环 +2.1% 是冷启动伪差（配对实验 Δ=0.00±0.23） |

## 3 关键实测数字（复现锚点）

- 96-token 门禁 id 锚：qwen4exp 24/96-token greedy **sha256 `631CC9FD672584F65A815A835297F5ACCBDF49E67C0ECA4625FA531AE39DAEDE`**；512-token（France，212 ids，default/static/control 三臂一致）`4BAF6CB206F8BB8D61E385690058C03E2C0EAE95827EBD990391969296C7CCA0`；289-token（compiler）`22C44F2A98BA7ADB`；static `NINFER_HOST_LEG=0` 臂不同（预期）。
- static 臂（`profile_long.bin`，512 token）：prefill 27.3、decode 汇总 43.8、**尾 6 窗 13.2 ms = 75.7 tok/s**、min 12.6；profile3（96-token）对同提示 256+ 生成劣化到 30.8–32.4（末窗 38 ms）。
- 默认臂：96 tok decode 33–37、prefill 36–38；512 tok decode 35.5、尾 20.2 ms。
- nsys static 256：kernel 总 2.30 s；`routed_swiglu_gate_up` 41.6%（10,176 实例，avg 225.7 µs）、`routed_swiglu_down` 15.1%、`ggml_linear_group` 13.5%；稳态每 token 792 kernel / 9.43 ms busy / 1,651 runtime call / 48 个 `cudaGraphLaunch`；MoE 按层图后仍是 48 次/token。
- 每层 CPU API 分解（稳态）：`cudaLaunchKernel` 744 次 ≈3.7 ms、`cuKernelGetName` 62 µs、memset 220 µs、GraphLaunch 397–542 µs、4 次 `cudaStreamSynchronize`（其中 1 次为 round 末 5.2 ms）⇒ host 提交不是唯一墙，**window 图**把 48 次 GraphLaunch + 大部分 API 收掉。
- P4.3'' window graph 实测（新 v6，static+profile_long，512 token）：`[graph] capture measured +28.0 MiB (allowance 12.0 MiB)`；两臂 ids 同锚；WG `host_submit 2.1–7.9 / gpu_span 15.6–21.4 / wait 12.6–13.6 ms / tail6 17.8`；eager 对照 `host_submit 10.0–19.3 / gpu_span 14.5–23.4 / wait 4.1–4.5 / tail6 17.0` ⇒ **发起/提交已不是瓶颈，GPU kernel 时间是墙**。
- pin：默认整块 32,018 MiB 全 pin；static 臂 29,073 MiB mapped（device_accessible=1、seats 49,024 refused=0）；Strata Windows 默认 `STRATA_ARENA_PIN_GIB=29`。
- 4090 参考：Strata 官方 bench 148.3 tok/s 是 `--spec 4 --mtp rt` 口径；无 MTP 参考 86.2–95.5 tok/s（39.97 GiB pageable + 14.70 GiB VRAM cache）。

## 4 本会话已完成 / 未完成

已完成（可交接的资产）：
- v6 从 GGUF 重转（converter 补 IQ4_XS/IQ3_S dequant；EXIT=0，70.75 GiB/3 卷）。
- **新 v6 首版加载失败已定位**：`q8 linear: unsupported shape n=512 k=2560 t=1` 来自 converter 无条件融合 attention
  （`fuse_attention_projection`），而引擎融合形态只覆盖 dense/MoE 两种几何。已改：融合按几何白名单
  （`FUSED_ATTENTION_GEOMETRIES = {(6144,1024,5120),(4096,512,2048)}`，见 `src/ops/weight_input.cpp:120-143`），
  Qwen4Exp 保持 separate-parent；`filter_uses` 只保留 parameter 与 input 组件都在本 artifact 的 uses。
- `docs/maintainer/qwen4exp-decode-p4-capture-design.md` §6（Strata 主引擎机制 + 新路线；§5.1–5.3 作废标注）。
- 登记册 P4.3/P4.4 改判、P12（artifact/路线/工具）新增；计划 HTML 新增 P12 并改写 P4.3/P4.4 chips。
- strip 实验 WIP 补丁归档 `.temp/p45/strip_wip_20261208.patch`（22,406 B），源码已回滚到 HEAD；工作区只剩 converter 修复与文档改动。
- 本机已重启、无残留 ninfer 进程、`ninfer.exe` 已按 HEAD 重新构建（`BUILD_OK`）。
- **启动内存准入守卫（P4.2e，2026-12-08，本会话）**：两次整机卡死（日志停在 `[experts] host tier`、
  29 GiB pin、空闲物理 11 GiB）的代码级修复。`src/runtime/engine/host_arena_budget.h` 新增
  `HostMemoryFacts` / `host_pin_allowance` / `host_pin_admitted` / `host_pin_guarded`
  （物理 reserve 12 GiB、commit reserve 4 GiB；双不可测时保留全量 ask）；`model_instance.cpp`
  主机层构造处取一次快照并打印 `[ctl] host memory guard: …`，所有 pinned 形态统一走 `admit_pin()`：
  mapped alias → **拒绝**（带数字的异常）、`NINFER_EXPERT_HOST_ARENA_MB` 命名 → 拒绝、plain → pageable 回退。
  单测 `tests/runtime/test_host_arena_budget.cpp` 新增 7 组（健康/低内存/低 commit/边界/双不可测/
  仅物理/不放大）→ `ok`；`ninfer_host_arena_budget_test` + `ninfer` 重编译通过（17:35）。
  已提交 `6685e21ba`，GPU 实测 + gate3/PPL 门禁通过（见 §0）。
- **P4.3'' window graph（2026-12-08 晚，opt-in `NINFER_WINDOW_GRAPH=1`）**：在 static 臂上把「一个 decode token」的整步 body 捕获成一张图（复用 `program/graphs.cpp` 的整步机器；PLE window 在 Host 侧 staging，固定设备 emb 缓冲，图内只读地址；图 launch 后 `close_window` 推进 Host 哈希尾）。实现基线 `1a1614d29`；本会话修复集：
  ① 捕获 dry-run 的 eager 预热窗 + warm replay 会把 lane0 的 PLE Host 哈希尾/设备历史写成 dummy id ⇒ 首版 96-id 从第 49 位漂移；修复 = warm 后逐 lane `reset_slot()`；
  ② 非 PLE 模型（moe35b/dense27b）`ple` 对象存在但 `stage_` 为空，`ple->stage()` 空解引用 ⇒ gate3 `0xC0000005`；修复 = 所有入口 `present()` 守卫。
  实测（新 v6、static+profile_long）：96/512 ids 与 eager 逐位（`631CC9FD…`/`4BAF6CB2…`）；launch 48+→1、host_submit 10–19→2–8 ms；稳态 tail6 17.8(WG) vs 17.0(eager) ms ⇒ **不退化也也不提速**，瓶颈转 GPU kernel。遗留：捕获期多付一次 2.33 s pivot（应用启动期静态 seat 计划跳过）。

未完成（按优先级）：
0. ~~提交 P4.2e~~（完成：`6685e21ba`，gate_tests 5/5）。
1. ~~恢复后第一轮验证~~（完成，2026-12-08 19:00–19:05：默认/static 守卫行放行 + 96-id 同 sha + gate3 GATE OK + PPL + gate_tests + audit，无卡死）。
2. ~~**P4.2b**~~：完成（§6.8，启动期安装永久划分；static prefill 28.8/26.6→53.2/52.4）。
3. **P4.2d**：profile 采集协议（多提示 × ≥目标长度，归一合并）；工具 `tools/qwen4exp/expert_profile.py` + 协议 §5.14 已就绪（84.34% 复现、merge in-sample 99.13%），**GPU 采集与端到端待做**；验收 france/compiler 512 稳态 ≥75 tok/s 且不退化。
4. **P4.3''** ~~PLE flag 化 + T=1 window 图~~（完成 opt-in，§6.6；性能中性）；§6.7 GPU kernel census 完成（eager/wg busy 13.92/14.29 ms、idle 10.63→1.20 ms）⇒ **下一步 P4.4''(a) kernel 时间削减**：先做 lm_head `q5_simt` GEMV、MoE `gate_up`/`down`、`lin_group` M=1 GEMM 三个最大项，再做 (b) 异步发射/重叠。
5. 100 tok/s 收尾：P6.1 rank-major（host 读字节 ≤50 MB）、profile 命中率、prefill 3,000–3,700、35B 覆盖、P10.3 逐层对比、P11 三模型回归。

## 5 可执行计划（下一会话直接照做）

**Step 0 复测与 MoE 斜坡（P4.4b，已完成，2026-12-09 上午）**
1. 真基线：默认 env（**不覆盖** `NINFER_BUDGET_EXPERT_MB/HOST_ARENA_GIB/HOST_PIN_GIB`；`FILL_THREADS` 不设）
   + static + `profile_long` + `NINFER_WINDOW_GRAPH=1`，512 臂 → **97.3–98.3**、tail3 token 9.4–9.5 ms、ids 逐位。
   旧 env（15000/arena32/pin29）慢 ~1.5–2 tok/s 且 14 次里 3 次早期 `0xC0000409` ⇒ 弃用。
2. `NINFER_FUSED_ROUTE` 逐对 n=6 **Δ=+0.03±0.45 tok/s ⇒ 否证**，保持 opt-in。
3. 默认多线程 preheat **4.70 s (6.08 GB/s)** vs 单线程 30–32 s ⇒ 不设 `FILL_THREADS=1`。
4. 新 nsys 轨迹 `.temp/p48/cur512.sqlite`（解析脚本 `.temp/p48/an512.py`、`an_earlylate.py`、`clock_run.py`）：
   busy 9.3–9.8 ms、gaps 1.39 ms；**decode 前 ~120 token 的 MoE 斜坡**是 97.7 与稳态 ~105–106 tok/s 的全部差额。
5. **下一刀（按序）**：① 斜坡归因——先修 `NINFER_MOE_BLOCK_DEBUG` 在 decode 上的空 `up_jobs_gbs/down_gbs`
   （`src/ops/moe/ggml/ggml_experts.cu:2943-2960` 只在 grouped 填），按 token 打印 host-leg 读字节/命中，对比
   early/late；② MoE bit-exact 优化（down slot ILP → gate_up 2-row warp → `dot32<3..10>` 向量化，见 host-budget
   §17 G），每项独立 A/B + 96/512 逐位 + gate3；③ 若斜坡 = host 读/页预热，评估启动期预热（pre-touch host tier
   或预发布 seat 表）。注意 100 tok/s 的 `decode speed` 口径是**全 run 平均**（含斜坡），尾部稳态已 ~105–106。
6. **重启恢复后先做（2026-12-09 09:0x 卡死中断的续）**：① `Get-Process ninfer*` 必须为空、`nvidia-smi` 干净
   （僵尸只能靠重启清）；② 编译工作区 P4.2g 修复并确认 LNK1104 消失：`cmake --build build-win --target
   ninfer -j 12`（09:0x 已验证 build OK，失败路径打出 `[preheat] fatal:`）；③ 复跑 512 基线（默认 env、
   static+profile_long+wg）确认 97–98 同级、ids `4BAF6CB2…` 逐位；④ **紧接着先跑门禁**（盘新鲜时：
   `gate3 -Model all -Ppl` + `gate_tests` + audit，约 4–5 个引擎），再跑多引擎 A/B；⑤ pool-17500 A/B 补到
   n=6（`.temp/p48/ab_budget.py`），盘不稳期可先用 `NINFER_HOST_PRELOAD=0` lazy tier（`.temp/p48/ab_preload.py`）
   或低并发 fill（`NINFER_HOST_FILL_THREADS/DEPTH`，`.temp/p48/ab_fill.py`）；⑥ P4.2g 修复的成功路径门禁 +
   提交（工作区已含补丁）；⑦ 决定 static 臂默认 ask 17500（改代码默认前需 non-static 臂 A/B，见 host-budget
   §18 A）。运行时控制每 boot 引擎启动次数（本 boot 第 6 次开始退化）、轮次间隔 ≥10 s，stall 后先看最后
   bank 行、不要反复 taskkill。

**Step A 验证新 v6（10 min）**
1. `Get-Process ninfer*` 必须为空；`nvidia-smi` 干净。
2. 等第二版重转完成（`.temp\p46\conv_v6c.cmd` → `convert_flash_next_v6c.log`，末行 `EXIT=0`）。
3. 跑 8-token smoke（模板见 §1）→ 看 `[ple]`/`banks=`/`generated ids` 或 `missing Use`/q8 shape 报错。
4. 若通过：跑 96-token（France prompt、`--greedy --kv-dtype fp8 --max-context 2048 --print-token-ids`）→ 对 sha `631CC9FD…`。
5. 记录到登记册 P12.1 行并提交（`fix(qwen4exp): keep attention parents separate outside the fused geometries`）。

**Step B P4.2b prefill（半天）**
1. 复现：static 臂 96/512 臂 prefill 27–28.6 对比默认 36–38。
2. 先改 pivot 时机：把 `pivot_install/pivot_partition` 挂到 prefill 完成回调、首 token 前 transition；`--max-new 24` 不再含 pivot。
3. 再查预填：`[preheat]`/`[pivot]` 的 RAM/SSD 拆分；试着按 bank 顺序 fill、限制并发、`posix_fadvise`/PageCache 预热；目标 prefill ≥34。
4. 验收：static 96/512 prefill ≥34、decode 不退化、96-id 逐位、gate3 GATE OK。

**Step C P4.3'' window graph（1–2 天，关键）**
1. 先做 P4.3''a（PLE flag 化）：把 `ple/gpu.cpp`、`ple_state.cpp` 的 `cudaMemcpyAsync + event + synchronize` 改为 window 起点后台读 + mapped flag（对标 Strata `verify.cpp:428-435` 的 early PLE flag）；契约写进 `ple_layer.h`；用 gate3 + PPL 验证默认路径逐位。
2. 再做 T=1 window 图：在 `decode.cpp` 的 ordinary round 里包住「48 层 body」一次 BeginCapture/EndCapture（ThreadLocal 流），**capture 内不得有** `DeviceContext::synchronize`、`expert upload wait`、H2D pageable memcpy；图键用 slot 表指针集 + PLE ring 指针 + 层号。
3. 验收：capture 成功（`[window-graph] captures=1` 类日志）、replay 有效、96-id 逐位、稳态 ≥13.2 ms 不退化。

**Step D P4.4'' 异步发射（1 天）**
1. 把 window 图 launch 移到独立主机线程（`std::thread` + 环形队列），主线程在等待窗口里做 PLE window 读/下一 token 的路由准备。
2. 验收：`cudaGraphLaunch`/token 48+→1–2；host_submit 不升；稳态向 10 ms 靠近；900 token 长生成不劣化（profile 协议同时上线）。

**Step E 收口 100 tok/s**
- 若 window 图后仍是 ~11–12 ms：量 host 读字节/命中率（P6.1 rank-major、pool 预算），把 host 读压到 ≤50 MB/token 并完全重叠；再评估 MTP（用户要求本机不启用 MTP 达 100，仅作对照）。

## 6 Strata 源码索引（qwen4 参考）

- `engine/src/core/verify.cpp`：`Verifier::capture`（BeginCapture/record_window/EndCapture/GraphUpload）、all-resident 选择（1378-1404）、doorbell 发布/flag（`doorbell_publish`/`doorbell_publish_res`/`raise_flag_b_ordered`）、PLE early flag 注释（428-435）、`STRATA_VERIFY_*` 开关。
- `engine/third_party/strata-llama/src/models/qwen4exp.cpp`：qwen4exp 模型实现（llama.cpp 分叉；60,259 B）。
- `engine/src/core/expert_source.cpp`（专家源/上传）、`engine/src/core/pinned.cu`（pin 预算/`arena_unregistered`）、`engine/src/program/generate.cpp`（decode 主循环）、`engine/include/strata/core/geometries/flash_next.hpp`（几何）。
- `docs/DETAILS.md:295-298`（`STRATA_ARENA_PIN_GIB=29`、`PIN_BY_NEED`、`PARTIAL_PIN_GIB`、`RESIDENT_PIN`）；`docs/bench-results/2026-11-29-community-rtx-4090-qwen3-8-flash-next-iq3-xxs/README.md`（148.3 tok/s 含 MTP）；`docs/bench-results/2026-11-22-…-ud-iq3-xxs/README.md`（174.5）。
- ninfer 对应锚点：`expert_stream.cpp`（`publish_split_run`/`pivot_*`/`ensure_split`）、`host_expert_residency.h` + `model_instance.cpp`（seat plan/pin/alias）、`ffn.cpp`（`LayerGraphs`/`all_resident_run`/split 分支）、`text.cpp::run_layers`（层循环/PLE apply/commit）、`decode.cpp`（ordinary round、唯一 `device.synchronize`）、`ple/gpu.cpp`、`ple_state.cpp`、`layer_capture.h`。

## 7 风险与操作规范（血泪教训）

1. **GPU 残留进程会把后续 CUDA init 拖死**：`Get-Process ninfer*` 非空时不要启动新 run；`Start-Process` 超时必须确认进程真的退出（`taskkill /F` 后仍可能残留内核对象）。**`ninfer --help` 也会 init CUDA**，不能当纯 CPU 探针；纯 CPU 探针用 `cmd /c echo`。机器多次「卡死-重启」的根因是残留 CUDA 上下文，不是 WHEA（事件仅开机出现）。
2. **不要开 partial pin**：32,018 MiB tier + 29 GiB pin 前缀混用时，pageable 尾部预填会挂死（v2_def/v4 多次复现）⇒ 默认臂必须整块全 pin；只有 mapped alias 静态臂才用 29 GiB cap（P4.2c 已按此实现）。
3. `cudaHostRegisterMapped` 只接受 ≤ BAR1≈32 GiB 的 pinned 前缀；>32 GiB 被驱动拒绝。
4. `$env:X=''` 不是清空环境（会留下空字符串，`getenv` 仍非 null）；清环境用 `Remove-Item Env:\X`。
5. 96-token profile（`profile3.bin`）不要用于 256+ 生成；用 `.temp\p37\profile_long.bin`，或按 P4.2d 协议重采。
6. 性能测量时不要开 `NINFER_STAGE_TIMING` 之外的 fprintf 探针；`[stage] round` 只留稳态窗口，丢弃 warm-up 与 pivot 窗。
7. A/B 协议（已定）：逐对交替、先丢一次预热、报每对差均值/sd、n≥6；不能拿冷启动首跑当基线（P4.8 教训）。
8. 每次改动后：`gate3 -Model all -Ppl` + `gate_tests` + `audit_model_boundaries`；库移动/头文件重排必跑 `gate_tests`。提交用 Conventional Commit（`feat/perf/fix/docs/…` 小写）。
9. **29 GiB 级 pin 不是"试试就知道"的操作（2026-12-08 两次硬关机）**：空闲物理内存低于 allowance
   （`phys-12 GiB` 与 `commit-4 GiB` 的较小者）时，任何 pinned 请求都可能把整机挂死，且恢复需要硬关机。
   现在引擎会在分配前拒绝（P4.2e），但**操作侧仍要守**：跑 static/mapped 臂前先确认 `Get-Process ninfer*` 为空、
   `nvidia-smi` 干净、free 物理 ≥ 45 GiB（static 臂 allowance 需 ≥ 30 GiB），并先看日志里的
   `[ctl] host memory guard` 行。卡死后的现场不要反复 `nvidia-smi --gpu-reset`/`taskkill`：那只清 GPU 对象，
   CUDA 栈和残留进程仍会把下一次 init 拖死；能重启就重启，不能重启就先只做纯 CPU 工作（编译/文档/单测）。
10. **R: 卷（ZHITAI TiPlus9100 2 TB 裸 NVMe）的 preheat stall（2026-12-09，P4.2g）**：两次现场——
   08:29 本 boot 约 25 次引擎启动（每次 preheat 读 26–28 GB）后在 `[preheat] bank 70/144` 停住；
   09:0x 本 boot 第 6 次启动（前 5 次共 ~130 GB）后在 bank 44 打出
   `[preheat] fatal: ... lane read did not complete within 60000 ms`（P4.2g 修复生效，旧行为是
   std::terminate 无 fatal），但进程 teardown 仍卡在 pending I/O（3.5 GB WS + GPU 5.68 GiB 残留、
   taskkill 报成功但对象不可杀，唯一恢复=重启）。退化期间 Windows 无 disk/Ntfs/stornvme 错误事件，
   另一进程 256 MB 读也超时。操作/代码应对：① **重启后先门禁后 A/B**（盘新鲜时先跑 build+基线+
   gate3/gate_tests/audit，约 4–5 个引擎，再跑多引擎 A/B）；② 盘不稳期用 **`NINFER_HOST_PRELOAD=0`
   lazy tier**（启动不读 26 GB 补集，A/B 脚本 `.temp/p48/ab_preload.py`）；③ 低并发 fill：
   `NINFER_HOST_FILL_THREADS`（默认 8）/`NINFER_HOST_FILL_DEPTH`（默认 32），A/B 脚本
   `.temp/p48/ab_fill.py`；④ stall 后先看日志最后一行 bank，**不要反复 taskkill**（只会固化僵尸）；
   ⑤ 僵尸会锁住 `build-win\apps\ninfer.exe`（LNK1104），重启前无法重新链接；⑥ E:（TiPro7000，
   635 GB 空闲）拷 artifact 是最后手段，本轮按用户要求未执行。

## 8 交接检查单

- [x] 源码回滚到 HEAD（strip WIP 已归档补丁 `.temp/p45/strip_wip_20261208.patch`）
- [x] `ninfer.exe` 已按 HEAD 重新构建（`BUILD_OK`）
- [x] §6 路线修正文档 + 登记册 P4.3/P4.4/P12 + 本交接文档
- [x] 新 v6 加载验证（24-id 逐位、96-id sha `631CC9FD…`、PPL 58.1452 + dump `e54f9cb1…`、decode 33.2 / prefill 37.9）
- [x] 计划 HTML 同步（P4.3/P4.4 改为 P4.3''/P4.4''，新增 P12 phase）
- [x] P4.2e 启动内存守卫：代码 + 单测（`ok`）+ 引擎重编译（17:35）+ host-budget §14
- [x] 提交（守卫 + 文档）：`6685e21ba`
- [x] 恢复后第一轮 GPU 验证（2026-12-08 19:00：守卫放行 + 96-id 同 sha + gate3 GATE OK + PPL + gate_tests 5/5 + audit 0，无卡死）

## 9 关键决策记录（为什么是现在这条路线）

1. 先做静态放置 + host 腿发布（P4.1b/P4.2a）而不是直接冲 CUDA graph：demo 证明 host_submit 是杠杆（44–56 ms），且整步图在 PLE 模型上本来就不可用（`program_impl.cpp:118` ⇒ `use_cuda_graph && !ple`）。
2. 每层 MoE 图（P4.3'）中性：层内只有 MoE 区域可 capture，48 次 GraphLaunch 依旧，说明发射数不是唯一瓶颈；真正省的是「整窗一张图」。
3. 整层 strip 图否证：层内 PLE/专家上传等待必须先从「stream 同步」改成「图内 flag」，这是 Strata 用 doorbell 表达等待的原因；照抄 hy4 的两半图不成立（且 hy4 不是本模型）。
4. 100 tok/s 不以「完美 profile」为前提：P4.2d 是保障，不是主路线；主路线是 window 图 + PLE flag 化 + 异步发射 + host 读压字节。

## P3 / P7 收口（2026-12-09 20:5x）

- **P3.2 完成（按 canonical 路线实测）**：decode 每 token H2D **5.81 MB**（212 token 窗口 1,231.6 MB），
  远低于 ≤70 MB 目标；133 MB 是默认动态臂的数，不是已交付配置。
- **P3.3 完成（机制已由 P3.7 覆盖）**：`attach_split()` 用 profile 的 gate bank 行播种 `hot_score_`，排序直接按热度；
  `cold_rank_` 只在无热度时 tie-break，额外接线无收益。
- **⇒ P3 全部关闭**（P3.0/P3.1/P3.4/P3.5/P3.6/P3.7 此前已完成，P3.2/P3.3 本轮收口）。
- **P7 完成（否证）**：4K prefill ≥3,000 tok/s 在本架构不可达——地板 ≈2.0 s ≈ 2.0k tok/s（内核 886 ms + 主机腿 0.87 s，
  routing 依赖串行且共用同一 DDR5 带宽）。2026-12-09 按当前 canonical 路线复测 4,052 token：
  `summary prefill speed = 2.00k tok/s`、model elapsed 2.0 s、wall 17.89 s、exit 0。再快只剩换硬件
  （≥64 GB pin 全补集 / 更高带宽）或改数值（FP8 host tier，过不了逐位门禁）。详见
  `v13-prefill-campaign-report.md` §4 与登记册 P7 段。

## P6 decode 验收（2026-12-09 21:0x，重启后冷机）

按 P6 口径（三次取中位、逐位）在 canonical 静态路线（pool 18223 + static placement + alias + window graph +
low-fill）上跑 3 次 `--max-new 512`（实际 212 token 遇 stop-token）：

| run | decode | tail3 | 212-id sha256 |
|---|---|---|---|
| 1 | **100.4 tok/s** | 9.57 ms | `4baf6cb2…` 逐位 |
| 2 | **101.1 tok/s** | 9.57 ms | `4baf6cb2…` 逐位 |
| 3 | **100.7 tok/s** | 9.57 ms | `4baf6cb2…` 逐位 |

- **中位 100.7 tok/s ≥ 100 ⇒ P6.3 验收通过**；24-id 序列 `760 1156 … 895` 与 212-id 全部逐位；cleanup 0 / fatal 0。
- P6.1 指标：1 次图发射/token（≤200）、`host_submit=0.2–0.4 ms`（≤12 ms）、`wait=9.6 ms`（≥3 ms）。
- P6.2：host 腿实测 0.2–0.4 ms/token（`[tphase]`），CPU 核绑定无收益空间；专家预取复用 PLE 抽象已落地。
- 证据：`.temp/p48/p6_acceptance.txt`、`.temp/p48/anchor_512_headroom.log`。
- 机器状态注记：同配方早前读到 96.0 tok/s（低状态，见 host-budget §20），今日冷机三次 100.4–101.1；
  内核与 ids 完全相同，属状态差异而非回归。

## P5 发射合并收口（2026-12-09 21:0x）

- **P5.1 完成**（`fb118574b`）：四路输入投影一次发射；映射基线 1,115 → 971 次/token，96-id 逐位、门禁绿。
- **P5.2 完成**（`45356c0b9`）：`expand_placements` 3→1/层（925 → 905 次/token）；`swiglu_pair_tail`
  并入 routed gate_up 评估后不排期（协作式内核、47/940=5% 节点、收益 <1%）。
- **P5.3 完成（撤回+清理）**：≤200 目标撤回；1,536 诊断桶已删；去发射数的正解 CUDA graph 已由
  window graph 落地 ⇒ **decode 每 token 一次图发射**。
- 复核门禁：`gate3 -Model all` GATE OK（23.7/221.4/48.7，ids exact）；512 锚点 decode 99.9 tok/s、
  212-id sha `4baf6cb2…` 逐位、cleanup 0 / fatal 0。
- 依据：`docs/maintainer/qwen4exp-decode-launch-fusion.md` §0/§7/§9；登记册 P5 段。

## P4 线收口与 P7 复核（2026-12-09 21:0x）

- **P4.1b 完成**（静态落座，canonical recipe 使用）；**P4.6a Slice A alias 保留**（+4.8%，canonical 使用）；
  **P4.8 否证**（预测环 Δ=0.00±0.23）；**P4.9 否证**（见下）。
- **P4.9 4K A/B（同 boot）**：base **1.92–1.93k tok/s / 2.1 s**、plan 未限座 **1.67k / 2.4 s**、
  plan+限座修复 **1.80k / 2.3 s**；first id 三臂均 760。机制：计划在层末 D2H 40,500 id + `cudaStreamSynchronize`
  + 落座/预取，新增 host 腿长于可隐藏的 attention+router 窗口；未限座还因 seated 274–978 > cap 225 自我驱逐。
  修复（按 `resident_capacity` 限座）只保留在 opt-in 路径（默认关）。
- **P4.6a S3 不排期**：decode 侧 window graph 已把每 token 收敛到一次图发射、host 不再逐层读路由；
  prefill 侧等价物就是本轮否证的 P4.9。
- **P7 复核（回答「调度后 2 s 应该不是了」）**：不是。4K 今天实测 **1.92–2.00k tok/s（2.0–2.1 s）**，与 v13
  战役的 ≈2.0 s 地板一致；调度形式改变不了「每层 254 MB × 48、routing 依赖串行、同一 DDR5 带宽」。
  要动它只有换硬件（≥64 GB 可 pin 主机内存 / 更高带宽）或改数值（FP8 host tier，逐位门禁不允许）。
- 门禁：`gate3 -Model all` GATE OK（23.6/220.2/49.6，ids exact）；4K 首 token 760 两臂一致。

## Qwen4-35B D1 基线分解（2026-12-10）

- D1.0：`ninfer_bench` 跑 35B v17 第一次 prefill 即 bad allocation（各尺寸、开关家族默认均复现；CLI 正常）
  ⇒ bench 产品路线 35B 分配问题，按用户要求放到 D6 口径对齐。
- D1.1（CLI + nsys，发布版 `R:\infer\ninfer.exe`，因 nsys 无法启动 H: junction 目标）：
  decode 窗口 0.654 s/64 token = **97.9 tok/s**；相邻整步图间隙 0.85 ms；**H2D 27.71 MB/token（1.17 ms）**；
  host 同步 137×stream（424.9 ms）+413×event（77 ms）；MoE `routed_swiglu_down/gate_up` 占 GPU 时间 71%。
- D1.2：VRAM 26,496 slots（23,184 MiB）/host 4,224 slots（3,696 MiB）/slot 896 KiB；理论 580 MiB/token 全 miss
  ↔ 实测 27.71 MB ⇒ 命中 ≈95.2%。
- D1.3/D1.4：差异表与 180 tok/s 差距账（MoE 内核、host 等待、H2D、MTP）落审计 §11；证据
  `.temp/p48/nsys_budget.py`、`.temp/p48/nsys/dec35bR.nsys-rep`。

## 全量构建与正式发布（2026-12-10 00:0x–00:2x）

- **prefill 修复收口（D0.8）**：startup headroom 显式 < 768 MiB 时抬回 1024 MiB 并警告
  （256 MiB 只换 +1.4 tok/s decode，却让 4K prefill 崩到 123–174）；`NINFER_ALLOW_SMALL_HEADROOM=1` 可关。
  默认 3.8：decode 97.7–100.1 / 4K prefill 1.98–2.02k；35B v17：decode 60.3–79.9 / prefill 140.7–143.6。
- **全量构建 424 个目标 EXIT=0**。修复了仓库里 **P2.7 改名遗留的构建断点**（均为既有问题，早于本项目）：
  `tests/models/qwen3_5/tests.cmake` 与 `bench/models/qwen3_5/benchmarks.cmake` 仍引用已删除的 `qwen3_5`
  命名空间 → 从 CMake 移除（替换件在 qwen3_8_flash）；`bench/ops/gated_delta_net_bench.cu` 仍用已移除的
  GDN chunked 模板参数 → 关闭该微基准（微基准不随发布）；`ninfer_core` 的 expert_cache 引用
  `artifact::DirectReadState` 导致只用 `ninfer_core` 的 21 个测试链接失败 → 测试目标补 `ninfer_artifact`。
- **门禁**：`gate3 -Model all -Ppl` GATE OK（qwen4exp exact 73.1 / moe35b 225.9 / dense27b 49.8；
  PPL 58.1452、dump `e54f9cb1…`）；`gate_tests` 6/6 PASS。
- **发布**：`R:\infer`（product，4632 文件，VERSION `v1.0.0-rtx4090-2417-g393981df7`，SHA256SUMS 齐备）；
  `R:\infer-qa`（product + diag-moe / diag-cpu-partial / diag-second-engine / `ninfer_bench.exe`，4636 文件）。
  打包脚本需在 **pwsh 7** 下运行（cmd 里的 Windows PowerShell 5.1 继承 pwsh 7 的 PSModulePath 后
  `Get-FileHash` 找不到）。
- **官方基准首测（D0.9，进行中）**：3.8 默认 `ninfer_bench` `pp4096 = 1454.6 ± 9.2`、`tg128 = 18.5–57.2`
  （maxctx 129 时 57.2；512/8192 时 17.9/18.5）；同二进制 CLI 为 decode 91–98 / 4K prefill 1.98–2.02k。
  先对齐 bench 与 CLI 口径（显式 KV capacity、context cache 关闭、corpus 路由），再以 bench 作为 D5 唯一验收口径。

## 家族默认配方（2026-12-09 23:xx，代码内置）

canonical decode 配方不再需要环境变量块：`model_instance.cpp` 在 artifact 配置解析后调用
`apply_family_decode_defaults()`，对 **Qwen4Exp（Qwen3.8-Flash-Next）** 与 **Qwen4_35B** 两个家族
（其余家族不动）在内置：static placement / mapped host tier（alias）/ 19000 MiB expert budget /
256 MiB startup headroom / window graph / upload turns 8 / upload stage 1 / expert layer window 1 /
moE row block 64 / host fill 2x8；若 artifact 目录存在 `expert-profile.bin`（或 `<stem>.profile.bin` /
`profile.bin` / `profile_long.bin`）则自动启用 static seats（找不到则保持动态放置，绝不启用无 profile 的
静态座位——那会掉到 9.6 tok/s）。**`NINFER_FAMILY_DEFAULTS=0`** 关闭全部默认，便于 A/B。

**startup headroom 保持框架默认 1024 MiB，不覆盖为 256**：256 在 decode 上只多 ~1.4 tok/s（100.1 vs 98.7），
但会把 4K prefill 从 2.02k 崩到 123–174 tok/s（pool 17267 / host seats 45300 vs 16499 / 46752，
`[ffn] route` 17–25 → 310 ms/layer）。decode-only 运行仍可显式传 `--startup-planning-headroom-mib 256`。

实测（本机，2026-12-09 重启后复测）：
- 3.8-Flash-Next（v6 artifact，无 env、无 CLI 调参）：**默认 decode 97.7–100.1 tok/s**（多次：97.7/98.2/98.5/100.1，
  随机器状态；tail3 9.57–9.63 ms）；**默认 4K prefill 1.98–2.02k tok/s**（headroom 1024 口径，本机健康状态）。
  PPL 门禁 58.1452 / dump `e54f9cb1…`、gate3 三模型 ids 全绿不变。
- Qwen4-35B-A3B v17：默认（无 env）**decode 60.3–79.9 tok/s**（改前默认 31.8），prefill 140.7–143.6（改前 23.0）。

## 战役收口（2026-12-09 21:4x，P11）

三模型全回归 + 收口文档已完成，详见 `docs/maintainer/qwen4exp-decode-campaign.md`：

- `gate3 -Model all -Ppl` → **GATE OK**（qwen4exp 23.1 / moe35b 220.6 / dense27b 49.4，24-id 全 exact；
  PPL **58.1452**、dump `e54f9cb14ec24e33`）；`gate_tests` **6/6 PASS**；audit **0**。
- canonical 512 decode 三次：**99.8 / 100.6 / 100.5 tok/s（中位 100.5）**，tail3 9.57–9.63 ms，
  212-id sha `4baf6cb2…` 三次逐位。
- 4K prefill：**2.01k tok/s**（model elapsed 2.1 s，首 token id 760）。
- 遗留（非本轮）：P9.2/P9.3 模板逐 id/字节对拍（受阻：本机无 jinja2/HF tokenizers/llama.cpp；参考资源已就位）、
  P10.3 35B 退化输出根因（llama.cpp 逐层对比待补）。

**P2/P3/P4/P5/P6/P7 全部关闭**。证据：`.temp/p48/p11_regression.log`。

## 新项目：Qwen4-35B / q4lite 上游移植（2026-12-09 立项，23:xx 策略修订）

- **策略修订（用户明确）**：不自建参考模型/参考二进制；直接按逻辑移植上游 kernels/flow control，
  运行既有 **`qwen4_35b_a3b_ud_q4_k_xl_v17.ninfer`**。上游 v0.2.29 源码（`.temp/strata-0229/`）只作移植来源；
  若需运行 Strata，用其源码 + 安装脚本，不自行做 trunk40/pack/.strata 转换。
- **v17 基线**：默认 env decode 31.8 / prefill 23.0；canonical 静态 flags **decode 63.0 / prefill 140.5**
  （gpu_span≈15.6 ms/token；VRAM pool 18900 MiB、host arena 3240 MiB、host tier 4224 槽）；
  +35B profile 播种 62.8/149.0（无额外收益）。目标 decode 180–250、prefill >5,000。
- 下一步 D2–D5：每层 host 往返/上传 turn、expert/MoE native int8 内核、QSA/GDN 内核、MTP（nextn）与 DFlash2、
  sm89/CUDA13.5 调优。



- **目录边界（硬性）**：Qwen4-35B 专有代码只放 `src/models/qwen4_35b/{q4lite,frontend,load,config}` +
  独立 `apps/ninfer-q4lite`；**不碰** `src/models/qwen3_8_flash`（Qwen3.8-Flash-Next/qwen4exp 线）。
  聊天模板是该模型族专用：`src/models/qwen4_35b/frontend/chat_template.jinja`（从本机 GGUF
  `tokenizer.chat_template` 提取，11,593 B，sha256 `87063dc1…`）。计划：`qwen4-35b-q4lite-port-plan.md`。
- **S1 进行中**：v0.2.29 源码逐文件并行拉取（`.temp/strata-0229/`，4,003 文件；大包通道本机被限速，
  raw/24 并发可用）；到齐后本机构建 q4lite 参考并复现 3090 级 165 tok/s / 3,216 prefill。


- 上游 Strata 已从本地参照 `8db8753d5`（0.1.71）走到 **v0.2.29**（2026-12-08；文件 +1,619/−922；0.2.x 移除了
  `engine/third_party/strata-llama`）：新增
  **q4_lite 专用引擎**（143 源文件，Mode A 权重全驻留）、Qwen4 MTP 新草案层（nextn sidecar→runtime）、
  Qwen4 DFlash2（RadixArk pack、`--draft-tap block-input`、sm75+ NVIDIA）、spec/ubtree/pack_bpe_codec、
  serve/chat-template 修复、大量 kernel/调度更新。
- **目标产物 = 本机 `Qwen4-35B-A3B-UD-Q4_K_XL`**（R: 已有两卷 GGUF + MTP sidecar + PLE IQ4_NL 表，无需下载）。
  参考（Q4_K_XL，0.1.73/PR#7774）：3090 24GB **165.0 tok/s / 4K 3,216 / 16K 3,730**（8,056/10,240 专家驻留）、
  4070 12GB 132.6、5090 32GB **232.9→293.2（MTP）/ 7,136 / 8,409**；本机 4090 预期 **decode 180–210（无 MTP）/
  220–260（MTP）、4K 4,000–5,000、16K 4,500–5,500**。用户目标 decode 180–250、prefill >5,000 与该参考一致。
- 本机现状（默认引擎 + Q4_K_XL）：decode 36.7 / prefill 25.6；根因是 Q4_K_XL 专家 ≈18.5 GiB 放不进 24 GB。
- 审计与逐项移植清单：`docs/maintainer/qwen4-35b-strata-port-audit.md`（Q4-01..95）。策略 **C→A**：
  先上游源码参考构建验证 IQ3_XXS+MTP 配方，再接入 ninfer，最后 sm89/CUDA13.5 调优。
- 依赖：本机 UD-Q4_K_XL 两卷 GGUF（已实测）+ MTP published sidecar（R: 已有）+ q4lite v0.2.29 源码拉取
  （GitHub 大包通道限速 ~5–17 KB/s、HF 大文件 stall；raw/代理逐文件可通，engine/ 目录并行拉取）。
