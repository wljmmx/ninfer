# P4 设计：把 token 步做成可 capture 的（静态放置 + 设备侧寻址）

日期：2026-12-06 · 前置：`qwen4exp-decode-p3-measurement.md`（P3.0 实测：host 是节拍器）

## 0 结论先行

P3 的测量把 100 tok/s 的障碍定位在 **host 提交**（`host_submit=44–56 ms/token`，GPU 只干 9.87 ms）。
本文件记录 P4.0 的可行性验证与随之确定的实现路线：

- **capture 确实能一次性拿掉 host**：同一个引擎跑 dense 27B（无专家池，图能成立）时
  `[stage] round: host_submit=0.1 ms gpu_span=34.3 ms wait=34.3 ms`，而 qwen4exp 是
  `host_submit=44.0–56.2 ms ≈ gpu_span`。同一份代码，差别只在图能不能成立。
- **图不能成立的原因是「步内要同步取专家」，不是模型大**：日志原文
  `[graph] skipped: layer needs host fetch (pool cannot hold every layer; the split path's stream sync is illegal inside a capture)`。
- **两级容量恰好覆盖全部专家**：`[budget] experts: gpu=24704 host_cache=49024 … of 73728`，且
  `24704 + 49024 = 73728`。也就是说：如果池与 host tier 的放置是**静态的**，每个专家都有一个**固定地址**，
  步内不需要任何搬运，图就合法了。
- **host 地址可以被 GPU 直接寻址**：`NINFER_HOST_FULL_PIN=1` 下 `[host] arena mapped … host=0000000233000000
  dev=0000000233000000 device_accessible=1`。别名机制仍在，只是默认不发布（`ee99f579d` 为 prefill 关掉的）。
- 代价已量化：内核直读 mapped host 是 **11.88 GB/s**（`tools/pcie_read_probe.cu`），而 H2D 暂存是 22.89 GB/s。
  所以「静态放置 + 别名」在 decode 上换来的是 **零 host 提交 + 读延迟变高**；prefill 继续走暂存。

## 1 为什么现在是这个形状（读代码得到的三个事实）

1. `IndexedExpertMatrix::resolve`（`src/ops/moe/kernels/cuda/groupwise_int/expert.cuh:88-104`）已经支持
   **host 腿**：`if (host_flags != nullptr && host_flags[expert] != 0) { const auto offset = host_offsets[expert];
   return {host.codes + offset, host.high ? host.high + offset : nullptr, host.scales + offset, 0}; }`。
   即：内核在**运行时**用设备内存里的 `host_flags/host_offsets` 选地址，**不需要主机重编参数**。
2. `src/core/weight_bank.h:143-156` 写明了这套数组的契约：「All five are null on every existing path.
   The kernel tests `host_flags` alone, so the publisher must set the other four whenever it sets that one.」
   —— 机制在，缺的是**发布者**。
3. 池与 host tier 的落座目前是**按步重排**的（window 语义），所以地址每步变化，图无法成立；
   `[experts] host tier slots=49024 (49024 routed + 0 read-ahead) … form=gate/up/down` 说明两个 tier 是
   互补切分，天然可以做成静态放置。

## 二点五、每 token 的 host 明细（P4.0b，实测）

`[stage] round` 说 host 每 token 花 44–56 ms，这一节回答「花在哪」。数据源是同一份 decode 轨迹
（`.temp/p1/nsys_dec40`，40 个 decode token + 55 token 的 prefill），SQL 在 `.temp/p1/api_budget.py`
与 `.temp/p1/copy_sizes.py`。

CUDA runtime API 合计 **9,272 ms / 144,277 次调用**，其中启动期一次性项 5,811 ms（`cudaHostRegister`
1 次 3,978 ms、`cuLibraryLoadData` 1 次 1,377 ms、`cudaHostUnregister` 328 ms、`cuLibraryUnload` 128 ms），
剩下的按时长排：

| API | 调用数 | 合计 CPU | 每次 | 摊到每 token |
|---|---|---|---|---|
| `cudaMemcpyAsync` | 11,584 | 1,132 ms | 97.8 µs | **290 次 / 28 ms** |
| `cudaEventSynchronize` | 1,147 | 979 ms | 853 µs | 29 次 / 24 ms（是等待，不是 CPU） |
| `cudaLaunchKernel` | 45,153 | 478 ms | 10.6 µs | **1,129 次 / 12 ms** |
| `cudaMemcpy`（同步） | 508 | 271 ms | 534 µs | 13 次 / 7 ms |
| `cudaStreamSynchronize` | 2,010 | 44 ms | 22 µs | 50 次 / 1 ms |
| `cudaMemcpyBatchAsync` | 1,192 | 32 ms | 27 µs | 30 次 |

H2D 拷贝的尺寸分布把 290 次拆开（同一次运行的 copy 活动表）：

| 字节 | 次数 | 说明 |
|---|---|---|
| **2,048** | **7,188** | **放置表（512 专家 × 4 B），每 (层, bank) 每步一次 = 123 次/token** |
| 461,056 / 705,280 / 922,112 / 423,168 / 525,824 / 474,368 | 282 / 252 / 236 / 206 / 168 / 148 | 专家本体（按量化类型变长） |
| 6,553,600 / 6,635,520 | 98 / 88 | 6.25–6.33 MiB 的批量拷贝（KV 页 / 暂存） |
| 4,096 / 4 / 20,480 | 144 / 136 / 100 | 环偏移表、计数器、掩码 |

**结论（P4.1 的直接理由）**：每 token 290 次 H2D 里 **123 次是 2 KiB 的放置表**，每次都跟着一次
`moe_expand_expert_placements` 发射。它的存在理由只有一个——放置会变。放置一旦静态，这 123 次拷贝 +
123 次展开发射、以及 `changed` 分支里的全部 host 记账一起消失；按上表的口径这是每 token
**约 12–15 ms 的 host 时间**（`cudaMemcpyAsync` 部分），是 44–56 ms 里最大的一块可单独摘掉的部分。

判决标准写进 P4.1 的验收：`[stage] round: host_submit` 必须从 44–56 ms 降到 **≤30 ms**，且
`cudaMemcpyAsync` 的每 token 次数从 290 降到 **<70**（只剩专家本体与 KV），同时 24-id / 4K-id 逐位。

## 2 路线（P4.1–P4.5）

**P4.1 静态放置**：把「本 context 的专家 → 地址」从按步重排改成启动时定一次。
- 池覆盖 `[budget] gpu=` 的部分（24,704，按热度取前 N），host tier 覆盖其余（49,024），
  两者合计 = payload（73,728），保证**全专家可寻址**。
- 热度来源：P6.1 的 rank 表（`expert_rank[]` 同 Strata）；没有 rank 表时按 artifact 顺序取前 N。

**P4.2 发布 host 腿**：静态放置完成后，`host_flags/host_offsets/host.codes/high/scales` 一次写满
（这正是 `weight_bank.h:143-156` 要求的「五个一起设」），别名在 decode 生命周期内保持发布。

**P4.3 步内零同步**：decode 步里删掉 per-layer 的 fill/upload 与 `cudaStreamSynchronize`；
预取（若有）只在两次 replay 之间由 host 发起，绝不进入 capture 窗口。
判定：`[graph]` 行从 `skipped` 变成 `capture measured`，且 `[stage] host_submit < 2 ms`。

**P4.4 回落**：capture 失败时保持今天的非图路径，且 24-id 逐位不变（P4.3 的开关必须可逆）。

**P4.5 验收**：24-id / 4K-id / PPL 58.1452 / dump `e54f9cb14ec24e33` 全绿；
`host_submit ≤ 2 ms`；decode 单流相对 21.5 有实质提升；prefill 不许退位（prefill 仍走暂存 + payload 级 arena）。

## 2点六、P4.1 实现规格（静态落座）

**问题**：host tier 是 window cache。一个尚未落座的专家在这次发布里是「absent」，落座后变成 host seat；
座位还会在专家之间搬（实测 bank 1 的 24 token：607 次位置变化，形如 \-1 -> 10737\（absent→host）、
\10793 -> 11007\（host 座位搬迁））。于是每 (层, bank) 每步都要重发 2 KiB 放置表 + 一次展开 kernel。

**事实**：两级合计恰好一人一座——\gpu=24704\ + \host_cache=49024\ = **73728** = payload，
且池的一侧已经在 \NINFER_EXPERT_RESIDENCY=hot\（默认）下把每个 bank 的窗口钉在 home run 上。

**方案**：\NINFER_HOST_STATIC_SEATS=1\（默认关，关时必须是零影响）
1. 池按 home run 固定每 bank 的座位（已有行为，不新增逻辑）；
2. host tier 给每个「池不持有」的 (bank, expert) **一次性**分配固定座位，此后不驱逐、不搬迁；
   \slot_of\ 永久返回该座位，\snapshot_slots\ 在第一个 decode 步之后不再变化；
3. 若 arena 装不下补集（启动日志 \[preheat] … refused\ > 0），模式必须回落到今天的行为并打一行说明，
   不允许静默降级；
4. 启动打印一行 \[host] static seats: N experts pinned to fixed slots, M banks, refused=0\。

**验收（可判定）**：同一 bank 的位置变化行数从 607 → **≤3**；每 token 的 2 KiB 放置表发布从 123 → ≤3；
\host_submit\ 从 44–56 ms → **≤30 ms**；24-id、4K-id 逐位不变；PPL 58.1452、dump e54f9cb14ec24e33 不变。
## 2点七、P4.1 的实测结论：churn 在池，不在 host tier

两个 arm 都跑了 `NINFER_SLOT_TRACE=1`（记录 bank 1 的每一次位置变化）与四道门禁，结论如下。

**1) 默认配置下 host 腿根本没被发布。** `publish_split_run` 的 `tier_usable` 取自 `host_->arena_device_base()`，
而默认 tier 是 `pinned-prefix` + `device_alias=none-by-design` ⇒ 指针为空 ⇒ 只发布池座位。
所以 `NINFER_SLOT_TRACE` 里 **host 位为 0**，607 次变化全部是池侧：absent→pool 305、pool→pool 203、pool→absent 99。

**2) 与 per-layer window 无关。** 去掉 `NINFER_EXPERT_LAYER_WINDOW=1` 重跑，仍是 607 次。

**3) 静态座位（`NINFER_HOST_STATIC_SEATS=1`）只在别名可用时起作用**：全 pin 下 host 腿变化 681→542，
`host→absent` 148→0，`[tier-backfill] evictions` 11,128→0；但默认配置下它什么也修不了（没有 host 腿），
并且会拒掉池内专家的 prefill 填充（`[upload-src] ssd 10.3→4250.8 MB`，prefill 34.6→32.4 tok/s），因此**默认关**。

**4) 真正的原因**：池只有相当于 48 个 bank 的座位（`[experts] banks=48 slot=1048576 pool=14829MiB`），
却要服务 144 个 bank；每层都要把该层的 256 个专家重新落座，于是每步每 bank 都重发放置表。

**5) 由此得到的几何结论（决定 100 tok/s 能不能到）**：一个 decode token 需要的**去重专家数**约 8/层 × 41 层 ≈ 328，
按每专家 0.4 MB 计约 **133 MB/token**（轨迹实测 4.26 GB / 32 token 与之吻合）。H2D 22.9 GB/s ⇒ **5.8 ms/token**
是「只有 1/3 专家常驻」这一事实的硬地板。加上内核 9.87 ms，**只有完全重叠才能进 10 ms**；串行时是 16 ms（62 tok/s）。
把常驻面从 1/3 提到 2/3（每 bank 取最热的 171 个常驻，而不是每层重落座）可把 133 MB 砍到 45–55 MB（2.0–2.4 ms），
这才是 P4 之后真正的带宽杠杆——它落在 `src/core/expert_cache.cpp`，即 P4.1b。

## 3 预期与风险

- 预期：墙从 `max(host_submit, gpu_span)` 变成 `gpu_span`。今天 `gpu_span ≈ 44.9 ms` 里含大量等待，
  图成立后 GPU 侧的理论底是内核 9.87 ms + host 读专家（未命中池的那部分按 11.88 GB/s）。
  未命中比例当前约 55%（133 MB/token 中约 73 MB 来自 host），对应约 6.1 ms ⇒ **12–16 ms/token（65–85 tok/s）**。
- 到 100 tok/s 还差一步：把每 token 的 host 读字节压到 ≤50 MB（P6.1 的 rank-major + 池命中率），
  或让 host 读与 GEMM 完全重叠（P5 的发射合并会把每层 3 发并成 1 发，正好给重叠让路）。
- 风险 1：静态放置会让「步内自适应」消失，长上下文/多 lane 时命中率下降 ⇒ 需要 P3.1 的护栏与
  「重放置」时机（只在两次请求之间重排，不在步内）。
- 风险 2：别名读在 PCIe 上更慢，若未命中比例反而升高，decode 会先退再进 ⇒ P4.3 必须先量
  `host_submit` 与 `gpu_span` 两条曲线，再看 tok/s。
- 风险 3：`cudaHostRegister` 一次性 4.47 s（P0.1 实测）仍会发生；P3.2 的增量注册是它的解，但不阻塞 P4。

## 4 与既有计划的关系

- P4 取代 P3.1–P3.3 成为关键路径（P3 的结论已登记）。
- P4 完成后，P5（发射合并）从「省 10.8 ms 发射」变成「给 host 读让路」，优先级随 P4.3 的实测决定。
- P0.8（arena 低于 payload 会静默算错）在静态放置下自然消解：放置覆盖全专家后，不存在「装不下」的状态。

## 四、结论：本模型不能整步 capture（P4.2/P4.3 推后，P4.6 接替）

整步 capture 的前提是“每个专家都有固定地址”，也就是全部 73,728 个专家同驻。实测几何：

| 项 | 数值 | 来源 |
|---|---|---|
| Device 池 | 24,704 槽 / 14,829 MiB | `[budget] experts: gpu=24704` |
| 宿主张量 | 49,024 槽 / 32,018 MiB | `[host] pinned prefix: pinned=32018 MiB` |
| 两者之和 | **73,728 = payload 全部专家** | 同上 |
| 用户约束 | 宿主张量 ≤21–23 GiB（m01196） | 会话约束 |
| 缺口 | 16,099 个专家（约 8.7 GB） | 24,704 + 32,925 − 73,728 |

`[pool] SUM entry=40.0 GB slots=45.8 GB ratio=1.14` 也说明 payload 本身就是 40 GB 量级，超过 15 GB 池 + 21.5 GiB 张量。

Strata 在同样的处境下也是关图的（`engine/src/qwen35/q36_engine.cu:4347 E.use_graph = false;   // the host takes part in every layer`），所以这不是移植缺失，而是“模型大于两段常驻”这条路线本身的边界。

⇒ 100 tok/s 只能靠减少主机工作与重叠拷贝实现（P4.6 / P5.x）：把 1,115 次发射压到 ≤200、把 ensure_split 的 8–15 ms 摊掉。dense 27B 的 capture A/B（`host_submit` 0.1 对 44 ms）仍是这条结论的对照证据。

## 5 路线修正（2026-12-07，对照 Strata hy4 源码后的判定；**§5.1–§5.3 的 hy4 路线已由 §6 作废**，§5.5–§5.11 的实测继续有效）

### 5.0 判定（hy4 前提已被 §6 更正：hy4 = 混元4，非本模型）
Strata 能到 100 t/s 靠的是**启动期固定的三条不变量**（专家地址、运行期只翻 16 B 表项、层内两半图），不是把每步的 host 提交循环优化到底。ninfer 前几轮（P1–P5）持续优化 host 循环，方向偏；而 §四 引用的 `q36_engine.cu:4347`（Qwen3.6 引擎关图）并非 Flash-Next 的 hy4 引擎——hy4 在 hybrid 下**恰恰开图**（41 层 × 2 张 = 84 launch）。

### 5.1 Strata hy4 骨架（源码位置）
- `ExpertDev` 只有一项间接：`hy4_gpu_model.hip.h:123-130`（`body_off` 相对 `d_sec4`、`dn_off`、`tier`：0 设备 arena / 1 pinned 且 device-mapped 的宿主内存（GPU 直读、PCIe 零拷贝，实测 11.88 GB/s）/ 2 host CPU）。
- 启动期定座：`load_experts_tiered()`（`hy4_gpu_model.hip.h:823`，注释 821-822）把每个专家的 `body_off` 改写成其最终地址相对 `d_sec4` 的绕回距离，kernel 继续用 `sec4 + body_off` 寻址、无需修改 ⇒ **“命中/未命中”只是地址不同**，tier-1 不需要 H2D、事件或槽表更新。
- vcache（`hy4_graph.hip.h:692-1008`）：槽地址启动期固定、预热最热 tier-2、`41*512` 张 `ExpertDev` 一次性拷上设备（:777）；运行期只翻 16 B 表项（`vcache_poll_commit` :781-797），miss 在独立流异步 H2D（:994-1006）或 D2D 提升（1.4 µs，:975-987）⇒ **捕获过的图永远有效**。
- 开图粒度（`hy4_graph.hip.h:1184` 注释）：hybrid = **84 launch = 41 层 × 2**。`cg_emit_layer_pre_hyb`（:2954-2993，attention+router+down+`k_hyb_pack` D2H）、`cg_emit_layer_gpuexp_hyb`（:2994-3008，一个 kernel 吃整层 512 专家的表），捕获点 :3209-3210，**图内绝无 host 同步**。
- replay 顺序（:3334-3384）：`g_pre[il]` → record `ev_hyb` → `g_gpuexp[il]` → host wait `ev_hyb` → `run_hybrid_miss_layer()`。
- 掩盖顺序（`run_hybrid_miss_layer` :2200-2477）：先 `cpu.submit()`（:2316-2338）→ pinned arena 合并段 `st2` DMA + 512 项表上设备（:2361-2422）→ 主 stream 只 `hipStreamWaitEvent(ev_pf_copy)` 后 accum GEMM（:2427-2429）→ `cpu.wait()` 后 H2D 回 `d_zcpu`（:2446-2468）→ CPU 等待窗口预取下一层（:2464-2466）→ 小缺口 `nc<=8` 直接 100% PCIe（:2291-2292）。**单层缺口代价 = max(CPU, DMA)，不是两者之和。**
- 账：无 MTP 口径记在 `src/runtime/engine/host_arena_budget.h:55-59`：39.97 GiB pageable + 14.70 GiB VRAM cache ⇒ 命中 92.7–95.0%、**86.2–95.5 t/s**；每 token host 侧只剩 84 次 launch + 41 次事件等待 + 41 次 miss 决策，host 不在关键路径。

### 5.2 ninfer 的三处走偏
1. **槽位不是固定地址**：window 语义——池只有约 48 个 bank 的座位却要服务 144 个 bank，于是每层每步重落座。本文件 §1/§2.5 实测：每 token `cudaMemcpyAsync` 290 次/28 ms（其中 123 次是 2,048 B 放置表）、`moe_expand_expert_placements` 123 次、`cudaEventSynchronize` 29 次/24 ms（等待）、`cudaLaunchKernel` 1,129 次/12 ms；607 次位置变化全部在池侧（absent→pool 305、pool→pool 203、pool→absent 99）。
2. **把开图等同于整步 capture**：`model_instance.cpp:2689-2723` 的 `every_layer` 判据、`layer_capture.h:7-19` 的“only when every expert resides”、`ffn.cpp:3508-3523` 把 split 路径排除 ⇒ 自己关门。而 `LayerGraphs` 已在（`ffn.cpp:1046-1133`，图键 = buffer 地址集，resize 一次全丢），只是没有按“层内两半”切。split 路径里的 `cudaStreamSynchronize`（`fetch_ids_only` `ffn.cpp:438-452`、流水 consume `ffn.cpp:463-523`）确实非法，但它天然落在两层图之间。
3. **host 腿没发布**：kernel 第二腿早已就绪（`src/ops/moe/kernels/cuda/groupwise_int/expert.cuh:88-104` 按 `host_flags` 解引用 `host.codes + host_offsets`；契约 `src/core/weight_bank.h:143-156`），但 `publish_split_run` 的 `tier_usable` 取自 `host_->arena_device_base()`，默认 `pinned-prefix + device_alias=none-by-design` ⇒ 空指针 ⇒ 只发布池座位 ⇒ GPU 看不见 host 专家，未命中只能“0.4 MB H2D 到池槽 + 每专家事件等待”。这是“掩盖不住”的机制根源：地理上 Strata 未命中 = 读地址（11.88 GB/s，无事件），ninfer 未命中 = 拷贝+同步。按本文件几何：池覆盖 1/3 ⇒ 去重专家 ~328 个 ≈133 MB ⇒ H2D 22.9 GB/s ⇒ **5.8 ms 硬地板**，内核 9.87 ms ⇒ 串行 16 ms（62 t/s），只有完全重叠才进 10 ms。

### 5.3 修正后的工作顺序与验收
- **P4.1b 静态落座（第一优先）**：每 bank 固定 171 座位，替代每层重落座；放置表启动期发一次。验收：位置变化 607→≤3、2 KiB 发布 123→≤3、`host_submit` 44–56 → ≤30 ms（96-id 逐位、gate3 GATE OK 不变）。注：`45356c0b9` 的 expand batch 只省发射、不省“表每步都变”，保留但不当作杠杆。
- **P4.2 发布 host 腿（重定义）**：`host_flags/host_offsets/host.codes/high/scales` 一次写满 + alias 在 decode 生命周期保持发布；未命中从“拷贝+事件”变成“读地址”。原“整步 capture 不可行”的判据保留，只约束整步图。
- **P4.3' 层内两半 capture**：`attention+router+down+D2H` 一张图；`moe_experts(设备侧 ids, 表)` 一张图；host miss 处理放两图之间（hy4 的 84-launch 形状）。前置：`LayerGraphs` 图键从“buffer 地址集”改为“槽表指针集”，否则 resize 重捕获。
- **P4.4' 重叠顺序**：照抄 hy4——`cpu.submit` 先发 → `st2` DMA → 主 stream wait `ev_pf_copy` → accum GEMM；CPU 等待窗口预取下一层；D2D 提升 miss。
- 整步 capture 只在全驻留 + 零 host fetch 时保留（P4.4/P4.5 的回落），不作为目标形态。
- 预期：P4.1b + P4.2 完成把 host 44–56 ms 压到 ≤30 ms；P4.3' + P4.4' 完成后墙 = GPU 9.87 ms + 未重叠 miss；按几何（133 MB→45–55 MB，2.0–2.4 ms）≈ **12.3 ms ≈80 tok/s**；要 100 还需把 host 读字节压到 ≤50 MB（P6.1 rank-major + 池命中率）并让 host 读与 GEMM 完全重叠——这已是优化，不是结构不通。

### 5.4 与旧结论的关系
§1/§2.5 的 host 明细、§2点七 的“churn 在池、不在 host tier”定位仍成立；§四“不能整步 capture”结论**保留但仅约束整步图**；P4.3/P4.4/P4.5 旧名目由 P4.3'/P4.4' 与回落取代。
### 5.5 P4.1b 实测结果（2026-12-07，`NINFER_STATIC_PLACEMENT=1`，默认关）

实现：`ExpertStream::ensure_split` 在首个 decode 步为每个 run 固定 `capacity[index]` 个 profile 排序专家（跳过 `split_cpu_only_`）；步内不在核心的路由以“换出该步未路由的最冷尾部成员”方式 admit，保证所有路由都走设备形态（CPU-half 归约的位差见 `f88fcf054`）；prefill 走原路径。计数器按层输出到 `[static-placement]` 行。

| 指标 | 基线 | 静态落座 | 变化 |
|---|---|---|---|
| decode tok/s（n=9 对，96 tok，中位） | 35.90 | 37.50 | +4.5%（各对 +4.7/+3.8/+4.7/−1.1/−0.3/+3.6/+9.6/+5.0/+4.2%） |
| `host_submit` / 步 | 27.9 ms | 26.0 ms | −6.8%（稳态 25.9→24.3） |
| `gpu_span` / 步 | 28.5 ms | 26.8 ms | −6.0%（26.4→24.8） |
| 放置表发布 / token（仪器） | 39.23 | 11.60 | −70% |
| nsys 2 KiB H2D / token | 103.74 | 25.79 | −75% |
| nsys expand 内核 / token | 23.05 | 8.18 | −64% |
| changed placement entries / 96 tok | — | 996（含 1,926 次 admit 的换出地板） | — |
| 96-id sha256 | `89C4…5FDE` | 同 | 逐位一致 |
| prefill tok/s（中位） | 36.15 | 35.50 | −1.8%（prefill 路径未改，对间噪声） |

注：本机基线 `host_submit` 本就 ≈26–28 ms，§5.1 引用的 44–56 ms 是另一配置的同轮口径，所以 ≤30 ms 目标在基线上已满足，静态落座只再降约 2 ms。

**结构性矛盾**：`30/48` 层 decode 只发布 3 次后不再发布（publish-once 成立），但 **18/48 层的第三 run 只有 103 座**（routed union 可达 245），固定集覆盖不了 union，只能以 admit 换出，故 607→≤3、123→≤3 两条验收不可达。这是 pool 分区产能问题，不是本模式问题。出路：(a) 更大/均衡 pool 预算使所有 run ≥ routed-union（≈245 座，~1.7×），或 (b) **P4.2 host 腿发布**，让未命中不再重发 GPU 表。取 (b)：静态集让 `tier_usable` 切换干净，与 hy4 “地址固定、只翻 16 B 表”同构。

决定：保持 opt-in（默认关）；默认臂 gate3 **GATE OK**（qwen4exp 23.3/ids exact、moe35b 221.4、dense27b 49.6、PPL 58.1452）；P4.2 完成后评估默认开启与 35B/dense 覆盖。

### 5.6 P4.2 实测：host 腿“单独发布”不成立（2026-12-07 晚）

本轮实现（未提交，工作区 WIP，默认路径逐位不变）：form gate `tier_alias = decode_step_`；一次性 `build_host_leg_flat()`；profile seat plan（pool = profile 核心、host = profile 补集，`host_expert_residency.h` + `model_instance.cpp`）。正确臂 96-id 全部逐位（`89C4…5FDE`），`gate3 -Model all -Ppl` GATE OK（23.0/224.4/50.4，PPL 58.1452），audit 0 violations。

| 臂 | ids | prefill tok/s | decode tok/s | 稳态 host_submit | decode_pubs |
|---|---|---|---|---|---|
| static only（t18，参考） | exact | 38.6 | 34.3 | 17.7–17.9 ms | 11.6/token |
| +alias+seat plan，leg off（t16） | exact | 24.5 | 26.5 | 22.2 ms | 11.6/token |
| +alias，无 seat plan（t17） | exact | 33.2 | 34.2 | host 腿拒绝（tier 231–328 > pool 206） | 11.6/token |
| flat host leg engaged（t13） | **错**（`760 45531…`） | 16.0 | — | — | — |
| static seats 无 plan（t15） | exact | 31.5 | 10.9 | — | — |

三个测量到的阻塞：
1. **正确 host 腿需要 pool∪host = 每 bank 512 的补集划分**。host tier 若按 id 后缀，与 profile 池集重叠 ⇒ 构建拒绝（t17），或缺口落 CPU-half ⇒ ids 分叉。seat plan 能造补集，但其页面在 decode 起点是冷的：12.06 GB SSD 读，prefill/decode −10/−12 tok/s。
2. **发布一次不可达**：Device pool 装不下 48 层各自的固定集（每 bank 容量≈一层集），每层 install 重落座共享槽 ⇒ 所有正确臂的 `decode_pubs` 都是 11.6/token（t16/t17/t18 均 1,114/96 token），变的是 changed entries（30.5k→67.2k）。
3. **上传也跳不掉**：一次性构建 + 不做 per-step prepare（t13）得到数值错误的表 ⇒ ids 回读（0.28–0.36 ms/层）在所有正确臂都留在路径上，`host_submit` 从未低于 22 ms。

### 5.7 P4.2a 永久划分（P4.2 的正确形态，Strata `load_experts_tiered` 同构）

启动期做一次永久划分：每 bank 的 pool = profile 前 `resident_capacity` 个、host tier = 补集（合计 24,704 + 49,024 = 73,728 = 512×144，恰好等于全部条目）；`install`/`hold_slots`/放置表各做一次并保持整个 decode 生命周期；decode 起点做一次 pivot（填充补集页面），之后零上传、零 ids 回读、表只发一次。host 腿读地址（11.88 GB/s），未命中不再有事件等待。代价是 pivot 与预填的一次性成本，必须单独测量（不得计入 decode 稳态）。验收与 P4.2 同：96-id 逐位、gate3 GATE OK、prefill 不退位、audit 0；另报 pivot ms、decode 期上传字节/token（应为 0）、host 读字节/token。

### 5.8 P4.2a 实测：永久划分把稳态 decode 推到 57.1 tok/s（2026-12-07 晚，opt-in）

实现（5 文件，默认路径逐位不变）：per-bank seat plan（每个非池专家钉到固定 host 槽，`host_expert_residency.h`）；预填在加载期把补集页填好（`model_instance.cpp`）；prefill→decode 边界的**一次性 pivot**（`pivot_install/pivot_publish/pivot_partition/pivot_reset`，`expert_stream.cpp`）；decode 形态 `ensure_split` 早退（`columns==1` + 静态放置 + alias 已发布 + `NINFER_HOST_LEG!=0`）⇒ 无 ids 回读、无 per-step prepare/publish；补集槽一次性 hold 到生命周期结束。env：`NINFER_STATIC_PLACEMENT=1 NINFER_TIER_ALIAS=1 NINFER_HOST_STATIC_SEATS=1`；kill switch `NINFER_HOST_LEG=0`；调试 `NINFER_PIVOT_VERIFY` / `NINFER_PLACEMENT_TRACE`。

划分：**24,704 pool + 49,024 host = 73,728 = 512×144**；每 bank pool 206/206/103、host 补集 306/306/409（按 3-run 层）。pivot 一次性：16,133 个专家 / 9,916.4 MB，**1,161.8–1,172.4 ms**（install 0.7–0.8、materialise 1,156–1,170、publish 1.1–1.8）。

| 指标 | static 参考（同条件 clean 对） | P4.2a |
|---|---|---|
| 稳态 decode tok/s | 40.2–42.9（t18 同臂 34.3） | **57.1**（trace 对 56.5/56.8/62.9） |
| 稳态 `host_submit` | 22.6–24.4 ms | **9.8 ms** |
| 稳态 `gpu_span` | 23.3–24.9 ms | 17.4 ms |
| decode 上传 / token | 有 | **0** |
| `decode_pubs` | 138 / bank 生命周期 | **6** / bank 生命周期 |
| `decode_expands` | 90 | 2 |
| 96-token **含** pivot | 35.9–37.7 tok/s | 33.4–34.0（−9%，盈亏平衡 ≈112 token） |
| prefill tok/s | 33.6–40.5 | 25.7–28.1（**−30%，未修**） |
| 96-id sha256 | `89C4…5FDE` | 同（逐位） |
| gate3 | GATE OK 23.0/224.4/50.4 | GATE OK 22.6/221.9/49.6、PPL 58.1452、dump `e54f9cb14ec24e33` |
| audit | 0 | 0 |

未修问题与下一步：
1. **prefill −30%**：seat-plan tier 自身带来，pivot 代码无关——同条件 `ffn` 42.06 ms/层（columns=55）对参考 26.50；池上传读盘 **SSD 9.5 GB** 对参考 RAM 16.3 GB ⇒ 假设 32 GB pinned tier 预填挤掉了 artifact 页缓存，未证。→ **P4.2b**（预填改序/页缓存友好读、fill 的 RAM/SSD 拆分、或 prefill 侧另设布局）。
2. **pivot 1.17 s 必须在计时窗口外**：`gate3 -MaxNew 24` 的 22.6 是含 pivot 口径；decode 稳态须另立口径（把 pivot 挂到 prefill 完成回调，或 CLI 在首 token 前显式 transition）。二次请求 re-pivot 已写未验证。
3. 遗留僵尸：一次 clean 参考臂在 preheat 挂住（`[host] arena mapped` 后无输出，非本轮代码路径），PID 50152 占 **20.9 GB** GPU，`TerminateProcess` err 5、非管理员无法清 ⇒ 需重启/驱动重置后才能继续 GPU 测量。
4. host 读约 **11 MB/token**（路由 1.19% × 0.645 MB），由 GEMM 内 PCIe 读自然重叠（无 copy/无 sync）；per-token 字节计数器暂无（pivot 跳过 ids 回读后 decode 路由无法 dump）。

### 5.9 P4.2c 锁定预算：static 臂 29,073 MiB mapped、默认臂保持全 pin（2026-12-08 凌晨，opt-in）

动机：§5.8 的 static 臂以 32,018 MiB pinned prefix 启动，`[ctl] host split: free=11619 MiB | expert-arena=32018 MiB (reserve 8192 MiB) - OVERCOMMITS FREE RAM`；三小时内出现两次整机无响应（WHEA-Logger id 3 硬件事件 ×2，均需重启）和一次僵尸 CUDA 上下文（`taskkill /F` 报成功但内核对象残留、无管理员无法 `--gpu-reset`，之后任何 CUDA 初始化 0 CPU 死等）。本机 64 GB RAM 上 32 GB 锁定 + 8 GB reserve 必然挤压 WDDM 与页缓存。

Strata 的依据：`STRATA_ARENA_PIN_GIB` Windows 默认 **29**（`docs/DETAILS.md:295`；`pinned.cu:1088` 把单次 `cudaHostRegister` 按预算切段，`:614` 未用段 unregister 释放），`STRATA_RESIDENT_PIN=0` 的 pageable 变体只差 −1.3…4.7%。同一 29 GiB 成为本块的锁预算。

**实现**（2 文件，默认路径逐位不变）：`host_expert_residency.h::slot_bytes_for` 在 `NINFER_HOST_STATIC_SEATS` 下把槽块从 128 KiB 降到 32 KiB（49,024 座 × 每座 padding：28,034 MiB 专家字节 → 29,073 MiB 槽位，原先 128 KiB 对齐是 32,018 MiB）、`kMaxClasses` 4→8（32 KiB 块让本 artifact 出现 5 种槽宽）、`NINFER_HOST_SLOT_ALIGN_KB` 可 A/B；`model_instance.cpp::attach_expert_cache` 的 `mapped_alias = NINFER_TIER_ALIAS || NINFER_HOST_STATIC_SEATS`，仅该臂把 payload 夹到锁预算（默认 29 GiB，`NINFER_HOST_ARENA_GIB` 覆盖），默认臂继续全 pin 32,018。

**三臂实测**（96 tokens，条件同 §5.8，`Start-Process -NoNewWindow -Wait` 重定向；每臂 3 次）：

| 臂 | pin / payload | prefill tok/s | decode tok/s | 判定 |
|---|---|---|---|---|
| cap29（tier 砍到 29,696） | `pinned=29696 whole=1` | 32.8 / 33.1 / 33.3 | 30.4 / 25.3 / 30.2 | **回归**：tier 变小、命中率下降 |
| nocap32（基线） | `pinned=32018 whole=1` | 36.2 / 37.6 / 35.7 | 31.9 / 33.0 / 32.3 | 基线 |
| big29（payload 32,018，pin 29,696 + pageable 2,322） | `pinned=29696 / pageable=2322` | 35.6 / 36.5 / 36.7 | 31.7 / 32.5 / 32.7 | 与全 pin 持平 |

结论 1：**pinned 总量本身不是节拍项**（big29 ≈ whole pin），**缩小 tier 才有害** ⇒ 29 GiB 预算只能作用在“注册映射的 payload”上，不能用来砍专家容量。

结论 2（关键教训）：**默认臂的 partial-pin 在 preheat 非确定死锁**。把默认臂改成“只锁 29 GiB 前缀、其余 pageable staged”（`pin_prefix_budget`）后，第一次运行即挂死：日志停在 `[experts] host tier slots=49024 ...`，10 分钟 CPU 仅 7.92 s、没有 `[preheat] tier fill` 行；同一配置在 big29 三跑正常 ⇒ 非确定性。挂点 `model_instance.cpp:1448` `residency->ensure(...)` → `host_expert_residency.h:330-389`（block trim / `pinned_bytes` 记账；`:377 the rest is pageable and staged`）。处置：**默认路径回退全 pin 32,018**，29 GiB 只用于 alias/static 臂；partial-pin 死锁登记为已知缺陷、不再作为默认。

**回归（post-revert 二进制 `build-win/apps/ninfer.exe` 2026-12-08 01:09，重启后首验）**：

| 指标 | 默认臂 | static 臂（`NINFER_STATIC_PLACEMENT=1 NINFER_TIER_ALIAS=1 NINFER_HOST_STATIC_SEATS=1`） |
|---|---|---|
| 96-token decode | 33.3 / 34.2 tok/s | 35.8 tok/s |
| prefill | 38.4 / 35.1 tok/s | 28.3 tok/s（已知 −25%，P4.2b） |
| pin / mapped | `pinned=32018 whole=1` | `mapped bytes=30,486,102,016`（29,073 MiB，<29 GiB 预算）、`device_accessible=1`、seats 49,024 `refused=0` |
| 96 ids | `760 1156 369 9859 264 4145…` | 同（逐位；ids 文本 sha256 `631CC9FD…EDE`） |
| gate3 | GATE OK：qwen4exp 22.9、moe35b 235.8、dense27b 47.6（均 exact）、PPL 58.1452、dump `e54f9cb14ec24e33` | 同（同一二进制/默认路径） |
| audit | 0 | 0 |

机器证据（记录在案，非单因果证明）：死锁前 `ninfer.exe` 私有提交 34.9 GB（几乎全是 MAPPED modified 页）、Image 3.55 GB；三次重启事件中两次伴随 WHEA-Logger id 3。剩余风险：static 臂 512-token 持续劣化（`gpu_span` 15→50 ms）与 pivot 口径仍未解释，留给 P4.2b 一并调查。

下一步：P4.2b（prefill −25…−30%、pivot 出计时窗、二次请求 re-pivot）。

### 5.10 P4.2d 发现：static 路线的长生成劣化来自 profile 覆盖率，不是硬件（2026-12-08，opt-in 臂）

§5.9 遗留的“static 臂 512-token 持续劣化（`gpu_span` 15→50 ms）”已定位：**static 池的座位由 profile 前 `resident_capacity` 专家决定，profile 覆盖不到的路由落到 host 腿（11.88 GB/s 读），把 MoE 专家 kernel 拖慢**；`profile3.bin` 是 96-token 生成采集的，生成越过 ~120 token 后路由分布漂移，劣化开始。硬件无缺陷。

**现象（同机同二进制，France 提示，`--max-new 512` 实际 212 token 后 EOS）**

| 臂 | profile | prefill | decode | 首 10 窗均值 | 最小窗 | 末 6 窗均值 | 末窗 |
|---|---|---|---|---|---|---|---|
| 默认 | 无 | 38.6 | 34.9 | 23.4 ms | 19.7 | 20.2 ms | 20.3 ms |
| static | `profile3.bin`（france 96） | 28.2 / 28.6 | 30.8 / 32.4 | 30.7 ms | 13.4 | **37.5 / 38.0 ms** | 37.9 ms |
| static | `profile_long.bin`（france 256） | 27.3 | **43.8** | 20.5 ms | 12.6 | **13.2 ms（75.7 tok/s）** | 13.2 ms |

`NINFER_HOST_LEG=0` 的 static 臂同样劣化（decode 25.5，末 6 窗 36.1 ms）：host 腿只是表现形式之一，取数带宽是共同瓶颈。

**排除项**：运行期 GPU 2850–2865 MHz 稳定、PCIe gen4 ×16、169 W、无 throttle；WHEA 仅开机事件；`[hostd]` 计数打印在 static 路径不生效（`host_direct` 只由 `NINFER_HOST_DIRECT`/`NINFER_HOST_FREEZE` 打开，`expert_stream.cpp:6430-6431`），改用 nsys + 逐窗分析。

**nsys 归因**（`prof_static.nsys-rep`，static 256 token）：kernel 总 2.30 s；`routed_swiglu_gate_up_kernel` **41.6%**（10,176 实例，avg 225.7 µs）、`routed_swiglu_down_kernel` 15.1%（avg 81.6 µs）、`ggml_linear_group_kernel` 13.5%（73.4 µs）。按 48 层 gate_up 切 token 后：gate_up **1.8→28 ms/token**、down 1.0→7.5 ms/token，其余 kernel 恒定；GPU busy 12→45 ms、空闲仅 ~1.6 ms ⇒ 慢在专家 GEMM 内部（host 读），不是提交/空闲。

**根因：profile 覆盖不足**。`profile3.bin` 由 `.temp\p37\dump3.cmd` 在 exact prompt 上 `--max-new 96` 采集（`NINFER_SPLIT_HOT_SCORE=1` + `NINFER_EXPERT_PROFILE_DUMP`）；static 池 = profile 前 171.6 专家/层。用三份既有 profile 做**交叉覆盖**（rank 来自 A、路由质量来自 B，K=171，`.temp\p42b\crosscover.py`）：

| rank 来自 \ mass 来自 | france96 | compiler96 | france256 |
|---|---|---|---|
| france96 | **99.46%**（自洽） | 93.49% | **84.34%** |
| compiler96 | 93.78% | **99.80%** | 77.66% |
| france256 | 98.94% | 93.25% | **99.44%** |

即：用 96-token profile 的排名去覆盖同一提示 256-token 生成的路由质量，device tier 只拿到 84.34% ⇒ ~1.57 条路由/层落到 host ⇒ host 读拖慢 gate_up；而 256-token 采集的 profile 自洽 99.44%、反向覆盖 96-token 98.94%，泛化明显更好。

**跨提示验证**（compiler 提示“Explain how a compiler turns a function into machine code, step by step.”，289 token 后 EOS）

| 臂 | profile | prefill | decode | 最小窗 | 末 6 窗 |
|---|---|---|---|---|---|
| 默认 | 无 | 41.6 | 39.6 | 19.7 ms | 21.9 ms |
| static | `profile_compiler.bin`（96） | 31.0 | 42.5 | 13.8 ms | 24.6 ms |
| static | `profile_long.bin`（france 256） | 31.7 | 41.5 | 14.5 ms | 19.4 ms |

fetch 语义下 289 ids 三臂**逐位一致**（sha256 `22C44F2A…3504`）；France 212 ids 三臂一致（`631CC9FD…EDE`）。

**结论**
1. static 路线的上限由 profile 代表性决定：匹配时稳态 **13.2 ms/token = 75.7 tok/s**（本战役目前最好），目标 100 tok/s 差 3.2 ms。
2. 较长的采集（≥ 目标生成长度）比同提示短采集更泛化（france256 在 compiler 提示末端 19.4 vs compiler96 24.6 ms），因此 profile 采集协议应是“多提示 × 长于目标长度，归一化合并”，而不是单提示 96 token。
3. 不能把 100 tok/s 押在“完美 profile”上：真实负载会漂移，P4.3'（层内两半 capture）与 P4.4'（host 读隐藏进 GEMM/capture）才是把 host 读从关键路径上拿掉的部件；P4.2d 同时登记为 profile 采集/自适应座位协议。
4. §5.8 的“57.1 tok/s”口径修正：那是匹配 profile 的**前段窗口**最好值，不代表持续生成；持续生成的正确基线见上表。

**工具教训**：PowerShell 里 `$env:X=''` 会留下**空字符串**变量，`std::getenv` 仍非 null ⇒ 以为“清空”实际打开了 alias/static 臂（一次 no-profile static 臂因此只跑 12.4 tok/s）。清环境必须 `Remove-Item Env:\X`。

**下一步**：P4.2d（profile 采集协议，可与 P4.3' 并行）、P4.2b（prefill −25%…−30%、pivot 出窗、re-pivot），然后 P4.3'（`LayerGraphs` key 从“buffer 地址集合”改为“slot 表指针集合”，启用层内两半 capture）与 P4.4'（hy4 重叠顺序）。

### 5.11 整层 strip capture 试验否证 + P4.1b/P4.2 验收合并（2026-12-08）

在 P4.3' 之前先试了更简单的“整层一张图”（`LayerStripGraphs`：48 层 × 6 entries，env `NINFER_LAYER_STRIP_GRAPH` 默认关；`run()` 在 ThreadLocal 流 `cudaStreamBeginCapture` → `set_strip_capture(true)` 让 ffn 里既有的 MoE `LayerGraphs` 不再 `Launch`（嵌套 capture 非法）→ 跑整层 body → `EndCapture`/`Instantiate`/`Launch`；图键混入 hidden/residual/hc 缓冲、PLE stage ring 指针与层号）。**结果：layer 0 捕获即失败**，`work() threw: expert upload wait: operation not permitted when stream is capturing`。

定位链：给 `DeviceContext::synchronize()`（`src/core/device.cu:201`）加 `cudaStreamIsCapturing` 守卫 + `RtlCaptureStackBackTrace`，用 `build-win/apps/ninfer.map` 解析 ⇒ 栈来自 `decode_ordinary_batch` 的 catch 收尾同步（`src/models/common/text_arch/program/decode.cpp:617-627`），真实异常是 layer body 内 `ExpertCache::StageTurn::wait`（`src/core/expert_cache.cpp:647-655`）的每次 expert 上传等待。**结论：只要层内还有 host 上传/等待，整层 capture 就不合法**——这正好是 hy4 把层切成两半（上传/miss 处理夹在两图之间）的原因。试验代码已回滚（补丁 `.temp/p45/p45_worklayer_wip.patch`），不作为路线。

同时把 P4.1b/P4.2 的验收合并到本块（P4.2a 永久划分 + `NINFER_HOST_STATIC_SEATS` 下的实测）：

| 指标 | P4.1b 验收 | 实测（static 臂，§5.10 条件） | 判定 |
|---|---|---|---|
| 位置变化/96 tok | 607→≤3 | `changed=1–3` | 达标 |
| 2 KiB 放置表发布 | 123→≤3 | `decode_pubs=4` / bank 生命周期（P4.2a 前 138） | 达标 |
| `host_submit`/步 | 44–56→≤30 ms | **9.8–13.6 ms** | 达标 |
| decode 稳态 | — | 匹配 profile 时 **13.2–13.4 ms/token ≈75–76 tok/s** | 本战役最好 |

P4.2（发布 host 腿）已由 P4.2a 以永久划分形态覆盖：decode 期上传 0、ids 回读 0、表只启动期发一次、miss 走 host 地址直读；剩余是默认开启（需 P4.2b 修 prefill −25%…−30%）与 P4.2d profile 协议。默认臂不受影响（gate3 仍 GATE OK，见 §5.9）。

### 5.12 P4.2b 收尾实测：pivot 挂 commit 是零收益（否证）+ prefill −30% 的第一个直接证据（2026-12-08，opt-in 臂）

**(a) pivot 出计时窗：否证。** 用例：`expert_pivot.h` + `pivot_for_decode()` 挂在 Begin commit（prompt frontier Active 之后）、`NINFER_DECODE_PIVOT=0` 作 A/B 开关，static 臂 96/512 token 交替各两轮（`.temp/p46/ab_*`、`.temp/p46/ab512_*`）：

| 臂 | 96 decode | 96 prefill | 512 decode | 稳态尾窗 |
|---|---|---|---|---|
| pivot 挂 commit（on） | 29.7 / 33.0 | 28.2 / 29.8 | 42.8 | 96: 16.7–17.3 ms；512: 13.4–14.3 ms |
| pivot 留在首个 decode round（off） | 33.9 / 34.5 | 29.2 / 29.4 | 47.7 | 96: 14.3–15.9 ms；512: 13.5 ms |

- on 臂 `[pivot]` 行出现在第一个 `[stage] round` 之前（`total=1.18–1.20 s`），off 臂仍在首个 round；**稳态尾窗两臂完全一致**（`host_submit 6.1–7.2 / gpu_span 13.3–14.3 / wait 7.0–7.4 ms`）。
- 汇总量表未变好（on 反而更低）⇒ “把 pivot 挂 commit 就能从计时窗里拿掉 1.2 s”的假设**不成立**：decode 计时起点在 prefill/commit 边界，pivot 在 commit 也计入摘要口径，且首轮被摊薄后稳态不变。钩子已整体回滚（`git checkout` 三文件 + 删 `expert_pivot.h`），pivot 继续留在首个 decode round；P4.2b(2) 不再作为独立项推进。

**(b) prefill −30%：定位到“页缓存未命中 + 18k 次单专家 on-demand 上传”。** static 96 prefill **28.0–29.8** 对默认臂 **38.1 tok/s**；`[layer]` pass1（columns=55）static `ffn` **33.5–42.3 ms/层** 对默认 **26.8–27.5**（mixer 两臂均 ~0.14，差异全在 ffn），与 P4.2b 原证据一致。`[upload-src]` 给出直接差异：

| prefill 上传来源 | 默认臂 | static 臂 |
|---|---|---|
| cum RAM | **11,084 MB** | 4,872 MB |
| cum SSD | **0.01 GB** | **9.54 GB** |
| ondemand（单专家） | ~18 | **18,424** |

两臂 preheat 都是 27–28 GiB（默认 27,273 / static 28,034 MiB）、host tier 都 ~29–31 GiB pinned，但 static 臂 prefill 的上传集合更大（14.4 GB 对 11.1 GB）且几乎全部走单专家 on-demand 路径读盘；默认臂几乎全部命中页缓存。**下一刀**：读 `ExpertCache` 的 prepare/prefetch 闸门，确认 static seat 模式为何让 prefill 的 slab 预取失效（候选：`static_host_seats_` 下的 `wanted`/`plan` 集合把 prefill 的池上传挤成逐专家 miss），修完以“static 96 prefill ≥38、96-id 逐位”验收后，再评估 P4.2b 默认开。

### 5.13 P4.2b 实现：pivot 前移到 prefill 解析之后（2026-12-08 晚，opt-in 臂；部分验证）

**(a) 实现（3 文件，未提交）。** `expert_stream.{h,cpp}` 新增自由函数 `pivot_experts_for_decode(cudaStream_t)`：以 friend 身份走到各层 `ExpertStream::pivot_partition`，未规划 `NINFER_STATIC_PLACEMENT` 时为 no-op。调用点放在 `program/prefill.cpp::resolve_pending_raw` 的**单 lane Begin 分支**，紧跟在 `resolve_non_speculative_pending`（prompt frontier 变 Active）之后；merged 多 lane 分支**故意不调用**（同一 backend 其余 lane 可能还在 prefill，提前冻结池会让其无座，多 lane 保留首步 pivot 的旧路径）。另在 `expert_cache.cpp` 加互斥防护：`NINFER_STATIC_PLACEMENT` 在场时忽略 `NINFER_PLACE_STATIC` 并打印一行警告（P3.7 的 pool freeze 与永久划分冲突；两者同开实测 prefill 38→**5.5 tok/s**，约 7 倍退化）。

**(b) 实测（24-token gate 口径：greedy/fp8/`--max-context 2048`/`--print-token-ids`；`.temp/p46/p42b_id_*`）。**

| 臂 | decode tok/s | ids sha16 | 备注 |
|---|---|---|---|
| default（门禁参考） | 22.3 | `A424D7AA23550199` | 24-id 与 gate Expect 逐位 |
| static（profile_long + `STATIC_PLACEMENT`/`TIER_ALIAS`/`HOST_STATIC_SEATS`） | **56.7** | `A424D7AA23550199` 同 | pivot 已不在首轮窗，数值逐位 |

96-token static 臂（同 env）：summary **prefill 26.0 / decode 47.9**，`[pivot] total=1,311.5 ms`（`materialise` 1,309.5 ms、uploads 16,881/10,355 MB）打印在首个 `[stage]` 之前，日志中不再出现 `shared=13x ms/layer` 的首层尖峰。默认臂行为不变（钩子是 no-op）。

**(c) 验证状态（2026-12-08 20:00，重启后）。** guard 臂正常退出（互斥防护生效，24-token static prefill 28.4 / decode 45.7、sha16 `A424D7AA…` 逐位）；`gate3 -Model all` **GATE OK**（22.4 / 224.5 / 49.6 exact）。**PPL 未完成**：`gate3 -Ppl` 在重跑 qwen4exp 模型臂阶段再次 wedge（僵尸 PID 13612 占 21 GiB、12 分钟无日志、`taskkill` 报成功但对象残留，与历史 07:04/12:39/16:xx 同族）⇒ 需下一次干净 boot 首跑。默认路径为 env-gated no-op，三个模型 exact ids 已证数值不变，PPL 复核作为门禁补录。`audit_model_boundaries.ps1` 0 violation；`gate_tests.ps1` 因僵尸 ninfer 进程被 Assert-Idle 拒绝启动，随 PPL 一并复核。协议：每 boot ≤2 个引擎进程；先 `nvidia-smi` 确认干净；PPL 独立 boot 首跑。

### 5.14 P4.2d profile 覆盖协议与合并工具（2026-12-08 晚，工具就绪、GPU 采集待做）

**问题（§5.10/§5.12 已量化）**：永久座位计划的池集合来自一份离线路由 profile；`profile3.bin`（France 提示 96 token）对**同提示 256-token 生成**的路由质量在 K=171 上只覆盖 **84.34%**（min 68.30%），未覆盖部分走 host 腿读地址，gate_up 从 1.8 拉到 28 ms/token。**单提示单长度的 profile 不是座位计划的充分输入**。

**(a) 采集。** 每份 dump = `NINFER_EXPERT_PROFILE_DUMP=<path>` 进程退出时写出的 144×512 float32 路由频次矩阵（`expert_stream.cpp::dump_profiles`）。要求：

- **提示族 ≥2**（对话/代码/数学等）、**生成 ≥512 token**（≥验收目标长度；profile 记录的是生成期路由，96 token 的旧 dump 只描述开头）；
- 采集 run 与目标 static 臂同一组 decode env（`NINFER_UPLOAD_TURNS=8 NINFER_UPLOAD_STAGE=1 NINFER_EXPERT_LAYER_WINDOW=1 NINFER_MOE_ROW_BLOCK=64 NINFER_BUDGET_EXPERT_MB=15000`），并必须开 `NINFER_SPLIT_HOT_SCORE=1`——否则 `hot_score_` 不累计，dump 出全零行（`expert_stream.cpp:4558` 记录的旧坑）；
- 命令模板（新 v6 产物）：

```
set NINFER_UPLOAD_TURNS=8 & set NINFER_UPLOAD_STAGE=1 & set NINFER_EXPERT_LAYER_WINDOW=1
set NINFER_MOE_ROW_BLOCK=64 & set NINFER_BUDGET_EXPERT_MB=15000 & set NINFER_SPLIT_HOT_SCORE=1
set NINFER_EXPERT_PROFILE_DUMP=.temp\p42d\prof_<tag>.bin
build-win\apps\ninfer.exe R:\model\qwen3_8_flash_next_iq3xxs\qwen3_8_flash_next_iq3xxs_v6.ninfer ^
  --prompt "<prompt>" --max-new 512 --greedy --kv-dtype fp8 --max-context 2048 --print-token-ids
```

**(b) 合并。** `python tools/qwen4exp/expert_profile.py merge -o .temp\p42d\merged.bin .temp\p42d\prof_a.bin .temp\p42d\prof_b.bin ...`：逐元素求和仍是路由频次矩阵，引擎 `NINFER_EXPERT_PROFILE` 的逐 bank 降序排名可直接消费；要求各 dump 形状一致（同 artifact）。

**(c) 评估（验收口径）。** `expert_profile.py coverage <merged> --routes <held-out dump>... -k 171 --require 0.95`：排名来自合并 profile、质量来自**未参与合并的**路由 dump（每层 K=171 个座位的质量占该层总路由的比例）。工具同时打印 layer-merged 与 per-matrix 两种读法（本 artifact 上两者相同：gate/up/down 三行的路由频次实测一致，引擎本来就是逐 bank 排名）。

**(d) 工具自检（2026-12-08，CPU-only，用已有 dump 复算）。**

| 读数 | 结果 | 说明 |
|---|---|---|
| `profile3` vs `profile_long` 路由，K=171 | mean **84.34%** / min 68.30% | 与 §5.10 的 84.34% 逐位复现，工具的掩码/口径正确 |
| merge(`profile3`+`profile_long`+`profile_compiler`) vs 后两者路由，K=171 | mean **99.13%** / min 86.91% | **in-sample 上界**，不能当验收证据；验收必须用未参与合并的 dump |

**(e) P4.2d 验收（待 GPU）。**

1. 合并 profile 对 **≥2 份未参与采集的提示**的 512-token 路由 dump：K=171 coverage **mean ≥95% 且 min ≥85%**（预检门槛；低于门槛先补采集，不跑端到端）；
2. 端到端：France 与 compiler 两提示 **512-token 稳态 ≥75 tok/s**（尾窗口径）且不劣于 `profile_long`；96-token 门禁口径不退化；
3. 数值：96-id sha `631CC9FD…EDE`、512-id sha `4BAF6CB2…CCA0` 逐位；
4. `gate3 -Model all -Ppl` GATE OK。

**工具**：`tools/qwen4exp/expert_profile.py`（`info` / `merge` / `coverage`，纯 CPU，不触 GPU）。

**(d) 内存 ballast（2026-12-08 补记）。** 采集/合并阶段的 dump 很小（144×512 float32 = 288 KiB），但产生 dump 的采集运行不小：host 侧一次峰值会以 `std::bad_alloc` 的形式在运行中途终止，留下半写 dump，且这种失败会伪装成"profile 覆盖率异常"（见 §5.10 的 84.34% 复现路径）。协议因此要求：① 采集运行前确认空闲 RAM ≥ 目标 host tier + **2.5 GiB ballast**（`ab.ps1` 的 `freeRAM > 40000` 预检即此口径）；② 离线工具 `expert_profile.py` 默认以 `--ballast-gib 2.5` 在进程生命周期内持有并 touch 该 ballast（`--ballast-gib 0` 关闭），使"机器 backing 不足"在启动时立刻失败，而不是在 merge/coverage 中途 bad_alloc。ballast 不参与任何形状/覆盖率计算。
## 6 路线再修正（2026-12-08，对照 Strata 主引擎 verify-window graph；§5.1–§5.3 的 hy4 引用作废）

### 6.0 模型更正

§5 的路线修正引用了 `engine/src/hy4flash/hy4_graph.hip.h` 的「层内两半图 × 84 launch」。**hy4 是混元4（Hunyuan4）模型，与本项目的 Qwen4（Qwen3.8-Flash-Next）不是同一个模型**。Qwen4 的 Strata 参考实现是 `engine/third_party/strata-llama/src/models/qwen4exp.cpp`（llama.cpp 分叉），主引擎机制在 `engine/src/core/verify.cpp`（`Verifier`）、`engine/src/core/expert_source.cpp`（专家源/上传）、`engine/src/core/pinned.cu`（pin 预算）、`engine/src/program/generate.cpp`（decode 主循环）。§5.1–§5.3 的「层内两半 capture / 重叠顺序」方案判定作废（保留为历史记录）；§5.5–§5.11 的实测与 profile/pin 结论继续有效。

### 6.1 Strata 主引擎的真实机制（源码位置）

- **window graph，不是整步图**：`Verifier::capture(int T)`（`verify.cpp`）在线程局部流上 `cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal)` → `record_window(T, cs_)` → `cudaStreamEndCapture` → `cudaGraphUpload`。图覆盖 **一个 window 的 T 个 token**（decode 时 T=1，投机时 T=spec+1），不是整个 decode 循环；每个 window 结束后的 host 决策（采样、是否继续投机）天然在 capture 之外。
- **独立发射线程**：`STRATA_VERIFY_ASYNC_LAUNCH=1` 时图 launch 放到单独主机线程排队，调用线程立刻返回去服务 CPU expert doorbell（decode 主循环 `generate.cpp`）；`STRATA_VERIFY_NODES` 可 dump 图节点。
- **全驻留 ⇒ zero-doorbell graph**：`verify.cpp:1378-1404` 只在 stage 的 `[lb_, le_)` 所有专家都驻留 VRAM cache 时选**无 doorbell 图**（无 CPU 握手、无 wait_flag）；否则选 **doorbell graph**：
  - GPU 端发布路由：`doorbell_publish` / `doorbell_publish_res` 把 routing ids/weights 写进 pinned mapped ring（`STRATA_DOORBELL_STORE=1` 改成 store 而非 PCIe 读改写）；
  - CPU 端服务：copy/fetch_dma 流上传 expert blob，然后 `raise_flag_b_ordered` 置位；
  - 图内 `wait_flag_ge` 自旋等待 flagA（plan 发布）/flagB（上传完成）——**所有 host 等待都表达成图内自旋**，所以 miss 不破坏 capture，也不需要 stream 同步。
- **PLE 的 host 等待也是图内 flag**：`verify.cpp:428-435` 注释指出 zero-doorbell window graph 里唯一的 host 等待是 **layer 1 的 wait kernel 自旋等 host 读完本 window 的 PLE 行**；`STRATA_VERIFY_EARLY_PLE_FLAG` 控制 raise 时机（CUDA 默认 0=launch 后 raise，与 layer 0 重叠；HIP 默认 2=首次 launch 前 raise）。这是 ninfer 可 capture 化的关键形态：**PLE 读取从「层内每层同步」改为「window 起点后台读 + 图内 flag 等待」**。
- **其他图内设施**（非本阶段必需，记录备查）：`STRATA_DF_BRANCH`（图内 side stream fork/join）、`STRATA_L2_PF`（等 CPU 专家时低优先级流预取下一层 dense 权重）、`STRATA_DF_PDL`（sm_90+ PDL）、`STRATA_FUSE_WAIT`（flag 等待折进 copy kernel）。
- **内存锁定**：Windows 默认 `STRATA_ARENA_PIN_GIB=29`（`docs/DETAILS.md:295-298`）；`STRATA_PIN_BY_NEED=1` 按 rank 注册、`STRATA_PARTIAL_PIN_GIB`（`SETTINGS.md:291`）；`STRATA_RESIDENT_PIN=0` 走 mapped 非锁定（= `--pcie-frac 0`）。⇒ ninfer 默认全 pin 32,018 MiB 偏大，已按 P4.2c 收到 29 GiB。
- **性能口径**：4090 官方 bench（`docs/bench-results/2026-11-29-community-rtx-4090-qwen3-8-flash-next-iq3-xxs/README.md`，`--pack iq3_xxs --expert-cache auto --spec 4 --mtp rt`）decode **148.3 tok/s（126.1–182.6）**、4K prefill 3703.5；11-22 UD-IQ3_XXS 版 174.5。**两者都带 MTP**；无 MTP 参考是 4090 页表路线 39.97 GiB pageable + 14.70 GiB VRAM cache ⇒ 92.7–95.0% 命中、**86.2–95.5 tok/s**（`src/runtime/engine/host_arena_budget.h:55-59`）。hub 加载日志（11-29 excerpt）：`loading the experts into RAM (about 47 GB) and locking part of them for the GPU.` / `filling the GPU's expert cache (9111 experts, 14.76 GiB of VRAM)`。

### 6.2 对 ninfer 的三条修正（取代 §5.2）

1. **capture 单元选错**：ninfer 试过「每层 MoE 图」（P4.3'，中性）与「整层 strip 图」（§5.11，layer 0 因 expert 上传等待失败）；Strata 是 **window 图**（跨 48 层、T 个 token）+ 异步发射线程，图内不含任何 `cudaStreamSynchronize`。正确目标不是「一层一张图」，而是「一个 decode window 一张图」。
2. **PLE staging 是唯一真正的 host→device 依赖**：ninfer 现在用 `cudaMemcpyAsync + event + cudaStreamSynchronize`（§5.11 的失败点），Strata 用「window 起点后台读 PLE 行 + mapped flag + 图内自旋」。前置改造 = PLE 读取异步化 + flag 化（`ple/gpu.cpp`、`ple_state.cpp` 的同步点；契约见 `src/models/common/text_arch/execution/ple_layer.h`）。
3. **miss 的 host 服务要异步**：Strata 是 copy/fetch_dma 线程 + doorbell flag；ninfer 的 P4.2a 静态座已把 miss 变成「读 host 地址」（11.88 GB/s、无事件、无拷贝），只差「上传/等待」路径在 capture 内出现（prefill 与 pivot 期）。若 window 图覆盖的 decode 期间专家集合固定（P4.2a），图内就无上传等待 ⇒ 具备 capture 合法性的基础。

### 6.3 修正后的工作顺序（取代 §5.3；P4.3/P4.4 旧名目作废）

- **P4.3'' window graph 原型**（第一优先）：在 static 臂（P4.2a 形态，29 GiB pin、profile 覆盖协议）上，把「一个 decode token 的 48 层」捕获成一张图（先 T=1；ThreadLocal 流、独立发射线程放到下一步），验证：capture 成功（无 illegal sync）、replay 有效、96-id 逐位、稳态不低于当前 static 臂（13.2–13.4 ms/token ≈75–76 tok/s）。若 PLE staging 同步仍是障碍，先做 PLE flag 化（P4.3''a）再做图。
- **P4.4'' 异步发射 + doorbell**：图 launch 移独立线程，host 线程并行做 PLE window 读取与（可选的）expert 预取；验收：每 token host 提交时间、`cudaGraphLaunch` 次数（48 层 → 1–2 次/token）、稳态 ≥ 13.2 ms 不退化后再谈 100。
- **P4.2b prefill −25%…−30%**、**P4.2d profile 采集协议**、**P4.2c pin 预算**保持（已完成/待做状态见登记册）。
- **收尾到 100 tok/s**：window 图 + 异步发射把 host 关键路径拿掉后，剩余是 host 读字节（P6.1 rank-major）与 profile 命中率；目标 10 ms/token 需 kernel 9.4 ms 内并让 host 读完全重叠。

### 6.4 结论

hy4 84-launch 双图方案（§5.1–§5.3）作废；qwen4 的 Strata 参考是 **主引擎 window graph + 图内 flag 表达所有 host 等待 + 独立发射线程 + pin 29 GiB**。ninfer 已具备其中两项半（静态座/永久划分/29 GiB 预算 + 静态腿直读），缺「window 图」「PLE flag 化」「异步发射」。这是 P4 的新关键路径。

### 6.5 P4.3'' 实现规格（Strata qwen4exp token-graph 逐行对照，2026-12-08）

**权威参考（`H:\TeleAgentWorks\.temp\strata-official\engine`）**

- `src/program/generate.cpp:7-8`：原生 qwen4exp 引擎是 `embed_row(token) -> 48 captured layer graphs (the CPU expert pool behind the doorbell) -> lm_head(R) -> sample -> embed_row(next)`；`:954` 注释 "plan v0.3 P3 A/B: two graphs per layer instead of one per token"（`--no-token-graph` 才是逐层两图）⇒ **默认捕获单元 = 每个 token 一张图**。
- `src/core/session.cpp:849-919` `session_capture_token`：单流 `cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal)`；每层 `block_layer_pre(...)` → （可选 device hit 路径）→ `doorbell_wait(d_flag, d_seq)` 自旋内核 → `copy_from_mapped(parts_dev, y_dev)`（**kernel 而非 memcpy node**："a copy-engine node splits the WDDM submission (measured 67 flushes/token)"）→ （可选 `moe_hit_add`）→ `block_layer_post(...)`；48 层后 `cudaStreamEndCapture` + `cudaGraphInstantiate` 一次；`TokenGraph` 存 `exec / y_src / parts_bytes`，`y_dev` 来自 `cudaHostGetDevicePointer(y_miss_host)`。
- `src/core/session.cpp:923-985` `session_run_token`：`stage_token(g,pos,pos_base,s)` 重填 pinned 参数（图捕获的是 pinned 源指针）→ `doorbell_reset` → `cudaGraphLaunch(tg.exec, cs)` → `cudaStreamQuery` 一次刷新 WDDM → 48 层循环：自旋等 `*seq >= l+1`（每 1024 spin / 2000 µs 才 query 一次并检错，20 s 超时）→ CPU pool 写 `y_miss_host` → 内存栅栏 → `*flag = want` 放行图内 `doorbell_wait` → 末尾一次 `cudaStreamSynchronize`。**PLE staging、采样、embed_row 全在图外**。
- `src/core/layer.cpp:1482-1560`（`block_layer_pre` 注释）与 `:1621`（`ple_stage_token`）：PLE 的 hash/gather 是 **host 操作**（qwen4exp.cpp 说明 ggml 无 int64/xor，表是 host 映射），**不能进捕获**；捕获内只有设备半 `ple_block(ple->emb_dev, bb.R, ple->hist, ple->w, po, ple->scratch, stream)` + `ple_history_advance(...)`，且只在 layer 1；每 token 由图外 `ple_issue_token` 填 `emb_host` + `ple_finish_token` 做一次 `cudaMemcpyAsync(emb_dev, emb_host, NG_N_EMBD*sizeof(float), H2D)` ⇒ **固定设备缓冲是捕获正确性的关键**。
- 层内拆分点：pre 以 doorbell 响铃结束，post 合并 pool 结果（"moe_combine needs the pool's answer and the pool needs the router's"）。

**ninfer 落点（本机 P4.3''）**

1. **P4.3''a PLE 固定 emb 缓冲**：`PleTextStage` 增加固定 decode embedding 设备缓冲（`decode_emb_`，`H×max_batch` bf16）；`ensure_ready` 拿到 ticket 的 E 后把值拷入固定缓冲，`apply` 设备内核只读固定地址；`begin/ensure_ready` 固定在 graph launch **之前**，`close` 在 launch **之后**。捕获体内不得出现 `ensure_ready` 的 host 轮询（对照 Strata `ple_stage_token` 在图外）。
2. **window graph = 现有整步机器**：`program/graphs.cpp::prepare_graphs` + `program/decode.cpp:112-119` 的 `ordinary_batch_body` 范围就是「一个 decode token」（ingress copy → `TextContext`/`ordinary_decode_batch`（含 PLE apply/commit）→ scatter → sample → egress），与 Strata window（T=1）同构，优先复用它而不是新写捕获器。
3. **门禁放宽（两处）**：`program_impl.cpp:118` 的 `use_cuda_graph(plan.use_cuda_graph && !text.ple)` 改为「PLE 允许捕获（当 staging 已移出且固定 emb 生效）」；`program_impl.cpp:2809-2814` 的 `every_layer` 判据在 static 永久划分（P4.2a）下允许 host-leg-addressable（MoE host leg 为设备地址读，无 host sync）。两处都先挂 opt-in `NINFER_WINDOW_GRAPH=1`，验收后转默认。
4. **嵌套图抑制**：捕获体内 `LayerGraphs`（P4.3' 的 per-layer MoE 图）不得再 launch（cudaGraphLaunch inside capture 非法）——复用 `layer_capture.h` 的 flag 机制（或直接 `graphs.enabled() && !capture_active`）。
5. **P4.4'' 后续**：GraphLaunch 移独立线程、host 线程并行做 PLE window 读取与专家预取（对照 `STRATA_VERIFY_ASYNC_LAUNCH` 与 doorbell 服务）——不属于 P4.3'' 验收。

**验收（P4.3''）**：capture 成功（无 `cudaErrorStreamCapture*`）；`[graph] ordinary decode captures whole layers` 出现；`cudaGraphLaunch/token` 48+→1；static 臂稳态 ≤13.2–13.4 ms/token 不退化；96-id `631CC9FD…EDE`、512-id `4BAF6CB2…CCA0` 逐位；`gate3 -Model all -Ppl` GATE OK。

### 6.6 P4.3'' 落地、根因与实测（2026-12-08 21:00–21:40，opt-in `NINFER_WINDOW_GRAPH=1`）

**代码落点**

基线 = 已提交 `1a1614d29`（捕获机器、两处门禁放宽、staged PLE）；本次工作区改动 = 修复集 4 文件 +51/−10：

1. `program_impl.cpp`：仅在 `NINFER_WINDOW_GRAPH` 未设置时打印 `[ple] CUDA Graph capture stays off`——捕获机器沿用已有整步图（`program/graphs.cpp::prepare_graphs` + `ordinary_batch_body`），未新写捕获器。
2. `graphs.cpp` 捕获 staging：捕获体前 `ple->window_opened(1,false)`（`PlePassWindow` 的 pass 级标记是 Host 代码，重放不会执行）、`set_capture_embedding(true)`、`begin/await_ready`；捕获后 `window_closed()`、`set_capture_embedding(false)`。捕获前先用 family 最大 batch 预热 embedding 缓冲：首窗定尺寸，后续只 copy 进前缀，**捕获指名的地址永不移动**。
3. `decode.cpp` 运行时 staging：`staged_ple = executable != nullptr && ple != nullptr && ple->present()`；每轮 `window_opened(1,false)` + `set_capture_embedding(true)` + `begin/await_ready` 在图 launch **之前**；launch 之后 `close_window()`（=Strata 的 host 半：hash tail 在图外按本轮 live 列推进）+ `set_capture_embedding(false)`。
4. `ple_layer.cpp`：`ensure_ready` 的 capture embedding 缓冲改为按需增长但只增不换址（`require` 防止"已被捕获指名后尺寸变化"），`embedding_` 只改视图不改指针。
5. 门禁：所有新增点用 `present()` 守卫——**首版漏了 `present()`，非 PLE 模型（moe35b/dense27b）在 `prepare_graphs` 里 `ple->stage()` 解引用空 `stage_`，gate3 两模型 0xC0000005 启动崩溃**；修后重跑。教训：`PleProgramState` 对非 PLE 模型存在但 `stage_` 为空，任何 `ple->stage()` 都必须先 `present()`。

**根因（首版 96-id 从第 49 位漂移、512 从 49 位漂移）**

捕获准备是 dry run，却留下两处真实 PLE 状态的痕迹：(a) 安装代表 TMA 镜像的 eager 预热轮关闭了一个**真实窗口**，`advance_tail` 用 dummy id 把 lane 0 的 Host 哈希尾推进成 `{eos,0}`、`started_=true`；(b) 捕获图的 warm replay 向捕获 PLE 设备历史追加一列 dummy。真实请求于是从"没人敲过的 token"起哈希——argmax 前 49 个 token 碰巧一致，之后近 tie 翻转（默认/eager 串行路径无此问题，故只有窗口图臂错）。
修复：`prepare_graphs` 在 warm-launch 后对每条 lane `stage().reset_slot()` 并 `device.synchronize()`（捕获期无请求 ⇒ 交回干净 lane；注释里写清"capture 是 dry run 但不保证无痕"）。

**实测（新 v6 工件，static+profile_long，`--max-context 2048`，96/512 两次）**

| 臂 | prefill tok/s | decode tok/s（summary） | tail6 ms | 96-id | 512-id |
|---|---|---|---|---|---|
| eager static（对照） | 26.6（pivot 计入 prefill） | 47.3 | 17.0 | `631CC9FD…EDE` ✓ | `4BAF6CB2…CCA0` ✓ |
| window graph | 55.3（pivot 在捕获期/不计 prefill） | 50.1 | 17.8 | `631CC9FD…EDE` ✓ | `4BAF6CB2…CCA0` ✓ |

- 两臂 96/512 ids **逐位一致**；`[graph] capture measured +28.0 MiB (allowance 12.0 MiB)` 超支 16 MiB，保留 arena 并记录。
- 稳态 stage 窗口（最后 3 轮）：wg `host_submit 2.1–7.9 / gpu_span 15.6–21.4 / wait 12.6–13.6 ms`；eager `host_submit 10.0–19.3 / gpu_span 14.5–23.4 / wait 4.1–4.5 ms` ⇒ **48+ 次 launch 压到 1 次、host_submit 降到约 1/2，但稳态 token 时间没降（17.8 vs 17.0），GPU kernel 时间成为新的墙**。
- 与 §6.5 的 ≤13.2–13.4 ms/token 对照需注明口径：那是更短上下文/早期工件上的读数；本次 512-token 上下文下两臂 tail6 均 17 ms 上下，**同口径下窗口图未带来稳态收益**。
- 启动成本：捕获体（dry run）内部触发了一次 `pivot_partition`（2.33 s）+ 代表图 warm 启动；prefill 完成后正式 pivot 0.44–0.46 s。启动多付约 2.3 s 是遗留项（应在启动期用已规划静态 seat 直接布局，跳过捕获内 pivot）。

**验收对照（§6.5）**：capture 无 illegal sync ✓；`cudaGraphLaunch/token` 48+→1 ✓；96/512 ids 逐位 ✓；稳态不退化 ✗（同口径持平/略差）；`gate3 -Model all` 首版被非 PLE 崩溃误伤、已修后重跑；PPL 待跑。

**判定与下一步**：P4.3'' 的工程价值是"捕获单元与 Strata 对齐 + PLE 状态机图外化 + host_submit 降低"，但本机瓶颈已从 launch 数转为 **GPU kernel 时间**（`gpu_span ≈ token 时间`、`wait` 只剩 4 ms）。收尾顺序：gate3/PPL 门禁 → 登记/提交（opt-in 默认关）→ P4.4'' 之前先补一步 **GPU kernel census/occupancy 分析**（96/512 两臂 busy 分布、可合并或可增占用的 kernel），否则独立发射线程只会空转。


## 6点七、GPU kernel census（2026-12-08 晚，P4.4'' 前置测量）

目的：窗口图已把 launch 开销压掉，需先量化"稳态 17 ms/token 里 GPU 到底在算什么"，否则独立发射/重叠优化没有落点。方法：`.temp/p47/prof.ps1`（static+profile_long、nsys `--trace=cuda,nvtx --cuda-graph-trace=node`）采集 96-token 两臂，`.temp/p43/analyze.py` 以引擎自己的 NVTX `decode.ordinary_round` 为窗口做 kernel 家族归因。

| 指标（nsys 口径，96 token） | eager static（`eager96`） | window graph（`wg96n`） |
|---|---|---|
| capture rounds / kernels | 95 / 87,765 | 95 / 89,589 |
| avg round window | 24.72 ms | 26.53 ms |
| **avg GPU busy** | **13.92 ms** | **14.29 ms** |
| avg inter-kernel idle | 10.63 ms | **1.20 ms** |

两臂 kernel 家族预算（ms/token，合计≈busy；两列分别 eager / wg）：

| family | eager | wg | family | eager | wg |
|---|---|---|---|---|---|
| lin_group | 3.68 | 3.86 | routes | 0.471 | 0.469 |
| gate_up | 2.06 | 2.06 | norm | 0.248 | 0.254 |
| down | 1.67 | 1.77 | router | 0.217 | 0.240 |
| q5_simt | 1.11 | 1.17 | gdn_upd | 0.218 | 0.213 |
| hc_mix | 0.975 | 1.00 | qsa_mma | 0.123 | 0.124 |
| gemv | 0.952 | 0.976 | sliced_mma | 0.102 | 0.090 |
| pair_tail | 0.969 | 0.951 | gdn_ctrl | 0.097 | 0.111 |
| linear | 0.746 | 0.744 | gdn_conv | 0.061 | 0.065 |
| qsa_prep | 0.055 | 0.045 | rmsnorm | 0.051 | 0.049 |
| qsa_idx | 0.047 | 0.041 | qsa_tail | 0.020 | 0.018 |
| qsa_merge | 0.024 | 0.025 | other | 0.024 | 0.026 |

结论：① 窗口图把 nsys 口径的 inter-kernel idle 从 10.6 ms 压到 1.2 ms ⇒ **发射侧已不是瓶颈**（真机 `host_submit` 2–8 ms、`wait` 12–14 ms 与该读数一致）；② 两臂 GPU busy 均 ≈14 ms/token，**真机稳态 17.0–17.8 ms 中 kernel 时间占约 14 ms**，剩余 ~3 ms 是 PLE staging 拷入、egress D2H、采样与最终同步等未计入 kernel 的项；③ 100 tok/s（≤10 ms/token）要求再削 **≥4.3 ms**，按占比依次是 `lin_group`（48 次 M=1 GEMM，≈3.86 ms）、MoE `gate_up`+`down`（≈3.83 ms）、`q5_simt`（lm_head 248,320×2560 的 5-bit 行切 GEMV，≈1.17 ms）、`hc_mix`≈1.0、`gemv`≈0.98、`pair_tail`≈0.95。

口径注意：`analyze.py` 的 `kern/tok` 列是"每 round 该家族记 1 次"的计数缺陷（恒 1.00），只有 `ms/tok` 有效；WG 臂必须 `--cuda-graph-trace=node`，否则默认 trace 不记录图节点内核（首次 `wg96.sqlite` 只拍到捕获 dry-run 的 4,341 个 kernel）。

**对 P4.4'' 的修订（有实测依据）**：独立发射线程 + doorbell 重叠解决的是"提交/等待"而非 kernel 时间，在 busy≈14 ms 的现状下收益上界 ≈3 ms；因此 P4.4'' 拆成两步——(a) 先做 kernel 时间削减（lm_head GEMV、MoE gate_up/down 合并或提高占用、`lin_group` M=1 批量效率），(b) 再按 Strata `verify.cpp` 的形态做异步发射/重叠，吃掉残余 host 项。顺序与验收写进 register/HTML。

## 6点八、P4.2b 收尾：永久划分在启动期安装（2026-12-08 晚）

§6.6 的窗口图臂暴露了一个结构性事实：WG 臂的 prefill 是 **54.9–55.3 tok/s**，而 eager static 臂只有 **26.6–28.8**——差别来自 pivot 的安装时机（WG 臂在捕获 dry-run 里触发了一次 `pivot_partition`，prefill 因此跑在永久划分上）。这与 Strata 的结构一致：参考引擎在**加载期**安装专家层级（`load_experts_tiered`），请求路径不付划分成本。于是把永久划分的安装点从"第一个 prompt 完成的 commit"前移到**Program 启动期**（`src/models/common/text_arch/program/program_impl.cpp`，启动 `device.synchronize()` 之后、`prepare_graphs()` 之前调用 `execution::pivot_experts_for_decode(device.stream)` 并再同步）。

| 指标（eager static，新 v6 工件） | 改前 | 改后 |
|---|---|---|
| 96 token prefill | 28.8 / 26.9 tok/s | **53.2** |
| 96 token decode | 39.0 | 39.0 |
| 512 token prefill | 26.6 tok/s | **52.4** |
| 512 token decode / tail6 | 47.3 / 17.0 ms | 45.3 / **14.3 ms** |
| ids（96 / 512） | `631CC9FD…EDE` / `4BAF6CB2…CCA0` | **逐位一致** |
| gate3 `-Model all -Ppl` | — | **GATE OK**（qwen4exp 20.9 / moe35b 207.0 / dense27b 46.8 / PPL 58.1452 `e54f9cb1`） |

`[pivot]` 实测：启动期一次划分 2.46 s（install 3.8 + materialise 2398 + publish 58.8 ms，uploads 24,704 行/14,829.5 MB）；prompt 完成后的重划分 0.44 s（uploads 10,056 行/6,694.8 MB）仍存在，因为 prefill 的 `ensure_split` 会 `pivot_reset()` 一次。剩余项：① 二次请求的 re-pivot（每次 prompt 0.44 s）未验，若 prefill 期间不需要窗口池则可跳过 reset；② 启动期划分 2.4 s 计入启动时间，与 Strata 的加载期层级安装同量级。
## 6点九、P4.4''(a) kernel 时间削减：开工子计划（2026-12-08 晚）

§6.7 的 census 把 decode 稳态 17.0–17.8 ms 切成 `GPU busy ≈ 14 ms + host 残余 ≈ 3 ms`，而窗口图臂的 inter-kernel idle 只有 1.20 ms ⇒ 先做 GPU kernel 削减，(b) 异步发射只吃残余。子计划按「收益 × 风险」排序，每项独立 A/B、独立门禁、独立登记：

| 序 | 目标 | census 基线（eager / wg ms/token） | 手段（先 A/B 既有旋钮，再改 kernel） | 预期 | 验收 |
|---|---|---|---|---|---|
| a1 | `ggml_linear_group_kernel`（mixer q/k/v/z 四投影合发） | 3.86 / 3.86 | 先 A/B `NINFER_LINEAR_GROUP=0`（已测：wg 臂 decode 44.1 vs 45.8，**合发更快，保留**）；再改 warp 内 K 切分：一行由 2–4 warps 分块、共享内存归约，lane 的 2–3 次 `dot32` 变为 1 次；同 block 共享 `x` | 1.3–1.8× | `tests/ops/test_ggml_block_decode.cu` + 线性 oracle；96/512 ids 逐位；tail6 下降 |
| a2 | MoE `up_mma_mix` + down 组（10 experts/layer） | 2.06 + 1.77 / 3.83 | 先 A/B `NINFER_MOE_GATE_UP_MMA`、`NINFER_GATEUP_WS`、`NINFER_MOE_DOWN_MMA`、`NINFER_EXPERT_ITEM/TILE`；再做 row-block 内 split-K/occupancy（当前 lane/row 串行 80 组） | 1.3–1.6× | 同上 + `bench/ops` 对应 bench |
| a3 | lm_head `q5_rowsplit_gemm_simt`（248320×2560） | 1.17 / 1.17 | 16 B 向量化取数 + 4 路 ILP；q5 解包用 `dp4a` 等价形式（保持逐位：先证明 host 参考 oracle 不变） | 1.2–1.4× | `linear_topk` 测试 + ids |
| a4 | `ggml_swiglu_pair_tail` / `bf16_a16_gemv` / `hc_mix` / `select_routes` | 0.97+0.95+0.97+0.47 | 合发/常量表/扩 occupancy（按 a1/a2 成果评估） | 1.1–1.3× | 同上 |

规则：每次只改一项；改动前后在同一 96/512 运行（static+profile_long，`NINFER_WINDOW_GRAPH=1`）上取 tail6 与 ids sha；内核级改动必须先过 `tests/ops` 对应 oracle 与 `bench/ops` 基线；`gate3 -Model all -Ppl` 作为合入门禁（每项或每两项一次）；任何回归（>2%）回滚。目标：14.0 ms busy → 9.5–10.5 ms，加上 host 残余 ≈3 ms 的重叠，单 token ≈ 10–11 ms（≈90–100 tok/s）。

**a1 结果（2026-12-08 22:0x，Q6_K 分支化解，已位级验证）**：新增 `bench/ops/linear_group_bench.cu`（实启 v6 形态：12 索引 attention 层 + 36 GDN 层，48 组/ token，位级 oracle PASS `checks=384 max_abs_error=0`）。基线 48 组/ token 热 **2,863 µs**（420 GB/s = 41.7% roofline 1008 GB/s）、cold 3,231 µs；热点是 Q6_K——27/48 组含 Q6_K，占 **81.6%** 时间（311 GB/s），无 Q6_K 组已 905 GB/s（89.8%）。`src/ops/linear/ggml/ggml_gemv.cuh` 的 `dot32<Q6_K>` 逐 lane `sub = group_in_block % 4` 四分支（循环内 int8 符号选择）改为无分支（8 组 h 符号预取 + 模板化 d 选择，整数等价、溢出安全）。修后热 **1,232 µs**（indexed 268.3 + GDN 964.0 µs；**966/980 GB/s = 95.8/97.2% roofline**）、cold 1,657 µs，oracle 仍 PASS。模型 96 臂（static+`profile_long`，`NINFER_WINDOW_GRAPH=1`）：**decode 55.8 tok/s、tail6 16.1 ms**（修前 45.8 / 17.8），ids sha `631CC9FD…EDE` 逐位；捕获 `[graph] capture measured +17.2 MiB (allowance 12.0 MiB: exceeded by 5.2 MiB; the arena keeps its reservation)`。**512 臂被第三次整机 wedge 阻断**（见 P4.2f），P4.2f 修复重启后补测。

### 6.10 P4.2f 修复后基线（2026-12-08 23:0x，wg 臂 nsys node trace）
`NINFER_IO_JOIN_TIMEOUT_MS` 修复（P4.2f）落地后，static+`profile_long`、「The capital of France is」96 token（`--max-new 96`）稳态最后 8 轮（`--cuda-graph-trace=node`，`.temp/p47/v45_wg96n.sqlite`，`budget.py`）：

- 窗口 **15.57 ms**、kernel busy **9.74 ms**、gaps **5.83 ms**；模型口径 decode 58.8 tok/s（summary）、tail6 15.6 ms。
- 每 token kernel 预算（ms，calls/token）：`ggml_linear_group` **1.645**(48)、`routed_swiglu_gate_up` **1.458**(48)、`routed_swiglu_down` **1.234**(48)、`q5_rowsplit_gemm_simt` **1.057**(37)、`hc::mix::up_mma_mix` **0.881**(97)、`bf16_a16_gemv` **0.845**(96)、`ggml_swiglu_pair_tail` **0.734**(48)、`select_routes` **0.425**(48)、`hc::norm` 0.232、`ggml_linear` 0.201(12)、`router_vector` 0.198、`gdn recurrent` 0.193、`qsa sparse_mma` 0.112(12)，其余 <0.1；合计 9.74 ms。
- 对比 §6.7（Q6_K 修复前）：`ggml_linear_group` 3.86→1.645、MoE `gate_up+down` 3.83→**2.69**、q5 1.17→1.06；token 从 17.0–17.8 降到 15.6 ms。
- 结论：**GPU busy 已 ≈9.7 ms，剩余 5.8 ms 是图内间隙**。a2（MoE 2.69 ms，目标 1.3–1.6×）+ a3（q5 1.06）+ a4（mix/gemv/pair_tail 2.46）需合计削 ~2.5–3.0 ms，再把 5.8 ms 间隙干到 ~1–2 ms（P4.4''(b) 异步/门铃或图结构），才有 10–11 ms/token。**下一步：a2。**

**a2 前置分析（2026-12-08 23:1x，源码核对）**：MoE decode 的 `routed_swiglu_gate_up_item` / `routed_swiglu_down` 两个 kernel（§6.10：1.458 + 1.234 ms）已经过 exhaustive 调参，工程 ledger 224–233 记录了：ws 变体在 4K mix 上 **+6.9%**（默认关）、f16 变体仅 IQ3_XXS 实验且收益不稳、`EXPERT_TILE=128` 在每 expert 行密度 63–125 时 **−14%–−20%**（默认 64）、`kUpMmaIBlocks=2` **−3%**、byte-loop 的 `__vsub4` 形式 **−0.9%**。另外 `gate_up_mma`/`down_mma` 只在 `tokens>=47`（`row_block_applies`，`kGroupedFirstTokens=47`）时启用，**decode（tokens=1）根本不走 tensor-core MMA 路径**，所以 a2 不是"翻开关"而是要么做 decode 专用 MMA item（e.g. 8-route tile）、要么接受现状。综合：a2 的 1.3–1.6× 预期与既有 ledger 证据冲突，**下一步先做 5.83 ms 图内间隙归因**（比 a2 的 2.69 ms 更大），再决定 a2 的具体形态；两者都按 §6点九 的规则独立 A/B、独立登记。
