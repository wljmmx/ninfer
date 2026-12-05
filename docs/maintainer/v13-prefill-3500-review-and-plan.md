# v13 Prefill 3500 tok/s：Strata 对标核实与逐项执行计划

> 本文是对 `docs/maintainer/v13-prefill-3500-handoff.md`（提交 `edbd863b8`）的独立复核。
> 方法：把 handoff 的 S1–S13 / D1–D13 逐条回到 Strata 源码（`H:\TeleAgentWorks\.temp\strata-official`）
> 与本仓库代码（`H:\TeleAgentWorks\infer-4090-port\infer`，HEAD `edbd863b8`）核对，并用台账
> 281/284/290/291/292 的实测数据重算目标账。
>
> **结论先行：机制对标基本准确；但预算表所用的三个数已过期或自相矛盾，按原计划走 3500 不可达。**
> 下面给出修正后的账、方向判断和可逐项执行的计划。

---

## 0. 结论摘要

1. **对标本身可信**：S1–S13 与 Strata 源码逐条吻合（§1）；仅三处需要补正——staged/streamed 两档不可混写、pin 是"与加载流水线并行"而不是"加载完再注册"、4K 热态墙是 1.056–1.110 s。
2. **D 表 3 处需要修正**（§2）：D5（每 job 字节不是常数 600 KB，是 artifact 的 packed stride，逐 bank/逐层 0.41–0.62 MiB）、D7（`issued` 水位其实已有，缺的是批量领取）、D10（`ring_ready_armed` 不在当前树，现存的是 `pred_ring` 预测路径）。
3. **预算表的数已过期**：handoff 用内核 1,605 ms（台账 289 的"三开关全开" A/B 臂），最新实测是 **1,290 ms**（台账 281/291）；feed 预算写 ≤1.15 s，而 handoff 自己的探针（台账 290）实测加权 feed 是 **1.36–1.49 s**。两个数放一张表，算术上已经装不进 1.157 s。
4. **按原计划（静态补集 + 按层 pin）的墙钟天花板 ≈ 3.0–3.1k**：当前 pin 21.5 GiB 只覆盖 tier 槽位的 66%，按台账 290 的速率 feed ≈1.2–1.25 s；重叠后 `max(feed, kernel 1.29) ≈ 1.29 s → 3.14k`。要 3500，feed 必须 ≤1.157 s——按 23.9/20.4 两档速率倒推，需要**84% 的字节覆盖（约 27 GiB 可注册）**，且内核 ≤1.157 s。两个条件都不在"当前已达成"之列。
5. **一条被计划忽略的替代路线**：路由驱动的 30 键/层上传（台账 284）只搬 18.7 MB/层 ≈ 0.9 GB/4K，是静态补集的 1/20；它的墙是 **920 ms 的逐层串行链**（wait 9.6 + ring publish 3.7 + set 0.9 + fill 2.5 ms/层），不是带宽。把它异步化，墙 ≈ kernel + 0.1–0.2 s，比静态补集更接近目标。
6. **内核是 3500 的天花板**（1.29 → ≤1.157 需 −133 ms）。P5 不能放最后，必须与 feed 工作并行立项。
7. **P10 修正（f 实测后，2026-12-05）**：静态前缀**不省字节**。4K 单 pass 的 fill/H2D 集恒等于**该 pass 的路由集**（25,836 键、**23,453 MB**、16.4 GB/s ≈ 1.5 s 读），与设备驻留容量无关（池 14,829→7,623 MiB 时总量不变、只是 −15 % 速度）；每 bank 冻结前缀还要先预载 8.8 GB ⇒ 总量 f=1 时不变、f<1 时更贵（身份前缀实测 f=0.339 → +18 %）。R1 只剩"L+1 补集可在 L 发布"的重叠价值，硬底 1.32 s 读 + 0.94 s H2D，必须当调度命题重做。

---

## 1. Strata 对标（S1–S13 逐条核实）

| # | 机制 | Strata 源码（已核对） | 核实结论 / 需补正 |
|---|---|---|---|
| S1 | 主机副本：整块 reserve，先整块 `cudaHostRegister(Portable)`，被拒则按层切片注册到首个失败 | `engine/src/core/pinned.cu:1087-1174`（整块 + 阶梯），`:1274-1323`（Deferred 构造 + `register_slices`） | ✅ 成立。**补正**：`register_slices` 是按层**与加载流水线并行**（`ready` 计数逐层放行），不是"全部加载完再注册"——P1.1 的落地顺序要照这个，否则 21 GiB 已触页的注册既慢又可能失败 |
| S2 | 未注册剩余交给 `platform::lock_resident()` 锁工作集 | `pinned.cu:1139-1143`、`:1167-1169`、`:1311-1320` | ✅ 成立；大页分支认为"不可换出，无需锁" |
| S3 | 流式量：补集 341/bank × 3 × 48 = 26.9 GB | `engine/include/strata/prefill/share_rules.hpp:38-47`（staged vs streamed 的分界）+ Strata 日志（link 22.7 GB/s、15497/24576 不在卡上） | ✅ 成立。**补正**：26.9 GB 是 Strata **streamed 档**（chunk ≥ limit）的量；staged 档只搬路由用到的专家，两档不可混写成"永远 26.9 GB" |
| S4 | stage 线程：2–4 个 `strata-stage`，`kRing=16` 块 pinned 缓冲，每块一个 expert blob（~1.74 MB），普通 memcpy | `engine/src/prefill/prefill.cpp:1126-1184`（`Stager::init`）；`kRing = 4 * threads`（`:2546`） | ✅ 成立（1.74 MB 是它工件的大小，不是可调常数） |
| S5 | 作业领取：`head` 是 `gen<<32\|n<<16\|next` 的 CAS，一次领 batch（≤32，≤kRing） | `prefill.cpp:1253-1263`（`claim`） | ✅ 成立 |
| S6 | 缓冲回收：job i 复用 buffer `i%kRing` 前等 `issued > i-kRing` 与 `ready[i-kRing]` | `prefill.cpp:1216-1231` | ✅ 成立 |
| S7 | 发起线程只做 `wait(j)` → `cudaMemcpyAsync` → `issued_one(j)`（记 dma_done 事件） | `prefill.cpp:1298-1309`（`wait`/`issued_one`）；调用点 `:4742、:4850、:4905、:7071、:8816`；memcpy `:1240` | ✅ 成立 |
| S8 | 跳过未用：`skip(j)` / `pass(j)` 推进水位 | `prefill.cpp:1285、:1289`；调用 `:8668、:8816` | ✅ 成立 |
| S9 | 提前量：chunk 开头按层序把"全部非驻留"排完，压在注意力半段下；在飞 96–512 blob | `prefill.cpp:4670-4724`（`stream_all` 建全表并 `stager->start`）、`:356-358`（从 limit 起才 stream） | ✅ 成立。**补正**：只有 chunk ≥ limit 才 stream-all；低于 limit 是 staged（读回路由、只取缺失）。这两个档对应两套墙钟模型 |
| S10 | 同步：每条 copy stream；每个 group/batch 只 wait 一次 | `prefill.cpp:5819、:7122`（handoff 引用，本轮未逐行复核） | ✅ 方向成立（按 group 一次 wait）；行号待复核 |
| S11 | 缺失判定：主机侧驻留镜像表，无 D2H | `prefill.cpp:4692-4694` | ✅ 成立 |
| S12 | 速率基准：24.1 GB/s = `cudaMallocHost` 源、256 MiB × 4 bursts、取最快 | `engine/src/program/generate.cpp:2915-2979`（`probe_pcie_h2d_gbps`） | ✅ 成立 |
| S13 | 层时间预算：1.74 MB/blob、~70 µs；594 MB/层 ÷ 24 GB/s ≈ 25 ms | 由 S4/S12 推出 | ✅ 成立（是推导，不是独立测量） |

**对标层面的两个关键补充**：

- Strata 的 4K 热态墙是 **1.056–1.110 s**、冷态 2.102 s（台账 252），其内核 **1,065 ms**（台账 125）。3500 的参照是它的**热态**，不是冷态。
- Strata 的 `cudaHostRegister` 在 64 GB 机器上对 31.64 GiB 整块失败，按层切片约 1/3 留 pageable（台账 290 引用）。**这是"为什么必须按层注册"的原始出处**，也是"覆盖不满"的原始出处。

---

## 2. 本项目现状与差异（D1–D13 核实）

| # | 手写结论 | 核实 | 证据 / 修正 |
|---|---|---|---|
| D1 | 主机副本按 stride 分类主序，层 slot 分散在 3 个类里，字节前缀盖不住整层 | ✅ **成立**（且比手写更彻底） | `host_expert_residency.h:2277-2353`（`rebuild_layout`：S 段按 bank、D 段按类）；`configure_static_slots` 全仓无调用 → `static_per_bank_` 恒 0 → 补集全部落在 D 的类池。**字节前缀 [0,pin) 覆盖的是"前几个类 × 全部层"**，不是"前几层"——这正解释日志里每层都有一段冷页（`p_lock.err.log` layer 12 `stage_memcpy_ms=1229`） |
| D2 | pin 覆盖是 `cudaHostRegister` 字节前缀 | ✅ 成立 | `model_instance.cpp:1650-1730`（整段优先、失败按 `layer_slice` 阶梯、`pinned_bytes` 前缀）；`:974-975` 调用，`:943` `layer_slice = host_ask/layers` |
| D3 | 剩余驻留无（VirtualLock 实测 0 MiB） | ✅ 成立（代码已有，效果为零） | `host_expert_residency.h:1021-1050`（`lock_remaining_in_ram`，1 GiB 步进降到 32 MiB）；`model_instance.cpp:1305` 在最后一个 bank 填完后调用；实测 `[host] working-set lock: 0 MiB of 10894 MiB` |
| D4 | 大页 4 KiB | ✅ 成立 | `model_instance.cpp:1665` `VirtualAlloc(MEM_RESERVE)` 普通页 |
| D5 | stage 每 job 600 KB、单线程 3 GB/s vs Strata 1.74 MB / ~25 GB/s | ⚠️ **需修正** | 每 job 字节 = `min(arena_bytes, pitch)`，`pitch` 是 artifact 的 packed stride，**逐 bank/逐层不同**（日志 381–638 MiB ÷ 918–1021 keys ≈ 0.41–0.62 MiB）；`expert_cache.cpp:1285-1320`。600 KB 只是其中一种层。真正的杠杆是 **k 个专家合并成一个 job**（P2），"每 job 字节数"本身不是可调参数 |
| D6 | 每 job 一次 atomic/条件变量，无批量领取 | ✅ 成立 | `expert_cache.cpp:939-950`（`claim` 一次一个） |
| D7 | 每 job 一个 `ready`（有），**无 `issued` 水位** | ❌ **不成立** | `expert_cache.cpp:1043-1047` 已有 `issued` 水位；没有 `skip/pass` 是因为 job 列表只含真实 miss（静态补集没有被跳过的项）。差异只在批量领取，不在水位 |
| D8 | 静态补集全喂，不判"会不会用到" | ✅ 成立 | `expert_stream.cpp:3214` `kSplitSetUpdateTokens=8`；`:4927-4928` `complement_only = tokens > 8` |
| D9 | 每层计算前同步喂本层 | ✅ 成立 | `expert_stream.cpp:4906-4948`（install → feed → publish → `ring_wait_ready`） |
| D10 | L+1 提前量试过（每层 armed event），无收益已回退 | ⚠️ **需修正** | 当前树无 `ring_ready_armed`（仅 handoff 文档提到）。现存的是 `pred_ring`（预测下一层路由，`ffn.cpp:1167-1290、:1900-1901`），与"静态补集 L+1"不是同一机制。台账 292 也确认"L+1 提前喂"**本轮未落地**，且直接换静态补集会变成每层 716 MiB 串行 |
| D11 | 每层主机建表 + 4 KiB H2D | ✅ 成立 | `expert_stream.cpp:4931-4947` 三张表；`expert_cache.cpp:4950-4993`（每 bank 512 项 × 8 B = 4 KiB） |
| D12 | 主机侧已知（静态补集），无 D2H | ✅ 成立 | 同 D8/D9 |
| D13 | group 边界每层一次 | ✅ 成立 | `ring_wait_ready` 每层一次（`expert_cache.cpp:4995-5005`） |

**实现状态速览**（对照 handoff 的 P0–P5）：

| 计划项 | 状态 |
|---|---|
| P1.1 按层 slot 区间多段注册 | **未实现**（`host_expert_residency.h` 无 `register_layers`） |
| P1.2 未覆盖尾段 `lock_remaining_in_ram` | **已实现**（`b18eb1e97`），但实测 0 MiB |
| P2.1 blob 合并 k 专家 | **未实现**（`RingStager::Job` 一个专家） |
| P2.2 批量领取 | **未实现**（`claim` 一次 1 个） |
| P2.3 线程上限 4→8 | **未实现**（`start()` 里 `n>4 → 4`，缺省 2） |
| P3.1 L+1 重叠 | **未实现**（台账 292 明确"本轮未落地"） |
| P3.2 group 边界 wait | **未实现**（每层一次） |
| P4 设备侧寻址 | **未实现**（kernel 仍读 `ring_offsets[expert]`，`expert.cuh:88-104`） |
| P5 内核 | **部分**（289/288/285 已做：dense cuBLAS、requant smem、WS 回退） |

---

## 3. 目标账重算

**目标**：4,052 token / 3500 = **1.157 s**。

| 组成 | handoff 的数 | 复核后的数 | 依据 |
|---|---|---|---|
| 内核 | ≤1.05–1.15 s（按 1,605 ms 算） | **1,290 ms 当前**；目标 ≤1.157 s | 台账 281（124 寄存器帽后 1,499.8→1,290.1）、台账 291（"对 1.29 s 内核"）；1,605 ms 是台账 289 的 A/B 臂 |
| feed（26.9 GB） | ≤1.15 s = 23.4 GB/s | 34/48 层 pinned → **1.36–1.49 s**（18.7–20.4 GB/s） | 台账 290：pinned 23.9 GB/s、pageable 直连 14.5、staging 20.4 |
| 序言（加载） | 未列 | **1.2–2.8 s（每进程一次）** | 台账 246–248：首个 kernel 在 t=2829 ms，1435 次小 H2D |
| 冷页惩罚 | 0 | 0（前提是 pin 覆盖到位） | 台账 290/291 |

**三段墙（4K，不含序言）**：

- 不重叠：feed 1.36 + kernel 1.29 = 2.65 s → 1.53k
- 重叠：max(1.36, 1.29) = 1.36 s → **2.98k**
- 重叠 + 内核 1.157：max(1.36, 1.157) = 1.36 s → 仍 2.98k（**feed 是约束**）
- 要 3.5k：feed ≤1.157 **且** kernel ≤1.157

**静态补集能不能把 feed 压到 1.157？** 先看当前覆盖率：`pinned_bytes` 21.5 GiB / 32.4 GiB grant ≈ **66% 的槽位字节**（日志 `[host] pinned prefix` + `[ctl] host tier` 可查）。按台账 290 的两档速率：

```
0.66 × 26.9 / 23.9 + 0.34 × 26.9 / 19～20.4
= 0.74 + 0.45～0.48 = 1.19～1.22 s
```

——与"34/48 层"探针的 1.36 s 同量级（探针的 arena 用 1 MiB pitch，覆盖率只有 71%，且尾段按 33.8 ms/层）。**结论：当前 pin 下 feed ≈1.2–1.36 s，重叠后墙钟 = max(feed, 1.29) ≈ 1.29–1.36 s → 3.0–3.14k。**

要 feed ≤1.157 s，按同样两档速率反解：

```
x × 26.9/23.9 + (1-x) × 26.9/20.4 ≤ 1.157  ⇒  x ≥ 0.84
```

即**需要 84% 的字节覆盖**（约 27 GiB 可注册；比当前 21.5 GiB 多 5.5 GiB）。这正是 P0.1 要把 `NINFER_HOST_PIN_GIB` 试到 26/27 的原因：**27 GiB 是静态路线成立与否的分界线**。

**这条路的风险**：1.16 s 依赖三个前提同时成立——(a) tier 的已填页可原地 `cudaHostRegister` 且不劣化；(b) 84% 的注册真的按层连续（qwen4exp 的 down stride 逐层不同）；(c) 尾段 16% 能走 20.4 GB/s 的 staging。任何一条打折，feed 就 >1.2 s，3500 落空。

**替代路线（路由驱动，台账 284）**：

```
4K 每层只缺 ~30 键 = 18.7 MB/层 ≈ 0.9 GB/4K（静态补集的 1/20）
墙 = 920 ms 的逐层串行链（wait 9.6 + ring publish 3.7 + set 0.9 + publish 0.2 + fill 2.5 ms/层）
```

这条路的墙是**串行链**，不是带宽。把 prepare/wait 改成"一层提前 + 双缓冲"（台账 241/242/244 的设计），串行链可降到 ~3–5 ms/层（0.15–0.25 s），墙 ≈ kernel + 小量。**这条路的 3500 门槛只剩内核**，比静态补集少一个 feed 约束。

---

## 4. 方向评估：哪些对、哪些必须改

| 项 | 判断 | 理由与改法 |
|---|---|---|
| P0 环境与基线 | ✅ 对，但不完整 | 缺"内核基线"和"逐层墙分解"。P0.2 的 `NINFER_HOST_PIN_GIB=22/24/26` 仍是关键决策点，但要用 **P1.1 之后的按层路径**量，而不是现在的字节前缀 |
| P1.1 按层注册 | ✅ 机制对，验收口径要改 | 改成"与填充流水线并行注册"（Strata `register_slices` 形状），验收看**字节覆盖率 ≥84%**；"34 层"是探针的 arena 口径，不是 tier 口径 |
| P1.2 尾段 lock | ⚠️ 环境受限 | `VirtualLock` 实测 0 MiB；提权前应先试 `SetProcessWorkingSetSize` 抬工作集配额，再试 `PrefetchVirtualMemory` 预热；都不行就接受尾段 20.4 GB/s |
| P2.1/P2.2/P2.3 stage 提速 | ✅ 对且最高性价比 | `dma_wait_ms` 只有 0.3–0.7 ms/层（`p_lock.err.log`），说明瓶颈在 stage memcpy，不在 DMA。合并 job + 批量领取 + 8 线程是直接杠杆 |
| P3.1 L+1 重叠 | ✅ 对，但工作量被低估 | 台账 292 已证明"直接换静态补集会每层 716 MiB 串行、+1.4 s"；正确形态是"chunk 头喂 0/1、L 喂 L+1、组边界一次 wait"的**调度重构**，不是 1 天小改 |
| P3.2 group 边界 wait | ✅ 对 | 次要（层内 2–3 次 vs 1 次），排在 P3.1 之后 |
| P4 设备侧寻址 | ⚠️ 收益小 | 公式已在 `expert_cache.cpp:1175-1179` 就绪，但每层只省 ~0.1 ms（4.8 ms/4K）；放最后 |
| P5 内核 | ❌ 严重低估 | 1.29 → ≤1.157 需 −133 ms，是 3500 的**硬约束**；handoff 只有一句"按 Strata 移植"。必须按台账 245 的清单逐核立项（down+reduce 87、attention 153、linear 184） |
| 缺失项 | — | **序言 1.2–2.8 s**（CLI 首请求 TTFT）；**短提示门禁**（RING 曾在 57 token 输出全 0，台账 279/`312059c0d`） |

---

## 5. 逐项执行计划

> 排序原则：先测量再改；feed 与 kernel 两条线并行；每一项都有独立验收门禁。

### P0 测量基线（1 天，先做）

| 项 | 动作 | 落点 | 验收 |
|---|---|---|---|
| P0.1 pin 阶梯 | `NINFER_HOST_PIN_GIB=21/22/24/26` × RING2，各一次 4K | 运行方式 | 得到"每 +1 GiB 多覆盖几层/几 % 字节"的斜率；确定静态路线是否成立 |
| P0.2 内核基线 | nsys 同会话 4K，出内核总时长 + 逐核表（gate_up/down/down_reduce/attention/linear/other） | `ncu`/`nsys` | 内核 ≤1.29 s 确认；逐核与 Strata 1,065 ms 对照 |
| P0.3 逐层墙 | 每层 feed/stage/dma/attention/GEMM/gap 打点 | `[ring2] feed` + `[ffn]` | 确认 `dma_wait ≈ 0`（stage-bound）；gap 的逐层构成 |
| P0.4 序言 | 首个 kernel 时刻、H2D 次数/字节 | nsys | 1.2–2.8 s 的构成确认；决定是否本期处理 |

### P1 按层注册（2 天）

**P1.1** `HostExpertResidency::register_layers()`：

- 在 `fill_locked`/`fill_parallel` 的每个 bank 完成后（或 `model_instance.cpp` 的 `b` 循环里），用 `slot_of` + `slot_offset_`/`slot_stride_` 收集该 bank 已填槽的 `[off, off+stride)`，按偏移排序合并相邻 run；
- 每层预期 **2 个 run**（gate+up 同类、down 另一类；qwen4exp 的 stride 逐层不同，`ring_pitch` 已按 (layer,bank) 处理）；
- `cudaHostRegister(Portable)` 逐 run 注册，失败即停；打印 `registered=N GiB / rows=M of R / layers=K`；
- **与填充流水线并行**（每个 bank 填完立即注册该 bank 的 run），不要等全部填完。

**P1.2** 分配器解耦：`allocate_pinned_prefix_host_arena` 的 `pin_bytes` 改为"上限"，不再预注册；`pinned_bytes` 由 P1.1 回填；`slot_is_pinned()` 仍按 `slot_offset_` 判断。

**P1.3** 尾段：先试 `SetProcessWorkingSetSize(GetCurrentProcess(), ...)` 抬配额再 `VirtualLock`；不行则 `PrefetchVirtualMemory` 预热；仍不行接受 20.4 GB/s。

**验收**：字节覆盖率 ≥84%（需要约 27 GiB 可注册，当前 21.5 GiB）；pinned 段 feed ≥23.9 GB/s；4K feed ≤1.20 s；24-id 逐位。

### P2 stage 提速（2 天）

**P2.1** 线程：`NINFER_RING_STAGE_THREADS` 缺省 4→8，clamp 8。

**P2.2** 合并 job：同 bank 连续 k（2–4）个专家一个 job（连续偏移 memcpy，DMA 仍一次）。

**P2.3** 批量领取：`claim` 一次 4–8 个（仿 Strata `prefill.cpp:1253-1263`）。

**验收**：单层 feed ≤27.5 ms（23.9 GB/s）；4K feed ≤1.20 s；`stage_memcpy_ms` 下降。

### P3 重叠（2–3 天）

**P3.1** 调度重构（按台账 292 的定稿）：chunk 头喂 0/1；层 L 的 attention/GEMM 期间喂 L+1；copies 等 L−2 的 compute event（`ring_compute_event` 已有）；层边界 `cudaStreamWaitEvent` 一次。

**P3.2** 组边界 wait：每 16–32 专家一次。

**验收**：4K 墙 ≤1.4 s（≈2.9k）；单层墙 ≈ max(feed, kernel)。

### P4 内核（5–8 天，与 P1–P3 并行）

| 项 | 目标 | 依据 |
|---|---|---|
| P4.1 逐核 ncu 对照 Strata | 出对照表 | `gate_up/down/reduce/attention/linear` |
| P4.2 down+reduce | −87 ms 的机会 | 台账 236 说不能折叠，需先验证数值可行性；不可行则改"输出留寄存器/共享一次 reduce" |
| P4.3 attention | −40 ms | 台账 161：QSA 已是 Strata 形，15–16 ms 是稀疏访存 |
| P4.4 linear | −30 ms | 台账 288 已上 cuBLAS |

**验收**：内核 ≤1.157 s（3500 的必要条件）；24-id 逐位。

### P5 设备侧寻址（1 天，最后）

环行偏移 device 侧算：`ring_offset(layer,bank,expert) = (layer&1)*layer_bytes + prefix(layer,bank) + (expert-first)*pitch(layer,bank)`（`expert_cache.cpp:1175-1179`）；view 增 `first/pitch/prefix`，kernel 不再读 4 KiB 表。

**验收**：无 table copy；24-id 逐位；4K −5 ms。

---

## 6. 门禁（每项都要跑）

| 项 | 命令 | 通过标准 |
|---|---|---|
| 24-id 逐位 | `run2.ps1 -Tag g -ArgsFile gate24.args` | `760 1156 … 895` |
| 环完整性 | `NINFER_RING2=1 NINFER_HOST_PIN_GIB=21 NINFER_RING_STAGE_THREADS=4` | `artifact=0`、`[ring2] bank … addressed == rows` |
| PPL / dump | 台账门禁 | `7.441868` / `e7ceb89dff4eb40b` |
| 4K 交错 A/B | 默认档 vs RING2 档，各 3 次取中位 | 记录 prefill 与单层分布 |

---

## 7. 风险与决策点

1. **pin 天花板已量到**：27 GiB 整段注册成功，覆盖 84.7%（§9）；"21 GiB 天花板"是默认 pin=0 造成的假象。静态补集路线成立的条件已满足一半，剩下一半是尾段速率（§9 结论 3）。
2. **内核 −133 ms 是硬约束**：P4 若拿不到，3500 不可达（上限 3.0–3.1k）。
3. **短提示缺陷未清**：RING 曾在 57 token 输出全 0（台账 279）；任何"默认开环"的改动必须先过 24-id 门禁。
4. **序言/首请求 TTFT**：1.2–2.8 s 是每进程一次，服务化可摊；CLI 口径必须单独报。
5. **三级流水边界泄漏**（§10.2）：上传腿 4.5 GB 走 artifact，是三臂共同的大头；P0.5 必须先修，否则 feed 优化会被它吃掉。

---

## 9. P0.1 实测：pin 阶梯（2026-12-04，RTX 4090 / qwen4exp-iq3_xxs-v6 / 4052 token / chunk 4096）

环境：`run2.ps1` 五件套（BUDGET_EXPERT_MB=15000、MOE_ROW_BLOCK=64、EXPERT_LAYER_WINDOW=1、UPLOAD_TURNS=8、UPLOAD_STAGE=1）+ `NINFER_RING2=1 NINFER_RING_STAGE_THREADS=4 NINFER_EXPERT_HOST_ARENA_MB=32400 NINFER_HOST_PIN_GIB={24,26,27}`，同一二进制、同一 args。

| pin | 覆盖槽位 | 覆盖率 | prefill feed 合计 | feed 速率 | text prefill | prefill speed |
|---|---|---|---|---|---|---|
| 24 GiB | 37,303 / 49,606 | 75.2% | 4,231 ms | 6.6 GiB/s | 15.3 s | 265.3 tok/s |
| 26 GiB | 40,366 / 49,606 | 81.4% | 2,576 ms | 10.9 GiB/s | 9.0 s | 452.3 tok/s |
| 27 GiB | 42,005 / 49,606 | 84.7% | 2,402 ms | 11.4 GiB/s | 8.2 s | 491.7 tok/s |

**结论**：

1. **27 GiB 整段注册成功**（`whole=1 slices=0`）→ 84.7% 覆盖正好落在倒推的 84% 门槛上；"21 GiB 天花板"是 `NINFER_HOST_PIN_GIB` 缺省为 0 造成的假象。
2. **覆盖率有悬崖**：75%→81% 让 feed 从 4.2 s 降到 2.6 s（冷层 L15–29 只有 1.2–2.2 GB/s），81%→85% 只再降 0.2 s。说明"冷页惩罚"集中在少数几个层，先把覆盖率抬过 80% 比继续逐层抠更划算。
3. **27 GiB 时 feed 仍 2.4 s（≈11.4 GiB/s）**，离 23.9 GB/s 的 pinned 速率差一倍：尾段 15% 的 pageable 行只有 5–7 GB/s（L20–26 最慢）。**这是 P2（线程/合并 job/批量领取）的直接靶子**。
4. **墙钟 8.2 s 的分解**：feed 2.4 s + kernel 1.29 s + **artifact 上传腿 ≈4.5 s**（§10）。上传腿现在是最大单项，比 feed 还大。

---

## 10. 三级流水（SSD→RAM→VRAM）与 P0.5

### 10.1 设计落点（不得破坏）

| 腿 | 实现 | 位置 |
|---|---|---|
| SSD→RAM | `fill_threads_`（1–8，缺省 4）+ `fill_parallel`（多线程把 spans memcpy 进槽）+ `fill_worker_` 生产者线程 | `host_expert_residency.h:201-214`、`:1183-1439` |
| SSD 读源 | `ExpertBlobReader::spans()`（mmap memcpy）或 `read_entry_cached`（缓冲读）；`src_ssd`/`ondemand` 计数 | `expert_cache.cpp:5345-5361` |
| RAM→VRAM | `ExpertCache::upload_one`（池）/ `ring_feed_layer`（RING2 两层环）；作业按 (bank, expert) 排序 | `expert_stream.cpp:4889`、`expert_cache.cpp:1199-1376` |

**约束**：任何改动都不得引入 artifact(SSD)→VRAM 直连；RING2 / upload 的源只能是 host tier 的 arena，或经 stager/slab 读入（读入后仍在 RAM）。全驻留时应满足 `turn_ssd_bytes == 0`。

### 10.2 P0.1 暴露的边界泄漏（P0.5）

三臂日志一致出现（与 pin 大小无关）：

```
[upload-src] cum ram=10,186MB ssd=4,530MB ondemand=8,632 staged=17,743
```

即上传腿 **4.5 GB、17,743 次上传里 8,632 次走 artifact**（≈49%）。按 1 GB/s 量级，这正是 8.2 s 墙里那 ~4.5 s 的来源。

**机制假设（待证实）**：tier 的补集边界取自**填充时**的 `descs[b].resident`（103–206/bank），而 `NINFER_EXPERT_LAYER_WINDOW=1` 在运行期把座位扩到 466/bank；扩座会驱逐/重排低于初始边界的专家，而 tier 只持有 `[resident, 512)`，这些键就只能回 artifact 读。

### 10.3 P0.5 动作

1. 打开 `NINFER_UPLOAD_SRC=1`（逐键 trace 若可用），跑一次 27 GiB 臂，取首批 artifact 键的 `bank/expert` 与 `ring_first_at(layer,bank)` 比对：若 `expert < ring_first`，假设成立。
2. 若成立，两个候选修法（都不破坏三级流水）：
   - **(a) 池的驱逐不越过 `ring_first`**：静态驻留前缀不可驱逐 —— 最小改动，tier 边界不变；
   - (b) tier 补集边界取运行期最小座位（103）：tier 需从 49,606 扩到 ~58,896 行，32.4 GiB grant 装不下，不选。
3. 验收：`turn_ssd_bytes == 0`（`[upload-src]` 不再出现 ssd>0），4K 墙 −4 s 量级。

### 10.4 与后续阶段的关系

P0.5 修完之前，P1/P2 的收益会被 artifact 腿吃掉（4.5 GB ≈ 4 s）。所以顺序调整为：**P0.5（三级流水边界）→ P2（stage 提速，抬尾段）→ P1（按层注册，抬覆盖率）→ P3（重叠）→ P4（内核）**。

### 10.5 P0.5 实测：artifact 腿的根因（2026-12-04）

**逐键 trace（27 GiB + `NINFER_UPLOAD_SRC_DETAIL=1` + `NINFER_RING2_DUMP=1`）**：

- `[arena-miss]` 共 **8,632 条，全部 `why=no slot`**，且专家号都小于该 bank 的 `ring_first`（如 bank=0 的 0/2/4/7…；`live=306` = 512−206）。
- 结论：上传腿请求的键落在 `[0, ring_first)`，而 host tier 只持有 `[ring_first, 512)` → 无 RAM 副本 → 回 artifact（`turn_ssd_bytes`）。

**机制（源码）**：`ExpertCache::Impl::set_resident()`（`expert_cache.cpp:2160-2264`）的座位集合是 `keep[]` = **本层路由的请求集**；不在请求里的专家一律释放回 free list（`:2242-2244`），**包括低于 `ring_first` 的**。而 tier 的补集是按**索引区间** `[resident_capacity, count)` 预填的（`model_instance.cpp:1281-1308`）。两者定义不同：池的驻留是**内容定义**（路由驱动），tier 的补集是**索引定义**。

**A/B（同 27 GiB、同 args）**：

| 臂 | 上传 ssd 累计 | prefill |
|---|---|---|
| `NINFER_EXPERT_LAYER_WINDOW=1`（生产） | 4,530 MB | 8.2 s / 491.7 tok/s |
| window 关 | 3,031 MB（到第 35 层仍在涨） | 未跑完（~5 s/层，慢约一个数量级） |

→ 关窗只是减少、不能消除 artifact 腿，且吞吐崩掉。窗口不能关。

**结论**：这是设计层面的不匹配，不是参数问题。两条可走的修法：

- **R1（推荐，保三级流水）**：RING2 模式下把池变成"索引驻留"——启动时把每 bank 的 `[0, ring_first)` **预载进池并永不驱逐**（这正是三级流水的"VRAM 常驻前缀"），`[ring_first,512)` 全部交给环；`set_resident` 对 `< ring_first` 的键不做释放/申请，`required_` 也不再包含环覆盖的键。
  - 代价：启动多一次 15.2 GB 预载（~0.66 s @23 GB/s）；窗口在 RING2 模式失去意义（环已经承担）。
  - 验收：`turn_ssd_bytes==0`、4K 墙 −4 s 量级、24-id 逐位。
- **R2（不改架构）**：把 host tier 改成**内容寻址**（按 (bank,expert) 的 cache + 驱逐），而不是固定索引前缀。改动大，且 tier 只有 32.4 GiB grant，装不下全量，需要驱逐策略——不建议本轮做。

**下一步**：实现 R1（`set_resident` 的静态前缀保护 + `model_instance` 的预载 + `expert_stream` 的 `required_` 过滤），先过 24-id 门禁，再复测 4K。

---


---

## 11. 逐项状态（滚动更新）

> 本节是计划的单一进度口径：每一项给出状态、实测/结论与证据位置。

| 项 | 状态 | 实测 / 结论 |
|---|---|---|
| 对标 S1–S13 | ✅ 已核实 | 12 项与 Strata 源码逐条一致；3 处补正（staged/streamed 两档、pin 与加载流水线并行、4K 热态墙 1.056–1.110 s） |
| 差异 D1–D13 | ✅ 已核实 | 10 项成立；D5（每 job 字节 = artifact stride）、D7（issued 水位已有）、D10（ring_ready_armed 不在树）三处修正 |
| P0.1 pin 阶梯 | ✅ 完成 | 24/26/27 GiB：75.2%→81.4%→84.7%；27 GiB 整段注册；8.2 s / 491.7 tok/s |
| P0.2 内核基线 | ✅ 已量到（K1） | 当前 P3t′ 代码 + 5 项 env 的 4K：内核 **886.3 / 898.5 ms**（两次同配置，6,146 次发射），已 **<1.0 s**；台账 281 的 1,290 ms 是"30 键/18.7 MB 每层"另一臂的读数。逐核表与 Strata 同机对照见 K1 |
| P0.3 逐层墙 | ✅ 部分 | 27 GiB 臂：feed 2.4 s + kernel 1.29 s + artifact ≈4.5 s = 8.2 s |
| P0.4 序言 | ✅ 已量到（K1） | P3t′ 代码的 `prefill` 窗口 = **序言 1,491.5 ms**（首个 prefill kernel 之前，**零 kernel 零 H2D**，纯主机） + chunk1 2,765 ms + 尾块（1 token 传递）433 ms；短提示对照（5 token、其余配置相同）序言 **1,499 ms**、chunk1 1,805 ms ⇒ 序言与提示长度无关（每进程一次，可摊），4,052 token 相对 5 token 只多 **≈0.96 s**。注：1,491.5 ms 是 nsys 下的量（模块加载被 profiler 放大），纯跑对照见 K2：它实际只值 ≈≈2.9 s（见 K3），不是可动的 1.49 s。台账 246 的 2,829 ms 是"从进程启动到首个 kernel"，含 `engine.load` 4,262 ms 的权重/表加载（已单独成 NVTX），两者不是同一段 |
| P0.5 三级流水边界 | ✅ 定位 | 8,632 次 
o slot，键全部 < ring_first；window 关只减不除且慢一个量级 |
| R1 池索引驻留 | ⏳ 待做 | 范围比 handoff 大：decode 的池/环分工也要改；先做 P2 拿可测收益 |
| P2.1 stage 线程 4→8 | ✅ 已落地并验收 | 门禁默认/开环两路逐位通过；4K t4=10.0 s/404、t8=8.2 s/493——与改前 8.2 s/491.7 同量级，**无明确收益**：墙不在 stage（feed 2.2 s 不变），在 artifact 腿与逐层 publish/等待 |
| P2.2 合并 job（k=2–4） | ⏳ | — |
| P2.3 批量领取（4–8） | ⏳ | — |
| P1 按层注册（覆盖→84%+） | ⏳ | — |
| P3 L+1 重叠（调度重构） | ⏳ | — |
| P4 内核 −133 ms | ⏳ | — |
| P5 设备侧寻址 | ⏳ | — |
| P2.4 补集阈值 | ✅ 已落地并验收 | 新增 `kRingComplementMinTokens=1536`（替代 8）；57-token 门禁：ids 逐位，环上 prefill 3.8 s（改前 ~7.2 s），4K 不变（4052>1536） |
| P3a L+1 提前喂（Strata 形状） | ✅ 已实现，❌ 无收益 | 泵线程 + `layer_done_ev` + 每层一次位图；门禁逐位；4K 环路径 9.7 s（串行时 8.4 s）——**stager 的 memcpy 仍是瓶颈**（约 2.9 GB/s/线程，11–17 GB/s 合计），提前喂只是把排队挪走。下一步：给 stager 做微基准（线程数/块大小），把 25–27 GB/s 的链路真正用满 |
| P3b 拷贝带宽定位（4K 假设验证） | ✅ 已定位 | 自建微基准 + 引擎 `NINFER_RING2_PROBE=1`：**主机 memcpy 4 KiB 块不慢**（1 线程 20 GB/s、8 线程 48 GB/s）；**H2D DMA 4 KiB 块是悬崖**（0.98 GB/s；64 KiB 10.8；256 KiB+ 22–23.5）。引擎实测：pageable→VRAM 18.5、memcpy→slab 21.5、slab→VRAM 24.1、串行 staged 11.4、流水 8×3 slab **18.2 GB/s**（=35.1 ms/层、48 层 1.69 s）。结论：本机这条路的上限就是 18–24 GB/s，4 KiB 只对 DMA 致命，而数据面 DMA 是 0.6 MB 块，不在悬崖上；`kRing` 16→64 后 feed 由 13.8 升到 **17.8 GB/s**（门禁逐位），但 4K 环路径仍是 9.8 s——拷贝已不是环路径的关键路径 |
| P3c 上传深度/批量 | ✅ 已测 | 生产路径 4K：`NINFER_UPLOAD_TURNS=2,BATCH=16` 5.8 s/700；`TURNS=8,BATCH=16` **4.7 s/861**；`TURNS=8,BATCH=128` 5.0 s/816。结论：**深度（turns）有用，批量加大无用**；front 仍 35.3 ms/254 MB = 7.2 GB/s，离 probe 的 18 GB/s 流水差 2.5× |
| P3d 4K 时间分解（4.7 s 臂） | ✅ 已测 | 每层 ≈117 ms：`layout 39.6` + `upload front 35.3` + `wait 16.6` + 计算 ≈35。三块都要压：layout 1.6 s、上传 1.4 s、计算 1.4 s。要 1.157 s 必须**宿主侧 layout/upload 与上一层的 GPU 计算真正并行**（当前只部分重叠），并把 layout 从 39.6→≤10 ms |
| P0.6a 按需驱逐 | ✅ 已落地 | 生产路径 4K：5.7 s → **4.7 s（862 tok/s）**；front 45.5→35.5 ms、wait 19.0→16.4 ms；门禁逐位；`src_ssd≈0`。但 uploaded 仍 408 键/254 MB/层——每层的 3 个 bank 与其它层不共享（层间不重叠），故这是**结构性流量**：48 层 ×254 MB ≈12.2 GB/4K，要 1.157 s 需 10.5 GB/s 的持续重叠 |
| P3e 泵线程去主机同步 | ✅ 已落地 | `RingStager::run/run_async` 在队列 DMA 前不再 `cudaEventSynchronize`（worker 写缓冲前已同步，泵侧那次是重复）。依据 `bench_pipe`：同 kRing=16 时 16.9→20.5 GB/s，kRing=64 21.1。门禁逐位；环 4K 无独立可见收益（拷贝已非关键路径） |
| P3f 每层喂两遍（共用 fed 位图） | ✅ 已修，收益明确 | 模型拥有多个 `ExpertStream`，`ring_fed_` 原是每实例一份 → **每层被喂两遍（2×26.9 GiB）**，日志每层两条 feed（第一条 ms≈0.1 排队、第二条 19 GB/s 真拷）。位图移到 `ExpertCache`（`ring_layer_fed`/`mark_ring_layer_fed`，layer 0 清零）。结果：48 层 48 次 feed（改前 95 次），环 4K **9.7→7.5 s（541.6 tok/s）**；门禁 ids 逐位 |
| P3g 环 publish 33 ms/层 | ✅ 已定位 | 环路径 `layout` 43–70 ms/层里 `publish 33.8–35.0 ms`，而生产路径同项 0.13–0.32 ms。定位到 `ring_wait_ready` 的 `wait_async()`：它 join 泵线程，而泵要等 16 个 copy worker 把 774 MB/层（368 专家×3 bank）从 artifact 搬进 pinned 缓冲——33 ms = 774 MB ÷ 23 GB/s，**已经贴着主机拷贝天花板**。所以问题不是“表发布慢”，而是这一层的数据搬运**完全串在层线程上**，GPU 在此期间空转 |
| P3h 拷贝线程 8→16 | ✅ 已测（中性） | `NINFER_COPY_THREADS`（`CopyPool` 新增旋钮，默认仍 8）：环 4K t8 7.4 s/544、t16 7.4 s/548——artifact 读取是上限，不是线程数。顺带确认生产路径的对照数字：同样 4K，`layout` 25–52 ms 里 47 ms 是 upload front，`publish` 0.13 ms；环路径 254 MB→774 MB 但用 23 GB/s 搬（生产 front 只有 7.2 GB/s）——**把生产路径的 upload 改成环 feed 那种多 job 深流水，是当前最直接的收益点** |
| P3j 直接 DMA（tier 别名直发） | ⚠️ 已实现但**在本机不成立** | 实现：`ExpertArenaSource::arena_image_device()`（`expert_file.h`）、`HostExpertResidency` 覆盖（`host_expert_residency.h:1707`，与 `arena_image()` 同一租约）、`RingStager::Job::dma_src` + `feed_layer` 内 `cudaMemcpyAsync(D2D)` 直发、`NINFER_RING_DIRECT` 开关（默认关）。门禁 ids 逐位。实测：pageable tier 不发布 device alias（`device_alias=none-by-design`），`direct=0`；整块 pin（48/48 层、`whole=1`）也不发布别名（`[host] pinned prefix … the alias is not published`），仍 `direct=0`；4K 环 7.4 s/548 不变。**替代证据**：`model_instance.cpp:1627-1632` 记过别名可用的整块 pin 反而只有 397.6 tok/s（别名不发布 968.6、pageable 877.6），所以直发腿即便命中也不会更快 |
| P3k 锁 host tier（pin） | ⚠️ 已测：热态小赢、冷态大亏 | `NINFER_EXPERT_HOST_MODE=pinned NINFER_HOST_PIN_GIB=22`（46.8/48 层、别名不发布）：4K **4.2–4.3 s / 935–959 tok/s**（热页缓存）；整块 pin 23 GiB（`whole=1`）：4.3 s/932.5；同机 pageable 基线复测 **4.5 s/903.3**。冷态（上一次整块 pin 把 artifact 页缓存挤掉后）同一命令 **5.9 s/685**。结论：锁 22–23 GiB 换来的 ~4% 是页缓存热态红利，冷态净亏 1.4 s——不作为提交改动，页缓存必须留给 fill |
| P3l 4K 逐层账（当前代码） | ✅ 已量到 | 带 `NINFER_SPLIT_TIMING` 的生产路径：有上传的层 `layout=40.1ms（set 1.5 / fill 2.6 / publish 0.3）`，`upload prepare 0.04 / wait 16.5 / front 35.7 ms，keys=408 bytes=254.4MB src_ram=11.8GB src_ssd=0`；无上传的层 `layout 10.5 / wait 4.9`。**每层 ≈ 92–98 ms 里 52 ms 是 upload front+wait（GPU 空转）**，其余是 ffn layout(~40) 与 attention。`NINFER_OP_SPLIT` 另测 `upload_one` 仅 **6.1 µs/op、全程 159 ms（3%）**→ 不是 CPU 解析瓶颈。环路径改成只喂 routed（新 A/B 旋钮 `NINFER_RING_COMPLEMENT=0`）：4.9 s/822.3，仍慢于生产 4.7 s；且该臂 `miss=0 / pool-held=318–373`，说明池已全驻留，环在 4K 没有可搬的东西 |
| P3m 跨层计划上传（预填） | ⚠️ 已测：4K 中性，保留为 A/B | 新增 `NINFER_PREFILL_PLAN=1`：在 L 的 FFN 结束时用 L 的残差跑 **L+1 的 router**（同一 kernel，见 `predict_next_layer`），把 ids 读回后交 `ExpertStream::plan_next_layer()`（`expert_stream.cpp`），它直接 `cache_->prepare()` 排队——于是 L+1 的 tier 读与 H2D 跑在 L+1 的 attention+router 下面，而不是挡在它的 GEMM 前。门禁 ids 逐位（`760 1156 … 328 895`）。4K：plan **4.7 s/865** vs 基线 4.6–4.8 s/843–880（噪声内）；逐层 `front 21.4 / wait 10.6` vs 基线 `22.6 / 10.8`。原因：这条预测是 `top_k×tokens` 的**并集**（distinct≈323/bank），而该层实际 distinct 路由只有≈136 → 计划排队 ~600 MB 去覆盖 254 MB 需求（2.4×），多出的字节把重叠省下的时间吃掉了。**P3m′ 压缩计划集**（按 top_k 票数排序、跳过已驻留 offset()、上限 450 键，NINFER_PLAN_MAX_KEYS）：A/B 3×3 交替 = base 4.6/4.4/4.7 s（861–918 tok/s）vs plan 4.6/4.4/4.4 s（878–917）→ 噪声内、略有优势；同日另测 NINFER_MOE_ROW_BLOCK=32/64/128（4.5/4.5/4.4）、NINFER_UPLOAD_HOST_WAIT=1（4.7）、NINFER_HOST_FILL_FRONT=1（4.5）均无杠杆 |

| P3n 从计划钩子主动推进上传流水 | ✅ 已验证并回退 | `ExpertCache::pump_uploads()`（非阻塞版 `progress`：只在下一 turn 的 block 已就绪时提交，不等待）挂到 `plan_next_layer` 之后，让 L+1 的 DMA 跑在 L 的 GEMM 下。4K：**5.0 s → 2.8 s（1.44k tok/s）**，但生成 token 由 `The` 变 `!` —— pump 出的 turn 在 L 层就固定了 pool 槽位，L+1 的 `set_resident_experts` + rebase 会重排槽位，DMA 可能落进别的专家已占用的槽。**速度是真的、结果是错的**，已回退调用（`cf1e145ea`，保留 `pump_uploads` 与消费流上的 `cudaStreamWaitEvent` 重排）。结论：早发必须发生在“下一层槽位布局冻结”之后；这一条同时解释了 Strata 1.1 s 的前提——它的 arena 是**跨层常驻、地址稳定**的，我们的池每层 rebase，地址不稳定。 |

| P3o 预置 L+1 窗口（`preset_window`）后 pump | ✅ 已试：窗口假设被排除 | 在 `plan_next_layer` 里先为 L+1 的 3 个 bank 预置窗口（`place_window`，`set_resident` 之后会早退不再重排），再 pump：4K `window=1/2/3` 与预置 4096 座**全部仍是 `!`**（1.1–1.43k tok/s）；单独 preset 不回退（856 tok/s、`The`）。结论：错误与窗口/槽位重排**无关**；剩余唯一解释是 pump 在 L 层按 `slot_of` 快照发布 `ready`，而 L+1 的 `set_resident` 可能给同一专家重新发座，偏移表与 DMA 目标错位。下一步验证：pump turn 带代标记，发布时按 `slot_of` 重算/强制重传。代码在 `32dfa04e7`，`NINFER_PLAN_PUMP` 默认关 |
| P3p 计划钩子改走 `prefetch()`（不写 `required`） | ✅ 已试：不是原因 | `ExpertCache::prefetch`（`expert_cache.cpp`）借用 picker 的 `required` 视图后原样交还；`plan_next_layer`（`expert_stream.cpp:2673`）改调它。4K：base `The`/782 tok/s，plan+pump 仍 `!`/1.45k ⇒ `required` 被劫持不是错因。**累计排除**：预置窗口、发布/等待顺序、settle 守卫、提前字节量（`PLAN_MAX_KEYS=1` 仍错）、preparer 交互、`required` 劫持。**剩余解释**：提前 pick 用当时的 `slot_of` 为 L+1 定址，而 L+1 的 `set_resident` 会重排槽位（pump 臂 `ondemand=625/src_ssd=315MB` vs 基线 239/126MB）⇒ 2.8 s 是少算专家，非真重叠。下一实验：pick 时目的槽 vs `set_resident` 后 `slot_of` 对比。提交 `722f4ae65`。 |

| P3q 冻结定址的第一步：按预测集先发布座位 + 发布时校验 DMA 目标槽 | ✅ 已修一条真不变量；❌ 4K 仍慢于基线 | `ExpertCache::submit_upload_turn` 原先把 `staged_turn->publish` 里每个键一律标 `ready=true`，而 DMA 目标在 pick 时由 `entry.offset = slot_address(slot)` 冻结；若层间 `set_resident`/`place_window` 在 pick 与 submit 之间挪了槽，发布就把“新地址”标成已就绪而字节落在旧地址（静默错权重，P3n/P3p 的错 token 成因）。修法：`StageTurn::publish_slots` 记录 pick 时槽位，发布前比对 `slot_of[key.bank][key.expert]`，不一致则拒绝发布（`ready=false`、重计数 `stat_stale_publishes`），由需求前沿按当前地址重传。门禁 ids 逐位通过（`760 1156 … 328 895`）；生产 4K `The` / **932.2 tok/s**（对照 929.4，无回归；生产路径 stale=0）。把“计划=定址”合到 `plan_next_layer`（`NINFER_PLAN_SEAT`，默认关，仅在 `NINFER_PREFILL_PLAN=1` 时生效）：按 L+1 预测路由先 `begin_step`+`preset_window(容量)`+`set_resident_experts` 冻结座位，再 `prefetch()` 提前搬运。4K：`The` / 772.7→829.5→872.6 tok/s（≈4.9→4.6 s），**慢于基线**（收尾同二进制背靠背 A/B：control `The`/998.1、plan `The`/872.6，4K 约 4.06 s vs 4.64 s；单次方差 ±7%）。逐层探针（`NINFER_PLAN_CHK`）给出两条硬约束：(1) 首层 `place_window` 从预置的 206 座长到需求 214 座时尾段不空，整体重定位（`evict_window` 释放全 bank 座位）⇒ 首层 516 个冻结地址全部失效（moved=327/gone=189），此后各层 moved=0 但 `gone` 仍有 90–220 键；(2) 预测集只覆盖**实际路由集**的 51%（逐层 `route=327/642、504/711、288/489、225/495、405/564、435/648、522/624`，即 L 的残差与 L+1 的 router 输入并非同一张量，`predict_next_layer` 用残差跑 router 只能拿到相关而非相等的一组专家），被逐出的预测键约占上传量的 40%，在 supply 链 7.2 GB/s 已饱和的前提下纯属加字节。按字节算：计划臂每层搬运 ≈ 预测键 516 + 未被预测到的需求键 642−327=315 ≈ 831 键（约 2.1×基线的 408 键 / 254 MB），在 6.4–7.2 GB/s 供给上限下 ≈ 58–65 ms/层，正好解释 4.9 s 与基线的差。结论：**冻结地址可以做到位（校验后不再出错），但“提前搬运”的收益被预测精度与 7.2 GB/s 供给上限同时吃掉**；下一步必须先把供给提到环 feed 的 23 GB/s（P3i），否则任何重叠都只是把同样的字节换个顺序搬。代码在提交 `本条提交`，`NINFER_PLAN_SEAT`/`NINFER_PLAN_CHK` 默认关 |

| P3r `front` 窗口归因（Strata 形状核对） | ✅ 已量到；**推翻 P3i 的前提** | 临时插桩 `expert_stream.cpp` 的 `async_fill`（`fill_barrier`/`begin_layer`/命中分支/前段计时，跑完立刻 `git checkout` 回滚，源码与 `29cb4d9cd` 逐字节相同）：`[split] upload per-layer prepare=0.037ms wait=15.706ms rebase=0.000ms front=33.224ms prefront=0.000ms branch=2 barrier=0.004ms begin=0.002ms keys=408 bytes=254,435,328 src_ram=11775.2MB src_ssd=0`（p3r_b，4K 4.8 s/845.1 tok/s；p3r_a 4.6 s/875.2；两臂首 token 均 `The`）。结论：(1) 生产路径实际走的是 P1-C 的**逐 run 分支**（`branch=2`——prefill 的 `split_host_targets_` 非空；单次 drain 的 `branch=1` 在当前配置下不可达）；(2) `fill_barrier` 只有 **4 µs**、`begin_layer` **3 µs**，P3d/P3l 里"19 ms 缺口在 hand-off"的怀疑不成立；(3) front 33.2 ms 中 prepare+wait 只占 15.7 ms，剩下 **18.3 ms 是 `host_->fill_barrier_front()`**（等 host 层 artifact→host arena 的填充，见 P3s/P3t），`ring_publish` 0.001 ms、`issue_hook_`（`ffn.cpp:2041-2076`，`launch_routed_swiglu_stream` + seg_mask H2D）**0.000 ms** —— MoE 发射不是串行成本；(4) 上传腿真实速率 = 254.4 MB ÷ 15.7 ms = **16.2 GB/s**，不是 7.2 GB/s（7.2 = 拿含填腿等待的 35.6 ms 去除字节）；(5) 同理 `layout_ms`（`expert_stream.cpp:5535`，`layout_begin`→该点）**包含** front，P3l 的"layout 39.6 + front 35.3 + wait 16.6"是重复计数。 |
| P3s 每层 host 账复核 / 1.5 s 可达性 | ⚠️ 结论：**移植 Strata feed 到不了 1.5 s**；瓶颈是同一份专家字节在 host 上搬两次 + 逐层 host 编排 | 用仓库现成探针（无需插桩，`NINFER_ENSURE_SPLIT=1`）拿到 `ensure_split` 的相位：`[spl] total=41.8 ms/layer | head=0.015 note=0.005 dump=0.002 resid=0.766 set=0.768 fill=2.531 install=0.304 required=0.002 upload=0.002 tail=1.289 | upload-turn=36.087`，其中 `upload-turn` 就是上传前端（与 `[split] upload front=35.0` 同一块），前端内部实测 `ff(fill_barrier_front)=18.3 ms`、`wait=16.6 ms`、`pub=0.001`、`issue=0.000`。⇒ 每层 host ≈ `route_ids 58.2`（含 `ensure 43` ≈ 前端 36 + 相位 6）+ `mixer 2.5` ≈ **61 ms**；墙 98 ms/层 ⇒ GPU 暴露 ≈37 ms/层。两条腿搬的是**同一份 254 MB**：填腿 artifact→arena 254 MB/18.3 ms = **13.9 GB/s**；上传腿（arena→pinned slab 主机 memcpy + H2D）254 MB/16.6 ms = **15.3 GB/s**。`src_ram=11775.2MB src_ssd=0` 说明字节全在 RAM，墙是复制带宽不是文件 IO。`NINFER_HOST_FILL_THREADS=8/16` 实测中性（`ff` 恒 18.3 ms，4K 887/919 vs 894 tok/s，全 `The`）⇒ 填腿已带宽饱和。要 ≤1.5 s（≈31 ms/层）必须**去掉重复搬运**（填腿直接写上传 slab；或把 arena pin 起来直接 DMA——P3k 的 pin 臂热态 4.2–4.3 s）**并且**把 routing/ids 的 15.2 ms 藏进上一次 GPU 计算；Strata 的环/Stager 只解决重叠，不解决同一字节过 host 几次，所以只移植它到不了 1.5 s。待补：纯 kernel 时间（`[df] chunk gpu=2935 ms` 含主机停顿，需 CUPTI/nsys 才能给 GPU 忙时下界）。 |

| P3t 去掉重复搬运的第一刀：填腿直接产出上传 slab | 📐 已定位，未实现 | 事实链：`fill_barrier_front`（`host_expert_residency.h:977`）等的 fill 把 artifact 读进 **ARENA**（pageable，`[host] pinned prefix: pinned=0 MiB / pageable=22160 MiB`），随后 `ExpertCache::pick_upload_turn`（`expert_cache.cpp:5436`）再从 arena `memcpy` 进 **pinned slab** 才 H2D ⇒ 同一 254 MB 过 host 两次。若 fill 的落位目标直接是 slab（`HostExpertResidency::fill_locked/fill_parallel` 的 destination + `ExpertCache` staging 所有权对齐；slab 环只要 254 MB×1 层而不是现在的 480 MiB），上传腿就只剩 H2D（254 MB ÷ 23 GB/s ≈ 11 ms），前端 34.9→≈29 ms/层，4K ≈4.6→**≈4.2 s**；下一步再把 hot arena 的 pinned 前缀 pin 起来（`PinnedArena::register_slices` 已有，`pinned=0 MiB asked` 是默认不启用）直接 DMA，可再去一次复制。风险：fill 与 upload 的地址契约（P3n/P3q 的槽位重排问题会以新形式回来），需要 `publish_slots` 同级的校验。 |
| P3t′ 让 pinned 前缀真正免掉第二遍拷贝：按槽问 DMA 就绪 + 恢复 3/4 前缀默认 | ✅ 4K **4.01–4.35 s / 931.8–1010 tok/s**（7 次均值 970.0 tok/s、4.18 s；同二进制背靠背对照 `NINFER_HOST_PIN_GIB=0` 872.8–904.2，均值 893.7 tok/s / 4.53 s，逐窗 **+9~12%**）；门禁 24 ids 逐位一致（预填 5 项 env 与 stock 默认各跑一遍）；10 次 4K 首 token 全 `The` | 根因不是 fill 落点，而是 `upload_one` 里那个按**块**问的判据：`stage_source = stage_pageable && !arena_source->arena_dma_ready() && …`（`expert_cache.cpp:3247`）。`arena_dma_ready()`（`host_expert_residency.h:1611`）只回答"整块是否 pin"，所以只 pin 了前缀的 arena 对**整个 tier** 答"否"，254 MB 全部再进 slab 第二遍 —— `[host] pinned prefix: pinned=0 MiB` 这个默认值于是从不省字节。按槽问的 API 早就在：`arena_image_dma_ready(bank,expert)`（`:1615`，判 `slot_offset+slot_stride <= pinned_bytes_`）。两处改动：(1) `stage_source` 改问按槽；(2) `model_instance.cpp:972` 的默认 `pin_bytes` 从 0 恢复成 `host_ask - host_ask/4` —— 这正是 V13-AB 注释里写着、V13-AD（`059d36eb1`）在没人读它时改回 0 的那个"grant 的四分之三"；`NINFER_HOST_PIN_GIB` 语义不变，`=0` 可逐位复现旧臂（本次对照就是它）。pin 实测生效：`[host] pinned prefix: pinned=15456–16817 MiB (asked 同值) / pageable=5152–5605 MiB \| whole=1`、`[ctl] host tier pin: … (36.0 of 48 layers)`、`[warm] pinned prefix covers 23494–25335 of 31553–34099 slots`。逐层：`[split] upload per-layer front=35.34→21.1 ms`（`wait` 16.9→4.6–7.1；`fill_barrier_front` 18.3→≈14.9，剩下的正是 artifact→arena 首次读入），累计 `staged` 25836→6280，即 **75% 的槽不再过主机第二遍**。风险/未做：只测热态（P3k 冷态 5.9 s 是 `mode=pinned` 整块 pin，机制不同，未复测；pin 占 15.4–16.8 GiB 主机内存，模型文件 ~12 GB 仍可留在 page cache）；剩余第二遍是 pageable 尾段（5.2–5.6 GiB/层）+ 首次 artifact→arena；P3t 原计划的"fill 直落 slab"因此降级为可不做（收益只剩尾段，代价是 `publish_slots` 同级的地址契约改造）——本臂用两行判据的改动面拿到了同一份收益的 3/4。仅用 env 探过满 pin 的上限（未改 GiB 策略、未提交）：`NINFER_HOST_PIN_GIB=22` → `pinned=21830 MiB / pageable=0 MiB（48.0 of 48 layers）`、`front=17.5 / wait=4.2` → **3.82 s / 1060 tok/s**，即 pageable 尾段还值 ≈0.36 s（但热态 pin 满 grant 会吃掉 21 GiB 主机内存，冷态风险见 P3k，需单独评估）。代码在提交 `本条提交`，`stale_publish`/`pool refused` 全 0。 |
| P3t″ 整块 arena 全锁，上传腿变纯 H2D（P3t 主体落地） | ✅ 已实现并验收：4K 同机交错 A/B 4 对 **+7.3 %**（ctl 1.55/1.59/1.56/1.65k → 1.69/1.64/1.73/1.75k tok/s，≈2.58→2.41 s）；`[split] front` 20.6→17.4 ms（`wait` 6.2→4.05），staged 25 %→**0 %**；门禁 24 ids 逐位、8/8 臂首 token `The` | 机制：`upload_one`（`expert_cache.cpp:3252`）只在 `arena_image_dma_ready(bank,expert)` 为假时才经 pinned slab 二次拷贝；P3t′ 保留的 3/4 前缀（pin 15756 MiB / pageable 5252 MiB）仍有一段 pageable 尾，其 H2D 由驱动在 host 上再 staging 一遍 ⇒ 同一 254 MB 过 host 两遍。改动：`model_instance.cpp` host_tier 的 pinned 分支默认由 `pin_bytes = host_ask - host_ask / 4` 改为 `pin_bytes = host_ask`（`[host] pinned prefix: pinned=20448 MiB / pageable=0`），`NINFER_HOST_PIN_GIB` 仍可命名任意前缀（0 = pageable 对照臂），整块注册被拒时仍回落 `allocate_pageable_host_arena`；fill 吞吐未降（`[host-fill-io]` 12.3–14.7 GB/s），page cache 余 ~29 GiB。**剩余空转**：新 trace 里 prefill GPU 空转 1561→910 ms，其中 `fill_barrier` 的等待 ≈835 ms / 48 层；瓶颈转为 fill 字节数（`[host-fill-io]` 显示每层 fill ≈1.7× 上传字节，同一 layer 两组 bank 各被填一次） |
| P3t″ 臂矩阵：整块 pin 之后还剩哪些可调 | ✅ 全部否证：整块 pin 就是这一刀的终点 | A/B 均同机交错、门禁/`The` 全过：`NINFER_UPLOAD_HOST_WAIT=1`（逐 run 前端）1.75/1.49/1.62 vs 1.72/1.72/1.63k（噪声）；`NINFER_UPLOAD_AHEAD=2`（fill 跑在 DMA 前面，ledger 124 的旋钮）**明显更差**：prefill 3.97s vs 2.43s；`NINFER_UPLOAD_BATCH=128`（408 keys 从 7 轮降到 4 轮）4 对 1.75/1.74/1.75/1.66 vs 1.74/1.74/1.73/1.74k（噪声）；`NINFER_UPLOAD_TURNS=16`、`NINFER_EXPERT_LAYER_WINDOW=2/48`、`NINFER_HOST_FILL_THREADS=8/16`(=8)、`NINFER_HOST_FILL_DEPTH=64` 全中性。⇒ 剩余 ~0.9 s 空转的下一刀只能是 fill **字节数**（`[host-fill-io]` 每层约 1.7× 上传字节，同一 layer 的 bank 被填两次）或让 artifact 页直接成为 DMA 源，靠调参没有空间 |
| P3u ids/路由回读藏到上一层 GPU 下面 | ❌ 否证：不改语义没有可藏的窗口 | 依赖链 attention(L) → router(L) → ids(L) → ensure/fill(L) → H2D(L) → routed_swiglu(L) → attention(L+1) 是真串行；`[ffn] route split` 里那 15–18 ms 全在 **wait**（等 GPU 走到 router 的 event），ids 回读本身仅 0.012–0.018 ms、mask 0.026–0.031 ms；nsys 显示 GPU 空闲发生在 staging 窗口而非这个 wait ⇒ 双缓冲 + event 提前不了 wall。P3t″ 之后该 wait 也已随 pinned arena 消失（`[spl] wait` 只剩 ~4 ms/层） |
| P3v fill 车道 4→8（"每层 1.7× 重复 fill"重新归因） | ✅ 已落地并验收：4K 同机交错 A/B 共 **8 对**（3 对 + 5 对两轮）**prefill 2.375→2.214 s（−6.8%，tps 1.70→1.80k）/ wall 9.07→8.74 s（−3.6%）**；`[split] upload front 18.10→14.26–14.70 ms`（layout 22.26→18.42）；门禁 24 ids 逐位（两次独立运行）、首 token `The` 12/12 | **(a) 改动**：`HostExpertResidency` ctor `fill_threads_` 4→8，`NINFER_HOST_FILL_THREADS` 上限 8→16（`host_expert_residency.h:207-218`）。依据是 fill 腿的真实上限：整块 pin（P3t″）之后 fill 是 page-cache→pinned 的 CPU memcpy，4 车道只跑到 ~15 GB/s。**实测 fill 吞吐 15→17.25 GB/s**（`NINFER_HOST_FILL_TRACE` 逐调用：48 层 285 次 fill 共 23454 MB / 1425 ms），`front` 每层 −3.4 ms（=fill_barrier 的那一段），prefill −0.13 s。16 车道再测无益（3 对 A/B：16 = 8.90 s/2.300 s vs 8 = 8.75 s/2.200 s）⇒ 8 车道已到本机 memcpy 天花板（23454 MB 读 + 同量写 ÷1.425 s ≈ **34.5 GB/s 双向**，DDR5 双通道实测上限量级）。证据：`prof\p3v_final.csv`（4 vs 8）、`prof\p3v_t16v8.csv`（8 vs 16）、`prof\p3v_tr2.log`（trace）。 **(b) 归因修正（重要）**：P3t″ 记的"每层 fill ≈1.7× 上传字节、同一份字节填两遍"不成立。逐调用拆开是 **own 190 MB/层 + issuer-ahead 299 MB/层**，而这三层的上传集只有 **294 MB/层**：own fill 正好补上 ahead 没覆盖的 65%，ahead 的 299 MB 只命中 **~104 MB（覆盖率 ≈35%，4K）**，其余 ~195 MB 是预测错的专家、随后被自己的 own fill 覆盖 —— 是**读放大**，不是同一份字节写进同一批槽两次。且去掉 ahead 更差（A/B：ahead=0 front 21.1/20.9 ms、prefill 2.4–2.6 s；ahead=prev front 18.1 ms、prefill 2.3–2.4 s），所以 P3v 的收益只能来自"把 own fill 那 190 MB 搬得更快"，不能靠删字节。**(c) 路线 B（artifact 页直接作 DMA 源）判死**：artifact reader 是 `MapViewOfFile` 的 pageable 映射（`src/artifact/file_io.cpp:172`），`ExpertArenaSource::arena_image_dma_ready`（`expert_file.h:149`）的语义就是"pageable 源必须先过 pinned slab"。要让 artifact 页直接喂 H2D 必须把它们锁成 pinned：工作集 ≈20.4 GiB（= 当前 pinned arena 全量），artifact 全量 29.8 GiB，本机 63.7 GiB —— 锁 artifact 页与"arena 全 pin"**互斥**，二者只能留一份，等于把 P3t″ 的收益退回去；而且 `cudaHostRegister` 30 GB 的账单要付在 load 期，直接吃掉 P3w′ 的 −1.67 s。⇒ 剩余可动的是 own fill 的 190 MB 本身（要么预测更准，要么换一条不复制的主机侧数据路），不是调参。**(d) 顺带观测（非本臂引入）**：本次 24 次 4K 跑里 3 次在**模型加载期**（`[warm] arena block taken` 之后、`engine ready` 之前，wall≈0.7–1.5 s，exit −1073741819 / 0xC0000005）崩掉，与 fill 无关（load 期没有任何 fill 调用，`fill_threads_` 只在 `fill_parallel` 里读）；但 A 臂（4 车道）8/8 完好、B 臂（8/16 车道）3/16 崩，样本不足以归因，怀疑与整块 pin 大小/设备内存规划在连续背靠背进程间波动有关（崩的那次 `pinned=20231 MiB / routed=30973 slots`，好的一次 `pinned=20448 / 29897`）。做门禁/AB 时按"崩了就重跑、只信完整跑"处理 |
| K1 内核基线（nsys 逐核，当前 P3t′ 代码） | ✅ 已量到：内核 **886.3 / 898.5 ms**，**已 <1.0 s**；真正的问题是 66.6% 的前端空转 | 采集：`nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none` 直接跑 `build-win\apps\ninfer.exe` + `.temp\i139\fox4050.args`（4,052 tok）+ 5 项 env（`NINFER_UPLOAD_TURNS=8`、`NINFER_UPLOAD_STAGE=1`、`NINFER_EXPERT_LAYER_WINDOW=1`、`NINFER_MOE_ROW_BLOCK=64`、`NINFER_BUDGET_EXPERT_MB=15000`），脚本 `H:\dshworkfiles\p3t_nsys.ps1`；两次独立 trace（`cur4k_a`/`cur4k_c`）差 1.4%。**总量**：`prefill` NVTX 跨度 **4,690.5 ms**；内核 6,146 次 / **886.3 ms** / 77 种；HtoD 1,077 次 / 670.3 ms / 14,740 MiB；DtoD 221 次 / 7.7 ms / 2,928 MiB（设备内 2D cudaMemcpy2DAsync 216 次、约 13 MiB/次，量级可忽略；arena→slab 的第二遍是主机 memcpy，不出现在 CUPTI，只在 [split] wait 里）。**内核族（ms / 次数 / 占比）**：linear 220.2 / 952 / 24.8%、gate_up 204.7 / 93 / 23.1%、qsa 163.3 / 2,424 / 18.4%、hc 94.3 / 582 / 10.6%、down 87.2 / 285 / 9.8%、other 43.6 / 922 / 4.9%（conv1d 7.6、norm 6.8、dequant 约 20、scan 3.6 等）、gdn 26.6 / 108 / 3.0%、down_reduce 21.1 / 240 / 2.4%、routing 18.8 / 444 / 2.1%、requant 6.5 / 96 / 0.7%。最大单核：`sparse_gqa_mma_kernel` 153.1 / 12 次（12.76 ms/次）、`ampere_bf16_s1688gemm_bf16_64x128_sliced1x2_ldg8_f2f_tn` 97.4 / 204、`hc::mix::up_mma_mix_kernel<16,16>` 57.7 / 194、`routed_swiglu_gate_up_item_kernel<10,64>` 52.6 / 13（4.0 ms/次）、`down_item<3,64>` 50.6 / 150、`gate_up<7>/<8>` 50.0 / 49.1、`bf16_a16_mma_kernel` 41.4 / 96、`q5_rowsplit_gemm_mma_kernel` 39.1 / 36。**与 Strata 同机对照**（Strata 自带计时行，`H:\TeleAgentWorks\.temp\i125\strata125b.log`，2026-11-30 同机、`--vram-reserve-mib 1212` 不触发 WDDM paging 的那一臂）：4,063 tok，GPU timeline **1,609 ms**，wall 1,610 / host staging 31 ms，prompt 1,762 ms / 2,308 tok/s；分项 wait copy 409（25.4%）、gemm gate/up 250（15.5%）、combine 109、gdn 184+27+103+47、qsa 76+112+11、hc 74+73+45+16、router+shared 39、dequant 3。逐族我们/Strata：专家 313 / 359（**0.87×**）、gdn 34 / 361（0.09×）、hc 127 / 208（0.61×）、qsa 163 / 201（0.81×）、routing 19 / 53（0.36×）⇒ **内核总耗时 886 / 1,609 = 0.55×，我们比 Strata 少 723 ms**。（台账 281 的 1,290 ms 是「30 键/18.7 MB 每层」另一臂；台账 125 的 1,065 ms 是 pageable/无 stage 的旧配置。）**结论（推翻「内核要压到 1.0 s」的前提）**：内核总和已是 886 ms；同一 trace 里「内核 ∪ 拷贝」并集忙时只有 **1,564.8 ms / 4,690.5 ms = 33.4%**，即 **66.6% 的前端没有任何设备工作**；127 个 >1 ms 空档合计 2,249.8 ms（最大 162.35 / 95.15 / 80.02 / 74.47 / 71.08 / 70.11 ms），绝大多数紧跟 `expand_placements_kernel`——MoE 落位后等 host 的 fill/upload（P3t 账里的 front/wait），不是等 GPU。4K 墙 4.2 s = 1.56 s 忙 + 3.1 s 空转（Strata 1.61 s 墙几乎无空转）。**序言拆分**：prefill 窗口最前面 **1,491.5 ms 零 kernel 零拷贝**（纯主机；第二次 trace 1,512 ms），chunk1 2,765 ms，尾块 433 ms；同配置 5-token 对照序言 **1,499 ms**、chunk1 1,805 ms、内核仅 343.5 ms / 拷贝 11,320 MiB ⇒ 序言与提示长度无关（每进程一次，可摊），4,052 token 只比 5 token 多 **≈0.96 s**，chunk 主体由每层 254 MB 的 host 喂料主导。所以下一条收益只在**消空档**：把逐层 host 链（≈61 ms/层，P3s）压到 GPU 链（≈9 ms 内核 + ≈7 ms 拷贝）以下，而非继续砍核；按这份账 4K 墙下界 = 并集忙时 1,564.8 ms，若 H2D 与内核完全并行则 ≈886 ms。 |
| K2 序言定位 + 尾块拆分（建议 1/2 的结论） | 序言不可动；真正的尾块是 425 ms / 92% 空转 | **(a) 序言定位**：用 `CUPTI_ACTIVITY_KIND_RUNTIME` 查 prefill 窗口内、首个 kernel 之前的 CUDA API，1,492 ms 里只有 6 个调用：`cuLibraryLoadData` **1,283.8 ms** + 首次 `cudaLaunchKernel` **207.7 ms** + 2 次微 memcpy，就是模块懒加载（源码里没有任何 driver-API 加载，所以来自 cuBLASLt 首次 `cublasGemmEx`，即 `[lin-cublas] n=2048 k=2560 columns=4050`）。**(b) 可不可动**：`CUDA_MODULE_LOADING=EAGER` 把序言在 nsys 下压到 **0 ms**（prefill 跨度 4,690→3,337 ms），但纯跑对照（同一机器、交替 6 组、每组 def→eag）只有 945–1,290 vs 1,170–1,260 tok/s 的混合结果（平均 1,149 vs 1,204 = +4.8%，但 6 对里 2 升 3 降）、且启动 wall 多 +0.1–1.0 s⇒ nsys 里的 1.28 s 大部分是 profiler 对模块加载的放大，真实可动量只有 ≈≈2.9 s（见 K3）。另试 `NINFER_LINEAR_CUBLAS=0`（完全不走 cuBLASLt）= **901.9 tok/s**（更慢），说明去掉这段加载并不是净收益。**(c) 尾块**：`prefill.chunk` #2 = [4265..4690] **425 ms**，48 个层范围，内核仅 **18 ms**、HtoD 296 次 / **344 MiB / 15 ms** ⇒ **92% 空转**；它是最后 2 token 走 decode 形态的一遍 48 层（每层约 8.5 ms 主机链，与输入长度无关）。把 `--prefill-chunk` 从 4096 提到 8192（一个 chunk 吃完 4052 tok）只得 998.5 tok/s，在误差内 ⇒ 尾块不能靠 chunk 切分消掉。**(d) 方法论**：同一二进制、同一 env 的纯跑 4K 在本机上有 **945–1,290 tok/s 的扰动**（内存压力/页缓存状态，且碰到一次 66.8 s 墙），所以 4K 的任何 A/B 必须交替多组取中位数，单次读数不作结论。结论：建议 1 的正确修法是启动时跑一次空 kernel、把 module 加载挪到 engine load（不做全量 EAGER，当前由 lead 在 engine.cpp 落地），纯跑实测回收 ≈2.9 s（见 K3），对服务化是纯赚；建议 2 的尾块 425 ms 属 decode 链路（需 Q20 环/P3i 方向），不是 prefill tile 能解决的。 |
| K3 序言修复：懒加载 cubin 账单改在 engine load 付 | ✅ 修复生效，prefill 内首核 **+0.17 ms**；门禁与 `The` 不变 | 提交 **`e188135c1`**（`core: pay the lazy sm_89 cubin load during engine load, not in the first prefill`，只加一处空 kernel `ops::detail::device_warmup_launch`，**不带** device sync——带 sync 的中间版本实测 `engine ready` 4.5→15.1 s、会抽干请求流水线，已回退）。nsys（修复后二进制）：prefill span **3,120.9 ms**（修复前 4,690.5），首核 **+0.17 ms**，prologue 内仅 4 个 API/0.02 ms、**无 `cuLibraryLoadData`**；内核 6,146 次/**795.5 ms**，HtoD 14,740.8 MiB/666.0 ms，union busy 1,469.2 ms（47.1%）。纯跑交错 A/B（4052 tok、5 env，同机重建基线，old→new×3）：prefill 中位 **6.2 s → 3.0 s**（650.8 → 1.36k tok/s，2.09×；本轮机器状态下旧臂在 3.8–6.5 s 之间漂，只信交错 delta），`engine ready` 4.4–4.6 s → **7.3–7.4 s** = **+2.9 s 真实 module 账单现在在 load 付**，wall 12.66 → **12.15 s**；门禁 24 id 逐位一致、4K 首 token `The` 6/6。结论：首请求 TTFT 不再付账单（服务化纯赚），CLI 净 wall −0.5 s。 |
| P3w′ 把 cubin 物化搬到 worker 线程，与权重上传真正重叠 | ✅ 已实现并验收：wall **−1.67 s（−16.4%）**、`engine ready` −1.4 s、prefill 不退化 | 提交 **`266f677f3`**（`core: overlap the lazy sm_89 cubin load with the weight upload on a worker thread`，只改 `src/runtime/engine/engine.cpp`）。P3w 的账单只是从首请求挪到 load，wall 没降；本臂改为：`Engine::Impl` ctor 一开始就起 `std::thread`，worker 里 `device.bind_to_current_thread()` + `ops::detail::device_warmup_launch(device.stream)`（仍不带 device sync），主线程同时跑 `runtime::construct_model()`（4.4 s 的权重上传 + host tier pin），在主线程 `finalize_phase.complete()` 之后、ctor 返回前 join（`construct` 抛异常时先 join 再重抛，避免可 join 线程析构 `std::terminate`）。**重叠证据（插桩版 steady_clock 时间戳，`NINFER_WARMUP_TRACE`，已从最终代码移除）**：ctor_start=t0、worker_start=t0+0.2 ms、warmup_end=t0+1,343.1 ms、upload 窗口 [t0+801, t0+1,474] ms ⇒ module 物化**整段落在上传窗口内**、比上传结束早 139 ms 完成；join_end = construct_end + 2.8 µs ⇒ join 从未等待，重叠是真的而不是换了记账人。**同机交错 A/B（6 对、交替 old→new，5 项 env、4052 tok，`prof\ab2_ab.csv`）**：old wall 10.28/10.21/10.14/10.16/10.15/10.09（均值 10.172、中位 10.150），`engine ready` 5.7/5.6/5.6/5.7/5.6/5.6 s，prefill 2.7/2.7/3.0/2.7/2.7/2.9 s（1.37–1.52k tok/s）；new wall 8.69/8.54/8.44/8.50/8.40/8.46（均值 8.505、中位 8.460），`engine ready` **4.3/4.3/4.2/4.3/4.2/4.2 s**，prefill 2.6/2.7/2.8/2.5/2.5/2.6 s（1.45–1.60k tok/s）⇒ Δwall **−1.67 s（−16.4%）**、Δengine ready **−1.4 s**（= 本机 module 账单 ≈1.34 s）、Δprefill −0.16 s，`The` 两臂各 6/6。门禁 24 id **逐位一致**（`760 1156 … 328 895`，最终二进制复跑一遍）。**代价（如实记录）**：物化后的 module 常留主机物理内存 **3.25 GiB**、设备 **≈42 MiB**，而 host tier 是在 free host RAM 上规划、`[budget][split]` 也在 module 装载后取值 ⇒ 本臂 pinned prefix 由 16.4–16.5 GiB 降到 15.3–15.6 GiB（`free` 少 ≈3.2 GiB），设备侧 `free=18922` vs `18964`（pool 因 `NINFER_BUDGET_EXPERT_MB=15000` 封顶不变）。代价没有变成 prefill 回归（反而 −0.16 s，tier 是缓存、按真实可用 RAM 规划更诚实）；未测默认 arm 的 device pool 是否因 42 MiB 微调——量级 0.3%。仅测 4K 热态；冷态/R1 之后的 host tier 形态未复测。 |
| P3w 首请求 1.49 s 纯主机序言：逐项构成 + 根因 + 处理 | ✅ 已定位并挪出计时（每进程账仍在，只是不再计入首请求） | **(a) 构成（毫秒级）**：`CUPTI_ACTIVITY_KIND_RUNTIME` 在 `prefill` 窗口、首个 kernel 之前的 API 只有 2 个可测项——`cuLibraryLoadData` **1,283.8 ms** + 首个 `cudaLaunchKernel` **207.7 ms**（另 2 次 <1 ms 的 memcpy），合计 = 1,491.5 ms，与 5-token 对照的 1,498.5 ms（1,290.7 + 207.7）逐项同值 ⇒ 每进程一次、与提示长度无关。时间线上它发生在 `engine.load`（1,032→5,295 ms）结束**之后**、第一个 `program.submit` 里：`prefill` 5,300.4 起、`cuLibraryLoadData` 5,300.5→6,584.3、首个 launch 6,584.3→6,792.0、`prefill.chunk` 6,792.1 起 ⇒ 账单确实记在首请求的 prefill 里（CLI 自报 `text prefill 4.3s` 含它）。 **(b) 根因**：源码里没有任何 `cuLibrary*` 调用（grep 为空），`build-win\apps\ninfer.map` 把它归到 `cuda:cuda_driverloader_generated_cuda_driverloader_cuda.obj` ⇒ 是 CUDA 12+ 默认 `CUDA_MODULE_LOADING=LAZY` 下的惰性 fatbin 物化：artifact 用 RDC device link 编进 exe 的 `ninfer.1.sm_89.cubin` **1,319 MB**，驱动在第一个需要它的 launch 才调用 `cuLibraryLoadData` 并取 kernel；`set_i32_scalar_kernel` 只是第一个到达的 kernel，不是原因。 **(c) EAGER 对照（部署级可选）**：`CUDA_MODULE_LOADING=EAGER` 的 nsys 里 `cuModuleGetLoadingMode`@557.9、大 `cuLibraryLoadData` 559.3→1,835.1（1,275.8 ms）、`cuLibraryGetKernel`×N，全部在 `engine.load` 开始（2,350.5）**之前** ⇒ 加载模式在 static fatbin 注册期读取，进程内 `_putenv_s` 太晚，只有启动环境变量能把账挪到 main 之前；纯跑 K2 的 6 组 A/B 只 +4.8% tok/s、启动墙 +0.1–1.0 s，所以未采用为默认，留作服务化/运维选项。 **(d) 处理**：在 `Engine::Impl` ctor 末尾（`EngineLoad` NVTX 范围内）先发一个空 kernel `ops::detail::device_warmup_launch(device.stream)`（`device_warmup_kernel<<<1,1,0,stream>>>`），让驱动在 load 期物化 cubin；**不能**跟 device sync（中间版本 `engine ready` 4.5→15.1 s，会抽干请求流水线的异步工作）。提交见 K3 / `e188135c1`。 **(e) 修后证据（最终二进制，`short41` 快速 trace `prof\p3w_fix.sqlite`）**：`prefill` span 2,167.25 ms，首核 **+1.77 ms**（= `set_i32_scalar_kernel`），prologue 窗口内仅 **5 个 CUDA API / 0.105 ms**、**请求内无 `cuLibraryLoadData`**；`cuLibraryLoadData` 3,501.3 ms（nsys 值，纯跑实账 ≈2.9 s）落进 `engine.load` [1,037.5..9,149.8]，空 kernel 自身 launch 214.9 ms 也在 load 内。4K 交错 A/B：prefill 中位 6.2→3.0 s / 650.8→1.36k tok/s；`engine ready` 4.4→7.4 s（+2.9 s 真账）；wall 12.66→12.15 s；gate 24 id 逐位 PASS、`The` 6/6。 **(f) 残余**：这 ≈2.9 s 并未消失，只是从首请求移到 load（服务化由既有 `GenerationService::warmup()` 覆盖，CLI 首请求 TTFT 纯赚）；下一步可让它在 worker 线程里与 4.4 s 权重上传重叠（P3w′，未做）。 |
| P3zc′（否证） | 零填充 arm：A 触页预热+映射直供 | prefill 7.6 s/532 tok/s、wall 17.35 s、fill 3.92 GB/s、front 107.7/wait 34.4；B 诊断（保留 deep-read 仅换 DMA 源）6.59 s/615 tok/s、front 98.0/wait 93.9、fill 15.72 GB/s | 两条腿皆慢于拷贝：引擎 cudaMemcpyBatchAsync 对 pageable 源 2.6 GB/s（逐条 async 为 18 GB/s）；页驻留 3.92 GB/s ≪ 拷贝 16 GB/s，注册仅在驻留后有效 | 回退，保持 97cb5d3b9 干净；diff: prof/p3zc-zero-copy-falsified.diff |
| P3y issuer-ahead fill 字节上限（按本层路由票数截断） | ❌ 否证：字节轴不是这段前端的瓶颈 | 新增默认关闭的 `NINFER_HOST_FILL_AHEAD_CAP=N`（0/未设 = 现行 ledger 162 行为，逐字节不变）、`NINFER_HOST_FILL_AHEAD_PICK=id` / `=vote`（负对照）、`NINFER_HOST_FILL_AHEAD_TRACE`，并把 `[host-fill-io]` 记账扩成 targets/jobs/hits/hitmb/spec。4K 梯度（每臂 1 次，trace 开）：ahead 读 14063→**2503 MB（cap32，−82%）**、总读 23453→**15982 MB（−32%）**，但 tps 1.68→1.50；cap64–128 区间 ahead 6261–10019 MB、总读 −11%…−21%、tps 1.66–1.75（噪声内）。交错 A/B 3 对（干净 env）：cap80 tps **1.840→1.797（−2.3%）**、cap32 **1.817→1.790（−1.5%）**，wall 8.66→8.63 / 8.64→8.64 s。**机制**：单层 layout 21.35 ms = upload front **16.54** + fill 3.06（collect 仅 0.58，ahead 读全在后台）+ set 1.46 + publish 0.28 ms，且 upload 字节（408 键/254 MB）与 cap 无关 ⇒ ahead 读整段藏在 H2D 排空+GPU 下；砍掉的字节下一层就变成 own-fill 的 miss（cap≤48 时 front 反升到 19.6/26.8 ms）。**票数排序无收益**：复用率 34.8–35.8% 恒定（命中逐 id 与上一层路由票数无关）。门禁：默认/cap32/cap80 三臂 24-id 逐位 PASS，首 token `The`（4K 共 21 次） | 提交 **`3e158498b`**（默认关闭，默认行为逐字节不变，树干净）；否证数据 `prof/p3y_grid_vote.csv`、`prof/p3y_ab_cap80.csv`、`prof/p3y_ab_cap32.csv` |

| P3z 4K prefill 空闲主因复核（`front` 拆相 + 车道/并集负对照） | ❌ 否证：三块空闲是同一条带宽受限的宿主 RAM 腿，不是可省的同步 | HEAD `ba2e56c77`，默认关闭的 `NINFER_FRONT_SPLIT` 探针把 `front` 拆开（40 层均值）：`front` 14.110 = `fill_barrier_front` **9.922** + `wait_for_progress` **4.144** + prepare 0.033，ring_publish/`fill_barrier`/`begin_layer` ≈0.006 ⇒ 每层 14.1 ms ≈ **564 ms/prefill**（fill_barrier 397 + 上传 turn 等待 166），另 set+fill 提交+publish ≈168 ms。`prof/p3z_base.sqlite`（同 env，prefill 2.241 s）空闲 782.7 ms/34.9%，落在主线程 CUDA 调用内的只有 ≈85 ms：`cudaEventSynchronize` 947 ms 里仅 29.2 ms 与空闲重叠（它是等 GPU 算完，**不是**空闲来源）；≈700 ms 在纯 host 代码。宿主 RAM 腿 16.3–19.5 GB/s：`NINFER_HOST_FILL_THREADS=16` → fillfr 10.577/front 14.802（更差）、`=12` → 10.138/14.446，8 条车道即带宽上限；`NINFER_HOST_FILL_ROUTES=1`（去掉 `wanted[index]` 并集）`targets` 恒 540.9 ⇒ 并集不是多余字节来源。结论：路由前不知字节，12 GB/pass 的 pinned 宿主拷贝是硬底；要动 2.0 s 必须减字节（如 GDS/zero-copy 直取）或换更高的宿主拷贝带宽，而不是调度。门禁 24/24 逐位 PASS、首 token `The`，3× 4K wall 8.74/8.71/8.63 s |
| P3aa 上传腿直发复核：P3t″ 之后是否还剩 arena→slab 重打包 | ✅ 已确证 **direct DMA 分支 100 % 命中**，本臂无代码可改 | 探针（HEAD `ba9dd6445`，生产 6 项 env + `NINFER_UPLOAD_SRC=1`+`NINFER_UPLOAD_TIMING=1`）：`[host] pinned prefix: pinned=20581 MiB (20581 asked) / pageable=0 MiB，whole=1` ⇒ `ExpertArenaSource::arena_image_dma_ready`（`expert_file.h:149`、`host_expert_residency.h:1628`）恒真，`expert_cache.cpp:3252` 的 `stage_source` 恒假，`upload_one` 走 `batch->push_back({base, arena_image, bytes})` 直发。逐层 `[split] upload per-layer prepare=0.098ms wait=4.624ms front=13.698ms keys=408 uploaded=408 bytes=254435328 src_ram=11775.2MB src_ssd=0.0MB ondemand=0 ahead=2`（40 层均；尾块 39 键 / 1.87 MB，`src_ssd=153.5MB` 是 artifact 尾段落回）；`[upload]` 侧 **`staged=0`（累计）、`copy=0.00ms/turn (0.00GB/s)`、`preparer turns=0`、`copy_jobs=0 reads=0`、`batch=64 staged=64`** ⇒ slab 字节 **0**，408 键 / 254,435,328 B 全部从 pinned arena 槽直接 H2D，主机侧一次重打包都没有。⇒ §12.1 的“arena→slab 16.6 ms 第二遍”是 **P3t″（`2dae29d74`）之前**的账，任务书的该前提已过期；`wait` 4.6 ms/层里约 1.7 ms 是 pick CPU（6.4 轮 × `[upload] collect=0.274ms/call`）+ 0.3 ms submit，余 ≈2.6 ms 未拆（`NINFER_FRONT_SPLIT` 在本二进制不输出 `[front]` 行，未再拆相）。4K 基线（同机交错 A 臂 9 次）：wall 8.82/8.78/8.74/8.65/8.59/8.58 与已记 8.63–8.74 一致，prefill 2.1–2.2 s，首 token `The` 全中 |
| P3aa′ 逐专家一条 `cudaMemcpyAsync` 直发（任务书首选形状） | ❌ 否证：**prefill 2.333 vs 2.133 s（−9 %）**，batch 更优 | 同机交错 A/B 3 对（干净 env，`ab_env.ps1`，`prof\p3aa_perop_b.csv`）：A 默认（`batch.size()>=4` 时走 `cudaMemcpyBatchAsync`，`expert_cache.cpp:5768`）prefill **2.2/2.1/2.1 s**、wall 8.82/8.74/8.59、tps 1.87/1.89/1.90 k；B `NINFER_UPLOAD_SINGLE_SUBMIT=0`（每专家一条 async，408 条/层）prefill **2.4/2.3/2.3 s**、wall 8.64/8.69/8.62、tps 1.69/1.77/1.79 k；两臂首 token 全 `The`（12/12）。与 P3zc′ 的“pinned 源 batch 22.6 GB/s > 逐条 18 GB/s”方向一致 ⇒ 源已全 pinned 时 batch API 是更优形状，**不要再改成逐条 async**。另一观测：本臂 7 次 4K 跑中 1 次在 load 期崩（`0xC0000005`、wall 0.65 s、`err` 停在 `starting engine`），与 P3v(d) 的 3/24 同相，按“崩了重跑”处理。门禁 24 ids 逐位 PASS（`prof\p3aa_gate24.log`：`760 1156 369 9859 264 4145 3296 883 264 328 895 938 5968 1 318 7949 4816 310 381 264 82170 364 328 895`）。下一步（给 plan）：上传腿已无空间；2.214→1.85 s 只剩“减 fill 字节 / 让 artifact 页直接作 DMA 源（P3v(c) 判死）/ 换 GDS-零拷贝”或“把 fill 与 GPU 计算真正重叠（路由依赖使逐层重叠不成立，需 micro-batch 双缓冲）”，属结构性改动 |

| P4a decode 基线（首次实测，HEAD `28735c169`） | ✅ 已量到：**中位 10.7 tok/s ≈ 93 ms/token**（200 new token / 4052-token prompt） | 5 项 env（`NINFER_UPLOAD_TURNS=8` `NINFER_UPLOAD_STAGE=1` `NINFER_EXPERT_LAYER_WINDOW=1` `NINFER_MOE_ROW_BLOCK=64` `NINFER_BUDGET_EXPERT_MB=15000`），`.temp\i139\dec4200.args`（= fox4050 args 换 `--max-new 200` + `--print-token-ids`）。三次干净运行 decode **10.0 / 10.7 / 10.8 tok/s**、prefill 1.61–1.87k tok/s ⇒ 取中位 **10.7 tok/s（93.5 ms/token）**；首次冷启一次 6.3 tok/s（SSD 腿 11.5 GB）不计。200 token 的 id 序列三次逐位一致（sha256 `097309FE…`）。nsys 64-token 稳态窗口独立复算 **92.5 ms/token**（见 P4c） |
| P4b decode 的 5 项 env 消融 | ❌ 全是噪声级（±10 %），不是本轮杠杆 | 同机、同二进制、200 token、id 全同（sha256 `097309FE7D602756…`）：e_base **10.8**；去 `NINFER_UPLOAD_STAGE` **11.2**；去 `NINFER_UPLOAD_TURNS` **10.1**；去 `NINFER_MOE_ROW_BLOCK` **9.9**。另加 `NINFER_UPLOAD_AHEAD=2` **9.1**、`=4` **4.9**、`NINFER_HOST_PIN_GIB=32` **9.0**、`NINFER_WARM_SECOND_CHANCE_SLOTS=16` **10.3**（`[ctl] … plan=20629 (aux read-ahead 0 + second-chance 1464)`）——全部 ≤ 基线。**注意**：本机同时有别的任务在跑，prefill 同臂在 1.5k–1.9k tok/s 间漂移，单臂差值 <5 % 不可信；以上臂都不进 A/B |
| P4c decode 每 token 成本拆解（nsys + NVTX + 自记账） | ✅ 结论：**92.5 ms 里 GPU 只忙 13.2 ms（14.3 %）**，其余是宿主串行编排 | 采集：`nsys profile --trace=cuda` 与 `--trace=cuda,nvtx` 各一次（`.temp\i139\nsdec1/nsdec2.nsys-rep`，脚本 `H:\dshworkfiles\nsysdec.ps1`、`nsysnvtx.ps1`；token 边界用 10,336 B 的 `OrdinaryDecodeEgress` D2H，64 token 窗口）。逐项：GPU kernel 忙 **13.2**；kernel 启动 **892–1,284 个/token**（`cudaLaunchKernel` 均 6.9 µs ⇒ 6.2–8.9 ms CPU）；memcpy 提交 377 次 × 31.9 µs ⇒ **5.5**；`cudaEventSynchronize` 1,373 次共 **1,011.7 ms/64 = 15.8 ms/token** 阻塞；CUDA API 之外的宿主代码 **61.6 ms/token**（>100 µs 间隙 2,364 个共 3,250.9 ms；最大 87.4/76.4/59.4 ms）。专家 H2D **207 MB/token**（13.27 GB/64；2,925 次 15–19 MB 全在 stream 17，单次 760–790 µs ≈ 24 GB/s，即**每次拷贝已满速**，问题是这份字节必须过链）。宿主回读：`NINFER_STAGE_TIMING` 的 `[tok]` 给出 `ple_open 6.9–10.3 | layers 65–200`、`[mixer] ple_apply 0.002 attn 0.11 post 0.04`（≈8.2 ms/token）、`[layer] ffn 0.55–3.47`（中位 ≈0.96 ms/层 ⇒ ≈46 ms/token）；`NINFER_SPLIT_TIMING` 的 `[split] upload per-layer wait=0.584 ms` ⇒ **23.4 ms/token**（prepare 0.003、publish 0.072）。NVTX：`decode.ordinary.submit` 140.8 ms/token（`[tok]` 同量级开销），其中 **`verify.post_mixer` 3,072 次 7.53 s、均值 2.45 ms/层、中位 0.96 ms、最大 177 ms** ⇒ 右尾是长停顿；`decode.ordinary.wait` 仅 0.57 ms/token、`moe.routed_swiglu` 3,168 次仅 123 ms（发射不是成本） |
| P4d decode 上不去的三条结构性原因（代码位置已确认） | ⚠️ 已定位，本轮未动（属结构改动） | **(1) 无图捕获**：`src/runtime/engine/model_instance.cpp:2581-2622` 的 `every_layer = expert_cache==nullptr \|\| all_experts_resident()`，池只装 24,704/73,728 ⇒ 打印 `[graph] skipped: layer needs host fetch (…the split path's stream sync is illegal inside a capture)`，decode 全程 eager ⇒ 每 token 892–1,284 次 launch + 每层 host wait；Strata 的对照是**整 token 一张图、replay 时宿主不在关键路径**（文档 §95/§E，`engine/src/qwen35/q36_engine.cu:15,1645-1648`）。(2) **decode 没有预取**：`src/models/qwen3_5/execution/expert_stream.cpp:4963` 的 `const bool prefill_step = tokens > kSplitSetUpdateTokens;` 把整段 issuer-ahead fill（:4980、:5034）关在 prefill 里，decode `tokens=1` ⇒ `[split] upload … ahead=0` 永远成立，每层 fill→pinned→DMA→publish→wait 都串在 token 关键路径上。(3) **池只驻留 33 %**：`[pool] per-bank layout … 24,704 of 73,728 experts resident`，decode 每 token 路由 48 层 × 10 = 480 键，其中 ~322 键缺页 ⇒ 207 MB/token；且 **200 token 跑完仍在 churn**（`keys=30 uploaded=10`，`src_ram=37.3 GB src_ssd=10.8 GB`），说明热集没有稳定下来。Strata 的机制是**环槽拷贝目的地 + 设备侧放置**（文档 §12.1 对照表：NInfer 的拷贝目的地是 pool 槽、由 pick 时 `slot_of` 冻结，早发会因层间 rebase 失效），这才是把 wait 藏掉的前提 |
| P4e 设备别名臂：`NINFER_HOST_FULL_PIN=1` | ❌ 否证为**移植候选**：decode 快 2× 但算术变了 | 同 args/同机：decode **18.8 tok/s（53 ms/token）**、prefill **572 tok/s**（基线 1.84k，−69 %）；`[warm] arena block taken: kind=pinned … device_alias=pending (published on first use)`。但 200 token 的 id 在第 18 个分叉、输出退化到 157 token 就停 ⇒ 与门禁口径（逐位一致）冲突；`host_expert_residency.h:352-358` 的注释已记录这是**真实算术改变**（"ppl114 6.017490 with the alias early vs 6.024313 with it published at first use"）。仍是有价值的**定量上界**：把上传腿（CPU 中转 + DMA + publish + wait）整个拿掉只值 39.5 ms/token，拿掉后仍只有 18.8 tok/s ⇒ 宿主编排与 GPU 也各自要改 |
| P4f 复现历史记录（`NINFER_EXPERT_HOST_ARENA_MB=9000` ⇒ 27.3 tok/s @200） | ❌ 在 HEAD 上不可复现：5 分钟超时 | 历史值出自 v12 文档 2026-11-29（那时 prefill 只有 12.4 tok/s，整条上传腿与 HEAD 的 pinned-prefix/direct-DMA 完全不同）。HEAD 上 `ARENA_MB=9000` 直接退化成 SSD 流式（>300 s 未完），`ARENA_MB=12000` 同样；`NINFER_EXPERT_HOST_MODE=pageable` 则**起不来**：`[ctl] host tier: mode=pageable … grant=0 MiB plan=0 MiB`、`[experts] host tier slots=4`，随后 `host expert arena: the tier was built without an allocated block` + `cudaFreeHost: cudaErrorDevicesUnavailable`（exit 1）⇒ 本轮只能拿 pinned auto（grant 19.3–20.8 GiB）作基线 |
| P4g 100 tok/s 的可行性与卡点（毫秒级） | ❌ 本轮判定**当前结构不可达**；给出上界与顺序 | 100 tok/s = **10.0 ms/token** 预算；而**单 GPU kernel 忙时就已 13.2 ms**（ggml_linear 5.88 + routed_swiglu 2.33 + q5_rowsplit 1.02 + bf16_a16_gemv 0.95 + up_mma_mix 0.91 + routed_swiglu_down 0.84 + 其它 1.3），比 Strata 的整 token 10.4–11.6 ms 还大 ⇒ 要么把 GPU 内核本身压 25 %+，要么它不可达；宿主侧 92.5 − 13.2 = **79.3 ms** 要在 10 ms 内解决，等价于 (a) 整 token 一张图（当前 892–1,284 launch + 15.8 ms 事件同步），(b) 专家热点设备常驻、把 207 MB/token 降到 ≤100 MB（100 tok/s × 207 MB = 20.7 GB/s 已超 24 GB/s 实测峰值），(c) 把每层 0.584 ms 的 wait 从关键路径移走（= P4d 的环槽 + 预取）。三条同时成立才谈得上 100 tok/s；按当前结构，把宿主停顿全叠掉的理论上界 ≈ 1/max(13.2 GPU, 8.6 DMA, …) ≈ **40–50 tok/s**，实际可做的近中期目标（图捕获 + decode 预取）≈ **25–35 tok/s**。本轮实测干净上界：**10.8 tok/s（正确口径）/ 18.8 tok/s（去掉上传腿但算术改变）** |
| P4h 专家池预算臂 + staging preparer 关断 | ❌ 无收益；且**改池子大小会改变输出** | `NINFER_BUDGET_EXPERT_MB=18000` decode **10.4**、`=20000` **10.6**（基线 10.7，噪声内、池更大 miss 没减少），但两臂 200-token id 序列 **sha256 `B90FCFB…`，从第 8 个 token 起分叉**（基线 `097309FE…`）⇒ 专家驻留/槽位分配会改变数值结果（与 P4e 设备别名同一类），**任何改放置的优化都不能用于“逐位一致”口径**；这也说明 4K recipe 的 5 项 env 是输出可复现的前提，不是可随意调的旋钮。另 `NINFER_UPLOAD_PREPARE=0`（关 staging preparer 车道）decode **8.5**、id 全同（`097309FE…`）⇒ 更差，preparer 不是 decode 的浪费。其余测过且拒绝的臂：`NINFER_UPLOAD_SINGLE_SUBMIT`（见 P3aa′）、`NINFER_HOST_FILL_THREADS`（P3v，decode 未受控） |
| P4i 每层 0.584 ms wait 的准确来源（代码内已记录，下一刀入口） | ⚠️ 定位到代码注释，未动（结构性） | `src/models/qwen3_5/execution/expert_stream.cpp:5519-5529` 的 port（sm_89）注释自述：这段 wait 是 `cache_->wait_for_progress(stream)`（:5532），其**第一个动作是对上一轮 staging copy 的 `cudaEventSynchronize`**，在 `staged == 0` 早退之前就付账 ⇒ 与“本层要搬多少字节”无关（实测 0.21–0.54 ms/层，本轮 0.584）。同注释记录：**「按本层无字节可搬就跳过」已试并撤回**——`cache_->offset(key)` 非空 ≠ entry `ready`（`uploaded=4/9` 而 `bytes=0` 的观测），跳过会漏搬；正确修法是 **把 staging slab 的生命期改成环**（一轮不必等前一轮），不是改调用方判断。⇒ decode 的 23.4 ms/token（40 层 × 0.584）是这条已知账在 batch=1 上的表现；与 P4d(2) 的 decode 无预取叠加，就是 10.7→25–35 tok/s 那一档的主工作量。另：`expert_stream.cpp:5517` 的 `cache_->prepare(required_, upload_stream())` 在 decode 走直发（`arena_image_dma_ready` 恒真，P3aa），所以这 23.4 ms 不是重打包，而是**逐层 DMA 完成事件的同步等待**——把它变成 stream-ordered（`cudaStreamWaitEvent` 在计算流上）而不是 host 等待，是比“环 slab”更小的一刀，但需要先把 `wait_for_progress` 的 ready 发布从 host 侧搬到事件/fence 上（受 pick 冻结槽 + publish 校验 `slot_of` 不变量约束，本轮未动） |
| P4j 专家层窗口臂（`NINFER_EXPERT_LAYER_WINDOW`）+ 测量口径噪声 | ❌ 中性（+1 %，噪声内）；顺带把基线噪声定量 | 同一时段内逐臂 200 token、id 全同（`097309FE7D602756…`）：window **4 → 8.0**、**8 → 8.3**、**16 → 8.2**、**48 → 8.6** tok/s（该时段 base 为 7.7/7.9）。随后同机交错 A/B 3 对：base **8.1 / 7.9 / 8.3**（中位 8.1）vs window=48 **8.8 / 8.2 / 7.9**（中位 8.2）⇒ **Δ +1.2 %，噪声内，不进 A/B**。⇒ 逐层窗口不是 decode 的杠杆（与 P3t″ 里 prefill 的 window=2/48 中性一致）；也说明把 48 层专家一次性 prepare 并不能摊掉 P4i 的逐层 wait（`prepare` 的 drain 仍是逐轮事件）。**测量口径（重要）**：本轮 decode 基线在同一二进制/同一 args 下测得 **7.7 / 7.9 / 8.1 / 8.3 / 10.0 / 10.4 / 10.7 / 10.8** tok/s，跨度 ±17 %，与机器上其它任务（prefill 同臂 777 tok/s–1.87k、nvidia-smi 显示 21 个残留 CUDA 上下文/31 % util）同步漂移；因此 decode 的任何 A/B 必须以**同机交错对**为准，跨时段单臂读数不可直接比。干净窗口（prefill 1.6–1.9k 时）的中位数 10.7 tok/s 是本轮口径基线 |
| P4k 内核级复核：**P4c 的 13.2 ms 是名称子集求和，真实 GPU 忙时 21.1 ms/token** | ⚠️ 修正数据；内核侧在 batch=1 确有形状浪费，但**不能单独提 tok/s** | 从 `nsdec1.sqlite` 的 `CUPTI_ACTIVITY_KIND_KERNEL` 全表重算 64-token 窗口（5.92 s）：**57,143 次内核 = 893 次/token，总时长 1,352.0 ms = 21.13 ms/token**，窗口并集忙时同样 1,352.0 ms（**完全串行、零重叠**）、**util 22.8 %**；⇒ P4c 的“13.2 ms / 14.3 %”只统计了 top 名称、**应更正为 21.1 ms / 22.8 %**，GPU-only 上界 = 1000/21.13 ≈ **47 tok/s**（与 P4g 的 40–50 一致）。逐核（n/token、gpu ms/token、单次）：`ggml_linear_kernel` 217.5 / **3.75** / 17.2 µs（grid 1536·160·512×128）、`routed_swiglu_gate_up_item_kernel` 0.8 / **3.03** / **4,037 µs**（每次 4 ms 的巨核）、`sparse_gqa_mma_kernel` 7.7 / **2.40** / 311.7 µs、`ampere_bf16_s1688gemm_64x128…`（cuBLAS）3.2 / **1.44** / 454.7 µs、`up_mma_mix_kernel` 62.1 / 1.37 / 22.0 µs、`routed_swiglu_down_item_kernel` 3.8 / 1.25 / 333.1 µs、`routed_swiglu_gate_up_kernel` 28.1 / 0.98 / 34.8 µs、`bf16_a16_mma_kernel` 1.9 / 0.66 / 350.4 µs。**内核侧真实问题（batch=1 形状）**：cuBLAS 用 64×128 tile 跑 N=1（455 µs/次，~98 % tile 空转）、`sparse_gqa_mma` 312 µs、两个 `_item` 核 333–4,037 µs，都是“按宽 batch 选的形状”；对照 Strata 是整 token 图内的 skinny GEMV/持久核。**但**：GPU 只忙 22.8 %，这些内核变快**不会**提高 tok/s（宿主 71 ms 仍是分母）；它们只能把 47 tok/s 的 GPU 上界抬高，属“与宿主重构配套”的账。另有 195 个 <3 µs 内核/token（22 % 的 launch 数、GPU 仅 0.35 ms），其成本主要在宿主 launch（≈1.3 ms CPU）⇒ 与 P4d(1) 的图捕获同一件事。**本轮不改内核的原因（如实）**：box 04:xx 到点、增量编译+逐位验证+A/B 至少 30 min；且任何内核改动在宿主 71 ms 分母下测不出 ≥5 %，不满足“≥5 % 才提交”的口径 |
| P5a 照 Strata `pin_cache_complement` 在 startup 预填充 host tier | ❌ 否证（更差 2×），且补丁已回退 | 对照文档 `strata-prefill-orchestration-diff.md` §4。实现：`NINFER_HOST_PRIME=1` 时在 `model_instance.cpp` 的 `attach_host` 循环后对每个非 resident bank 调 `residency->fill_ahead(ExpertBankId{b}, 0..bank.count-1)`（`host_expert_residency.h:911`）+ `fill_barrier()`（:961）。臂：base **2.2 s / 1.83k**（front 13.748）；prime **4.4 s / 922.4**（prime 6.260 s，首层 front 59.874）；prime + `NINFER_EXPERT_HOST_ARENA_MB=32018`（整个补集 pin 成功、32 GiB 单次注册无拒绝）**4.1 s / 996.0**（prime 6.825 s）。三臂 `src_ram` 逐字节不变（11,775 MB）⇒ 预填充座位在层/步边界被丢弃（Ledger 111 窗口：`expert_cache.cpp:1765-1777`、`expert_cache.h:155/:413`、`host_expert_residency.h:996-1006`），额外读还冲刷 page cache ⇒ 首层 front 涨到 54–60 ms。结论：Strata 的"启动 pin 整个补集"不可移植到"按步换窗"的 host tier |
| P5b seat window 是 prefill fill 腿的开关（`NINFER_EXPERT_LAYER_WINDOW`） | ⚠️ 找到真杠杆（≈550 ms）但目标配置在 HEAD 上挂死，未提交 | base（window=1）**2.2 s / 1.83k**、front **13.748**；window=**48** **2.1 s / 1.93k**、front 13.435（噪声内）；window=**8** **2.4 s / 1.68k**；**不设 window** → `[split] … front=**0.000 ms**`、`uploaded=375/408`、`src_ram=9849.6 MB`（fill 腿消失、座位跨层保留），但该 run **>300 s 不收敛**（打完第一块后停在 `[ctl] cpu leg`，第二块之前）。⇒ fill 腿（13.7 ms×40 ≈550 ms）**完全由 seat window 决定**；下一刀是先定位"撤 window 挂死"的具体一步，再在 prefill 期放开窗口。注意单臂 4K 在 1.83–1.93k 间漂移，<5 % 差值不可信 |
| P5c 让 host tier "全驻留"（跨层/跨步持久 + pin 整个补集）以消掉每层 fill 腿 | ❌ 否证：fill 腿是**首触冷数据**，不是被丢掉的驻留数据；pin 整个补集反而 **−2.2×** | 探针 `NINFER_P5C_PROBE`（默认关，源码在 `expert_stream.cpp:5509-5510` 的 `fill_barrier/begin_layer` 之后打 `[p5c] layer hit/miss/evict/occ/inflight/front`，env 门控、不改行为；取证后已撤）。4K 一块 4096 token / 48 层：**miss 每层 667–1,307、累计 42,261 个 (bank,expert) ≈ 26 GB ≈ 整个补集（73,728 键）**，hit 只累计 8,949，`evict=0` 到第 19 层、occ 涨满 30,747/30,747 之后才每层 evict 647–874 ⇒ 一次 prefill 里每个专家只被路由一次，**"驻留"对 prefill 无收益**（也解释 P5a 为何 `src_ram` 逐字节不变：那些字节本来就是首触）。`NINFER_EXPERT_HOST_ARENA_MB=32018`（`slots=49,020`、全程 `evict=0`、hit/miss 累计与基线**逐位相同**）⇒ front 29.8–76.4 ms、**975 tok/s（≈4.2 s，比基线慢 2.2×）**：32 GB pinned 把 page cache 挤掉，artifact→arena 的 memcpy 从 RAM 读退化成 SSD 读——这就是 P5a 变差的机制（不只是"座位被丢"）。`NINFER_EXPERT_LAYER_WINDOW=48` 对照：`uploaded=408`/层不变 ⇒ 设备池跨层驻留同样削不掉 254 MB/层 H2D。臂日志 `H:\dshworkfiles\p5c-probe1.err / p5c-arena32k.err / p5c-win48b.err` |
| P5c′ 逐专家/逐批放行（照 Strata `prefill.cpp:5795-5856`）把 H2D 藏进 MoE | ❌ 现状不可移植，且账目上"放行"重叠不了字节 | 仓库里唯一已实现的逐段发射路径 `NINFER_EXPERT_RING`（`src/models/qwen3_5/execution/ffn.cpp:2002-2078`：`launch_routed_swiglu_stream` + `MaskOnes` + 逐段 issue hook，即 §12.1 对照表那套）：4K **1.85k tok/s**（基线 1.86–1.93k，无改善）、`layout=19.284`（更差）、`hotcap=10 distinct=10`（ring workspace 把池从 136 挤到 10）、`uploaded=30`；24-id 门禁 **全零**、gate prefill 79.8 tok/s ⇒ 死支。算术根因（`defer_reduce=false` 时每段各跑一次 reduce，而 reduce 对所有路由求和；`src/ops/moe/ggml/ggml_experts.h:81-92` 的注释已写明 per-segment reduce 会累加尚未写入的段，Ledger 279 同源）。机制：本项目每层瓶颈是 **12 GB/pass 的 pinned 宿主拷贝 + 254 MB/层 DMA，同一条 16–19.5 GB/s 带宽腿**（P3z），per-batch 放行只能重叠**等待**、重叠不了**字节**。若继续：先修 stream 形态的 `defer_reduce=true` + 一次 `launch_routed_swiglu_reduce` 的算术，再把 `required_`（`expert_stream.cpp:5395-5403` 按 (bank,expert) 排序）改 **expert-major**，按 32–64 专家一批 `prepare → device wait → launch` 交错；上界 = 每层宿主腿 18.05 → 4–5 ms（**−0.65…−0.70 s/pass**），但需半天量级 + 逐位门禁，不是旋钮级改动。另测**已实现的逐 run 放行**（`NINFER_HOST_FILL_FRONT=1`，把 `fill_barrier_front/prepare/wait/publish/issue` 下沉到 3 个 run 之间）5 对同机交错 A/B：front 中位 **10.76 vs 10.77 ms**、wait 2.31 vs 2.24、prefill **1.65k vs 1.65–1.67k** ⇒ **中性**（run 粒度只有 3 段/层、每段 ≈85 MB，且每段仍是同一条宿主拷贝腿）。臂日志 `H:\dshworkfiles\ring1-4k.err / ring1-gate.err / abfo-*.err` |

| P6a 分段发射的「延后 reduce」算术修正（`defer_reduce=true` + 层末一次 `launch_routed_swiglu_reduce`） | ⚠️ 逐位正确，但 −9.2 %（宿主腿被串行化，重叠全被吃掉） | 补丁 `H:\dshworkfiles\p6-defer-reduce\p6-defer-reduce.patch`（4 文件 +229/−21：`src/ops/moe/ggml/ggml_experts.{h,cu}`、`src/models/qwen3_5/execution/ffn.cpp`、`src/models/qwen3_5/execution/expert_stream.cpp`）。算术等价：fused 路径写 `products[p*intermediate+j]`、down 按 `coefficients[k]·down_row(p)` 累进 `contrib[column*slice+local]`，reduce 核按 `__fmaf_rn` 求和 slot 0..top_k−1；分段只要段互不相交、冻结同一套 grouped 表/inverse/coefficients、层末对**全 hidden 列**只做一次 reduce，即逐位一致 ⇒ `contrib_stride=hidden`（4050×2560×4 B ≈ 41.5 MB/层）。pageable 同机交错 A/B：base 1.61/1.55/1.61k（layout 28.38/29.36/28.32，`upload prep 0.02/wait 10.8/front 14.4`）vs ring+defer **1.42/1.45/1.46k**（layout 32.21/32.82/32.73，prep 0.02/wait 11.1/front 17.1）；gen64 sha = `6683a3b111580143ef2ae1ab0eaceb139f4c26bb6b373294cb5085b27f1c16a1`（=基线）、24-id 2/2 逐位 ⇒ **正确但慢 9.2 %**。根因：批前 `host_->fill_barrier()` 把整层 fill 全串在 DMA 前；去掉它（`NINFER_P6_NO_FILL_JOIN=1`）**1.75k（+9 %）但 gen64 sha 变 `f429e4bbbbf5f8664d24717b979ed4644be28322e19e04686e9880240cf56288`** ⇒ fill 未落地时 `prepare` 静默丢 key/读到上一层设备镜像（`expert_cache.cpp:3166-3320` 的 `arena_image()` 命中返回旧槽字节）。日志 `.temp\i139\p6_4k*.err.log / t_nojoin.err.log / g64_nojoin.err.log` |
| P6b ring 批大小扫描 32/64/128/256 | ❌ 更差或不可行 | `NINFER_EXPERT_RING_BATCH`=32/128/256 全部更差；256 超租约容量直接失败 `host expert arena: every slot is in flight`（整层一批 ≈245 专家/bank 已是容量上限）。日志 `a1_*/a2_*/c1_*/c2_*` |
| P6c 每批重跑全量 `quantize_h_i8_kernel`（4,050 行）≈ +4 ms/层 | ✅ 已定位（掩码优化未做，因主路径先被判否） | issue hook 每批调一次 `launch_routed_swiglu_stream`，其中 `src/ops/moe/ggml/ggml_experts.cu:2871` 的 `quantize_h_i8` grid 覆盖 `h_rows=tokens*top_k=4,050` 全路由；4 批/层 ⇒ 同一张 h 量化表整表重算 4 次。按批做 route→expert 行掩码只量化本批 rows 是纯性能修（down GEMM 只读本批行，其余行会由各自批重算覆盖），可省 ≈3–4 ms/层 |
| P7a host fill 生产者改**专家主序 + 批级可见性**（每批 `fill_barrier_front()` 代替整层 `fill_barrier()`） | ✅ 已实现、逐位正确；❌ 但**比 P6 更慢**（无收益） | 工作树 diff（未提交，存档 `H:\dshworkfiles\p6-defer-reduce\p7-fill-interleave.patch`，4 文件 +371/−22）。`src/models/qwen3_5/execution/expert_stream.cpp` 的 ring 批分支改成「先按 (批, bank) 提交 fill 作业（per-run 循环在 `p7_defer_fill` 时跳过提交）→ 每批 `fill_barrier_front()`（`host_expert_residency.h:982`，FIFO join 本批 3 个 job）→ `prepare` → `wait_for_progress` → `ring_publish` → `issue_hook`」，层末 `fill_barrier()` 只兜底批外目标，旧跨层 ahead 块被搬到批后（`NINFER_HOST_FILL_AHEAD` 默认开）。可见性精确到批 ⇒ 正确性机制闭环。pinned 宿主档实测：base layout 17.59–18.00 / **1.89k**；本臂 **23.6–24.2 ms / 1.69–1.74k**（比 P6 的 23.7 持平略差，比基线 +5.9 ms/层 ≈ −7 %）。首层 per-batch 时序（`[p7] layer fills=245 batches=4 jobs=12`，每批 = 64 专家 × 3 bank）：`fill=10.74/4.49/4.63/3.85` + `wait=5.06/5.09/4.74/3.15` + `prep≈0.03` + `publish≈0.02` + `issue=1.17/0.06/…` ms，`fill_join=23.71ms`、`t=47.06ms`；第 2 层 `fill_join=11.25ms, t=38.80ms`。⇒ 批内 fill 等待与 upload 等待**相加**（`wait_for_progress` 的 `cudaEventSynchronize` 挡住下一个 fill job 的推进），fill(k+1) 没有跑在 DMA(k) 下面。gen64 sha = `6683a3b1…`、24-id 逐位 ⇒ 机制正确但无收益。日志 `p7a_1/p7a_2/ab_off_*/ab_on_*/p7a_gen1` |
| P7b 批级可见 arm 的批大小扫描（64/128/245=整层一批） | ❌ 全部不优（收益上限只有 −1.2 ms/层且仍差于基线） | pinned：默认 64 → layout 23.6–24.2；128 → 22.05；**245（整层一批，最不碎片化）→ 18.98**（front 14.93/wait 2.23，仍比 base 17.79 慢 1.2 ms）。pageable：128 → 35.97（base 29.84）⇒ pageable 下每批一次 `wait_for_progress`（每次 turn 一次 `cudaEventSynchronize`）的代价远大于重叠收益。日志 `pb128_ring/pb256_ring/pinring128` |
| P7c 跨层 ahead fill 的提交位置（批前整层预测 → 批后） | ⚠️ 有改善但不足以翻身 | 原 P6 的 ahead 块在批分支之前提交，一个整层预测队列排在 batch0 前面，抬高每批 front；挪到批后：pinned layout **19.6–19.8**（vs 挪前 23.6–24.2，−4 ms）、wait 4.1–4.2，但仍差于 base 17.8。`NINFER_HOST_FILL_AHEAD=0` 关闭 ahead 反而更差（27.6–28.3）⇒ ahead 本身是对的，病根是 ring 形态固定开销。日志 `p7b_off_*/p7b_on_*/q_on_a0*/q_off_a0*` |
| P7d 宿主档位 A/B：实验脚本强制 `NINFER_EXPERT_HOST_MODE=pageable`，而引擎 `auto` 实际选 **pinned** | ✅ 找到 **+23.3 %**（非本轮代码，属 A/B 口径修正） | 同二进制/同 args/3 对交错：pageable **1.55/1.53/1.52k**（layout 29.81/29.78/29.93、front 25.6、wait 17.8）vs pinned **1.89/1.89/1.89k**（layout 17.59/17.74/18.00、front 13.59、wait 4.23）⇒ **+23.26 %**。`NINFER_EXPERT_HOST_MODE=auto` 与 pinned 同口径（1.86–1.89k，日志 `[ctl] host tier: mode=pinned … "auto: payload fits, but the mapped alias is worth 2x prefill (ledger 96)"`）。规则在 `src/runtime/engine/host_arena_budget.h:117` 的 `choose_host_tier_mode()`（`pinned`/`pageable` 直选，其余走 :146-180 的 auto）⇒ 引擎默认就是 pinned，**任务给出的 1.6–1.9k 漂移正是 pageable/pinned 两档**。两档下 gen64 sha 均 = `6683a3b1…`、24-id 均逐位 ⇒ pinned 不改算术（不发布 device alias，仍走 artifact→arena→stage 同路径）⇒ P6/P7 的负结果在两条档位上都成立（−9.2 %/−7 %），结论不变。日志 `pbase*/pin*/poff*/pon*/auto*` |
| P7e 重叠上限判定：fill 与 upload 共用同一条宿主带宽腿，逐批交错只能重排不能并行 | ✅ 已量化（结构性无收益） | 热态 fill 3 个大 job ≈9.4–10 ms（254 MB @ 27 GB/s）、upload wait ≈4.2–6 ms（254 MB）；P7a 切成 12 个批 job 后首层 fill 合计 **24.7 ms（≈10 GB/s，碎片化 −2.5×）**，多出来的 14 ms 远大于任何可重叠的 4–6 ms；整层一批也只能省回 1.2 ms 且仍差于 base。消融 `NINFER_SKIP_HOST_FILL=1`（跳过 fill 腿）：pageable layout 28.96/1.73k vs 正常 34.76/1.47k ⇒ fill 腿自身只值 ≈6 ms/层，而 ring 形态固定成本（4 次 turn 的 `cudaEventSynchronize`、`rebase_split`、批内 prepare）≈ +5.9 ms/层。⇒ **P6/P7 方向判否**：分段/延后 reduce 的算术已修对（逐位），但宿主腿的墙是字节（254 MB/层 fill + 254 MB/层 upload 走同一条 27/16 GB/s 内存/PCIe 腿），"放行"重叠不了字节。日志 `diag_nofill_on/off/s0_*` |
| P7f 是否需要改 `ExpertCache` 接口才能做"按批可见" | ❌ 不需要，且改了也不赚 | 现有 `HostExpertResidency::fill_barrier_front()`（`src/models/qwen3_5/execution/host_expert_residency.h:982`，从 `fill_order_` 头部逐个 join `shared_future`）已给出**作业级**可见性；P7a 直接用它实现批级屏障且逐位通过，`ExpertCache` 无需暴露 `wait_turns_through`/turn→keys。若仍要做（草案，≈1 天）：`class ExpertCache { void wait_turns_through(int turn); std::vector<ExpertCacheKey> turn_keys(int turn) const; };`，实现上在 `pick_upload_turn`（`src/core/expert_cache.cpp:5436`）记录 turn→keys，把 `wait_for_progress`（:5948-6067）的 `cudaEventSynchronize` 拆成 per-turn 循环。上限 = P7b 的整层一批（18.98 ms/层 ≈ base）⇒ **建议不做** |
| P9 pass 作用域 device ring（class 满后永不驱逐已放置层，只取最大空闲 run） | ❌ 否证：设备池**本来就覆盖 47/48 层**，关掉驱逐改善为零 | 探针 `NINFER_RING_TRACE=1`（默认关，`src/core/expert_cache.cpp` 的 `place_window` 末尾打 `[ring] bank=… class=… seats=… free_run=… evicted=… covered=X/144 banks (Y/48 layers) peak=… keep=…`）；实验臂 `NINFER_RING_KEEP=1`（`place_window` 步骤 3 在 ring_keep 时跳过，`want` 缩到 class 内最大空闲 run，超出部分由 free list 截断、走 CPU 半边）。4K 单跑（tag rt1，pinned=19538、grant 19538）：285 次 `[ring]`，峰值覆盖 **142/144 banks = 47/48 层**，全程 `seats=245`（= 该层 distinct 专家数）；整 bank 驱逐只发生 **60 次**（覆盖 142→124 banks，即 41/48 层），全部落在**已算完的早期层**（窗口扫描从 class base 升序，见 `expert_cache.cpp:2266-2292`）；末段 bank 116–143（层 39–47）只得 `seats=103`，是静态 class 份额（`bank_slot_live`）所限，不是驱逐造成的。同机交错 A/B（`b/kr1..3`）：br1 **1.63k** / kr1 **1.63k**、br2 **1.71k** / kr2 **1.71k**（pinned 19,539/19,008、19,334/19,372；`src_ssd` 已从 0 涨到 63–171 MB，页缓存被连跑冲掉，第三对 br3=1.21k 直接作废）⇒ **差值 ≤ 噪声**。⇒ 结论：设备池已经在按「追加到 class 尾 → 满则淘汰最久未用」的 pass ring 形状运行，`[split] upload` 每层 3 个同步点**不是覆盖率造成的**，而是「层 L 的 top-k 只有在 L 的 router 之后才知道」这一顺序约束；要消掉它只能提前一层（需预测集，P3m 已证 2.4× 字节抵消收益）或 Strata 式静态补集（P5a 已证 −2.2×）。代码按「默认关闭」保留：`[ring]` 探针 + `NINFER_RING_KEEP` 负向臂，行为不变；门禁 g5/g6 逐位 PASS（pinned 20,173/19,310）。日志 `.temp\i139\rt1.err.log`、`.temp\i139\{b,k}r{1,2,3}.err.log`、`.temp\i139\g{5,6}.err.log` |
| P10 前缀覆盖率 f 实测 + R1 字节账复核 | ❌ **否证 R1 的字节项**（f 已量到；但装填集与驻留集无关，静态前缀一个字节也省不下；R1 本体按此不实现，代码留在 HEAD） | **f 怎么量的**：临时探针 `NINFER_PREFIX_PROBE=<path>`（`src/models/qwen3_5/execution/expert_stream.cpp` 里 `required_.erase(unique…)` 之后，逐层 dump `layer bank expert tokens`；跑完 `git checkout` 回退，源码与 `7e871bb06` 逐字节相同、树干净）。4K 单跑得 `required_` = **25,836 键 / 144 bank / 48 层**（prefill 的 `values=40500` = 4050 token × top-10，decode 行 `values=20` 已剔除），needed/bank **129 / 179.4 / 245**（min/mean/max），needed/layer **387 / 538.2 / 735**，每 bank 512 个专家。**两次独立跑按 (layer,bank) 完全相同 25,836/25,836 ⇒ 同一 prompt 的路由逐位可复现**。**f（每 bank 按 `expert < N` 取身份前缀）**：N=103 → f 均值 **0.339**（min .204 / med .340 / max .485），对路由集覆盖率 **0.194**（5,022/25,836）；N=64 → f .341 / cov .122；N=136 → f .337 / cov .255；N=179 → f .345 / cov .344。按任务给的老公式（254 MB × (1 − f·103/136)）：f=0.5 → 136、f=0.8 → 97、f=1.0 → 62 MB/层。**但这个公式不成立，因为它漏了"前缀要先装进去"**：`NINFER_HOST_FILL_TRACE=1` 的三次整跑给出 `cum bytes=23,453.2 MB / 1,500 ms / 16.40 GB/s`，且**每层 fill 恒等于该层 `required_`**（bank0 `experts=245 bytes=110.8MB` = gate 0.452 MB/键；bank2 `245 / 215.5MB` = down 0.879；末段 `experts=154 hits=57` 的 57 是 decode 复用的 tier 槽，prefill 期 hits=0）⇒ 任务里的「host 装 1.9× 字节」是**跨层比数**造成的假象：`[host-fill-io] bank=0 experts=245` 是第 0 层、`[split] upload keys=408 (=136/bank)` 是第 39 层；**fill 集与 H2D 集是同一集合**，所以 device H2D 也是 23.45 GB/pass（此前的 12.2 GB 是拿 254 MB×48 外推）。**守恒证明**：每个 (bank,expert) 只被一层路由、pass 内每层只访问一次（P5c），故 pass 内总搬移 = Σ|required_L| = 25,836 键；若每 bank 冻结 N=103 前缀，则须在进 prefill 时**预载** 48×3×103 = 14,832 键 = 2×48×103×0.452 + 48×103×0.879 = **8,815 MB**，之后每层只搬 Σ|required−hit| ⇒ **总计 f=1 时恰好仍是 23.45 GB，f<1 时严格更贵**：身份前缀 f=.339 → 8,815 + (23,453 − 4,559) ≈ **27.7 GB（+18 %）**；只有"上一轮同 prompt 的前缀"（cov .574，实测两次跑路由 100 % 相同）才把总量压到 **18.8 GB（−20 %）**——这是 benchmark 复跑才有的形状，新 prompt 拿不到。H2D 腿同理。**负向臂（经验证，不是算出来的）**：`NINFER_BUDGET_EXPERT_MB=8000`（池 14,829→**7,623 MiB**，grant 18,907，`[budget] by=NINFER_BUDGET_EXPERT_MB`）⇒ fill 总量 **23,453.7 MB（与 14,829 MiB 池的 23,453.2 MB 相同，差 0.5 MB）**，只有速度退化 **1.82k → 1.55k tok/s（−15 %）** ⇒ 装填由 route 决定、与驻留容量无关，且"池里有多余容量可以拿来冻结"这个前提也不成立（前缀要占 8.8 GB ≈ 池的 59 %，等于把可用池压到 n8 臂的水平）。**同二进制基线复取（探针已回退、重建、树干净）**：4K `The` = id **760**，连跑 3 次全中（`aA1/aA2/aA3`），prefill **1.69 / 1.76 / 1.82k tok/s**（2.4 / 2.3 / 2.2 s，grant 19,787 / 19,236 / 19,244，与已知 1.67–1.86k 噪声带一致）；24-id 门禁 **逐位 PASS**（`760 1156 369 9859 … 364 328 895`）。日志 `H:\dshworkfiles\{aA1,aA2,aA3,g24,n8}.err`、`f_fillio.err`、`prefix_keys{,2}.txt`。**判否**：R1 的「字节」收益（原估 −0.18 s fill −0.08 s H2D）**不存在**；只剩「目的地静态 ⇒ L+1 的补集能在 L 发布」的重叠项，但 P7e 已证 fill 与 upload 共用同一条宿主腿，且硬底是 23.45 GB ÷ 16.4 GB/s ≈ **1.32 s 不可压缩的读**（不含 H2D），R1 若继续必须**重写成"重叠调度"命题**并先证明 front 腿与 GEMM 真的串行，而不是按「前缀省字节」的原账推进 |

**P6/P7 结论（2026-12-05，HEAD `fb5d7360d` + P6 补丁 + P7 工作树）**：分段 MoE + 延后 reduce **算术已修对且逐位**（`NINFER_EXPERT_RING=1` 时 `defer_reduce=true`，gen64 sha 与基线一致、24-id 逐位）；host fill 也做到了**批级可见**（专家主序提交 + 每批 `fill_barrier_front`），四批/层的 fill→prepare→DMA→GEMM 时序可观测（首层 fill 10.7/4.5/4.6/3.9 ms、upload wait 5.1/5.1/4.7/3.2 ms）。但在**正确的 pinned 基线**（layout 17.6–18.0 ms/层、1.89k tok/s）上，ring+分段最好形态（整层一批 18.98 ms）仍慢 ≈1.2 ms/层，批级交错更慢（23.6–24.2 ms）：fill 与 upload 抢同一条宿主带宽腿，切批把 fill 从 27 GB/s 打到 10 GB/s。⇒ 不提交代码（工作树回退，diff 存 `H:\dshworkfiles\p6-defer-reduce\p7-fill-interleave.patch`）；唯一 ≥10 % 的收益来自把 4K 实验 env 从脚本强制的 `pageable` 改回引擎默认 `pinned`（**+23.3 %**，1.53k→1.89k，逐位一致），建议直接改 `run.ps1` 口径并复验其它依赖 pageable 的 A/B 结论。

**宿主档位三跑交错复验（2026-12-05，P6+P7 二进制、ring 关，同一 args）**：交替各 2 次 4K ⇒ pageable **1.49k / 1.55k**、auto **1.88k / 1.88k**、pinned **1.95k / 1.94k**；`[ctl] host tier` 三行分别是 `mode=pageable reason=NINFER_EXPERT_HOST_MODE=pageable`、`mode=pinned reason=auto: payload fits, but the mapped alias is worth 2x prefill (ledger 96)`、`mode=pinned reason=NINFER_EXPERT_HOST_MODE=pinned` ⇒ **auto ≡ pinned（引擎默认），pinned 相对脚本强制的 pageable +25–28 %**。`NINFER_SPLIT_TIMING=1` 拆相（40 层均值口径）：pinned `front 8.38 + wait 3.74`、pageable `front 15.11 + wait 11.10` ms/层 ⇒ 差在 fill 腿（artifact 页→arena 的 memcpy 被设备别名取代）与 stage/DMA 腿。**correctness**：pinned 与 auto 两档 24-id 门禁均逐位（`fin_gate_pin`/`fin_gate_auto`）、gen64 sha 均 `6683a3b111580143ef2ae1ab0eaceb139f4c26bb6b373294cb5085b27f1c16a1`（`fin_gen_auto`）⇒ 档位不改算术（不发布 device alias）。工作树已回退到 HEAD `fb5d7360d`（P7 源码 diff 存档 `H:\dshworkfiles\p6-defer-reduce\p7-fill-interleave.patch`，P7 二进制存档 `infer_p7_full.exe`），文档提交 `975ec91ff`。

**P5c 顺带修正口径（§3 目标账）**：`[split] layout` **已经包含** `front`。同一 run 的探针量：`layout 18.054 = set 1.428 + fill 提交 2.554 + publish 0.264 + front 13.772`（`layout_ms` 从 `expert_stream.cpp:4229` 计到 `:5594`，而 `set/fill/pub` 三段时间戳只到 publish，空档正是 :5440-:5511 的 front 腿；三段和 4.246 ms 与 18.054−13.772 吻合）⇒ 每层宿主腿是 **18.05 ms（≈0.87 s/pass）**，而不是"layout 18.3 + 外挂 16.6"两笔相加（P3z 的 `9.922 + 4.144 + 0.033` 是 `front` 内部拆相，与之一致）。**注意 `front` 有 warm/cold 两档**：同一二进制/env，一次会话第一跑（冷页缓存）**13.9 ms**、之后稳定 **10.7–10.8 ms**（`wait` 4.15→2.2，`layout` 18.15→17.2）⇒ 热态 fill 腿是 **≈430 ms/pass** 而不是 550 ms；任何 A/B 的第一跑必须丢弃（本轮就吃过这个假差：曾误判 `HOST_FILL_FRONT=1` 省 3.2 ms/层，实为冷/热差 + 顺序效应）。**HEAD 基线复取**（撤探针、重建后）：门禁 24-id 逐位 **PASS**（`760 1156 369 9859 264 4145 3296 883 264 328 895 938 5968 1 318 7949 4816 310 381 264 82170 364 328 895`）；4K **gen64** ids 64 个 sha256 **`6683a3b111580143ef2ae1ab0eaceb139f4c26bb6b373294cb5085b27f1c16a1`**、prefill **1.88k**（`H:\dshworkfiles\p5c-gate-head.err / p5c-gen64-head.err`，args `H:\dshworkfiles\gen64.args`）——供后续任何改动的逐位对照。结论：P5c 两条路都**不能在逐位一致口径下**拿到 ≥5 %，本轮不提交代码，只落文档（diff 文档 §6.1 有完整机制与下一刀入口）。
**P9 重新定位 R1（2026-12-05，`ab29ed04c`）**：P9 量到设备池在 pass 内已覆盖 47/48 层、整 bank 驱逐只落在**已算完的层**（60 次、无重填）⇒ 覆盖率不是收益来源，"永不驱逐"本身值 0（A/B 打平 1.63/1.63、1.71/1.71 ktok/s）。R1 值的是另外三件事，三者都要靠**静态前缀**才能拿到：(1) **字节**——前缀冻结成每 bank 的 R 个常驻专家后，每层只剩"被路由到但不在前缀里"的专家要搬；今天实测的搬移集是 **408 键/层 ≈ 136 专家/bank**（`uploaded=408`，254,435,328 B），而窗口装的是 214–245 bank·专家 ⇒ 收益 = 前缀对该层路由集的**覆盖率 f**，每层字节 ≈ 254 MB × (1 − f·103/136)。f 未测（需要一次 routing 直方图，成本极低），f=1 时降到 ≈62 MB/层，f=0.5 时 ≈136 MB/层 ⇒ 这是 R1 开工前必须先量的一条，不能先假定 23,454 MB 会线性掉；(2) **目的地静态**——Strata 能 `stage[2]` + `ev_ready/ev_done` 的前提是拷贝目的地是**环槽**、与专家最终池位无关（§12.1 的"本质差异"），因此 L+1 的补集**在 L 的 router 之前**就已知（= 该 bank 全部非驻留专家），可以整 pass 连续发、一 pass 一 sync，而不是今天每层 `wait=4.2 ms`（×48 ≈ 200 ms）；(3) 环很小——只要 2 层的量 ≈ 2×142×2 MiB ≈ 570 MB，池几乎可以全部留给常驻前缀（≈14.2 GB），这正是 Strata `no eviction, deliberately` 的形状。代价/风险：`pick` 冻结的目标槽要改成环槽基址（P3n/P3q 的 rebase 失效就是没改这一步），decode 的池/环分工（`<ring_first` 路由无座位）必须同轮做，启动预载 14.2 GB 约 0.9 s（16 GB/s，落在 `engine ready` 里，不计 wall）。账上收益 ≈ −0.18 s（fill 42%）− 0.08 s（H2D 42%）− 0.20 s（每层 wait 藏掉）≈ **0.35–0.45 s**，正好落在 2.19 → 1.75–1.85 s 的目标区间；`[ring]` 探针可直接验证"前缀是否真的冻结"（R1 打开后 `evicted` 应为 0、`covered` 应恒定 144/144）。**结论：R1 从"覆盖率"假设改判为"字节+目的地静态"假设，是继 P9 之后唯一还剩 ≥15% 的候选，属结构性改动（≥1 天），建议独立开一轮。**

**说明**：R1 暂缓不是放弃。它在 §10.5 的根因上是对的，但要同时改 decode 的池/环分工（否则 decode 的 ≥ring_first 路由没有座位），属结构性改动；先用 P2（纯吞吐、不改语义）拿到可测量的收益，再回头做 R1。

| P11 H2D↔GEMM 并行性（nsys GPU 时间线） | ❌ **否证「拷贝挡住 GEMM」的实现假设，确认串行**（重叠 **0.001 ms / 48 层**；不改代码） | **怎么量的**：`nsys profile -t cuda,nvtx` 采 4K 现码（`H:\dshworkfiles\ov1.nsys-rep` → `ov1.sqlite`，2,332 次 HtoD / 6,147 次内核）。**内核 6,147 次全在 stream 13，并集 824.7 ms；HtoD 2,332 次 / 18,622 MiB / 826.7 ms**（stream 17 = 538 次 / 654.0 ms 是专家腿，单次 ≈28.95 MiB ≈1.27 ms；stream 14 = 966 次 / 170.6 ms；stream 13 = 758 次 / 8.8 ms）。**`overlap(内核并集, HtoD 并集) = 0.0 ms`，`union(内核∪HtoD) = 1651.4 ms = 824.7 + 826.7` 精确可加 ⇒ GPU 严格在「拷贝 / 计算」之间交替，零并行。**逐层表（48 个 MoE 层，锚点 `routed_swiglu_gate_up_item_kernel`，窗口 `[gu_i−4 ms, gu_{i+1}−4 ms)`）**：span 合计 1,905.2 ms、内核 797.1 ms、H2D 623.3 ms/14,005.9 MiB、空转 484.8 ms、**重叠 0.001 ms**；每层均值 span 39.7 / 内核 16.6 / H2D 13.0 / 空转 10.1 ms。**可省量化**：H2D 623.3 ms 整段落在每层的 GEMM 之外，若完全并行，每层 `max(13.0, 16.6)=16.6 ms` 取代 29.6 ms ⇒ **≈623 ms**；全 pass 口径 `max(824.7, 826.7)=826.7 ms` 取代 1651.4 ms ⇒ **≈825 ms**（prefill 2.2 s → 理论 1.0–1.2 s；宿主装填 18.6 GB ÷ 16.5 GB/s ≈ 1.13 s 是真硬底），只消空转则 1.65 s（−25 %）。**机制（已定，非猜测）**：把 `submit_upload_turn` 里「copies 等计算流位置」的 `consumer_event` 门（`src/core/expert_cache.cpp` 5777-5783）用 `NINFER_UPLOAD_GATE=off` 关掉后重采（`ovgateoff.sqlite`）：内核 820.4 / H2D 828.2 ms / **重叠仍 0.0 ms**、`union 1648.6 = sum 1648.6` ⇒ **门不是机制**。真因是**宿主按层同步**：每层 `[split] upload front=14.456 ms + wait=4.216 ms`（第二 chunk 3.386/1.869）堵在 `prefill.post_mixer` 里（nsys 侧同一现象：主线程 142 次 `cudaEventSynchronize` / 982.1 ms 全落在 post_mixer，其中 ~203 ms 时 GPU 全空），加上 `cudaStreamWaitEvent(stream, turn_event, 0)` 在消费前等拷贝 ⇒ 拷贝在飞时计算队列永远是空的。**逐条 A/B 负向臂（同机、同 args、`grant=` 已核对）**：`NINFER_UPLOAD_AHEAD` 1/2/4/8 → 1.84 / 1.74 / 1.90 / 1.85k（ctl 1.83k）；`NINFER_EXPERT_LAYER_WINDOW=2` → 1.86k；`NINFER_UPLOAD_TURNS=16` → 1.81k；`NINFER_UPLOAD_GATE=off` → 1.84k（门关掉连跑 24-id 门禁仍 PASS，decode 13.0k）；`NINFER_UPLOAD_PREPARE=0` 1.87k、`PREPARE=0+GATE=off` 1.86k、`AHEAD=8` 1.85k，且三者的 `front` 恒为 14.5–14.7 ms ⇒ **预取距离/预取线程都不是瓶颈，全部落在 1.83–1.90k 噪声带内**。**结论**：方向应改为「让宿主领先一层」（在 L 的 GEMM 期间提交 L+1 的 turn），而不是调 UPLOAD_TURNS/LAYER_WINDOW；`NINFER_EXPERT_LAYER_WINDOW` 是**座位窗口**（`expert_cache.cpp:1780/2232/2348`，`expert_stream.cpp:4004`）不是预取深度，`=2` 不会多预取一层。**门禁**：探针已 `git checkout` 回退并重建（树干净），基线复跑 4K `The` 连中 3 次、24-id 逐位 PASS ×3；日志 `final-4k{1,2,3}.err`、`final-gk{1,2,3}.err`、`ov1.sqlite`、`ovgateoff.sqlite` |

| P12 宿主领先一层（L 的 GEMM 期间提交 L+1 的 seat+prefetch） | ❌ **否证：计划集只覆盖需求集的 40–50 %，且 seat 在 L+1 的 install 处被整体搬位（`stale_publishes` 14,207 ≈296 层），prefill 2.2 s → 4.7 s（1.86k → 869.6 tok/s，−53 %）** | **怎么量的**：`NINFER_PREFILL_PLAN=1`（`ffn.cpp::prefill_plan_enabled()`）打开 P3m/P3q 已有的 `plan_next_layer` 臂，4K 同 args 连跑（`H:\dshworkfiles\pf1.err`…`pf4.err`；基线 `final-4k1.err` = 2.2 s / 1.86k）。**(1) 计划集与需求集的重合度（新增 `[plan] check` 探针，量完已回退）**：`demand=441–711` 键（均值 ≈540，`required_` 全量）vs `planned=405–618`，`overlap=141–369` ⇒ **命中率 40–50 %**；逐层样例 `[plan] check layer=1 demand=642 planned=516 overlap=327` / `layer=8 demand=441 planned=480 overlap=141` ⇒ 残差信号（L 的 post-FFN residual 打分 L+1 的 router）确实不是 L+1 的真实输入，`NINFER_PLAN_SEAT_CAP` 按票数排序也救不回这 50 %。**(2) 白搬的机制（决定性证据）**：`NINFER_UPLOAD_TIMING=1` 才打印 `[upload] stale_publishes`，同一个 plan run 里它从 64 递增到 **14,207**（≈296/层，即每层计划发送的 4–5 个 turn 全部被拒），同 run `[split] upload per-layer keys=408 ready=0 wait=32.091ms front=59.396ms bytes=254435328` ⇒ 计划搬的字节一个也没进需求集（`ready=0`），需求腿把 408 键/254 MB 再搬一遍，另加计划白搬的 ~2 GB/s 级带宽 ⇒ `front` 14.5 → 59.4 ms、`wait` 10.7 → 32.1 ms/层。**根因不是 pick 时机而是窗口布局**：`set_resident_experts(bank, demand, want)` 在 L+1 处按 `want`（137–245/bank）重建/compact 该 bank 的窗口，P3q 假设的「留在 wanted 集里的专家保留原槽」在此形状下不成立——**即使 overlap 命中，槽位也随 compact 移动**，P3q 的 `publish_slots` 比对（`src/core/expert_cache.cpp:5886-5905`）照常工作、正确性没坏，只是把计划字节全部判死。**(3) 其它臂**：seat 不设 cap（P3q 原样，`[plan] layer=2 keys=822 seated 274/274/274 seat=274/274 cap=206/206`，窗口被撑到超出静态份额）→ 3.0 s / 1.36k；seat cap=capacity + `NINFER_UPLOAD_BATCH=64`（一次 pump 512 键）→ 4.8 s / 850.2k，`wait=33.4ms front=59.2ms`（更深反而更慢：白搬量随深度线性涨）。**(4) 队列深度硬顶**：`upload_turns` clamp 到 [1,8]（`expert_cache.cpp:225`），单次 `prefetch→pump_uploads` 最多 8×16=128 键，而需求集 408 键/层 ⇒ 即使命中率 100 %，计划集也不可能在 L 的尾部全量早发。**判否后要真拿到重叠，三条必须同时成立**：(a) 计划集≈需求集（残差信号 45 % 命中不够，需要更强信号——如 L+1 attention 后的 hidden、或跨 step 的热集）；(b) `set_resident_experts` 对已在 wanted 集内的专家**保留槽位**（stable placement，不 compact），否则 P3q 的冻结地址永远失效；(c) `upload_turns` 上限放开到 ≥26（408/16）或把 plan 的 pump 改成环形连续发。三者缺一，这条腿都是净负收益。**树干净**：探针（`[split] upload … ready=`、`[plan] check`）与 `NINFER_PLAN_SEAT_CAP` 已 `git checkout -- src/models/qwen3_5/execution/expert_stream.cpp` 回退，HEAD 仍 `41cc4f570`；本臂 −53 % 未跑 24-id 门禁（无意义）；也未采 nsys（`overlap` 只会更差，重采在收敛后才值得） |

| P16 宿主填充按层批 + 常热填充流水线（目标 16.7 → 20–22 GB/s） | ❌ **否证：填充腿本就零空转，批次化与线程常驻都不提高带宽；单次速率随批大小饱和在 18–19.8 GB/s，整 pass 稳态 15.6–17.5 GB/s，端到端 prefill 2.6 s 三臂一致（未提交，<5 %）** | **怎么量的**：`fill_parallel` 改成一次 dispatch 覆盖 1–3 个 bank（`FillRequest` + `fill_parallel(span<FillRequest>)`，批内按 job 切块并行）+ `fill_read_parallel` 常热 lane 池（8 lane 进程内只建一次、原子 work-stealing、跨调用复用，`NINFER_HOST_FILL_POOL=0` 回退「每调用建 8 线程」）+ 三条可 A/B 臂（demand 批 `NINFER_HOST_FILL_BATCH_LAYER`、ahead 批 `NINFER_HOST_FILL_BATCH_AHEAD`）。4K 同 args、`NINFER_HOST_FILL_TRACE=1`。**发现 1（决定性）**：`[host-fill-io]` 的 `cum ms` 恒等于逐次 `ms` 之和（285 次 Σ1622 vs cum1621；95 次 Σ1417 vs 1417；Σ1503 vs 1504；Σ1424 vs 1424）⇒ **填充管线零空转**，批次化只能削每次的固定成本，削不动带宽。**发现 2**：单次速率随批大小饱和——82–110 MB 15.2–17.0、215 MB 19.26、240 MB 19.76、305 MB 16.2/17.1、381 MB 18.0、437 MB 17.9 ⇒ ≥250 MB 后封顶 18–19.8 GB/s，与微基准「并发 H2D 20.15、纯 readfile 26.0 GB/s」一致。**发现 3**：285 次 create/join → 8 lane 常驻后冷场次读时间 1622 → 1417–1452 ms（−12 %），但热场次原臂本来就只有 1500 ms。**交错 A/B（同机同 exe、4 轮 × 3 臂顺序轮换、均整 23,453.2 MB、`--print-token-ids` 每次 `760`）**：A 原样 11.09（冷启）/15.68/15.68/15.61；B 本臂 14.50/15.15/15.36/15.63；C 全批 14.97/15.35/15.54/15.64（GB/s）⇒ 稳态三臂收敛 15.6–15.7，`elapsed` 全 2.6 s，`layout` 13.25–13.55 ms、`front` 10.29–10.52 ms 三臂同值，`[ctl] host tier grant=` 17,275–18,443 MiB 无系统差。**负向臂**：(a) 全批（demand 也合成 437 MB 一次，`BATCH_LAYER=1`）——单次 17.9 GB/s，但 upload 的 `front` 被排队推后，端到端 15.35–15.64 与 A 打平，这是「批得越大单次越快、端到端不变」的直接证据；(b) `POOL=0` 每调用建 8 线程——15.36–15.68，与常驻无差；(c) `THREADS` 12/16、`DEPTH=64`、`NINFER_UPLOAD_ONE_DRAIN` 全在 ±3 % 内。**挡在哪**：① 每 pass 必须搬 23,453.2 MB（P10 已证 fill 集 ≡ upload 集，25,836 键/144 bank/48 层），② fill 与 H2D 共用同一条宿主带宽腿（P7e；nsys kernel↔H2D 重叠 0.00 ms），③ 单 producer 线程串行所有 fill（`HostExpertResidency::fill_worker_loop` → `fill_parallel`），读机制 `fill_entries_deep`（`src/artifact/file_io.cpp:538` `begin_lane_read`，per-lane 队列每次调用重建）在并发 H2D 下只到 18–20 GB/s。**剩余差距**：1500 ms → 1144 ms（20.5 GB/s）= 356 ms；要吃得下就得让 fill 拿到微基准 100 % 的并发上限，而引擎内每次实测都落在 15–17.5。**正确性**：4K `The`=760 3/3（末版 exe 的 12 次 A/B 每跑 `generated ids` 末尾皆 760）；24-id 门禁逐位 3/3 PASS（末版 exe，`cum` 16.33/17.76/17.50 GB/s；另 `BATCH_LAYER=1` batched 路径 1 次 PASS）；`stale_publishes` 全 pass 未打印（=0）。**代码留档未提交**：`H:\dshworkfiles\p16-fill-batch.patch`（工作树同时含并行 P17 的改动，故不做混合提交） |

## 12. 建议的下一步

> **P3m 已试（见 §11）**：跨层计划上传在 4K 中性（4.7 s/865，基线 4.6–4.8）。它证明了“把 L+1 的字节排到 L+1 的 attention+router 下面”这条路是通的（front/wait 21.4/10.6 vs 22.6/10.8），但预测集是 2.4× 的并集，字节成本抵消了重叠收益。要让这条腿真正出收益，需要把计划集压到接近需求集（例如只排“池里没有且 router 置信度高”的专家），或者把它接到 §12.1 的快速上传路径上——两者合起来才有意义。

> **P3r 修正（见 §11）**：§12.1 原把"upload front 7.2 GB/s"当成主收益，是**把 MoE 发射算进了上传**。P3r 拆开后：上传 15.7 ms/层 ≈16.2 GB/s（已接近 23 GB/s 上限），front 剩下的 17.5 ms 是 `issue_hook_`（MoE routed-swiglu 发射）。所以"把生产路径 upload 改成环 feed 形状"的剩余空间只有 ≈5 ms/层（全场 0.24 s），**不能**作为达成 1.5 s 的主路径；主路径变成 P3t（压 MoE 发射）与 P3u（压 routing/ids）。

1. **P3i（降级为"剩余 ≈0.24 s"，见 P3r/P3s）**：把生产路径的 upload front 从 15.7 ms 按环 feed 的 23 GB/s 压到 ~11 ms —— 同一份数据，环路径用"每专家一个 job + 8–16 worker + 泵线程连续排队"搬，生产路径按 turn 串行 stage+DMA。注意 P3i 的第一版做法（把多个 turn 合并成一次 `CopyPool` 屏障）已实测中性（5.8 s/703.9），因为队列里通常只有 1 个 turn；真正的写法是把 `upload_one` 的分片/槽位解析换成**每专家一个 artifact 直读 job**，再由泵连续发，不经过 turn 屏障。先做 P3t/P3u。
2. **P3t（新，主收益候选，≈0.4 s 起，见 §11）**：填腿与上传腿搬的是同一份 254 MB —— artifact 读进 pageable arena（18.3 ms，13.9 GB/s），再从 arena memcpy 进 pinned slab（上传腿 16.6 ms）。让 fill 直接落进上传 slab（目的地从 `HostExpertResidency` 的 arena 换成 slab，slab 所有权与地址契约同步改），上传腿只剩 H2D ≈11 ms ⇒ 前端 34.9→29 ms/层；再叠加 P3k 的 pinned 前缀直连 DMA。注意 `issue_hook_`/`ring_publish` 实测 0.000/0.001 ms，**MoE 发射不是成本**，别再往 CUDA Graph 上找。
3. **P3u（新，≈0.5 s）**：`route_ids` 里除 `ensure` 外的 15.2 ms/层（routing GEMM + ids 回读 + `set_resident_experts`）。ids 回读是 H2D/D2H 的同步点，可用分层双缓冲 + 事件把它藏到上一层的 GPU 时间里。
4. **P3j/P3j'**：环路径的 `wait_async()` 不能留在层线程上（33 ms/层，唯一串行点）。直接 DMA 腿（P3j）在本机不成立（tier 不发布 device alias，见 §11），所以只剩"把 join 换成事件 + 生产路径的上传与 GEMM 重叠"这一条：让 L+1 的 upload 在 L 的 GEMM 入队之后就发，消费者只等事件，不要 join 泵。
5. R1 定稿：池静态前缀 + decode 的池/环分工（startup 预载 15.2 GB 的代价要先量）。
6. P2.2 / P2.3 合并 job 与批量领取。
7. **补证据**：纯 kernel 时间（nsys/CUPTI）——当前 `[df] chunk gpu` 含主机停顿，无法判定 GPU 忙时下界；没有它就无法把"1.5 s 还需要压多少 GPU"算实。

## 12.1 Strata feed 机制 ↔ NInfer 现状对照（P3r 复核）

| Strata 做的是什么 | 源码位置 | NInfer 对应 | 差距 |
|---|---|---|---|
| 层/块计划：`stream_all` 按层序 + 层内专家 id 遍历本 chunk 的**非驻留**专家，生成平坦 `std::vector<StreamEntry>{l,e,blob,job}` | `engine/src/prefill/prefill.cpp:4625-4953` | `ExpertCache::pick_upload_turn`（`expert_cache.cpp:5436`）按 `required` 键序、16 键/turn 打包 | 等价；NInfer 多一层 turn 结构 |
| 谁定址：拷贝目的地是**环槽**（`k % ring`），与专家最终池位无关 | 同上 `stage_dev[sl]` | 目的地是 **pool 槽地址**，由 pick 时 `slot_of` 冻结 | **本质差异**：NInfer 的早发会因层间 rebase 失效（P3n/P3q 的根因） |
| 拷贝在哪条流：独立 `m.copy` 非阻塞流，issuer 线程按序发 `cudaMemcpyAsync(H2D)`，槽位复用靠 `cudaStreamWaitEvent(m.copy, used[sl])` | `prefill.cpp:4830-4916` | 独立 `copy_stream`（`expert_cache.cpp` `[copy]` 行）+ `CopyPool` worker 做 arena→pinned slab 的主机 memcpy | 形状已一致；NInfer 多一次主机 memcpy 中转 |
| 与 GEMM 如何重叠：消费流 `cudaStreamWaitEvent(m.cs, copied[slot])` 后立刻排 GEMM；GEMM 按 MMQ 组分批等事件 | `prefill.cpp:4928-4941` | `wait_for_progress` 把 `turn_event` 插到计算流；`issue_hook_` 逐 run 发 GEMM | 形状已一致（P1-C 就是这么设计的） |
| barrier 粒度：主机**不等** DMA，只等每槽 event；`give_back` 让 issuer 继续填 | `prefill.cpp:4942` | 每 run 一次 `fill_barrier_front` + 每 turn `StageBlock` promise；`fill_barrier` 实测 4 µs | 已接近；真实的串行点是 MoE 发射（见 P3r） |
| stager：多线程 host 拷贝进 kRing pinned 环，`claim` 用 gen 标记防止跨层抢 job | `prefill.cpp:1126-1320` | preparer 线程 + `StageBlock` + `stat_stale_publishes` 校验 | 已实现且有校验 |

**一句话**：生产路径的 feed 形状已经是 Strata 形状（独立 copy 流 + 事件门控 + 深环），上传腿实测 15.3–16.2 GB/s（天花板 23 GB/s，差距 0.24 s）；但每层真正付的是**两次 host 复制**（artifact→arena 18.3 ms + arena→slab 16.6 ms）和逐层 host 编排（routing/ids 15.2 ms、ensure 相位 6 ms）。剩下的 1.2 s 缺口在这两处，不在 MoE 发射（实测 0.000 ms），也不在 feed 的重叠设计。

## 13. 截止结论：目标账与口径（2026-12-05）

### 13.1 已走到的位置

| 项 | 值 | 备注 |
|---|---|---|
| 4K prefill（4052 token） | **2.2 s / 1.86k tok/s**（噪声带 1.62–1.91k，±8 %） | 起点 5.7 s / 708 ⇒ **2.6×** |
| 24-id 门禁 | **逐位 PASS**（干净 HEAD 复验 `base_g24`） | `760 1156 369 9859 … 364 328 895` |
| wall | 8.4–8.8 s（含 `engine ready` 4.2 s） | P3w′ 预热线程已省 1.67 s |

### 13.2 不可压缩的两个量（全部实测）

1. **每 pass 必须搬 23,453.2 MB 专家字节**：`required_` = 25,836 键 / 144 bank / 48 层，**538 专家/层**（= 每层 1536 个 bank·专家槽的 35 %），每键 0.45–0.88 MB（权重已是 ~4-bit 打包，没有再降字节的余量）。fill 集 ≡ upload 集（P10）。
2. **填充腿 14.5–17.2 GB/s**（干净 HEAD 复验：`cum bytes=23453.2 MB / 1696 ms / 14.50 GB/s`；热场次 1,500–1,475 ms / 15.6–17.2）。微基准：页缓存→pinned 纯读 32–34 GB/s、**叠加并发 H2D 后 20.15**、引擎内单次 ≥250 MB 封顶 18–19.8。

GPU 侧：内核并集 **824.7 ms**、H2D **826.7 ms**、**overlap 0.0 ms**（union 1651.4 精确可加；`nsys` 复采三次一致）。

### 13.3 到 3500 需要同时成立的两件事

`4052 / 3500 = 1.157 s`。在「填充与内核串行」的现状下，墙 = 填充 + 内核：

| host 填充 | 读 23.45 GB | + 内核 0.83 s（串行） | 若 overlap 完全成立 |
|---|---|---|---|
| 14.5–17.2（现状） | 1.36–1.62 s | **2.2–2.4 s** | 1.62 s ⇒ 2.5k |
| 20.5（fill 避开 H2D 在飞窗口的上界） | 1.14 s | 1.97 s ⇒ 2.06k | **1.14 s ⇒ 3.5k** |

⇒ 目标需要 **(a) 填充 ≥20.3 GB/s 且 (b) overlap ≥0.8 s**，缺一不可。

### 13.4 两条腿的剩余空间（都已量到上界，且各自被否证一次以上）

- **重叠（上界 −623 ms/整 pass −825 ms）**：P11 证明串行是**宿主按层同步**（142 次 `cudaEventSynchronize` / 982 ms 落在 `prefill.post_mixer`，其中 ≈203 ms GPU 全空）；P12 证明「L 的 GEMM 期间发 L+1」失败于计划集命中率 0.23–0.41 与 `set_resident_experts` 每层 compact（`stale_publishes` 14,207）；P15/P17 证明层内分段失败于**turn 边界的 `wait_for_progress`**（DMA 被挡在上一段 GEMM 之后，9,666 个 event 只有 1 次跨类重叠）与 **short-prompt 缺陷**（ledger 279：one-drain 下 24-id 全 0）。P17 顺手修好了 `launch_routed_swiglu_reduce` 的 defer 缺陷（根因：`slice` 被固定成 `min(hidden,512)` 而 down 的 contrib stride 也是 512 ⇒ 每个 `d0` 窗口重读行首；修法 `slice = stride`，单层 `bad=0/140800 max|d|=0` 逐位，补丁 `H:\dshworkfiles\p17-reduce-fix-segments.patch`）——这是继续做重叠的**前置条件之一**，但短提示缺陷未修，defer 臂仍不能过门禁。
- **填充（上界 −356 ms）**：P16 证明填充管线**零空转**（`cum ms` ≡ Σ 单次 `ms`），批次化/常热线程池只能削固定成本（冷场次 −12 %、热场次 0）；带宽上界被「fill 与 upload 共用同一条宿主腿」压住。唯一有理论空间的方向是让 fill 完全避开 upload 在飞窗口（跨层错峰），收益上界 356 ms。

### 13.5 结论与目标口径

- **现实可达：≈1.95 s / 2.06–2.08k tok/s**（填充拿到 20.5 GB/s，重叠保持 0）。这需要一次「fill 与 upload 跨层错峰」的执行层改动。
- **3500（1.157 s）在本机本 prompt 上不可达**，除非改变算术：(a) 每层实际路由到的专家数下降（= 改模型/改 top-k，语义变更）；(b) VRAM 能常驻 ≥23.45 GB 工作集（4090 只有 24 GB，装不下权重 + KV）；(c) 换更宽的 host→VRAM 通道。Strata 的 1.61 s 同样吃掉这条：它的 pass 内 H2D 也是约 1.2 s，只是与 1.065 s 内核叠得比我们好。
- 建议把 v13 收官口径改为 **≤2.0 s（≥2.06k）**，并把「3500」移到独立立项（前置条件是降低每层有效字节，而不是继续压带宽/重叠）。
- 存档（未提交，均为可 `git apply` 的完整补丁）：`H:\dshworkfiles\p15-seg-issue-v2.patch`、`p16-host_expert_residency.patch`、`p17-reduce-fix-segments.patch`；P17 的 reduce 修复独立可摘（`ggml_experts.cu` 的 `slice = stride` + `contrib_stride` 字段）。

### 13.6 P18（已落地）：装载期预热 + 整负载 tier —— 第一遍 2.9 s / 第二遍 1.31 s

§13.5 的「填充满 → 重叠」两件套在这里换了一条腿：**不优化填，而是让填不在 prefill 里发生**。

- 机制（`src/runtime/engine/model_instance.cpp`，`NINFER_HOST_PRELOAD=1`）：tier 按 payload 定尺寸（`routed_ask = host_want`，32 018 MiB ⇒ 49 021 座），构造后立刻把每个 bank 的非常驻专家全部装进 RAM（`ensure()` 并行填 + `uploads_settled()` 释放计数租约），`[preheat] tier fill: 49024 rows / 28032 MiB / 144 banks / 4.5–5.1 s (5.9–6.5 GB/s)`。**不要** `close_for_ring()`：关闸后 miss 不可填，会退回 artifact 读（实测 `src_ssd=5808.6 MB / ondemand=10772` vs 开闸 `60.6 MB / 107`）。容量够时「不淘汰」是容量属性，不是 flag。
- 4K 两遍（harness `NINFER_CLI_REPEAT`，`H:\dshworkfiles\warm\*.err`）：

| 臂 | 第一遍 | 第二遍 |
|---|---|---|
| 默认 18.2 GB tier（无 preheat） | 4.49 s（fill 6.37 GB/s） | 2 051 ms / 1 975 tok/s（fill 18 013 MB） |
| 26 GB tier（无 preheat） | 4.49 s | 1 695 ms / 2 390（fill 2 678 MB） |
| 33 GB tier（无 preheat） | 4.45 s | 1 328 ms / 3 051（fill≈0） |
| **preheat 32 GB（本臂）** | **2.91–2.93 s** | **1 311–1 435 ms / 2.82–3.05k** |

- 第一遍剩下的 1.6 s **不是 fill**（`[split] upload front` 26.99 ms/层 vs 第二遍 1.16 ms/层），一格来自 VRAM 池：第二遍继承上一遍的 ~14.8 GB 常驻专家，只需补 ≈8.6 GB H2D；第一遍要把 23.45 GB 全推过去。所以「第一请求也快」的下一步不是填，而是**把设备池在装载期预热到工作集的第一窗口**，或把 H2D 流水从 ≈11 GB/s 提到 20+ GB/s（见 §13.3 的 (a)）。
- 正确性：24-id 门禁在 `NINFER_HOST_PRELOAD=1` 下逐位 PASS（`760 1156 369 9859 … 364 328 895`）。
- 代价：+32 GB 常驻 RAM（本机 63.8 GB ⇒ `free=48751 MiB` 仍成立），装载期 +4.5–5 s（页缓存被挤掉，冷读 5.9 GB/s）。这是 Strata 把 ~10 s 装载放在计时窗外的同一条换算。

### 13.7 第一遍 2.9 s 的 nsys 分解（预热之后）

`--trace=cuda` 单次 4K prefill（`H:\dshworkfiles\prof\p18_preheat.nsys-rep`，查询脚本 `q.py`/`q2.py`）：

| 量 | 值 |
|---|---|
| kernel | 6 147 次 / **1 000 ms** |
| H2D | 2 332 次 / **933 ms** ≈ 23.45 GB / 933 ms = **25.5 GB/s**（已在机器上限） |
| kernel∪memcpy 并集（prefill 尾窗口） | 1 758 ms |
| 两者之和 | 1 933 ms ⇒ **重叠仅 ≈175 ms** |
| 窗口内 >20 ms 空转 | 273 ms（另有 451 ms 在 prefill 起跑前） |

⇒ 2.9 s = H2D 0.93 + kernel 1.00 + 逐层等待/空转 ≈1.1（`[split] upload front` 26.99 ms/层，第二遍只有 1.16 ms/层）。**DMA 本身不再有余量，余量全在「H2D 与 GEMM 串行」。** 若重叠成立，第一遍 ≈1.05–1.15 s。

- `NINFER_UPLOAD_HOST_WAIT=0` 无收益（1.54k vs 1.58k）：这条 gate 不是当前的串行点。
- 逐层依赖是真串行：L 的 MoE GEMM 必须等 L 的 254 MB 落地，而 L 的路由要到 L 的 attention+router 之后才知道 ⇒ 跨层重叠需要**预测**（P3m 实测 2.4× 字节，不成立）或**段内重叠**（P15 的 bank 段流水 + `ONE_DRAIN` 发布路径，代价 −9.2%，补丁 `H:\dshworkfiles\p15-seg-issue-v2.patch`）。
- 因此剩下的 1.7–1.8 s 缺口只有一条路：把每层的 3 段（gate/up/down，各 ≈85 MB）做成 2 级流水 —— 段 i 的 GEMM 与段 i+1 的 H2D 同时跑。段内重叠的上界是 H2D 的 2/3（≈0.62 s），正好够 2.9 → ≈2.3 s；要到 1.157 s 还需要跨层重叠成立。

### 13.8 收尾：默认开关、稳态口径与硬件算术（V13-AU，2026-12-05）

- **默认开启预热（代码）**：`src/runtime/engine/model_instance.cpp` 的 `preload_mode` 改为缺省 on（`NINFER_HOST_PRELOAD=0` 退回懒加载），于是 tier 缺省按 payload 定尺寸（`32018 MiB` / 49,021 座 / 144 bank），装载期一次装满并 `lock_remaining_in_ram()`。装载期日志：`[preheat] tier fill: 49024 rows, 49021 addressable, 28032 MiB, 144 banks, 4.51 s (6.52 GB/s), locked 0 MiB`。
- **默认实测（本机，4052-token prompt，无任何额外开关）**：24-id 门禁逐位 PASS；第一遍 prefill **2.61 s / 1.55k**；第二遍（同 prompt，harness 临时加 `NINFER_CLI_REPEAT`，已回退）**1.45 s / 2.79k**（历史最好 1.31 s，噪声带 1.31–1.45）。`[ctl] host tier: mode=pinned … payload=32018 MiB … pool=14829 MiB | grant=32018 MiB`。
- **第二遍为什么是 1.3–1.45 s（实测，不是推断）**：两遍 prefill 的 nsys 时间线（`H:\dshworkfiles\prof\p19_two_pass.nsys-rep`）H2D 总量 **31.06 GB / 3,615 次**；第一遍 23.45 GB（与单遍一致）⇒ **第二遍只有 ≈7.6 GB** = 23.45 − ≈15.9 GB（上一遍仍留在 14.8 GB VRAM 池里的工作集）。故第二遍 = kernel ≈0.95–1.0 s + 7.6 GB ÷ 25.5 GB/s ≈ 0.30 s，几乎仍是串行相加。
- **稳态稳定性**：宿主 tier 容量（32,018 MiB）≥ payload ⇒ **永不驱逐**，任何 prompt 都命中，这是与 prompt 无关的真收益。VRAM 池（14.8 GB）装不下 23.45 GB 工作集 ⇒ **每遍必然churn ≈7.6 GB**。同 prompt 连跑：路由逐位可复现（P10：25,836 键两次 100% 相同）+ 淘汰顺序确定 ⇒ 1.3–1.45 s 可复现；**换 prompt**：上一遍留存的 15.9 GB 对新 prompt 基本无用 ⇒ H2D 回到 ≈23.45 GB ⇒ **≈2.6–2.9 s**（即预热后第一遍的数字，互为佐证）。
- **硬件算术（本轮实测口径）**：DDR5-6400 2×32 GB（理论 102.4 GB/s；实测 fill 读 16.4 GB/s、fill+PCIe 读并发合计 20.15 GB/s）、PCIe 4.0 ×16（理论 32 GB/s，实测 H2D **25.5 GB/s**）、SSD 5–7.3 GB/s。每 pass 的串行相加：H2D 23.45 GB ÷ 25.5 = **0.92 s** + kernel **1.00 s** + 首层/尾部 —— 三者互不重叠时 2.6–2.9 s 就是这台机器的算术结果；重叠上界受“L 的 GEMM 必须等 L 的 254 MB 落地”限制，跨层需预测（P3m 否证），段内需 `ONE_DRAIN` 发布（P15 否证，−9.2%）。
- **结论（收尾口径）**：3500 tok/s = 1.157 s 在本机不可达（需 fill ≥20.3 GB/s 且 overlap ≥0.8 s）。v13 收在：冷请求 **2.6–2.9 s / 1.5–1.6k tok/s**、同 prompt 重复请求 **1.3–1.45 s / 2.8–3.05k tok/s**；装载期多付 ≈4.5 s 读 + 28 GiB 常驻 RAM。3500 tok/s 应独立立项（改算术：降精度/降字节/换 PCIe 5 或更大 VRAM）。
- **勘误**：§13.7 末条把“段内 2 级流水”列为下一步是错的，P15（`H:\dshworkfiles\p15-seg-issue-v2.patch`）已实测：每层只有 3 段（per-bank），逐段发布必须 `NINFER_UPLOAD_ONE_DRAIN`（−9.2%），且短 prompt 下门禁写错（P17 的 defer 臂 bisect 到它）；结论仍是 P5c′“逐批放行只重叠等待、重叠不了字节”。

### 13.9 默认集（V13-AV）：三个开关一起才是 2.6 s，任何一个单独都不够

- **升为默认的三项**：`NINFER_HOST_PRELOAD`（§13.8，装载期预热，tier = payload 32,018 MiB）、`NINFER_EXPERT_LAYER_WINDOW`（座位窗口，`src/core/expert_cache.cpp` 的 `layer_window = true` 与 `src/models/qwen3_5/execution/expert_stream.cpp` 的 `window_on`，`=0` 退回静态等分）、`NINFER_BUDGET_EXPERT_MB`（`src/core/memory_budget.h` 的 `pinned_pool` 缺省 15,000 MiB，`split.decided_by` 报 `default 15000 MiB`；小的设备仍走短命规则让位）。
- **隔离表（4052-token prompt，同一二进制，只动开关）**：

| 配置 | prefill | 说明 |
|---|---|---|
| 全默认（本轮之前） | **306 s / 13.2 tok/s** | 无窗口、池按曲线 16,499 MiB ⇒ 掉进 CPU 半 |
| 只开窗口 | 13.5 s / 300 tok/s | 仍不够 |
| 只开窗口 + TURNS=8/STAGE=1 | 13.0 s / 311 tok/s | turns/stage 在这一版已不是关键 |
| 窗口 + 池 15,000 MiB | **2.6 s / 1.54k** | 关键的一对 |
| **升为默认后（零 env）** | **2.5–2.70 s / 1.50–1.60k** | 池 14,829 MiB、窗口开、预热 4.5 s |
| 同上，第二遍（同 prompt） | **1.36–1.45 s / 2.79–2.97k** | 7.6 GB 残余 H2D（§13.8） |

- **为什么会这样**：窗口把每层的驻留集从“整层需求 137–245 键/bank”压到池子能覆盖的形状；而没有窗口时静态等分必须一次容纳整层，池再大也不行（16,499 MiB 反而更差），于是 miss 落到 CPU 半边。池 16,499 与 14,829 的差别是同一条曲线上的两个点，窗口只在后者上稳定。
- **decode 的代价（小样本）**：24-token 门禁上 `decode speed` 10.0 tok/s（窗口开）vs 11.4（窗口关），差在噪声带内但方向一致；decode 目标（≥100 tok/s）是独立立项，本轮不追。
- **验收（零 env，纯净二进制）**：24-id 门禁逐位 `760 1156 369 9859 … 364 328 895`；4K 第一遍 2.5–2.70 s、第二遍 1.36–1.45 s；`[budget][split] … pool=15000 MiB by=default 15000 MiB`；`[ctl] host tier: mode=pinned … payload=32018 MiB … pool=14829 MiB`；`[preheat] tier fill: 49024 rows … 28032 MiB … 4.51–4.57 s (6.43–6.52 GB/s)`。
- **回退**：`NINFER_HOST_PRELOAD=0`（懒加载）、`NINFER_EXPERT_LAYER_WINDOW=0`（静态等分）、`NINFER_BUDGET_EXPERT_MB=<MiB>`（指回曲线）。
