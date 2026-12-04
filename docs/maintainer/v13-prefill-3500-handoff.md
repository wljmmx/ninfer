# v13 交接：prefill 3500 tok/s 的差距分解与改造计划（对象环 / 传输 / 内存）

> 结论先行：现在 4K prefill 是 **370–446 tok/s（开环）/ 804.6 tok/s（不开环）**，目标 **3500 tok/s = 1.158 s 墙钟**。
> 3500 只可能来自"**26.9 GB 全部从 RAM 起、以 ≥23 GB/s 进环、并与 ~1.15 s 的内核完全重叠**"；
> 三个条件里我们目前一个都没满足，且第一个被本机的权限/权限外的驻留机制卡住。
> 本文件把 Strata 源码与本项目的每处差异、证据、改造落点（文件/函数）和验收口径逐条写清。

---

## 0. 当前事实（本机实测，2026-12-04）

| 项 | 数值 | 出处 |
|---|---|---|
| 4K prefill（RING2=1，21 GiB pin，4 stage 线程） | 370–446 tok/s | `[ring2] feed` + `summary` |
| 4K prefill（不开环） | 804.6 tok/s | 上一轮 `g_ring3` 同命令去 RING2 |
| 补集驻留 | 49,024 / 49,024 行，`artifact=0` | `[ring2] tier fill` |
| 环 | 1,728.3 MiB，2 层，918–1,159 行/层 | `[ring2] vram ring` |
| 每 bank 的池座位 | gate/up **206**，down **103**（144/144 ≠ 171） | `[ring2] ring start row` |
| feed 速率（小层 / 大层） | 11.4–12.7 GB/s / 冷页时 0.8–3 GB/s | `[ring2] feed` |
| 单层墙钟 | 33–59 ms（918/1021 行层）；L28–37（863 MiB）300–528 ms | 48 层分布 |
| stage memcpy（4 线程合计） | 127–218 ms/层 | `stage_memcpy_ms` |
| dma_wait | 0.3–0.6 ms/层 | `dma_wait_ms` |
| 内核合计（台账 289，同 artifact） | 1,605 ms / 4K | `docs/maintainer/v12` |
| 本机权限 | 无 `SeLockMemoryPrivilege`；`SeIncreaseWorkingSetPrivilege` Disabled；Administrators deny-only | `whoami /priv` |
| 页冷证据 | 同一批 slot 连读 `1.49 GB/s → 26.96 GB/s` | 子进程探针 |

墙钟账（4K）：`48 × max(feed, kernel) + 冷页额外`。按实测，开环的 9.1 s 里约 5–6 s 是 L28–37 的冷页，1.7–2.0 s 是其余层的 feed。

---

## 1. Strata 的 prefill 传输/内存实现（逐条，含源码位置）

| # | 机制 | Strata 做法 | 源码 |
|---|---|---|---|
| S1 | 主机副本 | `VirtualAlloc` 一整块；可选大页；先整块 `cudaHostRegister(Portable)`，被拒则**按层边界切片**逐段注册，到第一个失败停 | `engine/src/core/pinned.cu:1090-1140` |
| S2 | 未注册剩余 | 调 `platform::lock_resident()` 把剩余 range 锁进工作集；大页分支直接"不会被换出" | 同上 `1146-1160` |
| S3 | 流式量 | 补集 341/bank × 3 × 48 = 26.9 GB | `share_rules.hpp:58` |
| S4 | stage 线程 | 2–4 个 `strata-stage` 线程，`kRing=16` 块 pinned 缓冲，每块一个 expert blob（~1.74 MB），普通 `memcpy` | `prefill.cpp:1126-1250` |
| S5 | 作业领取 | `head` 是 `gen<<32|n<<16|next` 的 CAS；一次领 `batch`（≤32，≤kRing）个 job；`ready[]` 每 job 一个就绪位 | 同上 `1205-1245` |
| S6 | 缓冲回收 | job i 复用 buffer `i%kRing` 前等 `issued > i-kRing`（DMA 水位）与 `ready[i-kRing]` | 同上 `1218-1233` |
| S7 | 发起线程 | 只做 `wait(j)` → `cudaMemcpyAsync` → `issued_one(j)`（记 `dma_done[j%kRing]`） | 同上 `1265-1290` |
| S8 | 跳过未用 | `skip(j)`（路由没用到的 expert 不读）、`pass(j)`（推进水位，避免被跳过项卡住） | 同上 `1250-1275` |
| S9 | 提前量 | chunk 开头按层序把"全部非驻留"排完，压在注意力半段下；在飞 96–512 blob | `prefill.cpp:356-358/873/4917` |
| S10 | 同步 | 每条 copy stream；每个 group/batch 只 wait 一次 | `prefill.cpp:5819/7122` |
| S11 | 缺失判定 | 主机侧驻留镜像表，**无 D2H** | `prefill.cpp:4692-4694` |
| S12 | 速率基准 | 24.1 GB/s = `cudaMallocHost` 源、256 MiB × 4 bursts、取最快 | `generate.cpp:2915-2965` |
| S13 | 层时间预算 | 1.74 MB/blob、~70 µs；594 MB/层 ÷ 24 GB/s ≈ 25 ms | 由 S4/S12 推出 |

**关键点：S12 的 24.1 GB/s 是"pinned 源、大 burst"；S4 的 pageable 那一档靠"后台线程 + 深环 + 大 blob"才到 19 GB/s。两者都不是"pageable 源、600 KB、单线程"能做到的。**

---

## 2. 本项目现状与差异（逐条）

| # | 项 | 我们 | Strata | 差异性质 | 影响（实测） |
|---|---|---|---|---|---|
| D1 | 主机副本布局 | 按 **stride 分类主序**（gate/up 一段、down 一段），槽位 128 KiB 对齐 | 按层 | **结构性**：层的 slot 分散在 3 个类里，无法用一段字节前缀覆盖整层 | 30% pin 时大层整层落冷区 → 213–278 ms |
| D2 | pin 覆盖 | `cudaHostRegister` 字节前缀（21 GiB = 64%） | 按层切片 + 剩余 lock_resident | 切分粒度不同 + 缺 S2 | L28–37 冷页 300–528 ms |
| D3 | 剩余驻留 | 无（`VirtualLock` 实测 0 MiB，非提权被拒） | `lock_resident` | **环境受限**：本机必须提权，或只靠 cudaHostRegister | 同上 |
| D4 | 大页 | 4 KiB 页 | 可选大页 | 环境受限（无 SeLockMemoryPrivilege） | 同上 |
| D5 | stage 线程 | 4 线程、16 深、**每 job 600 KB**、`std::memcpy` | 2–4 线程、16 深、每 job **1.74 MB** | blob 粒度 3× | 单线程 3 GB/s vs 其 ~25 GB/s |
| D6 | 作业批量领取 | 每 job 一次 atomic/条件变量 | `batch ≤32` 一次 CAS | 调度开销 | 未单独量；与 D5 同源 |
| D7 | 就绪/水位 | 每 job 一个 `ready`（有），无 `issued` 水位 | `issued` 水位 + `pass` | 缺"跳过项推进" | 层尾小层（39–60 行）无影响，大层可能空等 |
| D8 | 未用专家 | 补集全喂（静态），不判"会不会用到" | `skip` 跳过未用 | 设计差异（静态 vs 需求驱动） | 我们字节多、但免 D2H；可保留 |
| D9 | 提交时机 | 每层在计算前同步喂本层 | chunk 开头按层序排完，压在注意力下 | **调度** | feed 进墙钟：33–59 ms/层 |
| D10 | L+1 重叠 | 试过（每层 armed event），无收益 | S9 的提前量 | 依赖 D1/D2 先修 | 411.8/422 vs 300–446，噪声内 |
| D11 | 地址表 | 每层主机建表 + 4 KiB H2D | 主机镜像表，无发布 | 次要 | 每层 ~0.1 ms |
| D12 | 缺失判定 | 主机侧已知（静态补集） | 主机镜像表 | 无差异 | — |
| D13 | group 边界 wait | 每层一次 | 每 16–32 专家一次 | 次要 | 层内 2–3 次 vs 1 次 |

**最重要三条：D1（布局让按层 pin 不可能用一段前缀）、D2/D3（冷页没解，且本机没有大页/工作集锁）、D5（blob 600 KB × 单线程 3 GB/s）。这三条不修，D9/D10 的重叠无收益——实测已证明。**

---

## 3. 墙钟目标与预算（3500 tok/s）

4052 token / 3500 = **1.158 s**。

| 组成 | 目标 | 依据 |
|---|---|---|
| 内核（MoE + 其它） | ≤1.05–1.15 s | 台账 289 为 1.605 s；Strata 同 artifact ≤1.05 s |
| feed（26.9 GB） | ≤1.15 s → **23.4 GB/s** | 与内核重叠后墙钟 = max(feed, kernel) |
| 主机侧放置/发布 | ≤50 ms | 静态补集 + 设备侧寻址 |
| 冷页惩罚 | 0 | 必须全覆盖驻留 |

可行区间：feed 20 GB/s → 1.35 s（≈3.0k）；23.4 GB/s → 1.15 s（≈3.5k，需内核同时 ≤1.15 s）。

---

## 4. 改造计划（按依赖排序，逐项可验收）

### Phase 0：环境与基线（0.5 天）
- **P0.1** 以**管理员**身份跑一次基准（`SeLockMemoryPrivilege` 与工作集锁只有提权可用）。落点：运行方式，不改代码。
  验收：`[host] working-set lock: N MiB of 10894 MiB` 中 N>0；若 N≈10894，则 D2/D3 直接解决。
- **P0.2** 不提权时量 `cudaHostRegister` 上限：`NINFER_HOST_PIN_GIB=22/24/26` 各一次。
  落点：`src/runtime/engine/model_instance.cpp:allocate_pinned_prefix_host_arena`（已有的阶梯注册会打印实际字节）。
  验收：得到"本机不提权可锁 X GiB"的确定值。

### Phase 1：按层覆盖的驻留（D1/D2，1–2 天）
- **P1.1** 注册改为**按层 slot 区间多段注册**（不动布局）：
  - 落点 `src/models/qwen3_5/execution/host_expert_residency.h`：新增 `register_layers(upto_layer)`，用 `slot_offset_[slot]` 求每层在每类的连续 run（`[start,end)`），逐段 `cudaHostRegister(Portable)`，失败即停；打印 `registered=N GiB / layers=K`。
  - 落点 `src/runtime/engine/model_instance.cpp`：填充完成后调用；替换现在"字节前缀"路径（`NINFER_HOST_PIN_GIB` 保留为字节上限）。
  - 验收：L0–L(K-1) 的 feed 单层 ≤35 ms，且 L(K) 起出现冷页台阶（证明覆盖到层边界）。
- **P1.2**（可选，若能提权）把未覆盖尾部交给 `lock_remaining_in_ram()`（已实现，`b18eb1e97`）。
  验收：`working-set lock` 打印 >8 GiB 时，全部 48 层无冷页台阶。

### Phase 2：让 feed 速率到 20+ GB/s（D5/D6，2–3 天）
- **P2.1** blob 粒度：把每 job 从"1 个 (bank,expert) 600 KB"改成"**同 bank 连续 k 个 expert**"（k=2–4，受 slab 与半区容量约束），job 数 1023 → 256–512；`RingStager` 的 `drain` 里循环 memcpy 到同一 slab 的连续偏移，DMA 仍是一次。
  - 落点 `src/core/expert_cache.cpp`：`Impl::RingStager::drain()`（memcpy 段）与 `ring_feed_layer` 的 job 投递。
  - 验收：`stage_memcpy_ms` 总量不变或下降、单层 ≤30 ms、`[ring2] feed` ≥18 GB/s。
- **P2.2** 作业批量领取：仿 S5 的 `batch`（一次领 4–8 个），减少条件变量与原子往返。
  - 落点 同上 `RingStager::next_job()`。
  - 验收：4 线程时 `stage_memcpy_ms / 层` 与 P2.1 同量级，`top` 中 stage 线程不空转。
- **P2.3**（若 P1 到位后仍缺）把 `NINFER_RING_STAGE_THREADS` 上限从 4 提到 8，并复测。
  落点 `expert_cache.cpp` 的钳位。

### Phase 3：重叠（D9/D10，1 天）
- **P3.1** L+1 提前一层 + 每层 armed event（已实现过一次，`ring_ready_armed`，因 feed≈layer 无收益而回退）。
  - 落点 `src/core/expert_cache.cpp:ring_feed_layer/ring_wait_ready`、`src/models/qwen3_5/execution/expert_stream.cpp` 的调用点。
  - 前置：Phase 1/2 完成（feed 必须显著小于层墙钟）。
  - 验收：单层墙钟 ≈ max(feed, kernel) 而非两者之和；4K 墙钟 ≤1.4 s（≈2.9k）。
- **P3.2** group 边界 wait（每 16–32 专家一次）替代每层一次。
  - 落点 同上。
  - 验收：层内不再有整层 wait。

### Phase 4：设备侧寻址（D11，1 天）
- **P4.1** 去掉每层 4 KiB 表发布：环行偏移用 `ring_base + (layer&1)·layer_bytes + kind_off + (expert−first(bank))·pitch(bank)` 在 device 侧算。
  - 落点 `src/ops/moe/kernels/cuda/groupwise_int/expert.cuh`（第三腿已存在，`4a16b4d1f`）、`src/core/weight_bank.h`（视图加 pitch/kind_off）。
  - 验收：24-id 逐位、探针 192/192、每层无 `table copy`。

### Phase 5：内核与 Strata 逐项对比（2–3 天）
- **P5.1** 本机构建 Strata（`H:\TeleAgentWorks\.temp\strata-official`），同提示跑 4K；`ncu` 逐 kernel 取 Duration。
- **P5.2** 生成对照表（gate_up / down / reduce / attention / dense），对慢 ≥10% 的核按 Strata 的实现移植。
  - 落点：按对比结果，可能涉及 `src/ops/moe/kernels/cuda/groupwise_int/*`、`src/ops/moe/kernels/cuda/*`。
  - 验收：MoE 内核合计 ≤1.05 s/4K；4K 墙钟 ≤1.16 s（3.5k）。

---

## 5. 验收口径（每项都要跑）

| 项 | 命令 | 通过标准 |
|---|---|---|
| 默认逐位 | `run2.ps1 -Tag g -ArgsFile gate24.args` | `760 1156 … 895` |
| 环完整性 | `NINFER_RING2=1 … NINFER_HOST_PIN_GIB=21 NINFER_RING_STAGE_THREADS=4` | `artifact=0`、`[ring2] bank … addressed == rows` |
| 4K 交错 A/B | 同上 与 去掉 RING2，各 3 次取中位 | 记录 prefill 与单层分布 |
| PPL / dump / regress | 台账门禁 | `7.441868` / `e7ceb89dff4eb40b` / 0 |

## 6. 风险与已知坑

1. **不提权时大页/工作集锁不可用**（`whoami /priv` 已证）。任何"用大页解决冷页"的方案都必须先确认运行身份。
2. **arena 按类主序**：按层 pin 必须多段注册；改成层主序会动 `rebuild_layout` 与全部 offset，风险高，暂不做。
3. **`ring_first_` 在 cache 构造时快照**（`f508bc32f` 的已知前提）：若池座位数在构造后变化，首次 feed 必须重取并校验半区容量。
4. **`fill_locked` 的 `ring_tier_closed_`** 一旦置位，任何后续 `ensure_scored` 都返回；新增填充入口必须先填后关。
5. 单层 863 MiB 的层是"字节 × 带宽"问题，任何调度都绕不开，只能靠覆盖驻留或降字节（量化/布局）。

## 7. 交付物清单

- 代码：`src/models/qwen3_5/execution/host_expert_residency.h`（P1.1/P1.2）、`src/runtime/engine/model_instance.cpp`（P1.1 调用）、`src/core/expert_cache.cpp`（P2.x/P3.x/P4.x）、`src/core/**weight_bank.h**`、`src/ops/moe/kernels/cuda/groupwise_int/expert.cuh`（P4）。
- 文档：本文件 + 台账条目（每阶段一条，附实测）。
- 基准产物：`H:\TeleAgentWorks\work\i142\`（日志）、ncu 报告（P5）。
