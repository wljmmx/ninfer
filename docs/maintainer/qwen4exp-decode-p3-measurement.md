# P3 测量：地址空间与 pin 预算（decode 的真实瓶颈不在 PCIe）

日期：2026-12-06 · 阶段：P3.0 测量 · 结论：**P3 原定的「pin 预算 / 零拷贝别名 / rank-major 分层」都不是 decode 的杠杆；
decode 被 host 提交节奏（44–56 ms/token）钉住。**

## 0 目的

计划里 P3 的目标是「统一地址空间 + 实测 pin 预算（decode/prefill 共用）」，做法预设为：按 Strata 的
`min(by_total, by_avail)` 算预算、增量注册、rank-major 分层、接 `set_cold_expert_priority`。
P3.0 先用测量决定这些做法里哪些值得做，避免把时间花在不动的量上。

判定标准：decode 单流 100 tok/s = 10.0 ms/token；P1 已测得内核净耗时 **9.87 ms/token**、内核调用
**1,115 次/token**、decode 期间 GPU 空转 **75–77%**。

## 1 pin 尺寸阶梯（decode 与 4K prefill，单进程串行，同一门禁环境）

| arena | pinned | host tier slots | refusals | gate decode | 4K prefill | 4K ids |
|---|---|---|---|---|---|---|
| 16384 MiB | 16384 | 25086 | 68 | 19.0 | **1.88k** | 冻结 |
| 20480 MiB | 20480 | 31357 | 50 | **24.3** | 1.29k | 冻结 |
| 24576 MiB | 24576 | 37629 | 32 | 19.0 | 1.44k | 冻结 |
| 28672 MiB | 28672 | 43900 | 13 | 20.0 | 1.54k | 冻结 |
| 32018 MiB（缺省） | 32018 | 47572 | **0** | 21.5 | 1.35k | 冻结 |

读法：**decode 在 19.0–24.3 之间无趋势**（与 21.5 的缺省基线差在噪声内），4K prefill 也不随 arena 单调变化
（1.29–1.88k）。也就是说：把 host tier 从 16 GiB 加到 32 GiB，decode 一分钱没多拿。
`refusals` 只在 payload 级 arena 归零，这与 P0.8 的「arena 低于 payload 会让 4K 静默算错」是同一件事
（用户已把它推后到 P3 的调度重构里）。

日志：`.temp/p0/p3a_{gate,pre4k}_<MiB>.err.log`，汇总 `.temp/p3/arena_ladder.csv`。

## 2 三个探针（决定「别名 vs 暂存」到底值不值）

`engine` 的 decode 每 token 要搬约 **133 MB** 专家权重（dec40−dec8 的 H2D 差 / 32）。为了判断这块该怎么走，
本机实测三条路：

| 形状 | 实测 | 含义 |
|---|---|---|
| kernel 从 mapped host 直读（1 MiB 连续块，2 GiB ×8 遍） | **11.88 GB/s** | 零拷贝别名（Strata 的 tier=1）在本机**比暂存慢** |
| H2D 单次 bulk 2 GiB | **23.95 GB/s** | PCIe 上限 |
| H2D 1 MiB × 2048，单流 | **22.89 GB/s** | 按专家粒度分批**不掉速** |
| H2D 1 MiB × 2048，四流 | 22.83 GB/s | 多流不加分 |

源码：[`tools/pcie_read_probe.cu`](../../tools/pcie_read_probe.cu)（mapped host 读）、[`tools/h2d_probe.cu`](../../tools/h2d_probe.cu)（三种 H2D 形状）。

结论：**别名路线在 decode 也不成立**（11.88 < 22.89），而按 1 MiB 专家粒度暂存本身不掉速。
所以缺口不在「用哪种地址空间」，而在「有没有把 DMA 跑满」。

## 3 真实 trace 里的 H2D 占用：不是带宽问题，是占空比问题

用 `.temp/p1` 的三份 nsys 库统计 H2D 的区间并集（`.temp/…/h2d_timeline.py`）：

| trace | H2D 字节 | H2D GPU 时间 | 忙碌持续率 | 忙时速率 | 整段速率 | >0.05 ms 空档 |
|---|---|---|---|---|---|---|
| `db_pre4k`（4K prefill） | 19.92 GB | 922.5 ms | **7.3%** | **21.60 GB/s** | 1.59 GB/s | 479 个 / 11.6 s |
| `nsys_dec40`（decode 40 token） | 21.92 GB | 1,153.3 ms | **8.6%** | **19.01 GB/s** | 1.63 GB/s | 3,283 个 / 12.3 s |
| `nsys_dec8`（decode 8 token） | 17.66 GB | 921.2 ms | 7.6% | 19.17 GB/s | 1.45 GB/s | 1,067 个 / 11.2 s |

读法：拷贝引擎真正干活时能跑到 **19–21.6 GB/s**（接近探针的 22.9），但它**只占 7–9% 的时间**。
`[split] upload … front=18.3 ms` 里的 13.9 GB/s 是「层线程排队+等待」的墙，不是 DMA 速率。
decode 每 token 的 H2D 只有约 7 ms（1153−921）/32≈7.3 ms，而每 token 墙是 45–56 ms。

## 4 谁在拖：host 提交（直接测量）

`NINFER_STAGE_TIMING=1` 打印每轮：

```
[stage] round: host_submit=44.0 ms gpu_span=44.9 ms wait=1.0 ms (token 45.0 ms)
[stage] round: host_submit=56.2 ms gpu_span=56.8 ms wait=0.6 ms (token 56.8 ms)
```

`host_submit ≈ gpu_span`、`wait < 1 ms` ⇒ **host 是节拍器**，GPU 在等下一批发射。
1,115 次发射摊到 44–56 ms，是 **~40 µs/次**，而 nsys 里 `cudaLaunchKernel` 的 CPU 中位数只有 9.7 µs
⇒ 每核约 30 µs 花在发射之外的 host C++ 工作（形状推导、tensor 装配、参数校验）。

这就是 100 tok/s 的正面障碍：**10 ms/token 要求 host 提交降 4.5–5.6×**，而 PCIe、pin、内核都不是。
一个 token 步若被 CUDA graph 捕获，这些 host 工作整段消失（capture 只录一次 API 序列），这是唯一能一次拿掉 5× 的手段。

## 5 对 P3–P5 的重定（记录后执行）

- **P3.1（按 `min(by_total,by_avail)` 算预算）**：仍然做，但降级为**安全护栏**（防超发导致 commit 失败/卡死），
  不是性能项；实测已证明它不是杠杆。
- **P3.2（增量注册 + rank-major 分层）/ P3.3（`set_cold_expert_priority`）**：保留，但目标改成
  **降低每 token 字节**（133 MB → ≤70 MB 才能让 10 ms 预算成立），归入 P6.1 与 P4 的预取输入。
- **P3.4 / P3.5（decode / prefill 验证）**：本文件 §1 与 §3 已给出，登记者两项。
- **P3.6（PLE 对齐 Strata）**：待核（NInfer 已有 `RowReader` 的 request/prioritize/cache，缺的只是
  「同批 4 KiB 页 dedup」与保活读，属 P9/P10 前的独立小项）。
- **P4（设备侧路由 + 整步 capture）升为关键路径**：现在有硬证据说明它是唯一能一次拿掉 host 提交的机制。
  P4 的前提条件随之明确：capture 合法的 token 步必须「地址固定」，因此 decode 需要把 host tier 变成
  **可被图直接寻址的固定槽**（别名开，仅 decode；prefill 继续用暂存——别名对 prefill 是 397.6 vs 1.08k 的
  已知大负收益，见 `ee99f579d`）。这也是把 P0.8 的「arena 语义」和 P4 的「图合法性」合成一件事的原因。

## 6 P4 的入口条件（写给下一项）

1. decode 图内可寻址：slot 表在 capture 前固定，host 命中的专家走已发布的别名，miss 不进图、在两次 replay 之间补齐。
2. 别名只在 decode 生效：prefill 保持暂存 + payload 级 arena（`refusals == 0`）。
3. 图必须与「每 token 决策」解耦：路由在设备上算（P4.1），host 只做 replay。
4. 验收：24-id / 4K-id / PPL 58.1452 / dump `e54f9cb14ec24e33` 全部不退，且 `host_submit` 从 44–56 ms 降到 ≤10 ms。
