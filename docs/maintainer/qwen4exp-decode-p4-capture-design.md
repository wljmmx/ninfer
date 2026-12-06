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
