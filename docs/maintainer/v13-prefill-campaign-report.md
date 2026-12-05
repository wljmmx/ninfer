# v13 4K prefill 战役总结：从 5.7 s 到 2.3 s，以及 3500 tok/s 为什么在本架构不可达

> 周期：2026-12-04 → 2026-12-05。起点 HEAD `edbd863b8`（plan 见
> `docs/maintainer/v13-prefill-3500-review-and-plan.md`），终点 HEAD `8cc8a8c23`。
> 本文只记**已落到 main 的事实**、**否证过的假设及其机制**、以及**上限的推导**；
> 逐臂数据在 plan 文档 §11 的 P0–P7 行与 `docs/maintainer/strata-prefill-orchestration-diff.md` §6.1。

---

## 0. 结论

1. **目标未达成**：3500 tok/s（4052 token ≤ 1.157 s）没有做到。终点 4K prefill **2.2–2.5 s /
   ≈1.6–1.8k tok/s**，wall **8.6–10.0 s**；起点 prefill 5.7 s / 707 tok/s、wall 12.66 s。
   ⇒ 本战役 prefill **−60%**、wall **−32%**。
2. **地板的推导**（§4）：内核 886.3 ms + 每层 254,435,328 B 的主机腿 ≈ 0.87 s/pass，
   两条腿因 routing 依赖**串行**，且都受同一块 DDR5 带宽约束 ⇒ 本架构 4K prefill 地板
   ≈ **2.0 s**（≈2.0k tok/s）。要 3500 需要“内核 ≤1.15 s 且主机腿 ≈0”，两项都不成立。
3. **原因不是没找对旋钮**：本战役否证了 16 个假设（§3），每条都定位到机制——
   字节不可减、来源不可换、时序不可叠、布局不可换、内核已是 Strata 的 0.55×。
4. **decode 是更大的差距**：同机 10.7 tok/s（Strata 86–95），机制已定位（batch=1 形状浪费 +
   每 token 71 ms 宿主 + 无法图捕获）；100 tok/s 单卡不可达，上界 ≈47，图捕获+预取估 25–35。
   这是下一个该做的方向（§6）。

---

## 1. 成果（全部已提交，按影响排序）

| # | 改动 | 机制 | 4K 效果 | commit |
|---|---|---|---|---|
| 1 | host tier 全量 pin（`pin_bytes = host_ask`）+ 按槽 DMA-ready | upload 腿变纯 H2D，`staged` 25%→0%，front 35.4→14.9 ms | prefill 4.5→**2.4 s** | `3f886b962`、`2dae29d74` |
| 2 | lazy sm_89 cubin 账单搬到 load 期，并在 worker 线程上与权重上传重叠 | 1.28 s `cuLibraryLoadData` 移出首个请求 | wall 10.17→**8.51 s**（−1.67 s） | `e188135c1`、`266f677f3` |
| 3 | 主机填充车道 4→8 | artifact→arena fill 15→17.25 GB/s，front 18.1→14.3 | prefill 2.38→**2.21 s** | `97cb5d3b9` |
| 4 | upload publish 拒绝“目的地槽已移动” | pick 冻结槽 + 发布前比对 `slot_of`，杜绝静默读错专家 | 正确性（P3n/P3p 的错 token 成因） | `29cb4d9cd` |
| 5 | 环每层只喂一次（`ring_fed_stamp` 提升到 cache 级） | 模型有多个 `ExpertStream`，原先每层馈两遍 | 环路径 9.7→7.5 s | `e453c41e1` |
| 6 | 按需驱逐 + 补集门限 1536 + stager 8 线程 | 只驱逐缺口、环只喂补集 | 5.7→**4.7 s** | `8b322f04d` |

被撤回/未采用的改动也都在 main 的 plan 文档里留了行（`P3j` 直接 DMA、`P3m` 跨层计划、
`P3n/P3p` pump 早发、`P6` defer-reduce、`P7` 批级 fill 可见性），代码均已回退，签名见对应行。

---

## 2. 终点数值（HEAD `8cc8a8c23`，同机 3 次复跑）

| 项 | final_1 | final_2 | final_3 |
|---|---|---|---|
| 4K prefill | 2.3 s | 2.5 s | 2.3 s |
| wall | 10.00 s | 9.01 s | 8.63 s |
| `[split] upload per-layer` | `front=14.921 wait=4.425 prepare=0.037` | `front=14.984 wait=4.448` | `front=15.102 wait=4.378` |
| host tier | `pinned=19565 MiB / pageable=0 | whole=1` | `pinned=19187 MiB` | `pinned=19155 MiB` |
| 门禁（24-id） | 逐位 | 逐位 | 逐位 |

门禁标准：`760 1156 369 9859 264 4145 3296 883 264 328 895 938 5968 1 318 7949 4816 310 381 264 82170 364 328 895`。
4K 首 token 恒为 `The`。专家上传每层 `408 keys / 254,435,328 B / src_ssd=0`。

---

## 3. 否证链（16 条，按假设分组）

### 3.1 “字节可以减”
| 假设 | 结果 | 机制 |
|---|---|---|
| 跨层预测能提前取到 L+1 的路由 | 中性（4.7 vs 4.6–4.8 s） | 预测集是真实需求集的 **2.4×**（top_k×tokens 并集 vs distinct 路由）；压缩计划集后仍中性 |
| 每层有些专家白填了（重复 fill） | 前提错误 | 每层读 489.7 MB = own 190.5 + ahead 299.2，而 ahead **复用率 34.8–35.8%**，且成本全藏在 upload 排空下（≈0） |
| ahead 填多了，砍字节就能省 | 全负向（cap 32/48/64/80/112/128） | 复用率与路由票数无关，恒定 ~35%；砍掉立刻变成 own-fill miss |
| 一次 pass 里专家被重复路由，可省 | 否 | P5c 探针：每专家一次 pass 只路由一次，miss 累计 42,261 ≈ 26 GB |
| 只传本层真正用到的行块 | 中性（ROW_BLOCK 32/64/128 = 4.5/4.5/4.4） | 字节已按 packed stride 计，行块粒度不改变专家粒度 |

### 3.2 “字节可以换来源”
| 假设 | 结果 | 机制 |
|---|---|---|
| artifact 页直接作 DMA 源（零拷贝） | 7.6 s / 532 tok/s（基线 2.2 s） | engine 的 `cudaMemcpyBatchAsync` 对 pageable 源只有 **2.6 GB/s**（逐条 18）；页驻留读取 3.92 GB/s ≪ 拷贝 16 GB/s；注册只在驻留后有效（cold-registered DMA 0.19 GB/s） |
| in-place bank 用 `cudaHostRegister` 变 DMA-ready | 未成立即被上面两条堵死 | 等价于把 20.4 GiB 工作集做成 pinned arena，且淘汰要 unpin |
| arena→slab 的二次拷贝还能省 | P3t″ 后已 100% direct | `[upload] staged=0`、`preparer turns=0`，upload 已经是纯 H2D |
| 逐专家 memcpy 比 batch 快 | 慢 9%（2.333 vs 2.133 s） | batch 走 copy engine 队列 |
| GDS（SSD→VRAM 直通） | 未试但不可行 | 4K 需要 26.9 GB/pass，NVMe 顺序 ~7 GB/s ⇒ 3.8 s |

### 3.3 “时序可以叠”
| 假设 | 结果 | 机制 |
|---|---|---|
| 提前 pump 上传 turn | 2.8 s / 1.44k，**token 错** | 漏算专家：pick 前被驱动但不在 `required` 的专家被 `ready=true` 发布、`required_published` 谎报已完成 |
| 修好 pump（stale publish 拒绝 + 预置窗口 + 发布等待） | 仍错（`!`） | 与 preparer/提前读字节量无关（`PLAN_MAX_KEYS=1` 仍错）；2.8 s 本身就是漏算 |
| 分段 GEMM + 延后 reduce（P6） | **逐位正确但 −9.2%** | 批前必须 `fill_barrier()`；去掉则 1.75k 但数值错（fill 未落地时 prepare 静默丢 key） |
| fill 改专家主序 + 每批可见性屏障（P7） | **逐位正确但 −9%** | fill 等待与 upload 等待**相加**：`wait_for_progress` 的 `cudaEventSynchronize` 挡住下一个 fill job；批切碎后 fill 碎片化 2.5×（24.7 ms vs 9.4 ms） |
| 异步 fill / host wait 开关 | 中性 | `NINFER_UPLOAD_HOST_WAIT=1`、`NINFER_HOST_FILL_FRONT=1` 均噪声内 |
| 加深 turn 流水 / 加大 batch | 中性或更差 | 队列里通常只有 1 个 turn；TURNS=2..16、BATCH=16..128 全无收益 |
| 同步开销：`cudaEventSynchronize` 是空转主因 | 否 | 947 ms/142 次中仅 29.2 ms 与 GPU 空闲重叠（是在等 GPU 算完），主线程 CUDA 调用内只 ≈85 ms |

### 3.4 “布局/档位可以换”
| 假设 | 结果 | 机制 |
|---|---|---|
| 独立 VRAM 环（RING2）比生产路径快 | 7.4–7.5 s vs 2.2 s | 环要搬运 774 MB/层（368 专家×3 bank），比生产的 254 MB 多 3× |
| 环喂路由子集（非补集） | 4.9 s，仍慢于生产 | 池已全驻留时无搬运，但环形态固定成本（4 次 turn 同步、`rebase_split`、批内 prepare）≈ +5.9 ms/层 |
| 宿主档位：脚本强制 pageable 是“基线” | **口径错误**：pageable 1.49–1.55k，引擎 auto=pinned **1.94–1.95k** | 我们自己的跑一直是 pinned（`pinned prefix … pageable=0`），所以 +25–28% 不可重复计入 |
| 工作集全 pin（32 GB tier） | 更慢（4.2 s / 975） | 挤掉页缓存，冷态 fill 变慢 |
| 启动期预填 host tier（P5a） | 更慢（4.1–4.4 s） | 同上：32 GB pinned 挤掉页缓存 |
| copy 线程 / fill 线程继续加 | 中性或更差（16 车道 8.90/2.300） | 带宽饱和，不是线程饥饿 |
| 窗口（`EXPERT_LAYER_WINDOW`）2/3/48 | 噪声内 | — |
| eager fill（`HOST_FILL_AHEAD=0`） | 更差（2.50 vs 2.35） | ahead 的 35% 复用是净收益 |

### 3.5 “内核可以再砍”
- 内核总计 **886.3 ms**（6,146 次 launch / 77 个内核），已是同机 Strata GPU 时间线（1,609 ms）的 **0.55×**；
  再砍一半也只有 −0.44 s，且宿主腿（0.87 s）不缩，测不出端到端收益。**结论：ops 不是杠杆。**

---

## 4. 为什么 2.0 s 是地板（因果链）

每层（48 层，4K/4052 token）：

```
route ids（D2H 0.015 ms）→ 408 keys / 254,435,328 B
   → host fill: artifact → arena        ~14–17 GB/s 双向
   → H2D: arena(pinned) → VRAM          ~16–23 GB/s（纯 H2D 后）
   → MoE GEMM（本层）
```

1. **字节不可减**：一次 pass 里每个专家只被路由一次（P5c），每层 254 MB 是首次触达的并集；
   要减只能改精度（FP8 会改数值、过不了逐位门禁）。
2. **两条腿串行**：L+1 的路由依赖 L 的 MoE 输出，所以 L+1 的读与 H2D 最早只能在 LGEMM 之后开始；
   实测 host 腿 18.05 ms/层（含 front 14.9 + set/fill/publish 3.2）≈ **0.87 s/pass**。
3. **同一块带宽**：fill 与 upload 抢同一条 DDR5 腿（实测双向 34.5 GB/s 上限），
   **只能重排、不能并行**——这是 P7 逐位置可见却没有收益的根本原因。
4. **相加**：0.87 s（主机腿）+ 0.886 s（内核）+ 路由等待 ≈ **2.0 s**。
   实测 2.2–2.5 s（余量是冷页缓存、尾部 settle、启动抖动）。
5. **Strata 的 1.6 s 不可移植**：它靠“启动期把 26.9 GB 补集 pin 成主机副本 + **不读 routing** 按层序全预发
   + 固定环槽 + 每批一次事件”。前两条要求 ≥27 GiB pinned host（本机 32 GB 上会挤掉页缓存，
   P5a 实测更慢），第三条我们已用 P7 逐位实现但被带宽腿否掉。

---

## 5. 现在的墙钟与分解（4K，pinned，热态）

| 段 | 时间 | 说明 |
|---|---|---|
| engine load（含 cubin 与权重上传重叠） | ≈4.2 s | cubin 1.28 s 已与上传重叠 |
| 4K prefill | 2.3 s | 40 层 host 链 15 ms + 4.7 s 已不存在 |
| decode 1 token | 0.09 s | — |
| wall 合计 | 8.6–10.0 s | 余项为进程启动、模型 mmap、KV 分配 |

每层（有上传层）：`layout ≈18 ms` = set 1.4 + fill 2.6 + publish 0.3 + **front 14.9**（其中 wait 4.4、
fill 屏障 ≈10.5）；GPU 内核 ≈9 ms/层。

---

## 6. 建议的下一步（按性价比）

1. **decode（差距 8×，机制已明）**：当前 10.7 tok/s，每 token 宿主 71.4 ms + GPU 21.1 ms。
   可达路径：让池能容纳每层目的地（或改固定环槽）以解锁**整 token 图捕获**、decode 专用预取、
   合并 195 个 <3 µs 小核。估算 25–35 tok/s。详见 plan 文档 P4 行。
2. **加载期偶发崩溃**：24 次运行 3 次崩在 `[warm] arena block taken` 之后、`engine ready` 之前
   （exit −1073741819）。不影响正确性，但影响可用性。
3. **4K 若一定要再快**：只剩换硬件（≥64 GB 内存可 pin 全补集，或把 Strata 的 streamed 档整体移植）
   与改数值（FP8 host tier）两条路，都不在本架构的“优化”范畴内。

---

## 7. 复现

```powershell
# 构建
cd H:\TeleAgentWorks\repo
cmd /c "call H:\vs_ide\VC\Auxiliary\Build\vcvars64.bat >nul 2>&1 && cmake --build build-win --target ninfer"

# 4K
$env:NINFER_UPLOAD_TURNS='8'; $env:NINFER_UPLOAD_STAGE='1'; $env:NINFER_EXPERT_LAYER_WINDOW='1'
$env:NINFER_MOE_ROW_BLOCK='64'; $env:NINFER_BUDGET_EXPERT_MB='15000'; $env:NINFER_SPLIT_TIMING='1'
& H:\dshworkfiles\run4k.ps1 -Tag final_1     # args: .temp\i139\fox4050.args（单行，需 Split-Args）

# 门禁：.temp\i139\gate24.args，期望 24 个 id 与本文 §2 一致
```

证据路径：`.temp\i139\` 下 `final_*`、`p7a_*`、`p6*`、`pbase*/pin*/auto*`、`sd_*`、`head_verify_*`；
补丁存档 `H:\dshworkfiles\p6-defer-reduce\`（`p6-defer-reduce.patch`、`p7-fill-interleave.patch`、
`infer_p7_full.exe`、`ninfer_base_fb5d.exe`）。
