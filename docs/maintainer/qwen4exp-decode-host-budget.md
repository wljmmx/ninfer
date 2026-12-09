# qwen4exp decode 主机预算：0.63 ms/层的去向（P4.6 测量）

日期：2026-12-07　模型：`R:\model\qwen4exp\qwen4exp-iq3_xxs-v6.ninfer`
二进制：`build-win/apps/ninfer.exe`（`0713907d5` 之后）
命令骨架：

```
build-win\apps\ninfer.exe R:\model\qwen4exp\qwen4exp-iq3_xxs-v6.ninfer \
  --prompt "The capital of France is" --max-new 96 --greedy \
  --kv-dtype fp8 --max-context 2048 --print-token-ids
```

环境：`NINFER_BUDGET_EXPERT_MB=15000`、`NINFER_STAGE_TIMING=1`、`NINFER_ROUTE_SPLIT=1`，
需要逐层差值时再加 `NINFER_GAP_SPLIT=1`。

## 1. 稳态基线（96 token，已排除预热）

| 指标 | 数值 | 日志 |
|---|---|---|
| decode | **31.9–33.1 tok/s**（30.2–31.3 ms/token） | `.temp/p6/p6_base.log`、`.temp/p6/rs_base.log` |
| `[stage] round` | `host_submit=19.7–21.5 ms`、`gpu_span=20.1–22.0`、`wait=0.5` | 同上 |
| `[layer]`（columns=1） | **0.60–0.65 ms/层**（mixer 0.08–0.10 + ffn 0.47–0.56） | `.temp/p6/p6_timers.log` |
| `[ffn]`（columns=1） | 0.5 ms/层（route 0.36 + ensure 0.13 + mask 0.00 + shared 0.00） | 同上 |

41 层 × 0.63 ms ≈ **25.8 ms**，即 token 时间的几乎全部；`host_submit` 之所以只有 20 ms，是因为最后几层的提交与前面的执行重叠。

## 2. route 桶里到底是什么（`NINFER_ROUTE_SPLIT=1`）

| 组成 | 稳态值（ms/层） | 说明 |
|---|---|---|
| **ids** | **0.276–0.357** | 路由 id 的 D2H 回读（`fetch.ids_ms`） |
| mask | 0.003–0.004 | |
| wait | 0.001–0.027 | 本层同步 |
| pre | 0.012–0.021 | 桶内其余（router 发射等） |
| table（在 ensure 内） | 0.016–0.056 | 放置表发布 |

⇒ **ids 一项 = 0.28 ms/层 × 41 = 11.4 ms/token，占 host_submit 的 55%、token 时间的 37%**。这是最大单项，比发射（1,115 × 10.6 µs ≈ 11.8 ms，但其中 5.6 ms 是驱动地板）更根本：发射可以合并，回读是**每层一次必须等 GPU 算完 router 的同步**。

## 3. 发射地板（本机实测，非 NInfer 开销）

`.temp/p6/launch_probe.cu`（已随本文档一起可复现）：

| 内核 | 参数 | 实测 |
|---|---|---|
| 空内核 | 无 | **4.87 µs/次** |
| 空内核 | 1 指针 | 5.02 µs/次 |
| 取 196 B 结构体 | 4×256 线程 | 5.22 µs/次 |

⇒ 本机（WDDM）单次发射地板 ≈ **5 µs**，与参数大小无关。NInfer 的 1,115 次/token ⇒ **≥5.6 ms 不可压缩**；要进 10 ms 预算，必须把发射数压到 ≤400（P5 的合并发射），这不是"优化"而是硬约束。

## 4. 试过、无效或反效的旋钮（同一 96-token 负载）

| 臂 | decode tok/s | host_submit | 结论 |
|---|---|---|---|
| 基线 | 32.5 | 21.5 ms | — |
| `NINFER_UPLOAD_BATCH=64` | 33.1 | 19.1 ms | 小赚 1.9 ms，可作默认候选 |
| `NINFER_UPLOAD_AHEAD=3` | 33.0 | 20.0 ms | 噪声内 |
| `BATCH=64 + AHEAD=3` | 33.1 | 19.6 ms | 同上 |
| `NINFER_UPLOAD_TURNS=1/2/8/16` | 30.5/32.9/32.6/33.2 | — | 无趋势 |
| 池 21,000 MiB | 32.9 | — | 命中率不是杠杆 |
| 别名 + 静态座位（`HOST_FULL_PIN`+`HOST_STATIC_SEATS`） | 31.9 | 20.7 | 别名 11.9 GB/s 不如暂存 |

## 5. `NINFER_DEVROUTE=1`（设备侧路由 stage 1）：ids 归零，但被 miss 吃掉

| 臂 | decode tok/s | route/层 | 其中 ids | pre | wait |
|---|---|---|---|---|---|
| 基线（池 15 GB） | 31.9 | 0.376 | 0.357 | 0.015 | 0.001 |
| **DEVROUTE** | **27.2** | 0.157–0.190 | **0.036** | 0.094–0.107 | 0.015–0.060 |
| 基线（池 21 GB） | 32.9 | 0.310 | 0.276 | 0.017 | 0.014 |
| **DEVROUTE**（池 21 GB） | **27.1** | 0.174 | **0.030** | 0.098 | 0.046 |

**机制**：`ExpertStream::ensure_predicted()`（`src/models/qwen3_5/execution/expert_stream.cpp:8383-8394`）用上一层的预测直接落座、不做同步；命中判定走 mapped word（`devroute_launch_miss`，`:8396-8404`），所以主机不再付 D2H。代码注释写明这是"device-side routing (NINFER_DEVROUTE) 的 stage 1"。

**为什么还更慢**：ids 省了 0.25 ms/层（≈10 ms/token），但 miss 让上传走重取路径，`pre` 0.017→0.098、等待 0.014→0.046，同时 GPU 腿被额外拷贝拉长；净 −5.8 tok/s。**24-token 门禁同样从 21.8 掉到 16.2（id 仍逐位）**，说明不是预热问题。

⇒ 结论：`ids` 回读确实是最大可拆项，但只有做到 **stage 2（设备侧发起 miss 的取数，主机完全不参与）** 才能把它兑现；stage 1 单独开是负收益，**保持默认关**。

## 6. 对计划的修订

1. **P4.6 的验收改为可分解的**：`host_submit ≤ 12 ms` 保留，但拆成 `ids ≤ 0.05 ms/层`（stage 2 或更高预测命中率）+ `route 其余 ≤ 0.10 ms/层` + `ensure ≤ 0.05 ms/层`。
2. **P5（合并发射）从"优化"升为"必要项"**：5.6 ms 地板 + 1,115 次发射意味着即使主机其他项全归零也到不了 100 tok/s。
3. 新增 **P4.7（device routing stage 2）**：设备侧发起 miss 取数；判据是 DEVROUTE 打开后 `pre`/`wait` 不上升、tok/s 超过基线、24-id 逐位。
4. `NINFER_UPLOAD_BATCH=64` 作为候选默认值留下来（+1.9 ms），等 P4.7 一起做 A/B。

## 7. 复现清单

| 文件 | 内容 |
|---|---|
| `.temp/p6/p6_base.log`、`p6_batch64.log`、`p6_ahead3.log`、`p6_batch64ahead3.log` | 旋钮 A/B |
| `.temp/p6/p6_timers.log` | `[layer]`/`[ffn]`/`[mixer]`/`[wait]`/`[fill]` 全量 |
| `.temp/p6/p6_gap.log` | 逐层 `[gap]`（70,927 行） |
| `.temp/p6/rs_base.log`、`rs_freeze.log` | route 桶分解 |
| `.temp/p6/dv96.log`、`dv96_gate.log`、`dv96_p21.log`、`p96_p21.log` | DEVROUTE 两臂 × 两池 |
| `.temp/p6/p6_alias.log` | 别名 + 静态座位 |
| `.temp/p6/launch_probe.cu` / `launch_probe.exe` | 发射地板 |
## 七、`ids` 回读没有"便宜形态"（P4.6 追加，2026-12-07 00:5x）

拿到 `ids = 0.28 ms/层` 之后的第一直觉是"调用太多"：`RouteIdsPipeline::issue()` 一次走
`cudaEventRecord` + `cudaStreamWaitEvent` + `cudaMemcpyAsync` + `cudaEventRecord` 四次调用。
两刀都试了，都不动：

| 臂 | 形态 | tok/s（两次） | host_submit | ids/层 |
|---|---|---|---|---|
| 基线 | 4 次调用（独立 copy 流） | 31.4 / 33.3 | 20.2–21.3 ms | 0.235–0.311 |
| `NINFER_ROUTE_IDS_FORCE=1` | 强制走 pinned 流水线（越过 miss≥50% 条款） | 32.5 / 33.0 | 19.6–20.4 | 0.233–0.295 |
| `NINFER_ROUTE_IDS_FOLD=1` | 折叠到 2 次调用（copy 骑 compute 流） | 32.9 / 33.4 | 19.7–20.4 | 0.219–0.298 |

三者在噪声内。结论：**成本不在调用数，也不在 copy 引擎，而在"让主机看见设备进度"这件事本身**
——与 `ffn.cpp:510-515` 里那段注释的结论一致（"removing it needs the host to stop observing"）。
唯一真正把它归零的是 `NINFER_DEVROUTE`（0.28 → 0.036 ms/层），代价是 miss 重取（见 P4.7）。
两个实验开关已在验证后撤回，未进主线；`git diff` 为空，二进制已重编。

由此把关键路径定死：**发射数**。1,115 次 × 4.87 µs = 5.4 ms 是地板，且在 `host_submit` 里占 27%；
P5 的合并发射是唯一还能在没有新机制的前提下拿到的量。
## 八、预测环 `NINFER_PRED_RING=1` 是当前唯一「开箱即得」的增益（+3.1%，六次交替）

> **本节与 §八点二的数值已被 §十三 的配对实验推翻**：环在本机配置下是空操作，真实效应
> 0.00 ± 0.23 tok/s；+3.1% / +2.1% 是臂序（冷启动）伪影。本节保留为当时的记录与协议教训。

96-token 稳态、同一二进制、六次交替（off/on 各 6 次）：

| 臂 | 六次 tok/s | 均值 | 极差 |
|---|---|---|---|
| off | 31.3 / 32.1 / 33.2 / 32.5 / 32.2 / 33.3 | **32.43** | 2.0 |
| on（`NINFER_PRED_RING=1`） | 34.0 / 33.2 / 33.3 / 33.6 / 33.3 / 33.3 | **33.45** | 0.8 |

均值 +1.02 tok/s（+3.1%），且开的这一臂**离散度小得多**（极差 0.8 vs 2.0），符合「去掉了某个停顿」。
24-id 门禁开着环也是逐位；24-token 门禁 22.4 tok/s（基线 21.6–21.9）。

但没有据此改默认值，原因就在日志里：

```
[pf-pred] drain armed with no ring on bank=0 (no entry has been written for this stream yet)
[plan] … prefetch_mb=0*(no region asked for: no staging source on this run (NINFER_PREFETCH_MODE / PRED_RING / PREFETCH_SIGNAL) …)
```

环被武装了，却没有分到暂存区（`prefetch_mb=0`），所以它**没有真正预取**。收益来自它的副作用：
`pred_ring_armed()` 把 `ids_pipeline` 关掉（改走阻塞回读），并让 `text.cpp:2886-2892` 的
「把下一层记录集提前交给它的区域」真正生效——也就是把拷贝挪到本层计算之下。

（**该归因已被 §十三 证伪**：`ids_pipeline` 在 decode 层恒为 false，且没有暂存区时预测没有任何消费端。）

⇒ 由此得到一个明确的小目标（记为 **P4.8**）：把「提前交出下一层记录集」从预测环里拆出来，
无条件在 decode 层间执行，同时让 `ids` 走现有回读；若它单独就能复现这 +3%，则既不需要环，
也不需要改任何默认开关。验收：≥+2 tok/s、离散度下降、24-id/4K-id 逐位。
### 八点一、给环一个真暂存区：两条路都堵死

| 臂 | tok/s | 日志 |
|---|---|---|
| `PRED_RING=1`（基线对照 33.45） | 31.7 | `prefetch_mb=0`，`NINFER_PREFETCH_MODE=vram` 也没让规划器给区 |
| `PRED_RING=1 + PREFETCH_MODE=vram + SLOTS=8` | **8.4** | 区是池自己的槽切出来的，每 bank 切 8 槽直接把池切瘸 |

⇒ 在"池只有 48 bank 容量、却要服务 144 bank"的几何下，任何从池里切暂存区的预取都是负数。
环那 +3.1% **不是暂存带来的**（`prefetch_mb` 始终为 0），只能来自它在读回之前先排的三份拷贝
（`pred_ring_begin_fetch()` 在 `fetch_host_routed()` 之前，共用同一次 synchronise，见
`ffn.cpp:1943-1949` 与 `:2798-2802`）。这解释了为什么它在没有区的情况下也有效，也解释了为什么
"折叠成两次调用"（Falsification B）无效——真正在动的是**拷贝的排队位置**，不是调用次数。

要把它变成可复现的机制，需要让环在没有暂存区时也能"预排拷贝"，这超出本轮范围，记为 P4.8 的
待归属项；P4.8 的验收随之改为：**先归属、再复现**（若归属失败则保留 `NINFER_PRED_RING=1` 作为
配置项，不作默认）。
### 八点二、合并十次样本后的修正值

又跑了一组三臂交替（base / ring / ring+batch64，各 4 次）：

| 臂 | 四次数值 | 均值 |
|---|---|---|
| base | 32.4 / 33.0 / 33.4 / 32.7 | 32.88 |
| `PRED_RING=1` | 33.1 / 33.5 / 32.7 / 33.4 | 33.17 |
| `PRED_RING=1 + UPLOAD_BATCH=64` | 33.0 / 33.8 / 33.1 / 33.1 | 33.25 |

把前一轮的六次与本轮的四次合并（base n=10、ring n=10）：**32.6 → 33.3 tok/s（+2.1%）**，
而不是先前写的 +3.1%（那时 on 臂只取到 3 个样本）。`UPLOAD_BATCH=64` 叠加只有 +0.08，可忽略。

结论：环的收益当时判断为「真实但只有 2% 量级」，且不能归因到暂存（见 §八点一）——
**该判断已被 §十三 的配对实验推翻（Δ = 0.00 ± 0.23 tok/s，环是空操作）**。
即便按当时的数值，它也不足以改变路线判断：

- 内核 9.87 ms + 主机 20 ms，token 31 ms；
- 主机侧三项：回读 11.4 + ensure 6.2 + attention 3.7；
- 要 100 tok/s（10 ms）必须把主机压到 ~2 ms，等价于**每层不再把控制权交回主机**；
- 唯一已验证能把它拿掉的是设备侧路由（`NINFER_DEVROUTE`：ids 0.28 → 0.036 ms/层），
  它现在的代价是 miss 重取（净 −5.8 tok/s），所以下一步只能做它的 stage 2：
  **设备侧把 miss 列表写进 pinned 缓冲，主机在下一层开始前把它服务掉**，而不是当场等。
### 八点三、六个调度旋钮的扫描：唯一"更快"的那个是把模型跑坏了

96-token 稳态，每臂一次（后续对可疑项复验）：

| 臂 | tok/s | 判定 |
|---|---|---|
| base | 32.1 | — |
| `NINFER_MOE_ROW_BLOCK=128` | 33.3 | 噪声内 |
| `NINFER_UPLOAD_STAGE=0` | 33.2 | 噪声内 |
| **`NINFER_EXPERT_LAYER_WINDOW=0`** | **35.1** | **假增益，见下** |
| `NINFER_WARM_STATIC=1` | 33.3 | 噪声内 |
| `NINFER_EXPERT_RESIDENCY=window` | **20.8** | 显著变慢（窗口策略换掉了 hot 默认） |

`LAYER_WINDOW=0` 复验三次都很稳：**35.07 vs 32.73 tok/s（+7.2%）**，四次数值 35.1/34.9/35.2。
但逐位比对 96-token 输出，第 49 个 token 起完全分叉，并且退化成长串 `11 321` 的重复：

```
A(base): … 1546 4145 3296 471 328 3710 369 279 1076 1 471 874 11 424 579 …
B(win0): … 1546 4145 11 4145 11 321 4145 11 321 11 321 11 321 …（43/96 位不同）
```

⇒ 这个"提速"是**把正确性跑坏了**换来的：关掉每层专家窗口后，层的 resident 集合不再按层收拢，
路由落到错的专家上，输出退化。它不是旋钮，是缺陷。

纪律写入本文件：**任何提速臂必须先逐位对拍输出再谈 tok/s**。本轮 6 个臂里，
1 个假增益、1 个显著变慢、4 个噪声——调度旋钮这条线到此为止。
### 八点四、回读的成本是 synchronize，不是字节；别名也救不了

两个探针（都已撤回，主线无改动）：

**(1) 强制只回读 32 个 id（128 B），跳过 x/residual/coefficients 四块。**
在 `ffn.cpp:1863` 加 `NINFER_ROUTE_IDS_ONLY` 强制 `ids_first = true`，于是走 `fetch_ids_only()`：

| 臂 | tok/s | 96-token 输出 |
|---|---|---|
| 默认（`fetch_host_routed`，四块） | 32.5 | 基准 |
| 强制 ids-only（128 B） | 33.1 | **96/96 位完全一致** |

⇒ 这个模型上四块回读**确实不需要**（宿主半区没参与），但**去掉它并不变快**。结论很干净：
0.28 ms/层的成本是 `cudaStreamSynchronize` 本身——"等 router 算完 + 主机看到结果"这一趟，
不是传输量。这也把"减少回读字节"整类优化判死了。

**(2) 全 pin（设备可读别名）+ 设备侧路由，试图让每层完全不碰主机。**

| 臂 | tok/s |
|---|---|
| 全 pin + DEVROUTE | 27.5 / 28.8 |
| 全 pin 单独 | 31.1 |
| 基线 | 32.5 |

也没有收益：别名读 11.9 GB/s，慢于暂存上传的 22.9 GB/s，而且别名**并不消除主机决策**——
它只改变 miss 字节的来源。

### 八点五、由此得到的架构结论（本轮定稿）

主机侧 20 ms 的构成已全部归因，且每一项都被证明**不能靠调参或换数据通路消除**：

| 项 | 每 token | 性质 |
|---|---|---|
| 回读（含等 router） | 11.4 ms | 串行依赖：主机必须先知道路由才能决定上传 |
| `ensure` 表发布/座位 | 6.2 ms | 需要主机维护地址 |
| attention 主机段 | 3.7 ms | 内核发射 + 参数 |
| 发射地板 | 5.4 ms | 1,115 × 4.87 µs（本机实测） |

要 100 tok/s（10 ms/token），必须让**每层不再把控制权交回主机**。已验证的三条替代路线全部失败：
capture（两段常驻装不下 73,728 专家）、设备侧路由（miss 重取）、设备读别名（PCIe 带宽不足）。
剩下的只有在**产品层面**做取舍（例如更小的常驻热集 + 质量让步，或用户已排除的 MTP/speculative）。
本轮如实记录，作为 P6 决策输入。
## 九、P7 起点：4K prefill 的三个基线（同日、同二进制）

| 臂 | prefill | 相对 |
|---|---|---|
| 基线（gate env） | 1.55k | — |
| `+ NINFER_UPLOAD_BATCH=64` | **1.65k** | +6.5% |
| `+ NINFER_UPLOAD_AHEAD=3` | 1.63k | +5.2% |

`NINFER_UPLOAD_BATCH=64` 在 decode 上是 +0.08（噪声），在 prefill 上是 +6.5%——同一个旋钮在两个
相位上价值不同，说明 prefill 的 idle 有一块正是"每层提交次数"。

逐层 `[split]`（`NINFER_SPLIT_TIMING=1`，4,052 token）：

```
第 1 层  layout=24.125ms (set 1.424 | fill 2.494 [ring+roll 2.442 | targets 540.9] | publish 0.288) [refresh=1 runs=3 count=512 hotcap=136 distinct=136 room=49024]
第 2 层  layout= 3.854ms (set 0.276 | fill 0.499 | publish 0.117) [refresh=0 runs=3 distinct=12]
其后各层 layout=0.17–0.23ms (set 0.005 | fill 0.001 | publish 0.068)
```

⇒ 逐层 layout 合计只有约 0.16 s，**不是 idle 的主项**。1.45 s 的空档在别处：
`[split] upload … front=18.3 ms`（约 0.73 s）＋ 首触填充 ＋ 放置展开（v13 记录 8.57 ms × 48 ≈ 0.42 s）。
P7 的下一步就是给这三项各做一次单独计时，而不是继续调 chunk。
## 十、P7 的第二个悬崖：池子开到 17.5 GB，prefill 掉 5 倍

| `NINFER_BUDGET_EXPERT_MB` | resident | expert_pool | 4K prefill |
|---|---|---|---|
| 15,000 | 24,704 | 14,829 MiB | **1.59k** |
| 17,500 | 26,976 | 16,191 MiB | **322.7** |
| 19,000 | 26,976 | 16,191 MiB | 324.5 |

三行里只有池子大小变了：`kv_pages_mb` 都是 1,399、`staging_mb` 都是 1,024、VRAM 从 17,252 到
18,614 MiB 都装得下。但 `[ctl] prefetch` 报的 per-bank 容量从 `pool=16896/bank` 变成
`pool=18432/bank`，随后 prefill 从 1.59k 掉到 322.7。

**机制已解释，这不是新缺陷。** `src/core/memory_budget.h:207-217` 早就记了这一段：

> V13-AV: the auto-sized pool (16499 MiB on this box) makes the window thrash - the same binary
> and the same prompt went 2609 -> 13486 ms prefill with only the pool left to the curve …
> CB-1: 16000 MiB is the decode knee … while 16499 crosses the thrash threshold and loses both sides.

差别在宿主张量：池子从 15,000 涨到 17,500 时，`[budget] pinned split asks 1001 MiB more than the
device has; the pool gives way`，宿主张量从 32,018 MiB（= payload，49,024 槽）掉到 30,657 MiB（46,752 槽）。
**宿主张量低于 payload 就是 P0.8 那个regime**——但这里不是"慢一点"，而是 5 倍：每层都要在
宿主张量里换页。

同日用 4K 提示 + 24 新 token 复测了 CB-1 的两个点：

| `NINFER_BUDGET_EXPERT_MB` | host 槽 | 4K prefill | 4K 后 decode |
|---|---|---|---|
| 15,000 | 49,024（payload 全覆盖） | **1.55k** | 24.3 |
| 16,000（CB-1 的 decode knee） | 47,572 | 1.44k（−7%） | 25.1（+3%） |

⇒ 16,000 用 7% prefill 换 3% decode（24-token 窗口内），**不是** P7 的杠杆；16,500 以上直接掉进
thrash。结论：池子上限 15,000（gate env 已如此），宿主张量必须 ≥ payload，这两条都是硬约束。
## 十一、P7.1：4K 空档的最大项确认是每层 20 ms 的上传 front

`NINFER_SPLIT_TIMING=1` 每 40 次调用打一次平均。4K（4,052 token）第一次统计：

```
[split] upload per-layer prepare=0.036ms wait=7.041ms rebase=0.000ms front=19.913ms
        keys=408 uploaded=408 bytes=254435328 src_ram=11775.2MB src_ssd=0.0MB ondemand=0 ahead=3
```

- **front = 19.9 ms/层 × 41 层 ≈ 0.82 s**，占 1.45 s 空档的 57%，是三项嫌疑里最大的一个；
- 同时 `wait` 只有 7.0 ms（槽位等待），`prepare` 0.036 ms（可忽略）⇒ 慢在"拷贝落地"，不在排队；
- 254,435,328 B / 19.9 ms = **12.8 GB/s**，只有 H2D 探针 22.9 GB/s 的 56%；
- 第一轮统计之后各桶 `front=0.000`、`bytes` 掉到几 MB，但 `src_ssd` 从 0 爬到 **855 MB**、
  `ondemand` 从 0 爬到 **1,607** ⇒ 队列尾部是冷专家按需喂，不是批量上传。

`NINFER_UPLOAD_AHEAD=8/16` 都不改变 `ahead=3`，front 仍是 19.3/18.2 ms ⇒ 这个旋钮不控这条路径，
上限在别处（`fill_ahead_outstanding()` 的封顶）。

**目标算清楚**：整个 4K 需要搬 41 × 254 MB ≈ 10.4 GB，按探针 22.9 GB/s 是 **454 ms**；内核 1.0 s。
两者完全重叠 ⇒ 1.45 s ≈ **2.8k tok/s**，正好是 3,000 的门口。现在的 2.5 s 就是"没重叠"：
0.82 s 的 front 串在内核之间。P7.2 要做的不是提速，而是**把这 0.45 s 藏到 1.0 s 后面**。

## 十二、P7.2 更正：fill 早就是并行的，而且已经在撑住 prefill

上一轮我把 `front` 全算成 fill，据此写下"fill 是单线程、只有 12.8 GB/s"。**实测把它推翻了。**

`NINFER_HOST_FILL_THREADS` 直接决定生死：

| 线程数 | prefill | front / 层 | wait |
|---|---|---|---|
| **1** | **274.9** | 250.6 ms | 209.9 ms |
| 8（默认） | 1.55k | 19.9 ms | 7.1 ms |
| 16 | 1.56k | 19.2 ms | 7.1 ms |

⇒ `fill_parallel()` 早就在跑（`host_expert_residency.h:937-942`，`fill_threads_` 默认 8、
`kParallelFillFloor=32`），把单线程 250 ms/层压到 19.9 ms/层。我上一轮量到的 12.8 GB/s 是
**把 7 ms 的 staging 等待也算进了 254 MB 的迁移里**，算错了分母。

拆开之后：

```
front 19.9 = prepare 0.037 + wait(staging 上一轮拷贝) 7.07 + fill_barrier+ring_publish ≈ 12.9
fill 实际带宽 = 254 MB / 12.9 ms ≈ 19.7 GB/s  ≈ 本机单线程 memcpy 的 19.8
```

- fill 已在本机 memcpy 上限附近，8→16 线程无收益（1.55k → 1.56k），**这条腿没有剩余空间**；
- 真正还能动的是那 **7.1 ms/层 × 41 ≈ 0.29 s 的 staging 轮次等待**（`wait_for_progress` 等的
  是"上一轮"的 staging 拷贝，`expert_cache.cpp:1916` 的 `cudaEventSynchronize`）；
- `front` 里还有约 12.9 ms 的 fill 与设备上传串在一起——它与内核也不重叠。

**P7.3 改为"重叠"而不是"提速"**：让第 N 层的 fill 与第 N-1 层的 MoE 内核同时跑（当前是串行），
并把 staging 轮次做成真正的环（不再等上一轮）。预期收益 0.3 s（staging）＋ 部分 fill 重叠，
对应 1.55k → 1.9–2.2k。3,000 仍需把两段 0.45 s 的搬运全部藏进 1.0 s 内核里，那是 P7.4。
## 十一、按 Strata 的形态重开 P3/P4（2026-12-07）

用户指出"Strata 在本机可以实现该计划的目标"，核对源码后确认：我此前把 P4 判死（"capture 结构性不可行"）
只对**"两级常驻"**成立，而 Strata 走的是另一条路——**设备侧决定，主机不参与**。

### 11.1 Strata 的混合专家到底怎么做

- `engine/src/qwen35/q36_engine.cu:1681 bool use_graph = true;`
- `:1806 bool main_hybrid = false;   // some main layer is hybrid (else only the MTP block is: the decode graph stays)`
  ⇒ 图**只在主层混合时**关闭；"只有 MTP 块在主机上"时图保留。
- `:775 __global__ void k_group_hy(const int32_t* ids, int n_ent, int K_, int n_expert, const int32_t* slot_of, …)`
  `:782 if (slot_of[ids[e]] >= 0) atomicAdd(&cnt[ids[e]], 1);`
  `:789 grp_ptr[g] = (unsigned long long)(blobs + (size_t) slot_of[x] * blob);`
  ⇒ 槽表 `slot_of_d` 在**设备上**，分组内核跳过 `-1`，地址就是 `blobs + slot*blob`。主机不读路由、不下发上传。
- `engine/src/hy4flash/run/hy4_gpu_model.hip.h:822`：tier-1（主机驻留）专家的 `body_off` 被改写成
  "相对 `g.d_sec4` 的（回绕）距离"，于是**内核的 `sec4 + body_off` 寻址不变**，设备直接读 pinned 主机内存。

### 11.2 为什么这条路在本机能到 90 tok/s 量级

按本机实测数据算账（`[layer]` 0.60–0.65 ms/层、内核 9.87 ms/token、133 MB/token、零拷贝读 11.88 GB/s）：

| 量 | 数值 |
|---|---|
| 每层专家字节 | 8 × ~400 KB ≈ 3.2 MB |
| 每层零拷贝读耗时 | 3.2 MB / 11.88 GB/s ≈ **0.27 ms** |
| 每层内核耗时 | 9.87 / 41 ≈ **0.24 ms** |
| 完全重叠后每层 | max(0.27, 0.24) ≈ 0.27 ms |
| 每 token | 41 × 0.27 ≈ **11 ms ≈ 90 tok/s** |

关键差别不是带宽，而是**串行还是重叠**：现在 133 MB 是"先拷到池、再算"，拷与算串行，再加主机每层
0.28 ms 的路由回读，于是 31 ms → 32 tok/s。

### 11.3 因此 P3/P4 的正确形态（重开）

1. **静态落位**（P3）：池与宿主张量各按 rank 静态分配，`slot_of` 常驻设备；一个专家的地址在整个进程内不变
   （设备地址或 pinned 主机地址），这正是 Strata `load_experts_tiered` 做的事。
2. **零拷贝读**（P3）：未进池的专家**不拷**，`body_off` 指向 pinned 区；内核寻址不需要新分支。
3. **设备侧决定**（P4）：分组/槽表全在设备上，主机不读路由 ⇒ 一步之内没有主机同步，图才可捕获
   （`main_hybrid==false` 时 Strata 就是这么留着图的）。
4. 之前测到的"alias 11.88 GB/s 更慢"只否定了**用 alias 替代预取大拷贝**，不否定它在解码里做
   "每层 3.2 MB 的按需读并与其 0.24 ms 计算重叠"。

验收线不变：`host_submit ≤ 12 ms` 且 `wait ≥ 3 ms`（证明 GPU 在等数据，而不是主机在驱动），24-id 逐位。

## 十二、P3.7 静态落位：能装下的才是地址，装不下的仍是流

P3.7 的目标是"专家地址全程不变"：池与宿主张量一次性按 rank 分配，之后任何一层都不再搬动专家，这样解码一步就不需要取宿主的字节，P4.6a 的零拷贝才成立。实现（`NINFER_PLACE_STATIC=1`，默认关闭）：

- `src/core/expert_cache.cpp` 的 `Impl::set_resident` 在静态模式下**第一次调用时装好冻结集，之后每次直接返回 false**：不跑 keep/evict 扫描，不释放槽位，generation 不动，调用方看到 `moved=false` 也就不再重发表。冻结集取本层策略允许座位的 3/4（留 1/4 给当步的漏项），按专家下标等距抽样，确定性且与模型无关。
- `src/models/qwen3_5/execution/host_expert_residency.h` 的 `plan_static_seats()` 把 `NINFER_PLACE_STATIC` 视为同时开启 `NINFER_HOST_STATIC_SEATS`：池这一半冻结了，宿另一半必须一起冻结，否则一半地址仍然是动的。

实测（同一二进制，args `--max-new 96 --greedy --kv-dtype fp8 --max-context 2048`，环境 `NINFER_BUDGET_EXPERT_MB=15000` 等）：

| 配置 | 24-id | decode | 结论 |
|---|---|---|---|
| 默认（关） | 逐位一致 | 21.8（24-token 门禁）/ 32 tok/s（96 token） | 基线未变 |
| `PLACE_STATIC=1` | **逐位一致** | **2.9 tok/s** | 池冻结后漏项走窗口回填，`[tier-backfill] evictions=12832 seats=0` |
| `PLACE_STATIC=1` + `FULL_PIN=1` + 21 GiB | — | **6.9 tok/s** | 别名可达（`dev==host`），但 `[preheat] tier fill … refused: every slot is in flight` |

根因是容量，不是代码：宿主张量要覆盖池装不下的全部专家需要 **49,024 个 1 MiB 槽 ≈ 48 GiB**（`[budget] experts: gpu=24704 host_cache=49024 slots`），而本机的约束是 21–23 GiB。21 GiB 时张量连填满都做不到（`every slot is in flight`），`plan_static_seats` 自己就退回窗口缓存，于是"冻结的池 + 会搬家的张量"= 最坏的组合：漏项既没有稳定地址，也没有充足的搬运通道。

**结论（P3.7 完成，结论为否证）**：本机在 21 GiB 上限下无法为 73,728 个专家建立静态地址空间，`PLACE_STATIC` 保持默认关闭；P4.6a 的"整步 capture + 零拷贝宿主"因此缺少前提，不能按原样开工。可走的路只有两条，都需要重新定目标：
1. 只对"池 24,704 + 张量前 21,000"共约 **45,700（62%）** 的专家做静态地址，其余 38% 继续流式；收益上限由这 62% 决定，仍需 P4.6a 的零拷贝读出。
2. 换更小的量化/模型使 payload ≤ 池 + 张量，也就是回到"装得下"的情形——那时 capture 本来就能开（27B 的实测就是 `host_submit=0.1 ms`）。

## 十三、配对实验推翻 §八：`NINFER_PRED_RING=1` 在本配置下是空操作（P4.8 证伪，2026-12-07）

P4.8 要求"先归属、再复现"。归属的第一步是找环的消费端，结果三处全部被"没有 VRAM 暂存区"挡住：

- **写端** `predict_next_layer`（`src/models/common/text_arch/execution/ffn.cpp:1324-1341`）：
  `pred_ring_write()` 没有 ring buffers 时返回 false，随后直接 `return`——**没有**回落到 S3-1 的
  Device 交接。所以 `PRED_RING=1` 的第一作用是把预测整个关掉，而不是"把交接提前"。
- **落位端** `stage_predicted`（`src/models/common/text_arch/execution/expert_stream.cpp:1749-1766`）：
  `prefetch_region_form() != PrefetchForm::Vram` 即 `return`；本机 decode 的规划恒为 `prefetch_mb=0`
  （§八点一：从池里切区、每 bank 8 槽只剩 8.4 tok/s）。
- **读端** `pred_ring_begin_fetch`（`expert_stream.cpp:2415-2432`）：ring 未分配时早退，只打一行
  `[pf-pred] drain armed with no ring`。

⇒ 不存在"被提前交出的记录集"，也就不存在"被去掉的停顿"。

### 十三点一、六臂筛查：先立噪声地板

六臂各 3 次，独立进程、串行、96 token 贪心、同二进制（`.temp\p48_attrib.ps1`）：

| 臂 | 三次 tok/s | 均值 | 性质 |
|---|---|---|---|
| base | 32.0 / 33.0 / 33.1 | 32.70 | 基线（首跑是冷启动） |
| `PRED_RING=1` | 32.3 / 33.5 / 32.9 | 32.90 | 被检对象 |
| `ROUTE_IDS_PREFETCH=0` | 33.0 / 33.2 / 33.0 | 33.07 | **decode 上语义无操作** |
| `PREFETCH_SIGNAL=prev` | 33.2 / 33.2 / 33.1 | 33.17 | **decode 上语义无操作** |
| ring + hist | 33.0 / 33.3 / 32.9 | 33.07 | — |
| ring + nopipe | 33.3 / 33.0 / 33.2 | 33.17 | — |

两个"语义无操作"臂的依据：`ffn.cpp:1866-1869` 的 `ids_pipeline` 对 decode 层恒为 false（decode 的
`predict_next` 非空、`prefill_plan_enabled()` 默认关，环那一项因此是冗余条件），所以
`ROUTE_IDS_PREFETCH=0` 不改变任何执行；`PREFETCH_SIGNAL=prev` 只经 `stage_history` 影响
`predicted_`，而 `stage_predicted` 无区即早退。它们相对 base 的 **+0.37 / +0.47** 就是噪声地板，
环的 +0.20 落在地板以内。六臂 24-id 全部与基线逐位一致。

### 十三点二、配对实验：真实效应 0.00 ± 0.23 tok/s

六对、逐对交替臂序、先跑一次丢弃的预热（`.temp\p48_pair.ps1`）：

| 对 | off（tok/s） | on（tok/s） | 差 |
|---|---|---|---|
| 1 | 33.0 | 33.2 | +0.20 |
| 2 | 33.1 | 33.3 | +0.20 |
| 3 | 33.4 | 33.3 | −0.10 |
| 4 | 33.4 | 33.1 | −0.30 |
| 5 | 33.3 | 33.1 | −0.20 |
| 6 | 33.2 | 33.4 | +0.20 |

均值 **0.00 tok/s**，sd **0.23**，n=6；六对 24-id 与基线逐位一致。环不是"+2%"，是 **0**。

### 十三点三、原来那 +2.1% 是臂序伪影

本轮丢弃的预热跑 **31.1 tok/s**，随后稳态 **33.0–33.4**：**冷启动那一次比稳态低约 2.1 tok/s（6.4%）**。
这恰好是"关臂"在 §八 交替序列里占据的位置（每对第一臂）。§八 的 off 臂含 31.3 / 32.1 / 32.4，
on 臂最小 32.7——差值方向与"谁先跑"完全一致。⇒ §八 的 +3.1% 与 §八点二的 +2.1% 都是臂序伪影，
不是机制差异。

### 十三点四、处置与协议修正

- **P4.8 结论为证伪**：环保持 opt-in，不作默认（符合 §八点一的兜底）；也**不做**"无条件提前交接"
  ——没有暂存区就没有消费端，把空操作换个位置不会产生收益。
- `ids` 回读与主机预算的结论不受影响：§七 与 §八点四使用的是**同进程内**的 `[stage]` 时间戳分解，
  不依赖跨进程比较；受影响的只有跨进程 A/B 的小差值。
- **A/B 协议（此后所有跨进程对比必须遵守）**：① 先跑一次丢弃的预热；② 臂序逐对交替；
  ③ 报告逐对差的均值与 sd，n≥6 才下结论；④ 单进程内的时间戳分解（`[stage]` / `[route]`）不受此限。
- 复现材料：`.temp/p48_attrib.ps1`、`.temp/p48_pair.ps1`、`.temp/p48/attribution.csv`、
  `.temp/p48/pairs.csv`、`.temp/p48/*.log`。
---

## 十四、启动内存准入守卫（2026-12-08，硬性安全门）

两次整机卡死的共同形态已经查清：`LoadModel` 在主机专家层上申请 **29–30 GiB 的 pinned 块**
（static-seat 形态还是 registered-mapped，即 WDDM 共享预算也要交），而当时空闲物理内存已被
页缓存/残留进程压到 ~11 GiB。分配路径先 `VirtualAlloc(MEM_COMMIT)` 再 `cudaHostRegisterMapped`
整段——commit 压力下这一步把线程全部停在内核等待里（CPU 0、日志停在 `[experts] host tier` 之后），
WDDM 预算耗尽后连桌面一起卡，**只能硬关机**。这不是第一次：上一轮 16:36 的同形态 run 也是同样位置。

结论：**29 GiB 级 pin 不能在机器背不动时"试一试"**。试一次的代价是整机不可恢复，而可接受的
失败形态只有一个——启动前按当前快照明确拒绝。修复落在两层：

### 14.1 纯函数规则（`src/runtime/engine/host_arena_budget.h`）

新增 `HostMemoryFacts{phys_avail_bytes(0=不可测), commit_headroom_bytes(nullopt=不可测)}`，
两个 reserve 是硬编码常量、不是旋钮：

- `kHostGuardPhysicalReserve = 12 GiB`：留给 OS、artifact fill 读穿的页缓存、进程其余部分；
- `kHostGuardCommitReserve = 4 GiB`：留给 staging ring、逐层 KV 页、loader 在 tier 之后的分配。

`host_pin_allowance(facts) = min(phys>12G?phys-12G:0, commit>4G?commit-4G:0)`；
两个都不可测时返回 `UINT64_MAX`（**读不到不等于零，不据此拒绝**）。
`host_pin_admitted(bytes, facts)`、`host_pin_guarded(bytes, facts)` 只做这一条算术：
守卫值 = min(ask, allowance)，**永不放大**。

### 14.2 准入点（`src/runtime/engine/model_instance.cpp`，主机层构造）

快照只取一次（`current_free_host_bytes()` + `current_commit_headroom_bytes()`，日志行
`[ctl] host memory guard: free phys=… | commit headroom=… | allowance=… | pin ask=…`），
所有 pinned 形态（默认前缀 pin、`NINFER_HOST_PIN_GIB`、`NINFER_HOST_FULL_PIN`）共用 `admit_pin()`：

| 形态 | 快照背不动时 |
| --- | --- |
| mapped alias（`NINFER_TIER_ALIAS` / `NINFER_HOST_STATIC_SEATS`） | **拒绝**并给出数字：seat plan 拥有那些 pinned 字节，部分 pin 是坏数据而不是更小 |
| `NINFER_EXPERT_HOST_ARENA_MB` 显式命名 | **拒绝**（P0.3：命名的实验不得静默换尺寸） |
| 默认 pinned（plain） | 打印一行守卫日志，改用 **pageable 块**（只占地址空间、无 Device alias），不 attempt pin |

pageable 回退的 commit 是逐槽的，失败会以 `host expert arena: commit failed` 干净抛出，
不会停在驱动里。

### 14.3 为什么这是"逻辑修复"而不是调参

- 守卫只**减小** ask，不改变健康机器上的任何布局：50 GiB 空闲时 allowance = 38 GiB ≥ 29.97 GiB
  ask，static 臂照旧 49,024 个座位、`device_accessible=1`。
- 拒绝发生在分配**之前**，因此不会再出现"提交了几十 GiB 才发现背不动"的不可恢复态。
- 无平台快照（非 Windows 或查询失败）时行为与旧版完全一致（保留全量 ask），不会把不可测读成零。

### 14.4 验证

- 新增单测（`tests/runtime/test_host_arena_budget.cpp`，纯 CPU）：健康快照接受 29 GiB、拒绝 40 GiB；
  空闲 11 GiB → allowance 0、拒绝任何 pin；commit 6 GiB → allowance 2 GiB；reserve 边界精确；
  双不可测 → 保留全量 ask；commit 不可测时仍受物理 RAM 约束；guarded 永不放大。`ninfer_host_arena_budget_test` → `ok`。
- 引擎全量重编译通过（`build-win\apps\ninfer.exe` 2026-12-08 17:35）。
- **GPU 实测被阻断**：本轮两次整机卡死留下的 `ninfer.exe` 进程（PID 8168/42524）无法回收，
  桌面处于"无法关机"状态；按用户要求先完成逻辑修复，不在该状态下继续 GPU 实验。
  恢复后第一件事：默认臂 + static 臂各 96 token（必须看到 `[ctl] host memory guard` 行数字），
  再 `gate3.ps1 -Ppl`，PPL 阈值 1200 s。

## 十五、启动期 I/O 死锁加固（V13-AU，2026-12-08 深夜）

**现象**：本机第三次整机卡死。22:15:53 启动的 512-token static 臂（与 22:0x 成功的 96 臂同二进制、同 env）在
`[host] arena mapped bytes=30486102016 … device_accessible=1 (preallocated)` 后停止输出；13 线程停在
Wait/UserRequest 与 EventPairLow，CPU 7.6 s 后不动，ws 34.6 GB；`taskkill /F` 返回 SUCCESS 但进程对象与 CUDA
上下文残留（`nvidia-smi` 仍列 pid 36936、20,957/24,564 MiB），桌面只能硬关机。此前 12:39 PPL 臂、16:36 与 17:0x
两次同形态。

**根因（代码级）**：`src/artifact/file_io.cpp` 的 overlapped 读全部用 `GetOverlappedResult(…, TRUE)` 无限等待；
`fill_entries_deep` 的早退路径把在飞读留在 `DirectReadState` 里，其析构同样无限 join。卷一旦短暂不完成 I/O，
线程永久阻塞在驱动里 ⇒ 进程杀不掉、显存上下文不释放 ⇒ 整机只能硬关机。`[preheat]` 每次启动读 28 GB，是这条
路径的最大用户。

**修复**：① `complete_lane_read`/`complete_direct_read`/`complete_random_read` 改为有界 join：先
`GetOverlappedResult(FALSE)`，未完成则 `WaitForSingleObject(event, timeout)`（`NINFER_IO_JOIN_TIMEOUT_MS`，
默认 60 s，钳制 1 s–1 h）；超时 `CancelIoEx` 后抛 `ArtifactTimeoutError`。② `DirectReadState` 析构同样有界：
cancel 后 5 s 仍不退出则**故意泄漏**该状态（内核可能还在写目标缓冲），绝不阻塞析构线程。③ `fill_entries_deep`
遇 `ArtifactTimeoutError` 先 `cancel_lane_read` 清空在飞读再重抛（不再走 `return 0` 回退）。④ `model_instance.cpp`
preheat 对 I/O 超时打印 `[preheat] fatal:` 并重抛（不再逐 bank 重试同一块坏死设备），并新增
`[preheat] begin: N banks` 与每 bank `[preheat] bank i/N: rows` 进度行——下次若再停，日志最后一行即停点。

**验证（截至提交）**：`ninfer` 全量重编译 EXIT=0、`audit_model_boundaries` 0 violation。**GPU 实测待重启**：
重启后先 `NINFER_HOST_FILL_THREADS=1 NINFER_IO_JOIN_TIMEOUT_MS=15000` 跑 96 smoke → 512 →
`gate3 -Model all -Ppl`，96/512 ids 逐位与门禁全绿后把 P4.2f 登记为完成。
**实测（2026-12-08 23:0x，重启恢复后）**：static+wg 96 smoke 全程 `[preheat] bank i/144` → `144/144`，`[pivot] … total=2579.9 ms`，`[graph] capture measured +29.8 MiB (allowance 12.0 MiB: exceeded by 17.8 MiB)`，`prefill 53.8 / decode 58.8 tok/s`，ids `631CC9FD…EDE` 逐位；512 臂 `prefill 55.2 / decode 61.1`、tail6 15.6 ms、ids `4BAF6CB2…CCA0` 逐位（此前同臂在 preheat 后 0 日志挂死）。`gate3 -Model all -Ppl` → **GATE OK**（22.4 / 216.5 / 42.2 exact，PPL 58.1452 dump `e54f9cb1…`）；`gate_tests` 6/6 PASS；无残留进程。代价：`NINFER_HOST_FILL_THREADS=1` 时 preheat 30.6–32.0 s（0.92–0.96 GB/s）；默认多线程待后续 A/B（修复保证任何 stall 都会以超时错误退出而不是阻塞）。

## 十六、PLE 窗口唤醒：把 `sleep_for(200µs)` 换成条件变量（P4.4a，2026-12-09 凌晨）

**背景**：P4.3'' 窗口图把 `host_submit` 从 10–19 ms 降到 2–8 ms 后，eager 与 wg 臂的核间隙
`gap=5.83 ms` 成为第一目标（§6.10 kernel 预算）。按「层边界 / kernel 前后 / host 段」切分后，
4–5.5 ms 全部落在 `program.submit` 到第一个 kernel 之前，其中 PLE staging（窗口准备+上传）占 ~4 ms；
kernel 之间只有 1–2 µs。

**测量（临时探针，已回滚）**：`[ple-t]` 显示 decode 窗 `seal+wait` 3–6 ms；再加 worker 侧追踪
（`[ple-w] seal->ready`）发现 **worker 本身只用 0.01–1.3 ms**（prefill 窗 3.9–7.4 ms），矛盾指向
调用侧等待。最终一击：`[ple-t] polls=1 slept=13.055 ms` —— `ensure_ready` 的
`std::this_thread::sleep_for(std::chrono::microseconds(200))` 在 Windows 默认计时器粒度下实际睡
**1–15.6 ms**。PLE staging 的"3–6 ms"主要是这一觉，不是读盘、不是哈希、不是上传。
排除项：`NINFER_PLE_DIRECT_IO=1`/关 prefetch 均中性（58.5/57.2 tok/s，基线同级）；R: 卷 4 KiB
随机 buffered 读实测 97 µs/次，磁盘不是来源；windows 统计（rows=16/窗）与热点命中一致。

**修复**：`PlePrepareService` 增加 `std::condition_variable status_cv`（tick 的状态迁移、Failed、
停 worker、`cancel()` 都 `notify_all`），新增 `PleWindowSnapshot wait(PleTicket, timeout_us)`
（`wait_for` 谓词：`status != Preparing`）；`ensure_ready` 改调 `gpu_->host().wait(*ticket_, 1000)`
并删掉 200 µs 轮询。1 ms 超时只作为坏 worker 的兜底，不再是稳态路径。

**实测（static 永久划分 + profile_long + 新 v6 工件）**：

| 臂 | 修复前 | 修复后 | ids |
|---|---|---|---|
| 96-token wg | 58.0 tok/s（submit 4.6–5.0 ms） | **84.6 tok/s**（submit 0.3–0.4 ms、token 10.7–11.2 ms） | `631CC9FD…EDE` 逐位 |
| 512-token wg | 61.1 tok/s（submit ~4.6 ms） | **96.0 tok/s**（submit 0.1–0.2 ms、token 9.3–9.9 ms） | `4BAF6CB2…CCA0` 逐位 |
| 96-token 真 eager | 58.1/60 tok/s | **77.9 tok/s**（submit 5.8–6.4 ms） | `631CC9FD…EDE` 逐位 |

门禁：`gate3.ps1 -Model all -Ppl` **GATE OK**（qwen4exp 24.0 / moe35b 230.4 / dense27b 50.8，
PPL 58.1452 dump `e54f9cb14ec24e33`）；`gate_tests.ps1` 6/6 PASS；`audit_model_boundaries` 0 violation。
注意 A/B 口径：`NINFER_WINDOW_GRAPH=0` 仍算"设了变量"（`getenv` 非空即开窗口图通道），真 eager 臂必须
**不设该变量**。

**剩余**：WG 臂 wg512 已达 96.0 tok/s（约 9.6 ms/token），离 100 tok/s 还差 ~3.5%；下一步按 §6.10
预算走 kernel 时间（lin_group 1.61 ms/轮、gate_up+down 2.69 ms/轮、q5_simt 1.06 ms/轮），并补
`NINFER_HOST_FILL_THREADS` 默认多线程 preheat A/B（当前单线程 30–32 s 只影响启动）。

## 十七、P4.4a 之后：真基线、`FUSED_ROUTE` 否证、MoE 预热斜坡（P4.4b，2026-12-09 上午）

**A. 真基线与环境修正（重要）**：§16 的 96.0 用的是 handover §1 的旧 env（`NINFER_BUDGET_EXPERT_MB=15000`、
`NINFER_HOST_ARENA_GIB=32`、`NINFER_HOST_PIN_GIB=29`）。上一会话 0:11 的 a4 残局用的是**默认 budget 16000**
（`[budget][split] pool=16000`、gpu=26156 experts、host tier payload 28282 MiB），本轮逐对交替证实它更快：
旧 env 96.0–97.0（且 14 次里 3 次早期 `0xC0000409`）、默认 env **97.3–98.3（mean 97.59）**。
⇒ handover §1 的 static env 快照更新为**不要覆盖 budget/arena/pin**；本轮全部数据用默认 env。

**B. `NINFER_FUSED_ROUTE` 否证**：a4 残局（0:11）base 98.3 / fused 99.6 是单次噪声。逐对交替 n=6
（每对顺序交替、先丢 1 对、默认 env）：Δ = **+0.03 ± 0.45 tok/s**（每对 −0.30/−0.10/−0.10/0.00/+0.90/−0.10/−0.40），
ids 每对逐位一致（`4BAF6CB2…CCA0`）。⇒ 路由三合一在窗口图+静态臂上中性，保持 opt-in，不再投入。

**C. `NINFER_HOST_FILL_THREADS`（P4.2f 遗留 A/B）关闭**：默认多线程实测 `[preheat] tier fill: 47572 rows,
27273 MiB, 4.70 s (6.08 GB/s)`，对比单线程 30.6–32.0 s（0.92–0.96 GB/s；本轮同二进制复测 33.34 s / 0.86 GB/s）⇒ **~7×**，启动代价 ~30 s → ~4.7 s。
本轮 ~25 次默认线程引擎运行（96/512/eager/nsys/配对）0 挂死 0 卡死；**不要再设 `FILL_THREADS=1`**。

**D. 旧 env 稳定性疑点**：旧 env 臂（15000/32/29）14 次运行 3 次在 `[rope]` 后、`[ctl] host tier` 前以
`0xC0000409`（STATUS_STACK_BUFFER_OVERRUN，`std::terminate` 路径）终止；默认 env 14/14 正常。样本太小不能定因，
但默认 env 更稳，跑量优先默认 env。

**E. 新真基线（默认 env + static + profile_long + wg，512 臂 212 ids）**：`decode speed` 97.3–98.3、
`[stage]` tail3 token **9.4–9.5 ms**、ids `4BAF6CB2…CCA0` 逐位；`[preheat]` 4.70 s。
新 nsys（`.temp/p48/cur512.sqlite`，`--cuda-graph-trace=node`）：稳态 window 10.6–11.2 ms（nsys 口径含
graph launch ~0.9 ms）、kernel busy 9.3–9.8 ms、gaps 1.39 ms（first 0.34 + inter-kernel 1.01 + tail 0.05）。
kernel 预算（ms/token，late/steady）：`lin_group` 1.767、`gate_up` 1.246、`down` 0.909、q5_rowsplit 1.015、
`hc::mix` 0.913、`bf16_a16_gemv` 0.823、`pair_tail` 0.762、`select_routes` 0.425、`router_vector` 0.197、
`hc::norm` 0.230、其余 <0.2；合计 9.33。与 §6.10 对照：Q6_K/P4.4a 后 MoE 已从 2.69 降到稳态 **2.16**。

**F. 新发现：decode 前 ~120 token 的 MoE 预热斜坡（本轮最大可动项）**：同一 run 里 per-kernel
early(rounds 10–40) vs late(150–180)：**gate_up 1.797→1.246（−0.55）、down 2.066→0.909（−1.16）**，其余 kernel
全部持平（差 <0.02）。`[stage]` 窗口 token 由 12.9/11.8/12.0 单调降到第 15 窗（round≈120）的 9.4–9.5 并保持；
`decode speed` 用全 run 平均（10.22 ms）⇒ 97.7，而尾部稳态 9.4–9.5 ms ≈ **105–106 tok/s**——**差额全部是这段斜坡**。
eager 臂（不设 `NINFER_WINDOW_GRAPH`）同样有斜坡（14.5→10.8–11.0 ms）⇒ 与窗口图/捕获无关，是 device 侧。
候选原因（按怀疑度）：① host-tier 专家读经 PCIe 的页/链路预热（static 臂 49k host slot 中非 profile 命中部分由
设备按地址读）；② seat 表/expand 早期发布；③ GPU 侧页表 TLB 冷。`NINFER_HOST_LEG=0` 诊断臂在 static+wg 下直接
`0xC0000409` 早期终止（未支持形态，勿再试）。下一步先做斜坡归因：把 host-leg 读字节/命中按 token 打印
（`NINFER_MOE_BLOCK_DEBUG` 的 `up_jobs_gbs/down_gbs` 在 decode 是死字段，先修它；或把 `[split-form]` 的
addressable 统计扩到 all-resident 的 host 命中计数）。

**G. a2 重新开闸（此前"MoE decode 已穷举"引错 ledger）**：ledger 224–233 是 **prefill 的 tensor-core item**
（decode `tokens=1` 根本不走 MMA，`row_block_applies` 要求 tokens≥47），decode 只调过 tile 与 gate/up 合发。
按 `src/ops/moe/ggml/ggml_experts.cu` 的实测带宽：gate_up **366 GB/s**（36% roofline）、down **246 GB/s**（24%）、
合计 311 GB/s（roofline 下限 0.83 ms vs 现 2.16）。位级可行的方向（均 bit-exact）：
1. down：10 个 slot 的 dot 串行、lane 20–31 空转（K=640/32=20 组）。两个 slot 的 dot 并行 in-flight、按 slot 顺序
   做同样的 FFMA 折叠即可保序 ⇒ 预期 1.2–1.5×；
2. gate/up：2 个 i-row/warp（4 链）复用已有 `warp_row_dot_two`（注释保证 bit-equality）⇒ 1.1–1.25×；
3. `dot32<3..10>` per-lane 组加载向量化（8/16 B 一次取替代 8–19 次 byte load）⇒ 1.1–1.35×，整数等价
   （a1 Q6_K 先例：41.7%→95.8% roofline、`max_abs_error=0`）；共享头同时给 ggml_linear/linear_group，需两处 A/B。
**decode MMA 不可行**：int8 量化 x + 不同累加/舍入 ⇒ 非逐位；8-route n-tile 在 tokens=1 时 8× 冗余。
每项独立 A/B + 96/512 逐位 + gate3，回滚阈值仍 >2%。

## 十八、2026-12-09 上午续：pool 17500 的 A/B 部分结果 + preheat 卡死复发（P4.2f 缺口）

**A. expert pool 17500 的 A/B（跨 3 个 boot 累计 10 对，全部为正；2026-12-09 11:0x 应用）**：在 P4.4b
默认臂上把 `NINFER_BUDGET_EXPERT_MB` 由 16000 抬到 17500（planner 上限 = 17455；gpu experts 26156→28428、
host tier payload 28282→27047 MiB、preheat 4.70→4.4 s）。逐对交替（每轮先丢第 1 对）：

| 轮次（boot） | 有效对 | Δ tok/s |
|---|---|---|
| 12-09 上午（boot2 前） | 4 | +1.4 / +1.8 / +2.3 / +1.9（mean **+1.85 ± 0.37**） |
| 09:0x（boot2） | 2 | +1.1 / +1.6 |
| 10:37（boot3，HEAD db5cde7f6，5 对） | 4 | +1.5 / +1.6 / +1.1 / +0.4（mean **+1.15 ± 0.54**） |

**10/10 对全部为正，累计均值 ≈ +1.4–1.5 tok/s**；尾部 token 9.90 vs 9.93（几乎不变），改善集中在前段窗口
（13.5/12.1/12.3 → 13.1/11.6/11.8）与 prefill（69.8→74.3 tok/s）⇒ 更大 VRAM 池 = 更少 host-tier 读，
同时削弱 §十七 F 的预热斜坡。**注意绝对基线随 boot 漂移**（同 env 08:03 97.6–97.9、08:25/10:37 94.3–95.1），
所以必须逐对交替，Δ 仍有效。**应用（用户决定，2026-12-09 11:0x）**：static 臂 canonical recipe 固定
`NINFER_BUDGET_EXPERT_MB=17500`（见 handover §1）；不改代码默认值（现 16000 是 CB-1 的 non-static prefill
拐点，真要改默认需在 non-static 臂单独 A/B）。**遗留**：10:41 第 6 对 big 臂再次在 `[preheat] bank 105/144`
stall 且**没有** `[preheat] fatal:`（见 §19 H，属 P4.2i），因此 2×n=6 的第二次完整 session 未跑，按累计 10 对
+ 用户决定直接应用。

**B. preheat 卡死复发（P4.2f 缺口，2026-12-09 08:29）**：A/B 第 6 对在 `[preheat] bank 70/144` 后停住，
log **没有** `[preheat] fatal:`。进程状态：tasklist 仍见 ninfer.exe PID 42844（WS 31.7 GB、466 handles），
taskkill 报"没有运行实例"；`TerminateProcess` 失败、`NtTerminateProcess` 返回
**0xC000010A = STATUS_PROCESS_IS_TERMINATING** ⇒ 进程卡在**终止过程中的挂起内核 I/O**；GPU 上下文
22.7/24.5 GiB 未释放（之后所有 GPU 测量不可用），R: 卷探活正常。构件盘的物理位置：R: = **ZHITAI
TiPlus9100 2 TB 裸 NVMe**（非存储池；H: 仓库盘才是 Storage Space）。本 boot 已跑 ~25 次引擎、每次
preheat 读 26–28 GB（约 700 GB/小时）后出现该 stall。

代码缺口（`host_expert_residency.h::fill_parallel`，1386–1450）：
1. **worker 线程异常未捕获**：P4.2f 的有界 join 在 60 s 后抛 `ArtifactTimeoutError`，它从 `deep_slice`
   （std::thread）逃出 ⇒ `std::terminate`，主线程永远打不出 `[preheat] fatal:`——与"log 无 fatal、进程
   以 terminate 路径结束"一致。**已实现修复（工作区未提交）**：每 worker 的第一个异常存进
   `std::exception_ptr` 数组，join 后主线程 `std::rethrow_exception`（类型保留 ⇒ `is_io_timeout` 仍触发
   `[preheat] fatal:`）。补丁归档 `.temp/p48/p42f-fill-failfast-wip.patch`；因僵尸进程锁住
   `build-win\apps\ninfer.exe`，链接失败（LNK1104），**待重启后编译+实测**。
2. 若 `CancelIoEx` 无法让驱动 retire 在飞读（`file_io.cpp:698-703` 的注释已预见到），内核 I/O 永久
   pending ⇒ 进程终止/删除都卡死，本机不可杀、只能重启。这是平台级缺口，用户态无可靠补救；修复 (1)
   至少让下一次 stall 留下 `[preheat] fatal:` 并走 throw 路径，而不是 `std::terminate`。

操作建议：① 重启后先确认无 ninfer 进程、GPU 干净再跑；② 同一 boot 内控制引擎启动次数（A/B 用更长
生成/更少 run），轮次间隔 ≥10 s；③ 出现 stall 先看最后一行 bank，别反复 taskkill（只会制造
STATUS_PROCESS_IS_TERMINATING 僵尸）；④ 若复发频繁，用另一块物理盘存 artifact 做对照（H: 是 Storage
Space、E:/G: 待查）。

## 十九、P4.2g 修复的现场验证与 R: 盘的复发形态（2026-12-09 09:0x）

**A. P4.2g 修复在失败路径上验证通过**：重启后（08:58）先建好的二进制跑了 5 个引擎（1 次基线 + 4 次
A/B），第 6 次启动在 `[preheat] bank 44/144` 之后打出
`[preheat] fatal: R:\model\...v6.ninfer: lane read did not complete within 60000 ms; cancelled instead of
blocking the load`——这是修复前从未出现过的行（旧行为是 worker 里 terminate，主线程无 fatal）。说明
`fill_parallel` 的 worker 异常经 `exception_ptr` 回主线程 rethrow 的逻辑生效。日志随后
`[tier-backfill] done …`、`warning: startup attempt failed | finalizing target | 8m 55.8s`。

**B. 但仍有两件事没有解决**：
1. **进程 teardown 依旧会卡在 pending I/O 上**：该进程（PID 41004）在 `finalizing target` 后 5 分钟仍未退出，
   `taskkill /F` 报 SUCCESS 但对象残留（3.5 GB WS、GPU 5.68 GiB 上下文未释放），与 §十八 B 的
   STATUS_PROCESS_IS_TERMINATING 同一形态。⇒ 修复让失败可见、避免了 std::terminate，但**"卷不 retire
   在飞读"时进程仍不可杀**；唯一恢复仍是重启。这次 teardown 只占 3.5 GB RAM（上次 31.7 GB），因为失败发生
   在 preheat 早期（bank 44）而不是最后。
2. **R: 盘的退化是"累计读量"型**：本 boot 前 5 个引擎正常（每次 preheat 读 ~26 GB，共 ~130 GB）；第 6 次
   启动时盘已经处于"读非常慢"的状态——banks 1–44 走了约 8 分钟才到 60 s 超时（不是单次突然 stall），之后
   另一进程（robocopy，验证 E: 拷贝方案）256 MB 读也超时。期间 Windows System 日志**没有任何 disk/Ntfs/
   stornvme 错误事件**。盘是 ZHITAI TiPlus9100 2 TB 裸 NVMe（disk 6，非存储池；E: 是 TiPro7000）。

**C. 操作与代码应对（下次重启后按序做）**：
1. **先跑门禁再跑 A/B**：重启后盘是新鲜的，先做 build + 1 次基线 + gate3/gate_tests/audit（约 4–5 个引擎），
   再跑多引擎 A/B；这样即使之后盘退化，门禁已经拿到。
2. **A/B 用低读量启动**：`NINFER_HOST_PRELOAD=0` 恢复 lazy tier（`model_instance.cpp:789`，注释明确是官方
   回退开关），启动只读权重、不读 26 GB 补集；A/B 脚本 `.temp/p48/ab_preload.py`（base vs lazy，含 sha 门禁）。
   若 lazy 的 decode 可接受，就以它作为盘不稳定期的运行形态。
3. **低并发 fill**：`NINFER_HOST_FILL_THREADS`（1–16，默认 8）× `NINFER_HOST_FILL_DEPTH`（1–64，默认 32）
   是现成旋钮（`host_expert_residency.h:216-226`）；A/B 脚本 `.temp/p48/ab_fill.py`（默认 vs 2×8），量
   preheat 时间与 fatal 是否消失。
4. 清僵尸/彻底恢复：重启；**不要**在退化后反复 taskkill 或继续读 R:（只会多造几个不可杀进程）。
5. E: 拷贝方案（TiPro7000，635 GB 空闲）保留为最后手段；本轮按用户要求**未执行**拷贝。

**D. 记录**：本轮 R: 退化期间写文档/脚本为纯 CPU 工作，未再启动引擎；GPU 上下文 5.68 GiB 由僵尸占用，
静态臂（28 GiB pin）与任何需读 R: 的运行都不可用，直到重启。

**E. 同一 CPU 窗口写好的下一批代码/脚本（工作区，待重启后 A/B+门禁）**：
1. **P4.2g 修复**（`host_expert_residency.h::fill_parallel`）：worker 异常 → `exception_ptr` → join 后主线程
   rethrow；已编译 + 失败路径现场验证（见 A）。
2. **MoE decode down 的 opt-in ILP item**（`NINFER_MOE_DOWN_ILP`，`ggml_experts.cu`
   `routed_swiglu_down_kernel`）：新增 `warp_row_dot_two_slots`（两个 slot 的 dot 用各自 x 并行 in-flight，
   每 dot 的 lane→group 映射与 shuffle 树不变），折叠仍用同序 `__fmaf_rn` ⇒ **逐位等价**；默认关，开关从
   host 传入 kernel。预期 down 由 0.91–1.29 ms 降 1.2–1.5×（§17 G 第 1 条）。**编译通过**，A/B 脚本
   `.temp/p48/ab_downilp.py`（base vs ILP，sha 硬门禁 + tail）。
3. 盘不稳期的启动 A/B：`.temp/p48/ab_preload.py`（`NINFER_HOST_PRELOAD=0` lazy tier）与
   `.temp/p48/ab_fill.py`（默认 fill vs 2 lanes × depth 8）。
4. 全部工作区改动归档 `.temp/p48/wip-fill-fix-and-moe-down-ilp.patch`（16 KB）；成功路径门禁（96/512 ids、
   gate3/PPL、gate_tests、audit）在重启后与 code 一起提交。
5. **`[moe-block]` 的 decode 空字段补齐**：`ggml_experts.cu` 的 block_debug 在非 grouped 路径补上
   `routed = used = actual = tokens*top_k` 与 down bytes ⇒ decode 行不再打 0.00 GB/s（§17 F-① 斜坡归因的
   第一步）。编译通过。
6. **CUDA 收尾两条 `cudaFreeHost` 噪音：根因已钉死并修复（P4.2h，2026-12-09 10:1x）**：每条正常运行
   日志末尾固定两行 `CUDA cleanup failed during cudaFreeHost: cudaErrorDevicesUnavailable: ...`，来自
   `src/core/arena.cu`（`PinnedHostBuffer` 析构）。诊断（`NINFER_PIN_TRACE=1` + 失败行带大小）定位到
   **`ffn.cpp::RouteIdsPipeline`**：它有 `std::unique_ptr<PinnedHostBuffer> slot[2]`，且以
   `static thread_local` 存在于**引擎 worker 线程**上；worker 线程退出时 thread_local 析构，此时 CUDA
   runtime 的线程本地状态已经拆掉，`cudaFreeHost` 返回 `cudaErrorDevicesUnavailable`。证据：两条失败都在
   **worker 线程**（pin trace 线程号 ≠ 主线程），失败行 `(0 MiB buffer)`（route-ids 缓冲 <1 MiB），且紧接在
   主线程的其它 pinned free（480/5 MiB…）之前——后者全部成功，说明设备本身仍可用，问题只在"线程退出时
   才析构的 thread_local"这一时序。修复：`RouteIdsPipeline` 加析构函数，在 thread 退出时 `release()` 两个
   slot 而不 `cudaFreeHost`（小缓冲、进程/线程即将退出，OS 回收；与 `host_partial.h` 的既有先例一致）。
   **验证**：24/96/512/PPL 四次运行日志 `CUDA cleanup failed` 计数均为 **0**；96 ids `631CC9FD…DAEDE`、
   512 ids `4BAF6CB2…CCA0`、PPL 58.1452 不受影响。
7. **本轮门禁（同一 WIP 构建，2026-12-09 10:1x，本 boot 共 8 次引擎启动，无 stall）**：
   `gate3.ps1 -Model all` **PASS**（qwen4exp ids exact / decode 23.2、moe35b exact / 236.5、dense27b
   exact / 46.9）；PPL 按 gate3 的 `PplGate` 原命令/env/期望手动复跑（为减少引擎启动）→ **58.1452**
   （gate 58.1452，delta 0.0000%）、dump sha `e54f9cb14ec24e33…` 命中；static 96 臂 sha256
   `631CC9FD672584F6…DAEDE` 逐位、decode 89.1；static 512 臂 ids `4BAF6CB2…CCA0` 逐位、decode 94.5；
   `gate_tests.ps1` **6/6 PASS**、`audit_model_boundaries` **0 violation**。preheat 3.84–4.26 s（盘健康），
   所有运行均自然退出、无 fatal/无残留进程。

**F. 2026-12-09 10:41 preheat stall 复发：P4.2g 不覆盖的路径（P4.2i，待硬化）**：pool-17500 确认 A/B
（HEAD `db5cde7f6`，boot3 第 19 次引擎启动）在 `[preheat] bank 105/144` 后停住，日志**没有**
`[preheat] fatal:`——即 **P4.2g 修好的 lane-read 60 s 超时没有触发/没有走到**。进程随后进入
terminating 僵尸（tasklist 31.7 GB WS；`Get-Process` 已找不到运行实例；GPU 上下文 22.7 GB 约 20 分钟后才释放，
但僵尸仍占 ~21 GB 物理内存 ⇒ static 臂 pin 被 P4.2e 守卫拒绝，必须重启）。候选路径（均**无有界等待**）：
① `fill_parallel` 的 fallback `copy_slice` 从 **memory-mapped artifact view** memcpy（`span.source` 冷页
page-in 无超时、不可取消；进程终止也因此卡死，与早期 0xC0000409/STATUS_PROCESS_IS_TERMINATING 同形态）；
② `ArtifactExpertReader::spans()` / `resolve()` 读 mapped 元数据引发的 page-in；③ `InputFile::read_exact`
的同步 `ReadFile`（非 overlapped、无超时）。硬化方向：preheat 阶段禁用 mapped fallback（改为全 direct/lane
路径并在失败时直接 fatal）、或为同步 ReadFile 改 overlapped+有界等待、或把 artifact 换到非退化盘。
操作侧本轮已按用户要求执行：引擎全部自然退出、无杀脚本时引擎在跑；stall 后只在确认引擎无运行实例后才停掉
挂住的驱动脚本；同一 boot 引擎启动次数 19 后出现 stall（boot1 ~25、boot2 ~6，累计读量型）。

## 二十、2026-12-09 11:3x–11:4x：MoE down ILP 否证 + startup-headroom 杠杆应用（low-fill 运行协议）

**A. 运行协议：低并发 fill（本 boot 29 次引擎、0 stall）**：`NINFER_HOST_FILL_THREADS=2` +
`NINFER_HOST_FILL_DEPTH=8` 时 preheat **4.06–4.36 s**，与默认 8×32 的 4.2–4.5 s 相同（fill 是盘带宽
瓶颈、不是并发）。本 boot 11:28–11:44 共 **29 次引擎启动**（ILP 14 + headroom 14 + 锚点 2 + tilt 探针 1）
**无 stall、无 `[preheat] fatal`、无 `CUDA cleanup failed`**。多引擎 A/B 默认改用这组 fill 参数（只影响启动）。

**B. MoE down ILP（P4.4d）否证**：`NINFER_MOE_DOWN_ILP=1` vs base，低频 fill，n=6 逐对（14 次引擎）：
Δ = **−0.50 / −0.60 / −0.60 / −1.80 / −1.10 / −0.20** ⇒ **mean −0.80 ± 0.54 tok/s（6 对全负）**，
ids 每对逐位（`4BAF6CB2…CCA0`）。两个 slot 并行 dot 在这颗 SM 上反而更慢（双 x 读 + 寄存器压力 >
shuffle 链重叠收益）⇒ 开关保持默认关，登记 P4.4d 否证，代码保留作参考。

**C. startup-headroom 杠杆（已应用）**：base = ask 17500（pool 17455、默认 headroom 1024）vs head =
ask 19000 + `--startup-planning-headroom-mib 256`（planner 落 **pool 18223**；gpu experts 29966 vs 28428、
host tier payload 26209 vs 27047 MiB、preheat 4.07 vs 4.15 s），低频 fill，n=6 逐对：
Δ = **+0.70/+0.30/+1.00/+0.00/+0.80/+0.80 ⇒ mean +0.60 ± 0.37 tok/s（5/6 正、1 平）**，ids 每对逐位。
图捕获实测 16.7 MiB（超计划 allowance 4.7 MiB，但 safety 256 MiB 足够）。**应用**：static 臂 recipe 改
`NINFER_BUDGET_EXPERT_MB=19000` + `--startup-planning-headroom-mib 256`（handover §1）；新配方锚点：
96 ids `631CC9FD…DAEDE`（decode 92.7）、512 ids `4BAF6CB2…CCA0`（decode **97.1**）、cleanup/fatal 0。

**D. 斜坡归因第一轮（`[moe-block]` eager 探针）**：eager 24-token + `NINFER_MOE_BLOCK_DEBUG=1`
（window graph 内不能带 sync 探针）。解码 token 1 起 up/down 字节恒定（11.12 / 6.32 MB/层），token≥2 的
up GB/s 355–395、down 200–267；**early（token 1–5）与 late（21–24）没有系统性差异**（token 0 是 prefill
末块：55 columns、up 152.7 MB，非 decode）。⇒ eager 臂上**没有"早期 host 读更多"的信号**；wg 臂残留的
12.9→9.8 ms 窗口斜坡更可能是 **pivot（2.4 s CPU 段）后 GPU 时钟/功耗回升**——prefill+decode 之外所有
kernel 持平、eager 探针无 GB/s 差。下一步用 200 ms 粒度时钟采样与 stage 窗口对齐确认（1 次引擎）；确认后
把斜坡降级为"环境瞬态"，不再作为 kernel 优化目标。
**E. q5 小 GEMV CTA 宽度实验（P4.4f，中性 → 不采纳）**：q5 的 small-T SIMT 路线原本固定 8 rows/CTA；
把 rows/CTA 模板化后新增 **r4（640 CTAs vs 320）** opt-in `NINFER_Q5_R4=1`，用于 Qwen4Exp GDN 的
36 次/token [2560,6144] T=1 GEMV（行内 K 归约顺序不变 ⇒ 逐位）。低频 fill + canonical recipe，n=6 逐对：
Δ = +0.30/−0.10/−0.20/+0.20/+0.10/−0.40/−0.40 ⇒ **mean −0.08±0.26 tok/s（中性）**，ids 每对逐位
（`4BAF6CB2…`）⇒ 开关默认关、代码保留作 tuning 点。

**F. 同一 boot 内的机器状态漂移（测量协议修正，重要）**：11:36–11:42 的 headroom A/B 同 recipe 是
decode **95.7–97.1**、tail **9.80–9.93**；11:52–11:57 的 q5r4 A/B 同 recipe 变成 decode **100.8–101.4**、
tail **9.40–9.53**（约 +4.5%，同一次 boot、间隔 ~40 min 持续负载）。⇒ ① 绝对 decode 数字必须标注
boot/升频状态，"100 tok/s 已达成"只在升频状态成立，不能与早期 97.x 混比；② A/B 只看配对 Δ（本轮配对
仍有效）；③ 今后 A/B 先跑 2–3 个 warm-up 引擎再开始记对，或把全部对放在同一状态窗口内；④ 升频状态下
canonical recipe 已到 **decode 101 / 稳态 tail 9.4–9.5 ms（≈105–106 tok/s）**。

## 二十一、2026-12-09 13:2x：P4.2i host-fill 硬化 + 斜坡归因第二轮（nsys 逐 kernel）

**A. P4.2i：preheat 的读全部有界化（已提交 `b2322fa30`）**：`fill_parallel` 里剩下两条无界路径：
① `spans()` 名字不到的 job（一个 chunk 跨多个 part）走 phase 3 的 `read_entry_cached`——同步
`ReadFile`、无超时；② 有界 lane 队列读失败后的 fallback 是从 **demand-paged mapping** memcpy——卷停住时
是不可取消的 page fault，线程永不返回、join 永不完成，正是 10:41 那种**没有 `[preheat] fatal`** 的 wedge
（P4.2g 只覆盖了 lane read 自己的 60 s 超时）。硬化：① cached job 也进有界 lane 队列（phase 3 只在队列
没覆盖时补读）；② mapped memcpy fallback 默认**拒绝并抛 runtime_error**（preheat 变成干净 fatal），
`NINFER_HOST_FILL_STRICT=0` 仅给"已知常驻的内存映射源"留后门。**验证（健康卷）**：512 canonical run
preheat 4.20 s、ids `4BAF6CB2…`、fatal/cleanup 0；门禁全绿：gate3 -Model all PASS（22.6/228.5/46.3，
ids exact）、PPL 58.1452 / dump `e54f9cb1…`、gate_tests 6/6、audit 0。

**B. 斜坡归因第二轮：慢在 MoE 路径的早期 kernel，不是时钟**：0-② 设计的 120 ms 时钟采样 + 日志 tail
把那次 512 跑成 decode 69.8 tok/s（时钟全程 2850）⇒ **该次测量作废**（采样线程本身干扰太大），不能作为
升频证据。改用 nsys 逐 kernel 归因（canonical recipe，212 decode tokens，187,381 个 kernel launch）：
把 decode 段按 launch 时间切"前 15% vs 后 40%"，按 `每 token 调用次数 × 单次差` 排序：

| kernel | early | late | Δ µs/launch | calls/token | Δ ms/token |
|---|---|---|---|---|---|
| `router_vector`（MoE router） | 35.8 µs | 10.5 µs | **+25.3（3.4×）** | 47.8 | **+1.208** |
| `ggml_linear_group` | 80.3 µs | 66.6 µs | +13.7 | 47.8 | +0.656 |
| `routed_swiglu_down` | 43.3 µs | 31.2 µs | +12.1 | 47.8 | +0.577 |
| `ggml_linear_kernel<false>` | 43.4 µs | 29.5 µs | +13.9 | 11.9 | +0.165 |
| `recurrent_batch_update` | 9.6 µs | 5.4 µs | +4.2 | 35.8 | +0.149 |
| `up_mma_mix` | 16.7 µs | 15.2 µs | +1.5 | 96.5 | +0.138 |
| `bf16_a16_gemv(10240)` | 10.2 µs | 9.6 µs | +0.6 | 95.6 | +0.058 |
| `gdn_control::gemv` | 5.2 µs | 3.6 µs | +1.6 | 35.8 | +0.057 |

合计 ≈ **+3.0 ms/token**，与 stage 窗口（前段 12.4 → 尾部 9.4 ms）完全对上。**关键判据：缩放不均匀**
（router 3.4×、linear_group 1.2×、down 1.39×）⇒ 不是纯时钟 ramp；慢点集中在 **MoE 路径**（router /
linear_group / down）⇒ 早期 token 的路由在静态座位计划里服务得更差（host-tier 驻留/冷覆盖），与"更大
pool 让斜坡变小"的旧观察一致。**下一步**：给 route 加 host/pool 计数（每 token 路由到 host-tier 的
专家数）确认这一条，然后改 seat plan/profile 覆盖（或对 prompt 前缀预落座）。

## 二十二、2026-12-09 16:3x：route host/pool 探针 + 斜坡归因收敛（SM 时钟已排除）

**A. 新增探针 `NINFER_HOST_ROUTE_PROBE`（已提交，默认关）**：在 MoE 非 grouped kernel 里按 route 统计
`banks.gate.host_flags[expert] != 0` 的条数（device global 计数器 + 在 `[stage]` 窗口处 take/reset，
`ggml_experts.cu` + `program/decode.cpp`），每 8-token 窗口打印 `[host-route] window=K host=H total=T`。
**canonical 512 实测**（单次）：窗口 2–4 的 host 路由占比 **0.60%/0.80%/0.50%**，窗口 5–15 降到
0.1–0.3%，窗口 16 以后 **≈0%**；绝对量只有 20–32 条 / 3840 条路由（每窗口）。按 host 专家约 0.6 MB/条
与 PCIe 带宽估算，这部分对 +3 ms/token 斜坡的贡献远小于 1/10 ⇒ **host-tier 驻留只能解释斜坡的一小部分**，
不再是主因。

**B. SM 时钟已排除（低开销测量）**：用单个 `nvidia-smi --loop-ms=200` 采样 + 100 ms 日志 tail（避免上次
每样本 spawn 进程的干扰）跑 canonical 512：**engine-ready 时 SM 时钟已 2625 MHz，decode 第一个窗口起就是
2850 MHz（最大）**，全程不再升；但 **power draw 从 176 W 升到 298 W**，窗口仍从 12.6 ms 衰减到 9.8 ms
（decode 96.5）。⇒ **SM 时钟 ramp 不是斜坡原因**；剩下的候选是功耗/电压/显存 P-state 的瞬态、以及图捕获
尖峰（该次窗口 7 出现 +1.2 ms 的孤立尖峰，与 band 边界捕获一致）。外部 booster 预热的两次尝试（摆旋
kernel / FMA kernel）都因与 decode 竞争或触发功耗限制而作废（decode 37–72），不能作为证据。

**C. 结论与取舍**：斜坡的全程代价 ≈ **0.4–0.6 tok/s（约 0.4–0.6%）**，且剩余部分来自平台瞬态与捕获尖峰，
不是可精确归因的 kernel 工作 ⇒ **不再为斜坡做专项优化**（若以后要收，方向是"启动期预捕获所有 window-graph
band"把捕获尖峰移出 decode，以及 GPU 侧功耗状态预热）。探针保留作后续 A/B 的诊断工具。

## 二十三、2026-12-09 17:0x：kernel 项第一轮（nsys 口径对账 + 两次 ILP 否证）+ P6.5 目标定位

**A. nsys 口径对账（为什么以前的 kernel 预算偏大）**：`cur512` 的 decode 段 12.85→17.37 s = **4.52 s**，
而真机 212 tokens 只需 ≈2.16 s ⇒ **nsys 采样本身把 decode 跑慢约 2.1×**，均值得逐核时间被整体放大。
同一 trace 里用 **median** 更接近真机（n=10128，47.77 calls/token）：
`linear_group 33.7 µs → 1.61 ms`、`gate_up 25.1 → 1.20`、`down 18.8 → 0.90`、`up_mma 9.1 → 0.88`、
`bf16 gemv 8.4 → 0.80`、`pair_tail 15.3 → 0.73`、`qsa 46.1 → 0.55`、`q5 simt 14.3 → 0.53`、
`select 8.9 → 0.42`、`router 4.1 → 0.20`、`linear 17.2 → 0.21` … 合计 ≈ **8.0 ms** + 间隙 ≈2 ms
= 10.2 ms/token ✓。均值被两种东西拉高：① 早段/升频前的 token；② 165 次 gate_up >5×median 的离群
（最大一次 9.4 ms，落在 band 边界/捕获附近）⇒ **以后 kernel 预算用 median×calls，或 profiler 外单测**。

**B. ILP 方向第三次否证**：本轮试了 gate/up 两行/warp 与 `ggml_linear_group`（+dense GEMV）两行/warp
（都是逐位安全的形状改动）：
- gate/up 两行：A/B n=2 **−1.8 / −1.6 tok/s**（网格减半→占用从 ~50 降到 ~25 warps/SM）；
- GEMV 两行：先修掉一个行索引 bug（`local1` 用了全局 row，最后一 entry 越界写→垃圾 ids），修后 ids
  逐位，但 A/B n=2 **−2.4 / −2.7 tok/s**。
连同旧的两 slot down ILP（−0.80），**同一结论：这一 kernel 族不是 MLP 不足**，满占用下多链的寄存器/
指令代价大于隐藏延迟的收益 ⇒ **停止 ILP 方向**，下一步要 ncu/结构性改动（coalescing、一次 dequant、
occupancy、tiling）。另：ncu 在 window-graph 下 `LaunchFailed`（graph node replay），profiling 用 eager 臂。

**C. P6.5 目标定位（27B q56，nsys，稳态 2.5 s 窗口共 1611.6 ms 内核）**：

| kernel | 占比 | n | mean |
|---|---|---|---|
| `folded_swiglu_high_mma_kernel`（Q5/Q6 FFN 折叠 gate/up+Swiglu） | **46.9%** | 1584 | 476.8 µs |
| `q5_rowsplit_gemv_kernel<5120,17408,16,2>` | 14.2% | 2752 | 83.1 µs |
| `q4_linear_swiglu_gemv_pair_kernel` | 7.5% | 1075 | 112.7 µs |
| `q5_a16_gemv_kernel` | 6.7% | 2064 | 52.2 µs |
| `q5_rowsplit_gemv_kernel<5120,6144,8,3>` | 4.7% | 2752 | 27.3 µs |
| `q8_a16_sliced_k_mma_kernel` | 4.0% | 44 | 1469 µs |
| `q4_a16_gemv_kernel` | 2.2% | 2064 | 17.5 µs |

⇒ "P6.5 走提速 GGML 反量化 GEMV/GEMM" 的执行顺序：**① `folded_swiglu_high_mma` 的 tiling/带宽**
（近一半时间，且是 `folded_swiglu_high_launch.cuh` 的 Cfg<BM,BN,THREADS,MIN_BLOCKS> 可调项）→
② `q5_rowsplit_gemv` 的大 N/K 形状 → ③ q4/q5 a16 GEMV。GEMV ILP 已否证，后续只走
向量化/一次 dequant/coalescing/occupancy 路线。

## 二十四、2026-12-09 17:5x：P6.5 第一步落地——q5/q6 gate|up 的 T=1 decode GEMV（+60%）

**A. 背景**：q56 的 MLP gate/up 父张量（39/64 层 q5/q6、34816×5120）只有 folded tensor-core
路线（`folded_swiglu_high_mma`，47% decode、476 µs/次）；它的 [64×BN] tile 是为列方向复用服务的，T=1
时唯一可复用只有一行激活，整套 dequant→shared→MMA 流水没有可摊销的列。

**B. 实现**：`src/ops/linear_swiglu/q56_linear_swiglu_gemv.cu`——每 warp 一个输出行（gate 行 r、up 行
r+17408），CTA 把激活行 stage 一次，codes/high/scales 三平面走 cp.async 流水（8 groups/tile、2 stages）；
5/6-bit sign-extend 与 MMA atom 相同（q5 high 1 bit/value、HB=8；q6 high 2 bit/value、HB=16）。第一版
bug：8-group tile 只有 16 个 code vector，但 32 个 lane 都 copy → 越界写共享/全局 → 输出垃圾；加
`lane < kCodeVecs` 后修复。路由：q5/q6 plan 在 `cols==1` 且 exact problem 时选
`linear_swiglu.q5.gemv.paired_rows`，`NINFER_Q56_SWIGLU_GEMV=0` 可关回 folded（A/B）。

**C. 实测（27B q56）**：96-token 配对：decode **29.40 → 47.10 tok/s（+60%）**，ids 同 sha
`a57139521ca6b1c8`；120-token 第二提示在 token 74 分叉（folded 走张量核求和，本 kernel 逐组求和），
但**corpus PPL 121.8623 → 121.8623（Δ 0.0000%）** ⇒ 分叉是 near-tie 舍入、非质量退化。P6.5 原估算
"补 q5/q6 GEMV 只到 45–47、低于 q4 门禁 47.9" 在速度上成立（47.1），但 q56 现状 29.4 → 47.1 是
**+60% 的实际收益**，且门禁产物（原生 27B）不受影响。

**D. 门禁**：gate3 -Model all PASS（qwen4exp 23.5 / moe35b 223.6 / dense27b 49.7，ids exact）；
qwen4exp canonical 512 锚点 ids 逐位（`4BAF6CB2…`、decode 96.0、cleanup/fatal 0）；gate_tests 6/6；
audit 0。

**E. 剩余**：q5_rowsplit_gemv 的大 N/K 形状（27B q56 里 14.2%）、q4/q5 a16 GEMV；若要求"逐位一致"，
需另找与张量核累加顺序等价的路线（当前 GEMV 在 near-tie 处会分叉）。

**F. P6.5 收口（2026-12-09 19:0x，新路由下的 nsys 复核）**：q5/q6 GEMV 路由落地后重抓 27B q56 的
nsys（120 token，稳态 1.9 s 窗口 1007.9 ms 内核）：

| kernel | 占比 | mean | 有效带宽 |
|---|---|---|---|
| `q5_rowsplit_gemv<5120,17408,16,2>`（down） | 21.9% | 80.0 µs | 58.5 MB / 80 µs = **731 GB/s** |
| `q56_gemv_pair<8>`（新，q5 gate/up） | 20.6% | 134.4 µs | 117 MB / 134 µs = **870 GB/s** |
| `q4_linear_swiglu_gemv_pair`（q4 gate/up） | 11.6% | 108.5 µs | 94.7 MB / 108.5 µs = **873 GB/s** |
| `q5_a16_gemv` | 10.5% | 51.3 µs | — |
| `q5_rowsplit_gemv<5120,6144,8,3>` | 7.2% | 26.5 µs | 778 GB/s |
| `q8_a16_sliced_k_mma`（q8 层） | 6.4% | 1458 µs | — |
| `q56_gemv_pair<16>`（新，q6 gate/up） | 2.0% | 152.7 µs | 139 MB / 153 µs = **912 GB/s** |
| `folded_swiglu_high_mma`（仅 q8 层残留） | 3.5% | 455–531 µs | — |

⇒ 除 q8 的 MMA 层外，q56 decode 已全部跑到 **73–91% 峰值带宽**；整步 17.5 GB / 21.2 ms =
**825 GB/s（82% 峰值）**。**P6.5 的速度目标达成**：q56 47.1 tok/s ≈ 原生 q4 门禁产物 47.8–49.7 tok/s；
剩余理论余量 ≤ +5%（把 731 GB/s 的 down 和 q8 MMA 推到 90% 上限），ROI 低，**不再排期**。

## 二十五、2026-12-09 19:4x：斜坡候选 ①"预捕获 band"经核实已天然满足；qwen4exp 剩余账

**A. 候选①否决（先核实再动手）**：`prepare_graphs()`（`program/graphs.cpp`）在启动期就按
`ordinary_graph_profiles(capacity)` 的**全部** profile × batch（容量 2048、visible_offset=1 ⇒ 3 个 band：
[0,127] / [128,511] / [512,2047]）逐个 capture 并 `install`，捕获循环里已有 PLE 窗口 staging 处理
（`stage_capture_ple_window`）。之前把 "3 次 capture 各 4–5 ms" 记在 decode 早段是**归因错误**——它们属于
启动期 prepare_graphs（那时 decode 期间没有任何新捕获）。⇒ "启动期预捕获所有 band"**无需实现**，该候选退休。

**B. qwen4exp 剩余账（median×calls，steady）**：内核合计 ≈ **8.2 ms/token**，tail 窗口 9.8 ms ⇒ 还有
**~1.6 ms/token（16%）** 的非内核时间。它不在下列已关项里：发射侧已有 window graph（nsys inter-kernel
idle 1.2 ms、host_submit 0.1–0.2 ms）、PLE staging 已从 ~4 ms 降到 0.1–0.2 ms（P4.4a）、斜坡（P4.4g）
与 ILP（P4.4h）均收口。候选只剩：图内依赖链的 kernel 间隔、图外 sampling/收尾、以及 PLE/状态拷贝等
小段；要定位需要一次 "事件分段 ×100 token" 的逐段测量（1–2 次引擎），收益上界 ≈1.6 ms ⇒ 若吃掉一半
≈ +4 tok/s（96 → ~100 稳态）。这是目前 qwen4exp 唯一还没归因的 ~1.6 ms。

**C. 结论**：P4.4 系列可交付状态 = canonical recipe（pool 18223 + headroom 256 + low-fill）
**decode 96.0（普通态）/ ≈101（升频态）**、tail 9.7–9.9 ms（最佳 9.4–9.5）；kernel 已基本带宽/指令饱和。
下一项若继续，应做 **B 的逐段测量**（唯一有量级的缺口），否则收口整理。

**D. 逐段定位：1.6 ms 缺口 = token 边界的 host 回合（2026-12-09 19:5x，零新增引擎，复用 cur512 trace）**：
decode 段 gap 普查（187,381 kernels / 212 tokens，span 4.524 s、kernel 4.139 s、gap 0.385 s = **1.82 ms/token**）
显示 439 个 >5 µs 的 gap（90 个 ≥1 ms）；top gap 集中在两处：
① `sampling_group_finalize_sample_kernel` → 下一 token `gather_kernel`；
② `gather_kernel` → 下一 token 的 `hc::norm`。
取中位样本细看 ①：finalize 后 **+1.8 µs 有一次 32 B 的 D2H**（采样 token id/flags），随后 **1.15 ms GPU 空闲**，
期间只有 +585/+756/+989 µs 三次 4 B H2D（控制张量），直到 +1151 µs gather 才 launch ⇒ **这 1.15 ms 是
host 侧的 token 边界回合**（读采样结果 → 更新状态 → stage 下一 token → 发 gather）。按 nsys 扰动比例折算到
真机 ≈0.9 ms/token，正是 §25 B 的 1.6 ms 缺口主体。⇒ 可吃的最后一块：把 token 边界做成 **device 侧
采样 + device 侧 embedding gather**（host 只异步回读做文本输出/停止判断，滞后一拍），即 P4.4''(b) 的
最小形态；预估 +6–10%（96 → ~102 稳态，正好把"升频态 100"变成常态 100+）。

**E. token 边界 host 相位实测（2026-12-09 19:5x，`NINFER_TOKEN_PHASE=1`，1 次引擎）**：本轮在
`decode_ordinary_batch` 增加 env-gated 分段计时（`outside` 上一轮返回→本轮进入、`ple` PLE staging、
`launch` 图发射、`sync` 设备等待、`book` 同步后簿记），canonical 512 跑实测（26 个 8-token 窗口）：
`outside=0.05–0.11 ms`、`ple=0.09–0.76 ms`（早期 ~0.35–0.76、稳态 ~0.10–0.20）、`launch=0.02–0.07 ms`、
`book=0.01 ms`、`sync=10.2–13.1 ms`。⇒ **token 边界的 host 腿只有 ≈0.2–0.4 ms/token（~3%）**，其中 PLE
staging 是主体，engine/发射/簿记都可忽略。**这否定了 §25 D 的"1.15 ms host 回合"读法**：那次 nsys gap
普查把多 stream 上的 graph node 按 start 排序后求相邻 gap，跨 stream 的交错被误记为 GPU 空闲（该 trace
里 decode 的 span 4.524 s 也大于真机 2.16 s）。⇒ **P4.4''(b) 最小形态（device 侧采样+gather）最多回收
~0.4 ms（<4%），ROI 不足，退休**。真实的 gpu_span（10.5–10.8 ms tail 本次）与 kernel 中位数合计
（≈8.2 ms）之间还有 ~2 ms，是**图内节点间隔**（单 stream 口径才能量准），除非做整图重构否则不动。

**F. 本轮结论**：qwen4exp 的 kernel 侧已带宽/指令饱和、host 腿 ~0.3 ms、斜坡与 ILP 均已收口；剩余
"图内节点间隔"需要新的测量口径（单 stream CUPTI/graph node 时间线）才有意义。P4.4 系列到此为可交付
稳态：canonical recipe decode 96（普通态）/101（升频态）、tail 9.7–9.9 ms（最佳 9.4–9.5）。

## 二十六、2026-12-09 21:0x：P4.9「预测驱动异步页填充」否证（4K prefill A/B）

**实验**：canonical 路线（static placement + alias + low-fill，pool 18223）4,052-token prefill，同 boot 三次运行：

| 臂 | prefill | model elapsed | first id | 说明 |
|---|---|---|---|---|
| base（`NINFER_PREFILL_PLAN` 未设） | **1.92–1.93k tok/s** | 2.1 s | 760 | 今天 canonical 的 4K 实测 |
| plan 未限座（原实现） | **1.67k** | 2.4 s | 760 | −13%；`[plan]` 显示 seated 274–978 键 vs cap 225 ⇒ 计划自己在 install 里驱逐重落座 |
| plan + 限座（本提交修复） | **1.80k** | 2.3 s | 760 | −6%；churn 消除后仍慢于 base |

**机制**：in-tree 的 `NINFER_PREFILL_PLAN`（P3m/P3q）在**每层末尾**（残差最终确定后）对下一层 router 打分、D2H
读回 40,500 个 id（162 KB）并 `cudaStreamSynchronize`，再 `plan_next_layer()` 落座/预取。它能利用的重叠窗口
只是下一层的 attention+router（若干 ms），而它自己在层边界新增的 host 腿（D2H+sync+落座+预取）比窗口更长；
demand 路径本来就把 tier 读藏在同一段 upload 排空之下（campaign §3.1 的「复用率 35%、成本藏在排空下」）。
⇒ **预测填充在 prefill 上没有可回收时间**：每层 254 MB 字节不可减（4K chunk 每层路由 170–330/512 专家），
而读、传、算三段的串行是 routing 依赖决定的，不是发射/调度形式决定的。

**结论**：
- **P4.9 完成（否证）**：4K prefill base 1.92–1.93k vs plan(capped) 1.80k ⇒ 不采用；限座修复保留在 opt-in 路径
  （`NINFER_PREFILL_PLAN=1` 时 1.67k → 1.80k，默认关，不影响任何默认路径）。
- **P4.6a S3（设备侧 `slot_of`/`body_off`、去掉 ids 回读）不排期**：decode 侧 window graph 已把每 token 收敛到
  **一次图发射**，host 不再逐层读路由（host 腿实测 0.2–0.4 ms/token）；prefill 侧的等价物就是本轮否证的 P4.9。
  Slice A（`NINFER_TIER_ALIAS=1`，+4.8%）保留，canonical recipe 使用。
- **P7 复核（用户问「调度后 2 s 应该不是了？」）**：不是。调度形式（静态落座/别名/预测填充）都不能改变
  「每层 254 MB、routing 依赖串行、同一 DDR5 带宽」这条因果链；4K 今天实测 **1.92–2.00k tok/s（2.0–2.1 s）**，
  与 v13 战役推导的 ≈2.0 s 地板一致。要动它只有换硬件（≥64 GB 可 pin 主机内存 / 更高带宽）或改数值
  （FP8 host tier，过不了逐位门禁）。
