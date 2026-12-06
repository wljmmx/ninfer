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