# P0 基线冻结：qwen4exp decode/prefill、27B dense、35B MoE 与本机实测结构

> 周期：2026-12-06 20:54 → 21:10。起点 HEAD `3defda589`（v2 计划），本文只记**实测**。
> 口径：本机 RTX 4090 24,564 MiB / 驱动 621.47 / CUDA 13.5.37 / 32 逻辑核；
> 同一时刻只跑一个 ninfer 进程，不并发编译。产物 `build-win/apps/ninfer.exe`
> （412,216,320 B，2026-12-06 17:36）。原始日志与抓包在 `.temp/p0/`（不进 Git）。
> 计划见 `docs/maintainer/qwen4exp-decode-strata-port-plan.md`（v2）。

---

## 1. 结论速览

| 项 | 实测 | 与既有口径的关系 |
|---|---|---|
| 24-id 门禁 | 3/3 逐位一致 | **不退位**（新增基线 `21.6 / 22.1 / 23.2 tok/s`） |
| decode（qwen4exp，空闲机） | **21.6 / 22.1 / 23.2 tok/s**（中位 22.1） | 高于战役台账的 20.1（那组带后台负载） |
| 4K prefill（4,052 token） | **1.63k tok/s ×2**，墙 15.61 / 15.54 s | **比 v13 终点 1.94k 退 16%**，见 §5 |
| 4K prefill 内核时间 | **1,007 ms / 6,162 次**（nsys 实测） | v13 记 886.3 ms / 6,146 次，一致 |
| MoE 窗口 GPU 空闲 | **1,752 ms / 2,710 ms = 64.7%**，163 个 >0.2 ms 的空洞 | **这是 P7 的主战场**，不是内核 |
| 上传前段（pinned） | **18.279 ms/层 = 13.9 GB/s** | v13 记 13.772 ms / 17.1 GB/s → **退化 25%** |
| 上传等待 | 6.594 ms/层 | v13 记 2.23 ms → 退化 3 倍 |
| Qwen3.8 dense 27B | 可用，prefill 508 tok/s、decode 29.5 tok/s，16-id 冻结 | 新增回归基线 |
| Qwen3.6-MoE 35B-A3B | **本树起不来**（8 种组合全崩，见 §4） | 战役记录的 11-17 好态已丢失 |
| PPL 门禁 | **重录 58.1452**（`n4_q1.txt`，ctx4096/stride2048，kv fp8）；台账的 7.441868 属另一 artifact | 见 §9 |

三句话概括：**decode 的 22 tok/s 是启动/提交受限（台账已证），prefill 的 1.63k 是上传串行受限（本轮新证：64.7% 的 GPU 空闲），而 35B 回归载体目前是坏的。**

---

## 2. 环境与构建

* GPU 空闲时 `memory.used 1,437 MiB / util 1%`，无 ninfer / nvcc / MSBuild 进程。
* `nsys` 不在 PATH，二进制在
  `C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.5.2\target-windows-x64\nsys.exe`
  （**不在 `bin\` 下**，第一次抓包就是被这个坑掉的）。
* 构建是 Ninja（`build-win/build.ninja`）。`build-win/apps/` 里有 `ninfer.exe`
  与十余个历史 A/B 二进制（`ninfer_base/clean/warm/wide/...`），**没有当前
  `infer-perplexity.exe`**，只有 `infer-perplexity.exe.old`（2026-11-22，400 MB）。
  因此 PPL 门禁现在跑不了，必须先补构建（本轮已补：`ninja -C build-win
  ninfer-perplexity`，208 个目标 / 124 s，产物 `ninfer-perplexity.exe` 410,305,024 B
  2026-12-06 21:08）。
* 公共环境：`NINFER_UPLOAD_TURNS=8 NINFER_UPLOAD_STAGE=1
  NINFER_EXPERT_LAYER_WINDOW=1 NINFER_MOE_ROW_BLOCK=64
  NINFER_BUDGET_EXPERT_MB=15000`。
* 引擎自报（4K 那次）：`[ctl] host tier: mode=pinned reason=auto: payload fits,
  but the mapped alias is worth 2x prefill (ledger 96) | payload=32018 MiB
  free=48346 MiB reserve=8192 MiB`、`[host] pinned prefix: pinned=32018 MiB
  / pageable=0 MiB | whole=1 slices=0 | the tail is staged through the pinned
  slab, the alias is not published`、`[copy] upload stream on, turns=8,
  ahead=0 (NINFER_UPLOAD_AHEAD) staging=480MiB pinned`、
  `[pool] 24704 of 73728 experts resident`、
  `engine ready | Qwen3.8-Flash-Next GSQ-RCO | total 10.0s | weights 3.79 GiB`
  → **本组基线跑的是 pinned 路径，不是 pageable**。

---

## 3. 基线一：qwen4exp 24-id 门禁（decode）

命令即 `.temp/i139/gate24.args`：`R:\model\qwen4exp\qwen4exp-iq3_xxs-v6.ninfer
--prompt "The capital of France is" --max-new 24 --greedy --kv-dtype fp8
--max-context 2048 --print-token-ids`。**不加 `--no-thinking`**（加了会改 id）。

| 运行 | decode | prefill | overall | 墙 | exit | 24-id |
|---|---|---|---|---|---|---|
| `gate24` | 21.6 tok/s | 36.1 tok/s | 9.1 tok/s | 16.41 s | 0 | 逐位一致 |
| `gate24_2` | 22.1 tok/s | 36.1 tok/s | 9.2 tok/s | 15.90 s | 0 | 逐位一致 |
| `gate24_3` | 23.2 tok/s | 38.0 tok/s | 9.6 tok/s | 14.12 s | 0 | 逐位一致 |

冻结 id：

```
760 1156 369 9859 264 4145 3296 883 264 328 895 938 5968 1 318 7949 4816 310 381 264 82170 364 328 895
```

`[graph] skipped: layer needs host fetch (pool cannot hold every layer; the split
path's stream sync is illegal inside a capture)` 同样复现——**decode 目前没有图**
这一前提未变，P4 的目标仍然成立。

### 3.1 4K prefill 的 24-id 门禁（战役台账此处口径有误，已重录）

台账写"4K prefill first token `The`，同一条 24 id"。实测**不成立**：4K 上下文与
短提示的续写必然分叉。两次独立运行（`prefill4k_gate`、`prefill4k_gate2`，均
exit 0，prefill 1.60k / 1.58k tok/s，decode 23.4 / 23.8 tok/s）给出**逐位相同**的
24 id：

```
760 1156 369 9859 728 310 1076 3655 11 1042 728 37781 13 561 1156 579 1118 328 3793 1 557 328 3793 1
```

与 §3 的短提示门禁从第 5 个 token 起分叉（`264` vs `728`），但**各自逐位稳定**。
今后 4K 门禁按这条序列比对，首 token 仍要求 `The`。

---

## 4. 基线二：Qwen3.6-MoE 35B-A3B —— 本树不可用

模型能加载（`weights ready | 19.6 GiB | 3.4s | 5.72 GiB/s`、
`[kv-plan] lanes=1 … mode=explicit tiering=0`），但**第一个 forward 就崩**：

| 臂 | 二进制 / artifact | 结果 |
|---|---|---|
| 门禁环境 + fp8 | `ninfer.exe` + `qwen3_6_35b_a3b.ninfer` | `src\core\device.cu:201 CUDA_CHECK(cudaStreamSynchronize(stream)) failed: cudaErrorIllegalAddress` |
| 干净环境 + bf16 ctx2048 | 同上 | 同上 |
| 干净环境 | `ninfer_clean.exe`（12-06 11:36） | 同上 |
| 干净环境 | `ninfer_base.exe`（12-04 19:25） | `0xC0000005` |
| `NINFER_EXPERT_CACHE_MB=14000` | `ninfer.exe` | `0xC0000005`，死在 `[rope]` 之后（装权阶段主机侧） |
| 换 artifact | `qwen3_6_35b_a3b_e2.ninfer` | `src/core/transfer.h:54 cudaMemcpyAsync failed: cudaErrorIllegalAddress` |
| `--no-cuda-graph` | `ninfer.exe` | 引擎就绪后在**第一次 forward** 崩 → 不是图捕获的问题 |
| `--log-level debug` | `ninfer.exe` | 最后一行 `debug: preparing CUDA graphs`，随后 device.cu:201 |

证据指向 routed-MoE 内核（`src/ops/moe/*`）。`git log --since=2026-11-16 --
src/ops/moe src/models/qwen3_5/execution/ffn.cpp` 有 **89 个提交**，多数是重写
gate_up/down 的 warp 特化、寄存器上限、IQ3_S blob 读取与融合尾。v9 台账在
2026-11-17 还记着 35B 的好态（PPL 7.809254 / 4,801 token）。

**影响**：P11 的三模型回归里，MoE 载体**当前不存在**。要么先修（新增 P0.6），
要么把回归集降级为 qwen4exp + 27B 并把"MoE 基线即坏"写进门禁。本文按前者记录，
待 P0.6 定夺。

---

## 5. 基线三：4K prefill（4,052 token）与它退化的位置

同环境加 `NINFER_SPLIT_TIMING=1`，prompt 为 `.temp/i139/fox4050.args`
（`--max-new 1 --greedy --kv-dtype fp8 --max-context 8192 --prefill-chunk 4096`）。

| 运行 | prompt | prefill | 墙 | exit |
|---|---|---|---|---|
| `prefill4k_1` | 4,052 | **1.63k tok/s** | 15.61 s | 0 |
| `prefill4k_2` | 4,052 | **1.63k tok/s** | 15.54 s | 0 |

逐层分解（两次完全一致，前 40 层的平均）：

```
layout=22.459ms (set 1.384 | fill 2.496 [ring+roll 2.460 | targets 540.9]
               | publish 0.293)
upload per-layer prepare=0.035 wait=6.594 front=18.279ms
       keys=408 bytes=254,435,328 src_ram=11775.2MB src_ssd=0.0MB
```

尾部 20 层：`layout=3.619ms … front=2.542ms keys=36 bytes=27,992,064
src_ssd=39.6MB ondemand=74`。

**与 v13 终点（1.94k）的差**：

| 项 | v13 | 本轮 | 差 |
|---|---|---|---|
| prefill | 1.94k tok/s（A 窗口 2.087 s） | 1.63k（2.49 s） | −16% |
| `front`（pinned H2D） | 13.772 ms / 17.1 GB/s | **18.279 ms / 13.9 GB/s** | **−25% 带宽** |
| `wait` | 2.23 ms | **6.594 ms** | +4.4 ms/层 |
| `set` | 1.428 | 1.384 | 持平 |
| `fill` | 2.554 | 2.496 | 持平 |
| `publish` | 0.264 | 0.293 | 持平 |

`front + wait` 每层多 8.9 ms × 40 层 ≈ **356 ms**，正好覆盖 2.49 s − 2.09 s 的差。
**结论：内核没有退化，退的是 host→device 的上传腿，而且是 pinned 路径本身。**
8 个半宽字节都没动，所以不是"模式选错"；候选是 `ahead=0` + `staging=480MiB`
的两跳拷贝、或 12-05 之后上传腿的改动。P1.1 要用 `ninfer_clean.exe`（11:36）与
`NINFER_UPLOAD_AHEAD` / `TURNS` 做 A/B 定位。

---

## 6. nsys 抓包：4K prefill 的真实结构

`nsys profile -t cuda --sample=none --cpuctxsw=none`，报告
`.temp/p0/nsys_prefill4k_1.nsys-rep`（1.1 MB）与 `nsys_summary.txt`。

### 6.1 内核总量与构成

* **6,162 次内核，合计 1,007.0 ms**。整个进程首末内核跨度 13.08 s（含装权）。

| 分类 | ms | 次数 | 占比 |
|---|---|---|---|
| `routed_swiglu`（MoE 专家） | **357.4** | 624 | 35.5% |
| `qsa` 注意力（`sparse_gqa_mma`） | **142.0** | 24 | 14.1% |
| cuBLAS bf16 GEMM | 126.9 | 348 | 12.6% |
| `hc::` / `mix::` | 59.8 | 194 | 5.9% |
| `ggml::linear` | 9.5 | 348 | 0.9% |
| delta-net / conv1d | 15.2 | 108 | 1.5% |
| router | 11.8 | 96 | 1.2% |
| 其余（norm、dequant、逐元素） | 284.4 | 4,408 | 28.2% |

单核 Top：`routed_swiglu_gate_up_item_kernel` 211.4 ms / 48 次、
`sparse_gqa_mma_kernel` 142.0 ms / 24 次（**单次 5.9 ms**）、
`routed_swiglu_down_item_kernel` 113.7 ms / 240 次、
`ampere_bf16_s1688gemm_bf16_64x128` 100.0 ms / 204 次。

→ **4K 上注意力是第二大项**（14.1%），`qsa` 每次 5.9 ms 值得单独立项（P1.3）。
→ MoE 专家 357 ms + router 12 ms = 36.7%，是最大项，符合"专家 GEMM 主导"。

### 6.2 上传腿：H2D 与空洞

| memcpy | 次数 | GPU 时间 | 字节 |
|---|---|---|---|
| Host→Device | **2,339** | **976.0 ms** | **19.92 GB** → 平均 **20.4 GB/s** |
| Device→Device | 317 | 14.1 ms | 3.20 GB |
| Device→Host | 97 | 0.5 ms | 0.01 GB |

**MoE 窗口（首个→末个 `routed_swiglu`/router 内核）**：

```
span=2,710.3 ms   kernel_busy=957.8 ms   idle=1,752.4 ms (64.7%)
空洞 >0.2 ms：163 个，合计 1,752.4 ms；最大 82.76 / 57.43 / 47.67 / 46.98 /
43.70 / 42.12 / 41.43 / 40.91 / 39.86 / 36.92 ms
```

即：**prefill 里 GPU 有 2/3 的时间在等主机**，空洞按层规律出现（40 层 ×
`front 18.3 + wait 6.6 + layout 4.2` ≈ 29 ms/层 → 1.16 s，其余为装权与预热）。
内核本身 958 ms ≈ 与 v13 的 886 ms 同量级。

**这就是 P7 的算术**：目标 3,000 tok/s = 1.351 s。内核 1.007 s 已占 75%，
若把 1.75 s 的空洞压到 0.34 s 以内即达标；反过来，只要上传腿仍串行，
任何内核优化都会被空洞吃掉。**P7 不是"优化 kernel"，是"把上传腿藏进 compute"。**

### 6.3 启动开销（同一抓包，API 侧）

| API | 次数 | 总时间 | 单次最大 |
|---|---|---|---|
| `cudaHostRegister` | **1** | **4.474 s** | 4.474 s（32,018 MiB pinned 一次注册） |
| `cuLibraryLoadData` | 15 | 1.338 s | **1.314 s** |
| `cudaEventSynchronize` | 301 | 1.284 s | 78.8 ms |
| `cudaHostUnregister` | 1 | 0.336 s | 0.336 s |
| `cudaMemcpy` | 391 | 0.303 s | 241.8 ms |
| `cudaLaunchKernel` | **6,126** | 0.292 s | 202.4 ms（中位 **9.7 µs**） |
| `cudaMemcpyAsync` | 1,643 | 0.216 s | 198.8 ms |

→ 冷启 ~10 s 里，`cudaHostRegister` 4.47 s + `cuLibraryLoadData` 1.31 s 占一半以上，
和模型无关，是**每次启动都付**的固定成本。P3 的 `register_slices` 增量注册要顺带
把这块压下来（按 bank 注册而非一次性 32 GiB）。
→ `cudaLaunchKernel` 中位 **9.7 µs**：decode 每 token 2,024 次 → **19.6 ms/token**
的提交成本，与战役台账"48–51 ms 里约 24 ms 是提交"互证。P5 的融合目标不变。

---

## 7. 基线四：Qwen3.8 dense 27B（回归对照，可用）

`R:\model\qwen3_8_27b_v3\qwen3_8_27b_v3_gguf_q56.ninfer`（17.5 GiB），干净环境：

* exit 0，墙 5.24 s，`prefill 508.4 tok/s`（6 token 提示）、`decode 29.5 tok/s`。
* 冻结 16-id：
  `1596 1144 310 5707 310 1156 25 328 760 6511 314 9338 369 3158 8722 57879`。

---

## 8. 对计划的修正（写回 v2 计划 §P7 / §P11）

1. **P7 的预算表改口径**：不是"内核 1.29 s 要砍到 1.15 s"，而是"内核 1.007 s
   不动也够，但必须消掉 1.75 s 空洞"。原计划把 kernel 当主项是错的，已更正。
2. **P0.6（新增）**：修复 35B-A3B 的 routed-MoE 崩溃，恢复 P11 的 MoE 载体。
   在它绿之前，P11 只跑 qwen4exp + 27B。
3. **P1.1（新增）**：定位 pinned `front` 从 17.1 → 13.9 GB/s 的退化（A/B 旧二进制 +
   `NINFER_UPLOAD_AHEAD`/`TURNS`/`STAGE`）。这是当前 prefill 单一最大回归项。
4. **P1.3（新增）**：`qsa::sparse_gqa_mma` 单次 5.9 ms、占总内核 14.1%，4K 上值得
   单独 profile（P4 的注意力子项提前）。
5. **P3 追加**：`cudaHostRegister` 一次性 4.47 s 必须改成按 bank 增量注册。

---

## 9. 门禁现状

| 门禁 | 状态 |
|---|---|
| 24-id 逐位（短提示） | **PASS**（3/3，基线 21.6/22.1/23.2 tok/s） |
| 4K 首 token + 24-id | **PASS 且重录**（首 token `The`；24 id 见 §3.1，两次逐位相同） |
| PPL | **已可运行，重录为 `58.1452`**（口径见下） |
| logits dump | 重录为 `e54f9cb14ec24e33`（sha256 前 16 位，见下） |
| `[ring2] artifact=0` | 未跑（本轮未触 RING2 路径） |

PPL 口径（新冻结，可复现）：

```
ninfer-perplexity R:\model\qwen4exp\qwen4exp-iq3_xxs-v6.ninfer \
  --text D:\ninfer-rtx4090\n4_q1.txt --context 4096 --stride 2048 \
  --kv-dtype fp8 --token-logprobs <tsv> --token-topk 8
→ 3,294 scored tokens / 1 window / PPL 58.1452 / mean NLL 4.0632
```

**关于台账里的 `7.441868`**：那是 `qwen3_6_35b_a3b` 的 PPL（见
`docs/maintainer/v12-long-context-ttft-and-qwen4exp-wiring.md:1556`），
不是本 artifact。本 artifact 在 `n4_q1.txt` 上是 58.1，而同语料上
Qwen3.8-27B 是 **44.645**（`profiles/perplexity/qwen3.8-27b/…/report.json`），
说明该语料本身很难（首 token logprob −12.66），58.1 不是缺 PLE 之类的缺陷。
另测窗口 1024/stride 512 → PPL 55.18，与 4096 窗口同量级，排除窗口化缺陷。
今后本 campaign 的 PPL 门禁一律用上表口径，不再引用 7.441868。

---

## 10. 下一步（按序，串行执行）

1. ~~构建 `infer-perplexity`，补 PPL + dump 两项门禁的基线。~~ **已完成**（见 §9；
   注意：本机必须在 `call H:\vs_ide\VC\Auxiliary\Build\vcvars64.bat` 之后跑 ninja，
   否则 `cl` 找不到 `array`/`cstddef` 头，全树 C1083）。
2. P0.6：定位并修复 35B-MoE 首次 forward 的 `cudaErrorIllegalAddress`。
3. P1.1：pinned 上传腿退化 A/B（旧二进制 + 环境旋钮）。
4. 以上三条落定后，把本文件 §8 的修正合并回 v2 计划，再进 P1 内核 A/B。
