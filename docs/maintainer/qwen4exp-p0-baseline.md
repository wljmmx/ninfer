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
| 24-id 门禁 | 全量重编后 3/3 逐位一致（`20.8 / 18.7 / 21.3 tok/s`） | **不退位**；旧二进制的 `21.6 / 22.1 / 23.2` 作废（见 §4.2） |
| decode（qwen4exp，空闲机，payload 级 arena） | **23.7 / 24.1 / 24.2 tok/s**（4K 组的同进程口径） | 高于战役台账的 20.1（那组带后台负载） |
| 4K prefill（4,052 token） | **1.61–1.65k tok/s**（payload 级 arena、`refusals=0`） | 复现此前的 1.63k；与 v13 终点 1.94k 差 15%，见 §5 |
| **宿主张量小于 payload 时的 4K 精度** | **21 / 23 / 30 GiB 全部算错或不稳定**（§5.1） | **本轮新发现，最高优先**：`refusals>0` 即为不可信 |
| 4K prefill 内核时间 | **1,007 ms / 6,162 次**（nsys 实测） | v13 记 886.3 ms / 6,146 次，一致 |
| MoE 窗口 GPU 空闲 | **1,752 ms / 2,710 ms = 64.7%**，163 个 >0.2 ms 的空洞 | **这是 P7 的主战场**，不是内核 |
| 上传前段（pinned） | **18.279 ms/层 = 13.9 GB/s** | v13 记 13.772 ms / 17.1 GB/s → **退化 25%** |
| 上传等待 | 6.594 ms/层 | v13 记 2.23 ms → 退化 3 倍 |
| Qwen3.8 dense 27B | 可用，prefill 508 tok/s、decode 29.5 tok/s，16-id 冻结 | 新增回归基线 |
| Qwen3.6-MoE 35B-A3B | **全量重编后可跑：decode 224.0 tok/s**；此前"8 种组合全崩"是陈旧目标文件所致（§4） | 战役记录的 11-17 好态恢复可用 |
| 内核族 census（P0.2） | 两段共 **12,016 次**调用；`ggml::linear` 4,000 次采样累计 **24.83 GB** 权重字节，**n6144 一档占 68%**，n1536 档为空（§6.4） | 新增：P1.3/P5 的分档依据 |
| 三模型门禁（P0.3） | `tools/gate3.ps1` 全绿：qwen4exp **20.8** / 35B **225.5** / 27B **28.7 tok/s**，PPL 58.1452 + dump 同哈希（§7.1） | 新增：P11 的常驻门禁 |
| PPL 门禁 | **重录 58.1452**（`n4_q1.txt`，ctx4096/stride2048，kv fp8）；台账的 7.441868 属另一 artifact | 见 §9 |

三句话概括：**decode 的 22 tok/s 是启动/提交受限（台账已证），prefill 的 1.6k 是上传串行受限（本轮新证：64.7% 的 GPU 空闲），而"把 pin 压小"这条路是坏的（21/23/30 GiB 全部静默算错，见 §5.1）。**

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

| 运行 | 二进制 | arena | decode | prefill | 墙 | exit | 24-id |
|---|---|---|---|---|---|---|---|
| `gate24` | 陈旧目标文件（§4.2） | 缺省 | 21.6 tok/s | 36.1 tok/s | 16.41 s | 0 | 逐位一致 |
| `gate24_2` | 同上 | 缺省 | 22.1 tok/s | 36.1 tok/s | 15.90 s | 0 | 逐位一致 |
| `gate24_3` | 同上 | 缺省 | 23.2 tok/s | 38.0 tok/s | 14.12 s | 0 | 逐位一致 |
| 全量重编后 ×3 | **新** | 缺省 | **20.8 / 18.7 / 21.3** | 34.8 tok/s | 17.4 / 16.8 / 15.8 s | 0 | **3/3 逐位一致** |
| `g21_1` / `g21_2` | 新 | 21,504 MiB | 19.2 / 20.3 | 25.6 / 27.2 | 14.0 / 12.5 s | 0 | 2/2 逐位一致 |

前三行是**陈旧 target 文件**跑出来的（当时整个 `build-win` 没有一个 `.d`，见 §4.2），
数值只能当"同机同 artifact 的量级"看，**不作为门禁基线**；门禁基线用全量重编后的
20.8 / 18.7 / 21.3（墙钟离散来自箱体状态，见 §9 的串行要求）。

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

**前置条件（§5.1 的结论）**：这条序列只在**宿主张量 = payload**（缺省 32,018 MiB、
`[preheat] refused` 为 0 条）时成立。arena 压到 21 / 23 / 30 GiB 时同一命令会给出
不同的、有时是明显垃圾的序列，详见 §5.1。

---

## 4. 基线二：Qwen3.6-MoE 35B-A3B —— 崩因是构建系统的头文件盲区（已定因，非模型缺陷）

### 4.1 现象

模型能加载（`weights ready | 19.6 GiB | 3.4s | 5.72 GiB/s`、
`[kv-plan] lanes=1 … mode=explicit tiering=0`），但**第一个 forward 就崩**，
且与池容量、图捕获、artifact 版本都无关：

| 臂 | 二进制 / artifact | 结果 |
|---|---|---|
| 门禁环境 + fp8 | `ninfer.exe`（12-06 17:36） | `src\core\device.cu:201 cudaStreamSynchronize failed: cudaErrorIllegalAddress` |
| 干净环境 + bf16 ctx2048 | 同上 | 同上 |
| 干净环境 | `ninfer_clean.exe`（12-06 11:36） | 同上 |
| 全驻留 `NINFER_EXPERT_CACHE_MB=19456` | 同上 | 同上（10,240 个专家全部驻留，`host=0 unslotted=0`） |
| 干净环境 | `ninfer_base.exe`（12-04 19:25） | `0xC0000005` |
| `NINFER_EXPERT_CACHE_MB=14000` | `ninfer.exe` | `0xC0000005`，死在 `[rope]` 之后 |
| 换 artifact | `qwen3_6_35b_a3b_e2.ninfer` | `transfer.h:54 cudaMemcpyAsync failed: cudaErrorIllegalAddress` |
| `--no-cuda-graph` | `ninfer.exe` | 引擎就绪后第一次 forward 崩 → 不是图捕获 |
| 历史二进制 | `ninfer-before-lazy.exe`（11-20）/ `ninfer_b232.exe`（12-02） | **正常**：decode 127.9 / 249.2 tok/s |

`compute-sanitizer --tool memcheck` 给的是决定性证据：`Invalid __global__ read of
size 4 … thread (99,0,0) in block (186,0,0) … Access to 0x1740c`，设备帧落在
`token_down<SwiGLUShape<2048,512,256,8>, Q5Codec, StridedExpertMatrix, …,
Routed=1, Shared=1, Masked=0, Rows=2, Token>` 的 `token_swiglu.cu:147`
（`dot_fp32_rows<Codec, Rows, I>(matrix.codes, matrix.high, matrix.scales, …)`）。
按 `H=2048, I=512, kGroups=8, Rows=2` 与 block/thread 编号反解
（`row = 186*2 = 372`，`group_index = 372*8 + 0 = 2976`），Q5 码字地址正是
`2976*32 + 3*4 = 95,244 = 0x1740C` —— 即 **`codes` 基址为 0（空指针）**。
但同一进程里 `MoeOperands::experts` 已经校验过三张 bank 非空，两者矛盾。

### 4.2 根因：整个 `build-win` 没有一个 `.d` 依赖文件

`Get-ChildItem build-win -Recurse -Filter *.obj` = **797 个目标文件，
`*.obj.d` = 0 个**。ninja 因此**只按源文件、不按头文件**判断新旧：

- `token_swiglu.cu.obj` 停在 **08:18**，而 `CudaSwiGLUExperts` 在当天新增了
  `ExpertMatrixDeviceView gate, up;` 两个成员（Qwen4Exp 的分离 gate/up），
  `ExpertMatrixDeviceView` 又新增了 `host_*` 五个字段与 `ring`。
- 旧 TU 用**旧布局**读 `experts.gate.codes`，读到的其实是相邻字段；
  `with_expert_addresses` 判成"分离 gate/up 形式"（`expert.cuh:155`），
  于是用 `{matrix(down), down.code_stride, …}` 且把空的 `gate` 视图传下去，
  最终在 `codes + 95,244` 处非法访问。
- 加一段 `NINFER_MOE_VIEW_DUMP` 打印后证据吻合：**修好前的进程里 `gate.codes`
  非空而 `down` 的 stride 是旧值**；删掉该 `.obj` 重新编译后，同一 artifact
  直接跑通：**decode 224.0 tok/s，一行源码都没改**。

### 4.3 这不是 35B 的问题，是构建可信度的问题

任何头文件改动都会产出"半新半旧"的二进制，而 ninja 会理直气壮地说
`ninja: no work to do`。历史上"门禁漂移/某模型忽然崩"的同形现象都应先排除这一条。
本次处置：`ninja -t clean ninfer ninfer-perplexity` 后全量重编（797 目标），
**此后本文所有数值以全量重编的二进制为准**（见 §4.4 与 §9）。

**P0.7（新增，构建可信度）**：给 CUDA/C++ 编译恢复依赖输出（`-MD` /
`CMAKE_CUDA_DEPFILE_FORMAT=gcc` / `CMAKE_DEPENDS_USE_COMPILER`），使
`ninja` 能看见 `#include`；在此之前，凡改头文件必须清理对应目标文件，
并把这条写进 `docs/maintainer` 的构建约定。

**对 P11 的影响解除**：MoE 载体存在（此前记的"当前不存在"作废）。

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

### 5.1 宿主张量装不下 payload 时，4K prefill 会**静默算错**（P0.8，本轮最高优先）

起因是用户要求"不要开太大的 pin，会卡死任务"（此前记的上限是 21/23 GiB），于是把
`NINFER_EXPERT_HOST_ARENA_MB` 逐档压小重跑 4K 门禁。结果**不是变慢，是算错**：

| arena | `[preheat] … refused: every slot is in flight` | prefill | decode | 4K 24-id |
|---|---|---|---|---|
| 21,504 MiB（21 GiB）×3 | **45 条** | 1.36 / 1.42 / 1.46k | 20.5 / 20.7 / 20.2 | 第 1、3 次相同但**与冻结值分叉**；第 2 次又不同 |
| 23,552 MiB（23 GiB）×2 | 大量 | 1.41 / 1.42k | 20.6 / 21.4 | 两次都错，且出现 `78738` 连出 5 次的垃圾续写 |
| 30,720 MiB（30 GiB）×1 | **4 条** | 1.56k | 22.6 | 前 18 个 token 一致，第 19 个起分叉 |
| 32,018 MiB（= `want`）×1 | **0 条** | 1.65k | 24.2 | **与冻结值逐位相同** |
| 缺省（whole，32,018）×2 | 0 条 | 1.65 / 1.61k | 24.1 / 23.7 | **两次逐位相同** |

冻结值（payload 级 arena 才成立，两次以上复现）：

```
760 1156 369 9859 728 310 1076 3655 11 1042 728 37781 13 561 1156 579 1118 328 3793 1 557 328 3793 1
```

机制（日志直接给出）：`want=32018 MiB` 是全部 73,728 个专家各一份槽位；arena 小于它时，
`[preheat] tier fill bank=NN refused: host expert arena: every slot is in flight` 逐层出现，
该层 distinct 专家集合只能靠**淘汰 + 按需上传**满足，而按需路径与上传流水线（`uploaded=…`
`ondemand=…` `src_ssd=…` 在 21/23 GiB 下真实触发，32 GiB 下为 0）叠加后结果依赖时序：
同一配置三次跑出两种序列，30 GiB 只差 4 条 refusal 也仍然分叉。

反证：**同一 21/23 GiB 下短提示 24-id 门禁 2/2 逐位一致**（§3），所以缺陷只在多 chunk
prefill 的按需/淘汰路径，不是全局数值问题；也不是把 `NINFER_UPLOAD_*` 拿掉就能规避
（`k4k_min21_*` 去掉 `TURNS/STAGE/WINDOW/ROW_BLOCK` 后同样分叉）。

结论与处置：

1. **判据**：`refusals > 0` 的进程，prefill 结果一律不可信；门禁必须记录 arena 与 refusal 计数。
2. **P0.8（新增，优先级高于 P1–P7）**：让"tier 小于 payload"这条路径要么正确、要么
   **fail-loud 拒绝启动**（当前是静默错）。在这条绿之前，本机 prefill 只认 payload 级 arena。
3. **与用户约束的关系**：把 pin 压到 21/23 GiB 并不能换来安全，只换来错答案；
   真正危险的是"两个进程各占 32 GiB"（提交余量耗尽而卡死），而不是单进程 32 GiB。
   串行单进程 + 32,018 MiB 已连续跑通 5 次（16.1–17.6 s），见 §5/§9。
4. **P7 的算术不变**：payload 级 arena 下 prefill 1.61–1.65k、内核 1.007 s、空洞 1.75 s
   ——P7 仍然只做"把上传腿藏进 compute"这一件事。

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

### 6.4 内核族 census 与线性 n 档分布（P0.2）

`NINFER_KERNEL_CENSUS=1` 让每个内核族在退出时打印 `calls / cols_sum / blocks_sum /
cols_max / blocks_min`；`NINFER_LINEAR_BYTES=1` 每 2,000 次 `ggml::linear` 打印一次
按 `n` 分档的调用数与权重字节。一次 24-token 门禁跑（55 列 prefill 段 + 24 token decode 段）
同时给出两张表（`.temp/p0/census24.err.log`）：

| 内核族 | calls | cols_sum | cols_max | 说明 |
|---|---|---|---|---|
| `ggml::linear` | 5,388 | 24,528 | 55 | 稠密线性（ggml 编码权重） |
| `mix::up_mma_mix` | 2,425 | 7,760 | 55 | 混合 MM，MoE 上半 |
| `ggml::routed_swiglu_gate_up` | 1,152 | 1,200 | 2 | **decode 形状（1–2 列）** |
| `ggml::routed_swiglu_down` | 1,152 | 1,200 | 2 | 同上 |
| `ggml::swiglu_pair_tail` | 1,104 | 1,104 | 1 | decode-only |
| `ggml::routed_swiglu_down_item` | 240 | 13,200 | 55 | prefill 分项 |
| `ggml::routed_swiglu_gate_up_item` | 48 | 2,640 | 55 | prefill 分项 |
| `bf16_a16_mma` | 99 | 5,392 | 55 | |
| `q5_rowsplit_c128` / `q5_rowsplit_gemm_mma` | 36 / 36 | 1,980 | 55 | |

`ggml::linear` 的权重字节分档（第 4,000 次采样：累计 **24.83 GB**）：

| n 档 | calls | 累计字节 | 单次权重 |
|---|---|---|---|
| 6144 | 1,746 | 16.91 GB | 9.7 MB |
| 2048 | 1,312 | 4.56 GB | 3.5 MB |
| 2560 | 314 | 2.78 GB | 8.9 MB |
| 512 | 436 | 0.41 GB | 0.9 MB |
| 640 | 192 | 0.16 GB | 0.8 MB |
| **1536** | **0** | **0** | **空档** |

→ P1.3（线性 kernel A/B）的分档就是这张表：**n6144 一档占 68% 的字节**，n2048 占 18%，
其余三档合计 14%；n1536 档在本 artifact 上从未命中，Strata 的分组 mmvq 若按它调参等于空调。
→ 每 token 的 `ggml::linear` 调用数 ≈ (5,388 − 55 列段) / 24，与台账"每 token 1,632 次
`ggml::linear`"同量级；P5 的融合清单以本表为准（decode 段的 `cols_max=2` 说明 24 次
`routed_swiglu_gate_up/down` 每次 1–2 列，token 维度上完全没有批量）。

---

## 7. 基线四：Qwen3.8 dense 27B（回归对照，可用）

`R:\model\qwen3_8_27b_v3\qwen3_8_27b_v3_gguf_q56.ninfer`（17.5 GiB），干净环境：

* exit 0，墙 5.24 s，`prefill 508.4 tok/s`（6 token 提示）、`decode 29.5 tok/s`。
* 旧口径 16-id（自由提示）：
  `1596 1144 310 5707 310 1156 25 328 760 6511 314 9338 369 3158 8722 57879`。

### 7.1 三模型门禁脚本（P0.3）

`tools/gate3.ps1`：一条命令、三个模型、同一个短提示、逐 token 比对，外加可选的
PPL+dump 复检。

```powershell
.\tools\gate3.ps1 -Model all          # 三模型 id 门禁
.\tools\gate3.ps1 -Model all -Ppl     # 再加 qwen4exp 的 PPL + dump sha256
.\tools\gate3.ps1 -Model moe35b -Record   # 有意改动后重录期望值
```

首次全绿（2026-12-06，串行单进程）：

| 模型 | 冻结 16/24-id | decode |
|---|---|---|
| qwen4exp（`--max-new 24 --kv-dtype fp8`） | `760 1156 369 9859 264 4145 3296 883 264 328 895 938 5968 1 318 7949 4816 310 381 264 82170 364 328 895` | 20.8 tok/s |
| Qwen3.6-MoE 35B（`--kv-dtype bf16`，池不固定） | `8160 579 264 7047 1817 25 271 16 13 220 2972 2014 53983 2570 5396 64700` | 225.5 tok/s |
| Qwen3.8 dense 27B（`--kv-dtype fp8`） | `1596 1144 310 4087 1156 579 4145 3296 25 328 760 6511 314 9338 369 3158` | 28.7 tok/s |
| qwen4exp PPL | `58.1452`，dump `e54f9cb14ec24e33` | — |

脚本内置四条纪律：起跑前**拒绝**有存活 `ninfer*` 进程；空期望值 + 无 `-Record` 判 **FAIL**
而不是 skip；模型缺失判 FAIL；超时强杀并断言无残留。35B 一栏**故意不固定专家池**——
19 GiB 池 + 32 GiB 宿主张量同进程会把提交余量吃穿（§5.1 的教训），id 才是门禁，
速度列只在同一池口径下可比。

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
6. **P0.8（新增，插在 P1 之前）**：tier 小于 payload 时 4K prefill 静默算错（§5.1）。
   P3「统一地址空间 + 实测 pin 预算」的前提是"小 tier 只是慢"，本轮证明它还会错；
   在该路径修好或 fail-loud 之前，P3 的 pin 预算实验一律以 payload 级 arena 为对照臂。
   **2026-12-06 裁决：A（fail-loud）与 B（正确性修复）都不单独做，随 P3 的调度重构一起改；
   在此之前它只作为测量前置条件（§10.3）。**
7. **P0.7（新增）**：`build-win` 没有依赖文件，改头文件不会触发重编（§4.2）。
   这是把"一次误判"变成"一次门禁"的项，列在 P1 之前收口。

---

## 9. 门禁现状

| 门禁 | 状态 |
|---|---|
| 24-id 逐位（短提示） | **PASS**（全量重编后 3/3；`NINFER_EXPERT_HOST_ARENA_MB=21504` 下另 2/2 一致） |
| 4K 首 token + 24-id | **PASS，但只在 payload 级 arena 成立**（§5.1；refusals>0 时不可信） |
| PPL | **已可运行，重录为 `58.1452`**（口径见下）；全量重编后的 `ninfer-perplexity.exe` 复跑同值、dump 逐位相同 |
| logits dump | 重录为 `e54f9cb14ec24e33`（sha256 前 16 位，见下） |
| `[ring2] artifact=0` | 未跑（本轮未触 RING2 路径） |

**门禁的环境前置（新增，必须一起记录）**：

* 宿主张量取 payload 级（`want=32018 MiB`，即缺省），并检查日志里
  `[preheat] tier fill bank=… refused: host expert arena: every slot is in flight` **为 0 条**；
* 单进程串行：启动前确认 `Get-Process ninfer*` 为空，结束后确认无残留；
* 构建必须是全量重编产物（见 §4.2）；改过头文件后的增量二进制不得用于门禁。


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
2. ~~P0.2 内核族 census + 线性 n 档分布~~、~~P0.3 三模型门禁脚本~~ **已完成**（见 §6.4 / §7.1）。
3. **P0.8：按 2026-12-06 的裁决推后到 P3**（用户指示："这两个 A、B 都可以先不处理，
   后续实现 P3 的时候就会将整个调度流程改造调整"）。在 P3 之前，它只作为**测量前置条件**
   存在：门禁必须用 payload 级 arena、`[preheat] … refused` 计数为 0、单进程串行。
4. P0.7：给 CUDA/C++ 恢复依赖输出，让 ninja 看得见头文件（§4.3）。这是唯一未收口的 P0 项。
5. P0.6 已随全量重编恢复（`tools/gate3.ps1` 实测 225.5 tok/s、16-id 冻结），补一次
   带池固定的性能复测即可写进 P11 的性能账。
6. P1.1：pinned 上传腿退化 A/B（旧二进制 + 环境旋钮）。
7. 以上落定后进 P1 内核 A/B（P1.1 注意力 → P1.2 MoE → P1.3 线性 → P1.4 prefill 主循环），
   产物写 `docs/maintainer/qwen4exp-decode-kernel-ab.md`。
