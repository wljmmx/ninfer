# QSA rk4v4 INT8 IMMA prompt attention: profile, arithmetic core and port plan (task-9)

- 日期：2026-12-31。ninfer 工作树 `H:\TeleAgentWorks\ninfer-4090-port\ninfer`，HEAD `b5ff43ab7`
  （工作树含其他队友 task-1..8/10 的未提交改动；本任务只改 `src/ops/softmax_attention/qsa/**`、
  新增 `tests/ops/softmax_attention/qsa/test_qsa_rk4v4_i8.cpp` + 在 `tests/ops/softmax_attention/qsa/tests.cmake`
  注册、以及本文件）。
- Strata 参考：`H:\TeleAgentWorks\.temp\strata-official`，tag `v0.2.47`（`03bfd7fa6`）；对照提交
  `43a8c2095`（INT8 m16n8k32 QSA prompt attention for `--kv q4_0`，+343 行，`qsa_prompt_attn.cu`）与
  `3a0641e4f`（FP16-H16 QSA block selection，`qsa_select.cu` +537、`prefill.cpp` +13）。
- 本任务**未运行** ninja/cmake 构建、未启动/停止任何 GPU 服务、未提交。新测试用一个独立 g++ 命令
  （不入库）编译并运行通过；`sparse_gqa_launch.cu` 的改动只做了 diff/格式与人工审查，等 lead 构建验证。
- 行号以当前工作树为准；前置评估见 `docs/maintainer/strata-0-2-47-conditional-port-review.md` §2.1/§2.2
  （本文件不重复其逐项论证，只补新证据、新实现和可执行的 kernel 设计）。

## 0. 结论速览

| 项 | 结论 | 状态 |
|---|---|---|
| `43a8c2095` rk4v4 版 INT8 IMMA prompt kernel | 不能照抄 q4_0 数据面；可映射成 4-warp/128-thread、32-key chunk、int8 K/V 的 rk4v4 内核（约 350–500 行）。**本轮未实现/未接线** | 已设计（§4），未落地 |
| rk4v4 INT8 算术核心（split2、int4 解码、QK/PV 组模拟） | 实现为 CUDA-free 头文件 + host 测试；测试证明 INT8 模拟比现 FP16 R0 路径误差约小 10× | **已实现**（§6） |
| 只读 profile（QSA prompt attention 在 262K prefill 的占比） | 扩展现有 `NINFER_QSA_TIME` 到 streamed launcher，并打印实际 kernel 变体；默认关、只在 prompt 形状（queries≥256）触发 | **已实现**（§2.3），需 lead 跑数（§2.4） |
| `NINFER_QSA_RK4V4_I8` | 预留开关：默认关；显式 `=1` 时 rk4v4 streamed 调用只打印一次"保持 FP16 R0 路径"提示，不改变任何 launch | **已实现**（§6.2） |
| `3a0641e4f` FP16-H16 indexer | **不适用**：ninfer indexer 是 FP32 全序精确 top-k、窗口最多 256 行；只记录评估，不写代码 | 已评估（§5） |
| lead 默认项 | 无。`NINFER_QSA_RK4V4_I8` 不进 `controller_recipe.h`，保持 unset | — |

**优先级判断（基于现有实测）**：`43a8c2095` 的价值上限比 conditional review 预估的"低个位数 % prefill"
还要更窄——现有 rk4v4 R0 kernel 在 262K deep chunk 已经是 **~670 GB/s 的带宽受限**路径
（§2.1 数字），而 INT8 IMMA **不能减少 rk4v4 的读取字节**（码平面 128 B/行 + scale 平面 8 B/行不变），
只能省片上解包/计算。因此先跑 §2.4 的只读 profile + ncu 判断是否 compute-bound，再决定下一轮是否写 kernel。

## 1. 现状：rk4v4 streamed prompt attention 的 R0 FP16 路径（baseline）

调用链（全部在本工作树）：

1. `src/models/qwen3_8_flash/execution/qsa_layer.cpp:1171`（以及 host-tier 拆分分支 `:1074`）调用
   `ops::qsa_sparse_gqa_streamed`；`NINFER_QSA_OP_TIMING` 在这个文件的 `QsaOpTimer`（`:71-109`）给出一条
   `[qsa-t] layer=N host: prep=... idx=... gqa=... tail=... | gpu: prep=... idx=... gga=... tail=... total=... ms`。
2. `src/ops/softmax_attention/qsa/sparse_gqa.cpp:129-180` 校验并调用
   `detail::qsa::launch_sparse_gqa_streamed`。live 只接受 `BFloat16` 或 `RotatedInt4KeyInt4ValueGroup64`
   （`prepare.cpp:144-152`；launcher 的 switch `sparse_gqa_launch.cu:699-709`）。
3. `src/ops/softmax_attention/qsa/sparse_gqa_launch.cu:565-749` 组装 `SparseGqaArguments`
   （streamed slot planes `:588-627`，`stream_host_slots` `:630`）后 dispatch。
4. `launch<Storage, VectorCache, Streamed>`（`sparse_gqa_launch.cu:189-287`）：
   - long-context prefill（`visible>2051`，`sparse_gqa_plan.h:47-55`）→ `plan.instance == Mma`、
     `partial=false`、`splits=1`、`key_rows=32`（描述值；launcher 实际用 16）。
   - `mma_small_chain(queries)`：`queries>=256` 时为真（`sparse_gqa_launch.cu:24-31`），
     `mma_single_slice` 同为真（`:33-40`），`a.key_rows=16`（`:42-44`）。
   - streamed + rk4v4（量化、VectorCache、`!kSparseRotatedValue`）进入 R0 分支
     （`:254-280`）：默认 `single_kv=2`（`:261-268`），`queries>=256` 时调用
     `launch_mma_single_kv<..., InPlace, Streamed>`（`:272-274`）。
   - 实际 kernel：`sparse_gqa_mma_kernel<RotatedInt4KeyInt4ValueGroup64(6), N=16, Warps=1,
     VectorCache=true, Load=InPlace, Direct=true, Slices=1, Streamed=true, SingleKV=true>`，
     `__launch_bounds__(32, 10)`（`sparse_gqa_kernel.cuh:272-285`）。1 warp/CTA，16-key tile，
     8.3 KB 单 K/V 共享缓冲（R0）。
5. kernel 内部：
   - Q prologue：`sparse_gqa_prepare_query<Storage, 1, 1>`（`sparse_gqa_cache.cuh:196-234`）把 12 个
     query head 的 BF16 Q 在 fp32 里做 `normalized_hadamard_d256_inplace`（`:213`），再按 fp16 写回共享
     内存（`:216-218`），`ldmatrix_x4` 进寄存器（`sparse_gqa_kernel.cuh:46-51`）。
   - K/V staging：`sparse_gqa_addresses`（`sparse_gqa_tile.cuh:51-135`）从 `stream_slots` 解析 4-token
     块地址（slot<0 时读 host 块 + `debug_fallback_reads`，`:88-118`）；R0 把 rk4v4 的 128 B 码 + 8 B
     scale 用 `cp.async` 放进 8 KB 缓冲再原地展开成 fp16（`sparse_gqa_tile.cuh:137-237,241-266`）；
     解码是 `sparse_gqa_decode_rk` / `sparse_gqa_expand`（`sparse_gqa_cache.cuh:66-98,130-144`）：
     `int4 code * __half2float(scale[group64])`，再 `pack_f16x2`。
   - QK：`ldmatrix_x2` + `mma_f16`（`sparse_gqa_kernel.cuh:78-89`，`sparse_gqa_cache.cuh:236-243`）；
     softmax 状态为 `Bf16KvSoftmaxRow`（`ops/softmax_attention/common/bf16_softmax.cuh:18-44`），
     `scale = kLog2E/16`（`sparse_gqa_kernel.cuh:62`），raw score 为 `dot/16` 去掉 attention scale 的
     部分，与接口契约 `include/ninfer/ops/qsa.h:284-286` 一致。
   - PV：`mma_f16`（`sparse_gqa_kernel.cuh:140-153`），概率先 `pack_f16x2`（`:135-136`）。
   - 输出：`Direct=true` 时逐行 `sparse_gqa_store`（`:223-229`）→ sigmoid(gate) + BF16
     （`sparse_gqa_epilogue.cuh:9-16`）。rk4v4 的 V 在原坐标系（K 旋转、Q 随 K 旋转），
     不需要 `sparse_gqa_inverse_rows`（`sparse_gqa_kernel.cuh:242-257` 只对
     `kSparseRotatedValue` 即 nvfp4/K8V4 触发）。
   - 无 partial merge（`plan.partial=false`），无 split：一个 CTA 负责一个 (query, kv_head) 的全部选中支持集。

## 2. 262K prefill 占比：已有证据、缺口与只读 profile 方案

### 2.1 已有实测（二手证据，不是本任务新跑）

- `docs/maintainer/qwen4-qsa-sparse-gqa-occupancy-redesign.md` §163（`:5404-5441`）在 262K C1 eager
  配方（slots65536、`NINFER_QSA_INDEX_WINDOW=256`、`REFINE_FAST=1`、window256/refine_fast，deep chunk
  2048 tokens）给出每 deep chunk（10 个 QSA 层）的 `[qsa-t]` 均值：

  | deep chunk 项（10 QSA 层） | ms/chunk |
  |---|---:|
  | prep | 4.3 |
  | indexer（score+partition+finish+refine） | 33.1 |
  | resolve+upload（`NINFER_QSA_TIER_TIMING`） | 1.2 |
  | **GQA kernel（rk4v4 streamed R0 单 KV InPlace，16-key/1-warp/CTA）** | **34.0** |
  | QSA 合计 | ≈72.5 |

- 同文档 `:5433-5435`：GQA kernel 每层读 `2048 queries × 512 blocks × 2176 B ≈ 2.28 GB`，
  34.0 ms/chunk（10 层，即 3.4 ms/layer）⇒ **~670 GB/s，已接近显存有效带宽**。
- 同文档 §158（`:4866-4888`）是更早的 resolver 配方：g_gqa 53.95 ms/chunk，其中约 20 ms 是旧单 CTA
  resolver；resolver 并行化后即 §163 的 34.0 ms。
- 总量换算（旧 262K C1 eager 配方 TTFT 36.94 s / 7.07k tok/s，§163 `:5404` 起）：262144/2048 = 128 个
  chunk × 34.0 ms ≈ **4.35 s**，即该配方 262K TTFT 的 **≈11.8% 是 GQA kernel 全部**。"把 GQA kernel
  降到 0"才值 11.8%；INT8 IMMA 只能回收其中可计算化的那部分。
- 当前 live 配方（q4native、262K、C4/C8、chunk 4096、host tier/磁盘 backing）整体 prefill 明显更慢
  （conditional review 记录 1.2–1.5k tok/s 量级），GQA kernel 的绝对时间仍是每 token 近似恒定
  （~4.3 s / 262K），因此 live 占比大概率**低于** 11.8%（约 2–6%）。必须实测确认。
- §156（`:4597-4665`）另一份 C1 262k 剖析：deep chunk ≈455 ms 里 `mixer.attn 102.4`（QSA ~90 +
  dense ~10）——这是包含 prep/indexer/resolver/gqa 的整层口径，不能当作 GQA kernel 占比。

### 2.2 缺口

1. 上述 34.0 ms 来自旧 eager 配方与 `NINFER_QSA_TIER_TIMING`（模型层，包住整个 `qsa_sparse_gqa_streamed`
   调用）；没有当前 live recipe（chunk 4096、C4/C8、host tier、`NINFER_QSA_PREFILL_SPLITS=1`）下
   **kernel 自身、按实际 launch 变体**归属的证据。`NINFER_QSA_TIME` 之前只在 **paged** launcher
   （`sparse_gqa_launch.cu:370-390,543-563` 附近的旧代码）打印，streamed 路径没有。
2. 需要确认 prompt 形状确实走了 R0（`keys=16 warps=1 slices=1 single_kv=1 load=inplace z=1`），而不是
   all-select / 双缓冲 / Direct / 分片。
3. 需要确认 slot<0 host fallback 读取没有混进测量窗（`NINFER_QSA_FALLBACK_PROBE`）。

### 2.3 本任务新增的只读计数点（已实现）

在 `launch_sparse_gqa_streamed`（`src/ops/softmax_attention/qsa/sparse_gqa_launch.cu:654-736`）加入：

- `NINFER_QSA_TIME=1`（存在且非空）时，对 **prompt 形状 launch**（`queries >= kSparseGqaDirectQueries`，
  即 ≥256；与 sparse 小链预热几何同一个界）记录一对 cuda event，dispatch 后 `cudaEventSynchronize`
  并打印一条 `[qsa-time]`。**decode（queries<256）与 T2 图不创建 event、不同步**；默认（env 未设）
  零行为变化。
- 行格式（一次调用一行，前 4096 条）：
  `[qsa-time] streamed=1 call=N tokens=T batch=B queries=Q qh=H kvh=K selected=S plan={rows=.. splits=.. inst=.. partial=..} vector=V storage=rk4v4 variant={kind=mma keys=16 warps=1 slices=1 single_kv=1 load=inplace cache=1 z=1} ms=X.XXX`
  - `plan.inst`：0=Mma、1=Simt、2=FullPrefix（枚举见 `sparse_gqa_plan.h:12`）。
  - `variant` 由 dispatch 分支实际填充（`SparseGqaLaunchVariant`，`sparse_gqa_launch.cu:18-32`；
    填充点 `:80-94`、`:163-177`、`:196-213`）：只在调用方传入非空指针时写，**不参与任何决策**。
  - 若 plan 是 FullPrefix，`kind=all_select keys=64 warps=4 slices=2 z=2`；若 Simt 则是 `simt`。
- 代价：只在 env 打开且 queries≥256 时做 event create/record/sync；对 262K prefill 每个 QSA 层每个
  chunk 一条（10 层 × 64 chunk=640 条，不截断）；同步会让计时串行化，**只用于诊断**，不要进 live/压测
  基线；不要和 CUDA graph 捕获同时用（graph 下 `cudaEventSynchronize` 不合法，故要求
  `--no-cuda-graph` 的诊断跑法）。
- paged 路径 `NINFER_QSA_TIME` 仍是旧的"前 22 次调用"行为，未改动。

### 2.4 给 lead 在 RTX 4090 上执行的只读命令

前提：先按 §7 构建（仅 QSA 头/测试与 `sparse_gqa_launch.cu` 改动；**不启动/停止任何 live 服务**，跑独立
进程即可）。下面用 release 版的可执行文件做硬编码示例，具体 exe 路径以 lead 的构建产物为准。

**A. QSA op 归属（已有，无需新代码）**：在 262K prefill 跑里同时开
`NINFER_QSA_OP_TIMING=1`（已有）+ 新 `NINFER_QSA_TIME=1`（streamed kernel 级别）+ 只读
`NINFER_QSA_FALLBACK_PROBE=1`：

```powershell
# 诊断跑法：--no-cuda-graph、独立进程；按团队实际 262K 配方替换 --weights/其余参数
$env:NINFER_QSA_OP_TIMING="1"
$env:NINFER_QSA_TIME="1"
$env:NINFER_QSA_FALLBACK_PROBE="1"
& .\ninfer_bench.exe --weights <262K q4native artifact> --max-ctx 262144 --kv-dtype rk4v4 `
    --spec none --prefill-chunk 4096 -p 262144 -n 8 -r 1 --warmup 1 --no-cuda-graph 2> qsa_prompt_profile.err
```

采集与判读：

1. `[qsa-t] layer=... gpu: prep= idx= gga= tail= total=`：每个 QSA 层一条；把 10 个 QSA 层的
   `gpu gga` 求和为 `GQA_op_ms/chunk`，`total` 求和为 `QSA_ms/chunk`。
2. `[qsa-time] streamed=1 ... variant={...} ms=`：每条 prompt launch 的 **kernel 自身** 时间；
   确认 deep chunk 行为 `storage=rk4v4`、`plan={rows=16 splits=1 inst=0 partial=0}`、
   `variant={kind=mma keys=16 warps=1 slices=1 single_kv=1 load=inplace cache=1 z=1}`。
   若 `keys/warps/single_kv/load` 不是这一组，说明 env（`NINFER_QSA_GEOM`/`NINFER_QSA_SLICES`/
   `NINFER_QSA_SINGLE_KV`/`NINFER_QSA_PREFILL_SPLITS`）改了路径，先记录再比较。
3. `[qsa-fallback] ... slot_misses=`：deep chunk 必须为 0；非 0 时 `[qsa-time]` 混入 UVA host 读取
   （按 design 会慢），该窗口不能作为 kernel 基线。
4. 占比分母：用同一次运行的 TTFT/总 prefill 时间（或 `NINFER_STAGE_TIMING` 的 prefill span），
   不要用带 `[qsa-time]` sync 的 wall 做吞吐结论；kernel ms 来自 event 对，不受 sync 影响（只是串行化）。
   推荐再跑一次**不带** `NINFER_QSA_TIME`、只带 `NINFER_QSA_OP_TIMING=1` 的 run 取 wall/TTFT 分母，
   另跑一次只带 `NINFER_QSA_TIME=1` 取 kernel ms。
5. 快速聚合（示例）：`[qsa-time]` 的 `ms=` 求和 ÷ 262K prefill wall = GQA kernel 占比上限；再与
   `[qsa-t]` 的 `gga` 总和对比，差值即 event 口径下的 launch/排队噪声。

**B. 判断 kernel 是否值得 INT8 化（ncu，只读）**：用一个小 chunk 的独立进程抓一次 prompt kernel：

```powershell
$env:NINFER_QSA_TIME="1"   # 仅用于确认形状；ncu 下可关
ncu --target-processes all --kernel-name regex:sparse_gqa_mma_kernel `
    --launch-skip 1 --launch-count 1 `
    --metrics gpu__time_duration.sum,dram__bytes_read.sum,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,smsp__inst_executed_pipe_tensor.sum,smsp__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,launch__occupancy_limit_shared_mem `
    .\ninfer_bench.exe --weights <artifact> --max-ctx 262144 --kv-dtype rk4v4 --spec none `
    --prefill-chunk 4096 -p 8192 -n 1 -r 1 --warmup 0 --no-cuda-graph
```

（kernel 名/launch-skip 依构建后的符号与前面的 warmup/decode launch 调整；本仓库审计 182 记录过 ncu 与
engine 计时在个别 artifact 上差 10×，所以 **占比以 `[qsa-t]`/`[qsa-time]` 为准，ncu 只看内部瓶颈**。）

**C. 决策门（建议）**：

- 若 deep chunk 的 `Σ [qsa-time] ms / TTFT < 5%`：**不值得**写 INT8 kernel（存档设计即可）。
- 若 ncu 显示 DRAM 吞吐已达峰值 ~80%+（与 §2.1 的 ~670 GB/s 相互印证）：INT8 只能省片上计算，
  上限是"算力受限的那部分"，先估 `sm__throughput` 与 tensor/Nsight stall（long_scoreboard 占比）；
  若主要是 long scoreboard（等访存），**同样不值得**。
- 只有"占比 ≥ 5–8% 且 kernel 明确 compute/解包受限（非 DRAM/long-scoreboard 受限）"才进入 §4 的
  kernel 实现，预期收益仍是 GQA kernel 的局部，不会超过其占比。

## 3. Strata `43a8c2095` 映射：q4_0 → rk4v4

Strata（`v0.2.47:engine/src/kernels/cuda/qsa_prompt_attn.cu`）：

- `Smem3Q4` `:2351`、`prompt_attn_i8v3_q4_kernel` `:2362`、`launch_i8v3_q4` `:2645`、
  `q4_i8v3_enabled()` `:2634`（读 `STRATA_QSA_Q4_I8V3`，`STRATA_EXACT` 禁用，默认 false），
  调用钩子 `:8074-8078`（`!turing && q4_i8v3_enabled()`）。
- 形态：HD=256、G=query/kv 头比（12，行 pad 到 16）、CH2=32 cells、128 线程（4 warps，每 warp 64 维）；
  Q 用 split2 成 hi/lo 两个 int8；K/V 是 `block_q4_0`（每 32 值一个 FP16 scale + 16 B 码，行 144 B），
  2 个块 36 B 经 9×u32 `__ldg` 解到 XOR-swizzled smem（`swz(cell,byte)=cell*64+(((byte>>4)^(cell>>1))&3)<<4+(byte&15)`，
  `:581`）；K 的每 32 值 scale 在 QK 后按 `s0a/s0b` 乘到 `join2(...)` 上；PV 也是 split2 A
  （`p * V_scale(32 值块)` 逐行 max 归一化）配 int8 V；`imma16832` `:1223`；`split2/join2` `:1271-1278`；
  `tr4x4` `:1289` 负责 V 的 4×4 字节转置。注释自称"unmeasured perf path"。

与 ninfer rk4v4 的逐项映射（**不能照抄的原因都在差异列**）：

| 维度 | Strata q4_0 | ninfer rk4v4（现状 / INT8 设计） |
|---|---|---|
| KV 码布局 | `block_q4_0` 交错 18 B/32 值；未旋转 | **独立平面**：K/V 各 128 B 码（256 个 int4，低 nibble=偶数维，`rk4_codec.cuh:11-15,84-93`）+ 8 B scale（4×FP16，每 64 维一组，`prepare_cache.cuh:114-148`）；streamed slot 2176 B = K 512 + V 512 + Kscale 32 + Vscale 32（含 head 维） |
| K 坐标系 | 原坐标系 | **normalized Hadamard 旋转域**（K 在 `prepare_cache.cuh` 写前旋转；Q 在 `sparse_gqa_cache.cuh:213` 旋转）；V 原坐标系。INT8 Q 必须从**旋转后的 fp32** 量化（不是从现有 fp16 副本） |
| Q 来源 | 全局 FP32 q pool | BF16 Q + 归一化 Hadamard（`/16`）；现状是 fp32 旋转后存 fp16 共享内存再 `ldmatrix` |
| scale 粒度 | 每 32 值 1 个 FP16（K、V 各 8 组/256 维） | **每 64 值 1 个 FP16（4 组/256 维）**：每 warp 负责 64 维正好 1 组；QK 的 2 个 k=32 IMMA 共用同一 K scale（比 Strata 还少一半 scale 组合）；PV 的每行 scale 在 64 维内一致（Strata 要在 2 个 half 间分别量化 A） |
| QK | split2 Q × int8 K，2 个 k=32 IMMA/64 维，按 32 值块乘 scale | 同样 split2 Q × int8 K；64 维组内 `hi/lo` 各累加后 `join2 * q_inv[row,g] * k_scale[key,g]`，4 个 warp 的部分和相加 |
| PV | split2 `p*Vscale(32)` 逐行 max，2 个 half 各一次量化；`tr4x4` 转置 V | split2 `p*Vscale(64)` 逐行 max，**每 warp 每 chunk 一次量化**（V 组 scale = 输出维组）；V 码来自 rk4v4 128 B 平面，`rk4_sign_extend_nibbles`（`rk4_codec.cuh:131-134`）可直接做 int4→int8，B 片段仍需 4×4 字节转置 |
| 寻址 | `ids`/`steps` 页表、`n`/`n_bid`、dead 权重 | streamed 4-token slot：`stream_slots[table_row*stride+g]`，slot<0 时走 host 块（`stream_host_slots`/`host_key...`，`sparse_gqa_tile.cuh:65-118`）；`work.size = counts*4+(p+1)%4`（`sparse_gqa_arguments.cuh:49-56`），≤2051 |
| softmax | exp2、online max/sum/alpha、`scale_log2` | 相同语义：`Bf16KvSoftmaxRow`（`bf16_softmax.cuh:18-44`）、`scale_log2=kLog2E/16`（`sparse_gqa_kernel.cuh:62`）；alpha 乘到 PV 累加器 |
| 输出 | 写 FP32 attn | `sigmoid(gate)` + BF16：`sparse_gqa_store`（`epilogue.cuh:9-16`）；Direct 路径才直写，非 Direct/partial 走 merge（本设计只在 Direct prefill 用） |
| 几何 | 128 线程/4 warp、32 cells | 现状 R0：**32 线程/1 warp、16 keys、16 行**；INT8 设计：128 线程/4 warp、32-key chunk（=8 个 4-token 块）、16 行（G≤12 pad 到 16） |
| 开关 | `STRATA_QSA_Q4_I8V3` opt-in、`STRATA_EXACT` 禁用、sm80 检查 | 预留 `NINFER_QSA_RK4V4_I8`（默认关；本轮仅提示并保持 R0）；未来加 `cudaFuncGetAttributes(...).binaryVersion >= 80` 检查（Strata `:2654`） |

## 4. rk4v4 INT8 IMMA prompt kernel 设计（下一轮实现；本轮未落地）

### 4.0 结论（2026-12-31，lead 的 262K profile + ncu）：**NO-GO，本轮不写 INT8 kernel**

lead 在 RTX 4090 / q4native / rk4v4 / `--no-cuda-graph` / pp262144 上测得（prefill 1612.96 tok/s，
单 pass wall ≈162.5 s）：

- `[qsa-time] streamed=1` 共 1280 条（2 pass × 64 chunks × 10 QSA 层），变体全部为
  `{kind=mma keys=16 warps=1 slices=1 single_kv=1 load=inplace cache=1 z=1}`、`storage=rk4v4`、
  `plan={rows=32 splits=1 inst=0 partial=0}`；pass2 合计 74.36 s ≈ wall 的 45.8%。
- 但 `NINFER_QSA_FALLBACK_PROBE=1` 显示 1280 个 launch 中 523 个有 ~0.7–1.4M `slot_misses`（首条非零在
  call=320，即 131072 token 之后），avg 266.15 ms；零 miss 的 757 个 avg 12.26 ms。pass2 的 74.36 s 中
  69.77 s（93.8%）来自非零 slot_misses 的 host UVA fallback，**零 miss 的 kernel 总时间仅 4.60 s**；
  若全部 zero-miss，640×12.3 ms ≈ 7.9 s，仅约 4.9% wall（低于 5–8% 门槛）。根因与修复见 task-22 的
  `docs/maintainer/qsa-a3-a7-streamed-kv-verification-2026-12-31.md`（n_slots=32768 不足 + direct 分支
  resolver overflow；A3 chunking 修复，不是 INT8 能解决的问题）。
- ncu（pp8192 单 kernel，grid 8192×1、32 threads）：gpu time 14.99 ms，`dram__bytes_read` 136.84 MB，
  DRAM throughput 9.48% peak，SM throughput 33.44%，warps_active 10.32%，255 regs/thread，shared-mem
  occupancy limit 5 blocks。**低 occupancy / latency 受限，不是 DRAM 饱和**；但 INT8 IMMA 不减少 rk4v4
  读取字节（码/scale 平面 2176 B/块不变），只能省片上解包/计算，而 `rk4v4_i8.h` host 测试显示的误差优势
  无法抵消"零 miss 基线只有 4.9% wall"的上限。

**决定**：保留 `rk4v4_i8.h` 算术核心/本设计文档作为规格；不写 CUDA kernel，不加 `NINFER_QSA_RK4V4_I8`
的行为分支（仍只打印一次提示）。真正的优化点是 host fallback 本身（A3/A7，task-22）。

### 4.1 分派与前置条件

- 只在 `NINFER_QSA_RK4V4_I8=1` 时尝试；默认走现有 R0 f16 路径，**decode/T2 图零改动**。
- 仅当 `storage == RotatedInt4KeyInt4ValueGroup64`、`Streamed == true`、`VectorCache == true`、
  `plan.instance == Mma`、`plan.partial == false`、`queries >= 256`（即 prompt 小链、一个 CTA 负责整个
  支持集）且设备 binaryVersion≥80 时替换 `launch_mma_single_kv<...InPlace...>` 的 R0 调用；其余情况
  （BF16、Simt、FullPrefix、partial/merge、decode、`NINFER_QSA_SINGLE_KV=0/1/3`/GEOM/SLICES 显式
  ablation、sm<80）**自动回退**到现有路径。`plan.partial` 的 online-softmax split/merge 数值顺序不变，
  INT8 路径不碰 merge。
- 开关解析沿用 `rk4v4_i8.h:56` `rk4v4_i8_requested()`（Strata `flag_on` 语义）；显式 `NINFER_QSA_SINGLE_KV`
  / `GEOM` / `SLICES` 与 i8 同时出现时的优先级在实现时固定并写进测试：建议 i8 优先且打印一次提示，
  或者接受 A/B 时要求清空这些 env（当前 `single_kv=2` 默认在 i8 关闭时才生效）。
- 架构回退：仿 Strata `:2651-2667`，首次调用用 `cudaFuncGetAttributes` + `cudaFuncSetAttribute`
  （动态 shared）并缓存每设备状态；失败则 `return false` 回退 f16。

### 4.2 CTA 几何与共享内存预算（建议）

- grid：`dim3(queries * kv_heads, 1, 1)`，`blockDim = 128`（4 warps）。每 warp 固定负责 64 维组
  `g = warp`（QK 的 K 维组；PV 的输出维组也正好是 g）。
- 每 chunk `N = 32` keys（8 个 4-token 块；`work.tiles = ceil(n/32)`，n≤2051 → 最多 65 chunk）。
- 共享内存建议布局（合计 ~25–27 KB → sm_89 100 KB/SM 下 3 CTA/SM = 12 warps/SM，对比 R0 10 warps/SM；
  `__launch_bounds__(128, 3)`）：

  | 区域 | 大小 | 说明 |
  |---|---:|---|
  | `kv_i8[4][32][64]` | 8 KB | 每 warp 自己的 64 维 × 32 keys，XOR swizzle（按 Strata `swz` 思路按 cell 混排）；K 用完复用于 V（R0 同思路） |
  | `q_hi[16][256]`, `q_lo[16][256]` int8 | 8 KB | Q 的 split2 结果，按行/维存；**保留 15-bit Q**。若首版太复杂可退回 fp16 Q 副本（见 4.3 备选） |
  | `part[4][16][32]` float | 8 KB | 4 warp 的 QK 组部分和（或 [4][G][32] 仅 G 行=6 KB；pad 到 32 简化） |
  | `p[16][32]` float | 2 KB | softmax 概率（未归一化，相对 running max） |
  | `alpha[16]`, `m[16]`, `l[16]` | ~0.2 KB | 在线 softmax 状态（每行） |
  | `k_sc[4][32]`, `v_sc[4][32]` fp16 | 0.5 KB | 每 (key, 组) 的 K/V scale（或 V 阶段直接从 global 载入寄存器） |
  | 合计 | ≈26.7 KB | 3 CTA/SM；若 `part` 压到 [4][12][32] 则 ≈24.8 KB |

- 每 CTA 处理一个 (query, kv_head) 的 12 个 head 行（G=12；G=8 时仅前 8 行有效，16 行里其余 pad=0）。
- 寄存器风险：PV 8 个 n-tile × 4 float 累加器 = 32 + QK hi/lo 临时（每 8-key n-tile 8 个 int32，
  可逐 n-tile 归约后写入 `part`，不需同时保 4 个 n-tile）+ Q 片段 16 个 reg（hi+lo 各 8）≈ 90–130 regs；
  用 `__launch_bounds__(128,3)` 让编译器 cap 到 ≤170 regs，ncu 验证 spill=0。

### 4.3 Q prologue（旋转 + split2）

- 推荐：4 warp 各负责 16 行里的 4 行（`row = warp; row < 16; row += 4`），复用
  `normalized_hadamard_d256_inplace`（`hadamard_d256.cuh:46-65`）的逐行 fp32 变换（lane 持 8 维
  `lane+32*r`）；随后对 4 个 64 维组分别求 `absmax`（warp 内 shfl 归约，`r∈{2g,2g+1}` 的 64 个值）、
  `up=127/max`、`split2`（`rk4v4_i8.h:112`），把 hi/lo 字节写入 `q_hi/q_lo` 共享 tile（行主序，任意
  swizzle 只需与 A 片段读取一致）。每行每组的 `q_inv = max/127` 存到共享（16×4 floats）。
- QK 片段：A 为 m16n8k32 row-major，每 lane 4 regs（16 B）：`a0` 行 gid、k=`tig*4+[0..3]`；
  `a1` 行 gid+8 同 k；`a2/a3` 为 k+16 的同一行对。warp g 的 64 维 = 2 个 k=32 步，从 `q_hi/q_lo`
  按 (g, k-step, lane) 读出（`ldmatrix` 或 4 次 32-bit load；可加 swizzle 避免 bank conflict）。
- 备选（首版降风险）：直接复用现有 `sparse_gqa_prepare_query<Storage, 4, 1>` 产出的 fp16 Q 共享 tile，
  warp 从 fp16 读入再 split2 —— 算术仍全在 `rk4v4_i8.h` 契约内，但 Q 精度退回 ~11-bit（与现 FP16 路径
  同量级，仍不差于现状）；若采用，测试门槛仍用 host 模拟的 15-bit 版本只作上界，需在 GPU 测试里重标。
- 行/组全 0 时 `q_inv=0`，所有 code 为 0。

### 4.4 K stage + QK

- 每 chunk 32 keys = 8 个 4-token 块。地址逻辑照搬 `sparse_gqa_addresses`（`sparse_gqa_tile.cuh:51-135`）
  的 streamed 分支：`global = table_row * stream_block_stride + g`（g = 块序号，`start/4 + i`），
  `slot = stream_slots[global]`；slot≥0 → `key.data + slot*key_page + head*key_head`；slot<0 → host 块
  （`stream_host_slots` 映射或 legacy）+ `atomicAdd(debug_fallback_reads)`。**必须一并移植 host fallback，
  否则 overflow 后选块会读错**（现有 GPU 测试 `test_qsa_streamed_gqa.cpp:185-202` 专门覆盖 slot=-1）。
- 每 warp g、lane=cell（0..31）：从该行 K 平面的第 g 组取 32 B（offset `g*32`，16 B 对齐可 2×16 B
  `cp.async`，tail 行清零），解到 `kv_i8[warp][cell][0..63]`；同 lane 用 16-bit 读取得 `k_sc[warp][cell]`
  （fp16→float）。int4→int8 用 `rk4_sign_extend_nibbles`（`rk4_codec.cuh:131-134`）或
  `rk4_unpack_lo_fast/hi_fast` + 字节交错（host 语义由 `rk4v4_i8.h:78-93` 钉住：低 nibble=偶维）。
- QK：对 n-tile `nt=0..3`（keys `nt*8..+7`，n 维=key）：
  - k-step 0（维度 `g*64 + 0..31`）与 k-step 1（`+32..+63`）：`imma16832(acc_hi, A_hi, B)`、
    `imma16832(acc_lo, A_lo, B)`，B 每 lane 2 regs（`b0` 为 k 低 16、`b1` 为 k 高 16）取
    `kv_i8[warp][key][dim]` 的对应 4 字节（可沿 Strata 的 `swz(cell, byte)` 读取）。
  - 合计 hi/lo 各 4 个 int32 per lane（m16n8k32 输出：rows gid,gid+8 × cols 2*tig,2*tig+1）。
  - 写部分和：`score_part = join2(hi, lo) * q_inv[row,g] * k_sc[warp][key]`，存
    `part[g][row][key]`（每 lane 每 nt 写 2 cols × 2 rows）。
- `__syncthreads()` 后进入 softmax。

### 4.5 Online softmax（128 线程）

- 线程分工照 Strata（`qsa_prompt_attn.cu:2506-2545` 附近）：`t < G*8`（G=12 → 96 线程；G=8 → 64）：
  `r = t >> 3`（query 行），`sub = t & 7`，每线程 4 个 key `c = sub*4 + j`（j=0..3，共 32）。
  - `x[j] = (part[0][r][c] + part[1][r][c] + part[2][r][c] + part[3][r][c]) * scale_log2`；
    若 `start + c >= end` 则 `-INF`（尾块 mask）。
  - warp 内 8-lane 组（shfl xor 1/2/4，即 Strata 的 `for o=1; o<8; o<<=1`）求行 max；
    `m_new = max(m_old, mx)`；`alpha = exp2((m_old - m_new)*scale_log2)`（m_old=-inf → 0）；
    `e[j] = exp2(x[j] - m_new*scale_log2)`；`p[r][c] = e[j]`；tile_sum 经同样 shfl 求和；
    `sub == 0` 的线程更新 `alpha[r]`、`l[r] = l[r]*alpha + tile_sum`、`m[r] = m_new`。
  - 注意：ninfer 现状用 `exp2_approx`（`bf16_softmax.cuh`）与 raw-score 的 `__fmaf_rn`；INT8 路径应
    复用同一 `exp2_approx` 语义以保持与 fp32 参考的误差量级一致（host 测试用 `std::exp2` 仅做设计验证）。
  - 行 r ≥ G 的 pad 行可跳过（它们不写回）。
- `__syncthreads()` 后进入 V stage/PV。

### 4.6 V stage + PV

- 复用 `kv_i8[4][32][64]`：每 warp g 从 V 平面取 32 keys × 自己的 64 维组（V 码行也是 128 B，组 g 在
  offset `g*32`；V scale 在 V scale 平面 `scales[g]`，经 `v_sc[warp][cell]`）。
- A 片段（`p * v_scale`，m16×k32 行主序）：每 lane 负责行 gid、gid+8，k（key）位置
  `tig*4+[0..3]` 与 `tig*4+16+[0..3]`（即每 lane 每行 8 个 key）。
  - 逐行 max：`a = p[row][key] * v_sc[warp][key]`，在 tig 的 4 个 lane 间 shfl xor 1/2 求 max
    （覆盖 32 keys）；`up = 127/max`；`split2(a*up)` → `a_hi[4]`, `a_lo[4]`（每 reg 4 字节）。
    这正是 `rk4v4_i8.h:192` `pv_group` 的契约（per-row over chunk keys）。
  - 注意 `p` 是未归一化（相对 running max）的概率；`alpha` 乘到已有累加器。
- B 片段（V 码，k=key×n=dim 的 col-major）：每 warp 8 个 n-tile（64 维 / 8），每 n-tile B 为
  32×8；每 lane 2 regs：从 `kv_i8[warp][key][dim]` 经 4×4 字节转置（`tr4x4`，Strata `:1289`；
  `__byte_perm` 4 条）得到。
- 累加：每 n-tile `imma16832(ch_hi, A_hi, B)`、`imma16832(ch_lo, A_lo, B)`，`acc[nt][0..3] =
  fma(acc[nt][0..3], alpha_row, join2(ch_hi, ch_lo) * inv)`，其中 `alpha_row` 对行 gid / gid+8 取
  `alpha[gid]`/`alpha[gid+8]`，`inv = max/127`（上面的 per-row up 的逆）。`acc` 是 FP32 32 个/线程。
- chunk 循环结束：`out = acc / l[r]`（`__frcp_rn` 或 1/l，按行）。

### 4.7 输出

- warp g 的 n-tile j、lane 的列 `2*tig`/`2*tig+1` 对应 dim `64*g + 8*j + 2*tig + {0,1}`；行 = gid 与
  gid+8（< G 才写）。对每一对 (d, d+1) 调用 `sparse_gqa_store(a, q, head*rpk+row, d, x, y)`
  （`epilogue.cuh:9-16`）完成 gate+BF16。rk4v4 不需要逆 Hadamard（V 原坐标系）。

### 4.8 边界与回退

- `work.size == 0`：仿 `sparse_gqa_kernel.cuh:23-31` 零写输出。
- 尾块：`n % 32 != 0` 时未满 cell 的 K/V 码清零、scale=0，softmax 以 `ordinal >= end` mask 为 -inf；
  PV 的 `p=0` 使多余 key 贡献为 0（host 测试覆盖 32+16 两段 chunk）。
- `plan.partial`/merge、`queries<256`、非 rk4v4、非 VectorCache、非 Streamed、sm<80、cudaFunc 属性失败：
  不进入 INT8 kernel。
- host fallback 地址与 `debug_fallback_reads` 计数必须与现有 `sparse_gqa_addresses` 一模一样（含
  `stream_host_slots` 的 pinned-window 映射）；用现有 `test_qsa_streamed_gqa` 的 host_fallback 用例
  （slot 交替 -1）验 INT8 路径。

### 4.9 数值风险与验证计划

- 数值设计已在 host 上验证（§6.3）：INT8 split2 Q/P 的误差约比现 FP16 R0 路径小一个数量级，但它**不是
  逐位相同**（split2 的舍入、组 scale 后置、PV 的 per-row max 归一化都会改变低位的累积顺序）。
  因此：
  - 现有 `test_qsa_streamed_gqa.cpp:227` 对参考臂是**逐位**比较，INT8 路径需要单独加一个 gate：
    与 FP64 `Fixture::reference()`（`sparse_gqa_fixture.h` 的 `reference()`）在 A16 类容差内，或与 FP16 R0
    臂在相对/绝对容差内（建议参考现有 `test_sparse_gqa.cpp` 的 oracle 容差；阈值先用 host 测试量级
    `attention max|d| ≈ 1.7e-4` 的 3–5× 余量，再加长上下文 PPL/24-id 门禁）。
  - `NINFER_QSA_RK4V4_I8=1` 的 GPU 测试用例必须覆盖：T=257/B=1 的 prompt 形状（`queries>=256`）、
    host_fallback=true、非 32 倍数的支持集长度、G=12 与 G=8（24/2 与 16/2）、以及 decode（queries<256）
    强制回退（输出与默认逐位一致）。
  - PPL 门禁：4096/stride2048 wikitext00（streamed QSA、rk4v4）在 `NINFER_QSA_RK4V4_I8=0/1` 下对比
    （现有 rk4v4 PPL 基线见 `qsa-1m-host-tier-architecture.md:181` 附近）；24-id 选择质量不变
    （INT8 只改 attention 计算，不改 indexer 选择；但输出变化可能改变后续 token 统计，按既有流程跑）。
- 性能风险：见 §2/§0——kernel 已接近带宽上限，INT8 未必更快；即便 compute 占比下降，4-warp/3 CTA 的
  占用率（12 warps/SM）只比 R0（10 warps）略高，且 int4→int8 解码 + QK 4-group 归约 + PV split2 的
  指令数需要 ncu 对比；`launch_bounds(128,3)` 若 spill 会抵消收益。先做 A/B（`NINFER_QSA_TIME=1` 的
  `ms=` + TTFT），把 `NINFER_QSA_RK4V4_I8` 保持 opt-in，直到 PPL+性能门禁通过。

### 4.10 下一轮实现拆解（建议顺序）

1. **仅 QK int8、PV 保持 fp16**（conditional review 建议的低风险第一步）：复用现有 fp16 PV 代码，只把
   QK 换成 4-warp group 版；但现有 kernel 是 1 warp，这实际需要新 CTA 形态——更现实的是直接按 §4.2–4.8
   写新 kernel，PV 先复用同一套 int4→int8 解码与 `pv_group` 契约，减少两条解码路径。
2. 新文件建议：`src/ops/softmax_attention/qsa/sparse_gqa_i8.cuh`（kernel 本体，~350–450 行）+
   `sparse_gqa_launch.cu` 里的一个分派函数（~60 行，含属性检查/回退）+ `rk4v4_i8.h` 的 device 片段
   复用（split2/join2/unpack/quantize 可被 kernel 直接调用；当前已按 `__host__ __device__` 写）。
3. 测试：`test_qsa_streamed_gqa.cpp` 加 `i8` 参数臂（或新 `test_qsa_rk4v4_i8_gpu.cpp`）+ 已有 host 测试。
4. 若 lead 的 profile 判定不值得：保留 `rk4v4_i8.h` + host 测试作为数值规格与 STK，`NINFER_QSA_RK4V4_I8`
   可继续作为 reserved（只打印提示），或后续按需移除。

## 5. `3a0641e4f` FP16-H16 QSA block selection：不适用

- Strata 改动（`v0.2.47:qsa_select.cu`）：`pooled_to_f16_cuda_kernel` `:11248`、`TCF_QT64=64` `:11265`、
  `block_scores_tc_v2_h16_cuda_kernel` `:11272`、`block_topk_wide_h16_cuda_kernel` `:11400`、
  `qsa_select_h16_cuda_enabled()` `:11703`（`STRATA_QSA_SELECT_H16`，`STRATA_EXACT` 禁用，默认关）、
  H16 分支 `:12170-12198`（要求 `scratch != nullptr`）；调用点 `prefill.cpp:7801` 起还要求
  `!tp_call && !old_sel && cuda_h16_sel && active >= 1024`。
- ninfer 映射与差距：
  - ninfer indexer 是**一步到位**的 FP32 分数 + 精确全序 top-k：`indexer_plan.h:65-72` 分数为 `DType::FP32`
    `{columns, rows}`；选择键是 `uint64_t`（保序打包 FP32 位模式 + 块 id，`indexer_select.cuh:12-60`，
    `ops/common/cuda/reduce.cuh:108-120` 的 `score_id_order_key`），没有 `pooled` FP32 键、`steps`、
    加权块 `R`、`old_sel` 概念；`prefill.cpp` 的 `active>=1024` 触发条件在 ninfer 几何上不可达：
    `indexer_window_queries()` 上限 `kIndexerWindowQueries=256`（`indexer_plan.h:19,31-40`），
    live 配方 `NINFER_QSA_INDEX_WINDOW=256`（`src/core/controller_recipe.h:598`），rows = window_tokens*batch ≤ 256。
  - 把分数存成 FP16 会截断并对并列边界改变选块，违反 ninfer 现有"FP32 全序 + 24-id/PPL 门禁"契约；
    要利用 16-bit 分数缓冲必须设计保留 FP32 全序 tie-break 的 ninfer 原生方案（≥400 行、动 score kernel/
    top-k/workspace/ref），**不是**移植 H16 kernel。
- 结论：**不适用（现 indexer 管线与窗口）**；本轮不改任何 indexer 代码，只记录评估。若未来 profile 证明
  indexer 在 262K/C8 占比可观，再评估 ninfer 原生 16-bit 分数缓冲 + 保序键方案（与 `43a8c2095` 独立）。
- 相关旧评估见 `docs/maintainer/strata-0-2-47-conditional-port-review.md` §2.1；本节补充了当前工作树精确
  行号（`controller_recipe.h:595,598`、`indexer_plan.h:19,69`、`indexer_select.cuh:12-60`）。

## 6. 本轮已实现内容（与未实现清单）

### 6.1 新增文件

- `src/ops/softmax_attention/qsa/rk4v4_i8.h`（~230 行）：CUDA-free 算术核心 + 预留 env 解析。
  - `rk4v4_i8_requested()` `:56`（`NINFER_QSA_RK4V4_I8`，默认 off，Strata `flag_on` 语义）。
  - `pack4` `:66`、`unpack_int4x8` `:78`、`unpack_group` `:91`（低 nibble=偶维，经 host 测试对照
    `rk4_codec.cuh` 的 `rk4_pack/rk4_unpack`）。
  - `split2` `:112`、`join2` `:120`（16-bit 精确拆分；`|x|≤127` 时 hi/lo ∈ int8，重构误差 ≤1/512）。
  - `quantize_q_group` `:128`（每 (行, 64 维组) absmax→split2，`inv=max/127`）、
    `qk_group_dot` `:149`（exact int32 模拟 IMMA 累加）、`qk_group_score` `:172`（`join2*inv*k_scale`）。
  - `pv_group` `:192`（每行 32-key chunk 的 `p*Vscale` 逐行 max→split2→int32 点积→`join2*inv`）。
  - 所有函数在 `__CUDACC__` 下为 `__host__ __device__ __forceinline__`，host 测试为 plain inline。
- `tests/ops/softmax_attention/qsa/test_qsa_rk4v4_i8.cpp`（~610 行，host-only，不启动 GPU）：
  `env_policy` `:185`、`split2_contract` `:204`、`nibble_convention` `:236`、`qk_accuracy` `:272`、
  `pv_accuracy` `:355`、`attention_rows` `:418`、`attention_accuracy` `:578`、`main` `:592`。
  已在 `tests/ops/softmax_attention/qsa/tests.cmake` 注册为 `ninfer_qsa_rk4v4_i8_math_test`。

### 6.2 修改

- `src/ops/softmax_attention/qsa/sparse_gqa_launch.cu`（+~150 行）：
  - include `rk4v4_i8.h`、`storage.h`（`:5-6`）；`SparseGqaLaunchVariant`（`:18-32`）与
    `launch_mma_slice/launch_mma/launch_mma_single_kv/launch` 的 `variant` 输出参数（默认传
    `nullptr`；paged 调用 `:503-505` 保持 `nullptr`）。
  - streamed launcher 的 `NINFER_QSA_TIME` 只读计时与 `[qsa-time] streamed=1 ...` 行（`:654-736`；
    仅 `queries>=256`，前 4096 条）。**默认 env 未设时此段不创建 event、不同步；launch 分支/参数不变。**
  - `NINFER_QSA_RK4V4_I8` 预留提示（`:673-690`）：仅设置且 rk4v4 streamed 时打印一次，保持 R0 路径。
- 未改 `controller_recipe.h`、`model_instance.cpp`、`graphs.cpp`、`build-win`、`release`、live、其他队友文件。
- 未新增 .cu/.cpp 到 `sources.cmake`（头文件仅被 `sparse_gqa_launch.cu` 与测试 include）。

### 6.3 Host 测试结果（独立 g++ 编译，不代表 lead 的 CMake 构建）

命令（不入库，仅验证）：

```
g++ -std=c++20 -O2 -Wall -Wextra -I H:\TeleAgentWorks\ninfer-4090-port\ninfer\src \
    tests\ops\softmax_attention\qsa\test_qsa_rk4v4_i8.cpp -o test_qsa_rk4v4_i8.exe
```

输出（2026-12-31）：

```
  QK(256d, 4x64 groups, 4000 trials): int8 max|d|=2.862e-02 (rel 1.085e-05, rms 4.235e-03) | fp16 max|d|=3.666e-01 (rel 1.208e-04, rms 5.057e-02) | int8 worse in 229 trials
  PV(32 keys x 64 dims, 2000 trials): int8 max|d|=2.448e-03 (3.69e-05 of peak) rms=3.790e-04 | fp16 max|d|=2.498e-02 rms=2.929e-03 | worst peak=6.630e+01
  attention(48 keys in 32+16 chunks, 256 dims, 300 trials): int8 max|d|=1.712e-04 rms=2.163e-05 | fp16 max|d|=1.757e-03 rms=1.832e-04
OK qsa_rk4v4_i8_math (env policy, split2, rk4v4 nibbles, QK/PV/attention gates)
```

判读：

- QK：INT8 模拟的条件相对误差 1.09e-5（最坏 4000 例），FP16 输入模拟为 1.21e-4；逐例比较中 INT8 在
  229/4000 例略差（都是两者都在浮点噪声量级的小绝对误差），但最坏绝对误差小 12.8×、RMS 小 12×。
- PV：INT8 最坏误差为行峰值的 3.69e-5，FP16 路径最坏绝对误差大 10.2×、RMS 大 7.7×。
- 端到端 48-key（32+16 两 chunk、在线 softmax）：INT8 设计最大误差 1.71e-4，FP16 R0 模拟 1.76e-3；
  RMS 2.16e-5 vs 1.83e-4。参考包含 rk4v4 存储量化本身的误差。
- 结论：INT8 split2 设计的数值不是风险点（优于现 FP16 路径）；风险在实现正确性（寻址/尾块/host fallback/
  布局）与性能（带宽受限）。测试不启动 GPU；`__CUDACC__` 分支用 g++ `-D__CUDACC__` 语法检查通过，
  但**没有 cl.exe 环境，未用 nvcc 编译验证**（本头文件本轮只被 host 测试与 launcher 的 host 代码 include）。

## 7. Lead 集成/验证清单

1. 构建：`sparse_gqa_launch.cu` 重新编译（nvcc）+ 新测试 `ninfer_qsa_rk4v4_i8_math_test`（CMake 自动由
   `tests.cmake` 注册）；无需改 `sources.cmake`。
2. 默认门禁：env 全不设时 `ninfer_qsa_streamed_gqa_test`、`ninfer_qsa_sparse_gqa_plan_test` 等既有测试
   应逐位不变；`NINFER_QSA_TIME` 未设时 streamed 路径无 event/sync；`NINFER_QSA_RK4V4_I8` 未设时零输出。
3. 可选只读 profile：按 §2.4 A/B 跑 262K 诊断；把 `[qsa-time]` 的变体与 `ms`、`[qsa-t]` 的 `gga`、
   `[qsa-fallback] slot_misses`、TTFT 贴回 task 记录。不要用开了 `NINFER_QSA_TIME` 的墙钟做吞吐对比。
4. 开关：**不要**把 `NINFER_QSA_RK4V4_I8=1` 写进 `controller_recipe.h` 或任何默认脚本——本轮它只有提示
   作用，无性能路径。
5. 若 profile 判定值得：按 §4 实现新 kernel（新文件 `sparse_gqa_i8.cuh` + launcher 分派 + GPU 测试臂），
   保持默认关；过 PPL/24-id/长上下文/占用率/带宽门禁后再讨论默认。
