# Strata 0.2.47 chunk-1：Q8_0 TC exact v2 / in-place SoA / DFlash2 Q8 head 评估（task-25）

状态：只读评估与实施方案（task-25）。本文只新增本文件；未修改任何 `src/`、`controller_recipe.h`、`build-win/`、`release/`、`live/` 或既有文档，未运行构建或 GPU，未提交 commit。

- ninfer 工作仓：`H:\repo-current`，评估时 `HEAD 10f47533c`（`a91bb9083` + Tree-16 plan host test 文档提交）；任务书写的 `a91bb9083` 已包含在此 HEAD 中。本文 ninfer 行号按该工作树取；并行任务对 `src/models/common/text_arch/execution/draft.cpp`、`src/ops/dflash2/pack_drafter.cu` 等有未提交修改，行号可能漂移，修改时请同时按函数名定位。
- Strata 参考：`H:\TeleAgentWorks\.temp\strata-official`，v0.2.47 tag `03bfd7fa6`（当前 checkout 在 baseline `715c2c3b1`）；下文 `engine/...` 未特别注明时均指 `03bfd7fa6` 的路径与行号。七个提交都在 `03bfd7fa6` 祖先链上；`engine/src/kernels/cuda/q8_tc_exact_v2.cuh` 在 `03bfd7fa6` 与 `d165d9811` 是同一 blob。
- 评估对象：`0053 ef4be8dd5`、`0072 c47540c1b`、`0076 1354e1e51`、`0079 28b67816d`、`0082 0852b5d21`、`0084 d12889f91`、`0085 0a36b83b1`。
- 重要前提：`q8_tc_exact_v2` **不是这七个提交新建的**。baseline `715c2c3b1` 已有 637 行的 v2 exact kernel、208 行 contract（`engine/include/strata/kernels/q8_tc_exact_v2_contract.hpp`）与 3258 行测试（`engine/tests/core/q8_tc_exact_v2_test.cpp`）。七个提交是在它上面接线、加 Ring3/Split-K、加 T=9..64 op kernel、加 in-place SoA，以及两个非 Q8 的 Wave-6 提交。若要移植任何一部分，**baseline 的 v2 本体和 Q8_1/Q8_0 支撑代码是必须先补的前置工作量**。

## 0. 结论（TL;DR）

1. **技术适用性：sm_89 基本全部可用，但收益数据面很窄。** Q8 kernel 的 CUDA 门限是 `__CUDA_ARCH__ >= 800` / `cudaFuncAttributes.binaryVersion >= 80`；sm_89 满足。`mma.sync.aligned.*.s32.s8.s8.s32`（m16n8k16 / m8n8k16 / m16n8k32）、`cp.async.cg`、`__funnelshift_r`、`__ldcs` 都是 sm_80+ 能力。真正只在 sm_120 的路由是 `ExactK` 全镜像特化内核（`q8_tc_exact_v2.cuh:2635-2656`，要求 `attr.binaryVersion == 120`）；PDL 在 sm_89 自动退化为普通 launch（`engine/include/strata/kernels/pdl.hpp` 的 `pdl_wait/pdl_trigger` 及 `launch_pdl`）；`STRATA_Q8_SOA_SM120` 名字带 SM120，但 arch 检查同样是 `binaryVersion >= 80`（`q8_tc_exact_v2.cuh:2452-2500`）。
2. **先纠正审计台账的一个事实错误：ninfer 的 dense `GGML_Q8_0` 目前对 T=1..128（实际是所有 T）都走 warp-per-row SIMT，不是 dp4a/cuBLAS。** `ggml_linear.cu:92` 把 `GGML_Q8_0` 映射为解码器索引 11，但 `launch_linear_mma()` 的 cuBLAS 分支（`1189-1202`）、融合分支（`1265-1278`）、code 分支（`1288`）、requant 分支（`1321-1334`）都只处理到 type 10，type 11 全部 `default` 拒绝，因此 `launch_linear()` 每次落到 `ggml_linear_kernel`（`1407-1439`，fallback 在 `1418-1424`）。只有 **GGML Q8_0 的 routed experts** 走 native q8_1 dp4a（`ggml_experts.cu:658`、`823-824`），dense 不走；Q8_G32 才走 BF16-dequant MMA。也就是说，dense `GGML_Q8_0` 确实存在“没有 tensor core、T>1 每列重读权重”的空隙，但当前 Qwen4 产物里 dense `GGML_Q8_0` 主要是 **MTP sidecar 的少量稠密矩阵**（当前 live 的 DFlash2 路径不使用它们）。
3. **“0-ULP”绝不能理解为对 ninfer 当前 dense 路径逐位一致。** Strata 的 0-ULP 是相对 `SmallTraits<Q80Block, 8> + native_mmvq_multi_kernel` 这条 **Q8_0 权重 × Q8_1 激活** 的 SIMT 路径（`native_mmvq.cu:1297-1318`）。ninfer dense `GGML_Q8_0` 目前是 **BF16 激活** × 反量化权重（`ggml_gemv.cuh:295-303`）。改走 Strata 路径要把激活量化成每 32 值一个 amax 的 Q8_1，这是真实的数值契约变化；`T=9..64` 的 op kernel 相对 Strata 自己的 Q8_1 参考也只是 `rel_err < 1e-6` 的 observable-op，不是 bit-exact。必须走 PPL / 24-id / 长上下文门禁，且默认开关必须保持 OFF。
4. **ninfer 已经具备 Q8_1 激活格式和量化器，可复用。** `ggml_native_q8.cuh:52-55` 的 `BlockQ81`（36B，`half2 ds + int8 qs[32]`）与 Strata `Q81Block` 相同；`store_q8_1()`（`ggml_native_q8.cuh:295-312`）和 `native_q8_quantize_x_kernel`（`ggml_experts.cu:663-676`）已把 BF16 激活量化成 Q8_1 给 GGML Q8_0 expert 用。注意两者量化细节不同：ninfer 用 `rintf(v * (1/d))` 且 `ds=(d, d*sum)`，Strata 用 `roundf(x / d)`（fast-math）+ 有限值 clamp 且 `ds=(d, sum)`；Q8_0 dot 只读 `ds` 的低 half（`d`）和 `qs`。移植时**必须统一选一个量化器和对应的参考实现**，不能一半用 Strata 一半用 ninfer 还宣称 0-ULP。若复用 ninfer 的 `store_q8_1`，则参考也应用 ninfer 的 Q8_1 块；kernel 对给定 Q8_1 块的 exact 性质仍成立。
5. **Q8_G32_FP16 路径不缺 TC，且它的 RowSplit 布局天然就是 SoA。** `q8_a16_mma.cuh:196-229` 把 Q8_G32 反量化成 BF16 后做 BF16 MMA（`286-293`），各 shape 的 selector 已覆盖 T=1..64/128（例如 `shapes/n14336_k5120.cu:29-39` 的 4/8/16/24/32/40/48/56/64/128 阶梯；`tests/ops/linear/test_q8_a16.cpp:66-70` 覆盖 1..1024）。Q8_G32 RowSplit 的 codes 平面是 `[N][padded_K]` int8、scales 平面是 `[N][padded_K/32]` fp16（`weight_view.cpp:202-216`）；所有在册 Q8_G32 几何都满足 `K >= 512`、`K % 256 == 0`、`N >= 512`（`q8_shapes.h:8-32`），即其数据布局与 Strata SoA 的 `qs/d` 两个平面兼容。问题是 Strata 路径要求 Q8_1 激活，而且 ninfer 的 Q8_G32 已有调好的 BF16 TC；把它换成 int8 TC 是“数值契约变更 + 不确定收益”，不应作为第一步。
6. **DFlash2 Q8 head 在 ninfer 没有对应物，基本 N/A。** Strata `0072` 优化的是 drafter 自带的 `head_w_`（`GGML_Q8_0`，`dflash2.cpp:902-905, 1374-1375, 3521-3522, 4198-4199`，覆盖 `n_dvocab` 248320 或短词表 106299，`ndraft >= 5`）。ninfer 的 DFlash2 pack 路径没有 head 矩阵：pack 只加载 `fc`、各层 attention/MLP、selector hidden projection（`pack_drafter.cu:702-723`），head 明确走目标模型的 `linear_topk`（`pack_drafter.h:13-15`、`draft.cpp:1279-1349`）。`linear_topk` 的 Q8 full profile 只接 `Q8_G32_FP16`（`linear_topk.cpp:57-58`），并且已经用 BF16 MMA / grouped K-split 加速（`q8.cu:21-302`、`q8_m64.cu`）；pack 自己的 Q8 矩阵也已走 int8 TC（`dflash2_kernels.cu:2192-2250` 的 `prefer_tc`/`gemm_tc_kernel` 与 `2206-2219` 的 `gemm_batch_tc_kernel`）。所以 Strata 的 DF2 head 收益在 ninfer 的活跃 DFlash2 路径上不存在；不要把 `0072` 的 DF2 部分当作可直接移植项。
7. **建议：低—中优先级，先做 0.5–1 人日 T 分布/微基准 go-no-go，不建议现在全量移植。** 若要做，最小 opt-in 是 **只针对 dense `GGML_Q8_0`**：Phase 1 移植 baseline exact v2（T=5..16，raw 34B 权重，无需改权重布局，复用 ninfer Q8_1 块/量化器，BF16 epilogue，workspace 放 Q8_1 激活），Phase 2 再加 `0079` 的 op m16n8k32（T=17..64，rel_err<1e-6 级）。**不要**先做 `0082` 的 in-place SoA（会改动全局 Q8_0 布局并牵连 raw-block 消费者；若未来要做，优先适配已经 SoA 的 Q8_G32，而不是原地改 `GGML_Q8_0`）；**不要**做 `0072` 的 DF2 head；`0084` 的 Q8 部分只有 SoA 接线、`0085` 的 Q8 部分只有文档注释，二者 Q8 工作量均为 0（其余部分归 task-8/task-21）。完整 dense `GGML_Q8_0` exact+wide 移植约 **6–9 人日**，加 Ring3/Split-K 与 SoA 约 **10–15 人日**，另加 2–3 人日门禁/调优。

## 1. 七个提交结论总表

| 序号 | 提交 | 主题 | Q8 相关部分 | sm_89 | 对 ninfer 的结论 | 建议优先级 | 边际工作量（不含 baseline） |
|---|---|---|---|---|---|---|---|
| 0053 | `ef4be8dd5` | WindowWidthContract / CompiledEngine / unshadow q8_tc_exact_v2 | 仅 `native_mmvq.cu` 把 `q8_tc_exact_v2_launch` 提前到 `kqp_exact` 之前（`native_mmvq.cu:6512-6518`）；另加 campaign knobs | 适用 | ninfer 无 `kqp_exact` 遮蔽；只需把新 Q8 路径放在 `ggml::launch_linear` fallback 之前。其余 WindowWidthContract / vhead / NVFP4 tc sm120 不适用 | 若移植则 P0（前置接线） | 0.1–0.25 人日 |
| 0072 | `c47540c1b` | QSA gate+Q8 fusion（sm120a）、NVFP4 fast unpack、DFlash2 Q8 TC head、DF2 graph/fork hooks | q8 header `mode_override` + `prepare_impl`（`q8_tc_exact_v2.cuh:2937-2951, 3105-3124`）；`native_mmvq.cu:6053-6069` 的 prepare/head；`dflash2.cpp:902-905, 1374-1375, 3521-3522, 4198-4199` 调 head | 通用 Q8 部分适用；QSA/NVFP4 为 sm_120a 专用，不适用 | DF2 Q8_0 head 在 ninfer 无对应（pack head 走目标 `linear_topk` Q8_G32）；只复用 prepare/mode-override 模式。DF2 wide graph/fork 归 task-19/DF2 线 | Q8 通用部分 P1；DF2 head **N/A（不建议）** | 通用 0.25–0.5 人日；若硬做 DF2 head 适配 3–5 人日 |
| 0076 | `1354e1e51` | Q8 TC v2 Ring3 + 4-slice Split-K；NVFP4 fused GU-Down | `q8_tc_exact_v2.cuh:35-45, 385-702, 704-974, 975-1011, 2990-3067, 3105-3124`；测试 `test_ring3_and_splitk_0ulp` | 适用（sm_80+，PDL 退化）；Split-K 需 8/16 MiB 常驻 scratch | 可选性能阶段；精确 v2 先做，Ring3/Split-K 只在 T=5..16、total_out≤1024/2048 且 profile 显示收益时再加 | P2（条件性） | 1.5–2.5 人日 |
| 0079 | `28b67816d` | Q8 op m16n8k32（T=9..64）；NVFP4 wide TC MoE | `q8_tc_exact_v2.cuh:56-72, 1450-1694, 2521-2582, 2838-2928`；`native_mmvq.cu:6091, 6207, 6280, 6381, 6413, 6489` 六处 tap；测试 `test_op_m16n8k32_observable_parity` | 适用（sm_80+）；T=1..64，仅 observable-op | 需要 T=17..64 的 `GGML_Q8_0` dense 时再移植；只 hook `linear`/`linear_add`/`swiglu_pair` 时需评估覆盖面；exact/op 仅到 T=64（SoA 的测试也只到 64） | P2（条件性） | 1.5–2.5 人日 |
| 0082 | `0852b5d21` | in-place Q8_0 SoA 多矩阵 MMVQ（T=1..64）；布局与消费者改造 | `q8_tc_exact_v2.cuh:74-97, 164-247, 1695-2450, 2452-2519, 2668-2829`；`native_dense.cpp:355-380, 947-969, 1227-1271`；`native_mmvq.cu:4016-4023, 6000-6049`；`gemm.cu` 的 `q8_inplace` 守卫；测试 `test_q8_soa_sm120` | 适用（arch 检查 ≥80）；名字 SM120 但非 sm120 限制；PDL 退化；+0.0 MiB 权重，但改权重布局 | 不要先做 in-place 改 `GGML_Q8_0`。ninfer Q8_G32 RowSplit 已是 SoA，可另开实验直接用 SoA kernel；T=1..4 exact 只有此路径覆盖（dp4a） | P3（条件性/最后） | 3–5 人日（含布局/消费者审计）；仅适配 Q8_G32 约 2–3 人日 |
| 0084 | `d12889f91` | DraftPolicy lookup EMA per-request reset；Wave 6 hooks | `verify.cpp:3105, 3577` 的 SoA multi 接 GDN/QSA；`4723` 的 in-place shared-expert 守卫；`5783` 的 bf16 wide cap；DraftPolicy `reset_lookup_ema` | Q8 hook 适用但依赖 SoA；其余非 Q8 | DraftPolicy 属 MTP/spec（task-8）；bf16 wide cap 属 HC/GDN（task-21）；Q8 接线只有在做 SoA 且把多矩阵融合接进 ninfer GDN/QSA 时才有意义，当前目标权重是 Q8_G32 不是 raw Q8_0 | Q8 **N/A（0）**；非 Q8 归对应任务 | Q8 0 人日；若强接 SoA 多矩阵 0.5–1 人日 |
| 0085 | `0a36b83b1` | non-Q4 static_assert 与 wide arg 检查 | 仅 `native_mmvq.hpp:190-195` 的 SoA 模式注释更新；Q8 kernel 无改动；`fused_gr.cu` 的 static_assert/wide arg 检查属 task-21 | Q8 无代码；fused_gr 由 task-21 评估 | Q8 **N/A（0）**；与 task-21 协调，不重复移植 | Q8 N/A | Q8 0 人日 |

## 2. ninfer 当前实现核实（file:line 证据）

### 2.1 dense GGML_Q8_0：所有 T 都落在 SIMT warp-per-row

- `src/ops/linear/linear.cpp:118-133`：`QType::GGML_Q8_0` 与其它 GGML 类型一起进入 `detail::ggml::launch_linear(x,w,out,stream)`。
- `src/ops/linear/linear.cpp:178-192`：`linear_workspace_capacity_bytes()` 对所有 GGML 类型返回 0（包括 `GGML_Q8_0`），所以这条路径目前没有可用的 Q8_1 激活 scratch 合约。
- `src/ops/linear/ggml/ggml_linear.cu:79-95`：`GGML_Q8_0 -> type 11`。`ggml_gemv.cuh:295-303` 是 TYPE=11 的 BF16 激活 × Q8_0 反量化点积：`fmaf(float(int8_code), bf16_x, acc_code)` 后 `d * acc_code`。
- `ggml_linear.cu:1126-1140`：`launch_linear_mma()` 只在 `columns >= max(64, NINFER_LINEAR_MMA_MIN_COLS=128)` 且 `n>=16,k>=64` 时进入；Type 11 随后被以下分支全部漏掉：
  - cuBLAS 分支 `1189-1202`：`switch(type)` 只到 10，`default: return false`；
  - `NINFER_LINEAR_FUSE` 分支 `1265-1278`：只到 10；
  - `NINFER_LINEAR_CODE` 分支 `1288`：只允许 type 3/4/5/10；
  - requant 分支 `1321-1334`：只到 10，`default: return false`。
- 因此 `launch_linear()`（`1407-1439`）总是走 `ggml_linear_kernel`（`1418-1424`），`launch_linear_add()`（`1441-1453`）同样。`ggml_gemv.cuh:322-340` 的 `gemv_row` 是一个 warp 处理一行、32 lane 各管一个 32 值组，再 warp reduce；`ggml_linear_kernel`（`ggml_linear.cu:55-75`）对每个 column 调一次 `row_of`，即 T 个 token 各重读一遍权重。`ggml_linear.cu:174-183` 的注释也说明 batched 形式才做每 32 值组只解码一次、64 列复用。
- 结论：dense `GGML_Q8_0` 的 T=1..64（乃至 >128）没有 tensor core，也没有 batched/cuBLAS；这一点与台账 `strata-commit-ledger/chunk-1.md:160` 及 `README.md:52-55` 的“走 dp4a/cuBLAS”假设相反。`tests/ops/test_ggml_linear.cu:48-62` 的 `kDecoders` 里也没有 Q8_0，现有 CUDA 单测未覆盖该编码（`test_q8_0_transcode.cpp` 只测字节搬运）。

### 2.2 ninfer 已有 Q8_1 激活与 GGML Q8_0 expert 路径

- `src/ops/moe/ggml/ggml_native_q8.cuh:52-55`：`BlockQ81 { half2 ds; int8 qs[32]; }`，`static_assert(sizeof==36)`（`:60`）；`:221-229` 的 `vec_dot_q8_0_q8_1()` 用 `dp4a` 累出 int32 `sumi`，返回 `d_weight * d_x * float(sumi)`——与 Strata `SmallTraits<Q80Block, 8>::apply` 的每 32 值块语义同类。
- `ggml_native_q8.cuh:295-312` 的 `store_q8_1()`：`d = amax/127`，`id = 1/d`，`q = rintf(v*id)`，`ds = (half(d), half(d*sum))`；`src/ops/moe/ggml/ggml_experts.cu:663-676` 的 `native_q8_quantize_x_kernel` 把 BF16 激活按 token×group 量化成 `BlockQ81`。`ggml_experts.cu:658` 把 type 11 映射到 `native_q8g::row_dot<8>`，`:823-824` 说明 Q8_0 expert bank 默认就走 native q8_1。
- 与 Strata 的差异：Strata `engine/include/strata/kernels/q8_1_finite.hpp` 的 `q8_1_quant()` 用 `roundf(x / d)`（编译单元 fast-math `div.full.f32`），并把 d/sum clamp 到 half max；其 `Q81Block.ds` 的高 half 是原始 sum。ninfer 用 `rintf(v * (1/d))` 且高 half 是 `d*sum`，没有 finite clamp。对 Q8_0 dot，高 half 不参与，但 `qs` 在舍入边界可能不同，且 NaN/Inf 输入行为不同。文档 `docs/maintainer/task72-mtp-resident-draft-experts.md:388-399` 已记录：Q8_1 激活量化是 GGML Q8_0 路径算术的一部分，和“权重反量化 + BF16/FP32 激活”的路径不是逐位等价。

### 2.3 Q8_G32_FP16：已有 BF16 TC，布局已是 SoA

- `src/ops/linear/linear.cpp:106-108` 将 `QType::Q8_G32_FP16` 交给 `detail::q8_dispatch()`；`q8_dispatch.cpp:41-58` 按 `(N,K)` 查在册 shape 再按 T 选 schedule，未注册 shape 直接抛异常。
- `q8_operands.h:13-30`：`Q8LinearOperands { x, codes, scales, rows, k, tokens, padded_k }`，codes 与 scales 是两个独立指针；`q8_a16_mma.cuh:196-229` 的 `dequant_w()` 把 `(float)int8_code * half_scale` 转成 BF16 写共享内存，`286-293` 用 BF16 `mma_bf16` 累加 FP32，`305-329` 走输出 epilogue。这是“BF16 激活 × 反量化到 BF16 的权重”的数值路径，不是 Strata 的 Q8_1×Q8_0 int8 路径。
- `src/core/weight_view.cpp:202-216`：RowSplit 的 `Q8_G32_FP16` 设 `group_size=32`、`padded_columns=align(k,128)`、`code_bytes_per_row=padded_columns`、`scale_bytes_per_row=(padded_columns/32)*2`，codes 平面在前、scales 平面在 256B 对齐偏移处。`src/core/q8_0_transcode.cpp:28-53` 把 GGML Q8_0 的 34B 块转成 codes/scales 两个平面（每字、每 scale 字节保持不变）；`q8_0_transcode.h:10-12` 明确两者只是布局不同。
- `q8_shapes.h:8-32` 列出的 25 个 Q8_G32 几何全部 `N>=512`、`K>=512` 且 `K%256==0`（例如 `Q8N512K2048`、`Q8N2048K512`、`Q8N14336K5120`、`Q8N248320K5120`），正好满足 Strata SoA 的 `n_in>=512 && n_in%256==0 && n_out>=512` 形状门槛（`q8_tc_exact_v2.cuh:95-97`）。所以如果未来做 SoA 实验，**Q8_G32 不需要任何权重 repack**，可直接把 `Weight.qdata`/`Weight.scales` 当作 `qs`/`d` 传给 SoA kernel；但这会改变激活为 Q8_1，且要重新和 BF16 TC 做性能/精度 A/B。

### 2.4 linear_topk Q8 head 与 DFlash2 权重加载

- `src/ops/linear_topk/linear_topk.cpp:46-68`：`resolve_profile` 只承认 `QType::Q8_G32_FP16` + `head_rows==kLinearTopKFullRows` + `input_rows==kLinearTopKHidden`（`include/ninfer/ops/linear_topk.h` 定义 248320×5120）为 `Q8Full`；没有 `GGML_Q8_0` head profile。
- `linear_topk.cpp:99-115` 按列数选 plan：Q8Full `columns<=24` 走 `linear_topk_q8_launch` 的 grouped K-split kernel（`q8.cu:21-302`，一个 16-row producer，按 `Capacity` 8/16/24 实例化，K 维 `Q8_G32` codes/scales 做 BF16 MMA 后直接 top-k），`columns>24` 走 `q8_m64.cu` 的 64-row BF16 MMA + CUB warp sort。它不物化 FP32 logits 全表。
- `src/models/common/text_arch/load.cpp:224-260`：非 pack DFlash2 的 `weights.draft->output_head` 来自 `text.proposal` 或目标 `text.output_head`（`:247-248`）；`load/dflash2.cpp:5-29` 只绑定各层 conv/attention/MLP 与 selector hidden projection，没有 DFlash2 独立 head 权重。
- pack-native 路径：`load.cpp:202-215` 检测到 pack 即置 `pack_native` 并跳过 `bind_draft`；`pack_drafter.cu:4-5` 说明移植的是 Strata 0.1.79 的简化路径，“no target-head MMVQ (the head runs through our own linear_topk)”；`pack_drafter.cu:702-723` 的上传列表只有 `fc.weight`、每层 attention/MLP、`candidate_selector.hidden_projection.weight` 与 selector codebooks，没有 `head_w_`。`draft.cpp:1279-1349`（当前工作树）把 `normed_to_head_input` 得到的 BF16 隐藏状态送 `ops::linear_topk(head_input, state.execution.parameters.text.output_head.weight, vocab_rows, ...)`；`NINFER_DFLASH2_PACK_HEAD=linear` 分支（`1318-1394`，含 tier0 vocab 前缀与 Q5 full head 的 `ops::linear` + vendored `df2_topk`）同样只使用目标模型头部权重，没有独立 Q8_0 head。
- pack 自身矩阵：`dflash2_kernels.cu:878-945` 的 `gemm8_kernel` 已用 `STRATA_DP4A` 做 int8×int8；`2192-2250` 的 `df2_gemm` 在 `ncols>8` 直接用 `gemm_batch_tc_kernel`（`2206-2219`），在 `ncols<=8` 且 `prefer_tc` 或 `STRATA_DF2_GEMM_TC` 时走 `gemm_tc_kernel`（`2238-2247`），`df2_q8_tile()`（`2366-2370`）把 GGUF Q8_0 块重排成 8-row/512-value tile。它的权重布局是私有 tiled 布局（`strata/kernels/dflash2.hpp:58-61, 75-78, 87-90`），和 Strata Q8 TC 的 34B raw block / SoA 布局都不兼容，也没有共享必要。
- 结论：Strata `STRATA_DF2_HEAD_TC_V2` 的“把 Q8_0 draft head 从 native_mmvq 改成 exact v2 int8 TC”在 ninfer 没有对应瓶颈；ninfer pack 的头是目标 Q8_G32/Q5 full head + `linear_topk`，已经是 tensor core。若强行把 Strata head 搬过来，需要新增独立 head 权重、绑定、logits 缓冲和 top-k 接线，收益/风险不对称。

## 3. Strata Q8 TC v2 的数值与模式矩阵

### 3.1 算术基线

- 权重 `Q80Block`（`engine/src/kernels/cuda/native_mmvq.cu:155-158`）是 34B：`half d; int8 qs[32]`，与 ninfer `GGML_Q8_0` 的 GGUF 块一致（`src/core/ggml_types.h:36`）。激活 `Q81Block`（`native_mmvq.cu:115-118`）是 36B：`half2 ds; int8 qs[32]`。
- 参考点积 `SmallTraits<Q80Block, 8>::apply`（`native_mmvq.cu:1297-1318`）每 32 值块做两段 `dp4a` 得到 int32 `sumi`，再 `d_w * d_x * float(sumi)`；`native_mmvq_multi_kernel` 在固定 warp 布局下按固定块顺序做 FP32 累加和 XOR 归约。Strata 的三个 exact kernel 家族都声称保持这一算术顺序：
  - v2 exact：`q8_tc_exact_v2.cuh:1013-1449`，把每个 32 值块拆成 4 个 8 值 int32 子点积，用 `mma.sync.m16n8k16`/`m8n8k16` 计算，再按参考的 `sc = d_w*d_x` 和顺序做 `tmp_w += sc * f`，最后 XOR-butterfly 归约；注释称对 `SmallTraits<Q80Block,8> + native_mmvq_multi_kernel` 逐位相同（`q8_tc_exact_v2.cuh:1-28`；contract `q8_tc_exact_v2_contract.hpp:1-40`）。
  - Ring3/Split-K（`0076`）：`q8_tc_exact_v2_ring3_kernel`（`385-702`）和 `splitk_s1/s2`（`704-974`）同样声明 0-ULP；Split-K 第二阶段按 `(((w0+w1)+w2)+w3)` 再 warp_sum 还原顺序（`933-974`）。
  - SoA exact（`0082`）：`q8_0_soa_dp4a_multi_kernel`（`1695-1898`）用 `__ldcs` 128-bit 读 SoA 权重、`dp4a` + warp shuffle 保持顺序；`q8_0_soa_tc_exact_m16n8k16_multi_kernel`（`1899-2215`）用两/四次 m16n8k16 保持 0-ULP。
- 近似家族：`q8_0_tc_op_m16n8k32_kernel`（`1450-1694`）与 `q8_0_soa_tc_m16n8k32_multi_kernel`（`2216-2450`）每个 32 值块只做一条 `mma.sync.m16n8k32`，改变了累加/缩放顺序，只承诺对同一 Q8_1 SIMT 参考 `rel_err < 1e-6`（测试 `engine/tests/core/q8_tc_exact_v2_test.cpp` 的 `test_op_m16n8k32_observable_parity` / `test_q8_soa_sm120`）。它们不是 exact，不是 bit-identical，也不是对 ninfer BF16 激活路径的近似保证。

### 3.2 T=1..64 模式表（对 Strata 自己的 Q8_0×Q8_1 SIMT 参考）

| 路径 | 开关/模式 | 权重布局 | T=1..4 | T=5..8 | T=9..16 | T=17..64 | T>64 |
|---|---|---|---|---|---|---|---|
| baseline v2 exact（含 Ring3） | `STRATA_Q8_TC_EXACT_V2=1/2` 或 `STRATA_Q8_TC_V2_RING3=1/2/3` | 标准 34B raw Q8_0 | 回退 native SIMT | **0-ULP**（TW=1） | **0-ULP**（TW=2; 9..16） | 回退 native SIMT | 回退 |
| v2 exact mode 3 | `STRATA_Q8_TC_EXACT_V2=3` | 34B raw | 回退 | 回退 | **0-ULP** | 回退 | 回退 |
| op m16n8k32 mode 1 | `STRATA_Q8_TC_OP_M16N8K32=1` | 34B raw | 回退（exact/native） | 若同时启用 exact v2 则走 exact，否则 native | `rel_err<1e-6` | `rel_err<1e-6` | 回退 |
| op m16n8k32 mode 2 | `STRATA_Q8_TC_OP_M16N8K32=2` | 34B raw | `rel_err<1e-6` | `rel_err<1e-6` | `rel_err<1e-6` | `rel_err<1e-6` | 回退 |
| SoA mode 1 | `STRATA_Q8_SOA_SM120=1` | 原地 SoA（qs+d） | **0-ULP**（dp4a, 4 列一组） | **0-ULP**（SoA m16n8k16） | `rel_err<1e-6` | `rel_err<1e-6` | 未验证（测试覆盖到 64） |
| SoA mode 2 | `STRATA_Q8_SOA_SM120=2` | 原地 SoA | **0-ULP**（dp4a） | `rel_err<1e-6` | `rel_err<1e-6` | `rel_err<1e-6` | 未验证（测试覆盖到 64） |
| SoA mode 3 | `STRATA_Q8_SOA_SM120=3` | 原地 SoA | **0-ULP**（dp4a） | **0-ULP**（dp4a, 4 列一组） | `rel_err<1e-6` | `rel_err<1e-6` | 未验证（测试覆盖到 64） |

补充限定：

- exact v2 的 contract 门限是 `ncols=5..16`（mode 1/2）、`mode 3` 为 `9..16`（`q8_tc_exact_v2_contract.hpp:69-73, 121-131, 155-177`）；`n_in>=256 && n_in%256==0`、`total_out>=256`、权重 16B 对齐、y 4B 对齐；最多 3 个共享 x 的矩阵。baseline v2 不存在 T=1..4 的 exact TC；T=1..4 只有 `0082` 的 SoA dp4a exact。
- op 路径门限：`ncols<=64`，`mode 1` 最小 9 列、`mode 2` 最小 1 列；`n_in>=256 && n_in%256==0`，最多 3 矩阵（`q8_tc_exact_v2.cuh:2564-2582`）。其 host 按 32 列分块循环（`2884-2916`），所以 `ncols>32` 也是 32 列一段多次 launch。
- SoA 形状门限：`n_in>=512 && n_in%256==0 && n_out>=512`（`95-97`），且 launch 要求权重已在 `q8_packed_registry()` 注册并有合法 `qs/d` 平面（`2668-2704`）；没有 SoA 权重的普通 34B raw 块会在 `2684-2685` 直接拒绝。
- exact v2 的 `ExactK` 全镜像特化 `<16,2,2048/4096/8192>` 仅当 `q8_full_image<K>()` 返回 true 才用，而该函数要求 `attr.binaryVersion == 120`（`2635-2656`）；sm_89 永远用通用 `<16,2>`。Ring3=1/3 的 Split-K 会分配常驻 scratch：`max(need_bytes, max_rows*max_cols*128*4)`，`max_rows=1024`（r3=1）或 `2048`（r3=3）、`max_cols<=16`，即约 **8 MiB / 16 MiB**（`975-1011`）。`prepare_impl`（`3105-3124`）在捕获外预热 scratch 和 carveout。

### 3.3 对 sm_89 的精确性含义

- 若 ninfer 采用 `store_q8_1()` 生成 Q8_1 块，则 exact v2 的“0-ULP”应表述为：**对使用同一批 Q8_1 块的 Strata 参考点积顺序逐位一致**，而不是对 ninfer 现有 `GGML_Q8_0 × BF16` 点积一致。两者在激活量化上不同，对实际模型输出是近似关系。
- 复现 Strata 的 0-ULP 单测需要把 Strata 的 `q8_1_quant()`/`q8_1_finite()`（fast-math 除法语义）也一起移植，或者把 ninfer 的 `store_q8_1()` 定为自己的参考并重写测试期望；二者只能选一种。建议选 ninfer 自己的 Q8_1 合约，保持与现有 Q8_0 expert 路径一致。
- 输出类型：Strata dense/head kernel 输出 `float* y`；ninfer `ops::linear` 的 out 是 BF16 `[N,T]`。直接复用 kernel 时需要模板化 epilogue 直接写 BF16，或先写 FP32 scratch 再 cast（多一次 N*T*4 bytes workspace 和一次 kernel）；后者会增加收益的不确定性。

## 4. 逐提交映射与证据

### 4.1 0053 `ef4be8dd5` — unshadow q8_tc_exact_v2 / WindowWidthContract

Strata 变更（19 files, +119/-871）：

- Q8 唯一改动：`engine/src/kernels/cuda/native_mmvq.cu` 在 `native_mmvq()` 的 `kqp_exact`/`dense_i8_tc_mmvq_exact_cuda` 之前加入
  `if (ggml_type == 8 && ncols <= MAX_NCOLS && q8_tc_exact_v2_launch(...)) return;`（最终位置 `native_mmvq.cu:6512-6518`；注释说明避免 T=8..16 被 `dense_i8_tc_mmvq_exact_cuda` 遮蔽）。`q8_tc_exact_v2.cuh` 在该提交 blob 未变（仍为 baseline 637 行）。
- 其余：`WindowWidthContract` 接入 `vhead_bitplane`/provider/startup、删除 `decode_window_planner`/`graph_budget`、`CompiledEngine` 绑定进 Verifier、`nvfp4_tc_sm120` 路由（sm_120a）、campaign knobs（`generate.cpp` 读取 `STRATA_Q8_TC_EXACT_V2` 等并打印，不改变 op 内部 getenv）。这些是 Strata 的图预算/Graph bank 与 Blackwell NVFP4 路径，ninfer 没有对应结构；`vhead_bitplane` 在 ninfer 也无对应（台账 task101 NO-GO）。

ninfer 映射：

- 没有 `kqp_exact` 遮蔽层；要移植时在 `src/ops/linear/ggml/ggml_linear.cu:1407-1424` 的 `launch_linear()` fallback 之前插入新 Q8 路径，并保证 `launch_linear_add()`（`1441-1453`）同样按需处理。
- 不需要 Strata 的 campaign knob 基础设施；ninfer 的 per-op `getenv` 即可，默认关。
- 工作量：0.1–0.25 人日（作为 Phase 1 一部分）。结论：**若做 Q8 移植，这是前置接线；本身不产生独立收益。**

### 4.2 0072 `c47540c1b` — DFlash2 Q8 TC head（+ 非 Q8 的 sm120 项）

Q8 相关：

- `q8_tc_exact_v2.cuh:2937-2951` 给 `q8_tc_exact_v2_launch_impl()` 增加 `int mode_override=0`；`3105-3124` 增加 `q8_tc_exact_v2_prepare_impl(stream)`（调用 arch 检查，在捕获外预热 carveout/scratch）。
- `native_mmvq.cu:6053-6069`：`native_q8_0_tc_exact_v2_prepare()` 与 `native_q8_0_tc_exact_v2_head()`（固定 `mode_override=1` 调 exact v2，声明 `void*` 参数、返回 bool）。
- `dflash2.cpp:51-52` 前向声明；`:63-68` `df2_head_tc_v2_on()` 只接受 `STRATA_DF2_HEAD_TC_V2` 严格等于 `"1"`；`:902-905`、`:1818-1819` 初始化时调用 prepare（预热 carveout）；`:1374-1375`（draft）、`:3521-3522`（wide promote）、`:4198-4199`（batch slots）在 `head_type_ == GGML_Q8_0 && ndraft/n_out_rows/M_head >= 5` 时调用 head；head 的 `n_dvocab` 可以是 106299（奇数行，kernel 用 `gr < n_out` 守卫）或 248320（full）。
- head 复用的是既有 `q8_0_tc_exact_v2_kernel<16, 1>`（T=5..16 exact），并没有新增 kernel；对奇数行 `106299` 的安全读靠各 loader 的 `gr < n_out` 守卫（例如 `q8_op_stage_w`，`q8_tc_exact_v2.cuh:213-247`）与 head 调用条件里的 `n_dvocab` 处理。

非 Q8：`STRATA_QSA_GATE_Q8_FUSE=1`（sm120a QSA sigmoid gate + Q8_1 融合）、`STRATA_IQ_NVFP4_FAST_UNPACK=1`（Blackwell NVFP4 2-PRMT/LOP3）、`STRATA_DF2_WIDE_COMMIT_GRAPH`/`STRATA_DF2_FORK_2ND`（DFlash2 graph/fork hooks，归 DF2/Tree-16 线）。

ninfer 映射与结论：

- Q8 的 `mode_override` / `prepare` 模式可复用于 Phase 1（0.25–0.5 人日），尤其 prepare 在捕获外设置 carveout/scratch 对 ninfer 的 graph capture 也重要。
- DF2 head 本身 **N/A**：见 §2.4。ninfer 的 `linear_topk` Q8 head 用 `Q8_G32` BF16 MMA（`linear_topk.cpp:57-58, 260-262`；`q8.cu:21-302`），比 Strata 的 Q8_0 SIMT→TC 改造起点更靠前；DFlash2 pack 的 `df2_gemm` 已有 int8 TC。把 Strata head 硬接到 ninfer 的 Q8_G32 head 上等于 `linear_topk` 的另一个 int8 实验，需重做 top-k 融合/接受率门禁，估 3–5 人日，不建议本任务做。
- 非 Q8 的 QSA/NVFP4 项只适用于 sm_120a（ninfer `CMakeLists.txt:29-40` 的 rtx5090 目标才定义 `NINFER_ENABLE_NVFP4`；`cmake/NinferPlatform.cmake:20-24` 只有 89/120a 两目标），本任务 sm_89 不适用；DF2 graph/fork 不重复评估。

### 4.3 0076 `1354e1e51` — Ring3 / Split-K 精确 v2

Q8 相关（文件：`q8_tc_exact_v2.cuh`、`engine/tests/core/q8_tc_exact_v2_test.cpp`；另一文件 `iq_kernels.cu` 是 NVFP4 fused GU-Down，N/A）：

- `q8_tc_exact_v2.cuh:35-45`：`STRATA_Q8_TC_V2_RING3` 严格解析 1/2/3；`:47-54` 如果只设 RING3 而未设 `STRATA_Q8_TC_EXACT_V2`，exact mode 自动取 1。
- `385-702`：3-stage cp.async.cg 单 barrier ring、零除法 staging、转置 `half2` `s_dx`、`q8_0_tc_exact_v2_ring3_kernel<BM,TW>`；`704-932`：4-slice Split-K Stage 1（`grid.y=4`，`w=0..3`，只在 `chunks>=8`）；`933-974`：Stage 2 折叠（`((w0+w1)+w2)+w3` 每 lane，再 exact warp_sum）；`975-1011`：per-device CUDA-Graph-safe scratch 分配（捕获中拒绝、按 max cap 一次分配）；`2990-3067`：dispatch（r3==1||3 且 `total_out<=1024` 且 chunks>=8 用 Split-K；r3==3 且 `total_out<=2048` 且 chunks>=16 也用；否则 ring3 普通）；`3105-3124`：prepare 在启动时预热。
- 测试 `test_ring3_and_splitk_0ulp()` 验证 memcmp 0；提交信息称 STACK:0 LOCAL:0、0-ULP；该提交**没有改 native_mmvq.cu**（与台账表里写的文件清单不同，以 `git show --stat` 为准）。

sm_89：适用（arch 检查 ≥80；PDL 在 89 上退化为普通 launch，所以没有跨 kernel overlap 收益）；Split-K 需要 8/16 MiB 常驻 VRAM，在 24GB WDDM budget 下不能忽略；spill/occupancy 收益没有 Strata 单独数字。

ninfer 映射：

- `ggml_linear.cu:1407-1453` 目前无 batch/多矩阵 prefill；若启用 Split-K，需要在 ninfer 的 `WorkspaceArena` 或启动时持久 scratch 中提供 `part`（8–16 MiB），且 `linear_workspace_capacity_bytes`（`linear.cpp:143-198`）当前对 GGML 返回 0，需要新增 opt-in 合约；prepare 必须在 graph capture 之前调用，避免 `cudaMalloc`/`cudaFuncSetAttribute` 在捕获期失败。
- 结论：P2，条件性；Phase 1 先用 baseline v2（无 Ring3/Split-K）证明收益，再决定是否花 1.5–2.5 人日加 Ring3/Split-K。对 T=5..16 的 dense `GGML_Q8_0`，若 total_out>2048（如 N=5120 的 attn_output），Split-K 不触发；只有 N≤2048 的矩阵（shared experts 等）可能受益。

### 4.4 0079 `28b67816d` — op m16n8k32（T=9..64）

Q8 相关（另一大块 `iq_kernels.cu` NVFP4 wide TC MoE 与 `native_grouped_parity.cpp` NVFP4 parity 不属本任务）：

- `q8_tc_exact_v2.cuh:56-72`：`STRATA_Q8_TC_OP_M16N8K32` 严格解析 1/2；mode 1 仅 9..64 列，mode 2 为 1..64 列（host 32 列分块，`2884-2916`）。`:1450-1694`：`q8_0_tc_op_m16n8k32_kernel<BM,NTILES>`，每 32 值 Q8_0 块一条 `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`，3-stage ring、`NTILES` 1/2/4（8/16/32 列）；`:2521-2582` arch/eligibility；`:2838-2928` launch；`:2943-2950` 优先于 exact v2 执行；`:2884-2916` 内层 `rem<=8/16/>16` 选 NTILES。
- `native_mmvq.cu` 六处 tap（最终行号）：`6091`（`native_mmvq_pair`）、`6207`（`native_q8_0_mmvq`）、`6280`（`native_q8_0_f32`，先 `native_quantize_q8_1` 再调 mmvq）、`6381`（`native_q8_0_tc_exact_w32_multi`）、`6413`（`native_t32_dense_exact_q8_multi`）、`6489`（`native_mmvq`）。`native_q8_0_f32` 的入口条件要求 `ncols >= (mode==1?9:1) && ncols<=64 && ncols<=STRATA_VERIFY_MAX_T && n_in>=256 && n_in%256==0`（`native_mmvq.cu:6280-6292`）。
- 测试 `test_op_m16n8k32_observable_parity()`：打印 `worst_fp64(...) worst_stock(...)` 并断言 rel_err；`native_grouped_parity.cpp` 的改动是 NVFP4 wide TC MoE parity，不是 Q8。
- 结论：sm_89 适用；T=9..64 只有 observable-op（相对 Q8_1 参考），不是 exact。对 ninfer 只在出现 **dense GGML_Q8_0 的 T>16 调用**（或将来把 Q8_G32 改 int8 TC）时才有价值；当前 Qwen4 DFlash2 live 路径的 GGML_Q8_0 dense 主要是 MTP sidecar，实际 T 需先实测（见 §7）。Phase 2，1.5–2.5 人日。

### 4.5 0082 `0852b5d21` — in-place SoA（T=1..64）

Q8 相关：

- `q8_tc_exact_v2.cuh:74-97`：`STRATA_Q8_SOA_SM120` 1/2/3 语义与 `q8_soa_sm120_shape_eligible()`（`n_in>=512 && n_in%256==0 && n_out>=512`）；`:164-247`：SoA 128-bit `cp.async.cg` 权重 loader（qs 连续 256B/行 + d 连续 16B/行）与 raw 34B loader；`:1695-1898` dp4a SoA；`:1899-2215` SoA m16n8k16 exact（T=5..8）；`:2216-2450` SoA m16n8k32 observable（T=9..64）；`:2452-2519` SoA arch/eligibility；`:2668-2829` launch：`mode=1` 时 T=1..4 走 dp4a（4 列一组，host 循环 `col0+=4`），T=5..8 走 exact TC，T=9..64 走 m16n8k32 SoA；`mode=2/3` 是消融；必须 `q8_packed_registry()` 非空且权重已按 SoA 注册（`2684-2704`），否则返回 false。
- `engine/src/core/native_dense.cpp:355-380`：`q8_soa_sm120_wants_inplace()` 只对 `tensor.type==8`、`name != "blk.1.ple_key.weight"`、非 `*.ffn_{gate,up,down}_shexp.weight`、SoA enabled 且 shape eligible 的 dense 权重生效；`arena_packed_copy()` 排除它以免双份 VRAM。`:947-969` 加载时用 `native_q8_0_pack_host()` 在 host 把 raw 34B 重排为 SoA，再原字节数 H2D 写回同一 `data_ptr`；`:1227-1271` 注册 `native_q8_0_packed_register(item.data_ptr, item.data_ptr, ...)` 并统计 `soa_inplace_count`（日志 `+0.0 MiB VRAM`）。
- `native_mmvq.cu:4016-4023`：`q8_packed_mmvq` 优先 SoA launch；`6000-6049` 导出 `native_q8_0_soa_sm120_enabled/eligible/multi`；`:6483-6488` 的 `native_mmvq` 在 op/exact 之前先试 SoA；`native_mmvq.hpp:188-201` 是 API 文档。
- `engine/src/prefill/gemm.cu` 的改动：`Gemm::native` 检测 `q8_inplace = (ggml_type==8 && native_q8_0_is_inplace(W_blocks))` 后跳过 `dense_dp4a`、对 MXFP8 用 `m_type=-8` 走 `dequant_f16` SoA 读取、跳过 `use_b32` 和 Ampere i8 直接路径（diff 中 `gemm.cu:2253-2317, 2390` 附近）。即：**一旦权重变 in-place SoA，所有读取它的路径（包括 prefill）都必须认识 SoA**，否则读到的是被重排后的字节。
- `native_dense.cpp:355-365` 明确排除 shared expert（shexp）和 PLE key，原因是 `moe_sh9_q4.cuh` 仍按 raw 34B 读它们；这说明 in-place SoA 的“+0.0 MiB”是用“必须排除所有 raw-block 消费者”换来的。

ninfer 映射与结论：

- Strata 的 `native_dense.cpp` 加载 + in-place repack 在 ninfer 没有直接对等物：ninfer 的 `artifact/materializer.cpp:492-537` 目前只把保留的 GGML Q8_0 **expert bank** 转码成 `Q8_G32_FP16` 并上传（`transcode_q8_0_to_q8_g32`），不是 dense SoA in-place；Q8_G32 的加载由 artifact/WeightGeometry 直接产生 codes/scales 平面。若要在 ninfer 做 in-place 改 `GGML_Q8_0`，必须改所有 raw 消费者：`ggml_linear` 的 fallback/`ggml_linear_group`/`launch_swiglu_pair`/`launch_linear_scaled_add`（`ggml_linear.cu:1407-1725`）、`ggml_embedding`、GGML expert/shared-expert 路径、`linear_pair`/`linear_swiglu` 等；这是一个比 Q8 TC kernel 本身大得多的接口审计，且会改变权重文件在显存中的含义（不可回退到 raw 路径）。**不建议作为第一步，也不建议在 Q8_G32/GGML_Q8_0 两条路径并存时原地改 GGML_Q8_0。**
- 更安全的 SoA 适配：Q8_G32 RowSplit 的 codes/scales 布局已等价 SoA（`weight_view.cpp:202-216`），所有在册 Q8_G32 形状满足 SoA 门槛（`q8_shapes.h:8-32`）。新增一个只读 launcher，把 `Weight.qdata`/`Weight.scales` 作为 `qs/d` 传给 SoA kernels，不需要 repack；但要接受 Q8_1 激活、BF16 输出、并与现有 `q8_a16_mma` 做精度/性能 A/B。工作量 2–3 人日（仅 kernel/launcher/tests），不是当前的优先项。
- 若真需要 T=1..4 exact：只有 SoA dp4a（`mode=1/2/3`）覆盖；baseline exact v2 从 T=5 起。T=1..4 的 dense `GGML_Q8_0` 目前是 SIMT GEMV；是否值得为它引入 SoA/布局改造，取决于实测 T 分布，不应为了“全 T 覆盖”先做大改。

### 4.6 0084 `d12889f91` — DraftPolicy EMA reset + Wave 6 hooks

- 非 Q8（MTP/spec 线）：`engine/include/strata/spec/draft_policy.hpp` 增加 `reset_lookup_ema()`；`engine/src/spec/draft_policy.cpp` 清空 `ok_/bad_/cok_/cbad_` EMA 而保留 cost/learning 表；`generate.cpp` 在 `sfx.reset()` 时调用；测试 `draft_policy_test.cpp` 新增 reset 用例。ninfer 没有 Strata 的 suffix/chain lookup 后端（台账 chunk-1 已判 N/A；ninfer 的 MTP cost window 由 task-8 自己实现 `mtp_cost_window.h` 的持久成本表/概率桶），不属本任务；如果 task-8 的 MTP cost window 有跨请求 EMA，可参考“per-request reset 不清成本表”的语义，但不要直接改 `draft.cpp`（task-19 占用）。
- Q8 相关（Wave 6 SoA 接线）：`engine/src/core/verify.cpp:3105-3110` GDN `wqkv+wg` 融合调 `native_q8_0_soa_sm120_multi`（仅当 SoA enabled 且两权重 native_type==8）；`:3577-3584` QSA `wq+wk+wv` 三矩阵融合；`:4723-4726` shared expert `tsg/tsu/tsd` 加 `native_q8_0_is_inplace` 守卫（SoA weights 不能进 raw sh9 路径）；`:5783` `bf16_wide_cap` 的 BF16TC HC 宽窗口 cap（属 HC/GDN 线，task-21）。
- ninfer 映射：ninfer 的 GDN/QSA 加权投影权重在 Qwen4 目标是 Q8_G32（`q8_shapes.h`/`qwen4` loader），不是 raw GGML_Q8_0 SoA 注册；其融合入口是 `src/ops/linear_attention/gated_delta_net` / `src/ops/gdn_input_proj`、`src/ops/attn_input_proj` 等，不是 Strata `verify.cpp` 的三矩阵 multi 调用。故 0084 的 Q8 部分在 ninfer **没有可直接落的 hook**；只有在完成 SoA + 多矩阵融合 + 改这些 op 之后才有 0.5–1 人日接线价值。结论：**Q8 N/A；非 Q8 归 task-8/task-21**。

### 4.7 0085 `0a36b83b1` — non-Q4 static_assert / wide args

- `engine/include/strata/kernels/native_mmvq.hpp:190-195`：仅更新 SoA 模式注释（mode 1 增加 T=5..8 0-ULP m16n8k16；mode 2 改为 T=1..4 dp4a + T=5..64 observable）。Q8 kernel 无任何代码改动。
- `engine/src/kernels/cuda/fused_gr.cu`：`gr_up_bf16_tc_sm120_kernel`/`gr_up_bf16_tc_sm120_wide_kernel` 的 `static_assert` 改为带 `!(N==2048 && HC==4 && LR==256)` 条件的恒真/受约束形式，并在 `bf16tc_wide_args_ok()` 增加 `w_norm`、`R/lo/rs/mixed`、`w_inject/inject_out`、`apply` 时相关指针的逐行检查（`fused_gr.cu:7133, 8571, 8928-8946` 附近）。这些是 HC/GDN BF16TC 宽窗口（task-21）编译/健壮性修复，不是 Q8 TC；台账把 0085 归到 HC 候选是对的。
- 对 Q8：**N/A，0 人日**。与 task-21 协调，避免重复移植 `fused_gr.cu`。

## 5. sm_89 / Windows CUDA 适用性细节

| 项 | sm_89 是否可用 | 依据/条件 |
|---|---|---|
| baseline v2 exact（T=5..16） | 可用 | `__CUDA_ARCH__ >= 800`；arch 检查 `binaryVersion>=80 && ptxVersion>=80`（`q8_tc_exact_v2.cuh:2584-2605`）；`cp.async.cg`、`mma.sync s8 m16n8k16/m8n8k16` 为 sm_80+ |
| Ring3（0076） | 可用 | 同上；ring3 kernel 同属 ≥800 守卫；`q8_tc_exact_v2.cuh:385-702` |
| Split-K（0076） | 可用 | kernel 同 ≥800；需 8/16 MiB scratch；graph capture 期间禁止新分配（`975-1011`） |
| op m16n8k32（0079） | 可用 | `q8_tc_op_m16n8k32_arch_ok` 同样 ≥80（`2521-2540`）；sm_89 支持 s8 m16n8k32；T≤64 |
| SoA dp4a / SoA m16n8k16 / SoA m16n8k32（0082） | 可用 | `q8_soa_sm120_arch_ok` 只查 `binaryVersion>=80 && ptxVersion>=80`（`2452-2470`）；`__CUDA_ARCH__ >=800`；名字中的 SM120 不是限制 |
| `ExactK` full-image 特化 | **不可用（sm_120 专用）** | `q8_full_image<K>()` 要求 `attr.binaryVersion == 120`（`2645`）；sm_89 使用通用 `<16,2>` |
| PDL（`STRATA_PDL`/launch_pdl） | 退化为普通 launch | `pdl_wait/pdl_trigger` 只在 `__CUDA_ARCH__ >= 900` 发 PTX；`launch_pdl` 仅在 `pdl_scope() && pdl_launch_ok()` 时用 `cudaLaunchKernelEx`，sm_89 走 `<<<>>>`；功能不变，少跨 kernel overlap |
| QSA gate+Q8 fusion / NVFP4 fast unpack / NVFP4 TC（0072/0076/0079） | 不适用 | sm_120a 的 Blackwell 特性；ninfer rtx4090 目标不定义 `NINFER_ENABLE_NVFP4`（`CMakeLists.txt:29-40`） |
| `cudaFuncSetAttribute(PreferredSharedMemoryCarveout)` | 可用 | 必须在非捕获状态调用；ninfer 可在启动/首次 eager prepare 时做；Strata 的 `prepare_impl` 是现成范式（`3105-3124`） |
| 48 KiB 内静态 SMEM | 可用 | 各 kernel static_assert ≤48 KiB（ring3 ≤32 KiB；SoA ≤48 KiB；v2 ≤36 KiB）；sm_89 支持 |
| Windows/WDDM | 无额外阻塞 | 无 Linux-only 调用；Split-K scratch 用 `cudaMalloc` 一次（捕获外），建议改走 ninfer workspace 以免 WDDM 下常驻 8–16 MiB；graph 捕获期间不得 malloc/改 carveout |

实际构建：ninfer `cmake/NinferPlatform.cmake:20-37` 仅支持 `rtx4090`（sm_89）与 `rtx5090`（sm_120a）两目标，`build-win/CMakeCache.txt` 显示 `CMAKE_CUDA_ARCHITECTURES=89`、CUDA 13.5；两者都 ≥ sm_80，因此移植代码不必再为 sm_75 等旧架构保留编译分支（但仍建议保留 `>=800` 守卫以防未来目标扩展）。

## 6. 显存 / 布局影响

| 路径 | 权重布局/显存 | 激活/输出 scratch | 常驻额外 VRAM | 备注 |
|---|---|---|---|---|
| baseline exact v2（0053/0072） | 不改：raw 34B Q8_0，`+0 MiB` | Q8_1 激活 `T×(K/32)×36 B`（例 K=5120：T=16≈92 KiB，T=64≈369 KiB）；FP32 输出临时 `T×N×4 B` 若不做 BF16 epilogue | 无（若 workspace 复用）；carveout 属性无显存 | 可完全按局部 workspace 做，graph-safe |
| Ring3 / Split-K（0076） | 不改 | 同上；Split-K 中间 `part` | **8 MiB**（r3=1/3，total_out≤1024）/ **16 MiB**（r3=3，total_out≤2048，ncols≤16）；`q8_tc_exact_v2.cuh:975-1011` 的 `alloc_bytes` | 常驻 per-device；建议纳入 ninfer workspace/启动预算；不触发时（total_out>2048 或 chunks 不足）不分配 |
| op m16n8k32（0079） | 不改 | Q8_1 激活 + FP32/BF16 输出；host 按 32 列分块，无额外常驻 | 无 | T≤64；32 列一块，T>32 多次 launch |
| in-place SoA（0082） | **原地改同一 `data_ptr` 的字节布局**：raw 34B blocks → qs `[N][K]` + d `[N][K/32]`，总字节数不变（`+0.0 MiB`） | Q8_1 激活；输出同上；dp4a 有动态 shared（`tile_nb` 等） | 无权重增量；registry 元数据 | 所有消费者必须改；Strata 排除 shexp/PLE；ninfer Q8_G32 已是 SoA 可免 repack |
| DFlash2 Q8 head（0072） | Strata：不改权重（已有 `head_w_`）；ninfer：N/A（无 head） | Strata logits 缓冲已存在；ninfer 用 `linear_topk` 的临时 top-k workspace | 无（Strata） | 若将来给 ninfer 加独立 head，需新增 logits/top-k 存储，不在本任务 |

## 7. 与 Tree-16 / MTP 宽帧的关系

ninfer 的 Linear 热区间是 `1 <= T <= 128`，覆盖 16 列 verify × 8 lanes；priority points 为 `1..8`（普通 decode）、`4,8,...,32`（MTP k3）、`8,16,...,64`（DFlash/DFlash2 k7）、`16,32,...,128`（k15/Tree-16）——`docs/maintainer/linear-tuning.md:11-16, 34-43`。Strata Q8 TC 的能力边界与之对照：

| 实际 T 区间 | 典型来源（单 lane 宽度） | Strata Q8 TC 可用形式（对 Q8_0×Q8_1 参考） | 对 ninfer 当前数据面的意义 |
|---|---|---|---|
| T=1 | 普通 decode/AR 单列 | exact v2 不支持；仅 SoA dp4a exact（要 SoA 权重） | dense GGML_Q8_0 无收益（除非做 SoA/换布局）；Q8_G32 走现有 BF16 GEMV/MMA |
| T=5..8 | MTP k7 单 lane；DFlash/DFlash2 k7；MTP draft 某些 AR/alignment 宽度 | exact v2 0-ULP（raw 权重即可） | 只有命中 dense `GGML_Q8_0` 的调用才有意义；当前目标权重是 Q8_G32；DFlash2 pack 不用 GGML_Q8_0 dense；MTP 是否/何时 live 决定价值 |
| T=9..16 | Tree-16 C1（每 lane 16）/ T16 节点；DFlash2 k15；MTP k7 C2（16）；MTP alignment block 可能更宽 | exact v2 0-ULP（T≤16）；op m16n8k32 也可（仅 ≥9 列，observable） | Tree-16 的 verify 投影主要是 Q8_G32（ninfer 已有 BF16 TC），不经过 GGML_Q8_0 dense；此区间对 dense GGML_Q8_0 只在 MTP/其他产物出现 |
| T=17..32 | Tree-16 C2；MTP k7 C4；DFlash2 k15 C2 | 仅 op m16n8k32（`rel_err<1e-6`）或 SoA m16n8k32；**不再 0-ULP** | 若把目标 Q8_G32 换 int8 TC 才涉及；dense GGML_Q8_0 的 T 实测决定 |
| T=33..64 | Tree-16 C4；MTP k7 C8；DFlash2 k15 C4 | 仅 op/SoA m16n8k32（observable） | 同上；两段 32 列 host 循环 |
| T=65..128 | Tree-16 C8（128）；DFlash2 k15 C8；普通 decode C8 的 verify | exact/op 明确不支持（exact≤16、op≤64）；SoA 的测试/文档只覆盖到 64，T>64 未验证 | 必须走原路径；Strata 的 Q8 TC 不能覆盖 ninfer 热区间上沿 |

核对结论：

- **Tree-16 / T16-C..F 的宽帧不会因这七个提交直接提速**：Tree-16 的验证帧走目标模型的 Linear（Qwen4 产物为 `Q8_G32_FP16`，已有 BF16 TC），不是 raw `GGML_Q8_0` dense；DFlash2 pack 的 Q8 矩阵走私有 tiled `df2_gemm`，且已有 int8 TC。Strata Q8 TC 的收益面是它自己的 GGML Q8_0 dense/head；除非 ninfer 把目标 Q8_G32 改成 Q8_1 int8 TC（数值契约变更，另评估），或出现 raw Q8_0 的 dense 宽帧，否则与 Tree-16/MTP 宽帧无直接关系。
- **MTP 宽帧**：MTP 的目标 verify 是 Q8_G32/Q4 目标权重；**MTP drafter sidecar 的 dense Q8_0** 会受本移植影响，但其调用列宽由 `mtp_forward_decode_batch` 的 alignment block（wide verify rectangle）与 AR step（batch 列）等决定，可能是 1..8/16 的混合，**不能假设固定 7**。需要用 `NINFER_NAN_PROBE=1`（`linear.cpp:90-95` 打印 `[linear] qtype=24 n=... k=... T=...`）在真实 MTP round 统计 T 分布；若绝大多数 T≤4，则 baseline exact v2 帮不上，只有 SoA 才能覆盖 T=1..4，优先级应再降。
- C8/T=128 超过 Strata 路径上限；若未来把 int8 TC 扩展到 T=128，需要额外 host 分块/warp 调度，不在本任务范围。

## 8. 预期收益（有证据的边界）

- Strata 提交没有给出 Q8 TC 的单独性能数字：`0076` 的提交信息只给了与 `STRATA_DF2_NPREFIX4`/NVFP4 等组合的 5090 decode 变化（code 503.5→510.7 tok/s 等，混有多个开关）；`0079`/`0082` 提交信息只有 parity 测试与“opt-in/lossless”声明，`docs/SETTINGS.md` 只列开关；仓库内没有 Q8_TC 的 bench-results 文档。**不能把 Strata 的 5090 数字当成 sm_89 Q8 收益证据。**
- 对 dense `GGML_Q8_0`：当前 T>1 每列重读权重且无 TC，因此若调用集中在 T=5..16/T=17..64，局部 Op 层收益空间大（权重读从 T 次降到 tile 复用，INT8 TC）；但该编码在当前 Qwen4 产物中主要服务 MTP sidecar 的少数矩阵（`q8_g32` 173 个对象 vs `ggml_q8_0` 9 个，见 `qwen4-35b-abliterated-ud-q4km-ninfer-2026-12-25.md:61-64`），且当前 live 是 DFlash2 而不是 MTP；端到端收益受 MTP 占比和 T 分布限制，可能接近 0。
- 对 Q8_G32：已有 BF16 TC 覆盖 T=1..64/128，INT8 TC 理论峰值更高，但需要 Q8_1 激活（额外量化 kernel/精度损失）且要打败现有 schedule；没有证据表明值得替换。只建议作为单独的“Q8_G32 int8 TC”实验，不作为本移植的先行项。
- 对 DFlash2 head：N/A；ninfer 已有 Q8_G32 `linear_topk` BF16 MMA 与 pack `df2_gemm` int8 TC。
- 优先级：**低（对当前 live 的 DFlash2 路径）—中（若 MTP mode2 / GGML Q8_0 dense 成为 live，或出现其他使用 raw Q8_0 dense 的产物）**。先做 Phase 0 T 普查与 local microbench；没有 Op 级明显收益就不进入实现。

## 9. 实施拆分与工作量（人日，单人熟悉仓库估计）

| 阶段 | 内容 | 涉及文件（建议新增，不改旧路径） | 估计 | 前置/门禁 |
|---|---|---|---|---|
| Phase 0 | T 分布/调用面普查：`NINFER_NAN_PROBE=1` 跑 `--spec mtp --draft-tokens 1/3/7` 与 `--spec none`，统计 `qtype=24` 的 N/K/T 与调用次数；对 `GGML_Q8_0` dense 做一次 `ggml_linear` microbench（当前 SIMT）记基线 | 无源码；只读日志/计时 | 0.5–1 | 不改默认；go/no-go 门 |
| Phase 1 | baseline exact v2（T=5..16）raw 34B 权重；复用 `ggml_native_q8::BlockQ81/store_q8_1`；BF16 epilogue；workspace Q8_1 激活；只 hook `ggml::launch_linear`（可选 `launch_linear_add`）；env `NINFER_GGML_Q8_TC=1` 默认关 | 新 `src/ops/linear/q8_0_tc/`（或 `ggml/q8_tc_exact_v2.cuh` 子集）+ contract；`linear.cpp` 传 workspace；`ggml_linear.cu` hook；新 `tests/ops/linear/test_ggml_q8_tc.cpp`；扩 `test_ggml_linear` Q8_0 参考 | 4–6（含 baseline 本体/contract/测试） | Phase 0 显示 dense GGML_Q8_0 的 T 命中 5..16 且收益；测试 bitwise 对 ninfer Q8_1 参考；默认 PPL/24-id 不变 |
| Phase 2 | `0079` op m16n8k32（T=17..64，mode 1 或 2）；同一 module，env `=2`；只 hook `linear` 先 | 新 module 增量；`ggml_linear.cu` hook；测试 `rel_err<1e-6` + 边界 | 1.5–2.5 | Phase 1 通过；T 普查显示 >16 有需求；接受近似数值 |
| Phase 3 | `0076` Ring3 + Split-K（T=5..16 内，total_out≤1024/2048）；scratch 纳入 workspace/启动预算；carveout/scratch prepare 在捕获外 | 新 module 增量；`linear_workspace_capacity_bytes` opt-in；`linear.cpp`/`ggml_linear.cu`；测试 Ring3/SplitK 0-ULP | 1.5–2.5 | Phase 1 profile 显示 T=5..16 的 launch/带宽仍是瓶颈；接受 8–16 MiB scratch |
| Phase 4 | `0082` SoA：优先做 Q8_G32（已是 SoA，只读 launcher）+ Q8_1 激活，或对 dense GGML_Q8_0 做严格 allowlist 的独立 SoA 副本（不改 raw 权重）；**不建议原地改 GGML_Q8_0** | 新 SoA kernel/launcher；若 Q8_G32 需新 op hook/`linear.cpp`；dense allowlist 需 loader/consumer 审计 | 3–5（dense in-place 则更高风险）；Q8_G32-only 2–3 | T=1..4 exact 需求或 Q8_G32 int8 实验；所有 raw consumer 审计；数值门禁 |
| Phase 5 | `0072` DF2 Q8 head：仅在 ninfer 新增独立 Q8_0 head 权重/绑定/top-k 时才做；当前不做 | 无（N/A） | 3–5（若做） | 接受率/SHA 门禁；当前无需求 |
| 非 Q8 | `0084` DraftPolicy reset 归 task-8；`0085`/`0084` fused_gr 归 task-21；不重复 | — | 0（本任务） | 与 lead/对应 owner 协调 |

累计：最小 Phase 1 约 4–6 人日；Phase 1+2 约 6–9 人日；Phase 1+2+3 约 8–11 人日；再加 SoA 约 10–15 人日；另留 2–3 人日做 §11 门禁与 clock-window 复测。

**给 lead 的最小建议**：先只批准 Phase 0（0.5–1 人日，不改默认）并确认 `GGML_Q8_0` dense 是否是 MTP 的关键路径；若否，本候选归档为“不排期/仅记录”。若 yes，再按 Phase 1 起步，绝不直接把任何 `NINFER_*` 默认写进 `controller_recipe.h`。

## 10. 最小 opt-in 设计（若进入实现）

建议的开关与行为（仅设计，未改代码）：

- `NINFER_GGML_Q8_TC`：未设/`0` 默认完全走旧路径；`1` = baseline exact v2（仅 T=5..16）；`2` = exact v2 + op m16n8k32（T=1..64，其中 T=5..16 优先 exact，1..4/17..64 op）。严格解析，未知值按 0；不要复用 `STRATA_*` 名。
- 入口只放在 `ggml::launch_linear()`（`ggml_linear.cu:1407-1439`）以及可选的 `launch_linear_add()`：仅当 `w.qtype==QType::GGML_Q8_0 && w.layout==QuantLayout::GgmlBlock && (w.k % 256)==0 && w.k>=256 && w.n>=256`、`T` 满足范围、`x/out` 16B/4B 对齐、`workspace` 足够时才启用；否则回退旧 SIMT。`linear_group` 目前只在 T=1 走（`linear.cpp:218`），本就不在 exact v2 范围，不做；`launch_swiglu_pair`/`linear_scaled_add` 作为 Phase 1b 另加（需先把两个/多个矩阵结果写入 workspace 再走现有 epilogue，或给 kernel 加 BF16 epilogue）。
- workspace 合约：`linear_workspace_capacity_bytes()`（`linear.cpp:143-198`）在 env 启用时对 `GGML_Q8_0` 返回 `align(T_max * (K/32) * 36, 256)`（若采用 FP32 临时输出再加 `T_max*N*4`；推荐直接 BF16 epilogue 以避免）。`dispatch_linear` 目前有 `WorkspaceArena* workspace` 参数（`linear.cpp:88`），把它传给 `ggml` launcher 即可；`linear(x,w,out,stream)` 无 workspace 的便捷重载返回旧路径。workspace 在 graph planning 时已计入捕获，不在捕获期分配。
- 激活量化：新增一个复用 `ggml::native_q8::store_q8_1` 的 BF16→Q8_1 kernel（布局 `[T][K/32]` 个 36B block，每列连续；与 Strata `Q81Block` 相同），或把 `ggml_experts.cu:663-676` 的 kernel 提升到公共 header；默认不要改 `store_q8_1` 的语义（与现有 Q8_0 expert 保持一致）。若要用 Strata 的 fast-math `q8_1_quant`，则全套测试参考切到 Strata 语义，并在文档中明确与 expert 路径不同。
- 输出：Strata kernel 的 `float*` 输出在 ninfer `ops::linear` 是 BF16 target；优选在移植 kernel 的 epilogue 里做 `__float2bfloat16` 写回（exact v2 的写出点在 `q8_tc_exact_v2.cuh:1350-1449`，可改，保留 full-image 的 coalesced store 结构），避免 FP32 temp 的额外 workspace/带宽。若先在 `launch_linear` 写 FP32 再 cast，需把 cast kernel 也纳入计时与门禁。
- carveout/scratch：不复制 Strata 的 `cudaMalloc` scratch；若将来做 Ring3/Split-K，将 `part` 放 workspace 或启动时持久池，prepare 在引擎 init/首次 eager（捕获外）做；仅调用 `cudaFuncSetAttribute(..., PreferredSharedMemoryCarveout, 100)` 于非捕获状态（参考 `q8_tc_exact_v2.cuh:3105-3124` 的 prepare 模式），失败则忽略并回退。
- 可观测性：在 `launch_linear()` 的 kernel census/`NINFER_NAN_PROBE` 里记 `q8_tc_exact_v2` 分支，确保 A/B 时能确认 hit 率；不要改变 `GGML_Q8_0` 的 `type_index`/解码器数值，只旁路。
- 禁止项：不在第一阶段改 `Q8_G32`、`linear_topk`、DFlash2 pack、`load`/materializer 的权重布局；不改 `GGML_Q8_0` raw 块内容；不默认打开；不碰 `controller_recipe.h`/`model_instance.cpp`/`build-win`/live（由 lead 集成）。

## 11. 质量门禁建议

1. **Op/单测（独立 oracle）**
   - 添加 Q8_0 的 GGML 线性 oracle 测试：当前 `tests/ops/test_ggml_linear.cu:48-62` 缺 Q8_0，先补 pure SIMT Q8_0 参考测试；新 TC 测试用独立 host 参考（Q8_1 量化 + GGML Q8_0 块解码，按 `op-development.md:381-408` 的“独立 naive FP32/FP64 oracle / 精确格式独立 oracle”原则），不要只做 kernel 自比。
   - exact v2：对 T=5..16、K=512/2048/4096/5120（及 256 的倍数）、N≥256（含奇数 N 如 257/5121/106299 若走 raw kernel）、2/3 矩阵共享 x，断言与同一 Q8_1 块的 Strata 参考/或 ninfer 自建 Q8_1 参考 bitwise 相同（`memcmp` 或逐输出比特）；同时对比旧 BF16-activation 路径，记录差异分布，而不是要求相同。
   - op m16n8k32：断言相对 Q8_1 参考的 L2/相对误差 <1e-6（Strata 测试口径），并测负例（不可用 shape/不对齐/错误 T 回退、NaN/Inf q8_1 有限值行为）；Ring3/Split-K 另加 `memcmp` 与 scratch 多流/捕获测试。
   - 覆盖现有 Q8_G32 的 `tests/ops/linear/test_q8_a16.cpp:66-70` 的 T 点（1..1024）与所有在册 shape 的 Q8 TC 结果不受影响（若只旁路 GGML_Q8_0，理论不变）。
2. **默认 OFF 回归**
   - 未设/`0` 时必须逐位保持现有 24-id/PPL/长上下文；用 `git diff` 确认旧路径数值函数未改，只新增分支。CI/单测不依赖 GPU 也可先做 contract 测试（若新增 host 可测部分）。
3. **模型门禁（opt-in 对照，同一二进制/同一 artifact/同一 clock window）**
   - 24-token ids：按 `docs/maintainer/canonical-benchmark.md:65-80` 的命令（`--max-new 24 --greedy --kv-dtype fp8 --max-context 1024 --print-token-ids`）；记录 opt-in off/on。若只影响 `GGML_Q8_0` dense 且 `--spec none` 不命中该路径，`--spec none` 的 24-id 应逐位相同；若不同，说明还有未识别消费者，应停止。
   - PPL：`ninfer-perplexity --text .temp\p48\ppl_text.txt --context 512 --stride 256 --kv-dtype fp8`；当前 canonical 记录 q4native 约 `14.046418`、长上下文 `22.372624`（`canonical-benchmark.md:127-130`，以实际 live artifact 的自测为准）；建议预先约定容差（例如 ΔPPL ≤ +0.01 绝对值，约 0.07%，或按基线重复测量噪声，由 lead 预注册），超过即不发布。Q8_1 激活近似可能改变 24-id，不能默认“应当逐位相同”。
   - 长上下文：至少跑长上下文 PPL（canonical 4K corpus 口径）与 128K/262K 的 smoke；若要用于 DFlash2/MTP，采集 acceptance、每位置接受、greedy SHA（参考 `final-report-2026-12-25-final7-update.md` 的 DFlash2 k4 exact hash 口径），不把 PPL 当作 draft 唯一门禁。
   - MTP 专项：因为当前候选只影响 MTP sidecar 的 GGML_Q8_0 dense，必须跑 `--spec mtp --draft-tokens 1/3/7` 的 off/on 对照（C1/C2/C4 若范围允许），报告 acceptance、每轮耗时、24-id/SHA、是否出现数值漂移/NaN/重复 token（`q8_1_finite` 的 NaN 经验可参考 `q8_1_finite.hpp` 注释）；如果收益只出现在 Op 微基准但端到端无收益，则不强推。
   - 128/262K 与 C8：exact/op 不覆盖 T>64，SoA 只测到 T=64；C8/Tree-16 C8 必须回退原路径或标为未验证；测试应确认无路径回归/无换行错误，且不宣称覆盖 T=128。
4. **性能门禁**
   - 按 `docs/maintainer/linear-tuning.md:98-113` 的报告口径：先记录当前 `GGML_Q8_0` dense 在 T=1/4/8/16/32/64（实际 shape）的 latency、逻辑 GB/s；再 A/B opt-in；同时记录 SM clock/功耗（canonical clock-window 协议），同一窗口、重复测量；至少覆盖 `T=1,4,8,16,32,64` 与 512/1024（若该路径也会用于 prefill；否则注明 fallback）。
   - 若只做 Phase 1，必须验证 T=5..16 各点，而非只看平均值；若 T=1..4/17+ 回退原路径，要明确记录覆盖边界。若要做 Phase 2，分别在 T=17..32、33..64 报告，并单独检查 T=32/64 的 32 列分块 launch 开销。

## 12. 风险清单（按严重度）

1. **数值契约被误标为“0-ULP”**（高）：Strata 的 0-ULP 是相对其 Q8_1 SIMT 路径；ninfer 当前 dense `GGML_Q8_0` 是 BF16 激活，换路径必然引入激活量化近似；`T=9..64` 还叠加 op kernel 的 observable-op。若未做 PPL/24-id/长上下文门禁就启用，可能造成输出/接受率漂移而无法解释。
2. **in-place SoA 的全局布局污染**（高，仅 `0082`）：一旦在加载期把 `GGML_Q8_0` 原地改成 SoA，所有 raw-block 消费者（dense fallback、embedding、shared expert、MoE、其他 ggml:: 算子、prefill 的 dense_dp4a/ampere i8）都必须同步；Strata 自己也只能按 tensor 名排除 shexp/PLE。ninfer 的 `GGML_Q8_0` 在 MTP 里既含 shared expert 又含 dense，按名字排除容易漏/错；不建议第一步做，且建议优先适配已 SoA 的 Q8_G32。
3. **Q8_1 量化器二义性**（中高）：ninfer `store_q8_1`（rintf(v*(1/d)), d*sum）与 Strata `q8_1_quant`（roundf(x/d) fast-math + finite clamp）在边界/NaN 处不同；如果 kernel 用一套参考、端到端用另一套，测试与实机不一致。必须固定一个并用它生成测试向量。
4. **收益面误判**（中高）：当前 Qwen4 target 的 Q8 是 Q8_G32（已有 BF16 TC），DFlash2 pack 的 Q8 已有 int8 TC，DFlash2 head 走 `linear_topk` Q8_G32；`GGML_Q8_0` dense 只在 MTP sidecar 的少量矩阵上。若把 Strata Q8 TC 当作“全局 decode 提速”会落空；Strata 也没有给出孤立 Q8 吞吐数字。必须先做 Phase 0 T 普查和小 benchmark。
5. **sm_89 与 sm_120 混淆**（中）：`ExactK` full-image 内核只在 `binaryVersion==120` 启用（`2645`）；PDL 在 sm_89 退化为普通 launch；`q8_soa_sm120_*` 名字不是硬件限制（arch 检查 ≥80）。如果按名字过滤或按 sm_120 假设写默认逻辑，会漏掉 sm_89 可用路径或错误承诺性能。另 ninfer `build-win` 是 sm_89/CUDA 13.5，测试必须在该构建上实际跑（本任务按约束未跑）。
6. **workspace / graph capture / WDDM**（中）：ninfer `linear` 的 GGML 路径 workspace 为 0；新增 Q8_1 scratch/FP32 temp/Split-K scratch 需要改 `linear_workspace_capacity_bytes` 和调用链，且 capture 期间不能 `cudaMalloc`/`cudaFuncSetAttribute`；WDDM 下 8–16 MiB 常驻 scratch 也会增加压力。若直接抄 Strata 的静态 scratch 分配，可能破坏 graph 捕获或绕过预算。
7. **输出类型与 epilogue**（中）：Strata 输出 FP32，ninfer dense out 是 BF16；直接加 FP32 temp 会多一次全量写读和 workspace；改 epilogue 又需要重建/验证 Strata 的 XOR 归约和 full-image 存储路径。不要把“copy kernel 后加个 cast”当成零成本。
8. **融合覆盖面**（中）：Phase 1 只 hook `ggml::launch_linear` 可能覆盖不到 MTP sidecar 的主要矩阵（attn_output、shared expert gate/up/down 往往走 `linear_add`/`linear_swiglu`/pair）；要端到端收益必须逐个接 `launch_linear_add`/`launch_swiglu_pair`/`launch_linear_scaled_add` 等（`ggml_linear.cu:1441-1725`），每个都要处理 epilogue/双矩阵/acc 语义，工作量和回归面显著上升。
9. **测试缺口**（中）：`test_ggml_linear.cu` 无 Q8_0 解码器，现有测试不能证明 GGML Q8_0 SIMT 基线正确，更不能证明新路径；新测试必须独立 oracle（host 参考），并覆盖非对齐/奇数行/多矩阵/Ring3/SplitK/negative controls。
10. **0084/0085 的跨任务重叠**（低）：DraftPolicy reset 属 task-8，fused_gr static_assert/wide arg 属 task-21；若在 Q8 文档/PR 中顺手改 `fused_gr.cu` 或 `draft.cpp` 会与并行任务冲突。本任务已明确只写本文件。

## 13. 最终建议

- **现在不启用、不默认、不全量移植。** 当前 live 的 DFlash2 路径没有 `GGML_Q8_0` dense 收益面，DFlash2 Q8 head 在 ninfer 不存在；先按 Phase 0 用真实 MTP artifact 做 0.5–1 人日只读普查/微基准，确认 `GGML_Q8_0` dense 的 N/K/T 分布和端到端占比。
- **若 lead 决定推进**，最小序列是：
  1. Phase 1：baseline exact v2 raw（T=5..16）+ 复用 ninfer Q8_1 `BlockQ81/store_q8_1` + BF16 epilogue + workspace，`NINFER_GGML_Q8_TC=1` 默认关，只 hook `ggml::launch_linear`；4–6 人日。
  2. 通过 24-id/PPL/长上下文/MTP acceptance 与 T=5..16 微基准后，再决定 Phase 2（op T=17..64，1.5–2.5 人日）和 Phase 3（Ring3/Split-K，1.5–2.5 人日）。
  3. Phase 4 SoA 仅在有 T=1..4 exact 需求或 Q8_G32 int8 TC 实验时做；优先只读 Q8_G32 SoA 适配，不做 `GGML_Q8_0` 原地改布局。
- **不做**：`0072` 的 DF2 Q8 head（当前 N/A；若未来新增独立 head 再做，3–5 人日 + acceptance 门禁）；`0084` 的 DraftPolicy reset（归 task-8）；`0085` 的 fused_gr 修复（归 task-21）；`0072/0076/0079` 中的 QSA/NVFP4 sm120a 项（sm_89 构建不适用）；不把任何 `STRATA_Q8_*` 默认写进 `controller_recipe.h`。
- **一句话**：这七个提交在 sm_89 上“技术可移植、数值需重定契约、当前数据面收益有限”；最值得保留的是 baseline exact v2 的 GGML Q8_0 dense 通用路径（T=5..16）作为 opt-in 实验，而不是 DFlash2 head 或 in-place SoA 大改。
