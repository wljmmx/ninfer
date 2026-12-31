# Strata 0.2.42–0.2.47「条件/需适配」项逐项评估（task-5）

- 评估对象：Strata v0.2.47（`03bfd7fa6`）相对基线 `715c2c3b1`（v0.2.40）区间内本任务分到的 9 个提交/子项：
  `3a0641e4f`、`43a8c2095`、`238ad2d52`、`c2dd6efdb`、`4eb9306ab`、`fec7f23e7`、`f0a7f4a8f`、
  `e24c03943`、`009bb3212`（后两个只评估未被其他 task 认领的子项）。
- ninfer 工作树：`H:\TeleAgentWorks\ninfer-4090-port\ninfer`，HEAD `3c2fbba66`。分析期间工作树有
  task-1..4 的未提交改动（`host_expert_residency.h`、`host_arena_budget.h`、`model_instance.cpp`、
  `dflash2/**`、`gated_delta_net/chunked/prepare.cu` 等）；本任务**只读**这些文件，未改
  `src/`、`controller_recipe.h`、`build-win`、`release`、live。本任务只新增本文档。
- 方法：对每个 Strata 提交执行 `git show` 并对照 ninfer 现有实现（行号以分析时工作树为准；所有
  引用的 ninfer 文件除 `model_instance.cpp` 外均未被其他 task 改动）。**未运行任何构建/GPU 命令**，
  收益均为基于代码与既有实测文档的估算，不是新测量值。
- 行号约定：Strata 侧引用 `v0.2.47:<path>:<line>`（`git grep -n <pat> v0.2.47 -- <path>` 可复现）；
  ninfer 侧为相对仓库根的 `path:line`。

## 0. 当前 live 口径（收益评估基准）

来自 `docs/maintainer/qwen4-262k-recipe-host-leg-graph-2026-12-31.md:11-22,50` 与
`src/core/controller_recipe.h:590-598`、`src/runtime/engine/model_instance.cpp`（`NINFER_GGML_GROUPED_MMA16` 默认，
该文件正被 task-1 修改，行号会漂移）：

- Qwen4-35B-A3B，q4native，`--max-ctx 262144 --kv-dtype rk4v4`（QSA streamed on），C8 并发；
  loop T1/T2（T=2 走捕获图），MTP k7，DFlash2。
- 实测口径：decode 约 52.5 tok/s（C1 短请求类；默认 recipe 未装 decode 图时 48.89），prefill 约
  1.2–1.5k tok/s（4K 段约 1.67–2.0k，262K 长 prompt 段 3.8k 是不同配置），C4/C8 输出 14.81/8.81 tok/s。
- live recipe 相关默认：`NINFER_QSA_INDEX_WINDOW=256`（`:598`）、`NINFER_QSA_REFINE_SPLIT=16`（`:595`）、
  `NINFER_PLE_PREFETCH=0`（`:590`）、`NINFER_GGML_GROUPED_MMA16=1`。
- 因此本任务各项的收益只在「262K/C8 的 prefill 或 decode」上评估；解码图捕获路径还要求 pointer/偏移
  在运行期不变（下文 BankedSlabs 一项与此直接相关）。

## 1. 结论速览

| Strata 提交 | 内容 | 结论 | 优先级 | 立即工作量 |
|---|---|---|---|---|
| `3a0641e4f` | FP16-H16 QSA block selection（sm_80+） | **不适用（现管线）**；仅「FP16 分数缓冲」概念可做 ninfer 原生改造 | 低（P4） | 0；改造需新 indexer 设计 |
| `43a8c2095` | INT8 m16n8k32 QSA prompt attention for `--kv q4_0` | **后续适配**（不能照搬；数据面 q4_0 vs rk4v4） | 中低（P3，先 profile） | 0；适配约 350–500 行新 kernel |
| `238ad2d52` | ampere_i8 persistent W_i8 cache + cublasLt layouts | **不适用**（ninfer 无 cublasLt int8 dense GEMM）；「持久 W_i8」概念仅可考虑 W4A8 | 低（P4） | 0；概念改造约 150–250 行 |
| `c2dd6efdb` | VmmUnified + non-VMM BankedSlabs elastic ExpertCache | **不适用 / 已有等价**（ninfer VmmPool 已弹性、WDDM 已验证） | 无 | 0 |
| `4eb9306ab` | `STRATA_EXPERT_CACHE_BANKED=1` 诊断开关 | **不适用**（依赖 BankedSlabs） | 无 | 0 |
| `fec7f23e7` | STRATA_GDN_SPLIT 下批量窗口 GDN state commit | **不适用 / 已有等价**（ninfer replay fold 已单 launch 批提交） | 无 | 0 |
| `f0a7f4a8f` | 未锁 PLE 表 row `madvise`（Linux） | **不适用（Windows 编掉）**；Windows 对应项在 `009bb3212`，属 PLE/task-1 | 无 | 0 |
| `e24c03943` | Qwen4 core/CUDA 修复合集 | 大部分归 task-1；未认领子项 #[11246]/#11412/#11214/#10833 等均**不适用或低优先** | 无–低 | 0 |
| `009bb3212` | Qwen4 CUDA 默认与修复合集 | SPEC_COST/MTP_2TIER 归 task-3；其余未认领子项（P2P/VMM/A24.8/null-guard 等）**不适用** | 无–低 | 0 |

**总体判断：本任务这 9 项里没有一项能在当前 live 口径下单独带来 decode 或 262K prefill 的显著提升。**
当前 live 的三个主要成本面——WDDM 下 host/KV/expert 迁移与 pin、GDN 预填、MTP/DFlash 解码——正好由
task-1..4 覆盖。本任务里唯一接近「可落地优化」的是 `43a8c2095` 的 *思路*（rk4v4 上的原生 INT8 IMMA
prompt attention），但 Strata 自己都把它放在 opt-in 后面且标注「unmeasured」，且 live KV 是 rk4v4 而非
q4_0，必须先做 profile 与数值门禁再谈。

## 2. 逐项评估

### 2.1 `3a0641e4f` cuda/qsa(q4_lite): FP16-H16 QSA block selection for sm_80+ (#12346)

**Strata 改动（证据）。** 只改两个文件：`engine/src/kernels/cuda/qsa_select.cu` +537、
`engine/src/prefill/prefill.cpp` +13（`git show --stat 3a0641e4f`）。
- 新 kernel `pooled_to_f16_cuda_kernel`（v0.2.47 `qsa_select.cu:11248`，把 `pooled[0..layer_active_max)`
  FP32→FP16 一次）、`block_scores_tc_v2_h16_cuda_kernel`（`:11272`，TCF_QT=64，256 线程，写 `uint16_t`
  FP16 分数）、`block_topk_wide_h16_cuda_kernel`（`:11400`，按 16-bit 分数做加权 top-k、996-bin
  直方图、4-way 私有化、4 CTA/SM）。
- 入口在 `qsa_block_select_lsa` 的 H16 分支（`qsa_select.cu:12170`），前置条件：
  `qsa_select_h16_cuda_enabled()`（`:11703`，`STRATA_QSA_SELECT_H16` 显式开启，`STRATA_EXACT=1` 禁用；
  **不是默认**）且 `scratch != nullptr`；调用点 `prefill.cpp:7800-7808` 还要求
  `!tp_call && !old_sel && cuda_h16_sel && active >= 1024`。
- 性质：对 Strata 自己的 LSA/indexer 管线（`pooled` 键、`steps`、加权块 `R`、`idx_dead`、`sel_batched`）
  做「FP32 pooled 键 → FP16 一次；分数 FP16 存储/读取减半；按 16-bit 分数选块」。头注释自称
  「2x-3x less HBM traffic for QSA selection at 524K depth」。

**ninfer 映射与差距。**
- ninfer 的 QSA indexer 是完全不同的设计：`src/ops/softmax_attention/qsa/indexer_score.cuh` 用 BF16
  query/keys 的 16-bit MMA 直接算分；分数以 FP32 写到 workspace（`indexer_plan.h:65-72`，
  `DType::FP32 {plan.columns, rows}`）；`indexer_select.cuh:54-120` 在 `uint64_t` 精确全序键上做基数
  选择（`score_id_order_key` 定义在 `ops/common/cuda/reduce.cuh:108-120`，把 FP32 位模式保序打包并拼
  块 id），分区/收尾见 `indexer_select.cuh:122-173`；LSA 层次化 coarse→refine 见 `indexer.cpp:123-165`，
  还有 `NINFER_QSA_REFINE_SPLIT=16`、`NINFER_QSA_REFINE_FAST=1`。ninfer **没有** `pooled` FP32 键、
  `steps`、加权块 `R`、`old_sel/tp_call` 这些概念，`qsa_select.cu` 那套 kernel 无法复制。
- `active>=1024` 的触发条件在 ninfer 当前调度下**几何上不可达**：`indexer_plan()`
  （`indexer_plan.h:52-58`）取 `window_tokens = min(tokens, max(1, indexer_window_queries()/batch))`，
  `rows = window_tokens*batch`；`indexer_window_queries()` 上限 256（`:19`），live 配方给 256
  （`controller_recipe.h:598`）。C8（batch=8）时 256/8=32 token/窗口 ×8 = **256 行**；即使 C1 也最多
  256 行，远小于 1024。
- 分数格式变更会动 ninfer 的正确性契约：当前选择是 FP32 全序的精确 top-k（唯一总分序），改成 FP16
  会截断分数并在边界处改变选块；ninfer 文档明确 24-id/PPL 门禁（`qwen4-35b-strata-port-audit.md`
  §133 等）。这不等于不能做，但必须先有质量门禁。

**结论：不适用（现 indexer 管线 / 现窗口大小）。** 有价值的只是「把 FP32 score buffer 换成
16-bit」这一条概念：262K 时 ninfer 一个 indexer 窗口（256 行 × 65536 块）的 FP32 分数约 64 MiB，
若 profile 证明 indexer 在 262K/C8 prefill 里占比可观，可评估 ninfer 原生 16-bit 分数 + 保序 tie-break
的改造，而不是移植 H16 kernel。
- 规模：Strata 550 行；ninfer 原生改造估计 ≥400 行（score kernel 输出类型、top-k 键、workspace 规划、
  ref 路径都要动），且影响选块质量。
- 风险：正确性/质量（分数截断、并列块取舍）；与 WDDM、fp8 无关；rk4v4 无关。`active>=1024` 约束在
  ninfer 不适用（ninfer 窗口只有 256 行）。
- 当前 live 收益：低。indexer 只服务 QSA 选块；262K 流式下 prefill 成本主体是 MoE/host tier/注意力，
  未发现 indexer 是主瓶颈的证据。decode 无收益。
- 优先级：低（P4）。lead 默认项：无（Strata 自己也没有把它放进 `nv_defaults.cpp`；Ada 块里
  `STRATA_QSA_ROWS`/`STRATA_AD102_QSA` 是基线已有项，见 §2.9）。

### 2.2 `43a8c2095` cuda/qsa(q4_lite): INT8 m16n8k32 Tensor Core prompt attention for `--kv q4_0` (#12344)

**Strata 改动（证据）。** 只改 `engine/src/kernels/cuda/qsa_prompt_attn.cu` +343（含 5 行调用钩子）。
- `prompt_attn_i8v3_q4_kernel`（v0.2.47 `qsa_prompt_attn.cu:2362`）：`--kv q4_0`（KV_MODE=4）专用。
  输入是 `block_q4_0` 行（每 32 值一个 36 字节块：FP16 scale + 16 字节 4-bit 码），kernel 把 2 个块
  （9×u32）解包成精确 int8 `[-8,7]` 进 XOR-swizzled smem（17.3 KiB，3+ CTA/SM），Q 与 P 用 **split2**
  量化成两个 int8 分量（16-bit 精度，注释称比 4-bit KV 细 12 bit），QK^T 与 PV 均走
  `mma.sync ... m16n8k32.s8`；PV 按 **每 32 值** 的 V scale 分半处理。常量：HD=256、G=query/kv 头比
  （≤16，行 pad 到 16）、CH2=32、128 线程（文件头 `qsa_prompt_attn.cu:63-71,122-125`）。
- 开关：`q4_i8v3_enabled()`（`:2634-2643`）读 `STRATA_QSA_Q4_I8V3`，`STRATA_EXACT` 禁用，**默认
  false**，注释原文 "opt-in: an unmeasured perf path must leave the default launch<4> untouched"；
  调用在 `:8074-8078`，仅当 `!turing && pools.v_q4 != nullptr`。即上游也没有给出实测收益，且未进
  `nv_defaults.cpp`。

**ninfer 映射与差距（关键）。**
- ninfer 的 QSA 注意力在 `src/ops/softmax_attention/qsa/`：稀疏 GQA 支持
  bf16 / int8-g64 / fp8-e4m3-row256 / nvfp4-g16 / rk 家族（`storage.h:19-27`）；**live 是
  `--kv-dtype rk4v4`**（`qwen4-262k-recipe-host-leg-graph-2026-12-31.md:50`；streamed `qsa_prepare`
  也只接受 BF16 或 `RotatedInt4KeyInt4ValueGroup64`，`prepare.cpp:144-152`）。
- rk4v4 的行布局是 Hadamard 旋转后的 int4 K（每 64 值一个 FP16 scale；每 256 维 128 字节码 + 8 字节
  scale）与原始坐标系的 int4 V，见 `sparse_gqa_cache.cuh:32-40,42-64,66-98`；kernel 里把量化 K/V
  **解包成 f16x8 进 smem**（`sparse_gqa_cache.cuh:130-194`），QK 用 16-bit MMA
  （`sparse_gqa_prefill.cuh:37-56`、`sparse_gqa_kernel.cuh:72-87`），PV 用 `mma_f16`
  （`sparse_gqa_prefill.cuh:88-101`）。整个 QSA 目录没有 `block_q4_0`/`q4_0` KV（grep 无命中），
  也没有 `q4_i8v3` 的数据面。
- Strata kernel 的 **几何** 与 ninfer 兼容（HD=256、G=12≤16；ninfer 的 24 头/2 KV、16/2、12/1 见
  `sparse_gqa.cpp:19-24,72`），但 **数据面/布局** 不同：q4_0 是未旋转的 4-bit 码 + FP16 scale/32 值；
  rk4v4 是旋转域 int4 码 + FP16 scale/64 值，且拼成独立 code/scale 平面（`kSparseRk` 强制 Direct
  路径，`sparse_gqa_launch.cu:136-142`）。因此 **不能复制 q4_0 kernel**；要做的是新写一个 rk4v4 版本的
  INT8 IMMA prompt attention：rk4 码→int8 精确（-8..7）、按 64 维组折叠 scale（4 组，而非 Strata 的
  每 32 值 8 组）、K 在旋转域（Q 在 prepare 阶段已旋转，`sparse_gqa_cache.cuh:196-245`）、V int4
  原始域、Q/P 的 split2 量化，以及在线 softmax 重缩放。
- 还要注意 ninfer 在 streamed rk4v4 的 prefill 小链上已经有一条专门调过的路径：`queries>=256` 走
  R0「单 8.3 KB K/V 共享缓冲」kernel（`sparse_gqa_launch.cu:183-209`；注释记录 ncu 43.15→37.02 ms、
  95k wall 51.4→48.8 s；`qwen4-qsa-sparse-gqa-occupancy-redesign.md:20,54-56,66`）。任何新 INT8
  路径都要和这条 f16 R0 路径比，而不是和旧的多缓冲路径比。

**结论：后续适配（不能照搬）。**
- 规模：约 350–500 行新 kernel（rk4v4 int8 IMMA）+ 分派/校验 + 数值对照测试；可选先只把 **QK** 改
  int8 IMMA、PV 维持 f16（风险更低的第一步）。
- 风险：正确性/数值为主——Q、P 的 int8 split2 量化会改变数值（当前是 f16 解包后 MMA），必须重跑
  PPL/24-id 与长上下文质量门禁；rk4v4 的旋转域与每 64 scale 必须逐一对齐；fp8 路径不受影响；WDDM
  无特殊风险（sm_80+ 指令 Ada 支持）；与 DFlash2/MTP verify 的 KV 读取路径无关。
- 当前 live 收益：仅 QSA 层的 **prompt attention**（prefill）；对 decode 52.5 tok/s、T2 图、MTP k7
  无收益。262K streamed 下大部分 token 走稀疏块，全前缀 arm 只覆盖早期 chunk；上游未给数字，ninfer
  也没有该项占比的实测。综合判断：低个位数 % 的 prefill 上限，且要先证明该 kernel 在 262K 的占比。
- 优先级：中低（P3）。建议先加一个只读 profile 点（不改变默认）确认 QSA prompt attention 在 262K
  prefill 的时间占比，再决定是否投入。lead 默认项：无；若将来落地，学 Strata 放 opt-in 环境变量
  （如 `NINFER_QSA_Q4_I8V3` 等价物），过质量+性能门禁后再谈默认。

### 2.3 `238ad2d52` prefill/ampere_i8(q4_lite): persistent non-Q8_0 W_i8 cache and cached cublasLt layouts (#12345)

**Strata 改动（证据）。** `engine/src/prefill/gemm.cu` +21、`engine/src/prefill/gemm_ampere_i8.cuh`
+205/-62。
- 新增 `WCacheKey{ptr, ggml_type, N, K}` / `State::wcache`（v0.2.47 `gemm_ampere_i8.cuh:374-...`）：
  在 `run_i8_slice` 首次量化整块权重（`k_off==0 && k_len==K_tot`）后，把 `w_i8`/`w_sc` 持久化到独立
  `cudaMalloc` 缓冲（`:457-486,664`）；预算 `STRATA_AMPERE_I8_WCACHE_MIB` 默认 512 MiB，另加
  256 MiB free-VRAM 门槛，失败即封存（`:441-455` 等）。仅对非 Q8_0 权重、仅 `STRATA_Q4_LITE` 的
  `ampere_i8` Int8/Hybrid 稠密模式生效（`gemm.cu:2559` 的 `lookup_wcache` 分支）。
- 把每次 `cublasLtMatmul` 都创建/销毁的 `desc/lA/lB/lC` 缓存进 `CachedAlgo`（`:583-628`）。
- 另把 `Q4_LITE` 下 X_i8 复用上限从 64 MiB 提到 96 MiB（`:664-670` 附近）。

**ninfer 映射与差距。**
- ninfer **不使用 cublasLt**：`src` 中只有 `cublasGemmEx`（`ops/linear/ggml/ggml_linear.cu:17,342-346,
  1167-1213`，`NINFER_LINEAR_CUBLAS=1` 才走的 BF16 反量化 + cuBLAS 支路，默认关）与 loop adapter 的
  FP32 `cublasSgemm`（`ops/loop/loop_adapter.cu:6,1666-1687`，`n_tok>=8` 的 LoRA/CrossPassMixer 预填）。
  `cublasLt` 在 ninfer `src/` 零命中；`ampere_i8` 这套 int8 dense GEMM 也不存在。
- ninfer 的稠密 prefill 走自研 kernel：Q4 rowsplit MMA（`ops/linear/q4/q4_rowsplit_gemm_mma.cu`）、
  W4A8 int8 `mma.sync.m16n8k32`（`ops/w4a8/w4a8_gemm.cu:29-35`）。W4A8 的工作区明确是 **每次调用
  瞬态**（`w4a8_gemm.cu:960-963`「every buffer it needs is transient ... caller's WorkspaceArena」），
  q5→int8 的 `w_i8` 每次调用重新 `dequant_q5_i8` 到 workspace（`:1007-1024`）。没有按权重指针缓存
  `W_i8` 的机制，也没有对应的 cublasLt 描述符/layout 可缓存（cuBLAS handle 已是函数静态，
  `ggml_linear.cu:421-430`）。
- 概念上能对接的只有 W4A8/W4A16 稠密路径：把 `dequant_q5_i8` 的结果按权重指针持久化（需带 VRAM 预算
  与释放钩子）。但 `W_i8` 是 1 字节/权重，相对 Q5_G64 的 packed 4-bit 码（~0.5 B/权重 + 高字节）
  约 **2 倍 VRAM**；在 24 GB/262K/C8 + 专家池 + host tier 的 WDDM 场景下这是逆着预算走的。收益仅是
  省掉稠密投影每次调用的权重解码；262K prefill 的成本主体是 MoE/host tier 与 QSA/GDN，稠密投影占比
  小。

**结论：不适用（按原提交）；「持久 W_i8」概念仅可留作 W4A8 微优化。**
- 规模：Strata +205 行；ninfer 概念适配约 150–250 行（cache key 生命周期、VRAM 预算/预留、释放）。
- 风险：WDDM/VRAM 预算（2× 权重常驻；需在 `NINFER_MIN_FREE_AFTER_MIB`/池预算之外留余量，否则挤占
  专家池或触发 WDDM 换页）；数值不变（同一 dequant 结果复用）；与 fp8/rk4v4 无关。
- 当前 live 收益：很低；profile 未显示 `dequant_q5_i8` 是热点。优先级低（P4）。lead 默认项：无。

### 2.4 `c2dd6efdb` core(q4_lite): STRATA_Q4_LITE-gated VmmUnified and non-VMM BankedSlabs elastic ExpertCache

**Strata 改动（证据）。** 13 个文件 +935（含 `engine/sycl/` 的镜像实现，CUDA 主体约一半）：
- `expert_cache.hpp`：`ArenaMode{Contiguous,SegmentedLegacy,VmmUnified,BankedSlabs}`、
  `segmented()/banked()/vmm_unified()/device_slot_offsets()/layout_epoch()` 等
  （v0.2.47 `expert_cache.hpp:145-151,299`）。
- `expert_cache.cpp`：`should_use_banked_slabs()`（`:536-548`，HIP 恒真、CUDA 仅 `!vmm_available()`）、
  `open_vmm_unified()`（`:551-570`，单个 VmmRange reserve + map chunks，`vmm_shrunk_` 追踪）、
  `open_banked()`（`:597-...`，独立 `cudaMalloc` slab，逐槽 `slot_slab_/slot_in_slab_/dev_off_`）、
  `refresh_banked_dev_offsets()`、`slots_after_shrink()` 两模式分支。
- 消费者：`verify.cpp:6052` `refresh_slot_offsets()`（重新上传 device slot_off 并失效捕获图）、
  `generate.cpp` 多处 `device_slot_offsets()`/`cache_slot_off` 改用间接表、banked 时关闭 prefill
  borrow/loan 与 WWS、`prefill.cpp` 关闭借用路径、`kv_auto_spill.hpp`/`kve3_auto.hpp` 放宽
  `vram_elastic` 限制等。
- `4eb9306ab` 只给 `should_use_banked_slabs()` 加了 3 行 `STRATA_EXPERT_CACHE_BANKED` 诊断覆盖。

**ninfer 现状与映射（核心结论：已有等价能力）。**
- ninfer `src/core/vmm_pool.h:10-20` 的 `VmmPool` 正是「虚拟地址范围只 reserve 一次、物理段按固定
  段大小从顶部分配/归还、已有偏移永久有效」；并明确记录 **Windows 11 / WDDM / sm_89 上 release 能
  把精确字节还给驱动、`cudaMemGetInfo` 重新可见**（`:15-16`）。`release()`/`acquire()` 整段从顶部
  归还/补回（`:43-49`），另有 `map_segment/unmap_segment` 稀疏控制（`:51-58`），映射的前缀语义
  （`:72-74`）让 `base_ + slot_offset` 始终有效，**不需要** BankedSlabs 的 device 间接偏移表。
- `ExpertCache` 用 `capacity_limit_bytes` 做 reserve 上限、只映射 live 容量，`resize()` 增长时由
  VmmPool `acquire()` 补段（`src/core/expert_cache.cpp:2102-2127`；`vmm_pool.h:23-27` 也解释了为何
  不能把整个上限一次 map）。即 Strata 的 `VmmUnified` 语义在 ninfer 已存在，且更通用（段可稀疏）。
- `BankedSlabs` 只在 VMM 不可用时启用（CUDA 下 `!vmm_available()`；HIP 恒用）。ninfer 目标
  Win11 + CUDA 13.x + sm_89 的 VMM 可用性已被 VmmPool 实测确认，**当前没有需要 BankedSlabs 的场景**。
- 真要做 BankedSlabs，代价是全局性的：所有在设备侧按「基址+偏移」寻址 expert 槽的消费者（verify 的
  `slot_off`/graph、host-leg `drive.cache_slot_off`、MoE kernel 的 group/offset 表）都要改成读间接表，
  并在每次 shrink/grow 后刷新 + 让已捕获图失效（Strata `verify.cpp:6052`、`generate.cpp` 的
  `refresh_slot_offsets`）。ninfer 的 T2 捕获图当前依赖 VMM 定址不变；换成 BankedSlabs 反而引入图
  失效/重捕获风险。

**结论：不适用 / 已有等价（VmmUnified ≈ VmmPool；BankedSlabs 无目标场景）。**
- 规模：Strata +935（含 SYCL）；ninfer 增量 0。若未来出现「VMM 不可用」的目标，移植约 300–500 行且
  触及所有设备槽寻址与图刷新，属高风险大改。
- 风险（若移植）：正确性（间接偏移表与捕获图不一致即错址）、WDDM（VMM 不可用才需要，恰恰是风险
  最高处）、显存抖动；与 fp8/rk4v4 无关。
- 当前 live 收益：0（现有 VmmPool 已经能在 WDDM 下做弹性增长/收缩，且偏移稳定有利于 T2 图）。
- 优先级：无。lead 默认项：无。

### 2.5 `4eb9306ab` core(q4_lite): allow STRATA_EXPERT_CACHE_BANKED=1 diagnostic verification of non-VMM BankedSlabs

**Strata 改动（证据）。** 只改 `engine/src/core/expert_cache.cpp` +3：在 `should_use_banked_slabs()`
开头加 `STRATA_EXPERT_CACHE_BANKED` 非零即强制 BankedSlabs（v0.2.47 `expert_cache.cpp:536-539`；
`git show 4eb9306ab`）。

**ninfer 映射与结论。** 该开关只对 `c2dd6efdb` 新增的 BankedSlabs 竞技场有意义；ninfer 没有
BankedSlabs（§2.4），也没有非 VMM 的弹性专家池分支，因此**不适用**。
- 规模：Strata 3 行；ninfer 增量 0。风险：无。当前 live 收益：0。优先级：无。lead 默认项：无。

### 2.6 `fec7f23e7` decode: batch window GDN state commit under STRATA_GDN_SPLIT=1 (#12091)

**Strata 改动（证据）。** `verify_kernels.cu` +8/-1、`gdn_parity.cpp` +11/-1。
- `gdn_commit_layers()`（v0.2.47 `verify_kernels.cu:2323-2351`）原本在 `STRATA_GDN_SPLIT=1` 时退回
  per-layer commit；本提交在 `STRATA_Q4_LITE` 下让 `per_layer` 不再看 `STRATA_GDN_SPLIT`，只保留
  `STRATA_GDN_COMMIT_SPLIT=0` / `STRATA_DBG_GDN=1` 的调试退化，从而 batch 窗口统一走
  `gdn_conv_commit_layers_kernel` + `gdn_step_commit_layers_kernel`（一次两 launch 覆盖所有层和
  `n_keep` 行）。parity 工具把「未 launch」改成需要显式请求才算失败，并声明与 per-layer 逐位一致。

**ninfer 映射（已覆盖同类目标）。**
- ninfer 的 verify/spec 窗口状态提交是 `GdnReplayFoldPlan::execute(rows, active_batch, active_passes, stream)`
  （`src/ops/linear_attention/gated_delta_net/replay.cpp:420-438`）→ `launch_replay_fold()`
  （`recurrent.cu:236-273`）→ **单个** `recurrent_fold_kernel`，grid 的第二维是
  `active_batch*layers + active_batch*(active_passes-1)*popcount(extra_layer_mask)`
  （`recurrent.cu:129-168`）。即「窗口内所有行、所有层、所有 loop pass」的 state commit 已经在一次
  kernel launch 里完成，不存在 Strata 那种「per-layer commit 才是默认」的问题。
- spec verify 绑定 `GdnStateAction::RecordForReplay`（`program/speculative/target_verification.cpp:24-32`，
  `execution/text.cpp` 多处），`kMaximumRows=8`（`replay.cpp:22`）覆盖 MTP k7/verify 窗口；loop T1/T2
  的 `active_passes` 也在同一 fold 中（`validate_fold_rows`，`replay.cpp:343-387`）。

**结论：不适用 / 已有等价实现（ninfer 的窗口 GDN state commit 已是批量单 launch）。**
- 规模：Strata 17 行；ninfer 增量 0。
- 风险：无新增。收益：0（ninfer 已经不在默认路径付 per-layer commit 的代价；也没有可切换的默认）。
- 优先级：无。lead 默认项：无。若只想要 Strata 的测试覆盖，可在 ninfer 的 GDN replay/fold 单测里
  加一条「多行多 pass 一次 fold 与逐层逐行逐位一致」的断言（可选，纯测试，不属本任务写权限）。

### 2.7 `f0a7f4a8f` ple(q4_lite): send row madvise hints for unlocked table in decode windows (#11078)

**Strata 改动（证据）。** `engine/src/kernels/ngram.cpp` +24、`engine/src/ngram/ple_reader_test.cpp`
+9/-1。新增 `hint_row_pages()`（v0.2.47 `ngram.cpp:76-85`）对未锁表的行页做
`madvise(MADV_WILLNEED)`，在 `prefetch_rows`（`:748`）与 `gather_batch`（`:1154`）调用；三处都包在
`#if !defined(_WIN32) && defined(STRATA_Q4_LITE)`（`:71-85,746,1153`）。**Windows 上整段编掉**，
Windows 零行为变化（Windows 的等价物 `PrefetchVirtualMemory` 在 `009bb3212` 的 A24.3 里，见 §2.9）。

**ninfer 映射（I/O 模型不同）。**
- ninfer 的 PLE 表由 `PleTableSource`/`RowReader` 服务（`models/common/text_arch/ple/`）：表位于
  artifact 的映射里；**prefill** 窗口用 `PagePrefetch` 提前触发页（`page_prefetch.h:30-43`，
  `row_reader.cpp:279-287`）；**decode 窗口（16–32 行）刻意留在 ReadQueue 上**（`row_reader.cpp:281-283`
  「a decode window (16-32 rows) keeps the queue, where its 33 pages already are the cheap path」），
  每条为显式 I/O 而非映射缺页；live recipe `NINFER_PLE_PREFETCH=0`（`controller_recipe.h:590`）即
  全走队列。ninfer `src/` 中没有 `madvise`/`PrefetchVirtualMemory` 用于 PLE（映射/预取 API 只出现在
  `artifact/file_io.*`、`expert_cache.cpp`、`host_expert_residency.h`、`kv_stream_host_tier.cpp`、
  `model_instance.cpp` 等其他用途）。
- Strata 修的病是「未锁表 + decode 窗口串行 demand major fault（5 token=80 行，68% evicted，NVMe
  14 ms；hint 后 0.5 ms）」；ninfer 的 decode 窗口不走 demand fault，而用队列批量预读（注释记录
  depth 128 约 2.3 us/页，见 `page_prefetch.h:70-72`）。所以同一个痛点在 ninfer 不存在；ninfer 若
  要把 PLE decode I/O 再压低，该调的是队列深度/行缓存（`NINFER_PLE_*`），不是 madvise。

**结论：不适用（Windows 编译掉 + ninfer PLE 不是 mmap demand-fault 模型）。**
- 规模：Strata 32 行；ninfer 增量 0。风险：无。收益：0。优先级：无。
- 去重：Windows PLE 行预取的 Strata 对应物（`009bb3212` ngram.cpp A24.3：`faulted=locked` +
  `PrefetchVirtualMemory`）属于 PLE，已在 task-1（wddm-pin）范围；本文不重复计。

### 2.8 `e24c03943` Qwen4 core/CUDA fixes, Q4-74 RC regression fix, NVIDIA ViT FlashAttention (#7899)

37 文件 +1707/-304，是一个 lane 合集。**归 task-1（wddm-pin）的子项**（不展开，只列去重）：
`pin_by_need_cap.hpp`（Windows auto pin ceiling、`skip_pin`、`count_ranges_to_release_on_refusal`）、
`pinned.cu`（`sliced_pin_limit` 加 Windows commit ceiling；driver 拒绝后释放最后 2 GiB）、
`layer.cpp`（KV streaming lazy pin 失败→eager full pin 重试→非流式 KV 回退、诊断）、
`kv_auto_spill.hpp`（host KV pin ceiling 与统一 expert-arena 规则 #10908/#11275）、
`conversation_memory/spill`（未锁 PLE RAM 记账、SSD spill 准入）、
`generate.cpp` 的 WDDM reserve floor 警告与 `SetErrorMode`、`share_rules.hpp` 的
`kShareRamMargin` 3→1.5 GiB 与多 GPU `clamped_stage_slots`（N/A：ninfer 单卡）、`gemm.cu` 的
`set_vram_reserve_bytes` 传播等。这些都与本任务无关或已由 task-1 覆盖；`expert_source.cpp` 的
drop-behind 是 `#if defined(__linux__)` 专属（Windows 编掉），N/A。

**未被 task-1..4 认领、需要单独结论的子项：**

1. **#11246 fused Q4_K/Q5_K + Q4_K down（MoE prefill）** —— `engine/src/prefill/moe_fused_iq.cu` 在
   `STRATA_Q4_LITE` 下允许 `(Q4_K|Q5_K|IQ4_XS|IQ3_S)` gate/up 配 Q4_K down 走原生 fused tensor-core
   路径（v0.2.47 `moe_fused_iq.cu:138-141,2976-2985,4645,5077-5088`；本提交在这些文件只加/改 13 行，
   因为 kernel 家族早已存在）。
   - ninfer：K-quant MoE prefill 是自研的另一条线（`src/ops/moe/ggml/ggml_grouped_prefill.cu`，
     `NINFER_GGML_GROUPED_MMA16=1` 默认走 f16 tensor-core gate/up+down；见 `model_instance.cpp` 的
     `set_env_default("NINFER_GGML_GROUPED_MMA16","1")` 附近注释，文件正被 task-1 改动）。ninfer 已有
     一个「packed-code K-quant TC gate/up」原型 `NINFER_GGML_GROUPED_KQ_MMA`（默认关，
     `ggml_grouped_prefill.cu:1794-1799`），并有实测记录：**明显更慢**（pp4096 4,442–4,455，对比同窗口
     基线 7,039–7,070；`docs/maintainer/qwen4-35b-strata-port-audit.md` §218.2 第 8316 行；§181.3
     第 6486-6508 行记录原型负结果，虽然数值逐位一致）。ninfer **没有** KQ down 的 fused 路径。
   - 结论：**后续适配、低优先（不推荐现在做）**。Strata 的 fused-KQ kernel 家族与 ninfer 的 grouped
     prefill 结构/权重布局不同，不是 13 行可迁移项；照搬需要新 kernel（数百到上千行）且 ninfer 同
     路线先验为负。若要做，更合理的 ninfer 原生动作是「给现有 grouped mma16/KQ 路径补 Q4_K down」，
     并先证明 262K prefill 里 MoE down 占比。风险：prefill 数值口径（f16 算术）与性能回退。
     当前 live 收益：低（262K 下 MoE prefill 不是唯一大头，QSA/host tier 也占）。lead 默认项：无。
2. **#11412 Q4S complete-profile sized slots** —— `include/strata/core/auto_cache.hpp:63`
   `auto_cache_complete_profile()`；`generate.cpp` 在 `q4s_layout()` 且 profile 不完整时不用 profile
   定价（v0.2.47 `generate.cpp:13170` 一带）。ninfer 没有 Q4S（每专家可变 blob），专家统一是每 bank
   「one 2D parent per expert」的定长 entry（`src/core/expert_cache.h:49-66`、`expert_cache.cpp`
   `describe_expert_cache`）。**不适用**，规模 0。
3. **#11214 deferred packed Q6_K output head / draft head copy（A13 / Q4-46）** ——
   `native_head.cpp:455` `materialize_packed_decode()`（仅当全部专家驻留且 free VRAM 满足 reserve 才
   物化约 398 MiB 的 packed 副本）、`mtp.cpp`/`generate.cpp:12330` 的 `defer_packed` 与定价、`dflash2.cpp`
   的 `vram_` 记账。前提是 `STRATA_Q6_PACKED=1` 与 `native_q6_k_pack` 的 Q6_K 行 packed 副本。
   - ninfer：没有 native Q6_K packed head/copy（`src` 中无 `native_q6_k_pack`/`STRATA_Q6_PACKED`；head
     直接走 GGML 编码的 linear/embedding 路径）。**不适用**，规模 0。若未来 ninfer 为 Q6_K head 加
     packed 副本，这条「只在全专家驻留且留足 reserve 时物化」的策略值得借鉴（VRAM 友好）。
4. **#10833 把 `--vram-reserve-mib` 传给 prefill 权重缓存（W8A8/MXFP8/W16）** ——
   `include/strata/prefill/gemm.hpp` 新增 `set_vram_reserve_bytes`，`gemm.cu` 多处用
   `max(w16_reserve_, vram_reserve_bytes())` 等（v0.2.47 `gemm.cu:1829-...`）。ninfer 没有这些
   持久 prefill 权重缓存：W4A8 scratch 瞬态（`w4a8_gemm.cu:960-963`），cuBLAS BF16 shadow 每调用
   分配（`ggml_linear.cu:1170-1173`），专家池/主机层预算另有体系。**不适用**，规模 0。
5. **Strata program/Windows 管线杂项**：#9403 CPU-share 预填 chunk 定价、#9281 owned-prefill
   精确回退、#10810 zero-slot 日志、#9263 WDDM reserve floor 警告、#8286 `SetErrorMode`。都是 Strata
   自有 prefill 借用/自有缓冲规划或 Windows 启动体验；ninfer 的 prefill 规划在
   `controller_recipe.h` / 引擎侧，没有 owned-prefill borrow 模型。**不适用**；其中 #9263 的 WDDM
   部分与 task-1 重叠。
6. **架构专属项**：#11801 V100/RTX20 FP16 prompt 复用、#9116 sm_75 默认、#11750 sm_75
   `STRATA_HC_SOA128`、#7899 NVIDIA ViT FlashAttention（vision）。sm_75/vision，**sm_89 不适用/
   不在范围**（`nv_defaults.cpp` 的 `STRATA_Q4_OPT` sm_75 块仅 `#ifdef STRATA_Q4_OPT`）。
7. **#11050 未锁 PLE RAM 记账**：PLE → task-1（wddm-pin）。

### 2.9 `009bb3212` qwen4(cuda): close D2 defaults, A24 fixes, Task 22 v2 tables, Ada R2/S4.5, #11669/#11321/#10908, and N2.3

30 文件 +1352/-186，同样是合集。

**归其他 task 的子项（去重）：**
- `nv_defaults.cpp:219-220`（Ada 块）新增 `STRATA_SPEC_COST=1`、`STRATA_MTP_2TIER_VOCAB=1`；
  Ampere/sm_120 块也有 SPEC_COST（`:161,334`）→ **task-3（ada-mtp）**。注意 `nv_defaults.cpp` 的
  Ada 块里 `STRATA_QSA_ROWS=1`（`:195`）、`STRATA_AD102_QSA=1`（`:215`）在 **基线 715c2c3b1 就已有**，
  不是本区间新增；`3a0641e4f`/`43a8c2095` 也都没有进 `nv_defaults.cpp`。
- `dflash2.hpp/.cpp`（`ImageKey`、`prefix_lcp_with_images`、`cur_.imgs` 等，+#10884 多模态前缀区分）
  → DFlash2；Tree-16 本体在 `b2f155e9c`/`d539b6847`，属 **task-4（dflash-tree）**。若 vision+DFlash2
  的图片前缀命中也在 task-4 范围外，建议 lead 另开小项给 dflash-tree（纯文本 262K 场景无影响）。
- `pin_by_need_cap.hpp`（#11321 Windows ≤36 GiB 切片 pin 上限、ByNeed range 数量上限）、`pinned.cu`、
  `kv_auto_spill.hpp`（4-tier spill 感知 RAM 上限）→ host pin/WDDM/KV，**task-1（wddm-pin）**；
  `ngram.cpp` 的 A24.3 PLE（`faulted=locked` + Windows `PrefetchVirtualMemory`）→ PLE，**task-1**，
  与 `f0a7f4a8f` 同源，见 §2.7。

**未被认领、需单独结论的子项：**

1. **#11669 P2P 安全判定（`p2p_safe.hpp:94-118,145-...`、`verify.cpp:1214+`、`prefill.cpp` 的 peer
   路径）**：Pascal sm_61 非原子 PCIe P2P、strict IOMMU、多 GPU 场景禁用直连 P2P。ninfer 目标为
   **单卡 RTX 4090**（无 NVLink 对等设备），没有 `cudaMemcpyPeerAsync`/peer 路径。**不适用**，规模 0。
2. **#11669 多 GPU VMM（`vmm.cpp:78-110` `probe_dev` 按设备缓存 `DevVmm`、`vmm.hpp` 的 `device()`
   归属）**：ninfer 的 VmmPool 已记录 `device_ordinal_`（`vmm_pool.h:78`）并在单卡上使用；
   多设备归属与 `cudaSetDevice` 切换不在当前目标内。**不适用**，规模 0（若未来多卡，价值中等）。
3. **A24.8 #11074 借用 KV staging 按 prompt 终点 sizing（`kv_stage_cells`）**：`prefill.cpp:2143,
   2248-2263`、`generate.cpp:18419-18427`、`prefill.hpp` 的 `relayout/bytes_needed/kv_stage_cells`。
   只在 Strata 的 **borrowed** prefill stage（`PreStage` 从 expert cache 借缓冲）且 streamed-KV 时，
   把 KV staging 从 `max_context` 缩到 prompt 终点（128K 省 132 MiB、1M 省约 1 GiB）。ninfer：
   prefill 没有这种「按 q0.n_pages 借一整段 KV staging」的结构；QSA 真 KV 在 `KvStreamHostTier`
   （GPU 只有 stream slots，数量由 `NINFER_QSA_STREAM_SLOTS`/recipe 控制，`controller_recipe.h:194-200,
   311-321`）。**不适用**（概念仅在 ninfer 将来给 GPU 侧分配整段 max_context KV stage 时才相关）。
4. **S4.5 批处理 MTP 自动开启（`generate.cpp:11021`）**：solo-GPU、2 chats（≥14 GiB）或 2..4 chats
   （≥22 GiB）时自动启用 per-chat MTP draft，≥8 chats 关闭，避开 DFlash2 与 0.2.26 默认；Strata
   记录 2 chats 下 A4000 +16.2%/RTX 4090 +31.5%、4 chats 4090 +12.2%，逐位一致。这是 **MTP/serve
   批量默认**，与 task-3（ada-mtp）职责重叠（不在其列出的 SPEC_COST/MTP_2TIER 两项里），建议 lead
   直接转给 ada-mtp 判断是否纳入 C4（C8 本身在 S4.5 范围外：`o.batch<=4`）；本文不重复评估其实现。
5. **A24.1 #8706 decode null-expert guard（`iq_kernels.cu:85,2666...` 的 `iq_record_null_expert()`/
   `iq_zero_*`、`i8_expert.cuh`、`native_grouped_parity.cpp` 测试）**：decode grouped kernel 遇到
   `grp_ptr[g]==0` 时记录并清零该组输出，避免 GPU IMA。ninfer 的 MoE 在 host 侧就按「存在性」组 job：
   `ffn.cpp:1763` 注释「slots expert->slot, -1 absent」，有 masked 路由路径；设备侧
   `groupwise_int/expert.cuh:87-104` 的 `resolve()` 从 ring/host/pool 三腿取到有效基址，缺席专家由
   `kAbsentSlot` 表/掩码排除，不会把 `grp_ptr=0` 交给解引用。**不适用**（当前无此失效模式）；若未来
   出现「把缺席专家也塞进 grouped kernel」的路径，再移植清零守卫（约 50–100 行 + parity 测试），
   优先级低。
6. **sm_120/sm_90/Volta 内核与表**：`moe_sh9_q4.cuh`、`moe_tc_kq_w64.cuh`、`qwen4_sm120_ops.cu`、
   `nib_gu_proto.cuh`、`i8h_volta.cuh` 等改动面向 sm_120/sm_90/Volta（Task 22 v2、
   N2.3、HC AoS 等）。**sm_89 不适用**；`gr_parity.cpp`/`native_grouped_parity.cpp` 是对应 parity
   测试，无需移植。
7. **#10908 等 KV spill 上限**：见 `kv_auto_spill.hpp`，归 task-1。

## 3. 与 task-1..4 的去重（给 lead）

| 提交 / 子项 | 归属 | 说明 |
|---|---|---|
| `e24c03943` 的 pin_by_need_cap / pinned.cu / layer.cpp / kv_auto_spill / conversation_memory+spill（未锁 PLE RAM 记账） / generate WDDM 警告 | task-1 (wddm-pin) | host KV pin、Windows commit/pin ceiling、2 GiB 拒绝回退、PLE/SSD spill |
| `009bb3212` 的 pin_by_need_cap #11321 / pinned.cu / kv_auto_spill #10908 / ngram.cpp A24.3 PLE | 建议 task-1 | host pin 上限与 Windows PLE 行预取（`PrefetchVirtualMemory`），与 `f0a7f4a8f` 同源；task-1 描述未逐字列出，请 lead 确认归口 |
| `009bb3212` 的 nv_defaults SPEC_COST / MTP_2TIER_VOCAB（Ada） | task-3 (ada-mtp) | 本提交只在 Ada 块加这两项；QSA 默认项是基线已有 |
| `009bb3212` 的 dflash2.hpp/.cpp（ImageKey 前缀 #10884） | task-4 (dflash-tree) 参考 | 与 Tree-16 是否同批由 lead 定；纯文本 262K 不受影响 |
| `009bb3212` 的 S4.5 批处理 MTP 自动开启（2–4 chats） | 建议转 task-3 | MTP 批量默认，不在 task-3 明列范围；C8 本身不触发 |
| `e24c03943` 的 sm_75 默认/FP16 prompt 复用/HC_SOA128/ViT FA、expert_source.cpp Linux drop-behind | 无（不适用） | sm_75/vision/Linux-only，sm_89 Windows 不做 |
| `e24c03943` 的 share_rules `clamped_stage_slots`、generate CPU-share 预填 | 无（不适用） | 多 GPU / Strata 自有 prefill borrow |
| `e24c03943` 的 #11246 fused KQ MoE、#11412 Q4S profile、#11214 packed head、#10833 reserve 传播 | 无（本文评估） | 结论见 §2.8：不适用或低优先（#11246 先验为负） |
| `238ad2d52`、`c2dd6efdb`、`4eb9306ab`、`fec7f23e7`、`f0a7f4a8f`、`3a0641e4f`、`43a8c2095` | 无（本文评估） | 结论见 §2.1–§2.7 |

## 4. Top 5 next ports（按当前 live 收益/风险排序）

1. **（task-1，已在做）Strata WDDM pinned-complement 与 host KV / Windows pin 上限** —— `67c2a95ce`（WDDM 下只
   封顶 CUDA-pinned complement 前缀）+ `e24c03943` 的 Q4-74/Q4-06 + `009bb3212` #11321。直接对应 live
   的 WDDM 内存/提交压力，是 C8/262K 与 host-leg 能否稳定的首要项；本任务评估的 §2.4/§2.8 确认它与
    ninfer 的 VMM/弹性专家池不冲突。
2. **（task-2，已在做）Ada GDN_TC/CONVL2 与预填默认** —— `2456fee3d`（Windows CUDA ≥64 SM 的 Ada/sm_89 默认
   `STRATA_GDN_TC=1`、`STRATA_GDN_CONVL2=2`、R1/R3/R4/R5 默认与 fused pairs）+ `afc468308`（Q8 HC ssp4
   逐位）。对应 262K 预填的主计算面。
3. **（task-3，已在做）Ada SPEC_COST 与 MTP 2-tier draft vocab** —— `009bb3212` 的 `STRATA_SPEC_COST=1`、
   `STRATA_MTP_2TIER_VOCAB=1`（+ `9ca896b78` 的 sampler/VHEAD 可移植部分）。对应 decode 52.5 tok/s 与
   MTP k7 解码路径。
4. **（task-4，已在做）DFlash2 Tree-16** —— `b2f155e9c` 校准 Tree-16 选择器 + GPU exp-race tree verify，及
   `d539b6847` 的 sm_86/sm_89 ≥20 GB 默认开启。对应 DFlash2 验证吞吐。
5. **（未认领，唯一值得排期的条件项）`43a8c2095` 的 rk4v4 原生 INT8 IMMA prompt attention 适配** ——
   不照搬 q4_0 kernel；先用只读 profile 确认 QSA prompt attention 在 262K prefill 的占比，再决定是否
   写 rk4v4 版（约 350–500 行）。它只影响 prefill，不影响 decode/T2 图，风险在数值门禁，收益是低
   个位数 % 级上限；排在 task-1..4 之后。

**本任务范围内的其余候选（均低于上面第 5 项，不建议现在排期）：**
`3a0641e4f` 的 FP16 分数缓冲概念（需先放大 indexer 窗口或证明 indexer 热点）→ `238ad2d52` 的持久
`W_i8` 概念（仅 W4A8，2× 权重的 VRAM 代价）→ `e24c03943` #11246（ninfer 同类原型已实测更慢）→
`009bb3212` A24.8（无 Strata 式 KV staging 借用）。`c2dd6efdb`/`4eb9306ab`/`fec7f23e7`/`f0a7f4a8f`
是「已有等价 / 不适用」，无需工作量。

## 5. 给 lead 的默认项与门禁建议

- **本任务没有需要 lead 加入 `controller_recipe.h` 的默认开关**：两个 QSA kernel 提交
  （`3a0641e4f`、`43a8c2095`）在 Strata 本身都是 opt-in（`STRATA_QSA_SELECT_H16` / `STRATA_QSA_Q4_I8V3`，
  `STRATA_EXACT` 禁用），且都不在 `nv_defaults.cpp`；Ada 的 QSA 默认（`STRATA_QSA_ROWS`/
  `STRATA_AD102_QSA`）在 v0.2.40 基线已存在。
- 若未来推进 §4 第 5 项：先做只读 profile（QSA prompt attention 在 262K/C1、C4、C8 的时间占比），
  只保留 rk4v4（live）路径；落地时用 opt-in 环境变量起步，门禁至少覆盖：PPL、24-id/确定性对照、
  262K 长上下文质量、C1/C4/C8 prefill 与 decode 不回归（decode 应完全不受影响）、以及 QSA 选块质量
  （若动 score 精度）。数值风险高于性能风险。
- 其余项的结论是「不移植」：`c2dd6efdb`/`4eb9306ab` 的弹性语义已被 ninfer `VmmPool` 覆盖且其
  BankedSlabs 是「VMM 不可用」分支（当前 Win11/WDDM 不属于此）；`fec7f23e7` 的批量 GDN commit 在
  ninfer `GdnReplayFoldPlan` 已是默认形态；`f0a7f4a8f` 在 Windows 编掉、Windows 对应物在 PLE
  （task-1）；`238ad2d52` 依赖 cublasLt/int8 dense，ninfer 无此路径。
- 去重提醒：`009bb3212` 的 #11321 host pin 与 A24.3 PLE 行预取建议并入 task-1；S4.5 与 dflash2
  ImageKey 前缀分别转 task-3/task-4 判断，避免重复实现。

## 6. 限制与未覆盖

- 未运行构建/单测/GPU，未改任何源码；收益与工作量是基于代码阅读与既有文档的估算。
- 未对本任务各项做新 profile：`43a8c2095` 与 `3a0641e4f` 的 ninfer 侧实际收益要由 QSA attention /
  indexer 的 262K profile 决定。
- ninfer 工作树有 task-1..4 的并发改动：`model_instance.cpp`、`host_expert_residency.h`、
  `host_arena_budget.h`、`src/ops/dflash2/**`、`gated_delta_net/chunked/prepare.cu` 的行号/内容可能
  变化；本文对其只做语义引用，未把行号作为唯一证据。
- e24c03943/009bb3212 是合集，本文只深入了未认领子项并给已认领项列出去重清单；task-1..4 已覆盖项
  的细节以对应队友的文档为准。
