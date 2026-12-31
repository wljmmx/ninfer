# Strata 提交逐条审计 — chunk-1（seq 0001–0109）

- 任务：`task-11`，只读审计 Strata v0.2.40（`715c2c3b1`）→ v0.2.47（`03bfd7fa6`）区间第 1 段。
- ninfer 仓库：`H:\TeleAgentWorks\ninfer-4090-port\ninfer`，HEAD `b5ff43ab7`。审计期间工作树有 task-6..10 的未提交源码改动；本任务未改源码/build-win/release/live，未构建、未跑 GPU、未提交 commit，仅新增本文件。
- 输入：`H:\TeleAgentWorks\ninfer-4090-port\ninfer\.temp\strata-audit\chunk-1.tsv`，109 个提交（seq 0001–0109）。已核对分段与
  `git -C H:\TeleAgentWorks\.temp\strata-official rev-list --reverse 715c2c3b1..03bfd7fa6` 完全一致（全区间 866 个提交；本 chunk 为第 1–109 项，无 mismatch）。
- 方法：对 109 个提交逐个执行 `git show --stat --format=fuller <hash>` 并读完整 changed-file 列表；对可能触及 Qwen4/CUDA/Windows/WDDM/MoE/GDN/QSA/spec/MTP/DFlash/expert/KV/quant/prefill/engine core 的提交再看定向 diff，并对照 ninfer 当前实现（`HEAD` 与 task-6..10 的工作树）和 task-6..10 范围。
- 判定口径：`PORT` = 可直接落地；`CANDIDATE` = 需要适配/新实现或低优先；`ALREADY COVERED` = ninfer 已有等价实现或已被现有任务覆盖；`NOT APPLICABLE` = 实际路径不在 ninfer（其它引擎/平台/前端/工具、Strata 独有规划层，或硬件/格式明确不适用）。
- 计数：**PORT 0；CANDIDATE 23；ALREADY COVERED 0；NOT APPLICABLE 86；合计 109 行**。
- 说明：本 chunk 恰好是 glimmer 分支先合入前的一大段（0001–0087 里大量 glimmer）加 v0.2.40 基线提交；真正可能影响 ninfer Qwen4/CUDA 的提交集中在 0032–0102。下面“新增高/中价值候选”只列 task-6..10（Tree16 T16-B、WDDM follow-up、MTP V2、QSA prompt、S4.5 batch-MTP）**之外**的项。

## 结论摘要

**本 chunk 没有可直接 `PORT` 的提交，也没有与已移植提交逐字重复的 `ALREADY COVERED` 项；有 5 组新的高/中价值候选，另有若干低优先候选和 task-9 相邻项。**

### 新增高/中价值候选（task-6..10 之外）

1. **Qwen4 HC BF16TC（超连接 BF16 Tensor Core）宽窗口/全路径移植 — 高/中（新候选）**
   - 证据：Strata Ada/sm_89 默认 `STRATA_HC_BF16TC=1`（`engine/src/core/nv_defaults.cpp:210`，v0.2.47；基线 v0.2.40 已是默认），本 chunk 的 `0035` 加 T=9..24 single-pass wide BF16TC HC（`fused_gr.cu`），`0047` 修 wide 路径的 QFUSE 返回/`q8_cnt` 空指针/verify `h_step` 并把它接入 single-pass head，`0066` 加 opt-in `STRATA_HC_BF16TC_NG4=1` T=25..32，`0067` 加 opt-in `STRATA_HC_BF16TC_FUSE_RED=1`（RTX5090 0-ULP +1.4~1.8%），`0081` 加 SM120 256-CTA up 与 T>32 wide 分块，`0085` 修 wide 参数检查；`0057` 的 PDL 部分需 sm_90+。
   - ninfer 现状：`src/ops/gated_residual/kernel/fused_gr.cuh` 的 `gr_down_kernel`/`gr_up_kernel` 是 SIMT BF16 GEMV（显式 fp32 dot 累加），没有 Strata 的 BF16 tensor-core HC 内核，也没有 wide T=9..24/25..32 路径；`src/models/common/text_arch/execution/text.cpp` 走 `ops::hc_mix`/`ops::hc_combine_norm`。
   - 价值：这是 Strata Qwen4 在 Ada 上默认开启的 decode/verify 主路径优化，且 T=9..24 宽窗口正是 DFlash2 Tree16 验证/T16-C..F 与更宽 MTP 窗口需要的形状；ninfer 的 task-6 只做 T16-B drafter tree mode，不包含该内核。
   - 风险/工作量：需移植整套 BF16TC HC kernel（或重写等价），数值模型与 ninfer 现有 SIMT 不同（不能默认 0-ULP 对 ninfer，需 PPL/24-id/长上下文门禁）；gated_residual 写范围与 task-2 已完成工作不冲突，但属新内核工程。建议 lead 单独开 task（高/中，视预算）。

2. **Q8_0 TC exact v2 / in-place SoA 家族（dense、DFlash2 Q8 head、wide verify）— 中（新候选）**
   - 证据：`0053` 把 `STRATA_Q8_TC_EXACT_V2` 提前到 `kqp_exact` 之前（避免 T=8..16 被遮蔽）；`0072` 把 DFlash2 的 Q8_0 draft head 路由到 `q8_0_tc_exact_v2_kernel<16,1>`（`STRATA_DF2_HEAD_TC_V2=1`）；`0076` 加 `STRATA_Q8_TC_V2_RING3=2`（sm_80+，3-stage ring/Split-K）；`0079` 加 `STRATA_Q8_TC_OP_M16N8K32` T=9..64；`0082` 加 `STRATA_Q8_SOA_SM120=1/2/3` in-place Q8_0 SoA 多矩阵 MMVQ（=1 主路径：T=1..4 dp4a 0-ULP、T=5..8 0-ULP、T=9..64 observable-op <1e-6，+0 MiB VRAM；=2/3 为消融，T=5 起 observable）；`0084/0085` 是 Wave6 接线与配套修复。文件集中在 `engine/src/kernels/cuda/q8_tc_exact_v2.cuh`、`native_mmvq.cu`、`native_dense.cpp`、`dflash2.cpp`。
   - ninfer 现状：GGML `Q8_0` dense 走 `ggml_linear.cu`/`ggml_gemv.cuh`（dp4a 或 cuBLAS），`Q8_G32_FP16` 走 `src/ops/linear/q8/q8_a16_mma.cuh` 的 BF16 反量化 + BF16 TC MMA，`linear_topk` 有自有 Q8 head（`q8.cu`/`q8_m64.cu`）；没有 Strata 的 int8×int8 exact TC v2 / SoA 多矩阵路径，也没有 DFlash2 头显式走 exact Q8 TC。
   - 价值：Qwen4/MTP/DFlash2 的 Q8_0 权重（含 DFlash2 Q8 head、MTP dense/专家）在 decode 与 T=1..64 verify 窗口上是实打实的硬件路径；但 Strata 在 RTX5090 上测得的组合增益偏小（0072 组合 +0.4% code），且 T=9..64 是 observable-op 而非 0-ULP，必须先过 ninfer 质量门禁。
   - 风险：T=9..64 数值不是逐位；需要 dispatcher/权重存储改造（尤其 in-place SoA 会改 `TensorInfo`/权重布局）；与 DFlash2 权重加载和 MTP tier 交互。建议列为中优先、在 HC/预填之后排期。

3. **Qwen4 prefill 死工作裁剪与 opt-in 微优化（L39、dead R16、ASYNC PLE、GDN L2 order）— 中（新候选）**
   - 证据：`0071` 在 `engine/src/prefill/prefill.cpp` 加 `STRATA_PF_PRUNE_L39`、`STRATA_PF_SKIP_DEAD_R16_UNPACK`、`STRATA_PF_ASYNC_PLE`、`STRATA_PF_GDN_L2_ORDER`（以及 `STRATA_SELECT_F16_DYN_STRIDE`、gemm x-cache invalidation），全部 opt-in default 0、0-ULP；`0077` 把 `STRATA_PF_PRUNE_L39=1` 在 serve 下解锁为只要 `!use_mtp && !multi_gpu`（包括 DFlash2，taps 在 L39 QSA 投影前，prompt-cache checkpoints 不读 R_rows）；`0073` 又把 L39 serve hook 接入。Strata RTX5090 32K 实测：`L39+SKIP_DEAD_R16_UNPACK` 984.73→949.03 ms（-35.7 ms，34499 tok/s），`0071` 的 dyn-stride 单测另算。
   - ninfer 现状：未发现 Strata 的 R16 buffer/`TerminalRead`/L39 post-append dead-work 对应物（ninfer prefill 是自有 `src/models/common/text_arch`/ops 架构，grep 无 R16/TerminalRead；Qwen4-35B 的最后一层/DFlash2 taps 语义需再对应到 ninfer 的 prefill 实现）。QSA dyn-stride 部分因 ninfer 是 BF16 indexer + uint64 radix select，不适用（见 `docs/maintainer/strata-0-2-47-conditional-port-review.md` §2.1）。
   - 价值：只影响 prefill（serve 长 prompt），对 decode 无关；opt-in 0-ULP、Strata 已给出 32K 约 -3.6% 的实测，值得作为 ninfer Qwen4 prefill 下一轮低风险优化。风险：必须严格门控 MTP/末层 Output tap/loop/on_chunk/TerminalRead；async PLE 与 PLE 预读/alias 的同步要重做。task-2 已完成 GDN_TC/CONVL2 与 chunked prepare，未覆盖这些项；task-6..10 也未覆盖。

4. **DFlash2 推测上下文重叠 graph 与 graph/fork 钩子（serve overlap ctx / wide commit / fork2nd）— 中低（新候选，邻近 task-6）**
   - 证据：`0058` 把 `STRATA_DF2_OVERLAP_CTX=1` 接入 serve，为 T<=16 预捕获 context-only CUDA graph（`prepare_spec_ctx`/`spec_ctx_launch`，与 verifier/lm_head 重叠）；`0065` 扩到 T<=32，加 `draft_block_overlap_launch/finish` 与 B2→B3 无中间同步管道；`0072` 加 `STRATA_DF2_WIDE_COMMIT_GRAPH=1`、`STRATA_DF2_FORK_2ND=1`（从 selector pair 提取 runner-up 分支，0 GEMM）及 DFlash2 Q8 head 路由。`0077` 的 `STRATA_DF2_NPREFIX4` 属 Blackwell `bw_chain` 链式 DFlash2，非普通 DFlash2。
   - ninfer 现状：`src/ops/dflash2/pack_drafter.cu` 是自有 pack-native DFlash2 drafter，spec 路径 eager（`model_instance.cpp` 注释明确 DFlash2/MTP 的 stream sync 使其不走 graph capture），没有 Strata 的 `ctx_exec_`/`taps_ready` 事件重叠机制；因此需要给 ninfer pack drafter/verifier 新增图捕获与事件管线，而不是拷贝 diff。
   - 价值：DFlash2 serve 的 context 与 head/verify 重叠可降每轮延迟；Tree16 的 T=16 也需要更宽的提交/图路径。task-6 当前只做 T16-B drafter tree mode（写范围 `draft.cpp` 仅 tree 接线），未覆盖 overlap graph；task-10 是 batch-MTP 不是 DFlash2。风险：CUDA graph 捕获/多请求并发/stream sync 合法性/fallback 到 eager；建议作为 task-6 后续（T16-C..F）或独立中低候选。

5. **Unified startup pass：整层只读一次同时喂 GPU cache 与 RAM complement — 中（仅启动时间，新候选）**
   - 证据：`0101` 在 `engine/include/strata/core/expert_source.hpp` 加 `GpuFillFn`，`engine/src/core/expert_source.cpp` 的 `pin_cache_complement` 在整层 region 读入 wave buffer 后回调 `gpu_fill(layer, bufs, skips)`，把同一份字节同步 H2D 到 GPU cache 再拷入 RAM arena；`engine/src/program/generate.cpp` 用 `STRATA_UNIFIED_STARTUP` 控制（默认开，仅 `=0` 关），并处理安全网回填、失败退出、slot-0 校验和 moved “pre-filled” 日志。
   - ninfer 现状：`model_instance.cpp` 启动时先在 host tier 做 `preheat`（`residency->ensure(...)` 补集），GPU cache 另有 `preload_all()`（仅 all-experts-resident 时）及加载期填充/上传路径；tiered WDDM host-leg 下 host preheat 与 GPU cache 填充是分开的，存在整层读两遍的启动 I/O 成本。ninfer 没有 `FileExpertSource`/`pin_cache_complement` 同名架构，需要把相同“一次读服务两处”原则改写到 host expert arena + GPU cache 启动流程。
   - 价值：只省启动时间（35B/WDDM host-heavy 启动可能几十秒级 I/O 的一部分），不改 decode；task-7 是 WDDM 预算/`later_host_bytes` 统一，不是启动 I/O，未覆盖。风险：H2D 同步、slot fill 幂等/失败回滚、WDDM commit 压力、与 profile seat plan 的先后关系。建议列为中优先启动优化。

### 低优先候选（不列入高/中）

- `0064` 的 `gr_write_norm_rs_r16_tok_kernel` HC write cp.async（仅 `__CUDA_ARCH__>=800` 部分；GDN double-stage 是 sm_120、MXFP8 xcache 是 Strata 专用）。
- `0078` 的 `STRATA_PF_HC_WRITE_V8=1` 256t prefill HC 写回内核（sm_89+ 可用，但需在 ninfer 自有 prefill HC 写回路径另写）。
- `0102` 的 `probe_pcie_h2d_gbps` ASPM 唤醒 train：可映射到 ninfer `expert_path_control.h::probe_link`（当前 3×32MiB mapped best-of-3，无唤醒 train）；桌面 4090 收益小，WDDM laptop/低功耗链路有意义。
- `0053`（Q8 TC 提前）/`0076`/`0079`（Q8 Ring3、m16n8k32）已归入上面 Q8 家族；`0084/0085` 是其接线/配套修复。
- `0057` PDL 需 sm_90+，对 4090 不适用。

### 与 task-6..10 的去重/相邻关系

| 本 chunk 项 | task-6..10 是否覆盖 | 说明 |
|---|---|---|
| `0035/0047/0066/0067/0081/0085` HC BF16TC wide | 否（task-6 仅 T16-B drafter tree mode） | T=9..24/25..32 wide HC 是 T16-C..F 验证/更宽 MTP 窗口的底层前提；建议新开 task 或并入 T16 后续阶段 |
| `0053/0072/0076/0079/0082/0084/0085` Q8 TC/SoA | 否 | task-8 是 MTP SPEC_COST V2 策略/egress，不是 Q8 内核；task-6 是 DFlash2 tree drafter；Q8 TC head 与 Q8 SoA 是新内核候选 |
| `0071/0073/0077` prefill L39/dead R16/async PLE/GDN L2 order | 否（task-2 已完成 GDN/prefill 那条线） | 均在 opt-in 微优化、Strata 自有 prefill.cu；需映射到 ninfer Qwen4 prefill |
| `0058/0065/0072` DFlash2 overlap ctx/graph hooks | 部分相邻 task-6，但不在 T16-B | task-6 写范围/验收仅 tree selector→drafter tree mode；overlap ctx/wide commit graph 属后续 T16-C..F 或独立 serve 优化 |
| `0046/0061` QSA `STRATA_PA_I8_GATED` | 相邻 task-9，不另开 | task-9 评估 rk4v4 原生 INT8 IMMA prompt attention；本项是 Strata 私有 q4_0/int8 gated opt-in（`STRATA_PA_I8_GATED`）+ 0-ULP parity 修复，不能照搬；建议 task-9 一并记录/评估 |
| `0101` unified startup | 否（task-7 是 host arena/KV 预算与 later_host_bytes） | 启动 I/O 优化；如 task-7 范围扩展可一并考虑，但当前不在其描述 |
| `0084` DraftPolicy lookup EMA | 否（ninfer 无 suffix/chain lookup） | DraftPolicy 主体已由 task-3/task-8 覆盖；该 reset 针对 Strata lookup/chain 后端，ninfer 不适用 |

### 明确不适用/已判定 N/A 的大类

- glimmer（0001–0016、0031、0040、0051、0086、0087；含 Volta/WMMA/vision/ViT/协议/flags）与合并 0074：仅 glimmer 源码/测试，ninfer 无 glimmer 引擎。
- Arch Track/Strata 规划层与 NVFP4 合同（0017–0022、0024、0027–0030、0042–0045、0048–0049）：纯 C++17 provider/EngineBuilder/prefill/spec seam 或 CompiledEngine/NVFP4 工具，无 ninfer 对应运行时；Qwen4 NVFP4 转换/工具（0023、0025、0026、0028）服务 Blackwell/Strata CompiledEngine，ninfer `startup.cpp` 在 sm_89 明确拒绝 NVFP4 权重/KV，live 是 q4native。
- Blackwell NVFP4 TC / sm_120：0032（BW_BIG sm_120 默认）、0033、0039、0060、0063（moe_fp4_tc 仅 sm_120a/121a）、0075（GDN GSB512 需 major==12）、0079 NVFP4 部分、0083（NVFP4 sh9，ninfer 4090 不支持 NVFP4）。`STRATA_HC_BF16TC_PDL`（0057）需 sm_90+ PDL。
- Strata 自有 prefill/spec 路径：0034（PF_ALIAS + int8_staged QSA 仅 cc==120）、0054/0055/0056（PF_ALIAS/Strata seam/Metal guard）、0069（PF_OWN_CHUNK/B2 DC/SPEC_TRACE）、0052/0059（BW deep spec Blackwell）、0073/0068/0080（SuffixDrafter/DraftCopy，ninfer 无 suffix 后端）。
- QSA two-pass selector（0062、0070、0071 的 dyn-stride/0078 的 selector 部分）：Strata pooled-key/two-pass 设计与 ninfer BF16 indexer + uint64 radix select 不同（conditional review §2.1），不可照搬。
- 主机/CPU 池：0095（Strata `CpuMoeMissPool` 窗口级 PCIe fraction 自校准；ninfer `cpu_path_policy.h` 按每专家 copy vs CPU 选 CpuHalf/PoolCopy，无该阈值 bug）；0096（Strata CPU L3_PF/static row slices 默认仅 <=13GiB；ninfer 无 L3_PF/static_slices，4090 24GB 不触发 auto）；0100（仅 HIP gfx1030/1031/1032 分支）。
- 其它平台/前端：0097–0099（nemochonk Metal/Pascal）、0103（Metal）、0104（ROCm 打包）、0105–0107（SYCL）、0108–0109（ncx）、0088–0094（文档/terminal serve/app 本地化）。

## 逐提交台账（109 行）

| seq | hash | subject（简） | key changed path(s) | verdict | 证据/理由 |
|---:|---|---|---|---|---|
| 0001 | d06eb5951 | glimmer: suffix drafter exact lossless SAM | `engine/src/glimmer/glimmer_suffix.hpp`, `engine/tests/glimmer_suffix_test.cpp` | NOT APPLICABLE | 仅 glimmer 专用 suffix 与测试；ninfer 无 glimmer 引擎。 |
| 0002 | 4473b9c9d | glimmer: glimmer_unit_tests --filter | `engine/src/glimmer/tests/glimmer_unit_tests.cu` | NOT APPLICABLE | 仅 glimmer 单测工具，无运行时/共享代码。 |
| 0003 | cde0bb38d | glimmer: GLIMMER_Q4K_GROUP_REPACK | `engine/src/glimmer/glimmer_engine.cu`, `glimmer_tc16_wide.cuh` | NOT APPLICABLE | glimmer CUDA 专用 opt-in Q4_K repack。 |
| 0004 | 952c3847b | glimmer: GLIMMER_KVQ_TC_SPLIT | `engine/src/glimmer/glimmer_engine.cu`, `glimmer_kernels.cuh` | NOT APPLICABLE | glimmer 专用 Q5_0/Q4_0 attention 分裂。 |
| 0005 | 1810bd0ed | glimmer: GLIMMER_BATCH_SYNC_CONSOLIDATE | `glimmer_engine.cu`, `glimmer_kernels.cuh` | NOT APPLICABLE | glimmer 专用 batched harvest。 |
| 0006 | dcd3af3ab | glimmer: gate Q5_0 async KVQ prefill T>64 | `engine/src/glimmer/glimmer_engine.cu` | NOT APPLICABLE | glimmer 单行门限。 |
| 0007 | 47fd92add | glimmer: GLIMMER_NVFP4_FAST_DEQ | `glimmer_engine.cu`, `glimmer_nvfp4_prefill.cuh` | NOT APPLICABLE | glimmer 专用；且 0012 revert。 |
| 0008 | d3da74d39 | glimmer: two-mode cuBLAS BF16 ViT encoder | `glimmer_vision.cpp/.hpp`, `glimmer_vision_cuda.cu` | NOT APPLICABLE | glimmer vision 专用，非文本 ninfer。 |
| 0009 | 1db0f74bf | glimmer: GlimmerRuntimeFlags parser | `glimmer_runtime_flags.hpp`, test | NOT APPLICABLE | glimmer flags/测试。 |
| 0010 | 1cf47281f | glimmer: deepen protocol & wire main | `glimmer_protocol.hpp`, `glimmer_main.cpp` | NOT APPLICABLE | glimmer host 协议/入口。 |
| 0011 | f09ba5f67 | Volta sm_70 WMMA packing & attention | `glimmer_attn70.cuh`, `glimmer_prefill70.cuh`, `glimmer_tiles70.*`, `nc_kernels.cuh` | NOT APPLICABLE | 全为 glimmer Volta sm_70 专用（且 sm_70 非 4090）。 |
| 0012 | 17a2822f1 | Revert glimmer NVFP4 FAST_DEQ | `glimmer_engine.cu`, `glimmer_nvfp4_prefill.cuh` | NOT APPLICABLE | 纯 revert，只涉 glimmer。 |
| 0013 | ba06dc357 | glimmer: wire GlimmerRuntimeFlags | `glimmer_engine.cu`, `glimmer_runtime_flags.hpp` | NOT APPLICABLE | glimmer flags 接线。 |
| 0014 | bdb4da43b | glimmer: Astra P1/P2 fixes | `glimmer_*`, vision, runtime_flags | NOT APPLICABLE | glimmer/vision/Volta/SAM 修复。 |
| 0015 | df45c8179 | glimmer: default MXFP8 prefill BwSmall | `engine/src/glimmer/glimmer_engine.cu` | NOT APPLICABLE | glimmer RTX5080/GB10 默认；非 ninfer。 |
| 0016 | 174e2e461 | glimmer: PREFILL_MXFP8 flags | `glimmer_engine.cu`, `runtime_flags` | NOT APPLICABLE | glimmer flags。 |
| 0017 | b3645aeac | BackendProvider contract/CUDA adapter | `engine/include/strata/backends/provider.hpp`, `backends/cuda/provider.hpp` | NOT APPLICABLE | 纯 C++17 执行契约+测试，无运行时路径；ninfer 无此 Strata 架构。 |
| 0018 | dfd3cd754 | HIP BackendProvider contract | `engine/src/backends/hip/provider.hpp` | NOT APPLICABLE | HIP 契约/测试，仅 Strata 架构。 |
| 0019 | 1414d3d2a | Metal BackendProvider contract | `engine/src/backends/metal/provider.hpp` | NOT APPLICABLE | Metal stub。 |
| 0020 | 4755f699c | SYCL BackendProvider contract | `engine/src/backends/sycl/provider.hpp` | NOT APPLICABLE | SYCL 契约。 |
| 0021 | ba4a2145e | EngineBuilder execution planning contract | `engine/include/strata/execution/engine_builder.hpp` | NOT APPLICABLE | 纯 C++17 规划 contract+测试，无行为变化。 |
| 0022 | 590565952 | typed models family registry descriptors | `engine/include/strata/models/*/descriptor.hpp` | NOT APPLICABLE | 静态 family 描述符/测试；非运行时。 |
| 0023 | 95df746b5 | tools: Qwen4Moe NVFP4 conversion/PLE FP8 scale | `third_party/strata-gguf-py/converter/conversion/qwen4exp.py`, `terminal/tools/nvfp4_verify_gguf.py` | NOT APPLICABLE | Strata 转换器与 terminal 工具；ninfer 目标 sm_89 q4native，无此 NVFP4 转换链。 |
| 0024 | 94ff5364a | Extend provider/descriptors/EngineBuilder for NVFP4 | `backends/provider.hpp`, `execution/engine_builder.hpp`, `models/types.hpp` | NOT APPLICABLE | 纯规划契约；注释明确 W4A4 仅 sm_120/sm_121。 |
| 0025 | 8d67e242d | Wire Qwen4 NVFP4 into startup/provider/prefill | `backends/cuda/routed_launch.cuh`, `prefill/moe_fused_iq.cu`, `prefill/prefill.cpp`, `program/generate.cpp` | NOT APPLICABLE | Strata NVFP4 Qwen4 路径（Blackwell W4A4/CompiledEngine + W4A8 DP4A）；ninfer startup.cpp 在 sm_89 明确拒绝 NVFP4 权重/KV，live 是 q4native。 |
| 0026 | c72231b5c | nvfp4x16 PLE verify_gguf tool | `terminal/tools/nvfp4_verify_gguf.py`, test | NOT APPLICABLE | 仅 Strata terminal 校验脚本。 |
| 0027 | c0f11b0cf | nvfp4_math.hpp + qwen4_engine.hpp seam | `engine/include/strata/execution/qwen4_engine.hpp`, `quant/nvfp4_math.hpp` | NOT APPLICABLE | Strata CompiledEngine/NVFP4 数学 seam；ninfer 架构不同。 |
| 0028 | 4d98218cd | Wire CompiledEngine + dense weight_scale_2 | `prefill/dense_fp4_tc.cu/.hpp`, `prefill.cpp`, `generate.cpp` | NOT APPLICABLE | NVFP4 dense_fp4_tc 为 Blackwell sm_120a/121a；非 4090。 |
| 0029 | 50914b3a2 | CPU NVFP4 E2E validator | `engine/tests/core/qwen4_nvfp4_e2e_cpu_test.cpp`, `tools/validators/qwen4_nvfp4_contract_gate.py`, `validators.toml` | NOT APPLICABLE | Strata CPU 参考验证器/门禁。 |
| 0030 | 002d0360a | Forward-declare model_has_input_scale | `prefill/moe_fused_iq.cu` | NOT APPLICABLE | 为 NVFP4 fp4_tc 调用补前向声明，纯 Strata 内部编译修复。 |
| 0031 | 238fa4be5 | glimmer: Ampere sm_86 decode, dual-GPU prefill, 16K KV | `glimmer_engine.cu`, `glimmer_iq_repack.cuh`, `glimmer_pdl.cuh`, `glimmer_planner.hpp` | NOT APPLICABLE | glimmer sm_86/双卡专用。 |
| 0032 | dd90a7af8 | owned 8K prefill + GDN double-stage defaults BW_BIG | `engine/src/core/nv_defaults.cpp`, `nv_defaults_test.cpp`, `adapt_fetch_default_test.cpp` | NOT APPLICABLE | 仅 major=12/sm_120 BW_BIG 且 CUDA13 的默认；sm_89 表不涉及。 |
| 0033 | 4af1dfb34 | DM16 coalesced SMEM epilogue + row-scale moe_fp4_tc | `prefill/moe_fp4_tc.cu/.hpp`, `prefill.cpp` | NOT APPLICABLE | moe_fp4_tc 头注明确 Blackwell sm_120a/121a mxf4nvf4 TC。 |
| 0034 | 501bd4f1d | PF_ALIAS fused combine+hc_write; unshadow int8_staged QSA | `kernels/cuda/qsa_prompt_attn.cu`, `prefill/prefill.cpp` | NOT APPLICABLE | int8_staged QSA 硬门 `pa_device_cc_v3()==120`（sm_120a）；HC/PF_ALIAS 是 Strata prefill 别名分配器，ninfer 无。 |
| 0035 | f85220444 | single-pass T<=64 CUDA bitplane head + T<=24 BF16TC HC | `kernels/cuda/fused_gr.cu`, `vhead_bitplane.cu`, `gr_parity.cpp` | CANDIDATE | HC 部分：Ada 默认 `STRATA_HC_BF16TC=1`（`nv_defaults.cpp:210`），本提交加 T=9..24 single-pass wide BF16TC HC；ninfer 仅 SIMT BF16 GEMV（`gated_residual/kernel/fused_gr.cuh`），无等价。vhead bitplane 部分 ninfer 无实现且 task101 已判 NO-GO。 |
| 0036 | 97529eea0 | Update sm_120 default counts in tests | `engine/src/core/adapt_fetch_default_test.cpp`, `nv_defaults_test.cpp` | NOT APPLICABLE | 只改 sm_120 单测计数。 |
| 0037 | 93a8bad20 | Guard pf_fuse_combine_write_on for Metal/gfx906/SYCL | `engine/src/prefill/prefill.cpp` | NOT APPLICABLE | 仅非 CUDA 后端编译/运行守卫。 |
| 0038 | b26a216f6 | Declare constants in wide BF16TC gr_parity | `engine/src/kernels/gr_parity.cpp` | NOT APPLICABLE | 仅 parity 测试编译修复，无运行时行为。 |
| 0039 | a39e18eae | reset fp4_tc want_dm_f16 thread_local | `prefill/moe_fp4_tc.cu`, `prefill/prefill.cpp` | NOT APPLICABLE | NVFP4 Blackwell fp4_tc 状态修复；Ada 不可用。 |
| 0040 | a05172a53 | glimmer: sm_86 flags + zero-copy ffn_down fallback | `glimmer_engine.cu`, `glimmer_runtime_flags.hpp` | NOT APPLICABLE | glimmer 专用。 |
| 0041 | f40d5aa00 | Fix L0 Windows macros, sm_100 W4A4 guard, Metal stub, PLE width, contract gate | `engine_builder.hpp`, `admission.hpp`, `quant/nvfp4_recipe.hpp`, `terminal/tools/nvfp4_verify_gguf.py` | NOT APPLICABLE | `#pragma push_macro(DeviceCapabilities/min/max)` 是 Strata 新 planning 头的 Windows 宏冲突；其余为 sm_100/NVFP4 工具，非 ninfer WDDM/内核。 |
| 0042 | 9df3daffe | pure-C++17 PrefillWorkspacePlan/DispatchPlan/MoeExpertRunner | `engine/include/strata/prefill/{workspace_plan,dispatch_plan,moe_runner}.hpp`, tests | NOT APPLICABLE | 新增纯头文件 seam/测试，无现有运行路径；ninfer 自有 prefill 规划。 |
| 0043 | 4a6a8f851 | pure-C++17 DecodeWindowPlanner/SpeculativeController/WindowWidth/GraphBank | `engine/include/strata/execution/*.hpp`, `spec/speculative_controller.hpp`, tests | NOT APPLICABLE | 纯 seam/测试，无运行时行为；后续接线主要服务 Strata spec/BW 路径，ninfer 无同架构。 |
| 0044 | 6241465fc | Register Stage 1A tests + validators.toml | `engine/CMakeLists.txt`, `validators.toml` | NOT APPLICABLE | Strata 测试注册/门禁。 |
| 0045 | e6e4089f8 | Unify CompiledEngine CUDA provider/device probe/HIP snapshot/BW_DF2_CHAIN choose_t | `engine/src/program/generate.cpp` | NOT APPLICABLE | 主要为 Strata CompiledEngine/provider 接线与 Blackwell `bw_deep_spec` choose_t；无 Ada 4090 可移植项。 |
| 0046 | ba54797d1 | Remove sticky DM16, dense_fp4_tc sync/scale, lm_run, opt-in gated QSA | `kernels/cuda/qsa_prompt_attn.cu`, `prefill/dense_fp4_tc.cu`, `prefill/prefill.cpp` | CANDIDATE | dense_fp4/NVFP4=Blackwell N/A；QSA 新增 `STRATA_PA_I8_GATED=1` opt-in gated int8 IMMA prompt attention（cc>=80），与 task-9 QSA prompt INT8 方向相邻、ninfer rk4v4 不能照搬；归入 task-9 评估，不另立高价值任务。 |
| 0047 | 24f98b014 | Fix wide BF16TC HC QFUSE return/output_hc h_step/NVFP4 TC shadow/qualify_schedule | `kernels/cuda/fused_gr.cu`, `fused_gr.hpp`, `core/verify.cpp`, `backends/cuda/provider.hpp` | CANDIDATE | HC 部分修 wide BF16TC HC 的 q8_cnt 空指针/错误返回/QFUSE、verify 的 h_step，使 T=9..24 single-pass 生效（见 0035）；NVFP4 TC/qualify_schedule/Strata backend 部分 N/A。 |
| 0048 | 64eb09c60 | Promote Stage 1B contract gate checks to default errors | `tools/validators/qwen4_nvfp4_contract_gate.py` | NOT APPLICABLE | 仅 Strata NVFP4 合同门禁脚本。 |
| 0049 | 06bca6712 | Avoid GCC template-arg parse error sharedMemPerBlockOptin | `engine/src/program/generate.cpp` | NOT APPLICABLE | Strata 新 CompiledEngine 代码的 GCC 编译修复。 |
| 0050 | d3e67e893 | BF16-ULP tolerance for inject/mixed under HC_BF16TC in gr_parity | `engine/src/kernels/gr_parity.cpp` | NOT APPLICABLE | 仅 parity 测试容差，无运行时变化。 |
| 0051 | 511319736 | glimmer: sm_86 16-row MMA decode + STG.E.128 prefill | `glimmer_engine.cu`, `glimmer_tiled_sm86.cuh`, tests | NOT APPLICABLE | glimmer sm_86 专用。 |
| 0052 | 305ef9f43 | Wire SpeculativeController into generate; fix lookup/copy/draft timing | `include/strata/spec/speculative_controller.hpp`, `program/generate.cpp` | NOT APPLICABLE | 接线位于 Blackwell `o.bw_deep_spec`（cc12.0>=22GiB）DFlash2+Suffix 自适应；4090/sm_89 不触发，ninfer 无 suffix/BW deep spec。 |
| 0053 | ef4be8dd5 | WindowWidthContract in vhead_bitplane; bind CompiledEngine; unshadow q8_tc_exact_v2 | `kernels/cuda/native_mmvq.cu`, `vhead_bitplane.cu`, `program/generate.cpp` | CANDIDATE | 仅 `native_mmvq.cu` 把 `q8_tc_exact_v2_launch` 提前（T=8..16 不被 kqp_exact 遮蔽）与 Q8 候选家族相关；vhead/Windowing/CompiledEngine 为 Strata 路径，ninfer 无 vhead（task101 NO-GO）。 |
| 0054 | 2c8a4d12a | Wire prefill seams P15 disjoint GDN y_tile/MoE helpers/dispatch config | `prefill/gdn_double.cuh`, `prefill.cpp`, `workspace_plan.hpp` | NOT APPLICABLE | Strata prefill seam、`STRATA_PF_ALIAS` 下 disjoint GDN y_tile 布局（opt-in default off）与 MoE helper 配置；ninfer 无 PF_ALIAS/该分配器。 |
| 0055 | e44b153ad | Guard disjoint GDN y_tile on double-stage eligibility; pass hq to nvfp4_tc_sm120 | `backends/cuda/routed_launch.cuh`, `prefill/prefill.cpp` | NOT APPLICABLE | PF_ALIAS disjoint y_tile 守卫 + sm_120 NVFP4 传参。 |
| 0056 | f5f05e564 | Guard m.schedule/compiled_engine_ outside STRATA_MOE_PROVIDER for Metal | `core/verify.hpp`, `prefill/prefill.cpp` | NOT APPLICABLE | 仅 Metal 构建守卫。 |
| 0057 | aa52d8eee | opt-in 0-ULP PDL + coalesced epilogue BF16TC HC | `engine/src/kernels/cuda/fused_gr.cu` | NOT APPLICABLE | `STRATA_HC_BF16TC_PDL` 依赖 PDL（sm_90+ 指令/launch 门控），4090/sm_89 不适用；coalesced epilogue 仅该 opt-in HC 内核，ninfer 无 base HC BF16TC。 |
| 0058 | f90b0d333 | Wire STRATA_DF2_OVERLAP_CTX into serve T<=16 | `core/dflash2.hpp`, `core/dflash2.cpp`, `program/generate.cpp` | CANDIDATE | 新增 opt-in DFlash2 上下文重叠 CUDA graph（serve，T<=16，context 与 verifier/head 重叠）；ninfer DFlash2 pack drafter 走 eager、未捕获 spec context graph（model_instance 注释 spec 路径禁图）；可作为新 DFlash2 serve 优化候选，需新增图/事件管线。 |
| 0059 | 962c0f2e5 | opt-in Block-3 chaining + tunable EV/suffix gates SpeculativeController | `include/strata/spec/speculative_controller.hpp`, `program/generate.cpp` | NOT APPLICABLE | 全部服务于 `o.bw_deep_spec`/Blackwell 自适应 DFlash2+Suffix 链（cc12 >=22GiB）；4090 不触发且 ninfer 无 suffix。 |
| 0060 | 69954d737 | opt-in STRATA_PF_FP4_V5 TR=128 AB=48 moe_fp4_tc | `prefill/moe_fp4_tc.cu/.hpp`, `moe_fp4_tc_absent.cpp`, test | NOT APPLICABLE | moe_fp4_tc 仅 Blackwell sm_120a/121a mxf4nvf4。 |
| 0061 | 199e021f3 | Fix 0-ULP parity STRATA_PA_I8_GATED QSA prompt attention | `kernels/cuda/qsa_prompt_attn.cu`, `prefill/dispatch_plan.hpp`, parity test | CANDIDATE | 修 `STRATA_PA_I8_GATED` opt-in 路径的 FP16/INT8 数值与 dispatch（需 q4_opt、int8_staged、cc>=80）；与 task-9 QSA prompt 评估相邻，非 rk4v4 数据面；ninfer 不可直接照搬。 |
| 0062 | 61118d21c | Eliminate tp_band_f16_v2 stack spills; vectorize QSA two-pass select | `engine/src/kernels/cuda/qsa_select.cu` | NOT APPLICABLE | Strata QSA two-pass selector（pooled keys/tp_band）在 ninfer 无对应实现；ninfer 用 BF16 indexer + uint64 radix select，不可移植（conditional review §2.1）。 |
| 0063 | ecc3398fc | opt-in SMEM Down V5b + hoist ldsm4 moe_fp4_tc | `prefill/moe_fp4_tc.cu`, `prefill/moe_fused.cu`, test | NOT APPLICABLE | 同 Blackwell NVFP4 TC 路径。 |
| 0064 | bab18e905 | Optimize GDN double-stage, HC write cp.async, opt-in MXFP8 activation cache | `prefill/gdn_double.cuh`, `prefill/kernels.cu`, `prefill/gemm_mxfp8.cuh`, `prefill/prefill.cpp` | CANDIDATE | GDN double-stage/MXFP8 xcache 为 sm_120/Strata MXFP8 专用，N/A；`gr_write_norm_rs_r16_tok_kernel` 的 HC write cp.async（`__CUDA_ARCH__>=800`）概念可映射到 ninfer Qwen4 prefill HC 写回，属低优先候选。 |
| 0065 | d5f9ea715 | Fix SpeculativeController cost/CLI sync, JSON-aware DraftCopy, T<=32 DF2 overlap | `core/dflash2.cpp/.hpp`, `include/strata/spec/draft_copy.hpp`, `program/generate.cpp` | CANDIDATE | DFlash2 部分把 overlap ctx 扩至 T<=32、加 `draft_block_overlap_launch/finish` 与 B2->B3 管道（同 0058 候选）；JSON DraftCopy/Suffix/spec controller cost 属 Strata suffix/BW 路径，ninfer 无，N/A。 |
| 0066 | 9f99c1991 | opt-in 0-ULP NG=4 T<=32 BF16TC HC + fix wide MMVQ shape bounds | `kernels/cuda/fused_gr.cu`, `native_mmvq.cu`, `gr_parity.cpp` | CANDIDATE | HC：`STRATA_HC_BF16TC_NG4=1` 扩 T=25..32 single-pass（需 VERIFY_MAX_T>=32 与 base HC）；同时修 wide MMVQ `ncols>MAX_NCOLS` 分块形状边界（wide verify 相关）。ninfer 无 base HC BF16TC；归 HC 候选家族。 |
| 0067 | e3c3e2a2b | opt-in 0-ULP fused reduction BF16TC HC | `kernels/cuda/fused_gr.cu`, `gr_parity.cpp` | CANDIDATE | `STRATA_HC_BF16TC_FUSE_RED=1` 用 last-CTA per-rg release 去掉 80 次 `gr_part_reduce_bf16` barrier，RTX5090 0-ULP +1.4~1.8%；要求 base HC，ninfer 无；属 HC 候选家族（低/中）。 |
| 0068 | ca073e49c | opt-in greedy token-exact DraftCopy JSON-v2 | `include/strata/spec/draft_copy.hpp`, `suffix_drafter.hpp/.cpp`, tests | NOT APPLICABLE | 仅 Strata SuffixDrafter/DraftCopyEngine；ninfer 无 suffix drafter/DraftCopy 后端（DFlash2/MTP 为现有 draft），非差异可移植项。 |
| 0069 | 9cfd02406 | Fix STRATA_PF_OWN_CHUNK sizing, B2 RoPE, DC-B2 chaining, SPEC_TRACE | `engine/src/program/generate.cpp` | NOT APPLICABLE | `STRATA_PF_OWN_CHUNK`/`STRATA_SPEC_TRACE` 是 Strata prefill-own/diagnostic；B2 RoPE/DC-B2 属 Blackwell `bw_deep_spec`+suffix；ninfer 无对应路径。 |
| 0070 | 144116daf | opt-in 0-ULP FP32-norm/tie-fast/F16-fast QSA two-pass select | `kernels/cuda/qsa_select.cu`, `qsa_two_pass.hpp`, parity/test | NOT APPLICABLE | 同 0062：Strata QSA two-pass selector 不在 ninfer；measure 于 RTX5090/sm_120a，无法照搬。 |
| 0071 | 513c633fe | opt-in 0-ULP dynamic QSA select stride + L39 dead-work pruning | `prefill/prefill.cpp`, `prefill/terminal.hpp` | CANDIDATE | prefill 部分：`STRATA_PF_PRUNE_L39`（末层 post-append 死工作）、`STRATA_PF_SKIP_DEAD_R16_UNPACK`、`STRATA_PF_ASYNC_PLE`、`STRATA_PF_GDN_L2_ORDER` 均为 opt-in 0-ULP；Strata RTX5090 32K L39+skip 984.73->949.03ms。ninfer 未发现等价 L39/R16 死工作剪枝；QSA dyn-stride 部分因 indexer 不同 N/A。 |
| 0072 | c47540c1b | opt-in sm_120 QSA gate+Q8 fusion, NVFP4 fast unpack, DFlash2 Q8 TC head | `core/dflash2.cpp/.hpp`, `core/verify.cpp`, `kernels/cuda/q8_tc_exact_v2.cuh` | CANDIDATE | Q8 TC：`STRATA_DF2_HEAD_TC_V2=1` 把 DFlash2 Q8_0 draft head 路由到 sm_80+ `q8_0_tc_exact_v2<16,1>`（0-ULP）；另加 `STRATA_DF2_WIDE_COMMIT_GRAPH`/`STRATA_DF2_FORK_2ND`（同 0058/0065 候选方向）。sm_120 QSA gate+Q8/NVFP4 fast unpack 为 Blackwell 专用 N/A。 |
| 0073 | f69cf77d2 | opt-in raw-suffix guard, Dinkelbach control, L39 serve hook | `include/strata/spec/speculative_controller.hpp`, `suffix_drafter.cpp`, `program/generate.cpp` | CANDIDATE | `SFX_RAW_GUARD`/`MID_SPLICE`/`DINKELBACH`/`SPEC_CTRL_V2` 属 Strata suffix/DFlash2 控制器（ninfer 无 suffix），N/A；L39 serve hook 把 `STRATA_PF_PRUNE_L39=1` 接入 serve（同 0071/0077 候选）。 |
| 0074 | 7f9f37808 | Merge niko/main into feat/glimmer-perf | 418 files; conflicts `engine/src/glimmer/{glimmer_engine,glimmer_main,glimmer_vision}` | NOT APPLICABLE | 合并：第一父 511319736(glimmer 分支)，第二父 715c2c3b1(基线)；相对基线的非 glimmer 399 文件变更即 v0.2.40 基线本身，冲突仅在 glimmer 文件；无新增可移植 delta。 |
| 0075 | 2ef02fb0b | opt-in GDN GSB512 pipeline, aux stream overlap, upmix-FP4 fusion | `prefill/gdn_double.cuh`, `gdn_tc.cuh`, `prefill/kernels.cu`, `prefill.cpp` | NOT APPLICABLE | 需要 cc=12.0（major==12,minor==0）与 >=100464B opt-in SMEM；upmix-FP4 仅 sm_120/121；sm_89 不适用。 |
| 0076 | 1354e1e51 | opt-in Q8 TC v2 Ring3 + persistent NVFP4 fused GU-Down decode | `kernels/cuda/iq_kernels.cu`, `q8_tc_exact_v2.cuh`, `native_mmvq.cu` | CANDIDATE | Q8 部分：`STRATA_Q8_TC_V2_RING3=2` 是 sm_80+ 0-ULP Q8_0 TC exact v2（3-stage ring、Split-K），归 Q8 候选家族；NVFP4 fused GU-Down 为 Blackwell/NVFP4 N/A。 |
| 0077 | 954c9f07b | Unlock STRATA_PF_PRUNE_L39=1 in serve; add STRATA_DF2_NPREFIX4=1 | `engine/src/program/generate.cpp` | CANDIDATE | L39：serve 下只要 `!use_mtp && !multi_gpu` 即解锁 terminal dead-row pruning（包括 DFlash2；taps 在 L39 前），同 0071 候选；`DF2_NPREFIX4` 是 Blackwell `bw_chain` 的 4-token overlap prefix（B2/B3），ninfer 无链式路径 N/A。 |
| 0078 | 14aee6ba0 | opt-in single-pass FP16 QSA selector + 256t HC write v8 prefill | `kernels/cuda/qsa_select.cu`, `prefill/kernels.cu`, `prefill/prefill.cpp` | CANDIDATE | HC write v8：`STRATA_PF_HC_WRITE_V8=1` 为 opt-in 256t prefill HC 写回内核（sm_89+ fp8 存在），属 Strata prefill HC 写回实现，ninfer 需在自身 prefill HC 路径另写，低优先；QSA single-pass selector 为 Strata selector，N/A。 |
| 0079 | 28b67816d | opt-in wide-window NVFP4 TC MoE + Q8 m16n8k32 T=9..64 decode | `kernels/cuda/iq_kernels.cu`, `native_mmvq.cu`, `q8_tc_exact_v2.cuh` | CANDIDATE | Q8 部分：`STRATA_Q8_TC_OP_M16N8K32` T=9..64（sm_80+，observable-op）扩 Q8 TC exact 到 wide verify，归 Q8 候选家族；NVFP4 wide TC MoE 仅 Blackwell/NVFP4，N/A。 |
| 0080 | 63a59b2a0 | opt-in greedy token-exact repeating-series/advancing-counter wide speculative drafter | `include/strata/spec/draft_copy.hpp`, `suffix_drafter.cpp`, `program/generate.cpp` | NOT APPLICABLE | 仅 Strata SuffixDrafter/DraftCopy 的重复序列/递增计数器 wide 提案；ninfer 无 suffix drafter，非差异可移植。 |
| 0081 | 84576583c | opt-in 0-ULP 256-CTA SM120 BF16TC HC up + T>32 wide chunking | `kernels/cuda/fused_gr.cu`, `include/strata/kernels/fused_gr.hpp` | CANDIDATE | SM120 256-CTA/DSM cluster 部分需 sm_120a/170 SM（N/A）；T>32 wide chunking 在 base HC BF16TC + VERIFY_MAX_T>=32 下可把 T=48/64 切成 32+16/32+32（0-ULP，省 graph 节点），若 HC base ported 可复用；ninfer 无 base，低优先。 |
| 0082 | 0852b5d21 | opt-in lossless in-place Q8_0 SoA multi-matrix kernels T=1..64 | `kernels/cuda/native_mmvq.cu`, `q8_tc_exact_v2.cuh`, `core/native_dense.cpp` | CANDIDATE | `STRATA_Q8_SOA_SM120=1/2/3` 为 sm_80+、opt-in、in-place Q8_0 SoA（+0 MiB）多矩阵 MMVQ；=1 主路径 T=1..4 dp4a 0-ULP、T=5..8 0-ULP、T=9..64 observable-op <1e-6（=2/3 为消融，T=5 起 observable）；ninfer 目前 GGML_Q8_0 走 dp4a/cuBLAS，Q8_G32 走 BF16-dequant MMA，无此 exact int8/SoA 路径。归 Q8 候选家族（中）。 |
| 0083 | dad1628be | opt-in NVFP4 9th-route Q8_0 shared-expert fusion sh9 | `kernels/cuda/iq_kernels.cu`, `moe_sh9_q4.cuh`, `native_grouped_parity.cpp` | NOT APPLICABLE | `STRATA_NVFP4_SH9` 依赖 NVFP4 grouped experts；ninfer 4090 明确拒绝 NVFP4 权重（startup.cpp），Strata fp4 TC 仅 Blackwell；Ada 不适用。 |
| 0084 | d12889f91 | Reset DraftPolicy lookup EMA per request + wire Wave 6 hooks | `include/strata/spec/draft_policy.hpp`, `core/verify.cpp`, `program/generate.cpp` | CANDIDATE | lookup_ema 重置针对 suffix/chain lookup，ninfer 无该 lookup 后端，N/A；Wave6 hooks 把 Q8_0 SoA multi 接到 verify GDN/QKV、带 in-place sh9 守卫、wide HC bf16 cap，属 0066/0082 候选家族的接线（低/中）。 |
| 0085 | 0a36b83b1 | Fix non-Q4 static_assert + wide arg checks in Wave 6 kernels | `include/strata/kernels/native_mmvq.hpp`, `kernels/cuda/fused_gr.cu` | CANDIDATE | 修 SM120 BF16TC up 非 Q4 编译 static_assert（sm120 部分 N/A）与 wide HC 参数空指针/别名检查；属 HC/Q8 Wave6 候选的配套修复（低）。 |
| 0086 | f38e59ff1 | glimmer(vision): Stop cancellation GPU_FAST | `glimmer_vision.cpp/.hpp`, `glimmer_vision_cuda.cu` | NOT APPLICABLE | glimmer vision 专用。 |
| 0087 | fb0937c5d | Merge PR #10799 glimmer CUDA/vision opts... | 29 files under `engine/src/glimmer/**`, `engine/tests/glimmer*` | NOT APPLICABLE | 合并 glimmer 分支到基线（父 715c2c3b1 + f38e59ff1）；全部 29 文件为 glimmer 源码/测试。 |
| 0088 | b2400be56 | Docs Japanese replies Qwen4/Muse-Glimmer | `docs/lang/README.ja.md` | NOT APPLICABLE | 仅文档。 |
| 0089 | ec7052d83 | launch/serve omit --prompt-cache-spread for Muse-Glimmer | `terminal/serve/muse_kind.py`, `terminal/strata_cli/launch/runner.py` | NOT APPLICABLE | terminal/serve 部署脚本，非 ninfer。 |
| 0090 | 0cb3b56fa | serve preserve nullable string tool params muse_dialect | `terminal/serve/muse_dialect.py`, test | NOT APPLICABLE | terminal/serve Python，非 ninfer。 |
| 0091 | b5fc256a7 | Localize monitor status shorten Japanese labels | `app/host/src/locales/ja.json`, `app/host/src/screens/Monitor.tsx` | NOT APPLICABLE | app 前端本地化。 |
| 0092 | 545456d15 | serve max_tokens answer cap /v1/models | `terminal/serve/server.py`, `docs/DETAILS.md` | NOT APPLICABLE | terminal serve Python API，非 ninfer 推理核。 |
| 0093 | 0f2e895f9 | serve raw-prompt /v1/completions | `terminal/serve/server.py`, tests | NOT APPLICABLE | terminal serve API。 |
| 0094 | 2a9263a81 | serve normalize Glimmer batch_slots skip BYIELD | `terminal/serve/server.py`, test | NOT APPLICABLE | terminal serve Glimmer 路径。 |
| 0095 | 974e0ff52 | core fix CpuMoeMissPool mid-PCIe 10-20 GB/s DMA-only threshold | `engine/src/core/cpu_moe_pool.cpp`, `cpu_moe_pool_test.cpp` | NOT APPLICABLE | Strata 窗口级 PCIe fraction 自校准（`link_beats_cpu`：10-20GB/s 改为需 link>=1.5*cpu）；ninfer 无 CpuMoeMissPool/该窗口级开关，`cpu_path_policy.h` 按每专家 copy vs CPU 选 CpuHalf/PoolCopy，不存在此阈值 bug。 |
| 0096 | c88f6a47c | disable auto STRATA_L3_PF static row slices on mixed hybrid P+E pools | `include/strata/core/low_vram_rules.hpp`, `include/strata/kernels/cpu/pool.hpp`, `program/generate.cpp` | NOT APPLICABLE | Strata CPU 池 L3_PF/静态行切片（默认仅 <=13GiB + >50% host + >=8 workers）；ninfer 无 L3_PF/static_slices，且 4090 24GB 不触发 auto；混合 P+E 仅概念提醒。 |
| 0097 | 56f7b0c86 | nemochonk metal 1024-thread pipelines M1 | `engine/src/nemochonk/pack/metal/nc_engine.mm` | NOT APPLICABLE | nemochonk Metal。 |
| 0098 | f3c543356 | nemochonk metal scratch off 2GiB boundaries M1 | `engine/src/nemochonk/pack/metal/nc_engine.mm` | NOT APPLICABLE | nemochonk Metal。 |
| 0099 | 1a6ccc7a7 | NemoChonk avoid system-scope atomics sm_61 Windows | `engine/src/nemochonk/nc_kernels.cu` | NOT APPLICABLE | NemoChonk Pascal sm_61 Windows。 |
| 0100 | 0193e793e | gfx103x Q4_K down on int8 prompt experts Qwen4 | `kernels/cuda/i8_expert.cuh`, `iq_kernels.cu`, `native_i8_parity.cpp` | NOT APPLICABLE | 仅 `#if defined(__HIPCC__)` 的 gfx1030/1031/1032 分支；CUDA/sm_89 无变化。 |
| 0101 | 4cca98245 | unified startup pass one whole-layer read feeds GPU cache + RAM complement | `engine/include/strata/core/expert_source.hpp`, `engine/src/core/expert_source.cpp`, `program/generate.cpp` | CANDIDATE | `STRATA_UNIFIED_STARTUP`（默认开，仅 =0 关）在 `FileExpertSource::pin_cache_complement` 用 `GpuFillFn` 把整层 region 读一次同时填 GPU cache 与 RAM complement；ninfer tiered 启动中 host preheat 与 GPU cache/preload 分开，有重复读层风险；启动 I/O 优化，非 decode；中等候选。 |
| 0102 | e93a95ef5 | Fix probe_pcie_h2d_gbps ASPM Gen1/Gen2 sleep regression laptop CUDA | `engine/src/program/generate.cpp` | CANDIDATE | probe 在读数 <10GB/s 时改为 8×32MiB 连续 DMA 唤醒 ASPM/P8（而非 sleep 10ms）；ninfer `expert_path_control.h::probe_link` 为 3×32MiB mapped 拷贝 best-of-3、无唤醒 train；桌面 4090 影响小，WDDM laptop 有概念价值（低）。 |
| 0103 | 748758018 | Metal M1 decode dense weight once per window | `engine/metal/kernels/gemv.metal`, `engine/metal/src/engine/window.cpp` | NOT APPLICABLE | Metal。 |
| 0104 | 5b1836e61 | engine packaging Linux AMD ROCm 10.x | `engine/cmake/strata_gpu_engine.cmake`, `tools/packaging/**`, HIP test | NOT APPLICABLE | ROCm/HIP 打包。 |
| 0105 | 4e8b80807 | Track borrowed staging writes SYCL expert windows | `engine/sycl/src/prefill/bmg_expert_window_walk.tpp` | NOT APPLICABLE | SYCL。 |
| 0106 | 29bc7cd2e | sycl stage Gemm::native operands Alchemist | `engine/sycl/src/prefill/gemm.dp.cpp` | NOT APPLICABLE | SYCL。 |
| 0107 | 8708b59b1 | Fuse INT8 gate/up + packed Qwen4 GGUF experts SYCL BMG | `engine/sycl/**`, `docs/INTEL.md` | NOT APPLICABLE | SYCL Battlemage。 |
| 0108 | dd7ea3e1a | ncx opt-in lossless temp>0 speculative Target Direct Sample | `engine/src/nemochonk/ncx/ncx_serve.inc`, `ncx_spec2.inc` | NOT APPLICABLE | ncx/nemochonk。 |
| 0109 | 112694e6c | ncx serialize pinned h_emb_raw reuse ev_emb_done H2D race | `engine/src/nemochonk/ncx/ncx_main.cu` | NOT APPLICABLE | ncx/nemochonk。 |

## 复核清单

- 109 个 TSV 顺序 hash 与 `git rev-list --reverse 715c2c3b1..03bfd7fa6` 前 109 项逐一比对：0 mismatch。
- 表内 109 行序号 0001–0109 连续；每行含 seq、hash、subject 简、key path、verdict、证据。
- 所有 `git show --stat --format=fuller <hash>` 已执行；关键候选（0035/0047/0053/0058/0061/0064/0065/0066/0067/0071/0072/0073/0076/0077/0078/0079/0081/0082/0084/0085/0101/0102）均另读定向 diff。
- 未运行构建/GPU；未修改 src、build-win、release、live 或其它 docs；未提交 commit。
