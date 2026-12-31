# Strata 提交逐条审计 — chunk-3（seq 219–327）

- 任务：`task-13`，只读审计 Strata v0.2.40（`715c2c3b1`）→ v0.2.47（`03bfd7fa6`）区间第 3 段。
- ninfer 基线：真实仓库 `H:\TeleAgentWorks\ninfer-4090-port\ninfer`，HEAD `b5ff43ab7`（审计期间工作树有 task-6..10 的未提交改动；本任务未改/未构建/未跑 GPU/未提交）。
- 输入：`.temp/strata-audit/chunk-3.tsv`，109 个提交（seq 219–327，`0219`–`0327`）。
- 方法：对每个提交执行 `git show --stat --format=fuller <hash>`（109 次全部落盘核对）；对可能触及
  Qwen4/CUDA/Windows/WDDM/MoE/GDN/QSA/spec/MTP/DFlash/expert/KV/quant/prefill/engine core 的提交
  （0312、0317、0323、0325、0276、0295、0291）再看定向 diff / combined diff，并对照 ninfer 现有实现与
  task-6..10 范围。仅凭路径即可判定为其它引擎/平台/前端/控制层的提交，依据其实际变更路径判为 NOT APPLICABLE。
- 计数：**PORT 0；CANDIDATE 1；ALREADY COVERED 1；NOT APPLICABLE 107；合计 109 行**。

## 结论摘要

**本 chunk 只有 1 个新的中等候选：`0312 f4206a902` 的 A3——streamed-KV 验证按 slot 预算主动分块（QSA）。没有新的高价值候选。**

- chunk 3 的主体是 Strata 的其他模型引擎与平台：hy4flash_gguf（CUDA/HIP/Metal/SYCL 四套，Hy4.1-Flash 独立模型）、
  nemochonk/ncx/ncsy（NemoChonk）、glimmer（Glimmer）、dsv41（DeepSeek-V4.1，ninfer 只在
  `engines/strata-dsv41` 原样 vendor 了官方独立引擎，不在本次 Qwen4 优化移植范围）、以及终端控制层/TUI/App/打包发行。
  ninfer 是单卡 CUDA 的 Qwen4 文本推理引擎（RTX 4090/sm_89，Windows/WDDM），这些路径在 ninfer 中没有对应实现。
- **`0276 256d58af5` 与 `0295 ba5423903` 是合并提交，不是 Qwen4 新代码的来源**：
  - `0276`（Merge origin/main into Qwen4 NVFP4 branch）：第一父 `9cdcf69f9`（seq 0182，chunk-2），第二父 `64056e7d7`
    （seq 0256，本 chunk）。相对第一父的 279 文件是主线 `b931c3063`（seq 0145）之后、`64056e7d7`（seq 0256）之前的
    变更，即 seq 0146–0256（chunk-2 的 0146–0218 + 本 chunk 的 0219–0256），均已审计；相对第二父的 114 文件来自
    `feat/qwen4-enginebuilder-nvfp4` 分支的 65 个提交，按 `rev-list --reverse` 顺序为 **seq 0017–0085（chunk-1）**。
    用 `git diff-tree -c` 核对，合并结果相对两个父都不同的唯一新增行在 `engine/src/prefill/prefill.cpp` 的 `idle()`：
    同步列表加入分支侧原有的 `m.aux_cs` 并保留主线侧的 `m.ple_copy`；合并后 `relayout()`/`idle()` 同时同步这两条流。这是 Strata 自己的
    Prefill 流对账，ninfer 的 prefill 没有这两条流（`aux_cs|ple_copy` 在 ninfer `src/` 0 命中），不是可移植特性。
  - `0295`（Merge PR #11014）：第一父 `464a7bde8`（seq 0285），第二父 `256d58af5`（seq 0276）。相对第一父的 114 文件
    **不是**合并提交自己的改动，而是上述分支 65 个提交（chunk-1 seq 0017–0085）与 `0276` 的最终树；combined diff
    只有 `engine/CMakeLists.txt`（`project(strata VERSION 0.1.96)` 与测试目标列表），没有自身代码改动。与 chunk-2 的
    `0182 9cdcf69f9` 合并提交同理，判 NOT APPLICABLE（内容已在别处审计）。
  - 因此 **Qwen4 NVFP4 / EngineBuilder 分支的候选必须从 chunk-1 的 seq 0017–0085 取**，chunk-3 不重复计新候选。
    给 lead 的交叉索引（**不是 chunk-3 的新增项**；以 chunk-1 审计结论为准）：通用/可能触及 sm_89 的子项有
    0042 `9df3daffe`（PrefillWorkspacePlan/DispatchPlan/MoeRunner 等纯 C++17 seam）、0043 `4a6a8f851`
    （DecodeWindowPlanner/SpeculativeController/WindowWidth/GraphBank seam）、0052 `305ef9f43`（SpeculativeController
    接 generate.cpp）、0058 `f90b0d333`（`STRATA_DF2_OVERLAP_CTX` T<=16 投机上下文图）、0059 `962c0f2e5`
    （Block-3 chaining / EV/suffix gates）、0061 `199e021f3`（`STRATA_PA_I8_GATED` QSA prompt-attn 0-ULP parity，
    与 task-9 同域）、0062 `61118d21c` + 0070 `144116daf` + 0078 `14aee6ba0`（QSA 两遍/单遍 FP16 selector，
    `sm_80+` opt-in）、0068 `ca073e49c` + 0065 `d5f9ea715` + 0073 `f69cf77d2` + 0080 `63a59b2a0`
    （DraftCopy JSON-v2、suffix drafter、raw-suffix guard、repeating-series/counter wide drafter）、0084 `d12889f91`
    （DraftPolicy lookup EMA 按请求重置，与 task-8 成本窗口/跨请求状态相关）。其中 0071 `513c633fe` 的
    `STRATA_PF_PRUNE_L39`/dyn QSA stride 与 0072 `c47540c1b`、0025–0028、0032 的 NVFP4/EngineBuilder/BW_BIG 默认项
    高度绑定 Qwen4 引擎与 sm_120，移植到 ninfer 需单独评估；本清单仅为去重提示，不在 chunk-3 记账。

### 新候选（task-6..10 之外）

1. **【中等】`0312 f4206a902`（A3）— streamed-KV verify 按 slot 预算分块 resolve/attend（QSA）**
   - Strata 改动：`engine/include/strata/kernels/kv_stream.hpp` 新增
     `kv_stream_max_rows_per_chunk(n_slots, cap, page_size)`（每 query 最多占 `ceil(cap/page_size)+2` 个 block，
     取 `n_slots / blocks_per_q` 行）；`engine/src/core/verify.cpp` 的 `Verifier::record_window()` 在 QSA
     streamed 路径把 `qsa_kv_resolve + qsa_decode_attn_batch` 按该行数分块执行（并修正 `max_pages_per_q` +1→+2）；
     `plan.groups` 对 9..16 宽窗口在无 exact wide kernel 时分两组，保证与 8-row greedy 逐位一致。
   - ninfer 对应：`src/ops/softmax_attention/qsa/kv_stream.*` 已有 resolver 及 `kv_stream_resolver_overflow`；
     `src/models/qwen3_8_flash/execution/qsa_layer.cpp:437-456` 的注释明确说 direct 分支“no resolver-overflow
     recovery”，多 token prefill/verify 选中块数超过 `n_slots` 时 resolver 写 `ctl[3]=1` 并全部退回 host 读取；
     现有对策是 **默认关闭** 的 `NINFER_QSA_TIER_DIRECT_GUARD`（union 超 slot 时改走 demand 路径）与 demand 路径的
     “单行组对半拆分”重试（`qsa_layer.cpp:925-1039`）。Strata A3 则把分块做进 verify 的固定 host 侧循环，不依赖
     overflow 回退，因而不破坏图捕获，且 `n_slots` 较小的 C4/C8 流式场景也能安全跑宽验证窗口。
   - 价值/风险：中等；纯 host 侧分块循环 + 一个纯函数，改动约 50–150 行；需与 ninfer 的 stream-plan、graph 捕获、
     QSA 层流式缓存接口对齐，并验证与现有 8-row / demand 路径逐位一致；不涉及 WDDM，也不依赖 sm_120。
   - 未覆盖：task-6（Tree-16 drafter 接线）、task-7（WDDM 预算）、task-8（MTP cost V2）、task-9（QSA prompt
     attention / 3a0641e4f 评估）、task-10（S4.5 batch-MTP）均未包含 streamed-KV verify 分块。
   - 建议归属：下一轮给 qsa-prompt（同一 QSA 目录）或新开一个只读 profile 小项；先确认 262K/C8 流式 QSA 下
     T>1 验证窗口是否实际触发 union > slots（用 `NINFER_QSA_TIER_DIRECT_GUARD=1` 对比日志/计数）。
   - 同一提交的 A4（16-row build 也默认 12-row lookup）与 A5（`--build-info`）：ninfer 没有 n-gram/suffix-draft
     lookup 路径（`lookup_max_t|lookup-max-t|lookup_draft` 在 `src/` 0 命中），CLI 也没有 `--build-info`
     （版本信息走自己的构建/发布渠道），均不适用；不构成候选。

### 容易被主题关键词误判、但经核对不构成新候选的项

- **`0323 15d570f1d`（qwen4-ctrl Wave 1 A1/A2/A25/C1/D1 defaults）**：只改 Strata 的 Python 启动器/控制层
  （`terminal/serve/qwen4_card_env.py` 新增、`qwen4_kind.py`、`strata_control/qwen4_family.py`、`shape_engine.py`、
  GitHub workflow 与测试），没有任何引擎/核函数代码。A1 表对单卡 24GB CUDA 只给出 A8
  `STRATA_NATIVE_DENSE_ARENA=1`（ninfer 没有 NativeDense arena，见 0325）与 A9 Windows 32GB RAM headroom 等
  Strata 启动器默认；A2 只把启动器强制写的 `--prefill 4096` 在 >=11.5GB CUDA 上改为 `auto`（ninfer 的
  `controller_recipe.h:230-425` 有自己的 prefill_chunk profile，并不存在 Strata 这条 4096 强制默认）；C1 是
  GGUF 菜单隐藏行；D1 的“非 Mac Qwen4 draft layer 给短词表”在 ninfer 已有更早的 two-tier/tier0 vocab
  （009bb3212 → task-3）。故判 NOT APPLICABLE（若 lead 要把 A2/A8 映射成 ninfer 默认值，前置是引擎侧本就没有
  对应机制；不作为本 chunk 候选）。
- **`0325 d6d4cb381`（core/native_dense A13/A8 #11588）**：只改 Strata 的 `NativeDense`（GGUF 稠密矩阵的
  `STRATA_Q8_PACKED/Q6_PACKED/Q45_PACKED` 第二份 packed 解码副本）：默认 `defer_packed=true`，等专家缓存定价并
  确认全部专家驻留后才 `materialize_packed_decode()`，否则跳过并保留专家槽；arena 分配失败时回退逐矩阵分配。
  ninfer 的 GGML 线性/专家路径直接读存储块（`src/ops/linear/ggml/ggml_linear.cu` 头注释“no dequantised copy
  of the weight”，`native_dense`/`native_q6_k_pack`/`STRATA_Q6_PACKED` 在 `src/` 0 命中），没有重复 packed
  副本、也没有 NativeDense arena；同一 A13 思路已在 task-5 条件评审 §2.8 第 3 项（#11214 packed Q6_K head）
  判为“不适用；若未来加 packed 副本值得借鉴”。故 NOT APPLICABLE，只把“全专家驻留/留足 reserve 才物化副本”
  留作未来设计参考。
- **`0317 afc468308`（Q8 HC ssp4 顺序锁 + Q8 startup check）**：task-2（ada-gdn）已明确评估该提交；port summary
  记录 ninfer 没有 Strata 的 Q8 HC（HC SoA Q8）路径，且 GDN TC/CONVL2 对应的 kernel 已在 ninfer 运行，task-2
  的落点是 `chunked/prepare.cu` 的逐位一致调度修改。故计 ALREADY COVERED（由 task-2 覆盖），不重复。
- **`0291 6b338e691`（hy4flash DFly drafter 去尾部 singleton 维）**：只改 `engine/src/hy4flash_gguf/dfly.cu` 的
  `DflyDrafter::bind` 对 target `token_embd/output` 形状校验；ninfer 的 DFlash2（`load/dflash2.cpp`、
  `execution/draft.cpp`、pack-native drafter）不校验 target token_embd/output 形状（`token_embd` 在相关源码 0 命中），
  不存在同一绑定检查，无可修路径。NOT APPLICABLE。
- **WDDM/pin 主题但按路径不属于 ninfer 的**：`0265 35ebed7dc`（hy4flash HIP 多块 UMA expert arena + Windows WDDM
  commit guard，仅 `hy4flash/run/hy4_gpu_model.hip.h`）、`0318 bfd25c26b`（glimmer 12GB WDDM graph capture OOM 保护
  与 SWA ring cliff，仅 `glimmer_engine.cu`/`glimmer_planner.hpp`）、`0315 70d8bb85a`（dsv41 的 cgroup/Windows
  commit RAM-store 定价与 DSpark CLI，仅 `dsv41/*`）、`0272 eaa3b5c82`（hy4flash GPU sampler 测试的 WDDM 同步）。
  ninfer 的 WDDM host pin/host KV/预算由 task-1 与 task-7 覆盖，本条目不重复计。
- **`0287 fe3c9554a`（hy4flash Q5_0/Q4_0/NVFP4 latent KV + elastic CUDA VMM）**：仅 hy4flash GGUF 的 SWA-ring latent
  KV 与对应 `mla_latent_attn.cu`；不是 ninfer 的 KV 架构。其中 “elastic VMM” 概念与 task-5 已评估的
  c2dd6efdb/4eb9306ab（VmmUnified/BankedSlabs，判不适用）同类，不新增。
- **`0293 99aef5b22` 中的 `engine/src/core/native_dense.cpp`（22 行 4D/trailing-1 形状接受）**：该提交主体是
  hy4flash_gguf 的 CPU/stream、decode_mv、AVX-512 VNNI；native_dense 的改动只是让 GGUF 稠密矩阵接受 trailing-1
  形状（配合 hy4flash IQ3_S/4D），ninfer 没有 NativeDense 类，NG。
- **`0280 0cf920432`（ncx: NVIDIA CUDA Stage 1&2 optimizations）**：虽然标题含 NVIDIA CUDA，但全部路径是
  `engine/src/nemochonk/ncx/*`（NemoChonk 引擎的 P03–P22，含 P08 优雅 OOM、P09 自动 conversation cache、
  P15 layer-major 预填充、P22 VictimLru 等）。ninfer 没有 ncx/nemochonk 模型实现与这套缓存/调度器，按路径
  NOT APPLICABLE；其通用 WDDM/缓存思路已由 task-1/7 的 ninfer 自有实现覆盖，不构成可直接移植的补丁。

## 逐提交账本（109 行）

| seq | hash | subject（短） | 关键变更路径 | 结论 | 证据 / 理由 |
|---|---|---|---|---|---|
| 0219 | bc1115312 | dsv41: --gpu-mode peer 非对称多卡 | engine/src/dsv41/ds4_main.cpp, ds4_model.cu, ds4_model.hpp | NOT APPLICABLE | 只改 dsv41 独立引擎的 `--gpu-mode peer`（GPU0 主干 + GPU1+ PeerDev 专家）；ninfer 单卡 Qwen4，无 dsv41 peer 路径。 |
| 0220 | 9ee024f87 | dsv41: --decode-graphs 捕获 decode 窗口 | engine/src/dsv41/ds4_main.cpp, ds4_model.cu, ds4_model.hpp | NOT APPLICABLE | 只改 dsv41 的 WindowGraphs 捕获/回放；ninfer 的 CUDA 图捕获在自己的 `program/graphs.cpp`，无 dsv41 引擎。 |
| 0221 | c8adaa689 | dsv41: peer 模式禁用 --decode-graphs | engine/src/dsv41/ds4_model.cu | NOT APPLICABLE | 只改 dsv41 `graph_window()` 的 `peer_devs.empty()` 条件；无 ninfer 对应路径。 |
| 0222 | 4a7e2f3ad | ncx: windows.h 后 undef PASCAL | engine/src/nemochonk/ncx/ncx_main.cu | NOT APPLICABLE | 只修 nemochonk/ncx 在 MSVC 的 `PASCAL` 宏冲突；ninfer 无 ncx 引擎。 |
| 0223 | d1bf24b9b | sycl: Xe2 Q4_K/Q5_K/Q6_K prefill v2 与 Q1_0 R=8 | engine/src/dsv41/sycl/*, engine/src/glimmer/sycl/* | NOT APPLICABLE | Intel Xe2 SYCL ESIMD 内核；ninfer 仅 CUDA（sm_89/sm_120）。 |
| 0224 | 458759ceb | nemochonk(sycl): Wave-2 Xe2 ESIMD prefill v2 等 | engine/src/nemochonk/sycl/ncsy/* | NOT APPLICABLE | 纯 SYCL/Xe2 的 ncsy 引擎内核与 ESIMD 预填充；ninfer 无 ncsy。 |
| 0225 | 6ab6fee30 | dsv41(sycl): Wave-2 Xe2 GRF128 ESIMD XMX | engine/src/dsv41/sycl/* | NOT APPLICABLE | 只改 dsv41 的 SYCL ESIMD 内核（XMX/GRF128）；非 CUDA。 |
| 0226 | 357f3ec3e | glimmer(sycl): Wave-2 Xe2 KV Q5_0 attn 等 | engine/src/glimmer/sycl/* | NOT APPLICABLE | 只改 glimmer 的 SYCL 内核；ninfer 无 glimmer。 |
| 0227 | 0dbc5b13d | sycl(q4-lite): Wave-2 Xe2 GRF128 verify GEMM 等 | engine/sycl/src/kernels/cuda/b70_xmx_esimd.dp.cpp, engine/sycl/src/prefill/esimd_moe.dp.cpp 等 | NOT APPLICABLE | 虽含 q4-lite 字样，实为 SYCL Xe2 ESIMD（b70_xmx）内核/ESIMD MoE；ninfer CUDA 不走 SYCL 目录。 |
| 0228 | d33ebce14 | packaging(sycl): Linux x86_64 SYCL AOT 包 | tools/packaging/*.py, build_sycl_linux.sh, check_release.py | NOT APPLICABLE | Strata 的 SYCL Linux 打包/校验脚本；与 ninfer 构建发行无关。 |
| 0229 | 200264325 | Release: Strata 0.2.42 / engine 0.1.94 | 版本/文档/packaging（33 文件） | NOT APPLICABLE | 纯版本号/文档/发布元数据。 |
| 0230 | 381ce2113 | tools(hy4_flash): DFly2.1/mmproj 转换器与 parity | tools/hy4_flash/convert_dfly21.py, convert_mmproj_hy41.py, verify_hy41_parity.py | NOT APPLICABLE | 仅 Hy4.1-Flash 的 Python 转换器/对拍工具；ninfer 无 hy4_flash 工具链。 |
| 0231 | 354d5d587 | serve(mcp): 修 nemochonk_feed 调用 | terminal/tools/strata_mcp.py | NOT APPLICABLE | 只改 Strata MCP 工具的 Intel Arc dsv41 分支；Python 控制层。 |
| 0232 | 9e8600945 | hy4flash_gguf: 统一 Hy4.1-Flash CUDA+CPU 引擎 | engine/src/hy4flash_gguf/*, include/strata/hy4flash_gguf/*（39 文件） | NOT APPLICABLE | 新建/扩展 Hy4.1-Flash GGUF 专属引擎（SWA ring KV、Engram、DFly2.1、Vision）；ninfer 是 Qwen4 文本引擎，无 Hy4 模型与这套 GEMM/专家内核。 |
| 0233 | 6ac0dd8f2 | metal(hy4flash): IQ3_XXS/grouped MoE 等 | engine/metal/src/hy4flash_gguf/*（29 文件） | NOT APPLICABLE | 只改 hy4flash 的 Apple Metal 引擎；ninfer 无 Metal。 |
| 0234 | c9a6a9a4c | hy4flash/sycl: 原生 Hy4.1-Flash SYCL 引擎 | engine/src/hy4flash/sycl/*（25 文件） | NOT APPLICABLE | Intel Xe2 SYCL 的 Hy4.1-Flash 引擎；非 ninfer 路径。 |
| 0235 | d820acd2a | hy4flash/sycl: PR #50903 delta checks | engine/src/hy4flash/sycl/* | NOT APPLICABLE | 只修 hy4flash SYCL 的 Engram eps/ple_mask/FP32 key_compressor；ninfer 无此模型。 |
| 0236 | d45549e00 | hy4flash(hip): 原生 Hy4.1-Flash HIP 引擎 | engine/src/hy4flash/run/*.hip.h, hy4_cpu_*.cpp, tools/hy4/build_hy4_hip_linux.sh | NOT APPLICABLE | 只改 AMD HIP hy4flash 引擎与构建脚本；ninfer 仅 CUDA。 |
| 0237 | 8d4341c29 | feat(hy41-flash): GGUF catalog/4-vendor control | app/host/*, terminal/serve/hy4_*、terminal/strata_control/*、terminal/setup.py | NOT APPLICABLE | Hy4.1-Flash 的目录替换、双后缀方言、4 厂商启动与 App/TUI UX；Python/前端控制层。 |
| 0238 | 9e81221bf | hy4flash/sycl: BF16→Q8_0 trunk 压缩 + LRU/SSD 流 | engine/src/hy4flash/sycl/sy_gguf_experts.cpp, sy_model.h | NOT APPLICABLE | 只改 hy4flash SYCL 的专家流式/trunk 压缩；ninfer 无对应 engine。 |
| 0239 | 5f82a64e5 | metal(hy4flash): shard1/ple_mask/SpecInfer/Q8 dense | engine/metal/src/hy4flash_gguf/dfly.cpp, engram.cpp, model.cpp | NOT APPLICABLE | 只改 hy4flash Metal 引擎；ninfer 无 Metal/DFly2.1。 |
| 0240 | 18241d7a2 | hy4flash/sycl: 接受 --parallel | engine/src/hy4flash/sycl/sy_main.cpp | NOT APPLICABLE | 只给 hy4flash SYCL CLI 加 `--parallel`；ninfer 无该引擎。 |
| 0241 | ed1355789 | hy4flash(hip): BF16→Q8_0 trunk 压缩 + HIP 构建 | engine/src/hy4flash/run/*.hip.h, hy4_cpu_gguf.h, hy4_gguf_loader.h | NOT APPLICABLE | 只改 hy4flash HIP 的加载/压缩/MTP 头；ninfer 仅 CUDA。 |
| 0242 | 315fa54c3 | feat(hy41-flash): C1 默认/并发/上下文档位 | app/host/*, terminal/strata_control/hy4_*.py, tests | NOT APPLICABLE | Hy4.1-Flash 的启动默认（C1/1M）与 App 并发选择器；控制层。 |
| 0243 | 058c03a53 | hy4flash(hip): vectorize 32-bit GGUF decode | engine/src/hy4flash/run/hy4_gguf_quant.hip.h | NOT APPLICABLE | 只改 AMD HIP 的 IQ2_XXS/Q6_K/Q3_K 解码加载；非 ninfer CUDA 量化路径。 |
| 0244 | d89ce8d04 | hy4flash(hip): DFly2.1 slot_scale/K=3 | engine/src/hy4flash/run/hy4_dfly2.hip.h, hy4_spec.hip.h | NOT APPLICABLE | 只改 hy4flash HIP 的 DFly2.1 drafter；ninfer 无 hy4flash/HIP。 |
| 0245 | 7f96e0359 | fix(hy41-flash): sampling aliases/CPU 线程/--draft off | terminal/serve/hy4_kind.py, terminal/strata_control/hy4_flash.py, tests | NOT APPLICABLE | Hy4.1-Flash 启动器的采样别名与量化 VRAM 预算（Python）；非 ninfer 引擎。 |
| 0246 | bdc6a0e0a | hy4flash/sycl: zero-spill Xe2 kernels + GPU MoE prefill | engine/src/hy4flash/sycl/*（17 文件） | NOT APPLICABLE | 只改 hy4flash SYCL ESIMD 内核/B70 修正；ninfer 无 SYCL。 |
| 0247 | 176a528cf | hy4flash(hip): IQ2/IQ3 LDS 缓存 + DFly VRAM 预留 | engine/src/hy4flash/run/hy4_gguf_quant.hip.h, hy4_engram.cpp, hy4_gpu_model.hip.h | NOT APPLICABLE | AMD HIP hy4flash 内核与 Shard-2 校验；与 ninfer 无关。 |
| 0248 | 9cf5a6cb1 | hy4flash_gguf(metal): arena 解包/DFly gather | engine/metal/src/hy4flash_gguf/dfly.cpp, forward.cpp, serve.cpp 等 | NOT APPLICABLE | 只改 hy4flash Metal 引擎；ninfer 无 Metal。 |
| 0249 | 6146f786b | nemochonk: 推荐 5 个 ISTA GSQ-RCO GGUF | app/host/*, terminal/serve/nemochonk_kind.py, terminal/strata_control/*, strata_mcp.py | NOT APPLICABLE | NemoChonk 模型目录/启动默认与 App/TUI 展示；控制层。 |
| 0250 | b07594a07 | nemochonk: 全 4 后端 IQ1_S + SYCL IQ3_S | engine/src/nemochonk/**（ncx/ncsy/metal/cpu，23 文件） | NOT APPLICABLE | 只改 NemoChonk 引擎的 IQ1_S 量化与 DMTP-5 代理头；ninfer 无 nemochonk/IQ1_S。 |
| 0251 | fbc5a083e | app/ui: 去掉 GSQ-RCO (bpw) 后缀 | app/host/src/lib/*catalog.ts, terminal/strata_control/nemochonk_family.py | NOT APPLICABLE | 纯 App/TUI 标签文案。 |
| 0252 | b5e16c7f3 | app/ui: 版本下拉详情精简 | app/host/src/components/VersionPicker.tsx, terminal/strata_control/nemochonk_family.py | NOT APPLICABLE | 纯 UI 文案。 |
| 0253 | 05fce66b9 | hy4flash_gguf: CUDA 6-arch + 长上下文图/indexer 修正 | engine/src/hy4flash_gguf/{attention,forward,indexer,dfly,decode_mv}.cu 等（15 文件） | NOT APPLICABLE | 标题含长上下文 graph/indexer，但路径全是 hy4flash_gguf（Hy4.1-Flash 引擎）；ninfer 的 Qwen4 QSA/indexer 与图路径是另一套。 |
| 0254 | 1e4384073 | nemochonk: 2-GPU peer/expert pool seed/drafter/seed | engine/src/nemochonk/**（ncx/ncsy/metal）, terminal/serve/server.py | NOT APPLICABLE | 只改 NemoChonk 的多卡 GGUF peer、先验池、DMTP drafter 与默认随机种子；ninfer 无 nemochonk。 |
| 0255 | b729ce462 | hy4flash HIP: DFly2.1 anchor/并行 Q8 加载 | engine/src/hy4flash/run/hy4_dfly2.hip.h, hy4_gpu_model.hip.h, hy4_spec.hip.h | NOT APPLICABLE | 只改 hy4flash HIP 引擎。 |
| 0256 | 64056e7d7 | nemochonk: <=32GB 独显 Vision 默认 CPU | terminal/strata_control/nemochonk_family.py, nemochonk_fit.py, tests | NOT APPLICABLE | 只改 NemoChonk Python 启动器的视觉编码器默认；控制层。 |
| 0257 | 9f4a45e89 | hy4flash HIP: RDNA3/4 verify WMMA cliff + LDS grid | engine/src/hy4flash/run/hy4_gguf_quant.hip.h | NOT APPLICABLE | AMD HIP 内核优化；ninfer 无此引擎/后端。 |
| 0258 | cee9622ca | Merge feat/hy41-flash: DFly2.1/mmproj 工具 | tools/hy4_flash/*.py | NOT APPLICABLE | 合并提交，只带入 Hy4.1-Flash 转换/对拍 Python 工具。 |
| 0259 | 8ded9d3f6 | Merge feat/hy41-cuda: CUDA Hy4.1-Flash 引擎 | engine/src/hy4flash_gguf/*, include/strata/hy4flash_gguf/*, tests | NOT APPLICABLE | 合并提交，带入 hy4flash CUDA 引擎（独立模型/权重/内核）；不是 Qwen4 引擎。 |
| 0260 | 053e2db33 | Merge feat/hy41-metal | engine/metal/src/hy4flash_gguf/* | NOT APPLICABLE | 合并提交，带入 hy4flash Metal 引擎。 |
| 0261 | aad7a9b92 | Merge feat/hy41-hip | engine/src/hy4flash/run/*.hip.h | NOT APPLICABLE | 合并提交，带入 hy4flash HIP 引擎。 |
| 0262 | 390c69191 | Merge feat/hy41-sycl | engine/src/hy4flash/sycl/* | NOT APPLICABLE | 合并提交，带入 hy4flash SYCL 引擎。 |
| 0263 | 335b465c1 | Merge feat/hy41-ctrl: Hy4.1 目录/4 厂商控制 | app/host/*, terminal/**（41 文件） | NOT APPLICABLE | 合并提交，带入 Hy4.1-Flash 控制层/启动器/UI。 |
| 0264 | 00f50020b | fix(hy41-flash): 对齐统一集成测试/CMake/--draft off | app/host, terminal 测试文件（5 文件） | NOT APPLICABLE | 只改 Hy4.1-Flash 的测试期望与显式 `--draft off`；非引擎。 |
| 0265 | 35ebed7dc | hy4flash(hip): 多块 UMA expert arena + Windows WDDM commit guard | engine/src/hy4flash/run/hy4_gpu_model.hip.h | NOT APPLICABLE | 只改 hy4flash HIP 的 UMA 专家 arena/Windows WDDM 提交守卫；ninfer 的 WDDM 预算由 task-1/7 自有实现覆盖，无 hy4flash。 |
| 0266 | 5b71fcd80 | feat(hy41-flash): 固定 companion repo/DFly2.1/Vision 拉取 | terminal/data/hy4-sources.json, setup.py, strata_control/hy4_gguf.py, strata_mcp.py | NOT APPLICABLE | 只改 Hy4.1-Flash 的下载/安装与 MCP 清单；Python 控制层。 |
| 0267 | 1fc7ca502 | feat(hy41-flash): Plan-2 P0 control/serve/ISA/Spark/Metal | terminal/serve/*, terminal/strata_control/*, engine/metal/src/hy4flash_gguf/experts.h, tools/check_isa_guard.py | NOT APPLICABLE | Hy4.1-Flash 的控制层/启动器/Spark/Metal 修复；仅一个 Metal experts.h 动态 arena 尺寸。 |
| 0268 | 69344ff4f | feat(hy41-flash): CUDA Plan-2 P0 修复与 quick-win | engine/src/hy4flash_gguf/*（attention, conversation_cache, forward, gpu_sampler, dfly_loop, window_supply 等）, tests | NOT APPLICABLE | 只改 hy4flash GGUF CUDA 引擎（投机窗口热更新、取消、ConversationCache、GPU 采样、SWA scratch）；ninfer 的 sampler/缓存/窗口是另一套架构。 |
| 0269 | 3c6f2fb46 | fix(hy41-flash): 多代 NVIDIA 支持/预填充/自动 Q8 KV | engine/src/hy4flash_gguf/attention.cu, engine.cpp, forward.cu | NOT APPLICABLE | 只改 hy4flash GGUF CUDA 引擎的架构支持、layer-major prefill 与 KV 量化默认。 |
| 0270 | 2854efb91 | Merge feat/hy41-plan2-ctrl | terminal/*, engine/metal/src/hy4flash_gguf/experts.h | NOT APPLICABLE | 合并提交，带入 hy4flash Plan-2 控制层/启动器改动。 |
| 0271 | ed57a513d | Merge feat/hy41-plan2-cuda | engine/include/strata/hy4flash_gguf/*, engine/src/hy4flash_gguf/*, tests | NOT APPLICABLE | 合并提交，带入 hy4flash CUDA Plan-2 改动。 |
| 0272 | eaa3b5c82 | test(hy41-flash): Windows WDDM 下默认流 H2D 同步 | engine/tests/hy4flash_gguf/gpu_sampler_test.cpp | NOT APPLICABLE | 只改 hy4flash 的 GPU sampler 单测（Windows WDDM 同步）；不是 ninfer 测试/采样器。 |
| 0273 | 8577465b0 | test(hy41-flash): serve 测试期望对齐 | terminal/serve/test_*.py | NOT APPLICABLE | 只改 Hy4.1-Flash 的 Python serve 测试。 |
| 0274 | 233eb7cfe | Release: Strata 0.2.43 / engine 0.1.95 | 版本/文档/packaging（33 文件） | NOT APPLICABLE | 纯版本号/文档/发布元数据。 |
| 0275 | 231b5bd87 | hy4-flash: strata-hy4 --version/CLI 对齐/引擎解析 | engine/*hy4* main.cpp, engine/cmake/hy4_flash_gguf.cmake, terminal/* | NOT APPLICABLE | 只改 Hy4.1-Flash 的 CLI/版本/启动器解析。 |
| 0276 | 256d58af5 | Merge origin/main into Qwen4 NVFP4 branch and reconcile prefill stream and memory accounting | 合并（第一父 9cdcf69f9，第二父 64056e7d7）；combined diff 仅 engine/src/prefill/prefill.cpp 及 9 个双方都改的文件 | NOT APPLICABLE | 纯集成合并 + Strata Prefill 流对账：相对第一父的 279 文件是主线 seq 0146–0256（chunk-2 0146–0218 + 本 chunk 0219–0256）已审计；相对第二父的 114 文件是分支 65 提交（chunk-1 seq 0017–0085）。`git diff-tree -c` 显示合并结果相对两父都不同的唯一新增行在 `prefill.cpp` 的 `idle()`（加入分支侧的 `m.aux_cs`，合并后 `relayout()`/`idle()` 同时同步 `m.aux_cs` 与主线侧 `m.ple_copy`）；ninfer prefill 无这两条流（`aux_cs|ple_copy` 0 命中），不是可移植特性。分支候选见 chunk-1 seq 0017–0085，本 chunk 不重复计。 |
| 0277 | e41448b45 | hy4flash(cuda): 12GB–96GB 预填充吞吐优化 | engine/src/hy4flash_gguf/{forward,attention,engine,engram_layer,mat,prefill_moe}.cu, pgemm/*, arch_tuning.hpp | NOT APPLICABLE | 只改 hy4flash GGUF 的 CUDA 预填充/层主调度/Engram/MLA 投影；与 ninfer 的 Qwen4 prefill 规划/kernels 无对应。 |
| 0278 | 5a390ff9c | hy4-flash: setup 菜单路由到 GGUF + TUI 磁盘统计 | terminal/setup.py, terminal/strata_cli/launch/catalog.py, tools/test_setup_hy4.py | NOT APPLICABLE | 只改 Hy4.1-Flash 安装菜单与 TUI 统计。 |
| 0279 | 0f97bb8b3 | ncx(hip): RDNA3.5/4 GSQ-RCO P03/P05/... 优化 | engine/src/nemochonk/ncx/*（11 文件） | NOT APPLICABLE | 只改 AMD HIP 的 ncx（NemoChonk）内核/服务；ninfer 无 ncx。 |
| 0280 | 0cf920432 | ncx: NVIDIA CUDA Stage 1&2 优化（P03,P06-P10,P13,P15,P17,P20,P22） | engine/src/nemochonk/ncx/*（9 文件） | NOT APPLICABLE | 虽为 CUDA，但全部是 NemoChonk/ncx 引擎的采样、预填充、专家 LRU、serve 路径；ninfer 无 ncx 模型/缓存/调度器，其 WDDM/缓存由 task-1/7 自有实现覆盖。 |
| 0281 | d41b6721a | ncsy: P11+P25 Intel Arc Pro B70 优化 | engine/src/nemochonk/sycl/ncsy/*（8 文件） | NOT APPLICABLE | 只改 Intel SYCL 的 NemoChonk（ncsy）引擎；非 ninfer。 |
| 0282 | 16b9456da | nemochonk(metal): Stage 1&2 GSQ-RCO 优化 | engine/src/nemochonk/pack/metal/nc_engine.mm, nc_kernels.metal | NOT APPLICABLE | 只改 NemoChonk Metal 后端；ninfer 无 Metal。 |
| 0283 | e88329f1a | nemochonk: P01 re-pin/P04 drafter/P08 OOM/P11/P14 | app/host/src/lib/nemochonk-catalog.ts, terminal/serve/server.py, terminal/setup.py, terminal/strata_control/nemochonk_*.py, tests | NOT APPLICABLE | NemoChonk 的模型目录、启动器、serve 文案与体积适配；Python/前端控制层，无引擎代码。 |
| 0284 | 3cc82e5a4 | Release: Strata 0.2.44 / engine 0.1.96 | 版本/文档/packaging（29 文件） | NOT APPLICABLE | 纯版本号/文档/发布元数据。 |
| 0285 | 464a7bde8 | launch: 修 NemoChonk/Hy4.1-Flash/DeepSeek-V4.1 下载 | terminal/setup.py, terminal/strata_cli/launch/{catalog,cmd,modelstate,runner,settings}.py, tests | NOT APPLICABLE | 只改 Strata TUI/CLI 的下载器；Python 启动层。 |
| 0286 | c63a1b4f0 | hy4flash: 15 格式量化覆盖/IQ4_NL Engram/nextn/F32 indexer | engine/src/hy4flash_gguf/{forward,indexer,decode_mv,prompt_gemm,dense_gemm}.cu, include/strata/hy4flash_gguf/* 等（12 文件） | NOT APPLICABLE | 只改 hy4flash GGUF 引擎的量化/Engram/indexer；ninfer 的 Qwen4 量化与 GGUF 线性路径不同。 |
| 0287 | fe3c9554a | hy4flash: Q5_0/Q4_0/NVFP4 latent KV + --elastic CUDA VMM | engine/src/hy4flash_gguf/kv_cache.cu, attention.cu, include/strata/hy4flash_gguf/kv_cache.hpp, engine/src/kernels/cuda/mla_latent_attn.cu 等 | NOT APPLICABLE | 只面向 hy4flash 的 SWA-ring latent KV 与 MLA latent attention；ninfer 无该 KV 架构/模型。elastic VMM 概念与 task-5 已判不适用（c2dd6efdb/4eb9306ab）同类。 |
| 0288 | bc15f41f1 | hy4flash vision/tests: Q8_0 mmproj/MSVC 预处理器/单测 | engine/cmake/hy4_flash_gguf.cmake, engine/src/hy4flash_gguf/vision_gguf.cu, engine/tests/hy4flash_gguf/hy41_unit_test.cpp | NOT APPLICABLE | 只改 hy4flash 的视觉投影与单测/构建开关。 |
| 0289 | 546677219 | hy4flash: 活动 CUDA1 PeerDev MoE + auto-mmap Engram | engine/src/hy4flash_gguf/forward.cu, engine.cpp, engram_io.cpp, own/peer_tier.hpp, arch_tuning.hpp | NOT APPLICABLE | 只改 hy4flash 的多卡 PeerDev 专家与 Engram mmap 策略；ninfer 目标单卡 RTX 4090。 |
| 0290 | 95101c86d | hy4flash: peer CPU-miss 顺序/decode 图/heat-sort/peer promotion | engine/src/hy4flash_gguf/forward.cu, engine.cpp, arch_tuning.hpp | NOT APPLICABLE | 只改 hy4flash 多卡 peer 路径与预填充；与 ninfer 无关。 |
| 0291 | 6b338e691 | hy4flash dfly: 去 target token_embd/output 尾部 singleton 维 | engine/src/hy4flash_gguf/dfly.cu | NOT APPLICABLE | 只改 hy4flash_gguf `DflyDrafter::bind` 的形状校验；ninfer 的 DFlash2（load/dflash2.cpp、execution/draft.cpp、pack-native drafter）不绑定/校验 target token_embd/output 形状（`token_embd` 相关源码 0 命中），不存在同一检查。 |
| 0292 | e91071ca9 | hy4flash: 活动 CUDA1 PeerDev 接入 window_supply | engine/src/hy4flash_gguf/window_supply.inc | NOT APPLICABLE | 只改 hy4flash 的 DFly2.1 投机验证窗口供给与 CUDA1 peer；ninfer 无该引擎。 |
| 0293 | 99aef5b22 | hy4flash: DFly2.1 CPU/stream 修正/zero-spill decode_mv/AVX-512 VNNI | engine/src/hy4flash_gguf/**（约 33 文件）+ engine/src/core/native_dense.cpp（22 行） | NOT APPLICABLE | 主体是 hy4flash GGUF 的 CPU/GPU 解码、DFly2.1 与 AVX-512 内核；唯一共享文件 `native_dense.cpp` 只让 GGUF 稠密矩阵接受 trailing-1/4D 形状，ninfer 无 NativeDense 类（`native_dense` 0 命中）。 |
| 0294 | 430b35f79 | Merge PR #11646（hy4flash 15 格式/KV/VMM/PeerDev/DFly2.1） | engine/src/hy4flash_gguf/**, engine/src/kernels/cuda/mla_latent_attn.cu, engine/src/core/native_dense.cpp, terminal/tools/*, tests | NOT APPLICABLE | 合并提交，只带入 PR #11646 的 hy4flash 引擎/工具改动（其父提交 286–293 已逐条审计）。 |
| 0295 | ba5423903 | Merge PR #11014: Qwen4 NVFP4 sm_120 prefill/decode uplift and EngineBuilder seams | 合并（第一父 464a7bde8，第二父 256d58af5）；combined diff 仅 engine/CMakeLists.txt | NOT APPLICABLE | 纯合并：相对第一父的 114 文件是分支 65 提交（chunk-1 seq 0017–0085）与 0276 的最终树，不是合并自身新增；combined diff 只有 `engine/CMakeLists.txt`（`project(strata VERSION 0.1.96)` 与测试目标列表），无自身代码。与 chunk-2 的 0182 合并提交同理；Qwen4 NVFP4/EngineBuilder 候选请取 chunk-1 seq 0017–0085（交叉索引见本文件“结论摘要”）。 |
| 0296 | 952895e10 | glimmer(sycl): Arc Pro B70 BMG 优化与 parity 栈 | engine/src/glimmer/sycl/*（8 文件） | NOT APPLICABLE | 只改 glimmer 的 Intel SYCL 内核/测试；ninfer 无 glimmer/SYCL。 |
| 0297 | 1441e7601 | dsv41(metal): 打包构建内查找自带 shader | engine/metal/src/dsv41/*, engine/metal/CMakeLists.txt | NOT APPLICABLE | 只改 dsv41 的 Apple Metal shader 查找/打包；ninfer 无 Metal。 |
| 0298 | 02ae10520 | dsv41: 相对 Metal shader 覆盖路径解析 | engine/metal/src/dsv41/ds4_msl.h | NOT APPLICABLE | 只改 dsv41 Metal shader 覆盖路径；与 ninfer 无关。 |
| 0299 | 1fb4d4a94 | dsv41: 消除 CUDA kernel 栈溢出 + 向量化 vision 行操作 | engine/src/dsv41/ds4_kernels.cu, ds4_iq.cu, ds4_gguf.cu, ds4_vision.cu | NOT APPLICABLE | 只改 dsv41 独立引擎的 CUDA 内核（finish/hc/xfer/sparse_attn/set_kernel/vision）；ninfer 的 Qwen4 内核/QSA/视觉路径不是这套代码（dsv41 仅以官方独立引擎 vendor 在 engines/strata-dsv41）。 |
| 0300 | 4a4b57f40 | dsv41: 可中止多卡 chunk unwind + 主错误上报 | engine/src/dsv41/ds4_model.cu, ds4_chunk_unwind.hpp, CMakeLists.txt, tests/dsv41 | NOT APPLICABLE | 只改 dsv41 多卡 `forward_chunks()`/`run_dev_chunks()` 的取消与错误选择；ninfer 单卡，无 dsv41 调度路径。 |
| 0301 | 8c94d5a4e | dsv41: prefill/decode 交错、混合租户 spec 隔离、runaway guard | engine/src/dsv41/ds4_main.cpp, ds4_sched.hpp, CMakeLists.txt, tests/dsv41 | NOT APPLICABLE | 只改 dsv41 的 serve 调度（DS4_INTERLEAVE_MIN_REM/DS4_SPEC_MIXED_ISOLATE/DS4_RUNAWAY_GUARD）与对应纯 CPU 测试；ninfer 的 serve/loop/调度是独立实现。 |
| 0302 | 62299bd84 | glimmer(cuda): staged KV 用线性 BM128 索引 | engine/src/glimmer/glimmer_engine.cu | NOT APPLICABLE | 只改 glimmer 引擎的 staged KV 路径；ninfer 无 glimmer。 |
| 0303 | fcedd8fe5 | glimmer(cuda): 按设备提升 BM=128 prefill SMEM | engine/src/glimmer/glimmer_flash_attn_tc.cuh | NOT APPLICABLE | 只改 glimmer CUDA 的 prefill SMEM 限制；与 ninfer 内核无关。 |
| 0304 | 7b61666bf | glimmer(hip): 尊重 --draft-k 7 | engine/src/glimmer/hip/glimmer_hip_engine.cu | NOT APPLICABLE | 只改 glimmer HIP 的 draft-k 回退；ninfer 无 glimmer/HIP。 |
| 0305 | 440283f56 | glimmer(hip): RDNA2 opt-in one-wave dot2 attention | engine/src/glimmer/hip/glimmer_hip_engine.cu, glimmer_hip_prompt_attn_rdna2.cuh | NOT APPLICABLE | AMD RDNA2 的 glimmer 注意力内核；ninfer 无 HIP/ROCm 路径。 |
| 0306 | a38f487f6 | glimmer(vision): CUDA/HIP 视觉编码器层常驻 GPU | engine/src/glimmer/glimmer_vision*、glimmer_vision_tower.cuh、tests | NOT APPLICABLE | 只改 glimmer 的视觉塔（图片编码器）；ninfer 的视觉路径在 `src/models/common/text_arch/execution/vision.*`，与该实现无关。 |
| 0307 | fb86667da | dsv41(hip): 部分 WMMA attention tile 未用行清零 | engine/src/dsv41/ds4_kernels.cu, tests/dsv41/ds4_q10_cuda_test.cu | NOT APPLICABLE | 只修 dsv41 HIP 的 `sparse_attn_wmma_kernel` 部分 tile 未初始化；ninfer 无 dsv41/WMMA 该路径。 |
| 0308 | 852af5d76 | nemochonk(ncx): k_iq_tc_w1 累加器留寄存器 | engine/src/nemochonk/ncx/ncx_iq_experts.cuh | NOT APPLICABLE | 只改 ncx（NemoChonk）的 IQ 专家内核；ninfer 无 ncx。 |
| 0309 | 5489e2e2d | ncx: pageable RAM tier 活跃时 spec verify 保留 CPU experts | engine/src/nemochonk/ncx/ncx_main.cu | NOT APPLICABLE | 只改 ncx 引擎的 pageable RAM tier 判定；ninfer 的专家驻留/主机层是自有设计（task-1/7 在跟进），无此开关。 |
| 0310 | c24eebc65 | ncx(hip): 放宽 RDNA3/4 DPP 宏保护 | engine/src/nemochonk/ncx/ncx_hip_dpp.cuh | NOT APPLICABLE | 只改 ncx HIP 的 gfx11/gfx12 编译宏；ninfer 无 HIP。 |
| 0311 | 2c162dc21 | ncx(hip): 128 线程并行 verify grouper + 分块 K<=12288 GEMV | engine/src/nemochonk/ncx/ncx_hip_experts_dedup.cuh, ncx_hip_iq.cuh | NOT APPLICABLE | AMD HIP 的 ncx 专家去重/量化 GEMV；ninfer 无 ncx/HIP。 |
| 0312 | f4206a902 | core/sycl: 分块 streamed KV verify、启用引擎 12-row lookup、--build-info（A3/A4/A5） | engine/include/strata/kernels/kv_stream.hpp, engine/src/core/verify.cpp, engine/include/strata/core/lookup_default.hpp, engine/src/program/generate.cpp, engine/sycl/src/{core/verify,program/generate}.cpp 等 | CANDIDATE | **A3**：新增 `kv_stream_max_rows_per_chunk(n_slots,cap,page_size)` 并在 `Verifier::record_window()` 的 QSA streamed 路径按块执行 `qsa_kv_resolve + decode_attn`（同时 `max_pages_per_q` +1→+2、9..16 行宽窗口分组），使宽验证窗口不超 `n_slots`、不触发 resolver overflow。ninfer 已有 `kv_stream_resolver_overflow` 与 qsa_layer 的 demand 路径溢出处拆分（`qsa_layer.cpp:925-1039`），但 direct/图捕获分支明确“no resolver-overflow recovery”（`:437-456`），只靠默认关闭的 `NINFER_QSA_TIER_DIRECT_GUARD` 改走 demand；A3 的 host 侧固定分块可把这项安全性做进 verify/图路径。中等候选（约 50–150 行 + 单测），未在 task-6..10 范围。**A4**（16-row build 默认 12-row lookup）与 **A5**（`--build-info`）不适用：ninfer 无 lookup/suffix-draft 路径，CLI 亦无该参数。 |
| 0313 | 4969776e0 | ncx(rdna2): HIP_R_16F HHS trunk 与融合 128 行 GM=16 IQ prefill | engine/src/nemochonk/ncx/ncx_hip_iq.cuh, ncx_kernels.cu, ncx_kernels.hpp, ncx_main.cu | NOT APPLICABLE | 只改 ncx 的 RDNA2 HIP 内核；ninfer 无 ncx/HIP。 |
| 0314 | a03eae4b8 | dsv41(sm120): 选择性 Blackwell Wave 2 集成桥 scaffold | engine/src/dsv41/ds4_sm120_bridge.cuh | NOT APPLICABLE | 只新增 dsv41 的 sm_120 桥接头文件；ninfer 无 dsv41 sm_120 内核路径。 |
| 0315 | 70d8bb85a | dsv41: DSpark CLI 顺序、cgroup/commit RAM-store 定价、sm_86 lane probe | engine/src/dsv41/ds4_main.cpp, ds4_model.cu, ds4_experts_rule.hpp, ds4_store.hpp, ds4_iq.cu, tests/dsv41 | NOT APPLICABLE | 只改 dsv41 的 CLI/cgroup/Windows commit RAM-store 定价与 DSpark 探测；ninfer 的主机预算由 task-1/7 的 `host_arena_budget.h`/`model_instance.cpp` 负责，无 dsv41 DSpark/ExpertStore。 |
| 0316 | 57f7777fa | ncx: 2-GPU peer capture 冻结修复 + PEER-POOL 自动回退 | engine/src/nemochonk/ncx/*（6 文件） | NOT APPLICABLE | 只改 ncx 的多卡 peer 捕获/回退；ninfer 单卡。 |
| 0317 | afc468308 | cuda/fused_gr: 锁 Qwen4 Q8 HC ssp4 顺序 + Q8 启动检查（A6） | engine/src/kernels/cuda/fused_gr.cu, tools/test_hc_soa128_contract.py | ALREADY COVERED | task-2（ada-gdn）已明确评估并覆盖该提交；port summary 记录 ninfer 无 Strata 的 Q8 HC（HC SoA Q8）路径，GDN TC/CONVL2 对应 kernel 已在运行，task-2 实际落点是 `chunked/prepare.cu` 的逐位一致调度改动。不重复计。 |
| 0318 | bfd25c26b | glimmer: Strix Halo UMA、BwSmall、2-GPU serve、WDDM 12GB graph OOM、SWA ring cliff | engine/src/glimmer/glimmer_engine.cu, glimmer_planner.hpp, hip/glimmer_hip_engine.cu | NOT APPLICABLE | 全部在 glimmer 引擎；其中 #11509 的 WDDM 12GB 图捕获保护只针对 glimmer 的图预热/捕获，ninfer 的 WDDM 预算在 task-1/7，不重复计。 |
| 0319 | 431060661 | nemochonk: vision OOM/cancel/cache、PCIe/CPU 探测、Arc B580 CPU MoE、GGUF dtype 消息 | engine/src/nemochonk/**（ncx/ncsy/nc_engine.cu, ncx_vision*, ncx_serve.inc 等 9 文件） | NOT APPLICABLE | 只改 NemoChonk 的视觉/探测/CPU MoE/serve；ninfer 无 nemochonk。 |
| 0320 | bebc54a5e | fix(control): proxy tunnel pool key/key masking/HF_ENDPOINT/CLI/setup | terminal/setup.py, terminal/strata_cli/launch/*.py, terminal/strata_control/*.py, terminal/tools/strata_mcp.py | NOT APPLICABLE | Strata 控制层/下载器/CLI 的 Python 修复；与 ninfer 运行时无关。 |
| 0321 | 5ccfd137c | fix(host,packaging): 聊天分页、Glimmer legacy load、Win HIP dsv41 kpack、ROCm axes | app/host/server/*.mjs, tools/packaging/build_hip_linux.sh, tools/packaging/dsv41/*.py | NOT APPLICABLE | 只改 Strata App host 服务与 Linux HIP/dsv41 打包脚本；ninfer 无 desktop host/该打包链。 |
| 0322 | 40caa7f12 | fix(serve): markup hold、reasoning restore、vision budget alias、PR #11650/#11651 | terminal/serve/*.py, docs/DETAILS.md, terminal/serve/test_v0245_serve_fixes.py | NOT APPLICABLE | 只改 Strata 的 Python serve 网关/方言/推理恢复；ninfer 的 C++ serve 与协议实现是独立代码。 |
| 0323 | 15d570f1d | feat(qwen4-ctrl): Wave 1 A1/A2/A25/C1/D1 默认与 CI | terminal/serve/qwen4_card_env.py（新）, qwen4_kind.py, terminal/strata_control/qwen4_family.py, shape_engine.py, .github/workflows/*, tests | NOT APPLICABLE | 纯 Strata Python 启动器/控制层默认与 CI：A1 按卡环境表（24GB 单卡 CUDA 只涉及 A8 `STRATA_NATIVE_DENSE_ARENA=1`，ninfer 无该 arena；A9 32GB RAM headroom 等）、A2 把启动器强制的 `--prefill 4096` 在 >=11.5GB CUDA 改为 `auto`（ninfer 的 `controller_recipe.h` 自有 prefill_chunk profile，无这条强制 4096）、A25 容器自动更新退出、C1 隐藏 GGUF 行、D1 非 Mac draft 词表（ninfer 的 two-tier/tier0 vocab 来自 009bb3212/task-3）。无引擎/内核代码，不构成新候选；仅提示 A2/A8 若映射需先有引擎侧机制。 |
| 0324 | 5570537df | metal: M2 GEMV_DECODE_ONCE、pressure-1 驱逐、24GB OOM、stream slot、v6tg 多 prompt | engine/metal/kernels/moe_mm.metal, engine/metal/src/engine/prompt_chain.inc, stream.cpp, window.cpp, mtl_rt.mm | NOT APPLICABLE | 只改 Apple Metal 引擎；ninfer 无 Metal。 |
| 0325 | d6d4cb381 | core/native_dense: 推迟重复 packed decode 副本直到专家缓存确定，并加 arena 回退（A13/A8） | engine/include/strata/core/native_dense.hpp, engine/src/core/native_dense.cpp, engine/src/program/generate.cpp | NOT APPLICABLE | 只面向 Strata `NativeDense` 的 GGUF 稠密矩阵重复 packed 副本（`STRATA_Q8_PACKED/Q6_PACKED/Q45_PACKED`）：默认 `defer_packed`，等 `xcache.slots() >= layers*experts` 且留足 reserve 后 `materialize_packed_decode()`；arena `cudaMalloc` 失败回退逐矩阵分配。ninfer 的 GGML 线性直接读存储块（`ggml_linear.cu` 无 dequantised copy），无 native_dense 类/packed 重复副本/arena（`native_dense|native_q6_k_pack|STRATA_Q6_PACKED` 在 `src/` 0 命中）；A13 策略已在 task-5 条件评审 §2.8 第 3 项判不适用。仅把“全专家驻留 + reserve 满足才物化副本”留作未来设计参考。 |
| 0326 | 234bd58de | glimmer(volta): 消除 split-K 非确定性 atomicAdd + sm_70 packing flags | engine/src/glimmer/glimmer_model.hpp, glimmer_tiles70.cu, glimmer_v70.cu | NOT APPLICABLE | 只改 glimmer 的 Volta sm_70 内核/打包开关；ninfer 目标 sm_89/sm_120，且无 glimmer。 |
| 0327 | 24ca4257d | ncx: shared-key window DSA indexer（T=2..8）+ stride-16 filtered WMMA Top-K | engine/src/nemochonk/ncx/ncx_dsa_prefill.cuh, ncx_kernels.cu, ncx_kernels.hpp, ncx_main.cu | NOT APPLICABLE | 只改 NemoChonk/ncx 引擎的 DSA indexer 与 HIP/WMMA Top-K；ninfer 的 QSA indexer/稀疏注意力在 `src/ops/softmax_attention/qsa/`，与该实现无共享代码。 |
