# Qwen4-35B-A3B / Qwen4 DFlash2+MTP：Strata 上游移植审计与移植清单

> 审计时间：2026-12-09 晚。上游仓库 `Niko1221/Strata`（public，MIT）。
> 本地参照：`H:\TeleAgentWorks\.temp\strata-official` = `8db8753d5`（release prep 0.1.71，2026-11-28）。
> 上游现状：`main` = `3c18849d1ec6a9d737c05a691b0f339f502da6e5`（2026-12-08，0.2.x 线）。
> 差距：**2201 commits / 文件 +1666 −922**（本地 8,593 文件 → 上游 9,337 文件）。
> 本文件是"移植什么、为什么、按什么顺序、怎么验收"的唯一清单；逐项完成后回填状态与提交号。

## 0. 结论

1. **要 180–250 tok/s 的 decode，必须移植上游新的 `q4_lite` 专用引擎路径，而不是继续在默认 `text_arch` 引擎上调参。**
   上游 0.1.71 只有 `engine/include/strata/core/geometries/q4_lite.hpp` 一个几何声明；0.1.73 起新增了整套
   **q4lite 引擎**（`engine/src/q4lite/` 143 个源文件，`engine/include/strata/q4lite/` 3 个头文件），
   架构是 **Mode A：所有专家常驻 VRAM** + PLE/engram 表从 GGUF shard-2 流式读 + MTP 草稿层。
2. **同级硬件的上游参考已经存在**（同一块 RTX 4090、同一模型族、IQ3_XXS）：
   | 项 | 无 MTP（`--spec 2`） | 有 MTP（`--spec 4 --spec-min-p 0.5 --mtp rt`） |
   |---|---|---|
   | short chat decode | **204.8 tok/s**（203.0–207.4） | **257.5 tok/s**（233.4–311.0） |
   | agent decode | 202.1 tok/s | 256.0 tok/s |
   | 4K fresh prompt | **4,773 tok/s** | 4,806 tok/s |
   | 16K fresh prompt | 5,416 tok/s | **5,402 tok/s** |
   | 配置 | q4_lite 几何引擎、`-DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON -DCMAKE_CUDA_ARCHITECTURES=89`、CUDA 13.1、VS2022；IQ3_XXS trunk（10,240 专家 = 13.2 GiB 全驻留）+ PLE IQ4_NL 流式 + `--expert-cache auto --prefill 4096 --vram-reserve-mib 700` | 同左 + `mtp_qwen4_rt.py` 生成的 MTP runtime（1.96 GB VRAM） |
   来源：`docs/bench-results/2026-12-04-community-rtx-4090-qwen4-35b-a3b-iq3-xxs-iq3xxs/README.md`
   （跑分日 2026-12-04，Strata 0.1.73 / PR #7774）。这直接支撑用户目标 **decode 180–250、prefill >5,000**：
   180–250 是"无 MTP～有 MTP"区间，>5,000 对应 16K prompt 口径（4K 口径的上游值是 4,806）。
3. **本机现状（ninfer 默认引擎 + 35B v17 UD-Q4_K_XL）离目标还很远**：decode 36.7 tok/s、prefill 25.6 tok/s
   （登记册 P10.3 历史行）。根因不是调参：Q4_K_XL 的 10,240 个专家约 **18.5 GiB**，加 dense/attn/hc 后
   **装不进 24 GB VRAM**，只能走宿主流式，永远到不了 200+。⇒ 目标路线必须是 **IQ3_XXS trunk（13.2 GiB 专家
   全驻留）+ PLE 流式 + MTP**。
4. 用户第 2 点（Qwen4 新增 dflash2/MTP 专有逻辑）在上游都有对应更新，且和我们现有实现（基于 0.1.71 的
   Flash-Next 布局）**不兼容**：Qwen4 的 MTP 是 `blk.40 + nextn.*`（不是 Flash-Next 的 `fc_*`），DFlash2 需要
   `tap=block-input`（Qwen4/RadixArk 训练口径）与新 attention mode/mask。详见 §4.E/F。
5. **建议策略：先"造参考"再"移植"**（§5 选项 C→A）：先用上游源码在本机 build 一个 q4_lite 参考二进制，
   用它验证 IQ3_XXS 转换、MTP runtime、200+ tok/s 与正确性；确认配方后再把 q4lite 引擎纳入 ninfer
   （作为新的 `ninfer-q4lite` 引擎目标或并入现有 app 层），最后做 sm89/CUDA 13.5 专项调优。
   直接在主 `text_arch` 引擎里逐 kernel 重写（选项 B）工作量更大、且会与"全驻留"内存模型冲突，不推荐。

## 1. 上游变化概览（0.1.71 → main）

### 1.1 新增引擎与工具
- **q4lite 引擎**：`engine/src/q4lite/`（核心 `q4_engine.cu/.hpp`、`q4_model.*`、`q4_file.*`、`q4_manifest.*`、
  `q4_prefill*`、`q4_batch*`、`q4_serve*`、`q4_tier.*`、`q4_loop.*`、`q4_hc.*`、`q4_router.*`、`q4_spec.*`），
  以及 MTP/DFlash2 子路径 `q4_mtp*`、`q4_draft*`、`q4_dflash2_bw.*`、`q4_tree_bw.*`、`q4_verify_bw.*`、
  `q4_vhead_bw.*`、`q4_sealkv_bw.*`、`q4_lru_bw.*`、`q4_qsa*`、`q4_gdn*`、`q4_attn.*`、`q4_gemv.*`、
  `q4_glue.*`、`q4_moe*`（i8 dense/dev/host/direct + halo）、`q4_elastic.*`、`q4_kv_elastic.*`、
  `q4_radix_arena.hpp`、`q4_dp4a_compat.cuh`、`q4_halo.hpp` 等；另有 SYCL 移植子目录（本次不移植）。
  公共头：`engine/include/strata/q4lite/{q4_file,q4_manifest,q4_ple}.hpp`。
- **pack 格式**：q4lite 读 `.strata` pack（`q4_file`/`q4_manifest` + native experts），由 `terminal/tools/iq_pack.py`
  从 GGUF 生成；trunk 视图由 `terminal/tools/qwen4_split_gguf.py` 生成（切 40 层 trunk、拆 `attn_qkv_gate`/
  `ssm_beta_alpha`/`hc_*_down_inject`）。
- **MTP 工具**：`terminal/tools/mtp_qwen4_rt.py`（把 published MTP sidecar 转成引擎 runtime）、
  `tools/qwen4_mtp_patch`（2026-12-07 新草案层的 GGUF/.strata 转换）。
- **DFlash2 工具**：`terminal/tools/dflash2_pack.py`（Qwen4 DFlash2 pack，81 tensors；q4_0 405.4 MB /
  q4_0-selector 222.7 MB）。

### 1.2 Qwen4-35B-A3B 参考文档与跑分（新增）
- `docs/QWEN4_35B.md`（32 KB，新增）：q4_lite 构建、trunk/pack、PLE 流式、MTP、DFlash2、KV 格式、
  多卡/并行 slot、DFlash2 tap=block-input、ISTA GSQ-RCO 文件等完整配方。
- 20+ 份 `docs/bench-results/*qwen4-35b-a3b*`（含 4090、5090、3090、2080Ti、MI50、R9700 等）。

### 1.3 Qwen4 / DFlash2 / MTP 专有逻辑更新（对应用户第 2 点）
- Qwen4 MTP：`0645bcfe1`（2026-12-07 新草案层，Unsloth/GSQ GGUF 安装自动拾取）、`7b0dae064`
  （`.strata` 的 `MTP.strata` sidecar 与开关规则）、`3517c74ad`/`883c9427b`（合并 FIX-MTP）、
  `4e6fd4ad3`（`qwen4_mtp_patch` 转换器）、`f080e78d3`（draft-layer runtime 目录 `mtp-rt-blk40`）。
- Qwen4 DFlash2：`4eb20011c`/`a2234385e`（NVIDIA opt-in drafting、pin RadixArk Qwen4-DFlash2）、
  `261a0a034`（实测窗口/置信度/已测卡）、`0ea01660b`（OOM 时收窄 verify 窗口）、
  `086fbb763`/`b7c2695de`/`58f233989` 等 q4lite DFlash2 与 tensor-core kernel 条件。
- spec 子系统：新增 `ubtree.hpp`、`pack_bpe_codec.{hpp,cpp}`（+ unicode 表）、`draft_policy`/`suffix_drafter`
  更新、`q4_tree_bw`/`tree_verify_kernels.cu`（树验证）。
- DFlash2 头：新增 `engine/include/strata/core/dflash2_attention_mode.hpp`、`kernels/dflash2_mask.hpp`。

### 1.4 kernels（与 35B 相关的新增/更新）
- 新增：`moe_tc_kq_w64.cuh`（KQ 专家 tensor-core K 分块 64）、`moe_sh9_q4.cuh`（Q4 专家 sh9）、
  `dense_q6k_cpasync.cuh`（Q6_K dense cp.async）、`tree_verify_kernels.cu`、`mla_latent_attn*`（MLA，非本模型）、
  `loop_adapter*`（Looped 模型，非本模型）、`kq_dots_avx2.*`（CPU）、`per_device_cache.hpp`（每卡缓存）、
  `qsa_append_groups_parity.cpp`、`expert_oracle_parts.hpp`。
- 更新（commit 级）：`qsa_select`（block_topk_reg512 warp 同步修复）、`dense_i8_tc`（wide-head 能力按 device 查询）、
  PDL 触发（`#8211` 卡才用 PDL；sm89 不适用）、`STRATA_NV_Q4`/`Q4LITE_BW_Q4` 开关、IQ 表解码、MMVQ KREG（AMD）等。

### 1.5 serve / 调度 / 模板
- serve：`7904b010e`（排队 GEN 前处理的行不清 STOP）、`be5cfe651`（prompt_cache_root 扫过短 Qwen4
  reasoning-effort 轮）、`0bf690c8b`（模板单独渲染不了的前缀不再拒绝请求，#8183/#8370/#8420）。
- 调度：`d9afe6225`（HIP/Metal/SYCL 保持 0.1.75.1 默认）、`drafting/batching` 多个 REVIEW-NV 修正、
  `per_device_cache`、`--batch-mtp`、`--batch-groups`、`STRATA_PIPED_CONCURRENT`（读+解码并发）、
  `--kv-resident`/`--no-prefill-borrow`/`--prefill` 等。
- 模板：新增 `terminal/tests/data/qwen4/chat_template.jinja` + `tokenizer_config.json`（可作为 P9.3 参考）。

## 2. 参考目标与验收口径（本机 RTX 4090）

| 口径 | 目标（用户给定） | 上游 4090 实测（2026-12-04） | 测量方式 |
|---|---|---|---|
| decode 单流 | **180–250 tok/s** | 无 MTP **204.8**、有 MTP **257.5**（短 chat；agent 202/256） | `strata_bench.py` 短 chat / 固定 100 token 生成 |
| prefill 4K | >5,000（目标） | 4,806（fresh 4020-token prompt） | fresh prompt，独立 tag，客户端 TTFT |
| prefill 16K | >5,000 | **5,402**（16,058 token） | 同上 |
| TTFT | — | 短 chat 0.14 s；4K 0.85 s；16K 3.00 s | HTTP 客户端 |

**正确性**：上游跑分"speed only"，输出仅目测。我们移植后的验收必须叠加：**24-id/96-id 固定 prompt 逐位**、
**PPL 对同语料与参考实现一致**（或与 llama.cpp 对齐，见 P10.3 计划）、**P10.3 的逐层对比**作为最终数值闭环。
注意 35B 的 Q4_K_XL 与 IQ3_XXS 是不同量化：ids 会不同，**同一产物内对比**（移植前后同 artifact）。

## 3. 本机现状与差距

| 项 | 现状 | 目标 | 差距来源 |
|---|---|---|---|
| 35B artifact | `qwen4_35b_a3b_ud_q4_k_xl_v17.ninfer`（35.7 GB，含 911 tensors trunk+MTP blk40；专家 Q4_K gate/up + Q5_K down ≈18.5 GiB） | 需要 **IQ3_XXS trunk**（shard1 ~13–14 GB；专家 13.2 GiB 可全驻留） | 需从 HF 下载 `Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf` |
| PLE/engram | R: 已有 `Qwen4-35B-A3B-UD-Q4_K_XL-...-00002-of-00002.gguf` = `per_layer_token_embd.weight IQ4_NL [128, 160003584]`，11.52 GB | 同一张表即可用于 IQ3_XXS 构建（UD 系列 PLE 固定 IQ4_NL 11.5 GB） | **无需额外下载 shard2**（待 IQ3_XXS shard2 是否同表确认；上游文档说 PLE 表同 Q6/Q8 量化共用） |
| MTP | R: 已有 published `mtp-Qwen4-35B-A3B-Q8_0.gguf`（2.0 GB，blk.40+nextn）；我们的引擎 MTP 是 Flash-Next `fc_*` 逻辑，**跑不了 Qwen4 sidecar** | 用 `mtp_qwen4_rt.py` 转 rt（1.96 GB VRAM），`--mtp rt --spec 4 --spec-min-p 0.5` | 移植/更新 MTP 专有逻辑（§4.E） |
| 引擎 | 默认 `text_arch` 宿主分层引擎：decode 36.7 / prefill 25.6（Q4_K_XL） | q4lite（全驻留） | 移植 q4lite 引擎 |
| 机器 | RTX 4090 24 GB、CUDA 13.5、MSVC 14.52、64 GB RAM | 与参考配置一致（CUDA 13.1/sm89 可平移） | — |

## 4. 移植清单

> 状态只有：`待开始 / 进行中 / 已完成 / 已证否`。每项完成时回填提交号与验收数字。
> 优先级 P0 = 目标路线的前置；P1 = 达到 180–250 必需；P2 = 正确性/维护性；P3 = 可选优化。

### A. 前置与工具链（P0）
| ID | 项 | 上游来源 | 落点 | 验收 |
|---|---|---|---|---|
| Q4-01 | **IQ3_XXS trunk 下载与校验**：`Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf`（+确认 shard2 PLE 是否同表） | Unsloth HF | `R:\model\qwen4_35b_a3b\` | sha256、GGUF tensor 清单（专家 3.25bpw、13.2 GiB） |
| Q4-02 | **trunk 切分工具**：`qwen4_split_gguf.py`（40 层 trunk、`--iq1s-as-iq1m` 可选） | `terminal/tools/qwen4_split_gguf.py` | `tools/`（我们的转换器目录） | 生成 trunk40 GGUF，tensor 数与上游一致 |
| Q4-03 | **pack 工具**：`iq_pack.py --compat-bf16`（native expert pack + manifest） | `terminal/tools/iq_pack.py` + `qwen4_split_gguf.py` | `tools/` | 生成 pack，q4lite 能读 |
| Q4-04 | **MTP runtime 转换**：`mtp_qwen4_rt.py` | `terminal/tools/mtp_qwen4_rt.py` | `tools/` | `mtp/rt` 目录（fc_embedding/fc_hidden/hc_* → hyper_connection、nextn.hc_head_*、shexp 专家 blob 0.86 GB） |
| Q4-05 | **DFlash2 pack**：`dflash2_pack.py`（RadixArk Qwen4-DFlash2，81 tensors） | `terminal/tools/dflash2_pack.py` | `tools/` | 405.4 MB q4_0 pack + `.ok` |

### B. pack / 模型装载（P0）
| ID | 项 | 上游来源 | 落点 | 验收 |
|---|---|---|---|---|
| Q4-10 | q4lite 文件与 manifest 读入（`q4_file`, `q4_manifest`） | `engine/include/strata/q4lite/*`, `q4_file.cpp` | 新 `src/engines/q4lite/` | 读 pack/manifest 成功 |
| Q4-11 | q4lite 模型装载（`q4_model.*`：trunk GGUF + dense GGUF + pack + PLE） | `engine/src/q4lite/q4_model.*` | 同上 | 40 层权重、PLE 表、MTP 各就位 |
| Q4-12 | q4lite 引擎初始化（`Q4Engine::init`：Mode A 全驻留、VRAM 预算/预留、`--expert-cache auto` 等价） | `q4_engine.*` | 同上 | 4090 上 `显存占用 ≤24 GB - reserve`；专家全驻留日志 |
| Q4-13 | KV elastic / 上下文（`q4_kv_elastic.*`：需/可选；单流 32K 用固定池即可） | `q4_kv_elastic.*` | 同上 | 32K 上下文跑通 |
| Q4-14 | q4lite CLI/加载参数映射：`--pack --native --native-dense-gguf --ple-gguf --expert-profile --expert-cache --prefill --max-context --kv --vram-reserve-mib` | `q4_main.cpp` | ninfer app 参数 | 等价命令可跑 |

### C. q4lite 引擎前向/编排（P0→P1）
| ID | 项 | 上游来源 | 验收 |
|---|---|---|---|
| Q4-20 | `forward()` 单入口（decode N=1 / verify batch / prefill chunk） | `q4_engine.cu` | 短 prompt 生成 |
| Q4-21 | 40 层循环（30 GDN + 10 QSA + 每层 MoE + 2× hyper-connection） | `q4_engine.cu`, `q4_hc.*`, `q4_glue.*` | 逐层数值对比（先用自洽 ids） |
| Q4-22 | PLE 层（`Q4Ple`：engram 表 160,003,584×128 IQ4_NL 流式读 + 投影） | `q4_ple.cpp`, `include/strata/q4lite/q4_ple.hpp` | PLE 行读取与 3.8 语义一致 |
| Q4-23 | prefill（chunk、`--prefill 4096`、attention/GEMM 批形态） | `q4_prefill*` | 4K fresh prompt TTFT/速度 |
| Q4-24 | batch/slots（单流先做；`--parallel` 后做） | `q4_batch*`, `q4_serve*` | c=1 验收；c>1 可选 |
| Q4-25 | 采样/停止/流式（`--serve` 路径；我们 app 层已有，需对接） | `q4_serve*`, `q4_main.cpp` | 生成 100 token 与 app 输出一致 |
| Q4-26 | 对话/模板 glue（见 §H） | — | 模板渲染/ids 对拍 |
| Q4-27 | 弹性/KV 预留（`--vram-reserve-mib 700`） | `q4_engine.hpp` | 24 GB 不 OOM |

### D. q4lite kernels（P0→P1，按 35B 命中顺序）
| ID | kernel | 上游来源 | 说明 |
|---|---|---|---|
| Q4-30 | q4 GEMV（decode 主形态） | `q4_gemv.cu/.hpp` | decode 10–30 tok/s→200 的关键 |
| Q4-31 | q4 glue/同步点（hyper-connection、norm、残差） | `q4_glue.*`, `q4_hc.*` | |
| Q4-32 | MoE i8 四形态：`dev`（全驻留 decode）、`direct`、`host`、`dense` | `q4_moe_i8_{dev,direct,host,dense}.inc`, `q4_moe.*`, `q4_moe_cpu.*` | 专家 13.2 GiB 全驻留 = Mode A |
| Q4-33 | MoE tensor-core（prefill） | `moe_tc_kq_w64.cuh`, `q4_moe_tc` 路径 | 4K/16K prefill 5k+ |
| Q4-34 | GDN kernels（30 层） | `q4_gdn*` (`_tc`, `_wmma`, halo) | |
| Q4-35 | QSA attention + indexer（10 层） | `q4_attn.*`, `q4_qsa*` (`_bw`, `_tc_bw`, `two_pass`) | |
| Q4-36 | router | `q4_router.*` | |
| Q4-37 | PLE 行读 | `q4_ple.cpp` + `kernels` PLE 原语 | IQ4_NL 128 宽 |
| Q4-38 | KV 格式（fp16/int8/fp8 先支持；k8v4/q4_0 可选） | `q4_attn.hpp` AttnKvFormat | 4090 参考用 fp16 |
| Q4-39 | MTP 路径 | `q4_mtp*`, `q4_mtp_q4math.hpp`, `q4_mtp_reserve.hpp` | 见 §E |
| Q4-40 | DFlash2 路径 | `q4_dflash2_bw.*`, `q4_draft.*`, `q4_tree_bw.*`, `q4_verify_bw.*` | 见 §F |
| Q4-41 | (可选) `q4_loop.*`（Looped 模型） | `q4_loop.*` | 本模型不需要 |
| Q4-42 | (可选) `q4_lru_bw`, `q4_sealkv_bw`, `q4_radix_arena`, `q4_vhead_bw` | 各自文件 | 视 batch/缓存需要 |

### E. Qwen4 MTP 专有逻辑（用户第 2 点，P0→P1）
| ID | 项 | 上游来源 | 落点/验收 |
|---|---|---|---|
| Q4-50 | **nextn 草案层运行时**：`fc_embedding`/`fc_hidden`（由 `nextn.eh_proj` 拆列）、`hc_attn_*`/`hc_ffn_*`→`attn_hyper_connection.*`/`mlp_hyper_connection.*`（`down_inject` 拆 down+4 行 inject）、`nextn.hc_head_*`→`hyper_connection_mixer.*`、`ffn_*_shexp`→`mlp.shared_expert.*`、256 Q8_0 专家切 `[gate|up|down]` blob（0.86 GB） | `mtp_qwen4_rt.py` + `q4_mtp*` + `core/mtp.cpp` 新逻辑 | `mtp/rt` 可被引擎读；draft 生成速度/接受率对齐参考（40.3% @ spec4） |
| Q4-51 | MTP 新草案层 GGUF 识别（`mtp-rt-blk40`、`blk.40 + nextn.*`；2026-12-07 版） | `qwen4_mtp_patch`、`MTP.strata` sidecar 规则 | 自动拾取/显式 `--mtp` |
| Q4-52 | MTP 草稿调度：`--spec 4 --spec-min-p 0.5`、`STRATA_MTP_STAGE0=1`（草稿头放第一卡）、VRAM 1.96 GB | `q4_mtp_reserve.hpp`, serve | decode ≥230（MTP 路径） |
| Q4-53 | 我们现有 MTP 代码对齐：`src/models/common/text_arch/program/speculative/mtp.cpp` 等目前是 Flash-Next `fc_*` 布局 | 本仓库 vs 上游 `core/mtp.cpp` 新逻辑 | 逐 diff 后改；回归 3.8 MTP 不退化 |

### F. Qwen4 DFlash2 专有逻辑（用户第 2 点，P1→P2）
| ID | 项 | 上游来源 | 落点/验收 |
|---|---|---|---|
| Q4-60 | Qwen4 DFlash2 pack 加载（81 tensors、taps `[19,23,27,31,35]`、`q4_0-selector`） | `engine/src/core/dflash2.cpp`、`q4_dflash2_bw.cu`、`dflash2_pack.py` | pack 校验（magic/version/sha `.ok`） |
| Q4-61 | **`--draft-tap output|block-input`**：Qwen4 用 block-input（post-HC-mix + GemmaRMSNorm 后的 layer+i 输入） | `core/tap_plan.hpp`、`q4_dflash2_bw.cu` | 与参考同 tap；ids 对齐 |
| Q4-62 | 新 attention mode/mask：`dflash2_attention_mode.hpp`、`dflash2_mask.hpp`、`tree_verify_kernels.cu` | 上游同名 | 验证窗口正确性 |
| Q4-63 | NVIDIA sm_75+ opt-in 条件（capability/PTX 检查：tensor-core kernel 仅在镜像 PTX sm80+ 时用） | `REVIEW-NV S3` 提交、`dense_i8_tc` 能力查询 | sm89 走 tensor-core |
| Q4-64 | 默认窗口/置信度：strata `--spec 6 --draft-conf 0.35`；q4lite `--spec 5 --draft-conf 0.5`；OOM 收窄重试 | `261a0a034`, `0ea01660b`, `q4_main` | 4090 上窗口实测选择 |
| Q4-65 | 我们现有 DFlash2（`src/.../dflash2.cpp` 等，基于旧逻辑）对齐新逻辑 | 本仓库 vs 上游 diff | 3.8 Flash-Next 不退化；35B 可选启用 |
| Q4-66 | (可选) QSA index sharing（vLLM 的 `index_share_for_mtp_iteration` 思路） | QWEN4_35B §13 | 速度/精度权衡，后续 |

### G. spec / serve / 调度 / CLI（P1→P2）
| ID | 项 | 上游来源 | 说明 |
|---|---|---|---|
| Q4-70 | spec 子系统更新：`ubtree`、`pack_bpe_codec`、`draft_policy`/`suffix_drafter` 更新 | `engine/src/spec/*`, `engine/include/strata/spec/*` | 草稿选择/打包 |
| Q4-71 | serve/CLI 新版：`--pack/--native/--native-dense-gguf/--ple-gguf/--expert-cache/--spec/--mtp/--draft-tap/--kv*/--prefill/--parallel/--batch-mtp/--no-prefill-borrow/--kv-resident/--vram-reserve-mib` | `q4_main.cpp` | 参数映射到 ninfer CLI |
| Q4-72 | 并发读+解码（`STRATA_PIPED_CONCURRENT`）与 batch 组 | serve/generate | 单流目标可先跳过 |
| Q4-73 | per-device cache/能力表（`per_device_cache.hpp`） | 上游 | sm89 能力检测 |
| Q4-74 | 调度：`--batch-groups`/decode share/env（多流场景） | 上游 | 单流目标可跳过 |

### H. chat template / frontend 修复（P2，与 P9.2/P9.3 联动）
| ID | 项 | 上游来源 | 落点 |
|---|---|---|---|
| Q4-80 | 模板"单独渲染不了的前缀不拒绝请求"修复（#8183/#8370/#8420） | `0bf690c8b` | 我们的 chat_template/prefix 缓存逻辑 |
| Q4-81 | prompt_cache_root 扫描过短 reasoning-effort 轮（Qwen4） | `be5cfe651` | 我们的前端/缓存 |
| Q4-82 | 参考模板 fixture：`terminal/tests/data/qwen4/{chat_template.jinja,tokenizer_config.json}` | 上游 | 用作 P9.3 参考 |
| Q4-83 | Qwen4 模板与 `reasoning_effort=off` 语义复核（P9.1 已修白名单） | 上游模板 + 本仓库 | 逐字节对拍（P9.3） |

### I. sm89 + CUDA 13.5 构建与专项优化（P1，最后）
| ID | 项 | 上游/事实 | 验收 |
|---|---|---|---|
| Q4-90 | 构建：`-DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON -DCMAKE_CUDA_ARCHITECTURES=89`（上游 0.1.73）；0.2.x 为 `strata-q4-lite` 目标 | QWEN4_35B §1；4090 报告 Notes | 本机 MSVC 14.52 + CUDA 13.5 编译通过 |
| Q4-91 | `Q4LITE_BW_Q4`/`STRATA_NV_Q4` 开关语义（opt-in bandwidth 路径、stock 默认 off） | `1bc51639e`, `9df0bd389` | 开/关 A/B，选默认 |
| Q4-92 | PDL：`b6e10b425` PDL 仅 `#8211` 卡（GB20x）；sm89 不适用 ⇒ 审计确认不移植 | 上游 | 记录 |
| Q4-93 | tensor-core 路径能力查询（`dense_i8_tc` wide-head 按 device 查询 PTX/sm） | `cf7b8a446` | sm89 走正确分支 |
| Q4-94 | 24 GB 卡限制：`allow_wide_win`（24 GB 且 headroom<512 MiB 关 Wide verify）、`--vram-reserve-mib 700`、MTP stage0 | `q4_engine.hpp`, 4090 报告 | 不 OOM 且 decode ≥180 |
| Q4-95 | 我们的既有经验复用：window graph/静态落座（P4 战役）→ q4lite 的 CUDA graph 开关（`set_graphs`，SSD tier 时关） | 本仓库 + `q4_engine.hpp` | graph on/off A/B |

## 5. 移植策略

| 选项 | 内容 | 优点 | 缺点 | 结论 |
|---|---|---|---|---|
| A（推荐目标） | 把上游 q4lite 引擎源码纳入本仓库（新引擎目标 `ninfer-q4lite`），复用我们的 app/frontend/CLI 层 | 直接对齐 200+ tok/s；可复用上游测试 | 引擎架构不同（全驻留 vs 宿主分层），工程量最大；两套 memory model 需清晰边界 | **采用** |
| B | 在现有 `text_arch` 引擎里逐 kernel 重写 q4lite 算法 | 单一引擎 | 与全驻留模型冲突；重写量大；难达参考性能 | 不推荐 |
| C（第一步） | 先用**上游源码**在本机 build 参考二进制（q4lite），验证 IQ3_XXS 转换、MTP rt、200+ tok/s、正确性 | 最快拿到"可复现的参考"；同时暴露本机 smoke 问题 | 二进制不作为交付 | **先做，再进入 A** |

**推荐路线 C → A**：
1. **S1**：拉取上游 q4lite 相关源码（只取需要的 143+3 文件与工具，不用整仓 tarball——本机大文件下载易 stall；
   用 GitHub API/raw 逐文件拉，见 `.temp/strata-latest/` 的清单）→ 本机 CMake/MSVC 构建 `strata` q4_lite 目标。
2. **S2**：下载 IQ3_XXS trunk；跑 Q4-02/03/04 工具生成 trunk40/pack/MTP rt；按 4090 报告的参数运行参考二进制，
   复现 204.8 / 257.5 tok/s、4.8k/5.4k prefill（先在参考二进制上证明配方）。
3. **S3**：把 q4lite 引擎接入 ninfer（A 选项），按 §4 B–F 顺序移植；每步以"同 artifact 的 96-id + PPL"为门禁。
4. **S4**：sm89/CUDA13.5 专项（§4 I）+ 我们的 window graph 经验；与参考二进制 A/B，收敛到目标区间。

## 6. 验收（移植后）

| 阶段 | 验收 |
|---|---|
| S2 参考二进制 | 4090 上 decode ≥180（无 MTP）/≥230（MTP）、4K ≥4,800、16K ≥5,000；短 chat TTFT ≤0.2 s |
| S3 ninfer-q4lite 接入 | 同 artifact 96-id 与参考/旧路径一致（或与参考二进制逐位）；PPL 与参考一致；gate_tests/audit 绿 |
| S4 调优 | 用户目标：decode **180–250**、prefill **>5,000**；记录 MTP 开/关、窗口、VRAM 余量、R: 卷状态 |

## 7. 风险与依赖

1. **IQ3_XXS trunk 下载**（~13–14 GB，HF CDN；本机到 HF 的带宽待测，之前 pip/HF 小文件出现 stall）。
2. **R: 卷（ZHITAI TiPlus9100）降级**：PLE 流式读依赖 PCIe/SSD 稳定；preheat/连续读后可能 fail-fast（已有记录）。
3. **q4lite 与 ninfer 的整合边界**：引擎 forward/KV/采样接口与我们的 program/frontend 不同；需明确只复用
   app/frontend/CLI，引擎内部保持上游结构（避免重写）。
4. **CUDA/驱动差异**：上游 4090 参考用 CUDA 13.1 + VS2022；本机 CUDA 13.5 + MSVC 14.52，需验证
   `dp4a`/`cp.async`/tensor-core 路径与 PTX 检查（Q4-93）。
5. **正确性口径**：上游跑分 speed-only；我们的门禁必须叠加逐位/PPL（P10.3 的 llama.cpp 逐层对比可复用）。
6. **合并冲突**：我们已把 `qwen3_5`→`text_arch` 命名空间中性化；q4lite 是独立引擎目录，冲突面小。

## 8. 下一步（S1 立即项）

1. 拉取上游 q4lite 源码/工具到 `.temp/strata-q4lite-src/`（按清单逐文件，含 `engine/src/q4lite/**`、
   `engine/include/strata/{q4lite,spec,core/dflash2*,kernels/dflash2*}`、`terminal/tools/{qwen4_split_gguf,iq_pack,mtp_qwen4_rt,dflash2_pack}.py`、`docs/QWEN4_35B.md`）。
2. 本机构建参考二进制（`-DSTRATA_GEOMETRY=q4_lite ... -DCMAKE_CUDA_ARCHITECTURES=89`）。
3. 下载 IQ3_XXS trunk 并用 Q4-02/03/04 生成 trunk40/pack/MTP rt。
4. 复现 4090 参考数字；然后开始 S3（接入 ninfer）。

## 附：上游快照与证据

- 本地 clone：`H:\TeleAgentWorks\.temp\strata-official` @ `8db8753d5`（2026-11-28）。
- 上游 main：`3c18849d1`（2026-12-08）；compare API 结果与文件清单：`.temp/strata-latest/{compare.json,tree.json,added_files.txt,removed_files.txt}`。
- 上游参考文档：`.temp/strata-latest/QWEN4_35B.md`（来自 `docs/QWEN4_35B.md`）、
  `.temp/strata-latest/2026-12-04-community-rtx-4090-..._README.md`（4090 跑分）。
- 本机 35B 产物：`R:\model\qwen4_35b_a3b\`（v17 ninfer + UD-Q4_K_XL GGUF 两卷 + engram Q8_0 + mmproj + mtp sidecar）。
- GGUF 事实（本轮实测）：shard1 911 tensors、`general.architecture=qwen4exp`、含 `blk.40.*`（MTP 头）；
  shard2 仅 `per_layer_token_embd.weight IQ4_NL [128, 160003584]`（11.52 GB）。
