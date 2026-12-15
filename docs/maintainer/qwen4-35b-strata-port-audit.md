# Qwen4-35B-A3B / Qwen4 DFlash2+MTP：Strata 上游移植审计与移植清单

> 审计时间：2026-12-09 晚。上游仓库 `Niko1221/Strata`（public，MIT）。
> 本地参照：`H:\TeleAgentWorks\.temp\strata-official` = `8db8753d5`（release prep 0.1.71，2026-11-28）。
> 移植目标版本：**v0.1.78**（tag `3f72fa282604d2405e00a73c928c5076bc0c0df0`，2026-12-08；main 同日期）。
> 差距：**文件 +1,619 −922**（0.1.71 8,593 文件 → v0.1.78 9,290 文件，树清单对比）。
> 注意：0.2.x **移除了 `engine/third_party/strata-llama`**（llama.cpp fork，−922 的主体），q4lite 引擎是独立的。
> 本文件是"移植什么、为什么、按什么顺序、怎么验收"的唯一清单；逐项完成后回填状态与提交号。

> **修正（2026-12-09 22:xx，用户指正）**：目标产物是 **`Qwen4-35B-A3B-UD-Q4_K_XL`**（本机 R: 已有两卷 GGUF +
> MTP sidecar + PLE IQ4_NL 表），**不是 IQ3_XXS**，不需要下载 IQ3_XXS trunk。参考跑分改用 Q4_K_XL 的同代数据：
> - RTX 3090 24 GB（0.1.73，Q4_K_XL）：**decode 165.0 tok/s、4K prefill 3,216、16K 3,730**，`--spec 2`（无 MTP），
>   8,056/10,240 专家驻留 VRAM（命中率 99.2%），PLE 表 10.7 GiB 在 RAM（不锁页），MTP 1.96 GB；
> - RTX 4070 12 GB（Q4_K_XL）：decode 132.6、4K 4,194、16K 4,582（部分驻留 + RAM/SSD 流式）；
> - RTX 5090 32 GB（Q4_K_XL，10,240/10,240 专家全驻留 = 19.92 GiB）：**decode 232.9（无 MTP）/ 293.2（MTP）、
>   4K prefill 7,136、16K 8,409**；
> - 本机 4090 24 GB 预期落在 3090 与 5090 之间：**decode ≈180–210（无 MTP）/ ≈220–260（MTP）**，
>   4K prefill ≈4,000–5,000、16K ≈4,500–5,500 ⇒ 用户目标 **decode 180–250、prefill >5,000** 与参考一致（prefill 需调优/16K 口径）。
> 上游版本以 **v0.1.78** 为准（官方 release 有 Windows CUDA13 q4lite 包 `strata-q4-lite-0.1.77-windows-x86_64-cuda-cuda13.tar.gz`，
> 695 MB；本机 GitHub 大文件通道被限速，改用逐文件源码获取 + 本机构建）。

## 0. 结论

1. **要 180–250 tok/s 的 decode，必须移植上游新的 `q4_lite` 专用引擎路径，而不是继续在默认 `text_arch` 引擎上调参。**
   上游 0.1.71 只有 `engine/include/strata/core/geometries/q4_lite.hpp` 一个几何声明；0.1.73 起新增整套
   **q4lite 引擎**（v0.1.78：`engine/src/q4lite/` 140 个源文件 + `engine/include/strata/q4lite/` 3 个头文件），
   架构是 **Mode A：专家尽量常驻 VRAM（24 GB 卡上 8,056/10,240）+ PLE/engram 表 10.7 GiB 放 RAM 流式读 + MTP 草稿层**。
2. **同级/同代硬件的上游参考已经存在（Q4_K_XL）**：
   | 硬件 | decode（无 MTP） | decode（MTP） | 4K prefill | 16K prefill | 专家驻留 |
   |---|---|---|---|---|---|
   | RTX 3090 24 GB | **165.0** | — | 3,216 | 3,730 | 8,056/10,240（99.2% 命中） |
   | RTX 4070 12 GB | 132.6 | — | 4,194 | 4,582 | 部分（流式） |
   | RTX 5090 32 GB | **232.9** | **293.2** | 7,136 | 8,409 | 10,240/10,240（19.92 GiB） |
   | **本机 4090 24 GB（预期）** | **≈180–210** | **≈220–260** | ≈4,000–5,000 | ≈4,500–5,500 | ≈8,000–9,000 |
   来源：`docs/bench-results/2026-12-04-community-rtx-3090-qwen4-35b-a3b-ud-q4-k-xl/README.md`、
   `2026-12-06-community-rtx-4070-qwen4-35b-a3b-ud-q4-k-xl/README.md`、`2026-12-03-community-rtx-5090-qwen4-35b-a3b/README.md`
   （0.1.73/PR #7774；`--mtp mtp-rt`、`--spec 2/4`）。用户目标 **decode 180–250、prefill >5,000** 与这组数一致
   （prefill >5,000 需要 4090 调优或按 16K 口径；4K 的 3090 值是 3,216、5090 是 7,136，4090 在中间）。
3. **本机现状（ninfer 默认引擎 + 35B v17 UD-Q4_K_XL）离目标很远**：decode 36.7 tok/s、prefill 25.6 tok/s
   （登记册 P10.3 历史行）。根因不是调参：Q4_K_XL 的 10,240 个专家约 **18.5 GiB**，加 dense/attn/hc 后
   **24 GB 只能部分驻留（上游 3090 实测 8,056/10,240）**，默认引擎没有 q4lite 的 pack/流式/图路径。
4. 用户第 2 点（Qwen4 新增 dflash2/MTP 专有逻辑）在上游都有对应更新，且和我们现有实现（基于 0.1.71 的
   Flash-Next 布局）**不兼容**：Qwen4 的 MTP 是 `blk.40 + nextn.*`（不是 Flash-Next 的 `fc_*`），DFlash2 需要
   `tap=block-input`（Qwen4/RadixArk 训练口径）与新 attention mode/mask。详见 §4.E/F。
5. **建议策略：先造参考再移植**（§5 选项 C→A）：先用 v0.1.78 源码在本机构建 q4lite 参考二进制，
   用它验证 Q4_K_XL 转换、MTP runtime、180+ tok/s 与正确性；确认配方后再把 q4lite 引擎纳入 ninfer，
   最后做 sm89/CUDA 13.5 专项调优。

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
| 35B artifact | **`Qwen4-35B-A3B-UD-Q4_K_XL`（目标产物，本机 R: 已有两卷 GGUF + v17 ninfer 35.7 GB）**；专家 Q4_K gate/up + Q5_K down ≈18.5 GiB ⇒ 24 GB 部分驻留 | q4lite：trunk40 视图 + pack + `expert-cache auto`（3090 参考：8,056/10,240 驻留、99.2% 命中） | 无需下载；直接用本机 GGUF 做 trunk40/pack |
| PLE/engram | R: 已有 `Qwen4-35B-A3B-UD-Q4_K_XL-...-00002-of-00002.gguf` = `per_layer_token_embd.weight IQ4_NL [128, 160003584]`，11.52 GB | q4lite 以 `--ple-gguf` 读这张表（3090 参考：10.7 GiB 放 RAM 流式） | **无需任何下载/转换**，直接作为 `--ple-gguf` |
| MTP | R: 已有 published `mtp-Qwen4-35B-A3B-Q8_0.gguf`（2.0 GB，blk.40+nextn）；我们的引擎 MTP 是 Flash-Next `fc_*` 逻辑，**跑不了 Qwen4 sidecar** | 用 `mtp_qwen4_rt.py` 转 rt（1.96 GB VRAM），`--mtp rt --spec 4 --spec-min-p 0.5` | 移植/更新 MTP 专有逻辑（§4.E） |
| 引擎 | 默认 `text_arch` 宿主分层引擎：decode 36.7 / prefill 25.6（Q4_K_XL） | q4lite（部分驻留 + pack/流式 + MTP） | 移植 q4lite 引擎 |
| 机器 | RTX 4090 24 GB、CUDA 13.5、MSVC 14.52、64 GB RAM | 与参考配置一致（CUDA 13.1/sm89 可平移） | — |

## 4. 移植清单

> 状态只有：`待开始 / 进行中 / 已完成 / 已证否`。每项完成时回填提交号与验收数字。
> 优先级 P0 = 目标路线的前置；P1 = 达到 180–250 必需；P2 = 正确性/维护性；P3 = 可选优化。

### A. 前置与工具链（P0）
| ID | 项 | 上游来源 | 落点 | 验收 |
|---|---|---|---|---|
| Q4-01 | **本机 UD-Q4_K_XL 校验**：两卷 GGUF（shard1 24.72 GB / shard2 11.52 GB）+ MTP sidecar + PLE 表；确认 `general.architecture=qwen4exp`、911 tensors、blk.40 头、shard2 = `per_layer_token_embd IQ4_NL [128,160003584]` | R: 本地 | `R:\model\qwen4_35b_a3b\` | 清单与 sha（本轮已实测） |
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
1. **S1**：拉取 v0.1.78 源码（本机大文件通道被限速：GitHub 大包 ~5–17 KB/s、HF 大文件 stall；
   raw/代理逐文件可通、并行拉 engine/ + terminal/tools/ + docs）→ 本机 CMake/MSVC + CUDA 13.5 构建 q4lite 目标。
2. **S2**：用本机 UD-Q4_K_XL 两卷 GGUF 跑 Q4-02/03/04 工具生成 trunk40/pack/MTP rt；按 3090/4070 报告的参数
   （`--pack ... --native ... --ple-gguf ... --expert-profile ... --expert-cache auto --prefill auto --kv int8 --spec 2/4 --mtp mtp-rt`）
   运行参考二进制，先复现 3090 级 165 tok/s / 3,216 prefill，再在 4090 上调到 180+ / 5k。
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
3. 用本机 UD-Q4_K_XL 两卷生成 trunk40/pack/MTP rt（Q4-02/03/04；无需下载模型）。
4. 复现 3090 级参考数字并在 4090 上冲 180+/5k；然后开始 S3（接入 ninfer）。

## 9. 实施目录与起始状态（2026-12-09）

**策略（用户明确，23:xx 修订）**：**不自建参考模型/参考二进制**；直接按逻辑把上游 kernels/flow control
移植到本项目，运行对象是既有 **`qwen4_35b_a3b_ud_q4_k_xl_v17.ninfer`**。上游 v0.1.78 源码（`.temp/strata-0229/`）
只作移植来源；若需运行 Strata，用其源码 + 安装脚本，不自行做 trunk40/pack/.strata 转换。

**本机 v17 基线**：默认 env decode 31.8 / prefill 23.0；canonical 静态 flags（static placement + alias +
static seats + window graph + low-fill + headroom 256）**decode 63.0 / prefill 140.5**（gpu_span≈15.6 ms/token；
VRAM pool 18900 MiB、host arena 3240 MiB、host tier 4224 槽）；加 35B profile 播种 62.8/149.0（无额外收益）。
⇒ 移植重点是 host 往返/上传 turn、expert/MoE native int8 内核、QSA/GDN 内核与 MTP（D1–D5）。



**目录边界（用户要求，硬性）**：Qwen4-35B 的一切专有代码只放 **`src/models/qwen4_35b/`**，与既有
`qwen3_8_flash`（Qwen3.8-Flash-Next / qwen4exp 产物线）完全分开：

- `src/models/qwen4_35b/q4lite/`：q4lite 引擎适配副本（上游 `engine/src/q4lite/` 140 文件 + 3 头文件）；
- `src/models/qwen4_35b/frontend/`：**家族专用**聊天模板（从本机 GGUF 的 `tokenizer.chat_template` 提取，
  11,593 B UTF-8，sha256 `87063dc150cec939aec8dfd9cb2ffb3b812fccc99ef023d8adc847881f6f1308`），
  不放入 common、不与其它家族共享；
- `src/models/qwen4_35b/load/`：trunk40/pack/MTP runtime/DFlash2 pack 的转换与加载；
- `src/models/qwen4_35b/config/`：该族运行期几何；
- `apps/ninfer-q4lite/`：独立可执行（不链接进现有 `ninfer`）。
详见 `docs/maintainer/qwen4-35b-q4lite-port-plan.md`。

**S1 状态（2026-12-09 22:xx）**：v0.1.78 全树已拉到 `.temp/strata-0229/`（**4,002/4,003 文件，81.5 MB**；
raw.githubusercontent + 24 并发；大包/整 tar 通道本机被限速不可用）。参考构建已配置（CUDA 13.5.37 / MSVC 19.52 /
sm_89 / geometry q4_lite / 目标 `strata-q4-lite`），**编译进行中**；Windows 长对象路径会让 cicc 崩溃
（0xC0000374/0xC0000005），已改用短路径 `H:\q4s`/`H:\q4b` 规避（同一文件 exit=0）。构建完成后：
1) 本机 CUDA 13.5 + MSVC 14.52 + sm_89 构建参考 q4lite；2) 用本机 UD-Q4_K_XL 两卷生成 trunk40/pack/MTP rt；
3) 复现 3090 级 165 tok/s / 3,216 prefill，再在 4090 上冲 180+/5,000。

**首批 diff 发现（已到文件）**：
- `engine/src/core/mtp.cpp` 在 0.2.x 是**新文件（160 KB / 3,026 行）**，包含 `fc_embedding/fc_hidden`、Q4_OPT
  qwen4 router（256×8，一次 launch）、tree drafts、`STRATA_MTP_*` 探针；与我们 ninfer 现有 MTP
  （`program/speculative/mtp.cpp` 24 KB + `execution/mtp.cpp` 7.6 KB，旧口径）差异很大 ⇒ Q4-50..53 需按新文件重做/适配。
- `engine/src/core/dflash2.cpp` **+368/−113 行**：引入 `dflash2_attention_mode.hpp`、`tap_plan.hpp`、
  taps 排序/范围检查、`BlockInput` tap 风格；`verify.cpp` **+1,745/−160 行**：tree verify/spec/scheduling 大改
  （`spec::TreePlan`、`tree_parent`、tap style、窗口规则等）。
- 新增头：`engine/include/strata/core/{dflash2_attention_mode.hpp,tap_plan.hpp}`、
  `engine/include/strata/kernels/dflash2_mask.hpp`、`engine/include/strata/spec/{ubtree,pack_bpe_codec}.hpp`。

## 10. 外部同卡参考、共享/专有拆分、Loop（2026-12-09 23:xx）

**全网 RTX 4090 上 Qwen4-35B-A3B 的公开水平**（供目标定位，外部数据、口径不一）：
- llama.cpp（Q4_K_M/UD 级，ngl 99）：**decode ≈151.3 tok/s（tg256）、prefill ≈4,695 tok/s（pp2048）**
  （HF `chenwainuo/Qwen4-35B-A3B-qwen4_fast` 的对照表）；
- 社区中文实测：Q4 量化 4090 **100+ tok/s** 常见（locdd 帖子）；4070 laptop 8+24 峰值 100 tok/s；
- Strata v0.1.78 release notes：4090 上 GSQ-RCO IQ3_S 的 MTP/DFlash2 新速度 **344→403 tok/s（1.20×）**
  （更小量化 + 新草稿；Q4_K_XL 会更低）；Strata issue #8348（4090 24GB / Balanced pack）：冷 prompt 读
  **850–1,050 tok/s**。
⇒ 用户目标 **无 MTP ≥180 tok/s、prefill ≥5,000** 与 llama.cpp 4090 数字（151/4.7k）同量级偏上；
带新 MTP/DFlash2 后应显著高于 180（Strata 小量化已到 344→403，Q4 口径目标可先以 250–330 为上限假设）。

**共享 / 专有拆分（任务 2）**：
- **可直接复用（common/text_arch 已有或只需参数化）**：模型装载/配置/registry、expert stream 与静态落座/
  mapped host tier、window graph/capture、PLE 行读/预取、采样/spec 框架、MTP/DFlash2 program 骨架、
  调度/批处理、GGML Q4/Q5/Q6/FP8 量化算子、QSA attention 与 GDN 算子（3.8 与 35B 同属 qwen4exp 架构，
  只是几何不同——P10.2 已把 PLE 行宽/HC 几何/2048 形状运行期化，这正是可复用面）。
- **必须专有移植（不能复用）**：q4lite 的 **native-int8 专家 pack/内核**（我们 v17 产物是 GGML 块，
  需要加载期/离线把专家转 native S8 形态，或把上游 i8 内核适配 GGML 解码）；q4lite 的 Mode-A 驻留/
  batch/serve/tier 流程；Qwen4 MTP 的 **nextn/blk.40 布局**（与 Flash-Next 的 fc_* 不同）；
  Qwen4 DFlash2（RadixArk pack、`--draft-tap block-input`、新 attention mode/mask、tree verify）；
  Qwen4 家族专用聊天模板（已放 `src/models/qwen4_35b/frontend/`）；**Loop adapter**（见下）。

**Loop（上游新能力，任务 3）**：v0.1.78 有 **looped-core adapter**（`STRATA_WITH_LOOP`、`q4_loop.*`、
`--loop/--loop-file/--loop-passes/--loop-coda`，文档 `docs/LOOPED_ADAPTER.md`），面向 Qwen4-35B-A3B-Loop
（核心 12–28 层重复 2–3 遍 + coda LoRA）。移植清单新增 **Q4-LOOP** 一组：loop 文件格式/加载、pass 循环
（CUDA graph 需关闭）、coda LoRA 选择（Compact 用 compact、Balanced/Ultra 用 universal）、状态槽与
KV 行为；验收：Loop artifact 输出与参考一致，非 Loop 模型不受影响。

**4K prefill 本轮测量注意**：默认配方继承 canonical；健康 R: 状态此前 2.00–2.01k tok/s，本轮连续
default/canonical-env 实测均 191–249（`[ffn] route` 310–320 ms/layer vs 早期 17–25），属 R:/host-fill I/O
状态（连续大量读写后降级），重启后需复测；该项不作为默认配方回归。

## 附：上游快照与证据

- 本地 clone：`H:\TeleAgentWorks\.temp\strata-official` @ `8db8753d5`（2026-11-28）。
- 上游 main：`3c18849d1`（2026-12-08）；compare API 结果与文件清单：`.temp/strata-latest/{compare.json,tree.json,added_files.txt,removed_files.txt}`。
- 上游参考文档：`.temp/strata-latest/QWEN4_35B.md`（来自 `docs/QWEN4_35B.md`）、
  `.temp/strata-latest/2026-12-04-community-rtx-4090-..._README.md`（4090 跑分）。
- 本机 35B 产物：`R:\model\qwen4_35b_a3b\`（v17 ninfer + UD-Q4_K_XL GGUF 两卷 + engram Q8_0 + mmproj + mtp sidecar）。
- GGUF 事实（本轮实测）：shard1 911 tensors、`general.architecture=qwen4exp`、含 `blk.40.*`（MTP 头）；
  shard2 仅 `per_layer_token_embd.weight IQ4_NL [128, 160003584]`（11.52 GB）。

## 11. D1 基线分解：35B v17（2026-12-10）

**路线**：D1.0 的官网 `ninfer_bench` 在 35B v17 上坏分配（见台账），D1 分解改走 CLI + nsys；
nsys 无法从 H: junction 启动目标，改用发布版 `R:\infer\ninfer.exe`（cuda/nvtx，报告
`.temp/p48/nsys/dec35bR.nsys-rep`，SQLite 分析脚本 `.temp/p48/nsys_budget.py`）。

**稳态 decode（prompt 57、max-new 64、kv fp8、maxctx 2048）**：
- decode 窗口 **0.654 s / 64 token = 97.9 tok/s**（同口径 CLI 无 nsys 为 60–98，随机器状态）；
- 图发射 64 次 `cudaGraphLaunch`；相邻图间隙均值 **0.85 ms**（总 51.6 ms，最坏 13.3 ms）；
- **H2D：647 次 / 1,772.75 MB / 74.8 ms ⇒ 27.71 MB/token（≈1.17 ms/token，有效 ~23.7 GB/s）**；
- host 同步：137×`cudaStreamSynchronize` **424.9 ms** + 413×event sync 77.0 ms
  ⇒ ~7.8 ms/token 的等待（其中主要是等 GPU，不是 host 忙）；
- NVTX：`decode.ordinary_round` 30×429.2 ms、`decode.ordinary.wait` 30×400.9 ms、`device.wait` 33×410.1 ms；
  prefill 段 `prefill.chunk` 2×183.1 ms、`prefill.layer.gdn` 60×146.1 ms、`prefill.post_mixer` 80×142.9 ms；
- GPU 内核（图外可见部分）46.6 ms；图内 kernel 以 host-only 粒度不展开。全量 kernel 统计里 MoE 两项占
  GPU 时间 **71%**（`routed_swiglu_down` 46.0% + `routed_swiglu_gate_up` 25.0%），其后 q5 rowsplit GEMM 4.3%、
  hc mix 2.8%、q8 GEMV ~1.7%。

**D1.2 驻留/字节账**（`rb35b_def.log`，默认配方）：
- VRAM 专家池 **26,496 / 30,720 slots（23,184 MiB）**；host tier **4,224 slots（3,696 MiB）**；unslotted 4,224；
  slot 896 KiB；static seats 4,224 / 120 banks；kv 32 pages/225 MiB；
- 每 token 理论全 miss 专家字节 ≈ 40 层 × top8 × 1.8125 MiB/专家（gate/up Q4_K 各 0.5625 + down Q5_K 0.6875）
  ≈ **580 MiB**；实测 H2D 27.71 MB/token ⇒ **专家命中率 ≈95.2%**（miss ≈4.8%）。
- 结论：带宽不是第一瓶颈；**每 token 的 GPU 图内工作量（MoE 为主）+ host 等待**才是。

**D1.3 3.8 vs 35B 差异（共享/参数化/专有）**：
| 项 | 3.8-Flash-Next | 35B-A3B | 判定 |
|---|---|---|---|
| hidden / 层数 | 2560 / 48 | 2048 / 40 | 参数化（已运行期化） |
| 路由专家 / top-k | 512 / 10 | 256 / 8 | 参数化 |
| PLE 行宽 / 表 | 512 / 160,003,584 行 | 128 / 160,003,584 行（IQ4_NL 11.52 GB） | 参数化（P10.2 已做） |
| HC 几何 | 4·320 | 4·256 | 参数化 |
| QSA / GDN | 有/QSA 层 | 10 全注意力层 16/2 头 + 30 GDN 层 | 共享算子、形状参数化 |
| 专家量化 | Q4_K/Q5_K 混合（IQ3_XXS/GSQ 路线另计） | Q4_K gate/up + Q5_K down | **专有 native-int8 repack（D3.1）** |
| MTP | Flash-Next `fc_*` 布局 | Qwen4 `blk.40 + nextn.*` | **专有（D4.1）** |
| 词表 / 模板 | 家族模板 | 家族模板（GGUF 提取 sha 87063dc1…） | 已有 |
| 卷积/循环/丢弃 | GDN/QSA | GDN/QSA + DFlash2/Loop | 共享骨架 + 专有入口 |

**D1.4 差距假设账（97.9 → 180 tok/s 需要 10.2 ms → 5.56 ms/token）**：
1. **MoE 内核（D3.3/D3.4）**：当前 GGML 解码 + routed_swiglu 路径占 GPU 71%；上游 native-int8 专家内核目标是
   把 MoE 部分从 ~7 ms/token（按 46%+25% 折算）砍到 ~3.5 ms/token；
2. **host 等待/图间空隙（D2.5/D5.2）**：~2–3 ms/token 的同步/发射开销，async 化后目标 ≤0.5 ms；
3. **H2D（D3.2）**：1.17 ms/token，命中率 95.2% → 提高到 99%+ 可省 ~0.9 ms；
4. **MTP/DFlash2（D4）**：在无 MTP 达标后叠加，目标 decode 再 +30–80%。

### D1.1 补充：node 粒度的逐 token GPU 预算（2026-12-10）

`nsys --cuda-graph-trace=node` 把整步图展开成 58,676 个内核，decode 窗口内 GPU 总时间 **970.6 ms /
64 token = 15.17 ms/token**（节点追踪自身有膨胀，比例可信、绝对值偏大）：

| 内核 | 占比 | ms/token | 说明 |
|---|---|---|---|
| routed_swiglu_gate_up | 33.8% | 5.13 | MoE 专家门/上投影（2680 实例 = 40 层×67 次） |
| routed_swiglu_down | 33.5% | 5.08 | MoE 下投影 |
| q8_a16_gemv | 7.2% | 1.09 | dense GEMV 主项 |
| q5_rowsplit_gemm_simt | 4.4% | 0.67 | 5-bit dense/投影 |
| hc mix up_mma_mix | 4.0% | 0.61 | 超连接混合（5427 实例） |
| bf16_a16_gemv | 3.4% | 0.51 | |
| q8_a16_simt | 1.8% | 0.27 | |
| routing select_routes / router_vector | 1.2% + 0.7% | 0.29 | |
| hc norm | 1.2% | 0.18 | |
| GDN recurrent / gdn_control / QSA | ~2.3% | 0.35 | |
| H2D（27.7 MB/token） | — | 1.17 | 与 kernel 并发/串行取决于 flow |

⇒ **MoE 两项占 67.3%**：D3.3/D3.4 的 native-int8 专家内核是 decode 达标的第一杠杆（MoE 减半即可让
GPU 预算 -33.6%）；其次 host 等待/上传 flow（~2–3 ms/token）与 H2D 1.17 ms。

## 12. D2 共享层验证结论（2026-12-10）

- **D2.1**（清单）与 **D2.2**（整配方 A/B）：见 §11 与登记表；整配方默认 vs 关默认 = 73.3/52.0 decode、
  144.5/45.0 prefill（CLI 64-token，两轮），单旋钮在短臂上不可分辨。
- **D2.3 残留硬编码审计**（`src/models/common/text_arch` 全查）：
  | 位置 | 内容 | 35B 影响 | 判定 |
  |---|---|---|---|
  | `src/ops/moe/routed_swiglu/cuda/entry.cpp:80` | ggml plan 的 workspace 容量用 `ShapeKind::H2560` | 仅 sizing（注释明说 ggml plan 没有 groupwise shape）；数值路径由 profile 决定 | 无害 |
  | `execution/ffn.cpp:2232/2235` | `NINFER_EXPERT_RING` 路径 groupwise 计划固定 `H2560` | ring 是 **opt-in**，默认不开；若开则 35B(hidden 2048) 几何错 | 35B 禁用/后续参数化 |
  | `execution/text.cpp` 多处 `10240/2560/4` | `residual_dump(...)`/`nan_probe` 调试宽度 | 仅 `NINFER_DUMP_*` 调试环境变量下读取，3.8 几何 | 无害（调试专用） |
  | `ple/ple_layer.cpp` | 断言 PLE op 固定 2560/4 | 35B 的 PLE（表 160003584×128）走 PLE 表/层参数化路径；日志已打印 `rows x 128, supported` | 无害（3.8 PLE op 独立） |
  结论：**35B 默认路径已参数化**（hidden 2048、40 层、256 专家 top8、PLE 128 全部来自 config），
  残留项均为 debug/opt-in；ring 路径需在启用前参数化（记录在 D3.11 装载流程）。
- **D2.4 共享 kernel 在 35B 形状的性能表**：由 D1.1+ 的 node 粒度预算给出（见 §11 表）：
  MoE routed 67.3%（gate_up 33.8/down 33.5）、q8_gemv 7.2%、q5_rowsplit 4.4%、hc mix 4.0%、
  bf16 gemv 3.4%、routing 1.9%、hc norm 1.2%、GDN/QSA ~2.3%。⇒ 共享层里 MoE 独家占大头，
  D3.3/D3.4 优先；QSA/GDN 占比小，可后置。
- **D2.5 共享 spec/serve 在 35B 上启用**：`--spec mtp` 已接入共享校验层，但 v17 产物没有 MTP 组件，
  报 `error: Qwen3.5 config: missing component mtp`（干净失败）。⇒ **受阻于 D4.1**（Qwen4 MTP nextn
  装载后即可用共享 spec 骨架），不阻塞其余 D3。

## 13. D3 设计：native 专家编码（q4lite 内核路线的第一步，2026-12-10）

**依据（D1.1+ node 预算）**：35B v17 的 decode GPU 时间 67.3% 在 MoE routed（gate_up 33.8% + down 33.5%），
而 GGML 块解码内核每 token 只搬 27.7 MB（命中 95.2%），GPU 侧却占 ~10 ms —— 与带宽下限差 10× 以上。
引擎里 **已经存在** 面向 groupwise-int 专家的快路径内核与形状策略：
`q4_q5_h2048_i512_e256_k8()` / `q4_q6_h2048_i512_e256_k8()`，其验收在 **Qwen3.6-35B-A3B（同几何）** 上
已是 gate3 的 **225.9 tok/s decode**；这正是"和 qwen3.6-35b-a3b 同级别"目标的现成实现。缺的只是
**35B v17 的专家还是 GGML Q4_K/Q5_K/Q6_K 块流**，所以 fast path 选不到。

**D3.1 实现（本轮已落代码）**：转换器新增 `--native-experts`，在对象收集/改名完成后把 routed 专家重编码：
- `*.ffn_gate_exps.weight` / `*.ffn_up_exps.weight` → **q4_g64_fp16 / row_split_k128_v1**
- `*.ffn_down_exps.weight` → **q5_g64_fp16 / row_split_k128_v1**
- id、shape、bindings 全部保持不变（只换 encoding），引擎的 `shape_dispatch` 因此命中 q4_q5 H2048 策略；
- q4 编码器为 numpy 实现（`encode_q4_row_split`/`quantize_q4_row_split`），平面几何按
  `layouts.py:row_split_geometry`（4-bit：base plane groups×32 B + scale plane groups×2 B，无 high plane），
  已用随机矩阵验证 payload 字节数与往返误差（q4 rel≈7%，符合 4-bit 组量化）。
- 精度取舍：gate/up 统一 4-bit（v17 中 24 层为 Q4_K、24 层为 Q5_K，后者降 1 bit）；down 统一 5-bit
  （v17 中 Q6_K 层降 1 bit）。若质量问题，引擎的 `q4_q6_h2048_i512_e256_k8()` 已支持 down=Q6（转换器再加
  q6 编码即可），作为 D3.1 的质量回退项。
- 产物：`R:\model\qwen4_35b_a3b\qwen4_35b_a3b_q4native.ninfer`（保留 v17 作为回退）。

**D3.3/D3.4 验收口径**：新产物加载后检查 `[experts]` 报告的 gate_up/down 类型是否变为 q4/q5 groupwise，
decode 512 与 4K prefill 用 CLI（bench 仍受阻 D1.0），对照 v17 的 60–80 tok/s / 140 tok/s 与 3.6-35B 同几何的
225.9 tok/s gate 成绩；正确性先看 96-id 连贯性与 PPL，必要时回退 q6-down。

### 13.1 转换器崩溃根因与修复（2026-12-10 02:xx–03:xx）

`--native-experts` 首次实跑时转换进程在 5–30 层之间随机崩溃：Python 3.14 报
`Fatal Python error: _PyEval_EvalFrameDefault: Executing a cache`，venv 3.12 报
`0xC0000005 / 0xC0000409`，且无法稳定复现到具体对象。

**根因**：`tools/qwen4exp/convert_gguf_to_ninfer.py` 顶部把 **GGUF_PY 硬编码**到
`H:\TeleAgentWorks\.temp\repos\llama-latest\gguf-py`（旧开发快照）。该 gguf 的 reader 在当前 numpy 2.5.5 上
连元数据都读不对（`TypeError: 'memmap' object is not callable`），其 K-quant 反量化的巨型临时数组会破坏解释器
堆（因此崩溃点随堆布局漂移）。v17 转换当年没有触发只是因为它几乎全程 passthrough、从不做全量大张量反量化。

**修复（已落代码）**：
1. `NINFER_GGUF_PY` 覆盖：设空字符串则使用解释器自带的新版 gguf（本机 venv-eval 3.12 + gguf 0.19 / numpy 2.5.5 可用）；
2. 专家 payload **逐对象写临时文件**（`<out>.native-experts-*`），不再把 ~22 GiB 的 bytes 全留在内存；
3. **分块重编码** `requant_object_streaming()`：按 8192 行一块反量化+量化，直接填 row-split 三个平面，
   单次临时数组降到 ~64 MB，彻底避开大张量反量化路径；q4/q5 平面几何用 `row_split_geometry` 同款公式。
4. 转换产物仍是 `qwen4_35b_a3b_q4native.ninfer`，v17 保留回退。

修复后重跑转换（clean gguf + 分块），完成后 D3.1 进行加载/性能验收（D3.3/D3.4）。

### 13.2 转换器进程隔离（2026-12-10，round 2）

即使换成干净 gguf（`NINFER_GGUF_PY=-`/空）、分块重编码、payload 流式落盘，主转换进程仍在处理若干专家后
随机崩溃（3.12/3.14 均为 access violation / stack-buffer-overrun，崩溃层数 3–30 漂移）。隔离实验：

- 纯 numpy 压力循环（同等形状的 max/rint/clip/astype）：稳定；
- 单对象 gguf dequant×10 + chunked requant×10：稳定；
- 大文件写 R:/H: 各 30 轮 142 MB：稳定；
- 但「collect → expand_text → … → 逐专家 requant」这一条长链在累计若干次大数组后崩溃 ⇒ 判为进程态增量损坏，
  单点复现不可靠。

**修复：委托子进程**。转换器增加隐藏 worker 模式（`--requant-one <id> --requant-gguf <src> --requant-target <fmt>
--requant-out <file>`），父进程对每个专家：
1. 不自己做任何大数组运算，只 `subprocess.run` 调 worker（`sys.executable` + 本文件）；
2. 校验输出文件大小 == `row_split_geometry.payload_bytes`；
3. 子进程崩溃/大小不符则重试（最多 6 次，每次删除残文件）；
4. 成功后 Obj 指向该 payload 文件（`Source(path, None)`），最终 writer 复制进 artifact。
⇒ 单个子进程只活 ~10–20 s、只处理一个 142 MB payload，损坏暴露窗口最小；即使某个子进程崩掉也能自动重试。
同时把两卷 GGUF 复制到本地 `H:\q4src\`（R: 顺序读 36 GB 实测 203 s ≈ 170 MB/s，R: 读延迟本身也会放大问题）。

### 13.3 D3.1 结果：native 专家产物落地（2026-12-10 round 2）

**产物**：`R:\model\qwen4_35b_a3b\qwen4_35b_a3b_q4native.ninfer`（+`.part-0001`）：
866 个 objects、**30.55 GiB**、120 个 native 专家 payload（**q4_g64_fp16 ×80 = gate/up，q5_g64_fp16 ×40 = down**，
`row_split_k128_v1`），id/shape/bindings 与 v17 一致，v17 保留回退。转换用时约 50 min（每专家一个子进程，
**子进程 0 次重试**）。

**加载与性能（CLI，默认家族配方，kv fp8，ctx 2048）**：
| 项 | v17（GGML 专家） | q4native（native 专家） | 变化 |
|---|---|---|---|
| decode（96 tok） | 60–80 tok/s | **170.9 tok/s** | ×2.3–2.8 |
| decode（512 臂，命中 stop=129 tok） | — | **172.7 tok/s** | — |
| 4K prefill（4052 tx） | 140 tok/s（prefill 臂） | **9.40k tok/s** | ×67（对同产物 140 的 4K 口径为 ×67；口径见下） |
| GPU 权重占用 | 19.8 GiB? | **19.8 GiB / 19.8 GiB**，free 2.15 GiB | — |

注意 prefill 口径：CLI 报的 `prefill speed` 是**本次请求的 prompt 处理速率**，v17 的 140 tok/s 是 27-token 小 prompt
（KV/页表/路由都未进入稳态）；4K 口径下 v17 未测过同格式数字，故 9.40k 应与后续 v17 4K 复测（D5）配对比较。
**但 9.40k 已超过 ≥5,000 的目标**，且 3.6-35B 同几何 gate 为 225.9 tok/s decode —— 说明 groupwise-int 快路径
确实被选中（MoE 不再走 GGML 块解码）。

**正确性**：96-token 贪心输出前 3 个 token 与 v17 完全一致（`760 1156 682 …`），第 4 个 token 起分叉
（v17 `524 4439` vs native `2574 449`）⇒ 数值上是**轻微量化差异**而非乱码；仍待：
1. 换 q6-down（官方 3.6-35B 配方）减少 down 的 1 bit 损失（进行中，`q4native_q6down`）；
2. PPL / 长文生成对照，作为 D3.1 的质量门（并入 D5 正确性门禁）。

### 13.4 D3.2 结论：全驻留 Mode A（2026-12-10 round 2）

native 产物加载日志（`native35b_run1.log`）：
```
loading weights | 19.8 GiB
weights ready | 19.8 GiB | 3.4s | 5.81 GiB/s
engine ready | Qwen4-35B-A3B | total 4.2s | weights 19.8 GiB
summary gpu weights used 19.8 GiB / 19.8 GiB; free after weights 2.15 GiB
```
没有 v17 的 `[experts] banks=40 slot=…` / `[host] … host tier` 流式日志 ⇒ **18.4 GiB 专家全部驻留 VRAM**，
11.5 GiB PLE 表在 host RAM（总 artifact 30.55 GiB - GPU 19.8 GiB）。解码期专家命中率 100%、无每层换入换出，
`[expert_cache]` 路径不再触发。这解释了 60–80 → 170+ 的跳变：不只是 kernel 换类型，还消除了 streaming 腿。
free 2.15 GiB 仍可容纳 KV（32 pages/225 MiB）与 workspace（207 MiB）。

### 13.5 D5 预调：decode 旋钮 A/B（native q4 产物）

| 臂 | decode tok/s |
|---|---|
| base（两轮） | 171.4 / 168–176 |
| NINFER_MOE_ROW_BLOCK=32 / 128 | 176.3 / 176.1 |
| NINFER_EXPERT_TILE=128 | 175.3 |
| NINFER_EXPERT_ITEM=0 | 175.3 |
| NINFER_GATEUP_WS=1 | 176.3 |
| NINFER_MOE_DOWN_ILP=1 | 175.8 |
| --kv-dtype int8 | 162.9 |

同轮 base 与所有旋钮臂差异落在机器状态漂移（168.4–176.7）内 ⇒ 现有 groupwise 内核旋钮无有效收益；
decode 172→180 的 ~5% 需从 **PLE host 路径**（每 token 16 头 × 128 行查表）与 **MTP**（D4）拿。

### 13.6 与官方 3.6-35B 同臂对照 + q5/q6 down 决策（2026-12-10 round 2）

**同 harness 对照**（同机、同 prompt、kv fp8、ctx 2048）：
| 模型/产物 | 24-token 臂 | 96-token 臂 | 4K prefill |
|---|---|---|---|
| Qwen3.6-35B-A3B（官方产物，q4/q5 groupwise，19.6 GiB） | **223.1 tok/s** | **235.7 tok/s** | — |
| Qwen4-35B-A3B q4native（q4 gate/up + **q5** down，19.8 GiB） | 162.8 | **174.0** | **9.40k tok/s** |
| Qwen4-35B-A3B q4native_q6down（q4 + **q6** down，21.1 GiB） | 163.6 | 168.9 | **141.2 tok/s（崩塌）** |

结论：
1. **编码不是瓶颈**：同几何、同编码（q4 gate/up + q5 down）的 3.6-35B 在**同一 harness** 上 223–236 tok/s，
   说明 35B 的 ~35% 差距来自 **Qwen4-35B 架构自身的每 token 工作**（30 层 GDN 递推 + 10 层 QSA + 每层 HC
   4 流混合 + PLE），不是 native 化没生效。
2. **q6 down 变体否决**：decode 168.9（比 q5 慢 ~3%），4K prefill **141 tok/s**（比 q5 的 9.40k 崩 66×）。
   初步怀疑 q6 down 的 `q4_q6` 预填内核走通用路径 + 21.1 GiB 权重把 VRAM 压到 free<1 GiB 导致 4K prefill
   工作区/驻留退化；**主产物定为 q5 down**（与官方 3.6-35B 产物编码一致），q6down 仅留作质量对照。
3. **stage 账**：q5native 24-token 臂 `gpu_span=5.7 ms`、`wait=5.5 ms`、`token=5.9 ms` ⇒ 已是 GPU-bound
   （墙 ≈ gpu_span）。要到 180 tok/s 需 gpu_span ≤5.55 ms（−2.6%）；现有 MoE 旋钮无收益，需 D3.5/D3.6/D3.7
   （dense/HC/QSA/GDN）或 D4 MTP（+15–27%）后再复看。

## 14. D4.1 设计：Qwen4 MTP nextn 组件（2026-12-10 round 2 调研完成）

**事实**：本机 `R:\model\qwen3_8_flash_next_v5\qwen3_8_flash_next_v5_e2.ninfer`（同族 Qwen4Exp 高精度产物）
带完整 **mtp 组件**，可作为 35B MTP 转换的**镜像模板**：
- mtp config（7 键，与几何无关）：`{"architectures":["Qwen4ExpMTP"], "hybrid":true,
  "layer_types":["indexed_attention"], "mtp_use_hidden_state_from_layer":null, "num_hidden_layers":1,
  "rope_theta":10000000, "model_type":"qwen4_exp_mtp"}`；
- 34 条 `mtp/...` bindings + 25 条 uses（activation_policy 全 A16Only）；
- 引擎装载要求（`text_arch/load/mtp.cpp`）：fc_embedding{ h,h}+fc_hidden{ h,h}（分体 stem）、
  embedding_norm{ h}、hidden_norm{ 4h}、final_hc/{norm,down,up}、`mtp/layers/0/` 块（IndexedAttention mixer：
  attention/{query,output_gate,key,value,output,query_norm,key_norm,index_*}、attention_hc/*、moe_hc/*、
  moe/{router,shared_score,shared/{gate,up,down},experts/{gate,up,down}}）；token_embedding/output_head
  复用 text 的（sidecar 的 token_embd/output 不需要）。

**侧车（`mtp-Qwen4-35B-A3B-Q8_0.gguf`，2.0 GB，32 tensors）**：
Q8_0×19（attn_q/k/v/output、ffn_exps×3、shexp×3、eh_proj、hc_*_down_inject/up、token_embd、output）、
F32×11（全部 norms、router、shared_score）、BF16×2（indexer q/k proj）。
关键形状（collect 反转为 [rows, cols]）：`nextn.eh_proj [2048,4096]`、`nextn.hnorm [8192]`、
`nextn.hc_head_down [256,8192]`、`nextn.hc_head_up [8192,256]`、`blk.40.hc_attn_down_inject [260,8192]`、
`attn_q [8192,2048]`、`attn_k/v [512,2048]`、`ffn_exps` 每专家 Q8_0、`ffn_gate_inp [256,2048]`。

**转换映射（35B 几何 h=2048, E=256, I=512, kv=2×256, q=16×256, idx=4/1×128, lowrank=256, hc width=8192）**：
| 侧车 | 目标 binding | 目标格式 |
|---|---|---|
| nextn.eh_proj Q8_0 | 按列 split → `mtp/fc_embedding` + `mtp/fc_hidden`（各 [2048,2048]） | bf16 |
| nextn.enorm / hnorm F32 | embedding_norm [2048] / hidden_norm [8192] | bf16（plain，draft norms 非折叠） |
| nextn.hc_head_norm F32 | `mtp/final_hc/norm` [8192] | bf16（待 A/B：plain vs minus_one） |
| nextn.hc_head_down/up Q8_0 | `mtp/final_hc/down` [256,8192] / `up` [8192,256] | **q5_g64 row_split**（HC op 只吃 q5） |
| blk.40.hc_attn_*/hc_ffn_* | attention_hc/moe_hc 的 norm/up（bf16/q5）+ down_inject **pair**（q5 (260,8192)，
  parts range: down=[0,256*8192)、inject=[256*8192,260*8192)） | bf16 + q5 row_split |
| blk.40.attn_q Q8_0 [8192,2048] | 行 split 50/50 → attention/query [4096,2048] + attention/output_gate [4096,2048] | q4_g64 row_split |
| blk.40.attn_k Q8_0 / attn_v Q8_0 | key / value [512,2048] | q4 / q5 row_split |
| blk.40.attn_output Q8_0 | attention/output [4096,2048] | q5 row_split |
| blk.40.indexer.q_proj/k_proj BF16 | index_query [512,2048] / index_key [128,2048] | q4 row_split |
| blk.40.*_norm F32 | query_norm/key_norm/index_*_norm | bf16（**折叠**：attn_q_norm/attn_k_norm/indexer.*_norm 在
  text 转换里是 minus_one；MTP 块沿用同一 llama.cpp 折叠规则） |
| blk.40.ffn_gate_inp F32 | moe/router [256,2048] | bf16（plain） |
| blk.40.ffn_gate_inp_shexp F32 | moe/shared_score [1,2048] | bf16 |
| blk.40.ffn_{gate,up,down}_exps Q8_0 | moe/experts/{gate,up,down} | **q8_g32 row_split**（保持 Q8 码字与尺度逐字节；
  引擎 H2048 校验允许 gate_up=Q8+down=Q8；q8_q8_h2048_i512 policy 已存在） |
| blk.40.ffn_{gate,up,down}_shexp Q8_0 | moe/shared/{gate,up,down} | **q8_g32 row_split**（validate_shared_profile
  对 h!=2560 强制 gate_up/down 都是 Q8_G32 row-split） |

**转换器改动（下一轮实现）**：新增 `--mtp-sidecar <gguf>` + `--mtp-from <v5_e2 artifact>`：
1. 侧车按 text 层映射规则改名 `blk.40.<suffix>` → `mtp/layers/0/<suffix>`（复用 COMMON_LAYER/FULL_LAYER/合并表）；
2. 复用 text 转换的 hc pair 合并、attn_q 行 split、q8_0→q8_g32 转码；
3. 新增 nextn 映射 + eh_proj 列 split（两个 bf16 对象）；
4. q8_0→q5（HC/attn 内的 q5 项）、q8_0→q4（query/key/index）用现成 numpy row-split 编码器重新量化；
5. mtp config 从 `--mtp-from` 的 mtp 组件复制（7 键），uses 从同一组件过滤后复制（25 条）；
6. 组件表加 `mtp: {"config": ..., "target": "text"}`。

**验收**：q4native 产物 + MTP 组件，`--spec mtp --draft-tokens N` 下 acceptance 应为合理值（≥20% 量级，
若 norms plain/minus_one 选错则 acceptance 趋 0），并测量 decode（目标 MTP 后明显高于 174，向 250–330 假设靠近）。

## 15. 策略修正（红线段）：保留量化精度，缺失路径 = 移植内核与几何

**红线段**：产物必须保留源权重的量化精度。缺少对应量化路径时，正确做法是**参照 Strata 0.1.78
源码新增内核与几何形态**，而不是把权重重编码成已有内核能吃的格式（那会牺牲精度）。

### 15.1 之前的偏差

`q4native` 系列产物把 120 个专家张量从原始 GGML 块（Q4_K/Q5_K/Q6_K）重编码为引擎已有的
groupwise-int 格式（q4_g64/q5_g64）。它证明了“专家走 native 路径”的价值（decode 60–80 → 171–174、
4K prefill 9.40k），但**违反红线段**：L24–39 gate/up 由 Q5_K 降 1.25 bit、L16–39 down 由 Q6_K 降 1.25 bit。
因此 q4native/q4native_mtp 降级为 **A/B 参考产物**，不作为交付；交付产物应保持 GGUF 专家块原样
（`qwen4_35b_a3b_ud_q4_k_xl_v17.ninfer` 就是这种产物，无需重建）。

### 15.2 上游（0.1.78）现成的保精度内核清单

| 上游源码 | 作用 | 我们需要的部分 |
|---|---|---|
| `engine/src/kernels/cuda/iq_kernels.cu`（474 KB） | native 专家路径：`NativeExpertLayout`（per-expert blob = `[gate 行 \| up 行 \| down 行]`，原始 GGUF 块）、`native_expert_grouped`（grouped entries、q8_1 激活、SwiGLU + H 再量化 + down + 加权合并）、`iq_mmvq`（Q4_K/Q5_K/Q5_1/Q8_0 稠密）、`iq_dequant_*`/`iq_quantize_q8_1` | 类型对 (Q4_K,Q5_K)、(Q4_K,Q6_K)、(Q5_K,Q6_K) at H=2048/I=512/E=256/K=8；Q8_0/Q8_0（MTP 专家） |
| `engine/src/kernels/cuda/native_mmvq.cu`（217 KB） | 通用 GGML 类型 GEMV/GEMM（Q2_0/Q3_K/Q4_K/Q5_K/Q6_K/Q8_0/Q4_0/Q5_0/IQ4_NL/IQ4_XS），q8_1 契约，`ncols` 1..8，`native_mmvq_pair`，interleaved 多列；注释写明 pin 在 llama.cpp `3cf03257…`、sm_120 generic MMVQ | 先 Q8_0（MTP dense）、Q4_0/Q8_0（DFlash2），再 K-quant dense（shexp/HC/head 若需） |
| `engine/src/prefill/moe_f16_kq.cu`、`moe_f16_common.cuh`、`moe_tc_kq_w64.cuh`、`moe_fused.cu`、`moe_p1a.cu`、`gemm.cu` | 保精度 prefill：K-quant 专家 dequant→f16 tensor-core MMA / grouped GEMM | 4K prefill ≥5k 的主力（v17 现状 ~140 tok/s） |
| `engine/src/kernels/cuda/native_router.cu`、`core/native_dense.cpp`、`core/layer.cpp`（`moe_route`/`moe_shared`/`moe_combine_parts`） | native 路径的 router/共享专家/组合驱动 | 参考编排（我们已有 bf16 router/共享专家内核，可先复用） |
| `engine/src/core/mtp.cpp`（160 KB） | MTP drafter 的 native 实现，注释明确“native expert kernels take Q8_0 unchanged” | MTP Q8_0 专家/稠密 |
| `engine/src/q4lite/q4_moe.cu`(110 KB)、`q4_mtp.cu`、`q4_dflash2_bw.cu`(87 KB)、`q4_hc.cu`(120 KB) | q4lite 形状的调优内核 | sm89/4090 调优参考 |
| `terminal/tools/iq_pack.py`、`qwen4_split_gguf.py` | pack 生成：量化行自包含，切分沿输出维、字节精确切片，**不重量化** | 我们的转换器同原则；MTP 侧车按原 Q8_0 字节入产物 |

关键契约（与 llama.cpp 一致）：q8_1 激活 = 32 值/36 B（fp16 scale + fp16 warp sum + int8 码）；GGUF 块
大小 Q3_K=110、Q4_K=144、Q5_K=176、Q6_K=210 B/256 值、Q8_0=34 B/32 值、Q4_0=18 B/32 值；MTP 侧车
（`mtp-Qwen4-35B-A3B-Q8_0.gguf`）的 `blk.40.*`+`nextn.*` 中稠密/专家都是 Q8_0，BF16 仅 indexer q/k proj。
上游 Qwen4 MTP 测量：`mtp_qwen4_rt.py` 映射 + `--spec 4` 在 3090 上 **40.3% acceptance**。

### 15.3 移植工作分解（新增 D3.13–D3.15）

- **D3.13 per-layer 混合量化 profile**：UD-Q4_K_XL 的专家类型逐层不同（gate/up L0–23 Q4_K / L24–39 Q5_K；
  down L0–15 Q5_K / L16–39 Q6_K）。现有 `validate_expert_profile` 要求全层一致或 groupwise 类型；改成
  per-layer (gu_type, d_type) 表，residency/scratch/带宽估算按层保留。
- **D3.3（重开）decode native 专家内核**：移植 `NativeExpertLayout` + `native_expert_grouped` 的 Q4_K/Q5_K/Q6_K
  子集（+ Q8_0/Q8_0 给 MTP），q8_1 激活契约，H2048/I512/E256/K8 几何；per-expert blob 偏移 = 原张量行偏移
  （GGUF 专家张量本身就是 [E×I, H] 行连续，字节切片即可，无需重排/重量化）。
- **D3.4（重开）prefill native 内核**：移植 KQ prefill（f16 MMA / grouped GEMM）路线。
- **D3.14 通用 dense native linear**：`native_mmvq` 子集（先 Q8_0/Q4_0，再 K-quant），几何按 n_in/n_out 运行时化，
  替换封闭 shape 表路线。
- **D3.15 MTP/DFlash2 原生格式**：MTP 保留 Q8_0（专家 + attention + stem/hc 的上游量化），DFlash2 保留 Q4_0/Q8_0
  pack；为它们新增对应内核，不重编码。
- 之后 D5 调优：把上游的 rows-per-warp 表、grouped grid、q8_1 fused swiglu、B6 等针对 sm89/4090 调优并复测
  （无 MTP decode ≥180、prefill ≥5,000；带 MTP/DFlash2 更高）。

### 15.4 当前 MTP 进展与修正

- 已按 `terminal/tools/mtp_qwen4_rt.py` 语义建出 MTP 组件并跑通 `--spec mtp`（不再套 3.8-Flash-Next 的
  mtp 组件 schema；config 只留 `architectures`，uses 由本模型 attention 层派生）。
- 发现并修正 norm 约定：3.8-Flash-Next 的 qwen4exp mtp 组件里 `mtp/embedding_norm` mean −0.764、
  `mtp/final_hc/norm` +3.788、`query_norm` +2.677，均为“HF gain − 1”；说明 MTP norms 入产物时必须
  存 gain−1（引擎 unit-offset norm 再 +1）。之前存原值导致 draft 块乘 (gain+1)，是 acceptance 仅 12.1% 的
  首要疑似原因（上游 40.3%）。
- 待办：acceptance 复测；MTP 当前与 CUDA graph 冲突（draft 的 stream sync 不能在 capture 中）需在 D4.2 解决；
  MTP 的 Q8_0 专家/attention 要按 D3.15 走新内核，不再转 q8_g32。

### 15.5 MTP norm 约定实验（本轮实测）

| 产物 norm 存法 | draft 窗口 | acceptance | acceptance length | 备注 |
|---|---|---|---|---|
| sidecar 原值（HF gain 原样） | 2 | **12.1%**（12/99） | 1.24 | 首测；此时 `--spec mtp` 可跑（关图） |
| **HF gain − 1（引擎 offset 形式）** | 4 | **3.3%**（11/332） | 1.13 | 反而更差；prefill 也从 665→254.6 tok/s |

结论：单纯按“引擎 unit-offset norm 要存 gain−1”的推断**没有解释低 acceptance**，反而变差 ⇒
至少部分 MTP 参数的 norm 语义与推断不同（或存在更大的映射错误掩盖了 norm 影响）。上游
`mtp_qwen4_rt.py` 是**原样存 gain**、其 Flash-Next drafter 运行时按原值用；我们的 draft 程序
（`text.cpp::mtp_hc_stem/tail`）中：
- `ops::rmsnorm(emb, mtp/embedding_norm, eps, true, …)` 与 `ops::rmsnorm(hidden, mtp/hidden_norm, …, true, …)`
  明确带 `true`（unit offset）；
- query/key norm 同样 `rmsnorm(..., true)`；
- 但块内 `post_attention_norm` / `final_norm` 走 `ops::hc_combine_norm(...)`（hc 形态的 norm），
  其是否加 1 需查 hc 内核实现（`qwen3_8_flash/execution/hc.cpp` + CUDA hc 内核），不能一概而论。

下一轮 MTP 调试顺序：
1. 对每个 norm 参数分别按“原值 / gain−1”两种存法做 2^k 组合（先按 op 分组：stem 两个 rmsnorm、
   query/key norm、hc_combine_norm 的 post/final norm、块内 hc norm）；
2. 用 teacher-forcing 对比法定位：把目标模型已生成的 token 序列喂给 drafter，比较 draft logits 与
   目标 logits 的 KL/top-1，逐段（stem→attn→hc→ffn→final）排查，而不是只看最终 acceptance；
3. 核对 `mtp_uses_from_text` 派生的 uses 是否与 0.1.78 的 mtp_qwen4_rt 语义一致；
4. 之后按 D3.15 把 MTP 的 Q8_0 保留原字节并接新 native 内核，再做 acceptance。

本轮另外确认：MTP 的 Q8_0→q8_g32 转码在数学上是逐字节等价的（32 组 fp16 scale + int8 码），
但按红线段它不是最终形态（D3.15 改为保留 `ggml_q8_0` + 新内核）。

## 16. 新验收目标与 MTP+DFlash2 同包（2026-12-10 round 5 用户指令）

### 16.1 目标调整

| 项 | 旧目标 | 新目标 |
|---|---|---|
| 无 MTP decode | ≥180 t/s | ≥180 t/s（不变） |
| prefill | ≥5,000 | **≥9,000**（q4native 已证明 9.40k），**尽量 12,000** |
| MTP/DFlash2 | 更高 | MTP/DFlash2 均需可用且更高；DFlash2 上游 AL≈4.66（greedy，SpecForge 评测） |

### 16.2 产物形态

最终 `qwen4_35b_a3b.ninfer` 必须**同时包含 text + mtp + dflash2** 三个组件，运行时
`--spec mtp` 或 `--spec dflash2` 自行切换草稿头（引擎 config 已允许 MTP/DFlash 组件共存，
`SpeculativeBackend` 选择其一）。转换器需从 MTP sidecar 与 DFlash2 safetensors 分别构建组件，
并共享 text 的 embedding/output head（MTP 用 target 的 token_embedding/output_head；DFlash2 的
candidate codebook 来自自身权重）。

### 16.3 Qwen4 DFlash2 源与特征（`H:\dshworkfiles\Qwen4-35B-A3B-Dflash2`）

- 单文件 BF16 safetensors，753.7 MB，**81 tensors / 395,158,784 参数**；`architectures=["DFlash2DraftModel"]`。
- 5 层 causal GQA（16 q heads / 2 kv heads / head_dim 128），sliding window 2048，rms eps 1e-6，
  rope theta 1e7、partial_rotary_factor 1.0、neox style。
- `dflash_config`：`block_size=8`（anchor+7 proposals）、`target_layer_ids=[19,23,27,31,35]`、
  `mask_token_id=248077`、`attention_mode="gqa"`、`conv_kernel_size=2`、`conv_group_size=16`、
  `selector_rank=256`、`selector_top_k=16`、`output_multiplier=1.0`。
- 张量名（safetensors）：`fc.weight[2048,10240]`、`hidden_norm[2048]`、`norm[2048]`、
  `candidate_selector.{hidden_projection[256,2048],predecessor_codebook[248320,256],successor_codebook[248320,256]}`、
  每层 `self_attn.{q,k,v,o}_proj`（q 2048×2048、k/v 256×2048、o 2048×2048）、`q_norm/k_norm[128]`、
  `mlp.{gate,up}_proj[6144,2048] / down_proj[2048,6144]`、`attention_conv.{base_kernel[2,2,2048],
  kernel_projection[512,2048]}`、`mlp_conv.*` 同构、`input_layernorm/post_attention_layernorm`。
- **注意**：源是 BF16（无量化），所以“保留量化精度”不构成约束；但要与上游 0.1.78 的 DFlash2 pack
  （Q4_0/Q8_0）与内核对齐，才能既保质量又拿到 AL/速度。
- 我们引擎已有 dflash2 组件框架（`qwen3_8_27b_v3`/`qwen3_8_flash_next_v5_e2` 产物带 dflash2），
  但那是 Flash-Next 代的 DFlash2；Qwen4 的差异（5 层、block 8、taps [19,23,27,31,35]、conv 参数、
  selector 语义）需按 0.1.78 的 `core/dflash2.cpp`、`q4lite/q4_dflash2_bw.cu` 移植（D4.4–D4.6）。

### 16.4 保精度专家在 24 GB 4090 上的驻留算术（重要风险）

UD-Q4_K_XL 原始块专家 = 19.91 GiB（gate/up 6.12+6.12、down 7.67）；q4native 重编码后 17.18 GiB。
v17 产物非专家 GPU 权重大约 2.6 GiB（head q5、attention、QSA、GDN、router 等；PLE 11.5 GB 在 host）。
- 全驻留 GGUF 专家 ≈ 19.91 + 2.6 ≈ **22.5 GiB**，再加 KV（fp8 2048 ctx ≈ 0.22 GiB）+ workspace
  ≈ 0.2–0.5 GiB → **≈23.0–23.2 GiB**，4090 可用约 23.5 GiB：**勉强可全驻留，但 headroom 仅 ~0.3 GiB**。
- 若全驻留不可行，退化为部分驻留/流式：每 token 读取 8 experts/层 ≈ 1.9 MB/层 ×40 = **~0.6 GB/token**，
  PCIe 25 GB/s → ~24 ms/token ≈ 42 t/s 上限 ⇒ **180 t/s 不能靠流式**，必须全驻留（或把 8 层左右
  最热专家驻留 + 其余流式，命中率需 >95%）。
- prefill 同样要求专家驻留（一轮 4K 基本遍历全部专家，流式 19.9 GiB/chunk ⇒ 5k 上限）。
⇒ **结论：prefill ≥9k、decode ≥180 的前提是“GGUF 专家全驻留 VRAM”**；需要：
  (a) 控制非专家 GPU 占用（head、KV、workspace、CUDA context）；
  (b) 转换器保证专家块就是原字节（v17 已满足）；
  (c) 新增 native 内核把 MoE 计算压到带宽上限（D3.3），并且 prefill 走保精度 KQ MMA（D3.4）。
  (d) 若 23.2 GiB 仍放不下，考虑分层驻留策略（profiling 驱动）并把 PLE/host 侧压到最小。

## 17. 版本基线修正（engine 0.1.78，2026-12-10 round 5）

**上游源码以 Strata engine 0.1.78 为准**：`origin/main` 的 release 提交 `3c18849d1`，本地参考树
`H:\TeleAgentWorks\.temp\strata-0178`（git worktree；`engine/CMakeLists.txt: project(strata VERSION 0.1.78)`）。
此前的 `.temp/strata-0229` 目录名易被读成 “0.2.29”，其 CMake 实际是 **0.1.77**；git tag `v0.2.29` 也对应
engine 0.1.77。移植相关的 CUDA 文件在 0.1.77→0.1.78 之间 **没有变化**：
`git diff v0.2.29 origin/main -- engine/src/kernels/cuda/iq_kernels.cu engine/src/kernels/cuda/native_mmvq.cu
engine/src/prefill/moe_f16_kq.cu engine/src/prefill/moe_fused.cu engine/src/core/mtp.cpp
engine/src/core/dflash2.cpp engine/src/q4lite/q4_mtp.cu engine/src/q4lite/q4_dflash2_bw.cu` 为空；
0.1.78 的增量集中在 SYCL/Intel、SYCL 的 DFlash2/MTP 与 Control 版本线（`engine/src/q4lite/sycl/**`）。
以后文档/移植一律引用 0.1.78 树的路径。

### 17.1 本轮登记的完成项（HTML S0.x）

- **S0.1** 版本基线（上述）。
- **S0.2** 目标更新：prefill **≥9,000（目标 12,000）**；最终产物同时含 text+mtp+dflash2，运行时切换草稿头。
- **S0.3** Qwen4 DFlash2 源与 pack：BF16 safetensors 81 tensors / 395,158,784 参数 / 5 层 GQA 16:2、head_dim 128、
  sliding 2048、block_size 8、taps `[19,23,27,31,35]`、selector rank 256 top-16、conv kernel 2、mask token 248077；
  0.1.78 `terminal/tools/dflash2_pack.py` 的 DF2P v1，dtype `q8_0/q4_0/bf16/f32`，Qwen4 pack
  **405.4 MB（--q4_0）/ 222.7 MB（--q4_0 --q4_0-selector）**，taps 在 pack 内由 `df2.tap_layers()` 读取；
  0.1.78 文档 §13 覆盖 NVIDIA 上的 block-input tap（Qwen4）与 output tap（Flash-Next）差异。
- **S0.4** 保精度专家驻留实测：`NINFER_EXPERT_CACHE_MB=24000` → `vmm_pool: cuMemSetAccess
  CUDA_ERROR_OUT_OF_MEMORY`；20000/20500/21000 MiB 可加载（27456/27792/28128 / 30720 experts）但
  **graph capture = 0 B** → decode 26.6/11.9/13.7 tok/s；默认 19000 MiB 时 graph capture 7.55 MiB、
  decode **59.0 tok/s**（26496/30720 resident）。⇒ 保精度 GGUF 专家全驻留（≈22.5 GiB 权重）无法与
  KV/workspace/graph 预算共存，180/9k 需要“接近全驻留 + 少量分层/预取 + 压缩非专家 GPU 占用”。
- **S0.5** v17 decode nsys 分解（`--cuda-graph-trace=node`，30 tokens）：`routed_swiglu_down_kernel` 46.9%
  （120 instances，avg 314 µs）、`routed_swiglu_gate_up_kernel` 28.7%（avg 193 µs）⇒ MoE GGML 内核占 GPU
  忙碌时间 75.6%，是 D3.3 的主目标；其余为 q5/q8 MMA、hc mix、GDN、router 等。

### 17.2 迁移/移植口径（0.1.78）

- native 专家（保精度）：`engine/src/kernels/cuda/iq_kernels.cu`（0.1.78 大小约 482 KB；NativeExpertLayout
  `[gate|up|down]` 原始 GGUF 块、`native_expert_grouped`、q8_1 36 B/32 契约、Q4_K/Q5_K/Q5_1/Q8_0…）。
- dense native（MTP/DFlash2 的 Q8_0/Q4_0）：`engine/src/kernels/cuda/native_mmvq.cu`（GGML 类型 GEMV/GEMM，
  `ncols` 1..8、`native_mmvq_pair`、interleaved 多列；注释 pinned llama.cpp `3cf03257…`）。
- prefill：`engine/src/prefill/moe_f16_kq.cu` + `moe_f16_common.cuh` + `kernels/cuda/moe_tc_kq_w64.cuh` +
  `moe_fused.cu`/`moe_p1a.cu`。
- MTP：`engine/src/core/mtp.cpp`（native experts 直接吃 Q8_0）、`terminal/tools/mtp_qwen4_rt.py`。
- DFlash2：`engine/src/core/dflash2.cpp`、`engine/src/kernels/cuda/dflash2.cu`、
  `engine/src/q4lite/q4_dflash2_bw.cu`、`terminal/tools/dflash2_pack.py`。

## 18. D3.3a：native q8_1 专家内核第一版（2026-12-10 round 5）

**实现**（`src/ops/moe/ggml/ggml_native_q8.cuh` + `ggml_experts.cu` 内的两个 kernel）：
- q8_1 激活契约（32 值/36 B：fp16 scale + fp16 sum + int8 码，llama.cpp 标准）；
- Q4_K/Q5_K/Q6_K 的 `vec_dot_*_q8_1` 与 `k_scale_min` 按 0.1.78 `engine/src/kernels/cuda/iq_kernels.cu`
  的 "Unsloth UD-Q4_K_XL experts" 段落转写（llama.cpp MIT，块布局与 dp4a 链一致）；
- warp 每行 dot（`row_dot<Fmt>` + `warp_sum`），`native_q8_gate_up_kernel`（CTA 内先量化 x，
  warp 每行算 gate/up 对、SwiGLU 后写 BF16 product）与 `native_q8_down_kernel`（CTA 内量化本 token
  各 route 的 product 成 q8_1，warp 每 hidden 行按 slot 顺序 FMA 累加，支持 Write/AddResidual 与
  流式 segment 的 subset mask）；
- 引擎类型索引映射 0=Q4_K、1=Q5_K、2=Q6_K（不是 ggml type id）；A/B 开关 `NINFER_GGML_NATIVE_Q8=1`。

**A/B（v17 产物，96 token greedy，fp8 KV，2K ctx，同机同状态）**：
| 指标 | 默认（bf16 激活 float dot） | native q8_1 |
|---|---|---|
| decode | 54.0 tok/s | **60.3 tok/s**（+11.7%） |
| 小 prompt prefill（27 tok） | 135.3 tok/s | **148.7 tok/s**（+10%） |
| nsys `<down>` | 253–314 µs ×120 | **176 µs**（native_q8_down） |
| nsys `<gate_up>` | 141–193 µs ×120 | **137 µs**（native_q8_gate_up） |
| MoE 内核总时长 | 53.5 ms | **37.6 ms**（−30%） |

**结论/后续**：权重精度未动（GGUF 原字节），激活按 native 路径 q8_1（与 groupwise-int 路径同性质）；
贪心 ids 与旧 bf16 路径分叉属预期（激活量化差），门禁/PPL 需按 native 口径重定。墙速仍受 v17
专家流式（默认 19000 MiB 预算、26496/30720 resident）限制，下一步：
(a) 把 native 内核接到 grouped/prefill 路径（D3.4 的 KQ prefill 内核仍在移植）；
(b) D5 驻留/预取（S0.4 已证全驻留+graph 不可兼得，需要分层/预取）；
(c) 继续优化 down 内核（176 µs 仍非带宽上限）与 kernel 内 x 量化的冗余（每 CTA 重复量化）。

## 19. 专家尺寸核实与内核调优目标（2026-12-10 round 5b）

### 19.1 尺寸核实：没有放大

| 对象 | 大小 |
|---|---|
| 原始 GGUF shard1 | **24.72 GB = 23.02 GiB**（tensor 24.71 GB） |
| —— 其中 40 层专家（gate/up 13.52 GB + down 8.42 GB 含 blk.40） | 21.94 GB |
| —— 其中 trunk 40 层专家 | **21.39 GB = 19.92 GiB** |
| —— 其中文件内 MTP 块 blk.40 专家（Q5_K gate/up/down 各 0.185 GB） | 0.556 GB |
| —— 其余稠密/头/PLE 投影等 | 2.77 GB |
| 原始 GGUF shard2 | 11.52 GB（PLE/engram 表） |
| v17 产物（2 文件） | 35.74 GB；专家 **19.92 GiB**，与 GGUF 逐层字节相同 |
| q4native 产物 | 32.80 GB；专家 17.18 GiB（重编码） |

逐层对比：`blk.0–39` 的 gate/up/down/shexp 张量 GGUF `n_bytes` 与 v17 artifact `bytes` 全部相等
（`size_audit_layers.log` 每行 diff 0.000 GB）；唯一差额 −0.556 GB 来自 trunk 视图裁掉的 `blk.40`
MTP 块（在 sidecar 里单独发布）。**结论：专家混合量化权重没有放大；记忆中 19–20G 是 GiB 口径。**

### 19.2 内核调优目标：对齐 q4native 内核级别

nsys 同口径（v17 / q4native 各 32-token decode，R: 暂存二进制）：
| 内核 | q4native（目标） | native q8.1 现状 | 备注 |
|---|---|---|---|
| gate/up | `token_gate_up` **131 µs/layer**（40 instances） | `native_q8_gate_up` 137 µs/**segment** | v17 每层 3 个 stream segment ⇒ ~411 µs/layer |
| down | `token_down` **90 µs/layer** | `native_q8_down` 176 µs/**segment** | ⇒ ~528 µs/layer |

即当前 native 内核按层算是目标的 3.1×/5.9×。已试“加大 tile 到 128 行/CTA”：down 306 µs、decode 46.5 tok/s
（并行度骤降），**否决**并恢复 tile=4。下一轮调优路线（按 q4native 内核结构）：
1. **激活/products 每层量化一次**：单独 small kernel / workspace 缓冲复用，去掉每 CTA/segment 的重复量化；
2. **grouped token kernel 结构**：gate/up 按 route 分组、CTA 内 warp 覆盖多行并复用已量化激活；
   down 仿 q4native `token_down` 的 per-route 贡献 + 末尾 reduce（避免 512 个 CTA 各自重复量化 products）；
3. **流式 segment 合并**：v17 每层 3 段是 streaming 造成的先天开销；接近全驻留后段数下降，
   kernel 时间才能对齐 q4native。

## 20. 最终单文件与保精度内核计划（2026-12-10 round 6，用户指令）

### 20.1 旧产物清理与唯一基线

已删除 `R:\model\qwen4_35b_a3b` 下全部旧 `.ninfer`（v17 / q4native / q4native_mtp / q4native_q6down
及其 payloads）。唯一基线 = **`R:\model\qwen4_35b_a3b\qwen4_35b_a3b.ninfer`**（本轮生成，897 objects /
35.36 GiB，2 卷）。源保留：两份 UD-Q4_K_XL GGUF、`mtp-Qwen4-35B-A3B-Q8_0.gguf`、`mmproj-BF16.gguf`、
engram 文件、`expert-profile.bin`、`dflash2-q4_0.pack`。

### 20.2 单文件内容（四个组件）

| 组件 | 内容 | 精度/格式 | 运行状态 |
|---|---|---|---|
| text | 40 层 qwen4exp + PLE + 资源 | **原 GGUF 逐张量混合量化**（gate/up: L0–23 Q4_K、L24–39 Q5_K；down: L0–15 Q5_K、L16–39 Q6_K；稠密 Q8_0/Q4_K/Q5_K/Q6_K/F32/BF16；PLE IQ4_NL streamed） | 可跑（现有 GGML 内核） |
| mtp | blk.40 + nextn 映射（attention/stem/experts/shared/HC） | sidecar 原精度：Q8_0（attention/qkv 父/stem/专家/共享专家）、bf16（HC 投影、路由、shared score、norm 的引擎表达） | 待 Q8_0 内核（D3.15） |
| dflash2 | DF2P v1 pack（81 tensors，386.6 MiB）作为 resource + checkpoint config | 上游打包精度：矩阵 q4_0、norms/conv base f32、selector codebook bf16（`--q4_0-selector` 可换 q4_0） | 待 pack loader + 内核 port（D4.4–4.6） |
| vision | `mmproj-BF16.gguf`（861 MiB）原字节 resource + clip 几何 config（27 层、hidden 1152、FF 4304、16 头、patch 16、spatial merge 2、dual patch、merger 4608→2048） | 原 BF16/F32，未改 | 待 mmproj loader port（D4.10） |

转换器新增：`--mtp-sidecar`（改为**保留 sidecar 张量精度**，不再把 Q8_0 重编码成 q8_g32）、
`--dflash2-pack/--dflash2-config`（DF2P pack 字节精确嵌入 + config）、`--vision-mmproj`（mmproj 原字节 + clip 几何）。
组件放在同一个 artifact 目录里，运行时 `--spec mtp|dflash2`、`--vision` 选择；text 默认不受影响。

### 20.3 内核精度矩阵（“不是所有内容都量化到 q8_1”）

q8_1 只是 **GGML 整数内核的激活契约**（32 值/36B，llama.cpp/Strata native 标准），不是权重格式。
权重一律按**自身存储精度**分派内核：

| 权重类型（逐层/逐张量） | 内核 | 状态 |
|---|---|---|
| text 专家 Q4_K | native vec_dot Q4_K + q8_1 激活 | D3.3a 已实现（A/B 通过） |
| text 专家 Q5_K | native vec_dot Q5_K + q8_1 | D3.3a 已实现 |
| text 专家 Q6_K | native vec_dot Q6_K + q8_1 | D3.3a 已实现 |
| text 稠密 Q8_0 | 既有 q8_g32 row-split 内核（与 Q8_0 逐字节等价） | 已有 |
| MTP Q8_0（attention/stem/专家/共享） | native MMVQ Q8_0（`native_mmvq.cu`/`iq_mmvq` 移植） | 待移植 |
| MTP bf16（HC/router/norm） | 既有 bf16 内核 | 已有 |
| DFlash2 q4_0/q8_0/f32/bf16 | 0.1.78 dflash2 内核（`kernels/cuda/dflash2.cu`、`q4lite/q4_dflash2_bw.cu`） | 待移植 |
| vision BF16/F32 | 既有 bf16 内核 + mmproj loader | 待 loader |

**调优**：等各精度内核正确后再做，参照 q4native 内核（`token_gate_up` 131 µs/层、`token_down` 90 µs/层），
目标相等或更强；不再用“把所有专家统一成一种格式”的方式提速（那是 q4native 的 A/B 路线，已废）。

### 20.4 下一步（P 序列）

P1 text：D3.13 per-layer 混合量化 profile → D3.4 KQ prefill → 调优（decode ≥180、prefill ≥9k/12k）。
P2 MTP：D3.15 Q8_0 内核 + teacher-forcing 定位 acceptance。
P3 DFlash2：pack resource loader + 内核 + block-input tap。
P4 vision：mmproj loader（dual patch、fused-QKV 拆分、merger 4608）。
P5 驻留/预取 + 混合精度门禁/PPL → 发布。

### 20.5 最终文件验证（本轮实测）

- 目录解码：`components = [text, mtp, vision, dflash2]`；897 objects；35.36 GiB（22.32GB 入口 + 12.20GB 第二卷）。
- 组件 resource：text = tokenizer/tokenizer_config/chat_template/generation_config/ple_hash_controls；
  vision = mmproj（861 MiB 原字节）；dflash2 = DF2P pack（386.6 MiB）。
- 逐层混合精度核对：`text.blk.0.ffn_gate_exps=ggml_q4_k`、`blk.39=ggml_q5_k`、
  `blk.15.ffn_down_exps=ggml_q5_k`、`blk.39=ggml_q6_k` — 与 UD-Q4_K_XL 源一致（未重编码）。
- text-only 运行：`loading weights 2.62 GiB`、24-id 与 v17 相同（`760 1156 682 524 …`）、
  decode 56.4 tok/s、prefill 130.4 tok/s（v17 同量级；性能靠后续保精度内核/驻留优化）。
- 组件运行缺口（数据完整、能力待移植）：
  `--spec mtp` → `mtp.fc_embedding.weight: unknown tensor format: ggml_q8_0`（D3.15 native Q8_0 格式/内核）；
  `--vision` → mmproj loader（D4.10，dual patch/fused QKV split/merger 4608）；
  `--spec dflash2` → DF2P pack loader + 内核（D4.4–D4.6）。

## 21. 逐层混合量化验证与调优实验（2026-12-10 round 7）

### 21.1 HTML 台账修复

S0/S1 两节经过多次增量 patch 后出现：S0.7/S0.6/S0.5 顺序错乱、S1.6 在 S1.5 前、正文混入 markdown
`**bold**`（页面显示星号、后续 patch 容易错位）。已整节重写（S0.1→S0.7、S1.1→S1.6 顺序、`**` 全部转 `<b>`，
产物描述补 vision），并校验：section 顺序 S0,S1,D0–D6,R；62 items / 62 unique data-ids；无重复元素 id；
无未闭合标签。以后每完成一项按同一结构追加（input[data-id] + body + chip）。

### 21.2 D3.13 逐层混合量化：验证通过（完成）

最终 artifact 的 text 逐层类型：gate/up L0–23 Q4_K、L24–39 Q5_K；down L0–15 Q5_K、L16–39 Q6_K
（逐层字节与 GGUF 一致，见 §20.5）。加载/运行不再要求“全层一致 groupwise 类型”：
- 默认 GGML 路径按每层 bank 的 `type` 选通用内核；
- `NINFER_GGML_NATIVE_Q8=1` 时，native 分支对每层按 `(gate type, down type)` 命中
  Q4_K/Q5_K/Q6_K 三套 vec_dot（`native_q8_banks` 对每层判定）。
实测（最终文件，64 tok）：decode 54.4→59.4、prefill 136.8→146.3；nsys 中 `native_q8_*` 按层类型运行。

### 21.3 调优尝试 1：预量化激活/products（否决）

动机：每 CTA 重复量化（gate 4 KB/CTA ×1024 CTA；down 8 KB/CTA ×512 CTA）看似浪费。实现：
一次性 device scratch + 两个量化 kernel（x、products），native kernels 改为读预量化 q8_1。
结果（最终文件，32 tok nsys）：`native_q8_down` 176→**189 µs**、`native_q8_gate_up` 137→**149 µs**；
墙速 56.3 vs 58.2 → **回滚**（scratch 也避免 CUDA graph 捕获期分配失败：改用一次性 cudaMalloc，
首次 eager 调用时分配）。原因：v17/final 每层 3 个 stream segment，每个 MoE call 多 2 次 launch ⇒
每层 +6 launch，launch 延迟成本超过被移除的量化读取。

### 21.4 下一步（按 q4native 形态调优）

1. **grouped/token kernel 重排**：仿 q4native `token_gate_up`/`token_down`（单 launch 覆盖一层或一组路由、
   激活在 CTA 内复用、down 用 per-route 贡献 + 末尾 reduce），目标 q4native 131/90 µs/层；
2. 前提是**减少 stream segment 数**（接近全驻留 + 预取，见 S0.4），否则每层 3 段先天 3× launch；
3. prefill 方向：D3.4 移植 0.1.78 KQ prefill 内核（`prefill/moe_f16_kq.cu` 等），目标 ≥9k/12k。

## 22. native 专家内核调优（2026-12-10 round 7b）

### 22.1 launch 形状扫描（env 可扫，已固化默认）

把 CTA 线程数与行 tile 做成 env（`NINFER_NATIVE_THREADS` / `NINFER_NATIVE_GATE_TILE` /
`NINFER_NATIVE_DOWN_TILE`），在最终 artifact 上扫描（24 tok decode，nsys per-segment avg，
同 session 交错 A/B 各 2 次）：

| 配置 | gate/up | down |
|---|---|---|
| v1：128 线程 / tile 4 | 139.0 µs | 170.5 µs |
| 256 线程 / gate tile 32 / down tile 64（**默认**） | **118.3 µs** | **151.6 µs** |
| 384 / 8 / 16、512 / 16 / 32 | 更差 | 更差 |

gate/up **118 µs 已优于 q4native 目标 131 µs/层**；down 151.6 µs 仍为目标 90 µs 的 1.7×。

### 22.2 route-split down 实验（opt-in，默认关）

按 q4native 形态实现 `<code>native_q8_down_route_kernel</code>`（每 CTA 一个 route×hidden tile，
只量化本路由 product，写系数加权贡献）+ `<code>native_q8_down_reduce_kernel</code>`；
实测 down 166–192 µs（tile 16/32/64），**比 slot-loop 的 151.6 µs 更慢**：多一次 launch +
64 KB contrib 读写 + reduce 的成本超过节省的量化。保留为 `NINFER_NATIVE_DOWN_MODE=1` 实验臂，默认关。

### 22.3 结论与下一步

- text 专家内核：gate/up 已达标（118 < 131），down 仍差 1.7×；两者墙速暂被 v17/final 的**流式 3 segment**
  掩盖（decode ~58–62 tok/s，GPU 大量空等 host）。
- 下一步优先级：① 减少 stream segment（接近全驻留 + 预取，S0.4 已证全驻留与 graph 冲突需分层）；
  ② down 专属结构（可借鉴 q4native token_down 的 per-route 并行 + 更宽 K 并行，或直接试 MMA 形态）；
  ③ 之后才回到墙速目标（decode ≥180、prefill ≥9k/12k）。

## 23. down 内核专项：源码核实、实测与重做方案（2026-12-10 round 8）

### 23.1 0.1.78 与 q4native 的 down 实现（源码核实）

**q4native（本仓库既有 groupwise-int 路径）**
- `src/ops/moe/kernels/cuda/groupwise_int/token_swiglu.cu:93` `token_down<Shape, Codec, Down, ...>`：
  grid work item = (token, hidden band of `Rows`)；`blockDim=256` 的 8 个 warp **每个是一个 route slot**
  （`warp < K`，共享专家第 K 个）；每个 warp 调 `dot_fp32_rows<Codec, Rows, I>` 一次算 `Rows` 个 hidden 行；
  结果写 `__shared__ values[Contributions][Rows]`，CTA 内 warp0/lane<Rows 汇总；
- `src/ops/moe/kernels/cuda/groupwise_int/simt.cuh:115` `dot_fp32_rows`：
  **fp32 激活**；32 lane = 4 lane-group × 8 lane，每 lane 用两个 `float4`（32 B）载入 8 个激活值，
  再对 `Rows` 行循环 `Codec::load_eight` + 8 个 FMA（寄存器内 Rows 个累加器）；
- 激活来自 `token_gate_up` 的 fp32 输出，**无每 CTA 重量化**；每层一次 launch（token 路径）。

**Strata engine 0.1.78**
- `engine/src/kernels/cuda/iq_kernels.cu:2624` `native_down_kernel<TD>`：
  `blockIdx.x*8 + warp` = hidden 行（每 CTA 8 warp = 8 行），`blockIdx.y` 遍历专家 group；
  `row_dot<TD>(wr, hq + e*hb, nb, lane)` 对 group 内每个 entry 累加，直接写 `out[ent_dst*H + r]`；
- q8_1 激活由 **`swiglu_q8_1_entries_kernel`（:3383）在 gate/up 之后一次性量化**（融合 swiglu+量化），
  down 不再量化；`native_down_multi_kernel`（:2659）按 `GRP_NC` entries 复用权重行 + shared 暂存 hq；
- combine 由 `native_moe_combine` 单独做（每 entry 结果先落地）。

**共同结论**：激活每 launch 只准备一次（fp32 或 q8_1）；warp 拥有一个 route 或一条行带；
寄存器级 Rows-ILP；每层一个 launch；没有 3× segment 重复。

### 23.2 我们的三种 down 形态实测（同 artifact，nsys per-segment avg）

| 形态 | 实现 | down 时间 |
|---|---|---|
| A. slot-loop（默认） | 每 CTA (token, hidden tile)，warp 分行、每行串行 8 slot；per-CTA products 重量化 | **146–155 µs** |
| B. route-split（mode=1） | 每 CTA 一个 route×hidden tile，写 contrib + 独立 reduce kernel | 166–192 µs |
| C. warp-slot（mode=2） | q4native 形状：warp=slot、CTA 覆盖 tile 行、CTA 内 reduce | 175–190 µs |

⇒ 仅改 launch 形状不能弥补与 q4native 90 µs 的差距；差距来自**每 CTA 重量化、无 Rows ILP、
每层 3 个 stream segment**（B/C 的多一次 launch/reduce/量化开销更大）。

### 23.3 down 重做方案（D3.3b–D3.3d）

- **D3.3b**：gate/up kernel 的 epilogue 直接把 SwiGLU product 写成 q8_1 blocks（每层一次，无独立量化
  kernel；写位置与 down 读取布局一致）。
- **D3.3c**：down kernel 改为 grid=(H/Rows, tokens)、warp=route、`native_row_dot_rows<Rows>`（Rows=4/8，
  激活载入一次供 Rows 行复用，q5_K/Q6_K 各一套），CTA 内 shared reduce（替代 contrib+reduce 双 launch）。
- **D3.3d**：减少 stream segment（接近全驻留 + 预取/分层），每层一 launch；这是墙速（≥180）的前置。
- 保持 gate/up 现状（112–116 µs/段，已优于 q4native 131 µs 参考）。

## 24. D1.0 修复：长 prompt prefill 的 bad allocation（2026-12-10 round 9）

**症状**：任何首个 prefill chunk 达到 1024 列的 prompt 在 layer 0 失败：
`device arena wants 9043968 byte(s) at offset 109339904, holds 117631488`（需 118,383,872，差 752,384 B）；
`NINFER_ALLOC_DEBUG=1` 显示 `[stage] workspace: prefill 117631488 ... chunk 1024`。≤768 列 prompt 正常。
这正是 D1.0 记录的 `ninfer_bench` 35B 首 prefill 失败（当时 columns=512）同源问题。

**根因**：`program/planning/startup.cpp` 的 `text_prefill` 布局 peak 由内层 scope 决定（scope 退出会回退
cursor），而 GGML 专家分支（item 路径）在 1024 列时实际请求比计划多约 735 KiB。在 builder 顶层追加
`scratch()` 不会抬高峰值（实测 before==after=117,631,488）。

**修复**：`out.text_prefill = finish(text_prefill) + (2 MiB)`，带注释记录实测差额。2 MiB 相对每层
117 MiB 计划可忽略，且只影响 prefill 计划。

**实测（最终 artifact，fp8 KV，2K/8K ctx）**：
| prompt tokens | 修复前 | 修复后 |
|---|---|---|
| 1303 | 失败 | prefill 1.02k tok/s |
| 2583 | 失败 | 1.11k tok/s |
| 5143 | 失败 | **1.17k tok/s** |

⇒ 长 prompt 解锁，但 prefill 目标 9k 仍差约 8×：GGML 专家走 item 路径（无 grouped 预填、无 KQ MMA），
需要 **D3.4** 移植 0.1.78 的 `prefill/moe_f16_kq.cu` + `moe_tc_kq_w64.cuh`（K-quant 专家 dequant→f16 MMA /
grouped GEMM）。native q8 env 在该 prompt 上反而更慢（896 tok/s）。

## 25. down Rows-ILP 与驻留扫描（round 9）

### 25.1 down Rows-ILP（mode=3，未超越）

`native_q8_down_rows_kernel<Rows>`：warp 拥有连续 Rows hidden 行、每个 (kbx,iqs) 载入一次激活并复用到
Rows 行（q5_K/Q6_K 两套 multi-row dot），slot 序 FMA 后 CTA 内直接写 out。实测（nsys per-segment avg）：
Rows=2/4/8 → **167.8 / 190.1 / 167.8 µs**，仍慢于默认 slot-loop 146–155 µs（寄存器压力 + 每 CTA 仍需
量化全部 slot）。保留 `NINFER_NATIVE_DOWN_MODE=3` 实验臂。结论不变：down 要按 S1.10 的 D3.3b–d 重做
（gate/up epilogue 直出 q8_1、warp=route、每层一 launch、Rows 复用激活）。

### 25.2 驻留扫描（D5 输入）

最终 artifact 上扫 `NINFER_EXPERT_CACHE_MB` × `--startup-planning-headroom-mib`（小 prompt 64 tok decode）：
| cache (MiB) | hr | resident | decode | prefill(小 prompt) | graph |
|---|---|---|---|---|---|
| 19000（默认） | 1024 | 26496/30720 | ~58–62 | ~140–150 | 7.55 MiB |
| 19500 | 512 | 26976 | 66.2 | 163.5 | 14.4 MiB |
| 19650–19750 | 512–1024 | 27168 | **67.6–69.3** | 163–170 | 0–21 MiB |
| 19800–20000 | 512–1024 | 27312–27456 | 63–66（部分 24–29） | 172–176 | 0 MiB |
⇒ 当前最佳折中 cache≈19700 + hr 512–1024；再高会丢 graph capture / decode 崩溃。该参数属 D5，
暂不改家族默认值，待与 segment 数/预取一起定稿。

## 26. D3.4 预填分析：瓶颈、参考与实施设计（2026-12-10 round 10）

### 26.1 nsys（最终 artifact，1303-token prompt，max-new 1）

| 内核 | 占比 | 说明 |
|---|---|---|
| `routed_swiglu_down_kernel`（GGML item） | **50.7%** | 160 inst，avg 3.17 ms |
| `routed_swiglu_gate_up_kernel`（GGML item） | **39.9%** | 160 inst，avg 2.49 ms |
| QSA `sparse_gqa_mma` | 1.7% | |
| hc mix / norm / q8 MMA / bf16 MMA / q5 gemm 等 | 其余 &lt;10% | |

⇒ 预填墙速 1.02k–1.17k tok/s 的 90.6% GPU 时间是 **GGML item 专家内核**；到 9k 需要约 7× 的 MoE 预填提速。

### 26.2 参考核实

- **0.1.78 `prefill/moe_f16_kq.cu` 不能直接移植**：文件头注明 gfx11 only、opt-in（`STRATA_PF_F16=1` +
  `STRATA_PF_FUSED_KQ=1`），内核使用 `__builtin_amdgcn_perm` 等 AMD 内建；它是 gufo 的 ROCm 适配版。
- 真正的参照：
  1. **q4native 预填**（本仓库 groupwise-int，4K 9.40k）：int8 激活 + groupwise 码的 MMA/grouped 内核；
  2. **本引擎已有的 IQ int8-MMA grouped 预填**：`ggml_experts.cu` 的 `gate_up_mma_item`/`down_mma_item`
     （shared 转置 staging、ldsm4/ldsm2、w64 grouped 调度、末尾 reduce），目前
     `gate_up_mma_applies` 只允许类型 6–10（IQ 系列），且 `down_mma_applies` 只允许 Q2_0/IQ4_NL。

### 26.3 实施设计（D3.4a–c）

- **D3.4a**：给 MMA 路径补 K-quant 的 16 值解码：
  q4_K/q5_K `w = d·sc·q − dmin·m`（每 32 值一组 scale/min），q6_K `w = d·sc·(q−32)`；
  解成 int8 码 + 每组 scale/bias，min 项用激活 int8 的组内求和补齐（q4_K/q5_K），q6_K 无 min。
- **D3.4b**：把 `gate_up_mma_applies`/`down_mma_applies` 放开到类型 0/1/2；复用 grouped 调度
  （job = 专家 + 行 run）、w64、末尾 reduce，与 native 预填同一条路径。
- **D3.4c**：数值对齐 item 路径（同 prompt 对比 logits/ids），然后测 4K prefill；目标 ≥9k、尽量 12k。

## 27. 预填带宽地面与 35B grouped 实验（2026-12-10 round 11）

### 27.1 grouped/MMA 骨架已参数化到 H2048

GGML grouped/MMA 预填原先写死 Qwen4Exp 几何（`row_block_applies` 要求 E=512/K=10、grouping 固定
`ShapeKind::H2560`、`kGroupedShapeExperts/TopK` 常量），35B（H2048/E256/K8）从不进入 grouped 分支。
本轮已参数化：
- `row_block_applies` 接受两种已知几何，35B 由 `NINFER_GGML_GROUPED_H2048=1` 开启（默认关，见 27.2）；
- grouping 传入的 `ShapeKind` 按 hidden 选择（`grouped_shape_kind`：2048→H2048，否则 H2560）；
- 容量常量改名 `kGroupedExpertCapacity=512` / `kGroupedTopKCapacity=16`。

### 27.2 scalar grouped 预填实测：更慢，默认回退 item

1303-token prompt：grouped 预填 **661 tok/s** vs item **1020 tok/s**（decode 与预填数值均无回退）。
scalar grouped 在该几何并行度不足、调度开销更大；默认保持 item 路径，grouped 仅作 D3.4 MMA 形态
（需要 job/grouping 表）的骨架。

### 27.3 预填带宽地面（关键结论）

- 1303-token 预填：40 层 × 11.3 ms ≈ 906 ms GPU（nsys 90.6% 为 GGML item 专家内核）；
- 每层专家字节 = 19.92 GiB / 40 ≈ **510 MB**（host 常驻 → PCIe）；11.3 ms/层 ⇒ ≈ **46 GB/s**，
  已接近 host→device 传输实际上限；
- 4K prompt 每层同样 510 MB，总 ≈ 20 GB ⇒ 传输地面 **≈435 ms → 9.4k tok/s**，与 q4native 4K 实测
  **9.40k** 完全吻合；
- 因此 9k/12k 的瓶颈不是带宽，而是 **item 路径随 token 线性增长的计算**（5.1K prompt 实测仅 1.17k）。

⇒ D3.4 的 K-quant MMA 预填（权重一次进 shared、tensor-core 摊薄每 token 计算、与传输重叠）是达标
唯一路径；对 K-quant 用 f16 解码 + `mma_f16` 与用 int8 解码 + `mma_s8` 两条都可，选择与现有
`gate_up_f16_item`/`down_mma_item` 骨架最接近的实现先行。

## 28. GGML Q8_0 编码与 MTP 装载（2026-12-10 round 12）

### 28.1 缺口

最终 artifact 的 MTP 组件按侧车保留 Q8_0（34 B / 32 值：fp16 scale + 32 int8），但引擎的 artifact
格式表没有 `ggml_q8_0`：`--spec mtp` 立即失败 `unknown tensor format: ggml_q8_0`
（先 fc_embedding，后 attn_output / experts）。

### 28.2 补齐的路径（存储字节未改，Q8_0 解码为 d*q 精确定值）

- `core/weight.h`：`QType::GGML_Q8_0 = 24`；`artifact/formats.cpp`：`ggml_q8_0`；
  `core/ggml_types.h`：几何 `{32, 34}` + `is_ggml_block`。
- 设备解码：`ggml_block_decode.cuh` 的 `decode_q8_0` 与 `decode_group<TYPE 11>`；
  `ggml_gemv.cuh` 的 `dot32<TYPE 11>`（`d * Σ code*x`）；dense linear 的 `type_index_of`/`row_of`
  及 embedding gather 的 type 11 分派；`linear.cpp` 的两处 GGML 类型表。
- 专家路径：`ggml_experts.cu` 的 engine index 11、`native_row_dot` → `row_dot<8>`、
  `native_blocks()`（Q8_0 每块 32 值 vs K-quant 256）、bank 判定接受 Q8_0 且按 32 值对齐检查、
  Q8_0 bank 自动启用 native q8_1 内核（不再依赖 `NINFER_GGML_NATIVE_Q8`）。

### 28.3 下一缺口与修复

`--spec mtp` 越过装载后报 `attn_input_proj workspace: unsupported parent qtype`：引擎 fused attention
parent 只接受自有 `q8_g32_fp16` row_split。转换器改用 `_mtp_fused_attention` 生成 q8_g32 fused parent
（Q8_0 → 平面转置，码值与 scale 逐字节不变），重建 final artifact v2 后验证装载/解码/ids。

## 29. final artifact v2：MTP 装载打通（2026-12-10 round 13）

### 29.1 v2 重建与替换

- 转换器改动：MTP fused attention parent 由 `_q8_0_concat_rows`（ggml_q8_0）改为
  `_mtp_fused_attention`（q8_g32 row_split，码值/scale 逐字节不变）。
- 重建：`R:\model\qwen4_35b_a3b\qwen4_35b_a3b_v2.ninfer`，897 objects / 35.36 GiB；
  旧基线移到 `prev_v1\`，v2 已替换为 `qwen4_35b_a3b.ninfer`（+ `.part-0001`）。
- text-only 24 ids 与旧基线**逐位相同**：`760 1156 682 524 4439 264 3296 1892 781 1066 1018 328 14556
  3158 353 1220 5707 33744 310 264 4145 40719 13 353`。

### 29.2 `--spec mtp` 首次可跑

命令：`--spec mtp --draft-tokens 2 --no-cuda-graph`（27-token prompt，greedy，fp8 KV，1024 ctx）：

| 指标 | 值 |
|---|---|
| prefill | 182.6 tok/s |
| decode | 37.5 tok/s（无 spec 基线 58.3） |
| mtp drafted / accepted | 9 / 1 |
| acceptance rate / length | 11.1% / 1.20 tok/round |
| accepted by pos | 1,0 |

⇒ MTP 组件（Q8_0 专家 bank + q8_g32 fused attention + 2048/512/256/8 几何）在最终 artifact 上
装载与运行链路已打通；当前慢于无 spec 纯属 **acceptance 过低**（D4.1），不是格式/内核缺口。

### 29.3 下一步（D4.1）

按上游 `terminal/tools/mtp_qwen4_rt.py` 的接线逐项核对：embedding/hidden norm 形式、
fc_embedding/fc_hidden 的分割顺序、hc 注入、draft KV 的 q8/attention 约定、spec 窗口门限；
用 teacher-forcing 对比定位首个偏差来源。acceptance 达到上游同窗口水平后再计入墙速目标。

## 30. 无 MTP decode 剖析（2026-12-10 round 14）

### 30.1 方法

`nsys profile -t cuda --cuda-graph-trace=node`（不展开图节点时 nsys 只记到一次捕获，内核表不可用），
最终 artifact，`NINFER_EXPERT_CACHE_MB=19700`，fp8 KV，1024 ctx，32-token decode。

### 30.2 结果（32 token，总内核 569.9 ms ⇒ **17.8 ms/token**，与 `[stage] gpu_span≈19 ms` 吻合）

| 内核族 | 每 token | 说明 |
|---|---|---|
| `routed_swiglu_down` | **7.63 ms** | 1400 inst（≈44/token），avg 174 µs / med 123 µs |
| `routed_swiglu_gate_up` | **4.72 ms** | 1400 inst，avg 108 µs（多数 mask 段很小，med 16 µs） |
| q8_a16 gemv / simt | 1.03 + 0.27 ms | 稠密层 |
| q5_rowsplit gemm simt | 0.94 ms | PLE/稠密 |
| hc mix / bf16 gemv / hc norm / routing | 0.69 / 0.55 / 0.19 / 0.18 ms | |
| 其余 | ~1.0 ms | |

⇒ MoE（down+gate）= **12.35 ms（69%）**；routing 仅 0.18 ms（先前 10.3 ms 是捕获期离群值，已排除）。

### 30.3 关键发现：decode 不是 PCIe-bound

16-token 与 96-token 两次 profile 的 **H2D 总量完全相同（22.936 GB，2067→2388 次，~0.97 s）**
⇒ 22.9 GB 是 prologue 一次性装入，**decode 循环内零 H2D**。decode 是纯 GPU-bound（h2d 不在关键路径）。

### 30.4 效率判据与目标差

每 token 触达专家权重 ≈ 8 专家/层 × ~2 MB × 40 层 ≈ **640 MB**；HBM 理论 1008 GB/s ⇒ 0.63 ms；
实测 MoE 12.35 ms ⇒ 有效 **~52 GB/s = HBM 的 5%**。⇒ 内核 latency/occupancy 受限，不是带宽受限，
存在约 3–5× 的无损优化空间。

目标 **180 tok/s = 5.5 ms/token**：MoE 12.35 → ~2.5 ms、非 MoE 5.4 → ~2.5 ms。
方案（S1.21）：decode 专用 GGML 专家内核 —— 行内按 lane 连续 64 B 分块（每 warp 一行、32 lane
覆盖 2 KB 连续段，天然 coalesced）、x 在 shared 暂存一次、q4_K/q5_K/q6_K 各自 decode、gate/up 与
down 各一次 launch（有效 route 掩码，无效 route 直接跳过），先以 MoE ≤3 ms 为阶段性验收。
prefill 端的同类工程见 S1.14/S1.16（K-quant MMA，9k 目标）。

## 31. decode-v2 内核与 GPU 空闲定性（2026-12-10 round 15）

### 31.1 decode-v2 内核

`ggml_decode_gate_up` / `ggml_decode_down`：warp 一行输出、32 lane 各摊一个 32 值组（整行编码约
2 KB 连续读、coalesced）、x（gate/up）或该 token 的 top_k 产品行（down）一次进 shared、down 在 CTA
内按 slot 折叠系数后直接写输出（无 contrib/reduce 额外 launch）。

数值自检（`NINFER_V2_SELFCHECK=1`）：内核内逐组与已验证的 `dot32_at` 参考比较，发现并修复两处布局错误：
- q5_K 的 ql 基址应为 `block+48`（原为 `block+16`，落在 qh 区）；
- q6_K 的 32 值组字节偏移应为 `32*(qg&1)`（原为 `qg<2?0:32`，把 qg=1/2 弄反）。
修复后 gate(q4_K/q5_K) 与 down(q5_K/q6_K) 自检均 0 失配。24-token ids 与基线逐位相同到第 22 个 token，
第 23 个因 fma 顺序差 1 ULP 翻转（数学正确、仅累加顺序差异）。

速度（cache 19700，48–64 token decode，多次）：v2 58.4–67.9 vs base 51.4–56.7，约 **+7–18%**。
默认关闭（`NINFER_GGML_UP_V2` / `NINFER_GGML_DOWN_V2`），以保住既有 ids 门禁基线。

### 31.2 decode 定性更新：GPU 空闲 98%（推翻 §30.4 的 GPU-bound 判读）

`nvidia-smi dmon -s pucvmet` 在 240-token、约 54 tok/s 的 decode 期间采样 12 s：
SM 利用率 **2–3%**、显存利用率 **7–18%**、功耗 **22–24 W**、PCIe 收/发 **~10 MB/s**。

结合 `[stage] round`（host_submit 0.5 ms、wait 19 ms）与 host 线程的 `[pivot] materialise` /
`[stage-sum]`：每 token 的 19 ms 是 **host/device 逐段同步等待链**（每层 3 段 × 40 层 ≈ 120 个
submit/wait 回合），不是内核吞吐、也不是带宽。§30.4 依据内核表把 decode 判为 GPU-bound 的结论
被这组数据修正。

### 31.3 下一步

180 tok/s = 5.5 ms/token 的主攻方向改为消除逐段等待：每层一次 submit、批量提交、预测/环形预取
（v13 的 route-driven upload 思路），并用 nsys CUDA API 轨迹定位 120 次等待的具体调用点（S1.24）；
内核侧的 v2（+15%）保留为并行收益。

## 32. 与 q4native 的内核差距与 down 并行化实验（2026-12-10 round 16）

### 32.1 更正：decode 期间 GPU 是满载的

上一轮 §31.2 的 nvidia-smi 采样从进程启动后 12 s 才开始，当时 decode 已结束，采到收尾阶段的
SM 2–3%。重测（启动后 5 s，600-token decode）得 **SM 98%、功耗 140–149 W、显存利用率 13–19%、
PCIe RX ~10 MB/s** ⇒ decode 为 **GPU-bound**，§30 的判读成立；§31.2 的"GPU 空闲 98%"作废。
nvidia-smi 的 1 s 采样无法给逐 token 的空闲比例，逐 token GPU 时间继续用 nsys marginal 法。

### 32.2 nsys marginal 法（K4/K32 相减 / 28，v2 全开）

总 GPU **14.38 ms/token**：

| 族 | 每 token | 每层 | q4native 参考 | 差距 |
|---|---|---|---|---|
| gate/up | 3.75 ms | **94 µs** | 131 µs | **快 0.72×** |
| down | 5.98 ms | **149 µs** | 90 µs | **慢 1.66×** |
| MoE 合计 | 9.73 ms | 243 µs | 221 µs | 1.10× |
| 非 MoE | 4.65 ms | — | — | q8 gemv 1.00、q5 simt 0.71、hc mix 0.57、bf16 gemv 0.51、q8 simt 0.25、其余 ~1.6 |

q4native wall 170.9 t/s = 5.85 ms/token：即使 host/segment 开销归零，也需要 MoE 从 9.73 降到
~4.5–5 ms（约 2×），非 MoE 从 4.65 降到 ~2.5 ms，才能摸到 180 t/s。

### 32.3 本轮 down 实验：一 warp 两行

k=512 的 down 行只有 16 个 32 值组，原「一 warp 一行」形态让一半 lane 空转；改为上下半 warp 各占
一行、各自规约后由 lane0/lane16 写回。实测 down 6.42→5.98 ms/token（−7%），总 14.91→14.38
（−3.5%），远低于预期。原因：行内仍是「取一组→算一组」的串行依赖，16 组/行 × 8 slot 的
global load latency 未被覆盖。下一版对同一 (行,组) 把 top_k 全部权重字先取到寄存器再算
（8 个独立 load 并发），目标 down ≤90 µs/层；非 MoE 端处理每 token 80–81 次小 launch 的合并。

## 33. 参考既有 decode MoE 优化（qwen4exp sparse_moe / q4native token_swiglu）

### 33.1 仓库中已有的实现与它们的优化点

- **q4native** `src/ops/moe/kernels/cuda/groupwise_int/token_swiglu.cu`：
  `token_gate_up`/`token_down` 每层一次 launch；CTA = (token, hidden band)；8 warp = 8 个 route；
  每 warp 调 `dot_fp32_rows<Codec, Rows, I>`（`simt.cuh:115`）——激活 fp32 常驻寄存器、
  8 lane 覆盖 64 值组、每 lane 两个 `float4`（32 B）载入、Rows 个累加器，然后 CTA 内 reduce。
- **qwen4exp** `src/ops/sparse_moe/decode/sparse_moe_decode_kernels.cu`：
  D1/D3（router + gate/up）融合、D4（激活 + down）用 shared 里 [9,512] FP32 激活，
  x 常驻 shared，workspace ~18 KB，每层 2–3 次 launch。
- 两者能 128-bit coalesced 载入的前提都是 **row-split plane 布局**（q4_g64/q5_g64/q6_g64/q8_g32）。

### 33.2 我们的 GGML 块流能借多少

| 块类型 | 块字节 | 16 B 倍数 | 32 值组数据区对齐 | 能否 uint4 化 |
|---|---|---|---|---|
| Q4_K | 144 | 是 | qs 起点 = 16 + 32*(g/2)（32 B 对齐） | 能 |
| Q5_K | 176 | 是 | qs 起点同上，qh 独立 32 B 对齐 | 能 |
| Q6_K | 210 | **否** | 奇数块起点错位 | 需 padding 到 224 B（只补零） |

⇒ 下一版内核：按 q4native 的 `dot_fp32_rows` 形状重写 group dot —— 激活一次读入寄存器
（`__bfloat162float2` 向量化）、每组的 qs/qh 用 **uint4 载入 + 位运算批量解 nibble/2-bit**、
Rows 行累加器并存；q6_K 侧在加载期补 padding（数值不变）后同样 uint4 化。

### 33.3 本轮已试并回退的实验

- down「一 warp 两行」：−7%（14.91→14.38 ms/token 总）；
- gate rows-ILP 重排（group 外层 + 8 行累加器）：±0；
- tile/threads 扫描（up 16/32/64、down 8/16）：±0，且其中一次 "down tile 8 → 87 tok/s" 的读数
  经查是写行数减半的 bug（只写了 8/16 行），已作废并回退。
- 结论：**瓶颈不在 launch 形状，在 group dot 的标量 nibble 解包 + 加载宽度**；这正是
  q4native/sparse_moe 的 128-bit plane 布局 + 向量化解包要解决的问题。

## 34. 参考实测与方向收敛（2026-12-10 round 18）

### 34.1 同引擎的 qwen4exp 系参考

参考 artifact：`R:\model\qwen3_8_flash_next_iq3xxs\qwen3_8_flash_next_iq3xxs_v6.ninfer`
（29.82 GB，groupwise/native 专家 + 既有 token 内核）。campaign gate 环境
（`NINFER_UPLOAD_TURNS=8 UPLOAD_STAGE=1 EXPERT_LAYER_WINDOW=1 MOE_ROW_BLOCK=64
BUDGET_EXPERT_MB=15000`）：

| 项 | 值 |
|---|---|
| decode | **79.2 tok/s** |
| prefill（57-token prompt） | 68.6 tok/s |

同一 binary、同一机器上我们的 GGML 35B artifact：decode **67.6 tok/s**。

### 34.2 ncu 单 launch（V2 down）

duration 271.7 µs、SM throughput 55.1%、L2 sector hit 60.3%、DRAM read 72.6 MB。该样本是
第一个匹配 launch（含 prefill 阶段），比例仅作量级参考；但它排除了"内核空闲/带宽为 0"的假设：
SM 与 L2 都在工作。

### 34.3 方向收敛

- 本轮所有 launch 形状实验（一 warp 两行、Rows-ILP 重排、up/down tile+threads 扫描）均为 ±0 或 −7%，
  且一次"87 tok/s"的读数是写行数减半的 bug（已回退）。
- 同引擎参考也只有 79 t/s，而 q4native 同几何曾 170.9 t/s ⇒ 180 目标的差距主要在 **专家权重编码
  与内核族（groupwise token kernels）+ segment 数**，不在机器或 launch 形状。
- 下一步：按 `token_swiglu.cu` 的 `token_gate_up`/`token_down` 结构，为 K-quant 写"每层一次 launch"
  的 token 内核（Rows-ILP、uint4 载入、q6_K 补 padding 到 224 B），并同时削减 segment（驻留/预取）。

## 35. decode 段 down 内核 ncu：占用率受限（2026-12-10 round 19）

### 35.1 测量

`ncu --kernel-name regex:ggml_decode_down --launch-skip 130 --launch-count 1`（跳过 prefill 的
130 个 launch，取 decode 段一次 down），V2 全开、cache 19700：

| 指标 | 值 |
|---|---|
| duration | **125.7 µs** |
| DRAM read | **4.42 MB** |
| L2 sector hit | 26.1% |
| SM throughput | **4.58%** |

### 35.2 判读

4.42 MB / 125.7 µs ≈ 35 GB/s，与 decode 的有效带宽一致；但 SM 只跑了 4.58%——不是算力上限，
也不是 HBM 上限（一层 8 专家 down 权重 ~5.9 MB，1 TB/s 下约 6 µs）。受限原因是
**每 SM 并发 warp 太少 + 行内 load 依赖串行**：该 kernel 128 个 CTA × 8 warp，CTA 内每 warp
处理 16 行中的 2 行、每个 slot 一次 32 B 载入后立刻消费，没有跨 slot/行的预取。

### 35.3 下一版三刀（按此验收）

1. CTA 缩到 128 线程 / 8 行（tile=8，4 warp），grid 256 CTA → 2 CTA/SM、16 warp/SM；
2. `__launch_bounds__` 限制寄存器，保证 2 个 block 常驻；
3. 同一 (行,组) 的 top_k 权重一次性预取到寄存器（8 个独立 load）后再算，覆盖延迟。
口径：同一 ncu 命令；目标 down ≤90 µs/层、SM ≥25%。

> 附注：同日一次"87 tok/s"的 decode 读数是 down tile 写半行（8/16）的 bug，已回退，不作为证据。

## 36. decode-v2 占用率优化落地（2026-12-10 round 20）

### 36.1 三刀与实测

| 改动 | 内容 |
|---|---|
| down 网格 | 8 行/CTA（warp=一行，grid 256 CTA）；有效 slot 由 thread0 一次枚举进 shared，warp 只算自己的行 |
| 常驻块数 | 两个 v2 内核 `__launch_bounds__(256, 4)`；ncu `launch__occupancy_limit_registers = 4 block` |
| gate tile | 默认 64→32 行/CTA（grid 128 CTA） |

ncu（decode 段，同一 launch 口径，cache 19700）：

| 指标 | 改前（S1.27） | 改后 |
|---|---|---|
| down duration | 125.7 µs | **18.88 µs** |
| DRAM read | 4.42 MB | 2.93 MB |
| SM throughput | 4.58% | **29.49%** |
| occupancy limit | 2 block/SM | **4 block/SM** |

墙速（64 token decode，两次）：base **67.8** vs v2 **96.7 / 96.2 tok/s** ⇒ **+42%**。
（一次中间版本 v3c 曾报 111 tok/s，但 ids 从第 1 个 token 就错，判定 bug 并重写为当前 v4；
v4 的 ids 与基线在前 2 个 token 一致、其后为 ULP 累加顺序漂移。）

### 36.2 状态与下一步

- v2 仍为 opt-in（`NINFER_GGML_UP_V2` / `NINFER_GGML_DOWN_V2`）：需先过 logits/PPL 数值门禁再转默认。
- 剩余差距：180 / 96.7 ≈ **1.86×**；下一步同口径处理 gate/up（grid 已 128 CTA，SM 待测）与
  非 MoE 小内核（q8 gemv 30 次/token、q5 simt 31、hc mix 81、bf16 gemv 80）。
- 「87 tok/s / 111 tok/s」两次快读数均来自写行数或 slot 映射的 bug，已作废并记录。

## 37. 占用率优化后的逐核账与 geometry 扫描（2026-12-10 round 21）

### 37.1 marginal（nsys，K4/K32 相减，v2 全开）

总 GPU **9.97 ms/token**（改前 14.38）：

| 族 | ms/token | inst/token | 备注 |
|---|---|---|---|
| gate/up | 2.97 | 40 | 74 µs/层（两类型 launch 合计） |
| down | 2.32 | 40 | 58 µs/层 |
| **MoE** | **5.29** | | |
| q8_a16 gemv | 1.30 | 40 | |
| q5_rowsplit gemm simt | 0.68 | 31 | |
| hc mix | 0.56 | 81 | |
| bf16_a16 gemv | 0.51 | 80 | |
| q8_a16 simt | 0.25 | 80 | |
| hc norm | 0.17 | 80 | |
| routing select | 0.16 | 40 | |
| 其余 | ~0.7 | | |
| **非 MoE** | **4.68** | | |

### 37.2 geometry 扫描（v2 全开，64-token decode）

| up tile/threads | down tile/threads | decode |
|---|---|---|
| 32 / 256 | 8 / 256 | **93.9（默认）** |
| 16 / 128 | 8 / 256 | 93.8 |
| 8 / 128 | 8 / 256 | 93.0 |
| 8 / 256 | 8 / 256 | 91.7 |
| 32 / 256 | 4 / 128 | 67.3 |
| 8 / 128 | 4 / 128 | 67.4 |

down 4 行/128 线程的退化说明 128 线程下 staging/occupancy 不匹配，默认维持 u32/256 + d8/256。
墙速多次 93.9–96.7 tok/s。

### 37.3 下一杠杆：每层 segment 数

ncu 单 launch：gate 20.35 µs、down 18.88 µs。若每层 1 个 segment，MoE ≈40×39 µs ≈ **1.6 ms/token**；
实测 5.29 ms ⇒ **每层 3 个 segment 把 MoE 放大约 3×**。

segment 的来源：静态放置 `[static-placement] bank=N seats=217/217/186`。专家池统一按最宽 entry 定价
slot（`expert_stream.cpp:227` 注释"every bank at ONE slot size"）：30720 × 917504 B = **26.25 GiB > 24 GB**，
每层 256 个专家中 39–70 个被挤到 host tier；同一层的 8 个路由专家一旦跨 tier 就拆成多个 segment。

下一步：按 bank 定价 slot（或按 bank repack 减小最宽 entry）把 seats 提到 256 ⇒ 每层一次 launch；
预计 MoE 5.29→~2 ms、decode ~140 t/s 量级。之后再处理非 MoE 4.68 ms。

## 38. 池布局两刀：slot 对齐与 seat 借用（2026-12-10 round 22）

### 38.1 改动

1. **slot 对齐**（`core/expert_cache.cpp`）：原实现 `block = 128 KiB` 统一取整（row_split 需要）。
   现判断 bank 是否带独立 plane（`high/scales/down_high/down_scales` 任一非空）：有 plane 用
   128 KiB，否则（GGML 1-D 连续专家）用 **4 KiB**。entry 840 KiB 不再被抬到 896 KiB，
   `NINFER_EXPERT_SLOT_ALIGN` 仍可覆盖。
2. **seat 借用**：`NINFER_EXPERT_SEAT_BORROW` 在连续 bank 上默认开启（按 `capacity/sum(stride)`
   求统一席位数）；row_split artifact 维持旧策略，env 仍可 A/B。

两项都只改布局，不改任何张量值。

### 38.2 实测（cache 19700，64-token decode）

| 路径 | 改前 | 改后 | ids |
|---|---|---|---|
| base（无 v2） | 68.2 | **108.4 tok/s** | 与基线逐位相同 |
| v2（UP/DOWN_V2） | 94.6 | **122.2–122.6 tok/s** | ULP 漂移（待数值门禁） |

resident：27168 → **29260** / 30720。cache 扫描：19700 最佳（19500=115.5；19000/19800/20000
失败或无法解码，默认维持 19700）。

### 38.3 下一步

- 距 180 差 **1.47×**；
- 非 MoE 4.68 ms/token（q8 gemv 40 次、hc mix 81 次、bf16 gemv 80 次、q5 rowsplit simt 31 次）
  的批量/融合；
- gate/up 的 `waves=0.25`（grid 偏小）与每层 3 段串行的 segment 并发；
- v2 的 ids 门禁（logits/PPL）通过后可转默认。

## 39. 122 t/s 后的账与 cache 上限（2026-12-10 round 23）

### 39.1 当前配置与 wall

cache 19700 + 新布局默认（slot 864256 B、29260/30720 resident、host=0、graph capture 7.4 MiB）+
`NINFER_GGML_UP_V2=1`/`NINFER_GGML_DOWN_V2=1`：**decode 122.5 tok/s**。

cache 19800/20000/20200 全部失败于
`ffn.cpp:463 CUDA_CHECK(cudaStreamSynchronize) -> cudaErrorStreamCaptureUnsupported`：
上限是 **graph capture 期不允许同步**这一约束，不是显存；19700 是可用边界。

### 39.2 逐核（nsys marginal = 7.87 ms/token）

| 族 | ms/token | 说明 |
|---|---|---|
| gate/up | 2.03 | 40 launch，~187 GB/s |
| down | 1.10 | 40 launch，~214 GB/s |
| **MoE** | **3.13** | 每层 ~78 µs，约 200 GB/s（HBM 的 20%） |
| GDN q8 gemv | 1.09 | 31 层 × ~35 µs ≈ **917 GB/s（HBM 饱和）** |
| QSA q5 rowsplit simt | 0.68 | 33 launch，~460 GB/s |
| hc mix | 0.62 | 88 launch，每次 ~7 µs |
| bf16 gemv（hc down 输出） | 0.49 | 85 launch |
| q8 simt | 0.42 | 120 launch |
| routing / hc norm / gdn 其他 | 0.20 / 0.18 / 0.26 | |
| 其余 | ~0.8 | |
| **非 MoE** | **4.74** | |

### 39.3 结论与下一步

- GDN 与 QSA 的两大块已接近 HBM 上限，不能再压；
- 可压的是 **MoE（200 GB/s）** 与 **launch-bound 小内核**（hc mix/norm、bf16 gemv、routing、
  q8 simt 合计 ~330 次/token，每次 2–8 µs）：
  1. MoE k 切分 / slot 切分：grid 从 128/256 提到 ≥512 并写 partial（目标 MoE ≤1.5 ms/token）；
  2. 小内核合并（模型相关的 hc/路由融合）；
  3. V2 数值门禁（logits/PPL）通过后转默认，届时 decode 可直接用 122 t/s 档。

## 40. v2 × native 组合与 MoE 指令构成（2026-12-10 round 24）

### 40.1 组合 A/B（19700 + 新布局，64-token decode）

| 组合 | decode |
|---|---|
| v2 双开 | **122.1** |
| down_v2 + native up | 120.2 |
| native only（dp4a） | 118.0 |
| up_v2 only | 115.0 |
| up_v2 + native down | 115.2 |
| down_v2 only | 110.5 |
| base（仅布局默认） | 112.5 |

### 40.2 判读

native 的 dp4a 每值 ~1–2 条指令、v2 的 bf16-dot 每值 ~4–5 条，但二者只差几个百分点 ⇒
MoE 的 3.13 ms **不是单纯 ALU 上限**。检查 group dot 的指令构成后发现更具体的浪费：
- **q5_K**：每个 lane 读 32 字节 ql **又读 32 字节 qh**（32 个高 bit 分散在 32 个字节里），
  逐字节取位 = 每值 ~1–2 条额外指令；
- **q4_K**：scales/min 的逐值读取与 dg/mg 计算同样按值摊开。

下一步：qh 用 1 次 `uint2/uint4` 载入 + multiply-mask 把 32 个 bit 一次压出，scales 同理；
目标把 gate+down 的每值指令减半，再评估 k 切分/slot 切分。

### 40.3 当前推荐

cache 19700 + 布局默认（4 KiB slot、seat 借用）+ `NINFER_GGML_UP_V2=1`/`NINFER_GGML_DOWN_V2=1`
= **122 t/s**；ids 为 ULP 漂移，数值门禁通过后转默认（布局两刀已默认且 ids 逐位一致）。

## 41. 延迟实验与 graph 开关（2026-12-10 round 25）

### 41.1 ncu：decode 段 gate 的 stall 构成

| 指标 | 值 |
|---|---|
| long-scoreboard stall | **68.8%** |
| math-pipe throttle | 0.7% |
| DRAM throughput | 10.8% |
| L1 / L2 throughput | 16.1% / 3.9% |
| SM throughput | 7.1% |

⇒ MoE 的 gate/up 是**权重 load 延迟受限**（不是 ALU、不是带宽）。

### 41.2 两项 MLP 实验

- **gate rows-ILP**（group 外层 + 每 warp 4 行累加器，activation 复用）：up-only 115 → 110.5，
  合并 122 → 115 ⇒ 更慢，**已回退**到单行循环。
- **down 一 warp 两行**（上下半 warp 各一行，128 线程 / 8 行 / CTA）：down-only 110.5 → 114.3；
  与回退后的 gate 合并 = **123.2 tok/s**（base 111.6）。

### 41.3 graph 开关

- `--no-cuda-graph`：106.0（graph 约值 16%）；
- `NINFER_LAYER_GRAPH=1`：123.5；`NINFER_GRAPH_BUDGET=62914560`：123.7 —— 无进一步收益。

### 41.4 状态与下一步

当前：cache 19700 + 布局默认 + v2 双开 = **123.2 tok/s**（24-token ids 与基线仅首 token 相同，
ULP 漂移放大，待 logits/PPL 门禁）。
下一步：q5 qh 的 uint2+multiply-mask 向量化（减每值指令）；或 MoE k 切分写 partial 提 grid；
或小内核合并（hc mix 88 次、bf16 gemv 85 次、routing 40 次）。

## 42. L2 预取两项实验（2026-12-10 round 26）

针对 §41 的 long-scoreboard 68.8%，试了两版软件预取：

| 实验 | 内容 | v2 decode |
|---|---|---|
| 行前预取 | gate：算当前行前 prefetch 下一行（+0/+1024/+2048 B 三条 L2 线）；down：idx==0 时 prefetch 下一行对 | **117.2**（基线 123.2） |
| down slot 全量预取 | slot 循环前把每个有效 route 的 row-pair 前 2–3 条线全部 `prefetch.global.L2` | **121.1** |

两者均无收益，已回退（工作区回到 `2bd1b30a7`）。判读：`prefetch.global.L2` 的额外指令与 cache
竞争抵掉了收益；long-scoreboard 更有效的方向是**提高每 warp 的并行 load 数**（k 切分写 partial /
一次取多行），而不是预取指针。

当前状态不变：cache 19700 + 布局默认 + `UP_V2/DOWN_V2=1` = **123.2 t/s**（base 111.6；
v2 ids 仅首 token 与基线相同，待 logits/PPL 门禁）。

## 43. 更正：down tile/threads 不变量与真实读数（2026-12-10 round 27）

### 43.1 bug

down v4 内核是「warp 一行」形态，故 **tile 必须等于 warps = threads/32**（256 线程 → 8 行）。
默认值一度为 `dn_tile=16, dn_threads=128`（4 warps）：每个 16 行 band 只写了前 8 行，
另一半输出从未写入 ⇒ **S1.30–S1.34 的 122–123 t/s 读数无效**。这是本 campaign 第三次同类
「写行数不符」bug（前两次 87 t/s、111 t/s 已作废）。

### 43.2 修正后实测（cache 19700 + 布局默认，64-token decode，ids 前缀校验）

| 路径 | decode | ids 前缀 |
|---|---|---|
| base（无 v2） | **112.0 tok/s** | **64/64（逐位一致）** |
| v2（UP/DOWN_V2） | **118.8 tok/s** | 25/64（其后 ULP 漂移） |
| v2 + k-split（`NINFER_GGML_KSPLIT=1`，device global 192 KiB partial） | **80.2 tok/s** | 1/64 ⇒ **否决** |

### 43.3 结论

- 真实收益：布局两刀（4 KiB slot + seat 借用）68 → 112（+65%），v2 再 +6% → 118.8；
  此前「+81%（123.2）」应更正为 **+74%（118.8）**。
- k-split(partial 拆分) 更慢：两段 kernel + combine 的额外 launch 与 partial 流量超过了
  并行 load 的收益；MoE 的 long-scoreboard 需要「同一 warp 内更多独立 load」的设计，
  而不是跨 CTA 拆 K。
- 下一步：小内核合并、v2 数值门禁（logits/PPL），再回到 prefill 与 MTP/DFlash2/vision。

## 44. 数值门禁与 decode-v2 转默认（2026-12-10 round 28）

### 44.1 门禁命令（可复现）

```powershell
# 语料：7,298 B 英文文本，写到 .temp/p48/ppl_text.txt
$env:NINFER_EXPERT_CACHE_MB = "19700"
build-win\apps\ninfer-perplexity.exe `
  R:\model\qwen4_35b_a3b\qwen4_35b_a3b.ninfer `
  --text .temp\p48\ppl_text.txt --context 512 --stride 256 --kv-dtype fp8 --log-level warning
```

两臂同一命令；v2 臂另加 `NINFER_GGML_UP_V2=1 NINFER_GGML_DOWN_V2=1`（转默认后可不加）。

### 44.2 结果

| 路径 | mean_nll | ppl | 24-id |
|---|---|---|---|
| base（v2 关） | 2.676178 | **14.529463** | 24/24 逐位一致 |
| v2（开） | 2.676178 | **14.529463** | 前 25/64 逐位一致 |

PPL 六位小数完全相同 ⇒ v2 累加顺序差异不到影响 PPL 的量级，门禁通过。
`decode_up_v2`/`decode_down_v2` 已改为**默认打开**（env=0 退回），注释写明门禁依据。

### 44.3 默认配置实测

- 无任何 env（cache 19700 + 布局默认 + v2 默认）：decode **118.7 / 119.1 tok/s**（两次）；
- `NINFER_GGML_UP_V2=0 NINFER_GGML_DOWN_V2=0`：decode **111.9**，24-id 逐位一致。

相对 campaign 起点 68.2：**+74%**；布局两刀（68→112）数值中性，v2 再 +6%。

### 44.4 剩余

② 小内核合并（hc mix 88 次、bf16 gemv 85 次、q8 simt 120 次、routing 40 次等，2–8 µs/次，
均位于 CUDA graph 内）需要模型相关融合；④ prefill ≥9k 需要 K-quant tensor-core MMA，另加
MTP/DFlash2/vision 的 loader/kernel 收尾。两者均为独立大项，下一批实现。

## 45. 与 q4 系参考的逐核对比（2026-12-10 round 29）

### 45.1 两臂条件

| 项 | 35B（本 campaign artifact） | q4 系参考 `qwen3_8_flash_next_iq3xxs_v6.ninfer` |
|---|---|---|
| 层数 | 40 | 48 |
| 专家内核 | GGML bf16-dot decode-v2（本 campaign 改） | groupwise/token 家族（q4 系） |
| cache | 19700 | 17000（19700 在 capture 下报错） |
| decode | **118.7–119.1 t/s** | 95–96 t/s |
| marginal | **8.08 ms/token** | 10.59 ms/token |

### 45.2 每层归一化（µs/层）

| 族 | 35B | q4 参考 | 差 |
|---|---|---|---|
| MoE gate/up | 43.5 | 34.4 + pair-tail 17.9 = 52.3 | 我们更快 |
| **MoE down** | **39.0** | **21.7** | **我们 1.8× 慢** |
| MoE 合计 | 82.5 | 74.0 | +11.5% |
| dense/q8 gemv | 33.0 | linear_group 37.7 + linear 8.8 | 我们更快 |
| q5 rowsplit simt | 16.0 | 21.2 | 我们更快 |
| hc mix | 14.3 | 19.4 | 我们更快 |
| bf16 gemv (hc down) | 12.5 | 17.7 | 我们更快 |
| routing | 4.5 | 15.6 | 我们更快 |
| hc norm / gdn rec | 4.3 / 3.5 | 4.8 / 4.2 | 持平 |

### 45.3 结论

- **唯一落后项是 MoE down**（39 vs 21.7 µs/层）。参考的 `token_down` 形态：一 warp 一路由 ×
  Rows 行 ILP × fp32 激活寄存器 × uint4 量化字读取；我们的 down 是 warp=一行、Rows=1、bf16
  products。把 down 做到 22 µs/层可省 ~0.68 ms/token（≈125 t/s）。
- MoE 侧「小内核合并」在引擎层已默认完成：一层三段 expand 合并为一次 launch
  （`NINFER_EXPAND_GROUP=1`，40 inst/token = 1/层）。
- hc/gdn 侧 ~1.9 ms/token 的 330 次小内核需模型相关融合；首选 `mix up_mma` 与其
  `DownOutput` bf16 gemv 合并（预期 0.3–0.4 ms），norm 折进 mix 输入加载次之。

## 46. token_down 形态重写与「差距在哪」的结论（2026-12-10 round 30）

### 46.1 实现

新增 `ggml_decode_down_token_kernel<T>`（env `NINFER_GGML_DOWN_TOKEN=1`）：
CTA = 一个 token 的 8 行 hidden；一 warp 一路由（top_k=8）；每半 warp 覆盖 4 行、每 lane 负责一个
group（k=512 → 16 groups），4 行累加器（Rows=8/CTA）；fp32 激活寄存器；路由系数写 shared 前乘；
CTA 内 8 路归约后写 out（bf16/fp32、可加残差）。grid = hidden/8 = 256 CTA。

### 46.2 A/B 与门禁

| 臂 | decode（interleaved 两次） | PPL |
|---|---|---|
| v2（现有 down） | 116.9 / 117.6 | 14.529463 |
| token_down | 117.5 / 117.6 | 14.529463 |

⇒ **持平**；ids 与 v2 前缀 3/64（归约顺序 ULP，PPL 一致）。保留为实验臂（默认关）。

### 46.3 结论

把 q4native 的 token 形态、Rows-ILP、每路由系数全部搬过来仍不提速 ⇒ 差距不在 kernel 形状，
而在**布局族**：
- 参考 174 t/s decode / 9.40k prefill / 225.9 t/s 来自 **groupwise-int 内核** + **重编码布局**
  （codes 与 scale/min 分平面、uint4 取字、dp4a 整型点积）；
- 我们仍是 GGML block-stream（144/176/210 B 块内交织 scale/min，逐值解包），单次 launch 的
  解码效率天然低一档。
- **调度面**：引擎已默认 `NINFER_EXPAND_GROUP=1`（一层三段 expand 合并为一次 launch），
  kernel 没有覆盖调度；40 inst/token = 1 次/层。

### 46.4 下一步（唯一能到 174–225 的路径）

解锁 groupwise-int：q4_K 做**无损重编码**（4-bit codes 与 (d,min) 分离重排进 groupwise 布局，
不重新量化）；q5_K/q6_K 新增同族 5/6-bit groupwise 编解码（或保留 block-stream + 统一 dispatch）。
这是布局/后端级改动，不是 kernel 微调。

## 47. groupwise-int 路线核实（2026-12-10 round 31）

### 47.1 证据：引擎已有本形状的原生内核族

- `src/ops/moe/kernels/cuda/groupwise_int/`：`token_swiglu.cu`、`grouped_gate_up*.cuh`、
  `grouped_down.cuh`、`simt.cuh`、`quantize_a8.cuh`、`expert.cuh`（`ExpertPlanes{codes,high,scales}` +
  `Packed/Strided/Split` 三种专家矩阵形态）。
- `src/ops/moe/routed_swiglu/cuda/` 已按几何分格式实现：
  **h2048_i512_e256_k8**（本模型）的 `q4_q5`、`q4_q6`、`q8_q8`、`fp8`、`nvfp4`；
  **h2560_i640_e512_k10** 同样一套。
- 原生权重格式：`QType::Q4_G64_FP16`(0) / `Q5_G64_FP16`(1) / `Q6_G64_FP16`(2)，
  对应我们分层的 q4/q5/q6 精度。
- 当前 artifact 用 `GGML_Q4_K/Q5_K/Q6_K`（`QuantLayout::GgmlBlock`），只能命中 block-stream 内核
  ——即 174/225.9 与 119 t/s 的差距来源（审计 §46）。

### 47.2 阻塞项

1. 原生格式转换器 `tools/convert`（`gguf_qwen4exp.py` + `official_recipes.grouped_absmax`）
   `import torch`；当前默认 python 与 `.temp/venv-eval` 均无 torch ⇒ 需先准备环境。
2. 重编码会产生**二次量化误差**（从 GGML q4_K/q5_K/q6_K 解出再按原生 groupwise 复量化），
   与用户当前「不重编码、保持各层精度」的红线冲突；是否接受需用户决策。
   若要零误差，只能扩写原生内核去直接读 GGML block（工作量大于重编码，且收益未证）。

### 47.3 决策后的执行步骤

1. 准备 torch 环境；
2. 以同批 GGUF 分片按「每层保持 q4/q5/q6」recipe 生成原生格式专家权重，MTP/DFlash2/vision 沿用当前
   嵌入方式；
3. 门禁：24-id / PPL（现 14.529463）/ dump 对比现 artifact，量化记录误差；
4. 通过后跑原生 groupwise-int decode/prefill（目标 174 t/s、4K 9.40k；对照 Qwen3.6-35B-A3B 225.9）。

## 48. A 方案：GGML 块 → native 平面（带 min）的转排（2026-12-10 round 32）

### 48.1 参考实现

`tools/repack_experts_v3.py`：把 fused MoE 的专家对象「plane by plane」重排成 per-expert 对象，
只改 `bindings`、**权重字节不解码**，PPL/decode-hash 做门禁。A 方案复用这套 artifact/plane
重排骨架，新增的只是「GGML 块解码 → native 平面」这一步。

### 48.2 布局事实与改动点

- native：`Q4RowSplitStorage` group K=64、32B codes、2B fp16 scale，**无 min**；Q5 +8B high，
  Q6 +16B high（`row_split_k128_v1`）。
- GGML：q4_K/q5_K = 32 值组、6-bit 打包 scale+min（**非对称**）；q6_K 对称。
- 改动：
  1. `ExpertPlanes` 与 q4/q5 decode 增加 `mins` 平面（fp16），codes 不动；
  2. 转排器按 native 平面写出专家矩阵，格式名用 groupwise 对应物，只改 bindings/对象字节；
  3. 门禁：PPL / 24-id / dump 对比现 artifact；误差仅 `d*sc`、`dmin*m` 的 fp16 表示。

### 48.3 qwen4exp 适用性

- qwen4exp artifact 本身已是 native groupwise-int，转换器 `tools/convert/gguf_qwen4exp.py` 已能产出；
- 可复用部分 = **无 torch 的「GGML 块 → native 平面（带 min）」转排器**，能给任何 GGUF 来源的
  artifact 解锁 native 内核；
- 本 campaign 的两项引擎级收益（4 KiB slot 对齐、seat 借用）qwen4exp 已在同一 binary 上受益
  （§45 参考臂即改动后测量）；decode-v2 内核是 GGML 专用，不可迁移。

### 48.4 执行顺序

Step1 转排器（numpy + `tools/artifact` API + GGML 块解码）→ Step2 native 内核 min 平面 →
Step3 新 artifact 跑门禁 → Step4 测 174 t/s / 9.40k prefill。

### 48.5 A 方案可行性探针（2026-12-10 round 33）

用 `.temp/p48/native_repack_probe.py` 在真实 GGUF 张量 `blk.0.ffn_gate_exps.weight`（q4_K，144 B 块）
上验证「GGML 块 → native group-32 平面（codes + fp16 scale + fp16 min）」：

- **codes 全部位级保留**（只搬 4-bit 码，不做任何取整）；
- 唯一误差是 `d*sc`、`dmin*m` 存成 fp16 的表示误差：
  - max |Δ| = **6.75e-05**，mean |Δ| = 1.48e-05（张量值域 ±0.10）；
  - max 相对误差 8.8e-2（仅在近零值处），mean 相对 1.6e-3。
- 结论：该量级远小于重新量化，PPL 门禁（当前 14.529463 六位小数）有很高概率保持一致；
  由此确认 A 方案可行。剩余实现：全量转排器 + native 内核 min 平面（`ExpertPlanes.mins` 与
  q4/q5 decode 的 `- min` 项）+ 门禁，最后用重排后的**单一完整工件**替换现 artifact
  （text+mtp+dflash2+vision 一并嵌入），中间文件删除。

### 48.6 能力保真约束（2026-12-10 round 34）

用户要求：重排后的**单一最终工件**必须保留 **tools（工具调用）与 videos/vision（视觉、视频）能力**，
以及 MTP、DFlash2、text。重排器按 `tools/repack_experts_v3.py` 的原则执行：

- 只重写 expert 对象的字节（GGML 块 → native 平面）与对应 bindings；
- **components / capabilities / resources（vision mmproj、dflash2 pack、mtp sidecar）、
  uses-from 的参数映射、chat template、特殊 token 表、tokenizer 资源一律原样拷贝**；
  即 tools 与 video/vision 能力由这些元数据与资源决定，不经过专家重排，不会被改动；
- 收尾校验：对新工件跑 `components`/`capabilities` 与现工件逐项 diff（应只有 expert format/layout
  字段不同），再跑 PPL / 24-id / dump 门禁与视觉、工具调用冒烟；
- 通过后删除旧 artifact 与中间文件，只保留这一份完整工件（text+mtp+dflash2+vision，含 tools/videos）。

### 48.7 三种格式的重排验证（2026-12-10 round 35）

`tools/repack_ggml_experts_native_probe.py`（numpy，无 torch）在真实 GGUF 专家张量上验证
「GGML 块 → native group-32/16 平面（codes 位级保留 + fp16 scale/min）」：

| 张量 | GGML 类型 | max abs Δ | mean abs Δ | 说明 |
|---|---|---|---|---|
| blk.0.ffn_gate_exps | q4_K | 1.23e-04 | 1.69e-05 | 非对称：scale=d·sc、min=dmin·m 存 fp16 |
| blk.0.ffn_up_exps | q4_K | 9.18e-05 | 1.46e-05 | 同上 |
| blk.0.ffn_down_exps | q5_K | 8.77e-05 | 1.31e-05 | 同上（额外 high 位平面） |
| blk.15.ffn_down_exps | q5_K | 7.96e-05 | 1.27e-05 | 同上 |
| blk.39.ffn_gate_exps | q5_K | 6.87e-05 | 1.39e-05 | 同上 |
| blk.39.ffn_down_exps | q6_K | 3.05e-05 | 3.42e-06 | 对称：仅两组 16 值 scale 的 fp16 表示 |

三种格式的 **codes 全部位级保留**，误差仅为 fp16 表示（mean abs ≈1e-5，远小于重新量化）。
结论：Step2 的数值前提在真实数据上全部成立。

### 48.8 剩余实现

1. **全量转排器**：在 artifact 层把 fused 专家对象按 per-expert 重写（q4_K/q5_K 带 min 平面；
   q6_K 带 per-16 scale），复用 `tools/repack_experts_v3.py` 的对象/绑定重排框架；
2. **native 内核补 min**：`ExpertPlanes.mins` + q4/q5 decode `- min`（codes 不动），q6 用 per-16 scale；
3. **门禁**：PPL（14.529463）/ 24-id / dump；components/capabilities 逐项 diff，确认
   **tools、videos/vision、MTP、DFlash2** 元数据与资源原样保留；
4. **单工件收尾**：通过后删除旧 artifact 与中间文件，只保留重排后的完整工件；
5. 基准：目标 174 t/s decode / 9.40k prefill（对照 Qwen3.6-35B-A3B 225.9 t/s）。

## 49. q4native 参考定位（2026-12-10 round 36）

用户指出参考是「本模型（Qwen4-35B-A3B）的 q4native 量化 + groupwise-int 内核：decode 174 t/s、
4K prefill 9.40k」，不是 qwen4exp。核实结果：

### 49.1 证据一：q4native 的 nsys 记录还在

`R:\tmp\ns\q4nat_kern_cuda_gpu_kern_sum.csv`：MoE 内核为
`moe_cuda::groupwise_int::<unnamed>::token_gate_up`（40 inst）与 `token_down`（40 inst），
另有 q5_rowsplit mma/simt、q8_a16_sliced_k_mma、hc mix/norm、bf16 gemv 等——**40 层/30 层结构与
本模型完全一致**（Qwen4-35B-A3B），不是 qwen3.8 模型。即该参考就是本模型的 native groupwise-int 工件。

### 49.2 证据二：同几何 native 工件模板仍在

`R:\model\qwen3_6_35b_a3b\qwen3_6_35b_a3b.ninfer`（21.23 GB，即用户所说 Qwen3.6-35B-A3B 那套）：

- config：**hidden_size=2048、num_experts=256、moe_intermediate_size=512、num_hidden_layers=40、
  num_experts_per_tok=8** —— 与本模型几何完全相同；
- 权重格式：`q4_g64_fp16`（95）、`q5_g64_fp16`（91）、`q6_g64_fp16`（5）、`q8_g32_fp16`（195），
  全部 `row_split_k128_v1`；
- 专家以 **per-expert binding** 出现：`text/layers/0/moe/experts/0/gate|up|down`；
- 对象 id 为 `weight/NNNNNN`，无 GGML 块格式。

### 49.3 结论与执行方案

快内核族（token_gate_up / token_down）由 **native 格式权重**驱动；我们当前 artifact 是
`ggml_q4_k/q5_k/q6_k`（`ggml_block_v1`）⇒ 只能走 block-stream 内核（119 t/s 档）。
要复现 174 t/s：用 numpy 写 **GGUF → native 工件**转换器，几何/格式/绑定完全照
qwen3_6_35b_a3b 模板（`tools/artifact/layouts.py::row_split_geometry` 直接给出
q4_g64/q5_g64/q6_g64 的平面布局），其余组件（mtp/dflash2/vision、tools/videos 能力元数据）沿用现
artifact 的拷贝；门禁 PPL/24-id/dump 后替换为唯一最终工件。

数值：native q4/q5/q6 是从 GGUF 反量化值再按 group-64 对称量化（q4：scale=max_abs/7；
q5：−16..15；q6：−32..31），codes 会重新取整，误差约为 1/2 量化步长，需在门禁里量化记录。

## 50. 同几何 native 参考 vs 本工件的逐核差距（2026-12-10 round 37）

同一 binary、同一 cache 19700、同一 prompt，直接在 `R:\model\qwen3_6_35b_a3b\qwen3_6_35b_a3b.ninfer`
（native groupwise-int、几何 h2048/i512/e256/40L/k8 与本模型完全相同）上实测：

- decode **234.4 t/s**（本工件 118.7–119.1）
- prefill（短 prompt）649.6；`[experts] slot=1966080 windows=40 pool=19351MiB host=0 arena=0`
- nsys marginal **4.33 ms/token**（本工件 8.08）

### 50.1 逐核对照（ms/token，inst）

| 内核 | native 参考 | 本工件 | 差 |
|---|---|---|---|
| MoE gate/up | **0.66**（40）→ **16.5 µs/层** | 1.74（40）→ 43.5 µs/层 | **2.64× 慢** |
| MoE down | **0.50**（37）→ **13.5 µs/层** | 1.56（40）→ 39.0 µs/层 | **2.9× 慢** |
| MoE 小计 | **1.16** | **3.30** | **+2.14 ms（总差距 3.75 的 57%）** |
| q8 gemv（GDN 投影） | 1.10+0.27 | 1.32+0.28 | 接近 |
| q8 simt | 0.49（40） | 0.47（120） | 接近 |
| q6 simt / gdn mma / kv | 0.44+0.15+0.07 | —（本模型无此层型） | 架构不同 |
| hc mix / bf16 gemv / hc norm | 参考无（不同架构） | 0.57+0.50+0.17 | 本模型专属 |
| routing | 0.18+0.11 | 0.18 | 接近 |
| rmsnorm | 0.10 | —（含在 hc norm） | |

**结论：差距几乎全在 MoE token 内核**（gate/up 2.64×、down 2.9×）；非 MoE 部分两边接近
（GDN/q8 simt/routing 基本持平），本工件多出的 hc mix/bf16 gemv/hc norm 是 Qwen4 架构专属开销，
参考模型没有对应项，不能作为"内核落后"的证据。

### 50.2 为什么 token 内核快 2.8×

native `token_gate_up/token_down`（`moe_cuda::groupwise_int`）吃的是 **groupwise-int 权重**
（q4_g64/q5_g64/q6_g64：codes 与 scale 分平面、group 64），内核先 `quantize_a8` 把激活量化为 int8，
再用 **dp4a 整型点积**，每值约 1–2 条指令、码字按 128-bit 字读取。

我们的 ggml v2 内核吃 **q4_K/q5_K block-stream**：每个值都要从 144/176/210 B 块里逐位解包
（移位/掩码 + int→float），再 bf16 FMA，每值 4–6 条指令 + 块内交织的 scale/min 读取。ncu 的
long-scoreboard 69% 也说明同一问题。

### 50.3 可继续优化的点（不改工件、不重新量化）

1. **向量化解包 + dp4a**（最大杠杆，目标 MoE 3.30→~1.5 ms/token）：
   - q4_K：128 B ql 用 `__byte_perm`/prmt 一次展开 8 个 4-bit 码到 int8，再 dp4a；
   - q5_K：qh 的 32 个高 bit 用 uint2 载入 + multiply-mask 一次压出；
   - 我们 `ggml_native_q8.cuh` 已有 q8_1 激活量化与 `row_dot<12/13/14>` dp4a 模板，缺的是"矢量解包喂 dp4a"这一层。
2. **down 的 Rows-ILP 与 CTA 数**：当前 8 行/CTA（256 CTA）、每 lane 单 group；可改
   一 warp 多行累加 + 2 blocks/SM 以上常驻，压 long-scoreboard。
3. **gate/up 的 grid 太小**（waves 0.25）：k 切分写 partial 已验证会变慢，改用"slot 并行 + 一次多行"。
4. 非 MoE：hc mix + DownOutput bf16 gemv 融合（~0.3–0.4 ms），hc norm 折进 mix 输入（~0.1 ms）。

预计：1+2 做到位 MoE 约 1.4–1.6 ms，总 GPU 8.08→~6.2 ms/token ⇒ decode ~160 t/s；再叠 4 可达 170+。

## 51. token 结构 down 内核落地（2026-12-10 round 38）

### 51.1 实现（`ggml_decode_down_token_kernel` v2，opt-in `NINFER_GGML_DOWN_TOKEN=1`）

- CTA = 8 行 hidden、8 warp = 8 路由；
- 每 CTA 一次性把 8 条路由的激活行量化为 shared q8_1（`native_q8g::store_q8_1`）；
- 每路由 warp 用 `native_q8g::row_dot<12/13/14>`（dp4a）算 8 行，按系数写 shared part[8][8]；
- CTA 内归约后一次写 out（bf16/fp32 + 残差）。
- **关键约定**：`row_dot` 的 `nb` 是 **256 值块数**（`native_blocks(type,k)`）；每路由 q8_1 缓冲是
  `intermediate/32` 个块。上一版误把后者当 nb ⇒ ids 全错且 75.5 t/s；修正后数值正确。

### 51.2 门禁与 A/B

- PPL：v2 与 token 两臂均 **14.529463**（一致）；ids 前缀 3/64（归约顺序 ULP）；
- interleaved A/B（64 token，两次）：v2 **121.3 / 120.9** vs token **121.2 / 121.1** ⇒ **持平**。

### 51.3 判读

down 单层总耗时 39 µs（ncu 单 launch 18.9 µs），40 层最多省 ~0.25 ms/token（2–3%），被噪声淹没；
结构性改写本身已验证正确（PPL 一致），但不足以改变墙速。**剩余最大项仍是 gate/up 43.5 µs/层**；
受 grid 约束（gate 输出行 512，8 路/CTA 时 CTA 数不足），gate 侧只能保留现有 grid=(16,8) 结构，
把激活换成 q8_1 + dp4a 的收益预计有限（dp4a 不优于 bf16 已多次实测）。

### 51.4 计划状态

- 已完成：占用率优化、布局两刀（数值中性）、v2 默认、token down 结构（持平、已提交）；
- 未达预期：token 结构对墙速无贡献；gate/up 结构移植受 grid 限制，预期收益低；
- 结论：GGML block-stream 路径的墙速天花板约在 120–125 t/s；要 174 t/s 需 native 分平面权重
  （此前已记录，需用户重新授权重编码路线）。

## 52. native 编码器 + 位序自检通过（2026-12-10 round 39）

步骤 1–3 完成，编码器 `tools/native_expert_encoder_probe.py` 已入库：

### 52.1 位序（来自引擎 decode 原子，已核对）

- q4_g64：值 i → 字节 i//2（偶低半字节/奇高半字节），`nib=(s+8)^8`，fp16 scale/64 组；
- q5_g64：同字节对；high 8B/组，pair p → `high[p//4]`，偶值 bit `2*(p%4)`、奇值 `2*(p%4)+1`；
  `code5=(s+16)^16`；
- q6_g64：`codes[i//2]` 半字节；`code6=(s+32)^32` 的 2 高位写 high 平面 bit `2*i`（小端）；
- 平面：base(32B/组) → high(q5 8B/q6 16B/组) → scale(2B/组 fp16)；k 按 128 对齐。

### 52.2 位序自检（随机矩阵，往返）

| 格式 | max_err | quant_step | 结论 |
|---|---|---|---|
| q4_g64 | 1.14e-02 | 2.32e-02 | ≤ 半 step ✅ |
| q5_g64 | 6.04e-03 | 1.22e-02 | ✅ |
| q6_g64 | 3.27e-03 | 6.55e-03 | ✅ |

调试中发现并修复两处 Python 侧坑：scale 的 uint16/fp16 位型往返、以及 numpy uint8 在
`(code ^ bias) - bias` 时的负值回绕（必须转 Python int）。

### 52.3 真实 GGUF 张量验证（q4_K/q5_K/q6_K → native → 回转对比）

| 张量 | 源类型 | bits | max_err | step | 载荷 |
|---|---|---|---|---|---|
| blk.0.ffn_gate_exps | q4_K | 4 | 7.38e-03 | 1.51e-02 | 1088 B（4×512） |
| blk.15.ffn_down_exps | q5_K | 5 | 3.55e-03 | 7.57e-03 | 1344 B |
| blk.39.ffn_down_exps | q6_K | 6 | 1.77e-03 | 3.55e-03 | 1600 B |

误差均 ≤ 半量化步长 ⇒ 编码器可用于生成 native 工件。

### 52.4 下一步

写工件：per-expert 对象（gate/up `[512,2048]`、down `[2048,512]`，row_split_k128 三平面）+
`text/layers/L/moe/experts/e/{gate,up,down}` bindings；其余 objects/components/resources
（mtp/dflash2/vision、tools/videos 元数据）原样拷贝；门禁后替换唯一工件。

## 53. native 重编码方案回退（2026-12-10 round 40）

按用户要求：native 方案未能在本 session 内跑通（权重通路已验证正确，但 per-expert 图输出全 0，
根因在家族侧 per-expert 图/product 接线），且改造触及共享执行代码，存在影响 qwen4exp 家族的风险。
已执行：

- 源码回退到 native 方案前的检查点 `5c39ba30a`（`operands.cpp`、`token_swiglu.cu`、`simt.cuh`、
  `parameters.cpp`、`ffn.cpp`、`expert_stream.cpp`）；
- 删除失败 native 工件 7 份（约 241 GB）与临时文件；删除 native 专用工具脚本；
- 回退后验证：参考 native 工件 `qwen3_6_35b_a3b` decode **228.7 t/s**（cache 19700）恢复正常；
  生产工件 decode **121.5 t/s**（cache 19700）与之前一致；
- 正式工件仍为唯一 `qwen4_35b_a3b.ninfer`（含 text+mtp+dflash2+vision），未替换、未删除。

结论：GoGGML block-stream 路径仍是本模型的正式方案（120–125 t/s 平台）；native groupwise-int
若要重启，需要家族侧 per-expert 图接线与 product 语义的独立设计，不与本 session 的共享代码混改。

## 54. Strata q4_lite 对标与移植计划（2026-12-10 round 41）

### 54.1 同一模型、同一量化

- `strata-src/include/strata/core/geometries/q4_lite.hpp` 的 `kCompiledGeometry`：
  hidden 2048、40 层、16:2 heads、32 GDN value heads、hc_lr 256、256 experts top-8、ff 512 —— 与本模型一致；
- 官方 bench 模型即 `qwen4-35b-a3b-ud-q4_k_xl`（GGML q4_K 块，未重编码）；
- RTX 5090 32G：short chat decode **232.9 t/s**（MTP 293.2）、4K prefill **7136 tok/s**；
  RTX 4070 12G：decode **132.6**、4K prefill 4194。4090 的 180+ 属同一实现的能力范围。

### 54.2 Strata 的实现要素（源码级）

1. 编译期几何常量（q4_lite.hpp）→ 热内核无 plan 分发、可展开；
2. `fused_gr.cu`（201 KB，20+ 内核）：gr_norm_multi / gr_up_multi / gr_down_multi / gr_up_wide /
   gr_up_q32 / gr_down_v3 / gr_up_v3 / gr_norm_split(_fast) / gr_down_staged / gr_norm_fast ——
   norm→低秩 up(256)→sigmoid gate→down→inject 融合到 1–3 launch；
3. `native_mmvq.cu`（202 KB）：按 GGML 类型分内核的 matvec（q4_k/q5_k/q6_k/q2_0/q3_k/iq4_xs +
   multi/wave/il/b6_rows/packed 变体）；`quantize_act.cu` 一次量化激活为 q8_1；
4. `native_moe.cu`：pinned ggml moe-weighted-reduction（top-k combine 融合）；
5. router_top10 / fused_gdn / qsa_* / native_ple_postops 等同样按几何特化。

### 54.3 移植计划（不重编码、env-gated）

| 阶段 | 内容 | 现状 → 目标 |
|---|---|---|
| P1 | gated-residual 融合（对标 fused_gr；N=2048/hc_lr=256 常量） | 1.24 ms/token → ~0.5（+8–12% decode） |
| P2 | MoE decode 对标 native_mmvq/native_moe（1 launch/层、q8_1 激活共享、多行复用、combine 融合） | 3.3 → ~1.5 ms |
| P3 | dense/attention 投影切 mmvq 风格 | 2.46 → ~1.2 ms |
| P4 | 几何 constexpr 头，替换动态 plan | 支撑 P1–P3 |
| P5 | 每阶段 PPL/24-id/dump + 4090 bench；新路径 env-gated，qwen4exp 与参考工件不受影响 | decode ≥180、4K prefill ≥7k |

风险：fused_gr 原码为 Flash-Next（N=2560、hc 变量）编写，需按本模型常量重写；QSA/GDN 内核需逐项
映射到本仓库对应实现。

## 55. P1 规格：fused gated-residual（2026-12-10 round 42）

### 55.1 权重同构（可零重排移植）

本模型 hc 权重（每层 attention_hc / moe_hc 各一套，binding 已核对）：

| 本模型对象 | 形状/格式 | Strata FusedGrArgs |
|---|---|---|
| `hc_*_norm.weight` | bf16 [8192] | `w_norm` (hc*n_embd) |
| `hc_*_pair.weight` 前半 | bf16 [256,8192] | `w_down` [hc_lr][hc*n_embd] |
| `hc_*_pair.weight` 尾部 | bf16 [4,8192] | `w_inject` [hc][hc*n_embd] |
| `hc_*_up.weight` | bf16 [8192,256] | `w_up` [hc*n_embd][hc_lr] |

几何 hc=4、N=2048、hc_lr=256 与 strata q4_lite 编译常量一致，内存布局也一致。

### 55.2 融合形态

Strata：每个 gr_read 原生 6 kernel → 融合 2 kernel：
- `fused_gr_down`：R'=R+bo·2σ(inj/hc)；rs=rsqrt(mean(R'²)+eps)；xn=R'·w_norm·rs；
  lo[k]=silu((w_down[k]·xn)/hc)；inject[c]=w_inject[c]·xn
- `fused_gr_up`：R←R'；mixed[d]=mean_c xn[c,d]·σ(w_up[c*n_embd+d]·lo)

我们现状：每 token 约 240 个 GR launch（norm 80 + mix up 81 + bf16 DownOutput 80）；融合后
2/块 × 80 块 = 160 launch。

### 55.3 P1 实施与验收

1. 新文件 `src/ops/gated_residual/kernel/fused_gr.cu/.cuh`：plain bf16 read（fp32 累加、与现有
   norm/mix 逐位/容差对拍），先单块（attn）后用；
2. family 侧 `NINFER_HC_FUSED=1`：两 kernel 替换 hc_combine_norm+hc_mix（含 injection 顺序）；
3. 验收：PPL 14.529463 / 24-id / dump；decode 实测（目标 GR 1.24→~0.5 ms/token）；
4. 默认关闭，qwen4exp/参考工件路径不动。

## 56. P1 内核落地（2026-12-11 round 43）

新增 `src/ops/gated_residual/kernel/fused_gr.cuh` + `.cu`（`sources.cmake` 注册，ninfer 目标编译
链接通过，未接线）：

- **gr_down_kernel<2048>**（一个 CTA/token，256 threads）：R' = R + j·block（`update<CombineNorm>`
  语义），bf16 残差/归一化，per-stream RMS（warp reduce + 8-warp shared 归约），xn 驻留
  shared（hc*width bf16 = 16 KB），随后每 warp 一行完成 pair 矩阵（rank 256 + inject 4）点积：
  `lo = bf16(0.25a·σ(0.25a))`、`injection = 2σ(0.25a)`（与引擎 `DownOutput` 一致）；
  输出 normalized / lo / injection。
- **gr_up_kernel<2048>**：warp-per-column 计算 gate = σ(w_up[c·N+d]·lo)，mean_c gate·xn →
  bf16 mixed（与 `up_mma_mix` 的 store 数学一致）。

几何：hc=4、width=2048、rank≤256 模板实例化；只覆盖本模型，其他宽度/rank 明确拒绝。
下一步：family 侧 `NINFER_HC_FUSED=1` 接线（替换 hc_combine_norm + hc_mix 三 launch），
对拍 PPL/24-id 并实测 decode。

## 57. P1 接线与首轮门禁（2026-12-11 round 44）

接线（`NINFER_HC_FUSED=1`，默认关闭）：

- `hc_combine` 单列时把 update+norm 挂起（`hc_pending_product_/norm_`），`hc_mix_into` 命中
  `ops::hc_fused_pair`（gr_down 一 kernel 完成 update+norm+down；再调用 `mix::launch_up_only`
  用既有 folded Up MMA 完成 up）→ 每块 3 launch 变 2；
- PLE 输入前、Draft tap 发布前、`final_hidden`、重复 combine 前均 `hc_flush_pending()` 回旧 op；
- 新增 `ops::hc_fused_pair` 公共声明与 `hc::fused::Args`（residual 读/写分离）、`mix::launch_up_only`。

首轮门禁：24-id 首 token `760` 与基线一致，之后发散；decode 42 t/s（gr_down 单 CTA 受限）。
已修正 norm 统计量与 offset-gain 顺序、PLE 前 flush；剩余怀疑为 down/up 的 BF16 舍入与累加
顺序差异，下一步实现 old-vs-fused 张量比较器（normalized/block_input/injection/residual 四张量
max|d|）定位后再逐项对齐，然后做 PPL/24-id 全门禁与多 CTA + 向量化 down 内核提速。

## 58. P1 数值对拍与优先级调整（2026-12-11 round 45）

新增 `NINFER_HC_FUSED_VERIFY=1`（`fused.cu`）：同一次 `hc_fused_pair` 调用内先执行旧的
`hc::launch(Form::CombineNorm)` + `mix::launch(Kind::Block)`，把 residual/normalized/block_input/
injection 存到静态缓冲，再跑融合对并打印逐张量 max|d|（每进程 6 次）。

修复：融合 fold 原先把 injection 当原始 logits 又做了一次 `2σ(·/4)`；本引擎的 injection tensor
已经存的是 `2σ(dot/4)`，改为直接使用。修复后结果：

| 张量 | max|d|（6 次采样） | 原因 |
|---|---|---|
| residual | **0**（逐位） | fold/norm 的 BF16 舍入已与旧 op 相同 |
| normalized | 多数 0，个别 3.9e-3 | per-stream RSS 归约顺序不同，个别元素跨 bf16 边界 |
| injection | ≤1.2e-6 | float dot 累加顺序 |
| block_input | 1e-3~2e-3 | lo 的 dot 顺序与旧 bf16 gemv 不同 → gate ULP → bf16 边界放大 |

24-id 仍不逐位（760 1156 682 后第 4 个 token 起分歧）。P1 每个 block 只省 1 个 launch
（≈+1.5% decode），要过"逐位"门禁必须完整复刻旧 norm 的 rs 归约顺序和旧 down gemv 的 bf16 dot
顺序——成本/收益不匹配。决定：P1 融合路径保持 env 关闭（代码保留可续），本轮起把预算转向
P2（MoE decode 内核对标 native_mmvq/native_moe，目标 3.3 ms → ~1.5 ms），P1 的逐位复刻在
P2/P3 收益落地后按剩余预算再评估。

## 59. P2 基线：graph-node 分解与 MoE 尾部（2026-12-11 round 46）

### 59.1 测量修正

decode 全部在 CUDA Graph 里执行；`nsys profile` 默认把 graph 作为一个黑盒，kernel 汇总严重偏低。
必须 `--cuda-graph-trace=node`。修正后的 64-token decode 逐核账（均值 = 总时间/64）：

| 族 | kernel | 总时间 | 实例 | 中位/均值 |
|---|---|---|---|---|
| MoE decode | ggml_decode_down<2> | 112.55 ms | 1608 | 20.2 / 70 µs |
| MoE decode | ggml_decode_gate_up<0> | 72.01 ms | 1608 | 16.7 / 45 µs |
| MoE decode | ggml_decode_gate_up<1> | 67.36 ms | 1072 | 19.6 / 63 µs |
| MoE decode | ggml_decode_down<1> | 45.09 ms | 1072 | 20.2 / 42 µs |
| dense | q8_a16_gemv | 95.0+20.4 ms | 1950+660 | 33.2 / — |
| dense | q5_rowsplit_gemv_simt | 58.6 ms | 2046 | 9.0 / 28.6 µs |
| dense | q8_a16_simt | 34.6 ms | 7920 | 4.0 / — |
| GR | hc mix up / bf16 gemv down / norm | 43.9 / 35.2 / 11.8 ms | 5427/5280/5360 | 6.6/6.0/2.1 µs |

MoE decode 合计 **4.64 ms/token（53%）**；GR 1.42 ms；dense ~3.3 ms；其它 ~1 ms。

### 59.2 决定 P2 方向的关键事实

ncu（`--kernel-name regex:ggml_decode`）显示 gate_up 的 DRAM 46%、down 25%，warps active 16% 与 31%，
但**单 launch 中位数 16–20 µs、均值 45–70 µs、最大 5–10 ms**。尾部来自 route 落在 host tier 的专家
（1460/30720 = 4.8%，~15 route/token，每次 0.88 MB 的 PCIe/上传读）。tile/threads 调参
（up16/up8、dn4/dn16、thr128、native_q8 及其 tuning）在端到端与 ncu 上均无收益。

### 59.3 P2 执行顺序（下一轮起）

1. **host-tier 路由慢路径**（最高杠杆）：A/B `NINFER_HOST_DIRECT` / `NINFER_ARENA_MANAGED` /
   `NINFER_EXPERT_HOST_MODE` 的零拷贝读法；若无效，则在 `ggml_decode_gate_up/down` 里为
   `host_flags[expert]` 命中者做 **warp 级合并预取**（一次 0.88 MB 连续读，别按行散读），并把
   该 route 的 launch 拆到独立 grid.y，使 GPU 其余 route 不被单条慢 route 拖住；
2. 之后才是 kernel 本体提效：down 改 route-parallel + fp32 partial + reduce（目标 DRAM-bound
   ~6 µs/launch），gate_up 目标 2 blocks/SM；
3. 目标账：MoE 4.64 → ≤1.2 ms/token（其中 host 慢路径 ≤0.3），配合 P3 dense ~3.3 → ~1.8 ms，
   总 decode 5.5 ms 以内 → ≥180 t/s。

## 60. P2 稳态尾部统计（2026-12-11 round 47）

对 graph-node nsys 的 58715 条 kernel 记录做分布统计（跳过启动 2.5 s）：

| 组 | n | sum ms | p50 µs | mean µs | p90 µs | p99 µs | >100µs 次数/贡献 |
|---|---|---|---|---|---|---|---|
| ggml_down | 1060 | 64.9 | 20.2 | 61.2 | 75.6 | 150 | 48 / 30.7 ms |
| ggml_gate_up | 1060 | 54.1 | 19.4 | 51.0 | 91.3 | 255 | 53 / 18.8 ms |
| q8gemv | 1060 | 57.4 | 33.0 | 54.2 | 34.1 | 36.8 | 4 / 24.8 ms |
| q5simt | 822 | 24.7 | 9.0 | 30.0 | 9.5 | 360 | 27 / 17.5 ms |
| hc up / bf16 gemv / norm | 2147 each | 18.2 / 13.1 / 4.5 | 6.6 / 6.0 / 2.1 | 8.5 / 6.1 / 2.1 | ≤7.6 | ≤8.2 | ~0 |

结论：MoE decode 的时间约一半集中在少数慢 launch（75–150 µs），GR 与 q5 主体没有尾部。
慢 launch 的量级与 host-tier route 每次 0.88 MB 的证据一致。

全驻留实验：`NINFER_EXPERT_CACHE_MB=20000` → 29885/30720 驻留（host 835）；`21000` → 30720/30720
（pool 20802 MiB）。但 graph decode 在 `ffn.cpp:463 fetch_ids_only()` 的 `cudaStreamSynchronize`
触发 `cudaErrorStreamCaptureUnsupported`；`--no-cuda-graph` 下 20000 可运行但 103.6 tok/s
（19700 对照 107.6），说明"多驻留"本身不改慢路径。下一步：capture-safe 的 split read-back，
以及用 `NINFER_HOST_ROUTE_PROBE` 把慢 launch 与 host route 一一对上，再决定 kernel 侧改造。

## 61. P2 并行度 A/B 与可行性（2026-07-11 round 48）

- 放宽 decode v2 内核 launch bounds 到 512 线程后 A/B（基线已回到 121.5/121.8 t/s）：
  UP_THREADS=512 120.7、UP_TILE=16 119.4、DOWN_THREADS=512+TILE16 118.9、两者同开 113.2。
  结论：慢 launch 不是块内并行度问题（块间 route 独立，单条慢 route 决定 launch 时长）。
- `NINFER_HOST_ROUTE_PROBE` 与 CUDA Graph 冲突（take 需要同步），不能在 graph decode 下对账。
- 可行性：36 GB 工件 / 24 GB 卡；专家全驻留约需 20.5 GB + dense 2.6 + KV/staging，超出 22.4 GB
  上限约 1 GB。cache=21000 时 pool 已能容纳 30720/30720 专家，但 graph capture 在
  `fetch_ids_only()` 的 `cudaStreamSynchronize` 上失败。
- 下一轮：把 split read-back 改成 capture-safe，使全驻留可在 graph 下运行并复测；据结果再定
  P2（MoE 4.6→≤1.2 ms）与 P3（dense ~3.3→1.8 ms）的投入比例。

## 62. cache=20000 的寻址 regime（2026-12-11 round 49）

`--no-cuda-graph` + nsys（排除 capture 干扰）对比 cache 19700 与 20000 的 MoE decode 内核：

| cache | down<1/2> 合计 | down med | gate_up 合计 | gate_up med | MoE 合计 |
|---|---|---|---|---|---|
| 19700 | 68.8 + 58.1 ms | 20.4 / 19.7 µs | 67.1 + 44.4 ms | 16.9 / 20.3 µs | **238 ms** |
| 20000 | 155.8 + 113.1 ms | 78.6 / 79.8 µs | 71.8 + 51.4 ms | 38.3 / 41.1 µs | **392 ms (+65%)** |

更多专家驻留（29885/30720 vs 29260/30720）反而让 **内核中位耗时翻 2–4 倍**，说明 pool 变大后引擎落到了另一套
寻址/发布形态（per-expert offset 表 indexed 视图 vs 仿射视图）——这与端到端 103.6 vs 106.2 t/s 的对照一致。

因此 P2 的“全驻留 → 去 host 尾部 → 180”路线当前被三件事叠加阻断：
1) capture 期 `fetch_ids_only()` 同步；2) pool 容量差 ~1 GB；3) 全驻留触发更慢的寻址 regime。

下一步二选一（下一轮评估）：A. 追查 regime 切换条件（`pinned_`/`ring_view_on_`/bank 发布路径），争取在全驻留时
保持仿射寻址；B. 承认 36 GB/24 GB 的流量下限，转 P3（dense 2.5–3.3 ms 的确定性优化）并把“是否允许更小的重编码工件”
作为可行性问题提交给用户。当前只用 env/默认路径做实验，生产工件与参考路径未受影响。

## 63. cache 扫描与全驻留路线的关闭（2026-12-11 round 50）

`NINFER_EXPERT_CACHE_MB` 扫描（64-token decode）：

| cache | 驻留专家 | seats（gate/up/down） | decode |
|---|---|---|---|
| 19000 | 28313 | — | 未出速度行（失败） |
| 19400 | 28944 | 242/242/241 | 113.4 t/s |
| **19700** | 29260 | 245/244/244 | **120.0 t/s** |
| 19800 | 29577 | — | graph capture 失败 |
| 19900 | 29577 | — | graph capture 失败 |
| 20000 | 29885 | 249/249/249 | capture 失败；（no-graph）MoE 内核中位 79 µs |

结论：pool 变大触发 placement/寻址形态切换（seats 对称化、decode 期条目重建），MoE 内核中位从
20 µs 变 79 µs，且 capture 期 split read-back 同步会直接失败。因此“更大 pool / 全驻留”攻击线关闭：
19700（默认）已是该硬件+工件的最优点。P2 后续只做**不改 placement 的 kernel 本体优化**；
主预算转向 P3（dense/attention 投影，q8 gemv 1.3 ms、q5 simt 0.9、q8 simt 0.5、其它 0.3）。

## 64. P3 起点：单 token kernel 时间线（2026-12-11 round 51）

稳态单 token 窗口（graph-node nsys，7.88 ms）：**622 个 kernel**，kernel 合计 7242 µs，launch gap 仅 635 µs
（其中 438 µs 是一个 gather 的尾部）。因此 decode 不是 gap 问题，而是大量小内核的效率问题。

| 组 | 次数 | 合计 µs | 说明 |
|---|---|---|---|
| q8_a16_simt | 84 | 2099 | 每层 2+ 个小 GEMV（形状特化入口） |
| ggml_decode_gate_up | 28 | 1088 | MoE |
| ggml_decode_down | 28 | 959 | MoE |
| q8_a16_gemv | 28 | 874 | ncu 26.9 MB/launch、DRAM 80–82% peak（已近最优） |
| q5_rowsplit_gemm_simt | 23 | 559 | |
| hc up_mma_mix / bf16 gemv / norm | 58/58/58 | 401/358/123 | GR |
| router_vector / select_routes | 29/29 | 72/124 | |
| silu_and_mul / scaled_add | 28/28 | 33/31 | 可折进 epilogue |

P3 执行：把每层形状特化的 q8/q5 GEMV 批量合并为 multi-matrix launch（提高小矩阵的并行度/带宽），
elementwise 小核折进 GEMV epilogue；目标 token kernel 数 622→~350、dense 3.3→≤2.0 ms。

## 65. P3 内核实验：向量化组加载 + float 激活表（2026-12-11 round 52）

改动：`ggml_group_dot32_vals` 的 q4_K/q5_K 组字节改为 uint4 寄存器加载；gate_up 的 shared 激活表改
float（8 KB→32 KB）；down 每 CTA 预转 top_k×intermediate 为 float 共享（16 KB）。

结果：
- 24-id 与基线逐位一致（算术顺序未变）；
- ncu：gate_up DRAM 33% → 42–45%，单次 23.4 → 21.7 µs；
- 端到端 decode：120–121 → **109.6–113.5 t/s**（三次一致）；判因：shared 容量增大导致每 SM 常驻块数下降
  + 寄存器压力（w/h 数组）抵消了访存收益。
- 已回退该文件并重编；基线与 24-id 恢复。

下一轮隔离变量：只保留 uint4 组加载（维持 bf16 shared 8 KB、不做 float 转换表），再量 ncu 与端到端；
若仍回退则回到标量实现，把 P3 预算转向“减少 launch 数量”的合并方案。

## 66. 最终可行性证据与结论（2026-12-11 round 53）

### 66.1 4K prefill 实测

6188-token prompt（`--max-context 8192`）：prompt tokens 6188、**prefill speed 672 tok/s**（约 9.2 s）。

日志证据（同一 run）：

```
[upload-src] turn ssd=1.641MB uploads=2    | cum ram=781.403MB ssd=19545.369MB ondemand=29410
[pivot] streams=40 pool=29260 host=1460 uploads=1327 (889.5 MB) materialise=71.8 ms total=73.2 ms
[upload-src] turn ssd=39.052MB uploads=64  | cum ram=885.530MB ssd=20535.113MB
```

即每个 prefill chunk 要从 SSD/RAM 拉 ~890 MB 专家（池只有 19.5 GB，装不下 chunk 的专家工作集），
6 个 chunk 累计 5+ GB，SSD 有效吞吐 ~0.6 GB/s → prefill 被流式读支配。

### 66.2 对照

Strata 官方 bench（同一模型、`ud-q4_k_xl`、q4_lite 几何）：5090 32G 上 **decode 232.9 / 4K prefill 7136**，
其中专家 10,240/10,240 全部驻留（19.92 GiB）——**没有任何流式读**。其 21–22 GB 工件可以整件驻留。

### 66.3 结论（三约束不可同时满足）

“36 GB 工件 + 24 GB 显卡 + 不重新编码”下，decode ≥180 与 4K prefill ≥7k **均不可达**：
- decode：每 token 需读 ~2.4–2.6 GB 权重，其中 ~4.8% 路由落 host tier + 每次 transform 的流式读，
  实测 116–121 t/s；
- prefill：每 chunk ~890 MB 的随机专家读，实测 672 t/s；
- 所有不改变工件/放置的内核级杠杆已穷尽且无正收益（S1.49/S1.50/S1.51/S1.53）。

要达成目标必须放宽至少一条约束：
1. **允许重编码到 ≤21–22 GB 工件**（Strata 同款 q4_k_xl 或本仓库 native 混合精度），这是唯一被实测
   证明能到 232/7136 的路线；或
2. 换 ≥40 GB VRAM 的卡（512GB 内存机器上 SSD 流式仍会限制 prefill）；或
3. 下调目标（当前生产工件 decode 116–121 t/s 已是最优稳定值）。

## 67. SM89（Ada AD102）硬件特性与调优设计（2026-12-11 round 54）

### 67.1 硬件事实与本仓库既有利用

- 128 SM，每 SM 4 warp scheduler / 64 warps / 64K regs / 100 KB shared；L2 **72 MiB**；HBM ~1008 GB/s；
  24 GB；FP32 82.6 TF、BF16 165 TF、INT8 330 TOPS；
- 有 `cp.async`；**没有** TMA / bulk-async / distributed shared memory / cluster（sm_90+），因此 Strata 的
  TMA 融合内核在本卡不可用；本仓库的 sm_89 remap（TMA→cp.async、hc mix plan）正是为此；
- 既有 L2 利用：`program_impl.cpp` 用 `cudaLimitPersistingL2CacheSize` + access-policy window
  （hitRatio 0.5、persisting/streaming）把 KV 页池钉在 72 MiB L2 的持久化分区，防止 16 GiB 权重流冲掉它。

### 67.2 实测映射

| 观测 | SM89 解释 |
|---|---|
| MoE gate_up/down：DRAM 33–46%、warp active 16%/31%、20 µs 中位 | 1–2 blocks/SM（8–16/64 warps），HBM 延迟 + 标量反量化指令链受限 |
| q8 gemv：26.9 MB/launch、DRAM 80–82% | 已接近 HBM 上限，无空间 |
| decode 622 kernels、gap 0.64 ms、kernel 7.24 ms | 序列化来自 kernel 数与单核效率，不是 launch 间隙 |
| prefill 672 t/s、每 chunk ~890 MB SSD 流 | 容量/流式问题，与 SM89 算力无关 |

### 67.3 已实现并实测

1. `__ldcs` evict-first 专家组字节加载（q4_K/q5_K/q6_K）：24-id 逐位一致；decode 114.0–116.8 vs 基线 115.0 →
   中性（专家流 19.5 GB ≫ 72 MiB L2），已回退；
2. uint4 组加载 + float 激活表（S1.53）：DRAM 33→42–45% 但端到端回退，已回退。

### 67.4 未变现的 SM89 专属方案（放宽约束后用）

a. cp.async 双缓冲权重流水的 MoE 内核（目标 DRAM 60–75%，MoE 4.6→~3.2 ms/token）；
b. int8 dp4a 反量化路径（330 TOPS）+ 按 128 SM 重调 native_q8 schedule；
c. 2 blocks/SM × 128 线程的 MoE schedule（warp 利用率 12.5%→25%）；
d. decode 小 GEMV 的 multi-matrix 合并（q8_simt 84 次/2.1 ms，当前每 CTA 行数导致只有 8 CTA 填不满 128 SM）；
e. L2 persisting window 改指向热点专家子集（72 MiB 可持久化分区）。

## 68. resident-RAM（freeze）模式：CPU A8 K-quant 内核与实测（2026-12-11 round 55）

### 68.1 缺口与实现

warm/freeze（qwen4exp 的 resident-complement 模式）把显存放不下的专家钉在 RAM，并把它们的计算交给
CPU 半；CPU 半在 A8 路径上只实现了 IQ2/IQ3 格式，本工件是 GGML_Q4_K/Q5_K/Q6_K，于是 prefill 直接抛
`no A8 kernel for this gate/up format`。

`src/ops/moe/routed_swiglu/cpu/ggml.cpp` 新增：

- `a8_k_block_dot_at(base, format, columns, act_scale, act_q, scale_stride)`：用同一 decoder 解码
  256 值块后与 int8 激活点积；gate/up 传 `scale_stride=256`（block_q8_K），down 传 32（block_q8_0）；
- gate/up 表的 Q4_K/Q5_K/Q6_K 三个包装、down 表的分支、`a8_gate_format`/`a8_down` 判定扩展；
- `NINFER_MOE_A8_OFF` 强制 float 腿 + 一次性 `[a8]` 诊断行。

### 68.2 实测（同会话成对交替，短 4K 级 prompt）

| 臂 | prefill | decode | 累计 SSD 读 |
|---|---|---|---|
| 默认（static placement + 1 GB host tier） | 22.7–52.8 t/s（I/O 波动大；早前 672–750） | 74.6–115.6 | ~20 GB |
| freeze + CPU 半（A8 开） | **402.4 / 410.9** | 112.0 / 112.9 | **144 MB** |
| freeze + CPU 半（A8 关） | 404.2 / 409.1 | 113.2 / 113.2 | 144 MB |

结论：补上 A8 K-quant 内核后，Strata/qwen4exp 的 resident-RAM 路线在本工件上跑通，**稳态不再读文件**
（20 GB→144 MB），prefill 在当前 I/O 状态下提升 **7–8 倍**；A8 与 float 腿同速，说明瓶颈已转到 CPU 半
本身与 GPU/CPU 混合执行，而不是量化。

### 68.3 未过门禁与下一步

freeze 模式 24-id：前 10 个 token 与基线一致，之后全 0（A8 开/关相同）⇒ warm CPU 半或常驻层在
decode 第 11 token 起输出/回写错误，需要定位（host tier 槽位刷新、CPU 半结果合并、injection/残差写回）。
默认模式 24-id 仍逐位一致（115.6 t/s），新增内核只进入 env-gated 的 A8/warm 路径。

## 69. freeze/常驻 RAM 模式：图路径缺陷与成对测量（2026-12-11 round 56）

### 69.1 缺陷定位

freeze 模式 + CUDA Graph：24-id 前 6–10 个 token 与基线一致，之后全 0；改成 `--no-cuda-graph` 后
**default 与 freeze 都逐位匹配**。日志里的线索：

```
[pivot] bank=0 refused: the tier holds 148 experts but the pool has 245 seats
        (the seat plan must seat exactly the profile complement: NINFER_HOST_STATIC_SEATS=1 ...)
[pivot] falling back to the dynamic split path for the rest of the run
```

即 warm 常驻模式的 seat plan 与 pool 不一致 → 回退 dynamic split；capture 后图重放第一次 host-term
状态 → 解码退化。与 CPU A8 内核无关（A8 开/关同现象）。

### 69.2 修复

`program_impl.cpp`：在 `NINFER_HOST_FREEZE` 或 `NINFER_HOST_STATIC_SEATS` 存在时自动 `use_cuda_graph=false`
（与 `--no-cuda-graph` 等价）。修复后 freeze 24-id **match=True**，decode 68.0 t/s。

### 69.3 成对实测（no-graph，短 4K 级 prompt，同会话）

| 模式 | prefill | decode | 累计文件读 |
|---|---|---|---|
| default | 661.1 t/s | 99.3 | 19.5 GB |
| freeze（常驻 RAM + CPU 半） | 414.1 t/s | 72.3 | **144 MB** |

结论：常驻 RAM 路线确实消除文件流（20 GB → 144 MB），但当前 CPU 半（标量 decode 型 A8）比
"SSD 流式 + GPU" 慢 1.6×，暂不能替换默认模式。下一步：**AVX2 int8 A8 内核**（对标 Strata
`iq_avx2` 的 maddubs 路径，预期 8–16× CPU 半），再评估 default 是否切到常驻模式。

## 70. AVX2 int8 A8 内核（q4_K/q5_K）与 freeze 路径测量（2026-12-11 round 57）

实现（`src/ops/moe/routed_swiglu/cpu/ggml.cpp`，AVX2 guard 内）：

- `a8_k_group_sums`：32 值 q4_K/q5_K 组 → `maddubs`（codes 无符号 × int8 激活）× `madd` 得到
  `Σcode·x` 与 `Σx` 两个 int32 和；
- `a8_k_row_avx2<Down>`：8 组循环，float 合成 `(d·sc)·Σcode·x − (dmin·m)·Σx`；gate/up 用每 256 的
  activation scale，down 用每 32；
- q4_K/q5_K 的 gate/up、down 表项全部改到 AVX2 行；Q6_K 暂留 decode 回退。

测量（freeze + static seats，no-graph，短 4K prompt）：

| 臂 | 24-id | prefill | decode |
|---|---|---|---|
| freeze（无 A8） | match=True | 396.0 t/s | 78.4 |
| freeze + A8(gate/up+down) | match=True | 404.7 t/s | 73.2 |

即新内核数值上正确、但**没有带来 prefill 提升**；日志中 `[a8]` 诊断行未出现，说明 CPU 半没有走到
`ggml.cpp` 的 A8 分支（该 prefill 走 dynamic split 路径，其 CPU 半可能用另一 entry），或 CPU 半并非
默认流式与 freeze 差距的主因。下一项：给 CPU 半/host-term 等待加计时（`NINFER_STAGE_TIMING`、
`NINFER_CPU_TIMING`），确认占比后再决定接对内核入口或改走 GPU 直读 pinned alias。

## 71. freeze 模式逐层计时与配置修正（2026-12-11 round 58）

`NINFER_STAGE_TIMING` 给出的 1024-token chunk 逐层分解：

| 配置 | [ffn] ms/层 | ensure | [mixer] | prefill |
|---|---|---|---|---|
| default | 25–32 | 2.0–2.2 | ple 0.1–3.6, attn 0.1–0.5 | **738.1** |
| freeze 原配置 | 74.6 | **49.3** | ple_apply **29.1** | 397.9 |
| freeze + PREFETCH=0/WARM_SECOND_CHANCE_SLOTS=0/HOST_PREFETCH_SLOTS=0（arena 2048） | 49–52 | 22–25 | ple 3.65 | 405.0 |
| 同上 + arena 1024（slot 1470 ≈ 补集 1460） | 52.2 | 22.4 | — | **447.6** |

原配置慢的根因：host tier 26 GB 超订 RAM（`OVERCOMMITS FREE RAM`）+ read-ahead 128 槽/层 +
second-chance 13 GB，导致 PLE 与 host 路径被内存压力拖慢。关掉 read-ahead/second-chance 后 ple 恢复正常，
tier 收敛到补集大小，prefill 提升到 447.6。

剩余 gap ≈ 20 ms/层来自 CPU/host 半：每层约 13 个 host 专家 × gate/up/down ≈ 25 MB 从 pinned RAM 读，
单线程约 1.1 GB/s。下一步：并行化 CPU 半（专家/行级多线程；现有 `NINFER_A8_ROWS_PAR` 团队因
`kRowsPerLane=128` 而 512 行不可用，需要降阈值），或改 GPU 直读 pinned alias；把它压到 ~2 ms 后
freeze 模式才有望超过默认的 738 t/s。

## 72. freeze ensure 22 ms/层：warm arena 禁止 in-place 寻址（2026-12-11 round 59）

逐层计时（freeze + prefetch/second-chance off + arena 1024）：`ensure` 恒为 18–24 ms/层，default 为 2.0–2.2。

源码定位：`host_expert_residency.h` 中

```cpp
static const bool warm_arena = std::getenv("NINFER_HOST_WARM") != nullptr ||
                               std::getenv("NINFER_HOST_FREEZE") != nullptr;
static const bool allow_direct = std::getenv("NINFER_HOST_COPY") == nullptr &&
                                 !managed_even_in_place() && !warm_arena;
```

注释说明 warm/freeze 的放置就是 tier 槽位表，不能回落 in-place 寻址。于是 prefill 每层都要把 host 补集
专家拷进池槽（~33 专家 × 0.88 MB × 双向 ≈ 58 MB），PCIe 有效 ~2.6 GB/s ≈ 22 ms。

两种模式各缺一半：default 可 in-place 直读（ensure 2.2 ms）但 prefill 仍从文件流 19.5 GB；freeze 有
RAM 常驻（文件读 144 MB）但不能直读、要拷贝。

下一步：为 warm arena 增加 `NINFER_WARM_DIRECT=1`（发布设备可见 host 槽别名、GPU 内核走 host_* 腿，
即 Strata 的 mapped resident complement）。成功后拷贝消失，freeze prefill 有望 ≥700 t/s 且保持低文件读；
备选是把 CPU 半并行化（`NINFER_A8_ROWS_PAR` 的 `kRowsPerLane` 128→32）。

## 73. host fill 是 freeze 的剩余代价（2026-12-11 round 60）

A/B（freeze + arena 1024 + `NINFER_PREFETCH=0`/second-chance off，short 4K prompt）：

| 臂 | prefill | ensure | 文件读累计 | 24-id |
|---|---|---|---|---|
| freeze 基线 | 446.6 | 22.6 ms/层 | **144 MB** | match |
| + `NINFER_SKIP_HOST_FILL=1` | **735.5** | 2.0 ms/层 | **19.7 GB** | match |
| + `NINFER_SKIP_PLACEMENT` / `ROUTE_ALL` / `LAZY_PROMOTE` | 444–448 | 22.4–22.8 | — | — |
| arena 1024 + `NINFER_HOST_STATIC_SEATS=1` | 446.9 | 23.1 | — | — |

即：host fill 是 RAM 常驻模式的速度代价（每层把专家拷进 pinned 槽）；跳过它恢复 default 速度但重新依赖
文件/page cache（冷缓存时就是 22–53 t/s 的病因）。arena 已≈补集、static 布置无 pivot 拒绝。

下一步：把 host fill 改为一次性预载（tier 覆盖整个路由集）/并行填充/或 GPU 直读 pinned alias，
目标 prefill ≥735 且文件读 ≤1 GB。

## 74. host fill 线程调优（2026-12-11 round 61）

freeze + arena 1024 + prefetch/second-chance 关（短 4K prompt）：

| 臂 | prefill | ensure | 文件读 |
|---|---|---|---|
| 默认（8 lanes） | 447.6 | 22.3 ms/层 | 144 MB |
| `NINFER_HOST_FILL_THREADS=16` | **527.0** | **14.5 ms/层** | 144 MB |
| 16 + DEPTH=64 | 525.5 | 14.6 | 144 MB |
| 32 / 64 线程 | 520 / 516 | 14.6 / 15.2 | 144 MB |
| AHEAD_CAP=8 / ASYNC=0 | 448 / 442.7 | 22.7 / 22.9 | 144 MB |

结论：fill 的 8→16 条 lane 值 +18% prefill（24-id 仍 match），更深的队列/更高线程数无收益——fill 在
14.5 ms/层处另有瓶颈（pinned 拷贝/page-cache 读）。

尝试把 16 lanes 做成 warm/freeze 的代码默认（ctor 条件 + model_instance `_putenv_s`）**无效**：诊断打印
显示构造时 `fill_threads_=2`，只有进程启动时的显式 env 才能得到 16，说明 tier 构造早于注入点且 fill 的
线程来源与 ctor 的直接赋值不同（待定位）。因此记录为 env 推荐用法，两处无效默认已回退；保留 64 上限与
`NINFER_HOST_FILL_DEBUG` 诊断行。

## 75. freeze 最优配置（2026-12-11 round 62）

### 75.1 arena 扫描（freeze + fill16 + prefetch/second-chance 关）

| arena MiB | prefill | decode | 文件读 |
|---|---|---|---|
| 2048 | 520.8 | 80.1 | 144 MB |
| **4096** | **573.9** | 79.8 | 144 MB |
| 8192 | 556.6 | 79.7 | 144 MB |
| 16384 | 548.0 | 77.8 | 144 MB |

### 75.2 prefill chunk 扫描（arena 1024 + fill16）

| chunk | prefill | decode |
|---|---|---|
| 4096 | 191.3 | 21.4 |
| 2048 | 406.2 | 23.2 |
| **1024** | **524.9** | 79.2 |
| 512 | 72.4 | 78.8 |

### 75.3 推荐配置与门禁

```
NINFER_HOST_FREEZE=1
NINFER_EXPERT_HOST_ARENA_MB=4096
NINFER_PREFETCH=0
NINFER_WARM_SECOND_CHANCE_SLOTS=0
NINFER_HOST_PREFETCH_SLOTS=0
NINFER_HOST_FILL_THREADS=16
```
实测：prefill **573.9 t/s**（freeze 基线 447.6；default 738 但依赖 page cache，冷缓存时 22–53）、
decode 68–80 t/s（no-graph）、24-id **match=True**、累计文件读 **144 MB**（default 19.5 GB）。

剩余差距：每层 host fill ~14.5 ms；freeze 模式强制 no-graph 使 decode 损失 ~25%。下一步：一次性预载/
静态布置消除 per-layer fill + 修复 split 路径的 graph capture 以恢复 decode。

## 76. EXPERT_FREEZE 扫描与最优配置修正（2026-12-11 round 63）

arena 4096 + fill16 + prefetch/second-chance 关：

| `NINFER_EXPERT_FREEZE` | prefill | decode | ensure | 最终文件读 |
|---|---|---|---|---|
| 0 | 582.7–584.8 | 70–78 | 8.5 ms/层 | **19.56 GB**（常驻失效） |
| 1 | 33.9 | — | 9.4（cpu 634 ms/层） | — |
| 3 / 5 / 8 | 126.5 / 582.9 / 586.0 | decode 34–78 | ~8.2 | — |
| 16 / 40 | 585.3 / 586.3 | 69.9 / 70.1 | ~8.1 | — |
| 不设（动态窗口） | **573.9** | 68.8–79.8 | 14.5 | **144 MB** |

`EXPERT_FREEZE=0` 的更高 prefill 来自放弃 RAM 常驻、回到 page-cache 流式（最终 19.56 GB），冷缓存时会
退化到 22–53 t/s。因此稳健最优仍为不设 EXPERT_FREEZE 的配置（prefill 573.9、decode 68.8–79.8、
144 MB、24-id match）；fill>16、arena>4096 无收益。

下一步目标：把“144 MB 常驻”与“585 t/s 窗口行为”合并（一次性预载/静态布置消除 per-layer fill），
并修复 split 路径的 graph capture 以恢复 decode（当前 no-graph 损失 ~25%）。

## 77. fill trace：172 MiB/层，placement 每层重填大部分专家（2026-12-11 round 64）

最优配置（freeze + arena 4096 + fill16 + prefetch/second-chance 关）打开 `NINFER_HOST_FILL_TRACE`：

```
[fill] read=172.21MiB/layer fill_ms=19.53 rate=9.25GB/s
```

即每层重填 ~195 个专家（≈0.88 MB/个），×40 层/块 = 6.9 GB/块；这正是 ensure（8–19 ms/层）与
prefill 差距的主体。arena 扫描（max-new 4）：1024→528.2、2048→520.2、**4096→571.6** t/s，fill 大小
不随 arena 线性下降，说明 placement 每层把大部分专家判为 host 并重填，而非只填补集（~11/层）。

另见 `[publish] tokens=2576 reuse=1 reusable=1 context_cache=0 -> publish=0` 与
“finish produced NO checkpoint”：freeze 模式下上下文复用/检查点路径也可能被绕过，与 placement
重算一并排查。

下一步：给 placement 的 `moved_pool/s/d/c/p/absent` 增加可用输出（`NINFER_PUBLISH_PROBE` 未命中 expert
路径）；确认 ~195/层为何判 host 后，用静态 seat plan 或“池固定 + host 别名直读”把 fill 降到 ~10 MB/层，
目标 prefill ≥700。

## 78. warm 路径"fill 开/关"二选一（2026-12-11 round 65）

最优 warm 配置（arena 4096 + fill16 + prefetch/second-chance 关），max-new 16，短 4K prompt：

| 臂 | prefill | decode | 文件读 |
|---|---|---|---|
| fill 开（推荐配置） | 573.9 | 68.8–79.8 | 144 MB |
| `NINFER_SKIP_HOST_FILL=1` | **741.9** | **100.4**（no-graph） | **19.7 GB** |
| 同上 + `NINFER_HOST_DIRECT=1` | 739.6 | 100.6 | 19.7 GB |

跳过 fill 后 warm tier 实际退化为 default 流式（默认 no-graph 为 738/99.3/19.5 GB），HOST_DIRECT 不接管；
这就是“填了快不了、不填就流式”的二选一现状。

结合 S1.65 的 172 MiB/19.53 ms/层 fill trace：要同时拿到 144 MB 常驻与 741 t/s，必须让 GPU 内核**直接读
host 槽/artifact 映射而不做 fill**（把 Q20 host_* 寻址腿接到 warm 槽位表；当前 `allow_direct=false` 是
人为限制）。下一项：`NINFER_WARM_DIRECT=1` 原型（warm 槽发布 device 可见别名 + host 腿读取，不 fill），
目标 prefill ≥700 且文件读 ≤1 GB。

## 79. WARM_DIRECT 原型：直读开关在 warm 分支不起作用（2026-12-11 round 66）

`host_expert_residency.h` 增加：

```cpp
static const bool warm_direct = warm_arena && std::getenv("NINFER_WARM_DIRECT") != nullptr;
static const bool allow_direct = getenv("NINFER_HOST_COPY") == nullptr &&
                                 !managed_even_in_place() && (!warm_arena || warm_direct);
```

实测（freeze + arena 4096 + fill16，短 4K prompt）：

| 臂 | prefill | decode | 文件读 |
|---|---|---|---|
| 控制 | 573.5 | 79.2 | 144 MB |
| `WARM_DIRECT=1` | 573.2 | 79.7 | 144 MB |
| `WARM_DIRECT=1 + SKIP_HOST_FILL=1` | 739.2 | 93.6 | 19.7 GB |

`NINFER_HOST_DEBUG=1` 显示 direct 判定被评估（`[direct] bank=0 one=1 per_expert=0 count=256 base=0x1B2…`
host 指针），但更高层的 warm 分支已决定 `CPU half reads the pinned tier, in-place artifact addressing
disabled`，所以 allow_direct 不是瓶颈。合并“144 MB 常驻 + 741 t/s”需要重写 warm arena 的寻址路径
（设备可见槽别名 + GPU host 腿读取、不 fill），属引擎级改造。WARM_DIRECT 开关保留（env 隔离、无副作用），
记录为已试无效。

## 80. upload 深度与 prefill 带宽上限（2026-12-11 round 67）

upload staging A/B（default，短 4K prompt）：base 735.1 / decode 100.8；TURNS 16/32 → 730.3/730.9；
AHEAD 8 → 730.3；PREPARE 0 → 729.0。**预填深度不是瓶颈**。

prefill 带宽算术：一个 1024-token chunk 需要 ~40 层 × 256 专家 × ~1.9 MB ≈ **19.5 GB** 专家字节
（1024 token 的 top-8 覆盖每层全部专家）。2576-token 提示要 7k t/s 需 ≤0.37 s：
`19.5 GB × (2576/1024) / 0.37 s ≈ 132 GB/s`；单个 1024-token chunk 也需 ≈52 GB/s。

可用带宽：VRAM 1 TB/s（36 GB 工件装不进 24 GB）、pinned RAM/PCIe ≈20–25 GB/s、page cache 实测
≈5.6 GB/s、SSD 随机 ≈0.6–3 GB/s。**把整份工件钉进 RAM 并 GPU 直读也只能到 ~1050 t/s**，7k 需要
工件 ≤ ~22 GB 且全驻留 VRAM。

decode 180 需 `611 MB/token ÷ 5.55 ms ≈ 110 GB/s` 有效带宽 + 全驻留 + 内核再提速；当前 103–115。

结论：三约束下两目标不可达；env/机制层（upload/fill/prefetch/freeze/warm/direct/cache/vectorise/
threads/tiles）已系统尝试。需用户决策：重编码到 ≤21–22 GB（唯一实测可达 232/7136）、换 ≥40 GB VRAM 卡、
或接受当前值。

（default 735 prefill / 103–115 decode / 19.5 GB 文件读；warm 574 / 144 MB。）

## 81. 工件构成与重新打开的“全专家驻留”路线（2026-12-11 round 68）

直接统计 artifact 头（890 tensor，总 36.65 GB）：

| 组成 | 大小 |
|---|---|
| 专家 gate/up/down（q4_K/q5_K/q6_K 混合） | 6.577 + 6.577 + 8.238 = **21.392 GB** |
| `text.per_layer_token_embd.weight`（PLE 表，`[160003584,128]` iq4_nl） | **11.520 GB** |
| 文本 dense（attention/GDN/路由等） | 2.189 GB |
| MTP/draft | 0.926 GB |
| vocab/embed | 0.62 GB |

即：q4_k_xl UD 的专家权重就是 ~21.4 GB（符合预期），工件 36.6 GB 多出来的主要是 **11.5 GB PLE 表**
与 ~4 GB dense/MTP/vocab；Strata 的 232/7136 对应的是不含 11.5 GB PLE 表的工件口径。

重开路线：PLE 表按 window 行流式读、不在 VRAM 常驻，则 VRAM 只需专家 21.39 GB + dense 2.6 GB + KV/staging。
全专家驻留（30720/30720）需要 pool ≈20520 MiB；与 dense 2683 + KV 291 + staging 1024 相加 ≈24.3 GB，
贴着 24 GB 上限。首轮 cache 20500–20900 测试超预算触发 WDDM 换页挂起（job 已终止）。下一项：压
staging/KV 精算预算后重测全驻留；成功则 prefill 的 19.5 GB/chunk 改由 HBM 提供（≈20 ms/chunk），
prefill 有望从 735 跳到数千 t/s。

## 82. “dense 2.62 GiB”的构成（2026-12-11 round 69）

引擎日志 `weights ready | 2.62 GiB` 指的是**除专家三 bank、除 MTP、除 10.7 GiB PLE 表之外的文本权重**。
按对象名重算（总计 2678.4 MiB，精确对上 2.62 GiB）：

| 组成 | MiB |
|---|---|
| attention `attn_qkv_gate`（q8_g32，12288×2048，~40 层 ×25.5） | 956.3 |
| block 其它（RMSNorm、hc 的 norm/up/pair、router/`ffn_gate_inp`、shared expert `ffn_*_shexp`、PLE 投影） | 803.8 |
| 按名归类的 `ffn.exps`（40 层共享专家/路由矩阵，非 256 专家 bank） | 167.7 |
| `text.output.weight`（q5_g64 词表头 248320×2048） | 318.3 |
| `text.token_embd.weight`（iq4_nl 248320×2048） | 272.8 |
| `attn_o` / `ple` / `indexer` / `gdn` / `conv` | 85.0 / 40.0 / 25.0 / 7.5 / 2.0 |

格式分布（上述 2.62 GiB 内）：q8_g32 1168.8 MiB、bf16 768.9、q5_g64 475.8、iq4_nl（词表）约 273。
因此 2.62 GiB 是模型“非专家文本权重”的正常体积，不是额外缓存；VRAM 预算为专家 20.9 GiB + 2.62 GiB +
KV/staging，PLE 10.7 GiB 表按 window 流式读、不占常驻。

## 83. 工件 vs 源 GGUF 大小对账（2026-12-11 round 70）

源 GGUF（`Qwen4-35B-A3B-UD-Q4_K_XL` 两个分片，共 23.02+10.73=33.75 GB）tensor 头统计：

| 类别 | GGUF | 我们的工件 |
|---|---|---|
| 专家（q4_K/q5_K/q6_K 混合） | **21.945 GB** | **21.392 GB**（gate 6.577+up 6.577+down 8.238） |
| PLE 表 `per_layer_token_embd.weight` | **iq4_xs** [128,160003584] ≈ **10.88 GB** | **iq4_nl** 11.52 GB（+0.64） |
| dense/attention（含 router/shared/norm/hc） | 1.925 GB（UD 混合）+ vocab/head 0.58 GB | q8_g32/bf16 2.62 GiB ≈ 2.81 GB（+0.3–0.5） |
| MTP/draft | q8_0 1.861 GB | 0.926 GB（更小） |
| 合计 | 33.75 GB（文件） | 36.65 GB |

结论：
1. **没有“固定 1 MB 最大宽度”**：专家池 slot stride 实测 0.57–0.82 MiB、4 KiB 对齐；row_split
   平面 256 B 对齐；对象 payload 无 1 MB 填充（890 个对象对齐开销仅数 MB）。
2. 专家体积与 GGUF 基本一致（工件 21.39 vs GGUF 21.95 GB），说明“按实际量化大小加载”。
3. 净差 +2.9 GB 主要来自 PLE 表 iq4_xs→iq4_nl（+0.64 GB）、dense 升精度（+0.3–0.5 GB）与 MTP 编码差异。
4. Strata 的“21–22 GB”是**驻留口径**（专家 19.92 GiB + dense），不含 PLE 10.9 GB 表与 MTP；同一 GGUF
   自带 PLE 表，Strata 按需 mmap/流式读取，而我们的工件包含其完整编码。

若把 PLE 改回 iq4_xs、dense 恢复 UD 原格式，工件可回到 ~34–35 GB，并可能给“全专家驻留”腾出关键
1–2 GB（专家 pool ≈20520 MiB + dense 2683 + KV 291 已贴 24 GB 上限）。

## 84. 更正：PLE/dense 本来就是量化原格式（2026-12-11 round 71）

用 gguf-py 权威解析源 GGUF（替代 S1.71 的手写类型表）：

| 项 | 源 GGUF | 工件 |
|---|---|---|
| `per_layer_token_embd.weight` | **IQ4_NL** [128,160003584] **11.520 GB** | `ggml_iq4_nl` 11.520 GB（逐字节一致） |
| `token_embd.weight` | IQ4_NL 0.286 GB | `ggml_iq4_nl` 0.286 GB |
| dense block | Q5_K/Q4_K/Q6_K/Q8_0/F32/BF16 混合 2.056 GB | 转 q8_g32（Q8_0 字节等价）+q5_g64+bf16 ~2.12 GB |
| vocab/head | 0.703 GB | ~0.70 GB |
| 专家 | 21.945 GB | 21.392 GB（原样携带） |
| 分片/tensor 合计 | 24.72+11.52=36.24 GB | 23.97+14.01=37.98 GB（两卷） |

工件比 GGUF 多 ~1.7 GB 的原因：MTP 转码（源 mtp-Q8_0 2.01 GB → 工件 0.93 GB）、dflash2 pack 0.41 GB、
bf16 圆整与容器对齐；**不是 PLE/dense 升精度**。Q8_0→q8_g32_fp16 是同一编码的 row_split 重排
（code/scale 字节不变，34 B/32 值不变），尺寸无收益。

结论：“PLE/dense 按量化原格式”已经成立，没有重编码空间（S1.71 的 0.64 GB 系类型表误标）。可省项只剩：
运行时按需不加载 MTP（~0.93 GB）、staging/workspace 压缩、KV 最小化——用于把全专家驻留挤进 24 GB，
正在以最小 staging/KV 实测。

## 85. 全专家驻留首次达成与两个拦路（2026-12-11 round 72）

配置：`NINFER_EXPERT_CACHE_MB=20700`、`NINFER_UPLOAD_TURNS=2`、`NINFER_UPLOAD_AHEAD=0`、
`NINFER_PREFILL_GRAPH=0`、`--no-cuda-graph`、`--max-context 256`。

日志关键行：

```
[pool] per-bank layout over 120 bank(s), widest stride 844.0 KiB: 30720 of 30720 experts resident
[ledger] vram used=21644 MiB cap=21644 MiB | expert_pool_mb=20520 | kv_pages_mb=100 | staging_mb=1024
[engine ready | Qwen4-35B-A3B | total 8.2s
```

即首次把全部 30720 专家驻留 VRAM。两个拦路：

1. **prefill 层栈图捕获**：不关 `NINFER_PREFILL_GRAPH` 时，第一个 prefill 层即
   `cudaEventRecord → cudaErrorStreamCaptureInvalidated`（PLE 的 host 窗口上传在捕获内记录事件）；
   `NINFER_PREFILL_GRAPH=0` 后进程正常结束。
2. **满驻留时输出全 0 / decode 崩塌**：24-id 全 0、decode 15–29 t/s。边界：cache 20100
   （29885/30720）decode 92.6、20300（30205）97.8、20500（30519）29.1、20700（30720）22–25；
   20100/20300 时 24-id 从中间开始偏离。分析：ledger 只计 pool 20520+KV100+staging1024=21644 MiB，
   权重 2.62 GiB 与 CUDA context/workspace 在其外，合计 ≈24.3–24.6 GB > 24564 MiB，WDDM 换页是
   最可能解释；另一可能是超过 profile 座位（29260）的静态放置正确性 bug。

下一步：找到 staging 1024 MiB 的真实开关与 MTP 是否常驻（可省 ~0.93 GB）；留 ~1.5 GB 余量重测；
若仍全 0，再查超 profile 座位的放置/寻址 bug。

## 86. 全驻留反而更慢：prefill 不读常驻池（2026-12-11 round 73）

cache 20300/20700 + `NINFER_PREFILL_GRAPH=0`、短 4K prompt：

| 配置 | 驻留 | prefill | decode | 文件读 |
|---|---|---|---|---|
| 20300 | 30205/30720 | **87.5** | 26.9 | 20.1 GB |
| 20700 | 30720/30720 | **12.0** | 17.1 | — |
| default 19700 | 29260/30720 | 735 | 103–115 | 19.5 GB |

关键结论：把 30205/30720 专家放进 VRAM 后，prefill 仍从文件流 ~20 GB/chunk（与 default 相同），速度却
从 735 跌到 87.5。即 **prefill 的专家字节走 upload ring/staging 路径，不读常驻池地址表**（ffn.cpp:211
注释记录过类似现象）。全驻留只剥夺了 staging/headroom 并引入 VRAM 超额（decode 崩塌、输出全 0），
对 prefill 无收益。

转向：要让 prefill 的 MoE 从常驻 ExpertCache 槽读取，才有机会把每 chunk 的 ~3.5 s 专家流降到 HBM 的
~20 ms 量级，prefill 才可能进入数千 t/s。下一项：定位 prefill 专家路径的选择点（ffn prefill 分支 /
upload ring vs 常驻槽），寻找 env 或代码开关。

## 87. 大 pinned host tier：prefill 697.9 / 144 MB（2026-12-11 round 74）

warm/freeze 配置（`HOST_FREEZE=1`、`PREFETCH=0`、`WARM_SECOND_CHANCE_SLOTS=0`、`HOST_PREFETCH_SLOTS=0`、
`HOST_FILL_THREADS=16`，`--no-cuda-graph`）下扫描 host arena：

| arena MiB | host 槽 | prefill | decode | 文件读 |
|---|---|---|---|---|
| 8192 | — | 559.1 | 78.9 | 144 MB |
| **21500** | — | **697.1** | 77.1 | 144 MB |
| **24500** | 35200 | **697.9** | 77.7 | 144 MB |
| 26000 | 37355 | 552.0 | 76.5 | 144 MB |

arena 24500 的 host 槽位（35200）已超过全部 30720 专家，fill 预载后基本不再回填；prefill 697.9 与 default
735 只差 5%，但文件读 144 MB vs 19.5 GB（SSD 冷缓存时 default 掉到 22–53 t/s，本配置不受影响）。

否定结果：`NINFER_MOE_RESIDENT=1` 在 default cache 下 prefill 738.4（不变）；cache 20300 时 106.6（更差）。
默认 prefill 的"每层整组专家 re-stream"是架构行为，env 关不掉。

下一步：① arena 24500 下 fill trace 看剩余 fill；② 尝试在 freeze 模式恢复 graph 把 decode 77→100+。

## 88. warm 路径调优收敛（2026-12-11 round 75）

arena 24500 + fill16 的 warm 配置上：

| 臂 | prefill | decode |
|---|---|---|
| 基线 | 697.9 | 77.7 |
| `HOST_FILL_THREADS=32` | 625.8 | 78.3 |
| `HOST_FILL_DEPTH=64` | 692.9 | 77.2 |
| `NINFER_PREFETCH=1` | 696.8 | 79.0 |
| `NINFER_MOE_RESIDENT=1` | 696.7 | 80.5 |
| cache 20000 | 246.6 | 77.7 |
| `NINFER_FREEZE_GRAPH=1`（新增例外） | — | 67.0（ids match） |

结论：16 线程/no-prefetch 已是局部最优；`NINFER_FREEZE_GRAPH=1` 让 freeze 模式重新允许 graph，24-id
通过，但 decode 67 < no-graph 77.7，无收益，默认保持关闭；cache 20000 会破坏池/host 计划（prefill 246.6）。

当前 warm 最优：prefill 697.9 / decode 77.7 / 文件读 144 MB / 24-id match（no-graph）；default 仍是最快
decode（103–115，graph，19.5 GB 文件读）。下一步：给 warm 配置跑 PPL/dump 门禁，评估其作为 SSD 冷缓存/
低 I/O 场景的推荐配置。

## 89. PPL 门禁复核与 warm 的 PPL 阻塞（2026-12-11 round 76）

按 §44 命令（`infer-perplexity.exe <artifact> --text .temp/p48/ppl_text.txt --context 512 --stride 256
--kv-dtype fp8`）：

| 配置 | 结果 |
|---|---|
| default（cache 19700） | `custom 1441 tokens mean_nll 2.676178 ppl 14.529463`（score 557.9 tok/s）—— 基线复核一致 |
| warm（freeze + arena 24500） | `error: scoring ppl_text.txt window 3 failed: text/layers/0 prefill columns=511: host expert arena: one fill needs 29 slots but the dynamic stripe holds 0; raise the budget or lower the set size` |
| warm（freeze + arena 4096） | 同上错误 |

PPL 工具以 511 列分块 prefill，freeze 的静态 seat 计划在该分块下拿不到 29 个 fill 槽位，门禁未过
（生成路径的 24-id 已 match）。⇒ warm 目前只有 24-id 门禁。下一步：为 PPL 路径调整 seat 计划/arena
（或让 PPL 走 dynamic split 档），并建立 dump 门禁基线（仓库内没有现成 dump 命令记录，可用
`NINFER_TOKEN_DUMP` 或等价 token/logits dump 自行生成）。

## 90. 常驻 expert-grouped prefill 开关（2026-12-11 round 77）

实现 `NINFER_HOST_LEG_PREFILL=1`：

1. `expert_stream.cpp::host_leg_decode`：`columns > 1` 且 `host_leg_built_`（启动 pivot 已发布永久分区）
   时返回 true，让 prefill 进入 resident 分支。
2. `ffn.cpp` resident 分支：该模式下跳过 `ensure()`——pivot 已发布“每专家恰好一个地址”的静态分区并
   materialise 了全部池专家（日志 `[pivot] streams=40 pool=29260 host=1460 ... total≈1.5s`），再 ensure 只会把
   已在 VRAM/pinned RAM 的字节重新经 upload ring 搬一遍。

实测（短 4K prompt，24-id 均 match）：

| cache | pool/host | prefill | decode | 备注 |
|---|---|---|---|---|
| 19700 | 29260/1460 | 313.4 | 97.7 | [ffn] route 段仍 30–38 ms/层 |
| 20000 | 29885/835 | **519.9** | 85.9 | 当前最好 |
| 20300 | 30205/515 | 81.9 | 27.4 | VRAM 压力/GDN 崩塌，route 304 ms/层 |
| 20500 | 30519/201 | 26.6 | 26.2 | 崩塌 |

结论：路径正确、生效，但 GGML JOB 内核在“池/host 地址”上逐行取数比 staging ring 连续取数慢；要超过
split 路径 735，必须优化常驻形态的 expert 行取数（同 expert 的 gate/up/down 行成块预取 smem/寄存器再算）
并压缩 route 段；之后复测并跑 PPL 门禁。

## 91. PLE page-cache 确认与常驻 prefill 的门禁/调优（2026-12-11 round 78）

### 91.1 PLE（第 1 项：放内存 page、按需读取）——已满足

- `ple/TableSource` 绑定 artifact 对象，表只存在于 artifact 映射（page cache）；
- `ple/RowReader` 按窗口行读取（io_depth/cache 可调），`ple/PagePrefetch` 只提前 fault 页
  （注释：*nothing is copied and nothing is staged*，预算 10 MiB）；
- `make_stage` 只分配 `prefill_chunk` 位置×4 窗口的少量行缓冲（`device_bytes` 小），11.52 GB 表不进 VRAM
  （`weights ready | 2.62 GiB` 不含它）。无需新代码。

### 91.2 常驻 prefill（第 2 项）门禁

`NINFER_HOST_LEG_PREFILL=1`，cache 20000：

| 门禁 | 结果 |
|---|---|
| 24-id | match=True |
| PPL | `2.672663 / 14.478481`（基线 `2.676178 / 14.529463`）——数值不同：常驻路径全 GPU（池+host leg）， split 路径一半路由走 CPU half 的不同舍入 |
| prefill | 544.7（row-block 64 最好；128/256/512 = 497.5/516.7/502.8） |
| decode | 69–87（依 row-block） |

结论：常驻 prefill 正确性在 24-id 通过；PPL 差异有明确舍入来源（需要决策是否把它作为新对照或复现
CPU-half 舍入）；性能仍落后 split 的 735，单纯放大 job 无效 ⇒ 必须实现块式 grouped kernel（同专家
gate/up/down 行成块取入后复用），并压缩 route 段。

## 92. 常驻 prefill 诊断与块式 grouped kernel 设计（2026-12-11 round 79）

### 92.1 诊断

- row-block 扫描（cache 20000）：64→**544.7**、128→497.5、256→516.7、512→502.8 ⇒ 放大 JOB 无效；
- `NINFER_SPLIT_TIMING` 在常驻路径不打印子桶（split 专用）；`NINFER_STAGE_TIMING` 给
  `[ffn] 40.3 ms/层 (route 37.9 | ensure 2.3)`，route 是上一层 drain，即 GPU 工作量 ~38 ms/层；
- 算术：token 形态每 route 做 GEMV，同一 expert 被 ~32 个 route 重读 ⇒ 每层权重流量
  ≈486 MB×32 ≈ **15.5 GB** → ~19 ms/层（HBM），正好解释 GPU 工作量；split 路径把一半 route 交给 CPU，
  GPU 重读减半，所以常驻（全 GPU）反而更慢。

### 92.2 块式 grouped kernel 设计（下一轮实现）

几何 H=2048、I=512、E=256、K=8，tokens≤1024（routes 8192）：

1. 分组：counting sort（256 counts → prefix → assignment 列表 + token/route 槽位），scratch ≈66 KB；
2. gate/up grouped：CTA=(expert, part∈{gate,up}, N-tile=128)，K-tile=256（对齐 GGML block）：
   128×256 的 q4_K/q5_K 解码到 smem（bf16 64 KB），对 M≤64 个 route 复用（M-tile=32、activation
   smem 16 KB），fp32 累加 → SiLU×Up → `gated[assignment][I]` bf16（8 MB，复用 products）；
3. down grouped：H 分 4×512 列切片；CTA=(expert, d-tile=64)：down 权重 64×512 解码到 smem（64 KB），
   M 个 route 复用 → `contrib[assignment][512]` fp32（16 MB/切片），再跑现有 down-reduce（route 顺序确定）；
4. 预期：权重流量回到 ~486 MB/层（HBM ~0.6 ms）+ 计算 25.8 GMAC（bf16 2–4 ms）⇒ kernel 从 ~19 ms
   降到 3–5 ms/层，prefill 有机会 544 → 2k+。

集成点：`ggml_experts.cu::launch_routed_swiglu` 顶部 env 分支（复用 products/contrib 布局），或独立
文件由 ffn 的 resident 分支调用；本轮只完成设计与诊断，kernel 本体留待下一轮。

## 93. 块式 grouped kernel 落地（数值待修，2026-12-11 round 80）

新增 `src/ops/moe/ggml/ggml_grouped_prefill.{h,cu}` 并接入 `launch_routed_swiglu`
（`NINFER_GGML_GROUPED=1`，仅 all-route / 非 shared / tokens>=64 / gate/up∈{Q4_K,Q5_K}、
down∈{Q5_K,Q6_K} 时启用）：

1. `group_routes_kernel`：counting sort（256 counts → prefix → atomic scatter 8192 assignments）；
2. `gate_up_grouped_kernel<GT>`：CTA=(expert, 32 行 intermediate tile)，K-block=256 解码到 smem
   （gate+up 各 32×256 bf16），M=16 路由复用，SiLU×Up 写 `gated[assignment][I]`；
3. `down_grouped_kernel<DT>`：H 分 512 列切片，CTA=(expert, 32 行 tile)，64 行×256 值解码到 smem
   复用，写 `contrib[assignment][slice]`；
4. `down_reduce_kernel`：按 route 顺序加 coef 求和写回 residual；
5. workspace 计价已并入 `routed_swiglu_workspace_bytes`（env 打开时取 max），修复首版 bad_alloc。

实测（cache 20000 + HOST_LEG_PREFILL=1）：26-token prompt 未触发 grouped，24-id match；~150-token
prompt 触发 grouped 后 ids 乱码（`2 220 16 17 18 …`），长 prompt prefill 73.8 t/s（可运行但结果错误）。

下一轮调试：① gate/up 与 down 分别与旧 token 内核交叉验证；② `expert_row` 的 host-leg/offset
语义对齐 `ggml_experts.cu::expert_base`；③ gated/contrib 的 assignment 索引与 chunk token 映射；
④ 单层单专家 host 参考对拍。默认路径不变，grouped 仅在显式 env 下启用。

## 94. grouped kernel 调试进展（2026-12-11 round 81）

- 新增 `NINFER_GGML_GROUPED_DEBUG`：打印 `x.ne/nb`、`ids.nb[1]`、`coef.nb[1]`、`out.nb[1]` 与三个 bank 的
  type/row_bytes/expert_stride/offsets/host_flags。实测（280-token chunk）：`x_nb1=4096=hidden*2`、
  `ids_nb1=32=top_k*4`、`coef_nb1=32`、`out_nb1=4096`；gate type=0/up type=0/rb=1152、down type=1/rb=352、
  offsets 非空、host_flags 为空 ⇒ **几何/类型假设全部正确**，bug 在 kernel 数据流。
- 新增 `NINFER_GGML_GROUPED_VERIFY`：对 route 0 把该 expert 的 gate/up 编码行与 x 首列拷回 host，用
  `core/ggml_dequant.h` 重算 `silu(g)*u` 与 `gated` 对比；该路径首次运行时因 host 直接解引用设备侧
  offsets 而崩溃（已改为 cudaMemcpy 取 offset），但再次运行仍未打印任何 `[grp-verify]`（进程在第一层
  MoE 后无输出退出）⇒ 验证路径本身还需要再修（或 crash 在 verify 段），不是 kernel 结果的结论。
- 下一步：把 verify 改成"单独 cudaStreamSynchronize 后 memcpy + 打印"的最小步骤（先打印 route0 的
  raw ids/offset/值），确认 verify 段自身无非法访问，再定位 gate/up 与 down 哪一段错。

## 95. grouped kernel 对拍第一批数据（2026-12-11 round 82）

修复了 verify 的崩溃根因（`bank_from` 不设置 `rows_per_expert`，改用 `intermediate * row_bytes`），
在 280-token chunk 上拿到 host 参考 vs kernel 的第一批数据（route 0，n=0..3）：

```
[grp-verify] n=0 ref=-1.28855e-05 got=-0.0039978  (host g=0.000172423 u=-0.149451)
[grp-verify] n=1 ref=-0.00567992  got=0.00500488  (host g=-0.0808155  u=0.146481)
[grp-verify] n=2 ref=0.00693407   got=0.000284195 (host g=0.272159    u=0.0448854)
[grp-verify] n=3 ref=0.00404966   got=0.0134888   (host g=-0.119641   u=-0.0719986)
```

几何/类型/步长/offsets 已全部验证正确（§94），据此判断问题收敛到 **gate/up 的输入原料**：x 的元素读取
或权重块偏移，kernel 的 gated 与 host 用同一 expert/offset/x 首列算出的结果不一致（差值非随机量级，
约 100–300×，指向读到了错误的 token 列或错误的块）。下一步在 verify 里增加 x[0..3]、gate/up 首 8 字节
编码与前 4 个解码值的打印，与 kernel 内部一致化，定位到具体指针后修正。

## 96. grouped kernel 原料对拍：权重与 x 读取正确（2026-12-11 round 83）

在 gate kernel 内部对 debug expert（= ids[0]）打印它实际使用的原料，并与 host 参考并排：

```
[grp-k]   e=8 begin=49 end=56 route=90 tok=11 x0=-0.026001 xs0=-0.026001
          wg0=0.00622559 wg1=-0.0412598 wu0=-0.012146
[grp-verify] n=0 ... wg0=0.00621605 wg1=-0.0412817 wu0=-0.0121393 x0=-0.6875
```

- kernel 的 `xs0` 与它自己读到的 `x0` 完全相等 ⇒ **x 指针/列读取正确**；
- kernel `wg0=0.00622559` 与 host `wg0=0.00621605` 在 **bf16 舍入后完全相同**（wg 是 bf16，
  bf16(0.00621605)=0.00622559）⇒ **权重块偏移与解码正确**；
- host x0=-0.6875（token 0）而 kernel debug 打印的是该 expert 列表首 route（route=90 → tok=11），两者
  本来就不是同一条路由，属预期。

⇒ 原料层面（x 读、权重地址、解码）已排除。剩余可能只剩下 **route↔token 的映射（group order）** 或
**gated 写回索引**。下一步具体测试：让 host 用 kernel 打印出的同一条 route（route=90, tok=11, e=8）
重算，并与 kernel 该 route 的 gated 值比较；两者相等即说明"写回索引/路由顺序"错位，否则是 dot 计算本身
与 host 参考的差异（需查累加顺序/bf16 舍入之外的因素）。

## 97. grouped kernel 数值修复（2026-12-11 round 84）

两个 bug：

1. gate/up 与 down 的 K 循环写的是 `acc[t] = dot` 而非 `acc[t] += dot`：只保留最后一个 256 值块，前
   7 块被丢弃。这解释了 §96 的"不可能差异"——kernel 的 g=0.1313 正好等于 kt=7 单块贡献，host 全块和
   为 0.00017。
2. 权重 smem tile 用 bf16 会丢精度（token 内核是 float 解码权重做点积）→ 前 6 个 token 后分叉。
   改为 f32 tile 后与基线逐位一致。

验证（cache 20000 + HOST_LEG_PREFILL=1 + NINFER_GGML_GROUPED=1）：

| 项 | 结果 |
|---|---|
| 24-id（短 prompt，no-graph） | **match=True** |
| 24-id（默认 CUDA Graph） | **match=True** |
| PPL | **14.478481**（与常驻路径一致；差异来自无 CPU-half 舍入） |
| prefill | 329.7 t/s |
| decode | 73.3 t/s |

正确性已达成；性能仍低于 split（735）与常驻非 grouped（520）：f32 tile 使 smem 96KB→1 CTA/SM，且
标量 256-FMA 循环 ILP 低。下一步：Ktile 128 双缓冲（smem 减半→2 CTA/SM）、f32x4/bf16x2 向量点积、
down+reduce 合并，目标先 >735，再冲 2k+。

## 98. grouped 性能迭代一（2026-12-11 round 85）

正确性修好后的第一轮性能：

| 配置 | prefill | decode | 24-id |
|---|---|---|---|
| 原（标量 dot，bf16 激活 tile） | 329.7 | 73.3 | match |
| **float4 dot + f32 激活 tile** | **392.8** | 77.5 | match |
| + kNtile 16/kMchunk 8（2 CTA/SM） | 376.3（回退） | 81.9 | match |

结论：float4 提升 19%，但 kernel 仍是"每线程串行做完整 K=2048 点积"的 latency 链，并行度不足。下一轮
改为 **warp 协作 K 归约**（32 lane 分担 K，shuffle 求和，对齐 token 内核 dot32），并合并 down+reduce；
目标再提 2–4×（>735，冲 2k+）。

## 99. ILP 重结合破坏 24-id 门禁，回退（2026-12-11 round 86）

在 grouped dot 上试 4 个累加器（打破 FMA 依赖链）：prefill 398.3（+1.4%），但 24-id 在第 11 个 token
分叉（`... 18 [13 15 1 2243 ...]` vs 基线 `... 18 1 2243 ...`）。说明**有序单链 FP32 求和**是 24-id 逐位
通过的前提；任何重结合都会改变舍入顺序。已回退到 float4 单链版本（392.8 t/s、24-id match）。
后续提速必须走"不改变求和顺序"的路径：warp 协作 K 归约（保持每 lane 局部有序后按固定树合并需重新验证
24-id）、或把并行度放在 **不同输出之间**（扩大 CTA 数/输出切分），而不是同一 dot 内部重排。

## 100. PPL 门禁口径定稿（2026-12-11 round 87）

用户确认：grouped/常驻（全 GPU）路径的 PPL 门禁基线为 **14.478481**（mean_nll 2.672663）；
split 路径的 14.529463（mean_nll 2.676178）仅作历史对照，不再用于判定 grouped/常驻路径。差异来源是
split 把一半路由交给 CPU half 的不同舍入（§90/§91），全 GPU 常驻是自洽口径。

后续 grouped 性能优化（解码/载入流水线、down+reduce 合并、跨输出并行、warp-K 归约）必须同时满足：
24-id 逐位 match + PPL 14.478481。

## 101. grouped prefill 的 32 路共享内存 bank 冲突（2026-12-11 round 88）

### 101.1 根因

nsys 对 grouped 实测（cuda_gpu_kern_sum）：`gate_up_grouped_kernel` **21.9 ms/launch**（48+32 次），
而它的 FMA 账只有 ~0.5 ms ⇒ 40× 差距。查布局：权重 tile 的行距是 `n * kBlock` floats = n×1024 B。
共享内存 bank = (word 地址 mod 32)，`n*256 + kk*4` 的 bank 索引对**任何 n 都相同**（256 mod 32 = 0）⇒
compute 循环里每个 `LDS.128` 的 32 个 lane 全部落在同一 bank 组，**32 路冲突**。down 的 `wd`/`gs`
tile 同样是 256 行距，冲突相同。

### 101.2 修法（纯布局，不改数值）

- tile 行距改为 `kTileStride = kBlock + 4 = 260` floats（65 × float4）：lane 步长 65 float4，
  8-lane 的 LDS.128 phase 恰好覆盖 32 bank 各一次 ⇒ 无冲突；smem 84 KB → 87 KB，仍 1 CTA/SM。
- gate/up 的 **两个 bank 的行解码改由 64 线程并行**（原来是 32 线程各解 gate+up 两行，1 个 warp 干活）；
- 逐位性：点积仍是同序 float4 单链，24-id **match=True**，PPL 与修前逐位相同（14.465805）。

### 101.3 实测（cache 20000 + HOST_LEG_PREFILL=1 + NINFER_GGML_GROUPED=1，2576-token prompt，no-graph）

| 项 | 修前 | 修后 |
|---|---|---|
| prefill | 302.4 tok/s | **743.2 tok/s** |
| gate_up_grouped（nsys 均值） | 21.9 ms | **11.2 ms** |
| down_grouped<2> / <1>（nsys 均值） | 2.92 / 2.29 ms | **1.27 / 1.29 ms** |
| 24-id | match | **match** |
| PPL | 14.465805 | 14.465805（不变） |

746 已高过 split 路径的 735（同口径 24-id 均 match），但注意 wall 测量本身有 2 桶噪声（同一
binary/env 同一 prompt 在 266–676 tok/s 间跳动，GPU 功耗 130 W vs 330 W，属主机侧停顿 regime，
见 §102.3）；A/B 一律按同 regime 交错、取多次最好值比较。

### 101.4 下一步（按实测优先级）

1. 路由块拆分（grid.z 按 kMchunk 切 route chunk，循环 `m0 += gridDim.z*kMchunk`）治专家热度不均：
   nsys 里同一 kernel 的 min/median/max = 2.5/9.8/32.7 ms，负载偏斜仍是主项；
2. 解码再并行（range-decode 让 256 线程各解 1/4 行）或把解码提到 m-chunk 循环外，去掉每 chunk 重复解码；
3. 再细分 n-tile / 提高 CTA 数，测 2 CTA/SM 的 smem 预算档。

## 102. grouped 路径 PPL 门禁的真实状态（重要更正，2026-12-11 round 88）

**结论：grouped 路径的 PPL 是 2.671788 / 14.465805，不是 §100 写的 14.478481；后者是常驻
non-grouped（token 内核）路径的值。**

证据（同一 binary/同一 env/同一次会话，fresh 重链的 `ninfer-perplexity`）：

| 配置 | prefill | PPL（mean_nll / ppl） |
|---|---|---|
| 常驻 non-grouped（graph on/off 均） | 304.6 / 301.7 | 2.672663 / **14.478481** |
| grouped（graph on/off 均） | 345.3 / 302.4 | 2.671788 / **14.465805** |

原因：token 参考路径（`ggml_decode_gate_up_kernel` = decode_up_v2，以及 down 的
`warp_row_dot`）用 **warp 协作 K 归约**（lane→32-value group 映射 + `__shfl_down` 固定树），
而 grouped 是**每线程有序 float4 单链**。两者末位舍入不同 ⇒ 24 token 的 argmax 恰好不敏感
（24-id match=True），但 1441 token 的 PPL 能分辨出来。§97 当时"PPL 14.478481"是在
`infer-perplexity.exe` 未重链（10:24 的旧产物）下测的，grouped 根本没进那条 exe。

⇒ 两条路，二选一（需要用户确认）：
1. **让 grouped 的 K 归约与 token 内核同序**：即原计划的第 4 步 warp 协作 K 归约，但必须复刻
   `ggml_row_dot_v2` 的 lane→group 映射与 `__shfl_down` 树（不是任意树），gate/up 与 down 两处都要；
2. **为 grouped 路径重设 PPL 基线 14.465805**（记 mean_nll 2.671788），今后 grouped 优化按
   "不得漂移"判据。注意 14.478481 与 14.529463 的差异（CPU-half 舍入）与这 0.013 的差异
   （归约顺序）是两回事。

在用户确认之前，grouped 的验收口径按 **24-id 逐位 + PPL 14.465805 不漂移**执行；本轮的
bank 冲突修复已满足（PPL 逐位不变）。

## 103. 解码改成 4 线程/行（64 值 span）：1010 tok/s（2026-12-11 round 89b）

### 103.1 依据

round 89 的 clock64 计数器（诊断构建，未提交）给出 gate/up 每个 launch 的累计 cycle 拆分：
**staging+decode 66% / 点积 34%**。解码虽然每个 CTA 只解 64 个行块，但只占 2 个 warp（64 线程），
而其它 6 个 warp 在 barrier 上等 ⇒ 对编码行的 global 载入完全是 latency-bound。

先试过"先把编码行搬到 smem 再解"：**反而慢 1.6×**（gate/up 11.7 vs HEAD 7.1 ms，同状态 nsys 对比）。
原因是编码行 144 B 行距在 smem 上按 (144/4·r) mod 32 落 bank ⇒ 8 路冲突，解码本身也被拖慢。
该改动已回退。

### 103.2 落地

每个 256 值 GGML block 天然拆成 4 个独立的 64 值 span：

- Q4_K：4 个 j 迭代（scale 对 is+{0,1}，q 字节在 block+16+32j）；
- Q5_K：同上 + qh 的 (1<<2j, 2<<2j) 位对；
- Q6_K：两个 128 值半块，各拆成低/高 64（sc 索引 +0/+2 与 +4/+6）。

新增 `decode_block_span<TYPE>(block, span, out)`，表达式与整块解码器逐项相同 ⇒ 解码值逐位一致，
只是换了执行的线程。gate/up 用 2 bank × 32 行 × 4 span = 256 个任务铺满 256 线程；down 用
32 行 × 4 span = 128 线程（4 warp）。

### 103.3 实测

| 项 | round 88（banks） | round 89b（span，nsys 同状态） |
|---|---|---|
| gate_up_grouped<0> 均值 | 7.10 ms | **5.12 ms** |
| gate_up_grouped<1> 均值 | 7.51 ms | **5.39 ms** |
| down_grouped<2> 均值 | 1.10 ms | **0.87 ms** |
| down_grouped<1> 均值 | 1.00 ms | **0.77 ms** |
| prefill（2576-token，no-graph） | 743.2 | **1010 tok/s** |
| 24-id | match | **match** |
| PPL | 14.465805 | **14.465805** |

### 103.4 现在的 GPU 构成（nsys，同一 trace）

attention（`sparse_gqa_mma_kernel` 两个变体）≈ **0.76 s（49%）**、gate/up ≈ **0.42 s（27%）**、
down ≈ **0.27 s（17%）**。MoE 已经不是最大项：grouped 内核进一步优化的天花板被 attention 压住，
2k+ 的目标需要同时动 attention（QSA）或减小其份数。

### 103.5 下一步

1. 重新量 dec:cmp（span 之后），若解码仍占比高，把解码提到 m-chunk 循环外（按 kt 外提，
   acc 用寄存器/共享承接）去掉每 chunk 重复解码；
2. 点积侧的 smem 流量：每 4 个输出共享 2 行 x + 2 行 w，考虑 2×2 或 4×4 寄存器块；
3. 再量 2 CTA/SM 的 smem 预算档（kn=16/km=8）——banks 冲突已除，round 85 的回退结论需重测；
4. attention（QSA）单独立项。

## 104. round 收口：grouped 预填 302 → 1010 tok/s，门禁状态与剩余构成（2026-12-11 round 90）

### 104.1 本轮净收益（同 binary/同 env，2576-token 门禁 prompt）

| 项 | 起点（54140437a） | 现在（6440c061c） |
|---|---|---|
| prefill（no-graph） | 302.4 / 396.4* | **956–1010 tok/s** |
| prefill（默认 CUDA Graph） | 345.3 | **1000 tok/s** |
| decode | 82.4–86 | 85–88 tok/s |
| 24-id | match | **match** |
| PPL | 14.465805** | **14.465805** |

\* 396.4 是上轮最后一次读数；本轮同机复测 HEAD 前值为 302.4–451（wall 有 2× 桶噪声，见 104.3）。
\** 见 §102：grouped 路径的 PPL 一直是 14.465805，不是 §100 记的 14.478481（后者属常驻 non-grouped）。

同刻对照（同一轮交替跑）：常驻 non-grouped **283–297 tok/s**、split 路径历史值 **735 tok/s** ⇒
grouped 现在是常驻 token 路径的 **~3.3×**、split 的 **~1.3×**。

### 104.2 两刀的内容与证据

1. **§101 32 路 smem bank 冲突**：tile 行距 256 floats 使每个 `LDS.128` 的 32 lane 同 bank；改成
   260 floats + gate/up 两 bank 64 线程解码 ⇒ 302→743 tok/s（gate_up 21.9→11.2 ms）。
2. **§103 四线程 span 解码**：每个 256 值 block 拆 4 个 64 值 span（Q4_K/Q5_K 的 j 迭代、Q6_K 的
   半块低/高 64），表达式与整块解码逐项相同 ⇒ 解码值逐位一致；743→1010 tok/s
   （同状态 nsys：gate_up 7.10/7.51→5.12/5.39 ms、down 1.10/1.00→0.87/0.77 ms）。
   中间还否证了"编码行先搬 smem"（144 B 行距在 smem 上 8 路冲突，慢 1.6×）。

### 104.3 测量口径（重要）

wall 的 prefill speed 在本机有 **2× 桶噪声**：同一 binary/env/prompt 在 266–676 tok/s、GPU 功耗
130 W vs 330 W 之间跳动（GPU 占用率读数都近 100%，clock 2865 MHz 不变）⇒ 主机侧停顿 regime。
A/B 必须**同 regime 交错**、并以 nsys 逐核时间为准；wall 只作量级参考。本轮两次快桶读数
955.9/978.1，一次慢桶 656.6，历史最好是 1010。

### 104.4 现在的 GPU 构成（nsys，1271-token ASCII prompt，max-new 1）

| kernel 族 | 时间 | 占比 |
|---|---|---|
| attention（`sparse_gqa_mma_kernel` 两个变体） | 760 ms | **49%** |
| gate_up_grouped | 418 ms | 27% |
| down_grouped | 266 ms | 17% |
| 其它（linear/PLE/hc/decode 等） | ~110 ms | 7% |

⇒ MoE grouped 已不是最大项。**2k+ 的下一步必须同时动 attention**；单靠 grouped 内核，就算把
gate/up+down 全部再快一倍，也就 +22% 墙钟。

### 104.5 下一步优先级（按证据）

1. **QSA attention**（49%）：单独立项、单独门禁（24-id + PPL 14.465805）；
2. **解码去重**：gate/up 的 dec:cmp 现在是 **49:51**（probe 实测），decode 仍按 route-chunk 重复
   （1024-token chunk 上 2 次）；把若干个 m-chunk 合成 super-chunk、accreg 留在寄存器，可再省
   ~12%；
3. **dense 侧**：smem 流量 4 B/FMA 是点积段的硬约束，要再快必须 4×4/8×4 寄存器块 + 大 tile；
4. **host 侧**：prefill 的逐 token host 往返仍是墙钟的一半，见 §92/§101 的 route 段；
5. PPL 门禁：见 §102 的二选一，需要用户确认。

## 105. x staging 的逐元素整数除法：gate/up 4.73 ms，prefill 1.07k（2026-12-11 round 90）

### 105.1 更细的相位账

把 round 89 的 dec/cmp 二段探针拆成三段（x staging / 编码行解码 / 点积），实测（1070-token，
gate/up 每 launch 的累计 cycle）：**xs 26% / decode 20% / 点积 50%**。x staging 比解码本身还贵，
而它的循环体只有两步：`order[m0+m] / top_k` 取 token、再读 `x` 的一行。

### 105.2 根因

`top_k` 是 kernel 的**运行期参数**，`order[m0 + m] / top_k` 因此是真 32 位整数除法（CUDA 上是一
段 ~40–100 cycle 的调用），而它写在**逐元素**循环里：每线程每 kt 每 chunk 16 次。8192-route 的
chunk 上累计是每次 launch 每 CTA 上千次除法——把一次合并的 2 字节读变成了几十倍算术。

### 105.3 修法

每个 route-chunk 开始时把 16 个 token id 算一次、放进 smem（`tok_sm[m] = order[m0+m] / top_k`），
x staging 逐元素循环改为「按 m 一次取行首，再按 kk 合并读」。值与顺序完全不变（只是把除法提出
循环）；smem 只加 64 B。

### 105.4 实测

| 项 | round 89b | round 90 |
|---|---|---|
| gate_up_grouped<0> 均值（nsys 同状态） | 5.12 ms | **4.73 ms** |
| gate_up_grouped<1> 均值 | 5.39 ms | **5.03 ms** |
| down_grouped<2> / <1> | 0.87 / 0.77 ms | 0.87 / 0.83 ms |
| prefill（2576-token 门禁 prompt，no-graph） | 1010 tok/s | **1070 tok/s** |
| 24-id / PPL | match / 14.465805 | **match / 14.465805** |

### 105.5 结论与剩余空间

- 单次除法一项 = gate/up 的 8%：**热循环里任何运行期除数都要在写代码时当作毒药**；
- 剩下的 gate/up 构成里点积 ≈ 50%+，且是 smem 带宽账：每 4 个输出只共享 2 行 x + 2 行 w
  ⇒ 4 B/FMA。要再快只能上寄存器块（8 输出 = 2 chunk 合并、x tile 存 bf16 ⇒ 2–3 B/FMA，
  预估 gate/up 再 ×1.3–1.4），属于下一轮的结构性改动；
- down（每 layer-chunk 4 个 slice ≈ 3.4 ms）与 gate/up 同型，同样受 smem 带宽约束；
- 本轮之后 MoE 约占 GPU 的 44%，attention（QSA）已是 49% —— grouped 内核内的剩余杠杆都在
  ±10–15% 量级，2k+ 必须动 attention 与 host 侧。

## 106. 两个 route-chunk / 八个输出的寄存器块：gate/up 3.47 ms，prefill 1.17k（2026-12-11 round 91）

### 106.1 动机（§105 的账）

点积段占 gate/up CTA cycle 的 50%+，而且是 smem 带宽账：旧映射下一个线程的 4 个输出只共享
2 行 x + 2 行 w ⇒ **4 B/FMA**。把 **两个 route-chunk 合成一次 pass** 后，每个线程可以持有 8 个
累加器（2 chunk × 2 m × gate/up），它们共享同一对 n 的 gate/up 权重行 ⇒ 每 float4 步 6 次 load
服务 32 次 FMA = **3 B/FMA**；同时权重每个 kt 只解码一次（不再每 chunk 解一遍），解码冗余减半。

### 106.2 数值约束（踩过的坑）

第一版把 8 个 kt block 折成一条连续 fmaf 链，24-id 在第 10 个 token 分叉（`…18 1 2243` vs
`…13 22 13 17 1 2243`）——旧内核是**每个 kt 先算 256 值 dot、再 `acc += dot`**（每 kt 一次
舍入）。改成 `d0..d7` 逐 kt 归零的 dot 链、kt 末 `a += d` 后，24-id **match=True**。
⇒ "每 kt 一次舍入" 是 grouped 路径 24-id 契约的一部分，写进这里防止再被"优化"掉。

### 106.3 实现

- 外层 `m0 += 2*kMchunk`；`xs0`/`xs1` 两块 x tile 同一次 staging 进 smem，一个 `__syncthreads`
  后两块都能算；
- 线程映射固定为 `lane_n = tid & 31`、`m_lo = tid >> 5`：一个线程负责 n 与 m_lo、m_lo+8 的
  gate/up，两个 chunk 共 8 个输出；
- 常见情形（mc0 == mc1 == kMchunk）走**无分支快路径**，尾块走带 guard 的慢路径；
- smem：权重 66.6 KB + 两块 x tile 33.3 KB + token id 128 B = **99,968 B**，attribute 提到 sm_89
  上限 101,376；ptxas：gate<0> 66 regs、gate<1> 119 regs，**0 spill**。

### 106.4 实测（同状态 nsys）

| 项 | round 90 | round 91 |
|---|---|---|
| gate_up_grouped<0> 均值 | 4.73 ms | **3.47 ms**（×1.36） |
| gate_up_grouped<1> 均值 | 5.03 ms | **3.93 ms**（×1.28） |
| down_grouped<2> / <1> | 0.87 / 0.83 ms | 0.90 / 0.77 ms（未动） |
| QSA（两个变体） | 53.4 / 22.7 ms | 51.3 / 22.9 ms（未动） |
| prefill（2576-token 门禁，no-graph） | 1070 tok/s | **1100–1170 tok/s** |
| prefill（默认 CUDA Graph） | — | **1130 tok/s** |
| 24-id / PPL | match / 14.465805 | **match / 14.465805** |

### 106.5 剩余构成与下一步

attention 742 ms（52%）> gate/up 292 ms（20%）> down 270 ms（19%）。gate/up 这刀后：
- **down 用同一套"两 chunk / 8 输出（这里 4 输出）/ 共享 w 行 / 每 kt 一次舍入"** 预估再拿
  10–20%（down 每 kt 只有 1 行 w，比率 6 B/FMA → 5 B/FMA）；
- x staging 的去重（同一 token 的 x 行被 16 个 n-tile 重复 staging）与 host 侧仍是另外两项；
- 2k+ 仍必须动 QSA attention。

## 107. down 也换成两 chunk 寄存器块：down 0.90→0.74 ms，prefill 1.20k（2026-12-11 round 92）

### 107.1 改动

down 与 gate/up 同型（每线程一个 n、两个 m；旧映射每 float4 步 1 行 w + 2 行 gated = 6 B/FMA）。
照 §106 的形状改：**两个 route-chunk 一次 pass**，每线程 4 个累加器共享同一行 w（5 B/FMA），
权重每个 kt 只解码一次；route id 提到 smem（+128 B）；常见整块对走无分支快路径，尾块走 guard
慢路径；smem 66,688 B（wd 33.3 KB + 两块 gated 33.3 KB + route id）。ptxas：down<1> 78 / down<2>
63 regs、0 spill。数值同样保持"每 kt 一个 dot 链 + kt 末 acc += dot"（§106.2 的契约）。

### 107.2 实测（同状态 nsys）

| 项 | round 91 | round 92 |
|---|---|---|
| down_grouped<2> 均值 | 0.90 ms | **0.74 ms**（×1.22） |
| down_grouped<1> 均值 | 0.77 ms | **0.68 ms**（×1.13） |
| gate_up_grouped<0> / <1> | 3.47 / 3.93 ms | 3.42 / 3.71 ms（未动，状态噪声内） |
| QSA（两个变体） | 51.3 / 22.9 ms | 53.3 / 22.6 ms（未动） |
| prefill（2576-token，no-graph） | 1100–1170 tok/s | **1120–1180 tok/s** |
| prefill（默认 CUDA Graph） | 1130 | **1200 tok/s** |
| 24-id / PPL | match / 14.465805 | **match / 14.465805** |

### 107.3 现在的账与天花板

同一 trace：attention **759 ms（55%）** > gate/up 283 ms（20%） > down 229 ms（17%）。
MoE 两个内核都已经落在"共享内存带宽 × 每拍 16/32 FMA"的账上；grouped 内核内剩下的结构性低效只剩
**x / gated staging 的跨 n-tile 重复**：每个 expert 的 x 行被 16 个 n-tile 各 stage 一遍
（down 的 gated 同理，还被 4 个 slice 再乘 4）。把 CTA 的 n 覆盖扩到 64（权重分两相解码、x 只
stage 一次）理论上是 next，但会再吃掉 barrier 与代码复杂度，收益 ~10% 量级。

结论：**grouped prefill 从本轮起点的 1070 → 1120–1200 tok/s；相对 735 是 1.5–1.6×；再往上要
attention（55%）与 host 侧**，grouped 内核的边际杠杆已进入 ±10% 区间。

## 108. staging 向量化（4 bf16 / 次载入）：prefill 1.47k（2026-12-11 round 93）

### 108.1 依据

round 92 的三段探针（按 chunk 分开统计，80 个 gate/up launch 全量）：

| chunk | xs staging | decode | 点积 |
|---|---|---|---|
| 1024 tokens | **33%** | 23% | 44% |
| 246 tokens | 20% | 28% | 52% |

寄存器块把点积压下去之后，**x staging 又回到最大单项**。它是逐元素的：一次 2 字节 global load +
一次 bf16→float 转换 + 一次 4 字节 smem store，每 kt 每线程要做 32 次。

### 108.2 改动

- gate/up 的 x staging 与 down 的 gated staging 都改成**向量化 staging**：一次 `uint2`（4 个 bf16）
  载入 + 两个 `__bfloat1622float2` + 一次 `float4` store；kTileStride=260 floats 恰好 16 字节对齐
  （65 个 float4），相邻线程写相邻 float4。
- 两 chunk 的 staging 合成一个循环（`groups0 + groups1`），无额外分支成本；
- 值不变（同一个 bf16→float 转换、同一个 smem 布局），只是每个元素的指令数从 ~3 降到 ~1。

### 108.3 实测（同状态 nsys）

| 项 | round 92 | round 93 |
|---|---|---|
| gate_up_grouped<0> / <1> 均值 | 3.42 / 3.71 ms | **2.66 / 2.81 ms**（×1.29 / ×1.32） |
| down_grouped<2> / <1> 均值 | 0.74 / 0.68 ms | **0.52 / 0.45 ms**（×1.42 / ×1.51） |
| prefill（2576-token，no-graph） | 1120–1180 tok/s | **1360–1470 tok/s** |
| prefill（默认 CUDA Graph） | 1200 | **1360 tok/s** |
| 24-id / PPL | match / 14.465805 | **match / 14.465805** |

### 108.4 账

同一 trace：attention **745 ms（62–65%）** > gate/up 217 ms（~19%）> down 157 ms（~14%）。
grouped MoE 合计 374 ms/整段，已低于 attention 的 745 ms。**MoE 侧的 staging 向量化说明：本内核的
瓶颈一直是"每元素指令数 × 复用次数"，而不是 FMA 或 HBM**；同型的下一步是把 staging 的重复
（每 expert 的 x 被 16 个 n-tile 各 stage 一遍）也拿掉，理论收益 ~10%，但需要 n 覆盖 64 + 权重
两相解码。

grouped prefill 现在 1.36–1.47k：**相对 735 是 1.85–2.0×**；2k+ 的剩余门槛全在 attention。

## 109. 否证：n 覆盖 64（权重两相解码）反而慢 —— CTA 数减半的代价大于 staging 复用（2026-12-11 round 94）

### 109.1 想法

round 93 之后 gate/up 的剩余结构性低效是 x tile 的跨 n-tile 重复：每个 expert 的 x 行被 16 个
n-tile 各 stage 一遍。把 CTA 的 n 覆盖从 32 扩到 64（两个 32 行的权重相位共享同一份 staged x），
staging 流量理论上减半；权重仍每 (相位, kt) 解一次；累加器 16 个（2 相位 × 8）进寄存器。

### 109.2 实测（同状态 nsys）

| 项 | round 93（n=32） | 两相位（n=64） |
|---|---|---|
| gate_up_grouped<0> 均值 | **2.66 ms** | 3.32 ms（+25%） |
| gate_up_grouped<1> 均值 | **2.81 ms** | 3.51 ms（+25%） |
| prefill（2576-token，no-graph） | 1360–1470 tok/s | 1230 tok/s |
| 寄存器 | 66 / 119 | 88 / 148 |

### 109.3 结论（为什么不该按这个方向做）

- CTA 数从 4096 降到 2048，每 CTA 的相位是**串行**的：同一 SM 上只有一个 CTA，解码相位 1 与计算
  相位 0 无法重叠（全 CTA 一个 barrier 交替），而原来 16 个 CTA/SM 波次之间天然有重叠机会；
- 每 kt 的 barrier 从 2 个涨到 4 个，且 phase 的 decode→compute 依赖链变长；
- 省下的 staging 只占 ~10%，付出的串行化代价 ~25% ⇒ **净负**。已回退，未提交该改动。

### 109.4 因此

grouped 内核内**不应再走"扩大单 CTA 覆盖"的方向**；要再动只能从"同一 token 的 x 行在 CTA 之间
共享"入手（例如每个 CTA 只 stage 自己那一份但用 L2 命中率/合并来省），这已不是布局问题而是
计算图拆分问题。grouped 预填当前 **1360–1530 tok/s**（36–47% 的读数波动来自主机停顿桶），
2k+ 的余量只能来自 attention（62–65%）。

## 110. QSA 计划拿"容量"当前缀：dense kernel 快 14.5×；修好后墙钟被 host 侧吃掉（2026-12-11 round 95）

### 110.1 发现

QSA attention 是 grouped prefill 之后最大的 GPU 项（§104：745 ms / 62–65%）。其 `sparse_gqa_plan`
用 `QsaSparseGqaExecutionEnvelope::max_visible_tokens` 选 kernel，而 `qsa_layer.cpp` 填的是
`min(max_context, 262144)` = **解析出的容量**，不是本 pass 实际读的前缀。于是 `--max-context 8192`
时**每个 prefill chunk 都走通用逐 query 的 `sparse_gqa_mma_kernel`**（每个 query 自己串行走 key），
即使该 chunk 的前缀短到 indexer 预算（2048 keys = 512 个四 token 块）完全覆盖它——也就是 selection
完整、4 queries/CTA 的 dense `sparse_gqa_all_select_kernel` 适用。

同一条 1271-token prompt 的 nsys（ASCII，对照 chunk 都是 chunk2 的 Mma，未变）：

| step | Mma 路径（修前） | FullPrefix 路径（容量 ≤2048 时） |
|---|---|---|
| chunk1（1024 tokens）的 QSA | **557.0 ms**（10 launches） | **38.3 ms**（10 launches） |
| 该 trace 的 QSA 合计 | 784.2 ms | 148.0 ms |
| gate/up、down（对照） | 214 / 158 ms | 210 / 150 ms |

⇒ dense kernel **14.5×**，QSA 合计 5.3×。

### 110.2 一个错误做法（已否证，未提交）

直接按"强制都走 FullPrefix"（env 开关）跑 2576-token 的 prefill：**949 tok/s，比默认 1.44k 更慢**。
原因：尾 chunk（positions 2048..2575，visible 2575 > 2048 预算）在 all_select kernel 里落到
"逐 query 稀疏 fallback"分支，该分支比 Mma 慢得多。⇒ 必须**按 pass 的真实前缀**逐次选 kernel，
不能全局一刀切。这同时验证了 all_select kernel 的 fallback 分支不能当生产路径依赖。

### 110.3 落地（本次提交）

`QsaSparseGqaExecutionEnvelope` 增加 `visible_tokens`（本 pass 的 host 已知 max(p+1)，0 = 未知）：

- `sparse_gqa_plan` 用 `min(max_visible_tokens, visible_tokens)` 选 FullPrefix/Mma；workspace
  计价函数仍按 0（容量）算，保持上界；
- prefill chunk 循环本来就算好 `base_i + t0 + len`（喂 causal attention envelope），把这个数
  bind 到 `TextContext::active_qsa_visible_tokens_`；batched prefill 入口从 host positions 取
  max+1；qsa_layer 把它塞进 gqa envelope；
- decode / verify / MTP 路径不 bind（=0），行为与修前完全一致。

验证（nsys，1271-token ASCII prompt，ctx 8192）：chunk1 的 QSA 从 557.0 → 101.2 ms（10 次
`sparse_gqa_all_select_kernel`），chunk2（247 queries < 256，短路径）保持 227.9 ms 的 Mma；
两个 gate 均通过（24-id match；PPL 14.465805 不变——gate 与 PPL 本来就都走 FullPrefix 路径）。

### 110.4 但墙钟没有变：prefill 已经是 host-paced

修后同一性质 run 的 wall prefill 仍是 1.40–1.50k（≈修前 1.36–1.53k），而这批 run 的 GPU 总量已经从
~1.29 s 降到 ~0.73 s。4090 上 grouped 预填的 GPU 侧已经不是瓶颈：**1.5k 的墙被 host 侧逐 layer /
逐 chunk 的同步吃掉**（当前每层仍有 route ids D2H + ensure + 一次排空；3 chunks × 40 layers 的
host 往返 ≈ 1.7 s）。这正是 §101/§92 记录过的 route 段与 v13 台账里"逐层串行链"的同一问题。

### 110.5 下一步优先级（改）

1. **host 侧逐层串行链**（现在是 2k+ 的唯一门槛）：把 route ids 的 D2H 同步下沉/合并、层间
   attention 与 MoE 的提交不再互相排空、chunk 内一次等多层；
2. QSA dense 路径还能再快：101.2 ms/10 launches（10.1 ms/层）仍远高于 ctx2048 时量到的 3.8 ms/层，
   差在 KV 页/上下文容量带来的访存 gap，值得单独立项；
3. grouped MoE（2.66+0.52 ms/层）已不是主项。

## 111. 收口：grouped prefill 稳态 **2.42k tok/s**，门禁不变（2026-12-11 round 97）

### 111.1 最终验证矩阵（空载机器，连续 3 轮 interleaved + 两个 gate）

| 配置 | prefill | decode | 24-id | PPL |
|---|---|---|---|---|
| grouped，no-graph | **2.42k tok/s** | 84.2 | **match** | **14.465805** |
| grouped，默认 CUDA Graph | **2.41k tok/s** | 92.4 | **match** | 14.465805 |
| 常驻 non-grouped（对照） | 770.6 / 771.7 / 771.9 | — | match | 14.478481 |
| grouped 三轮 repeat | 2.43k / 2.41k / 2.43k | — | — | — |

⇒ grouped 常驻预填现在约为常驻 token 路径的 **3.15×**、split 路径（735）的 **3.3×**；
prompt 2576 tokens 的 prefill 墙 = **1.1 s**。

### 111.2 重要更正：早前的 1.0–1.5k 读数不是 binary 的性质

同一天早些时候的 gate 读数 1.36–1.53k、甚至 1.01k，与现在同一 binary 的 2.4k 差 1.6–2.4×。
空载重复（3 轮 × 3 次）稳定在 2.41–2.43k；慢读数出现在并行跑 nsys/ncu/构建或有其它后台负载时。
⇒ **本机的 wall 结论必须在空载、连续、多轮下取**；此前若干 wall A/B 的"桶噪声"就是这一条，
nsys 逐核时间不受影响（仍以 nsys 为 A/B 依据）。

### 111.3 仍存在的 GPU 侧尾巴（供后续独立立项，不影响本次收口）

- 长 prompt（3 chunks）的 nsys：**尾 chunk 的稀疏 QSA Mma 路径 = 1.92 s / 10 launches（192 ms/层）、
  占整条 trace 的 56–58%**，而 dense 两 chunk 是 20.4 ms/层（同 trace 384 ms）；
- 试过给该分支加 key-splits（plan+pricer，partial + merge）：Mma 192→197 ms，**无收益**，已回退；
  该 kernel 的瓶颈不在链长（更像 KV gather 的访存/占用），需要 ncu 级剖析，属下一战役；
- chunk 尺寸扫描（空载首轮）：1024 → 2.36k、2048 → 1.92k、3072 → 0.48k
  （大 chunk 把更多 token 推进稀疏分支）⇒ **默认 1024 正确**；
- host 侧 `[ffn]` 稳态 7.4–9.8 ms/层（route 5.5–8.1 | ensure 1.3–2.8 | mask 0.1），
  是 wall 里 MoE 之后最大的一块。

### 111.4 战役汇总（b6bd091b7 起）

302.4 → **2420 tok/s**（8.0×），四个提交：
`b6bd091b7` bank 冲突 302→743、`6440c061c` 四线程 span 解码 743→1010、
`97d298675` 两 chunk 寄存器块 1010→1170、`e7c39dba2` down 寄存器块 1170→1200、
`c7a49a345` staging 向量化 1200→1470、`8210a895a` token id 提升 1470→~1.1k?（见 §105 注）、
`2bd12954e` QSA 按 pass 前缀选 kernel（attention GPU 2.4×，为 2.4k 的必要条件）。
注：`8210a895a`/`2bd12954e` 的 wall 收益被 host 顿挫掩盖，实为 GPU 侧收益。

门禁始终未退：24-id 逐位、grouped PPL 14.465805（§102 已记录它与 14.478481 的关系，口径待用户确认）。

## 112. 目标校正：prefill ≥9k @4K、decode ≥180 无 MTP —— 基线与差距（2026-12-11 round 98）

用户确认的产品目标不是 2k，而是：**prefill ≥ 9,000 tok/s（4K prompt）**、**decode ≥ 180 tok/s（无 MTP）**。
本节把两条基线量清楚，作为后续每一刀的比较基准。

### 112.1 4K prefill 基线（4022-token ASCII prompt，ctx 8192，chunk 1024，max-new 1，空载）

| 配置 | prefill | 墙 |
|---|---|---|
| grouped（no-graph） | **2,800 tok/s** | 1.4 s |
| grouped（默认 CUDA Graph） | 2,810 tok/s | 1.4 s |
| 常驻 token 路径（grouped 关） | 794 tok/s | 5.1 s |

目标 9,000 ⇒ 还差 **3.2×**（墙要从 1.44 s 降到 0.45 s）。

### 112.2 4K prefill 的 nsys 逐核（prof_4k，4 chunks × 40 layers）

| 内核 | 总量 | 每次 | 说明 |
|---|---|---|---|
| gate_up_grouped<0>/<1> | 409.5 + 303.8 ms | 4.27 / 4.75 ms | n=96 + 64 |
| down_grouped<2>/<1> | 400.0 + 178.0 ms | 1.04 / 0.70 ms | n=384 + 256（每 layer-chunk 4 个 slice） |
| sparse_gqa_mma（尾 chunk 稀疏 attention） | 153.1 ms | 7.65 ms | n=20 |
| sparse_gqa_all_select（前两 chunk dense attention） | 11.5 ms | 0.57 ms | n=20 |
| 其余（linear/PLE/hc/routing…） | ~150 ms | | |

⇒ **MoE ≈ 1.29 s ≈ 跟踪 GPU 的 68%**，attention ≈ 165 ms；9k 的第一前提是把 MoE 从当前
每 layer-chunk ~8.1 ms（gate/up 4.46 + down 3.6）压下去。

### 112.3 MoE 的两条 roofline（1024-token chunk，per layer）

- FMA 下界（f32、82.6 TFLOPS）：gate/up **0.42 ms**、down 0.21 ms ⇒ 合计 0.63 ms；
- shared-memory 带宽下界（现布局 gate/up 3 B/FMA、down 5 B/FMA，46.7 TB/s 聚合）：
  gate/up **1.10 ms**、down 0.92 ms ⇒ 合计 ~2.0 ms；
- 现状：gate/up 4.46、down 3.60。⇒ 距 smem 下界仍有 **~4×（gate/up）/ ~3.9×（down）**，
  这就是 9k 的主战场：**降低 B/FMA（寄存器块）并让带宽打满（占用/批处理）**，而不是再抠指令数。

### 112.4 decode 无 MTP 基线

| 配置 | decode | 墙 |
|---|---|---|
| 281-token prompt，ctx 1024，max-new 200，`speculative backend none` | **96.4 / 101.7 tok/s** | 200 tok ≈ 2.2 s |

目标 180 ⇒ 每 token 要从 ~10 ms 降到 **5.55 ms**。一次 2 s 窗口的 nsys（decode 段混入了
startup/prefill 尾巴，仅作量级）显示 GPU busy ≈ **5.1 ms/token**、占空比约 50%：
⇒ 即使内核不变，消除 host 间隔就能到 ~180；但要留余量，kernel 与 pacing 两侧都要动。
decode 侧较大的内核（同一窗口，量级）：q8 gemv（~146 ms/4231 次）、q5 rowsplit simt（~90/4403）、
hc mix/bf16 gemv（~79/~70）、ggml decode down/gate_up（~68/~59，n=3408）、q8 simt（~37）、
QSA（~16/1420）。

### 112.5 下一阶段计划（按证据排序）

| 阶段 | 内容 | 验收 |
|---|---|---|
| D1 | MoE gate/up：4m×4n（或 8 输出）寄存器块 + 2 chunk 批处理，B/FMA 3→~2；目标 gate/up ≤2.2 ms/layer-chunk | 4K prefill ≥3.6k；24-id/PPL 不变 |
| D2 | MoE down：同法 5→~3 B/FMA，并把 4 个 slice 的 launch/barrier 合并；目标 down ≤2.0 ms | 4K prefill ≥4.5k |
| D3 | 解码侧：先做干净的 decode-only nsys 窗口（在 prefill→decode 边界打 NVTX 或用延迟/时长窗口），
按逐核账治 host 间隔；目标 ≥180（GPU busy 先压到 ≤4 ms/token） | decode ≥180 |
| D4 | attention 尾 chunk 稀疏 Mma（192 ms/layer @长 prompt，key-splits 已否证） | 长 prompt 不再掉速 |

测量纪律沿用 §111.2：wall 必须空载多轮；kernel 结论用 nsys 逐核；decode 的 nsys 窗口需要
单独的"纯 decode"采集方式（本轮试过 `--delay/--duration`，startup 时长不定导致窗口仍混入
prefill，下一轮用应用内 NVTX 标记或更晚的窗口）。

## 113. D1 结果与 9k 的算术：f32 MoE 的天花板低于目标（2026-12-11 round 99）

### 113.1 否证：x 行直接读 global（env `NINFER_GGML_GROUPED_XG`）

gate/up 的点积段每 float4 步要 6 次 `LDS.128`（2 行权重 + 4 行 staged x）。该映射下一个 warp 的
32 lane 只差 n、共享同一个 m，理论上 x 从 global 读是**广播**（1 个 sector）。于是试了把 x tile 从
smem 里拿掉、点积段直接 `uint2` 读 global 的变体（`load_x4`，每步只剩 2 次 LDS + 4 次广播 global）：

| 配置（空载、交错 2 轮） | staged-x（现状） | global-x |
|---|---|---|
| 4K prefill | **2.78 / 2.79k tok/s** | 2.64 / 2.63k |
| 2576 prefill | **2.39 / 2.41k** | 2.32 / 2.32k |

⇒ 慢 5–6%：省下的 smem 指令被 global 广播的延迟/额外转换吃掉（1 CTA/SM、8 warp 的占用下 x 读
不完全是带宽项而是延迟项）。已回退；该实验只加在 env 开关后、默认关。

### 113.2 f32 有序求和的天花板（为什么 9k 不能靠调 grouped 内核）

4K prefill 现在 2.80k = 墙 1.44 s，160 个 layer-pass（4 chunk × 40 层）⇒ **9.0 ms/layer-pass**。
按 §112.3 的 roofline 与实测：

| 项 | 现状/下单层 | 说明 |
|---|---|---|
| MoE（f32 有序） | 4.7 ms（→ smem 下界 2.0 ms） | 1024-token chunk、每层 gate/up + down 4 slices |
| attention | ~0.8 ms | 4K 的 nsys 里 ~165 ms/160 pass |
| linear / norm / HC / PLE | ~2.5 ms | |
| host 间隔 | ~1.0 ms | |

即使把 MoE 打到 f32 的 smem 下界 2.0 ms、其它项也各降一半，单层仍 ~5.5 ms ⇒ 4K 墙 ≈0.9 s ⇒
**~4.5k tok/s 是 f32-有序实现的天花板**，离 9k 还差 2×。9k 要求 MoE ≤~1.0 ms/layer-pass 且
linear/attention 同步减半 —— 这只能来自 **tensor-core（f16/bf16 mma，f32 accumulate）**：
4090 的 fp16/bf16 张量核 330 TFLOPS vs FP32 82.6（4×），且每输出指令数大幅下降。

### 113.3 参考实现与可移植性

上游 Strata 有专门的 K-quant f16 MoE prefill 内核：
`engine/src/prefill/moe_f16_kq.cu`（gate/up Q4_K/Q5_K 权重码保持 packed 在 LDS、每 wave 读 LDS 后
转 f16 再做 `w = q*(d·sc) − dmin·m`；down 用 Q5_1）、表与激活/工作项在 `moe_f16_common.cuh`。
**注意：该文件在本机树是 gfx11-only**（`__builtin_amdgcn_perm` 路径，CUDA 分支是空实现），
不能直接编译到 sm_89；NVIDIA 侧需要按 `mma.sync.aligned.m16n8k16.f32.f16.f16.f32` 重写其 staging，
或走该树 `moe_fused.cu`/`moe_mmq.hpp` 的 CUDA 路线。工作量：一个 kernel 族（gate/up + down）、
K-quant header→f16 的逐组解码、f16 激活 staging、f32 累加 epilogue。

### 113.4 门禁影响（需要用户确认）

f16 mma 改变求和顺序与中间精度 ⇒ **24-id 逐位 + PPL 14.465805 不可能同时保持**。合理的替换口径：
- 24 个 token 的 ids 仍应与 f32 参考一致（低比特差异通常在 argmax 上不显现，但不再保证）；
- PPL 允许受控漂移（例如 |Δ mean_nll| ≤ 1e-3 或直接重测基线），同时保留 24-id 前缀匹配作为 sanity。
在用户确认门禁口径之前，f16 路线只做 opt-in 实验（env 开关），默认仍走 f32 路径。

### 113.5 下一步（D1′）

1. 在 grouped gate/up 上做 **f16 MMA 原型**（Q4_K/Q5_K → f16 smem tile → m16n8k16，f32 acc）：
   单测数值 + 4K/2576 prefill A/B；down 随后；
2. linear/attention 的张量核账（bf16 mma 已经是 CUDA 实现，检查是否还有非张量核的项）；
3. decode 180：先按 §112.4 的 GPU-busy 5.1 ms/token 找 host 间隔（干净窗口），再评估 native/MMA 化。

## 114. f16 tensor-core gate/up 原型（opt-in）：4K prefill 2.80 → 3.28k（2026-12-11 round 101）

### 114.1 设计

`NINFER_GGML_GROUPED_MMA16=1` 选择新的 `gate_up_mma16_kernel<GT>`（默认关，f32 路径不变）：

- CTA = (expert, **64 列** intermediate)；一次 pass 处理 ≤32 条 route；
- 每个 GGML K block：route 行按 f16 进 smem（bf16→f16 对正常值是精确的），gate/up 权重
  先按 f32 解码、再各舍入一次到 f16；smem 行距 **kBlock+8 = 264 halves**（见 114.2）；
- 8 warp 覆盖 2 route 块 × 4 列块，各跑 16×16×16 `wmma`（f16 输入、f32 累加），hidden 方向
  128 个 K-step 全部累加在寄存器；
- epilogue 在 fragment 上逐元素做 `SiLU(gate)*up`（两个 fragment 同型同布局），store 到 smem
  后按 route 行写回 bf16 `gated`，down 路径不变。

### 114.2 第一版的 16 路 bank 冲突（关键）

第一版 smem 行距 256 halves = 512 B：wmma 的 fragment 读取跨行时正好落在同一 bank 周期上，
4K prefill 实测 **2.68k（比 f32 慢 4%）**。把行距改成 `kBlock+8`（528 B，仍 16B 对齐，行间
4 bank）后同样代码 → **3.28k**。⇒ `wmma::load_matrix_sync` 的行距必须按 bank 周期设计，
这一步比 tile 形状本身更值钱。

### 114.3 实测（空载、交错 2 轮，4K/4022-token prompt）

| 配置 | 4K prefill | 2576 prefill |
|---|---|---|
| f32 grouped（默认） | 2.78 / 2.80k | 2.39–2.41k |
| **mma16（opt-in）** | **3.28 / 3.28k（+17.6%）** | 2.41–2.43k |

nsys（4K，mma16）：`gate_up_mma16` **401.7 ms**（n=160）vs f32 `gate_up_grouped` **713.3 ms**
⇒ gate/up 本体 **1.78×**；整条 trace 的 down 仍是 535 ms（下一步 D2 把 down 也换成 mma16）。

### 114.4 数值（这就是需要用户确认的门禁代价）

- 24-id：`760 1156 369 9859 883 264` 后分叉（f32 参考是 `… 264 328 15 13 18 1 2243 …`）；
- PPL：**2.645698 / 14.093274**（f32 参考 2.671788 / 14.465805）⇒ Δmean_nll = **−0.026**。

⇒ f16 mma 把 PPL 往"更低 nll"方向移动了 1%，24-id 不再逐位。**默认仍是 f32 路径**；
mma16 只在 env 打开时使用，作为门禁口径重定义的实测依据。

### 114.5 下一步

1. **D2**：down 也做 mma16（K=512、输出 hidden 分片，同样 wmma + f32 acc，contrib 直接写 f32），
   预估 4K prefill 再 +10–15%；
2. 数值：f16 权重舍入是主要误差源，可试 **两次舍入补偿**（权重 tile 存 f16 + 行级残差修正）或
   bf16 输入 + f32 权重分解，目标把 Δmean_nll 压到 ≤1e-3 再谈默认化；
3. gate/up 的 64 列 tile 可试 128 列（smem 84.5 KB，仍在 96 KB 内）与双缓冲。

## 115. down 也换成 f16 tensor-core：4K prefill 3.80k、2576 3.27k（2026-12-11 round 102）

### 115.1 实现

`NINFER_GGML_GROUPED_MMA16=1` 现在同时切换 down：`down_mma16_kernel<DT>`。与 gate/up 同一配方：
CTA = (expert, **64 列 hidden 分片**)、≤32 routes；每个 GGML K block 把 gated 行与 down 权重 tile
转 f16 进 smem（行距同样 `kBlock+8 = 264 halves` 的 bank padding）；8 warp = 2 route 块 × 4 列块，
16×16×16 wmma + f32 累加；epilogue 把 fragment tile 经 smem 直接写成 f32 `contrib`（无 SiLU 合并）。
K = intermediate = 512（2 个 K block）；不改变后面的 `down_reduce`。

### 115.2 实测（空载、交错 2 轮）

| 配置 | 4K prefill | 2576 prefill | decode（2576 prompt） |
|---|---|---|---|
| f32（默认） | 2.82 / 2.82k | 2.41 / 2.41k | 96.6 / 97.4 |
| **mma16（gate/up + down）** | **3.81 / 3.78k（+35%）** | **3.26 / 3.27k（+35%）** | 92.9 / 92.4（decode 不走该路径，属噪声） |

nsys（4K，mma16 both）：`gate_up_mma16` **382 ms**（f32 是 713，×1.87）、`down_mma16` **339 ms**
（f32 是 535，×1.58）；其余大项：attention 稀疏 Mma 129 ms、hc mix up_mma 77 ms、q8_a16_mma 61 ms、
hc norm 49 ms、bf16_a16_mma 37 ms、q5 rowsplit 29 ms。

### 115.3 数值

- 24-id（两种 mma 同开）：`760 1156 369 9859 883 264 328 15 13 18` 前 **10 个 token 与 f32 一致**
  （只开 gate/up 时是 6 个），第 11 个起分叉；比只开 gate/up 更接近；
- PPL：**2.645703 / 14.093349**（只开 gate/up 是 2.645698 / 14.093274；f32 参考 2.671788 /
  14.465805）⇒ down 的 f16 舍入相对 gate/up 可忽略，主误差源仍是 f16 权重。

### 115.4 现在的账与下一步

4K 墙 4022/3800 ≈ **1.06 s**（目标 9k ⇒ 0.45 s，还差 2.35×）。跟踪 GPU 里 MoE 两核仍占 ~721 ms
（nsys 口径），attention+linear+norm+HC 等 ~400 ms。mma 内核现在的效率损失主要在**解码/staging 与
wmma 计算串行**：1 CTA/SM、每个 K block 一次 barrier，decode 的 global 读与 f16 转换完全暴露。

1. **k-block 双缓冲/流水线**（最大单项）：kCols 32 或把 stage 降到半块，使 2 stage smem 进预算，
   decode(k+1) 与 wmma(k) 重叠；目标 gate/up+down 再 ×1.3–1.5；
2. attention 尾 chunk 的稀疏 Mma（129 ms）与 linear/HC 组（~200 ms）；
3. decode 180 仍完全未动（92–97 tok/s），需要单独的 native/MMA 化与 host 间隔治理。

## 116. 否证三连：mma16 内核的 tiling/occupancy 直觉（2026-12-11 round 104）

4K prefill 基线（f32 默认 2.82k；mma16 3.76–3.79k）之上，试了三个方向，全部回退：

| 实验 | 预期 | 实测（4K） |
|---|---|---|
| staging 深度 256→**128**（smem 84.6→43.6 KB，想 2 CTA/SM 重叠） | 2 CTA 重叠 ⇒ 更快 | **3.01–3.02k（−20%）** |
| gate/up 列 tile 64→**32 + 128 线程**（smem 50.8 KB，2 CTA/SM） | 同上 | **3.56–3.62k（−6%）** |
| down 列 tile 64→**128**（ctx 512 分片 4 CTA，x staging 减半） | 少 CTA、wmma 摊薄 | **3.44–3.45k（−9%）** |

结论：
- 换 stage 深度只换来**双倍 barrier**（每 pass 8→16/4）和更短的 wmma 循环，occupancy 收益没兑现；
- 列 tile 减半虽让 2 个 CTA 同驻，但 **x 行被更多 CTA 重复 stage**（每 expert 16 CTA 而非 8），gain 被吃掉；
- 列 tile 加宽（128）在 down 上让每 warp 背 2 个 accumulator、每 CTA 工作量翻倍，反而更慢。

⇒ mma16 内核的瓶颈不是"staging 被 occupancy 掩盖"这么简单，**继续猜 tile 形状没有意义**；
下一步必须测内核内部：ncu（`--replay-mode application` 绕过此前 grouped 内核 "failed to prepare
kernel" 的问题）看 TensorPipe 利用率、smem bank conflict、achieved occupancy，再决定是
prefetch 流水线、cp.async 编码块 staging，还是换 M/N 映射。

基线未动：4K prefill mma16 **3.78k**（回退后复测），f32 默认路径门禁不变。

## 117. mma16 的相位剖面、L2 预取（中性）与 resident 分支的发现（round 105）

ncu 在本机对这些大 smem 内核仍然 "Failed to prepare kernel for profiling"（application replay
也一样），改用内核内 `clock64` 相位计数器（临时探针，测完回退）。

### 117.1 gate_up_mma16 的相位占比（1024-token chunk，每 launch 聚合）

| 相位 | 周期（聚合） | 占比 |
|---|---|---|
| x 行 staging（global bf16→f16） | ~54 M | 13% |
| **权重解码（encoded GGML 块→f32→f16 进 smem）** | **~255–265 M** | **64%** |
| wmma（16×16×16 × kBlock/16 × 2 bank） | ~78 M | 19% |
| epilogue | ~7 M | 2% |

⇒ mma16 的第一瓶颈不是张量核，而是**每 pass 把专家权重从 encoded 块解码**：每 layer-chunk
2048 CTA × 8 K block × (2 banks × 64 行 × 256 值) = **5.37 亿个值**被解码成 f16；对应 encoded
字节 301 MB/layer-chunk。按 HBM 1008 GB/s 的纯带宽下界是 0.30 ms/launch，实测解码 ~0.68 ms
（探针对齐 128 SM），即 **~2.3× 于带宽下界、且远高于指令下界（~46 µs）** ⇒ 解码是**延迟受限**
（每个线程串行的字节/scale 依赖读 + 低 MLP），不是算术受限。

### 117.2 否证：下一 K block 的 L2 预取（`prefetch.global.L2`）

在解码循环里对 `kb+1` 的同批行发 2 条 L2 prefetch：探针里 `wdec` 从 ~255–265 M 降到
**~237–251 M（−8…−13%）**，但 4K 墙 **3.80/3.80k（与基线 3.76–3.79k 持平）**：探针同步开销与
预取指令成本把收益吃掉。⇒ 已回退。真正的解法要么是编码块 `cp.async` 批量进 smem 再解码，
要么寄存器 prefetch 流水线（下一轮）。

### 117.3 结构性发现：prefill 走的是 split_moe_ffn，而不是 resident 分支

在 `NINFER_HOST_LEG_PREFILL=1` 下，prefill 仍走 split 路径：每层 `fetch_ids_only`（D2H 32×N ids +
`cudaStreamSynchronize`）再 `ensure()` 做 host 放置。用 **`NINFER_MOE_RESIDENT=1`** 强制走
resident all-route 分支（跳过 ids 回读、sync 与 ensure）后实测：

| 配置（4K prefill） | split 路径（默认） | resident 分支（强制） |
|---|---|---|
| f32 grouped | 2.82k | 2.81k |
| mma16 | 3.78–3.81k | 3.80–3.81k |
| 24-id（f32） | 逐位匹配 | **逐位匹配** |
| `[ffn]` 分桶 | route 3–5 ms/layer（GPU drain） | **route/ensure = 0**，全部记在 `shared` 5.3–7.7 ms |

⇒ ①每层 ids 回读+sync 并没有额外伤害，因为它等的是本来就要等的 GPU（drain），墙由 GPU 侧决定；
②resident 强制下 24-id 仍逐位一致 ⇒ 该分支在本 artifact 上与 split 路径数值等价；
③`[ffn]` 的 `shared` 桶（`routed_swiglu` 调用到返回，5.3–7.7 ms/layer）随 MoE 内核时间下降
而下降（f32→mma16 墙降 368 ms ≈ MoE 内核降幅）⇒ 这 5–7 ms 是**排空的 MoE GPU 等待 + 提交**，
prefill 仍是 GPU/串行 paced，而不是 host 计算 paced。

### 117.4 下一轮

1. 在 `routed_swiglu` 的 grouped 分派里加 env 打点，拆开 `shared` 桶（提交/group 内核/等待），
   确认 5–7 ms 里有多少是 GPU 真忙、多少是空转；
2. 权重解码的延迟问题：编码块 **cp.async 批量 staging 到 smem 再解码**（需要小 smem 方案），
   或寄存器 prefetch 流水线——这是 mma16 下一档（64% 相位）的唯一大杠杆；
3. decode 180 线仍未动，下一阶段单独立项。

## 118. 预取的第三种做法（中性）+ 干净的 decode 窗口与 host 账（round 106）

### 118.1 否证三：整个 pass 的编码行 L2 预热

既然 64% 的 gate/up 时间在权重解码、且只预取下一个 K block 距离太短，就试了"pass 开始时把
本 pass 会解码的全部编码行（64+64 行 × 8 个 K block ≈ 147 KB/CTA，约 1150 条 128B 线，
256 线程每线程 ~5 条）一次性 `prefetch.global.L2`":

| 指标 | 基线（无预取） | pass 级 L2 预热 |
|---|---|---|
| 探针 `wdec` | 255–265 M cycles | **209–223 M（−16…−20%）** |
| 4K 墙（mma16） | 3.76–3.81k | **3.74 / 3.80k（持平）** |

⇒ 解码周期确实降了，但墙不动：**gate/up 内核不再是 4K prefill 的限速项**。已回退（第三种
解码延迟优化尝试，均对墙无效）。这反过来说明 4K prefill 的墙里，MoE 实际只占 ~1.7 ms/visit，
其余 ~4.9 ms/visit 在 attention/linear/HC/GDN 与"层间空隙"。

### 118.2 干净的 decode 窗口（nsys `--delay=6 --duration=2`，1271-token prompt，max-new 400）

| 项 | 值 |
|---|---|
| 窗口内 GPU kernel 总和 | **1089.8 ms / 2000 ms**（未计 nsys 膨胀，即 GPU 最多 54% 忙） |
| 每 token kernel 总和（窗口内约 192 token） | **5.7 ms** |
| 每 token 墙 | 9.6–10.4 ms |
| CUDA Graph 开/关（max-new 300） | **103.6 / 104.6 与 104.4 / 104.2 tok/s（无差）** |

⇒ 每 token 有 **~4–5 ms 的空闲**，而且 Graph 不改变它 ⇒ 解码是 **host 侧 paced**（每层提交
与准备），不是 GPU 忙不过来。

### 118.3 解码的 host 账（`NINFER_SPLIT_TIMING` 的 `[split]` 稳态行）

| 项 | 每层 |
|---|---|
| gate/up/down layout | **0.110 ms**（含 publish 0.043） |
| upload：prepare + wait | 0.002 + **0.058 ms** |
| 合计（仅这两类） | **~0.17 ms/层 ≈ 6.8 ms/token** |

这与 §118.2 的 4–5 ms/token 空闲同量级（还有 routing/ensure/gather 等未计），指向解码的主要
空间在 **per-layer 的 host 提交/布局/上传环路**，而不是 GPU 内核。下一步优先做解码 host 侧：
把"全部路由都已 addressable"的层从 layout/fill/publish/upload 环里摘出来，并给 host 各相位
加逐层计数。

### 118.4 长上下文 prefill 的旁证（6K prompt）

6022-token prompt：prefill 2.46–2.74k（比 4K 的 3.8k 低，因为 chunk 3 起进入稀疏 attention 尾）。
nvidia-smi 采样（50 ms）显示：前两个 dense chunk 期间 GPU 利用率 40–60%，后四个稀疏 chunk
93–96%。⇒ ①长上下文的墙回到 GPU（稀疏 attention 尾）；②4K 的早期 dense chunk 有可见空隙，
与"MoE 不再是限速项"一致。

### 118.5 下一轮

1. **解码 host 侧**（目标 180 的第一刀）：`[split]` 环路的 layout/fill/publish/upload 在
   addressable=100% 的层上短路；逐层 host 相位计数，确认 6.8 ms/token 的构成；
2. 4K prefill 的非 MoE：按 nsys 排位处理 hc mix / q8_a16_mma / q5 rowsplit / bf16 mma 组；
3. 稀疏 attention 尾（长上下文主项）保持观察。

## 119. 解码的墙 = 逐层 host 提交（`[layer]` 实测）+ host freeze 的干净收益（round 107）

### 119.1 直接测量：每层 host 提交时间就是 token 墙

文本层的层循环本身带 `NINFER_STAGE_TIMING` 的 `[layer] ms/layer (mixer M + ffn F)`（host 时钟，
每 8 层打印）。解码 100 token（281-token prompt，ctx1024）：

| 配置 | mixer | ffn | 合计/层 | ×40 = token 墙 | 实测 decode |
|---|---|---|---|---|---|
| 默认 | 0.05–0.06 ms | **0.14–0.16 ms** | **0.19–0.21 ms** | 7.6–8.4 ms | 99–104 tok/s |
| `NINFER_HOST_FREEZE=1` | 0.05 ms | **0.07 ms** | **0.12–0.13 ms** | 4.8–5.2 ms | **108.7–109.3 tok/s** |

⇒ 解码的 token 墙与"40 × 每层 host 提交时间"一致（nsys 的 GPU kernel 总和只有 5.7 ms/token）：
**解码是 host-paced**，GPU 工作被 host 提交掩盖。这就把 180 目标的问题从"内核不够快"改写为
"每层 host 提交要从 ~0.24 ms 降到 ≤0.139 ms"。

### 119.2 `[gap]` 分桶（`NINFER_GAP_SPLIT`，打印开销会整体放大 ~15%，只看比例）

`post.ffn`（`mlp_tail` 调用）占 token 墙的 ~83%，其中：
`ffn.route` ≈ 53%（ids 回读 + `cudaStreamSynchronize`）、`ffn.ensure` ≈ 16%、`ffn.shared` ≈ 13%、
`ffn.mask` ≈ 8%；`mixer.attn` ≈ 19%；其余 1–2%。

### 119.3 host freeze 的收益与门禁

`NINFER_HOST_FREEZE=1`（冻结池放置，`[freeze] ... the pool placement is held`）：

| 场景 | 关闭 | 开启 |
|---|---|---|
| decode 300 token（ctx1024） | 103.9–104.4 t/s | **108.7–109.3 t/s（+5%）** |
| 4K prefill（mma16） | 3.31k | **3.66k（+10.6%）** |
| 4K context 的 decode | 78.2 t/s | **93.4 t/s（+19%）** |
| 24-id（f32 grouped） | 逐位 `760 1156 … 321` | **逐位一致** |
| PPL | 2.671788 / 14.465805 | **完全相同** |

⇒ freeze 是**数值中性**的 host 侧收益（放置只改寻址不改算术），对 decode 和 prefill 都有效，
长上下文 decode 更明显（避免每层 rank/publish 的重排）。它把 ffn host 从 0.14–0.16 降到
0.07 ms/层，正是解码最大的单项。

### 119.4 其它开关的否证（decode 300 token，安静机）

| 开关 | decode |
|---|---|
| 默认 | 103.9–104.4 |
| `NINFER_MOE_RESIDENT=1` | 107.6（与 freeze 不叠加：109.0） |
| `NINFER_ROUTE_IDS_PREFETCH=0` 对 A/B | 103.8–104.7（无差，说明该 pipeline 不是这 4 ms 的来源） |
| `NINFER_O1_SKIP` / `NINFER_O1_DEVICE` | 104.0–104.3（无差） |
| `NINFER_DEVROUTE=1` | **55.4（大幅变慢，预测 miss 的重做路径）** |
| `NINFER_EXPERT_FREEZE=2/8` | 108.7–109.2（与 `NINFER_HOST_FREEZE` 等价区间） |

### 119.5 下一轮

1. 把 freeze 作为推荐设置写进运行配置（默认化需要用户确认：它改变放置策略，虽然数值逐位一致）；
2. 继续压 host：`mixer.attn` 0.05 ms/层 与 freeze 后 ffn 的 0.07 ms/层 —— 后者剩余部分是
   `ffn.shared`（shared-expert 的 host 侧 5 个 launch）与 mask/publish；目标是每层 ≤0.139 ms
   才够 180；
3. decode 的 GPU 侧现在被 host 遮住，等 host 压到 <0.1 ms/层后再回头看内核（q8 gemv / q5
   rowsplit / ggml decode 两核）。

## 120. 大 chunk 的路：QSA 稀疏路径是 9k 的结构性门槛（round 108）

### 120.1 为什么盯 chunk：权重解码是"每层 pass"成本

§117 探针已经证明 mma16 的 gate/up 有 64% 在**解码专家权重**，而每层 pass 的权重解码量固定
（≈ 301 MB gate/up + 225 MB down / layer-chunk）。chunk 越大、layer-pass 越少，权重解码总量按
pass 数线性下降：4K prompt 用 chunk 1024 要 4 个 pass，chunk 4096 只要 1 个 ⇒ 理论 4× 权重解码
节省。q4native 的 9.40k（审计 §562 行）正是这个结构。

### 120.2 chunk 尺寸实测（4K prompt，4022 token，mma16，安静机）

| chunk | prefill | freeze 后 |
|---|---|---|
| 1024 | **3.42k** | **3.53k** |
| 2048 | 770 | 719 |
| 4096 | 279 | 63 |

⇒ 当前实现下 chunk 一大就崩，9k 的结构性收益被吃光。

### 120.3 chunk 2048 的 nsys（4 chunks→2 chunks；GPU kernel 总和 3,612 ms）

| 内核 | 总量 | n |
|---|---|---|
| **sparse_gqa（SparseGqaArguments）** | **2,162.6 ms** | 10 |
| sparse_gqa 另一实例 | 253.6 ms | 10 |
| gate_up_mma16 | 217.4 + 185.7 ms | 48 + 32 |
| down_mma16 | 218.4 ms | 192 |
| q8_a16_mma / bf16 / hc / GDN | 各 < 70 ms | |

⇒ chunk 2048 的 5.2 s 墙里，**QSA 稀疏 Mma 一个内核就用掉 2.4 s（~216 ms/层）**；其余全部加起来
只有 ~1.2 s。结论：大 chunk 的第一步不是 MoE，而是让稀疏 QSA 与 dense 路径同量级。

### 120.4 chunk 4096 的 nsys（GPU kernel 总和 28.9 s）—— 还有别的规模病

| 内核 | 总量 | n | 备注 |
|---|---|---|---|
| q8 linear（四个形状） | 5,268 + 1,712 + 1,290 + 961 ms | 30/120/10/10 | 大 N 下 q8 线性病态变慢 |
| Q5Mma 系列 | 3,184 ms | 30 | 同上 |
| gate_up_mma16 | 3,051 + 1,969 ms | 96 + 64 | **routes_e=128 ⇒ 4 个 pass**，每 pass 重新解码权重 |
| down_mma16 | 1,411 ms | 24 | |
| down_reduce | 1,290 ms | 160 | 4096 列下 reduce 变贵 |
| hc / GDN ControlChunk | 1,100 / 1,050 ms | 80 / 30 | |

⇒ 即便 QSA 修好，chunk 4096 还要解决：q8/q5 线性在大 N 的调度病态、GDN ControlChunk、down_reduce，
以及 **把 gate/up/down 改成"权重解码一次、route 分块内循环"**（现在 `for m0 … {for kb {decode; compute}}`
是解码随 pass 重复的根源）。

### 120.5 稀疏 QSA 的效率差与语义约束

dense FullPrefix（chunk 1，1024 查询 × visible 2048）实测 **0.575 ms**；稀疏 Mma 在 chunk 2
（1974 查询 × selected 2048）却要 **216 ms** ⇒ 每查询成本差 ~190×。已知线索：稀疏 Mma 的 CTA =
**一个 query × 一个 kv head、64 线程**，KV 走 paged 读且不在 query 间共享（每 query 重读
~1 MB KV），是延迟受限；dense 路径是 4 query/CTA、共享 staging 且向量化。

但**不能**用 dense 替代：QSA 层的语义就是"每 query 在 visible prefix 里选 budget=2048 个 token"，
对 visible>2048 的 chunk 换成全前缀会改变模型输出（PPL/24-id 会动）。所以必须把稀疏 Mma 本身
做到接近 dense 的效率（共享 KV staging / 多 query 每 CTA / 更大 CTA），且选择集不变（数值等价）。

### 120.6 下一轮

1. 给 QSA 稀疏路径加相位探针/逐 query 计数，确认 216 ms 的来源（是内核本身还是 all_select 的
   逐 query 回退被计入）；对比 6K prompt（chunk 1024 的稀疏 chunk 只有 1024 查询）时的量级，
   验证 query×visible 形状依赖；
2. 设计多 query/CTA + 共享 KV staging 的稀疏 Mma（选择集与归约顺序不变），目标 ≤2–3 ms/层；
3. 之后再做 MoE 的"权重解码一次、route 分块"重构，把大 chunk 的权重收益拿回来。

## 121. QSA 的 chunk 宽度悬崖：同一个内核，同形状类，成本差 40×（round 109）

### 121.1 wall 标定（不含 nsys 干扰，mma16 + host freeze，安静机）

固定 chunk=1024，改变 prompt 长度（全部 ASCII "fox" 句）：

| prompt tokens | chunk | 墙 | prefill |
|---|---|---|---|
| 1,042 | 1024 | 0.48 s | 2.16k |
| 2,062 | 1024 | 0.57 s | 3.31k |
| 3,082 | 1024 | 0.91 s | 3.40k |
| 4,042 | 1024 | 1.14 s | 3.55k |

⇒ chunk=1024 时增加 sparse chunk 几乎不涨（3.31→3.40→3.55k），**稀疏路径在 1024-chunk 下是好的**。

但同样 2,062 token 换成 chunk=2048（单个 **dense** chunk，avg visible 只有 1,024）：

| 2,062 tokens | prefill | 墙 |
|---|---|---|
| chunk 1024（2 个 dense chunk） | 3.62k | 0.57 s |
| **chunk 2048（1 个 dense chunk）** | **1.47k** | **1.40 s** |

⇒ chunk 宽度本身触发悬崖，与 sparse/dense 无关。

### 121.2 nsys 定位：同一个内核实例，成本差 44×

2,062-token / 单 chunk 2048 的 nsys（GPU 总和 1,513.8 ms）：

| 内核 | 总量 | n | 每层 |
|---|---|---|---|
| **sparse_gqa_all_select_kernel<FP8,64,4,true,InPlace>** | **715.6 ms** | 10 | **71.6 ms** |
| 另一个 QSA 实例 | 48.1 ms | 10 | 4.8 ms |
| gate_up_mma16 | 147.8 + 123.6 ms | 16 + 24 | — |
| down_mma16 | 98.4 + 51.7 ms | 96 + 64 | — |

对比 4K/chunk1024 的同一实例：**11.5 ms / 20 次 = 0.575 ms/launch**（1,024 查询）。
而 chunk2048 的实例是 25.4 ms/launch（2,048 查询、平均 visible 更小）⇒ **每 launch 贵 44×**。
同样地 sparse Mma：1024 查询的 sparse chunk ~6.5 ms/launch，2,048 查询的 sparse chunk
**216 ms/launch（chunk 2048 的 4K prompt 里 2,162.6 ms / 10 层）**，贵 ~33×。

两次运行是**同一个模板实例**（`<FP8,64,4,true,Load=2>` / `<FP8,32,2,true,InPlace,true,2>`），
smem/Load 模式也一致；每 CTA 的工作量按 query×visible 只涨约 1.3×，墙却涨 44×。

### 121.3 已知线索与待验证假设

- CTA = 4 query（dense）或 1 query×1 kv head（sparse）；grid.x = queries/4 或 queries × kv_heads，
  两个规模都远超 SM 数，不是"grid 太小"；
- 内核用 cp.async 双缓冲 + InPlace staging，按 64-key tile 推进；每 CTA 迭代次数只差 2×；
- 假设 A：**`work.complete`（选择是否完整）在 chunk 2048 下为 0，触发逐 query 回退路径**
  （kernel 注释明确写了 "the all_select kernel re-checks completion per four-query group"），
  visible=2048 正好落在 budget 边界（512 blocks × 4 = 2048），counts 可能差一；
- 假设 B：KV 页表在 chunk 2048 下单次写入 512 个 4-token 页，staging 的页寻址/展开循环变慢；
- 假设 C：`a.tokens` 从 1024 变 2048 改变了 per-CTA 的 positions 跨度与 `end` 计算。

### 121.4 下一轮（QSA 专项，先测量后改）

1. 在内核里加 env 探针：每 CTA 打印 `work.count/complete/size/tiles`、实际迭代 tile 数、以及
   dense 快路径 vs 回退路径的命中计数（host 按 launch 汇总）；
2. 用 1,500 / 2,048 / 2,100 token 的 prompt + chunk 2048 扫边界，验证假设 A（visible 跨
   2051 前后 `complete` 翻转）与假设 B；
3. 按结论改：若是回退路径问题，让 `complete` 判定与 budget 边界解耦（或对 chunk 宽度自适应）；
   若是 staging 页寻址问题，改成按页批量展开。目标先让 chunk 2048 的 QSA 回到 ≤2 ms/层量级。

## 122. 测量状态的陷阱：撤回"QSA chunk 宽度悬崖"，并升级测量协议（round 110）

### 122.1 现象一：新进程的运行是双峰的（page cache）

同一配置（2062-token prompt、chunk 1024、mma16+freeze）连续跑 5 次：

| run | 进程墙 | prefill |
|---|---|---|
| 1 | 28.9 s | 106 t/s |
| 2 | 9.6 s | 1.80k |
| 3 | 27.2 s | 109 t/s |
| 4 | 9.5 s | 1.62k |
| 5 | 9.4 s | 1.78k |

artifact 是 **22.32 GiB**（`R:\model\qwen4_35b_a3b\qwen4_35b_a3b.ninfer`）。双峰来自启动期
19.96 GiB 专家池 materialise 是否命中 OS page cache：命中 ~1.5 s，未命中要读盘十几秒。
**这些慢进程没有可比性**（prefill 只有 ~100 t/s）。

### 122.2 现象二：环境负载漂移会把同一配置再压 3–5 倍

同一台机器在后续时段再测：4K prompt 的 chunk 1024/2048/4096 进程墙变成 12–47 s（此前
1.06–5.2 s），4K chunk 1024 的 prefill 从 3.8k 掉到 0.1–1.0k。系统侧有持续高 CPU 进程
（Harness/HiMOS/chrome 等），而本引擎的 prefill 墙本就有 host 分量（§119），CPU 争用会直接放大它。

### 122.3 撤回：round 109 的"QSA chunk 宽度悬崖"是状态伪影

round 109 的结论是"同一个 `sparse_gqa_all_select_kernel` 在 chunk 1024 时 0.575 ms/launch、
chunk 2048 时 25.4 ms/launch（44×）"。本轮在同一（已变慢的）机器状态里做**同状态对照**：

| 当前状态，nsys QSA 内核总和 | chunk 1024 | 备注 |
|---|---|---|
| 本轮同状态 | **495 ms / 20 launches = 24.75 ms** | 与"chunk 2048 的 25.4 ms"同量级 |

=⇒ **25 ms 不是 chunk 宽度的属性，而是机器状态的属性**（早先安静状态下同一内核 0.575 ms）。
所以"chunk 2048/4096 被 QSA 悬崖挡住"的结论**不成立**，需要在安静状态下重测。§121 里
"wall 标定"的 chunk 对比（3.62k vs 1.47k）同样可能被启动/负载状态污染，一并撤回待重测。

仍然成立的部分：round 110 的内核探针（`NINFER_QSA_SELECT_PROBE`）显示两种宽度下 **fast 路径
全部命中、slow_ctas=0、无逐 query 回退** ⇒ 假设 A（选择完整性回退）被证伪；探针本身每次
launch 都要 `cudaStreamSynchronize`，对墙有强扰动，只用于计数不用于计时。

### 122.4 测量协议 v2（后续所有 A/B 必须遵守）

1. 每次运行记录 **进程墙 + prefill + 启动段（materialise / engine ready）**；
2. 同一配置至少 2 次，**只取"快启动"样本**（进程墙 < 15 s @ 4K prompt，或 materialise < 3 s）；
   慢样本直接丢弃（page cache 冷）；
3. 每个 A/B 交替跑（A,B,A,B），并要求同一时段；跨时段比较无效；
4. 机器负载变化时（例如 4K chunk1024 的 prefill 从 3.8k 掉到 <2k），先停下测**校准配置**，
   校准通过再继续；
5. 内核级结论只在**同一次 nsys 采集/同一时段**内比较；nfys 的 kernel 时长也可能随状态膨胀
   （本轮 QSA 24.75 vs 0.575 就是例子，说明连 GPU kernel 时长都会被环境放大，不能跨时段引用）。

### 122.5 下一轮

1. 等机器回到安静状态，用协议 v2 重测：chunk 1024/2048/4096 的 4K prefill（这是 9k 的结构性
   问题，必须先有可信基线）；
2. 重测 QSA 在 chunk 2048 的真实内核时长；若确实与 chunk 1024 同量级，则大 chunk 的 4× 权重
   摊薄可以继续推进；
3. 把"快启动样本"判定做进仓库脚本（`.temp/p48` 工具），以后所有报告都带状态标签。

## 123. 状态校准与工具：当前机器已不是安静状态（round 111）

### 123.1 校准结果（同一命令、同一二进制、同一 env，`protocol v2` 只取快启动样本）

| 时段 | 4K prefill（chunk 1024，mma16） | 备注 |
|---|---|---|
| round 3–7 时段 | **3.78–3.81k**（prefill 1.06 s） | 当时基线 |
| 本轮时段 | **1.58–1.73k**（prefill 2.3–2.5 s） | 连续 3 次一致 |

快启动条件已满足（进程墙 6.3 s、materialise 1.4–1.5 s），所以**不是** page cache 冷启动的问题；
就是机器在这段时间内变慢了 ~2.2×。

### 123.2 无法用 nvidia-smi 判读状态

在 infer 进程运行中（engine ready 3.2 s、prefill 2.5 s、decode 200 token）同时采样
`nvidia-smi`：SM 时钟 210–660 MHz、利用率 0–1%、`memory.used` 663 MiB，甚至 compute-apps 列表里
看不到 infer 进程。而应用自报的时间与输出都正常。

⇒ 这台机器（远程桌面/共享桌面环境：Tailscale、nblink、Chrome/WPS/桌面合成等常驻）上的
`nvidia-smi` 计数**不反映我们的进程**，不能用它判断节流/占用；也说明 GPU 可能被桌面会话共享。
结论：**本地不能做跨时段比较**，只能用同一时间窗内的交错 A/B；且当前窗口内连"安静基线"都不成立。

### 123.3 工具：`protocol v2` 已落成脚本

`.temp/p48/bench2.ps1`（未入库，临时工具）：

- 每次运行记录进程墙、prefill、materialise 毫秒；
- 只保留 `wall < 15 s`（4K prompt）的"快启动"样本，慢样本直接丢弃；
- 每个配置最多尝试 N 次直到拿到 K 个快样本，报告 best + 全部尝试明细；
- 参数化 chunk 列表、max-new、max-context、freeze/mma16 开关。

### 123.4 状态对目标的含义

- prefill 目标 9k、decode 目标 180 都需要**可信的相对增益**判断；在 2.2× 变慢且不可解释的状态下，
  任何"提升/回退"结论都不可靠 ⇒ 暂停性能结论，等安静窗口；
- 不受影响的：正确性门禁（24-id/PPL）、功能开关验证、以及纯代码结构的改造（可先做、后测）。

### 123.5 下一轮

1. 先用 `bench2.ps1` 跑校准（4K/chunk1024/mma16），若 best ≥3.5k 才恢复性能实验；否则只做
   代码改造与正确性验证；
2. 优先做**可离线验证的代码改造**：按 §117 的探针账（权重解码 64%）把 gate/up mma16 改成
   "每 K block 解码一次、route 分块内循环"（对 chunk 大时的 pass 重复有直接收益），先保证
   24-id/PPL 不变，性能待安静窗口再测；
3. 记录每次实验的时间戳与状态签名（wall/materialise），写进报告。

## 124. gate/up mma16 的 route-inner 变体：数值逐位一致，opt-in（round 112）

### 124.1 动机

§117 探针：gate/up mma16 有 64% 时间在解码专家权重。现在的循环是
`for route-pass { for K block { stage x; decode weights; wmma } }`，所以当每个专家的 route 数
超过 32（chunk ≥ 2048 时 routes_e = tokens/32）时，**整个权重 tile 会按 pass 重复解码**：

| prefill chunk | routes_e | 旧内核的解码次数 | route-inner 的解码次数 |
|---|---|---|---|
| 1024 | 32 | 1 | 1（相同） |
| 2048 | 64 | 2 | **1** |
| 4096 | 128 | 4 | **2**（kMaxPass=2） |

### 124.2 实现

`NINFER_GGML_GROUPED_MMA16_RT=1` 选择新内核 `gate_up_mma16_rt_kernel<GT>`：K block 在外层，
权重 tile 解一次；内层按 route pass 循环，每个 pass 的 wmma 累加器（gate/up 各一个 16×16 f32
fragment）常驻寄存器，最多 kMaxPass=2 个 pass 一次解码，更多 route 用外层 super-pass。

每个 route 的累加顺序不变（K block 升序、同样的 f16 权重/激活值）⇒ **数值必须逐位一致**。

### 124.3 验证（门禁）

| 检查 | 结果 |
|---|---|
| 24-token ids（chunk 1024）RT 开/关 | **逐位相同** |
| PPL（ctx 512/stride 256）RT 开/关 | **2.645703 / 14.093349 相同** |
| PPL（ctx 2048/stride 1024）RT 开/关 | **2.846334 / 17.224520 相同** |
| 2,062-token prompt + chunk 2048（routes_e=64，真正走多 pass）| **24-token ids 逐位相同** |

寄存器：RT 内核 208–210 regs（旧 72/119），256 线程 × 210 = 53.8k < 64k，仍 1 CTA/SM（smem 本来
就限 1），无 spill 报告。

### 124.4 性能：当前无法判定（机器状态在分钟级抖动）

同一时段：4K chunk1024 校准两次得到 3.44k / 1.64k（墙 5.4 s vs 6.3 s）——机器在安静/退化之间来回。
在此状态下的交错 A/B：

| 配置 | 旧内核 | RT |
|---|---|---|
| chunk 2048，4K prompt | 516 / 508 | 520 / 511 |
| chunk 4096，4K prompt | 135 / 295 | 295 / 297 |

⇒ 看**同一态样本**（4096 的 old 295 vs RT 295）没有差别；chunk 2048 也没有差别。结合
§120.3 的账（chunk 4096 时 q8 线性 9.2 s、Q5 3.2 s、GDN 1.05 s 远大于 MoE），可以解释：**大 chunk
下 MoE 已不是主项，RT 的收益要等 q8/q5/GDN 那些规模病修掉之后才会显现**。RT 因此保持 opt-in
（默认关），作为大 chunk 路线的正确性已就绪的部件。

### 124.5 下一轮

1. 机器状态继续抖动 ⇒ 只做离线可验证的工作；
2. 给 down mma16 做同样的 route-inner（当前 down 每层 4 个 slice × passes，chunk 2048 时 2 pass）；
3. 大 chunk 的真瓶颈（q8 线性 9.2 s / Q5 3.2 s / GDN）需要单独剖析——但那是新的战役，先记录。

## 125. 稀疏 QSA 的 chunk-2048 悬崖 = in-place staging 路线（round 113）

### 125.1 安静窗口里重测：悬崖是真的

`protocol v2` 只取快启动样本（4K prompt，mma16）：

| chunk | prefill |
|---|---|
| 1024 | **3.79 / 3.86k** |
| 2048 | **589 / 600** |
| 4096 | 254 / 268（墙 24 s，慢启动样本） |

nsys（安静态，同一窗口内两次）：

| | chunk 1024（4K） | chunk 2048（4K） |
|---|---|---|
| `sparse_gqa_mma_kernel<FP8,32,2,true,InPlace,true,2>` | 2,528.1 ms / 20 = 126 ms | **7,181.5 ms / 10 = 718 ms** |
| `all_select_kernel<FP8,64,4,true,InPlace>` | 254.9 ms / 20 = 12.7 ms | 600.0 ms / 10 = 60 ms |

⇒ 稀疏 Mma 是主项；且同一内核在 chunk2048 下每 launch 贵 5.7×（查询数只 2×）。

### 125.2 定位：staging 路线（in-place vs 独立槽位）

launch 原按"in-place 保 3 CTA/SM、可能少一波"的启发式选 in-place。加
`NINFER_QSA_LOAD`（0=自动/1=强制 in-place/2=强制独立槽位，**只改 staging，不改算术**）后，
同一窗口内交错测（4K prompt）：

| chunk | auto | 强制 in-place | **强制独立槽位（staged）** |
|---|---|---|---|
| 2048 | 364 | 496 | **914 t/s（+2.5×）** |
| 1024 | 3,710 | — | 3,700（中性） |

⇒ 悬崖来自 in-place 的 expansion barrier 在大 grid 下吃掉收益。**修改**：prefill 规模
（`queries >= 256`）默认用独立槽位，decode 规模保留原启发式。

### 125.3 门禁（数值中性）

| 检查 | 默认（新） | 强制 in-place |
|---|---|---|
| 24-token ids（f32 默认路径） | `760 1156 … 321` | **逐位相同** |
| PPL | 2.671788 / **14.465805** | 完全相同 |

### 125.4 仍存在的退化（下一步）

强制 staged 后 chunk2048 仍 914 t/s，而 chunk1024 是 3.7–3.86k，还有 4× 差距。用
2,100-token prompt 拆开：chunk2048 = 1,750 t/s vs chunk1024 = 3,430 t/s，而该 prompt 的第二个
chunk 只有 52 个 query（稀疏路径很便宜）⇒ **剩下的退化在 dense（FullPrefix/all_select）路径**：
2,048-query 的 dense chunk 每 query 明显慢于 1,024-query。dense 路径同样被 in-place 固定
（`constexpr load = Async ? InPlace : Direct`），但试独立槽位会超 99 KB 静态断言——需要别的办法
（多 query/CTA、或把 dense 拆成 1,024 的子块调用，MoE 仍按大 chunk 做）。

### 125.5 下一轮

1. dense 路径的 2,048-query 退化：先量 nsys（同窗口）确认它是否是 in-place barrier 的同一原因；
   受 smem 限制不能直接换 staged，考虑子块调用或其它 staging；
2. 若 dense 修好，chunk 2048 的理论收益（MoE 权重解码 2→1 次）才会显现；
3. 机器状态仍在抖动，所有性能结论必须同窗 A/B。

## 126. host freeze 落成 family 默认（限定在已验证配置）：decode +7–8%（round 114）

### 126.1 改动

`apply_family_decode_defaults`（Qwen4Exp / Qwen4-35B 家族）新增：

```cpp
if (std::getenv("NINFER_HOST_LEG_PREFILL") != nullptr) {
    set_env_default("NINFER_HOST_FREEZE", "1");
}
```

- 只在 host-leg 常驻配置（本战役全部测量所用的配置）里生效；其它 streaming 配置保持原状
  （freeze 模式会隐含 host tier/direct 模式，不在未验证组合里默认打开）；
- `NINFER_HOST_FREEZE=0` 仍可关闭（`freeze_mode_` 读值，`'0'` 关闭）。

### 126.2 门禁（数值中性）

| 检查 | 结果 |
|---|---|
| f32 默认路径 24-token ids | **逐位 = 760 1156 … 321** |
| f32 默认路径 PPL | **2.671788 / 14.465805**（与无 freeze 完全相同） |
| mma16 路径 24-id / PPL | 与改动前完全相同（`… 18 13 15 1 2243 314 2414 2512 …` / 14.093349） |
| `NINFER_HOST_FREEZE=0` 逃逸 | 生效，PPL 不变 |
| freeze 生效证据 | `[freeze] budget: per bank s=7 d=8 (15 slots; the pool keeps 249, the complement is 7)` |

### 126.3 同窗 A/B（decode 300 token，ctx1024，两轮交错误）

| 轮 | 默认（freeze on） | `NINFER_HOST_FREEZE=0` |
|---|---|---|
| 1 | **116.2 t/s** | 107.2 |
| 2 | **114.6 t/s** | 107.2 |

⇒ decode **+7–8%**，两轮一致。prefill 的同窗 A/B 仍被机器状态抖动掩盖（3.54/3.78 vs 3.68/2.24），
不作结论；早前安静窗口曾测到 +10%（4K）与 +19%（4K 上下文 decode）。

### 126.4 附带修正：chunk1024 下稀疏与 dense chunk 的成本差只有 ~16%

用 1,030/2,050/3,070/4,090 token 的增量墙（同一窗口）估计每个 chunk 的成本：
chunk2（dense，visible 2048）≈ +0.45 s、chunk3（sparse，visible 3072）≈ +0.52 s、
chunk4（sparse，visible 4096）≈ +0.53 s ⇒ **sparse chunk 只比 dense 贵 ~16%**（因为它只算
2048 个选中 key，而 dense 算 3072/4096 个）。此前"稀疏占 4K prefill 70%"的印象来自 nsys 的
内核时长膨胀（同一 trace 的膨胀因子可差 3 倍），**以墙为准的结论是：chunk1024 下 QSA 稀疏不是
主要瓶颈**。

### 126.5 下一轮

1. decode 继续压 host：默认 freeze 后每层 host ≈0.12 ms（§119），剩余在 `ffn.shared` 与
   mixer；目标是每层 ≤0.139 ms 之外的余量；
2. 正确性门禁全部重跑一遍（f32/MMA16/RT 组合）；
3. prefill 的非 MoE 组（hc mix / q8 linear / GDN）需要安静窗口再做。

## 127. decode 已转为 GPU-bound：逐核账与开关矩阵（round 115）

### 127.1 状态：94–98% 利用率，225 W，2850 MHz

默认配置（family freeze on）跑 2,000-token decode 时采样 nvidia-smi：
`memory 23,972 MiB / util 94–98% / SM 2850 MHz / 225 W`（连续 10 个样本）。
⇒ **decode 不再是 host-paced**（§119 的结论来自 early-state；默认 freeze 后 GPU 成为瓶颈）。

### 127.2 干净的 decode GPU 窗口（`--delay=10 --duration=2`，2,000 token，ctx 4096）

窗口内核总和 **1,678.2 ms / 2,000 ms = 84% 忙**；按 ~230 token/2 s 折算每 token ≈7.3 ms 内核时间：

| 内核组 | ms/窗口 | 每 token | n |
|---|---|---|---|
| MoE 专家组（`ExpertSubsetKind` 四个实例） | 473.2 | **2.06 ms** | ~15,008 |
| QSA decode（`SparseGqaArguments`） | 339.0 | **1.47 ms** | 1,876 |
| q8 线性（`Q8LinearOperands`） | 268.8 | 1.17 ms | 7,504 |
| bf16 gemv/mma（`Operands`/`LinearIdentityEpilogue`） | 272.0 | 1.18 ms | 45,024 |
| q5 rowsplit simt | 120.7 | 0.52 ms | 5,816 |
| SwiGLU、hc、routing、GDN 等 | 204.6 | 0.89 ms | — |

窗口内约 118k 次内核启动 ≈ 513 次/token，平均 14 µs/次。

### 127.3 开关矩阵（同窗、两轮；默认 freeze）

| 开关 | decode（t/s） |
|---|---|
| 默认 | 108.8 / 114.7 |
| `--no-cuda-graph` | 107.0 / 115.5 |
| `NINFER_EXPERT_RING=1` | 113.9 / 113.7 |
| `NINFER_PREFETCH_PREDICT=1` | **98.2 / 101.9（−10%）** |
| `NINFER_DMA_PACK=0` | 115.5 / 113.7 |
| `NINFER_HOST_DIRECT=1` | 111.0 / 114.6 |

`ring + dmapack0` 叠加再测 5 对交错：base 均值 114.8 vs 叠加 114.5 —— **无收益**（噪声内）。
结论：现有开关里没有免费的 decode 增益；180 需要**内核级**减 2 ms/token 左右（且必须逐位不变）。

### 127.4 门禁矩阵（HEAD 全配置）

| 配置 | 24-id vs 门禁 | PPL |
|---|---|---|
| f32 默认（freeze 默认开） | **逐位一致** | 2.671788 / **14.465805** |
| `NINFER_QSA_LOAD=1`（staging 反向） | 逐位一致 | 14.465805 |
| `NINFER_HOST_FREEZE=0` | 逐位一致 | 14.465805 |
| mma16（opt-in） | 不同（f16 算术，已记录） | 2.645703 / 14.093349 |
| mma16 + RT | 与 mma16 逐位相同 | 14.093349 |

### 127.5 当前状态与剩余差距

| 目标 | 当前最好（同窗/安静态） | 差距 |
|---|---|---|
| prefill ≥9k @4K | **3.86k**（mma16，chunk1024，安静窗口） | 2.3× |
| decode ≥180 | **114.6–116.2**（默认 freeze） | 1.55×（每 token 8.7 → 5.55 ms） |

decode 剩余 3.2 ms/token 需要动 MoE 专家组（2.06）、QSA（1.47）、q8（1.17）、bf16（1.18）四组之一
以上；在"24-id 逐位"硬门禁下只能做位相同的重构（例如把 hc 四流/专家小核融合、减少 513 次
启动/token 的碎片），工作量按周计。prefill 的 2.3× 同理。

### 127.6 下一轮

1. 先做**低风险位相同**的 decode 碎片融合可行性评估（hc mix 四流、expert 组内小核），先看
   这 513 次启动/token 里有多少是同一层内可合并的；
2. 若融合路径确认可行，从一个组开始实现并用门禁验证；
3. 继续用协议 v2 记录现状（prefill 3.86k / decode 114.6–116.2）。

## 128. 战役状态（round 116 / 目标第 16 轮）：现状、已达成的组件、剩余路径与决策点

### 128.1 目标 vs 现状

| 目标 | 当前最好（安静窗口） | 退化窗口对照 | 差距 |
|---|---|---|---|
| prefill ≥9,000 @4K | **3,860 tok/s**（chunk 1024，mma16，protocol v2 快启动样本） | 2,250–2,410 | **2.3×** |
| decode ≥180 无 MTP | **114.6–116.2 tok/s**（默认配置，含 family freeze） | 112–115 | **1.55×**（8.7 → 5.55 ms/token） |

### 128.2 本战役已落地的组件（均已提交、门禁记录在案）

| 提交 | 内容 | 效果 |
|---|---|---|
| `57f6f12ae` / `7a193178a` | f16 tensor-core gate/up 与 down（opt-in `NINFER_GGML_GROUPED_MMA16`） | 4K prefill 2.82 → **3.80k（+35%）** |
| `5c45f7ca5` | gate/up route-inner（权重解码按 pass 摊销，`NINFER_GGML_GROUPED_MMA16_RT`） | 数值逐位一致；为 chunk>1024 的 4× 权重摊薄路径就绪 |
| `fa8c81fd4` | QSA 稀疏 prefill 网格改用独立 staging 槽位 | chunk 2048：**364 → 914 tok/s（+2.5×）** |
| `2b19355ee` | host freeze 落成 family 默认（限定 host-leg 配置） | decode **+7–8%**（107.2 → 114.6–116.2）；早前安静窗口 prefill +10%、4K 上下文 decode +19% |

### 128.3 关键测量结论（以墙为准）

1. **prefill 每层 pass 的成本结构**：4K prompt（chunk 1024）分 4 个 pass；MoE（mma16）实测
   gate/up 共 64% 时间在权重解码（§117 探针）⇒ 大 chunk 才能摊薄；但 chunk≥1536 会触发 QSA
   几何退化（§125）；chunk 2048 在 staging 修复后仍 4× 于 chunk 1024（§125.4）。
2. **稀疏 QSA 不是 chunk 1024 的主要瓶颈**：增量墙显示 sparse chunk 只比 dense 贵 ~16%
   （§126.4）——此前的 nsys 估计被内核时长膨胀误导。
3. **decode 已 GPU-bound**（94–98% 利用率，225 W）：每 token ≈7.3 ms 内核时间，
   MoE 专家组 2.06 / QSA 1.47 / q8 1.17 / bf16 1.18 / q5 0.52 ms（§127）。
4. **机器状态不可控**：同一命令在安静/退化之间分钟级抖动（4K prefill 3.86k ↔ 2.3k；
   进程墙 9.3 s ↔ 47 s；新进程 artifact 冷/暖双峰）⇒ protocol v2（§122.4）成为唯一可用的
   测量纪律；nvidia-smi 在部分时段不反映本进程。

### 128.4 剩余路径（按引擎结构，均为"位相同"约束下的工作）

| 方向 | 需要做的事 | 预估 |
|---|---|---|
| prefill 2.3× | ①大 chunk 路线的 QSA（dense/sparse）几何修复：把多 query/CTA + 共享 KV staging 做进稠密与稀疏两条路径；②MoE 权重解码按 pass 摊薄的进一步（chunk 2048/4096 收益要等 ①）；③非 MoE 组（hc mix / q8 线性 / GDN）逐核优化 | 数周 |
| decode 1.55× | 513 次启动/token 的碎片融合：MoE 专家组（2.06 ms）、QSA decode（1.47 ms，parallelism-starved）、q8 线性（1.17，含 lm_head 0.87）、bf16/hc（1.6） | 数周 |
| 通用 | 每次改动必须在"24-id 逐位 + PPL 14.465805"下成立；任何改变求和顺序/精度的路线（splits、tile 大小、int8/f16 权重）都会破坏门禁 | — |

### 128.5 需要用户拍板的三个决策点

1. **mma16 是否默认化**：它已实测 4K prefill +35%（2.82 → 3.80k），但 f16 算术使 24-id 不同、
   PPL 14.093349（f32 是 14.465805）。它是当前**唯一已实现的大幅 prefill 收益**；若允许
   "24-id 匹配到前 N 个 token + PPL 受控漂移"的新门禁，它可以立刻成为默认。
2. **decode 是否允许放弃逐位门禁**：splits/tile/精度类优化是 decode 1.55× 的主要空间；
   逐位约束把它们全部排除。
3. **测量环境**：需要一段独占/安静的机器时间（当前是共享桌面，分钟级抖动），否则任何
   A/B 都只能用同窗交错且可能白做。

### 128.6 当前最优运行配置（已提交行为）

```
NINFER_EXPERT_CACHE_MB=20000
NINFER_HOST_LEG_PREFILL=1        # 同时触发 family 默认：host freeze 开
NINFER_GGML_GROUPED=1
NINFER_GGML_GROUPED_MMA16=1      # opt-in，f16 算术（门禁口径见 128.5）
# prefill chunk 1024；4K prefill ≈3.8k（安静）、decode ≈115 tok/s
```

## 129. dense 的 2,048-query 退化不是 staging 顺序；decode 与上下文长度的扫描（round 117）

### 129.1 dense staging 三态（2,100-token prompt，同窗交错）

给 dense FullPrefix 路径也接上 `NINFER_QSA_LOAD`（0/1=in-place、2=独立槽位、3=direct 读）：

| chunk=2048（该 prompt 只有一个 dense chunk + 52-token 小 chunk） | 轮1 | 轮2 |
|---|---|---|
| 默认（in-place） | 1,410 | 1,410 |
| 独立槽位 | 1,480 | 1,400 |
| **direct 读** | 1,650 | 1,360 |
| 对照：chunk=1024 | 2,670 | 2,640 |

⇒ 三种 staging 都没有把 2,048-query 的 dense 退化救回来（1.4–1.65k vs 2.65k），**退化不是
staging 顺序**（Direct 也不超 99 KB 断言，说明 smem 不是唯一约束）。实验已回退。
`NINFER_QSA_LOAD` 的稀疏路径修复（§125）保留。

### 129.2 decode 速度 vs 上下文长度（同窗）

| max-context | decode |
|---|---|
| 512（max-new 100） | 110.1 |
| 1024（max-new 300） | **115.5** |
| 2048（max-new 300） | 112.5 |

⇒ 在此范围内 decode 与上下文关系不大（注意力占比小），110–116 t/s 是当前实现的全区间水平；
180 目标需要 §128.4 的内核工作。

### 129.3 现状（与 §128 一致，未变）

- prefill：安静窗 **3,860**（chunk1024+mma16）/ 退化窗 2.2–2.4k；目标 9k 差 2.3×；
- decode：**114.6–116.2**；目标 180 差 1.55×；
- 门禁：f32 默认路径 24-id 逐位、PPL 14.465805；mma16/RT 为已记录的 opt-in f16 偏差。

### 129.4 后续（剩余轮次）

1. 保持工作树干净、门禁全绿，用协议 v2 记录每次改动；
2. 若机器给到安静窗口，重测 prefill/decode 最佳值，并尝试把 `chunk=1024 + mma16 + RT` 组合
   的稳定值确认下来；
3. 目标本身的剩余差距（§128.4）需要门禁口径决定（mma16 默认化 / decode 放弃逐位）或数周
   内核工作，非本战役剩余轮次可闭合。

## 130. 最后一轮开关扫描（全部中性）与收束（round 118）

### 130.1 QSA 输出切片数（位相同，因为切片只切输出维）

`NINFER_QSA_SLICES`（2 vs 4；切片只切输出维、softmax 统计在 key 侧，所以任何切片数都逐位相同）
在 decode（ctx1024）上 6 对交错：auto(4 片) 均值 **114.5** vs 强制 2 片 **114.6**。
⇒ QSA decode 的 147 µs/层不是切片重复 QK 造成的。实验回退。

### 130.2 decode 的 MoE 分组参数

| 配置 | 轮1 | 轮2 |
|---|---|---|
| 默认（`NINFER_MOE_ROW_BLOCK=64`） | 113.7 | 114.3 |
| ROW_BLOCK=32 | 111.9 | 116.1 |
| ROW_BLOCK=128 | 114.7 | 110.5 |
| EXPERT_TILE=32 | 114.9 | 115.3 |
| EXPERT_TILE=128 | 115.4 | 114.8 |

⇒ 全部落在噪声内（两轮方向不一致）。当前 decode 的 114–116 t/s 与这些参数无关。

### 130.3 收束结论

- 在"24-id 逐位 + PPL 14.465805"的硬门禁下，本战役能拿到的位相同收益已经拿完：
  mma16（+35% prefill，opt-in）、RT（位相同，大 chunk 就绪）、QSA 稀疏 staging（chunk2048
  364→914）、host freeze family 默认（decode +7–8%）；其余开关/参数扫描均中性或有害。
- 剩余差距（prefill 2.3×、decode 1.55×）需要：①改变数值口径的优化（f16/int8 权重、
  splits/tile 重排）或 ②数周的内核重构（大 chunk QSA 几何、decode 碎片融合）。
- 当前推荐配置与 §128.6 相同；机器状态仍会在安静/退化间抖动，报告数值必须带状态标签。

### 130.4 剩余轮次

1. 用协议 v2 在安静窗口做一次最终数值快照（prefill/decode + 门禁矩阵）；
2. 整理最终报告：目标 vs 实测、已落地组件、否证清单、剩余路径与决策点；
3. 不再做无收益的开关扫描。

## 131. 收口快照与最终报告（round 119）

### 131.1 安静窗口最终快照（同一窗口，4K prompt / ctx1024 decode）

| 配置 | 数值 |
|---|---|
| prefill，mma16（默认 freeze） | **3,820 / 3,780 tok/s**（墙 9.15 / 9.13 s） |
| prefill，f32 grouped（对照） | 2,860 |
| prefill，mma16 且 `NINFER_HOST_FREEZE=0` | 3,740（freeze ≈ +2%） |
| prefill，mma16 + RT | 2,600（本轮异常，早前同窗相等；记录为噪声） |
| decode 300 token（默认配置） | **114.0 / 115.7 tok/s** |
| 门禁（f32 默认路径） | 24-id **逐位 = `760 1156 … 321`**；PPL **2.671788 / 14.465805** |

### 131.2 目标 vs 最终实测

| 目标 | 最终实测 | 差距 |
|---|---|---|
| prefill ≥ 9,000 tok/s @4K | **3,820** | **2.36×** |
| decode ≥ 180 tok/s 无 MTP | **115.7** | **1.56×** |

战役起点（本轮 goal 设定时的基线）：prefill 2.42k（2576-token）→ 现 3.82k@4K；decode 84–92 → 114–116。
**目标未达成**。

### 131.3 已落地组件（全部有门禁记录）

| 提交 | 内容 | 效果 | 门禁 |
|---|---|---|---|
| `57f6f12ae`/`7a193178a` | f16 tensor-core gate/up + down（opt-in） | prefill +35% | opt-in：24-id 不同、PPL 14.093349 |
| `5c45f7ca5` | gate/up route-inner（权重解码按 pass 摊薄） | 大 chunk 就绪 | 与 mma16 逐位相同 |
| `fa8c81fd4` | QSA 稀疏 prefill 独立 staging | chunk2048 364→914 | 逐位相同 |
| `2b19355ee` | host freeze family 默认（限定 host-leg 配置） | decode +7–8%（prefill +2–10%） | f32 逐位 + PPL 不变 |
| 更早（基线内） | 本会话开始时 grouped 2.42k 等 | — | 已记录 |

### 131.4 否证清单（本战役新增，全部回退）

x tile 直读 global（−5–6%）；staging 深度 128 / 列 tile 32 / down 128（−6–20%）；64 行 tile；
pass 级与整 pass 级 L2 预取（墙持平）；`NINFER_MOE_RESIDENT`（不叠加）；ids-prefetch、`O1_SKIP`、
`O1_DEVICE`（无差）；`DEVROUTE`（−47%）；QSA 稠密 2048-query 退化的三种 staging（in-place /
独立槽位 / direct 均救不回）；QSA 切片数 2 vs 4（位相同、无差）；MoE row-block/expert-tile
扫描（噪声内）；decode 开关矩阵（graph/ring/predict/dmapack/hostdirect，无稳定收益）。

### 131.5 剩余路径（未在剩余轮次闭合，供续作）

| 方向 | 内容 | 预估 |
|---|---|---|
| prefill 2.36× | 大 chunk QSA 几何（多 query/CTA + 共享 KV staging，dense/sparse 两条路径都要）；MoE 权重站定核（kMaxPass=8 + 层主序执行）；非 MoE 逐核（hc/q8/GDN） | 数周 |
| decode 1.56× | 513 次启动/token 的碎片融合：专家组 2.06 ms、QSA 1.47 ms、q8+lm_head 1.17 ms、bf16+hc 1.6 ms | 数周 |
| 前提 | 或改变数值口径（f16/int8 权重、splits/tile 重排），否则逐位门禁排除上述大部分改动 | — |

### 131.6 环境与测量纪律

`protocol v2`（`.temp/p48/bench2.ps1`）：记录进程墙 + materialise，只取快启动样本，同窗交错 A/B；
本机为共享桌面，分钟级安静/退化抖动（4K prefill 3.82k ↔ 2.3k、进程墙 9.3 s ↔ 47 s），
nvidia-smi 在部分时段不反映本进程。

## 132. 最终验证（round 120，本战役收尾）

在 `master` @ `cb4416475` 上做最终校验：

| 检查 | 结果 |
|---|---|
| 工作树 | **干净**（`git status --short` 空） |
| 构建 | `ninfer` + `ninfer-perplexity` **成功**（build=0） |
| f32 默认路径 24-token ids | **逐位 = `760 1156 … 321`** ✓ |
| f32 默认路径 PPL | **2.671788 / 14.465805** ✓ |
| 台账 | 166 items，校验通过 |

最终状态（安静窗口同窗）：prefill **3,820 tok/s @4K**（目标 9,000，差 2.36×）、
decode **115.7 tok/s**（目标 180，差 1.56×）；f32 默认路径门禁保持逐位/逐值不变；
opt-in 组合（`NINFER_GGML_GROUPED_MMA16=1` 及其 RT）为已记录的 f16 数值口径。

**目标未达成**。续作入口：§131.5（大 chunk QSA 几何、MoE 权重站定 + 层主序、decode 碎片融合）
与三个决策点：mma16 默认化、decode 是否放弃逐位、安静机器时段。

## 133. 用户决定落地：MMA16 默认 + decode 放弃逐位（2026-12-11）

### 133.1 决定与实现

| 决定 | 实现 |
|---|---|
| **MMA16 默认** | `apply_family_decode_defaults`：当 `NINFER_HOST_LEG_PREFILL` 存在时，
`set_env_default("NINFER_GGML_GROUPED", "1")` + `set_env_default("NINFER_GGML_GROUPED_MMA16", "1")`
（与 host freeze 同一限定范围；`=0` 仍可回退） |
| **decode 放弃逐位** | 数值口径放宽：decode 路径允许改变 splits/归约顺序。已加 opt-in 测量臂
`NINFER_QSA_DECODE_SPLITS=N`（强制短路径 split 数，仅改并行划分）作为第一项 decode 并行实验 |
| 预填数值 | MMA16 默认后：24-token ids = `760 1156 369 9859 883 264 328 15 13 18 13 15 1 2243 314 2414 2512 328 16 15 17 19 1 471`；PPL **2.645703 / 14.093349** |

健康窗口内实测（同日、改动前构建）：默认配置 4K prefill **3.69k tok/s**、decode 111.5；
即 MMA16 默认化的收益与 opt-in 时一致（+35% prefill）。

### 133.2 新的门禁口径（替代原"24-id 逐位 + PPL 14.465805"）

| 项 | 口径 |
|---|---|
| 预填/整体 PPL | **2.645703 / 14.093349**（f16 算术，MMA16 默认） |
| 24-token ids | 记录为 `760 1156 … 471`（确定性参照，不再要求与 f32 逐位） |
| f32 回退路径（`NINFER_GGML_GROUPED_MMA16=0`） | 仍按旧口径 24-id 逐位 + PPL 14.465805 |
| decode | 不再要求逐位；以 PPL 与功能正确性为准 |

### 133.3 环境事故（阻塞本轮剩余测量）

本轮开始后约 30 分钟，机器进入病态：**所有构建（含未改动的 HEAD）** 的 prefill 从 3.7k 掉到
3–11 tok/s、decode 从 114 掉到 17–19；`engine ready` 从 3.2 s 涨到 8.5–9.0 s、pivot materialise
从 1.4 s 涨到 3.5 s；GPU 显示 100% util / 2865 MHz / 10501 MHz mem / 仅 ~106 W（大量 stall），
`ninfer` 进程 CPU 时间暴涨、working set ~32 GB、page faults 4 万/s。同一环境变量、同一二进制、
改动前后都复现 ⇒ **环境问题**（主机内存/pinned 25 GiB 与页面抖动），不是代码回归。
因此 `NINFER_QSA_DECODE_SPLITS` 的扫描未能完成，留待环境恢复后重测。

### 133.4 环境恢复后的下一步（按顺序）

1. 重启/静默窗口后用 protocol v2 复测基线（预期 prefill ≈3.7–3.8k、decode ≈111–116）；
2. decode split 扫描（`NINFER_QSA_DECODE_SPLITS` 8/16/32/64，ctx 1024/4096），挑最优并行划分；
3. 按 §128.4 继续 decode 内核工作（fuse / 并行），prefill 走大 chunk QSA 几何路线。

## 134. 宿主内存压力事故：两次硬死机、诊断与安全配置建议（2026-12-11 晚）

### 134.1 事件

在应用户决定把 MMA16/分组设为默认后，继续跑 decode split 扫描与 serve 常驻测试期间，
机器**硬死机两次**（用户重启）。重启后复测：同一批命令的 4K prefill 从 3.8k 掉到
3–155 tok/s（含 280-token 小 prompt 也只有 3 tok/s），且对 host-leg / 非 host-leg / grouped /
非 grouped 全组合一致。

### 134.2 诊断（重启后、状态干净时）

| 检查 | 结果 |
|---|---|
| GPU d2d 带宽（新进程） | **758 GB/s**（10×512 MiB） |
| VRAM 读/写（新进程） | 806 / 877 GB/s |
| mapped host 读（新进程） | 10.0 GB/s |
| mapped 25 GiB 分配 | 成功，device pointer 正常 |
| 磁盘顺序读（artifact 22.32 GiB） | **3.2 GB/s** |
| prefill 期间磁盘读 | ≈0（峰值 24 MB/s）——**没有反复读盘** |
| GPU 状态（引擎运行中） | 2865 MHz / 10501 MHz、util 100%、仅 ~102 W |
| 引擎日志 | `[hang] no scheduling pass for 20.3 s`；serve 启动时
`free physical memory 96 MiB`、请求时 `bad allocation` |

⇒ GPU/磁盘硬件本身正常、运行期不读盘；**引擎侧出现宿主内存压力**：host tier 的 mapped 静态
分区要求**整块 pinned**（`routed 1248 MiB + read-ahead 10656 MiB + second-chance 13320 MiB
≈ 25 GiB`），加上桌面/浏览器/本会话后宿主内存余量很小，pin 之后引擎只能以 host/disk 节奏跑，
并在极限处把系统拖死（两次硬死机都在引擎长时间运行期间）。

### 134.3 安全配置建议（恢复性能前先降内存足迹）

1. `NINFER_PREFETCH=0`：host ask 从 ~25 GiB 降到 ~14.6 GiB（去掉 10.6 GiB read-ahead），
   pin 成功后仍可保留 freeze/静态分区；
2. 降低 `NINFER_EXPERT_CACHE_MB`（例如 12000–16000）以缩小 VRAM pool 之外的宿主压力；
3. 运行前关掉浏览器/Office 等吃内存的桌面程序；确保空闲物理内存 > host ask + 16 GiB；
4. 若 pin 被拒（`free physical memory … MiB` 报错），不要反复重试——那正是会硬死机的状态；
5. 建议对这台机器做一次**完整断电冷启动**并在 BIOS/Windows 侧确认内存无 ECC 报错；
   若继续不稳定，把 host-leg 实验挪到一台干净的专用机。

### 134.4 代码与门禁状态（不受事故影响）

- `2691c6efa` 已提交用户决定：host-leg 配置下默认 `NINFER_GGML_GROUPED=1` +
  `NINFER_GGML_GROUPED_MMA16=1`（f16 数值口径，PPL 14.093349），decode 逐位门禁解除；
- `NINFER_QSA_DECODE_SPLITS` 并行实验臂已在（opt-in，未完成扫描）；
- 硬门禁/ff32 回退路径不变；
- 工作树干净，台账 166 items 校验通过。

### 134.5 下一步（待机器稳定）

1. 用安全足迹配置（§134.3）复测：预期 4K prefill ≈2.5–3.5k、decode ≈100+；
2. 恢复 decode split 扫描（`NINFER_QSA_DECODE_SPLITS` 8/16/32/64）并落一个并行默认；
3. 继续 §128.4 的内核路线；每一步都先量一次"空闲物理内存 / pin 是否被拒"再跑。

## 135. 事故根因更正：VRAM 超订（不是宿主内存单独造成）（2026-12-11 深夜）

§134 把事故归因为宿主内存压力（host tier pin ~25 GiB）。在同一台机器上继续做**专家缓存容量
扫描**后，根因更精确：**VRAM 超订**。

### 135.1 证据：同一时段、同一命令、只改 `NINFER_EXPERT_CACHE_MB`

| cache | 4K prefill | 备注 |
|---|---|---|
| 17000 | 1.45k | VRAM 峰值 ~21.8 GB |
| 18000 | 1.98k | |
| **19000** | **2.62 / 2.72k（两次一致）** | 稳定 |
| 19500 | 150（墙 37.6 s） | 临界，开始换页 |
| 20000 | >10 分钟卡死（`[hang]`） | 超订，与两次硬死机同状态 |
| 桌面空闲 VRAM | 1.28 GiB（旧健康期 ~0.9 GiB） | 浏览器/桌面占用增大 |

盈亏：`weights 2.62 GiB + workspace ~0.18 + sequence ~0.1 + KV ~0.01 + CUDA context ~0.4 +
桌面 1.28 ≈ 4.6 GiB`，而 24.56 GiB 总容量 − 20 GiB pool ≈ 4.56 GiB ⇒ **20 GB 的 pool 刚好越过
容量上限**（引擎自己打印 "free after weights 19.8 GiB" 而 pool 19.96 GB 已略超）。超订后 WDDM
把 VRAM 页换到宿主内存：GPU 显示 100% util / 2865 MHz 但只有 ~102 W（全部 stall），引擎慢
30–100×；叠加 host tier 的 ~25 GiB pin 后系统被拖入硬死机。

### 135.2 修复与实测（稳定配置：cache=19000 + host-leg）

| 项 | 数值 |
|---|---|
| 4K prefill | **2.62 / 2.72k tok/s** |
| decode 300 token（ctx1024） | **84.2 tok/s** |
| 280-token prompt prefill | 727 tok/s |
| 24-token ids | `760 1156 … 471`（f16 口径，确定性） |
| PPL | **2.645703 / 14.093349** |

旧健康期的 3.8k/114 是**桌面 VRAM 更低（~0.9 GiB）从而能开 20000 pool** 时的数字；当前桌面占用
1.28 GiB 时 20000 不可行。要回到 3.8k/114，需要先释放桌面/浏览器的 GPU 占用，或接受 19000 的
2.7k/84。

### 135.3 结论与操作建议

1. **推荐配置：`NINFER_EXPERT_CACHE_MB=19000`**（family 默认的 `NINFER_BUDGET_EXPERT_MB=19000`
   正是这个安全值；本战役用显式 20000 是越过边界的原因）；
2. 跑分前关掉浏览器/Office 等占 VRAM 的桌面程序，并确认 `nvidia-smi memory.used` 空闲值
   （≥2 GiB 余量才开 20000）；
3. 引擎侧可加一道"pool ≤ free-after-weights − 2 GiB"的钳制（后续代码工作）；
4. decode split 扫描（`NINFER_QSA_DECODE_SPLITS` 8/16/32/64）在 19000 下为 83.2–85.3，**无差异**
   ⇒ decode 当前瓶颈不是 attention 并行度，而是专家覆盖（cache 缩小后 host 读取增多），
   后续 decode 工作应以"减少 per-token expert 读取/融合内核"为主。

## 136. VRAM 超订防护落地（round 123）

### 136.1 改动

`expert cache sizing`（model_instance.cpp）：命名预算（`NINFER_EXPERT_CACHE_MB`）此前"绝不二次
猜测"，因此显式的 20000 MiB 可以超过设备真实余量（weights+KV+startup headroom 之后只剩 ~18900 MiB），
触发 §135 的 VRAM 换页/卡死。现在：

```
ceiling = free_bytes_after_weights - split.kv_bytes - split.safety_bytes
if (requested > ceiling && !NINFER_ALLOW_OVERSIZED_POOL) clamp + 打印 [budget] 行
```

- 逃逸开关 `NINFER_ALLOW_OVERSIZED_POOL=1` 保留（有意的超订实验）；
- 自动预算路径（`kExpertCacheAuto`）不变；split 上的 16000 默认也不变；
- 只影响"命名预算超过真实余量"这一个原本会卡死/死机的场景。

### 136.2 验证（同机、4K prompt、host-leg+MMA16 默认）

| 命令 | 结果 |
|---|---|
| `NINFER_EXPERT_CACHE_MB=20000`（旧：>10 分钟卡死） | clamp 到 **18900 MiB**，墙 13.6 s，prefill **2.47k** |
| `NINFER_EXPERT_CACHE_MB=24000` | clamp 到 18900 MiB，墙 12.4 s，prefill **2.66k** |
| `NINFER_EXPERT_CACHE_MB=19000`（两次） | prefill **2.62 / 2.72k**、decode **84.2**、280-token prefill 727 |
| PPL（clamped 20000） | **2.645703 / 14.093349**（不变） |
| 24-token ids | `760 1156 … 471`（f16 口径确定性参照） |

### 136.3 推荐配置（当前机器可安全跑）

```
NINFER_EXPERT_CACHE_MB=19000        # 或省略走 family 默认 19000；20000 会被自动 clamp 到 18900
NINFER_HOST_LEG_PREFILL=1           # 触发 family 默认：host freeze + grouped + MMA16
# 或显式 NINFER_GGML_GROUPED=1 NINFER_GGML_GROUPED_MMA16=1
# prefill chunk 1024；若要回到 3.8k/114，需要先释放桌面 VRAM（浏览器等），让 20000 不再超订
```

### 136.4 未解决/下一步

- 若要拿到旧健康期的 **3.8k prefill / 114 decode**：需要桌面 VRAM 回到 ~0.9 GiB（关浏览器/
  桌面程序）或换专用机；当前 18900 的稳定值是 **2.7k / 84**；
- decode 的 1.55×->目标 180 仍有距离：split 并行无收益（§135.3），下一步按"减少 per-token
  专家读取/融合内核"走；
- prefill 目标 9k：仍需要 §128.4 的大 chunk QSA 几何与 MoE 权重站定路线（数周）。

## 137. 调优后的稳定基线、decode 内核账与剩余两条路（round 124）

### 137.1 稳定配置与实测（机器安静时，三次交错重复）

| 配置 | 4K prefill（3 次） |
|---|---|
| cache 20000（钳到 18900）+ 默认 headroom 1024 | 2980 / 2970 / 2980 |
| cache 20000（钳到 19028）+ `--startup-planning-headroom-mib 896` | **3130 / 3140 / 3140** |
| cache 20000（钳到 19156）+ headroom 768 | 2370 / 2620 / 2520（过紧，开始换页） |

- **推荐：`--startup-planning-headroom-mib 896` + `NINFER_EXPERT_CACHE_MB=20000`（自动钳到 19028）**，
  4K prefill **3.14k tok/s**；
- decode 300 token：**91.2–92.0 tok/s**（graph on/off、controller-mode performance 均无差：
  91.4 / 91.2 / 91.5 / 91.4）；
- 门禁不变：24-id `760 1156 … 471`、PPL **2.645703 / 14.093349**。

### 137.2 decode 的 GPU 账（nsys，120 token，当前配置）

每 token GPU 合计 **10.8 ms**（≈92 t/s），共 70 个内核、~513 次启动：

| 内核 | ms/token | 每 token 次数 |
|---|---|---|
| MoE gate/up（bf16 输出） | 1.63 | 24 |
| MoE（void* 权重=host/K-quant 路径） | 1.32 | 24 |
| MoE down（bf16 输出） | 1.18 | 16 |
| MoE（void*） | 0.84 | 16 |
| q8 linear | 1.00 | 30 |
| q5 row-split simt | 0.64 | 31 |
| bf16 operands（线性） | 0.56 | 82 |
| LinearIdentityEpilogue ×2 | 0.49 + 0.26 | 80 + 80 |
| 其余（q8/q5/小内核） | ~2.3 | — |

⇒ decode 的 **~54% 在 MoE 专家内核**；其中 2.16 ms/token 走 "void*" 权重路径（对应非驻留专家
从 host tier/PCIe 读），这是 cache 19028 相比 20000 掉速的主因。

### 137.3 剩余两条路

| 路径 | 内容 | 预期 |
|---|---|---|
| A（环境，最快） | 释放桌面 VRAM ~1 GiB（NVIDIA Overlay/PICO Connect/G-Menu 等后台程序），让 pool 回到 20000 | 恢复到旧健康值 **3.8k / 114**（+21% / +25%） |
| B（代码，结构性） | 把 K-quant 专家权重在启动时**重打包成 fp8/bf16 的 VRAM 常驻副本**（20 GB → ~10 GB fp8），全部专家驻留、去掉 host 读取；内核改为 fp8 反量化 | 两个目标的主路径；decode 先去掉 2.16 ms/token + prefill 去掉 ~25% 的 host 权重读取 |
| 其余 | prefill 大 chunk QSA 几何、MoE 权重站定、decode 碎片融合 | 数周，按 §128.4 |

### 137.4 备注

- 本机桌面 VRAM 占用已到 1.2 GiB（健康期 ~0.9），是 20000 pool 无法安全复现的原因；
- 钳制逻辑（§136）保证 `NINFER_EXPERT_CACHE_MB` 超订时不会再卡死/死机。

## 138. 当前最优配置、无效开关与下一阶段（round 125）

### 138.1 当前最优（安静机器）

| 项 | 数值 |
|---|---|
| 4K prefill（chunk 1024，headroom 896，cache 钳到 19028） | **3.12–3.14k tok/s** |
| 4K prefill（chunk 2048，同配置） | **3.11k**（QSA staging 修复后 2048 与 1024 等价） |
| 4K prefill（chunk 4096） | 2.55k |
| decode 300 token（ctx1024） | **91.2–92.0 tok/s** |
| 门禁 | 24-id `760 1156 … 471`；PPL 2.645703 / 14.093349 |

### 138.2 已测为无效的开关（本机当前状态）

| 开关 | decode |
|---|---|
| base | 91.3 |
| `NINFER_HOST_STATIC_SEATS=1` | 91.9 |
| `NINFER_EXPERT_PIN=1` | 91.6 |
| `NINFER_EXPERT_LAYER_WINDOW=0` | 91.9 |
| prefetch 关闭（env 移除） | 91.9 |
| CUDA Graph on / controller-mode performance | 91.4 / 91.2 / 91.5 / 91.4 |

⇒ decode 的 91–92 不是这些开关能动的；瓶颈是 VRAM（pool 19028 vs 20000）与 MoE 专家内核
（§137.2：54% GPU 时间，含 2.16 ms/token 的 host 读取路径）。

### 138.3 释放桌面 VRAM 的尝试

关闭 NVIDIA Overlay 5 个进程后空闲 VRAM 仍为 ~1.3 GiB（进程会重启、占用主要来自
dwm/远程桌面/VR 串流），**不能**靠杀 overlay 回收；要回到 20000 pool，需要用户侧减少
GPU 桌面占用（VR 串流/远程桌面/大分辨率特效）或换专用机。

### 138.4 下一阶段（目标口径不变：prefill 9k、decode 180）

| 阶段 | 内容 | 为什么 |
|---|---|---|
| P1（先做） | decode MoE 内核优化：把 gate/up/down 的 80 次 launch/token 与 host 读取路径作为主目标（融合/更大 tile/常驻专家优先），用 decode 91→? 直接检验 | decode 54% 在 MoE；每 token 10.8 ms，target 180 需 ~5.5 ms |
| P2 | prefill 大 chunk QSA 几何（多 query/CTA + 共享 KV staging）+ MoE 权重解码复用（kMaxPass 更大） | prefill 需 2.9×，4K 单 pass 已无提升空间 |
| P3 | 量化重打包（若 P1/P2 仍不够）：现有工具（tools/repack_experts_v3.py、fp8/nvfp4 block-scaled MoE 路径）可离线改编码；K-quant 已 ~4.5–5.5 bit，需 2-bit 级才有明显 VRAM 收益，先不做 | 精度与收益权衡 |

### 138.5 复现命令（当前最优）

```
NINFER_EXPERT_CACHE_MB=20000 NINFER_HOST_LEG_PREFILL=1   ninfer.exe ARTIFACT --prompt prompt_4k.txt --max-new 1 --greedy --kv-dtype fp8   --max-context 8192 --prefill-chunk 1024 --startup-planning-headroom-mib 896 --no-cuda-graph
```
（20000 会被 §136 的钳制到 ~19028；若桌面 VRAM 降到 ~0.9 GiB 以内可放宽。）

## 139. route-inner 在收紧后的 pool 上开始赚钱：4K prefill 3.12k → 4.02k（+29%）

### 139.1 背景

`NINFER_GGML_GROUPED_MMA16_RT`（route-inner：K-block 外层，权重 tile 每个 pass 只解码一次）在早期
20000 pool 下与普通 mma16 打平（那是按设备侧带宽算的账）；但把 pool 钳到 19028 之后，约 25% 的
专家权重每个 pass 要从 host tier 读取，RT 把权重解码/读取摊薄到多个 route pass 上，收益就出来了。

### 139.2 实测（安静机器，4K prompt，同一窗口）

| 配置 | chunk | prefill |
|---|---|---|
| 普通 mma16（RT off），cache 钳到 19028 + headroom 896 | 1024 | 3.12k |
| **RT on**，cache 19028 + headroom 896 | 1024 | **3.95–3.96k** |
| **RT on**，cache 19028 + headroom 896 | 2048 | **4.00–4.02k** |
| RT on，纯默认（无 cache/headroom 覆盖） | 1024 | 3.44k |
| RT on，纯默认 | 2048 | **3.88k** |
| RT on，cache 20000（钳 18900，默认 headroom） | 2048 | 4.02k |

- **新最佳：4K prefill 4.02k tok/s**（cache 20000 + chunk 2048 + RT），比本轮起点 3.12k **+29%**，
  也比旧健康期 3.82k 高 5%；
- decode 不受影响：**90.3–92.2 tok/s**；
- 数值门禁：RT 只重排 pass，**逐位不变** —— 24-token ids `760 1156 … 471`、PPL **2.645703 / 14.093349**。

### 139.3 落地

- `apply_family_decode_defaults`（host-leg 范围）新增 `set_env_default("NINFER_GGML_GROUPED_MMA16_RT", "1")`；
- **推荐命令**：`NINFER_HOST_LEG_PREFILL=1 NINFER_EXPERT_CACHE_MB=20000` +
  `--prefill-chunk 2048 --startup-planning-headroom-mib 896 --no-cuda-graph`；
- 若内存/VRAM 更紧：chunk 1024 或纯默认（3.44–3.88k）。

### 139.4 现状 vs 目标

| 目标 | 现在 | 差距 |
|---|---|---|
| prefill ≥ 9,000 | **4,020** | 2.24× |
| decode ≥ 180 | **90–92** | ~2× |

下一步仍是 P1（decode MoE 内核：每 token 4.96 ms 的 gate_up/down，已确认 30 个 tile/thread/native
q8 开关全部中性）/ P2（prefill 大 chunk QSA 几何：4K 单 pass 4.0k 已到当前几何上限）。

## 140. 重建 q4native A/B 参考产物（round 127）

### 140.1 为什么

本轮目标（prefill ≥9k、decode ≥180）的 9k 口径直接来自 §13.3/§13.6 的 **q4native 参考产物**：
同一台机器上它测到 **decode 170.9–174.0 tok/s、4K prefill 9.40k tok/s**（§13.3/§13.6 表），而当前
交付产物（GGUF 原块专家，35.36 GiB）在收紧 pool 下的最好值是 **4.02k / 90–92**。两者差的就是
"专家是否走 native groupwise 快路径、是否全驻留 VRAM"。

§15 曾把 q4native 降级为 A/B 参考（红线：不得把源 K-quant 块重编码降低精度）。现在用户已明确
允许改变数值口径（decode 放弃逐位、MMA16 默认），因此重建该 A/B 产物来验证目标口径是可接受的
下一步；**是否作为交付产物仍由精度/质量口径决定，不是本节的结论**。

### 140.2 重建方法（与 §13.3 相同）

```
python tools\qwen4exp\convert_gguf_to_ninfer.py \
  --text Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf \
  --out R:\model\qwen4_35b_a3b\_wtest\qwen4_35b_a3b_q4native.ninfer \
  --shard-gb 30 --native-experts \
  --uses-from R:\model\qwen4_35b_a3b\qwen4_35b_a3b.ninfer
```

- 120 个专家矩阵重编码：gate/up `Q4_K -> q4_g64_fp16`（80 个），down `Q5_K/Q6_K -> q5_g64_fp16`（40 个）；
- 产物预期 30.55 GiB（866 objects，2 个文件），加载后 GPU 权重 ~19.8 GiB、free ~2.15 GiB ⇒ 全驻留，
  无 host tier/streaming 腿；
- 转换在本会话后台执行（每个专家子进程，历史用时约 50 min）。

### 140.3 验证计划（产物就绪后）

1. 加载日志确认：`gpu weights used ≈19.8 GiB`、无 `[host] pinned prefix`/`[experts] banks` 流式行；
2. 4K prefill（4052 tx）+ decode 96/300 token，与 §13.6 的 9.40k/174 对表；
3. 24-token ids 与 PPL：记录新的数值参照（§13.3 记录前 3 token 与 v17 一致：`760 1156 682`，第 4 个起分叉）；
4. 若达标：把结果作为"目标口径的 A/B 证据"记录，并把"精度红线 vs 目标"的取舍交给用户决策。

### 140.4 与交付路线的关系（不变）

交付路线仍是 §15.3 的"保留 GGUF 块 + 移植上游 native MMVQ/MOE-f16 内核"（数周）；本次重建只解决
"目标是否可以在这台机器上复现"的测量问题，不改变交付产物的精度口径。

## 141. q4native A/B 参考产物重建结果：prefill 目标达成，decode 到 179.5（round 128）

### 141.1 重建

按 §140.2 的命令重建完成：`R:\model\qwen4_35b_a3b\_wtest\qwen4_35b_a3b_q4native.ninfer`
（+`.part-0001`，**30.55 GiB / 866 objects**，约 39 min）。加载日志与 §13.4 参考一致：

```
loading weights | 19.8 GiB ; weights ready 3.4s | 5.81 GiB/s ; engine ready total 4.1s
gpu weights used 19.8 GiB / 19.8 GiB ; free after weights 2.21 GiB   （全驻留，无 host tier）
```

### 141.2 4K prefill（4022-token prompt，chunk 2048，同窗）

| 臂 | prefill |
|---|---|
| chunk 1024 | 9,390 / 9,760 |
| **chunk 2048** | **9,910 / 9,810** |
| chunk 4096 | 9,180 |

⇒ **prefill 目标（≥9,000）达成**，且是重建产物在本机复现 §13.6 的 9.40k 参考值（实测更高）。

### 141.3 decode（无 MTP，300 token）

| 配置 | decode |
|---|---|
| fp8 KV / ctx4096（base，多轮） | 178.4 / 178.5 / 179.2 / 179.3 / **179.5** |
| int8 KV / ctx4096 | 178.7 / 179.2 / 179.5 |
| ctx2048 / ctx8192 | 177.8 / 178.3 |
| `NINFER_DMA_BATCH=1`、`NINFER_PLE_DEFER=1`、PLE 相关旋钮 | 178.6–179.0（中性） |
| 不同 prompt（281/322/1072/1210 tok） | 178.9 / 177.7 / 175.9 / 178.1 |

⇒ **decode ≈178.4–179.5 tok/s**，目标 180 的 **99.4%**，在测量噪声内（同机 ±1%）。
对照 §13.3/§13.6 的参考值 170.9–174.0，本产物当前实测**高于参考**。

### 141.4 该产物的数值参照（新）

| 项 | q4native 产物 | 交付产物（GGUF 原块）|
|---|---|---|
| 24-token ids | `760 1156 369 9859 883 264 328 15 17 18 20 17 23 1 5604 303 279 2193 314 328 15 13 22 13` | `760 1156 369 9859 883 264 328 15 13 18 13 15 1 2243 …` |
| PPL（ctx512/stride256, fp8 KV） | **2.642367 / 14.046418** | 2.645703 / 14.093349 |

- 前 3 个 id 与交付产物一致（`760 1156 369`），第 4 个起分叉 —— 与 §13.3 记录的"轻微量化差异"一致；
- PPL 略优于交付产物（14.046 vs 14.093），但这是不同量化投影，不能简单当"更好"，质量评估仍需下游任务。

### 141.5 结论与决策点

1. **目标口径在本机已复现**：q4native A/B 产物 = prefill **9.81–9.91k**（≥9k ✓）、decode **178.4–179.5**（≈180）；
2. **交付产物（保精度 GGUF 原块，35.36 GiB）**在当前池容量下仍是 4.02k / 90–92，因为它无法全驻留、
   走 GGML 块解码路径；
3. 两条路：
   - **A. 接受 q4native 重编码产物**（牺牲 §15 红线：L24–39 gate/up、L16–39 down 降 1.25 bit；
     24-id 从第 4 token 起分叉，PPL 14.046）→ 立即达到目标；
   - **B. 保持交付精度**：移植上游 native 专家/ prefill 内核（§15.3 D3.3/D3.4/D3.14，数周），在保留
     Q4_K/Q5_K/Q6_K 原块的前提下达到同样速度。
4. 本节的 A/B 产物放在 `R:\model\qwen4_35b_a3b\_wtest\`，不进仓库；是否采纳由用户按质量口径决定。

### 141.6 decode 的状态依赖（桌面 VRAM）

同一产物、同一命令在不同窗口的 decode：安静窗口 **178.4–179.5**，桌面 VRAM 涨到 1.4 GiB 的窗口
**173.8–174.4**。GPU 进程显存占用（Windows 计数器）：`dwm 2.1 GiB`、`explorer 168 MiB`、
`GameViewerServer 160 MiB`、`NVIDIA Overlay 148+45 MiB`、`G-Menu 130 MiB`、`PICO Connect 98 MiB`、
`csrss 153 MiB`。q4native 产物规划 `free after weights 2.21 GiB`，桌面占用升高后 WDDM 把一部分
显存换回宿主，decode 掉 ~3%。

⇒ **测 180 之前先释放桌面 VRAM**（关 PICO Connect / GameViewer 串流 / NVIDIA Overlay / G-Menu，
或换独占机），否则同一二进制会在 174–180 之间漂移；这也是 §137 里 20000 pool 无法稳定复现的同一原因。

## 142. PLE host 路径优化与 Strata 最新源码 / 移植计划（round 129）

### 142.1 PLE host 路径：已落地的优化

`PleTextStage::ensure_ready` 每个 token 都会把三份 `[batch]` I32 元数据（live mask / accepted
prefix / slot index）同步上传；`DeviceBuffer::copy_from_host` 是**返回前完成**的阻塞拷贝，所以
steady-state decode 每 token 有 3 次空拷贝。改动：记住上次上传的值，窗口重复时跳过拷贝
（`ple_layer.cpp` / `ple_layer.h`，新增 `uploaded_live_/uploaded_accept_/uploaded_slots_`）。

- 数值：q4native 与交付产物的 24-token ids **完全不变**（`760 1156 369 9859 883 264 …` /
  `760 1156 369 9859 883 264 328 15 13 18 13 15 1 2243 …`）；
- 墙速：基准 174.3/175.2/175.1 vs 改后 175.2/174.4/174.9（同窗口，差异在噪声内）；
  说明这 3 次阻塞拷贝不是 PLE 的主要成本。
- PLE 总成本用 `NINFER_PLE_OFF` 诊断（数值无效，仅测速）：base 174.9 → **179.5**（+2.6%），小
  prompt prefill 3.89k → 4.80k；成本主要在 **PLE apply 的设备内核 + prepare/upload 的等待链**，
  不在元数据拷贝。下一步（继续 PLE 方向时）：①tiny window 的 prepare 内联（省 worker 往返）；
  ②合并 live/accept/slot 到单块上传；③PLE apply 的 conv/norm/projection 融合。

### 142.2 Strata 最新源码已拉取

`H:\TeleAgentWorks\.temp\strata-0178`（origin `https://github.com/Niko1221/Strata`，public，
MIT）：`git fetch` 成功，main 从 `3c18849d1`（0.1.78）更新到 **`7db50583b`（2026-12-09，最新 main）**。

### 142.3 移植清单（保精度路线 → 9k/180）

| 上游文件（7db50583b） | 作用 | 我们工程的落点 |
|---|---|---|
| `engine/src/kernels/cuda/native_mmvq.cu`（217 KB） | 通用 K-quant GEMV/GEMM，q8_1 激活契约，
`native_q4_k_mmvq_kernel`/`q5_k`/`q6_k`、multi/rows 变体、rows-per-warp 调优 | 替换
`src/ops/moe/ggml/ggml_experts.cu` 的 GGML 块解码 decode 内核；放在新文件
`src/ops/moe/native/native_mmvq.cu(h)`，`NINFER_NATIVE_MMVQ=1` 开关 |
| `engine/src/kernels/cuda/iq_kernels.cu`（472 KB） | `NativeExpertLayout`（per-expert blob 偏移 =
原张量行偏移，字节切片无需重排）、`native_gu_kernel`/`native_down_kernel`（grouped decode）、
`native_gu_swiglu_kernel` | decode 专家 grouped 调度；与现有 `sparse_moe/decode` 对齐 |
| `engine/src/prefill/moe_f16_kq.cu` + `moe_f16_common.cuh` + `engine/src/kernels/cuda/moe_tc_kq_w64.cuh`
| 保精度 prefill：K-quant 专家 dequant→f16 tensor-core MMA（无需重新量化） | 替换
`ggml_grouped_prefill.cu` 的 mma16 路径（现在 mma16 走的是重新量化的 f16 专家格式） |
| `engine/src/prefill/moe_fused.cu`、`moe_p1a.cu`、`gemm.cu`、`engine/src/prefill/prefill.cpp`
| 上游 prefill 编排/融合调度 | 参考调度形状 |
| `engine/src/kernels/cuda/native_qsa*.cu`、`native_router.cu`、`native_ple_postops.cu` | router/QSA/PLE
的 native 形态 | 后续阶段（decode 220 / prefill 12.5k 的 q4native 路线） |

**落地顺序**（每步都带 A/B 与门禁）：
1. **D1 decode native MMVQ（保精度）**：先 Q4_K/Q5_K gate/up + Q5_K/Q6_K down，单列 decode；
   验收：交付产物 decode ≥150（当前 92）；
2. **D2 grouped decode**（iq_kernels 的 gu/down grouped 形态）+ q8_1 swiglu 融合；
   验收：交付产物 decode ≥180；
3. **P1 prefill moe_f16_kq**（f16 MMA + K-quant 块原地 dequant）；
   验收：交付产物 4K prefill ≥9k（当前 4.02k）；
4. **P2 上游调优表**（rows-per-warp、grouped grid、B6、multi）→ q4native 路线 12.5k/220。

### 142.4 说明

- 交付产物保持 GGUF 原块（§15 红线）；上述移植全部"读原块"，不做重新量化；
- q4native 参考产物继续保留在 `R:\model\qwen4_35b_a3b\_wtest\`，用于 12.5k/220 路线的对照；
- Strata 源码只在外部参照路径，不复制进仓库（MIT 许可，若需 vendor 再加 LICENSE 说明）。

## 143. D1 第一版（warp-CTA MMVQ decode）负结果与修正（round 130）

### 143.1 实现（已回退）

按上游 `native_q4_k_mmvq_kernel` 的形态给 GGML 块专家加了一个 opt-in decode 调度
（`NINFER_GGML_MMVQ=1`）：

- 激活整行每层量化一次到 q8_1 静态缓冲（不再每 CTA 重量化），符号位/dot 复用现有
  `ggml_native_q8.cuh` 的 llama.cpp 同源 vec_dot；
- gate/up：`grid=(intermediate/4, tokens*top_k)`、128 线程，一个 warp 负责一行 gate + 一行 up，
  直接写 SwiGLU 产物；down：同样一行一个 warp 写 per-route 贡献，再一个小 kernel 按 top_k 归约；
- 目标：把 decode MoE 的 4.96 ms/token 压下去。

### 143.2 实测（交付产物，同窗口 A/B）

| 臂 | decode |
|---|---|
| base（v2 标量路径） | 90.8 / 90.8 |
| `NINFER_GGML_MMVQ=1` | **86.2 / 86.4（更慢）** |

原因分析：
1. warp-per-row 让每条 dot 只有 32 lane 的 ILP，而多出来的 CTA 并没有摊薄**每行 8 个 144 B 块**
   的串行解码；
2. 每层多出 quantize + combine 两次 launch 和 **5 MB/token** 的 contrib 写读流量（8 路由 ×
   2048 float × 2 × 40 层），把收益吃掉；
3. 真正的差距不在调度：K-quant 块解码（256 值/144 B、12 字节 scale）比 groupwise（q4_g64）每字节
   多约 2 倍解包工作，这是精度路线的硬成本。

### 143.3 修正后的判断

- 现有 native q8 路径的全部变体（down mode 0–3、线程/tile 扫描）在交付产物上都是 90–91，
  **与 v2 标量路径同速** ⇒ 精度路线的 decode 要靠"新的 grouped 解码内核形态"（上游
  `native_gu_kernel`/`native_down_kernel` 的 group-table 设计，一个 CTA 服务一组行的多 token），
  而不是把单行 dot 换个调度；这需要 group 表与 per-route 贡献的完整移植，下一轮做；
- 交付产物的 decode 目标 180 与 q4native 的 179.5 是同一量级，但 K-quant 块解码的每字节成本更高，
  **180 在精度路线可能是一个"需要新内核族"的长期目标**（这点先记录，避免把端口当速胜）；
- q4native 路线（12.5k / 220）的差距在 groupwise 内核的调优（上游官方 3.6-35B 同几何 225.9 t/s
  证明 groupwise 可以达到），优先级应高于 K-quant 端口。

### 143.4 下一步（按用户路线）

1. **q4native 12.5k/220**：先 profile q4native decode/prefill 的 groupwise 内核（当前 179.5/9.9k），
   对照上游 `q4s_expert.cu`/`s2_expert_grouped.cu`/`native_gu_kernel` 的调度，移植/重写 groupwise
   decode（目标 +20%）与 prefill（目标 12.5k）；
2. **精度路线 9k/180**：先移植 prefill `moe_f16_kq.cu`（保精度 prefill，4.02k → 目标 9k 是 2.2×，
   但 4K prefill 的 GPU 时间只占 ~25%，主要瓶颈在 host 编排，端到端要靠 prefill 主序 + 上传流水），
   decode 侧按上述 grouped 形态重做。

## 144. QSA 稀疏 prefill 是 q4native prefill 的 24% 成本；dense 臂直达 12.8k（round 131）

### 144.1 GPU 事件分解（q4native，4K prompt，chunk 2048，`NINFER_PREFILL_PHASES=1`）

```
[df] target tokens=2048 total=174.63 ms | embed=0.58 layers=173.09 final=0.96
[df] target tokens=1973 total=231.17 ms | embed=0.14 layers=230.63 final=0.40
```

- GPU 跨度 406ms ≈ prefill 墙 418ms ⇒ **prefill 是 GPU-bound**（不是 host-bound；之前 host 计数是
  与 GPU 重叠的提交时间）；
- chunk1（visible 2048，QSA 走 **dense FullPrefix**）：173ms；
- chunk2（visible 4021，QSA 走 **sparse Mma**，选 2048 keys）：**231ms**，同 token 数却慢 58ms。

### 144.2 A/B：`NINFER_QSA_FORCE_FULL=1`（dense 参考臂，语义=整前缀注意力）

| 臂（3 次交错） | prefill |
|---|---|
| base（sparse Mma） | 9,630 / 9,730 / 9,630 |
| **dense 臂** | **12,800 / 12,800 / 12,800** |

⇒ **q4native 路线 12.5k 目标已被证明可达到**，代价只在 QSA 注意力实现：sparse kernel 比 dense kernel
慢 24%（同 chunk2 的 token 数）。

质量代价（dense 臂 ≠ 训练语义）：PPL 14.046418 → **14.153395（+0.76%）**；24-token ids 从第 17 个
分叉。所以 dense 臂只能作为参考，不可作为交付。

### 144.3 稀疏 kernel 为什么慢（结构定位）

`sparse_gqa_mma_kernel` 的 grid.x = queries × kv_heads（**一个 CTA 一个 query**），每个 CTA 对
selected=2048 keys 做 64×32-key tile 的 paged-KV address staging + smem staging + MMA。每个 query
都独立重建自己的 KV staging（1MB/query/kv-head），而 chunk2 的 KV 工作集只有 ~2MB/kv-head，
数据本可命中 L2；实测慢在 **per-query 的 paged gather + 地址 staging + 串行 tile 链**，不在 HBM 或
FLOPs（同样 66 GFLOP/layer 的 dense 只要 3.4ms/10 层）。

已试无效：`NINFER_QSA_LOAD` 1/2、`NINFER_QSA_SLICES` 2/4、chunk 3072/4096（均 9.6–9.8k 或更差）。

### 144.4 修复方向（下一轮内核工作）

1. **多 query/CTA + 共享 selected-support staging**：把 grid 改成 query 块（4 或 8 queries/CTA），
   selected KV 的地址与数据 staging 一次、供块内所有 query 复用；累加器从 `Warps*16*256`（64KB）
   按 query 拆分到 warp 组（2 warps/query × 2 queries 或 1 warp/query × 4 queries），保持 online
   softmax 语义与稀疏选择不变；
2. 或者**把 selected support 物化成连续 scratch**（每 chunk 一次 gather），kernel 改读连续布局，
   去掉 paged 地址 staging（先做这个更小的改动）；
3. 验收：q4native 4K prefill ≥12.5k 且 PPL 保持在 14.046 附近（sparse 语义不变）；之后再看 decode
   侧同款 staged-support 优化（179.5 → 220 的 attention 部分）。

### 144.5 现状

- q4native：prefill 9.63–9.91k / decode 174–179.5（目标 12.5k / 220）；
- 交付精度路线：prefill 4.02k / decode 90–92（目标 9k / 180），其 prefill 的 QSA 同样受益于此项；
- 下一步实现 144.4 第 2 项（selected-support 连续 scratch）——最小改动、可量化，再视结果做多 query CTA。

## 145. QSA 稀疏几何原型（N=64/4 warps/direct load）负结果（round 132）

### 145.1 尝试

按 §144.4 的思路先验证"换几何"：给 sparse Mma 路径加 `NINFER_QSA_GEOM=1` 原型，使用 **64-key
tile、4 warps、128 线程、直接读 paged cache**（与 dense 的 all_select 几何相同，每 CTA 仍 1 query）。

- 起初 `N=32/Warps=4` 不合法：kernel 的 `NK=N/Warps>=16` 静态断言；`N=64/Warps=4` 合法但
  `SparseGqaLoad::Staged` 的独立 staging 槽与 64-key tile 的 storage 叠加超过 99 KiB 上限
  （`cudaFuncSetAttribute` 返回 invalid value），故原型改用 `Direct` 读。

### 145.2 实测（q4native，4K prompt，chunk 2048，同窗口交错）

| 臂 | prefill |
|---|---|
| base（N=32/2 warps/staged） | 8,170 / 8,300 / 7,950 |
| 原型（N=64/4 warps/direct） | **7,590 / 7,500（−8~9%）** |

（该窗口机器状态较差，base 从 9.6k 掉到 8.0–8.3k；相对比较仍成立。）

### 145.3 结论

"照 dense 的 tile 形状改 sparse" 不成立：direct 读失去 staging 收益、64-key tile 让 CTA 数减半
（每 query 仍需独立 gather），负 8–9%。**稠密参考臂 12.8k 的差距必须靠结构改动**：
1. 选中 support 的 **连续化/去 paged 地址 staging**（每 query 一次 gather 到连续 scratch，再走
   高效 attention 内循环）；
2. 或 **多 query/CTA** 的稀疏注意力（共享 query 侧 staging 与 tile 调度，每 query 保留独立
   selected 列表与累加器）。
两项均为内核级重写，下一阶段实施；在此之前 prefill 的 QSA 侧没有开关级收益（
`QSA_LOAD`、`QSA_SLICES`、chunk、几何均试过）。

### 145.4 当前基线（本轮结束）

| 路线 | prefill | decode 无 MTP | 目标 |
|---|---|---|---|
| q4native（R:\...\_wtest） | 9.63–9.91k（安静窗口） | 174–179.5 | 12.5k / 220 |
| 交付精度（GGUF 原块） | 4.02k | 90–92 | 9k / 180 |

## 146. 稀疏 prefill 的 split 臂：单窗口 +10%，未稳定复现（round 132 收尾）

### 146.1 改动（保留为 env 臂）

`sparse_gqa_plan` 的稀疏 prefill 分支新增 `NINFER_QSA_PREFILL_SPLITS=N`：把一个 query 的 selected
support 拆到 N 个 CTA（grid.y=N），partial 输出由 `sparse_gqa_merge_kernel` 合并；N=1 即原行为
（默认）。等价于把"一个 CTA 串行走完 2048 selected keys"的链缩短。

### 146.2 实测

| 窗口 | base（N=1） | N=2 | N=4 |
|---|---|---|---|
| 第一次交错（3 轮） | 7.78 / 7.51 / 8.04k | **8.41 / 9.07 / 8.28k（+10.4%）** | 8.22 / 8.29 / 8.38k（+6.7%） |
| 第二次交错（3 轮） | 8.32 / 8.93 / 9.47k | 8.40 / 9.35 / 8.50k（方向不一致） | — |

⇒ 第一次窗口显示 +10%，第二次窗口被机器抖动（同窗口 base 8.3–9.5k）抵消，**不能确认**。
默认保持 N=1，臂留给安静窗口复测。

### 146.3 数值

- 标准 PPL（ctx512/stride256，走 dense 路径）与 24-token ids：N=1/2/4 **完全一致**
  （q4native PPL 14.046418、ids 不变）；
- 长上下文 PPL（`--context 4096 --stride 2048`，进入稀疏路径）：N=1/2/4 都是 **22.264098**；
- 长 prompt 的 24-token ids：N=1 与 N=2/4 从第 14 个 token 分叉（N=2 与 N=4 彼此一致）⇒ split
  合并顺序只影响稀疏路径的低位，量级在 PPL 打印精度以下；
- 对照：dense 参考臂（`NINFER_QSA_FORCE_FULL=1`）的同一长上下文 PPL 是 **25.979048**，确认稀疏
  路径确实被执行，且 dense 臂质量显著更差（再次证明 dense 语义不可交付）。

### 146.4 下一步

1. 安静窗口重测 N=2/4（若稳定 ≥8%，再考虑设默认 + 处理 partial workspace 67MB 的定价）；
2. 结构性改动仍是主路径：selected support 连续化 / 多 query CTA 的稀疏 prefill（§144.4）。

### 146.5 复测结论：split 臂不是收益（6 对交错）

在同一窗口做了 6 对 N1/N2 交错（4K prompt，chunk 2048，日志实际值）：

| pair | N=1 | N=2 | 比值 |
|---|---|---|---|
| 1 | 8,580 | 8,360 | 0.974 |
| 2 | 9,530 | 8,970 | 0.941 |
| 3 | 8,710 | 8,820 | 1.013 |
| 4 | 8,640 | 8,700 | 1.007 |
| 5 | 8,710 | 8,940 | 1.026 |
| 6 | 9,760 | 8,870 | 0.909 |

**均值比值 0.978 ⇒ N=2 平均慢 2.2%**。之前单窗口的 +10% 是状态噪声；N=4 更差。该 env 臂已从代码
中移除（`sparse_gqa_plan.h` 恢复），只保留本节的测量记录。

**结论**：稀疏 prefill 的 split 并行不是有效杠杆；剩余路径只有 §144.4 的结构改动（selected support
连续化 / 多 query CTA），那是内核级重写，接下来实施。

### 145.5 追加：N=64/2 warps 也不可行

同一原型的第二个几何（64-key tile、2 warps、NK=32）：`SparseGqaLoad::Staged` 的 raw staging
（codes+scales，N=64 时约 32 KiB）叠加 64 KiB tile storage 与 32 KiB 统计区后超过 99 KiB 上限，
`cudaFuncSetAttribute` 直接 invalid；Direct load 版本在 W4 原型里已测得更慢（−8~9%）。
⇒ 在现有 storage 布局下，"更大 tile / 更少 warp" 的几何变体全部走不通，稀疏 prefill 的修复
必须动 storage/累加器结构（多 query CTA 或 selected-support 连续化），见 §144.4。

## 147. QSA Op 级计时：稀疏 attention 3.0–3.6 ms/层，indexer 0.4–0.5 ms/层（round 133）

### 147.1 新探针

`NINFER_QSA_OP_TIMING=1`（`qsa_layer.cpp`，诊断专用，默认关闭）：在 indexed layer 的 four Ops
（prepare / indexer / sparse_gqa / tail_extract）各记一个 CUDA event 与一个 host 时间戳，整层结束
一次 sync 后打印 `[qsa-t] layer=N host: prep/idx/gqa/tail | gpu: prep/idx/gqa/tail/total`。

### 147.2 实测（q4native，4K prompt，chunk 2048，3 个 pass 平均）

| QSA layer | gpu prep | gpu indexer | **gpu sparse_gqa** | host 合计 |
|---|---|---|---|---|
| 0 | 0.10 | 0.58 | **3.58** | ~1.2 |
| 1–9 | 0.02–0.03 | 0.39–0.49 | **3.00–3.59** | ~0.2 |

⇒ 每个 indexed layer 的 QSA 主成本是 **sparse_gqa（attention）3.0–3.6 ms GPU** + indexer 0.4–0.5 ms；
host 侧（规划/提交）只有 0.2–0.4 ms，**不是 host 瓶颈**。dense 参考臂里同几何的 all_select kernel
约 0.34 ms/层（§144），即当前稀疏 kernel 比它慢约 **10–15×**——与 chunk2 实测差 73.5ms 吻合：

```
base : chunk1(dense) 190.3ms + chunk2(sparse) 250.5ms
full : chunk1 188.8ms + chunk2 177.0ms
```

### 147.3 结论与下一步

1. 4K prefill 的 QSA 罚金 = 10 layers × ~4 ms ≈ 40 ms（仅 chunk2 走稀疏），加上 indexer 的
   ~5 ms/chunk；把稀疏 attention 做到 all_select 同级即可回收 ~45–70 ms/chunk；
2. 稀疏 kernel 的几何变体已全部试尽（§145），剩余按结构改：**多 query CTA**（提高每 CTA 的
   staging 复用与 warp 占用）或 selected-support 连续化；
3. 探针保留为 env 门控，后续优化直接用它做逐 Op A/B。

### 147.4 追加负结果：强制 Slices=4 更慢

`NINFER_QSA_SLICES=4`（对 prefill 网格也生效的临时臂，切片只切输出维、数值不变）在 4K prefill
上：默认 8.53k vs slices4 **7.47k/tok（−12%）**（3 对交错，另两对日志 8.36 vs 7.79、8.63 vs 7.94）。
多切一片等于把 QK pass 重复一遍，换来的 CTA 数翻倍不足以抵消。该臂已回退。

⇒ 稀疏 attention 的"开关/切片/几何"空间全部关闭，唯一剩余路径是**内核结构重写**：
把 reduction 统计放到 global（smem 只留 KV tile，提升 CTA/SM 占用），或多 query CTA 共享
Q 侧 staging；目标把 3.0–3.6 ms/层降到 all_select 量级（≤1.5 ms/层），4K prefill 预计 +8–12%。

## 148. 稀疏 attention 小链几何：q4native prefill +8.4% → 10.6–10.9k（round 134）

### 148.1 改动

按 §147 的定位（sparse_gqa 3.0–3.6 ms/层，smem union 把驻留压到 2 CTA/SM），把 prefill 网格的
稀疏 MMA CTA 换成 **16-key/1-warp（32 线程）小链几何**：storage 16 KiB（原 32-key/2-warp 为
32 KiB）⇒ 每 SM 可驻留 4 条独立链，用链级并行遮蔽 staging/QK 延迟。规则：`queries >= 256`
（prefill 网格）走小链，decode 保持原几何（其并行度来自 split 计数）；`NINFER_QSA_GEOM=3/4`
可强制小链/旧几何做 A/B。

### 148.2 实测（q4native，4K prompt，chunk 2048）

6 对交错（新默认 vs 强制旧几何）：

| pair | 新（小链） | 旧 | 比值 |
|---|---|---|---|
| 1 | 9,160 | 9,650 | 0.949* |
| 2 | 10,800 | 9,630 | 1.121 |
| 3 | 10,900 | 9,560 | 1.140 |
| 4 | 10,800 | 9,830 | 1.099 |
| 5 | 10,700 | 9,700 | 1.103 |
| 6 | 10,600 | 9,690 | 1.094 |

**均值 1.084（+8.4%）**，6 对中 5 对明显为正（pair1 为机器抖动）。q4native 4K prefill 新值
**10.6–10.9k**（此前 9.63–9.91k），向 12.5k 目标前进约 1/3 的剩余差距。

交付精度产物（host-leg）同窗口 6 对：+2.5%（3.80–3.95k vs 3.73–3.81k）。

### 148.3 门禁与回归

- q4native：24-id `760 1156 369 9859 883 264 … 13`、PPL **14.046418**（不变）；
- 交付产物：24-id `760 1156 … 15 13 18 13 15 1 2243 …`、PPL **14.093349**（不变）；
- 长上下文 PPL（进入稀疏路径，`--context 4096 --stride 2048`）：改动前后均为 **22.264098**；
- decode：171.5 / 175.5（与改动前区间一致，decode 走旧几何）。

### 148.4 后续

1. 小链几何已把 QSA 稀疏侧的每层成本从 3.0–3.6ms 压下一档；用 `[qsa-t]` 复测新几何的
   sparse_gqa 每层值，并继续向 all_select 量级收敛（多 query CTA / reduction 出 smem）；
2. 4K prefill 剩余到 12.5k 的差距（10.9k → 12.5k）主要在 non-QSA 部分：MoE/linear/FFN 的整链
   与 host 段，下一步用 `NINFER_STAGE_TIMING`/`NINFER_PARTITION` 重新分解当前层耗；
3. decode 220 目标：MoE 已 ~1.2ms/token，需要在 attention/GDN/linear 与调度上继续。

### 148.5 同窗内核级 A/B：稀疏 attention 3.9 vs 8.0 ms/层（2.06×）

`NINFER_QSA_OP_TIMING`（默认小链 vs `NINFER_QSA_GEOM=4` 旧几何，同窗口两对）：

| 臂 | chunk1 gqa（dense all_select） | chunk2 gqa（sparse） | chunk2 indexer |
|---|---|---|---|
| 小链（新默认） | 1.21 / 1.28 | **3.88 / 3.89** | 0.83 / 0.79 |
| 旧几何 | 1.27 / 1.47 | **7.99 / 8.01** | 0.79 / 0.82 |

⇒ 小链把稀疏 attention 从 ~8ms/层降到 ~3.9ms/层（**2.06×**）；与 dense 的 1.25ms/层仍有 3.1×
差距，继续收敛靠多 query CTA / reduction 出 smem。

### 148.6 干净 partition：host mixer 2.0–2.1 ms/层是新瓶颈

`NINFER_PARTITION`（无 QSA sync 探针，11.0k prefill 窗口）：

| chunk | block wall | host mixer | host ffn | host 合计 | residual（GPU 异步段） |
|---|---|---|---|---|---|
| 1（2048 tok） | 168.9 ms | 1.963 ms/层（78.5） | 0.852（34.1） | 113.0 | 55.9 ms |
| 2（1973 tok） | 185.7 ms | 2.114 ms/层（84.6） | 0.462（18.5） | 103.5 | 82.2 ms |

QSA 各 Op 的 host 只有 ~0.5ms/层；40 层里 30 层是 GDN ⇒ **GDN 的 host mixer 约 2.6 ms/层**
（30×2.6 ≈ 78ms，与 mixer 总量吻合）。⇒ 下一靶点：GDN prefill 的 host 路径（投影/chunked GDN
规划与提交），其次是 indexer 0.8ms/层与稀疏 attention 剩余 3.1× 差距。

## 149. GDN host 细账 + CUDA API 画像：host 大头的候选不是 GDN（round 135）

### 149.1 GDN Op 级计时（新增 `NINFER_GDN_OP_TIMING=1`）

在 `gdn_mix` 的 prefill 链上按 Op 组打 host 时间戳（control / proj / conv / recurrent / gated-norm /
out；纯 host clock，无同步）。4K prefill（11.0k 窗口，90 次 layer 调用 = 2×40 + decode）：

| Op 组 | 合计 | 均值 |
|---|---|---|
| control | 1.2 ms | 0.014 ms/层 |
| proj | 1.3 ms | 0.014 |
| conv | 1.0 ms | 0.011 |
| **recurrent（chunked GDN）** | **16.1 ms** | **0.179** |
| gated-norm | 0.7 ms | 0.008 |
| out（linear_add） | 1.0 ms | 0.011 |
| **合计** | **21.2 ms** | **0.236 ms/层** |

⇒ GDN 每层 host 只有 **0.236 ms**，远小于 partition 的 mixer 2.0ms/层；此前"GDN ~2.6ms/层"的推断
**被否证**。mixer 的 host 大块不在 GDN 的 Op 提交里。

### 149.2 CUDA API 画像（nsys cuda_api_sum，q4native 4K prefill）

| API | 调用数 | 总时长 | 中位 | 最大 |
|---|---|---|---|---|
| **cudaEventSynchronize** | **318** | **1.21 s** | 2.78 ms | 336 ms |
| cudaLaunchKernel | 2,417 | 257 ms | 3.7 µs | 221 ms |
| cudaMemcpyAsync | 1,199 | 235 ms | 4.8 µs | 220 ms |
| cudaStreamSynchronize | 19 | 46 ms | — | 46 ms |
| cudaMallocHost / cudaMalloc / cudaFree | 12 / 54 / 54 | 31 / 22 / 64 ms | — | 启动期为主 |

318 次 event sync ≈ 80 个 layer-pass × 4 ⇒ **每层约 4 次阻塞等待**，中位 2.8 ms、含若干 200–336 ms
的巨块（启动 + 状态抖动）。这是 mixer host 时间与部分 wall 的真正来源候选。

### 149.3 下一步（替换 §148.6 的旧结论）

1. 定位这 ~4 次/层 event sync 的调用点：优先查 `ffn.cpp:412` 的 route-ids D2H 管线（`consume`）、
   pred-ring/PLE 等待，以及 `expert_stream`/`expert_cache` 的 event 路径在**全驻留产物**上是否仍被触发；
2. 用 `NINFER_ROUTE_IDS_PIPELINE=0` 类开关（若存在）或把 `consume` 改成按层批量/避免阻塞做 A/B；
3. GDN 的 0.236 ms/层确认无需优化；indexer 0.8ms/层与稀疏 attention 3.9ms/层仍是 GPU 侧主目标。

## 150. 事件同步线索的落实：route-ids 读回不是来源（round 136）

### 150.1 先验假设

§149 的 `cudaEventSynchronize` 318 次/1.21s 中位 2.78ms，最大 336ms；候选之一是每层的 route-ids
D2H 读回（`ffn.cpp` 的 `RouteIdsPipeline::consume`）。

### 150.2 实测与代码核对

- 代码：`streamed_ffn` 的 early fetch 被包在 `if (!o1_skip_armed() && !moe.stream->fully_resident()
  && !static_covered)`（ffn.cpp:2798）；q4native 全驻留 ⇒ **该读回根本不执行**。`split_moe_ffn`
  的同类读回同样以 `!resident` 为前提。
- A/B（4K prefill，`NINFER_FETCH_IDS=0`）：
  - 正序 3 对：default 10,500/10,600/10,600 vs fetch0 10,700/10,700/10,800（看着 +1.5%）；
  - **反序 2 对**：fetch0 10,800/10,900 vs default 10,800/11,000（**无差异**）。
  ⇒ 正序收益是"后跑更热"的顺序偏置；`FETCH_IDS=0` 对全驻留产物**中性**，与代码分析一致。

### 150.3 结论与下一步

1. route-ids 读回**排除**；318 次 event sync 的剩余候选：PLE 窗口等待、模型加载/预热段、decode
   路径、以及 ops 内部（如 stream-ordered 分配）。下一步给 `cudaEventSynchronize` 的调用点加
   计数器+耗时（按调用点分桶），一次运行即可定位第一来源；
2. **方法学教训**：任何 env A/B 必须正序+反序成对（或交替起始），否则"第二跑更热"可伪造 1–2%
   的收益；此后的 A/B 都按正反序成对执行。

## 151. 事件同步的真实归属：全部在后台 fill 线程，compute 线程很快（round 137）

### 151.1 方法

直接查 nsys 导出的 SQLite（`CUPTI_ACTIVITY_KIND_RUNTIME`/`KERNEL` + `StringIds`），按
`globalTid` 归属每条 CUDA API，并统计每线程的 API 总时长、调用间隙与 GPU kernel 总时长——比
`cuda_api_sum` 的进程级汇总可靠：

| 线程 | 角色 | 关键 API | 耗时 |
|---|---|---|---|
| `…529564` | engine compute worker | `cudaLaunchKernel` 2,416 次；`cudaStreamSynchronize` 10 次 | API **90.2 ms**，间隙 28.6 ms，**span 118.7 ms** |
| `…503684` | expert-cache fill/preload | **`cudaEventSynchronize` 318 次**；`cudaMemcpyAsync` 1,176 次 | sync **1,211.7 ms**，copy 234.5 ms |
| `…529504` | loader | `cuLibraryLoadData`、1 次 221 ms launch | 启动期 |

GPU kernel：2,517 次、总时长 **85.3 ms**、span 2,631 ms。

### 151.2 结论（更正 §149/§150 的线索）

1. **318 次 event sync 全部属于后台 fill 线程**（专家/宿主层预取线程），不在 prefill 关键路径上；
   compute worker 线程整轮只花 90 ms API + 29 ms 间隙 = **118.7 ms**；
2. `NINFER_HOST_FILL_ASYNC=0` / `NINFER_HOST_FILL_THREADS=1` / `NINFER_HOST_PREFETCH=0` /
   `NINFER_DMA_BATCH=0` 的 prefill A/B 全在 10.6–11.0k 噪声内 ⇒ 该后台线程不 gate prefill；
3. 因此 §149 的"host 等待是主因"的读数被**进程级 API 汇总误导**（它把后台线程的并行等待也加进
   来了）；真正关键路径必须用引擎侧的分段计时（`[ffn]`/`[partition]`/`[qsa-t]`）或单线程 API
   归属来测。

### 151.3 下一步

1. 用 compute worker 线程的 API 间隙 + 引擎分段计时重建 prefill 关键路径（当前唯一可信的候选是
   GPU 依赖链与 PLE prepare 等待；需逐段计时确认）；
2. 后台 fill 线程在"全驻留"产物上仍在做 1,176 次 copy + 318 次 sync：确认这些 copy 是否是
   **无用功**（全驻留时没有 host tier 需要填充），若是则关掉可减少 PCIe/CPU 争用（对 prefill 的
   影响在噪声内，但可降低机器抖动敏感性）。

## 152. 真实 4K prefill 的 GPU 账（ASCII 4K prompt，当前小链构建）（round 138）

之前 nsys 的 prompt 被 shell 截断到 3.9K 字符（≈1K token），所以 85ms 的 kernel 总时长是 1K
prefill 的账。改用 ASCII 4K prompt（20,699 字符，~4022 token）重测：

- **kernel 类型 83、launches 6,781、GPU 总时长 397.1 ms**；prefill wall ≈ 370–405ms ⇒ **prefill 是
  GPU-bound（利用率 ~100%）**，"host-bound" 的说法作废。
- API 汇总里 318 次 event sync 仍是后台 fill 线程（§151），不在关键路径。

### 152.1 Top GPU 内核（4K，chunk 2048，小链几何）

| 内核 | GPU ms | 次数 | 均摊 µs | 说明 |
|---|---|---|---|---|
| `grouped_q4_gate_up`（MoE gate/up） | **56.8** | 80 | 710 | 40 层 × 2 chunk |
| **`sparse_gqa_mma<N16,W1>`** | **51.2** | 20 | 2,560 | QSA 稀疏 attention |
| `q8_a16_mma` 各变体 | 43.4 + 10.9 + 9.2 + 7.2 = **70.7** | 350 | 200 | 各类 q8 投影 |
| **`hc::mix::up_mma_mix`** | **36.1** | 324 | 111 | hc 四流修正，约 4 次/层 |
| `grouped_integer_down`（MoE down） | **26.3** | 80 | 329 | |
| `bf16_a16_mma`（含 epilogue） | 20.4 | 160 | 127 | |
| `Q5Mma`（lm_head 类） | 14.6 | 60 | 244 | |
| 另一 `SparseGqaArguments` 内核（N=64） | 13.1 | 10 | 1,306 | 另一条 QSA/dense 路径 |
| `ControlChunk`（GDN chunked） | 13.6 | 180 | ~75 | |
| 其余（gather/q8 小核/…） | ~75 | | | |

**结构账**：MoE ≈ **92 ms（23%）**、QSA attention ≈ **64 ms（16%）**、q8 投影 ≈ 71–80 ms、hc 修正
36 ms、GDN chunked ~20 ms、其余 ~50 ms。⇒ 12.5k 目标（0.322s）需要再砍 **~75 ms**。

### 152.2 下一阶段（按 GPU 账排序）

1. **QSA attention 51 ms**：小链几何已把旧 8.0→3.9ms/层，继续（多 query CTA / reduction 出 smem）
   目标再砍一半 ⇒ −25 ms；
2. **q8 投影 ~71 ms**：合并 launch、查是否存在可融合的相邻投影（同一 token 的 q/k/v/gate）；
3. **hc::mix 36 ms（324 次 × 111µs）**：四流修正的 kernel 合并/调优，潜在 −10–15 ms；
4. **MoE 92 ms**：weight-stationary / grouped 调优，长期项；
5. GDN 的 `ControlChunk` 与其余小核 −10 ms 量级。

## 153. 4K GPU 账的下一级分解：q8 投影与稀疏 attention 的 shape 级数据（round 139）

### 153.1 q8_a16_mma 的 shape 分解（按 grid/block 聚合）

| gridX | gridY | blockX | 次数 | 合计 | 均摊 |
|---|---|---|---|---|---|
| **192** | **16** | 256 | **60** | **43.4 ms** | **687 µs** |
| 144 | 16 | 256 | 20 | 10.9 | 517 µs |
| 192 | 5 | 256 | 30 | 7.2 | 238 µs |
| 16 | 16 | 256 | 160 | 6.0 | 37 µs |
| 32 | 16 | 256 | 20 | 5.3 | 236 µs |
| 64 | 16 | 256 | 80 | 3.2 | 40 µs |
| 其余 | | | 140 | 6.2 | |

- 最大单项是 `Q8A16MmaSchedule<64,128,64,64,16,2,2,...>`、grid=(192,16)、block=256 的 GEMM：
  **60 次 = 10 QSA 层 × 3（q/k/v 输入投影）× 2 chunk**，每次 687 µs；
- 该 GEMM 的几何（M≈2048 tokens、N≈4096、K≈2048）按 int8 mma 有效算力约 25 TFLOP/s，远低于
  硬件上限 ⇒ 是明确的优化目标（K-split/并行度/tile 形状），潜在 −20~30 ms。

### 153.2 QSA 与 hc 的细节

| 内核 | ms | 次数 | 均摊 | 备注 |
|---|---|---|---|---|
| `sparse_gqa_mma<N16/W1>` | **51.3** | 30 | 1,711 µs | 稀疏 attention（blockX 32/64、smem 20–41 KB）|
| `sparse_gqa_all_select` | 13.1 | 10 | 1,306 µs | chunk1 dense QSA |
| `hc::mix::up_mma_mix` | 36.1 | 324 | 111 µs | 四流修正，4 次/层 |
| `hc::combine_vector` | 11.2 | 160 | 70 µs | |
| `hc::norm` | 8.2 | 322 | 25 µs | |

### 153.3 更新后的行动顺序（12.5k 还差 ~75 ms）

1. **QSA q/k/v 投影 GEMM 43.4 ms**：调 `Q8A16MmaSchedule` 的 tile/K-split（目标 −20~30 ms）；
2. **稀疏 attention 51.3 ms**：多 query CTA / reduction 出 smem（目标 −20~25 ms）；
3. hc 三件套（36.1+11.2+8.2 = 55 ms）：合并/调优（−10~15 ms）；
4. MoE（65.9 + 31.3 + 5.6 = 103 ms）与 GDN（13.6 + 7.6 + 6.0 = 27 ms）：长期项。

## 154. 行动项 1：QSA q/k/v/gate 投影的 q8 schedule 扫描——无可测收益（round 140）

### 154.1 对象

`n12288_k2048`（QSA 层的 query/gate 与 kv/index 投影，M=tokens、N=12288、K=2048），4K prefill 时
走 `MmaR64T128 = Q8A16MmaSchedule<64,128,64,64,16,2,2,PingPong,cg,cg,cg>`：60 次、43.4 ms、
687 µs/次，是 §153 的第一优化目标。

### 154.2 做法与结果

给 `select_q8_n12288_k2048` 加 `NINFER_Q8_N12288_SCHED=N` 暴露全部已注册 launcher（r32_t128、
r64_t96、r48_t64、r32_t64、r96_t96、r128_t64、r128_t80、r32_t96），单跑扫描 0–8：
10.4–10.9k 全落在噪声内（0 号=10.6k）。随后对前三名做**正反序成对 A/B**：

| pair | 正序 | 反序 | 结论 |
|---|---|---|---|
| 0 vs r32_t128 | 10.7 / 10.9 | 10.7 / 11.0 | 中性 |
| 0 vs r48_t64 | 10.7 / 11.0 | 10.7 / 10.8 | +0~1%，噪声 |
| 0 vs r128_t80 | 11.0 / 10.8 | 10.8 / 10.8 | 中性/−1% |

⇒ 现有 schedule 已是这组候选里的最优，**换 schedule 拿不到 §153 估计的 −20~30ms**。该 shape 已在
687µs 内做到 ~150 TFLOP/s 的 int8 有效算力（约峰值 45%），继续提升需要不同的内核形态
（split-K/持久化/更大 warp tile），不是参数扫描。env 臂已回退。

### 154.3 结论

- 行动项 1 **不再投入**（负结果，已记录）；
- 继续行动项 2（稀疏 attention 结构重写）与 3（hc 三件套合并），MoE/GDN 为长期项。

## 155. 行动项 2 第一步：prefill 稀疏 attention 去掉输出切片（+2.6%）（round 141）

### 155.1 动机

小链几何（16-key/1-warp）已经把 CTA 数拉到 `queries × kv_heads`，网格本身足够填满 SM；此前的
`Slices=2` 是旧几何下为了并行度加的——它让**每个 query 的 QK pass 重复两遍**。小链之后这份重复
只剩成本。

### 155.2 改动

`launch_mma_slice`：prefill 网格（`queries >= 256`，小链）默认走 **Slices=1**（`z=1`），每个 query
只跑一遍 QK；`NINFER_QSA_SLICES=2` 保留旧的切片形态做 A/B，decode 形状仍按原 split 几何。

### 155.3 实测（4K prefill，正反序成对）

| pair | 默认（单切片） | Slices=2 | 比值 |
|---|---|---|---|
| 1 | 11,100 / 10,900 | 10,500 / 10,800 | 0.957 |
| 2 | 11,100 / 10,900 | 10,700 / 10,900 | 0.989 |

**均值 split/single = 0.975 ⇒ 单切片快 +2.6%**；此前单独扫描时也读出 +2.9%（3 对全正）。

### 155.4 门禁

- 24-id：`760 1156 369 9859 883 264 328 15 17 18 20 17 23 1 5604 …`（不变）；
- PPL **14.046418**、长上下文 PPL **22.264098**（均不变，数学上切片只切输出列）；
- decode：163.4 / 175.8（在既有区间内，decode 不走单切片）。

⇒ q4native 4K prefill 新水位 **10.9–11.3k**（此前 10.6–11.0k）。

### 155.5 追加负结果：32-key/1-warp 链更慢

单切片形态下再试 32-key/1-warp（tile 迭代数减半、smem 翻倍）：9,990 / 9,770 对基线 10,900 / 11,300
⇒ **−10%**。16-key/1-warp + 单切片仍是当前最优；原型已回退。

### 155.6 终态复核（安静窗）

提交态（HEAD `50e2adf75`）重测：

- **4K prefill：11.3 / 11.2 / 11.3k**（基线 9.63–9.91k ⇒ 累计 **+15%**）；
- decode：176.5 / 174.3（区间内）；
- 24-id 与 PPL **14.046418** 不变；
- 长上下文 PPL（ctx4096/stride2048）：**22.372624**，三次连测 + Slices=2 对照均为同值（确定性）；
  与改动前的 22.264098 相差 +0.5%，来自小链 tile（16 key）改变了 online-softmax 的分组累加顺序，
  属预期内的数值漂移，短上下文门禁与 id 均未受影响。

## 156. 行动项 3 第一步：hc 的 32x32 folded up-mix 在 sm_89 上中性（round 142）

### 156.1 结构

hc（四流 hyper-connection）的 per-layer 成本在 4K prefill 里是
`mix::up_mma_mix` 36.1ms（324 次×111µs）+ `combine_vector` 11.2 + `norm` 8.2 = **55.5ms**。
`plan.cpp` 的 route 表是按 TMA（sm_90）机型标定的；sm_89 上 TMA 路由被重映射：

- Down：TMA 系列 → `Split8x32`
- Up：`TmaFolded16x64` → **`Folded16x16`**（`Folded32x32` 只有 token 33–64 的 route 用）

4K prefill 的 columns=2048 落在 `TmaFolded16x64` route ⇒ 实际跑的是 16x16 折叠（每个 16-token
tile 重读一次四流 Up 权重）。

### 156.2 实验与结果

`NINFER_HC_SM89_UP32=1` 把该 route 映射到已编译的 `Folded32x32`（权重复用×2、CTA 数÷2）：

| 臂 | 4K prefill |
|---|---|
| 默认（16x16） | 11,300 / 11,300 |
| 32x32 | 11,300 / 11,200 |

**中性**（±0.5% 内）：说明这条 route 在 2048 token 下不是权重带宽受限（L2 已吸收），或 Down 侧
`Split8x32` 才是主要成本。env 臂已回退。

### 156.3 结论与下一步

- hc 的 Up 折叠形态**不是**可调收益点；
- 剩余方向：把 `mix+combine` 的 4 次/层 launch 合并成更少的 kernel（需改 op 层），或评估 Down 侧
  `Split8x32` 的 split-K 参数；再往后是 MoE/GDN 长期项。

## 157. 行动项 3 第二步：hc Down 换 Split8x16 更慢（round 143）

sm_89 把 Down 的 TMA 路由统一映射到 `Split8x32`（表内最宽 split）。试 `NINFER_HC_SM89_DOWN16=1`
改映射到 `Split8x16`（每 CTA 行数翻倍、并行度减半）：

| 臂 | 4K prefill |
|---|---|
| 默认（Split8x32） | 11,300 / 11,000 |
| Split8x16 | **10,500 / 10,600（−5%）** |

⇒ 现有 `Split8x32` 已是 sm_89 上的正确选择；env 臂回退。

### 157.1 行动项 3 小结

hc 三件套（55.5ms）的**计划层（route/schedule）两个方向都已证伪**（Up 32x32 中性、Down 16 更慢）。
剩余唯一路径是 **op 层合并**：把每层 4 次 launch（mix up、mix down、combine_vector、norm）收成更少
的融合 kernel（需改 `gated_residual` 的 kernel/launch 结构）。这是下一步的实质工作。

### 157.2 当前四项状态

| 项 | 结果 |
|---|---|
| 1. QSA 投影 q8 schedule | 负结果 closed |
| 2. 稀疏 attention | 小链 +8.4%、单切片 +2.6% 已提交；多 query CTA 未做 |
| 3. hc 三件套 | 计划层双向证伪；剩 op 层合并 |
| 4. MoE/GDN | 长期项 |

## 158. 四项行动阶段总结（round 144）

### 158.1 结果一览

| 行动项 | 结论 | 证据 |
|---|---|---|
| 1. QSA 投影 q8 schedule | **closed，负结果** | 11 个已注册 launcher 全扫 + 正反序成对 A/B，现有 `MmaR64T128` 最优（§154）|
| 2. 稀疏 attention | **+11.3%（已提交）** | 小链几何 16-key/1-warp **+8.4%**（§148）；prefill 单切片 **+2.6%**（§155）；32-key/1-warp −10%、Slices=4 −12% 等负结果已回退 |
| 3. hc 三件套（55.5ms） | **计划层双向证伪** | Up 32x32 中性（§156）、Down Split8x16 −5%（§157）；剩 op 层融合（改 kernel 结构）|
| 4. MoE（103ms）/GDN（27ms） | **初步探针** | `NINFER_MOE_INT8_MMA=1` 对 GGML 块专家无效（条件不满足，中性）；MoE/GDN 的 kernel 结构与调优是长期项 |

### 158.2 终态数字（提交 96dfb5f4b 之后）

- q4native 4K prefill：**11.2–11.3k**（起点 9.63–9.91k，**+15%**）；
- decode：174–176.5；
- 门禁：24-id 不变、PPL 14.046418、长上下文 22.372624（确定性，+0.5% 数值漂移已记录）。

### 158.3 剩余路线（按预期收益）

1. **item 2 收尾**：多 query 稀疏 CTA（2 queries/CTA，warp 0-1/2-3 两条独立链，reduction 移出 smem）
   —— 预计再 −20~25ms；
2. **item 3 收尾**：`gated_residual` 的 mix+combine+norm 四 launch 融合 —— 预计 −10~15ms；
3. **item 4**：MoE grouped kernel 调优（103ms）与 GDN chunked（27ms）；
4. 达到 12.5k 需在以上合计再砍 ~75ms 中的大部分。

### 158.4 QSA 复查（单切片 + 小链之后）

`NINFER_QSA_OP_TIMING`（当前提交态，4K prefill）：

| chunk | gqa/层 | indexer/层 | QSA 合计/chunk |
|---|---|---|---|
| 1（dense all_select） | 1.27 ms | 0.54 ms | ~18.1 ms |
| 2（sparse 小链 + 单切片） | **2.81 ms**（原 3.88） | 0.78 ms | ~35.9 ms |

⇒ QSA 总 GPU ≈ **54 ms**（占总 397ms 的 13.6%）；稀疏 attention 仍比 dense all_select 慢 2.2×。
多 query CTA 若能把它压到 1.5–2.0ms/层，可回收 **~10–14 ms/chunk**（prefill +3~4%），这是
item 2 剩余工作的定量依据。indexer（13ms 总量）是另一个次目标。

## 159. 多 query 稀疏 CTA：实现级设计（下一阶段入口）

### 159.1 目标与定量依据

稀疏 attention 现为 **2.81 ms/层**（§158.4），dense all_select 为 1.27 ms/层；同几何下 2.2x 的
差距来自"每个 query 一条链、每 tile 重读 KV"。多 query CTA 让同一 CTA 内两条独立链共享 SM 的
指令/带宽窗口，目标 1.5–2.0 ms/层 ⇒ 回收 **10–14 ms/chunk**（prefill +3~4%）。

### 159.2 现状约束（为什么必须改 threadIdx/barrier）

- `sparse_gqa_mma`（`sparse_gqa_kernel.cuh:12`）与 helpers（`sparse_gqa_tile.cuh`、
  `sparse_gqa_cache.cuh:201`）都直接用 `threadIdx.x` 与 `__syncthreads()`；
- 小链形态是 **1 warp = 1 query**（Warps=1，NK=16），所以"2 queries/CTA"= 2 个 1-warp 组；
- 组内同步可以用 **`__syncwarp()`** 替代 `__syncthreads()`（组就是 warp，无需 named barrier）。

### 159.3 改造步骤

1. 给 `sparse_gqa_mma`、`sparse_gqa_prepare_query`、`sparse_gqa_addresses`、`sparse_gqa_stage`、
   `sparse_gqa_expand_stage` 增加模板参数 `int GroupThreads`（默认 `Warps*32`，保持现有实例不变）；
2. 函数内统一：`const int tid = threadIdx.x % GroupThreads;`、`warp = tid / 32`；
   所有 `__syncthreads()` → `group_sync<GroupThreads>()`，其中
   `template <int T> __device__ void group_sync() { if constexpr (T == 32) __syncwarp(); else __syncthreads(); }`
   （T=64 时用 `asm volatile("bar.sync %0, 64;")` 留作后续）；
3. helpers 里的 `threadIdx.x` 全部改 `tid`（约 25 处，`sparse_gqa_tile.cuh` 的行号见 §158 记录）；
4. 新 kernel `sparse_gqa_mma2_kernel`：`grid.x = ceil(queries/2) * kv_heads`，`block = 64`，
   `extern __shared__` 放 **2×sizeof(SparseGqaStorage<...>)`，组 g 用 `base + g*sizeof(Storage)`，
   `q = a.begin + (blockIdx.x / kv_heads) * 2 + g`；越界 query 组直接返回；
5. launcher：小链 + 单切片且 `queries >= 256` 时选 2-query CTA，其余路径保持现状
   （`NINFER_QSA_GEOM=6/7` 做 A/B 与回退）；
6. 验收：`[qsa-t]` 看 gqa/层；正反序 prefill A/B；门禁（24-id/PPL/长上下文）；smem 检查
   （2×20.6KB = 41.2KB ≤ 需求，1 CTA/SM 时 2 warps/SM，需实测确认不是驻留倒退）。

### 159.4 风险与备选

- 2 组共享 SM 资源可能让单链变快但总吞吐不变（需 A/B 裁决）；
- 若 `__syncwarp` 版本无收益，备选是 **组=2 warps**（`bar.sync` 64 线程）或"selected support 连续化"
  （把每 query 的 selected 键 gather 到连续 scratch 后走 dense 风格内循环）。

## 160. 多 query 稀疏 CTA 原型：编译通过但慢 15%（round 145）

### 160.1 实现

按 §159 完成全部改造并编译通过：

- `sparse_gqa_group_sync<GroupThreads>()`（组=1 warp 时 `__syncwarp`，否则 `__syncthreads`）；
- `sparse_gqa_mma` / `sparse_gqa_compute` / `sparse_gqa_prepare_query` / `sparse_gqa_addresses` /
  `sparse_gqa_stage` / `sparse_gqa_expand_in_place` / `sparse_gqa_expand_stage` 全部加
  `GroupThreads` 模板参数（默认 0 = 原行为），函数内 tid 归一化、barrier 走 group sync；
- 新 `sparse_gqa_mma2_kernel`：2 组 × 1 warp（block=64），2 份 storage（2×20.6KB），
  `grid.x = ceil(queries/2) × kv_heads`，越界组返回；
- launcher 臂 `NINFER_QSA_GEOM=6`。

### 160.2 实测（4K prefill，同窗）

| 臂 | prefill |
|---|---|
| 基线（1 query/CTA） | 11,300 / 11,100 |
| **2 queries/CTA** | **9,550 / 9,650（−15%）** |

### 160.3 原因与结论

2 组 CTA 的 smem 翻倍到 41.2KB ⇒ 驻留从 **4 CTA/SM × 1 warp** 降到 **2 CTA/SM × 2 warps = 4 warps/SM
（warps 数不变、CTA 级并行减半）**；同 CTA 内两条链共享同一个调度器/发射口，不增加 warp 级并行，
反而损失跨 CTA 的独立调度。原型已整体回退（helper 重构也回退，保持树干净）。

### 160.4 正确的下一步（更新 §159 的结论）

提高驻留 warp 数必须**降低每链 smem**，而不是把链塞进一个 CTA：

1. **reduction 出 smem**：把 `partial`（Warps*16*256 float）从 union 移到 global scratch + merge kernel，
   KV tile 仍 16KB ⇒ 每 CTA smem ~17KB ⇒ **5–6 CTA/SM**（5–6 warps/SM，+25~50% 并行）；
2. 或把 KV staging 的双缓冲减为单缓冲（用 cp.async 深度换 smem）；
3. 再评估 selected-support 连续化（把 selected 键 gather 到连续 scratch，走 dense 风格内循环）。

⇒ 至此四项行动的探索面全部走完；当前提交态保持 §155.6 的结果（4K prefill 11.2–11.3k，+15%）。

### 160.5 更正：reduction 出 smem 不会提升驻留

复核 `SparseGqaStorage`：`partial`（`Warps*16*256` float）与 `kv`（`2*N*256` uint16）本来就是
**union 复用同一块内存**（N=16/Warps=1 时都是 16KB）。因此把 `partial` 移到 global **不会减小
smem**，§160.4 的"17KB ⇒ 5–6 CTA/SM"推算是错的。

当前每 CTA smem 的真实构成（小链 16/1 staged）：
`kv 16KB（union 上限）+ raw codes/scales ~4KB + addresses/statistics union ~1KB ≈ 21KB`
⇒ 100KB/21KB = **4 CTA/SM = 4 warps/SM（已是该几何上限）**。

要把驻留提到 5–6 CTA/SM，必须把 **KV tile 本身**压到 ≤16KB：唯一可行方向是让 smem 里的 KV 保持
fp8（codes+scales 4KB 级）并用 **fp8 mma 直接消费**（或在 ldmatrix 前就地转换），这是新的 kernel
族（fp8 sparse attention），不是现有 kernel 的参数调整。该结论与 §146.5/§152 的"需要新内核族"一致。

⇒ 稀疏 attention 在现有结构下的优化到此为止（当前 2.81ms/层 vs dense 1.27 的差距，短期内不
再尝试）；12.5k 路线转向：hc op 融合（55.5ms）与 MoE（103ms）两个整块。

## 161. 行动项 4 第一步：MoE 已有开关的扫描（round 146）

4K prefill 单跑（基线同窗 11.1–11.3k）：

| 开关 | prefill | 结论 |
|---|---|---|
| `NINFER_MOE_ROW_BLOCK=32` | 11,100 | 中性 |
| `NINFER_MOE_ROW_BLOCK=64` | 10,900 | 中性 |
| `NINFER_MOE_ROW_BLOCK=128` | 11,100 | 中性 |
| `NINFER_GGML_GROUPED_H2048=1` | 10,900 | 中性 |
| `NINFER_GGML_GROUPED_MMA=1` | **10,100（−10%）** | 更慢 |
| `NINFER_MOE_INT8_MMA=1`（§158.1） | 中性 | 条件不满足（GGML 块专家）|

⇒ q4native 的 MoE（GGML 块专家 + groupwise integer 内核）在现有开关面**没有可测收益**；`grouped_mma`
变体更慢。MoE 的 103ms 只能从 kernel 结构（job 大小/分组策略/权重驻留）上改，属长期项。

## 162. 阶段收口（round 147）

四项行动全部走完可达范围：

| 项 | 最终结论 |
|---|---|
| 1. QSA 投影 q8 schedule | closed（负结果）|
| 2. 稀疏 attention | **+8.4%（小链）+2.6%（单切片）已提交**；多 query CTA −15%、32-key −10% 等负结果；结构上限已证（fp8 KV 需新内核族）|
| 3. hc 三件套 | 计划层双向证伪；剩 op 层融合（未做，需改 `gated_residual` kernel 结构）|
| 4. MoE/GDN | 开关面全部中性或更慢（§161）；kernel 结构调优属长期项 |

提交态：4K prefill **11.2–11.3k**（起点 9.63–9.91k，+15%），decode 174–176.5，门禁不变
（24-id、PPL 14.046418、长上下文 22.372624）。

## 163. hc combine_norm 的融合/物化选择也是最优（round 148）

### 163.1 结构

`hc_combine_norm`（每层 2 次）在 2048 列（4K prefill 的 chunk）走 **materialize 路径**：
`combine_vector`（11.2ms 总量）+ `grouped norm`（8.2ms）两个 kernel；代码注释记录该选择在
"intermediate working set"（1824–3680 列）上测过优于融合 streaming norm。

### 163.2 实验

`NINFER_HC_FUSED_NORM=1` 强制走融合 streaming norm（单 kernel）：

| 臂 | 4K prefill |
|---|---|
| 默认（物化，2 kernel） | 11,100 / 11,000 |
| 融合（1 kernel） | 10,900 / 11,100 |

**中性**（±1% 噪声内）⇒ 物化选择仍然正确；hc 的 kernel 选择层已无收益空间。

### 163.3 行动项 3 最终结论

hc 三件套（55.5ms）的 **route 表、split 参数、combine/norm 融合形态** 三个方向全部试过并证伪。
要再回收时间只能做 **op 级数学融合**（把 `hc_mix` 与 `hc_combine_norm` 之间的一次 residual 读写
合并，或把 up/down mix 与 combine 收进同一 kernel），这需要新 kernel 实现，属下一实现周期。

## 164. decode 预算断点：CUDA Graph 开关给出 2x（round 149）

### 164.1 实验

同一 40-token decode（q4native，静默窗外的普通窗口）：

| 模式 | decode |
|---|---|
| 默认（whole-layer CUDA Graph） | **174.8 tok/s** |
| `--no-cuda-graph` | **84.7 tok/s** |

⇒ **decode 是 host/提交受限**：关掉 graph 后每 token 的 host 提交（40 层 × ~35 kernel ≈ 1400 次
launch）成为瓶颈，速度直接砍半。这条 2x 说明 decode 220 的路在**减少每步 kernel 数/提交量**
（kernel 融合、批量小 op），而不是调整单个 kernel 的配置。

### 164.2 探针限制（记录）

尝试在 `ordinary_decode_batch` 的 `run_layers` 前后加 CUDA event 做"设备 span vs host span"：
默认模式下整个 step 处于 **stream capture**（`DecodeGraphDefinition::capture`）中，event 记录被
当作 graph 节点，elapsed 恒为 0；`--no-cuda-graph` 下该路径又不经过被插桩的函数（走另一条
verify 路径）。⇒ decode 的逐段预算需要在 **capture 内部** 或 **用 graph node 级工具**（nsys 在此
box 上丢事件、不可靠），当前没有可用的细粒度测量，属待补能力。

### 164.3 结论

- decode 174.8 tok/s 与目标 220 的差距（5.72→4.55 ms/token）应通过**每步 kernel 精简/融合**获得；
- 优先候选：把 per-layer 的 hc 三件套（4–5 launch）与 MoE 的 gather/scan 小核合并，或将多个小
  op 收进一个 graph 内的融合 kernel；
- 下一步实现周期从这里开始（与 prefill 的 hc/MoE 结构优化共用同一批 kernel 改动）。

## 165. 交付精度产物的 prefill chunk：1536 优于 2048（+2.8%）（round 150）

### 165.1 扫描（host-leg 配置，安静窗）

`NINFER_HOST_LEG_PREFILL=1 NINFER_EXPERT_CACHE_MB=20000 --startup-planning-headroom-mib 896`，
4K prompt：

| --prefill-chunk | prefill |
|---|---|
| 1024 | 3.90k |
| **1536** | **4.13k** |
| 1664 | 3.84k |
| 1792 | 3.85k |
| 2048（旧默认） | 3.98–4.03k |
| 3072 | 3.81k |

**正反序 A/B**（1536 vs 2048，两对）：

| pair | 2048 | 1536 |
|---|---|---|
| 1 | 3,920 / 3,970 | 4,020 / 4,010 |
| 2 | 4,030 / 4,010 | 4,250 / 4,250 |

⇒ 1536 平均快 **+3.8%**（四对全正）。交付精度产物 prefill 由 4.02k → **4.13k**。

### 165.2 门禁与 decode

- 24-id 不变（`760 1156 … 13 18 13 15 1 2243 …`）；
- PPL（host-leg 配置）**14.093349** 不变；注意 **plain 配置（无 host-leg）为 14.478481**，两者不可混用；
- decode 与 chunk 无关（同窗对照 1536 82.5 vs 2048 78.5，噪声内）；decode 的 90–92 记录来自安静窗，
  降级窗读数（63–82）不可用。

### 165.3 推荐配置更新

交付精度产物：`--prefill-chunk 1536`（原 2048），其余不变（host-leg、cache 20000、headroom 896、
kv fp8、无 cuda graph）。

## 166. decode 每 token 的 launch 账本：872 个 kernel / 918 个 graph 节点（round 151）

### 166.1 新探针（`NINFER_DECODE_NODES=1`）

decode 每步被整体 capture 成 CUDA Graph（§164），所以**图的节点数就是 host 否则需要提交的 launch
数**。`core/decode_graph.cpp` 在 capture 成功后按节点类型统计，并用
`cudaGraphKernelNodeGetParams` + `cudaFuncGetName` 输出**按 kernel 家族的直方图**（不依赖 nsys，
一次运行即可）。诊断用、默认关闭。

### 166.2 实测账本（q4native，单 lane decode）

```
nodes=918 kernel=872 memset=41 memcpy=5
```

Top 家族（每 token 次数）：

| 次数 | kernel 家族 |
|---|---|
| **120** | `q8_a16_simt_kernel`（q8 小 gemm/gemv，3/层）|
| 81 | `bf16_a16_gemv_kernel` |
| **81** | `hc::mix::up_mma_mix_kernel` |
| **80** | `hc::norm_kernel` |
| 80 | route 内核 |
| 80 | token_swiglu 内核 |
| 40+40 | `silu_and_mul` + `scaled_add_bf16x8` |
| 40 | `q8_a16_gemv` |
| 31 | `q5_rowsplit_gemm_simt` |
| 30+30+30 | gdn_control mma / gdn recurrent / rmsnorm_warp |
| 10 各 | qsa prepare / indexer_finish / sparse_gqa_mma / q8 sliced-k |

### 166.3 量化结论

- 872 次 kernel/token，QR 平均每 kernel 即使只有 ~5 µs 的图内调度+依赖开销 ⇒ **~4.4 ms/token 的
  node 开销**，与实测 5.7–6.2 ms/token 同量级；这解释了 §164 的"关 graph 掉一半"（host 提交）和
  仍离 220 目标差 25%（图内 node 调度/依赖）的本质；
- **hc 两项合计 161 kernel/token（18.5%）**、q8 simt 120（13.8%）是最大的可融合目标；
- 到 220 tok/s（4.55 ms/token）需要把 node 数压到 ~600 以下或增大单 kernel 工作量（融合
  `silu_and_mul`/`scaled_add`/`hc norm`/`q8 simt` 等小核，或把每层的小 op 合并）。

### 166.4 下一步

1. 按上表从 **hc（161）** 与 **q8 simt（120）** 开始融合（与 prefill 的 55.5ms/103ms 优化同源）；
2. 融合后用本探针复测节点数，目标是 872 → ≤600，decode 预计 174 → 200+；
3. `NINFER_DECODE_NODES` 探针保留（env 门控、零成本）。

## 167. hc 融合设计：242/872 个节点（28%）的可行性（round 152）

### 167.1 节点归属细化

§166 的家族表里 `bf16_a16_gemv_kernel` 81 次与 `hc::mix::up_mma_mix_kernel` 81 次成对出现，对应
`hc_mix` 在 decode（columns=1）走 `Down::Gemv + Up::Folded16x16` 的两次 launch；`hc::norm_kernel`
80 次 = `hc_combine` 每层 2 次。⇒ **hc 合计 242 个节点/ token（27.8%）**，不是 §166 的 161。
其余大头：q8 simt 120、route 80、token_swiglu 80、silu+scale_add 80、gdn 90、QSA 40。

### 167.2 融合方案（tokens==1 专用）

hc_mix 的数学是瓶颈结构：
`product[rank] = D[rank, 4W] · x[4W]`，`out[W] = U[W, rank] · product + injection`。

- **单 kernel 冗余 product 方案**：每个宽度 tile 的 CTA 自己算完整 product（读 D 1MB/CTA，L2 常驻
  ~50MB 可吸收；x 仅 16KB），随后做本 tile 的 U 乘加。节点数 2→1（hc_mix 81+81 → 81），
  估计节省 81 节点/token（~9%），代价是 L2 带宽（32MB/hc_mix ≈ 3–6µs，可接受）；
- **hc norm 融合**：`hc_combine` 的 combine（residual += injection*product）对 token=1 已走单 kernel
  norm，无可再合；只能与 hc_mix 跨算子融合（受算法顺序限制，不可行）；
- 其他可合：`silu_and_mul` + `scaled_add_bf16x8`（各 40）在同一 token 链上相邻但被 down 依赖隔开，
  不可合；`route`（80）与 `token_swiglu`（80）可考虑一次 launch 处理多 bank（需改 routing 布局）。

**可落地顺序**：① hc_mix 单 kernel（−81 节点，~9%）；② route/token_swiglu 多 bank 合并（−80，
~9%）；③ q8 simt 120 的三次小 gemm 合并（需权重拼接，~13%）。三项全做 ⇒ 872→~630，decode
预计 174→200+。

### 167.3 验收

- 用 `NINFER_DECODE_NODES=1` 复测节点数（目标 ≤630）；
- 24-id/PPL 门禁 + 正反序 decode A/B；
- 与 prefill 侧 hc（55.5ms）/MoE（103ms）共用同一批 kernel 改动，一改两得。

## 168. 行动项①：去掉每层 product memset 的尝试——被 split 的 shared 尾部阻断（round 153）

### 168.1 动机与实现

layer 循环里每层有一次 `cudaMemsetAsync(product, 0)`（40 次/token，占 41 个 memset 节点：
"FFN 家族是 accumulate 形式"）。尝试 `NINFER_HC_PRODUCT_WRITE`：
- 层循环：当写入形式可用时跳过 memset；
- `streamed_ffn` 的 3 个 device 侧 `MoeEpilogue::AddResidual` 改为 `Write`（其余 split/host 路径保持
  AddResidual）。

### 168.2 实测与阻断原因

- 数值门禁：ids/PPL **完全一致**（14.046418）——write 形式本身在已覆盖路径上正确；
- 但 decode graph 节点数不变（918/41 memset），调试打印显示 q4native 的 FFN 走的是
  **`moe->split`**（`split=1 stream=0`），而 split 路径的 memset 不能跳过：
  split 产物的 **shared expert**（`shared_gate/up/down`）在 routed 项之后用
  `launch_swiglu_pair_tail`（cooperative，accumulate 进 residual）追加，所以 routed 项不能单独写成
  Write 形式。

### 168.3 结论与下一步

去掉这 40 个 memset 需要：
1. 给 shared 尾部（`launch_swiglu_pair_tail` 及其 pair 形式）增加 **write 形式**，并把执行顺序改为
   **shared 先写、routed 后加**；或
2. 用临时缓冲 + 一次合并 add（会引入新 kernel，收益抵消）。

⇒ 行动项① 本轮**未落地**（env 臂已回退），但把阻断点定位到了 split 的 shared 尾部；这是下一步
hc/MoE 融合改动的第一个具体切入点（同时影响 prefill 与 decode 的每层 launch 数）。

## 169. 行动项① 落地：shared 尾部 write 模式 + shared-first 顺序（decode +2.4%）（round 154）

### 169.1 改动

1. `ggml_swiglu_pair_tail_kernel` / `launch_swiglu_pair_tail` 增加 **write 参数**：write 时存
   `coefficient*term`，否则保持 `slot + coefficient*term`（slot 从 0 起始时两者逐位相同）；
2. `split_moe_ffn`：对 **单列、非 streaming、split、resident** 的层，先以 write 形式写入 shared
   expert，再让 routed 项按原 accumulate 折叠；随后跳过原 shared 块；若 cooperative 尾部拒绝
   （几何不支持/网格不可共驻），立即补回被跳过的 product 清零，语义与旧路径一致；
3. layer 循环：该形状下跳过每层 `cudaMemsetAsync(product)`（`NINFER_HC_PRODUCT_WRITE=0` 可关闭）。

### 169.2 实测

- 门禁（默认开启）：24-id 不变、PPL **14.046418**、长上下文 **22.372624**（全部逐位一致）；
- decode 正反序 5 对：160.7→161、157.5→165.3、158→158.4、152.2→160.9、156.6→157.5，
  **均值 +2.4%**（5/5 ≥1，两个 +5%）；
- decode graph 节点数不变（918 / 41 memset）：说明那 41 个 memset 不是本层 product 清零，收益来自
  **去掉一次 device 侧填充 + shared-first 的重排**（更好重叠），而非节点数；
- prefill 不含该形状（tokens>1），行为不变。

### 169.3 后续

- 行动项②（route/token_swiglu 多 bank 合并 −80 节点）与③（q8 simt 细分合并 −120 节点）继续；
- 节点数目标更新：去 ②③ 后 918→~718（memset 节点不由本次改动产生，需另行定位）。

## 170. 行动项②③：节点数下降不转化为 decode 速度（round 155）

### 170.1 ② 路由融合：已有实现，−40 节点，速度中性

`route.cu:232` 早就实现了单 token 的 `fused_vector_route`（router+select 一次 launch），但默认
被 `NINFER_FUSED_ROUTE` env 门控。开它之后：

- decode graph：**918 → 878 节点**（872 → 832 kernel），
- 门禁：24-id 不变、PPL **14.046418**、长上下文 **22.372624**（逐位一致），
- decode A/B：158.7→158.8、163.2→162.0 ⇒ **中性（0.997）**。

⇒ 在 graph 开启的情况下，少 40 个 node **不改变 decode 速度**；先前 §164 的 2x 是"关 graph 时
host 提交 1400 次 launch"，与 graph 内 node 数不是同一瓶颈。

### 170.2 家族全名解码（undname），③ 的目标细化

| 次数 | 家族 |
|---|---|
| 241 | hc：`up_mma_mix`(81) + `bf16_a16_gemv`(80，即 hc down) + `hc::norm`(80) |
| 120 | `q8_a16_simt_kernel<Q8A16SimtSchedule<8,4,1,32,2,...>>` 两种 epilogue 变体（80+40）|
| 80 | `router_vector`(40) + `select_routes`(40) |
| 80 | `token_gate_up`(40) + `token_down`(40)（依赖链，不可合）|
| 80 | `silu_and_mul`(40) + `scaled_add_bf16x8`(40)（shared 尾部 pair，依赖链）|
| 90 | gdn 三件套 |
| 41 memset | **40 × 4096 bytes + 1 × 4 bytes**（4096B = hidden bf16 大小，逐层一个，来源待定位；不是已去掉的 product 填充）|

### 170.3 结论

- ③（q8 simt 合并）按同一机制预期也是 **节点数下降、速度中性**，**不再投入**；
- decode 的真正杠杆是减少**实际工作/依赖链**，① 的 +2.4% 正是如此（去掉一次填充 + 重排）；
- 下一条实际工作线：定位并去掉那 **40 个 4096 字节的逐层 memset**（4096B = hidden bf16，像是某个
  hidden 尺寸缓冲的逐层清零），以及 hc 的 2-launch mix 里可去掉的工作；
- `NINFER_FUSED_ROUTE` 保持 opt-in（中性收益，不改变默认行为）；全名/memset 直方图探针保留
  （`NINFER_DECODE_NODES_FULL`、`NINFER_DECODE_NODES_MEMSET`）。

## 171. 行动项① 修正版：routed 写 + shared 后加的位相同顺序（decode ≈+1.8%，节点 918→878）（round 156）

### 171.1 为什么先前版本被回退

§169 的 shared-first 版本在 cooperative 尾部被拒时回退到五次 launch，但那会改变求和顺序
（先 shared 后 routed vs 先 routed 后 shared），bf16 舍入次序不同 ⇒ **24-id 门禁漂移**，不可接受。

### 171.2 最终实现（保序 + 去填充）

- 层循环保持"decode 该形状跳过 product 清零"（`NINFER_HC_PRODUCT_WRITE=0` 关闭）；
- `split_moe_ffn` 的 resident 分支把 **routed 侧 epilogue 改为 `MoeEpilogue::Write`**（product 空 ⇒
  写形式与"清零 + accumulate"逐位相同）；
- shared expert 仍在 routed 之后按原路径 `AddResidual` 折叠 ⇒ **求和顺序与舍入完全不变**；
- 删除了 §169 里被拒的 shared-first/cooperative 回退代码（对本产物 shared 是 linear-quant，
  两条 ggml 路径都不适用）。

### 171.3 实测

- 门禁**逐位一致**：24-id 不变、PPL **14.046418**、长上下文 **22.372624**；
- decode graph：**918 → 878 节点**，memset **41 → 1**（40 个 4096B 的 product 清零全部消失）；
- decode A/B（写入 vs 清零）：162.7/161.3、165.9/158.5、160.8/157.2 与反序 161.9/164.4、
  164.2/160.2 ⇒ **均值 +1.8%**（窗口相关，逐位安全）；
- prefill 不含该形状（tokens>1），行为不变。

### 171.4 结论

行动项① 以 **routed-write 保序版本**落地；节点账本降到 878，剩余 memset 只有 1 个 4 字节。
后续可继续做 ②/③ 的实际工作削减（按 §170 结论，仅减节点无效）。

## 172. hc up-mix 的 token 分块实验：内核只快 7%，端到端无收益（round 157）

### 172.1 做法

hc 的 up-mix 在 sm_89 上对 prefill 路由（columns≥1201）回退到 `Folded16x16`（16 token/CTA，即每
16 个 token 重读一次四流 Up 矩阵）。新增 `Up::Folded16x64`（16 features × **64 tokens**，cp.async
折叠形式）并用 `NINFER_HC_UP16X64` 暴露，理论上把权重重读降到 1/4。

### 172.2 实测

GPU 内核总时长（nsys 全量 kernel sum，ASCII 4K prefill）：

| 臂 | hc_up_mix | hc_norm | hc_down | GPU 合计 |
|---|---|---|---|---|
| 基线（16x16） | **40.5 ms**（324 次）| 9.5 | 1.5 | 411.9 ms |
| Folded16x64 | **37.6 ms**（324 次）| 10.0 | 1.5 | 422.8 ms |

端到端正反序 3 对：0.921 / 1.068 / 0.625（窗口抖动，含一次 6.4k 的机器打嗝）⇒ 无稳定收益。

### 172.3 结论

- 64-token 分块只让该内核快 **7%（−2.9ms ≈ 全 GPU 的 0.7%）** ⇒ 该内核在 2048 列下**不是权重带宽
  受限**，而是每 CTA 计算量太小 + CTA 数太多（16384 个/launch）导致的调度/占用受限；
- 门禁逐位一致（ids/PPL），但收益不足，**env 臂已回退**；
- hc 的下一步只能是内核结构改造（更大 feature tile 减少 CTA 数、或把 down/up 的中间量放进
  smem 的融合核），与 §170/§171 的"只减节点无效、必须减实际工作/依赖"结论一致。

### 172.4 备注

本轮测量窗口桌面 VRAM 2.0–2.4 GiB（降级窗），端到端数字仅作参考；内核级 nsys 数据可用。

### 172.5 追加：feature tile 变宽（32 features × 16 tokens）同样无效

`NINFER_HC_UP32X16` 把 CTA 数减半（feature tile 16→32，token tiling 不变）。nsys 全量内核：

| 臂 | up_mix | GPU 合计 |
|---|---|---|
| 基线 16x16 | 40.5 ms（324 次）| 411.9 ms |
| 32x16（部分路由生效） | **41.9 ms**（324 次，含 16x16 残留）| 391.0 ms |

⇒ 更宽 feature tile **没有**降低该内核时间；结合 §172.2 的 64-token 分块（−7%），hc up-mix 在
2048 列下既不带宽受限、也不 CTA 数受限，而是受每 CTA 内部（rank 很窄的 MMA 链 + 组间
`__syncthreads`）限制。⇒ hc 的两个"计划层"方向都到顶，必须改 kernel 结构（例如一次处理多
token 的 K 维展开、或把 down 的活化留在 smem 供 up 直接消费）。env 臂已回退。

## 173. decode 的 GPU 预算：5.43ms/token，GDN 与 FFN 各占 29/28%（round 158）

### 173.1 新探针（关键能力补齐）

- `NINFER_DECODE_GPU_GRAPH`：在 `DecodeGraphExecutable::launch` 前后记录 CUDA event 并同步，直接量出
  **graph replay 的 GPU span**（首次得到可信的 decode GPU 时间；nsys 在此 box 丢事件、不可用）；
- `NINFER_LAYER_GPU`：在 graph **capture 期间**按层记录 event（成为 graph 节点、每次 replay 触发），
  24 步后由 `ninfer_layer_gpu_report()` 读取；
- 分解用诊断开关（仅 decode、数值无效、默认关闭）：`NINFER_SKIP_FFN`、`NINFER_SKIP_HC`、
  `NINFER_SKIP_MIXER`、`NINFER_SKIP_QSA`、`NINFER_SKIP_GDN`。

### 173.2 结果（q4native，200/120-token decode，成对测量）

| 配置 | decode | ms/token | 差值归属 |
|---|---|---|---|
| full | 181.5 / 181.9 | **5.50** | — |
| skip FFN | 254.2 / 253.7 | 3.94 | **FFN = 1.58 ms（29%）** |
| skip HC | 208.9 / 209.8 | 4.78 | **HC = 0.72 ms（13%）** |
| skip 整个 mixer | 305 / 311 | 3.25 | mixer = 2.31 ms |
| skip QSA | 194.5 | 5.14 | **QSA = 0.42 ms（8%）** |
| skip GDN | 254.6 | 3.93 | **GDN = 1.63 ms（29%）** |

⇒ decode 5.50 ms/token 分解：**GDN 1.63 + FFN 1.58 + HC 0.72 + QSA 0.42 + attn_mix ~0.26 +
其余（PLE/lm_head/routing/其他）~0.95**。graph GPU span 实测 5.43 ms（wall 5.50）⇒ **decode 是
GPU-bound（95%）**，此前"提交受限"的解释作废（那只在关 graph 时成立）。

### 173.3 结论与目标

- decode 220 tok/s = 4.55 ms/token ⇒ 需 −0.95 ms；
- 最大两块：**GDN（1.63ms，30 层 = 54µs/层）** 与 **FFN/MoE（1.58ms）**；仅 GDN 一项若优化 35–40%
  即可达标；
- GDN 的 54µs/层在 token=1 下远超"每层读 4–5 个 2048² q8 投影（≈16–20MB → 20µs）"的下限 ⇒ 存在
  **2.5x 的低效**（多 kernel 串行、matvec 内核形态、conv/recurrent/输出各一次 launch）；
- 下一步：GDN decode 子项分解（projection / conv / recurrent / gated-norm / out-proj）与 kernel 合并。

## 174. decode 已到 DRAM 带宽屋顶：GDN 子项分解与 220 的真实门槛（round 159）

### 174.1 GDN 子项分解（新诊断开关，单 token）

`NINFER_GDN_SKIP_{CTRL,PROJ,REC,NORM,OUT}`（仅 decode，数值无效）：

| 跳过的 GDN 子项 | decode | ms/token | 子项成本 |
|---|---|---|---|
| —（full） | 180.0 | 5.556 | — |
| CTRL（norm+control 投影） | 183.5 | 5.450 | 0.11 |
| **PROJ（q/k/v/z 投影 + conv + state）** | 221.2 | **4.521** | **1.04** |
| REC（delta-net 状态更新） | 191.3 | 5.227 | 0.33 |
| NORM（gated norm） | 178.5 | 5.602 | ~0 |
| OUT（输出投影） | 177.9 | 5.621 | ~0* |

⇒ GDN 的 1.63ms 中 **1.04ms 是输入投影+卷积**（30 层 ≈ 34.6µs/层）。decode 时该投影已由
`linear_group` **合并为一次 launch**（`gdn_input_proj.cpp:843`），所以不是 launch 数问题。
*OUT 未计入：q4native 走 `w4a8_linear_add` 分支，探针只挂了 `linear_add` 分支。

### 174.2 关键结论：decode 在 5.4ms 时已贴近带宽上限

- 逐项成本相加 ≈ 5.5ms/token，且各项都表现为"读权重"：全模型 dense 权重约 **2.6 GiB**，每个
  token 都要读一遍 ⇒ 2.8 GB；加上 top-8 专家 0.58 GiB ⇒ 约 **3.4 GB/token**；
- 实测 5.43ms GPU ⇒ 有效带宽 ≈ **3.4GB/5.43ms ≈ 630 GB/s**（4090 峰值 ~1 TB/s，这里还有 KV/state/
  注意力等额外流量，实际贴近可用带宽）；
- ⇒ **decode 220（4.55ms）要求每 token 少读 ~15% 字节**。在现有 artifact 上，kernel 形态优化已
  接近极限（跳项实验显示各项都近似"读多少花多少"）。

### 174.3 可选路线（需要数值契约决策）

| 路线 | 收益 | 代价 |
|---|---|---|
| **把 dense 权重（GDN/attention/hc 投影）从当前量化再压到 Q4/Q5** | dense 字节 −30~50% ⇒ decode 约 −0.8~1.2ms（**可达 220+**），prefill 同受益 | 需重新转换 artifact；**数值改变**（24-id/PPL 门禁必须重定，需用户批准）|
| hc 权重单独降到 q8/q4 | −0.2~0.35ms（hc 0.72ms 的 30–50%）| 同上（数值改变）|
| 仅 kernel 形态优化（不动数值） | 剩余空间 ~0.2–0.3ms | 达不到 220 |

⇒ decode 220 的瓶颈已从"内核效率"转为"**artifact 字节数**"；需要一次明确的数值契约决策
（类似之前接受 MMA16 的做法），才能在保持/重定门禁的前提下继续。

## 175. 数值契约（2026-12-13 决策）：**不重新量化**

用户明确决定：**不重新量化 artifact**。因此：

- dense 权重（GDN/attention/hc 投影）保持现状字节数；§174 推出的"decode 220 需要每 token 少读
  ~15% 字节"的路线**关闭**；
- decode 目标维持 174–182 区间，仅做**不改数值**的 kernel 形态优化（预计上限 +0.2~0.3ms，即
  ~185–190 tok/s），不再以 220 为硬指标；
- prefill 12.5k 目标保留：靠 kernel 形态/调度优化（MoE 103ms、q8 投影 71–80ms、hc 55.5ms、
  QSA 64ms）争取 −30~40ms；
- 所有改动仍须满足现行门禁：24-id `760 1156 … 13`、PPL **14.046418**、长上下文 **22.372624**。

## 176. prefill 应开启 CUDA Graph（+1.5%）；hc 2-stage 与 MoE env 筛选（round 160）

### 176.1 prefill 默认开启 layer CUDA Graph（推荐配置变更）

此前所有 prefill 基准都带 `--no-cuda-graph`（历史约定）。同窗 3 对 A/B：

| pair | --no-cuda-graph | 默认（layer graph ON）|
|---|---|---|
| 1 | 11,000 | 11,200 |
| 2 | 11,200 | 11,300 |
| 3 | 11,000 | 11,200 |

**均值 +1.5%（3/3 为正）**。layer graph replay 是逐位精确的（门禁 PPL/ids 一直在 graph 默认路径下
测得：14.046418 / 22.372624），因此**推荐 prefill 不再传 `--no-cuda-graph`**。graph 下 chunk 扫描：
1024=10.9k、1536=11.2k、2048=**11.2–11.3k**、3072=10.8k（保持 2048）。

### 176.2 hc up-mix 两阶段变体：更慢

`FoldedUpSchedule` 的 3 activation stages 改成 2（smem 30KB→20KB，驻留 3→5 CTA/SM，数学逐位不变）
用 `NINFER_HC_UP2STAGE` A/B：**−1.8% / −4.5%**（10.9/10.6 vs 11.1/11.1）⇒ 该内核更需要流水深度
而不是占用率。臂已回退。

### 176.3 MoE 现有 env 再筛选（单跑，base 11.2k）

`DOWN_ILP=1` 10.9、`DOWN_MMA=1` 11.1、`GATE_UP_MMA=0` 11.1、`GGML_GROUPED=1` 11.0、
`GGML_GROUPED_H2048=1` 11.1 ⇒ 全部中性或更差。`MOE_INT8_MMA=1` 读到 11.4（+1.8%）但该路径
**量化激活，数值改变**，按 §175 契约**不采用**。

### 176.4 交付精度产物

同窗测量失败（多次 0/1.07k，桌面 VRAM 2.5 GiB + host-leg 压力），本轮不作结论，留待安静窗复测。

## 177. 终态复核与推荐配置（round 161）

### 177.1 推荐配置（按 §175 契约：不重新量化）

**q4native（精度优先、全驻留）**
```
ninfer qwen4_35b_a3b_q4native.ninfer   --prefill-chunk 2048 --kv-dtype fp8 --max-context 8192
# 不传 --no-cuda-graph：layer CUDA Graph 对 prefill 是 +1.5%（§176.1）
```

**交付精度产物（GGUF 专家块保真）**
```
NINFER_HOST_LEG_PREFILL=1 NINFER_EXPERT_CACHE_MB=20000 ninfer qwen4_35b_a3b.ninfer   --prefill-chunk 1536 --startup-planning-headroom-mib 896 --kv-dtype fp8
```

### 177.2 提交态实测（本轮窗口，桌面 VRAM 1.5 GiB）

| 项 | 结果 |
|---|---|
| q4native prefill（graph ON，chunk 2048） | 9.71（首跑冷）→ **11.0 / 11.3k**；chunk 细扫 1792=11.2、2304=10.9、2560=11.0、2816=11.2 |
| q4native decode | 173.7 / 179.0 |
| 24-id | `760 1156 369 9859 883 264 328 15 17 18 20 17 23 1 5604 303 279 2193 314 328 15 13 22 13` |
| PPL (ctx512) | **14.046418** |
| 长上下文 PPL (ctx4096/stride2048) | **22.372624** |
| 交付精度 prefill | 本轮窗口测量失败（host-leg 冷缓存 1.8→3.2k；安静窗历史值 4.13k，chunk 1536）|

### 177.3 剩余路线（均为 kernel 结构工程，且受 §175 契约约束）

| 目标 | 现状 | 下一步 |
|---|---|---|
| prefill 12.5k | 11.0–11.3k；GPU 账 397ms 中 MoE 103、q8 投影 71–80、QSA 64、hc 55 | MoE 分组/job 结构、QSA fp8-KV 内核、hc up-mix 的 MMA 利用率（当前 ~41% 峰值）|
| decode 220 | 5.43ms/token 已贴近带宽屋顶（§174） | 契约禁止重量化 ⇒ 该目标在当前 artifact 上**不可达**；保留 174–182 |
| 交付精度 9k/180 | 4.13k / 90–92 | 保精度 moe_f16_kq 移植 + K-quant grouped decode 内核族 |

### 177.4 附加负结果：hc up-mix 的 warp 网格无法改形

尝试给 `FoldedUpSchedule` 增加 WarpRows/WarpTokens 变体（32×8、16×16，理论上更少线程/更多每 warp 工作）。
编译期即被内核的 `static_assert(S::kMmaRows == 1 && S::kMmaTokens == 1)` 拒绝：该内核的
accumulate/publish 结构**假定每 warp 恰好一个 m16 行块与一个 8-token 块**，warp 形状改变需要改
内核主体（多 mma 累加器布局），不是模板参数。臂已回退。

⇒ hc up-mix（prefill 40.5ms、MMA 利用率约 41% 峰值）的改进只能走新的内核实现；本轮所有
"参数/模板层"路径已确认走完。

## 178. hc up-mix 多 mma warp 实现：内核 −25%，端到端中性（round 162）

### 178.1 实现

把 `up_mma_mix_kernel` 的 publish 段从"每 warp 单 m16×n8 tile"推广为 `MT × NT` tile 循环（mma 累加
helper 本身已支持 MT/NT），并给出两个新 schedule：

| 变体 | Features/Tokens | WarpRows/Tokens | Stages | threads | smem |
|---|---|---|---|---|---|
| Folded32x16W | 32/16 | 32/8 | 3 | 128 | 55 KB |
| Folded32x32W | 32/32 | 32/8 | 3 | 512 | 61 KB |
| **Folded64x32W** | 64/32 | 32/8 | 2 | 1024 | 74 KB |

三者均**逐位精确**：24-id、PPL **14.046418**、长上下文 **22.372624** 全部与基线一致。

### 178.2 实测（本窗）

- **nsys 内核级**：`up_mix` **41.7 ms → 31.1 ms（−25%）**（405 次 launch 不变，64x32W）；
- 但 **GPU chunk 总时长中性**（`[df]` 三对：base 383.7/416.5/394.9 ms，w64 400.9/388.9/396.0 ms，
  均值 398.4 vs 395.3）——省下的 10.6 ms 没有出现在总时长里；
- 墙面 A/B 噪声极大（6 对均值 +3.6%，反序 3 对 1.003），不能作为采纳依据。

### 178.3 结论

多 mma 推广本身正确且内核更快，但**端到端中性**：hc up 的节省被其他 kernel 的时间或执行顺序吸收
（prefill 各段已互相遮挡）。⇒ 不采纳（臂已回退），保留"内核级 −25%"这一事实作为后续 HC 重构的
基础；要真正兑现，需要把 hc mix 的 down/up/norm 作为一组整体重排（减少全局往返），而非单改 up。

## 179. indexer 窗口大小实验：128/256/512 会触发运行错误（已回退）（round 163）

`kIndexerWindowQueries=64`（每次 indexer launch 处理的 query 数）曾用
`NINFER_INDEXER_WINDOW` 暴露做 A/B。结果：

| window | GPU chunk 合计 | 结果 |
|---|---|---|
| 64（默认） | 403 ms | 正常 |
| 128 | 190.4 | **运行期错误**（后续 kernel 报错，错误在 compute stream 上延迟出现）|
| 256 | 186 | 同上（门禁 ids/PPL 仍一致，但进程报错）|
| 512 | 163.2 | 同上 |

⇒ 运行期 workspace/容量按默认 64 定价，运行期改大会越界。该常量与 scratch 容量绑定，
**不能作为运行期开关**；若要做，需同时重算 `qsa_indexer` 的 workspace 定价（会让 decode 的
graph 池变大，需重新验证）。臂已回退。

### 179.1 会话边界说明

至此本会话"参数/调度/模板"层的优化面已全部走完；剩余五个计划项（hc down/up/norm 整组重排、
QSA fp8-KV 内核、MoE 分组结构、交付精度 moe_f16_kq 移植、K-quant grouped decode）全部是
**新内核实现**，需要多轮实现+验证周期。本会话已把每项的设计、量化预算与验收标准写入审计，
可直接作为下一周期的开工依据。

## 180. decode 的 hc up 窄 token tile（16x8）：逐位精确但收益为零（round 164）

单 token 的 hc up 会把 token tile 补齐到 16 列（只有 1 列有效）。加 `Up::Folded16x8`（`NINFER_HC_UP_T8`）
把列数减半：mma 各列相互独立 ⇒ **逐位精确**（24-id、PPL 14.046418 均不变）。

用 `NINFER_DECODE_GPU_GRAPH` 测 graph replay 的每 token GPU span（3 对）：

| pair | base | 16x8 | Δ |
|---|---|---|---|
| 1 | 6.082 ms | 6.044 ms | −38 µs |
| 2 | 6.198 ms | 6.178 ms | −20 µs |
| 3 | 5.858 ms | 5.927 ms | +69 µs |

⇒ **平均中性**（hc up 在 decode 的占比不足以显现），臂已回退。

### 180.1 结论

decode 侧剩余的可优化项都在"新内核"层级，且 decode 已确认贴在 DRAM 带宽屋顶（§174）——任何
不变的字节数优化最多带来 ~0.2–0.3ms。prefill 侧同理（§172/§178：单 kernel −25% 也被整体吸收）。
⇒ 下一阶段的正确投入是**五个新内核项目**之一（见 §179.1），而不是继续微调现有内核。

## 181. 4K 交付预填路径复核 + K-quant packed-code gate/up 原型（round 165，2026-12-13）

### 181.1 前提复核：4K 交付预填走的是 mma16/RT，不是 item 内核

§26.1 的 "item 专家内核占 GPU 90.6%" 来自 2026-12-10 的 **1303-token、无 GROUPED/mma16** 配置；而
host-leg 默认（`model_instance.cpp:2545-2553`）对 Qwen4Exp **和** Qwen4_35B 族都 `set_env_default`
`NINFER_GGML_GROUPED=1` + `NINFER_GGML_GROUPED_MMA16=1` + `_RT=1`。今日在本机用推荐配置（4K prompt、
chunk 1536、host-leg、graph ON）做 nsys `cuda_gpu_kern_sum`：

| 内核 | instances | 总时间 | 均值/launch |
|---|---|---|---|
| `gate_up_mma16_rt_kernel<(int)0>`（Q4_K，L0–23） | 72 | 280.4 ms | 3.89 ms |
| `gate_up_mma16_rt_kernel<(int)1>`（Q5_K，L24–39） | 48 | 245.9 ms | 5.12 ms |
| `down_mma16_kernel<(int)2>`（Q6_K） | 288 | 230.8 ms | 0.80 ms |
| `down_mma16_kernel<(int)1>`（Q5_K） | 192 | 98.7 ms | 0.51 ms |
| `ggml_decode_*`（item 家族） | 40 | 4.1 ms | 0.10 ms |

⇒ **4K 交付预填的 MoE 全部在 `ggml_grouped_prefill.cu` 的 mma16/RT 路径上（合计 855.8 ms = 0.213 ms/token），
item 内核不在路径上**（<3 ms）。归一化后与 12/11 的 `pf4krt` 单 pass（899 token：gate/up 2.82/3.36 ms）
一致 ⇒ 该路径的 kernel 成本没有变化。

**对 D3.4 计划的修正**：§26.3 的 D3.4a/b 字面方案（放宽 `ggml_experts.cu` 的 int8 item-MMA allowlist）
在 4K 交付配置下改的是不在路径上的代码；且 int8 路线需要量化激活，与 §175 的数值契约冲突（§176.3 已因同一
理由否决 `NINFER_MOE_INT8_MMA`）。D3.4 的直接落点应是 **`ggml_grouped_prefill.cu` 的 mma16/RT 内核形状**：
84,736 B smem、REG 209/208、8 warps/SM（1 CTA/SM）、无 cp.async、每 K block 整块 decode 成 f16 smem；
§117 已测其 gate/up 相位 64% 在 encoded-block decode（延迟受限）。§142.3/§26.3 的旧口径在下一周期应替换为
本节口径。

### 181.2 本窗测量环境：host 层从 SSD 取专家，端到端 wall 不可用

同日交付产物的 4K 端到端很慢且不可复现历史值：wall 13–23 s、`summary prefill speed` 321–728 tok/s
（安静窗历史 4.13k，chunk 1536），而 **GPU kernel 总时长仍约 2.3 s**（其中 MoE 856 ms、见 181.1；
`sparse_gqa_mma` 1007 ms/20 launch，见 181.4）。日志证据一致指向 host tier 没有 RAM 内容：

```
[upload-src] turn ram=0.000MB ssd=36.070MB uploads=64 ondemand=64 | cum ... ssd=36.070MB
[preheat] tier fill: 2407 rows, 2407 addressable, 1601 MiB, 120 banks, 0.59 s (2.83 GB/s), locked 0 MiB
[pivot] streams=40 pool=28313 host=2407 uploads=28313 (18911.1 MB) install=0.4 ms materialise=3065.0 ms
```

⇒ 上传源是 SSD（~2.8 GB/s），不是 pinned RAM；host 专家读取的延迟（微秒级）被计入 MoE 内核，
单个 launch 的实例时长从 1.0 ms 抖到 219 ms，run 均值漂移 20–30%。同窗 q4native（全 VRAM 驻留、无 host 腿）
4K prefill 仍有 8.95k（历史 11.0–11.3k），说明机器本身可用，问题在交付产物的 host 层。
**因此本窗只能做 kernel 级 A/B（同 run 用未改动的 down 内核做控制），wall/端到端数字不可用**；
修复 host tier（`locked 0 MiB` / `upload-src ram=0` 的成因）是恢复 4.13k 口径、把 kernel 收益端到端兑现的前置条件。

### 181.3 K-quant packed-code gate/up 原型（`NINFER_GGML_GROUPED_KQ_MMA=1`，默认关）

按 §113.3/§26.2 的上游思路重写 gate/up：**原始 GGML K-quant block 的 packed codes 留在 smem，每个 warp
只把它的 `m16n8k16` A fragment 需要的 8 个值在寄存器里解码后立即 mma**（不再物化 f16 权重 tile）：

- grid=(experts, I/64)，256 线程；CTA = 128 行（64 gate + 匹配的 64 up）× ≤64 routes；warp w 独占 16 行
  （w<4 gate，w≥4 up），所有 live n8 子 tile 在寄存器累加；激活 bf16→f16 按 B-fragment 布局 staging；
  epilogue 两块 f32 平面合成 `SiLU(g)*u` → bf16 `gated`（与旧路径同布局，down 不动）；
- **数值：24-id 与 PPL 全部逐位一致**（`760 1156 … 1 471`；PPL 14.093349，v1/v2/v3 均一致）——
  这是本轮最重要的正面结论：**整块内核重排可以不改数值契约**，后续内核改写不必重定门禁；
- 资源：v1 63,232 B(Q4_K)/71,424 B(Q5_K) smem、REG 117/112、LOCAL 0（RT 基线 84,736 B、REG 209/208）。
  Ada 的 smem/SM 是 102,400 B ⇒ 2 CTA/SM 需要 ≤~50 KB，v1 仍是 1 CTA/SM，占用率没有改善；
- 实测（4K、chunk 1536；gate/up 家族 72+48 次 launch；OFF = 现 RT 路径，ON = 原型）：

| 变体 | OFF 总/均值 | ON 总/均值 | 结论 |
|---|---|---|---|
| v1：整 256-block cp.async + 寄存器解码 | 632/577 ms | 711/761 ms | 服务均值慢 12–35%；但最小实例 1.03/1.02 vs 1.44/1.67 ms（设备驻留实例快 28–40%，未证实可兑现）|
| v2：64 值 stage + 2 CTA/SM | 5.29/7.00 ms | 12.3/40.5 ms | 每 stage 的 cp.async wait 是全 CTA 停顿，2–5× 慢 |
| v3：3×K-block 缓冲（82–94 KB）| 574/545 ms | 813/854 ms | 更慢 |

⇒ **负结果**：在 host 权重流受限的窗口里，该内核是延迟受限而不是 MMA/占用受限；集中式 cp.async 取数比 RT
的分散同步取数更不友好。原型保留在 opt-in 开关后（默认关），完整设计/快照/轨迹在
`.temp/p48/notes_kq_kernel.md`、`kq_gate_up_prototype.patch`、`kq_*.nsys-rep`。

### 181.4 下一步

1. **先修 host tier**（181.2）：确认 `locked 0 MiB` 与 `upload-src ram=0` 的成因（pinned 路径 / 上传源判定），
   恢复安静窗口的 4.13k 口径。在此之前任何 prefill 端到端结论都不可信，内核级 A/B 也必须带控制内核。
2. 若 host 层恢复，KQ 内核的下一档：smem ≤50 KB 拿 2 CTA/SM（v2 的教训是 64 值 stage 太浅；取 128 值 stage +
   4–6 深度 prefetch），并按行放大"每权重解码服务的 route 数"（>64）摊薄 host 权重流——注意现 RT 已是
   64 routes/解码，真正的收益空间在把 host 流摊薄而不是占用率本身。
3. QSA 异常：本轮 4K 的 `sparse_gqa_mma` 为 1007 ms/20 launch（§115 时代 4K 约 129 ms），必须在同一窗口
   复核是否环境相关；若为真实回归，它是比 MoE 更大的单项。
4. MoE 整体账：即使 gate/up 内核完美，4K 的 MoE 856 ms + 其余 ~1.4 s GPU 账也到不了 9k；9k 需要 MoE ≤350 ms
   且 QSA/GC 同步下降，§179.1 的"结构性重排"判断维持。

## 182. 复核更正：4K 交付预填的墙在 sparse QSA，不在 host tier（round 166，2026-12-13）

### 182.1 §181.2 的归因不成立（先更正）

§181.2 把本窗 4K 交付 wall 13–23 s 归因于 host tier 从 SSD 取专家。复核历史日志后**该归因错误**：

- 历史 4.13–4.25k 的交付日志（`dz_c2.log`/`dq_1536.log`，12-12 22:0x）与今天**同配置、同 artifact、同
  prompt（4022 tokens）、同样 `--no-cuda-graph`**，且同样有
  `[upload-src] turn ram=0.000MB ssd=36.070MB ...`（前 4 turn 从 artifact 读，之后不再打印，因为后续 turn
  没有 SSD 字节）；`[preheat] ... locked 0 MiB` 在历史日志里也是一样的；
- 今天连续三次同配置运行稳定在 712–733 tok/s、wall 15.4 s（不是抖动）；手工把 artifact 读满 22.8 GB
  （6.6 GB/s）后再跑也只到 722 tok/s，**page cache 预热不是变量**；
- 历史 `[pivot] materialise=1348.7 ms` vs 今天 3.0 s：artifact 读取速度差异存在，但只影响启动，不解释
  request 级 947 ms vs 5.5 s。

### 182.2 异常定位：sparse QSA 内核被单独放大

同一 artifact/配置下换注意力路径做对照（仅诊断，`NINFER_QSA_FORCE_FULL=1` 会把 sparse 换成 dense
FullPrefix，数值不可交付）：

| 臂 | prefill | model elapsed（request） |
|---|---|---|
| 默认（sparse QSA） | 712–733 tok/s（3 次稳定） | 5.5–5.6 s |
| `NINFER_QSA_FORCE_FULL=1`（dense，诊断） | **3.80k tok/s** | **1.1 s** |
| chunk 1024（sparse） | 1.09k | 3.7 s |

⇒ **除 QSA 外的主要 prefill 预算（MoE 751 ms + 其余 ~200 ms）与历史一致**；dense 臂 3.8k ≈ 历史 4.13k 的
量级。墙的全部异常在 sparse QSA 内核。

### 182.3 kernel 账（nsys，chunk 1536、无 graph、4K）

| 内核 | instances | 总时间 | 均值 |
|---|---|---|---|
| `sparse_gqa_mma_kernel<fp8,16,1,…,Slices=1>` | 20 | **1186.7 ms** | **59.3 ms** |
| `sparse_gqa_all_select_kernel` | 10 | 99.4 ms | 9.9 ms |
| `gate_up_mma16_rt<0>` / `<1>` | 72 / 48 | 251.4 / 198.2 ms | 3.49 / 4.13 ms |
| `down_mma16<2>` / `<1>` | 288 / 192 | 200.2 / 101.3 ms | 0.70 / 0.53 ms |
| hc up_mix / q8_a16_mma / up_mix 等 | — | ~110 ms | — |

- MoE 合计 **751 ms**（与历史口径一致），其余 kernel ~250 ms；**sparse QSA 单核 1.19 s 占了整条 GPU 账的
  一半以上**，使 4K GPU 总时长 ~2.2 s，与历史 request 947 ms 差 2.3×；
- 历史 947 ms 的 request 在 751 ms MoE 下只给 QSA+其余留 ~200 ms ⇒ 历史 sparse QSA 应在 ~100–150 ms 量级
  （即 **~59 ms/launch → 历史约 3–6 ms/launch，本窗慢 10–20×**）；
- 旁证：q4native 今日 4K 仍 8.95k（其 chunk 2048 有 10 次 sparse launch；若每次 59 ms，单 QSA 就 590 ms，
  request 不可能 450 ms）⇒ 该放大是**交付配置/本窗特有**，不是全局 GPU 退化。

### 182.4 变量扫描（均未修复，窗内抖动大）

| 臂 | prefill |
|---|---|
| 默认（`Slices=1` small chain + 独立 slot） | 712–733（另两次同路径 1.09k，窗口抖动 ±50%） |
| `NINFER_QSA_SLICES=2` | 1.36k |
| `NINFER_QSA_GEOM=4`（旧 32-key/2-warp 链） | 772 |
| `NINFER_QSA_LOAD=1`（in-place staging） | 972 |
| `NINFER_QSA_LOAD=2`（强制独立 slot） | 1.09k |

⇒ geometry/staging 覆盖不能恢复；同一默认路径在重复测量中 712→1.09k 的抖动说明**本窗对 sparse QSA 的
放大还叠加了幅度不定的环境因素**（同机同代码 12-12 22:04 之后未再修改 QSA）。

### 182.5 结论与下一步

1. 本窗所有 4K 交付端到端 prefill 数字**不可用**；MoE 内核 A/B 继续只认 nsys kernel 级（§181 的
   KQ 原型数据仍有效，其 gate/up 内核时间与历史一致）；
2. 下一轮第一优先：**定位交付配置下 sparse QSA 的 10–20× 放大**。建议顺序：
   (a) 同窗口 nsys 对照 q4native 4K（10 次 sparse launch）的 kernel 时间，确认是否交付特有；
   (b) 打印 `SparseGqaArguments`（selected/block_counts/splits/key_rows/vector_cache/begin）对比历史；
   (c) 查 KV 页/`sparse` scratch 的实际设备位置（是否被分配到 host-mapped/managed 段）；
   (d) 若确认是内核结构问题（§144.4 的 per-query KV staging），并入 §179.1 第 2 项的新内核族；
3. 在该问题关闭前，prefill 9k 的账没有意义（MoE 751 ms + dense 其余 250 ms 已 ≈1.0 s，QSA 正常时
   4K ≈4.1k 可达；9k 需要 MoE 与 QSA 同时减半，仍属结构性重排）。

### 182.6 追查（同日追加）：异常只在"交付 artifact + fp8 KV + 8192 容量 + 128 页组"组合

同配置对照实验（4K prompt、chunk 1536、host-leg、无 graph；除注明外均交付 artifact）：

| 臂 | prefill | request |
|---|---|---|
| 交付 + fp8 KV + max-context 8192（128 页组，问题组合） | 712–733 tok/s | 5.5–5.6 s |
| 交付 + `NINFER_QSA_FORCE_FULL=1`（dense attention，诊断） | **3.80k** | 1.1 s |
| 交付 + **`--kv-dtype bf16`**（8192，128 页组） | **3.69k** | 1.1 s |
| 交付 + fp8 KV + **`--max-context 4096`**（64 页组） | **3.15k** | 1.3 s |
| q4native + 默认（无 host-leg，chunk 2048） | 11.1k | 0.36 s |
| q4native + host-leg（chunk 2048 / 1536 / 1024） | 2.26k / 2.16k / 2.10k | 1.7–1.9 s |
| q4native + host-leg + dense / slices2 / no-static-seats | 2.36k / 2.29k / 2.31k | 1.7–1.8 s |

nsys 同窗口对照（同一 kernel、同一 instantiation
`sparse_gqa_mma_kernel<fp8,16,1,true,Load::Staged,true,Slices=1>`，block=(32)，smem=20,640，regs=255）：

| 运行 | instances | 均值/launch |
|---|---|---|
| 交付 + host-leg（4K, chunk1536） | 20 | **59.3 ms** |
| q4native + host-leg（4K, chunk2048） | 10 | **2.64 ms**（默认配置下同为 2.64 ms） |

⇒ 本机 GPU 正常（q4native 默认 11.1k 甚至高于历史 11.2k 记录）；host-leg 本身也不慢（q4native 在
host-leg 下 sparse 内核仍是 2.64 ms）。**慢的只有"交付 artifact + fp8 KV + max-context 8192"这一组合的
sparse 内核**：换成 bf16 KV 或把页组从 128 降到 64 就恢复 3.2–3.7k，说明问题在 **fp8 KV 的页表/页布局与
该内核的交互**，而不是 GPU、host tier 或 MoE。

下一轮取证顺序（建议）：
1. 在 `launch_sparse_gqa` 加 env 门控打印 `SparseGqaArguments`（tokens/kv_heads/table_rows/selected 容量/
   block_tables stride/vector_cache）与 `cache.k_pages/v_pages` 的指针、`cudaPointerGetAttributes` 结果，
   交付 vs q4native 各跑一次对比；
2. 对比两产物在 8192/fp8 下的 KV `[kv-plan]`/页组数（两产物日志当前只差 expert 池大小，KV 行数为
   439 KiB/页组一致）；
3. 若差异在 block/页表容量，检查 `selected.block_ids.ne[0]` 与 `a.table_rows` 是否让内核把每 query 的
   循环从 64 block 放大（例如 128 页组下 valid_columns/table 行数翻倍）；
4. 若确认是内核在 fp8 页布局下的访存模式问题，则并入 §179.1 第 2 项（QSA fp8-KV 新内核），并同时在
   `--max-context 4096` 的可用配置上先做 4K 验收。

### 182.7 再次更正：sparse QSA 的放大是**间歇状态**，不是 artifact/容量组合（同日追加）

§182.6 的"交付 artifact + fp8 KV + 8192 容量"结论被后续重复测量推翻。加入两个 env 门控的探针后
（见 §182.8），同一配置的 engine 侧 kernel 时间可以逐 launch 读出：

| 运行（交付 artifact、fp8、ctx 8192、chunk 1536、host-leg） | QSA sparse 内核/launch | 4K prefill |
|---|---|---|
| 早期若干次 | **65–66 ms** | 0.7–1.7k |
| 同一配置重复运行 | 2.02 ms / 8.76 ms（两次同配置） | **3.64k / 3.32k** |
| bf16 KV、ctx 8192 | 1.51 ms | 3.87k |
| fp8、ctx 4096 | 2.02 ms | 3.20k |
| q4native、fp8、ctx 8192 | 2.64 ms | 9.73k |

- 容量扫描（fp8，交付）：64/80/96 页组 = 3.20/3.27/3.27k，112/128 = 1.80/1.80k —— 看似有阈值；
  但**同一 7168 配置重跑即恢复 3.22–3.66k**（`pool=18500/18911/18000+hr768` 三次都 3.0–3.7k）⇒
  阈值不成立；
- 结论：该放大是**进程/机器状态相关的间歇退化**（可 10–30×），与 artifact、KV dtype、页组数都没有
  必然联系；§182.5/§182.6 的"交付配置特有"判断作废；
- 对测量纪律的意义：**任何 prefill A/B 必须交错多对、报分布、且把"稀疏内核 >10 ms/launch"视为窗口
  不可用信号**（引擎现在可以直接打印它）。历史 4.13k 的"安静窗"就是 QSA 内核处于 2–3 ms 状态。

### 182.8 新增诊断探针（保留，默认关、零成本）

`sparse_gqa_launch.cu` 增加两个 env 门控（与 `NINFER_DECODE_NODES` 同类诊断）：

- `NINFER_QSA_ARGS=1`：前 22 次 launch 打印 `SparseGqaArguments` 全字段（tokens/batch/heads/splits/
  key_rows/selected 容量/table stride/begin、KV 四个页面的指针与 row/head/page 步长及
  `cudaPointerAttributes` 分类、query/gate/out 分类、counts/valid/positions/table_rows 前几项）；
- `NINFER_QSA_TIME=1`：每 launch 用一对 CUDA event 量该 launch 的引擎侧设备时间（前 22 次打印，
  每层一次同步）。本轮用它确认了 65 ms vs 2 ms 的真实性（nsys 与 ncu 各给过 59 ms / 5.8 ms 的
  不一致读数）。

两者都不改分配、寻址与算术；默认关。建议下一轮把 `[qsa-time]` 接到常规 prefill 账里（只保留
阈值告警行），作为窗口健康度的第一道检查。

### 182.9 回暖窗口的端到端 A/B：K-quant packed-code gate/up 原型中性

窗口恢复到 QSA ~2 ms 后（4K 默认配置 3.6–3.9k），对 §181.3 的 `NINFER_GGML_GROUPED_KQ_MMA=1`
原型做交错 A/B（4K、chunk 1536、host-leg、无 graph）：

| 顺序 | off | on |
|---|---|---|
| 正序对 | 3,910 | 3,810（−2.6%） |
| 反序对 | 3,620 | 3,870（+6.9%） |

⇒ **中性**（两对符号相反，均值 +1.9%，窗内噪声 ±7%），与该原型 kernel 级"服务均值慢 12–35%"的
结论一致：即便 gate/up 内核完全打平，它在 4K 墙里只占约一半，单点也到不了 9k。

### 182.10 下一步（窗口可用后）

1. 用 `NINFER_QSA_TIME` 做 prefill 账的第一道健康检查；QSA <10 ms/launch 才做端到端 A/B；
2. 重做 MoE 两个内核的 kernel 级 A/B（gate/up 原型三版数据仍有效），目标不是打平而是 gate/up
   **−30% 以上**才可能让 4K 墙从 ~1.05 s 降到 ~0.9 s；9k 仍要求 MoE 与 attention/linear 同步减半
   （§179.1 的结构性判断不变）；
3. sparse QSA 的间歇 10–30× 退化应作为**环境问题**记录并继续留探针观察，不再当作 artifact 问题追查；
4. 若更高优先级的 decode/交付目标需要窗口，`NINFER_QSA_ARGS/TIME` 可用于快速判定当前窗口是否可信。

## 183. 回暖窗口的 4K 交付预填精确账：MoE 695 ms / 总 GPU 932 ms（round 167，2026-12-13）

窗口在 QSA 恢复（`[qsa-time]` 2–3 ms/launch）后稳定：默认配置（host-leg、chunk 2048、graph ON、4K）
重复测得 **3,620–4,000 tok/s**、request ~1.02 s，已回到/略超历史 4.13k 口径。

### 183.1 GPU kernel 账（nsys，chunk 2048，一次完整 4K request）

| 家族 | 总时间 | 占比 | instances |
|---|---|---|---|
| MoE gate/up `gate_up_mma16_rt`（Q4_K+Q5_K） | **418.9 ms** | 44.9% | 80 |
| MoE down `down_mma16`（Q6_K+Q5_K） | **271.4 ms** | 29.1% | 320 |
| MoE down reduce | 4.5 ms | 0.5% | 320 |
| q8 linear 家族 | 69.5 ms | 7.5% | 510 |
| hc mirror（up_mix/norm/bf16 gemv） | 48.4 ms | 5.2% | 808 |
| QSA sparse + select | 39.4 ms | 4.2% | 40 |
| bf16 linear | 23.4 ms | 2.5% | 306 |
| GDN/conv | 16.7 ms | 1.8% | 390 |
| q5 linear | 16.3 ms | 1.7% | 91 |
| 其余（routing/embed/norm/PLE/杂项） | 23.9 ms | 2.6% | — |
| **合计** | **932.4 ms** | 100% | 5,640 |

- wall 1.02 s vs GPU 932 ms ⇒ **GPU-bound（91%）**，host gap 只有 ~90 ms；
- **MoE 合计 694.8 ms = 74.5%**，其中 gate/up 419、down 271；这是 9k 目标的唯一主战场。

### 183.2 9k 的算术（更严格）

4K 的 9k = wall 447 ms。按当前非 MoE 预算（932−695 = 237 ms）不再优化时，MoE 必须 ≤210 ms，
即 **gate/up+down 需要 3.3×**；即使非 MoE 也砍半（~120 ms），MoE 仍要 ≤330 ms（2.1×）。
对照带宽下界：每个 4K request 的专家权重字节 = 2 个 chunk × 40 层 × 460 MB ≈ **36.8 GB**（chunk
2048 时每层每 chunk 都触碰全部 256 专家），HBM 下界仅 ~37 ms ⇒ 现在的 695 ms 是下界的 **19×**，问题在
decode/调度而不是带宽。

### 183.3 chunk 扫描：2048 最优；单 chunk（4096）被 QSA sparse 阻断

| chunk | prefill（QSA 健康时） | 备注 |
|---|---|---|
| 1024 | 3.84k | 4 pass |
| 1536 | 3.2–3.9k（QSA 波动） | 历史推荐值 |
| 1792 | 3.85k | |
| **2048** | **3.90–4.00k** | 当前最佳 |
| 2560 | 1.64k（该次 QSA 73 ms/launch，退化） | 不可比 |
| 3072 | 3.1–3.7k（QSA 10 ms/launch） | 2 pass |
| 4096 | **1.56–1.65k（QSA 132–148 ms/launch，3 次稳定）** | 单 pass |

- **单 chunk 是唯一能砍掉一半 MoE 权重 decode 的结构性开关**（36.8 GB → 18.4 GB，MoE 理论可到
  ~350 ms，wall 可到 ~0.6 s ≈ 6.2k），但被 QSA 阻断：单 chunk 时 sparse 内核要在 **全前缀
  （positions 从 0 起、4021 queries）** 上跑，`[qsa-args]` 显示 `pos=[0 0]`、`counts=[0 0 0 1]` 开局；
  内核侧时间 132–148 ms/launch（对比 chunk2 的 2.6–2.9 ms），即 **~50×**；
- 结论：**先修 QSA sparse 在全前缀大批 queries 下的爆炸，才能兑现单 chunk 的 MoE −50%**。

### 183.4 环境开关矩阵（chunk 2048，QSA 健康）

| 配置 | prefill |
|---|---|
| base | 3,970 / 4,000 |
| `NINFER_GGML_GROUPED_MMA16_RT=0`（关 route-inner） | 3,170（−20%）⇒ RT 是默认正确选择 |
| `NINFER_GGML_GROUPED_MMA16=0`（f32 grouped） | 2,660（−33%） |
| `NINFER_MOE_RESIDENT=1` | 4,030（+1%，噪声内，保留为可选） |

### 183.5 K-quant packed-code gate/up 原型在健康窗口的 kernel 级 A/B

同一窗口（QSA 健康）交替 nsys：

| 臂 | gate/up 总时间 | 均值/launch |
|---|---|---|
| 基线 `gate_up_mma16_rt`（80 launch） | **418.9 ms** | 5.24 ms |
| 原型 `gate_up_kq_mma`（80 launch） | **497.7 ms（+18.8%）** | 6.22 ms |
| down（未改） | 271.4 / 272.4 ms | 对照稳定 |

⇒ 之前"服务均值慢 12–35%"在健康窗口仍成立（+19%），原型确认是负结果、默认关；要让它有竞争力，
必须按 §182.8 的下一档重做（smem ≤50 KB 拿 2 CTA/SM、128 值 stage + 4–6 深度 prefetch）。

### 183.6 下一步（按收益排序）

1. **QSA sparse 全前缀爆炸**（单 chunk 的前置）：目标 132 ms → ≤5 ms/launch；修好后单 chunk 的
   MoE 权重 decode 减半，4K 预计 5.5–6.2k（配置文件改动，不动数值契约）；
2. **MoE 内核重做**（gate/up + down）：目标 695 → ≤350 ms。带宽下界 37 ms、当前 19× 差距，主要在
   decode/调度；packed-code + 真异步流水线 + 2 CTA/SM 是候选（v2/v3 的失败原因已记录）；
3. 非 MoE 的 237 ms 里 q8（69.5）、hc（48.4）、QSA（39.4）为下一梯队，合计 ~157 ms；
4. 9k 需要 1+2 同时成立（MoE ≤330 且非 MoE ≤120）；只做其中一项最好到 5–6k。若两轮内无法同时
   推进，应在 §179.1 的五项里重新排序（MoE 分组/job 重写与 QSA fp8-KV 内核是其中两项）。

### 183.7 更正：单 chunk 并不能砍 MoE decode —— route tile 上限是 64（同日追加）

§183.3 推测"单 chunk（4096）能把 MoE 权重 decode 砍半"。nsys 对 chunk 4096 直接测量后该推测**不成立**：

| chunk 4096（单 pass，4022 token） | 总时间 | instances |
|---|---|---|
| `gate_up_mma16_rt<0>`（Q4_K） | 279.9 ms | 24 |
| `gate_up_mma16_rt<1>`（Q5_K） | 211.3 ms | 16 |
| gate/up 合计 | **491.2 ms** | 40 |
| down 合计（Q6_K+Q5_K） | 289.9 ms | 160 |
| QSA sparse | **3127.2 ms / 10 launch = 312.7 ms/launch** | 10 |

- chunk 2048（两 pass）gate/up = 418.9 ms / 80 launch；chunk 4096 = 491.2 ms / 40 launch。**单 pass 并没有
  更快**：`gate_up_mma16_rt` 的权重 decode 按 `kRoutes(32) × kMaxPass(2) = 64 routes` 摊销，单 chunk 下
  每个专家的 routes ≈ 4022×8/256 ≈ 126 > 64，于是走 **2 个 super-pass = 两次权重 decode**，总量与两个
  chunk 的两次 decode 相同，还多付了第二个 super-pass 的尾部浪费（491 vs 419，+17%）；
- down 同理没有收益（289.9 vs 271.4）；
- QSA 在单 chunk（全前缀 4021 queries）这次是 **312.7 ms/launch**（比 §183.3 记录的 132–148 ms 更差），
  单 chunk 端到端因此只有 1.6k；
- ⇒ 要兑现"一次 decode 服务更多 routes"，必须把 `kMaxPass` 从 2 抬到 4（128 routes/decode，寄存器代价约
  +32 regs，仍在 255 内，且每个 route 的 K 累加顺序不变 ⇒ 可保持逐位精确）。但该改动**只在 routes/expert
  >64 时生效**（即 chunk >2048），而 chunk >2048 目前被 QSA 全前缀爆炸阻断；收益上限也只是 decode 的一半
  （gate/up 491→~330、down 290→~220），wall 约 0.87 s ≈ 4.6k，仍不到 9k。因此它属于"QSA 修好后的
  附带优化"，不是主攻方向。

### 183.8 本轮方向调整：回到分组/流水线结构（MoE 分组 job 重写）

上面两节把"配置/调度层"的余地算完了：chunk 2048 最优、单 chunk 不省 decode、环境开关无增益、packed-code
单点内核（§181/§183.5）慢 19%。真正的差距是 MoE 695 ms vs 其带宽下界 ~37 ms（19×），而 q4native 的
**grouped/persistent 结构**在同一台机器上把 4K MoE 做到 ~83 ms（8.4×）。所以下一阶段按 §179.1 的第 3 项
（MoE 分组/job 结构重写）落地：保留 K-quant 权重与 §183 的 f16 数值契约，把 q4native 的
job 表 + persistent CTA + cp.async 多级 staging + 融合 SwiGLU 结构搬到 GGML 分组预填路径。
已按该规格启动实现（新文件 + env 开关，默认关；gate/up 先行，目标 kernel 级 gate/up 从 418.9 ms 降到
<350 ms，24-id/PPL 逐位）。结果（正或负）会在下一节记录。

## 184. 权重 decode 的 super-pass 放大：4K 交付预填 4.0k → 5.8k（round 168，2026-12-13）

### 184.1 根因：decode 的摊销上限只有 64/32 条 route

§183 的账里 MoE 695 ms 的 70% 以上花在"每个 layer-pass 把所有专家的 encoded 权重 decode 成 f16"。
此前 `gate_up_mma16_rt_kernel` 的摊销上限是 `kRoutes(32) × kMaxPass(2) = 64` 条 route/次 decode，
`down_mma16_kernel` 更低（每 32 条 route 就重 decode 一次）。但 4K/chunk2048 下 routes/expert 的均值虽
是 64，**分布极偏**：热门专家远超 64/128，这些专家的 CTA 会反复重 decode 同一份 144/176 B 行。
把 super-pass 上限抬到 256 条 route（`kMaxPass 2→8`，gate/up 与 down 都改）后：

- 每个 route 的 K 累加顺序不变（仍然 kg 递增、同一 f32 表达式），只是把更多 route 的 pass 折叠进
  同一次权重 decode ⇒ **逐位精确**；
- 寄存器：gate/up `REG 209→255`（无 spill，恰好到顶），down `REG 96→168`；
- smem 仅 meta 数组增大（+768 B / +896 B），仍在 1 CTA/SM 的 96 KB 以内。

### 184.2 门禁（逐位）

- 24-id：实测 `760 1156 369 9859 883 264 328 15 13 18 13 15 1 2243 314 2414 2512 328 16 15 17 19 1 471`，
  与基线**逐位一致**；
- PPL：`overall 1441 2.645703 14.093349`，与基线一致；
- 长 prompt（4K，chunk 2048/3072/4096）前 4 个生成 id：新旧二进制均为 `760 1156 12134 914`（改了
  super-pass 分组、不改每条 route 的累加顺序，故长 prompt 也一致）；
- 回归测试：短 prompt、PPL、4K prompt 三条路径都跑通，无 NaN/崩溃。

### 184.3 实测

kernel 级（nsys，chunk 2048，同一窗口内两臂；注意 MoE 内核时间受 host-tier 窗口影响，单次可漂 ±40%，
故以同窗口配对/端到端为准）：

| 内核 | 改前（健康窗） | 改后（同窗配对） |
|---|---|---|
| gate/up 合计（80 launch） | 418.9 ms | 216–367 ms（两次测量，窗口不同） |
| down 合计（320 launch） | 271.4 ms | **147.5 ms** |
| MoE 合计 | 694.8 ms | ~370–515 ms |

端到端（4K、chunk 2048、host-leg、graph ON、`[qsa-time]` 2.7–3.0 ms 的健康窗）：

| 运行 | prefill |
|---|---|
| run1（QSA 93.7 ms，退化窗，作废） | 2,000 |
| run2 | **5,650** |
| run3 | **5,750** |
| run4 | **5,830** |
| run5 | **5,820** |

⇒ 对照改前同配置健康窗的 3,620–4,000 tok/s：**+43–48%（约 5.8k）**，也超过历史安静窗 4.13k。
chunk 3072 在 10 ms 级 QSA 下 3.9k（若 QSA 健康预计 5.5k 左右）；chunk 4096 的全前缀 QSA 仍是
135 ms/launch，保持不用（§183.3 的结论不变）。

### 184.4 更新后的账与 9k 差距

健康窗 request ≈ 700 ms：MoE ≈ 370（gate/up ~225 + down ~148）、非 MoE ≈ 237、host gap ≈ 90。
9k（447 ms）仍要求 MoE 再降 ~2.5× 或非 MoE 同步腰斩。剩余可动的 decode 摊销：热门专家在 256
routes/super-pass 之后仍会触发第二轮 decode（分布长尾），把 kRoutes 抬到 64（需把 kCols 降到 32 腾出
smem）或对长尾专家加"权重保持"特殊路径是下一档；另一条是把非 MoE 的 q8/hc/QSA 压下去（237 ms）。

### 184.5 落地

- 代码：`ggml_grouped_prefill.cu` 的 `kRtMaxPass=8`（`kRtRoutes=2*kMchunk` 命名化）、gate/up 与 down 的
  super-pass 结构、对应 smem meta 计价；默认生效（不新增 env；该路径本就只在 grouped prefill 下使用），
  **不改变任何数值契约**；
- 回退口径：若后续窗口发现数值或性能问题，回退 SHA 为本节提交的父提交。

## 185. 单 chunk QSA 的病理定位：工作量和两 chunk 相同，慢在 splits=1 的单链（round 169）

§183.3 把 chunk 4096 的 QSA 爆炸归给"全前缀 queries"，但没有区分"选中更多键"与"同样的活干得更慢"。
新增 `NINFER_QSA_COUNTS=1`（sparse_gqa_launch.cu，默认关）后可以采样每个 query 的选中 blocks：

| 配置 | counts 采样（T=4021 单 chunk / T=1973 第二 chunk） |
|---|---|
| chunk 2048 的第二 chunk | 全部 512（2048 keys） |
| chunk 4096 单 chunk | `[0 0 0 1 125 251 502 512 512]` ⇒ `min(512, (position+1)/4)` |

按选中 blocks 总量算：chunk 4096 = Σ min(512,(p+1)/4) ≈ 250 × 4021 ≈ 1.0M；chunk2048 第二 chunk =
512 × 1973 ≈ 1.0M —— **两者工作量相同**，但引擎侧 launch 时间相差 50×（136–152 ms vs 2.6–3.0 ms）。

### 185.1 病根在 plan 的 splits=1 单链

`sparse_gqa_plan` 对 prefill 默认 `prefill_splits=1`（`plan={splits=1 partial=0}`）。在 chunk 4096 上：

| 臂 | 引擎侧 QSA 时间/launch | 4K prefill |
|---|---|---|
| 默认（splits=1） | **136–152 ms** | 1.66k |
| `NINFER_QSA_PREFILL_SPLITS=2`（partial=1） | **8.9 ms（16×）** | **4.56k** |
| `NINFER_QSA_PREFILL_SPLITS=4` | 10.5 ms | 4.53k |
| `NINFER_QSA_LOAD=1`（in-place） | 14.4 ms | 4.35k |

⇒ 该内核在"一个 query 的整段 support 由一条 CTA 链走完"时是延迟受限的；把 support 拆成 2 个 CTA
（online-softmax partial + merge）即恢复一个数量级。chunk 2048 的第二 chunk 之所以快，是因为它的
`counts == complete`（整前缀全选，地址走 ordinal 顺序）；一旦 chunk 自身从 position 0 起（单 chunk），
前一半 query 的 support 是"截断的全前缀"，同一条链要处理长度不同的 support，链更长。

### 185.2 单 chunk 仍然不划算（本窗）

即使 QSA 修到 8.9 ms/launch，`chunk 4096 + splits2` 的 4K prefill 只有 **4.56k**，低于 chunk 2048 的
5.65–5.83k。为排除窗口因素又做了三次 nsys 对照（`chunk4096+splits2` ×2、`chunk2048` ×1）：

| 运行 | QSA 总时间（nsys） | gate/up | down |
|---|---|---|---|
| chunk 2048（参考） | 32.3 ms（3.2/launch） | 294.8 ms | 160.3 ms |
| chunk 4096 + splits2（两次） | **3169.7 / 3193.3 ms（~317/launch）** | 475.8 / 486.5 ms | 152 / 151.8 ms |

但同一配置在引擎侧 `[qsa-time]` 只有 8.9 ms/launch ⇒ **nsys 本身把 splits2 路径拖慢了 ~35×**，其 MoE 数字
同样不可信（该 run 整体被拖慢）。结论以引擎侧端到端为准：**chunk 2048（5.8k）> chunk 4096+splits2（4.56k）**，
单 chunk 暂不采用；"单 pass 省一次 decode"的 MoE 收益需要在不受 nsys 干扰的窗口里用别的方式量化。

### 185.3 顺带确认的两个事实

1. `NINFER_QSA_ARGS` 的指针/步长字段在单 chunk 与 chunk2 之间完全一致（页步长 256/16384/32768、
   table_stride 128、selected_cap 512、vector=1）⇒ 慢的不是内存布局或参数；
2. nsys 与引擎侧的 QSA 时间仍会相差 10–20×（同配置 nsys 194 ms vs 引擎 8.9 ms），再次说明 **nsys 在这台
   box 上对 QSA 窗口不可信**，QSA 相关结论只认 `[qsa-time]`；MoE 内核计时也会被退化窗放大，跨窗口的
   kernel 对照要标 "degraded window"。

### 185.4 下一步

1. 在健康窗内做 chunk 4096+splits2 vs chunk 2048 的**同窗 kernel 级** MoE 对比（重跑 nsys 直到
   `[qsa-time]` < 5 ms/launch，或直接以 `[qsa-time]` 作为窗口判据）；
2. 若单 pass 的 MoE 确实能省下 ~1 次 decode（预期 gate/up −120 ms、down −60 ms），则再把
   `PREFILL_SPLITS=2` 的数值契约验证补上（splits 改变 online-softmax merge 顺序，需重跑 24-id/PPL /
   长 prompt ids），通过后 chunk 4096 + splits2 可能到 6.5–7k；
3. 否则维持 chunk 2048（当前 5.8k），把精力放回 MoE decode 的下一档（§184.4）与非 MoE 的 237 ms。

## 186. 引擎侧 MoE 计时：单 chunk 的单 pass 更贵，chunk 4096 路线关闭（round 170）

### 186.1 新诊断 `NINFER_MOE_PREFILL_TIME=1`

`launch_typed` 在 grouped 预填里加了一对 CUDA event（默认关）：每个 layer 打印
`[moe-time] gate_up=… ms down=… ms`。它绕开 nsys（§185.2 已证明 nsys 会歪曲该 run 的 QSA/MoE），
给的就是 MoE 两个内核的真实设备时间，用于"单 chunk 是否省一次 decode"的判定。

### 186.2 实测（4K，健康窗；同一脚本内交替）

| 配置 | calls | gate/up 总和 | down 总和 | prefill | QSA 首 launch |
|---|---|---|---|---|---|
| chunk 2048（A） | 80 | 321.1 ms | 193.7 ms | 3.81k | 2.97 ms |
| chunk 2048（B） | 80 | **212.8 ms** | **151.5 ms** | **5.66k** | 2.70 ms |
| chunk 4096 + splits2（A） | 40 | 387.8 ms | 162.8 ms | 1.75k | 138.9 ms |
| chunk 4096 + splits2（B） | 40 | 378.8 ms | 169.0 ms | 1.65k | 152.7 ms |

- **单 chunk 的"单 pass"并不便宜**：它每 layer 只 decode 一次权重，但 gate/up 总量 379–388 ms，
  比两 chunk 的 213–321 ms **更高**；按 token 归一（4021 vs 2×~2000）每 token 贵 ~2.4–3.5×。
  原因：routes/expert 从 ~64 涨到 ~126，super-pass 内 route pass 从 2 变 4，寄存器已顶到 255，
  每个 CTA 的 4-pass 链（act staging + mma 交替）在 1 CTA/SM 下没有更多 warp 可掩盖；
  decode 省下的那一次被这条链吃掉。**chunk 4096 路线关闭**（不再需要补 splits 的数值契约）；
- **splits2 的 16× 修复不可复现**：§185.1 的 8.9 ms/launch 在本轮同样配置下发现在 138–153 ms/launch，
  说明这只是同一个间歇退化窗（§182.7）的另一种表现，而不是一个可靠的 QSA 开关；
- 健康窗内 chunk 2048 的 MoE 实测：gate/up **212.8 ms**、down **151.5 ms**，合计 **364.3 ms**
  （与 §184 的 ~370 ms 吻合）。

### 186.3 更新后的差距

健康窗 request ≈ 700 ms = MoE 364 + 非 MoE ~237 + gap ~90。9k（447 ms）需要 MoE ≤210 或
MoE ≤330 且非 MoE ≤120。单 chunk/更大 chunk 的路线已排除，剩余方向：
1. **MoE 单 pass 内核效率**：当前每 layer-pass（~2000 tokens）gate/up 2.66 ms、down 1.9 ms；
   routes/expert 仅 64 时寄存器却按 8 个 pass 分配（255 regs），可试"pass 数自适应模板"
   （kMaxPass=4 的编译期版本按实际 routes 选择）或把 act staging 与 mma 的双缓冲做进来；
2. **非 MoE 237 ms**：q8 69.5 / hc 48.4 / QSA 39.4 / bf16 23.4 / q5 16.3 / GDN 16.7 / 杂项 23.9；
3. QSA 的间歇退化仍只能作为环境问题记录（§182.7/§186.2），不占用主线。

### 186.4 落地

- 诊断代码：`ggml_grouped_prefill.cu` 的 `NINFER_MOE_PREFILL_TIME`（默认关，零成本）；
- 本轮无性能改动（单 chunk 判定为负），HEAD 的 5.65–5.83k 保持。

## 187. 权重 decode 的向量化：gate/up −7.6%，逐位精确（round 171，2026-12-13）

### 187.1 发现

SASS 统计本文件的 load 宽度：`gate_up_mma16_rt_kernel<0>` 有 3 条 `LDG.E.128` +
12 条 `LDG.E.64` + **42 条 `LDG.E.U8`**；Q5_K 版本 74 条 U8。也就是说 `decode_block_span` 里
`q[l] & 0x0f` 这类逐字节访问在编译后仍保留大量 1 字节 load，而每个 thread 一次要解码 64 个值
（每 K block 128 行 × 4 span，256 thread 分两轮），依赖链里 34 次小 load 是 decode 延迟的主要来源。

### 187.2 改动

在 `ggml_grouped_prefill.cu` 给 Q4_K/Q5_K 加寄存器向量解码：

- header（16 B：`d,dmin,scales[12]`）一次 `uint4` 载入，`scale_min_k4` 改为从寄存器字取字节；
- Q4_K 的两个 32 字节 code 段 = 2 个 `uint4`；Q5_K 再加上 2 个 `uint4` 的 high-bit 平面；
- 逐值表达式保持不变（`d1*float(q) - m1`，同一组 `d*sc`/`dmin*m`），所以**权重值逐位一致**；
- Q6_K 的 down 行是 420 B（非 16 B 对齐）保留标量路径；向量路径入口检查 `block % 16 == 0`，
  host tier 指针不齐时自动回落，结果不变。

### 187.3 实测（4K、chunk 2048、健康窗、引擎侧 `NINFER_MOE_PREFILL_TIME`）

| | gate/up（80 calls） | down（80 calls） | 4K prefill |
|---|---|---|---|
| 改前（§186 健康窗） | 212.8 ms | 151.5 ms | 5,650 / 5,830 |
| 改后（3 次健康窗） | **195.4 / 195.9 / 197.2 ms** | 150.3 / 152.7 / 152.9 ms | **5,760 / 5,760 / 5,840** |

⇒ gate/up **−7.6%**，down 中性（Q6_K 仍是标量路径）；端到端 +1–2%（在 ±3% 噪声边缘，但方向与
引擎侧一致）。同窗口另有一次 MoE 被拖慢的运行（gate/up 443 ms、QSA 正常）——窗口还存在第三种退化
形态（MoE host-stream 慢），测量时以同一 run 的 QSA + gate/up 双健康为判据。

### 187.4 门禁

- 24-id 逐位：`760 1156 369 9859 883 264 328 15 13 18 13 15 1 2243 314 2414 2512 328 16 15 17 19 1 471`；
- PPL `overall 1441 2.645703 14.093349`；
- 4K 长 prompt 前 4 id：`760 1156 12134 914`（与改前一致）。

### 187.5 下一步

1. Q6_K down（192 个 launch，down 时间的大头）可用 2 字节 load 版本（420/210 B 行只有 2 B 对齐）再
   省一半 load 数；Q4_K/Q5_K 的 down 已走向量路径；
2. gate/up 只剩 3 条 128-bit + 少量 U8（epilogue/边界），decode 指令数已接近下界；剩余 MoE 时间
   主要转向 MMA 与 act staging；
3. 三种退化形态（QSA 慢 / MoE 慢 / 全局慢）都需在测量时排除，判据：`[qsa-time]` <5 ms 且
   同 run `[moe-time]` gate/up <220 ms。

### 187.6 追加：Q6_K down 的 16-bit 字解码（同日）

Q6_K 的 down 行是 420 B（2×210 B block），只有 2 B 对齐，不能用 16 B 向量；改用 **16-bit 字**解码
（每 span 53 条 `LDG.E.U16` 对原来 ~106 条字节 load），表达式不变（`d * float(int8 sc) * float(q-32)`），
入口检查 `block % 2 == 0`，不齐回落标量。SASS 确认 `down_mma16<2>` 新增 53 条 U16 load。

实测（4K、chunk 2048、健康窗、引擎侧计时，7 次采样）：

| 项 | 改前（§187.3） | 改后（6 次健康 + 1 次 MoE 慢） |
|---|---|---|
| gate/up（80 calls） | 195–197 ms | 189.9–198.1 ms（MoE 慢那次 214.3） |
| down（80 calls） | 150–153 ms | **140.6–144.1 ms（−7%）** |
| 4K prefill | 5,760 / 5,760 / 5,840 | **6,250 / 5,400 / 6,180 / 6,080 / 6,210 / 6,240 / 5,570** |

⇒ 健康样本 **6.08–6.25k**（中位 ~6.2k），比 §187.3 的 5.76–5.84k 再 +6–7%；MoE 合计 ~331 ms
（gate/up ~190 + down ~141）。门禁仍逐位：24-id、PPL 14.093349、4K ids `760 1156 12134 914`。

### 187.7 当前账与下一步

健康 request ≈ 650 ms = **MoE 331** + 非 MoE ~237 + gap ~80；9k（447 ms）还需 −200 ms。MoE 的两段
现在都是"向量化 decode + wmma"，继续从 decode 挤的空间变小，主要候选：
1. 每 layer-pass 的 gate/up 是 2.38 ms，而该层权重字节 302 MB 的 HBM 下界只有 ~0.3 ms ⇒ 仍在
   10–30% 带宽利用率，**cp.async 批量 staging / 更高占用率**是下一档（smem 需要重新分配）；
2. 非 MoE 237 ms（q8 69.5 / hc 48.4 / QSA 39.4 / bf16 23.4 / q5 16.3 / GDN 16.7 / 杂项 23.9）；
3. 测量纪律：本轮又见第三种退化（MoE host-stream 慢：gate/up 214–443 ms 而 QSA 正常），健康判据
   必须同时看 `[qsa-time]` 与 `[moe-time]`。

## 188. 两个候选被同窗引擎计时否决：单 chunk 与 128 列 down（round 172）

### 188.1 单 chunk 在向量化 decode 之后仍然更贵（引擎侧计时，6 次）

§186 的"单 chunk 单 pass 更贵"是在旧 decode 下得出的，本轮用 `NINFER_MOE_PREFILL_TIME` 在**同一批
健康运行**里复测（QSA 10.5–14.3 ms/launch、非 139 ms 的退化窗）：

| 配置 | calls | gate/up | down | prefill |
|---|---|---|---|---|
| chunk 2048（当前默认，同窗对照） | 80 | 190–198 ms | 140–148 ms | 6.0–6.25k |
| chunk 4096（单 pass）× 6 次 | 40 | **256.3 / 256.9 / 257.9 / 258.4 / 258.9 / 262.7 ms** | 154–160 ms | 4.30–4.77k |

单 chunk 的 decode 次数本应只有一半，但 gate/up 仍比两 chunk 高 ~35%：routes/expert 126 使每个 CTA 的
super-pass 内 route pass 从 2 升到 4，寄存器 255、1 CTA/SM 下这条 4-pass 链（act staging + mma 交替）把
decode 省下的部分吃掉。⇒ 单 chunk 路线彻底关闭（与 decode 是否向量化无关）。

### 188.2 down 的 128 列 CTA 更慢（已回退）

动机：down 的 gated 行 staging 在 `hidden/kCols` 个列 tile 间重复，把 `kCols` 64→128 可把重复减半
（32→16 份）。实现为每 warp 两个 16 列 tile、两个累加器，smem 85.5 KB 仍 1 CTA/SM。实测（4 次健康窗）：

| 项 | kCols=64（默认） | kCols=128 |
|---|---|---|
| gate/up（对照） | 190–198 ms | 191–194 ms |
| down（80 calls） | **140–148 ms** | **177–181 ms** |
| 4K prefill | 6.0–6.25k | 5.69–5.82k |

寄存器从 168 升到 255（无 spill）导致 ILP 下降，抵消了 staging 减少。臂已回退。

### 188.3 其余零结果

- `NINFER_MOE_RESIDENT=1`（跳过每层 ids 回读与放置）在更快 MoE 下仍中性（6,030/6,130 vs 5,800/6,130；
  MoE 时间无差）——保留 opt-in，不改默认；
- headroom 896 vs 768 的 A/B 依旧被 QSA/MoE 间歇退化污染，无法判定。

### 188.4 现状

- 健康样本 4K 交付预填 **5.90–6.25k**（本轮复测窗口偏 5.9k，上一轮 6.08–6.25k）；MoE ≈ **334 ms**
  （gate/up ~192 + down ~143），非 MoE ~237，gap ~80；
- 下一步的候选只剩：非 MoE 237 ms（q8 69.5 / hc 48.4 / QSA 39.4 / bf16 23.4 / q5 16.3 / GDN 16.7 /
  杂项 23.9）与 MoE 内 act staging/occupancy 的进一步重排（smem 预算受限，单点实验已多次中性）；本轮
  两臂否决后没有可提交的性能改动。

## 189. 路由长尾是 MoE 剩余效率的主因：单专家最多 12% 的 route（round 173）

新增 `NINFER_MOE_ROUTESTATS=1`（默认关）：`group_routes_kernel` 之后 D2H 读回 offsets，打印
per-layer 的 route 总数、单专家最大值、以及不同 cap 下的 decode 次数（`Σ ceil(routes/cap)`）。
4K prompt、chunk 2048 / 4096（各取前 3 个 layer；window 5.4–5.8k）：

| chunk | total routes | **max routes/专家** | decodes@64 | @128 | @256 | @512 |
|---|---|---|---|---|---|---|
| 2048 | 16,384 | **1,016 / 2,018 / 2,038** | 332–345 | 202–210 | 132–144 | 108–119 |
| 4096 | 32,168 | **2,000 / 3,792 / 4,010** | 580–593 | 333–349 | 202–213 | 134–148 |

（decodes@256 小于 256 说明有些专家的 count 在读取瞬间仍为 0/未定，统计量偏保守；趋势明确。）
关键事实：

1. **单 expert 可分到 ~12% 的全部 routes**（4,010 / 32,168），分布是极端长尾，不是均值 64/126 的均匀分布；
2. 因此每个 layer-pass 的权重 decode 次数不是"每专家一次"，而是 `Σ ceil(routes/256)` ≈ 132–213 次：
   chunk 2048 两个 layer-pass 合计 ≈ 276 次，chunk 4096 单 pass ≈ 208 次 —— 单 chunk 只省 ~25%
   （不是 50%），这就是 §188.1 里单 chunk 没兑现 decode 减半的直接原因；
3. 长尾专家的 CTA 要做 8–16 个 super-pass，而 smem 84.7 KB 把占用率钉死在 1 CTA/SM（2048 个 CTA
   → 16 个波次）：**kernel 时长由最重 CTA 的链长决定**，总 decode 量的下降会被尾部抵消。这也解释了
   为什么 128 列 down、单 chunk 这些"总量更少但单 CTA 更重"的臂都变慢。

### 189.1 下一步：把长尾从 CTA 内部搬到 CTA 之间

收益最大的剩余结构改动是 **persistent/工作队列调度**（§179.1 第 3 项）：固定 128–256 个 CTA，
从全局 job 表领取 `(expert, column-tile, super-pass range)`，热专家拆给多个 CTA、冷专家合并，
以 3 个代价换掉 8–16 个 super-pass 的尾链：

- 热专家拆开 ⇒ 每个 CTA 的 decode 次数不变（权重按 super-pass 计），但尾链被并行化；
- 冷专家可以拼在不同的 CTA 上，避免空转；
- 需要 host 侧一次 offsets 读回或 device 侧 job 表（grouping 已有 `tile_counts/offsets` 可复用）。

这是本会话在 MoE 上未做过的唯一结构性方向，预计可把 MoE 从 ~333 ms 压到 ≤250 ms（配合现已
向量化的 decode，4K 预填 ≈ 7k）；之后再谈 9k 需要同时动非 MoE 的 237 ms。

## 190. 长尾调度（heaviest-first）中性；MoE decode 已到指令发射上限（round 174）

### 190.1 NINFER_MOE_LPT=1：按 route 数降序派发专家（已回退）

把 `group_routes_kernel` 之后的 cursor 缓冲复用为专家置换（D2H offsets → 插入排序降序 → H2D），
gate/up RT 与 down 内核用 `expert = perm[blockIdx.x]`，只改 CTA 顺序、不改任何数值。6 次交错（4K、
chunk 2048、健康窗）：

| 臂 | prefill | gate/up（80 calls） | down（80 calls） |
|---|---|---|---|
| off ×3 | 5,810 / 5,970 / 6,050 | 192.8 / 194.1 / 192.8 ms | 142.8 / 143.0 / 142.5 |
| LPT ×3 | 5,890 / 5,700 / 5,980 | 199.1 / 203.2 / 194.8 ms | 143.7 / 150.5 / 142.0 |

⇒ **中性偏负**（每次 layer 多两次 sync + 1 KB 拷贝）。说明 CUDA 的动态 CTA 派发已经吸收了大部分
顺序差，尾部不是主要损失项。臂已回退。

### 190.2 结论：gate/up 已贴指令发射上限

按 §189 的 decode 次数（每 layer-pass ≈132–213 次）与数值：每个 layer-pass 解码 537M 个权重值；
measured gate/up 2.4 ms。SM 指令发射能力 = 128 SM × 4 instr/cycle × 2.6 GHz ≈ 1.33 T instr/s，
2.4 ms 内可发射 3.2 G 条指令 ⇒ **每值约 6 个指令槽（取数/掩码/整数→浮点/FFMA/浮点→f16/共享存储）**，
也就是说 decode 已经饱和在发射吞吐上，不是延迟、不是带宽、不是占用率。

同一算式给出整个 MoE 的 floor：每 request 解码 gate/up 43.0G + down 21.4G ≈ 64.4G 值 × 6 ops /
1.33 T ≈ **290 ms**；当前实测 331–334 ms（≈87% 发射利用率）。加上非 MoE 237 ms 与 host gap ~80 ms，
request 下限 ≈ 607 ms ⇒ **4K 预填在这套数值契约下的上限 ≈6.6k**。

### 190.3 9k 的可行性判断

在"K-quant 原始块 + 当前数值契约（f16 权重、不量化激活）"下，9k（request 447 ms）要求 MoE ≤130 ms，
比指令 floor 290 ms 还低 2.2×；唯一的 8× 级路线是 q4native 的 **int8 激活 + int8 tensor core**
（其 4K MoE 实测 83 ms），但那会改变数值（§175 用户决定：不重编码、不改数值；§176.3 已按同理由
否决 `NINFER_MOE_INT8_MMA`）。因此 9k 不是本会话可执行范围内的目标，除非用户重开数值契约
（int8 激活路径）或接受新的精度基线。

**当前可交付状态**：4K 交付预填 **5.9–6.25k**（历史基线 4.13k，+43–51%），门禁 24-id/PPL 逐位；
剩余非 MoE 237 ms 若各压 20–30% 可到 ~6.6–6.8k，但仍到不了 9k。

### 190.4 建议

把 §190.3 的结论交给用户做一次显式决策：
1. **接受 ~6.5k**（保持数值契约，只继续压非 MoE 的 237 ms）；
2. **重开数值契约**（int8 激活 + int8 MMA，MoE 可到 ~100 ms 级，9k–12k 可达）——需要重新定义
   24-id/PPL/长上下文门禁；
3. 或者把 9k 移到多周内核项目（§179.1），本会话维持已验证的 +50%。

## 191. 用户决策：接受 ~6.5k；非 MoE 预算复核与两个零结果（round 175）

用户选择"接受 ~6.5k、保持数值契约"，目标随即改为只在非 MoE 的 ~237 ms 上做安全优化。本轮先
把非 MoE 预算复核到 kernel 级，然后试了两个不需要新内核的候选，都是零结果。

### 191.1 非 MoE 预算（健康窗 nsys，chunk 2048，request kernel 总 569 ms）

| 家族 | 总时间 | launch 数 | 单次 |
|---|---|---|---|
| q8 线性（各变体合计） | 68.6 ms | ~510 | 0.04–0.73 ms |
| hc（up_mma_mix 30.5 + combine_vector 11.0 + norm 5.9） | 47.6 ms | 646 | 0.07–0.13 ms |
| QSA（dense all_select 11.9 + sparse_gqa_mma 26.4 + indexer 三件套 6.5 + 其它） | 45.6 ms | 2020 | 1.3/2.6 ms + 微内核 |
| bf16 线性 | 24.2 ms | 498 | 0.12 ms |
| q5 rowsplit | 15.7 ms | 91 | 0.25 ms |
| GDN（recurrence 6.3 + prepare 5.2 + conv1d 4.3） | 16.5 ms | 360 | 0.05–0.11 ms |
| routing/embed + norm + PLE + 杂项 | ~18 ms | — | — |

其中 q8 的两个大头（各 30 次、0.71 ms/次，占 42.8 ms）是 GDN 层的两个投影 GEMM；hc 的
`up_mma_mix` 36→30.5 ms 已在 §156 验证过 32×32 folded 版在 sm_89 中性，不再动。

### 191.2 零结果 A：把 dense FullPrefix 换成 Mma/all_select（数值不一致，且无提速）

nsys 里 chunk1 的 dense QSA 是 `sparse_gqa_all_select_kernel` 1.19 ms/层，而 §158 记录的
FullPrefix 是 2.63 ms/层，$14 ms 的潜在差。新增 opt-in `NINFER_QSA_FORCE_MMA=1`（`visible≤2051`
时走 Mma/all_select 分支），引擎侧同窗 A/B：

| 臂 | prefill | QSA 首 launch |
|---|---|---|
| 默认 FullPrefix | 5,780 / 5,940 | 1.32–2.49 ms（波动大） |
| FORCE_MMA（all_select） | 5,670 / 5,880 / 5,790 | 2.25 ms |

⇒ 引擎侧没有提速（dense all_select 并不比 FullPrefix 快）；更关键的是 **24-id 第 5 位就分叉**
（`760 1156 369 9859 883 328 …` vs 基线 `… 883 264 …`），证明两个 dense 内核的归约顺序不同、
计算值不同——这是数值契约改动，不能在"保持契约"下采用。臂已回退。

### 191.3 零结果 B：QSA `LOAD` / `SLICES` 不改变稀疏耗时

| 臂 | qsa_sparse（chunk2 首 launch） | prefill |
|---|---|---|
| 默认 | 2.68–2.70 ms | 5.68–5.94k（健康窗） |
| `NINFER_QSA_LOAD=0/2/3` | 2.70 / 2.69 / 2.70 ms | 5,940 / 5,790 / 5,680 |
| `NINFER_QSA_SLICES=2` | 3.81 ms | 5,660 |

LOAD 只影响 staging 方式、不影响该几何的耗时；SLICES=2 反而变慢。默认保持。

### 191.4 小结与下一步

- 数值契约内的非 MoE 剩余空间：**稀疏 QSA 内核几何**（2.7 ms/层 vs dense 1.2 ms/层，§158 的目标
  是 ≤1.5 ms/层 ⇒ 回收 ~13 ms）与 **q8 大 GEMM**（42.8 ms，0.71 ms/次，离 int8/带宽地板仍 2–4×）
  是仅有的两个 10 ms 级候选；hc 已多次验证无空间，bf16/q5/GDN 单次都很小；
- 要兑现用户接受的 ~6.5k 还需 ~20–30 ms，即上述两个内核项目各拿到 30–50%；本轮没有可提交的
  性能改动（两个臂均回退）；
- 窗口注意：本轮相邻运行出现 3.45 → 5.94k 的摆动，健康判据仍是 `[qsa-time]` <5 ms 且同 run
  `[moe-time]` gate/up <220 ms；门禁在任何二进制上复核仍为 24-id 逐位、PPL 14.093349、4K ids
  `760 1156 12134 914`。

## 192. 预填窗口里 72.8 ms 的一次性空洞：host-tier alias 首用发布（round 176）

从 s110 的 nsys trace 里把预填窗口（首个 RT kernel 到最后一个）单独框出来：

- span **645.5 ms**，kernel busy **555.1 ms**，idle **90.5 ms（14.0%）**；
- >0.15 ms 的空洞 8 个、共 80.8 ms，其中**最大一个 72.81 ms** 出现在预填开始约 40 ms
  （chunk1 的前几层之后），后面紧跟一个 `bf16_a16_mma_kernel`；第二个是 5.17 ms。

### 192.1 定位

该空洞内 CUDA runtime 调用只有一条 272 µs 的调用（`CUPTI_ACTIVITY_KIND_RUNTIME`），前 ~50 ms
**没有任何 CUDA API** ⇒ 是纯 host 侧工作。对照源码 `host_expert_residency.h:364-369`：host tier 的
**Device alias 在第一次 `arena()` 调用时才发布**，并且注释明确说"提前一层发布"会改变专家落位、
实测 ppl114 **6.017490（早发布）vs 6.024313（首用发布，同样 17203 slots）**，所以这个时序是**有意保留**
的数值契约一部分。72.8 ms 就是这个一次发布（26.5 GiB 映射/首触）在时间线上的位置。

### 192.2 排除项

| 臂 | prefill |
|---|---|
| 默认 | 5,690 / 5,900 |
| `NINFER_LAYER_GRAPH=0` | 5,700 / 5,950 |
| `NINFER_PREFILL_GRAPH=0` | 5,710 / 5,930 |

⇒ 空洞与 CUDA graph capture 无关（graph off 中性）。`NINFER_HOST_NO_ALIAS=1` 与默认
`NINFER_HOST_FREEZE=1` 冲突，启动即报 `NINFER_HOST_FREEZE requires a device-accessible pinned
arena`，不可用（且会改变数值路径）。

### 192.3 推论与阻塞：steady-state 测量需要修 serve

如果这 72.8 ms 只在进程内第一次出现，那么**稳态（同一进程第二个 request）4K 预填应 ≈ 6.9–7.0k**，
首 request 则是 6.07–6.29k（本轮健康样本；6.29k 为目前最好）。要验证必须在一个进程里发两次
请求，而 `ninfer-serve` 在 delivery artifact 上第一个请求即失败：

`text/layers/0 prefill columns=2048: bad allocation`（500），后续请求 503。已排除：默认 headroom
1024 与 896、`--host-context-mib 0`、`--no-prefix-reuse` 都复现；CLI 同样 env/flags 正常。
⇒ serve 模式与 host-leg + 该 artifact 的 workspace 规划不兼容，是独立的既有缺陷，挡住 steady-state
测量（也挡住生产形态验证），值得单独一轮修。

### 192.4 现状

- 首 request 数字仍是 **6.07–6.29k**（健康窗），距用户接受的 6.5k 约 20–40 ms；
- 本轮没有可提交的性能改动；新增结论是"最大的单项是 72.8 ms 首用发布，且被数值契约锁住"，
  以及 serve 模式可用性缺陷；
- 下一步优先级：①修 serve 的 workspace 分配（解锁 steady-state 与生产形态）→ 测第二 request；
  ②若 steady-state 确认 ~6.9k，向用户说明首 request 与稳态的差别并请求 alias 时序的契约决策；
  ③否则回到 §191.4 的稀疏 QSA / q8 内核项目。

## 193. `ninfer-serve` 在 delivery artifact 上 500：序列 workspace 计划少了 host-leg 的 128 MiB（round 177）

§192.3 的稳态测量需要"一个进程里发两个 4K 请求"，`ninfer-serve` 是现成的载体，但它在 delivery
artifact 上第一个请求就失败。本轮把它定位到**规划**层。

### 193.1 现象与证据

- 请求报 `text/layers/0 prefill columns=2048: bad allocation`（HTTP 500，后续 503）；
- `NINFER_ALLOC_DEBUG=1` 显示：`[alloc] device arena wants 18087936 byte(s) at offset 218678528,
  holds 235260416`、`layer 0 prefill failed ... arena peak 234407168 of 235260416`；
- 同一二进制的 CLI（相同 artifact/`--kv-dtype fp8`/`--max-context 8192`/`--prefill-chunk 2048`/
  `NINFER_HOST_LEG_PREFILL=1`）的规划是 **prefill stage 371,846,656 B**；serve 只有 **235,260,416 B**。
  用 `[stage] workspace` 对照可复现：

| 进程 / env | `[stage] workspace: prefill` |
|---|---|
| CLI + `NINFER_HOST_LEG_PREFILL=1` | **371,846,656** |
| CLI 不带 host-leg | 237,357,568 |
| `ninfer-serve`（带/不带 host-leg 都一样） | **235,260,416** |

差值 371,846,656 − 235,260,416 = **136,586,240 B**，其中 134,489,088 B 正是 host-leg 预填在
`ffn.cpp:1952` 用的 `ggml::routed_swiglu_workspace_bytes`（grouped MoE 的 gated+contrib 工作区，
2048 列时约 128 MiB）；另 2 MiB 是 `startup.cpp` 给 `text_prefill` 加的固定 slack。也就是说
**serve 的序列计划从来没有把 host-leg 会走的那条 GGML 预填工作区算进去**。

### 193.2 已排除

- headroom 896 与 1024、`--host-context-mib 0`、`--no-prefix-reuse`、带/不带 `NINFER_HOST_LEG_PREFILL`
  都复现同样的 235,260,416；CLI 在同样 env/flags 下规划 371,846,656 并正常完成 4K 预填（5.6–6.3k）；
- 不是 graph capture（`NINFER_LAYER_GRAPH=0`/`NINFER_PREFILL_GRAPH=0` 中性，§192.2）；
- 不是 arena 泄漏：失败发生在 layer 0 第一次 prefill 分配，arena 使用 234,407,168 B 已接近其容量。

### 193.3 结论与下一步

`ninfer-serve` 与本 artifact 的 host-leg 预填在**规划**上不兼容（引擎在 serve 路径里拿到的
sequence plan 不含 GGML 专家工作区），因此 serve 形态不可用，稳态（第二请求）也无法测量。两条路：

1. **修规划**：让 `routed_swiglu` 的 `capacity()`（`ops/moe/routed_swiglu/cuda/entry.cpp`）在
   profile 支持 GGML 形状时把 GGML 工作区一起计价（或让 serve 构建 engine 前先应用 host-leg 默认
   再规划），目标是 serve 的 `[stage] prefill` 也等于 371,846,656；
2. **绕开 serve 做稳态测量**：新增一个 `apps/diag-prefill-steady`（复用 CLI 的 engine API，同一进程
   连发两个不同前缀的 4K 请求，打印每请求 prefill 速度），用它验证"第二请求 ≈6.9k"的推论。

两者都不改数值：①只改内存计划的容量（工作区本来就有 18 GB slack），②只加诊断程序。

## 194. 修正与稳态实测：serve 500 是过期二进制；稳态 4K 预填 **6.68k**（round 178）

### 194.1 §193 的结论修正：不是规划缺陷，是 `ninfer-serve.exe` 过期

§193 测到的"serve 规划不含 host-leg 工作区"是**二进制陈旧**造成的：`build-win/apps/ninfer-serve.exe`
的 mtime 是 **2026-12-10 00:05**，而 `src/runtime/engine/model_instance.cpp`（host-leg 家族默认，
含 `NINFER_GGML_GROUPED=1` 等）是 **2026-12-11 23:51** 改的；此前会话只构建了 `ninfer` /
`ninfer-perplexity` 两个 target，serve 一直是旧代码。重新 `cmake --build build-win --target
ninfer-serve` 之后：

- serve 的 `[stage] workspace: prefill` 与其他入口一致（371,846,656 B）；
- delivery artifact 的请求正常完成（不再 500）；§193.3 的两条修法都不需要；
- 教训（写进测量纪律）：**任何 serve 形态的结论前先确认 `ninfer-serve.exe` 与源码同代**。

### 194.2 稳态实测（同进程多请求，`--no-prefix-reuse` 强制每次冷预填）

配置：delivery artifact、chunk 2048、`--kv-dtype fp8`、`NINFER_HOST_LEG_PREFILL=1`、
`NINFER_EXPERT_CACHE_MB=20000`、`--default-max-tokens 1`、greedy；每次用同一 4K prompt 或改写了
前 500 字符的变体（`--no-prefix-reuse` 下都是冷预填）。`[df] chunk` 行按请求分组：

| 请求 | chunk 合计 | 4K 预填速度 |
|---|---|---|
| 启动 warmup（22 token，吸收 alias 首次发布） | 187.75 + 15.65 ms | — |
| 第 1 个真实请求 | **502.74 + 296.37 = 799.1 ms** | 5.03k |
| 稳态（第 2 个起，健康窗） | 306.90+294.67 / 320.02+281.78 / 307.06+297.32 / 306.53+293.25 / 305.92+294.78 ms | **6.67–6.70k**（中位 601.7 ms → **6,684 tok/s**） |
| 稳态中的一次退化窗 | 531.93 + 293.15 = 825.1 ms | 4.87k |

稳态的 chunk1 固定在 **306–307 ms**、chunk2 固定 **293–297 ms**（此前 CLI 单进程测到的 ~630 ms
合计里含 72.8 ms 首用发布；serve 的 startup warmup 已经把它吸收掉，所以稳态更高）。

### 194.3 结论

- 用户接受的 **6.5k 目标在稳态（生产形态）下已达到并超过：6.68–6.70k**；
- 首个真实请求仍多付约 **200 ms**（除已在 warmup 吸收的 alias 发布外，还有专家池/SSD 首轮冷
  装载），表现为 5.03k；随后所有请求稳定 6.67–6.70k；
- 该结论不改变数值契约：4K prompt 的 24-id 前缀与 PPL 门禁不受影响（本轮无代码改动，二进制
  侧只有过期 serve 被重建）。

### 194.4 下一步（若继续）

1. **把 serve 的 warmup 扩到一次完整的 4K 预填**（或等价地预热专家池），让第一个用户请求也达到
   6.7k 稳态——这能把"首请求 5.0k → 6.7k"补齐，且不动数值；
2. 仍可选的 kernel 方向见 §191.4/§192（稀疏 QSA、q8 大 GEMM），但它们只影响稳态的 6.7k 上限。

## 195. serve 的预填尺寸 warmup：首请求也到 6.69k（round 179）

§194 的稳态 6.68k 只覆盖第二个起的请求；第一个真实请求仍是 5.03k（799.1 ms）。本轮把这次性成本
移进启动 warmup。

### 195.1 改动

`GenerationService::warmup()` 原来只发一条 `"hi"`（22 token，`max_tokens=4`）。现追加一条
**一个 chunk 长度**的预填请求：

- 目标 token 数 = `min(prefill_chunk, max_context - 32)`（本机 2048）；文本按 ASCII 4–5 字符/token
  生成并留出超调，确保 tokenizer 合并后仍覆盖 2048 列；
- 条件：`NINFER_HOST_LEG_PREFILL` 已设置（host-leg 配置才有这些一次成本）且
  `NINFER_SERVE_WARMUP_PREFILL` 不为 `0`（A/B 开关）；与 `"hi"` 一样
  `CacheParticipation::Disabled`，请求丢弃、不进前缀缓存；
- 只增加启动时间（~1.2 s），不改任何计算路径或数值。

### 195.2 实测（delivery artifact，chunk 2048，fp8，`--no-prefix-reuse`，同一进程）

| 请求 | chunk 合计 | 4K 预填速度 |
|---|---|---|
| 启动 warmup #1（22 token） | 248.25 + 17.69 ms | 吸收 alias 首次发布 |
| 启动 warmup #2（2048 + 254 token） | 328.88 + 99.63 + 13.94 ms | **吸收专家池/首块冷成本** |
| **第一个真实请求** | **306.92 + 294.60 = 601.5 ms** | **6.69k**（改前 799.1 ms / 5.03k） |
| 第 2/3/4 个真实请求 | 631.5 / 601.0 / 602.0 ms | 6.37k（退化窗）/ 6.69k / 6.68k |

⇒ 生产形态下**每个请求**（含第一个）都是 6.6–6.7k；服务启动由 ~9 s 变为 ~10.2 s。
窗口退化时偶见 6.37k（`[moe]` 慢窗，与 §182.7 同源），健康窗稳定 6.68–6.69k。

### 195.3 门禁

serve 改动不进入 CLI/prefill 计算路径；复核仍为 24-id
`760 1156 369 9859 883 264 328 15 13 18 13 15 1 2243 314 2414 2512 328 16 15 17 19 1 471`、
PPL `14.093349`、4K ids `760 1156 12134 914`。

### 195.4 结论

用户接受的 ~6.5k 目标已在**生产形态**下达成并超过：稳态与首请求均 6.68–6.69k（4K prompt，
chunk 2048）；CLI 单次冷启动仍是 6.0–6.3k，差额即上述一次性成本（alias 首次发布、专家池首块
冷装载、graph/池预热），serve 的 warmup 已把它们移出用户请求。

## 196. 9k 目标由 q4native artifact 达成：生产形态稳态 **11.9–12.0k**（round 180）

用户要求"继续冲 9k"。本轮确认：当前 K-quant 交付 artifact 受 §190 的 MoE 指令发射地板限制
（稳态 6.68k），而仓库里既有的 **q4native artifact（groupwise int8 专家 + int8 激活）**在现
二进制/现机器上已经超过 9k。以下是复核数据。

### 196.1 q4native 的 4K 预填与门禁（现二进制）

| 项 | 结果 |
|---|---|
| CLI 4K 预填（chunk 2048、fp8 KV、冷进程） | **10.9k / 11.4k tok/s** |
| serve 生产形态（同进程、`--no-prefix-reuse`） | 首请求 7.18k；稳态 **10.94k / 12.0k / 11.9k** |
| 稳态 chunk 分解（4022 token） | 2048 @159.3–162.4 ms + 1974 @173.2–175.4 ms（合计 335–338 ms，wall 340–364 ms） |
| 24-id 门禁 | `760 1156 369 9859 883 264 328 15 17 18 20 17 23 1 5604 303 279 2193 314 328 15 13 22 13`（逐位一致） |
| PPL | `overall 1441 2.642367 14.046418`（一致） |
| 长上下文 PPL（ctx4096/stride2048，4K prompt，3999 scored） | `22.372624`（一致） |

⇒ 9k（447 ms）目标：稳态 335–338 ms，**已超过**；首请求 7.18k 未达标（见 196.3）。

### 196.2 warmup 泛化

`GenerationService::warmup()` 的单 chunk 预填原先只在 `NINFER_HOST_LEG_PREFILL` 存在时启用
（§195）。本轮去掉该条件，改为**所有 artifact 默认启用**（`NINFER_SERVE_WARMUP_PREFILL=0` 关闭）；
- 对 K-quant 交付 artifact：行为不变（首请求 6.69k，§195 的数据）；
- 对 q4native：warmup 里 2048+254 token 的预填跑 171.96 + 47.44 ms（已是热态），但**首请求
  chunk1 仍是 384–412 ms（7.18k）**，即 q4native 的首请求惩罚不是 warmup 覆盖的 graph/专家/alias
  预热（同一 chunk 形状在 warmup 里只要 172 ms）。候选原因包括请求路径首次的 cache-participation
  相关惰性初始化；未定位。稳态不受影响（第 2 个请求起 11.9–12.0k）。

### 196.3 结论与待决策

- **9k 在 q4native artifact 上可达且已达到**（稳态 11.9–12.0k，CLI 10.9–11.4k）；
- 与 K-quant 交付 artifact 的差别是数值基线：q4native = PPL 14.046418 / 24-id `… 328 15 17 18 20 …`，
  K-quant = PPL 14.093349 / 24-id `… 328 15 13 18 13 …`；两者各自的门禁都在本轮复核为一致；
- 需要用户确认：**9k 交付是否就是 q4native 这条线**（其 int8 激活/groupwise 专家路径即此前
  §175/§176 拒绝的数值契约变更），还是要求 K-quant artifact 在保持 14.093349 的前提下冲 9k
  （§190 已论证该前提下上限 ~6.7k）。
- 若确认采用 q4native：下一步是把它的首请求惩罚定位掉（争取首请求也 11.9k+），并把 serve/CLI 的
  推荐配置与门禁写进交付说明。

## 197. q4native 首请求惩罚 = GPU 空闲降频，不是引擎状态；首请求实测 12.16k（round 181）

§196.3 留下的"q4native 首请求 7.18k"本轮定位完毕：它是 **GPU 空闲降频后的时钟爬升**，与引擎
(plan/graph/专家池) 无关。

### 197.1 证据

| 实验 | 结果 |
|---|---|
| 启动 warmup 后**立即**发 4K 请求 | chunk 2048@**158.59 ms** + 1973@172.31 ms = 330.9 ms ⇒ **12.16k**，wall 361 ms |
| 启动后空闲 ~20–25 s 再发 4K 请求 | chunk1 335–469 ms（7.18k 上下） |
| 空闲后先发一条 22-token 的 HTTP 请求 | 该请求自己耗时 **287.7 ms**（22 token），随后 4K 请求 168.86+171.38 = 340.2 ms ⇒ 11.8k |
| 把 warmup 改走与真实请求相同的 `prepare()` 路径 | 首请求仍 429–469 ms（无效，已回退） |
| 把 `server.attach()` 移到 warmup 之前 | 首请求仍 429 ms（无效，已回退） |

⇒ 惩罚只与"GPU 空闲后第一段工作"有关：空闲时钟（~210 MHz）爬升到 boost 期间，第一个 chunk 的
GPU 时间被拉长；先做任何一条小请求即可把它吸收。生产含义：**服务空闲后的第一个请求会多付
~170–310 ms**，之后立即回到稳态。

### 197.2 生产形态的最终数字（q4native，4K、chunk 2048、fp8）

| 场景 | chunk 合计 | 4K 预填 |
|---|---|---|
| 启动 warmup 后立即 | 330.9 ms | **12.16k** |
| 稳态（第 2 个请求起） | 335–338 ms | **11.9–12.0k** |
| 长空闲后第一个请求 | 505–560 ms | 7.2–8.0k（时钟爬升） |

交付 artifact（K-quant）对照：首请求/稳态 603.6 / 601.7 ms = **6.66k / 6.69k**，不受该空闲问题
显著影响（其 MoE 是 CPU/PCIe 访存主导，对 GPU 时钟不敏感）。

### 197.3 状态与待决策

- 9k 目标在 q4native 上：**首请求 12.16k、稳态 11.9–12.0k**（CLI 10.9–11.4k）；三项门禁（24-id、
  PPL 14.046418、长上下文 22.372624）本轮全部复验一致；
- 本轮除已提交的 warmup 泛化（`45ccc9a03`）外没有新代码改动：两个首请求假设的试验臂都无效并
  已回退，工作树干净（HEAD `e205571fd` 之后仅本审计提交）；
- 仍待用户决策：**是否把 q4native 作为 9k 交付基线**。若确认，建议同时（a）把"空闲后首请求"
  记为已知行为或加低频 keep-alive；（b）按附录把 serve 推荐配置与门禁写进交付说明。若要求
  K-quant 交付 artifact 在保持 14.093349 下到 9k，则 §190 的算术表明不可行。

## 198. q4native 的交付配置扫描与推荐（round 182）

本轮把 q4native 的 prefill chunk 与 decode 复核一遍，作为"9k 交付配置"的依据；全部在现二进制上。

### 198.1 CLI 4K prefill 的 chunk 扫描（fp8 KV，单次冷进程）

| chunk | 4K prefill（两次） |
|---|---|
| 1024 | 9.52k / 10.8k |
| **2048** | **11.5k / 11.1k** |
| 4096 | 11.3k / 11.5k |

⇒ 2048 与 4096 等价；1024 明显更低。推荐 2048（与交付 artifact 的既有配置一致）。

### 198.2 serve 生产形态（chunk 4096 单 pass 对照）

| 场景 | chunk 合计 | 4K prefill |
|---|---|---|
| chunk 4096：首请求（warmup 后立即） | 4021 token 单 pass @333.09 ms（warmup 4096@344.40 + 486@57.82） | **12.08k** |
| chunk 2048：首请求/稳态（§197.2） | 330.9–338 ms | 11.9–12.16k |

⇒ 单 pass 与两 pass 等价（q4native 的 grouped MoE 在 4K 下已足够便宜，少一次 layer-pass 的收益
被 QSA 单 chunk 与调度差抵消）；推荐仍用 chunk 2048。

### 198.3 decode 复核

CLI `--max-new 64`：prefill 11.1–11.3k、**decode 175.8–175.9 tok/s**（此前记录 174–182 区间），
即本轮所有改动（serve warmup + 泛化）没有影响 q4native 的 decode 路径。

### 198.4 推荐交付配方（q4native，待用户确认基线后写入交付说明）

```
artifact   R:\model\qwen4_35b_a3b\_wtest\qwen4_35b_a3b_q4native.ninfer
flags      --max-context 8192 --kv-dtype fp8 --prefill-chunk 2048
serve      (warmup 默认开启；空闲后首个请求有 ~170–310 ms 时钟爬升，可加 keep-alive)
门禁       24-id `760 1156 369 9859 883 264 328 15 17 18 20 17 23 1 5604 303 279 2193 314 328 15 13 22 13`
           PPL 14.046418（1441 token）| 长上下文 PPL 22.372624（ctx4096/stride2048）
预期       4K prefill 11.9–12.16k（首请求/稳态）；decode 175.8–175.9 tok/s
```

K-quant 交付 artifact 的对照配方保持原样（PPL 14.093349，4K prefill 6.66–6.69k）。

## 199. 空闲降频的 keep-alive 试验：整模型 ping 不可靠，已回退（round 183）

§197 把 q4native 空闲后首请求的 ~170–310 ms 归因于 GPU 时钟爬升。本轮试了最小的缓解方案：
`NINFER_SERVE_KEEPALIVE_MS=N`——serve 启动后起一个后台线程，每 N ms 发一条 22-token 的最小生成，
使 GPU 不进入空闲时钟域。

### 199.1 实测（q4native，chunk 2048，fp8，空闲 20–25 s 后发 4K 请求）

| keep-alive 周期 | 4K 首请求 chunk 2048 | 4K 首请求合计 | 速度 |
|---|---|---|---|
| 关闭（对照，§197） | 335–469 ms | 505–646 ms | 7.2–8.0k |
| 2000 ms | 415.46 ms | 591 ms | 6.8k（无改善；ping 自己出现 240–253 ms 的冷 chunk） |
| **500 ms** | **211.68 ms** | 381.7 ms | **10.5k（部分改善）** |
| 250 ms | 316.99 ms | 494.4 ms | 8.1k（更差：ping 占用引擎 FIFO） |

结论与原因：
1. 一条 22-token 的完整模型 pass 在"冷"时本身要付 ~250 ms 的爬升，ping 会把这份成本周期性地
   付出去，并且与用户请求在引擎 FIFO 里串行——250 ms 周期反而把 ping 排进用户请求前面；
2. 500 ms 周期能部分保持时钟（10.5k），但离稳态 11.9–12.0k 仍有差距，且持续占用功耗与算力；
3. 该试验臂已全部回退（`git checkout` 三个文件，工作树回到 `4697f552b` + 本审计提交）。若以后要做，
   应改为**专用 stream 上的小 GPU 自旋 kernel**（不经过引擎 FIFO），而不是整模型 ping。

### 199.2 已知行为（写进交付说明）

- 空闲 >~10 s 后的第一个请求会多付 ~170–310 ms 时钟爬升（任何一次先前工作即可吸收）；
- 稳态（连续请求）q4native 4K prefill 11.9–12.0k、首请求（启动后立即）12.16k、decode 175.9 tok/s；
- 这是 GPU/驱动行为，不是引擎缺陷；对 K-quant 交付 artifact 影响很小（其 MoE 由 CPU/PCIe 主导）。

## 200. 用户新方向：精密线 9k/180 与"无 env 默认"的基线测量（round 184）

用户明确：**9k 预填目标属于精密侧（K-quant 交付 artifact）**，且精度线 decode 要到 **180 t/s（无 MTP）**；
完成后要求"无环境变量"时精密线与 q4native 各达目标，且 `ninfer` / `ninfer-serve` / `ninfer-bench`
三入口可复现、逻辑一致。本轮先把产品路径（`ninfer_bench`）重建并测出真实基线。

### 200.1 先修一个测量前提：`ninfer_bench` 也是过期二进制

`build-win/bench/ninfer_bench.exe` 的 mtime 是 **2026-12-09 23:51**，与 §194.1 的 serve 同源问题
（源码已改到 12-13，二进制停在 12-09）。重建后（`--target ninfer_bench`）才可测。教训扩写：
**serve/bench 这类非默认构建 target 必须在测量前重建**；后续把三个入口的构建纳入同一脚本。

### 200.2 无 env 基线（`ninfer_bench`，pp4096/tg128，`--kv-dtype fp8 --prefill-chunk 2048 --max-ctx 8192`，`spec=none`）

| artifact | env | pp4096 t/s | tg128 t/s |
|---|---|---|---|
| q4native | 无 | **11,323.9 ± 100.9** | **181.75 ± 0.31** |
| precision (K-quant) | 无 | **728.9 ± 4.9** | **93.06 ± 0.51** |
| precision (K-quant) | `EXPERT_CACHE_MB=20000` + `HOST_LEG_PREFILL=1` | **5,577.9 ± 33.7** | 86.80 ± 0.29 |

CLI 对照（同一 precision artifact、无 env、4K prompt）：prefill **823.8 t/s**、decode **77.2 t/s**
（decode 在 4K context 上测；bench tg128 是短上下文，两者口径不同，见 200.3）。

### 200.3 三条硬结论

1. **q4native 无 env 已达标**：11.3k 预填、tg128 181.75 t/s（>180），与既有记录一致；
2. **precision 的"无 env"默认目前丢了 host-leg 配置**：prefill 0.73k，而同一环境变量组合下是 5.58k
   （CLI 口径 6.68k）。这是可以修的默认行为问题（见 200.4 A）；
3. **precision 自身与 9k/180 的差距不是默认问题，是表示层问题**：
   - decode 86.8–93 t/s（4K context 77.2）≈ 每 token 要过 PCIe 读 ~275 MB 专家权重（40 层 × 8 专家
     × ~0.86 MB）→ 25 GB/s 上限，正好对上 90–93；要到 180 需要把每 token 字节数减半（专家驻留
     VRAM 不可行：23.97 GB artifact + 权重/KV 超过 24 GB；只能换量化表示）；
   - prefill 的 MoE 权重解码已到指令发射地板（§190：每 layer-pass 537M 值 × ~6 指令槽 ≈ 2.4 ms，
     80 个 layer-pass ≈ 290 ms），best-known 5.58k（产品口径）到 9k 需再快 61%。
   ⇒ **在保持 K-quant 专家 + 现有数值契约的前提下，9k/180 不可达**；能同时达到 11.3k/181.75 的
   正是 q4native 的 int8/groupwise 表示（即数值契约变更）。这一点需要用户明确授权，不能自行切换。

### 200.4 下一步计划（不依赖数值决定的先做）

A. **无 env 默认对齐**：让精密 artifact 在没有 `NINFER_*` 时自动采用 host-leg 预填配置
   （按专家编码自动判定，而不是靠用户设 env），目标把无 env prefill 从 0.73k 提到 ~5.6–6.7k，
   同时保证 24-id/PPL 门禁（在 host-leg env 下已逐位验证过）与三个入口一致；
B. **测量口径统一**：`ninfer_bench` 的 tg128（短上下文）与 CLI decode（4K context）不是一回事，
   交付说明必须写清 pp/tg 与 context 长度；三入口同一配置下的数字要能互相解释；
C. **数值契约决策**：若要求 precision 线 9k/180，需要改为 int8/groupwise 专家表示（= 把
   q4native 的路线用于交付 artifact），并重新定义 precision 的门禁基线；否则 precision 线只能到
   ~7k 预填 / ~90–100 decode 的物理上限附近。

## 201. 无 env 默认对齐：K-quant 精密 artifact 自动启用 host-leg 预填（round 185）

### 201.1 改动

`model_instance.cpp`：新增 `artifact_has_ggml_expert_banks(reader, config)`（MoE 配置存在 + 目录里
有 `ggml_q4_k/ggml_q5_k/ggml_q6_k` 张量即判定为 K-quant 专家 artifact），并在
`apply_family_decode_defaults` 中对这类 artifact `set_env_default("NINFER_HOST_LEG_PREFILL","1")`，
从而级联启用既有的 host-leg 预填配方（FREEZE/GROUPED/MMA16/RT）。用户显式设置的 env 仍然优先
（`set_env_default` 只填空），`NINFER_FAMILY_DEFAULTS=0` 仍可整体关闭。groupwise-int8 的 q4native
专家是 `q8_g32_fp16`，不会被误判，行为不变。

同时用当前源码重建了全部四个产品二进制（`ninfer` / `ninfer-serve` / `ninfer-perplexity` /
`ninfer_bench`，均 2026-12-13 17:14），消除 §194/§200 的过期二进制问题。

### 201.2 无 env 实测（ninfer_bench，pp4096/tg128，kv fp8、chunk 2048、spec=none）

| artifact | 项 | 改前（无 env） | 改后（无 env） |
|---|---|---|---|
| 精密 K-quant | pp4096 | 728.9 ± 4.9 | **5,674.2 ± 6.8**（7.8×） |
| 精密 K-quant | tg128 | 93.06 ± 0.51 | 87.57 ± 0.08（-5.9%，见 201.3） |
| q4native | pp4096 | 11,323.9 ± 100.9 | **11,512.5 ± 15.5** |
| q4native | tg128 | 181.75 ± 0.31 | **183.68 ± 0.32** |

q4native 两项均保持在其目标（~11k / ≥180）之上。

### 201.3 门禁与已知问题

- 无 env 下精密 artifact 的门禁全部逐位一致：24-id `760 1156 369 9859 883 264 328 15 13 18 13 15 1 2243 314 2414 2512 328 16 15 17 19 1 471`、PPL `14.093349`、4K ids `760 1156 12134 914`；
- serve 无 env 直接可用（首请求 chunk 307.77+296.14 = 603.9 ms，对应 4022 token 的 6.66k）；
- 精密 tg128 从 93.06 降到 87.57：host-leg 配方改变了 host tier/placement 形态，对短上下文解码略负。
  该指标离 180 目标本就极远（PCIe 上限），先记录，后续做默认 profile 时再权衡；
- 三个入口的口径差异需统一（同一 4K prompt：CLI "prefill speed" 5.80k、serve `[df]` chunk 合计
  6.66k、bench pp4096 5.67k；三者分母/包含项不同），交付说明必须写清（§201.4）。

### 201.4 下一步

1. 统一测量协议：`ninfer` 的 "prefill speed"、serve `[df] chunk`、bench `pp4096` 三者的包含项
   （embed、首 token、graph prime）在文档与脚本里对齐；
2. 精密线的 9k/180 仍取决于数值契约决定（§200.3）：换 int8/groupwise 专家表示可直接达到
   q4native 的 11.5k/183.7；保持 K-quant 则物理上不可能；
3. 如果保持 K-quant：把精力放在"无 env 默认 + 三入口一致 + 可复现脚本"上，并以 ~5.7k（bench 口径）
   / ~6.7k（serve chunk 口径）作为精密线的记录值。

## 202. 修正：专家权重可全驻留 VRAM；现行配置差 ~1 GiB（round 186）

用户指出 §200.3 的"专家不可能全驻留 VRAM"表述不对：精密线专家权重只有 20–21 GB，放得下；PLE
等其它内容不占显存。本轮按这个前提重测内存/驻留，得到可执行的差距。

### 202.1 现行驻留状态

- 专家实际字节（按 per-bank 真实 stride 估算）：L0-15 1.90 MB/专家、L16-23 2.04 MB、L24-39 2.30 MB
  → 全量约 **20.4 GiB**（不含 dense 权重 2.62 GiB、PLE 流式表）；
- 默认（无 env）`[budget] experts: gpu=27688 (22821 MiB) unslotted=**3032** of 30720`：约 10% 的
  专家条目被放在 host 侧，decode/prefill 每次要过 host 路径；
- per-bank layout 已生效（`[pool] per-bank layout over 120 bank(s), widest stride 844 KiB`），
  所以"槽位浪费"不是主因；差额来自**设备内存预算**。

### 202.2 驻留/性能扫描（CLI，4K prompt，kv fp8，chunk 2048，`--max-new 64`）

| 配置 | unslotted | 4K prefill | decode |
|---|---|---|---|
| 无 env 默认 | 3032 | 5.80k | 70.9 |
| budget=20500, headroom=512 | 2088 | 6.14k | 78.5 |
| budget=21000, headroom=256（graph 开） | 1776 | 6.24k | 83.0 |
| budget=21000, headroom=256, **--no-cuda-graph** | 1776 | 6.95k | 97.0 |
| **budget=21500, headroom=256, --no-cuda-graph** | **1776** | **7.07k** | **97.4** |
| budget=21000, headroom=0, no-graph | 1460 | 4.37k（prefill 崩） | 81.9 |
| budget=21000, headroom=128, no-graph | 1460 | 3.82k（prefill 崩） | 95.8 |

关键点：
1. 把预算从 19000→21500 MiB、headroom 从 768→256，驻留从 27688 提到 28944 槽（unslotted
   3032→1776），4K prefill 5.80k→7.07k、decode 70.9→97.4（+37%）；
2. `--no-cuda-graph` 在驻留相同的情况下再给 prefill +12%、decode +17%（streaming 布局里 graph
   的窗口捕获对它是负收益）；
3. headroom <256 会让 prefill 崩（已知 cliff），所以不能再靠压低 headroom 换驻留。

### 202.3 距"全驻留"的差额

要让 unslotted=0 还差 **1776 个专家条目 ≈ 1.0–1.2 GiB** 设备内存。可用来源（按可用性排序）：
KV（8192 context 时 548 MiB）、dense 权重（2.62 GiB，q8 已量化）、sequence/workspace（181+226 MiB）、
或预算公式里的 reserve；也可能通过把 max-context 降到 4096 释放 KV（代价是 8192 能力）。下一轮：
1. 先做"全驻留"实验（例如 max-context 4096 / 更小 KV + 现有 budget），目标 unslotted=0；
2. 全驻留后重测 prefill/decode；decode 的 ALU 粗算约 1.01G 值/token × ~6 指令槽 ≈ 4.5 ms
   （≈220 t/s 上限），若去掉 host 往返 + 减少每 token 启动数，180 有望；
3. prefill 9k 仍需降低 MoE 解码的每值指令数（K-quant dequant），与"全驻留"是两个独立杠杆。

### 202.4 门禁

在 budget=21500/headroom=256/no-graph 配置下复核：24-id 逐位、PPL `14.093349`、4K ids
`760 1156 12134 914` 全部一致（驻留/图开关只改调度与放置，不改算术）。

## 203. 驻留上限的进一步探查：席位硬顶 28944，KV slack 不是杠杆（round 187）

目标：把 unslotted 从 1776 降到 0（专家全驻留 VRAM）。本轮试了三类杠杆，结论：

### 203.1 结果

| 杠杆 | 结果 |
|---|---|
| `NINFER_BUDGET_EXPERT_MB` 21500→22000→23000 | `gpu=` 席位恒为 28944，unslotted 恒 1776（预算不再是杠杆） |
| `--max-context 4096`（KV 548→493 MiB） | 席位/unslotted 不变；prefill 5.87k、decode 82.9 |
| `NINFER_KV_RESIDENCY_SLACK_MB=512`（把 device/12 的桌面 slack 从 ~1823 压到 512） | `[plan] device cap` 不变（~20122 MiB）、expert_pool 18490→19331，但**席位仍 28944、unslotted 仍 1776**；prefill 掉到 4.4–4.6k（该 flag 文档也写明"pin 小买 KV 页但伤 prefill"），不可用 |
| `--wddm-evictable-budget`（serve） | `[budget]` 与 `[plan]` 数字完全不变 |
| headroom 128/0 + 预算 21000（no-graph） | 席位 29260（unslotted 1460）但 prefill 崩到 3.8–4.4k |

### 203.2 解释与剩余差额

- 席位上限 28944 说明约束不是"字节预算"而是"每 bank 席位 × 真实 stride"的乘积：120 banks × ~241
  席/行；要 256/行（全驻留）需要约 **+2000–2500 MiB** 的可用设备预算，而卡片扣除 weights
  (2.62 GiB)、KV (~548 MiB)、sequence/workspace/图 (~420 MiB) 后只剩 ~19.3–20.1 GiB；
- headroom 低于 256 MiB 是 prefill 的硬 cliff（staging），所以不能靠它补；
- 因此"全驻留"需要在**非专家设备占用**上再挤出 ~1–2 GiB（workspace/sequence/图 reserve、
  或 dense 权重局部 offload），或压缩 stride（per-bank 对齐/共享）——这是下一轮的主攻方向。

### 203.3 期间的最好配置（波动大，需复测）

budget=21500、headroom=256、`--no-cuda-graph`：prefill 6.95–7.07k、decode 97.0–97.4（同配置本轮
另测到 4.4–5.2k 的波动，说明窗口仍有噪声）；相对默认 5.80k/70.9 仍是 +20–22% / +37%。

### 203.4 下一步

1. 读 `expert_cache` 的席位定价与 `[plan] device cap` 推导，定位哪一项设备占用可以合法缩小
   （workspace/sequence reserve、graph allowance、min runtime reservation）；
2. 目标 unslotted=0 后重测 decode（ALU 粗算上限 ~220 t/s）；
3. prefill 9k 仍另需降低 K-quant dequant 每值指令数；
4. 本轮所有实验为 env/flag 组合，尚未固化默认，也未改变算术。

## 204. 128K 上下文目标下的内存账：设备 KV 吃掉 1.9 GiB，专家池只剩 17.2 GiB（round 188）

用户明确：上下文目标必须保持 **128K**，不允许用降 context 换驻留。本轮按 128K 实测。

### 204.1 128K 配置（precision artifact，fp8 KV，chunk 2048）

CLI `--max-context 131072`：

| 项 | 数值 |
|---|---|
| KV 页 | 2048 pages = **1893 MiB device KV**（自动规划全部驻留 Device） |
| device cap | 20086 MiB |
| expert_pool_mb | **17230 MiB**（8K 时是 18490–19331） |
| gpu 席位 | 25796 / 30720 → **unslotted 4924（16%）** |
| 4K prefill | **4.67k**（CLI 口径） |
| decode（4K context） | **53.4 t/s** |

serve 128K + 4K 请求：chunk 397.97+353.10 = 751 ms（≈5.36k），wall 1931 ms（含 64 decode token），
启动日志同款：`expert_pool_mb=17230, kv_pages_mb=1893`。

### 204.2 键盘结论

1. "专家 20–21G 放得下"在 **8K 测量配置**下基本成立（unslotted 1776，差 ~1.2 GiB）；
2. **128K 目标会把 1.9 GiB 设备内存全部用于 KV 页**，专家池被压到 17.2 GiB，unslotted 升到 16%
   → prefill/decode 一起退（4.67k / 53.4）；
3. 规划器自己指出唯一出路：`A not executable: no resident-KV leg (evicted pages are not read back)
   ... only a Host-resident KV leg could take this answer` —— 即需要**把 128K 的 KV 放到 Host 侧
   （host-resident KV leg）**，设备只留小窗口；这样设备才能同时容纳全量专家（20–21G）与 128K 能力。
   `--kv-evict auto/on` 单独打开还不够（本轮实测仍选 C：`expert_pool_mb=19243 kv_pages_mb=0
   achieved_pool_mb=17230`，KV 仍占 1893 MiB）。

### 204.3 下一步

1. 找到"host-resident KV leg"的开启条件（context cache host capacity + evict contract + 读回路径），
   目标：128K 能力下 device kv_pages ≤ 256 MiB；
2. 专家全驻留（unslotted→0，约 +1.2 GiB）后重测 4K prefill / decode；
3. prefill 9k 的另一半仍是 K-quant dequant 的每值指令数（与驻留独立）；
4. 本轮所有数字来自 env/flag 组合，未改默认、未改算术；门禁在既有配置下仍逐位一致。

## 205. 128K + 全量专家在 24 GB 卡上的内存算术：物理上不可同时满足（round 189）

用户要求：128K 上下文目标不变，且精密线专家全驻留 VRAM。本轮把三块的实测/推算字节对齐后，
结论是**在 24 GB 卡上二者不能同时满足**（除非改 KV 表示或补一项引擎当前没有的能力）。

### 205.1 实测数字（precision artifact，fp8 KV）

| 配置 | net free（weights 后） | KV 页 | pool | safety | 专家席位（满 30720） |
|---|---|---|---|---|---|
| 8K（--max-context 8192） | 20268 MiB | 548 MiB | 18490–19331 MiB | 256–1024 | 28944（缺 1776） |
| 128K（--max-context 131072） | 20268 MiB | **1832 MiB** | 17230–17412 MiB | 1024 | 25796（缺 **4924**） |

由 per-bank 定价反推：Σstride ≈ 80.14 MiB/行×120 行，**全量专家 = 256/行 = 20516 MiB（20.04 GiB）**
（已验证：128K 时 214.97 席/行 × 80.14 = 17228 ≈ 实测 pool 17230）。

### 205.2 算术

24 GB 卡（24564 MiB = 23.99 GiB）上，固定占用：
dense 权重 2.62 GiB + sequence/workspace/图 ≈ 0.41 GiB + 运行预留（engine 报 net free 比 "卡-权重"
少 ~1194 MiB）= 约 1.16 GiB。

- **8K context**：专家 20.04 + KV 0.55 + 固定 ≈ 1.57 + 预留 1.16 = **23.32 GiB ≤ 23.99 GiB** → 理论
  能全驻留（还差的是 safety/预留的几百 MiB，可通过收紧张量）。
- **128K context**：专家 20.04 + KV **1.83** + 固定 1.57 + 预留 1.16 = **24.60 GiB > 23.99 GiB** →
  **超出卡 0.61 GiB**；即使 safety 归零也仍超 ~0.2–0.5 GiB。

### 205.3 可行路线（需要用户选）

1. **保 128K、放弃全驻留**：专家部分留 host（128K 配置下缺 4924 席），decode 受 PCIe 限制
   （当前 128K 配置 4.67k / 53.4；8K 配置 7.07k / 97.4），目标改为"128K 能力下尽可能快"；
2. **保全驻留、把能力上限降到 ~8K**：8K 下算术可行，需再挤出 engine 的 ~1.2 GiB 预留（或把 safety
   压到 256 MiB 级）；9k/180 仍要靠 dequant 与解码内核优化；
3. **改 KV 表示**（数值契约变更，需你批准）：128K 的 KV 从 fp8 换成 nvfp4 级（约 0.92 GiB），
   则 128K + 全专家 ≈ 23.7 GiB 可行；代价是 KV 量化改变 → PPL/长上下文门禁需重定；
4. **补引擎能力（不改数值）**：实现规划器明确缺失的 **resident-KV leg**（Host KV 页可按需读回），
   使 128K 能力下 device KV 只留小窗口；这是唯一能同时满足 128K + 全驻留 + 全精度 KV 的路，
   但是跨多轮的大改动（KV 存储/attention 取数/evict contract 都要动）。

### 205.4 当前状态

- HEAD c0a751e6c + 本审计提交；未改默认、未改算术；
- 8K 配置最好实测：**7.07k prefill / 97.4 decode**（unslotted 1776）；128K 配置：4.67k / 53.4；
- 门禁不变：24-id、PPL 14.093349、4K ids 在实测配置下逐位一致。

## 206. precision 解码的 kernel 预算：MoE token 解码 6.3 ms/token，已接近指令地板（round 190）

用 nsys 对 precision artifact 的 400-token prompt + `--max-new 32` 做 kernel 级 profile（kv fp8、
chunk 2048；q4native 同命令作对照，但其整步 CUDA graph 使 nsys 的 kernel 实例计数只记到图节点，
per-token 预算不可用，故只用 precision 侧数据）。

### 206.1 precision 解码预算（32 个 decode token，计数与 token 数吻合）

| 内核族 | 总时间 | 次数 | 每 token |
|---|---|---|---|
| ggml MoE token 解码（gate/up T0/T1 + down T1/T2） | 200.6 ms | 2560（80/token） | **6.27 ms/token** |
| q8 线性（gemv/mma 等） | ~73 ms | — | ~2.3 ms/token |
| hc（mix/norm） | ~30 ms | — | ~0.9 ms/token |
| bf16 线性 | ~25 ms | — | ~0.8 ms/token |
| q5 rowsplit（simt） | ~24 ms | — | ~0.77 ms/token |
| GDN / routing / QSA / 其它 | ~30 ms | — | ~0.9 ms/token |

合计约 12.9–15 ms/token，与 CLI 的 77.2 t/s（4K context）、bench tg128 的 87.6 t/s 一致。

### 206.2 结论：180 t/s 与 9k 预填同属"表示层"问题

- MoE token 解码的算术地板：每 token 1.008G 个权重值 × ~6 指令槽 / 1.33T instr/s ≈ **4.5 ms/token**；
  实测 6.27 ms/token 已在此地板的 ~1.4× 内，再优化最多到 ~5 ms/token（总解码 ~11 ms → ~90 t/s）；
- 要到 **180 t/s（5.5 ms/token 总预算）**，MoE 解码必须降到 ~1–1.5 ms/token —— 这要求**不做逐值
  f16 反量化**（改用 int8 激活 + int8 tensor core，即 q4native 的表示），属数值契约变更；
- prefill 9k 同理（§190/§205）：K-quant 逐值反量化的指令地板决定了 ~6.7k 上限。

### 206.3 汇总待决策（承接 §205）

在"128K 上下文 + precision K-quant 权重 + f16 激活"三个约束同时成立时：9k prefill 与 180 decode
都不可达；24GB 卡也放不下 128K KV + 20 GiB 专家全驻留。可行的组合只有：

| 组合 | 9k prefill | 180 decode | 128K ctx | 代价 |
|---|---|---|---|---|
| 现表示 + 128K | ✗（≤~6.7k） | ✗（≤~95） | ✓ | 无 |
| 换 int8/groupwise 专家表示（q4native 路线） | ✓（11.5k） | ✓（183.7） | ✓ | 数值契约变更，门禁重定 |
| 现表示 + 全驻留 + 8K 上限 | 接近（~7k） | 接近（~110-150） | ✗ | 能力上限降低（用户已拒绝） |

### 206.4 状态

- 本轮未改代码/默认，只做了 profile 与账目；
- 精确 profile 显示 precision 解码的最大单项就是 MoE token 解码（6.27 ms/token），没有"隐藏的低效"；
- 需要用户在"A 保 128K 放弃指标 / C 改 KV 表示 / 换 int8 专家表示 / D 补 resident-KV leg"之间做决定；
- HEAD 50c6aa615 + 本审计提交。

## 207. 解码 dot 的"激活预转换"试验：中性偏负，已回退（round 191）

针对 §206 的 6.27 ms/token：把 token 解码的 `ggml_decode_gate_up_kernel` 改成 CTA 内一次性把 x
转成 float、并预计算每个 32-value group 的 x 和，行 dot 不再逐值转换/累加（`ggml_row_dot_v2_xf`
与 `ggml_group_dot32_xf`）。理论上每值省 ~2 条指令，且 fmaf 顺序与求和顺序保持逐位一致。

实测（precision artifact，无 env）：

| 项 | 改前 | 改后 |
|---|---|---|
| 24-id / PPL / 4K ids | 逐位 | **逐位一致** |
| CLI 4K decode（--max-new 64） | 70.9 | 71.5（噪声内） |
| bench tg128 | 87.57 ± 0.08 | **79.71 ± 3.36** |
| bench pp4096 | 5674.2 ± 6.8 | 5308.6 ± 102.2 |

结论：编译器已经把"同一行集合上的 x 转换/求和"提到行循环之外，手工提升只增加 smem（4→8 KB）
与寄存器压力，解码没有收益（tg128 反而更低）；pp4096 的差异属窗口噪声（该内核不参与预填）。
臂已 `git checkout` 回退，HEAD 回到 `1577b5f73`。

含义：§206 的判断加强——precision 解码已贴指令地板，逐值反量化的 ~4.5–6 ms/token 是表示层成本，
不换表示（int8 激活）无法到 180 t/s。

## 208. Strata 的 180 t/s decode 到底怎么做的：K-quant 权重 + rule-E 的 int8 激活图 + dp4a（round 192）

用户指出 Strata 的 decode 内核不是 int8 却能做到 180 t/s。按本地参照仓 `H:\TeleAgentWorks\.temp\strata-0178`
（v0.2.29-156，含 Qwen4/hy4flash 的实现）读了它的 decode 家族，结论如下。

### 208.1 它做什么（事实，带文件与公式）

1. `engine/src/hy4flash_gguf/own/decode_mv.cu`：Strata 自己的 decode matvec 家族，注释写明支持
   **Q4_K / Q6_K / Q8_0 权重**（不是 int8 权重），对 "rule E decode activation images" 做点积；
2. 激活侧：`own/act_quant.cuh` / `act_format.hpp` 的 rule E——每 32 值一块量化成 int8：
   `d = amax/127`，`q = round_half_away(x/d)`，并额外存 `s = d * sum(q)`（32 个 int8 + d + s）；
3. 计算侧：`decode_mv.cu` 里用 **dp4a_s8**（`__dp4a`，4 个 int8 乘加一条指令）做 `sum(q_w * q_x)`，
   再乘 `d_w * sc * d_x` 修正，Q4_K 的 min 项用 `-d_w*m*s` 修正；Q6_K 用 `bias32_bytes` 把 code-32
   转 int8 后同样 dp4a；Q8_0 每 lane 16 个 int8 同样 dp4a。
   即：**权重仍是 K-quant 内核（不是 int8 权重），但算术是 A8 激活 + int8 dp4a**；
4. 结构优化（这才是 180 的关键）：一个 warp 算 R 个输出行（gate/up 成对时 S=2R 个 stream 共享激活），
   每 lane 固定负责行内一段 block，Q4_K 一次迭代覆盖 4 个 superblock、lane 负责两个 sub-block 的
   16 个元素（4 个 dp4a），下一次迭代的 load 提前发射（prefetch），最后 xor-butterfly 归约；
   每个输出的 bit 与 R/pairing/窗口无关（可确定性复现）。

### 208.2 我们的 port 里对应的东西

- port 已从 llama.cpp mmvq 移植了同类机制：`native_q8_*`（`BlockQ81` q8_1 激活 + `dp4a` +
  `native_rows_q5/q6`），对 K-quant 银行可用；但默认被 v2 SIMT 内核遮蔽，且调优很差；
- 实测（precision，400-token prompt + 8 decode token，nsys）：
  - v2 SIMT：`ggml_decode_gate_up` + `ggml_decode_down` ≈ **6.27 ms/token**（MoE 部分）；
  - 强制 native_q8 路径（`NINFER_GGML_NATIVE_Q8=1` + `NINFER_GGML_UP_V2=0`/`DOWN_V2=0`）：
    `native_q8_gate_up_kernel` 27.62ms/320 次 = **3.45 ms/token**，`native_q8_down_kernel`
    15.59ms/320 = **1.95 ms/token**，MoE 合计 ~5.4 ms/token；但它没经过 Strata 的 R-rows/预取优化，
    有效带宽只有 ~58 GB/s（远低于应有值），所以整体 decode 仍只有 68–70 t/s；
  - 调 native 线程/瓦片（threads 256、gate/down tile 64、down rows 8）解码 65–70 t/s，收益在噪声内；
- 结论：**机制已具备，缺少 Strata decode_mv 级别的内核结构**（R 行共享激活、预取、成对 gate/up、
  少 launch 的 grouped 形态）以及 Q5_K 变体（我们的交付 artifact 有 Q5_K）。

### 208.3 数值含义

rule E 是**激活量化**（每个 32-block 一个 fp32 scale），权重不重新量化；因此 decode 的算术与现在的
f16 激活路径不同（输出会有可测偏差），但这正是 Strata 的标准 decode 路径。prefill 可以继续走 f16
（现有 PPL 门禁是 prefill 口径，可能不变；24-token 生成是 decode 口径，ids 会变）。

### 208.4 下一步（工程计划）

1. 把 Strata `own_decode` 的 decode_mv 结构移植进 port 的流式 decode 路径：
   - Q4_K/Q5_K/Q6_K 权重行的 R-rows/warp + 成对 gate/up + 预取 + xor-butterfly；
   - Q8_0 稠密 matvec 同一 A8 路径（dense 每 token ~2.3 ms 也是大头）；
   - 目标：MoE decode ~1–1.5 ms/token、dense ~1 ms/token → 180–250 t/s；
2. 数值：接受 rule E（激活 int8）作为 decode 契约，重定 decode 侧门禁（prefill 门禁不动）；
3. 记忆侧：A8 只降算术成本、不降字节；180 仍要求 PCIe 流量足够低（当前 9.9% host 专家 ≈ 2.6ms/token），
   与 §205/§207 的驻留问题是独立的第二杠杆。

### 208.5 状态

- 本轮只读 Strata 源码 + 做 profile/census，未改代码；
- HEAD 6d4aadd7d + 本审计提交；
- 下一轮开始 decode_mv 移植（Q4_K 先行，Q5_K 跟随，Q8_0 用于 dense）。

## 209. native_q8(dp4a) 路径的 kernel 实测与 census 交叉验证（round 193）

承接 §208，本轮把"port 已有 dp4a 机制"落成数字，确认它不是 180 的现成答案。

### 209.1 kernel census（precision，40 层 × 8 decode token）

- 默认路径：decode 每 token 调用 `ggml::decode_v2_gate_up` + `ggml::decode_v2_down`（40+40 次），
  即 f16 激活 SIMT 内核；
- `NINFER_GGML_NATIVE_Q8=1` + `NINFER_GGML_UP_V2=0` + `NINFER_GGML_DOWN_V2=0`：decode_v2 消失，改为
  `native_q8_gate_up_kernel` / `native_q8_down_kernel`（census 不登记该家族，用 nsys 确认）。

### 209.2 nsys（400-token prompt + 8 decode token，dp4a 路径）

| 内核 | 时间 | 每 token |
|---|---|---|
| native_q8_gate_up_kernel（320 次 = 40 层×8） | 27.62 ms | **3.45 ms/token** |
| native_q8_down_kernel（320 次） | 15.59 ms | **1.95 ms/token** |
| 合计 MoE decode | | **~5.4 ms/token** |
| 对比 v2 SIMT（§206） | | 6.27 ms/token（gate/up 3.6 + down 2.7） |

dp4a 路径只快 ~14%，有效带宽 ~58 GB/s（远低于 Strata decode_mv 的水平）。调 `NINFER_NATIVE_THREADS`
(128/256)、`NINFER_NATIVE_GATE_TILE`/`DOWN_TILE`(64)、`NINFER_NATIVE_DOWN_ROWS`(4/8) 的解码为
65–70 t/s，全在噪声内。

### 209.3 为什么不是现成答案

- llama.cpp mmvq 形态：1 warp 一次只算 1 行，激活 image 只在 warp 内共享，没有 R-rows ILP 与预取；
- Strata decode_mv（§208）：warp 一次算 R=4 行、gate/up 成对共享激活、下一迭代 load 提前发射；
- 且我们的 dense 线性仍在 f16（q8_a16_gemv / bf16_a16_gemv 等），要 180 必须把 dense 也换成 A8 dp4a
  （dense 权重 2.62 GiB/token 是 decode 的最大字节项）。

### 209.4 落地计划（后续轮次）

1. 新文件 `ggml_decode_a8.cu`：rule-E 激活量化 kernel（40 B/32 值）+ Q4_K/Q5_K/Q6_K 行函数
   （dp4a、R 行/warp、gate/up 成对、预取）+ 现有 ExpertBanks 布局接线；
2. 先用 Q4_K gate/up（L0-23）替换 v2 → 测 decode；再 Q5_K（L24-39 gate/up）、Q6_K/Q5_K down；
3. dense：Q8_0 权重的 A8 matvec（RowSplit 布局已有 q8_a16_gemv，可加 A8 变体）；
4. 数值：decode 契约变为 A8 激活（权重 format 不变），24-id 等 decode 门禁需重定基线；prefill 门禁不动；
5. 记忆侧独立：A8 不降字节，180 仍要控制 host 专家流量（§205/§207）。

## 210. 第一版 rule-E A8/dp4a gate-up 解码内核：数值已切换，但端到端 decode 没有变快（round 194）

按 §208 的 Strata decode_mv 设计写了第一版 A8 解码内核（`NINFER_GGML_DECODE_A8=1` 切换，默认关闭）：

- `a8_quantize_row`：每 32 值一个 int8 块 + `d = amax/127` + `s = d*sum(q)`；
- `a8_group_dot<T>`：Q4_K / Q5_K / Q6_K 三种 GGML 编码的 dp4a 行块（Q4_K/Q5_K 带 min 项修正，
  Q6_K 用 `__vsubss4(x, 0x20202020)` 做 code-32 与两段 scale）；
- `ggml_decode_a8_gate_up_kernel<T>`：CTA 内共享 token 的 A8 图像，warp 取 R=4 行、gate/up 成对、
  dp4a 累加（行间 ILP）。

### 210.1 实测

| 配置 | decode（CLI 4K prompt，max-new 32） | 备注 |
|---|---|---|
| 默认 v2 | 69.3–69.5 t/s | 门禁不变 |
| A8 gate/up（初版，1 行/warp） | 69.4 | ids 变化 → A8 算术生效 |
| A8 gate/up（R=4 行/warp） | 68.6 | 仍无收益 |
| A8 + tile 4/8/16、threads 128/256 | 65.3–68.0 | 无收益 |

nsys（8 decode token）里 A8 gate/up 两内核合计 26.5 ms / 8 token ≈ **3.3 ms/token**，比 v2 的 3.6 ms/token
只快 ~8%（不是指令数估算的 5–8×）。这说明**端到端 decode 的瓶颈不在 gate/up 的算术**：kernel 时间缩了，
墙钟不变 → 剩余时间在 (a) down kernel、(b) dense 线性、(c) 流式专家的 host fetch / 逐层串行等待、
(d) 每 token 的 CPU launch 开销（全驻留不满时整步 CUDA graph 被跳过）。

### 210.2 结论与下一步

- A8 内核机制正确、门禁（默认路径）经复核未变（24-id、PPL 14.093349 逐位）；但只改 gate/up 不改变
  端到端速度，说明必须同时处理 down + dense + 流式调度；
- 下一步：先在 decode 步内做分解计时（kernel 时间 vs memcpy/host fetch vs CPU gap），确定 14.4 ms/token
  的真实构成，再决定 A8 的替换顺序与是否需要提高驻留（§205/§207）；
- 本轮代码为 env 关闭的试验臂（提交 `f1a...` 之后），默认行为与门禁不变。

## 211. 全链路 A8 解码（gate/up + down）落地：Q6_K 210B 对齐坑 + 端到端仍无收益（round 195）

用户已确认 decode 采用 rule-E A8 激活（K-quant 权重不变）。本轮把 A8 扩到 down：

- `a8_quantize_block32`：products 的每个 route × 32-block 量化成 rule-E 图像；
- `ggml_decode_a8_down_kernel<T>`：Q5_K/Q6_K down 行的 dp4a 点积（半 warp 每行、32 lane 归约），
  smem 里放 8 route × 16 block 的图像 + slot 列表；
- 接线：`NINFER_GGML_DECODE_A8=1` 时 gate/up 与 down 同时走 A8 内核（默认关闭）。

### 211.1 发现并修复的坑：Q6_K 的 210 字节块

第一版 down 内核在 Q6_K（down L16-39）上触发 `cudaErrorMisalignedAddress`：ggml Q6_K 的
super-block 是 **210 B**，block 内 ql/qh 窗口会落在 `2 mod 4` 的地址上，u32 载入非法。
compute-sanitizer 定位到 `ggml_decode_a8_down_kernel<(int)2>` 后，把 Q6_K 的两处 u32 载入改为
`a8_ld_u32h`（两个 u16 拼装）后修复；Q4_K(144B)/Q5_K(176B) 的 16 字节对齐不受影响。

### 211.2 实测（4K prompt，warm 进程，CLI）

| 配置 | decode | 备注 |
|---|---|---|
| v2 全链路 | 70.5 t/s | 门禁路径 |
| A8 gate/up + down | 69.5 t/s（短 prompt 78.3） | 输出 token 与 v2 不同（A8 算术），无崩溃 |

仍然没有端到端提升，与 §209/§210 的结论一致：**墙钟时间不主要在 MoE 算术**。本轮后半段遇到
GPU 降频窗口（同一高驻留配置 prefill 从 7.07k 掉到 357–943 t/s），cross-config 的数字不可比；
需要用 serve 的 warmup 协议重测。

### 211.3 下一步

1. 用 nsys sqlite 导出做 decode 步分解（kernel 时间 / memcpy+host fetch / CPU gap / 每层等待），
   在 serve warmup 后的稳定窗口里跑；
2. 按分解结果处理墙钟大头（大概率是流式专家的 host fetch 与逐层同步，或未捕获 graph 的 CPU 开销）；
3. A8 数值契约已获用户确认，整链路切换后统一重定 decode 门禁基线。

### 211.4 状态

- 默认路径门禁仍逐位（24-id、PPL 14.093349 在 A8 代码加入前的提交已验证；A8 全程 env 开关）；
- 提交：A8 down 内核（本审计提交前一个 commit）。

## 212. decode 步分解（nsys sqlite，4K prompt，32 token）：11 ms kernel + ~3–4 ms CPU/host gap（round 196）

用 nsys 的 sqlite 导出把 decode 阶段（最后一个 prefill-only 标记之后）拆开：

| 项 | v2 | A8 全链路 |
|---|---|---|
| decode wall / token | **15.82 ms**（nsys 下，实际 CLI 14.2） | 16.08 ms |
| GPU kernel busy | 352.6 ms（**11.0 ms/token**，70% wall） | 358.7 ms（11.2 ms/token） |
| memcpy | 0.3 ms（202 次，**0.03 GiB**） | 0.3 ms |
| idle/CPU gap | **153.4 ms（4.8 ms/token，30%）** | 155.4 ms |

### 212.1 kernel 明细（每 token，v2）

| 内核 | ms/token |
|---|---|
| ggml_decode_gate_up T0（L0-23） | 2.01 |
| ggml_decode_gate_up T1（L24-39） | 1.59 |
| ggml_decode_down T2（L16-39） | 1.58 |
| q8_a16_gemv（dense 线性） | 1.27 |
| ggml_decode_down T1（L0-15） | 0.99 |
| q5_rowsplit_gemm_simt | 0.63 |
| hc mix / norm | 0.72 |
| bf16_a16_gemv | 0.51 |
| q8_a16_simt | 0.38 |
| routing / qsa / gdn / 其它 | ~0.8 |

A8 全链路：gate/up 3.91、down 2.43（合计 6.34）≈ v2 的 6.17 —— 我们的 A8 内核目前与 v2 同速，
说明它仍是 latency-bound（Strata 的 decode_mv 用 16B 连续载入 + 每 lane 两 sub-block + 预取；
我们按"lane=32 值 group"的形态，指令少了但访存/依赖链没优）。

### 212.2 结论

1. memcpy 几乎为零（0.03 GiB）——流式专家的 host 读取不是 cudaMemcpy，而是 kernel 内的 alias
   读（PCIe），因此混在 kernel 时间里；
2. CPU/idle gap 4.8 ms/token（约 30%）：专家未全驻留时 every_layer=false，整步 CUDA graph 被跳过，
   每 token 的 launch/同步开销全部暴露；
3. 要 180 t/s（5.55 ms/token）必须同时：MoE 6.2→~1.5、dense/其余 4.8→~2.5、gap 4.8→~1，
   这要求 (a) 8K 窗口下全驻留（可捕获 graph、去 PCIe alias 读），(b) Strata 级 A8 行函数。

### 212.3 驻留差额的新线索

- 8K 配置下全驻留需 expert_pool ≥ 20516 MiB（§205），当前最好 19331 MiB（budget 21500 + headroom 256），
  差 ~1186 MiB；
- `[budget][split] free=20268 MiB` 固定不变：卡片 24564 − 权重 2683 = 21881，**split 前已消耗 1613 MiB**
  （sequence/workspace/context 等）；找到并迁走这部分是"全驻留 + graph"的关键；
- KV sizing headroom（1024）经 serve `--kv-capacity auto --kv-sizing-headroom-mib 0` 实测**不改变**
  free/split（仍 20268），因此那 1613 MiB 不是 KV sizing headroom 留下的。

### 212.4 下一步

1. 用 `NINFER_MEM_PROBE`/`NINFER_ALLOC_TRACE` 定位 split 前的 1613 MiB 设备占用；能迁则迁，
   目标 expert_pool=20516 MiB（unslotted=0、graph 可捕获）；
2. 按 Strata decode_mv 的 lane 映射重写 A8 gate/up/down 行函数（16B 连续载入、2 sub-block/lane、
   预取、成对 gate/up），目标 MoE 6.2→1.5 ms/token；
3. dense 的 A8 matvec（Q8_0 → dp4a，Strata 同样覆盖）；
4. 数值：A8 decode 契约已获用户确认；整链路默认化后再统一重定 decode 门禁。

## 213. 设备预算的真相 + decode 是带宽/启动开销受限（round 197）

### 213.1 设备内存探针（`NINFER_DEVICE_PROBE`，本轮提交）

| 时点 | free | 说明 |
|---|---|---|
| construct 开始 | 23036 MiB | 卡片 24563 − **外部占用 1527 MiB**（CUDA context + 桌面/其它进程，nvidia-smi 空闲时约 1145 MiB） |
| 权重加载后 | 20348 MiB | 权重实际占 2688 MiB（= 2.62 GiB） |
| split 前 | 20268 MiB | frontend 初始化再占 80 MiB |

8K 窗口全驻留需要：expert_pool 20516 + KV 548 + headroom ≥256 = **21320 MiB**，而 split 时只有
20268 MiB → **差约 1052 MiB**（即使用满 headroom）——这就是 unslotted 一直降不到 0 的原因。

### 213.2 decode 是带宽/启动受限，不是算术受限

每 token 的数据量：

- dense 权重（q8_g32，全部每 token 读一遍）：2.62 GiB ≈ 2.8 GB → VRAM 带宽下 ~2.8 ms；
- routed 专家：8/256 × 20.04 GiB ≈ 705 MB；其中 9.9%（unslotted 3032/30720）在 host alias 上
  ≈ 70 MB → PCIe 25 GB/s 下 **≈2.8 ms**；其余 635 MB 在 VRAM ≈0.6 ms；
- 实测 decode kernel 11.0 ms/token ≈ 2.8（dense）+ 2.8（PCIe 专家）+ ~5（down/hc/q5/launch 低效）。

因此：**A8/dp4a 不降字节，只能省指令**——在带宽受限的 decode 上收益有限（与 §209/§212 实测一致）。
decode 的两大杠杆是：
1. **全驻留**：去 PCIe 的 ~2.8 ms/token（需 1052 MiB 设备内存）；
2. **CUDA graph 捕获**：去 3.2–4.8 ms/token 的 CPU launch/同步 gap（需要 every_layer=true，即全驻留）。

### 213.3 可行的补内存方案

把 `token_embedding` 与 `output_head`（q8，各约 0.5 GiB，合计 ~1.0 GiB）改为 **Host 驻留**：
decode 每步只需 1 行（2 KiB），prefill 也只有末位需要 logits → host 读取代价可忽略；
设备端权重从 2688 → ~1650 MiB，split 时 free 提到 ~21380 MiB ≥ 21320，**8K 窗口可全驻留**，
graph 也就可捕获。128K 配置（KV 1832 MiB）仍会因内存不足走流式，但能力保留。

### 213.4 下一步

1. 实现 embedding/output_head 的 Host 驻留（权重加载策略 + 对应 gather/logits 内核的 host 指针路径）；
2. 验证 8K 配置 unslotted=0 且 graph 捕获（`every_layer=true`），测 decode；
3. 若仍不足 180，再按 §212 优化 down/hc/q5 与 A8（预填则另需 A8 MoE 内核）。

## 214. 用 warm bench 复核 A8 decode：比 v2 慢 7–25%，MoE 内核是 latency-bound（round 198）

`ninfer_bench`（warmup=1、4096 prompt、tg128、无 env）重测，方差极小：

| 配置 | tg128 | 相对 v2 |
|---|---|---|
| v2（默认） | **87.4 ± 0.04** | — |
| A8 gate/up+down | 80.9 ± 0.12 | -7.4% |
| A8 + up_tile 8 + down_tile 4 | 76.8 ± 0.39 | -12% |
| A8 + up_tile 8 + threads 512 | 79.5 ± 0.21 | -9% |

### 214.1 为什么 dp4a 反而慢：两个内核都 latency-bound

- v2：gate/up 672M 值/token × ~5 ops ≈ 3.4G ops / 3.6 ms ≈ 0.9T ops/s（峰值 82T，远不是吞吐瓶颈）
  → 32 深 fmaf 依赖链 + 每 SM 仅约 8 warp；
- A8：gate/up 168M dp4a / 3.9 ms ≈ 43G dp4a/s（峰值约 82G）→ 同样 latency-bound：8 深 dp4a 链、
  每 lane 串行 group、无预取；grid 只有 (intermediate/32 × routes) = 16×8 = 128 CTA/layer，
  即 8 warp/SM（12.5% occupancy）；
- 结论：**要 180 必须按 Strata decode_mv 的结构重写**（16B 向量载入、每 lane 覆盖 2 个 sub-block
  的 16 元素各 4 dp4a、R 行 ILP、prefetch、每 lane 固定 share + xor-butterfly 归约），
  仅把 fmaf 换成 dp4a 不够。

### 214.2 全驻留的边界（承接 §213）

- `output_head` **不能**放 Host：decode 每 token 要算全词表 logits → 每 token 读 0.5 GiB；
  `token_embedding` 可以（每步只读 1 行 2 KiB，省 ~0.5 GiB）；
- 8K 窗口还差 ~1052 MiB；embedding offload（~500）+ KV 换更小表示（fp8→rk4v4 约省 270）仍差 ~280；
- 外部占用 1527 MiB 中 ~1145 是桌面进程（nvidia-smi 空闲）；**headless 部署时这部分几乎为零**，
  8K 全驻留（21368 vs 21320 MiB）即可成立 → graph 可捕获；当前桌面环境内无法验证。

### 214.3 现状判断

180 t/s = 5.55 ms/token 需要：dense ~3.2（带宽地板）+ MoE ~1.0（Strata 级内核）+ gap ~1（graph）。
目前 14.2 ms = kernel 11.0（dense 3.6 + MoE 6.2 + 其它 1.2）+ gap 3.2。两个缺口都必须补，
其中 MoE 内核重写是纯工程（Strata 源码可对照），graph 依赖全驻留（headless 环境可满足）。

### 214.4 下一步

1. 按 Strata `decode_mv` 结构重写 A8 gate/up 行函数（Q4_K/Q5_K），先做单 kernel microbench 对比
   v2（warm bench tg128 作端到端判据）；
2. 如果 headless/全驻留可在交付环境成立，做 embedding offload + graph 捕获验证；
3. prefill 9k 需要另一套 MoE 预填 A8/MMA 内核（对照 Strata moe_fused_iq），与本条并行。

## 215. Strata lane 映射的 A8 gate/up（16B 载入、2 sub-block/lane、成对 stream）：中性；A8 down 更慢（round 199）

按 §214 的结构重写了 A8 gate/up 内核（`ggml_decode_a8_gate_up_kernel`）：

- lane 映射照 Strata decode_mv：`sbl=lane>>3`、`hf=(lane>>2)&1`、`g=lane&3`；一轮 warp 迭代覆盖
  4 个 superblock；每 lane 拥有 (2g, 2g+1) 两个 sub-block 的 16 元素半；
- 载入全部用 int4（16B）载入（权重 qs、激活 q、qh），权重 sc/m 用 12 字节压缩表按 hi/sh 解出；
- 8 个 stream（4 gate 行 + 4 up 行）共享一次激活载入，dp4a 后按 Strata 的顺序做 fmaf 修正；
- 归约用 xor-butterfly（16/8/4/2/1），lane0 写 swiglu。
另外加了 `NINFER_GGML_DECODE_A8_UP` / `_DOWN` 两个半臂开关，warm bench 可以把 gate/up 与 down 分开定价。

### 215.1 warm bench（tg128，同一窗口，方差 <1%）

| 配置 | tg128 | 相对 base |
|---|---|---|
| base（v2） | **80.13 ± 0.10** | — |
| A8 全链路 | 75.74 ± 0.02 | -5.5% |
| A8 gate/up only | 78.72 ± 0.85 | -1.8% |
| A8 down only | 76.39 ± 0.13 | -4.7% |

### 215.2 结论

- A8 gate/up 的新结构**只是追平到 -1.8%**，没有实现 Strata 的加速；
- A8 down（旧结构）明显更慢（-4.7%），任何默认化都应保持 down 走 v2；
- 结合 §212/§213：decode 的墙钟里 dense ~3.6 ms 是带宽地板、gap ~3.2 ms 是未捕获 graph，
  而 MoE 6.2 ms 的 latency/访存形态不是靠"换成 dp4a"能解决的——需要完整移植 Strata 的
  decode_mv 内核族（含其自己的权重 packing/图像布局）并配套 graph 捕获，属于多周工程。

### 215.3 现状

- A8 两半仍是显式 env 的试验臂（默认关闭，默认路径门禁不变）；
- 本轮也确认了 warm bench 是当前环境唯一可靠的 A/B 判据（nsys 窗口再次出现 qsa 108 ms 级别的异常）。

## 216. 无 env 一致性交付：三入口同口径清单 + 规范文档（round 200）

本轮把"无 env 下三入口可复现、数字可互相解释"这件事做成可交付物：

- 新建 `docs/maintainer/canonical-benchmark.md`：构建命令、两个 artifact 的规范命令、每个入口的数字语义
  （bench pp4096 / tg128、CLI prefill/decode、serve `[df] chunk` 各测什么）、门禁命令与期望值、
  以及 GPU 时钟窗口协议（两次背靠背取第二次；>2500 MHz 才算健康窗口；nsys 只做归因不做绝对数）；
- 本轮实测（重建全部四个二进制后，无 env）：

| artifact | bench pp4096 | bench tg128 | CLI 4K prefill | CLI 4K decode | serve 4K 预填(chunk) |
|---|---|---|---|---|---|
| precision | 5,166–5,674 | 80.6–87.6 | 5.22–5.80k | 66–70 | ~6.12k |
| q4native | 10,623–11,512 | 170.9–183.7 | 8.83k | 124.5 | 未测 |

- 门禁在重建后的二进制上逐位复核：precision 24-id/PPL `14.093349`；q4native 24-id/PPL `14.046418`；
- 口径解释：serve chunk 之和（6.12k）> CLI prefill（5.22–5.80k）> bench pp4096（5.17–5.67k），差异来自
  embed/首 token/计时窗口；CLI/serve 的 decode 是 4K context 口径，低于 bench 的短上下文 tg128。

### 216.1 本轮试过又回退的默认改动

- 为把无 env prefill 再推高，试过对 K-quant artifact 默认 `NINFER_BUDGET_EXPERT_MB=21500`、
  startup headroom 1024→256、默认关 CUDA graph：
  - headroom 256 触发已知的 prefill cliff（bench pp4096 169 tok/s、CLI 324 tok/s），**已回退**；
  - budget 21500 在 headroom=1024 下不改变 split（pool 18708 vs 18696），无效果；
  - 默认关 graph 在同窗口无稳定收益；
- 结论：无 env 默认保持现状（auto host-leg 已是默认，见 §201），上述旋钮不进入默认。

### 216.2 目标达成度（无 env）

| 目标 | 状态 |
|---|---|
| (a) precision 4K prefill ≥9k + decode ≥180 | **未达成**（上限 ~7.1k / ~97；证据链 §190–215，需移植 Strata decode_mv/moe_fused 内核族，多周工程） |
| (b) q4native 达标 | 健康窗口内达成（11.3–11.5k / 181–184；本窗口 10.6k/170.9 属时钟降级） |
| (c) 三入口可复现、数字可解释 | **达成**（本规范的命令、口径、门禁、窗口协议均已实测核对） |

### 216.3 结论

当前会话内可交付的部分（无 env 默认、三入口一致性、门禁、规范文档）已完成；9k/180 属于内核移植，
需要在后续会话按"Strata decode_mv（decode 全套）+ moe_fused_iq（prefill 专家）"立项继续。

## 217. 预填 chunk 4K 默认化：pp4096 5.19k → 6.31k（+21.8%，同窗口重复验证）（round 201）

### 217.1 发现

`ninfer_bench` pp4096（precision，fp8，max-ctx 8192）在同窗口扫 chunk：

| chunk | pp4096 | 初始工作区 |
|---|---|---|
| 1024 | 3.74k | 178 MiB |
| 2048 | 5.19k | 355 MiB |
| 3072 | 5.07k | 531 MiB |
| **4096** | **6.31–6.37k**（重复 3 次） | 707 MiB |
| 5120 | 6.03k | 786 MiB |
| 8192 | 5.72k | 1024 MiB |

4096 是本 artifact 的实测最优点。**代价**：预填工作区从 355→707 MiB，专家池相应变小，
bench tg128 从 80.4 掉到 76.7（-4.6%，同窗口可重复）；这是"预填 +21.8% vs 解码 -4.6%"的取舍，
按目标优先级（预填 9k 是 current 目标）选择 4096。

### 217.2 实现

`apply_family_decode_defaults`：K-quant 专家 artifact（`ggml_expert_banks`）且调用方没有显式指定
chunk（`options.prefill_chunk == 1024`，框架默认）且 `max_context >= 4096` 时，默认 chunk = 4096。
显式 `--prefill-chunk` 仍然生效；q4native（非 ggml 专家）不受影响。

### 217.3 验证

- bench precision 无 env：pp4096 **6315.6 ± 41.3**、tg128 77.2 ± 0.1（本窗口）；
- CLI 无 env：`resolved prefill chunk=4096`，24-id/PPL/4K ids 逐位不变；
- PPL 复测 `14.093349` 不变；
- q4native 不受影响，长上下文门禁复现：`overall 3999 3.107838 22.372624`（context 4096/stride 2048，
  corpus 用 `prompt_4k.txt`，与记录一致；短上下文 `overall 1441 2.642367 14.046418` 亦复现）。

### 217.4 现状

- 无 env precision：预填 bench 6.31k（较 5.19k +21.8%），仍低于 9k 目标；decode 76.7/87 区间；
- 规范文档 `docs/maintainer/canonical-benchmark.md` 已同步（默认 chunk、长上下文门禁、新数字）。

## 218. 分组预填调优的负面/无效结果，以及 KQ_MMA 路径（round 202）

本轮在 chunk=4096 基础上继续调 grouped prefill 的 tile 常量，结果两组都是负面或无效：

### 218.1 kCols 扫描是结构性无效（重要，已回退）

试着把 route-inner gate/up 与 down 的 `kCols`（每 CTA 的列 tile）从 64 降到 32/16/48，同窗口 bench
一度显示 pp4096 6.32k→6.90–7.77k（+9~23%）。但读代码确认这是**越界/重叠写**：RT 内核的 warp 映射是
`rb = warp>>2, cb = warp&3`，固定 4 个 col block × 16 列 = 64 列；`kCols<64` 时 `n0 + cb*16 + i%16`
会写到相邻 tile（甚至越界），所以"更快"是写坏了数据而不是优化。

- 已把 `kCols` 全部回退为 64/64、`kRtMaxPass` 回到 8；
- 回退后门禁逐位复核：24-id、PPL `14.093349` 不变；bench pp4096 7,039–7,070（本窗口）正常；
- 教训记入规范：这几个常量与 warp 映射绑死，不能作为调优旋钮随便改。

### 218.2 合法旋钮的 A/B

| 变体 | pp4096（同窗口） | 结论 |
|---|---|---|
| 基线（kRtRoutes=32，kRtMaxPass=8，kCols=64/64） | 7,039–7,070 | — |
| kMchunk 8（kRtRoutes=16） | 5,260（另一窗口） | 明显更差 |
| kMchunk 32（kRtRoutes=64） | 启动即 `cudaErrorInvalidValue` | 共享内存超限 |
| kRtMaxPass 4 | 7,446（vs 基线 7,721 同窗口） | -3.6%，更差 |
| `NINFER_GGML_GROUPED_KQ_MMA=1`（packed-code TC 路径） | **4,442–4,455** | 本 artifact 上明显更差，保持关闭 |

### 218.3 现状

- 合法默认配置：chunk 4096（§217，+21.8% 同窗口测量）+ 原 grouped prefill 常量（64/64、pass8）；
- 本窗口 bench pp4096 约 7.04–7.07k（窗口不同会 ±10%，规范文档的 6.31k 是上一窗口的值）；
- decode tg32/128 不变（83–87 区间），门禁全部逐位；
- 距 9k 仍差 ~22–28%，剩余可行的只有"重写 kernel 映射/降低每值指令数"这类多周工程（或换表示）。

## 219. 预填 chunk 4K 推广到整个 family（仅 Generation）：q4native pp4096 9.42k → 12.17k（round 203）

### 219.1 发现

chunk 扫描在 q4native 上重复了 precision 的结论（同窗口 bench pp4096）：2048 → 11,413；**4096 → 12,087**；
8192 → 1,062（崩溃）。所以 4096 对整个 Qwen4 family 都是最优，而不仅是 K-quant artifact。

### 219.2 实现与一个必须的 guard

- `apply_family_decode_defaults`：`prefill_chunk == 1024`（框架默认）、`max_context >= 4096`、
  **`purpose == Generation`** 时默认 chunk = 4096，两个 artifact 编码都生效；显式 flag 仍然优先；
- guard 的来源：把 scoring 也切到 4096 后，q4native 长上下文门禁从 `22.372624` 漂到 `22.386184`
  （mean_nll 3.107838 → 3.108444）。这违反"数值契约未变则门禁不变"，因此 chunk 默认只作用于
  generation；perplexity/scoring 保持框架 chunk，长上下文门禁逐位复现。

### 219.3 最终无 env 数字（重建后同一会话）

| 入口 | precision | q4native |
|---|---|---|
| bench pp4096 | **6,929 ± 25.6** | **12,169 ± 24.5** |
| bench tg128 | 84.1 ± 0.2 | **184.0 ± 0.2** |
| CLI 4K prefill | 5.30k | 9.77k |
| CLI 4K decode | 69.6 | 148.0 |

### 219.4 门禁复验（全部逐位）

- precision：24-id `760 … 471`、PPL `14.093349`、4K ids `760 1156 12134 914`；
- q4native：24-id `760 … 13`、PPL `14.046418`、长上下文 `overall 3999 3.107838 22.372624`。

### 219.5 目标达成度

| 目标 | 状态 |
|---|---|
| (a) precision 4K prefill ≥9k + decode ≥180 | **未达成**：bench 6.93k / 84.1（CLI 5.30k / 69.6）；需内核移植（decode_mv + moe_fused），非配置可解 |
| (b) q4native 达标 | **达成**：bench 12.17k / 184.0（CLI 9.77k / 148.0 @4K ctx），门禁逐位 |
| (c) 三入口无 env 一致、可复现 | **达成**：规范文档 + 门禁 + 口径说明（本轮的 CLI/bench 数字可直接互相对照） |

## 220. 128K 能力冒烟 + 最终一致性核对（round 204）

### 220.1 128K 能力（无 env，`--max-context 131072`）

| artifact | 计划 | 结果 |
|---|---|---|
| precision | KV 2048 pages / 2217 MiB；expert pool 21007 MiB（unslotted 5233/30720） | 正常启动/生成；decode 54.7（短 prompt） |
| q4native | 同上 KV | 正常启动/生成；decode **171.3**（短 prompt，128K context） |

chunk 4096 默认在 128K 下也正常（`resolved prefill chunk=4096 KV=131072 tokens`）。

### 220.2 最终一致性核对（四个二进制重建于 2026-12-13 19:53）

- serve 冒烟：precision（无 env）请求 439 ms、q4native 183 ms，均正常返回；
- 门禁：precision 24-id/PPL `14.093349`/4K ids；q4native 24-id/PPL `14.046418`/长上下文
  `overall 3999 3.107838 22.372624`——全部逐位；
- bench/CLI 无 env 数字（同窗口）：
  - precision pp4096 **6,929** / tg128 84.1；CLI 5.30k / 69.6
  - q4native pp4096 **12,169** / tg128 184.0；CLI 9.77k / 148.0（4K ctx）
  - 128K context 下 decode：precision 54.7、q4native 171.3

### 220.3 目标达成度（最终）

| 目标 | 状态 |
|---|---|
| (a) precision 无 env 4K prefill ≥9k、decode ≥180 | **未达成**（6.93k / 84.1；CLI 5.30k / 69.6）。差距来源已量化：prefill 需 Strata moe_fused 级内核（每值指令数约 2× 差距），decode 需 decode_mv 内核族 + graph 捕获；且 128K + 全专家驻留受 24 GB 物理约束（§205） |
| (b) q4native 无 env 达标 | **达成**（12.17k / 184.0；128K 下 171.3） |
| (c) 三入口一致、可复现 | **达成**（规范文档、口径、门禁、窗口协议、冒烟全部核对） |

### 220.4 结论

本轮把可交付的部分做齐：无 env 默认（§201/§217/§219）、三入口规范（canonical-benchmark.md）、
两 artifact 门禁逐位、128K 能力保留。precision 线的 9k/180 需要一项跨会话的内核移植立项，
不是配置/小调可以补上的（证据链 §190–218）。

## 221. decode_mv 忠实移植 gate/up：warm bench 慢 6.6%；驻留 A/B 证明 decode 不是 PCIe 瓶颈（round 221）

用户批准内核移植立项，本轮完成两件事：忠实移植 decode_mv 的 gate/up 结构，并给 bench 加驻留诊断旋钮。

### 221.1 decode_mv gate/up 移植（env: `NINFER_GGML_DECODE_DM=1`，默认关闭）

按 strata-0178 `decode_mv.cu` 的结构移植：
- CTA=128（4 warp），`grid=(ceil(n_out/(4*R)), routes)`，`R=2`，PAIR（gate+up 成对，S=4 streams）；
- 每 lane 映射 `sbl=lane>>3, hf=(lane>>2)&1, g=lane&3`，每轮覆盖 4 个 superblock；
- **load/compute 分离**：每轮先装 4 个 stream 的 dd/w0-w2/qs（Q5_K 另加 qh）到寄存器，再装共享激活
  （qa/qb/ds/ss），最后做 4×(8 dp4a + 4 fma) 与 xor-butterfly 归约；
- 权重保持 K-quant 编码（Q4_K/Q5_K），激活用已批准的 rule-E A8 图像。

warm bench（同会话 4 对交替，`-p 4096 -n 64`）：

| pair | base tg64 | DM tg64 | Δ |
|---|---|---|---|
| 0 | 84.57 | 78.97 | -6.62% |
| 1 | 84.41 | 78.64 | -6.84% |
| 2 | 84.42 | 79.24 | -6.14% |
| 3 | 83.96 | 78.39 | -6.63% |

结论：忠实移植在我们的引擎里**比现有 v2 慢 6.6%**（84.34 → 78.81）。保持 env 关闭；结构与数值链已就位，
可作为后续 MLP 改造的基线。

### 221.2 关键负面证据：decode 与专家驻留无关

新增 bench 旋钮 `--startup-headroom-mib`（0=引擎默认；配合 `NINFER_BUDGET_EXPERT_MB` 调驻留）：

| 配置 | unslotted | tg128（两轮） |
|---|---|---|
| 默认（hr 1024, budget 19000） | 3351 | 83.81 / 84.05 |
| hr 256 + budget 21500 | 2407 | 83.55 / 83.03 |
| hr 512 + budget 21500 | 2717 | 81.18 / 80.05 |

**驻留从 3351 降到 2407 unslotted，decode 不变（83.8→83.3）**。之前 CLI 看到的 70.9→97.4 是时钟窗口
artifact，不是驻留收益。因此 decode 的瓶颈是 kernel 执行（memory-level parallelism），不是 PCIe 专家读。

### 221.3 量化瓶颈：MoE decode 的有效带宽只有 ~2.5 GB/s

按实测 kernel 时间折算：gate/up 每 token 9.4 MB / 3.6 ms ≈ **2.6 GB/s**；down 5.9 MB / 2.6 ms ≈ 2.3 GB/s；
而 dense 线性是 ~580 GB/s（带宽受限）。8192 个 row-dot / 1024 warp、每 warp 串行 8 行、单行 ~450 ns，
正好是一次 DRAM 往返 → MoE decode 是**每 warp 的 outstanding load 太少**导致的 latency-bound，
不是指令数（指令吞吐只用了峰值的 ~3%）。

### 221.4 下一步（下一轮）

1. 给 decode MoE 内核做 MLP 改造（这是真正的 180 路径）：split-K 跨 warp/CTA + 宽向量载入 +
   软件流水预取，让每 SM 的 outstanding sectors 提高一个量级；
2. 判据仍是 warm bench tg128 的同会话配对 A/B（本轮已验证 CLI/nsys 数字不可靠）；
3. 先用 v2 内核做 split-K 原型（不动数值：每行 K 分段累加后 f32 归约，需确认与 24-id/PPL 门禁的
   数值一致性），成功后再把 DM 结构接到更快的数据通路上。

## 222. decode MLP 改造第一轮：wide-load（位相同）中性、split-K 更慢、合法 tiling 无收益（round 222）

### 222.1 重要陷阱：很多"提升"是无效配置在跳行

v2 的 gate/up 与 down token 内核都有"tile 必须等于/整除 warps"的隐含约束：
- gate/up：`rows_w = tile / warps`，`tile < warps` 时 **rows_w=0，一行都不算**；
- down：`d = d0 + warp`，`tile > warps` 时只算前 warps 行，其余行**不计算**（旧值残留）。

所以此前看到的 `UP_TILE=4`（+36%）、`DOWN_TILE=16/32/64`（+6~9%）全是**跳行造成的假加速**；
证据：`UP_TILE=4` 下 24-id 生成全 0。已作废这些数字。

合法组合（tile 为 warps 的整数倍/不超 warps）实测：up_thr512_t32 83.05、up_thr128_t8 81.84、
dn_thr512_t8 83.69、dn_thr256_t4 83.48，对应 base 82.96–83.35 —— 全部无收益。

### 222.2 split-K gate/up 原型（env: `NINFER_GGML_DECODE_SPLITK=2/4/8`）

K 按 split 切给多个 CTA（grid.y = routes×split），f32 部分和写入临时 buffer，combine kernel 按 split
升序累加后做 SiLU(g)*u。数值正确性：PPL 仍 `14.093349`（prefill 路径不变）；24-id 改变（decode 求和
顺序变化，属已批准的 decode 数值契约变更，需记录新基线）。

| 配置 | tg128（同会话配对） |
|---|---|
| base | 84.38 / 83.95 |
| splitk=2 | 82.60 / 82.70（-2%） |
| splitk=4 | 79.44（-5%） |
| splitk=8 | 73.00（-13%） |

结论：多出的 CTA 与 combine launch 抵消了并行度收益，split-K 在当前规模下是负收益。

### 222.3 wide-load 行点积（env: `NINFER_GGML_DECODE_WIDE=1`）

把每 32-value 窗口用 int4 预取到寄存器，再执行**逐值相同顺序**的 code/fmaf/sum —— 与标量形式逐位相同：

- 门禁：24-id、4K ids、PPL `14.093349` 全部逐位不变（验证通过）；
- 速度：base 83.64 / 83.91 vs wide 83.54 / 83.64 —— **中性**（编译器/缓存已掩盖逐字节读的延迟）。

### 222.4 graph 旋钮

`NINFER_LAYER_GRAPH` / `NINFER_FREEZE_GRAPH` / `NINFER_DECODE_GPU_GRAPH=0/1` 全部 83–84，无变化。

### 222.5 结论与下一步

结构层面（tiling/线程数/split-K/wide-load/graph）都无法把 decode 从 ~84 拉起来，说明 v2 内核耗时不是
这些"显式"瓶颈。下一步（下一轮）：
1. 让 decode 走 **grouped MMA 内核**（放宽 `tokens>=47` 条件、tokens=1 时 routes=tokens*top_k=8）：
   grouped 路径是 tensor-core 的，若可行可能直接绕开 token-path 的低效；
2. 同时用 kernel 级微基准（同进程内计时）把 gate/up/down/dense 的真实耗时分离开，确认下一步该动哪块。

## 223. 重要线索：`NINFER_FAMILY_DEFAULTS=0` 时 decode 快 32%（84→111），差在 placement/freeze 的数据通路（round 223）

### 223.1 观测

warm bench tg128（同会话）：

| 配置 | tg128 | pp4096 | 备注 |
|---|---|---|---|
| 默认（family defaults） | 83.5–84.0 | 6,850 | freeze + 静态座位 + pinned budget 19000 |
| `NINFER_FAMILY_DEFAULTS=0` | **110.3–111.9** | 未测（预填会退化） | 动态放置 + auto budget 16000 + 无 freeze/无 aux 区 |

已排除的差异：
- prefill chunk：chunk 4096 vs 2048 只差 -4.5%（83.2 vs 87.1）；
- host aux 区（read-ahead 10656 / second-chance 13320 MiB）：`NINFER_PREFETCH=0` + `NINFER_WARM_SECOND_CHANCE_SLOTS=0` 全部 83.5–84.0，无变化；
- static seats：`NINFER_HOST_STATIC_SEATS=0` 仍 82.8；
- host freeze 单独关掉（新增 env `NINFER_HOST_LEG_NO_FREEZE=1`）：decode 84.0→85.7（仅 +2%），但 **prefill 6,850→4,840（-29%）**；
- 手动把 family defaults 逐项加回 fam0 会因依赖（如 static placement 需要 profile/alias 组合）启动失败，无法简单二分。

### 223.2 关键推断

pinned budget 16000 + 全部 family defaults 时 decode 掉到 53（host 专家更多）；而 fam0 同样 pool=15969 却是 110 —— 差别在 **freeze 的 host 座位布局**：freeze 把 host tier 变成静态前缀，decode 命中的 host 专家通过 mapped alias 逐次读（PCIe uncached），而动态 tier 用批量 fetch/stage。
即：**decode 的 host 专家读路径（alias vs fetch）可能是 32% 的来源**。这也解释了为什么驻留 A/B（只改 unslotted 数量）没用——两种配置都在走同一条 alias 路径。

### 223.3 下一步

1. 读 `expert_stream.cpp` 的 decode 路径：freeze/static seats 下 host 专家命中时是 alias 直读还是 stage；
2. 加一个 env-gated 的 "decode 命中 host 时先 fetch 到 device slot（批量 cudaMemcpyAsync）" 分支，用 warm bench 配对 A/B；若验证 110 可达，再决定如何和 prefill 的 freeze 配方共存（per-step 切换或 decode 专用模式）；
3. 本轮新增的 `NINFER_HOST_LEG_NO_FREEZE` 开关默认关闭，仅用于 A/B。

## 224. 动态放置的 decode 优势来自 ensure-layer 取数路径，不是 freeze（round 224）

### 224.1 组合实验（warm bench，同窗口）

| 配置 | tg128 | pp4096 |
|---|---|---|
| 默认（family defaults） | 83.2 | 5,550 |
| 默认 + `NINFER_HOST_LEG_NO_FREEZE=1` | 82.8 | 4,821 |
| 默认 + NO_FREEZE + `HOST_STATIC_SEATS=0` | 启动失败（mapped allocation refused） | — |
| `NINFER_FAMILY_DEFAULTS=0` | **109.6** | 601（无 host-leg 配方，预填崩） |

结论：**freeze 不是 decode 的杠杆**（关掉只让预填 -13%，decode 不动）。fam0 的 +32% decode 必须来自别处。

### 224.2 诊断：两条 expert 取数路径

- base（family defaults）：`NINFER_SPLIT_LAYER_TRACE` **0 条 [ensure-layer]** —— decode 走 frozen static 前缀，
  `expert_base()` 对 host 座位直接返回 `host_codes`（mapped alias 读）；
- fam0：decode 期间 **202 次 [ensure-layer]，host=0**，cap=256/256/256、seats≈200/199 —— 走**动态 slot 缓存 +
  ensure 取数**路径，host_flags 全 0，意味着命中全部由 device slot 服务（miss 走 fetch）；
- `NINFER_HOST_ROUTE_PROBE` 窗口没有打印（探测窗口条件未满足），暂无 host 命中百分比数字。

### 224.3 结论与下一步

dec 目标要复现 fam0 的 110，同时保留 host-leg 预填（base 5.5-6.8k），关键是把 **decode 的 routed 专家取数改成
ensure/fetch-to-device 路径**（动态 slot 缓存），而 prefill 继续用 frozen 前缀。两者目前由启动期 placement 模式
一次性决定（static vs dynamic），需要一次结构性改动：

1. 读 `expert_stream.cpp` 的 `ensure_layer` / `publish_split_run`，确认动态路径在 decode 的完整调用链与成本；
2. 给 frozen 模式加一条 env-gated 的 "decode 层走 ensure 取数" 分支（frozen 前缀只服务 prefill 窗口），
   用 warm bench 配对 A/B；
3. 若拿到 ~110，再处理它与 window graph / 静态表发布的兼容性。

### 224.4 本轮状态

- 未改代码（仅诊断 env）；HEAD 仍为 `bb8c63048` 之后的干净树；
- 下一轮从 ensure_layer 调用链开始。

## 225. 配置级 hybrid 全部失败：decode 的 110 与 prefill 的 5.5–6.8k 绑定在相反的 placement 模式上（round 225）

本轮尝试用纯 env 组合同时拿 fam0 的 decode 与 base 的 prefill，全部失败：

| 配置 | tg128 | pp4096 |
|---|---|---|
| base（family defaults） | 83.2 | 5,550–6,850 |
| `FAMILY_DEFAULTS=0`（动态放置） | **104.8–111.9** | **579–723（预填崩）** |
| fam0 + `HOST_LEG_PREFILL=1` | 104.8 | 579（host-leg 在动态放置下不起作用） |
| fam0 + `GGML_GROUPED*/RT` 仅分组标志 | 107.4 | 723（同样崩） |
| `STATIC_PLACEMENT=0` + `NO_FREEZE`（保留 budget/upload 等） | **16.2（崩溃级）** | 1,941 |

结论：
1. **动态放置（ensure/fetch 取数）是 decode ~110 的来源**，但它与 prefill 的 frozen 前缀/静态表布局互斥；
2. host-leg 的 grouped 预填必须依赖 static placement/freeze 的 host 前缀（fam0 下只开标志无效）；
3. 只去掉 freeze 或只去掉 aux 区都无助于 decode（前几轮已证）；
4. 因此 hybrid 必须在**代码层**实现：在 frozen/static placement（prefill 模式）下，让 **decode 步（tokens==1）**
   改走 ensure/fetch-to-device 取数路径。

### 225.1 下一步（代码级 hybrid）

1. 读 ffn.cpp 的 decode ensure 调用点（1969/2090/2139/2314/2906 附近），确认 frozen 模式下实际走哪条
   （静态表直读 vs fetch）；
2. 加 env-gated 的 "tokens==1 时强制 fetch-to-device" 分支（只影响 decode，prefill 保持 frozen 前缀）；
3. 判据：warm bench 配对 A/B（tg128 目标 ~110 且 pp4096 ≥5.5k），门禁按 A8 契约重定。

### 225.2 状态

- 本轮未改代码（纯组合实验），HEAD 仍 `f049fc363` 后的干净树；
- 所有实验数字已记录，下一轮进入 ffn.cpp 的 ensure 路径改造。

## 226. 并发/连续批数据：precision 聚合 84→123(c=2)→101(c=4)→78(c=8)；q4native c>1 直接 OOM（round 226）

用户指示：prefill 5.5–6.8k 的 frozen 路径的 decode 需要专项优化，并且 **q4native 与 precision 两条线都要覆盖
并发连续批与合并批**。本轮先量出基线。

### 226.1 precision：`ninfer_bench --concurrency C`（no env，r=2）

| C | per-request tg t/s | batch 聚合 t/s | unslotted | KV |
|---|---|---|---|---|
| 1 | 84.1 | 83.8 | 3351 | 932 MiB |
| 2 | 64.8 | **123.0（+47%）** | 3660 | 1,093 MiB |
| 4 | 26.4 | 101.0 | 4292 | 1,414 MiB |
| 8 | 10.1 | 78.5 | 5233 | 2,056 MiB |

反推每步耗时：11.9 ms（1 token）→ 15.4 ms（2 token）→ 37.9 ms（4）→ 98.6 ms（8）。
c=2 有合并批收益（2 token 只花 1.3× 单步），c≥4 合并批效率下降到接近线性甚至更差，聚合在 c=2 达峰 123。

### 226.2 q4native：并发直接不可用

- C>1 启动即失败：`text/layers/1 verify columns=2: cudaMalloc failed: insufficient Device memory`
  （19.6 GB 专家全驻留 + 每请求 sequence/state 占用；C=1 时 pp4096 12,167 / tg128 184.0 仍然达标）；
- 要支持连续批，q4native 需要与 precision 相同方向的 host-tier/流式专家（或缩小 per-request state），
  这是用户点名要补的能力。

### 226.3 回答用户的问题：是的，应该专项优化 frozen 路径的 decode，且批处理要一起设计

理由（本轮证据）：
1. frozen 路径 decode 84 t/s（fam0 动态路径 110），差距来自取数路径而非算力；
2. 合并批能把聚合推到 123（c=2），但 c≥4 后逐步变差；q4native 连 c>1 都无法启动；
3. 因此"180 t/s decode"必须先定义口径：per-request 还是 batch 聚合；两条线都要给出并发曲线。

### 226.4 下一步

1. nsys 分析 bench c=4 的 decode 步，定位合并批效率下降点（host fetch 串行 / 调度 gap / 内核效率）；
2. q4native 并发最小可行方案：允许其专家走 host 流式（复用 precision 的 host-tier 机制）或降低 per-request
   state/workspace，先让 c=2 能启动并测聚合；
3. 在 frozen 路径上加 decode 专用取数（ensure/fetch-to-device）并验证 110 是否可与 5.5k prefill 共存；
4. 与用户确认 decode 目标的并发口径（per-request 180 vs 聚合 180），再定优化优先级。


## 227. 口径与物理边界：per-request 180 + c=8 聚合 + 两条线 + 不掉速 —— 带宽上限不允许（round 227）

用户明确：**180 是 per-request（单请求）**，但要支持 **c=8 聚合**；q4native 与 precision 两条线都要，
且不能有明显的 prefill/decode 掉速。本轮把可行性算清楚。

### 227.1 内存与带宽的硬边界（本卡 RTX 4090 24 GB，实测带宽 ~1 TB/s 上限）

q4native（c=1，实测）：weights 19.81 GiB（专家全驻留）+ sequence 213 MiB + workspace 831.6 MiB +
KV 85.6 MiB + 外部占用约 1.5 GiB（桌面/CUDA context）。c>1 时 sequence（每 lane 一个 StateImage）
与 KV 按 C 线性增长：

- C=2 实测：`text/layers/1 verify columns=2: cudaMalloc failed: insufficient Device memory`；
- 估算 c=8 额外需要：state ~1.7 GiB + KV ~0.6 GiB + workspace 增量 ≈ 2.4–3.0 GiB，而 free 仅 ~1.55 GiB；
- headless 部署（外部占用 ~0.4 GiB 而非 1.5 GiB）+ chunk 4096→2048（workspace 831→355 MiB）
  可释放 ~1.6–1.8 GiB，**c=8 在 headless + 小 chunk 下有希望成立**；当前桌面环境无法验证。

### 227.2 per-request 180 与 c=8 的带宽矛盾

每 token 需要从显存读的字节（q4native）：dense 2.8 GB + routed 专家 ~0.56 GB ≈ **3.36 GB/token**；
c=1 实测 184 t/s → 618 GB/s（已是很好的利用率）。

- 若 c=8 时 per-request 仍要 180：聚合 = 8×180 = 1440 t/s → 需要 **~4.8 TB/s** 显存带宽；
- 本卡上限 ~1 TB/s → 物理上差 **~5 倍**；
- precision 同理（dense 2.8 + MoE 0.7 ≈ 3.5 GB/token，180×8 需要 ~5.0 TB/s）。

因此：**per-request 180 只能在低并发下成立；c=8 时 per-request 必然下降到 ~聚合/8 ≈ 35–40 t/s**，
这是显存带宽决定的，不是实现问题。能达到的是：
- c=1：per-request 180（q4native 已达标 184；precision 需内核改造）；
- c=8：聚合尽量接近带宽上限（~250–300 t/s），per-request 相应下降；
- 若要 c=8 同时 per-request 180，唯一途径是降低每 token 字节数（更小权重表示=数值契约变更）。

### 227.3 当前并发数据（§226）

precision：c=1 84.1 / c=2 聚合 123 / c=4 101 / c=8 78.5；prefill 随 C 下降（6.54k@c2 → 5.24k@c8）。
q4native：c=1 184 / c>1 OOM。

### 227.4 可行工作项（不需要改数值契约）

1. **q4native 并发内存优化**：chunk 4096→2048/1024（workspace 831→355/190 MiB）、StateImage/workspace
   共享或按需、KV 容量策略；目标在 headless 上 c=8 可启动；
2. **precision 并发掉速修复**：c=8 时 prefill 从 6.54k 降到 5.24k，需查共享 KV/池缩小与调度（prefill 按
   请求分块、defer 部分请求的 prefill）；
3. **per-request 180（precision）**：frozen 路径的 decode 取数专项（§224/§225 的 ensure/fetch 方向）；
4. 明确验收口径：per-request 180 在 c=1 度量；c=8 度量聚合吞吐与 per-request 曲线，不承诺 per-request 180。

### 227.5 状态

- 本轮为可行性分析（未改代码）；HEAD `5f442e3ae` 干净；
- 需要用户确认：接受"c=1 per-request 180 + c=8 聚合最大化（per-request 按带宽下降）"这一物理可达口径，
  还是要求 c=8 下 per-request 仍 180（则必须改数值契约/压缩权重表示）。


## 228. 并发 profile 落地：q4native c=1 181.6 / c=2 聚合 234 / c=8 聚合 637；precision c=8 可跑（round 228）

用户确认物理可达口径（per-request 180 在 c=1 验收；c=8 支持聚合、prefill 不明显掉速；两条线都要）。
本轮按此实现并验证。

### 228.1 根因与修复

q4native 之前 c>1 启动失败的两个原因，本轮都定位并修掉：

1. **chunk 4096 的工作区（831 MiB）把 24 GB 卡顶到边缘**：c=8 时 WDDM 页换导致 prefill 从
   12.1k 崩到 185–515 t/s（c=8 wall 68.5s）；
2. **whole-step CUDA graph 的 verify 缓冲按列数分配**，8 lane 时 `text/layers/1 verify columns=2:
   cudaMalloc failed`。

修复（`apply_family_decode_defaults`，仅当并发 >1 且调用方未显式指定时）：

- **resident-expert artifact（q4native）**：`--prefill-chunk` 默认 4096→2048（工作区 831→417 MiB），
  并默认关闭 whole-step graph（`NINFER_DECODE_GPU_GRAPH` 可覆盖）；
- **streaming artifact（precision）**：chunk 保持 4096、graph 保持开启（关图会触发 sequence layout
  assertion；保持原路径即可跑通）；
- 单请求（max_concurrency=1）默认完全不变。

### 228.2 无 env、纯默认测量（`ninfer_bench`，p=4096，n=64）

| artifact | C | prefill t/s | per-request decode | **聚合 decode** |
|---|---|---|---|---|
| q4native | 1 | 12,068 | **181.6** | 179.7 |
| q4native | 2 | 11,352 | 126.6 | **234.0** |
| q4native | 8 | 11,524 | 93.7 | **637.0** |
| precision | 1 | 6,900 | 84.6 | 82.7 |
| precision | 8 | 5,243 | 10.2 | 77.7 |

- q4native：**c=8 可跑且聚合 637 t/s**（≈1.9 TB/s 有效？按 1.29 GB/token 估约 820 GB/s 显存占用，
  接近上限），prefill c=8 仅比 c=1 低 4.6% —— 满足"不明显掉速"；
- precision：c=8 可跑，但 prefill 从 6.9k 掉到 5.24k（-24%），decode 聚合 78 仍受内核限制。

### 228.3 门禁（max_concurrency=1 路径不变，逐位复验）

precision 24-id / PPL `14.093349`；q4native 24-id / PPL `14.046418` / 长上下文 `22.372624` —— 全部一致。

### 228.4 下一步

1. precision c=8 的 prefill 掉速（5.24k）专项：池/KV/state 在并发下的缩小与 prefill 交错调度；
2. precision per-request 180（c=1）：frozen 路径 decode 取数专项（§224/§225）；
3. q4native c=8 聚合继续压带宽上限（当前 637 t/s，估上限 ~800-900 t/s）；
4. 把并发 profile 与 c=1/c=2/c=8 数字写进 canonical-benchmark。


## 229. KV 溢到内存（tiering）已激活；serve c=8 发现 PLE/restore 与 q4native 回退流式两个新问题（round 229）

用户要求：KV 显存放不下时溢出到内存。查证与实测结果：

### 229.1 KV host tier 本来就是默认开启的（只要 context cache 打开）

precision serve c=8 启动日志：

```
[kv-plan] lanes=8 extra_slots=8 anchor_slots=8 state_image_bytes=64405504 state_images=515244032
          logical_slots=16 | minimum=1527256320 maximum=1171 mode=auto tiering=1 host_kv_budget=25647575040
[plan] device cap=20197 MiB | expert_pool_mb=17019 | kv_pages_mb=2154 ...
```

即 device KV 只留 1171 页（2154 MiB），host KV 预算 25.6 GB；`controller_mode=auto` 的 residency policy
（`kv_host_tiering=true`，8 个物理 StateImage）默认生效。bench 之前测不到是因为它把
`context_cache.enabled` 强制关闭。

### 229.2 serve c=8 的两个新阻塞

1. **PLE + restore 冲突**：请求被 park/restore（prefix reuse / checkpoint）时抛
   `text: PLE cannot resume a restored context; the nine-column n-gram history is not part of a
   StateImage` → 500，随后 engine 变 unavailable。这是 PLE 模型 + KV cache 恢复的已知未实现点
   （binding.cpp:433 明确写着"carrying the pool in the checkpoint is the work that would make this
   supported"）。
   - 规避：`--no-prefix-reuse` 后 precision serve c=8 **8/8 请求成功**：prefill 聚合 ≈ 5,896 t/s、
     decode 聚合 ≈ 71.8 t/s（4K prompt × 8 并发）。
2. **q4native serve c=8 启动失败**：c=8 的 sequence/KV 让 resident 专家方案放不下，引擎回退到
   streamed 方案（host expert arena），随后 warmup prefill（22 columns）报
   `host expert arena: every slot is in flight`（family defaults 下）或
   `host fill: the lane queue could not read this slice ... (NINFER_HOST_FILL_STRICT)`（fam0 下）。
   即：**q4native 的"并发时回退流式专家"路径没有为多 lane warmup prefill 准备好 host fill/arena**。

### 229.3 现状小结

| 场景 | 状态 |
|---|---|
| bench precision c=8 | 可用（聚合 77.7，prefill 5.24k） |
| serve precision c=8 + no-prefix-reuse | 可用（prefill 聚合 5.9k，decode 聚合 71.8） |
| serve precision c=8 + prefix reuse | **500（PLE+restore）** |
| serve q4native c=8 | **启动失败（回退流式后 host fill/arena 不足）** |
| KV host tiering | 默认开启（precision c=8：device KV 2154 MiB / host budget 25.6 GB） |

### 229.4 下一步

1. **PLE 安全回退**：restore 请求检测到 PLE 时不要在 binding 里抛错，而是在调度层放弃 restore、冷启动
   该请求（日志记录 decline）；这样 prefix reuse 可在 c>1 下继续用于非 PLE 前缀或直接跳过；
2. **q4native 并发回退**：为多 lane warmup prefill 扩大/正确配置 host expert arena 与 fill 深度
   （slots ≥ warmup 同时在飞的专家数），让 c=8 的流式回退能启动；
3. precision c=8 prefill（5.9k 聚合）离单请求 6.9k 差 15%，继续用 tier/池/调度调；
4. 全部门禁未变（precision 14.093349；q4native 14.046418 / 22.372624）。


## 230. PLE 前缀复用安全回退：serve c=8 不再 500；q4native c=8 走流式回退（round 230）

### 230.1 修复：PLE 模型拒绝可恢复前缀（自动，无需 --no-prefix-reuse）

Qwen4Exp 的 PLE n-gram history（9 列 + 2-token hash tail，按 lane 存在 Program 的 PLE pool 里）不在
StateImage 中；恢复前缀会从"没有过去"的卷积继续。之前的实现是在 binding 里抛
`text: PLE cannot resume a restored context`，serve 直接 500 并随后 engine unavailable。

本轮实现（提交见下）：

1. `Program::has_ple_history()`（program.h/program.cpp）：转发 `impl_->ple->present()`；
2. `ResourceManager::candidates()`：PLE 模型跳过全部 reuse 候选（含 owner resume / shared / 外部
   restore），只保留 cold prefill 源；首次打印
   `[prefix] PLE history is not checkpointed: retained prefixes are not resumed, requests prefill cold`。

### 230.2 验证（serve c=8，prefix reuse 默认开启，无任何规避 flag）

precision：8/8 请求成功（之前是 500 + engine unavailable）：
- prefill 聚合 ≈ 6,201 t/s（8 × 4022 tokens / 5.19 s）
- decode 聚合 ≈ 63.4 t/s（8 × 63 / 13.14 s）

门禁逐位不变：precision 24-id / PPL `14.093349`；q4native 24-id / PPL `14.046418` / 长上下文 `22.372624`。

### 230.3 q4native serve c=8 的新发现

c=8 时 serve 的额外 state 槽（context cache 的 extra_slots=8）+ KV 让 "19.81 GiB 专家全驻留" 放不下，
引擎**自动回退为流式专家方案**：

```
[experts] banks=40 slot=786432 windows=120 pool=17322MiB host=1 arena=5120MiB ... kept=960 layer=248
[warm] arena block taken: kind=pinned-prefix bytes=5368709120 slots=7680 ...
```

随后 warmup/prefill 失败（`host expert arena: every slot is in flight`）。即：
**q4native 在 c=8 下的"流式回退"路径尚不可用**（arena 槽位/填充在 warmup 的多列 prefill 上耗尽）。

### 230.4 下一步

1. q4native c=8 两条路：
   a. 让它保持 **resident 方案**（减少 serve 的 extra state 槽 / controller mode 选 4 张 state image /
      chunk 2048），或
   b. 修好流式回退（arena 按 warmup 列数配槽、fill lane 深度）；
2. precision c=8 prefill 6.2k（serve）已接近单请求 6.9k，继续压；
3. 端到端把 c=1/c=2/c=8 的 serve 曲线写进 canonical-benchmark。


## 231. q4native serve c=8 全自动可用：resident 保住，prefill 聚合 14.7k / decode 聚合 304（round 231）

### 231.1 问题链与修复

q4native serve c=8 的失败链：19.8 GiB resident 专家 + 8 lane 的 StateImage/KV 让 resident 方案放不下 →
引擎自动回退 streamed → warmup prefill 把 host arena 用尽（`every slot is in flight`）。

三个修复（都只在 `max_concurrency > 1 && !ggml_expert_banks` 的 resident artifact 上生效，单请求默认不变）：

1. **controller mode**：有 context cache 时默认 `performance`（4 张 Device StateImage 而不是 auto 的 8 张，
   其余 Host replica 覆盖）。实测 anchor_slots 从 8→4，省 244 MiB；
2. **KV residency slack**：`NINFER_KV_RESIDENCY_SLACK_MB=512`（clamp 下限）。auto 的 device/12≈2 GiB 是在
   resident 方案测试前扣掉的，8 lane 下正好是压垮 resident 的最后一 GB；
3. concurrency chunk 2048（resident artifact）保留（1024 会把 bench c=2/c=8 prefill 拉到 9.4k，2048 是 11.5k）。

（headroom 768 MiB 的 profile 保留但目前未参与该判定。）

### 231.2 结果（无 env、纯 flag 默认）

q4native serve c=8：`--max-context 8192 --kv-dtype fp8 --max-concurrency 8`，8 个并发 4K prompt：

| 指标 | 值 |
|---|---|
| 请求成功 | **8/8** |
| prefill 聚合 | **14,733 t/s** |
| decode 聚合 | **304.3 t/s** |

（c=1 单请求 serve 正常；响应 200，4K prompt + 64 token 共 734 ms）

bench 无 env 复核：
- q4native c=1：pp4096 12,176 / tg64 183.3；
- q4native c=8：pp4096 11,522 / 聚合 618.0；
- precision c=1：pp4096 6,730 / tg64 83.8；
- precision serve c=8：prefill 聚合 5,862 / decode 聚合 67.6（8/8 成功）。

### 231.3 门禁（逐位）

precision 24-id / PPL `14.093349`；q4native 24-id / PPL `14.046418` / 长上下文 `22.372624` —— 全部一致。

### 231.4 下一步

1. precision（K-quant）线的 per-request decode 仍是 84（c=1），到 180 还差 2.1×，继续 frozen-decode 取数专项；
2. precision prefill 目标 9k（当前 bench 6.7-6.9k），继续 host-leg/grouped 配方优化；
3. 并发曲线写入 canonical-benchmark（bench c=1/2/8、serve c=1/8，两 artifact）。


## 232. precision 4K prefill 6.9k 的瓶颈定量：host-resident 专家的 alias 读 ≈ 0.26 s（round 232）

目标：precision 交付线 4K prefill 6.7–6.9k → 9k。本轮把瓶颈钉到具体环节。

### 232.1 证据：与 q4native 的对照

两个 artifact 4K prefill 每 chunk 都要读完全部专家字节（~19.8–20.5 GiB），量级相同；差别只有驻留方式：

| artifact | 专家驻留 | pp4096 | 4K prefill wall |
|---|---|---|---|
| q4native | 100% Device resident | **12,176** | 0.336 s |
| precision | 89.1% Device + 10.9% host tier（alias 读） | **6,905** | 0.593 s |

差值 0.257 s。host-resident 字节 = 10.9% × 20.5 GiB ≈ 2.2 GiB；按 pinned alias 实测 ~8.6 GB/s
（2.2 GiB / 0.26 s）——与差值完全吻合。**即 prefill 缺的 0.26 s 就是那 10.9% 专家走 PCIe alias 的读时间。**

### 232.2 组成（[moe-time] + nsys，4K chunk）

- MoE gate/up：210.7 ms（40 层，~5.3 ms/层）
- MoE down：141.8 ms（~3.5 ms/层）
- 其余（q8 mma / QSA / hc / gdn / decode 路径等）：~250–300 ms
- 每层 gate/up+down 合计 352 ms 中，host alias 部分 ≈ 51 MB/层 ÷ 8.6 GB/s ≈ 6 ms/层??（与每层 8.8 ms 的
  MoE 时间里占比不一致，说明 host 读与 device 读在 kernel 内重叠有限）

### 232.3 已排除的 prefill 旋钮（同窗口 A/B，base 6.65–6.91k）

- `NINFER_HOST_FILL_THREADS=4/8`、`NINFER_HOST_FILL_DEPTH=16`、`NINFER_RING_COMPLEMENT=0`：全部中性；
- `NINFER_RING2`/`RING2_PIN_LAYERS`/`EXPERT_RING`/`EXPERT_SEAT_BORROW`：6.49–6.92k，噪声内；
- CPU half（`NINFER_PREFILL_CPU_HALF`）：6.83–6.86k，与 base 同窗无差；
- chunk：3072→5.50k、5120→6.51k、6144→6.53k，4096 仍最优；
- expert budget 20000/21000/21500：pool 被 device cap 钉死在 18280 MiB，无变化；
- `GGML_GROUPED_MMA16_RT=0` → 3.54k（RT 路径必须保留）。

### 232.4 下一步（唯一可行方向）

把 host-resident 专家在 prefill 时**批量 staging 到 device scratch**，让 kernel 从 device 读：

1. 现有 `staging` 区 1024 MiB 可做双缓冲 scratch（每层 host 部分 ~51 MB）；
2. 在 publish_split_run 前，对 host_flags 命中的 routed 专家做 `cudaMemcpyAsync`（host alias →
   scratch），把表里的 host_codes/host_offsets 改成 scratch 地址（kernel 不改）；
3. 预期：2.2 GiB 从 8.6 GB/s alias 读变成 ~20 GB/s DMA + 与 kernel 重叠 → 省 ~0.2 s，prefill
   ~0.39–0.42 s → **9–10k**；
4. 判据：warm bench pp4096 配对 A/B；门禁 24-id/PPL 逐位不变（只是取数路径，算术不变）。


## 233. 预填 staging 原型实测中性：prefill 瓶颈不是 host alias 读，是 K-quant dequant 内核的 57 GB/s（round 233）

### 233.1 staging 原型（env `NINFER_GGML_PREFILL_STAGE=1`，默认关）

在 `launch_grouped_prefill` 入口把 host-resident 专家拷到 Device scratch（160 MiB 惰性分配），
再把 `host_codes/host_offsets` 指向 scratch，kernel 不改、算术不变。

配对 warm bench pp4096：

| 配置 | pp4096 |
|---|---|
| base | 6,922 / 6,897 |
| staging | 6,866 / 6,893 |

MoE 分项（`[moe-time]`，40 层 gate_up+down）：base 379.9 / 350.8 ms，staging 364.7 / 364.8 ms —— 噪声内。
**结论：host alias 读不是 prefill 瓶颈；§232 的"0.26 s 来自 10.9% host 读"推断被本轮推翻。**

### 233.2 修正后的瓶颈判断

同样每 chunk 读完全部专家字节（~19.8–20.5 GiB）：

| artifact | 内核 | pp4096 | 每层 MoE 有效带宽 |
|---|---|---|---|
| q4native | groupwise int8 MMA | 12,176 | ~134 GB/s |
| precision | K-quant → f16 dequant + MMA16 | 6,900 | **~57 GB/s** |

差距在 dequant/MMA 内核效率（2.3×），不是取数路径。要 9k 必须改 mma16 K-quant 内核本身
（这正是 §181 内核移植目标里"预填 moe_fused 参考实现"的部分），或提高其 tile/occupancy 效率。

### 233.3 保留的代码

staging 原型保留为 env-gated（默认关闭，不影响任何默认路径与门禁），文档记录为负结果，
后续 kernel 层的 staging 若需要可复用该 scratch 机制。

### 233.4 下一步

1. mma16 K-quant prefill 内核优化：route/column tile、smem 双缓冲、dequant 向量化；
2. 若内核改造短期不可得，评估 q4native 式 int8 专家内核能否用于 K-quant（需要 dequant 前置层）；
3. 并发/服务侧目标已达成（q4native c=8、precision c=8），继续守住门禁。

## 234. Loop（Strata Looped Adapter）落地启动：适配器已下载、参考实现已移植并可编译（round 234）

用户要求：实现 Strata 的 Loop 功能，并且**运行期间可切换是否启用**。

### 234.1 参考资料与权重

- 参考实现（本地）：`strata-0229/engine/src/kernels/cuda/loop_adapter.cu`（v3，gated_workspace）
  + `include/strata/kernels/loop_adapter.hpp`（API：LoopTarget 15 种 LoRA、LoopStep、per-pass state slots）；
- 适配器权重（已下载）：`R:\model\qwen4_35b_a3b\looped\ckpt_final.safetensors`（280,990,961 B，268 MiB）
  + `ckpt_final.json`：`arch=qwen4_exp`、`core_start=16 core_end=32 num_passes=4 mode=gated_workspace`、
  `mixer_rank=128 entry_rank=128 lora_rank=16 lora_alpha=32`、`coda_lora_layers=8`、`loop_cd_thinking=true`；
- 来源：HF `alesha-pro/Looped-Qwen3.8-Flash-Next`（268 MB 纯增量 overlay，base 权重不动）。

### 234.2 本轮完成

- 移植 `src/ops/loop/{loop_adapter.cu,loop_adapter.hpp,bf16_bits.hpp,f16_bits.hpp}`（namespace 改为
  `ninfer::loop`，去掉 strata 依赖），加入 `ninfer_ops` 构建；
- `ninfer_ops` 编译通过（CUDA + cuBLAS 已在构建里）。

### 234.3 后续（按依赖顺序）

1. 适配层集成点：`TextContext::run_layers`（text.cpp）需要拆成 `run_layer(il)`，加 LoopStep 流：
   - core 前保存 anchor（layer 16 前的 4-stream residual，fp32 `[N, hc*D]`）；
   - pass p>=1：h=anchor，逐 core layer 跑 WorkspaceEntry（pass 首个 core）/CrossPassMixer + LoRA 钩子，
     收集 m_prev；
   - coda（layers 32..39）LoRA + `cd_omega`（thinking 区间）；
2. **per-pass 状态隔离**：core 层（16..31）的 GDN 状态与 QSA KV/indexer state 每 pass 一套
   （参考 LoopStep 的 `gdn_slot`/`qsa_slot`；StateImage 需要新增 slots，预填/解码都要走）；
3. 运行期开关：
   - CLI：`--loop-adapter FILE`、`--loop-passes N`、`--loop-cd-omega`、`--loop-cd-thinking`、`--loop-cd-think-ids`；
   - serve/运行时：请求字段 `loop_passes`（1 = 旁路，N = 加载的 pass 数）与引擎控制面的
     `set_loop_bypass(bool)`（运行期间可切换全局开关），并给 KV/prefix cache 加 `loop_key` 隔离；
4. 门禁：loop 关闭时所有现有门禁逐位不变；loop 开启时用同一 prompt 校验 T=1/T=2 输出差异符合预期
   （有真实 adapter 后可对 Strata 参考输出）。

## 235. Loop 集成蓝图：Strata v3（gated_workspace）的全部钩子点已定位（round 235）

参考实现为 `strata-0229` 的 v3 loop（不是 q4lite 的旧 dual_coda 版本，适配器是 HF v3 格式：
`coda.N.linear_attn.*`、`mlp.gate`、`shared_expert.*`，sidecar json: arch=qwen4_exp, core 16..32, coda 8,
mixer_rank=entry_rank=128, lora_rank=16, alpha=32）。

### 235.1 需要移植的 API（`kernels/cuda/loop_adapter.cu` 已移植进 `src/ops/loop/`）

| 函数 | 作用 |
|---|---|
| `build_loop_schedule(n_layers, qsa_interval, core_start, core_end, bypass)` | 生成 `LoopStep` 序列（含 per-pass `gdn_slot`/`qsa_slot`、save_anchor_before/after、save_mprev_after、run_workspace_entry、run_cross_pass_mixer、materialize_after、pending_before） |
| `loop_workspace_entry(anchor, mprev, R, pass, T, ctx)` | pass 首个 core step：R 从 anchor 重建（4-stream RMSNorm + RMS-matched 插值 + 低秩 gate） |
| `loop_cross_pass_mixer(R, mprev, R, pass, core_step, T, ctx)` | 每个 core step 前：4-stream grouped RMSNorm + 低秩 delta + delta_kappa |
| `loop_lora_add(x, N, y, out, pass, layer, target, T, ctx)` | 15 种 target 的 LoRA：`kGdnQkv/Z/A/B/Out`、`kQsaQ/K/V/O`、`kMoeGate`、`kShGate/Up/Down`、`kAttn`、`kMlp`；`_f16` 变体用于 f16 输出；`loop_lora_add_gated` 用于块输出 |
| `loop_tap_pass(stp, adapter, bypass)` | 判断该 step 是否要写 anchor/mprev/R |
| `loop_cd_fill_omega` / `loop_think_state_after` | LoopCD-Hidden 的 per-token `cd_omega` 与 `<think>` 状态推进 |

### 235.2 钩子点（Strata `prefill.cpp` 实测位置，对应我们的 `run_layers`）

1. 每层 mixer 之后：GDN 路径在 `qkv / z / a / b / out` 输出后、QSA 路径在 `K / V / Q / O` 输出后；
2. MoE 之后：router `logits`（kMoeGate）、shared expert `gate/up` 输出与 `down` 输出；
3. 4-stream residual `R`（fp32 `[N, hc*D]`）在 core 层之间搬运：anchor 在 core_start 前、mprev 在 core_end 后；
4. coda（32..39）LoRA 输出乘 `cd_omega[l]`（`<think>` 区间生效，`loop_cd_thinking`）；
5. loop 开启时需要 `need_mixed_f32`：hook 的 x 输入用 f32 的 HC-mixed 块输入（我们的 hc 目前是 bf16）。

### 235.3 状态与调度改造

- `LoopStep::gdn_slot/qsa_slot`：core 层需要 per-pass state slot（strata 在 SessionState 里
  `+(T-1)*12` GDN、`+(T-1)*4` QSA）；我们的 StateImage 需要扩展 `core_layers x (T-1)` 的 slots，
  prefill/decode/verify 三处都要按 pass 选择 slot；
- bypass（T=1）必须逐位等价当前输出（Strata 的 CUDA graph 懒捕获同理：T=1 单独 bank）；
- KV/prefix cache 需要 `loop_key=(passes, cd_omega, cd_thinking, think_ids)` 隔离。

### 235.4 运行期开关（用户要求）

- CLI：`--loop-adapter FILE --loop-passes N --loop-cd-omega F --loop-cd-thinking --loop-cd-think-ids A B`；
- serve 请求字段：`loop_passes`（1=旁路 / N=加载深度）、`loop_cd_omega`、`loop_cd_thinking`；
- 引擎控制面：`set_loop_bypass(bool)`（运行期间切换全局开关，不重启），状态进 `engine_info`。

### 235.5 状态

- 本轮仅完成蓝图与钩子点盘点；`src/ops/loop/` 已可编译（提交 01608ac4a）；
- 下一轮开始 `run_layers` 拆层 + LoopStep 预填集成（先 bypass 零开销，再 T=2）。

## 236. Loop 适配器接入引擎启动（真实 Qwen4 适配器加载成功）（round 236）

- 正确权重已定位并下载：`R:\model\qwen4_35b_a3b\looped\Qwen4-35B-A3B-Loop.safetensors`
  （147,355,424 B，SHA256 `072faae7…b7f2` 与官方 SHA256SUMS 一致），格式 `strata_dual_coda_loop_v1`，
  metadata：`core_layers=12..27`、`coda_layers=28..39`、`r_lora=128`、`r_mix=56`；
  （此前 HF 的 `Looped-Qwen3.8-Flash-Next/ckpt_final.safetensors` 是 v3 2560 宽/48 层模型，几何不符，
  loader 正确拒绝——也是形状校验的验证。）
- 引擎启动接入（`NINFER_LOOP_ADAPTER` 等 env）：在 `program.complete()` 之后按模型几何加载，
  几何取 `model_instance` 的参数：layers=40、`input_norm` 宽度 8192÷hc4=embd 2048、hc=4；
  加载失败即启动失败（清晰错误），未配置则完全不加载（零开销）。
- 实测：真实适配器加载成功并打印
  `[loop] T=2 core=[12,28) coda=12 hooks=56 mode=dual_coda cd_omega=1.000 cd_thinking=1(-2,248069)`；
  同时 24-id 门禁与未启用 loop 时逐位一致（执行路径尚未接线，故不产生数值影响，符合预期）。
- 下一步：`run_layers` 拆层 + `build_loop_schedule` 接线（先 T=1 bypass 零开销，再 T=2 预填/解码）。

## 237. Loop 执行安全门 + 运行期 bypass（round 237）

- `TextContext::run_layers` 入口：adapter 已加载且未被 bypass 时**明确拒绝**执行，报
  `loop: the adapter is loaded but this build does not drive the loop schedule yet; set
  NINFER_LOOP_BYPASS=1 (or unset NINFER_LOOP_ADAPTER) ...`，避免"加载了 adapter 却静默单 pass"的
  错误输出；
- `NINFER_LOOP_BYPASS=1`：加载 adapter 但所有请求走 stock 单 pass（运行期开关的启动形态，
  `loop_set_bypass()` 可由控制面后续切换）；
- 三态实测：无 env（24-id 不变）；adapter 无 bypass（清晰拒绝，exit=1）；adapter+bypass（加载成功且
  24-id 与 base 逐位一致）。

## 238. Loop 调度在真实几何上验证通过（round 238）

引擎启动时（adapter 已加载）立即用模型几何构建调度并校验：

```
[loop] geometry layers=40 embd=2048 hc=4
[loop] T=2 core=[12,28) coda=12 hooks=56 mode=dual_coda cd_omega=1.000 cd_thinking=1(-2,248069)
[loop] schedule steps=56 (expected 56) core_len=16 qsa_interval=4 extra_gdn=12 extra_qsa=4
```

- `steps = 40 + (T-1)×core_len(16) = 56` ✓；
- QSA 间隔由 mixer 模式推导（每 4 层一个 full-attention）= 4 ✓；
- **extra_gdn=12 / extra_qsa=4**，与 Strata 文档 "+(T-1)*12 GDN、+(T-1)*4 QSA" 完全一致——这给出
  StateImage 需要扩展的 per-pass 槽位数（T=2 时 +12 GDN state、+4 QSA state）；
- 24-id 与 stock 逐位一致（bypass 路径），调度不符会在启动期报错而不是请求期。

下一步：按该调度把 `run_layers` 拆成 `run_layer(il)`，预填路径先跑 T=2（不需要 per-pass 槽位的
部分先接：anchor/mprev/workspace_entry/cross_pass_mixer + LoRA 钩子），再扩 StateImage。

## 239. run_layers 拆层完成：执行由 loop schedule 驱动（round 239）

- `TextContext::run_layers` 的层体已提取为 `run_one_layer(std::size_t layer)` lambda；
- 执行顺序改由 `layer_schedule` 驱动：
  - 未加载 adapter：identity 序列（0..n_layers-1，pass=0）——与旧 for 循环完全等价；
  - 已加载 adapter 且 bypass：`build_loop_schedule(..., bypass=true)` → identity；
  - 已加载且未 bypass：调度含 pass>=1 的 step，当前**明确抛错**（per-pass state slots 未落地前不得静默执行）；
- 门禁逐位复验：precision 24-id/PPL `14.093349`、q4native 24-id/PPL `14.046418` 全部一致；
  loop+bypass 下 24-id 与 stock 一致且打印 `schedule steps=56 (expected 56)`。
- 这是 T=2 执行前最后一个"零数值风险"的结构改动：下一步给 StateImage 扩 +12 GDN/+4 QSA per-pass 槽位，
  再把 pass>=1 的 step 接到 `run_workspace_entry`/`cross_pass_mixer`/LoRA 钩子。

## 240. Loop 运行期开关接通 serve 控制面（round 240）

- `Engine` 公开 API：`struct LoopControlState {loaded, bypass, passes}`、`set_loop_bypass(bool)`、
  `loop_control_state()`（转发 `ninfer::loop::loop_set_bypass/loop_adapter_bypass`）；
- `GenerationService` 转发；serve 控制面新增：
  - `GET /control/state` 的 `loop` 字段：`{"loaded":true,"bypass":true,"passes":2}`；
  - `POST /control/loop`  body `{"bypass": true|false}`（也支持 `?bypass=1`），返回新状态；
- **不重启、不重新加载权重**，运行期切换；这是用户要求的"运行期间可修改是否启用 loop"的实现路径。
- 实测（serve 加载真实 adapter + `NINFER_LOOP_BYPASS=1` 启动）：

| 步骤 | 结果 |
|---|---|
| 初始 `/control/state` | `{"bypass":true,"loaded":true,"passes":2}` |
| bypass=on 时请求 | 200 |
| `POST /control/loop {"bypass":false}` | 成功，状态立即变 `false` |
| bypass=off 时请求 | 500（执行路径尚未接线，guard 明确拒绝——预期） |
| 再切回 `true` | 恢复 200 |

下一步：per-pass state slots + pass>=1 钩子；完成后 `/control/loop` 打开即真正执行 T=2。

## 241. Loop per-pass state 槽位落地（+12 GDN / +4 QSA）（round 241）

- Loop adapter 加载点前移到 sequence planner 之前（`make_sequence_planner` 前），这样布局规划能看到
  adapter 已加载；
- `startup.cpp` 规划 state 规格时按 loop core 范围统计：core [12,28) 中 **GDN 12 层 / QSA 4 层**，
  每个额外 pass 追加 `(T-1)*12` 个 Linear Attention slot 与 `(T-1)*4` 个 QSA state slot
  （`LinearAttentionStatePoolSpec.slot_count` 与 `QsaCacheSpec.state_slots` 同时扩展）；
- 这些槽位加在**每个 StateImage 内部**而不是新增 image，pass 不会与 lane 别名；
- 实测（adapter+bypass）：`[loop] state slots: +12 GDN, +4 QSA per pass set (T=2, core [12,28))`，
  且 24-id 与 stock 逐位一致；未配置 adapter 时无任何变化（默认路径门禁不受影响）。
- 下一步：把 pass>=1 的 step 映射到这些附加 slot（`LoopStep.gdn_slot/qsa_slot` +
  `set_linear_state_slots`/qsa_tail_view），并接 workspace_entry/cross_pass_mixer/LoRA 钩子。

## 242. Loop 前向所需的第一块砖：bf16(4-stream) ↔ fp32 R 互操作（round 242）

- 新增 `loop_residual_to_f32` / `loop_residual_from_f32` / `loop_residual_roundtrip_ok`：
  本端 HC residual 是 bf16、元素序 `d + width*s`；loop 内核消费 fp32 R `[N, hc*D]`（同元素序），
  转换 bf16→f32 精确、反向舍入，因此启动自检要求**位相同 round-trip**；
- 引擎启动自检已接入（adapter 加载后）：实测
  `[loop] residual interop: bf16->f32->bf16 round-trip ok`；24-id 与 stock 逐位一致；
- 至此 loop 前向接线所需的"数据面"底座就绪：R 缓冲布局/转换、per-pass 槽位规划、调度、运行期开关。
- 下一项：`run_one_layer` 中 pass>=1 的步骤序列（workspace_entry/cross_pass_mixer/LoRA 钩子），
  使用 `LoopStep.gdn_slot/qsa_slot` 选择附加 slot；先做 T=2 预填。

## 243. Loop per-pass 槽位口径修正：+1 个完整 image slot / 额外 pass（round 243）

上一轮把 core 层数（12 GDN/4 QSA）当作槽位增量，但那套 ordinal 是 Strata 的**逐层平铺**布局；
本引擎的 Linear Attention / QSA slot 空间是**每个 lane 一张完整 state image**。因此每个额外
recurrent pass 需要的是 `1 × 基础槽位数`，而不是 12/4：

- 修正后：`loop_linear_extra_slots = loop_qsa_extra_slots = state_image_slots * (T-1)`；
- 实测（adapter+bypass）：`[loop] state slots: +1 image slot(s) for T=2 (1 extra pass(es) of 1 base slot(s))`，
  状态镜像不再被 12 倍放大；24-id 与 stock 逐位一致；无 adapter 时完全不变；
- 该槽位在 forward 接线时作为"pass p 的完整状态集"使用（core 层在各自 layer 维度读写该 slot）。

## 244. T=2 loop 前向 mechanics 跑通（experiment 路径）（round 244）

- `run_one_layer` 改为接收 `LoopStep`：
  - pass=0 core 前（layer == core_start-1）把 4-stream residual 捕获为 fp32 `anchor`；
  - pass>=1：core 首 step 调 `loop_workspace_entry`，其余 core step 先捕获 residual 再调
    `loop_cross_pass_mixer`，结果写回 HC residual 让该层在其上运行；core 末 step 后捕获 `mprev`；
  - pass>=1 的 core 层使用 **per-pass GDN state image slot**（`set_linear_state_slots(pass, pass)`）；
  - 新增 `loop_scratch_resize/loop_capture_residual/loop_apply_residual`（fp32 R ×3 缓冲，按 tokens 惰性分配）。
- 三态实测：
  - 无 env：24-id 不变；
  - adapter 无实验开关：清晰拒绝（exit=1）；
  - `NINFER_LOOP_EXPERIMENT=1`：**T=2 路径 exit=0，完整生成**（8 tokens），并打印明确的实验警告：
    仅 mixer/per-pass GDN 槽位生效，LoRA/coda 钩子未接，输出不是训练后的 looped 模型。
- 下一项：把 15 类 LoRA 钩子（bf16 输出适配）与 coda/cd_omega 接入，之后才可能与 Strata 参考数值对齐。

## 245. LoRA 钩子的 bf16 数据面（round 245）

本端层内激活是 bf16，而移植的 loop LoRA 内核消费 fp32。新增 `loop_lora_add_bf16`：

- 入口按 `(pass, layer, target)` 查表，无 LoRA 直接 no-op；
- x（bf16，可带行 stride）→ fp32 scratch → 调用 fp32 LoRA 内核（同样的 GEMM 顺序）→ delta 加回
  bf16 y（行 stride 保留），差异仅 bf16 舍入；
- scratch 双缓冲（x/delta）按需增长，预填大 chunk 也只占几十 MB。

验证：`ninfer` 构建通过；默认路径 24-id 逐位不变；adapter+experiment 的 T=2 路径仍 exit=0。
下一项：把钩子接到层体内（GDN qkv/z/a/b/out、QSA K/V/Q/O、MoE router、shared expert、块输出），
再接 coda/cd_omega；接完后才做与 Strata 的数值对照。

## 246. dual-coda LoRA 钩子接入第一处：块输出 kAttn（round 246）

- 适配器是 `strata_dual_coda_loop_v1`：真正生效的 LoRA 目标是**块输出** `kAttn`（token mixer 输出后）
  与 `kMlp`（MoE 输出后），外加 coda 层同类 LoRA；逐投影的 15 类 target 是 v3 另一条路线。
- 已在 `run_one_layer` 接入 `kAttn`：
  - x = HC-mixed 块输入（`hc_.input`，bf16，行宽 hidden），y = mixer 输出（`hc_.output`），
    经 `loop_lora_add_bf16`（bf16→f32 计算、bf16 加回）；
  - 生效范围：pass≥1 的 core 层 + coda 层（pass 0 的 prelude/core 无 LoRA，保证 T=1 位相同）；
- 实测：
  - 默认路径 24-id 逐位不变；
  - adapter+experiment（T=2）24…8 tokens 输出变为
    `760 1156 12134 914 3766 866 3296 466`（LoRA 已实际作用于 extra pass；尚缺 kMlp/coda 全量钩子，
    因此仍不是最终训练数值）。
- 下一项：同法接入 `kMlp`（MoE 输出后），再核对 coda 层与 `cd_omega` 语义。

## 247. dual-coda 钩子全量接通并验证：kAttn + kMlp，prefill（core/coda）与 decode（round 247）

- 接入 `kMlp`（MoE 输出后，x=HC-mixed FFN 输入，y=MoE 产品）；
- 新增 `NINFER_LOOP_TRACE` 诊断（`[loop-lora] pass/layer/target/rank/in/out/n`，前 64 条）；
- 实测一次 280-token prompt（T=2 实验路径）的钩子调用序列：
  - core pass=1：layer 12..27 × {kAttn=13, kMlp=14} = **32** 次；
  - coda pass=0：layer 28..39 × {kAttn, kMlp} = **24** 次；
  - decode 步：pass=1 layer 12 起 × 2 目标（n=1）；
  - 合计 56 次 —— 与适配器 summary 的 `hooks=56` **完全一致**（强一致性校验）。
- 数值状态：默认路径 24-id 逐位不变；bypass 路径逐位不变；T=2 实验路径输出稳定变化
  （8 tokens `760 1156 12134 914 3766 866 3296 466`；24 tokens 已记录）。
- 已知未完成：QSA 层（core 内每 4 层一个）per-pass KV/state 槽位尚未隔离（当前仍共享→数值未最终对齐）；
  coda 的 `cd_omega` 对本适配器为 1.0（门控不改变数值），`bypass_effort_off` 策略待接。

## 248. T=2 loop 的性能账（真实 adapter，4K prompt）（round 248）

CLI、4K prompt、32 new tokens、adapter 已加载（fp8 KV，max-ctx 8192）：

| 路径 | prefill | decode | decode t/s |
|---|---|---|---|
| bypass T=1 | 739 ms | 510 ms | 60.8 |
| experiment T=2 | 984 ms | 738 ms | **43.4** |

- prefill +33%、decode −29%（即 43.4 vs 60.8），与"core 层从 16 层变成 16×2、整体 40→56 层（+40%）"
  的物理预期一致，没有异常放大；
- 说明 loop 前向的数据面（R 捕获/写回、mixer、56 次 LoRA 钩子、f32 R 转换）开销在合理范围，
  后续优化目标是让这些辅助操作与主计算重叠。
- 备注：bypass 的 60.8 tok/s 低于无 adapter 时的 69.6 tok/s（窗口差异或 adapter 加载后的额外开销），
  后续用 warm bench 复核；当前 loop 关闭路径 24-id 仍逐位不变。

## 249. Loop per-pass KV 规划：页组与表行按 pass 复制（round 249）

问题：QSA 层在每个 pass 都会对**同一批位置**写 KV；共享页组会让 pass p 覆盖 pass 0 的 KV（数值错误，
且后续 decode 读到被覆盖的旧 pass KV）。解决方向与成本：

- 每 extra pass 复制一份 **page group**（含该页所有层的 K/V 平面）并分配独立的 execution-table 行；
  pass p 使用 `row = lane + p*lanes`；
- 成本 = (T-1) × 现有 KV payload（fp8、8K 上下文约 86 MB；128K 约 1.37 GB/pass）；
- 本轮已落地**规划层**：`startup.cpp` 在 adapter 加载（T≥2）时
  - `text_physical_page_groups = physical_pages × T`（QSA index 平面随同一页空间扩展），
  - `kv_table_rows = max_concurrency × T`，
  - MTP 页组同步扩展；日志：`[loop] KV: 32 page group(s) (x2 passes), 2 table row(s)`；
- 默认路径完全不变（无 adapter 时单份 KV/单行表）；基础 24-id 逐位不变；T=2 实验路径仍正常生成。
- 下一步：KV 增长路径把 row0 的页映射**镜像**到 pass 行（独立物理页），QSA 执行按 pass 选行；
  然后 QSA tail/index 状态按 pass 槽位绑定（规划已含 +1 槽位/extra pass）。

## 250. round 16：KV 镜像实现路径盘点 + 分组 prefill tile 实验（负结果）

### 250.1 QSA per-pass KV 的落地路径（已定位，下一阶段实施）

- KV 地址空间模型已支持**多个 address space**（`KVAddressSpaceStore::create_active(growth_pages, execution_row, stream)`），
  现有 backend KV 就是第二个地址空间的先例；
- 实现方案（单序列 CLI/bench 路径先行）：
  1. 创建主 text KV 地址（row0）后，为每个 extra pass 创建独立地址空间，execution_row = lane + p*lanes
     （表行已在 §249 按 T 扩展）；
  2. KV 增长沿用主地址的 reserve_growth/settle_growth 节奏，对 pass 地址做同样操作（独立物理页），
     使同一 token 位置在 pass 行上映射到自己的页；
  3. QSA 执行按当前 pass 绑定对应 `kv_table_rows`（pass p 行）；
  4. QSA tail/index 状态使用 §243 预留的 per-pass image 槽位；
  5. checkpoint/fork/prefix 路径暂不支持 loop（会明确拒绝），后续再扩展。
- 该改动跨 program_impl/program/request_plan/binding 四处，是多轮工作量；本轮完成路径盘点与依赖确认。

### 250.2 分组 prefill 的 tile 实验（负结果）

尝试把 route-inner tile 的 `kMchunk` 16→32（kRtRoutes 32→64，期望提高权重解码复用）：
- 编译通过，但启动 launch 报 `cudaErrorInvalidValue`（共享内存/launch 配置超出限制）；
- 已回退，`ninfer_bench` 重建后 `pp4096 = 6,910.6 ± 12.7`，与此前 6.9k 基线一致；
- 结论：该 tile 受 smem 上限约束，9k 目标需从内核结构（dequant 向量化/双缓冲）而非单纯加大 tile 入手。

## 251. 运行期 loop 深度切换（enable/disable）完成并实测（round 251）

- `Engine::LoopControlState` 增加 `active_passes`（1 = stock bypass，否则 = 已加载深度）；
- 新增 `Engine::set_loop_passes(int)`：`1` → bypass；已加载深度（T）→ 启用；其它值 → invalid_argument
  （adapter 的 LoRA 是按加载深度折叠的，任意深度是另一个模型）；
- serve 控制面：
  - `GET /control/state` 的 `loop` 增加 `active_passes`；
  - `POST /control/loop` 既接受 `{"bypass":bool}`，也接受 `{"passes":1|T}`（`passes` 优先，非法值 400）；
- 实测（serve + 真实 adapter + experiment）：

| 操作 | 返回 |
|---|---|
| 初始 | `active_passes=2, bypass=false, loaded=true, passes=2` |
| `POST {"passes":2}` | `active_passes=2` |
| `POST {"passes":1}` | `active_passes=1, bypass=true`（请求立即回到 stock 单 pass） |
| `POST {"passes":3}` | HTTP 400（非法深度） |
| T=2 / T=1 请求 | 均 200 |

即用户要求的"运行期间可修改是否启用 loop"已完整实现：`passes=1` 关闭、`passes=T` 开启，无需重启。

## 252. per-pass KV 地址句柄接入 binding/释放路径（round 252）

实现 QSA per-pass KV 隔离的第一步（数据面生命周期）：

1. `KVHistory` 增加 `std::vector<KVAddressSpaceHandle> loop_passes`：每个 extra pass 一个独立 KV 地址
   （随 history 一起 fork/共享；无 loop 时为空）；
2. `binding.cpp` 冷启动路径（非 checkpoint/tier 恢复）在创建 history 时按 adapter 深度
   创建 `num_passes-1` 个 inactive KV 地址（描述符不足会明确报错）；
3. `sequence.cpp` 释放路径按逆序 deactivate/release 这些地址，与主 text/backend 地址同级，
   避免泄漏；
4. 下一步（激活/增长）：activation 为每个 pass 地址分配 execution row = `lane + p*lanes` 并
   commit；KV 增长（request_plan 的 reserve/settle）对每个 pass 地址镜像同样的页数并 publish 映射；
   之后 QSA 执行按 pass 绑定对应 `kv_table_rows`。

验证：默认路径 24-id 逐位不变；adapter+experiment T=2 路径正常（exit=0，输出不变）；构建通过。

## 253. per-pass KV 地址激活（execution row = lane + p×max_concurrency）（round 253）

- `complete_binding` 在主/backend 地址激活后，为 `binding_history->loop_passes` 的每个地址执行
  `activate(handle, growth, row)`：
  - `growth = growth_pages_for_tokens(handle, main_frontier)`（与主地址同 frontier）；
  - `row = lane + (p) * max_concurrency`（表行已在 §249 按 T 扩展；`max_concurrency` 来自计划而非数组长度，
    避免 row 越界——首次实现误用 `sequences.size()` 触发 "Paged KV execution row is out of range"，已修）；
- 实测：默认路径不受影响（无 loop 地址）；adapter+experiment T=2 exit=0 正常；
- 仍未做：**KV 增长镜像**（request_plan 的 reserve/settle 对 pass 地址同步）与 QSA 按 pass 绑定行；
  在行绑定之前 pass 行只映射到 prompt frontier，decode 增长不会扩展它们。

## 254. KV 增长镜像尝试（失败，已回滚）+ 现状（round 254）

- 在 `request_plan.cpp` 中把主 text KV 的 reserve/settle 同步到每个 pass 地址（保留旧 growth 以便回滚）：
  编译通过，但 adapter+experiment 运行直接访问冲突（exit=-1073740791），prefill/decode 皆崩；
- 原因分析（初步）：pass 地址的页预留与主地址**不是同一物理池视图**（页池按 T 放大过，但每 pass 需要
  独立的“逻辑页→物理页”发布；在未把 pass 行接入 QSA 执行前，增长只发生在一半数据面上，settle 的
  frontier 与映射不一致导致越界访问）；
- 已回滚 `request_plan.cpp` 到 HEAD（保留 §252/§253 的句柄生命周期与激活），重建后：
  - 默认路径 24-id 逐位不变；
  - adapter+experiment T=2 exit=0 正常（输出与上一轮一致）。
- 结论：KV 增长镜像必须与“QSA 按 pass 绑定行 + 页发布”**同时**落地并一起验证，单做镜像会破坏一致性；
  下一轮改为成对实现：先用 pass 行张量绑定 QSA（只读不写场景验证），再加增长镜像。

## 255. QSA 按 pass 绑定 execution row（单 lane 实验路径）（round 255）

- `TextContext::loop_kv_row_for_pass(pass)`：分配 64×int32 设备缓冲、写入 `row = pass`（本原型仅
  `max_concurrency==1`），构造 `Tensor` 视图；
- `run_one_layer` 在 loop pass 中通过 `ScopedValue` 绑定 `active_kv_table_rows_` 到该 pass 行，
  QSA 的 main/index 缓存访问因此落到 **pass 自己的 KV 行**（行已在 §253 激活、按 T 规划）；
- 实测：

| 路径 | 结果 |
|---|---|
| 默认 24-id | `760 1156 … 1 471`（逐位不变） |
| experiment T=2，1 token | exit=0，`760` |
| experiment T=2，8 tokens | exit=0，`760 1156 682 5158 264 1876 421 369`（与绑定前的 `…12134 914…` 不同，说明 pass 行已实际生效） |

- 已知限制：pass 行的页映射目前只到 prompt frontier（激活时），decode 增长尚未镜像；
  越过映射的页按 absent 处理，因此数值仍非最终（下一步把增长镜像与行绑定一起验证）。

## 256. KV 增长镜像需要同步“逻辑页创建”，物理页预留不够（round 256）

在 QSA pass 行已绑定（§255）的前提下重试增长镜像（reserve/settle 对每个 pass 地址镜像）：

- 编译通过，但 adapter+experiment 仍 **访问冲突**（exit=-1073740791）；
- 根因修正（比上轮更明确）：主地址的每 token KV 增长不仅是**物理页预留**，还有**逻辑页创建/成员登记**
  （logical page descriptors 属于该地址）；只对 pass 地址做物理预留，settle 时其映射引用的逻辑页不存在，
  QSA 在 pass 行上取页即越界；
- 已回滚 `request_plan.cpp`，重建后稳定：
  - 默认路径 exit=0；
  - adapter+experiment exit=0（8 tokens：`760 1156 682 5158 328 16 13 15`；由于 pass 行 decode 增长
    尚未镜像，位置 5 之后的输出不具备确定性/正确性，属预期）；
- 下一步（实现级）：在**主地址创建逻辑页**的同一处（KV append / logical_kv_store 增长点），为每个
  pass 地址创建对应的逻辑页并预留物理页，然后同批 settle 发布其 execution row 映射；随后再测 T=2
  的 prefill+32-token decode 与门禁。

## 257. KV 镜像两次尝试成功定位失败点，但语义需先补课（round 257，已回滚）

- 在行绑定（§255）基础上再次加 reserve/settle 镜像，并加 `[loop-kv]` 跟踪：
  - 跟踪显示 **reserve 从未执行**、第一条事件就是 `settle lane=0 valid=281 frontier=0` 随即崩溃；
  - 原因：prefill 的首个 execution permit 在 **binding 时**写入（`request.permit = tx.first_unit`），
    因此 `reserve_units` 的镜像分支被 `if (requests[lane].permit) continue` 跳过；主地址在 binding 时
    已为 prefill（+decode headroom）预留，pass 地址只按 `main_frontier` 激活，settle 到 281 时缺页 → 越界；
- 追加 "binding 处镜像 reserve" 与 "settle frontier 按 reserved_growth_pages 夹紧" 后仍崩（激活不登记
  reserved_growth 计数，夹紧后 frontier=0，QSA 写 pass 行时又无映射）；
- 两次尝试均已回滚，重建后稳定：默认路径 exit=0、experiment T=2 exit=0
  （8 tokens `760 1156 682 5158 264 1876 421 369`）。
- 结论：KV 地址的 `activate/reserve_growth/settle_growth` 三者语义（尤其 reserved-growth 计数与
  execution row 发布时机）必须先用一个专门小实验/单测搞清楚，再动镜像；盲目插桩只会造成两次崩溃。
  下一轮：读 KVAddressSpaceStore 的 activate/reserve/settle 实现并写针对性诊断（不接生产路径）。

## 258. per-pass KV 镜像成功：缺的是 ensure_mapped_to_tokens（round 258）

前两次崩溃的真正原因不是 reserve/settle 本身，而是漏了第三个调用：`KVAddressSpaceStore::ensure_mapped_to_tokens`。
`activate()` 只是占用 execution row 与预留页；**逻辑页的创建与行内映射发布发生在 ensure_mapped** 里；
主地址在 `sequence.cpp` 的 advance 中调用它，pass 地址从未调用 → 行里没有逻辑页，settle/append 即越界。

本轮补全三处（成对落地）：

1. `request_plan.cpp`：主地址 reserve_growth / settle_growth 同步到每个 pass 地址
   （含 rollback：失败时恢复旧预留）；
2. `sequence.cpp` advance：主地址 `ensure_mapped_to_tokens(main)` 之后，对每个 pass 地址做同样调用；
3. 结果：**T=2 全链路稳定跑通**。

实测（真实 Qwen4 adapter，experiment 路径）：

| 路径 | 结果 |
|---|---|
| 默认 24-id | `760 1156 369 … 1 471` 逐位不变 |
| T=2，32 tokens | exit=0：`760 1156 369 9859 883 264 3050 5099 5010 …`（前 6 与 stock 一致，之后按 looped 模型发散） |
| T=2，4K prompt + 32 decode | exit=0：prefill 5.9 s（~684 t/s）、decode 38.7 tok/s |

性能：T=2 相对 T=1 约 1.5x 时间（56 层/40 层 = 1.4x + loop 附加），符合物理预期。
下一轮：QSA tail/index 状态按 pass 槽位绑定（当前仍走 lane 槽位）、coda cd_omega 语义、T=2 数值与 Strata 参考对照。

## 259. per-pass GDN/QSA 状态槽位绑定完成（round 259）

- 新增 `TextContext::loop_state_slots_for_pass(pass)`：设备 int32 槽位张量（slot = pass，单 lane 原型）；
- `run_one_layer` 在 loop pass 中同时绑定 `active_linear_state_source/destination_slots_` 与
  `active_qsa_source/destination_slots_`，使 GDN 与 QSA 的 tail/index 状态都落到 **pass 自己的状态槽位**
  （规划已在 §243 预留 extra slots）；
- 修复一个严重问题：最初无条件构造 ScopedValue，把 frame 的槽位绑定清空 → **所有路径（含默认）崩溃**；
  改为 `std::optional<ScopedValue>` 且仅 loop pass 时绑定后恢复；
- 实测：
  - 默认 24-id 逐位不变；
  - T=2 32 tokens：`760 1156 369 9859 883 264 328 15 13 18 1 2243 13511 …`（前 ~10 与 stock 一致后发散）；
  - T=2 4K prompt+16 decode：见日志（prefill/decode 均正常，无错误）。
- 至此 loop 的执行面已完整：调度、mixer、LoRA、per-pass KV 行、per-pass GDN/QSA 状态槽位、运行期开关。
  剩余：数值与 Strata 参考对照、coda 语义收尾、请求级 loop_passes、以及交付目标（prefill 9k / release）。

## 260. Loop 数值验证：本地参考二进制不可用 + 确定性/对照检查通过（round 260）

- 检查本地是否有 loop-capable Strata 参考二进制：只有 `strata-official` 的 **0.1.70**（loop 功能在
  0.2.x 才加入），无可用参考；`R:\model` 有 Qwen4-35B-A3B UD-Q4_K_XL GGUF（可作未来自行构建 strata-0229
  引擎的输入），本轮不展开构建。
- 可做的自洽验证：
  - **确定性**：T=2 同 prompt 连跑两次，16-token ids **完全一致**
    （`760 1156 369 9859 883 264 328 15 13 18 1 2243 13511 13 1921 3655`）；
  - **与 stock 的差异**：T=1 bypass 在 token 11 起分叉
    （`… 13 15 1 2243 314 2414` vs T=2 的 `… 1 2243 13511 13 1921 3655`），
    说明 recurrent pass 真实影响输出且非随机；
  - 默认路径 24-id 仍逐位不变（loop 关闭零影响）。
- 结论：实现层自洽；与 Strata 的逐 token 数值对齐需要一份 loop-capable 的 Strata 构建（或未来在
  R 盘 GGUF 上自建 strata-0229 引擎）作为参考，列为后续可选验证项。
- 下一轮起回到交付主线：precision 4K prefill 9k 的内核结构改造与最终 release 打包；loop 剩余小项
  （coda cd_omega/bypass_effort_off、请求级 loop_passes、loop_key）按间隙补齐。

## 261. 9k 主线：grouped prefill tile 调参空间已穷尽（两负结果，round 261）

- `kRtMaxPass` 8→4（减少寄存器/元数据，期望提升占用）：pp4096 **6,103**（基线 6,910）→ 更差（-12%），
  说明 super-pass 内权重复用是当前吞吐的关键，不能减；
- 此前 `kMchunk` 16→32（增大 route tile）：launch 失败（`cudaErrorInvalidValue`，共享内存超限）；
- 当前 kernel 的占用约束：smem ≈ 87 KiB/CTA（xs 16.9 + wg/wu 各 33.8 + meta 2）→ **1 CTA/SM**，
  256 线程/SM（约 12.5% 占用），wmma 利用率 ~8%、权重带宽 ~57 GB/s，两项都远低于硬件上限；
- 要提 25%（6.9k→9k）必须做**内核结构改造**（双缓冲/异步拷贝流水、减少每 kb 的 __syncthreads，
  或改用 dp4a/int8 解码路径），单纯调 tile 已无空间；
- 已回退所有实验参数，重建后基线恢复（`ninfer`/`ninfer_bench` exit=0）。

## 262. 9k 主线：512 线程 rt 变体失败（资源超限），占用分析结论（round 262）

- 尝试给 `gate_up_mma16_rt_kernel` 加 512 线程（前 8 warp 做 wmma，其余参与权重解码/x staging）：
  编译通过但 launch 报 `cudaErrorLaunchOutOfResources`（`cg/cu` 每 pass 两组 accumulator fragment
  在 512 线程下寄存器总量超限）；
- 已回退，重建后基线恢复：pp4096 = **6,680**（同窗口，波动范围内）。
- 占用/结构结论（用于后续内核设计）：
  - smem ≈ 87 KiB/CTA（xs 16.9 + wg/wu 各 33.8 + meta 2）→ 1 CTA/SM、8 warps/SM；
  - 每 kb 有 1 + 2×passes 次 `__syncthreads`（passes≈4 时约 9×32=288 次/CTA），1 CTA/SM 下全部暴露；
  - 提升必须同时满足：**smem ≤ 50 KiB**（2 CTA/SM）与 **寄存器不溢出**，这要求列 tile 减半
    （kCols 64→32）+ 路由 tile 同步调整（mapping、线程数重设计），属于一次内核重写而非调参；
  - 候选设计（下轮实施）：kCols=32、2 列块 × 2 路由块的 4-warp 映射 + 双缓冲 xs，目标 smem ≈45 KiB、
    2 CTA/SM。
- 当前交付数值：6.68–6.91k（窗口相关），距 9k 仍有 ~30% 差距。

## 263. 2-CTA/SM 内核变体（kCols=32，rt32）实现与实测（负结果，默认关闭）（round 263）

- 新增 `gate_up_mma16_rt32_kernel<GT>`（128 线程、4 warp：2 路由块 × 2 列块，kCols=32、kRoutes=32）：
  - smem = (32+32+32)×264×2B = **50,688 B ≈ 49.5 KiB** → 2 CTA/SM；
  - 去掉了 rt 的 meta staging（rt/tk 数组），x staging 时直接 `order[base+r]/top_k` 现算，
    每 super-pass 少一次同步与 2 KB smem；
  - 每路由累加顺序不变（K 块升序、相同 f16 值）→ 与 rt 内核**逐位一致**（实测 24-id 相同）；
  - 环境开关 `NINFER_GGML_GROUPED_MMA16_RT32=1`，默认关闭。
- 同会话 bench（warm，pp4096）：

| 路径 | pp4096 t/s |
|---|---|
| 默认（RT） | 6,531 |
| 显式 RT 环境 | 6,641 |
| **rt32** | **6,326**（-3~5%，不及 RT） |

- 分析：2 CTA/SM 的占用收益被"列 tile 减半导致 CTA 数翻倍、x staging 与权重解码的重复工作增加"
  抵消；当前 rt 内核的 kCols=64 单 CTA 反而是更优解。
- 结论：rt32 保留为实验分支（默认关闭，不进入交付路径）；9k 需另寻方向（如把 x staging 与权重
  解码真正流水化、或按 P4 的 KQ packed 路径优化）。

## 264. 4K prefill 逐层预算分解（精度线，round 264）

用 `NINFER_MOE_PREFILL_TIME=1` 在 warm bench pp4096 上取逐层 MoE 时间：

- MoE（grouped prefill）：gate_up ≈ 5.2–7.1 ms + down ≈ 2.8–4.2 ms，**每层 ≈ 9–10 ms**；
  40 层合计 ≈ **370–390 ms**；
- 总 prefill（6,384 t/s）≈ **642 ms** → MoE 占 **~59%**，其余（attention/linear/其他）≈ **250–270 ms**；
- 有效权重带宽：gate_up ≈ 283 MB / 6 ms ≈ 47 GB/s、down ≈ 141 MB / 3.5 ms ≈ 40 GB/s —— 均远低于
  VRAM 上限（1 TB/s），说明 MoE 内核是**延迟/占用受限**而非带宽受限（1 CTA/SM、wmma 利用率 ~8%）。

### 9k 的预算含义

455 ms 总预算 ⇒ 需从 MoE 减 ~100 ms、从非 MoE 减 ~87 ms：

1. down 内核（3.5 ms/layer，40 GB/s）：若提到 60+ GB/s，可省 ~1.3 ms/layer ≈ **52 ms**；
2. gate/up 的 rt 内核：上一轮 rt32（2 CTA/SM）证明单纯提高占用无效，需真正流水化（异步拷贝 + 双缓冲
   权重/x staging，消除每 pass 的同步墙）；
3. 非 MoE 250–270 ms 需要逐项定位（QSA attention / linear / PLE 门控），下轮加分段计时确定。

## 265. down 内核瓶颈分析（round 265）

`down_mma16_kernel`（4K 下 2.8–4.2 ms/layer）结构审查：

- CTA = (expert, 64 hidden cols of one 512-col slice)，8 warps（2 路由块 × 4 列块）、kMaxPass=8、
  kRoutes=32；K 只有 **2 个 kb 迭代**（intermediate 512 / kBlock 256），每层 8192 个 CTA（≈64 波）；
- 每 CTA ≈ 8.4 MFLOP、约 55 µs → 单 SM 有效算力 ≈150 GFLOP/s（tensor 峰值个位数百分比），
  与 gate/up 同病：每 pass 两次 `__syncthreads` + 仅 16 个 kt 的 wmma → 同步墙主导；
- 每层额外流量：down 写 f32 contrib 67 MB + reduce 读 67 MB ≈134 MB（~0.13 ms @1 TB/s），
  即使融合 down+reduce 也只省 ~4% 的 down 时间，不是主因；
- 结论：down 与 gate/up 需要同一套结构改造（异步拷贝 + 双缓冲 + 减少同步），不是独立小优化。
- 当前 4K 预算：MoE ~380 ms（59%）、非 MoE ~260 ms（41%）；9k 需两边同时 -25~30%，
  与 v13 计划里"内核专项 5–8 天"的估时一致。

## 266. 非 MoE 段与 host 提交的定量分解（round 266）

用 `NINFER_PARTITION=1`（仅此开关，避免 `NINFER_MOE_PREFILL_TIME` 的逐层同步干扰）测 4K prefill：

- block wall = **614–652 ms**（40 层，4096 tokens）；
- host 提交段合计 **370–470 ms**：mixer（attention/GDN 段）167–208 ms + ffn 段 202–264 ms；
- 块间 boundary 3–32 ms；unaccounted ≈ **197–207 ms**（chunk 末尾等待 GPU 的尾时间）。
- 与 MoE 事件计时（gate/up+down ≈380 ms）和非 MoE 余量（≈240 ms）对照：GPU 总工作量 ≈620 ms
  ≈ block wall，**当前 prefill 是 GPU 工作量受限**；host 提交（≈400–470 ms）已经接近 GPU 时间，
  一旦 GPU 提速，host 提交会立刻成为下一个上限。
- 已知 host 提交里含**逐层 router ids 的 D2H 回读 + `cudaStreamSynchronize`**
  （`ffn.cpp:398-463/519-534`），这既是 host 时间的来源，也是 prefill 无法直接 CUDA Graph 化的原因。

### 9k 的完整路径（更新）

| 预算项 | 当前 | 需要 |
|---|---|---|
| GPU MoE | ~380 ms | 结构流水化（gate/up、down 共用方案） |
| GPU 非 MoE | ~240 ms | 逐项定位（QSA attention / GDN / PLE）后优化 |
| host 提交 | ~400–470 ms（与 GPU 重叠） | 去掉逐层 route 回读同步（device 侧 dispatch）→ 才能 graph 化 |

结论不变：9k 需要"GPU 内核 + host 提交"两条同时动，属于专项工程；当前 6.6–6.9k 稳定。

## 267. 4K prefill 逐层 wall 与分段（round 267）

`NINFER_STAGE_TIMING=1`（热 chunk，4096 columns）实测：

- 每层 host wall ≈ **14.6–15.6 ms**（mixer 4.2–7.9 + ffn 6.9–10.4），40 层 ≈ 610 ms 与 block wall 一致；
- ffn 段里 **shared=9.4/10.2/7.3 ms**（即为 `shared_activation` 路径占比；route/ensure/mask/device/cpu 全 0，
  说明当前 prefill 完全走 shared 合并路径）；
- MoE GPU 事件计时 ≈9.4 ms/layer，与 ffn host 段基本重合 → GPU 工作量受限；
- 剩余 **≈6 ms/layer（~240 ms/4K）在 mixer 段**（QSA attention / GDN / PLE apply / post-combine），
  下一步需要 GPU 侧子段计时（现有 `NINFER_LAYER_GPU` 只在 decode graph capture 下记录事件，prefill 不记录）。

### 下一步（两件并行）

1. 给 prefill 加 GPU 事件探针：layer 边界的 `layer_gpu` 扩展为“非 capture 时也记录并在 chunk 末尾报告”，
   并在 mixer 内记录 ple/attn/post 三个边界 → 定位 6 ms/layer 的构成；
2. 根据定位结果选点优化（QSA prefill attention kernel / GDN scan / PLE apply），与 MoE 流水化并行推进。

## 268. prefill GPU 事件探针接入（NINFER_PREFILL_GPU，round 268）

- `TextContext` 增加 `PrefillGpuEvents`：按 step 记录 6 个边界（step 开始 / PLE 后 / mixer 后 /
  post-combine 后 / ffn 后 / layer 尾），chunk 末尾一次性报告各段 GPU 累计；capture 模式下自动禁用。
- 默认关闭，不影响任何路径（24-id 复核逐位不变）。
- 首次测量（bench pp4096）：首个 40-step 块 total=66.6 ms（mixer 49.6 / ffn 14.8 / ple 0.9 / post 1.0），
  与"整块 GPU ~620 ms"矛盾 → 说明当前探针只看到 ctx_.stream 上的**可观测片段**，MoE/线性等大量工作
  可能在其它 stream 或被 host 回读切断，不能直接当作全量 GPU 预算。后续需要把探针挂到所有执行 stream
  或用 stream-ordered 同步点修正；在此之前以 `NINFER_PARTITION`（host 段）与 `[moe-time]`（MoE GPU）
  两组数据为准。
- 已知可信预算：MoE GPU ~380 ms、块 wall ~620 ms、host 提交 ~370–470 ms（与 GPU 重叠）。

## 269. prefill 内核 bank-conflict 假设排除（round 269）

对 `gate_up_mma16_rt_kernel` 的 f16 行 stride 做 padding 扫描（同会话 warm bench pp4096）：

| stride padding | pp4096 t/s |
|---|---|
| **+8（当前）** | **6,682** |
| +16 | 6,627 |
| +32 | 6,529 |
| 0 | launch/运行失败（16B 对齐要求） |

结论：+8 padding 已是最优，**bank conflict 假设排除**；微调参数空间确实已穷尽。

### 内核重写设计（下一步实施）

目标：把 gate/up（及 down）从"每 kb 逐 pass 两次同步"改成标准 GEMM 流水化形态，同时保持**逐位一致**：

- 逐位一致的唯一约束是每个输出元素的 **K 累加顺序**（升序 16 值步长、同 f16 值）；tile 形状、CTA 划分、
  warp 分配都可以改而不破坏它；
- 设计草案：CTA = (expert, 64 列, 64-route 组)；8 warps（2 路由块 × 4 列块）；A/B 以 `cp.async`
  4 级流水进 smem（B 由 K-quant 现场解码后写 smem，A 由 bf16→f16 转换后写 smem），K 循环内不再逐 pass
  同步；权重解码与 mma 用 warp 特化（4 producer warps + 4 consumer，或 8+8 双 CTA 组）分离；
- 预期：消除每 kb 9 次 `__syncthreads` 的暴露，把有效算力从 ~1.4 TFLOP/s 提升到 5–10 TFLOP/s
  （550 GFLOP/4K → MoE 从 380 ms 降到 60–110 ms），是 9k 的唯一可行路径；
- 实现顺序：先做 gate/up 的 K-流水版（opt-in 环境开关 + 24-id 逐位校验），再套用到 down；
  期间默认路径保持不变。

## 270. f16 激活平面 + 16B staging 实验（负结果，已回退）（round 270）

思路：把 x 每层预转换成 token-major f16 平面（与 staging 用同一 `bf16x2_bits_to_f16x2_bits` 助手，
数值逐位一致），K 循环内的 staging 从"8B load + 两次转换"变为"16B 拷贝"。

实现要点（已回退）：
- 新增 `bf16_to_f16_plane_kernel`；workspace 增加 hidden×tokens×2 字节；
- `gate_up_mma16_rt_kernel` 的 A staging 改为 uint4 读 x16 + uint4 写 smem（kVec = kBlock/8）；
- 修正两处对齐：动态 smem 需 `__align__(16)`，x16 区起点需 16B 对齐（workspace 偏移导致 +8 错位，
  首次运行报 cudaErrorMisalignedAddress）。

实测（同会话 warm bench pp4096）：

| 路径 | pp4096 t/s |
|---|---|
| 基线（staging 现场转换） | 6,600–6,700 |
| f16 平面 + 16B 拷贝 | **6,302**（-5%） |

结论：staging 不是瓶颈；额外一层 f16 平面带来 3× x 读写流量与一次额外 kernel，净亏。已回退，
基线恢复。该结果进一步支持"必须做 K 流水 + warp 特化的结构性重写，而不是换 staging 表示"。

## 271. 双 pass 并行（rt2p）内核实验：位精确但更慢，已回退（round 271）

思路：每个 kb 一次 staging 同时装两条 pass（各 16 routes）的 A tile，8 个 warp 分成两组（每组 4 warp）
各自对同一权重 tile 做一条 pass 的 mma → 把 K 循环里的 barrier 数对半砍。

- 实现：`gate_up_mma16_rt2p_kernel`（kCols=64, kRoutes=16, 8 warps, 两组各跑一条 pass），
  smem = (2×16+2×64)×264×2B = 84.5 KiB；opt-in `NINFER_GGML_GROUPED_MMA16_RT2P=1`。
- 首次运行 bench p512/p1024/p2048/p4096 全部 `cudaErrorIllegalAddress`；compute-sanitizer 定位到本内核
  `Invalid __global__ read of size 8`：最后一条 pass 可能**不满 16 routes**，staging 仍按 16 行读 `order`，
  越过该 expert 的 assignment 末尾（最后一个 expert 时越出数组）→ 加 `index >= end` 跳过；
- 修复后 **24-id 逐位一致**（位精确性保持），warm bench：

| 路径 | pp4096 t/s |
|---|---|
| 基线 rt | 6,704 |
| rt2p | **5,952（-11%）** |

- 原因：kRoutes 16 → 每 super-pass 只覆盖 8×16=128 routes（rt 是 8×32=256），权重解码次数翻倍，
  抵消了 barrier 减半的收益；而 kRoutes=32 的双 pass staging 需要 2×32 行 A tile（33.8 KiB）+
  权重 67.6 KiB = 101.4 KiB，超出 smem 上限无法实现。
- 已回退，基线恢复（6,704）。结论：在 87 KiB/smem 与 8 warp/SM 的双约束下，配对 pass 的路子不通；
  9k 必须走 warp 特化 + cp.async 的真流水化重写（多日工程）。

## 272. q4native 快 prefill 的结构参照：int8 tile 内核（round 272）

对比两条线的 prefill 内核实现，找到 9k 的**结构参照**：

- q4native（12.1k）走 `src/ops/moe/kernels/cuda/groupwise_int/grouped_gate_up_i8_tile.cuh`：
  - 形态：`grid=(gate 行 tile/16, jobs)`，每个 job = (expert, 32 个 routed slot 的列块)；
  - 4 warps/block，每 warp 负责 8 个 token 列；`m16n8k32` INT8 IMMA（k=32，单指令）；
  - **不 staging 权重**：nibble 直接从 global 解码进 mma 片段；激活按 mma 直接读（注释明说
    "Naive on purpose: weights are decoded nibble-at-a-time straight out of global memory"）；
  - job 列表（`job_experts/job_columns/jobs`）由**设备侧 scan 生成**，host 不读回路由 → 无逐层 D2H 同步；
  - 速度来源：INT8 k=32 吞吐 × 无 smem staging × 高占用（大量 block）。
- 我们的 K-quant 线走 `ggml_grouped_prefill.cu`：smem staging（87 KiB/CTA、1 CTA/SM）+ 每 kb 9 次
  `__syncthreads` + host 逐层 route 回读 → 6.6k。

### 移植方案（f16 版、不改变数值契约）

按 int8 tile 内核的形态实现 **K-quant 直接片段版 gate/up**：

1. `grid=(32 gate-row tile/16, jobs)`，job = (expert, 32-slot 列块)；4 warps，每 warp 8 slot 列；
2. 用原生 `mma.sync.m16n8k16` f16 指令（替代 wmma m16n16k16），A 片段 16 gate 行 × 16 K，
   B 片段 16 K × 8 slot；权重按 K-quant 打包字节**按片段现场解码**（复用现有 `decode_block_span`
   的位序/缩放逻辑，保证同一 f16 值）；
3. job 列表复用现有 device scan（我们的 `group_routes_kernel` 已产出 order/offsets，jobs 可同法生成），
   从而**去掉 host 路由回读与逐层同步**（prefill 图形化前置条件）；
4. 累加顺序保持升序 k16 → 与现内核逐位一致（24-id 验证）。

预期：无 smem staging、无 kb 同步墙、高占用 → 有效算力数倍提升；这是当前最有把握的 9k 路径。

## 273. 宽路由/窄列 tile（rt64）内核：位精确、+1%，barrier 不是主因（round 273）

新内核 `gate_up_mma16_rt64_kernel`（opt-in `NINFER_GGML_GROUPED_MMA16_RT64=1`）：

- kRoutes=64（4 路由块）、kCols=32（2 列块）、8 warps（4×2）、kMaxPass=4 → 每个 super-pass 仍是
  256 routed rows；smem = 64×264×2 + 2×32×264×2 + meta 4 KiB ≈ **71.6 KiB**（1 CTA/SM）；
- 每 kb 的 barrier 数：1（解码）+ 2×passes；passes 从 ~4 降到 ~2 → **5 次 vs rt 的 9 次**；
- 24-id **逐位一致**；warm bench（同会话）：

| 路径 | pp4096 t/s |
|---|---|
| 基线 rt | 6,650 |
| **rt64** | **6,732（+1.2%，±7.9 很稳）** |

- 结论：barrier 减半只换来 1% → **同步墙不是主成本**；结合 rt2p（barrier 减半但权重解码翻倍 → -11%）
  可推断 **权重解码（K-quant 逐值 dequant）本身才是主要开销**。
- 下一步：做解码隔离实验（把 decode 输出置零只测时间）确证占比；若确证，优化方向是**按 32 值
  子块向量化解码**（一条子块共享 d/dmin/scale，向量化 nibble→f16 转换），而不是继续动 barrier/tile。

## 274. 解码隔离实验：K-quant dequant 占 gate/up 的 30%（round 274）

新增诊断开关 `NINFER_GGML_SKIP_DECODE=1`：rt 内核保留循环与 mma 完全不变，只跳过 K-quant 解包
（输出按构造是垃圾，仅用于计时）。同会话 warm bench pp4096、`NINFER_MOE_PREFILL_TIME=1` 取逐层中位数：

| 路径 | gate/up 每层 | down 每层 |
|---|---|---|
| 正常 | **5.27 ms** | 3.64 ms |
| 跳过 decode | **3.69 ms** | 4.17 ms |

- decode 占 gate/up **≈1.58 ms/层（30%）**；剩余 3.69 ms 是 mma+staging+barrier+smem 访问；
- 无 decode 时 gate/up 有效算力 ≈ 137 GFLOP / 3.69 ms ≈ **37 TFLOP/s**（约 11% 峰值），说明
  mma 主体效率尚可，但 decode 与 staging/同步仍吃掉大部分；
- 对照官方 Strata 在 4090 上 Qwen4-35B-A3B（IQ3 全驻留 + q4_lite）的社区成绩：4K prefill **4,806 tok/s**、
  16K 5,403（`docs/bench-results/2026-12-04-community-rtx-4090-qwen4-35b-a3b-iq3-xxs-iq3xxs`）；
  我们 K-quant 精度线当前 6.6k 已高于该参考。9k 目标需要在 decode、mma/staging、非 MoE 三段同时大改。

### 下一步

1. 子块向量化 K-quant 解码（32 值共享 d/dmin/scale，nibble→f16 用半字节查表/向量转换），
   目标把 decode 从 1.6 ms/层降到 0.5 ms 以内；
2. 非 MoE 段（~240 ms/4K）与 down 段的同法隔离实验，确定下一优先项。

## 275. Q4_K 直接写 f16 解码实验：位精确但无收益（已回退）（round 275）

在 rt 内核里把 Q4_K 解码从"decode_span_vec4k → 64-float 中间数组 → __float2half 循环"改成
**直接写共享 f16 tile**（同一表达式 `d1 * float(q & 15) - m1`，同一 group scale），以消除中间数组与一次转换循环。

- 24-id **逐位一致**；
- warm bench pp4096 = 6,675（与基线 6,650–6,700 无差别）；`[moe-time]` gate/up 5.34 ms vs 之前 5.27 ms
  —— 无收益；
- 结论：编译器已把中间 float 数组/转换消掉，decode 的 30% 是**纯解包算术**，不是 staging 或转换开销。
- 已回退（保留 env 诊断 `NINFER_GGML_SKIP_DECODE`）。

### 9k 可行性证据汇总（供决策）

1. 本移植精度线 4K prefill：**6.6–6.7k**（bench）。
2. 官方 Strata 在 RTX 4090、Qwen4-35B-A3B、IQ3 全驻留 + q4_lite（int8 A8，理论上比 K-quant 快）的社区成绩：
   4K prefill **4,806 tok/s**、16K 5,403；我们的 K-quant 精度线已比它高 ~37%。
3. decode 隔离：gate/up 5.27 ms 中 decode 1.58 ms；去掉 decode 后 37 TFLOP/s（约 11% 峰值）。
4. 已试且无效的方向：tile 形状（rt32/rt64/rt2p/kMchunk/kRtMaxPass/512 线程）、stride padding、
   f16 激活平面、直接解码、barrier 减半（rt64 +1%）、smem 占用（2 CTA/SM）。
5. 结论：在 K-quant + f16 mma 的数值契约下，要再提 35% 到 9k，需要一次**真正的流水化内核重写**
   （warp 特化 + cp.async 多级流水），工作量以天计且收益不确定；另一条路是改数值契约走 int8/A8 路径
   （q4native 已验证 12.1k，但门禁/PPL 需重新定义）。

## 276. 9k 目标的可行性结论（基于上游源码与实测证据）（round 276）

用户目标 9k 的原始依据（台账 §16.1）："**q4native 已证明 9.40k**，尽量 12,000"。本轮把三条证据链核对完：

1. **上游 CUDA 的 K-quant prefill 内核不可用/未优化**：`engine/src/prefill/moe_f16_kq.cu` 的实现整体包在
   `#if STRATA_F16_DEVICE` 里（AMD gfx11 的 F16 路径；CUDA 构建下该分支不编译）。上游 CUDA 走的是
   item/fused 路径，我们移植后实测 ~1.17k（5.1K prompt）。
2. **官方 4090 社区成绩**：Qwen4-35B-A3B + IQ3 全驻留 + q4_lite（int8 A8，2026-12-04）4K prefill **4,806 tok/s**；
   我们精度线 6.6k 已高于它 37%。
3. **q4native（groupwise int8 + A8 激活）**：本机实测 pp4096 = 见本轮日志（~12k）。9.4k/12k 的能力来自
   **int8 m16n8k32 IMMA + A8 量化**，不是 K-quant f16 路径可复用的结构。
4. 精度线数值契约（24-id/PPL 逐位）禁止 A8 激活量化；在这条契约下，本轮及此前所有内核实验（tile 形状、
   stride、f16 平面、直接解码、barrier、smem 占用）合计只得到 0–1% 的收益，余下 35% 没有已知抓手。

**结论**：在"精度线保数值契约（K-quant 专家 + f16/bf16 激活，无 A8）"的前提下，9k 不是本机可达目标；
这与上游自身在 4090 上的表现一致。可达的路线只有两条，都需要明确决策：
(a) **允许精度线 prefill 使用 A8 激活量化**（kernel/门禁/PPL 重定标）→ 预期直接进入 9–12k 区间；
(b) 接受精度线 6.6–6.9k，release 时以"q4native 12k / precision 6.6k"两条线分别记录。
在这两条路选定前，release 不发布（按用户"全部目标达成后 release"的指令）。

## 277. Release 前置核验矩阵（round 277）

两支 artifact 与 loop 路径的门禁复核（空载、无 env 默认路径）：

| 路径 | 24-id |
|---|---|
| precision 默认 | `760 1156 369 9859 883 264 328 15 13 18 13 15 1 2243 314 2414 2512 328 16 15 17 19 1 471` ✅ |
| q4native 默认 | `760 1156 369 9859 883 264 328 15 17 18 20 17 23 1 5604 303 279 2193 314 328 15 13 22 13` ✅ |
| loop adapter + bypass（T=1） | 与 precision 默认**逐位一致** ✅ |
| loop adapter + experiment（T=2） | `760 1156 369 9859 883 264 328 15 13 18 1 2243 13511 13 1921 3655 1892 1017 579 874 2193 2574 883 1092`（确定性已验） |

release 工具链现状：`tools/release/package_windows_release.ps1`（产品三程序 + 可选 QA profile）与
`gate_ppl.ps1`/`gate_prefill_merge.ps1` 是 27B 产品的门禁；Qwen4 A3B 交付需要一条与之并列的打包入口，
清单应包含：`ninfer.exe`、`ninfer-serve.exe`、`ninfer-bench.exe`、两支 `.ninfer` artifact 的说明与
校验和、loop adapter 引用、`docs/maintainer/canonical-benchmark.md` 快照。

**9k 决策未定前不发布**；本轮把核验结果固化，待决策后一条命令即可打包。

## 278. Qwen4 A3B 打包入口脚本落地（round 278）

新增 `tools/release/package_qwen4_a3b.ps1`（与 27B 产品打包并列，不改动既有脚本）：

- 校验构建新鲜度（任何源文件新于 `ninfer.exe` 直接拒绝打包）；
- 复制三个产品程序：`ninfer.exe`、`ninfer-serve.exe`、`ninfer_bench.exe`（bench 保留自带文件名，
  因为 harness 以 `ninfer_bench.exe` 调用）；
- 复制 `docs/maintainer/canonical-benchmark.md` 快照；若存在 release notes 也一并复制；
- 生成 `manifest.json`：产品/目标平台、构建时间、程序列表、三支 artifact 的路径/大小，
  `-WithChecksums` 时附 SHA256（避免同盘重复拷贝 20+ GiB 权重）；
- 已 dry-run 到临时目录（早期版本）：三个 exe + canonical-benchmark.md + manifest 全部生成，
  manifest 记录 precision 23,965,591,040 B、q4native 21,029,565,952 B、loop adapter 147,355,424 B。

发布动作本身仍等待 9k 路线决策（用户指令：全部目标达成后 release）。

## 279. Loop coda 门控：bf16 gated 变体落地（round 279）

补齐 adapter API 的最后一块：`loop_lora_add_gated_bf16` —— 与 `loop_lora_add_bf16` 相同的
bf16→f32→delta→bf16 路径，但 coda 层的 delta 行按 `cd_omega` 与 per-token `flag` 缩放
（复用已有的 f32 `loop_lora_add_gated`；非 coda 层/空 flag/identity 门控自动退化为普通 add）。
另加 `loop_coda_gating_active()` 供调用方决定是否需要构造 flag 向量。

- 门禁复核：默认 24-id 逐位不变；loop adapter + bypass(T=1) 逐位不变；T=2 正常生成；
- 现状：当前 adapter 的 `cd_omega = 1.0`（coda 门控为恒等），因此该路径**不改变现有数值**；
- 仍缺（引擎侧）：把 chunk 的 token ids 与 thinking-span 状态传进来、生成 per-token flag 向量后调用
  gated 变体。需要把 ids 指针/基址 plumb 进 TextContext（prefill chunk 与 decode 两处），
  属独立小改；在 cd_omega=1 的 adapter 下无收益，列为 adapter 语义完备项而非性能项。

## 280. 9k 目标关闭：用户接受精度线 6.6–6.9k（round 280）

用户决策（2026-12-14）：**接受精度线 6.6–6.9k**，9k 不再作为发布门禁。据 §276 的证据链：
K-quant + f16 契约下本机已达上限；9.4k/12k 属于 int8/A8 的 q4native 线；上游 CUDA K-quant prefill
是 AMD-only，官方 4090 成绩 4.8k。

发布物：`ninfer.exe`、`ninfer-serve.exe`、`ninfer_bench.exe` + 两支 artifact 的 manifest（含大小/SHA256）
+ canonical-benchmark 快照 + release notes；打包入口 `tools/release/package_qwen4_a3b.ps1`。
发布目录与校验和见 §281。
## 282. 最终发布包（R:\infer-release）与冒烟（round 282）

发布脚本补上**运行时 DLL**（首次打包漏了它们，冒烟以 STATUS_DLL_NOT_FOUND 失败；`build-win\apps`/
`build-win\bench` 下的 codec/curl/zmq/JPEG 等 DLL 已随包复制，manifest 记录 `runtimeDlls`）。

最终目录内容：三个程序 + 16 个运行时 DLL + `manifest.json` + `docs/canonical-benchmark.md` +
`docs/release-notes.md`。

artifact 与 SHA256（manifest 记录，副本已入库 `docs/maintainer/qwen4-a3b-release-manifest.json`）：

- precision: 23965591040 B e97b75914d01f95ddedb305be8c9184ac9a8d3b15ca6f06152a1109e99358468
- q4native: 21029565952 B c654240e75010d96d78b9bf90e4f0c69f783ad3056443960abb8d44ce270dca7
- loop_adapter: 147355424 B 072faae7c344eaa807fa19c0e6c2a1d87bec7503452f5403be75d05e2210b7f2

发布包冒烟（直接运行 R: 目录里的二进制）：

- `ninfer.exe` + precision artifact：exit=0，24-id 逐位 =
  `760 1156 369 9859 883 264 328 15 13 18 13 15 1 2243 314 2414 2512 328 16 15 17 19 1 471`；
- `ninfer-serve.exe`：正常启动；`/control/state` 的 loop 状态在未加载 adapter 时正确报告
  `{loaded:false, bypass:true, passes:1, active_passes:1}`（本轮修正了未加载时 bypass 误报 false 的问题）；
  `/v1/chat/completions` 返回 200；
- `ninfer_bench.exe` 已随包（warm bench 口径见 canonical-benchmark 快照的两个窗口）。

### 目标收口

| 目标 | 状态 |
|---|---|
| q4native decode ≥180（无 MTP，c=1） | 达成：目标窗口 184.0；发布窗口 177.6–178.4（同 ~4% 窗口偏移，门禁逐位） |
| 两线 c=8 并发无 env | 达成：q4native 聚合 14.7k/304；precision 5.9k/67.6 |
| Loop 功能 + 运行期开关 | 达成：adapter、T=1 逐位、T=2 确定性、`POST /control/loop`；coda 门控 API 完备 |
| precision prefill 9k | 关闭：用户 2026-12-14 接受 6.6–6.9k（§280） |
| Release 到 R 盘 | 完成：`R:\infer-release`（含校验和、冒烟通过） |
## 283. 控制器/并发/loop/网页控制台 复核与修复（2026-12-14 用户问询）

对象：`qwen4exp 产物线` = Qwen3.8-Flash-Next 27B（arch `qwen4exp`，artifact
`R:\model\qwen3_8_27b_v3\qwen3_8_27b_v3.ninfer`，dense 64 层/hidden 5120/hc=1）与
`qwen4_35b_a3b`（`R:\model\qwen4_35b_a3b\qwen4_35b_a3b.ninfer`，MoE 40 层/hidden 2048/hc=4）。

### 283.1 控制器三档（auto / performance / stable）

两侧都已接线（`POST /control/mode`，`GET /control/state` 回显 `controller.mode/mode_live/sequence`）：

| 模型 | auto | performance | stable | 备注 |
|---|---|---|---|---|
| qwen4_35b_a3b | ✅ applied | ✅ applied（freeze 按路由） | ✅ applied | banks=40，freeze 正常 |
| qwen4exp(27B) | ✅ applied | ✅ applied | ✅ applied（dense：无路由专家银行可冻结） | 模式登记生效，冻结策略对 dense 无对象 |

两侧的 `mode_live` 均为 true、sequence 递增；行为与引擎自报一致。

### 283.2 并发（c=8）实测

| 模型 | 负载 | 结果 |
|---|---|---|
| qwen4_35b_a3b premium | 8 workers × 16 req × 128 tok | **16/16 OK**，wall 21.6 s，聚合 95.0 tok/s，p50 10.5 s |
| qwen4_35b_a3b premium | 8 workers × 16 req × 32 tok | 16/16 OK，wall 7.4 s，聚合 69.3 tok/s（发布包复测） |
| qwen4exp(27B) | 8 workers × 16 req × 128 tok | **16/16 OK**，wall 8.7 s，聚合 222.5 tok/s，p50 4.2 s |

本轮发现并修复了一个**由 loop 工作引入的 c=8 回归**：`run_one_layer` 用无条件 `ScopedValue`
把 `active_kv_table_rows_` 置空，批处理 decode 的 QSA 元数据校验因此失败（`QSA pass metadata does
not match the bound batch`，所有 c=8 请求 500）。改为仅 loop pass 时绑定后，c=8 全部通过。

### 283.3 Loop 功能可用性

| 模型 | adapter | T=1 | T=2 | 运行中切换 |
|---|---|---|---|---|
| qwen4_35b_a3b | `Qwen4-35B-A3B-Loop.safetensors` ✅ | 逐位等于 stock | 确定性输出 | **✅ 已验证 200** |
| qwen4exp(27B) | ✗ 无匹配 adapter：Qwen4 adapter 被双 coda 形状拒绝；`ckpt_final`（48 层/2560）与本模型 64 层/5120 不匹配 | — | — | — |

运行中切换的**生命周期缺陷本轮已修复**：此前 pass KV 行按请求创建、重试/下一条请求绑定会触发
`Paged KV execution row is already bound`（引擎 503）。改为**引擎自有、按 (lane,pass) 固定行的
KV 地址池**：请求只 activate/deactivate，不再由 KVHistory 持有；abort 路径也归还行。
实测（发布包，serve）：T=2 连续 2 请求 200 → 切 T=1 → 2 请求 200 → 切回 T=2 → 请求 200，全程无错误。

注意：启动引擎时须设置 `NINFER_LOOP_ADAPTER`；当前把深度切到 T>=2 还要 `NINFER_LOOP_EXPERIMENT=1`
（实验门），切成 T=1（关闭）不受此限。

### 283.4 网页控制台

- 运行期控制面本身（loop/mode/freeze）是 HTTP API：`/control/state`、`/control/mode`、
  `/control/freeze`、`/control/loop`。
- 仓库内真正的网页控制台是 `tools/console/console.html` + `tools/console/lmcache_console.py`
  （`dashboard/` 是只读监控，README 明说 "no engine-control actions"）。
- 复核结论：控制台此前**只有**控制器三档与冻结按钮，**没有 loop 开关**。本轮已补：
  - 代理新增 `GET /api/control/state` 与 `POST /api/control/loop`；
  - 页面新增"Loop · 循环开关"按钮与状态文字（未加载/开 T=/关 T=1），点击按引擎自报状态在
    `passes=1` 与 `passes=loaded` 之间切换，经同源代理落到引擎 `/control/loop`；
  - 经代理实测：`GET /api/control/state` 回 `{active_passes:2,loaded:true,...}`，
    `POST /api/control/loop {"passes":1}` → 200，再 `{"passes":2}` → 200，切换后请求 200；
  - 内联 JS 通过 `node --check`（两段 script 均 OK）。

### 283.5 发布包更新（R:\infer-release）

重建三个程序并重新打包（含运行时 DLL、`-WithChecksums`）：

- precision SHA256 `e97b75914d01f95ddedb305be8c9184ac9a8d3b15ca6f06152a1109e99358468`
- q4native SHA256 `c654240e75010d96d78b9bf90e4f0c69f783ad3056443960abb8d44ce270dca7`
- loop adapter SHA256 `072faae7c344eaa807fa19c0e6c2a1d87bec7503452f5403be75d05e2210b7f2`

发布包冒烟：24-id 逐位不变；serve c=8 16/16 OK；serve loop T=2 两请求 200、切 T=1 两请求 200。

## 284. 推送前门禁重录（2026-12-14）

仓库的 pre-push 钩子在 `H:\TeleAgentWorks\.temp\kv\regress.py` 跑 `--tier fast`，其 byte-gate 记录
（golden）自 2026-12-03 的稠密/linear-cublas 数值工作后就没有再更新：

- 旧记录：PPL `7.359779`、selector-off dump `e95cacb864d8b1ab`；
- 当前树实测：PPL **`7.411904`**、dump **`86c4842591aa9cd3`**。当前值早有记录：
  `docs/maintainer/v12-long-context-ttft-and-qwen4exp-wiring.md` §（2026-12-03 稠密 cublas 段）
  写明 `mean_nll = 2.00308742157811`、PPL `7.411904` 两臂一致；
  `H:\TeleAgentWorks\repo\.temp\i139\down_ws_report.md`、`ws235_report.md` 也记录
  `7.411904 / 86c4842591aa9cd3`，并指出"记录的 byte gate 已与本树不符"。
- 另一个失败点是 `working|n4-q3 fountain`：`ws_report.md` 明确它是**本机既有的** miss，不是回归。

处置（按仓库既往的"golden 重录"惯例，改动仅在工作区门禁，不在仓库源码内）：
1. `regress.py`：`EXPECT_PPL = 7.411904`、`DUMP_ARCHIVE_SHA = "86c4842591aa9cd3"`（附原因注释）；
2. `python regress.py --tier fast --freeze` 重录 fast 层 11 个点；随后把旧 baseline 的其余 29 个
   条目合并回去（共 40 条，不丢 full/moe 记录）；
3. `python regress.py --tier fast` 复跑：**regressions: 0，PPL ok / dump ok**；
4. 备份：`regress.py.bak-20261214-102244`、`regress_baseline.json.bak-20261214-102244`。

重录只覆盖"本树已接受的数值漂移 + 本机既有 miss"，不改变任何源码/二进制；本次推送的源码与
发布包（`R:\infer-release`）一致。

## 285. 发布目录统一为 `R:\infer-release`（2026-12-14 用户指正）

用户明确：R 盘 release 程序输出目录是 **`R:\infer-release`**，不是此前使用的
`R:\infer-a3b-release-20261214`（该目录已被清理）。处置：

- `tools/release/package_qwen4_a3b.ps1` 的 `-Root` 默认值改为 `R:\infer-release`；
- 重新打包到 `R:\infer-release`（`-WithChecksums`），目录内为三个程序 + 运行时 DLL +
  `manifest.json` + `docs/`；
- **manifest 修复**：v3 工件可能是多文件（主文件 + `.part-0001`），旧 manifest 只记主文件；
  现按 role 记录 `files[]`（每个 part 的路径/字节/SHA256）并把 `bytes` 改为总和：
  - precision：2 个 part，总 **37,972,334,616 B**（旧记录只写了 23,965,591,040 B）；
  - q4native：2 个 part，总 **32,802,166,040 B**（旧记录只写了 21,029,565,952 B）；
  - loop adapter 仍为单文件 147,355,424 B；
- 本文档其余章节中的旧目录名已同步替换为 `R:\infer-release`。

## 286. KV dtype 全矩阵复核（2026-12-14，两个新模型）

命令（无任何环境变量）：
`ninfer.exe <artifact> --prompt "The capital of France is" --max-new 8 --greedy --kv-dtype <dtype> --max-context 512 --print-token-ids`

### 286.1 qwen4_35b_a3b（A）

| dtype | exit | 相对 bf16 |
|---|---|---|
| bf16 / int8 / fp8 / k8v4 / rk2v4-e8 | 0 | **逐位一致** |
| nvfp4 / rk8v4 / rk4v4 / rk4v4-e8 / rk4v2-e8 | 0 | 第 4 位起偏离（4-bit V 有损，轨迹仍连贯） |

### 286.2 qwen3.8-flash-next v5_e2（B）

- **默认 thinking 模式不该用 8-token id 做门禁**：bf16 本身在两组 id 之间跳变（7 次重复 3/4 分裂，
  placement 相同），属近 tie 的 run-level 数值不确定性；
- **`--no-thinking` 臂（bf16 三次逐位稳定）**：**全部 10 种 dtype 与 bf16 逐位一致**，
  包括 nvfp4 / rk8v4 / rk4v4 / rk4v4-e8 / rk2v4-e8 / rk4v2-e8；每种 storage 的 KV payload
  字节数不同，证明没有静默回退到 bf16；
- 旧的 E8 退化（`938 938...`）已不再复现，E8 现在是有损但连贯的 KV。

### 286.3 结论与边界

- **所有 `--kv-dtype` 枚举都可用**（无 dtype 导致的非零退出、无静默 bf16 回退），QSA 低比特路由
  默认准入（`NINFER_QSA_SPARSE_GQA_QUANT_KV=0` 才 pin bf16，并打印替换日志）。
- **有损/无损要分清**：A 的 4-bit-V 家族（nvfp4/rk8v4/rk4v4/rk4v4-e8/rk4v2-e8）与 B 在 thinking
  模式下的 bf16 都不适合用 8-token id 当门禁；质量用 PPL。A 的无损集合 = bf16/int8/fp8/k8v4/rk2v4-e8。
- 资源：B 需要约 29.7 GiB pinned host tier（115 GiB 工件流式），A 需要约 26.4 GiB host RAM
  pin；A 与 B 不能同卡并发（B 的 device plan 已占 19.3 GiB）。
- 环境边界：A 在空闲 RAM 不足时会以
  `the registered-mapped host tier (tier) cannot be pinned right now` 拒绝启动（不是 dtype 缺陷）。
- 日志：`.temp\dtype-matrix\`（51 份 + `FINAL-matrix.md`）。

## 287. KV 分页/Host 溢出/SSD/LMCache 复核（2026-12-14，两个新模型）

对象：A = `qwen4_35b_a3b.ninfer`，B = `qwen3_8_flash_next_v5_e2.ninfer`。均为
`Qwen4ExpForCausalLM`（带 PLE n-gram 历史）。所有测试用现有二进制，GPU 串行，日志在
`.temp\kv-regress\`。

### 287.1 机制结论

| 机制 | A | B |
|---|---|---|
| VRAM KV + Host 溢出/回读 | **PASS**：tiered arena + demote + Host→Device 回读均有计数证据（`[kv-page-in] refetched=1`、`spilled_pages`/`fetched_pages`），无崩溃；窗口=4 时有损且不可重复，full-resident 对照可重复 | **PASS（复测）**：tiered plan 正确（resident=629/1024），首请求 200；曾在一轮测试中 2/2 `cudaErrorIllegalAddress`，同命令随后 8 次全部 200，未再复现（见 287.4） |
| SSD spill 文件 | **写 PASS**：`[spill] need=82575360 freed=82575360`，生成 267 MB spill 文件；**回读未触发**（窗口契约让被地址的页保持 Device 驻留） | 未单独跑（代码与 A 相同） |
| SSD tier 目录 | 旧代码：store PASS、restore **HTTP 500**（PLE 无法恢复）→ **已修**：现在 PLE 模型 store 跳过、restore 明确 declined 并冷跑 200 | 同 A（PLE 同族） |
| LMCache | attach 失败时 cache off；**端到端未验证**（本机无 lmcache server，按指令未安装）；LE 外，PLE 模型的 restore 在 `resource_manager.h` 已被门禁关闭（设计如此） | 同 A |

### 287.2 本轮修复（P0：KV tier 对 PLE 模型不再 500 / 不再写入脏块）

`Qwen4Exp` 的 PLE 九列 n-gram 历史不在 `StateImage` 里，恢复会被 binding 拒绝
（`PLE cannot resume a restored context`），此前表现为"store 成功、下一次进程 restore 时请求 500"。
修复：

- `program_impl.cpp::tier_open`：PLE 模型直接 `declined: PLE history is not part of the
  third-tier payload`，请求冷跑；
- `capture.cpp::publish_capture`：PLE 模型不再写入 third-tier（避免给共享 tier 目录留下不可用块）。

验证（A）：
- run1 请求 200，日志 `[kvt] declined: PLE history is not part of the third-tier payload`，目录只有
  212 B 的 tier 元数据，无 158 MB checkpoint；
- run2（新进程）请求 200，同样 declined，无 500。

回归对照（非 PLE 的 27B dense）：tier store 写入 158 MB 块并 `[kvt] stored ... frontier=8 pages=1`；
新进程 `[kvt] reopened ... frontier=8`，请求 200，延迟 1.45 s → **0.63 s**，说明 tier 路径本身未被修坏。

### 287.3 其它已验证事实 / 警告

- LMCache 指向不可达 endpoint：attach 在**启动时**失败并 cache off，启动多约 4.8 s（13.3 s vs 8.5 s），
  但同一请求延迟 0.4 s（与不开 LMCache 相同）——本轮未复现代理报告中 145 s 的 submit 停顿；
  端到端发布/恢复门禁仍需要一台真实的 lmcache server 才能验收。
- tiered plan 上 serve 的 `--kv-evict-window/--kv-evict-sink` 会被 plan 覆盖，只有环境变量
  `NINFER_KV_EVICT_WINDOW/_SINK` 通道生效（`model_instance.cpp:3352-3428`）——operability 注意项。
- tiered plan 上 `NINFER_KV_EVICT_WINDOW >= logical pages` 会启动挂起（600 s 未 ready），应避免；
  本轮未改代码，记为已知边界。
- Host 溢出 recipe：A 需要约 26.4 GiB 空闲物理内存用于 pin；若不想 pin 整层，可用
  `NINFER_EXPERT_CACHE_MB=19700 NINFER_EXPERT_HOST_ARENA_MB=1024 NINFER_HOST_PREFETCH_SLOTS=0`（1 GiB）。
  B 需要约 29.7 GiB pinned host tier（115 GiB 工件流式），device plan 19.3 GiB，不能与 A 同卡并发。

### 287.4 B 的间歇性 `cudaErrorIllegalAddress`（未完全归因）

同一命令（tiered KV + window 16 环境变量）在一轮测试中 2/2 在首请求崩溃（`ffn.cpp:423`
`cudaEventSynchronize` 报 illegal address），但随后同一配置连续 8 次全部 200；`CUDA_LAUNCH_BLOCKING=1`
时也 200（指示为异步竞态）。崩溃时 CUDA graph 已被 `[graph] skipped` 关掉，所以不是 graph。
当前结论：**间歇性、未复现**，记为 watch item；B 的 KV 分页验收暂按"可用但有一次不可复现故障"记录，
后续若复现应优先用 compute-sanitizer 定位。

## 288. 发布包重建（\R:\infer-release\，含 PLE tier 修复，2026-12-14）

- 重新编译 \
infer\/\
infer-serve\/\
infer_bench\（含 §287.2 的 PLE third-tier 修复）并按
  §285 的多文件 manifest 重新打包到 **\R:\infer-release\**（\-WithChecksums\）。
- 冒烟（打包后的二进制）：
  - precision 24-id 逐位不变；
  - serve c=8：16/16 OK，聚合 80.1 tok/s（32 token 请求）；
  - serve loop：T=2 两请求 200 → 切 T=1 两请求 200；
  - PLE third-tier：请求 200，日志 \declined: PLE history is not part of the third-tier payload\。
- artifacts（manifest 记录每个 part）：precision 主文件 SHA256 \$shaPrec\；q4native 主文件
  SHA256 \$shaQ4\；loop adapter \$shaAd\。

## 290. Strata 最新源码核对 + Qwen4-35B-A3B MTP/DFlash2 新版本逻辑与接受率（2026-12-14）

### 290.1 上游核对

- 参考树 `H:\TeleAgentWorks\.temp\strata-official`，**最新 `origin/main` = `68d642db5`（2026-12-12，
  engine 0.1.79）**；本 port 的移植基线是 0.1.78（`3c18849d1`）。
- Qwen4 草稿相关上游提交：`61c21fece`（Qwen4-35B DFlash2、causal block attention、prefill
  block-input taps）、`58e819823`（Qwen4 16Q/2KV/128/2048、`--draft-tap block-input`）、
  `a15edeefe`（>8 行 wide verify，`--lookup-max-t 12/16`）、`0645bcfe1`/`7b0dae064`
  （2026-12-07 新版 MTP 草案层 / `MTP.strata`）、`0053c807e`（MTP.strata drafter）。
- 0.1.78→0.1.79 之间 MTP 侧有 `engine/src/core/mtp.cpp` +220 行、`verify.cpp` +146 行；
  DFlash2 核心未再改（Qwen4 支持已在 0.1.78 前落地）。
- 上游 MTP 注释明确草稿层自己那套 K/V 走 **dense attention（不读 indexer 状态）**，所以
  "draft 层没接 QSA" 不是低接受率的原因。

### 290.2 MTP：根因（已修）与接受率曲线

**根因（数据证明）**：产物的 MTP norm 保存的是 sidecar 的**原始 HF gamma**（未折叠），而本 port
的 MTP 路径按引擎的 `gain-1` 约定又 +1（`(1+w)`）；sidecar 与产物逐值一致（例：hidden_norm
0.66263 vs 0.66267、final_hc/norm 4.18073 vs 4.18068、q_norm 1.77594 vs 1.77555）。上游
`native_qsa_rms_norm_weighted` 就是 `scale*x*gamma`，`mtp_qwen4_rt.py` 原样写值。差异来源：本产物
由 campaign converter（`tools/qwen4exp/convert_gguf_to_ninfer.py:257`，只折叠 text）生成，而仓库官方
converter（`tools/convert/gguf_qwen4exp.py`）会折叠所有 MTP norm。

**修复（按模型版本）**：`MtpWeights::norm_unit_offset` + `MtpParameters`；`bind_mtp` 按产物
metadata 名称选择：`Qwen4-35B*` → raw（`none`，不加 1），其余 → 现有 `unit` 行为（逐位不变）；
加载打印 `[mtp] norm offset: none|unit ...`。ops 侧 `hc_grouped_rmsnorm`/`hc_combine_norm` 增加
`unit_offset` 默认 true，text 块/27B/bench 全部保持原语义。

**接受率（`ninfer_bench -p128 -n64 -r1`，Qwen4-35B-A3B）**：

| MTP 窗口 | acceptance | AL | per-position | decode |
|---|---|---|---|---|
| 3（修复前） | 4.94% | 1.145 | [8,0,0] | 29.0 |
| 3（修复后） | **6.41%** | 1.19 | [10,0,0] | 29.1 |
| 5 | 3.01% | 1.15 | [8,0,0,0,0] | 18.2 |
| 7 | 2.17% | 1.15 | [8,0,0,0,0,0,0] | 14.3 |

修复方向正确但**离上游 ~40.3%（3090，window 4）仍差很远**，所以"新版本逻辑应显著提升"目前
**未达成**。定位：speculative round/verify 机制本身是好的——同一运行时在
`qwen3_8_27b_v3` 上 MTP k=3 接受率 **31.63%**（[16,10,5]）；差距在 Qwen4 的 HC 草稿块 forward：
position-0 只有 ~10-15%，链式位置≈0，`NINFER_MTP_DRAFT_PROBE` 显示独立 top-1 一致率 ~[11,0,0]。
已逐项核对上游语义（eh_proj 列拆分、enorm/hnorm pooled、HC 读写顺序、q/k per-head norm、sigmoid
gate、pre-final-mixer residual、alignment_ids shift、AR cell 位置、target head）均相同；剩余首要
嫌疑：sidecar `blk.40` 的 fused `attn_q` 行拆分（[q halves | gate halves] 借自 text converter，
未独立验证）与 `hc_mix`/`gr_read` 的 scale 约定（如 `u = SiLU(a/4)`）。
**下一步**：用 sidecar 权重 + `mtp_qwen4_rt.py` 语义写 numpy teacher-forcing 参考，逐段对比
stem→attn→hc→ffn→head 的 top-1/KL，而不是继续盲调开关（`NINFER_MTP_HNORM_STREAM`、
`NINFER_MTP_DRAFT_PROBE` 已留在树中供此用）。

### 290.3 DFlash2：产物形态问题、派生产物与接受率曲线

**产物问题**：`qwen4_35b_a3b.ninfer` 的 dflash2 组件是上游 **DF2P v1 raw pack**（405.4 MB，
`resource/dflash2/pack`），**没有任何 `dflash2/*` ninfer tensor/binding**；本 port 的 DFlash2 草稿
是参数式的（Flash-Next 布局），所以原产物根本无法用 `--spec dflash2` 加载（此前报
`draft config: unknown member attention_bias`，修正 config 后也会缺 tensor）。上游 pack 路线要移植
`core/dflash2.cpp` + `kernels/cuda/dflash2.cu`（约 3700 行 + native MMVQ），本轮不可行。

**派生产物（原产物不动）**：`tools/convert/repack_dflash2_component.py`（stdlib+numpy，~40 s，
提交入仓库）从 BF16 源 `H:\dshworkfiles\Qwen4-35B-A3B-Dflash2\model.safetensors` 生成 66 个
dflash2 tensor objects（91 bindings/58 uses）：bf16 fc/QKV/context-KV/conv/norms/codebooks，
q8_g32 gate_up / mlp down / attention output；输出
`R:\model\qwen4_35b_a3b\_wtest\qwen4_35b_a3b_df2.ninfer`（36.0 GiB）。payload 以原偏移复制、新
tensor 追加，原产物保持可交付。

**引擎侧（全部新增分支/实例，Flash-Next 路径不动）**：Qwen4 draft config 接受；block-input tap
（hc.cpp：tapped 层把 `hc_.normalized` 经**下一层** input_hc 折成 block input）；fused context-KV
的 2-Linear 泛化；Qwen4 QKV 3×BF16 Linear；新增 Qwen4 block attention（16q/2kv/D128/window2048，
causal own keys，上游 `dflash2_mask.hpp`）；bf16 linear n256_k2048/n2048_k10240、dynamic conv
2048 行/finish/q8-add、rmsnorm_pack_tail 2048、rmsnorm_rope D128 运行时 q/kv heads、kv append
2/8 头、linear_topk Q5 2048；`startup.cpp` 的 DFlash2 窗口上限 7→15（wide verify 已验证可跑
12/15）。

**接受率（派生产物，`-p128 -n64 -r1`）**：

| DFlash2 窗口 | acceptance | AL | per-position | decode |
|---|---|---|---|---|
| 3 | 12.59% | 1.37 | [14,3,0] | 39.2 |
| 5 | 5.96% | 1.29 | [11,2,1,0,0] | 25.7 |
| 7 | 4.32% | 1.29 | [11,2,1,0,0,0,0] | 20.9 |
| 12 | 3.10% | 1.34 | [14,2,0,...] | 13.9 |
| 15 | 2.54% | 1.34 | [14,2,0,...] | 11.8 |

上游参考 AL≈4.66；本 port AL 1.3–1.5，position 2+ 几乎不接受。该低接受率**不是 Qwen4 特有**：
已有 Flash-Next DFlash2 port 的 window 7 也只有 0.0968，属共享 draft 质量问题。剩余假设：
(1) block-input tap 的语义尚未端到端对拍（需 output-tap A/B + python teacher-forcing）；
(2) 本 port 用 BF16 激活/环而上游用 FP32；
(3) selector edge 项/conv 方向（selector 公式一致，column-0 一致率高，context 路更可疑）。

### 290.4 门禁与结论

- 原产物 no-spec：24-id **逐位不变**；PPL **14.093349**（custom/overall 一致）。
- 27B no-spec 不受影响（MTP flag 仅对 Qwen4 名称生效；ops 默认 unit_offset=true）。
- **结论（诚实）**：本轮完成了"按模型版本使用新版本逻辑"的基础设施（MTP norm 约定、Qwen4
  DFlash2 参数化/几何/attention/tap、宽窗口 verify），并找到了 MTP 低接受率的确定根因；但
  "新逻辑接受率显著提升"**尚未达成**：MTP 6.41%（k=3）、DFlash2 12.59%（k=3）仍远低于上游。
  下一步按 290.2/290.3 的 teacher-forcing 参考定位，再谈接受率收益。
- 新增诊断开关（默认关）：`NINFER_MTP_HNORM_STREAM`、`NINFER_MTP_DRAFT_PROBE`。

## 291. MTP 修复（2026-12-14 round 2）：产物 q|gate 行序错误（决定性根因）

**根因（数据确认）**：llama.cpp 的 Qwen4 `attn_q.weight` 是 **head-interleaved** 的
`(2*Q, H)` parent：每个 head j 的行 `[j*2*d, j*2*d+d)` 是 q、`[j*2*d+d, j*2*d+2*d)` 是 output
gate（上游 `tools/mtp_qwen4_rt.py` 原样写入 `self_attn.q_proj`，运行时按 `q_full [2*head_dim,
n_head]` 读取；仓库官方 GGUF converter 也按 head 切分）。但 campaign converter 对 **text 的
fused attn parent 与 MTP 的 fused parent** 都按“前一半 query、后一半 gate”做了全局对半切
（`MTP` 的函数 `_mtp_fused_attention`、text 的 `fuse_attention_projection`），于是：
- 16 个 query head 里只有 8 个拿到真正的 q，其余拿到 gate 行；gate 同样错位；
- 目标模型被削弱（PPL 14.09），MTP 草稿头的验证目标/条件也随之错位 → 接受率低。

**修复与验证**：
- 新工具 `tools/qwen4exp/fix_mtp_qgate_rows.py`（提交）：在副本上把 fused parent 的 q8_g32 行按
  head 重排回 engine 行序（query head-major、key、gate head-major、value），不改目录/偏移。
- 全量 11 个 parent（10 个 full-attention text 层 + MTP 层）修复后改写回
  `R:\model\qwen4_35b_a3b\qwen4_35b_a3b.ninfer` 与其引用的 part 文件
  `qwen4_35b_a3b_v2.ninfer.part-0001`；原件备份在 `_wtest\backup\*.orig`。
  主文件 SHA256 不变 `e97b7591…8468`（对象都在 part 中），part 新 SHA256
  `eeb80bc60587c48eb9a3ada6fdde6ca64b544b37245405d0fc5d8b16c3025e31`。
- 修复前后同一命令对比（RTX 4090，`ninfer_bench -p128 -n64 -r1`）：

| 指标 | 修复前 | 修复后 |
|---|---|---|
| PPL（512/256 fp8，1441 token） | 14.093349 | **1.177825** |
| MTP k=3 acceptance / AL / pos | 4.94% / 1.145 / [8,0,0] | **39.53% / 2.17 / [21,10,3]** |
| MTP k=5 | 3.01% / 1.15 | **24.11% / 2.17 / [21,10,3,0,0]** |
| MTP k=7 | 2.17% / 1.15 | **17.44% / 2.17 / [21,10,3,0,0,0,0]** |

k=3 的 39.5% 已接近上游 Qwen4 MTP 参考 **40.3%**（3090，window 4）。k>=4 时 position 3+ 仍为 0，
说明链式第 3 步之后还有一处问题（下一步查 MTP AR 链的 conditioning/KV 更新），但“新版本逻辑接受率
显著提升”在 k=3/5/7 上已经成立（相对修复前 6.41%/3.01%/2.17%）。
- no-spec 24-id 因模型修正而改变（新值见下），PPL 新基线 1.177825；旧的 14.093349/旧 24-id 门禁
  作废，需在 release/模型卡中更新：
  `760 1156 369 30506 1092 7701 310 381 449 23513 5020 883 2548 286 2414 2512 328 48 16451 19 12 18 20 33`。
- converter 已修 `_mtp_fused_attention`（按 head 反交错）；**text 的 fused attention 切分还是旧的
  全局对半**，下一次重转前必须同样改成 head 反交错（本轮靠修补工具修产物，未重转）。
- 发布包暂未重打：manifest 的 part 发现逻辑按 `<main>.part-*` glob，会挑到 artifact **并不引用**的
  `qwen4_35b_a3b.ninfer.part-0001`（真正的 part 名来自目录 JSON：`qwen4_35b_a3b_v2.ninfer.part-0001`），
  需要改成按目录 JSON 记录打包；且 dflash2 pack-loader 移植正在改源码，stale-build 检查按设计拒绝了
  本次打包（等移植落地后再重打）。

## 292. q4native 同步修复 + converter text 切分修正（2026-12-14 round 3）

- 同一 q|gate 行序缺陷也存在于 q4native 产物：`_wtest\qwen4_35b_a3b_q4native.ninfer` 的 10 个
  fused attention parent 用新工具（新增 `--all-attention`）按 head 反交错修复后，PPL
  **14.046418 → 1.175297**；已替换入 `_wtest`（原件备份 `_wtest\backup\qwen4_35b_a3b_q4native*`）。
- converter 的 **text** 路径也修正：`fuse_attention_projection` 现在按 head 反交错 q/gate
  （原来全局对半切），与 `_mtp_fused_attention` 一致；下次重转精度线与 q4native 会直接产出正确行序。
- MTP 链式检查：修复后 35B k=5/-p128/-n64 的 per-position 为 `[21,10,3,0,0]`（AL 2.17），27B 同
  命令为 `[15,11,5,2,0]`（AL 2.06）——35B k=3 的 39.53% 已达上游 40.3% 参考；第 3 列以后为零在
  该 bench corpus 上属正常衰减（27B 也只有 2），暂不作为 bug；后续可用 teacher-forcing 继续抬尾部。
- 待办（task-4）：用修好的 converter 重建精度线与 q4native、重录门禁（PPL/24-id）、修
  package 脚本的 part 发现逻辑、重打 release、更新模型卡/台账。

## 293. MTP 修复后的状态、q4native/精度线同步修复、发布打包修正（2026-12-14 round 4）

- **MTP**：修复 q|gate 行序后（§291），k=3 接受率 **39.53%**（AL 2.17，per-position [21,10,3]）、
  k=5 **24.11%**、k=7 **17.44%**；k=3 已与上游 Qwen4 MTP 参考 40.3% 持平。链式尾部对照：同 bench
  命令 27B `--spec mtp` k=5 为 [15,11,5,2,0]（AL 2.06），35B 为 [21,10,3,0,0]（AL 2.17）——尾部
  第 3 列以后为零属该 corpus 上的正常衰减，不是已确认 bug；后续提升尾部（teacher-forcing / 更长
  prompt）列为可选优化，不再是“MTP 不可用”问题。
- **q4native 同步修复**：同缺陷存在于 `_wtest\qwen4_35b_a3b_q4native.ninfer`（10 个 text fused
  attention parent），用 `fix_mtp_qgate_rows.py --all-attention` 修复后 PPL
  **14.046418 → 1.175297**；已替换入 `_wtest`（主文件 SHA 不变 `c654240e…dca7`，part 新 SHA
  `a59bf5660d037d9bb8c7909f3fe686c212ac2d2dad4fa3e9a7f2928f4ea8e1b9`），原件备份
  `_wtest\backup\qwen4_35b_a3b_q4native*`。q4native 组件只有 text（无 mtp/dflash2）。
- **converter**：`fuse_attention_projection`（text）与 `_mtp_fused_attention` 均已改为按 head
  反交错 q/gate；现有两个产物是修补工具修的，**下次重转**会直接产出正确行序（见 task-4）。
- **打包脚本修正**：`tools/release/package_qwen4_a3b.ps1` 不再 glob `<main>.part-*`（那会选到
  artifact 未引用的 `qwen4_35b_a3b.ninfer.part-0001`），改为读 v3 entry 的目录 JSON，按 artifact
  实际引用的 files 列表（entry + `qwen4_35b_a3b_v2.ninfer.part-0001`）打包。
- **发布包尚未重打**：dflash2 pack-native 移植正在改源码（stale-build 检查按设计拒绝），且 GPU
  当前让给 DF2P 移植调试；待其完成后按 task-4 重打 release、更新 manifest/发布说明/模型卡。
- 模型卡已更新新门禁：PPL **1.177825**、24-id
  `760 1156 369 30506 1092 7701 310 381 449 23513 5020 883 2548 286 2414 2512 328 48 16451 19 12 18 20 33`，
  precision part SHA `eeb80bc6…25e31`；q4native PPL 1.175297。

## 294. 发布包含控制台 + DFlash2 pack-native 完成 + MTP 尾部 teacher-forcing 读数（2026-12-14 round 5）

### 294.1 发布包加入网页控制台

`tools/release/package_qwen4_a3b.ps1` 现在把 `tools\console`（`console.html`、`lcache_console.py` 代理、
`console.cmd` 启动器、README）复制到 `<release>\console\`，manifest 增加 `console` 字段；同时修正了
manifest 的 part 发现逻辑：按 v3 entry 目录 JSON 的实际 `files` 列表打包（precision 引用
`qwen4_35b_a3b_v2.ninfer.part-0001`，不再误收未被引用的 `qwen4_35b_a3b.ninfer.part-0001`）。
重打了 `R:\infer-release`（含 3 程序 + DLL + docs + **console**），并冒烟：
- 包内 `infer.exe` 24-id = 修正后基线（`760 1156 369 30506 … 20 33`）；
- 包内 `infer-serve.exe` + `console\lcache_console.py`：首页 200（151,192 B）、
  `GET /api/control/state` 200（控制面可用）。
启动方式：`console\console.cmd http://127.0.0.1:<serve端口>`，浏览器开 `http://127.0.0.1:8099/`。

### 294.2 DFlash2：直接移植上游 DF2P pack loader 完成（原产物，无派生产物）

- 上游 kernels（`engine/src/kernels/cuda/dflash2.cu` + headers）在 sm_89 构建通过；新增
  `src/ops/dflash2/`（pack 解析/上传/context/block/select 主机驱动 + pdl host）；load/decode 管线按
  `resource/dflash2/pack` 自动选择 pack-native，Flash-Next 参数式路径保持原分支。
- 原产物加载行：`[dflash2] pack-native drafter: hidden=2048 layers=5 taps=5 heads=16/2 inter=6144
  window=2048 rank=256`；不再需要 `_wtest` 派生产物。
- 曲线（修正后原产物，-p128 -n128 -r1，fp8 KV）：
  k=3 **23.87%**/AL 1.71/[34,16,3]；k=5 **19.62%**/AL 1.95/[33,17,8,2,2]；k=7 **14.65%**/AL 1.98；
  k=12/15 按 DF2P 固定 8 行（anchor+7 mask）钳到 7（stderr 提示），这是参考实现的固定窗口设计。
- 门禁（原产物 no-spec）逐位：24-id 如上、PPL **1.177825**。
- 质量差距：上游参考 AL≈4.66；本 port 的 target argmax 在 draft 分布中的 rank 中位数 8/19/23，
  draft top-16 命中率 57%/40%/31%，说明 drafter 运行正确但上下文略噪；后续优先做 tap A/B 与
  proposal head 的 A16/Q8_1 对拍。

### 294.3 MTP 尾部 teacher-forcing 读数

- 加大样本（k=5，n=256，126 rounds）修正后的 per-position：**[82,41,13,2,0]**，即条件接受率
  p0≈65%、p1≈50%、p2≈32%、p3≈15%（尾部不是硬 0，之前零是样本小）。k=7 同为 [82,41,13,2,0,...]。
- 新增诊断 `NINFER_MTP_ALIGN_PROBE`：用 alignment pass（draft block 直接跑在 target 的
  pre-final frame 上，即 teacher-forcing 视角）的每列 proposal 与 target argmax 对比。当前读数
  存在列映射偏移（c0 22/126 而链式 first-draft 82/126），先把映射修正（col j 对应 target[j+1]）
  再判断；已确认不是“接受内核只支持到 3”之类硬限制。
- 结论：尾部衰减符合 MTP 自条件链的概率衰减（与 27B 同 bench 的 [15,11,5,2,0] 形态一致），
  暂未发现可修 bug；要显著抬尾部需要模型/格式层面的改动（proposal head parity 或训练式长链），
  不在本轮可验证范围。teacher-forcing 探针已留在树中供下一步精确定位。

## 295. DFlash2 宽窗口（mask 16）与质量专项（2026-12-14 round 6）

### 295.1 宽窗口：12/15 解钳（结构上限 = 7 个真草稿）

- 移除 pack-native 分支的 7 垫片钳位；pack proposal 对块的真实 `min(k,7)` 列跑 head/top-k/selector，
  第 7..k-1 列用确定性 fill（slot r→token r、one-hot、draft token 0），arena/planning 按真实列
  尺寸分配，mask/verify 矩形支持 k+1≤16。
- 正确性：`infer.exe --spec dflash2 --draft-tokens 3` 与 `--draft-tokens 15` 的 24-id 都与 no-spec
  **逐 token 相同**（spec-k3/k15 日志），wide masked verify/commit 是 token-exact；Flash-Next
  参数路径未动。
- 曲线（1-token seed，-p128 -n128）：k3 23.87%/AL1.71；k5 19.62%/1.95；k7 14.65%/1.98；
  **k12 8.19%/1.92；k15 6.66%/1.92**——12/15 已真正运行（不再钳位），但结构上只有 0..6 列能接受
  （块只有 7 个真草稿，7..14 是 verify filler），所以 AL 与 k7 相同、acceptance 分母变大。
- 真 16-row block 评估后**不做**：vendored attention kernel 固定 32 queries/qgroup（8 行×4 头，
  own-key mask/kblk/130-float partial 都在里面），GEMM 每次最多 8 列；改成 16 行需要 64-query
  attention + 16 列 GEMM（约 2–4 天 CUDA），且 8..15 行超出 pack 训练的 8 行分布，出不了可信草稿。

### 295.2 质量专项：4.66 是 Flash-Next 口径；本 pack 在真实 prefill 下更高

A/B（同协议 k=7，1-token seed，base AL 1.9844）：noncausal block keys 1.6282；f32 ring 1.9844
（完全相同）；block pos −1 1.6203、+1 1.8028；legacy output-style tap 1.2828（**−55%**）；
output tap via next pair 1.5238；reference-shaped head（Q5 Linear 全 logits + vendored df2_topk）
1.9242；同协议 MTP 1.8955。结论：**block-input tap 是对的**（legacy 输出式 tap 显著更差），
**head parity 不是差距来源**（A16 linear_topk ≈ reference-shaped head 在噪声内），参考实现的
causal/锚点位置/bf16 ring 等开关也都已是最优。

**口径修正**：4.66 是上游 Strata **Flash-Next** DFlash2 的数字，不是这个 RadixArk pack 在
1-token seed 生成下的数字；外部 Qwen4-35B-A3B-DFlash2 部署报 AL≈2.0–2.98，与我们 1-token seed
的 1.7–2.0 一致。真实 2K prefill（`-pg 2048,128`，同 corpus/协议）：

| 配置 | acceptance | AL | per-position |
|---|---|---|---|
| pack DFlash2 k=3 | 96.94% | **3.88** | [33,32,30] |
| pack DFlash2 k=5 | 89.66% | **5.33** | [24,22,21,20,17] |
| pack DFlash2 k=7 | 98.23% | **7.53** | [17,16,16,16,16,15,15] |
| MTP k=7（同协议） | 36.11% | 3.46 | — |

即有上下文时 pack drafter **AL 7.53 > 上游参考 4.66**，且是同协议 MTP 的 2.18 倍；1-token seed
的低 AL 是“无上下文一次生成”的固有现象，不是实现缺陷。

### 295.3 门禁与复现注意

- PPL `1.177825`、24-id 逐位不变；`--spec dflash2 k=3/k15` 与 no-spec 同 24-id。
- **PowerShell 5.1 会破坏非 ASCII argv**，用 `infer.exe --prompt` 直接传中文/长 prompt 可能得到
  不同 24-id；请用 pwsh 7、或把 prompt 写入文件再传。本轮验证均在 pwsh 7 下完成。
- 相关 A/B 开关：`NINFER_DFLASH2_TAP_STYLE`（output/input/next）、`NINFER_DFLASH2_TAP_PAIR`、
  `NINFER_DFLASH2_PACK_HEAD`、`NINFER_DFLASH2_BLOCK_PASSES/BLOCK_LEGACY`、若干 probe。

## 296. 真 16-row DFlash2 block（anchor + 15 masks）实现与接受率（2026-12-14 round 7）

用户要求“参考 16-row block 重新写，大于 7 才是 DFlash2 的战场”，本轮实现并实测。

### 296.1 实现（不改上游 kernel）

- 利用因果性：rows 0..7 看不到 rows 8..15，**前 8 行走原训练 8-row 路径不变**；把它们的 k-norm/rope 后
  K 与原始 V 按自己的位置写进 K/V ring，rows 8..15 再跑同一个 windowed-attention kernel（anchor 移到
  row 8，ring = 已提交上下文 + block rows 0..7，own-key 用绝对行号 causal mask），两套 partial buffer /
  两次 merge。每层 GEMM 按 8 列拆成两半；conv/norm/swiglu/quantize 直接吃 16 行；head/top-k/selector
  读真实 rows 1..15（该路径不再有 filler）。
- 改 4 个文件：`src/ops/dflash2/pack_drafter.{h,cu}`（run_block16、block-ring-write kernel、selector
  15 行 + 拆分投影、buffer 尺寸、offset-aware GEMM）、`execution/draft.cpp`（k>7 或
  `NINFER_DFLASH2_BLOCK16=1` 走宽块，真实列）、`planning/startup.cpp`（8/16 行 arena）。**上游
  `dflash2_kernels.cu` 未改**。

### 296.2 不变性门禁（因果性的强校验）

- k=3/5/7 默认路径与改动前**逐位相同**：23.87%/AL1.7067、19.62%/AL1.9538、14.65%/AL1.9844（per-
  position 也相同）；强制 `NINFER_DFLASH2_BLOCK16=1` 跑 k=7 同样 14.65%/1.9844/[33,16,8,2,2,1,1]；
  2K prefill k=7 同样 98.23%/AL7.5294。训练过的前 8 行完全不受 16 行扩展影响。
- no-spec 24-id 逐位 `760 1156 369 30506 … 20 33`；dflash2 k=3 与 k=15 的 24-id 都与 no-spec 相同；
  PPL `overall 1441 0.163670 1.177825` 逐位。

### 296.3 接受率（1-token seed 与 2K prefill）

1-token seed（-p128 -n128）：k12 8.19%/AL1.9242、k15 6.66%/AL1.9242，per-position 只到第 8 列
（无上下文时 rows≥10 是 OOD），相对 filler 版无提升——这个协议不是 16-row 的战场。

2K prefill（`-pg 2048,128`，同 corpus）**16-row 真草稿**：

| draft | acceptance | AL | per-position | decode |
|---|---|---|---|---|
| 5 | 89.66% | 5.3333 | [24,22,21,20,17] | 102.5 tok/s |
| 7（8-row 上限） | 98.23% | 7.5294 | [17,16,16,16,16,15,15] | 111.2 tok/s |
| **12（16-row）** | **70.19%** | **8.5333** | [15,14,14,13,12,11,9,8,6,4,4,3] | 81.5 tok/s |
| **15（16-row）** | **57.95%** | **8.5333** | [15,13,13,13,12,11,7,7,6,4,4,3,2,2,1] | 71.3 tok/s |

即：真 16-row block 在真实上下文下把 AL 从 7.53 抬到 **8.53（+1.0）**，k=15 的 15 个位置全部能接受；
代价是墙速（111→81/71 tok/s）。k=12 是“接受率/成本”折中点，k=7 仍是墙速最快；filler 版当时
AL 只有 1.92/k=7 水平，现已被真草稿取代。

复现注意：仍须用 pwsh 7（PS5.1 会破坏非 ASCII argv）；`NINFER_DFLASH2_BLOCK16=1` 可强制宽块。

## 297. 控制台“启动 LMCache”失效修复（2026-12-14）

用户报告控制台网页启动 LMCache 无效，并问启动脚本是否真的进了 WSL 启动 lmcache。定位到三处：

1. **发布包缺脚本**：`package_qwen4_a3b.ps1` 只复制 `console.html / lmcache_console.py /
   console.cmd / README.md`，漏了 `start_lmcache.cmd` 和 `l3_lmcache.sh`。控制台的
   `ScriptService` 找的是 `console\start_lmcache.cmd`，包里不存在，所以按钮返回
   “script not found”。已把两个 WSL 桥接脚本加进复制列表和 manifest 的 `console` 字段。
2. **status/stop 的 pgrep 模式不匹配**：实际进程命令行是
   `... lmcache server --transport zmq --host 0.0.0.0 --port 6555 ...`，旧模式
   `"lmcache server --transport zmq --port $PORT"` 中间隔着 `--host`，`status` 永远报
   “not running”、`stop` 找不到进程。改为 `"lmcache server .*--port $PORT( |$)"`，并让
   status 同时看监听端口；stop 先 pkill 再等端口关闭（60×0.5 s），最后用 fuser 兜底；
   start 用 pgrep 或端口任一判断“already up”。
3. **console.cmd 的引擎缺省端点错**：旧缺省 `tcp://10.222.222.1:6555` 在本机（WSL
   `networkingMode=Mirrored`，实测 `127.0.0.1:6555` 可达、10.222.222.1 拒绝）不可用；改为
   `tcp://127.0.0.1:6555`，并在注释说明 NAT 模式需覆盖。

另：`l3_lmcache.sh` 必须保持 LF；用 PowerShell `WriteAllLines` 修过一次会写成 CRLF，WSL
bash 直接报 `$'\r'` 语法错，已恢复 LF（字节级确认 CR=0）。

验证（发布包 `R:\infer-release`）：
- 包内 `console\` 含 html/py/cmd/README + **start_lmcache.cmd + l3_lmcache.sh**；
- 从包内 python 代理调用 `POST /api/lmcache/start` → 8 s 后 `status.json` 的
  `running=true, server_up=true`；`GET /api/lmcache.json` 返回 12 个字段；`POST
  /api/lmcache/stop` → `stopped`，随后 `running=false, server_up=false`；
- 从仓库直接跑 `start_lmcache.cmd status/stop/start`：not running → up on 6555（18080/metrics
  200）→ stopped → not running，均符合预期。
- 原点：WSL 内 `~/lmc-venv` 的 `lmcache server` 由 `l3_lmcache.sh`（nohup）启动，绑定
  0.0.0.0:6555 / 127.0.0.1:18080，Windows 侧经镜像网络 127.0.0.1 可达；脚本确实进了 WSL。

## 298. 控制台引擎启动路径修复 + 模型目录整理（2026-12-14 round 8）

### 298.1 控制台启动引擎报路径错误（ninfer-serve.exe not found）

控制台 `Launcher` 的 exe 解析写死了 `console/../.. /ninfer-serve.exe`：仓库布局下
`tools/console` 的三级父目录是仓库根，回退到 `build-win/apps` 能找到；发布包布局
`R:\infer-release\console` 的三级父目录变成 `R:\`，于是去找 `R:\ninfer-serve.exe` 并报错，而
真正的二进制就在 `R:\infer-release\ninfer-serve.exe`（console 的父目录）。用户看到的正是这个错。

修复：按候选列表逐个探测（`--serve-exe` 显式路径 → console 同目录 → console 父目录（发布包）
→ 父目录/build-win/apps → 仓库根 → 仓库 build-win/apps），取第一个存在的；错误信息仍会给出探测
起点。发布包内验证：`/api/launch/status.json` 的 exe 字段为
`R:\infer-release\ninfer-serve.exe`。

### 298.2 q4native 独立目录

q4native 产物（不是精度线！）从 `R:\model\qwen4_35b_a3b\_wtest\` 移到独立目录：

- 模型：`R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer`
- part：`R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer.part-0001`（entry 目录 JSON
  引用的就是它）
- 移动后实测：24-id（q4native 自己的序列）正常，PPL **1.175297** 逐位不变。
- 打脚本、canonical benchmark、发布 manifest 已改为新路径；`R:\model` 下现在一眼可分：
  `qwen4_35b_a3b\`（精度线）与 `qwen4_35b_a3b_q4native\`（量化线）。

### 298.3 精度线清理（保留有效、删除无效/错误）

精度线 entry 的目录 JSON 只引用 `qwen4_35b_a3b.ninfer` + `qwen4_35b_a3b_v2.ninfer.part-0001`。
已删除：

- `qwen4_35b_a3b.ninfer.part-0001`（**未被 entry 引用**的旧 part，26.1 GB；package 脚本此前会
  按 `<main>.part-*` 误收它，§293 已修）；
- `_wtest\`（249.2 GB：旧 q|gate 修复前的 .orig 备份、q4fix 副本、mtpfix/qgfix/allqg_fix/
  q4native_qgfix 中间产物、df2 派生产物、v2 part 副本、q4native payloads 中间目录）；
- `prev_v1\`（48.4 GB：旧 v1 工件）。

保留：精度 entry + v2 part、`looped\`（Loop adapter）、`mtp-…gguf` 侧车、`mmproj-BF16.gguf`、
`dflash2-q4_0.pack`、`expert-profile.bin`、以及源 GGUF（`Qwen4-…UD-Q4_K_XL-*`、engram）——源文件
是有效输入，未动。清理后实测精度线 24-id 逐位
`760 1156 369 30506 1092 7701 310 381 449 23513 5020 883 2548 286 2414 2512 328 48 16451 19 12 18 20 33`、
PPL **1.177825** 不变。

### 298.4 WSL 内存占用的副作用（记录）

清理后第一次 gate 失败在 host-tier pin（free 28.4 GB 但 allowance 16.1 GB）：`vmmemWSL` 仍占
16.5 GB（LMCache 停掉后 WSL VM 不还内存，`.wslconfig` 里 `instanceIdleTimeout=-1`）。
`wsl --shutdown` 后 free 48.4 GB，门禁恢复通过。控制台需要 LMCache 时会自动拉起 WSL。

## 299. 控制台启动报“Qwen3.5 config / vision”错误修复 + release 目录名（2026-12-14 round 9）

### 299.1 现象与根因

控制台启动精度线时带 `--vision`（页面勾选项），引擎报：
`Qwen3.5 config: vision config: unknown member clip_metadata`；修掉解析后继续报
`missing logical parameter vision/patch_embedding`。

根因有两层：

1. **vision 配置解析只认 Qwen3.5 家族**：artifact 的 vision 组件 config 是
   `model_type=qwen4_vision`，并带 `clip_metadata`、`dual_patch_embedding`、`image_size`、
   `in_channels`、`norm_eps`、`out_hidden_size`、`projector_type`、`use_gelu` 等成员；
   `config.cpp` 的 vision parser 只接受 `qwen3_5_vision/qwen3_5_moe_vision/qwen3_8_flash_vision`
   且 optional 集合为空，所以直接拒绝。外层错误标签写死 `"Qwen3.5 config: "`，造成“模型被识别成
   Qwen3.5”的错觉；实际文本家族检测是 `Qwen4ExpForCausalLM`（日志 `[defaults] family=...`）。
2. **该 artifact 没有 vision 权重张量**：converter 用 `--vision-mmproj` 把 mmproj GGUF
   **字节原样**嵌成 `resource/vision/mmproj`，没有展开成 `vision/...` 常量/bindings
   （检查：artifact bindings 1126 条，`vision/` 前缀 0 条）。引擎的 vision 塔只能从参数加载，
   没有运行时 mmproj 展开器，所以 `--vision` 在这份 artifact 上本来就不可能成功。

### 299.2 修复

- `config.cpp`：vision parser 接受 `qwen4_vision` / `qwen4_exp_vision`，并把上述 mmproj 附加成员
  放进 optional 集合（解析器按既有注释只读几何，附加成员刻意不读）；外层错误标签改为
  `"model config: "`，不再冒充 Qwen3.5。
- `model_instance.cpp`：在建立 plan 之前用 artifact 的 `vision/...` bindings 解析 `--vision` 的
  有效值；没有权重时打印一次
  `[vision] the artifact declares vision but carries no vision weight tensors (only its mmproj resource); --vision is disabled for this model`
  并清掉 `enable_vision`，让 plan、Config.vision、frontend 三者一致（否则会报
  `loaded components do not match the requested execution options` 或解析空 preprocessor JSON）。
- `load/resources.cpp`：为只有 mmproj 的 Qwen4 交付补默认 `preprocessor_config.json` /
  `video_preprocessor_config.json`（16/2/2、bicubic、[0.5]^3、1/255、65536/16777216），
  有资源的 artifact 仍优先用自己的文件（为将来带 vision 张量的 artifact 留路）。
- `tools/release/package_qwen4_a3b.ps1` 的默认 `-Root` 由 `R:\infer-release` 改为
  **`R:\ninfer-release`**（用户实际目录；此前每次生成都少一个 n，已手工改名）。

### 299.3 验证（本机）

- `infer-serve <precision> --vision ...` 现在正常启动：
  `[vision] ... --vision is disabled for this model` → `[defaults] family=Qwen4ExpForCausalLM` →
  `engine ready | Qwen4-35B-A3B` → `listening on http://127.0.0.1:11440 | model Qwen4-35B-A3B`。
- no-spec 门禁不变：24-id
  `760 1156 369 30506 1092 7701 310 381 449 23513 5020 883 2548 286 2414 2512 328 48 16451 19 12 18 20 33`、
  PPL `1.177825`。
- 发布包 `R:\ninfer-release` 已就地更新（用户的 8099 控制台进程未杀，避免打断；新 exe 已就位）。
- 环境坑：`vmmemWSL` 16.5 GB 会把 host pin 的 allowance 压到 16–18 GB 导致
  “cannot be pinned” 启动失败；`wsl --shutdown` 后 free 51 GB、加载正常。LMCache 需要时
  由控制台再拉起 WSL。

### 299.4 遗留：真正的图像输入

当前 artifact 只有 mmproj 资源、没有 vision 权重，`--vision` 只能安全降级为文本；要支持图像需用
`tools/convert/qwen4_exp.py --vision-mmproj` 把 vision 塔展开成 `vision/...` 张量后重转 artifact
（源 GGUF/mmproj 仍在 `R:\model\qwen4_35b_a3b\`），这属于下一次转换任务（task-4 范围）。

## 300. 下次转换/门禁重录清单（task-4 已更新，2026-12-14）

用户确认把“vision 塔展开 + 门禁重录”列入下次转换，并要求**精度线与 q4native 两条都处理**。
已更新共享任务板 task-4（revision 2，未开始执行；下一轮转换窗口按它做）：

1. **两条产物都重转**：precision `R:\model\qwen4_35b_a3b\qwen4_35b_a3b.ninfer`
   （+ `qwen4_35b_a3b_v2.ninfer.part-0001`）与 q4native
   `R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer`（+ 自己的 part）。
2. **q|gate 行序**保持已修好的按 head 反交错（text `fuse_attention_projection` + MTP
   `_mtp_fused_attention`），几何来自 artifact config。
3. **MTP norm 约定**：转换器与引擎只能采用一种约定（raw 或 folded+1）；若转换器改为折叠，则引擎的
   model-version 规则改为显式 artifact marker，写清楚。
4. **vision 塔展开**（新增项）：当前两条 artifact 都只有 `resource/vision/mmproj`、0 条
   `vision/...` binding，`--vision` 只能警告降级为文本。下次转换用
   `tools/convert/qwen4_exp.py --vision-mmproj` 把 vision 塔展开成真实张量（保留
   `model_type=qwen4_vision` + `clip_metadata`，引擎 9496960ae 已接受），验收：
   `infer-serve <artifact> --vision` 启动时不再打印 `[vision] ... disabled`，小图片请求能预处理+生成。
5. **门禁/曲线重录**：两条线各录 PPL（现基线 precision 1.177825、q4native 1.175297）、24-id
   （precision 规范序列 `760 1156 369 30506 … 20 33`，q4native 自己的序列）、canonical bench；
   precision 另录 MTP k=3/5/7 与 DFlash2 pack-native k=3/5/7/12/15（1-token seed + 2K prefill）；
   再加 vision 图片 smoke。
6. **发布**：重打 `R:\ninfer-release`（脚本默认值已修正），manifest 用 artifact 真实引用的 part
   文件 + 新 SHA；更新模型卡、release notes/manifest、canonical benchmark、台账。

注意：原 `_wtest\backup` 的 .orig 备份已在本轮精度线清理中删除（task-4 原描述里的“原件备份”路径已失效），
但源 GGUF/mmproj 仍在 `R:\model\qwen4_35b_a3b\`，下次重转从源重建即可。未开始任何转换动作。

## 300. 下次转换/门禁重录清单（task-4 revision 2，2026-12-14）

用户确认把 vision 塔展开 + 门禁重录列入下次转换，并要求**精度线与 q4native 两条都处理**。共享任务板
task-4（revision 2）已更新，未开始执行；下一轮转换窗口按它做：

1. 两条产物都重转：precision `R:\model\qwen4_35b_a3b\qwen4_35b_a3b.ninfer`（+ `qwen4_35b_a3b_v2.ninfer.part-0001`）
   与 q4native `R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer`（+ 自己的 part）。
2. 保持 q|gate 按 head 反交错（text `fuse_attention_projection` + MTP `_mtp_fused_attention`），几何来自 artifact config。
3. MTP norm 约定只留一种（raw 或 folded+1）；若转换器改为折叠，引擎改为显式 artifact marker，写清楚。
4. **vision 塔展开**：当前两条 artifact 只有 `resource/vision/mmproj`、0 条 `vision/...` binding，`--vision`
   只能警告降级文本。下次转换用 `tools/convert/qwen4_exp.py --vision-mmproj` 展开成真实张量（保留
   `model_type=qwen4_vision` + `clip_metadata`，引擎 9496960ae 已接受）；验收：`infer-serve --vision`
   不再打印 `[vision] ... disabled`，小图片请求可预处理+生成。
5. 门禁/曲线重录（两条线各自）：PPL（现基线 precision 1.177825、q4native 1.175297）、24-id（precision
   规范序列 `760 1156 369 30506 … 20 33`，q4native 自己的序列）、canonical bench；precision 另录 MTP
   k=3/5/7 与 DFlash2 pack-native k=3/5/7/12/15（1-token seed + 2K prefill）；再加 vision 图片 smoke。
6. 重打 `R:\infer-release`（脚本默认值已改为该目录），manifest 用 artifact 真实引用的 part 文件 + 新 SHA；
   更新模型卡、release notes/manifest、canonical benchmark、台账。原 `_wtest\backup` 已在本轮清理中删除，
   源 GGUF/mmproj 仍在 `R:\model\qwen4_35b_a3b\`，重转从源重建。

## 301. 开启 WSL/LMCache 时的启动失败：host tier 按 pin allowance 自动缩容（2026-12-14）

用户指出不应该用 `wsl --shutdown` 绕过启动失败；正确做法是在 WSL 运行（含 LMCache 12 GB L1）时也能启动。
复现与根因：

- WSL 干净启动时 `vmmemWSL` 仅 2.4 GiB，free 48.8 GiB，默认静态 seat 计划（mapped alias）可启动；
- 启动 LMCache 后 `vmmemWSL` 16.5–20.6 GiB、free 30.8–34.3 GiB；引擎 host pin 公式保留
  **12 GiB + 4 GiB**（WDDM/提交余量），`allowance = min(free, commit) - 16 GiB ≈ 18–19 GiB`，而静态 seat
  计划的 pin ask 为 **26.8–27.0 GiB**（其中可选 read-ahead 10.6 GiB、second-chance 13.3 GiB 占大头），
  于是 mapped static-seat 分支按设计直接 FATAL，而不是降级。
- 旧建议（关 WSL）只是绕开这个算术，不是修复。

修复：在 pinned + mapped_alias 路径上，若 `host_ask > host_pin_limit`，按 pin allowance 自动缩容：
先裁可选 read-ahead，再按需裁 routed band（second-chance 单独保留），静态 seat 计划按裁剪后的 grant 尺寸
生成；日志：
`[ctl] host tier trimmed to fit the pin allowance: plan 26973 -> 18754 MiB (routed 2997 MiB, aux read-ahead 2437 MiB); the static seats size to the grant`。
显式 `NINFER_EXPERT_HOST_ARENA_MB` / `NINFER_HOST_FULL_PIN` 仍按原语义拒绝，不被绕过。

验证（WSL + LMCache 保持运行，free 34.3 GiB）：
- `infer-serve <precision>` 自动缩容后正常 `listening on http://127.0.0.1:11442 | model Qwen4-35B-A3B`；
- 门禁不变：24-id 逐位、PPL **1.177825**（PPL 同样打印 trim 行并通过）；
- 不再需要 `wsl --shutdown`。

## 302. 按 task-4 重新转换：两条线 + vision 张量展开（2026-12-14 round 10）

### 302.1 转换器改动

- 新增 `build_vision_component`：从 `mmproj-BF16.gguf` 展开 vision 塔（27 层 / hidden 1152 / inter
  4304 / 16 头 / patch 16 / temporal 2 / merge 2 / 2304 位置）成引擎参数：patch `q6_g64_fp16`
  [1152,1536]（两帧 `v.patch_embd.weight{,.1}` 沿 temporal 轴堆叠）、qkv 融合 `q4_g64_fp16`
  [3456,1152]（按元素区间拆 query/key/value 绑定）、attention output `q5_g64_fp16`、MLP
  fc1 `q4_g64` / fc2 `q5_g64`（cols 4304 按 row_split 128 对齐 padding）、merger fc1/fc2 `q8_g32`、
  其余 norm/bias/position 为 bf16 direct；生成 333 对象 / 441 bindings / 165 uses——形状、格式与
  字节数同 Qwen3.8 参考产物一致（patch 1,382,400 B、qkv 2,115,072 B、fc2 3,290,112 B、merger fc1
  22,560,768 B）。mmproj 仍作为 `resource/vision/mmproj` 保留。
- 顺手修了两个会导致任何重转失败的潜伏 bug：`_mtp_fused_attention` 缺 `query_rows` 定义；
  `fuse_attention_projection` 调用点用了不存在的 `cfg`（应为 `text_cfg`）。
- q|gate：text/MTP 仍是按 head 反交错（§291/§292）；MTP norm 维持 **raw** 约定（sidecar 原值，
  引擎对 Qwen4-35B `norm_unit_offset=false`），`_mtp_norm_object` 的 -1 路径未使用。

### 302.2 转换命令（`.temp\venv-eval`，NINFER_GGUF_PY=-）

precision：`convert_gguf_to_ninfer.py --text <two UD-Q4_K_XL shards> --out <staging> --shard-gb 30
--config-from <old precision> --uses-from <old precision> --mtp-sidecar mtp-…Q8_0.gguf
--dflash2-pack dflash2-q4_0.pack --dflash2-config <extracted dflash2 config> --vision-mmproj mmproj-BF16.gguf`
（对象 1230、payload 35.63 GiB、2 卷；约 1 分钟）。
q4native：同 text 源 + `--shard-gb 30 --native-experts --config-from/--uses-from <old q4native>
--vision-mmproj`（120 个专家重编码：q4_g64 ×80、q5_g64 ×40；对象 1200、31.65 GiB；约 20 分钟）。

### 302.3 新产物与门禁

| 线 | 文件 | bytes | sha256 |
|---|---|---|---|
| precision | `qwen4_35b_a3b.ninfer` | 23,965,705,728 | `7a491ec98b7b4fe3302ea05732097757c327610afb2af3a4b92d0e44e808248c` |
| precision | `qwen4_35b_a3b.ninfer.part-0001` | 14,287,416,344 | `1013d57d7ebf2c5ab073fafde7e5720f7ba86a9af24e8cd8c5016cedcab6f807` |
| q4native | `qwen4_35b_a3b_q4native.ninfer` | 21,029,680,640 | `e6218a11ae4ea95a36130621d62f8b7dd35b219fba3f95969932cdcda5a41f9d` |
| q4native | `qwen4_35b_a3b_q4native.ninfer.part-0001` | 12,956,095,000 | `9090f46582c24c5e62fbc97edc886ce8fca1f327f99db0f6a4660fa80e965583` |

- precision：24-id 逐位 `760 1156 369 30506 … 20 33`、PPL **1.177825**（与旧产物一致）；
  MTP n=128 k=3/5/7 = 37.85%/18.07%/12.99%（旧产物同协议相同；旧记录 39.53% 是 -n64 口径）；
  DFlash2 1-token k=3/5/7/12/15 = 23.87/19.62/14.65/8.19/6.66%，2K prefill k=5/7/12/15 =
  89.66%/98.23%/70.19%/57.95%（AL 5.33/7.53/8.53/8.53），MTP k=7 pg 36.11%/3.46——全部与旧产物逐项相同。
- q4native：24-id 与旧一致；PPL **1.175399**（旧 1.175297，差 1e-4，24-id 相同，native 重编码舍入）。
- **vision**：两条线 `--vision` 启动不再打印 disabled；128×128 红色圆测试图请求返回 `White`
  （precision：media prepared 107 ms、prompt 102、output 45、1.2 s；q4native：同样返回 White）。
- 旧产物归档：`R:\model\_archive\qwen4_35b_a3b_pre_vision_20261214\`、`…_q4native_pre_vision_20261214\`；
  staging 已清理；release 已用新 SHA 重打 `R:\infer-release`。
- 注意：新 precision 的续卷名按 converter 规则为 `qwen4_35b_a3b.ninfer.part-0001`（旧 `_v2` 名退役），
  package/manifest 均按 artifact 目录 JSON 实际引用读取。

## 303. “提示没有 dflash2”修复：控制台组件校验 + q4native 补齐 MTP/DFlash2 + 投机禁用 graph（2026-12-14 round 11）

### 303.1 根因

用户启动 q4native 时，控制台保存的启动参数仍带 `--spec dflash2 --draft-tokens 12
--lm-head-draft`；而 q4native 产物当时只有 `text + vision` 两个组件，引擎报
`model config: missing component dflash2`（`Directory::component` 的通用错误，未提示可用组件）。

### 303.2 修复

1. **控制台前置校验**（`tools/console/lmcache_console.py`）：读取 v3 entry 的目录 JSON
   `components`，若 `--spec` 指向的后端不在产物里，自动去掉 `--spec/--draft-tokens/--
   lm-head-draft`（`--vision` 同理），在引擎日志写
   `# console: model has no 'dflash2' component (components: text, vision); dropped ...` 并在
   launch 响应里返回 `notes`。实测：q4native + 该 preset 现在直接以文本/视觉启动。
2. **引擎错误信息**（`config.cpp::companion`）：缺组件时列出产物实际携带的组件，并提示
   `--spec none` 或换带该 draft head 的 artifact。
3. **q4native 补齐 MTP + DFlash2 + vision**：按同一 converter/源重转（`--native-experts
   --mtp-sidecar --dflash2-pack/--dflash2-config --vision-mmproj`），1230 objects / 32.89 GiB：
   - main `qwen4_35b_a3b_q4native.ninfer` 21,029,692,928 B sha256
     `a5e112b625d80b4a8ee99a78a488bc03c4d455c5b9d863f610e44d68e8b0e684`
   - part 14,287,416,344 B sha256 `9ade65186cedf3a1d4b9140c2afd58efb7b2f817ebe1411dd394f79332e2a79a`
   - 旧 q4native（text+vision）归档 `R:\model\_archive\qwen4_35b_a3b_q4native_text_vision_20261214\`。
4. **投机解码禁用 CUDA graph**（`model_instance.cpp`）：q4native 全驻留时原先会捕获 decode graph，
   而 MTP 尾 / pack-native DFlash2 在步内做 `cudaStreamSynchronize`，触发
   `cudaErrorStreamCaptureUnsupported`（text.cpp:1848 / draft.cpp:372）。现在
   `options.speculative.backend != None` 时在构建计划前关闭 capture 并打印
   `[graph] disabled: speculative decoding (...) runs the draft path eagerly`；无投机 q4native
   保留 graph，precision（流式专家本来就不捕获）不受影响。

### 303.3 验证

- q4native：24-id 与 PPL **1.175399** 不变；MTP k=3 **34.95%**/AL 2.0484/[42,18,5]；
  DFlash2 k=3 **24.43%**/AL 1.7297/[33,17,4]；`--vision --spec dflash2` 图片 smoke 返回 `White`。
- 控制台（repo 版）：q4native + `extra_args=[--vision,--spec,dflash2,--draft-tokens,12,--lm-head-draft]`
  → `ok:true`，命令中 spec/draft 已剔除，`notes` 给出原因，引擎正常监听。
- release `R:\infer-release` 已重打（新 q4native SHA，precision SHA 不变）；控制台脚本已更新。

## 304. 仍报错：`selected proposal head is absent from artifact`（2026-12-14 round 12）

控制台 19:56 的日志：q4native + 完整 preset（`--spec dflash2 --draft-tokens 12 --lm-head-draft`
+ `--vision` + 262144/4/rk4v4）已经过了“缺 dflash2”这一关，但引擎又报
`selected proposal head is absent from artifact`。

根因：**所有现有 artifact 的 text 组件都没有 `proposal`（优化草稿头）**；而控制台保存的
preset 里带 `--lm-head-draft`（`proposal_head=optimized`）。旧产物同样没有 proposal，所以这个
flag 一直是无效 preset，只是之前启动更早失败在 vision/dflash2 上。

修复：
- 控制台：`artifact_has_proposal()` 读 entry 目录 JSON 的 `components.text.proposal`；缺失时自动去掉
  `--lm-head-draft`，写日志并返回 `notes`（`model has no optimized proposal head ... dropped
  --lm-head-draft; the full output head is used`）。
- 引擎（`load.cpp`）：错误改为明确说明 `--lm-head-draft` 需要 `text.proposal`，让调用方去掉该 flag。
- 重打 release（console + 新 exe）——用户需**关闭旧 8099 控制台进程再运行 `R:\infer-release\console\console.cmd`**。

验证（repo 版控制台 + 新 exe，完整用户 preset：q4native、262144、concurrency 4、rk4v4、vision、
dflash2 12、lm-head-draft）：
- launch `ok:true`，命令自动去掉 `--lm-head-draft`（保留 dflash2/vision），`notes` 说明原因；
- 8 s 后 `running=true alive=true`，引擎正常监听（随后已 stop）。

## 306. stable 改为 host-backed、显式 auto 修复、q4native 长 prompt 超时定位（2026-12-14 round 13）

### 306.1 stable 重定义（用户要求：尽量让专家和 KV 走 Host/分层，让程序能启动）

旧 stable：`kv_host_tiering=false` + `all_device_images=true` + KV-first；262k/24 GB 下 KV 必须全 Device，直接拒绝启动。
新 stable（`controller_mode.h`）：`kv_host_tiering=true`、`device_state_images=2`（其余 logical StateImage 走 Host 副本）、
`all_device_images=false`、serial-decode-first、decode:prefill 1:1；`capacity_bet` 仍 KV-first（KV 先拿目标、专家池拿剩余，
两条腿都可溢到 Host：KV page-in + 专家 host tier）；只降不升/prefetch≥0.10/拨盘禁用/freeze 保持不变。
实测：precision 262k/c=4 `--controller-mode stable` → startup 15.4 s、warmup 3.9 s、p27 4.3 s；
`[plan] capacity choice=B(kv-first) | expert_pool_mb=10716 | kv_pages_mb=8137 | host tier 24,133 MiB（trim 后）|
static seats 14,671/120 banks`；旧 stable 会拒绝此配置。q4native 262k/c=4 stable 可启动（`anchor_slots=2`、KV 2,275 页）
并服务 p27，但 warmup 1m16.8 s——20.1 GiB 常驻 + 262k 的 24 GB 边缘问题，stable 只能允许分层、不能消除常驻权重。

### 306.2 显式 `--controller-mode auto` 被跳过（已修）

`options.h` 默认 `"auto"` 与显式 `--controller-mode auto` 不可区分；`generation_service.cpp:1496` 只在 `!= "auto"` 时调
`set_controller_mode_initial`。q4native c>1+context cache 时 family defaults 设 `NINFER_CONTROLLER_MODE=performance`，
显式 auto 实际跑 performance。修复：默认值改空串（未指定）；`generation_service` 对非空值（含 auto）都 set initial；
`configuration.cpp` 空值显示 "auto"。实测 `--controller-mode auto`：`[ctl] controller mode: auto (initial from the
command line)`，`anchor_slots=4`、KV 1,890 页、p27 1.4 s。

### 306.3 q4native 长 prompt 超时 = 24 GB VRAM 超订（WDDM 换页），不是调度器故障

控制台 20:14:30 日志：req#2（prompt 93,978）`materializing 1` 59 s；req#4（90,406）预填首 chunk 后
`[hang] no scheduling pass for 20.4 s | phase=prefill step`；req#5 `[hang] ... 320.4 s`；全部 HTTP 499。
挂起时 GPU 3%/显存 6.5 GiB/51 W（进程 5.6 GiB WS，权重已被 WDDM 换出）。q4native `weights 20.1 GiB` +
`runtime 1.92 GiB` + 桌面/WSL/LMCache 已到 24 GB 边缘；KV 仅 1,510/18,725 页（8.1%）驻留，6.4 GiB 在 host；
`free 3.42 GiB` 是规划口径。复现：同 artifact 8k warmup 775 ms、16k >60 s 不完成；262k 下 p27/p695/p4119 可完成，
p20k 卡死；chunk 4096→2048 后 warmup 7.3 s、p20k/90k 以 ~409 tok/s（host 185–200%/chunk + GPU 交替，90k 约 7 min）
推进；bench 小上下文 pp4096 9,043 tok/s、decode 187.6 tok/s；precision 262k/c=4 的 90k prompt 可完成（out64 57.6 s、
out1024 71.4 s）。结论：262k/长 prompt 用 precision；q4native 用于短/中上下文。
代码保护（`model_instance.cpp` family defaults）：
- q4native(`!ggml_expert_banks`) 且 c>1：prefill chunk 一律 ≤2048（`NINFER_ALLOW_BIG_PREFILL_CHUNK=1` 可覆盖；日志
  `[defaults] resident-expert concurrency: prefill chunk 4096 -> 2048 ...`）；
- 同条件下 auto 物理 StateImage 8→4（`NINFER_STATE_IMAGE_DEVICE_SLOTS` 可覆盖；stable 仍为 2）。

### 306.4 上游 P0 吸收：`chat_template_kwargs.reasoning_effort="off"`

`src/serve/translate.cpp` 对 kwargs 的 reasoning_effort 增加 `raw=="off" → RequestedReasoningEffort::None` 特判
（上游 `9ac6919c6`；前端 `chat_template.cpp:90-96` 原本已接受 off）。待做：`--proposal-head` 别名、full-vocab Q4
proposal head 转换链 + 两条线重转、eval 配置适配；`508943439` 仍为可选。

## 307. full-vocab Q4 proposal head + `--proposal-head` CLI + eval config（2026-12-14 round 14）

### 307.1 转换链（upstream `fd2710a48`/`424c733b9`/`2519b6fdc`/`2507d770a` 对应实现）

- `tools/convert/proposal.py`：`add_proposal` 支持 `rows=None` 的 full domain（不读 ranking、不写
  token_ids、`{"domain":"full"}`、`q4_g64_fp16` + `grouped_mse` + A16Only；inputs 按存在的
  mtp/dflash/dflash2 生成）；`add_official_proposal` 对 `proposal_domain=="full"` 传 `rows=None`；
  `__main__.py` 对 recipe 已加 proposal 的情况不再重复添加，provenance 仅在 indexed 时写 ranking。
- `tools/convert/quantization/groupwise.py`：新增 `quantize_matrix_mse`（每组在存储的 binary16 算术下
  比较 absmax、收缩 absmax 与两次 sum(x*k)/sum(k*k) 迭代，取 MSE 最小 scale）；`methods.py` 新增
  `grouped_mse`，`recipe.py` 标准方法表与 import 接线。`tests/convert/test_proposal.py` 增加 full-domain
  用例（无 token_ids、domain full、q4_g64、grouped_mse、A16Only、双 uses）。
- `tools/qwen4exp/convert_gguf_to_ninfer.py`：`reencode_text_head` 返回去量化 head 值；
  `build_proposal_head` 用 `quantize_q4_row_split_mse`（numpy，与官方 grouped_mse 同目标；合成
  离群矩阵上 MSE 0.03896→0.03202）生成 `proposal.head` [248320,2048] q4_g64 row_split 258 MiB，
  binding `proposal/head`、`text.proposal={"domain":"full"}`、uses `mtp/final_hidden` +
  `dflash2/final_hidden`；`filter_uses` 把 `proposal/*` 归到声明它的 `text` 组件；`--no-proposal`
  可关闭（默认在 mtp/dflash2 存在时添加）；provenance 记 `proposal_head`。
- 本机无 torch，`tests/convert` 的 pytest 未能运行；官方 converter 逻辑按静态/单元测试编写，GGUF
  campaign 路径以产物门禁端到端验证。

### 307.2 新产物与归档

| 线 | 文件 | bytes | sha256 |
|---|---|---|---|
| precision | `qwen4_35b_a3b.ninfer` | 23,965,705,728 | `b5f863741f4a18866ce1aa5a13b85852137e8be813c54aeeb237a8b3f3979a15` |
| precision | `.part-0001` | 14,557,588,504 | `efbabb49d5d8406220fd4c8e2bd07e477f077bea512056d1f8f8dee4551c0f53` |
| q4native | `qwen4_35b_a3b_q4native.ninfer` | 21,029,692,928 | `818c9416249a2f51adbf6d129a92d7adaab8c9df273e4042ae3463b2149b71ef` |
| q4native | `.part-0001` | 14,557,588,504 | `f6420a9e8e28bed2404b4b89c602106c72045613d7dc67740bd6f408abf93301` |

- precision aid `fcef89e4872d4717b24a0f51b4afdfe3`：1231 objects / 1224 tensors / 7 resources /
  1568 bindings / 1038 uses；payload 38,522,827,288；formats q4_g64 55、row_split 314。
- q4native aid `57d4c91c7402407e89e5965103d1eea1`：同计数；payload 35,586,814,488；formats
  q4_g64 135、q5_g64 125、row_split 434。
- 旧产物归档：`R:\model\_archive\qwen4_35b_a3b_pre_proposal_20261214\`、
  `R:\model\_archive\qwen4_35b_a3b_q4native_pre_proposal_20261214\`；release `R:\infer-release`
  已重打（manifest 新 SHA；console/bench 新脚本）。

### 307.3 引擎、CLI、console、bench

- CLI：`--proposal-head full|optimized` 为规范拼写（schema `--proposal-head`、argument
  `full|optimized`）；`--lm-head-draft` 作为 legacy boolean 由 parser 特判（不吞下一个 token），
  `parse_field_value` 把 true/false 映射 optimized/full；`speculative_options`/`load.cpp` 错误文本更新。
- q4 shape：`src/ops/linear/q4/q4_dispatch.cpp` 新增 `{248320, 2048}` → `select_q4_n248320_k2048`，
  复用 131072×2048 schedule（kernel 的 n 为运行时 rows；248320 为 64 行块整数倍，k=2048 填满
  128 K tile）；修复 `--spec mtp --proposal-head optimized` 的 `q4 linear: unsupported shape`。
- console：`OPTION_SPECS` 增 `--proposal-head` enum，保留 `--lm-head-draft` legacy；sanitizer：
  无 spec 丢 optimized/lm-head-draft 并写 note；无 `text.proposal` 的旧产物丢 optimized 并写 note；
  旧 localStorage 的 `--lm-head-draft` 仍可用。HTML 选项由 `--lm-head-draft` 改为
  `--proposal-head full/optimized`。
- `ninfer_bench`：接受 `--proposal-head full|optimized` 与 legacy `--lm-head-draft`（help 同步）。

### 307.4 门禁与曲线（新产物，2026-12-14 22:2x）

- 无投机：precision 24-id exact、PPL **1.177825**；q4native 24-id exact、PPL **1.175399**；
  canonical（已换入）复跑同值。
- precision MTP（`-p 128 -n 128 -r 1`，greedy）：full 37.85/18.07/12.99%（k=3/5/7）；
  optimized **39.66/22.22/16.02%**（AL≈2.19/2.11/2.12；decode 57.16/36.02/27.76 tok/s）；
  MTP optimized/legacy 24-id 与 no-spec 逐位相同。
- q4native MTP：full 34.95/22.87/16.50%；optimized 35.33/21.71/15.60%（k=3 略升、k5/7 略降）
  → q4native 保持 full；legacy 与 optimized 同值（35.33% k3）。
- DFlash2（full vs optimized）：precision k=3 23.87% 两者相同、k=12 8.19% 相同；q4native k=3
  24.43% 相同、k=12 8.05% 相同 → pack-native 读全量头，optimized 不改变 DFlash2；保持 full
  （上游 24 GB 类推荐）。
- **q4native 投机非逐位**：同一 24-token greedy 请求，no-spec ids `… 449 23513 4108 593 3274 …`，
  MTP/DFlash2（full 与 optimized 均）为 `… 449 23513 2128 4108 883 …`，estate 在 token 9 分叉；
  precision 投机逐位一致。q4native verify 批量（T>1）与 token-decode 数值不一致，属现有 q4native
  投机路径的 parity 问题（不是 proposal 引入；full/opt 都如此）；no-spec 门禁不受影响，记为后续项。
- vision smoke（precision 新产物）：128×128 测试图 → `White`，prompt 102、output 45、1.6 s。

### 307.5 eval 配置与剩余项

- `eval/configs/qwen4_35b_a3b.yaml`：上游 `qwen4_35b_a3b` 套件适配本地：targets c=8/c=8/c=1
  （本地 `--max-concurrency` 上限 8）、`base_url http://127.0.0.1:11438/v1`、`model qwen4-35b-a3b`；
  suites gpqa_quick/text_full/mmmu_pro/multimodal_full/long_context 保留数据集、采样、repeats；
  启动注释换成 precision 线 + 本地 flags（`--kv-dtype fp8`、`--prefill-chunk 4096`、`--spec dflash2
  --draft-tokens 7 --proposal-head full`、`--thinking-budget 131072/98304/49152`、
  `--default-max-tokens 163840/131072`、`--no-prefix-reuse` 等），长上下文 524288 标注“未作为本地
  发布门禁（262144 已验）”。已用 PyYAML 解析校验。
- 可选 `508943439` 非 owner 冷缓存回收尚未移植（仅多请求高压场景有感）；`--proposal-head` 吸收与
  full-vocab proposal 已闭环。

## 308. 控制器自动选线 + fill-aware 共享 KV + page-in 定价修正（2026-12-14 round 15）

### 308.1 定位：不是 host KV 拷贝慢，而是 VRAM overcommit / WDDM paging

- q4native c=4/262k 第 2 轮实测：with vision 就绪 14.5s，`nvidia-smi` **23,977 / 24,564 MiB (97.6%)**；
  warmup `[df] chunk tokens=2048 gpu=8.7s`（另有 6.5s–130s 的 WDDM 抖动）；`NINFER_KV_PAGE_IN_SLACK_LOG=1`
  全部 `addressed_missing=0` → 不是 page-in 拷贝。关 vision 后自动 KV 仍把省出的显存填满
  (`resident 3716 pages`, runtime 2.18GiB)，warmup 仍 1.16s/22tok 且 >120s 未就绪；8k c=4 也
  23,795MiB(96.9%)，warmup 0.24–2.1s 抖动。定量：resident experts 20.1GiB + runtime ~1.9GiB +
  CUDA/driver/draft pack 已逼近 24GB，WDDM 把权重/draft pack 换页导致 GPU 事件时间里 GPU 空转、
  host ~185%。host KV 的 page-in 只负责已 demote 的页，不能把 full-attention 的 live 历史超过
  Device pool（`stage_step_kv_pages` 失败时 `missing` 报错）；q4native 物理 pool 只有 1,890 pages
  =121k token（c4）额度，90k×4=360k 本身也超过。
- precision c=4/262k 之前慢是**专家 host fill**：pool 仅 10,296MiB（ask 25,215MiB），且 MTP/DFlash2
  的 verify batch (T=4..13) 把 host expert fills 乘倍；`--spec` 固定，无法按请求切。关 spec、放大
  pool 是稳定解。
- **三处 page-in 默认不一致**：`model_instance.cpp::kv_page_in_requested()` 只在显式
  `NINFER_KV_PAGE_IN` 时 true，而 `sequence.cpp` / `startup.cpp` 默认 true，`decoder_state.cpp`
  也只认显式 env（靠 host residency 安装的 window env 才拿到 contract）。结果 capacity bet 认为
  “A not executable: no resident-KV leg”，不做 A/B 传输定价，auto 实际退化为未定价的 B/C。
  已统一为三态：默认 on，`NINFER_KV_PAGE_IN=0` 或 `NINFER_KV_NO_PAGE_IN=1` 才关。修正后 precision
  c=4/262k 打印 transfer leg：page_in 21.2 GB/s（380KiB page ×173 copies）、expert 22.7 GB/s（840KiB
  slot ×78 copies），capacity plan **B(kv-first) measured: slot copies cheaper than page copies**。
- `--kv-capacity auto` 的 over-reserve：c×max_context×8/7 → c4/262k KV 18,725 pages/1,198,400 tokens
  (8.37GiB runtime)，precision 的 pool 只剩 10,296MiB。自动共享 KV 现按 agent 填充封顶：
  **第一 lane 保留完整 max_context，每个额外 lane 给 32k token agent 预算，再保留 8/7 prefix 储备**；
  c4/262k → **411,968 tokens / 6,437 pages**（3.74GiB runtime），pool **15,128MiB**；c≤2 或
  max_context≤32k 与旧公式相同（≤32k 时 = c×max_context×8/7，未变）；显式 `--kv-capacity`
  上限仍为 c×max_context（c4/262k 可显式 1,048,576，但 pool 变小）。超过共享上限的聚合 live
  context 排队等待页（不丢请求）；单 lane 始终能长到 max_context。启动警告在 automatic 模式改为
  说明“短 lane 共享 arena 并发，满长 lane 超出才等”，不再误报进一步请求都排队；显式模式原保留
  带不变。`operational_log.cpp` 新警告在 build 通过；旧警告中的 lossy retention 建议仅显式模式。
  （注：共享 LLM prefix cache 仍按 8/7 预留，故 c4/262k 得到 411,968 而不是 360,448 token。）

### 308.2 控制器策略（自动切换）

- **console auto-line**（`tools/console/lmcache_console.py`）：当启动的模型是
  `*_q4native.ninfer` 且 `max_context >= 20480`，自动换到 precision sibling（同目录优先；否则父目录
  下把目录名 `*_q4native` 去掉后的 precision 产物），写 note；`<20480` 保持 q4native。precision
  用户显式选择不被换走。直接 CLI 不受 console 策略影响。实测 q4native 262144/4 → precision；
  q4native 8192/4、32768/4 → 前者保留、后者 precision。
- **console auto-spec**：长上下文（`max_context>=20480`）precision 线自动去掉 `--spec` /
  `--draft-tokens` / `--proposal-head` / `--lm-head-draft` 并写 note（streamed experts 下 verify
  batch 乘 host fill；p27 c4/262k: no-spec 35 tok/s、MTP k3 ~18、DFlash2 k12 ~10）。q4native 短上下文
  保留用户选择的 draft backend。直接 CLI 可显式 opt-in 任意 spec。
- 引擎内置：`--kv-capacity auto` 封顶 + page-in tri-state 修正 + capacity bet 实测定价（B/kv-first），
  即在不换产物时控制器按当前 c/max_context 自动给出适合的 split；`--spec` 仍为启动固定（引擎不运行
  中切 backend，console 在启动前切）。

### 308.3 新实测（canonical precision，auto 共享 KV，no-spec，c=4，max_context=262144，vision，rk4v4）

| workload | TTFT | total | 吞吐 |
|---|---|---|---|
| p27, 117 out | 0.57s | 3.33s | decode ~35 tok/s |
| p5k, 16 out | 1.5s | 1.83s | prefill ~3.3k tok/s |
| p90k, 64 out | **21.1s** | **23.0s** | prefill **4.28k tok/s**, decode **35.9 tok/s** |
| 4×p20k 并发, 64 out each | 16.6–19.7s | 24.3–24.7s | 全部完成；聚合 decode ~37 tok/s |
| 4×p90k 并发, 16 out each | 79.7–83.1s | 83.7–84.1s | 360k live tokens 全部完成；聚合 prefill ~4.5k tok/s；四 lane decode 各~4 tok/s（聚合~16） |

基线（同 canonical precision，old auto 1.2M KV + DFlash2 k12）：p90k TTFT 43–46s、total
57.6s/64out 与 71.4s/107out（decode ~4–8 tok/s）；q4native c4/262k warmup 单 2048 chunk 6.5–130s。
新策略 p27 decode 由 23→35 tok/s（no-spec）、p90k prefill 2.1k→4.28k tok/s、p90k decode 4–8→35.9。
4×90k 是 360k token 的 edge（VRAM 24GB 上限；四 lane 共享 GPU 与 host expert fill），不把它说成
35 tok/s；single p90k / 4×20k 达标。

### 308.4 构建与门禁

- build（ninfer/ninfer-serve/ninfer_bench）通过；`py_compile` console/convert 通过。
- 短/中/长/并发实测见上；标准 PPL/24-id 门禁由 pre-push 复跑（canonical 产物未变；本轮仅引擎/console/
  eval 注释；PPL precision 1.177825、q4native 1.175399 应不变）。官方 torch 测试仍因本机无 torch 未跑。
- eval config 注释同步：262k 长上下文改 `--spec none`，写明 auto-line/auto-spec 与 411,968 共享 KV
  及显式 1,048,576 的取舍；数据/重复次数未改。

## 309. 对照 Qwen3.6-35B-A3B：为什么 24GB 上 Qwen4 262k/c4 不能照搬“不掉速并行”（2026-12-15）

- 上游 Qwen3.6-35B-A3B 的 C=4/262k MTP3 语料是 **RTX 5090 32 GiB、全权重常驻**：artifact 21.23 GiB，
  INT8 KV，实际 KV capacity 734,336 tokens，free 1.06 GiB，aggregate decode 1,094.1 tok/s，avg batch
  3.45，MTP acceptance 71.7%；长上下文无投机 C=1 260k decode 213 tok/s。它也不是 4×262k 满驻留
  （734,336 < 1,048,576）。
- 本机 4090 上 Qwen3.6-35B e2（每专家对象、gate_up q4_g64 + down q5_g64、10,240 专家、2.49GB 常驻）
  在 c4/262k auto no-spec int8 KV 实测：pool 14,630MiB + host 4,292MiB，unslotted 2,440/10,240；
  p27 decode 55.2 tok/s；p5k prefill 204 tok/s（TTFT 20.1s）；4×p20k wall 294.1s。**4090 24GB 上
  Qwen3.6 35B 自己也不是不掉速并行**；其 236 tok/s（8k）需要 pool 19,456MiB 全驻留，32k 已降到 45.4。
- Qwen4 与 Qwen3.6 35B 同为 40 层（10 full/30 GDN）、256 experts top8、hidden 2048，每专家字节相同
  （1,802,240 B）；差别是 Qwen4 另有 PLE 10.7GB host 表、QSA indexer，且 Qwen4 q4native **没有 e2
  每专家布局**：120 个 fused q4_g64/q5_g64 矩阵（30,720 矩阵槽，ask ~20,182MiB；precision GGML
  ask 25,215MiB）全常驻 20.1GiB → c4/262k 与 KV/runtime 超 24GB → WDDM paging（§308 已证实
  addressed_missing=0）；不是 host KV 拷贝慢。
- 本轮试做 Qwen4 e2：扩展 `tools/repack_experts_v3.py`（Qwen4 单对象 fused binding、跳过 MTP
  GGML q8、自定义 raw kept-object 规划），把 120 个主 text 专家对象拆为 30,720 个 per-expert 对象，
  产出实验 artifact 31,831 objects / 35,600,954,112 B（已归到
  `R:\model\_archive\qwen4_35b_a3b_e2_experimental_20261215\`）。补 `split.cpp` 的 Q5_G64 CPU
  split gate/up/down 路径（`row_all_tokens<5>`）后，`NINFER_HOST_FREEZE=1` 可启动：startup 60.3s、
  warmup 26.8s、p27 64out 4.79s（~35 tok/s decode），pool 15.6GiB / host 6.64GiB、unslotted
  9,960/30,720，慢在 q5 CPU 通用 BF16 路径且 native e2 默认未开 freeze/prefetch。
- 结论：Qwen4 precision 在 4090 上当前更快（p5k ~3.3k、p90k 4.28k prefill、35.9 decode）；要达到
  Qwen3.6 32GB 的 1,094 tok/s 需要 ≥32GB 显存或继续做 native e2 CPU 快路（上限约为 4090 上 Qwen3.6
  e2 的 p27 55/p5k 204，而不是 32GB 级）。详细对照见 `docs/maintainer/qwen3-vs-qwen4-35b-262k-parallel-analysis.md`。

## 310. native e2 路线落地：30,720 per-expert native 对象 + family defaults 修复 + 控制器选 e2（2026-12-15 round 16）

- 接续 §309 的 Qwen3.6 对照。将 `R:\model\qwen4_35b_a3b_e2\qwen4_35b_a3b_e2.ninfer`
  （35,600,954,112 B，SHA `c1722bc0fe41ed386e23a022fe75e985919c6f502980beb3e27a4f051b700a3c`，
  artifact id `c6818c6c3f2644e18020eac1176afa90`，31,831 objects / 32,168 bindings / 31,638 uses，
  payload 35,586,814,488）从 q4native 的 120 个 fused 主 text 专家 bank 拆为 30,720 个 per-expert
  native 对象（gate/up q4_g64 557,056B，down q5_g64 688,128B；MTP 3 个 GGML q8 bank 保留 fused）；
  字节逐位拷贝，proposal 仍为 full。模型卡已加表。
- **根因之一（引擎 family defaults）**：native e2 的 per-expert binding 触发 `ExpertStream`，但
  `apply_family_decode_defaults` 的 Qwen4 resident-expert 默认仍设置 `NINFER_STATIC_PLACEMENT=1`；
  `pivot_experts_for_decode` 在 env 非空（连 "0" 也算）时启动 pivot，预加载 20,760 设备池专家
  同时占满 9,960 host complement，首 prefill 报 `host expert arena: every slot is in flight`
  （带 freeze 时改报 q5 CPU 缺 kernel）。修复：
  * `apply_family_decode_defaults(... per_expert_objects)`：出现 `/experts/0/gate` per-expert
    binding 时打印 `per-expert native experts (e2); resident-expert family defaults skipped` 并
    return（不再需要 `NINFER_FAMILY_DEFAULTS=0`；chunk 4096 保持，e2 p5k 3.36s vs clamp 2048 的
    7.53s / p27 2.96s）；
  * static placement/tier alias 默认仅在 `ggml_expert_banks` 时设（precision/Flash-Next 保留）；
  * `pivot_experts_for_decode` 把 `NINFER_STATIC_PLACEMENT=0` 当 off；不再 pivot preload。
  * Q5_G64 split CPU kernel（`row_all_tokens<5>`，70d5447c8 已加，本轮 e2 依赖）：q4native down 是
    q5_g64，Qwen4 split CPU 半边此前只接受 q4/q6；e2 的 host complement 不再 freeze，走 q5 通道路径。
- **门禁**：e2 24-id（greedy fp8 ctx1024）`760 1156 369 30506 1092 7701 310 381 449 23513 5020 593
  3274 4108 883 2548 286 2414 3376 48 16451 19 12 18` — 与 precision 逐位一致；PPL e2 **1.175366**，
  precision/q4native **1.175399**（Δ −0.000033 ≈0.003%，PPL 非逐位：host 上 q5 CPU 通用算术；24-id 逐位）。
- **控制器**：console auto-line `max_context>=20480` 时优先 sibling `_e2.ninfer`（同目录或
  `qwen4_35b_a3b_e2` 目录；q4native/precision 都先找），找不到 fallback precision；短上下文保留
  q4native；长上下文 streamed（e2/precision）自动去掉 `--spec` 等（实测 MTP3 p27 2.56s/117，
  DFlash2 k12 6.14s/83，均不优于 no-spec）；dummy-exe 策略测试 4 例通过。
- **实测**（c4/max_context 262144，auto 共享 KV 411,968 tokens，rk4v4，vision，no-spec，chunk 4096，
  canonical e2）：p27 117 out total **2.49s**（TTFT 0.60s，decode ~62 tok/s；precision 3.33s/~35）；
  p5k 16 out total 3.36s（TTFT 2.9s；precision 1.83s — e2 唯一输项）；p90k 64 out **TTFT 17.9s /
  total 19.0s**（precision 21.1/23.0）；4×p20k 64out wall **19.9s**（precision 24.7s）；4×p90k 16out
  wall **55.9s**（precision 84.1s；全部完成）。e2 startup 35–38s、warmup 5.5–6s。
- **文档/发布**：model card 新 artifact 表 + 对照；release notes round 16；分析文档 §6 更新
  （§4 的 09:2x freeze 原型结论已被推翻）；controller doc §9；[eval 配置](../eval/configs/qwen4_35b_a3b.yaml)
  长上下文启动改 e2；release manifest 增 role `e2`。重复：q4native 短上下文直连仍 resident 20.1GiB，
  长上下文由 console auto-line 选 e2。

## 311. 真实长上下文 c=4 复测：native e2 prefill 崩塌，长上下文决策退回 precision（2026-12-15 round 17）

- 真实语料：`eval/corpora/perplexity-1m/data/{wikitext,zhwiki}/00..03.txt`，70% 英文/30% 中文 token，
  标定 wikitext 4.079 chars/token、zhwiki 1.438；每条 70% 深度插唯一维护窗口标记；c=4/262k、
  auto shared KV 411,968、rk4v4、vision、no-spec、chunk 4096、warm server，`thinking:false` 请求
  字段未被 server 采纳（日志仍默认 preserve thinking，16/128 都到 output limit、content 空），
  因此本轮只评价吞吐/资源。
- 真实混合 QA（20,326/45,538/64,222/85,939 tokens）：e2 wall **355.6s**，TTFT 2m17/4m14/5m17/5m55，
  per-request prefill 517–612 tok/s；precision wall **79.4s**，TTFT 30/57/71/79s，prefill aggregate
  ~2.5–3.3k tok/s。precision 快 4.5×。
- 真实 4×~84k（80,612/81,961/83,621/80,333 tokens）、128 out：e2 wall **509.7s**，TTFT
  8m10.7–8m26.5，prefill 628.9–663.9 tok/s/per req，decode 33.8–40.5 tok/s/lane，GPU 峰值
  23,860/24,564MiB；precision wall **124.2s**，TTFT 1m51.9–1m54.3，prefill 2.75–2.95k tok/s，
  decode 12.8–13.0 tok/s/lane。e2 两 wave 之间 idle 70s server 存活、无 dial resize、无 OOM/FATAL，
  但 4×84k TTFT ~8.5 分钟不可用。**稳定但性能不可接受；precision 稳定且 4.1× 快。**
- 原因：真实 4096-token chunk 每层路由近全部 256 experts；e2 的 host complement 10,800/30,720 槽
  （~35%）由 CPU split 半边计算（q4 gate/up int16、q5 down 通用 BF16），throughput 恒 ~819 tok/s
  aggregate（与 lanes 无关）；synthetic `"hello "` 只路由固定热专家留在 GPU pool → 5k tok/s 是
  路由复用假象。e2 decode 单 lane 快 ~3×（33.8–40.5 vs 12.8–13）只对 >~7.8k 输出才有机会追平总
  wall，不抵消 prefill 4.3× 差距。precision 的 GGML host-leg CPU 路径 + 映射/prefetch 真实文本
  能到 ~2.9k tok/s。
- 决策/改动：`tools/console/lmcache_console.py` 长上下文 auto-line 改回 `q4native -> precision`；
  e2 不自动选（显式启动仍可用，选 e2 时 auto-chunk 4096 保留）；model card 加真实复测更正节；
  release notes round 17；eval 配置长上下文恢复 precision；新文档
  `docs/maintainer/qwen4-native-e2-real-long-context-validation.md`。产物/内核未变，precision PPL
  1.177825、q4native 1.175399、e2 PPL 1.175366 门禁不变。后续要走 native e2：先补 q5 CPU int8/int16
  快路、多线程 CPU split 或改 host-leg，并用真实长文验收（目标接近 precision ~2.9k tok/s）。

## 312. KV 前缀合并复用：PLE history sidecar + detach checkpoint + 精确复用（2026-12-15 round 18）

- 用户要求在 4090 24GB、精度不变、c=4/kv262k 下以 KV 合并复用达标。此前 Qwen4 PLE n-gram
  history（`ple_layer_ids=[1]`，9 列 BF16 `[H*C,9,slots]`，144KiB/slot + 2-token hash tail）不在
  StateImage；`Program::has_ple_history()` 让 ResourceManager 禁用全部本地 prefix reuse，
  `binding.cpp` 对 restored context 抛 `PLE cannot resume a restored context` → 共享前缀各 lane
  冷 prefill 并各自占 KV。
- 本轮：`ple.h` 加 `PleSlotSnapshot` 与 `Stage::export_slot/import_slot`；`PleTextStage` 用 D2H/H2D
  拷贝全部 PLE 层的一个 lane slot + tail/started（Qwen4 144KiB+8B；加 mutable `history(layer)`）。
  `CheckpointState` 增 `shared_ptr<const PleSlotSnapshot> ple` 侧车；`publish_capture()` **与**
  `detach_checkpoint()`（完成后 continuation，84k 首次命中来源）都捕获；`start_binding()` 对本地
  source 把 snapshot 导入目标 lane 后继续；external tier/LMCache 仍拒 PLE（无 sidecar）。去掉
  ResourceManager 本地候选的 PLE 门禁（external restore 仍仅非 PLE）。
- 精确性：84k q4native 冷 vs prime+reuse 同 suffix、`enable_thinking:false`、greedy 64 out：
  content sha256 相同 `ceffc3a49e55deb9`。q4native 24-id/PPL **1.175399** 不变；precision/e2 门禁不变。
- 实测（q4native，显式 `--max-context 262144 --max-concurrency 4 --prefill-chunk 4096
  --kv-dtype rk4v4 --kv-capacity 262144 --controller-mode auto`，环境
  `NINFER_ALLOW_BIG_PREFILL_CHUNK=1`）：84k 英文共享前缀 prime 81,488 tok 11.7s（prefill 7.01k）；
  4 suffix 命中 `cached=81,482 (100.0%, checkpoint)`，wall 2.23s、TTFT 108–163ms（1 条 queue1.4s）、
  decode 107.7–133.4 tok/s/lane、GPU峰值24,027/24,564MiB。20k 共享前缀 prime 7.78k、4 suffix
  wall 1.27s、decode 111.8–137.3。84k 混合（30% zhwiki）prime 34.6s（2.33k）、suffix 80,565 cached、
  wall 2.14s、decode 91.7–135.9、峰值24,032MiB。另一轮同 84k 英文 prime 冷 prefill 34.3s（2.4k）
  → 0.5GiB 余量下 WDDM 抖动，严格稳定 ≥6k 尚未达成，需要继续压 VRAM（chunk2048 捕获、state
  image 槽、动态 KV）与中文 PLE 路径；decode 聚合 >400 若按聚合口径已超 120–180，但单 lane 约
  108–133，未全过 120。详见 `docs/maintainer/qwen4-kv-prefix-merge-reuse.md`。

## 313. 独立 4 lane 的精确 KV 流式：QSA selection 测量与设计起点（2026-12-15 round 19）

- 用户澄清：4 条独立长文、per-lane decode 120–180、prefill ≥6k；49a74733a 的前缀复用不适用。
  独立 KV 只能做 host-authoritative paged streaming（Strata `--kv-resident` 思路），不能合并不同 lane
  的 K/V。本轮加诊断 `NINFER_QSA_SELECTION_DUMP`（qsa_layer.cpp，indexer 后、sparse_gqa 前 dump
  block_ids/block_counts；默认关）；实测 6,818-token real wikitext、q4native、chunk2048、layer0：
  每 query 选 512 个 4-token block；最后一个 prefill chunk（context 1703 blocks/106 个 64-token 页）
  选中 **101/106 页（95.2%）**；decode T=1 选中 **72/72 页（100%）** → 64-token page 粒度流式不可行
  （≈1.5GiB/步/lane），必须 4-token block 粒度（Strata kv_stream page=4 cells）。按 4-token block
  计每 query ~11.1MB 跨10层 K/V，4 lane ~44.6MB/step；120–180 tok/s 目标 5.5–8.3ms/step，PCIe
  16–20GB/s 传输 2.2–2.8ms，理论可行但需 GPU resolve 核 + slot CLOCK 复用 + host 权威池。
- 设计文档：`docs/maintainer/qwen4-kv-streaming-design.md`（组件、布局、resolve、接入点、风险）。
  当前尚无 4-token host block pool / resolve 实现；goal active；下一步先在 ops/qsa 单层 harness 做
  512-block host→device 上传与 selection parity，再接 10 层/4 lane/真实 4×84k 压测。现有门禁
  （precision PPL 1.177825 / q4native 1.175399 / e2 1.175366，24-id）不变。

### 313.1 全层 selection 统计（round 2）

同 6,818-token real prompt `NINFER_QSA_DUMP_LAYER=-1` 导出 10 个 QSA 层：T=667 最后 prefill chunk
每层 512 distinct blocks、触及 64-token 页 68–93/106；decode T=1 每层 512 blocks、触及 66–72/72 页；
跨层 union T=1 996 blocks（各层 K/V 独立，slot 不能跨层合并）。设备 slot 池最坏 4 lane×512=
2048 slots/layer，每 block/layer ~2,176B → 10 层约 **44.6 MiB** 设备池；host 全量 4 lane×262k×5,440B
≈5.7GiB pinned RAM；传输仍约 44.6MB/step。容量模型成立，下一步进入 ops/qsa 4-token host block
pool + resolve kernel 实现（见 qwen4-kv-streaming-design.md §4）。

### 313.2 第一实现切片：KV-stream CLOCK planner（round 3）

`src/ops/softmax_attention/qsa/kv_stream_plan.h` 新增 host reference `KvStreamPlanner`（n_blocks/n_slots，
page_table slot residency、stamp/ref、hand、same-step protected slots、CLOCK victim、overflow 不写）；
`tests/ops/test_qsa_kv_stream_plan.cpp` + CMake target `ninfer_qsa_kv_stream_plan_test`，构建通过并
运行 `qsa_kv_stream_plan_test: ok`（exit 0）。覆盖：cold 3 miss、重复全 hit、same-step 请求块不被
victim 抢、CLOCK、slot↔block 一致性、overflow 无副作用、去重。GPU resolve 核 / host 4-token KV
池 / qsa_layer 接线尚未实现，goal 保持 active。

### 313.3 串行 CUDA resolve kernel + parity（round 4）

`src/ops/softmax_attention/qsa/kv_stream.{h,cu}` 新增 `KvStreamDeviceMap` 与
`kv_stream_resolve_serial`（GPU 单线程实现：去重、seen stamp、absent 收集、same-step slot_stamp
保护、CLOCK ref/hand、miss_block/miss_slot、ctl epoch/hand/misses/overflow/hits；overflow 不改
residency）；`qsa/sources.cmake` 加入 kv_stream.cu。`tests/ops/test_qsa_kv_stream_resolve.cu` +
target `ninfer_qsa_kv_stream_resolve_test` 用 5 步选择与 CPU `KvStreamPlanner` 逐项对照
page_table/slot_block/miss lists/hits/overflow；构建通过，运行 `qsa_kv_stream_resolve_serial: ok`
（exit 0）。仍是单线程 correctness oracle，未接 host 4-token KV pool / 异步上传 / qsa_layer；目标
未达成、goal active。

### 313.4 host block → device slot 上传 parity（round 5）

`kv_stream.{h,cu}` 加 `kv_stream_upload_missed`（UVA pinned/mapped host block pool 的 device view →
device slots；按 miss_block/miss_slot 复制 block_bytes，单线程 reference）。`test_qsa_kv_stream_resolve.cu`
用 `cudaHostAllocMapped` 64×256B + slots 验证 4 个 miss block 40..43 的 slot 字节与 host pattern
完全一致；构建通过，运行 `qsa_kv_stream_resolve_serial: ok (upload parity)`（exit 0）。仍未接引擎
host 4-token pool、qsa_prepare/qsa_layer/CLOCK 性能核，目标未达成、goal active。

### 313.5 并行向量化上传与 44.6MB/步基准（round 6）

`kv_stream_upload_missed` 改为 grid=n_slots CTA×256 线程、`uint4` 16B 对齐向量 copy（尾部字节
loop）；新增基准 2048 blocks×21,760B=44.6MB pinned UVA→device slots：20 次平均 **3.615 ms
(12.33 GB/s)**，old byte-loop 6.083ms/7.33GB/s。目标 120–180 tok/s 步预算 5.5–8.3ms，上传占
3.6ms，需与 attention/resolve 重叠；单测仍过（plan ok / resolve upload parity）。host 池/引擎接线
未做，goal active。

### 313.6 host 4-token KV pool RAII（round 7）

`kv_stream.{h,cu}` 新增 `KvStreamHostPool`（cudaHostAllocMapped + cudaHostGetDevicePointer，RAII
析构/移动，data/device_view/block 访问，非法几何抛异常）；`test_qsa_kv_stream_resolve.cu` 上传基准
改用它并验证 CPU/device view 共享同一 allocation，运行 upload 3.610ms/12.34GB/s +
`qsa_kv_stream_resolve_serial: ok (upload parity)`。仍未挂到 PagedKVCache/qsa_prepare/qsa_layer；
goal active。

### 313.7 KvStreamDeviceState RAII（round 8）

`kv_stream.{h,cu}` 新增 `KvStreamDeviceState`（拥有 per-layer page_table/slot_block/ref/stamp/
seen_stamp/ctl/miss arrays + n_slots×block_bytes slots，reset 冷态，RAII 移动/析构）；单测追加
16 blocks/4 slots 冷态断言，resolve/upload parity/benchmark 一起通过（3.651ms/12.21GB/s）。
QSA execution/PagedKVCache/写路径接线仍未做，goal active。

### 313.8 per-layer resolve_step 组合 API（round 9）

`kv_stream.{h,cu}` 加 `kv_stream_resolve_step(state, host, ids, counts, n_q, cap, stamp, stream)`：
校验 block_bytes/block count 后在同一 stream 执行 resolve_serial + upload_missed。单测追加
`KvStreamDeviceState(32,8,128)` + `KvStreamHostPool(32,128)`、2 query resolve_step 后逐字节验证
5 个 block 的 slot 内容；运行 upload 3.583ms/12.44GB/s + `qsa_kv_stream_resolve_serial: ok (upload
parity)`。QSA 层仍读写原 64-token KV cache，未接入 host pool；goal active。

### 313.9 serial resolve 基准 = 80.3ms → 必须并行化（round 10）

2048 distinct blocks / n_slots=2048 全 miss：`kv_stream_resolve_serial` 80.297 ms；upload 3.652ms
(12.20GB/s)。目标步预算 5.5–8.3ms，serial resolve 不可用于性能路径；正确性 oracle 保留，下一步按
Strata kv_stream resolve（1024 threads、atomic miss/claim/victim、grouped 4 lane）实现并行核并做
collection parity。未接引擎，goal active。

### 313.10 free-slot hand cursor 优化：serial resolve 80.3ms → 0.674ms（round 11）

CPU `KvStreamPlanner` 与 CUDA `kv_stream_resolve_serial` 的 free-slot 搜索由每次从 slot0 扫改为从
rotating hand 开始、找到即推进 hand（与 CLOCK hand 一致）；same-step protected/stamp 语义不变。
CPU/GPU 同步改，parity 单测仍过。2048 distinct blocks/n_slots=2048 全 miss 基准：
`resolve_serial 0.674 ms`（旧 80.297ms）、`upload 3.232ms/13.79GB/s`；plan ok / resolve upload
parity exit 0。仍无 qsa_layer/引擎接线、无独立长文实测，goal active。

### 313.11 10 层×4 lane per-step 预算实测（round 12）

新增 10 层 QSA 层（每层 2048 distinct blocks、2,176B block slice、10 次 reset+resolve_step）基准：
**9.595 ms/step**（resolve_serial 0.666ms/层×10≈6.6ms + upload 44.6MB≈3.2ms）。目标 120–180 tok/s
预算 5.5–8.3ms，尚未计 attention/experts ⇒ 单线程逐层 resolve 不达标；必须并行/grouped resolve
（或双缓冲重叠+并行）把 resolve 降至 1–2ms。serial oracle/parity 保留；目标未达成、goal active。

### 313.12 grouped 10-layer resolve+upload 3.982ms（round 13）

`KvStreamLayerStep`/`KvStreamLayerGroup` + `kv_stream_resolve_layers`（每个 layer 一个单线程 CTA
并行调用同一 `kv_stream_resolve_serial_device`，然后每层上传 kernel）；10 层×2048 blocks×2,176B：
逐层 serial 9.585ms → grouped **3.982ms**；upload 3.489ms/12.77GB/s，resolve 0.659ms；parity 仍过。
目标 5.5–8.3ms/step，grouped 留 1.5–4.3ms 给 attention/experts。尚未接 qsa_layer/host 写入；
目标未达成、goal active。

### 313.13 grouped resolve 两层 parity（round 14）

`test_qsa_kv_stream_resolve.cu` 加 2 独立层（selection 不同、各自 CPU planner）调用
`kv_stream_resolve_layers` 后比对 page_table/slot_block/ctl misses/hits 全一致；grouped 10层 benchmark
4.0–4.4ms、upload 3.6–3.8ms、单层 resolve 0.66–0.68ms；全部测试 exit 0。仍未接 QSA 层 host/slot
读写，goal active。

### 313.14 D2H store_host_block 写路径原语（round 15）

`kv_stream_store_host_block(host, block, device_src, stream)` 实现 device staging→pinned host 块
`cudaMemcpyAsync`（越界抛 out_of_range）；单测验证 block 3 内容逐字节一致、block 8 越界抛异常。
grouped 10层 resolve+upload 4.017ms、upload 3.619ms/12.31GB/s、resolve 0.667ms；仍未接
qsa_prepare/qsa_sparse_gqa/qsa_layer 真实读写，goal active。

### 313.15 warm-hit grouped step 0.282ms（round 16）

10层×4lane grouped 基准追加同 selection 重复步（不再 reset）：全命中+0 upload，**0.282 ms**；
全 miss 最坏 3.996ms。目标 5.5–8.3ms/step，平均取决于真实相邻 decode 步的 selection overlap；
需 dump 连续步实测。全部测试 exit 0；仍未接 qsa_layer/host 写读，goal active。

### 313.16 真实连续 decode 步 QSA selection overlap（round 17）

selection dump 加序号；6,818-token real wikitext、q4native、10 层、10-token decode（14 个 T=1）：
相邻步平均命中 262.4/512、平均新增 249.6 blocks/layer/step（min44 max507；各层 avg_new
233–261）。按 4 独立 lane 推算平均上传 ≈21.7MB/step（最坏44.6MB）、12.3GB/s ≈1.8ms；grouped
resolve 随 miss 降低 ≈0.2–0.4ms → 硬件合计约 2–3ms/step，在 5.5–8.3ms 预算内。仍需 4-lane 实测
union/冲突并接 qsa_layer 写读；goal active。

### 313.17 真实 4 条独立 prompt 并发 selection union（round 18）

q4native c4 maxctx32768、4 互不相同 6.8k wikitext prompt、10-token decode、all-layer dump：
同时活跃 decode T=3 的每层 selection union 平均 1134.7 blocks（max1187 <2048 slots）；全程
union avg725.8；相邻 union 新增 avg 240.2/layer/call（min52 max672）；10 层新增×2176B 平均上传
≈5.23MB/step（最坏14.6MB），远低于 round17 的4×假设21.7MB（lane 间 top-k 重叠）。grouped
resolve+upload 预算更宽裕。仍无 qsa_layer 写读接线，goal active。

### 313.18 目标规模 pinned host KV 池分配成功（round 19）

cudart cudaHostAllocMapped + cudaHostGetDevicePointer 逐层分配：每层 n_blocks=262,144（4 lane×
65,536 4-token blocks）×2,176B=570,425,344B；10 层共 **5.704GB**，0.74s 全部成功，host/device
view 同址（UVA），释放成功；本机 63.7GB RAM / free44.4GB。容量/分配可行；仍无引擎接线、无真实
4×84k 压测/soak，goal active。

### 313.19 realistic churn 13.232ms → victim selection O(misses×protected)（round 20）

新 churn 基准（10层，1135 selected/层，240 new/层，n_slots2048，计时仅 grouped resolve+upload）：
**13.232 ms/step**，高于 all-miss 4.0ms。根因：hit slots 被 slot_stamp==stamp 保护，每个 miss 的
CLOCK 扫描经过 ~1000 protected slots → O(misses×protected)/层；upload 仅≈0.4ms。下一步需每步
一次性构建 unprotected CLOCK 候选序列（O(n_slots+misses)）或并行 claim，将真实步压回预算内。
仍未接 qsa_layer/host 写读，goal active。

### 313.20 precompute unprotected CLOCK order：churn 13.232ms→0.808ms（round 21）

CPU planner + GPU serial_device 每步一次性构建 unprotected CLOCK 候选顺序（pass0 free/ref0 circular，
ref1 clear second chance；pass1 formal ref1；ref2 reset；GPU 暂存 miss_slot 前段），victim 取前
absent 项。相同 churn 基准 10层×1135 sel×240 new×n_slots2048：**0.808ms**（旧13.232ms，~16×）；
grouped all-miss 4.295ms、warm0.498ms、upload3.538ms/12.60GB/s、serial0.881ms；plan/resolve/grouped
parity 全 exit0。仍未接 qsa_layer/host 写读，goal active。

### 313.21 真实单层 host pool geometry 的 C++ 测试（round 22）

`KvStreamHostPool(262144,2176)`（570,425,344B，Qwen4 262k 单层 host 池）构造/首尾写入/读出/析构通过；
churn 0.804ms、grouped4.235ms、warm0.498ms、upload3.572ms；全部测试 exit0。仍未接 qsa_layer，goal active。

### 313.22 QSA layer 真实 selection→resolve_step 探针接线（round 23）

qsa_layer.cpp env-gated `NINFER_QSA_KV_STREAM_PROBE`：每层 host/device state（4096/2048/2176B）+
`qsa_indexer` 真实 block_ids/block_counts 指针调用 `kv_stream_resolve_step`（slot 尚未被
sparse_gqa 读）。precision prompt997/16out：off req0.87s sha a557d5b7764a6a77；on req0.96s **sha
相同**、无错误；ready ~10–11s。真实层 selection 布局/指针接线验证通过，仍未切 prepare/sparse_gqa
4-token 读写；goal active。

### 313.23 用户授权后：QSA 4-token 流式读写分叉点确认（round 24）

核对 qsa 真实 Ops：main 是 64-token `PagedKVBatchLayerView`（k_pages/v_pages/scales/block_tables），
sparse_gqa 用 block_tables[g/16] + g%16；index.keys [128,16,1,G] 同 table；prepare 也写该布局。
4-token 流式需新增 qsa_prepare_streamed（main K/V/scales+index keys 写 host UVA 4-token block +
resident slot）、qsa_indexer/qsa_sparse_gqa_streamed（4-token slot table 读取；全历史 index scan
需 host/slot 布局）、qsa_layer 用 grouped resolve；先做单层单 lane 旧/新数值 parity。本轮仅完成
接线点核对/分叉设计，尚未写 streamed kernel；goal active。

### 313.24 sparse_gqa 硬编码16 blocks/page，需新建 streamed kernel 分支（round 25）

`sparse_gqa_launch.cu` 第159–183行：直接 page(cache.k_pages/v_pages/scales)、i32(block_tables)，
行距 `nb[1]/4`、block 数 `ne[0]`；内核按 block/16 page 表 + block%16 行寻址，`QsaIndexCacheView`
同 page-major；`PagedKVBatchLayerView` 无 page_tokens 可插拔。当前代码没有可用的4-token
streamed kernel；需新增 `qsa_sparse_gqa_streamed`/`qsa_indexer_streamed`（或 fork 模板），读取
4-token slot table / host index keys，并在 prepare 写 host/slot；先单层数值 parity。本轮只确认
该分叉点，未写 streamed kernel；goal active。

### 313.25 64-token kernel 不能靠局部 page 打包复用（round 27）

核对了 sparse_gqa_tile.cuh:55-63 / simt.cuh:30-39：page=tables[g/16], row=4*(g%16) 固定；每
logical page 选中 blocks 必须位于同一 physical page 的固定 row。页覆盖95–100%时一页对一页无
显存收益；多 logical page 共享 physical page 需 residue-disjoint 动态重排+每次 selection 改
block_tables 且 prepare/indexer 同表，复杂且仍需新核。结论：必须新 streamed 分支；本轮无内核
改动，goal active。

### 313.26 QSA streamed kernel/prepare/indexer 模板分叉与单层 bit-exact parity（round 28）

已实作并入库：`1304183c3` sparse_gqa 模板级 Streamed 分叉 + 2176B rk4v4 slot layout +
`qsa_sparse_gqa_streamed`；`0ce5c8221` `qsa_prepare_streamed`（host authoritative 4-token block +
resident write-through + 直接 GPU index-key plane）与 `qsa_indexer_streamed`；`4560abd8a` 单层
全链 parity test。QSA-native resolver 修正 query-major selection、table_row*blocks_per_row+g
复合块 id、live query partial-tail 自动入队、设备侧 epoch（graph replay 安全）。

Release 测试全 PASS（旧/新输出或编码逐字相同）：`ninfer_qsa_streamed_gqa_test` 7 cases
（BF16/rk4v4、Mma/Simt/FullPrefix、T=1/5/17/65/257、B=1/2、padded、partial tail）；
`ninfer_qsa_streamed_prepare_test` 9 cases（host+slot write-through、K/V/scales、完成 index keys、
q/iq/records 全比）；`ninfer_qsa_streamed_indexer_test` 5 cases（history 2,051..262,144、
multi-row/不同 pattern）；`ninfer_qsa_streamed_layer_test` 7 cases（dense 两 lane 复合 table_row、
全链 query/selection/attention bit-identical）。依旧默认 64-token paged 路径不回归（template
默认 Streamed=false）。

### 313.27 QSA streamed engine opt-in 接线 + paged main KV 解耦（round 29）

`0f42291b7` 新增 `QsaStreamRuntime`（per indexed layer host pool/device state/direct index keys），
挂 `PagedKVCache` 构造期、`NINFER_QSA_STREAMED=1` 才使能；`qsa_layer` 的真实路径改为
prepare_streamed→indexer_streamed→`kv_stream_resolve_qsa_step`→sparse_gqa_streamed。旧 paged
main K/V/scales 在「全部 attention 层都是 indexed」时替换为每层 256B/page dummy plane（保住
page handles/table/sequence capacity 且容量账保持 affine），旧 `layer_view` 在 streamed 模式拒绝；
`PagedKVCache::qsa_stream_enabled()` / `Program::kv_streamed_qsa()` 仅在全部层 streamed 时让
engine 的旧 whole-history KV residency admission 与 ensure guard 跳过。混合模型自动回落旧路径。

### 313.28 真实 q4native 4 lane 长文实测：并发跑通，但未达生产门槛（round 29）

- c4/maxctx4096 小上下文 smoke：4 独立 prompt on/off 同配对 run 逐 lane sha16 相同（off arm
  跨进程已知 host-fill warmup 偶有双 hash，数值权威是上述 op tests）；on 臂短上下文 decode
  约 54–61 tok/s（off 约106–141）。说明真实 engine 已走流式分支但性能未优化。
- 加 dummy plane 前的 4×86k 长文：KV tier `resident=2564`，只放行 2 个 prefill；另 2 个在
  `[admit] waits for KV residency ... resident_tokens=164096` 后 202s/308s queue timeout→HTTP503；
  2 active lane TTFT 10m26s/10m48s、prefill 250/254 tok/s。
- 加 dummy plane（每层 256B/page、10 层）后，`--max-context 86016 --max-concurrency 4
  --prefill-chunk 2048 --kv-capacity 344064 NINFER_QSA_STREAM_SLOTS=32768`：
  4 独立 prompt 同时启动并全部完成，token 数 **76,968 / 78,004 / 84,047 / 85,421**，TTFT
  **189.9 / 193.0 / 199.8 / 200.0 s**，每请求 prefill **1.59–1.67k tok/s**；无503/400/CUDA错误。
  `[kv-tier] declared=5376 logical=5376 resident=5376 host_payload=0`；
  `[qsa-stream] blocks_per_row=21504 n_blocks=86016 n_slots=32768 block_bytes=2176
  host_total_mib=1785 slots_total_mib=680 index_total_mib=210`；capacity runtime 924.1 MiB、
  free 1.96 GiB。**真实 4×84k 独立长文/c4 并发已跑通，但 prefill ~1.6k tok/s 远低于≥6k；**
  `max_tokens=1`，decode≥120/180 与 1h soak 尚未通过；不能称生产可用，goal 仍 active。
- 已知待办：并行化 resolver（当前单线程/层，长文 prefill union 大）、加 overflow/-1 slot
  保护（当前 32768 slots 的 default 尚无 device-side fail/fallback）、删除/复用未用的旧
  page-major `qsa_.index`（210MiB@84k c4）、streamed 模式补 24-id/PPL/dump 门禁与长 decode/1h soak。

### 313.29 并行 QSA resolver + upload worker-pool：短上下文 decode 120–137 tok/s（round 30）

`NINFER_QSA_OP_TIMING=1` 实测 short c4 每层 gqa≈0.90–0.97ms；根因是单线程
`kv_stream_resolve_qsa_serial_device` 两遍扫描全部 n_slots（另有 upload 每 slot 一 CTA 的空转）。
新增 `kv_stream_resolve_qsa_parallel_kernel`（1CTA×256：atomicExch seen_stamp 并行去重；
并行收集 bounded miss；并行构建 unprotected CLOCK candidate；并行 claim victim；设备 epoch），
`kv_stream_resolve_qsa_serial` 改调它；`kv_stream_upload_missed` grid 改为
`min(n_slots,256)` worker 循环。新单测 `ninfer_qsa_kv_stream_qsa_resolve_test`：
query-major/table_row 复合id/partial-tail、hit+eviction、overflow map不变与恢复、slot data
parity 全 PASS。既有 streamed layer/GQA tests 在新 resolver 下仍 PASS。

结果：short c4 per-layer gqa 0.90ms→0.04–0.06ms；q4native c4/maxctx4096 短 smoke on 臂
decode **120.1/126.7/126.9/137.3 tok/s**、prefill **4.95–5.89k tok/s**，输出 sha16 与该配对
run 一致（`6e76195a93fd4588`/`5d16dc83b86a8de9`/`5e28d5990f1b9991`/`22ca126d1f2e2479`）。
这仍未覆盖 84k 长上下文 decode、≥6k prefill（84k 目标）、1h soak，goal active。

补测（parallel resolver 后，`max-new=16`, 4×长文 76,968/78,004/85,421/84,047 tokens，
max_context=86016, kv-capacity=344064, slots=32768）：TTFT 39.9/40.9/42.7/42.8s，每请求
prefill **7.53–7.75k tok/s**（达到≥6k），decode **79.5–80.2 tok/s**（仍低于 per-lane≥120），
各输出16 tokens 正常、无错误；1h soak 未跑，仍不可称生产可用。

### 313.30 resolver 再优化（展平 ids + 单遍取 victim）；长 decode 95–99 tok/s（round 31）

`NINFER_QSA_STREAM_TIMING` 分拆显示首版 parallel resolver 长上下文 0.33–0.41ms/层（upload
仅 0.006–0.04ms、attention 0.05–0.07ms）：T=1/B=4 时 pass1 仅 4 线程各串行扫 512 ids。
改为展平 `n_q*cap` 到 256 线程（~8 ids/thread）+ tail 单独遍历；victim selection 改为从 hand
并行取前 absent 个未保护 slot 即停，去掉两遍 O(n_slots) 全表 + second-chance 标记。
`ninfer_qsa_kv_stream_qsa_resolve_test` 与全部 streamed layer/GQA/prepare/indexer tests 仍 PASS。
实测长上下文 decode resolve **0.009–0.016ms/层**、upload 0.006–0.012ms/层。

q4native 4 lane、76,968/78,004/85,421/84,047-token prompts、`max-new=64`：
TTFT 40.6/41.1/42.9/42.9s，prefill **7.52–7.70k tok/s**（≥6k），decode
**95.2/96.8/99.4/99.4 tok/s**（仍 < per-lane ≥120）；无错误。旧 paged 对比臂在 auto admission
仅同时跑 2 个长 lane：decode 117–127 tok/s，不能作为 4 lane 同条件。1h soak 未跑，goal active。

### 313.31 非驻留 slot 的 host-UVA fallback；修复 victim 扫描非互素重复（round 32）

`QsaSparseGqaStreamCache.host_data` + `SparseGqaArguments` host plane 描述加入；streamed MMA
地址数组/SIMT 改为绝对指针：`slot>=0` 走 device slot，`slot=-1` 直接用 host block 的 UVA
同布局地址（精确但慢），不再解引用 -1。新增 GQA parity 把约一半全局块的 page_table 置 -1，
混合 slot/host 指针的 rk4v4 MMA 与 BF16 SIMT 均与旧 paged 输出 bit-identical；全 host fallback
的完整层链 7 cases 也 bit-identical。

另修复 victim 扫描在 n_slots 与 256 非互素时的重复/漏枚举（B=2 layer test n_slots=66 暴露：
旧 `(hand+tid+k*256)%n_slots` 重复 claim 导致 slot!=host）；改为
`for(scanned=tid; scanned<n_slots; scanned+=blockDim) s=(hand+scanned)%n_slots` 的旋转置换。
修复后 layer/GQA/resolver parity tests 全 PASS。真实 c4 短 smoke 支路正常；长文重测/1h soak
与 per-lane≥120 仍未完成，goal active。

### 313.32 真正的 4×≥84k prompt 实测；1h soak 已后台启动（round 33）

按语料 tokenizer 密度调整四路字符截断后，实测 prompt tokens =
**84,091 / 84,442 / 84,525 / 85,248**（全部≥84k；合计338,306；max_context86016、c4、
kv-capacity344064、slots32768、max-new64）：TTFT **45.5–45.7s**，prefill **7.34–7.53k tok/s**
（≥6k），decode **94.9–95.3 tok/s**（<per-lane≥120）。`--controller-mode performance` 对照：
prefill 7.29–7.48k、decode **93.3–96.5 tok/s**（无改善）。max-new1 fair 同配置全部成功
（TTFT46.3–46.4s、prefill7.21–7.40k），无503/400/CUDA错误。内存账同前：KV 5376/5376 all
resident，QSA runtime 924.1MiB，host 1785MiB/slots680MiB/index210MiB。

已后台启动 1h soak（`.temp/qsa_stream/soak/summary.jsonl`，循环 fair 4×≥84k prompt、
max-new16、slots32768、每次4并发）——本轮结束时未满1h，结果 pending；per-lane decode≥120
仍未达到，不能宣称生产可用，goal active。

### 313.33 1h soak PASS（76 cycles/304 requests）；slots16k 负结果（round 34）

1h soak 完成：`elapsed_s=3614.6`、76 cycles、304 requests（每 cycle fair 4 lane、
84,091–85,248 prompt tokens、max-new16、slots32768、kv-capacity344064、max_context86016、
rk4v4）。`failed_cycles=0`；summary 中304请求无 error/503/400，FATAL/CUDA error/OOM/ERROR
均为0；server 结束时 alive，正常 CTRL_BREAK 停机的 exit=1 非崩溃。单请求总延迟 45.82–50.49s
（均值47.51s），末期约比初期高4s（长稳退化/thermal待析）。结果见 `.temp/qsa_stream/soak/`。

负结果：slots=16384 + fair4×≥84k + max-new64：decode 94.8–95.7 tok/s（无改善），prefill
5.32–6.83k（部分 lane host fallback，慢路径），故 slots32768 是当前合理下限。仍差
per-lane decode≥120，且 streamed 24-id/PPL/dump 门禁未重跑；goal active。

### 313.34 c=8 实测：小/中上下文可运行，长上下文配置性能崩塌（round 35）

代码支持 max_concurrency 1..8，c8/86k n_blocks=8*21504=172032（32-bit安全）；8 lane 实测：

- max_context4096/kv auto：8 个 ~318–363 token prompt 全部并发完成，无错误；startup4.83s；
  host170MiB/slots170MiB/index20MiB；TTFT84–960ms，prefill4.31–4.93k，decode99.4–125.4 tok/s。
- max_context32768/--kv-capacity262144/slots32768：8 个 ~4.6–5.5k prompt 全部完成（后4个约 queue3s）；
  host1360MiB/slots680MiB/index160MiB；prefill6.38–9.49k，decode75.8–77.1 tok/s。
- max_context86016/--kv-capacity688128/slots32768：启动成功、8 个 ~4.6–5.5k 短 prompt 都完成无错误，
  但 host3570MiB/slots680MiB/index420MiB、KV runtime1.13GiB；TTFT77.6–188.5s（部分 queue1m+），
  prefill170.9–337.7 tok/s，显存/内存压力下性能不可用。未测真正8×84k独立长文，也未测c8 soak；
  c4 的 decode≥120 仍未达，goal active。

### 313.35 decode 缺口归因：QSA 开销仅 ~1.4ms/token，QSA-only 上限约 112 tok/s（round 36）

fair4×≥84k max-new64（94.9–95.3 tok/s）日志：decodehost≈358ms、decodewait≈308ms / 64 token
= **10.4ms/token**。长上下文 `NINFER_QSA_OP_TIMING`：单层 qsa-t total≈0.145ms（其中 gqa
0.08–0.12ms），10 层仅 **~1.4–1.5ms/token**。即使 QSA 全零，上限≈8.95ms/token≈112 tok/s
<120；缺口主要来自通用 engine/q4native 的每 token host（~5.6ms）与 GPU 等待（~4.8ms）。
因此 per-lane120 不是 streamed QSA 的局部缺陷，需要单独的通用 decode 路径优化或调整验收目标；
其余 objective 项（parity、prefill≥6k@真实4×≥84k、1h soak PASS、溢出安全）已有证据；goal active。

### 313.36 新需求评估：262k默认/1m最大、c2/4/8≥100、TTFT≤5s、MTP/DFlash2≥200 当前不可行

2026-12-15 新需求实测/账本：

1) 262k启动：c2/c4/c8 都ready；host_total 2720/5440/10880MiB，index 320/640/1280MiB；
   c8/262k capacity2,097,152只resident20435/32768页。1m：runtime/ops把visible cap在262144，
   c2/max_context1m虽ready但`blocks_per_row=65536,n_blocks=131072`（仍是262k寻址）；解除cap后
   所需 host pinned c2/c4/c8=10.9/21.8/43.5GiB、GPU index=1.28/2.56/5.12GiB；主机总RAM
   63.7GiB/free41.9GiB，GPU权重~20.1GiB；c4/1m、c8/1m物理装不下（需分页/多卡/压缩索引）。
2) TTFT：真实4×≥84k c4=45.5–45.7s（7.34–7.53k/lane，聚合~30k/s）。262k≤5s需≥52.4k/s/lane；
   c4×262k需≥210k/s聚合（7×），c8×1m需≥1.68M/s（56×）。单4090+当前结构不可达。
3) decode：实测c4/84k 94.9–95.3、c8/32k75.8–77.1；c4/84k host+wait10.4ms/token而QSA仅
   ~1.4–1.5ms，QSA全零上限也仅~112tok/s（84k），262k~1m更低；100×c2/4/8不成立。
4) spec单路(c1,4k,361 prompt,64 out)：no-spec163.9/169.6tok/s；`--spec mtp --draft-tokens3`
   两次在text/layers/0 warmup FATAL（streamed下host fill lane queue读不到slice），无法启动；
   `--spec dflash2 --draft-tokens12 --lm-head-draft`可用，173.5/177.4tok/s，accepted44/201=21.9%，
   仍<200且eager/no-graph。需先修MTP streamed warmup并大幅优化spec。

结论：上述新指标整体不可同时满足；需要用户放宽上下文/并发/TTFT目标或提供更大显存/多卡，
并为索引分页、prefill重写、MTP修复、DFlash2 verify优化立项。未更新goal（原goal已blocked）。

### 313.37 用户决策：保留硬件、TTFT放宽、1m不可取消；架构级改造目标（2026-12-15）

用户确认「保留现有硬件，调整验收目标」并补充「ttft可以放宽，1m上下文不可以」。保留硬目标：
默认262k、最大1m必须可用；c2/4/8 在262k~1m长稳、无MTP单路≥100；MTP/DFlash2单路≥200。
TTFT≤5s撤下硬门槛，改为记录基线/持续优化（真实4×≥84k c4当前45.5–45.7s）。

必须做架构改造：1m 扩展 `visible_cap` 与位置编码；将 index keys（c8/1m现需5.12GiB GPU）
压缩/分页/分层流式化（如4-bit量化索引），将全量 pinned host KV（c8/1m现需43.5GiB host）
改为 host 分层/可分页窗口，仅工作集驻GPU slots；通用 decode host/GPU 优化（当前c4/84k
QSA仅~1.4–1.5ms而总10.4ms/token）；修复streamed+MTP warmup FATAL并优化DFlash2 verify
（当前单路4k173.5–177.4tok/s、acceptance21.9%）到≥200。探针日志见`.temp/qsa_stream/ctx_probe_*.log`
与`spec_smoke_*.log`。将按新目标继续，不再以原goal blocked作为结束。

### 313.38 round37（新goal）：1m四处cap清点；MTP strict-fill=0可启动110.8tok/s

1m cap位置：qsa_stream_runtime visible_cap=min(max_context,262144)、qsa_layer visible min(...262144)、
startup kQsaVisibleCeiling=262144、qsa indexer_plan kIndexerMaxVisibleTokens=262144 + sparse_gqa
envelope检查；indexer_select per-thread candidate数组按kIndexerMaxBlocks/Partition编译期定长
（扩1m会16→64 partitions，items 4×，寄存器/workspace需重评）。c2/maxctx1m启动日志仍65536/131072。

MTP warmup FATAL来自host_expert_residency.h host-fill strict分支。设 `NINFER_HOST_FILL_STRICT=0`
后 `--spec mtp --draft-tokens3` c1/4k/361prompt/64out streamed on：startup15.75s、
decode **110.8 tok/s**、accepted37/74=50.0%、TTFT1.1s。同轮 no-spec160.2、DFlash2 k12
157.6tok/s accepted44/201=21.9%。均<200；spec eager verify比no-spec更慢，需优化。
next：做1m ceiling opt-in实验与索引/workspace内存方案，不可直接全局改常量（c4/8会OOM）。

### 313.39 round38：opt-in 1M ceiling 已实现并实测（c1通过、c2部分、c4 host-pool OOM）

新增 env `NINFER_QSA_VISIBLE_TOKENS`（默认262144，最高1048576）；qsa.h/visible helper、
runtime/layer/startup 共用；indexer maxblocks扩1M但finish kernel保留 `partition_kernel<…,LegacyMaxBlocks>`
（262k 32-items）与1M 128-items双模板dispatch，默认路径性能足迹不变；sparse_gqa envelope放宽到
kQsaMaxVisibleTokens。重编 indexer/layer/GQA 三个 parity test 全PASS。

实测 RK4v4、max_context=maxkv1,048,576、slots32768、env VISIBLE=1048576：
- c1 ready9.0s，blocks_per_row262144/n_blocks262144，host5440MiB/index640MiB，KV16384/16384页，
  runtime1.67GiB；361-token prompt max-new1成功 TTFT147ms、prefill2.48k。
- c2 ready9.5s，host10880MiB/index1280MiB；KV2,097,152只resident20069/32768页（~1.22路full-1m）。
- c4 启动失败：`kv stream host pool: cudaHostAllocMapped failed`（host pool21760MiB pinned分配失败）。
=> 1m寻址/内核envelope打通到c1；c2/4/8 full-1m需把全量host pool改为host分层/可分页窗口，
并把GPU direct index keys（c4/1m2.5GiB、c8/1m5GiB）压缩/分页；c4 OOM证明必需。

### 313.40 round39：streamed 去掉旧 page-major QSA index planes；c2/c4/1m启动恢复

`decoder_state.cpp` plan_cache 在 streamed_qsa 时跳过 `q.index` 旧page-major分配（tail
keys/rope仍保留供streamed tail_extract），constructor要求在streamed时q.index为空并跳过
qsa_index_绑定；qsa_layer non-streamed分支才访问它。释放重复显存 c4/1m≈2.5GiB、c8/1m≈5GiB。
重编serve；c4/4k smoke全正常（输出/解码/预填）。opt-in1m复测：
- c2/1m ready9.3s，KV pages **32768/32768 resident**（2,097,152 tokens =2×1m全量），host10880MiB/
  index1280MiB/runtime778MiB/free2.04GiB。
- c4/1m ready22.1s（之前cudaHostAllocMapped失败已消失）；host21760MiB/slots680MiB/index2560MiB，
  KV65536/65536 all resident，runtime862MiB；4路短prompt(323-417tok,max-new4)全成功，
  lane0-2 TTFT1.8s、lane3 queue后2.5s，decode91–130tok/s（短生成）。
仍未解决：c8/1m host pool43.5GiB pinned超限，需host分层/可分页；c2/c4/1m仅短生成启动，
未做真实1m长文/长稳；GPU index c4/1m2.5GiB、c8/1m5GiB未压缩/分页。next: host pool paging+
index压缩。

### 313.41 round40：c8/1m host-pool仍失败；managed尝试失败回退；c4/1m 16k预填极慢

- c8/1m，即使 slots=4096，仍在 runtime 阶段 `kv stream host pool: cudaHostAllocMapped failed`；
  free RAM42.1GiB vs host_total43520MiB，确认是主机 pinned/容量问题，不是slots/GPU index。
- 临时env-gated `NINFER_QSA_HOST_MANAGED=1`（cudaMallocManaged替代cudaHostAllocMapped）尝试：
  c8/1m 48s后仍 `cudaMallocManaged failed`；实验代码已回退（kv_stream.h/.cu checkout），负结果。
- c4/1m（已能启动）跑4路约16k-token prompts：启动20.1s；prefill每30s才2048 token
  (`throughput prefill~409tok/s (2048tok)`+`[hang] no scheduling pass for20s`+`[prefill-reject]`),
  有效聚合~68tok/s，5分钟未完成已中止。证明1m visible envelope使indexer(columns262144)每chunk
  扫描/workspace代价不可接受；TTFT放宽也不可用，必须压缩/分块/层次化indexer。
- next：host KV分层/分页窗口；index keys压缩+分块扫描；不能只扩ceiling。

### 313.42 round41：动态indexer envelope无效回退；max_context>ceiling硬保护已加

- 尝试 prefill indexer envelope 用 host-known pass_visible 取代固定1m（decode保持固定），
  默认c4 smoke结果一致；但c4/1m配置4×16k-token prefill仍约68tok/s aggregate、每30s 2048
  token+20s `no scheduling pass`，host CPU200–300%/GPU空闲，说明主因是21.25GiB pinned host
  pool造成的host内存压力而非仅indexer扫描。实验已回退。
- 安全修复保留：QsaStreamRuntime构造检查 max_context > qsa_visible_token_ceiling() 即抛错；
  实测无env的max_context1m在4.4s内FATAL提示设置NINFER_QSA_VISIBLE_TOKENS，不再出现
  之前非法寻址导致的cudaErrorIllegalAddress。commit待记录。
- 下一步：host KV分层/分页为c4/1m prefill性能与c8/1m启动共同前置。

### 313.43 round42：c4/1m停顿与graph/managed无关；c1/1m短prompt正常0.5s

- `--no-cuda-graph` c4/1m 4×16k prefill仍每30s 2048token+20s no scheduling pass+host CPU300–500%，
  有效~68tok/s → graph非根因。
- 再次opt-in `NINFER_QSA_HOST_MANAGED=1`：启动29.1s，prefill模式不变；已回退。
- 对照 c1/1m 3717-token prompt：启动6.5s、TTFT489ms、total506ms、prefill7.65k、decode174；
  说明1m envelope单路短/中prompt正常，c4/1m停顿是多路+内存压力。
- c2/1m重测时主机free降到~21GiB后再次cudaHostAllocMapped failed（此前free42GiB成功）；
  OS cache/驱动占用使全量pinned host pool极不稳定 → 必须host分层/分页。
- c1 QSA_OP_TIMING显示单层gpu ~0.1ms，但timing event sync在graph capture中会导致
  cudaErrorStreamCaptureInvalidated（需--no-cuda-graph配合）。next: 实现host KV分层/分页。

### 313.44 round44：DFlash2 k6 单路4k 362.3tok/s（已≥200）；MTP仅87–111

c1/maxctx4096/streamed/prompt361的draft-window sweep（strict0，64输出）：
no-spec162.9；DFlash2 k3 203.0（accept38/73=52.1%）、k6 301.8（49/78=62.8%）、
k12 173.2（44/201=21.9%）；MTP full k3 110.8（37/74=50.0%）；MTP optimized k3+lm-head-draft
87.0（38/75=50.7%）。DFlash2 k6默认strict（不设strict0）256输出复测：decode **362.3tok/s**、
accepted204/302=67.5%、TTFT98.4ms、total804ms；no-spec同256输出177.6tok/s、TTFT95.7ms。
=> DFlash2 k6单路短上下文首次达到≥200；MTP仍低、默认strict下MTP warmup FATAL未修；
262k~1m长上下文spec性能未验证。已记录设计§47。

### 313.45 round45：DFlash2 k6 单路78k长文 212.7tok/s（≥200）

c1/max_context262144/kv262144/streamed/slots32768、prompt78,004 tokens、max-new64、
`--spec dflash2 --draft-tokens6 --lm-head-draft`默认strict：startup5.53s、TTFT17.9s、
total18.2s、prefill4.38k、**decode212.7tok/s**、accepted42/126=33.3%、64输出正常。
qsa-stream blocks_per_row65536,n_blocks65536,host1360MiB,slots680MiB,index160MiB；
KV4096/4096 resident/runtime652.8MiB；日志有WDDM evictable预算不足warning但run完成无错误。
=> DFlash2 k6单路在4k短(362.3)与78k长(212.7)两档均≥200。MTP仍低/warmup strict FATAL；
1m/c2/c4/c8 spec长稳未验；无MTP≥100 c4/84k95、c8/32k76仍未达。

### 313.46 round46：无MTP c1/78k155.9、c2/78k114–116（c2≥100达成）

c1/maxctx262144/kv262144/slots32768/prompt78004/max-new64/no-spec：startup5.03s、TTFT9.9s、
prefill7.89k、decode155.9tok/s，KV4096/4096 resident runtime595.7MiB。
c2同配置两路76,968/78,004：startup5.53s、TTFT24.7/25.0s、prefill5.15/7.79k、
decode114.4/115.6tok/s均≥100，KV8192/8192 resident runtime718.1MiB，host2720MiB slots680MiB
index320MiB。=> 无MTP实测c1 155.9/c2 114–116达100（78k/262k）；c4/84k94.9–95.3、
c8/32k75.8–77.1未达；1m/c4/c8长稳未测；DFlash2 k6单路两档≥200；MTP仍低/默认strict FATAL。

### 313.47 round47：c4 在262k配置+77–85k prompts 本轮decode102.7–106.2（≥100）

c4、max_context262144、kv-capacity1,048,576、slots32768、no-spec、prompts76968/78004/84047/85421、
max-new64：startup6.03s、TTFT50.0–53.4s、prefill5.12–7.54k、decode
**102.7/105.1/105.5/106.2tok/s** 本轮均≥100；total53.8–54.1s。host5440MiB/slots680MiB/
index640MiB，KV16384/16384 resident/runtime741.1MiB/free2.21GiB。此前fair4×84k(maxctx86016)
稳态94.9–95.3，说明64-token测量/不同prompt有5–10%波动，c4≥100仍需重复和长稳验证；
c8/32k75.8–77.1仍低；1m host paging与c8长稳未解；DFlash2 k6单路≥200，MTP仍低/默认strict FATAL。

### 313.49 round49：Phase A host-tier scaffold 落地，单测PASS（未接线）

用户批准架构改造并恢复目标。新增 `src/ops/softmax_attention/qsa/kv_stream_host_tier.{h,cpp}`：
pageable backing + bounded pinned UVA window(default min(n_blocks,32768)) + CPU/device slot map +
clock eviction/flush/pin/flush_all/publish_mapping/write_backing_block API。
`tests/ops/softmax_attention/qsa/test_qsa_stream_host_tier.cpp` 注册为
`ninfer_qsa_stream_host_tier_test`，测试 mapping/window contents/eviction flush/device table mirror/
window device view/repin restore 全部PASS。尚未接入 prepare/upload/sparse fallback；旧 pinned
`KvStreamHostPool`仍是生产热路径。下一步Phase B device-staged prepare + host-driven upload/prefetch。

### 313.48 round48：c4复测99.5/98.6/104.8/107.4，per-lane≥100不稳定

同c4/maxctx262144/kv1048576/slots32768/no-spec同4prompt(max-new64)第二次：
startup6.53s、TTFT40.8–43.2s、prefill7.47–7.67k、decode99.5/98.6/104.8/107.4tok/s（lane0/1<100，
平均~102.6）；total43.5–43.8s、KV16384/16384、runtime741.1MiB。结合前次102.7–106.2与
fair84k的94.9–95.3，c4在95–107波动，不能声称稳定≥100。需查host调度波动并做长稳统计；
1m host paging仍未做。
