# ninfer 4090/sm_89 分支 vs 上游 Neroued/ninfer 对比报告

- 对比日期：2026-12-14；只读分析（`H:\TeleAgentWorks\repo` 未改动，未跑 GPU/bench）。
- 本地：`a84a84a4e`（master，origin=`wljmmx/ninfer`，clone 中 `origin/master` 与仓库 HEAD 一致）。
- 上游：`upstream/master = dc60e8e94`（2026-12-07，Neroued/ninfer），上一观察点 `7475be956`。
- 结论先行：**两条历史同源但已深度分叉，不应 merge/rebase**；上游 186 个独有提交中绝大多数属于 NVFP4/FP8 Blackwell（RTX 5090 / DGX Spark）与 Inkling-2 线，对 4090 GGUF/sm_89 线不适用。真正值得吸收的是少量横切小项：`--proposal-head` 语义与 full-vocab Q4 proposal head 转换链、serve 的 `reasoning_effort=off`、eval 配置/文档、以及 1 个可选引擎回收改动。

> **2026-12-14 22:xx 后续**：P0/P1 中 `--proposal-head full|optimized`（保留 `--lm-head-draft` 别名）、
> full-vocab Q4 proposal head 转换链（官方 `proposal.py` full-domain + `grouped_mse`；GGUF packer 生成
> `text.proposal`）、两条线重转与 MTP/DFlash2 复测、`eval/configs/qwen4_35b_a3b.yaml` 适配均已完成，
> 见台账 §307 与 release notes round 14。`508943439`（非 owner 冷缓存回收）仍为可选未做项。

## 1. 仓库关系与提交计数

| 项目 | 结果 | 证据 |
|---|---|---|
| 共同根 | `410b9f6c2` | 两侧 `rev-list --max-parents=0` 相同 |
| merge-base | **`454b922f6`**（2026-11-16，`docs: publish Flash Next Spark performance`） | `git merge-base a84a84a4e dc60e8e94`；是两侧共同祖先 |
| 本地并入上游点 | `695ab26ed`（2026-11-17，`chore(upstream): triage upstream through 454b922f and record it as ancestry`），父为本地 `9303d25c5` + 上游 `454b922f6` | `git rev-list --parents -n1 695ab26ed` |
| 上游独有 | **186**（线性，无 merge） | `rev-list --count origin/master..upstream/master` |
| 本地独有 | **2511**（含 3 个 merge：`4d7fb4b79`、`cc3938c96`、`695ab26ed`） | `rev-list --count upstream/master..origin/master` |
| 本地构成 | 合并前本地线 `68c54356f..9303d25c5` 共 1119 提交（其中 **1086** 不在上游历史内）+ 合并提交 1 + 合并后 `695ab26ed..origin/master` **1424** = 2511 | `68c54356f` 是 `9ec929c8f` 与 `454b922f6` 的 merge-base（2026-10-05 分叉点附近） |
| 文件级分叉 | merge-base→上游 1728 files（+170451/−39957）；merge-base→本地 4298 files（+400747/−338697）；**上游↔本地 4789 files（+407406/−475850）** | `git diff --shortstat` |

要点：本地线并非“落后上游 186 个提交”，而是自 2026-10-05 起独立演进了 1119 个提交，11-17 才把上游追到 454b922f6；此后本地又做了 1424 个提交。上游 186 个提交只是同期的一小条支线。**任何整树 merge/rebase 都会把 NVFP4/Blackwell 模型与 packed-prefill 重构灌入，风险远大于收益。**

## 2. 上游独有 186 提交分主题

按提交日期/主题分组（`git log --oneline origin/master..upstream/master`）：

| 主题 | 约数 | 代表提交 | 对 4090/sm_89 适用性 |
|---|---|---|---|
| Qwen4-35B-A3B / RTX 5090 / Spark 线（12-04～12-07） | 68 | `fd2710a48`（Qwen4-35B NVFP4 转换器+3D NVFP4 bank+配方）、`2fa1f0927`（qwen4_exp→qwen4）、`e66c49a1c`、`a9cebd3b3`、`f137bad8d`、`49dab0678`、`b6d18d472`、`2cfc0d1fb`、`14a12935c`、`9c4557a94`、`cfd123cfd` 等 19 个 Spark perf、`8c115d92d`/`22fefbb37`/`0cb166e40`/`85ccbb835`/`c64a4600f`/`218171ca0`/`dc60e8e94` 文档 | 主体 NVFP4/FP8/RTX 5090/Spark **不适用**；横切可看 `7525a87e2`、`9ac6919c6`、`424c733b9`、eval/docs/model-card；`1207 MTP` 仅 manifest |
| Inkling-2 / DSpark / RTX 5090 新算子（11-26～11-28） | 54 | `afb4ee56c`、`d3028fcea`、`19d23a912`、`243b0c598`、`2185621fb`、`88fa42de4`、`330f38c0a`、`6d2c21fbb`、`770c398c4`、`346ae67e4` 等 | **不适用**（新模型、RTX 5090 专属算子、DSpark、Markov head、SWA(24,8)） |
| packed 多请求 prefill / ContextBucket / DecodeGraphSuite / varlen / 动态投机（11-19～11-25） | 58 | `22f2e08f2`、`2d26188b2`、`cbd9cded3`、`2b375f7d6`、`c39c171c5`、`e1852c20d`、`58a549986`、`2492b0d25`、`b846f087c`、`9073da51c`、`22db56205`、`4b7a5deef`；例外：`2519b6fdc`（converter MSE 量化）值得单看 | **暂不吸收**：跨全部模型/引擎的大重构，与本地 `text_arch`/engine/MTP/DFlash2 线冲突；非 Blackwell 专属但工作量与风险过大 |
| 其他横切/文档/测试（11-16～11-29） | 6 | `ebdc67e58`（prefix 共享，83 files）、`22c225b60`（DecodeGraphSuite memset 修复）、`afeab9fc9`（sampling 统一，75 files）、`69b54747a`、`72d72df38`、`0b346813a` | `22c225b60` 针对上游新 `DecodeGraphSection`（本地无）；`ebdc67e58`/`afeab9fc9` 与本地结构冲突；`69b54747a` 等仅文档 |

> 交叉引用：`2519b6fdc` 属 11-24 日期组，但内容是 converter 量化（`grouped_absmax` → `grouped_mse`、允许有符号 FP16 scale 与 q8=−128），与 proposal head 一起评估，故单列在 3.1。`4126ecf40`、`a754fcf3`、`439e1075e`、`2507d770a` 均在 merge-base 之前，**已在本地上游祖先里**（`git merge-base --is-ancestor ... 454b922f6` 退出码 0）。

## 3. 重点逐项评估

### 3.1 Qwen4-35B converter 与 full-vocab Q4 proposal head

上游：
- `4126ecf40`（2026-10-18，merge-base 之前）在做 config 统一时已把 CLI 改为 `--proposal-head full|optimized`（`git show 4126ecf40:src/product/config/schema.cpp` 为 `{Field::ProposalHead, ..., "--proposal-head", "", "full|optimized", ...}`；docs 同步把 `--lm-head-draft` 全部替换）。本地移植 `f1dd374cf`（2026-11-07）保留了旧名：`src/product/config/schema.cpp:79` 为 `"--lm-head-draft"`（无参数布尔；`options.cpp:443-445` 把 `"optimized"` 映射为 Optimized，其余 Full）。
- `2507d770a`（10-20）：`feat(qwen4exp): add optimized Q4 MTP head`，新增“完整词表 A16 Q4 proposal head（`--proposal-head optimized`）”。`fd2710a48`（12-04）：`tools/convert/official_recipes.py` 新增 `_qwen4_35b_a3b`/`qwen4_35b_a3b`/`qwen4_35b_a3b_a16`，调用 `add_official_proposal(recipe)` 并 `recipe.place("proposal/*", (2, 2))`；`docs/weight-conversion.md` 写明 “Q4 full-vocab proposal head, optional Q8/BF16 DFlash2”。其 3D NVFP4 bank 与 NVFP4 配方**不适用** GGUF 线。
- `424c733b9`（12-05）：Qwen4 配方在存在 `mtp` **或** `dflash2` 时都加 proposal（`if "mtp" in model.components or "dflash2" in model.components: add_official_proposal(recipe)`）。
- `2519b6fdc`（11-24）：`grouped_mse` 取代 `grouped_absmax`；proposal 改用 `grouped_mse` + `activation_policy="A16Only"`；同提交放宽 row_split 契约（有符号 FP16 scale、q8=−128）。
- `fd2710a48` 还把 `--proposal` 守卫改为 `if args.proposal and "proposal" not in model.components["text"]`，避免覆盖架构自带 proposal；provenance 只在 indexed 时写 ranking（`__main__.py` 231-235/257-258）。

本地：
- 引擎侧已支持 `ProposalHead::{Full,Optimized}` 与 artifact 的 `"proposal": {"domain": "full"}`（`src/artifact/schema.cpp:283-295`；`src/models/common/text_arch/load/text.cpp:255-277` 中 `proposal.indexed ? proposal.rows : target.vocab_size`）；`load.cpp:181-183` 报错 “no text.proposal component … drop --lm-head-draft”。
- **但转换器侧不完整**：`tools/convert/proposal.py:45-95` 的 `add_proposal(rows: int = 131072)` 仍无条件做 shortlist、写 `{"domain": "indexed", "rows": rows}` 并添加 `proposal/token_ids`；而 `add_official_proposal`（98-110）对 `proposal_domain == "full"` 传 `rows=None`，`qwen4_exp.py:612` / `qwen4.py:612` 正是 `proposal_domain="full"` → 静态看会走进 `select_shortlist(..., rows=None)` 的 int 比较并失败；`methods.py` 只有 `grouped_absmax`（196/298），**没有 `grouped_mse`**；recipe 也没有 `activation_policy="A16Only"` 的 proposal 赋值。
- 本地 35B 产物由 GGUF packer `tools/qwen4exp/convert_gguf_to_ninfer.py` 生成，不含 proposal；`model-cards/Qwen4-35B-A3B-NInfer/README.md` 列 components 为 text/vision/mtp/dflash2。HEAD `a84a84a4e` 因此“artifact 没有 `text.proposal` 时去掉 `--lm-head-draft`、回退 full head”。
- 结论：**proposal head 是“引擎已通、产物/转换器/CLI 未通”**。可吸收但属独立小项目：① CLI 对齐（见 3.4）；② 移植 `proposal.py` 的 full-domain 分支与 `grouped_mse`/`A16Only`（`2507d770a`+`fd2710a48`+`2519b6fdc`）；③ 在 GGUF packer 里从输出头生成 full-vocab Q4 proposal 并写入 `text.proposal`（需新增量化/布局逻辑，未验证）。收益：可用 4-bit 全词表草稿头替代 full head 做 MTP/DFlash2 proposal；成本中等、风险中。

### 3.2 MTP：`7525a87e2`、1207 MTP weights、eager MTP 与 norm 约定

- `7525a87e2`（12-05）只改 `src/models/qwen4/execution/mtp.cpp` 的 `pre_fc_norm_hidden`：由 `hc_grouped_rmsnorm(conditioning, hidden_norm.view({h,streams}))` 改为 `ops::rmsnorm(conditioning.view({dimension(c.residual_width()), m}), hidden_norm, eps, true, ...)`，即**跨全部 HC stream 的全局 RMSNorm**；测试改成 global 语义（`conditioning` 只有一个 stream 非零，global 输出 2.0）。
- 本地 `src/models/common/text_arch/execution/text.cpp:806-823` 默认已是 pooled/global：`ops::rmsnorm(flat_hidden, mtp_->hidden_norm, ...)`；stream 分路仅 `NINFER_MTP_HNORM_STREAM` 的 A/B 开关，注释记录实测 stream 形式更差（k=3 acceptance 0.042 vs 0.064）。**语义已等价，无需吸收**；如要收尾，可补一个与 `7525a87e2` 同构的回归测试，防止误切 stream。
- 注意 `norm_unit_offset` 是本地独有约定：`src/models/common/text_arch/load/mtp.cpp:66-74` 按 artifact `name` 前缀 `Qwen4-35B` 设 `norm_unit_offset=false`（raw sidecar gamma，不再 +1）；上游 `execution/mtp.cpp` 仍传 `true`；本地 `c9716a21e` 记录“产物 MTP norm 是 sidecar 原始 gamma，engine 不再 +1”。**这是本地修复，必须保留，不要照搬上游 `true`。**
- `439e1075e`（`feat(qwen4-exp): integrate eager mtp execution`，10-15）是 merge-base 祖先，已在本地祖先链中。merge-base 之后上游 MTP 相关只有：`7525a87e2`、`f137bad8d`（qwen4 拆分 FFN/PLE/MTP 的重构）、`9073da51c`/`2492b0d25`（动态投机架构，见第 2 节）、`dc60e8e94`（manifest）。
- `dc60e8e94`（12-07，1207 MTP weights）只改 `model-cards/Qwen4-35B-A3B-NInfer/{README.md,SHA256SUMS,artifact-manifest.json}`：基座 revision `849378c8…` → `e45bb952…`（“includes the 2026-12-07 MTP weight update with Main and Vision weights unchanged”）；artifact bytes 34,205,682,944 → 34,205,684,228，sha256/artifact id 更新；`sm_120a` → `sm_120a / sm_121a`。**没有代码或权重文件**。我们的 35B 产物是 `Qwen4-35B-A3B-UD-Q4_K_XL` GGUF + `mtp-Qwen4-35B-A3B-Q8_0.gguf` sidecar 的独立 4090 线，不适用；除非重新从 `e45bb952` 导出 GGUF，否则无需追。

### 3.3 DFlash2 causal + Q8 codebooks vs 本地 DF2P pack-native / 16-row

上游（参数式、模型内建路线）：
- `424c733b9`（12-05，6 files +119/−10）：`src/models/common/dflash/config.[ch]` 新增 `is_causal` 字段与解析（允许 `"sliding_window", "is_causal"`）；`weights.cpp` 把两个 selector codebook 从 `b.direct(...)` 改为 `b.parameter(...)` 以允许量化存储；`tools/convert/dflash.py` 不再强制 `is_causal=False`（true 时写入 config，`num_target_layers` 可缺省）；`official_recipes.py` 为 35B 的 `dflash2/*` 分配 Q8 codebooks 与 Q8 投影、共享 `token_embedding`/`output_head` 并让 `context_key/value` 共享 `key/value`；`qwen4.py` 接入 dflash2 companion。
- `9cff12810`：convert 测试覆盖 causal DFlash2 与 Q8 mixed recipe。
- `edee54290`（12-05，60 files +1774/−262）：在 `src/models/qwen4/{program,planning,session,work}` 与 `execution/dflash.cpp` 接入 causal attention（`attention_workspace(causal,...)` 选 `causal_sliding_window_attention*`）；QR 测试 `tests/models/qwen4/test_dflash2_real.cpp`。
- `cb6b94f05`（12-05，91 files +3429/−1226）：新增/扩展 DFlash2 所需算子与 RTX 5090 shape；其中 `src/ops/sampling/candidate_path/{entry,execute,launch,plan}.*` 增加 **Weight codebook 重载，支持 `Q8_G32_FP16 RowSplit`**（`include/ninfer/ops/candidate_selector.h:104-141`：`Both codebooks must be on the execution device, with identical qtype…`；Q8 行 256 个有符号 int8 码），这是 Q8 codebook 真正生效的算子基础。
- `9c4557a94`：Spark 上 DFlash2 h=2048 优化，不适用。

本地（DF2P pack-native + 通用派生 artifact 路线）：
- `src/ops/dflash2`（17 个文件）**上游完全没有**（`git ls-tree upstream/master -- src/ops/dflash2` 为空）：`pack_drafter.cu`、`dflash2_kernels.cu`、`pdl_host.cpp`、`strata/**`。`tools/qwen4exp/convert_gguf_to_ninfer.py:2820,2937-2952` 把 `--dflash2-pack`（DF2P v1）嵌入 `resource/dflash2/pack`；`load.cpp:143-162` 识别 `pack` 资源并设 `pack_native`；`execution/draft.cpp:160-192,1003-1160` 运行 `PackDrafter`（“the head's top-16 comes from our own `linear_topk`… pack holds its own tiled Q8_0/Q4_0 matrices”）。
- **causal 语义本地已覆盖**：`src/models/common/text_arch/config.cpp:294-353` 用 `is_causal` / `dflash_config.attention_mode` 识别 Qwen4-generation draft（`block_input_taps`；非 causal 直接拒绝）；`config.cpp:435-436` `causal_block_attention = block_input_taps`；`execution/draft.cpp:771,832` 以 `block_causal` 控制滑窗/块注意力；`c9716a21e` 新增 `src/ops/softmax_attention/sliding_window/dflash2_qwen4_block_attention.cu` 与 Qwen4 DFlash2 派生 artifact 路径。上游 `causal_sliding_window_attention` 本树不存在（`git grep` 无命中），因本地走自己的 block-attention/pack 路线。
- **16-row 块是本地扩展**：`3fb648ebf` 取消 pack 窗口钳制到 7 个 mask；`0ec13e93f` 实现真正 16 行块（anchor+15 masks，trained rows 0..7 逐位一致；k12/15 真实草稿，2K-prefill AL 7.53→8.53，70.2%/58.0%）。上游没有对应 pack 实现。
- Q8 codebook 现状：本地通用派生路径 `src/models/common/text_arch/load/dflash2.cpp:22-24` 仍是 `b.direct(...)` BF16 codebook；本地 `include/ninfer/ops/candidate_selector.h:22` 明确 `predecessor_codebook and successor_codebook BF16 [256,248320]`，**没有 Weight/Q8 重载**。因此上游 `424c733b9` 的 Q8 codebook 不能只改 loader 生效，必须连带 `cb6b94f05` 的 candidate_path Weight/Q8 算子；而本地 35B 主路线是 pack-native，pack 内自带 Q8_0/Q4_0，不需要该改动。`2ec584945` 已让 `GGML_Q8_0` 成为一等编码（服务 MTP 的 `mtp_q8_0`），与 `q8_g32_fp16` RowSplit 是不同编码。
- 结论：**causal DFlash2 与本地路线语义重叠（本地已以 pack/block-attention 实现，且更强到 16 行），上游实现不可直接移植；Q8 codebook 仅在“继续维护派生 artifact 路径”时才值得按整套（loader + candidate_path Q8 重量 + recipe）吸收，优先级低。**

### 3.4 Config/CLI 统一与 `--lm-head-draft` → `--proposal-head`

- `4126ecf40`（10-18）本身已是 merge-base 祖先；本地 `f1dd374cf`（11-07）移植了配置统一（37 files, +2675/−1213），但把 proposal 选项名保留为 `--lm-head-draft`（`schema.cpp:79`、`speculative_options.h:35-37`、`load.cpp:181`、docs/README/examples/console 全部沿用）。上游最终形态：`--proposal-head full|optimized`（`schema.cpp:64`），`full` 用 artifact 全头、`optimized` 用额外转换的 Q4 全词表头（`docs/cli.md:231-235`）；`--spec none` 时拒绝非 full head。
- 本地 bench 已分裂：`bench/models/qwen3_5/{mtp,dflash}_round_bench.cpp` 用 `--proposal-head full|optimized`，而 `bench/inference/ninfer_bench_support.cpp:353,435`、docs、examples、console preset 仍用 `--lm-head-draft`。**建议吸收重命名**：新增 `--proposal-head full|optimized`，保留 `--lm-head-draft` 作为 `optimized` 的兼容别名（或一次性切换并更新 console/docs/examples）；工作量小，风险主要在文档/脚本面。
- 不要顺带吸收的差异：本地 MTP 允许 `--draft-tokens 1..15`（MTP-7+ 支持），上游 `speculative_options.h` 限制 MTP `1..5`；本地无 `--spec-length-policy`、`--spec dspark`、`--context-capacity` 的 upstream 新语义。这些是本地有意的能力，保持本地。

### 3.5 Serve / frontend / eval / docs / model-card

- **`9ac6919c6`（12-05，可直接吸收）**：`fix(serve): accept Qwen4 reasoning_effort=off in chat_template_kwargs`。本地前端渲染层已接受 `off`（`src/models/common/text_arch/frontend/chat_template.cpp:90-96`：`'off'` 与 `none` 同义），但 serve 翻译层 `src/serve/translate.cpp:129-141` 仍调用 `parse_requested_reasoning_effort(kwargs["reasoning_effort"])`，而 `src/serve/request.h:138-148` 只接受 `none|minimal|low|medium|high|xhigh|max` → **`chat_template_kwargs: {"reasoning_effort":"off"}` 会报 invalid**。上游修复仅 2 行：`raw == "off" ? RequestedReasoningEffort::None : parse_requested_reasoning_effort(raw)`，并加 `tests/test_openai_schema.cpp` 的 kwargs/冲突/顶层严格检查用例。建议照搬（顶层 `reasoning_effort` 仍应拒绝 `off`）。
- `85a856487`（12-04，29 files +1832/−185）：`feat(qwen4): decouple Qwen4 chat/reasoning/tool frontend protocol and template`，新增 `tools/chat_templates/qwen4.jinja`（216 行，带 `ninfer_control_segment`/`ninfer_data_segment` 原生编码）、`tests/models/common/qwen/test_qwen4_frontend.cpp`、tokenizer/tool parser 适配。本地已有 `src/models/qwen4_35b/frontend/chat_template.jinja`（220 行，来自 GGUF `tokenizer.chat_template`，作为字节对拍参考）与 `src/models/common/text_arch/frontend`，且本地 `518e3a9c6` 做了“六个 inline tag 非 special”的解码适配。**部分重叠**：若要在 4090 上开放 Qwen4 原生 tools/推理协议，建议对照移植 `qwen4.jinja` + Qwen4 frontend 测试；否则暂缓，避免与本地字节对拍模板冲突。
- `0cb166e40`（12-05，14 files +333/−48）：35B 配置示例、用户指南、架构参考与 **`eval/configs/qwen4_35b_a3b.yaml`**（182 行；含 `gpqa_quick`、`text_full`、`long_context`、vision 套件与完整启动参数注释）。`85ccbb835` 调整该 YAML：`text_full` 增加 `--thinking-budget 131072`、`max_tokens 131072→163840`；`long_context` 改 `--memory-headroom 256MiB`、`--spec none`。
- `8c115d92d`（12-06）：上游 35B model card + `evaluation.json`（GPQA-Diamond 87.12、AIME 2026 94.44、AIME 2025 96.67 等，针对 NVFP4/FP8 RTX 5090 产物）。`22fefbb37`/`218171ca0` 是 RTX 5090/Spark 性能页与图表；`c64a4600f`/`7475be956` 是 5090/Spark 示例配置。**这些数字与产物不可与本地 GGUF/4090 产物混用**；本地已有自己的 `model-cards/Qwen4-35B-A3B-NInfer/README.md`（GGUF、DF2P、MTP acceptance/PPL 数据），不要覆盖。
- 可吸收的文档类：`eval/configs/qwen4_35b_a3b.yaml`（按本地 flag 改写：`--lm-head-draft`→新 `--proposal-head`、去 NVFP4/`--ple-placement` 等不适用项，保留数据集/重复次数/采样参数与长上下文/vision 套件）；`docs/maintainer/qwen4_exp-model.md` 的 35B 架构章节可作参考；`docs/cli.md` 的 `--proposal-head` 说明在 3.4 改名时同步。性能页/NVFP4 配方/`model-cards` 不适用。

### 3.6 引擎 / 上下文 / 其他横切小项

| 上游提交 | 内容 | 本地现状 | 判断 |
|---|---|---|---|
| `508943439`（12-05，2 files） | `reserve_resident_unit`：非 turn owner 的 resident unit 可用 `ReclaimPurpose::OptionalWrite` 回收冷缓存，仅 owner 可抢占/撤销 paused snapshot | 本地 `engine_core.h:3460-3464` 仍是旧规则：“Only the turn owner may change capacity ownership under pressure”；但本地已有 `ReclaimPurpose::OptionalWrite`/`ReclaimRights`（`context_cache/types.h:16-19`、`resource_manager.h:1099` `begin_reclaim(..., rights)`） | **可评估移植**（不能 cherry-pick；需改 `engine_core.h` 的 `reserve_resident_units` 循环，权限区分 + 回归测试）；仅多请求/高压场景有感，中风险 |
| `cbe31803a`、`2e8058461`（12-05，33/34 files） | 上下文 reclaim/restore/pause/恢复评估去二次方、调度重叠 | 本地 `context_cache` 结构不同：上游有 `reclaim_selection.h`/`recovery_cost.h`/`capture_policy`/`placement_policy`，本地是 `joint_planning.h`/`prefix_checkpoint`/`prefix_index`（V10 线，`fb5637615`） | **不适用**（不同实现，需重写） |
| `896d268fd` + `a235e5baa`（12-04） | capacity 估算里 pack shared blocks（+ WSL2 headroom 上调后又被 revert） | 本地 `src/runtime/engine/context_capacity.cpp` 与上游 449 行级差异（V10-01 三账本），本地无 `shared_physical_memory`/slab/packed 逻辑；headroom 行为本地另有 `393981df7`/`02bfe1aef` | **不适用/低优先级**（headroom 部分已回退；slab 打包需按本地容量模型重写） |
| `ebdc67e58`（11-17，83 files +3038/−2320） | 共享 retained prefix、跨请求 prefix 存储与 ledger | 本地有自己的 prefix checkpoint/index 与 KV/LMCache 线；`handoff-console-kv-2026-11-20.md` 等 | **不适用**（冲突大） |
| `22c225b60`（11-29） | 禁止 `cudaGraphNodeTypeMemset` 进入可切换 section（NVRM Xid 31），linear_topk merge 去 memset | 本地 `src/core/decode_graph.cpp` 仅有节点统计（memset/kernel/memcpy），无 `DecodeGraphSection`/`DecodeGraphSuite`（上游 Nov 23 重构引入） | **不适用**（本地无对应结构；若未来移植 DecodeGraphSuite 再带上） |
| `afeab9fc9`（11-29，75 files +1785/−8488） | 统一 vocabulary sampling/acceptance/argmax 两段式契约，删旧算子 | 本地有自研 MTP top-16/拒采样、min_p、采样参数扫描等 | **不适用/高风险**（大改引擎采样，收益不明） |
| `69a97660f`（12-04） | `gated_fp8` → 泛化 `gated_rmsnorm_linear` | 本树 grep 无 `gated_fp8`/`gated_rmsnorm_linear` | **不适用**（NVFP4/FP8 新路线） |
| `896d268fd` 的 `resources.h` 共享物理内存字段 | 上游多 rank/共享内存 | 本地 `resources.h` 与上游 249 行差异 | 不适用 |

## 4. 本地独有改动（上游没有，需保留）

> 2511 个本地提交中大量是实验/ledger/性能记录；下表为主题与代表提交（非穷尽）。本地 `src/models/qwen3_8_flash`（11 文件）+ `src/models/common/text_arch`（相对上游 176 个变更文件）+ `src/models/qwen4_35b`（6 文件）是上游 `src/models/qwen4`（123 文件）的等价但重构后的家族引擎。

| 主题 | 代表提交/文件 | 说明 |
|---|---|---|
| Qwen4-35B 4090 GGUF→NInfer 转换 | `f7a5e1f2d`（独立 GGUF→v3 packer）、`a03f0837c`（注册 12 种 GGML 格式）、`ab2900a0d`、`f5130eba6`、`fc383f15e`、`d5fa1caff`、`40a3ae6d3`、`aeb423258`、`df7fedb7b`、`65ff58cd0`、`c9959c8a3`、`f5d7d0c41`、`ad5574c5c`、`479e09e52`、`76d9f2063`、`7cd43178a`、`270e43a3b`、`518e3a9c6`、`150aefc36`、`88ef64531`、`c9d2dc776`、`78ac45e2f`；post-merge `976561378`（原生 groupwise 专家编码）、`d443eeefb`、`627a91f60`、`064a6aa8c`（原生 q4 专家）、`656c56ad5`（q6 down）、`2ec584945`（GGML Q8_0 一等编码 + MTP q8_g32）、`af0a281a6`（text+mtp+dflash2+vision 单产物） | `tools/qwen4exp/convert_gguf_to_ninfer.py` 3136 行、`gguf_qwen4exp.py`、`gguf_dflash.py`、`repack_dflash2_component.py`、`tools/qwen4exp/fix_mtp_qgate_rows.py`；上游无 GGUF packer（上游是 safetensors/NVFP4/FP8 转换器 `tools/convert/qwen4.py`） |
| q\|gate 修复 + MTP norm 约定 | `0856db4e0`（attn_q 是 head-interleaved q\|gate，MTP acceptance 6.4%→39.5%，PPL 14.09→1.18）、`a4c0ae937`（text fused q\|gate 同样 interleave，q4native 14.05→1.18）、`c9716a21e`（Qwen4-35B MTP raw norm 约定；`load/mtp.cpp:66-74` `norm_unit_offset`） | 上游 35B 转换器不处理 GGUF 的行交错；本地修复不可丢 |
| DFlash2（本地多路线） | 本地线：`581d08f7f`、`e3d22869a`、`854db04aa`、`d5bad9a6d`、`56a414588`；Qwen4 派生：`c9716a21e`（+`dflash2_qwen4_block_attention.cu`、`repack_dflash2_component.py`）；pack-native：`f86f216e6`、`3fb648ebf`、`0ec13e93f`；`src/ops/dflash2/**`（17 文件，上游无） | DF2P pack 嵌入 `resource/dflash2/pack`；16 行块（anchor+15 masks）；`NINFER_DFLASH2_PACK_PROBE`、`NINFER_DFLASH2_BLOCK_LEGACY` 等诊断开关 |
| Vision 扩展 | `3c4afa923`（从 mmproj 读 tower）、`7da1c0053`、`04a7723d0`、`ecdbac93e`；`9496960ae`（接受 Qwen4 vision config；无 mmproj 时 text-only 警告）；`1a22f8bf5`（把 vision tower 展开为真实张量，重转两条产物，重录 SHA/gate/curve/smoke） | `text_arch/config.cpp:262-270` 接受 `qwen3_8_flash_vision`/`qwen4_vision`/`qwen4_exp_vision`；本地 35B 产物的 vision 与上游 NVFP4 产物不同源 |
| Host tier / 内存 guard / auto-trim | 本地线：`48f67f2a0`、`8cb8d67d5`、`88eccd0d5`、`9ff88f81a`、`84ba43575`、`96b6a2126`、`5288071a0`、`2f363d556`、`7f48529d6`、`431fb1771`、`c1903969e`、`23ce8b9b9`；post：`62b954a04`、`6775f0396`、`a533c5af9`、`1508e32b5`、`428a5a1d2`、`818d1362d`（auto-trim 到 pin 预算，WSL/LMCache 跑着也能起）、`7da766b16` | 本地 host expert tier 与 auto-trim 是 4090 低显存核心能力；上游没有同类“auto-trim” |
| KV / LMCache / SSD 三层 | 本地线：`4d275e640`（file tier）、`41462680b`、`171c9f3e3`、`83f126ce7`、`7d5d4291b`、`ff5137028`（PLE 模型拒绝第三层而非失败）；LMCache：`39f11c46f`、`57b8bc398`、`3e2529e3e`、`ef4c7871e`、`9e053bc50`、`95e07c79c`；console/handoff：`98cd3fc3e`、`docs/lmcache*.md`、`docs/handoff-console-kv-2026-11-20.md` | 与上游 context cache 重构不同线；保留 |
| Console / 启动 / Release | `4b1f3029c`（额外选项列表）、`98cd3fc3e`（WSL LMCache bridge 随 release）、`546f5d7fc`（ninfer-serve.exe 路径解析/q4native 分目录）、`8b7f1c577`（loop 开关）、`13d2dea26`（`package_qwen4_a3b.ps1`）、`40a4ee075`、`638fe7cb2`、`7da766b16`、`baf26d77c`、`d02353163`；`tools/console` 7 files 相对上游 | 上游无 web console/`R:\infer-release` 打包线 |
| MTP port / TF probe | 本地线：`9b8cb83f4`（`--mtp-gguf`）、`a90549352`（四流 MTP draft head）、`647834d18`、`80cbd0860`、`71667fa73`、`0c478775f`、`366383b38`；post：`c729aa0eb`、`3f369861e`、`af0a281a6`、`2ec584945`、`c9716a21e`、`f86f216e6`（`NINFER_MTP_DRAFT_PROBE`：`program/speculative/mtp.cpp:20`） | 本地 MTP 走 `text_arch` 共享执行，非上游 `qwen4/execution/mtp.cpp` |
| 投机时关 graph / 组件守卫 | `a52153946`（投机解码时禁用 graph capture；重建 q4native 带 MTP+DFlash2+vision）、`bf26ec8d3`（按 artifact 组件解析 `--spec`/`--vision`，缺组件则降级并提示）、`a84a84a4e`（无 `text.proposal` 时丢 `--lm-head-draft`）、`9496960ae`（`--vision` 解析） | 与 artfact 组件/控制台联动，上游没有 |
| 其他本地大项 | `src/models/common/text_arch` 共享家族引擎重构（`f68f8e5e0`、`eefccd9ab`、`3e1f056b7`、`150aefc36`、`270e43a3b`、`2ec584945`）；Strata pack 代码 `src/ops/dflash2/strata/**`；loop/LoRA/dual-coda T=2（`50d66cac3`、`933e6b936`、`ee9f26fba`、`8b7f1c577` 等 12-13/14）；prefill kernel 实验（`69664c326`、`9de6194da`、`fd5ebde32`、`aab3403fe` 等）；Qwen4-35B 审计/计划文档 `docs/maintainer/qwen4-35b-*`、`qwen4exp-*` | 上游对应的是 `src/models/qwen4` 的 NVFP4/FP8 执行线与 packed-prefill 重构，不兼容 |

## 5. 文件级分叉量化与结构差异

| 指标 | 数值 |
|---|---|
| merge-base → upstream | 1728 files, +170,451 / −39,957 |
| merge-base → local | 4298 files, +400,747 / −338,697 |
| upstream ↔ local | 4789 files, +407,406 / −475,850 |
| `src/models/qwen4`（上游新增，本地无） | 123 files（`execution/{text,ffn,gdn,qsa,hc,ple,mtp,dflash}.cpp`、`program/`、`session/`、`state/`、`parallel/`、`load/`、`ple/`） |
| 本地 `src/models/qwen3_8_flash` + `src/models/common/text_arch` | 11 + 40+ files（`text_arch` 相对上游 176 个文件有差异） |
| `tools/convert` | 39 files 差异；本地另有 `tools/qwen4exp` 5 files（3136 行 packer 等，上游无） |
| `src/ops/dflash2` | 17 files（**本地独有**，上游无此目录） |
| `tools/console` | 7 files（本地独有） |
| `docs` / `examples` | 126 / 32 files 差异 |
| 模型目录 | 上游：`qwen4`、`qwen3_5`、`glm5next`、`inkling2` + `common/{context,dflash,frontend,graph,moe,qwen,speculative,vision}`；本地：`qwen4_35b`（6 文件，几何/模板/文档）、`qwen3_8_flash`（11 文件）、`common/text_arch`（统一家族引擎）+ `src/ops/dflash2/strata` pack 代码 |

结构差异：
1. **模型/产物线不同**：上游 `qwen4` 是 NVFP4/FP8 + Q8/FP8 投影 + Host NF4 PLE 的 Blackwell 线（`Qwen4MoeForCausalLM`/`Qwen4ExpForCausalLM` 兼容）；本地是“原始 GGML 编码字节保留 + 原生 q4 专家 + q4native 双产物”的 4090 线（`Qwen4ExpForCausalLM`，`text+vision+mtp+dflash2` 单/双 part 产物）。
2. **执行架构不同**：上游按家族分目录（qwen4/qwen3_5/glm5next/inkling2 各自 execution/program/session + `common/{context,dflash,speculative,...}`）；本地把共享文本架构收敛到 `models/common/text_arch`（execution/program/load/frontend/state/ple），`qwen4_35b` 只保留几何/前端参考。
3. **DFlash2 不同**：上游参数式 `common/dflash` + `qwen4/execution/dflash.cpp` + `causal_sliding_window_attention` + `candidate_selector` Weight/Q8；本地 DF2P pack-native（`src/ops/dflash2`，pack 内置 Q8_0/Q4_0）+ 独立 `dflash2_qwen4_block_attention.cu` + 16 行块。
4. **MTP 不同**：上游 `qwen4/execution/mtp.cpp`（`true` 单位偏置）；本地 `text_arch/execution/text.cpp` 的 `mtp_hc_stem`（pooled/global 默认 + `NINFER_MTP_HNORM_STREAM` A/B）+ `norm_unit_offset`（Qwen4-35B raw gamma）+ `NINFER_MTP_DRAFT_PROBE`。
5. **Context/KV 不同**：上游 `context_cache/{reclaim_selection,recovery_cost,capture_policy,placement_policy}.h` 与 packed-prefill/DecodeGraphSuite；本地 V10 三账本/`joint_planning`/`prefix_checkpoint` + host tier/SSD/LMCache 三层 + console。

## 6. 吸收清单（按优先级）

| 优先级 | 项 | 上游提交 | 对 4090/GGUF/sm_89 的适用性 | 工作量/风险 | 建议 |
|---|---|---|---|---|---|
| P0 | serve 的 `chat_template_kwargs.reasoning_effort="off"` → None | `9ac6919c6` | **直接适用**；本地前端 `chat_template.cpp:90-96` 已接受 off，仅 `translate.cpp:129-141` 漏了特判 | 2 行 + 测试；低 | **立即吸收**；顶层 OpenAI `reasoning_effort` 保持严格词表 |
| P0 | CLI 对齐 `--proposal-head full\|optimized`（保留 `--lm-head-draft` 兼容别名） | `4126ecf40`（merge-base 前，本地 `f1dd374cf` 保留旧名）；`2507d770a` 语义 | **适用**；本地 `schema.cpp:79` 旧名、bench/docs/examples/console 已混用 | 小-中；低-中（脚本/console 需同步） | 吸收；先加别名再改文档/console；与 P1 proposal 配套 |
| P0 | 35B eval 配置与调参（GPQA/AIME/vision/long_context 套件；thinking budget 131072、max_tokens 163840、long_context `--spec none`/256MiB） | `0cb166e40`、`85ccbb835`、`8c115d92d`（评测协议） | **可适配**；需按本地 flag/产物改写（去 NVFP4/`--ple-placement`，`--lm-head-draft`→新 flag） | 小；低 | 吸收并本地化；上游模型卡/性能页（NVFP4/5090/Spark）**只作参考，不覆盖本地 GGUF/4090 model-card** |
| P1 | 转换器 full-vocab proposal 支持：`proposal.py` `rows=None`/`domain=full`/无 token_ids + `grouped_mse` + `A16Only`；GGUF packer 生成 `text.proposal`（Q4 全词表） | `2507d770a`、`fd2710a48`、`424c733b9`、`2519b6fdc` | **引擎已支持 full domain**（`schema.cpp:283-295`、`load/text.cpp:255-277`）；当前本地 `--proposal` 对 `proposal_domain="full"` 有静态缺口；GGUF 侧需新写 Q4 proposal 生成 | 中；中（涉及 row_split 契约/量化；未运行验证） | **建议做**，作为独立小项目；先补 `proposal.py` + 单测（full/索引两种），再评估 GGUF Q4 头收益 |
| P1 | 非 owner resident unit 回收冷缓存（`OptionalWrite`） | `508943439` | 本地 `engine_core.h:3460-3464` 仍为旧限制；本地已有 `ReclaimPurpose::OptionalWrite`/`begin_reclaim(rights)` 基础 | 中；中（引擎调度，需 A/B 与并发回归） | 可评估移植；仅多请求高压场景有感，不阻塞主线的可延后 |
| P1 | MTP global RMSNorm 对齐确认（非代码） | `7525a87e2` | **已等价**：本地 `text.cpp:806-823` 默认 pooled/global，stream 形式更差（0.042 vs 0.064） | 无/极低 | 不吸收；可补一个 parity 回归测试；保留本地 `norm_unit_offset=false` |
| P2 | Qwen4 原生 frontend/template 解耦（`tools/chat_templates/qwen4.jinja`、前端/tool 协议测试） | `85a856487` | **部分重叠**：本地已有 GGUF 字节对拍模板与 `off` 白名单；若要在 4090 开放原生 tools/推理协议再评估 | 中；中 | 暂缓；先走 P0 的 serve 开关修复 |
| P2 | 派生 DFlash2 的 Q8 codebook（loader `b.parameter` + `candidate_selector` Weight/Q8） | `424c733b9` + `cb6b94f05`（candidate_path）+ `9cff12810` | 仅影响派生 artifact 路径；本地 35B 是 pack-native（pack 自带 Q8_0/Q4_0）；本地 candidate_selector 目前 BF16-only | 中-大；中 | 暂缓；若未来放弃 pack/需要缩小派生产物，按整套移植 |
| P2 | 架构/文档参考：`docs/maintainer/qwen4_exp-model.md`（35B 章节）、`docs/weight-conversion.md` 的 HF/NVFP4 转换说明 | `0cb166e40`、`8c115d92d`、`22fefbb37` | 架构与评测协议可参考；NVFP4/5090 命令不适用 | 小；低 | 选择性摘录到本地 docs，不整文件覆盖 |
| — | `1207 MTP weights`（基座 revision `e45bb952`） | `dc60e8e94` | **不适用**：只改上游 NVFP4 产物 manifest/hash；本地 GGUF+Q8_0 sidecar 来源不同 | — | 不追；如将来换基座再重导 GGUF/sidecar |
| — | `--spec-length-policy`/`dspark`/`--context-capacity` 新语义、MTP 1..5 限制 | 上游 config/spec 线 | 与本地 MTP-7+（1..15）、自研投机/上下文能力冲突 | — | 不吸收，保留本地能力 |

**明确不适用（Blackwell/Spark/NVFP4/GB10/Inkling2/packed-prefill 重构）**：
- RTX 5090/Spark NVFP4/FP8 算子与性能：`14a12935c`、`9c4557a94`、`9e10e0025`、`05d226818`、`28558906d`、`b2d599ad8`、`2c1db3b31`、`239460869`、`532b73aa3`、`e40e4055d`、`47230d439`、`7131dd978`、`e1890d2b9`、`84fef0b26`、`cfd123cfd`、`d1d013a83`、`70e5b7185`、`dad8b96ce`、`ede286932` 等；Qwen4 RTX 5090 ops：`2cfc0d1fb`、`08dfdf1b7`、`6d1c9fa70`、`ee2044983`、`e66c49a1c`、`49dab0678`、`53cf4f616`、`b6d18d472`、`f7afbbb3d`、`a9cebd3b3`、`5e1838029`、`8c7f058ac`、`e4671ba37`、`2d1eba3c6`、`7596432bc`、`65676ce0d`、`1de1376c2`、`2cfc...` 等。
- `fd2710a48` 的 3D NVFP4 bank 与 `qwen4_35b_a3b` NVFP4/AllowA4 配方（但 `--proposal` 守卫与 proposal 语义可参考）。
- Inkling-2/DSpark/GLM5Next 整条线（约 54 提交）；`GatedResidual/softcap/Markov` 等 5090 算子。
- packed 多请求 prefill / ContextBucket / DecodeGraphSuite / varlen / 动态投机自适应（约 58 提交）；`2fa1f0927`（qwen4_exp→qwen4 重命名）。
- 引擎重构：`ebdc67e58`、`cbe31803a`、`2e8058461`、`22c225b60`、`afeab9fc9`、`896d268fd`/`a235e5baa`、`69a97660f`；`7475be956`（5090 示例默认 DFlash2）、`613fcccf9`（5090-only 测试门控）、`8490d7bf8`、`716484630`、`292799190`、`849...`、`5a645cf69`。
- 性能页/Spark 文档：`22fefbb37`、`218171ca0`、`c64a4600f`、`8c115d92d` 的 5090/Spark 数值与图表；不适用于 4090 报告。

## 7. 不确定性与后续验证建议

- `proposal.py`/`--proposal` 的缺口由静态代码推断（未实际运行 converter）；吸收前先跑 `tests/convert/test_proposal.py` 并补 `rows=None`/`domain=full` 用例，再验证 GGUF 侧 proposal 产物能否被 `ninfer-bench --proposal-head optimized` 加载。
- `508943439` 是上游 `engine_schedule.inl` 的改动，本地对应逻辑在 `engine_core.h` 的 `reserve_resident_units`（结构已不同）；需手工移植并用并发/压力回归验证，不能直接 cherry-pick。
- `cb6b94f05` 的 Q8 candidate_path 与本地 `candidate_selector`（`src/ops/candidate_selector/bf16/**`）差异较大；若只想要 Q8 codebook 大小收益，建议先测 pack-native 路线是否已有足够收益再决定。
- 上游 model-card 的 GPQA/AIME 数值来自 NVFP4/FP8 5090 产物与不同量化，不能直接作为 4090 GGUF 产物的质量基线；本地 `eval/configs/qwen3_8_flash_next.yaml` 与 `model-cards/Qwen4-35B-A3B-NInfer/README.md` 的 PPL/acceptance 才是本地基线。
- 本轮只读 git 分析；未修改源码、未跑 GPU/bench、未 commit/push。报告文件：`H:\TeleAgentWorks\repo\.temp\upstream-compare\REPORT.md`。
