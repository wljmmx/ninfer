# Qwen4 prefill 死工作裁剪逐项评估（task-26：0071 / 0073 / 0077）

- 任务：评估 Strata chunk-1 的 `0071 513c633fe`、`0073 f69cf77d2`、`0077 954c9f07b`，把
  `STRATA_PF_PRUNE_L39`、`STRATA_PF_SKIP_DEAD_R16_UNPACK`、`STRATA_PF_ASYNC_PLE`、
  `STRATA_PF_GDN_L2_ORDER`、`STRATA_SELECT_F16_DYN_STRIDE` 映射到 ninfer 自己的 prefill /
  attention / GDN / 末层 tap / DFlash2 tap 实现。
- ninfer：`H:\TeleAgentWorks\ninfer-4090-port\ninfer`，HEAD `a91bb9083`。当前工作树有并行任务未提交改动
  （`draft.cpp`、`qsa_layer.cpp`、QSA stream prepare 等），**本文所有 ninfer 行号均以 HEAD `a91bb9083` 为准**。
- Strata：`H:\TeleAgentWorks\.temp\strata-official`，tag `v0.2.47`（`03bfd7fa6`），基线 `715c2c3b1`。
  行号以 `git show v0.2.47:<path>` 为准。
- 本任务只读评估：未改任何现有源码/构建/发布文件，未构建、未跑 GPU、未提交；只新增本文件。
- 参考口径：0-ULP 指对 ninfer 可观测结果（logits、采样 token、KV/GDN/PLE state、checkpoint hidden）
  逐位不变；不是指 Strata 的原始测量可直接搬用。

## 结论摘要

| 候选 | Strata 语义（v0.2.47） | ninfer 对应物 | 可移植性 / 数值 | 新 kernel | 估算 | 优先级 |
|---|---|---|---|---|---:|---:|
| `STRATA_PF_PRUNE_L39` | 末层 QSA 在 K/V 与 indexer key 已 append、但 chunk 的 hidden 行无消费者时，跳过 Q/indexer-q 投影、Q 归一化/RoPE、选块、attention、输出投影、整个 MoE 半层 | **部分对应**：末层（layer 39）是 QSA（Qwen4-35B：QSA 层 3/7/…/39）；hidden 只在 final chunk、`tail_hidden`、MTP、checkpoint hidden、tap 或评分出口被消费。中间普通 chunk 的末层 hidden 确实是死工作，但 `tail_hidden` 每个 chunk 都会被写（见 §2.1） | 可安全移植，**不是 drop-in**；门控正确时对可观测结果 0-ULP（K/V/index/tail state 由同一 prepare 写；最终 chunk 与 checkpoint/tap chunk 仍走完整路径） | Phase 1 **不需要**；Phase 2 可选 KV-only 投影/纯 state prepare 新 kernel | Phase 1 约 1.5–3 人日（~200–250 LOC + 测试/门禁）；Phase 2 约 3–5 人日 | **P1（唯一建议排期）** |
| `STRATA_PF_SKIP_DEAD_R16_UNPACK` | 跳过 Strata 自有 packed R16/Rb16 residual 在 chunk 末尾到 FP32 `m.R` 的 unpack | **无对应物**：ninfer HC residual 直接是 BF16 四流（`hc_.residual`），没有 R16/Rb16 buffer、也没有 chunk 末 R16→F32 转换；`final_hidden` 是真实的 final correction fold，不是 dead unpack | N/A（Strata prefill 内部表示专属） | 否 | 0 | 不排期 |
| `STRATA_PF_ASYNC_PLE` | 把 FP32 PLE 表的 `T*N*4` H2D 放到 `m.ple_copy` 流，layer 0 后发、layer 1 前用 event 等 | **数据面不同**：ninfer PLE 是 n-gram hash 查 IQ4_NL 表（仅 block 1），主成本是 host gather；`defer_ready` 已把 gather 和 upload 放到 layer 0 后面（延迟窗口），H2D 本身很小且在 compute stream 上按 event 排序 | 不能按 Strata 形态移植；强行侧流化收益很小且会牺牲已有 gather overlap | 否（若做也是调度改造，不是本候选） | 评估 0；原生改造 0.5–1 人日但收益未证 | P3 / 不建议 |
| `STRATA_PF_GDN_L2_ORDER` | 先跑 `ssm_alpha/ssm_beta/gdn_gates`，再跑 `attn_qkv/attn_gate`，让控制投影读到仍热的 `mixed_bf` | **已覆盖**：ninfer GDN 先跑控制投影（HC 走 `gdn_control_proj`，非 HC 走 `gdn_norm_control`），再跑融合的 `gdn_input_proj`（qkv + z gate 一次 Op） | 目标顺序已是默认；无可重排之处 | 否 | 0 | 已完成（无需改） |
| `STRATA_SELECT_F16_DYN_STRIDE` | Strata QSA 两遍 TF32 selector 的分数行 stride 从 `m.max_blocks` 收紧到 `align_up_32(tp_nbid+1)`，并把 two-pass 门槛降到 1024 块 | **仅 Strata KQP 两遍 selector 专属**：ninfer indexer 是 BF16 16-bit MMA 打分 + FP32 分数 + `uint64` 精确全序 radix 选块；分数 buffer 的 stride 本来就是 `align_up_64(visible_blocks)`，prefill 的 visible 是当前前缀（不是容量上限），无 `max_blocks` 过 stride / `tp_min` | N/A；0-ULP 的 FP16 分数列是另一个需要质量门禁的原生改造（先前评审 §2.1 已判低优先） | 否 | 0 | 不排期 |
| `0073` 其余 spec 控制器项 / `0077 STRATA_DF2_NPREFIX4` | raw-suffix guard、Dinkelbach、SpecCtrlV2、MID_SPLICE；Blackwell `bw_chain` 的 DFlash2 B2/B3 4-token overlap prefix | ninfer 无 Strata suffix drafter、无 `bw_chain` 链式 DFlash2；ninfer 是自有 MTP/DFlash2 pack-native 路径 | N/A（非 prefill） | — | 0 | 不排期 |

**一句话**：这组候选里只有 `PRUNE_L39` 有真实可移植价值，而且收益来自“中间 chunk 的末层 QSA + 末层 MoE 死工作”，不是 Strata 的 35.7 ms
绝对值；其余四项要么 ninfer 没有等价缓冲/数据面（R16、ASYNC_PLE、dyn-stride），要么目标顺序已经默认成立
（GDN_L2_ORDER）。此外映射过程中发现一个 ninfer 原生的同类死工作：DFlash2 sink 打开时，
`hc_tap_publish` 对所有 40 层都做低秩 HC fold，但只有 5 个 tap 层的结果被读取（§2.7，P2）。

---

## 1. Strata 三个提交到底改了什么

### 1.1 `0071 513c633fe`

`engine/src/prefill/prefill.cpp`（v0.2.47 行号）：

| 项 | 位置 | 行为 |
|---|---|---|
| `STRATA_PF_PRUNE_L39` | `:1163`（开关）、`:5813-5872`（决策与日志） | 当末层是 QSA（`prune_layer = n_layers - 1`）、非 loop / 非 KVA / 无 `on_routes` / 无诊断 dump，且 chunk 之后 `m.R` 无消费者时，允许裁剪末层后置工作。`r_consumer_after_chunk`（`:5814-5824`）覆盖 next pipeline stage、dump、`on_chunk` 的 TerminalRead 情况。`prune_all = (ignored == T && bound && bound->prune) \|\| prune_l39_active`（`:5872`）。 |
| 裁剪点 | `:7499`（Q 投影）、`:7505`（indexer q 投影）、`:7579-7594`（Q/indexer-q 的 norm+RoPE） | 不计算 query 侧。 |
| 保留项 | `:7489-7496`（K/V 投影）、`:7504`（indexer k 投影）、`:7507-7513`（K norm+RoPE）、`:7569-7572`（KV append）、`:7609-7611`（indexer key append） | KV 与 indexer state 仍完整落盘。 |
| 提前结束 | `:7629-7641` | 记录 `terminal_prune`，调用 `kv_prefetch_after`，归还 expert stream 条目，`break` 出层循环；`:6323` 跳过该层 MoE 专家传输。因此选块、attention、输出投影、MoE 半层全部不跑。 |
| `STRATA_PF_SKIP_DEAD_R16_UNPACK` | `:1172`、`:11172-11195` | 当 `r_consumer_after_chunk == false` 时跳过 chunk 末 `R16 → F32 m.R` / `Rb16 → F32` 的 D2D + 转换（`:11179-11181`、`:11193`）。 |
| `STRATA_PF_ASYNC_PLE` | `:1199`、`:3394-3400`（流/事件创建）、`:3869-3870`、`:4949`（禁用 PLE alias 并计费）、`:6046-6087`（`cudaMemcpyAsync` 到 `m.ple_emb`、`cudaEventRecord(m.ple_copied)`、compute stream `cudaStreamWaitEvent`） | 把 `T*N*4` 的 FP32 PLE H2D 挪到 `m.ple_copy` 流；要求 `m.ple_emb != m.bo`（不能 alias）。 |
| `STRATA_PF_GDN_L2_ORDER` | `:1189-1196`、`:7273-7296`（抽出 `run_gdn_qkvz` / `run_gdn_ab_gates`）、`:7356-7363` | GDN 层先跑 alpha/beta/gates，再跑 qkv/gate；数学独立、0-ULP。 |
| `STRATA_SELECT_F16_DYN_STRIDE` | `:1181`、`:7672-7715`（`score_stride = align_up_32(tp_nbid+1)`、默认 `tp_min = 1024`、传入 `prepare_selector` / `qsa_two_pass_keys`）、`:7786-7872`（各 score/topk/check kernel 的 stride 实参） | 只服务 Strata 的 QSA 两遍 TF32 selector 分数缓冲布局。 |
| 附带修复 | `:6775,6797` 等（`m.gemm.invalidate_x_cache()` 于 PLE 子批次） | 防 Strata gemm x-cache 跨 `m.region` 同地址复用；ninfer 没有跨调用 x-cache（全仓无 `x_cache`/`invalidate_x_cache`），N/A。 |
| `terminal.hpp` | `v0.2.47:18-23` | 新增 `TerminalRead::for_owner` / `ignored_rows`；L39 只读 `bound->ignored_rows`，不改变消费者绑定语义。 |

Strata 实测（commit message / `0077` message）：RTX 5090、sm_120a、`--max-context 262144 --kv int8`、32K：
`STRATA_PF_PRUNE_L39=1 + STRATA_PF_SKIP_DEAD_R16_UNPACK=1` 从 984.73 → 949.03 ms（-35.70 ms，34499.4 tok/s）。
该数字同时包含 R16 unpack 的节省，不能直接当作 L39 单独的预估值。

### 1.2 `0073 f69cf77d2`

与 prefill 相关的是 serve 入口的 L39 TerminalRead 接线（`engine/src/program/generate.cpp` 的
`prune_l39_on` / `single` 改造，diff hunk `@@ -30915`；在 v0.2.47 最终形态为 `:33150-33177`）：

- `single` 在 DFlash2 且 `prune_l39_on && !use_mtp` 时也允许成立；
- `term_prune_on = prune_l39_on || STRATA_PF_TERMINAL_PRUNE`；
- `TerminalRead consumer(&sp, first, term_prune_on)` 把“哪些行真的被 serve 读取”传给 prefill。

其余改动（`STRATA_SFX_RAW_GUARD`、`STRATA_SPEC_DINKELBACH`、`STRATA_SPEC_CTRL_V2`、`STRATA_SPEC_MID_SPLICE`、
suffix drafter/controller）属于 Strata suffix draft 体系。ninfer 没有 suffix drafter，其 MTP/DFlash2 控制器是
自有的（`src/models/common/text_arch/program/speculative/`、`execution/draft.cpp`），本任务不评估；映射上
属 N/A，不应与 prefill 候选混做。

### 1.3 `0077 954c9f07b`

- **serve 解锁**：`generate.cpp:33154-33177` 把 L39 从“需同时满足 prompt_cache=0 等单发条件”放宽为
  `prune_l39_serve = prune_l39_on && !use_mtp && !multi_gpu`，并令 `first = r`；注释给出的依据是
  “DFlash2 的 tap 在 layer 39 QSA 投影之前（BlockInput），prompt-cache checkpoint 只复制 KV/GDN/PLE，
  `sp.on_chunk` 在 `!use_mtp` 下不读 `R_rows`”。也就是 **Strata serve 在无 MTP 时 prefill 不返回末行 hidden /
  logits**，首 token 由后续 decode 步产生——这与 ninfer 的 prefill 采样模型不同（见 §2.1）。
- **`STRATA_DF2_NPREFIX4=1`**：DFlash2 Block-2/Block-3 链（Blackwell `bw_chain`）的 4-token overlap prefix
  （`rope_off=3`），同时关闭 fused B2+B3。属 draft 侧 Blackwell 路径；ninfer 无 `bw_chain`/`draft_block_overlap`
  （全仓 grep 无匹配），且不是 prefill；N/A。

---

## 2. ninfer 逐项映射

### 2.1 `STRATA_PF_PRUNE_L39` → ninfer 末层 QSA / 末层 MoE 死工作

#### 2.1.1 ninfer 的末层结构与真实消费者

Qwen4-35B 是 40 层、30 GDN + 10 `indexed_attention`（QSA），QSA 在模型层 3/7/…/39
（`model-cards/Qwen4-35B-A3B-NInfer/README.md:25-26,53,61`；`docs/maintainer/qwen4-qsa-sparse-gqa-occupancy-redesign.md:2931`），
所以 **末层 layer 39 正是 QSA**，与 Strata 的 `is_qsa_layer(g, n_layers-1)` 对应。

ninfer `qsa_mix`（HEAD 行号，`src/models/qwen3_8_flash/execution/qsa_layer.cpp`）的顺序：

1. `attention_projection(h, p, q, gate, k, v)`（`:280-289`）：单父权重 `Q8_G32_FP16 RowSplit [9216,2048]`，
   q/gate/k/v 行数 `[4096,512,4096,512]`，一次 Op 写出四份输出
   （`include/ninfer/ops/attn_input_proj.h:55-61`；`execution/attention.cpp:52-70`）。**当前没有 KV-only 入口**。
2. `project(h, indexer.query, ...)` / `project(h, indexer.key, ...)`（`:303-304`）。
3. `qsa_prepare` / `qsa_prepare_streamed`（`:367-727`）：归一化/RoPE Q、K、indexer q/k，写 main KV cache、
   index key cache、indexer tail state 与 raw record；输出 `prepared_query` / `prepared_index_query`
   （Op 契约见 `include/ninfer/ops/qsa.h:370-430`）。
4. `qsa_indexer` / `qsa_indexer_streamed`（`:775-810`）：选块。
5. `qsa_sparse_gqa` / `qsa_sparse_gqa_streamed`（`:1074,1171,1176`；dense arm 在 `:771` 做 `sigmoid_mul`）：
   读选中块并乘输出 gate。
6. 输出投影 `ops::linear/linear_add(attn_out, p.output.weight, x, ...)`（`:1229-1243`）：Qwen4 走 HC 时写
   `hc_.output`。
7. 回到 `run_layers`：`hc_combine(product, next layer input_norm 或 final_norm)` 更新
   `hc_.residual`/`hc_.normalized`（`src/models/common/text_arch/execution/text.cpp:4698-4702`），
   `mlp_tail` 跑 MoE/FFN（`:4659-4660`），`hc` 下 `tap` 在层末调用 `hc_tap_publish` + `capture_layer`（`:4710-4727`）。

层末之后的 hidden 消费者：

- **final chunk 采样**：`prefill_impl` 在 `is_last` 时对 `last_xf` 投影 lm_head 并采样（`text.cpp:5282-5299`）。
  `xf`/`sample` 由 `final_hidden` 从四个 residual 流 fold 出来（`text.cpp:5261-5280`；`final_hidden` 见
  `src/models/qwen3_8_flash/execution/hc.cpp:261-278`）。**final chunk 不能裁**。
- **`tail_hidden`（关键，Strata 没有对应物）**：`program/prefill.cpp:1353-1356` 在**每个 chunk** 结束后都把
  `prefill_hidden` 的最后一列（chunk 最后一个 token 的 pre-final-mixer residual）拷入 `sequence.tail_hidden`
  并置 `tail_hidden_valid=true`；最终 chunk 还会再拷一次（`:1395-1396`）。`tail_hidden` 用作 MTP bridge
  （`:1240-1266`）、零 suffix 缓存命中时的采样输入（`:1409-1416`）、checkpoint/capture（`transactions/capture.cpp:291`
  在前沿检查 `tail_hidden_valid`）和 decode 侧 conditioning。因此**裁剪中间 chunk 的 layer 39 时，必须让程序层
  跳过该 chunk 的 `copy_tail` 并保持 `tail_hidden_valid=false`**，否则会把未更新的 `prefill_hidden` 当有效 hidden
  写进序列。
- **MTP prefill**：当 `mtp_enabled()`（`text.h:274-276`，即 `mtp_kv_.valid()`；`mtp_kv_view` 只在
  `speculative_backend == Mtp` 时非空，`program/storage/sequence.cpp:2194-2199`；`prepare_mtp` 在
  `transactions/binding.cpp:151` 设定）且 `io_.mtp` 存在时，`prepare_mtp_prompt` 为真，`mtp_prefill_chunk` 每个
  chunk 都消费全宽 `xf`（`text.cpp:4993,5304-5382`）。**MTP 后端下必须禁用裁剪**。DFlash2 后端下 `mtp_kv` 为空，
  `prepare_mtp_prompt=false`，因此允许裁剪。
- **DFlash2 tap**：tap 层来自 draft 配置 `target_layer_ids`（`execution/draft.cpp:345-357`；Qwen4 为
  19/23/27/31/35，`README.md:61`），`config.cpp:450-462` 在解析时**拒绝 `index+1 >= n_layers`**（没有层在末层之后，
  block-input/output tap 都不允许末层），`DFlashFeatureSink::capture_layer` 只对 `layers` 中的层做事
  （`text.cpp:749-752`）。Qwen4-generation 的 tap 是 BlockInput 风格：层 r 的 tap = r+1 层 attention 的
  HC mix 输入（`hc.cpp:203-235`），与本层 39 后置工作无关。**DFlash2 不阻止 L39 裁剪**。
- **checkpoint hidden**：`text.cpp:5387-5396` 只在 `split_rel > 0 && t0+len == split_rel && rewrite_checkpoint_hidden_output_ != nullptr`
  时把该 chunk 最后一列 hidden 写入 capture；`program/prefill.cpp:1287-1293,1357-1372` 在 capture frontier
  处会返回/存 checkpoint 并依赖 `tail_hidden_valid`。**capture/rewrite 前沿所在 chunk 不能裁**；其余 chunk 的
  `tail_hidden` 中间值在下一个 chunk 会被覆盖，没有外部读取者。
- **评分/head-sample 出口**：`state.head_sample`（`program_impl.cpp:1058`）非空时 `sample` 是逐位置输出
  （`text.cpp:5269-5274`；`prefill.cpp:113`），**必须禁用裁剪**。
- **loop adapter**：loop 载入且未 bypass 时 residual/层会跨 pass 复用（`text.cpp:4259,4825-4840,5224-5225`），
  **禁用裁剪**。
- **合并 prefill / batch**：`prefill_batch` 以 `Phase::Verify` 调 `run_layers`（`text.cpp:3067`），并按行写
  `tail_hidden_rows`（`:3124-3138`），不在本裁剪范围。

#### 2.1.2 可裁 / 必须保留 / 当前裁不掉的

在中间普通 chunk（通过下面的门控）上，layer 39 真正必须保留的只有“KV/indexer state 前进”：

- **必须保留**：层输入 `hc_mix_into(*block.input_hc)`（`text.cpp:4542-4546`；`hc.cpp:59-97`）、
  `attention_projection`（Q/gate/K/V 融合 Op，`qsa_layer.cpp:289`）、indexer q/k 投影（`:303-304`，Phase 1
  为了复用现有 `qsa_prepare` 可保留）、整个 `qsa_prepare`（`:367-727`，写 main KV/index key/tail/record）。
- **可跳过（Phase 1 不需要新 kernel）**：`qsa_indexer(_streamed)`（`:775-810`）、`qsa_sparse_gqa(_streamed)`
  与 gate（`:1074,1171,1176`；dense 的 `sigmoid_mul` 在 `:771`）、输出投影（`:1229-1243`）、回到
  `run_layers` 的 `mlp_tail`（MoE 整层，含 router/shared/routed expert 与 host-leg 专家传输）、`hc_combine`
  （`:4698-4702`）、`hc_tap_publish`/`capture_layer`（`:4710-4727`），以及 `prefill_impl` 的 `final_hidden`
  与 `xf/sample` 写回（`:5261-5280`）。
- **Phase 1 裁不掉**：融合 `attn_input_proj` 中的 Q/gate 部分。它对单父 `[9216,2048]` 一次算四路，Q+gate 占
  8192/9216 ≈ 89% 输出行；要省这部分必须新增“只算 K/V 行”的投影 kernel/dispatch（或改权重 row-slice 路由），
  属 Phase 2。`qsa_prepare` 里的 Q/index-q norm+RoPE 若继续用现有 Op 也会照算（很小），纯 state prepare 变体
  同样属 Phase 2。

#### 2.1.3 推荐门控（实现时写成一个集中 predicate，全部条件同时满足才裁）

```text
prune_last_layer(chunk) =
    env NINFER_PREFILL_PRUNE_L39 == "1"                 // opt-in，默认关
 && last layer 的 MixerKind == IndexedAttention（或显式允许的 full-attention 末层）
 && config_.hc 存在（Qwen4 四流）
 && phase == Phase::Prefill && active_sequence_batch_ == 0   // 仅单 lane 普通 prefill；排除 merged/batch/verify
 && !is_last                                                 // final chunk 要采样 logits（text.cpp:5282-5299）
 && !prepare_mtp_prompt                                      // MTP 每 chunk 消费全宽 xf；DFlash2 下 mtp_kv 为空
 && head_sample_output_ == nullptr                           // 非评分/逐位置 head sample
 && !(split_rel > 0 && t0 + len == split_rel && rewrite_checkpoint_hidden_output_ != nullptr)
                                                            // 不在 capture/rewrite 前沿 chunk 上裁
 && !(DFlash sink 的 layers 含最后一层)                     // 配置已拒绝；运行时仍断言
 && !loop_active                                            // loop adapter 未载入或已 bypass
 && 无 NINFER_NAN_PROBE/残差 dump 等诊断消费者（可选，诊断关闭）
```

另外两个必须一起做的点：

1. **`PrefillLayerGraphs` 的 key 必须包含 prune 标志**（`text.cpp:5226-5247`）：否则同一 `len`/指针先捕获完整
   body，后续被裁 chunk 复用该 graph（或反之）会跑错 body；`NINFER_PREFILL_GRAPH` 默认开。注意
   `PrefillLayerGraphs` 当前只缓存一个 `exec_`：若同长度 chunk 的 pruned body 与 final chunk 的 full body 交替，
   每个请求会多 1–2 次 graph 重建/重捕获（WDDM 成本需实测）。建议要么扩成按 `(key, prune)` 缓存最多两个条目，
   要么先测一次 recapture 成本再决定；**不能共用同一 key**。
2. **程序层 `tail_hidden` 门控**：给 `PrefillChunkResult`（`text.h:55-59`）加布尔标志（如 `last_layer_pruned`），
   `program/prefill.cpp:1353-1356` 在裁剪 chunk 上跳过 `copy_tail` 并置 `tail_hidden_valid=false`；最终 chunk /
   capture chunk 仍走完整路径并写 `tail_hidden`。需同时审计返回路径（capture frontier、pause/snapshot、
   zero-suffix 复用 `program/prefill.cpp:1409-1416`）上 `tail_hidden_valid` 的不变量。
3. **tiered/streamed QSA prepare 的收尾不能提前**：`qsa_mix` 的 tiered 分支（HEAD `:383-724`）在 prepare 内含
   `pin_blocks`、`qsa_prepare_streamed`、同步与 `flush_block`。state-only 分支的 early return 必须放在整个
   prepare 块（`:726-727`）之后、`qsa_timer.mark(1)` 附近；并正确收尾 `QsaOpTimer`（`qsa_layer.cpp:72-110,1196`
   的 `end` 会同步 `events[4]`，早退不能跳过收尾，否则诊断计时状态悬挂）。这也是 rk4v4/262K live 路径必须单独
   回归的原因。

#### 2.1.4 实现方案与工作量

**Phase 1（推荐，opt-in，默认关，无新 kernel）**

- `src/models/qwen3_8_flash/execution/qsa_layer.cpp`（HEAD `qsa_mix` `:203-1245`）：把 `qsa_mix` 抽出“投影 +
  indexer 投影 + prepare”的公共前半段，新增 `qsa_mix_state_only(...)`（或 `bool state_only` 参数），在 prepare
  之后返回；不跑 indexer/GQA/gate/output 投影。约 40–80 LOC 改动。
- `src/models/common/text_arch/execution/text.h` / `text.cpp`：
  - `PrefillChunkResult` 加 `bool last_layer_pruned = false`；
  - `prefill_impl` 计算并保存本 chunk 的 prune 标志（成员 + 作用域恢复，确保 batch/verify 不继承）；
  - `run_one_layer` 对最后一层且 `prune` 时：保持 `hc_mix_into`，调 `qsa_mix_state_only`，跳过 post-mixer
    （`mlp_tail`/`hc_combine`/tap）；仍要保留 `prefill_gpu_step_end`、层计时/NVTX 与 `QsaOpTimer` 收尾；
    `prefill_impl` 在 prune 路径跳过 `final_hidden`、`xf/sample`、logits/采样、
    MTP/checkpoint 写回，但仍执行 DFlash sink 的 `capture_positions`/`consume_prefill_chunk`（tap 19..35 已在
    前面层捕获）；`PrefillLayerGraphs` key 混入 prune 标志。约 100–150 LOC。
- `src/models/common/text_arch/program/prefill.cpp`：按 `result.last_layer_pruned` 门控 `copy_tail` 与
  `tail_hidden_valid`（`:1353-1356`）。约 10–20 LOC。
- 观测：首次裁剪打印一行（仿 Strata `prefill: ... active on layer 39` / `skipped: reason`），默认静默或仅一次性；
  便于确认裁剪 chunk 数与原因。
- 测试：把 predicate 提成 host 可测的纯函数并加单测（MTP on/off、DFlash2 on/off、final/中间 chunk、capture
  frontier、head_sample、loop、batch）；GPU parity/性能由下述门禁覆盖（本任务未构建/未跑 GPU）。
- 估算：**约 1.5–3 人日**（含门禁调试），**不需要新 kernel**。

**Phase 2（可选）**

- 为 Qwen4 的 `Q8_G32_FP16 RowSplit [9216,2048]` 加 KV-only 投影（只读 K/V 行，行区间非连续：物理顺序
  `[q(4096), k(512), gate(4096), v(512)]`）；给 `qsa_prepare` 加“只写 cache/index/tail/records、不产出
  query/index_query”的 state-only 变体。约 300–500 LOC kernel/dispatch/wrapper/测试；**3–5 人日**。
- 收益上限：只省每个被裁 chunk 的 Q/gate 投影（约 89% 的 9216×2048 GEMM）与 Q/index-q 的 norm/RoPE；相对
  Phase 1 已省的 indexer+GQA+输出投影+MoE 是小头。只有 Phase 1 profile 显示该投影在 layer 39 仍占显著份额时再做。

**风险**（Phase 1）：

| 风险 | 说明 | 缓解 |
|---|---|---|
| 消费者漏门控 | 漏 `tail_hidden`/MTP/capture/head-sample/loop 任一，会静默产出错误 logits、checkpoint 或 MTP 条件 | 一个集中 predicate + host 单测；打印 prune chunk；parity 门禁 |
| `tail_hidden_valid` 不变量 | 中间裁剪 chunk 若仍 `copy_tail`/置真，后续为零 suffix 复用、MTP bridge 或 capture 提供垃圾 hidden | 程序层按 result 标志跳过并置 false；最终/capture chunk 完整计算；断言返回路径 |
| 图捕获 key 冲突/重捕获 | pruned/full body 共用 graph key 会跑错；混入标志后单槽 cache 在 final 与非 final 同长度交替时每个请求多 1–2 次 capture | 把 prune 标志混入 key（`text.cpp:5228-5238`）；扩成双槽或先量 recapture 成本；测 `NINFER_PREFILL_GRAPH=1` 下 final 与非 final 同长度交替 |
| streamed/tiered prepare 被提前返回 | 漏 `pin_blocks`/同步/`flush_block`，主 KV/index 没写全或 host tier 状态不一致 | state-only 返回点放在 prepare 块之后；rk4v4 + host tier + 262K 单独回归 |
| DFlash2 tap 假设变化 | 当前配置拒绝末层 tap；若未来放宽，裁剪会破坏 tap | 运行时断言 `target_layer_ids` 不含末层；需要末层 tap 时自动跳过裁剪 |
| 诊断输出变化 | 裁剪 chunk 的残差 dump/NAN probe 看到旧值 | 诊断 env 打开时自动不裁 |

#### 2.1.5 验收指标（32K / 262K prefill 与 parity）

数值 parity（必须全过才允许开 opt-in；默认关时行为逐位不变）：

1. **state 字节等价**：同一 prompt、同一 recipe，开/关 `NINFER_PREFILL_PRUNE_L39=1` 后，每个 chunk 的 layer 39
   main K/V cache（含实际 kv 格式的 scale）、index key cache、indexer tail（raw_keys/first_rope）与 raw record
   页逐字节相同；比较可在诊断 dump（`NINFER_QSA_KV_DUMP`）或独立 hash 工具下做。
2. **输出等价**：最终 chunk 的 logits/top-1、贪心 24-id 序列、PPL（公版门禁口径）、长上下文生成、DFlash2 固定
   prompt 的 draft/accept 计数均与基线一致；MTP 后端下裁剪必须不生效且结果与基线一致。
3. **结构检查**：32K/chunk 4096 应裁 7/8 个 chunk（仅 final chunk 不裁）；4K/单 chunk 应裁 0 个；有 capture
   frontier 的 chunk 不裁；MTP 下裁 0 个。用新增日志计数核对。

性能（同二进制、同 recipe、开/关对照，交错 ≥5 次取中位数；先固定基线再比）：

- **32K**（C1、no-spec、chunk 按 live 配方；有 DFlash2 再报一组）：prefill ms 与 tok/s；目标 prefill 墙钟
  **下降 1.5–3%**（对应 7/8 chunk 裁剪、layer 39 约 1/40 层且是 QSA+MoE 层）。低于 1% 或噪声内则记录结论、
  不默认开启。不存在可照搬的 Strata 绝对 -35.7 ms 预期。
- **262K**（live 262K 配方、C1 为主、C4/C8 各报 TTFT/prefill tok/s）：目标 **下降 1.5–2% 以上**（63/64 个
  chunk 可裁）；同时报 prefill 总 wall 与 `[df] target tokens=...`/`[layer]` 分项，确认减少来自 layer 39 的
  mixer/FFN 而不是 block 调度噪声。若 host-leg/磁盘 I/O 主导，按同口径如实报告占比。
- **4K/单 chunk**：应无变化（无 chunk 可裁）；若有任何回归先查 key/graph 分支。
- **decode**：不受影响（裁剪只在 prefill）；DFlash2 verify 也不受影响（`Phase::Verify` 排除）。
- 诊断：`NINFER_PREFILL_TIMING`、`NINFER_STAGE_TIMING`、`NINFER_QSA_OP_TIMING`（layer 39 的 `idx`/`gqa`/
  输出投影应归零，`prep` 保留）用于归因。

现有可引用的 ninfer 侧量级（用于判断收益是否值得，不是承诺）：旧 C1 eager 262K recipe 的 deep chunk（2048 token）
约 455 ms，其中 10 个 QSA 层 mixer.attn ≈102.4 ms（QSA ≈90 + dense ≈10）、FFN ≈284.5 ms（40 层）；
`docs/maintainer/qwen4-qsa-sparse-gqa-occupancy-redesign.md:4461-4472,4592-4605`。
即 layer 39 的 QSA（选块+GQA+输出投影）+ MoE 大约占该 chunk 的 ~3.5%；只裁非 final chunk 后，32K 实测目标约
1.5–3% 是合理区间，262K 接近 3% 量级但受 live host/IO 占比影响，需实测确认。另见
`docs/maintainer/qsa-rk4v4-int8-prompt-attention-plan-2026-12-31.md:79-102`（同段 QSA 分项与 GQA 成本）。

---

### 2.2 `STRATA_PF_SKIP_DEAD_R16_UNPACK`：N/A

- Strata：`prefill.cpp:1172` 开关；`:5814-5824` 计算 `r_consumer_after_chunk`；`:11172-11195` 跳过
  `gr_r16_to_f32` / `r16_to_f32`（`R16`/`Rb16` 是 Strata 自己的 packed residual 表示）。
- ninfer：HC 四流 residual 从 `hc_stem` 起就是 `DType::BF16` 的 `residual`/`normalized`/`output` 加 `DType::FP32`
  的 `injection`（`src/models/common/text_arch/execution/workspace.h:195-212`；`hc.cpp:33-56` 取根并绑定 `hc_`）。
  仓内 `src/models/common/text_arch` 没有 `R16`/`Rb16`/`r16_to_f32` 符号；chunk 末没有 residual unpack。
  `final_hidden`（`hc.cpp:261-278`）把 `hc_.normalized` 经 final correction fold 成 `sample`，是 logits/MTP frame
  的真实消费者，不是可跳过的 unpack。
- 结论：无等价物、无改动、无需新 kernel。**N/A**。

---

### 2.3 `STRATA_PF_ASYNC_PLE`：数据面不同，不建议按 Strata 移植

- Strata：`prefill.cpp:1197-1208` 开关；`:3394-3400` 建 `m.ple_copy`/`m.ple_raw_free`；`:3869-3870,4949`
  禁用 PLE alias 并计入 workspace；`:6046-6087` 用 `cudaMemcpyAsync(m.ple_emb, host, T*N*4, ... , m.ple_copy)`，
  `cudaEventRecord(m.ple_copied)`，compute stream 在 layer 1 读之前 `cudaStreamWaitEvent`。它是“FP32 PLE 表整块
  H2D”的模型。
- ninfer 的 PLE 是完全不同的数据面：
  - n-gram hash 查 IQ4_NL 表（`src/models/common/ple.h:34-45`：16 heads × 160 rows BF16、`kPleEmbeddingBytes`
    每 token 最大 5120 B；Qwen4 实际行宽 128 → 约 4 KiB/token），仅 `ple_layer_ids=[1]`（
    `docs/maintainer/qwen4-35b-strata-port-audit.md:10956`）；
  - prefill 在层循环前打开窗口（`text.cpp:5193-5217`），当 `len >= kPleDeferMinColumns(512)` 且层栈不捕获时
    `defer_ready=true`（`text.cpp:445,5211-5214`）；
  - `PleTextStage::begin` 只提交 worker，`ensure_ready` 在第一个 PLE block 的 `apply` 才阻塞等 HostReady 并
    `gpu_->upload`（`execution/ple_layer.cpp:620-624,630-684,779-790`）；这已经让主成本“40k 页 host gather”
    与 layer 0 计算重叠；
  - H2D 在 `PleGpuPreparation::upload` 用 `transfer.stream`（即 compute stream）`core::copy_bytes`，然后
    `uploaded.record`；`embedding()` 做同流 wait（`src/models/common/text_arch/ple/gpu.cpp:100-139`）。
- 量级：Qwen4 每 2048-token chunk 的 PLE embedding 约 8 MiB H2D；而 `[ple-t]` 的 gather 等待是 67–90 ms/窗口
  （`qwen4-qsa-sparse-gqa-occupancy-redesign.md:4597-4598,4638-4665`）。把 8 MiB 从 compute stream 挪到侧流即使
  完全隐藏，收益也远小于为了在 layer 0 前提交而提前等待 worker 所损失的 gather overlap。`NINFER_PLE_TIMING`
  已能区分 `seal+wait` 与 upload。
- 结论：**没有 Strata 等价物；不建议移植**。若 profile 显示 upload 真的显著，正确方向是双缓冲/下一 chunk 预取，
  而不是照搬 `m.ple_copy` 模式。Phase 1 的 L39 裁剪不影响 PLE（PLE 只在 layer 1，且 `apply`/commit 不在末层）。
- 无需新 kernel。

---

### 2.4 `STRATA_PF_GDN_L2_ORDER`：ninfer 已是目标顺序（ALREADY COVERED）

- Strata：`prefill.cpp:1189-1196`（开关）、`:7273-7296`（`run_gdn_ab_gates`/`run_gdn_qkvz`）、`:7356-7363`
  （开时先 `ab_gates` 再 `qkvz`，并要求 `gdn_gates` 等数学独立、0-ULP）。
- ninfer `gdn_mix`（`text.cpp:3617-...`）：
  - 先跑控制投影：HC 分支 `ops::gdn_control_proj`（含 loop LoRA 变体，`:3651-3683`），非 HC 分支
    `gdn_norm_control`（`:3684-3714`；实现 `execution/gdn.cpp:142-147`）；
  - 再跑 `gdn_projection(h, p, qkv, z_flat, ...)`（`:3855-3864`；实现 `gdn.cpp:124-140`），而 `ops::gdn_input_proj`
    **一次 Op 同时写 qkv 与 z gate**（`include/ninfer/ops/gdn_input_proj.h:3-38`）。
- 也即 ninfer 的默认顺序已经是“alpha/beta 控制投影 → qkv/z 投影”，且后者是融合 GEMM，不存在 Strata 的两个独立
  GEMM 次序可换。结论：**已覆盖，无代码改动**；无需新 kernel。

---

### 2.5 `STRATA_SELECT_F16_DYN_STRIDE`：Strata QSA 两遍 selector 专属（N/A）

- Strata：`prefill.cpp:1181` 开关；`:7672-7705` 计算 `tp_nbid_pre` 与 `score_stride = min(m.max_blocks,
  max(32, align_up_32(tp_nbid+1)))`，默认 `tp_min=1024`；`:7702-7715` 把 `score_stride` 传给
  `prepare_selector` / `qsa_two_pass_keys`，`:7786-7872` 传给 two-pass score/top-k/check；本质是“Strata 的
  QSA 两遍 TF32 分数矩阵行 stride 用当前活跃块数而不是 `m.max_blocks` 容量”。
- ninfer indexer（`src/ops/softmax_attention/qsa/`）：
  - BF16 query/keys 的 16-bit MMA 打分（`indexer_score.cuh`），FP32 分数写 workspace；`IndexerPlan` 的
    `columns = align_up_64(visible_tokens/4)`、`rows = window_tokens*batch`（`indexer_plan.h:48-58`），
    workspace 形状 `{plan.columns, rows}`（`:64-71`）——**行 stride 已经是按当前 visible 块数对齐的动态值**，不是
    固定 `max_blocks`；
  - prefill 调用的 `indexer_visible = pass_visible >= width ? pass_visible : visible`（`qsa_layer.cpp:775-791`），
    `pass_visible` 来自 `active_qsa_visible_tokens_ = base+t0+len`（`text.cpp:5137-5139`）——是当前前缀不是 1m
    容量；
  - 选块用 `uint64_t` 精确全序键做 radix selection（`indexer_select.cuh:51-54`），没有 Strata 的
    `prepare_selector`、`tp_min`、`tp_call`、`qsa_two_pass_*`、`m.max_blocks` 这些概念；`kIndexerLegacyMaxBlocks`/
    `kIndexerMaxBlocks` 只作为 finish kernel 的模板上界（`indexer_launch.cu:36-40`），不是分数行 stride。
- `docs/maintainer/strata-0-2-47-conditional-port-review.md:65-88` 已对同族 FP16 分数改造做过判断：现管线
  `active>=1024` 的触发几何也不成立，FP16 分数会改变选块全序，需要独立质量门禁，属另一项低优先原生研究。
- 结论：**无等价路径可移植，N/A**；不需要新 kernel。不要把它误当成 L39 同类 prefill 死工作。

---

### 2.6 0073 / 0077 的相邻项

- `0073` 的 `STRATA_SFX_RAW_GUARD`、`STRATA_SPEC_DINKELBACH`、`STRATA_SPEC_CTRL_V2`、`STRATA_SPEC_MID_SPLICE`
  以及 suffix drafter/controller 改动：ninfer 没有 suffix drafter（串行 spec 由自有 MTP/DFlash2 控制器负责），
  与 prefill 死工作无关；N/A。若 lead 后续要评估 spec 控制器，应另开任务对照 ninfer 的
  `program/speculative/`。
- `0077` 的 L39 serve 解锁条件（`!use_mtp && !multi_gpu`）在 ninfer 的映射是 §2.1.3 的 predicate：
  ninfer 单 GPU（无 multi-GPU 分支），但 **prefill 本身要产出 final chunk 采样与 `tail_hidden`**，所以不能照抄
  “`first = r` 让全部 chunk 都裁”；必须保留 final/capture/MTP/评分出口的完整计算。这是两者最大的语义差异。
- `0077` 的 `STRATA_DF2_NPREFIX4=1`：Blackwell `bw_chain` 链式 DFlash2 的 B2/B3 4-token overlap prefix，
  非 prefill；ninfer 无 `bw_chain`/`draft_block_overlap`（全仓 grep 无匹配）、DFlash2 是 pack-native 路径；
  N/A。

---

### 2.7 额外发现（ninfer 原生，同样属 prefill/verify 死工作）：`hc_tap_publish` 对非 tap 层照算

这不是 Strata 三个提交的内容，但映射 DFlash2 tap 时发现：

- `run_layers` 在 `Tap::enabled` 时对**每一层**（`tap_visible` 为真）都调用 `hc_tap_publish(layer, tokens)` 和
  `tap.capture_layer(...)`（`text.cpp:4710-4727`）。
- `hc_tap_publish`（`hc.cpp:203-259`）：先 flush pending；若 `block_input_taps` 且 `layer` 在
  `draft->target_layer_ids` 中（`:224-235`）走 BlockInput 的正确路径；**否则**（`:236-258`）对任意层都做一次
  `hc_mix(hc_.residual, block.post_attention_hc, ...)` 写 `hc_.input`/`hc_.injection`——即使该层根本不在 tap 列表里。
- `capture_layer` 对非目标层直接 `return`（`text.cpp:749-752`），所以这次低秩 HC mix 的结果无人读取；下一层
  `hc_mix_into` 会重算 `hc_.input`，末层则由 `final_hidden` 用 `hc_.normalized`。Qwen4 DFlash2 的 tap 只有
  19/23/27/31/35 五层（`README.md:61`），即 40 层里有 **35 层**的 `hc_tap_publish` 是死工作；prefill 和
  DFlash target verify 都走 `Tap::enabled` 路径，都会付这份成本（低秩 8192↔256，T=2048 时每次约 10.7 GFLOP
  量级，按 4090 有效 BF16 吞吐粗估 0.1–0.2 ms/层，35 层约 3–7 ms/chunk；需实测）。
- 建议（P2，独立小改）：给 `Tap` 暴露 `wants_layer(layer)`（`DFlashFeatureSink` 用 `std::find(layers, layer)`），
  `run_layers` 只在目标层调用 `hc_tap_publish`；至少保留 `hc_flush_pending()` 语义（非目标层可仍 flush，不 fold）。
  仅影响加载了 DFlash2 的进程；默认无 tap 时 `NullTap` 不进入该分支。估计 ~20 LOC + host 单测，无新 kernel；
  0-ULP 需由 DFlash2 prompt 的 draft/accept 与 PPL 门禁验证（HF 折结果无人读，理论上逐位不变）。

优先级建议：**P2**，比 L39 小，但代价极低，可在 L39 回归时一起做；不要与 L39 混为同一 commit/fix 条件。

---

## 3. 推荐顺序与下一步

1. **先做 L39 Phase 1（P1）**：新增 opt-in（建议 env `NINFER_PREFILL_PRUNE_L39=1`，默认关），实现
   state-only QSA 末层路径 + `PrefillChunkResult` 标志 + `program/prefill.cpp` `tail_hidden` 门控 +
   `PrefillLayerGraphs` key。先不加任何 kernel，复用现有 `attention_projection` / `qsa_prepare`。
2. **门禁顺序**：(a) host predicate 单测；(b) 开/关 KV/index/tail 字节 hash + 24-id/PPL + final logits；
   (c) 32K / 262K prefill ms（C1，必要时 C4/C8；带/不带 DFlash2；MTP 下确认不裁）；(d) 4K 无回归；
   (e) 检查 `NINFER_PREFILL_GRAPH=1` 与 streamed/tiered（rk4v4、host tier）路径。
3. **P2**：`hc_tap_publish` 目标层 guard，作为 DFlash2-loaded 路径的独立小优化（可同轮验证，单独 opt-in 或
   直接默认开前先测；建议也先放 `NINFER_DFLASH2_TAP_ONLY=1` 之类的开关）。
4. **不排期**：`SKIP_DEAD_R16_UNPACK`、`ASYNC_PLE`、`GDN_L2_ORDER`、`SELECT_F16_DYN_STRIDE`、`DF2_NPREFIX4`；
   在台账/评审结论中记为 N/A 或已覆盖，不再消耗实现预算。
5. **Phase 2（按 profile 决定）**：只有 Phase 1 开起来后 `NINFER_QSA_OP_TIMING`/逐层 timing 显示 layer 39 的
   Q/gate 投影仍占明显比例，才评估 KV-only projection 与 state-only prepare；否则维持 Phase 1。

### 快速判定表（给 lead）

| 项 | 结论 | 是否值得开任务实现 |
|---|---|---|
| `STRATA_PF_PRUNE_L39`（0071/0073/0077） | 有真实等价死工作，仅中间无消费者 chunk；需 `tail_hidden`/final/MTP/capture/graph key 门控；0-ULP 可期 | **是（P1；Phase 1 无新 kernel）** |
| `STRATA_PF_SKIP_DEAD_R16_UNPACK` | ninfer 无 R16 residual | 否 |
| `STRATA_PF_ASYNC_PLE` | ninfer PLE 数据面不同且已有 defer gather | 否 |
| `STRATA_PF_GDN_L2_ORDER` | 默认已是 control-first + 融合 qkv/z | 否（已完成） |
| `STRATA_SELECT_F16_DYN_STRIDE` | Strata 两遍 selector 专属；ninfer stride 已动态 | 否 |
| 0077 `STRATA_DF2_NPREFIX4` | Blackwell `bw_chain` draft，非 prefill | 否 |
| 额外：DFlash2 `hc_tap_publish` 非 tap 层 fold | ninfer 原生死工作，~35 层/次 | 是（P2，小改） |
