# Strata 上游更新与可移植候选（2026-12-14 拉取）

## 拉取回执

- `H:\TeleAgentWorks\.temp\strata-official`：`git fetch origin main` 成功，
  `main = 68d642db5`（product **0.2.30**，engine 0.1.79）；本地此前停在 `8db8753d5`（0.1.71 前）。
- `H:\TeleAgentWorks\.temp\strata-0178`（本移植的对标树）：更新后仅落后 `origin/main` **25 个提交**
  （`7db50583b..68d642db5`）；产品 tag `v0.2.29` 存在，可作为"移植基线"。
- 自 `v0.2.29` 起 engine 目录共 **81 个提交**；其中与"精度线 4K prefill 9k / MoE / QSA"相关的候选如下。

## 可移植候选（按相关度排序）

| 提交 | 内容 | 与我们的关系 | 判断 |
|---|---|---|---|
| `0a3511b4f` qsa PR 3.1 | **cuda/qsa_prompt_attn.cu +321 行**（k8v4 IMMA prompt attn）、qsa_decode_attn +317、header +7 | 非 MoE 段（~240 ms/4K）含 QSA prompt attention；本移植对应 `src/ops/softmax_attention/qsa/` | **高价值，下一轮细读 diff 并评估移植** |
| `0053c807e` Q4S | cuda `q4s_expert.cu` +1720（Tensor-Core prefill streaming）、`prefill.cpp` +184、MTP.strata | 与我们 MoE 组级 prefill 内核思路一致（TC 流式）；但绑定 Q4S 新布局 | 中价值，抽取"TC prefill streaming"结构做参考 |
| `12a9fc29c` q4lite PDL megakernels | 2-sublayer static PDL megakernels | 减少逐层 launch/同步的思路，可用于 host 提交（370-470 ms）优化 | 低-中，概念参考 |
| QSA PR 3.3 `qsa_select +1804` | LSA 语义互近邻 Ward 聚类选块 | 稀疏注意力选块质量/速度 | 低，选块质量项 |
| `89fb25d6b` prefill yield | 子块 token 预算让出（`STRATA_PREFILL_YIELD_TOKENS`） | 是延迟/公平性，不是吞吐 | 不移植 |
| `5173db096`、`29529a224` 等 | HIP K/V、PLE 条件编译等 | 后端/平台特定 | 不移植 |

## 与本移植的对应关系

- 上游 `engine/src/kernels/cuda/qsa_prompt_attn.cu` ≈ 我们的
  `src/ops/softmax_attention/qsa/`（indexer_score / indexer_select / input_projection）与
  `softmax_attention` 的 prefill 路径；Qwen4 的 QSA 结构（indexed attention + top-k 选块）一致。
- 上游 `engine/src/prefill/prefill.cpp` 的 MoE dispatch ≈ 我们 `ops/moe/ggml/ggml_grouped_prefill.cu`
  + `models/common/text_arch/execution/ffn.cpp` 的 host 侧；其 Q4S TC streaming 是"按 expert 流式
  Tensor-Core"形态，可对照我们 gate/up、down 的 smem 87 KiB / 1 CTA/SM 结构。

## 下一步

1. 细读 `0a3511b4f` 的 `qsa_prompt_attn.cu` diff（+321 行），确认 k8v4 IMMA 是否依赖 int8 KV
   （我们用 fp8-e4m3 row256）；若依赖 KV dtype，则评估"同一优化在 fp8 上的等价实现"。
2. 评估 `0053c807e` 的 Tensor-Core prefill streaming 结构，与 gate/up 的 rt 内核对照，形成 9k
   内核改造的具体方案。
3. 以上两项并入 9k 主线；不改变数值契约（默认路径逐位）。

## 细读结论：PR 3.1 / 3.2 / 3.3 的移植可行性（2026-12-14）

对 `0a3511b4f`（QSA PR 3.1）`engine/src/kernels/cuda/qsa_prompt_attn.cu` +321 行逐段核对：

- 新内核 `prompt_attn_i8v3_k8v4_kernel`（`STRATA_QSA_K8V4_TC`）的数据面是 **int8 K（`p.k_q` + `k_scale`）
  与 Q4_0 V（`p.v_q4`，4-bit 解包后预缩放 FP16）**，QK^T 用 `m16n8k32` INT8 IMMA；
- 新增的 `qsa_decode_attn.cu`（+317）同样是 k8v4 / i8 解码注意力；
- 本移植的精度线 KV 是 **fp8-e4m3 row256**（`KvCacheStorage::Fp8E4M3Row256`），K 不是 int8、V 不是 Q4_0，
  因此该内核**不能直接移植**；fp8 等价实现需要把 QK^T/PV 改成 fp8 MMA（Ada 支持 e4m3 mma），
  属于数值路径变更（当前 fp8 注意力数值契约要重新验证），不建议在 9k 收口中途做。
- `916715005`（PR 3.2 LSA zero-materialization indexer，qsa_select +921）与
  `067400028`（PR 3.3 Ward 聚类）都落在 **q4lite 线**（q4_attn/q4_engine）与新的 LSA 选块算法上，
  与本移植的 QSA 索引结构不同，属于研究型改动，仅作参考，不直接吸收。

### 结论

1. `v0.2.29 → 0.2.30` 的上游 engine 更新主要围绕**新 Q4S 格式（v6 per-expert 布局）**与非 CUDA 后端
   （Metal/SYCL/HIP/Intel），**没有可直接吸收到我们 K-quant sm_89 精度线的内核**；
2. 两个值得在 9k 内核改造中参考的**结构**：
   - `0053c807e` 的 Tensor-Core prefill streaming（cp.async 流水 + 按 expert 流式，q4s_expert.cu）；
   - `12a9fc29c` 的 PDL megakernel（减少逐层 launch/同步，可用于我们 host 提交 370–470 ms 的削减）；
3. QSA PR 3.1/3.2/3.3 不移植（数据面/线别不匹配、属研究型选块）。

9k 主线仍按自有内核改造推进；本次拉取确认"没有现成可抄的更新"。
