# qwen4exp decode 内核 A/B（P1）

本文是 P1 的落地物：逐族给出 NInfer 的实测每 token 内核预算，与 Strata 同职责实现逐项对比，
并按 `qwen4exp-decode-strata-port-plan.html` 的规矩给出「保留 / 移植」结论。每完成一项就在
`qwen4exp-decode-port-register.md` 登记一行，本文只承载证据与推理。

测量条件（除非另注）：

- 机器 RTX 4090（sm_89，driver 621.47，CUDA 13.5.37），单进程，跑前断言无 `ninfer*` 存活。
- 二进制 `build-win/apps/ninfer.exe`，全量重编（1,063 targets，P0.6/P0.7 之后）。
- 模型 `R:\model\qwen4exp\qwen4exp-iq3_xxs-v6.ninfer`，`--kv-dtype fp8`，env
  `NINFER_UPLOAD_TURNS=8 NINFER_UPLOAD_STAGE=1 NINFER_EXPERT_LAYER_WINDOW=1 NINFER_MOE_ROW_BLOCK=64 NINFER_BUDGET_EXPERT_MB=15000`。
- 抓取：`nsys profile -t cuda --sample=none --cpuctxsw=none`，导出 sqlite 后用 `.temp/p0/analyze_nsys.py`
  按内核名归类。跨运行对比用 **差分法**：两次运行只差 `--max-new`，逐族相减再除以 token 数，
  这样权重加载、prefill、PLE 预取、一次性注册全部被减掉，剩下的就是每个 decode token 的成本。
  （nsys 会把墙钟拉长 2–3 倍，所以差分只用内核时间与内核计数，不用墙钟。）

## 0. 每 token 内核预算（短上下文，差分 dec40−dec8，32 token）

| 族 | ms/token | 占比 | 主要内核（每 token 调用数） |
|---|---:|---:|---|
| `ggml::linear` | 2.85 | 28.9% | `ggml_linear_kernel` 204 |
| other | 3.99 | 40.4% | `bf16_a16_gemv` 98、`q5_rowsplit_gemm_simt` 96、`ggml_swiglu_pair_tail` 48、`select_routes` 48、`norm_kernel` 97、`router_vector` 59、`recurrent_batch_update` 44 |
| `moe_routed_swiglu` | 1.75 | 17.7% | `routed_swiglu_gate_up_kernel` 48、`routed_swiglu_down_kernel` 48 |
| `hc_mix` | 0.94 | 9.5% | `up_mma_mix_kernel` 97 |
| `moe_router` | 0.20 | 2.0% | `router_mma_kernel` / `select_routes` |
| `qsa_attention` | 0.14 | 1.4% | `sparse_gqa_mma_kernel` 22.5 + merge |
| **合计** | **9.87** | 100% | **1,115 次内核/token** |

同一次测量里，decode 墙钟 47.9 ms/token，GPU 忙 9.87 ms、空闲 **75–77%**
（dec40 `span=3,338.4 ms busy=826.2 ms idle=2,512.2 ms`；dec8 `span=2,033.2 ms busy=467.2 ms idle=1,566.0 ms`，
反复出现的 25–30 ms 空档），同时 H2D 每 token 约 133 MB（dec40 dec8 差分 4.26 GB/32）。

**这条数据的含义先摆在这里**：内核总账 9.87 ms/token 已经低于 100 tok/s 所要求的 10 ms，
所以 P6 的敌人不是内核，而是那 75% 的空闲（P3 地址空间 / P4 设备侧调度 / P5 发射数）。
P1 因此只在「某族明显慢于 Strata 且能被 P4 的图吃进去」时才动内核，不做无靶优化。

## 1. P1.1 decode 注意力：NInfer `qsa` vs Strata `qsa_decode_attn.cu` —— **保留**

### 1.1 NInfer 实测

| 场景 | 证据 | 结果 |
|---|---|---|
| 短上下文 decode | `dec40 − dec8` | 0.14 ms/token，22.5 次 `sparse_gqa_mma_kernel` 级发射/token（41 层摊薄 ≈ 3.4 µs/层） |
| 4K 上下文 decode | `dec4k − pre4k` | (138.2−137.4)/8 = **0.10 ms/token**；`qsa_attention` 家族 204 次调用里 24 次属 prefill |
| 4K prefill（对照） | `pre4k` | `sparse_gqa_mma_kernel` **137.32 ms / 24 次 = 5.72 ms 每次**，占 prefill 内核 15.1% |

### 1.2 Strata 实现（`H:\TeleAgentWorks\.temp\strata-official\engine\src\kernels\cuda\qsa_decode_attn.cu`）

- 文件头自述：**上一版**是「一块一个 query head、一线程读一条 key 行（非合并）、按 cell 串行走 V」，
  4K 上下文（2,051 个被选 cell）**每 QSA 层 0.3–0.5 ms**。
- 现版改为 split-K：`grid (ceil(cap/CHUNK), n_head_kv)`，`CHUNK=64`、`THREADS=256`，
  一块只读一次 chunk、供共享同一 KV head 的 `G = n_head/n_head_kv` 个 query head 使用，
  出 partials，再由 `grid(n_head)` 的 merge 用 log-sum-exp 归并；KV 池经 page table + selection ids
  **直接读**（不做 gather 拷贝）；格式 fp16 / int8(q8) / q4_0。
- `static_assert(G % 4 == 0 && G <= 16)`，即按 `core/geometry.hpp` 的编译期几何特化。

### 1.3 对比与结论

| 维度 | NInfer | Strata | 判定 |
|---|---|---|---|
| 并行结构 | `grid = queries × kv_heads × splits × Z`，`sparse_gqa_mma_kernel<Storage,32,2,…>` 64 线程 + `sparse_gqa_merge_kernel` LSE 归并 | 同构：chunk 一次读、多头共享、partials + LSE merge | 同代，NInfer 用 MMA |
| KV 读取 | `SparseGqaPage` + `cache.block_tables` 直接按页寻址，无 gather 拷贝 | 同（page table + ids 直读） | 一致 |
| 格式覆盖 | bf16 / int8 / fp8 / nvfp4 / **rk8v4 / rk4v4 / rk4v4-e8 / rk2v4-e8 / rk4v2-e8**，含 in-place/staged 两条暂存路、V 切两片（V11-07） | fp16 / int8 / q4_0 | NInfer 更宽 |
| 实测代价 | **0.10–0.14 ms/token**（全部 41 层合计） | 自述旧版 0.3–0.5 ms/层（新版未给数） | NInfer 快 1–2 个数量级 |

**结论：保留，不移植。** 理由：Strata 的 split-K + 直读页表 + 多头共享 chunk 这三条设计 NInfer 已经全部具备，
并且用上了 MMA 与更宽的 KV 格式；而实测该族只占 decode 内核 1.4%，把它换成 Strata 的 256 线程 SIMT
分块（fp16/int8/q4_0 三格式）既没有收益，还会丢掉 rk 系列与 V 切片的覆盖。P1.1 因此**不产生代码变更**。

**唯一值得跟进的线索**（转 P1.4 prefill，不属于 P1.1）：4K prefill 里同一族每次 5.72 ms，
而 decode 每层只要 3.4 µs。prefill 侧的问题不是 kernel 结构而是被调次数与形状（4,052 token 只发了 24 次），
那属于 P1.4「prefill 主循环只比内核」的射程，届时与 Strata `split/src/engine_common.cu` 的窗口划分一起看。

## 2. P1.2 decode MoE —— 待填

## 3. P1.3 decode 线性 —— 待填

## 4. P1.4 prefill 主循环 —— 待填
