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

## 2. P1.2 decode MoE：NInfer `routed_swiglu` vs Strata `native_mmvq` / `s2_expert_grouped` —— **保留结构，移植「特化 vec-dot + 量化激活」，落 P6.1**

### 2.1 NInfer 实测

| 内核 | 每 token 发射 | 总耗时 | 单次 | 每 token |
|---|---:|---:|---:|---:|
| `routed_swiglu_gate_up_kernel` | 48 | 49.46 ms / 1,920 次 | **25.8 µs** | 1.24 ms |
| `routed_swiglu_down_kernel` | 48 | 33.61 ms / 1,920 次 | **17.5 µs** | 0.84 ms |
| 合计（差分法口径） | 96 | — | — | **1.75 ms = 17.7% 内核时间** |

字节账（artifact 是 iq3_xxs，专家体约 1.26 MB：gate+up 0.84 MB、down 0.42 MB，与 run 里
`[experts] slot_bytes=1048576` 的 1 MiB 槽位一致）：每 token 328 条路由（8 专家 × 41 层）× 1.26 MB
≈ **413 MB 专家权重读取**，1.75 ms 走完 ≈ **235 GB/s**，只有本机 prefill 同口径（1,007 ms / 19.9 GB）
的 1/5，也远低于 4090 的 1,008 GB/s 峰值。

### 2.2 现结构（源码事实）

- `src/ops/moe/ggml/ggml_experts.cu` 文件头：路由**串行走**（无原子、无路由序依赖），每条路由的 gate/up 行
  「就地解码」（decode in place）后点积，SiLU 积舍入到 BF16 再交给 down。
- decode 走非分组分支：`gate_grid = ((I + tile − 1)/tile, tokens×top_k)`、`down_grid = ((H + tile − 1)/tile, tokens)`；
  且 `tile = tokens <= 8 ? warps_per_block : rows`（`rows=128`、`warps_per_block=4`，`:2524-2536`），
  即 M=1 时 **每个 warp 负责 4 行**，gate/up 变成 128×8 = 1,024 个 CTA。
  源码注释已经把这条路量过了：「旧 tile 下 down 20 CTAs、407 µs / 12.8 MB = 31 GB/s，占卡 3%」，
  说明**占空比这一课 NInfer 已经补过**，不欠 Strata。
- 剩下的差距在**点积本身**：通用「解码成 BF16 再点」不产生 `__dp4a`，也不做 llama.cpp 式激活量化。

### 2.3 Strata 两条实现

| 文件 | 做法 | 与本 artifact 的关系 |
|---|---|---|
| `engine/src/kernels/cuda/native_mmvq.cu`（211 KB） | llama.cpp `ggml/src/ggml-cuda/{quantize,vecdotq,mmvq}.cu` 的移植：激活先量化成 q8_1，再对每种量化格式用**特化 vec-dot**（Q4_K/Q5_K/Q6_K 走表查 + dp4a），一块 4 行/warp | 与 NInfer 的 `ggml::routed_swiglu` 同族，但 NInfer 是「就地解码 + 浮点点积」 |
| `engine/src/kernels/cuda/s2_expert_grouped.cu`（76 KB） | 自家 Q2_0 blob：`__dp4a` 做 INT8×INT8，两个和（Σc_j·x̂_j 与 Σx̂_j）都能用整数精确累加，标量只在每 32/64 元素乘一次 | **本 artifact 用不上**：它是 Q2_0 专用，我们是 iq3_xxs/Q4_K/Q5_K |

### 2.4 结论

- **结构保留**：M=1 的 4 行/warp、每路由一 CTA、串行路由、BF16 交接，这套 NInfer 已经和 Strata 同代，
  而且注释里带着自己的实测取舍（31 GB/s → 1,024 CTAs）。
- **要移植的是点积**：`native_mmvq` 的「激活量化一次 + 按格式特化 vec-dot（dp4a）」。
  实测依据：235 GB/s vs prefill 同口径 ~5× 更高，说明瓶颈不在字节而在每字节的 ALU/traffic 比。
- **落点**：不在 P1 里改，因为改点积必然动数值边界（激活量化会引入舍入），而 24-id 门禁要求逐位不变；
  正确顺序是先由 P8（dtype 矩阵 + 每种格式的 oracle）给出「量化激活的数值许可」，再由 P6.1（occupancy/split-K）
  把特化 vec-dot 落进 `ggml_experts.cu`。**登记为 P6.1 的输入**，目标：该族 1.75 → ≤0.6 ms/token。


## 3. P1.3 decode 线性：NInfer `ggml::linear` vs 分组 mmvq —— **保留分解、记为数值许可项（P8 → P6.1）**

### 3.1 NInfer 实测

- `ggml_linear_kernel` **204 次/token、2.85 ms/token**（28.9% 内核时间），单次 **14.0 µs**。
- 另有两条非 ggml 线性内核同族分摊：`bf16_a16_gemv` 98 次/token（0.92 ms）、
  `q5_rowsplit_gemm_simt` 96 次/token（0.96 ms），已在「other」里。
- 字节账：一次 2,048 行 × 2,048 列、Q4_K（0.5625 B/elem）= 2.36 MB，14.0 µs ⇒ **≈168 GB/s**，
  是 4090 峰值的 1/6。结合 P0.2 的 n 档分布（n6144 占 68% 字节、n2048 占 18%、n1536 档为空），
  该族在 decode 是**按行发射**（每 CTA `kWarpsPerBlock = 4` 行），字节不成问题，瓶颈在每字节的 ALU。

### 3.2 两边其实是同一套分解

- NInfer `src/ops/linear/ggml/ggml_gemv.cuh` 头注释自述：「一个 warp 一行输出、一个 lane 一个 32 值组，
  解码不物化块，而是在寄存器里累加 dot(decode(group), x)」，并明确写到
  **「That is the decomposition strata uses for the same encodings（`dequant_bf16.cu` 的 `group32`），
  以及 llama.cpp 的 `vec_dot_*`」**；启动器 `ggml_linear.cu` 是「one warp per output row、`kWarpsPerBlock` rows per CTA」。
- Strata `native_mmvq.cu` 是 llama.cpp `mmvq.cu` + `vecdotq.cuh` 的移植，同一分解，差别在**点积内核**：
  llama.cpp 把激活先量化成 q8_1，权重按格式用 `__dp4a` 做 INT8×INT8，标量每 32/64 元素乘一次；
  NInfer 走**块解码 + binary32 累加**（`ggml_gemv.cuh`：「the accumulation is binary32 in group order,
  like `src/core/ggml_dequant.h` followed by a float dot」），
  并由 `tests/ops/test_ggml_linear.cpp` 把它钉在宿主参考实现上。

### 3.3 结论

- **结构不移植**：一比一分解、一 warp 一行、32 值一组，两边同源；NInfer 的版本还多了 sm_89 MMA 路径
  （`ggml_linear_mma_kernel`，`kMmaCols = 64`，decode 因列数不足 64 不触发）。
- **差距是数值契约，不是内核形状**：dp4a 路线要求「激活量化成 int8」并放弃「块解码 + binary32」的逐位可比性，
  一旦改，24-id 门禁与 PPL/dump 都可能移动。按 AGENTS.md「先有独立 oracle 再动数值语义」，
  正确顺序是：P8 先给每种容化格式的 oracle 与数值预算 → 再由 P6.1 实现 dp4a 化。
- **登记为 P8 的输入 + P6.1 的输入**，目标：该族 2.85 → ≤1.0 ms/token（168 GB/s → ≥450 GB/s）。
- 顺带记一笔：`n1536` 档在整段测量里 0 次调用，说明该形状在本模型 decode 路径上不存在，
  后续按 n 档做 kernel 选择（P5.3）时不必为它准备分支。

## 4. P1.4 prefill 主循环（只比内核）—— **保留内核，融合边界记为 P7.3 输入**

### 4.1 NInfer 实测（4K prefill，`pre4k`）

| 内核 | 调用 | 总耗时 | 占比 |
|---|---:|---:|---:|
| `routed_swiglu_gate_up_item_kernel` | 48 | 196.2–211.4 ms | 21–23% |
| `sparse_gqa_mma_kernel` | 24 | 137.3 ms | 15.1% |
| `routed_swiglu_down_item_kernel` | 240 | 94.5 ms | 10.4% |
| cuBLAS bf16 GEMM | 204 | 92.9–118.1 ms | 13% |
| `up_mma_mix_kernel` | 194 | 53.8 ms | 5.9% |
| `bf16_a16_mma_kernel` | 123 | 51.7 ms | 5.7% |
| `routed_swiglu_down_reduce_kernel` | 240 | 29.0 ms | 3.2% |
| 全窗口 | 6,162 | **912.7–1,007.0 ms** | 100% |

同一窗口里 kernel 忙 957.8 ms、空档 1,752.4 ms（64.7%）；H2D 2,339 次 / 976 ms / 19.92 GB = 20.4 GB/s。
**即 prefill 的内核总时间已经是 Strata 同一 4K 窗口 GPU 时间（1,609 ms）的 0.57–0.63×**，
P7 的敌人是那 1.75 s 空档，不是内核吞吐 —— 这条与 P0.1 一致，此处只是把它落实到「逐内核」口径。

### 4.2 Strata 的对应实现

- `engine/src/prefill/moe_fused_iq.cu`（253 KB）头注释：**一个内核做完 prompt 专家的整条链** ——
  激活按 32 值量化成 int8（`d_x`），权重按格式把码本条目映射成 int8（IQ2_XXS 0..43、IQ3_XXS 0..62、IQ3_S 0..15、
  IQ4_XS/NL −127..113），`mma.sync m16n8k32`（每 16 值一带尺度的格式用 m16n8k16），
  int32 点积用「起始 C = 0x4B400000 再减 1.5·2^23」一次性精确转 float；
  权重每 64 值一级 double-buffer 解码进 shared，码本常驻 shared（IQ2_S 最多 8 KB），
  激活 `cp.async` 四级，片段走 `ldmatrix`；**SwiGLU、H→int8（每 32 特征）、down 写 per-slot 行都在同一内核的 epilogue 里**。
- NInfer 同一段是**三段**：`routed_swiglu_gate_up_item`（1 次/层/块）→ `routed_swiglu_down_item`（5 次）
  → `routed_swiglu_down_reduce`（5 次），中间量 `products` 走 BF16 全局内存往返。
  数值路径两边一致：NInfer 也有 `ggml::quantize_h_i8` / `quantize_x_i8`（各 48 次）与 `mma.cuh`，同样是 int8 TC。

### 4.3 结论

- **内核保留**：同为 int8 TC + 激活量化 + MMA，NInfer 的绝对时间已经低于 Strata 的同一窗口；
  没有「因为慢所以要移植」的依据。
- **唯一值得搬的是融合边界**：Strata 把 gate/up → SwiGLU → down 收在一个内核里，省掉中间量往返与两次发射。
  按实测 products 往返量级（I=512 × 路由数 × 2 B，4,096 token × 8 路由 ≈ 33 MB/层）估算，
  收益上限是「每层 3 次发射 × 40 层 = 120 次发射 + 若干 L2 流量」，相对 1.75 s 空档可以忽略，
  但**在 P7 把空档消掉之后**它会变成可见项。**登记为 P7.3 输入**（与权重加载、窗口空档一起做）。
- 本项不产生代码变更。

## 5. P1.5 小结

| 族 | 每 token | 判定 | 去向 |
|---|---:|---|---|
| decode 注意力 `qsa` | 0.14 ms | 保留（比 Strata 旧版快两个数量级） | — |
| decode 路由 MoE | 1.75 ms | 保留结构，移植 dp4a vec-dot | P8（oracle）→ P6.1 |
| decode 线性 | 2.85 ms | 保留分解，同上（数值契约变更） | P8 → P6.1 |
| prefill 内核 | 913–1,007 ms | 保留（已是 Strata 0.57–0.63×） | 融合边界 → P7.3 |
| prefill 空档 | 1,752 ms | **不是内核问题** | P3 / P7 |

一句话：**P1 没有产生任何代码变更，这是结论而不是偷懒** —— 逐族实测证明 NInfer 的 decode/prefill 内核
与 Strata 同代甚至更快，真正的 1.75–2.5 s/47.9 ms 都花在空档与上传上，属于 P3（地址空间）/P4（设备侧路由+图）/
P5（发射数）的射程。P1 的产出是三条可执行的移植清单：dp4a 化（P6.1，需 P8 许可）、
gate/up→down 融合（P7.3）、以及把 `n1536` 档从 kernel 选择里删掉（P5.3）。