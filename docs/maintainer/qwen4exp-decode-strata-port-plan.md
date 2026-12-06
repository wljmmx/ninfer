# Qwen4Exp decode：Strata 移植与 sm89 专项优化计划（v1）

状态：**待执行**（本文件即执行台账，逐项打勾；HTML 版见
`docs/maintainer/qwen4exp-decode-strata-port-plan.html`）
目标：单流 decode **100 tok/s**（10.0 ms/token），**不启用 MTP**，24-id 门禁逐位不变。
基准 artifact：`R:\model\qwen4exp\qwen4exp-iq3_xxs-v6.ninfer`（32 GB，**设计上就是大部分权重放主机内存**）。
换模顺序：**先完成 decode 加速，最后再转 Qwen4-35B-A3B**。

---

## 0. 本版相对上一版的修正（来自复核）

| # | 上一版 | 本版 |
|---|---|---|
| 1 | 静态 pin 21.5–32 GiB、"要么全 pin 要么不行" | 照 Strata `load_experts_tiered` 的**分层 + 实测预算**：`min(by_total, by_avail)`，本机实测多少用多少，装不下就走 tier-2/3 |
| 2 | 建议另出一个能全驻留 VRAM 的量化版对标 | **不另出**。基准就是 iq3_xxs-v6 的"主体在内存"方案，100 tok/s 必须在它上面达成 |
| 3 | 35B 转换与 decode 并行 | 35B 转换挪到**最后**（P8） |
| 4 | 未涉及分词器 | 新增 P7：Qwen4 新 tiktoken 参考分词器 + 新聊天模板的**逐 id 对齐**，作为 35B 转换前置门禁 |

---

## 1. 目录与源码核实（本次实测，非推断）

| 项 | 结论 | 证据 |
|---|---|---|
| 仓库根 | `H:\TeleAgentWorks\ninfer-4090-port\ninfer` | `git remote = https://github.com/wljmmx/ninfer.git`；`master @ 0a76394e3`；工作区干净 |
| 诱饵路径 | `H:\TeleAgentWorks\infer-4090-port\infer` 无 `.git`，只有 `.temp` | `git -C` 失败；目录列举 |
| Strata 源码 | `8db8753d5` / 0.1.71 | `H:\TeleAgentWorks\.temp\strata-official` |
| GPU | RTX 4090 24,564 MiB，cc 8.9（sm_89） | `nvidia-smi` |
| CUDA | **13.5.37**（此前口述 15.3 有误） | `nvcc --version` |

### 1.1 Strata 关键机制（逐条已读源码）

- **分层专家**：`hy4_gpu_model.hip.h:124-128`
  `tier 0 device arena / 1 pinned host memory read by the GPU / 2 host RAM computed by the CPU`。
- **零拷贝 tier-1**：`hy4_gpu_model.hip.h:823` `load_experts_tiered()` ——
  "every other expert goes to pinned, device-mapped host memory that the GPU reads directly
  (zero-copy over PCIe). Each expert's `body_off` is rewritten as the (wrapping) distance of its
  final address from `g.d_sec4`, so the kernels keep their `sec4 + body_off` addressing and need
  no change"。
  ⇒ **命中/未命中只是地址不同**：没有 H2D 拷贝、没有事件等待、没有 slot 表。
- **内存预算**：`hy4_gpu_model.hip.h:837-865`
  `os_tot_res = max(4.5, 0.10*lim)`, `os_avail_res = max(3.0, 0.06*lim)`,
  `by_total = lim - os_tot_res - need - engram - 0.85 - vis`,
  `by_avail = avail - os_avail_res - need - engram - 0.65 - vis`,
  `ram_budget = min(by_total, by_avail)`；可用 `HY4_RAM_BUDGET_GB` 覆盖。
  **这就是本机 pin 预算要照抄的形态：先算，再测，再取小。**
- **建图条件**：`q36_engine.cu:4318` 全驻留才 capture；`:4347 if (E.main_hybrid) E.use_graph = false;`。
  ⇒ Strata 的图也是"全驻留"才开；本机 32 GB 权重 / 24 GB 显存 ⇒ 必须靠 tier-1 把"拷贝腿"消掉，
  否则图永远开不了。**这是本方案的核心论点。**
- **设备侧分组**：`q36_engine.cu:746 k_group`、`:775-797 k_group_hy`
  （`if (slot_of[ids[e]] >= 0) atomicAdd(&cnt[ids[e]], 1);` / `grp_ptr[g] = blobs + slot_of[x]*blob`）、
  `:805 k_merge_cpu`。
- **PLE / e-NGRAM**：`engine/include/strata/ngram/ple_reader.hpp` 原文
  "…**is never held in RAM**: every row comes from an unbuffered 4 KiB read …
  A token needs 16 rows on 16 different pages … the only time to hide them is the embedding plus
  layer 0. Hence the split API: `Ticket t = reader.issue(rows, n, out_raw);` … `reader.collect(t);`"
  "**THE ROW CACHE IS NOT THE TABLE.** … 1M rows (~95 MB) would serve up to ~82% of reads"。
  `ple_reader.cpp`：`WAYS = 8`（8 路组相联）、`LATENCY_RING = 65536`、保活页读。
  ⇒ **e-ngram 不是整表驻留内存**，是"盘上 4 KiB 直读 + 有界行缓存 + issue/collect 异步"。
  本仓库 `src/models/qwen4_exp/ple/row_reader.h` 已是同构（`begin/request/pump/wait` +
  `io_depth/cache_bytes`），差距只在 dedup 与预取时机。

### 1.2 本机现状（已落账实测）

| 指标 | 数值 |
|---|---|
| decode 吞吐 | **20.1 tok/s**（49.7 ms/token，19.9–20.1 三跑） |
| 宿主节奏 | `host_submit 48.1–50.7 ms` ≈ `gpu_span 48.9–51.3 ms`，`wait 0.6–0.9 ms` |
| 每 token 发射数 | **2,024**：`ggml::linear` 1632、`mix::up_mma_mix` 776、`ggml::routed_swiglu_gate_up` 384、`ggml::routed_swiglu_down` 384、`ggml::swiglu_pair_tail` 96 |
| 专家常驻 | 24,704 / 73,728（`[pool] SUM entry=40.0 GB slots=45.8 GB ratio=1.14`） |
| 每 token 专家流量 | ≈20 MB H2D |
| 预算行 | `[budget][split] free=18964 MiB kv=443 MiB pool=15000 MiB safety=1024 MiB` |
| 图 | 被跳过（`layer needs host fetch`） |

### 1.3 门禁（任何一步不得退位）

命令（**不可加** `--no-thinking`，加了 id 会变）：

```
ninfer R:\model\qwen4exp\qwen4exp-iq3_xxs-v6.ninfer --prompt "The capital of France is" \
  --max-new 24 --greedy --kv-dtype fp8 --max-context 2048 --print-token-ids
```

环境：`NINFER_UPLOAD_TURNS=8 NINFER_UPLOAD_STAGE=1 NINFER_EXPERT_LAYER_WINDOW=1
NINFER_MOE_ROW_BLOCK=64 NINFER_BUDGET_EXPERT_MB=15000`

| 门禁 | 期望 |
|---|---|
| 24-id | `760 1156 369 9859 264 4145 3296 883 264 328 895 938 5968 1 318 7949 4816 310 381 264 82170 364 328 895` |
| 4K prefill 首 token | `The` + 同一串 24-id |
| PPL | `7.441868` |
| logits dump | `e7ceb89dff4eb40b` |
| ring | `[ring2] artifact=0` |

> 规则：**性能改动只要移动任意一个 id，无条件回退**，不管 tok/s 涨多少。
> 运行规则：同一时刻只允许一个 `ninfer` 进程；每次运行必须有硬超时；结束后断言无残留进程。

---

## 2. 差距与"保留 / 移植"判据

先测后定，不由主观判断决定。**只有实测比 Strata 慢或结构性走不通的才移植**。

| 机制 | NInfer 现状 | Strata | 初判 |
|---|---|---|---|
| 未命中专家的落点 | host→VRAM slot 拷贝 + 事件等待 | 统一地址空间、GPU 直读 PCIe | **移植**（P2） |
| 每 token 专家决策 | host 侧逐专家发射 | 设备侧 `k_group` 分组 | **移植**（P3） |
| CUDA graph | 有 host fetch 就拒建 | 全驻留才建；hybrid 也拒 | **移植条件**（P2 后即可） |
| 专家热度排序 | `set_cold_expert_priority` 已存在但 qwen4exp 未接 | `expert_rank[]` 来自 artifact 目录 | **接线**（P2.3） |
| PLE / e-ngram | `RowReader` 同构，已有 resident-table 快路径 | issue/collect + 8 路组相联 + 保活页 | **保留**，只对齐 dedup/预取（P2.5） |
| 注意力 decode kernel | `qsa` 系列 | `qsa_decode_attn.cu` | **A/B 后再定**（P1） |
| MoE 分组 kernel | `mix::up_mma_mix` / `ggml::routed_swiglu` | `s2_expert_grouped` / `native_mmvq` | **A/B 后再定**（P1） |
| 线性层 | `ggml::linear`（1632 次/token） | 分组 mmvq | **A/B 后再定**（P1） |
| K 量化 | `QType` 已有 `GGML_Q4_K/Q5_K/Q6_K/IQ4_NL…`，`ggml_experts.cu` 在跑 | 自有编码 | **保留**（P8 只做覆盖验证） |
| KV dtype | 已有 10 种含 `rk8v4/rk4v4/rk4v4-e8/rk2v4-e8/rk4v2-e8` | 无对应 | **保留**（P6 只做验证与补算子） |
| prefill 编排 | 已有 v13 结论 | `pin_cache_complement` | **不移植**（已证伪，见 `strata-prefill-orchestration-diff.md`） |
| 固定 ring 落点 | 与 `slot_of[key]==publish_slots[i]` 不变式冲突 | `prefill.cpp:5805` | **不移植** |
| 6 段式 artifact | V3 `.ninfer` 是唯一产品产物 | 6 sections | **不移植** |

---

## 3. 100 tok/s 的算术

- 预算 **10.0 ms/token**；当前 49.7 ms。
- 48–51 ms 里 ≈24 ms 是**提交间隙**（`host_submit ≈ gpu_span`），所以先打发射数，再谈 kernel 效率。
- 若单次发射 ≈3 µs：2,024 次 ≈ 6 ms，已吃掉预算的 60% ⇒ **发射数必须 ≤400，理想 ≤200**。
- 权重流量上界：35B 总参 / 3B 激活，iq3_xxs ≈3.06 bpw ⇒ 激活权重 ≈1.2 GB/token；
  406 GB/s 有效带宽下即 **≈3.0 ms**；剩余 7 ms 给专家未命中、PLE 页读、注意力与发射。
- 专家未命中：20 MB/token 走 PCIe 直读（tier-1），需与计算重叠；若退化为拷贝则至少 +0.8 ms 且阻塞建图。

**风险**：P2.0 若实测 BAR1 直读 <4 GB/s，则 tier-1 不可行，退到 P2b（保留拷贝 + 设备侧决策 + 异步）。
此判定点必须在写任何 P2 代码前完成。

---

## 4. 执行计划

> 每步都必须产出：**实测数据 + 门禁结果 + 文档更新 + 提交**。
> 提交信息格式：`perf(decode): …` / `docs(decode): …` / `test(decode): …`。

### P0 基线固化（0.5 天）

| 步骤 | 内容 | 实测产出 | 验收 |
|---|---|---|---|
| P0.1 | nsys 抓单步，拆分 **kernel 净耗时 vs 发射间隙** | 单步 GPU 净时间、间隙占比、每 kernel 均值 | 三跑 tok/s 复现 ±3% |
| P0.2 | `NINFER_LINEAR_BYTES=1` 直方图 + 逐层耗时 | 各 n 档（512/640/1536/2048/2560/6144）字节与调用数 | 合计对上 2,024 次 |
| P0.3 | 门禁脚本固化（24-id / PPL / dump 一条命令） | 脚本 + 首份台账 | 一条命令出全部门禁 |
| P0.4 | 提交 `docs(decode): freeze the qwen4exp decode baseline` | 文档 | 门禁 5 项全绿 |

### P1 内核 A/B 对标（1 天）——决定"保留/移植"

| 步骤 | 对比对象 | 判据 |
|---|---|---|
| P1.1 | 注意力 decode：NInfer `qsa` vs Strata `kernels/cuda/qsa_decode_attn.cu` | 同形状、同 KV dtype、同 batch=1 下 µs 与正确性 |
| P1.2 | MoE：NInfer `mix::up_mma_mix`+`ggml::routed_swiglu` vs Strata `s2_expert_grouped.cu` / `native_mmvq.cu` | 同上，另加"每次发射覆盖多少行" |
| P1.3 | 线性：`ggml::linear` vs 分组 mmvq | 同上，按 n 档分桶 |

产出：`docs/maintainer/qwen4exp-decode-kernel-ab.md`；**NInfer 已快者明确写"保留，不移植"**。

### P2 统一地址空间 + 实测 pin 预算（3–4 天）——架构解锁

| 步骤 | 内容 | 验收 |
|---|---|---|
| P2.0 | **先测**：增量 `cudaHostRegister(cudaHostRegisterMapped)` 能拿多少 GiB、4 KiB/512 KiB/4 MiB 随机读带宽各多少 | 三个数：可 pin GiB、直读 GB/s、注册耗时 |
| P2.1 | 按 Strata 形态算预算：`min(by_total, by_avail)`，OS 预留照抄其系数；写进 `host_arena_budget` | 预算行与实测可 pin 量一致（±5%） |
| P2.2 | 增量注册 + 分层放置（rank-major），`body_off` 重写为相对基址偏移 | 24-id 逐位；`[tier]` 日志出现各层字节 |
| P2.3 | 接 `set_cold_expert_priority`（当前 qwen4exp 未接）+ 热度表来源 | 常驻命中率 ≥ 当前值，且不掉 id |
| P2.4 | decode 路径去掉 slot 拷贝与事件等待，未命中直接读 host 地址 | **host 层专家 H2D 字节 = 0**；`[graph] skipped` 消失 |
| P2.5 | PLE 对齐 Strata：页 dedup + 保活读 + issue/collect 时机 | PLE 单步 IO 实测；id 不变 |

**P2.0 闸门**：直读 <4 GB/s ⇒ 停，改 P2b（保留拷贝，只做设备侧决策 + 异步，promote 现有 `NINFER_UPLOAD_ASYNC`）。

### P3 设备侧路由分组 + CUDA graph（3–5 天）

| 步骤 | 内容 | 验收 |
|---|---|---|
| P3.1 | 设备侧 `k_group`：每层一次发射完成分组（照 `q36_engine.cu:746/775-797`） | 每层发射数：1–2 |
| P3.2 | 整步 capture + replay，替换 `model_instance.cpp:2640-2693` 的 `every_layer` 约束 | `[graph] captured`；24-id 逐位 |
| P3.3 | 回落路径：capture 失败仍走非图路径且 id 不变 | 断网重跑不变 |

### P4 发射数压缩与算子融合（2–4 天）

目标 **2,024 → ≤200 次/token**：q/k/v/o + MLP 合并、`swiglu_pair_tail` 并入 gate_up、
共享专家与路由专家同核、按 n 选 kernel（512/640/1536/2048/2560/6144）。

验收：24-id 逐位；nsys 发射计数表；单步 ms。

### P5 100 tok/s 收口（持续）

split-K / occupancy / CPU 核绑定 / 专家预取（把 PLE 的 issue/collect 抽象复用到专家）。
验收：**单流 decode ≥100 tok/s 且 24-id 逐位**（三次取中位）。

### P6 dtype 全覆盖（含 rk 系列，2–3 天）

| 步骤 | 内容 | 验收 |
|---|---|---|
| P6.1 | 矩阵 `{bf16,int8,fp8,nvfp4,k8v4,rk8v4,rk4v4,rk4v4-e8,rk2v4-e8,rk4v2-e8}` × `{短门禁, 2200 前缀}` | 每格两次逐位一致 |
| P6.2 | 补 E8 写侧 oracle（`v9-qwen4exp-register.md` 的 `index 21474` 缺陷） | oracle 通过 |
| P6.3 | qwen4exp 与 Qwen3.5-35B 双模型过矩阵 | PPL 表落账，无未支持 dtype |

### P7 Tokenizer / 聊天模板逐 id 对齐（1–2 天）——35B 转换的前置门禁

**核实结论（本版新增）**：

| 项 | 事实 | 影响 |
|---|---|---|
| 分词器格式 | 35B GGUF：`tokenizer.ggml.model=gpt2`、`pre=qwen4`、248,320 词、247,587 merges、`eos=248046`、`pad=248044`、`clean_spaces=false`、`add_bos=false` | 与 Qwen3.5 同族 BPE，但词表更大 |
| 预切分正则 | 上游 llama.cpp `llama-vocab.cpp:2586-2587` 把 `qwen4` **映射到 `LLAMA_VOCAB_PRE_TYPE_QWEN35`**，其正则与本仓库 `tokenizer.cpp:30 kQwenSplitPattern` **逐字符一致** | **正则无需改**；但 `tokenizer.cpp:59` 是硬等价校验，任何新上游变体都会直接抛错，需保留明确报错信息 |
| 聊天模板 | 220 行 Jinja：`<|im_start|>/<|im_end|>`，角色 `system/developer/user/assistant/tool`，`<tools>` XML 块，`reasoning_effort ∈ {xhigh,high,low,off}`，`preserve_thinking`，媒体 token | 本仓库已支持 `developer`/`tool`（`chat_template.cpp:21,27`、`prompt_layout.cpp:75,77`） |
| **已发现缺口** | `chat_template.cpp:84-88` 允许 `none/minimal/low/medium/high/xhigh/max`，**缺 `off`**；Qwen4 模板要求 `off` | 传 `off` 会抛 `invalid reasoning_effort template parameter` |
| 参考实现差异 | 模型卡称参考分词器为 tiktoken 实现；GGUF 侧是 merges-BPE | 二者必须产出同一 id 串，需**逐 id 对拍**而非"看起来一样" |

| 步骤 | 内容 | 验收 |
|---|---|---|
| P7.1 | `reasoning_effort` 值域补 `off`（与模板一致），保留向后兼容映射 | 单测覆盖 `off` |
| P7.2 | 与参考实现逐 id 对拍：中英混排、代码块、`<tools>`、`reasoning_effort` 四档、媒体占位 | 每个用例 id 串完全相同 |
| P7.3 | 模板渲染字节对拍（含 `Reasoning effort is set to X.` 系统行、`<tools>` 块、think 开合） | 字节级一致 |

### P8 Qwen4-35B-A3B(Q4_K_XL) → `.ninfer`（3–6 天，最后）

| 步骤 | 内容 | 验收 |
|---|---|---|
| P8.1 | 转换器直通：`Q4_K/Q5_K/Q6_K/IQ4_NL`（`QType` 已有对应枚举），`token_embd` IQ4_NL、`output` Q6_K | 张量签名全匹配，量化**内容原样不动** |
| P8.2 | 结构算子补齐：`hc_*`（hyper-connection 4/256）、`indexer.*`（DSA，11 层）、`ssm_*`（30 层）、`*_shexp`、`nextn.*`（加载但不用） | 逐项 oracle 过 |
| P8.3 | 与 llama.cpp 同 prompt 逐层数值对比 + PPL | 偏差在噪声内 |
| P8.4 | 35B 生成门禁 + 性能（对照 27B 同机基线） | id 与 PPL 落账 |

---

## 5. 依赖与未决

| 项 | 状态 |
|---|---|
| git 写权限 | **已放开**（danger-full-access），可提交 |
| 提交余量 | 上次实测 `CommitLimit 144.9 GiB / Committed 144.4 GiB`（仅余 ~0.55 GiB）。P2.1 用 Strata 公式**先算再测**，按实测可 pin 量取值，不做 21.5–32 GiB 的一步到位 |
| 35B 转换时机 | 按本版：P8，最后 |
| MTP | 全程 `--mtp 0` / 不启用；`nextn.*` 仅加载不执行 |

---

## 6. 变更记录

| 日期 | 变更 |
|---|---|
| 2026-12-06 | 初版。修正 4 项：pin 预算改为 Strata 分层+实测；基准 artifact 维持 iq3_xxs-v6；35B 转换推到最后；新增 P7 分词器/模板对齐。 |
