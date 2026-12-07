# Qwen4Exp decode/prefill：Strata 移植、sm89 专项优化与三模型回归计划（v2）

状态：**待执行**（本文件为执行台账；交互版见
`docs/maintainer/qwen4exp-decode-strata-port-plan.html`）

| 项 | 口径 |
|---|---|
| 主目标 1 | 单流 decode **100 tok/s**（10.0 ms/token，**不启用 MTP**），门禁 24-id 逐位不变 |
| 主目标 2 | 4K（4,052 token）prefill **≥3,000 tok/s**（≤1.35 s，A 窗口口径） |
| 基准 artifact | `R:\model\qwen4exp\qwen4exp-iq3_xxs-v6.ninfer`（32 GB，**设计上就是大部分权重放主机内存**） |
| 回归模型 | Qwen3.6-MoE 35B-A3B、Qwen3.8 dense 27B、Qwen4Exp（本机） |
| 结构约束 | **每个模型一个独立执行引擎**，`src/models/<arch>/` 互不影响 |
| 换模顺序 | **先 decode / prefill，最后再转 Qwen4-35B-A3B** |

---

## 0. 本版（v2）相对 v1 的修改

| # | v1 | v2 |
|---|---|---|
| 1 | 只谈 decode | **prefill 是一等目标**：P3 的主机腿消除对 prefill 是同一副药，P7 独立收口 ≥3,000 tok/s |
| 2 | 无回归口径 | 新增 **P11 三模型回归**，并且回归作为每一步的常驻门禁 |
| 3 | 未处理架构耦合 | 新增 **P2 引擎隔离**：把 Qwen4Exp 从 `qwen3_5` 共享执行引擎里拆出去（现状 13 个文件、56 处互相引用） |
| 4 | pin 预算"越大越好" | 照 Strata `min(by_total, by_avail)` + 实测可注册量，取小 |

---

## 1. 核实结论（实测，非推断）

| 项 | 结论 | 证据 |
|---|---|---|
| 仓库根 | `H:\TeleAgentWorks\ninfer-4090-port\ninfer`（末段目录名为 `ninfer`） | `git remote = https://github.com/wljmmx/ninfer.git`，`master @ e479fb504` |
| GPU / CUDA | RTX 4090 24,564 MiB，sm_89；CUDA **13.5.37** | `nvidia-smi` / `nvcc --version` |
| Strata 源码 | `8db8753d5` / 0.1.71 | `H:\TeleAgentWorks\.temp\strata-official` |

### 1.1 Strata 关键机制（已读源码）

- **tier-1 零拷贝**：`hy4_gpu_model.hip.h:823` `load_experts_tiered()` —— "every other expert goes to
  **pinned, device-mapped host memory that the GPU reads directly (zero-copy over PCIe)**. Each
  expert's `body_off` is rewritten as the (wrapping) distance of its final address from `g.d_sec4`,
  so the kernels keep their `sec4 + body_off` addressing and need no change"。
  ⇒ 命中/未命中只是**地址不同**，没有 H2D、没有事件等待、没有 slot 表。
- **分层**：`hy4_gpu_model.hip.h:124-128` `tier 0 device arena / 1 pinned mapped host / 2 host RAM CPU / 3 cold`。
- **预算**：`hy4_gpu_model.hip.h:837-865` `os_tot_res=max(4.5,0.10*lim)`、`os_avail_res=max(3.0,0.06*lim)`、
  `by_total`、`by_avail`，`ram_budget = min(by_total, by_avail)`。
- **建图条件**：`q36_engine.cu:4318` 全驻留才 capture；`:4347 if (E.main_hybrid) E.use_graph = false;`。
- **设备侧分组**：`q36_engine.cu:746 k_group`、`:775-797 k_group_hy`、`:805 k_merge_cpu`。
- **e-NGRAM / PLE**：`ple_reader.hpp` 原文 "…**is never held in RAM**: every row comes from an
  unbuffered 4 KiB read … A token needs 16 rows on 16 different pages … the only time to hide them
  is the embedding plus layer 0. Hence the split API: `issue(rows, n, out)` … `collect(t);`"；
  `ple_reader.cpp` `WAYS = 8`、`LATENCY_RING = 65536`、保活页读。
  ⇒ **不是整表驻留内存**，是"盘上 4 KiB 直读 + 有界行缓存 + 异步 issue/collect"。
  本仓库 `src/models/qwen3_8_flash/ple/row_reader.h` 已是同构。

### 1.2 Qwen4 分词器 / 聊天模板

| 项 | 事实 |
|---|---|
| 分词器 | 35B GGUF：`model=gpt2`、`pre=qwen4`、248,320 词、247,587 merges、`eos=248046`、`pad=248044`、`clean_spaces=false`、`add_bos=false` |
| 预切分 | 上游 llama.cpp `llama-vocab.cpp:2586-2587` 把 `qwen4` **映射到 `QWEN35`**；其正则与本仓库 `tokenizer.cpp:30 kQwenSplitPattern` **逐字符一致** ⇒ **正则无需改** |
| 模板 | 220 行：`<|im_start|>/<|im_end|>`、角色 `system/developer/user/assistant/tool`、`<tools>` XML 块、`reasoning_effort ∈ {xhigh,high,low,off}`、`preserve_thinking`、媒体 token |
| **缺口** | 原 `chat_template.cpp` 白名单允许 `none/minimal/low/medium/high/xhigh/max` 而缺 `off`，Qwen4 模板只认 `off`（无 `none`）⇒ 曾抛 `invalid reasoning_effort template parameter`。**P9.1 已补**：`off` 与 `none` 同为「关闭」并把 `enable_thinking` 钉为 false，模板收到调用者原拼写；单测 `test_reasoning_effort_off_parameter` 覆盖接受/冲突/未知值三态 |

---

## 2. 现状实测（基线）

### 2.1 decode

| 指标 | 数值 |
|---|---|
| 吞吐 | **20.1 tok/s**（49.7 ms/token，三跑 19.9–20.1） |
| 节奏 | `host_submit 48.1–50.7 ms` ≈ `gpu_span 48.9–51.3 ms`，`wait 0.6–0.9 ms` ⇒ host 拉缰 |
| 发射数 | **2,024 次/token**：`ggml::linear` 1632、`mix::up_mma_mix` 776、`routed_swiglu_gate_up` 384、`routed_swiglu_down` 384、`swiglu_pair_tail` 96 |
| 专家常驻 | 24,704 / 73,728（`[pool] SUM entry=40.0 GB slots=45.8 GB ratio=1.14`） |
| 流量 | ≈20 MB/token H2D |
| 图 | 被跳过（`layer needs host fetch`） |

### 2.2 prefill（v13 台账，4K = 4,052 token）

| 口径 | 数值 |
|---|---|
| 战役起点 | 5.7 s / 707 tok/s（wall 12.66 s） |
| 战役终点 | A 窗口 **2.087 s → 1.94k tok/s**；CLI（含权重加载）**3.3–3.4 s → 1.19–1.22k** |
| 战役总结口径 | 2.2–2.5 s / ≈1.6–1.8k tok/s，wall 8.6–10.0 s |
| 窗口构成 | GPU 忙 **1,621 ms** + 空档 **633 ms** |
| 空档归因 | 416 ms 紧跟 `expand_placements`（`ensure()` 8.57 ms × 48） |
| 权重加载 | 1,435 次 H2D × 3 MB ≈ **2,829 ms**（每次约 2.67 ms 固定开销，在 CLI 口径内） |
| 地板推导 | 内核 886.3 ms + 每层主机腿 254,435,328 B ≈ 0.87 s/pass ⇒ ≈2.0 s |
| 已证伪 | artifact 页直接作 DMA 源（pageable → 2.6 GB/s，7.6 s / 532 tok/s）；fill 改专家主序 + 每批可见性屏障（逐位正确但 **−9%**） |

**关键判断**：prefill 的地板由**主机腿**决定（"要 3500 需要内核 ≤1.15 s 且主机腿 ≈0"）。
内核净时台账 **≈1.29 s**（1,605 ms 是 A/B 臂）⇒ 主机腿归零后 ≈ **3.1k tok/s**。
**这与 decode 的 P3 是同一副药**：tier-1 零拷贝同时消掉 decode 的拷贝腿与 prefill 的 fill/upload 腿。

---

## 3. 两条主线的算术

### 3.1 decode → 100 tok/s

- 预算 10.0 ms/token；当前 49.7 ms。
- 48–51 ms 中 ≈24 ms 是提交间隙（`host_submit ≈ gpu_span`）⇒ 先打发射数。
- 单次发射 ≈3 µs 时，2,024 次 ≈ 6 ms（吃掉 60% 预算）⇒ **发射数 ≤400，目标 ≤200**。
- **改判（P5 实测）**：发射地板实测 **4.87 µs**、当前基线口径 **1,115 次/token** ⇒ ≈5.4 ms；
  P5.1 合并后 **971 次/token**，P5.2 轮（`expand_placements` 3→1）同 binary 实测再 **−21.3**
  （925 → 905 次/token）。且发射数不是节拍项（34.3 ms/token = 12.5 kernel + 3.7 H2D
  + 6.7 CUDA API + 18.5 host-blocked + 9 host CPU，**2,604 次 runtime call/token**），
  结构下限 ≈740–860 次/token ⇒ 「目标 ≤200」**撤回**，见 §P5 与
  `docs/maintainer/qwen4exp-decode-launch-fusion.md`。
- 激活权重 ≈1.2 GB/token（3B 激活 × 3.06 bpw）；406 GB/s 有效带宽 ⇒ ≈3.0 ms。
- 剩余 ≈7 ms 给专家未命中、PLE 页读、注意力与发射。
- **闸门**：P3.0 若 BAR1 直读 <4 GB/s ⇒ 停，改 P3b（保留拷贝 + 设备侧决策 + 异步）。

### 3.2 prefill → 3,000 tok/s

- 3,000 tok/s ⇒ 4,052 / 3,000 = **1.35 s**；3,500 ⇒ 1.157 s。
- 目标成立条件：**主机腿 ≈0 且窗口空档 ≤60 ms**（内核 1.29 s）。
- 若主机腿只能减半，按 v13 地板 ≈2.0 s（≈2.0k），**目标不成立**——所以 P7 必须先测后判。

---

## 4. "保留 / 移植"判据（先测后定）

| 机制 | NInfer 现状 | Strata | 初判 |
|---|---|---|---|
| 未命中专家落点 | host→VRAM slot 拷贝 + 事件等待 | 统一地址空间直读 PCIe | **移植**（P3） |
| 每 token 专家决策 | host 侧逐专家发射 | 设备侧 `k_group` | **移植**（P4） |
| CUDA graph | 有 host fetch 就拒建 | 全驻留才建 | **移植条件**（P3 后） |
| 专家热度排序 | `set_cold_expert_priority` 已有，qwen4exp 未接 | `expert_rank[]` 来自 artifact | **接线**（P3.3） |
| PLE / e-ngram | `RowReader` 同构 | issue/collect + 8 路组相联 | **保留**，对齐 dedup/预取 |
| 注意力 / MoE / 线性 kernel | 自有 | 自有 | **A/B 后再定**（P1） |
| prefill 内核 | **比 Strata 快** | — | **保留，不移植** |
| K 量化 / KV dtype | `QType` 已有 K/IQ；KV 已有 10 种含 rk | 无对应 | **保留**，只做验证与补算子 |
| prefill 编排 `pin_cache_complement` | — | 有 | **不移植**（已证伪：窗口缓存语义冲突，且 P5a-1 让 prefill 2× 更慢） |
| 固定 ring 落点 | 与 `slot_of[key]==publish_slots[i]` 冲突 | `prefill.cpp:5805` | **不移植** |
| 6 段式 artifact | V3 `.ninfer` 是唯一产物 | 6 sections | **不移植** |

---

## 5. 引擎隔离（P2）

**现状问题**：Qwen4Exp 与 Qwen3.5/3.6/3.8 **共用一套执行引擎**。

```
src/models/qwen3_5/execution/text.cpp      （3,500+ 行，两个架构共用）
src/models/qwen3_5/config.cpp:412          out.text = Qwen4Exp ? qwen3_8_flash::parse_text_config(...) : qwen3_5::parse_text_config(...)
互相引用：13 个文件 / 56 处 qwen3_8_flash ↔ qwen3_5
  execution/{text,parameters,workspace}  program/{planning/startup, program_impl, storage/ple_state}
  load.cpp / load.h / load/bindings.h / config.cpp
```

**目标结构**：

```
src/models/registry.cpp       架构名 → { 配置解析器, Program 工厂 }（唯一分派点）
src/models/qwen3_5/           仅 Qwen3.5/3.6/3.8
src/models/qwen3_8_flash/         仅 Qwen4Exp（execution / program / load / state / ple 全自持）
```

**三步走**（每步都跑三模型门禁）：

| 步骤 | 动作 | 验收 |
|---|---|---|
| P2.1 | 抽出接口：`ProgramSpec`、`ExpertDecode`、`PleStepWindow` 收敛为虚接口/函数表 | 三模型 24-id、PPL 不变 |
| P2.2 | 搬实现：把 Qwen4Exp 分支搬进 `src/models/qwen3_8_flash/execution/` | `git grep -c qwen3_8_flash -- src/models/qwen3_5` **= 0** |
| P2.3 | 集中注册：`config.cpp:412` 的三元表达式改为 `models/registry.cpp` 查表 | 新增架构只改一处；未知架构报错清晰 |

**风险**：3,500 行搬迁期间性能可能回退——允许回退但**不允许门禁退位**；回退量记入台账。

---

## 6. 执行计划

> 每步产出：**实测数据 + 门禁结果 + 文档更新 + 提交**。
> 提交前缀：`perf(decode):` / `perf(prefill):` / `refactor(models):` / `docs(...)` / `test(...)`。

### P0 基线固化（1 天，含三模型）

| 步骤 | 内容 | 验收 |
|---|---|---|
| P0.1 | nsys 抓单步：kernel 净耗时 vs 发射间隙 | 三跑 tok/s ±3% |
| P0.2 | `NINFER_LINEAR_BYTES=1` 直方图 + 逐层耗时 | 合计对上 2,024 次 |
| P0.3 | **三模型门禁脚本**：qwen4exp / qwen3.6-MoE-35B / qwen3.8-27B，各记录 24-id、PPL、dump、tok/s | 一条命令出全部；基线入台账 |
| P0.4 | prefill 基线：4K 的 (kernel busy, 主机腿, 空档) 三段拆分 | 三段合计 ≈2.087 s |
| P0.5 | 提交 `docs(decode): freeze the three-model and prefill baseline` | 全部门禁绿 |

### P1 内核 A/B 对标（1.5 天）

| 步骤 | 对比 | 判据 |
|---|---|---|
| P1.1 | decode 注意力：NInfer `qsa` vs Strata `qsa_decode_attn.cu` | 同形状/同 dtype µs 与正确性 |
| P1.2 | decode MoE：`mix::up_mma_mix` + `routed_swiglu` vs `s2_expert_grouped` / `native_mmvq` | 另加"每次发射覆盖行数" |
| P1.3 | decode 线性：`ggml::linear` vs 分组 mmvq | 按 n 档（512/640/1536/2048/2560/6144） |
| P1.4 | **prefill 主循环**：NInfer vs Strata `prefill/moe_fused_iq.cu` / `split/src/engine_common.cu` | 只看内核，不比编排 |
| P1.5 | 写 `docs/maintainer/qwen4exp-decode-kernel-ab.md` | 每项标"保留，不移植"或"移植" |

### P2 引擎隔离（3–4 天）

见 §5。验收：`qwen3_8_flash` 在 `qwen3_5` 中计数归零；三模型门禁不变；`registry.cpp` 单一分派点。

### P3 统一地址空间 + 实测 pin 预算（4–5 天，decode 与 prefill 共用）

| 步骤 | 内容 | 验收 |
|---|---|---|
| P3.0 | **先测**：增量 `cudaHostRegister(Mapped)` 可拿多少 GiB；4 KiB/512 KiB/4 MiB 随机读 GB/s；注册耗时 | 闸门：直读 <4 GB/s ⇒ 停，改 P3b |
| P3.1 | 按 Strata `min(by_total, by_avail)` 写 `host_arena_budget` | 预算与实测可 pin 量一致 ±5% |
| P3.2 | 增量注册 + rank-major 分层放置；`body_off` 重写为相对基址偏移 | 24-id 逐位；`[tier]` 日志出现各层字节 |
| P3.3 | 接 `set_cold_expert_priority` + 热度表来源 | 命中率不低于当前值，不掉 id |
| P3.4 | **decode**：去掉 slot 拷贝与事件等待，未命中直接读 host 地址 | host 层 H2D 字节 = 0；`[graph] skipped` 消失 |
| P3.5 | **prefill**：fill/upload 腿改零拷贝，删掉每段 D2D staging | A 窗口的主机腿段实测下降；4K 复测 |
| P3.6 | PLE 对齐 Strata：页 dedup + 保活读 + issue/collect 时机 | PLE 单步 IO 实测；id 不变 |

### P4 设备侧路由分组 + CUDA graph（3–5 天）

| 步骤 | 内容 | 验收 |
|---|---|---|
| P4.1 | 设备侧 `k_group`：每层 1 次发射完成分组 | 每层发射数 1–2 |
| P4.2 | 整步 capture + replay，替换 `model_instance.cpp:2640-2693` 的 `every_layer` 约束 | `[graph] captured`；24-id 逐位 |
| P4.3 | 回落路径：capture 失败仍走非图路径且 id 不变 | 断图重跑不变 |

### P5 发射数压缩与融合（2–4 天）—— **P5.1/P5.2 完成；P5.3 目标撤回**

**P5.1 完成**：q/k/v/o（含 GDN q/k/v/z）四路输入投影合并为**一次发射**
（`linear_group` + `ggml_linear_group_kernel`：warp 逐行、`row_of` 归约与 lane-0 bf16 写回与单矩阵核完全一致
⇒ 逐位相同；decode 默认开，prefill（`T≠1`）不进入，`NINFER_LINEAR_GROUP=0` 回退）。
nsys 40 步实测 **1,084.0 → 940.0 次/token（−144 = 48 层×3）**，映射当前基线 env
（1,115 次/token）即 **971**；`ggml_linear_kernel` 204 → 12 次/token。配对 A/B n=5 全为正
（+0.3 / +2.0 / +2.0 / +3.9 / +4.4 tok/s，中位 32.1 → 36.0；96-id 全部逐位），
`[stage]` `host_submit` 28.1/26.4 → 24.6/24.7 ms、`gpu_span` 28.7/27.0 → 25.1/25.2 ms；
门禁 GATE OK（22.4 / 218.4 / 49.3，PPL 58.1452、dump `e54f9cb14ec24e33`）。
详见 `docs/maintainer/qwen4exp-decode-launch-fusion.md`。

**P5.2 轮完成（本轮，按 census 排序先做 `expand_placements` 3→1）**：一层 gate/up/down 三次
publish 的四张放置表由 `moe_expand_expert_placements_batch` **一次发射**派生（单次调用规则抽成同一
`__device__` 行函数，批量/单发逐位一致；`expert_stream.cpp` 在第三次 publish 后 flush；
`NINFER_EXPAND_GROUP=0` 回退）。同 binary nsys 96 步：**925 → 905 次/token（中位 −2.2%，均值
926.4→905.4）**，`expand_placements` **38.9 → 17.6 次/token（−21.3；swiglu/linear/q5/up_mma/norm
各 kernel 族逐项不变）**；配对 A/B n=5（同 binary 只差 env，96 token）**全为正**：
+2.2/+0.6/+0.4/+0.9/+3.0 tok/s（中位 35.2→36.1，+2.6%；P5.1 历史中位 35.9 与本轮 on 臂同量级 ⇒
只算发射数下降，decode 不劣）；10 次 A/B + 4 次 stage 运行 96-token id 全部与 `pair_1_off.log` 逐位一致；
`[stage]` `host_submit` 26.1/24.7 → 24.9/24.7 ms、`gpu_span` 26.6/25.2 → 25.5/25.2 ms。
新增 op oracle 测试 `tests/ops/test_expert_placements.cpp`（host 独立复述规则：缺席/宿主/池三分支、
表与 stride 两种宿主腿、空目标、runs 上下界；批量 vs 单发逐位）。门禁 **GATE OK**
（qwen4exp 23.0 / moe35b 223.6 / dense27b 49.4，PPL 58.1452、dump `e54f9cb14ec24e33`），
边界审计 **0 violation**。详见 `docs/maintainer/qwen4exp-decode-launch-fusion.md` §3.5。

**P5.2 原名目仍未做（交接）**：`swiglu_pair_tail` 并入 `routed_swiglu_gate_up`（47 次/token），
改动落在 `src/ops/moe/ggml/ggml_experts.cu`，不在本轮写域。

**P5.3「≤200 次/token」撤回（改判）**：单层不可省依赖链 15–17 次 × 48 层 + 每 token 尾部
⇒ 结构下限 **≈740–860 次/token**（不做 CUDA graph）；且发射数不是节拍项
（34.3 ms/token = 12.5 kernel + 3.7 H2D + 6.7 CUDA API + 18.5 host-blocked + 9 host CPU，
2,604 次 runtime call/token）⇒ 发射数不再作为 decode 验收口径，去发射数的正解是 P4.2 CUDA graph。
（原文「2,024」是旧基线，P0 台账当前口径为 1,115 次/token。）

### P6 decode 100 tok/s 收口（持续）

split-K / occupancy / CPU 核绑定 / 专家预取（复用 PLE 的 issue/collect 抽象）。
验收：**单流 ≥100 tok/s 且 24-id 逐位**（三次取中位）。

### P7 prefill ≥3,000 tok/s 收口（2–3 天）

| 步骤 | 内容 | 验收 |
|---|---|---|
| P7.1 | 用 P3 后的数据重算地板：kernel busy / 主机腿 / 空档 三段 | 地板 ≤1.35 s 则可承诺，否则记录差距 |
| P7.2 | 窗口空档：`expand_placements` 的 `ensure()` 8.57 ms × 48 → 预放置/批量 | 空档 ≤60 ms |
| P7.3 | 权重加载 1,435 次 × 3 MB（CLI 口径 2,829 ms）→ 常驻/预注册 | CLI 口径下降 |
| P7.4 | 4K 验收：A 窗口 **≤1.35 s（≥3,000 tok/s）**；给 CLI 口径对照 | 24-id 与 PPL 不变 |

> 若 P7.1 判定地板 >1.35 s，则**如实记录不可达原因**并按实测上界收口（v13 已有先例），不虚报。

### P8 dtype 全覆盖（含 rk 系列，2–3 天）

| 步骤 | 内容 | 验收 |
|---|---|---|
| P8.1 | 矩阵 `{bf16,int8,fp8,nvfp4,k8v4,rk8v4,rk4v4,rk4v4-e8,rk2v4-e8,rk4v2-e8}` × `{短门禁, 2200 前缀}` | 每格两次逐位一致 |
| P8.2 | 补 E8 写侧 oracle（`v9-qwen4exp-register.md` 的 `index 21474` 缺陷） | oracle 通过 |
| P8.3 | qwen4exp + Qwen3.5-35B 双模型过矩阵 | PPL 表落账，无未支持 dtype |

### P9 Tokenizer / 聊天模板对齐（1–2 天，35B 转换前置）

| 步骤 | 内容 | 验收 |
|---|---|---|
| P9.1 ✅ | `reasoning_effort` 值域补 `off` | 单测覆盖 `off`（2026-12-07 完成：白名单+接受/冲突/未知值三态单测全过，见登记表） |
| P9.2 | 与参考实现逐 id 对拍：中英混排 / 代码块 / `<tools>` / 四档 effort / 媒体占位 | 每个用例 id 串完全相同 |
| P9.3 | 模板渲染字节对拍（含 `Reasoning effort is set to X.` 系统行） | 字节级一致 |

### P10 Qwen4-35B-A3B(Q4_K_XL) → `.ninfer`（3–6 天，最后）

| 步骤 | 内容 | 验收 |
|---|---|---|
| P10.1 | 直通 Q4_K/Q5_K/Q6_K/IQ4_NL；`token_embd` IQ4_NL、`output` Q6_K | 张量签名全匹配，**量化内容原样不动** |
| P10.2 | 补齐 `hc_*`（4/256）、`indexer.*`（DSA 11 层）、`ssm_*`（30 层）、`*_shexp`、`nextn.*`（只加载） | 逐项 oracle 过 |
| P10.3 | 与 llama.cpp 同 prompt 逐层数值对比 + PPL | 偏差在噪声内 |
| P10.4 | 35B 生成门禁 + 性能 | id / PPL / tok/s 落账 |

### P11 三模型回归验收（1 天，收口）

| 检查 | Qwen4Exp | Qwen3.6-MoE-35B | Qwen3.8-dense-27B |
|---|---|---|---|
| artifact | `qwen4exp-iq3_xxs-v6.ninfer` | `qwen3_6_35b_a3b.ninfer` | `qwen3_8_27b_v3_gguf_q56.ninfer` |
| 24-id / greedy 输出 | 逐位 | 逐位（P0 基线） | 逐位（P0 基线） |
| PPL | `7.441868` | P0 记录值 | P0 记录值 |
| logits dump | `e7ceb89dff4eb40b` | P0 记录值 | P0 记录值 |
| decode tok/s | ≥100 | 不低于 P0 | 不低于 P0 |
| 4K prefill | ≥3,000 | 不低于 P0 | 不低于 P0 |
| dtype 矩阵 | 10 种 | 覆盖项 | 覆盖项 |

**规则**：任一模型任一格退位 ⇒ 该步不通过，回退或修复后再提交。

---

## 7. 常驻门禁（每次提交前）

```
# qwen4exp
ninfer R:\model\qwen4exp\qwen4exp-iq3_xxs-v6.ninfer --prompt "The capital of France is" \
  --max-new 24 --greedy --kv-dtype fp8 --max-context 2048 --print-token-ids
# 环境：NINFER_UPLOAD_TURNS=8 NINFER_UPLOAD_STAGE=1 NINFER_EXPERT_LAYER_WINDOW=1
#       NINFER_MOE_ROW_BLOCK=64 NINFER_BUDGET_EXPERT_MB=15000
```

| 门禁 | 期望 |
|---|---|
| 24-id | `760 1156 369 9859 264 4145 3296 883 264 328 895 938 5968 1 318 7949 4816 310 381 264 82170 364 328 895` |
| 4K prefill 首 token | `The` + 同一串 24-id |
| PPL | `7.441868` |
| logits dump | `e7ceb89dff4eb40b` |
| ring | `[ring2] artifact=0` |

- **不可加 `--no-thinking`**（加了 id 会变）。
- 性能改动移动任意一个 id ⇒ 无条件回退。
- 同一时刻只允许一个 `ninfer` 进程；每次运行带硬超时；结束断言无残留进程。

---

## 8. 依赖与未决

| 项 | 状态 |
|---|---|
| git 写权限 | 已放开，可直接提交 |
| 提交余量 | 上次 `Committed 144.4 / CommitLimit 144.9 GiB`；P3.1 先算再测，按实测取 pin 量 |
| 回归模型 artifact | Qwen3.6-MoE：`R:\model\qwen3_6_35b_a3b\qwen3_6_35b_a3b.ninfer`；Qwen3.8-27B：`R:\model\qwen3_8_27b_v3\qwen3_8_27b_v3_gguf_q56.ninfer` |
| MTP | 全程不启用；`nextn.*` 只加载不执行 |

---

## 9. 变更记录

| 日期 | 变更 |
|---|---|
| 2026-12-06 v1 | 初版：pin 预算改 Strata 分层+实测；基准 artifact 维持 iq3_xxs-v6；35B 转换推到最后；新增分词器对齐 |
| 2026-12-06 v2 | prefill 升为一等目标（P7 ≥3,000 tok/s）；新增 P2 引擎隔离与 P11 三模型回归；回归成为常驻门禁；P1 增加 prefill 内核 A/B |
