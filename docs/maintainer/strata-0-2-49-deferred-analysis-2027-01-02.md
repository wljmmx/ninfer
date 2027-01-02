# Strata 0.2.49 未实施 / 暂缓项分析与单开建议（2027-01-02）

结论先行：**需要单开的只有少数几项，且都应先做小型门禁测量/需求评估再决定是否实现**；其余属 N/A（ninfer 没有对应机制或为 q4_lite/HIP/sm120/Hy4 专属）、无挂接点或低优先，不建议单开。另有 2 个非清单的修复/验证小任务建议单开。

## 0. 总览

| 分类 | 项 |
|---|---|
| 建议单开（先门禁/评估，通过后再实现） | 370、377、DFlash2 overlap（0058/0065）、Q8 TC 家族（0072/0076/0079/0082/0084；0053 排除） |
| 可单开的小/中型候选（先收益测量再排期） | 344、309、119、306、339 |
| 不单开（N/A / 无挂接点 / 低优先，归档） | 305、0328、179、189、373、307、049、066、075、079、080、083、120、166、186、0053、0064、0076、0078、0081、0084、0071、0102、0593、0631 |
| 建议单开（非清单，修复/验证类） | `tests/test_expert_cache_per_bank.cpp` 过时断言同步；DSV41 GPU 逐 token 对齐 + service 端到端 |

## 1. 建议单开的项（先门禁/评估）

### 1.1 370 `d871a7ac3` — 全驻留后释放冗余 host 专家 arena（建议单开，先测量）
- 现状：未实施。host 专家 arena 由 `HostExpertResidency`（`std::shared_ptr`）持有，`ExpertStream`（raw 指针 + weak_ptr）与 `ExpertCache::attach_arena`（非拥有指针）长期借用；`HostExpertResidency` 无“释放 arena / 改绑文件源”API（只有 `close_for_ring`），也没有在途 lease/借用的排空计数（080 的 `any_loan` 机制 ninfer 没有）。
- 为什么要单开：实现需 ExpertStream / ExpertCache / HostExpertResidency / ExpertArenaSource 四方同时改绑并排空在途上传/借用/预取，风险高（触及运行时核心），且收益只在“全部专家能放得下 VRAM”时出现；默认 4090 q4native（19.5GiB 权重 + 预算 18432 MiB）并非 100% 驻留，不触发。收益是释放 host RAM，不是提速。
- 建议：先单开 Phase 0 测量（0.5 人日）：在目标机/目标工件统计 `all_experts_resident()` 触发比例、可释放 host 字节、首 token/启动回退成本；若默认场景不触发则关闭。若通过，再立实现任务（M–L，约 2–4 人日）：`NINFER_RELEASE_RESIDENT_ARENA=1` 开关隔离 + 在途 lease 排空 + 惰性文件源改绑 + host 释放日志。
- 优先级：P3；与 080（预填借用专家槽保留 pinned host arena）相互关联，应一起设计。

### 1.2 377 `799dd807c` — spill 直写 SSD + restore guard（建议单开需求评估，不建议直接移植）
- 现状：未实施。上游改的是 Strata `conversation_spill.hpp` / `generate.cpp`（+348 行：chunked 直写流、`SessionKvSource`、`put_with` 模板重构、`guard(serial)` 条目驱逐保护）。ninfer 对应物 `src/core/kv_spill_file.{h,cpp}` 是“页组 extent 槽位”存储，`try_write(std::span<const std::byte>)` 要求数据已在 host 内存；已有创建时容量+2 GiB 余量准入（`kSpillDiskHeadroomBytes`）和 sparse 增长 guard（`check_ssd_growth`），但没有 `SessionKvSource` 直写流，也没有会话条目级 guard（ninfer 无 Strata 会话缓存条目）。
- 为什么要单开：ninfer 没有可直接挂接的组件；完整实现属于新功能（KV 源抽象 + 条目保护 + 失败不登记），非移植；直接影响 KV 溢出 SSD 的写入内存峰值与恢复期间驱逐竞争。也涉及既有 SSD 余量标准（不得擅改默认显存/内存预留标准）。
- 建议：先单开 0.5 人日需求/可行性评估：明确具体问题（spill 写盘时的 host 拷贝/峰值、restore 期间条目被驱逐、失败条目残留），有可复现场景再立项实现（M–L，约 3–6 人日）；无场景则关闭。优先级：P3。

### 1.3 DFlash2 overlap：0058 `f90b0d333` / 0065 `d5f9ea715`（建议单开测量门禁）
- 现状：暂缓。ninfer 的 DFlash2 drafter 为 eager 发射，无 spec context CUDA Graph，也无 Strata 的 `SpeculativeController`/`DraftCopy`（0065 的控制器/JSON 重写在 ninfer 永远 N/A）。实现需要新增 spec context 图捕获（T≤16/32）、与 verifier/head 的 stream/event 依赖及 pending 状态同步，依赖 Strata `generate.cpp` 的 B2/B3 分阶段调度，属 ≥3–5 人日的中大型工程；`docs/maintainer/strata-0-2-47-q8-tc-dflash2-eval.md` 已把 `STRATA_DF2_WIDE_COMMIT_GRAPH`/`STRATA_DF2_FORK_2ND` 归为 sm_120a QSA/NVFP4 族并注明不适用。
- 建议：单开 0.5–1 人日门禁测量：用 `NINFER_DFLASH_TIMING=1` / `NINFER_DFLASH2_SUBPHASE_TIMER` 测 DFlash2 drafter context forward 占单轮墙钟比例与轮耗时拆解；同时满足 ① drafter forward ≥ 20% 墙钟 ② 预估 e2e ≥ +5% 且 acceptance 率不降 才进入实现；若立项只做 0058 的 T≤16 最小原型先验证收益。优先级：P2（先测量，不满足不排期）。

### 1.4 Q8 TC 家族：0053/0072/0076/0079/0082/0084（建议单开 Phase 0 数据门禁）
- 现状：ninfer 没有 `q8_tc_exact_v2` 本体（grep `q8_tc_exact|Q8_TC_V2|Q8_SOA|vhead_bitplane` 零命中）；六条全部依赖它。0053 主体是删 Strata 自有 planner/CompiledEngine 重构且依赖 `vhead_bitplane`，ninfer 永久 N/A；0072 是 Q8_0 draft head 路由到 exact v2（需先有本体）；0076 是 Ring3/Split-K 性能档；0079/0082 是大型新内核/SoA 族；0084 的 DraftPolicy/lookup EMA 在 ninfer 无对应物，Wave6 hooks 依赖 0082；其中 NVFP4/Blackwell 部分 N/A。
- 建议：单开 0.5–1 人日 Phase 0 数据门禁：在 sm_89 目标上用现有 batch/MTP/T 分布样本统计 Q8 矩阵在 T=5..16 与 T=9..64 的调用占比与 decode 墙钟份额；只有 Q8 head/GEMM 在 decode 墙钟中达到可回收门槛（建议 ≥5% e2e）才进入 Phase 1。若通过，顺序：0072 最小 exact v2 本体（T=5..16，3–5 人日）→ 0076 Ring3/Split-K → 0079/0082 → 0084；每步 0-ULP 对拍 + acceptance/e2e 净增 ≥5%。不通过则关闭。优先级：P2（先测量）。

## 2. 可单开的小/中型候选（收益明确再排期）

| 项 | 上游 hash | 内容/规模 | 单开建议 |
|---|---|---|---|
| 344 | `6a7ee5ec8` | 批量 PLE key/query RMSNorm 与门控物化合并为一次网格启动（需改 `src/ops/ple/*` CUDA 内核，S/低风险，但需逐位对拍 + GPU 验证） | 可单开小型任务；先测 batch PLE 路径在目标工作负载中的占比，再决定排期 |
| 309 | `b8e962dfd` | Qwen4 HC Q8_0 down/up 直驻留、prefill 按需反量化（`parameters.h` 驻留生命周期，M/中，需 GPU 数值对拍） | 可单开独立任务；先测省下的副本显存/预填充收益，再排期 |
| 119 | `8bdf26f57` | Q8_0→FP16 反量化内核（sm_70+，`STRATA_DQ_FAST`，逐位对拍；新内核 + 运行时 + 对拍基线，S–M/低-中） | 可单开；先测 Q8_0 反量化在 decode 路径的耗时占比（大概率需要端到端 A/B 才能证明收益） |
| 306 | `77fb966b5` | 弹性 VRAM 收缩/增长后刷新 prefill-head-alias 借用边界并重建 prefill 工作区（L/高，涉及 `ggml_native_*`、`expert_stream*`） | 可单开但仅当弹性 VRAM 重配路径在目标场景启用；需先确认触发条件与收益 |
| 339 | `cc35f83b5` | 单卡 batch MTP 短追问原地读取（≤1024 新 token，每窗≤2 token；L/高，改 batch MTP 调度与检查点边界） | 可单开评估；先测 batch MTP 场景收益与使用频率，否则不排期 |

## 3. 不单开的项（归档）

| 项 | 结论 | 依据 |
|---|---|---|
| 305 `0a9860c34` | 不适用/已具备 | ninfer 无 `kvg_top/part_slots` 借位机制；QSA stream 槽位按 `max_context` 推导并有既有准入 |
| 0328 `f9d15a26f` | 不采纳（N/A） | ninfer 无 `Verifier`/`nf_mask_` 逐行 NaN flags（A20）；无 `DraftPolicy`/`declined_`（D3）；无 `auto_kv_spill`/`plan_auto_kv_spill` 规划器（A7） |
| 179 `64b74b56d` | 不实施（N/A） | 属 `#ifdef STRATA_Q4_LITE` 会话缓存策略；ninfer 无 side-request 分类、无会话缓存/长度概念，`retained_quota.h` 只是 checkpoint 前缀 LRU；随将来 q4_lite 会话缓存移植再评估 |
| 373 `63f65fe75` | 不实施（随 179） | `plan_side_hold` 侧请求前缀保留，与 179 同族；ninfer 无 `side_preserve` |
| 189 `5dad50732` | 不实施（仅结论） | ninfer 无 `slot_mtp_rows`；q4_lite batch MTP 专属可空回退槽防护 |
| 307 `e347c8068` | 不实施（无对应开关） | ninfer 无 `prefill.yield`/`prefill_yield` 特性，无从“改默认门控”；引入属新功能不移植 |
| 049 `f9e0deb6b`、066 `ecf97b086`、075 `99008f858`、080 `259000d9e`、083 `babcfccb8`、120 `ad19a3964`、166 `e673e1acf`、186 `6f4eb59ce` | 不实施 / N/A | q4_lite CUDA/HIP/RDNA2/TP2 专属、q4_lite pin/loan 语义、q4_lite 运行时状态机、DFlash2 bitplane sm80+ 专属等，ninfer 无对应机制 |
| 0053 `ef4be8dd5`、0064 `bab18e905`、0076 `1354e1e51`、0078 `14aee6ba0`、0081 `84576583c`、0084 `d12889f91`、0071 `513c633fe` | 不单开（与 1.4 归档） | 0053 永久 N/A；0064/0071/0078/0081 为 sm120 专属或已评估不排期（L39 死工作剪枝已 opt-in 落地，残余不排期）；0076/0084 依赖 Q8 TC 家族（随 1.4 门禁）；0058/0065 之外的 sm120a/NVFP4 部分 N/A |
| 0593 `de8e8dd1a`、0631 `6fb77d43b` | 不单开（研究候选） | hy4 Ampere/Ada 模块，需先证 Qwen4 适用性；目前无适用性证据 |
| 0102 `e93a95ef5` | 不单开（低优先） | `probe_pcie_h2d_gbps` 的 ASPM 唤醒仅笔记本 WDDM 概念有价值，桌面 4090 收益小；待真机复现再开 |

补充：0082 条在旧账本为 Q8 SoA 族，随 1.4 Phase 0 门禁一起决策，不单独开。

## 4. 非清单、但建议单开的修复/验证任务

1. **同步 `tests/test_expert_cache_per_bank.cpp` 的过时断言**（0.5 人日，测试类）：HEAD 预存失败，非本次改动回归。`e71def864` 把连续 GGML 银行默认改为 seat borrow，`expert_cache.cpp` 构造逻辑未回退；测试仍断言等字节布局（宽银行恰 1 槽）。实测显式 `NINFER_EXPERT_SEAT_BORROW=0` 后在 shrink 断言仍失败（“the shrink did not drop the wide bank's run”），说明 resize 语义也变了。建议按当前默认语义重写期望（并保留一条 `NINFER_EXPERT_SEAT_BORROW=0` 的旧布局用例），避免长期红灯。
2. **DSV41 GPU 逐 token 对齐 + service 端到端验证**（0.5 人日，上线前）：本轮完成了树校验、构建、ctest 5/6 与 service Python 单测 80/80，但尚未在 GPU 上做逐 token 对比与 service `/health` 端到端（应报 build `3a78c82f1`）。`ds4_mv_arch_test` 为上游陈旧断言（非本仓库引入），可记为上游已知失败或在 ctest 排除。

## 5. 可直接建任务清单

| 优先级 | 任务 | 规模 | 门禁/验收 |
|---|---|---|---|
| P2 | DFlash2 overlap 收益门禁测量（0058/0065） | 0.5–1 人日 | drafter forward ≥20% 墙钟、预估 e2e ≥+5%、acceptance 不降；不满足则关闭 |
| P2 | Q8 TC 家族 Phase 0 数据门禁（0072/0076/0079/0082/0084） | 0.5–1 人日 | Q8 head/GEMM 在 decode 墙钟占比 ≥5% 可回收；通过后按 0072→0076→0079/0082→0084 |
| P3 | 370 host 专家 arena 释放收益测量 | 0.5 人日 | 默认场景 `all_experts_resident()` 触发率与可释放 host RAM；通过再立实现（M–L） |
| P3 | 377 spill 直写 SSD + restore guard 需求评估 | 0.5 人日 | 明确要解决的场景与收益；不改变既有 SSD 余量准入标准 |
| P3 | 344 / 309 / 119 / 306 / 339 候选评估（各 0.5 人日） | 小–中 | 各自收益测量（热路径占比/显存/预填充）通过再排期 |
| P3 | `test_expert_cache_per_bank.cpp` 过时断言同步 | 0.5 人日 | 测试按当前 seat borrow 默认语义通过 |
| P3 | DSV41 GPU 逐 token 对齐 + service 端到端 | 0.5 人日 | 逐 token 与 v0.2.40 基线一致；`/health` 报 build `3a78c82f1` |
