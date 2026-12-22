# Strata 0.2.37 源码核实：ninfer 移植与对比计划

- 日期：2026-12-22；状态：**计划/研究，不是代码移植，不含默认变更**。
- Strata latest snapshot：`H:\TeleAgentWorks\.temp\strata-latest-7c98495a\Strata-7c98495a367b22cd968bb46f0a474058dbaf377b`（`7c98495a`，2026-12-21）；previous `strata-official` HEAD `1503ce9f3`。
- ninfer：`H:\TeleAgentWorks\ninfer-4090-port\ninfer`，HEAD **`308b8ce64`（final3）**。
- 输入证据：`.temp/strata_audit_qwen4.md`、`.temp/strata_audit_generic_flashnext.md`、`.temp/strata_generic_task14_review_notes.md`、`strata-release-0.2.37.md`、`strata-pr10502.md`、`strata-0.2.37-overhaul.patch`，以及 `docs/maintainer/qwen4-a3b-release-notes.md`、`qwen4-qsa-sparse-gqa-occupancy-redesign.md`、`fp8-coverage.md`。
- 本计划由 `strata-qwen4-audit` 主笔；`strata-generic-audit` 已做交叉核对，下文已纳入其对 q4native/e2/Flash-Next 适用面的更正。**本任务只写 docs，没有 GPU/build/runtime 改动。**
- 口径：“源码核实”只确认路径、调用点、默认/opt-in 条件和数据面；“收益”凡未在本机测过，都是 Strata 自述或假设，不是我们的结果。**外部 Strata 数字只做假设来源，不作为我们的验收目标或 gate。**

---

## 0. 决策摘要

1. **0.2.37 的 4090 头牌数字不是我们的目标数字。** 4090 `Compact-v3` 的 2.24×/1.92× 是 `.strata` Q4S、Linux、`--kv int8`、DF2 的整栈成绩；不是 `.ninfer`，不是 GGUF。大增量主要来自 Q4S/q4_lite、Qwen4-35B 的 512 几何（`n_ff=512`）、QSA/GEMM 内核；不能外推到 q4native/precision/e2 或 Qwen4Exp。
2. **真正 shared-core、默认开、且能碰到我们 host-tier 的只有五类**：`CpuMoeMissPool`+PCIe share、自动 KV-spill/host pin ceiling、layer-major pp-pool 自动（重 spill+multi-chunk）、prompt-warm+零阻塞晋升、PLE 4-way→8-way LRU。它们都不是 4K 单 chunk 的端到端银弹；我们自己的 4K 瓶颈仍是 upload wait/拷贝背压与 kernel 本身。
3. **q4native 在 final3 有 host expert tier（task-16 更正，之前“无一般 host tier”的判断作废）。** 干净、无 recipe/无 profile 运行 `.temp/bench-regress/continuous/final3b_clean4k.err:62,78,83,89` 显示：family default 19000 MiB expert budget；`[ctl] host tier: mode=pinned payload=5440 MiB`；`[experts] pool=16986MiB host=0 arena=5440MiB`；`[experts] host tier slots=8160`；recipe 矩阵 `mx_qwen4_q4native_4k_c1.err:97,110,114,122` 有 pool=15977、pinned 19000 MiB、host slots=31447。源码：`NINFER_BUDGET_EXPERT_MB` 默认 19000（`model_instance.cpp:3871`），host tier 在 `short_pool` 时建（`:996-1008,1392`）。`[experts] host=0` 只表示没有 `HostExpertReader`，不是没有 host tier；`HostExpertReader` 由 `NINFER_EXPERT_HOST`/`expert_host_copy` 单独决定（`:2498-2500,313-318,574`）。**因此 q4native 可以用 host-tier 通用项（auto-KV、prompt-warm/adaptive、CpuMoeMissPool）；不要再说“无 host tier/全驻留”。** WDDM 仍可缩 pool，pool_frac/非驻留比例必须量；q4native 的 kernel 收益仍是单独一条线。详见 task-16 文档（`docs/maintainer/runtime-spill-state-capability-2026-12-22.md`，由 task-16 落盘；落盘前以本节与日志/source refs 为准）。
4. **e2 不是 GGML K-quant。** e2 是 native per-expert `q4_g64/q5_g64` stream：30,720 个 per-expert 对象，host complement **10,800/30,720 = 35%**（release notes `:1034-1053,1074`；`model_instance.cpp:3369-3377` 明写）。因此：
   - `CpuMoeMissPool`/CPU split **相关**（e2 已有 CPU split 半路径）；
   - prompt-warm/zero-stall **不适用**（e2 = adaptive false/no static seats，release notes `:44-46,248-249`）；
   - layer-major **不自动触发**（35% < 55% 门槛；只能显式开启/另议）；
   - PLE LRU 对 e2 适用（共享 RowReader）。
5. **Flash-Next（Qwen4Exp）**：v6 IQ3_XXS 约 70.59GiB、48 层（36 linear+12 QSA）、512 experts/top-10、PLE 27.5GB iq4_nl host tier；v5_e2 约 115.4GiB native q4/q5/q8，带 vision+MTP+DFlash2。**当前 adaptive gate 只允许 q4native/precision**（`model_instance.cpp:2856-2858`），所以 prompt-warm/zero-stall 对 Flash-Next 还吃不到；layer-major 只在 32K+ 多 chunk 且重 spill 触发；4K 当前实测 4052 token = 4050+2 chunk（`<2*chunk`，不会 layer-major）。**4K 的 2.5k tok/s 没有可套用的 shared-core 直接加速项。**
6. **下一步顺序（详见 §3–§5）**：先做零代码/无 GPU 验证（`T1`：已有 CPU-leg env A/B、layer-major union-vs-sum 字节模拟、q4native/Flash-Next 适用面、auto-KV 算术），不要先写 runtime。通过后的第一批代码候选是 **prompt-warm+zero-stall（precision 先行，q4native 并行 A/B）**、**PLE 8-way LRU（全 PLE、最小改动）**、**W8A8 dense prefill（独立、需数值合同）**；CPU-miss 与 layer-major 按各自验证门决定是否进入。

---

## 1. 已核实的变体事实（用于所有适用性判断）

| 变体 | 权重/执行现状（源码/文档） | 当前关键数字（final3） | 关键 gate |
|---|---|---|---|
| **q4native** | fused resident-expert 基础（native groupwise int8 + QSA streaming）+ **final3 有 host expert tier**（task-16 更正）：clean 19000MiB budget、pinned payload 5440MiB、pool 16986MiB、host slots 8160（`.temp/bench-regress/continuous/final3b_clean4k.err:62,78,83,89`）；recipe pool 15977、pinned 19000MiB、host slots 31447（`mx_qwen4_q4native_4k_c1.err:97,110,114,122`）。`model_instance.cpp:3871` 默认 `NINFER_BUDGET_EXPERT_MB=19000`，`:996-1008,1392` 在 `short_pool` 时建 host tier；`[experts] host=0` 仅表示无 `HostExpertReader`（`expert_host_copy`/`NINFER_EXPERT_HOST` 另由 `:2498-2500,313-318,574` 控制）。adaptive gate 含 q4native；pool_frac/非驻留比例需量；WDDM 可缩 pool | 4K C1 serve pp 4140 / dec 52.6；canonical clean pp 12380 / tg185；32K pp 7450 / dec 54.1；262K pp 7690 / dec 52.1，cold 34.08 s；20.1 GiB resident-expert 基础 | 24-id `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`；PPL 0.161607/1.175399 |
| **precision** | GGML K-quant experts + host tier；static seats + GGML host-leg；adaptive default（启动 seed prior，`ad35a24eb`）；WDDM 下 free 仅 ~228–248 MiB（262K） | 4K pp 1030 / dec 94.6；32K pp 3200 / dec 89.6；262K pp 1280 / dec 80.1，cold 206.88 s；host ~12.6 GiB free | 24-id `760 1156 369 30506 1092 7701 310 381 449 23513 5020 883 2548 286 2414 2512 328 48 16451 19 12 18 20 33`；PPL 0.163670/1.177825 |
| **e2** | **native per-expert q4_g64/q5_g64** stream（30,720 对象）；host complement 10,800/30,720 = **35%**；CPU split 已有；no static seats/adaptive（`model_instance.cpp:3369-3377`；release notes `:44-46,248-249`）；QSA streamed 默认关 | 4K pp 1190 / dec 56.5；32K pp 1810 / dec 54.3；262K 矩阵未完成；startup ~35–38 s | 24-id `760 1156 369 30506 1092 7701 310 381 449 23513 5020 593 3274 4108 883 2548 286 2414 3376 48 16451 19 12 18`；PPL 0.161579/1.175366 |
| **Qwen4Exp / Flash-Next v6 IQ3_XXS** | 70.59GiB；48 层（36 linear+12 QSA）；512 experts/top-10；host tier；PLE 27.5GB iq4_nl；无 MTP/DFlash2；adaptive 被 `model_instance.cpp:2856-2858` 排除 | 4K ≈2.5k（249 默认化后；4K 4052 token = 4050+2 chunk）；32K 210.5 tok/s（249 前，未复测）；262K free ~96.3 MiB；4K pass 约 23–32GB H2D，upload wait 仍 ~11–19 ms/layer | **无 24-id golden**（既有 limit）；用 canonical/PPL/确定性重复 + 既有回归；不能编造 gate |
| **Qwen4Exp / Flash-Next v5_e2** | 115.4GiB native q4/q5/q8；含 vision+MTP+DFlash2；host tier；既有 DF2P 自有实现 | 见前；4K prefill 瓶颈相同；262K 容量紧 | 同上；DFlash2 参考项不影响数值合同 |

**结论**：precision 是 prompt-warm/zero-stall/auto-KV 的第一对象；**q4native 在 final3 也有 host tier，应该与 precision 一起纳入 prompt-warm/zero-stall/auto-KV/CPU-miss 的候选**（其 4K/kernel 收益仍另算）；e2 是 CPU-miss/PLE 的对象；Flash-Next v6 是 CPU-miss/layer-major/auto-KV/PLE 的对象；q4native 的 kernel 研究表（QSA/GEMM/HC/DFlash2）仍保留。

### 1.1 已核实的关键门槛（直接决定是否适用）

- **CPU-miss（Strata）**：`pool_frac<0.99` 触发；100% resident 时 0 线程；只用于 decode/verify/batch，不作用于 4K prefill（`cpu_moe_pool.hpp:9-11,21-34`；`generate.cpp:19606-19645,19757-19824`）。**q4native 在 final3 有 host tier（task-16；见 §0 第3条），因此也可作为 CPU-miss 候选**；precision/e2/Flash-Next 同样有 host tier（e2 是 native per-expert stream；Flash v6/v5_e2）→ 适用。
- **CPU-miss（我们已有）**：默认 off；必须同时 `NINFER_CPU_PATH_POLICY=on`（`cpu_path_policy.h:106`，仅 `on/1`）与 `NINFER_CPU_LEG_ACT=on`（`expert_stream.cpp:5336-5340`，仅精确 `on`）才 actuate。**已有负 A/B：6.38 → 5.75（policy on/actuator off）→ 2.48 tok/s（both on），1389/~1550 层答“half”**（`expert_stream.cpp:5329-5335`）。这是红线：不得把 Strata 的 4.9× 当作我们的预期，必须先 env-only 验证现有 leg。
- **layer-major 自动（Strata）**：`prefill.cpp:13643-13667`；需 `n >= 2*chunk`（:13646）、单 stage、未显式设 env、`non_res*100 >= total*55` 且 `spilled >= 4000 MiB`（:13666）；auto-enable 在 :13674-13690，super-chunk 32768。**prefill only，不是 decode**。我们 4K 实测 4052<2*4050 → 不触发；e2 35% <55% → 不自动；**q4native final3 有 host tier，clean host slots=8160（按 30,720 个矩阵口径约 26.6%）<55% → clean 不自动；recipe host slots=31447 的口径需 task-16 核对**；precision/Flash-Next 重 spill 的 32K+ 才是对象。
- **auto KV-spill（Strata）**：默认 ON（`STRATA_KV_AUTO_RESIDENT=0` 才关），候选 resident 环 65536/32768/16384/8192/min，host pin ceiling 计入 cgroup/WDDM commit/DXGI shared budget/AMDGPU TTM；单卡、auto cache、有 QSA；不是 UVA 带宽魔法（`kv_auto_spill.hpp:36-39,44-117,176-378`；`generate.cpp:9361-9617`）。我们的 KV 是自有 host tier/stream/controller，不是 UVA `--kv-resident` 环，不能照搬；增量是 ceiling 算术 + 联合候选评估。
- **prompt-warm（Strata）**：`seed_usage_from_prefill`（`async_promo.hpp:81-96`）归一化、weight=.5、单专家 cap +6；在 prompt 后 window 0 前调用（`generate.cpp:21338-21361`），`STRATA_ADAPT_PROMPT_WARM=0` 关。**e2 无 adaptive；Flash-Next 被 gate 排除；q4native 在 adaptive gate 内且有 host tier（task-16）→ 与 precision 一起作为候选**；先 precision，再 q4native A/B，e2/FlashNext 不动 gate。
- **zero-stall 晋升（Strata）**：`async_promo.hpp:34-135`（heat-density、1.25 滞回、min_heat=2、2 轮 cooldown、smooth swap 192→96/64/32）；`generate.cpp:20170-20182,20293-20438`（`STRATA_ADAPT_ZERO_STALL` 默认 on，仅 adaptive on + pinned source + 非 adapt_async/overlap + 非 deterministic）。我们 adaptive 只在 idle 边界做 static seat；无 window 级 async 预算/cooldown；需要结构改造。
- **PLE**：Strata `src/ngram/ple_reader.cpp:34-90,499`（8-way 真 LRU、`kMaxPrefetch` 32、软件预取、n≥2048 并行）；共享 `kernels/ngram.cpp:52-68,252-303,975-1130`。我们 `src/models/common/text_arch/ple/row_reader.cpp:101-104` 是 `CacheSet{array<CacheEntry,4>; uint32_t next}`，`:325-330` lookup 不 touch，`:332-339` `next++ % ways` 是 round-robin/FIFO；**所有 PLE 用户（含 q4native/e2）共享此 reader**，可做独立小改，不改算术。
- **W8A8 dense prefill（Strata）**：`src/prefill/gemm.cu:107,2414-2590`，per-row symmetric INT8，`run_w8a8_f16`/cuBLASLt；T≥16、beta=0、需 scratch；INT8 权重缓存默认上限 3GiB，但每个矩阵要求 `free_vram > entry + 3GiB`（:2455-2458）；非 bit-exact。它操作的是 Strata `W_blocks`（ggml 类型），不是我们的 native dense；我们 35B dense Q8 目前 A16，`fp8-coverage.md` 明说 47.9% FLOPs 无 A8 入口；已有 W4A8 为 Q4/Q5/27B 形状提供 int8 MMA。
- **QSA Ada 默认**：`nv_defaults.cpp:192-201` 为 `AD102_QSA=1,AD102_OPT=1,NV8211=1`；`qsa_select.cu:4332`（nq≤8）、`:4554,4633`（TC v2）、`:5321,5354`（wide v2/512 topk/AD102 262K 路径）；`PA_I8_TR`（`qsa_prompt_attn.cu:2326,7446`）只接受纯 INT8 K+V（不支持 rk4v4 hybrid、fp8）。`AD102_OPT` 是 GGML K-quant dense GEMV；对我们无用。QSA 选择/router 思路是 kernel 研究项，不是可直接抄。
- **VHEAD**：`kernels/vhead_bitplane.hpp:1-33`（头文件注释仍只写 Q8_0/Q6_K，已滞后）、`src/kernels/cuda/vhead_bitplane.cu:1002-1005`（实现支持 `Q8_0/Q6_K/Q4_K/Q5_K`）、`nv_defaults.cpp:209` 默认开（≥22GiB）；T≤16，精确 greedy argmax。**我们 v6 / 35B 各线路的 head 是 q5_g64（generic audit 核对；q4native 旧文档亦同）**，原 kernel 全部不适用；只有“hi+lo+残差 L2 上界”的算法可在做完 head 耗时 profile 后再评估，列为研究项。

---

## 2. 候选的变体适用性（先看这张表）

图例：**●** 直接适用/相关；**◐** 有条件/需要先验证或新接口；**○** 不适用/仅研究；**—** 不相关。

| 候选（§3 ID） | q4native | precision | e2 | Qwen4Exp v6 | Qwen4Exp v5_e2 | 说明 |
|---|---:|---:|---:|---:|---:|---|
| R1 prompt-warm usage | **●**（final3 host tier + adaptive gate） | **●** | ○ | ○（adaptive gate 未开） | ○ | precision/q4native 都是现成 host-tier adaptive 对象；e2/FlashNext 需先改 gate |
| R2 zero-stall 晋升 | **●**（host tier） | **●** | ○ | ○（gate） | ○ | 同上；需 window 级自适应改造 |
| R3 W8A8 dense prefill | ◐（native dense；需新路径） | ◐ | ◐ | ◐（4K 目前 upload-bound，优先度低） | ◐ | 只 prefill T≥16；非 bit-exact；需 headroom/数值合同 |
| R4 CPU-miss + PCIe 校准 | **●**（final3 host tier；需实测） | **●** | **●**（35% host complement，已有 CPU split） | **●**（host tier；先 env A/B） | **●** | decode/verify/batch；不是 prefill；已有负 A/B 红线 |
| R5 layer-major pp-pool | ◐（host tier 存在；是否≥55% 需量） | ◐（非驻留% 需量，需≥55%） | ○ 自动（35%<55%；显式另议） | ◐（32K+ 重 spill 才触发） | ◐ | 4K 不触发；huge effort |
| R6 auto KV-spill + host ceiling | **●**（长上下文/WDDM；host tier 存在；4K 无收益） | **●**（我们已有 host KV 增量） | ◐（e2 的 QSA streamed 默认关，见 `model_instance.cpp:3920-3922,3948-3953`；仅条件性） | **●**（262K free 96MiB；最有对象） | **●** | 我们的 KV 不是 UVA 环；只借预算/候选/ceiling |
| R7 PLE 8-way LRU | **●** | **●** | **●** | **●** | **●** | 共享 RowReader；runtime-state，bit-identical |
| R8 QSA AD102/NV8211 | ○（kernel 研究） | ◐（QSA kernel 研究） | ◐（QSA 共用） | ◐（12 QSA 层） | ◐ | 数据布局/selector 不同；无本机证据；P2 |
| R9 VHEAD q5_g64 概念 | ○（head q5_g64，不直接） | ○ | ○ | ○ | ○ | 只可做算法 PoC；无 head profile 不动 |
| R10 HC_BF16TC | ○（q5 HC） | ◐（仅若 BF16 HC，需核 artifact） | ○（q4/q5） | ○/未核 | ○/未核 | 仅 precision BF16 HC；非 P0 |

> **不要读错**：Qwen4Exp 的 adaptive gate 是 `selection.variant == "q4native" || "precision"`（`model_instance.cpp:2856-2858`，另有 `:2682`）；e2 的 no-adaptive 是 release notes `:44-46,248-249` 的口径，不是我们推断。**q4native 在 final3 有 host tier（task-16；见 §0 第3条/§1）**，此前 `host=0` 只说明没有 `HostExpertReader`，不能据此当作无 host tier；其 host-tier 通用项必须按本表重新纳入 A/B。

---

## 3. 排序候选（精确 source refs / call sites）

> 排序是**决策顺序**，不是“预期倍数”。R1/R2 是低风险先验；R3 是 35B prefill 的通用大项；R4/R5/R6 由零代码验证决定；R8–R10 是研究项。每条在 §4 有 A/B 与 gate。

### R1 — prompt-warm 路由→adaptive usage（precision 先行）

- **Strata 源码**：`engine/include/strata/core/async_promo.hpp:49-53,81-96`（`seed_usage_from_prefill`: uniform 归一、weight=.5、max_add=6）；`engine/src/program/generate.cpp:20179-20181`（`STRATA_ADAPT_PROMPT_WARM` 默认 on）、`:21338-21361`（prompt 后、window 0 前调用）、`:31941-31951`（CLI 对应路径）。
- **我们的等价/缺口**：已有 `ModelInstance::apply_adaptive_hot_set_from_counts`（`src/runtime/engine/model_instance.cpp:2677`）和 route count（`expert_stream.cpp:4826,7238`；`ffn.cpp:3362,3675,4883`）；adaptive gate 在 `model_instance.cpp:2682,2856-2858`；我们目前只有 decode 期计数，缺“prefill 每层 count → usage/seat prior”。普通 precision 已有 profile seed prior（`ad35a24eb`），但那是 profile 文件，不是本轮 prompt 的路由。
- **变体**：precision **●**；**q4native ●**（final3 有 host tier 且在 adaptive gate 内，task-16）；e2/FlashNext ○（先 gate）。
- **预期收益**：Strata 自述 Turn-1 decode +18–33%；我们只可当作**假设**，目标是把 precision 在“新 prompt 后首个 decode / dynamic bootstrap”的延迟缩短。**不是 prefill/TTFT 提速**；不会自动修 precision 262K 的 206s cold TTFT。
- **工作量/风险**：S–M；低–中（只改放置/计数；但 GPU/CPU 放置会改变 FP 顺序，必须跑 24-id/PPL，不能宣称 bit-exact 自动成立）。
- **前置**：per-layer prefill route 计数（现成 route union/split ensure 处可读，不能新增每 token D2H）；adaptive 已开启（precision）；先确认是否已有等价“profile seed”可复用，避免重复计数。**e2/FlashNext 之前不要动 gate**；若将来扩 gate，另立任务。

### R2 — zero-stall 异步 hot-expert 晋升（precision 先行）

- **Strata 源码**：`engine/include/strata/core/async_promo.hpp:34-135`（`zero_stall_eligible`、`smooth_swap_budget`、`beats_victim`、`CooldownTracker`）；`engine/src/program/generate.cpp:20170-20182`（配置/资格）、`:20293-20438`（预算、candidate/victim、event fence + `apply_pending(false)`）。
- **我们的等价/缺口**：precision 的 host-tier 目前靠 static seats + idle 边界 reprioritize/rebuild（`model_instance.cpp:2848` 起 state machine、`:2677` from counts）；没有 window 级 heat-density 候选/受害者、cooldown、按 active lanes 的平滑 copy 预算；也没有在 compute-fence 后非阻塞落地的现成策略。**q4native 在 final3 有 host tier（task-16），同样存在这套缺口，应纳入 R1/R2 的 precision+q4native A/B**；e2/FlashNext 仍无 adaptive/gate。
- **变体**：precision **●**；**q4native ●**（final3 有 host tier 且 adaptive 在 gate 内，task-16）；e2/FlashNext ○（无 adaptive/gate）。
- **预期收益**：Strata 自述 −40.5% adapt stalls、Turn-1 +18–33%（只作假设）。对我们可能是 spill decode 的较大改善（precision 80–95 tok/s 区间尤其 32K/262K）；不能预设数量。
- **工作量/风险**：M–L；中（adapt stream/fence/拷贝生命周期、WDDM 激进取舍、并发 C8）；**前置**：R1 计数链路 + 现有 host-tier 异步接口测量；对齐 task-12 的 runtime API（不要并发改同一批文件）。

### R3 — PF_GEMM_W8A8 的 dense prefill 思路（全变体，非直接移植）

- **Strata 源码**：`engine/src/prefill/gemm.cu:107-228,2414-2590`（per-row FP16→INT8 量化、`run_w8a8_f16`/prequant、缓存/预算，`:2455-2458`）；`nv_defaults.cpp:191-198` 的 `PF_GEMM_W8A8=1`。
- **我们的等价/缺口**：`src/ops/w4a8/w4a8_gemm.cu` 已有 int8-A8 路径但只对 Q4/Q5/27B 形状、T%128；35B dense Q8/Q5 还是 A16（`docs/maintainer/fp8-coverage.md` 8 项、47.9% FLOPs 无 A8；35B lm_head 也 Q5/Q6）。W8A8 需新建 per-row symmetric INT8 dense weight 路径（或把 q8_g32/q5_g64 dequant+per-row quant 后送入已有 int8 MMA），不是抄 `gemm.cu` 的 ggml `W_blocks`。
- **变体**：q4native/precision/e2 **◐**（35B dense）；Qwen4Exp **◐**（4K 当前 upload-bound，generic audit 不列 P0；可能只在 compute-bound/大 T 有上限）；全变体都不影响 decode。
- **预期收益**：**理论上限**约 prefill +25–30%（dense 占约一半、INT8 TC 2×）；仅假设，未在本机验证。风险：24 GB 的 INT8 cache 需要约 1.3 GiB（Strata 的 3 GiB cap + `entry+3GiB` headroom），4K 可能需缩专家池，收益可能被抵消；有损。
- **工作量/风险**：M–H；中（数值合同 + 显存头寸）；**前置**：先测我们 4K/32K prefill 的 dense GEMM 耗时与 24GB headroom、确认 dense 权重的实际格式；先 opt-in，不与默认绑定。

### R4 — CpuMoeMissPool + per-window PCIe share 校准（优先级以 T1a 为条件）

- **Strata 源码**：`engine/include/strata/core/cpu_moe_pool.hpp:9-11,21-143`（pool_frac<0.99、auto/off/fixed、link、batch cap）；`engine/src/core/cpu_moe_pool.cpp:80-193,235-304`；`engine/src/program/generate.cpp:19606-19645`（初始 plan/日志）、`:19757-19824`（pcie auto proxy/configure）、`:24374`（每窗口 step）、`:36884-36906`（CLI 初始 share）。
- **我们的等价/缺口**：`src/models/common/text_arch/execution/cpu_path_policy.h:31-40,106,280` 默认 off；`expert_stream.cpp:5336-5340` 需两个 env 才 actuate；`NINFER_CPU_LEG_ACT` 有负 A/B（`:5329-5335`，见 §1.1）；e2 已有 35% host complement + CPU split（release notes `:1034-1053,1074`）；precision 是 GGML host-leg；Flash-Next v6/v5_e2 host tier；**q4native 在 final3 有 host tier（task-16），因此也应纳入候选**，其 host 载荷/slots 见 §0 第3条/§1。
- **变体**：precision/e2/Flash-Next **●**；**q4native ●**（final3 host tier；先 T1a A/B）；只 decode/verify/batch，**不是 prefill**。
- **预期收益**：Strata 25–40% spill 下 C1 up to 4.9×、C16 2.26×（他机）；**我们的 red flag 是现有 CPU leg 2.48 tok/s 的负 A/B**。先证明现有 leg 的 CPU µs/expert 与上传 µs；通过后才考虑移植策略，预期必须由本机 A/B 决定。
- **工作量/风险**：M；中（CPU/GPU 舍入、CPU 争用、C8、WDDM）；**前置**：T1a env-only A/B + IQ 类型 CPU 微测；解释旧负 A/B；不要先改内核。

### R5 — layer-major pp-pool + 分组双缓冲（先离线模拟）

- **Strata 源码**：`engine/src/prefill/prefill.cpp:13643-13667`（`n >= 2*T`），`:13666`（≥55% nonresident/≥4GiB），`:13674-13690`（auto-enable），`:12291-12300,12379-12410`（层内排序、双缓冲、group prefetch）；`engine/include/strata/prefill/pp_pool_tracker.hpp:24-145`；`:1853,3610-3614`（restore 免拷贝）；**已知非 bitwise**：`engine/include/strata/core/sm120_series.hpp:191-192`（“another summation order of the routed experts, so KL-checked, not bitwise”），`:214-216`（小卡路径同）。
- **我们的等价/缺口**：我们的 prefill 是 chunk 级（`src/models/common/text_arch/program/prefill.cpp:96-147`，chunk 调用；`prefill_chunk`）的 per-chunk host-tier fill；没有 layer-major/super-chunk（`src/` 的 `layer_major` 命中仅在 vendored `src/ops/dflash2/strata/core/sm120_series.hpp` 的 Strata DF2 头，不是执行路径）。4K 实测 4052<2×4050；e2 35%<55%；**q4native final3 有 host tier（clean 8160 slots；不能再说 resident/不触发，是否≥55% 需按 total 矩阵量）**；precision/FlashNext 的 32K+ 重 spill 才是对象。
- **变体**：precision **◐**（需量 nonres%）；FlashNext v6/v5_e2 **◐**（32K+）；e2 ○自动（35%，显式另议）；**q4native ◐**（task-16 host tier；需量 nonres%；clean 8160 host slots 是否<55% 需核算）；**4K 无收益**。
- **预期收益**：Strata 2.05× 32K PP on spilled RX 7900 XT（非 4090/非我们）；最高的是长 prompt 的**重复 H2D 字节削减**。先做无 GPU 的 per-layer union-vs-chunk-sum 字节模拟；若 <2× 降幅则**停止**，不值得 L–XL。
- **工作量/风险**：L–XL；高（GDN/QSA 状态跨 chunk、KV 写入顺序、PLE、prefix 语义、回滚；**且已知非 bit-exact**：层主序改变路由专家的求和顺序，Strata 自己也是 KL-checked；要新数值合同 + lead 批准，不能用 24-id/PPL 逐位当门槛）；**前置**：T1b 模拟通过；只做显式 env 原型，不按 Strata 自动阈值默认开；先 32K 单流 FlashNext/precision，4K 必须不变。

### R6 — 自动 KV-spill 联合预算 + host pin ceiling（long context）

- **Strata 源码**：`engine/include/strata/program/kv_auto_spill.hpp:36-39,44-117,176-378`（默认 on、候选 W、lazy pin、host ceiling）；`engine/include/strata/program/kve3_auto.hpp:57-73`（另一个 opt-in）；`engine/src/program/generate.cpp:9361-9617`（call site、预算、WDDM/cgroup/TTM）。
- **我们的等价/缺口**：我们有 QSA `kv_stream` host-tier/分页/controller（`src/ops/softmax_attention/qsa/kv_stream*.cu,h`、`src/models/common/text_arch/state/qsa_stream_runtime.cpp`、`paged_kv_cache.cpp`）；不是 UVA `--kv-resident` 环，不能照搬候选 W。缺口是：统一的 host pin ceiling helper（cgroup/WDDM commit/DXGI/ttm）、KV-vs-experts 联合候选与 stream_opt 最小窗口守卫。Flash-Next 262K free ~96MiB 是最相关对象。
- **变体**：FlashNext **●**；precision **●**（我们已有 host tier/controller，增量主要是预算/自动选择）；e2 **◐**（e2 的 QSA streamed 默认关，`model_instance.cpp:3920-3922,3948-3953`，仅条件性相关）；**q4native ●**（final3 host tier，长上下文/WDDM；4K 无收益）。
- **预期收益**：容量/稳定性，避免全 KV 挤压 experts；Strata 3.78×/12.3× 是他机/他基线，不是我们的。**工作量 M，风险 M**（预算算错会 OOM/WDDM 换页；必须 fail-closed）。
- **前置**：T1d 算术对照；FlashNext 262K C1/32K/128K 基线；不要替换我们 KV 分页；不要启用 opt-in 的 `STRATA_KV_EXPERT_BALANCE` 等价物。

### R7 — PLE RowReader 4-way round-robin → 8-way true LRU（最小 code candidate）

- **Strata 源码**：`engine/src/ngram/ple_reader.cpp:34-90,499`（8-way set-assoc nibble LRU、`kMaxPrefetch` 16→32）；`engine/src/kernels/ngram.cpp:52-68,252-303,975-1130`（prefetch/并行 gather）。
- **我们的等价/缺口**：`src/models/common/text_arch/ple/row_reader.cpp:101-104` `CacheSet{array<CacheEntry,4>; uint32_t next}`；`:325-330` lookup 不 touch；`:332-339` `next++ % 4` round-robin（FIFO-ish）。共享于所有 PLE 用户（q4native/e2/Qwen4Exp）。先只做 LRU/touch；预取 32/并行 gather 另测，不要一次改多变量。
- **变体**：q4native/precision/e2/FlashNext **●** 全部。
- **预期收益**：小而正；Strata 无单列端到端数字；先看 RowReader hit-rate + 4K decode/prefill。**工作量 XS（小时级），风险低**；**必须 24-id/PPL 逐位一致**（纯 runtime state）；若仅命中率改善但耗时无变化，记录 no win。

### R8 — QSA 选择：AD102_QSA / NV8211 的 topk/score 思路（研究）

- **Strata 源码**：`engine/src/kernels/cuda/qsa_select.cu:4332`（nq≤8）、`:4554,4633`（TC v2）、`:5321,5354`（wide v2/512-thread、AD102 `max_blocks==65538/nq<=6/active<=0`）；`engine/src/kernels/cuda/qsa_prompt_attn.cu:2326,7446`（PA_I8_TR，仅纯 INT8 K+V）。
- **我们的等价/缺口**：`src/ops/softmax_attention/qsa/indexer_score.cuh`（BF16 MMA）、`indexer_select.cuh`（分区 radix）、`indexer_arguments.cuh`；我们的 KV 是 rk4v4 hybrid / fp8，**PA_I8_TR 原 kernel 不适用**。QSA selector 在 262K 是 65,536 blocks；先 nsys 分解 selector 时间再决定是否借鉴 wide/512/AD102 路径。
- **变体**：Qwen4-35B 三线与 Qwen4Exp 12 QSA 层的 **QSA kernel 研究**；不是权重格式移植。**工作量 M，风险中**；无本机端到端证据；**P2，不进第一波**。

### R9 — VHEAD bit-plane 算法（q5_g64，仅研究 PoC）

- **Strata 源码**：`engine/include/strata/kernels/vhead_bitplane.hpp:1-33`（Q8_0/Q6_K/Q4_K/Q5_K、T≤16、精确 greedy argmax、hi4/lo + rho 上界）；`vhead_bitplane.cu`；`nv_defaults.cpp:209`（4090 默认开）。
- **我们的等价/缺口**：**所有相关 head 是 q5_g64**（generic audit 核对），不是 Strata 支持的 ggml 类型；原 kernel 不可直接用。我们 Q5 head GEMV 已 ~770–870 GB/s（旧 timing），C1 decode 中约 0.5–0.8ms；可做的是“q5_g64 的 hi4+lo1+L2 残差上界”算法 PoC，但 5-bit 省字节少于 Q8，收益估算仅约 2–4% greedy decode（未测）。仅 greedy T≤16、非采样路径；PPL/logits 不变、需 tie/NaN/精确 argmax gate。**工作量 M–H，风险中**；**先做 head profile + 格式确认，P2**。

### R10 — HC_BF16TC（仅 precision BF16 HC，研究）

- **Strata 源码**：`engine/src/kernels/cuda/fused_gr.cu:6183-6311,6494`（原生 BF16 HC norm+down+inject/up，m16n8k16，少读 w_norm，part reduce 一次）；`nv_defaults.cpp:194`。
- **我们的等价/缺口**：q4native/e2 的 HC 是 q5_g64（不适用）；precision 的 HC 是否为原生 BF16 需核 artifact/加载日志（不能假设）；我们 `src/ops/gated_residual/mix` 已有 BF16 split-K MMA + folded up，但 norm 与 down/part reduce 分离。若 precision 确实是 BF16 HC，可只对该情形做 fused norm+down+inject 的 A/B；会改变求和顺序，需 PPL/golden。**工作量 M，中风险；P2/研究**。Qwen4Exp 的 HC 形态未在本任务核实。

---

## 4. A/B、门禁与对比计划

### 4.1 通用规则（所有候选）

1. **先零代码/无 GPU/读-only**（T1），再写 env-gated 原型；任何默认开启都要单独批准。**现在不实现**。
2. GPU 运行使用仓库的 `bench_mutex.py` 串行；每轮记录 A/B 同二进制、互斥顺序、ready/free VRAM、host0、OOM、CUDA error、TTFT、prefill tok/s、decode、C1/C2/C4/C8（适用时）。
3. **数值合同先写死**：
   - 纯放置/缓存（prompt-warm、zero-stall、CPU-miss、auto-KV、PLE LRU）先以对应 24-id/PPL **逐位**为门；若 CPU/GPU 混合导致不逐位，不能叫 bit-exact，必须由 lead 明确是否接受新数值合同（默认拒绝/保持 opt-in）。
   - **layer-major 已知不是 bit-exact**：Strata 源码明确为“another summation order of the routed experts, so KL-checked, not bitwise”（`sm120_series.hpp:191-192,214-216`）。它不能走“24-id/PPL 逐位”门；必须单独立 **PPL/first-token KL 容差 + lead 审批** 的新数值合同，否则 R5 永不进入实现。
   - W8A8 / KQP-like 是**有损**：只能 opt-in，先 PPL/golden 门与误差预算，不得靠“更快”默认化。
   - VHEAD / QSA selector：只改 greedy/选择路径时，逐项保持输出与 logits/PPL；无法保持就停止。
4. **Strata 数字不是 gate**：4.90×/2.26×/3.78×/12.3×/2.05×/+18–33%/−40.5% 全是其它模型/卡/后端的自述。我们的接受标准是“本机 A/B 改善 + 现有 golden/PPL + 无 OOM/WDDM 换页 + 4K 不回退”。
5. **Qwen4Exp 门槛**：没有 24-id golden；不得编造。用 canonical/perplexity 既有结果、同输入确定性重复、既有稳定/性能矩阵、以及 `doc_section_249.md` 的 4K 基线（2.5k，upload wait ~11–19ms/layer）。Qwen4Exp 的 host-tier 改动不得改变 4K 上传字节；若 4K 退化即停止。

### 4.2 既有 final3 golden（本机，作为回归门）

| 变体 | 24-id | PPL |
|---|---|---|
| q4native | `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18` | 0.161607 / 1.175399 |
| precision | `760 1156 369 30506 1092 7701 310 381 449 23513 5020 883 2548 286 2414 2512 328 48 16451 19 12 18 20 33` | 0.163670 / 1.177825 |
| e2 | `760 1156 369 30506 1092 7701 310 381 449 23513 5020 593 3274 4108 883 2548 286 2414 3376 48 16451 19 12 18` | 0.161579 / 1.175366 |

- canonical clean（q4native，final3）：`ninfer_bench.exe --weights <q4native> -p 4096 -n 128 --kv-dtype fp8 --max-ctx 8192 -r 3 --warmup 1`，run1 pp 12380.05±12.26 / tg 185.19±0.10，run2 pp 12366.29±28.05 / tg 185.19±0.23。4K 改动必须复测；不拿 Strata 的 5265/197.3 当目标。
- C4 loop parity 43/43（q4native）；q4native/precision/e2 24-id/PPL；C1 262K 单冷（precision 206.88s，注意 WDDM free 228–248MiB）；C8 只已有 q4native 4k 16/16 等最终 release 记录。不要把不同 build provenance 当同 exe 数据。

### 4.3 每项的 A/B 设计与停止条件

| 项 | 首批 A/B（变体/条件） | 关键指标 | 正确性/停止条件 |
|---|---|---|---|
| R1 prompt-warm | **先 precision**，**q4native 并行 A/B**（task-16 host tier）；4K prompt（非 cached）后首个 decode 的 16/64 tokens；对比无 seed；再 32K/262K 长 prompt；e2/FlashNext 不开（gate） | host hit/coverage、host swap、Turn-1 decode、冷 TTFT（应不变）、WDDM | 24-id/PPL；若 placement 改数且不能逐位 → 不默认；若只有预热收益但很快衰减，记录 no win；不改 gate 到 e2/FlashNext |
| R2 zero-stall | precision 和 q4native 的 32K/262K spill decode（task-16 host tier）；C1（可选 C4）；measure adapt stalls/window、host/expert share、decode tok/s；与 R1 分开 A/B | adapt stall ms、host0、decode、free | 24-id/PPL；失败/回滚安全；e2/FlashNext 需先 gate |
| R3 W8A8 | q4native 4K/32K canonical prefill（首选，无 host 干扰）、precision 32K；e2 后续；**Qwen4Exp 不列首批**；T≥16、N/K 对齐、`entry+3GiB` headroom 记录 | prefill tok/s、dense 占比、VRAM/free、是否缩专家池、PPL | 有损：opt-in + PPL/golden 门槛；24GB 无 headroom 或 PPL 超预算 → 不复；decode 不变 |
| R4 CPU-miss | **零代码先做**：现有 env `NINFER_CPU_PATH_POLICY=on` + `NINFER_CPU_LEG_ACT=on` 对 Flash-Next 4K C1 decode/C8；precision/e2 次之；再 per-IQ CPU µs；通过才写 policy | CPU leg share、CPU µs/expert、upload µs、wall、C8、host0 | 旧 A/B 6.38→2.48 必须解释；无 wall 改善即关闭；不能把 4.9× 当 gate；需要 24-id/PPL/确定性 |
| R5 layer-major | **先离线**：32K/95K route histogram，per-layer union 字节 vs 每 chunk 的 sum；若降幅 <2× 停止。原型只 FlashNext v6/precision 32K 单流；4K 必须不变；e2 不自动（35%）；q4native clean host 8160/30,720≈26.6% 大概率不自动（recipe 待核，task-16） | union/sum bytes、TTFT、prefill tok/s、workspace/free、first-token、4K unchanged | **非 bitwise**：PPL/first-token KL 容差（新数值合同，lead 批准）；4K 不回退；无 ≥2× 字节降不做；显式 env、默认 on 暂不；高风险需 lead 批准 |
| R6 auto KV | FlashNext 262K C1、32K/128K；记录 free VRAM（现 ~96MiB）、TTFT、decode、OOM；precision/e2/q4native（final3 host tier）次之；4K 不变；先做 ceiling 算术对照 | free、TTFT、decode、OOM/WDDM、命中 | 只借预算/候选/ceiling；4K 不变；不替换我们的 host-tier；失败 fail-closed；无 free 改善/无 perf 即记录 no win |
| R7 PLE LRU | 全 PLE 变体；4K decode/prefill；对比 4-way→8-way LRU 的 cache hit-rate/耗时 | hit-rate、decode、prefill、PPL | **24-id/PPL 逐位一致**；纯 runtime-state；命中率升但耗时不变记 no win；先只 LRU，不同时改预取/并行 |
| R8 QSA | 先 nsys 262K decode/selector 占比；再只对 Qwen4/precision 的 selector A/B；PA_I8_TR 不做（数据格式） | selector ms、decode、QSA mask、candidate | 24-id/PPL/seed deterministic；selector 选出 ids 必须保持或另立数值合同；无占比即停 |
| R9 VHEAD q5 | 先 head microprofile（C1/C8，0.5–0.8ms 假设）；只 greedy；A/B bit-plane 候选 vs Q5 GEMV；非 greedy 不碰 | argmax、candidate list、latency、PPL | T≤16 精确 argmax/tie/NaN；24-id/PPL；若 head <0.5ms 或无实质节省 → 停 |
| R10 HC BF16 | 仅 precision 且确认 BF16 HC；旧 timing norm/down/up ~1.1ms/token；A/B fused norm+down | HC ms、precision decode、PPL | 24-id/PPL（求和顺序会变）；q4native/e2 不适用；不确认 BF16 不做 |

### 4.4 对比（vs Strata 0.2.37）怎么写、不怎么写

| Strata 0.2.37 声明 | 我们采用的对比口径 | 不能做什么 |
|---|---|---|
| 4090 Compact-v3 4K/16K pp 5265/5591；dec 197.3/205.5/396.8 | 仅作为“他机/他格式”的上下文；我们的目标仍是 final3 基线 + 本机 A/B | 不能把 2.24×/1.92×/23.5% 写成 q4native/GGUF/.ninfer 的预测；不能直接拿 185 vs 197 做同口径 |
| CpuMoeMissPool C1 4.9×、C16 2.26× | 假设来源；先解释我们已有 CPU-leg 的 2.48 tok/s 负 A/B，再按本机 CPU µs/上传 µs | 不能把 4.9× 作为 layer-major/CPU 工作的验收或默认 |
| layer-major 2.05× 32K PP（spilled RX 7900 XT） | 离线 union bytes 若 ≥2×，才做 32K 原型；期望以本机 TTFT 为准 | 不能用于 4K、q4native、e2 自动（35%）、或未 spill 的 Flash-Next |
| auto-KV 3.78×（32GB CUDA 512K）、12.3× R9700 | 只借 ceiling 算术/候选评估；FlashNext 262K 是最相关 | 不能套到我们已有 KV host tier/controller 的基线 |
| prompt-warm +18–33% Turn-1；zero-stall −40.5% | precision 先行、q4native 并行 A/B（final3 host tier，task-16）；看 host hit/Turn-1 decode 与 adapt stall | 不能对 e2（no adaptive）、FlashNext（gate）直接承诺；q4native 也必须以本机 A/B 为准 |
| Q4S/Q4_lite、KQP/AD102_OPT/VHEAD/PA_I8_TR 等 Ada 默认 | 见 §5；只做 kernel 研究或不做 | 不能把“默认开”当成“我们的数据面可用” |

---

## 5. 明确边界：不可移植、仅他后端、opt-in/无证据

### 5.1 Q4S / q4_lite-only（不是我们的 `.ninfer` 格式）

- `.strata` Q4S：`engine/src/kernels/cuda/q4s_expert.cu`（+657/−111；zero-I2F dp4a Q4S decode/verify、INT8 TC/HMMA prefill）、`STRATA_HAVE_Q4S` 路由（`engine/cmake/strata_geometry.cmake:72-83`）、Q4S pool/layout。**不要移植**。
- `STRATA_Q4_OPT` 构建边界：`engine/cmake/strata_geometry.cmake:45-53`（`STRATA_GEOMETRY=q4_lite` + CUDA/HIP 才定义）；`q4_opt.hpp:1-59`；`nv_defaults.cpp:203` 的 `QFUSE/SMALL_UNR` 现在只在 q4_lite 构建默认。**注意它不只在 `.strata`**：同一 q4_lite 构建跑 Qwen4 GGUF 也生效；但 `.ninfer` 不使用该构建/这批内核。`qsa_topk_policy`（`Q4_OPT` + opt-in）、`sh_q8_reuse`（需 QFUSE/native/non-Q4S）、Q4S PLE 512 栈也在此边界。
- `KQP_CUDA_FAST` 的 W2A8/W3A8/W4A8：`src/prefill/moe_fused_iq.cu:135-144` 的 `kKqDownGeo` 要求 down-K 是 256 倍数；Qwen4-35B `n_ff=512` 成立，Flash-Next `n_ff=640` 不成立；**我们的 groupwise q4/q5_g64 也不是 GGML K-quant 布局**，因此对我们全部不直接可用。`KQP_CUDA` exact 的共享 verify 也不是我们 kernel 的 drop-in。
- Q4S 的 4090 Compact-v3 2.24×/1.92× 是 `.strata` Q4S 整栈；不要作为 q4native 的短期目标。

### 5.2 HIP / SYCL / Metal-only（不要读成 CUDA 或我们的收益）

- RDNA23/XTX/Halo、`R9700_Q4*`/RPF/gfx11/gfx12/gfx103*、HIP VMM（本轮 `vmm.cpp` 仅 HIP；`STRATA_HIP_VMM`）、SYCL XMX/B70、Metal `FQ8_`/`MTLBinaryArchive`/M5/CDNA 等。Strata 的 4090 行以外 GPU 数字都不作为我们的凭据。
- “async VMM promotion”**不是** VMM API：它是 `async_promo.hpp` 的 pinned-host→VRAM 异步晋升策略；vmm.cpp 的 diff 是 HIP-only。`host_graph_launch` 也不是新的 host graph，是 `STRATA_VERIFY_ASYNC_LAUNCH=1` 的持久 worker（默认 off）。

### 5.3 默认 OFF / opt-in / 无本机证据（不要列 P0）

- `wide_lfuse_16`（`include/strata/core/wide_lfuse_16.hpp:1-16`；默认 CUDA `STRATA_WINDOW_MAX_T=8`，只有 wide build 才有 9..16）；`ar_router_exact`（`ar_router_exact.hpp:10`，strict opt-in）；`sh_q8_reuse`（`sh_q8_reuse.hpp:1-19`，需 QFUSE/native/non-Q4S/non-Hadamard）；`qsa_topk_policy`（`qsa_topk_policy.hpp:12-31`，Q4_OPT 且 Ada/68-SM Ampere，q4_lite-only）；`device_hits_plan` U70（`device_hits_plan.hpp:29-83`，`STRATA_DEVICE_PCIE_FILL=1`/`BATCH_U70=1`）；`host_graph_launch`（`host_graph_launch.hpp:25-59`，`STRATA_VERIFY_ASYNC_LAUNCH=1`）；`pcie_fetch_overlap`（`pcie_fetch_overlap.hpp:1-13`）；`pf_alias`（`pf_alias.hpp:1-24`）；`STRATA_KV_EXPERT_BALANCE`/`kve3_auto`（`kve3_auto.hpp:1-13`）。
- **无端到端证据**：上述全部在本机没有测量；Strata release 也没有 Flash-Next 对它们的数字。仅可作为后续按目标 regime 的研究项，本轮不进候选/不做默认。
- `DFlash2 #10459` 的 BF16 selector 是 `terminal/strata_control/drafting.py:1153-1168` 的**启动器选包默认**，不是引擎新默认；我们 DF2P 本就 BF16 selector；v6 无 DF2、v5_e2 只有参考价值；共享 DFlash2 多槽/shortlist 可作参考，不是本计划 shortlist。
- `STRATA_DF_PLE` 只 sm120/CUDA13；4090 不吃。4 GiB 0-slot 修复仅 4GB 卡；<23GiB Vision→CPU 默认不改变 4090。不要混进 4090 计划。
- `PA_I8_TR`（纯 INT8 K+V）与 VHEAD（GGML Q8_0/Q6_K/Q4_K/Q5_K）、AD102_OPT（GGML K-quant）不是我们的数据面；只保留概念研究（§3 R8/R9）。

---

## 6. 团队分工建议（lead 最终指派；当前不改 runtime）

> 这些是建议 owner/协作者，**不是本计划擅自指派**；lead 需按 task-12/13 占用与 bench_mutex 协调。task-14 只完成本 docs 计划；以下为后续工作包。写 scope 有重叠的（`model_instance.cpp`/`expert_stream.cpp`）必须与 task-12（controller-wire）串行，不能同时改。

| 阶段/工作包 | 建议 owner | 协作者/输入 | 交付/验收 | 前置/写入边界 |
|---|---|---|---|---|
| **T1a CPU-leg 先验（零代码）**：现有 env A/B、per-IQ CPU µs、解释 6.38→2.48 | `c1-decode` | `strata-generic-audit`（设计/复核），`decode262`（C8 读数） | A/B 表 + CPU µs/expert；通过/停止决定；不写 runtime | 先用 final3；`NINFER_CPU_PATH_POLICY=on` + `NINFER_CPU_LEG_ACT=on`；无代码 |
| **T1b layer-major 免费模拟**：32K/95K route union vs chunk-sum | `prefill262` | `prefill-prof`、`strata-generic-audit`（脚本/口径） | 每层字节比、<2× 即停的结论；不写 runtime | 现有 route histogram/文档；不需要 GPU |
| **T1c 适用面/样本确认**：**q4native final3 host tier（task-16：19000MiB/payload 5440/slots 8160 clean，recipe 31447）**、FlashNext gate、e2 35%、pool_frac/WDDM 观测 | `strata-qwen4-audit` | `strata-generic-audit`、`c1-decode`（读日志） | 简短 addendum/结论，更新本文档（若需要）；以 task-16 文档为准 | 只读；task-14 后续 docs |
| **T1d auto-KV ceiling 算术**：cgroup/WDDM commit/DXGI/ttm 对照我们的 host tier | `c8kv` | `controller-wire`、`stability-ttft`（task-13 后） | 算式/边界表；FlashNext 262K free 96MiB 场景是否值得 M 工作 | 只读；不替换 KV |
| **T2 host-tier adaptive 第一波（R1+R2）** | `controller-wire`（task-12 完成后） | `c1-decode`（A/B）、`decode262`（long decode）、`strata-generic-audit`（复核） | precision 的 prompt-warm / zero-stall 原型 + 24-id/PPL/A-B；仅 opt-in；e2/FlashNext 不动 gate | 写 `model_instance.cpp`/`expert_stream.cpp` 需与 task-12 串行；先 precision |
| **T3 CPU-miss 策略（R4）** | 待 lead（建议 `decode262` + `c1-decode`） | `strata-generic-audit`、`controller-wire`（若需 env 接线） | T1a 通过后才做；仅 policy/calibration 原型；gates | 写 cpu_path_policy/expert_stream/model_instance；与 task-12 串行；不先改内核 |
| **T4 W8A8 dense prefill（R3）** | 待 lead（建议 `ffn-prefill` + `prefill-kernel3`） | `prefill262`、`strata-qwen4-audit`（数据格式）、`c1-decode`（gates） | 4K/32K prefill A/B + PPL/显存头寸；仅 opt-in | 写 `src/ops/w4a8`/linear 等；先 profile dense；不与 T2/T3 同文件 |
| **T5 layer-major pp-pool（R5）** | 待 lead（建议 `prefill262` + `prefill-prof`） | `ffn-prefill`、`c8-sched`、`strata-generic-audit` | T1b ≥2× 后才 L/XL 原型；32K 单流 FlashNext/precision；4K unchanged；显式 env | 大范围 prefill/program；高风险；不要先默认 |
| **T6 auto-KV / host ceiling（R6）** | `c8kv` | `controller-wire`、`stability-ttft`（task-13 后） | T1d 结论后 M 原型；FlashNext 262K C1/32K/128K；只借 ceiling/候选 | 写 qsa/kv stream + model_instance；与 task-12/13 协调；不要替换 host tier |
| **T7 PLE LRU（R7）** | 待 lead（最小任务，建议 `decode262` 或空闲者） | `strata-qwen4-audit`（review） | 仅 RowReader 8-way LRU + hit stats；24-id/PPL 逐位；4K decode/prefill A/B | 单文件 `src/models/common/text_arch/ple/row_reader.cpp`，无冲突；可最先 code |
| **T8 QSA selector 研究（R8）** | 待 lead（建议 `prefill-kernel3` / `decode262`） | `strata-qwen4-audit`、`prefill262` | 先 nsys 证明 selector 占比；只有占比大才 A/B；PA_I8_TR 不做 | QSA kernels；单独评审；不与 T4 同文件 |
| **T9 VHEAD q5 PoC（R9）** | 待 lead（建议 `decode-nonmoe` + `moe-decode-kernel`） | `c1-decode`（reference）、`strata-qwen4-audit` | 先 head microprofile；仅 greedy；无显著收益就停；原型 opt-in | head/shape kernel；与 decode 任务协调 |
| **T10 HC BF16 precision（R10）** | 待 lead（建议 `decode-nonmoe`） | `strata-qwen4-audit` | 先确认 precision HC 是否 BF16；只该情形的 A/B | `gated_residual`；低优先；不碰 q4native/e2 |
| **T11 门禁/发布** | `c1-decode` + `release-final` | 各 workstream owner | 每个候选独立 gate；只有 lead 批准才默认开；更新 release notes/矩阵 | 不替候选省 gate；使用 bench_mutex |

**T1 为当前第一动作**：它不需要写代码，能直接决定 R1/R4/R5/R6 是否值得做；先做 T1a/T1b 比先写 runtime 便宜得多。

---

## 7. 结论与下一步（不实现）

- **已做**：源码核实（新/旧 snapshot、PR #10502、最新快照）、两条审计（Qwen4 CUDA 与 generic/FlashNext）、交叉核对（generic-audit 的 q4native/e2/FlashNext 更正已纳入，**含 task-16 的 q4native final3 host-tier 更正**）、计划（本文件）。
- **未做**：任何 runtime/code 改动、build、GPU 测试。未测的收益不能当事实。
- **下一步只有 T1a/T1b/T1c/T1d 的读-only 验证**（都由 lead 指派）。如果 T1a 不能解释旧 CPU-leg 负 A/B，R4 关闭；如果 T1b union 降幅 <2×，R5 停止；如果 T1d 显示 auto-KV 算术不能改善 FlashNext 262K free 96MiB，R6 仅保留 ceiling 记录不写代码。R1/R2 的 precision 先行原型由 lead 放入 task-12 之后，不与 controller-wire 当前写入重叠。
- **Q4native** 现在按 task-16 证据**同时**纳入 host-tier 通用候选（prompt-warm/zero-stall/auto-KV/CPU-miss 的 A/B）与 kernel/QSA/DFlash2 共享研究；它的 host-tier 通用收益不能预设，需以 final3/后续 A/B 为准。
- **文档后续**：若 T1 结论改变候选排序，更新本文件对应条目的“状态/结论”；实现后的实测数字另写 `qwen4-qsa-sparse-gqa-occupancy-redesign.md` 或新的 §，不要回填本计划的“预期”为实测。

---

### 参考索引（最短）

- Strata：`engine/include/strata/core/{cpu_moe_pool,async_promo,wide_lfuse_16,sh_q8_reuse,qsa_topk_policy,device_hits_plan,host_graph_launch,pf_alias,pcie_fetch_overlap}.hpp`；`engine/include/strata/program/{kv_auto_spill,kve3_auto}.hpp`；`engine/src/prefill/prefill.cpp:13643-13690,12291-12410`；`engine/src/prefill/gemm.cu:107,2414-2590`；`engine/src/program/generate.cpp:9361-9617,19606-19824,20170-20438,21338-21361`；`engine/src/ngram/ple_reader.cpp:34-90`；`engine/src/kernels/cuda/{qsa_select.cu,qsa_prompt_attn.cu,vhead_bitplane.cu,fused_gr.cu}`；`engine/src/kernels/ngram.cpp`；`engine/src/core/nv_defaults.cpp:171-209`。
- ninfer：`src/runtime/engine/model_instance.cpp:313-318,574,2498-2500,2677,2682,2856-2858,3369-3377,3415-3421`；`src/models/common/text_arch/execution/{cpu_path_policy.h,expert_stream.cpp}`；`src/models/common/text_arch/ple/row_reader.cpp:101-104,325-339`；`src/models/common/text_arch/program/prefill.cpp:96-147`；`src/ops/softmax_attention/qsa/{indexer_score.cuh,indexer_select.cuh}`；`src/ops/w4a8/w4a8_gemm.cu`；`src/ops/gated_residual/mix`；`docs/maintainer/qwen4-a3b-release-notes.md`、`qwen4-qsa-sparse-gqa-occupancy-redesign.md`、`fp8-coverage.md`。
- 审计/交叉核对：`.temp/strata_audit_qwen4.md`；`.temp/strata_audit_generic_flashnext.md`；`.temp/strata_generic_task14_review_notes.md`。
