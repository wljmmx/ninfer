# Strata 上游优化审计（Round 10，2027-01-01）

- 任务：`task-75`。只读审计；未改 `src/`、未构建、未跑 GPU、未 commit。
- 本地 ninfer：`H:\repo-current`（= `H:\TeleAgentWorks\ninfer-4090-port\infer` 的 junction）。审计时实际 HEAD
  **`e13f1312c`**（2027-01-01，已含 round 8 的 DFlash2 streamed-QSA + Tree-16 CUDA Graph 与 round 9 修复；
  不是任务说明里写的 `a5cab64b9`）。工作树有其它 round-10 任务的未提交改动，本文件只读取其当前状态。
- Strata 上游：
  - 本地 `H:\TeleAgentWorks\.temp\strata-official` 的 `origin/main` 停在 **v0.2.47 = `03bfd7fa6`**
    （2026-12-30，engine/control 0.1.99）。
  - 通过 `git ls-remote` 确认上游 `main` 已到 **v0.2.48 = `0ad1f3d24`**（2026-12-31，engine/control 0.1.100；
    release bump `41dcd0ad`）。为不改动共享 checkout，把 tag 抓进临时 bare 仓库
    `H:\dshworkfiles\audit10\strata-v0248.git`（`--depth=250`）做只读 `git show/grep/log`。
  - **v0.2.47 → v0.2.48 共 277 个提交（其中非 merge 263 个）**；按关键词过滤出
    ~137 条，按“触及 Qwen4 共享路径（core/kernels/prefill/program/spec）”筛出 87 条，对其中与本题 4 方面有关的
    25+ 条做了定向 diff 阅读。其余 N/A（hy4flash、nemochonk/ncx、glimmer、dsv41、SYCL/Metal/HIP/AMD、App/控制层/
    打包/基准提交）未展开。
- 行号均指 **v0.2.48 (`0ad1f3d24`)** 的文件；v0.2.47 已有的策略另注“v0.2.47 已有”。

## 0. 一句话结论

**Strata v0.2.48 没有新增 Tree-16 专属优化**（`git log -G 'tree16|TREE16' v0.2.47..v0.2.48` 只有 TP=2 多卡用的
`44eeb59e`）；Tree-16 的成本控制来自 v0.2.47 已有、但 **ninfer 尚未接线的三件事**：
(1) **自动开启门禁**：`df2_tree16_cal_allowed` 只在 `--draft-conf <= 0 && req_spec >= 8`（或用户显式 env）时启用
——Strata 控制层默认的 Qwen4 DFlash2 参数正是 `--spec 6 --draft-conf 0.35`，所以该默认配置下 Tree-16 实际是**不启用**
的；(2) **校准 EV 宽度裁剪** `choose_cal_tree16_T`：按每节点 reach 概率与在线测量的 `ms[T]` 选
`T∈{2,3,4,6,8,12,16}`，不总验满 16 节点；(3) **Tree-16 在 CUDA Graph 内原生可捕获**：verify 复用按宽度 T
的窗口图、树 parent/anc/DFS ops 经 mapped host 记忆体注入，commit 走预捕获的 `commit_tree_exec_` 图；而 ninfer
现在对 tree-eligible 轮**绕过 Finish 图改 eager verify/accept**（`decode.cpp:2964-3070`），这是短 greedy 成本
（round 9 实测 tree ON 93.6 vs tree OFF 122.7 tok/s）最大的结构性差距。

v0.2.48 新提供的相关优化是**周边收益**：Ada sm_89 的 DFlash2 Q4/Q8 GEMM 调度（`5cfeb00b`，bitwise、Strata 在
RTX 4090 量到 +0.49% TG / +0.63% PF）、QSA/GDN/GDN-gate 精度修正（`b699dafc` 等）、prefill-yield 只对
“全专家驻留且不借槽”启用（`e347c806`）、adaptive tier 跨请求 residency 复位（`b08e6074`/`bb220445`，与
“idle 之后 prefill 变慢”高度相关）、streamed-KV loan headroom（`0a9860c3`，否则 4096 chunk 被砍半成 2048）。

## 1. Top 可移植项（优先级）

| 优先级 | 项 | 上游证据 | 落到 ninfer | 预期收益 | 风险 / 成本 |
|---|---|---|---|---|---|
| **P0** | **Tree-16 成本门禁 + 校准 EV 宽度裁剪**（先门禁、后 EV） | `generate.cpp:5751-5758`（`df2_tree16_cal_allowed`）、`:508-556`（`choose_cal_tree16_T`）、`:40359-40373`/`:44756-44780`/`:45063-45067`（server/CLI 接线+observe）；`include/strata/core/rtx30_q4_draft.hpp:24-320`（`Rtx30SpecSelector`：reach→`E_cal[C(T)]=1+tree_cal*Σreach`、`effective_ms`、上下文 3 桶 EWMA、GDN 拒绝惩罚、1.5% 迟滞）；`include/strata/spec/ubtree.hpp:613-650`（策略）；`nv_defaults.cpp:239`；`terminal/strata_control/drafting.py:372,1238,1662`（默认 spec 6/conf 0.35） | `src/ops/dflash2/dflash2_tree16.h:61,396-418`（已抄来 `Tree16WidthPolicy` 但生产未用）；`src/models/common/text_arch/execution/tree16_state.h:558-650`；`draft.cpp:1405-1490`（`:1421-1424` 现在固定 `tree16_nodes=min(16,real_columns+1)`）、`:1535-1579`、`:1998-2093`；`program/decode.cpp:2964-3070`；新增纯 host 策略单测（可仿 `tests/ops/dflash2/test_tree16_state.cpp`） | 门禁成本极小：Strata 默认短窗/带 `--draft-conf` 时直接省掉 selector+frame+verify；EV 宽度把树从 16 列缩到 4~8 列，直接省 verify 列数、GDN/PLE 每节点与 accept 工作，并减少冷图捕获/VRAM（Strata 注释“cutting cold CUDA graph captures and VRAM in half”） | 门禁低风险（显式 env 仍覆盖；ninfer 当前 live `--draft-tokens 12`、默认 `draft_conf=0` 仍会通过，不影响现有 A/B）；EV 需要 host 可见 `reach[16]`（Strata `last_tree16` 读 mapped `h_out_`，无同步；ninfer 的 `read_tree16_plan` 仅诊断），要用 mapped 输出或 device 侧定宽，**不能新增 D2H/sync**；3090 先验在 4090 需重标定（EWMA 会在线学） |
| **P0** | **Tree-16 捕获化：verify+commit 留在 CUDA Graph 内，去掉 eager Finish 旁路** | `verify.cpp:7115-7130`（`stage_inputs`：`pack_tree16_dfs_ops` 写 mapped `h_tree_parent_`/`h_tree_anc_` + 每节点 depth/pos/width）；`:2850-2852`（图内 `copy_i32_from_mapped` 到 `d_tree_parent_`/`d_tree_anc_`）；`:8700-8735`（`run_tree16` 直接委托 `run()`，树路径=同宽 T 的窗口图）；`:8600-8695`（`capture_commit_tree`：图内从 mapped `d_tree_commit_`/`commit_` 做 GDN tree commit、QSA compact+indexer append、PLE hist、tap compact）；`:8790-8875`（`commit_tree16` 只填 mapped `h_tree_commit_`/`h_commit_` 后 `cudaGraphLaunch(commit_tree_exec_)`）；`:8989-8996`（带 tree 时同时捕获 commit_tree） | `program/decode.cpp:2955-3070`（tree-eligible 轮 `finish=nullptr`→eager；`NINFER_DF2_TREE16_CAPTURE` 默认 ON）；`draft.cpp:2390+`（已有 device `df2_tree16_accept_greedy`，但 host 读 `licensed_counts`/path 后 eager commit）；`execution/tree16_state.h:600-620`；`program/round_buffers.h`；`ops/dflash2/dflash2_tree16.cu`；`ops/softmax_attention/qsa/qsa_tree16_ops.*` | 最大：短 greedy tree 轮不再退出图（省 eager 启动/同步/host 编排），可直接回收 round 9 里 tree ON 对 tree OFF 的 ~24% 解码差；Strata 在 4090 声称 Tree-16 +17.3% 就是建立在这条捕获路径上 | 高工程量（L）。建议拆分：先给窗口 verify 图加 mapped 树元数据输入（verify 继续图内、把 host 读回移出 hot path），再捕获 commit 图（device 侧 GDN/PLE/QSA commit 读 mapped path/counts）；保留 chain fallback 与 bit 级/逐位门禁；涉及 `decode.cpp` 与 `draft.cpp` 是当前队友热区，需协调顺序 |
| **P1** | **Ada sm_89 DFlash2 drafter Q4/Q8 GEMM 调度 + default-ON 速度波** | `5cfeb00b`（`dflash2.cu` 加 `df2_dev_is_sm89_hw`/`df2_sm89_gemm_opt_on`：Q4 `rows<=640→v21, n_in>=6144→v31, else v40`；Q8 `rows<=3072→v11, else v20`；bitwise 相同、STACK:0 LOCAL:0）；`9452d2ce` 把它与 `STRATA_PF_FUSED_TILE=32`、`STRATA_PLE_BATCH_FUSED=1`、`STRATA_IQ4NL_GATHER_VECTOR=1`、`STRATA_GDN_AB_KBURST=1` 一起设为 Ada q4_lite 默认（`nv_defaults.cpp:229-246`）；`terminal/data/settings-register.json` 记 RTX 4090 实测 +0.49% TG / +0.63% PF（DF2 GEMM）、PLE 融合 +1.00% p4096 PF（5→3 launch）、IQ4_NL gather +0.63% p4096 PF | `src/ops/dflash2/dflash2_kernels.cu:2143-2195`（`df2_q4_auto`/`df2_q8_auto`，非 sm_120 现在回落 v17 / 旧表）、`:2254-2260`（Q4 调度；已有 case 10..45）、`:2293-2310`（Q8 调度；已有 case 10..26/3..9）；只需加 sm_89 分支 + 给 `df2_q4_auto` 传 `n_in`；可选环境 `NINFER_DF2_SM89_GEMM` 对齐 `STRATA_DF2_SM89_GEMM` | 小但确定、零数值风险；drafter 每轮（含 tree 轮）都跑 proposal GEMM，短 greedy 的固定成本略降；Strata 默认 ON | 极低；纯调度表。注意 ninfer 现有 `case 21/31/40/11/20` 宏表已具备，无需新 kernel |
| **P1** | **idle/prefill 线索：adaptive tier residency 复位 + prefill-yield 只对全驻留/不借槽启用** | `b08e6074`（`q4_tier_reset.hpp`：serve 每请求 `resume==0` 把首请求的 residency/usage/round/slots 快照放回；默认 ON，`STRATA_Q4_TIER_RESET=0` 关；否则 adaptive tier 的 swap 让每个请求后 token 落在不同专家集上，greedy 漂移且性能漂移）+ `bb220445`（用 `xcache.slots()` 而非 `live_slots()`，防 elastic resize 错配）。`e347c806`（`prefill_yield.hpp:40-48`：E7 自动 512-token prefill yield 只在 `all_experts_resident && !lends_experts` 时默认开；否则把多 K prompt 切 512 块会让 PCIe 专家重复流式 ~20x、并迫使 decode 轮落到 CPU worker） | ninfer 无 `prefill_yield`/`STRATA_Q4_TIER_RESET`，但已有 idle-aware 自适应专家路径：`src/core/expert_route_adaptive.h:6,66-86`（idle boundary 清 snapshot 重建 hot set、warmup 隔离）、`src/core/expert_heat_policy.h`、`src/core/expert_profile_policy.h`、`src/runtime/engine/model_instance.cpp` 的 idle controller/seat re-plan。先只读审计：idle 后 seat/heat/residency 是否被改写、下一请求 prefill 是否因此 miss/PCIe 重拉；若成立，参考 Strata 在“请求开始前”恢复基线 residency/usage 或至少让 prefill 阶段固定基线 seat | 针对用户问题“idle state transition 后 prefill 变慢”：Strata 的线索是 adaptive tier 的 residency/usage 在请求间漂移，以及专家未全驻留/借槽时的 prefill 切片会把慢放大 ~20x。修好后可同时改善恢复后 prefill 与重复 greedy 一致性 | 中；ninfer 的 idle 学习是特性，复位可能牺牲热集收益 → 做成 opt-in 或仅 warmup/首请求保护，需要 A/B（重复请求 greedy ids、prefill tok/s、TTFT） |
| **P1** | **DFlash2 paged solo deferred taps + pageable 回退 + direct-context 恢复** | `07e774e8`（`tap_pages.hpp` 新增 `reserve_indexed/clear_indexed`；`dflash2.cpp` 把 deferred tap 从 80+ MiB 整体 pinned 改成 64-row page（每页 ~2.5 MiB），`cudaHostAlloc` 被 WDDM/OS 拒绝时透明退回 pageable host RAM 并打一次日志；`generate.cpp` 的 `defer_solo_df2` 失败时回退直接 `df2.context()`，不再杀引擎） | 先看 ninfer 是否有等价 deferred-tap 路径（`git grep -i 'defer\|tap_ring\|dpend' src/ops/dflash2 src/models/common/text_arch/execution/draft.cpp`；若没有则记 N/A）；若有：`draft.cpp`/`program/decode.cpp` 的 DFlash tap staging、pinned 分配改分页+回退，目标减 WDDM pinned 峰值 | 降低 sologreedy/DFlash2 在 Windows WDDM 下的 pinned 内存压力与分配失败；避免 pinned 被拒即引擎退出 | 中；pinned/pageable 混用要记录每个 page 来源并在析构/clear 正确释放（Strata 用 bitmask）；回退路径要保证同步语义一致 |
| **P2** | **可选/分屏图先让 VRAM**（若 ninfer 有多图 profile/分屏图） | `15245b90`（`verify.cpp:9370-9406` `evict_window_graph`：普通窗口缺 VRAM 时先驱逐 `STRATA_TOPK_SPLIT_AT` 的 split graph bank，再动普通图；清 `launched_` 使下次重捕为冷首启；加零 GPU host 测试 `qsa_topk_fallback_test`） | `src/models/common/text_arch/program/graphs.cpp`、`planning/graph_profiles.cpp`、`decode.cpp` 的图驱逐/重捕逻辑 | 若 ninfer 有可选图 bank（或未来 hybrid 分桶）：防止辅助图挤掉主验证图导致 eager/拒绝；图捕获失败时的确定性回退 | 低-中；ninfer 目前图 profile 结构简单，可能无对应分屏图，先确认再动 |
| **P2** | **QSA spare index key 在拒绝投机 token 后恢复** | `da903005`（`qsa_rewind_row(first,proposed,kept,stride)`：被拒后缀可能填了前缀的首个未完成 block；`native_qsa_restore_spare` 从 `dead` 池恢复 pooled key 并重算 block_pos；接入 `commit_tree16/commit_tree/commit/drop_window/batch_commit_rows/commit_slot_prefixes_async/pl_commit_async`；`qsa_append_groups_parity` 加 rewind parity） | ninfer 的 QSA 索引器是自有 layout：`src/ops/softmax_attention/qsa/**`、`qsa_tree16_ops.cu:1314,1700`（`qsa_tree16_commit_index_tail`/stream 版），无 `pooled/dead/spare` 结构（grep 0）→ **代码不适用**；仅当 ninfer 引入 pooled/spare indexer 行时按此语义补 | 无直接收益；作为 tree/streamed accept 的验证不变量：`kept<proposed` 且跨 4-token block 边界时，accepted path 重建的 index tail/key 必须与“从头只 append accepted”逐位一致 | 低；先在 host/GPU parity 加“reject 跨 block 边界”用例，不改 kernel |
| **P2** | **验收/精度类修正与默认策略** | `b699dafc`（`gdn_gate` CUDA kernel 对 `n_tokens>1` 只写第一个 token 的 gate：`n=n_tokens*h_v` 但 kernel 条件原是 `i<h_v`；改为 `i<n`，3-token vs 3 次单 token parity）；`d2e6cbe0`（部分 bit-plane head block 里没有输出 tile 的 warp 提前 return，导致后续 warp 共享激活 4..15 token 行未加载→错误 greedy token；改为先加载到最后一个 barrier 后再 return）；`0938cf32`（Q8_1 prefill 量化：FP16 可表示的最小 scale 以下会抹掉非零块，`d=max(amax/127, 2^-24)`）；`9b23460e`（Ada q4_lite 把 `STRATA_PF_GEMM_W8A8` 从默认改为 opt-in：RTX 4090 Compact prompt top-1 降到 90%、KL mean 0.03310/max 0.39568，只换 ~4-8% prefill）；`026ad1bb`（IQ4_XS 多列 MMVQ 恢复逐位 parity） | ninfer：`src/ops/gdn_control/**`、`src/ops/loop/loop_adapter.cu:549-560`（`loop_gdn_ab_epilogue` 已按 `n_tok*hv` 覆盖每个 token，**无同款 bug**；建议补 3-token vs 3×1-token parity 测试防回归）；ninfer 不用 Strata 的 `vhead_bitplane`（`d2e6cbe0` 不适用）；`0938cf32` 查 ninfer `src/ops/act_quant`/q8_1 量化器是否有同类下溢；`9b23460e` 是默认策略先例：**影响 top-1/KL 的 prefill 优化不要默认开**；`026ad1bb` 仅当走 IQ4_XS 路径 | 若 ninfer 无同款 bug，收益为 0，但把“多 token verify 的 GDN gate 必须覆盖所有 token、wide head 最后部分 block 的 warp 必须都参与激活加载、Q8_1 极小 scale 不能归零”作为 round-10 接受率核查/单测清单 | 低；`b699dafc` 是严重但 ninfer 架构不同；wide BF16TC 是否影响接受率见 §4 |

## 2. 用户问题专答：Tree-16 默认 ON 的短 greedy 代价，Strata 怎么做

### 2.1 Strata 的 Tree-16 默认不是“无条件 ON”

- 默认值：`STRATA_DF2_TREE16_CAL=1` 只由 `nv_defaults.cpp` 在 **Ampere（`:176`）与 Ada（`:239`）且
  `main_vram_bytes >= 20 GiB`、`STRATA_Q4_LITE` 构建**下设置；Blackwell sm_120 保持原生 BW_DEEP_SPEC 线性 DFlash2。
  注释写明校准 Tree-16 在 RTX 4090 上 +17.3%、RTX 3090 上 +20.6%，“lossless parity”。
- 但 `generate.cpp:5751-5758` 在 nv_defaults 之前记录用户是否**显式**设置 env，并提供自动门禁：
  ```cpp
  const bool user_df2_tree16_cal_env = (std::getenv("STRATA_DF2_TREE16_CAL") != nullptr);
  const auto df2_tree16_cal_allowed = [&]() -> bool {
      const int req_spec = (o.mtp_max_t > 0 ? std::min(o.mtp_max_t, o.spec) : o.spec);
      return user_df2_tree16_cal_env || (o.draft_conf <= 0.0 && req_spec >= 8);
  };
  ```
  server（`:21268-21269`）和 CLI（`:43300-43301`）都先过这个门；显式 env=1 永远可用。
- Strata 控制层给 Qwen4-35B-A3B DFlash2 的默认参数是 `--spec 6 --draft-conf 0.35`
  （`terminal/strata_control/drafting.py:372,1238,1662`；`DRAFT_CONF=0.35`，`QWEN4_GGUF_WINDOW=6`）。
  **在这套默认下 `draft_conf>0` 且 `req_spec=6<8`，自动 Tree-16 不启用**。用户必须显式 `STRATA_DF2_TREE16_CAL=1`
  或采用 `--draft-tokens >= 8` 且不设正向 `--draft-conf`，才会吃到 v0.2.48 默认的 Tree-16。
- 对比 ninfer：`dflash2_tree16.h:61` 的默认 ON 没有任何 `draft_conf`/`req_spec` 条件；`tree16_state.h` 的
  proposal/verify 门禁也不看这两项（grep `draft_conf` 在 tree16 相关文件 0 命中），所以 ninfer 在短窗
  （如 `--draft-tokens 4`）或用户开了 `--draft-conf` 时仍会付 selector/frame/树验证的代价。建议直接移植这个
  门禁（默认值对齐 Strata：explicit env 覆盖；unset 时仅在 `draft_tokens>=8 && draft_conf<=0` 自动启用）。
  **注意**：当前 live 的 `--draft-tokens 12` 且默认 `draft_conf=0` 会通过门禁，短 greedy 主场景的成本仍需靠
  §2.2/§2.3 解决；门禁只是消除不该跑树的那部分轮次。

### 2.2 校准 EV 宽度裁剪（P0，未移植）

- `Rtx30SpecSelector`（`include/strata/core/rtx30_q4_draft.hpp:24-320`）是纯 host 的在线成本/接受率模型：
  - 线性：`E_cal[C(T)] = 1 + Σ clamp(pos_cal[d] * Π p[j], 0, 1)`，`pos_cal[d]` 用 EWMA 的 `accept>d / raw_surv[d]`
    在线校准（DFlash2 先验 0.94/0.86/0.78/0.70/0.64，逐深度更保守）。
  - Tree16：`E_cal[C(T)] = 1 + tree_cal * Σ_{u=1..T-1} reach[u]`，`tree_cal` 也用实际 accepted vs
    `last_tree_raw_acc_` 在线 EWMA。
  - 代价：`effective_ms(T, ec, draft_ms_saved) = max(0.5, est_ms(T)-draft_ms_saved) + GDN 拒绝惩罚 + miss 惩罚`；
    `ms[3 context buckets][T]` 来自 sm_86 实测先验表并在线 EWMA，按 miss_frac 在 resident/spilling 两套先验间
    连续插值，3 个上下文桶（<3K、3K..12K、>=12K），带 1.5% 迟滞（`STRATA_RTX30_Q4_HYST`）避免宽度抖动。
  - `choose_cal_tree16_T`（`generate.cpp:508-556`）不是逐 T 取整，而是只在离散宽度调色板
    `{2,3,4,6,8,12,16}` 上比较 `rates[T]=ec/effective_ms(T)`；注释明确“stay inside the bit-exact multi-row
    verify kernel family (avoiding stock T==1 GEMV vs T>=2 rounding cliffs) while cutting cold CUDA graph
    captures and VRAM in half”。若选中宽度是线性前缀，则不走树（直接用 drafts）。
  - 接线：server `generate.cpp:40360-40374`、`:38926`（`cal_tree16_server_ev_enabled`）；CLI
    `:44756-44780`；每轮结束 `:45063-45067` 调 `observe(T, round_ms, accepted, is_tree, miss_frac)`。
    `STRATA_RTX30_CUDA` 在 `engine/cmake/backends/cuda.cmake:8-9` 对所有 NVIDIA CUDA 构建定义，因此该逻辑在
    4090 的 CUDA 构建可用。
- ninfer 现状：`dflash2_tree16.h:396-418` 已抄了 `Tree16WidthPolicy` 枚举与 `select_tree16_width_policy`，
  但生产代码**没有调用**（grep 只在头文件与 `tree16_host_test.cpp`）；`draft.cpp:1421-1424` 恒取
  `tree16_nodes = min(kTree16MaxNodes, real_columns+1)`，即满 16 节点；`tree16_verify.h:116-120` 明确写
  “FullCap width (the calibrated EV width selector needs an Rtx30SpecSelector equivalent and a log_z_tail producer,
  neither of which ninfer has yet)”。所以 ninfer 没有“按接受率/代价自适应缩树”。
- 移植要点：把 `Rtx30SpecSelector` 的 EV 部分做成纯 host 头（先只做 `choose_cal_tree16_T` 与精简的 `ms/EWMA`，
  不必一次搬 3 桶线性 MTP 全量）；**reach 必须来自不需要新增同步的通道**（Strata 读 mapped `h_out_` 的 plan slot，
  `dflash2.cpp:1983-2000`；ninfer 的 `PackDrafter::read_tree16_plan` 目前只给 probe 用），或者把选择放到 device
  侧、只把选中的标量带回 Finish ingress。先验表是 RTX 3090 Ti 数据，4090/ninfer 的每轮耗时结构不同，建议
  以 ninfer 实测 warmup 覆盖先验或把先验标为可调。
- 风险：宽度变小会把“树验证从 N 列变 T 列”，必须保持 `T >= 2` 且 plan 是可达前缀；reach 取自 ninfer 自己的
  selector（与 Strata 的分数校准不同）；不要因为 EV 的 host 读回引入新同步，否则抵消收益。

### 2.3 Tree-16 捕获化（P0，结构性最大项）

- ninfer 现状（`decode.cpp:2964-3070`）：`use_cuda_graph && NINFER_DF2_TREE16_CAPTURE(默认 ON) &&
  df2_tree16_cal_enabled() && tree16_scratch_headroom_bytes != 0` 且满足 greedy/grammar/KV/GDN/PLE/headroom/
  QSA subset/full extent 时，置 `tree16_eager_round`，让 Finish 走 `finish=nullptr` → `capturing==false` →
  draft.cpp 的树 verify/accept 全部 eager，其它轮才用捕获的 Finish 图。文档
  `dflash2-tree16-capture-t65.md` §3 列出三个未做项：(a) 设备侧 accept/commit 读 path/counts 不 D2H；(b) 树帧
  ingress（T/parents/visible/frame 指针）进 round buffers；(c) 图 key 含树布局；还有 (d) selector/frame 进图。
- Strata 的做法正好是这三步的参照：
  1. **verify 图**：`run_tree16`（`verify.cpp:8700-8735`）只是设 `active_tree16_=&tree` 后调用普通 `run(T, tok, ...)`。
     `stage_inputs`（`:7115-7130`）把树 plan 转成 `pack_tree16_dfs_ops(parent,T,h_tree_parent_+kTreeCap)`，并把
     `h_tree_parent_/h_tree_anc_`、每节点 `h_step_`（`pos0+depth[t]`、`n_kv`、`n_bid`、selection width）和
     `h_pos_/pk/pi` 全部写进 host 侧 mmap staging；捕获记录里 `copy_i32_from_mapped(d_tree_parent_,m_tree_parent_,
     2*kTreeCap)` / `d_tree_anc_`（`:2850-2852`）把元数据拷进 device，后续 kernel 读 `d_tree_parent_/d_tree_anc_`
     （GDN/PLE/QSA 的树注意都从这里取）。图按 **宽度 T** 复用，不按树形状捕获；每轮只改 mapped host 内容。
  2. **commit 图**：`capture_commit_tree`（`:8600-8695`）一次捕获 `commit_tree_exec_`，图内 `copy_i32_from_mapped`
     取 `d_tree_commit_`/`commit_`，然后做 `gdn_tree_commit_layers`、`qsa_tree_compact_kv_layers` +
     `qsa_tree_compact_idx_raw_layers` + `native_qsa_indexer_append_steps_layers`、`copy_indexed(ple.hist,...)`、
     `tap_tree_compact`；`commit_tree16`（`:8790-8875`）只把 greedy path/n_keep 写进 mapped
     `h_tree_commit_`/`h_commit_` 再 `cudaGraphLaunch(commit_tree_exec_)`（可选异步 commit event）。
  3. 树路径只在 `run_tree16` 里因 `is_linear_prefix` 退化为线性 `run`，没有 eager Finish 分支。
- 对 ninfer 的落地建议（按风险/收益拆）：
  - **Phase A（较小）**：继续用现有 device `df2_tree16_accept_greedy`（draft.cpp:2410 一带）产 path/emitted/
    accepted/licensed_counts，但把 Finish 图从“verify+accept 一体化”改成 Strata 式“捕获 verify 图（树元数据
    作为 mapped 输入）+ host greedy walk + 独立捕获 commit 图”；先只把 accept/commit 中能用 mapped 输入表达
    的部分（path/counts/positions）移出 eager，保留 GDN/PLE/QSA commit 的 host 路径作为 fallback。
  - **Phase B（大）**：把 GDN tree commit、QSA index tail/leaf compact+append、PLE per-node hist、taps 的设备侧
    op 做成读 mapped path/counts 的图内序列（ninfer 已有 `tree16_gdn_commit_path`、`qsa_tree16_commit_index_tail`、
    `qsa_tree16_stream_commit_index_tail` 等可复用）；之后移除 `tree16_eager_round` 的默认 bypass，
    恢复 `NINFER_DF2_TREE16_CAPTURE=0` 作为回退。
  - 预期：把 short greedy tree 轮从 eager 拉回图捕获/回放，直接针对 round 9 测到的 93.6 vs 122.7 tok/s；
    风险是热区改动大、需要逐位/逐 ULP 门禁（树路径已有非逐位舍入差，以 accepted path/state hash 与 chain
    对拍为准）。

### 2.4 Strata 的其它相关策略（不要误解）

- **`UbTreeRegimeGate`**（`include/strata/spec/ubtree.hpp:549-611`）确实是一个“按接受率决定是否开树”的
  deterministic gate：低接受 regime（hard prose/reasoning）开树，高接受（code/boilerplate）保持零开销线性
  路径；有 `kWarmupRounds=6 / kOnThresh=3.15 / kOffThresh=3.55 / kAlpha=0.125` 的 EMA 和
  `latch_round0(e_lin,3.60)` 的一次性 latch；但接线（`generate.cpp:44143,45042-45048`）只用于
  `ubtree_mode`（T<=8 UBTree / hybrid suffix），**不是 calibrated Tree-16**。ninfer 若做 Tree-16 的
  高接受绕过，可作为设计借鉴（默认 off/opt-in），不能声称是 Strata Tree-16 的既有默认。
- Strata 在 server 模式对 calibrated Tree-16 还允许非 greedy（`generate.cpp:38899-38905`：temperature>0 时
  走 `gumbel` 采样；CLI `:43377` 同），并加一堆 `logit_bias/logprobs/grammar(fol)` 排除；ninfer 的 Tree-16
  仍 greedy-only。这不是短 greedy 成本项，但说明 Strata 的 Tree-16 范围比 ninfer 宽，移植时不要误把
  `gumbel` 条件带进来。

## 3. 方面 1：Tree-16 / tree drafting / streamed QSA 的 verify/commit 与接受率

- **v0.2.48 无新 Tree-16 内核/selector**：`-G 'tree16|TREE16'` 只命中 `44eeb59e`（TP=2 多卡的 tree verify
  hardening，`verify.hpp/verify.cpp/tp2_comm.cu`；单卡 4090 不适用）。Tree-16 仍靠 v0.2.47 的策略+捕获路径。
- **QSA spare index restore**（`da903005`）：Strata 的 q4_lite QSA indexer 有 pooled/spare/dead 行；被拒后缀
  可能填了前缀首个未完成 4-token block 的 pooled key，accepted-prefix replay 不会覆盖它，故在
  `commit_tree16/commit_tree/commit/drop_window/batch_commit_rows/commit_slot_prefixes_async/pl_commit_async`
  都调 `rewind_qsa_prefix` → `native_qsa_restore_spare`（kernel 从 `dead` 拷回 `pooled[row]` 并写
  `block_pos=(row-1)*R`，Q8 pooled 再量化）。**ninfer 没有这套 pooled/spare 结构**（`qsa_layer`/`qsa_tree16*`
  grep `spare|idx_dead|pooled|block_pos` 0 命中），ninfer 的 tree/streamed QSA commit 是自有
  `qsa_tree16_commit_index_tail`/`qsa_tree16_stream_commit_index_tail` → 代码不适用。可借鉴的是**验证不变量**：
  `kept < proposed` 且跨 4-token block 边界时，accepted-path 的 index tail/leaf 与“只 append accepted tokens”
  必须逐位一致；建议给 ninfer 的树/链 commit 加跨块 reject parity（host/GPU 均可，不跑服务）。
- **没有新的 shadow cache 机制**：Strata 的 verify 只写 column-addressed KV scratch、GDN/PLE 从 base 重算、
  persistent authority 到 accept 才动；这与 ninfer task-66 已做的 streamed shadow verify+commit 同构。
  `07e774e8` 的 deferred taps 是 DFlash2 draft context 的 host 缓冲，与 verify shadow 无关（见 §4）。
- **接受率**：v0.2.48 没有改变 `tau=1.5,beta0=0.5,beta_deep=0.5,gamma=1.0` 的 calibrated 先验；Strata 的校准
  发生在 `observe()` 在线 EWMA（`tree_obs_hit_/tree_obs_raw_`），以及 EV 宽度选择。ninfer 若移植 EV，应当用
  ninfer 实测 accepted 来更新 `tree_cal`，不要直接套 Strata 的 sm_86 先验。

## 4. 方面 2：DFlash2 / MTP 接受率

- **v0.2.48 的新增直接收益**：`5cfeb00b` sm_89 DFlash2 drafter Q4/Q8 GEMM 调度（见 Top 表，bitwise，+0.49% TG /
  +0.63% PF RTX 4090）；`9452d2ce` 把它和 `STRATA_PF_FUSED_TILE=32`、`STRATA_PLE_BATCH_FUSED=1`、
  `STRATA_IQ4NL_GATHER_VECTOR=1`、`STRATA_GDN_AB_KBURST=1` 设为 Ada q4_lite 默认（`nv_defaults.cpp:229-246`）。
  ninfer 侧可只取 `df2_q4_auto`/`df2_q8_auto` 的 sm_89 表（`dflash2_kernels.cu:2148-2195`），其余是 Strata 自有
  kernel layout（ninfer 的 GDN control 是 `src/ops/gdn_control` 融合投影+epilogue，不是 `gdn_ab_multi`；PLE 是
  2560 宽 `ple_layer.cpp`，不是 Strata 2048 宽 `native_ple_postops`；MoE prefill 是 `ggml_grouped_prefill`/
  `w4a8`，不是 `moe_fused_iq`），不能直接搬。
- **`07e774e8` DFlash2 paged solo deferred taps / pageable fallback / direct-context recovery**：见 Top 表 P1；
  先确认 ninfer 是否有 deferred-tap 路径。Strata 用 64-row page（~2.5 MiB）替代 80+ MiB monolith，`cudaHostAlloc`
  失败回退 malloc 并记录，`defer_solo_df2` 失败回退 `df2.context()`；这对 WDDM pinned 压力/稳定性直接有利。
- **`42ee8368`**：除 GDN AB kburst（`verify_kernels.cu` gdn_ab_multi 对 aligned n_tok 4..8 用
  `gdn_ab_wide_kburst_kernel`；ninfer 无同 kernel）与 HC L2 prefetch（`fused_gr.cu` q8_up prefetch，opt-in）
  外，还有 DFlash2 `STRATA_DF2_HEAD=native` 与 `STRATA_PEER_HEAD_SPLIT=1` 不兼容的显式 guard 和 draft vocab
  校验——那是多卡 peer head split（ninfer 单卡无），不适用。
- **MTP/prefix/tier0**：v0.2.48 没有新的 tier0/prefix head 接受率改动（`grep tier0|vocab` 无 q4_lite CUDA 提交）。
  `cc35f83b` + `9452d2ce` 是 single-GPU `--batch-mtp` 的短 follow-up“原地读”：固定 KV 的 `--batch-mtp` 默认
  `STRATA_SLOT_READ=1`，slot 在自己的窗口里读会话下一轮（每窗口最多 2 token，`STRATA_SLOT_READ_MAX` 默认 1024
  new tokens，pictures/pinned prefix/logprobs 走原准入）；docs/BATCHING.md 说明首次 prompt 仍走常规路径、若更慢
  可关。**ninfer 只有在确认已有 `--batch-mtp` 多槽路径时才适用**（grep `batch_mtp` 只看到 text.cpp 的
  `batch_mtp_kv` 名字，未见 slot-read 逻辑）；否则记 N/A，不引入。
- **接受率/verify 精度修正**：
  - `b699dafc`（GDN gate 多 token 只写首 token）——会直接污染 T>=2 的 verify 输出、压低接受率；ninfer 的
    `loop_gdn_ab_epilogue` 已 `if (idx >= n_tok*hv) return; idx%hv` 覆盖全部 token，`gdn_control` 的 gemv/mma 也按
    T 列循环，**无同款 bug**；建议补一个 3-token vs 3 次单 token 的逐位 parity 用例（不跑服务）。
  - `d2e6cbe0`（bit-plane head 部分 block 的激活加载缺失）——只针对 Strata 的 `vhead_bitplane.cu`；ninfer 无此
    kernel，不适用；如果 ninfer 未来上 wide head，注意“最后部分 block 的所有 warp 都必须参与激活加载”。
  - `0938cf32`（Q8_1 prefill 量化极小 scale 归零）——只有当 ninfer 有同类 Q8_1 prefill 量化路径时才需查
    `max(amax/127, 2^-24)` 的 floor；否则不适用。
  - `9b23460e`（Ada q4_lite 把 `STRATA_PF_GEMM_W8A8` 移出默认）——**精度/接受率先例**：Strata 为 ~4-8% prefill
    提速，默认开启会让 RTX 4090 Compact prompt top-1 掉到 90%（KL mean 0.03310/max 0.39568），于是改 opt-in。
- **wide BF16TC 默认是否影响接受率**：
  - Strata v0.2.48 **没有改动** `STRATA_HC_BF16TC` 的默认：Ada/Ampere 的 q4_lite 默认仍是 `STRATA_HC_BF16TC=1`
    （v0.2.47 起；`nv_defaults.cpp` 的 Ada q4_lite 块），而 calibrated Tree-16 的 +17.3% RTX 4090 声明就是在这套默认下
    测的；v0.2.48 没有“wide BF16TC 降低接受率”的 upstream 结论或修正。
  - 相关线索只有 `b699dafc`（verify 多 token 精度 bug）和 `9b23460e`（prefill 精度影响 top-1/KL 时降级为
    opt-in）。ninfer 的 wide BF16TC（`NINFER_HC_BF16TC*` 默认 ON，`wide_pair_policy.h:79-86`，`hc.cpp:80` 接入
    T=9..24/NG4 T=25..32）是 BF16 Tensor Core 近似路径（Strata parity 容差 2e-4）；本轮 round 8 tree 质量表已
    见 tree/chain 接受率在某些 prompt 上有差异（如 poem 37.0% vs 54.4%），**但没有把差异归因于 wide BF16TC**。
    建议做一次 ninfer A/B（`NINFER_HC_BF16TC=0` vs 默认，固定 prompt、greedy、同 draft 参数）：比较 chain
    accepted/reached、tree accepted、首差 token；若 wide=0 时接受率/ids 回到 v1.2.1 期望，则把 wide 默认限制到
    长窗口或改 opt-in（参照 `9b23460e`）；否则保持默认。这是“需要 ninfer 实测确认”的项，不是 Strata 可移植补丁。

## 5. 方面 3：CUDA Graph / hybrid capture

- **Strata v0.2.48 没有“短 frontier 捕获、长 frontier eager”的通用策略**；它的图模型是：
  - 窗口图按宽度 T 分桶捕获（`exec_[bank][T]` / `exec_nr_[bank][T]`，`verify.cpp` 的 `capture`/
    `evict_window_graph`/`drop_window_graphs`）；`WindowWidthContract`（`include/strata/execution/
    window_width_contract.hpp`）把 runtime_max_rows 映射到 tile/scratch 档；没有按 frontier 长度切换捕获/eager。
  - 可选 split-TopK 图（`STRATA_TOPK_SPLIT_AT`，长上下文的 selector 分屏图）是第二图 bank；`15245b90` 让
    普通窗口在 VRAM 不足时**先**驱逐 split 图（再驱逐普通图），清 `launched_` 让下次为冷首启，并加 host 单测。
    这适合移植为 ninfer 的“多图 bank 的 victim 优先级”规则；若 ninfer 只有单一 Finish 图 bank，则只是设计参考。
  - **真正与 ninfer hybrid 问题对应的是 Tree-16 捕获化**（§2.3）：Strata 把树元数据/mapped 输入放进按 T 捕获的
    verify 图 + 独立捕获的 commit 图，不再为树单独 eager。ninfer round 9 的结论“直接捕获 262K 长 Finish 图
    让 64k decode 从 57.8 掉到 25.7”是 KV residency/长包络问题，与 Strata 的短树捕获不矛盾：短 greedy 树轮
    应能留在小宽度图里，而长上下文（>4*S）本来就 tree-ineligible、保持 captured chain。
- **KV host residency / trim**：Strata 对应机制不在 v0.2.48 新增；`07e774e8`（paged deferred taps）是 host
  pinned 压力的 DFlash2 侧优化；`d871a7ac`（B12）在 100% 专家 GPU 驻留后释放 redundant 11-20 GiB host RAM
  arena（含 pinned），改 zero-RSS lazy FileExpertSource 回退（`STRATA_KEEP_RESIDENT_ARENA=1` 可保留）。ninfer
  若在 4090 上存在“全专家驻留仍保留大 host arena/pinned”场景，可参考，但 q4native+C8/262K 大概率专家不全驻留，
  优先级 P2。`56cfb772` 的 Windows pin 余量见 §6。

## 6. 方面 4：prefill 性能与 idle 状态

### 6.1 idle → prefill 变慢的 Strata 线索（重点）

1. **`b08e6074` + `bb220445`（adaptive tier reset）**：Strata 的 adaptive tier 会按运行中 swap 改 VRAM
   residency（以及 fetch admission）；文档直说“每个请求之后运行的专家集与第一个请求不同 → greedy 漂移”，
   所以 serve `resume==0` 时把首请求的 `host_res/usage/round/slots` 快照放回（`q4_tier_reset.hpp` 的
   `tier_reset_plan` 生成需要回填的 (slot, layer, expert)，替换前先填回；默认开，`STRATA_Q4_TIER_RESET=0` 关）。
   `bb220445` 修了 elastic resize 后用 `xcache.slots()` 而不是 `live_slots()` 做判断。ninfer 有 idle 边界清
   snapshot/重建 hot set 的机制（`expert_route_adaptive.h:6,66-86`）和 `model_instance.cpp` 的 idle/seat
   controller；若 idle 后 prefill 变慢，先只读确认：idle 是否触发了 seat re-plan/heat prior reset/repivot，
   使下一请求的专家命中集与 warmup 时不同 → 首轮 prefill 走 host/PCIe miss；参考 Strata 在请求开始前恢复
   baseline residency/usage（或仅 warmup/首请求保护），A/B 重复请求的 greedy ids、TTFT、prefill tok/s。
2. **`e347c806`（prefill-yield 只对全驻留且不借槽）**：注释量化了风险——自动 512-token yield 把多 K prompt
   切成 512 块时，专家未全驻留会让 PCIe 专家流式重复 ~20x，并迫使中间的 decode 轮走 CPU worker。ninfer 当前
   没有 `prefill_yield` 路径（grep 0），但如果 round-10 的混合 prefill/decode 或 serve 调度引入“prefill 切片让
    decode 插入”，必须把默认限制在 all-experts-resident 且 prompt 路径不借 expert slots；显式 CLI/env 覆盖。
3. **`56cfb772`（Windows WDDM 启动链）**：
   - Windows q4_lite 把 cuBLAS 预热改为**同步**执行且在 expert-arena `cudaHostRegister` 之前
     （`generate.cpp:12602-12626`），避免 WDDM 驱动锁竞争/退出竞态（同 `c5e7f2dc` 的 `warmup_thread.hpp`：
     自 join guard、main 前 Join；注释记录并发预热+pin 曾把预热从 ~0.2s 拉到 9.3-19.6s、到就绪多 5-15s）。
   - auto KV-spill 的 WDDM 上限现在扣除 `pin_reserve_bytes`（soft+hard pinned reserve，`pin_reserve_total_bytes`）
     与 `later_host_bytes`（`kv_auto_spill.hpp:102-130`）；`sliced_fallback_needs_wddm_cap` 在 Windows
     <=36 GiB 物理 RAM 时对任意非空 arena 都启用（不再要求 arena > RAM/2），因为 whole-arena pin 已失败过
     （`pin_by_need_cap.hpp:32-40`）。
   - 对 ninfer：host KV 预算已有 `later_host_bytes` 规则（`host_arena_budget.h:355-416`），可核对是否还缺
     pinned reserve 扣除与 sliced-cap 条件；以及 Windows 冷启动/重启后 cuBLAS warmup 是否与 arena pin 并发。
     这是 task-1/task-7 的 WDDM 范畴，P2，但和“idle/重启后 prefill 慢”可能相关。
4. **`0a9860c3`（streamed-KV loan headroom）**：QSA `kv_mode==1` + `max_context>0` 时，在 `kvg_top` 之上为
   全上下文 streamed-KV staging 预留 slot（按每个 chunk 探测），否则 `--batch>=2` 且 prompt 超过
   `--kv-resident` 时 prefill chunk 会从 4096 掉到 2048。ninfer 没有 `kvg_top` loan/`--kv-resident` 这套
   （QSA 流式用 `KvStreamDeviceState` n_slots/host tier，C8 默认 16384/8192），但这是“QSA window/slots 配置
   导致 prefill chunk 被砍半”的直接上游线索：查 ninfer 在长上下文/idle 后 slot 不足时是否降 chunk/降并发或
   触发 host fallback；目标文件 `ops/softmax_attention/qsa/kv_stream*`、`qsa_layer.cpp`、`program/planning/startup.cpp`、
   `model_instance.cpp`。
5. **`77fb966b`（prefill-head-alias loan bounds）**：elastic VRAM shrink/grow 后 `--prefill-head-alias` 的
   `p.first_first_now` 会 stale（-1 撞 `kNotResident` 或 slot outside arena），触发 prompt workspace 重建
   （~ms 级、chunk 512..2048 重选）。ninfer 无 `prefill_head_alias`（grep 0），不直接适用；若未来加 elastic
   prefill borrow，需要同样的 rebuild/sync 规则。

### 6.2 其它 prefill 性能提交（v0.2.48）

- `06d670f5`：Qwen4 K-quant **32-row tile** for short prefill on Ada，`moe_fused_iq.cu`/`moe_fused_iq_body.inc`
  （`tile_rows(ww,nt)=nt==128?32:nt/32/ww*16`、32-row activation tile、Q5_K super-block swizzle、32-row
  `down_epilogue_coalesced`），Ada 默认 `STRATA_PF_FUSED_TILE=32`。这是 Strata 自己的 K-quant fused MoE prefill
  kernel；ninfer 的 K-quant MoE 走自研 `ggml_grouped_prefill.cu`/`w4a8`，无法直接搬；如果要给短 prompt 做
  32-row tile，是新 kernel（M/L），P2。
- `6a7ee5ec`：batched PLE 归一化 5→3 launch（`native_ple_postops.cu`；2048 列、2560 是 ninfer PLE，layout 不同）；
  概念可借，P2。
- `9909977e`：IQ4_NL token embedding gather 向量化（+0.63% p4096 PF RTX 4090）；只对 IQ4_NL embedding 且
  align float4；ninfer 的 embedding 路径与支持的 Qwen4 GGUF 量化不同，P2/N/A。
- `9b23460e`：Ada q4_lite 把 `PF_GEMM_W8A8` 改 opt-in（精度优先），见 §4。
- `b8e962df`：Q8_0 HC down/up 独立反量化、`skip_bf16_for_hc_q8`（~160 MiB）/避免混合 residency 跳过
  `hc_bf16_view`；仅 Strata GGUF Q8 HC + NativeDense，ninfer 无对应，N/A。
- `d871a7ac`：100% 专家驻留后释放 host RAM arena（11-20 GiB，含 pinned），见 §5，P2。
- 没有新的通用 CUDA Qwen4 host staging/fill thread/depth 调参提交；`3dcc4dfe`（HIP 2x8 MiB pinned bounce ring）、
  `98b22d5b`（Windows HIP H2D 探测）、`4bc74b9f`/`5d25fa5c`（SYCL）均为其它后端，N/A。
- `3db0c4e0`（conversation spill 的 idle 写）：修复 `--conversation-spill-idle-s` 在空闲时反复写 SSD（每个状态只写
  一次、满盘时先删 LRU、写入被拒下个空窗重试）；`e1ca6400`（共享长 system prompt 时保留另一个 agent 的 parked
  conversation）。这两项是 Strata 持久化会话缓存/SSD 层（ninfer 无 `conversation_spill` persistent tier；有
  SSD KV spill），若 ninfer 的 idle 后有 SSD/IO 抖动导致 prefill 慢，可参考“每状态只写一次”的抑制思路，P2/P3。

## 7. 建议的验证/实施顺序（给 lead）

1. **先做 P0 的门禁**（0.5–1 天）：在 `tree16_state.h`/`draft.cpp`/`decode.cpp` 增加 `df2_tree16_cal_allowed`
   等价判断，补 host 单测（unset + spec<8 / draft_conf>0 → 不跑 selector/frame；explicit env → 跑）。用现有
   `tests/ops/dflash2/test_tree16_state.cpp` 风格；不跑 GPU。
2. **做 EV 宽度裁剪的纯 host 策略原型**（1–2 天）：先只实现 `choose_cal_tree16_T` + `Rtx30SpecSelector` 的 reach/
   代价子集，单测覆盖调色板、迟滞、reach=0、T<=1；再决定 reach 传输（mapped plan slot 或 device 选择）以确保
   **不新增 D2H/sync**。与 lead 的 tree16 probe/计时日志对照。
3. **DF2 sm_89 GEMM 表**（小时级）：`dflash2_kernels.cu` 加 sm_89 分支；用现有 `STRATA_DF2_GEMM4/GEMM` 变体对比
   做 A/B，确认与 v17/旧表 bitwise 相同；默认开关对齐 `NINFER_DF2_SM89_GEMM`。
4. **捕获化 Tree-16 另立专项**（task-6/dflash-tree 之后）：先写设计评审（verify 图 mapped 元数据 + commit 图
   device ops），再动 `decode.cpp`/`draft.cpp`/`round_buffers.h`；保留 `NINFER_DF2_TREE16_CAPTURE=0` 与 chain
   fallback，逐位/state-hash/接受率门禁。
5. **idle/prefill 审计**（读代码+现场日志，不跑新 GPU 实验）：查 `expert_route_adaptive` idle 边界与
   `ModelInstance` seat 重规划是否在 idle 触发；对照 Strata `q4_tier_reset` 思路评估“请求开始恢复基线
   residency/usage”或 warmup 保护；同时核对 ninfer QSA stream slots/prefill chunk 是否在长上下文或 batch 变化时
   被减半（对照 `0a9860c3`）。
6. **接受率核查**：加 GDN gate 多 token parity、宽 head 最后 partial block、Q8_1 极小值测试；对 wide BF16TC
   做 ON/OFF 的 chain/tree accepted 与首差 token 对照（这是 ninfer 实测项）。

## 8. 限制

- 只审计了 v0.2.47→v0.2.48 与 4 个问题相关的提交与 v0.2.47 仍有效的 Tree-16 策略；没有逐个展开 277 个提交中与
  Qwen4/4090/Tree-16/图/prefill 无关的（hy4flash、nemochonk、glimmer、dsv41、AMD/Intel/Apple、控制层）。
- 行号是 v0.2.48 的；Strata 上游可能继续前进（本文件抓取时 main=`0ad1f3d24`）。
- ninfer 工作树有队友的 round-10 改动，实际 HEAD/行号以审计时 `e13f1312c` 为准；本文件未修改它们。
- 未运行 GPU/benchmark；Strata 的收益数字均为其 commit/settings-register 注释中的上游自报值，需 ninfer 复测。
