# Round 18 投机（DFlash2 / MTP）接受率与长上下文吞吐调优方案（task-96，只读分析）

日期：2027-01-01。工作树：`H:\TeleAgentWorks\perf-regress`（HEAD `9c007b5bf`，clean）。
**只读分析**：本任务未改任何源码、未跑 GPU、未 commit；唯一新增文件是本方案。
受控环境参考 `H:\repo-current\.temp\perf\r18_arm.py` / `r18_baseline.py`（final build，隔离 serve
`127.0.0.1:11439`，clean env：`NINFER_PREFILL_HOST_STAGE=1`、`NINFER_GRAPH_TRACE=1`、
`NINFER_DFLASH2_FINISH_GRAPH_HYBRID=0`、`NINFER_EXPERT_PROFILE=R:\.temp\qsa_stream\q4_expert_profile.bin`；
args：`--max-context 262144 --max-concurrency 8 --prefill-chunk 4096 --kv-dtype rk4v4
--controller-mode auto --kv-capacity auto --kv-residency-slack-mib auto --kv-evict auto
--wddm-evictable-budget --preserve-thinking --max-pending-requests 16 --default-max-tokens 65536 --vision`；
模型 `R:\model\qwen4_35b_a3b_abliterated_q4native\...ninfer`）。

用户目标：C8 单 lane ≥60 tok/s；state=1 **无 MTP/DFlash2** ≥130 tok/s；开 MTP/DFlash2 时**更高**且
接受率 **>22%**。当前受控基线（lead）：短 greedy 42/128 DFlash2 d7 decode **129.7** / accept **45.7%**；
108K cached prompt DFlash2 d7 decode **65.9** / accept **18.2%**（`decodehost 954ms/64tok`，host 主导）。
本次同时读取到当前 `runs_round18_s1.log`（同脚本同一构建）：短 130.3/45.7%；108K `long_cached_1`
**91.3 / 31.3% (42/134，decodehost 689ms)**、`long_cached_2` **59.8 / 15.5% (32/206，decodehost 1.1s)**、
`long_cold` 77.1/34.6% (9/26)。长请求的 accept 随 follow-up prompt 的 greedy 轨迹波动很大
（15.5%–31.3%），A/B 必须同时看 `long_cached_1/2` 并重复 fresh serve，不能只取单条。

---

## 0. 结论摘要（TL;DR）

1. **长上下文接受率下降是 DFlash2 结构性的**：pack drafter 是 5 层滑动窗口模型（window=2048、
   kRing=2064，`pack_drafter.cu:36`；启动日志 `[dflash2] pack-native drafter ... window=2048`），
   只条件于最近 ~2K target token；108K prompt 下窗口完全落在长文档正文、看不到问题/长程检索信息。
   另有 k 行因素：**k≤7 只用训练 8-row block；k=8..15 走 16-row 扩展块（rows 8..15 是未训练扩展行，
   `draft.cpp:1315-1318`）**，所以 k>7 accept% 明显下滑。历史同口径：q4native d7 64k 20.9% / 65.1 tok/s、
   d8 18.5% / 56.1、d12 12.7% / 55.6；7k d7 26.5% / 81.3 vs d12 17.9% / 73.6；短 45.7% / 122.5 vs
   29.7% / 117.4（round10）。**长上下文 18.2% 不是回归**（v1.2 final6/final7 长输出同参数 12–35%，
   多数 15–24%，见 `dflash2-acceptance-reverify-round10.md` §1.1）。
2. **最值得先测的 DFlash2 杠杆是 k=5/6（不是继续 k7/k12）**：k=5/6 仍走训练 8-row block（与 k7 同一次
   block 前向成本），但目标 verify 宽度从 8 降到 6/7、draft 头/选择列更少，accept% 更高；历史 task116
   （旧构建，13.5k natural prompt）k6 accept 28.7% > k7 21.6%，k5 30.2% > k7，且 k6/k7 的
   accepted/round 接近或更高；在 108K 当前 d7 18.2% 下，k6 有望进入 22–25%、k5 25–28%。
   **注意**：长上下文 decode 现在由每轮 host 主导（decodehost 0.69–1.1s/64tok ≈ **34–36ms/round**；
   `tokens/round ≈ 1 + k·accept%`；d7 18.2% → 2.27 tokens/round → 65.9 tok/s = 34.5ms/round）。仅把
   accept 18%→24% 可把 tokens/round 提到 ~2.7（同 round 时延 → decode ~78 tok/s），但**单靠接受率无法
   超过 no-spec state=1 的 ~130 tok/s**（7.7ms/token）；host decode 修复（round18 并行 task）必须同时落地。
   建议 k 扫描以 **k=6、5、7（基线）、4、8** 为第一优先，k=3/9/10/12 补全曲线。
3. **MTP 是“接受率 >22% + 降低每轮 host”的最强候选**：历史 q4native `--proposal-head full`（默认）
   MTP k3/5/7 accept = **34.95% / 22.87% / 16.50%**（`canonical-benchmark.md:183-186`，-p128 -n128）；
   precision optimized k3/5/7 = 39.66/22.22/16.02；task116 13.5k natural prompt k1 125/130=96.2%、
   k3 148/319=46.4%；4k decode（旧构建）k1 72.5、**k3 91.2**、k6 68.5、k7 64.5。**MTP 最佳 k≈3**
   （k1 接受率最高但 tokens/round 低、decode 反而低；k5 刚过 22%；k7 低于目标）。MTP draft 有**完整
   上下文 KV（own MTP KV，dense attention，`load/mtp.cpp:77-78` 声明 capability downgrade）**，
   长上下文接受率可能比 DFlash2 的 2K 窗口更稳；而 MTP 合并 **Round graph 默认已开**
   （`layer_capture.h` `mtp_round_graph_enabled`），可显著摊薄 host/round。**但 MTP 当前 console 默认
   是 `--spec mtp --draft-tokens 7`（`console.html:3935`），且 Ada 默认 `NINFER_MTP_SPEC_COST=1` 会为
   k7 规划 low=3 窄帧（低帧只能 eager，`decode.cpp:2101-2121`）→ 默认组合大概率不是最佳。**
   第一优先 MTP A/B：`--spec mtp --draft-tokens 3 NINFER_MTP_SPEC_COST=0`（固定 k3，4 行 verify，
   合并 Round graph）、k1、k5、k7 fixed、k7 默认 adaptive。
4. **Tree-16 / EV / TRIM / OBSERVE 对长上下文不可用**：tree 路径要求 QSA dense-equivalent 子集
   `frontier + width ≤ 4*selection_blocks`（selection_blocks=512 → **2048**；
   `tree16_state.h:537-539`、draft.cpp facts `qsa_subset_ok`、decode.cpp bypass 预检），108K 必不满足，
   长请求 0 个 `[qsa-tree16]`。EV/TRIM/OBSERVE 只在 tree 轮生效。短前缀（≤2048）实测 chain 反而高于
   tree/EV/TRIM（round15 短 prompt A：chain_d7 124.8/45.7% vs evtrim_d7 107.3/34.8%），所以
   **Tree-16 默认 off 对“接受率/吞吐”目标正确**；长上下文 tree 需 QSA 稀疏索引下的 per-node tree
   选择/attention（高成本架构项目），不建议本轮做。
5. **默认/recipe 观察**：
   - 引擎 schema 默认 `--spec none`、`--draft-tokens 0`；`--spec mtp|dflash2` 必须显式给 draft
     （`speculative_options.h:38-58`，`schema.cpp:75-77`）。
   - console 页面 LOPTS 默认 `--spec mtp`、`--draft-tokens 7`（`console.html:3935`，帮助文本还写着
     旧的 “DFlash2 自动补 k12”，实际已是 k7）。`cap_console_draft_tokens`（`lmcache_console.py:1058-1091`）
     只在 `--spec dflash2` 且未给 `--draft-tokens` 时补 `_Q4NATIVE_DFLASH2_LONG_DRAFT_DEFAULT=7`；
     **对 MTP 不给默认**（用页面上的 7）。
   - 统一 controller recipe（q4native 262K/C1/2/4/8 默认）：`NINFER_MTP_RESIDENT_EXPERTS=2` 无条件下发
     （`controller_recipe.h:582`；MTP 专用 raw Q8_0 3 bank 816MiB，exact，无 MTP banks 时 inert）；
     `--spec mtp` 时追加 9 个 MTP graph env（`controller_recipe.h:620-629`：`NINFER_SPEC_GRAPH`,
     `CPU_DOORBELL`, `CPU_DOORBELL_GRAPH`, `POOL_ADMIT/SEAT/UPLOAD`, `AHEAD_BARRIER`,
     `SKIP_DRAFT_AHEAD`, `PUBLISH_FILL_WINDOW`），非 MTP 不下发。console tuned 路径同样只在
     `--spec mtp` 加这 9 个（`lmcache_console.py:914-924,1159-1163`）。
   - 引擎 graph 默认：`graph_feature_enabled` 缺省 on（`layer_capture.h:13-20`）；MTP merged Round graph
     默认 on，`NINFER_MTP_GRAPH_ROUND=0` 才回退 VerifyAccept+eager Draft；但它要求 `chosen_window ==
     draft_window`（低自适应帧 k3 仍 eager）且拒绝 `NINFER_MTP_QSA`/probe 类 env。
   - Ada 4090：`NINFER_MTP_SPEC_COST=1` 在 MTP 且 wide>1 时默认开（`model_instance.cpp:~7280`），
     规划 low=wide/2（k7→low3，k3→low1！），per-lane 多数票选帧；`NINFER_MTP_SPEC_COST_PROBS/PERSIST=1`
     为 V2 可选；`NINFER_MTP_QSA` 默认 off（task104 结论保持 off）。
   - **低风险默认建议（须 A/B 后）**：a) console MTP 默认 draft 7→**3**（同时配 `NINFER_MTP_SPEC_COST=0`
     或后续给低帧捕获图）；b) DFlash2 长上下文默认 k7→**k6 或 k5**（`_Q4NATIVE_DFLASH2_LONG_DRAFT_DEFAULT`），
     或做“短 k7 / 长 k6”的上下文自适应（代码中等成本）；c) 修正 console 帮助文本 k12→k7、补
     `--draft-conf` 选项；d) 不建议把页面默认 `--spec` 从 mtp 改成 dflash2 或反之，除非产品决定
     以长上下文吞吐为主（当前 live 用显式 `--spec dflash2 --draft-tokens 7`）。引擎
     `NINFER_MTP_RESIDENT_EXPERTS=2`/MTP graph env/`--proposal-head full` 保持现状。

---

## 1. 基线与口径（先读）

- 接受率口径未变：serve 日志 `dflash2 accepted X/Y (Z%)` 或 request log
  `speculative_accepted_tokens / speculative_draft_tokens`（bonus/root 不计；分母是实际 extent）。
  `accepted_per_position` 已写入 request log JSON（`request_log.cpp:346`），是定位长上下文掉点的
  第一手数据。DFlash2 Finish 统计在 `decode.cpp`（accepted_i ≤ extent，round/extent/fallback 规则）；
  Tree 轮同口径。
- 每轮模型：`tokens/round ≈ 1 + accepted/round`（满窗 `accepted/round ≈ accept% × k`；预算尾轮/
  fallback 轮除外）；`decode ≈ (1 + accepted/round) / round_wall`；`round_wall = decodehost/round +
  device wait + submit`。**108K 当前 d7：accept 18.2% → 2.27 tokens/round；65.9 tok/s → 34.5ms/round；
  decodehost 954ms/64tok → 约 34ms/round（host 主导，占 round 95%+）**。`long_cached_1` 91.3/31.3%
  → 2.19 accepted/round → 3.19 tokens/round → 20 rounds → 35ms/round（decodehost 689ms→34.5ms/round）。
  即每轮 host 成本与 k/accept 基本无关（≈34–36ms/round），**长上下文吞吐 ≈ tokens/round ÷ 35ms**
  → 要提高必须同时 a) 提高 tokens/round（更优 k/MTP），b) 降低 host/round（round18 并行）。
- 轨迹方差：`long_cached_1`（follow-up 1）与 `long_cached_2`（follow-up 2）accept 31.3% vs 15.5%，
  与 prompt 末段文本/greedy 轨迹有关，不是缓存问题；默认参数变更验收须两 prompt × ≥2 fresh serve。
- 反例/注意：`--max-tokens 8..16` 探针会把首轮 extent 从 k 截到 7 等，**不能用短输出小样本测 k 的
  稳态接受率**（round10 已记录）；长上下文 A/B 用 64（或 128）输出并在日志拆分 round/extent。
- 数值/确定性：DFlash2/MTP 的 verify 与 no-spec 的 T=1 算术路径不同（`mtp-greedy-vs-spec-none-divergence`：
  首差在 token 26；`NINFER_MTP_EXACT_VERIFY=1` 为 opt-in 统一，未默认）。不同 k / MTP vs DFlash2
  的 greedy 轨迹可不同；**默认改动验收**用同臂重复 hash、24-id/PPL 门禁（no-spec 金标不受 draft k
  影响）与接受率/吞吐，不要求与 no-spec 逐位一致。Tree/TRIM 数值差异见 round14/15 文档（默认 off）。

---

## 2. DFlash2 接受率 vs draft-tokens（k=3..12）

### 2.1 代码机制（当前 HEAD）

- **drafter 窗口 2048**：`src/ops/dflash2/pack_drafter.cu:36` `kRing=2064`（window 2048+slack），
  5 层 block、`taps=5`、heads 16/2、rank 256（启动日志）。长上下文时 drafter 只看最近 2K target token；
  这是长上下文 accept 下降的结构根因，代码无法用参数消除（除非改模型/训练）。
- **block 行数/训练行**：`draft.cpp:1310-1318`：`wide_block = force_block16 || k > geometry.block - 1`；
  本 pack `geometry.block=8` → **k≤7 用 8-row block（rows 0..7 全部训练行）；k≥8 用 16-row block
  （rows 8..15 是 16-row 扩展，非训练）**。`real_columns = min(k, block_rows-1)`。
  `NINFER_DFLASH2_BLOCK16=1` 可强制 16-row（对 k≤7 行 0..7 因 causal own-key 与 8-row 等价但更慢，
  不是提升杠杆）；`NINFER_DFLASH2_BLOCK_PASSES>1`（`draft.cpp:999-1008,1089`）让后 pass 读前 pass
  已固定行，可作 k>8 尾部接受率的诊断臂（proposal 成本×passes）。
- **头/选择**：默认 A16 `linear_topk`（top-16 + scores）→ `PackDrafter::select` 线性链 walking；
  `NINFER_DFLASH2_PACK_HEAD=linear` 走 target 输出头全 logits + 参考 `df2_topk`（仅 ≤8 列；较慢，
  用于诊断头精度/候选截断是否瓶颈，不是默认候选）。tier-0 词表前缀头在本 artifact 被禁用
  （head k=2048，启动 `[mtp-tier0] disabled ... k=2048`）。
- **置信度剪枝 `--draft-conf`（`NINFER_DRAFT_CONF`）**：默认 0 关闭；pack 路径在 select 后对
  `score_real` [16,K,B] 做 top-16 softmax 重归一化、取 top-1 概率，遇第一个低于阈值的列即截断
  `proposal_extents`（`draft.cpp:1614-1618`；kernel `speculative_draft_conf_extent_kernel`；
  非 pack 路径 `draft.cpp:1235-1244`）。注意：a) 仅截断 extent，round 的 block/head/verify 矩形宽度
  仍按 k+1 运行（GPU 省得很少，主要是接受率口径与 accept/commit 范围变小）；b) `draft_conf>0` 会让
  Tree-16 自动门禁/round gate 关闭（`df2_tree16_cal_round_enabled(..., draft_conf>0, ...)`）；c) MTP
  侧同名 `--draft-conf` 用 `proposal_q` 的 top-1 全词表概率（`mtp.cpp:565-575`），默认 0；console 的
  `OPTION_SPECS`（`lmcache_console.py:1249-1250`）**没有 `--draft-conf`**，只能用 CLI/配置文件或
  `NINFER_DRAFT_CONF` env（`startup.cpp:1735-1750` 覆写选项；A/B 脚本可直接加 env）。
- **目标 verify/接受**：Finish verify width = k+1（chain，满宽；k=7→8 列，k=12→13 列；trim 仅
  CAL+EV tree，长上下文不触发）；accept 走 `speculative_accept_sparse_drafts`，要求逐列链式匹配
  draft 与 target argmax；extent 满窗时 drafted=k；accept 与 k 无关的 target 计算量随宽度线性上升
  （且 k>8 命中 wide BF16TC 9..32 路径，见 round10 M5 讨论）。

### 2.2 历史 k 曲线（不同构建/口径，仅作方向）

**(a) round10 当前构建，q4native/C8/rk4v4，clean env（`dflash2-acceptance-reverify-round10.md` + round9/10 日志）**

| k | 短 42/128 | 7k | 64k | 说明 |
|---:|---|---|---|---|
| 7 | **45.7% / 122.5–129.7** | **26.5% / 81.3** | **20.9% / 65.1** | 训练 8-row block；当前默认 |
| 8 | — | — | 18.5% / 56.1 | 16-row 扩展，rows 8..15 未训练 |
| 12 | 29.7% / 117.4 | 17.9% / 73.6 | 12.7% / 55.6 | 同上，尾部更长，decode 更低 |

**(b) task116（旧构建，13.5k natural prompt；hash 与 old final7 逐位一致，仅方向参考）**

| k | accepted/total | accept% | accepted/round（=acc%×k） | 4k decode | 80k decode | 112k decode | 160k decode |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 103/151 | 68.2% | 0.68 | 70.0 | 69.4 | 79.0 | 68.1 |
| 2 | 146/217 | 67.3% | 1.35 | 91.2 | 81.1 | 89.2 | 89.4 |
| 3 | 142/339 | 41.9% | 1.26 | 114.4 | 90.0 | 112.0 | 90.0 |
| 4 | 142/451 | 31.5% | 1.26 | 116.9 | 95.9 | 109.1 | 91.0 |
| 5 | 68/225 | 30.2% | 1.51 | 128.7 | 96.2 | 101.4 | 82.7 |
| 6 | 74/258 | 28.7% | 1.72 | **141.4** | 93.6 | 102.7 | 86.7 |
| 7 | 68/315 | 21.6% | 1.51 | 123.5 | 92.8 | 95.1 | 82.9 |
| 8 | 156/788 | 19.8% | 1.58 | 140.9 | — | — | — |
| 9 | 138/1037 | 13.3% | 1.20 | 151.6 | — | — | — |

（task116 的 decode 曲线是修复 width≤8 misclassified 之后、旧 target/旧调试包的 ninfer_bench 单次测量，
绝对值不能直接搬到当前 round18；但“accept% 随 k 先高后低、k5/6 的 accepted/round 不低、k>7 掉得快”
的形态与 round10 一致。）当前构建 108K 只有 d7 基线（18.2% / 65.9，decodehost 主导）。

### 2.3 对 k=3..12 的预期与选择建议

- accept% 单调随 k 下降：3 最高（历史 40%+），4/5/6 中高，7 基线，8 起因未训练行 + 长尾明显掉，
  10–12 最低（64k 12.7%）。k=9/10/11 当前只有旧 task116 的 9（13.3%）与 round10 无数据，需扫。
- **accepted/round 曲线较平**：k=3/4 每轮多出 token 少（tokens/round ~2.2–2.3），k=5/6/7 在 2.4–2.7，
  k≥8 虽 k 大但 accept% 掉得多（k8 ~2.4–2.5, k12 ~2.2–2.5），且 verify/block 成本更高。
  **长上下文下 host/round 主导，decode 几乎 ∝ tokens/round ÷ host**；所以 k=5/6（尤其 k6：同 8-row
  block、verify 宽度 7 vs 8、accept 更高）有机会同时升 accept% 与 tokens/round；k3/4 升 accept% 但
  tokens/round 可能低于 k7（round 数增加、host 总量增加）→ decode 可能下降。k8..12 预计不优。
- 需在 108K 上验证的假说：**k6 accept ≥22%（目标）且 decode ≥ d7**；k5 accept 更高；k7 为基线；
  k8+ 掉到 <20% 且 decode 更低；k3/4 accept 最高但 decode 受 tokens/round 限制。短 42/128：k6/7
  应接近（k7 可能仍略优 tokens/round），C8 并发下更小 k 的 verify 宽度/图覆盖可能有利。
- 另需看 `accepted_per_position`：若长上下文掉点主要在 position 0–1（drafter 本身猜错第一 token），
  降 k 无济于事（需 MTP/更强 drafter）；若从 position 3+ 快速衰减，则短窗口/尾部是主因，k5/6 与
  draft-conf 更有效。建议每个 k 臂保存 request log JSON 的 `accepted_per_position` 汇总。

### 2.4 长上下文接受率下降的原因清单

1. **2K 窗口**：drafter 只读最近 2048 target token + 5 层 tap 特征；108K 时窗口内容与题目的长程
   依赖脱节；上下文越长越明显（短 45.7 → 7k 26.5 → 64k 20.9 → 108K 18.2）。
2. **k 尾部与未训练行**：k>7 的 rows 8..15 为扩展行；k=12 在 64k 仅 12.7%；即使 k≤7，越靠后的
   draft 条件链越长、掉得越快（`accepted_per_position` 尾部）。
3. **目标/greedy 轨迹**：长文档续写的 next-token 熵与近 tie 更多；同 prompt 仅换 follow-up 文本
   accept 15.5%↔31.3%；非 greedy（temp 0.6/top_p0.95 或 live temp 1.0）天然更低（旧文档 live
   temp1.0 6.6% vs greedy 17.0%）——A/B 固定 greedy；产品若按非 greedy 流量考核 >22% 需另订预期。
4. **verify/数值路径**：宽 BF16TC（v1.4.0 起默认 ON，d12 width=13 命中）与旧构建的 target 数值分派
   不同；可能通过 near-tie 改变 greedy 轨迹与 accept%，是 round10 M5 待测项（`NINFER_HC_BF16TC=0
   NINFER_HC_BF16TC_NG4=0 NINFER_HC_BF16TC_FUSE_RED=0`），但不改 drafter 能力，预计不是主要提升。
   trim 的宽度依赖数值差仅 CAL+EV+TRIM 短前缀路径；长上下文不触发。
5. **头/候选**：A16 top-16 候选与参考全 logits top-k 的差异、`--proposal-head` 对 DFlash2 无效
   （DFlash2 读 target 全头，canonical §Proposal head）；`PACK_HEAD=linear` 可作诊断臂（慢）。
6. **Tree/EV 不可用**（见 §3）：长上下文没有 tree 轮，所以不存在 tree 接受率影响。
7. **不是统计口径/回归**：round10 已确认口径未变、历史长输出 12–35%；当前 d7 18.2% 落在历史区间。

---

## 3. Tree-16 / EV 是否可用于长上下文

**不可用（108K 等长上下文）**，也不建议本轮投入：

- Tree-16 的 QSA dense-equivalent 门禁：`tree16_qsa_dense_subset_visible_limit(selection_blocks) =
  4*selection_blocks`（`tree16_state.h:537-539`；selection_blocks=512 → **2048**）；
  `tree16_qsa_dense_subset_supported(frontiers, live, batch, selection_blocks)` 要求每行
  `frontier + live_T ≤ 2048`（`tree16_state.h:545+`）；draft.cpp 的 `facts.qsa_subset_ok`（约
  `draft.cpp:1648-1678` 与 Finish `facts.indexed_tree_supported`）以及 decode.cpp 的
  `tree16_eager_round` 预检使用同一上限。108K 的 frontier 直接失败 → 0 个 `[qsa-tree16]` 轮。
- 35B 的索引层是 QSA（streamed QSA 也有 `qsa_tree16_streamed_device_ready` 等门禁）；tree 的 masked
  attention 只有在 indexer 选中全部块（dense 等价）时才等于链式 target 验证；长上下文 indexer 只选
  子集，tree 的祖先列不在选中块内会算错。实现“长上下文 tree”需要 QSA 稀疏选择下的 per-node
  树注意力/索引合并（新架构工作，task-56 只做了 dense-equivalent 子集），超出本轮。
- EV（`NINFER_DF2_TREE16_EV`）、TRIM（`NINFER_DF2_TREE16_TRIM`）、OBSERVE、SINK 都是 tree 轮的
  宽度/成本/选择器机制；chain 轮（长上下文）完全不经过。`NINFER_DF2_TREE16_CAL` 默认 off 时，
  长上下文行为与 tree 无关；设置任何 tree env 也不会改善 108K accept/decode。
- 短前缀（≤2048）现状：round15 短 greedy A/B：chain_d7 **124.8 / 45.7%** vs evtrim_d7 107.3/34.8%、
  ev_d7 109.0/39.7%、evtrim_d12 110.5/21.8%、chain_d12 120.6/29.7%；Tree/EV/TRIM 短轮 accept 与
  decode 均低于 chain，默认全 off 是正确的；短上下文接受率目标已由 chain d7 的 45.7% 满足。
- 结论：**Tree-16/EV 不列入长上下文 A/B 的提升臂**；长上下文仅作为负向确认（`CAL=1 EV=1 TRIM=1`
  也应有 0 个 tree 轮，与 chain 同速，可略过）。

---

## 4. MTP 与 DFlash2 对比 + 当前启动配置

### 4.1 对比（当前证据）

| 维度 | DFlash2（pack-native） | MTP（1 层 drafter chain） |
|---|---|---|
| 接受率（q4native，同口径历史） | d7 短 45.7%，7k 26.5%，64k 20.9%，108K 18.2%；k>7 明显低 | full head：k3 34.95%，k5 22.87%，k7 16.50%（p128 short）；task116 13.5k k1 96.2%、k3 46.4% |
| 最佳 k（按历史） | 短/中 k7（k5/6 待测）；长 k5/6 候选 | **k3**（接受率/decode 平衡）；k1 接受率最高但 tokens/round 低；k5 约 22%；k7 <22% |
| draft 成本结构 | 单次 5 层 block（16 行并行）+ 头/选择；窗口 2048，与长上下文长度无关 | k 步自回归 draft（每步 1 层 MTP + head/topk），draft attention dense over own MTP KV（**随上下文线性增长**）；k3 = 3 步；QSA own-KV 仅 opt-in 且 task104 结论保持 off |
| target verify | chain width = k+1（d7=8, d12=13）；长上下文 Finish eager/hybrid off（基线） | width = k+1（k3=4, k7=8）；merged Round graph 默认开（verify+accept+draft 一并捕获），chosen_window==draft_window 才走图 |
| host/round | Forward draft 独立 eager + Finish prepare/launch；108K decodehost ~34ms/round（主导） | merged Round graph 预期显著摊薄 host/round；低自适应帧（k1/k3）目前 eager-only |
| 长上下文 | 2K 窗口限制；accept 下降结构固有 | draft 看到更多上下文（own KV），accept 可能更稳（待实测）；draft dense attention 长上下文成本增大（k3 可承受性待测） |
| 启动默认 | 需显式 `--spec dflash2 --draft-tokens k`；console unified 默认补 k7 | 需显式 `--spec mtp --draft-tokens k`；console UI 默认 mtp k7；Ada SPEC_COST 默认开（low=wide/2） |

> MTP 接受率 >22% 在历史上只在 k≤3（q4native full：k3 34.95%；k5 22.87% 边缘；k7 16.50%）。
> 要达到“接受率 >22% 且 decode 更高”，MTP k3 + 合并 Round graph 是最有希望的组合；DFlash2 则看 k5/6
> 能否在 108K 同时升 accept% 与 tokens/round（且需 host 修复）。

### 4.2 当前启动配置/开关清单（代码事实）

| 项 | 默认/行为 | 代码/文件 |
|---|---|---|
| `--spec` | 引擎 schema 默认 `none`；只在显式 `--spec mtp\|dflash2` 时开投机 | `src/product/config/schema.cpp:75`；`speculative_options.h:38-58`（mtp/dflash2 要求 `--draft-tokens` 1..15） |
| `--draft-tokens` | 引擎默认 0（必须显式）；console 页面默认 7；DFlash2 q4native 仅在 **未给** `--draft-tokens` 时由 console 补 7（`_Q4NATIVE_DFLASH2_LONG_DRAFT_DEFAULT=7`）；MTP 不补默认（用页面 7） | `console.html:3935`；`lmcache_console.py:939-945,1058-1091` |
| `--draft-conf`（`NINFER_DRAFT_CONF`） | 默认 0 关闭；DFlash2 用 top-16 重归一化 top-1 概率；MTP 用 `proposal_q` top-1 全词表概率；截断 extent；`draft_conf>0` 关 Tree 自动门禁；console 未暴露 | `draft.cpp:1235-1244,1614-1618`；`mtp.cpp:565-575`；`startup.cpp:1735-1750`；`schema.cpp:79-83` |
| `--proposal-head` | 默认 full；q4native 下 full 的 MTP accept 已优于 optimized（k5/7: full 22.87/16.50 vs optimized 21.71/15.60；k3 34.95 vs 35.33 基本持平）；DFlash2 不受 optimized 影响；保持 full | `canonical-benchmark.md:180-186` |
| `NINFER_MTP_RESIDENT_EXPERTS` | 统一 q4native recipe 默认 `2`（raw GGML_Q8_0 3 bank，~816 MiB，exact；无 MTP banks 时 inert）；显式 env（含 0）优先；console tuned 也写 2 | `controller_recipe.h:582`；`lmcache_console.py:869-872`；task72/task102 |
| MTP graph env 9 键 | 统一 recipe 仅在 `--spec mtp` 时下发：`NINFER_SPEC_GRAPH=1, CPU_DOORBELL=1, CPU_DOORBELL_GRAPH=1, POOL_ADMIT=1, POOL_SEAT=1, POOL_UPLOAD=1, AHEAD_BARRIER=1, SKIP_DRAFT_AHEAD=1, PUBLISH_FILL_WINDOW=1`；非 MTP/DFlash2/no-spec 不下发；console tuned+mtp 同样 9 键 | `controller_recipe.h:620-629`；`lmcache_console.py:914-924,1159-1163` |
| MTP merged Round graph | 引擎默认 ON（`graph_feature_enabled` 缺省 on；`NINFER_MTP_GRAPH_ROUND=0` 才回退 VerifyAccept+eager Draft）；要求 6 个 spec env（默认 on）与 `chosen_window == draft_window`；拒绝 `NINFER_MTP_QSA`/probe 类 env（打印 `[spec-graph] ... refused`） | `layer_capture.h:13-20,176-219`；`decode.cpp:2181-2253` |
| MTP 自适应窗口 | Ada sm_89≥64SM 且 MTP 且 wide>1：`NINFER_MTP_SPEC_COST=1` 默认开（`model_instance.cpp:~7280`）；规划 low=wide/2；per-lane 投票（低票过半选 low）；**low 帧 eager-only**；宽帧走图。k7→low=3；k3→low=1（所以固定 k3 必须显式 `NINFER_MTP_SPEC_COST=0`）；V2 `_SPEC_COST_PROBS=1`/`_PERSIST=1` 可选；k1 不规划 low（wide<=1） | `startup.cpp:1657-1690`；`decode.cpp:414-586,2101-2121`；`model_instance.cpp` SPEC_COST 默认段 |
| `NINFER_MTP_QSA` | 默认 off（实验）；开启后 draft own-QSA + tail snapshot（host sync），merged Round graph 被拒；task104 结论保持 off | `startup.cpp:295-313,633-644`；`layer_capture.h:176-219`；task104 |
| `NINFER_MTP_TIER0_VOCAB` | 控制器策略 Auto/Perf 默认 on，但本 artifact head k=2048 不满足前缀头（需 k=2560）→ 启动禁用，用 full head；非本轮杠杆 | round10 §3.1；`layer_capture.h`；`model_instance` |
| DFlash2 pack graph | `NINFER_DFLASH2_PACK_GRAPH` 默认 1（recipe 也写）；精确；`=0` debug opt-out | `controller_recipe.h:234-237,525-527`；task112 |
| DFlash2 Finish hybrid | 默认 off/当前基线 env 显式 `NINFER_DFLASH2_FINISH_GRAPH_HYBRID=0`；长上下文 eager（`[graph] skipped`）；保持 | round10/11；`r18_arm.py` clean_env |
| Tree/EV/TRIM/SINK | 全默认 off；长上下文不触发；短前缀不是提升项 | round10-16 文档；`dflash2_tree16.h` |

### 4.3 Console / recipe 默认检查

- **引擎 CLI**：`--spec` 默认 `none`，`--draft-tokens` 必须显式；`--draft-conf` 可用（CLI/env），
  console 未暴露。`NINFER_DRAFT_CONF` 可无侵入 A/B。
- **Console 页面**（`tools/console/console.html:3935` LOPTS）：默认 `--spec mtp`、`--draft-tokens 7`、
  `--proposal-head full`。帮助文字仍写 “旧 q4native 262k/C4 调优预设且未显式指定时，DFlash2 自动补
  k12” → **过时**（当前常量 k7）。console `Launcher.OPTION_SPECS` 无 `--draft-conf`。
- **Console 启动器**（`lmcache_console.py`）：`cap_console_draft_tokens` 只在 `--spec dflash2` 时补
  k7；MTP 分支不加 draft 默认；`apply_console_startup_env` 对 `--spec mtp`（tuned/legacy）加 9 个图
  env；unified q4native 场景 engine 侧 controller recipe 也会加（`mtp_backend` = backend==Mtp，
  `model_instance.cpp:3252`），因此用 `r18_arm.py` 的 clean env 直接起 `--spec mtp` 同样会得到
  resident experts=2 + 9 键（日志应出现 `[mtp] NINFER_MTP_RESIDENT_EXPERTS=2`/`[spec-graph] MTP
  merged Round graph enabled`）。
- **建议（按优先级/风险）**：
  1. **MTP 默认 k 7→3**：若 console 保留页面默认 MTP，这是最明确的“接受率>22%”修正（历史 k3 35%、
     k7 16.5%）。同时需处理 Ada `NINFER_MTP_SPEC_COST=1` 的 low=wide/2：k3→low=1 会选到 eager k1，
     要么在 MTP recipe 里配 `NINFER_MTP_SPEC_COST=0`（固定 k3、走 merged Round graph），要么做低帧
     图捕获（见 §6）。改点：`console.html:3935` 默认值、`lmcache_console.py` 的 MTP 分支
     （`_Q4NATIVE_MTP_GRAPH_ENV` 旁加 `NINFER_MTP_SPEC_COST=0` 或启动参数补 `--draft-tokens 3` 规则），
     以及 `cap_console_draft_tokens` 增加 mtp→3 的默认（对显式 `--draft-tokens` 不覆盖）。必须先在
     108K/短/C8 A/B 验证；若长上下文 MTP k3 仍低于 DFlash2/不达目标，不要改默认。
  2. **DFlash2 长上下文默认 k7→k6（或 k5）**：`_Q4NATIVE_DFLASH2_LONG_DRAFT_DEFAULT`（以及
     `console.html` 文本）在 A/B 显示 k6 接受率>22% 且短/长/C8 decode 不降后改为 6。更稳的是
     上下文自适应（短 k7、长 k6/k5，见 §6），但需代码。不要同时盲目改短/长：短 k7 已 45.7%/129.7。
  3. **修帮助文本**（k12→k7；MTP 默认说明）与**暴露 `--draft-conf`**（`OPTION_SPECS`/LOPTS）——
     低风险，A/B 若证明有效再默认非 0。
  4. **不改引擎 schema 默认 `--spec none`**；是否把 console 页面默认从 mtp 改 dflash2 是产品决定：
     当前 live/受控基线是显式 `--spec dflash2 --draft-tokens 7`；若长上下文吞吐为主要目标，保持
     DFlash2 主线并按 2 调 k；若 MTP k3 在长上下文实测显著胜出，再考虑把默认后端与 k 一起改。
  5. **保持**：`NINFER_MTP_RESIDENT_EXPERTS=2`、MTP 9 键图 env、`--proposal-head full`、MTP merged
     Round graph 默认、`NINFER_MTP_QSA` off、Tree/EV/TRIM/SINK off、`NINFER_DFLASH2_PACK_GRAPH=1`、
     Finish hybrid off。

---

## 5. GPU A/B 臂清单（隔离 serve port 11439，lead 跑）

固定：同一 final build（`H:\repo-current\build-win\apps\ninfer-serve.exe`）、同 artifact、同 clean env
（参考 `r18_arm.py`：清空所有 `NINFER_*` 后仅设 `NINFER_PREFILL_HOST_STAGE=1`、`NINFER_GRAPH_TRACE=1`、
`NINFER_DFLASH2_FINISH_GRAPH_HYBRID=0`、存在则 `NINFER_EXPERT_PROFILE=R:\.temp\qsa_stream\q4_expert_profile.bin`），
同 args（见文首）；每臂 **fresh serve**，串行独占 GPU，臂间等健康/稳定。请求集：
- 短：warmup 8 tok + `short_a`（Fibonacci，42/128 greedy）+ `short_b`（nth prime，128 greedy）。
- 长：`long_cold`（108K prompt，16 tok，冷 prefill）→ `long_cached_1`（+follow-up1，64 tok，cache
  命中）→ `long_cached_2`（+follow-up2，64 tok，cache 命中）。**两条 cached 都记**；建议至少重复
  2–3 次 fresh serve（或同 serve 重复请求）以覆盖轨迹差异。
- 8 并发：warmup 后 8 条 `short_a/b + unique lane comment` 128 tok 并发（C8 几何；另可选
  C4 长 cached 2 并发诊断，不优先）。
- `--spec none` 臂用 `--max-concurrency 8`（无 `--draft-tokens`）；如需严格 state=1 对比，使用
  `/control/state` 确认 `state_lanes=1`（空闲自动切换后，或 `--wait-qsa-ms` 等待 QSA 1-state
  几何 32768/131072；也可显式 `NINFER_STATE_IMAGE_DEVICE_SLOTS=1` 但须两臂一致）并与同状态 spec 臂
  成对比较。C8 目标用 C8 几何（不强制 1-state）。

每臂记录（从请求日志/`serve.log`/`summary.json` 抽取）：
- 每请求：`accepted/drafted (accept%)`、`decode tok/s`、`output`、`prompt`、`cache%`、`TTFT`；
  request log JSON 的 `accepted_per_position`（若开启 request log）与 `timings.draft_n/draft_n_accepted`；
- 每轮平均：`accepted/round = accept% × avg_drafted_per_round`（满窗 ≈ accept%×k）、
  `tokens/round ≈ 1 + accepted/round`、`round_wall ≈ (64/decode)/rounds`、`decodehost/round`、
  `devwait`、`submit`；
- 启动/运行 markers：`[dflash2] pack-native drafter ... window=2048`、`[mtp-tier0] disabled ... k=2048`、
  `[draft] Ada sm_89 ... MTP: NINFER_MTP_SPEC_COST=1 default`（仅未显式 0 时）、
  `[draft] cost-aware adaptive MTP window wide=.. low=..`、`[spec-graph] MTP merged Round graph enabled
  by default` / `[graph] speculative family captured: backend=mtp ...` / `captured ... finish` /
  `[spec-graph] ... refused` / `[spec-graph] MTP round batch=.. has no captured verify profile`、
  `[mtp] NINFER_MTP_RESIDENT_EXPERTS=2 ...`、`[qsa-tree16]` 行数（长请求应为 0）、
  `[wddm-governor]`/`free_after`、`[draft] confidence floor`；
- 正确性/确定性：同臂重复请求输出 hash（同 backend/同 k）；24-id/PPL 仅在默认/配置改动验收时跑
  （no-spec 金标不受 draft k 影响；spec 的 greedy 轨迹可因 T 不同变化，gate 用同臂重复 + 接受率/吞吐
  与 no-spec 对照，不要求逐位等 no-spec；如需数值严格对照用 `NINFER_MTP_EXACT_VERIFY=1` 另测，非默认）。

### Wave 0 — 基线 + 诊断（先确认当前状态，1 次即可与已有 run18_s1 对照）

| 臂 | args / env | 目的 |
|---|---|---|
| A0 无投机 | `--spec none`（不加 draft） | 目标基线：短/长/C8 的 decode、decodehost；state=1 目标 ≥130 tok/s |
| B0 DFlash2 d7 | `--spec dflash2 --draft-tokens 7`（现有 run18_s1） | 复测基线：短 129.7/45.7%，长 cached1/2、C8；确认 `decodehost` 占比 |
| B0t DFlash2 d7 + tree 负向（可选） | `CAL=1 EV=1 TRIM=1` 同 d7 | 长请求 0 tree 行、与 B0 同速（确认 tree 不参与长上下文；短轮可能因 tree 变慢/accept 变化） |
| M0 MTP k7 默认（console 默认组合） | `--spec mtp --draft-tokens 7`（不设 SPEC_COST） | 当前 MTP 默认：观察 SPEC_COST low=3 投票、`[draft-cost]`、图/eager 交替、accept/decode |
| M0x MTP k7 fixed | `--spec mtp --draft-tokens 7 NINFER_MTP_SPEC_COST=0` | 固定宽帧 k7 + merged Round graph，隔离自适应影响 |

### Wave 1 — DFlash2 k 扫描（核心：接受率 vs decode；短/长）

公共 env：`NINFER_DF2_TREE16_CAL=0`（显式关闭 tree；长上下文本来也无 tree）、`NINFER_DFLASH2_FINISH_GRAPH_HYBRID=0`、
其余同 clean env；`--spec dflash2 --draft-tokens k`。

| 臂 | k | 预期（108K） | 优先级 |
|---|---:|---|---|
| D3 | 3 | accept 高（~30–40%），tokens/round 低（~2.2），host 轮数多 → decode 可能低于 d7；作左端参考 | P2 |
| D4 | 4 | accept 高（~28–35%），tokens/round ~2.1–2.4 | P2 |
| D5 | 5 | accept ~25–30%（>22%），tokens/round ~2.3–2.5，verify width 6 | P1 |
| D6 | 6 | **重点**：训练 8-row block（同 k7 成本），verify width 7，accept ~22–27%，tokens/round ~2.4–2.7，decode 可能 ≥d7 | **P0** |
| D7 | 7 | 基线（短 45.7%/129.7；108K 18.2%/65.9，cached 轨迹 15.5–31.3%） | **P0** |
| D8 | 8 | 16-row 扩展 rows8..15；accept ~18–20%，decode <d7 | P1 |
| D9 | 9 | 扩展行；accept ~14–17%，decode 更低 | P2 |
| D10 | 10 | 扩展行尾部更长；accept 更低 | P2 |
| D12 | 12 | 已知 64k 12.7%/55.6（历史）；长更差 | P2（确认下界） |

- 每个 k 臂跑短 42/128、长 cached_1/2（64；若时间允许 128 减噪）、C8 短 8×128（至少 k=5/6/7/8）。
- 输出：accept%、accepted/round、tokens/round、decode、decodehost/round；对比 A0（无投机）与 B0。
- 预期/判据：若 D6 在长请求 accept>22% 且 decode≥D7（tokens/round 不降、round_wall 不增）→ 首选候选；
  D5 若 accept 更高但 tokens/round 降 → 受 host 修复后可能反超；D8+ 预计双降；D3/4 仅作曲线左端。
  若所有 k 长上下文 decode 均 <A0（因 host/round 主导），则**记录“需 host 修复”**，k6 作为
  host 修复后的默认候选；不要单独把 k3/4 设为默认（tokens/round 下降会放大 host 轮数）。

### Wave 2 — DFlash2 接受率专项（在 D6/D7/D5 胜出者上叠加）

| 臂 | 额外 args/env | 目的/预期 |
|---|---|---|
| D6c / D7c | `NINFER_DRAFT_CONF=0.2`（或 `--draft-conf 0.2`），再 0.35 / 0.5 | top-16 重归一化 top-1 阈值截断低置信尾部：accept% 可能升（分母变小），tokens/round 可能降；**只在 D6/D7 上测**；阈值先用 `0.2,0.35,0.5`，看日志 `[draft] confidence floor` 与 request log accepted_per_position；如 accept% 升但 decode 不升，仅作为“接受率门禁/低风险 metric”候选，不作默认 |
| D6h | `--draft-tokens 6 NINFER_DFLASH2_PACK_HEAD=linear`（仅 ≤8） | 参考 target 全头 + df2_topk vs A16 默认：判断头/候选截断是否限制 accept；预计更慢（全 logits），只作诊断 |
| D6p | `--draft-tokens 6 NINFER_DFLASH2_BLOCK_PASSES=2` | 多 pass block（后段行条件于前段固定行）：看长上下文行 2–5 接受是否提升；proposal 成本↑，可能 decode 降；诊断/可选 |
| D6w | `NINFER_HC_BF16TC=0 NINFER_HC_BF16TC_NG4=0 NINFER_HC_BF16TC_FUSE_RED=0`（配 d6 或 d7） | wide off 数值路径 vs v1.2 时代：判断 near-tie 轨迹是否影响 accept；预计 decode 变慢，不推荐默认 |
| D6ca | `NINFER_DFLASH2_CAUSAL=0`（或 `BLOCK_LEGACY=1`） | 负向确认 causal 默认正确（预计 accept 变差）；只做一次 |

（`--draft-conf` 二义性：DFlash2 用 top-16 重归一化 top-1，均匀时最低 1/16≈0.0625，典型首列可能
0.2–0.6；MTP 用全词表 top-1，常见 0.1–0.7，阈值需探针/日志实验确定。console 暂不支持该 flag，
A/B 用 `NINFER_DRAFT_CONF` env 或直接改启动 args。）

### Wave 3 — MTP 臂（核心：>22% + 合并 Round graph 的 host 优势）

公共：`--spec mtp --draft-tokens k`，默认 `--proposal-head full`；**fixed k 臂显式
`NINFER_MTP_SPEC_COST=0`**（避免 Ada 默认自适应选到 eager 低帧）；需要观察自适应时用默认/加
`NINFER_MTP_SPEC_COST_LOG=1`。

| 臂 | args / env | 预期/目的 |
|---|---|---|
| M1 | `--spec mtp --draft-tokens 1` | accept 最高（历史 short 96%、13.5k 96.2%）；tokens/round ≈2；无自适应；verify 2 列、graph 2 行。长上下文 host/round 最低（若 merged graph 覆盖）→ decode 可能出人意料；作上限/下限对照 |
| M3 | `--spec mtp --draft-tokens 3 NINFER_MTP_SPEC_COST=0` | **重点**：4 行 verify，merged Round graph；历史 accept 35%（p128）/46%（13.5k），需验证 108K 是否 >22%；decode 4k 历史 91.2（旧构建） |
| M5 | `--spec mtp --draft-tokens 5 NINFER_MTP_SPEC_COST=0` | accept 历史 ~22.9%（边缘）；verify 6 行；若长上下文 MTP accept 掉幅小则可能过线；decode 待测 |
| M7f | `--spec mtp --draft-tokens 7 NINFER_MTP_SPEC_COST=0` | 固定 k7 宽帧 + graph；accept 历史 16.5%（<22%）→ 主要作负向/对照 |
| M7a | `--spec mtp --draft-tokens 7`（默认 SPEC_COST=1） | 当前 console 默认：low=3；看 `[draft-cost]` 是否选低帧、低帧 eager 对 decode/accept 的影响；对比 M7f/M3 |
| M3n | `--spec mtp --draft-tokens 3 NINFER_MTP_GRAPH_ROUND=0`（或 `NINFER_SPEC_GRAPH=0`） | 隔离 merged Round graph 的 host 收益（仅短/长各一跑；若 M3 已明显快于 DFlash2 再做） |
| M3p | `--spec mtp --draft-tokens 3 NINFER_MTP_SPEC_COST_PROBS=1 NINFER_MTP_SPEC_COST_PERSIST=1 NINFER_MTP_SPEC_COST_LOG=1`（可选） | V2 概率桶/持久策略观察（需 SPEC_COST=1；k3 会规划 low=1；仅诊断） |

- 每臂短/长/C8；重点记录 MTP graph 行（`[spec-graph] MTP merged Round graph enabled by default`、
  `[graph] speculative family captured: backend=mtp mode=round` 或 batch 无 profile/eager）、
  `NINFER_MTP_RESIDENT_EXPERTS=2`、accept%、accepted/round、tokens/round、decode、decodehost/round、
  `free_after`/WDDM。MTP 的 greedy 输出可能与 DFlash2/no-spec 不同是已知数值契约（T 依赖）；
  同臂重复应稳定（固定 k + fixed graph），MTP vs MTP 不同 k 不要求一致。
- 预期：M3 短 accept ~35%、长（若掉幅小于 DFlash2 的 2K 窗口限制）可能仍 >22%；M1 accept 最高但
  tokens/round 最低；M5 ~22% 边缘；M7f/M7a <22%。若 M3 同时 accept>22% 且长上下文 decode 高于
  DFlash2 d7（因 merged graph 降低 host/round）或高于 A0，则 MTP k3 是最佳默认候选。

### Wave 4 — 与无投机/state=1 的目标对照（必须）

| 臂 | args | 目的 |
|---|---|---|
| A0 | `--spec none`（C8 几何；另 state=1 配置：C1 或 1-state guard 自动切换） | state=1 无投机 ≥130 tok/s；短/长/C8 的 decode、decodehost；确认 spec 臂是否“更高” |
| A0_short/long/c8 | 同上 | 与 D6/D7/M3/A0 同会话对比；注意 1-state 自动切换需等 `state_lanes=1`（或显式同一配置），C8 臂不强制 1-state |

预期：当前 d7 短 129.7 ≈ no-spec 130（未“更高”）；短目标要求 spec 至少 >130（MTP k3/D6/D7 是否
超短基线需测）；长 108K 若 host 修复后 round_wall 降到 ~15ms，tokens/round 2.7（k6 24%）→ ~180
tok/s 可超 130；当前 host 34ms/round 下最多 ~78 tok/s，需并行 host 修复（round18 任务）。本方案
不重复 host 修复内容，只给出接受率/k/MTP 的 A/B 与默认候选。

### Wave 5 — 8 并发（C8；至少覆盖最终候选）

- 8 条短请求并发（`short_a/b + lane comment`，128 tok），fresh serve、C8 几何；测聚合 tok/s、
  单请求 decode、accept%、`[graph] ... captured` batch=8 是否发生（seat capacity/图覆盖：
  `spec_verify_device_columns_covered((k+1)*batch)`；k7 C8 需 64 列覆盖面，k3 C8 需 32 列，MTP k3/D6
  更容易被图覆盖）、free/WDDM。
- 臂：A0(none)、D7、D6、M3（若长测胜出）、M7a（诊断）；可选 C4 长 cached 并发（2/4 lane）作补充。
- 目标：C8 单 lane ≥60 tok/s（按每请求 decode 或聚合/lane 口径与 lead 现有脚本一致）；spec 不因
  图覆盖失败/WDDM 反而低于 A0。

---

## 6. 可提高接受率 >22% 且 decode 更高的参数/代码候选（按风险/收益）

| 候选 | 类型 | 预期收益 | 风险/成本 | 建议 |
|---|---|---|---|---|
| **DFlash2 `--draft-tokens 6`（或 5）** | 配置（console 默认 `_Q4NATIVE_DFLASH2_LONG_DRAFT_DEFAULT`；短/长可分默认需代码） | 长 accept 18.2% → 预计 22–27%（k6）；训练 8-row block 成本同 k7、verify 更窄、tokens/round 可能持平/更高 → 长 decode 提升（在 host 修复后更明显）；短可能略降，需 A/B | 低（改默认需全量 A/B/C8 + 回归）；k5/6 的 108K 当前构建未实测 | **P0 A/B（Wave1）；若 k6 长胜出且短不降 → 低风险默认候选** |
| **MTP `--draft-tokens 3` + `NINFER_MTP_SPEC_COST=0`** | 配置（console 默认 mtp k3 / 固定帧；或 recipe） | 历史 accept 35%（短）/46%（13.5k）远>22%；merged Round graph 4 行可降低 host/round；verify 宽度 4 比 DFlash2 d7 的 8 便宜；长上下文 own-KV 可能掉幅较小 | 低-中（console 默认/recipe；MTP 长上下文 decodehost/device 成本未测；低帧 k1 需禁用自适应） | **P0 A/B（Wave3）；若长上下文 accept>22% 且 decode 高于 D7/A0 → 强默认候选** |
| **DFlash2 `--draft-conf`（0.2–0.5）** | 配置（已有 `--draft-conf`/`NINFER_DRAFT_CONF`；console 未暴露） | accept% 升（截断低置信尾），tokens/round 与 verify 有效列下降；MTP 同理可试 k5/k7+dconf 拉过 22% | 低（opt-in 配置）；不保证 decode 升（host/round 不变、tokens/round 可能降）；console 需加选项 | P1 A/B（Wave2/3 附加）；如仅升 accept% 不升 decode，不作默认 |
| **上下文自适应 DFlash2 k（短 7 / 长 6/5）** | 代码（中等） | 同时保留短 k7 的 tokens/round 与长 k6 的接受率/verify 成本；比全局改 k 风险小 | 需 DFlash2 双帧/有效 k 支持（round_buffers width 固定、egress row stride、frame/proposal_extents、图/捕获）；类似 MTP wide/low 但 DFlash2 Finish eager；测试面大 | 若 Wave1 显示 k6 长胜但短降，再立项；否则可先用全局 k6 或保持 k7 |
| **MTP 低帧图 / 固定 k3 默认** | 代码（可选）或配置 | 解决 Ada SPEC_COST 低帧 eager 问题；k7 wide + low3 都能走图；或直接固定 k3（配 SPEC_COST=0） | 低帧图需 graphs.cpp/startup/decode/round_buffers 捕获与容量检查（中高）；配置方案零代码 | 若 M3 长测胜出，优先“固定 k3 + SPEC_COST=0”配置；低帧图仅当必须保留 k7 wide 自适应时再做 |
| **Console MTP 默认 k3 / 修 help / 暴露 --draft-conf** | 配置/UI | 纠正当前 MTP k7 默认（历史 16.5% 远低于 22%）；避免 stale 帮助误导 | 低；需 A/B 后；MTP 默认还涉及 SPEC_COST=0 | 若 M3 胜出 → 改 console/recipe 默认并单测 `test_console_env.py`；页面默认 `--spec` 是否改由产品决定 |
| **DFlash2 PACK_HEAD=linear / BLOCK_PASSES=2 / wide off** | 配置（诊断） | 判断头截断、尾部条件、wide 数值是否限制 accept；PASSES 可能提高 k>7 尾部接受 | 中-高成本/风险；head full-logits 慢、passes 成倍 block 成本、wide off 变慢；不预期成为默认 | 仅诊断臂（Wave2），不推荐默认 |
| **MTP QSA own-KV** | 代码（已有 opt-in `NINFER_MTP_QSA`，默认 off） | 仅可能降低 MTP draft 长上下文显存/带宽成本；task104 实测 QSA 比 dense 慢/无收益且拒绝 merged Round graph | 高（实验、数值轨迹变化、C1 更慢） | **保持 off**；不作为接受率/吞吐默认 |
| **Long-context Tree/EV** | 代码（高） | 无——需 QSA 稀疏 tree 选择（新架构） | 很高 | 不做；Tree/EV/TRIM 仅短前缀，默认 off |
| **Sampling 默认（temperature/top_p）** | 配置（产品） | 非 greedy 接受率天然低；若 live 主要非 greedy，降低 temp/默认 greedy 可提高接受率（但改变输出多样性） | 中（产品语义） | 明确 A/B 用 greedy；live 指标按 greedy/非 greedy 分列，不把非 greedy 低接受率当代码回归 |

**低风险默认建议总结（需 A/B 确认）**：
1. 若只做一项配置改动：**DFlash2 默认 k 7→6**（`_Q4NATIVE_DFLASH2_LONG_DRAFT_DEFAULT`，短/长同一默认
   先验证；若短回退明显则改上下文自适应代码）。风险最低、影响面仅默认 k。
2. 若允许调 console/recipe 的 MTP 默认：**MTP 默认 k 7→3**，并在 MTP recipe/console 配
   `NINFER_MTP_SPEC_COST=0`（固定宽帧 graph）；只在 MTP k3 长/短/C8 实测胜出后做。
3. 立刻可做且零行为变化：修 `console.html:3935` 帮助文本（k12→k7）；准备 `--draft-conf` 选项暴露
   （默认仍 0）。
4. 保持：resident experts=2、MTP 9 键图 env、merged Round graph 默认、proposal-head full、
   `NINFER_MTP_QSA` off、Tree/EV/TRIM/SINK off、`NINFER_REPEATABLE` off（其会强制 draft≤7/verify≤8）。

---

## 7. 风险、判据与残余

- **目标判据**（建议 lead 写入门禁）：
  - 接受率：`accepted/drafted` 长（108K cached_1 与 cached_2）与短均 **>22%**（或至少长 >22%；短已 45.7%）。
  - decode：短/长/C8 均不低于当前对应基线（短 ≥129.7、长 ≥65.9 或优于同次 A0）；最终目标 spec 高于
    no-spec（state=1 ≥130）——当前长上下文 host/round 主导，必须与 round18 host 修复合并验收；本
    方案只保证接受率/tokens-per-round 方向，不承诺单独超过 130。
  - 8 并发：C8 单 lane ≥60 tok/s，无 WDDM/governor 恶化，图捕获按预期（k3/MTP C8 更易覆盖），
    无 shape/assert/错误。
  - 数值/回归：同臂重复 greedy 一致（固定 k + 固定 env）；默认改动跑 24-id/PPL 与现有 release
    gates（no-spec 金标不受 draft k 影响）；MTP/DFlash2 的 T 依赖 greedy 差异不作为失败（已有文档）。
- **A/B 噪声**：round18 同构建短 130.3/129.7、长 cached 31.3% vs 15.5% 已说明轨迹/热态波动大；
  每个候选至少 2 次 fresh serve（或同 serve 重复请求）并在相同 thermal/pool 状态下成对跑；
  记录 free_after/WDDM；不要用单条长请求定默认。
- **长上下文 MTP 未测**：MTP draft dense attention 随上下文增长（1 层 × k 步）vs DFlash2 block 固定
  2K 窗口；MTP k3/k1 的 108K device wait、decodehost、accept 需 Wave3 实测；若 MTP k3 长上下文
  decode 低于 DFlash2 d7，则保留 DFlash2 并从 k6/k5 与 host 修复入手。
- **DFlash2 k<7 当前构建未测**：task116 k 曲线是旧构建/旧任务；108K 当前构建仅 d7 数据。Wave1 是
  必需输入，不能仅凭历史 task116 把 k6 设为默认。
- **Tree/EV 长上下文不可用**已由代码门禁确认；short tree 默认 off 保持（round15 数据）。
- **代码改动（如需）归属**：本任务仅文档；后续 k 默认/console 默认是 `tools/console` 配置与
  `controller_recipe`（draft tokens 不在 recipe，只在 console/CLI）；上下文自适应 k、MTP 低帧图等
  引擎代码需另开任务并避开并行 round18 host 修复的 `decode.cpp`/`graph` 区域。
- **未跑 GPU、未改源码、未 commit**；所有 A/B 数值由 lead 在隔离 serve 11439 串行执行后回填。
