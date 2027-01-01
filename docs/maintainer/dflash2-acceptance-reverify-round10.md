# DFlash2 d12 接受率复核（task-72，round 10）

日期：2027-01-01。代码基线：master `a5cab64b9`（含 `61b435851` / tag `v1.4.2-rtx4090`，round 9
修复）；对照 `v1.2.1-rtx4090`（`17dfb31fc`）与 `final6/final7`（2026-12-24 构建，v1.2 时代）。
本任务只读分析，未跑 GPU、未改代码、未提交。历史数据来自 `.temp` 日志（`H:\repo-current\.temp`）
与 lead 的 round-10 扫描（3095 条 prompt≥8000 的 `done` 行）。

## 0. 结论摘要

1. **当前 12–17% 不是接受率回归**。v1.2 时代同参数（d12 / 262K / C8 / rk4v4 / q4native
   abliterated）的长输出实测就是 **12–35%（多数 15–24%，中位约 19–20%）**
   （`final7-live-engine8.log` 84k–139k prompt：表见 §1.1；`final6_console_console.log`
   77k–101k：12.8–23.5%）。
   现默认（round 9 eager + device index + tree ON）64k doc prompt **12.7%**、7k **19.9%**、短
**24.7%**；live 4.2k thinking-high 160 tok **17.0%**。12.7–17% 落在历史长输出 12–35%（多数
15–24%）区间内（低于 final7 的中位 ~19–20%，但 prompt 类型不同：perf harness 是设计文档续写，final7 是
   agent/tool-call 长输出；greedy 轨迹对接受率影响很大）。
2. **用户记忆的 ~26% 有历史依据，但口径不同**：
   - **ct=8 短探针**（2026-12-27/28，v1.3 时代，132k–167k prompt）：`3/11=27.3%`、
     `4/11=36.4%`、`4/10=40%`、`5/6=83.3%` 等；drafted 仅 6–16、2–4 轮、且首轮 extent 被
     `max_tokens` 截断（见 §2），**统计噪声大且接受率被抬高**。
   - **短 prompt 的 d4/d8 旧日志**：`ck_dflash2_auto_01`（short 91，**draft=4**，bf16，T=2，
     ctx4096）44/75=**58.7%**；`df2_auto_tier0_01`（short 91，**draft=8**，bf16，T=2）49/104=
     **47.1%**；`e2e_clean_t1_df2_eager`（short 91，draft=8）17/43=39.5%。**不是 d12、不是
     262K/rk4v4**。
   - **final7 长 agent 输出**多数 15–24%，少数 26.8%、32.5%、34.8%（对应输出 6.6k/1.7k/2.2k）；
     也有 12.1%、13.3%、13.8% 的低值行。
   - d12 短 prompt 历史本身就有低值：`livecfg2_ring0/1`（2026-12-28，pt=281，ct=24）
     14/87=**16.1%**。d12 的接受率显著低于 d4/d8。
3. **接受率口径未变**：serve 日志 `dflash2 accepted X/Y (Z%)` = `speculative_accepted_tokens /
   speculative_draft_tokens`（`src/serve/operational_log.cpp:323-329`）＝ accepted draft tokens /
   drafted tokens。**分子不含每轮必出的 root/bonus token；分母是实际 drafted extent（满窗 12，
   预算尾轮会缩小），extent==0 的单 token fallback 轮不进分子/分母**。Tree 轮同口径：树 tokens
   不额外计入 drafted，root/bonus 不计，`accepted_i <= extent`。历史 timings 的
   `draft_n_accepted/draft_n` 同为 accepted drafts/drafted tokens（ck_dflash2_auto_01：draft=4,
   output 64, 44/75 → rounds=64-44=20，drafted/round≈3.75）。**口径没有变化。**
4. **长上下文接受率低是结构固有**：pack drafter 是 5 层滑动窗口模型，`window=2048`、
   `kRing=2064`（`src/ops/dflash2/pack_drafter.cu:36,421-460,629`；启动日志
   `[dflash2] pack-native drafter: hidden=2048 layers=5 taps=5 heads=16/2 inter=6144 window=2048
   rank=256`）——只条件于最近 ~2048 个 target context token，看不到 64k 长程检索信息；v1.2.1
   同窗口同几何。且 `--draft-tokens 12` 的 rows 8..15 是 8 行训练块的 16 行扩展（rows 0..7 训练、
   8..15 为 untrained extension）；d7/d8 只用训练 8-row 块。接受率随上下文长度单调下降：
   短 ~25–30% / 7k ~18–20% / 64k ~12.7%。
5. **逐项排除**：tier-0 前缀 head 在本 artifact 已禁用（head k=2048，非 2560，见 §3.1）；
   Tree-16 只在短前缀（≤2048）生效，长 prompt 0 行 `[qsa-tree16]`；loop_cd gating 在默认
   T=1 bypass 下不生效；captured Finish/full-KV 实验臂的低接受率是混合效应、非当前默认（§3.5）；
   未发现新的接受率代码 bug。**待测杠杆**：draft-tokens 下调（d8/d7，最可能提升 accept%）、
   wide off（`NINFER_HC_BF16TC`，v1.4.0 起默认 ON 且 DFlash2 d12 verify width=13 命中）、
   `NINFER_DFLASH2_BLOCK_PASSES>1`（多 pass block）、d8 + `NINFER_DFLASH2_PACK_HEAD=linear`
   （参考 Q5 head，≤8 列）。A/B 矩阵见 `H:\repo-current\.temp\perf\accept-matrix.md`。

## 1. 历史接受率证据（按 prompt 长度/output 口径）

### 1.1 v1.2 时代长 prompt + 长输出（同参数：d12 / 262K / C8 / rk4v4 / q4native）

`H:\repo-current\.temp\task119\final7-live-engine8.log`（2026-12-26，release final7，
`R:\infer-a3b-release-20261224-final7\ninfer-serve.exe`，abliterated q4native，draft_tokens=12，
max_context 262144，controller auto，`--spec dflash2`）：

| req | prompt | output | accepted/drafted | accept |
|---|---|---|---|---|
| #1 | 99,451 | 10,659 | 7,431/38,724 | 19.2% |
| #3 | 84,717 | 6,241 | 4,305/23,232 | 18.5% |
| #4 | 92,297 | 6,732 | 4,989/20,904 | 23.9% |
| #5 | 99,583 | 180 | 106/876 | 12.1% |
| #6 | 100,557 | 4,529 | 3,203/15,900 | 20.1% |
| #7 | 106,270 | 1,691 | 1,346/4,140 | 32.5% |
| #8 | 107,983 | 2,932 | 2,096/10,032 | 20.9% |
| #11 | 110,974 | 259 | 161/1,164 | 13.8% |
| #12 | 111,746 | 6,599 | 5,033/18,792 | 26.8% |
| #55 | 118,398 | 2,170 | 1,750/5,028 | 34.8% |
| #56 | 121,171 | 3,386 | 2,462/11,076 | 22.2% |
| #58 | 124,716 | 714 | 530/2,208 | 24.0% |
| #59 | 125,865 | 500 | 330/2,040 | 16.2% |
| #61 | 130,192 | 3,101 | 2,248/10,224 | 22.0% |
| #62 | 133,346 | 189 | 125/756 | 16.5% |
| #63 | 133,683 | 2,864 | 1,954/10,908 | 17.9% |
| #69 | 136,600 | 260 | 160/1,200 | 13.3% |
| #70 | 137,748 | 892 | 575/3,792 | 15.2% |
| #71 | 138,832 | 2,077 | 1,343/8,808 | 15.2% |

→ 长输出分布 **12–35%**，多数 15–24%，中位约 19–20%；长 prompt（84k–139k）与长输出（>2k）
并不保证更高接受率。Output 为日志 `output` 字段原值；accept/drafted 为日志原值。

`H:\repo-current\.temp\final6_console_console.log`（2026-12-24，final6，non-abliterated
`qwen4_35b_a3b_q4native`，d12/262K/C8/rk4v4，auto）：

- 77,491 / 2,703 → 1,677/12,312 = **13.6%**；81,190 / 1,007 → 632/4,500 = **14.0%**；
  82,397 / 4,837 → 3,258/18,936 = **17.2%**；88,135 / 366 → 237/1,536 = **15.4%**；
  88,744 / 294 → 206/1,044 = **19.7%**；90,929 / 634 → 468/1,992 = **23.5%**；
  91,592 / 171 → 109/744 = **14.7%**；92,771 / 777 → 470/3,684 = **12.8%**；
  94,123 / (长) → 2,071/15,768 = **13.1%**；97,540 → 2,301/13,032 = **17.7%**；
  101,325 → 4,943/29,892 = **16.5%**；115,056 / 7,332 → 4,588/32,916 = **13.9%**。
  → **12.8–23.5%**。

### 1.2 短 prompt / 不同 draft 数 / 不同精度（不可与 d12 262K 直接比）

- `ck_dflash2_auto_01`（2026-12-30，short 91 / output 64，draft=4，bf16，T=2，ctx4096，greedy）：
  44/75 = **58.7%**。
- `df2_auto_tier0_01`（2026-12-30，short 91 / 64，draft=8，bf16，T=2，ctx4096，greedy）：
  49/104 = **47.1%**；`df2_full_02/04` 同为 49/104。
- `e2e_clean_t1_df2_eager`（2026-12-30，short 91 / 24，draft=8，bf16，ctx4096，T=1 eager）：
  17/43 = **39.5%**。
- `expert-ring/livecfg2_ring0/1.engine.log`（2026-12-28，pt=281 / output 24，draft_tokens=12，
  q4native abliterated，262K/rk4v4，auto）：14/87 = **16.1%**（两臂相同）。
- `.temp/console-engine.log`（2026-11-20，pt 31k–40k，output 2–417）：29.4%、51.3%、35.8%、
  34.3%、47.3%、28.0%——**v1.1 之前的旧版本/旧 artifact，不具可比性**，仅说明扫描中会出现。

### 1.3 ct=8 短探针（接受率被预算截断抬高、方差极大）

`prefill-validation/logs/t89_default_r91.log`（2026-12-28，pt=31,465，output 8，d12，262K/C8/
rk4v4/q4native，auto）：req 序列 3/11=27.3%、2/16=12.5%、4/11=36.4%、2/16=12.5%、3/11=27.3%、
3/12=25.0%、4/10=40.0%、4/8=50.0%、2/16=12.5%…（同一 prompt、同一配置，因 greedy 轨迹/截断
不同，drafted 在 6–16 间变化）。

`prefill-validation/logs/c8_serialoff_state8.log` / `c8_baseline_state8.log` / `t45_postidle_long8.log`
（pt≈132k，output 8，d12，262K/C8/rk4v4）：`4/11=36.4%`、`3/11=27.3%`、`2/16=12.5%`、
`4/10=40%`、`5/6=83.3%`、`5/9=55.6%`、`5/7=71.4%`、`2/16=12.5%`、`3/13=23.1%` 等
（drafted 6–16）。

→ 这些 ct=8 探针里的 `3/11=27.3%`、`4/11=36.4%` 与用户“~26%”最接近，但见 §2 的截断分析：
它们不是 12-draft 稳态接受率。**长输出历史（§1.1）在 v1.2 时代就是 12–35%（多数 15–24%）**，所以“当前 12–17%”
不构成回归证据；若要确认仍需同 prompt 跨版本 A/B（旧 final7 二进制已不可复现或可另行运行）。

## 2. 接受率口径核实（代码，master `a5cab64b9`）

- serve 日志：`operational_log.cpp:323-329`：
  `acceptance = speculative_accepted_tokens / speculative_draft_tokens`。
- DFlash2 Finish 统计：`decode.cpp:2795-2799`
  `extent = min({draft_window, remaining-1, capacity-frontier-1})`；
  `decode.cpp:3286` 校验 `accepted_i+1 == count_i` 且 `accepted_i <= extent`；
  `decode.cpp:3324-3332`：`if (extent==0) fallback_steps+=1; else { rounds+=1; drafted_tokens +=
  extent; accepted_tokens += accepted_i; accepted_per_position[i] += 1 (i<accepted_i); }`。
- 所以 **分子 = accepted drafts（不含 root/bonus token）**；**分母 = Σ extent（实际提供的 draft
  token 数）**；每轮输出的 anchor/root（`count_i-accepted_i`，正常为 1）不进任一计数；输出
  token = Σ(accepted_i+1) = accepted_total + rounds（+ fallback rounds 的 1 token）。
- **Tree 轮**：`proposal_extents = extent = k`（12），tree verify width = k+1 = 13 个节点
  （root + k drafts）。`df2_tree16_accept_greedy` 最多 license width 个 token，即 accepted
  drafts 最多 k=12=extent；`drafted_tokens += extent`、`accepted_tokens += accepted_i` 不变；
  不会把树节点/root 计进 drafted 或 accepted。`accepted_i <= extent` 的校验对 tree 轮同样生效。
- **历史 timings**：`ck_dflash2_auto_01.result.json` 的 `timings.draft_n=75`、
  `draft_n_accepted=44`、`predicted_n=64`、args draft=4 → rounds=64-44=20、75/20≈3.75≈draft 4、
  44/75=58.7%；与当前 `accepted/drafted` 同义（accepted draft tokens / drafted tokens，bonus 不
  计）。`draft_n` 是 llama.cpp 的 draft tokens 计数，本引擎的 `speculative_draft_tokens` 与之
  一致。
- **ct=8 截断示例**：`max_tokens=8` → 首轮 `remaining=8` → `max_by_budget=7` → `extent=7`
  （不是 12）。若首轮 accept 2、次轮 accept 1、第三轮 accept 0，则 drafted=7+4+2?（依剩余预算），
  直到 remaining==1 时 extent=0 走 fallback 单 token 轮（不计入分子/分母）。
  具体到 `3/11`：extents `7+3+1=11`（3 个计数轮）＋2 个 fallback 单 token 轮，输出 =
  (2+1)+(1+1)+(0+1)+2=8（若各轮 accepted 为 2,1,0）；即首轮仅 draft 7、分母从 12 缩到 7。
  `4/11`：同为 `7+3+1` extents、accepted 4（如 3+1+0）；`4/8`：`7+1`（2 轮）等。
  **因此 ct=8 的 27–36% 不能用来代表 d12 稳态接受率；长输出的 `drafted` 才接近 12×rounds。**
- **当前默认的数字**（lead 实测，最终 release eager）：short 42/128 accept 24.7%、7k 19.9%、
  64k 12.7%；tree off 29.7/17.9/12.7%；live 09:2x 4.2k thinking-high 160 tok 17.0% (106/625)，
  同 prompt temp 1.0 6.6%；live 64k plain ct=8 探针 3/11=27.3%（截断探针）。所有这些都与历史
长输出 12–35%（多数 15–24%）同一量级。

## 3. v1.2.1 → master/round 9 的接受率相关审计

### 3.1 tier-0 词表前缀 head（v1.3.0 `c4c813876`）：本 artifact 已禁用
- 启动日志：`[mtp-tier0] disabled: no linear route for a 65536-row prefix of qtype=1 k=2048;
  using the full proposal head`。
- `src/models/common/text_arch/execution/text.cpp:99`（`mtp_tier0_prefix_head`）要求
  `w.qtype == Q5_G64_FP16 && w.k == 2560 && rows%64==0`；本 q4native 模型 head k=2048 →
  `tier0_vocab_prefix_head` 返回 nullptr，DFlash2 用全头 A16 `linear_topk`。
- 因此 tier0 不是当前接受率原因；`NINFER_MTP_TIER0_VOCAB=0` 预期逐位一致（round 9 A/B 也
  已确认）。注：若模型 head k=2560（其它 35B 变体），tier0 才可能生效（Auto 65536 行/hold 32）。
- MTP 的 d4/d8 高接受率与 tier0 无关（当时是 bf16/T=2/短提示）。

### 3.2 Tree-16 默认 ON（v1.4.0 起）
- T16-B selector/frame 只在 pack proposal 中；`select_tree16` 不写链 `drafts_all/q_real`。
  Finish tree verify 需 `tree16_round_readiness.active`（greedy、无 grammar、headroom、
  QSA dense-equivalent 子集 `frontier+width <= 4*S`、streamed readiness 等）。
- 实测 `.temp/perf/runs/df2_default/serve.log`：`[qsa-tree16]` 出现在短 greedy req#2（768 行
  = 10 层 × 树轮），长 prompt（7k/64k）**0 行**；`[tree16] CUDA Graph on...` 只出现一次（短轮）。
  长 prompt >2048 → 非 eligible → chain；`NINFER_DF2_TREE16_CAL=0` 只影响短前缀（短 accept
  24.7% → 29.7%；长 64k 12.7% 不变）。
- tree 轮的接受率也按同口径计入（§2）；tree 不会提高长上下文接受率（也不降低）。
- **补充（qsa-prompt task-73 只读结论，已在 master 核对代码）——Tree 短轮接受率低于链的一个
  已知原因：selector 缺 `log_z_tail`**。`pack_drafter.cu:1312-1320` 调
  `df2_select_tree16_calibrated(..., /*log_z_tail=*/nullptr)`；`dflash2_tree16.cu:141-164` 在
  `log_z_tail == nullptr` 时令 `pit = 1.0f`，即每行 top-16 概率被归一化为 1（`p_in_top=1`）。
  上游 Strata 默认 `set_tree16_mode(on, tail_sink=true)`，每轮先算全词表 excluded-tail 的
  log partition，用 `P(top-16)=Z_top/(Z_top+exp(log_z_tail))` 缩放；否则「次叉 chimera 的
  深度≥2 真子节点落在 top-16 外」时会被错误地当成 100% 质量，selector 把树预算花在 target
  不会走的分支上，主脊变短。这与实测 **Tree ON accepted/round 3.21 vs 链 3.86（24.7% vs
  29.7%）** 方向一致（仅短前缀 ≤2048；长 64k 不受影响）。修法建议：`linear_topk` 在全词表
  扫描时顺带输出 per-column logsumexp（不物化 logits），PackDrafter::select_tree16 增加
  `log_z_tail` 形参透传给 kernel 已有分支（`row_alpha`/内部自动算，无需外部传）；
  验证：`NINFER_DF2_TREE16_PROBE=1` 看 `[tree16] rows=12 budget=13 ... spine=N`，若 spine
  明显 <12 即支持该假设。该修复不在本任务范围（涉及 linear_topk/pack_drafter/kernel），
  需另行排期/GPU 验证。
- **补充成本点（qsa-prompt task-73，行号为 master a5cab64b9）**：Finish proposal 每 row
  `live_pre` D2H+sync（`draft.cpp:2192-2198`）；verify setup 每 row `live`+`parents` 两次
  sync（`draft.cpp:2255-2262`），可 batch async + 1 sync 并复用 `live_pre`；GDN counts
  D2H+sync（`draft.cpp:2566-2570`）与 `qsa_stream_tree_commit` 元数据同源（可让其返回/接收
  host_counts 省一次）；`pack_drafter.cu:1291-1296` 每 lane 每轮重复
  `df2_quant_rows`+`hidden_projection` GEMM，而 `draft.cpp:1195-1204` 已 `project()` 同一
  hidden，可共享（proposal 数学不变）。这些是 tree-eligible 短轮的 proposition/verify 成本，
  不影响长上下文接受率。

### 3.3 wide/BF16TC 默认 ON（v1.4.0 `190151e50`）——**待测重点**
- `wide_pair_policy.h`：`NINFER_HC_BF16TC` unset/空即 ON；`NINFER_HC_BF16TC_NG4`、`_FUSE_RED`
  同理；作用于 HC T=9..32（`kMinTokens=9`、`kBaseMaxTokens=24`、`kNg4MaxTokens=32`）。
- DFlash2 d12 的 verify width=13 → target verify 命中 wide pair；v1.2.1 时 wide 是 opt-in
  （task-69 doc §3.6 记载默认 ON 是 `190151e50` 引入）。这是 v1.2.1→now **目标验证数值路径**的
  实质变化，可能通过 greedy near-tie 改变接受率/输出文本。**A/B 建议见矩阵 M5**（wide off 后
  若 64k accept 回升到历史 18–20%，则它是差距来源；同时比较 decode 变化）。
- 注：wide 的设计是加速/中性，不是接受率修复；若 wide off 提高 accept 但 decode 变慢，需按
  用户“接受率/吞吐”目标权衡。

### 3.4 loop_cd gating（v1.3+）
- `src/models/common/text_arch/program/loop_cd_flags.h:14`：`loop_cd_flag_gating_enabled()` 需
  `adapter.loaded() && adapter.dual_coda && adapter.cd_thinking && !loop_adapter_bypass() &&
  loop_coda_gating_active()`；默认 T=1（`NINFER_LOOP_BYPASS=1`、`DEFAULT_PASSES=1`）→ false。
- 所以默认路径不进入 loop dual-coda 门控；`NINFER_LOOP_AUTOLOAD=0`/`LOOP_BYPASS` 仅在显式
  T≥2 时相关。A/B 可作为排除项（`NINFER_LOOP_AUTOLOAD=0` 或 `NINFER_LOOP_CD_GATING` 若有）。

### 3.5 captured Finish / full-KV 实验臂（round 9 已回退，不是当前默认）
- `.temp/perf/runs/df2_default`（2026-01-01 01:23–24，01:17 构建）是 round-9 的
  **full-KV + EC trim + captured Finish** 实验，不是最终默认：
  日志 `[graph] speculative family captured ... finish`、`[loop] graph: KV fully resident
  37450/37450 page(s) (+162 MiB device); expert cache 12800 -> 12224 MiB (trim 576 MiB)`、
  `kv page dial 74900`；最终默认（eager）为 `[graph] skipped: KV residency may need a Host
  fetch...`、`kv page dial 8192`、EC=12800 无 trim、tree scratch 70 MiB。
- 该实验臂 7k accept 9.4%（24/254）、64k 5.9%（18/307）/8.4%（22/262），短 24.7%；最终默认
  （eager+device index，tree ON）7k 19.9%、64k 12.7%、短 24.7%；tree off 29.7/17.9/12.7。
- **不能把它归因为 captured Finish 包络 bug**：`DecodeGraphFamily::install(profile)`
  （`graphs.cpp:254-275`）在 `installed_profile != index` 时 `cudaGraphExecUpdate` 到
  `select(batch, frontier)` 选中的 profile definition（失败才 instantiate）；topology_class=0
  折叠的 6 桶仍使用所选 frontier 桶（7k→[2048,8191] 的 8191 包络）。
- full-KV/trim + captured Finish + 不同 greedy 轨迹是混合变量；**wddm-pin task-74 hybrid 默认
  8191 的 A/B 必须加 7k accept/输出 hash 门禁，并拆四臂**（见 accept-matrix M6）。
- round 9 修复把 T=1 默认恢复为 device index + 自动 KV cap（eager）→ release default 90.6 /
  70.9 / 57.8 tok/s（72.5? 以 release note 为准），accept 24.7/19.9/12.7%。

### 3.6 其它
- **QSA index**：round 9 恢复 T=1 默认 `leaf=device coarse=device`（v1.2.1 一致）；v1.4.0 的
  host index 是 prefill 回退主因，且可能影响目标数值（host/device 路径），已回退。
- **streamed QSA**：Auto max_context≥131072 默认开（v1.2.1 相同）；rk4v4 相同。
- **draft 侧默认**：A16 `linear_topk` 默认头、`NINFER_DFLASH2_PACK_HEAD=linear` 仅 ≤8 列；
  `NINFER_DFLASH2_BLOCK_PASSES` 默认 1、`NINFER_DFLASH2_CAUSAL` 默认 causal、
  `NINFER_DFLASH2_BLOCK_LEGACY` unset→causal、`NINFER_DFLASH2_PACK_GRAPH=1`（16 行 block graph）
  均与 v1.2.1 一致（v1.2.1 已含 16-row wide block `0ec13e93f`、A16 头、pack graph
  `5cae09884`）。
- **draft window**：`propose_dflash2_pack` 的 `k=12` → `wide_block = k > geometry.block-1(7)` →
  `block_rows=16`、`real_columns=12`；rows 0..7 是训练 8-row 块，rows 8..15 是 16-row 扩展。
  d8（`k=8`）也用 16-row block 但 `real_columns=8`（rows 0..7，全部训练行）；d7（`k=7`）走
  训练 8-row block（block_rows=8、real_columns=7）。因此 d8/d7 的接受率应高于 d12（d12 的
  9..12 号 draft 来自未训练行）。**这是最可能的接受率杠杆**（矩阵 M2/M3）。

## 4. 可提升接受率的杠杆（带风险/代价）

| 杠杆 | 预期效果 | 代价/风险 |
|---|---|---|
| `--draft-tokens 8`（或 7、10） | accept% 明显高于 d12（d8/d7 仅用训练 8-row 块）；accepted/round = accept%×k 需比较 | 每轮 token 上限变小；若 accept% 提升不足以补偿 k 降低，decode tok/s 可能持平/下降；A/B 必测 accepted/round 与 tok/s |
| `--draft-tokens 8` + `NINFER_DFLASH2_PACK_HEAD=linear` | 参考 Q5 头 + `df2_topk`（≤8 列） vs 默认 A16 `linear_topk`；可判定 head 精度是否是接受率瓶颈 | 参考头较慢（full logits FP32 + df2_topk）；d12 不支持（会抛错） |
| `NINFER_DFLASH2_BLOCK_PASSES=2..`（d12 或 d8） | 多 pass block：后段 draft 行条件于前段已固定行，可能提高后段接受率（未验证，现有 debug 旋钮） | proposal 变慢；需要检查是否与 reference 语义一致，可能只适合作为实验/推荐配置 |
| wide off（`NINFER_HC_BF16TC=0` + `_NG4=0` + `_FUSE_RED=0`） | 回到 v1.2.1 的窄 HC 数值路径；若 greedy 轨迹/near-tie 是差距来源，accept 可能升到历史 18–20% | wide 原本为加速/中性，off 可能变慢；输出文本可能变化 |
| `NINFER_QSA_STREAMED=0` / host index | 改变目标 KV/index 数值路径；仅作诊断 | streamed=0 可能 VRAM 不足；host index 是 v1.4.0 性能回退源，不推荐默认 |
| `NINFER_MTP_TIER0_VOCAB=0` | 本 artifact 已禁用（k=2048），应逐位一致；负向确认 | 无 |
| `NINFER_DFLASH2_CAUSAL=0` / `BLOCK_LEGACY=1` | 非因果 block 注意力（让 mask 行看 anchor/兄弟行）；reference 默认 causal on q4_lite，预期变差 | 仅作负向 A/B/确认默认正确 |
| `NINFER_DFLASH2_PACK_GRAPH=0` | 关 pack block graph（应 exact）；sanity | 变慢 |
| `NINFER_DFLASH2_FINISH_GRAPH_HYBRID`（wddm-pin） | 短 frontier captured、长 eager；需 gate 7k accept | captured/full-KV 实验臂显示 7k/64k accept 曾下降，需隔离 full-KV/trim |
| Tree-16 selector `log_z_tail`（qsa-prompt task-73） | 补齐 excluded-tail 的 p_in_top 缩放，减少 selector 把树预算投到 top-16 外的无效分支；可能提高短前缀 tree accept（当前 24.7% vs 链 29.7%） | 需改 `linear_topk`（全词表扫描顺带 logsumexp）、`PackDrafter::select_tree16`/kernel 透传；仅 ≤2048 短轮，不影响 64k 长上下文；需 GPU 验证 |

## 5. 结论与建议

- **对用户的回答**：当前 DFlash2 d12 在 64k 长 prompt 的 12–17% 接受率属于**固有水平**
  （draft 模型 2K 窗口 + d12 的 untrained 扩展行 + 长上下文难度）；v1.2 时代同参数长输出
实测 12–35%、多数 15–24%（final7/final6 日志），用户记忆的 ~26% 来自 ct=8 短探针（27–36%，分母被截断
  抬高）或短 prompt 的 d4/d8（42–59%）。**口径未变，非回归。**
- 若要改善长 agent 的**接受率/吞吐**，优先 A/B：`--draft-tokens 8`（+ 可选 d7/d10）→ wide off
  → block passes → d8+linear head。预计 d8 接受率会明显高于 d12；是否提升 tok/s 取决于
  accepted/round×k 与 proposal 成本，需 lead 实测。
- 若需要同时保留 d12 的 throughput，可考虑按上下文长度自适应 k（短/中 d12，超长 d8）——
  仅建议，未改代码；改动点 `draft_window` 选择（decode.cpp）不在本任务范围。
- 无代码 bug 修复请求；未改任何源码。A/B 命令见 `.temp/perf/accept-matrix.md`。

## 7. 后续实现拆分（qsa-prompt task-73 接口方案，待 lead 另开任务/指派；本轮未改代码）

1. **log_z_tail（Tree 短轮接受率，最高优先）**
   - Producer：扩展 `ops::linear_topk`（`include/ninfer/ops/linear_topk.h`、`src/ops/linear_topk/*`）
     两个 overload 末尾加可选 `Tensor* log_z_tail = nullptr`（FP32 [U]，与 `candidate_scores`
     同列序）。语义：`m=max_v logit_v; s_all=Σexp(logit_v-m); s_top=Σ_{j<16}exp(score_j-m);
     tail=max(s_all-s_top,1e-7*s_all); log_z_tail[u]=m+log(tail)`；基于同一批原始 logits、同一
     valid 行集（tier0/Q4 optimized 只对参与 top-k 的行求 tail）；若需额外跨 CTA partial
     workspace，给 `linear_topk_workspace_capacity_bytes(...)` 加 `bool with_log_z_tail=false`
     并同步 `startup.cpp:1111/1188` 两处 planner 调用（startup.cpp 不在本轮写范围）。
   - Caller：`draft.cpp:1352-1356` A16 路径分配 `Tensor log_z_tail = work.alloc(FP32,
     {real_columns})`，传给 `ops::linear_topk(..., &log_z_tail)` 与
     `drafter->select_tree16(..., /*row_major_inputs=*/false, params, log_z_tail.data)`；pack 逐
     lane、batch=1，`log_z_tail[r]` 列序即 selector row 序，无需转置。
   - Reference 路径（`NINFER_DFLASH2_PACK_HEAD=linear` / tier0，`draft.cpp:1368-1391`）：`logits32`
     已物化 [rows][public_rows]、`score_real` [rows][16] row-major → 直接移植 upstream
     `df2_logits_tail_sink`（1-stage 足够；tier0 时 `public_rows=tier0_rows` 自然一致）。
   - `PackDrafter::select_tree16`（`pack_drafter.h:189-192`/`.cu:1275-1329`）：末尾加
     `const float* log_z_tail = nullptr` 默认参数，内部透传 `df2_select_tree16_calibrated(...,
     cb_q4, /*log_z_tail=*/log_z_tail)`（kernel 已支持非空）；建议 env
     `NINFER_DF2_TREE16_SINK=0/1`（上游默认 true）用于 A/B 与回退，默认值需 lead 决定（变更
     tree 短轮行为，应 GPU A/B 后定）。
   - A/B：`NINFER_DF2_TREE16_PROBE=1` 看 `[tree16] rows=12 budget=13 ... spine=N`（spine≪12 即
     分支/主脊假设）；开/关 sink 对比短 greedy accept/round；`NINFER_DF2_TREE16_CAL=0` 为链基线；
     长 64k 不受影响（无 tree 轮）。
2. **Finish 同步合并（draft.cpp）**：pre-gate 循环只 enqueue `valid_nodes` D2H 到
   `tree_live_pre[row]`，循环后一次 sync（`draft.cpp:2191-2199`，在 2214 消费前）；setup
   （2249-2264）复用 `tree_live_pre`（不再读 valid_nodes）、parents 全 row 批量 enqueue，循环后
   一次 sync，再做 clamp + 三个 D2D copy；可将 parents D2H 提前与 live_pre 同批（batch=1
   setup 3 sync/round → 1 sync/round；仅影响 tree-eligible 短轮）。
3. **GDN counts 与 `qsa_stream_tree_commit` 合并（跨 qsa/draft）**：`qsa_stream_runtime.h` 的
   `QsaStreamTreeCommitArgs` 加可选 host mirror `host_base_positions/host_licensed_counts/
   host_table_rows`（全非空时 helper 跳过 cache-miss 的 D2H+sync；任一为空走 fallback）；
   字段最终约定（在现有 `after` 之后追加、不动已有成员/顺序）：
   `const std::int32_t* host_base_positions = nullptr;`（host [batch]，等于
   `qsa_tree16_stream_info().base_positions` 的值）→
   `const std::int32_t* host_licensed_counts = nullptr;`（host [batch]，等于
   `*licensed_counts` 设备值）→ `const std::int32_t* host_table_rows = nullptr;`（host [batch]，
   等于 `*table_rows` 设备值）。全非空：cache miss 时跳过 3×D2H+sync，用 host 值做原校验
   （count∈[0,columns]、base≥0、table_row∈[0,table_rows_total)、g∈[0,blocks_per_row)）并建
   targets/store，hit 时照常 touch；**`args.licensed_counts`/`args.table_rows` 设备指针仍必填**
   （commit kernel 用），host mirror 只替代元数据读回；任一为空完全走现有路径；校验失败仍
   `return false` 且不 store。三个数组必须活到 helper 返回。
   **字段添加二选一（勿两人同时改头）**：(a) lead 把 `qsa_stream_runtime.h` 加进 qsa-prompt
   task-73 写范围 → qsa-prompt 改头 + `.cpp` 消费端，我只改 draft.cpp 传值；或 (b) 我（或 lead）
   在 clean worktree 加这 3 个字段后把 diff 发 qsa-prompt，qsa-prompt 在 `.cpp` 按字段名实现
   消费端。qsa-prompt 已同步 lead 请求裁决。
   draft.cpp 在 GDN counts 读回处（2566-2570；若 `linear_attention_layers==0` 则在 2631 loop
   前补同样读取）把 base/counts/rows 三次 D2H 合一批、一次 sync；数组活到 commit loop 结束，
   赋给 args；GDN commit rows 直接用 `host_counts[row]`。**该头改动需 lead 同意/扩展 qsa-prompt
   写范围，或由 lead 指派**；非 streamed/无 GDN 的路径保持原样。
4. **共享 `df2_quant_rows`+`hidden_projection` GEMM（低优先，建议暂缓）**：`pack_drafter.cu:
   1291-1296` 每 lane 每轮重复 quant+GEMM，而 `draft.cpp:1195-1204` 已 `project()` 同一 hidden；
   但 `hsel_` 是 FP32 row-major [row][rank]、`projected` 是 BF16 [rank,cols] column-major，
   共享需改 kernel 契约或加 BF16→FP32 transpose；成本约 15.7M MAC+1 quant，对 43ms 轮 <0.2%，
   除非 profiling 显示，否则暂不做。
