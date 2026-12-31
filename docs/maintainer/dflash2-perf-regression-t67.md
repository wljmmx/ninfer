# DFlash2 性能回退定位（task-67）

日期：2027-01-01。仓库：`ninfer` HEAD `e13f1312c`（父 `9d0955ee8` 为 v1.4.1 / round 8）。
对照基线：tag `v1.2.1-rtx4090` = `17dfb31fc`（2026-12-29 01:15）。工作树含其他 agent 的
sm75-port/staged 改动，本任务未触碰；本任务改动见 §3。未跑 GPU、未提交、未部署（GPU 由 lead 跑）。

用户 live 启动参数（`.temp/heat-r2/live_launch_record.json`，v1.2.x 时代旧记录同参）：

```
ninfer-serve.exe <q4native.ninfer> --max-context 262144 --max-concurrency 8 --max-pending-requests 16 \
  --prefill-chunk 4096 --kv-dtype rk4v4 --controller-mode auto --kv-capacity auto \
  --kv-residency-slack-mib auto --kv-evict auto --preserve-thinking --vision \
  --spec dflash2 --draft-tokens 12
```

`consoleEnv: {}`（无 tier-0/streamed 等环境覆盖）。所以 Auto 控制器策略全部生效：QSA streamed
（262K ≥ 131072 默认开）、tier-0 词表前缀（Auto 默认 65,536 行 / hold 32）、DFlash2 Finish 图
batch_limit=1、Tree-16 默认 ON（v1.4.0 起）。

## 1. 结论摘要

1. **Tree-16 默认 ON 不改变链提议/接受**：`select_tree16` 只写自己的 plan/frame scratch，链
   `drafts_all`/`q_real` 在此之前已由 `select()` 写出，`propose_batch_impl` 仍用链 drafts；
   tree verify 仅在 `tree16_round_readiness.active` 时替换 verify 矩形。
   `NINFER_DF2_TREE16_CAL=0` → `tree16_enabled()==false` → selector/frame 跳过、
   `facts.env_on=false` → 纯链路径；长上下文（非 tree-eligible）轮输出/接受与 tree 关时一致。
   短 greedy 且 `frontier+width <= 4*selection_blocks`（S=512 → ≤2048）的轮在 CAL 默认 ON 时走
   tree verify/accept，接受/输出与链不同是预期。
2. **Tree-16 默认 ON 对非 eligible 轮有真实额外开销**（v1.4.0 引入，已修复，见 §3）：
   - Forward 每个 lane、每轮（`real_columns∈[1,14]`，d12→12）跑
     `select_tree16`（`df2_quant_rows` + `candidate_selector.hidden_projection` GEMM +
     unary 重排 + 校准 selector kernel）+ `build_tree16_verify_frame`；C8 每轮 8 份，长上下文
     永远用不到。
   - Finish `facts.env_on = tree16_enabled() && !capturing && !warm_dry_run()`；**eager Finish
     轮**（C8 因 `finish_batch_limit=1`，batch 2..8 都是 eager；以及 `--no-cuda-graph`）在
     `if (facts.env_on)` 下对**每行**做 `valid_nodes` D2H + `cudaStreamSynchronize`，位置在任何
     greedy/grammar/subset 判定之前；长上下文每轮逐行同步，把 host 串到 Forward/GPU 之后。
   - 修复：Forward 先做 host-only 预门禁，不满足时完全跳过 selector/frame；Finish 先做 host
     预门禁再决定是否做 D2H 同步；跳过/selector 失败时
     `PackDrafter::invalidate_tree16_frame()` 清掉该 lane 上一轮的 frame，Finish 的
     `frames.columns == width` 检查自动保持 chain，不会用旧 frame。
3. **接受率回退的最新嫌疑（未改代码，属 controller/model_instance 范围）**：v1.3.0
   `c4c813876` 给 DFlash2 pack 提议接入 **tier-0 词表前缀 head**。`state.dflash_tier0_active`
   时 `mtp_tier0_vocab_rows()` 前缀（Auto 65,536 / 248,320 行、hold 32；Performance 131,072 /
   hold 8）替换全头：只对 token id `[0, rows)` 做 Q5 prefix `project` + `df2_topk`（不是默认
   A16 `linear_topk`），accepted token id ≥ rows 才把该请求 hold 到全头 N 轮，且
   `observe_mtp_tier0_tokens` 会沿阶梯把 rows 提升（65536→131072→196608→248256，直到覆盖）。
   v1.2.1 没有 tier-0（默认全头 A16）。`--controller stable` 关闭 tier-0（262K 下 streamed
   仍开）。最快 A/B：`NINFER_MTP_TIER0_VOCAB=0`；`NINFER_MTP_TIER0_LOG=1` 可看
   `[dflash2-tier0] hold set/cleared`；`NINFER_MTP_TIER0_ROWS=` 固定行数会锁 tuner。
   文末 GPU 矩阵 A1/A3/A4 直接量化。
4. **Finish 图只捕获 batch=1 不是 v1.2.1→HEAD 的新回退**：`dflash2_finish_batch_limit` 默认 1
   自 `441a8c313`（v1.1.0 前）就存在；v1.2.1 的 Finish capture 循环（6 profiles 折叠
   topology_class=0、`spec_capture_covered` seat 检查、`[spec-finish]` 日志）与 HEAD 相同。
   是否把 C8 的 batch 2..8 纳入捕获需 GPU A/B（`NINFER_DFLASH2_FINISH_BATCH_MAX`），见 §4。
5. **v1.2.1 已有、非回归**：`--draft-tokens 12` 的 16-row wide block（`0ec13e93f`，v1.1.0 起，
   `k>geometry.block-1` 即 true，rows 8..15 为真实 draft）、默认 A16 `linear_topk` 全头提议、
   `NINFER_DFLASH2_PACK_HEAD=linear`（仅 ≤8 列，d12 不能用）、pack block graph
   （`5cae09884`）、Finish 图 batch_limit=1、6 个 frontier profile 桶
   `{96,511,2047,8191,32767,capacity-1}` 与 `chosen->max` 包络（49k–60k frontier 选最后桶
   → 262K 包络，v1.2.1 同）、streamed QSA 默认策略（Auto ≥131072）、rk4v4。
6. `--draft-tokens 12` 的 DFlash2 draft_window 未被 MTP adaptive window 影响（adaptive 只在
   MTP 分支；DFlash2 `width = draft_window + 1 = 13`）。

## 2. v1.2.1 → HEAD 的 DFlash2 路径 diff（只列与解码性能/接受相关的）

| 区域/提交 | 内容 | 是否影响 DFlash2 解码 |
|---|---|---|
| `c4c813876` (v1.3.0) `draft.cpp`/`decode.cpp` | tier-0 词表前缀 head + hold（见 §1.3） | **是**：proposal 词表截断 + 头算法切换；A/B `NINFER_MTP_TIER0_VOCAB=0` |
| `ef2b03d3e` (v1.3.0) | MTP adaptive draft window / tier-0 初版；`decode.cpp` 的 adaptive 只在 MTP 分支 | 否（DFlash2 仍固定 `--draft-tokens`） |
| `b0907668c` (v1.3.0) | stock graph decode / auto KV graph capture；QSA streamed 相关 | 间接（target 前向/图） |
| `bccedac6a` (v1.3.1/v1.4.0) | 262K/C8+1M auto KV capacity + three-tier KV closure | 可能（长上下文 KV 驻留/回收）；tier-ssd 范围，A/B `NINFER_QSA_STREAMED=0` / tier 开关 |
| `07b3f2df4`/`190151e50`/`9d0955ee8` (v1.4.x) | Tree-16 selector/frames/verify/accept、默认 ON（任务 63）、GDN/PLE/QSA tree（64–66）、eager Finish bypass（65） | **是**：见 §1.2/§3；接受率仅 tree-eligible 短轮受影响 |
| `190151e50` | HC wide 默认 ON（`gated_residual` wide pair）、QSA tree/coverage gates | wide 属 wddm-pin/前向；可能影响 target 数值/DFlash2 draft context；gate 对照建议保留 |
| `fec02c583`/`e13f1312c` | 文档/状态记录 | 否 |
| 其它 (`3c2fbba66`, loop T1, logging, MTP exact verify) | host 等待/循环控制/log 门控 | 少量 host 开销，非主因（loop T1 默认） |

在 `src/ops/dflash2/**` 内，v1.2.1→HEAD 只有 tree selector/frames/scratch 相关新增
（`dflash2_tree16.{h,cu}`、`tree16_ple.*`、`pack_drafter` 的 `tree_*`/`vf_*` 缓冲与
`select_tree16`/`build_tree16_verify_frame`/`read_tree16_plan`）；`select()`、`block()`、
`append_context`、top-16/wide block 数学未改（除 tree 块复用 `xqp_/xdp_/hsel_` scratch，
在 `append_context_impl` 之后运行，下一轮会重算，不污染链）。`pack_drafter.cu` 的
`geometry.block=8` 与 wide block 判定 `k > geometry.block - 1` 与 v1.2.1 一致。

## 3. 本任务代码改动（host-only 预门禁 + frame 失效）

- `src/models/common/text_arch/execution/tree16_state.h`
  - 新增 `Tree16ProposalRoundFacts { env_on, headroom_granted, all_rows_greedy,
    any_grammar_masked, full_extent, indexed_attention_present, qsa_subset_ok }` 与
    `tree16_proposal_selector_allowed(facts)`：
    `env_on && headroom && greedy && !grammar && full_extent && (!indexed || qsa_subset_ok)`
    （`qsa_subset_ok` = 每行 `frontier + width <= 4*selection_blocks`，与
    `tree16_qsa_dense_subset_supported` 的 limit 一致，width = k+1）。
- `src/models/common/text_arch/execution/draft.cpp`
  - `propose_dflash2_pack`（~1523）在 proposal 前计算 `tree16_proposal_allowed`：
    `!capturing && !warm_dry_run() && tree16_enabled() && tree16_scratch_headroom_bytes != 0`，
    然后从 `state.host_ingress` 取 `sampling`（temperature/penalty/mask）、
    `proposal_extents`（`extent+1 == k+1` 全宽）、`active_lanes`、`execution_frontiers`
    （indexed 时 `frontier+width <= 4*S`）。不满足时 `propose_dflash2_pack_one` 的 T16-B
    selector/frame 块完全跳过（`tree16_proposal_allowed` 参数，批次级；任一 lane 不满足整批
    跳过，与 Finish/`decode.cpp` bypass 的批次级判定一致）。
  - 跳过分支、`select_tree16` 失败分支调用 `drafter->invalidate_tree16_frame()`：清掉该 lane
    的 `vf_columns_/vf_rows_`，Finish `tree_frames[row].columns != width` → `facts.plan_fits=false`
    → readiness inactive → chain。修复了 selector 失败时可能读到上一轮旧 frame 的隐患。
  - `propose_batch_impl(..., bool capturing)` / `propose_dflash2_pack(..., bool capturing)` 透传
    body 的 `capturing`（当前 Forward 恒 eager，`forward=nullptr`，为后续捕获预留）。
  - Finish（~2123，在 `if (facts.plan_fits)` 的 per-row D2H 循环之前）新增 host 预门禁：
    `facts.env_on && facts.all_rows_greedy && !any_grammar_masked && facts.plan_fits &&
    gdn_tree_supported && ple_tree_supported && dense_kv_bf16_supported && indexed_tree_supported &&
    tree_headroom != 0` + 每行 `extent+1==width`、active lane 合法 + indexed 时
    `frontier+width <= limit`；通过后才把 `facts.env_on` 保持为 true 并执行 `live_nodes` D2H +
    synchronize（精确 `live_T` 的 subset 检查不变）。长上下文/非 greedy/grammar/无 headroom
    的 eager Finish 轮不再逐行同步。
- `src/ops/dflash2/pack_drafter.h` / `pack_drafter.cu`
  - 新增 `void PackDrafter::invalidate_tree16_frame() noexcept`（仅置绑定 lane 的
    `vf_columns_[seq]=0; vf_rows_[seq]=0;`，无 device 工作）。
- `tests/ops/dflash2/test_tree16_state.cpp`
  - 新增 `test_proposal_gate`：全满足允许；env off/无 headroom/非 greedy/grammar/partial extent/
    `frontier+width > 4*S` 均跳过；indexed 在子集内允许；并验证 `42+13 <= 4*512`、
    `60000+13 > 4*512`。

行为边界：
- 不改变 chain proposal（`select()` 输出、`draft_conf` 裁剪、`fill_columns`）与结果；
  只决定是否运行 tree selector/frame。`NINFER_DF2_TREE16_CAL=0` 时甚至不进入 host 门禁。
- tree-eligible 短轮（greedy、无 grammar、full extent、headroom、`frontier+width<=4*S`、
  streamed marker/all-indexed/storage 支持等）仍与之前一样运行 selector 并在 Finish 走
  tree verify/accept；`decode.cpp` 的 eager Finish bypass 不变。
- Forward 门禁是**保守**的：任一 lane 不满足则整批跳过 selector；Finish 还会做精确
  `live_T` 检查（`tree16_qsa_dense_subset_supported`）与 storage/GDN/PLE 判定，宁可少树不多树。
- `facts.env_on` 在 Finish 被 host 预门禁收窄（原语义：tree env && !capturing && !warm）；
  该值只用于 sync 与 `tree16_round_readiness`，不用于链路径。

## 4. Finish 图 batch limit / seat capacity / 建议

- `dflash2_finish_batch_limit(max_concurrency)`：
  - unset 或空串 → `1`；
  - `"0"` → `max_concurrency`（全部 batch 1..C）；
  - 正整数 N → `min(N, max_concurrency)`；
  - 负数/非数字/带尾字符 → 打一次
    `[graph] NINFER_DFLASH2_FINISH_BATCH_MAX=<v> is invalid; using batch 1` 并返回 1。
- `prepare_graphs` 只为 `batch=1..finish_batch_limit` 创建 Finish profile；每个 batch 尝试
  `spec_verify_device_columns_covered(parameters, (draft_window+1)*batch)`：
  对每个 routed MoE 层（`moe.stream->split_banks()`），
  `need = min(top_k * columns, stream->count())`（若 `NINFER_SPEC_VERIFY_UNION_BOUND` 设置，
  `need = min(need, union_bound, stream->count())`；默认 0=不启用），要求
  `split_resident_capacity(role) >= need` 对 Gate/Up/Down 都成立；否则该 batch 跳过并打
  `[spec-verify] speculative finish batch=<b> verify width=<(draft_window+1)*b> loop_T=<..> exceeds
  the device placement seat capacity; that batch runs eagerly`。
- 因此 C8/d12（columns=(12+1)*b=13b；top_k 视 MoE 而定）：
  - `NINFER_DFLASH2_FINISH_BATCH_MAX=8` 或 `0`：可能只捕获到 seat capacity 允许的较小 batch
    子集；需看 `[spec-finish] ... captured_batches=<n>` 与 `[spec-verify]` 行。
  - 捕获开销：对每个 batch 仍按 6 个 frontier profile 捕获（v1.2.1 起
    `finish_profiles` 全部 `topology_class=0`，`instantiate_graph_family` 只实例化该类第一个
    profile → 每 batch 一个 executable，但 capture 循环跑 6 次）。把 batch limit 提到 8
    意味着最多 48 次 Finish capture（启动时间/图定义内存）；WDDM 下有 graph 驱逐/准入逻辑。
  - 收益未知：live 长请求 batch>1 目前 eager（但修复后不再逐行同步）；captured 图的
    frontier 桶仍是 `{96,511,2047,8191,32767,capacity-1}`，49k–60k 会落在最后桶（262K 包络），
    captured 与 eager 的 attention 包络差异需实测。建议先 A/B 再决定默认；改动点只在
    `dflash2_finish_batch_limit` 默认返回值（或按 C>1 返回 max_concurrency）。
- **建议**：不要在未测前把默认改为全部；先跑 §5 的 A5/A6。

## 5. Lead GPU A/B 矩阵

环境：live-like q4native 262K/C8/rk4v4/`--prefill-chunk 4096`/`--spec dflash2 --draft-tokens 12`，
长 agent 请求（prompt 49k–60k）为主，另加短 greedy（42/32）与 2328-token 边界对照。
一次只变一个变量；记录 accepted/drafted、accepted/round、decode tok/s、prefill tok/s，以及
`[spec-finish]`、`[spec-verify]`、`[tree16]`、`[qsa-tree16]`、`[dflash2-tier0]`、`[mtp-tier0]` 行。

| 编号 | 额外 env（其余默认） | 目的 / 预期 |
|---|---|---|
| A0 | `NINFER_DF2_TREE16_CAL=0` + `NINFER_MTP_TIER0_VOCAB=0` | v1.2.1 等效 DFlash2 路径（全头 A16 + chain）；长请求 accepted/round 与 tok/s 参照 |
| A1 | `NINFER_MTP_TIER0_VOCAB=0` | 只关 tier-0：accepted/drafted 变化 = tier-0 影响；tree 默认仍在（非 eligible 轮已被 host 门禁跳过） |
| A2 | `NINFER_DF2_TREE16_CAL=0` | 关 tree env：对比 A3 量化原 selector+sync 开销是否被移除（本修复后长请求应 ≈A3，差异≈0）；短 greedy tree 轮会变成 chain |
| A3 | 默认（全开） | 本修复后的基线；长请求应比修复前 tok/s 高（少每轮 selector+逐行 sync），accepted 应与修复前相同 |
| A4 | 默认 + `NINFER_MTP_TIER0_LOG=1` | 观察 `[dflash2-tier0] hold set/cleared` 频率；也可 `NINFER_MTP_TIER0_HOLD=0`/`ROWS=248320` 固定对照 |
| A5 | 默认 + `NINFER_DFLASH2_FINISH_BATCH_MAX=8`（或 `0`、`2`、`4`、`8` 逐档） | 看 `[spec-finish] captured_batches`、`[spec-verify]`；C8 batch>1 是否进 captured Finish 图；对比 decode tok/s 与启动 capture 时间 |
| A6 | 默认 + `--no-cuda-graph` | 全 eager（无 captured Finish）：对比 A3 的 C8；区分 `batch_limit=1` 的 captured b=1 收益与 262K 包络影响 |
| A7 | 默认 + `NINFER_DF2_TREE16_CAPTURE=0`（短 greedy 42/32） | 短 greedy tree 轮回到 captured chain（对照 A2/A3 的树常驻） |
| A8 | `NINFER_QSA_STREAMED=0`（需 KV 容量/预算允许；qsa/tier 线负责解释） | 区分 streamed QSA 对长上下文速度/接受的影响 |
| A9 | `--spec mtp --draft-tokens 7`（同 C8/262K，短/长各一） | 用户提到短 non-greedy 16.9 tok/s；MTP 对照确认是否仅 DFlash2 路径问题 |

建议先跑 A0/A1/A2/A3（短 + 长各 3 条），再按结果跑 A5/A6/A8。A2 与 A3 在**本修复后**长请求应
几乎相同（tree env ON 的 host 门禁直接跳过 selector/sync），若仍差很多说明还有未覆盖的
tree 常驻开销（例如短前缀 tree 轮、启动 warm、或 `NINFER_DF2_TREE16_CAL=0` 也改变的其他路径）。

### 日志期望
- 长请求（frontier+width > 4*S，例如 49k–60k）/ 非 greedy / grammar：无 `[tree16]` bypass/verify
  输出，无 `[qsa-tree16]`，`NINFER_SPEC_ROUND_TIMING` 的 Finish 轮：b=1 `graph=1`（captured），
  b>1 `graph=0`（eager，但已无每行 D2H sync）；Forward 不再跑 selector（可用
  `NINFER_DFLASH2_PACK_PROBE`/计时对比 kernel 数或 `NINFER_DFLASH_PHASE_TIMER` 看 proposal 时间）。
- 短 greedy（≤2048）：仍出现一次 `[tree16] CUDA Graph on: tree-eligible DFlash2 round bypasses
  the Finish graph`、`[qsa-tree16] layer=... mode=rk4v4-streamed-dense-equivalent`、
  `stream_commit_kv`/`stream_commit_index_tail`；b=1 tree 轮 `graph=0`。
- `NINFER_DFLASH2_FINISH_BATCH_MAX` 无效值：`[graph] NINFER_DFLASH2_FINISH_BATCH_MAX=... is
  invalid; using batch 1`。

## 6. 验证（本地，无 GPU / 未提交）

- g++ 16.2.0 `-std=c++20 -O2 -Wall -Wextra -I include -I src -I src/ops/dflash2`：
  `tests/ops/dflash2/test_tree16_state.cpp` → `tree16_state_test: OK (1078454 checks: ...)`；
  `test_tree16_verify_frame` 前轮 OK（未改）。
- MSVC 14.52 `/std:c++latest` 项目 flags（`-DNINFER_ARCH_SM89=1 -DNINFER_ENABLE_K8V4=1 ...`）：
  `execution/draft.cpp` exit 0（1,107,144 B obj，含本次门禁与 invalidate 调用）。
- nvcc 13.5（`-std=c++20 -rdc=true -arch=compute_89,sm_89`，项目 include）：
  `src/ops/dflash2/pack_drafter.cu` exit 0（582,580 B obj，含 `invalidate_tree16_frame`）。
- `git diff --check`（本任务 5 个文件）exit 0。
- 未跑：ninja 全构建/链接、GPU A/B、live 262K、MTP/短 non-greedy 实测。

## 7. 残余 / 未决

1. **tier-0 词表前缀 head 对长上下文接受率的影响未实测**（A1/A4 是直接证据）。若 lead 决定
   DFlash2 默认不走 tier-0，可在 `decode.cpp` 的 `tier0_eligible` 加 DFlash2 分支或 controller
   加 DFlash2 策略；也可只在 `draft.cpp` 用 `NINFER_DFLASH2_TIER0=0` 覆盖（本任务未加，避免
   新增未评审开关）。
2. **Finish 图 C8 batch>1 捕获**：默认 1 与 v1.2.1 相同；`NINFER_DFLASH2_FINISH_BATCH_MAX`
   的 seat coverage、capture 成本与 262K 包络收益需 A5/A6 数据再决定是否改默认（改动在
   `graphs.cpp` 的默认/`finish_profiles` 折叠，当前未改）。
3. **streamed QSA / rk4v4 长上下文目标数值/速度**由 qsa-prompt / tier-ssd 覆盖；本任务只确认
   tree-eligible 子集 ≤2048，长上下文仍是 captured chain（本修复不改变）。
4. **tier-0 tuner 会沿阶梯提升 rows**（65536→131072→196608→248256），因此其接受率影响在
   长会话中可能集中在早期；`NINFER_MTP_TIER0_ROWS` 固定值会锁 tuner，A/B 时注意区分。
5. 真正 captured Tree-16（无 D2H accept/commit）仍未实现；本任务只移除不可 tree 轮的 selector/
   sync 开销，不改变 eager Finish bypass 的边界。
