# Tree-16 EV 宽度裁剪 + 自动门禁（task-81，round 11）

日期：2027-01-01。工作树：`H:\repo-current`（未 commit、未跑 GPU）。任务：task-81（lead 指派）。
目标：移植 Strata v0.2.47/v0.2.48 的 Tree-16 成本控制（自动门禁 + EV 宽度裁剪），为 Tree-16
恢复默认 ON 做准备；同时保持当前 round 10 默认（`NINFER_DF2_TREE16_CAL` 未设 = OFF）不变。
写范围：`src/ops/dflash2/dflash2_tree16.h`、`pack_drafter.{h,cu}`（宽度相关）、
`execution/draft.cpp`、`execution/tree16_verify.h`（注释）、`tests/ops/dflash2/**`、本文件。
未触碰 decode.cpp/graphs.cpp/graph_profiles/model_instance（wddm-pin task-80）、
qsa_layer/qsa_stream_runtime、linear_topk/startup、expert_stream/engine_core。

## 1. Strata 参考实现（v0.2.48 `H:\dshworkfiles\audit10\strata-v0248.git`、v0.2.47 本地
`H:\TeleAgentWorks\.temp\strata-official`）

- **EV 选择器** `strata::core::Rtx30SpecSelector`：`engine/include/strata/core/rtx30_q4_draft.hpp:24-320`
  - `choose_tree16_T`（:285-319）：`E_cal[C(T)] = 1 + tree_cal * Σ_{u=1..T-1} reach[u]`，
    `tree_cal = EWMA(tree accepted) / EWMA(last raw reach sum)`（先验 DFlash2 `hit=1.50/raw=2.0`
    → 0.75）；`effective_ms(T) = max(0.5, ms[b][T] - draft_ms_saved) + gdn_pen + miss_pen`，
    `gdn_pen = (T>=4) ? gdn_recover_ms_per_rej * max(0, T-ec) : 0`（默认 GDN 0.06 ms/rejection）；
    `ms[3][kMaxN+1]` 为在线 EWMA，3 个上下文桶（`<3K`、`3K..12K`、`>=12K`，:85-89），
    `observe`（:181-230）做 EWMA、miss-frac/spike 惩罚和单轮 graph/OS stall 剔除；迟滞默认
    `hyst_margin=0.015`（`STRATA_RTX30_Q4_HYST`，:78-81）。
  - `choose_linear_T`（:248-282）同框架的线性版（本轮未接 ninfer 链）。
- **调色板 wrapper** `choose_cal_tree16_T`：v0.2.48 `engine/src/program/generate.cpp:508-556`
  - 只在离散宽度 `{2, 3, 4, 6, 8, 12, 16}` 上比较 `rates[T]=ec/effective_ms(T)`（≥2；避开
    T==1 GEMV vs T>=2 rounding cliff，并减半图捕获/VRAM）；对 `lim=min(cap, plan.T, 16)` 取值；
    `last_T_` 在调色板内且 `best_rate <= rates[last_T_]*(1+hyst)` 时保留上一宽度。
  - 调用点：server `:40367`、CLI `:44766`、每轮 `observe(T, round_ms, accepted, is_tree, miss_frac)`
    `:45063-45067`。
  - 线性前缀规则（CLI `:44760-44780`）：若选中 T 的 plan 是 linear prefix 且 `T-1 <= drafts`，
    不用树验证而改用 chain drafts；否则用树 tokens。
- **自动门禁** `df2_tree16_cal_allowed`：v0.2.48 `generate.cpp:5751-5758`
  ```cpp
  const bool user_df2_tree16_cal_env = (std::getenv("STRATA_DF2_TREE16_CAL") != nullptr);
  const auto df2_tree16_cal_allowed = [&]() -> bool {
      const int req_spec = (o.mtp_max_t > 0 ? std::min(o.mtp_max_t, o.spec) : o.spec);
      return user_df2_tree16_cal_env || (o.draft_conf <= 0.0 && req_spec >= 8);
  };
  ```
  Strata 控制层 Qwen4 默认 `--spec 6 --draft-conf 0.35` → 自动 OFF；显式 env=1 永远可用。
  ninfer 没有 `--draft-conf` CLI，对应输入为 `state.execution.draft_conf`（>0 表示 draft-conf
  裁剪开启）与 `--draft-tokens` k，再加上 tree 只支持 greedy/no-grammar 的既有约束。

## 2. ninfer 实现

### 2.1 自动门禁 (`src/ops/dflash2/dflash2_tree16.h`)
- 新增 `df2_tree16_cal_allowed(bool explicit_env_set, bool draft_conf_positive, int draft_tokens,
  bool greedy_no_grammar)`：`explicit_env_set || (!draft_conf_positive && draft_tokens >= 8 &&
  greedy_no_grammar)`（ninfer 语义：k>=8 而非 req_spec>=8；显式 env 优先）。
- `kTree16CalAutoDefaultOn = false`（round 10/11 默认 OFF；恢复默认 ON 时翻这一处）。
- `df2_tree16_cal_round_enabled(const char* cal_env_value, bool draft_conf_positive,
  int draft_tokens, bool greedy_no_grammar)`：显式 env（存在，含空/falsy）→ 走
  `df2_tree16_cal_value_enabled`（显式 0 永远关、显式 1 永远开）；未设 env → 仅当
  `kTree16CalAutoDefaultOn` 为真且 auto gate 通过才开。
- `df2_tree16_cal_enabled()`（decode.cpp bypass / model_instance scratch / pack_drafter
  `tree16_enabled()` 读取）改为：显式 env → value_enabled；未设 env → `kTree16CalAutoDefaultOn`。
  当前 false → 与 round 10 逐位一致；翻 true 后全局 tree 可用，逐轮由 `df2_tree16_cal_allowed`
  在 draft.cpp 限制。**注意**：decode.cpp 的 bypass 预检与 model_instance scratch 请求在翻默认时
  还需加上 k>=8 / draft_conf<=0 条件（不在 task-81 写范围；见 §5 后续）。
- `draft.cpp` 接线：
  - `propose_dflash2_pack` 开场不再直接调用 `tree16_enabled()`，而是收集本轮 greedy/无 grammar
    等 facts 后用 `df2_tree16_cal_round_enabled(df2_tree16_cal_env_value(),
    state.execution.draft_conf > 0.0F, k, facts.all_rows_greedy && !facts.any_grammar_masked)`
    作为 `facts.env_on`；`tree16_proposal_selector_allowed(facts)` 还需 greedy/无 grammar/full
    extent/`frontier+width<=4*S`/headroom。
  - Finish 的 `Tree16VerifyModelFacts.env_on` 同样用 `df2_tree16_cal_round_enabled(...,
    all_rows_greedy && !any_grammar_masked)` 计算（`!capturing && !warm_dry_run()` 保留）。
  - `propose_dflash2_pack_one` 内层不再重复 `tree16_enabled()` 检查（`tree16_proposal_allowed`
    已含 env/auto 门禁）；`tree16_tail_sink` 也同样只看 `tree16_proposal_allowed` 与 SINK env。
  - 行为：显式 `NINFER_DF2_TREE16_CAL=1` 时与 round 10 相同（k<8、draft_conf>0 仍可由显式 env
    开启；只受既有 greedy/grammar/KV/QSA subset/headroom 等 readiness 约束）；
    `NINFER_DF2_TREE16_CAL=0`/未设 → 仍为 chain（默认不变）。

### 2.2 EV 宽度选择器（纯 host，`dflash2_tree16.h`）
- `df2_tree16_ev_value_enabled(const char*)` / `df2_tree16_ev_enabled()`：
  `NINFER_DF2_TREE16_EV` **默认 off**；unset/空/`0`/`false`/`off`/`no`（词大小写不敏感）→ off，
  其他非空 → on。
- `Tree16EvConfig`（可测/可配置）：
  - `hyst_margin=0.015`（env `NINFER_DF2_TREE16_EV_HYST`）
  - `gdn_recover_ms_per_rej=0.06`（env `..._GDN_MS`）
  - `base_ms=22.0`、`step_ms=1.5`（env `..._BASE_MS`、`..._STEP_MS`）——ninfer 尚无 4090
    `ms[T]` 实测，使用保守线性先验 `base+step*T`（T=2→25ms、T=8→34ms、T=13→41.5ms；覆盖 ninfer
    短轮 ~40–45ms 量级）；不是测量值，可用 env 覆盖。
  - `tree_cal_prior=0.75`（env `..._CAL`；`tree_obs_hit=2.0*prior`、`tree_obs_raw=2.0`）
  - `max_width=8`（env `NINFER_DF2_TREE16_EV_MAXT`，clamp [2,16]）——**保守默认**只在
    `{2,3,4,6,8}` 调色板内选；设 16 恢复完整 `{2,3,4,6,8,12,16}`。
  - 上下文桶沿用 Strata `<3072` / `3072..12287` / `>=12288`（tree eligible 轮 ≤2048 实际都在
    bucket 0；桶逻辑已保留并测试）；bucket 1/2 有 Strata 同式 `ctx_add` 先验偏移。
- `Tree16EvSelector`（纯 host struct，copyable，可逐 lane 实例化）：
  - `ctx_bucket_of`、`set_context(pos)`（换桶清 `last_T_`）、`reset()`、`prior_of`、`tree_cal`、
    `est_ms`、`effective_ms`（`max(0.5, est_ms-draft_ms_saved)+gdn_pen+miss_pen`）、
    `choose_tree16_T(plan, cap, draft_ms_saved)`（调色板、`lim=min(cap, plan.T, 16, max_width)`、
    reach 截断、`rates[t]=ec/effective_ms`、T>=2 保持、迟滞；更新 `last_T_` 与
    `last_tree_raw_acc_`）、`observe(T, round_ms, accepted, is_tree, miss_frac)`（Strata
    EWMA/树校准/spike rejection/单调 re-anchor 的适配版，保留给后续 round_ms 接入）。
  - host 测试覆盖：调色板/cap/max_width、reach 衰减、低 reach→T=2、default max_width=8 封顶、
    EV_MAXT=16 时 T=16、GDN 惩罚（T>=4 生效、T<4 为 0、强惩罚不增大 T）、上下文桶阈值与代价、
    迟滞（0.25 保留 last=6 vs 0 切到 best=4）、observe EWMA（首样本、0.35 alpha、1.6× spike
    剔除、0.12ms 单调 floor）、`is_linear_prefix`；另有环境开关/自动门禁断言。
- `draft.cpp` 接线：
  - 匿名 namespace 中 `tree16_ev_selector(int lane)`：per-lane 静态
    `std::array<Tree16EvSelector, PackDrafter::kMaxSequences>`，首次调用读取
    `df2_tree16_ev_config_from_env()` 初始化（一次）。
  - `propose_dflash2_pack_one` 新增 `int tree16_row`（由 `propose_dflash2_pack` 的 row 传入）：
    - selector 仍按完整预算 `tree16_selector_nodes = min(16, real_columns+1)` 调
      `select_tree16(..., tree16_log_z_tail_ptr)`（task-78 tail sink 透传保持；默认 SINK off）。
    - 当 `NINFER_DF2_TREE16_EV=1`：`read_tree16_plan(host_plan, stream, error)`（一次 D2H+sync；
      计划尚不可得时失败告警一次并回退满宽）→ `TreePlan16` →
      `ev.set_context(host_ingress.execution_frontiers[row])` →
      `ev_nodes = ev.choose_tree16_T(plan, tree16_selector_nodes, 0.0)`。
      - `ev_nodes<2 || plan.is_linear_prefix(ev_nodes)` → 按 Strata 线性前缀规则回退**链**：
        `invalidate_tree16_frame()`（本轮的链 drafts/verify 走 chain；Finish 仍按 decode.cpp
        现有 tree bypass 走 eager chain）。
      - 否则 `build_tree16_verify_frame(..., max_columns = k+1, ..., node_limit = ev_nodes)`：
        verify 矩形宽度仍是 `width=k+1`（Finish readiness 的 `frame.columns==width` 契约不变），
        只把前 `ev_nodes=T` 个 plan 节点物化为 live，`[T,width)` 由 kernel 填 inert tail（
        valid_nodes=T）；accept 路径最多 `T-1` 个 draft（≤extent=k，合法）。
    - `NINFER_DF2_TREE16_EV` off（默认）：`tree16_verify_nodes = tree16_selector_nodes`，
      用 `node_limit=tree16_verify_nodes` 构帧——与 task-78/round 10 的满宽行为逐位一致
      （当 k≤14 时 `tree16_selector_nodes == k+1 == width`）。
    - PROBE 行仍在末尾追加 `ev=<chosen T> chain=<0/1>`（旧前缀 `[tree16] rows=.. budget=..
      T=.. anchor=.. spine=.. first=...` 保持不变，解析兼容）。
- `pack_drafter.h/.cu`：`build_tree16_verify_frame` 末尾新增可选 `int node_limit = 0`
  （0 = 旧的全 plan；>0 时 `slots=min(node_limit, tree_nodes_, columns)`，其余 padding/inert
  tail 由 kernel 完成）；`select_tree16` 的 `max_nodes` 参数（现有）即 EV 的 cap，无需再改；
  task-78 的 `log_z_tail` 形参保持。
- `tree16_verify.h`：更新树验证策略注释（EV 宽度已可用，矩形仍 `width` 列，`plan_fits` 不变）；
  无逻辑改动。

## 3. 默认与开关（当前状态）

| 开关 | 默认 | 语义 |
|---|---|---|
| `NINFER_DF2_TREE16_CAL` (alias `STRATA_DF2_TREE16_CAL`) | **未设 = OFF**（round 10/11） | 显式 truthy 开；显式 falsy（0/false/no…）关；round 10 默认保持。`kTree16CalAutoDefaultOn=false` 是可翻转的默认开关 |
| `NINFER_DF2_TREE16_EV` | **OFF** | 置 1 在 CAL 开启时启用 EV 宽度裁剪；EV 是 tree ON 的修饰项（CAL 未设/0 时不改变行为） |
| `NINFER_DF2_TREE16_EV_MAXT` | **8** | EV 调色板封顶（保守 `{2,3,4,6,8}`）；16 恢复 `{2,3,4,6,8,12,16}` |
| `NINFER_DF2_TREE16_EV_HYST / _GDN_MS / _BASE_MS / _STEP_MS / _CAL` | 0.015 / 0.06 / 22 / 1.5 / 0.75 | EV 成本/迟滞/校准先验（见 §2.2）；A/B 可调 |
| `NINFER_DF2_TREE16_SINK` | **OFF**（task-78） | log_z_tail 透传（round 10 GPU A/B 无收益，保持 off） |
| `NINFER_DF2_TREE16_PROBE` | off | 打印 `[tree16] ... ev=<T> chain=<0/1>`（同步诊断） |

## 4. 构建/测试（本地，无 GPU）

- 新增 `tests/ops/dflash2/test_tree16_ev_width.cpp`（见 §2.2），注册 `ninfer_tree16_ev_width_test`
  于 `tests/ops/dflash2/tests.cmake`。
- g++ 16.2 `-std=c++20 -O2 -Wall -Wextra -I src -I src/ops/dflash2`：
  `test_tree16_ev_width` **OK**；`test_tree16_state` OK（1,078,454 checks）；
  `test_tree16_verify_frame` OK；`test_tree16_plan` OK；`test_tree16_tail_sink` OK。
- MSVC 14.52 项目 flags：`execution/draft.cpp` exit 0（**1,142,094 B** obj）。
- nvcc 13.5 `-std=c++20 -rdc=true -arch=compute_89,sm_89`：`pack_drafter.cu` exit 0
  （**582,645 B** obj）。
- `ninja -C build-win`（vcvars64 环境）：目标 `pack_drafter.cu.obj`、`draft.cpp.obj`、
  `ninfer_tree16_ev_width_test`、`ninfer-serve.exe` 全部 **exit 0**；
  `build-win/apps/ninfer-serve.exe` mtime **2027-01-01 10:48:44**、475,390,464 B；
  构建产物测试 `build-win/tests/ninfer_tree16_ev_width_test.exe` 运行 OK。
- 未跑 GPU / serve 启动（GPU 由 lead 独占）。

## 5. GPU A/B（lead 跑）

统一 launch 参数（与 task-72/round 10 相同）：262K/C8/rk4v4/`--prefill-chunk 4096`/
`--spec dflash2 --draft-tokens 12`/controller auto，fresh serve，clean `NINFER_*`；短 greedy
42/128（Fibonacci prompt，temperature 0，max_tokens 128），另 7K/64K（doc prompt，48 tokens）。
每臂记录 accepted/drafted%、accepted/round、decode tok/s、生成文本/hash、`[tree16]` 行、错误日志。

```powershell
# A. chain 基线（tree OFF）——期望 accept ~29.7%、decode ~125 tok/s
$env:NINFER_DF2_TREE16_CAL = "0"
# B. tree ON 满宽对照（EV off，round 10 现状）——期望 accept ~24.7%、decode ~92 tok/s
$env:NINFER_DF2_TREE16_CAL = "1"; Remove-Item Env:NINFER_DF2_TREE16_EV -ErrorAction SilentlyContinue
# C. tree ON + EV（默认 max_width=8）——主实验臂
$env:NINFER_DF2_TREE16_CAL = "1"; $env:NINFER_DF2_TREE16_EV = "1"; $env:NINFER_DF2_TREE16_PROBE = "1"
# D. EV 可调臂（若 C 效果不够；逐项试）
$env:NINFER_DF2_TREE16_EV_MAXT = "16"      # 全调色板 {2,3,4,6,8,12,16}
$env:NINFER_DF2_TREE16_EV_STEP_MS = "2.5"  # 更陡的每节点代价→更小 T（试 2.0/2.5/3.0）
$env:NINFER_DF2_TREE16_EV_CAL = "0.5"      # 更低树校准先验→更小 T（试 0.5/0.35）
$env:NINFER_DF2_TREE16_EV_BASE_MS = "18"   # 更低固定成本→更小 T（反之更大 T）
# E. 负向/边界：CAL 未设（应 chain 默认不变）、CAL=1 + EV=1 + MAXT=2（应 ev=2/chain 规则）、
#    CAL=1 + 非 greedy/grammar（tree 不生效）、CAL=0 + EV=1（仍 chain）
```
- **C 臂期望**：`[tree16] ... ev=T chain=0/1`；若大量 `ev<12 chain=0`，验证矩形仍 13 列但只有
  T 个 live 节点（树 attention/GDN/PLE/accept 只处理 T），短轮 accept 应从 24.7% **向链 29.7%
  靠近**（线性前缀轮 `chain=1` 直接走链 drafts，accept 接近链；分支轮树只验前 T 个高 reach 节点，
  减少把预算花在低 reach 分支/长尾 draft 上）；decode 应从 92.3 **向 125 靠近**（树验证/树
  attention/accept 的节点数减少；eager Finish 结构性开销仍在，见 §6）。
- 若 C 的 accept 下降/无改善：看 PROBE 的 `ev`、`chain`。若 `ev=8 chain=0` 为主且 accept 降，
  说明“缩小 T 只减少树节点、但 accepted/drafted 分母仍按 extent=12”不是好方向；优先试
  `EV_MAXT=16`/`EV_STEP_MS` 更大/`EV_CAL` 更低以让 EV 选更小 T 或更多线性回退；若仍不如 B，
  保持 Tree-16 默认 OFF。
- **7K/64K**：A/B/C/D 应完全一致（frontier+width>4*S=2048 → 无 tree 轮；`[tree16]`/`[qsa-tree16]`
  0 行；EV 不进入 selector 路径）；若不同需排查 env 泄漏。
- **质量/正确性**：短 greedy 生成文本允许与 chain 有 near-tie 差异，但需无重复/退化；
  `[tree16] EV width plan read failed` / `selector failed` / `frame build failed` 0 次；
  无 CUDA error / logic_error；accept 与 decode 同向改善才算 EV 成功。

### 恢复 Tree-16 默认 ON 的验收标准（建议）
1. **短 greedy 42/128（d12）**：EV 开启时 accept ≥ 链基线 −2pp（目标 ≥28%，当前 tree 24.7% vs
   链 29.7%），decode ≥ 链基线的 90%（目标 ≥110 tok/s，当前 tree 92.3 vs 链 125.2）；或至少
   相比满宽 tree（B 臂）有明确方向改善且无接受率/质量退化。
2. **7K/64K（及所有 >2048 前缀）**：accept、decode、输出与 round 10 一致（无 tree 轮）。
3. **长 agent 真实流量**：现 12–17%（d12）不被 EV/tree 改变；如同时换 `--draft-tokens 7/8`
   属另一杠杆（round 10 GPU：d7 64k accept 20.9%/decode 65.1）。
4. 无 `[tree16]` 错误/CUDA/logic_error；`NINFER_DF2_TREE16_SINK` 保持默认 off。
5. 满足上述后：把 `dflash2_tree16.h` 的 `kTree16CalAutoDefaultOn` 翻为 `true`（自动门禁开始生效：
   仅 k>=8、draft_conf<=0、greedy/无 grammar 自动开；显式 env 仍优先），并**同步**修改
   `decode.cpp` tree bypass 预检与 `model_instance.cpp` 的 tree scratch 请求，使它们对 unset env
   采用相同 auto gate（否则 decode 会为被 draft.cpp 拒绝的 k<8/draft_conf>0 轮仍 bypass eager、
   scratch 可能不被请求）；这两处属 wddm-pin/task-80 范围，不在 task-81 写范围，需 lead 协调。
6. 若 EV 无法把短 greedy 拉回验收阈值：保持 `kTree16CalAutoDefaultOn=false`、CAL 默认 OFF，
   继续以显式 `NINFER_DF2_TREE16_CAL=1` 供实验；默认恢复等待捕获化（task-82）等后续。

## 6. 残余 / 注意

1. **EV 读取 plan 的额外同步**：`NINFER_DF2_TREE16_EV=1` 每行 Forward 调用
   `read_tree16_plan`（5×64B D2H + 1 次 `cudaStreamSynchronize`）来取 reach。这会把 selector/
   frame 的 GPU 工作同步到 host，可能抵消部分宽度收益；A/B 需看 decode tok/s。后续可改设备侧
   选择或只回读 `reach`（16 floats）+ 异步/在 Finish 预检前合并，或把选择挪到 selector kernel
   直接写 `vf` 宽度（需 pack_drafter/kernel 配合）。
2. **Verify 矩形仍为 `width=k+1`**：非树 kernel（target forward、masked dense 公共部分）仍按
   13 列计算；EV 只裁剪树 plan/树 attention/GDN/PLE/accept 路径与 accept 上限。真正的按 T 捕
   获图/按 T 验证窗口需 task-82 捕获化（decode.cpp 不在本任务范围）。
3. **`observe()` 未在 draft.cpp 调用**：round 耗时由 decode.cpp 拥有（task-80 范围），当前 EV
   使用配置先验成本表（`base/step/...` env）；`Tree16EvSelector::observe` 及 EWMA/树校准已实现
   并由 host 测试覆盖，待 decode 暴露 round_ms/accepted 后接入（届时 `NINFER_DF2_TREE16_EV_*`
   先验会被在线 ms[T] 覆盖）。
4. **线性前缀回退仍走 eager Finish**：EV 选线性前缀时 draft.cpp invalidate frame → Finish
   chain，但 decode.cpp 的 `tree16_eager_round` 预检仍按 CAL/headroom/readiness（不含 EV 的
   per-round 决策）置 true，导致该轮是 eager chain 而非 captured Finish（decode 可能仅部分接近
   125）；要完全恢复需 decode.cpp 在预检中读 EV 结果/共享标志——不在 task-81 写范围。
5. **4090 先验未实测**：`base_ms=22/step_ms=1.5/cal=0.75` 仅保守估计；A/B 应以实测调
   `NINFER_DF2_TREE16_EV_*`，或等 `observe` 接入后用在线 ms[T]。
6. **自动门禁在 decode/model_instance 的同步**：默认翻 ON 时必须同步更新（§5 第 5 条）；当前
   `kTree16CalAutoDefaultOn=false`，decode 仍读 `df2_tree16_cal_enabled()`（未设 env → false），
   所以今天行为与 round 10 一致。
7. **EV 与 tail_sink 独立**：`NINFER_DF2_TREE16_SINK` 仍默认 off（round 10 A/B 无收益）；
   EV A/B 不必开 SINK；如开 SINK 需 `linear_topk` log_z_tail 路径（task-78/79 已接）。
