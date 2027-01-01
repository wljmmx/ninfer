# Round 15 — EV observe 首样本偏置修复 + OBSERVE 开关 + read_tree16_plan pinned staging（task-90）

工作树：`H:\TeleAgentWorks\perf-regress`（HEAD `4f27316ee` 起；与 round 14 已提交的 trim/GDN/QSA 改动
同树；未 commit、未跑 GPU、未做 MSVC 构建——lead 负责同步到 `H:\repo-current` 构建并跑 GPU A/B）。
写范围：`src/ops/dflash2/dflash2_tree16.h`、`src/ops/dflash2/pack_drafter.{h,cu}`、
`src/models/common/text_arch/execution/draft.cpp`、`tests/ops/dflash2/test_tree16_ev_width.cpp`、
`tests/ops/dflash2/test_tree16_trim.cpp`（仅回归）、本文件；`pack_drafter.h` 未改；
`decode.cpp`/`tree16_state.h` 无需改动（见下）。

默认值不变：CAL/EV/TRIM/SINK 仍默认 off，`kTree16CalAutoDefaultOn=false`。
**新增**：`NINFER_DF2_TREE16_EV_OBSERVE` 默认 **on**（未设/空 = on；显式 `0`/`false`/`off`/`no` 关闭）。

## 1. `NINFER_DF2_TREE16_EV_OBSERVE`（默认 on）

- `dflash2_tree16.h`：
  - `df2_tree16_ev_observe_value_enabled(const char* value)`：`nullptr`/空 → `true`；否则复用
    `df2_tree16_ev_value_enabled`（`0`/`0*`/`false`/`off`/`no`（大小写不敏感）→ false；`1`/`on`/`true`
    等 → true）。
  - `df2_tree16_ev_observe_enabled()`：进程内 static 缓存 `std::getenv("NINFER_DF2_TREE16_EV_OBSERVE")`。
  - `Tree16EvFeedback::observe_round(lane, selector, accepted, round_ms, observe_enabled = true)`：
    `observe_enabled=false` 时仍消费并清空该 lane 的 pending 槽，但不调用 `selector.observe()`，
    返回 false（不更新 ms[T]、不更新 accept/miss EWMA、不改 last_T_）。
- `draft.cpp` 的导出 `tree16_ev_observe_round(lane, accepted, round_ms)`：
  - 仍由 `decode.cpp` 每轮/每行调用（`tree16_ev_round_begin` / `tree16_ev_note_tree_round` 不变，
    `decode.cpp` 无改动）；EV off 时直接 no-op；EV on 时读取 `df2_tree16_ev_observe_enabled()` 传给
    `observe_round`。
  - `NINFER_DF2_TREE16_PROBE=1` 时：正常观察到写
    `[tree16] observe lane=.. T=.. ms=.. accepted=.. cal=.. msT=.. n=..`（新增尾部 `msT/n` 便于识别
    warm-up：首样本 `n=0` 且 `msT` 保持先验）；OBSERVE 关闭且有 pending 时写
    `[tree16] observe lane=.. T=.. ms=.. accepted=.. skipped=1`。
- 关闭后选择完全由静态成本表驱动：`ms[ctx][T]` 保持 `prior_of(T, ctx)`、`tree_cal()` 保持
  `cfg.tree_cal_prior`（0.75）、`miss_cost_per_row_ms_=0`；`choose_tree16_T` 仅依赖 plan reach、cap、
  context bucket、`max_width`、`hyst_margin` 与 `last_T_` 滞后状态。给定 plan 序列 T 是确定性的
  （同一 lane 的 selector 状态相同则输出相同；不同 lane 的 selector 也因初始先验相同而从同一状态
  出发）。用于数值门禁/可复现性 A/B；不改变默认（observe on）行为。

## 2. 首样本/冷启动偏置修复（默认 observe on 时生效）

问题（round 14 日志）：observe 用整轮 host wall ms，首个 tree 轮可能被冷启动/首次调度/资源准备
放大（T=8 首个样本 122–148 ms，后续 ~37 ms；T=4 首样本 ~32 ms，后续 ~29 ms），且旧逻辑第一条
低于 `ms[T-1]+12` 过滤阈值的样本会直接作为 `ms[T]` 初值/EWMA 锚点，抬高 `ms[8]`，使 EV 偏向
T=4，也造成 timing 驱动的 T 序列在不同运行间抖动、greedy 输出偶发不同。

修复（`dflash2_tree16.h` `Tree16EvSelector`）：
- 新增 `int warm[kCtxBuckets][kMaxN + 1]`，`reset()` 清零。
- `observe(T, round_ms, accepted, is_tree, miss_frac)`：
  1. 入口校验不变（`T∈[1,16]`、`0.1 < round_ms ≤ 1000`）；`last_T_ = T`。
  2. accept 校准 EWMA（`tree_obs_hit_/tree_obs_raw_`，`is_tree && last_tree_raw_acc_>0.05`）与
     miss_frac EWMA 在 warm-up 判断**之前**执行 → 首样本仍更新 accept EWMA（保持 Strata 语义）。
  3. **warm-up**：若 `obs[b][T] == 0 && warm[b][T] == 0`：`warm[b][T]=1; return;` —— 该 (bucket,T)
     的**第一条** ms 样本不更新 `ms[T]`（保持先验/静态成本），不计入 `obs`。
  4. 后续样本（`obs==0 && warm==1` 为锚点；`obs>=1` 为常规）：沿用原有规则 ——
     `obs>=1 && round_ms > 1.60*ms[T]` 尖峰拒绝；`obs==0 && T>=2 && round_ms > ms[T-1]+12` 锚点
     跳变过滤；`ms[T] = (obs==0) ? round_ms : ((1-alpha)*ms[T] + alpha*round_ms)`，
     `alpha = obs<4 ? 0.35 : 0.12`；`++obs`；未观测宽度 re-anchor（先验 + 已观测平均偏移）与
     `ms[u] >= ms[u-1] + 0.12` 单调 floor 完全不变。
- 效果（合成序列，host 测试）：
  - T=8：首样本 148 ms → `ms[8]` 保持先验（bucket0 = 22 + 8*1.5 = 34），`obs=0/warm=1`；
    第二样本 37 ms → 锚点 `ms[8]=37`（obs=1）；第三样本 39 ms → `0.65*37+0.35*39 = 37.7`；
    之后 100 ms 尖峰仍被 1.6× 过滤拒绝。T=4：首样本 32 ms 不改 ms[4]，第二样本 29 ms 锚定
    `ms[4]=29`。bucket1（>=3K）的 T=8 也有独立 warm-up（首样本 150 ms 保持先验，第二样本 38 ms
    锚定 38）。
  - warm-up 样本不改变静态选宽结果（decay plan 选 T=4，测试验证 warm-up 后仍 T=4）。
  - `obs` 语义：只统计真正写入 ms 的样本；`warm` 标记首样本已见。
- 选宽策略未改：palette、`max_width` 默认 8、`hyst_margin`、GDN penalty、`tree_cal_prior`、
  `choose_tree16_T` 公式与 `last_T_` 滞后逻辑全部保持。

## 3. `read_tree16_plan` D2H + sync

原实现（`pack_drafter.cu`）：每次读 5 路 `cudaMemcpyAsync`（tok/parent/depth/anc_mask/reach，≤16 元素
各 64 B）到栈上 pageable `Tree16HostPlan`，再 `cudaStreamSynchronize(stream)`。在 WDDM 下 async D2H
到 pageable 内存可能逐路同步/由驱动分页 staging，且 5 次小拷贝的延迟叠加在唯一一次 sync 之前。

改动（本 task）：
- `PackDrafter::Impl` 新增持久 pinned staging：`mutable Tree16HostPlan* tree_plan_host_`，首次
  `read_tree16_plan` 时 `cudaHostAlloc(&raw, sizeof(Tree16HostPlan), cudaHostAllocDefault)` +
  placement-new 构造（`#include <new>`）；析构函数用 `cudaFreeHost` 释放（不混用 `cudaFree`）。
- `read_tree16_plan`：清空 staging 后 5 路 `cudaMemcpyAsync` 写入 pinned 数组，仍只做**一次**
  `cudaStreamSynchronize`；成功后按值拷贝到 `out`（`Tree16HostPlan` 是普通值类型，不保留设备指针）。
  校验逻辑与错误路径不变（任一 copy 或 sync 失败 → 返回 false，不输出旧 plan）；若 pinned 分配失败，
  回退到栈上 pageable 临时量（正确性不依赖优化成功）。
- 避免无 EV 需求时读取：`draft.cpp` 只在 `df2_tree16_ev_enabled()` 时于 `propose_dflash2_pack_one`
  中调用 `read_tree16_plan`；EV off 时除 `NINFER_DF2_TREE16_PROBE=1`（诊断，且只在 PROBE 需要展示
  plan 且本行尚未读取时读一次）外不读。`NINFER_DF2_TREE16_TRIM` 本身不增加读取。
- **保留一次 sync 的分析**：EV 的 `choose_tree16_T` 是 host 决策（输入 plan.T/reach/parent 需先从
  device 归一化），`build_tree16_verify_frame` 的 `max_columns/node_limit` 必须由 host 在
  `select_tree16` 之后、Finish 之前给出；因此 EV 开启时每行 Forward 的 plan 回传 + host 同步在当前
  架构下不可省（不能读旧 plan：每行 selector 在 bind/select 后才写 plan，且 trim 轮 frame.columns 必须
  对应本轮 T）。**batch > 1** 时 `propose_dflash2_pack` 逐行 bind→select→build frame，因此每行一次
  sync（总共 batch 次）。本轮已把 pageable 5 路 D2H 换成 pinned staging（降低 WDDM 下每路拷贝阻塞、
  保留单次 sync）；若后续要进一步去掉/合并 sync，需要设备侧 EV 决策（在 device 上按 reach 选 T 并
  直接写 frame columns/valid_nodes）或在 Forward 中先批量 select 所有行再一次回读（需重排 Forward
  逐行 head/select 流程，风险较大）。`NINFER_DF2_TREE16_PROBE=1` 的诊断读不影响默认路径（默认
  PROBE off）。host 可测回归：`test_tree16_ev_width`（选择/observe）与 `test_tree16_trim`（trim
  gate/frame/accept）不调用 CUDA；`read_tree16_plan` 本身需 GPU/drafter，pin 化仅为 host 端 staging
  变化，语义（值、错误路径、单次 sync）保持，需 lead 构建后在 GPU A/B 中验证 EV+PROBE 日志。

## 4. 测试

- `tests/ops/dflash2/test_tree16_ev_width.cpp`（更新/新增）：
  - `test_ev_env_parsing`：新增 `df2_tree16_ev_observe_value_enabled` 全表（未设/空 on；1/on/true on；
    0/false/off/OFF/no off）。
  - `test_width_choice` 的 Online observe 段按新语义更新：首样本 40 ms 只 warm-up（ms[8] 保持先验
    34、obs=0/warm=1、tree_cal 仍随 accepted 变化）；第二样本 40 ms 锚定 ms[8]=40、obs=1；100 ms 尖峰
    拒绝；38 ms → alpha 0.35 → 39.3；未观测宽度 re-anchor/floor 断言保留。
  - `test_observe_feedback`：chain lane no-op；首轮 36 ms warm-up（ms[4] 保持 28、obs=0、accept EWMA
    更新）；第二轮 36 ms 锚定 ms[4]=36、obs=1；一次 pending 只消费一次/begin_round 清空；cheap T=2
    合成序列改为两轮（首轮 warm-up ms[2] 保持 25、选宽仍 T=4；第二轮锚定 ms[2]=10 → 选宽 4→3）。
  - 新增 `test_ev_observe_switch_and_bias`：`observe_enabled=false` 连续 8 轮消费 pending 但
    ms/tree_obs_hit_/tree_obs_raw_/last_T_/obs/warm 全部不变、重复 choose 保持 T=4、两个 fresh
    selector 状态一致（静态确定性）；冷启动序列（T=8 148→37→39→100、T=4 32→29、bucket1 T=8
    150→38）；warm-up 不改变静态选宽。
- `tests/ops/dflash2/test_tree16_trim.cpp`：回归（trim env/W=T 规则/frame gate/frame 几何/accept
  边界），未改期望。
- g++ 13.3 host（`-std=c++20 -O2 -Wall -Wextra -I src -I src/ops/dflash2 -I include -I <CUDA include>`）：
  - `test_tree16_ev_width`: **OK**（EV palette/width, GDN/context/hysteresis, observe EWMA,
    observe warm-up/OBSERVE switch, feedback routing, auto gate and default-off switch）。
  - `test_tree16_trim`: **OK**（trim env, W=T rect rule, frame-columns gate, trimmed frame geometry,
    accept boundaries）。
  - 回归：`test_tree16_state` OK（1,078,454 checks）、`test_tree16_verify_frame` OK。
  - `git diff --check` clean（仅 LF/CRLF 提示）。
- **未做** MSVC/nvcc 构建、`ninfer-serve.exe` 链接、GPU 运行（lead 负责）。需要同步并重编：
  `src/ops/dflash2/dflash2_tree16.h`（header，注意所有包含它的 TU）、`src/ops/dflash2/pack_drafter.cu`、
  `src/models/common/text_arch/execution/draft.cpp`、`tests/ops/dflash2/test_tree16_ev_width.cpp`；
  目标：`pack_drafter.cu.obj`（pinned staging 新代码）、`draft.cpp.obj`、`ninfer_tree16_ev_width_test`、
  `ninfer-serve.exe`。`decode.cpp`/`pack_drafter.h` 无改动。

## 5. GPU A/B 建议（lead）

环境同 round 13/14（262K/C8/rk4v4 或 1-state ArenaCovered，`--prefill-chunk 4096`，
`--spec dflash2 --draft-tokens 12/7`，fresh serve，clean `NINFER_*`；短 greedy 42/128 + 7K/64K）。

- **A 数值/复现性门禁（OBSERVE=0）**：`NINFER_DF2_TREE16_CAL=1 NINFER_DF2_TREE16_EV=1
  NINFER_DF2_TREE16_EV_OBSERVE=0 NINFER_DF2_TREE16_PROBE=1`（可加 `NINFER_DF2_TREE16_TRIM=1`）→
  PROBE `observe ... skipped=1`（每 tree 轮一条）；EV 仅静态成本选 T，同一 prompt/参数多次运行
  应得到**完全相同的 T 序列与 greedy 输出**；`msT` 恒为先验、`n=0`。用于 trim/observe 数值门禁。
- **B 默认 observe on（新 warm-up）**：`CAL=1 EV=1 [TRIM=1] PROBE=1` → 首条 T=8 observe 可能打印
  `ms=122–148` 但 `n=0` 且 `msT≈34`（未计入）；第二条 T=8 `ms≈37` 后 `n=1 msT≈37`；之后 `n` 递增、
  `msT` 随 EWMA；`tree_cal` 随 accepted 调整。期望 EV 不再因冷启动偏向 T=4，T 选宽更稳定（d12/d7
  短 greedy 吞吐/accept 相对 round 14 的 EV 臂改善或持平），7K/64K 不变（无 tree 轮）。
- **C 与 round 14 对比**：`CAL=1 EV=1 TRIM=1` 默认 observe on 的 d12/d7 数值；以及
  `EV_OBSERVE=0`（静态 T）作为确定性/无 timing 驱动基线；比较输出一致性（同 seed greedy）与
  accept 率、吞吐。检查 `read_tree16_plan` pinned staging 无错误（EV on 的 Forward 正常建 frame，
  无 "read plan failed"/"selector failed" 日志；EV+PROBE 正常打印 trim=W）。
- **负向**：CAL/EV off 时 TRIM/OBSERVE 任意均链；EV=1 但 CAL 未设/OBSERVE 默认 on 不影响 EV off；
  TRIM=1 EV=0（满宽树无 trim）；非 greedy/grammar（链）。
- 若 OBSERVE=0 下数值/输出与 B 的差异符合预期（仅 T 序列不同），说明 timing 驱动已隔离；若仍偶发
  输出差异，优先用 OBSERVE=0 复现门禁定位其他非确定性源。

## 6. 残余/后续

- 每行 Forward 仍有一次 `read_tree16_plan` 同步（EV on；已 pinned staging + 单次 sync）；batch>1
  每行一次；完全去除需设备侧 EV 决策或 Forward 批量回读重排（后续任务）。
- OBSERVE=0 时 EV 仅静态成本 → T 对 plan/context 确定，但 `NINFER_DF2_TREE16_TRIM` 仍会在
  batch==1 裁剪（静态 T 仍可变于不同 plan/上下文），符合预期。
- `Tree16EvFeedback` 的 pending 在 OBSERVE=0 时仍每轮 note/consume（host-only 开销可忽略）。
- 未跑 GPU；数值/吞吐/输出一致性由 lead A/B 验证。默认 CAL/EV/TRIM/SINK off 不变，仅 EV_OBSERVE
  默认 on（在 EV 开启时生效）。
