# Tree-16 selector log_z_tail 接线 + Finish 同步合并（task-78，round 10）

日期：2027-01-01。工作树：`H:\repo-current`（未 commit、未跑 GPU）。任务：task-78（lead 指派）；
线性头 producer 由 qsa-prompt task-79 并行实现（`include/ninfer/ops/linear_topk.h`、
`src/ops/linear_topk/**`、`planning/startup.cpp`；本任务未触碰这些文件）。
基线：round 9 之后（Tree-16 默认 ON；短 greedy 42/128 accept 24.7% vs 链 29.7%，accepted/round
3.21 vs 3.86）。

## 1. 背景与接口

qsa-prompt task-73 只读结论：`PackDrafter::select_tree16` 调 `df2_select_tree16_calibrated(...,
/*log_z_tail=*/nullptr)`，selector 走 `pit = 1.0f`，把每行 top-16 概率重新归一化为 1
（`p_in_top=1`）；上游 Strata 默认 `tail_sink=true`，会先算全词表 excluded-tail log partition
并按 `P(top-16) = Z_top / (Z_top + exp(log_z_tail))` 缩放。缺少 tail 时，深度≥2 的真子节点落在
top-16 外时被当成满质量，selector 可把树预算花在 target 不会走的分支、主脊变短，方向与实测
Tree ON accepted/round 3.21 vs 链 3.86 一致。**仅影响 ≤2048 的 tree-eligible 短轮；64k 长 prompt
0 个 `[qsa-tree16]`，不受影响。**

### 1.1 Producer（qsa-prompt task-79，已落盘头文件）
`include/ninfer/ops/linear_topk.h` 两个 overload 末尾追加 `Tensor* log_z_tail = nullptr`：
```cpp
void linear_topk(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                 Tensor& candidate_ids, Tensor& candidate_scores, WorkspaceArena& workspace,
                 cudaStream_t stream, Tensor* log_z_tail = nullptr);
void linear_topk(const Tensor& hidden, const Weight& head, const Tensor& row_to_global_ids,
                 Tensor& candidate_ids, Tensor& candidate_scores, WorkspaceArena& workspace,
                 cudaStream_t stream, Tensor* log_z_tail = nullptr);
```
契约：`log_z_tail` 为 FP32 contiguous `[U]`（与 `candidate_scores` 同列序），同一批原始 logits /
valid 行集上的 excluded-tail log partition；`nullptr` 时行为逐位不变。
`linear_topk_workspace_capacity_bytes(..., bool with_log_z_tail = false)` 的 planner 由
qsa-prompt 在 `startup.cpp` 负责；本任务不调用该函数。

### 1.2 Consumer（本任务）
- `src/ops/dflash2/pack_drafter.h/.cu`：
  `PackDrafter::select_tree16` 末尾追加 `const float* log_z_tail = nullptr`，内部透传
  `kernels::df2_select_tree16_calibrated(..., cb_q4, log_z_tail)`（kernel 已有非空分支：内部按
  `z_top/(z_top+exp(lzt))` 缩放，无需外部传 row_alpha）。默认 `nullptr` → 旧调用完全不变。
  新增 host-inline 开关解析：
  `tree16_tail_sink_value_enabled(const char*)` / `tree16_tail_sink_env_enabled()`（在
  `pack_drafter.h`，便于无 GPU host 测试）。
- `src/models/common/text_arch/execution/draft.cpp`：
  - 新增常量 `tree16_tail_sink = tree16_proposal_allowed && tree16_enabled() &&
    tree16_tail_sink_env_enabled() && real_columns in [1, kTree16MaxRows]`（只在树可能生效的
    轮/列宽分配）；A16 `linear_topk` 路径分配 `Tensor tree16_log_z_tail = work.alloc(FP32,
    {real_columns})`，把 `&tree16_log_z_tail` 传给 `linear_topk(..., stream, &log_z_tail)`，并把
    `data()` 作为 `select_tree16` 最后一个实参（`row_major_inputs=false` 时列序一致，无需转置）。
  - 未启用（默认）时传 `nullptr`，不分配额外 tensor，selector 走旧 `p_in_top=1` 路径。
  - **reference/tier0 路径（`NINFER_DFLASH2_PACK_HEAD=linear` / tier0）本轮留空**：该路径先
    `project()` 物化 logits 再 `df2_topk`，未移植 `df2_logits_tail_sink`；`log_z_tail` 仍为
    nullptr（旧行为）。本 artifact head k=2048 使 tier0 前缀不可建（启动
    `[mtp-tier0] disabled ... k=2048`），默认 A16 路径覆盖全部生产路径；`PACK_HEAD=linear`
    仅 ≤8 列的 A/B 臂。后续如需覆盖该臂，可把 upstream `df2_logits_tail_sink`（1-stage）
    移植到 `pack_drafter` 并在 reference 分支调用。
  - env：`NINFER_DF2_TREE16_SINK` **默认 0（off）** —— unset/空/`0`/`false`/`off`/`no`
    （词大小写不敏感）为 off，其他非空值（`1`/`true`/`on`/`yes`）为 on。默认 off 保证本改动
    上线前与当前行为逐位一致；A/B 显式设 `=1` 才启用 tail sink。

## 2. Finish tree 预检/verify setup 同步合并（draft.cpp）

原状（batch=1 tree 轮）：pre-gate 每 row 读 `valid_nodes` D2H + sync（1 次/row）；verify setup
每 row 又读 `valid_nodes` + parents 两次 D2H+sync（2 次/row）→ 3 sync/round（batch=1）。

改后：
1. 预检先完成纯 host 的 extent/lane/frame 校验；通过且 `facts.env_on` 时，**批量 enqueue** 每 row
   的 `valid_nodes → tree_live_pre[row]`，循环后**一次** `cudaStreamSynchronize`（在 2214/2234 的
   QSA dense-subset 检查与后续 setup 消费前完成）。
2. verify setup 复用 `tree_live_pre[row]` 作为 live（保留 `if (live<1||live>width) live=width`
   clamp），不再读 `valid_nodes`；parents 全 row 批量 enqueue 后**一次**同步，再做 clamp + D2D
   copy（ids/positions/rope）+ valid_columns H2D 与 tree_forward/accept rows 填充。
3. 结果：batch=1 tree-active Finish setup 从 **3 sync/round → 1 sync/round**；读取的值、clamp、
   D2D/H2D 语义与旧路径逐位一致。`facts.env_on=false`（长上下文/非 greedy/无 headroom）时
   pre-gate 仍不做 D2H/sync（task-67 的门禁保持）；`tree_ready.active` 必蕴含 env_on 与
   plan_fits，故 setup 只会在 tree_live_pre 已读取并同步后执行。
4. 未改 `tree_live_pre` 用于 QSA subset 检查的语义（仍用未 clamp 的 raw live 值；setup 内才
   clamp 到 `[1,width]`）。

## 3. 改动文件与构建/测试

改动（仅 task-78 写范围）：
- `src/ops/dflash2/pack_drafter.h`：`#include <cstdlib>`；`select_tree16` 声明末尾加
  `const float* log_z_tail = nullptr` 并补注释；新增 `tree16_tail_sink_value_enabled` /
  `tree16_tail_sink_env_enabled` host-inline 解析。
- `src/ops/dflash2/pack_drafter.cu`：`select_tree16` 定义接收 `log_z_tail`，替换原
  `/*log_z_tail=*/nullptr` 注释/实参。
- `src/models/common/text_arch/execution/draft.cpp`：A16 路径 `log_z_tail` 分配与传参；
  `select_tree16` 调用传 `strata::spec::Df2Tree16CalParams{}` + `tree16_log_z_tail_ptr`；
  Finish pre-gate/setup 同步合并（见 §2）。
- `tests/ops/dflash2/test_tree16_tail_sink.cpp`（新增）+ `tests/ops/dflash2/tests.cmake` 注册
  `ninfer_tree16_tail_sink_test`。
- `docs/maintainer/tree16-tail-sink-round10.md`（本文件）。
未触碰：`include/ninfer/ops/linear_topk.h`、`src/ops/linear_topk/**`、`planning/startup.cpp`
（qsa-prompt task-79）、decode.cpp/graphs.cpp/model_instance.cpp/qsa_layer.cpp/
qsa_stream_runtime.*、tree16_state.h。

构建/测试结果（本地，无 GPU）：
- `ninja -C build-win`（vcvars64 环境）目标
  `src/ops/CMakeFiles/ninfer_ops.dir/dflash2/pack_drafter.cu.obj` 与
  `src/models/CMakeFiles/ninfer_model_runtime.dir/common/text_arch/execution/draft.cpp.obj`：
  **exit 0**（失败原因仅首次未加载 vcvars 导致 cl 不在 PATH；带 vcvars 后 pack_drafter nvcc
  与 draft.cpp MSVC 扫描/编译均通过）。
- 直接编译：MSVC 14.52 项目 flags `execution/draft.cpp` exit 0（**1,108,902 B** obj）；nvcc
  13.5 `-std=c++20 -rdc=true -arch=compute_89,sm_89` `pack_drafter.cu` exit 0（**582,612 B**
  obj）。
- g++ 16.2.0 `-std=c++20 -O2 -Wall -Wextra -I include -I src -I src/ops/dflash2 -I <CUDA>/include`：
  - 新增 `test_tree16_tail_sink.cpp`：**OK**（env switch default-off + 类型契约：
    `PackDrafter::select_tree16` 末参 `const float*`；两个 `linear_topk` overload 末参
    `Tensor* log_z_tail = nullptr`）。
  - `test_tree16_state.cpp`：OK（1,078,454 checks）；`test_tree16_verify_frame.cpp`：OK；
    `test_tree16_plan.cpp`：OK。
- 全量链接：qsa-prompt task-79（linear_topk log_z_tail 实现 + planner）落盘后，运行
  `ninja -C build-win ninfer-serve.exe`；首次因 `apps\ninfer-serve.exe` 被并发进程占用报
  `LNK1104`，重跑后 `ninja: no work to do`（exit 0），`build-win/apps/ninfer-serve.exe`
  mtime 2027-01-01 10:09:01 / 475,379,712 B；`findstr NINFER_DF2_TREE16_SINK` 命中，确认
  包含 task-78 代码。未运行该 exe（GPU 由 lead 独占）。
- 未跑：GPU A/B / 服务启动。

## 4. GPU A/B（lead 跑；仅短 greedy 需要，长 prompt 不受影响）

前提：qsa-prompt task-79 的 `linear_topk` 实现 + `startup.cpp` planner（with_log_z_tail）已构建
进同一 `ninfer-serve.exe`（否则 `NINFER_DF2_TREE16_SINK=1` 的 tail 输出可能未生效/workspace
预留不足）。同一 launch 参数（262K/C8/rk4v4/`--prefill-chunk 4096 --spec dflash2
--draft-tokens 12`，controller auto，fresh serve，clean `NINFER_*`），greedy temp=0。

```powershell
# A 臂：默认（SINK 未设/0）——旧 p_in_top=1 行为，必须与 task-78 前基线逐位一致
$env:NINFER_DF2_TREE16_SINK = "0"
# B 臂：启用 tail sink
$env:NINFER_DF2_TREE16_SINK = "1"
# 两臂都加诊断，便于看主脊是否变长：
$env:NINFER_DF2_TREE16_PROBE = "1"
# （若对照链基线）：$env:NINFER_DF2_TREE16_CAL = "0"
```

完整 serve 启动（每臂 fresh 进程；启动前清掉其他 `NINFER_*` 实验 env，只留该臂的
`NINFER_DF2_TREE16_SINK`/`NINFER_DF2_TREE16_PROBE`）：
```powershell
$env:NINFER_PREFILL_HOST_STAGE = "1"; $env:NINFER_GRAPH_TRACE = "1"
$env:NINFER_EXPERT_PROFILE = "R:\.temp\qsa_stream\q4_expert_profile.bin"
.\build-win\apps\ninfer-serve.exe R:\model\qwen4_35b_a3b_abliterated_q4native\qwen4_35b_a3b_abliterated_q4native.ninfer `
  --host 127.0.0.1 --port 11439 --max-context 262144 --max-concurrency 8 --prefill-chunk 4096 `
  --kv-dtype rk4v4 --controller-mode auto --kv-capacity auto --kv-residency-slack-mib auto `
  --kv-evict auto --wddm-evictable-budget --preserve-thinking --max-pending-requests 16 `
  --default-max-tokens 65536 --vision --spec dflash2 --draft-tokens 12 2> serve_$env:NINFER_DF2_TREE16_SINK.log
```
短 greedy 请求（42 prompt tokens / 128 output，temperature 0）：
```powershell
$body = @{ model = "Qwen4-35B-A3B"; stream = $false; temperature = 0; max_tokens = 128;
  messages = @(@{ role = "user"; content = "Write a Python function that computes the Fibonacci sequence iteratively. Include a docstring and an example." }) } | ConvertTo-Json -Depth 6
Invoke-WebRequest -Uri http://127.0.0.1:11439/v1/chat/completions -Method Post -ContentType application/json -Body $body | Out-Null
# 引擎 stderr 末行: dflash2 accepted X/Y (Z%) | decode N tok/s；启动日志看 [tree16] rows=12 budget=13 ... spine=N
```
（model id 以 `/v1/models` 返回为准；若用 lead 的 `perf_ab.py`，新增两个 arm：`df2_sink0`
`NINFER_DF2_TREE16_SINK=0` 与 `df2_sink1` `=1`，其余 env 相同。）

- Short greedy 42/128（prompt: "Write a Python function that computes the Fibonacci sequence
  iteratively. Include a docstring and an example."，greedy max_tokens=128）：
  - A 臂预期：accept ≈ **24.7%**（93/377 量级）、accepted/round≈3.21、decode ≈90.6 tok/s
    （round 9 默认）。
  - B 臂预期：`[tree16] rows=12 budget=13 T=.. anchor=.. spine=N` 的 **spine 变大**（向 12
    靠近）；accept 应向链基线 **29.7%** 靠近/超过、accepted/round 向 3.86 靠近、decode tok/s
    上升。若 accept 无改善或变差，检查 spine 是否仍小、`[tree16] selector failed` 日志、以及
    qsa-prompt 的 sink 输出是否实际非空（可加其 kernel 诊断）。
  - 若 B 臂变慢/变差，默认保持 SINK=0（已默认 off）；记录 A/B 数值后决定是否默认开启。
- 长 prompt（7k / 64k，max_tokens≥48）：A/B 两臂应输出/accept **完全相同**（无 tree 轮：
  7k/64k frontier+width>4*S=2048 → 非 eligible → chain，`[qsa-tree16]` 0 行）；若不同说明
  有其他路径受 env 影响，需排查。`NINFER_DF2_TREE16_SINK=1` 不影响链 proposal（linear_topk
  仅多写 48 B log_z_tail，不改 candidate/top-k 输出）。
- 同步合并验证：`NINFER_DF2_TREE16_PROBE=1` 的树轮输出与 A 臂 log_z_tail 无关；可加
  `NINFER_SPEC_ROUND_TIMING=1`/nsys 看 tree 轮 Finish host 等待时间下降（batch=1 3→1 sync）；
  输出/accept 应与未合并前逐位一致（本次只改 host 同步批处理顺序，值不变）。
- 预期边界：本改动只影响 **≤2048 的 tree-eligible 短轮**；64k 长上下文 12–17% 不因此改变
  （长上下文的接受率杠杆仍为 `--draft-tokens` 下调、wide off 等，见
  `dflash2-acceptance-reverify-round10.md` 与 `.temp/perf/accept-matrix.md`）。

## 5. 残余 / 注意

1. `NINFER_DF2_TREE16_SINK=1` 依赖 qsa-prompt task-79 的 `linear_topk` 实现 + `startup.cpp`
   planner（`with_log_z_tail=true`）已编入；头文件已落盘（我据此编译通过），实现/planner 以
   其最终交付为准。本任务默认 off，不影响未启用路径。
2. reference/tier0 路径未接 `df2_logits_tail_sink`（仅 `PACK_HEAD=linear` A/B 臂；tier0 在本
   artifact 禁用），见 §1.2；后续按需移植（1-stage）。
3. `select_tree16` 仍按 lane 做 `df2_quant_rows`+`hidden_projection` GEMM 与 `linear_topk`
   各自投影；`NINFER_DF2_TREE16_SINK=1` 的额外 log_z_tail 归约在 linear_topk 全词表扫描内完成，
   不物化 logits（qsa-prompt 实现），proposal 计算增量应很小；共享投影（qsa-prompt 指出
   FP32 row-major vs BF16 col-major 契约不同、<0.2%）本任务未做，建议 profiling 后再议。
4. 未改 qsa_stream_runtime.h/.cpp（task-78 明确暂缓 GDN counts/commit host mirror 合并）。
5. 本任务未跑 GPU/未提交；`ninja` 仅针对两个 object 目标，未做全量链接/服务启动验证。
