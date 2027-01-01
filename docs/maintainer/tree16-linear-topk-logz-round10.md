# linear_topk `log_z_tail` 输出 — Round 10（task-79，Tree-16 tail_sink 生产者）

- 日期：2027-01-01。写范围：`include/ninfer/ops/linear_topk.h`、`src/ops/linear_topk/**`、
  `src/models/common/text_arch/program/planning/startup.cpp`（两处 planner，独占）、`tests/**`、本文档。
  未改 `draft.cpp`/`pack_drafter.*`/`dflash2_tree16.*`（dflash-tree task-78 负责接线）；未 commit；未跑 GPU。
- 背景：Tree-16 短 greedy accept 低的已知原因之一是 selector 以 `log_z_tail=nullptr`（`p_in_top=1.0`）运行；
  上游 Strata 默认 `tail_sink=true` 并在每轮用 `df2_logits_tail_sink` 算全词表 excluded-tail log partition
  （`dflash2.hpp:237,242,408`；`tree_verify_kernels.hpp:16-20`、`cu:62-160`）。ninfer 的 `linear_topk`
  是 fused full-vocab 头且不物化 logits，本任务在既有全词表扫描里 online 累计 (max, sumexp) 输出
  `log_z_tail`，供 dflash-tree 的 `NINFER_DF2_TREE16_SINK=1`（默认 0）吃进 `df2_select_tree16_calibrated`。

## 1. 接口（已落盘，dflash-tree 已用于编译）

```cpp
// include/ninfer/ops/linear_topk.h（两个 overload 末尾追加，默认 nullptr：现有调用不变）
void linear_topk(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                 Tensor& candidate_ids, Tensor& candidate_scores, WorkspaceArena& workspace,
                 cudaStream_t stream, Tensor* log_z_tail = nullptr);
void linear_topk(const Tensor& hidden, const Weight& head, const Tensor& row_to_global_ids,
                 Tensor& candidate_ids, Tensor& candidate_scores, WorkspaceArena& workspace,
                 cudaStream_t stream, Tensor* log_z_tail = nullptr);
std::size_t linear_topk_workspace_capacity_bytes(QType, int32 head_rows, int32 input_rows,
                                                 int32 min_columns, int32 max_columns,
                                                 bool with_log_z_tail = false);
```
- `log_z_tail` 契约：FP32 contiguous `[U]`（ne = {U,1,1,1}，U = hidden.ne[1]，16B 对齐），与
  `candidate_scores` 同列序；不得与 hidden/ids/scores/weights/workspace 重叠；
  `nullptr` 时**不分配 partials、不做额外归约、candidate ids/scores 逐位不变**。
- 公式（与上游 `df2_logits_tail_sink` 一致，按 valid 行集、与 top-16 同一原始 logits）：
  `m = max_v logit_v; s_all = Σ_v exp(logit_v − m); s_top = Σ_{j<16} exp(score_j − m);
  tail = max(s_all − s_top, 1e-7 · max(s_all, 1e-30)); log_z_tail = m + log(tail)`。
  tail=0（valid 行恰为 top-16 或更少）走 1e-7·s_all 下限；无 valid 行返回 -inf。

## 2. 实现

- `src/ops/linear_topk/linear_topk_lse.h`（新，host/device 共用）：`linear_topk_lse_accumulate` /
  `linear_topk_lse_merge` / `linear_topk_log_z_tail_finish` —— 公式本体；GPU finalize 与 CPU 参考测试
  共用同一 finish。
- `src/ops/linear_topk/linear_topk_lse.cuh`（新，device）：warp 级 (max, sumexp) 归约
  （rows2：每 lane 2 行；rows1：每 lane 1 行）与 float online merge。
- `linear_topk_workspace.h`：`LinearTopKWorkspace` 增加 `partial_max/partial_sum`（FP32
  `[columns, producer_groups]`）；`allocate_linear_topk_workspace(..., bool with_log_z_tail=false)`
  仅在该 flag 下分配（nullptr 调用容量不变）。
- 头 kernel（全部 `partial_max != nullptr` 分支，nullptr 零额外算术、top-k 输出逐位不变）：
  - `q5_m64.cu`、`q4_m64.cu`、`fp8_m64.cu`：现有 `scores[TileColumns][64]` 后、reducer 循环前，
    warp-per-column 归约 64 行（按各自 valid 掩码：`valid_rows` / `kLinearTopKOptimizedRows`）并写
    `partial_max/sum[(column)*producer_groups + blockIdx.x]`。
  - `q8_m64.cu`（rows_per_producer 64 或 128）：`__shared__ lse_max_s/lse_sum_s[TileColumns]`，
    每个 row-tile 的 64 行 chunk 做 online merge，所有 row-tile 后 publish。
  - `q8.cu`、`fp8.cu`（K-split 家族，共享 `grouped_ksplit_topk.cuh`）：`GroupedKSplitTopKStorage`
    增加 lse_max/lse_sum[Capacity]；`grouped_ksplit_topk_consume(..., bool with_lse)` 对每 16 行
    chunk（lanes 0..15，按 `row < valid_rows`）归约并 online merge；`grouped_ksplit_topk_publish`
    写 partials。
  - `q4.cu`（Q4Optimized sliced-K，rows_per_producer==16）：每个 partial group 恰含 16 行 = 全部
    行（131072 行全部编码进 partial_keys），由 finalize 的 **keys 模式**直接解码
    `score_from_order_key` 求 m/s_all；该路径不改通用 q4 MMA kernel（已确认 epilogue 每元素调用一次、
    非 K-split 累加）。
- `merge.cu`：新增 finalize 内核（每列一个 256-thread block，double 精度跨 producer 合并 + 块内归约，
  thread 0 调 `linear_topk_log_z_tail_finish`）：
  - `linear_topk_log_z_tail_partials_kernel`（m64/ksplit partials 模式）；
  - `linear_topk_log_z_tail_keys_kernel`（Q4Optimized rows_per_producer==16 keys 模式）。
  入口 `linear_topk_log_z_tail_launch` / `linear_topk_log_z_tail_from_keys_launch`
  （`linear_topk_launch.h` 声明）。
- `linear_topk.cpp`：`validate_io` 校验 `log_z_tail` 形状/dtype/对齐/不与输入输出重叠；
  `require_no_weight_overlap`/`require_scratch_nonoverlap` 加入 log_z_tail 与 partials；
  `execute` 按 chunk 切片 log_z_tail、`allocate_linear_topk_workspace(..., log_z_tail != nullptr)`，
  merge 之后按 profile 调 partials 或 keys finalize；容量函数透传 `with_log_z_tail`。
- `startup.cpp`：两处 `linear_topk_workspace_capacity_bytes(...)`（约 1111 pack head、1188 chain
  head）显式 `/*with_log_z_tail=*/true`，给 `NINFER_DF2_TREE16_SINK=1` 的运行时调用预留
  partials（Q5Full k=2560/U=12 只多 ~0.4 MiB；Q4Optimized 多 ~0.8 MiB）；不请求时只是 arena
  多预留，无运行时成本。

## 3. 测试

- 新 host 测试 `tests/ops/test_linear_topk_logz.cpp`（`tests/ops/tests.cmake` 注册
  `ninfer_linear_topk_logz_test`，62 checks）：暴力 softmax vs online 累加（n=1/5/16/17/64/4096）、
  valid 行外巨大 logits 被排除、tail=0 下限（恰 16 行/5 行+ -INF padding/全等 logits）、无 valid 行
  返回 -inf、按 producer group（16/64/128 行）chunked partials+merge 与暴力一致、U<16 列独立、
  workspace flag：默认==显式 false、true 严格更大（覆盖 Q5/Q8/FP8/Q4 四 profile）、两个 overload
  末参 `Tensor*` 存在。
- 新 GPU 断言（`tests/ops/test_linear_topk.cu::verify_zero_ties`）：零权 fixture 下请求 log_z_tail，
  每列应等于 `log(valid_rows − 16)`（full-head 248077 行 → log(248061)；Q4 131072 行 →
  log(131056)），并加 guard 检查。**只能在 GPU 上跑，本轮未执行**（仅编译通过）。
- 实测构建（H:\repo-current，build-win）：
  - `ninja -C build-win ninfer_ops` → **exit 0**（`q5_m64/q4_m64/q8_m64/fp8_m64/q8/fp8/merge/
    linear_topk.cpp` 全部重编，obj 均新于源文件）。
  - `ninja -C build-win ninfer_linear_topk_logz_test` → 成功；运行
    `build-win/tests/ninfer_linear_topk_logz_test.exe` → **OK (62 checks)**。
  - `ninja -C build-win ninfer_linear_topk_test`（GPU 测试编译/链接）→ **exit 0**（未运行）。
  - `startup.cpp.obj` 于 10:07:05 重新编译成功（源 10:03:20）；同一时刻的 `ninfer_model_runtime`
    整体构建有 3 个**无关**文件（graph_profiles.cpp/graphs.cpp/decode.cpp）因与 lead 的并发构建
    争用同一 obj 而报 `C1083 Permission denied`，非编译错误；我的构建已全部结束，重跑即可。
  - 未跑 GPU、未 commit。

## 4. GPU A/B 建议（配 dflash-tree task-78）

- `NINFER_DF2_TREE16_SINK=0`（默认）vs `=1`（opt-in）短 greedy 42/128 d12，同 Round 9/10 基线；
  开 `NINFER_DF2_TREE16_PROBE=1` 看 `[tree16] rows=12 budget=13 ... spine=N`：期望 SINK=1 后
  `spine` 变长（分支 chimera 被压掉）、accept 率/tokens per round 上升、每轮 verify 成本不变
  （log_z_tail 只在 proposal 头多一次极小的 per-column 归约 + finalize：每列 1 block 扫
  producer_groups≤3880 个 partial + keys 模式扫描 128k keys；成本在 draft 段，相对 verify 很小）。
- 正确性冒烟：SINK=1 时 `linear_topk` 的 candidate ids/scores 应与 SINK=0 逐位一致（只多一个输出）；
  主机测试已覆盖公式；GPU 上 `ninfer_linear_topk_test` 的 zero-tie log_z_tail 断言可验证 kernel 数值
  （建议先跑该测试一次）。若需要与上游 `df2_logits_tail_sink` 对拍：在 Q5/Q8/Fp8/Q4 任一 profile 上
  对同一 hidden 用 dense 线性层物化 logits 后按公式 CPU 计算 log_z_tail，与设备输出比 1e-4 相对误差。
- 回退：`SINK=0` 即回到旧行为（`log_z_tail=nullptr`，零额外开销）；`NINFER_DF2_TREE16_CAL=0` 仍是链基线。

## 5. 未完成/说明

- reference/tier0（`NINFER_DFLASH2_PACK_HEAD=linear` / `tier0_head` 物化 logits）路径的 tail 生产
  未接（dflash-tree task-78 已注明本轮留空）；它不在默认 A16 `linear_topk` 路径上，若需要可把
  `logits32` + top16 交给一段等价的 host/device helper（公式相同）。
- 未跑 GPU：kernel 数值正确性仅由编译 + host formula 测试 + 设计核对保证；建议 lead 在 GPU 上先跑
  `ninfer_linear_topk_test`（含新增 zero-tie 断言）再做 SINK A/B。
- 性能：finalize 是每列一个 256-thread block 的额外 kernel（draft 段一次/轮），未单独提供 timing env；
  若需拆分可加 `NINFER_LINEAR_TOPK_TIMING`（本轮未加，避免再扩接口）。
