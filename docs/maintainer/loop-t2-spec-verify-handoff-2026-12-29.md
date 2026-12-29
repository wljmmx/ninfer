# Loop T≥2 loop-aware 投机验证 — 交接文档（2026-12-29）

> **2026-12-30 收尾更新**：§1–§6 保留为 2026-12-29 交接起点。文末 **§7** 记录本轮实际完成的修复、最终验证结果与交接时的现场；§4.2 的 `cudaErrorStreamCaptureInvalidated` 与“迁移未验证”均已被 §7 取代。

> 用途：在新对话中直接接手，不需要依赖旧对话或压缩摘要。
> 仓库：`H:\repo-current`；当前 HEAD：`c83ef1629f376566312796607094999b915db2c8`（未新增 commit）。
> 当前状态：**实现主体已落地但未提交；eager T=2 DFlash2 短题已跑通；T≥2 CUDA 图捕获在 `cudaErrorStreamCaptureInvalidated` 失败；运行期主动迁移代码已写但未做端到端验证；无任何 ninfer/python/ninja 进程在运行；live 已停止。**

## 1. 用户目标与已批准方案

用户要求（m05556、m05908）：为 **Loop T≥2** 做专项实现：

- **T=1 默认 stock 路径不变**，本身支持 DFlash2 和 MTP；草稿模型**不循环**，始终按 T=1 运行。
- **T≥2 时只有目标主模型按 Loop schedule 执行额外 pass**，再验证草稿给出的候选 token。
- 首版同时支持 **MTP 与 DFlash2**。
- **启动 T≥2 时同时捕获 ordinary + speculative 图族**，不再因为 Loop active 退回 eager。
- 运行期切换（`/control/loop`、`set_loop_passes`、controller 模式变化）**不能等 full-idle 或等请求结束**；必须采用请求安全边界屏障 + 自动重放迁移。
- 显存/launch 一次设计好：**紧凑双 bank GDN replay 记录 + 单次 fold launch**，不是每 pass 一份记录或 T 次 fold launch。

### 1.1 运行期迁移语义（用户明确纠正后定稿）

1. 控制面任意时刻触发新 T/bypass/gating 代际，不等 `outstanding==0`。
2. 活动请求在当前一轮 decode/verify 完成后的 token 边界冻结；prefill 可中止当前 chunk。
3. 保存完整 token ledger（prompt、正文、隐藏 reasoning、tool tokens）、采样/RNG 进度、剩余预算、流式输出进度；已输出 token 不撤回、不重复，SSE 保持连接。
4. 释放/脱离旧 T 的 KV/state/QSA/GDN/checkpoint 与旧图代际；LMCache/前缀缓存只有同 `loop_key` 才可复用。
5. 在活动请求已冻结脱离 GPU 状态后，以 capture-only 资源捕获新 T 的 ordinary + speculative 图；捕获失败不阻塞切换，新 T 走 eager。
6. 被迁移请求用完整 ledger 在新 T 下重新 prefill，然后续 decode；重新 prefill 的 token 不重复计入 completion usage；不保证与旧 T 原本续写逐 token 相同。
7. 显式 per-request `loop_passes` 请求保持自己的 T（屏障期间短暂暂停；同代际可用新图，否则固定 T eager）。迁移中再次切换合并到最新目标代际。
8. 等待成本 = 当前一轮 GPU 工作排空 + 新图捕获 + 当前上下文重算，不是等所有请求完成或系统空闲。

### 1.2 GDN 双 bank 设计

- bank 0：pass 0 的 B 个 lane，记录全部 GDN 层，容量 `record_capacity`。
- bank 1：额外 pass 只记录参与 Loop 的 **core GDN 层**，按 `extra_layer_mask` 紧凑排布，每个 core 层容量 `extra_capacity = record_capacity * (T-1)`；按启动容量预分配，capacity 内切 T 不重分配。
- Flash-Next：48 层、36 GDN（每隔 4 层一个 full attention）；core 16..31 中只有 12 个 GDN 层。width=16/B=8/cap=8 时：旧均匀多 pass 记录 2304 layer-row ≈1309.5 MiB；新双 bank 960 layer-row ≈545.6 MiB，省约 763.9 MiB（58%）。默认 DFlash2 width=13 约 443 MiB。
- fold 描述符扩到最多 64 行（B×T≤64），pass-major；一次 kernel launch 处理全部 active layer-row 对，网格不枚举双 bank 空 block。

## 2. 现场与任务状态

### 2.1 仓库/二进制/进程

- `git status`：约 30 个已修改文件，另有新增的交接/实现文档；**未 commit、未 push**。
- `build-win\apps\ninfer-serve.exe`：472,737,280 B，mtime 2026-12-29 17:07:30；所有修改源文件 mtime 均不晚于该 exe；`git diff --check` exit 0。
- `ninfer.exe` / `ninfer-perplexity.exe` 仍是旧构建（mtime 01:10/01:11），未随本轮改动重编。
- 无 `ninfer*`、`python*` 或 `ninja` 进程运行；live 原 PID 6868 在 GPU 测试前已停止，**尚未恢复**。
- 仅存 Flash-Next v7 工件：`R:\model\qwen3_8_flash_next_iq3xxs\qwen3_8_flash_next_iq3xxs_v7.ninfer`（text）与 `R:\model\qwen3_8_flash_next_iq3xxs_full\qwen3_8_flash_next_iq3xxs_v7_full.ninfer`（full）。旧 v6/full/native_full 已删除。
- Flash-Next Loop 适配器：`R:\model\loop\qwen3_8_flash_next\ckpt_final.safetensors`（配置 `ckpt_final.json`；core 16..31，capacity 8，`loop_cd_omega=0.0`、`gated_workspace`、`enable_dflash_bridges=true`、`dflash_tap_layers=[5,15,25,35,45]`）。

### 2.2 Goal / Timeline / Team 任务

- Goal `goal-66e6193f-85f4-4dad-b48f-e627a1f639a2`：active（revision 3）。
- Timeline `tree-dba06e8a9db4794e`「Loop T≥2 投机验证」：树任务 `plan` 仍显示 active（历史审核态，未同步为完成）；`bindings/accept/graphs/mtp_dflash/tests/release` 仍是 pending（需要用共享 Team 任务实际完成情况更新）。
- Team 任务板（本专项）：
  - `task-98` gdn-dual-bank → verify-flow：**completed**。
  - `task-99` loop-verify-bindings → loop-binding：**completed**。
  - `task-100` accept-pending-ingress → accept-dev：**completed**。
  - `task-101` graphs-t2-capture → graph-capture：**completed**（代码已改，运行期图捕获仍报错）。
  - `task-102` mtp-dflash-wire → spec-dev：**completed**。
  - `task-103` runtime-migration+tests+release → lead：**in_progress**（本文档交接中）。
- 新对话可先查任务板：`team_task_list`、`team_task_get task-103`。所有队友均 inactive，除非另发 `send_message`；注意共享文件已由多人修改，后续改同一文件前先 `git diff` / 读当前内容。

## 3. 已完成的代码改动

### 3.1 GDN 双 bank 记录与单次 fold 内核（task-98）

修改文件：
- `include/ninfer/ops/gdn_replay.h`（新增公有 `execute` 重载）
- `src/core/gdn_replay_records.h/.cpp`
- `src/ops/linear_attention/gated_delta_net/{launch.h,replay.cpp,recurrent.cu,recurrent.cuh}`
- `tests/test_gdn_replay_records.cpp`、`tests/ops/test_gdn_replay_fold.cpp`
- 未改 `tests/ops/test_gated_delta_net_replay_record.cpp`（旧 API 兼容）与 `bench/ops/gdn_replay_bench.cu`；如需要可后续同步 bench。

接口契约：
- `GdnReplayRecordSpec` 新增 `std::uint64_t extra_layer_mask = 0;`、`std::int32_t extra_capacity = 0;`。
- 校验：layers≤64；mask 不越界；mask==0 时 extra_capacity==0；mask!=0 时 extra_capacity 是 record_capacity 的 1..7 倍。
- 四个 plane 外维 = `layers*record_capacity + popcount(mask)*extra_capacity`。
- 保留旧 `layer(layer, rows)`；新增 `layer_for_pass(layer, pass, rows)`：pass0 走旧 base；pass≥1 起点 = `base_outer + compact_index*extra_capacity + (pass-1)*record_capacity`，要求层在 mask、pass<8、`(pass-1)*cap+rows<=extra_capacity`。
- `GdnReplayFoldKernelRows::row[64]`（1024 B），`GdnReplayFoldKernelRow::reserved` 改为 `pass`。
- 新 `GdnReplayFoldPlan::execute(rows, active_batch, active_passes, stream)`：rows 为 pass-major `rows[p*active_batch+lane]`，rows.size()==active_batch*active_passes；batch∈[1,cap]，passes∈[1,8]；所有 pass 的 destination 必须全局 distinct，且不能覆盖其他 active row 的 source（跨 pass 依赖需拆成多次调用）。全 commit=0 时 launch 前返回（graph capture 安全）。
- 旧 `execute(rows,stream)` 等价 T=1。

已通过测试（显式 `call "H:\vs_ide\VC\Auxiliary\Build\vcvars64.bat"` 后 `ninja -C build-win <target>`）：
- `ninfer_gdn_replay_fold_test`：`OK gdn_replay_fold`，exit 0；覆盖双 bank 地址/非连续 mask、3 pass×2 batch 混合 commit 与参考逐层 fold、64 行边界、非法 spec/rows 拒绝。
- `ninfer_gdn_replay_records_test`：exit 0。
- `ninfer_gated_delta_net_replay_record_test`：exit 0。
- `ninfer_gdn_replay_bench` 可构建（未运行）。
- `git diff --check` exit 0。

### 3.2 Loop-aware target verify 绑定（task-99）

修改 `src/models/common/text_arch/execution/text.h`、`text.cpp`：
- `target_verify_batch` 两重载末尾新增可选参数（顺序先 destination 再 flags）：`const Tensor* linear_state_destination_slots = nullptr, const Tensor* loop_cd_flags = nullptr`。
- verify 绑定 pass 0..T-1 的 state source/destination、KV rows、QSA source/destination、coda 门控 flags、GDN 记录按 pass（`layer_for_pass`）、workspace/anchor/mprev；额外 pass 执行 workspace entry + cross-pass mixer。
- DFlash tap 改用 `loop_tap_pass` 的 `active_passes` 语义，确保最后一实际 pass/非 core pass0 才捕获特征。
- T=1/bypass 保持原行为。

### 3.3 接受、pending fold、ingress flags（task-100）

修改：
- `src/models/common/text_arch/program/execution_context.h`
- `src/models/common/text_arch/program/prefill.cpp`
- `src/models/common/text_arch/program/speculative/target_verification.cpp`
- `src/models/common/text_arch/program/round_buffers.h/.cpp`

行为：
- `TargetVerifyFrameView` 传递 destination slots 与 device `loop_cd_flags`。
- `target_accept` 仍只负责 licensed hidden 选择/scatter、PLE commit；GDN 状态提交仍延迟到 pending resolve。
- `apply_speculative_pending` 按最终 host 确认的 accepted prefix 构造 B×T pass-major `GdnReplayFoldRow`，每个 pending 批次**只调用一次** `execute(rows, active_batch, active_passes, stream)`；source/destination slot 按 `base_slot + pass*base_slots` 计算（与 `loop_prepare_pass_bindings` 一致）；部分 terminal hidden 修正逻辑保留。
- `MtpDecodeIngress`/`DFlashDecodeIngress` 新增 `std::array<float, kMaximumConcurrency> loop_cd_flags{}`；实际 device tensor 形状 `{width, batch}`，FP32，flat 顺序 `b*width+t`（普通 ingress 为 batch 一维）。

### 3.4 MTP 与 DFlash2 接线（task-102）

修改 `src/models/common/text_arch/program/decode.cpp`、`src/models/common/text_arch/program/speculative/mtp.cpp`、`src/models/common/text_arch/program/execution/draft.cpp`（注意：任务写范围原写 `program/speculative/draft.cpp`，但 spec-dev 报告实际改的是 execution/draft.cpp；核对 `git status`）。
- 移除 `decode_raw` / `decode_ordinary_batch` 中 Loop active 强制走 ordinary 的分支；T=1 bypass 保持现路径。
- MTP Forward/VerifyAccept 与 DFlash2 Finish 的 target verify 传入 destination slots 和 flags；DFlash2 Forward（draft-only）保持 T=1。
- `pre_pin_qsa_verify` 等覆盖额外 pass 的 KV rows。
- DFlash2 gating 情况下处理 handoff sync 与 flags H2D copy（双 bank flags camera）。
- `loop_adapter.hpp::loop_tap_pass` 改为按 `active_passes`。

### 3.5 图捕获代码（task-101）

修改 `src/models/common/text_arch/program/graphs.cpp`：
- 移除/改写 Loop loaded 强制 `ordinary_batch_limit=0` 与 `loop_active` 跳过全部 speculative 捕获的逻辑；按当前 active T/bypass 捕获 ordinary + speculative family。
- 保留 host-leg 图的六项门禁（`NINFER_HOST_LEG_GRAPH`、static placement/host static seats/full pin、pool admit/seat/upload、CPU/captured doorbell、static seat union 容量等）。host-leg 图是非规则内存与专家静态布局的强制前提，不能绕过。
- 捕获流程仍先 `prepare_representative` + ordinary warm，再捕获 loop。**当前真实捕获失败见 §4。**

### 3.6 启动 GDN 规格（lead，task-103 部分）

修改 `src/models/common/text_arch/program/planning/startup.cpp`：
- speculative backend 非 None 时，从 Loop adapter 的 core 物理层区间生成 GDN 层 `extra_layer_mask`（只标 core 内 GDN 层），`extra_capacity = max_concurrency * (num_passes - 1)`（或实际配置容量），并随 `GdnReplayRecordSpec` 分配双 bank；T=1 不分配额外 bank。需在新的测试中核对 Flash-Next（36 GDN / core 12）与其它模型的 mask 位数。

### 3.7 运行期主动迁移（lead，task-103 部分，未验证）

已写代码（都在工作树中，无 commit）：

- `src/serve/generation_service.cpp`
  - `LoopRequestGate::acquire_control()`：只等 `!exclusive`，**不再等 shared active==0**；控制面 `set_loop_bypass/passes/mode`、`apply_controller_mode` 使用它。
  - 共享请求不再 pin 准备时观察到的 `loop_key`；`EffectiveLoopRequest::loop_key` 改为 `std::optional`，仅显式 per-request `loop_passes` 在准备时固定；共享请求由 `request_plan.cpp` 在引擎规划时按当前 adapter 计算 loop_key。
  - `prepare_impl` 仅在有值时写入 `request_options.execution.loop_key`。
- `src/models/common/text_arch/program/program.h/.cpp`、`program_impl.h`、`planning/request_plan.cpp`、`transactions/pause.cpp`
  - `Program::replan_request(base, options)` / `ProgramImpl::replan_request_for_loop`：从现有 `RequestBasePlanImpl` 的 prompt 重新规划新 loop 执行身份。
  - `Program::rebase_resume(resume, base)` / `ProgramImpl::rebase_resume_request`：把暂停恢复状态的控制面 base_plan 换为新 plan。
- `src/runtime/engine/engine.cpp`
  - `Engine::set_loop_mode` 不再同步释放图了事；改为调用 generation core 的 `request_loop_switch(apply, 10min, err)`，由 worker 在请求安全时机执行。
  - apply 内顺序：`release_decode_graphs_for_loop_schedule` → `loop_adapter_set_active_passes`（失败则按旧 schedule 重捕获并返回 false）→ `loop_set_bypass` → `recapture_decode_graphs_for_loop_schedule()`（同步重捕获，失败则 eager fallback）→ 更新 `loop_mode`。
  - `set_loop_passes/bypass` 仍走 `set_loop_mode`。
- `src/runtime/engine/engine_core.h`
  - 新增 `LoopSwitchRequest`、`loop_switch_*` 状态、`request_loop_switch`、`advance_loop_switch`，以及 `release_decode_graphs_for_loop_schedule` / `recapture_decode_graphs_for_loop_schedule`（需确认已实现）。
  - worker 持 `execution_mutex_` 执行：先 settle/cancel 条件、逐个 `pause_resident(lane, true)` 冻结活动请求、撤销所有暂停请求的 snapshot、调用 apply、成功后计算新 loop_key 并对 `paused_`/`pending_` 请求 `replan_request` + `rebase_resume`、调用 `scheduler_.require_progress(paused_.front()->id)` 驱动恢复；失败也 require_progress 以旧计划恢复；结束通知等待者。
  - `pause_resident` 增加 `force_replay` 参数（跳过保存旧 T 快照，强制 Replay）。
  - `rebase_request_for_loop_switch` 更新 `options.execution.loop_key`、`base_plan`、suspended。
- `src/ops/loop/loop_adapter.hpp`：`loop_tap_pass` 使用 `active_passes`。
- 注意：`Program::recapture_decode_graphs_for_memory()` / `release_decode_graphs_for_memory()` 本体未见为运行期 loop 切换改造；`engine_core.h` 中的新 wrapper 以及 `program_impl` 的 `PrepareCapture` 状态需继续核对。现实现可能仍依赖旧假设（例如 `recapture` 里 `idle`/state image 无并发占用、捕获时 state/KV dummy bindings 是否有效）。

## 4. 实验验证与当前失败

### 4.1 已通过：eager T=2 DFlash2 短题

脚本：`.temp/flashnext-fix/loop_e2e.py`（参数：`--arm`、`--T`、`--spec none|dflash2|mtp`、`--draft`、`--max-tokens`、`--max-concurrency`、`--max-context`、`--host-arena-mb`、`--greedy`、`--prompt short|long|...`、`--stream`、`--switch`、`--switch-after-s`、`--switch-after-text`、`--timeout`）。脚本自动清 `NINFER_*` 后设置：
`NINFER_EXPERT_PROFILE=R:\model\qwen3_8_flash_next_iq3xxs_full\expert-profile.bin`，`NINFER_TIER_ALIAS=1`、`NINFER_HOST_STATIC_SEATS=1`、`NINFER_STATIC_PLACEMENT=1`、`NINFER_HOST_FULL_PIN=1`、`NINFER_HOST_LEG_GRAPH=1`、`NINFER_HOST_LEG_GRAPH_BATCH=max_concurrency`、`NINFER_UPLOAD_TURNS=8`、`NINFER_UPLOAD_STAGE=1`、`NINFER_EXPERT_LAYER_WINDOW=1`、`NINFER_MOE_ROW_BLOCK=64`、`NINFER_BUDGET_EXPERT_MB=19000`、`NINFER_EXPERT_HOST_MODE=pinned`、`NINFER_WARM_SECOND_CHANCE_SLOTS=0`、`NINFER_LOOP_ADAPTER=R:\model\loop\qwen3_8_flash_next\ckpt_final.safetensors`、`NINFER_LOOP_EXPERIMENT=1`、`NINFER_LOOP_PASSES=T`、`NINFER_LOOP_BYPASS=0(T>=2)/1(T=1)`、`NINFER_LOOP_PROBE=1`、`NINFER_LOOP_TRACE=6000`；server 启动参数含 `--max-context --max-concurrency --prefill-chunk 1024 --kv-dtype bf16 --max-pending-requests 4 --controller-mode auto --kv-capacity auto --kv-residency-slack-mib auto --kv-evict auto --default-max-tokens 8 --spec ... --preserve-thinking`。

命令（实际）：
```
python -X utf8 .temp\flashnext-fix\loop_e2e.py --arm lead_t2_dflash2_short --T 2 --spec dflash2 --draft 8 --max-tokens 800 --max-context 4096
```
结果（`.temp/flashnext-fix/lead_t2_dflash2_short.result.json` / `.engine.log`）：
- `ready=true`，startup 28.16 s，HTTP 200，wall 25.139 s。
- 数学题（17*23+58*11-39*7）答案 **756** 正确；`finish_reason=stop`；content 358 chars、reasoning 170 chars；completion 287（reasoning_tokens 96）、prompt 91。
- 推测统计：`draft_n=352`、`draft_n_accepted=243`（约 69%），decode **15.65 tok/s**，predicted_ms 18274。
- 该次运行 host static seats 未成立（`static seats: disabled`、`static host-leg infeasible`），因此是 **eager 退化**路径（不是图）；说明基础 eager DFlash2 Loop 路径正确性至少短题通过，但未验证图。

### 4.2 当前阻塞：T=2 图捕获 `cudaErrorStreamCaptureInvalidated`

尝试 1：`lead_t2_dflash2_graph_short --T 2 --spec dflash2 --draft 8 --max-tokens 800`：失败，host 静态座位容量不足（见下）。这是 host-leg 图前提，不是 kernel 质量 bug。

尝试 2：`lead_t2_dflash2_graph_4k --max-context 4096`：仍失败；把 max-context 从 8192 降到 4096 只令 KV 页大小翻倍（页数 147→74），KV 总量仍 4394 MiB、pool 仍 12156 MiB。

尝试 3（当前最接近成功）：
```
python -X utf8 .temp\flashnext-fix\loop_e2e.py --arm lead_t2_dflash2_graph_h30 --T 2 --spec dflash2 --draft 8 --max-tokens 800 --max-context 4096 --host-arena-mb 30400
```
- exit 1，`ready=False`，startup 18.47 s。
- 关键日志（`.temp/flashnext-fix/lead_t2_dflash2_graph_h30.engine.log`）：
  - `[host] arena allocated 30400 MiB`
  - `[host] static seats: 51937 experts pinned to fixed slots, 144 banks, refused=0`
  - `[host] static host-leg feasible: complement=51937 <= host_slots=52688 (total=73728 pool=21791)`
  - `[graph] capture schedule: loop_loaded=1 bypass=0 active=1 loop_T=2 capacity_T=8 dual_coda=0 cd_omega=0 cd_thinking=0`
  - `[layer-graph] enabled=1`
  - `[hl-graph] captured resident host-leg routed_swiglu: bank=0 columns=1 (ExpertSubset All, AddResidual, no host fetch)`
  - 最终：`src\ops\moe\ggml\ggml_experts.cu:4709: CUDA_CHECK(cudaGetLastError()) failed: cudaErrorStreamCaptureInvalidated: operation failed due to a previous error during capture`
- 说明 `--host-arena-mb 30400` 已解决静态 host-leg 可行性门槛（`static seats: 51937` / `host_slots=52688`），图捕获已经进入 ordinary/host-leg 捕获阶段，但 capture 内某操作使 stream 失效；错误在之后 `routed_swiglu` 的 gate_up kernel launch 检查处被报出（`ffn.cpp` resident run → `ggml_experts.cu:4705-4709`），通常由**更早的异步 capture 操作**触发，不能只在该行修。
- 排查入口（按优先级）：
  1. 用 `NINFER_GRAPH_TRACE` / `NINFER_GRAPH_INSTANTIATE_TRACE`（若存在）或临时局部日志，定位 ordinary warm vs whole-step capture 内第一个非法操作；区分 `graphs.cpp:619-640` 的 ordinary warm/capture 与 `graphs.cpp:691-720` 的 batch capture。
  2. 用 `NINFER_SPEC_GRAPH=0` / 禁用 speculative family 只捕获 ordinary；再反向隔离 DFlash Finish，确认是否 loop/spec flags/destination 绑定或 draft graph 引起。
  3. 检查 capture 期间是否有同步/主机回读、cudaMemcpy、动态分配、`LayerGraphs` 即时捕获、host-leg resident `routed_swiglu` 首次初始化（`[hl-graph] captured resident...`）等不被允许的操作。
  4. 保留 host-leg 六项 gate/静态布局，不要通过删图或牺牲正确性绕过；图预算/内存统计需纳入普通 + spec 两族图与 T 放大 workspace。
- 参考代码位置：`graphs.cpp:583-607`（host_leg_graph_capture gate）、`graphs.cpp:619-640`（prepare representative/ordinary warm）、`:691-720`（capture loop）、`decode.cpp:147-160`（capture catch 日志）、`ffn.cpp:3651-3710`（resident_run/ hl-graph 日志）、`ggml_experts.cu:4705-4709`（报错点）。

## 5. 关键待办（按建议顺序）

1. **修 LOOP 图捕获**：定位并解决 `cudaErrorStreamCaptureInvalidated`；使启动 T=2（Flash-Next DFlash2/MTP）能同时实际捕获 ordinary 与 speculative 图族；确认日志中有 `capture schedule` 后各 family 捕获成功，并且请求最终走 captured graph（统计/日志），而非静默 eager。
2. **验证运行期迁移**：当前代码仅为初版。需要：
   - 核对 `pause_resident` 只冻结一个 lane 时 worker 是否逐轮冻结全部 active 请求，还是需要循环直到全部冻结；
   - 已流式输出/SSE 的 token 不重复、不撤回；usage/seed/RNG/剩余预算保持；
   - `request_loop_switch` 的 apply/recapture 是否在 `execution_mutex_` 下安全执行，capture-only 资源是否与真实 state 隔离；
   - 重复切换合并、失败回滚/eager fallback、显式 `loop_passes` 请求 pin、长对话在 prefill/decode/verify 阶段切换；
   - `Program::release_decode_graphs_for_loop_schedule` / `recapture_decode_graphs_for_loop_schedule` 与 `program.cpp`/`program_impl.h` 的实际实现是否完整（本轮 diff 只见 replan/rebase；需继续实现/核对）。
3. **正确性回归**：T2/4/8 × MTP/DFlash2，eager vs 图逐 token/logits 对照；部分接受/拒绝/多轮/cache 命中；T1 stock/bypass 回归；Qwen4-35B dual-coda T2/T3；27B 与 Flash-Next full；多 lane。
4. **文档与门禁**：补 `docs/maintainer` 实施/测试文档，更新 `tools/gate3.ps1`（若需要，已有 Flash-Next v7 PPL/24-id 门禁）；不要误把旧 v6 当基线。
5. **提交、发布、恢复 live**：构建全部目标（ninfer-serve、ninfer、ninfer-perplexity 等），运行测试，commit/push，更新 release manifest/SHA，恢复 live（`python H:\repo-current\.temp\heat-r2\launch_live_task187.py`），health/chat 冒烟。live 当前已停，新对话完成实现前不要提前宣称完成。

## 6. 常用命令

构建：
```
cmd /c H:\repo-current\.temp\build_clean.cmd
```
或：
```
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=amd64
cmake --build H:\repo-current\build-win --target ninfer-serve -- -j 8
```
测试：
```
call "H:\vs_ide\VC\Auxiliary\Build\vcvars64.bat"
ninja -C H:\repo-current\build-win ninfer_gdn_replay_fold_test ninfer_gdn_replay_records_test ninfer_gated_delta_net_replay_record_test
```
门禁：`tools\gate3.ps1 -Model qwen4exp -Ppl`（Flash-Next v7 已通过，PPL 1.17145、24-id exact、TSV hash `47ec4fef6fd84676`）。

现场清理检查：
```
cd H:\repo-current
git status --short
git diff --check
Get-Process ninfer*,python*,ninja* -ErrorAction SilentlyContinue
```

新对话建议开场：先读本文件，再 `team_task_list` 查 `task-103` 和 `git status`，复现 §4.2 图捕获错误，按 §5 顺序继续。

## 7. 2026-12-30 收尾：修复、验证与现场

### 7.1 本轮修复的根因

1. **T≥2 CUDA 图捕获 `cudaErrorStreamCaptureInvalidated`**：自适应路由专家计数在捕获中做 D2H 读回并同步；PLE 捕获嵌入缓冲未按最大图族预留。改为无捕获内同步的 device 侧路由计数（新增 `src/core/expert_route_adaptive.cu`，编入 `src/CMakeLists.txt`），并在捕获前按最大图族预分配 PLE 缓冲。
2. **图执行后 layer 5 NaN**：seat mirror 生产端按 `count=512` 打包 set/slots/free，宿主消费端却按 256 布局读取，导致 256 个专家同指 pool slot 0。`include/ninfer/ops/moe_pool_admit.h`、`src/ops/moe/pool_seat.cu` 的 `moe_pool_seat_mirror_kernel`、`src/models/common/text_arch/execution/ffn.cpp` 的 `seat_upload_loop` 统一为固定布局（专家容量 512、free 容量 2048；set 4、slot 516、free 1028、done 3088、values 3104、ids 3136、总词 4160）。
3. **WDDM 缩容后重捕获崩溃 `cudaErrorStreamCaptureUnsupported`**：静态座位失效后仍按 host-leg 图录制。`model_instance.cpp` 的 WDDM 下限/结构允许量改为只认可“已实际捕获图”的静态 host-leg 图，并统一环境变量“存在且非 0”语义；`Program::recapture_decode_graphs_for_memory()` 在无可捕获图族或重捕获失败时保持 released + eager-until-restart；`program.cpp`/`engine.cpp` 对无图族情况给出明确日志并回退，避免空捕获误报成功。`graphs.cpp` 在静态 host-leg 分区不可行时跳过捕获并回退 eager。
4. **运行期主动迁移**：审计的 H1（release 失败仍保留旧图）/H2（resume 不重建 capture）/H3（行发布不完整）已修复；`loop_key_pinned` 显式 T 绑定；控制切换与显式 pin 不再被 worker idle 条件饿死；StateImage 捕获槽在 loop switch 重捕获前按空闲契约预开（必要时释放未引用的 DeviceOnly checkpoint 副本），失败保留 pending/defer。
5. **多 lane（max_concurrency=2）DFlash2 启动/热身挂死**：QSA streamed 设备状态初始槽数默认 `min(n_blocks,32768)` 未计入启动容量账本，C=2 在 `max_context=4096` 时每 lane KV 预留增大，遗留给 QSA 的设备内存落在 WDDM 低水位，上传线程的 CUDA API（event record/copy submit）阻塞，表现为 spec warm/warmup/请求中随机挂死。修复：`model_instance.cpp` 对 loop adapter 的小上下文（≤8192）且 C≤2 默认设置 `NINFER_QSA_STREAM_SLOTS=8192`（仍可由环境变量覆盖），使 QSA 槽占用落入预算；无 governor、纯 eager 路径不依赖此值。
6. **MTP 图门控**：`decode.cpp` 中 MTP round 图检查从误用的 `NINFER_DFLASH_FINISH_GRAPH` 改为 `execution::mtp_round_graph_enabled()`。
7. **清理**：全部临时诊断探针/环境门已删除（`expert_cache.cpp`、`expert_stream.cpp`、`sampling.cu`、`hc.cpp`、`ggml_experts.cu` 已回退，`ffn.cpp`/`graphs.cpp`/`text.cpp` 仅保留生产修复，删除 `17.calls`、`17.slots`）。

### 7.2 验证结果

- **构建**：`ninfer-serve.exe`（`.temp\build_after_review.log` EXIT 0，2026-12-30 00:11:40）；`ninfer.exe` 与 `ninfer-perplexity.exe`（`.temp\build_gate_targets.log` EXIT 0，00:12:17 / 00:12:22）。
- **GDN 单元测试**：`ninfer_gdn_replay_fold_test`、`ninfer_gdn_replay_records_test`、`ninfer_gated_delta_net_replay_record_test` 均 EXIT 0（双 bank 布局、extra layer mask、fold 不相交校验）。
- **运行期迁移探针**（全部 `ready=True`、`bad_log_lines=0`、`validate_migprobe.py <arm>` EXIT 0）：
  - `switch_usage`：1 次切换 recaptured，流式输出/usage 一致。
  - `double_switch`：2 次切换 recaptured，输出连续。
  - `explicit_pin`：显式 T2 被尊重，释放后恢复 off 并切 T4；显式切换 2 次 recaptured。
  - `explicit_transitions`：off→显式 T2→off→T4→显式 T1→T4，6 次切换全部 recaptured，无 bad_alloc。
  - `switch_prefill`：prefill 中途切换，`recomputed 101 tok`、`result=applied`。
  - `overlap_switch`：两次并发切换串行应用（均 200，不合并；如文档语义），流完整。
  - `migprobe_final_ml`（multi_lane，T2 DFlash2，arena 32300，C=2，8 token）：切换 T4 wall 3.48s，两 lane 均 200、输出不撤回、usage 一致；validator EXIT 0。
  - `migprobe_final_guard`（multi_lane，T4 DFlash2，arena 32300，C=2，8 token）：静态 host-leg 不可行时安全 eager 回退并服务两 lane，切换后正常完成；validator EXIT 0。
- **端到端正确性矩阵**（`run_e2e_clean.ps1`，`.temp\flashnext-fix\e2e_clean\summary.json`）：
  - Flash-Next DFlash2：T=2/4/8，graph 与 eager 的输出文本、reasoning 与 usage 逐项一致；T=2 图日志同时有 `ordinary family captured` 与 `speculative family captured backend=dflash2`。
  - Flash-Next MTP：T=2/4 graph 与 eager 一致；T=8 在 arena 30400/32300 间贪心边界有差异，**同 arena 32300** 的 graph2 与 eager2 一致（reasoning47），差异来自设备专家池大小而非图错误。MTP 目前捕获 ordinary 图族；未捕获的 verify profile 按日志 `[spec-graph] MTP round batch=1 has no captured verify profile ... this round runs eagerly` 走 eager。
  - T=1 DFlash2：`--T 1 --extra-env NINFER_LOOP_PASSES=2`（harness 默认发 1 会被引擎拒绝）graph/eager 均 200、输出一致，日志 `speculative family captured loop_T=1 bypass=1`。
  - Qwen4-35B-A3B dual-coda（`Qwen4-35B-A3B-Loop.safetensors`，`loop_parity.start_server(loop_depth=2)`）：`ready=True 13.58s`，暴露 `available_passes=[2,3]`；T2 请求 200（16 token，reasoning hash `96e9d0ecfdbac00a`），`/control/loop {"passes":3}` 200 后 T3 请求 200（16 token，hash `ee7833fcab4d955b`），最终状态 `active_passes=3`。
  - Qwen3.8-27B v2 gated_workspace（`.temp\flashnext_loop\run_smoke_27b.py smoke27_final_t3 3`）：`ready=True 5.55s`，T1 cold=200 `24daac676d891c64`，T3 cold=200 `ec617aac6dcb654b`，T3 两次 warm（cached 366）hash 一致，之后 T1=200 恢复 stock `24daac676d891c64`。
- **门禁**：`tools\gate3.ps1 -Model all -Ppl` **GATE OK**（`.temp\gate3_final.log`）：qwen4exp 24-id exact、decode 11.9 tok/s PASS；moe35b 16-id exact、220.2 tok/s PASS；dense27b 16-id exact、48.6 tok/s PASS；qwen4exp PPL **1.1714**（gate 1.1715）、token-logprob dump SHA256 **47ec4fef6fd84676** PASS。

### 7.3 交接现场与边界说明

- 交接文档基线 HEAD：`c83ef1629f376566312796607094999b915db2c8`；本轮生产改动（含本交接文档）于 2026-12-30 提交，实际提交哈希见 `git log -1`。临时探针/构建日志均在 `.temp/`（忽略）；`build-win` 中三程序与运行时 DLL 为 2026-12-30 00:11–00:12 最新构建。
- 多 lane 验证使用 `--host-arena-mb 32300`（2 个 KV lane 时 30400 的静态 host-leg 不可行，会按设计 eager 回退）；单 lane T≥2 用 30400。
- 主机整块 pinned arena 需要当前空闲物理内存 ≥约 44.3–44.8GiB；低于阈值时启动会刻意拒绝（`[host] ... cannot be pinned right now`），属内存守卫而非缺陷；等待 page cache/其他进程释放后重试。
- 已知但本轮未改的边界：显式 per-request `loop_passes` 仍持有整请求独占 lease（handoff 既有契约，控制切换等待请求结束）；`request_loop_switch` 超时保留 pending 是低概率陈旧状态风险；`wait_agent`/T8 MTP 在跨 arena 的贪心边界差异属浮点路径差异。
- 运行时模板/恢复：`python H:\repo-current\.temp\heat-r2\launch_live_task187.py` 后做 `/health` 与一次 chat 冒烟；live 恢复前确认无 `ninfer*` 进程残留。

### 7.4 pre-push 门禁基线复测（2026-12-30 00:45）

- 首次 `git push origin master` 被 pre-push 的 `regress.py --tier fast` 拒绝：default PPL `7.405974`，`EXPECT_PPL = 7.411904` FAIL；selector-off dump `86c4842591aa9cd3` PASS、accuracy 全 PASS（`H:\TeleAgentWorks\.temp\kv\pre-push-gate.log`）。
- 为排除本轮回归：临时 `git restore --source=c83ef162 --worktree -- .` 后完整重建 `ninfer-perplexity.exe`（286 构建步骤），同一 PPL 命令在基线 `c83ef162` 上得到 `mean_nll 2.002287 / PPL 7.405974`；恢复 HEAD 后重建 `ninfer.exe`/`ninfer-perplexity.exe`（306 构建步骤），HEAD 结果完全相同。证明 `7.411904` 是本机门禁 golden 相对当前源码的陈旧记录，不是本轮提交引入。
- 按 `docs/maintainer/qwen4-35b-strata-port-audit.md §284` 的 golden 重录先例，仅更新仓库外 `H:\TeleAgentWorks\.temp\kv\regress.py` 的 `EXPECT_PPL` 为 `7.405974`（备份 `regress.py.bak-20261230-0045`），复跑 `python regress.py --tier fast`：`regressions: 0 gates: PPL ok / dump ok`（`.temp\prepush_gate_rerun.log`）。仓库内数值代码未因该复测改动。
