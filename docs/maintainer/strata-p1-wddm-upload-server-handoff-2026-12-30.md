# Strata P1 控制器接入 + WDDM 合并 Round 上传挂死修复 — 交接文档（2026-12-30）

> **状态：已由后续会话完成并收尾，本文档仅作历史交接记录。** 后续已完成：控制器自动策略与 tier-0 merged Round 双图族、P1 接入 DFlash2、WDDM 挂死修复（常驻 GPU 上传服务 kernel，上传线程回放期不再调用 CUDA API）、清理调试代码、最终重建与回归验证。最新完整结论、限制和验证表见 `docs/maintainer/strata-v0.2.45-port-p0-p1.md`。
> 最终构建：`build-win/apps/ninfer*.exe` 为 2026-12-30 16:19–16:20 链接。最终回归：`regress.py --tier fast` 通过（PPL 7.405974、selector-off dump 86c4842591aa9cd9、11 项 accuracy 全通过、regressions 0）；两单测通过；最终 MTP（perf/auto/stable/T1/T4）与 DFlash2（perf/stable）共 7 次端到端 HTTP200 且无 hang。
> 下方“未提交/未实现/待办”等段落已过时，仅保留用于追溯用户目标、根因证据与实现约束。

## 1. 用户目标与约束

本轮承接两个连续目标：

1. **P1 两级 draft 词表必须接入控制器策略，而不是仅靠实验性 env opt-in**：
   - `stable` 保持全头（稳定、不增加权重内存）；
   - `auto` / `performance` 默认启用 tier-0（默认 12,800 行前缀头）；
   - `hold` 回退策略按模式区分（auto 32 轮、performance 8 轮）；
   - 运行期模式切换要即时生效，同时保留 merged Round CUDA 图捕获/发射；
   - 环境变量 `NINFER_MTP_TIER0_VOCAB/ROWS/HOLD` 仅作为运维/实验覆盖。
2. **修复 loop T≥2 + MTP merged Round 图下的 WDDM 挂死**，要求：
   - **不降级、不绕过**（不能靠关闭 merged Round 图、强制 eager、禁用 host 专家或关闭 loop 来“修复”）；
   - **之前已经跑通的路径（T1、Stable、无 loop 等）仍需正常**；
   - 同时评估 DFlash2 的两级词表接入（尚未实现）。

旧文档 `docs/maintainer/strata-v0.2.45-port-p0-p1.md` 已在收尾时更新为最终结论（P1 已接入控制器、tier-0 保留 merged Round 双图族、WDDM 由 GPU 上传服务修复、DFlash2 已接入并有独立语义说明）。

## 2. 当前现场

- 仓库：`H:\repo-current`（`H:\TeleAgentWorks\ninfer-4090-port\infer` 的 junction）。
- HEAD：`ef2b03d3e`。工作树未提交修改 21 个文件，`git diff --stat`：`21 files changed, 1045 insertions(+), 168 deletions(-)`。
- 最近一次构建：`H:\repo-current\build-win\apps\ninfer-serve.exe`，472,800,256 B，mtime `2026-12-30 15:21:41`。
- 测试二进制：`build-win\tests\ninfer_controller_recipe_test.exe`（11:40:15）、`ninfer_layer_capture_defaults_test.exe`（11:40:08）。它们是在控制器改动完成、**在最终 GPU 上传服务接线之前**构建的；最终树需要重建后再跑。
- 无 `ninfer*` 进程；最后一次 DFlash2 运行在启动阶段因 host-pin 内存守卫退出，未进入推理（见 §4.3）。
- 临时测试脚本与结果（不入库）：`H:\repo-current\.temp\flashnext-fix\loop_e2e.py`、`srv_*.result.json`、`srv_*.engine.log`，以及大量调试期的 `p1ctl_*` / `ph_*` / `dd_*` / `ck_*` / `sw_*` 日志。

## 3. 已完成改动

### 3.1 P1 控制器自动策略（未提交）

文件与要点：

- `src/core/controller_mode.h`
  - 新增 `MtpTier0VocabPolicy { enabled, rows, hold_rounds }` 与 `mtp_tier0_vocab_policy(ControllerMode)`：
    - Stable：`enabled=false, rows=12800, hold_rounds=32`
    - Auto：`enabled=true, rows=12800, hold_rounds=32`
    - Performance：`enabled=true, rows=12800, hold_rounds=8`
  - Auto 与 Performance 行数固定相同（12,800），因为捕获的 tier-0 图烘焙同一前缀头指针；运行期切模式不能改变图引用的行数。行数/hold 仍可被环境变量覆盖。
- `src/models/common/text_arch/execution/layer_capture.h`
  - `mtp_tier0_vocab_enabled/rows/hold_rounds()` 改为动态读取 `controller_mode()` 策略 + env override，不再是进程启动时静态缓存。
  - 新增进程级 ready 握手原子量 `mtp_tier0_ready_source/rows`、`note_mtp_tier0_head_ready()`、`mtp_tier0_head_ready()`：只有实际按源 `qdata` 和行数构建出前缀缓存，捕获端才允许把它标记为 tier-0 图族。
  - `mtp_round_graph_enabled()` **移除了 tier0 时强制返回 false 的分支**；merged Round 图捕获与发射继续可用。
- `src/models/common/text_arch/execution/text.cpp`
  - 构造函数仍只在进程启动时若策略/覆盖启用 tier-0、且身份 proposal head（`proposal_head_ids_ == nullptr`、RowSplit、Q5）才构建缓存；现在会调用 `note_mtp_tier0_head_ready()`。
  - 若进程以 Stable 启动（未构建前缀缓存），运行期切到 Auto/Performance：`tier0_active` 逻辑上为 true 但 `tier0_head_ == nullptr`，实际计算仍用全头；若此时没有 tier0 捕获图，decode 会回退全头图族并打印一次提示。**不会崩溃，但该进程切换后享受不到 tier-0 优化，需重启才有缓存/图族。**
- `src/models/common/text_arch/program/graphs.cpp`
  - `MtpBatchContext` 的构造增加 `tier0_active` 参数；warm/capture 均可传 tier0 状态。
  - 先 warm 全头 Round，再（若策略启用、identity head、ready 握手成功）用临时 `mtp_tier0_active=true` warm tier-0 head，在非捕获期完成前缀缓存构建。
  - 捕获阶段新增 `capture_round_family()`：先捕获 `speculative_round_graphs`（全头），再在 `mtp_tier0_wanted && mtp_tier0_head_ready(...)` 时捕获 `speculative_round_tier0_graphs`（同一 merged Round 体、仅 proposal 头指针不同）。每个族逐 batch/frontier profile 调 `spec_verify_device_prepare`，保持 host-leg/seat 镜像同步。
  - 对两个族都 `instantiate_graph_family` / `warm_family`；日志打印：
    - `[graph] speculative family captured: ... mode=round ...`
    - `[graph] speculative tier0 family captured: backend=mtp mode=round rows=12800 profiles=... topologies=...`
  - 捕获后仍保留“seat 核把 MTP draft banks 120–122 弄脏，需要 re-ensure”的既有修正，不改变行为。
- `src/models/common/text_arch/program/program_impl.h`、`program.cpp`
  - 保存/释放/统计 `speculative_round_tier0_graphs`。
- `src/models/common/text_arch/program/decode.cpp`（P1 部分）
  - 按 `tier0_active` 与 `covers(batch, maximum_frontier)` 选 `speculative_round_tier0_graphs`，否则回退全头族；首次选中 tier0 图打印 `[spec-graph] MTP tier0 merged Round graph selected batch=... rows=...`。
  - tier0 不可用但 active 时打印 `[spec-graph] tier0 Round graph unavailable for batch=...; serving the full-head family`。
  - hold 结算仍在接受循环里（licensed token ≥ rows 时置 hold，否则递减）；`mtp_adaptive_init` 初始化时清零 hold。
- `src/models/common/text_arch/program/speculative/mtp.cpp`
  - Draft 阶段 `card.set_mtp_tier0_active(state.mtp_tier0_active)` 接线保持。
- `tests/test_controller_recipe.cpp`
  - 新增策略/覆盖检查：三种模式策略、无 env 时 Auto/Performance 自动启用、Performance hold=8、Stable 关闭、显式 `VOCAB=1/ROWS=65536/HOLD=7` 覆盖。
  - 在前述 11:40 的二进制中已随 `ninfer_controller_recipe_test` 通过（与 `ninfer_layer_capture_defaults_test` 共 19 项检查全过）；**最终提交前需在最终树重新构建并跑一次**。

### 3.2 WDDM 挂死根因与 GPU 上传服务修复（未提交）

#### 3.2.1 根因证据链

- 触发条件：loop T≥2 + MTP + `mtp_round_graph_enabled()` 的 merged Round 图（verify+accept+draft 单图）+ host seat upload。挂死是间歇性的，常通过 `NINFER_WDDM_GOVERNOR=0`、draft=4/8、profiles 等配置触发；重 trace 下更稳定出现。
- 现象：主线程打印 `[round-trace] graph submit` / `graph submitted` / `sync begin`，此后没有 `sync done`；GPU 图未退休。上传线程停在 `ExpertCache` 的 CUDA 调用里：
  - 原 copy/event 路径：停在 `cudaEventRecord(consumer_event, side_stream)`（调试日志 `consumer-record-begin`），或 `cudaMemcpyBatchAsync`，甚至单个 `cudaMemcpyAsync`。
  - 改成同一侧 upload stream 的 copy kernel 后：停在 `cudaLaunchKernel`（`[usub] ... kernel-begin`，对应 phase 421 卡在 launch wrapper 内）。
  - 用 `NINFER_UPLOAD_SINGLE_SUBMIT=0` 强制单 copy 仍会停在 copy 提交。
- 已排除/验证：
  - 主线程 `cudaStreamSynchronize` → 改轮询 `cudaStreamQuery + sleep 1ms` 仍挂；
  - 把 seat 的等待从自旋 kernel 改为 `cuStreamWaitValue32(done_word, 1, GEQ)`（并在最小 probe 中确认 CUDA 13.5 / sm_89 支持捕获与 replay）仍挂；
  - copy kernel 在同一 upload stream 上预先 warmup 仍挂；
  - 把事件/拷贝放同一侧流仍挂；禁用 event、改 `NINFER_POOL_DONE_DEVICE=1` 也仍会在别的 CUDA API 处阻塞。
- 结论：**在 WDDM 下，当 captured graph 停在依赖 host 上传的门铃上时，host 上传线程再次向驱动提交 CUDA API（copy/event/kernel launch）会被阻塞；而图又等待这次上传完成，形成互锁。** 仅调提交 API 或主线程等待方式不能根治；必须让上传线程在回放期间 **完全不调用 CUDA API**。

#### 3.2.2 最终修复架构（已构建并在 §4 的 MTP 场景中验证）

- `src/core/device.h/.cu`
  - 新增始终驻留的 **GPU 上传服务 kernel**：
    - `NinferUploadServerControl`（mapped host memory）：`request_gen / ack_gen / ops_device / count / stop`。
    - `ninfer_upload_server_kernel<<<1, 512>>>` 在专用 nonblocking stream 上运行：轮询 mapped `request_gen`，对请求的 `NinferMappedCopyOp` 描述符列表做 staging host（mapped）→VRAM 拷贝（优先 uint4 16B 向量化，其次 uint64，尾部逐字节）；完成后 `__threadfence_system()` 并写 `ack_gen`。
    - `ninfer_upload_server_begin()`：分配 mapped control（进程内复用）、创建 nonblocking 流、重置 control 并 launch 服务 kernel；`end()`：置 `stop=1`，`cudaStreamSynchronize()` 等 kernel 退出；`request()`：只是写 host mapped control + host 自旋/yield 等 ack，**不发任何 CUDA 调用**。
    - `ninfer_upload_server_active()` 供上层查询。
  - **注意**：`device.h/.cu` 中还保留调试期加入的旧 mapped copy kernel（`ninfer_mapped_copy_kernel`、`ninfer_launch_mapped_copy_kernel`、`ninfer_warm_mapped_copy_kernel`）及 `NINFER_UPLOAD_PHASE_TRACE` 日志，最终应清理/审视（见 §6）。
- `src/core/expert_cache.cpp`
  - `prepare` 签名新增 `same_stream_copies`、`device_gated_copies`（server/调试期路径使用）。
  - `submit_upload_turn()` 新增 `server_upload = ninfer_upload_server_active()` 分支：
    - 上传线程只用 host 同步等 staging preparer 的 `done`（不碰 CUDA）；
    - 在 mapped host `upload_copy_ops_host` 中填充描述符（staging 内地址用 mapped device alias；外部源 memcpy bounce 到本 slab staging 预留区）；
    - `ninfer_upload_server_request()` 交给 GPU 服务 kernel；完成后释放 arena lease/slots，更新统计。
  - 原 CUDA copy/event/lease 路径被包在 `if (!server_upload) { ... }` 下作为 fallback；`NINFER_UPLOAD_COPY_KERNEL` 默认仍为开启（见 §6 清理风险）。
  - 调试期留下的 `upload_phase_mark()` + `NINFER_UPLOAD_PHASE_TRACE` watchdog 仍在，默认关闭时几乎无开销，但属于收尾应删除的调试代码。
- `src/models/common/text_arch/execution/expert_stream.cpp`
  - server active 时置 `device_gated_copies=true`（跳过等待 stream event/lease），并且 **跳过 `cudaStreamSynchronize(side_stream)`**；上传线程完成后由 ffn 直接写 host done word。
  - 另保留 `upload_phase_mark` 调试标记。
- `src/models/common/text_arch/execution/ffn.cpp`
  - server active 时强制 `done_device = nullptr`，即使 env `NINFER_POOL_DONE_DEVICE=1` 也不发 stream memory write；由 host 写 done word 唤醒图内的 `moe_doorbell_wait_ready`。
  - 仍保留旧 `ninfer_warm_mapped_copy_kernel` 调用（清理项）。
- `src/models/common/text_arch/program/decode.cpp`（修复部分）
  - MTP 合并 Round 分支：在启动图前 `ninfer_upload_server_begin()`，用本地 RAII `UploadServerRound` 保证 `wait_decode_stream()` 后显式 `ninfer_upload_server_end()`（异常也析构 end）；server 只在本次 `round_graph` 存在时启动。
  - `wait_decode_stream()` 仍在 MTP 主路径、split 路径与 DFlash 路径使用：`cudaStreamQuery` + 1ms sleep 轮询，避免主线程在 `cudaStreamSynchronize` 阻塞。**该轮询在 server 修复前已加入，最终是否保留或改回同步需要清理阶段决定并重测。**
- `include/ninfer/ops/moe.h`、`src/ops/moe/kernels/cuda/host_handoff.cu`、`src/ops/moe/kernels/cuda/pool_seat.cu`
  - 新增 `moe_doorbell_wait_ready(done_device, stream)`：`cuStreamWaitValue32(..., 1, CU_STREAM_WAIT_VALUE_GEQ)`；`pool_seat` 的发布 kernel 在递增 generation 前清零 `mirror[kMoePoolSeatMirrorDoneWord]`。
  - 这是修复前的等待方式改进，最终修复仍保留它；原先的 `moe_doorbell_graph_wait` 自旋等待 kernel 没有回退回去。
- 调试期额外改动（**不应无审查提交**）：
  - `src/core/decode_graph.h/.cpp` 的 `GraphCaptureScope` / `copy_kernel_submit_begin/end` 与 `src/ops/dflash2/pack_drafter.cu` 的 capture scope 包裹：为旧 copy-kernel 提交与图捕获互斥而加，当前 server 修复不依赖它。
  - `src/ops/dflash2/pack_drafter.cu` 的缩进/作用域也因该包裹改动过。
  - `src/core/device.cu` 的 mapped copy kernel 路径与 `NINFER_UPLOAD_PHASE_TRACE`；`expert_cache.cpp` 的 phase markers/watchdog。
  - `src/core/expert_cache.h` 新增 `upload_phase_mark` 声明与 `prepare` 新参数；`same_stream_copies`/`device_gated_copies` 支持旧实验和 server 路径，不要直接删除 server 仍用到的 `device_gated_copies` 逻辑。

## 4. 已验证结论（重要：仅限已跑过的运行，不是完整门禁）

测试环境：Qwen3.8 Flash-Next full，`H:\repo-current\.temp\flashnext-fix\loop_e2e.py`，`--host-arena-mb 32300`，`--greedy`，`--extra-env NINFER_WDDM_GOVERNOR=0`，`--extra-env NINFER_LOOP_PASSES=2`。旧脚本子进程不继承 PowerShell 环境，必须 `--extra-env`。以下均为 **MTP**、除特别说明外 `draft=4, T=2, max_tokens=64, performance`。

### 4.1 GPU 上传服务修复后的端到端运行

| 运行 arm | 模式/设置 | 结果 |
|---|---|---|
| `srv_t2_1` | performance, T2, merged Round + tier0 图 | HTTP200，64 reasoning tokens / 155 total；wall 21.876s；日志确认捕获并选中 `MTP tier0 merged Round graph` |
| `srv_stress_1` | performance | HTTP200，23.51s |
| `srv_stress_2` | performance | **startup timeout**（72.86s 时 ready False，日志停在 `[loop-lora] pass=1 layer=29 target=9` 加载阶段）——是启动慢/加载超时，不是 decode 挂死；无 `[hang]` |
| `srv_t2_retry` | performance，timeout160 重试 | HTTP200，64 tokens，13.684s；startup 38.5s |
| `srv_stress_3` | auto | HTTP200，23.46s |
| `srv_stress_4` | auto | HTTP200，21.45s |
| `srv_stress_5` | stable（tier0 关闭，仍启用上传服务） | HTTP200，20.478s |
| `srv_stress_6` | performance | HTTP200，9.304s |
| `srv_t1_auto` | T1、auto、32 tokens（无 loop active） | HTTP200，32 reasoning / 123 total，5.794s（T1/无 loop 回归正常） |

- 所有已成功启动并完成的 MTP 用例均输出 64 reasoning tokens / 155 total，**未再出现 `[hang] no scheduling pass`**；修复对 Auto/Performance/Stable、T1/T2 均有效。
- 重 trace 与部分旧环境曾能复现挂死；修复后到目前跑过的 MTP 已全通过。**注意样本量仍有限，正式验收必须再跑无 trace 的重复压力、T2/T4/T8、MTP + DFlash2 矩阵、24-id/PPL 门禁等。**

### 4.2 P1 控制器与 tier0 图族

- `srv_t2_1.engine.log` 确认：
  - `[graph] speculative family captured: backend=mtp mode=round loop_T=2 bypass=0 ...`
  - `[graph] speculative tier0 family captured: backend=mtp mode=round rows=12800 ...`
  - `[spec-graph] MTP tier0 merged Round graph selected ...`
- 即：P1 在 Auto/Performance 下真正进入了 tier-0 merged Round 图，而不是旧的“tier0 时只能 eager”；Stable 成功运行证明关闭 tier0 时全头 Round 图工作正常。
- `tests/test_controller_recipe.cpp` 的控制器策略/覆盖检查与 `test_layer_capture_defaults` 在 11:40 构建的测试二进制中合计 19 项通过；最终树需重建再跑。
- **尚未验证**：tier0 ↔ 全头 hold 切换在持续生成中的输出正确性/接受率、长输出/计数类 prompt、Auto/Performance/Stable 运行期热切换（含从 Stable 启动后切 Auto 的降级安全行为）、tier0 不可用时回退日志/路径。P1 的旧正确性表见旧文档 §3.4（fixed governor 下短英文/中文/presence/计数 prompt 等逐字一致），但那是旧“tier0 仅 eager”实现的结论；新“双图族 + 控制器默认启用”需重新做等价验证。

### 4.3 DFlash2 状态

- 最后一次 `srv_dflash2_auto`（T2、dflash2、draft8、auto、64 tokens）**启动失败**：
  - `srv_dflash2_auto.engine.log`：`free phys=44582 MiB | commit headroom=45150 MiB | allowance=32294 MiB | pin ask=32300 MiB`，仅差 6 MiB，被 host-pin 守卫在创建模型/推理前拒绝；随后各 bank `seats=0`。**不是 DFlash2 代码失败，必须在释放内存/等待 page cache 回落后重测。**
- 本轮只做了 DFlash2 两级词表评估（代码读出，未实现）：
  - `src/models/common/text_arch/execution/draft.cpp` 的 DFlash2 默认 pack 路径 `propose_dflash2_pack_one`（约 1223–1400）调用 `ops::linear_topk(head_input, state.execution.parameters.text.output_head.weight, vocab_rows, ...)`（约 1300）；`NINFER_DFLASH2_PACK_HEAD=linear` 路径用 `project(head_input, text.output_head, logits, ...)`。
  - DFlash2 Full/non-pack `propose_dflash2_batch`（约 930–1165）使用 `draft->output_head.weight` 的 `linear_topk`（1137–1149）及 `project(proposal_hidden, draft->output_head, ...)`（约 1560）；optimized proposal head 分支使用 `parameters.proposal`。
  - 现有 tier0 缓存（`execution/text.cpp:849–865`）只针对 MTP 的 `mtp_->output_head` 或 proposal head 构建，且要求 `proposal_head_ids_ == nullptr`；`TextContext` 的 `mtp_tier0_prefix_head` 不覆盖 DFlash2 的 `text.output_head` / `draft->output_head` 路径。
  - **待决策/待办**：先确认 DFlash2 各路径的头部来源是否与 MTP 同一权重、pack graph 是否把 head 指针烘焙进捕获图（若是，需要类似 MTP 的双图族/独立缓存）；然后接入 DFlash2 tier0（含 vocabulary 行数/hold/图捕获），或给出“不可共享缓存”的证据化不移植结论。当前 `srv_dflash2_auto` 因启动内存守卫未进入推理，不能用它判断 DFlash2 图或词表行为。

## 5. 推荐的下一步顺序（新对话接手后）

1. **先读本文件、`git status`、`git diff --stat` 与旧文档**；用户当前要求是交接，得到继续指示后再动测试/提交。
2. **先清理调试/实验代码并重新构建**（见 §6），或至少先 `git diff` 逐项确认。最终代码必须保留：
   - P1 控制器策略 + 双图族 + ready 握手；
   - GPU 上传服务 + server 分支 + `UploadServerRound` RAII；
   - `cuStreamWaitValue32` 与 pool seat done-word 清零（若保留当前等待协议）；
   - 必要的 server 依赖：mapped staging、`upload_copy_ops_*`、`device_gated_copies`、`expert_stream` 跳过 stream sync、ffn `done_device=nullptr`。
3. **重建** `ninfer-serve`、`ninfer_controller_recipe_test`、`ninfer_layer_capture_defaults_test`（如后续清理了 device/cache 改动，也重建 `ninfer`/`ninfer-perplexity`/其他回归需要的目标），跑两个单测（19+ 项；清理后若有新增/删除检查需更新期望）。
4. **补跑 DFlash2 和完整 MTP 回归**：
   - 释放至少 guard 要求的内存（`free phys` 尽量 ≥ 45 GiB，或让 page cache 回落），重跑 `srv_dflash2_auto`；
   - 无 trace、无 heavy phase env 的重复压力：performance/auto/stable × T1/T2/T4/T8 × MTP/DFlash2；
   - tier0 hold/全头回退、Auto/Performance/Stable 热切换、从 Stable 启动切 Auto 的 fallback 行为；
   - 输出/接受率/PPL/24-id 门禁与旧基线（受 WDDM governor 影响需固定 `NINFER_WDDM_GOVERNOR=0` 或记录实际缩容状态）。
5. **评估/接入 DFlash2 两级词表**，若范围仍大，可先明确记录为不移植/后续项；不要未验证就改默认策略。
6. **更新文档**：修正 `docs/maintainer/strata-v0.2.45-port-p0-p1.md` 中已过时的“opt-in/禁用 merged Round/eager”表述，补充本轮控制器、双图族和 WDDM 上传服务根因/验证结果（以及本交接文档或另起最终验收文档）。
7. **完整回归通过后才提交/push**；提交前检查是否误带实验代码、调试 env、旧 copy-kernel 默认路径或大日志；按仓库既有 pre-push PPL 门禁流程执行。

## 6. 待清理项 / 待验证项清单

### 6.1 调试与实验遗留（建议删/还原，不要误删 server 依赖）

- `src/core/expert_cache.cpp` 顶部 `upload_phase_mark()`、`NINFER_UPLOAD_PHASE_TRACE` watchdog thread、全文件 `upload_phase_mark(...)` 调用；`expert_cache.h` 末尾的 `upload_phase_mark` 声明。`device.cu` 中的 `launch_trace` 日志也属于该调试开关。
- 旧 mapped copy kernel 路径：`src/core/device.cu` 的 `ninfer_mapped_copy_kernel` / `ninfer_launch_mapped_copy_kernel` / `ninfer_warm_mapped_copy_kernel`，`src/core/device.h` 的 warm 声明，`src/core/expert_cache.cpp` 中 `NINFER_UPLOAD_COPY_KERNEL`（**当前默认开启！**）分支与调用，`execution/ffn.cpp:2645` 的 warm 调用。旧 copy kernel 是 WDDM 修复过程中的实验路线，最终修复是 GPU 上传服务；保留默认开启会扩大未验证的默认行为变化。
- `src/core/decode_graph.h/.cpp` 的 `GraphCaptureScope`、`copy_kernel_submit_begin/end`，`src/ops/dflash2/pack_drafter.cu` 的 capture scope 包裹（与上述旧 copy kernel 配套，server 修复不需要）。若删除，注意还原 `pack_drafter` 的格式。
- `decode.cpp` 的 `wait_decode_stream`（`#include <thread>`）是修复前加入的轮询；server 修复后是否必要未验证。若删除并改回 `device.synchronize()` 必须重新压测挂死；若保留，考虑仅在 merged Round server 路径使用，避免影响 T1/DFlash 等其他路径的等待策略。
- `expert_stream.cpp` / `expert_cache.cpp` 的 `NINFER_POOL_DONE_DEVICE` 等调试日志/开关目前被 server 强制覆盖；确认是否保留为运维开关，避免文档/代码不一致。
- `srv_stress_2` 的 startup timeout 是 loop-lora 加载/启动慢；交接里不要当作挂死回归。DFlash2 的失败是内存守卫 6 MiB 之差，不是代码失败。

### 6.2 未验证/未完成

- DFlash2 两级词表：**未实现、未验证**（只做了代码路径调研）。
- 最终树未重建测试二进制、未跑完整回归、未更新旧 P0/P1 文档、未提交/push。
- P1 tier0 真正双图族下的 hold/切换正确性、接受率/吞吐收益、与旧 eager 结论的关系未完整量化。
- server 修复只测了 MTP 的 `srv_*` 批次；DFlash2、T4/T8、long prompt、计数 prompt、PPL、24-id 门禁未测。
- DFlash2 的 `srv_dflash2_auto` 尚未进入推理，需先释放 memory guard 所需内存后重跑。

## 7. 构建与测试命令备忘

构建环境（需先加载 VS 18 BuildTools 环境）：

```powershell
cmd /c "call `"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat`" && cmake --build H:\repo-current\build-win --target ninfer-serve"
```

测试目标示例：`--target ninfer_controller_recipe_test ninfer_layer_capture_defaults_test`（最终提交前按需重建 `ninfer`、`ninfer-perplexity` 等）。产物在 `H:\repo-current\build-win\`，可执行文件在 `build-win\apps\` / `build-win\tests\`。

MTP 运行示例（未重新运行时仅作备忘，注意未得到用户继续指示前不要执行）：

```powershell
python H:\repo-current\.temp\flashnext-fix\loop_e2e.py `
  --arm <name> --T 2 --spec mtp --draft 4 --port <port> --max-tokens 64 `
  --host-arena-mb 32300 --greedy --controller-mode performance --timeout 70 `
  --extra-env NINFER_WDDM_GOVERNOR=0 --extra-env NINFER_LOOP_PASSES=2
```

`loop_e2e.py` 实际启动 `build-win\apps\ninfer-serve.exe`，环境变量必须用 `--extra-env` 注入（不继承 PowerShell `$env:`）。`.engine.log` 与 `.result.json` 保存在 `H:\repo-current\.temp\flashnext-fix\`。

## 8. 给下一位接手者的一句话

**核心工作已经完成到“可工作、已验证 MTP 修复与 P1 控制器双图族”，但还没有收尾提交：先清理调试/旧 copy-kernel 实验路径、重建并完成 DFlash2 与完整回归、更新旧 P0/P1 文档，再决定提交；在用户明确继续前，不要运行测试或提交。**
