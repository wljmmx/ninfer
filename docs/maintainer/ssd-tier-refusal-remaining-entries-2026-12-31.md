# task-47：SSD grow 拒绝剩余入口（admission / capture / pause / adopt / finish）

日期：2026-12-31
基线：HEAD `542d10ced`（task-44 已随 `8f727f4e7` 合入）。
写范围：`src/runtime/engine/engine_core.h`、`src/models/common/text_arch/program/**`、`docs/maintainer`。
本轮**未**改 `kv_stream_host_tier.*`、`serve/**`、`include/**`；**未跑 GPU / ninja 全量构建 / serve 联调，未提交、未部署**。
工作树里同时有其它任务（tree16/PLE、qsa_layer 等）的未提交改动，本文件只记录以上三个路径的改动。

## 1. 覆盖范围（所有会抛 `KvStreamHostSsdRefused` 的调用链）

宿主侧只有 `KvStreamHostTier::reserve_backing_growth()` 抛该异常，入口与处理现状：

| 触发点 | 调用链 | 本轮后的处理 |
|---|---|---|
| `flush_block` | `QsaStreamRuntime::copy_checkpoint_row_kv_to` | 见下面 4 条调用链 |
| 同上 | `qsa_layer` host-tier prepare（decode/prefill/replay/control 执行） | 既有 decode/prefill/replay/control/merged typed catch → `handle_ssd_backing_refusal` |
| 同上 | `publish_capture`（`capture.cpp:574`） | 在 `poll_context()` 内 → task-44 的 `progress_context_transaction` catch |
| 同上 | `detach_checkpoint`（`pause.cpp:80`） | **finish**：新 `FinishResult.error` → Engine 请求级失败；**start_pause**：新 catch；**commit**：走既有 decode/prefill typed catch |
| 同上 | `export_checkpoint`（`checkpoint_export.cpp:267`，经 `publish_to_cache`） | **active capture 的 poll 之后发布**：新 catch；**finish 发布**：既有 `try/catch(std::exception)` 跳过缓存导出；`store_checkpoint_in_tier`/`dump_exported_checkpoint` 诊断路径在 `poll_context`/`start_binding` 内，分别由 poll catch / admission catch 覆盖 |
| `write_backing_block` | `copy_checkpoint_row_kv_from`（`binding.cpp` complete_binding 恢复） | `poll_context()` 内 → poll catch；`start_binding` 内的恢复走新 admission catch |
| `evict` | `pin_blocks`（decode/prefill 等执行） | 既有 typed catch |
| `flush_all` | `drop_window_mappings` | task-57：每层 `try_drop_window_mappings()`，拒绝保留该层映射并返回 false；recapture 保持 eager（见 §7） |
| `resize_window` | `QsaStreamRuntime::resize_window` | 未新增（idle resize 路径，见 §5） |

## 2. Engine 改动（`src/runtime/engine/engine_core.h`）

### 2.1 请求级处理的基础设施

- `:6328` 新增私有 `struct SsdRefusalCleanupFailed final : std::exception`。当某处的
  `handle_ssd_backing_refusal()` 返回 false（Program 侧无法恢复一致）或找不到可归属的请求时，
  catch 里抛这个**不是** `KvStreamHostSsdRefused` 的异常：外层任何请求级 typed catch 都不会再把它
  归属到别的请求，它直达 worker 主循环的 `catch (...)`（`:9337` 附近）→
  `log_worker_failure` + `fail_all_locked`。日志会打出
  `NInfer worker failed: SSD backing growth refusal could not be cleaned up at request level | ...`。
- 原有 5 处 typed catch（control / decode / merged advance / merged commit / single prefill）里的
  `throw;` 改为 `throw SsdRefusalCleanupFailed{};`，其余逻辑不变。
- `handle_ssd_backing_refusal()`（`:6351`）语义不变：清 pending、解 context 事务、abort 序列、
  `complete_error(Unavailable("SSD backing growth refused: " + what))` → serve 映射 HTTP 503。

### 2.2 补齐的入口

| 位置 | 入口 | 处理 |
|---|---|---|
| `:2194` `reserve_active_capture()` | `start_capture`（Capture context 事务） | typed catch → 置 `capture_pending=false` → `handle_ssd_backing_refusal`；调用方（commit_pending / resolve_prefill_progress / replay / 主循环）继续；helper 失败抛 `SsdRefusalCleanupFailed` |
| `:7360` `reserve_resident_units()` | `prepare_semantic_capture`（`prepare_capture` 循环、`recycle_input`、`host_victims`、`reclaim`） | 调用点包 typed catch；先持有 `capture_request` shared_ptr（`complete_error` 会清 `slots_[lane]`），失败后 `runnable_units_[*prefill]=false` |
| `:6455` `pause_resident()` | `start_pause`（detach_checkpoint 导出快照） | typed catch 后 `call.finish(failed_timing)` → `handle_ssd_backing_refusal` → 返回 true（victim 已离开 lane）。调用方：`reserve_resident_units` 的 pause 回退、`try_admit_one` restoring 的 preemption、`advance_loop_switch`、`reclaim` 的 `pause_reclaim_victim` |
| `:6552` `try_admit_one()` 的候选循环 | admission：`candidates` / `prepare_source` / `start_binding`（含恢复）/ `reclaim` | 整个候选体包 typed catch：若存在 context 事务，仅当 `context_transaction_lane()` 等于本次 `lane` 时 `abort_context_transaction()`（其它情况不可安全归属 → fail-all）；清 `materializing_`（若已是本请求）、erase `pending_`/`paused_`、`complete_error(Unavailable)`、reset `admission_decision_`、`admission_deferred_=true`、`request_admission_check()`、返回 true。`fail_binding` 不再把 typed refusal 当成 vision 上传失败，而是转抛给该 catch 统一处理 |
| `:6074` `progress_context_transaction()` 绑定完成后的 adopt | `resources_.adopt()` / `release_source()` | 先把 `request->lane`/`sequence` 落定（binding 已在 poll 内完成），再包 typed catch。此时 `materializing_` 已被 move-from，catch 里显式 reset；→ helper → 返回 true。注：`adopt()` 目前只 prune/release，不 flush QSA，属于防御性覆盖 |
| `:6191` `progress_context_transaction()` capture 完成后的发布 | `resources_.publish()` / `publish_to_cache()`（内部 `export_checkpoint` 会 `flush_block`） | typed catch → `context_owner_.reset()` → helper → 返回 true（请求以 503 失败）。捕获事务已在 poll 内关闭；已 publish 的 checkpoint 仍由资源管理器持有并按常规 prune |
| `:1550` `settle_terminal_requests()` 的 finish | `Program::finish()` 内 `detach_checkpoint` 的 QSA flush | 见 §3；typed refusal → helper → `changed=true; continue`，不再 `throw logic_error("terminal native sequence could not finish")` 触发 fail-all |

## 3. Program 改动（`src/models/common/text_arch/program/**`）

### 3.1 `detach_checkpoint()` 的异常安全（`transactions/pause.cpp:29`）

原顺序：`reserve_checkpoint()` → `freeze()` → `retain_checkpoint_reference()` → fork 清理 → **QSA
sidecar 复制（`copy_checkpoint_row_kv_to` → `flush_block`，唯一会抛 typed refusal 的步骤）** →
loop sidecar → deactivate 地址 → 写 `checkpoints[slot].value`。在 QSA 复制处抛出时，checkpoint
slot 已 reserved、state 已 freeze 且多持有一个 checkpoint reference，会泄漏并可能卡住后续请求。

新顺序：先检查是否有空闲 checkpoint slot（无则按原 probe 返回 `nullopt`，**不**触碰 stream），
再构造 QSA sidecar，之后才做 `reserve_checkpoint()`/`freeze()`/`retain...`/fork 清理/deactivate。
因此 typed refusal 发生在任何状态变更之前：lane/state store/checkpoint 目录保持原样，Engine 的
`abort(sequence)` 能干净清掉该 lane。`reserve_checkpoint()` 仍保留了失败分支作为防御。

### 3.2 `FinishResult.error` 与 `finish()`（`program.h:543`、`transactions/commit.cpp:558`）

`ProgramImpl::finish()` 是 `noexcept`，原 `catch (...) { clear_lane(...); }` 把 finish 时
`detach_checkpoint` 的 typed refusal 吞成 `status=InvariantMismatch`。Engine 见到非 Consumed
一律抛 `logic_error("terminal native sequence could not finish")` → fail-all。
现 `FinishResult` 新增 `std::exception_ptr error;`（默认空），`finish()` 在 catch 里
`out.error = std::current_exception()` 后照旧 `clear_lane`；Engine 检查 `error`，typed refusal
走请求级失败，其它异常保持原有 fail-all 行为。`finish()` 的调用方只有 Engine 与该结构体的
既有测试字段读取，新增尾部成员不破坏聚合初始化。

## 4. `checkpoints.cpp` 的 raw `backend_frontier` 审计

`checkpoints.cpp` 已无 raw 记账用法：

- `:107-109` `refresh_history_requirements()` 用 `checkpoint_backend_requirement(mtp, frontier, stored)`；
- `:626`、`:687`、`:751-752` 三处记账（`checkpoint_footprint` / `checkpoint_summary` /
  `host_bytes_released`）用 `checkpoint_backend_coverage(...)`（= `checkpoint_backend_requirement`）。

其它文件中的 `backend_frontier` 字段使用（`planning/source.cpp:228`、
`transactions/capture.cpp:102`、`transactions/binding.cpp:331`）本身已按 MTP `frontier - 1`
推导，`reclaim.cpp:1126` 经 `reclaim_record_backend_frontier` 使用 helper；不是残留的 raw 记账。
本轮未改记账逻辑，重新跑了两个 host 测试（见 §5）。

## 5. 编译 / 测试与未做项

- g++（MinGW 16.2）`-std=c++20 -Wall -Wextra -fsyntax-only -I src -I include -I third_party -I <CUDA 13.5 include>`：
  `src/runtime/engine/engine.cpp`（含 `engine_core.h`）与 `program/transactions/commit.cpp`、
  `program/transactions/pause.cpp`、`program/program.cpp`、`program/storage/checkpoints.cpp` 均 exit 0。
- MSVC `cl /std:c++20 /utf-8 /W4 /EHsc /Zs /DNOMINMAX /DWIN32_LEAN_AND_MEAN /D_CRT_SECURE_NO_WARNINGS`
  （`/I src /I include /I third_party /I <CUDA include>`）：`engine.cpp`、`commit.cpp`、`pause.cpp`、
  `program.cpp` 无 error。
- host 测试（重跑）：`tests/runtime/test_checkpoint_accounting.cpp`（C++20 `-Werror`）→
  `checkpoint_accounting: ALL PASS`；`tests/runtime/test_checkpoint_backend_requirement.cpp`
  （C++17 `-Werror`）→ `checkpoint_backend_requirement: ALL PASS`。
- 未新增独立 host 单测：本轮改动全部是 Engine/Program 的异常路径，触发需要带 device 状态、
  QSA stream runtime 与 checkpoint 目录（GPU 测试面）；已用 g++/MSVC 编译检查与既有 host 测试覆盖。
- **未做**：GPU 运行、ninja 全量构建、serve 联调（按约束由 lead 执行）。

### 残余风险

- idle QSA 窗口/槽位 resize 与 recapture 的 typed refusal 已由 task-57 处理（见 §7）；旧窗口/映射
  由 `KvStreamHostTier::resize_window` 的“先预留全部 evicted 增长、再改 live window”与
  `QsaStreamRuntime::resize_capacity` 的逐层回滚保证。resize 失败时此前已释放的 graph 由
  `resize_qsa_stream_capacity_checked` 在旧几何下重捕获；若 recapture 的 flush 也拒绝则保持 eager
  并由既有 idle retry 路径重试（不会 fail-all，但 graph 路径会暂时退化为 eager）。
- `try_admit_one` 候选 catch 依赖“进入候选循环时无 context 事务，且唯一可能在 throw 前打开的
  事务是本次 `start_binding` 的 Bind 事务”；若未来有代码在候选循环内为别的 lane 打开事务并在
  持有期间抛 typed refusal，会按 fail-all 处理（已用 lane 比对防误杀；不是请求级误归属）。
- 诊断开关路径 `store_checkpoint_in_tier` / `dump_exported_checkpoint` 已由 task-57 各自捕获 typed
  refusal 并跳过该诊断（见 §7）。
- `finish()` 内除 typed refusal 之外的其它异常依旧 fail-all（保持原行为）。
- 本轮未跑 GPU，以上“预期行为”尚未在设备上实证。

## 6. serve 级 sparse-hook GPU 验证（lead 执行）

与 task-44 文档同一套步骤，本轮补齐后的覆盖更广（prefill/decode demand evict、capture 完成后的
导出、finish 导出、pause 快照导出均会请求级 503 而非杀 worker）。要点：

- 构建：`cmake --build build-win --target ninfer-serve -j 4`
- 环境：`NINFER_QSA_HOST_TIER_SPARSE=1`、`NINFER_QSA_SSD_GROW_REFUSE_AFTER=64`、
  `NINFER_QSA_HOST_TIER_WINDOW=4096`
- serve：`build-win\apps\ninfer-serve.exe <q4native.ninfer> --host 127.0.0.1 --port 18261 --model-id qwen4-35b-a3b --max-context 262144 --max-concurrency 2 --max-pending-requests 16 --prefill-chunk 4096 --kv-dtype rk4v4 --kv-capacity auto --kv-residency-slack-mib auto --kv-evict auto --controller-mode auto --preserve-thinking --default-max-tokens 8 --log-stats-interval-ms 0 --no-prefix-reuse --greedy --spec none`，stderr 收进 `server.err`。
  启动日志确认 `[qsa-tier] backing=file ... sparse=1`（`sparse=0` 则跳过）。
- 请求 1：约 26K token 的长 user prompt（`('The quick brown fox jumps over the lazy dog. ' * 2600)`），
  `max_completion_tokens=8` → 预期 **HTTP 503**，body `error.code="service_unavailable"`、
  `message` 含 `SSD backing growth refused: kv stream host tier: sparse backing grow refused (...)`；
  `server.err` 有 `[qsa-tier] backing grow refused store=qsa reason=free_low need_mib=... what=...`。
  若 prompt 较短（< 窗口 16384 token 但 > 64 个 4-token 块），拒绝会落在 prompt-frontier capture
  完成（`publish_capture`）或 finish（`detach_checkpoint`）的导出 flush，同样 503。
- 请求 2：短请求（如 `"Say hi."`，`max_completion_tokens=4`）→ 预期 **200**；
  `GET /control/state` → 200；`Select-String server.err,server.log -Pattern "NInfer worker failed:"` 无匹配。
- 对照臂：不设 `NINFER_QSA_SSD_GROW_REFUSE_AFTER`（或 `NINFER_QSA_HOST_TIER_SPARSE=0`）→ 同一长
  prompt 返回 200。

完整 PowerShell 片段见
`docs/maintainer/ssd-tier-commit-refusal-and-checkpoint-accounting-2026-12-31.md` §4（端口、请求函数与日志检查一致）。

## 7. task-57：idle QSA resize / 诊断导出 / graph recapture 的 SSD 拒绝收尾

基线 `1630c2efb`（工作树干净）。写范围：`engine_core.h`、`engine.cpp`、`program/**`、
`state/qsa_stream_runtime.*`、`docs/maintainer`。**未改** `kv_stream_host_tier.*`、`serve/**`、
`include/**`；未跑 GPU / ninja / serve。

### 7.1 复查结论：哪些原本已经安全、哪些是真缺口

- `apply_pending_qsa_resize()`、`apply_state_profile_qsa_resize()`、WDDM recovery 的
  `restore_qsa` 三处**已有 `catch (const std::exception&)`**。typed refusal 是 `std::runtime_error`
  派生，所以 worker 的 idle 调用点本来就不会 fail-all；真正的缺口是语义：`resize_qsa_stream_capacity_checked()`
  在 `Program::resize_qsa_stream_capacity()` 抛出后没有释放后状态收尾（graph 已释放、本次
  resize 失败），调用方只能走通用异常日志/退避；公开 `Engine::resize_qsa_stream_capacity()`
  则直接把异常抛给调用者而不是“返回原 geometry”。
- `resize_window`（`KvStreamHostTier`）在稀疏模式下先对全部 evicted block 调
  `reserve_backing_growth(..., "resize_window")`，拒绝时释放 replacement 对象并 rethrow，live window
  未变；`QsaStreamRuntime::resize_capacity()` 对已改 window 的层逐层回滚（回滚方向 evicted 为空，
  不会再次触发增长预留），slot state 在窗口全部成功后才替换。因此 typed refusal 时旧窗口/映射/
  slot 数保持不变——底层已保证。
- `Program::recapture_decode_graphs_for_memory()` 本身 `noexcept` 且内部 `catch (std::exception)`；
  其 `qsa->drop_host_tier_window_mappings()`（`flush_all` → `reserve_backing_growth`）若抛 typed
  refusal 原本会被通用 catch 转成 `recapture failed ... eager until restart`，worker 不退出但归因
  不清，且 `prepare_graphs()` 里的 drop 也走抛异常路径。
- `verify_import_round_trip/rollback` 里 `export_checkpoint` 的调用在 `context_transaction.cpp:280`
  已有 `try/catch (std::exception)` 包裹，安全；`import_checkpoint_current_layout` 在 admission 的
  `prepare_source`/candidates 内，由 task-47 的候选循环 typed catch 覆盖。
- 其余抛点复查：`qsa_layer`/`decode.cpp` 的 `pin_blocks`/`flush_block` 在执行路径（任务 44/47 的
  typed catch）；`copy_checkpoint_row_kv_to/from` 的导出/恢复调用方已由任务 44/47 覆盖。

### 7.2 修改

- `engine_core.h` `resize_qsa_stream_capacity_checked()`（`:2722` 起，catch 在 `:2726`）：`Program::resize_qsa_stream_capacity()`
  包 `catch (const KvStreamHostSsdRefused& refusal)`：
  - `++qsa_resize_ssd_refusals_`（新原子计数，`:9620`；公开快照
    `qsa_resize_ssd_refusal_snapshot()` 在 `:6058` 附近）；
  - 日志 `[qsa-tier] resize refused: sparse SSD backing growth refused (...); keeping previous QSA
    geometry slots=<old> window=<old> (target slots=<target> window=<target>)`；
  - 在旧几何下调用 `recapture_decode_graphs_for_memory()` 并 `note_recapture_pending_if_released()`、
    `refresh_device_free_sample_after_resize()`（recapture 内部已 noexcept，若其 flush 也被拒绝则
    记录 `decode graph recapture deferred ...` 并保持 eager+重试）；
  - 返回 `program.qsa_stream_capacity()` 的 before==after 原 geometry，并置新字段
    `QsaStreamResizeReport::refused_ssd = true`（`program.h:608`）。不更新
    `qsa_baseline_slots_/window`。
- 三个 idle 调用方识别 `report.refused_ssd`：
  - `apply_pending_qsa_resize()`（`:2907`）：设置既有 backoff（`max(5000, wddm_sample_ms_*25)`）并打
    `[ctl] qsa host tier resize deferred/refused: sparse SSD backing refused growth ...`；
  - `apply_state_profile_qsa_resize()`（`:3356`）：`++state_profile_qsa_failures_`、按既有
    `qsa_state_profile_retry_delay_ms()` 指数退避并打 `[state-profile] QSA resize refused ...`；
  - WDDM recovery `restore_qsa`（`:5601`）：`wddm_note_recovery_failure("restore QSA host tier",
    "sparse SSD backing refused growth; previous QSA geometry kept ...")`。
- `engine.cpp` `Engine::tier_policy_fallbacks()`（`:1168-1176`）：当
  `core->qsa_resize_ssd_refusal_snapshot() > 0` 时追加去重 token `qsa_resize_ssd_refused`（只在真实
  发生拒绝后出现；`/control/state.tiers.policy.fallbacks` 可见）。原 `ssd_qsa_backing_grow_refused`
  仍由 host tier 的 growth refusal 计数触发。
- `qsa_stream_runtime.h/.cpp` `QsaStreamRuntime::drop_host_tier_window_mappings()` 改为
  `[[nodiscard]] bool`：逐层调用非抛的 `KvStreamHostTier::try_drop_window_mappings()`；某层因稀疏
  SSD 增长拒绝而 flush 失败时保留该层 window mapping（dirty 数据不动），继续处理其余层，返回
  false，并打 `[qsa-stream] drop_host_tier_window_mappings refused layer=<i>: ...`。
- `program.cpp` `recapture_decode_graphs_impl()`（`:755` 起）：drop 返回 false 时 `clear_all()`、
  `decode_graphs_released = true`、清 CUDA last error、打
  `[<tag>] decode graph recapture deferred: QSA host-tier flush refused ... window mappings kept (eager
  until headroom returns)` 并返回 false（不再落入通用 recapture failed 日志）。
- `graphs.cpp` `prepare_graphs()`（`:319`）：drop 返回 false 时直接 return（拒绝 capture dry run，
  保持 eager）；启动构造时 window 为空，不触发。
- `context_transaction.cpp`：`store_checkpoint_in_tier` / `dump_exported_checkpoint` 的
  `export_checkpoint(handle)` 各自包 `try/catch (const KvStreamHostSsdRefused&)`：打
  `[ckpt] tier store skipped: sparse SSD backing growth refused (...)` /
  `[ckpt] export skipped: sparse SSD backing growth refused (...)` 并返回 `nullopt`（跳过该诊断），
  新增 include `ops/softmax_attention/qsa/kv_stream_host_tier.h`。

### 7.3 编译 / 测试

- g++ `-std=c++20 -Wall -Wextra -fsyntax-only -I src -I include -I third_party -I <CUDA 13.5 include>`：
  `engine.cpp`、`qsa_stream_runtime.cpp`、`program.cpp`、`graphs.cpp`、`context_transaction.cpp` 全部 exit 0。
- MSVC `cl /std:c++20 /utf-8 /W4 /EHsc /Zs /DNOMINMAX /DWIN32_LEAN_AND_MEAN /D_CRT_SECURE_NO_WARNINGS`：
  上述 5 个 TU 无 error。
- host 测试重跑：`test_checkpoint_accounting` → `ALL PASS`；`test_checkpoint_backend_requirement` → `ALL PASS`。
- 未新增独立 host 单测（resize/recapture 需要真实 QSA stream runtime + 稀疏 SSD 文件）；
  `tests/ops/softmax_attention/qsa/test_qsa_stream_host_tier.cpp` 未在无 GPU 环境运行。
- **未做**：GPU 运行、ninja 全量构建、serve 联调（由 lead 执行）。

### 7.4 残余风险

- resize 失败发生在 `qsa_geometry_change` / `drop_retained_context` 之后时，retained context/prefix
  已被 `resources_.release_all()` 丢弃（不可逆的缓存损失，不影响正确性）；随后 resize 被拒绝、旧
  geometry 保留。日志能区分该顺序。
- 失败路径上的 recapture 若因同一稀疏 SSD 拒绝（drop window 的 flush）再次失败，会进入
  “eager until headroom returns + idle retry”，不再是 graph 模式；这是有意的安全退化。
- `QsaStreamRuntime::drop_host_tier_window_mappings()` 只对 typed refusal 非抛；其它异常
  （CUDA sync/分配失败）仍抛出，recapture 的通用 `catch (std::exception)` 照旧兜底。
- `resize_capacity` 在回滚某层失败（非 typed，如 bad_alloc/cuda 错误）时仅打印
  `resize rollback failed`，与改动前一致，不在本轮范围。

### 7.5 lead 的 GPU 验证命令

1) 回归主验证（与 §6 相同，确认本次改动未破坏 503/200 行为）：
   `cmake --build build-win --target ninfer-serve -j 4`；env
   `NINFER_QSA_HOST_TIER_SPARSE=1`、`NINFER_QSA_SSD_GROW_REFUSE_AFTER=64`、
   `NINFER_QSA_HOST_TIER_WINDOW=4096`；serve 参数同 §6；长 prompt 首请求 503（body 含
   `SSD backing growth refused`），短请求 200，stderr 无 `NInfer worker failed:`。
2) resize 拒绝观察：resize 没有 serve 控制端点（`Engine::resize_qsa_stream_capacity()` 是公开 API，
   仅由 state-profile / WDDM pressure-recovery 在 idle 时自动触发）。在 C4/C8 state-profile 或
   WDDM 压力恢复会触发 QSA 窗口缩放的运行下（`--controller-mode auto`，先让请求把 window 映射
   满 dirty 块，且 hook `N=64` 使 flush 超阈值），在 server.err 中查找：
   - `[qsa-tier] resize refused: sparse SSD backing growth refused`（旧 geometry 保留），以及
     `[ctl] qsa host tier resize deferred/refused: sparse SSD backing refused growth` /
     `[state-profile] QSA resize refused` / `[wddm-governor] recovery ... sparse SSD backing refused`；
   - `GET /control/state` → `tiers.policy.fallbacks` 含 `ssd_qsa_backing_grow_refused` 和
     `qsa_resize_ssd_refused`；
   - 随后短请求 200，stderr 无 `NInfer worker failed:`；`/control/state.tiers.qsa_slots` 保持旧值。
   若需要确定性直接触发，可在 GPU 测试进程里构造 `ninfer::Engine`（参考
   `tests/models/qwen3_5/test_engine_resize_under_load.cpp` 的 options 写法），在一条请求映射过
   window 后调用 `engine.resize_qsa_stream_capacity(<缩小后的 slots>, <缩小后的 window>)`，预期返回
   before==after 的原 geometry（不抛异常），日志同上，之后 `engine.qsa_stream_capacity()` 与请求
   继续可用。
3) graph recapture 拒绝观察：失败/成功 resize 后的 recapture 在 server.err 打出
   `[<tag>] decode graph recapture deferred: QSA host-tier flush refused ...` 或
   `[qsa-stream] drop_host_tier_window_mappings refused layer=`；不应出现 `NInfer worker failed:`。

## 8. task-61：idle resize 拒绝的纯逻辑 host 测试（round 7，基线 fec02c583）

本轮把 task-57 的 idle QSA resize 拒绝决策抽成 `engine_core.h` 顶部的纯 inline 命名空间
`ninfer::runtime::qsa_resize_ssd`（不依赖 Device/CUDA 调用），Engine 的真实路径改为调用这些
helper，确定性 host 单测直接覆盖同一代码：

- `kFallbackToken = "qsa_resize_ssd_refused"`、`append_policy_fallback(out, refusal_count)`：
  仅 `refusal_count > 0` 时追加、对已有 token 去重、保留既有顺序。`engine.cpp`
  `Engine::tier_policy_fallbacks()` 改用该 helper（`core->qsa_resize_ssd_refusal_snapshot()` 为
  live 计数；0 不发布）。
- `refused_report(current)`：以 `Program::qsa_stream_capacity()` 的当前几何构造拒绝报告——强制
  所有 before/after 成对相等（slots、window min/max、slot bytes），`refused_ssd = enabled`（disabled
  runtime 不报告拒绝）。Engine catch 改为 `report = qsa_resize_ssd::refused_report(...)`。
- `refusal_recovery_plan()`：`keep_current_geometry=true`、`update_settled_baseline=false`、
  `recapture_decode_graphs=true`、`note_recapture_pending_if_released=true`、
  `refresh_device_free_sample=true`、`report_as_refused=true`、`escalate_to_fail_all=false`。
  Engine catch 按该 plan 在旧几何下 recapture、把失败交给 pending retry、刷新 free sample，并在
  `escalate_to_fail_all`（恒 false）时才会抛异常；正常路径绝不进 worker fail-all。
- `refusal_backoff_until_ms(now, sample_ms) = now + max(5000, sample_ms*25)`：`apply_pending_qsa_resize`
  的 refused 分支和既有 `catch(std::exception)` 分支统一调用。
- `next_state_profile_failures(n)`：state-profile refused 分支的失败计数 +1，继续走既有
  `qsa_state_profile_retry_delay_ms` 指数退避。

新增 host 测试 `tests/runtime/test_qsa_resize_refusal.cpp`（经 `tests/cmake/RuntimeTests.cmake`
注册为 `ninfer_qsa_resize_refusal_test`；`tests/cmake` 不在任务写范围，但 ctest 注册必须，仅尾部
追加两段）：覆盖 refused report 保持旧 geometry（含不一致 before/after 被强制归一）、disabled
runtime 不置 refused_ssd、recovery plan 的“保持旧几何/不动 baseline/recapture/不进 fail-all”、
退避（floor 5000 ms、25×sample 更大时取后者）、state-profile 计数 +1、fallback token 仅真实拒绝
后出现且去重。编译/运行结果：

```
g++ -std=c++20 -Wall -Wextra -I src -I include -I third_party -isystem <CUDA 13.5 include> \
    tests/runtime/test_qsa_resize_refusal.cpp -o test_qsa_resize_refusal.exe
-> qsa_resize_refusal: ALL PASS
# MSVC /std:c++20 /utf-8 /W4 /EHsc /Zs: engine.cpp 与该测试无 error（项目未全局 -Werror；
# g++ 下 engine_core.h/既有头文件有既有警告，故该测试以 -I cuda -isystem 方式编译）
```

Engine-level 的 GPU 复验仍按 §7.5（serve sparse hook 回归 + resized 观察日志/fallback token）；
确定性部分由上述 host 测试保证，无需 GPU。
