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
| `flush_all` | `drop_window_mappings` | 未新增（idle resize 路径，见 §5 残余风险） |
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

- idle QSA 窗口/槽位 resize（`apply_pending_qsa_resize()` / `resize_qsa_stream_capacity_checked()`
  调 `QsaStreamRuntime::resize_window` → `reserve_backing_growth(..., "resize_window")`，以及
  `drop_window_mappings` → `flush_all`）未包 typed catch；若稀疏 SSD 在 resize 时拒绝，仍会走
  worker 主循环 fail-all。它不在本任务的 admission/capture/pause/adopt 列表内，阈值也会先在
  执行路径触发，但建议后续在 idle resize 调用点补同类处理。
- `try_admit_one` 候选 catch 依赖“进入候选循环时无 context 事务，且唯一可能在 throw 前打开的
  事务是本次 `start_binding` 的 Bind 事务”；若未来有代码在候选循环内为别的 lane 打开事务并在
  持有期间抛 typed refusal，会按 fail-all 处理（已用 lane 比对防误杀；不是请求级误归属）。
- 诊断开关路径（`NINFER_KV_TIER`/`NINFER_CKPT_DUMP` 的 `store_checkpoint_in_tier` /
  `dump_exported_checkpoint`）若在 `poll_context`/`start_binding` 之外被调用，仍需各自调用方处理。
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
