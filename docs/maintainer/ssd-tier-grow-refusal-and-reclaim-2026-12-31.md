# task-40：SSD grow 拒绝的请求级错误映射 + reclaim imported 回收报价修正

日期：2026-12-31（收尾轮 3）。基线：HEAD `a9ba90b59`（工作树开始时干净；本轮期间 qsa-prompt 的
task-42 pageable-window 改动进入同一工作树，见 §1.5）。写范围：`qsa/kv_stream_host_tier.*`、
`program/transactions/reclaim.cpp`、`program/storage/checkpoint_backend_requirement.h`、tests、docs。
未改 `qsa_layer.cpp`、`state/qsa_stream_runtime.*`（qsa-prompt 占用）、`serve/**`、`engine_core.h`、
`model_instance.cpp`、controller recipe、build-win/release/live。未运行构建/GPU/未提交。

改动文件：

| 文件 | 内容 |
|---|---|
| `src/ops/softmax_attention/qsa/kv_stream_host_tier.h/.cpp` | 新增 typed `KvStreamHostSsdRefused`（继承 `std::runtime_error`，带 reason/operation/need/free/shortfall/path）；`last_ssd_refusal()`；非抛出 `try_*` API；诊断用确定性拒绝 hook `NINFER_QSA_SSD_GROW_REFUSE_AFTER`（仅 sparse tier + 显式 env，默认关闭） |
| `tests/ops/softmax_attention/qsa/test_qsa_stream_host_tier.cpp` | 新增 task-40 refusal 测试块（Windows + sparse opt-in + hook；GPU host 测试，未在本机运行；g++/MSVC 语法检查通过） |
| `src/models/common/text_arch/program/storage/checkpoint_backend_requirement.h` | 新增纯 helper `reclaim_backend_frontier()` |
| `src/models/common/text_arch/program/transactions/reclaim.cpp`（实际文件位置；不在 `program/storage/`） | 4 处 `record.backend_frontier` 改为有效 backend 覆盖（`reclaim_record_backend_frontier`），使 imported `backend_frontier=0` 记录的 backend 页正确计入所有者/保留后缀/降级校验 |
| `tests/runtime/test_checkpoint_backend_requirement.cpp` | 新增 reclaim 报价 host 断言（imported 652/0 → 651 → 11 页；surviving imported 保留 651 时释放 721 记录只记 1 页而非 12 页；非 MTP/normal 不变） |

## 1. 问题 1：SSD grow 拒绝异常向上层的影响（确认结果）

### 1.1 抛出点

`KvStreamHostTier::reserve_backing_growth()`（`kv_stream_host_tier.cpp`）在 sparse backing 的
写前 `check_ssd_growth(required=true)` 拒绝时记录日志/计数并抛出（现在类型为
`KvStreamHostSsdRefused`，派生自 `std::runtime_error`，旧 `catch (const std::exception&)` 兼容）。
调用入口：

- `release_slot()`（dirty victim 淘汰，由 `pin_block`/`pin_blocks` 触发；`resize_window` 不走它）
- `flush_block()`（`qsa_layer.cpp:712`；`qsa_stream_runtime.cpp:1155` checkpoint export）
- `flush_all()`（`drop_window_mappings()`；`resize_window` 有独立的预 reserve）
- `resize_window()`（被淘汰块的 flush 前一次性 reserve；失败释放新分配并抛出，live window 不变）
- `write_backing_block()`（`qsa_stream_runtime.cpp:1191` checkpoint restore）
- `KvSpillFile::try_write()` 的 sparse 检查是 **不抛** 的（返回 `nullopt`，`HostKVExtentStore`
  保持原层数据并回滚/拒绝该页组），不在本次问题范围。

### 1.2 Engine 实际行为（HEAD a9ba90b59）

调用链：`qsa_layer.cpp` / `decode.cpp` / `qsa_stream_runtime.cpp` 对 `pin_block(s)` /
`flush_block` / `write_backing_block` **没有局部 try/catch**，异常沿
`Program::advance_prefill` / `advance_prefill_batch` / `advance_decode` / `advance_replay` /
`commit_pending` / `reclaim_retired` 等上抛到 Engine worker 的主循环：

- `engine_core.h:9029-9039`：worker 每轮把整个调度/执行/reclaim 包在 `try { ... } catch (...) { auto error =
  std::current_exception(); log_worker_failure(error); fail_all_locked(error); return; }`。
- `fail_all_locked()`（`:7393-7432`）：`failed_ = true`；清空 `scheduler_`；调用
  `instance_.program->fail_all_cleanup()`（device sync + abort context + `clear_lane` 所有活跃
  lane，`:565-578` commit.cpp）；释放全部 lane/paused/pending/materializing；对每个在途请求
  `publish_completion(request, {}, error)` —— 同一异常指针发给所有请求。
- `log_worker_failure()`（`:7366-7391`）打印 `NInfer worker failed: <what> | phase=...`。
- worker 函数随即 `return`（线程结束）。`failed_` 保持 true；提交/入队路径检查
  `if (stopping_ || failed_)`（`:459`, `:526`），之后的请求全部被拒绝。

**结论**：不是“该请求失败、其余继续”。实际是：

1. 当前在途的**所有**请求都收到同一个错误（`wait_for_request` 在 `:872` 重新抛出
   `request->error`，serve 侧按异常转 HTTP 500），所以触发请求确实得到了失败响应；
2. **但 worker 线程退出、`failed_=true` 是引擎级死亡**：之后所有新请求被拒绝（503/失败），
   整个 Engine/进程不再可服务，必须重启引擎。进程本身不崩（无 terminate/abort）；
3. dirty 数据：拒绝路径本身不丢数据（§1.3），随后 `fail_all_cleanup()` 同步设备并清空所有
   lane/上下文事务/checkpoint 目录；已发布的 checkpoint 仍由外部持有者管理（注释说明），
   不存在“被静默覆盖的脏 KV”或不一致 dirty 标记——但请求全部失败。

对照：Engine 已有“只失败该请求/该行”的先例，说明正确修法治法是请求级 catch：
- grammar 违规在 `commit` 行级捕获 → 只把该行标 failed（`engine_core.h:1899-1920`）；
- `refuse_kv_pool_exhausted(request, shortage)`（`:6201-6223`）先 `program->abort(*request->sequence)`
  释放该请求的资源，再 `complete_error(request, RequestError(...))`；调用点 `:7116` 在同一
  `run_prefill_step`/reservation 流程内，不逃逸到 worker catch。

### 1.3 拒绝时的 dirty 状态审计（已在 host tier 内保证）

`reserve_backing_growth` 在**任何 memcpy/dirty 清除/映射变更之前**计算并检查；拒绝时只做
日志/计数/记录 refusal 并抛出。逐入口：

| 入口 | 拒绝时已发生的修改 | 结果 |
|---|---|---|
| `release_slot`（dirty victim） | 无（reserve 在 memcpy/dirty=0/slot 表变更之前） | victim 保持 mapped+dirty，窗口字节不变，slot 表不变；`pin_block`/`pin_blocks` 传播失败。`pin_blocks` 的 victim 预留循环中，之前已 release 的 victim 都已先完整 flush（安全）；被拒 victim 仍映射，无新 pin 发生（预留循环在 pin 循环之前） |
| `flush_block` | 无 | 窗口与 dirty 标志不变；backing 未写 |
| `flush_all` | 逐个 slot：之前成功的块已写 backing 并清除 dirty | 被拒块及之后的块保持 dirty/mapped；已 flush 的块数据已持久化、dirty=0，状态一致；重试幂等 |
| `resize_window` | 无（淘汰块列表在改动 live window 前一次性 reserve；拒绝时释放 new_host/new_slot_* 并抛出） | 原窗口/映射/dirty 全部不变 |
| `write_backing_block` | 无（reserve 在 memcpy 之前） | 调用方缓冲/窗口/backing 不变，异常让 checkpoint restore 明确失败 |
| `drop_window_mappings` | 可能经 `flush_all` 部分 flush 先前块 | 映射不 reset（flush_all 抛出即中止），被拒块仍 mapped+dirty；重试安全 |

qsa-prompt 的 pageable-window 改动保持了该顺序：`release_slot`/`flush_block`/`flush_all`/
`resize_window`/`write_backing_block` 均在 `pull_window_slot`/memcpy/镜像写入**之前**调用
`reserve_backing_growth`（拒绝时 host window、device mirror 与 dirty 标志都不动；已核对
`kv_stream_host_tier.cpp:956-979,1127-1167,1360-1379`）。

### 1.4 本轮在 `kv_stream_host_tier` 内的改动

1. **typed 异常** `KvStreamHostSsdRefused : std::runtime_error`（`kv_stream_host_tier.h:28-47`）：
   `reason()`（`SsdReason`）、`operation()`（`evict`/`flush_block`/`flush_all`/`resize_window`/
   `write_backing_block`）、`need_bytes()`、`free_known()/free_bytes()`、`shortfall_bytes()`、
   `path()`。`what()` 保留旧前缀 `kv stream host tier: sparse backing grow refused (...)` 并补充
   reason/need/shortfall/path。抛出点 `reserve_backing_growth`（`:695-766`），日志/计数
   （`growth_refusals_`、`last_growth_reason_`、`ssd_stats().refusal/refusal_count`）不变。
   Engine/lead 可按类型 catch，无需字符串匹配。
2. **refusal 记录**：`KvStreamHostTier::SsdRefusal last_refusal_` + `last_ssd_refusal()`
   （refused/reason/operation/need/free_known/free_bytes/shortfall）。
3. **非抛出 API（供可在低层降级/延迟的调用方与 lead 的请求级 patch 使用）**：
   `try_pin_block(global, &slot)`、`try_pin_blocks(globals, count, stream)`、`try_flush_block`、
   `try_flush_all`、`try_write_backing_block`、`try_drop_window_mappings`、
   `try_resize_window(new_window, &result)`（`kv_stream_host_tier.cpp:836-903`）。它们只把
   `KvStreamHostSsdRefused` 转成 `false`（其它异常照旧抛出），状态与抛出形式相同：被拒的 dirty
   字节保留在 pinned window，不写/不丢。用途示例：graph recapture / idle drop 路径用
   `try_drop_window_mappings()` 返回 false → 跳过本次 recapture、稍后重试，而不是让异常升级成
   worker 级失败；checkpoint 导出可选延迟。
4. **确定性测试 hook**：`NINFER_QSA_SSD_GROW_REFUSE_AFTER=<N>`（仅当 tier 为 **sparse** 时才在
   构造时读取；未设/非 sparse 完全不生效）。语义：已成功首次写回的不同块数达到 N 后，任何需要
   新增首次写回块的 growth 预留都被拒绝（`free_low`，`shortfall = additional`）；普通磁盘余量
   检查仍在其之前执行。默认 OFF，不改变任何默认预算/行为。用于在真实磁盘上无需填满卷即可
   复现拒绝（`N=0` 视为不启用；`N=1` 表示允许第 1 个新块、之后拒绝）。
5. 未改变：sparse 默认仍 OFF（`NINFER_QSA_HOST_TIER_SPARSE=1` 才开）；固定布局不调用 growth
   门；显式 env 优先级/默认预算/1300 带等不变。

### 1.5 与 qsa-prompt（task-42 pageable-window）的并发协作

本任务先完成并冻结 `kv_stream_host_tier.{h,cpp}` 的 task-40 修改并通知 qsa-prompt；qsa-prompt
随后在同一工作树叠加 pageable-window 改动（新增第 5 构造参数 `pageable_window`、
`pageable_window()`、host window+device mirror 同步）。核对结果：

- 我新增的 `KvStreamHostSsdRefused`/`try_*`/`last_refusal_`/hook/计数器在合并后仍存在；
- 合并后的 `kv_stream_host_tier.cpp` 通过 g++ 与 MSVC 语法/类型检查；
- 合并后的 `tests/ops/softmax_attention/qsa/test_qsa_stream_host_tier.cpp` 同时包含 task-42
  pageable 测试（约 `:322`）与 task-40 refusal 测试块（`:501`），g++/MSVC 语法检查通过；
- 未运行 GPU 测试（需 lead 构建后跑 `ninfer_qsa_stream_host_tier_test`）。

### 1.6 测试（新增，位于 GPU host 测试）

`tests/ops/softmax_attention/qsa/test_qsa_stream_host_tier.cpp:501`（Windows-only 块）：设置
`NINFER_QSA_HOST_TIER_DIR=<temp>`、`NINFER_QSA_HOST_TIER_SPARSE=1`、
`NINFER_QSA_SSD_GROW_REFUSE_AFTER=1`，构造 `KvStreamHostTier(262144, 2176, 2)`（每层 544 MiB
逻辑、sparse 文件；卷不支持 sparse 时 SKIP）。步骤/断言：

1. pin block 0/1；`try_write_backing_block(5, ...)` 作为首个新块首次写回被允许（hook 允许 1 块）。
2. 通过 device 窗口指针写 slot0/slot1，`mark_dirty_global(0/1)`；`try_pin_block(2)` → 必须返回
   false（淘汰 victim 块需要首次写回，超过 hook）；`last_ssd_refusal()` 为 `evict/free_low`、
   `need_bytes==2176`；`slot_of(0)==0, slot_of(1)==1, slot_of(2)==-1`（未驱逐、未 pin）。
3. 抛出形式 `pin_block(2)`：捕获 `KvStreamHostSsdRefused`，`reason==free_low`、`operation==evict`、
   `need_bytes==2176`；映射仍不变。
4. `try_flush_block(0)`/`try_flush_all()` 返回 false；`try_resize_window(1)` 返回 false 且
   `window_blocks()==2`、映射不变；`try_write_backing_block(5, ...)` 对已写块再次写回仍允许；
   `try_drop_window_mappings()` 返回 false 且映射未被清掉。
5. 两个 dirty slot 的窗口字节仍等于写入内容；backing block 0/1 仍是初始零（被拒写入未落到文件）。
6. `ssd_stats().refusal_count >= 6` 且等于 `ssd_counters().qsa_backing_grow_refusals`，
   `ssd_stats().refusal == free_low`；最后 `mark_all_mapped_dirty()` + `try_flush_all()` 仍拒绝。

本机无法运行 GPU 测试；lead 构建后可执行：
`build-win\tests\ninfer_qsa_stream_host_tier_test.exe`（或 ctest -R ninfer_qsa_stream_host_tier_test）。

### 1.7 给 lead 的精确 patch（不改本任务写范围外的文件）

#### A. `src/runtime/engine/engine_core.h`：把 typed refusal 转成请求级失败

1) include（文件顶部 include 区）：
```cpp
#include "ops/softmax_attention/qsa/kv_stream_host_tier.h"
```
2) 在 `refuse_kv_pool_exhausted()`（`:6201`）旁新增 helper：
```cpp
    // task-40: a QSA host-tier SSD growth refusal (KvStreamHostSsdRefused, sparse backing out of
    // volume headroom) is a per-request storage failure, not an engine failure. Abort the affected
    // sequences the same way refuse_kv_pool_exhausted() does and complete them with a
    // RequestError instead of letting the exception reach the worker's fail-all catch (which sets
    // failed_=true, exits the worker and rejects every later request).
    void refuse_ssd_backing_exhausted(
        const std::vector<std::shared_ptr<Request>>& requests,
        const ninfer::ops::detail::qsa::KvStreamHostSsdRefused& refusal) {
        for (const auto& request : requests) {
            if (!request) { continue; }
            if (request->sequence) {
                auto aborted                = instance_.program->abort(*request->sequence);
                request->generation_timings = aborted.timings;
                request->speculative_stats  = std::move(aborted.speculative);
            }
        }
        const std::string message =
            std::string("SSD backing growth refused while saving QSA KV (") +
            refusal.operation() + "): " + refusal.what();
        for (const auto& request : requests) {
            if (request) {
                complete_error(request,
                               std::make_exception_ptr(RequestError(
                                   RequestErrorKind::Unavailable, message)));
            }
        }
        request_admission_check();
    }
```
（`RequestErrorKind::Unavailable` 已在 `:5969` 等使用；`complete_error` 会 `release_request` 清
lane/scheduler，和现有每请求错误路径一致。）

3) 单 lane prefill（worker loop `:9011-9021`）：把 `run_prefill_step` 包起来，失败时跳过随后
的 `scheduler_.prefill_executed` / `update_recovery`（用 flag 或把后两步放进 else）：
```cpp
                    } else {
                        worker_phase_ = "prefill step";
                        bool lane_refused = false;
                        try {
                            run_prefill_step(*lane, snapshot_cancellations());
                        } catch (const ninfer::ops::detail::qsa::KvStreamHostSsdRefused& refusal) {
                            refuse_ssd_backing_exhausted({request}, refusal);
                            lane_refused = true;
                        }
                        if (!lane_refused) {
                            observe_prefill_turn_wall(...);
                            scheduler_.prefill_executed(*lane, max_concurrency_);
                            update_recovery(request);
                        }
                        executed = true;
                    }
```
4) decode round（`:8588-8593`）：
```cpp
                    worker_phase_ = "decode round";
                    try {
                        run_decode_round(decode, cancelled);
                    } catch (const ninfer::ops::detail::qsa::KvStreamHostSsdRefused& refusal) {
                        std::vector<std::shared_ptr<Request>> members;
                        members.reserve(decode.size);
                        for (std::size_t row = 0; row < decode.size; ++row) {
                            members.push_back(slots_[decode.lanes[row]]);
                        }
                        refuse_ssd_backing_exhausted(members, refusal);
                        // 本 decode turn 的所有成员都已 complete_error，后续 pass 正常继续调度。
                    }
```
5) replay（`:8984`）与 merged prefill（`:8933-8959`，`advance_prefill_batch()`）：
   - replay：与单 lane 相同，按 `request` 失败并跳过 `replay_restores`/`update_recovery` 等后续。
   - merged prefill：异常发生在 `advance_prefill_batch()` 内部时，worker 拿不到 `merged->lanes`
     成员表（返回值未产生）。两种可选：
     a) 推荐（安全但较粗）：catch 后把当前所有处于 prefill 可运行态的 lane
        （`prefill_slots` 非空 && `runnable_units_` / `is_prefilling()`）一并
        `refuse_ssd_backing_exhausted`；或
     b) 需要改 Program：让 `advance_prefill_batch()` 对 typed refusal 回滚 pending batch 后
        通过返回值/错误状态报告参与的 lane（当前 `ProgramImpl` 已在 batch 内构造；不属本轮范围）。
   - 其它请求边界路径（capture/pause 的 `copy_checkpoint_row_kv_to`、binding 的
     `copy_checkpoint_row_kv_from`、`reclaim_retired`、graph recapture 的
     `drop_window_mappings`）若不分别包住，typed 异常仍会落到 worker catch-all → 仍整体 fail；
     可选把 `reclaim_retired()` 包一层（无单一请求归属时维持 fail-all），对 recapture 用 §1.4
     的 `try_drop_window_mappings()`（见 C）。
6) **重要限制**：`ProgramImpl::abort()` 在 `pending_transaction_` 非空时会直接返回（不清理），
   因此若 typed refusal 恰好在 commit 的 pending transaction 内抛出，`refuse_ssd_backing_exhausted`
   的 abort 将是 no-op；建议 helper 内检查 `aborted.status != runtime::ConsumeStatus::Consumed`
   时回退 `throw;`（让现有 fail-all 清理兜底），或 lead 改为在 `commit_pending` 外围捕获并回滚
   pending batch（`abort_pending`）后再按请求失败。pin/flush 拒绝的正常位置在
   `advance_prefill`/prepare 与 `advance_decode`（commit 之前），但请在 GPU 门禁中确认。

#### B. `src/models/qwen3_8_flash/execution/qsa_layer.cpp`（可选；异常已可传播）

`qsa_layer.cpp:512,528,634,702` 的 `tier->pin_blocks(...)` 与 `:712` 的
`tier->flush_block(...)` 使用抛出形式即可，typed `KvStreamHostSsdRefused` 会沿现有调用栈传播
到 §A 的 worker 级 catch。若希望在日志/错误信息里带 layer/phase 上下文（不改变控制流），可在
这两处包一层并重抛新的 typed 异常：
```cpp
                    try {
                        tier->pin_blocks(pin_globals.data(), pin_globals.size(), s);
                    } catch (const ops::detail::qsa::KvStreamHostSsdRefused& refusal) {
                        throw ops::detail::qsa::KvStreamHostSsdRefused(
                            std::string(refusal.what()) + " phase=qsa_prepare layer=" +
                                std::to_string(fidx),
                            refusal.reason(), refusal.operation(), refusal.need_bytes(),
                            refusal.free_known(), refusal.free_bytes(),
                            refusal.shortfall_bytes(), refusal.path());
                    }
```
（需要 include `ops/softmax_attention/qsa/kv_stream_host_tier.h`；不捕获也可以，Engine patch 已按
类型识别。）不使用 `try_*` + 静默忽略：prepare 在 pin 未完成时启动 kernel 会读到 `host_slot_table=-1`
的未映射块，必须失败该请求。

`decode.cpp:340,1436,1457` 的 `pin_blocks` 同理（异常传播到 decode round catch）。

#### C. recapture / idle 路径建议（可选，需 qsa_stream_runtime 转发）

`src/models/common/text_arch/program/graphs.cpp:313` 与 `program.cpp:710` 调用
`qsa->drop_host_tier_window_mappings()`（void，经 `flush_all` 可能抛 typed refusal）。若希望
SSD 余量不足只“推迟 recapture”而不失败请求：在 `QsaStreamRuntime::drop_host_tier_window_mappings`
里改用各层 `try_drop_window_mappings()`，任一层 false 即返回 false（不 reset、不 bump epoch），
调用方（graphs.cpp/program.cpp）false 时跳过本次 capture/recapture 并在下个 idle 重试；这是
`state/qsa_stream_runtime.*`（qsa-prompt 文件）与 `program/graphs.cpp`（本轮范围外）的后续项，
本轮未改。

#### D. `serve/**`

无需修改：typed refusal 在 §A 转成 `RequestError(Unavailable)` 后走既有 `complete_error` →
`wait_for_request` rethrow（`engine_core.h:872`）→ serve 现有异常到 HTTP 500 的路径；区别只是
killing 从“整引擎”缩小到“该请求（及同批 decode round 的成员）”。

## 2. 问题 2：reclaim.cpp 对 imported `backend_frontier=0` 的回收报价低估

### 2.1 根因

实际文件：`src/models/common/text_arch/program/transactions/reclaim.cpp`（不在
`program/storage/`，也不在 `context_cache/`）。

背景（`checkpoint_backend_requirement.h`、`checkpoints.cpp:95-148`、`binding.cpp:321-332`）：
一个 imported 记录（LMCache / checkpoint bytes：仅 text KV + state，`kv->backend` 为空）存
`backend_frontier == 0`。首次绑定后该 record 共享的 `KVHistory` 被挂上 backend 地址并写入 draft
页，MTP 下 transaction 的 backend frontier 取 `reuse_frontier - 1`；
`refresh_history_requirements()` 已经用 `checkpoint_backend_requirement(mtp, frontier,
stored_backend_frontier)`（= `max(stored, frontier-1)`）保护这段隐含覆盖。但 `reclaim.cpp`
在 3 个函数 4 处直接读取 `record.backend_frontier`（raw 0）：

1. `physical_owner_sets()`（原 `:298` 的边界 `kv_pages_for_frontier(record.backend_frontier)`、
   `:307-308` 的 holder 判断）：backend 池按每个 record 的 backend 页边界切区间；imported 记录
   边界=0 → 它**不被列为任何 backend 页区间的 holder**；它的 backend 页归属为空/归属到别人，
   `unique[holders]` 组缺失 → `plan_reclaim`/`plan_releases` 对“只有 imported 记录持有这些
   backend 页”的情况没有可释放候选或候选页数偏少 → **报价低估**（是报价问题，不影响数据正确性，
   但会让本可回收的 backend 页不被计入占用/释放）。
2. `released_resources()`（原 `:507` `retained_backend = max(..., record.backend_frontier)`）：
   幸存记录里若含 imported（raw 0），`retained_backend` 被算成 0 → `inspect_suffix(frontier=0)`
   把整个 backend 地址当可释放后缀 → **反向高估**（可能把幸存 imported 记录仍需要的页算进释放）；
   同时若释放集合包含 imported 记录，其 raw 0 也不会保护其应覆盖的前缀。
3. `start_demote()`（原 `:1109` 的 holder 重验 `kv_pages_for_frontier(record.backend_frontier)`）：
   imported 记录不被算作 holder → 对实际由其覆盖的 backend 页做 demote 时 `matched !=
   page.references.size()` → 合法 demotion 被拒绝。

### 2.2 修复

- `checkpoint_backend_requirement.h` 新增纯 helper（与现有 `checkpoint_backend_requirement`
  同一规则）：
  ```cpp
  reclaim_backend_frontier(bool mtp, std::uint32_t frontier, std::uint32_t stored_backend_frontier)
      -> checkpoint_backend_requirement(mtp, frontier, stored_backend_frontier)
  ```
  注释说明 reclaim 的所有者归属/保留后缀/降级 holder 都不得读 raw `record.backend_frontier`。
- `reclaim.cpp` 新增本地 helper `reclaim_record_backend_frontier(program, record)` =
  `reclaim_backend_frontier(program.speculative_backend == SpeculativeBackend::Mtp,
  record.frontier, record.backend_frontier)`，并替换全部 4 处读取：
  - `physical_owner_sets` 边界（现 `:312` 附近）与 holder 判断（`:323` 附近）；
  - `released_resources` 的 `retained_backend`（`:523` 附近）；
  - `start_demote` 的 holders `pages`（`:1126` 附近）。
- 影响面：normal MTP 记录 stored 已是 `frontier-1`（max 不改变）；非 MTP 返回 stored；stored
  高于 `frontier-1` 时保持 stored；frontier=0 为 0。无默认预算/行为变化，仅报价/归属/重验口径
  与 `refresh_history_requirements()` 对齐。

### 2.3 Host 测试（已运行）

`tests/runtime/test_checkpoint_backend_requirement.cpp`（已注册的 `ninfer_checkpoint_backend_requirement_test`，
header-only host 测试）新增：

- imported：`reclaim_backend_frontier(true, 652, 0) == 651`，按 paged KV page=64 token 计算
  `kv_pages_for_frontier` 等价为 11 页，而 raw 0 为 0 页（旧低估）；
- 幸存 imported 保留 651（11 页）时释放 frontier 721（stored 720 → 12 页）的后续记录：可计入
  释放的 backend 页只有 1 页（12-11），raw 0 会错误地把 12 页全算进去；
- normal MTP（658/657、721/720）、非 MTP（652/0→0、652/40→40）、frontier 0、stored 700 高于
  frontier-1、frontier 1 边界均保持不变。

运行结果：

```text
g++ -std=c++17 -Wall -Wextra -Wpedantic -Werror -I src tests/runtime/test_checkpoint_backend_requirement.cpp
  -> checkpoint_backend_requirement: ALL PASS (exit 0)
```

`reclaim.cpp` 编译核验（未跑 GPU）：`g++ -std=c++20 -Wall -Wextra -fsyntax-only -I src -I include
-I third_party -I <CUDA include> .../reclaim.cpp` exit 0；MSVC `cl /std:c++23preview /W4 /Zs
/DNOMINMAX /DWIN32_LEAN_AND_MEAN ...` 无 error。`src/runtime/engine/...` 等值/格式化检查通过
（见 §3）。

## 3. 本轮测试/检查汇总

- `tests/runtime/test_checkpoint_backend_requirement.cpp`：g++ C++17 编译运行 `ALL PASS`。
- `src/ops/softmax_attention/qsa/kv_stream_host_tier.cpp`（含 qsa-prompt task-42 叠加）：g++ C++20
  `-Wall -Wextra -fsyntax-only` exit 0；MSVC `cl /std:c++20 /W4 /Zs /DNOMINMAX ...` 无 error。
- `tests/ops/softmax_attention/qsa/test_qsa_stream_host_tier.cpp`（含 task-42 + task-40 两测试块）：
  g++/MSVC 语法检查通过；**未运行**（GPU host 测试，需 lead 构建后执行）。
- `src/models/common/text_arch/program/transactions/reclaim.cpp`：g++/MSVC 语法/类型检查通过。
- `git diff --check`（本轮涉及文件）无输出；无尾随空白。
- 未运行：ninja/CMake 构建、GPU/262K live、`ninfer_qsa_stream_host_tier_test`、
  `test_native_transactions`（device 测试）。

## 4. 残余风险/后续

1. **Engine 仍是 fail-all，直到 §1.7 patch 被 lead 合并并加门禁**：在 patch 之前，sparse QSA 的
   SSD grow 拒绝（真实场景=卷余量不足 + `NINFER_QSA_HOST_TIER_SPARSE=1`）仍会走
   `fail_all_locked`：在途请求都会得到错误，worker 退出、引擎不可继续服务（进程不崩）。默认
   sparse OFF 时固定布局不做 growth 检查，不受影响；legacy spill 的 `try_write` 拒绝不抛，也不
   受影响。建议 lead 将 §1.7A 作为下一轮默认合并项并在 GPU 上加“强制 refusal hook + 并发第二
   请求仍可服务”的门禁。
2. **merged prefill / commit 内 refusal**：`advance_prefill_batch()` 的成员在异常时不可见，
   `abort()` 在 `pending_transaction_` 非空时是 no-op；patch 草案对这两处给了回退/粗粒度方案，
   需 lead 按 §1.7A(5)(6) 取舍并在 GPU 上覆盖。
3. **recapture/idle drop 仍可能把 refusal 变 fail-all**：graph recapture 里的
   `drop_host_tier_window_mappings` 失败若未被 engine 现有 recapture try/catch 包住会走 worker
   catch-all；建议按 §1.7C 用 `try_*` 延迟重试（需 qsa_stream_runtime/program/graphs 改动，本轮
   范围外）。
4. **reclaim 其它口径**：`checkpoints.cpp` 的 `checkpoint_summary()`（`:679` 用 raw
   `record.backend_frontier` 扫描 backend 可驱逐页）、`checkpoint_footprint()`（`:621` 聚合 raw
   backend）、`host_bytes_released()`（`:738` retained_backend raw）仍使用 raw 值，与本次 reclaim
   修正同类（imported 记录会低估 backend evictable/占用）；不在本任务写范围（`checkpoints.cpp`），
   建议下一轮统一改用 `reclaim_backend_frontier()`。`checkpoint_release_resources()` 走
   `released_resources()` 已随本次修正受益（retained_backend 有效值）；其 `checkpoint_releasable`
   / `valid` 语义未改。
5. **测试覆盖**：imported 报价的端到端（`plan_reclaim`/`plan_releases`/`start_demote`）属
   `tests/models/qwen3_5/test_native_transactions.cpp`（device/Qwen fixture），本机未运行；本轮
   host 测试只钉住纯规则与页数/保留后缀算术。建议 lead 在 GPU 门禁里补一条“imported 记录 +
   backend 页由该记录持有 → `plan_releases`/`plan_reclaim` 报价 > 0；幸存 imported 记录存在时
   释放报价不包含保留前缀”的回归。
6. **MinGW host 测试小差异**（task-37 已知）：`KvSpillFile` sparse 物化仅影响 MinGW 本机的
   `< capacity` 断言，MSVC/CMake 下正常；本轮未改该测试。
