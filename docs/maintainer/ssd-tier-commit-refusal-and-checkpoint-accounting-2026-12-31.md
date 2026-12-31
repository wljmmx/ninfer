# task-44：SSD 拒绝的 commit/context 路径处理与 checkpoint 记账口径

日期：2026-12-31
写范围：`src/models/common/text_arch/program/**`、`src/runtime/engine/engine_core.h`、
`tests/runtime/test_checkpoint_accounting.cpp`。本轮**没有**改 `kv_stream_host_tier.*`、
`serve/**`、`include/**`；**没有跑 GPU / ninja 全量构建，也没有提交**。

本轮完成三件事：

1. `checkpoints.cpp` 的 `checkpoint_footprint()` / `checkpoint_summary()` /
   `host_bytes_released()` 从 raw `record.backend_frontier` 改用与
   `refresh_history_requirements()` / `reclaim_backend_frontier()` 相同的隐含覆盖口径
   （`checkpoint_backend_requirement()`），并补 host 测试。
2. commit / `pending_transaction_`（以及 context 事务）阶段的 `KvStreamHostSsdRefused`：
   不再一律回退 fail-all，按请求 `complete_error`、worker 继续服务；Program 侧新增三个
   最小 API（见 §2）。
3. serve 级 SSD grow 拒绝的 GPU 验证命令与预期结果（见 §4，**lead 执行**）。注意当前映射是
   **HTTP 503 `service_unavailable`** 而不是 500，原因与可选 500 patch 一并写清。

## 1. checkpoints.cpp 的 backend 覆盖口径（item 1，已完成并测试）

### 根因

LMCache / checkpoint 导入记录只携带 text KV + state image，`backend_frontier` 在载荷里保持 0；
首次 binding 才把 backend 地址挂到共享的 `KVHistory` 上，而 MTP binding 按
`reuse_frontier - 1` 复用 draft KV（`binding.cpp` 对带 backend 的 history 覆盖
`transaction.backend_frontier`）。因此同一条历史下：

- `refresh_history_requirements()`（经 `checkpoint_backend_requirement()`）与
  `reclaim_backend_frontier()` 都把 imported 记录视为覆盖 `frontier - 1`；
- `checkpoint_footprint()` / `checkpoint_summary()` / `host_bytes_released()` 仍读 raw 字段：

| 路径 | raw 0 时的错误 |
|---|---|
| `checkpoint_footprint()` | imported 记录在聚合里 `coverage.backend = max(..., 0)`，backend 页计为 0（652/0 MTP 应为 651 → 11 页，raw 0 → 0 页），低估保留的 backend 前缀 |
| `checkpoint_summary()` | `scan()` 用 `record.backend_frontier = 0`，evictable/spilled backend 页少报（11 页 → 0 页） |
| `host_bytes_released()` | 存活 imported 记录的 `retained_backend` 停在 0，把仍被它需要的 backend 页算成“可释放”（721 记录释放时 raw 0 会记 12 页，正确是 12−11=1 页） |

### 修改

- `src/models/common/text_arch/program/storage/checkpoint_accounting.h:35`
  新增纯函数
  `checkpoint_backend_coverage(bool mtp, std::uint32_t frontier, std::uint32_t stored_backend_frontier)`
  → 转发 `checkpoint_backend_requirement()`（MTP 且 `frontier != 0` 时
  `max(stored, frontier - 1)`；non-MTP / frontier 0 / stored 已更大时保持原值）。
  文件 include `checkpoint_backend_requirement.h` 与 `<cstdint>`。
- `src/models/common/text_arch/program/storage/checkpoints.cpp`
  - `:592` `checkpoint_footprint` 增加 `mtp`；`:623-626` `coverage.backend = max(coverage.backend, checkpoint_backend_coverage(mtp, record.frontier, record.backend_frontier))`。
  - `:649` `checkpoint_summary` 增加 `mtp`；`:685-687` `scan(...)` 传
    `checkpoint_backend_coverage(mtp, record.frontier, record.backend_frontier)`。
  - `:702` `host_bytes_released` 增加 `mtp`；`:749-752` `retained_backend = max(...)`
    使用 `checkpoint_backend_coverage(mtp, slot.value->frontier, slot.value->backend_frontier)`。
  - 正常 MTP 记录存的就是 `frontier - 1`，`max` 无变化；non-MTP 与 frontier 0 不变。
- `tests/runtime/test_checkpoint_accounting.cpp:167` 起新增 task-44 断言：
  - imported 652 / stored 0 MTP → 651，按 64 token/页 = 11 页（raw 0 为 0 页）；
  - footprint 聚合 651、imported + continuation 聚合 720；
  - summary 扫描到 11 页；
  - `host_bytes_released`：存活 imported 保留 651，释放 721 记录只计 1 页 backend（12−11）；
  - 正常 658/657、721/720、non-MTP、frontier 0、stored 700（> frontier−1 保留）、frontier 1 边界不变。

### 测试

```
g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror -I src tests/runtime/test_checkpoint_accounting.cpp -o test_checkpoint_accounting.exe
# -> checkpoint_accounting: ALL PASS
# 另 MSVC: cl /std:c++20 /utf-8 /W4 /WX ... -> checkpoint_accounting: ALL PASS
g++ -std=c++17 -Wall -Wextra -Wpedantic -Werror -I src tests/runtime/test_checkpoint_backend_requirement.cpp -o test_checkpoint_backend_requirement.exe
# -> checkpoint_backend_requirement: ALL PASS
```

## 2. commit / pending / context 事务中的 SSD 拒绝（item 2，已实现，未跑 GPU）

### 现状调查

- `Program::has_context_transaction()` 只看 `context_transaction_`（Bind/Capture/Demote/Pause），
  **不含** `pending_transaction_`。
- `ProgramImpl::abort()` 在 `pending_transaction_ || !valid_sequence(handle)` 时直接早退（无任何清理），
  所以“pending 非空”时 abort 是 no-op。`ProgramImpl::commit()` 的 catch 会
  `clear_execution_failure_lanes()` + `pending_transaction_.reset()` 再 rethrow；
  `decode()` / `append_forced_tokens()` 的 catch 同样清 lane；`abort_pending()` 清 pending。
- 因此 decode / 单路 prefill 的既有 typed catch 里 pending 一般已被抛出处清掉，`abort()` no-op
  是良性的（lane 已清，只差 `complete_error`）。真正缺口有四处：
  1. merged prefill 的 `commit_pending()` 不在任何 typed catch 内（`advance_merged()` 只包了
     `advance_prefill_batch()`）；
  2. control batch（`append_forced_tokens()`）没有 typed catch；
  3. `progress_context_transaction()` 的 `poll_context()`（checkpoint 导出/恢复、pause/capture
     的 QSA row flush/restore）没有 typed catch；
  4. `handle_ssd_backing_refusal()` 遇到任意 `context_transaction_` 一律 `return false` → fail-all。

### Program 侧新增 API（最小集）

| 位置 | API | 语义 |
|---|---|---|
| `program_impl.h:572` / `program.h:852` / `program.cpp:516` | `has_pending_transaction()` | `pending_transaction_.has_value()` |
| `program_impl.h:577` / `program.h:853` / `program.cpp:520` | `context_transaction_lane(std::uint32_t* lane)` | 有 context 事务时输出其 lane 返回 true，用于归属判定 |
| `program_impl.h:590` / `program.h:854` / `program.cpp:524` | `abort_context_transaction()`（实现 `context_transaction.cpp:494`） | 调 `abort_context()`（与 `fail_all_cleanup()` 同一套 unwind：同步 transfer、释放预留、丢 forks/views/activations），返回 `!context_transaction_.has_value()` |
| `program_impl.h:671` / `program.h:889` / `program.cpp:582` | `discard_pending_transaction()`（实现 `commit.cpp:530`） | 复制 `pending_transaction_` 的 lanes，`clear_execution_failure_lanes()`，`pending_transaction_.reset()`，返回 `DiscardResult{Consumed, count}`；无 pending 返回默认 `InvariantMismatch` |

`program.cpp` 中另有 task-43 对 `ssd_tier_stats()` 的并发改动（非本任务），合并时请保留。

### Engine 侧修改（`src/runtime/engine/engine_core.h`）

- `:6270` `handle_ssd_backing_refusal(request, refusal)` 重写：
  1. 若 `has_pending_transaction()` → `discard_pending_transaction()`，非 Consumed 则 return false；
  2. 若 `materializing_->request == request`：有 context 事务则 `abort_context_transaction()`
     （失败 return false），清 `materializing_` / `materializing_since_ms_`；
  3. 若 `request->sequence`：仅当 context 事务的 lane 与本请求 lane 相同才 `abort_context_transaction()`
     （失败 return false），再 `abort(*sequence)`；`abort` 非 Consumed 但同 lane context 仍在 → return false，
     否则视为抛出处已清理该 lane；
  4. 无 sequence 但仍有 context 事务 → return false（由 poll_context 的 catch 负责）；
  5. `context_owner_ == request` 时 reset；`complete_error(request, Unavailable("SSD backing growth refused: ..."))`，返回 true。
  任何一步无法恢复 Program 一致性时返回 false，调用方 rethrow 进既有 fail-all 清理。
- `:5955` `progress_context_transaction()`：`poll_context()` 包 typed catch。失败时记录 owner
  （`materializing_ ? materializing_->request : context_owner_`）→ `abort_context_transaction()`
  （失败 rethrow）→ reset `materializing_` / `materializing_since_ms_` / `context_owner_` →
  有 sequence 则 `abort` → `complete_error(Unavailable("SSD backing growth refused: ..."))` →
  `request_admission_check()` → 返回 true（与 watchdog / cancelled 早退路径一样不触碰 `boundary`）。
- `:8639` 主循环 `run_control_batch(controls)` 包 typed catch：对 control membership 的每个非空
  slot 调 `handle_ssd_backing_refusal`，任一 false 即 rethrow。
- `:9106` merged prefill 的 `commit_pending(...)` 包 typed catch：对 `merged->lanes[0..count)`
  逐个 handle，失败 rethrow；`merged_commit_refused` 为真时跳过 merge 统计 / observe。
- 既有 decode / prefill / replay / merged-advance 的 typed catch（`:8702`、`:9066`、`:9181`）
  继续走重写后的 helper，自动获得 pending / context 清理能力。

### 未覆盖路径（残余风险）

- admission、`try_admit_one`、`start_capture` / `prepare_capture` / `start_pause` 等入口尚未逐一包
  typed catch；若拒绝从这些入口直接抛出仍会走 worker fail-all。其中 `advance_merged()` 内的
  graph recapture 类路径已有 `try_drop_window_mappings()` 延迟处理（见 task-40 文档）。
- `poll_context` 的 catch 只在 `progress_context_transaction()` 调用点生效；Bind 完成后
  `materializing_` 的 `adopted/resources_.adopt` 阶段若抛拒绝不在 catch 范围内（在 poll 之后）。
- `Program` 新增 API 需 lead 确认与 longchat / qsa-prompt 的并发改动合并；无 ABI 影响（仅新增成员函数）。

## 3. 编译 / 测试状态

已做（工作树 9e3f209e4 + 本轮改动）：

- `g++ -std=c++20 -fsyntax-only`（含 `-I src -I include -I third_party -I <CUDA 13.5 include>`）：
  `engine.cpp`（含 `engine_core.h`）、`program.cpp`、`commit.cpp`、`context_transaction.cpp`、
  `checkpoints.cpp` 全部 exit 0。
- MSVC `cl /std:c++20 /utf-8 /W4 /EHsc /Zs`：`engine.cpp` 与上述 Program TU 无 error
  （MSVC 需 `/utf-8`，否则既有中文注释头触发 C4819）；`test_checkpoint_accounting.cpp` 以
  `/WX` 编译运行 `ALL PASS`。
- `git diff --check` 对 9 个改动文件通过（仅 LF/CRLF 提示）。

未做：ninja 全量构建、GPU 运行、serve 联调（按约束由 lead 执行）。

## 4. serve 级 SSD grow 拒绝的 GPU 验证（item 3，lead 执行）

### 关键事实

- hook：`NINFER_QSA_SSD_GROW_REFUSE_AFTER=N` 只在 **sparse tier** 构造时读取
  （`kv_stream_host_tier.cpp:412`）：前 N 个不同 first-write 块允许，之后任何新增 growth
  预留被强制 `allowed=false; reason=free_low` → 打日志
  `[qsa-tier] backing grow refused store=qsa reason=free_low need_mib=... what=...` →
  抛 `KvStreamHostSsdRefused`。默认 OFF，显式 env 优先。
- `NINFER_QSA_HOST_TIER_SPARSE=1` 才启用 sparse（默认 OFF）；卷不支持 sparse 时启动日志
  `sparse=0`，固定布局无 growth 门，测试无意义 → 跳过。
- 必须 `--max-context 262144`：`max_context >= 128k` 才启用 QSA streamed host tier；
  小上下文不会构造该 tier。窗口可用 `NINFER_QSA_HOST_TIER_WINDOW=4096` 缩小（默认 32768 窗口
  要 >131072 token 才触发淘汰）。
- 当前错误映射：`handle_ssd_backing_refusal` 与 `poll_context` catch 都用
  `RequestErrorKind::Unavailable`；`src/serve/generation_service.cpp:1953-1957` 映射为
  **HTTP 503**、`type="server_error"`、`code="service_unavailable"`。`engine failed` 之后的新请求
  同样是 503（消息 `inference engine is unavailable`），因此**区分依据是响应 body 含
  `SSD backing growth refused`，且紧随的短请求返回 200、stderr 无 `NInfer worker failed:`**。

### 构建

```powershell
cd H:\TeleAgentWorks\ninfer-4090-port\ninfer
cmake --build build-win --target ninfer-serve -j 4
```

### 启动（独立端口，stderr 收集到日志）

```powershell
$serve    = 'build-win\apps\ninfer-serve.exe'
$artifact = 'R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer'   # 以 lead 实际产物为准
$out      = 'H:\dshworkfiles\.temp\task44_ssd_refusal'
New-Item -ItemType Directory -Force -Path $out | Out-Null

$env:NINFER_QSA_HOST_TIER_SPARSE            = '1'
$env:NINFER_QSA_SSD_GROW_REFUSE_AFTER       = '64'
$env:NINFER_QSA_HOST_TIER_WINDOW            = '4096'

$args = @(
  $artifact, '--host','127.0.0.1','--port','18261','--model-id','qwen4-35b-a3b',
  '--max-context','262144','--max-concurrency','2','--max-pending-requests','16',
  '--prefill-chunk','4096','--kv-dtype','rk4v4','--kv-capacity','auto',
  '--kv-residency-slack-mib','auto','--kv-evict','auto','--controller-mode','auto',
  '--preserve-thinking','--default-max-tokens','8','--log-stats-interval-ms','0',
  '--no-prefix-reuse','--greedy','--spec','none'
)
$proc = Start-Process -FilePath $serve -ArgumentList $args -PassThru -NoNewWindow `
  -RedirectStandardOutput "$out\server.log" -RedirectStandardError "$out\server.err"
# 轮询 http://127.0.0.1:18261/health 直到 200
Select-String -Path "$out\server.err","$out\server.log" -Pattern '\[qsa-tier\] backing=file|sparse=|\[tier-plan\]' | Select-Object -First 5
```

检查启动行：`[qsa-tier] backing=file ... sparse=1`（或 `[tier-plan] ssd ... sparse_req=1`）。
若 `sparse=0` → 该卷不支持 sparse，跳过本验证并在报告中说明。

### 请求（长 prompt 触发 flush 拒绝 → 503；短请求仍 200）

```powershell
$long = -join ((1..2600) | ForEach-Object { 'The quick brown fox jumps over the lazy dog. ' })
# 约 26K token，远超 --max-context 下 4096 窗口对应的可见块数 → demand 路径淘汰 dirty 块触发 flush
function Invoke-Chat([string]$prompt, [int]$maxTokens) {
  $body = @{ model='qwen4-35b-a3b'; messages=@(@{role='user'; content=$prompt});
             max_completion_tokens=$maxTokens } | ConvertTo-Json -Depth 6 -Compress
  try {
    $r = Invoke-WebRequest -Uri 'http://127.0.0.1:18261/v1/chat/completions' -Method Post `
      -ContentType 'application/json' -Body $body -TimeoutSec 1800
    [pscustomobject]@{ Status = [int]$r.StatusCode; Body = $r.Content }
  } catch {
    $resp = $_.Exception.Response
    $bodyText = ''
    if ($resp) {
      $reader = New-Object System.IO.StreamReader($resp.GetResponseStream())
      $bodyText = $reader.ReadToEnd()
    }
    [pscustomobject]@{ Status = [int]$resp.StatusCode; Body = $bodyText }
  }
}
$first = Invoke-Chat $long 8
$first.Status, $first.Body            # 预期 503，body 含 "SSD backing growth refused"
Start-Sleep -Seconds 1
$second = Invoke-Chat 'Say hi.' 4
$second.Status, $second.Body          # 预期 200
(Invoke-WebRequest 'http://127.0.0.1:18261/control/state').StatusCode   # 预期 200
Select-String -Path "$out\server.err","$out\server.log" -Pattern 'SSD backing growth refused|NInfer worker failed' | Select-Object -Last 5
```

预期：

- 第 1 个长请求：**503**，body `error.code="service_unavailable"`、message 含
  `SSD backing growth refused: kv stream host tier: sparse backing grow refused (flush|...)`；
  日志有 `[qsa-tier] backing grow refused store=qsa reason=free_low ... what=flush`（或 demand/pin 等）。
- 第 2 个短请求：**200**；`/control/state` 200；日志无 `NInfer worker failed:`。
- 反向基线：不设 hook（或 `NINFER_QSA_HOST_TIER_SPARSE=0`）→ 同一长 prompt 返回 200。
- 若要在同一进程观察到拒绝后仍可继续，注意 `--max-concurrency 2` 下另开一条短请求不受影响。

### 若 lead 坚持 500 语义（超出本任务写范围，给出 patch 草案）

503 来自 `RequestErrorKind::Unavailable` 的既有映射；要 500 需要给 SSD 耗尽一个独立错误种类：

1. `include/ninfer/types.h:776` `enum class RequestErrorKind` 追加枚举值（例如 `SsdBackingExhausted`）。
2. `src/serve/generation_service.cpp` `request_error_to_api_error()` 的 `switch` 追加：
   ```cpp
   case ninfer::RequestErrorKind::SsdBackingExhausted:
       error.param.clear();
       error.status = 500;
       error.type   = "server_error";
       error.code   = "ssd_backing_exhausted";
       break;
   ```
3. `src/runtime/engine/engine_core.h` 两处 `RequestErrorKind::Unavailable`（`:5983` 的
   `poll_context` catch 与 `:6316` 的 `handle_ssd_backing_refusal`）改用 `SsdBackingExhausted`
   （保留消息文本不变）；其余 typed catch 都走 helper，无需改。
4. 可选：`src/serve/request_events.cpp:66-79` 的 `make_request_failure()` 目前把 503 /
   `service_unavailable` 归 `Unavailable`，500 会归 `Internal`；若需要统计语义可在 `switch`/if 链
   补 `code == "ssd_backing_exhausted"` → `Unavailable`。

## 5. 文件清单（本轮改动）

- `src/models/common/text_arch/program/storage/checkpoint_accounting.h`
- `src/models/common/text_arch/program/storage/checkpoints.cpp`
- `src/models/common/text_arch/program/program_impl.h`
- `src/models/common/text_arch/program/program.h`
- `src/models/common/text_arch/program/program.cpp`（含他人 task-43 `ssd_tier_stats` 改动）
- `src/models/common/text_arch/program/transactions/commit.cpp`
- `src/models/common/text_arch/program/transactions/context_transaction.cpp`
- `src/runtime/engine/engine_core.h`
- `tests/runtime/test_checkpoint_accounting.cpp`
- `docs/maintainer/ssd-tier-commit-refusal-and-checkpoint-accounting-2026-12-31.md`（本文件）
