# task-35 — checkpoint/StateImage 三层冗余副本与 spilled 记账修复

来源：`docs/maintainer/three-tier-memory-design-2026-12-31.md` §3.3 / §7「task-20 遗留」。
范围：不改默认预算 / T1/T2 行为 / recipe / live；不提交；GPU 验证由 lead 执行。

## 1. 改动摘要

| 项 | 文件（行） | 内容 |
|---|---|---|
| 1. 可发布检查前置 | `src/runtime/engine/context_cache/resource_manager.h:936-955` | `lmcache_publishable_prefix(summary.frontier, tokens.size())` 移到 `export_checkpoint()` / `export_state()` 之前；`publish skipped` 日志文本不变。 |
| 2. State/checkpoint 生命周期计数 | `storage/state_replica_counts.h`（新）、`storage/state_store.h:570-593`、`program/program.h:208-215,947-954`、`program/program.cpp`、`program/program_impl.h`、`program/program_impl.cpp:162-190,1880-2005` | 新增 `StateReplicaCounts` 快照 + 两个累计 drop 计数器；`Program::state_replica_counts()` 暴露字段；cleanup 日志追加计数；`NINFER_STATE_REPLICA_PROBE=1` 输出 `[state-replica]` 行。 |
| 3. spilled 页不计 Host arena | `storage/checkpoint_accounting.h`（新）、`storage/checkpoints.cpp:580-613,642-682,693-773`、`program/program.h:208-215` | `checkpoint_footprint()` / `checkpoint_summary()` / `host_bytes_released()` 的 host bytes 改为 `host_arena_page_bytes(host_resident, spilled, stride)`（spilled→0）；`CheckpointSummary` 另报 `spilled_main_kv_pages/spilled_backend_kv_pages/spilled_kv_bytes`。 |
| 4. spilled 恢复 run 估算 | `storage/kv_restore_estimate.h`（新）、`program/planning/source.cpp:257-305` | `scan()` 按 `plan_kv_restore_runs()` 分段：连续 arena extent 合并成一条 H2D run；spilled 缺 Device 页每页单独成 run，并经 `kv_restore_run_work()` 把 on-demand Host restore（spill 文件读回 + 新单页 extent）折算成 +1 页 payload、+1 copy operation。**实际恢复路径未改。** |
| 5. host 单测 + 文档 | `tests/runtime/test_checkpoint_accounting.cpp`（新）、本文件 | 纯 host 测试，见 §3 / §4。 |

**超出 storage/planning 写范围但必要的改动（均为 count/log/控制流，不改策略）**：
`src/runtime/engine/context_cache/resource_manager.h`（第 1 项的可发布检查所在调用点）、
`src/models/common/text_arch/program/program.h`、`program/program.cpp`、`program/program_impl.h`、
`program/program_impl.cpp`（第 2 项公开字段/日志，及 `CheckpointSummary` 的 spilled 诊断字段）。
未触碰 `model_instance.cpp`、`execution/**`、`serve/**`、recipe、build-win、release、live。

## 2. 各项理由与语义

### 2.1 可发布检查前置（消除冗余 Device+Host 副本）
旧顺序：`export_checkpoint()` → `export_state()` → `lmcache_publishable_prefix()`。对 finish-time
Continuation（记录覆盖 721 token，prompt 只有 658）`export_state()` 已通过
`begin_device_to_host` + `publish_transfer(keep_source_replica=true)` 把 StateImage 变成 Device+Host
双副本（64,405,504 B 的 Host 副本 + 一次拷贝），随后才打 `publish skipped` 丢掉 payload。下一次
admission 的 `active low-slot cleanup` 便丢掉该 checkpoint 的 Device 副本（`dropped 1 host-backed
checkpoint device replica(s)`），Host 副本留在 RAM。

前置后：用 `summary.frontier` 做同一判定（`export_state()` 的 `valid_tokens == record.frontier ==
summary.frontier`，数值等价），不满足时在任何 export 之前打印同一条
`[lmcache] publish skipped: record covers %u of %zu token(s); a byte record needs a suffix` 并返回。
可发布记录的 export/发布路径完全不变；未发布记录不再产生 Host 副本（State 保持 DeviceOnly）、
不再有 64 MB 拷贝、也不再被 cleanup 当作 host-backed 丢 Device 副本。
注：第 1 项位于 `resource_manager.h`（`publish_to_cache` 的唯一调用点），这是唯一能改变检查顺序的位置。

### 2.2 StateImage 生命周期计数（可观测）
`StateReplicaCounts`（`detail::StateImageStore::replica_counts()`，经 `Program::state_replica_counts()`
公开）字段：

- 容量：`logical_capacity`、`device_capacity`、`device_occupied`
- 当前驻留：`active_device_states`、`active_host_replicas`、`host_backed_checkpoints`（Device+Host 的
  CheckpointImmutable，即日志里的 host-backed checkpoint）、`droppable_host_backed_checkpoints`
  （与 `drop_device_replica()` 同一谓词，不含 pin/pending）、`device_only_checkpoints`、
  `unreferenced_device_only_checkpoints`（与 `unreferenced_device_only_checkpoint()` 同一谓词）、
  `host_only_checkpoints`（Device 副本已丢、只剩 Host）、`reserved_or_other`
- 累计：`host_backed_device_replicas_dropped`（`drop_device_replica()` 成功次数；active low-slot
  cleanup / state grow / shrink / graph recapture 都汇到这里）、
  `device_only_checkpoint_records_dropped`（`release_checkpoint_owner()` 释放 DeviceOnly checkpoint
  记录所有者的次数；共享同一 StateImage 的多条记录各计一次）

可观测方式：
1. 代码：`program.state_replica_counts()`（新增公开 API，供 task-31 的 `/control/state.tiers` 等消费）。
2. 日志（默认，仅在原有 cleanup 行触发时追加，不增加新行）：
   ```
   [state-slot-major] active low-slot cleanup: dropped N host-backed checkpoint device replica(s), M unreferenced DeviceOnly checkpoint(s) (prefix cache entries may be dropped); lowest_free_base_slot=K | replicas active_device=.. host_backed=.. droppable_host_backed=.. device_only=.. unreferenced_device_only=.. host_only=.. | dropped_total host_backed_device=.. device_only_records=..
   ```
   原字段与前缀保持不变（可继续用原 grep）；追加字段给出当前占用和累计 drop。
3. `NINFER_STATE_REPLICA_PROBE=1`（opt-in）：在 `drop_checkpoint_state_image_device_replicas`、
   `drop_unreferenced_device_only_state_checkpoints_below`、以及 low-slot cleanup（含 0 drop 时）
   打印 `[state-replica] <tag> dropped=.. device=used/cap logical=.. active_device=.. active_host=..
   host_backed=.. droppable_host_backed=.. device_only=.. unreferenced_device_only=.. host_only=..
   other=.. | dropped_total host_backed_device=.. device_only_records=..`。

### 2.3 spilled 页不计 Host arena
`LogicalKVPageStore::host_resident()` 对 spilled 页仍为 true（spill 标记即其 Host replica），但
字节在 spill 文件里，不占 Host arena。新增纯谓词（`checkpoint_accounting.h`）：
`page_occupies_host_arena(host_resident, spilled) = host_resident && !spilled`、
`host_arena_page_bytes(..., stride) = page_occupies_host_arena ? stride : 0`。
下列三处改用它：
- `checkpoint_footprint()`：`usage.host_bytes` 不再计入 spilled 页（同 history 去重后）。
- `checkpoint_summary()`：`evictable_resources.host_bytes` 不再计入 spilled 页；新增
  `spilled_main_kv_pages`、`spilled_backend_kv_pages`、`spilled_kv_bytes` 单独报告 SSD 侧前缀量
  （纯诊断，不参与策略）。
- `host_bytes_released()`：`count` 回调里 spilled 页贡献 0 bytes（仍参与引用/可释放性判定）。
StateImage 的 host bytes 不涉及 spill，保持原样。`evictable main/backend_kv_pages` 与 device 计数不变。

### 2.4 spilled 缺 Device 页的恢复 run 估算
实际恢复（`binding.cpp collect()` → `context_transaction.cpp enqueue_context_transfers()`）对每个缺
Device 的页先 `ensure_host_resident()`，再按 Host extent 连续性分组 H2D：
- arena extent 内连续 `(extent, page_offset)` 的缺页合并成一次 H2D copy（`host_transfer_run_work(n)`）；
- spilled 页没有 arena extent：`ensure_host_resident()` 把该页从 spill 文件读入一个**新的单页 Host
  extent**，因此它既不能并入前一条 run，也不能被后一条 run 合并，并且多出一次 restore copy
  （文件读 + arena publish）。

`plan_kv_restore_runs()` 按此规则显式分段（spilled 页永远单独 `{pages=1, spilled_restore=true}`），
`kv_restore_run_work()` 把 restore leg 折算进同一条 `HostToDevice` requirement：`payload_bytes * 2`、
`copy_operations + 1`。`TransferWork` 没有 SSD 带宽/延迟维度，故这是保守近似；它只影响候选 checkpoint
排序/估价（`resource_manager` 的 `price_context_transfer_requirements`），不参与容量预留，也不改变
实际恢复或任何数值。正常 arena 连续页的估价与旧实现等价。

## 3. host 单测

`tests/runtime/test_checkpoint_accounting.cpp`（纯 host，无 CUDA）：
- `checkpoint_accounting`：`host_resident&&!spilled` 计数；spilled / 无 Host 副本为 0；2 arena +
  1 spilled 页 = 2 个 stride。
- `kv_restore_estimate`：空输入；连续 extent 合并；extent 变更 / offset 断档拆 run；连续 spilled
  页各自成 run；spilled 把两侧 arena run 拆开且自己单独成 run；spilled 标记压过 extent 相等；
  `kv_restore_run_work()` 对 arena run 不变、对 spilled run +1 页 payload、+1 op。
- `state_replica_counts`：`tally_state_replica` 覆盖 ActiveMutable / Both droppable 与 pinned /
  DeviceOnly unreferenced 与 referenced / HostOnly / ReservedDestination / Free；验证 task-35 后
  cleanup 前状态为 `host_backed_checkpoints=0`、`unreferenced_device_only_checkpoints=1`（无冗余
  Both 副本可丢），以及累计字段独立保存。
- 既有 `tests/runtime/test_checkpoint_backend_requirement.cpp`（task-20）保持通过。

独立编译运行（本机 g++，无项目构建）：
```
g++ -std=c++20 -O0 -Wall -Wextra -I src tests/runtime/test_checkpoint_accounting.cpp -o /tmp/ckpt_accounting_test
/tmp/ckpt_accounting_test    # checkpoint_accounting: ALL PASS
```

### 测试注册片段（由 lead 加入 `tests/cmake/RuntimeTests.cmake`；本任务不改共享 cmake）
```cmake
# task-35: three-tier state/checkpoint accounting - spilled pages hold no Host arena bytes,
# restore-run estimate (arena extents coalesce, spilled pages own one-page restore runs), and
# StateImage replica lifecycle classification. Pure headers, no Device.
ninfer_add_test(ninfer_checkpoint_accounting_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_checkpoint_accounting.cpp")
```

## 4. E2E 复现 / 验证（lead）

启动：同 live（q4native abliterated，`--max-context 262144 --max-concurrency 8 --prefill-chunk 4096
--kv-dtype rk4v4 --spec mtp --draft-tokens 7 --max-pending-requests 16 --controller-mode auto
--kv-capacity auto --kv-residency-slack-mib auto --kv-evict auto --wddm-evictable-budget
--preserve-thinking --default-max-tokens 65536 --vision`，LMCache attached，env
`NINFER_EXPERT_PROFILE=R:\.temp\qsa_stream\q4_expert_profile.bin`、`NINFER_PREFILL_HOST_STAGE=1`）。
新进程，对同一 658-token system+user prompt（max_tokens 64、temperature 0）**顺序发 3 次**。
可选：`NINFER_STATE_REPLICA_PROBE=1` 观察计数。

期望：
1. 3 次请求全部 HTTP 200，每次 `req#N done ... prompt 658 | output 64 | cache 652 (99.1%, checkpoint)`
   （第 2、3 次命中本进程 checkpoint；不再出现 task-20 的 `KV address space is not reservable for
   activation`、`KV checkpoint requirement exceeds committed frontier`）。
2. 第 1 次 finish 仍打印
   `[lmcache] publish skipped: record covers 721 of 658 token(s); a byte record needs a suffix`，
   但其后 **不应** 出现 `[state-slot-major] active low-slot cleanup: dropped 1 host-backed checkpoint
   device replica(s) ...`（若 cleanup 仍因其它 DeviceOnly 记录触发，第一个数应为 `0`，行尾追加的
   `host_backed=0 droppable_host_backed=0 ... dropped_total host_backed_device=0 ...` 可证）。
3. `NINFER_STATE_REPLICA_PROBE=1` 时，`[state-replica]` 行中 `host_backed=0`（已无冗余 Device+Host
   checkpoint），`dropped_total host_backed_device` 保持 0；`device_only_records` 随 finish/retire
   计数增长属正常。
4. spilled 记账：当 `kv_spill_status()`（`[spill]`）显示有 spilled 页时，`checkpoint_summary()` 的
   `evictable_resources.host_bytes` 不含 spilled 页、新增 `spilled_*` 字段 >0；`checkpoint_footprint()`
   / `host_bytes_released()` 的 host bytes 也不含 spilled 页（可用 host 单测 + 现有 host scrub/回归
   对照；需要 GPU 上的真实 spill 场景由 lead 复验）。

## 5. 风险 / 未覆盖

- **Continuation 变为 DeviceOnly 后的 cleanup 归类**：第 1 项后 finish Continuation 不再有 Host 副本。
  若它位于活跃低槽位且 device state 满，新进程下一次 admission 的 low-slot cleanup 可能把它归为
  `unreferenced DeviceOnly checkpoint` 并整条丢弃（旧行为是只丢 Device 副本、Host 记录保留）；
  对相同 prompt 无影响（Continuation(721) 本就因 frontier > prompt 不是候选，且 req#2 会主动
  retire 它），但对“更长后续请求复用 finish continuation”的场景，在 device state 满时会失去这条
  缓存（正确性不变，只影响命中率）。若需保留，应另行调整 cleanup 策略（例如把最新 Continuation
  排除在 low-slot DeviceOnly drop 之外），本轮按设计不做策略变更；日志/探针会把 `host_backed=0`
  与 `device_only_records` 增长显式呈现。
- **reclaim 报价仍读 stored `backend_frontier`**：task-20 只修正了 `refresh_history_requirements`
  的 backend 覆盖推导；imported 记录（stored backend_frontier=0）在 `reclaim.cpp` 的
  `retained_backend` 报价与 `checkpoints.cpp` 的 `checkpoint_resources/host_bytes_released` 相关
  聚合里仍按 0 计，会低估其保留的 backend 覆盖（只影响回收报价，非正确性）。属 task-20 已知遗留，
  本轮未扩大修改。
- **TransferWork 无 SSD 维度**：spilled 恢复的估价用“同方向 +1 页 payload、+1 op”近似，非真实
  NVMe 延迟模型；只影响候选排序。实际恢复仍按原路径（`ensure_host_resident` + H2D），不改。
- **`checkpoint_footprint` 的 `spilled` 语义**：只扣 host arena bytes；`device_pages`/evictable
  页计数不变；若 spilled 页同时有 Device 副本（少见），其 Device 占用仍计入（正确）。
- **未运行项目构建/GPU**：仅独立 g++ 编译运行了纯 host 测试（ALL PASS）；完整编译与 E2E 由 lead 做。
  并发队友正在改 `program.h/program_impl.h/program.cpp/prefill.cpp/text.*` 等共享文件，本任务在这些
  文件只加了独立小块（`StateReplicaCounts` API/声明/定义、`CheckpointSummary` 字段），未触碰其改动。
