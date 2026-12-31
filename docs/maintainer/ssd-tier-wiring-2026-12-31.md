# SSD 第三层运行期接线（task-37）：QSA backing + legacy spill + GC/配额/sparse/stats

日期：2026-12-31（收尾轮）。工作树 `H:\TeleAgentWorks\ninfer-4090-port\ninfer`（基线 `224ccabdd`，
含其他 agent 的未提交改动；本任务只改下列文件）。前置：
`docs/maintainer/ssd-tier-policy-2026-12-31.md`（task-34 纯策略）与
`docs/maintainer/three-tier-memory-design-2026-12-31.md` §5。

状态：**代码接线完成并通过 host 编译/测试**；未运行 ninja/CMake 构建、未跑 GPU/GPU 测试、未提交。
`model_instance.cpp` 不在写范围：启动 GC / `[tier-plan] ssd` 的接线 patch 见 §7（含可选的 Program
facade 与 `/control/state.tiers.ssd` 转发）。

## 0. 改动文件

| 文件 | 改动 |
|---|---|
| `src/runtime/engine/ssd_tier_runtime.h`（新，header-only） | UTF-8 path / PID / temp、卷余量采样、**统一启动 GC 执行器**（`execute_ssd_tier_gc`/`run_ssd_tier_startup_gc`/`ssd_env_gc_roots`/`ssd_tier_gc_last_summary`）、`ssd_os_pid_alive` |
| `src/runtime/engine/ssd_tier_policy.h` | `ssd_qsa_sparse_enabled` 收紧为 opt-in（仅 `"1"`）；新增 `ssd_unallocated_reservation_bytes`（QSA 逻辑容量扣减） |
| `src/ops/softmax_attention/qsa/kv_stream_host_tier.h/.cpp` | 目录走 `resolve_ssd_store_dir`；`plan_kv_stream_host_tier_backing`（总逻辑容量准入 + 显式 spill 预留）；`SsdConfig` 预规划入参；opt-in sparse（`FSCTL_SET_SPARSE` 在 `SetEndOfFile` 前）；`check_ssd_growth` 写前门（release_slot/flush_block/flush_all/resize/write_backing_block）；`ssd_stats()/ssd_counters()`；`[qsa-tier]` 日志 |
| `src/models/common/text_arch/state/qsa_stream_runtime.h/.cpp` | 构造前 GC；`plan_kv_stream_host_tier_backing` 总容量规划 + `[tier-plan] ssd store=qsa` 日志；`ssd_config` 传入各层；`ssd_stats()/ssd_counters()`；`[qsa-stream] host_tier` 追加 `sparse/grow/dir_source/qsa_logical_mib/free_mib` |
| `src/models/common/text_arch/program/program_impl.h/.cpp` | legacy spill 目录走 `resolve_ssd_store_dir`；启动 GC；`plan_ssd_volume_quota` 统一配额（显式容量不截断；auto 可缩减/禁用）；**同卷扣减 QSA 未分配逻辑预留**；`[spill]` 日志扩展；`ssd_spill_stats()`/`ssd_tier_stats()` |
| `src/core/kv_spill_file.h/.cpp` | 可选 sparse（构造第 5 参，默认读 `NINFER_KV_SPILL_SPARSE=1` opt-in；`FSCTL_SET_SPARSE` 在 `resize_file`/`SetEndOfFile` 前）；`try_write` 首次写前 `check_ssd_growth`（拒绝返回 `nullopt`）；`sparse()/allocated_bytes()/write_count()/grow_refusals()/last_growth_reason()` |
| `tests/runtime/test_ssd_tier_policy.cpp` | opt-in sparse 断言；`ssd_unallocated_reservation_bytes`；QSA+explicit spill 竞争；真实临时目录 GC 执行器测试（删除/保留/隔离） |
| `tests/test_kv_spill_file.cpp` | sparse 构造 opt-in、环境变量 opt-in/default OFF、逻辑长度/物理分配/round-trip |
| `docs/maintainer/ssd-tier-policy-2026-12-31.md` | 末尾补记：实际接线改为显式 opt-in（`=1`） |

未改：`model_instance.cpp`、`qsa_layer.cpp`、`execution/**`、`controller_recipe.h`、
`program.h/.cpp`、`src/serve/**`、`build-win/release/live`、共享 cmake（无新测试目标，沿用已注册的
`ninfer_ssd_tier_policy_test` 与 `ninfer_kv_spill_file_test`）。

## 1. 目录与 run 子目录（已接线）

按 store 独立解析（`resolve_ssd_store_dir`，优先级与 task-34 一致）：

| 优先级 | QSA backing | legacy spill | 布局 |
|---|---|---|---|
| 1 | `NINFER_QSA_HOST_TIER_DIR` | `NINFER_KV_SPILL_DIR` | 历史平铺：文件直接在该目录；QSA 名 `ninfer_qsa_tier_<pid>_<n>.bin` 不变；显式 spill 固定名 `ninfer-kv-spill.bin` 不变，auto 新名 `ninfer-kv-spill-<pid>-<stamp>-<seq>.bin` |
| 2 | `NINFER_TIER_SSD_DIR` | 同左 | `<root>/ninfer-run-<pid>/qsa/` 与 `<root>/ninfer-run-<pid>/legacy-spill/`（wiring 创建 run 子目录） |
| 3 | OS temp | 同左 | 同上的 run 子目录布局 |

- 非法/相对环境值：`resolve_ssd_store_dir` 返回 `ok=false`（`unsafe_path`/`invalid_directory`），
  QSA 与显式 spill 直接抛错、auto spill 走现有 `[spill] auto spill unavailable:` 降级；不会静默回退。
- 根目录必须已存在（QSA/统一根）；显式 `NINFER_QSA_HOST_TIER_DIR` 缺失时的报错保持
  `backing directory does not exist or is not a directory: <path>`（现有 `test_qsa_stream_host_tier`
  的断言兼容）。显式 `NINFER_KV_SPILL_DIR` 仍可由 `KVSpillFile` 在打开时创建（旧行为）。
- QSA 文件名仍用进程内静态 serial（多实例不冲突）；run 目录创建失败/根缺失均带路径报错。

## 2. 配额与 headroom（统一，同卷协调）

### 2.1 QSA 总逻辑容量准入（`QsaStreamRuntime` 构造，建任何层文件之前）

`plan_kv_stream_host_tier_backing(n_blocks, block_bytes, layers)`：

1. 仅当 `per_layer = n_blocks*block_bytes ≥ 512 MiB` 且 `NINFER_QSA_HOST_TIER_FILE != 0` 时请求
   SSD（与旧判据一致；RAM/malloc 后备不进配额）。
2. `requested = layers * per_layer`（C8+1M：10 × 2,097,152 × 2176 = 45,634,027,520 B = 42.5 GiB）。
3. 目录解析 + 校验/创建 run 目录。
4. 卷余量 `GetDiskFreeSpaceExW`/`std::filesystem::space`（最近存在祖先）后，用
   `plan_ssd_tier_quota`：QSA `policy=required`，共享 2 GiB headroom；**若 `NINFER_KV_SPILL_MB>0`
   且其目录与 QSA 同卷，则把显式 spill 容量作为 `explicit_capacity` 一并预留**（策略优先级
   explicit > required，保持显式 env 优先）。
5. `granted != requested`（`free_low`/`free_unknown` 等）→ 抛 `runtime_error`（detail 含
   `backing`、目录、需要/可用 MiB、reason；`QsaStreamRuntime` 的窗口减半重试不会把 backing 失败
   当作 pin 失败重试）。
6. 通过后把 `{preplanned=true, directory, sparse_requested, dir_source}` 作为 `SsdConfig` 传给
   每层 `KvStreamHostTier`，层内**不再**做旧的每文件 `free ≥ bytes + 2 GiB` 检查（sparse 下该检查
   失效；固定布局下总准入已覆盖）。单独构造 `KvStreamHostTier`（测试/其他调用方）仍走单文件
   等价检查，错误文案保持旧格式并追加 `reason=...`。

### 2.2 legacy spill 统一配额（`program_impl.cpp` 构造）

- 目录/文件名由 `resolve_ssd_store_dir` 生成（显式 `legacy_explicit_capacity=!auto_spill`）。
- 在 `QsaStreamRuntime`（位于 `DecoderState`/`PagedKVCache` 构造内）之后执行，因此可读取 QSA 统计：
  - 若 QSA 目录与 spill 根同卷（`ssd_volume_key_from_dir`），读取
    `qsa->ssd_stats()`，`prior_unallocated = ssd_unallocated_reservation_bytes(qsa.logical, qsa.allocated)`；
    `facts.free_bytes = max(0, space_now − prior_unallocated)`。
  - 理由：固定长度 QSA 已把全部容量计入当前 free（无需再扣）；**sparse** QSA 创建时只占少量簇，
    其未分配的逻辑预留必须从当前 free 中扣除，才能维持 `sum(逻辑容量) ≤ 启动 free − 2 GiB`
    （`prior_unallocated = logical − allocated`，`allocated` 用 `GetFileInformationByHandleEx`
    的真实 AllocationSize）。
  - 请求：`NINFER_KV_SPILL_MB>0` → `explicit_capacity`（不截断：放不下 → 抛错）；未设 → `automatic`
    （`minimum_grant_bytes = spill_extent_bytes`；`granted` 可小于 `requested`，`reason=automatic_reduced`；
    `< 1 extent` → 禁用，`[spill] auto spill unavailable: ...`，不挂文件）。
  - **无共享全局 ledger**：以上利用"QSA 先构造、spill 后规划"的顺序 + QSA 统计扣减完成同卷协调；
    显式 spill 的优先权在 QSA 规划阶段已预留，所以 QSA 不会吃掉显式 spill 的空间。多引擎进程/
    并发构造不共享状态（每个 Program 独立）。
- 行为差异（相对旧实现）：auto spill 现在在 Program 构造时按卷余量规划；空间不足时
  **启动即缩减或禁用**并打日志，而不是等到首次 spill 才在 `KVSpillFile` 报错；`KVSpillFile`
  构造/首次打开的 `free ≥ capacity + headroom` 检查保留为最后防线。

## 3. 启动 GC（`ssd_tier_runtime.h`）

- `run_ssd_tier_startup_gc()`：进程内 `std::call_once`。调用点：`QsaStreamRuntime` 构造（在
  residency/layer 创建之前）与 `ProgramImpl` spill 设置（在任何 spill 文件创建之前）；lead 在
  `model_instance` 的 `create_program` 之前调用也安全（先到先执行，后到返回缓存 summary）。
- 根目录：`NINFER_TIER_SSD_DIR`（安全绝对路径）否则 OS temp，作为 `unified`；另外
  `NINFER_QSA_HOST_TIER_DIR`（`legacy_qsa_dir`）与 `NINFER_KV_SPILL_DIR`（`legacy_spill_dir`）；
  两旧 env 指向同一目录时按 `unified` 扫一次；与统一根相同的目录不重复扫；不安全 env 跳过并告警。
- 枚举：仅根目录顶层文件 + `ninfer-run-<pid>/{qsa,legacy-spill}/` 的直接子文件（不递归、不触碰
  其它目录）；物理分配用 `GetCompressedFileSizeW`（sparse 文件按真实分配统计）。
- 分类/动作复用 `plan_ssd_gc`：dead-PID 严格自有文件 `delete_stale`；存活/未知 PID 保留；旧 2 字段
  auto spill（无 PID）仅给隔离建议；固定名 `ninfer-kv-spill.bin` 与无关文件永不删；显式目录里
  非本工具文件不会匹配。删除后仅移除变空的 `ninfer-run-<pid>` 目录（非递归）。
- 隔离：默认只删 `delete_stale`；`NINFER_SSD_GC_QUARANTINE=1` 时改为移动到
  `<root>/ninfer-quarantine/<relative>`（`delete_stale` 与 owner-unknown 建议都移动）。
- 日志：`[ssd-gc] root=... kind=... scanned=... live=... stale=... deleted=... reclaimed_mib=...
  owner_unknown=... unrelated=... fixed=... quarantined=...`；删除失败只计 `errors` 不抛。
- summary 通过 `ssd_tier_gc_last_summary()` 供 `ProgramImpl::ssd_tier_stats()`/lead patch 读取
  （`stale_files/stale_bytes/owner_unknown_files/live_files/removed/quarantined`）。

## 4. sparse（opt-in，默认关闭）

### 4.1 QSA backing（`NINFER_QSA_HOST_TIER_SPARSE=1` 才开启）

- 默认不设/其它值 → 完全旧的固定 `SetEndOfFile` 行为（`sparse=0`，不调用 `FSCTL_SET_SPARSE`）。
- 开启时，`CreateFileW` 后**先** `DeviceIoControl(FSCTL_SET_SPARSE)`，成功后再
  `SetFilePointerEx` + `SetEndOfFile(逻辑长度)`；失败打印 `[qsa-tier] sparse unavailable ...
  fallback=fixed` 并回退固定布局（`SsdReason::sparse_unsupported`）。
- 文件逻辑长度仍为完整 backing 字节；映射仍是 full-length `MapViewOfFile`（CPU 线性指针不变）。
- 写前门：仅 sparse 模式启用，覆盖所有 backing 写入点：
  - `release_slot`（dirty victim 淘汰）→ 失败抛出，victim 保持 mapped+dirty（不丢数据）；
    `pin_block`/`pin_blocks` 传播异常。
  - `flush_block` / `flush_all` → 先 reserve 再 memcpy；失败抛出，尚未 flush 的块保持 dirty；
    已 flush 的块保持已完成（安全）。
  - `resize_window` 淘汰块的 flush → 在改动 live window 之前一次性 reserve 全部被淘汰块；失败释放
    新分配并抛出，原窗口不变。
  - `write_backing_block`（checkpoint restore）→ 失败在拷贝前抛出，调用方（checkpoint restore）
    得到明确失败、窗口/backing 不变。
  计费：每层维护 `n_blocks` 位图（`written_bitmap_`，C8+1M 每层 256 KiB），只有**首次**写回一个块
  才计入 `additional = block_bytes`；`check_ssd_growth(required=true)` 的
  `store_logical_capacity_bytes = 备层逻辑容量`、`store_allocated_bytes = 已首次写回字节`；余量采样
  `GetDiskFreeSpaceExW`（按调用批次，非每块）。拒绝时 `growth_refusals_++`、日志
  `[qsa-tier] backing grow refused store=qsa reason=... need_mib=... free_mib=... free_known=...
  headroom_mib=2048 shortfall_mib=... allocated_mib=... logical_mib=... what=... path=...` 并抛
  `std::runtime_error("kv stream host tier: sparse backing grow refused (...)")`。
- 可观测：`backing_sparse()`、`backing_allocated_bytes()`（sparse: `GetFileInformationByHandleEx`
  AllocationSize；固定：逻辑容量；malloc：0）、`backing_bytes_written_` 累计、
  `ssd_stats()/ssd_counters()`。日志 `[qsa-tier] backing=file path=... bytes=... sparse=1
  allocated_mib=... free_before=... headroom_mib=2048 dir_source=... grow=sparse`；
  `[qsa-stream] host_tier ... sparse=1 grow=sparse dir_source=... qsa_logical_mib=... free_mib=...`。
- 启动 free 查询失败：`free_unknown` → 规划拒绝（相对旧实现"查询失败则跳过检查"是收紧；查询失败
  时无法证明 2 GiB headroom）。接线时未提供兼容开关（如需要可传 `allow_unmeasured_free=true`）。

### 4.2 legacy spill（`NINFER_KV_SPILL_SPARSE=1` 才开启，默认关闭）

- `KVSpillFile` 第 5 构造参数 `sparse`，默认实参 `kv_spill_sparse_opt_in()`（`NINFER_KV_SPILL_SPARSE == "1"`），
  所以 `HostKVExtentStore::ensure_spill_file()`（未改的 `host_kv_store.h`）的 auto 路径自动获得
  opt-in，无需改该文件；显式路径同样走默认实参。
- 构造：创建空文件后、`resize_file`（SetEndOfFile）前 `FSCTL_SET_SPARSE`；失败打印
  `[spill] sparse unavailable ...; fallback=fixed`。逻辑容量与 `free ≥ capacity + headroom` 准入检查
  不变（固定/稀疏相同）。
- `try_write`：仅 sparse 且该 slot 首次写入时 `check_ssd_growth(required=false,
  additional=bytes.size())`；拒绝返回 `nullopt` 并记录 `grow_refusals_`/`last_growth_reason_`/日志
  `[spill] grow refused store=legacy_kv_spill reason=...`（调用方 `HostKVExtentStore::spill` 保持原层
  数据并回滚/拒绝该页组，不覆盖旧槽）。`write_count()/allocated_bytes()` 供 stats。
- 非 Windows：sparse 请求直接回退固定（`sparse_=false`，行为同旧）。

## 5. 统计与日志

新增/扩展的访问器：

- `ninfer::runtime::SsdStoreStats KvStreamHostTier::ssd_stats() const;`
- `ninfer::runtime::SsdCounters KvStreamHostTier::ssd_counters() const;`
- `ninfer::runtime::SsdStoreStats QsaStreamRuntime::ssd_stats() const;`（聚合所有层：
  `enabled/file_created/sparse/dir/path/dir_source/growth_mode/requested/logical/allocated/written/
  free_known/free_bytes/refusal/refusal_count`）
- `ninfer::runtime::SsdCounters QsaStreamRuntime::ssd_counters() const;`
- `ninfer::runtime::SsdStoreStats ProgramImpl::ssd_spill_stats() const;`（plan 字段 + 实时
  `KVSpillFile` 的 `capacity/allocated/written/sparse/grow_refusals/restored`）
- `ninfer::runtime::SsdTierStats ProgramImpl::ssd_tier_stats() const;`（QSA+spill+GC summary+
  counters；`dir` 优先 QSA，其次 spill；`counters` 含 `qsa_backing_*`、`spill_writes`、
  `kv_restored`、`spill_grow_refusals`、`gc_*`）

日志字段：

- `[tier-plan] ssd store=qsa dir=... dir_source=... free_known=0|1 free_mib=... headroom_mib=2048
  usable_mib=... qsa_req_mib=... qsa_grant_mib=... reason=... sparse_req=0|1 spill_reserved_mib=...`
  （`QsaStreamRuntime` 构造，一次；`spill_reserved_mib>0` 表示同卷显式 spill 已被预留）。
- `[qsa-tier] backing=file path=... bytes=... sparse=0|1 allocated_mib=... free_before=...
  headroom_mib=2048 dir_source=... grow=sparse|fixed`（每进程首个 tier）。
- `[qsa-tier] sparse unavailable path=... (Win32 error N); fallback=fixed`。
- `[qsa-tier] backing grow refused store=qsa reason=... need_mib=... free_mib=... free_known=...
  headroom_mib=2048 shortfall_mib=... allocated_mib=... logical_mib=... what=... path=...`。
- `[spill] auto capacity=... extent=... file=... free=... dir_source=... headroom_mib=2048
  req=... MiB reason=... (lazy: created on first spill)`（保留旧前缀字段；`capacity` 现在是授予值，
  `req` 是请求值；缩减时 `reason=automatic_reduced`）。
- `[spill] explicit capacity=... extent=... file=... dir_source=... headroom_mib=2048 sparse=0|1`。
- `[spill] auto spill unavailable: ... (reason=...)`（启动规划拒绝）。
- `[spill] grow refused store=legacy_kv_spill reason=... need_mib=... free_mib=... headroom_mib=...
  shortfall_mib=... path=...`（前 3 次）。
- `[ssd-gc] ...`（见 §3）。
- `/control/state.tiers.ssd` 字段映射沿用 task-34 文档 §8；`ProgramImpl::ssd_tier_stats()` 可直接
  填 `TierStateObservation` 的 `ssd_dir/ssd_free_mib/ssd_headroom_mib/qsa_capacity_mib/
  qsa_allocated_mib/qsa_written_mib/spill_capacity_mib/spill_allocated_mib/spill_written_mib/
  stale_files/qsa_backing_reads/kv_restored`（`kv_spill_need/kv_spill_freed` 仍由
  `HostKVExtentStore` 侧计数，本任务未改 `host_kv_store.h`，保持未观测/既有来源）。

## 6. 测试结果（本机）

```text
# 1) 纯策略 + 运行时 GC 执行器（含真实临时目录/文件）
g++ -std=c++17 -Wall -Wextra -Wpedantic -Werror -I src tests/runtime/test_ssd_tier_policy.cpp
  -> ok (exit 0)   [MinGW-W64 g++ 16.2.0; C++20 同]
MSVC cl /std:c++20 /W4 /WX /EHsc /I src tests\runtime\test_ssd_tier_policy.cpp
  -> ok (exit 0)

# 2) KVSpillFile（含 sparse opt-in、默认 OFF、round-trip）
g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror -I src tests/test_kv_spill_file.cpp src/core/kv_spill_file.cpp
  -> ok (exit 0)
MSVC cl /std:c++20 /W4 /WX /EHsc /I src tests\test_kv_spill_file.cpp src\core\kv_spill_file.cpp
  -> ok (exit 0)

# 3) 修改的运行期 TU 语法/类型检查（无 GPU 运行）
g++ -std=c++20 -Wall -Wextra -fsyntax-only -I src -I include -I <CUDA 13.5 include>
    src/ops/softmax_attention/qsa/kv_stream_host_tier.cpp
    src/models/common/text_arch/state/qsa_stream_runtime.cpp      -> exit 0
g++ -std=c++20 -Wall -Wextra -fsyntax-only -I src -I include -I third_party -I <CUDA include>
    src/models/common/text_arch/program/program_impl.cpp           -> exit 0
MSVC cl /std:c++20 /W4 /EHsc /Zs /DNOMINMAX /DWIN32_LEAN_AND_MEAN ...（同上三文件） -> 无 error
```

测试新增点摘要：`test_ssd_tier_policy.cpp` 新增/更新 `sparse env: 仅 "1" 开启`（`yes`/`10`/unset 均
关闭）、`ssd_unallocated_reservation_bytes` 边界、显式 spill 10 GiB + QSA 42.5 GiB 竞争（显式先得、
QSA 因 2.5 GiB 缺口被拒）、真实目录 GC 执行器（current pid run 保留；dead pid run 的 qsa/spill
删除 + 空 run 目录移除；dead run 内 `notes.txt` 保留使目录保留；平铺 dead qsa 删除；owner-unknown
`ninfer-kv-spill-123-4.bin` 与固定名 `ninfer-kv-spill.bin`、`README.txt` 保留；`quarantine_enabled`
时移入 `ninfer-quarantine/`）。`test_kv_spill_file.cpp` 新增 `test_sparse_constructor_opt_in`、
`test_sparse_env_opt_in`（默认 OFF 固定布局；`=1` opt-in；MSVC 下断言物理分配 < 逻辑容量；
MinGW 的 libstdc++ fstream 会把 sparse 文件物化，测试在该编译器下只断言 ≤ 容量并把严格断言留给
MSVC/CMake 构建）。

未运行：`build-win` ninja/CMake 构建、`ninfer_qsa_stream_host_tier_test` 等 GPU 测试（需 lead 在
GPU 环境复测；现有测试的"缺失显式目录报错"和 malloc 小 tier 行为保持，预期兼容）。

> 收尾更新：§7 的 model_instance 启动 GC/`[tier-plan] ssd` 与 §7.1 的 `Program::ssd_tier_stats()`
> 转发已应用；`Engine::ssd_tier_observation()` + `GenerationService` + `control.cpp` 也已接线，
> `/control/state.tiers.ssd` 的 dir/free/headroom/qsa_*/spill_*/stale_files 现在来自实时
> `SsdTierStats`（未观察到时仍为 null/unobserved）。见
> `three-tier-memory-design-2026-12-31.md` §11.3。

## 7. 给 lead 的 model_instance / Program / serve 接线 patch

> 行号基于当前工作树（其他 agent 并发改动会移动；以下按上下文定位）。`model_instance.cpp`、
> `program.h/.cpp`、`src/serve/**` 均不在本任务写范围，未修改。

### 7.1 `src/models/common/text_arch/program/program.h` / `program.cpp`（转发）

`program.h`（`kv_spill_status()` 附近，:649）加声明（需要包含 `runtime/engine/ssd_tier_policy.h`）：

```cpp
    [[nodiscard]] ninfer::runtime::SsdTierStats ssd_tier_stats() const;
```

`program.cpp`（`:337` `kv_spill_status` 之后）：

```cpp
ninfer::runtime::SsdTierStats Program::ssd_tier_stats() const { return impl_->ssd_tier_stats(); }
```

### 7.2 `src/runtime/engine/model_instance.cpp`：启动 GC + `[tier-plan] ssd`

1) 文件头 include 区（`#include "runtime/engine/tier_budget.h"` 附近）加：

```cpp
#include "runtime/engine/ssd_tier_runtime.h"
```

2) 在 `[tier-plan]` 的 SSD 估计块之前（当前 `tier_input.ssd.qsa_backing_request_bytes =
   tier_qsa_backing_bytes;` 之前，约 `:8328`）插入启动 GC，使同函数的 SSD 余量估计看到清理后的
   空间（`run_ssd_tier_startup_gc()` 进程内只执行一次；QSA runtime/Program 后续调用复用缓存）：

```cpp
    // task-37: unified SSD-tier startup GC (idempotent, once per process). Runs before the SSD
    // estimate so stale backing/spill files are reclaimed first.
    const auto ssd_gc = ninfer::runtime::run_ssd_tier_startup_gc();
    if (ssd_gc.executed) {
        std::fprintf(stderr,
                     "[tier-plan] ssd-gc roots=%llu stale=%llu removed=%llu reclaimed_mib=%.1f "
                     "owner_unknown=%llu quarantined=%llu\n",
                     static_cast<unsigned long long>(ssd_gc.roots),
                     static_cast<unsigned long long>(ssd_gc.stale_files),
                     static_cast<unsigned long long>(ssd_gc.removed_files),
                     static_cast<double>(ssd_gc.removed_bytes) / 1048576.0,
                     static_cast<unsigned long long>(ssd_gc.owner_unknown_files),
                     static_cast<unsigned long long>(ssd_gc.quarantined_files));
        std::fflush(stderr);
    }
```

3) 把 SSD 余量估计的 ad-hoc env 探测（当前 `:8341-8358`：
   `tier_input.ssd.volume_known = false; try { ... NINFER_QSA_HOST_TIER_DIR ... } catch (...) {}`）
   替换为统一策略解析（支持 `NINFER_TIER_SSD_DIR` 与 run 子目录）：

```cpp
    tier_input.ssd.volume_known = false;
    {
        using namespace ninfer::runtime;
        SsdDirRequest qsa_request;
        qsa_request.store = SsdStoreKind::qsa_backing;
        qsa_request.pid = ssd_current_pid();
        qsa_request.temp_dir = ssd_temp_dir_utf8();
        const SsdStoreDir qsa_dir =
            resolve_ssd_store_dir(qsa_request, &ssd_process_env, nullptr);
        SsdDirRequest spill_request;
        spill_request.store = SsdStoreKind::legacy_kv_spill;
        spill_request.pid = qsa_request.pid;
        spill_request.temp_dir = qsa_request.temp_dir;
        spill_request.legacy_explicit_capacity = true;
        const SsdStoreDir spill_dir =
            resolve_ssd_store_dir(spill_request, &ssd_process_env, nullptr);
        const SsdStoreDir* chosen =
            qsa_dir.ok ? &qsa_dir : (spill_dir.ok ? &spill_dir : nullptr);
        if (chosen != nullptr) {
            const SsdSpaceSample space = ssd_volume_free_bytes(chosen->root);
            tier_input.ssd.volume_free_bytes = space.free_bytes;
            tier_input.ssd.volume_known = space.known;
            std::fprintf(stderr,
                         "[tier-plan] ssd dir=%s dir_source=%s free_known=%d free_mib=%.1f "
                         "headroom_mib=2048 qsa_req_mib=%llu spill_req_mib=%llu\n",
                         chosen->root.c_str(), ssd_dir_source_name(chosen->source),
                         space.known ? 1 : 0,
                         static_cast<double>(space.free_bytes) / 1048576.0,
                         static_cast<unsigned long long>(
                             tier_input.ssd.qsa_backing_request_bytes >> 20),
                         static_cast<unsigned long long>(
                             tier_input.ssd.legacy_spill_request_bytes >> 20));
            std::fflush(stderr);
        } else {
            std::fprintf(stderr, "[tier-plan] ssd dir unavailable (%s)\n",
                         (!qsa_dir.ok ? qsa_dir.detail : spill_dir.detail).c_str());
            std::fflush(stderr);
        }
    }
```

4) 在 `device.synchronize(); program.complete();`（当前 `:8990-8991`）之后追加真实 SSD 统计行
   （依赖 §7.1 的 `Program::ssd_tier_stats()`；此时 QSA host tier 与 legacy spill 都已构造，
   `[tier-plan] ssd` 估计行在此之前）：

```cpp
    if (instance->program) {
        const auto ssd = instance->program->ssd_tier_stats();
        const auto ssd_mib = [](std::uint64_t bytes) {
            return static_cast<double>(bytes) / 1048576.0;
        };
        std::fprintf(
            stderr,
            "[tier-plan] ssd-live dir=%s dir_source=%s free_known=%d free_mib=%.1f "
            "usable_mib=%.1f qsa_capacity_mib=%.1f qsa_allocated_mib=%.1f "
            "qsa_written_mib=%.1f qsa_sparse=%d qsa_reads=%llu qsa_writes=%llu "
            "spill_capacity_mib=%.1f spill_allocated_mib=%.1f spill_written_mib=%.1f "
            "spill_sparse=%d spill_refusal=%s stale_files=%llu owner_unknown=%llu\n",
            ssd.dir.c_str(), ninfer::runtime::ssd_dir_source_name(ssd.dir_source),
            ssd.free_known ? 1 : 0, ssd_mib(ssd.free_bytes), ssd_mib(ssd.usable_bytes),
            ssd_mib(ssd.qsa.logical_capacity_bytes), ssd_mib(ssd.qsa.allocated_bytes),
            ssd_mib(ssd.qsa.written_bytes), ssd.qsa.sparse ? 1 : 0,
            static_cast<unsigned long long>(ssd.counters.qsa_backing_reads),
            static_cast<unsigned long long>(ssd.counters.qsa_backing_writes),
            ssd_mib(ssd.spill.logical_capacity_bytes), ssd_mib(ssd.spill.allocated_bytes),
            ssd_mib(ssd.spill.written_bytes), ssd.spill.sparse ? 1 : 0,
            ninfer::runtime::ssd_reason_name(ssd.spill.refusal),
            static_cast<unsigned long long>(ssd.stale_files),
            static_cast<unsigned long long>(ssd.owner_unknown_files));
        std::fflush(stderr);
    }
```

5) 现有 `[plan] ssd` 早镜像（`attach_expert_cache` 内 `core::KvSpillView spill;` 附近，约 `:1706-1731`）
   保持不改即可（它只是 KV 层计划镜像，不知道真实文件）；真实容量/路径/refusal 以
   `[tier-plan] ssd-live` / `Program::ssd_tier_stats()` 为准。

### 7.3 `/control/state.tiers.ssd`（可选，serve 由 lead/task-31 合并）

`TierStateObservation`（`src/serve/control.h:47-100`）已有 ssd 字段。最省事的接线：Engine 增加
`SsdTierStats ssd_tier_stats() const`（`engine.cpp` 里 `instance_.program->ssd_tier_stats()`，
program 为空返回默认值）→ `GenerationService` 转发 → `/control/state` handler 填：

```cpp
const auto ssd = service_->ssd_tier_stats();
tiers.ssd_dir = ssd.dir;
tiers.ssd_free_mib = ssd.free_known ? ssd.free_bytes / kMib : std::nullopt;
tiers.ssd_headroom_mib = static_cast<double>(ssd.headroom_bytes) / kMib;
tiers.qsa_capacity_mib = static_cast<double>(ssd.qsa.logical_capacity_bytes) / kMib;
tiers.qsa_allocated_mib = static_cast<double>(ssd.qsa.allocated_bytes) / kMib;
tiers.qsa_written_mib = static_cast<double>(ssd.qsa.written_bytes) / kMib;
tiers.spill_capacity_mib = static_cast<double>(ssd.spill.logical_capacity_bytes) / kMib;
tiers.spill_allocated_mib = static_cast<double>(ssd.spill.allocated_bytes) / kMib;
tiers.spill_written_mib = static_cast<double>(ssd.spill.written_bytes) / kMib;
tiers.stale_files = static_cast<std::int64_t>(ssd.stale_files);
tiers.qsa_backing_reads = static_cast<std::int64_t>(ssd.counters.qsa_backing_reads);
tiers.kv_restored = static_cast<std::int64_t>(ssd.counters.kv_restored);
```

（`TierStateObservation` 还可扩展 `ssd_dir_source`、`qsa_sparse`/`spill_sparse`、`ready` 等字段；
task-34 文档 §8 的扩展字段可按需加入 `tier_state_json`。）

## 8. 风险 / 未覆盖

1. **未做 ninja/CMake 构建与 GPU 运行**：仅 host 测试 + 三个 TU 的 g++/MSVC 语法检查。需 lead 构建并
   跑 `ninfer_qsa_stream_host_tier_test`（应有行为不变：小 tier malloc 路径未改；缺失显式目录报错
   文案保持）以及 262K/C8 冒烟。
2. **sparse 默认关闭**：`NINFER_QSA_HOST_TIER_SPARSE=1` 才启用；默认 4K 请求的 QSA backing 仍按旧
   行为固定占盘（验收目标需要 lead 在 GPU 门禁中开启 opt-in 验证：4K 请求 `qsa_allocated_mib`
   仅少量、262K/C8 满写保留 ≥2 GiB headroom）。
3. **QSA 写回拒绝的传播**：`release_slot`/`pin_block(s)`/`flush_block`/`flush_all`/
   `drop_window_mappings`/`resize_window`/checkpoint 写回在 sparse 余量不足时会抛
   `std::runtime_error`（数据保留在窗口/调用方缓冲，不丢不覆盖）。调用方（qsa_layer/decode/
   checkpoint 捕获路径）在极端磁盘满场景会看到请求级失败；需 lead 确认所有上层路径都能把异常转成
   请求错误而非进程中止（本轮未改 qsa_layer/decode）。正常路径（未开启 sparse 或余量充足）不抛。
4. **sparse 写入粒度为块上界**：首次写回按 `block_bytes` 计费（2176 B），NTFS 实际簇分配（4 KiB
   对齐）可能略高；2 GiB headroom 吸收，统计 `allocated_mib` 用真实 AllocationSize。
5. **free_unknown 收紧**：QSA 启动时卷余量查询失败现在拒绝（旧实现跳过检查）。极少数重定向/远程
   卷可能行为变化；如需旧语义可在 `plan_kv_stream_host_tier_backing`/独立检查传
   `allow_unmeasured_free=true`（当前未加 env 开关）。
6. **auto spill 启动期缩减/禁用**：旧实现启动不检查、首次 spill 才失败禁用；新实现 Program 构造
   时规划并可能缩减容量（`automatic_reduced`）或直接禁用（`free_low`/`free_unknown`/同卷 QSA 预留
   挤压）。日志/`ssd_spill_stats()` 可见 reason。`NINFER_KV_SPILL_MB` 显式模式仍全给或抛错。
7. **GC 的 PID 复用**：沿用"PID 存在即保留"的保守规则；不可归属的旧 2 字段 auto spill 仅建议隔离，
   默认不删。`NINFER_SSD_GC_QUARANTINE=1` 可整体改为隔离。
8. **同卷协调无全局 ledger**：依赖 QSA 先、spill 后的构造顺序与 `qsa->ssd_stats()` 扣减；若未来
   改变构造顺序或增加第三个 SSD store，需引入共享 ledger（task-34 文档 §9.3）。
9. **legacy spill sparse 的 `KVSpillFile` 首次写检查**：`check_ssd_growth` 按 `additional=bytes.size()`
   对首次写入 slot 计费，但 `KVSpillFile` 打开时的 `free ≥ capacity + headroom` 检查仍按完整容量
   （未扣 QSA 未分配预留，逻辑上因 QSA 规划已保证足够而通过；若外部进程抢占磁盘，打开可能失败并
   走既有 auto 禁用/显式抛错）。
10. **MinGW host 测试差异**：MinGW libstdc++ 的 `std::fstream` 会使 sparse 文件物化（MSVC 正常）；
    测试已按编译器分别断言，生产构建（MSVC）验证 lazy allocation。`ninfer_kv_spill_file_test` 在
    CMake（MSVC）下会执行严格 `< capacity` 断言。
