# Legacy paged KV 第三层 spill（SSD）维护说明（2026-12-31）

- 审计/修改状态：**已实现并通过构建**（本轮 lead/verifier：build 通过，6/6 ctest 通过）；未在本文档中新增 GPU 运行。基线 HEAD `b0907668c`，改动在工作树（未提交）。
- 涉及源码：`src/core/kv_spill_file.{h,cpp}`、`src/models/common/text_arch/program/storage/host_kv_store.h`、`storage/checkpoint_export.cpp`、`transactions/binding.cpp`、`program/program_impl.cpp`、`program/program.h`、`program/program.cpp`、`program/program_impl.h`、`tests/test_kv_spill_file.cpp`；lead 另接线 `model_instance.cpp` 的 `[plan] ssd` 早镜像（见 §4）。

## 1. 适用范围：这条第三层到底管什么

三级关系（只对 **legacy paged KV**）：

| 层 | 持有者 | 说明 |
|---|---|---|
| L1 显存 | `DeviceKVPagePool` / `LogicalKVPageStore` | 设备页池，按 page-in/eviction 窗口换入换出 |
| L2 内存 | `HostContextArena` + `HostKVExtentStore`（`host_kv_store.h`） | host-only extent；由 `NINFER_KV_HOST_MB`/`--host-context-mib` 决定 arena 预算（默认约一半空闲物理 RAM，floor 4 GiB；plan tiered 时 planner 也会抬高） |
| L3 SSD | `KVSpillFile`（`src/core/kv_spill_file.*`） | host extent 分配失败时把页写到文件槽，读回经 `ensure_host_resident()`；文件销毁时删除 |

- **C8+1M 的主体 KV 不在这一层。** controller auto 在 `max_context >= 128k` 时默认启用 **QSA streamed**，其真实 KV/QSA index 在 `KvStreamHostTier` 的 pageable（≥512 MiB 为磁盘 temp-file backing）host tier；legacy 分页 KV 只剩很小的 dummy 平面（rk4v4 下 8×1M 约 366 MiB；q4native C8+1M 基线 `[host-kv] extents=1 pinned=64MiB`，QSA 侧 `ninfer_qsa_tier_*.bin` 约 42.5 GiB）。QSA 第三层/窗口设计见 `docs/maintainer/qsa-1m-host-tier-architecture.md`（qsa-1m 负责）。
- 本层实际服务：**streamed 关闭时的 legacy paged QSA 路径**、streamed 场景下的小 legacy 平面/其 checkpoint、以及设备 KV 池小于逻辑时由 demote/page-in 走到的 host 页。它**不作用于** QSA stream 的 4-token-block host authority。
- 默认不改变无 spill 路径：KV 能放进 Device+RAM 时自动 tier 只做策略登记，不建文件、不写盘；已有显式 `NINFER_KV_SPILL_MB` harness/脚本继续可用。

## 2. 自动 lazy spill 策略

决策点在 `program_impl.cpp:333-406`（策略计算）与 `:536-590`（挂载）。`host_bytes == 0` 时没有 legacy host KV，也就没有第三层。

| `NINFER_KV_SPILL_MB` | 行为 |
|---|---|
| 未设/空 | 若存在 legacy host KV 且有逻辑 KV 页：**自动**启用，`automatic=true`；容量按下列公式计算；文件 **lazy**，首次真正需要 spill 才创建 |
| `> 0` | 显式容量（MiB），最小 clamp 到 **1 个 extent**（extent = 所有 layout 中最大 `page_stride`）；启动时按历史行为创建/截断文件，`automatic=false` |
| `= 0`（或负数） | 显式禁用，不挂文件；`[spill]` 不启用 |

自动容量公式（`program_impl.cpp:352-404`）：

```
logical_kv_bytes =
    text_store: max(pool.capacity_pages, execution_tables.logical_page_capacity * max_concurrency) * loop_passes * stride_text
  + backend_store: max(pool.capacity_pages, execution_tables.logical_page_capacity * max_concurrency) * stride_backend   (若有 backend)
spill_capacity = max(logical_kv_bytes + host_kv_payload_bytes, spill_extent_bytes)
```

- `spill_extent_bytes` 取所有 `HostKVPageLayout::page_stride` 的**最大值**，一个文件槽 = 一个页（`stride <= extent` 时只写前 `stride` 字节；大于 extent 的页在 `spill()` 里直接拒绝）。
- 额外 `host_kv_payload_bytes` 是 planner 认为 Host arena 要吸收的 payload，作为 restore 时避免“文件已满且 arena 还被 Host extent/StateImage 占着”的余量。容量是真实的磁盘承诺：Windows/NTFS 上 `resize_file` 走 SetEndOfFile，会立即按全长分配 cluster（QSA team 实测 256 MiB SetLength 后 C: free 立即 -256 MiB），不能理解为“写多少占多少”。
- 路径：`NINFER_KV_SPILL_DIR` 非空则用之，否则 `std::filesystem::temp_directory_path()`；不写源码目录。
  - 显式模式：`<root>/ninfer-kv-spill.bin`（保留历史文件名，兼容 `.temp/kv-regress/b2_spillfile.ps1`）。
  - 自动模式：`<root>/ninfer-kv-spill-<steady_clock stamp>-<atomic seq>.bin`（每 Program 实例唯一，避免并行引擎共用 temp 冲突）。
- **首次 spill 才建文件**：`HostKVExtentStore::enable_auto_spill()` 只存路径/容量；`prepare()`/`prepare_for_restore()` 在 arena 分配失败后调用 `spill_redundant()`，其中 `ensure_spill_file()` 才 `make_unique<KVSpillFile>`。启动日志只打印 `[spill] auto capacity=... extent=... file=... (lazy: created on first spill)`，真正打开时打印 `[spill] opened file=... capacity=... slots=... extent=...`。
- **定长与磁盘余量校验**：`KVSpillFile` 构造先建目录，再查询目标卷 `std::filesystem::space(parent_path)`（无 parent 用 `current_path`）；要求 `available >= total_bytes + kSpillDiskHeadroomBytes`（默认 **2 GiB**，`kv_spill_file.h`）后才创建/截断文件并 `std::filesystem::resize_file(total_bytes)`。检查在建文件之前，失败不会留下文件。`space` 查询失败（ec）时保守允许，并只打印一次 `[spill] disk-space check unavailable (...); allowing ... without a free space guarantee`。注意目录可能尚不存在：构造先 `create_directories` 再查 space；启动日志里的 free 是“向上找到最近存在父目录”的 best-effort 值。
- **空间不足行为**：自动模式由 `HostKVExtentStore::ensure_spill_file()` 捕获构造异常，设置 `auto_spill_failed_=true`、返回 nullptr，打印 `[spill] auto spill disabled: KV spill file needs X MiB free (Y MiB file + 2048 MiB headroom) but the target volume has Z MiB available: <path>`，不抛穿启动/请求；显式 `NINFER_KV_SPILL_MB>0` 在 Program 构造时直接抛出同一信息（含路径/需求/可用 MiB）。目录/建文件/`resize_file` 失败同样处理：自动降级（可能先打印 `[spill] auto spill unavailable: ...`）、显式抛异常。`[spill] auto capacity=... extent=... file=... free=... MiB (lazy: created on first spill)`（free 查询失败显示 `free=unknown`）。`NINFER_KV_SPILL_DEBUG` 打开 `[spill] file=... slots=... extent=...` 与每次 `[spill] need=... freed=... candidates=...`。

## 3. 本轮修复的正确性缺口

1. **满文件不再 LRU 覆盖（free-slot only）**：旧 `KVSpillFile::write()` 在满时覆盖最旧槽，但原页面的 `HostKVPageReplica.spill_slot` 仍指向该槽，会静默读到别的页。现在 `try_write()` 只用 `!occupied` 槽，满返回 `nullopt`；`write()` 仅作为抛 `runtime_error("KV spill file is full")` 的包装。`host_kv_store::spill()` 用 `try_write`，满则把该 extent 留在原层并返回失败；`[host-kv] budget exhausted ... spill file gave nothing back` 是可观测拒绝，不是损坏。
2. **spill/restore/abort 异常安全**：
   - `spill()` 多页写文件过程中任一页 `try_write` 满或 I/O 抛错：回滚已写槽、恢复 owner-map、不 detach 页面，不把异常抛穿 `prepare()`（`note_spill_failure` 限 3 条 `[spill] refused: ...`）。
   - `restore()` 先记 markers、再 detach；detach 部分失败回滚已 detach；`prepare_for_restore()`/`file.read()` 失败时 `abort()` 释放 unpinned reservation、恢复 markers 与 owner-map，槽仍归 markers，页不丢两层的副本。`abort()` 改为只对 `source_pins != 0` 的页 unpin（`prepare_for_restore` 本来不 pin，旧代码会对它 `std::terminate()`）。
   - 零引用且无 Device 副本的 spilled 页在 `restore()` 入口直接拒绝（detach 会释放 descriptor、没有可附着目标），由 `release_unreferenced()` 回收。
   - `spilled_owners_`（slot → page/store）在 restore 期间临时移除、失败时恢复，避免 `prepare_for_restore()` 内的 `spill_redundant()` 把正在恢复的槽当 stale 丢掉。
3. **`checkpoint_export` 先处理 spilled**：spilled 页仍 `host_resident()==true`（spilled marker 本身就是 Host replica），旧分支先走 `page_view()`（其 extent 无效）直接 `return nullopt`，导致 spilled 页无法导出。现在主循环与 loop-pass 导出都先判 `spilled(page)`：`read_spilled()` 从 `host_kv_extents->spill_file()` 按 `replica.spill_slot` 读 stride 字节，要求 `file->extent_bytes() >= stride`，I/O/异常返回 `nullopt`；不修改页状态（只读导出无需把页拉回 arena）。未 spilled 页保持 Host → Device 的旧顺序。
4. **跨 store 腾挪**：`spill_redundant()` 旧代码只扫 `extent.page_store == &pages`，main/backend 共用 Host arena 时互相无法腾挪（旧 `b2_spillfile` 证据的 `[spill] need=82575360 freed=0 candidates=0`）。现在按每个 extent 自己的 `page_store` 校验 valid/pin/spilled/device/epoch 并计量，候选按“先仍有 Device 副本（redundant）→ 再最冷”排序，任一 store 的 extent 都可为当前请求让出 arena。
5. **零引用 spilled 回收**：`release_reference()` 因 `host_replica` 存在不释放 descriptor；旧 `release_unreferenced()` 只扫 Published Host extent，不扫 spilled marker，长跑会泄漏 descriptor 与文件槽。现在 `release_unreferenced()` 遍历 `spilled_owners_`：stale（已恢复/槽不匹配）丢弃；`references==0 && active_references==0 && source_pins==0 && !device_resident` 的 marker 调 `detach_spilled_replica()`（释放 descriptor）并 `file.release(slot)`。另 `reclaim_redundant_spilled()` 在每次 spill 前回收仍有 Device 副本的 spilled 槽（纯冗余副本，优先把容量让给唯一副本页）。
6. **descriptor 预算**：`program_impl.cpp:663-674` 的 `logical_pages` 仍按 `max(pool.capacity_pages, execution_pages*C) + (host_bytes + spill_capacity_bytes)/stride` 计，spilled 页在恢复/回收前一直占逻辑 descriptor；只加 host_bytes 会在自动 tier 填满后 `descriptors exhausted`。
7. **stride**：文件 extent 取最大 layout stride，而不是旧的 `minimum_kv_stride`；`spill()` 防御性检查 `stride==0 || stride>file.extent_bytes()` 拒绝。一个 extent 多页仍按每页一个文件槽写（与 per-page replica 对齐），release 后复用。
8. **writable tail**：`binding.cpp:1244-1257` 对 borrow checkpoint 的尾页，若尾页是 spilled，旧 `release_page_replicas()` 因 `can_release_page_replica()` 看到无效 extent 而抛 `private tail Host replica is still in use`。现在 spilled 走 `drop_spilled_replica()`（Device tail 即将被重写，安全丢 marker + 释放槽），未 spilled 仍走原 extent release。
9. **重试与 arena 限制**：`prepare()`/`prepare_for_restore()` 通过 `allocate_with_spill()` 循环“分配→spill→再分配”，直到成功或无更多可 spill（旧代码只重试一次，且可能因 arena 碎片/多 extent 反复失败）。注意 spill 只释放 arena allocation，不会 unmap `HostContextArena` extent；**单个 page group 本身必须能装进 host arena 的单次 allocation 预算**（旧 `-HostMb 128` 对 79 MiB group 失败就是这个原因，见 §5）。

## 4. `Program::kv_spill_status()` 与 TierPlan 镜像

- `program.h:315` 新增 `struct KvSpillStatus`，`Program::kv_spill_status() const`（`program.cpp:337` → `ProgramImpl::kv_spill_status()`，实现在 `checkpoint_export.cpp:325`）。字段：`enabled / automatic / file_created / failed / capacity_bytes / extent_bytes / resident_extents / spilled_bytes / restored_bytes / file_size_bytes / path`。
- 语义：
  - 显式 `>0`：`enabled=true, automatic=false, file_created=true`，`capacity_bytes` 为文件 extent 容量（已按 extent 取整），`file_size_bytes` 为打开文件当前长度；
  - 显式 `=0`：`enabled=false, automatic=false`，容量/路径为 0/空；
  - 未设 env 自动：`enabled=true, automatic=true, file_created=false`（lazy，尚未首次 spill 时 `file_size_bytes=0`，但 `capacity_bytes/path` 已给出预期值）；`ensure_spill_file()` 失败后 `enabled=false, failed=true`；
  - 无 legacy host KV（`host_kv_extents==null`）时全 false。`resident_extents/spilled_bytes/restored_bytes` 仅文件已打开后有效。
- **TierPlan 镜像**：`model_instance.cpp:1563-1586` 在 `attach_expert_cache()` 里、Program 还没创建，因此按同一策略做“早镜像”：`NINFER_KV_SPILL_MB` 已设时 `enabled = mib > 0` 并显示 `cap=<mib> MiB` 或 `none (NINFER_KV_SPILL_MB=0)`；未设且有 host budget 时 `enabled=true, cap="auto (lazy; sized from logical KV capacity)"`；否则 none。`[plan] ssd` / `kv_spill` 字段由此展示。
- 早镜像只是**近似**：它不知道 Program 最终是否创建 `host_kv_extents`（`host_bytes/min_stride` 的 extent 数、逻辑 KV 是否非零）。真实是否启用、实际容量/路径/文件是否创建/占用统计应以 `Program::kv_spill_status()` 为准（目前没有生产调用点，可用于后续 `/control/state`、日志或诊断探针；改动 model_instance 时不要再次从 env 自行推导实际文件状态）。

## 5. 验证方法

### 5.1 构建与单测

```powershell
cmake --build build-win --target ninfer ninfer-perplexity ninfer-serve ninfer_kv_spill_file_test -j 4
build-win\tests\ninfer_kv_spill_file_test.exe        # 或 ctest --test-dir build-win -R ninfer_kv_spill_file_test
```

上一轮（space-guard 之前）lead/verifier 构建通过，**6/6 ctest 通过**（含 `ninfer_kv_spill_file_test`）；本轮新增 `test_disk_space_guard` 后需 verifier 重编 `ninfer_kv_spill_file_test` 复核。`tests/test_kv_spill_file.cpp` 覆盖：构造后文件长度 = 容量（固定长度）、两槽 round-trip/计数、**满文件 `try_write` 返回 nullopt 且旧槽内容不变、`write` 抛 runtime_error、仅显式 release 后复用该槽**、double release、oversized write 拒绝、读空槽拒绝、析构删除、**磁盘余量拒绝（用不可表示的 `disk_headroom_bytes=SIZE_MAX` 确定性触发，检查报错含需求/可用 MiB 且不留下文件）**。注意现有构造调用在单测里显式传 `disk_headroom_bytes=0`，避免测试机自身 free < 2 GiB 时误失败；生产默认仍为 2 GiB。

### 5.2 legacy spill 端到端（已有 harness）

现有 `H:\TeleAgentWorks\repo\.temp\kv-regress\b2_spillfile.ps1`（precision、`--max-context 65536`、`NINFER_KV_EVICT_WINDOW=128`、`NINFER_KV_EVICT_SINK=1`、`NINFER_KV_PAGE_IN_PROBE=4`、`--kv-evict on --kv-evict-window 4`、`--host-context-mib 2048`）：

```powershell
# 在 pwsh 7 下运行；NINFER_LMCACHE_RESTORE=0 让第二个请求走冷路径，真正触发 host-only spill
# （否则 req#2 命中本地 checkpoint cache，不会压 host arena）。
# -KeepFamilyDefaults 必须加：默认脚本会把 expert host arena 压到 1024 MiB，precision 的
# complement 4292 experts 放不进 ~1474 个 host routed slots，static host-leg 不可行，落到
# dynamic window placement + 4292 unslotted experts + WDDM 压力，请求会停在 materializing。
$env:NINFER_LMCACHE_RESTORE='0'
# 显式 spill 臂（HostMb 必须是 256：该 recipe 的单次 page group=79 MiB，旧默认 128 装不下）
.\.temp\kv-regress\b2_spillfile.ps1 -KeepFamilyDefaults -HostMb 256 -SpillMb 256 -Prompt prompt_mid.txt -MaxNew 24
# 对照/高 RAM 臂：HostMb 1024 不触发 spill，同 window 下输出应与 spill 臂逐字一致
.\.temp\kv-regress\b2_spillfile.ps1 -KeepFamilyDefaults -HostMb 1024 -SpillMb 256 -Prompt prompt_mid.txt -MaxNew 24
Remove-Item Env:NINFER_LMCACHE_RESTORE
```

- 旧证据：`b2c_spill256.err.log` 的 `HostMb 256` 已出现 `[spill] need=82575360 freed=82575360 candidates=2`；旧默认 `HostMb 128`（`b2_spillfile.evidence.txt`）因 79 MiB group 大于 64 MiB arena extent 且 budget 无法扩容而 `candidates=0`/`budget exhausted`，**不是** spill 覆盖问题，验证时不要把 `HostMb` 设到装不下最大 group。
- 该脚本默认 `prompt_mid.txt` 约 14.7k tokens（<resident=432 pages）；只触发冗余 spill 时可能所有 spilled 页仍有 Device 副本，不能证明 host-only → SSD → 回读。要证明完整链路，用约 30k-token prompt（`prompt_mid.txt` 重复两次，>432 pages），让 demote 产生无 Device 副本的 host-only extent、Host 装不下时 spill、后续 decode/page-in 经 `ensure_host_resident()` 从文件读回；观察 `[spill] need=... freed=... candidates=...`（freed>0）、`[kv-page-in] ... refetched>0`、`NINFER_KV_PAGE_IN_TRACE`/pool dump，且请求完成输出与高 RAM 对照臂一致。
- 自动策略臂：复制脚本/清空 `NINFER_KV_SPILL_MB` 赋值（`HostMb 256`、`NINFER_KV_SPILL_DEBUG=1`），预期只出现 `[spill] auto capacity=... (lazy: created on first spill)`，**首次请求触发 spill 时**才出现 `[spill] opened file=...`；spill 目录在启动/首个请求前为空，进程正常退出后文件被删除。显式 `-SpillMb 0` 应完全不创建文件、不出现 `[spill] opened`；容量过小应看到 `[spill] refused: KV spill file is full`/`[host-kv] budget exhausted ... refusing this group`，不得静默错误输出。
- 磁盘不足臂：`NINFER_KV_SPILL_DIR` 指向小容量卷/配额目录（或单测里合成 headroom；真机可用很小的 VHD/内存盘）。显式 `NINFER_KV_SPILL_MB` 大于 `free - 2 GiB` 时应在启动抛出 `KV spill file needs ... MiB free (... but the target volume has ... MiB available: <path>)`；自动模式下启动只打印 `[spill] auto ... free=...`，首次请求触发 spill 时才打印 `[spill] auto spill disabled: KV spill file needs ...` 并降级（若 host 装不下则退化为 `budget exhausted` 拒绝，不会写满盘）。
- **2026-12-31 根因与修复（已改 engine，见下）**：precision + `kv_dtype bf16` + 65K 等没有专门 measurement 的 KV dtype 时，`profiles/` 里只有 fp8/int8/rk4v4 profile；`apply_family_decode_defaults()` 的 precision-seed 策略因没有 policy-dir 候选而把 legacy root `expert-profile.bin`（全零，30720 floats）丢弃 → `policy=dynamic/phase=bootstrap`。没有 route prior 时 static host-leg 不装 seat，host-only complement experts 每步从 host 取（24-token 请求实测 prefill 仅 7.4 tok/s；14.7k prompt 需 ~33 分钟，看起来像挂死）；同时默认脚本的 `NINFER_EXPERT_HOST_ARENA_MB=1024`（不加 `-KeepFamilyDefaults`）让 complement 4292 > host routed slots ~1474，static host-leg 不可行 → dynamic window placement + 4292 unslotted + WDDM free ~400 MiB，请求停在 `materializing 1`。修复：precision 没有直接候选时从 `profiles/` 选同 bucket 的最近实测 profile（fp8→int8→rk4v4）作为 `policy candidate ... (measured kv fallback for bf16)` seed；加上 `-KeepFamilyDefaults` + `NINFER_LMCACHE_RESTORE=0` 后实测通过：req#1 8.0 s（prefill 3.21k tok/s）、req#2 3.4 s 且日志出现 `[spill] need=82575360 freed=82575360 candidates=2`、pool dump `spilled_pages=205 spilled_bytes=268697600 fetched_pages=1`、spill 文件 267,386,880 B；`-HostMb 1024` 高 RAM 对照不触发 spill；两臂 r1（冷首请求）内容逐字一致（85 chars）；r2 在旧 Dec14 证据里也存在 run-to-run 变化（旧 b2b/b2c 的 r2 不同），不作为逐位门。Dec14 旧成功日志用的也是 family-defaults 的 host arena（27639 MiB / static seats 4292），不是 1024 MiB 臂。

### 5.3 默认数值回归

- canonical no-env precision/q4native 24-id 与 PPL(512/256) 按 `docs/maintainer/canonical-benchmark.md` 运行；默认无 spill 需求时：日志应有 `[spill] auto ... (lazy...)`，不应有 `[spill] opened`，`%TEMP%`/临时目录不应出现 `ninfer-kv-spill-*.bin`。
- spill 臂与同 window/同 device 配置的高 RAM 臂 24-id/内容逐位一致；带 eviction window 的输出不能直接与无 window 的 golden 比较（window 会按设计 mask 可见历史），只能 A/B 对照。PPL 工具（CausalScoring）不接受 `NINFER_KV_EVICT_CAPACITY`，默认 no-env PPL 作为 PPL 回归门。
- C8+1M streamed 场景：无 env serve 基线的 `[host-kv] extents=1 pinned=64MiB` 应保持不变，自动 spill 不建文件；主体 KV 的 SSD/内存 tier 归 QSA streamed host tier（qsa-1m 的测试覆盖）。

## 6. 残余风险与后续

1. **`checkpoints.cpp` 账户口径（不在本轮 scope）**：`checkpoint_footprint()`、`checkpoint_summary()`、`host_bytes_released()` 仍把 `host_resident()`（含 spilled marker）按 host arena 字节计数。spilled 页实际不占 Host arena，回收账会高估可释放 host  bytes，可能多触发一次 evict/spill；不影响正确性。后续应把 `pages.spilled(page)` 从 host_bytes 口径中扣除。
2. **`planning/source.cpp:270-282` 估算**：对无 Device 副本的 spilled 页直接 `host_replica()`，无效 extent 会让 run 分组按每页新 run 计；只是 Host→Device 传输工作量估算（实际恢复由 `context_transaction.cpp` 的 `ensure_host_resident()` 完成），不读数据、不影响正确性，后续可把 spilled 视为需恢复的 run。
3. **无锁假设**：`KVSpillFile` 只有一个 `std::fstream`，无内部互斥；Program 的 prepare/spill/restore/export/publish 在引擎串行化下调用。若未来 export 在后台线程与 spill/restore 并发，需要加锁或每线程文件句柄。
4. **定长预留/磁盘满**：`resize_file` 在 NTFS 立即按全长占盘（不是 sparse）；首次建文件前已做 `free >= capacity + 2 GiB` 校验，空间不足时自动模式在首次 spill 禁用 tier、显式模式启动报错。校验通过后磁盘仍可能被其他进程写满，此时 `write()` 失败会被 `spill()` 回滚并拒绝该页组（`[spill] refused` / `budget exhausted`），不会静默丢数据；请求可能以此失败。`space` 查询失败时保守允许（仅 warning），没有自动换目录/换盘策略；自动容量约 0.7 GiB（C8+1M legacy plane）到数 GiB（dense），需预留至少 capacity+2 GiB。
5. **异常退出残留**：自动文件名唯一，正常析构删除；进程崩溃/kill 会留下 `ninfer-kv-spill-*.bin`（无启动 GC）。显式模式沿用固定名 `ninfer-kv-spill.bin`，同一 `NINFER_KV_SPILL_DIR` 被多个引擎共用会冲突（建议每 run 独立目录，harness 已如此）。
6. **容量边界**：自动容量上界是逻辑 KV 上限 + `host_kv_payload_bytes`；若 checkpoint/COW 产生超出该上界的独立页，文件可满并安全拒绝。要跑通更大工作集可显式给更大的 `NINFER_KV_SPILL_MB`（descriptor 预算随之增加）。
7. **Host arena 单次分配上限**：spill 只能让已分配的 Host extent 释放 allocation，不能减少 `HostContextArena` 已映射 extent 字节；如果请求的单个 page group 大于 arena 预算/最大 extent 能给的连续空间，仍会 `budget exhausted`。强制 spill 验证应保证 `HostMb` ≥ 单个最大 page group（本机 precision/65k recipe 用 256 MiB，见 §5.2）。

## 7. Reviewer 速查

- **auto spill 路径**：`program_impl.cpp:333-406` 计算容量（未设 env → `auto_spill=true`；>0 显式；=0 禁用）；`:536-590` 调 `HostKVExtentStore::enable_auto_spill`（不建文件）并打印 `free=...`；`host_kv_store.h:870-898` 的 `ensure_spill_file()` 在 `spill_redundant()`（`:296-371`）首次需要时创建并捕获异常（含磁盘余量不足→`auto_spill_failed_`）；`KVSpillFile` 构造做 free-space 校验（`capacity + 2 GiB` headroom）后定长 `resize_file`（`kv_spill_file.cpp:21-90`）。
- **checkpoint_export spilled 分支**：`checkpoint_export.cpp:49-63` 的 `read_spilled`；主循环 `:82-104` 与 loop-pass `:125-154` 都先 `spilled(page)` 再 `host_resident(page)`；未 spilled 才走 `page_view`/临时 Host extent；异常返回 `nullopt`，不抛穿导出。
- **单测覆盖**：`tests/test_kv_spill_file.cpp:64-101` 满文件拒绝/旧槽内容不变/显式 release 复用；`:103-136` 释放复用/越界/空槽；`:138-163` 磁盘余量拒绝（合成 headroom，报错含 MiB/available，不留下文件）；`:36-62` 文件长度与析构清理。GPU/host-only store 的 spill/restore 行为由 `.temp/kv-regress/b2_spillfile.ps1` 端到端覆盖（§5.2）。
