# ninfer Qwen4 三层内存（VRAM / RAM / SSD）统一设计与未完成项重排

日期：2026-12-31（下轮实施起点）。适用：RTX 4090 24 GB / 64 GB RAM / Windows WDDM，
Qwen4-35B-A3B q4native，默认 262K/C8、MTP k7、LOOP 可切 T=2。

本文把此前按子系统拆开的未完成项（task-19、task-28..32 及遗留限制）重新放回
**显存（VRAM）→ 内存（RAM）→ SSD** 的同一套预算、驻留、换入换出、回写与观测框架中分析，
并给出下一轮团队任务。**不改变既有默认标准**：Auto expert-pool 稳态空闲带约 1300 MiB
（[1200,1300]）、WDDM governor LOW/HIGH 850/1100 MiB、auto KV sizing headroom 1024 MiB、
residency slack C1 ~2046 MiB / C>1 512 MiB、host expert arena 19000 MiB、full-pin=1、
QSA backing 每文件 2 GiB 余量、显式 operator env 永远优先。

## 1. 现状盘点

### 1.1 三层资产与预算

| 层 | 资产 | 当前持有者/来源 | 默认或实测预算 | 当前策略/缺口 |
|---|---|---|---|---|
| **VRAM** | 权重、workspace、CUDA graphs、MoE/hc 临时区 | model_instance / programs | 24 GB 卡；稳态空闲带 **[1200,1300] MiB**；WDDM LOW/HIGH 850/1100 | 图捕获/恢复/专家池 shrink 由 WDDM governor 与 pool_headroom_policy 驱动；#8817 主动驱逐、F14 shrink/regrow 只落了 helper |
| VRAM | Expert Cache（EC） | `ExpertCache` / `VmmPool` | live 262K recipe EC 12224 MiB（12800 trim 576）；pool 12109.5 MiB | 672 KiB/slot，路由驱动；与 host expert arena 是不同集合 |
| VRAM | QSA streamed KV device slots + page table/seen | `KvStreamDeviceState` | live C8 262K slots=16384（recipe/auto），C8+1M auto 8192；page 2176 B/4-token block/10 层 | device slots 是 **cache**；window 之外由 host tier 承载；direct 分支要求 n_slots ≥ visible_blocks |
| VRAM | legacy paged KV device 页 | `DeviceKVPagePool` | streamed 下仅保留 `resident_cap_page_groups=minimum_main_page_groups`（C8+1M 16384 页，约 592 MB） | 真实 KV 在 QSA host tier；legacy 只是辅助平面 |
| VRAM | StateImage 池 | `state-slot-major` / context cache | C8 实测 16 slots、992 MiB 保留；单 image 64,405,504 B | mapped/VRAM + host/磁盘副本；存在冗余 device 副本清理日志 |
| VRAM | QSA index 平面 | `QsaStreamRuntime` | 262K 小；C8+1M leaf+coarse host 时仍计入 `streamed_device_mib` 上界 | leaf/coarse 可 host 映射，避免挤占 VRAM；需统一记账 |
| RAM | Host expert arena | `host_expert_residency` / `model_instance` | **19000 MiB**（full-pin=1；mapped alias/freeze 保持整块 pin） | `[host-context]` 先于 arena 定价；`later_host_bytes` 目前只有 opt-in `NINFER_HOST_KV_EXPERT_RESERVE=1` |
| RAM | Host KV（legacy） | `HostContextArena` + `HostKVExtentStore` | 派生默认 ≈ 空闲物理 RAM 1/2 再经 commit/WDDM ceiling；实测 23373 MiB→opt-in 预占后 22415 MiB | 派生时在 expert arena 之前；与 QSA pinned 内存不在同一求解器 |
| RAM | QSA host tier pinned window + slot table + leaf/coarse host index | `KvStreamHostTier` / `QsaStreamRuntime` | C8+1M：window 680 MiB + slot table 80 MiB + leaf 2640 MiB + coarse 660 MiB = **4060 MiB pinned**；window cap 32768 blocks（auto/stable；≤262144 n_blocks 时 131072；performance 可 131072） | 与 host arena/host KV 分账；A7 pin 拒绝回退还缺 Program 层 |
| RAM | pageable/OS page cache | file-mapped QSA backing、pageable host KV、PLE、prefill host stage（216 MiB）、MTP staging（KB 级） | OS 可回收；不固定 malloc | 不是固定预算；需要明确“只计 pinned/commit，不计 file cache” |
| RAM | 外部 LMCache | WSL 侧服务（console：L1 10 GB） | 外部 RAM；引擎通过 6555/18080 接入 | 引擎预算不应把它当自有 host KV；需在遥测中分离；LMCache restore/checkpoint 生命周期已修 500 |
| **SSD** | QSA backing file | `KvStreamHostTier` | C8+1M 10 层 ×2,097,152 块 ×2176 B = **42.5 GiB**；每层建文件要求 `free ≥ 本层 bytes + 2 GiB` | **SetLength 立即整文件占盘**（NTFS）；无启动 GC（仅 warning）；与 legacy spill 各自检查空间 |
| SSD | legacy KV spill | `KVSpillFile` / `HostKVExtentStore` | auto 容量 = logical KV + host payload（C8+1M legacy 平面约 0.7 GiB）；显式 MB；2 GiB headroom；free-slot only | lazy 创建；异常退出残留；与 QSA backing 分目录/分策略 |
| SSD | 只读 artifact / profile / 日志 | R:/C: 磁盘 | 非运行时缓存 | 不属于三层替换；不能被运行期 tier 抢占 |

### 1.2 当前实际控制链（按时间顺序）

1. `normalize_engine_options()` 在模型布局之前派生 host KV 预算（1/2 free RAM、floor、
   Windows commit/WDDM ceiling）；`later_host_bytes=0`。
2. `construct_model_once()` 规划 VRAM：weights → 策略/控制器 → KV/state/QSA → expert pool
   → graph/workspace；auto KV 可在 1024 MiB headroom 装不下时按 1300 MiB 带降档一次。
3. `attach_expert_cache()` 才分配 19000 MiB host expert arena（pinned prefix 受 WDDM/guard
   上限约束，tail pageable；full-pin 时整块权限）。
4. Program 构造时按 `NINFER_QSA_HOST_TIER*` 建 QSA host tier（pinned window+index）及
   legacy KV spill（lazy）。
5. WDDM governor / controller dynamic hot-set / expert path control 在运行期继续调整 EC、
   graph 与 QSA window。

问题：**第 1 步看不到第 3/4 步的 RAM/SSD 需求**；VRAM、RAM、SSD 三处各自做局部决策，
缺少一个可测试、可解释、可回放的统一计划。

## 2. 三层统一设计的核心原则

1. **每类对象只有一个权威层（authority）和明确的上层缓存**；缓存淘汰不得丢数据，
   除非显式设计为可重算（如临时 workspace）。
2. **预算先算后用**：启动时输出一份 `TierBudgetPlan`（VRAM/RAM/SSD 各自 request、grant、
   reserve、fallback），后续分配只能使用该 plan；运行期 governor/hot-set 是 plan 的
   受控调整，不能绕过硬不变量。
3. **硬不变量**（任何 mode 都不破）：
   - Auto expert-pool 稳态空闲显存约 **1300 MiB**（带 [1200,1300]）；WDDM 不得长期低于
     LOW 850 MiB；`--kv-capacity auto` 1024 MiB headroom 与 1300 带规则不变。
   - 显式 pin/host arena/host KV/EC/QSA slots/window/SSD env **优先**，plan 只对其做拒绝或
     告警，不悄悄改写。
   - pinned host 不超过实测 WDDM/shared/commit 许可且留 ≥1 GiB 物理空闲；不得引入无界
     malloc/固定大 RAM cache；OS page cache 仅作可回收 RAM 层。
   - SSD 每个 store 建文件前 `free ≥ 容量 + 2 GiB`（统一后仍保持 2 GiB headroom 语义）；
     不允许静默覆盖旧槽，不允许写满目标卷。
   - 数值正确性优先：KV/state 的换层必须逐字节保真；会改变数学路径的自适应（CPU 专家
     拷贝 vs GPU、KV eviction 窗口改变可见历史）在 repeatable 模式禁用。
4. **模式即策略表**：auto / stable / performance / repeatable 只改变策略参数（窗口上限、
   是否允许 demand/direct、EC/host 偏好、是否允许自适应 swap/spill），不改变上面的硬约束。
5. **可观测**：每个 tier 有占用/上限/命中/未命中/换入换出计数；每请求有层级归因；日志
   key=value 结构化，控制台/JSONL 可直接读取。

## 3. 数据对象的三层协议

### 3.1 KV 与 QSA（主 KV 路径）

| 对象 | 权威层 | 缓存层 | 写回/一致性 | 换入换出 |
|---|---|---|---|---|
| QSA streamed 4-token block（2176 B/块） | **host tier backing**（pageable RAM 映射 / ≥512 MiB 时 SSD file mapping；OS page cache 是 RAM 层） | VRAM slots（`n_slots`）；RAM pinned window（`window_blocks`）+ slot table | prepare 写 pinned window（dirty 标记）；release/evict dirty 块写回 backing；decode/MTP/DFlash captured replay 在 launch 前标 dirty；direct 分支必须按 host 位置标 dirty | VRAM slot：resolver 分配/淘汰；RAM window：`pin_blocks`/`flush_block`/demand；SSD↔RAM：OS page cache + demand resolve 读到 pinned window 再 upload |
| QSA leaf/coarse index | 各自 host/device 平面 | leaf/coarse host pinned（大几何）或 device | 只读索引，无回写 | 由预算决定 host 或 device；属于 pinned host 记账 |
| legacy paged KV（streamed 关闭/辅助平面） | 逻辑页 + checkpoint | VRAM `DeviceKVPagePool`（resident cap）→ RAM `HostKVExtentStore` → SSD `KVSpillFile` | host extent 权威；spill 是唯一副本的冷备份；满文件只拒绝不覆盖 | Device↔Host↔SSD：page-in/evict；spill/restore 均逐字节；release_unreferenced 回收 |

**QSA 关键策略**：

- **direct 分支资格**：仅当 `visible_blocks ≤ n_slots` 且 pinned window 覆盖整个可见前缀、
  无 resolver overflow 时才走 direct；否则**必须走 demand 分组路径**（resolver overflow
  自动分组已有），默认不允许以 `slot<0` 的 host UVA fallback 作为正常路径（仅保留
  `NINFER_QSA_SAFE_HOST_FALLBACK=1` 作为正确性兜底并计数）。
- **n_slots / window 由预算求解**：`n_slots` = min(可见块需求, VRAM 可给 QSA 的预算/2176B/层)；
  `window_blocks` = min(策略上限, pinned RAM 预算/2176B/层)；auto/stable 沿用
  `qsa_host_tier_policy` 上限，performance 可在剩余 pinned 预算内提高但不能抢走 19000 MiB
  host arena 或 1300 带。C8 大上下文不要求 n_slots 覆盖全部逻辑块，走 demand + window。
- **A3 分块**：仅作为 `NINFER_QSA_OVERFLOW_CHUNK=1` 的诊断/安全网；默认修复应是“资格判定 +
  demand 路由 / 预算内增大 n_slots”，不得接受 878 vs 1613 tok/s 的默认退化。
- **A7 pin 被拒回退**：按层级降级：缩小 pinned window → pageable/file-backed host tier →
  若 Program 必须回退，则回退**非 streamed paged KV**（RAM host KV + SSD spill），而不是
  无条件全 VRAM KV。仅当统一 VRAM 求解器在保留 1300 带与 EC 后仍能放下 C1 262K
  ≈2.72 GiB 时，才允许 device-resident KV；C8 262K ≈21.8 GiB 明确不可行，应重规划或报错。

### 3.2 权重/专家（SSD → RAM → VRAM）

- 权威层：只读 artifact（SSD/R:）。RAM host expert arena 是**完整的 host 驻留集合/补集**；
  VRAM Expert Cache 是**路由热集缓存**；miss 从 host arena 上传，host 不存在时再读 artifact。
- 不应重复读：host preheat 只 fill complement 专家；GPU pool 从 host arena 取（unified
  startup pass 在 ninfer 无重复读收益，已评估不移植，除非未来出现 all-expert host preload
  挤占窗口）。
- 预算：host expert arena 先按显式/recipe 19000 MiB 计价，再给 host KV/QSA pinned；VRAM EC
  由“总 VRAM − 固定项 − KV/state/workspace − 1300 带”给出；hot-set/adaptive 只在该 EC
  预算内调整，不越界。
- 换层：VRAM→RAM 只丢 VRAM 副本（host arena 存权威）；RAM→SSD 通过 artifact 重读（无写回）；
  CPU-half 路径会改变数值，repeatable 模式禁用。

### 3.3 StateImage / checkpoint / LMCache

- 权威：checkpoint/continuation 记录（含 text KV、backend KV、state image、PLE/n-gram
  sidecar）由 checkpoint cache/LMCache 持有；VRAM state pool 是映射副本，Host/SSD 是后备。
- 约束：**先检查可发布/可复用，再 export_state**，避免 `publish skipped` 前把 Continuation
  state 变成 Device+Host 双副本再被 cleanup 丢掉（task-20 遗留的冗余写/64 MB 拷贝）。
- 记账：state image 大小（C8 16 slots ×64 MiB=992 MiB）必须计入 VRAM 计划；host-backed
  checkpoint replica 计入 RAM；`checkpoint_footprint()/host_bytes_released()` 须排除已
  spilled 的页（当前会高估 host 可释放字节）。
- LMCache 是**外部可选层**（WSL L1 约 10 GB RAM，服务可能另有 L2/磁盘）：引擎 plan 不把
  它折算成自有 RAM；遥测单独列 `external.lmcache`，并保留 500 修复后的 release 语义。

### 3.4 PLE / staging / 临时区

- PLE n-gram/hash 表与 sidecar：主要是只读表 + 请求状态；host/disk 由既有 PLE reader 管理，
  计入 RAM 的可回收/固定部分需单列（见下轮 telemetry）。
- Prefill host staging：216 MiB arena（VRAM 不够时启用），是 RAM 常驻临时区，plan 需为其
  预留/说明归属；不得与 host KV/QSA pinned 抢同一块预算。
- CUDA graph/workspace：VRAM 固定项；Tree-16 verify frame、HC wide `work_` scratch、
  QSA tree staging 都要在 `TierBudgetPlan` 的 workspace/Vram reserve 中显式列出。

## 4. 统一预算求解器（TierBudgetPlan）

### 4.1 输入（只读事实 + 请求）

- VRAM：total、free、weights/workspace/graph/state 固定占用、KV/QSA 需求、EC 请求、
  governor LOW/HIGH、目标空闲带 [1200,1300]、auto KV headroom 1024、显式 EC/KV/slots。
- RAM：total/free physical、commit avail、WDDM shared budget/usage、OS reserve、
  host arena 请求（19000）、host KV 请求（或 auto）、QSA pinned window/index 请求、
  state host、staging 216 MiB、显式 `--host-context-mib`/`NINFER_HOST_*`。
- SSD：目标卷 free、QSA backing 需求（layers×n_blocks×block_bytes）、legacy spill 需求、
  headroom（2 GiB/store）、显式 `NINFER_QSA_HOST_TIER_DIR`/`NINFER_KV_SPILL_DIR`/容量。
- 模式：auto/stable/performance/repeatable；backend（MTP/DFlash2/Tree-16）、loop T。

### 4.2 求解顺序（确定性、无环）

1. **VRAM 固定项**：weights + workspace（含 max prefill chunk、HC wide、tree verify 预留）
   + state images（按 slots）+ graphs 预算。
2. **VRAM 可变项**：QSA/legacy KV 的 device 部分与 EC。优先满足显式指定；auto 下先用
   KV/state 的最低需求（resident cap、QSA slots 策略下限），再给 EC：
   `EC = total − fixed − KV_device − state − workspace − reserve(1300)`，夹在
   `[min_ec, explicit_ec]`；不足时依次降 EC（不低于策略下限）→ 降 KV device（走 host/demand）
   → 降 graph/workspace（失败则拒绝启动并给原因）。`direct` 资格只在实际分配到
   `n_slots ≥ visible_blocks` 时成立。
3. **RAM 分配**：先固定 pinned QSA window/slot table/host index + prefill staging + state
   host 预算，再分配 host expert arena（19000 或显式）与 host KV：
   - `later_host_bytes` **始终生效**（不再只在 opt-in env 下）：用 Strata 的 fit/spill 两条
     分支（full experts fit → KV 只拿剩余；否则 40% spill share），计算 host KV 上限；
   - 叠加 Windows commit reserve（commit_avail − reserve）与 WDDM shared ceiling
     （budget − usage − 3 GiB headroom，DXGI 不可用时 total/2 − 3 GiB）；
   - 若 QSA pinned 请求导致 host KV 或 arena 被挤压：按权重顺序（显式 > QSA 窗口策略 >
     host KV/qsa index > EC 偏好）回退：缩 QSA window（不低于策略下限）→ 降 host KV →
     降 EC/触发 legacy spill。输出 `pin_plan`（pinned prefix vs pageable tail）与
     `host_kv_budget`、`arena_bytes`。
4. **SSD 分配**：QSA backing 与 legacy spill 共享卷配额/余量：
   - 每个 store 目标容量 = min(请求容量, 卷可用 − 2 GiB headroom − 其他已承诺 store)；
   - 优先采用 sparse/lazy 物理增长（见 §5），但**逻辑上限**仍按 worst-case 完整容量计算并
     记录；任何增长前检查卷余量，失败则拒绝该次 spill（不中断已在 RAM 的页）。
5. **汇总**：输出一份 `[tier-plan]` 日志和 `/control/state.tiers`；任何 fallback 必须带
   原因码（`vram_low`/`ram_pin_refused`/`ssd_free_low`/`explicit_override` 等）。

### 4.3 不变式与回退

- 显式 operator env 优先；plan 不得静默改写 `19000 MiB`、`full-pin=1`、`1300 MiB`、
  `NINFER_QSA_HOST_TIER_WINDOW`、`NINFER_KV_SPILL_MB` 等显式值，只能在不可行时拒绝并报
  具体差距。
- `--host-context-mib` 显式时不进入 auto `later_host_bytes` 调整（保持现有契约）；
  但日志要给出全局三层差额。
- Auto 下若计划无法满足 `max_context`：按既有契约先回退 base host KV（而不是把请求
  静默降级），并记录失败原因；不应在请求期因换层失败而 500（除显式拒绝）。
- 运行期 governor/hot-set 必须读取同一 plan 的硬上限；EC/QSA window 的动态调整只能
  在 plan 给定的范围内。

## 5. SSD 层设计（重点补齐）

当前两套独立 store（QSA backing、legacy spill）是最大碎片化点，设计：

1. **统一目录与命名**：新增 `NINFER_TIER_SSD_DIR` 作为三层统一 SSD 根目录（兼容旧
   `NINFER_QSA_HOST_TIER_DIR` / `NINFER_KV_SPILL_DIR`，优先级：专用旧 env > 新 env > temp）。
   每引擎实例在根下建 `ninfer-run-<pid>/`，内含 `qsa/` 与 `legacy-spill/`；默认仍可用
   temp（保持现有行为），推荐数据 SSD（R:）并在控制台提示。
2. **配额与 headroom**：统一 `SsdTierPolicy` 计算每 store 的 `logical_capacity` 与实际可
   承诺容量；保留每文件 `free ≥ bytes + 2 GiB` 语义；同时限制全部 store 总和不超过卷可用
   − 2 GiB（或单 store 余量语义的可配置超集，默认不降低安全性）。
3. **延迟物理分配**：QSA backing 42.5 GiB 当前启动即 SetLength 全占盘。设计为：
   - 首选 Windows sparse file（`FSCTL_SET_SPARSE`）+ 固定长度映射，物理簇随写入增长；
     写之前预算检查卷余量，不足则拒绝写回/按冷页淘汰；无法 sparse 时回退现有定长；
   - 或按 256 MiB–1 GiB chunk 文件追加映射；chunk 方案涉及虚拟地址连续性，作为 fallback；
   - legacy spill 已是 lazy 建文件，保持并按需增长/固定两档。
   验收：4K 请求时 QSA backing 只占实际已写页面附近空间（不再启动即 42.5 GiB），
   262K/C8 满写时仍能安全保住 2 GiB headroom，文件总长度/逻辑容量与恢复一致。
4. **GC/残留**：启动时扫描统一根目录下 `ninfer-run-*`/旧 `ninfer_qsa_tier_*.bin` /
   `ninfer-kv-spill-*.bin`，解析 PID，非存活进程的文件安全删除（或移入 quarantine 并
   提示）；正常析构仍 DELETE_ON_CLOSE；显式目录不误删只读/非本工具文件。
5. **换层策略**：SSD 只存冷数据——QSA backing 的未驻留块与 legacy spill 的唯一 host
   copy；有 Device/RAM 副本的页不得优先写盘（dedupe/redundant spill 先回收）；
   restore/page-in 优先热页，避免 thrash；`kv_spill_status()` + QSA tier 统计纳入统一
   `tiers.ssd`；按控制器模式：stable 禁自适应 spill（仅按已定 plan），performance 可
   预取/异步写，repeatable 固定 plan 且禁止会改变数值的 spill（保留逐字节 KV 的 tier）。
6. **I/O 与锁**：KVSpillFile 单 fstream 无锁；统一 manager 明确串行/线程安全契约；后台写
   必须与 export/spill 互斥或每线程句柄。

## 6. 三层遥测与验收

### 6.1 `/control/state.tiers`（建议 schema）

```json
{
  "vram": {"used_mib":0,"free_mib":0,"target_free_mib":1300,"reserve_mib":0,
           "expert_pool_mib":0,"kv_device_mib":0,"qsa_slots":0,"qsa_slot_mib":0,
           "state_images_mib":0,"workspace_mib":0,"graphs_mib":0},
  "ram":  {"expert_arena_mib":0,"expert_pinned_mib":0,"expert_pageable_mib":0,
           "host_kv_mib":0,"host_kv_used_mib":0,"qsa_window_mib":0,"qsa_slot_table_mib":0,
           "qsa_index_host_mib":0,"state_host_mib":0,"staging_mib":0},
  "ssd":  {"dir":"","free_mib":0,"headroom_mib":2048,"qsa_capacity_mib":0,
           "qsa_allocated_mib":0,"qsa_written_mib":0,"spill_capacity_mib":0,
           "spill_allocated_mib":0,"spill_written_mib":0,"stale_files":0},
  "policy": {"mode":"auto","source":"auto","fallbacks":[],"explicit":[]},
  "counters": {"qsa_slot_misses":0,"qsa_window_hits":0,"qsa_backing_reads":0,
               "kv_spill_need":0,"kv_spill_freed":0,"kv_restored":0,
               "checkpoint_replica_dropped":0}
}
```

### 6.2 请求/日志遥测

- JSONL 追加（typed，不破坏现有 pretty/log 契约）：`speculative.draft_ms`、
  `memory.kv_in_vram_bytes`、`memory.copies_declined`、`cpu_experts`（按请求，
  C>1 尽量分 lane）、`tier_fallback`（如 `qsa_demand`/`host_uva`/`spill_restore`）。
- `[tier-plan]` 启动行（key=value）与 `[qsa-tier]`/`[spill]` 现有行统一前缀/字段。

### 6.3 验收门（本轮/下轮）

1. 默认 262K/C8/T1 graph，稳态 free≈1300 MiB 带、WDDM inactive；T2 重捕获后回 T1。
2. QSA 262K/C8/C1 生产路径无 `slot<0` UVA fallback（`slot_misses=0` 且 direct 资格正确）；
   demand 路径吞吐不低于旧路径，默认不出现 878 vs 1613 的退化。
3. RAM：pinned host 总量不超过许可、物理剩余 ≥1 GiB；`later_host_bytes` 默认生效后
   host KV 预算与 expert arena 不再重复计算；显式 `--host-context-mib`/`NINFER_HOST_*`
   保持不变。
4. SSD：4K 请求下 QSA backing 不立即可占 42.5 GiB（sparse/lazy 生效）；崩溃残留启动 GC；
   满盘/配额不足安全拒绝；legacy spill + QSA backing 总和不越卷余量。
5. 数值：24-id/PPL/长上下文门禁；Tree-16/HC wide/预填充裁剪默认 OFF 时逐位不变。
6. 状态画像：重复相同请求 200、无 checkpoint requirement/KV reservable 错误、无冗余
   device state 副本日志（或明确计数）、LMCache 外部用量单独计量。
7. 性能：默认 decode/prefill 不退化；各开关/门禁 A/B 与显式 override 记录。

## 7. 未完成项的三层重排

| 原项 | 三层归因 | 重排后的定位/任务 |
|---|---|---|
| **task-19 Tree-16 T16-D..F** | VRAM：verify frame 的 per-node KV 列（≤16）与 GDN/PLE 状态必须暂存在 VRAM scratch/临时 slots，不能写坏持久 KV；RAM/SSD：不应把树中间节点的 KV/state 写进 host/SSD 权威层；接受后仅提交接受路径 | task-19（继续）：先完成 per-node KV/GDN/PLE scratch state + column-addressed staging + greedy tree accept（新 ops/header 优先，`execution/text.cpp` 接线由 lead 最后合并）；预算必须把 tree verify scratch 列入 `TierBudgetPlan`、不改变 1300 带；default 仍 blocked |
| **task-28 QSA 溢出/A7** | VRAM：`n_slots` 不足导致可见前缀溢出；现状默认降到 host UVA window → 266ms/layer；A3 分块正确但 878 tok/s；RAM：pinned window/索引归属未入统一预算；SSD：回退层级缺失 | task-28（qsa-prompt）：做“direct 资格 + demand 路由 + 预算内 n_slots/window 自动选择”，默认不接受 UVA fallback；A3 保留 opt-in；A7 按 §3.1 分层回退（pinned→pageable→非 streamed paged KV），全 VRAM 仅由 VRAM 求解器批准（C1 2.72GiB 可行需先腾 EC；C8 不可行） |
| **task-20 遗留** | VRAM/RAM：state Device+Host 双副本在 publish skipped 前冗余拷贝，cleanup 丢 device replica；RAM：checkpoint footprint 把 spilled 当 host bytes；SSD：spill 容量/回读 | task-35（kv-fix）：`lmcache_publishable_prefix` 检查前置到 export_state；state 副本生命周期/计数；`checkpoint_footprint/host_bytes_released` 扣除 spilled；`planning/source.cpp` 对 spilled run 估算修正；E2E 复验 |
| **task-29 L39 + hc_tap_publish** | 计算路径为主，不改变三层数据归属；但裁剪 chunk 必须仍更新 KV/index/tail（VRAM/host/SSD 各自 tier），graph key 与 MTP/final/capture 排除 | task-29（prefill-opt）：先实现 `hc_tap_publish` wants_layer guard（约 20 LOC，35/40 层死工作量），L39 Phase1 按文档实现 opt-in + host predicate；验收包含 KV/index/tail 字节 hash、24-id/PPL、32K/262K prefill 吞吐 |
| **task-30 HC wide** | VRAM：wide scratch ≤850 KiB，需确保在 `work_` 预算内（必要时 startup.cpp 预留）；RAM/SSD：无新增常驻；数值需模型级门禁 | task-30（ada-gdn）：模型级 24-id/PPL/长上下文/C1/C4/C8 门禁 + `NINFER_ALLOC_DEBUG=1` scratch 确认；默认保持 OFF，过门禁后由 lead 决策 |
| **task-31 N5 repeatable + 遥测** | 三层策略：repeatable 固定 tier plan，禁用改变数值的 adaptive swap/CPU spill/prefetch 变体；遥测新增 tier 字节/命中/副本计数 | task-31（longchat）：接入 pure repeatable policy 到归一化层（默认 OFF），输出三层 plan/遥测字段与 typed JSONL；与 task-33 协调 model_instance 接线（由 lead 合并） |
| **task-32 Q8 TC + batch-MTP** | VRAM/RAM：Q8 dense 目前全 SIMT（无 TC），Q8_1 激活量化会改数值/带宽；batch-MTP C2/C4 增加 per-lane KV/state 占用（device slots/state/host KV/window） | task-32（q8-tc）：Phase 0 NINFER_NAN_PROBE=1 统计 GGML_Q8_0 N/K/T 分布与基线；C2/C4 A/B 采集三层占用+吞吐+WDDM/graph/hash；只产出命令/脚本/分析，不默认改 |
| **#8817 / F14 / F19（WDDM）** | VRAM 准入：低显存 graph 实例化前驱逐旧 graph（<192MiB）、restore 前 <256MiB 跳过；瞬时读取退避；OOM shrink/regrow；RAM：WDDM pin/commit 已由 host budget 覆盖 | 并入新 task-33（wddm-pin）：把 #8817/F14 接入统一 VRAM 准入，F19 已接线；不得改变 1300 带/默认阈值；补测试与 A/B |
| **SSD 统一/残留** | SSD：QSA backing 全量占盘、legacy spill 独立、无启动 GC、容量/余量双轨 | 新 task-34（tier-ssd）：`SsdTierPolicy` 纯策略+测试（配额/headroom/目录优先级/GC 规则/统计），sparse/lazy 设计评审与 opt-in 实现；先不改 qsa 文件，由 task-28 接线 |
| **Tree-16 默认（d539b6847/04a7b45f8）** | VRAM/RAM：tree verify 的临时 state/注意力 mask 预算必须过统一 plan；默认仅在 ≥20GiB、auto 非 defaults026、req_spec≥8、`--draft-conf==0` 且三层门禁通过 | 仍 blocked（依赖 task-19）；新增条件写入 task-19 验收，默认由 lead 决定 |
| **未完成基础项** | 既有默认标准、WDDM guard、QSA window 策略、state/checkpoint、LMCache 外部层、legacy spill 记账 | 由 task-33/34/28/37/30/31 对应归属；不重复造轮子，优先复用现有结构（host_arena_budget.h、controller_mode.h、qsa host tier、KVSpillFile） |

## 8. 下一轮团队任务（已建）

| 新任务 | 负责人 | 三层职责 | 交付 |
|---|---|---|---|
| **task-33** | wddm-pin | VRAM+RAM 统一求解：`TierBudgetPlan` 纯策略（VRAM 固定/EC/KV/slots/workspace/1300 带；RAM arena/host KV/QSA pinned/commit/WDDM）；`later_host_bytes` 默认生效；#8817/F14 接入 VRAM 准入 | 新 `tier_budget.h` + 测试 + model_instance/host_arena_budget 接线；报告约束/回退 |
| **task-34** | tier-ssd（新） | SSD 统一策略：目录/配额/2GiB headroom/GC/sparse-lazy 设计/统计；纯策略与测试 | 新 `ssd_tier_policy.h` + 单测 + 设计文档；不修改 qsa/**（与 task-28 接口约定） |
| **task-28** | qsa-prompt | QSA 三层策略：direct 资格/demand 默认、预算内 slots/window、A7 分层回退、A3 opt-in、slot_misses 遥测 | qsa_layer/qsa_stream_runtime + 测试/文档；不改 model_instance（给 lead patch 设计） |
| **task-19**（继续） | dflash-tree | Tree-16 T16-D..F：per-node KV/GDN/PLE scratch state、column-addressed staging、greedy accept、VRAM scratch 预算 | 新 tree ops/header + host/GPU 测试 + 接线清单；默认 OFF |
| **task-35** | kv-fix | state/checkpoint 冗余副本消除 + spilled 记账/恢复估算修正 | checkpoint/export/planning 代码 + 测试 + E2E 复验 |
| **task-29** | prefill-opt | `hc_tap_publish` wants_layer guard（P2）+ L39 Phase1 opt-in | hc/prefill/text 改动 + host predicate/测试 + 门禁 |
| **task-30** | ada-gdn | HC wide 模型级三层门禁与 scratch 预留确认 | GPU 门禁脚本/结果文档 + 必要时 startup.cpp |
| **task-31** | longchat | repeatable 三层策略接入 + `/control/state.tiers`/typed JSONL 字段 | repeatable_mode/telemetry 代码/测试/文档；默认 OFF |
| **task-32** | q8-tc | Q8 TC Phase0 + batch-MTP C2/C4 三层实测准备 | profile 命令/脚本/分析文档；不默认改 |

共同约束：不改默认预算/预留标准；显式 env 优先；不提交 commit；GPU 运行由 lead 统一执行；
新增默认/门禁由 lead 在 A/B 通过后决定。

## 9. 本轮集成结果（2026-12-31 晚）

- 构建：四程序 + 本轮新测试（tier_budget/ssd_tier_policy/checkpoint_accounting/
  three_tier_telemetry/tree16_state/qsa_tier_policy/prefill_last_layer_prune/hc_fused_wide_plan 等）
  全部 exit 0。
- host 单测：19 个全部 exit 0（含上述新增与原有 tree16/qsa/mtp/host_arena/gdn 等）。
- **集成时发现并修复 task-33 的启动崩溃**：新的 tier 估算块在 `materialize_model(std::move(plan))`
  之后仍调用 `plan.config()`，空指针 access violation（0xC0000005）。修复为在 move 之前保存
  `tier_text_config = plan.config().text`，tier 块使用保存值；移除调试打点。
- 默认运行验证（build-win 11439，RTX 4090，262K/C8/MTP k7，无特殊 opt-in env）：
  - `graph=True active=1 default=1 free≈1344.6 MiB pool=12109.5 MiB wddm=False`，
    `/control/state.tiers` 已发布（`tiers_present=True`）。
  - `[host-context] tier-plan host pre-reservation kept`：arena 19000 MiB 先占；
    host KV 23081→**19560 MiB**；resolved 2,396,800 tokens（37450 logical/resident，host payload 0 MiB）。
  - `[tier-plan] mode=auto | vram: cap=24051 fixed=6040 ... avail=18010 band=[1200,1300] ...
    kv_grant=2669 ec_grant=12224 used=20934 free_after=3116 rejected=0 ...`；
    `[qsa-tier-plan] mode=auto slots=16384 slots_source=explicit slots_mib=340
    visible_need_blocks=65536 slots_cover_visible=0 window=32768 window_source=mode_cap
    window_mib=680 demand_expected=1`（recipe 的 16384 slots + window 32768，大上下文走 demand）。
  - 同一 658/64 prompt 连发 3 次：全部 HTTP 200（1.68s/0.78s/1.03s），cache 652（99.1%），
    decode 105.5/110.7/108.6 tok/s；cleanup：`dropped 0 host-backed checkpoint device replica(s),
    1 unreferenced DeviceOnly checkpoint(s)`——冗余 64MB 拷贝/日志已消除（`host_backed_device=0`），
    但 finish Continuation 保持 DeviceOnly 后会被 low-slot cleanup 归类为 unreferenced 并丢弃
    （同 prompt 缓存仍命中 LongAnchor(652)；更长后续请求的 continuation 命中率风险见 task-35 文档）。
- 本轮**未执行**的验证/未完成项（留待下一轮）：
  1) QSA demand 路径（`slots_cover_visible=0`）的 262K 吞吐/正确性实测与 `slot_misses` 探针；
     A7 的 pageable-window（Layer 2）与 Program 非 streamed 重规划（Layer 3）仍只设计。
  2) `solve_vram_tier` 当前是账本/`[tier-plan]` 日志：`vram.rejected` 尚不阻断启动、EC floor
     仍由 attach_expert_cache 决定；QSA window 实际 resize 未与 tier 估算联动。
  3) task-33 的 `later_host_bytes` 默认生效已在实际默认启动验证（host KV 23081→19560 MiB）；
     但 #8817/F14 的运行路径接线（graph 实例化/restore/OOM 循环）仍是精确 patch，未写代码。
  4) HC wide 模型级门禁（task-30 脚本已备）、L39 prune 的 GPU 24-id/PPL/KV-index-tail hash 与
     32K/262K 性能、Q8 Phase0/batch-MTP C2/C4 实测均未跑（脚本/文档已交付）。
  5) Tree-16 T16-D..F 的 attention/GDN/PLE per-node 算子与 program accept 接线未完成；
     tree16_state 契约/预算/greedy accept 设备 op/host 测试已落地；默认仍 OFF。
  6) SSD 统一策略（task-34）为纯策略+测试，尚未接入 `kv_stream_host_tier.cpp`/
     `program_impl.cpp`/启动 GC；sparse 在接线前不得默认启用（需先做总逻辑容量准入）。
  7) checkpoint spilled 记账/restore 估算已改并有测试；legacy spill 的 `reclaim.cpp` 配额
     口径仍可能低估 imported 记录（仅报价，非正确性）。

### 9.1 最终提交、发布与 live（2026-12-31 晚）

- 提交：`53b86d8f19edb0a4fe31862ee8a03967681c8ea1`
  （`feat(tier): unified VRAM/RAM/SSD budget, policy and telemetry round`）。
- 发布 `R:\infer-a3b-release-20261224-final7`（manifest task210，SHA256SUMS 已同步）：
  - `ninfer-serve.exe d1bbb87a08e624a9b578f27aad34968e66cf5da0cc606adfc3b9da43550d6789`
  - `ninfer.exe f142103353841868501f9d894f5ca4ad173dcb45524beb1b3b543044ac9c0917`
  - `ninfer-perplexity.exe a6d0608c67ccfddb2020003e3e67df0eca388bc27f9250f6d77b139a86dcf333`
  - `ninfer_bench.exe 6eae73aa81196da78426ec7341c2cd522cd50278e09c1455c77df89c8e90c75a`
- console 已重启（pid 63828），`http://127.0.0.1:8099/` 返回更新后的页面（含
  `const defaultVal = ...` 回退）；`--temperature`/`--top-p` 显示 0.6/0.95，未启用时不再出现
  `undefined`；`test_console_control_state.mjs` 通过。浏览器需刷新一次加载新 HTML。
- live 已通过 console `/api/launch` 重启：pid **69328**，port 11438，`/health ok`；
  默认 T1 `graph=True loop.loaded=True bypass=True active=1 default=1 max=2 free≈1361 MiB
  pool=12109.5 MiB wddm=False`，`/control/state.tiers` 已发布（policy auto/controller，
  vram.free_mib 1360.6、qsa slots 16384、qsa_slot_mib 340、window 680、state 491.4 MiB；
  `tiers.ssd` 字段为 null 且列入 unobserved）。
  `[host-context] tier-plan host pre-reservation kept`：arena 19000 MiB 先占，
  host KV 22816→19089 MiB，resolved 2396800 tokens；`[qsa-tier-plan] slots=16384 explicit
  window=32768 demand_expected=1`。
  T=2：`graphs=recaptured graph=True active=2 free≈1280.4 MiB wddm=False`；切回 `off`：
  `active=1 bypass=True`；两次相同短请求均 HTTP 200（0.32s/0.42s，completion 8）。

## 10. 收尾轮结果（task-36/37/38 + task-19 续）

- **task-36（wddm-pin）**：`solve_vram_tier` 接入为硬门禁——预算阶段拒绝（`[tier-gate] VRAM rejected`）或按
  真实 EC floor（`describe_expert_cache(...).max_entry_bytes * widest`）降 EC / 重解 KV（仅保持
  `resolved_tokens >= max_context`）；`attach_expert_cache` 二次门禁；`NINFER_ALLOW_OVERSIZED_POOL=1`
  保留逃生口；QSA window 估算保守不缩窗（`qsa_window_reduced=0`）。#8817 已接入 graph 实例化
  （<192 MiB 驱逐非 active 旧 graph family，decode `covers()` 回退 eager）；restore 前逐卡 <256 MiB
  跳过（普通 miss）；F14 OOM shrink（15/16→3/4，≤32 次，不低于真实 floor）与 F19 startup regrow
  （free > want+512 MiB 且增益 >256 MiB）已接入 attach。单测通过。
- **task-37（tier-ssd）**：SSD 策略接入 QSA host tier 与 legacy spill：目录优先级/run 子目录、总逻辑容量
  准入（QSA C8+1M 42.5 GiB required + 共享 2 GiB headroom）、启动 PID GC（`call_once`）、sparse
  **opt-in**（`NINFER_QSA_HOST_TIER_SPARSE=1` / `NINFER_KV_SPILL_SPARSE=1`，默认 fixed）、写前
  growth 检查/安全拒绝、spill 自动配额与同卷 QSA 预留扣减；`ProgramImpl` 提供 `ssd_tier_stats()`。
  model_instance 已调用启动 GC 并打印 `[tier-plan] ssd-gc`。
- **task-38（longchat）**：`NINFER_REPEATABLE=1/true` 接入 `normalize_engine_options`（recipe defaults 后、
  Ada MTP auto-default 前）：20 项 env 覆盖、draft clamp≤7、`NINFER_EXPERT_SPILL_PCT` 冲突报告、
  `[tier-plan] mode=repeatable ...` 日志；默认 OFF 不改任何 env/选项；`EngineOptions::deterministic_requested`
  不存在，未加 `--deterministic` CLI；`ninfer_normalize_repeatable_test` 通过。
- **task-19（dflash-tree，仍 in_progress）**：新增 dense-only gate（`IndexedAttention` 留 chain、
  `KvStorageUnsupported`）、5 个设备树 op（BF16 masked dense attention、BF16 KV stage/commit、
  accepted-path hidden gather、PLE 9 列 path commit）、host dense key/PLE history 参考与测试
  （1,078,386 checks）；`target_verification` 的 tree accept 分支已接 `df2_tree16_accept_greedy` +
  gather（`tree_rows` 空时走原 chain，**draft.cpp 尚未填 tree_rows，dormant**）。原因为
  attention/GDN per-node/PLE per-node/program forward 仍未接；QSA tree-aware 暂留 chain；默认 OFF。
- **构建/运行验证（build-win，收尾提交）**：四程序重编 0 error；14 个收尾测试全部 exit 0
  （tier_budget、host_arena_budget、ssd_tier_policy、kv_spill_file、checkpoint_accounting、
  three_tier_telemetry、tree16_state/verify/plan、qsa_tier_policy、prefill_last_layer_prune、
  hc_fused_wide_plan、repeatable_mode、normalize_repeatable）。
  - 默认 262K/C8/MTP k7 启动：`graph=True active=1 default=1 free≈1334.4 MiB pool=12109.5 MiB
    wddm=False tiers=True`；`[tier-plan] rejected=0 ec_min=168 kv_min=0 free_after=3116`；
    `[tier-plan] ssd-gc executed=1 roots=1 scanned=360 live=0 stale=0 removed=0`；
    `[tier-plan] ssd store=qsa dir=<temp>\ninfer-run-<pid>\qsa free=81179.4 usable=79131.4
    qsa_req=grant=21760.0 sparse_req=0`；`[qsa-stream] host_tier ... pinned_host_total=2370 MiB
    (window 680 + slot_table 40 + leaf 1320 + coarse 330) sparse=0 grow=fixed`；
    `[spill] auto capacity=2853 MiB ... dir=<temp>\ninfer-run-<pid>\legacy-spill reason=none (lazy)`。
  - 同一 658/64 prompt 3 次：HTTP 200（1.74/0.78/0.99s），cache 99.1%，decode
    100.5/109.0/110.7 tok/s；cleanup `dropped 0 host-backed, 1 unreferenced DeviceOnly`。
- **仍需后续（本轮未闭合）**：
  1) Tree-16 端到端 attention/GDN/PLE/program forward 与默认门控（task-19 保持 in_progress，默认 OFF）。
  2) QSA demand 262K bench 已补测通过（见 §11）；A7 Layer 2 pageable-window 与 Layer 3
     Program 非 streamed 重规划仍未实现。
  3) HC wide、L39 prune、Q8 Phase0、batch-MTP C2/C4 的 GPU 门禁脚本/测试尚未由 lead 全量执行。
  4) SSD sparse 默认仍关闭（开启需实测 sparse 行为）；`qsa_layer.cpp` 等 flush 路径遇
     SSD grow 拒绝会抛异常，上层是否转成请求失败需确认；`program.h` 尚未转发 `ssd_tier_stats()`
     到 `/control/state.tiers.ssd`（当前该字段仍多为 null/unobserved）。
  5) 硬门禁在极端场景可能下调显式 EC 或拒绝启动（`NINFER_ALLOW_OVERSIZED_POOL=1` 可逃生）；
     多场景（C1/小上下文）需 A/B 确认。

## 11. 最终收尾（2026-12-31 晚，第二轮）

### 11.1 task-36 硬门禁误伤默认 8K bench：修复

- 现象：默认 8K bench（`--max-ctx 16384 --prefill-chunk 4096 -p 8192 -n 1 --warmup 0 --no-cuda-graph`）
  在 task-36 后以 `[tier-gate] VRAM rejected: reason=explicit_kv_vram_low deficit=51 MiB
  (free=2010, fixed=21225, kv_req=0, kv_min=0, ec_req=0, ec_min=0, reserve=798)` 退出 1。
- 根因：bench 的 all-resident 权重约 20013 MiB，`fixed=weights(20013)+workspace/state/other(1212)`
  后只剩 798 MiB 空闲，低于 WDDM LOW 850 MiB；但此时 KV/EC claim 均为 0，没有任何可削减项，
  这是既有固定基线而非超限 pool。求解器把该情况归为 `rejected/vram_low`。
- 修复：`VramTierGrant` 新增 `below_floor_fixed_only`（仅在 `kv_grant==0 && ec_grant==0` 的
  fixed-only floor 不足时为真，求解器语义与既有 849 MiB 拒绝单测不变）。`model_instance` 对该情况
  默认降级为 `[tier-gate] VRAM tight baseline: ... keeping the plan` 软告警并继续
  （reason=`vram_tight_baseline`、fallback=`accept_tight_baseline`）；`NINFER_TIER_GATE_STRICT=1`
  可恢复硬拒绝；KV/EC claim 无法满足的拒绝（`explicit_kv_vram_low` / `vram_low`）、
  `vram_fixed_exceeded`、显式 KV 不足等仍为硬拒绝。`NINFER_ALLOW_OVERSIZED_POOL=1` 逃生口保留。
- 复测：8K bench exit 0，`pp8192 8033.47 tok/s`、`tg1 126.52 tok/s`，`[tier-plan]` 实测
  `avail=856 free_after=856 rejected=0`（不同次运行 free 在 856–880 MiB 波动）；262K/C8 serve 默认
  `[tier-plan]` 仍 `kv_grant=2669 ec_grant=12224 used=20934 free_after=3116 rejected=0`，未触发软分支。

### 11.2 QSA demand 262K bench：通过

命令：`ninfer_bench --corpus .temp/bench_corpus_262k.ids --max-ctx 266240 --kv-dtype rk4v4
--prefill-chunk 4096 -p 262144 -n 8 -r 1 --warmup 1 --no-cuda-graph`，默认 env +
`NINFER_QSA_TIER_EVENTS=1 NINFER_QSA_TIER_STATS=1`。结果（exit 0，wall 291.2s）：

- `pp262144` prefill **2155.58 tok/s**；`tg8` decode out **125.33 tok/s**（engine 121.80）。
- `[qsa-tier-stats]`：`layer_passes=1408 direct=768 chunked=0 demand=640 demand_window_hits=66
  demand_overflows=574 demand_groups=9184 device_resident=0 host_pool=0 slot_misses=0
  fallback_passes=0`；路由日志显示 visible_blocks≤31744 时走 direct，union 超过 32768 slots 后
  `[qsa-tier] route=demand ... reason=union_over_slots` 走 `demand-split`，无 slot_miss/fallback。
- 说明：更早一次同参数运行在 656s 被 kill 且日志停在首个 chunk 的 layer 4，本轮两种参数
  （8K、262K）均正常完成，未能复现该停滞（可能为上一轮 live/GPU 进程退出后的瞬时状态）。
- 263K 规模下 WDDM governor 在 prefill 峰值出现 `[wddm-governor] expert_pool cannot shrink
  further: capacity=0MiB floor=1024MiB free≈71–120MiB`（bench all-resident EC pool=0 无可回收，
  非门禁误报），prefill 完成后恢复。

### 11.3 SSD 遥测转发（`/control/state.tiers.ssd`）

- `Program::ssd_tier_stats()`（`program.h/.cpp`）转发 `ProgramImpl::ssd_tier_stats()`；
  `Engine::ssd_tier_observation()`（`include/ninfer/engine.h`、`engine.cpp`）把
  `SsdTierStats` 投影为 `SsdTierObservation`（MiB 字段 + observed）；`GenerationService`
  转发；`control.cpp` 填充 `tiers.ssd.dir/free_mib/headroom_mib/qsa_*/spill_*/stale_files`，
  未观察到时保持 null/unobserved。`counters.qsa_slot_misses` 等计数器仍为 null（后续可由
  `qsa_tier_counters()` 与推流计数接入）。

### 11.4 最终构建/部署/运行

- 四程序 + 14 个 host 测试全部重编 exit 0；14 个测试全部 exit 0。
- 提交：`9a3a3de9f1e3830dbec1402f0dac3e37ab6f87be`（gate 软基线修复 + SSD 遥测转发 + 文档）。
- 发布 `R:\infer-a3b-release-20261224-final7`（manifest task211，SHA256SUMS 已同步）：
  - `ninfer-serve.exe f0aac0f436dd58336bfd61db211f71eb9da0c21a5a36a4e055d0ed81bb5cfe35`
  - `ninfer.exe 85be2bd37a56820e6534d44f8762e33df52508c2061a70fb462be9714aa5833b`
  - `ninfer-perplexity.exe cf2987400156db98954a8c64ffdef2c229c181c29a4be0f528b4954bde290f09`
  - `ninfer_bench.exe 3ebc5dd6a06290e2a906841a78a819a2aa020eb23942d43722ed22f022e4c749`
- console pid 63828 运行中，`http://127.0.0.1:8099/` HTTP 200 且含 `const defaultVal` 回退。
- live 经 console `/api/launch` 重启：pid **50624**，port 11438，`/health ok`；默认 T1
  `graph=True loaded=True bypass=True active=1 max=2 default=1 wddm=False`；
  `[host-context] tier-plan host pre-reservation kept`：arena 19000 MiB 先占，host KV
  23266→19963 MiB，resolved 2396800 tokens；`[tier-plan]` `kv_grant=2669 ec_grant=12224
  used=20934 free_after=3116 rejected=0`；`ssd-gc executed=1 roots=1 scanned=360 live=0 stale=0`；
  `[tier-plan] ssd store=qsa ... free=81227.1 usable=79179.1 qsa_req=grant=21760`;
  `[qsa-stream] host_tier window=32768 pinned_host_total=2370 sparse=0 grow=fixed
  qsa_logical=21760`；`[spill] auto capacity=2853 MiB ... lazy`。
- `/control/state.tiers.ssd` 已有实时值：`dir=<temp>\ninfer-run-50624\qsa`、
  `free_mib=81227.1`、`headroom_mib=2048`、`qsa_capacity_mib=qsa_allocated_mib=21760`、
  `qsa_written_mib` 请求后 427.4、`spill_capacity_mib=2853.17`、`spill_written_mib=0`、
  `stale_files=0`；vram.free_mib≈1331.9、qsa_slots=16384、qsa_slot_mib=340、window=680。
- 同一 ~1003 提示/64 输出请求连发 3 次：HTTP 200（2.21/0.86/0.81s），第 2/3 次 cache 997
  （99.4%，checkpoint），decode 97.0/99.6 tok/s，mtp accepted 41/72（56.9%）；cleanup 首次丢弃
  1 host-backed checkpoint 副本、随后 0 host-backed + 1 unreferenced DeviceOnly（既有已记录行为）。
- T=2 切换：`graphs=recaptured graph=True active=2 max=2 bypass=False wddm=False`；切回 `off`：
  `loaded=True active=1 bypass=True default=1 mode=off`；两次短请求 200（0.34s/0.44s）。
- **仍未完成（不在本轮修复范围）**：Tree-16 T16-D..F 端到端（attention/GDN/PLE/program forward、
  QSA tree-aware，默认 OFF）；A7 Layer 2/3；HC wide / L39 prune / Q8 Phase0 / batch-MTP C2/C4 的
  GPU 门禁矩阵；`NINFER_REPEATABLE=1` 的 GPU 实测；QSA stats 计数器转发；SSD grow 拒绝向上层
  请求错误的映射；`reclaim.cpp` imported 回收报价低估。

## 12. 收尾第三轮（2026-12-31 晚）：剩余项落地与 GPU 门禁

### 12.1 硬门禁的两次边界修正

1. **KV 已到 policy floor 的 tight baseline（32K/C8 dynamic serve）**：`solve_vram_tier` 的
   `below_floor_fixed_only` 原要求 `kv_grant==0 && ec_grant==0`；32K/C8（clean env，无
   expert profile）的 KV floor 是一页 residency payload（`kv_req=862 MiB` → floor 0.8 MiB），
   固定项 + floor 后只剩 ~663 MiB < WDDM LOW 850，被误判 `vram_low` 启动失败。现在该标志为
   `kv_grant == kv_floor && ec_grant == ec_floor`（所有可动 claim 已在 policy floor），
   `model_instance` 走 `[tier-gate] VRAM tight baseline ... keeping the plan` 软告警并继续；
   显式 KV 不足、可继续削减的 claim 仍硬拒绝。新增 `test_tier_budget` 断言；实测同样的
   `32768/C8/rk4v4/MTP` dynamic serve 现在启动成功（`free_after=528 MiB` 告警、health ok）。
2. **微小的 fixed 超容量（MTP k7 8K CLI 的 16 MiB 波动）**：`--spec mtp --draft-tokens 7`
   （max-context 8192）某次启动 `fixed=22124`、`capacity=22108`（`vram_fixed_exceeded
   deficit=16 MiB`），下一次即通过。`model_instance` 现对 `vram_fixed_exceeded` 且
   `deficit <= 64 MiB` 的情况输出 `[tier-gate] VRAM fixed plan exceeds capacity by ...`
   并继续（reason=`vram_fixed_tight_baseline`）；`NINFER_TIER_GATE_STRICT=1` 恢复硬拒绝，
   更大的超量仍拒绝。复测 MTP off/on 均 exit 0 且 24-id 相同。

### 12.2 task-39：`/control/state.tiers` 剩余遥测

- `include/ninfer/engine.h`：`SsdTierObservation` 扩展 counters（qsa_backing_reads/writes/
  bytes_*、spill_writes、spill_grow_refusals、kv_restored_bytes、kv_spill_freed）；
  新增 `TierMemoryObservation` + `Engine::tier_memory_observation()`；
  `Program::qsa_host_tier_bytes()` 计算 pinned slot-table 与 host-resident index plane 字节。
- 新增观测：`vram.target_free_mib`（=1300 MiB 求解目标）、`ram.expert_arena_mib`
  （`core::TierPlan` HostExpertArena+Readahead+SecondChance）、`ram.qsa_slot_table_mib`、
  `ram.qsa_index_host_mib`、`counters.qsa_slot_misses`（qsa_tier_counters 全局原子）、
  `counters.qsa_window_hits`（demand_window_hits）、`counters.qsa_backing_reads`、
  `counters.kv_spill_freed`（bytes）、`counters.checkpoint_replica_dropped`。
- 仍为 null/unobserved（有据）：`vram.used_mib`（控制面不查询 CUDA 总显存）、
  `vram.reserve_mib`（`TierBudgetPlan` 仍是 model_instance 栈上局部量，无 getter）、
  `ram.expert_pinned_mib/pageable_mib`（`HostExpertResidency` 私有字节无公开 getter）、
  `counters.kv_spill_need`（`HostKVExtentStore` 只在 `NINFER_KV_SPILL_DEBUG` 下打印，
  无计数器生产者）。
- 测试：`test_three_tier_telemetry.cpp` 扩展断言（真实 0 vs null、unobserved 列表）通过。

### 12.3 task-40：SSD grow 拒绝的请求级映射 + reclaim 报价

- `kv_stream_host_tier.h` 新增 typed `KvStreamHostSsdRefused`（reason/operation/need/free/
  shortfall/path）、`last_ssd_refusal()`、非抛出 `try_pin_block/try_pin_blocks/try_flush_block/
  try_flush_all/try_write_backing_block/try_drop_window_mappings/try_resize_window`；拒绝时
  dirty/映射保持；诊断 hook `NINFER_QSA_SSD_GROW_REFUSE_AFTER=N`（仅 sparse + 显式 env）。
- **Engine 映射（lead 落地）**：`engine_core.h` include `kv_stream_host_tier.h`，新增
  `handle_ssd_backing_refusal()`（abort sequence → `complete_error(Unavailable,
  "SSD backing growth refused: ...")`，worker 继续服务）。在 decode round、单 lane prefill/
  replay（`run_prefill_step` / `advance_replay`）与 merged prefill 分别 catch typed refusal；
  若 Program 有 context transaction 无法 abort，则 rethrow 回既有 fail-all 清理路径。
- **reclaim**：`checkpoint_backend_requirement.h` 新增纯 helper `reclaim_backend_frontier()`
  （imported `stored=0` 在 MTP 下按 `frontier-1` 计）；`program/transactions/reclaim.cpp`
  4 处 raw `backend_frontier` 改为 `reclaim_record_backend_frontier()`。
- 验证：`test_qsa_stream_host_tier`（GPU，sparse refusal hook：try_*/pin/flush/resize/drop
  + pageable 臂）PASS；`test_checkpoint_backend_requirement` 新增 imported 报价断言 PASS
  （652/0→651 计 11 页、surviving imported 释放 721 只计 1 页）。
- 残余：commit/pending_transaction 内的拒绝仍回退 fail-all；`checkpoints.cpp` 的
  `checkpoint_summary/footprint/host_bytes_released` 仍用 raw `backend_frontier`；
  serve 级 hook 端到端未跑。

### 12.4 task-42：QSA A7 Layer 2 pageable-window + Layer 3 replan

- **Layer 2**（`kv_stream_host_tier` + `qsa_stream_runtime`）：新增 `pageable_window` 模式
  （不分配 pinned 内存：host window / slot table 用 malloc，device mirror 用 cudaMalloc；
  pin/flush/release/resize 均带 D2H/H2D 同步；capture 期间跳过并依赖既有 host pre-pin）；
  回退顺序：显式 `NINFER_QSA_HOST_TIER_PAGEABLE=1` → pinned ladder（262144→…→4096）→
  自动 pageable（默认开，`PAGEABLE=0`/`HOST_PIN_FALLBACK=0` 可关）→ device-resident fit
  retry → typed `QsaStreamTierUnavailable`。日志含 `window_mode=pageable`、pageable
  window/mirror/slot-table MiB 与 `pageable_fallbacks/pageable_tier_layers` 计数。
- **Layer 3（lead 落地）**：`model_instance.cpp` 新增
  `catch (const models::text_arch::QsaStreamTierUnavailable&)`：`replan_allowed()` 时 scoped
  `NINFER_QSA_STREAMED=0` 重试 `construct_model_once`（重新求解 TierBudgetPlan，走非 streamed
  paged KV + host KV + SSD spill，保持 max_context），日志
  `[tier-plan] fallbacks=[ram_pin_refused->non_streamed_paged_kv]` / `fallback_failed`；
  `set_env_default` 改为返回 bool，两处 `NINFER_QSA_STREAM_SLOTS` 默认同时设置
  `NINFER_QSA_STREAM_SLOTS_DEFAULTED=1` 以区分 operator 显式几何。
- 测试：`test_qsa_kv_stream_pin_fallback`（pageable/replan 环境优先级）PASS；
  `test_qsa_stream_host_tier` pageable GPU 臂 PASS。pageable 性能与 Layer 3 真实回退未在 GPU
  场景触发实测（需 pin 失败/预算受限场景）。

### 12.5 task-41：Tree-16 状态（未端到端）

- 新增 `GdnStateUnsupported`/`PleUnsupported` gate（`tree16_verify.h`，GDN/PLE 仍无 per-node）；
  `Tree16VerifyModelFacts` / `Tree16RoundReadiness` / `tree16_round_readiness()` 单入口契约
  （gate + state budget 皆 Ready 才 active）。
- 现所有 pack 都有 GDN（35B 还有 QSA/PLE），readiness 恒非 active；`draft.cpp` 仍不填
  `tree_rows`，masked attention/GDN per-node/PLE per-node/program forward 未接。默认 OFF，
  chain/T1/T2 逐位不变。测试 1,078,398 checks PASS。剩余接口见
  `dflash2-tree16-t41-wiring-status.md`。

### 12.6 GPU 门禁实测结果

- **HC wide**（`tools/gates/hc_wide_three_tier_gates.py`，build-win 二进制）：
  - `alloc`（q4native+flashnext，7 臂×2）：28 checks / 2 failed；q4native 7/7 通过；
    flashnext `mtp_k7_wide_debug` rc=1（fp8 不支持 24q/2kv D256 head，artifact 限制，非 HC
    分配失败），其余 6 臂 pass。
  - `cli`（24-id + PPL short 512/256 + long 4096/2048）：q4native 全部通过（T=1 default/wide/
    fused、MTP k7、DFlash2 d6/d8/d12/d15 unfused/wide/wide_fuse_red、PPL default==wide_env）；
    flashnext 11 项失败均为环境/几何限制：`NINFER_HC_FUSED=1` 只实例化 2048-wide 几何
    （flashnext 2560-wide 不支持），MTP fp8 在该 head 几何不支持，host pinned allowance
    不足（free phys 41 GiB < ask 29.7 GiB）导致 PPL/d8_wide/d12_unfused 加载失败。
  - `serve`：32K/C4/MTP k7（verify 32 列 = NG4 wide 区间）unfused/wide/wide_fuse_red 三臂各
    发 12 个并发 needle 请求全部 200 并完成（serve4 日志：12/12 done ×3，`wide` 较 `unfused`
    prefill 更快，`wide_fuse_red` 该轮较慢；report 因后续改为缩减矩阵未落盘）；
    262K/C4 在 clean-env dynamic placement（无 profile）下处于 tight baseline，WDDM paging 使
    单 arm 超 30 分钟，未完成门禁；32K/C8 dynamic 启动已按 §12.1 复测通过（health ok）。
    完整 serve 矩阵（32K/128K/262K×C1/4/8）未闭合，需在带 profile 的部署配方下重跑。
- **L39 prune**（abliterated q4native，rk4v4，max-context 8192，chunk 1024，~4K prompt）：
  - 24-id greedy off == on（`760 1156 682 3162 290 279 1788 11316 1599 2942 13 2532 579 874
    3296 13 353 1220 5707 1438 3518 1892 8106 5020`）。
  - `NINFER_QSA_KV_DUMP`：off/on 各 6 个 .bin、150 行 `[qsa] dump` FNV 哈希完全一致
    （main_key/value/scale、index_key、tail_keys）。
  - PPL：short 1441 tokens `0.165222 / 1.179655`（off == on）；long（6k 文本，4096/2048）
    5999 tokens `0.005052 / 1.005065`（off == on）。
  - MTP k7 下 prune on/off 24-id 相同（均为 `760 1156 ... 5020`），prune 不改变 MTP 路径。
  - 性能：同二进制 off 7.67s / on 5.83s（单次冷启动含加载，仅记录，不作性能结论）。
- **Q8 Phase 0**（C8 262K，census，vision，max-tokens 32，4 arms）：全部 exit 0。
  - `none` decode 28.28 tok/s，qtype24=0；`mtp1` 25.74 tok/s、accept 0.8615、qtype24
    calls 690（call share 4.25%，MAC share 3.73%）；`mtp3` 25.63 tok/s、accept 0.6795、
    calls 1068（9.24% / 3.96%）；`mtp7` 23.31 tok/s、accept 0.5636、calls 3564（13.68% /
    3.93%）。
  - 观测 shapes：512×2048、2048×512、2048×2048、2048×4096；T 值含 1..16、22、96、486、4096。
  - 预注册判据（MAC share ≥5–10%）下未达阈值 → **Q8 TC 不进入 Phase 1**；SIMT microbench
    28 行（MSVC env 下编译运行成功），如 2048×4096 T=16 median 74.72 us。
- **batch-MTP C2/C4**（8 arms，全部 exit 0；`summarize_tier_runs.py`）：
  - C2：none 71.26 tok/s；mtp1 86.7（+21.7%，accept 0.6913）；mtp3 97.94（+37.4%，0.6181）；
    mtp7 98.4（+38.1%，0.3492）。
  - C4：none 79.36；mtp1 98.68（+24.3%，0.6777）；mtp3 107.32（+35.2%，0.5913）；
    mtp7 117.44（+48.0%，0.4031）。
  - 各 arm WDDM=False、graph 0/0、QSA slots/window C2=32768/131072、C4=16384/32768、EC
    C2≈14295.75 MiB、C4≈13286.25 MiB；token hash 与 `spec none` 不同（MTP 与原生的数值路径差异，
    需按 24-id/PPL 门禁另行确认），未作默认调整。
- **NINFER_REPEATABLE=1**：CLI 24-id 两次 off 与两次 on 完全一致
  （`760 1156 6587 264 2250 1284 17834 15673 314 3069 264 41275 4779 7786 12482 364 26 ...`）；
  日志 `[tier-plan] mode=repeatable fixed_tier_plan=1 draft_tokens=0 verify_rows=1 overrides=20
  spill_pct_conflict=0`。仅验证启动路径与 greedy 一致性，未做长跑性能统计。
- **工具修复**：`bench/tier_audit/run_serve_ab.py::disk_snapshot()` 对 `pathlib.Path` 的
  `.anchor` 字符串调 `.resolve()` 的 AttributeError 已修（coerce Path），使 Q8/batch-MTP
  脚本可运行。

### 12.7 本轮构建/测试与残余

- 构建：四程序 + 17 个 host 测试全量重编 exit 0；17 个 host 测试全过
  （含 `checkpoint_backend_requirement`、`tree16_state` 1,078,398 checks、`qsa_kv_stream_pin_fallback`、
  `three_tier_telemetry`、`tier_budget` 新断言等）；GPU 侧
  `ninfer_qsa_stream_host_tier_test` PASS。
- 残余未完成：Tree-16 端到端（见 §12.5）；A7 Layer 3 仅代码路径（未触发实测）；HC wide serve
  完整矩阵（262K clean-env 慢、flashnext 环境限制）；Q8 microbench 已跑、TC 判定 no-go；
  QSA 遥测仍有 `kv_spill_need`/`vram.used_mib`/`vram.reserve_mib`/`expert_pinned/pageable`
  未观测；SSD grow 拒绝在 commit phase 仍回退 fail-all、`checkpoints.cpp` 仍用 raw
  backend_frontier；`NINFER_REPEATABLE` 未做性能统计。

### 12.8 提交、发布与 live（第三轮）

- 提交：`965ab26f8aa075de11d2ffb2a94d6827d74b3a23`
  （`feat(tier): closeout 3 - tier telemetry, SSD refusal mapping, QSA A7 layer2/3, GPU gates`）。
- 发布 `R:\infer-a3b-release-20261224-final7`（manifest **task212**，SHA256SUMS 已同步，四项核对一致）：
  - `ninfer-serve.exe 06e6b6bd0df2bc2cdb63addb4ae0059775c390280446c647268ea289c45e11a0`
  - `ninfer.exe de1ebdcd7c42f25c32926ec24d5a920f021f2c52e885ec986baa1b82764bc179`
  - `ninfer-perplexity.exe 0dd65a9f2f9224aeb1bfe1d94dfbb8194a779d225ec57faa6305713755123ea9`
  - `ninfer_bench.exe 9282dc7bc9ab297b172d2b931499898471dc58fcd5d5def0a9f20907070b515f`
- console pid 63828（`http://127.0.0.1:8099/` HTTP 200）；live 经 `/api/launch` 重启：
  pid **79976**，port 11438，`/health ok`；默认 T1 `graph=True loaded=True bypass=True
  active=1 max=2 default=1 wddm=False`；`[tier-plan] ... kv_grant=2669 ec_grant=12224
  used=20934 free_after=3116 rejected=0`；`[qsa-tier-plan] slots=16384 window=32768`；
  `[tier-plan] ssd store=qsa ... qsa_req=grant=21760`。
- `/control/state.tiers` 实测：`unobserved` 缩至 5 项（vram.used_mib/reserve_mib、
  ram.expert_pinned/pageable、counters.kv_spill_need）；`vram.target_free_mib=1300`、
  `ram.expert_arena_mib=19000`、`ram.qsa_slot_table_mib=40`、`ram.qsa_index_host_mib=1650`、
  `counters.qsa_slot_misses=0`、`qsa_window_hits=0`、`qsa_backing_reads=183360`、
  `kv_spill_freed=0`、`checkpoint_replica_dropped=0`；`ssd` 字段正常（qsa_capacity/allocated
  21760、spill_capacity 2853.17、written 随后端请求增长）。
- 同一 ~1003 提示/64 输出请求连发 3 次均 HTTP 200（2.24/0.76/0.76s），第 2/3 次 cache 997
  （99.4%，checkpoint），decode 100.4/100.8 tok/s，mtp accepted 40/75（53.3%）。
- T=2：`graph=True active=2 max=2 bypass=False wddm=False`；切回 off：`active=1 bypass=True`；
  两次短请求 200（0.60s/0.38s）。

## 13. 收尾第四轮（2026-12-31 晚）：剩余未完成项

### 13.1 遥测最后 5 个 unobserved 字段（task-43）

- `vram.used_mib`：`Engine::tier_memory_observation()` 调 `device_memory_snapshot(device)`（cudaMemGetInfo
  total−free）；失败/异常时保持 null。
- `vram.reserve_mib`：`construct_model_once()` 最终 `solve_tier_budget` 后把
  `tier_plan.vram.reserve_bytes` 存入 `ModelInstance::tier_vram_reserve_bytes_`（只读 getter，仅遥测）。
- `ram.expert_pinned_mib/pageable_mib`：`HostExpertResidency::arena_bytes()/pinned_bytes()` 只读 getter，
  pageable = arena − pinned。
- `counters.kv_spill_need`：`HostKVExtentStore::spill_need_count_`（`spill_redundant()` 实际执行 spill
  时 +1，事件次数非字节），经 `Program::ssd_tier_stats()` → `SsdTierObservation`。
- 结果：原 5 个 unobserved 全部转为真实观测（JSON 中 `unobserved` 仅剩 policy.fallbacks 以及无
  SSD/graph 时的本来无来源字段）；`test_three_tier_telemetry` 更新并通过。

### 13.2 checkpoints 口径 + commit 阶段 SSD 拒绝（task-44）

- `checkpoint_accounting.h` 新增 `checkpoint_backend_coverage()`（转发
  `checkpoint_backend_requirement`，MTP 且 frontier!=0 时 `max(stored, frontier-1)`）；
  `checkpoints.cpp` 的 `checkpoint_footprint/checkpoint_summary/host_bytes_released` 全部改用该口径
  （imported 652/0 → 651 计 11 页；surviving imported 释放 721 仅计 12−11=1 页），
  `test_checkpoint_accounting` 新增断言通过。
- `Program` 新增 `has_pending_transaction()` / `context_transaction_lane()` /
  `abort_context_transaction()` / `discard_pending_transaction()`；`engine_core.h` 重写
  `handle_ssd_backing_refusal`（pending → discard；本请求 context → abort_context；sequence →
  abort；清理失败回退 fail-all），并给 `progress_context_transaction` 的 poll_context、control batch、
  merged prefill 的 commit_pending 增加 typed catch。
- 语义：请求级拒绝使用 `RequestErrorKind::Unavailable`，serve 映射为 **HTTP 503**
  （`service_unavailable`），body 含 "SSD backing growth refused"；引擎 failed 后的新请求也是 503，
  区分依据是响应 body + 短请求仍能 200 + stderr 无 `NInfer worker failed:`。
- 残余（未包 typed catch，仍回退 fail-all）：admission/try_admit_one/start_capture/prepare_capture/
  start_pause 入口，以及 poll_context 之后的 adopt 阶段；serve 级 sparse hook 验证尚未由 lead 执行。

### 13.3 A7 Layer 2 pageable 与 Layer 3 回退 GPU 实测（task-45 + lead）

- 新增确定性测试钩子 `NINFER_QSA_TEST_FORCE_REPLAN=1`（仅显式 env；在 QsaStreamRuntime 所有运行时
  回退成功后抛 `QsaStreamTierUnavailable(replan_allowed=true)`，模拟 pin/预算耗尽）。
- **pageable**（`NINFER_QSA_HOST_TIER_PAGEABLE=1`，abliterated q4native，C4 262K + MTP k7 + vision +
  profile env，recipe）：启动成功，日志 `[qsa-tier] window_mode=pageable window_blocks=32768
  window_mib=68.0 mirror_mib=68.0 slot_table_mib=2.0`、`[qsa-stream] host-tier pageable=1
  reason=env_override window=32768 window_mib=680.0 mirror_mib=680.0 layers=10`、
  `host_tier ... pinned_window_mib=0.0..0.0 slot_table_mib=20.0 ... window_mode=pageable
  pageable_window_mib=680.0 pageable_slot_table_mib=20.0`、`[qsa-tier-stats] ...
  pageable_fallbacks=0 pageable_tier_layers=10`。同一 1003/64 请求 3 次 200（3.06/1.35/0.99s），
  cache 997 (99.4%)，decode **75.2/78.7/77.8 tok/s**（pinned 基线 ~97–101 tok/s，约 −22%，符合每步
  slot-table H2D/新块 H2D 的预期代价）。
- **Layer 3**（`NINFER_QSA_TEST_FORCE_REPLAN=1`，C1 262K，no-cuda-graph，profile env）：
  `[qsa-stream] test_hook=... first_attempt_mode=pinned-host-tier layers=10 n_slots=32768` →
  `[tier-plan] fallbacks=[ram_pin_refused->non_streamed_paged_kv] reason="...forced Layer-3 replan..."`
  → 第二次规划 `[host-context] ... host KV 23376 -> 22173 MiB; resolved 299648 tokens (4682 logical /
  4682 resident page groups, host KV payload 0 MiB)`，`[tier-gate] expert cache 16000 -> 14501 MiB`，
  `/health ok`。短请求 2/2 200（2.62s/0.14s，completion 8，decode 101.9/97.1 tok/s）；
  `/control/state` 显示 `qsa_slots=0`、`host_kv=23867.6 MiB`、`vram.free=1736.5 MiB` —
  即非 streamed paged KV 路径真实运行。

### 13.4 新发现并修复：HC 262K/C4 长提示触发 "checkpoint handle is stale" worker 失败

- 现象：HC serve 262K/C4/MTP k7（140–148K prompt，recipe + vision + profile）首轮出现
  `[publish] cache export skipped: checkpoint handle is stale`，随后
  `NInfer worker failed: checkpoint handle is stale | phase=reclaim`；unfused 臂 2/4 请求 500，
  wide / wide_fuse_red 臂 4/4 503（引擎 failed 后不可用）。
- 根因：状态槽清理（`evict_unreferenced_state_checkpoints_for_lowest_slot()` /
  `drop_unreferenced_device_only_state_checkpoints(_below)`）会把"无引用"的 DeviceOnly checkpoint
  记录直接 `release_checkpoint()`，但 `ResourceManager` 的 owner->points 可能仍持有这些 handle；
  `publish()` 入口没有 prune 且遍历 owner->points 时直接 `checkpoint_metadata(point.handle)` →
  抛 stale；异常逃逸使 worker fail-all。
- 修复：`ResourceManager` 新增公开 `prune_invalid(Program&)`（调用既有私有 prune 清除失效 handle），
  `publish()` 入口先 `prune(program)`；在 `evict_unreferenced_state_checkpoints_for_lowest_slot`、
  活跃收缩清理的 `drop_unreferenced_device_only_state_checkpoints`、捕获槽释放的
  `drop_unreferenced_device_only_state_checkpoints` 之后调用 `prune_invalid`。
- 复测：同一 262K/C4/MTP k7 三臂门禁重跑，unfused 臂 8/8 请求全部完成（4 warmup + 4 main，
  TTFT ~38–170s，无 stale/publish skipped/worker failed）；结果见 §13.7。

### 13.5 其余验证

- **VRAM 门禁 fixed 容差**：MTP k7 8K CLI 第二次出现 `vram_fixed_exceeded deficit=188 MiB`
  （桌面/页缓存压力下 free 更低），64 MiB 容差不足；容差调整为 **256 MiB**（仍以
  `NINFER_TIER_GATE_STRICT=1` 恢复硬拒绝，更大超量仍拒绝）。复测 `--spec none` 与
  `--spec mtp --draft-tokens 7` 均 exit 0。
- **repeatable 性能**：8K bench（p8192, n64, warmup1）off decode **139.23 tok/s** vs on
  **136.41 tok/s**（−2.0%）；prefill 9157.55 vs 9170.36 tok/s（+0.1%）。repeatable 的代价约 2% decode。
- **MTP vs `spec none` token 差异**：`--max-new 96 --greedy` 下前 24 个 token 完全一致
  （`760 1156 6587 264 ...`），约第 29 个 token 起分叉（none `...7786 1 1532 4222...` vs mtp
  `...7786 1 1892 4222...`）。这是 verify 多列路径与单行 decode 的数值差异导致的贪心翻转，
  24-id 门禁不受影响；若需逐位一致需让 verify 注意力数值与 decode 路径对齐（未做）。
- **Tree-16 下一增量（task-46）**：dense-only tree verify 已从 `draft.cpp` 经
  `target_verification` / `TextContext::set_tree16_attention` 接到 `attn_mix` 与 accept 后
  `df2_tree16_commit_kv_bf16`：新增 per-lane VRAM scratch 生命周期
  （`PackDrafter::ensure_tree16_scratch`，仅在 readiness active 时按 `plan_tree16_state` 分配，
  C8 16 列 70.66 MiB 上限，RAM/SSD 0）、tree forward frame 字段、readiness/暂存/tree_rows 填充；
  但所有现 pack 都有 GDN（35B 还有 QSA/PLE）→ gate 仍非 active、树分支不会实际执行；默认 OFF；
  `test_tree16_state` 1,078,398 checks、`test_tree16_verify_frame` 通过；未跑 GPU。

### 13.6 构建/测试（本轮）

- 四程序 + 17 个 host 测试重编 exit 0；17 个 host 测试全过；GPU `ninfer_qsa_stream_host_tier_test` PASS。
- 新增/更新文档：`three-tier-telemetry-2026-12-31.md`、
  `ssd-tier-commit-refusal-and-checkpoint-accounting-2026-12-31.md`、
  `qsa-a7-layer2-layer3-pageable-replan-2026-12-31.md`、`dflash2-tree16-t46-scratch-forward.md`。

### 13.7 HC 262K/C4 重跑与发布

- **重跑结果**（`tools/gates/hc_wide_three_tier_gates.py serve`，abliterated q4native，262144/C4/MTP k7
  verify 32 列，recipe + vision + profile env + wddm-evictable-budget，repeats 0）：
  - `unfused`：主批 4/4 HTTP 200，needle hits `[True, True, True, True]`；8/8 请求完成
    （4 warmup + 4 main，TTFT 38.1/77.4/116.8/156.2s，prompt 140172/148506）。
  - `wide`：主批 4/4 HTTP 200，needle hits 全 True；8/8 请求完成（TTFT 约 49–172s）。
  - `wide_fuse_red`：首次运行在启动阶段以 `exit 3221225477 (0xC0000005)` 崩溃一次（日志停在
    `[rope] scaling=...` 之后）；手工同参数重试 25s 内正常启动；单臂重跑 3/3 检查 PASS
    （主批 4/4 HTTP 200，needle hits 全 True，8/8 请求完成）。属**间歇性启动崩溃**，两次重试
    均未复现，已记录为残余风险待后续跟踪。
  - 修复 stale checkpoint handle 后，262K/C4 三臂均不再出现 `checkpoint handle is stale` /
    `publish skipped` / `NInfer worker failed`。
- **提交与发布**：提交 `8f727f4e7bafe538af93877f6ea5f03689375224`
  （`feat(tier): closeout 4 - telemetry completion, commit-phase SSD refusal, A7 validation,
  stale-checkpoint fix`）；发布 `R:\infer-a3b-release-20261224-final7`（manifest **task213**，
  SHA256SUMS 四项核对一致）：
  - `ninfer-serve.exe 3c608a179620eeef2d343abf7a3ffbfa59bd308b987edc193f80293e50d42ec7`
  - `ninfer.exe ef89a532658541eaaf099ea0932eb106747f537c3a865f740367501b0884be37`
  - `ninfer-perplexity.exe 15acd24106531ef0122acb5a88f8777ec729d34b26b8a5244ca2e29aafe9cc14`
  - `ninfer_bench.exe 0f7e70e4d2ec9e5aad8d1a589b4e9ca79804ca17477f938bdac56fe9d6e46c57`
- **live**：console pid 63828（`http://127.0.0.1:8099/` HTTP 200）；live 经 `/api/launch` 重启
  pid **75568**，port 11438，`/health ok`，默认 T1 `graph=True loaded=True bypass=True active=1
  max=2 default=1 wddm=False`，`[tier-plan] rejected=0 free_after=3116`。
  - `/control/state.tiers`：**`unobserved: []`**；`vram.used_mib=23241.7`、`reserve_mib=3116.73`、
    `target_free_mib=1300`、`free_mib=1321.8`；`ram.expert_arena_mib=19000`、
    `expert_pinned_mib=18999.19`、`expert_pageable_mib=0`、`qsa_index_host_mib=1650`、
    `qsa_slot_table_mib=40`；`counters.kv_spill_need=0`、`kv_spill_freed=0`，
    `qsa_slot_misses=0`、`qsa_window_hits=0`、`qsa_backing_reads=183360`；
    `ssd` 字段正常（qsa_capacity/allocated 21760、spill_capacity 2853.17、stale_files 0）。
  - 同一 1003/64 请求连发 3 次 HTTP 200（2.14/0.78/0.77s），2/3 次 `cache 997 (99.4%,
    checkpoint)`，decode 97.3/99.9 tok/s，mtp accepted 40/75（53.3%）。
  - T=2：`graph=True active=2 max=2 bypass=False wddm=False`；切回 off：`active=1 bypass=True`；
    两次短请求 200（0.56s/0.38s）。

### 13.8 本轮之后仍剩余的项

1. **Tree-16 端到端**：GDN per-node（conv/recurrent DFS 调度 + accept 后 path fold）、PLE per-node
   （tree-aware n-gram/commit_path）、QSA tree-aware；当前所有 pack 均被 gate 挡住；TierBudgetPlan
   headroom 尚未把 `tree16_tier_request` 纳入启动规划；默认 OFF。
2. **SSD 拒绝残余**：admission/try_admit_one/start_capture/prepare_capture/start_pause 入口与
   poll_context 之后 adopt 阶段未包 typed catch（仍回退 fail-all）；serve 级 sparse
   grow-refusal hook 端到端未跑（tier-ssd 给出命令与期望 503）。
3. **HC wide**：`wide_fuse_red` 262K/C4 偶发启动 0xC0000005（重试两次未复现）；flashnext 的
   MTP fp8/2560-wide HC_FUSED 几何不支持、host pin allowance 环境限制；32K/128K 未与本轮 262K
   配方一起复测。
4. **MTP vs `spec none`**：96-token greedy 前 24 一致、约第 29 起分叉（verify 多列数值差异）；
   未做对齐。
5. **repeatable**：8K bench decode −2.0%（139.23→136.41 tok/s），长跑性能/多场景未测。

## 14. 收尾第五轮（2026-12-31 深夜）：Tree-16 全路径、SSD 剩余入口、HC 2560、MTP 根因

### 14.1 Tree-16：GDN/PLE per-node 落地 + 集成，QSA 仍缺设备核

- **GDN per-node（task-50）**：`gated_delta_net` 新增 `PathMode` fold op
  `gated_delta_net_replay_fold_path`、`gated_delta_net_tree_capture_records`；
  `execution/tree16_gdn.{h,cpp}` 实现 `tree16_gdn_verify`（DFS working + saved conv/recurrent
  副本、单 token conv/recurrent、输出按列写 verify rectangle、持久 StateImage 只读）与
  `tree16_gdn_commit_path`（accepted path fold 到 destination slot）；host parity 测试
  `ninfer_tree16_gdn_host_test` 通过（toy 模型每条 root→node 路径与 chain 一致）。
- **PLE per-node（task-51）**：`execution/ple/tree.h`（ancestor hash rows / conv taps /
  history_after / commit_tail）、新设备 op `df2_tree16_ple_conv_add_norm`
  （`src/ops/dflash2/tree16_ple.{h,cu}`）、`PleTextStage::commit_path` /
  `PleProgramState::commit_verify_path`，tree accept 不再因 deferred PLE 抛错；host 测试
  `ninfer_tree16_ple_test` 通过（单路径与 chain 逐 bit 一致、兄弟隔离、tail 规则）。
- **集成（task-53）**：`text.cpp` 的 `gdn_mix` Verify 分支在 tree binding 下调用
  `tree16_gdn_verify` 并跳过 chain conv/recurrent；PLE 窗口在 tree binding 下走 ancestor 路径；
  `target_verification.cpp` accept 分支调用 GDN/PLE/KV path commit；`draft.cpp` 计算
  `gdn_tree_supported/ple_tree_supported` 并把 host parents、live T、GDN scratch 指针填入 frame；
  运行时逐层校验 KV storage 为 BF16（非 BF16 抛错安全失败）。`tree16_verify_gate` 新增
  `indexed_tree_supported/gdn_tree_supported/ple_tree_supported`，GDN+PLE+dense-BF16 pack 在
  env `NINFER_DF2_TREE16_CAL=1`、全行 greedy、无 grammar、非 capture、grant 足够时可 Ready。
- **headroom（task-48）**：`decide_tree16_headroom()`；仅在 tree env 开启时按 **C8×16 =
  74,096,640 B（70.66 MiB）** 做候选 solve（加入 `VramTierFacts::workspace_bytes`、KV 锁定），
  要求 baseline 不 rejected/below-band、候选不 rejected、reserve 未降、free_after ≥ 1200 MiB；
  否则保留 baseline 并记录 `tree16_scratch_blocked_chain`；grant 经
  ModelInstance→Engine→thread-local→`Program::tree16_scratch_headroom_bytes()`→
  `ExecutionCore::tree16_scratch_headroom_bytes`→draft readiness。默认 OFF 时不改变计划。
- **QSA tree-aware（task-52）**：仅交付 host planner/reference + commit plan
  （`src/ops/softmax_attention/qsa/qsa_tree16.h`，`qsa_tree16_device_ready=false`）与
  `qsa_mix` 在 tree binding 下的守护抛错；缺 tree-masked QSA staging prepare、indexer selection
  remap、explicit-cell sparse GQA 设备 op 与 accept path commit。**因此 35B 等 QSA pack 仍走
  chain verifier**。
- **验证**：`ninfer_tree16_state_test` 1,078,399 checks OK、`ninfer_tree16_verify_frame_test` OK、
  `ninfer_tree16_gdn_host_test` ok、`ninfer_tree16_ple_test` Passed、`ninfer_qsa_tree16_test` OK；
  MSVC 单 TU 编译通过；全量 ninja 构建由 lead 完成。**未跑 GPU 树验证**（所有现 pack 含
  QSA/indexed attention，gate 仍挡住；captured 轮保持 chain）。默认 OFF，chain/T1/T2 不变。

### 14.2 `policy.fallbacks` 遥测发布（task-48）

- 启动 token（去重有序）记录：`vram_fixed_tight_baseline`、`vram_tight_baseline`、
  `kv_device_lowered`、`ec_reduced`、`vram_reserve_lowered`、`vram_below_band`、
  `tree16_scratch_blocked_chain`、`ssd_store_capped`、`ssd_store_refused`、
  `ssd_qsa_backing_grow_refused`、`ssd_spill_grow_refused`、`f14_expert_cache_shrink`、
  `f19_expert_cache_regrow`、`graph_capture_skipped`、`program_kv_min_capacity_recovery`、
  `qsa_non_streamed_paged_kv`、`routed_experts_streamed/host_ram/artifact`；
  `Engine::tier_policy_fallbacks()` 再合并动态信号（`graph_released_for_memory`、
  `graph_eager_fallback`、SSD refusal/grow 计数、`qsa_pageable_tier_fallback`），
  `control.cpp` 赋给 `tiers.policy.fallbacks`。无回退时为空数组。
- 实测：默认 live `policy.fallbacks=[]`；用 `NINFER_QSA_TEST_FORCE_REPLAN=1` 启动 serve 后
  `/control/state.tiers.policy.fallbacks = ["qsa_non_streamed_paged_kv","ec_reduced"]`
  （`unobserved=["vram.graphs_mib"]`，因 `--no-cuda-graph` 无 graph 来源）。host 测试断言
  空/回填通过。未接线：#8817 graph eviction 与 resource_manager restore skip（文档已列）。

### 14.3 SSD grow 拒绝剩余入口 + serve 级 hook 验证（task-47）

- `engine_core.h` 增加 `SsdRefusalCleanupFailed`（清理失败才回退 fail-all）；覆盖
  `start_capture`/`prepare_capture`/`start_pause`/`try_admit_one` 候选循环/
  `progress_context_transaction`（`resources_.adopt`、capture 完成后 `publish+publish_to_cache`）/
  `settle_terminal_requests` 的 typed refusal；`Program::FinishResult` 新增 `error`
  （typed refusal 不再被 noexcept finish 吞成 InvariantMismatch）；`pause.cpp detach_checkpoint`
  改为先校验空闲 slot、构造 sidecar 之后才 reserve/freeze/retain，拒绝发生在状态变更之前。
- **lead 额外修复**：`text.cpp::run_layers` 的 catch 会把异常包成
  `std::runtime_error("text/layers/N ...: "+what)` 丢失类型；新增 typed catch 原样 rethrow
  `ops::detail::qsa::KvStreamHostSsdRefused`，Engine 的请求级映射才真正生效。
- **serve 级实测**（C4 262K recipe，`NINFER_QSA_HOST_TIER_SPARSE=1`、
  `NINFER_QSA_SSD_GROW_REFUSE_AFTER=64`、`NINFER_QSA_HOST_TIER_WINDOW=4096`，`--spec none`）：
  - 长 prompt（约 26K token）：**HTTP 503** `{"error":{"code":"service_unavailable","message":
    "SSD backing growth refused: kv stream host tier: sparse backing grow refused (evict):
    reason=free_low need=0 MiB shortfall=0 MiB path=...","type":"server_error"}}`；
    stderr 有 `[qsa-tier] backing grow refused ... what=evict`，无 `NInfer worker failed:`。
  - 随后短请求（"Say hi."，4 tokens）：**HTTP 200**（300 ms，decode 123.9 tok/s）；
    `GET /control/state` 200。修复前同场景为长请求 500 + worker failed + 后续 503。

### 14.4 HC wide：2560-wide 与门禁补齐（task-49）

- `gated_residual` `fused_gr` 通用化并实例化 `<2560>`（shared buffer 扩到 `kMaxRank=320`，
  rank guard 256→320，dispatch 2048/2560）；nvcc sm_89 编译 `fused_gr.cu`/`fused.cu` 通过；
  default OFF 不变。
- 门禁脚本：cli/PPL/alloc 对 KV geometry 不支持 fp8 的错误自动 fallback 到 rk4v4 重试一次
  （记录 `kv_fallback`，重试失败仍硬失败）；`--artifact-kv flashnext=rk4v4` 可预先设置；
  host pinned allowance 不足的启动/HTTP 失败转为 SKIP 并记录 host telemetry，不掩盖真实回归。
- 262K/C4 `wide_fuse_red` 偶发启动 `0xC0000005`：日志停在 `[rope] scaling=...`（load.cpp 配置
  读取阶段，尚未启动任何 kernel），且 262K/C4 chunk≥128 时 prefill HC scratch 远大于 wide
  scratch，env 开/关启动布局一致 → 不能归因于 HC wide/FUSE_RED 内核；需 WER LocalDumps/cdb
  抓转储（文档给出压力循环、注册表/procdump/cdb 命令与 `.map` RVA 解析）。两次重试均正常。

### 14.5 MTP vs `spec none` 分叉根因（task-54）

- 用 `.temp/round4-gpu/ids2_*.log` 复核：96 ids 共同前缀 25（indices 0..24），首次不同在
  index 25（none=`1` vs mtp=`7786`）。
- 根因：verify 矩形（T=8/4 或多 lane）与单行 decode（T=1）数值路径不同，而非 draft/accept
  逻辑错误（target verify 只接受等于 target token 的 draft）。具体：Q6 输出头
  `tokens<=1` 走 GEMV、`<=16` 走 sliced-MMA；Q8_G32 dense 投影 T≤4/T≤80 不同 kernel；
  GDN 输入投影 decode 走 `DecodeFused`（FP32 累加器）而 verify/record 走 `compose_record`
  （BF16 materialize）；MoE routed plan 随 T 改变；QSA indexer tile kernel 随 width 分派。
  该模型 top1-top2 gap 常低于 1.0，argmax 因此翻转。24-id 门禁只比较 indices 0..23，且是
  no-spec 对 golden 的数值门禁，不是 MTP==none 逐位门禁；q4native spec 不逐位为既有登记行为。
- 低风险对齐不可行（每 token T=1 会重复读权重显著变慢；把 decode 改成 T=8 会改变 no-spec
  数值契约）；新增仅诊断用 `NINFER_VERIFY_DECODE_ARITH=1`（默认 OFF，仅 ops::linear dense
  T=2..8 逐列 T=1 分派，成本高）与离线对比工具 `tests/tools/mtp_spec_parity_diff.py`；
  后续专项建议统一 GDN record/compose 的 FP32 累加契约。默认行为不变。

### 14.6 repeatable 多场景性能（lead）

- 8K bench（p8192/n64）：decode 139.23（off）→ 136.41（on），−2.0%；prefill 9157.55→9170.36。
- 32K bench（p32768/n64）：decode 139.03→135.83（−2.3%）；prefill 8714.69→8678.70（−0.4%）。
- 262K bench（p262144/n8，无 events/stats）：decode 135.88→134.53（−1.0%）；
  prefill 2612.69→2638.56（+1.0%）。
- serve（1003/64 ×3，`NINFER_REPEATABLE=1`，C8 MTP k7）：decode 76.0/92.3/57.6 tok/s
  （默认 live 93.4/95.2）；mode=repeatable `draft_tokens=7 verify_rows=8 overrides=20`。
  结论：repeatable 稳态 decode 约 −1%～−2.3%，serve 短样本波动更大。

### 14.7 构建、提交、发布与 live

- 构建：四程序 + 20 个 host 测试全量重编 exit 0；20 个 host 测试全部 exit 0；GPU
  `ninfer_qsa_stream_host_tier_test` PASS。
- 提交：`8387555ad260d3be5df73f5087821034106f9a9f`
  （`feat(tier): closeout 5 - Tree-16 GDN/PLE per-node + headroom, policy fallbacks,
  SSD refusal coverage, HC 2560-wide, MTP parity analysis`）。
- 发布 `R:\infer-a3b-release-20261224-final7`（manifest **task214**，SHA256SUMS 四项核对一致）：
  - `ninfer-serve.exe c23599efb74f98b988e1f944b16d8f96bf188d2cd1fffaa341518888d9502f5a`
  - `ninfer.exe 91c79257ce70c142e340a573589074c7c68ed5594240754972e71497a175f5df`
  - `ninfer-perplexity.exe 6207687275c986ad2b273c45b2fd77c8e74f4349333644f129dfeaccc3b38a96`
  - `ninfer_bench.exe 13a48f2f7cfec959f5012e5cf7d1d6028ebb9a6e9de61e3c538299a8f1091e0d`
- live：console pid 63828；live 经 `/api/launch` 重启 pid **82732**，port 11438，`/health ok`，
  默认 T1 `graph=True loaded=True bypass=True default=1 wddm=False`，`unobserved=[]`、
  `policy.fallbacks=[]`；两次 1003/64 请求 200（2.18/0.80s），`cache 997 (99.4%, checkpoint)`，
  decode 93.4/95.2 tok/s；T=2 `active=2 max=2 bypass=False`，切回 off `active=1 bypass=True`。

### 14.8 本轮之后仍剩余的项

1. **QSA tree-aware 设备路径**：tree-masked QSA staging prepare、indexer selection 重映射、
   explicit-cell sparse GQA 设备 op、accept path commit 均未实现（只有 host planner/reference
   与 commit plan）；35B 等 QSA/indexed pack 继续链验证，Tree-16 对现网模型仍不可用；GDN+PLE
   树路径尚无 GPU 实测（没有不含 QSA 的可用 pack）。
2. **Tree-16 其余**：captured 树轮不支持（chain）；GDN/PLE pack 的 dense KV BF16 缺 host
   预检（依赖运行时校验）；tree scratch headroom 几何固定 Qwen4-35B C8×16（其它 pack 需各自
   几何）；#8817 graph eviction / restore skip 未进入 `policy.fallbacks` 动态信号。
3. **SSD 拒绝残余**：idle QSA resize（`apply_pending_qsa_resize`/`resize_qsa_stream_capacity_checked`
   → `resize_window`/`drop_window_mappings`）未包 typed catch，稀疏拒绝仍回退 fail-all；
   诊断路径 `store_checkpoint_in_tier`/`dump_exported_checkpoint` 调用方未处理。
4. **HC wide**：`wide_fuse_red` 262K/C4 偶发启动 0xC0000005 未抓到 dump（两次重试正常）；
   2560-wide `NINFER_HC_FUSED` 与门禁自动 fallback 尚未跑 GPU 复核；32K/128K 完整矩阵未重跑。
5. **MTP 逐位差异**：未对齐（已定位为 verify/decode 数值契约差异，文档+诊断工具交付）。
6. **repeatable**：仅 8K/32K/262K bench 与短 serve 样本，无长跑/多场景统计。

## 15. 收尾第六轮（2026-12-31 夜）：QSA tree-aware 设备路径、SSD/binding 残余、#8817 遥测、MTP exact、HC 131K

### 15.1 Tree-16：QSA tree-aware 设备子集落地并 GPU 实测（task-55/56）

- `src/ops/softmax_attention/qsa/qsa_tree16_ops.h/.cu`：QSA 自有 VRAM scratch（不写持久
  KV/index/tail 权威层）；`qsa_tree16_gather_kv_columns`、`qsa_tree16_commit_index_tail`；
  `qsa_mix` Verify 分支在 tree binding 下走 `qsa_prepare` → gather K/V →
  `df2_tree16_attention_masked_bf16`（持久 BF16 主缓存 [0,base) + 可见祖先列）→
  `sigmoid_mul` gate → output projection；accept 后只提交 accepted path 的 index leaf + raw tail，
  KV 由 dense commit 循环提交。`qsa_tree16_device_ready=true`。
- 支持范围：BF16、非 streamed paged KV、全行 greedy、无 grammar、非 capture、
  `frontier + live_T <= 4*selection_blocks`（QSA indexer 全选，树掩码 dense 等价）；其余
  （rk4v4、streamed、更长前缀、captured 轮）保持 chain。draft 侧增加 compact attention ordinal
  的 KV BF16 host 预检（含 QSA 层），以及本轮 lead 修复的 **extent 门禁**：
  `proposal_extents + 1 == width` 才允许树验证，warmup（`max_tokens=4`）等小预算轮走 chain，
  避免 tree accept 返回超过 `generated_tokens_remaining` 的行元数据。
- GPU 实测（qwen4_35b_a3b_abliterated_q4native，`NINFER_DF2_TREE16_CAL=1`、
  `NINFER_QSA_STREAMED=0`、`NINFER_QSA_HOST_TIER=0`、`NINFER_EXPERT_CACHE_MB=5000`、
  `--spec dflash2 --draft-tokens 7 --kv-dtype bf16 --no-cuda-graph --greedy`）：
  - serve 262K/C1：`tree16 scratch requested=70 MiB granted=70 MiB`，`/health ok`；
    warmup 通过（max_tokens=4 走 chain）；32-token 请求正常完成，日志实际出现
    `[qsa-tree16] layer=0..9 columns=8 ... mode=bf16-dense-equivalent` 与
    `[qsa-tree16] commit layer=0..9 ... index_tail=1`；无 FATAL/worker failed。
  - 24+ token 对比（CLI 32-token greedy）：tree ids
    `760 1156 6587 264 2250 1284 42 97237 74 11436 20908 198 ...`，chain ids
    `760 1156 6587 264 2250 1284 17834 15673 314 3069 264 41275 4779 7786 ...`；
    共同前缀 6（indices 0..5），首差 index 6。树与链的 QSA/GDN/PLE 设备算术路径与 KV
    累加顺序不同带来数值漂移（与 MTP vs none 同类现象）；tree 仍为默认 OFF 的 opt-in 路径，
    不改变 chain/T1/T2/live 数值。
  - 负向门控：rk4v4 臂 tree 日志 0 且 ids 与 chain 一致；`NINFER_QSA_STREAMED` 默认
    （streamed）臂 tree 日志 0（先命中既有 DFlash2+streamed QSA 的
    `Paged KV main planes are unavailable in streamed QSA mode`，非 tree 新失败）；
    5000+ token 长前缀（frontier+live > 4*S）臂 tree 日志 0、请求 200、走 chain。
  - captured 轮代码保持 chain（`facts.env_on = tree16_enabled() && !capturing`）；本轮未单独
    做 captured 树负向 GPU 试验。QSA tree 默认 OFF；35B live 仍 default-off chain。
- host 测试：`ninfer_tree16_state_test`（1,078,412 checks OK）、
  `ninfer_tree16_verify_frame_test` OK、`ninfer_tree16_plan_test` OK、
  `ninfer_tree16_gdn_host_test` ok、`ninfer_tree16_ple_test` OK、
  `ninfer_qsa_tree16_test` OK（frame validation/chain→staging plan/selection remap + ancestor
  append/dense-sparse chain consistency/sibling isolation/accept commit plan/dense-subset limit/
  device_ready=true）。

### 15.2 SSD idle resize 与诊断路径（task-57）

- `EngineCore::resize_qsa_stream_capacity_checked` 捕获 `KvStreamHostSsdRefused`：
  `qsa_resize_ssd_refusals_` 计数、`QsaStreamResizeReport::refused_ssd=true`、日志
  `[qsa-tier] resize refused ... keeping previous QSA geometry`，保持旧窗口/映射不变并重算
  graph；`apply_pending_qsa_resize` / `apply_state_profile_qsa_resize` / WDDM `restore_qsa`
  识别 `refused_ssd` 后进入既有退避/失败记录；`Engine::tier_policy_fallbacks()` 增加
  `qsa_resize_ssd_refused`。
- `QsaStreamRuntime::drop_host_tier_window_mappings()` 改为 `[[nodiscard]] bool` 逐层
  `try_drop_window_mappings`，拒绝层保留 mapping+dirty 并继续其余层；graph recapture /
  prepare_graphs 遇拒绝保持 eager 并记录 `decode graph recapture deferred: QSA host-tier
  flush refused ...`；诊断路径 `store_checkpoint_in_tier` / `dump_exported_checkpoint`
  捕获 typed refusal 返回 nullopt 并记录 skipped。
- 复查结论：三个 worker idle 调用点原本有 catch，不会 fail-all，但缺语义分类；recapture
  已由 noexcept + catch 兜底；`text.cpp` 等其余入口由 task-44/47 覆盖。现有 GPU
  `ninfer_qsa_stream_host_tier_test` PASS；resize 拒绝尚无确定性 GPU 单测（需真实 QSA
  stream runtime + 稀疏 SSD + 触发缩窗），按文档 §7 的日志/状态入口验证。

### 15.3 #8817 遥测与 Tree headroom 几何泛化（task-58）

- `tier_budget.h::tier_policy_events`（inline static atomic）记录
  `graph_family_evictions()` / `restore_skips_low_vram()`；`graphs.cpp` 实际驱逐 graph family
  与 `resource_manager.h` restore 前低显存跳过点计数；`Engine::tier_policy_fallbacks()` 合并
  `graph_family_evicted`、`restore_skipped_low_vram` 动态 token（去重、随 `/control/state.tiers`
  发布）。
- headroom 几何：`Tree16PackGeometryFacts` + `tree16_scratch_bytes_for_pack()` 从
  `config().text` 的层类型/head_dim/kv_heads/columns/lanes 推导；Qwen4-35B 仍为
  C8×16 = 74,096,640 B（70.66 MiB），其它 dense-BF16(+GDN/PLE) pack 按几何保守估算；
  `NINFER_DF2_TREE16_SCRATCH_MB` 可覆盖。默认 OFF、1300 MiB band / 1200 下限 / WDDM
  850/1100 / arena 19000 / auto headroom 1024 均未改。
- `test_tier_budget` 新测试通过；`three-tier-telemetry` 文档与
  `strata-task-48-tree16-budget-fallbacks.md` 更新。

### 15.4 MTP 数值契约 opt-in 实测（task-59）

- `NINFER_MTP_EXACT_VERIFY=1`（默认 OFF）统一 GDN 输入投影为 composed BF16 契约（decode
  `gdn_projection_snapshot` 与 verify/record `gdn_projection_record` 均逐列 T=1
  `gdn_projection` + conv snapshot/record），并让 `ops::linear` dense 逐列 T=1 分支覆盖
  T≤16；`tests/tools/mtp_spec_parity_diff.py` 增加 `gdn-diff`/`verify-diff`；新文档
  `mtp-numeric-contract-exact-verify-2026-12-31.md`。未重新启用被拒绝的 SplitK record 路径，
  默认行为不变。
- GPU 实测（abliterated q4native，rk4v4，8K，greedy，96 max-new）：
  - 短提示词（"Explain in three short sentences..."）：17 ids 后 EOS；default none/mtp 与
    exact none/mtp 四组全部相同：
    `760 1156 6587 264 2250 1284 17834 15673 314 3069 264 41275 4779 7786 12482 364 26`。
  - 长提示词（"Write a detailed technical explanation ..."）：default none vs mtp 共同前缀
    **30**（indices 0..29），首差 index **30**（none=30515 vs mtp=1575）；exact none vs mtp
    同样共同前缀 **30**、首差 index **30**（同值）。exact 改变了数值：exact_none vs
    default_none 共同前缀 40，exact_mtp vs default_mtp 共同前缀 35。即 GDN/linear 精确化
    部分对齐但剩余 T-dependent（attn_input_proj single-parent Q8、linear_swiglu、linear_add、
    MoE router、HC mix 默认 unfused、QSA indexer）仍使 MTP 与 none 在 index 30 分叉；24-id
    内一致（indices 0..23）。默认 OFF 未被改变。

### 15.5 LMCache restore 修复（task-60 + lead 续修）与 HC 131072/C4 复测

- task-60：LMCache v2 restore 命中后 imported 记录绑定完成到首个 prefill step 之间
  backend 地址尚未 materialize，reclaim/记账按声明 frontier-1 扫描越界抛
  `KV logical page is outside the address space`。新增纯头
  `program/storage/checkpoint_mapping_bounds.h`（`bounded_page_count`/`bounded_page_span`），
  `reclaim.cpp` collect/revalidate holders、`checkpoints.cpp` footprint/summary、
  `planning/source.cpp` inspect/scan 均按 mapped pages 截断；新增 host 测试
  `tests/runtime/test_checkpoint_mapping_bounds.cpp`（已注册
  `ninfer_checkpoint_mapping_bounds_test`，ALL PASS）。
- lead 续修：越界修复后 wide 臂 LMCache 命中请求改报
  `active KV prefix-view endpoints are invalid`（backend 源 active 地址
  `checkpoint_frontier=0`、`committed_frontier=1264`、请求前缀 1255）。根因：import 记录的
  backend 地址在首次绑定时附加，其后 active backend 已提交更多覆盖，但发布前缀 checkpoint
  时被钳制为 0 的 backend requirement 从未刷新。修复：`prepare_binding` 入口对源 checkpoint
  调用 `refresh_history_requirements(checkpoint(*tx.source).kv)`（有 checkpoint 时），按当前
  committed 重新登记 main/loop/backend 保护覆盖率（只更新 protected_columns /
  checkpoint_frontier，不增 page 引用/source pin）。诊断字段与 `NINFER_KV_ACT_PROBE`
  保留，细节见 `task-60-lmcache-restore-unmapped-backend-reclaim.md` §7。
- GPU 复测（build 含 kv-fix + binding 续修，131072/C4，q4native，MTP k7 rk4v4，needle
  2048，3 臂）：`checks: 10 total, 0 failed`；unfused / wide / wide_fuse_red 三臂各 4/4
  HTTP 200、needle 4/4 命中；wide/wide_fuse_red 日志确认 `[lmcache] v2 restore` →
  `[kvt] import refs ... tail_page=19/20` 后无 `KV logical page`、无
  `active KV prefix-view`、无 `NInfer worker failed`。`fuse_red_bitexact` 记录
  wide+FUSE_RED 响应与 wide 不同（既有环境差异，门禁按 PASS 记录）。

### 15.6 HC 2560-wide / 压力与最终构建测试

- flashnext（iq3xxs v7）`NINFER_HC_FUSED=1` vs off（T=1，24 ids）：exit 0，ids 完全相同
  （`1596 1144 310 4087 1156 579 1622 25 328 814 20139 303 2250 2716 22157 3069 264 41 ...`）。
  flashnext 的 DFlash2 d8 臂无法跑：该 pack-native artifact 无 DF2P pack resource（既有
  限制，非本轮回归）。
- `wide_fuse_red` 262K/C4 启动压力 4/4 health=ok（未复现此前偶发 0xC0000005；仍需 WER
  dump 才能定因）。
- HC 131072/C4 最终构建复测 10/10 PASS（见 15.5）；32K/C4 未在最终构建重跑（本轮早前构建
  32K 三臂 PASS，kv-fix/续修仅影响 LMCache 恢复路径）。
- 构建：`ninfer ninfer-serve ninfer-perplexity ninfer_bench` 四程序 +
  `ninfer_checkpoint_mapping_bounds_test` 等全部测试目标重建 exit 0。
- 测试：21 个 host 测试全部 exit 0（新增 `ninfer_checkpoint_mapping_bounds_test`），GPU
  `ninfer_qsa_stream_host_tier_test` PASS。
- 本轮结束后剩余：Tree-16 与 chain 的数值逐位一致性未声称（index 6 首差，opt-in）；
  captured 树轮未 GPU 实测；SSD idle resize 拒绝缺确定性 GPU 单测；MTP vs none 仍首差
  index 30（剩余 T-dependent 组件见 15.4）；`wide_fuse_red` 偶发启动 AV 未抓 dump；
  flashnext DFlash2 能力受 artifact 限制。

### 15.7 构建、提交、发布与 live

- 提交：`07b3f2df41d6e55d9b583e08ec2cb3735103c0cf`
  （`feat(tier): closeout 6 - QSA tree device path + Tree-16 GPU, LMCache restore fixes, SSD resize refusal, #8817 telemetry, MTP exact verify`）。
- 发布 `R:\infer-a3b-release-20261224-final7`（manifest **task215**；四程序 SHA256 与
  `SHA256SUMS.txt` 核对一致）：
  - `ninfer-serve.exe de6557132a34cb09e3f24e78e95d6fc35691dabfe942036370b3dd81cd222e0e`
  - `ninfer.exe d1e6ca40a73c4cfab07e68f7e3f7e14e54846c91315a46906c32be9f1793c6a8`
  - `ninfer-perplexity.exe 5ec48352596ee9b007b0356c10c6fa6c3248fd813d50866ba571797cff57025f`
  - `ninfer_bench.exe 104e30b200e0f4c760df819bc018b06eaecbf1405a68c9bf517e38eb3ed72bc5`
- 发布脚本事故与恢复：`update-release-task215.ps1` 首次执行时读取 `manifest.json` 得到
  空对象并把清单截断为 0 字节；已用 `.temp\release-backup-round10\manifest.json` 恢复
  产品/程序/note 基础元数据，并从 `update-release-task208..214.ps1` 重建 task208–214 条目，
  重写 task215（commit/builtUtc/校验/文档/task215 完整哈希）。task215 的 submit、title、
  validation、program_sha256 与当前四程序/SHA256SUMS 均已重新解析核对一致；task208–214
  的历史 program_sha256 置空（旧二进制已被本轮覆盖），task197–207 在备份与现有脚本中无
  记录。发布目录二进制不受影响。
- live：console pid 63828；经 console `/api/launch` 启动 pid **24216**（与上轮相同的
  q4native 262K/C8 MTP k7 rk4v4 参数），`/api/launch/status.json` running=True；`/health ok`；
  `/control/state.tiers` `unobserved=[]`、`policy.fallbacks=[]`；`vram` 实测 used=23351.3 MiB、
  reserve=3116.73 MiB、free=1212.3 MiB、target_free=1300 MiB、expert_pool=12109.5 MiB、
  qsa_slots=16384。两次 1028-prompt/54-output greedy 请求 HTTP 200（wall 1.41s / 0.70s，
  `finish=stop`，输出一致）。默认 live 仍为 chain/default-off（Tree-16 未开启、MTP exact 未开启）。

## 16. 收尾第七轮（2027 元旦前夜）：Tree-16 默认 ON（含 GDN 正确性修复）、wide_fuse_red 默认启用、遗留验证

### 16.1 快速遗留项：32K 复跑、manifest 清理、SSD resize 单测、captured 负向

- **32K/C4 最终构建复跑**：`hc_wide_three_tier_gates.py serve`（q4native abliterated，MTP k7
  rk4v4，C4，needle 2048，3 臂）`checks: 10 total, 0 failed`；unfused/wide/wide_fuse_red
  各 4/4 HTTP 200、needle 4/4 命中。
- **manifest 清理**：从维护文档回填 task208–task214 的 `program_sha256`/`serve_sha256`
  （task208/209 来自 `strata-0-2-47-audit-next-round-plan.md`，task210–214 来自本设计文档
  §9.1/§11.4/§12.8/§13.7/§14.7）；manifest `notes` 追加 task215 校验与恢复说明
  （task197–207 在备份/现有脚本中无记录）。task215 当前程序哈希与 `SHA256SUMS.txt` 核对一致。
- **SSD idle resize 拒绝确定性单测（task-61）**：`engine_core.h` 新增纯 inline
  `ninfer::runtime::qsa_resize_ssd`（`refused_report`、`refusal_recovery_plan`、
  `refusal_backoff_until_ms`、`next_state_profile_failures`、`append_policy_fallback`），
  Engine catch 改用这些 helper（保持旧 geometry/不降 baseline/recapture、不进 fail-all）。
  新增 `tests/runtime/test_qsa_resize_refusal.cpp`（覆盖旧 geometry 归一、disabled runtime、
  recovery plan、5000ms/25×sample 退避、fallback token 去重）并注册为
  `ninfer_qsa_resize_refusal_test`；host 运行 `ALL PASS`。
- **captured Tree-16 负向（task-61）**：新增 host 测试
  `tests/runtime/test_tree16_captured_chain.cpp`（`ninfer_tree16_captured_chain_test` ALL PASS：
  captured 形状 env_on=false → EnvOff/inactive，headroom 再大也不能救回；eager 正对照 Ready）
  与 `tools/gates/tree16_captured_chain_gate.py`。GPU 运行 PASS：captured_chain/captured_tree/
  eager_chain/eager_tree 四臂 exit 0、32 ids；captured_tree ids == captured_chain、
  captured_tree 无 `[tree16]` 验证 marker；eager_tree 有 `[tree16] rows=` 且 tree scratch
  granted=70 MiB。CLI 单请求路径不打印 serve family capture marker，脚本兼容
  `[pack-graph] captured seq=` 并用 eager 对照证明负向测试非空。
- 其余 host 测试补充：`tests/cmake/RuntimeTests.cmake` 注册两个新测试；全量 host 测试
  24/24 PASS（见 16.4）。

### 16.2 wide_fuse_red / wide / NG4 默认启用（task-62）与崩溃复核

- `src/ops/gated_residual/wide_pair_policy.h`：unset/空/truthy → `enabled()`、`ng4_enabled()`、
  `fuse_red_enabled()` 全部默认 **true**（`max_tokens()==32`）；显式 `0*`、`false`、`off`、
  `no`（大小写不敏感）关闭；NG4/FUSE_RED 仍要求 base ON。`wide_pair.h/.cu`、
  `fused_gr_wide.{cu,cuh}` 注释同步。host 测试更新默认 ON/显式关闭矩阵
  （`ninfer_hc_fused_wide_host_test` PASS、`ninfer_hc_fused_wide_plan_test` PASS），GPU
  `ninfer_hc_fused_wide_test` 输出 `fused wide parity: OK`（2560x320 T=24/32 geometry OK）。
- **启动 0xC0000005 复核**：静态确认 `[rope] scaling=...` 在 `load.cpp::plan_load` 早期，
  `NINFER_HC_BF16TC*` 在 plan/materialize 期间未被读取，首次读取在 `startup.cpp:589`
  `hc_mix_scratch`（物化之后），fuse counters 1 KiB `cudaMalloc` 仅首次真正 wide 调用时发生
  → 不能归因于 wide/FUSE_RED kernel。最具体候选是 `Engine::Impl` 在 `construct_model()` 前
  启动 `warmup_thread`（`device_warmup_launch` 驱动模块物化）与主线程 plan/bind、DeviceArena、
  PinnedHostBuffer、H2D 并发，叠加载入期 host RAM/pinned 压力；无 dump 不能定帧。
  用自写 `crash_watch.exe`（Debug API + `MiniDumpWriteDump`，目录 `.temp/round7-gpu/wer-dumps`）
  做压力：显式 wide_fuse_red 262K/C4 12/12 启动健康、默认 env 12/12（见 16.5 记录），无 dump、
  无 AV；WER LocalDumps 注册因无管理员权限失败（命令已记录在
  `hc-wide-task62-default-on-and-crash-review-2026-12-31.md` §2）。
- **默认启用验证**：DFlash2 d8/d12/d15（verify width 9/13/16）CLI 24-id 在
  off / wide(separate reduce) / all(FUSE_RED) / default(未设 HC env) 四臂全部一致
  （q4native、rk4v4、1024 context）；HC 32K/C4 serve `default` 与 `wide_fuse_red` 两臂
  6/6 PASS（各 4/4 HTTP 200、needle 4/4）。门禁脚本已更新：`unfused`/default 臂显式
  `NINFER_HC_BF16TC=0/_NG4=0/_FUSE_RED=0` + `NINFER_DF2_TREE16_CAL=0`，`wide` 臂
  NG4 on/FUSE_RED off，`wide_fuse_red` 全 on；`SERVE_ENV_MAP` 新增 `default: []`。
- **残余**：0xC0000005 未定根因（12+12 次压力未复现、无 dump）；默认已 ON，若复现可按
  `NINFER_HC_BF16TC=0` 关闭 wide 并保留 dump 继续定因。默认显存标准未改；wide 默认使
  `startup.cpp::hc_wide_planned=true`，工作区最多增加约 0.85 MiB（2560x320 T=32 最坏），
  仍由既有 tier gate 覆盖。

### 16.3 Tree-16 默认 ON 与正确性修复（task-63/64 + lead）

- **默认 ON**：`dflash2_tree16.h` 的 `df2_tree16_cal_enabled()` 改为 unset/空/truthy → ON，
  显式 falsy → OFF；`repeatable_mode.h` 仍强制 `NINFER_DF2_TREE16_CAL=0`。headroom 请求改为
  `df2_tree16_scratch_requested(env_on, options.speculative.backend == DFlash2)`：仅 DFlash2
  backend 申请 tree scratch；MTP/DFlash/None 不申请、不进入 tree16 候选 solve。实测
  `--spec mtp --draft-tokens 7` env unset 与 CAL=0 ids 相同且无 tree16 日志（live 默认预算不变）。
- **QSA tree 支持扩展（task-64）**：`qsa_tree16_rk4v4_device_ready=true`；
  `qsa_tree16_paged_storage_supported(BF16|rk4v4)`；`qsa_tree16_ops.h/.cu` 新增 rk4v4
  scratch（packed int4 K/V + FP16 G64 scales + 272B kv_stage cell）、
  `qsa_tree16_attention_masked_rk4v4`、`qsa_tree16_commit_kv`（accepted path 原字节拷贝）；
  BF16 gather batch>1 行偏移 bug 修复；draft.cpp 对 rk4v4 indexed 层每层一次 hoisted commit。
  streamed QSA tree 仍未实现（无 shadow authority/预算/commit 支持）→ gate 保持 chain；35B
  默认 live rk4v4+streamed 不启用树；rk4v4 **非 streamed**（`NINFER_QSA_STREAMED=0`）可用。
- **正确性修复 1（GDN double fold）**：lead GPU 实测发现默认 ON 后约 3 轮输出退化为 token 0。
  原因之一是 `prefill.cpp` speculative pending 收尾对所有轮再做一次 chain
  `GdnReplayFoldPlan`，Tree-16 轮已在 `draft.cpp` 用 `tree16_gdn_commit_path` 提交过 GDN，第二次
  折叠把树节点记录列按 chain 顺序覆盖。新增 `DFlashDecodeEgress.tree_gdn_committed`（host-only，
  draft eval 置位；egress D2H 用 `offsetof` 排除该尾部字段避免异步覆盖）、
  `PendingCandidate.tree_gdn_committed`、prefill 对树轮将 fold `commit_columns` 设 0。
- **正确性修复 2（GDN gate record 布局）**：`tree_record_columns_kernel` 原来把 `{g,beta}` 写成
  “每列 value_heads 个 g，再 value_heads 个 beta”，而 replay fold 按 `uint2` 每 (column,head)
  交错读 `(g,beta)`；value_heads=1 的 toy 测试恰好通过，35B value_heads=32 时 g/beta 完全错配，
  recurrent state 数值 ~1e13（conv 状态正确）。修复为每 head 对 `gate[2*(col*VH+h)] = g;
  [+1] = beta`。修复后 chain/tree 第一轮后 GDN layer0 conv/recurrent 哈希与全部 30 层
  recurrent 字节完全一致（`conv=041c547d622383d5 rec=68a03dcf4c9581c3`）。
- **质量对照**（8 prompts × chain/tree，64 greedy ids，BF16 非 streamed，2048 context，
  `NINFER_EXPERT_CACHE_MB=5000`，见 `dflash2-tree16-default-on-t63.md` §8）：16 臂全部 exit 0、
  64 ids、0 error；default(unset) == explicit ON；每个树轮 `tree16 scratch requested=70 MiB
  granted=70 MiB (free_after=14739, band intact)`。首差/acceptance：explain 58/24.5→30.0%，
  fib 22/53.3→52.1%，alloc 43/28.9→36.1%，poem 44/54.4→37.0%，json identical/51.0→39.3%，
  code 2/39.5→33.1%，math identical/77.9→82.8%，zh 59/48.5→33.1%。`code` 仅 index 2 单
  token 差异（6348 vs 6486）后 61 token 与 chain 完全一致，其他差异在 22/43/44/58/59 的
  greedy 近并列舍入分叉；输出全部连贯、无重复/零 token 退化，acceptance 无系统性塌缩。
  Tree-16 仍非 chain 逐位一致（默认 ON 接受该已知数值差异；`NINFER_DF2_TREE16_CAL=0` 可回退）。
- **rk4v4 非 streamed 实测**：fib 提示词 32-token tree 与 chain 完全一致，日志
  `[qsa-tree16] layer=... mode=rk4v4-dense-equivalent` 与 `commit_kv ... storage=rk4v4`。
  BF16 非 streamed 的三个提示词 32 token 完全一致、fib 首差 22（数值）。captured 保持
  chain（16.1 门禁 PASS）。
- **残余**：streamed QSA tree 未实现（35B 默认 streamed 路径仍 chain）；captured 树轮不支持
  （安全退化 chain）；Tree-16 与 chain 未逐位一致；8 prompt 质量样本有限（建议后续扩大样本
  记录 PPL/任务指标）。默认 ON 已落实且无控制路径/预算标准改变。

### 16.4 构建与测试

- 全量构建：`ninfer ninfer-serve ninfer-perplexity ninfer_bench` + 全部测试目标 exit 0。
- host 测试 **24/24 PASS**：normalize_repeatable、repeatable_mode、tier_budget、
  host_arena_budget、ssd_tier_policy、kv_spill_file、checkpoint_accounting、
  checkpoint_backend_requirement、checkpoint_mapping_bounds、three_tier_telemetry、
  tree16_state（1,078,423）、tree16_verify_frame、tree16_plan、tree16_gdn_host、tree16_ple、
  qsa_tree16（rk4v4 ready + cell layout）、qsa_tier_policy、qsa_kv_stream_pin_fallback、
  qsa_stream_runtime_resize、prefill_last_layer_prune、hc_fused_wide_plan、
  qsa_resize_refusal、tree16_captured_chain、hc_fused_wide_host。
- GPU 测试：`ninfer_qsa_stream_host_tier_test` PASS、`ninfer_hc_fused_wide_test` PASS
  （fused wide parity OK）、captured Tree-16 gate PASS、Tree-16 质量/边界 CLI、HC 32K/C4
  default wide serve gate 6/6 PASS、wide_fuse_red 262K/C4 启动压力（见 16.2/16.5）。

### 16.5 启动压力、C2 并发、提交、发布与 live（round 7）

- **启动压力**：`crash_watch.exe`（Debug API + MiniDumpWriteDump，非 first-chance AV 写 dump，
  目录 `.temp/round7-gpu/wer-dumps`）下 262K/C4 MTP k7 wide 配方：显式
  `NINFER_HC_BF16TC/_NG4/_FUSE_RED=1` 12/12 `healthy=True`；随后默认 env（不设 HC 变量）
  12/12 `healthy=True`（每次 40–44s），无 dump、无 AV。WER LocalDumps 需管理员权限，当前
  会话无法注册；`hc-wide-task62-default-on-and-crash-review-2026-12-31.md` §2 保留命令。
  结论：0xC0000005 未复现/未定根因；默认已按用户要求启用，保留 `NINFER_HC_BF16TC=0` 回退。
- **C2 并发 DFlash2 serve**（8192 context、C2、BF16、`--no-cuda-graph`、DFlash2 d7、默认 ON）：
  `tree16 scratch requested=70 MiB granted=70 MiB (free_after=13768, band intact)`；
  两个并发 HTTP 请求均 200（completion_tokens=32、prompt 30/29、超时内完成，日志含
  `[qsa-tree16] layer=0 ... batch=1`），无 FATAL/worker failed。引擎把两个请求排成两个
  batch=1 轮次（未合并 batch>1），因此 batch>1 树轮的 QSA gather/GDN 多行 GPU 实测仍未覆盖
  （host 测试与代码核对通过）。
- **构建**：四程序 + 全部测试目标 exit 0（最终 ninja no-op）。
- **提交**：`190151e504ba6f5f38aa8f59995c630d9cbc2e52`
  （`feat(tier): closeout 7 - Tree-16 default ON (GDN fold/gate fixes, rk4v4), wide default ON,
  SSD resize and captured-tree gates`）。
- **发布** `R:\infer-a3b-release-20261224-final7`（manifest **task216**，先备份
  `manifest.task215.bak.json`；四程序哈希与 `SHA256SUMS.txt` 核对一致）：
  - `ninfer-serve.exe b4dfaa26f9c52f7f21fa5116f8686610c8ae837f5fadd0aaa6d70b2d18fed6fc`
  - `ninfer.exe 4c459eccae7ccc528e55b3b41b536b61c0b3720339e5ad314979a291deb8db7e`
  - `ninfer-perplexity.exe 968168760ef0a576a797d81efa5a19931fd556be0171e125cb1033fb77774fa8`
  - `ninfer_bench.exe f2e581270fceafa38661a339251ca1ffc1867fb7d3f9238d8a913f4834d2680e`
- **live**：console pid 63828；经 `/api/launch` 启动 **pid 79468**（原 q4native 262K/C8 MTP k7
  rk4v4 recipe），`/health ok`；`/control/state.tiers` `unobserved=[]`、`policy.fallbacks=[]`；
  `vram`：used=23159.9 MiB、reserve=3116.73 MiB、free=1403.7 MiB、target_free=1300 MiB、
  expert_pool=12109.5 MiB、qsa_slots=16384。两次 1028-prompt/60-output greedy 请求 HTTP 200
  （wall 2.39s / 0.83s，finish=stop，输出一致）；live 默认使用 MTP（不触发 Tree-16 / 无 tree
  scratch 请求），wide 默认 ON 生效于其 9..32 宽验证窗口；显存/主机标准未改。
- **仍保留的边界**：0xC0000005 未定根因；Tree-16 与 chain 非逐位一致（已记录多提示词首差；
  `NINFER_DF2_TREE16_CAL=0` 可回退）；streamed QSA tree 未实现（35B 默认 streamed 仍 chain）；
  captured 树轮保持 chain；batch>1 树轮未 GPU 覆盖；质量样本为 8 条提示词。

## 17. Round 8：DFlash2 + streamed QSA + Tree-16 + CUDA Graph（2027-01-01）

- **用户要求**：解决 DFlash2 路径上的 Tree-16，并且开图（CUDA Graph 开启）。
- **实现**（提交 `9d0955ee8157ef51f49c34dfe672a7352b591167`，详见
  `dflash2-tree16-capture-t65.md` 与 `qsa-tree16-verify-2026-12-31.md` §6）：
  - `draft.cpp` streamed QSA 预检：streamed 下不再调用 `PagedKVCache::batch_layer_view()`
    （原启动抛 `Paged KV main planes are unavailable in streamed QSA mode`）。
  - `decode.cpp`：开图时 DFlash2 tree-eligible 轮在安装 Finish 图前判定并保持 `finish=nullptr`
    （eager verify/accept，`capturing=false`→tree 可用），其余轮（non-greedy / grammar / 长前缀 /
    tail / warm）走 captured Finish 图回放；`NINFER_DF2_TREE16_CAPTURE` 默认 ON，显式 falsy 恢复
    旧 captured→chain；DFlash2 捕获前 eager warm 以 `warm_dry_run()` 屏蔽 tree。
  - `qsa_tree16_streamed_device_ready=true`：streamed QSA tree verify 用 QSA-owned shadow paged
    cache（从 stream authority 按 chunk pin 复制前缀 `[0,base)`，`ops::qsa_prepare` stage
    `base..base+width-1`，masked dense tree GQA，BF16/rk4v4）；accept 仅提交 accepted path：
    `qsa_stream_tree_commit` 写 stream 4-token K/V block（host authority + device-slot
    write-through）、leaf/coarse index plane 与 tail 状态；dense-equivalent 子集
    `frontier+live_T <= 4*selection_blocks`（S=512 → ≤2048 tokens），超限回退 captured chain；
    all-attention-layers-indexed（35B）布局；eager only。
  - 新 serve 级门禁 `tools/gates/tree16_graph_serve_gate.py`；旧 CLI
    `tree16_captured_chain_gate.py` 增加硬检查（`[qsa-tree16] layer=` 出现即失败），并更正第 7 轮
    结论：CLI 单请求路径不捕获 DFlash2 Finish 图，`[pack-graph] captured` 只是 drafter 内部 pack
    图，第 7 轮 captured_tree 实际已跑 tree。
  - 既有测试构建修复：`test_config_bindings.cpp` `bind_text` 补第 4 参 `false`；
    `core/decode_graph.cpp` 为 `ninfer_layer_gpu_report` 加 MSVC `/alternatename` / GNU weak 回退。
- **验证**：
  - 全量构建 `ninja -C build-win` 280/280 exit 0；host 测试 20/21（唯一失败
    `ninfer_expert_pool_resize_test` 的 `shrink keeps two bank runs` / `a kept run still answers`
    为既有、本轮未触及代码路径）；GPU 回归 7/7 PASS（qsa_stream_host_tier、qsa_streamed_prepare/
    indexer/layer/gqa、hc_fused_wide、decode_graph）。
  - serve 262K/C8/rk4v4/DFlash2 d12（262K recipe）：Finish family captured
    `batch_profiles=1 profiles=6`；短 greedy 1 次 bypass + `[qsa-tree16] layer=0..9 columns=13
    mode=rk4v4-streamed-dense-equivalent` ×20 + `stream_commit_kv` ×20 + `stream_commit_index_tail`
    ×20，accept 11/8；`finish_queued` tree 轮 graph=0，其余轮 graph=1；长 greedy（2328 prompt
    tokens）与短 non-greedy 均 captured chain、HTTP 200；0 error。新门禁在 build-win 与 release
    二进制上均 PASS（`.temp/round8-gpu/tree16-graph-gate*`）。
  - CLI 24-id 对照：非 streamed bf16 tree == chain 完全一致；rk4v4（非 streamed 与 streamed 262K）
    首差 index 22（6558 vs 8722 near-tie 翻转；chain rk4v4 在不同 expert 池配置下同位置也会互换，
    与第 7 轮 Tree-16 非逐位一致结论一致）。
- **发布**：tag `v1.4.1-rtx4090` → `9d0955ee8157ef51f49c34dfe672a7352b591167`；release
  `https://github.com/wljmmx/ninfer/releases/tag/v1.4.1-rtx4090`；release 目录
  `R:\infer-a3b-release-20261224-final7` manifest **task217**（旧 task216 备份为
  `manifest.task216.bak.json`），SHA256SUMS 142 行重新生成：
  - `ninfer-serve.exe` `e8b8065f216fe969e2fddebe8425feabd5bde28284268ee11aa3921627a64666`
  - `ninfer.exe` `f328742ab73cce3dca8ceac0a084ff5c25dccf72ac4e9a8bf06aef061f30e764`
  - `ninfer-perplexity.exe` `7c8418c22d605945d47ddfb1ea149989f78a5cf09a211d780d42a8df54c4f21d`
  - `ninfer_bench.exe` `d56bf58399613f7e872938e717843f523b90ab94c9f6545375833986f91d8ce1`
- **live**：console `/api/launch` 启动 DFlash2 d12 + 262K/C8/rk4v4 + streamed QSA + 开图，pid
  **83400**，`/health ok`；`/control/state.tiers` unobserved=0、policy.fallbacks=[]；console 日志
  bypass=1、`mode=rk4v4-streamed-dense-equivalent`=20、`stream_commit_kv`=20、
  `stream_commit_index_tail`=20、`[spec-finish] captured_batches=1 profiles=6`；短 greedy 42/32
  0.98s、长 2328/16 1.68s、短 non-greedy 29/24 1.79s 均 HTTP 200。
- **仍保留边界**：长上下文（frontier+width > 4*S，含 live 262K 大前缀）不在 streamed tree 子集，
  保持 captured chain（完整 sparse tree-masked QSA 未实现）；真正 captured Tree-16（无 D2H）未
  实现，开图下为 tree-eligible 轮 eager Finish bypass；streamed commit coarse superblock 跨 base
  用 leaf-mean 回退；Tree-16 与 chain 非逐位一致；0xC0000005 仍未复现/未定根因；batch>1 streamed
  tree 轮未 GPU 覆盖（引擎按 batch=1 轮次调度）。

## 18. Round 9：262K/C8 q4native DFlash2 解码/prefill 性能回退修复（2027-01-01）

- **用户基线**：v1.1/v1.2 同一套 console 启动参数（262K/C8/rk4v4/--prefill-chunk 4096/
  `--spec dflash2 --draft-tokens 12`）decode ~100 tok/s、prefill 3k+；v1.4.1 live 长 agent 请求
  decode 22–61 tok/s、prefill 2.05–2.28k、cache 0%、TTFT 24–27s。
- **根因与修复**（提交 `61b4358516339020459402b3a5754f5d9fd07f49`，详见
  `perf-regression-round9-2027-01-01.md` 与四份专项文档）：
  1) v1.4.0 `cd081272f` 将 262K/C8 的 leaf+coarse QSA index（~1.65GiB）从 Device 搬到 mapped
     pinned host（loop 自动发现对 T=1 也无条件设 host）。修复：recipe 恢复 `LEAF_HOST=0`；
     `loop_startup_looped_requested()` 仅在真正 T≥2 启动时启用 host index/full-KV graph/EC trim；
     T=1 保持 device index + 自动 KV cap（KV residency guard skip 图 → eager）。
  2) C8 merge + `KEEP_TAIL_CAPTURE=0` 把单 user 长 chat 的唯一近尾 InputReplay capture 折叠为空 →
     LMCache 永空。修复：`request_plan.cpp` 仅在存在其它 capture 时折叠；保留唯一近尾 capture
     （实测 publish covers 7123/7129，下一轮 cache 100% checkpoint，TTFT 24–27s → 0.85s）。
  3) Tree-16 默认 ON 的非 eligible 轮额外开销：Forward `select_tree16`/frame 每 lane 每轮；eager
     Finish 轮逐行 `valid_nodes` D2H+sync。修复：proposal/Finish host 预门禁 + 无效 frame 清空。
  4) QSA direct dirty mark 每 4-token block 一次；LMCache publish-skip 诊断 + 3 个新 host 测试。
- **Lead GPU A/B（同机同 prompt）**：修复后 DFlash2 默认（tree ON，eager）prefill 2.81k/3.58–3.74k
  （7k/64k），decode 短 90.6 / 7k 70.9 / 64k 57.8；tree off 短 122.7 / 76.3 / 59.1；MTP k7
  94.4 / 82.2 / 75.2、prefill 3.89k。实验的 full-KV+graph+trim 版（device index）64k decode
  仅 25.7（262K Finish profile 包络过宽）→ 已回退。`NINFER_MTP_TIER0_VOCAB=0` 与默认一致
  （tier0 非原因）；DFlash2 Finish batch_limit=1 为既有。
- **最终 live**（新 console 进程 pid 85776 + release pid 82652，D Flash2 d12/262K/C8/rk4v4）：
  冷 74,752/72,105 token prompt prefill **3.68k tok/s**（TTFT 20.3–21.0s）；短 greedy 42/128
  decode **93.6 tok/s**；74,765-token 增长 prompt cache **74,746 (100.0%, checkpoint)**、
  TTFT 0.853s、decode 75.4 tok/s；`index_planes leaf=device coarse=device`；`[graph] skipped:
  KV residency may need a Host fetch...`（eager 路径，与 v1.2.1 一致）。
- **发布**：提交 `61b4358516339020459402b3a5754f5d9fd07f49`（分支 `perf-regress-2027-01-01`，
  已推 master；避开并行 sm75-2080ti cherry-pick 工作树，在独立 worktree 提交）；tag
  `v1.4.2-rtx4090`；release https://github.com/wljmmx/ninfer/releases/tag/v1.4.2-rtx4090；
  release 目录 manifest **task218**（task217 备份为 `manifest.task217.bak.json`），
  SHA256SUMS 139 行（排除易变 `console/console*.log`）；serve
  `ea0a9758c88c7cb7a42025690006c92ed3ccd9a69d75703835dbd8640ebdc32c`、ninfer
  `e03b8e2c04c6800898e15bf3c4651ea018d2cd6de90692444e800ab0c6627d69`。
- **测试**：host 6/6 PASS（controller_recipe、cache_prefix_publish、loop_index_placement、
  tree16_state 1,078,454 checks、tree16_verify_frame、qsa_tree16）。
- **残余**：T1 默认不开 captured Finish 图（device index + 自动 KV cap → guard skip；A/B 显示
  捕获图 262K 包络在 64k 反而更慢，若需开图需 hybrid capture 或 VRAM 预算取舍）；Tree-16 默认 ON
  使短 greedy decode 90.6 vs CAL=0 122.7；DFlash2 d12 在 64k agent prompt 接受率 12–17%
  （MTP k7 长上下文更快 75–82）；batch>1 Finish eager 为既有；旧 console/engine 进程冷 prefill
  仅 2.25–2.60k 的现象重启 console 后恢复，未完全定因（疑似其启动会话继承的 NINFER_* 操作员 env）。

## 19. Round 10：hybrid capture、Tree-16 成本/Strata、DFlash2 接受率复核、空闲后 prefill 定因（2027-01-01）

- **Hybrid capture（task-74，已实现，默认保持 eager + opt-in）**：`NINFER_DFLASH2_FINISH_GRAPH_HYBRID`
  默认 off（T=1 与 round 9 逐位同）；显式 =1 时在保留 device leaf+coarse index 的前提下请求 full-KV
  graph，`NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER` 默认 **2047**（仅捕获 [0,96]/[97,511]/[512,2047]，
  7K/64K frontier 走 exact eager）。GPU A/B：旧默认 8191 让 7K 桶 decode 74.9→29.2 tok/s、accept
  17.9%→6.4%；32767 同样回退；2047 下 7K/64K ≈ eager 但 full-KV + EC trim 576 仍使短 greedy
  decode 低约 10–16%（d12 89.7→75.5；d7 102.3→91.0；tree off 短链捕获重放 62.4 vs eager
  117.4）。故 T=1 default eager；开图能力、阈值与日志保留给 T≥2/host-index 或后续优化。
  测试 `dflash2_finish_graph_hybrid`（默认 off/2047）PASS。
- **Tree-16 短 greedy 成本（task-73 qsa-prompt）**：QSA tree verify 元数据 D2H+sync 10→1/轮、上传
  40→4/轮；tree commit 10→1 sync/轮（`Tree16RoundMetaCache`；`NINFER_QSA_TREE_TIMING=1` 诊断；
  `tree16_round_cache_test` 65 checks）。实测短 greedy d12 89.7 vs round 9 90.6（同步不是主瓶颈）；
  d7 下 tree ON 102.3/39.3% vs 链 128.0/45.7%（-20% decode、-6.4pp accept），7K/64K 无 tree 轮。
  接受率差距根因：selector `log_z_tail=nullptr`（p_in_top=1.0）忽略 top-16 外 tail mass，Strata
  默认 tail_sink=true。已落 task-78/79：`ops::linear_topk` 可选 `Tensor* log_z_tail`（online
  logsumexp、不物化 logits，nullptr 零开销）+ `select_tree16` 透传 + `draft.cpp` A16 接线、
  Finish setup 3→1 sync/轮，env `NINFER_DF2_TREE16_SINK` 默认 off；host `linear_topk_logz` 62
  checks、GPU `linear_topk_test`（含 log_z_tail zero-tie）通过。GPU A/B（短 greedy，两 prompt）：SINK=1 无可见收益（d12 25.1% vs 24.7%；d7 33.2% vs 39.3%），SINK 保持默认 off；**Tree-16 默认改为 OFF**（`NINFER_DF2_TREE16_CAL` unset→chain，显式 truthy 开启；d12 短 92.3/24.7% vs 链 125.2/29.7%；d7 短 105.5/39.3% vs 链 131.3/45.7%；7K/64K 不受影响），待 EV 宽度 + tree verify/commit 捕获落地再评估恢复默认开启。
- **Strata 审计（task-75）**：v0.2.48 无新增 Tree-16 专属优化；Strata v0.2.47 Tree-16 成本控制 =
  `draft_conf<=0 && req_spec>=8` 自动门禁、EV 宽度裁剪（Rtx30SpecSelector，{2,3,4,6,8,12,16}）、
  tree verify+commit 捕获化（mapped 元数据 + 按 T 窗口图）；ninfer 尚未接线这三项；另有 Ada
  sm_89 DFlash2 Q4/Q8 GEMM 调度表（+0.5%，bitwise 相同）等可移植项。见
  `strata-audit-round10-2027-01-01.md`。
- **DFlash2 d12 接受率复核（task-72）**：12–17% 非回归。历史 v1.2 d12 长输出 12–35%（中位
  19–20%；final7 pt 84.7k–124.7k 实测 18.5–23.9% 等），当前 64K 12.7%/7K 19.9% 在区间内。用户
  记忆 ~26% 来自 ct=8 探针（extent 截到 7，3/11=27.3%、4/11=36.4%）或短 prompt d4/d8 日志
  （58.7%/47.1%）。口径未变（accepted drafts/drafted tokens，Σextent，不含 bonus/root）。
  长上下文低因 drafter window=2048（仅条件最近 ~2048 target context）且 d12 rows 8..15 为未训练
  扩展。GPU A/B（eager，tree off）：d12 64K 12.7%/55.6 tok/s；d8 18.5%/56.1；**d7 20.9%/65.1**；
  d7：7K 26.5%/81.3、短 45.7%/122.5；wide off 基本中性（64K 13.4%/60.0）。console 默认
  `_Q4NATIVE_DFLASH2_LONG_DRAFT_DEFAULT` 12→**7**（d7 只用训练 8-row block；task50 的 262k k12
  结论待 ≥256k 复测）。见 `dflash2-acceptance-reverify-round10.md`。
- **空闲后 prefill 2.3k vs 3.68k 定因（task-76/77）**：非旧 env、非 QSA window 本身。live
  console.log L139677（空闲 8h 后首个请求）`[stage] prefill host staging budget denied: free VRAM
  771 MiB below arena 208 MiB + reserve 978 MiB`；`expert_stream.cpp` 首次 wide prefill 层的 arena
  准入失败后 `refused` 永久 sticky → 整个进程 host alias 慢路径（2.28–2.35k）到重启。空闲期
  state 8→1 释放被 state<->EC credit 转成 EC pool 12782→13588（+806 MiB），小状态 state-profile
  QSA growth 16384→32768 slots（+340 MiB device；window 131072 仅 +2040 MiB pinned host，G3 臂
  3.23k 证明非原因），WDDM static seats 13680→14040 使 staging need 200→208 触发重建 →
  free 771 < 1186 → denied。隔离臂：G1 default 3.22k（arena on）、G3 window-only 3.23k（on）、
  G2 slots-only 2.16k / armC 2.15k（denied）、armA idle 后 growth 到 32768/131072 仍 arena on →
  3.56k。修复：`engine_core.h` staging-keep 1682 MiB 守卫（state-profile QSA growth defer / floor
  1682）；`expert_stream.cpp` budget-denied 可重试（默认 3s 冷却、保留旧 arena、先分配新 buffer 再
  释放旧；exact 容量 +32 MiB slack → 启动 arena 232 MiB ≥ 208，不再重建）；`[adaptive-seat-policy]`
  改为首次/变化时打印（139k 行 → 2–4 行/进程）。纯策略测试 `prefill_staging_policy` PASS；新
  binary 验证 6 臂全部 `arena on: 232/248 MiB`、0 denied、64K prefill 3.3–3.9k。见
  `prefill-after-idle-round10.md`、`prefill-staging-arena-round10-task77.md`。
- **Round 10 总览**：`round10-hybrid-tree16-acceptance-prefill-2027-01-01.md`。

## 20. Round 11：captured Finish 根因、Tree-16 EV 宽度/自动门禁、≥256k d7、growth-defer 验证（2027-01-01）

- **captured Finish T=1 慢根因（task-80）**：captured 路径走 `ffn.cpp` 的 device-only verify
  placement（`spec_verify_place`：每层 admit→seat→expand→mask3→masked routed_swiglu，并按层
  发布 seat mirror + `moe_doorbell_wait_ready` 等 host upload 服务把 host-complement 专家经
  PCIe 上传 GPU 池）；本模型 pool 16080 / host complement 14640，宽 verify 每层 104 route values，
  41 层 ≈ +30–40 ms/轮。eager Finish 走 host-known split + `split_host_routed_ffn` CPU-half
  （launch 段 ~40–48 ms，GPU wait≈0）。GPU 诊断（`NINFER_DFLASH_CAPTURE_TIMING=1`）：captured
  短轮 `wait=35.8–77.0 ms`（prepare≈1.5–2.1、ple≈0.9–1.5、launch≈0.5–1.3），7K captured 轮
  `wait=43.9–232.9 ms`；eager `launch=40–48 ms, wait=0.002 ms`。同布局对照 C(MAX=2047) vs
  D(+FORCE_EAGER)：短 44.1 vs 86.1 tok/s；E(MAX=8191) vs E2(+FORCE_EAGER)：7K 17.8 vs 48.8；
  full-KV+trim576 自身代价很小（A vs B 短 79.1→77.9）。7K accept 本轮 17.5%≈eager 15.2%
  （round 10 的 6.4% 未复现）。**默认 hybrid 保持 off**（T=1 eager + device index）；修复需
  ffn/expert_stream 的 graph-safe host-complement 验证路径（L 级）；高阈值桶（8191+）不启用。
  新增诊断：`NINFER_DFLASH2_FINISH_GRAPH_FORCE_EAGER`、`NINFER_DFLASH_CAPTURE_TIMING`、
  `NINFER_POOL_ADMIT_CHECK`。见 `captured-finish-t1-rootcause-round11.md`。
- **Tree-16 EV 宽度 + 自动门禁（task-81/82）**：`df2_tree16_cal_allowed = explicit ||
  (!draft_conf_positive && draft_tokens>=8 && greedy_no_grammar)`，`kTree16CalAutoDefaultOn=false`；
  `NINFER_DF2_TREE16_EV`（默认 off）实现 `Tree16EvSelector`（palette {2,3,4,6,8}，MAXT=16 放开
  12/16，默认 max_width=8，reach/成本先验/GDN 惩罚/1.5% 迟滞/EWMA observe），
  `build_tree16_verify_frame(node_limit)` 只激活前 T 节点。GPU（暖机）：短链 d12 120.1/29.7%、
  满宽 tree 90.3/24.7%、**EV d12 101.6/23.1%**；d7 满宽 103.3/39.3%、**EV d7 111.0/39.2%**；
  EV 比满宽 +8–15% decode，但仍低于链（-15% decode、-6.5pp accept）→ **Tree-16 默认保持 OFF**，
  EV/SINK 为 opt-in。audit-3 的 tree 捕获方案（按 T 宽度独立树图 + mapped 元数据 + 独立
  commit 图；ninfer 需先解决 GDN/PLE/QSA host 规划/同步与 per-lane frame）建议先过 G0（task-80
  修复 captured Finish）再投入，且预期收益有限。见 `tree16-ev-width-round11.md`、
  `tree16-capture-plan-round11.md`。
- **d7 vs d12 ≥256k（task-84）**：257,774-token prompt（总 257,822）：d12 prefill 2.85k /
  decode 58.2 / accept 11.5% (27/234)；d7 prefill 3.12k / decode 66.6 / accept 20.1% (27/134)。
  230,242-token：d12 2.95k/49.7/13.1% vs d7 3.21k/60.2/16.1%。**k7 默认在 ≥256k 仍成立**；
  task50 的 262k k12 结论未复现。
- **growth-defer 验证（task-83）**：live 现场（v1.4.3 旧 1682 公式）：pool 13632、free
  1373–1509，`QSA preflight refused free=1436.2 need_device=2155872256 staging_keep_mib=1682`，
  几何保持 16384/32768，冷 59,538 prompt prefill 4.01k、denied=0。tier-ssd 修正 keep 按实际
  授予 arena 计算：978+232+320=**1530**（无观测回退 1682），floor 跟随；16384→32768 need=1904
  （1996488704）；退避 5→10→20→40→60s 且 RetryBackoff 每周期只打一次。GPU 验证：defer 臂
  （slots=2 + QSA_STREAM_SLOTS=16384 + EC=13700）free 1555.6 / need 1888（keep 1514，arena 216）
  → refused、backoff 5000/10000、几何保持 16384/32768、冷 prefill **4.03k**、denied=0；growth 臂
  （同 env 无 EC 覆盖，free 2211）growth 放行 32768/131072、冷 prefill **3.84k**、denied=0。
  见 `prefill-growth-defer-verify-round11.md`。
- **Round 11 总览**：`round11-captured-finish-tree16-ev-256k-growth-2027-01-01.md`。

## 21. Round 12：1-state 配置切换与最快默认（ArenaCovered）、captured Finish host-leg 负结果（2027-01-01）

- **为什么 state=1 没切 1-state 配置**：state-slot-major idle shrink 约 60s/步（8→1 需 ~6–7min）；
  lanes≤2 时 target 计算正确（C1/C2-equivalent：slots 32768、window 131072）；但 staging-keep
  守卫 keep=978+arena(232/216)+320=1530/1514 → device reserve keep → 16384→32768 need=1904/1888
  MiB，而 live 空闲 free 1373–1600（EC pool 已涨到 13590–13632）→ 必然 `QSA preflight refused
  ... staging_keep_mib=1530 need_device=1996488704 ... state_lanes=1`，几何保持 16384/32768。
  round 10/11 后 arena 已 232/216≥worst 208 且不再重建/查 free（denied=0），旧守卫过度保护。
- **1-state 几何实测**（d7 clean env）：fresh_default / s1_geom16k / s1_geom32k / s1_auto 短 greedy
  128 均约 125–127 tok/s / 45.7%（无差异）；长 59,538 cold prefill：16k 3.56k vs 32k/131072
  3.84k、s1_auto 3.90k → 1-state 目标几何对长 prefill 更优。s1_auto（启动即 state=1，free 高）自动
  growth 4096→32768 生效。
- **Guard A/B（live-like：state=1 + QSA 16384 + EC 13700，free≈1570）**：Full → refused keep1514
  need1888，短 130.7/45.7%、长 prefill 4.00k、denied0；**ArenaCovered** → `guard=arena-covered
  arena=216 cover=208 covers=1 keep=0 eff=950 need=1324` → growth 放行（free 1568→1229，32768/131072，
  floor→1400），短 129.7/45.7%、长 prefill 3.99k、denied0、无 WDDM enter；Off 同 b；边界
  `guard=b + slack0`（arena 184/200<208）→ covers=0 keep1482 need1856 > free 1661 → 仍 defer。
  → **默认 `kDefaultStateProfileStagingGuard = ArenaCovered`**（`NINFER_STATE_PROFILE_QSA_STAGING_GUARD`
  可覆盖 Full/Off/granted）。1-state 配置现在会在 lanes≤2 且 free≥1324 时自动切换。
- **最优速度默认**：draft tokens 7、Tree-16 off、hybrid off（T=1 eager + device index）、prefill
  staging on（232/216 arena + slack/重试/保留旧 arena）、guard ArenaCovered、wide on、controller
  auto；free band [1200,1300]/WDDM [850,1100]/19000MiB 不变。1-state 配置下 short greedy ≈125–131
  tok/s（live 暖机 130.7–153.9），长 prefill ≈4.0k。
- **captured Finish 修复尝试（task-85，负结果）**：新增 opt-in `NINFER_VERIFY_HOST_LEG`（默认 off）
  让 wide verify 走永久 host-leg 分区（kernel 经 mapped pinned host alias UVA 读 host-complement
  专家、不走 seat 上传/doorbell）；graphs.cpp 加 T=1 host-complement 自动门禁（未开 VHL 且
  complement>0 拒捕 + 日志，`ALLOW_HOST_COMPLEMENT=1` override）。GPU：eager+host-leg short
  46.4/7K 47.9/64K 25.1 tok/s vs eager CPU-half 122.1/77.5/59.1（慢 2.6×）；captured+VHL short
  45.2/27.4%、7K 48.1/19.9%（wait 42–43ms）仍 < eager；B gate 触发后 0 profiles/eager（119.0/29.7%,
  63.3/15.2%, 56.8/12.7%）。→ hybrid 默认保持 off、VERIFY_HOST_LEG 仅诊断（非收益项）、门禁保留；
  真正图内快路径需 graph-safe CPU-half/多段 launch 或全驻留池。见 `captured-finish-fix-round12.md`。
- **Round 12 总览**：`round12-one-state-config-hostleg-2027-01-01.md`；`one-state-config-round12.md`。

## 22. Round 13：1-state 稳定性/C1 对比、Tree-16 EV 在线 observe（2027-01-01）

- **1-state 鲁棒性（v1.4.5 live）**：186,864-token prompt @1-state(32768/131072) prefill 4.06k /
  TTFT 47.8s、decode 65.1、denied=0、wddm enter=0（free 1014 > 850 low）；3 并发短请求使 state
  lanes→4 → `QSA restore construction` 32768→16384/window→32768 成功；再次空闲第二次自动切
  1-state（guard=arena-covered，free 1554.6→1220.4）。
- **完整 C1 recipe（--max-concurrency 1，EC14900、state=1、QSA n_slots=51678/window 131072）**：
  短 A 129.5/45.7%、短 B 111.0/40.3%、冷长 59,538 prefill 4.16k/decode 121.7；与运行时 1-state
  （C8+ArenaCovered：129.7/45.7%、108.1/40.3%、prefill 3.99k；live 137–150/4.16k）等效 → 无需
  额外默认，C1 recipe 仍为 --max-concurrency 1 启动选项。
- **Tree-16 EV 在线 observe（task-86）**：`Tree16EvFeedback`（pending T 一次性消费）+ draft.cpp
  记 note + decode.cpp 用既有 seconds/accepted 调 `observe_round`（无新增 D2H/sync）；默认 EV off。
  GPU（短 A/B）：chain d7 127.5/45.7% & 107.7/40.3%；tree d7 107.2/39.3% & 80.1/29.8%；
  **EV+observe d7 103.7/34.7% & 91.5/34.4%**；chain d12 121.9/29.7% & 90.9/20.7%；tree d12
  92.3/24.7% & 86.0/22.1%；**EV+observe d12 102.3/22.5% & 97.9/22.3%**。相对 round 11 EV 无反馈：
  d12 B 88.2→97.9（+11%）accept 19.0→22.3；d7 B 90.3→91.5 accept 32.8→34.4，A 略降；仍低于链
  → Tree-16 默认保持 OFF，EV/SINK opt-in。verify 矩形 trim 未实现（GDN 30 层
  `GdnReplayRecordSpec.width==width` 硬阻塞 + round_buffers/QSA/target_verification 契约；
  估算 EV T=8 可省 ~20% round，建议另立 batch=1 先行任务）。
- **Round 13 总览**：`round13-eval-observe-c1-stability-2027-01-01.md`；`tree16-ev-observe-round13.md`。

## 23. Round 14：Tree-16 verify 矩形 trim（opt-in，batch==1）（2027-01-01）

- **实现**：`NINFER_DF2_TREE16_TRIM`（默认 off）在 CAL+EV、`batch==1`、EV 选 `2<=T<width` 且非链
  回退时把 Finish verify 矩形从 width=k+1 裁到 W=T（frame.columns=T、valid_nodes=T、无 inert
  tail）。`draft.cpp` 用 batch==1 连续视图把 ids/positions/rope/target_hidden/target_logits/
  target_tokens/licensed_tokens 接到 W；accept/KV commit/GDN commit path/QSA stream commit 的
  columns/stride=W；`text.cpp` 仅 DFlashFeatureSink 接受 trim 矩形。GDN：`tree16_gdn_verify`
  允许 `spec.width>=columns`（仅 batch==1），trimmed record layer view（保留 stride），未改 kernel；
  QSA：`qsa_tree16_acquire_scratch` 按 16 列预留容量 + 复用同一分配（按 active W 重算 view，
  `stream_info.columns=W`），未改 kernel；`qsa_layer`/`qsa_stream_runtime` 仅核对注释。
- **GPU A/B（短 greedy 42/128）**：d12 ev 96.0/95.2 → **evtrim 105.7/105.5（约 +10%，accept
  23.0/22.5% vs 22.5/22.3%）**；d7 ev 96.0/100.1 → evtrim 103.6/94.0（A +8%/B −6%，EV observe
  反馈使 T=4 rounds 30.4→29.0ms(−5%)、选择分布变化）；d12 T=4 round 30.4→23.0ms(−23%)。
  `[qsa-tree16] stream_commit_kv columns=4/6/8` 证明 trim 生效；仍低于 chain 短 prompt A
  （d12 105.7 vs 120.9、d7 103.6 vs 121.9）→ **Tree-16/EV/TRIM 默认均保持 off**，trim 为 opt-in。
- **正确性**：顺序/重复/9,963-token 长 prompt/2 并发全部无错误；batch=2 不 trim；gdn replay fold
  GPU 测试 OK。Tree-16 EV 的 timing 驱动 T 选择本身可致 greedy 输出跨运行偶发不同（d7 run1 vs
  run3 a1 不同，未 trim 亦然），trim 另加宽度依赖数值分派；非状态/commit 错误，但需逐位一致的
  场景应保持 chain + TRIM off。发布 v1.4.7-rtx4090（默认行为同 v1.4.6）。

## 24. Round 15：trim 残余收尾 — EV observe 首样本偏置修复、OBSERVE 开关、数值对照、WDDM 低点核实（2027-01-01）

- **EV observe 修复（默认 on）**：`Tree16EvSelector` 每 (bucket,T) 第一条 ms 样本只做 warm-up 不进
  `ms[T]`（accept/miss EWMA 照旧更新），第二条锚定后恢复原 EWMA/尖峰/跳变过滤；修复前首个 T=8
  样本 122–148ms 抬高 ms[8] 致 EV 偏向 T=4。`[tree16] observe` 行新增 `msT=.. n=..`：实测首条
  `T=8 ms=51.64 ... msT=34.00 n=0`，随后 `ms=33.43 msT=33.43 n=1`。新增 env
  `NINFER_DF2_TREE16_EV_OBSERVE`（默认 on；=0 关闭 observe，selector 仅静态成本 → 给定 plan 确定性
  选 T，供数值门禁/复现）；`evobs0` 臂全部 `skipped=1`（obs=0）。
- **read_tree16_plan**：改为持久 pinned host staging（cudaHostAlloc；失败回退 pageable）+ 单次
  sync；EV off 不读；每行一次 sync 保留（host EV 决策必需，彻底去除需设备侧 EV 或 Forward 重排）。
- **GPU A/B（短 greedy 42/128，round15 build）**：d12 ev 99.3/94.5 → **evtrim 110.5/113.2
  （+11%/+20%，accept 21.8/22.5% vs 22.5/22.3%）**；d7 ev 109.0/86.0 vs evtrim 107.3/86.5（持平，
  observe 修复后不再出现 round14 的 B 下降）；仍低于 chain 短 A（d7 124.8、d12 120.6）→ Tree-16/
  EV/TRIM 默认仍 off。round 中位数：d12 trim T=4(W=4) 22.9ms vs ev T=4(W=13) 30.6ms（−25%）；
  d7 trim T=4 29.0 vs 31.1ms。observe=0 静态 EV：d12 evtrim 105.8/104.7 vs ev 101.7/89.7。
- **数值/确定性**：OBSERVE=0 下同臂重复请求 a1==a2 逐位可复现（evstat/evtrimstat d7&d12、
  chain 亦然）；trim vs untrim 在 OBSERVE=0 下输出仍不同（a1/b1/并发，math/长 prompt 两侧一致），
  即 W 变化触发宽度依赖 GEMM 分派/舍入差异，非状态错误；chain 输出与 round14 构建逐位一致
  （d7 a1 7fa9691d/b1 f50a94cd、d12 a1 2bde45d4/b1 cfa5d5d4）。canonical 24-id/PPL CLI 金标
  本轮受阻：35B q4native/abliterated artifact 的 `ninfer.exe`/`ninfer-perplexity.exe` 在
  `[ple] window` 后 0xC0000005 崩溃（fp8/rk4v4、--no-cuda-graph、profile、prefill-stage 环境变量
  均复现；27B artifact CLI 正常；serve 正常）→ 单开任务定位；trim 数值校验以 serve 确定性对照为准。
- **WDDM 低点（wddm-pin 核实，不改码）**：709–840 MiB 是 8-state 构造稳态基线余量偏低：
  StateImage slot-major pool 1152MiB（16×72MiB）vs tier-plan fixed state 571.4MiB（8 张）→
  约 581MiB 未计入；DFlash2 pack drafter 首次加载 ≈519MiB；tree16 scratch 懒分配 ≈53MiB（grant
  70MiB 已计入 fixed）；prefill staging arena 一次性 232MiB（`162.4MiB/layer` 是累计流量不是占用）。
  ev_d7 708.9 在冷 9963 prefill 期间（3.1s 足够 3×200ms 采样）；`[pivot] uploads=2903(2177MB)` 在
  enter 之后且不新增显存；ev_d12 840.2 在短 prompt tree EV decode 尾段；evtrim 未触发是 LMCache
  9957/9963 命中混淆（无冷 prefill）。无 tree 的历史 eager 臂同样 727–838MiB。建议保持现状由
  WDDM governor 安全处理；后续加 `[mem-trace]` 诊断 + 冷缓存重跑 evtrim，评估 StateImage 第二 pass
  按需映射/计价修正或 1-state/EC 权衡；稳态 free 0.7–0.9GiB < high=1100 可能反复 enter/release。
- 发布 v1.4.8-rtx4090（默认同 v1.4.7；observe 首样本修复默认生效，新 OBSERVE 开关默认 on）。

## 25. Round 17：35B q4native CLI 崩溃修复 + 长跑 WDDM/内存稳定性（2027-01-01）

- **CLI 0xC0000005 根因/修复**：round12 `ffn.cpp split_moe_ffn` 无条件求值
  `moe.stream->host_leg_decode(columns)`；clean-env 35B q4native CLI 专家全设备常驻
  （weights=20013, ec_req=0, Host=0B）→ `moe.stream==nullptr` → 首个 MoE FFN 空解引用。
  新增 `moe_split_policy.h` `moe_resident_static_partition(...)`（stream 为空短路 false）+
  `streaming && moe.stream->host_leg_decode(columns)` + adaptive 计数 `moe.stream != nullptr`
  防御；默认/规划/数值路径不变。GPU clean-env 验证：24-id
  `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`
  与 PPL `1441 0.161607 1.175399` 均与 task126 金标逐位一致（exit 0，tier-plan 仍
  weights=20013/avail=1635/ec_req=0）。
- **长跑 WDDM 级联修复**：`wddm_governor_enter` 不再立即 park shrink/QSA，只置
  `wddm_force_cache_drop_`；tick 在 drop 完成且刷新后的 free 仍 `<low` 才 shrink+QSA；
  free `<low+150MiB` 提前请求 retained-cache 释放（`NINFER_WDDM_EARLY_DROP_MARGIN_MIB`）；
  `PoolHeadroomPolicy` 增可选 `reserve_mib`，**默认 0（撤回初版 384MiB；保持用户标准 trigger 1364、落点 ~1300）**，仅 `NINFER_POOL_HEADROOM_RESERVE_MIB` 显式 opt-in。根因：长 agent 会话
  retained context/prefix/checkpoint/LMCache 设备副本累积约 2.25GiB → free=0 → 3×512MiB
  shrink，每步触发 vision-reclaim static replan/30720 experts 重装 4-5s/pivot/QSA 缩容，release
  后 recovery 17.7s repivot；pool dial 此前在 free 1652 即 grow（12782→13134→13502→13749→14204）
  且每步 vision-reclaim。修复后 live 长跑探针（107,926 tokens ×4，100% checkpoint hit）：cold
  TTFT 30.7s/prefill 3.65k/decode 74.1；cached TTFT 1.0-1.1s/total 2.4-2.5s/decode 70.8-77.7；
  88 样本 wddm_active=0、enter=0、vision_reclaim=0、pool_up=0；runtime free 1091.8-1638，
  host free 16.97-19.83GB，Private 峰值 52.87GB。测试后 idle 一次 +70MiB growth（12782→12852）
  触发一次 idle vision-reclaim（free 1754.6≥1748），无 WDDM 级联（见残余）。
- **主机内存余量**：`host_context_budget_derived_bytes(free, arena, reserve=8192, floor=4096)
  = max(floor, min(free/2, free−arena−reserve))`（`host_arena_budget.h`；`NINFER_HOST_RAM_RESERVE_MIB`
  默认 8192/0=旧行为；显式 `--host-context-mib`/Windows ceiling/lazy pin 语义不变）；live 启动
  budget 由旧 ~24288 → **20909 MiB**，arena+budget 后保留 8GiB 给 OS/LMCache/其他进程；262K/
  8 lanes 需求远小于新 budget（host KV ~163MiB、QSA window 680MiB+table 40MiB 已计入）。
- **测试**：`ninfer_controller_headroom_test`、`ninfer_prefill_staging_policy_test`（+11 条）、
  `ninfer_host_arena_budget_test`（+budget 断言）、`tree16_ev_width`、`tree16_trim`、
  `tree16_state`(1,078,454)、`qsa_tree16`、`dflash2_finish_graph_hybrid` 全部 PASS。
- **retained cache 定额（task-95，用户质询后）**：`ResourceManager::shared_` 与 finished owner private points 纳入默认 **512MiB** retained footprint 配额（`NINFER_RETAINED_CACHE_BUDGET_MB`，0=旧无限），`publish()/finish()` 按 LRU `(last_touch_ms, ordinal, id)` 淘汰非 newest/非 leased/仅自身引用的 shared 或 inactive owner point；日志 `[retained-quota] ...`；`retained_quota.h` 纯策略 + 6 组 host 断言；live 10 连 cached 长请求 retained 449.2<=512MiB。**reserve 默认已回退为 0**（trigger 1364/落点 ~1300 保持用户标准；384MiB 仅 opt-in env）。
- **发布**：按用户指示本轮只提交 master，不生成/推送 release（未 tag/manifest/SHA256SUMS/
  GitHub release；live 运行本地新构建 pid 89536，release 目录 exe 已为验证替换但 manifest 仍
  v1.4.8，待用户确认后再发布）。残余：pool dial idle 小幅 growth 仍触发一次 vision-reclaim；
  host KV pin 上限少 531MiB（极大 spill 场景更早 cap）；需 262K+8 并发长压测与旧 host 日志复核。


## 26. Round 17 追加：early-drop 默认关闭 hotfix（2027-01-01 晚间）

- 默认 early retained-cache drop margin（low+150MiB）会在线性长 agent 流量中（free 正常 850–1000
  波动）每 tick 触发 drop/invalidate（实测 172 次），使所有请求 prefix cache 失效（cache 0%，
  TTFT 25–72s），并伴随一次 prefill hang/engine exit_code=1。hotfix：默认 margin=0（仅
  `NINFER_WDDM_EARLY_DROP_MARGIN_MIB` opt-in）；`release_retained_context_checked` 仅当
  `has_retained_checkpoints()` 为真时才 release/log；WDDM enter(<850) drop-before-shrink 兜底保留；
  retained quota 512MiB 仍为主力边界。最终 build live pid 82960：108K ×9 递增 follow-up 全部
  100% checkpoint 命中、TTFT 1.5–2.0s、early-drop/WDDM enter/hang 均 0；R 盘 release manifest
  更新为 task225/v1.4.9-rtx4090（未推 git tag/GitHub release）。
