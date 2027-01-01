# Round 18 / task-104：QSA leaf/coarse index 按 active-row 紧凑分配（R4b）+ R4a mapped-host 桥接（只读设计/审计）

- 日期：2027-01-01。工作树：`H:\TeleAgentWorks\perf-regress`，`HEAD=c9e9106b1`（round18 收尾，含 task-102/R3 的 index 遥测字段与
  dummy-KV small-state gate）。
- **只读任务**：未改任何源码、未 commit、未跑 GPU（GPU 由 lead 统一安排；本轮 wddm-pin 正在改 `program.cpp`/`engine_core.h`，
  行号可能略移，以符号名为准）。唯一新增：本文档。
- 目标：C8（`max_concurrency=8`，loop capacity=2）`table_rows=16`、`blocks_per_row=65536` 时 QSA index 平面固定
  1620+330=1650 MiB device；state1 只用 active rows=2，希望 R4b 紧凑分配到 leaf 165 + coarse 41.25 = **206.25 MiB**
  （释放 **1443.75 MiB**），并给出 R4a（`NINFER_QSA_INDEX_LEAF_HOST=1` / `_COARSE_HOST=1` 把平面切 mapped host）GPU 对照计划。

---

## 0. 结论摘要

1. **精确账**（q8 index：leaf 128 B/4-token block + 4 B scale；coarse 每 4 个 leaf 一条 128 B key + 4 B scale，10 个 indexed layer）：
   - 每 logical table row：leaf = 65536×132 B×10 = **82.5 MiB**；coarse = 16384×132 B×10 = **20.625 MiB**；合计 **103.125 MiB/row**。
   - `rows = loop_passes × active_lanes`（active_lanes = 运行中 StateImage base slots，`min(lanes, max_concurrency)`；loop_passes = 启动时
     loop adapter 容量 passes，C8 autoload 为 2）：
     | active lanes (state) | rows | leaf | coarse | leaf+coarse | 相对 full(16) 节省 |
     |---:|---:|---:|---:|---:|---:|
     | 1 (state1) | 2 | 165.0 | 41.25 | **206.25** | **1443.75** |
     | 2 (state2) | 4 | 330.0 | 82.5 | 412.5 | 1237.5 |
     | 3 | 6 | 495.0 | 123.75 | 618.75 | 1031.25 |
     | 4 | 8 | 660.0 | 165.0 | 825.0 | 825.0 |
     | 5 | 10 | 825.0 | 206.25 | 1031.25 | 618.75 |
     | 6 | 12 | 990.0 | 247.5 | 1237.5 | 412.5 |
     | 7 | 14 | 1155.0 | 288.75 | 1443.75 | 206.25 |
     | 8 (state8) | 16 | 1320.0 | 330.0 | **1650.0** | 0 |
   - 与现有日志一致：C8 T=2 启动 `[qsa-stream] layers=10 blocks_per_row=65536 n_blocks=1048576 n_slots=... index_total_mib=1320.0`、
     `coarse_index_total_mib=330.0` → 1650 MiB；C1（`table_rows=2`，`n_blocks=131072`）为 `index_total_mib=165.0` + coarse 41.25
     =206.25 MiB（round13 C1 日志 `index_total_mib=165.0`）。**R4b 的 state1 C8 目标恰好等于现有 C1 全表几何**。
   - 16K knee（C8 near-vision 构造 `slots=16384/window=32768`）与 QSA small-state 目标（`slots=32768/window=131072`）
     **不改变 index 字节**：index 行由 `table_rows × blocks_per_row` 决定，与 slots/window 无关（slot_table 仍是 logical 40 MiB 不变；
     pinned window 2720 MiB 不变）。state1 两种几何下 index 都是 206.25 MiB（compact）或 1650 MiB（当前）。
2. **最小可行实现 = “紧凑行寻址”纯函数 + `QsaStreamRuntime::resize_index_rows(active_lanes)`**：
   `compact_row(row) = (row / max_concurrency) * active_lanes + (row % max_concurrency)`；`active_lanes==max_concurrency` 时退化为 identity。
   **只重映射 index 平面（prepare 写入 leaf/coarse、indexer/refine 读取 leaf/coarse、tree16 stream accept commit/coarse fixup 写入、
   checkpoint 行 index 拷贝）**；所有 KV stream block（host tier window/slot table、device slots、tail、tree prefix copy）继续保持
   **logical row**（`row * blocks_per_row + g`），不得改动。
3. **需要改的寻址点**（全部列出，详见 §2）：`prepare_kernel.cuh`、`prepare_arguments.cuh`、`prepare_launch.cu`、`include/ninfer/ops/qsa.h`
   （`QsaPrepareStreamCache`/`QsaIndexerStreamCache`）、`indexer_arguments.cuh`、`indexer_score.cuh`、`indexer_refine.cuh`、`indexer_launch.cu`、
   `indexer.cpp`、`qsa_tree16_ops.cu`（StreamIndex/CoarseFixup args+kernels+launcher）、`qsa_tree16_ops.h`、
   `qsa_layer.cpp`（stream_prepare 字段、indexer cache 字段）、`qsa_stream_runtime.{h,cpp}`（构造/resize/checkpoint/snapshot/tree commit/telemetry）、
   `decoder_state.{h,cpp}`、`startup.cpp`（初始 active lanes）、`program.cpp`/`program.h`、`engine.cpp`/`include/ninfer/engine.h`、
   `engine_core.h`（state-profile targets/growth/at_target/headroom/apply、pressure/recovery 传 active lanes）、
   `model_instance.cpp`（`[tier-plan] qsa memory`、host index budget、dummy gate 无关）。
4. **R4a 桥接无需改码**：`NINFER_QSA_INDEX_LEAF_HOST=1`（recipe 在 `controller_recipe.h:624` 显式设 0，operator env 覆盖）在
   coarse 开启（`NINFER_QSA_INDEX_COARSE=1`，q8 默认）时把 leaf keys+scales 移到 mapped pinned host（`qsa_stream_runtime.cpp:187`
   `host_leaf = index_coarse_enabled() && index_leaf_host_enabled()`）→ 立即释放 **1320 MiB**（full 几何）/ 165 MiB（compact state1）；
   `NINFER_QSA_INDEX_COARSE_HOST=1` 再把 coarse 330 MiB（full）/41.25（compact）移到 host → 释放合计 1650 MiB，代价是 coarse
   扫描每 token 经 PCIe 读 visible/16 个 superblock（262K 时约 4096×132B×10 ≈5.4 MB/token）。建议先做 **leaf_host only** 对照
   （预填/解码代价预期很小：refine 只读 selected≤512 个候选 leaf ×132 B×10 ≈0.68 MB/token），coarse_host 单独测长上下文/prefill 代价。
5. **预期收益要现实**：R4b 本身不改变 kernel 计算量，只释放 VRAM（state1 **1443.75 MiB device**）。它的价值是：让 C8 state1 的 EC pool/headroom
   从被 index 压住的 12782 MiB 提高（EC12800→~14200 同 free，或 EC16000 仍留 ~2.4 GiB free），减少 chat 工作负载的 host-expert PCIe 读
   （round18 测得 EC12800→16000 使 chat gpu 9.5–12→~9–10ms/ decode +19%，wave 7.36 类不变），并改善 state 升降/WDDM 余量；
   **不能单独把 42-token chat prompt 从 11.7ms 拉到 ≤7.7ms**（那需要热集重学/EC↑/R4a 组合，见 round18-gpu-step-regression-bisect §4）。
   另外当前 tier 规划 **不把 device index 计入 `fixed`**（`model_instance.cpp:7925-7965` 仅“outside fixed”日志；`tier_plan` 只把
   `ram.qsa_host_index_bytes` 计入 host 预算），所以释放的 VRAM 首先体现为 `[qsa-stream] free_after_mib` 增加与 headroom 可涨；
   要让启动 EC/recipe 确定性拿到这笔空间，建议同时把 compact index_device_bytes 计入 VRAM 预算/使 host index budget 用 compact 行（§3.6）。

---

## 1. 现状代码位置与精确账

### 1.1 分配（全部按 `n_blocks = table_rows × blocks_per_row` 满表）

- `QsaStreamRuntime` 构造（`qsa_stream_runtime.cpp:305-339`）：`blocks_per_row_ = ceil(max_context/4)`（262144→65536），
  `n_blocks_ = table_rows * blocks_per_row_`（C8 T2: 16×65536=1,048,576）。`table_rows` 来自
  `PagedKVCache` ctor（`decoder_state.cpp:252-254`，`execution_tables_.row_count()`），规划层在 `startup.cpp:259-270`
  （`loop_kv_rows` = max_concurrency × loop_passes；`persistent_layout`）。
- `QsaStreamLayerRuntime` 构造（`qsa_stream_runtime.cpp:163-290`）：
  * leaf keys：`n_blocks × per_block`（`bits==0` BF16 256 B；`bits==4` 64 B；`bits==8/1` 128 B）→ `index_keys`（L188-207）；
  * leaf scales：`bits!=0` → `n_blocks × (bits==4?4:1) × 4 B` → `index_key_scales`（L208-230）；
  * coarse（仅 `index_coarse_enabled()` 且 `bits==8`、`blocks_per_row%4==0`）：`(n_blocks/4) × 128 B` keys +
    `(n_blocks/4) × 4 B` scales（L231-282）；coarse 与 leaf scales 的 host/device 放置由 `index_coarse_host_enabled()` /
    `host_leaf` 决定。
  * `host_leaf = index_coarse_enabled() && index_leaf_host_enabled()`（L187）：leaf（keys+scales）走 `cudaHostAlloc(mapped)`，
    否则 device；coarse keys+scales 走 `index_coarse_host_enabled()`。
- index q8 为默认：`model_instance.cpp:6525-6534` 未设 Q4/FP8/Q8 时 `set_env_default("NINFER_QSA_INDEX_Q8","1")`，随后
  `set_env_default("NINFER_QSA_INDEX_COARSE","1")`；`max_concurrency>=4` 时默认 `LEAF_HOST=1`，但统一 recipe 在
  `controller_recipe.h:624` 显式 `NINFER_QSA_INDEX_LEAF_HOST=0`（所以 live 默认 leaf=device）。1M 场景（max_context>262144）才默认
  `COARSE_HOST=1`（`model_instance.cpp:6544-6545`）。
- 三个 layer 创建点（`qsa_stream_runtime.cpp:491` pageable、`527` 正常、`680` device-resident fallback）都把 `n_blocks_` 当 index 尺寸；
  `build_pageable_layers`（L486-501）同样。

### 1.2 当前日志/遥测（task-102/R3 已暴露，但仍是 full 几何）

- 启动日志（round18 `s1_nospec_short`）：`[qsa-stream] layers=10 blocks_per_row=65536 n_blocks=1048576 n_slots=... index_total_mib=1320.0 ...`；
  `[qsa-stream] coarse_index_total_mib=330.0 superblock_leaf_blocks=4`；`[qsa-stream] index_planes leaf=device coarse=device
  (leaf_host_env=0 coarse_host_env=0)`；`[qsa-stream] streamed_device_mib=... free_after_mib=...`
  （L704-736 与 L820-842 的 `leaf_unit/coarse_unit` 目前用 `n_blocks_`）。
- 规划日志 `model_instance.cpp:7925-7965`：`[tier-plan] qsa memory (outside fixed; startup geometry): table_rows=16
  (max_concurrency=8 x loop_passes=2) n_blocks=1048576 ... index_leaf=1320.0 MiB index_coarse=330.0 MiB index_device=1650.0 MiB
  index_host=0.0 MiB | backing_logical=...`。**注意它用 `qsa_n_blocks`（full）算 index，并把 index 排除在 `fixed` 之外**。
- `QsaStreamRuntime::CapacitySnapshot`（`qsa_stream_runtime.h:268-290`，`qsa_stream_runtime.cpp:907-960`）已含 `active_table_rows`、
  `index_leaf_bytes`、`index_coarse_bytes`、`index_device_bytes`、`index_host_bytes`，但字节数按 full `n_blocks_` 算；
  `QsaStreamResizeReport`（`program.h:605-629`）、`QsaStreamResizeState`（`engine.h:298-318`）、`Program::qsa_stream_capacity()`
  （`program.cpp:956-984`）、`Program::qsa_host_tier_bytes()`（`program.cpp:986-1021`，host index 仍用 full `n_blocks`）、
  `Engine::public_qsa_stream_state`（`engine.cpp:40-57`）、`/control/state.tiers.qsa` 发射点（`engine_core.h:8041-8044` 等）均按此。
- `[qsa-stream] host_tier ... leaf_host_mib/coarse_host_mib`（L748-772）也用 `n_blocks_`。
- 现有 `active_table_rows` 计算：`qsa_active_table_rows(table_rows, loop_capacity, active_base_slots)`（`controller_mode.h:357-384`）
  = `{lane_slots=min(active,stride), passes=loop_capacity, max_concurrency=stride=table_rows/loop_capacity, rows=lanes*passes}`；
  `qsa_layer.cpp:1030-1046` 已每步计算它（供 host-tier pin/dirty 与 direct 判断）。这正是 compact 行映射所需的几何来源。

---

## 2. 行映射与所有 reader/writer 审计

### 2.1 映射定义（建议放纯头 `src/ops/softmax_attention/qsa/qsa_index_layout.h`，host/device 共用）

```cpp
// 0 / active>=max 表示 identity（full）几何。
__host__ __device__ inline int qsa_compact_index_row(int row, int max_concurrency, int active_lanes) {
    if (max_concurrency <= 0 || active_lanes <= 0 || active_lanes >= max_concurrency) return row;
    return (row / max_concurrency) * active_lanes + (row % max_concurrency);
}
__host__ __device__ inline bool qsa_index_row_valid(int row, int table_rows, int max_concurrency, int active_lanes) {
    if (row < 0 || row >= table_rows) return false;
    if (max_concurrency <= 0 || active_lanes <= 0 || active_lanes >= max_concurrency) return true;
    return (row % max_concurrency) < active_lanes;
}
inline std::uint64_t qsa_compact_index_rows(std::uint64_t table_rows, std::uint32_t max_concurrency,
                                            std::uint32_t active_lanes) {
    if (max_concurrency == 0 || active_lanes == 0 || active_lanes >= max_concurrency) return table_rows;
    return (table_rows / max_concurrency) * active_lanes; // = passes * active_lanes
}
```

- logical row = `pass * max_concurrency + lane`（`text.cpp:1077-1083`：`row_offset = pass * max_concurrency`；
  loop pass binding `L1115-1116` 给 `kv_table_rows` 加 `row_offset`；`active_qsa_table_rows_host_` 上每 pass 加 `row_offset` `L1126-1133`）。
  active state 的 lane ∈ `[0, active_lanes)`，pass ∈ `[0, loop_passes)`（`loop_passes` = loop adapter 容量 passes；
  `qsa_active_table_rows` 里 `passes=loop_capacity`，即 C8 T=1 bypass 仍按容量 2 行分配）。
- `max_concurrency` = `stride = table_rows / loop_passes`（=`options.max_concurrency`：C8=8、C4=4、C2=2、C1=1）。
  `active_lanes` = 当前 `state_image_active_base_slots()`（clamp 到 `[1,max_concurrency]`；state8=8、state4=4、state2=2、state1=1）。
- **index 分配的 blocks 数** `index_blocks = index_rows * blocks_per_row`，其中 `index_rows = passes * active_lanes`。
  full 时 `index_rows==table_rows`、映射 identity，**零行为/零字节变化**。
- 对 C8 T=2：row 0→0（pass0 lane0）、row 8→1（pass1 lane0，state1）；state2 时 row 8→2、row 9→3；state8 时 identity
  （row8→8）。C1（max=1、passes=2、state1）：table_rows=2、active_lanes=1 → rows=2、identity；C8 state1 compact 与 C1 同几何。
- 若 `NINFER_LOOP_AUTOLOAD=0`（无 loop adapter，passes=1）：C8 `table_rows=max_concurrency=8`；state1 rows=1 → leaf 82.5 +
  coarse 20.625 = **103.125 MiB**（full 825 MiB，节省 721.875）。C1 passes=1：table_rows=1 → 103.125 MiB（与现有 C1 无 loop 时一致）。
- **重要不变式**：KV stream block id 仍是 `logical_row * blocks_per_row + g`（host tier window/slot table/device state slots/tail/
  pin/dirty/tree KV commit/prefix copy/checkpoint KV）；只有 index plane 的 block id 改成 `compact_row * blocks_per_row + g`
  （coarse 用 `(compact_row * blocks_per_row + g) >> 2`，要求 `blocks_per_row%4==0`，coarse 代码已要求）。
  因为 `blocks_per_row` 是 4 的倍数，`(compact_block & 3)==(g & 3)`，coarse 对齐判断/`block>>2 = compact_row*(blocks_per_row/4)+g/4` 成立。

### 2.2 只改 index 的 reader/writer 清单

| 文件/位置 | 当前寻址 | 需要的改动 |
|---|---|---|
| `src/ops/softmax_attention/qsa/prepare_kernel.cuh:42-151` | leaf 写入 `block = table_rows[b] * stream_blocks_per_row + (p/4)`（L43-44）；int8/Q4/FP8/BF16 各分支用 `block`；coarse 写入 `block>>2`、`stream_coarse_index_scales[block>>2]`（L95-145）；条件 `(block & 3)==3` | 用 `index_block = qsa_compact_index_row(a.table_rows[b], a.index_max_concurrency, a.index_active_lanes) * a.stream_blocks_per_row + (p/4)` 替换 L43-44 的 `block`（其后所有 leaf/coarse 写入沿用 `block`）。KV 写入在 `prepare_cache.cuh:351-352`（`row = a.table_rows[b]`）**保持 logical** |
| `prepare_arguments.cuh:77-88` | `stream_index_*` 字段、`stream_blocks_per_row` | 新增 `int index_max_concurrency=0; int index_active_lanes=0;`（0/≥max → identity）。`PrepareArguments` 是 `__grid_constant__` by-value，capture 安全 |
| `prepare_launch.cu:165-177`（`make_prepare_args`） | 从 `cache` 赋 stream_index 字段 | 赋值 `a.index_max_concurrency = cache.index_max_concurrency; a.index_active_lanes = cache.index_active_lanes;` |
| `include/ninfer/ops/qsa.h:137-161`（`QsaPrepareStreamCache`） | 只有 `blocks_per_row`/index 指针 | 加两 int 字段；默认 0=identity（旧调用/测试不变） |
| `qsa_layer.cpp:985-1000` | 填 `stream_prepare.{index_keys,index_key_scales,index_key_bits,index_coarse_*}` | 从 `stream_runtime`/`active_rows` 填 max_concurrency & active_lanes（`qsa_layer.cpp:1030-1046` 已算 `active_rows`；或 runtime 存了 index 几何后直接读 `stream_runtime->index_max_concurrency()/index_active_lanes()`，更稳，见 §3） |
| `include/ninfer/ops/qsa.h:237-251`（`QsaIndexerStreamCache`） | `keys`/`blocks_per_row`/`key_scales`/`key_bits`/`coarse_*`/`visible_shift` | 加 `int index_max_concurrency=0; int index_active_lanes=0;`（coarse 递归调用 `indexer.cpp:130-139` 必须原样复制这两个字段，coarse 的 `blocks_per_row/4` 保持） |
| `indexer_arguments.cuh:52-58`（`key_at<Streamed>`） | `block = table_rows[b]*blocks_per_row + g` | 用 `qsa_compact_index_row(table_rows[b], index_max_concurrency, index_active_lanes)*blocks_per_row + g`；新增两 int 字段于 `IndexerArguments`。`key(b,g)`（paged 非 streamed，L43-47）不变 |
| `indexer_score.cuh:54,67,75,174` | `table_rows[b]*blocks_per_row + (g0+row)`（4 处，含 batch=1 k-tile 用 `table_rows[0]` L174） | 同一 compact 行替换（使用 a 上两 int） |
| `indexer_refine.cuh:67,136` | `table_rows[b]*blocks_per_row + leaf`（普通/split refine） | 同上（`IndexerRefineArguments` 增两 int 字段） |
| `indexer_launch.cu:135-161`（`launch_indexer_streamed`）、`228-249`（refine）、`251-275`（refine split） | 填 `IndexerArguments`/`IndexerRefineArguments` | 复制 cache 的两 int 字段；`a.table_rows` 仍传 logical batch.table_rows（paged 用） |
| `qsa_tree16_ops.h:305-318`（`QsaTree16StreamIndexTailArgs`） | `table_rows`（logical device 指针）、index 指针 | 加 `int index_max_concurrency=0; int index_active_lanes=0;` |
| `qsa_tree16_ops.cu:863-887`（`StreamIndexKernelArgs`）、`890-1051`（`stream_index_commit_kernel`） | `table_row = a.table_rows[b]`（L899）；leaf `block = table_row*blocks_per_row + g`（L952-953），coarse `block>>2`（L1040-1047） | 用 compact 行算 `block`；`table_row` 仅此处使用；其余 raw/path/rope 读取不变 |
| `qsa_tree16_ops.cu:1053-1062`（`StreamCoarseFixupArgs`）、`1064-1102`（`stream_coarse_fixup_kernel`） | `table_row = a.table_rows[b]`（L1072）；`block = table_row*blocks_per_row+g`（L1076-1077）；`super = block>>2`；读取 `index_keys/leaf`（L1083-1085） | 用 compact 行算 `block`；其余 leaf 数据读取不变（同一 compact plane） |
| `qsa_tree16_ops.cu:1725-1767`（`qsa_tree16_stream_commit_index_tail` 填 args） | `index.table_rows = args.table_rows` 等 | 复制 `args.index_max_concurrency/index_active_lanes` 到 `StreamIndexKernelArgs` 与 `StreamCoarseFixupArgs` |
| `qsa_stream_runtime.cpp:1688-1701`（`qsa_stream_tree_commit` index stage） | `index.table_rows = args.table_rows`（logical） | 填 `index.index_max_concurrency = sl 所属 runtime 的 max_concurrency; index.index_active_lanes = runtime.index_active_lanes()`。**KV stage（L1665-1685）与 pin targets（L1646-1662）保持 logical** |
| `qsa_stream_runtime.cpp:1470-1514`（`copy_checkpoint_row_index_to`）、`1516-1555`（`_from`） | `base = row * blocks_per_row`（logical row） | 外部格式仍 logical row；内部 `index_row = qsa_compact_index_row(row, max_c, active_lanes)`，`base = index_row * blocks_per_row`；校验 `row < table_rows` 且 `qsa_index_row_valid(...)`，否则 `out_of_range`。`coarse_base=base/4` 同理 |
| `qsa_stream_runtime.cpp:1283-1346`（`visit_index_planes`/`index_snapshot_*`） | `blocks = runtime.n_blocks()`（full） | 用 **实际分配的 index blocks**（`runtime.index_blocks()`），即 `index_rows*blocks_per_row`；调试快照格式随 size 变化（见 §3.6） |
| `qsa_stream_runtime.cpp:907-960`（`qsa_stream_capacity`）、`1019-1160`（`resize_capacity` 中 `before/after`） | index bytes 用 `n_blocks_` | 用 `index_blocks_` 计算 leaf/coarse/host/device 字节；`table_rows`/`n_blocks` 仍 logical |
| `qsa_stream_runtime.cpp:704-736, 748-772, 820-842`（启动日志/`streamed_device_mib`） | index_total/coarse/leaf_host/`leaf_unit`/`coarse_unit` 用 `n_blocks_` | index 部分改用 `index_blocks_`；建议新增 `index_rows=%llu/%llu active_lanes=%u`；slot_table/total 仍 logical。`streamed_device_mib` 的 leaf/coarse 用 index blocks，`nb*(2*4)` slot table 仍 logical |
| `qsa_layer.cpp:1448-1458`（`QsaIndexerStreamCache` 构造） | 只有 keys/scales/coarse | 加两 int（来自 runtime） |
| `qsa_layer.cpp:776` / `qsa_tree16.h:145,216`（tree scratch `index_keys`） | 非 streamed tree 的 paged scratch index 平面 | **不改**（非 streamed runtime 的 paged index 仍由 block_tables 寻址；streamed tree 的 persistent index 写入走 `qsa_stream_tree_commit`） |

### 2.3 必须保持 logical row（不要误改）

- KV stream block 全局 id（host tier window/slot table、device slots、`prepare_cache.cuh:351-352`、`sparse_gqa` 的 stream KV 读取、
  `kv_stream.cu:105-441` 的 demand/pin 索引、`qsa_tree16_ops.cu:205/606/670/729/807` 的 KV/prefix/verify 寻址、
  `qsa_tree16_stream_commit_kv`（`qsa_tree16_ops.h:267-292`））。
- host-tier pin/dirty：`qsa_layer.cpp:1096-1191`（`tier->pin_blocks(globals...)` 用 logical row×blocks_per_row+g；
  `mark_dirty_global` 同）、`decode.cpp` captured pre-pin、`qsa_stream_runtime.cpp:1632-1662`（tree commit pin targets 用 logical row）。
- `qsa_head`/tail state（`QsaStateSlot` raw_keys/first_rope，`checkpoint_row_kv_*`、`replay_snapshot`）、slot table/backing、`sparse_gqa`
  的 `batch.table_rows` 语义。
- paged（非 streamed）QSA：`indexer_arguments.cuh:43-47` `key(b,g)`、`indexer.cpp:90+` 的 streamed 分支之外、`qsa_tree16_ops.cu:170-258`
  `IndexCommitKernelArgs`/`index_commit_kernel`（page-major index planes，table_row→block_tables）——全部不变。
- `QsaCacheLayout` 的 paged `q.index` 平面（streamed 时不分配，`decoder_state.cpp:152-158`）不变。

---

## 3. R4b 最小可行实现方案

### 3.1 阶段划分（建议 3 个小提交/阶段，逐步启用）

**Phase 0（纯函数 + 单测，无 GPU）**：新增 `qsa_index_layout.h`（§2.1）与 host 测试：
- 映射：C8 T2 max=8 active∈{1,2,3,4,5,6,7,8}，`row=0..15` 的 valid 集合与 compact 值；C1 max=1/pass2；loop1（passes=1）；
  `rows=passes*active`；`active==max` identity；越界/非法 lane 判定；`active=0`/`max=0` 视作 identity。
- 与已有 `qsa_active_table_rows` 的组合（`controller_mode.h:357-384`）校验 `rows = lane_slots*passes`。

**Phase 1（构造期紧凑分配 + 所有 kernel 行映射；opt-in env）**：
- `QsaStreamRuntime` 构造新增参数 `index_max_concurrency` / `index_active_lanes`（默认 0 → 推导 identity：`max=table_rows`, `active=max`；
  保持测试/其它调用不变）。`index_rows_ = qsa_compact_index_rows(table_rows, max, active)`、`index_blocks_ = index_rows_*blocks_per_row_`、
  `index_max_concurrency_`、`index_active_lanes_` 存为成员；提供 `index_rows()/index_blocks()/index_active_lanes()/index_max_concurrency()`。
- `QsaStreamLayerRuntime` 构造签名加 `std::uint64_t index_n_blocks`（默认 0→`n_blocks`，向后兼容）；将 L188-282 的 index 分配全部改用
  `index_n_blocks`（KV host pool/tier/device state 仍用 `n_blocks` 不变）；三个创建点（491/527/680）与 `build_pageable_layers` 传
  `index_blocks_`。device-resident fallback 的 index 也用紧凑尺寸（host-pin fallback 场景一般 active=max，identity）。
- `QsaPrepareStreamCache`/`QsaIndexerStreamCache`/`PrepareArguments`/`IndexerArguments`/`IndexerRefineArguments`/
  `QsaTree16StreamIndexTailArgs`/tree 内部 args 全部加 mapping（§2.2），默认 0=identity；`qsa_layer.cpp` 从 runtime 读取填写；
  `qsa_stream_runtime.cpp` tree commit 填 runtime 的 mapping；checkpoint 行 index 用映射（§2.2）。
- 初始 active lanes 来源（关键：**构造时就紧凑分配**，避免 state1 启动先 1650 后缩 206 的峰值）：
  * `DecoderStateSpec`（`decoder_state.h:43-61`）加 `std::uint32_t qsa_index_max_concurrency=0; std::uint32_t qsa_index_active_lanes=0;`
    （或 `qsa_index_geometry`），`PagedKVCacheLayout`（L63-78）同样两个字段；
  * `startup.cpp:259-270` 的 `decoder_spec` 填：`max_concurrency = plan.max_concurrency`；`active_lanes = device_state_image_slots(logical_state_slots)`
    （与 `startup.cpp:175-181` / `engine_core.h:315-320` 同源：`logical = min(max_concurrency + device_state_slots.value_or(max_concurrency), ...)`，
    `device_state_image_slots()` 在 `startup.h:49-59`，operator `NINFER_STATE_IMAGE_DEVICE_SLOTS=1` 时返回 1）；
  * `decoder_state.cpp:184-198 plan_decoder_state` 把 spec 两字段传给 `plan_cache` → 写进 `PagedKVCacheLayout`；
    `PagedKVCache` ctor（L205-255）在创建 `QsaStreamRuntime`（L252-254）时传入；MTP 缓存 `allow_streamed_qsa=false` 不受影响。
    `QsaStreamRuntime` 内部用 `index_max_concurrency_`/`index_active_lanes_` 验证 `table_rows % max_concurrency == 0`
    （否则退回 identity 并打印 warning，不抛错以免破坏独立测试）。
- 特性门：建议先加 `NINFER_QSA_COMPACT_INDEX`（默认 `0`/off，`1` 开；或仅当 `active_lanes<max_concurrency && streamed` 时自动启用，
  由 lead 决定）：off 时 `index_rows_=table_rows`、mapping 填 0（kernel identity）——保证零行为变化、可随时回退。开启后构造即紧凑。
- 日志/遥测先对齐（§3.6）。

**Phase 2（运行时 `resize_index_rows` + state-profile 集成）**：
- `QsaStreamRuntime::resize_index_rows(std::uint32_t active_lanes)`（见 §3.2/§3.3）；
  `Program::resize_qsa_stream_capacity(slots, window, active_lanes = 0)` 扩展（0=保持当前 active lanes），内部在同一 idle 事务里
  先/后调用 `runtime->resize_index_rows`；`QsaStreamResizeReport` 增 `index_rows_before/after`、`index_active_lanes_before/after`、
  `index_bytes_before/after`（device/host）。
- `engine_core.h` 集成（见 §3.4）：`state_profile_qsa_targets`/`at_target`/`growth`/`headroom`/`apply_state_profile_qsa_resize`、
  `resize_qsa_stream_capacity_checked`（加 `target_index_active_lanes` 参数与 geometry change 判定）、`apply_pending_qsa_resize` /
  WDDM pressure/recovery 传当前 active lanes；`qsa_state_profile_log_*` 打 `index_rows`。
- 观测：state 每次变化后 `[state-profile] ... index_rows=X/Y (active_lanes=L)`；`/control/state.tiers.qsa.index_rows` 等。

**Phase 3（默认启用 + 规划账目/EC）**：
- 更新 `model_instance.cpp` `[tier-plan] qsa memory` 与 host index budget 用 compact 行（§3.6），把 compact `index_device_bytes`
  计入 VRAM 预算（或至少记录并让 EC/headroom 拿到）；host 预算 `qsa_host_index_bytes` 用 compact（R4a 时省 1155 MiB host 预留）。
- GPU 门禁通过后把 `NINFER_QSA_COMPACT_INDEX` 默认改为 on（仅 streamed + active<max 时实际生效）。

### 3.2 `resize_index_rows(active_lanes)` 算法（idle、逐层 swap 迁移、先分配后释放）

前提：调用方已满足 idle 契约（`resize_qsa_stream_capacity_checked` 已 `execution_mutex_` + `queue_mutex_`、`device_.synchronize()`、
释放 retained context 与 decode/layer graphs、`cudaDeviceSynchronize`；与 `resize_capacity` 现有 slots 交换一致）。独立调用时也应
先 `cudaDeviceSynchronize`。

```
resize_index_rows(new_active_lanes):
  if !enabled(): return snapshot
  validate 1 <= new_active_lanes <= index_max_concurrency_
  old_rows = index_rows_; new_rows = passes * new_active_lanes  (passes = table_rows / max_c)
  if new_rows == old_rows: update active lanes? return snapshot (no-op)
  cudaDeviceSynchronize();  // idle contract
  for layer i in 0..layers-1:      // 逐层 swap，控制峰值
     allocate new leaf plane (keys [+scales]) with new_blocks = new_rows*blocks_per_row
        (device cudaMalloc or mapped host cudaHostAlloc per layer's existing host flags; zero it)
     if coarse enabled: allocate new coarse plane (keys+scales) with new_blocks/4; zero
     for pass p in 0..passes-1:
        for lane l in 0..min(old_active, new_active)-1:
           old_row = p*old_active + l;  new_row = p*new_active + l
           copy leaf keys  : old+old_row*blocks_per_row*per_block -> new+new_row*...
           copy leaf scales: (per_block scales per block) likewise
           copy coarse keys: old+old_row*(blocks_per_row/4)*128 -> new ...
           copy coarse scales
        (new rows corresponding to newly active lanes remain zero)
     swap layer pointers; free old planes immediately
  index_rows_ = new_rows; index_active_lanes_ = new_active_lanes
  cudaDeviceSynchronize()
  return qsa_stream_capacity(...)
```

- 拷贝用 `cudaMemcpyAsync(..., cudaMemcpyDefault, stream)`（host-mapped 与 device 指针都适用，同一流顺序）；或做一个小仓库/device
  remap kernel 逐行 copy（可选，减少 launch 数）；实现上建议逐层 `cudaMemcpyAsync` + 最终 `cudaDeviceSynchronize`，与现有 resize 的同步语义一致。
- **映射公式只用于 index row**；迁移只复制两套 active 集合交集中的行：`p*old_active+l → p*new_active+l`（l<min(old,new)）。
  例：state1→2（old_active1,new2）：old compact row0→new0，old row1(pass1 lane0)→new2；new1(pass0 lane1)、new3(pass1 lane1) 清零。
  state1→8：old0→0，old1→8；其余清零。state8→1：old0→0，old8→1；其余丢弃。
- **峰值**（device 字节；host-mapped 计入 host）：设 `T(r)=r×103.125 MiB`（C8 T2 q8 10 层），每层 `L(r)=r×10.3125 MiB`。
  逐层先分配新层、再释放旧层，峰值 = 增长 `T(new)+L(old)`；缩小 `T(old)+L(new)`；对称，例如：
  | 转换 | T(old) | T(new) | 峰值 | 增量 free 需求（相对当前 live） |
  |---|---:|---:|---:|---:|
  | state1↔2 (2↔4 rows) | 206.25 | 412.5 | 433.125 | 206.25 + L(old)=226.875 |
  | state1↔4 (2↔8) | 206.25 | 825 | 845.625 | 618.75 + 20.625=639.375 |
  | state1↔8 (2↔16) | 206.25 | 1650 | 1670.625 | 1443.75 + 20.625=1464.375 |
  | state2↔8 (4↔16) | 412.5 | 1650 | 1691.25 | 1237.5 + 41.25=1278.75 |
  | state4↔8 (8↔16) | 825 | 1650 | 1732.5 | 825 + 82.5=907.5 |
  缩小方向的峰值 > 当前 live 的部分 = `L(new)`（2→1: 20.625 MiB；8→4: 82.5 MiB），需临时 free ≥ 这一小量；正常 free≥1GiB 时无碍。
  （若实现把 leaf/coarse 分开逐块 swap，峰值略低于上表；上表为按整层估算的上界。）
- **失败回滚**：每层先分配新 plane，分配/拷贝失败时该层旧 plane 尚未释放，可直接释放半成品继续抛错；此前已 swap 的层需要反向
  迁移：从当前 new-compact 行按 `p*new_active+l → p*old_active+l` 复制回 old 几何（重新 alloc old 大小并 copy 保留行）；与
  `resize_capacity` 的 slot rollback 同风格（best-effort，失败仅打印）。预检保证 free 后分配失败概率低。
- **迁移不要触碰 KV**：host tier/device slots/tail 不动；`reset_replay_state` 不因此调用（index 是 prepare/commit 写的 authoritative
  数据，不在 replay map）。但 **graph capture 的指针 bake**：leaf/coarse 指针被 prepare/indexer/tree kernels 烘焙进图，必须在 idle 事务里
  先 `release_decode_graphs_for_memory()`+`discard_layer_graph_captures()`，resize 后 `recapture_decode_graphs_for_memory()`（现有
  `resize_qsa_stream_capacity_checked` L2801-2806/2852-2854 已做，改成 index 变更也走同一路径）。
- `resize_capacity` 的现有 slots/window 路径不改内部顺序；Program 层把 index resize 与 slots/window 合并到一次事务（见 §3.4）。
  若 index 单独调用（测试/命令），也要遵守 idle 契约。

### 3.3 预检（headroom）与峰值

在 `EngineCore::state_profile_qsa_headroom`（`engine_core.h:3229-3289`）基础上扩展：
- 输入增 `target_index_rows`；用 `CapacitySnapshot` 新字段 `index_rows` 与 `index_device_bytes/index_host_bytes`（或按 layer flags
  计算 device/host 分项）。
- 单位：`leaf_per_block_bytes = per_block + scales_per_block*4`（q8:132）；`coarse_per_leaf_block = (128+4)/4 = 33`（仅 coarse 且 bits8）；
  `index_device_per_row = blocks_per_row × layers × ((leaf_host?0:leaf_per_block) + ((coarse && !coarse_host)?33:0))`；
  `index_host_per_row` 同理用 host 标志。`index_delta_rows = target_index_rows - current.index_rows`。
- 若 growth：`index_device_need = index_delta_rows × index_device_per_row + old_layer_transient_device`（old_layer_transient ≈
  `current.index_rows × blocks_per_row × layers ... /layers` 即单层字节：rows×10.3125 MiB at C8 T2）；`need_device_bytes =
  qsa_growth_need_device_bytes(slot...) + index_device_need`（slots 与 index 同一事务同时增长时相加；若只 index 增长则保留现有 keep 逻辑，
  need=index_device_need + keep_mib）。若 shrink：不要求 keep 预检，但建议 free≥单层新字节（20.625/82.5 MiB）以免逐层 alloc 失败。
- host：`need_host_bytes = window_delta + index_host_delta + 1 GiB`（当 leaf_host/coarse_host 且行数增长；existing +1GiB safety）。
- `growth` 判定（`state_profile_qsa_growth_required`）改为 `slots_growth || window_growth || index_rows_growth`；`state_profile_qsa_gate`
  的 cooldown/settling 沿用；shrink/restore 走 `RESTORE_DWELL_MS` 路径。
- 日志 `[state-profile] QSA preflight ... target(slots=.. window=.. index_rows=..)`；`[qsa-stream] runtime resize` 增 index 行变化。

### 3.4 state-profile / WDDM 集成细节

- `state_profile_qsa_targets`（`engine_core.h:3167-3189`）：已有 `active = program->state_image_active_base_slots()`、
  `loop_capacity = state_profile_qsa_loop_capacity()`、`blocks_per_row = capacity.n_blocks/capacity.table_rows`；
  增加 `target_index_rows = min<uint64_t>(active, max_concurrency) * loop_capacity`，其中 `max_concurrency = capacity.table_rows /
  loop_capacity`（或直接读 `capacity.index_max_concurrency`）；输出参数或由调用方算。
- `at_target`（`engine_core.h:3422-3424` 与 `3497-3499`）增 `capacity.index_rows == target_index_rows`；这样 state1↔state2
  （small band 目标 slots/window 相同）也会触发 index resize；state≥3 slots/window 已 at_target 但 active_lanes 变化（3..8）同样触发。
- `apply_state_profile_qsa_resize`（L3484-3600）：调用 `resize_qsa_stream_capacity_checked(target_slots, target_window, active_lanes)`；
  成功日志加 `index_rows X -> Y`；`qsa_baseline_*` 维持 slots/window；`state_profile_qsa_last_logged_lanes_` 机制不变。
- `resize_qsa_stream_capacity_checked`（L2733-2862）：签名增 `std::uint32_t target_active_lanes = 0`；
  `qsa_geometry_change` 扩展为 `qsa_geometry_changed(slots,window,index_rows...)`（`controller_mode.h:400-406` 加字段或新 helper）；
  index 变化时也 `resources_.release_all`/日志“retained context released before QSA geometry change (… index_rows X -> Y …)”，
  再 release graphs → Program resize（slots/window/index 一次）→ recapture。
- `apply_pending_qsa_resize`（L2989-3040）/`request_qsa_pressure_resize`/WDDM recovery（约 L5852）：调用 Program resize 时传
  `active_lanes = program->state_image_active_base_slots()` 的当前值（不把 index rows 改回 full）；`WddmPressureSnapshot`（L8037-8053）
  无需存 index（按当前 active lanes 保持）。
- 独立 `Engine::resize_qsa_stream_capacity(slots, window)`（`engine.cpp:1058+`）：传给 Program 的 active_lanes 取当前
  `state_image_active_base_slots()`（0→保持 runtime 当前值），不改变 index 行除非 lanes 变了。
- `qsa_baseline_slots_/window` 初始化（L8105-8126）不需要 index。

### 3.5 启动/构造接线（避免峰值）

- `startup.cpp:175-181` 已有 `logical_state_image_slots` 与 `state_image_slots = device_state_image_slots(logical)`；`persistent_layout`
  函数内 `plan.max_concurrency` 可用。填 `decoder_spec.qsa_index_max_concurrency = plan.max_concurrency`、
  `qsa_index_active_lanes = state_image_slots`（clamp 到 max_concurrency；state override=1→1；C8 default→8；C1→1）。注意 loop passes：
  `decoder_spec.kv_table_rows = loop_kv_rows`（= max_concurrency × loop passes），runtime 用 `table_rows / max_concurrency` 得 passes。
- `plan_cache`/`PagedKVCacheLayout`/`PagedKVCache` 透传（`decoder_state.cpp:70-171, 184-198, 205-255`）；MTP cache `allow_streamed_qsa=false`
  不创建 runtime，字段忽略。
- 若启动时 active_lanes 未知/为 0 → 默认 identity（full）；`NINFER_QSA_COMPACT_INDEX=0` 时强制 full。

### 3.6 checkpoint 文件格式、快照、telemetry、规划账目

- **checkpoint 行格式保持 logical row**（LMCache/v3 sidecar 兼容）：`checkpoint_row_index_bytes` 不变；`copy_checkpoint_row_index_to/from`
  在 runtime 内做 logical→compact 转换并校验 lane 有效（inactive lane 抛 out_of_range，不静默写错行）；`checkpoint_row_kv_*` 保持 logical。
  跨 state-profile resize 的 retained checkpoint：`resize_qsa_stream_capacity_checked` 会在 geometry change（含 index rows）时
  `resources_.release_all` 释放 retained context（与现有 slots/window 变化同规则），外部 tier/LMCache 记录仍按 logical row 可恢复。
- **debug index snapshot**（`NINFER_O1_INDEX_STATE`，`index_snapshot_bytes/copy_index_snapshot_*`）：改为按**实际分配的 index blocks**
  快照（状态 8 行=1650MiB、state1 compact=206.25MiB）；若快照/恢复间 active lanes 不同，size 不匹配应拒绝（调试用，文档注明）。
- **QsaStreamCapacitySnapshot / ResizeReport / Engine state**：增
  `max_concurrency`、`index_active_lanes`、`index_rows`、`index_rows_before/after`（可选）；`index_leaf_bytes/index_coarse_bytes/
  index_device_bytes/index_host_bytes` 改为**实际分配字节**（按 `index_rows_`，并区分 host/device flags）。`Program::qsa_host_tier_bytes`
  （`program.cpp:986-1021`）的 `host_index_bytes` 用 `index_blocks`；`Program::qsa_stream_capacity`/`resize_qsa_stream_capacity` 复制新字段；
  `Engine` 转换（`engine.cpp:40-57`）、`engine.h:298-318`、`program.h:605-629` 同步。
- **启动规划账目**（`model_instance.cpp`）：
  * 先算 `startup_state_slots = device_state_image_slots(logical_state_slots)`（与 L8072-8074 同源；L8068-8071 的 logical 公式），
    `startup_active_lanes = min(max_concurrency, startup_state_slots)`；`startup_index_rows = startup_active_lanes × loop_passes`；
    `startup_index_blocks = startup_index_rows × blocks_per_row`；`[tier-plan] qsa memory`（L7928-7965）的 leaf/coarse/index_device/
    index_host 改用 `startup_index_blocks`，并在日志里同时打印 `index_rows={startup_index_rows}/{table_rows}`（full 值可另示）。
  * host 预算 `tier_input.ram.qsa_host_index_bytes`（L7913-7922）改用 `startup_index_blocks`（否则 R4a+compact 在 state1 会多预留
    1155MiB host RAM）。
  * `slot_table`/`qsa_pinned_window_bytes`/`backing_bytes` 保持 logical `qsa_n_blocks` 不变。
  * **把 compact `index_device_bytes` 计入 VRAM 预算**：目前它只是 “outside fixed” 日志（L7925-7965），不参与 solver/EC；建议
    要么在 `tier_input.vram`/reserve 中计入 compact index_device（使 EC/headroom 确定性增长），要么在 recipe/console 显式把 EC 提高
    ~1400MiB 并以 `[qsa-stream] free_after_mib` 实测兜底（见 §4/§5）。注意 `qsa_host_index_bytes` 已进入 tier ram 预算（tier_budget.h:549,622）。
- **日志**：`[qsa-stream] layers=... index_total_mib` 改为 allocated leaf bytes（`index_blocks × index_unit`），并打印
  `index_rows=%llu/%llu active_lanes=%u`；`coarse_index_total_mib` 用 allocated coarse blocks；`leaf_index_host`/`index_planes` 不变；
  `[qsa-stream] streamed_device_mib` 的 leaf/coarse 用 index_blocks；`[tier-plan] qsa memory` 同步；README/维护文档更新。

---

## 4. R4a 桥接：mapped-host leaf/coarse 对照（不改码，GPU 由 lead 安排）

### 4.1 现状能力与开关

- `host_leaf = index_coarse_enabled() && index_leaf_host_enabled()`（`qsa_stream_runtime.cpp:187`）：**仅设 `LEAF_HOST=1` 而不开 coarse 时
  leaf 仍在 device**。默认 q8 已置 `NINFER_QSA_INDEX_COARSE=1`（`model_instance.cpp:6525-6532`），故 live 只需 operator 覆盖
  `NINFER_QSA_INDEX_LEAF_HOST=1`（recipe `controller_recipe.h:624` 的 0 被 operator env 覆盖，recipe 日志会显示
  `(operator env wins)`）。`NINFER_QSA_INDEX_COARSE_HOST=1` 独立控制 coarse keys+scales。
- 分配：leaf host 用 `cudaHostAlloc(mapped)`（leaf keys + leaf scales 都 host，L192-229）；coarse host 同（L239-277）；kernels 直接读
  mapped host UVA（PCIe）。`index_planes leaf=host coarse=device` 日志（L731-736）+ `leaf_index_host=1 mapped_pinned_leaf_mib=...`（L723-726）。
- host 预算：`model_instance.cpp:7913-7921` 把 leaf_host/coarse_host 的 **full** 字节计入 `ram.qsa_host_index_bytes`（当前 full：
  leaf 1320 + coarse 330 = 1650 MiB；compact 后应改为 165+41.25=206.25，见 §3.6）。
- 写入/读取代价几何（full 表，C8 T2，10 层）：
  * leaf host：prepare 每 4-token block 写 132 B/layer（每 token 约 330 B，极低）；decode/verify indexer 的 coarse 筛选在 device，
    refine 只读 selected≤512 个候选 leaf ×132 B×10 ≈ **0.68 MB/token**（PCIe ~0.03ms + 随机读延迟）；prefill 读 leaf 只发生在 refine/候选。
  * coarse host：indexer coarse 扫描每 query 读 `ceil(visible_blocks/4)` 个 superblock ×132 B×10 layers：short 42 tok（visible 11→1
    superblock）≈1.3KB/token；108K（27K blocks→6750 superblock）≈8.9MB/token；262K（65536 blocks→16384）≈21.6MB/token（PCIe ~1ms+，
    且被 columns 放大用于 prefill/verify）→ **长上下文/prefill 预期明显代价**，仅作短上下文桥接/测量。
  * prefill 写 host leaf/coarse：每 token 每层 ~0.17KB leaf + 0.04KB coarse（10 层 ~2KB/token）→ 可忽略；主要是 coarse 读取。
- 释放：full 几何 `LEAF_HOST=1` 释放 **1320 MiB** device（粗 330 留 device）；`+COARSE_HOST=1` 再释放 330 → 1650 MiB；compact 后
  state1 对应 165/41.25/206.25。host pinned 增加相同字节（`[ctl] host memory guard`/WDDM shared pinned allowance 需检查）。

### 4.2 GPU A/B 臂（拿到 GPU 后按 lead 串行；端口/模型同 round18 约定，canonical 或 abliterated 固定）

| 臂 | 关键 env（其余同 live state1 C8 recipe：`NINFER_LOOP` 默认 autoload T2、`NINFER_STATE_IMAGE_DEVICE_SLOTS=1`、dwell/quiet=0、EC12800/16000 两档） | 预期日志/内存 | 量测 |
|---|---|---|---|
| R4a-0 基线 | 无额外 env | `index_planes leaf=device coarse=device`；`[tier-plan] qsa memory index_device=1650`；`[qsa-stream] index_total_mib=1320 coarse=330` | free_after_mib、prefill（短/108K 冷）、decode 短 42/128 + 108K cached、`[decode-gpu] mean`、WDDM |
| R4a-L | `NINFER_QSA_INDEX_LEAF_HOST=1` | `leaf_index_host=1 mapped_pinned_leaf_mib=1320.0`；`index_planes leaf=host coarse=device`；`index_device=330 index_host=1320`；free_after +~1320 | 同 R4a-0；重点 prefill 3.8–4.1k（state1）是否保持、decode gpu 变化、host pinned/空闲 |
| R4a-LC | `NINFER_QSA_INDEX_LEAF_HOST=1 NINFER_QSA_INDEX_COARSE_HOST=1` | `index_planes leaf=host coarse=host`；`index_device=0 index_host=1650`；`streamed_device_mib` 少 index；free_after +~1650 | 同上；重点长上下文 decode/108K prefill 的 coarse PCIe 代价（预期变慢，量化） |
| R4a-EC | 在 R4a-L（或 LC）上把 `NINFER_EXPERT_CACHE_MB` 从 12800 抬到 ~14000/14500（free 允许；或配合 R4b 后更高） | pool 增 ~+1800~+3000 seats；free≥~800–1200 | chat/wave decode、prefill、WDDM；验证“省下 index VRAM → EC↑”的净收益与安全边界 |
| R4a-S8 | state=8（C8 default state slots=8/DFlash2 场景）下 R4a-L/LC | full 16 行：leaf 1320 / coarse 330；free +1320/+1650 | C8 单 lane>60、DFlash2/MTP prefill/decode、WDDM；R4b 在 state8 无节省，R4a 是唯一 VRAM 杠杆 |

- 注意：R4a 不改 `qsa_stream_runtime` 代码即可执行（当前 constructor 已支持）；但 **host index budget 仍按 full 计入**，state1 下
  leaf_host=1 会多算 1155MiB host 预留（不影响正确性，可能影响 host 预算拒绝）；若先上 R4b 则需按 §3.6 收窄。
- 预期：R4a-L 是低风险桥接（短上下文几乎无损，长上下文仅 refine 候选 leaf 走 PCIe）；R4a-LC 在长上下文/prefill 预计有可见代价
  （coarse 扫描全文 superblock）；建议先 R4a-L 验证“释放 1320MiB + prefill/decode 门禁”，R4b 落地后 state1 只需搬 165MiB（compact），
  R4a 保留给 state8/full 行场景或作为 1M 类内存救命开关。

---

## 5. 实施拆分（文件清单 / 风险 / 估算）

| 工作包 | 文件 | 内容 | 风险/注意 | 估算 |
|---|---|---|---|---|
| W0 纯函数+单测 | 新 `src/ops/softmax_attention/qsa/qsa_index_layout.h`；`tests/ops/softmax_attention/qsa/test_qsa_index_layout.cpp`（+cmake） | mapping/rows/valid 纯函数；全组合测试 | 无 GPU；先定语义 | ~150 LoC + test |
| W1 构造期紧凑 + kernel 映射 | `qsa_stream_runtime.{h,cpp}`（ctor/layer ctor/fields/log/telemetry/checkpoint/tree commit）；`decoder_state.{h,cpp}`、`startup.cpp`；`include/ninfer/ops/qsa.h`；`prepare_arguments.cuh`/`prepare_kernel.cuh`/`prepare_launch.cu`；`indexer_arguments.cuh`/`indexer_score.cuh`/`indexer_refine.cuh`/`indexer_launch.cu`/`indexer.cpp`；`qsa_tree16_ops.{h,cu}`；`qsa_layer.cpp`；`model_instance.cpp`（qsa memory log/host budget）；`program.cpp`/`program.h`/`engine.cpp`/`engine.h` | 两 int 透传 + compact row；feature env `NINFER_QSA_COMPACT_INDEX`（默认 off→验证后 on）；构造即紧凑 | **绝不能误改 KV 寻址**；captured graph 参数 by-value 变化需重新 capture（本来每次启动 capture）；旧测试默认 identity | ~300–400 LoC |
| W2 resize + state-profile | `qsa_stream_runtime.{h,cpp}`（resize_index_rows/迁移/rollback）；`program.{h,cpp}`（resize_qsa_stream_capacity 扩展）；`engine_core.h`（targets/at_target/growth/headroom/apply、checked、pending/WDDM 传参）；`controller_mode.h`（geometry change helper）；`engine.h/engine.cpp`（report/state 字段） | 逐层 swap+migrate、预检、at_target 包含 index_rows、geometry change 释放 retained context+recapture | 迁移只复制 active∩new；失败回滚；slots/window/index 同一 idle 事务顺序与回滚；state1↔2（slots/window 相同）也要触发 | ~350–500 LoC |
| W3 规划账目/默认 | `model_instance.cpp`（tier-plan index_device 计入预算；host index 用 compact）、`controller_recipe`/console 如需 EC 档位、docs、console 遥测展示 | 把释放的 1443.75MiB 变成确定性 EC/headroom | 只对 streamed+state-profile 场景；非 streamed/其他模型 identity 不变；需 WDDM/EC 回归 | ~100–200 LoC |

---

## 6. 测试与门禁（实现后）

**Host/纯逻辑测试**
1. `qsa_index_layout`：C8 T2 max=8 active=1..8 的 valid 映射（row 0..15）、bijection 到 `[0,rows)`；C1/passes=1/identity；非法 lane 判定；
   `qsa_compact_index_rows` 与 `qsa_active_table_rows` 一致。
2. 现有 host 测试回归：`ninfer_qsa_eager_pin_test`（`qsa_stream_runtime.h` helper 不变）、`ninfer_qsa_stream_host_tier_test`、
   `ninfer_qsa_stream_runtime_resize_test`（若存在）、controller recipes；新增/扩展：index rows/compact helpers、checkpoint row index
   logical→compact 地址（可在 host 用 mock/小缓冲或 GPU 测试里校验）。
3. 可加 `NINFER_QSA_COMPACT_INDEX` 开关 off 时全链路字节/行为与现状 bit-exact（regression guard）。

**GPU 门禁（按 lead 串行）**
- **Bit-exact index**：
  * 同前缀下 full（`NINFER_QSA_COMPACT_INDEX=0`）与 compact（state1）的 active rows leaf keys/scales、coarse keys/scales 逐字节相等
    （可用 `NINFER_O1_INDEX_STATE` 快照或新增小测试；比较 logical row 0 & pass1 lane0 对应行）；
  * streamed indexer 输出 `block_ids/block_counts` 序列相同（`NINFER_QSA_SEL_STATS=1`/dump）；tree stream accept 后 index 与 full 相同。
- **文本/数值门禁**：24-id greedy 输出逐 token 相同；PPL golden（golden `overall 1441 0.161607 1.175399` 见 §184 记录，按当前 golden 口径）；
  短 greedy 输出 hash；MTP/DFlash2/Tree 路径（MTP exact verify 若适用）。
- **性能门禁**：state1（C8 recipe state override=1，loop T2）prefill 3.8–4.1k tok/s（短/长冷），decode 不退化（wave≈7.0–7.6ms、
  chat 基线 ±噪声），`[qsa-stream] free_after_mib` 应 +≈1444MiB（或 EC↑ 后仍保留 ≥target free≥~1000MiB），`[tier-plan] qsa memory`
  `index_device` 206.25；C8 state8 单 lane>60（DFlash2 k6/k12 路径）；state8→1→8 往返：`index_rows` 16→2→16、free/EC/WDDM 正常、
  prefill/decode 与初始对称、无 `[graph] skipped`/WDDM 异常；C1–C8 recipe 几何检查（table_rows/max_concurrency/passes/index_rows 表）。
- **State 升降对称**：state8→4→2→1（idle shrink）与 1→2→4→8（grow）循环，每步 `QsaStreamResizeReport.index_rows` = `passes×lanes`；
  retained prefix/checkpoint 在 geometry change 后被释放或恢复正确（logical row 还原）；WDDM pressure/recovery 周期中 index rows 保持当前 lanes；
  不同 state 下 `free_after` 反映 206.25/412.5/825/1650 的实际差异。
- **R4a 门禁**（§4.2）：R4a-L 下 prefill 3.8–4.1k/decode 不退化（允许小噪声）、free +1320、24-id/PPL 一致；R4a-LC 记录长上下文代价；
  host RAM pinned 余量≥安全值、无 WDDM enter/慢态。

---

## 7. 风险与未决

1. **寻址漏点**：任何仍用 logical row 写/读 compact index 的路径都会静默错读（尤其是 tree16 stream commit/coarse fixup、refine split、
   checkpoint restore、index snapshot）。对策：§2.2 清单逐项 + 全链路 bit-exact 测试 + `NINFER_QSA_COMPACT_INDEX` 默认 off 可快速回退。
2. **KV/index 混用 `table_rows` 参数**：prepare/stream tree kernel 同一 args 同时服务 KV（logical）与 index（compact）；必须只把 index
   地址式改用 compact 行，不能把 `a.table_rows` 整体替换（KV host/slot/tree prefix 会错位）。建议新增独立 `index_*` 字段而非改 table_rows。
3. **captured graph 指针烘焙**：leaf/coarse 指针与 kernel 内的 mapping 常量（by-value args）在 capture 时固定；index resize 必须释放并
   recapture 整步图（现有 idle resize 路径已具备）；不能在运行中转 resize。
4. **state1↔state2 等 slots/window 不变的 resize**：现有 state-profile `at_target` 只看 slots/window，需加 index_rows；否则 state1→2 不缩/涨。
5. **retained checkpoint/LMCache**：geometry change 释放 retained contexts（现有 slots/window 规则），外部 tier 行记录按 logical row 可恢复；
   `copy_checkpoint_row_index_from` 需拒绝 inactive lane；checkpoint 行数据本身不能按 physical/compact row 落盘（保持 logical 格式）。
6. **R4a 的 host pinned 预算/PCIe**：leaf_host 增加 mapped pinned（full 1320/compact 165MiB）计入 host budget（当前按 full，需 §3.6 修正）；
   coarse_host 长上下文/prefill 可能明显变慢；pinned 分配失败会走既有 fallback/拒绝（`cudaHostAlloc` 异常路径）。
7. **规划账目**：当前 device index 不计入 fixed/tier solver；若只改 runtime 而不改规划/EC，释放的 1444MiB 只体现为 free 余量
   （EC headroom 可慢慢涨，可能被 WDDM 上限/recipe EC 固定值卡住）；建议 W3 同时把 compact index_device 计入预算或显式调 EC 并实测。
8. **未决**：(a) 默认是否自动（streamed + active<max 即启）还是 `NINFER_QSA_COMPACT_INDEX=1` 先 opt-in——建议先 opt-in，门禁过后默认；
   (b) 初始 active lanes 取 `device_state_image_slots(logical)` 还是 runtime 首步后的实际 active（应以启动物理 slots 为准，避免启动峰值）；
   (c) `NINFER_QSA_INDEX_COARSE=0`/Q4/FP8 场景（leaf 无 coarse）下 compact 仍成立（coarse 为 0；leaf per_block 不同），表公式需按 bits 参数化；
   (d) R4a 与 R4b 先后：R4a 可立即做 GPU 对照（不改码），R4b 是结构性修复（state1 释放 1444MiB 且 state2-7 递进释放），建议并行推进、
   R4b 落地后 R4a 主要用于 state8/full 行或 1M。

---

## 8. 参考（当前 HEAD c9e9106b1 行号；并发修改时以符号为准）

- 分配：`src/models/common/text_arch/state/qsa_stream_runtime.cpp:163-290`（Layer ctor index）、`:305-339`（runtime ctor/n_blocks_）、
  `:491,527,680`（layer 创建）；`src/models/common/text_arch/state/qsa_stream_runtime.h:60-95, 228-318, 359-378`。
- 规划/接线：`src/models/common/text_arch/program/planning/startup.cpp:170-200, 259-316`；`.../planning/startup.h:49-59`；
  `src/models/common/text_arch/state/decoder_state.{h,cpp}:43-78,70-171,184-203,205-256`。
- 寻址：`src/ops/softmax_attention/qsa/prepare_kernel.cuh:42-151`、`prepare_cache.cuh:351-352`（KV logical）、
  `prepare_arguments.cuh:69-88`、`prepare_launch.cu:135-179`；`include/ninfer/ops/qsa.h:137-161,232-256`；
  `indexer_arguments.cuh:15-58`、`indexer_score.cuh:54,67,75,174`、`indexer_refine.cuh:67,136`、`indexer_launch.cu:135-275`、
  `indexer.cpp:90-160`；`qsa_tree16_ops.h:296-320`、`qsa_tree16_ops.cu:863-1102,1725-1767`；`qsa_stream_runtime.cpp:1470-1555,1571-1727`；
  `src/models/qwen3_8_flash/execution/qsa_layer.cpp:985-1000,1030-1046,1425-1458`。
- resize/state-profile：`qsa_stream_runtime.cpp:1019-1160`；`program.cpp:956-1058`；`engine_core.h:2733-2862,2919-3040,3167-3289,
  3400-3600,5625-5650`；`controller_mode.h:357-406`。
- 当前容量/预算/遥测：`model_instance.cpp:7868-7965,8044-8105,8072-8074,6525-6545`；`program.cpp:956-1021`；
  `program.h:605-639`；`engine.h:298-318`；`engine.cpp:40-57,1041-1052`；`engine_core.h:8041-8053,8105-8126`。
- 历史实测：round18 `runs_round18/s1_nospec_short/serve.log`（`index_total_mib=1320.0`，`n_blocks=1048576`，`table_rows=16`，
  `max_concurrency=8×loop2`）；`c1_histcfg_*`（`n_blocks=65536`/`131072` 对应 C1/passes 几何，`index_total_mib=82.5/165.0`、coarse 20.6/41.2）；
  `round18-qsa-compact-index` 相关 task-102/R3 遥测字段 `index_leaf/index_coarse/index_device/index_host`（`[tier-plan] qsa memory` 行）。

---

## 9. task-105 实现修订（R4b：bucket 量化 + StateImage lane 变化同路径 + 1M/W3）

> 本节是 task-104 设计在实现时按 lead/用户口径修正后的落地记录；上文 §3.2/§3.4/§3.6 中“active_lanes 精确行数”“只在
> state-profile/idle 调用 resize_index_rows”的旧建议以本节为准。源码只做 R4b compact index 的行数与寻址、对应预检/账目和
> bucket 变化时的 retained cache 失效；不改 QSA slots/window、host-tier pinned window、pageable slot table、backing file、
> SSD spill/GC/page-in、KV host residency、host RAM budget 公式与 retained checkpoint quota 语义。

### 9.1 bucket 策略（`qsa_index_layout.h`）

- 纯函数 `qsa_index_bucket_lanes(active_lanes, max_concurrency) = min(next_power_of_two(active), max_concurrency)`：
  C8 下真实 lanes 1..8 → mapped lanes（bucket）1,2,4,4,8,8,8,8；`qsa_index_bucket_rows(table_rows, max, active)` 给出
  `passes * bucket`。**所有 kernel/cache/checkpoint 的 `index_active_lanes` 参数都用 bucket，不用瞬时 lane 数**，因此
  8→7/6/5 不迁移，5→4、3→2、2→1 各迁移一次；1→8 一次按目标 bucket 分配。
- C8 T=2、q8（10 个 indexed layer）的分配与迁移触发：

  | 真实 state lanes | bucket | index_rows(262k / 1M) | 262k leaf+coarse | 1M leaf+coarse |
  |---:|---:|---:|---:|---:|
  | 1 | 1 | 2 / 2 | 165+41.25 = **206.25 MiB** | 660+165 = **825 MiB** |
  | 2 | 2 | 4 / 4 | 330+82.5 = 412.5 MiB | 1320+330 = 1650 MiB |
  | 3–4 | 4 | 8 / 8 | 660+165 = 825 MiB | 2640+660 = 3300 MiB |
  | 5–8 | 8 | 16 / 16 | 1320+330 = 1650 MiB | 5280+1320 = 6600 MiB |

  （1M = `max_context=1M`、`blocks_per_row=262144`，是 262k 的 4 倍；state1 的 leaf 660 + coarse 165 = 825 MiB，
  state1→8 的 index 净增 **5775 MiB**，加一层旧 index 迁移峰值 82.5 MiB → 预检需 **5857.5 MiB**。）
- `QsaStreamRuntime` 构造与 `resize_index_rows(active_lanes)` 均在内部调用 bucket；同 bucket 直接 no-op（不迁移、不改指针），
  跨 bucket 才逐层 allocate new → copy `p*old_bucket+lane → p*new_bucket+lane`（lane < min(old,new)）→ swap/free old；
  新 bucket 的行清零，回滚/失败语义沿用 §3.2。snapshot/日志的 `index_active_lanes` 字段是 bucket（映射参数），
  `active_table_rows` 仍是真实 StateImage 行数。

### 9.2 StateImage lane 变化的三条受控路径（不是只靠 idle）

- 用户口径：StateImage lane 的 admission-pre grow、active shrink（20s+60s 冷却、quiescent、可带 resident decode-ready
  lanes）并不等待 full idle；只有 QSA slots/window 的 state-profile resize 仍由 idle 门控。
- `Program::resize_state_image_slots(target_base_slots)` 现在在 StateImage resize 成功后调用
  `runtime->resize_index_rows(target_base_slots)`（bucket 相同则 no-op；bucket 变化才迁移）；若 index 迁移失败，
  Program 尽力把 StateImage rollback 到旧 active lanes 后再抛错，保证 lanes 与 index 平面不撕裂。
- 三条路径都已在 execution+queue（以及 resize mutex）锁内、`device_.synchronize()` 后执行：
  1. **admission-pre grow** (`try_resize_state_images_before_admission`)：现有路径在最终 grow 前
     `release_decode_graphs_for_memory()+discard_layer_graph_captures()`，随后 `resize_state_image_slots`（内含 index），
     成功后 `recapture_decode_graphs_for_memory()`；index 迁移因此发生在同一 graph-release 窗口内。失败 catch 会重新
     recapture 或转 deferred 并释放 grow priority。
  2. **active shrink** (`try_active_state_ec_shrink`)：若 `qsa_index_rows_would_change_for_lanes(target)` 为假，沿用原有
     “graphs=preserved”；若跨 bucket，则先 `release_decode_graphs_for_memory()` + `discard_layer_graph_captures()` 并令
     `expert_pool_pinned=false`，再执行 StateImage+index resize；因为 resident lanes 必须保留 StateImage，**不在本窗口
     recapture**，而是设置 `pool_graph_recapture_pending_` 交给 full-idle 的 `try_recapture_deferred_pool_graphs_idle()`
     重建在途前先 eager decode（与 active headroom growth 同一机制）。loop-active（T>1）的 active shrink 仍按原逻辑要求
     idle 路径（该路径已有 release+recapture）。
  3. **idle shrink / manual / WDDM** (`resize_state_image_slots_checked`)：原有 release_decode_graphs/discard→resize→
     recapture 窗口不变，只把 index resize 纳入 Program 的 resize；catch 时重新 recapture 或转 deferred。
- `qsa_index_rows_would_change_for_lanes()` 是 Program 的只读查询（bucket 与当前 runtime bucket 比较），供 active shrink
  在改动前决定是否需要释放/延后 recapture。kernel 侧参数重建：prepare/indexer cache 与 tree16 stream commit 每次调用从
  runtime 读取当前 `index_max_concurrency()/index_active_lanes()`（bucket）；图释放保证旧 baked args 不再执行。

### 9.3 bucket 变化的 QSA geometry epoch 与 checkpoint/LMCache/SSD

- 新增 `ResourceManager::release_retained_cache_for_geometry()`：仅在 bucket 变化的三个受控路径（idle/admission-pre/
  active shrink）调用，释放 retained owners/shared 的 checkpoint 句柄并清 index；**active owner token 保留（points 清空）**，
  `waiting_` 仍持有的句柄保留，避免破坏尚未绑定的请求；active owner 后续 capture 会在新几何发布新点。
  idle 与 admission-pre 若之后失败，缓存已按 epoch 失效是安全方向（宁可重算，不复用旧几何）。
- 外部 checkpoint / LMCache / SSD sidecar 文件格式与 logical row 不变：`copy_checkpoint_row_index_to/from` 仍在内部用
  `qsa_compact_index_row(row, max, bucket)` 映射、仅允许 bucket 内有效 lane（越界/非 bucket lane 抛 out_of_range）；
  不同 state bucket 之间恢复同一 logical row 时只写当前 bucket 的 allocated row，文件字节不变。`checkpoint_index_layer_bytes`、
  `checkpoint_row_kv_*`、SSD backing/GC 占账都不按 compact 行改尺寸（KV/SSD 仍 full n_blocks），故 SSD GC/占账不会错算。

### 9.4 1M 增长与 W3 显存预算/预检

- **admission-pre grow 预检**：新增 `state_ec_index_growth_need_device_bytes(target_lanes)`（按 bucket；返回 index 净 delta
  + 一层旧 index = 迁移峰值；同 bucket 为 0），并入该路径的 `need_bytes`（EC reclaim 目标）与 `plan_reserve`（给
  `plan_state_image_elastic` 的固定预留）；`state_ec_index_growth_need_host_bytes()` 对 leaf/coarse host 的 R4a 标志
  按同一公式检查 `available_physical >= need + 1 GiB`，不足 defer。C8 T=2 q8 的 index 迁移峰值（不含 StateImage/图）：
  - 262k：1→2(bucket1→2) 226.875 MiB；2→3/4(bucket2→4) 453.75 MiB；4→5..8(bucket4→8) 907.5 MiB；1→8 直接 1464.375 MiB。
  - 1M：1→2 907.5 MiB；2→3/4 1815 MiB；4→5..8 3630 MiB；1→8 直接 **5857.5 MiB**（5775 delta + 82.5 old layer）。
- **state-profile headroom**：`state_profile_qsa_headroom` 的 `target_index_rows` 也按 bucket 计算；slots 与 index 同次
  grow 时 `need_device = slot_need + index_need`，仅 index grow 时 `need_device = index_need + keep`；index shrink 要求
  free ≥ 新 geometry 的单层 index device 字节（262k 约 20.6/82.5 MiB，1M 相应 4 倍）。host 侧 `window_delta +
  index_host_delta + 1 GiB`。
- **W3 planner**：`[tier-plan] qsa memory` 已按 compact bucket 计算 leaf/coarse/device/host 字节；compact 启用时把
  `compact index_device_bytes`（含 1M 的 825..6600 MiB）作为固定项加入 `VramTierFacts.other_fixed_bytes`（`[tier-plan]
  qsa compact index priced into VRAM fixed: ...`），由 `solve_vram_tier` 的 EC/KV/reversed-band 顺序统一扣减/定价；
  **不会**因为 compact 释放 VRAM 而绕开 solver 抬高 EC，也不会改 QSA slots/window 或 KV/QSA staging/WDDM reserve 的
  控制器语义（显式 EC 仍可能被既定 `tier-gate` 规则降到 ceiling，自动 EC 只拿 solver 剩余）。host
  `tier_input.ram.qsa_host_index_bytes` 按 compact `qsa_index_blocks` 计（leaf/coarse host 时 262k state1 206.25 MiB、
  1M state1 825 MiB），slot_table/window/backing 仍按 logical full `qsa_n_blocks`。默认 full（env 关）的路径保持既有
  accounting/行为，不变。
- 1M 下 runtime 的所有尺寸（leaf 128B+scale、coarse 128B+scale、index_rows/bytes、growth peak）由 `blocks_per_row`
  线性推导，host 纯函数已断言 825/1650/3300/6600 MiB 与 5857.5 MiB 峰值；不依赖 262k 常量。

### 9.5 实现文件与开关

- 开关：`NINFER_QSA_INDEX_COMPACT_ROWS=1`（默认未设/`0` = full rows，零行为变化；构造时读取 runtime/startup/model_instance
  同一 helper）。运行时与 startup 的 bucket、日志、planner 账目都 gate 在同一开关；coarse 要求 `blocks_per_row % 4 == 0`，
  不满足时 runtime/model_instance 都回退 full 并打印 `compact_index=0`。
- 主要改动：
  - 新 `src/ops/softmax_attention/qsa/qsa_index_layout.h`（bucket/映射/valid/base/scaled/growth need + env helper）。
  - `qsa_stream_runtime.{h,cpp}`：构造 bucket 几何、`resize_index_rows`（逐层迁移/回滚）、snapshot/log/checkpoint/snapshot/bytes。
  - prepare/indexer/tree16/qsa.h/qsa_layer.cpp：index 平面 compact block；KV stream/pin/tree prefix/paged commit 保持 logical。
  - `program.{h,cpp}`：`resize_state_image_slots` 联动 index；`qsa_index_rows_would_change_for_lanes`；report/before-after 字段；
    `qsa_host_tier_bytes` compact。
  - `engine_core.h`：admission-pre grow 预检/EC reclaim/index host 检查；active shrink 跨 bucket 释放图+延后 recapture；
    idle checked 的失败 recapture；state-profile targets/at_target/growth/headroom bucket；日志 index_rows。
  - `resource_manager.h`：`release_retained_cache_for_geometry`（active/waiting 保留）。
  - `model_instance.cpp`：`[tier-plan] qsa memory` compact 行/字节、host index budget、compact device index 计入 VRAM fixed。
  - tests：新 `tests/ops/softmax_attention/qsa/test_qsa_index_layout.cpp`（host-only，262k+1M 数值、bucket ladder、checkpoint
    base/越界、cache 默认字段、headroom/growth 公式；已 PASS）；现有 host 测试全部 PASS。

### 9.6 task-105 GPU 门禁（本轮不跑 GPU，由 lead 统一 A/B）

- C8 262k：state1 **1→8 admission-pre grow（有排队请求，不等 full idle；含 resident 请求若现有状态机允许）**：
  观察 `admission-pre grow`、`runtime index resize rows 2→16`、无 OOM/WDDM、queue 等待、bit-exact index/output、
  free/EC planner 结果；8→1 **active shrink（resident/low-demand、20s+60s 冷却）** 在跨 bucket 点（8→5→4、3→2、2→1）
  观察 `graphs=released(recapture deferred)`、`index_rows 16→8→4→2`、下一次 idle `deferred pool-graph recapture completed`、
  eager 期间 decode 正确；idle shrink/manual 8→1 走 release+recapture，`index_rows 16→2`、retained checkpoint/prefix 已失效。
- 运行中带 resident lanes：1→8、8→1、以及 5↔4/4↔3/3↔2/2↔1 各跨/不跨 bucket 边界；每步 `index_rows=passes*bucket`、
  `mapped_lanes` 正确、无越界/冲突、24-id/PPL bit-exact、prefill 3.8–4.1k、decode 不退化、队列等待可接受。
- C8×1M：启动（compact 825 MiB at state1 / 6600 at state8）、state 1→8 grow（index 峰值 5857.5 MiB + StateImage/图/工作区）、
  长 prefill/长上下文不退化、无 WDDM/OOM；`[tier-plan] qsa memory index_rows=...` 与 `index_device=`/`priced into VRAM fixed`
  对账；EC 由 controller/tier plan 决定，不盲目抬高。
- checkpoint/LMCache：同 logical row 在 state1/2/4/8 bucket 间保存再恢复（有效 lane 正确、无效 lane 拒绝）、外部文件不变；
  bucket 变化后旧 retained prefix 不命中、prefix cache 重算正确；SSD backing log/page-in/GC 账目与 full 几何一致。

### 9.7 首次 GPU 实测后的修复（compact=1）与自查

- **DFlash2 投机 capture 崩溃（P0）根因**：capture/warm 的 representative KV 行由
  `reserve_capture_rows` 从 execution `free_rows()` 取；state1 compact bucket=1 时 index 仅 2 行
  （pass0 lane0 + pass1 lane0），但 DFlash2 eager warm 按 `batch=1..max_concurrency` 运行 Forward/Finish
  （pack drafter 每个 batch 绑定新 seq），Finish 的 representative `text_kv_table_rows=0..7` 使 width>1
  batch 的 prepare/indexer 用 `qsa_compact_index_row(row,8,1)` 写到 compact row 2..7（越过 2 行 index 分配）；
  `slots=32768/window=131072` 时该越界落到未映射页 → `cudaErrorIllegalAddress`。小 window 首次启动可能
  未落在未映射页（或未触达越界 batch），slots growth 后 recapture 的地址布局变化使其必现。
  - 修复：当 text PagedKVCache 的 streamed QSA compact 开启时，`reserve_capture_rows` 只保留
    pass0 且 lane < bucket 的空闲 execution row（`row < index_max_concurrency && row < index_bucket_lanes`），
    并定义 `capture_batch_limit = min(max_concurrency, text_capture_rows.size())`；ordinary capture 循环、
    DFlash2 Forward/Finish eager warm、MTP Round capture、DFlash2 Finish capture 循环全部以
    `capture_batch_limit` 为上界（DFlash Finish 另受 `finish_batch_limit` 限制）。state lane grow 跨
    bucket 时走既有 release/recapture（admission-pre/idle）或 active shrink 的 deferred recapture，新 bucket 下
    再捕获更大 batch；bucket 未变的 6→8 由 admission-pre grow 的既有无条件 recapture 重新捕获（可用 free 行
    不足时该 batch 保持 eager 直到 idle recapture，不触碰 live row）。state1 启动只捕获 batch1 graphs，
    后续 state bucket 变大时自动补捕；pack drafter 未预热 sequence 仍支持首次使用时 lazy capture。
- **compact 路径开销**：把 `qsa_compact_index_row` 对 C1..C16 的 stride 改成移位/掩码（其他 stride 保留
  通用除法），并在 indexer score/refine 把 `index_row_base(table_row)` 提到 job/column 级，内层每个 key
  block/candidate 只做 `row_base + g/leaf` 加法（BF16 streamed score 的 `key_at` 也改用 hoisted base）。
  因此 compact 内层循环比 full 的 `table_row * blocks_per_row + g` 还少一次乘法；5–8% 的 prefill/decode
  差异更可能是 run 噪声，需同 build A/B 复测确认。
- **state grow preflight 对账（v8b grow 日志）**：active=2→8、C8 T=2 q8 时
  `need = 2022.75 MiB = StateImage 6×124 MiB (744) + index bucket2→8 峰值 1278.75 (delta 1237.5 + 一层旧
  index 41.25)`，对应日志 `need=2121007104`；`reserve=1414 MiB` 是 StateImage grow reserve（plan_reserve），
  index 峰值已计入 need 而非 reserve。S1 的 pool floor=12782 MiB（startup baseline，既有 policy）不允许把 EC
  再回收，因此当 `free(3272.5) < need(2022.75)+reserve(1414)` 时约 164 MiB 的缺口会使 8 并发 grow defer；
  降至 target=6 时 need=1774.75 MiB 即可通过，并完成 index rows 4→16（bucket 2→8）与 recapture。这是
  S1 固定基线 + 安全 reserve 的预期安全侧行为（不 OOM/WDDM，最终 lanes/bucket 一致）；没有改 S1 floor 或
  EC/QSA 控制器语义，延迟评估留给 lead 结合 A/B 决定是否另开策略任务。
- **1M 自查**：`blocks_per_row=262144` 且 `blocks_per_row % 4 == 0`，prepare 的
  `block = compact_row*262144 + g`、coarse `block>>2`、indexer score/refine 的 `row_base+g`、tree16 stream
  commit/coarse fixup 全部 64-bit 计算；compact rows/bucket 线性扩展为 state1 825 / state2 1650 /
  state3-4 3300 / state5-8 6600 MiB，state grow 峰值 helper 在 host 测试断言 5857.5 MiB（1→8）与
  3630 MiB（state4→8），预检公式与 262k 共用同一函数；merged prefill 的 table_rows 仍是 logical row
  （lane<actual<=bucket），tree16 stream commit/coarse fixup 用 runtime bucket，KV/prefix/paged 保持 logical。
