# Tree-16 verify 矩形 trim — QSA tree verify / stream commit 支持与 scratch 容量复用（Round 14，task-89）

- 工作树：`H:\TeleAgentWorks\perf-regress`（HEAD `d51a2539f`；与其他 agent 的改动同树，本文件只描述本 task 的
  7 个文件）。未 commit、未跑 GPU、未做 MSVC 整体构建（lead 负责）。
- 写范围（本 task 实际改动）：
  - `src/ops/softmax_attention/qsa/qsa_tree16.h`（+102：新增 host 侧 scratch 布局规划器）
  - `src/ops/softmax_attention/qsa/qsa_tree16_ops.cu`（acquire 改为容量复用，重算 view 偏移）
  - `src/ops/softmax_attention/qsa/qsa_tree16_ops.h`（注释：容量复用/active W 契约）
  - `src/models/common/text_arch/state/qsa_stream_runtime.h` / `.cpp`（仅注释：args.columns = active W）
  - `src/models/qwen3_8_flash/execution/qsa_layer.cpp`（仅注释：tree 分支全链路按 width=W 参数化）
  - `tests/ops/softmax_attention/qsa/test_qsa_tree16.cpp`（+trimmed_width_cases/scratch_layout_cases）
- **不改 kernel**（qsa_tree16_ops.cu 的 CUDA kernel 全部未改；只改 host 侧 scratch 获取逻辑与其布局函数）。
- 未碰：`draft.cpp`、`decode.cpp`、`text.cpp`、`gdn_*`（dflash-tree/其他 owner 并行改动，见其各自文档）。

## 1. 背景与契约

`NINFER_DF2_TREE16_TRIM`（opt-in，默认 off）在 batch == 1、Tree-16 CAL+EV 时把 verify 矩形宽度从
草案宽度 `width = k+1`（≤16）裁成 `W = T`（EV 选出的树节点数，T < k+1；可能逐轮变化）。dflash-tree 的
draft.cpp 侧负责：gate/EV 选 T、`Tree16AttentionBinding.columns = T`、`frame.valid_columns = T`、
verify 输入/输出矩形按 W 构造、`qsa_stream_tree_commit` 的 `args.columns = W` 与 path 按 W 行 stride
（batch=1 时 path 只有一行，`path[0*W+k] == path[k]`），BF16 tree KV 层 stride 仍按容量 `width` 计算。
QSA 侧（本 task）必须保证 W < k+1（含 W=1..16）时 tree verify 与 stream accept commit 全链路自洽，并且
W 逐轮变化不再触发 `qsa_tree16_acquire_scratch` 的 `cudaFree + cudaMalloc`（cudaFree 同步、每轮抖动）。

## 2. qsa_layer.cpp tree verify 分支核对（无功能改动，只加注释）

`qsa_mix` 的 `width = active_sequence_width_`（batch 绑定）即 `tb.columns`；入口校验
（qsa_layer.cpp:293-298）要求 `tb.columns == active_sequence_width_` 且 `tb.columns * tb.batch == T`，
所以 trim 时 `width == W == T` 直接进入后续计算。逐项核对（行号为当前文件）：

| 位置 | 核对结果 |
|---|---|
| 285-299 入口校验；474-478 几何限制 | `width <= 16`、`batch <= 8`，不假定 width == k+1 |
| 546-556 元数据校验 | `live_host[b] <= width`；trim 时 live=T=W → 等号通过；`max_logical_pages` 用 `base + width` |
| 574-577 `qsa_tree16_acquire_scratch(layers, width, batch, ...)` | 传 active W；view.columns=W（见 §3） |
| 591-620 块表/stage_positions | 表宽 `max_logical_pages`，`stage_positions` 尺寸 `width*batch`；非 streamed 页映射遍历 `lp*64 < base+width`（W≤16<64 仍最多跨 2 页） |
| 621-668 上传 + meta cache | 上传字节由 host vector 尺寸（width）决定；`payload.width = width`；`meta_hit` 的 key 含 width 且要求 `fidx > last`（每轮首层既非命中，W 变化也不会误用旧值）；`scratch_match` 需 `meta_hit` 且 scratch 指针/`logical_pages`/`table_rows_cap` 一致，W 变化或指针变化都会重传 |
| 670-750 streamed prefix copy | 只用 `base`、`pages_per_row`（streamed 固定为 `(visible_limit+63)/64`）、scratch 页指针，与 W 无关 |
| 752-798 scratch Tensor 视图 | `scratch_k/v {D,64,kv_heads,pages}` 与 W 无关；`scratch_table {max_logical_pages, table_rows}`；`scratch_positions {width,batch}`；`scratch_records_raw {128,width,batch}` / `rope {3,width,batch}` 用 `scratch.raw_layer_bytes/rope_layer_bytes`（来自 view，随 W） |
| 803-805 `ops::qsa_prepare` | `scratch_batch{scratch_positions, valid_columns, kv_table_rows}`；`valid_columns` 由 draft 绑定为 W 列（device 值必须 = W，否则 prepare 的 valid 掩码会多写/少写——见 §6 风险） |
| 809-833 gather | `gather.columns = width`；输出布局 `[head_dim, kv_heads, col]`，前 W 列连续；`fidx*stride` 仍按容量 stride（draft 侧） |
| 839-909 attention | `attention {D,query_hd,width,batch}`；masked kernel 的 `columns = width`；`tr.visible/valid_nodes/cache_positions` 由 frame 按 W 列构造（visible 位只在 [0,W) 有效）；`attn_logical_pages`/block table 与 W 无关 |
| 911-933 gate/output 投影 | `T = width*batch`；`attention.view({head_dim,query_hd,T})`、`qsa.attention.view({query_w,T})` 用 aggregate T → 输出矩形随 W 缩小（这正是 trim 的收益） |
| 934-963 诊断日志 | `width` 打印为 `columns=W`（`[qsa-tree-t]`/`[qsa-tree16]`），便于 GPU 验证 |

结论：tree verify 分支所有尺寸都来自 `width`（或从 `width` 派生的 T/`scratch.*_bytes`），不存在
`width == k+1` 或 `columns == 16` 的硬编码；W < k+1 无需功能修改。唯一需要的是 scratch 获取端支持
W 变化而不重分配（§3）。

## 3. qsa_tree16_acquire_scratch：容量复用（核心改动）

### 3.1 共享布局规划器（qsa_tree16.h）

新增纯 host `qsa_tree16_scratch_layout(layers, columns, batch, head_dim, kv_heads, logical_pages,
table_rows_cap, pages_per_row, storage, QsaTree16ScratchLayout&)`：校验与原来相同的几何范围，按原顺序
（K pages → V pages → K scales → V scales → index keys → block tables → stage positions → offsets_zero →
base_positions → raw records → rope records → rk4v4 kv_stage），256 字节对齐，算出各区域偏移、
`total_bytes`、`raw_layer_bytes`（128·columns·batch·2）、`rope_layer_bytes`（3·columns·batch·4）、
`kv_stage_layer_bytes`（rk4v4：batch·kv_heads·columns·272）、`pages`。`qsa_tree16_ops.cu` 的 acquire 和
host 测试共用这一份数学（单一事实源）；`align256` 随之从 ops.cu 删除。ops.cu 顶部新增
`static_assert(kTreeColumns == kQsaTree16MaxColumns)`。

### 3.2 acquire 新策略（qsa_tree16_ops.cu:1117-1221）

```
layout        = plan(layers, columns=W, ...)
capacity      = plan(layers, columns=kQsaTree16MaxColumns=16, ...)   // 同 storage/head/batch/pages/table
holder.mutex:
  compatible = holder.allocation != nullptr && holder.view.head_dim == head_dim &&
               holder.view.kv_heads == kv_heads && holder.view.storage == storage
  if (!compatible || holder.allocation_bytes < capacity.total_bytes):
      cudaFree(old); cudaMalloc(&alloc, capacity.total_bytes); holder.allocation_bytes = capacity.total_bytes;
      reset holder.meta[] (与原 realloc 行为一致)
  // 否则复用同一分配（不 cudaFree/cudaMalloc、不同步）
  base = holder.allocation; 依据 layout 重新计算 view 的所有指针/偏移/layer 字节/几何字段
  holder.view = view（含 columns = W）
```

要点/理由：
- **容量按最大宽度（16 列）预留**：trim 每轮 W 在 [1,16] 变化；W 只影响 positions/raw/rope/kv_stage 等
  随列数变化的区域（以及其 256 对齐后的后续偏移），`total(W) <= total(16)`（测试已固化单调性）。所以
  第一次分配（或其它几何变化后）即按 16 列容量分配，**任何后续 W 变化都命中复用**，不需要“先按小 W
  分配再增长 realloc”。
- **兼容性门槛**：只有 storage / head_dim / kv_heads 变化（或容量不足）才 realloc；其余几何字段
  （layers、batch、pages_per_row、logical_pages、table_rows_cap，以及 columns=W）变化时，只要 held 容量
  足够，就重算全部偏移并覆盖 view。注意 offsets 可能在复用中整体重排（例如 batch=8、W 跨过 256 对齐
  时 offsets_zero/base_positions 后移），但 view 的每个指针都重新赋值、holder.view 整体替换，旧指针
  不会被保留。
- **meta 逻辑**：`TreeLayerMeta` 是 host 指针（权重/norm/rope 常量）不指向 scratch 字节，容量复用不
  使其失效；`holder.meta` 仅在 realloc 时清空（保持原行为）。每层 verify 仍调用
  `qsa_tree16_record_layer_meta(fidx, ...)`，commit 的 index/tail 从 `holder.meta[layer]` 读取，无变化。
- **`qsa_tree16_stream_info().columns`** 返回 `holder.view.columns` = 最近一次 acquire 的 W，故
  `qsa_stream_tree_commit` 的 `args.columns == info.columns` 校验直接跟随 active W。
- **stream 语义**：同一分配在后续 round 被重写；QSA tree verify/accept 都在同一 stream 上按序执行，
  上一轮使用 scratch 的 kernel 先于下一轮写入；此前 `cudaFree` 的隐式同步取消后仍由 stream 顺序保证
  正确。不过这也意味着 scratch 与之前一样是“单次 verify 在飞”的全局资源（mutex 只保护 host 状态），
  若未来多 stream 并发使用 QSA tree scratch 需要另行处理（现状不变）。
- 复用后仍每轮做一次 scratch 表上传（block table/stage_positions/base_positions/offsets_zero，由
  qsa_layer meta round cache 控制，每轮首层一次）+ 每轮一次元数据 D2H+sync（round ordinal 语义），
  与 W 是否变化无关——这部分是 round 级开销，已由 round 10 的 cache 固定为每轮 1 次，不在 W 变化时额外增加。

## 4. qsa_stream_tree_commit 核对（无功能改动，仅注释）

- `args.columns` 契约：= active verify width W；`info.columns` = `holder.view.columns` = W；helper 的
  `args.columns == info.columns` 校验通过。
- 元数据 cache（round 10）key 含 `payload.columns == args.columns`，且在 round 内按 layer ordinal 命中、
  新 round 首层重载：W 变化时同 round 内不变，跨 round 自然重载；`targets` 由 base+0..count-1 派生，
  `count <= args.columns (=W)` 的校验正确（trim 后 accepted 不会超过 W）。
- 内核寻址（qsa_tree16_ops.cu，未改）：
  - `stream_commit_kv_kernel`：`col = path[b*a.columns + k]`（batch=1 时即 path[k]，与列数无关）；
    `count = counts[b]`（≤ W）；BF16 读 `k_columns[b][(h + kv_heads*col)*256 + d]`（列 stride 与
    `columns` 无关，前 W 列连续）；rk4v4 读 `kv_stage[(b*kv_heads+h)*columns + col]`，`columns` 取
    `scratch.columns = W`，与 gather 写入用同一 W。
  - `stream_index_commit_kernel` / `tail_commit_kernel` / coarse fixup：`columns = scratch.columns = W`，
    `raw_batch = columns*128`、`path[b*columns+k]`、raw/rope 偏移按 columns 计算，全部与 acquire/gather 的
    W 一致。
- 因此 trim 只需 draft.cpp 将 `args.columns = W`、path 用 W 行 stride（batch=1 连续）；helper 与 kernel
  不需要改动。

## 5. 测试

- `tests/ops/softmax_attention/qsa/test_qsa_tree16.cpp` 扩展（host，无 GPU）：
  - `trimmed_width_cases`：W ∈ {1,2,3,4,6,8,13,16}，`columns = T = W` 无 tail 的链式 frame：
    validate（含 base+T 容量边界：`base+T` 通过、`base+T-1` 报 CapacityExceeded，验证容量检查跟 T=W
    而不是未 trim 宽度）、build_plan（columns/T/base/staging_cell/chain_columns）、dense-subset 边界
    （base+T == 4*S 在内、+1 在外）、dense 参考==chain 参考、全 block 选择 remap==dense cells、sparse 参考
    ==dense cells、commit plan 全宽接受路径（accepted=W、mask=(1<<W)-1、source/dest=base+k）与前缀接受；
    另加混合形状 W=8、T=5（tail 列 inert、tail 列不可接受、非恒等路径 0,3,4 的 apply_commit 逐格核对）。
  - `scratch_layout_cases`：BF16/rk4v4 × {非 streamed、streamed shadow（pages_per_row=32/logical_pages=32）、
    batch=8} 几何下 W=1..16：布局合法、偏移 256 对齐且在 total 内、各区域按原顺序不重叠、raw/rope/
    kv_stage layer 字节随 W 正确、total 随 W 单调、与列无关的页区偏移不随 W 变、**`total(W) <= total(16)`
    （容量复用前提）**；非法几何（layers/columns/batch/head_dim/kv_heads/logical_pages/table_rows_cap/
    pages_per_row 越界、Int8Group64 storage）返回 false 且清零输出。实际 `cudaMalloc/cudaFree` 复用与
    view 指针更新是 GPU 侧行为，host 测试不可覆盖（已在注释标注）。
  - 编译/运行（g++ 13 / MinGW）：
    `g++ -std=c++20 -O2 -Wall -Wextra -I src -I include tests/ops/softmax_attention/qsa/test_qsa_tree16.cpp -o test_qsa_tree16`
    → 编译 0 警告，运行 **OK qsa_tree16 (…; task-89 trimmed W<16 frame/plan/remap/reference/commit; scratch layout capacity reuse)**。
- 其它检查：
  - `g++ -std=c++20 -fsyntax-only`（含 CUDA include path）`qsa_layer.cpp`、`qsa_stream_runtime.cpp` → 0 error。
  - 单文件 nvcc 编译检查（非 MSVC 整体构建）：`nvcc -std=c++20 -arch=sm_89 ... -c qsa_tree16_ops.cu` → exit 0
    （仅 C4819 代码页警告），生成 obj 确认通过。
  - `git diff --check`（本 task 文件）→ 0。

## 6. 限制与风险点

- **batch == 1 限制**：trim 只在 batch==1 下启用。path 用 `a.columns` 作为行 stride；batch>1 时若 columns
  从 k+1 改小，path 行 stride 必须仍为原容量宽度（或所有相关 kernel/数组一起改），因此 draft.cpp 的 gate
  必须保持 batch>1 不 trim（dflash-tree 负责）；本 task 未为 batch>1 做 path stride 兼容。
- **draft.cpp 前置条件**（dflash-tree）：`Tree16AttentionBinding.columns = T = W`；`frame.valid_columns`
  device/host 值均为 W（`qsa_prepare` 的 `valid_columns` 来自它）；`valid_nodes` = T = W；树 frame 的
  `cache_positions/rope_positions/visible` 按 W 列构造（visible 位 < W）；`qsa_stream_tree_commit` 的
  `args.columns = W`、path 按 W 列构造（batch=1）；tree KV 层 stride 仍按容量 `width`（gather 写入前 W 列
  连续、draft 的 per-layer 指针偏移用容量 stride，二者兼容）；`qsa_tree16_stream_info().columns` 用于
  helper 校验。
- **W 范围**：1..16；EV 实际一般取 ≥2，但 W=1（仅 root）在 host 测试覆盖且各 kernel 接受 columns≥1。
- **每轮仍有的固定开销**：meta 元数据 D2H+sync 每轮 1 次、scratch 表上传每轮一次（round ordinal 语义，
  与 W 变化无关）；本 task 不消除这些（round 10 已从每层降为每轮）。若 lead GPU 实测 EV 每轮都变 W 且
  想进一步省，可考虑让 meta cache 在跨 round 且 key（frame 指针/base/live/table rows）不变时复用——
  但 base/live 每轮通常变，收益有限且风险高，本轮未做。
- **显存**：容量按 16 列预留，较“恰好按 W 分配”多出列相关区域（非 streamed：kv_stage 每层
  batch·kv_heads·(16-W)·272 B；raw/rope 每层 128·(16-W)·batch·2 + 3·(16-W)·batch·4 B；40 层、bf16
  kv_heads=2 时 kv_stage 增量 ≤ ~348 KiB，raw/rope 增量 ≤ ~80 KiB；streamed 时 pages/index 等大区不变）。
- **ptr 缓存失效**：qsa_layer 的 `scratch_match` 比较 block_tables/stage_positions/base_positions/
  offsets_zero 指针；复用中若这些偏移变化（例如 batch=8、W 对齐变化），指针变化会触发重传；即使指针相同，
  新 round 的 ordinal 重置也会让 meta_hit=false，所以不会跨 round 跳过上传。commit helper 的 cache key 含
  `info.base_positions` 指针与 columns。
- 未跑 GPU：`cudaMalloc` 复用分支与 view 重算只在 host 通过布局函数与代码审查验证；建议 lead 先做简单
  GPU 冒烟（见 §7）。

## 7. Lead GPU A/B 建议

1. 构建（lead）：`ninfer_ops`（qsa_tree16_ops.cu）+ `ninfer_model_runtime`（qsa_layer.cpp、
   qsa_stream_runtime.cpp）+ serve；本 task 无 kernel 变更，但请确认 dflash-tree 的 draft.cpp trim gate 与
   本 task 文件同一构建。
2. 短 greedy 42/128 d12（Tree-16 CAL+EV，batch=1）：
   - `NINFER_DF2_TREE16_TRIM=0`（默认，W=k+1）vs `NINFER_DF2_TREE16_TRIM=1`（W=T）：
     `NINFER_DFLASH_TIMING=1` 看 verify_ms/draft_ms/accept_ms 与 CSV 的 width 列（trim 后应见 width=T<k+1）；
     `NINFER_DF2_TREE16_PROBE=1` 看 `[tree16] rows=.. budget=.. T=.. spine=..` 与每轮 T 变化；
     `NINFER_QSA_TREE_TIMING=1` 看 `[qsa-tree-t] ... width=W ... meta_reused=..`（每轮首个 indexed layer
     meta_reused=0/其余=1；trim 后 columns 日志应等于 W）与 `[qsa-tree16] ... columns=W`。
   - 正确性：TRIM=1 的 accept 率/tokens per round 应与同 T 的非 trim 语义一致（接受路径只按 EV 选的 T 个
     节点）；对比 TRIM=0 看总 tok/s 是否上升（verify 矩形更小、attention/prepare/gather/输出投影都按 W）。
   - scratch 抖动：用 `NINFER_QSA_SYNC=1` 或简单 profiler/nsys 观察 trim=1 下每轮不再出现 cudaFree；
     也可在 W 逐轮变化（EV 选不同 T）的 prompt 上测首轮后延迟方差。
3. batch>1 / 长上下文：trim gate 应保持 off（dflash-tree 负责）；确认 `NINFER_DF2_TREE16_TRIM=1` 下
   batch>1 与 base+T > 4S 的轮仍走链/未 trim（无行为变化）。
4. 回归：默认 `NINFER_DF2_TREE16_TRIM=0` 时 acquire 几何与 W=k+1 仍用同一分配（首轮按 16 列容量分配，
   view 按 W=k+1 布局；行为等价、仅分配字节略大），长上下文/链路径不受影响；`ninfer_tree16_*` 等 host
   测试与 `test_qsa_tree16` 均应通过。
