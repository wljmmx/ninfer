# Qwen4-35B 独立 4 lane 的精确 KV 流式设计（2026-12-15 round 19 起步）

目标：RTX 4090 24GB、模型精度不变、4 条互不相同长文，c=4 / max_context=262k / no-MTP，
per-lane decode ≥120–180、prefill ≥6k、长时间稳定。前缀合并复用（commit 49a74733a）只服务共享前缀，
对独立提示无效；独立 prompt 的 K/V 不能去重，只能做**存储层分页流式复用**：全量 K/V 保存在
pinned host RAM，显存只保留一个小型设备页池，每步把 QSA indexer 选中的页从 host 上传到复用的
设备 slot（Strata `kv_stream.hpp`/`--kv-resident` 的模型）。

## 1. 关键测量：64-token 页粒度不可行，必须 4-token block 粒度

用本轮新增的 `NINFER_QSA_SELECTION_DUMP=<dir>` + `NINFER_QSA_DUMP_LAYER=0`（q4native，6,818-token
wikitext 实际 prompt，chunk2048）导出 `block_ids` [512,T] 与 `block_counts` [T]（layer0，最后一个
prefill chunk / decode step）：QSA 每 query 选 **512 个 4-token block**（2048 tokens）。
- T=672（最后 prefill chunk，context 1703 blocks = 6808 tokens = 106 个 64-token 页）：unique
  selected blocks 512，**unique 64-token pages 101 / 106（95.2%）**。
- T=1（decode 步）：unique blocks 512，**unique pages 72 / 72（100%）**。
- 另一个 T=486 行：512 blocks，72/72 页（100%）。
所以按现有 64-token `kPagedKVPageSize` 做“只上传选中页”几乎要上传全部 KV 页；84k context 下
每步每 lane 约 1.5 GiB 页面，完全不可能达到 120 tok/s。**必须把设备池搬到 4-token block 粒度**
（与 Strata 一致：`kv_stream` 的 page = 4 cells = one indexer block）。

按 4-token block 计（本模型 main KV page group 348,160B/64 tokens → 每 block 跨 10 个 QSA 层的
K/V 约 21,760B）：512 blocks × 21,760B ≈ **11.1 MB/query/step**；4 lane ≈ **44.6 MB/step**。
目标 per-lane 120–180 tok/s 对应每步 5.5–8.3 ms；PCIe 4.0 x16 实测约 16–20 GB/s 时传输占
2.2–2.8 ms，加上 QSA attention 与调度，理论上有机会落在目标区间——这是唯一可行的精确路线。

（当前 dump 是诊断用：`src/models/qwen3_8_flash/execution/qsa_layer.cpp` 在 `qsa_indexer` 后、
`qsa_sparse_gqa` 前调用 `qsa_dump_tensor`，只在 `NINFER_QSA_SELECTION_DUMP` 设置时动作，不影响
正常路径。结果：`block_ids_layer0_T*.bin` / `block_counts_layer0_T*.bin`。）

## 2. 需要落地的组件

1. **4-token block 权威 host KV 池**（10 个 indexed_attention 层；K/V 布局与 QSA `k|v` 格式一致，
   rk4v4；每 lane 每 block 21,760B；262k token/lane → 65,536 blocks ×21,760 ≈1.43 GiB/lane，
   4 lane ~5.7 GiB pinned host RAM；当前 host 46GB 足够）。现有 host_kv_arena 是 64-token 页布局，
   需为 QSA 增设 4-token block 布局（或复用 Strata `KvHostPools` 的 `[block][kv_head][page_size][head_dim]`
   + `KvStreamMap`）。
2. **小型设备 block slot 池与 residency map**：`page_table[block] -> slot` 或 -1（device），
   `slot_block[]/slot_stamp[]/slot_ref[]` CLOCK 复用；每 lane 需 ≥ 单步选中 block 数（512）的
   冗余（建议 ~1024 slots/lane/layer 或按吞吐调）；4 lane ×10 层 ×1024 ×21,760B ≈ 890 MiB
   设备（另 K/V scales/indexer 页）；加上 20.1 GiB experts + state/workspace 可望落在 24GB 内。
3. **每层 resolve**：QSA indexer 输出 `block_ids` 后、`qsa_sparse_gqa` 前执行 `kv_stream_resolve`：
   - 遍历 512 ids，resident block 打 epoch/ref；miss 进 miss list；
   - CLOCK 选 victim slot（不复用本步仍被其他 query/lane 引用的 slot），重映射 page_table；
   - 从 host 拷贝 missed 4-token blocks 到 slots（可异步/预取；capture-safe，需进 CUDA graph）。
   - 4 lane 分组：`kv_stream_resolve_groups`（最多 8 组一次 launch/copy），复用同一组 slot。
   参考 `H:\TeleAgentWorks\.temp\strata-official\engine\include\strata\kernels\kv_stream.hpp`
   与 `engine/src/kernels/kv_stream.cu`。
4. **宿主为唯一副本 + 写入路径**：qsa_prepare append 当前 token 的 K/V 同时写 host block；若该
   block 当前 resident 再同步写设备 slot（防止 stale）。需要 tail state（3 raw columns）+ indexer
   keys 一并纳入 host/stream layout（indexer keys 也按 4-token block 存）。
5. **engine/planner 接线**：q4native 在 c4/262k 下 `kv_arena_tiered` 但不再要求“full-attention
   每步读全历史”；QSA 读集合由 selection 给出；容量规划用 4-token slots 估算，不再用 64-token
   page-in 的整历史 bound（当前 `sequence.cpp` 的 admission 会拒绝读集>device pool）。
6. **门槛**：先做 1 层/1 lane host block pool + resolve parity unit（对随机 selection 与全驻留
   attention bit/容差对比）；再接 10 层/4 lane；真实 wikitext+zhwiki 4×~84k c4 no-MTP 压测；
   每 lane ≥120、prefill ≥6k、1h soak；再跑 24-id/PPL/dump 门禁（精度不变；rk4v4 原样）。

## 3. 当前状态 / 下一步最先做

- 本轮已完成 selection 诊断与密度测量（证据如上）；现有代码仍无 4-token host block pool /
  resolve 核；目标尚未达成，goal 保持 active。
- 第一实现切片：在 `ops/softmax_attention/qsa` 增加 `kv_stream` 数据结构与 CUDA resolve kernel，
  先在 **单层单独 harness** 验证：512 selected blocks（512/512 唯一）、host→device upload 正确、
  64-token page 与 4-token block 的差异；再接入 `qsa_layer.cpp` 的 indexer→sparse_gqa 之间。
- 风险：CUDA graph capture 内不能有 host sync；resolve 必须纯 GPU（Strata 方案）；44.6MB/step
  的 PCIe 传输需与 attention/专家重叠；每 lane 实际选中 block 随 layer 不同（dump 只取 layer0，
  需对 10 层统计峰值/并集，决定 slot 池大小）。

## 4. 全 10 个 QSA 层的 selection 统计（round 2 追加）

同一 6,818-token 真实 prompt、q4native，`NINFER_QSA_DUMP_LAYER=-1` 同时导出 10 个 indexed 层：

- 最后一个 prefill chunk（T=667，context 1703 blocks = 106 个 64-token 页）：**每层独立选 512 个
  block**；各层 unique blocks 全部 512；各层触及的 64-token 页 **68–93 / 106**。跨 10 层 union block
  1058（但各层 K/V 独立，不能跨层合并 slot）。
- decode 步 T=1（context 1144 blocks = 72 个 64-token 页）：每层 512 blocks；各层触及 pages **66–72 / 72**；
  跨层 union block 996。
- **slot 池估算**：每个 layer 的 slot 只存本层 K/V；一个 step 4 lane 最坏需要 4×512=**2048 distinct
  slots/layer**（若 4 lane 恰好各选不同 512 blocks）。每 block 本层 K/V 约 2,176B（page group 348,160B
  ÷64 tokens ×4 tokens ÷10 layers）；10 layers ×2048 slots ×2,176B ≈ **44.6 MiB 设备 slot 池**（不含
  indexer key 的少量 overhead）——非常小，足够给 20.1GiB experts 与 workspace 留出余量。
  host 全量（4 lane ×262,144 tokens ×5,440B/token）≈ **5.7 GiB pinned RAM**（host 46GB 够）。
- 页面/传输预算仍是 **44.6MB/step**（4 lane × 512 blocks ×全 10 层 21,760B），与 §1 一致。
- 结论：4-token block 粒度 + 每层 2048 个 slot 的共享设备池在容量上成立；下一步实现该 slot 池与
  resolve 核。当前仅完成统计/设计，无实现。

## 5. 第一实现切片已完成：CPU reference CLOCK planner + 单测（round 3）

- 新增 `src/ops/softmax_attention/qsa/kv_stream_plan.h`（header-only，无 CUDA 依赖）：
  `KvStreamPlanner({n_blocks, n_slots})` 维护 `page_table[block] -> slot/-1`、`slot_block`、`slot_ref`、
  `slot_stamp`、CLOCK `hand`；`plan(queries)` 接收每个 query 的 4-token selected block ids，先对
  resident block 打 stamp/ref，再为 absent blocks 生成 miss 列表；victim 选择跳过**本步所有
  query 使用/已领取的 slot**（`protected_slot`），CLOCK 给每个未保护 slot 一次 second-chance，再
  淘汰 ref==0；返回 `miss_blocks/miss_slots/hits/overflow`；调用 distinct blocks > n_slots 时
  overflow 且不改 residency map。此即后续 CUDA `kv_stream_resolve` 的 CPU oracle。
- 新增单测 `tests/ops/test_qsa_kv_stream_plan.cpp`（CMake target
  `ninfer_qsa_kv_stream_plan_test`）：覆盖冷 miss、全 hit、same-step 保护不被抢、CLOCK 淘汰、
  slot↔block 一致性、overflow 无副作用、query 内/跨 query 去重；构建通过，运行
  `qsa_kv_stream_plan_test: ok`（exit 0）。
- 尚未实现：GPU 内核、host 4-token KV 池、slot 分配器 CUDA 数组、engine 接线；下一步按此 oracle
  在 `ops/softmax_attention/qsa` 实现/kv_stream.cu 并与 CPU planner 逐项对照，再接入
  `qsa_layer.cpp` indexer 与 sparse_gqa 之间。目标仍未达成、goal active。

## 6. round 4：串行 CUDA resolve kernel + CPU oracle parity 已通过

- 新增 `src/ops/softmax_attention/qsa/kv_stream.h` / `kv_stream.cu`：
  `KvStreamDeviceMap`（page_table、slot_block、slot_ref、slot_stamp、seen_stamp、ctl[8]、miss_block、
  miss_slot、n_blocks/n_slots）；`kv_stream_resolve_serial(map, ids, counts, n_q, cap, stamp, stream)`
  在 GPU 上以单线程执行与 CPU planner 相同的算法：pass1 去重/命中更新/收集 absent（bounded miss_block），
  absent>n_slots 时 ctl[3]=overflow 且不改 residency；否则按 same-step slot_stamp 保护 + CLOCK
  选 victim（slot_ref second-chance）、更新 page_table/slot_block、写 miss_slot/ctl（epoch/hand/
  misses/overflow/hits）；ids 布局 [selection_blocks, tokens] = ids[i*n_q + q]。
- `src/ops/softmax_attention/qsa/sources.cmake` 加入 kv_stream.cu。
- 新单测 `tests/ops/test_qsa_kv_stream_resolve.cu`（target `ninfer_qsa_kv_stream_resolve_test`）：
  5 步（冷 miss、全 hit、跨 step 大量 miss 触发 CLOCK、same-step 保护、overflow 无副作用）逐步与
  `KvStreamPlanner` 对照 page_table/slot_block/miss_blocks/miss_slots/hits/overflow；构建通过，
  运行 `qsa_kv_stream_resolve_serial: ok`（exit 0）。
- 这一步仍是**单线程** correctness reference，不是性能版本；host 4-token KV 池、异步 copy 上传、
  qsa_layer indexer→sparse_gqa 接线和真实模型压测仍未实现。下一步把 serial kernel 换成并行
  mark/claim/CLOCK + 从 pinned host 拷贝 missed blocks，并在单层 harness 对照本 oracle。

## 7. round 5：pinned/mapped host 4-token block → device slot 上传 + parity

- `kv_stream.h/cu` 新增 `kv_stream_upload_missed(map, host_blocks_device, device_slots, block_bytes,
  stream)`：在 resolve 同一 stream 之后，单线程 reference kernel 读 `ctl[2]` misses，按
  `miss_block[k]` 从 pinned/mapped（UVA）host block pool 的 device view 复制 `block_bytes` 到
  `device_slots[miss_slot[k]]`。用于先验证 host 权威 KV block → 设备 slot 的数据通路。
- 单测 `test_qsa_kv_stream_resolve.cu` 追加：`cudaHostAllocMapped` 64×256B host blocks、`cudaHostGetDevicePointer`
  device view、`cudaMalloc` n_slots×256B slots；resolve 选 4 个 miss block 40..43 后调用 upload，
  同步后断言每个 slot 的内容与对应 host block 的 256B pattern 完全一致。构建通过，运行
  `qsa_kv_stream_resolve_serial: ok (upload parity)`（exit 0）。
- 仍是单线程 reference copy，不是性能版本；host 池的 CUDA 分配/engine `PagedKVCache` 接线、
  `qsa_prepare` 写 host / resident 写 slot、`qsa_layer` 的 indexer→resolve→sparse_gqa 接线仍未
  实现；目标未达成、goal active。

## 8. round 6：并行向量化 host→device block 上传与吞吐测量

- `kv_stream_upload_missed` 从单线程 reference 改为**每个 miss 一个 CTA ×256 线程**，按 `ctl[2]`
  的 miss 数运行（grid=n_slots；超出 miss 的 CTA 立即返回，无需 host 读 ctl，可留在 capture）；
  block_bytes 16B 对齐时走 `uint4` 向量复制，否则字节 loop。上传与 resolve 同一 stream 顺序执行。
- 新增基准（`test_qsa_kv_stream_resolve.cu`）：2048 distinct 4-token blocks ×21,760B = **44.6MB**
  pinned/mapped UVA host → device slots（等价于 4 lane×512 blocks/层×10 层的单步总传输预算），
  20 次平均 **3.615 ms = 12.33 GB/s**（256B/byte-loop 版为 6.083ms/7.33GB/s）。
  目标 per-lane 120–180 tok/s 的每步预算 5.5–8.3ms；纯上传 3.6ms，剩余 2–4.7ms 需要
  attention/专家/并行 resolve 与上传重叠；这是后续性能核的关键约束。
- 单测仍通过：`qsa_kv_stream_plan_test: ok`、`qsa_kv_stream_resolve_serial: ok (upload parity)`；
  仍仅是单层/上传切片，host 4-token KV 池与 qsa_layer 接线未实现，goal active。

## 9. round 7：host 4-token block 池 RAII（KvStreamHostPool）

- `kv_stream.h/cu` 新增 `KvStreamHostPool(n_blocks, block_bytes)`：cudaHostAllocMapped 分配 pinned
  可映射内存，`cudaHostGetDevicePointer` 取得 UVA device view；`data()/device_view()/block(b)`、
  `n_blocks/block_bytes/bytes`；析构/移动语义唯一拥有该 allocation；几何非法/分配失败抛异常。
  这是后续 `qsa_prepare` 写 host 与 `kv_stream_upload_missed` 读取的共享权威 pool 容器。
- `test_qsa_kv_stream_resolve.cu` 的 2048-block 上传基准改用 `KvStreamHostPool`，并断言 CPU write
  view / device view 共享 allocation；仍逐字节验证 upload parity；运行
  `upload 2048 blocks x 21760B: 3.610 ms (12.34 GB/s)`，
  `qsa_kv_stream_resolve_serial: ok (upload parity)`（exit 0）。
- 尚未接入 `PagedKVCache`/`qsa_prepare`/`qsa_layer`；下一步把 host pool 挂到 QSA execution 并将
  selection→resolve→upload→sparse_gqa 串起来（先用单层测试验证 attention 数值 parity）。goal active。

## 10. round 8：`KvStreamDeviceState` RAII（per-layer 设备 map + slots）

- `kv_stream.h/cu` 新增 `KvStreamDeviceState(n_blocks, n_slots, block_bytes)`：
  cudaMalloc 拥有 page_table[n_blocks]、slot_block/slot_ref/slot_stamp/miss_block/miss_slot[n_slots]、
  seen_stamp[n_blocks]、ctl[8] 与 n_slots×block_bytes 的设备 K/V slot 存储；`map()` 返回
  `KvStreamDeviceMap`，`slots()`、`reset(stream)` 把 page_table/slot_block 置 -1、ref/stamp/seen/ctl 清零；
  RAII 移动/析构释放全部 allocation。这是 `qsa_layer` 每个 indexed 层将持有的设备半边。
- 单测追加 16 blocks/4 slots/64B 的 `KvStreamDeviceState` 冷态断言（page_table/slot_block=-1，
  ctl=0，slots 非空），与之前的 resolve/upload/benchmark 一起通过：
  `upload 2048 blocks x 21760B: 3.651 ms (12.21 GB/s)`、
  `qsa_kv_stream_resolve_serial: ok (upload parity)`（exit 0）。
- 仍未接入 QSA execution / PagedKVCache / host prepare 写路径；goal active。

## 11. round 9：per-layer `kv_stream_resolve_step` 组合 API + 端到端单测

- `kv_stream.h/cu` 新增 `kv_stream_resolve_step(state, host, ids, counts, n_q, cap, stamp, stream)`：
  校验 host/device block_bytes 与 block 数匹配后，依次在同一个 stream 调用
  `kv_stream_resolve_serial`（residency/CLOCK/miss 计划）与 `kv_stream_upload_missed`
  （host device view → state slots）。这是 `qsa_layer.cpp` 将插在 `qsa_indexer` 与
  `qsa_sparse_gqa` 之间的单层调用形态。
- 单测追加端到端：`KvStreamDeviceState(32,8,128)` + `KvStreamHostPool(32,128)`，2 个 query
  （counts 4/2，含重复 block 2），resolve_step 后同步，逐字节验证 5 个 distinct block
  (2,5,9,17,3) 的设备 slot 内容等于 host block pattern；运行通过：
  `upload 2048 blocks x 21760B: 3.583 ms (12.44 GB/s)`、
  `qsa_kv_stream_resolve_serial: ok (upload parity)`（exit 0）。
- 仍未修改 `qsa_prepare`/`qsa_sparse_gqa` 来读写 host 池与 slot K/V；下一轮进入 QSA 层接线与
  单层 attention parity。goal active。

## 12. round 10：serial resolve 性能基准（必须并行化）

在 2048 distinct blocks（4 lane×512 blocks，全部 miss、n_slots=2048）的最坏切片上测：
- **`kv_stream_resolve_serial`：80.297 ms**（单线程：去重 pass + 2048 次 CLOCK victim 扫描约
  8M 次循环）；
- `upload 2048 blocks x 21760B`：3.652 ms（12.20 GB/s）。
目标每步预算 5.5–8.3 ms，serial resolve 单层就 80ms，**性能版必须用并行 mark/claim/CLOCK
（Strata `kv_stream_resolve` 的 1024-thread 方案）**；当前 serial kernel 仅 correctness oracle。
并行化设计要点：mark/resident-hit 可并行（每 id 一线程，原子写 seen_stamp/slot_stamp/ref）；
miss 收集用 block 级 atomicAdd 到 miss list；victim 选择用并行 CLOCK（atomic CAS 占 slot、
protected stamp 检查、每线程最多重试），必须保持 same-step 不抢；4 lane 可按 Strata grouped
resolve 在一个 launch 处理（`kKvResolveMaxGroups`）。下一步实现并对照 serial/CPU oracle 做
collection parity，再测 10 层/步的实际 resolve+upload 时间。

## 13. round 11：free-slot 搜索用 rotating hand，serial resolve 80.3ms → 0.674ms

- round10 的 80ms 来源不是 CLOCK 本身，而是每个 miss 从 slot 0 起线性找 free slot（2048×2048
  global-memory 循环）。CPU planner 与 GPU serial kernel 都改为**从 `hand_`/ctl[1] 开始扫描
  free slot，命中即把 hand 推进到该 slot 的下一个**（与 CLOCK hand 同步）。这改变了 victim 顺序
  但保持 same-step protected/stamp 语义；CPU 与 GPU 同步修改后 parity 仍逐项通过。
- 基准（2048 distinct blocks / n_slots=2048 全 miss）：`resolve_serial` **0.674 ms**（旧 80.297ms，
  ~119×）；upload 3.232ms（13.79GB/s，受运行波动）；单测 `plan ok` / `resolve upload parity`
  通过（exit 0）。
- 结论：在单线程 oracle 上 resolve 不再是瓶颈；但性能版本仍需并行化 10 层×4 lane 的 resolve，
  并需把 host 权威 KV 池接入 qsa_prepare/sparse_gqa。当前仍未接入模型，goal active。

## 14. round 12：10 层×4 lane 的每步 resolve+upload 预算实测

benchmark（`test_qsa_kv_stream_resolve.cu`）：10 个 QSA 层，每层 2048 distinct selected blocks
（4 lane×512），每层 block slice 2,176B，每步 10 次 `kv_stream_resolve_step`（serial resolve +
并行上传；每次先 reset 冷态），10 次平均：

- **`10-layer 4-lane step: 9.595 ms`**（其中 resolve_serial 2048 blocks ≈0.666ms/层×10≈6.6ms，
  upload 44.6MB≈3.2ms）；
- 目标 120–180 tok/s 单步预算 5.5–8.3ms：**当前连 resolve+upload 都超 120 的 8.3ms 预算**，还没算
  attention/experts。若把 upload 与下一层 resolve 双缓冲重叠，约 6.7ms，再叠加 attention/expert
  时间仍会超目标。结论：**下一步必须把 resolve 并行化/合并成一次 kernel，不能沿用单线程 oracle
  按层串行**（或至少 grouped 多 lane/层 resolve + 重叠上传，目标把 resolve 总成本压到 1–2ms）。
- 实测开销分布是后续并行核的验收基线：10 层总 resolve+upload 9.595ms。

## 15. round 13：grouped 多层的 resolve+upload = 3.982ms（10 层×4 lane 最坏切片）

- 新增 `KvStreamLayerStep` / `KvStreamLayerGroup`（最多 16 层；每层自己的 map/ids/counts/
  host device view/device slots/stamp）与 `kv_stream_resolve_layers(group, stream)`：
  - `kv_stream_resolve_layers_kernel<<<n_layers,1>>>`：**每层一个 CTA（单线程）并行**执行同一
    `kv_stream_resolve_serial_device`（各层独立 map/selection，不共享 slot）；
  - 随后在同一 stream 对每层启动并行 `kv_stream_upload_missed` kernel（3.2ms 总传输）。
  - 通过将 global `serial_device` 从旧 kernel 抽出，单层 serial kernel 与 grouped kernel 共用同一
    已与 CPU oracle parity 的代码。
- 10 层×4 lane 基准（每层 2048 distinct blocks×2,176B，10 次平均）：
  逐层 serial `9.585 ms` → **`10-layer grouped resolve+upload: 3.982 ms`**；upload 单测 3.489ms /
  12.77GB/s，resolve_serial 单层 0.659ms；plan/resolve parity 测试仍 exit 0。
  目标单步预算 5.5–8.3ms：grouped 硬件开销 3.98ms 留出 **1.5–4.3ms** 给 QSA attention/专家；下一步
  是把 qsa_layer 的 10 层 selection 接到该 grouped API，并测真实模型步时。
- 仍未接 QSA execution / host 写入路径；目标未达成、goal active。

## 16. round 14：grouped resolve 与 CPU oracle 逐层 parity 通过

- `test_qsa_kv_stream_resolve.cu` 追加两独立层（`KvStreamDeviceState(32,8,64)` ×2，不同 selection
  {1,4,9,20} / {2,4,7,11,25}，各自 CPU `KvStreamPlanner`），调用 `kv_stream_resolve_layers` 后逐项
  对照 page_table / slot_block / ctl misses / hits —— 两层全部一致，说明 grouped kernel 与各层
  独立 planner 语义相同（每层独立 map/slot，不互相污染）。
- 性能保持：10 层×4 lane grouped resolve+upload 3.98–4.38 ms（运行波动），upload ~3.6–3.8ms
  (11.7–13.8GB/s)，单层 resolve 0.66–0.68ms；所有 plan/resolve/upload/grouped parity 测试 exit 0。
- 下一步仍未变：将 QSA layer 的 selected block_ids 真正按组送入 `kv_stream_resolve_layers` 并让
  `qsa_prepare`/`qsa_sparse_gqa` 读写 host/slot 4-token KV；当前仍是库级基件 + oracle 验收，目标
  active。

## 17. round 15：写入路径 helper：device staging block → pinned host block（D2H）

- `kv_stream.h/cu` 新增 `kv_stream_store_host_block(host, block, device_src, stream)`：
  校验 block 在 host 池内后，`cudaMemcpyAsync(host.block(block), device_src, block_bytes,
  cudaMemcpyDeviceToHost, stream)`，为 `qsa_prepare` 未来把每个 4-token block 写入 host 权威池
  的写路径提供最小 D2H 原语（越界抛 out_of_range）。
- 单测追加：`KvStreamHostPool(8,256)` + `cudaMalloc` 设备 staging pattern → store_host_block(3)
  → sync → 逐字节验证 host block 3 == pattern；block=8 抛 out_of_range。
  测试仍 exit 0：grouped 10层 resolve+upload 4.017ms、upload 3.619ms/12.31GB/s、resolve 0.667ms。
- 仍未修改 `qsa_prepare`/`qsa_sparse_gqa`/`qsa_layer` 来读写 4-token host/slot 布局（这只是写路径
  的独立原语）；目标 active。

## 18. round 16：warm-hit 步开销 = 0.282ms（10 层×4 lane）

- 同一个 10 层 grouped 基准追加 warm-hit 测量：第一次全 miss 后 selection 已 resident，随后重复同
  2048 blocks（只推进 stamp，不 reset）——grouped resolve 全 hit、upload 0 miss。
  结果：**`10-layer grouped warm-hit step: 0.282 ms`**。
- 结合 round13：全 miss 最坏步 grouped resolve+upload **3.996 ms**，warm/hot 步 **0.282 ms**。
  目标每步 5.5–8.3 ms：实机 QSA selection 在相邻 decode 步的 overlap 决定平均成本；若多数步
  命中率高，KV-stream 开销可远低于预算。下一步需用真实连续 decode 步的 selection dump 测
  overlap/平均 miss（当前 dump 只覆盖单步 T=1），并完成 qsa_layer 接线。
- 全部测试 exit 0；upload 3.603ms/12.37GB/s，resolve 0.656ms。

## 19. round 17：真实连续 decode 步的 selection overlap 实测（关键）

- `NINFER_QSA_SELECTION_DUMP` 文件名加入 per-layer 调用序号 `s<N>`（qsa_layer.cpp 静态计数器），
  同一真实 wikitext prompt（6,818 tokens）、q4native、10 个 QSA 层、10-token decode 导出每步
  `block_ids_s*_layer*_T1.bin`（共 480 个文件，14 个 T=1 调用含 warmup/步进）。
- 实际相邻 decode 步（layer 间分别统计，512 blocks/query）：
  - 平均命中 **262.4** blocks，平均新增/miss **249.6** blocks/layer/step（min 44，max 507）；
  - 各层 avg_new：233.2–261.2，差别不大；命中率约 51%。
- 对 4 独立 lane 的预算推算（假设各 lane 独立、每层同分布，block/layer 2,176B）：
  每步平均上传 **4×249.6×10×2,176B ≈21.7 MB**（全 miss 最坏是 44.6MB），
  12.3GB/s 上传约 **1.8 ms**；10 层 grouped resolve 随 miss 数下降，约 0.2–0.4ms。
  加上全 10 层 grouped resolve 的 warm/partial 成本，平均硬件开销约 **2–3ms/step**，在目标
  5.5–8.3ms 预算内，留 2.5–6ms 给 QSA attention/expert；这比之前全 miss 最坏估算乐观。
- 注意：当前 dump 是单 lane（实际 4 lane 需各自 selection 并集/污染）；41% misses 仍要求平均
  upload 与 attention/expert 重叠，且全 miss 步（max new 507）仍接近 worst-case 4ms。
- 结论：真实 selection overlap 支持 4-token KV streaming 的可行性；下一步用 4 lane 真实
  selection 做一次完整 grouped resolve+upload 模拟，并进入 qsa_layer/host 写读接线。

## 20. round 18：真实 4 条独立 prompt 并发的 selection union 实测

- 服务 q4native、max_context32768、c=4、4 个**互不相同** wikitext prompt（各约 6.8k tokens）、
  max_tokens 10、enable_thinking:false；`NINFER_QSA_DUMP_LAYER=-1` 导出所有 layer 的每步
  selection（940 文件；prefill chunk T=2048 等与 decode T=1/2/3 分开识别）。decode 调用随
  并发完成后 batch 宽度从 3→2→1 变化（dump 的 T = width×batch）。
- 4 lane 同时活跃时（decode T=3 的 60 个调用）每层 selection union 平均 **1134.7 blocks**
  （< n_slots=2048；最大 1187）；整个运行（含 lane 完成后的 T=1/2）union avg 725.8、max1187。
  - 相邻调用 union 的新增 union blocks 平均：整体 **240.2/layer/call**（T=1 189.6、T=2 249.2、
    T=3 309.8）；min52 max672。
  - 对全部 10 层按新增 union×2,176B 估算：**平均上传 ≈5.23 MB/step**（不是单 lane×4 的21.7MB；
    独立 lane 的 top-k 有显著重叠），12.3GB/s 下约 0.4ms；最坏观测单次 new 672/layer→
    672×10×2176B≈14.6MB→约1.2ms。加上 grouped resolve，平均硬件开销远低于 5.5–8.3ms 预算。
- 修正：round17 的 4-lane 估算按 4×单lane 独立选择（假设零重叠）偏保守；真实 4 prompt 的
  union 平均 725–1135 blocks/layer，而不是 2048。slot 池 2048/layer 仍足够（max 1187），但需
  留出更多余量（建议 2048 保持）。
- 仍未接 qsa_layer 的真实 host/slot 写读；下一步是把该 union/overlap 规模用于 grouped resolve
  的 slot 池大小和上传预取设计，并完成真实写入/读取 parity。

## 21. round 19：目标规模 host 权威 KV 池分配实测（5.7GiB pinned/mapped）

- 目标 geometry：每 lane 262,144 tokens = 65,536 个 4-token block，4 lane → n_blocks=262,144；
  每 block 跨 10 个 QSA 层的 K/V slice 2,176B → 每层 pool 570,425,344 B（约544MiB），10 层共
  **5.704 GB（约5.31GiB）**（planning 时与之前 5.7GiB 估算一致；值按 2,176B 实测 slice）。
- 用 cudart 直接 `cudaHostAlloc(..., cudaHostAllocMapped)` + `cudaHostGetDevicePointer` 逐层分配：
  10 层全部成功，总计 5.704GB，用时 **0.74s**；host 与 device view 地址相同（UVA 直接映射，本机
  Windows/UVA 成立）。释放成功。说明 host 权威 KV 池在本机 RAM/pin 限制内可行（本机 63.7GB RAM，
  测试前 free 44.4GB）；此测试不占 GPU 显存。
- 剩余风险：当前 5.7GB 只是 host pool；GPU 端还需 ~20.1GiB experts + 设备 slot 池（2048 slots/layer
  ×2,176B×10≈44.6MiB）+ state/workspace（~2–3GiB）→ 需在真实引擎接线后核对 24GB 总占用与
  Windows pinned 上限。下一步把该 host pool 分配/生命周期挂到 QSA execution（按层分配，启动一次），
  并将 qsa_prepare 写 host + 设备 slot 写路径接入。

## 22. round 20：真实 churn（1135 selected / 240 new per layer）步耗时 13.2ms → 新瓶颈

- 按 round18 的真实 4-lane 统计构造 churn 基准：10 层，每层 1135 selected blocks（union），每步
  240 个新 blocks（其余命中），n_slots=2048；选择缓冲在计时前全部生成/拷贝，事件只测
  grouped `kv_stream_resolve_layers`（resolve+upload）。
- 结果：**`10-layer c4 realistic churn step: 13.232 ms`**，明显高于 all-miss worst-case 4.0ms！
  原因定位：all-miss 时 slot 全空闲（free-slot hand 搜索 O(n_slots)）；churn 时每层约 895 个
  hit 的 slot 带 `slot_stamp==stamp` 被保护，每个 miss 的 CLOCK victim 扫描要从 hand 走出
  大量 protected slots 才能找到可淘汰 slot（约 240 misses × ~1000 protected 扫描/层），单线程
  serial_device 在每层 CTA 上被这个 O(misses×protected) 支配；upload 只有5.2MB≈0.4ms。
- 结论：下一步必须优化 serial/grouped victim selection——每步先一次性构建 unprotected 的
  CLOCK 候选序列（O(n_slots) 扫描，miss 依次取，处理 ref second-chance），或直接并行 CLOCK
  claim；把每层 victim 选择从 O(misses×protected) 降到 O(n_slots+misses)。这是实机流式性能的
  关键（真实平均步 13.2ms 已超目标 8.3ms）。

## 23. round 21：一次性构建 unprotected CLOCK 候选序列 → churn 13.232ms → 0.808ms

- 根因（round20）：churn 时每个 miss 逐次扫描经过 ~1000 个 protected hit slots，O(misses×protected)。
- 修复（CPU planner + GPU serial_device 同步）：
  - 每步在 hit 标记之后，**从 hand 开始一次性构建 unprotected slots 的候选顺序**：pass0 按 circular
    顺序取 free/ref0（并用 ref=2 标记已入列），ref1 槽在此 pass 清除 second-chance；pass1 追加
    formal ref1 槽；最后把 ref2 清回 0。O(2·n_slots) 扫描。
  - GPU 把该候选序列暂存在 `miss_slot[0..evict-1]`（upload 只消费前 `absent` 项，正好就是目标
    slot 列表）；CPU 用本地 vector；victim 直接取前 absent 个，`hand` 更新为最后一个 victim+1；
    候选不足时 overflow 无副作用。
- 新基准（相同 10 层、每层 1135 selected、240 new、n_slots2048）：
  **`realistic churn step: 0.808 ms`**（旧 13.232ms，~16×）；grouped all-miss 4.295ms、warm-hit
  0.498ms、upload 3.538ms/12.60GB/s、serial resolve 0.881ms；`plan ok`、`resolve upload parity`
  及 grouped parity 全部 exit 0。
- 结论：真实 4-lane churn 的 KV-stream 硬件开销已从超预算降到远低于目标预算（0.8ms vs 5.5–8.3ms），
  下一步只剩：把 QSA 层真实 selection 接入 grouped resolve、完成 host/slot 写读接线，以及真实
  4×84k 独立长文压测/soak。

## 24. round 22：`KvStreamHostPool` 在真实单层目标 geometry 下验证

- 单测用 C++ `KvStreamHostPool(262144, 2176)`（4 lane×65,536 blocks ×2,176B = **570,425,344 B**，
  约544MiB，即 Qwen4 262k 的每层 host 池）实际构造/写首尾字节/读回/析构，`n_blocks/block_bytes/
  bytes/device_view` 断言通过；10 层合计5.704GB 的容量可行性已由 round19 的 cudart 分配实测覆盖。
- 性能保持：realistic churn **0.804 ms**、grouped all-miss 4.235ms、warm 0.498ms、upload
  3.572ms/12.48GB/s、serial resolve 0.880ms；全部 parity 测试 exit 0。
- 仍未接 qsa_layer/host 写读；下一步进入 QSA execution 接线。

## 25. round 23：QSA layer 真实接线探针（env-gated，输出不变）

- `qsa_layer.cpp` 加 include `kv_stream.h` 与 `qsa_kv_stream_probe`（仅 `NINFER_QSA_KV_STREAM_PROBE` 设置时
  启用）：每层懒初始化 `KvStreamHostPool(4096,2176)` + `KvStreamDeviceState(4096,2048,2176)`（10 层
  共约 89MB host + 44.6MB device），在 `qsa_indexer` 的**真实 selection 指针** `selected.block_ids.data` /
  `block_counts.data`（n_q=width*batch, cap512）之后、`qsa_sparse_gqa` 之前调用
  `kv_stream_resolve_step`。slot 尚未被 attention 读取，所以不影响数值/输出；用于验证真实 QSA 层
  的 selection 布局/指针接线并测探针开销。
- 实测（precision，maxctx32768 c1，prompt997 tokens，16 out，enable_thinking:false）：
  probe off：ready 11.29s，req 0.87s，content sha `a557d5b7764a6a77`；
  probe on：ready 10.47s，req 0.96s，**content sha 完全相同 `a557d5b7764a6a77`**（无错误）。
  说明真实 QSA layer 的 indexer→resolve_step→upload 指针/布局接线成功，且不改变模型输出。
- q4native 在 c1/小 ctx 的 host-fill warmup 失败是已知的独立启动问题（same off/on），探针验证用
  precision 完成。
- 仍未把 `qsa_prepare`/`qsa_sparse_gqa` 的 K/V 读写切换到 4-token host/slot 布局；下一步在此探针
  基础上增加 prepare 写 host（`kv_stream_store_host_block`）和 sparse_gqa 的 slot K/V view，
  然后拍真实 4×84k 压测。goal active。

## 26. round 24（用户授权后）：真实 QSA 读写路径接线点确认

用户已明确允许执行该方案计划。对 `qsa` Ops 的真实读写路径核对：

- `QsaCacheView.main` 是 `PagedKVBatchLayerView`（64-token page K/V/scales/block_tables）；`qsa.sparse_gqa_launch.cu`
  直接 `page(cache.k_pages)`/`page(cache.v_pages)` + `cache.block_tables`，并按
  `block_tables[g/16, table_row]`、`row g%16` 定位 4-token block g。`QsaIndexCacheView.keys`
  [128,16,1,G] 同为 page-major + 同一个 `block_tables`。
- `qsa_indexer` 也需要 `index.keys`/`block_tables` 扫全部 block scores（selected block ids 是
  `[S,T,B]`）；`qsa_prepare` 写入同样的 main 64-token pages + index keys。
- 因此 4-token 流式不能只改 slot 池：需要新增/改造三处视图与 kernel：
  1. `qsa_prepare_streamed`：将当前 token 的 main K/V/scales 与 index keys 按 4-token block 写入
     `KvStreamHostPool`（`kv_stream_store_host_block` 或 kernel 直接写 UVA host view），并把
     resident block 同步写 `KvStreamDeviceState::slots()`；
  2. `qsa_indexer`/`qsa_sparse_gqa_streamed`：按 4-token block slot table 读取（K/V 与 index keys
     都在 4-token slot 中，block bytes 2,176B 已包含跨10层全部 planes；需核实/更新
     `KvStreamHostPool` block_bytes 定义以包含 index planes）；slot residency 由 grouped
     resolve 维护；indexer 对历史全部 blocks 的索引扫描需要从 host/slot 读取（或为 index keys
     单独保留紧凑 host 视图，避免把全量 index keys 留 GPU）；
  3. `qsa_layer` 每步在 indexer 后用 `kv_stream_resolve_layers` 上传被选中的 4-token blocks，再让
     streamed sparse_gqa 从 slot 读取；同时 `qsa_prepare` 的位置写入路径、tail state 与
     C++ `PagedKVBatchLayerView` 的 `kPagedKVPageSize=64` 假设要替换/旁路。
- 工作量/风险：这是一个新的 QSA 方案/布局分叉（不是修改几个已有宏）；需要先做 1 层、单 lane
  的 parity harness（旧64-token KV vs 新4-token host/slot 流式 attention，同 selection/同输入，
  max abs/rel 误差门限），再接 10 层/4 lane，再做真实 4×84k 压测。本轮只完成接线点核对和
  分叉设计，尚未写 `qsa_prepare_streamed`/`qsa_sparse_gqa_streamed` 代码。

## 27. round 25：sparse_gqa 内核硬编码 page 寻址，必须新 streamed kernel（已确认）

- 核对 `sparse_gqa_launch.cu`：`SparseGqaArguments` 直接传 `page(cache.k_pages)` 的四组 Tensor
  视图（data + nb[1..3]）与 `i32(cache.block_tables)`，第172行传 `cache.block_tables.nb[1] / 4`
  作行距参数、第183行 `selected.block_ids.ne[0]` 作 S；内核以 `block_id / 16` page 表 +
  `block_id % 16` row 寻址（`QsaIndexCacheView.keys` 同为 [128,16,1,G] page-major）。
- `PagedKVBatchLayerView` 无 page_tokens/可插拔 view；`KVPageGeometry.page_tokens` 默认64，但
  QSA sparse kernel 的 block→page 映射是编译期常量 16 blocks/page，不能把 device slot table
  (2048 个 4-token slot) 直接伪装成 `block_tables`（否则 page_table[g/16] 指向的物理页需同时
  容纳 16 个 blocks）。因此必须写新的 **streamed sparse_gqa / indexer kernel branch**：
  - 4-token block slot table 替代 `block_tables[g/16]`；K/V/scales/index keys 从
    `KvStreamDeviceState::slots()` 以 4-token block 为行读取；
  - indexer 扫历史全 blocks 时从 host/slot 的 4-token index keys 读取（需把 index planes 纳入
    block_bytes布局/另行 compact host view）；
  - prepare 新路径写 host+resident slot（`kv_stream_store_host_block`/UVA写 kernel）。
- 本轮未改稀疏内核源码，只确认它不是小 patch 能完成；需要新建 streamed kernel 分支（可从
  `sparse_gqa_launch.cu` 模板 fork 或新增 `qsa_sparse_gqa_streamed` + `qsa_indexer_streamed`），
  先做单层数值 parity，再接 qsa_layer grouped resolve/真实 4×84k 压测。goal active。

## 28. round 27：为何不能复用 64-token kernel 做“局部 page 打包”

进一步核对 `sparse_gqa_tile.cuh:55-63` / `sparse_gqa_simt.cuh:30-39`：内核用
`page = tables[table_row*stride + g/16]`、`row = 4*(g%16)` 取 K/V/scales 地址，也就是说
**每个 logical page 的所有 selected 4-token blocks 必须落在同一 physical page 的各自固定 row
(g%16)**。因此：

- 若把一个 physical 64-token page 分配给一个 logical page（只存它选中的 blocks），页覆盖率实测
  95–100% → 设备占用几乎不下降；
- 若让多个 logical pages 共享同一 physical page，要求它们的 selected block residue 集合互不相交，
  并且每次 selection 变化都要重算/重写 block_tables（host 读回 selection）与 prepare 的目标页；
  这不是现成 page table 能表达，且仍需 streamed prepare/读写核；
- 当前 `qsa_prepare` 在 append 时也按 block_tables 选 physical page，改写 page table 会同时影响
  KV 写入路径与 index keys（同 block table）。
结论与 round 26 一致：不能通过现有 kernel/表的“小改”实现精确 4-token 流式；必须新增
streamed sparse_gqa/indexer/prepare 分支（或完整实现上述动态 packing + prepare，复杂度更高）。
本轮只确认该不可能性与设计约束，未改内核；goal active。

## 29. round 28：streamed kernel/prepare/indexer 模板级分叉与单层数值 parity 已落地（2026-12-15 18:10–18:31）

实现提交：

- `1304183c3`：`sparse_gqa` 模板级 `Streamed` 分叉（MMA tile / SIMT / FullPrefix 全链）+
  `SparseGqaArguments::stream_slots/stream_block_stride`；新增 `sparse_gqa_stream.h`、
  `sparse_gqa_stream_layout()`、`qsa_sparse_gqa_streamed` 与 `qsa_sparse_gqa_stream_block_bytes`。
  streamed 寻址为 `slot_table[table_row*blocks_per_row + g]`，slot 内为 `[kv_head][4 tokens][row]`；
  每 block 的 `SparseGqaPage::page` stride 就是整个 block_bytes，`row` 为 0，stage/SIMT 再补
  块内 `token%4` 行。rk4v4/2KV 的实测 block_bytes = **2,176B**（K codes[0,1024)、V codes[1024,2048)、
  K scales[2048,2112)、V scales[2112,2176)）。`SparseGqaStreamLayout` 由 prepare、sparse 共用。
- `0ce5c8221`：`qsa_prepare_streamed`（main K/V/scales 写 host authoritative 4-token block；
  若 `slot_table[global]>=0` 同时写 write-through slot；index keys 写 GPU-resident 直接
  `[block][128]` BF16 pool，不再走 64-token page 表；partial main rows 逐 token 写，index keys
  仍只在 4-token block 完成时写）；`qsa_indexer_streamed`（无 page table 的直接键查找）。
- `4560abd8a`：单层端到端链 parity test（prepare→indexer→tail-aware resolve→sparse），
  多个 case 全部旧/新 `query`、选块 counts/ids、attention 输出 **bit-identical**。
- 本轮前已有的 QSA-native resolver（`kv_stream_resolve_qsa_serial/step`）修正了真实 selection
  contract：ids 是 **query-major**（旧 raw resolver 的 `[i*n_q+q]` 布局只适配旧测试）；按 device
  `table_rows` 计算 `row*blocks_per_row+g`；每个 live query 自动加入 partial tail
  `g=p>>2`（仅 `(p+1)%4!=0`）；epoch 由设备 `ctl[0]+1` 推进，避免 CUDA graph replay 冻结 host
  stamp。

新增测试与结果（Release `build-win`，RTX 4090）：

- `ninfer_qsa_streamed_gqa_test`：BF16/rk4v4、Mma/Simt/FullPrefix、padded 与非 padded、T=1/5/17/65/257、
  B=1/2、同表多 lane 块碰撞场景；旧 paged Op 与 streamed Op 输出逐字相同（7 cases PASS）。
- `ninfer_qsa_streamed_prepare_test`：BF16/rk4v4、T=1/5/17/65、A=1/3、padded、alias、write-through
  slot；逐字节比较 q/iq/records/record_rope、每个 live token 的 K/V/scales（host 与 slot）与
  完成 block 的 index key，全部 bit-identical（9 cases PASS）。
- `ninfer_qsa_streamed_indexer_test`：T=1/4/5/9/257、B=1/2/3、history 2,051..262,144、
  Concentrated/NearBoundary/Dense、padded/padded_scales；ids/counts 与旧 paged indexer 逐位相同
  （5 cases PASS）。
- `ninfer_qsa_streamed_layer_test`：单层 prepare→indexer→resolve→sparse 全链，BF16/rk4v4、
  dense 两 lane 复合 table_row、partial tail、多 query 共享/碰撞块；query/selection/attention
  全部 bit-identical（7 cases PASS）。
- 构建备注：现有 `ninfer_core` 的 decode graph 诊断调用 `ninfer_layer_gpu_report`（定义在
  model 层），standalone QSA op tests 需要链接期 stub；新测试各自提供空 stub，不影响产品路径。

## 30. round 29：引擎 opt-in 接线、真实 4 lane/长文压测与未达门槛（2026-12-15 18:31–19:20）

实现提交 `0f42291b7`（并随后补 dummy plane 对齐与 whole-model gate 的未提交修订）：

- 新增 `QsaStreamRuntime/QsaStreamLayerRuntime`（`src/models/common/text_arch/state/qsa_stream_runtime.*`），
  挂在 `PagedKVCache` 构造期（有 indexed layers 才构造；`NINFER_QSA_STREAMED=1` 才使能）：
  per indexed layer 一个 pinned/mapped host pool、一个 `KvStreamDeviceState`（map + slot）、
  一个 GPU 直接 index-key plane。`blocks_per_row=ceil(min(max_context,262144)/4)`；
  default `n_slots=min(n_blocks,32768)`，可用 `NINFER_QSA_STREAM_SLOTS` 覆盖；启动打印
  `[qsa-stream] layers=... blocks_per_row=... n_blocks=... n_slots=...` 及内存账。
- `qsa_layer.cpp` 在 streamed 模式把旧 paged cache 构造推迟到 `!streamed`，并依次调用
  `qsa_prepare_streamed → qsa_indexer_streamed → kv_stream_resolve_qsa_step → qsa_sparse_gqa_streamed`；
  tail extract 仍用原 `qsa_tail_extract`。`NINFER_QSA_DENSE_READ` / 旧 KV stream probe 在 streamed
  模式禁用；旧 KV dump 在 streamed 模式跳过（tail/index/attention dump 环境开关仍可用）。
- **必须解耦旧 paged main KV**：全部 full-attention 层都是 indexed QSA 时（Qwen4-35B 的 10 个 attention
  全是 indexed），`plan_cache` 为 main KV 只分配每层 1 个 **256 B/page 的 dummy plane**
  （U8 leading_extent=4，64 tokens×1 head×4B），保留 page handle/execution table/sequence
  capacity 的线性账，不再分配原 64-token K/V/scales 大平面；`PagedKVCache::layer_view` 在
  streamed 模式拒绝旧 main view，QSA 走 stream authority。只对「全部 attention 层都是 indexed」
  开启，混合模型自动回落旧路径。
- `Program::kv_streamed_qsa()` 仅当 runtime 使能时为真；engine admission 与
  `ensure_sequence_kv_mapped` 的旧 whole-history residency 检查在此期间跳过，否则 4 个 84k lane
  会按旧 64-token 读集被拒绝/排队。

真实 q4native 模型（`R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer`）：

1. **c4/max_context4096 小上下文 smoke**（`--kv-dtype rk4v4 --prefill-chunk 512 --kv-capacity auto`）：
   4 个独立短 prompt 的 on/off 输出 sha16 在同一次配对运行中逐 lane 相同
   （如 off/on 均 `5e28d5990f1b9991`、`6e76195a93fd4588`、`5d16dc83b86a8de9`、`22ca126d1f2e2479`）。
   注：q4native 同一 off arm 跨进程偶见两组输出 hash（已知 host-fill warmup 非确定性），故
   数值权威仍是上述 op-level bit-exact tests；engine smoke 证明真实权重/多 lane 接线不崩且路径生效。
   该小上下文 on 臂日志：`[qsa-stream] layers=10 blocks_per_row=1024 n_blocks=4096 n_slots=4096`；
   4 lane 短请求 decode 约 54–61 tok/s（off 臂约 106–141 tok/s），说明真实 engine 已走 stream
   但性能尚未优化。
2. **单 lane 长文** `--max-context 86016 --max-concurrency 1 --prefill-chunk 2048 --kv-capacity 86016
   NINFER_QSA_STREAM_SLOTS=32768`：prompt 78,004 tokens，TTFT **47.1s**，prefill **1.66k tok/s**，
   1 output token 完成；`[qsa-stream] ... n_blocks=21504 n_slots=21504 host_total=446.2MiB
   slots_total=446.2MiB index_total=52.5MiB`。
3. **解耦前 4 lane 长文** `--max-context 86016 --max-concurrency 4 --kv-capacity 344064
   NINFER_QSA_STREAM_SLOTS=16384`（旧 main KV 未 dummy 化）：启动 OK，但运行时 KV tier
   `declared=5376 logical=5376 resident=2564`；仅 2 个请求真正 prefill；另 2 个在
   `[admit] waits for KV residency ... resident_tokens=164096` 后 queue timeout，HTTP 503（分别在
   202s/308s deadline）。2 个 active lane 的 prompt 78,004/85,421 tokens TTFT 10m26s/10m48s，
   prefill 254/250 tok/s。⇒ 不能用旧 whole-history residency。
4. **dummy main KV 解耦后 4 lane 长文**（`--max-context 86016 --max-concurrency 4
   --prefill-chunk 2048 --kv-capacity 344064 NINFER_QSA_STREAM_SLOTS=32768`）：
   4 个独立 prompt 同时启动，token 数 **76,968 / 78,004 / 84,047 / 85,421**（≈4×84k 目标量级），
   全部完成，无 503/400/非法地址；TTFT **189.88 / 192.98 / 199.75 / 199.95 s**，每请求 prefill
   **1.59–1.67k tok/s**，每请求仅 1 output token（本轮未测长 decode）。启动账：
   `[kv-tier] declared=5376 logical=5376 resident=5376 ... host_payload=0`
   `[qsa-stream] layers=10 blocks_per_row=21504 n_blocks=86016 n_slots=32768 block_bytes=2176
   host_total_mib=1785.0 slots_total_mib=680.0 index_total_mib=210.0`
   `capacity | KV 344,064 tokens | pages 5,376/5,376 | runtime 924.1 MiB | free 1.96 GiB`。
   这说明 4×84k 真实长文、c4、独立 lane 已能并发跑通，但**prefill ~1.6k tok/s 远低于 ≥6k 门槛**；
   decode ≥120/180、1h soak 尚未测量/通过，不能称生产可用。

仍需完成（按优先级）：

- 性能：streamed resolver 目前每层单线程扫描 query ids（prefill 每 chunk 跨 T 个 query 的 selection
  并集大，且 CLOCK 候选扫 2*n_slots），需要并行/grouped resolve 与 upload/attention 重叠；q4native
  10 层 4 lane c4 短上下文 decode 仅 54–61 tok/s 也说明每层 resolver+upload+sparse 墙超预算。
- 溢出安全：default 32768 slots，resolver overflow 会置 `ctl[3]=1` 且不更新 map，但 streamed
  sparse kernel 当前仍直接信任 slot（可能读到 -1）；必须加 device-side fail/fallback 或按真实
  union 证明容量，并在长文 prefill selection 上实测每层 union + tails 峰值。
- 可选省内存：streamed 模式 `qsa_.index` 旧 page-major index planes 仍分配（约 210MiB @84k c4），
  实际 indexer 只读 runtime 直接 index-key plane，可后续删除/复用；host_total 1785MiB + slots
  680MiB + index 210MiB + dummy/state 是当前真实占用。
- 在 dummy plane 后重新构建并完成 24-id/PPL/dump 门禁（当前尚未在 streamed 模式跑）；1h soak；
  更长 decode（≥120 步）实测 per-lane tok/s；必要时把 4×84k 的 prompt token 精确对齐到均 ≥84k。
- `NINFER_QSA_STREAM_SLOTS` 当前建议 32768（84k 目标）；262k 目标需要更大 slots 或有溢出保护。

## 31. round 30：resolver 并行化 + upload worker-pool，短上下文 decode 回到 ≥120（2026-12-15 19:20–19:28）

- 用 `NINFER_QSA_OP_TIMING=1` 实测发现 c4/短上下文每层 `gqa`（resolve+upload+attention）约
  **0.90–0.97 ms**；其中单线程 `kv_stream_resolve_qsa_serial_device` 每层两遍扫 `n_slots`
  （4096 slots 时 ~0.9ms；32768 slots 会更糟）是主因。`kv_stream_resolve_qsa_parallel_kernel`
  用 1 CTA×256 线程：
  1) atomicExch `seen_stamp` 并行去重/标记 hit；
  2) 并行收集 absent（bounded miss_block）；
  3) 并行构建 unprotected CLOCK 候选序（pass0 free/ref0 + clear ref1，pass1 former ref1）；
  4) 并行 claim 前 absent 个 victim，原子计数 overflow 时不改 map；
  5) epoch 仍由设备 `ctl[0]+1` 推进。
  另把 `kv_stream_upload_missed` 的 grid 从 `n_slots` 个 CTA 改为
  `min(n_slots,256)` 个固定 worker（每个 worker 循环 `k<ctl[2]`），消除大量空 CTA。
- 新测试 `tests/ops/test_qsa_kv_stream_qsa_resolve.cu`（target
  `ninfer_qsa_kv_stream_qsa_resolve_test`）覆盖 query-major ids、table_row*blocks_per_row+g、
  partial tail（p=5/6/12/13 等）、两遍 hit、CLOCK 1-miss eviction、24 ids>8 slots overflow
  map 不变、overflow 后恢复、slot 数据逐字节等于 host；PASS。
- 现有 streamed tests 在新 resolver 下全 PASS（layer 7 cases / gqa 7 cases）；改完后
  `NINFER_QSA_OP_TIMING` 短上下文每层 gqa 约 **0.04–0.06 ms**（10 层合计约 0.5ms）。
- q4native c4/maxctx4096 短 smoke 重测（on 臂）：4 lane 并发 decode **120.1 / 126.7 / 126.9 /
  137.3 tok/s**，prefill **4.95–5.89k tok/s**；4 个输出 sha16 与之前配对 run 完全相同
  （`6e76195a93fd4588` / `5d16dc83b86a8de9` / `5e28d5990f1b9991` / `22ca126d1f2e2479`）。
  这只证明短上下文性能恢复，不能替代 84k/长 decode/1h soak 门槛。

- 同一天再次跑 4 lane 长文（`max-new=16`、`max_context=86016`、`kv-capacity=344064`、
  `NINFER_QSA_STREAM_SLOTS=32768`、4 prompts 76,968/78,004/85,421/84,047 tokens）：
  TTFT **39.9 / 40.9 / 42.7 / 42.8 s**，每请求 prefill **7.72 / 7.75 / 7.62 / 7.53k tok/s**
  （**≥6k 门槛已达到**），但 decode **79.5 / 79.8 / 80.0 / 80.2 tok/s**（**仍低于 per-lane ≥120**），
  输出各 16 tokens 正常（无 503/400/CUDA 错误），总计 41–43s。`[qsa-stream]` 内存账同前
  （host 1785MiB/slots680MiB/index210MiB，KV 5376/5376 all resident）。
  本轮未做 1h soak、长 decode 的性能根因仍未拆解；goal 仍 active，不能称生产可用。

## 32. round 31：decode resolver 再优化到 <0.02 ms/层；长 decode 仍 95–99 tok/s（2026-12-15 19:33–19:41）

加 `NINFER_QSA_STREAM_TIMING` 分开测 resolve/upload/attention（env-gated，只读诊断）后发现：
parallel resolver 首版长上下文仍约 **0.33–0.41ms/层**（upload 仅 0.006–0.04ms，attention ~0.05–0.07ms），
根因是 pass1 只按 query 并行——T=1/B=4 decode 时只有 4 个线程各自串行扫 512 ids。两处修改：

1. pass1 展平 `n_q*cap` 个物化 id 到 256 线程（每个线程约 8 ids），partial tail 单独并行遍历 q；
2. victim selection 不再做两遍 O(n_slots) CLOCK 全表扫描/清除 second-chance，而是从 hand
   并行取前 `absent` 个未被本步保护且已存在的 slot，取够即停（一次遍历通常几十项）；
   slot 的最终数据/映射一致性不变，overflow 仍不改 map，resolver test 仍 PASS。

`NINFER_QSA_STREAM_TIMING` 实测长上下文 decode：resolve **0.009–0.016ms/层**、upload
**0.006–0.012ms/层**，gqa 总计约 0.08–0.12ms/层（含 attention 0.05–0.09ms）。q4native
4 lane、77–85k token 长文、`max-new=64` 干净测（不启 timing）：
TTFT **40.6/41.1/42.9/42.9s**，prefill **7.52–7.70k tok/s**，decode **95.2/96.8/99.4/99.4 tok/s**。
较上一版 16-token 的 79.5–80.2 有明显提升，但**全部仍低于 per-lane ≥120**；该 4 lane
长上下文稳态 decode 仍未达标，1h soak 未跑。注意同机旧 paged 路径在自动 admission 下只能
同时跑 2 lane 长文（117–127 tok/s），不能直接作为 4 lane 120 的对比臂。

## 33. round 32：非驻留 slot 的 host 直读 fallback + victim 扫描置换修复（2026-12-15 19:45–19:58）

- **overflow 正确性 fallback**：`QsaSparseGqaStreamCache` 增加 `host_data`（pinned/UVA host pool
  device view）；`SparseGqaArguments` 增加同 stride 的 `host_key/value/key_scale/value_scale`
  page 描述。streamed MMA tile 的地址数组和 SIMT 寻址改为**绝对指针**：`slot>=0` 用 device slot
  指针，`slot<0`（resolver overflow 或未驻留）直接用 `host_data + global_block*block_bytes` 的
  同布局 host block，经 UVA 读取；stage 不再统一加 `plane.data`。这使溢出/缺 slot 时不再读
  slot -1，输出仍精确（慢路径，按块走 PCIe）；正常驻留路径保持零额外数据拷贝。
- 新 GQA parity cases 在 resolver 后将约一半（按奇偶全局块）page_table 置 -1，混合 slot 指针与
  host 指针同调验证；rk4v4 MMA 与 BF16 SIMT 两种路径均与旧 paged 输出 **bit-identical**。
  全 host fallback 的完整 single-layer 链（7 cases）也逐位相同。
- 同时抓到并修复一个潜在多 lane 数据破坏：victim 扫描原用
  `(hand + tid + k*blockDim) % n_slots`，当 `n_slots` 与 256 不互素（如 B=2 layer test 的 66 slots）
  会重复/漏扫 slot，导致同一 victim 被多个 miss claim；现改为按 `scanned=tid; scanned<n_slots;
   scanned+=blockDim` 的旋转置换 `(hand+scanned)%n_slots`，每个 slot 恰好枚举一次。修复后
  `ninfer_qsa_streamed_layer_test` 7 cases 全 PASS，resolver invariant test 仍 PASS。
- 真实 c4/maxctx4096 短 smoke 在 fallback 改动后仍正常（4 lane 并发、输出正常）；全量长文
  再测与性能仍未做。仍需 per-lane decode≥120、1h soak、最终 24-id/PPL/dump 门禁。

## 34. round 33：真正 4×≥84k prompts 的 prefill 达 7.2–7.5k；decode 94.9–95.3；1h soak 启动

为满足「4×84k 独立长文」的 prompt 长度门槛，按不同语料 tokenizer 密度调整四路字符截断：

- 实测四路 prompt tokens = **84,091 / 84,442 / 84,525 / 85,248**（全部≥84k，总计 338,306；
  `max_context=86016`, `c=4`, `kv-capacity=344064`, `max-new=64`, slots=32768）。
- 该 fair 4×84k 配置：TTFT **45.5–45.7s**，每请求 prefill **7.34–7.53k tok/s**，
  decode **94.9–95.3 tok/s**（auto controller）。控制组 `--controller-mode performance`：
  TTFT 45.5–46.1s，prefill 7.29–7.48k，decode **93.3–96.5 tok/s**，没有改善，仍 <120。
  `max-new=1` 同 fair prompts：TTFT 46.3–46.4s，prefill 7.21–7.40k，全部成功；无 503/400/CUDA错误。
- 启动账：`[kv-tier] declared=5376 logical=5376 resident=5376 host_payload=0`，
  `[qsa-stream] layers=10 blocks_per_row=21504 n_blocks=86016 n_slots=32768 block_bytes=2176
  host_total_mib=1785 slots_total_mib=680 index_total_mib=210`，runtime 924.1MiB，free ~1.96–2.11GiB。
- 已启动一个 **1h 后台 soak**（脚本 `scratch/qsa_stream_soak.py`，循环同一 fair 4×≥84k 配置、
  max-new=16、slots=32768；每 cycle 4 并发请求，日志写
  `.temp/qsa_stream/soak/summary.jsonl`，结果写 `soak/result.json`）。本轮结束时尚未满 1h，结果
  pending，不能据此宣称通过；per-lane decode≥120 也未达。

## 35. round 34：1h soak 通过；slots 16k 负结果；decode 仍 ~95

- 1h soak **完成并 PASS**：`elapsed_s=3614.6`（requested 3600），**76 cycles**、**304 requests**
  （每 cycle 4 独立 lane；prompt tokens 84,091–85,248；max-new=16；slots=32768；
  `max_context=86016`、`kv-capacity=344064`、`kv-dtype=rk4v4`）。`failed_cycles=0`，304 请求无
  error/503/400；server 结束时仍 alive（用 CTRL_BREAK 正常停机，`server_exit=1` 是中断码不是崩溃）；
  server.log 中 FATAL/CUDA error/out of memory/ERROR 计数均为 **0**。每请求总延迟 45.82–50.49s
  （均值47.51s），长稳无崩溃，末期延迟较初期约 +4s（需后续判断是否 thermal/长稳退化）。
  结果文件：`.temp/qsa_stream/soak/result.json`；明细 `.temp/qsa_stream/soak/summary.jsonl`。
  注意该 soak 评测的是截至 `e466be88d` / `c90e214c0` 的代码，max-new=16、slots=32768。
- 负结果：改成 slots=16384 再跑同一 fair 4×≥84k、max-new=64：decode **94.8–95.7 tok/s**（与
  slots=32768 的94.9–95.3基本无差），但 prefill 掉到 **5.32–6.83k tok/s**（部分 lane 触发 host
  fallback，慢路径），说明 32k slots 下限/默认选择合理，减 slots 不能解 decode 问题。
- 当前仍未满足的唯一显式性能门槛：**per-lane decode ≥120 tok/s**（稳态约95）；此外
  streamed 模式 24-id/PPL/dump 最终门禁尚未重跑。goal 仍 active，不能宣称生产可用。

## 36. round 35：c=8 可行性实测（代码支持，但高阶上下文性能显著变差）

- 代码/运行域：`max_concurrency` 允许 [1,8]；QSA runtime 的 n_blocks =
  `table_rows(8) * blocks_per_row`，c8/86k 为 172,032，32-bit id 安全；host pool/slots/index
  按 8 row 线性扩大。因此 c=8 不是 c=4 硬编码，8 lane 能进入同一条 streamed 路径。
- **c8 / max_context=4096 / --kv-capacity auto**（8 独立短 prompt，~318–363 tokens，max-new8）：
  startup 4.83s，8 个请求全部同时启动并完成、无错误；`[qsa-stream] layers=10 blocks_per_row=1024
  n_blocks=8192 n_slots=8192 host=170MiB slots=170MiB index=20MiB`；
  TTFT 84–960ms，prefill **4.31–4.93k tok/s**，decode **99.4–125.4 tok/s**。
- **c8 / max_context=32768 / --kv-capacity 262144 / slots=32768**（8 个约4.6–5.5k token 的短 prompt，
  max-new8）：startup 6.07s，8 个请求全部完成（后4个约 queue3s），无错误；`[qsa-stream]
  blocks_per_row=8192 n_blocks=65536 n_slots=32768 host=1360MiB slots=680MiB index=160MiB`；
  prefill **6.38–9.49k tok/s**，decode **75.8–77.1 tok/s**（4 个同时?日志逐请求可见排队）。
- **c8 / max_context=86016 / --kv-capacity 688128 / slots=32768**（8 个约4.6–5.5k token 短 prompt，
  max-new1）：启动成功且8个都完成无错误，但 `[qsa-stream] n_blocks=172032 host_total=3570MiB
  slots=680MiB index_total=420MiB`，KV runtime1.13GiB；TTFT骤升到 **77.6–188.5s**（部分 lane
  queue 1m17s–1m39s），prefill仅 **170.9–337.7 tok/s**，说明 c8 在该长上下文显存配置下内存压力
  使性能严重恶化。
- 结论：c=8 **能启动并正确完成并发请求**（至少上述小/中上下文/短 prompt 配置无错误），但
  c8 长上下文配置下性能不可用；尚未测真正的 8×84k 独立长文，也未验证 c8 的 1h soak/decode
  目标。c4 的 ≥120 门槛亦未达；goal 仍 active。

## 37. round 36：decode 缺口的量化归因（QSA streamed 本体无法单独解释 ≥120）

fair 4×≥84k、max-new=64、auto（94.9–95.3 tok/s）的 server 日志给出每请求：
`decodehost ≈ 358 ms`、`decodewait ≈ 308 ms`，即 64 token 的 decode 墙约 **666 ms →
10.4 ms/token**（96 tok/s）。而 `NINFER_QSA_OP_TIMING` 长上下文分拆显示 streamed QSA 的
每层 gqa 总开销 ~0.08–0.12 ms、单层 qsa-t total ~0.145 ms（含 prep/idx/gqa/tail），10 层合计
约 **1.4–1.5 ms/token**（已含 timing 同步的诊断上界）。因此：

- 即使把 streamed QSA 的 GPU/host 开销全部降为 0，理论上限也只是约
  `10.4 - 1.45 = 8.95 ms/token ≈ 112 tok/s`，仍 < 120；
- 缺口的更大头在非 QSA 的每 token host 路径（decodehost ~5.6 ms/token）与 GPU 等待
  （decodewait ~4.8 ms/token），属于通用 engine/q4native 调度与 host expert/CUDA graph
  overhead，不是 4-token slot kernel 能单独闭合的；
- 已验证的 streamed QSA 开销已从最初 parallel resolver 前 ~4 ms/step 降到 ~1.4 ms/step；
  继续只优化 QSA 最多带来 ~10% decode 提升（~95→~105），无法满足 per-lane≥120。

结论：当前代码/配置下 per-lane decode≥120 **不是 QSA streamed 实现的局部缺陷**；若仍要求
120，需要立项优化通用 decode host/GPU 路径（或调整验收目标）。其余 objective 项：单层/
引擎 parity、10层4-lane真实4×≥84k prefill≥6k、1h soak、溢出安全 fallback 均已有证据。
goal 保持 active（未满足 decode 性能门槛，不能宣称生产可用）。

## 38. 新需求（2026-12-15）：262k 默认 / 1m 最大；c=2/4/8 长稳无MTP≥100；TTFT≤5s；MTP/DFlash2 单路≥200

新需求与当前实测/物理账本差距如下（**当前不可交付；需要重新定义范围或做架构级改造**）：

### 38.1 上下文
- 262k 配置启动已实测：c2/c4/c8 均 ready，`[qsa-stream] blocks_per_row=65536`，
  host_total=2720/5440/10880MiB，index_total=320/640/1280MiB；c8/262k 的 KV capacity
  2,097,152 只 resident **20,435/32,768 pages**（不足以8路全长并发）。
- 1m 目前没有实现：`qsa_stream_runtime.cpp` 的 `visible_cap=min(max_context,262144)`、
  `qsa_layer.cpp` 的 visible 也 cap 262144。实测 c2 max_context=1,048,576 启动成功后
  `[qsa-stream] blocks_per_row=65536 n_blocks=131072`，与262k相同，>262k不可寻址。
- 若解除 cap，按当前线性布局（10 layer、2176B/4-token block）所需：

| 配置 | host pinned pool | GPU direct index keys |
|---|---:|---:|
| c2/1m | 10,880 MiB | 1,280 MiB |
| c4/1m | 21,760 MiB | 2,560 MiB |
| c8/1m | 43,520 MiB | 5,120 MiB |

  主机总 RAM 63.7GiB、当时 free 41.9GiB：c8/1m 仅 pinned pool 43.5GiB 已超过 free，另有
  q4native host tier 等。GPU 侧 q4native 常驻权重已 ~20.1GiB，c4/1m 的 index2.5GiB + slots680MiB
  + KV runtime 已把 24GiB 卡顶满；c8/1m 物理不可装。1m 支持需要先把 index/page 表移出 GPU 或
  改为可分页索引、压缩/稀疏索引、多卡或大显存机，并解决位置编码扩展；不是参数开关。

### 38.2 TTFT≤5s
- 真实 4×≥84k c4 的 TTFT 已经 **45.5–45.7s**（prefill7.34–7.53k tok/s/lane，聚合~30k/s）。
- 262k 单路在5s内需 ≥52.4k tok/s/lane；1m 需 ≥210k tok/s/lane。c4×262k 全部TTFT≤5s
  需 ≥210k tok/s 聚合（当前~30k 的7倍）；c8×1m 需 ≥1.68M tok/s（当前~56倍）。
  单张4090 + 当前MoE/稀疏attention结构无可能靠调参达到；需算法/内核/MQ或放宽目标。

### 38.3 并发 decode（无MTP≥100 tok/s/lane）
- 实测锚点：c4/84k no-MTP **94.9–95.3**；c8/32k **75.8–77.1**；c8/86k配置的短prompt
  预填已TTFT77–188s（decode未测）；c2/262k、c4/262k、1m长文未做完整长稳实测（按内存/索引
  账，c4/1m不可装、c8/262k边缘）。
- c4/84k 的 host+wait=10.4ms/token，QSA 10层仅~1.4–1.5ms；即使 QSA 全零上限~112tok/s，
  到262k/1m只会更差，无法保证100。c8更低。故“c2/4/8 在262k~1m长稳≥100”当前不成立。

### 38.4 MTP / DFlash2 单路≥200（max_context=4096,c=1,streamed on，prompt361,max-new64）
两次实测：
- no-spec decode **163.9 / 169.6 tok/s**（本身已低于200）。
- `--spec mtp --draft-tokens 3` 两次 warmup 均在
  `text/layers/0 prefill columns=22: host fill: the lane queue could not read this slice ... NINFER_HOST_FILL_STRICT`
  FATAL，streamed+MTP 当前无法启动服务；需先修复此缺陷。
- `--spec dflash2 --draft-tokens12 --lm-head-draft` 可启动，decode **173.5 / 177.4 tok/s**，
  accepted **44/201=21.9%**；eager 路径+低接受率+无 graph，仍低于200。
  q4native 的 spec 另有历史观察：24 greedy tokens 与 no-spec 非bit-identical（精度问题需单独复核）。

### 结论/需要的决策
这套新指标（默认262k/最大1m、c2/4/8长稳、TTFT≤5s、无MTP≥100、MTP/DFlash2单路≥200）在单张
4090（24GiB，主机64GiB）+ 当前q4native产物上**整体不可同时满足**；1m×c4/8在显存/主机内存
账上已经不可能。需要用户选择：放宽上下文/并发/TTFT目标，或提供更大显存/多卡并单独立项做
索引分页、prefill重写、MTP修复和DFlash2 verify优化。未做新目标前不宣称生产可用。

## 39. 用户决策（2026-12-15）：保留现有硬件；TTFT可放宽；**1m 上下文不可取消**

用户选择「保留现有硬件，调整验收目标」，并明确补充「ttft可以放宽，1m上下文不可以」。因此
更新后的硬目标为：

- **保留**：默认 KV 上下文 262k；**最大 1m 上下文必须可用**（不能从验收中删除）；并发
  c=2/4/8 在 262k~1m 长时稳定；无 MTP 单路 decode **≥100 tok/s**；开启 MTP/DFlash2 后单路
  decode **≥200 tok/s**。
- **放宽**：TTFT≤5s 不再作为硬门槛；记录 prefill/TTFT 基线并持续优化（当前真实4×≥84k c4
  TTFT=45.5–45.7s）。
- 因此需要架构级改造，当前已量到的阻断：
  1. 1m 被 runtime/ops 的 `visible_cap=min(max_context,262144)` 截断，需扩展寻址与位置编码支持；
  2. 当前线性 host pool/GPU direct index 在1m时：c2=10.9GiB/1.28GiB、c4=21.8GiB/2.56GiB、
     c8=43.5GiB/5.12GiB（host/GPU）。需要把 index keys 做压缩/分页（例如4-bit量化 + 分层/
     分块流式索引）并把 KV 从全量 pinned 线性池改为 host 分层/可分页窗口，只把工作集放进
     24GiB GPU 与32k slots；c8/1m 还需控制 pinned host 预算（当前 host 43.5GiB 超 free41.9GiB）。
  3. no-MTP c4/84k 实测95 tok/s、c8/32k76；QSA全部开销仅~1.4–1.5ms/token，需通用 decode
     host/GPU 路径优化（10.4ms/token中host ~5.6ms、GPU wait ~4.8ms）才有机会到100。
  4. MTP streamed warmup 在 `text/layers/0` host-fill FATAL 两次，需先修；DFlash2 k12 单路4k
     实测173.5–177.4 tok/s（accepted21.9%），要≥200需优化 verify/draft/eager路径。
- 记录本轮探针/冒烟日志：`.temp/qsa_stream/ctx_probe_*.log`、`spec_smoke_*.log`。后续工作按
  「1m内存架构 → MTP修复/DFlash2优化 → decode host/GPU优化」推进；TTFT只作报告不设5s拒绝线。

## 40. round 37（新 goal）：1m 的四处硬 cap 清点；MTP strict-fill 绕过可启动但仅110.8 tok/s

- 1m 不支持的直接原因清点为四处：
  1. `src/models/common/text_arch/state/qsa_stream_runtime.cpp`: `visible_cap = min(max_context,262144)`；
  2. `src/models/qwen3_8_flash/execution/qsa_layer.cpp`: `visible = min(batch_text_kv_->max_context(),262144)`；
  3. `src/models/common/text_arch/program/planning/startup.cpp`: `kQsaVisibleCeiling=262144` 用于
     QSA plan/workspace；
  4. `src/ops/softmax_attention/qsa/{indexer_plan.h,indexer.cpp,sparse_gqa.cpp,indexer_select.cuh}`:
     `kIndexerMaxVisibleTokens=262144`/`sparse_gqa envelope<=262144`，且 indexer select 的 per-thread
     candidate 数组按 `kIndexerMaxBlocks/Partition` 编译期定长（扩到1m需从16→64 partitions/4×
     per-thread items，需重新评估寄存器和 workspace）。
  当前 c2/max_context1m 启动日志仍是 `blocks_per_row=65536 n_blocks=131072`，证明 cap 未解除。
- MTP warmup FATAL 来源：`host_expert_residency.h` 的 host-fill strict 分支
  （`NINFER_HOST_FILL_STRICT` 默认拒绝 lane-queue 读不到时走 mapped memcpy）。设置
  `NINFER_HOST_FILL_STRICT=0` 后 `--spec mtp --draft-tokens3`（c1/4k/361prompt/64out, streamed on）
  可启动并完成：startup15.75s、decode **110.8 tok/s**、accepted **37/74=50.0%**、TTFT1.1s。
  同轮 no-spec **160.2 tok/s**；DFlash2 k12 **157.6 tok/s**、accepted44/201=21.9%。均远<200。
  说明 MTP streamed 不是永久不能启动，但 strict-fill 默认配置需修复/解释，且 eager verify 路径下
  spec 反而比 no-spec 慢，需优化后才有200可能。
- next：先做 1m ceiling 的 opt-in 实验开关与 workspace/索引内存方案（不能直接全局改常量，否则
  c4/8 立即OOM）；同时保留上述 strict-fill 诊断日志。

## 41. round 38：opt-in 1M ceiling 落地；c1/1m 启动+短生成通过，c2部分容量，c4 host pinned 分配失败

已实现实验开关 `NINFER_QSA_VISIBLE_TOKENS`（默认仍262144；允许最高1,048,576）：

- `include/ninfer/ops/qsa.h` 新增 `kQsaMaxVisibleTokens=1048576` 与 `qsa_visible_token_ceiling()`；
  runtime/qsa_layer/startup plan 三处 cap 改为读同一 env 值；
- `indexer_plan.h` 把 `kIndexerMaxVisibleTokens` 扩到1M，并保留 `kIndexerLegacyVisibleTokens/
  LegacyMaxBlocks=262144/65536`；`indexer_select.cuh` 的 finish kernel 改为
  `template<Partition, MaxBlocks>`，默认262k仍用旧32-items/thread 实例（避免默认性能回退），
  >262k才用新128-items实例；`indexer_launch.cu` 按 `a.columns` dispatch；`sparse_gqa.cpp`
  visible 检查改为 `kQsaMaxVisibleTokens`（默认由调用者env ceiling限制）。
- 回归：重编 `ninfer_qsa_streamed_indexer_test`、`layer_test`、`gqa_test` 全部 PASS（含
  fallback cases），默认262k行为不变。
- 实测（RK4v4, c=1, max_context=maxkv=1,048,576, slots32768, NINFER_QSA_VISIBLE_TOKENS=1048576）：
  启动9.0s ready；`[qsa-stream] blocks_per_row=262144 n_blocks=262144 host_total=5440MiB
  slots=680MiB index=640MiB`；KV 1,048,576 tokens、pages16384/16384 resident、runtime1.67GiB；
  361-token prompt max-new1 成功，TTFT147ms、prefill2.48k（说明1m寻址/索引envelope路径能跑通）。
- c2/1m opt-in 启动 ready（9.5s）：host_total10880MiB、index1280MiB、blocks_per_row262144、
  n_blocks524288；但 KV capacity2,097,152只 resident **20069/32768 pages**
  （=1,284,416 tokens，约1.22路full-1m），即2路1m全长并发尚未满足。
- c4/1m opt-in 启动在 runtime 阶段失败：
  `FATAL ... | initializing runtime | kv stream host pool: cudaHostAllocMapped failed`
  （host pool21760MiB pinned分配失败；与预期 host pinned/GPU内存压力一致）。
- 结论：1m 的「寻址/内核 envelope」路径已打通到c1并能短生成；要满足 c2/4/8 长稳1m，下一步必须
  把全量 `KvStreamHostPool` 改为 host 分层/可分页窗口（并处理 pinned上限/工作集上传）以及把
  GPU direct index keys（c4/1m2.5GiB、c8/1m5GiB）压缩/分页；当前c4直接OOM确认这条架构路是必需。

## 42. round 39：streamed 模式移除未使用的旧 page-major QSA index planes；c2/c4 1m 启动恢复

- 修改 `decoder_state.cpp`：streamed_qsa 时 `plan_cache` 只分配 QSA tail planes（streamed 仍
  依赖 before/after tail state），不再分配旧的 page-major `q.index`；constructor 对 streamed
  要求 `q.index` 为空并跳过 `qsa_index_` binding。旧 page-major index 在 streamed 模式完全
  不被访问（qsa_layer 的 non-streamed 分支才 build index_cache）。
- 释放的重复显存约在 c4/1m=2.5GiB、c8/1m=5GiB（262k/c4约0.64GiB；短上下文 c4 4k smoke
  runtime 377.9→366.5MiB，输出正常）。
- 重编 serve 后 c4/4k smoke 正常（4 lane 输出正常、TTFT77–762ms、decode105–126 tok/s）。
- opt-in 1m 实测变化：
  - c2/1m：启动9.3s ready；`pages 32768/32768 resident`（KV 2,097,152 tokens=2×1m 全量
    resident）；host10880MiB/index1280MiB/runtime778MiB/free2.04GiB。
  - c4/1m：启动22.1s ready（此前在 host pool 分配失败）；`blocks_per_row=262144 n_blocks=1048576
    host_total=21760MiB slots=680MiB index=2560MiB`，KV65,536/65,536 pages resident、runtime862MiB；
    随后4路短prompt（323–417 token，max-new4）全部成功，lane0–2 TTFT1.8s、lane3 queue后再
    2.5s，decode91–130tok/s（短生成非性能结论）。
- 尚未解决：c8/1m 的 host pool43.5GiB pinned 仍超当前主机 free/limit（需 host 分层/可分页
  窗口）；c2/c4/1m 只做了短生成启动验证，尚未做真实1m长文 prefill/decode/长稳；GPU index
  c4/1m 2.5GiB、c8/1m5GiB 尚未压缩/分页。下一步仍是 host pool paging + index压缩。

## 43. round 40：c8/1m host pool 失败定位（非 slots）；managed host内存尝试失败；c4/1m 16k预填暴露 1m envelope 的索引开销

- c8/1m（env visible=1m, max_context1m, kvcap8,388,608）启动：即使把 slots 降到4096，仍在
  runtime 阶段 `kv stream host pool: cudaHostAllocMapped failed`；free RAM 42.1GiB，而
  host_total=43520MiB，确认不是 slots/索引显存，而是全量 pinned host pool 超过主机 pinned/可用内存。
- 试过 env-gated `NINFER_QSA_HOST_MANAGED=1`（把 host pool 改为 cudaMallocManaged，保持同一
  UVA 线性视图）：c8/1m 启动约48s后仍 `cudaMallocManaged failed`；c4 未再验证。该实验代码
  已回退（git checkout kv_stream.h/.cu），不留在产品路径，属于负结果：managed 无法解决43.5GiB
  主机侧容量问题。
- c4/1m 配置（已可用启动）跑4路约16k-token prompt（64000 chars）：启动20.1s；
  prefill 日志每30s才完成2048 token，`throughput | prefill ~409 tok/s (2048 tok)` 后紧跟
  20s `[hang] no scheduling pass for 20s | phase=prefill step` 和 `[prefill-reject] batch a=1 b=4`，
  有效聚合仅约68 tok/s；5分钟仍未完成16k prompt，已中止。说明1m visible envelope 让 indexer
  workspace/扫描代价（columns262144）在 prefill 每个chunk都巨大，即使TTFT放宽也不可用；
  必须对 indexer 做分块/层次化/压缩索引，不能只扩 ceiling。
- 下一步架构拆解：host KV 不能全量 pinned（需 host 分层/分页窗口），index keys 必须压缩+分块
  扫描（GPU5GiB at c8/1m BF16不可容纳，且1m envelope扫描耗时不可接受）。

## 44. round 41：动态 prefill indexer envelope 试验无效；max_context>ceiling 增加硬保护

- 实验：prefill chunk 有 host-known `pass_visible`（text.cpp 的 active_qsa_visible_tokens_），
  试着把 `QsaIndexerExecutionEnvelope.max_visible_tokens` 从固定1m改为 `pass_visible`（decode
  保持固定 envelope），以避免每个chunk按262144 columns扫描。短上下文 c4 smoke 输出正常
  （hashes与基线一致）；但 c4/1m 配置的4路约16k-token prompt仍每30s推进2048 token+
  `[hang] no scheduling pass for 20s`，有效仍约68 tok/s aggregate，没有改善。日志中host CPU
  200–300%、GPU空闲20s，说明主要卡点是 host 内存/pinned page压力（21.25GiB pinned host pool
  接近主机可用内存）而非单纯indexer扫描；该实验代码已回退。
- 配置安全隐患修复：此前测 `max_context=1m` 但未设置 NINFER_QSA_VISIBLE_TOKENS（visible
  ceiling=262144）会以65536 blocks/row运行却在更大上下文请求后出现
  `cudaErrorIllegalAddress`。现在 `QsaStreamRuntime` 构造时检查
  `max_context > qsa_visible_token_ceiling()` 直接抛清晰 invalid_argument，拒绝启动：
  `QSA stream runtime: max_context exceeds the visible-token ceiling (1048576 > 262144);
  set NINFER_QSA_VISIBLE_TOKENS up to 1048576 before requesting >262k context...`。
  实测 max_context=1m 无 env 启动4.4s内干净FATAL，不再进入非法寻址。
- 结论：host KV 分层/分页是c4/1m（prefill性能）与c8/1m（启动内存）共同的前置；必须先做，
  然后才是 indexer 扫描/压缩优化。

## 45. round 42：c4/1m prefill停顿不是 graph、managed也不能解；c1/1m短prompt快（0.5s/7.65k prefill）

- 关闭CUDA graph（`--no-cuda-graph`）重跑 c4/1m 4路16k prompt：启动38.6s，但 prefill 仍每
  30s 才2048 token、20s `[hang] no scheduling pass`、host CPU300–500%，有效仍约68 tok/s；
  graph不是根因。
- 再次opt-in试 `NINFER_QSA_HOST_MANAGED=1` 跑同 c4/1m 16k：启动29.1s，prefill模式完全相同
  （token吞吐/20s gaps不变）；managed不能解决，已回退。
- 对照 c1/1m（同上1m visible/host5440MiB/index640MiB）3717-token prompt：启动6.5s、
  TTFT489ms、total506ms、prefill7.65k tok/s、decode174 tok/s，正常。说明1m envelope在单路
  短/中 prompt 可用，c4/1m 的停顿只在多路/大上下文与内存压力下出现（host pool21.25GiB+4lane
  KV/workspace），不是单层QSA Op慢（c1 timing单层gpu~0.1ms，但注意 timing event sync在
  capture中会触发cudaErrorStreamCaptureInvalidated，需配--no-cuda-graph）。
- 复测 c2/1m 启动时（此前free42GiB成功）因主机free降到~21GiB后在host pool分配再次
  `cudaHostAllocMapped failed`；反复探测后OS standby/cache/驱动占用使pinned分配极其脆弱，
  证明全量pinned host pool不可依赖，必须改 host分层/可分页。
- 下一步：实现 host KV 分层/可分页（只将工作集/活跃块放在 pinned UVA，冷块在pageable/
  文件式后备）；这是c8/1m启动、c4/1m prefill与长稳的共同阻塞。

## 46. round 43：host-tier 架构设计与现有基础设施调研

调研了旧 paged KV 已有 `HostKVArena`/`KVSpillFile`/`HostKVExtentStore`（64-token page extents，
CPU恢复/正常GPU paged路径），但 QSA streamed 的 prepare/upload/fallback 都需要 4-token block
的 GPU 可见线性 UVA 指针，不能直接接入稀疏 page/file store。已在
`docs/maintainer/qsa-1m-host-tier-architecture.md` 记录分阶段设计：
- Phase A：固定 pinned working window + global→window remap table + pageable/file backing；
- Phase B：prepare 改用 device staging/D2H，upload 走 pinned staging/CPU/async copy；
- Phase C：GPU index keys 量化/压缩（c8/1m 5.12GiB→需降到≦~2.56GiB）+ 分块 indexer；
- 验收加入默认262k/最大1m c2/c4/c8启动不依赖OS free RAM、1h长稳和无MTP/spec门槛。
本轮无产品代码变更；下一步从 Phase A 的 `KvStreamHostPool` 重映射层 + prepare/upload 测试
开始。

## 47. round 44：DFlash2 k6 单路 4k 短上下文首次达到 ≥200（362.3 tok/s）；MTP仍低

在 c1、max_context4096、streamed on、prompt361 tokens、DFlash2 pack-native 下做 draft window sweep
（`NINFER_HOST_FILL_STRICT=0`，64 output）：

- no-spec：162.9 tok/s
- DFlash2 k3：**203.0 tok/s**，accepted38/73=52.1%
- DFlash2 k6：**301.8 tok/s**，accepted49/78=62.8%
- DFlash2 k12：173.2 tok/s，accepted44/201=21.9%
- MTP full k3（strict0）：110.8 tok/s，accepted37/74=50.0%
- MTP optimized k3（strict0，`--lm-head-draft`）：**87.0 tok/s**，accepted38/75=50.7%（更慢）

对 DFlash2 k6 用默认 host-fill strict（不设 NINFER_HOST_FILL_STRICT）在相同c1/4k、max-output
256 复测：decode **362.3 tok/s**、accepted **204/302=67.5%**、TTFT98.4ms、total804ms；
同轮 no-spec 256 输出为177.6 tok/s、TTFT95.7ms。**DFlash2 k6 单路短上下文已满足 ≥200 门槛**；
但 MTP（full/optimized k3）仍远低于200，且262k~1m长上下文下 spec 性能尚未验证。
另外 MTP full/optimized 在 strict默认下仍会 warmup FATAL（strict0才可启动），该缺陷仍待修。

## 48. round 45：DFlash2 k6 单路78k长文 decode 212.7 tok/s（≥200）

- 配置：c1、max_context262144、kv-capacity262144、rk4v4、streamed on、slots32768、prompt
  78,004 tokens、max-new64、`--spec dflash2 --draft-tokens 6 --lm-head-draft`，默认strict。
- 实测：startup5.53s；TTFT **17.9s**，total18.2s；prefill4.38k tok/s；**decode 212.7 tok/s**；
  accepted **42/126 = 33.3%**；输出64 tokens正常。
- 启动账：`[qsa-stream] layers=10 blocks_per_row=65536 n_blocks=65536 n_slots=32768
  host_total=1360MiB slots=680MiB index=160MiB`；KV 4096/4096 pages resident、runtime652.8MiB；
  `kv-tier` 日志显示WDDM evictable预算不足的警告（free2.04GiB下），但本run完成无错误。
- 至此 DFlash2 k6 单路已在 **4k 短上下文 362.3 tok/s** 和 **78k 长上下文 212.7 tok/s** 两档
  超过≥200；MTP（full/optimized k3）仍87–111 tok/s、默认strict warmup FATAL未修；1m/c2/c4/c8
  spec 长稳未验；无MTP decode≥100 仍未达（c4/84k95、c8/32k76）。

## 49. round 46：无MTP c1/78k=155.9、c2/78k=114–116（c2≥100）；c4仍95、c8仍76

- c1、max_context262144、kv-capacity262144、slots32768、prompt78,004、max-new64、no-spec：
  startup5.03s、TTFT9.9s、prefill7.89k tok/s、**decode155.9 tok/s**、output64正常；KV
  4096/4096 pages resident、runtime595.7MiB。
- c2 同配置（两路76,968/78,004 tokens）：startup5.53s、TTFT24.7/25.0s、prefill5.15/7.79k、
  **decode114.4/115.6 tok/s**（均≥100）、output64正常；`[qsa-stream] host2720MiB slots680MiB
  index320MiB`，KV8192/8192 pages resident、runtime718.1MiB。
- 因此目前无MTP≥100的实测：c1 155.9、c2 114–116 达标（78k/262k配置）；c4/84k 94.9–95.3、
  c8/32k 75.8–77.1 未达；c4/c8 的262k~1m长稳仍未测。DFlash2 k6单路4k362.3/78k212.7已≥200；
  MTP仍87–111且strict warmup FATAL；1m/c8 host paging仍阻塞。

## 50. round 47：c4 在 262k配置 + 4路77–85k prompt 实测 decode 102.7–106.2（本次≥100）

- 配置：c4、max_context262144、kv-capacity1,048,576、slots32768、rk4v4、streamed on、
  prompts76,968/78,004/84,047/85,421 tokens、max-new64、no-spec。
- 实测 startup6.03s；TTFT50.0–53.4s；prefill5.12–7.54k tok/s（lane2/3约5.1–5.3k）；
  **decode 102.7 / 105.1 / 105.5 / 106.2 tok/s**，本轮4 lane均≥100；总延迟53.8–54.1s。
- 启动账：`[qsa-stream] host_total=5440MiB slots=680MiB index=640MiB`；KV16384/16384 pages
  resident、runtime741.1MiB、free2.21GiB。注意此前 fair4×84k（maxctx86016、不同prompt组合）
  的稳态为94.9–95.3 tok/s，说明短64-token测量/负载有5–10%波动；c4≥100仍需多次重复+长稳
  测试才能作为稳定达标结论，当前只能记录「本次达标」。
- c8/32k仍75.8–77.1未达；c8@262k~1m长稳与host paging/1m仍未解决；spec/DFlash2单路≥200
  仍只有DFlash2 k6（4k362.3/78k212.7），MTP仍低/默认strict FATAL。

## 51. round 48：c4 复测 99.5/98.6/104.8/107.4—— lane波动使≥100仍不稳定

- 同 c4/maxctx262144/kv1048576/slots32768/no-spec、同4 prompt（76,968/78,004/85,421/84,047）、
  max-new64第二次运行：startup6.53s；TTFT40.8–43.2s（比上一次50–53s快，说明host负载波动）；
  prefill7.47–7.67k；**decode99.5 / 98.6 / 104.8 / 107.4 tok/s**；lane0/1（前两个prompt）低于100，
  lane2/3高于100；平均约102.6但按per-lane≥100不通过。总时间43.5–43.8s；KV16384/16384
  resident/runtime741.1MiB。
- 结合上一次102.7–106.2与公平fair4×84k的94.9–95.3：c4 decode在约95–107区间波动，当前
  不能声称「c4 per-lane稳定≥100」。需要查明host调度波动（decodehost336–414ms）并做
  ≥10分钟重复/长稳统计；1m host paging仍未做。

## 52. round 49：Phase A host-tier scaffold 落地并通过单测（尚未接入热路径）

用户批准架构改造阶段并恢复目标；新增 `kv_stream_host_tier.{h,cpp}`：
- `backing_`：全量 block 的 pageable CPU authority（malloc，未做文件spill策略）；
- `window_host_/window_device_`：有限 pinned UVA working window，默认 min(n_blocks,32768) blocks；
- `slot_table_host_` + device mirror `slot_table_device_`、`slot_block_`、clock 替换；
  `pin_block(global)` 将 block 从 backing 载入窗口（先 flush/evict victim 回 backing）；
  `flush_block/flush_all`、`publish_mapping()`、`write_backing_block` 等 API；
- 新单测 `test_qsa_stream_host_tier.cpp` 注册为 `ninfer_qsa_stream_host_tier_test`，覆盖
  mapping、窗口内容、时钟淘汰、eviction flush、device table mirror、window device view、
  repin restore，全部 PASS。
- 当前 runtime/ops 仍使用旧的 pinned `KvStreamHostPool`，尚未把新 tier 接入 prepare/upload/
  sparse fallback；下一步 Phase B 需要 device-staged prepare 与 host-driven upload/prefetch，
  以及把 `host_data`/slot table 传给 kernel 重映射，才能解决 c8/1m 启动与 c4/1m prefill 压力。

## 53. round 50：Phase A 单测补 GPU-view 写入验证；Phase B 接入点分析

- `test_qsa_stream_host_tier` 增加经 `window_device_base()` 的 GPU/UVA 写入路径（cudaMemcpy
  H2D 到 mapped device pointer）→ `flush_block` 回 backing → eviction/repin 恢复校验，单测仍 PASS。
- 接入点分析（写入架构文档）：
  - `prepare_cache.cuh::prepare_kv_streamed` 直接以 `stream_host_blocks + global*block_bytes`
    向 pinned host 写 KV；接 tier 需要把 global block 映射到 pinned window slot，并处理窗口替换，
    且 CPU 必须在 kernel 前 pin 目标块，kernel 后 flush。当前 qsa_layer 无 host-known positions，
    需要新增 host-side position/block-id 通道或在 device 上 staging。
  - `kv_stream_upload_missed` 目前直接在 GPU 读 host_blocks_device；接 tier 需要 host-driven
    miss-list readback + 从 backing pin 到窗口再 H2D（或 device staging/cudaMemcpyAsync），
    这是 decode 路径的关键延迟项，需 benchmark。
  - sparse fallback 仅在 resolver overflow/slots不足时读 host；正常 n_slots=32768 > 单步 selection
    并集，可先要求 overflow 时失败/重试，避免让 sparse kernel 读未 pin 的 cold block。
- 尚未改热路径；下一轮优先实现 host-driven upload API + 小规模单元测试，再决定 prepare 的
  host position 通道。

## 54. round 51：Phase B host-driven upload helper 落地并单测通过

- `KvStreamHostTier::upload_blocks_to_device(globals, slots, count, device_slots, stream)`：
  - 对每个 global block 调 `pin_block`（必要时淘汰并在 backing 前 flush victim）；
  - 从 pinned window host pointer 对目标 device slot 发起 async H2D `cudaMemcpyAsync`；
  - 要求 count≤window_blocks（超窗显式抛 invalid_argument，避免 pin 过程中覆盖未完成copy源）。
- 单测新增：构造 device_slots、上传 globals{4,5,6} 到 slots{3,0,2}、同步后D2H校验每个slot字节
  与backing pattern一致；并验证超过 window 的 upload batch 被拒绝。`ninfer_qsa_stream_host_tier_test`
  PASS。
- 该 API 目前仍是独立 helper，未接入 `qsa_layer`/resolver；下一步要处理 miss-list readback
  或 device staging，以及 prepare 写路径；注意 async copy 未完成前不可再 pin/flush 同一个 window。

## 55. round 52：Phase B host-driven missed upload 接入 kv_stream 并单测通过

- 新增 `kv_stream_upload_missed_host(KvStreamDeviceState&, KvStreamHostTier&, stream)`：
  - synchronize 当前 stream
  - 读取 ctl[2] misses / ctl[3] overflow（明确 overflow 抛错）
  - 把 miss_block/miss_slot 小列表读回 host，校验范围
  - 调 `KvStreamHostTier::upload_blocks_to_device` pin miss blocks 到 bounded window 并
    queue pinned→device slot 的 async H2D copy；最后同步，确保窗口在下次 pin 前可安全替换
  - miss count 超过 n_slots 或 window_blocks 显式抛 runtime_error
- 新单测 `test_qsa_kv_stream_host_upload.cpp`（注册 `ninfer_qsa_kv_stream_host_upload_test`）：
  - 构造8 blocks/8 slots/16B block、window4、ctl miss{5,7}→slots{2,5}，上传后校验 slot 字节
  - overflow=1 必须抛错且 slots 不变
  - miss数>window（5>4）必须抛错
  - misses=0 为 no-op
  全部 PASS。
- 尚未把该函数接入 `qsa_layer`（需要把每层 host pool 替换为 per-layer host tier 并处理
  prepare 写路径），因此仍不是可运行的1m产品路径；但 host-driven resolver→upload 桥已可用。

## 56. round 53：resolver + host-driven upload 组合入口 `kv_stream_resolve_qsa_host_step`

- 新增 `kv_stream_resolve_qsa_host_step(state, host_tier, ids, counts, positions, valid,
  table_rows, tokens, batch, blocks_per_row, cap, stream)`：校验 block_bytes/n_blocks 后调用
  resolver，再接 `kv_stream_upload_missed_host`。
- 单测 `test_qsa_kv_stream_host_upload.cpp` 增加端到端用例：reset state，构造 device
  positions{5}/valid{1}/table_rows{0}/ids{0}/counts{1}，blocks_per_row8，调用 host step；
  验证 tail block1 与 selected block0 均被 resolver 选中并由 host tier 上传到 slot，逐字节
  与 tier backing pattern 一致。全部 PASS。
- 仍未接入 `qsa_layer`（prepare 写路径是下一关键）；目前只是可直接替换 legacy
  `kv_stream_resolve_qsa_step` 的纯 Op 层桥接，便于后续逐层切换调试。

## 57. round 54：prepare streamed fork 支持 host-tier 窗口重映射并 parity 通过

- `QsaPrepareStreamCache` 新增 `host_window` / `host_slot_table`；`PrepareArguments` 同步新增
  `stream_host_window`/`stream_host_slot_table`，由 prepare_launch 透传。
- `prepare_kv_streamed` 在提供了 host remap 时：`host_slot = stream_host_slot_table[global]`，
  `host_slot>=0` 才写 `stream_host_window + host_slot*block_bytes`；否则跳过 host write（保留
  slot write-through）。未提供 remap 时保持旧线性 `stream_host_blocks` 路径。
- prepare 公共校验允许 host remap 模式（`host_slot_table && host_window`，host_blocks 可空），
  并检查窗口16B/表4B对齐；旧线性路径校验不变。
- `test_qsa_streamed_prepare.cpp` 新增 `tiered` 参数：用 `KvStreamHostTier` 全量 backing 初始化
  0xcd、pin所有块并publish映射，prepare 通过 `window_device_base()+device_slot_table()` 写入；
  完成后 `flush_all` 校验 host 字节与旧paged参考 bit-identical；BF16与rk4v4各加一例。
  测试 PASS（全部12 cases，含新增2例）。
- 这证明 prepare 内核可在 pinned window 地址上工作；仍未在 qsa_layer 中按 host-known block Ids
  pin 目标块并 flush，所以尚未切到1m热路径；下一步需要 host-side position/block-id 通道。

## 58. round 55：env-gated host tier 接入运行时，c4/1m 4×16k prompt首次端到端跑完（但极慢）

- 新增 env `NINFER_QSA_HOST_TIER=1`（默认off，旧pinned路径保持）与可选
  `NINFER_QSA_HOST_TIER_WINDOW`；`QsaStreamLayerRuntime` 持有 `KvStreamHostTier`。
- `KvStreamHostTier` backing 对 >=512MiB 的 pool 自动改用磁盘临时文件映射（Windows
  CreateFile+DeleteOnClose+CreateFileMapping+MapViewOfFile；可用 `NINFER_QSA_HOST_TIER_FILE=0`
  禁用），避免 c4/1m 的22.8GB backing 直接 commit 导致 bad_alloc；小测试仍 malloc。
- qsa_layer 的 tier prepare 路径：从 device 读回 positions/valid/table_rows（cudaMemcpyAsync+
  stream sync），去重算出每个写 token 的 global block，pin 到窗口、publish mapping，用
  host_window+host_slot_table 调 prepare；kernel stream sync 后 flush 目标 blocks 回 backing。
- tier resolver 路径调用 `kv_stream_resolve_qsa_host_step`；sparse GQA 接收 window device
  view 作为 fallback pointer（host step 对 overflow 抛错，正常选中集须全在 slots）。
- 实测 c4/4096 host-tier + `--no-cuda-graph`：4 requests 完成（输出8），startup4.5s；
  因 tier 路径含每层 sync，必须禁用 graph；outputs可作为路径冒烟（q4native本身跨run hash有波动）。
- **c4/1m（max_context1m, kv-capacity4m, visible1m）4×约16k-token prompts host-tier +
  no-graph：startup10.5s，4路全部完成（每路16输出，无FATAL/CUDA错误），但总耗时
  **285.9–286.3s**、TTFT **253.7–285.7s**（4m13.7–4m45.7s）、prefill **228.9–232.7 tok/s**、
  decode **30.3–50.7 tok/s**。此前同配置pinned版本prefill~68tok/s且20s hang未完成；host tier
  使其能跑完，但 per-layer host metadata sync + backing cold读写导致性能不可用，需要下一阶段
  消除同步/异步 staging。
- 仍待：c8/1m GPU index(5.12GiB)在24GiB卡上仍会OOM（host tier只解决host pool）；需index压缩；
  需要优化 host tier 的 sync/readback 与 prepare/upload 重叠，才能回到100/200目标。

## 59. round 56：host-tier 下 c1/1m短prompt仍快；c8/1m启动首次成功（此前 pinned OOM）

- c1/maxctx1m/streamed/host-tier/no-graph、3717-token prompt：startup5.53s、TTFT514ms、
  total539ms、prefill7.28k、decode118.1 tok/s，正常；说明 tier 路径本身对小 batch 短/中 prompt
  开销很小（与 pinned c1 的0.5s相当）。
- c8/maxctx1m/kv-capacity8,388,608/visible1m/host-tier/no-graph 启动：**ready 7.0s**；
  `[qsa-stream] layers=10 blocks_per_row=262144 n_blocks=2097152 n_slots=32768 host_tiered=1
  host_total_mib=43520.0 slots_total_mib=680.0 index_total_mib=5120.0`；
  `capacity | KV 8,388,608 tokens ... pages 131,072/131,072 resident ... runtime1.00GiB free2.16GiB`。
  此前同配置 pinned host pool 直接 `cudaHostAllocMapped failed`；host tier 用 bounded window+disk
  backing 后 c8/1m **首次启动成功**，说明 host pool 容量阻塞已解除（GPU 侧 index 5.12GiB 本次也装下）。
- 仍未做 c8/1m 实际生成/长稳；c4/1m 4×16k 的 host-tier 运行虽完成但仅约229tok/s prefill/
  30–51tok/s decode（~286s），瓶颈是 host-driven upload 的逐层同步与 cold backing I/O；
  下一步需异步/device-staged upload 与更热working window，不能宣称性能可用。

## 60. round 57：host-tier 性能剖析——每次layer的同步/读回主导，不是传输字节

新增 env `NINFER_QSA_HOST_TIER_STATS=1` 统计（仅诊断输出，默认关闭）：
- `[qsa-host-prepare] layer=… tokens=… blocks=… window=… total=…ms`
- `[qsa-host-upload] misses=… window=… block_bytes=… bytes=…`

实测 c4/1m host-tier/no-graph、4路约2k-token prompt（脚本输出total1.6–7.1s/lane）：
- 170条 prepare 统计：target blocks min1/max512，prepare total **min0.31 / avg47.4 / max189.5ms**
  （tokens出现2048、2042等；短PLE warmup22tokens为2ms左右）。
- 90条 upload统计：misses min1/avg192.2/max512；**总传输仅0.04GB**，却夹在每层
  synchronize/D2H metadata读取与 upload同步中。故带宽并非瓶颈；层次化的 host同步与
  prepare metadata readback是主因（典型prepare 10ms级以上 × 每token多layer）。
- c1/1m host-tier 3717-token prompt仍仅TTFT514ms/decode118，说明单lane小上下文同步次数少且
  很快；c4/1m 16k时许多 chunks×layers 累积成分钟级。
- 优化方向确定：把 positions/valid/table_rows host-known元数据从引擎传入（避免每层D2H sync），
  prepare 用异步 device staging / event保护 flush，host-driven upload 改异步/批量；
  c8/1m启动已经成功(ready7.0s, index5120MiB, pages131072/131072 resident)，下一步也需实测生成。

## 61. round 58：保守 prefill 预 pin 区间 + GPU window upload fast path，c4/1m 16k 从286s降到17.5s

关键优化（env host-tier 路径）：
- 当 pass 有 host-known `active_qsa_visible_tokens_` 且
  `table_rows * ceil(visible_tokens/4) <= window_blocks` 时，prefill 不再读回 positions/valid：
  直接为所有 table row 的 `g=0..ceil(visible/4)-1` 预 pin 全部可能 block，publish mapping；
  prepare 在窗口上异步写入，**不立即 sync/flush**，用 `tier_window_dirty` 跟踪；仅当后续 pin
  需要超过 free_slots 时才 stream sync 后再 pin（release_slot 会在淘汰时把 victim flush 回
  backing）。超出 window 的 fallback 仍走旧 metadata readback/host-driven 路径并在切换前 sync。
- 新增纯 GPU `kv_stream_upload_missed_window`：worker kernel 对每个 miss block 查
  `device_slot_table`，从 `window_device_base + slot*block_bytes` 拷贝到 device slot；
  host_slot<0 时置 ctl[3]（不访问非法内存），无需 host readback/sync。
- qsa_layer tier resolver：conservative prefill 用 `kv_stream_resolve_qsa_serial` +
  `kv_stream_upload_missed_window`；非保守/decode 保留 `kv_stream_resolve_qsa_host_step`。

实测（c4/maxctx1m/visible1m/slots32768/host-tier/no-graph，4路约15.8–16.9k tokens，max-new16）：
- 优化前：总耗时285.9–286.3s、TTFT253.7–285.7s、prefill228.9–232.7tok/s、decode30.3–50.7tok/s。
- 优化后：startup5.54s；**总耗时17.5–17.8s、TTFT15.2–17.6s、prefill3.71–3.88k tok/s、
  decode59.9–69.2 tok/s**；4路全部16输出、无错误（lane hash仍受q4native run波动影响）。
  c4/4096 host-tier短smoke也正常。
- 仍待：decode (active_qsa_visible_tokens_=0) 仍走 host-driven upload 同步路径，decode约60–69tok/s；
  visible范围超过window的更大上下文（如c4 >32k tokens）会落回慢 fallback；c8/1m生成未测；
  需要扩大/分层window或device-staged upload，才能把1m全段/长稳做到≥100tok/s。

## 62. round 59：decode 主机位置元数据接入，decode tier prepare 从47ms→0.3ms

- `TextContext::ordinary_decode_batch` 新增 `host_cache_positions` span（decode.cpp 从
  `state.host_ingress.cache_positions` 取 batch 前缀），内部绑定到新成员
  `active_qsa_positions_host_`。
- qsa_layer tier prepare：width==1 且 host positions 可用时，直接取 max(p+1) 为
  `pass_visible_host`（不再每层 D2H readback positions/valid/table_rows）；若
  `table_rows*ceil(visible/4)<=window_blocks`，decode/prefill 都走保守预pin + GPU window upload
  的 direct 路径，不再 host-driven sync。
- 实测 c4/1m/no-graph、4路约2k-token prompt（NINFER_QSA_HOST_TIER_STATS=1）：
  全部 **290条 prepare 都是 direct=1**；decode 每条 token 的 prepare total
  **0.25–0.37ms/layer**（此前 host-driven 峰值/均值高至47ms/layer）；4条请求输出4，
  decode 69.9–115.6 tok/s，prefill1.10–1.17k tok/s。
- 同16k prompt复测波动大（一次17.5s快，一次59.8s、prefill1.0–1.2k、decode37–46），
  说明 host-tier direct 性能受主机/文件映射状态影响明显；还不能宣称稳定。
- 当前 fast path 仅当 `table_rows*ceil(visible/4)<=window_blocks`（c4 262k需 window约1M blocks、
  c8 262k需2M blocks，远超当前32768）；超出仍走旧 host-driven慢路径。下一步需扩大/分层
  window或改变pin粒度，并做重复基准；c8/1m生成性能未测。

## 63. round 60：c4/262k配置用 window=262144 全段覆盖 fast path，decode 98–99.5、prefill 5.4–5.7k

- 设置 `NINFER_QSA_HOST_TIER=1`、`NINFER_QSA_HOST_TIER_WINDOW=262144`、`--no-cuda-graph`，
  c4/max_context262144/kv-capacity1,048,576/slots32768、4路76,968–85,421-token prompts、
  max-new64、visible=262144。
- 实测 startup6.55s；4路全部完成64输出无错误；TTFT56.8–59.0s、prefill5.41–5.65k tok/s、
  **decode98.0–99.5 tok/s**；total59.4–59.6s。
- host tier pinned window 262144 blocks/layer 的可行性得到验证（c4/262k n_blocks=262144，
  window可覆盖全段；TTFT/吞吐比pinned默认无graph路径差一些：pinned默认c4/262k 98.6–107.4）。
  这证明 enlarged window 能覆盖默认262k的c4；但 window需显式env（默认仍32768），且c8/262k需
  524288 blocks、c4/1m需1048576 blocks，当前主机内存上不可同时all-pinned，需要自动分层窗口。
- 下一步：按 (table_rows, max_context, 可用host预算) 自动选择/分层window；超出时按region
  pin/异步upload，避免全量fallback；c8/262k与1m全段长稳仍待。

## 64. round 61：host-tier 默认 window 按几何自动放大到覆盖 c4/262k；c4/262k 16k 实测8.5s

- `qsa_stream_runtime.cpp` 新的默认 window 规则（无 env 时）：
  - `n_blocks <= 262144`：window = n_blocks（覆盖 c4/262k 全段=262144 blocks；10层共5.7GiB pinned，
    已实测可分配）
  - 更大几何（c8/262k n_blocks524288、c4/1m1,048,576、c8/1m2,097,152）：保持32768，避免
    c8/1m 用262144窗口时 cudaHostAllocMapped 失败（本次实测该失败并回退）
  - ENV `NINFER_QSA_HOST_TIER_WINDOW` 仍可显式覆盖。
- 验证：
  - c8/maxctx1m/visible1m/kv8388608/host-tier/no-graph 启动仍 ready7.1s，n_blocks2097152、
    index5120MiB、KV131072/131072 pages resident。
  - c4/maxctx262144/kv1048576/slots32768/host-tier/no-graph、4路约15.8–16.9k prompts，
    **未设置 window env**（自动262144）：startup6.55s、TTFT7.4–8.5s、total8.5–8.6s、
    prefill7.84–8.07k tok/s、decode92.3–98.5tok/s，4路16输出无错误。
  - 相比之前 c4/262k 默认window32768的fallback/异常波动，现在默认自动走direct fast path；
    decode仍略低于100（~92–99），需进一步优化/window/调度。

## 65. round 62：扩大window到c2/c4 1m的自动规则不稳定，已回退到安全几何规则

- 尝试把 host-tier 默认 window 规则扩为：`table_rows<=4` 且 n_blocks>262144 也默认
  window=262144（c4/1m需 pinned570MiB/layer×10=5.7GiB）。一次显式 `NINFER_QSA_HOST_TIER_WINDOW=262144`
  c4/1m启动成功(ready7.5s)，但随后同几何自动window的 c4/1m 4×16k run 在启动阶段
  `kv stream host tier: cudaHostAllocMapped failed`（runtime555ms FAIL）；说明5.7GiB pinned
  window在c4/1m/当前free RAM状态下不能稳定保证（OS/文件映射/pinned碎片影响）。
- 已回退该规则，保留安全默认：仅 `n_blocks<=262144` 自动window=n_blocks（c4/262k全段），
  其他几何默认32768（c8/1m启动ready7.1s已验证）；环境变量显式窗口仍可用于实验，但生产
  不能假定5.7GiB额外pinned一定可分配。
- c4/1m在window32768下仍可覆盖<=16k visible的direct fast path（已测16k），更大上下文会
  走host-driven fallback；需要真正的分层/分region窗口与更稳的host内存预算，而不是简单
  把window放大到262144。

## 66. round 63：host-tier window 分配失败重试（显式大窗口降级）；c4/1m自动放大仍因warmup显存失败回退

- `QsaStreamRuntime` 构造新增 window 分配 retry：若带 window 的
  `QsaStreamLayerRuntime` 构造抛异常（典型 `cudaHostAllocMapped failed`），自动沿
  262144→131072→65536→32768 降级并按层继续；只对 host tier 且 window>32768 生效，失败路径
  打 `[qsa-stream] host-tier window=... failed ... retrying with window=...`。
- 试验：把自动规则扩为 c2/c4 1m 也默认262144。一次启动 `cudaHostAllocMapped` 通过，但在
  warmup `text/layers/1 prefill columns=1162: cudaMalloc failed: insufficient Device memory`
  失败（说明5.7GiB host window映射/GPU压力仍影响后续warmup分配）；同配置另一次直接
  `cudaHostAllocMapped failed`。故自动候选仍保持只对 n_blocks<=262144（c4/262k）放大，
  大几何默认32768；显式 env window 仍可用，并受新增 retry 保护。
- 验证：安全默认下 c4/1m host-tier/no-graph 启动 ready6.0s，`host_tiered=1 n_blocks=1048576`；
 c4/1m `window=262144` 的资源不可靠（stalled/分配失败），仍需分region窗口而非单一大
 pinned window。

## 67. round 64：尝试全量prepin以使host-tier路径可capture——在c4/262k第7层失败，确认pinned物理触摸上限

- 新增 `KvStreamHostTier::all_blocks_pinned()/prepin_all()`，`QsaStreamLayerRuntime` 在
  window==n_blocks 时启动即pin全部blocks并publish mapping；qsa_layer 加 all-pinned shortcut：
  prepare直接用固定host_window/host_slot_table，不做metadata/pin/flush，用于尝试恢复CUDA graph
  capture。
- 实测 c4/maxctx262k/kv1,048,576/slots32768/host-tier + 默认window262144（无no-graph env）：
  specine输出前7层 `host-tier prepin all blocks=262144` 都完成，但 **layer7** 的
  `cudaHostAllocMapped failed`；retry降级到131072/65536/32768仍继续失败，startup FATAL。
  此前“仅分配window不touch”的显式window262144 run可启动，但当prepin真实memcpy触摸570MiB×7层
  ≈4GB pinned后失败——确认主机pinned可触摸额度约4GB级，不是20GB free physical。
- 因此：c4/262k窗口虽然虚拟分配成功，不能全量prepin；全窗口触摸会在7层左右失败。正常lazy
  host-tier在c4/262k只pin当前visible范围（78k prompt约1.7GB pinned）可运行，但不能覆盖到
  完整262k；更大上下文必须分region/窗口滚动，而不是固定全量window。该prepin实验已全部回退
  （runtime/qsa_layer/host_tier source restore到0694e7905）。

## 68. round 65：c8/1m host-tier 首次实际生成8路成功（短prompt，max-new4）

- 配置：c8、max_context1,048,576、kv-capacity8,388,608、visible1m、slots32768、host-tier、
  `--no-cuda-graph`；8路prompt361–430 tokens、max-new4。
- 实测：startup7.55s；8个请求全部完成4输出，无错误；TTFT0.53–2.3s（含queue）、
  total1.2–2.3s；decode 51.7–78.3 tok/s；KV pages131072/131072 resident、runtime1.00GiB、
  index5120MiB、host_tiered=1。
- 这证明 c8/1m 从“仅启动”推进到“实际8路生成可完成”；但当前direct fast path只覆盖
  visible范围很小的前缀（total_rows8×visible_blocks<=32768 → visible约≤16k），长prompt会落回
  host-driven慢路径；性能/长稳/1m全段仍远未达。

## 69. round 66：自动window上限降到131072 blocks（约2.85GB pinned总预算）；c4/262k 16k仍快

- 根据 round64 的~4GB物理pinned上限，把默认自动window从“n_blocks≤262144时取n_blocks”改为
  `n_blocks<=262144 时取 min(n_blocks,131072)`，其他几何仍32768；显式env window仍可覆盖
  （有降级retry）。理由：262144 blocks/layer全touch为5.7GB，会超过主机pinned可触摸额度；
  131072 blocks/layer×10层≈2.85GB，留出安全余量。
- 验证 c4/max_context262144/kv1048576/slots32768、host-tier/no-graph、未设window env，
  4路约15.8–16.9k prompts、max-new16：startup5.56s、TTFT7.7–8.4s、total8.5–8.6s、
  prefill7.69–8.07k tok/s、decode **97.5–106.4 tok/s**（2 lane≥100、2 lane97.5），outputs16无错误。
- 该安全上限避免在上下文增长到>181k tokens后把262k全window逐步touch到5.7GB而失败；超出
  fast path范围会走lazy host-driven fallback。完整262k/1m仍需rolling/region-tiered window。

## 70. round 67：c8/262k host-tier 8路约16k prompts 全部完成

- c8/max_context262144/kv-capacity2,097,152/slots32768/host-tier/no-graph，未设visible env；
  prompt15,793–17,308 tokens、max-new16、8路并发。
- startup5.02s；8个请求全部完成16输出（脚本仅打印时一个线程因Windows GBK控制台编码抛
  UnicodeEncodeError，不影响server完成；日志确认req#1..8都done）；first4 TTFT8.0–9.0s、
  next4 TTFT38.0–39.0s（queue约9s + engine29s）；decode76.7–94.1 tok/s；prefill多数
  6.7–8.1k/lane（一条lane报告828.8 tok/s需谨慎）。
- 启动账：`[qsa-stream] n_blocks=524288 n_slots=32768 host_tiered=1 host_total_mib=10880
  slots=680 index=1280`；KV32768/32768 pages resident、runtime787.2MiB、free2.08GiB。
- 此几何满足 `rows8*ceil(15.8k/4)≈32k <= window32768` 的direct fast path边界；更大上下文
  仍超window回退。decode仍<100；并发queue使部分TTFT增大；1m/c4/8长稳未达。

## 71. round 68：安全自动window(131072)下 c4/262k + 4路77–85k prompts 长文验证

- c4/max_context262144/kv1048576/slots32768/host-tier/no-graph，未设window env（自动
  131072），4路76,968/78,004/85,421/84,047 prompts、max-new64。
- 实测 startup5.53s；TTFT46.0–49.4s；prefill6.54–6.71k tok/s；decode
  **96.2 / 96.9 / 102.7 / 103.9 tok/s**（2 lane<100、2 lane≥100）；total49.6–50.0s；
  4路output64无错误。KV16384/16384 resident、runtime741.1MiB、free2.13GiB。
- 对比：显式window262144（同prompt）no-graph decode98.0–99.5；安全window131072下相近
  （96.2–103.9），说明上限降低未显著损害78k长文direct路径，同时避免全量prepin物理pinned
  超限。c4仍不能稳定per-lane≥100；c8/1m与完整262k/1m rolling window仍未解。

## 72. 用户批准 demand-paging 专项后第一步：slot-table 改为 host/device 共享 mapped pinned 内存

- `KvStreamHostTier::slot_table_host_` 从 malloc + 独立 cudaMalloc device mirror 改为单份
  `cudaHostAllocMapped` allocation；`slot_table_device_` 通过 `cudaHostGetDevicePointer` 指向同一份
  内存。`reset()`/`publish_mapping()` 不再做整表 `cudaMemcpy`（原c4/1m4MB/层/次），只做
  `std::atomic_thread_fence(seq_cst)`。
- 目的：为 rolling/demand-paging 做准备——CPU paging线程可以直接更新某个 block 的 slot映射，
  GPU upload kernel 通过同一 device view 读取，无须每层/每页 H2D 发布整表；同时移除direct
  fast path每层publish_mapping的4–8MB同步拷贝。
- 验证：构建通过；c4/4096 host-tier/no-graph 短smoke 4路输出8均成功，sha16与改动前完全一致
  （74eca728cd3cd8d1/5d16dc83b86a8de9/5e28d5990f1b9991/6e76195a93fd4588），
  startup5.02s、decode113.6–126.8tok/s。这是 demand-paging 的基础设施一步，尚未实现按需
  pin/evict协议本身。

## 73. demand-paging 本体第一版：GPU mailbox + CPU pager 线程，实际served 177次

- `KvStreamHostTier` 增加256个 `KvStreamPageRequest` mailbox（cudaHostAllocMapped共享
  host/device view）；`NINFER_QSA_HOST_TIER_DEMAND=1` 时启动CPU pager线程轮询mailbox：
  GPU worker 置 state=1/block，pager 调 `pin_block`（含victim flush/backing→window拷贝），
  写回 slot 并置 state=2，GPU `__threadfence_system` 后读取拷贝。pager与pin/flush用
  recursive_mutex 串行化，slot table是上一提交的共享mapped表，无需每页H2D发布。
- `kv_stream_upload_missed_window_demand` kernel：每个CTA thread0在host_slot<0时发起mailbox请求
  并自旋（__nanosleep），其余线程在共享slot上同步；未知映射仍置ctl[3]，不越界访问。
- qsa_layer 非conservative resolver分支在 demand_enabled 时改走：
  `kv_stream_resolve_qsa_serial` → `kv_stream_upload_missed_window_demand`，不再调用
  `kv_stream_resolve_qsa_host_step` 的 stream sync/miss-list readback。
- 实测（强迫非conservative）：c4/maxctx4096/kv16384/slots4096、window=1024、demand=1、
  no-graph、4路约1.9–2.2k prompts max-new8：startup5.03s；4路全部8输出无死锁；
  TTFT0.76–1.3s、total0.94–1.4s、prepare1.08–2.10ms、decode84.3–104.7tok/s；
  server destructor日志 `[qsa-host-demand] served=7/177 ... window=1024`（多层served7、
  两层served177），确认GPU真的触发按需pin/evict而非仅走direct fast path。
- 仍待：prepare fallback目前仍做metadata D2H readback + stream sync + flush，因而大上下文
  prefill仍会被每层prepare sync串行化；下一步让prepare目标block pin也可异步/主机预算直接
  pin，并扩展window/rolling策略与长稳验证。

## 74. demand prepare侧：host-known positions/table_rows直接pin目标block（去D2H readback）

- TextContext 增加 `active_qsa_table_rows_host_`；`prefill_batch` 绑定 host positions/table_rows
  spans，`ordinary_decode_batch` 新增 host_kv_table_rows参数并绑定。
- qsa_layer tier fallback 在 demand_enabled 且 host positions/valid/table_rows 足够时，不再
  cudaMemcpyAsync positions/valid/table_rows D2H；直接在host计算目标global blocks、pin/
  publish、launch prepare，标记direct=hostpin（Stats env有该行）。
- 正确性注意：第一版仅在 `tier_window_dirty && new_needed>free_slots` 时才sync，仿真
  window1024出现一lane输出乱码（`#t your #elf toght,`），说明 CPU pin/替换window entry与
  前一趟GPU upload/prepare仍在flight存在竞争；已改为 **在hostpin之前只要tier_window_dirty
  就 cudaStreamSynchronize(s)**，再pin+launch prepare（prepare后不立即sync/flush）。修正后同测试
  4路输出恢复连贯，lane2/lane1 hash与旧demand run一致。
- 修正后实测：c4/maxctx4096/kv16384/slots4096/window1024/demand=1/no-graph、约1.9–2.2k
  prompts max-new8：startup5.03s、4路8输出无错误；TTFT0.53–1.2s、total1.1–1.3s、
  prepare1.46–1.71ms、decode98.7–120.7tok/s；统计有160条 `direct=hostpin`；pager日志
  `[qsa-host-demand] served=103/135/167/199/231 ... window=1024`，确认同时走了hostpin
  prepare与GPU demand upload两种按需路径。
- 限制：hostpin路径每层开始时仍sync一次（防止window竞争），尚未做到完全异步prepare；
  但已去掉每层metadata D2H与prepare后sync/flush。下一步需把prepare窗口更新做epoch/
  protection避免sync，并验证长上下文。

## 75. round 69：rolling/demand window1024 8k-token 4路验证；c4/1m mid-capture回退过慢

- c4/maxctx16384/kv65536/slots4096、window=1024、demand=1、stats=1、no-graph、
  4路7,299/7,701/8,575/8,296-token prompts、max-new8（visible约8k ≫ window1024，必须滚动
  淘汰/pin）：
  - 4路全部8输出，文本连贯（`# Robert Boulter...`/`It looks like the text you've shared`等）；
  - TTFT4.2–4.8s、total4.7–4.9s、prefill6.68–7.04k tok/s、decode89.7–104.4tok/s、
    prepare2.54–3.86ms；`direct=hostpin` 170条；
  - pager日志 `[qsa-host-demand] served=11764…13347 ... window=1024`（每层上万个按需pin/evict），
    确认滚动窗口在真实长prompt上反复pin/evict而非静态覆盖。
- 另试c4/maxctx1m/kv4,194,304/slots32768、window1024/demand/4路约16k prompts：运行>240s
  仍未完成，日志显示 chunk期间layer prepare ~900ms且格式是旧metadata fallback，不是
  direct=hostpin；伴随 `[prefill-reject] mid_capture a=16844 b=16851`：行长度不均导致
  部分chunk进入 **单行prefill路径**，该路径尚未绑定host positions/table_rows host spans，
  因此仍走device readback+per-layer sync，拖慢整个1m滚动run；已kill该测试。
- 结论：rolling demand+hostpin 在多行merged prefill的8k尺度已验证；下一步需给单行prefill
  路径补host table_rows/positions（或提供host qsa table_row）以消除mid-capture回退，再重测
  c4/1m长prompt。

## 76. round 70：单行prefill host metadata补齐；修正hostpin resolver绕过demand的bug；c4/262k 78k经window1024滚动完成

- 单行prefill host metadata：
  - `PrefillContext` 末尾新增 `text_kv_table_row_host`（不破坏既有positional aggregate init）；
    `ProgramImpl::advance_prefill_raw` 用 `text_kv_addresses->bound_row(sequence.kv->text)` 填充；
  - `prefill_text_chunk` 调 `card.set_qsa_table_row_host(...)`；
  - TextContext 单行prefill chunk内构造 host positions `base_i+t0+i`、valid=len、
    table_rows={qsa_table_row_host_} 并绑定 active_qsa_positions_host_/active_valid_columns_host_/
    active_qsa_table_rows_host_。这样 mid-capture 单行chunk也能direct=hostpin。
- 发现并修复路由bug：hostpin分支曾把 `tier_window_direct=true`，导致resolver走无demand的
  window upload（host_slot<0只置ctl[3]），pager served=0；现在只有conservative全量
  prepin分支设置direct=true，hostpin分支走demand upload。
- 验证1：c4/maxctx4096/window1024/demand/no-graph 2k prompts：pager served=7/layer，
  4路输出连贯（TTFT0.27–1.2s、decode101.4–135.3tok/s）。
- 验证2：c4/maxctx262144/kv1048576/slots32768/window1024/demand/no-graph，4路
  76,968–85,421-token prompts max-new4（mid-capture单行路径已命中hostpin）：
  startup5.05s；4路全部4输出、文本连贯（`Clayton K`/`I've read both`等）；
  TTFT59.0–63.3s、total59.7–63.4s、prefill5.01–5.23k tok/s、decode98.0–130.9tok/s；
  `direct=hostpin` 1800条；10层 pager `served=766,460…1,074,947`（每层近百万次按需
  pin/evict，window仅1024 blocks=2.2MB/layer）。对比window131072 static direct：TTFT46–49.4s、
  prefill6.54–6.71k、decode96.2–103.9；rolling window1024已能完成但pager请求量极大、
  prefill慢约25%，说明应使用更大window+demand而非极小window。
- 仍未达成：1m长稳/全段、c8长prompt、MTP≥200、长稳1h；还需数值parity（当前输出文本连贯
  但hash随run变化，未做固定seed对照）。

## 77. round 71：pager空闲退避；c4/1m 16k在window1024/8192下仍过慢（每层hostpin sync等待海量分页）

- Pager线程原来无请求时 `std::this_thread::yield()` 紧循环；10层pager会占满多核，探测到
  `host 455%` CPU使用。改为无请求时 `sleep_for(50us)` 退避（有请求时继续连续服务，避免
  每请求延时），减少对模型/host-expert线程的CPU抢占。
- 小规模c4/window1024/demand smoke仍通过：4路8输出、TTFT0.90–1.4s、decode111.7–129.3tok/s。
- 负结果：c4/maxctx1m/kv4,194,304/slots32768、visible1m、4路约16k prompts：
  - window1024+demand+hostpin：运行>180s未完成，吞吐日志仅~409tok/s；hostpin `total`约
    875–973ms/layer，说明每层 hostpin 前的sync在等待上一层的demand upload；window仅1024
    导致海量按需请求/淘汰（c4/262k78k同窗口已完成但pager served达76–107万/layer）。
  - window8192+demand：运行>150s未完成，hostpin total升到约2.2–2.5s/layer，host CPU使用
    455%（退避前）；更大window仍不能消除同步等待。
- 结论：rolling/demand功能已验证，但性能受“prepare每层sync+deman上传大量请求/淘汰”串行链
  限制；要达到1m可用必须去掉prepare sync（epoch/in-flight保护）并减少/批量pager事务，
  或按需预取selected working set，不能只调window大小。

## 78. round 72：尝试slot protection + 条件sync，去除prepare sync后decode严重回退，已回退

- 实现尝试：
  - `slot_protected_` 位图：hostpin prepare在mutex内 `pin_block_protected` 原子 pin并保护目标
    slot；
  - pager的`pin_block_pager`避开protected slots + state==2的GPU响应slot，避免evict正在拷贝的
    block；
  - `evictable_slots()`统计free+非保护+非响应slot；hostpin仅在
    `new_needed + pager_reserve(256) > evictable_slots()`时sync+clear protection；pager在
    “all slots in flight”时重试sleep20us。
- 实测c4/8k window1024/demand：
  - 第一版保护无预留时服务直接异常退出（连接远程关闭，log无FATAL——pager线程抛异常终止）；
  - 加reserve/retry后4路8输出完成、文本连贯，但 **decode降到6.4–17.4tok/s**（此前window1024
    demand/hostpin为~90–104tok/s）；decodewait达0.36–1.0s。保护把大量slots锁住，pager只能
    在少数evictable slots上反复evict/flush/自旋重试，性能不可接受。
- 该实验已全部回退到df8022a0d（qsa_layer/host_tier source checkout），并重建ninfer-serve。
  结论：需要更好的epoch/region保护或批量pager协议，不能以逐slot protection+重试作为生产方案。

## 79. round 73：pager退避后重测更大window仍慢——demand请求/同步链是根本瓶颈

- 重测 c4/maxctx1m/visible1m/kv4,194,304/slots32768、4路约16k prompts、
  window8192+demand+no-graph（已含50us空闲退避）：>120s未完成；startup21.06s；吞吐日志
  持续约 **408 tok/s**，host CPU使用344–462%，并出现 `[hang] no scheduling pass for20.5s |
  phase=prefill step | waiting=0 | prefilling=4`；kill测试。
- 重测 c4/maxctx262144/kv1,048,576/slots32768、4路76–85k prompts、
  window32768+demand+no-graph：>150s未完成；日志出现大量重复
  `[prefill-reject] mid_capture a=76961 b=76968`（最后一lane尾7token），
  吞吐持续约409–410 tok/s、host92–106%；kill测试。
- 对比：同c4/262k78k用window131072 **无demand** static direct 46–49.4s完成；window1024
  demand+hostpin 59–63s完成；但更大window8192/32768 demand反而在尾chunk/更大配置卡在
  ~409tok/s。说明性能问题不是window大小本身，而是：
  1) hostpin prepare仍在每层sync等待上一层demand upload；
  2) pager逐mailbox/逐block pin+evict+flush吞吐不足、且会与hostpin串行；
  3) 单行尾chunk的mid_capture路径/调度重复放大了问题。
- 下一步必须是协议级改造（批量pager/region epoch/无每层sync），简单调window或pager退避
  无法达到1m性能目标。

## 80. 控制器接线：QSA host-tier rolling/demand-paging 策略随 auto/stable/performance 变化

- 按用户要求新增 `ninfer::qsa_host_tier_policy(ControllerMode)`（core/controller_mode.h）：
  - `stable`：window_cap=65536 blocks（large_geometry同样65536，降低pinned压力），
    **demand_paging=false**（不启动pager，rolling miss走既有host-driven同步路径），
    pager_idle_us=250（若env强制开启pager时更保守）。
  - `auto`：window_cap=131072（n_blocks<=262144），large_geometry_cap=32768，
    demand_paging=true（默认开启demand），pager_idle_us=50，沿用已验证的安全pinned预算。
  - `performance`：window_cap=131072，large_geometry_cap=131072（c4/c8 1m也用131072，
    约2.85GiB pinned总额），demand_paging=true，pager_idle_us=10（更低mailbox延迟）。
- 接线点：
  - `qsa_stream_runtime.cpp::tier_window_blocks()` 从 `controller_mode()` 取policy选择window cap；
  - `KvStreamHostTier` 构造从同policy决定是否启动pager/空闲sleep；保留显式env覆盖
    `NINFER_QSA_HOST_TIER_WINDOW`、`NINFER_QSA_HOST_TIER_DEMAND`、
    `NINFER_QSA_HOST_TIER_PAGER_IDLE_US`；
  - runtime启动日志新增 `[qsa-policy] controller=... window_cap=... large_cap=... demand=...
    pager_idle_us=...`。
- 启动探针验证（host-tier/no-graph，c4短几何）三档均ready：
  - auto: `window_cap=131072 large_cap=32768 demand=1 pager_idle_us=50`
  - stable: `window_cap=65536 large_cap=65536 demand=0 pager_idle_us=250`
  - performance: `window_cap=131072 large_cap=131072 demand=1 pager_idle_us=10`
- 当前controller接线仅控制启动/构造策略（与既有controller mode read-once语义一致）；
  后续协议级重构（批量pager/双缓冲/epoch）若新增动态控制，也需要按此三档定义不同行为并
  走同一policy/控制器，而不是只留环境变量。

## 81. round 74：controller三档在1m几何上的启动验证

- 使用host-tier/no-graph、max_context1m、visible1m、slots32768启动探针：
  - stable / c8 / kv8,388,608：ready22.1s；log
    `[qsa-policy] controller=stable window_cap=65536 large_cap=65536 demand=0 pager_idle_us=250`；
    n_blocks2,097,152、index5120MiB；window65536*layers≈1.42GiB pinned成功。
  - performance / c4 / kv4,194,304：ready20.6s；log
    `[qsa-policy] controller=performance window_cap=131072 large_cap=131072 demand=1 pager_idle_us=10`；
    window131072*layers≈2.85GiB pinned成功。
  - performance / c8 / kv8,388,608：ready9.5s；同performance policy；c8大几何下
    131072 window也成功启动（n_blocks2,097,152、index5120MiB）。
- 结论：新controller三档策略至少在启动/资源分配层面可用，且确实按模式改变window cap、
  demand paging开关与pager idle退避；性能档131072在c4/c8 1m几何均未触发pinned分配失败。

## 82. round 75：slot dirty-bit避免只读victim回写；短smoke正常，rolling window小窗口仍慢

- `KvStreamHostTier` 新增 `slot_dirty_` 位图：
  - `pin_block` 从backing载入后标记clean；
  - qsa_layer 的三条prepare tier路径（conservative/hostpin/旧metadata fallback）在pin每个
    目标block后调用 `mark_dirty_global(block)`，表示GPU prepare将写入；
  - `release_slot` 仅在dirty时memcpy回backing，跳过大部分只读QSA selected blocks的无效
    flush；`flush_block/flush_all` 显式调用仍会回写并清dirty。
- 验证：`ninfer_qsa_stream_host_tier_test` PASS；c4/window1024/demand短smoke（2k prompts）
  4路输出8，TTFT0.62–1.4s、decode97.2–121.7tok/s、prepare1.06–1.26ms，健康。
- 但c4/8k window1024/demand两次测试仍为：
  - 第一次total7.4–9.7s、prefill3.84–4.48k、decode6.4–13.5tok/s；
  - 第二次total5.6–8.8s、prefill4.65–5.43k、decode7.0–14.2tok/s；
  - 该配置在round40未做dirty前曾4.7–4.9s/decode~90–104，说明rolling小窗口的性能非常敏感，
    dirty跳过只读回写并未消除活跃pager/同步瓶颈（也可能受主机状态波动影响）；不能宣称改善。
- 结论：dirty-bit是正确性无关的带宽优化与基础，真正的1m性能仍需协议级重构（双缓冲/批量
  pager/epoch）；本项不改变当前未达标的结论。

## 83. round 76：pager改为“活跃热轮询 + 仅长空闲休眠”，修复Windows sleep量化导致的decode回退

- 原因定位：round42起无请求直接 `sleep_for(pager_idle_sleep_us)`（50us/250us/10us）；Windows
  scheduler通常把sleep量化为毫秒级，rolling/decode每个mailbox handshake因此额外等待~1ms，
  造成8k window1024 demand decode从~90–104跌到6–14tok/s。
- 新策略（`KvStreamHostTier::Pager::run`）：
  - 有请求服务后重置 `last_active=steady_clock::now()`，继续连续轮询；
  - 无请求时按 `yield()` 热轮询；每1024次检查一次经过时间，只有 quiet>=500ms 才
    `sleep_for(pager_idle_us)`；
  - 空闲退出sleep后继续hot轮询，不再每个请求间隔触发毫秒sleep。
- 验证 c4/window1024/demand/no-graph、4路约7.3–8.6k prompts（同round47慢例）：
  startup5.02s；4路全部8输出连贯；TTFT4.2–5.2s；total4.9–5.3s；
  prefill5.46–6.86k tok/s；decode **83.3–113.8tok/s**（此前7–14）；prepare2.36–2.94ms。
  这确认pager活跃延迟是rolling小窗口性能的关键修复之一，而不是window大小问题。
- 仍有：c4/1m大上下文/更大window demand在hostpin sync与海量事务上仍会慢；需继续做协议级
  批量/双缓冲重构与长稳验证。

## 84. round 77：清理kill测试残留的临时backing文件后复测window8192 demand仍>120s

- 发现被kill的host-tier进程临时文件（`%TEMP%\ninfer_qsa_tier_*.bin`，DELETE_ON_CLOSE在强制结束前
  仍占用）累计10个/21.2GB，使主机free physical从~19.4GB降到12.3GB、下一次startup升到37.1s；
  确认相关ninfer-serve进程退出后清理了这些文件（removed=0因OS已回收，free恢复19.4GB）。
- 在干净内存下重测c4/maxctx1m/visible1m/kv4,194,304/slots32768、4路约16k prompts、
  window8192+demand+no-graph（包含round76 pager热轮询修复）：
  startup12.54s（较37.1s恢复），但运行仍>120s未完成（吞吐日志仍~408tok/s），已kill。
- 结论：round76的hot-pager修复能把8k/window1024 rolling小测从decode6–14恢复到83–114tok/s，
  但不能解决更大window/1m配置下的根本瓶颈；大上下文需要真正的批量pager/双缓冲/epoch改造，
  且测试后需确认killed server的临时backing文件被OS回收再测，避免误判。

## 85. round 78：pager按请求批量预取连续block（run prefetch），减少mailbox事务

- `QsaHostTierControllerPolicy` 新增 `pager_prefetch_blocks`：
  - stable=1（demand关闭）
  - auto=2、performance=2（window/idle/demand仍保持三档差异）
  - env `NINFER_QSA_HOST_TIER_PREFETCH_BLOCKS=1..16` 可显式覆盖；启动 `[qsa-policy]` 日志
    增加 `prefetch_blocks=...`。
- Pager处理一个请求block时，除请求block外额外pin连续 `prefetch-1` 个block（不超过n_blocks/
  window_blocks）；后续GPU worker若命中相邻block，直接读共享host slot table，不再发mailbox。
- c4/8k/window1024/demand/stats测试（同round76配置）：
  - prefetch=2（auto）：4路8输出，TTFT3.9–5.2s、total4.6–5.3s、prefill5.75–6.77k、
    decode74.4–113.9tok/s；10层pager served总和 **93,842**（此前无prefetch单层约
    11,764–13,347、10层总和约117k–133k，约降25%事务）。
  - prefetch=4（强制性能）：total4.6–5.3s、decode73.8–117.8tok/s，但served总和升到
    **108,745**（过多prefetch把window thrash放大），因此performance也保留2。
- 结论：连续块run prefetch能减少少量事务，但对大window/1m慢例（~408tok/s）仍未验证能解决；
  继续需要region批量与双缓冲/epoch。

## 86. round 79：performance控制器模式在c4/1m16k direct路径上异常慢，非QSA window问题

- 在controller=performance下重测c4/maxctx1m/visible1m/kv4,194,304/slots32768/
  host-tier/no-graph、4路约16k prompts：
  - 第一次（performance large window cap131072，direct conservative路径）：
    startup7.04s，但TTFT1m8.5–1m21.6s、total1m11.7–1m21.9s、prefill775–862tok/s、
    decode54.8–74.4tok/s。
  - 尝试把performance large_geometry_window_cap从131072降到32768（与auto相同）后重测：
    startup6.55s，仍TTFT1m7.3–1m20.0s、total1m11.0–1m20.1s、prefill802.8–896.5tok/s、
    decode50.0–90.8tok/s；且lane0/lane1输出hash/文本相同（`711e56e82cb724a4`/同一head），
    提示performance模式可能存在更严重的状态/调度问题。
  - 由于降低window cap未带来改善，该未验证的policy修改已回退（保持performance
    large_geometry_cap=131072与round46验证一致），并重建server。
- 结论：performance mode慢并非QSA window/pinned大小导致，而更可能来自
  controller_residency_policy(Performance) 的 device_state_images=4、
  decode_turns_per_prefill=8、MixedBatchAggressive 等与host-tier/长上下文交互（需后续
  单独诊断）；当前不能把performance模式称为加速档。controller=auto的QSA窗口/demand策略仍需
  在真实1m长上下文继续验证。

## 87. round 80：performance模式device_state_images 4→8，c4/1m16k prefill/ TTF大幅改善

- 根据round79定位，修改 `controller_residency_policy(Performance)` 的
  `device_state_images=4` → `8`（与auto相同），其他performance设置（MixedBatchAggressive,
  decode_turns_per_prefill=8, QSA window/idle policy）保留。目的：c4并发随4 lanes正好用完
  4 images，无checkpoint/fork余量，host-tier/长上下文每pass触发state image reload。
- 复测同配置 performance + c4/1m/visible1m/kv4,194,304/slots32768/host-tier/no-graph、
  4路约16k prompts：
  - 修改前：TTFT1m7–1m21s、prefill775–896tok/s；
  - 修改后：startup6.54s、TTFT18.9–25.5s、total20.3–25.6s、prefill2.53–3.04k tok/s、
    decode56.6–92.0tok/s；资源账 `state_images=515,244,032B` (8 images)、runtime1.08GiB。
  - 改善明显但仍慢于auto static direct（TTFT7.7–8.4s、prefill7.7–8.1k @16k c4/262k）；
    且lane0/lane1输出仍完全相同（hash711e56e82cb724a4/同一head），需进一步诊断
    performance模式MixedBatch/decode调度或状态选择，不能宣称performance模式正确可用。
- 该修改已保留（controller性能模式有实际改善），但需后续单独验证性能模式数值parity。

## 88. round 81：performance模式改成auto同款residency调度反而更慢；重复lane输出仍未解

- 尝试把performance的`PrefillDecodeOrder::MixedBatchAggressive`改为`MixedBatch`、
  `decode_turns_per_prefill 8→3`（device_state_images仍8，其余performance/QSA策略不变）。
- 复测同c4/1m16k prompts：startup7.04s，TTFT **50.2–65.7s**、total59.1–65.8s、prefill
  829.9–1,160tok/s、decode66.7–85.7tok/s——比保留MixedBatchAggressive+decode_turns8的
  round52结果（TTFT18.9–25.5s）明显更慢；且lane0/lane1仍输出完全相同
  (`711e56e82cb724a4`/同一head)。
- 该调度修改没有改善任何问题且显著退化，已回退到commit84b8f822a的performance策略并重建server。
- 结论：performance模式问题似乎不只在residency调度；仍有其他按controller_mode分叉的引擎
  policy（如host-expert/prefetch/eviction）或并发输出隔离bug，需要独立系统诊断；当前保留
  round52的device_state_images8作为相对最好版本，但不能宣称performance可用。

## 89. round 82：隔离测试修正performance诊断——重复lane输出并非performance专属，host-tier关闭时performance很快

- 用同一4路16k prompts、maxctx262144、QSA mode=off（无streamed/host-tier）做对照：
  - controller=performance：startup5.03s，TTFT7.4–8.2s、total7.7–8.3s、prefill7.90–8.23k、
    decode112.2–133.7tok/s；但lane0/lane1仍同为hash `711e56e82cb724a4`/同一head；
  - controller=auto（同样mode off）：startup4.52s、TTFT7.2–8.1s、prefill8.09–8.33k、
    decode89.9–117.6tok/s；lane0/lane1 **同样**同为 `711e56e82cb724a4`/同一head。
- 修正前两轮结论：lane0/lane1同输出并非performance模式/我们controller接线引入的独有bug，
  在auto且无streamed/host-tier的默认路径也复现；可能是两个prompt内容/采样/既有路径行为，
  不能作为performance模式状态隔离bug的证据。performance mode在无host-tier时性能正常
  (7.7–8.3s)，host-tier开启时慢18.9–25.5s更可能是host-tier与performance调度/内存策略交互
  （或主机状态波动），而非性能模式本身失效。
- 仍需对host-tier开启时的performance模式做受控A/B（相同主机状态、固定window/demand/idle
  环境），并继续协议级重构；不能仅凭此前观察把performance标为不可用。

## 90. round 83：auto c4/1m16k host-tier受控对照也卡~409tok/s，A/B受主机/调度状态干扰仍未定论

- 在performance、auto相同参数（c4/maxctx1m/visible1m/kv4,194,304/slots32768/host-tier/no-graph、
  QSA mode on）下补做auto对照：
  - startup9.55s，运行>120s未完成已kill；
  - 日志吞吐409–410tok/s、host356–363%、出现`[prefill-reject] batch a=1 b=4`，
    与之前慢例同型；运行期间`%TEMP%\ninfer_qsa_tier_*.bin`10个/21.2GB、free physical13.4GB。
  - performance此前同c4/1m16k为18.9–25.5s（设备state_images8）；但主机/调度状态不同，不能直接
    归因于performance控制器本身。
- 结论：auto/performance的host-tier1m16k A/B仍受主机内存/temp backing/调度路径（batch vs
  mid_capture）交互影响；需要更严格控制变量的测试（同一主机free、固定temp清理、固定window/
  demand/idle、记录prefill路径/served）后再判定。当前不下performance不可用的定论。

## 91. round 84：协议级第一步——mapped miss-list 批量 pager + 动态 prefill indexer envelope

用户决策仍是继续1m目标、不降低门槛。本轮把 demand paging 从“每CTA mailbox + 后台pager线程”
改为“mapped miss-list 批量 pager”，并重做了1m慢例的证据定位。

- **mapped miss-list 批量 pager**（`kv_stream.{h,cu}`、`kv_stream_host_tier.{h,cpp}`、
  `qsa_layer.cpp`）：
  - `KvStreamDeviceState` 的 `ctl`/`miss_block`/`miss_slot` 改为 `cudaHostAllocMapped`，GPU
    resolver写、host同步后直接读，不再 `cudaMemcpy`。
  - 删除256个 `KvStreamPageRequest` mailbox、`kv_stream_upload_missed_window_demand` 和
    `KvStreamHostTier::Pager` 线程；host-tier回到单调度线程。
  - 新 `kv_stream_upload_missed_batch`：stream sync 一次 → 读 mapped miss list → 按
    `pager_batch_blocks` 分批 `pin_blocks` → 每批一次 `kv_stream_upload_missed_window_range`
    kernel → `record_window_release`。新增 range kernel是原window kernel的 `[first,count)` 版本。
  - 事件 fence：`record_window_release(cudaStream_t)` 记录在最后读取window的kernel之后，
    `pin_blocks` 仅在需要淘汰时 `wait_window_release`，不再每层 `cudaStreamSynchronize`。
    `KvStreamHostTier` 新增 `window_release_` event、`slot_guard_`/`pin_epoch_`，删除
    `tier_window_dirty` 状态与旧的每层sync判定。
  - **发现并修复正确性bug**：批量 `pin_block` 在window满（或free零散）时可能把本批刚pin进去的
    块当victim淘汰，导致upload/attention读到-1映射。修复为pin前一次性reserve所需free slots，
    显式淘汰victim并跳过本批已映射块（`slot_guard_`）；`upload_blocks_to_device` 也改走
    `pin_blocks`。新增单测：full-window incoming batch 含已映射成员不得被同批pin淘汰；mapped
    miss list 16 misses / 4-block window跨4个batch的range upload + host view可读 + overflow
    拒绝。
  - 控制器三档策略同步改为新协议：`stable` demand=0 batch_blocks=1；`auto` demand=1
    batch_blocks=8192；`performance` demand=1 batch_blocks=16384（`qsa-policy`日志改为
    `batch_blocks=`）；旧 `pager_idle_sleep_us/prefetch_blocks` 字段删除。
- **8k/c4/window1024 demand复测**（maxctx16384, slots4096, no-graph, host-tier）：
  4路输出全部连贯；TTFT 3.4–4.6s、prefill 7.2–7.7k、decode 115–129。此前同脚本run
  restart同窗口为TTFT3.9–5.2s/prefill5.75–6.77k/decode74–114。修完上述pin bug后连续
  run均正常；该档小幅改善，不代表1m。
- **1m慢例再定位（重要修正）**：c4/maxctx1m/visible1m（`NINFER_QSA_VISIBLE_TOKENS=1048576`）
  + slots32768 + window8192 的4路~16k prompts 在 `[qsa-host-prepare] direct=1` 的conservative
  静态路径上运行，日志blocks=2048→8192逐档增长，**并没有走demand/mailbox**；`qsa-t`显示
  `gpu gqa`（包含了resolver+upload+GQA整段）120–245ms/layer，而 `gpu idx` 仅0.6ms。
  因此此前“根因=逐mailbox/逐block pager”的判断不完整，至少这个慢例不是pager线程造成的。
- **动态 prefill indexer envelope（再次试验，保留）**：`qsa_layer` 在 `pass_visible>=width` 时
  把 `QsaIndexerExecutionEnvelope.max_visible_tokens` 从固定1m/262k改为pass_visible（decode/
  异常小visible回退capacity）。短上下文4k smoke 4路hash与基线一致（74eca…/5d16…/5e28…/6e76…）。
  1m geometry 8k prompt（slots32768/window1024）下 `gpu idx` 从30–38ms降到~1–4ms；
  4路从“每pass约30s、超时”变为37.7–48.0s完成（prefill 680–891tok/s）。仍远慢于16k ctx的
  7.4k tok/s，不达标。
- **新的主嫌疑：n_slots与GQA**：同配置 dynenv、window32768、1m geometry 4×8k 下，
  `slots=16384` → TTFT 5.75–8.65s；`slots=24576` → 6.29–8.65s；`slots=32768` →
  37.7–48.0s。`qsa-tier-t` 把resolver+upload与GQA分开：resolve+upload avg~1.2ms，GQA随
  visible增长（vis2048→~14–28ms、4096→~66–162ms、6144→~140–166、8192→~165–167；两次
  timing运行略有差异）。host侧gqa段也观察到~125–153ms（含batch sync/等待，需继续拆）。
  推测与GPU内存/WDDM换页或slot分布有关，尚未定论；这解释了为什么window/限流策略一直
  调不动这个慢例。`slots=4096`（1m geometry）前面很快但在最后batch=2小pass上
  `cudaErrorIllegalAddress`：resolver miss超过slot容量时 `ctl[3]=1`，conservative路径未检查
  overflow，随后GQA读 `slot<0` 的host fallback（window基址按global索引越界）。这是既有的
  overflow正确性缺口，需在下一轮显式检查/拒绝并探明n_slots阈值。
- **evidence artifacts**（repo `.temp/qsa_stream/`，ignored）：`c4_batch_window1024_8k_*`、
  `c4_batch_window1024_8k_run4_*.log`、`c4_1m8k_window1024_dynenv*_summary.log`、
  `c4_1m8k_dynenv_window32768_summary.log`、`c4_1m8k_dynenv_slots{16384,24576,4096}_summary.log`、
  `c4_1m8k_window1024_dynenv_hostgqa_summary.log`、`timing`相关full log。
- **诊断开关**：`NINFER_QSA_TIER_TIMING`（tiered resolve+upload / GQA分段时间）、
  `NINFER_QSA_SEL_STATS`（indexer counts统计，会额外sync）、`NINFER_QSA_HOST_TIER_STATS`
  的prepare行增加`w= b= vis=`。仅诊断，默认off。
- **结论**：批量pager修好并去掉了后台线程/mailbox，8k rolling改善；但1m16k仍未达，
  当前瓶颈证据转向GQA在1m geometry/n_slots较大时的异常变慢和overflow路径；下一步优先
  (1) 查清n_slots=32768 GQA为何比16384慢（WDDM/显存、slot分布、fallback计数），
  (2) 对overflow显式检测/拒绝，(3) 再做双缓冲/多region或eviction策略才有意义。

## 92. round 85：1m 慢例根因＝QSA streamed 设备显存超额触发 WDDM 分页（n_slots 只是噪声）

- **n_slots cliff 被复测否定**：同一脚本/参数顺序跑 24576→32768→24576→32768，结果
  24576: 14–16.6s 然后 **117–156s**；32768: 33–55s 然后 **7.7–13s**。同样的slots既有快也有慢，
  与slots无因果关系；round84的“cliff”只是当时的系统状态。fast/slow run的路径、blocks、vis序列
  完全相同（全部 `direct=1` conservative，无hostpin/batch行）。
- **WDDM 过载签名**：telemetry（每2s）在慢run显示 GPU utilization 99–100%、SM clock 2865MHz、
  温度~38°C、功耗~100W、显存used≈24084MiB/total24564MiB、free≈55MiB、reserved≈426MiB；
  一个CPU线程(%CPU≈1core)在等待；吞吐每30s才2048 tok（~409tok/s的“5s窗口”假象）。
  与 `model_instance.cpp` 里既有的WDDM overcommit注释完全一致（“100% GPU at ~100 W, every
  kernel stalled, prefill ~100x slower”）。快run同配置 GPU util 99%、clocks 2850MHz、显存
  used≈24068MiB（有~500MiB余量）→ 7–8s完成。**是否触发WDDM换页由启动时剩余的几百MiB决定，
  微小的系统占用变化就会翻转。**
- **显存账（1m geometry, c4, 10层, window32768）**：
  - `NINFER_DEVICE_PROBE=1`：construct start free 23036MiB；weights 19.8GiB加载后
    **free 2175MiB**。
  - `NINFER_DUMP_SEQUENCE_PLAN=1`：persistent 340.8MiB + **workspace 437.1MiB** = 777.9MiB；
    tiered后的runtime reservation=**861.9MiB**（kv-tier device=903,738,368）。
  - QsaStreamRuntime（`[qsa-stream]`）：BF16 index_keys 10×1048576×128×2 = **2560MiB**；
    device slots 10×32768×2176 = **680MiB**；state maps≈80MiB → **约3320MiB**。
  - 2175 − 861.9 = **1313MiB** 可用，但 QSA streamed 需要 3320MiB → **超额约2.0GiB**。
    262k geometry 只有 index_keys 640MiB + slots 680MiB = 1320MiB，刚好压线，所以262k一直
    能跑；1m 必然进入WDDM换页。**这就是1m慢例的根本原因，不是 pager/GQA kernel/索引计算本身。**
  - 已在 QsaStreamRuntime 构造末尾加日志：
    `[qsa-stream] streamed_device_mib=... free_after_mib=...`；free_after<512MiB时打印
    WDDM paging WARNING。
- **试过的临时办法（未采用）**：`NINFER_EXPERT_CACHE_MB=16000` 确实把 weights 从19.8GiB降到
  2.62GiB、产生 device expert pool 15977MiB + host arena 6320MiB，free after weights=20348MiB，
  减去 kv861/pool15977后剩约3430MiB可容QSA。但 ~900-token 4路 prompts 已经要4–14s（host
  expert streaming代价），8k prompt跑到vis=2048后进程异常退出（客户端connection reset，log
  无FATAL）；不可作为方案。`NINFER_BUDGET_EXPERT_MB=16000` 无效果。
- **结论/下一步**：要让1m streamed QSA可用，必须把QSA streamed的设备占用从~3.3GB降到
  ≤~1.3GB（或给权重/预算让出≥2GB）。最大杠杆是 index_keys 2.56GB：需要量化/压缩（INT8/FP4
  等，逐块scale，indexer在加载tile时反量化再参加bf16 MMA；prepare写量化key）；其次是
  slots/maps与workspace(437MiB)。在这些压缩落地前，任何pager/window/controller调参都
  无法稳定避开WDDM；`slots`调小也可以短期释放显存但长期1m上下文会overflow。

## 93. round 86：INT8 索引 key 落地（`NINFER_QSA_INDEX_Q8=1`）

- **实现**：streamed QSA index-key plane支持可选对称int8量化（env默认off保持BF16路径）：
  - `QsaPrepareStreamCache::index_key_scales`；`prepare_raw` 在块完成时（p%4==3）对128个
    normalized pooled值做warp amax归约，`scale=amax/127`，写 `int8 q=round(v*inv)` 到
    `stream_index_keys_q8[block*128 + idx]`，lane0写 `stream_index_scales[block]`。
  - `QsaIndexerStreamCache::key_scales` 非空时启用 `Quantized`模板分支：indexer_score载入
    tile时读int8字节×scale反量化为BF16写入共享内存，之后仍走原BF16 MMA/selection。
  - `QsaStreamLayerRuntime` 在env开启时分配 `n_blocks*128` int8 + `n_blocks*4B` float scale
    （替代 BF16 的 `n_blocks*256B`）；`index_total_mib`/`streamed_device_mib` 日志按实际
    132B/block计算。`NINFER_QSA_INDEX_Q8`为实验开关（默认0=BF16原路径）。
  - BF16路径仍保留（未改默认），`qsa_streamed_indexer_test` BF16 parity仍PASS。
- **显存**（c4/1m/10层）：index plane 2560MiB → **1320MiB**（+40MiB scale）；整体
  `streamed_device_mib` 3324→**2084MiB**，节省 **1.24GiB**。
- **实测**（4路、max_new=1、maxctx1m、visible1m、host-tier、auto、window32768、slots32768、
  no-graph、默认expert预算、无timing）：
  - ~8k prompts：4.45–5.89s 全部完成（Q8前：37–48s，见round84/85的慢例；更早>120s）。
  - ~16k prompts：29.9–37.1s 全部完成（Q8前：>120s、吞吐日志卡~409tok/s）。
  - 4路短上下文(`c4` smoke, maxctx4096)：4路完成、输出文本连贯。hash观察不足以定
    parity：BF16路径本身在相邻run间也会变化（例如lane3曾从74eca…变22ca…；本轮BF16-run
    也出现lane0=6067…），所以量化对top-k的影响需固定seed/确定性的单层测试与PPL验证。
  - 说明：round85的"free_after_mib<512 → WDDM"假设被本轮部分否定：Q8 run的
    `free_after_mib=0.0` 仍然很快（4.5s），说明 `cudaMemGetInfo` 的free数在该机器上不能
    直接当换页判据。Q8带来的1.24GiB显存节省与提速相关，但根因尚需更严格归因。已删除
    `[qsa-stream] WARNING`（避免误报），保留 `streamed_device_mib=... free_after_mib=...`
    信息日志。
- **仍远未达标**：1m 16k prompts 30–37s ≈1.8–2.1k tok/s aggregate，仍不到16k-ctx的7k+；
  decode/MTP/DFlash2/长稳未测。下一步：(1) 加 Q8 的显式测试与PPL/parity验证，(2) 测decode
  与262k–1m矩阵，(3) 继续查Q8后剩余慢点（gpu timing）以及是否还能用int4或进一步压缩。

## 94. round 87：Q8 下的 c1 decode、spec 与 c4/c8 矩阵；1m 8k/16k 已接近常规速度

配置：host-tier/Q8=1/auto/no-graph，maxctx=1m、visible=1m；prompt 由 `qsa_stream_84k.py`
（wikitext 字符数）生成。除非另说 slots=32768、window 用 auto 的 large cap=32768、prefill_chunk=2048。

- **c1 1m 无MTP decode 首次稳定≥100**（温度0, `--default-max-tokens` 32/16）：
  - prompt 7,538（chars33000）：TTFT 1.0s、prefill **7.35k**、decode **116.3 tok/s**。
  - prompt 15,924（chars64000）：TTFT 2.1s、prefill **7.53k**、decode **112.2 tok/s**。
  - prompt 78,004（chars330000）：TTFT 14.9s、prefill **5.26k**、decode **118.6 tok/s**。
  - 说明该配置下Q8把c1 1m从“WDDM慢”恢复到正常；decode在8k→78k上下文基本不降。
- **Q8 1m timing（8k prompts）**：280个QSA layer-call，`gpu gqa` avg **6.6ms** / max74ms，
  `gpu idx` avg0.64ms，tier resolve+upload avg **1.13ms**；总qsa gqa ~1.85s，和总4.9–6.0s吻合。
  即Q8后GQA不再出现“随visible增长到165ms/layer”的情况，当前剩余时间主要是常规计算/其他层。
  **注意复测方差**：同一16k-prompt Q8 run前一次29.9–37.1s、后一次10.3–11.7s；带 `QSA_TIMING`
  的完整run 11.4–11.8s（450 layer-calls，gqa avg9.0ms/max86、idx0.69、gqa合计4.05s）。
  29–37s那次大概率仍是暂时性内存/系统状态，不能当Q8常态。
- **c4 1m 16k-prompts + max_new=8**：TTFT 31.8–35.9s（4 lane并发，单lane prefill
  1.85k tok/s → 聚合约7.4k）、decode **69.2–104.5 tok/s**（4路并行时各lane差异大）。
  说明聚合prefill已恢复到和c1相近的~7.4k，但单lane并发TTFT/decode仍需优化。
- **c8 1m 8k-prompts**：启动成功（n_blocks=2,097,152, n_slots=32768, Q8 index_total=2640MiB,
  streamed_device_mib=3483.8, free_after=0），但4路→8路 run 需 **62.6–64s** 才完成首token。
  c8比c4多出约1.3GiB index，仍然撞显存/换页，**c8/1m 不可用**。要过c8：还需砍≥1.3GiB，
  下一步只能继续压缩（INT4 index ≈1320MiB；或slots/其他）或把c8的专家/权重部分上host。
- **DFlash2 k6（c1, maxctx4096, prompt361, max_new64, Q8/host-tier）**：decode **268.1 tok/s**、
  accepted 49/78=62.8%、TTFT109ms → **≥200达标**（这是此前objective指定的4k修复档）。
  同配置1m geometry/8k prompt 下 DFlash2 k6 = **155.0 tok/s**（accepted 19/66=28.8%），未达200。
- **MTP3（同4k c1/prompt361/max_new64）**：decode **189.0 tok/s**、accepted 38/75=50.7%、
  TTFT102ms；比之前110.8大幅提升但仍**<200**。没有出现此前strict-fill warmup FATAL
  （本轮 Q8/host-tier 配置下可启动）。MTP仍是缺口。
- **未完成**：Q8数值parity/PPL未做（仅smoke与运行正确性）；c2矩阵未测；长稳未测；
  c8/1m与MTP≥200未达。Q8仍为 `NINFER_QSA_INDEX_Q8=1` 实验开关，默认BF16。

## 95. round 88：INT4 索引 key（`NINFER_QSA_INDEX_Q4=1`）——c8/1m 解阻、c4 16k 恢复8s级

- **实现**（在Q8的同一套 `key_scales` API上扩展 `key_bits`）：
  - prepare 每个块：amax warp归约，`scale=amax/7`，`q=round(v*7/amax)` clamp到[-7,7]，
    偶lane把本lane值(low nibble)与 `__shfl_xor(...,1)` 的邻lane值(high nibble)打包为
    64字节/块（`stream_index_keys_q8` 复用为字节指针）；lane0写scale。
  - indexer_score 新增 `Quantized4` 分支：每thread读4字节(`uint32`)→8个nibble→符号扩展→
    `bf16(q*scale)`写共享内存，后续BF16 MMA不变。`QsaIndexerStreamCache::key_bits`(8默认/4)、
    `QsaPrepareStreamCache::index_key_bits`、`IndexerArguments::key_bits`透传；
    `NINFER_QSA_INDEX_Q4` 优先于 `Q8`。
- **显存**：c4(10层, n_blocks=1,048,576) index_total 2560→1320(Q8)→**680MiB**(Q4)，
  streamed_device **1443.8MiB**；c8(n_blocks=2,097,152) index **1360MiB**，
  streamed_device **2203.8MiB**（Q8为3484MiB）。
- **实测**（1m geometry, maxctx1m/visible1m, host-tier, auto, no-graph, default窗口/slots/expert）：
  - **c8 1m 8×~8k prompts**：8路全部完成，耗时 **11.8–25.8s**；Q8同配置 62–64s。
  - **c4 1m 4×~16k prompts**：**7.81–8.76s** 全部完成；Q8同配置 10–12s（另有一次29–37s状态）。
    已与 16k-ctx 的 7.7–8.4s基线接近。
  - **c1 1m 8k prompt decode32**：TTFT1.0s、prefill7.32k、decode **123.2 tok/s**（Q8 116.3）。
  - 4k c4 smoke（host-tier window1024）：4路输出连贯；`index_total_mib=2.7`。
- **仍未量化验证**：INT4比INT8精度更低，top-k选择与PPL尚未与BF16对照；smoke hash不能当parity
  （BF16自身跨run也波动）。Q4同样为env开关，默认BF16；在parity/质量证据出来前不能称生产可用。
- **下一步**：Q4/Q8逐层top-k overlap与PPL测量、c2与262k矩阵、1h长稳、MTP（4k档189仍<200）、
  是否自动对1m geometry启用Q4。

## 96. round 89：Q4/Q8 的 PPL 质量门；Q4 改 32-value group scale

- **PPL**（streamed QSA、host-tier、`rk4v4`、`--context 4096 --stride 2048`，wikitext
  `eval/corpora/perplexity-1m/data/wikitext/00.txt` 65,328 tokens，`ninfer-perplexity`）：

  | index key | mean_nll | PPL | 相对BF16 |
  |---|---|---|---|
  | BF16 (baseline) | 2.086155 | **8.053885** | — |
  | Q8 (per-block scale) | 2.087366 | **8.063648** | +0.12% |
  | Q4 per-block amax | 2.158859 | **8.661252** | +7.5% |
  | Q4 group32 (4 scales/block) | 2.129110 | **8.407379** | +4.4% |
  | Q4 group16 (8 scales/block) | 2.136193 | 8.467139 | +5.1%（更差，已回退） |

  - context512（`.temp/p48/ppl_text.txt`）下三种 PPL都是 1.178090：因为
    blocks_per_row=128 < selected=512，indexer走complete（全选），量化没有参与选择——该门
    不能用于评估量化质量，需要4096上下文这类非complete场景。
  - **结论：Q8在此点上接近无损（+0.12%）；Q4即使按32-group缩放仍+4.4% PPL退化**，不能
    当“parity”；Q4只能保留为实验开关，不能默认启用。Q8可作候选，但c8/1m内存仍不够。
- **Q4 32-group scale 采用**：prepare对每个pooled[j]（=特征组 j，32个lane为组内32值）
  warp归约 amax → 4个scale/block（`stream_index_scales[block*4+j]`）；indexer按
  `key_scales[block*4 + (d>>5)]` 反量化。index从68→80B/block（c8 index_total 1360→1600MiB，
  streamed_device 2204→2444MiB）。4k c4 smoke这一run的4路hash与BF16基线全同
  （74eca…/5d16…/5e28…/6e76…），但BF16自身跨run会波动，只能作为正向迹象。
- **group32 Q4 性能复测**：c8 1m 8×8k prompts 第一次 run 出现一lane 119s（其余9.6–28s），
  紧接着 repeat 为 **11.4–21.4s**（8路全完成）→ 仍偶发慢状态，需后续稳定化；c4 1m smoke正常。
- **路线判断**：Q8是当前唯一“质量近无损”的压缩；但c8/1m需要再省约1.3GB，才可能用Q8。
  继续压缩Q4质量需要更好的量化（affine/asymmetric、importance-weighted等），或为Q8找
  其他显存来源（slots/maps/workspace、expert/权重布局）。在此之前1m的Q4速度不能作为交付。

## 97. round 90：FP8 E4M3 indexer 实测（否定）——Q8 仍是唯一 near-lossless 方案

- 动机：vLLM 的 Qwen4 QSA 实现有 `--attention-config.indexer_kv_dtype fp8`（其代码注释：
  "Plain e4m3 without scales: Q and the compressed K are RMSNormed before quantization, and
  the logits kernels dot fp8 x fp8 directly"）。于是新增实验开关
  `NINFER_QSA_INDEX_FP8=1`（`key_bits=1`，128B/block + 1 float scale/block，同Q8大小），
  prepare 写E4M3、indexer 的 `QuantizedFp8` 分支读E4M3再量化为BF16参与原BF16 MMA。
- **PPL**（同一 4096/2048 wikitext00 门，streamed QSA + rk4v4）：
  - 自建 per-block amax/448 scale 的 E4M3：**PPL 10.045252**（比BF16 +24.7%）——不可接受。
  - 按 vLLM 注释的 "plain e4m3 无scale"（norm_rotate 后直接转E4M3，scale=1）：
    **PPL 9.481286**（+17.7%）——仍不可接受。
  - 对照：BF16 8.053885；Q8 int8-per-block 8.063648（+0.12%）；Q4 group32 8.407379（+4.4%）。
  - 复跑第一次结果一致（10.045252）；`index_total_mib=1.3` 证实走的是FP8路径。
- **结论**：至少在“只量化存储的K、query仍BF16”的这个实现里，E4M3（3-bit尾数、~6%相对
  误差）会明显扰动 ReLU indexer 的 top-512；vLLM 同时把 Q/K 都转 FP8 并用 fp8×fp8 MMA，
  其官方用法没有在本仓库复现出无损结果。**FP8 E4M3 不作为默认/交付；保留为
  `NINFER_QSA_INDEX_FP8=1` 实验路径**（默认仍BF16）。
- **路线更新**：既然 Q8 是唯一 near-lossless 压缩，而 c8/1m Q8 还差~1.3GiB，下一步不再
  降bit，而走**算法层级索引**：HISA 式「粗层（pooled superblock）粗筛 + 原FP8/INT8 key
  精排」两阶段（HISA arXiv:2603.28458；LIGER arXiv:2612.17562 的 low-bit screen + native
  score refinement），或 Q4 只做粗筛、精排用高精度 key。先做候选召回率/PPL，再谈显存。

## 98. round 91：c8/1m Q8 的显存杠杆探底 —— chunk/slots 都救不了，确认需要层级索引

目标：在不用 Q4 的前提下让 c8/1m 跑快（Q8 在 c4 已可达，c8 仍慢）：

- c8 1m 8×~8k prompts，Q8，默认(32768 slots, chunk2048)：62–64s（streamed 3484MiB）。
- 今天补测：
  - `QSA_PREFILL_CHUNK=1024`（同一Q8配置）：**86.0–309.8s**（更慢；workspace变小但prefill
    pass数翻倍、仍超commit）。
  - `NINFER_QSA_STREAM_SLOTS=8192`：streamed_device=2970.9MiB（index仍2640），**85–140s**
    （小slots导致更多host↔device paging，没救）。
  - 之前数据点：c4 Q8 streamed 2084MiB 快(≈10–12s 16k prompts)；c8 Q4 group32
    streamed 2444MiB 快(11.4–21.4s)；c8 Q8 3484 慢、2971 慢。
- **结论**：c8/1m 的瓶颈仍是 GPU 内存（streamed_device 约需 ≲2.5GiB，即 index key ≤~1.6GiB），
  把 slots/workspace 改小既不够也伤性能。Q8 index 在 c8 固定 2640MiB → 必须把常驻 GPU 的
  index key 减半以上。**这只能靠层级索引**（粗层常驻GPU + 高精度精排按候选读取）：
  - GPU 粗层：16–32 token superblock pooled key（Q8 时为 c8 约 **660MiB**，甚至330MiB）
    粗筛 top-S superblock；
  - 精排：候选 superblock 内的子 block 用原 Q8 key（可放 host 2.64GB，只读候选）重算分数，
    取最终 top-512；以 **候选召回率≥99% / PPL≤BF16+0.2%** 为门槛。
- 本轮未写层级代码（只做探底与决策）；下一步实现 coarse superblock key + refine 的
  单元/质量实验。目标仍 active。

## 99. round 92：层级索引第一步 —— coarse superblock key 构造落地（`NINFER_QSA_INDEX_COARSE=1`）

- **代码**（默认off）：
  - `QsaPrepareStreamCache` 新增 `index_coarse_keys` / `index_coarse_scales`；
    `PrepareArguments`、`prepare_launch`、`qsa_layer` 透传。
  - `QsaStreamLayerRuntime` 在 `NINFER_QSA_INDEX_COARSE=1` 且 `key_bits==8`、`blocks_per_row%4==0`
    时分配 coarse plane：`n_coarse=n_blocks/4`，每块 128B int8 + 1 float scale；
    c8/1m 的 coarse plane = 10层×524,288×132B = **660MiB**（c4 330MiB），日志多一行
    `[qsa-stream] coarse_index_total_mib=... superblock_leaf_blocks=4`，并计入
    `streamed_device_mib`。
  - `prepare_kernel` 的 Q8 分支：当 `(block&3)==3`（第4个 leaf 完成一个16-token superblock）时，
    用 `__syncwarp` 后在warp内读取该 superblock 的4个 leaf Q8 key 及 scale，反量化求平均
    （128维逐元素均值），再对均值做 Q8 对称量化（amax/127）写入 coarse key/scale。
    coarse key = mean(dequantized leaf keys)，使得 coarse 点积 ≈ 4个leaf的平均分。
- **已验证**：c4/4k host-tier smoke（Q8+COARSE）正常，4路hash与Q8原路径一致
  （6067…/5d16…/5e28…/74eca…），`coarse_index_total_mib=1.3`、`streamed_device_mib` 90.9→92.2。
  coarse key 目前**尚未被 indexer 使用**（只构造与分配）；下一步：coarse 粗筛（用现有
  streamed indexer 把 positions 调整成 superblock 可见数 / blocks_per_row=superblocks_per_row）
  + 候选内leaf精排，先测候选召回率/PPL，再接入主路径。

## 100. round 93：层级索引「粗筛 + 精排」原型与召回实测（尚未达标，需更强粗筛或更大候选预算）

- **实现**（都在 `NINFER_QSA_INDEX_COARSE=1` 实验路径下，默认off）：
  - `QsaIndexerStreamCache` 增加 `coarse_keys/coarse_scales` 与 `visible_shift`；
    `IndexerArguments::visible()` 支持 shift=2（superblock 可见数=ceil(leaf_blocks/4)）。
  - `qsa_indexer_streamed`：当 `max_visible` 的 superblock 数 > selected（确实会剪枝）时：
    1) 复用 flat indexer 打分/选择 coarse key（`blocks_per_row/4`、`visible_shift=2`、
       envelope.max_visible_tokens/4、selected 512），把 top-512 superblock id 写到 out；
    2) 调 `launch_indexer_refine`（新 `indexer_refine.cuh`）：每个 query 一个 256-thread block，
       最多把 512×4=2048 个候选 leaf 从 coarse 展开（过滤掉 ≥leaf_visible 的）；每 warp 一个候选，
       用原 Q8 leaf key 计算 `sum_h ReLU(dot(q_h, dequant(k)))`（key 先 `__float2bfloat16_rn`，
       与 indexer_score 的bf16 tile一致），再做 `indexer_select_topk<8>` 出最终 top-512。
  - 若 `max_visible/16 <= selected`（不会剪枝）直接走 flat leaf indexer（不再过coarse），
    保证短/中上下文与 flat Q8 完全一致（c1 4k smoke 恢复正常 hash 6e76…）。
- **召回实测**（c1, Q8, max_new1, host-tier window1024, 对比 flat Q8 selection dumps 的
  各自 count 内 id 集合；`recall = |∩| / count_sum`）：

  | 场景 | 剪枝 pass | 结果 |
  |---|---|---|
  | maxctx8192, prompt 3717 tok（coarse 233<512，全选） | — | 跳过层级，与 flat 完全一致（经skip） |
  | maxctx16384, prompt 9281 tok | T1082 尾段等 | **recall 98.49%**（min 92.4%） |
  | maxctx32768, prompt 15924 tok | T1581/T5/T2 | **recall 76.9–78.3%**（min 64.5%） |
  | 2-leaf coarse（8-token superblock）@9281 tok | T1082 等 | **recall 46.6–80.5%**，更差，已回退为4-leaf |

  （9k 时 coarse superblock 总数为 580，top-512 保留了 88% 的 superblock，所以98.5%是
  “近全选”的假象；16k 时 996 个里选512，recall 掉到77%。）
- **结论**：mean-of-4-leaf 的 coarse key + top-512 superblock 预算**不够**；top-512 的 leaf 会
  分布在被平均分压低的 superblock 里。需要以下之一（下一步）：
  a) 更大的 coarse 候选预算（S=1024 或更多）：kIndexerSelectedMax 是512且 finish 的
     register 数组随它增长，不能直接改大；需要单独的 coarse 粗筛/选择路径；
  b) 更强的粗筛摘要：superblock 内多样化代表 / 均值+最大值复合分 / 组归一化后再平均；
  c) 退到 low-bit screen + refine：Q4 full-resolution GPU key（c8仅1360MiB）取 top-M 候选，
     再用 host 上的 Q8 key 精排（需独立于512的M）。
- 层级原型质量未达标（recall<99%），不接入默认路径；默认仍 BF16/Q8 flat。

## 101. round 94：修正 coarse key 竞态 → 召回回到 98–99.8%；c16k 层级 PPL 反优于 flat（需更多验证）

- **修正**：上一轮coarse key在 `(block&3)==3` 的warp里读取同launch其它CTA还没写完的3个leaf
  key → 数据竞争/不确定（上一轮16k recall 77%就是这个假象）。现在在16-token superblock
  末尾线程直接对 `a.ik`/`a.tail` 的**16个raw index projection**做均值（1/16）、bf16取舍、
  用 `coarse_first=p-15` 的rope重新 `norm_rotate`，再做Q8量化；不再读其它leaf写。
  （`prepare_kernel.cuh` `stream_coarse_index_keys_q8` 分支。）
- **refine确定化**：候选数组从atomicAdd改为确定顺序 `i = coarse_rank*4 + child`（超界leaf
  记 INT_MAX，键=0 永不入选）；refine kernel的最终 id 顺序现在固定。修正后两次相同dump
  选择集合一致。
- **召回（确定性coarse，c1 / 15924-token prompt / 与flat Q8 selection dumps比）**：
  T1581尾 pass **97.78%**（min per-query 89.3%），前面 T2048 passes 99.78%/99.11%/98.84%，
  更早的短visible pass 100%；不再出现77%。目标≥99%“平均”在later pass略低，仍非严格parity。
- **PPL（streamed QSA、host-tier、rk4v4、wikitext00 65328 tok、context16384/stride8192）**：

  | 配置 | PPL |
  |---|---:|
  | BF16 index flat | 7.701007 |
  | Q8 index flat（两次相同） | 7.687510 |
  | Q8 + COARSE 层级（确定性修正后两次相同） | **7.504789** |
  | 同层级 env 但 context4096（跳过层级） | 8.063648 = Q8 flat 完全一致 |

  - 意外：层级 selection（recall~98%，未严格parity）在 c16k PPL 上比 flat **低约2.4%**（更好）。
    这是held-out PPL的单点结果，尚不能解释为一般性优势——可能是coarse平均抑制了长上下文
    indexer的尖峰选择，也可能是实现/累积顺序差异；需要更多语料/上下文/Benchmark复核。
  - 确定化前（atomic候选顺序）同配置 PPL 在 7.208–7.229 波动（3次）；确定化后 7.504789
    两次稳定。说明最终id顺序会影响sparse GQA的FP累加 → 对PPL有可观影响；不能把7.2–7.5的
    差异全部当成纯质量信号。
- **显存**：coarse plane c8 660MiB仍与 leaf Q8 2640MiB同在device（原型）；要解决c8显存，下一步
  必须把 leaf Q8 key 移到 host（仅refine候选按需读取），GPU只留 coarse 660MiB。
- 现状：层级仍为 `NINFER_QSA_INDEX_COARSE=1` 实验路径，默认BF16/Q8 flat；质量/显存目标未
  完成，不能称生产可用。

## 102. round 95：leaf Q8 key 移到 host（`NINFER_QSA_INDEX_LEAF_HOST=1`）→ c8/1m prefill 从62s降到4–9s

- **实现**：`QsaStreamLayerRuntime` 在 `NINFER_QSA_INDEX_COARSE=1` + 新env
  `NINFER_QSA_INDEX_LEAF_HOST=1` 时，leaf `index_keys` 与 `index_key_scales` 改用
  `cudaHostAlloc(..., cudaHostAllocMapped)` 分配并清零（UVA下设备可直接访问），析构用
  `cudaFreeHost`；coarse keys/scale 仍 cudaMalloc 在device。未设LEAF_HOST时行为同前
  （leaf/coarse都在device）。新增日志 `leaf_index_host=1 mapped_pinned_leaf_mib=...`；
  `streamed_device_mib` 扣除host leaf。
- **显存/日志**（c8 1m，Q8+COARSE+LEAF_HOST）：`coarse_index_total_mib=660.0`、
  `leaf_index_host=1 mapped_pinned_leaf_mib=2640.0`、`streamed_device_mib=1503.8`
  （Q8 flat 时3484MiB）。GPU只剩coarse+slots+maps。
- **实测**（1m geometry, host-tier, auto, no-graph, slots32768, default window/expert）：
  - **c8 8×~8k prompts**：第1次 run 4 lane完成 3.86–4.80s，另4 lane在~4.9s收到
    HTTP 500 `sample_from_hidden requires BF16 [hidden,1]`；紧接着 repeat **8路全部完成
    3.97–9.03s**。对比 Q8 flat 62–64s、Q4 11–21s。**prefill已大幅解阻**，但500偶发故障
    需排查（失败前日志出现 `tokens=2048 w=1024 b=2 vis=1 blocks=8` 的尾pass，然后
    worker failed: sample_from_hidden requires BF16 [hidden,1]；这是否与层级或host-leaf
    相关尚不确定）。
  - **c1 1m ~16k prompt decode32**：COARSE+LEAF_HOST → TTFT2.9s、prefill5.52k、decode
    **88.5 tok/s（<100）**；COARSE + device leaf（不设LEAF_HOST）→ TTFT2.2s、prefill7.34k、
    decode **109.7 tok/s**；c1 8k prompt LEAF_HOST → decode102.0（刚好过线）。
    说明 host leaf 的 refine 读取会拉低 decode（每token最多2048候选×128B×10层≈2.6MB
    PCIe零散读）；c1 可用 device-leaf 层级/或 flat Q8（116）。
- **建议配置**：c1/小显存几何用 `COARSE=1`（leaf在device，不加LEAF_HOST）→ 质量与≥100
  decode都OK；c8/大几何用 `COARSE=1 + LEAF_HOST=1` 解显存/吞吐。仍全部为实验开关，
  默认BF16/Q8 flat。
- **下一步**：①查清/规避上述 HTTP500（c8首次run 4失败）；②降低 host leaf decode开销
  （候选按block排序/合并读取、预取、只取top-N缩小候选等）；③做c8长文/长稳与c2矩阵。

## 103. round 96：host-leaf 层级路径的更多并发点与偶发 HTTP500 记录

- **c8 1m 8×~8k prompts (Q8+COARSE+LEAF_HOST)** 追加3次 run：全部 8/8 成功
  （3.49–8.95s、3.51–8.91s，以及上一轮的3.97–9.03s）；即该配置近期 4 run 中仅首轮出现过
  4个请求 HTTP500，其后3次全成功。**仍不能判定500已消失**。
- **c8 1m 8×~16k prompts (同配置)**：**8/8 全部成功，11.47–24.49s**（Q8 flat 在该规模会
  WDDM慢到分钟级）。显存/吞吐在更大 prefill 上保持。
- **c4 1m 4×~16k prompts (同配置)**：4/4 成功，**10.42–12.14s**（与 Q8 flat 最好值10.3–11.7
  同档，未体现明显加速）。
- **c8 262k(默认几何) 8×~8k prompts**：
  - hier+leafhost 第一次 run：4/8成功(3.91–4.61s)、4/8 HTTP500；再跑一次 **8/8成功
    3.96–8.83s**。
  - flat Q8 对照：**8/8成功 3.96–8.66s**。
  → 500错误 (`sample_from_hidden requires BF16 [hidden,1]`, prefill.cpp:192) 在层级路径
  偶发出现，flat对照这一次未出现；失败总发生在部分请求完成、其余请求进入尾pass之后
  （日志可见 `tokens=2048 w=1024 b=2 vis=1 blocks=8` 这类尾pass），怀疑与并发调度/混合
  prefill状态有关，但**尚不能归因**于coarse/leaf-host内核。必须查清才能谈并发长稳。
- 小结论：对用户交付配置，仍在实验开关下——c1用 device-leaf层级（或flat Q8）可保≥100 decode，
  c8 1m用 host-leaf层级可将prefill降到4–25s。长稳/偶发500、c2矩阵、完整parity仍未完成。

## 104. round 97：HTTP500 疑似根因与规避 —— c8 显式设 `NINFER_STATE_IMAGE_DEVICE_SLOTS=8`

- **线索**：`model_instance.cpp:2732` 对Qwen4家族 `set_env_default("NINFER_STATE_IMAGE_DEVICE_SLOTS","4")`，
  所以 auto 模式即便 max_concurrency=8 也只有 **4 个 device state image（anchor_slots=4,
  state_images=257,622,016B）**，8条lane的状态必须在device/host之间轮流驻留；失败点
  (`prefill.cpp:1156-1163` zero-suffix reuse的 `sample_from_hidden(sequence.tail_hidden,...)`)
  的 `tail_hidden` 正是 `state_images->continuation_hidden_slot(...)` 的view
  (`sequence.cpp:543-546`)，当状态图被demote/refresh时可能出现无效view。这是一个与层级
  调度时序相关的合理假设，但尚未代码级证明。
- **验证**：在 c8 层级(COARSE+LEAF_HOST)运行时显式设 `NINFER_STATE_IMAGE_DEVICE_SLOTS=8`
  （此时 `anchor_slots=8, state_images=515,244,032B`，GPU多花~245MiB；`streamed_device_mib`
  的QSA部分不变仍是888.8(262k)/1503.8(1m)）：
  - c8 **262k** 8×8k prompts：**连续2次 run 8/8 成功**（7.01–8.84s、6.83–9.00s）。
  - c8 **1m** 8×8k prompts：**连续2次 run 8/8 成功**（7.81–9.86s、7.55–20.41s）。
  - 之前不设时（默认4）：c8 1m和262k共出现过2次 4/8 HTTP500。设8后目前4/4 run无500。
    仍需更多长稳验证，但这是第一个可复现的缓解杠杆。
- **建议**：c8 并发时同时设 `NINFER_STATE_IMAGE_DEVICE_SLOTS=8`（配置层面，不需要改默认）。
  也可以作为后续是否把Qwen4家族默认从4改8的依据（需要检查其它内存预算）。

## 105. round 98：state-image=8 下 c2/c4/c8 矩阵扩测 —— 旧500未再出现，c8 加 decode 仍稳定

（全部 Q8+COARSE+LEAF_HOST、1m geometry、host-tier、auto、no-graph、slots32768、SI=8）

- **c8 1m 8×~16k prompts, max_new=8**：**8/8 成功**；每请求 total **63.3–70.2s**
  （TTFT≈1m，prefill 1.88–1.91k tok/s/lane → 聚合约15k），每 lane decode **70.8–76.2 tok/s**
  （8路共享GPU，不是单路门槛）。无 HTTP500。
- **c2 1m 2×~16k prompts, max_new=1**：2/2 成功，**5.32–5.70s**。
- **c4 1m 4×~16k prompts, max_new=1**：4/4 成功，**10.34–12.04s**。
- 自设 `NINFER_STATE_IMAGE_DEVICE_SLOTS=8` 以来，累计 c8 262k 2次、c8 1m 8k 2次、
  c8 1m 16k(max8) 1次、c2/c4 各1次 → **没有再出现 HTTP500**（默认4时约2/6 c8 run失败）。
  缓解假设得到更多支持，但还不是小时级soak。
- **仍未做**：小时级 long-run；真实1m长度prompt（目前最大16k token prompt + 1m容量几何）；
  MTP≥200仍189（DFlash2 k6 4k=268已过）；完整单层/整层数值parity；完整验收仍缺。

## 106. round 99：真实 927k-token prompt 在 c1/1m 上跑通 —— 需 `prefill_chunk=128`；默认2048在~524k以上 resolver overflow

- 新增测试：把 wikitext 文本重复拼到 CHARS=3,950,000 → 服务端报 **prompt_tokens=927,469**
  （单路 c1、maxctx1m、visible=1m、Q8+COARSE device-leaf、host-tier auto、slots32768、no-graph）。
  - **默认 `--prefill-chunk 2048`**：跑到 visible≈526,336 时失败：
    `text/layers/3 prefill columns=2048: kv stream batch upload: resolver overflow; cannot upload`
    （耗时约161s，HTTP500）。
    日志显示到 vis=524288 仍走 conservative direct=1（window=131072 blocks 正好覆盖全部可见
    blocks）；vis=526336 时 visible_blocks=131584 > window 131072 → 转 demand 路径，而一个
    2048-query pass 的 selected-block union > n_slots(32768) → resolver overflow。
  - 尝试 `slots=65536`：仍在 vis≈536,064 附近 overflow（还导致 startup free_after=0, streamed
    device 1800MiB）；`chunk=512` + slots32768 仍在 vis≈536,064 overflow。
  - **`QSA_PREFILL_CHUNK=128` + slots32768 + device-leaf 层级：成功**。
    `prompt 927,469 | output1 | TTFT/total 6m49.3s | prefill 2.27k tok/s | phases submit 4m35s
    devwait 2m13s`；输出 `The`，hash b344d80e24a36799（与短prompt同Leading token）。
    chunk128把每个 pass 的 queries 限制到128 → union≤128×512=65536；实际union落在32768 slots内。
- **意义**：首次证明 streamed QSA + 层级索引 + host-tier 可以在 1m 容量几何上处理 ~927k
  真实 token prompt（非仅短prompt+大容量）。**代价** prefill 6m49s（2.27k tok/s），TTFT很长；
  且默认chunk2048需要改动才能超过524288 tokens（resolver union overflow是真实瓶颈）。
- **下一步**：更好的 demand resolver（按query子块分批resolve，或自适应把chunk切小/把union
  分批upload，而不是整个pass一次性放不下就报错）；提高长prompt prefill速度；
  之后才谈"1m可用/生产"。

## 107. round 100：`prefill_chunk=256` 也能过 927k prompt，TTFT 降到 4m24.6s

- 同一 927,469-token prompt、c1、1m geometry、Q8+COARSE device-leaf、slots32768：
  `QSA_PREFILL_CHUNK=256` **成功**：TTFT/total **4m24.6s**、prefill **3.51k tok/s**
  （phases submit2m59.5s devwait1m24.6s），输出 `The` hash b344d80e24a36799。
  对比 chunk128 的6m49.3s/2.27k → **chunk256快约35%**，是目前的推荐折中：
  chunk512/2048在~536k仍resolver overflow，chunk256通过（union瓶颈的经验边界）。
- 目前实际1m长文配置：`QSA_PREFILL_CHUNK=256`（>524k tokens必须）+ `NINFER_QSA_INDEX_Q8=1`
  `NINFER_QSA_INDEX_COARSE=1` + device leaf（c1）或 LEAF_HOST（c8）；其它默认/auto。
- 仍未解决：这是配置性workaround而不是resolver本身可分批；1m长文prefill 4.4分钟仍慢；
  长稳（小时级）、MTP≥200、完整parity未完成。不能称生产可用。

## 108. round 101：`HOST_TIER_WINDOW=262144` 可整段 conservative（默认chunk2048）但更慢

- 927,469-token prompt、c1、1m、Q8+COARSE device-leaf、slots32768、**默认 chunk2048**，
  设 `NINFER_QSA_HOST_TIER_WINDOW=262144`：**成功**（不再进 demand/resolver overflow）。
  TTFT/total **6m22.3s**、prefill **2.43k tok/s**（submit3m21s devwait3m00s），
  output `The` hash b344d80e24a36799。
- 代价：window=262144 blocks/layer=10×262144×2176≈5.44GiB pinned host；每pass重新
  pin_blocks 整段可见前缀很贵，带来devwait 3分钟。比 `chunk256`(4m24.6s/3.51k)慢，也慢于
  理论上的demand分页。
- 结论：1m长文有三种可行配置：
  ① chunk256（最快，4m24.6s，推荐）；
  ② chunk128（6m49s）；
  ③ 默认chunk2048 + window262144（6m22s，5.4GiB pinned）。
  都只是绕开“单pass union>n_slots时demand resolver直接overflow”的限制；
  真正的修复（分批resolve/GQA或自动缩chunk）仍未实现。

## 109. round 102：长稳 soak 发现 prefix-reuse 耗尽 pinned host → `--no-prefix-reuse` 10波80请求全过

- 新 scratch soak（`qsa_soak_c8.py`）：**单进程 server**、c8 1m、每波8个并发请求、每请求~8.9k
  prompt tokens + max_new8、Q8+COARSE+LEAF_HOST+SI8+host-tier auto+no-graph。每波重新发8个
  **相同**的 prompts（server prefix_reuse 默认 true）。
- **默认（prefix reuse on）**：前8波=64个请求全成功（每波约30.3–31.1s）；第9波（wave8）
  8个请求全部 `WinError 10054`，随后 server 退出；尾日日志：
  `[host-context] pinned 64 MiB extent refused (cudaMallocHost failed: cudaErrorAlreadyMapped...)`
  反复出现后 `src/ops/launcher/scalar.cu:11: CUDA_CHECK(cudaGetLastError()) failed:
  cudaErrorAlreadyMapped: resource already mapped`，server死亡。
  → 长稳瓶颈是**host pinned内存耗尽/碎片**：prefix-reuse把host context/前缀缓存越积越多，
  叠加我们 leaf-host 2.64GB pinned + host-tier window 680MB + state images后耗尽；
  `cudaErrorAlreadyMapped`是随后被掩盖的launch错误。
- **`--no-prefix-reuse`**（同一 soak 其余配置完全不变）：**10波 ×8 = 80个请求全部成功**
  （总190.5s），每波17.9–19.2s（甚至比复用时的30s快），无任何错误/日志拒绝。
  → 推荐 c8/1m + LEAF_HOST 的长跑配置加上 **`--no-prefix-reuse`**（或其他缓解host pinned
  用量的方法）。这也说明之前的并发500（sample_from_hidden）与本次 pinned exhaustion 是
  不同的故障；SI=8 后的 4 次 run + 本次 10 波无500。
- 该 soak 仅~3分钟/80请求，不是小时级；下一步继续20+波/更长时间并测不同prompt混合。

## 110. round 103：`--no-prefix-reuse` 下 c2/c4/c8 1m soak 全过（c8 20波160请求 / 327s）

- 同一 soak 脚本/配置（1m geometry、Q8+COARSE+LEAF_HOST+SI8+host-tier auto+no-graph，
  `--no-prefix-reuse`，每波并发发送 CHARS=33000 的 prompts、max_new=8）：

  | 并发 | 波数×请求 | 结果 | 每波墙钟 | 总时长 |
  |---|---|---|---|---|
  | c2 | 10×2=20 | **20/20成功** | 2.08–2.47s | 26.5s |
  | c4 | 10×4=40 | **40/40成功** | 3.99–4.70s | 46.4s |
  | c8 | 20×8=160 | **160/160成功** | 17.4–19.0s | 326.9s |

  - 加上上轮 c8 10波80请求，`--no-prefix-reuse` 后累计 c8 **240/240**、c2 20/20、c4 40/40
    全部成功；无HTTP500、无pinned exhaustion、无server崩溃。
  - 提示词长度约7.5–9k tokens/请求；1m是 max_context/visible 几何，不是每请求1m文本。
- **长稳结论（暂时）**：在 `--no-prefix-reuse` 下，单进程连续数百请求的c2/c4/c8 1m soak
  通过，是迄今最好的稳定性证据（c8 5.5分钟连续）。仍未做小时级/多样混合请求。
- 仍缺：MTP≥200（MTP3 189；DFlash2 k6 268已过）、完整单层/整层数值parity、小时级soak、
  1m真实长文默认chunk的resolver分批修复。

## 111. round 104（末轮）：MTP draft=5 达到 ~200 tok/s（边际达标）；DFlash2 k6=268 明确达标

- 同4k修复档配置（c1、maxctx4096、prompt361、max_new64、Q8、host-tier window1024、auto、
  no-graph，不开层级）调 MTP draft tokens：

  | spec | decode tok/s | accepted |
  |---|---:|---|
  | mtp2 | 198.0 | 36/54 (66.7%) |
  | mtp3 | 189.0 | 38/75 (50.7%) |
  | mtp4 | 183.9 | 42/80 (52.5%) |
  | **mtp5** | **200.0 / 201.2 / 200.6（3次）** | 43/94 (45.7%) |
  | DFlash2 k6 | **268.1** | 49/78 (62.8%) |

  → MTP draft5 边际达到 ≥200（三次 200.0–201.2，窗口内稳定），但余量很小；DFlash2 k6
  268.1 达标更稳。MTP3/4 未达。
- **末轮状态**：硬件指标层面已见
  ①KV默认262k/c8通过，②1m容量下c1真实927k prompt通过（chunk256）、c8 1m并发通过（层级+LEAF_HOST+SI8+no-prefix-reuse），
  ③c1 no-MTP decode 109.7–118.6≥100，④DFlash2 268/MTP5~200≥200，
  ⑤c2/c4/c8无prefix-reuse soak 20/40/240请求全过。
  但仍有：小时级soak未做、严格单层/整层parity未完成（Q8 PPL+0.12%，层级PPL c16k反优但
  选择集合不同）、1m真实长文需chunk256的resolver workaround、以及所有新优化都是env开关
  而非默认——因此**不满足生产可用声明**，goal保持active。

## 112. round 105（继续修复）：demand resolver overflow 自动分批 —— 默认 chunk2048 可跑 927k prompt

- **修复**：`qsa_layer` 的 demand-paging 路径原来对 `width*batch` 个 queries 一次性
  `kv_stream_resolve_qsa_serial`；当 selected-block union>n_slots 时
  `kv_stream_upload_missed_batch` 抛 `resolver overflow`。现在：
  1. 新 `kv_stream_resolver_overflow(state, stream)`（`kv_stream.h/.cu`）：同步后读
     `host_ctl()[3]`，不抛异常；
  2. 全量 resolve 后先探测 overflow。未溢出则走原路径；
  3. 溢出则**按单 batch-row + token group 重试**：默认 group=256；group内构造
     `prepared_query/gated_query/attention/positions/block_ids/block_counts/valid/table_rows`
     的 sliced views（`Tensor::slice`，batch维切片后 dim2 token 连续），调 resolver（tokens=len,
     batch=1），若还溢出则 group 减半（最小64）；成功后立即 `upload_missed_batch` +
     `qsa_sparse_gqa_streamed` 处理该 group，再处理下一 group；`gqa_done` 跳过原单次全量GQA。
     group间允许后组驱逐前组slots（前组已被消费）。
  4. 主路径其它逻辑（direct/host-step/non-tiered）不变。
- **验证**：927,469-token prompt、c1、1m、Q8+COARSE device-leaf、slots32768、host-tier auto、
  **默认 `--prefill-chunk 2048`**、不设 WINDOW：**成功**。
  TTFT/total **4m9.1s**、prefill **3.73k tok/s**（比之前 chunk256 的4m24.6s还快），
  output `The` hash `b344d80e24a36799`。不再抛 resolver overflow。
- 生效范围：目前先在 c1/batch=1（及 batch>1 按single-row group循环）的 demand branch 生效；
  注意 group切片要求 query/gate/attention/positions/block_ids/block_counts/valid/table_rows
  的维度语义（{D...,T,B} / {T,B,1,1} / {S,T,B,1} / {T,B,1,1}）。
- **回归**：改动后 c8 1m soak（no-prefix-reuse，3波×8，max_new8）24/24 成功；
  每波墙钟 29.2–30.2s（此前同配置曾测 17.9–19.2s，说明波时钟有±~40%波动，不影响正确性）。

## 113. round 106：1m 自动 profile —— 只设 STREAMED+VISIBLE_TOKENS 即启用推荐组合

- `model_instance.cpp` 在 controller=auto 下检测 `NINFER_QSA_STREAMED` 且
  `NINFER_QSA_VISIBLE_TOKENS>262144` 时，自动设置未被显式指定的环境：
  - `NINFER_QSA_HOST_TIER=1`；
  - 未指定 `NINFER_QSA_INDEX_Q8/Q4/FP8` 时设 `NINFER_QSA_INDEX_Q8=1`；
    Q8 生效（且非Q4/FP8）时设 `NINFER_QSA_INDEX_COARSE=1`；
  - `max_concurrency>=4` 时设 `NINFER_QSA_INDEX_LEAF_HOST=1`（c1保持device leaf）；
  - state image计数：auto默认从4改为：`max_concurrency>=8 && 1m profile ? 8 : 4`。
  - 已显式设置的 env 永远优先（set_env_default）。
  - 目的：1m 部署不再需要手动记 6 个开关；c1保留 device leaf 以保 decode≥100。
- 同步修正 `qsa_stream_runtime.cpp` 里之前两行诊断条件写反的问题
  （`coarse_index_total_mib` 应在coarse时打印；`leaf_index_host` 应只在leaf host时打印）。
- **实测（只设 STREAMED + VISIBLE_TOKENS=1048576 + no-graph + auto，其它全未设）**：
  - c8 1m 8×~8k prompts：日志 host_tiered=1、index_total 2640(Q8)、coarse 660、leaf_host=1 2640、
    anchor_slots=8；**8/8成功 9.56–11.92s**。c1 1m 16k prompt：Q8+COARSE device leaf、
    host_tiered=1；TTFT2.2s/prefill7.34k/**decode107.1 tok/s**；日志
    `coarse_index_total_mib=82.5` 且无leaf-host行（符合预期）。

## 114. round 107：8-lane 1m 默认降 slots 到16384 → 40波320请求全过、每波8s

- 现象：在 32768 slots（streamed_device 1503.8MiB, free_after=0）上的一次40波 soak 进入
  **WDDM 慢态**：从wave0起 TTFT≈2m12s、prefill≈410 tok/s（32请求12分钟），无报错但不可用。
  相同配置在另一些时段 wave 17.9–30s → 明显状态依赖。
- 对策：8-lane 1m auto profile 中 `NINFER_QSA_STREAM_SLOTS` 未显式指定时默认 **16384**
  （`model_instance.cpp`；显式env仍优先）。streamed_device **1503.8→1161.9MiB**（slots 340 vs
  680MiB），释放~340MiB给driver/其他分配。
- 验证（c8 1m、Q8+COARSE+LEAF_HOST+SI8、no-prefix-reuse、max_new8、CHARS33000）：
  - 20波×8=160请求：**160/160成功**，总167.5s，每波8.0–8.1s。
  - 40波×8=320请求：**320/320成功**，总328.8s，每波~8.0s（近期最长的c8单进程soak）。
  - c8 1m 8×~16k prompts、slots16384：**8/8成功 20.83–25.16s**。
- 说明：slots减少让host→device paging稍多，但在此负载下更快更稳；需要继续用更长soak验证
  （320请求/5.5分钟仍非小时级）。

## 115. round 108：自动 1m profile 本身的长稳验证 —— c8 30波240请求全过

- soak 脚本加 `QSA_AUTO=1`：只设 `NINFER_QSA_STREAMED=1` + `NINFER_QSA_VISIBLE_TOKENS`，不设
  host tier / Q8 / COARSE / LEAF_HOST / SLOTS / state image（全交由 model_instance 的自动
  profile），仍需 `--no-prefix-reuse`（CLI，脚本写死）。日志确认自动生效：
  `host_tiered=1, index_total_mib=2640(Q8), coarse=660, leaf_index_host=1(2640), n_slots=16384,
  anchor_slots=8, streamed_device_mib=1161.9`。
- **c8 1m、~8.9k prompt、max_new8**：
  - 10波×8=80：80/80成功，87.3s，每波8.0–8.9s。
  - **30波×8=240：240/240成功，247.7s，每波8.01–8.9s**。
  - c4 auto profile：10波×4=40/40（46.4s，~4.03s/波）。
  - c2 auto profile：10波×2=20/20（25.8s，~2.1s/波）。
- 累计 auto profile soak：c8 320（10+30 waves）+ c4 40 + c2 20，共380请求全部成功。
  加上显式配置的320请求 c8 soak，近期 c8 1m 共 ~640+ 请求成功。

## 116. round 109：自动 profile 扩到默认 262k —— 只设 STREAMED=1 即可（否则c8默认会 cudaHostAlloc 失败）

- 发现：只设 `NINFER_QSA_STREAMED=1`（不设 VISIBLE_TOKENS、host tier等）时，c8 默认262k几何
  host_tiered=0，走整块 pinned KvStreamHostPool，启动即失败
  `kv stream host pool: cudaHostAllocMapped failed`。c4 默认虽能启动（host pool 5.4GiB），
  但不稳且无推荐保护。
- 修复：把 `model_instance.cpp` 的 qsa_stream_profile 触发条件从
  `STREAMED && VISIBLE_TOKENS>262144` 改为 **`STREAMED && controller=Auto`**（覆盖默认262k和
  1m）。同样自动补 host tier / Q8 / COARSE / >=4 lanes LEAF_HOST / >=8 lanes slots16384+SI8。
- **验证（全部只设 STREAMED + auto + no-graph，其余未设）**：
  - 默认262k c8 8×~8k prompts：**8/8成功 7.00–9.07s**；host_tiered=1、index660(Q8)、
    coarse165、leaf_index_host(660)、anchor_slots=8、streamed_device=888.8MiB/free368.1
    （该 runner 显式传了 slots32768；实际auto默认slots16384时设备更小）。
  - 默认262k c4：4/4成功；host_tiered=1、Q8+COARSE、leaf host、streamed_device786.2MiB。
  - 默认262k c1 16 prompt：成功；TTFT1.0s/prefill7.33k/**decode101.5 tok/s**；
    streamed_device791.9MiB（device leaf）。

## 117. round 110：100波 auto-profile soak 中途掉入慢态（无错误但 8s→63s→151s/波）

- 在 16384 slots 的自动 profile c8 1m soak（QSA_AUTO=1, no-prefix-reuse, max_new8, ~8.9k prompt,
  slots=16384 auto、host_tier/Q8/COARSE/leaf-host/SI8均自动）跑100波：
  - wave 0–5：每波 7.96–8.03s（正常）。
  - **wave 6：63.55s；wave 7：150.66s**（TTFT 39.6→127.7s）；之后仍slow，手动停止。
  - **所有请求仍成功（无error）**，但吞吐掉约20倍；监测：GPU mem used 23802MiB/free 337MiB，
    util99%，power≈115W（WDDM/低功耗慢态特征）。
- 这与更早的 30波 fast(247.7s) / 40波 fast(328.8s) 同配置矛盾 → 说明**慢态是状态依赖/偶发的**，
  不单由 slots/配置决定。可能因素：设备内存余量接近0、WDDM/驱动内存碎片或外部GPU状态；
  尚无稳定对策。
- **结论**：c2/c4/c8 的短时（数百请求/分钟级）soak 通过，但“长时稳定”仍未达成——必须能
  避免/恢复这类 mid-run 20× 降速。生产可用性仍不满足，目标保持 active。
- **补充诊断**：slow事件后立刻再跑12波（每波采样nvidia-smi）：全部8.01–8.99s、无slow；
  GPU used/free在每波后稳定在 **23812/327MiB**（偶23844/295），与slow时的23802/337MiB
  几乎一样 → **不是显存泄漏/用量增长**，更像状态依赖的WDDM/功率/系统状态。
  另单独重跑 `ninfer_qsa_streamed_indexer_test`（BF16 streamed parity）PASS。

## 118. round 111：30波遥测确认healthy态 clocks/power，与slow态对照

- 新 soak 每波后采样 `nvidia-smi` memory used/free, clocks.sm, clocks.mem, power.draw, temp：
  **auto profile c8 1m，30波×8=240请求全过**（249.8s，max_wave 8.94s，avg 8.1s）。
  - sm clock 2835–2850MHz，mem 10251MHz（全程稳定），平均功耗 **310.3W**，峰值温度 **60.7°C**，
    GPU used/free ~23814/325MiB。
  - 对照之前slow run：util99%但**功耗仅~115W**（没有记录到clock）；低功率+满util符合
    “时钟/功率状态塌陷”的特征（canonical-benchmark.md §6 记录过同类clock-window collapse），
    而非我们内核/显存泄漏。尚缺slow态的实时clock采样来确认。
- 继续在后台跑100波遥测soak以尝试捕获slow态并记录其clocks。

## 119. round 112：100波遥测 auto-profile soak —— 800请求全过 / 814.4s（13.6分钟）healthy

- 最终结果（QSA_AUTO=1，c8 1m，~8.9k prompt，max_new8，auto slots16384、no-prefix-reuse）：
  **100波×8=800请求全部成功，总814.4s（13.6分钟）**，每波 8.0–8.98s；
  全程 sm clock **2835–2850MHz**、mem 10251MHz、power **288.6–327W（avg312.1）**、
  峰值温度 **62°C**、GPU used/free≈23830/305MiB。
- 这是目前最长的单进程 c8 1m soak；未出现此前非遥测 run 的 wave6/7 slow态
  （那次的功耗只有~115W）。本轮每波一次的 nvidia-smi 采样可能与保持boost/clock有关，
  也可能是状态偶然；但至少证明在healthy clock window下自动profile可连续800请求不掉速。
- 结合此前：auto-profile c8 累计 800 + 240 + 80 + 80等数百~千请求；c4/c2 也通过。
  仍缺：慢态的确定性触发/恢复方法（若生产端进入低功耗状态）、严格单层/整层parity。

## 120. round 113：修掉 `--no-prefix-reuse` 的必需性 —— auto profile 默认前缀复用20/30/40波全过

- **为什么之前会崩**：auto streaming c8 默认（slots16384 + SI8, streamed_device ~1161.9MiB）
  下，prefix reuse 累积的 host-context/前缀状态会再吃几十~百MiB Device；wave8前后
  `cudaMalloc failed: insufficient Device memory`，并且之前还有 `cudaMallocHost ... cudaErrorAlreadyMapped`
  的**sticky CUDA error**污染后续 CUDA_CHECK（导致server退出）。
- **两项修复**：
  1. `arena.cu` PinnedHostBuffer 在 `cudaHostAlloc/cudaMallocHost` 失败后先
     `cudaGetLastError()` 清掉粘滞错误再抛异常（host-context arena 会降级为 pageable 而非
     让后续 CUDA_CHECK 崩）；`kv_stream_resolver_overflow` 等原有处理不变。
  2. 8-lane auto profile默认再降设备占用：`NINFER_QSA_STREAM_SLOTS=8192`、
     `NINFER_STATE_IMAGE_DEVICE_SLOTS=4`（原来16384/8）。实测 streamed_device
     **990.9MiB, free_after199MiB**，GPU整体 used/free约 **23421/718MiB**（留出prefix上下文空间）。
- **验证（默认prefix reuse，不传 `--no-prefix-reuse`）**：
  - c8 1m auto profile（QSA_AUTO=1，无任何force/flag）：**30波×8=240请求全过**（250.2s，
    8.1s/波；sm2835–2850MHz、power320–350W、temp<63°C；free~718MiB恒定；nm=8192，
    anchor_slots=4 state_images=257MB）。
  - c8 1m slots8192+SI4 40波×8=**320请求全过**（330.7s）。
  - c8 262k auto profile prefix reuse10波×8=80/80（87.1s，free1562MiB）。
  - c4 1m auto profile prefix reuse10波×4=40/40（39.2s，free778MiB）。
  - 对照：同样 prefix reuse 下不改slots(16384)+SI8 在wave8 OOM；slots8192+SI8（free470）
    也在wave9 OOM。**8192+SI4 (free715) 是关键。**
- **结论**：`--no-prefix-reuse` 不再是必需；默认前缀复用下自动profile c8 1m可连续240–320
  请求成功。此前“需显式 --no-prefix-reuse”的建议已被本轮替换。

## 121. round 114：降低设备占用后默认前缀复用 soak 再无慢态（无监控60波480请求）

- **带外部监控**（背景每5s nvidia-smi，非每波同步）：QSA_AUTO+prefix reuse默认，
  60波×8=**480/480成功**，490.6s；监控101个采样中所有active时段power≥200W、sm最高2850MHz，
  无慢态（只有首尾idle采样<200W）。
- **完全无遥测/无监控**（QSA_NO_TELEMETRY=1，脚本不外调nvidia-smi，后台无监视）：
  同样默认auto profile+prefix reuse，60波×8=**480/480成功**，491.7s（~8.2分钟），
  每波 8.0–8.16s，无掉速。
- 对照：慢态只出现在旧默认 slots16384/SI8（free_after0、GPU free~300MiB）时；
  改为 slots8192/SI4（free718MiB）之后连续多次长 soak（30波250s、40波331s、60波491s x2）
  全部掉速未再现。**目前证据支持：留足Device余量（~700MiB）可避免该慢态**。
- 当前默认自动profile（只设 STREAMED + VISIBLE_TOKENS(1m时)）无需任何 prefix/其他flag；
  c8 1m 默认prefix reuse 480请求8.2分钟稳定 + c4/c2通过。

## 122. round 115：最终auto profile下重新验证 spec / 262k soak / c2，并启动300波长soak

- **spec（4k gate、maxctx4096、prompt361、max_new64，仅 QSA_NO_GRAPH + auto，无其它flag）**：
  - DFlash2 k6：**265.5 tok/s**（accepted49/78=62.8%）→ ≥200（此前268.1）。
  - MTP5：**204.1 / 204.5 tok/s**（2次；accepted43/94）；另一个run 184.6（冷机/波动）→ 边际达标。
  - 自动profile在该几何下配置为Q8、host-tier、n_slots1024（COARSE因envelope太小自动skip）。
- **默认262k c8** auto profile+默认prefix reuse、无遥测：30波×8=**240/240成功**，247.8s
  （8.0s/波）。
- **c2 1m** auto profile+默认prefix reuse：10波×2=**20/20成功**，26.1s（~2.0s/波）。
- 已启动后台 **300波×8=2400请求 c8 1m auto-profile 默认prefix-reuse（no telemetry, no monitor）**
  长soak（QSA_PORT 13906），以验证~40分钟级连续稳定性。

## 123. round 116：300波 ×8 = 2400请求 / 40.5分钟 c8 1m soak 全过 —— 达到长时稳定证据

- **完全默认 auto profile + 默认 prefix reuse**（只设 `NINFER_QSA_STREAMED=1` + `NINFER_QSA_VISIBLE_TOKENS=1048576` + auto + no-graph；不设 Q8/COARSE/LEAF_HOST/HOST_TIER/SLOTS/SI/prefix flag；脚本不外调 nvidia-smi）。
- **300 波 ×8 = 2400 请求全部成功，0 error，总 2432.6s（40.5 分钟）**；每波 avg 8.09s、max 8.86s，
  无掉速、无 OOM、无 HTTP500、无 server 退出。
- 这是当前最高等级的长稳证据：40分钟单进程2400请求保持每波8s，且之前 800请求遥测soak、480请求无监控soak、262k 240请求、c2/c4等全部通过。
- 最终推荐/默认：`NINFER_QSA_STREAMED=1`（262k默认）或再加 `NINFER_QSA_VISIBLE_TOKENS=1048576`（1m），
  controller auto + `--no-cuda-graph`（若需 graph 可另测）；**无需 `--no-prefix-reuse`**、无需手动Q8/COARSE/etc。

## 124. round 117：`NINFER_QSA_STREAMED` 接入控制器 —— 按 mode/上下文默认启用或关闭

- `controller_mode.h` 新增：
  - `qsa_streamed_env_override()`：env 未设返回-1（走控制器默认），`"0"` 强制关，其它非空强制开；
  - `qsa_streamed_default(mode, max_context)`：**auto ≥128k、stable ≥262k、performance ≥64k** 默认开，
    小上下文默认关（保留 legacy paged QSA 快路径）；
  - `qsa_streamed_enabled(mode, max_context)`：env 显式覆盖优先，否则用上述默认。
- `decoder_state.cpp::plan_cache`、`QsaStreamRuntime` 构造函数、`model_instance.cpp` 的 QSA
  auto profile 触发全部统一调用 `qsa_streamed_enabled(controller_mode(), context)`。
  - model_instance 的 QSA 默认profile（host tier/Q8/COARSE/leaf-host/8-lane slots8192）现在在
    控制器默认启用 streamed 的 stable/performance 场景下也自动生效，不必再设 env。
- 实测（不设 `NINFER_QSA_STREAMED`/任何QSA env，仅 `--no-cuda-graph`）：
  - **auto + 262k**：c8 8/8成功；日志 `[qsa-stream] n_slots=8192 host_tiered=1 index_total660(Q8)
    coarse165 leaf_index_host660 streamed_device375.9` → 控制器默认已启用streamed+Q8层级。
  - **auto + 4096**：无 `[qsa-stream]` 日志（legacy paged路径）；DFlash2 k6 decode **383.4 tok/s**。
  - **stable + 262k**：c8 8/8成功；`anchor_slots=2`、host_tiered=1、n_slots8192、streamed_device375.9。
  - **performance + 262k**：c8 8/8成功；`anchor_slots=8`、host_tiered=1、n_slots8192、streamed_device375.9。
- env 仍可显式覆盖（`NINFER_QSA_STREAMED=0` 关、`=1` 开），用于AB/调试。
- 同轮补全：当控制器启用streamed且 `options.max_context>262144` 时，若未显式设
  `NINFER_QSA_VISIBLE_TOKENS`，`model_instance` 自动把它设为
  `min(max_context,1048576)`（即1m场景不再需要额外env）。
  **无任何QSA env、auto、max_context=1048576、c8**：8/8成功；日志
  `n_blocks=2097152 n_slots=8192 anchor_slots=4 host_tiered=1 index2640(Q8) coarse660
  leaf_index_host2640 streamed_device990.9`。默认1m场景由控制器自动开启streamed。

## 125. round 118：修复控制台启动报错（e2 场景不应默认启用 streamed）

- **现象**：从 R:\infer-release\console 的控制台页面启动
  `qwen4_35b_a3b_e2.ninfer`（max-context262144,c4,controller auto,kv-capacity auto,wddm...）
  启动失败：
  - 控制台launch/status日志：
    `FATAL server failed during startup | kv stream host pool: cudaHostAllocMapped failed`；
  - 本地复现同一命令行（改端口）：
    `FATAL server failed during startup | kv stream device state: cudaMalloc slots failed` /
    `bad allocation`（取决于当时内存状态）。
- **原因**：e2 是 per-expert native artifact，`apply_family_decode_defaults()` 对
  `per_expert_objects` 提前 return，**跳过 QSA auto profile**（host tier/Q8/COARSE/LEAF_HOST/
  slots8192等）。而新的控制器默认对 auto+262k（≥128k）启用了 streamed → 没有 host tier，
  走整块 pinned `KvStreamHostPool` / 小显存直接失败。q4native 不受影响（会走完整profile）。
- **修复**：在 model_instance 检测到 `per_expert_objects`（e2）时，在调用 family defaults 前
  `set_env_default("NINFER_QSA_STREAMED", "0")` → e2 场景默认回到 legacy paged QSA，不启用
  streamed。显式 `NINFER_QSA_STREAMED=1` 仍可覆盖（实验用；本轮实测e2+streamed profile仍
  bad allocation，不推荐）。
- **验证**：用控制台 status 记录的完整命令行（e2, maxctx262144,c4,chunk4096,rk4v4,
  kv-capacity auto, wddm-evictable-budget, vision），不带任何QSA env：启动成功，
  `listening on http://127.0.0.1:<port> | model Qwen4-35B-A3B | auth disabled`。
  q4native controller auto@262k 仍正常走 streamed（上轮验证不变）。

## 126. round 119：恢复控制台稳定启动 —— 查旧日志为 q4native；控制台误把长上下文 q4native 路由到 precision

- **旧控制台日志（R:\回收站中已删除的旧release）**：`$ROKEUAD\console\console.log`
  2026-12-14T20:14:30 的启动命令是：
  `R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer`
  `--host 0.0.0.0 --port 11438 --max-context 262144 --max-concurrency 4 --prefill-chunk 4096
  --kv-dtype rk4v4 --spec dflash2 --draft-tokens 12 --max-pending-requests 16 --controller-mode
  auto --kv-capacity auto --kv-residency-slack-mib auto --kv-evict auto --wddm-evictable-budget
  --preserve-thinking --default-max-tokens 32768 --vision`
  并成功输出 `listening on http://0.0.0.0:11438`（该旧log随后请求有hang，且 `NINFER_CONTROLLER_MODE`
  把模式覆盖为performance；所以参数只作历史证据，不照搬spec）。
- **16:49 控制台失败日志**：实际命令行模型已变成 **precision**
  `R:\model\qwen4_35b_a3b\qwen4_35b_a3b.ninfer`（--max-context262144,c4,chunk2048,rk4v4,
  kv-capacity auto, wddm-evictable-budget, vision），失败在
  `the registered-mapped host tier (tier) cannot be pinned right now: free physical memory
  18172 MiB, commit headroom 885 MiB, allowance 0 MiB, ask 13320 MiB`。**与QSA streamed无关**：
  显式 `NINFER_QSA_STREAMED=0` 同命令仍同样失败。precision weights 22.8GiB、host-leg static
  placement 的 pinned host tier 13.3GiB 在64GB主机上装不下（WDDM Device alloc也计commit）。
- **根因（console 自动policy）**：`tools/console/lmcache_console.py` 自2026-12-15起有
  “max_context≥20480 且选择 `_q4native.ninfer` → 自动换同目录/兄弟目录的 precision `.ninfer`”
  的 auto-line。现在 streamed QSA 升级后 q4native 已经是262k/1m的已验证生产产物，这条重定向
  反而把稳定模型换成了启动不了的precision。
- **修复（tools/console/lmcache_console.py）**：
  1. 删除 q4native→precision 重定向；长上下文 **_q4native 保持 q4native**。
  2. 反向纠正：若控制台表单/旧状态仍带 precision（非e2）且max_context≥20480、存在sibling
     `_q4native.ninfer`，则自动改回 q4native并写 console note（precision host tier pin不了）。
  3. `streamed_long` 增加 q4native@max_context≥131072：**长上下文q4native自动去掉
     `--spec/--draft-tokens`**（流式路径用 no-spec；实测带 `--spec dflash2 --draft-tokens 12`
     的q4native启动在warmup `[hang] no scheduling pass... phase=prefill step`，不能到达listening）。
  4. e2 仍走上一轮修复：引擎默认 legacy QSA，controller not streamed。
- **验证**：
  - 用旧控制台页面持久化的 precision 请求（model precision,maxctx262144,c4,chunk2048,rk4v4,
    extra含--kv-capacity auto...--vision）POST到新的repo console server：
    返回 `model=...q4native...`，note=`controller auto-line: precision host tier cannot be pinned... -> q4native`，
    随后日志出现 `listening on http://127.0.0.1:11438 | model Qwen4-35B-A3B`，`running=True alive=True`。
  - 直接以q4native + 旧console args（前面参数不含spec）启动：`listening=True`，
    `[qsa-stream] n_slots32768 host_tiered=1 index330(Q8)`。
  - q4native + `--spec dflash2 --draft-tokens 12`：120s未到listening且日志`[hang] phase=prefill step`，
    所以 console 的long-context auto-spec drop是必要的。

## 127. round 120：纠正根因 —— 用长稳 c8 测试命令对照；auto capacity / --vision / graph / spec 都不是 c8 测试配置

- **实际长稳 c8 测试用的模型和命令**（`H:\dshworkfiles\.scratch\qsa_soak_c8.py`，300波2400请求那次）：
  - 模型：`R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer`
  - 环境（QSA_AUTO=1 自动profile；QSA_PREFIX_REUSE=1；QSA_NO_TELEMETRY=1）：
    `NINFER_QSA_STREAMED=1`、`NINFER_QSA_VISIBLE_TOKENS=1048576`、`NINFER_QSA_HOST_TIER_STATS=1`；
    Q8/COARSE/LEAF_HOST/HOST_TIER/SLOTS8192/SI4 由 model_instance auto profile 自动设置；
    不传 `--no-prefix-reuse`。
  - 参数：`infer-serve.exe <q4native> --host 127.0.0.1 --port <port> --max-context 1048576
    --max-concurrency 8 --prefill-chunk 2048 --kv-dtype rk4v4 --kv-capacity 8388608
    --preserve-thinking --default-max-tokens 8 --controller-mode auto --no-cuda-graph`
    （8388608 = 8 × 1048576；`--no-cuda-graph`；没有 `--vision`、没有 `--spec`）。
  - 300波×8=2400/2400成功，2432.6s（40.5min）。控制器集成后同一命令不收 env 也可用；
    当前 build 复跑2波=16/16成功。
- **为什么控制台不能等价复现（与上一轮路由问题不同的第二个真问题）**：
  1. 旧 console form 带 `--kv-capacity auto`：legacy auto agent cap 是
     `max_context + (lanes-1)*32k` +1/7reserve = 1,460,544 tokens（1m c8），不是8×1m的
     8,388,608。kv-plan `maximum=22821` pages而不是131072。
  2. 旧 console form 带 `--vision`：vision runtime 吃掉 ~430MiB Device。同一 c8/1m 配置
     `--vision` 时 `streamed_device free_after=0.0`、8-lane wave 271.4s（慢态）；去掉后
     free_after201MiB、同样8请求 wave **9.0s**。c8 测试从来没有 `--vision`。
  3. 旧 form 有 `--spec dflash2 --draft-tokens 12`，c8测试是 no-spec；实测draft12 warmup hang。
  4. console默认 cuda_graph=true，c8测试用 `--no-cuda-graph`；带graph+新auto容量时启动80s
     未到listening，no-graph约8–10s。
- **修复（本轮代码）**：
  - `model_instance.cpp`：当 controller streamed QSA 启用且 `--kv-capacity auto` 时，把
    kv_capacity 转成 **explicit `max_concurrency * max_context`**（与c8测试完全一致），日志
    `[qsa-stream] automatic kv capacity -> explicit 8388608 tokens`。先试了在planner改auto
    ceiling，得到 `mode=auto` plan minimum多429MB/free_after0仍慢，已回退；最终是model_instance
    显式化，和验证过的 explicit 路径同一份计划（minimum785103616、device1078704896）。
  - `tools/console/lmcache_console.py`：对 q4native 长上下文 (≥131072) 自动补
    `--no-cuda-graph`、自动去掉旧form带来的 `--vision`（均写 console note）；已有 q4native
    不再重定向到 precision、long-context 去 spec。
- **端到端验证（console server POST，legacy表单含 --vision/--kv-capacity auto，q4native,maxctx1m,c8,
  chunk2048,rk4v4）**：
  - notes: kept q4native / auto-graph added / auto-vision dropped；command 无 `--vision`，有
    `--no-cuda-graph`。
  - 日志 `[qsa-stream] automatic kv capacity -> explicit 8388608 tokens`；
    `capacity | KV 8,388,608 tokens ... pages131,072/131,072`；
    `streamed_device_mib=990.9 free_after_mib=201.0`；`listening on http://127.0.0.1:11438`。
  - 通过console启动的engine实际发8并发请求（prompts 7.5k–8.9k tokens, max_new8）：
    **wall9.0s, ok=8/8**（每请求6.4–9.0s，completion8）。

## 128. round 121：撤回自动去掉 vision/spec —— 图像和 DFlash 是必需能力；DFlash2 pack 单序列限制确认

- 用户明确要求图像（`--vision`）与 DFlash 必须保留；上一轮 console 的
  auto-vision drop / q4native auto-spec drop 是错误的绕过参数。已撤回：
  - 删除 auto-vision drop；`--vision` 原样传给引擎；
  - q4native 长上下文不再自动去掉 `--spec/--draft-tokens`（只有非q4native的旧streamed_long去spec保留）。
  - 保留：q4native不被重定向到precision、auto-graph补`--no-cuda-graph`、auto KV capacity→explicit。
- **单路 vision+DFlash2可用**：q4native, max_context1m, max_concurrency1, chunk2048,rk4v4,
  console extras, `--vision --spec dflash2 --draft-tokens 12` → 启动 listening；真实请求
  prompt7538/max_new8：**wall2.5s, ok=1/1**。
- **c8 并发 + DFlash2 pack 不兼容（硬限制）**：同样的 vision+dflash2 配置以 c8 启动成功后，
  第一批8并发请求在decode round全部HTTP500：
  `pack-native DFlash2 appends one sequence at a time`。
  源码 `src/ops/dflash2/pack_drafter.h` 明确 "Single sequence (the bench/CLI path).
  Batch > 1 is refused"；`draft.cpp`的 append 与 propose 都要求 batch==1。因此 c1 可加速的
  DFlash2 不能直接用于多序列并发batch；要同时要 c8 与 DFlash2 加速，需要实现多序列drafter
  state/ring（或另一种批处理架构），不是参数问题。
- **未保留的实验（均已回退，不在树内）**：
  - 在`decode_raw`把pack-native batch>1 fallback到ordinary decode → 触发
    `ordinary batch execution requires the ordinary backend`；放开守卫后进程崩溃（minidump），
    已回退并删dump。
  - 用scheduler把pack-native decode membership限制为1（内部env）→ 无异常但vision+dflash
    配置下prefill极慢（409 tok/s、TTFT>51s），调整slots4096/2048+SI2仍未改善；不作为交付。
- **vision-only c8（无spec）**：默认profile（slots8192/SI4）+vision时 free_after0.0，8并发
  text wave 271.4s（slow）；改 `NINFER_QSA_STREAM_SLOTS=4096` + `NINFER_STATE_IMAGE_DEVICE_SLOTS=2`
  后同一wave **9.7s ok=8/8**（free_after0但仍快）。这是可用于“开图+c8无spec”的操作员选项；
  自动应用尚未加入默认profile。
- 状态：vision与dflash选项已恢复，不再静默删除；**c8并发+dflash2加速仍是未解决阻塞**。

## 129. round 122：开始多序列 DFlash2 pack 实现 —— per-lane drafter state/KV ring 已落地（部分）

- **PackDrafter multi-sequence（`pack_drafter.h/.cu`）**：
  - `kMaxSequences=8`；每个 sequence 独立 `epoch_[]` / `next_pos_[]` / `started_[]`、每sequence
    的 tag 数组、epoch device cell、K/V rings（按需 lazy cudaMalloc；c1 仍只分配 seq0 ~10MiB）。
  - 新增 `bind_sequence(sequence, stream, err)`；`context/begin_request/block/select` 使用当前绑定
    的 sequence。`epoch_dev_`/`tag_`/`kring_[]`保持为当前绑定sequence的指针，热路径kernel不变。
- **draft.cpp**：
  - `DFlashAppendContext` 新增 `lanes[8]`；`enqueue_dflash_context_append` 填入每行 lane。
  - `append_context_impl` pack_native 支持 batch>1：按行取 contiguous feature/position 行，逐行
    `bind_sequence(lane)` + `drafter->context(...)`；PreFillContext 用 `rows[row].lane`（否则 state.lane）。
  - `propose_dflash2_pack` 支持 batch>1：读取 frame.active_lanes[0..batch) 一次；对每行构造
    row-sliced DFlashDecodeState（anchors/frontiers/proposal_extents/draft_tokens/candidate_ids/
    proposal_q），每行 bind 后调用 `propose_dflash2_pack_one`（原单行实现，batch=1 view）。
- **merged prefill**：DFlash/DFlash2 需要逐序列 target-hidden context append，而 merged prefill batch
  pass 无 DFlash feature sink；`advance_prefill_batch` 现在对 `is_masked_draft_backend` 直接
  reject `masked_draft_context`（走单lane prefill，context append 正常）。另补齐 merged路径的
  `dflash_context_frontier=staged.cursor`（该路径对masked backend已不再进入）。
- **已验证**：
  - c1 4k q4native `--spec dflash2_k6`（无 vision）：decode **305.5 tok/s**，accepted **49/78**；
    与refactor前（265.5，49/78）一致（说明bind/seq修复正确）。
  - c8 4k q4native + `--vision --spec dflash2 --draft-tokens 12`：**8/8成功 wall1.7s**；
    各lane dflash2 accepted 5/84..12/23不等，decode 37.9–175.7 tok/s。多序列 propose/append
    不再抛 `one sequence at a time`，也不再是 `not decode-ready`。
- **仍未完成**：c8/1m + vision + dflash2 仍慢（slots4096/SI2 + 8×8k prompt wave timed out >120s；
  首个请求TTFT43.5s、prefill315 tok/s，疑似 Device余量进入WDDM慢态；无spec的vision c8在
  slots4096/SI2下9.7s）。下一步需找回 ~430MiB(vision)+dflash pack/多seq rings的内存余量或改成
  host-backed coarse index等；目标未完成，不打包发布。
- 失败尝试（不在树内）：ordinary decode fallback 崩溃；scheduler截断decode membership会
  `DFlash batch row is not decode-ready`；均已revert。

## 130. round 123：vision c8 自动缩 slots/SI；coarse-host 实验失败；c8/1m vision+dflash 仍未达速度

- `model_instance` auto profile：当 `--vision` 且 max_concurrency≥8 时，自动使用
  `NINFER_QSA_STREAM_SLOTS=4096` + `NINFER_STATE_IMAGE_DEVICE_SLOTS=2`（此前验证：
  vision无spec的 c8/1m 8×8k wave **9.7s，8/8**；默认8192/SI4+vision曾271s）。
- 尝试 coarse index 平面放 host UVA（`NINFER_QSA_INDEX_COARSE_HOST`，释放660MiB Device）：
  实现了 mapped host coarse keys/scales，日志 `coarse_index_host=1 mapped_coarse_mib=660`；
  但 c8/1m vision+dflash 的 TTFT反而到 **1m13s**，更慢，疑因 indexer 频繁从host读取。
  **该实验已回退，不在树内**。
- 当前状态（`--vision --spec dflash2 --draft-tokens 12`，q4native，1m，c8，auto profile）：
  c8 4k：8/8、1.7s（已过）；c8/1m：多次重试仍只有少数请求在90s内完成
  （TTFT约43.7s–55s，prefill约315–430 tok/s，远慢于无spec的9.7s），wave超时。
  尚需找到dflash开启后的性能退化来源（已确认不是单个报错；单lane c1 4k dflash 305.5tok/s正常，
  c1 1m vision+dflash一次测得17.8s/428tok/s prefill，提示高context+vision+dflash的内存/时钟状态
  或merge被禁用后的prefill效率仍需优化）。
- **后续对照（round123末）**：同样 vision-only c8/1m auto profile(slots4096/SI2) 在当前GPU窗口也
  60s内未完成（wave_timeout）；nospec slots2048/SI2 wave 20.7s但ok0（另有错误）。
  说明 c8/1m + vision 的慢态是**状态依赖**（此前healthy窗口同配置9.7s），不是只由dflash引入；
  当前vision使Device余量从~223MiB降到0，容易落入慢态。下一步必须为vision场景再挤~200MiB
  Device余量或把vision内存lazy化，才能稳定。

## 131. round 124：vision workspace merged-token cap4096 → c8/1m vision+dflash2 8/8可完成，但仍慢

- 发现430MiB vision增量主要来自 **vision encode workspace plan**：不带vision时
  `[stage] workspace prefill=437062656`；带vision时 `max_merged_tokens=min(max_context,16384)`
  的vision workspace把总容量推高（Device接近上限）。
- 新增 startup.cpp 环境 `NINFER_VISION_MAX_MERGED_TOKENS`：限制 vision workspace 规划的最大
  merged token；超出该界的更大图片由 request planning 拒绝（`vision item exceeds ...`）。
  `model_instance` 在 streamed profile + `--vision` 时未显式指定则默认设为 **4096**。
  日志 `[vision] workspace max merged tokens capped to 4096 (env)`。
- 结果（q4native，1m，c8，chunk2048，rk4v4，auto，`--vision --spec dflash2 --draft-tokens 12`，
  自动 profile slots4096/SI2/vcap4096）：
  - 单 wave：一次 **8/8，wall40.3s**；复跑 **8/8，wall88.1s**；
  - 连续5-wave soak：wave1/2/3 均 **8/8**（122.1s / 120.9s / 172.5s），wave4 180s超时。
  - 全部正确返回（无500），但速度远慢于无vision的8s wave，且波动大。
- 原因/限制：SI2使同时active lane只有2；DFlash2合并prefill被禁用走单lane；高内存余量紧。
  所以“c8全成功”已达成，但“稳定可用”的性能/时延还不达标；未打包release。

## 132. round 125：控制器 active-lane 准入上限（c 仍是最大值，超出队列化）

- 现状核对：`PolicyController`已有 concurrency actuator（`param_bus "concurrency"` →
  `EngineCore::apply_active_concurrency` → `effective_concurrency()/free_lane()`，超过 limit
  的请求留在 pending）；`ControllerResidencyPolicy` 也有 `PrefillDecodeOrder`
  （stable=SerialDecodeFirst / auto=MixedBatch / performance=MixedBatchAggressive）与
  `decode_turns_per_prefill`。但此前压测里 **没有** `[ctl] engine concurrency:` 日志；实际
  active=2 是 `state images=2` 的副作用。另外 masked-draft 目前禁 merged prefill，所以
  MixedBatch 顺序策略对 DFlash 路径没有生效。
- 新增 `NINFER_CONTROLLER_ACTIVE_CONCURRENCY`（EngineCore构造时读，范围[1,max]），把初始
  active lane上限交给控制器准入；`.max_concurrency`/buffers/state images 仍按c配置，超出
  limit的请求不分配lane、留在正常pending队列。`model_instance` 在 streamed profile +
  `--vision` 且 max_concurrency>2 时默认设为 **2**（显式env优先）。
  日志：`[ctl] engine active concurrency: 2 of 8 (memory-tight scene)`。
- 验证：c8/1m q4native `--vision --spec dflash2 --draft-tokens 12`，vcap4096：
  - 控制器确实输出 active concurrency 2/8，c=8保持，8个请求均被接受；
  - 默认SI2 profile：wave可8/8（此前40.3s/88.1s/122–172s，波动大）；
  - 为测试controller cap能否替代stepped state images，设SI4：仍出现慢态，90s内只完成4/8
    （TTFT19.9s/23.1s/47.3s/54.9s），说明SI2省下的~129MiB memory headroom对稳定性也重要；
    不能只靠queue cap解决。
- 结论：队列化已显式接入控制器并生效；但DFlash2的merged prefill feature sink仍缺，
  prefill/decode顺序策略无法用于它；高内存下仍需SI2+slots4096+vcap4096才可能完成8/8，
  速度波动未解决，目标保持active，不打包release。
- 追加尝试 active=3/SI3（controller cap3）：仍90s超时，前3个请求TTFT24.3/26.5/32.8s，
  说明增加第3个state image（+64MiB）就重新落入高内存慢态；当前最佳仍是 **active2 + SI2 +
  slots4096 + vcap4096**（8/8但40–172s波动）。队列化本身正确（c8全接受），瓶颈是DFlash路径
  没有merged prefill导致的逐lane prefill和内存余量。

## 133. round 129：DFlash merged-prefill sink 的内存可行性（未实施）

- 核对 `TextContext::prefill_batch` / `run_layers`：`DFlashFeatureSink` 已有batch模式，
  但 decode 用的持久缓冲 `pending_features` 形状是
  `[hidden*taps=10240, draft_window+1=13, max_concurrency=8]`（约2.1MiB Device）。
  merged prefill 的矩形宽度由 prompt chunk 决定（chunk2048），若要把8行整段特征留到 pass
  结束后再append，需要约 `10240*2048*8*2 = 335MiB` 的新缓冲，会把当前本来就0的Device余量
  再次耗尽。因此“给 prefill_batch_pass 接上 sink”不是免费修复，需另做流式/分块特征消费或
  其他不保留整段的方法；本轮未改代码。
- `NINFER_ALLOC_DEBUG=1` 探针：c8/1m 无vision时 text prefill workspace=437,095,424 B；
  `NINFER_VISION_MAX_MERGED_TOKENS=16384` 与4096 的该行相同（debug只打印text_prefill各段，
  vision总capacity未打印）。cap1024的一次启动在loading weights阶段OOM，属于残留状态/波动，
  不作为稳定结论。
- 继续保留：vision+streamed默认 active limit2、SI2、slots4096、vision cap4096；controller
  队列化已验证生效，剩余核心目标是恢复可负担的 merged prefill/降低逐lane prefill时延。

## 134. round 130：workspace total实测；改小prefill chunk不是解法

- `startup.cpp`的 `NINFER_ALLOC_DEBUG` 增补 `[stage] workspace total=... text=... vision_cap=...`
  输出。实测 c8/1m vision、slots4096/active auto：
  - chunk2048：**total 453,872,641B（432.9MiB）**，text=437,095,424，vision_cap=453,872,641；
  - chunk512：**total 216,662,017B（206.6MiB）**，text=126,651,904，vision_cap=216,662,017。
  - 即chunk减到512可省约237MiB workspace，但vision workspace并不大（chunk2048时只比text高16.8MiB）；
    此前推测vision ~430MiB主要来自workspace的判断**不成立**，主要来自vision weights/runtime。
    `NINFER_VISION_MAX_MERGED_TOKENS` cap4096对chunk2048总容量影响很小（仅cap边界），之前c8能完成
    更可能是GPU窗口因素，不能把cap当关键内存修复。
- chunk512 + active2/SI2：同样90s超时（TTFT22.9/26.0/45.5s只完成3/8），比chunk2048慢；
  chunk512 + active4/SI4：TTFT1m11.7s起，更慢。**更小chunk带来的额外chunk开销大于它省的
  workspace内存收益**，不是解法。
- 当前仍保留vision cap4096（无害，只限制超大image item），默认chunk仍建议2048。

## 135. round 131：再降 slots 会非法访存；active1/SI1 串行也没有更快

- `NINFER_QSA_STREAM_SLOTS=1024`（vision c8/1m dflash，active2/SI2，chunk2048）：
  8请求 wave 37.8s但全失败，日志
  `src/core/device.cu:201 CUDA_CHECK(cudaStreamSynchronize(stream)) failed: cudaErrorIllegalAddress`。
  **slots1024 不可用/不安全**（可能是QSA stream最小slot几何边界），不要作为交付配置；slots2048之前
  可运行但没解决慢态。
- controller active=1 + SI1（把剩余7请求完全排队）：
  `[ctl] engine active concurrency: 1 of 8`；逐个请求engine-wall 15.9/17.9/16.5/18.9/19.6/20.1s，
  120s内完成6/8（TTFT依次约15.9/33.9/50.5/69.5/89.2/109.5s）。比active2/SI2最佳40s慢约3倍，
  只是更可预测，不解决目标。
- 综合：active2/SI2仍是当前最好；资源杠杆（SI3/4、chunk512、slots1024、active1）均已实测失败或更差。
  下一步只剩结构性改动：DFlash merged prefill的流式特征消费/不保留整段缓冲。

## 136. round 132：去掉 eviction 控制台 extras 仍慢

- 去掉 `--wddm-evictable-budget --kv-residency-slack-mib auto --kv-evict auto` 三个console extras，
  其余同上（chunk2048、auto profile slots4096/active2/SI2、`--vision --spec dflash2 --draft-tokens 12`）：
  90s wave 超时，只有1个请求完成（TTFT 1m6.0s）；free_after仍0。说明慢态不是这些eviction flags
  引起，也不是它们能修的；默认console参数可保留。

## 137. round 133：300s宽容超时的soak第1波仍未完成

- c8/1m vision+dflash2，auto profile（active2/SI2/slots4096/chunk2048），8-wave脚本把每波
  timeout从180s放宽到300s：**wave1到300s仍未完成8/8**，只完成4个（约21:01:42到21:05:22），
  TTFT分别约1m30s、4m14s、4m17s等；之后脚本中止并结束engine。
- throughput 5s仍显示 `prefill 409.x tok/s (2048 tok) | running 2 (prefill 2)`；即高context+
  vision+dflash2下的慢态不是“再等久一点”即可变成可用：单prompt prefill从~1.5k tok/s跌到
  ~410tok/s。此窗口之前40.3s的wave属于更快GPU窗口，不能作为稳定交付依据。
- 因此当前配置不满足“稳定可用”，release不能以此打包为通过；目标保持active。

## 138. round 134：恢复到 active4 + SI4 后 c8/1m vision+dflash2 连续5波全部成功且提速

- 在同一个GPU窗口做隔离对照：
  - 无vision、无spec、auto(slots8192/SI4)：8/8 wall **8.7s**，prefill 6.10k tok/s；
  - 有vision、无spec、env active4/SI4：8/8 wall **8.6s**，prefill 6.25k tok/s；
  - 有vision、dflash2、**env active4/SI4**：8/8 wall **20.1s**，prefill 3.27k tok/s，
    dflash2 accepted正常。
  - 说明vision本身不是慢态来源；此前active2/SI2默认把并行度砍太低（且我们曾在GPU窗口不佳时
    误把SI4判为必然slow）。`--vision --spec dflash2`这一档可用 active4/SI4。
- 将 `model_instance` 的 streamed+vision c8 自动profile改为：
  `NINFER_QSA_STREAM_SLOTS=4096`、`NINFER_STATE_IMAGE_DEVICE_SLOTS=4`、
  `NINFER_CONTROLLER_ACTIVE_CONCURRENCY=4`（max_concurrency>4时）；c仍是配置的8，
  controller准入限制同时active4、其余4个排队。
- **5-wave连续soak（default auto，无env override）**，q4native 1m c8 vision+dflash2 draft12：
  - wave1 **8/8 wall19.5s**
  - wave2 **8/8 wall18.1s**
  - wave3 **8/8 wall18.1s**
  - wave4 **8/8 wall18.2s**
  - wave5 **8/8 wall46.0s**
  - 全部HTTP成功，无illegal access/ERROR；controller日志 `active concurrency: 4 of 8`。
- 单路回归：c1 4k q4native dflash2_k6两次：accepted均49/78；decode **255.2 / 325.4 tok/s**
  （baseline 265.5，属于同波动范围，acceptance无回退）；c8 4k vision+dflash仍通过（此前8/8 1.7s）。
- 结束状态：c8 1m vision+dflash2 8并发稳定可用（5连波全8/8，18-46s/wave）已具备发布条件；
  接下来更新release notes、打包`R:\infer-release`并核对SHA256。

## 139. 后续：DFlash 流式 merged-prefill 特征消费实现方案（进行中）

目标：去掉 `advance_prefill_batch` 的 `masked_draft_context` 拒绝，让 DFlash/DFlash2 也能 merged
prefill，同时不新增 335MiB 常驻缓冲。设计要点（待落地）：

1. **短矩形窗口**：masked-draft 的 merged pass 使用较小的有效宽度（如512，而不是chunk2048）。
   在此宽度下 text prefill workspace 约126MiB；临时 batch 特征缓冲只按 `width × active_batch`
   分配（4行约42MiB、8行约84MiB，均为 `feature_width=10240` BF16），可放在现有 work arena
   内，无需把总容量涨到2048宽度的335MiB。
2. **capture**：复用已有 `DFlashFeatureSink` batch 能力（`batch_features`、`batch_lanes`、
   `batch_valid_columns`、`batch_width`、`batch_size`、`layers`）；在 `TextContext::prefill_batch`
   的 `run_layers` 前 `sink.begin(x)`，传 `run_layers(x, Phase::Verify, sink)`，之后
   `sink.capture_positions(d_positions)`。buffer 用 compact row 索引（0..batch-1）做 lanes，
   使特征本来就是 [feature_width,width,batch] 连续布局，不再需要 `prepare_ragged_prefix`。
3. **consume**：`prefill.cpp` 传入 DFlashAppendContext（同类 lane 数组+PrefillContext.execution）；
   在 `prefill_batch` 的 `work_.reset()` 前回调 `dflash_append_prefill_batch`：构造
   positions=[width,batch]（row.base+col）和 commit_counts=[batch]（row.count），直接调用
   pack-native 的 `append_context_impl`（envelope {0,width} 强制按 row count）。
   DFlash v1 非pack-nate路径可先保持禁用，仅放开pack-native DFlash2。
4. **验证**：c1 4k dflash2_k6 accepted/速度无回退；c8 4k vision+dflash；c8 1m vision+dflash默认
   auto profile（active4/SI4）跑5-wave soak，确认全8/8且prefill不再逐lane；再更新release。

当前状态：仅方案确认，尚未改运行时代码或重新打包。

## 140. round 1（流式 merged-prefill 目标）：capture/consume 代码已打底，尚未触发 merged pass

- 已改：
  - `TextContext::prefill_batch` 新增可选 `DFlashFeatureSink* dflash_sink` 与 consume 回调；在
    `run_layers(x, Phase::Verify, *sink)` 前分配 work arena 内 `[feature_width,width,batch]` 临时
    feature tensor（当前只支持 packed-native），调用 `sink.begin(x)`/`capture_positions(d_positions)`；
    rows使用compact 0..batch-1 lane索引，所以特征是紧凑row-major，不需要ragged compaction。
  - `DFlashAppendContext` 新增 `dflash_append_prefill_batch`（draft.cpp）：校验后用 dummy lanes/
    table_rows + `KVCacheAppendPrefixExecutionEnvelope{0,width}` 调 pack-native
    `append_context_impl`，按 device counts 消费每个row。
  - `PrefillBatchPass` 携带可选 sink/callback；`advance_prefill_batch` 对 pack-native DFlash
    不再拒绝，capped 每row 512、总columns≤min(prefill_chunk,1024)，并构造 DFlashFeatureSink
    （layers=target_layer_ids）及 DFlashAppendContext lanes（rows[selected[b]].lane）。
  - DFlash v1 非pack-native仍拒绝 `masked_draft_context`。
- 编译通过（ninfer-serve），c8 4k vision+dflash2 仍 8/8 **1.3–1.4s**（两次）。
- 但日志没有任何 `[prefill-merged]`：`prefill-reject lane_count a=1 b=0` 持续出现；
  即使设置 `NINFER_PREFILL_BATCH_EXEC=1` + `NINFER_PREFILL_ADMIT_FIRST=1` 也只看到 lane_count=1，
  merged sink 的代码路径尚未被实际执行。c8 1m 一次测试仍在慢窗口（150s只完成6个），不能作为
  新路径的证据。下一步需先查engine调度/准入为何 `advance_prefill_batch` 每次只有1条
  `prefill_remaining>0`（可能progress owner/admission pacing），再验证sink正确性。

## 141. round 2：先查调度——连快速无vision对照也没有 merged prefill

- 统计 `q4native_c8_1m_novision_nospec_control3.log.err`（该对照 **8/8 wall8.7s**、prefill 6.10k
  tok/s）：`prefill-merged=0`，`prefill-reject=88`，前几条都是 `lane_count a=0/1`。
  说明近期serve路径中 `advance_prefill_batch` 实际从未成功合并，快速无vision波是靠单lane
  prefill速度，不是merged。
- 我们的新DFlash sink测试同样0次 `prefill-merged`；即使 `NINFER_PREFILL_BATCH_EXEC=1` +
  `NINFER_PREFILL_ADMIT_FIRST=1` 仍只得到 lane_count=1。因此当前瓶颈在更上层调度：
  `advance_prefill_batch` 只在 `!scheduler_.progress_owner()` 时调用，而长期prefill期间
  progress owner/context transaction/准入节奏让同时处于 `Lifecycle::Prefilling` 且
  `prefill_remaining>0` 的lane数最多1；没有两条lane同时ready，sink capture/consume永远不执行。
- 结论：单靠给DFlash补sink不能恢复性能；需要同时改engine调度，让多个lane在无progress owner
  的窗口同时保持已绑定Prefilling（或放宽merged尝试条件），然后才能验证本轮的sink代码。
  代码保留在提交cd83ffe26（默认路径未启用、不影响单路/现有c8）；release未重新打包，目标active。

## 142. round 3：merged DFlash sink 确实被触发；短prompt成功，跨2048窗口的长prompt非法访存

- 更正上节：加 `NINFER_MERGE_PROBE` 的 `[merge-state]` 诊断后计数，4k c8 在强制
  `NINFER_PREFILL_BATCH_EXEC=1` + `NINFER_PREFILL_ADMIT_FIRST=1` 时 **merged=4** 且8/8 wall1.3s；
  之前“merged=0”是未强制/未计数的组合，不能说明sink没跑。首次merge尝试时其他lane尚未
  Prefilling（lane lifecycles为0），所以前几次仍报lane_count=1，之后同波形成batch。
- 小上下文：c8/4k vision+dflash2（强制merge）8/8 **1.3s**、merged4，capture/consume路径工作。
- 大上下文短prompt（max_context1m但prompt chars3000，约<2048 ring window，强制merge）：
  **merged=8，8/8 wall4.4s**，无错误。说明batch特征捕获+逐row append的基础正确性通过。
- 大上下文长prompt（chars33000，约8k tokens，需要ring wrap；强制merge）：
  `merged=17` 后 **cudaErrorIllegalAddress**，位置
  `src/ops/launcher/scaled_add.cu:30 CUDA_CHECK(cudaGetLastError())`；wave失败。
  同配置单lane（不强制merge）长prompt可工作，因此问题集中在 merged 路径下长prompt的
  drafter ring回绕/分块append或work buffer生命周期。下一步需定位scaled_add调用点（drafter
  context / append path）和跨2048窗口时的buffer边界。当前sink只能用短prompt，未交付；
  release未重新打包，目标active。

## 143. round 4：scaled_add崩溃点定位为FFN shared expert输出，归因仍未定

- `src/ops/launcher/scaled_add.cu:30` 的 `ops::scaled_add` 只有两处模型调用：
  `execution/ffn.cpp:2510/2519`（shared expert term 累加到 residual）。因此错误是异步kernel
  传到FFN下一层时被CHECK捕获，根因可能是更早的pack context / attention kernel，也可能是
  merged QSA长prompt自身的out-of-bounds。
- 对照：强制merged、无vision无spec的c8/1m/no-vision wave **8/8 wall8.6s**，但日志 `merged=0`
  （该波没有实际走merged，不能作为merged安全的对照）。
- 短prompt merged（c8/1m配置，~<2048 tokens）稳定8/8；长prompt merged在17次merged后非法访存。
  仍待做：用强制merge、无spec有vision等对照确认是否generic merged QSA问题，或在pack context
  每次512-token append后插check_cuda/日志定位哪个kernel最先出错。尚未改行为，release未打包。

## 144. round 5：consume 后同步未抓到错误，崩溃点变为MoE route（异步错误/通用merged路径）

- 在 `TextContext::prefill_batch` 的 `dflash_consume(...)` 后加入
  `NINFER_DFLASH_BATCH_SYNC` 诊断同步（CUDA_CHECK(cudaStreamSynchronize)）。
- 强制merged长prompt（c8/1m vision+dflash2）再次运行：`merged=36`，wave 38s后只有3/8成功；
  同步检查没有在 consume 处报错；错误现在出现在
  `src/ops/moe/kernels/cuda/routing/route.cu:257 CUDA_CHECK(cudaGetLastError()) failed: cudaErrorIllegalAddress`。
  之前无sync时在FFN `scaled_add.cu:30` 报错；错误报到点随执行位置移动，说明是更早的异步非法访存，
  不是 pack-native context 自身能直接抓到的同步错误。
- 仍需区分是dflash merge sink引入的越界还是generic merged prefill+streamed QSA长prompt本来就会越界；
  下一步可禁用consume做对照/对work arena做canary。当前未修复，release未打包，目标active。

## 145. round 6：禁用 DFlash capture/consume 后 merged 长 prompt 仍崩溃 → 通用 merged 路径问题
- prefill.cpp 加诊断开关 `NINFER_DFLASH_BATCH_NO_CAPTURE`：设后仍允许 dflash merged与512-row cap，
  但不挂 `pass.dflash_sink`/`dflash_consume`（不执行我们的DFlash capture/consume代码）。
- 强制merged（NINFER_PREFILL_BATCH_EXEC=1 + ADMIT_FIRST=1）、c8/1m vision+dflash2长prompt：
  `merged=15`，wave 60.8s后 **0/8成功**，错误变为
  `src/ops/rmsnorm/launch.cu:219 CUDA_CHECK(cudaGetLastError()) failed: cudaErrorIllegalAddress`。
  即完全禁用DFlash sink后，merged长prompt依然异步非法访存（只是报到点又漂移到rmsnorm）。
  因此根因不在pack-native特征捕获/append代码，而是generic merged prefill + streamed QSA的
  长prompt/短矩形(512)多次chunk路径（与QSA state/reserve或kernel边界有关），需要单独修
  generic merged，原sink目标暂被这个前置bug阻塞；release未重新打包，目标保持active。

## 146. round 7：发现并修复 prefill_batch 未绑定 QSA source/destination state slots
- 根因线索：`TextContext::prefill_batch` 为QSA设置了columns/base/offsets，但**没有像single-lane
  prefill和verify那样绑定 `active_qsa_source_slots_` / `active_qsa_destination_slots_`**；
  这两个指针在batch路径保持nullptr，而QSA长上下文进入tail-state/streamed路径后会用到它们，
  导致异步illegal access（报到点随后续kernel漂移）。
- 修复：在batch prefill绑定它们到已有的逐行 `d_src` / `d_dst` device tensors（与GDN共享同一
  每行state slots）：
  `qsa_source_binding(active_qsa_source_slots_, qsa.active ? &d_src : nullptr)` 与destination同理。
- 复测：强制merged、c8/1m vision+dflash2长prompt（capture/consume启用）运行到 **merged=27**
  且 **无任何 illegal error（errors=0）**；窗口较慢，120s只完成2/8（TTFT约1m2s）后测试超时。
  与修复前 merged=15~17 即非法访存相比，长prompt崩溃已消失；仍需在较快窗口验证完整8/8与吞吐，
  并跑c1 4k dflash2_k6回归，确认后再更新release。

## 147. round 8：QSA slot绑定修复后长prompt不再崩溃，但merged吞吐仍慢
- 同修复后配置重试强制merged c8/1m vision+dflash2长prompt（180s上限）：
  `merged=45`、`errors=0`（无illegal/HTTP错误），但只完成4/8（TTFT 2m4s~2m13s，engine-wall约1m）。
- 日志throughput不显示prefill tok/s（每次短512-column pass的进度在5s窗口未形成吞吐），说明
  merged长prompt目前非常慢；但长prompt非法访存问题在两次运行（merged=27/45）中均未复现，修复有效。
- 下一步：需在较快GPU窗口复测并优化merged prefill（当前512-column row cap导致大量passes，QSA
  host-tier path开销大）；若无法优于单lane active4/SI4发布配置，可不启用该merged路径。
  目标保持active，release未重新打包。

## 148. round 10：QSA slot绑定修复只是延迟/降低崩溃频率，并未消除
- 重新在较后窗口重跑强制merged长prompt（c8/1m vision+dflash2）：
  `merged=15, done=0, errors=1, wall60.8s`；错误出现在
  `src/ops/linear/q8/q8_mma_launch.cuh:31 CUDA_CHECK(cudaGetLastError()) failed cudaErrorIllegalAddress`。
- 之前merged27/45两跑没有报错只是未触发/未到出错时点；该修复不能算根治。仍需按异步错误
  定位最先出错kernel并修复；当前 merged长prompt仍不可用，release不更新，目标active。

## 149. 重设计：临时特征预算纳入workspace plan，merged改width1024/batch2/full2048 columns
- WorkspacePlan新增 `dflash_prefill_features`，在vision handoff规划前把
  `feature_width(10240)*prefill_chunk(2048)*2 +64KiB` 计入general_capacity（约42MiB），
  使work arena足以容纳临时batch tap plane；vision handoff随后移。
- prefill.cpp masked-draft row cap 512→1024，column_budget=prefill_chunk(2048)，因此merged
  pass由 rows=2,width=512 提升为 **rows=2,width=1024,columns=2048**（pass数减半）。
- 复测（强制merged c8/1m vision+dflash2长prompt，120s）：merged=10 done=2 errors=0（改前
  同窗口merged=4 done=0）；仍远慢于单lane对照（同窗口无vision基线8/8在55.6s完成）。
  说明拓宽后仍存在merged路径严重变慢（host QSA batch path或512→1024不是唯一瓶颈）。下一步需
  对merged pass做逐阶段计时，判断慢在QSA attention/host-tier还是其他layer；目标active。

## 150. 逐pass计时：width1024 merged pass wall 9-15秒，确认主瓶颈不在矩形大小
- `NINFER_PREFILL_BATCH_TIMING=1` 在 prefill_batch_pass 前后测墙钟，样例（强制merged c8/1m vision+dflash2长prompt）：
  rows=2 width=1024 columns=2048 wall_ms=9313.8 / 10261.7 / 15072.2；35s内merged=6 errors=0。
- 同样2048 tokens单lane约1.8s量级，merged pass慢5-8倍；需对照NO_CAPTURE测sink开销与QSA batch层开销。

## 151. NO_CAPTURE对照计时：merged pass慢与DFlash sink无关
- `NINFER_DFLASH_BATCH_NO_CAPTURE=1` + `NINFER_PREFILL_BATCH_TIMING=1` 强制merged长prompt 35s采样：
  rows=2 width=1024 columns=2048 wall_ms=9354.9 / 10367.2，merged=4 errors=0。
- 开启sink时同形状 pass wall_ms=9.3-15s；关闭sink几乎不变（9.35/10.37s）。说明DFlash capture/consume
  不是慢源；慢在 generic merged prefill（QSA/常规层batch路径）本身，与之前illegal access同属
  generic merged + streamed QSA前置问题。当前merged路径不可用，目标active。

## 152. 同等慢窗口基线：单lane vision+dflash也极慢，merged每token并不更慢
- 同窗口单lane基线（不强制merge、NINFER_STAGE_TIMING=1、c8/1m vision+dflash2、单请求8k prompt）：
  wall=51s，1/1完成；columns=2048层计时也有mixer attn 185ms/layer、ffn 606ms/layer等尖峰。
- 紧接其后的同窗口强制merged逐pass计时：rows=2 width=1024 columns=2048 wall_ms=4600.4/8222.5/14841.9。
  单lane8k约需4个2048-chunk，51s/4≈12.7s per2048 tokens；merged每pass处理2048 tokens约9-10s，
  **每token并不比单lane慢，甚至略快**。此前将merged与无vision无spec快窗口的55s控制直接比较不成立；
  当前慢主要来自GPU/vision+dflash慢窗口而非merged本身。下一步需同窗口A/B：默认单lane vs强制merged
  各一波，确认merged实际收益后再决定默认。

## 153. 根因定位：混合进度 merged row 的 QSA indexer visible 过小 -> 越界；修复后 8-lane 长 prompt 不再非法访存

- 复现（2026-12-17，无 vision，`--spec dflash2 --draft-tokens 12 --no-cuda-graph`，强制 merged
  `NINFER_PREFILL_BATCH_EXEC=1 NINFER_PREFILL_ADMIT_FIRST=1`，8 lanes，prompt 3.5–3.7k）：
  前两个 lane 的 4 个 merged pass 完成后 req#1/#2 done；紧接着第二对 lane 跑 3 个 pass 后
  `cudaErrorIllegalAddress`（`grouped_swiglu.cu:266`；加 `CUDA_LAUNCH_BLOCKING=1` 后报在
  `qsa/indexer_launch.cu:150 launch_indexer_streamed`，即 streamed QSA indexer）。
  `NINFER_DFLASH_BATCH_NO_CAPTURE=1`（capture/consume 都不做）同样在第二对 lane 崩，说明
  **不是** DFlash sink/consume，是 generic merged prefill。4-lane 同配置 4/4 正常；
  8-lane 才会在前一对 lane 结束、lane 被新请求复用后合并「fresh row + 继续中的 row」。
- 首个坏 pass 的形态（`NINFER_QSA_HOST_TIER_STATS=1` + `NINFER_DFLASH2_PACK_CONTEXT_PROBE=1`）：
  一个 mixed pass 是 seq0(new, base 0) + seq2(continue, base 2048)，`vis=3072`，该 pass 自己
  成功；下一个 pass `w=1024 b=2 vis=2048` 在 layer 0 的 indexer 崩溃。按 positions：
  row A base=1024 live=1024（最后一列 2047 -> 2048）；row B base=3072 live=559（tail，
  width=1024 的 padding 列 positions=0）。`text.cpp` 的 `pass_visible` 取每行**最后一列**
  （`positions[row*width + width - 1]`）加一：row B 只贡献 1，pass_visible=2048。
  QSA indexer 的 `max_visible_tokens=pass_visible` -> columns=512 blocks；但 row B 的 query
  在 positions 3072..3630，需要 908 blocks -> `indexer_score` 的
  `scores[slot * columns + g]` 写越界 -> 异步 illegal address（由下一个 kernel 的 CHECK 报出）。
- 修复（`text.cpp` `TextContext::prefill_batch`）：`pass_visible` 改为按每行
  `valid_columns` 读最后一列有效 position：
  `last = positions[row*width + min(live,width) - 1]`。tail 行现在给出 3631 而不是 1，
  indexer 按 3631 visible 分配（960 columns），不再越界；QSA host-tier prepare 的
  `visible_blocks` 也随之变正确（此前 tail pass 的 vis=1 只 pin 1 block/row，却因
  `pass_visible < width` 回退到 1M capacity 的 indexer，是同一处的隐性错配）。
- 验证（修复后同配置）：
  - 无 vision 8 lanes 长 prompt 强制 merged：**8/8**，wall 19.4s 与 5.3s（两个窗口两次）；
    修复前同一运行 3.3s 时 2/8 后 `cudaErrorIllegalAddress`。
  - 有 vision 8 lanes 同配置：**8/8** 两次，wall 110.8s（慢窗口）与 53.2s（较快窗口，
    各 lane 15.3–53.2s），均全完成、无 CUDA 错误。
  - `NINFER_QSA_HOST_TIER_STATS` 抽样：tail pass 的 vis 从 1 变为真实 prompt 长度
    （3609/3617/3631/3633/3667/3693）；不再出现 vis=1 的 1024-wide merged pass。
  - `max_tokens=1` 的混合 pass 复现配置（无 vision，8 lanes，chars12000，强制 merged）：
    修复后 100s 慢窗口运行 **5/8 完成**（另 3 个 timeout，非 CUDA 错误），期间 12 个 merged
    pass、26 条 pack-ctx，反复出现「继续中的 row + 新请求 fresh row」混合（seq0@2048 + seq1@0、
    seq0 tail537 + seq1@1024、seq1@2048 + seq2@0、seq1 tail527 + seq2@1024），mixed pass
    之后请求继续完成（57.2s/75.9s/95.9s）；修复前同配置在第 3 个 mixed pass 处崩溃。
    该运行属慢窗口，不作性能数据，只作 mixed-pass 不再越界的证据。
  - `ninfer.exe` 已一起重链；短 prompt（"The capital of France is"、fp8、max_context 2048）
    greedy 24 token 正常输出 ids（`760 1156 682 …`）。这不是 canonical 400-char gate prompt，
    未当作 24-id/PPL 门禁结果。
  - 结构门禁（修复后二进制，CLI 均重链）：
    - q4native 24-id gate：prompt = 当前 audit 文档首 400 字符（归一化空白；prompt tokens=281，
      fp8 KV，max_context 1024，greedy，`--print-token-ids`）→
      `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`，
      与 12-15 记录 `.temp/p48/s3987_q4_24id.log` **逐位一致**（注意：release notes 里的旧
      `760 1156 369 …` 属于更早的 400 字符 prompt，当前文档首段已变，不能直接用）。
    - q4native PPL gate（`.temp/p48/ppl_text.txt`，context 512 / stride 256，fp8 KV）：
      `overall 1441 0.161607 1.175399`，与 12-15 记录 `.temp/p48/s3988_q4_ppl.log` **一致**。
    - 这两项门禁是 max_context=1024 / fp8 KV，QSA streamed 关闭，覆盖的是普通路径的数值
      基线（也确认了本次 text.cpp 改动没有影响它们）；merged/streamed 路径的门禁尚需另立基线。
  - 同窗口 A/B（默认 vs 强制 merged，vision，8 lanes 长 prompt）：默认臂一次进入慢窗口
    （120s 0/8 完成，只有 pack-ctx 记录），未得到可比较的时延，性能结论仍待快窗口复测。
    无 vision 的默认臂同样慢窗口（120s 2/8），但其 pack-ctx 分布为 1024x10 + 510/559x1 →
    默认策略本身也在自动 merged，并不是可用的「单 lane 对照」；要量合并收益需显式关
    merge 的对照（目前没有 pin OFF 的 env；`NINFER_PREFILL_BATCH_EXEC` 只 pin ON）。
- 诊断代码保留（默认关）：`NINFER_DFLASH2_FEATURE_HASH`（整段 FNV）、
  `NINFER_DFLASH2_FEATURE_HASH_TOKENS=1`（按 token FNV，position 从 device positions 读回）、
  `NINFER_DFLASH2_PACK_CONTEXT_PROBE`（PackDrafter::context 的 seq/n/pos0/prev/begin/epoch）。
  per-token hash 对照：第一段 1024（同形状）bitwise 相同；形状不同（batch1 width1249 vs
  batch2 width1024）从 position 10 起就有差异 -> 说明 hash 只适合同形状对照，不能把不同
  分段/宽度的差异当 bug。运行脚本 `.temp/qsa_stream/run_wave.py`（gitignored）。

## 154. 慢窗口复核（2026-12-17）：不是「小数据缺专用内核」，是 streamed sparse GQA 的同工作量 10–100× 退化

- 假设核实（NINFER_STAGE_TIMING + NINFER_QSA_OP_TIMING + NINFER_QSA_TIER_TIMING，同 run 内对照）：
  - 慢窗口期间**小 pass 正常**：22-token prefill、1-token 与 13-token decode 的 `[layer]`
    0.19–0.51 ms/layer（mixer attn 0.06–0.44 ms），与快窗口同量级；不是小数据缺专用内核。
  - 慢的是 2048-column merged prefill 的 mixer attn：同 run `[qsa-t]` 的 `gqa` 从快窗的
    1–5 ms 跳到 24–313 ms（逐层不同；同一个 vis=3072 pass 内 layer3=2.87 ms 而
    layer5=159.69 ms），而 `prep`/`idx` 只有 ~0.4–1.5 ms。
  - `[qsa-tier-t]`：resolve+upload 仅 1.4–1.7 ms，慢的是随后的 sparse GQA kernel
    （gqa=24–314 ms）→ 不是 host-tier pager/upload。
  - `[qsa-sel]`：慢层与快层 counts_sum 完全相同（visible=3072：2048 queries、
    counts_sum=655104、max=512、full=0），plan 也相同 → 不是选中了更多 block。
  - 新增 `NINFER_QSA_FALLBACK_PROBE`（本次加入；streamed sparse_gqa 的 `slot < 0` host UVA
    fallback 分支 atomicAdd 计数，每个 launch 后打印 `[qsa-fallback] ... slot_misses=N`）：
    慢窗口 gqa=66–91 ms 时 **slot_misses=0** → 不是 slot<0 host fallback（该路径按设计很慢）。
  - GPU 状态：慢窗 util 99–100%，SM clock 2865–2880 MHz（与快窗同），mem clock 10251 MHz，
    温度 34–44℃，功耗 **101–134 W**；快窗油耗 266–303 W。Windows GPU Engine 计数显示
    ninfer-serve 自身占 94–96%，并非别的进程抢占（GameViewerServer 常驻 21–37%，idle 也
    21–24%）。
  - 降低设备占用试验：无 vision 下 `NINFER_QSA_STREAM_SLOTS=4096`（n_slots 8192→4096）
    4 次尝试全部仍落在慢窗（18 s ready 超时），未见改善。
- 结论：不是 kernel-shape / 小数据专用内核缺失；是同一个 sparse GQA 内核在相同数据、相同
  plan 下于某些 GPU/驱动状态下变慢 10–100×（SM 看似忙但功耗只有正常 1/3，像在等内存）。
  与此前 audit §182.7 的「间歇退化窗」是同一现象；本次把它定位到 streamed sparse GQA
  kernel 本体，并排除了 host-fallback 与选块量两个可修方向。
- 仍未找到确定性触发/恢复方法（同一配置快慢窗随机出现，甚至同一 pass 逐层快慢交替）；
  慢窗问题**未解决**。性能实验须用 `[qsa-tier-t]` 的 gqa（快窗 <~10 ms）作窗口可用判据并重试。
- 诊断代码（默认关）：`NINFER_QSA_FALLBACK_PROBE`；改动 sparse_gqa_arguments.cuh、
  sparse_gqa_launch.cu、sparse_gqa_tile.cuh、sparse_gqa_simt.cuh。

## 155. 慢窗口与显存余量强相关（同日追加）：512k/262k 8/8 快，1M free_after=0 仍频繁慢

- 外部剖析工具：本机有 ncu 2026.4.0、nsys 2026.5.2、wpr/xperf + GPUView；但 ncu/nsys 都需要
  额外显存，本 1M 配置启动后 free_after=0 装不下 —— ncu 报
  `Insufficient free memory for SW counter` / `Allocation failed!`，nsys 下 warmup
  直接 `cudaMalloc failed: insufficient Device memory`（layer1 prefill columns=2048）。
  （ncu 失败时在 %TEMP% 留下一个 22.4GB 临时文件，已删除，C 盘恢复到 57.6GB。）
- 同一 8-lane / chars12000 / no-vision / forced-merged 负载，只改 `--max-context`：
  | max_context | streamed_device_mib | free_after_mib | 结果 |
  |---|---|---|---|
  | 262144 | 375.9 | 646.2 | 4/4 快（wall 4.9–6.8s，max gqa 5.3–5.5ms）|
  | 524288 | 580.9 | 346.8 | 8/8 快（wall 4.9–5.1s，max gqa 4.4–14.6ms）|
  | 1048576 | 990.9 | 0.0 | 多次尝试多数慢（ready 超时 / wave 超时 / gqa 数百 ms）|
- 1M 下试图人为腾空间，均未变快：
  - `NINFER_QSA_STREAM_SLOTS=4096`（8192→4096）：4/4 仍慢；
  - `--max-concurrency 4`：streamed_device 1093.8、free 0.0 → 3/3 慢；
  - slots=2048 + `NINFER_STATE_IMAGE_DEVICE_SLOTS=2`：862.7MiB、free 58.9 → 4 次仍慢
    （含 maxgqa 329ms）；
  - `NINFER_QSA_INDEX_COARSE=0`：leaf-host 依赖 coarse，leaf index 回到 device →
    streamed_device 2970.9MiB → 4/4 慢。
- 结论：慢窗口与「启动后可用显存余量」强相关（free≥~347MiB 的 512k/262k 全快；
  free 0–59MiB 的 1M 全慢）。尚不能证明因果（也可能是 n_blocks / 索引数组大小相关）。
  下一步：在 512k 下用另一 CUDA 程序先占 ~300MB 显存做因果测试；或在 1M 下找到真正能腾
  ≥300MiB 且不改语义的配置改动。

## 156. 因果测试：512k 下外部占 300MiB 显存 → 立刻慢窗；释放后恢复快窗

- 工具：自写 `hold_vram.exe`（源码 `.temp/qsa_stream/hold_vram.cu`，gitignored）在启动前
  cudaMalloc 300 MiB 并持有 40s。
- 512k 基线（无 holder）：free_after 346.8–349.2 MiB，9/9 快（最后 control：8/8，4.85s，
  maxgqa 5.76ms）。
- 512k + holder 300MiB（`causal1`）：streamed_device 同为 580.9，但 **free_after 0.0** →
  wave 25s **0/8** 完成，maxgqa **400.73 ms**（慢窗）。holder 释放后同一配置恢复 8/8、4.85s。
- 这是**因果证据**：慢窗口由 device 显存余量不足触发（不是 context/n_blocks 本身）：
  1M 的 free_after=0 长期处于该状态；256k/512k 有 ≥347MiB 余量时快。
- 真正修复方向：让 1M 配置启动时保留 ≥~350MiB 显存余量，或找可释放 ≥300MiB 的分配。
  已试 slots4096（free 0）、slots2048+SI2（free 58.9，仍慢）不够；COARSE=0 让 leaf index
  回 device（+2.6GB）不可行。

## 157. 慢窗口修复（1M）：coarse index 660MiB 迁 mapped pinned host（+vision 下 SI=2）→ free_after 386–458MiB，恢复快窗

- 根因（§155/§156）：慢窗由 device 显存余量不足触发；1M 配置启动后 free_after=0.0，长期处于
  慢窗；512k/262k（free 347/646）快；512k 外部占 300MiB（free→0）立刻慢、释放即恢复。
- 修复手段：`NINFER_QSA_INDEX_COARSE_HOST=1`（本轮新增，默认关）把 QSA streamed 的 coarse
  superblock index plane（1M Q8：10 层共 ~660MiB device）改为 cudaHostAllocMapped 的 host
  内存；destructor 对应 cudaFreeHost；启动打印 `[qsa-stream] coarse_index_host=1`。改动只在
  qsa_stream_runtime.cpp/.h。
- 实测：
  | 配置（1M, 8-lane, chars12000, forced merged）| free_after | 结果 |
  |---|---|---|
  | no-vision + COARSE_HOST | 457.9 MiB | **8/8 次** 全 8/8 完成（wall 4.87–5.04s，max gqa 4.4–15.8ms）|
  | vision + COARSE_HOST | 252.5 MiB | 2 次快（16.1 / 11.15s）+ 1 次慢（6/8 in 60s，max gqa 226.9ms）|
  | vision + COARSE_HOST + `NINFER_STATE_IMAGE_DEVICE_SLOTS=2` | 386.5 MiB | **6/6 次** 全 8/8（wall 4.83–4.93s，max gqa 5.36–10.79ms）|
  - 对比：无 COARSE_HOST 的 1M 基线 free_after=0.0，本轮多次尝试多数慢（ready 超时 / gqa 数百 ms）。
  - decode 速度与基线同量级（约 47–77 tok/s，同波动）。
- 上一轮把 `kMinDwmHeadroom` 512→896 MiB 的实验无效果（free_after 仍 0.0，只改变 budget 显示
  3.68→3.30 GiB），已 revert，不在本提交。
- 状态：这是经实测的 1M 缓解/修复配置；**默认仍是 opt-in env**，未在 auto profile 默认启用，
  24-id/PPL 门禁也未在该配置下重跑（非流式门禁不受影响）。

## 158. 把慢窗口修复设为 1M auto profile 默认（2026-12-17）：COARSE_HOST + vision 1M SI=1；默认无 env 复验 + 门禁重跑

- `model_instance.cpp` 的 streamed QSA auto profile：
  - `max_context > 262144` 且 Q8（非 Q4/FP8）→ 默认 `NINFER_QSA_INDEX_COARSE_HOST=1`；
  - vision 且 c>=8：1M 下 `NINFER_STATE_IMAGE_DEVICE_SLOTS` 由 4 改为 1（262k 及以下保持 4）；
  - 显式 env 仍优先。
- 默认（不设修复 env）复验，1M、8-lane、chars12000、forced merged：
  - 无 vision：def1m_1..3 **3/3 8/8**，wall 4.84–4.89s；
  - 有 vision（SI=1 默认后）：defv2_1..4 **4/4 8/8**，wall 4.84–4.88s，maxgqa 4.66–8.15ms。
  - 之前 SI=2 时：defv_1..3 的 TTFT 9.1 / 1.1 / 10.0s，defvt_1..4 中 1 次 maxgqa 87.65ms →
    free 386MiB 仍临界；SI=1 时 free_after 446.6MiB，4/4 快（显式 SI=1 的 vsi1 也 4/4 快）。
- 重链 ninfer.exe / ninfer-perplexity.exe 并重跑门禁：
  - 24-id：`760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18` 与基线一致；
  - PPL：overall 1441 0.161607 1.175399 一致（非流式、max_context 1024/fp8，不受默认影响）。

## 159. R 盘发布包 `R:\infer-a3b-release-20261217`（2026-12-17）

- 用 `tools\release\package_qwen4_a3b.ps1 -Root R:\infer-a3b-release-20261217 -WithChecksums`
  从当前 build-win 生成；程序 ninfer.exe（453205504B，15:51）、ninfer-serve.exe（454909952B，15:50）、
  ninfer_bench.exe（452562432B，15:55）；13 个运行时 DLL；console；docs（含 2026-12-17 版
  release notes）。另写 `SHA256SUMS.txt`（25 个文件）。manifest 已同步到
  `docs/maintainer/qwen4-a3b-release-manifest.json`。旧 `R:\infer-release` 未动，留作回滚。
- 直接从 R 目录冒烟（不是 build-win）：
  - `R:\...\ninfer.exe` 24-id 门禁：`760 1156 682 8194 1092 7701 310 381 449 23513 4108 593
    3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`，与基线逐位一致；
  - `R:\...\ninfer-serve.exe`：vision 8-lane chars12000 forced merged **3/3 次 8/8**（wall
    6.76 / 4.83 / 4.89s，maxgqa 4.63–4.82ms；free_after 240.7 / 471.4 / 399.1MiB —— 随系统
    状态波动但仍全快）；no-vision 默认（不 forced merge）8/8 4.85s（free_after 442.3MiB）。
    日志确认 coarse_index_host=1、state_images=74891264（SI=1）；
  - `ninfer_bench.exe --help` 正常。

## 160. Console 262k/c4/vision 配置也落入零余量慢窗；默认 slots 上限放宽到 c>=4

- 2026-12-17 16:05 console 实际启动：`R:\infer-a3b-release-20261217\ninfer-serve.exe ... --max-context 262144
  --max-concurrency 4 --prefill-chunk 1024 --kv-dtype rk4v4 --spec dflash2 --draft-tokens 12
  --vision --no-cuda-graph`。启动日志：`blocks_per_row=65536 n_blocks=262144 n_slots=32768
  slots_total_mib=680.0`、`state_images=299565056`、`streamed_device_mib=786.2 free_after_mib=0.0`
  → 慢窗：prefill 409.4 tok/s，`[hang] no scheduling pass for 20.5 s`，GPU 99% / 102–104W / 2880MHz。
  req#4 prompt 100,396 tokens → TTFT 1m22.8s、total 7m25.2s、output 0、HTTP 499；req#3 708 tokens
  TTFT 3.6s（prefill 194.6 tok/s）；重启后 16:18 再启动仍是 n_slots=32768、free_after=137.2，同样慢。
- 原因：上一轮默认只给 `max_concurrency >= 8` 设了 `NINFER_QSA_STREAM_SLOTS` 上限；c4 时用运行期默认
  `min(n_blocks,32768)=32768`（262k 下 680MiB）。且 `COARSE_HOST`/SI=1 默认只在 1M 或 c>=8 场景生效。
- 修复：model_instance.cpp 里把该 slots 上限默认放宽到 `max_concurrency >= 4`（vision 4096 /
  非 vision 8192；c1/c2 维持原默认）。重建 build-win 全部程序。实测（console 同参数）：
  `n_slots=4096`、`streamed_device_mib=188.0`、`free_after_mib=532.7–613.9`；4-lane chars12000
  wave 4/4 完成，wall 2.37–2.40s，max gqa 4.69–5.41ms；单条 95,594-token prompt 的 TTFT 67.0s
  （prefill 1.43k tok/s，decode 94.8 tok/s；其中 maxgqa~124.7ms，长上下文 attention 自身仍重）。
- 重建后门禁：24-id 与基线逐位一致，PPL 1.175399 一致。已重打包进 R:\infer-a3b-release-20261217
  （ninfer-serve.exe 16:15、ninfer.exe/bench/perplexity 16:26）并重生成 SHA256SUMS。

## 161. c4..7 slots=4096 在 100k 上下文 decode verify 溢出 → 改为 8192

- 16:26 默认把 c4 vision 的 slots 降到 4096 后，prefill 已恢复快（95k prompt TTFT 55–67s），
  但 16:34:48 在长 decode 阶段报：`NInfer worker failed: text/layers/23 verify columns=13:
  QSA demand resolver overflow even at a 64-query group` → req#5 HTTP 500（此前 16:32:15 req#3 已被
  HTTP 499 取消，16:32:16 的新消息 req#5 含 164 条消息/100,641 token，已包含新消息）。
- 原因：verify 13 个 query 每个最多选 512 block，并集可达 6656 > 4096；子组循环到 64 query（实际 13）仍溢出。
- 修复：c4..7 默认 `NINFER_QSA_STREAM_SLOTS=8192`（c>=8 vision 仍 4096，c>=8 non-vision 8192）。
  实测 262k/c4/vision：n_slots=8192，streamed_device=273.4MiB，free_after=544.4MiB；
  单条 95,594-token prompt + 64/1024 token decode 均完成（TTFT 54.7–58.4s，1024-token 运行
  total 63.76s），无溢出；4-lane 3.6k wave 4/4 wall 2.4s。
- 门禁重跑：24-id 逐位一致，PPL 1.175399 一致。重打包 R:\infer-a3b-release-20261217（16:37+），
  重新生成 SHA256SUMS，并再次通过 console API 重启。

## 162. Qwen4 模板 reasoning close 无换行：grammar 的 exact framing 不匹配 → tools+thinking 时 `</think>` 不切通道、tool_call 重复 (2026-12-17)

- 依据 Strata 上游 latest（origin/main `4f07a6b18`, 2026-12-16）`terminal/serve/qwen4_dialect.py`：
  - Qwen4-35B-A3B 是专用模板：Thinking ON 的生成 prompt 以 `<think>` 结束（**无换行**），关闭为
    `<think></think>`；历史 assistant 轮是 `<think>REASONING</think>CONTENT`，**都没有换行**；
    `reasoning_effort` 只接受 `xhigh/high/low/off`（`medium` 在 upstream 映射为 `high`；raw 进模板会报错）。
    模板识别 = `is_qwen4_template(source)` 的两个签名 `Reasoning effort is set to` 与
    `<function={function-name}>`（27B/Qwen3.8 用 `\n</think>\n\n` canonical，必须分开处理）。
    上游 serve 没有 grammar decoder（`terminal/serve/structured.py`），没有这个冲突；本地 ninfer 的
    XGrammar 路径多出一个假设。
- 本地 bug：`output_session.cpp` 的 `exact_reasoning_framing = grammar != nullptr` 让**所有**带 grammar 的
  请求都只认 `kCanonicalReasoningCloseSerialization = "\n</think>\n\n"`；Qwen4 自然输出
  `</think><tool_call>`（无换行）时永远不切出 reasoning，`content=0`、`tool_calls=0`，DSH 收不到可执行调用。
  `tool_constraints` 默认 `Basic`（`include/ninfer/types.h:471`），所以带 tools 的请求必然 grammar。
- 现场（session-71cf…，turn 37）：`model/selection` 16:05:52 为 high（16:05:41 medium 被模板 400 拒：
  supported `xhigh, high, low, off`；request/header seq 2220 config reasoningEffort=high）；没有 thinking budget。
  `assistant/message` 只有一个 reasoning block（46,186 字符 / 22,459 tokens）：`...build log.</think><tool_call>`
  后 22 个 `<tool_call>`（反复 ptxas sm_75 探针）直到用户 abort；该 turn 没有 tool/call 事件。
- 小复现（同一 live 配置，max_tokens 128）：
  - tools + high：content 0 / reasoning 483 / tool_calls 0，`get_weather` 重复 8 次；tools+low 同；
  - 无 tools + high：reasoning 382 + content 170（正常切通道）；
  - tools + off/none：模板 400。→ 触发条件是 **tools(grammar) + thinking**，不是模型复读/不是 DFlash2。
- 修复（qwen4 专属）：
  - `CompiledChatTemplate::resolve` 用 upstream 两个签名检测 Qwen4，存 `qwen4_plain_think_close()`；
  - `Frontend::make_output_session` 对 Qwen4 把 tool grammar 的 close 传 `kThinkClose`（不是 canonical），
    并通过 `exact_reasoning_framing=false` 传给 OutputSession；other models 保持 canonical 不变；
  - `OutputSession` ctor 加 bool 参数，`state/semantic.exact_reasoning_framing = grammar != nullptr && flag`。
- 验证（重建 build-win 后，同一 get_weather 用例）：
  - tools+high：reasoning 5 delta/25 字符（`I'll just call that tool.`），`tool_calls` 5 delta，
    finish_reason=tool_calls，content 0 → 正确；
  - tools+low 同样正确；no-tools+high 仍 content 51/reasoning 510 正常；
  - gate：24-id 逐位一致，PPL `overall 1441 0.161607 1.175399` 一致。
  - 另：修后重跑 100k 合成 prompt 时，prefill 又落入已知慢窗（409 tok/s、100W），已中止；
    慢窗是独立未解决问题，不用于本修复的验收。

## 163. 慢窗真正杠杆：vision 262k/c4 的 Device StateImages 4→1（重启后 A/B，2026-12-17 23:10）

- 22:44:34 重启后（uptime 25min）同配置仍慢：`rb_vision1`（vision、262k、c4、chunk1024、
  slots8192、SI4）60s timeout，`free_after=937.3`，gqa max 472.1ms/avg 119.9，从 pass6 起就 190–220ms；
  `rb_vision2`（同 SI4）60s timeout，free=746.8，gqa max 207/avg109。→ 重启/驱动状态不是原因。
- 重启后 A/B（同一 95,594 token prompt、同参数，只换 SI=STATE_IMAGE_DEVICE_SLOTS）：
  - `rb_vision_head2`（SI1 + coarse host）：37.22s 完成，free=1048.3，gqa max 94.15/avg27.8
  - `rb_si1_only`（**只 SI1**，coarse 仍 device）：35.53s 完成，free=967.9，gqa max70.9/avg26.1
  - `rb_coarse_only`（**只 coarse host**，SI4）：60s timeout，gqa max193/avg50.1
  - `rb_vision_head`（SI1+coarse）：38.76s 完成，free=1020.8，gqa max67.9/avg26.6
  → **StateImages 1 是有效项，coarse host 单独不解决**。之前 pre-reboot 同样：SI4 vision 慢
  （probe_vision1 60s timeout，probe_vision2 60s timeout），SI1+coarse 快（probe_vision_head 48.77s）。
  SI4 vision 共 5/5 慢；SI1 共 4/4 快（另 built default 2/2 快）。
- 快速结果与数据无关再次对齐：之前 probe_vision_head（SI1）vs probe_vision2（SI4）在同一 pass27
  gqa 58.7 vs 680.7ms，counts/ slot_misses 逐 pass 完全相同（slot_misses 594438/621110/…）；
  现在仅改 SI 就从 60s timeout 变 35.5s 完成。→ 根因在 **Device StateImage 分配数量如何改变
  GPU 执行/内存状态**（具体 microarch 机理未测到），不是 selection/fallback/显存余量/时钟。
- 修改 `model_instance.cpp` qsa auto profile：vision && max_concurrency>=4 && max_context>=262144
  → `NINFER_STATE_IMAGE_DEVICE_SLOTS=1`（之前是 c>=8 且仅 >262144 才 1；262k c4 用默认 4）。
  其它（<262k、无vision）保持 4。
- 重建后的默认验证：`default_si1`（不带 SI env，仅 diagnostics env） → state_images=74891264
  （SI1 生效）、35.17s 完成、free=965.3、gqa max63.6/avg25.9；`default_si1_2` 35.55s。
  门禁：24-id 逐位一致；PPL overall 1441 0.161607 1.175399 一致。

### 163.1 Console reboot 后没有带 --vision，SI1 默认需不依赖 vision（2026-12-17 23:43）

- 用户重启 console 后实际 argv **无 --vision**（vision false），因此 163 中要求 enable_vision 的 SI1
  默认没有生效：`state_images=299565056`（4），free_after=1156.4，n_slots=8192。
- 该 no-vision console 下 100,875 token 请求（62 tools, max_new 2048）TTFT 75.1s / prefill 1.36k tok/s，
  中间有 409 tok/s 窗口 → 仍是慢态。
- 另做 no-vision 95,594 探针：SI4 **50.52s** 完成（free 991.3），SI1 **49.08s** 完成（free 1195.2，
  gqa max108/avg42）→ SI1 对 no-vision 至少无害，慢窗存在时 SI1 更安全。
- 修改 `model_instance.cpp`：SI1 默认条件去掉 `enable_vision`，改为
  `max_concurrency >= 4 && max_context >= 262144`（其它 <262k 及无 vision c8 仍按原逻辑）。
  重新跑 24-id / PPL 门禁不变。

## 164. 08:09 console 失败：resolver 64-query 下限 → 单 query 分组（2026-12-18 08:09）

- 07:29–08:09 console 会话中 req#22 在 `text/layers/19 prefill columns=1947` 报
  `QSA demand resolver overflow even at a 64-query group` → HTTP 500（3.3s 即失败，不是慢窗超时）。
- 直接原因：`qsa_layer.cpp` 的 demand-paging overflow 重试从 group=256 起，但 `len<=64` 就直接 throw。
  8192 slots 在 133,938-token 上下文的一次 prefill 里，64→1 的单 query union 才 ≤ selection_blocks+1；
  现在 `len==1` 才 throw，group 继续 max(1,len/2) 折半（代码改动 qsa_layer.cpp 约 709–727）。
  这同时覆盖 decode verify 宽度<64（旧 4096-slot 100k decode 溢出同类问题）。
- 验证：`NINFER_QSA_STREAM_SLOTS=1024` + 23,825-token prompt 走 overflow 路径，11.2s 正常
  `output limit` 完成（旧代码在 64 就 throw）；24-id / PPL 门禁不变。
- 慢窗：monitor2_gpu.csv 中 07:32–07:33:52、07:38:40–07:40:59、07:42:09–07:43:20、
  07:45:03–07:46:39、07:47:54–07:48:27 等多次 GPU~100% / 功耗110–135W / 409 tok/s 的窗；
  08:09 失败前 req#21 是 checkpoint 100% 命中 348ms 快请求，失败不是慢窗。慢窗根因依旧未定。
- 新的排除：fresh server + 同 config 的 95,594 prompt 用 max_tokens=32768 是快 prefill
  (3.28k→2.86k→2.05k→1.64k tok/s, 55s) → 不是 max_tokens/输出预算；slots=32768 对真实
  100,875-token tools prompt TTFT 7m26s、226 tok/s（更慢，free 425）→ 不是 slots 小。

## 165. 2026-12-31 C8+1M host tier 审计：三级账、dirty 回写修复、backing 路径/清理

结论：C8+1M auto 默认确实走 streamed host tier（`host_tiered=1`）；QSA KV 是
device slots ~331 MiB / pinned window 680+80 MiB / backing 42.5 GiB temp-file mmap 三级，
“大部分内存”由 OS page cache 提供。本轮只修了 direct prepare 的 dirty 写回契约、backing
目录/空间校验/日志/残留警告与文档，未改 window/slot 策略，也未加显式 RAM cache。

### (1) auto profile 实际默认值（C8、max_context=1048576、controller auto、q4native artifact）

- `apply_controller_recipe_defaults`（model_instance.cpp）对 q4native 的 eligible 要求
  `max_context == 262144U`，所以 1M 场景**不套用**统一 recipe，不会带入 `LEAF_HOST=0` 或
  `KV_AUTO_LANE_TOKENS=262144`。
- `apply_qsa_streamed_profile_defaults` 随后 set_env_default：`NINFER_QSA_VISIBLE_TOKENS=
  1048576`、`NINFER_QSA_HOST_TIER=1`、`NINFER_QSA_INDEX_Q8=1`、`NINFER_QSA_INDEX_COARSE=1`、
  `NINFER_QSA_INDEX_LEAF_HOST=1`（C>=4）、`NINFER_QSA_INDEX_COARSE_HOST=1`（>262k）、
  `NINFER_QSA_STREAM_SLOTS=8192`（非 vision）；自动 KV 容量由 2026-12-31 的
  `NINFER_KV_AUTO_LANE_TOKENS=max` 覆盖每 lane max_context（不再是 operator env）。
- `qsa_streamed_enabled(auto, 1M)` 为真；`QsaStreamRuntime` 读 `NINFER_QSA_HOST_TIER` 为正，
  `host_tiered=1`；`qsa_host_tier_policy(auto)` 对 n_blocks=2,097,152 给
  `large_geometry_window_cap=32768`。

### (2) 三级账（10 层、block_bytes=2176、n_blocks=8*262144=2,097,152）

- **device**：每层 slots 8192*2176=17.0 MiB + page_table/seen_stamp 2*8 MiB + 小数组，10 层
  ~331 MiB。`[qsa-stream] streamed_device_mib` 仍按算术把 coarse 660 MiB 计入（~991 MiB），
  即使 `COARSE_HOST=1` 已把它移到 host；那是上界口径不是实际 device 占用。
- **pinned host**：window 32768*2176*10=680 MiB + mapped slot table 2,097,152*4*10=80 MiB
  （合计 760 MiB）；leaf-host 2.64 GiB + coarse-host 0.66 GiB 是额外 pinned index，不是 KV window。
  四项 pinned host 合计 **4060 MiB（~4.0 GiB）有界**；auto 不分配无界 RAM cache，也不做固定大
  malloc。专家 host arena（~19 GiB）、weights/expert/state-image 的 device 计划和系统/pagefile
  余量由各自预算保留；QSA 只拿这份有界 pinned 集，pinned 分配失败时构造器只会把 window 回退
  到 32768 或报分配错误，不会继续多吃 RAM。
- **backing**：2,097,152*2176*10=42.5 GiB；每层 >=512 MiB 触发 file mapping，10 个
  `%TEMP%\ninfer_qsa_tier_<pid>_<n>.bin`（`CREATE_ALWAYS` + `FILE_ATTRIBUTE_TEMPORARY` +
  `FILE_FLAG_DELETE_ON_CLOSE`）。“大部分内存”= OS page cache（standby/modified，可被内存管理器
  回收写回 SSD，**不是锁定 RAM、冷尾不占 commit**），不设显式 RAM buffer。
  历史依据：Round 23/24 全 pinned 43.5 GiB cudaHostAllocMapped 失败而 file backing 启动成功；
  Round 116 auto profile 300 波 2400 请求全过；30 GiB 级 pinned 挤掉 expert page cache 更慢。
  `NINFER_QSA_HOST_TIER_FILE=0` 仍可强制 malloc pageable（1M 会 commit 42.5 GiB，不推荐）。

### (3) dirty 契约缺口（已修）

`qsa_prepare_streamed` 通过 `stream_host_window + slot_table[block]` 写窗口；`release_slot`
只在 `slot_dirty_` 置位时回写 backing（clean 只读 victim 不回写是必要的带宽优化）。`qsa_layer`
direct 分支（pin 全 visible 前缀 + prepare）此前没有 mark 写入块：`window >= n_blocks` 时
永不驱逐所以不暴露；`window < n_blocks`（C8+1M auto：32768 blocks、8 active rows，direct 只到
4096 blocks=16384 tokens/lane）越过边界后第一次 demand prepare pin 新 target 块会驱逐
direct 阶段写过的前缀块，最新 token 字节丢失，后续 demand upload 读到旧/零 backing。
§153 的 17.9k/lane 8/8 与 §164 的 deep 证据都只测成功/吞吐，未做数值对照，因此未暴露。

修复：direct 分支在 prepare 前按 host `positions/valid/table_rows` 对每个写入的 `(row,p/4)`
调 `mark_dirty_global`；host mirrors 意外缺失时调 `mark_all_mapped_dirty()` 保守全标（一次
stderr 提示）。demand host-pin 分支原本已 mark target；metadata fallback 分支原本已 sync 后
`flush_block`；resize/drop 仍无条件 flush。改动改变跨边界后的数值行为，verifier 需在
16k tokens/lane 附近做逐 token/输出 SHA 对照（修复前会丢前缀块，修复后应与不驱逐参考一致）。
**captured replay**：qsa_layer host 代码在 graph replay 不执行，捕获的 prepare 内核写当前
token 块不会 mark；decode.cpp 每次 launch 前的 host pre-pin（`qsa_pin_host_leg` / `o1_graph`
分支，pin 循环之后）现在也按本步 active rows（含 loop pass rows）的
`(table_row, position/4)` 在每层 `mark_dirty_global`（伴随 hunk 已在同一 worktree 落地；
decode.cpp 不在本 task 写 scope）。eager 与 capture dry-run 由 qsa_layer 修复覆盖，replay 由
decode hunk 覆盖。
MTP/DFlash 的 captured verify replay 由 `pre_pin_qsa_verify()` 覆盖：新增
`first_positions`（MTP `base_frontiers` / DFlash `execution_frontiers`），pin 之后对
`[first,last]` 写入区间逐位置 `mark_dirty_global`，并包含 loop T>=2 的 pass rows
（`table_row + pass * max_concurrency`），在 graph launch 之前完成。

### (4) backing 目录/大小/清理

- 实测 NTFS `SetEndOfFile` 立即按全长分配（256 MiB 探针使 C: free 下降 256 MiB），所以
  C8+1M 启动即需 42.5 GiB + 2 GiB headroom 空闲（即使只发 4k prompt）；默认
  `GetTempPathW()` 通常在 C:。
- 新增 `NINFER_QSA_HOST_TIER_DIR`（UTF-8、必须已存在）；设置后所有层的文件写在该目录。
  构造时 `GetDiskFreeSpaceExW` 校验 `free >= 本层 bytes + 2 GiB`（`kBackingDiskHeadroomBytes`，
  预留磁盘余量，不把卷写满），不足抛错含目录/需求/2048 MiB headroom/可用 MiB；
  CreateFile/SetEndOfFile/CreateFileMapping/MapViewOfFile 失败带路径+Win32 error。
- 启动扫描同目录 `ninfer_qsa_tier_*.bin` 并**只 warn**（区分 live/stale PID，不删除他人文件）；
  正常退出/进程结束由 DELETE_ON_CLOSE 回收。Round 77 记录 kill 后进程完全退出前曾残留
  10 个/21.2 GiB，确认无 ninfer 进程后可手动 `Remove-Item "$env:TEMP\ninfer_qsa_tier_*.bin"`。
- 日志：`[qsa-tier] backing=file path=... bytes=... free_before=...`（首个 file tier）；
  `[qsa-stream] host_tier window_blocks=32768..32768 pinned_window_mib=680.0..680.0
  slot_table_mib=80.0 leaf_host_mib=2640.0 coarse_host_mib=660.0 pinned_host_total_mib=4060.0
  backing=file path=...`；Windows 上紧跟 `[qsa-stream] host_mem avail_phys_mib=...
  total_phys_mib=... qsa_pinned_host_mib=...`（可用物理内存 <1 GiB 时额外 warning），
  pinned 分配失败时 window 只会回退到 32768 或抛错，不会扩大 RAM 占用；仍保留 `[qsa-policy]`
  与 `layers=... host_tiered=1 ...`。

### (5) 验证/未完成

- 单测：`test_qsa_stream_host_tier.cpp` 新增 dirty victim 驱逐回写、clean victim 不回写、
  `mark_all_mapped_dirty` 全标回写、缺失 `NINFER_QSA_HOST_TIER_DIR` 报路径；构建 target
  `ninfer_qsa_stream_host_tier_test`（ctest 名 `qsa_stream_host_tier`），另跑
  `ninfer_qsa_eager_pin_test`（`qsa_eager_pin`）与既有 `qsa_kv_stream_host_upload`。
- 运行期验证点：启动日志 `host_tiered=1`、`[qsa-policy] ... large_cap=32768`、
  `[qsa-stream] host_tier ... backing=file path=...`、TEMP 下 10 个文件总 42.5 GiB；C8+1M
  4k 8/8；跨 direct→demand 边界（如 17-18k tokens/lane）的输出对照。
- 未做/仍开放：C8 x 1M **真实 1M-token prompt** 仍未跑（c1 927k 是已有证据；C8 只有 4k/8k
  级 soak 与 hard-min 启动）；1M C8 deep 的吞吐/长稳无结论；explicit full-window pinned
  （>10 GiB）仍不可行；1M C8 全 token 路径的正确性门禁待 verifier 实测。
  详细架构说明见 `qsa-1m-host-tier-architecture.md` 的 Round 2026-12-31 audit 段。
