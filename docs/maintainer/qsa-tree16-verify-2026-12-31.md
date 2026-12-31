# Tree-16 QSA tree-aware verify（indexed attention）— task-52 / task-55 / task-64 / task-66

- 日期：2026-12-31。基线 HEAD `542d10ced`（工作树干净；执行期间其他 agent 正在改
  `execution/tree16_state.h`/`tree16_verify.h`/`text.cpp`/`draft.cpp` 等 task-53/50/51 文件，本任务未碰它们）。
- 写范围：`src/models/qwen3_8_flash/execution/qsa_layer.cpp`、`src/ops/softmax_attention/qsa/**`、
  `tests/ops/softmax_attention/qsa/**`、`docs/maintainer`。未改 `text.cpp`/`text.h`/`draft.cpp`/
  `target_verification.cpp`/`execution_context.h`/`tree16_*.h`（dflash-tree task-53 所有），未改
  `model_instance`/`program`/`engine`。未跑 GPU/构建/未提交/未部署。
- 协调：已与 dflash-tree 对齐（task-53）：`Tree16AttentionBinding` 保持现状（rows{cache_positions,
  visible, valid_nodes, kv_k, kv_v}, batch, columns, kv_layer_stride_bytes），本轮**不**启用 QSA 的
  `IndexedAttention` gate（QSA 模型继续 chain 回退），也不要求 draft.cpp 接 QSA commit；`qsa_mix` 只在
  `tree16_attention_ != nullptr` 且 `Phase::Verify` 时进入守卫分支并抛 `std::logic_error`。链路径
  （binding == nullptr）逐位不变。

## task-55 更新（2026-12-31）：BF16 非 streamed paged 设备子集（dense-equivalent）

（历史状态：task-64 将非 streamed 子集扩展到 rk4v4 并修正 gather 的按行地址，见下一节。）

**状态**：`qsa_tree16_device_ready = true`。实现的是 **BF16 非 streamed 64-token paged QSA KV** 的
**dense-equivalent** 子集，默认仍 OFF（`NINFER_DF2_TREE16_CAL` / tree readiness 门控）、eager-only：

- **生效条件**：每行 `base_position + live_T <= 4 * selection_blocks`（S=512 → 可见前缀 ≤ 2048
  token）。此时 QSA indexer 对每个节点 `C = floor((p+1)/4) <= S`，选中全部完整块且 sparse GQA 的
  tail `[4C,p+1)` 补齐剩余 token ⇒ QSA chain sparse attention 读取全部可见 token，与 dense masked
  tree attention（持久前缀 `[0,base)` + 可见祖先列）数学等价。更长前缀、rk4v4/其他 storage、
  streamed host-tier QSA 继续 chain 拒绝；`qsa_mix` 对越界 tree binding 抛 `std::logic_error`。
  **dflash-tree 的 gate 必须按轮检查 frontier + live_T ≤ 4*S 并让更长轮走 chain**（若暂不能检查，
  `indexed_tree_supported` 保持 false）。
  **集成状态（dflash-tree task-56 确认）**：draft.cpp 已加入 `tree16_qsa_dense_subset_supported`
  按轮检查（`frontier + live_T <= 4*selection_blocks`，2048/2049 边界 host 测试；超限时
  `indexed_tree_supported=false` → `IndexedAttention` chain），并接线 attention-layer BF16 预检、
  含 indexed layer 的 KV commit 循环、accept 后逐 indexed layer 的
  `qsa_tree16_commit_index_tail`（`if constexpr (qsa_tree16_device_ready)`）；draft.cpp MSVC 编译通过、
  tree16 host 测试 1,078,412 checks 通过。
- **新文件**：`src/ops/softmax_attention/qsa/qsa_tree16_ops.h/.cu`（已加入 `qsa/sources.cmake`）。
  QSA 自有 VRAM scratch（lazy `cudaMalloc`，8 lanes / 40 layers / 16 cols / kv_heads=2 ≈ 3.5 MiB：
  K/V 2×16 pages ≈2 MiB、index 64 KiB、block table ~2 KiB、raw records 1.25 MiB、rope 60 KiB；
  上限 <8 MiB；未改 Tree16AttentionBinding 或 PackDrafter scratch plan，可选在 TierBudgetPlan 预留 8 MiB）。
- **verify（qsa_mix，qsa_layer.cpp）**：当 `ph==Phase::Verify && tree16_attention_!=nullptr &&
  active_sequence_batch_!=0`：D2H 读取每行 `cache_positions[0]`(base)、`valid_nodes`(live T)、
  `kv_table_rows`；检查 streamed=false、`main_cache.storage==BFloat16`、head geometry、dense 子集条件；
  获取 scratch；每行 base..base+width-1 映射到物理 scratch pages `2*b,2*b+1`（≤2 个 logical page），
  构建 scratch block table/`stage_positions`(=base+col)/`base_positions`/zero offsets；构造 scratch
  paged cache（K `{256,64,kv_heads,pages}` BF16、V FP16、index leaves `{128,16,1,pages}` BF16、
  block table I32 `{logical_pages,table_rows}`）；调用 **`ops::qsa_prepare`**（输出 prepared Q/index Q
  别名写回 projected.query/index_query；raw records + rope 写到 per-layer scratch；
  persistent tail `before` 只读）——**不写持久 KV/index/tail**；用
  `qsa_tree16_gather_kv_columns`（新 kernel）把每层 prepared K/V 列从 scratch pages 抓到
  `rows[b].kv_k/kv_v + fidx*kv_layer_stride_bytes`（dense-tree 列布局 `[D,kv_heads,columns,batch]`，
  K BF16/V FP16）；对每行/层调用既有 **`strata::kernels::df2_tree16_attention_masked_bf16`**（读持久
  `main_cache` `[0,base)` + 可见祖先列，K BF16/V FP16 与 QSA BF16 paged 一致）；用既有
  `ops::sigmoid_mul` 施加 output gate；执行原有 output projection/loop hook；打印
  `[qsa-tree16] layer=.. columns=.. batch=.. base0=.. live0=.. mode=bf16-dense-equivalent`（前 256 行），
  然后 return（跳过正常 prepare/indexer/GQA/tail 持久写入）。`state_only` 不适用（抛错）。
- **accept commit**：
  - KV：dflash-tree 既有 per-layer `df2_tree16_commit_kv_bf16` 循环覆盖 indexed layer 即可——它把
    `tr.kv_k/kv_v` 的列（K BF16 / V FP16）按 accepted path 写到持久 `state.text_cache` BF16 paged
    cache 的 `base+k`；同层不要重复提交。
  - index leaf + raw tail：新增 **`ops::detail::qsa::qsa_tree16_commit_index_tail(args, stream)`**
    （`qsa_tree16_ops.h`）。`QsaTree16CommitIndexTailArgs { layer, path(device [batch][columns]),
    licensed_counts(device [batch]), table_rows(device [batch]), index={qsa_index_layer(layer),
    cache.block_tables}, before={slot.raw_keys, slot.first_rope, verify.state_source_slots},
    after={slot.raw_keys, slot.first_rope, verify.state_destination_slots} }`（slot =
    `state.text_cache.qsa_tail_layer(layer)`）。在 KV/GDN/PLE commit 之后对每个 indexed layer 调用一次。
    内部两个 kernel：`index_commit_kernel` 对 accepted path 完成的每个 4-token block 复刻
    `prepare_raw` 的 4-record 平均（0.25×和→BF16 round）+ `norm_rotate<128>` + 首 token RoPE（跨 base
    块从持久 before tail 取已提交 raw records/rope），写持久 index leaf；`tail_commit_kernel`
    等价 `qsa_tail_extract`（accepted path 最后 ≤3 条 raw records + first_rope 写 destination slot）。
    仅 accepted path；非 streamed BF16 无 coarse 平面（N/A）；成功时打印
    `[qsa-tree16] commit layer=.. columns=.. batch=.. index_tail=1`（前 256 行），scratch 未 staged 或
    参数不齐返回 false（不 launch）。
- **已编译/测试（host-only，未跑 GPU）**：nvcc 13.5.37 `-std=c++20 -arch=sm_89 -Xcompiler /w -I src
  -I include -I third_party -c qsa_tree16_ops.cu` → exit 0（产物 `qsa_tree16_ops.obj`）；
  g++ `-std=c++20 -fsyntax-only -Wall -Wextra`（-I src/include/third_party/CUDA include）on
  `qsa_layer.cpp` → exit 0；`test_qsa_tree16` 更新为 `device_ready=true` + dense-subset helper 断言，
  运行 `OK qsa_tree16 (… dense-subset visible limit; device_ready=true)` exit 0；其余 QSA host 测试复跑
  通过（见 §5）。
- **残余**：完整 tree-aware sparse 路径（逻辑 indexer 在 staged chain index leaves 上选块 +
  `qsa_tree16_remap_selection` 的显式 committed/staging cell 列表 + 显式 cell sparse GQA）未实现——本子集
  用 dense masked GQA 覆盖 `base+T ≤ 4S` 的精确定价场景，长上下文仍 chain；streamed/rk4v4/其他 storage
  仍 chain；coarse superblock commit N/A；dense 路径在 output gate 前对 attention 有一次 BF16 round，
  而 QSA sparse kernel 在 gate 后 round（数学等价、数值有微小差异），且 online-softmax 与 sparse kernel
  累加顺序不同——24-id/PPL 对比需注意偶发 tie；QSA scratch 为 QSA 自有 lazy cudaMalloc（未进
  TierBudgetPlan，可选预留 8 MiB）；GPU 端到端未验证。
- **lead GPU 验证命令（建议，基于 task-56 集成后）**：
  ```
  $env:NINFER_DF2_TREE16_CAL = "1"
  $env:NINFER_QSA_STREAMED   = "0"     # non-streamed paged QSA
  $env:NINFER_QSA_HOST_TIER  = "0"
  $env:NINFER_QSA_TIER_STATS = "1"     # optional
  # qwen4_35b_a3b_abliterated_q4native.ninfer（或 task-56 指定的 qwen3_8_flash_next/qwen3_6_35b）+ DFlash2
  & 'R:\infer-a3b-release-YYYYMMDD-...\ninfer-serve.exe' `
    'R:\model\qwen4_35b_a3b_abliterated_q4native\qwen4_35b_a3b_abliterated_q4native.ninfer' `
    --host 127.0.0.1 --port 11438 --max-context 262144 --max-concurrency 1 `
    --max-pending-requests 4 --prefill-chunk 1024 --kv-dtype bf16 --no-cuda-graph `
    --controller-mode auto --kv-capacity auto --kv-residency-slack-mib auto --kv-evict auto `
    --preserve-thinking --spec dflash2 --draft-tokens 7 --default-max-tokens 64
  ```
  发送**短 prompt（frontier + 16 ≤ 2048，例如 24-id/≤256 token）且 greedy**请求；预期日志：
  `[qsa-tree16] layer=<idx> columns=16 batch=1 base0=<frontier> live0=.. mode=bf16-dense-equivalent`
  （每个 indexed layer 一次/轮）、accept 后 `[qsa-tree16] commit layer=<idx> columns=16 batch=1
  index_tail=1`；无 streamed `[qsa-stream]` 行。对照：不设 `NINFER_DF2_TREE16_CAL`（chain）同 prompt
  对比 24-id / PPL / acceptance。若出现 `qsa_mix: QSA tree-aware verify …` 错误说明 gate 未把该轮
  留在 chain（非 BF16/streamed/前缀 >4S）。注意若 tree readiness 因 GDN/PLE 等未 Ready，binding 不会
  设置，日志也不会出现（仍走 chain）。

## task-64 更新（2026-12-31）：rk4v4 非 streamed paged 子集 + streamed 可行性评估

**状态**：`qsa_tree16_device_ready = true`（保持），新增
`qsa_tree16_rk4v4_device_ready = true`（`qsa_tree16.h`，经 `qsa_tree16_ops.h` 亦可见）。
`qsa_tree16_paged_storage_supported(storage)`：`BFloat16` → true；
`RotatedInt4KeyInt4ValueGroup64` → true（仅当 rk4v4 marker）；其他 storage → false。
支持范围**仅**：非 streamed 64-token paged QSA 主 KV（BF16 或 rk4v4）+ 每行
`base + live_T <= 4 * selection_blocks`（dense-equivalent）+ eager（`!capturing`）。
**streamed QSA（含 35B 默认 live 的 rk4v4 + streamed auto）仍走 chain**，本轮未实现 streamed tree
路径（评估见下）。

### task-64.1 rk4v4 非 streamed paged 实现

- **存储布局（与链式 `ops::qsa_prepare` 一致）**：`RotatedInt4KeyInt4ValueGroup64` 的 K/V data 均为
  U8 packed int4（256 dims → 128 B/head/token，低 nibble 为偶维度），G64 FP16 scales 为 4 half
  （8 B/head/token，`scale[d/64]`）。K 在写入时经 `normalized_hadamard_d256_inplace` 旋转；V 保持
  原始坐标域；index leaves 对两种 storage 都始终是 BF16（`qsa_prepare` 校验），所以
  `qsa_tree16_commit_index_tail` 对 rk4v4 无需修改。
- **scratch（`qsa_tree16_acquire_scratch(..., KvCacheStorage storage, ...)`）**：按 storage 选择
  scratch paged cache 的物理布局。BF16：K `{256,64,kv_heads,pages}` BF16、V FP16、无 scale；
  rk4v4：K/V data `{128,64,kv_heads,pages}` U8 + K/V scales `{4,64,kv_heads,pages}` FP16；index
  leaves `{128,16,1,pages}` BF16 不变。`qsa_prepare` 直接把 staged 量化 bytes 写入 scratch
  rk4v4 pages（不写持久 cache）。scratch 另加 rk4v4-only 的 per-layer staged 量化列区域
  `kv_stage`：`[layers][batch][kv_heads][columns] x 272 B`，cell 布局常量见
  `qsa_tree16.h`：`K data [0,128)`、`K scale [128,136)`、`V data [136,264)`、`V scale [264,272)`。
  容量：8 lanes / 40 layers / 16 cols / kv_heads=2 时 BF16 ≈ 3.4 MiB，rk4v4 ≈ 4.6 MiB（其中
  kv_stage 40×8×2×16×272 ≈ 2.66 MiB）；仍 < 8 MiB，上限不变。
- **gather（`qsa_tree16_gather_kv_columns`，`storage` 字段）**：
  - BF16：沿用 16-bit copy（K BF16 / V FP16）。
  - rk4v4：`gather_kv_columns_rk4v4_kernel` 解码 scratch rk4v4 cell：K 解码到 **BF16 旋转域**
    （不逆 Hadamard），V 解码到 **FP16 原始域**，写入每行 column scratch
    `[D,Hkv,columns]`；同时把该 cell 的原始量化 bytes（128+8+128+8）拷入本 layer 的
    `kv_stage`（供 accept 逐字节提交，保证与链式 prepare 写的持久 bytes 相同）。
  - **修正 task-55 latent bug**：`rows[b].kv_k/kv_v` 是**每行**独立的 column buffer
    （`tree16_verify.h` 契约：`[head_dim, kv_heads, columns]`，无 batch 维）。task-55 的 BF16
    gather 对 `dst` 多加了 `columns * b`（第 2 行起写到 buffer 后半），dense attention/commit
    按 `batch=1` 读第 0 段会读错；本任务改为每行 `dst = (h + kv_heads*col)*D`（rk4v4 gather 与
    `qsa_tree16_commit_kv` 的 BF16 源地址同样按每行 buffer 处理）。batch=1 时行为不变。
- **attention（`qsa_tree16_attention_masked_rk4v4`，`rk4v4_tree_attention_kernel`）**：每
  `(column, query_head)` 一个 block、256 线程（8 warps），与 dense BF16 kernel 相同的 masked
  online-softmax 结构：每 warp 先读 query 8 个维度的 BF16，随后
  `normalized_hadamard_d256_inplace(qreg, lane)` 旋转 Q；持久前缀 `[0, base)` 用
  `block_tables[table_row*logical_pages + (key>>6)]` 取 page，读 `k_pages`/`v_pages` U8 与
  `k_scale_pages`/`v_scale_pages` FP16（Tensor `nb[1..3]` 字节 stride），
  K：`rk4_unpack(kd[d>>1], d&1) * __half2float(ks[d/64])`（旋转域，与旋转后的 Q 点积），
  V：同式解码（原始域）；staged 祖先列读 column scratch 的 BF16 旋转域 K / FP16 V；mask 为
  `visible[u] & ((1<<T)-1)`，`u>=T` 或 band==0 写 BF16 零；输出 BF16 attention（gate 仍由
  `qsa_layer` 的 `ops::sigmoid_mul` 施加）。`qsa_mix` 的 rk4v4 分支传入持久 rk4v4 cache 的
  data/scale 指针及各自字节 stride（`k_pages.nb[1..3]` 等）。BF16 分支继续调用
  `strata::kernels::df2_tree16_attention_masked_bf16`。
- **accept KV commit（`qsa_tree16_commit_kv(args, stream)`）**：
  - rk4v4：`commit_kv_rk4v4_kernel` 按 accepted path `path[b, k]`、`k < licensed_count[b]`，
    把 `kv_stage` 中该 layer 的 272 B cell（K data 128、K scale 8、V data 128、V scale 8）
    逐字节拷到持久 rk4v4 pages 的 `base_positions[b] + k`（page=`pos>>6`、off=`pos&63`，
    data scale 各用 Tensor `nb[1..3]` 字节 stride；absent page/越界 page 跳过）。只写 accepted
    path，不写 rejected columns 和已提交前缀；提交后持久 bytes 与链式 `qsa_prepare` 等价。
  - BF16：`commit_kv_bf16_kernel` 从 `kv_k_rows/kv_v_rows + layer*kv_layer_stride_bytes`
    的每行 column scratch 拷到持久 BF16/FP16 pages（需调用方传 row 指针与 layer stride）；
    draft.cpp 目前 BF16 仍走既有 `df2_tree16_commit_kv_bf16`（逐行 batch=1），二者等价。
  - index leaves + raw tail 仍由 `qsa_tree16_commit_index_tail` 提交（rk4v4 不需要改它）；
    coarse planes 在非 streamed BF16/rk4v4 不存在（N/A）。
- **gate / dflash-tree 集成（dflash-tree 已接线，并带两个 marker=true 在其 MSVC 工程 flags 下复编通过）**：`draft.cpp` 的门：
  非 indexed attention layer 必须 BF16（`facts.dense_kv_bf16_supported`）；indexed layer 允许
  `qsa_tree16_paged_storage_supported(cache.storage)`（BF16/rk4v4）且 `!qsa_streamed`；
  `facts.indexed_tree_supported = qsa_tree16_device_ready && !qsa_streamed && indexed_kv_ok &&
  dense_kv_bf16 && subset_ok`（`subset_ok` = 每行 `frontier + live_T <= 4*selection_blocks`）。
  accept 时 indexed layer：BF16 → 既有 dense commit 循环；存储非 BF16（rk4v4）→
  `QsaTree16CommitKvArgs{layer=compact, path=tree_path.data, licensed_counts, table_rows,
  cache}`（不传 row 指针，rk4v4 不需要）调用 `qsa_tree16_commit_kv`；随后逐 indexed layer 调
  `qsa_tree16_commit_index_tail`。dflash-tree 已把 rk4v4 的 `qsa_tree16_commit_kv` 调用提出逐 row
  循环：每个 indexed 非 BF16 layer 一次（full-batch `tree_path`/`licensed_counts`/`text_rows` +
  `cache`）；BF16 indexed layer 仍走既有 dense `df2_tree16_commit_kv_bf16` 循环；
  `qsa_tree16_commit_index_tail` 仍逐 indexed layer 在 accept 后调用。captured 轮仍 chain。
  **集成验证（dflash-tree 反馈）**：draft.cpp 在其 MSVC 工程 flags 下带
  `qsa_tree16_device_ready=true` + `qsa_tree16_rk4v4_device_ready=true` 复编 **exit 0**
  （1,096,061 B object）；tree host tests 通过（`test_tree16_state` 1,078,423 checks、
  `test_tree16_verify_frame` OK）。
- **日志**：verify 每 indexed layer/轮
  `[qsa-tree16] layer=<fidx> columns=<w> batch=<b> base0=<base0> live0=<T0> mode=<bf16|rk4v4>-dense-equivalent`
  （前 256 行）；rk4v4 accept 每 layer/调用
  `[qsa-tree16] commit_kv layer=<compact> storage=rk4v4 columns=<w> batch=<b>`；
  `[qsa-tree16] commit layer=<compact> columns=<w> batch=<b> index_tail=1`（两种 storage）。
  BF16 走 dense commit 时没有 `commit_kv … storage=bf16` 日志（如需该行可让 draft 改调
  `qsa_tree16_commit_kv` 并传 `kv_k_rows/kv_v_rows/kv_layer_stride_bytes`）。

### task-64.2 streamed QSA（host-tier blocks / stream authority）可行性评估 — 本轮不可行

**结论**：streamed QSA 的 tree verify/commit 本轮不可行，保持 chain；35B 默认 live（rk4v4 +
streamed auto）不进入 `[qsa-tree16]` 路径。原因/不可行点：

1. **streamed 没有可重用的 paged K/V 权威区**：非 streamed 的 tree 路径依赖 paged 主 cache
   （`PagedKVBatchLayerView` + block table）做持久前缀读取与 accepted path 写入；streamed QSA
   的主 KV 权威是逐层 host blocks/pinned window/backing 与 device slots/pager
   （`KvStreamHostTier`、slot map、dirty/eviction），`qsa_prepare_streamed` 直接写持久 host
   4-token blocks/slots/index planes（含 coarse 平面，默认 streamed index 是 q8/coarse/leaf-host）。
   当前没有“树 staging 用的 shadow stream authority”（独立的 host block/slot/backing + 不写持久
   权威），也没有 streamed tree scratch 的大小/布局/预算方案；直接复用会污染持久 KV/index/tail。
2. **读取路径不同**：tree attention 需要读“已提交前缀 `[0, base)` + 显式祖先列”。已提交前缀在
   streamed 下可能位于 host tier/pinned blocks/backing/SSD，需要经 tier resolver/demand upload
   映射到 device slots（`qsa_stream_runtime`/`KvStreamHostTier` 的 window、slot、pin/evict
   语义），而现有 tier resolver/direct 分支是为链式位置因果矩形与 slot map 设计的，不接受
   tree binding 的显式 cell 列表/祖先 mask；tree 的 staging 列也不在 stream layout 中（而是
   BF16/FP16 或 rk4v4 量化列的 dense-tree column scratch）。要支持需新增“tree-masked GQA over
   streamed prefix + staged columns”路径，或先把前缀按 tree cell 显式解映射再上传/读取。
3. **accept commit 路径不同**：streamed commit 要按 accepted path 生成/更新 streamed 4-token
   block（含 index leaf/coarse planes、tail/host backing、dirty/flush、slot/window 状态、
   eviction），且 tree 的列地址是 `base+path[k]` 的非连续子集；需要新的 streamed tree commit
   kernel/更新协议，不能复用非 streamed 的 `qsa_tree16_commit_kv`/`qsa_tree16_commit_index_tail`
   （后者的 index/tail 假定非 streamed 的 paged index planes 与持久 tail slots）。
4. **预算与生命周期**：streamed tree 需要为 staging 列 + shadow host blocks/device slots 增加
   预算（随可见前缀块数/tier window 增长，不再是一个小 VRAM scratch），并与
   `KvStreamHostTier` 的 window/dirty/evict、`qsa_stream_runtime` 的 slot map 及 C8 并发状态
   生命周期协调；本轮无法在保持现有 streamed 链路径不变的前提下安全落地。

**后续拆分建议**：(a) `qsa_prepare_streamed_tree`：tree staging 的 shadow host blocks/slots +
不写持久权威 + scratch 预算模型；(b) streamed tier 的 tree-masked 读取（显式 cell→slot 解析、
demand upload、与 direct/demand 分支和 window/evict 协同）；(c) streamed accept commit
（accepted path → streamed 4-token blocks/index/coarse/tail + dirty/flush + slot 状态）；
(d) 该子集的 host 测试与 GPU 验证（35B 默认 live rk4v4+streamed auto）。在 (a)-(c) 完成前
gate 必须让所有 streamed QSA 轮走 chain。

### task-64 编译/测试（本任务已跑，未跑 GPU）

- `nvcc 13.5 -std=c++20 -arch=sm_89 -Xcompiler /w -I src -I include -I third_party -c
  src/ops/softmax_attention/qsa/qsa_tree16_ops.cu` → **exit 0**（`qsa_tree16_ops.obj`）。
- `g++ -std=c++20 -fsyntax-only -Wall -Wextra` on `qsa_layer.cpp`（含 CUDA include）→ **exit 0**。
- Host tests（g++ 独立编译并运行，全部 exit 0）：`test_qsa_tree16`（新增 rk4v4
  marker/storage/cell-layout static_assert；输出含 `rk4v4 ready + cell layout`）、
  `test_qsa_tier_policy`、`test_qsa_kv_stream_pin_fallback`、
  `test_qsa_kv_stream_chunk_plan`、`test_qsa_rk4v4_i8`。
- `git diff --check`（本任务写范围）→ 0。未跑工程完整构建/GPU。

### task-64 lead GPU 验证命令（qwen4 q4native）

```powershell
$model = 'R:\model\qwen4_35b_a3b_abliterated_q4native\qwen4_35b_a3b_abliterated_q4native.ninfer'
$serve = '<new build>\infer-serve.exe'
$base  = @('--host','127.0.0.1','--port','11438','--max-context','262144','--max-concurrency','1',
           '--max-pending-requests','4','--prefill-chunk','1024','--no-cuda-graph',
           '--controller-mode','auto','--kv-capacity','auto','--kv-residency-slack-mib','auto',
           '--kv-evict','auto','--preserve-thinking','--spec','dflash2','--draft-tokens','7',
           '--default-max-tokens','64')
```

发短 prompt（例如 24-id/≤256 token，greedy，保证每行 `frontier + 16 <= 2048`）。三组对照：

1. **rk4v4 非 streamed（新支持）**：`NINFER_DF2_TREE16_CAL=1`、`NINFER_QSA_STREAMED=0`、
   `NINFER_QSA_HOST_TIER=0`，`--kv-dtype rk4v4`。预期每个 indexed layer 出现
   `[qsa-tree16] layer=… mode=rk4v4-dense-equivalent` 与
   `[qsa-tree16] commit_kv layer=… storage=rk4v4 …`（accepted 轮），以及
   `[qsa-tree16] commit layer=… index_tail=1`；与不设 `NINFER_DF2_TREE16_CAL` 的链式 rk4v4 运行
   对比 24-id / PPL / acceptance（dense vs sparse kernel 顺序不同会带来小数值差异）。
2. **streamed 边界（必须保持 chain）**：`NINFER_DF2_TREE16_CAL=1`、`--kv-dtype rk4v4`，
   `NINFER_QSA_STREAMED` 不设（auto，35B 默认 live 即 streamed）或 `=1`。预期**没有**
   `[qsa-tree16] layer=…` / `commit_kv` / `commit layer=… index_tail=1` 行（gate 让
   `indexed_tree_supported=false`）；仍出现 streamed 正常日志。若出现 `qsa_mix: QSA tree-aware
   verify … streamed` 错误说明 gate 未拦下 streamed。
3. **BF16 非 streamed 回归**：`NINFER_DF2_TREE16_CAL=1`、`NINFER_QSA_STREAMED=0`、
   `NINFER_QSA_HOST_TIER=0`，`--kv-dtype bf16`。预期
   `[qsa-tree16] layer=… mode=bf16-dense-equivalent` + `[qsa-tree16] commit layer=… index_tail=1`
   （BF16 仍走既有 dense `df2_tree16_commit_kv_bf16`，无 `commit_kv` 行）；与无
   `NINFER_DF2_TREE16_CAL` 的链式 BF16 对比 24-id / PPL / acceptance（task-55 回归）。

若出现 `qsa_mix: QSA tree-aware verify …` 错误（非 streamed 轮）：说明该轮不满足 dense 子集
（`frontier+live_T > 4*selection_blocks`）、storage 不在子集、或 gate 未保持 chain；检查
`facts.indexed_tree_supported`/`subset_ok` 与 `qsa_tree16_paged_storage_supported`。

### task-64 残余

- **streamed QSA tree**（host-tier blocks/stream authority）未实现（见 task-64.2 的 (a)-(d)
  拆分）；35B 默认 live rk4v4+streamed auto 仍 chain。
- 完整 tree-aware **sparse** path（逻辑 indexer 选块/物理 remap/显式 cell sparse GQA）与
  `frontier+live_T > 4*selection_blocks` 的长前缀仍 chain；其他 storage（int8/fp8/nvfp4/
  RK*E8 等）仍 chain；captured 轮仍 chain；coarse planes 在非 streamed BF16/rk4v4 不存在。
- 数值：rk4v4 dense kernel 在 FP32 中旋转 Q/解码 rk4（稀疏 kernel 将旋转后的 Q 与 dequant K/V
  以 FP16 送入 MMA），BF16 dense attention 在 gate 前先做 BF16 舍入（稀疏 kernel 在 gate 后
  做最终 BF16 舍入）；dense 与 sparse 的 online-softmax tile 顺序不同 → 与链式结果有微小数值
  差异，数学上等价（dense-equivalent 子集）。
- dflash-tree 已把 rk4v4 `qsa_tree16_commit_kv` 调用提出逐 row 循环（每个 indexed 非 BF16
  layer 一次，full-batch）；BF16 仍 dense commit，`qsa_tree16_commit_index_tail` 仍逐 indexed
  layer。draft.cpp 的 MSVC 复编（marker 均 true）+ tree host tests 已由 dflash-tree 确认通过
  （见 task-64.1 集成验证）。
- GPU 端到端本次未跑（由 lead 按上面命令验证）；我侧文件未做 MSVC 完整构建（仅 g++ 语法检查 +
  nvcc 编译 + host 测试；draft.cpp 由 dflash-tree 做了 MSVC 复编）。

## task-66 更新（2026-12-31）：streamed QSA Tree-16（shadow verify + stream accept commit）

**状态**：`qsa_tree16_streamed_device_ready = true`（`qsa_tree16.h`；dflash-tree 的
`tree16_streamed_qsa_device_ready` 是它的别名）。支持范围（gate 必须按此选择）：

- **streamed QSA**（`QsaStreamRuntime::enabled()`：host-tier blocks / 非 tiered host pool /
  device-resident 三种 stream authority 都走同一套 kernel；tiered 通过 pinned window +
  `device_slot_table` 读取/写入，非 tiered 直接 host backing / device slots）；
- storage **BFloat16 或 RotatedInt4KeyInt4ValueGroup64（rk4v4）**；
- **dense-equivalent 子集**：每行 `base + live_T <= 4 * selection_blocks`（S=512 → ≤2048 token）；
- **eager-only**（`!capturing`，tree 轮需要 host readback / tier pin）；captured 轮继续 chain；
- 仅支持 **所有 attention layer 都是 IndexedAttention** 的布局（Qwen4 35B：30 GDN + 10 QSA）；
  decode/verify 的 `frontier + width <= 4*S` 保守预检由 dflash-tree 的 decode.cpp/draft.cpp 完成。

**不支持/保持 chain**：其他 storage（int8/fp8/nvfp4/RK*E8）、长前缀（>4S）、captured 轮、
Tree-1/Tree-2、非 indexed attention 混合的 streamed 布局。

### task-66.1 verify：shadow paged cache（不写持久 authority）

`qsa_mix` 的 Verify tree 分支在 `streamed` 时：

1. **shadow scratch 几何**：`pages_per_row = ceil(4*S / 64)`（S=512 → 32；非 streamed 仍为 2），
   `pages = pages_per_row * batch`（≤256）。host 侧为每个 active row 的 persistent table row
   把 logical page `lp ∈ [0, pages_per_row)` 映射到 physical page `b*pages_per_row + lp`
   （每行独立的 shadow paged cache，覆盖整个 prefix + staging window）。`qsa_tree16_acquire_scratch`
   新增 `pages_per_row` 参数，`view.pages_per_row`；gather kernel 新增 `pages_per_row` /
   `first_page[b]`（`physical = b*pages_per_row + (lp - first_page[b])`；非 streamed
   `first_page = base>>6` 与旧行为一致，streamed `first_page = 0`）。
   VRAM scratch 上界（8 lanes / 40 layers / 16 cols / 32 pages）：rk4v4 ≈ **13.5 MiB**
   （K/V data 8.0 MiB、scales 0.5 MiB、index 1.0 MiB、raw records 1.25 MiB、rope 60 KiB、
   kv_stage 2.66 MiB）；BF16 ≈ **34.3 MiB**（K/V 32 MiB + index 1 MiB + raw/rope 1.3 MiB）。
   仍为 QSA 自有 lazy cudaMalloc，**未纳入** PackDrafter / TierBudgetPlan，需要 lead 知悉
   BF16 streamed 场景的额外 ~34 MiB。
2. **prefix copy（新 op `qsa_tree16_stream_copy_prefix`）**：把每行持久前缀 tokens `[0, base)`
   从 stream authority 的 4-token block（stream layout：`SparseGqaStreamLayout`；rk4v4 block
   2176 B、BF16 block 8192 B）拷入 shadow paged cache（rk4v4 U8 data + FP16 G64 scales；BF16
   K/FP16 V）。
   - tiered：按 chunk（`≤ max(1, window/2)` 个 blocks）调用
     `host_tier->pin_blocks(globals, count, s)` 后读 `window_device_base()` +
     `device_slot_table()`；每个 chunk 后 `record_window_release(s)`，避免后续 pin/evict 与
     copy kernel 竞争。pin 可能按正常 tier 语义驱逐/回写其它 blocks（只读前缀，不 mark dirty）。
   - 非 tiered host pool：直接读 `host->device_view()`（global block id 索引）；
     device-resident：读 `state->slots()`（identity block id）。
   仅读取 stream authority，**不写** stream K/V blocks、index planes、tail 或 device slot。
3. **staging prepare**：`ops::qsa_prepare` 在 shadow paged cache 上执行（与非 streamed 相同），
   把 staged K/V 写到 shadow 页的 `base..base+live-1`、raw index records/rope 写到 per-layer
   scratch；持久 tail `before` 只读。改动了 `KvCacheStorage`/scale 张量与 block table（见上），
   不触碰 stream layer 的 host blocks/window/slots/index/tail。
4. **gather**：`qsa_tree16_gather_kv_columns`（`pages_per_row`/`first_page`）读出 staged 列到
   `rows[b].kv_k/kv_v + fidx*stride`；rk4v4 同时填 `kv_stage` 的 272-B 量化 cell（供 accept）。
5. **attention**：用 shadow paged cache 作为“persistent prefix” + 列 scratch 作为 staged 列，
   调用既有 dense masked tree kernel（BF16: `df2_tree16_attention_masked_bf16`，rk4v4:
   `qsa_tree16_attention_masked_rk4v4`，参数改为 `scratch` 的 k/v/scale/block_tables 与
   `logical_pages = pages_per_row`）；mask/visible/valid_nodes、output gate (`sigmoid_mul`)、
   output projection 与非 streamed 一致。verify 期间**不调用** `qsa_prepare_streamed`、indexer、
   tier resolver/slot upload、sparse GQA、`qsa_tail_extract`，因此不产生任何持久 stream 写。
6. 日志：`[qsa-tree16] layer=<fidx> columns=<w> batch=<b> base0=… live0=… mode=<bf16|rk4v4>-streamed-dense-equivalent`。

### task-66.2 accept commit（stream authority）

**新 helper（`src/models/common/text_arch/state/qsa_stream_runtime.h/.cpp`）**：

```cpp
struct QsaStreamTreeCommitArgs {
    const std::int32_t* path;            // tree_path.data [batch][columns]
    const std::int32_t* licensed_counts; // licensed_counts.data [batch]
    const std::int32_t* table_rows;      // text_rows.data [batch]
    int columns;
    void* const* kv_k_rows;              // BF16 only: per-row rows[b].kv_k + layer*stride
    void* const* kv_v_rows;              // BF16 only
    std::size_t kv_layer_stride_bytes;   // BF16 only
    ops::QsaTailStateView before;        // {slot.raw_keys, slot.first_rope, state_sources}
    ops::QsaTailStateView after;         // {slot.raw_keys, slot.first_rope, state_destinations}
};
bool qsa_stream_tree_commit(QsaStreamRuntime& runtime, int layer,
                            const QsaStreamTreeCommitArgs& args, cudaStream_t stream);
```

`layer` = compact attention ordinal（`qsa_mix` 的 fidx / `qsa_tail_layer` index）。dflash-tree 已在
`draft.cpp` 接线：streamed 轮（`rt = state.text_cache.qsa_stream_runtime(); rt && rt->enabled()`）
跳过 paged rk4v4/BF16 KV commit 与 paged `qsa_tree16_commit_index_tail`，accept 后按 indexed
layer 调用 `qsa_stream_tree_commit` 一次（full batch；BF16 额外传 per-layer 偏移后的
`tree_forward_rows[row].kv_k/kv_v`，rk4v4 忽略）。helper 行为：

1. D2H 读取当前 scratch 的 `base_positions`、`licensed_counts`、`table_rows`（并验证
   row/block 范围）；tiered 时对所有 accepted path 目标 block
   `table_row*blocks_per_row + (base+k)/4` 调用 `host_tier->pin_blocks` + `mark_dirty_global`
   （与 chain streamed prepare 的 pinned-window dirty 语义一致）。
2. **K/V commit（`qsa_tree16_stream_commit_kv`，新 kernel）**：对 accepted path 每个 `(b,k,h)`：
   `pos=base_positions[b]+k`，`within=pos&3`，global block=`table_rows[b]*blocks_per_row+(pos>>2)`；
   把 staged 量化 K/V 写入 stream block layout 的 `[head][4 tokens][row]`：
   - **rk4v4**：从 scratch `kv_stage`（verify gather 从 shadow prepare 的 rk4v4 cell 拷贝）
     逐字节写 K data 128B、K scale 8B、V data 128B、V scale 8B（与 chain `prepare_kv_streamed`
     的 rk4v4 编码一致）；
   - **BF16**：从 `kv_k_rows/kv_v_rows`（per-row column scratch，已按 layer 偏移）写 K 256×BF16
     + V 256×FP16。
   目标：host 权威（tiered → pinned window + `host_slot_table`；非 tiered → `host_blocks` 直接
   global 索引；device-resident → 无 host）以及可选 device slot write-through（
   `state->slots()` + `state->map().page_table` 中 resident 的 block）。只覆盖 accepted token
   的 within 槽位，同一 4-token block 中已提交的 prefix tokens 保留；仅写 accepted path，
   不写 rejected columns/已提交前缀。tiered commit 后 helper 调用
   `host_tier->record_window_release(stream)`。
   日志：`[qsa-tree16] stream_commit_kv layer=<layer> storage=<rk4v4|bf16> columns=… batch=…`。
3. **index leaf/coarse + tail commit（`qsa_tree16_stream_commit_index_tail`，新 kernel）**：
   - **leaf keys**：对 accepted path 完成的每个 4-token block（`p=4g+3 < frontier=base+count`，
     `g` 从 `base/4`）按 `prepare_raw` 的规则 pool（`0.25*Σ raw` → BF16 round → `norm_rotate<128>`
     用 block 首 token 的 RoPE/wik/epsilon），写 stream leaf 平面（global block =
     `table_rows[b]*blocks_per_row+g`）：
     * `index_key_bits == 0`：BF16 `[block][128]`（256 B/block）；
     * `8`：int8 `[block][128]` + 每 block 一个 float scale（amax/127 对称量化）；
     * `4`：packed int4 `[block][64]` + 每 block 4 个 float group scale（32 值/组，`(lane>>1)+16*j`
       打包）；
     * `1`：FP8 E4M3 `[block][128]` + scale=1。
     与 `p%4!=0` 的 base 交界的 leaf block 从持久 tail `before` 取 ≤3 条 prefix raw records
     （与 chain 一致）。tail 状态由既有 `tail_commit_kernel` 从 staged raw records/rope 写到
     `after` slots（等价于对 accepted path 的 `qsa_tail_extract`）。
   - **coarse Q8 superblock**（仅 `bits==8` 且 runtime 分配了 coarse 平面）：当
     `(block&3)==3`（16-token superblock 完成）时：
     * 若 `coarse_first = p-15 >= base`（整个 superblock 都在 accepted path 内）：用 staged raw
       records 的 16 点均值（1/16、BF16 round）、`coarse_first` 的 RoPE 做 `norm_rotate<128>`、
       Q8（amax/127）写 `coarse[block>>2]` 与 scale——与 `prepare_raw` 的 raw-pooled coarse 一致；
     * 若 `coarse_first < base`（superblock 跨越 base）：先由 leaf kernel 写四片 leaf key，再由
       `stream_coarse_fixup_kernel` 读持久 leaf 平面（4 个 leaf key 反量化 Q8 均值）重新 Q8 量化
       写 coarse。**残余**：该 fallback 与 chain 的 raw-pooled coarse 定义不同（chain 对 base
       之前的 tokens 只有 ≤3 条 raw tail records，无法重建 16 点 raw 均值；观察 chain
       `prepare_raw` 在 `coarse_first < base - base%4` 时会对 tail 访问负下标，属于既有实现
       风险，本轮未改 chain 且未在 GPU 上验证）。受影响的只有每行每轮跨越 16-token 边界的
       那 1 个 superblock；dense-equivalent 子集（C≤S）indexer 不读 key/coarse，因此不影响
       ≤2048 token 的首轮输出；后续长上下文（>2048 token）chain 的 indexer 可能因此与纯 chain
       基线有选择差异，需要在 GPU 对比中观察。
   - 日志：`[qsa-tree16] stream_commit_index_tail layer=<layer> bits=<0|1|4|8> coarse=<0|1> columns=… batch=…`。
4. helper 返回 false（draft 抛 `logic_error`）当：layer 越界/非 streamed、scratch 与 runtime
   storage/kv_heads/columns 不匹配、tail/index 指针缺失、bits 不支持、coarse 指针不完整。

**stream index 默认 profile**：`apply_qsa_streamed_profile_defaults`（model_instance）对
streamed auto 默认 `NINFER_QSA_INDEX_Q8=1` + `NINFER_QSA_INDEX_COARSE=1`（C≥4 默认
`NINFER_QSA_INDEX_LEAF_HOST=1`；max_context>262144 时 `NINFER_QSA_INDEX_COARSE_HOST=1`）。
leaf/coarse 在 mapped pinned host 时是 UVA 地址，本 helper 的 kernel 直接读写这些指针
（与 `qsa_prepare_streamed` 一致），无需区分 host/device。

### task-66.3 集成与 readiness

- `qsa_tree16.h`: `qsa_tree16_streamed_device_ready = true`（本轮最终值；此前实现期保持 false）。
  dflash-tree 已在 `execution/tree16_state.h` 把它别名为 `tree16_streamed_qsa_device_ready`，
  并在 `draft.cpp` 的 streamed 分支用 `tree16_streamed_qsa_tree_supported(marker, all_indexed,
  streamed_storage_ok)` 计算 `indexed_kv_ok`；`decode.cpp` 的 Finish-graph bypass 预检镜像同样
  条件。marker=false 期间 streamed 保持 captured-chain；本轮翻 true 后 streamed QSA 在
  `frontier+width <= 4*S` 等条件满足时走 eager tree（verify/accept），其余轮仍走 captured
  chain（Tree-16 + CUDA Graph 的 live 行为）。
- accept：draft.cpp 的 streamed 分支已按上述 helper 接线（见 task-66.2）；BF16 per-row 列指针
  由 draft 以 `tr.kv_k/kv_v + compact*tree_kv_layer_stride_bytes` 提前偏移传入，rk4v4 传 null；
  `qsa_stream_tree_commit` 内部不再加 layer 偏移。
- 与 lead 的 `draft.cpp` qsa_streamed 预检修复兼容（LEAD 的 `if (qsa_streamed) { dense_kv_bf16=false;
  indexed_kv_ok=false; }` 已被 dflash-tree 的 streamed 分支替换为 marker 门控；我未改 draft.cpp）。
- 编译状态（我侧验证）：draft.cpp 在当前 marker=true + dflash-tree 接线版本上
  `g++ -std=c++20 -fsyntax-only` 通过（exit 0）。**dflash-tree 已确认**：在三个 marker 均 true
  下 MSVC 复编 `draft.cpp`（exit 0，1,105,288 B object）与 `decode.cpp`（exit 0，1,253,451 B
  object）通过；tree host tests 通过（`test_tree16_state` 1,078,444 checks；C++20 + `-I include`）。
  streamed gate + Finish-graph bypass + accept 路径均已生效；无进一步 draft/decode 改动。

### task-66 编译/测试（本任务已跑，未跑 GPU）

- `nvcc 13.5 -std=c++20 -arch=sm_89 -Xcompiler /w -I src -I include -I third_party -c
  src/ops/softmax_attention/qsa/qsa_tree16_ops.cu` → **exit 0**。
- `g++ -std=c++20 -fsyntax-only`（含 CUDA include）：`qsa_layer.cpp`、`qsa_stream_runtime.cpp`、
  当前 `draft.cpp` → 全部 **exit 0**。
- Host tests（g++ 独立编译并运行，全部 exit 0）：`test_qsa_tree16`（新增
  `static_assert(qsa_tree16_streamed_device_ready)`；输出含 `streamed ready`）、
  `test_qsa_tier_policy`、`test_qsa_kv_stream_pin_fallback`、`test_qsa_kv_stream_chunk_plan`、
  `test_qsa_rk4v4_i8`。
- `git diff --check`（本任务写范围）→ 0。**未跑 GPU、未跑工程完整构建/MSVC 链接**；CUDA
  kernel 的数值/指针正确性尚未 GPU 验证。

### task-66 lead GPU 验证命令（q4native rk4v4 streamed 262K / C8，DFlash2）

通用参数（**不要**加 `--no-cuda-graph`：tree 轮应由 decode.cpp precheck 自动走 eager bypass，
非 tree 轮保持 captured Finish graph）：

```powershell
$model = 'R:\model\qwen4_35b_a3b_abliterated_q4native\qwen4_35b_a3b_abliterated_q4native.ninfer'
$serve = '<new build>\infer-serve.exe'
$base = @('--host','127.0.0.1','--port','11438','--max-context','262144',
          '--max-pending-requests','4','--prefill-chunk','1024',
          '--controller-mode','auto','--kv-capacity','auto','--kv-residency-slack-mib','auto',
          '--kv-evict','auto','--preserve-thinking','--spec','dflash2','--draft-tokens','7',
          '--default-max-tokens','64','--kv-dtype','rk4v4')
```

1. **C1 streamed tree（新路径）**：`NINFER_DF2_TREE16_CAL` 不设（默认 ON；或显式 `=1`），
   `--max-concurrency 1`。发短 greedy prompt（24-id 或 ≤256 token，确保每行
   `frontier+width <= 2048`）。预期：每个 indexed layer 每 verify 轮
   `[qsa-tree16] layer=… mode=rk4v4-streamed-dense-equivalent`；accept 后
   `[qsa-tree16] stream_commit_kv layer=… storage=rk4v4 columns=… batch=…` 与
   `[qsa-tree16] stream_commit_index_tail layer=… bits=8 coarse=1 columns=… batch=…`
   （每个 indexed layer 一次）；未见 Finish graph 捕获错误（tree 轮被 bypass）。
   对照：同一 streamed 配置设 `NINFER_DF2_TREE16_CAL=0`（streamed chain + captured graph）
   比较 24-id / 短 PPL / acceptance；也可加 `NINFER_QSA_HOST_TIER_STATS=1` 看 pin/dirty 行为。
2. **C8 streamed tree（live 默认 profile）**：`--max-concurrency 8 --max-pending-requests 8`，
   其余同上；C≥4 默认 `NINFER_QSA_INDEX_LEAF_HOST=1`（leaf Q8 在 mapped host UVA），coarse Q8
   device（262K）。预期同上 `mode=rk4v4-streamed-dense-equivalent` +
   `stream_commit_kv` + `stream_commit_index_tail bits=8 coarse=1`；核对 host leaf 写入后下一轮
   chain/continuation 正常。
3. **长上下文/captured chain 边界**：同一命令发 >2032 token 的 prompt（或任何
   `frontier+width > 2048` 的轮）。预期 QSA 层**不出现** `[qsa-tree16]` 行；仍为 streamed chain，
   Finish graph 正常捕获/回放；请求完成、24-id 与基线一致。
4. **非 streamed 回归（task-64 路径不受影响）**：
   - `NINFER_QSA_STREAMED=0 --kv-dtype rk4v4` + tree ON：预期
     `mode=rk4v4-dense-equivalent`（非 streamed 字符串，无 `streamed-`）+ `qsa_tree16_commit_kv`/
     `commit_index_tail` 旧日志；
   - `NINFER_QSA_STREAMED=0 --kv-dtype bf16` + tree ON：预期 `mode=bf16-dense-equivalent`
     （既有命令，见 §task-55/§task-64）。
5. 若出现 `qsa_mix: QSA tree-aware verify …` 错误（非 streamed 轮）：检查 gate 的 subset/
   storage/capturing；若出现 `qsa_stream_tree_commit` 返回 false 的错误：检查 scratch/layer/
   storage 与 index bits 是否匹配。streamed tree 暂只覆盖 ≤2048 token 前缀的 dense-equivalent
   subset；更长的 live 上下文继续 chain（完整 sparse tree 仍为残余）。

### task-66 残余/风险

- **长上下文 streamed tree 未实现**：`frontier+live_T > 4*S` 仍是 chain（需要完整 tree-aware
  indexer selection + 物理 remap + 显式 cell sparse GQA；本轮沿用 dense masked tree kernel +
  shadow paged cache）。
- **coarse straddle fallback**：跨越 base 的 16-token superblock 用 leaf-mean 近似；chain
  raw-pooled 的 straddle 路径仅能访问 ≤3 条 raw tail records（观察到的负下标风险），两者定义
  不同；只影响 >2048 token 后 chain indexer 的选择，需 GPU/质量对比复核。
- **树 scratch 体积**：streamed shadow 增加 QSA-owned VRAM（rk4v4 ≈13.5 MiB、BF16 ≈34.3 MiB
  上界，8 lanes/40 layers/16 cols/32 pages），未计入 PackDrafter/TierBudgetPlan；BF16 streamed
  低显存场景需留意。
- **tier pin 副作用**：verify/accept 会按正常 tier 语义 pin/evict（可能触发 dirty 回写/SSD
  flush），影响 window 命中率；未做性能优化（前缀 ≤2032 token，最多 ~512 blocks/row）。
- **设备槽 write-through** 只在 block 当前 resident 时写（与 chain prepare 一致）；未 resident
  的 block 由 host authority 更新、后续 resolver 上传。
- 未运行 GPU/端到端；kernel 指针/对齐/数值正确性待 lead 按上命令验证。dflash-tree 已在
  marker=true 下完成 MSVC `draft.cpp`/`decode.cpp` 复编与 tree host tests（见 task-66.3）；我侧
  文件仍仅 g++ syntax + nvcc + host tests，未做 MSVC 完整构建/链接。
- 仅支持 all-indexed 布局（35B）；混合 FullAttention + streamed QSA 的 pack 仍 chain。

## 0. 结论（诚实状态）

| 项 | 状态 |
|---|---|
| QSA tree-aware 的 host 规划/参考/接受路径提交计划（祖先链、物理 staging cell、逻辑选择→物理 cell 重映射、append ancestors、dense/sparse 参考 attention、accept commit plan） | **已实现并有 host 测试**：`src/ops/softmax_attention/qsa/qsa_tree16.h` + `tests/.../test_qsa_tree16.cpp`（`ninfer_qsa_tree16_test`，PASS） |
| `qsa_mix` Verify 阶段的 tree binding 守卫/接口点 | **task-55/64/66 已实现设备子集路径**（dense-equivalent，BF16 或 rk4v4；非 streamed paged 与 streamed shadow，§task-55/§task-64/§task-66）：staging prepare → gathered K/V → masked dense tree GQA（BF16 复用 `df2_tree16_attention_masked_bf16`；rk4v4 新 kernel 旋转 Q + 解码 rk4v4 pages/列）→ sigmoid gate → output projection；streamed 先由 `qsa_tree16_stream_copy_prefix` 从 stream authority 拷前缀到 shadow paged cache；越界/其他 storage/混合非 indexed streamed 仍抛 `logic_error`。见 §2 |
| QSA tree-masked indexer selection / sparse GQA 的**设备 kernel** | **完整版未实现**（长上下文仍 chain）；task-55 用 dense masked GQA 实现 `base+live_T ≤ 4*selection_blocks` 的精确等价子集（§task-55）。完整逻辑 indexer 选块/remap/显式 cell sparse GQA 为残余接口，见 §3.1 |
| 中间节点只写 QSA 临时 slots/scratch、不写持久 KV/index/tail | **task-55/64 已实现子集**：`ops::qsa_prepare` 写到 QSA 自有 scratch paged cache（BF16 或 rk4v4）+ scratch raw records，verify 期间不触碰持久 authority（§task-55/§task-64） |
| accept 后只提交 accepted path 的 QSA KV/index leaf/coarse/tail | **task-55/64 已实现子集**：BF16 KV 由既有 dense commit 循环或 `qsa_tree16_commit_kv`（逐行 BF16 K/FP16 V 列）；rk4v4 KV 由 `qsa_tree16_commit_kv` 把 staged 272 B 量化 cell 写回持久 rk4v4 pages；index leaf + raw tail 由 `qsa_tree16_commit_index_tail`；coarse 在非 streamed BF16/rk4v4 不存在（N/A）；见 §task-55/§task-64 |
| Gate `IndexedAttention` | `qsa_tree16_device_ready = true`（task-55）、`qsa_tree16_rk4v4_device_ready = true`（task-64）、`qsa_tree16_streamed_device_ready = true`（task-66）；dflash-tree 的 gate 已按轮检查 `frontier+live_T ≤ 4*selection_blocks`、indexed layer storage（BF16/rk4v4）、streamed（仅 marker + all-indexed + supported storage；eager）/非 streamed（BF16/rk4v4）；captured 轮/其他 storage/长前缀仍 chain |
| streamed QSA accept（task-66） | `qsa_stream_tree_commit(runtime, layer, args, stream)`（`state/qsa_stream_runtime.h`）：K/V 写入 stream 4-token blocks（host authority + slot write-through，tiered pin+mark dirty）、stream leaf index（Q8/Q4/FP8/BF16 + scales）、coarse Q8（全 inside raw-pooled；跨 base 用 leaf-mean fallback）、tail state；draft.cpp 已接线并在 streamed 轮跳过 paged commit；coarse straddle 定义差异与长上下文 sparse tree 为残余（§task-66） |

## 1. Host 契约（`qsa_tree16.h`）

与 `execution/tree16_verify.h` 的 frame 契约一致（为不依赖 execution 层，本头文件自带最小
`QsaTree16Frame`）：

- 列 `u` 是 live tree node（0 = anchor/root），best-first 顺序保证 `parent[u] < u`：
  `visible[u]` 的位 = 严格祖先 ∪ {u}；`depth[u] = popcount(visible[u]) - 1`；
  `cache_position[u] = base_position + depth[u]`；`rope_position[u] = rope_position[0] + depth[u]`。
- **已提交上下文** = 持久 QSA authority 中的 token `[0, base_position)`（`base_position` = execution
  frontier/anchor 位置）。
- **树节点物理 staging cell** = `base_position + u`（按列寻址的 scratch），所以同深度兄弟不会互相覆盖，
  中间节点不进入持久 KV/index/tail authority。`staging_cell(u) = base + u`。
- **逻辑链位置** = `base_position + depth[u]`（等于把该节点放进一条 chain 时的位置）；indexer 看到的逻辑
  前缀 = `[0, logical_position]`，候选块数 `C = floor((logical_position+1)/4)`，不完整 tail 从
  `4*C` 开始（与 `qsa_indexer` / `qsa_sparse_gqa` 的 `C=floor((p+1)/4)`、tail
  `[4C, p+1)` 契约一致）。
- **逻辑 token → 物理 cell**：`logical < base` → committed token id；`logical = base + k` →
  物理 cell `base + chain_columns[k]`（`chain_columns[k]` 是深度 k 的祖先列）。由
  `qsa_tree16_physical_cell(plan,node,logical_token)` 给出，越界返回 -1。

### 1.1 API 一览

- `qsa_tree16_device_ready = false`（编译期标记；dflash-tree 的 gate 可引用；只有设备 ops 就绪才可为 true）。
- `qsa_tree16_validate_frame(frame, base, max_cache_tokens=0)` → `QsaTree16FrameError`
  （columns 1..16、T 1..columns、base ≥ 0、base+T ≤ capacity、可见掩码包含自身、祖先列 < u、
  传递性、父节点唯一（`visible[u] == visible[parent] | (1<<u)`）、depth/cache/rope 位置一致）。
- `qsa_tree16_build_plan(frame, base, plan, max_cache_tokens=0)`：每节点给出
  `depth/chain_length/logical_position/chain_columns[]/candidate_blocks/tail_first_logical/
  tail_logical_tokens/staging_cell/visible_mask`。
- `qsa_tree16_remap_selection(plan, node, logical_block_ids, count)` → `QsaTree16SelectionPlan`：
  - `committed_block_ids`：逻辑选中块中完整落在 `[0, base)` 的 4-token 块（block id 仍为 `g`）；
  - `committed_token_ids`：跨 base 的块/尾部里的 committed token id（< base）；
  - `staging_cells`：逻辑选中块/尾部里的 in-tree token 映射到祖先 staging cell，并 **append 全部
    inclusive ancestor cell**（`{base + a : a ∈ visible[node]}`，含节点自身）；排序去重；
  - 越界/重复 block id 被忽略；`committed_block_ids`/`committed_token_ids`/`staging_cells` 排序去重。
  - 注意：一个逻辑 4-token block 若跨 base 或含树节点，会拆成 committed token 与祖先 staging cell；
    这正是现有 block-id 形式 sparse GQA 无法消费、需要树感知 GQA 的原因（§3.1）。
- `qsa_tree16_selection_cells(selection)`：规范顺序 = committed tokens 升序（整块先按块、再零散
  token）+ staging cells 升序（best-first 保证祖先列递增 ⇒ 即 root..node 链顺序）。
- `qsa_tree16_dense_cells(plan, node)`：`[0, base)` + 全部祖先 staging cells（chain 顺序）。
- Host FP32 参考（非设备 BF16 路径）：
  `QsaTree16ReferenceInputs {plan,node,query,gate,committed_k/v,staging_k/v,head_dim,q_heads,kv_heads,score_scale}`，
  布局 `query/gate/out = [q_heads][head_dim]`、`committed_k/v = [base][kv_heads][head_dim]`、
  `staging_k/v = [columns][kv_heads][head_dim]`；`qsa_tree16_reference_attention_cells(in, cells, out)`
  按 cells 顺序做点积 × scale（默认 `1/sqrt(head_dim)`）、稳定 softmax、加权 V、可选
  `sigmoid(gate)` 输出门；空 cells → 精确 0。`_dense` / `_sparse` / `_chain(chain_tokens)` 是便捷包装。
- Accept commit：
  `qsa_tree16_build_commit_plan(plan, path_columns, accepted_tokens, out)` 校验路径是
  root→node 的祖先链（`depth(path[k]) == k`、`path[k-1]` 是 `path[k]` 的深度 k-1 祖先、根为 0、
  唯一、`path[k] >= k` 保证原地安全），输出 `source_cells[k] = base + path[k]`、
  `destination_cells[k] = base + k`、`accepted_path_mask`。拒绝列不出现。
  `qsa_tree16_apply_commit(plan, cells, cell_bytes)` 在平坦 cell buffer 上按 k 升序 memmove
  模拟接受路径的 KV/index/tail 压缩（拒绝列不会进入 committed 前缀）。

### 1.2 为什么这样能保证“只从祖先链选块/注意”

- 对节点 u，indexer 在逻辑位置 `base+depth[u]` 上选块（与 chain 的候选块/tail 语义相同），
  但逻辑 token 经 `qsa_tree16_remap_selection` 只映射到 **u 的祖先列**的物理 staging cell；
  非祖先（兄弟/堂兄弟/其它深度）列的 cell 永远不会进入 u 的 `staging_cells`；同时提交前缀
  `[0, base)` 对所有节点可见。因此 selection/attention 的可见集合 = committed 前缀（按 QSA
  选中块 + tail）+ u 的完整祖先链。参考测试验证：
  - 单路径（chain tree）的 dense/sparse 参考输出与 chain 参考 **逐位相同**（相同 token 顺序与运算顺序）；
  - 兄弟节点：改动非祖先列的 staging K/V 不改变节点输出，改动祖先列才改变；
  - accept commit：只把 path 列搬到 `base+k`，拒绝列不进入 committed 前缀，原地安全。

## 2. `qsa_mix` 守卫（`src/models/qwen3_8_flash/execution/qsa_layer.cpp`）

- `qsa_mix` 首个参数 `Phase` 改为命名 `Phase ph`；在 `width/batch/T` 校验之后新增：
  ```
  if (ph == Phase::Verify && tree16_attention_ != nullptr && active_sequence_batch_ != 0) {
      // 校验 Tree16AttentionBinding: rows != null, batch/columns == active_sequence_*,
      // columns*batch == T, columns in [1, kQsaTree16MaxColumns]
      // static_assert(!qsa_tree16_device_ready)
      throw std::logic_error("qsa_mix: Tree-16 QSA tree-aware verify is not implemented on device yet ...");
  }
  ```
- 该分支只在 **binding 已设置**（`TextContext::set_tree16_attention` 由 dflash-tree 的
  `target_verification.cpp` 在 `tree_forward` 非空时绑定）时进入。当前 gate 对带 indexed attention 的模型
  返回 `IndexedAttention`，binding 不会被设置，因此默认/chain 路径逐位不变；链矩形（dense tree 或普通
  verify）继续走原 `qsa_mix` 逻辑（未改 prepare/indexer/GQA 任何代码）。
- 守卫选 `throw` 而不是静默回落 chain：带 tree binding 的 QSA 若走 position-causal chain 路径，会把中间节点
  按 `base+depth` 写进持久 KV/index/tail（同深度兄弟互相覆盖），并且 sparse GQA 会让兄弟互相可见，属于
  静默错误；fail loud 让 gate 必须保持 blocked。

## 3. 剩余接口（精确；由 dflash-tree/task-53 或下一轮实现）

### 3.1 设备 ops（新文件建议 `src/ops/softmax_attention/qsa/qsa_tree16_ops.{h,cu}`）

1. **树感知 staging/prepare**（`qsa_tree16_prepare_stage`）：对每个 verify 行、每个 QSA layer：
   - 输入：`projected`（Q/K/V + index_query/index_key 原始投影）、prepare 参数（q/k norm、index norm、
     RoPE）、每节点 `rope_positions[u]`（= base_rope + depth）、物理 cell 映射 `base + u`、行表号；
   - 输出（VRAM scratch，按 lane/layer 分区，**不触碰** 持久 `main_cache`/`index_cache`/`tail`）：
     * 每节点归一化+RoPE 后的 K/V（写到 staging cell `base+u` 的 KV 槽；需支持当前 storage：
       BF16 与非 streamed 的 rk4v4；streamed 模式需明确 scratch 的布局/解码方式）；
     * 每节点 index leaf key（`[128]` BF16/q8/q4/fp8，按配置）与 coarse superblock（若开启；块由 4 个
       逻辑 cell 组成时，跨 base/混合祖先的块需要按节点祖先链单独聚合，**不能**直接用持久 index plane 的
       块布局）；
     * 每节点 raw tail records（`records.raw_keys`/`rope_positions` 已产生；需在 scratch 保存到 accept，
       用于 tail commit）；
     * 每节点 tail 状态快照（`QsaTailStateView` 语义：`raw_keys[128,3,S]` + `first_rope[3,S]`，S 为每节点
       临时 slot；或从 scratch raw records 在 accept 时重算）。
   - 复用现有 `qsa_prepare`/`qsa_prepare_streamed` 的算术（norm/RoPE）但写地址改为 scratch staging cell；
     不要把树列写到 `positions = base+depth` 的持久槽（会与兄弟冲突）。
2. **树感知 indexer 选择**（`qsa_tree16_select`）：对每个节点 u 在其逻辑位置
   `p = base + depth[u]`、候选块 `C = floor((p+1)/4)` 上算 top-K（与 `qsa_indexer` 的分数公式一致），
   但候选索引值来自：committed 前缀 index leaf（`< base`）与 scratch 中祖先链 index keys；
   输出可直接用现有 `QsaBlockSelection`（按逻辑位置解释的 block ids），随后 host/设备调用
   `qsa_tree16_remap_selection` 的等价算法得到显式 cell 选择（committed blocks + committed tokens +
   ancestor staging cells）。**关键**：跨 base 的 4-token 逻辑块与“祖先 cell 不连续”的问题必须在
   选择结果里显式拆开（参考实现已给出确切集合）。
3. **树感知 sparse GQA**（`qsa_tree16_gqa`）：对每个节点 u、每个 query head，对可见集合
   `committed selected blocks ∪ committed tail tokens ∪ ancestor staging cells`（见
   `QsaTree16SelectionPlan`）做 softmax attention + sigmoid output gate（与 `qsa_sparse_gqa` 数学一致，
   但寻址是显式 cell 列表，不是“block ids + [4C,p+1) 尾部”）。必须支持当前 QSA KV storage：
   - 先做 BF16 paged（与 `qsa_sparse_gqa` 默认 profile 一致）与 rk4v4（`NINFER_QSA_SPARSE_GQA_QUANT_KV`/
     streamed）；streamed 模式要从 `KvStreamHostTier`/device slots 读 staging 与 committed blocks（或
     要求 tree verify 期间 QSA 为 device-resident/非 streamed，并把该限制写进 gate）。
   - 可选 dense masked 变体（对 committed 前缀全量 + 祖先 cells，用于 `NINFER_QSA_FORCE_FULL` 参考臂）。
4. **接受路径 commit op**（`qsa_tree16_commit_path`）：输入 `QsaTree16CommitPlan`（base、path columns、
   accepted tokens），把 scratch 中 `base+path[k]` 的以下平面搬到持久 authority 的 `base+k`（k 递增，
   原地安全；拒绝列不写入）：
   - K/V（paged `PagedKVBatchLayerView` 的 K/V/scale 平面；streamed：host tier block/slot、device slot、
     index leaf/coarse 平面与 tail）；
   - index leaf keys（q8/q4/fp8/BF16）与 coarse superblock（按 4-token 块重新聚合）；
   - raw index-key tail state（`QsaTailStateView`，覆盖 `first_rope` 等）；
   - 若 tree verify 用 streamed host tier：还要按 accepted 路径更新 `KvStreamHostTier` 的窗口/slot table
     （类似现有 `qsa_prepare_streamed` 的写入路径，但只写 accepted 前缀；可复用 `write_backing_block`/
     pin 逻辑或新增 compact op），并保持 `slot_misses`/统计不变。
   - 该 op 可以在 draft.cpp `target_accept` 之后调用（draft.cpp 需保留 per-lane QSA scratch + raw records
     到 accept；dflash-tree 已确认本轮不接，下一轮加）。

### 3.2 Binding / scratch / budget 接口

- **`Tree16AttentionBinding` 缺少 host 可见的 per-row live T 与 base position**：`rows[u].valid_nodes`
  是 device `I32[1]`；`qsa_mix` host 侧要用 `QsaTree16Plan` 需要 host T（以及 `base_position` = 该行
  `cache_positions[0]`，后者可从 `cache_positions` 的 device 指针读回或在 frame 里给 host 值）。
  建议 dflash-tree 在 `Tree16AttentionRow` 增加 `std::int32_t live_nodes`（host 值，= frame.T）与
  `std::int32_t base_position`（host 值，= cache_positions[0]），或让 `qsa_mix` 只读 device
  `valid_nodes`/`cache_positions`（tree verify 是 eager-only，允许一次 D2H，但会引入同步；优先 host 字段）。
  `columns`（= tb.columns）与 `batch` 已有。
- **QSA tree scratch 几何**（dflash-tree 的 `tree16_state.h`/`PackDrafter::ensure_tree16_scratch`）：
  现有 dense 预算仅 `head_dim*kv_heads*4`/token/layer（K BF16 + V FP16）。QSA 需另加 per-lane/layer：
  - KV staging：`columns × (head_dim × kv_heads × sizeof(K) + same V)`；BF16 时 16×256×2×2×2 B =
    16 KiB/layer（K+V 各 1 KiB/token）；rk4v4/streamed 更小或按实际 block 布局；
  - index leaf staging：`columns × (128 × index_key_bytes)`（q8: 2 KiB/layer）；
  - raw tail records：`columns × (128 × 2 B)` = 4 KiB/layer（+ 每节点 tail 快照 `3×128×2 B` +
    first_rope 3×4 B）；
  - 参考量级（35B：40 层、8 lanes、16 列、BF16 KV+q8 index）：KV ≈10.5 MiB + index ≈0.64 MiB +
    tail ≈1.3 MiB ≈ **12.5 MiB VRAM**（全部 scratch，不写 host/SSD），仍在 dense 16 列 70.66 MiB 上限内；
    但需在 `plan_tree16_state`/`tree16_tier_request` 中显式加入 QSA 区域（不能挤占 1300 MiB 空闲带）。
- **Gate**（`execution/tree16_verify.h`，dflash-tree）：保持 `indexed_attention_present →
  IndexedAttention`；当 `qsa_tree16_device_ready` 为 true 且 QSA 不支持当前 KV storage/streamed 配置时，
  增加 `QsaTreeStorageUnsupported` 或沿用 `KvStorageUnsupported`；QSA 就绪后 gate 只在
  QSA KV storage 与 tree 设备路径匹配时允许 indexed tree。`tree16_round_readiness` 的
  `indexed_attention_present` 也要同步。

### 3.3 集成顺序建议（下一轮）

1. dflash-tree 加 host 字段（live T/base）与 QSA scratch 几何/budget；
2. 本任务（或专任务）实现 §3.1 的三个设备 ops（先 BF16 非 streamed 可运行子集：staging prepare →
   逻辑选择+remap → 显式 cell GQA），host 参考 `qsa_tree16.h` 作为 golden；
3. dflash-tree 在 draft.cpp 保留 QSA scratch/raw records，accept 后调用 `qsa_tree16_commit_path`
   （用 `QsaTree16CommitPlan`）；
4. gate 打开 indexed tree（`qsa_tree16_device_ready=true` + storage 检查），GPU 端到端单路径/树形 parity
   与链对比；默认仍 OFF（`NINFER_DF2_TREE16_CAL`），chain/T1/T2 逐位不变。

## 4. 测试 / 编译检查（本任务已跑，host-only）

- 新增 `tests/ops/softmax_attention/qsa/test_qsa_tree16.cpp`（注册为 `ninfer_qsa_tree16_test`，见
  `tests/ops/softmax_attention/qsa/tests.cmake`）：
  - frame 校验（columns/T/base/capacity/可见掩码/传递性/父一致/cache+rope 位置）；
  - chain/staging plan（depth、逻辑位置、candidate blocks、tail、chain_columns、物理 cell）；
  - selection remap（整块 committed、跨 base 的 straddling block、tail、append ancestors、兄弟隔离、
    无效/重复 id 忽略）；
  - reference attention：单路径 dense==chain（逐位）、sparse==direct cells（逐位，含 straddle）、
    output gate、兄弟隔离（改非祖先列不变、改祖先列变）、空 cells→0；
  - commit plan：accepted path 校验（根/深度/父子/重复/越界/空路径）、source/dest cells、原地 apply
    （仅 accepted path 进入 base..base+n_keep-1，拒绝列不进入，prefix/后面的 cell 不动）。
  - 独立 g++（`-std=c++20 -O2 -Wall -Wextra -I <repo>/src`）编译并运行：
    `OK qsa_tree16 (frame validation; chain/staging plan; selection remap + ancestor append; dense/sparse chain-consistency + sibling isolation; accept commit plan in place; device_ready=false)`，
    exit 0。
- `qsa_layer.cpp` g++ `-std=c++20 -fsyntax-only -Wall -Wextra`（含 `-I src -I include -I third_party -I
  <CUDA include>`）exit 0（仅 CUDA 头 `__cdecl redefined` 既有警告）。
- 既有 QSA host 测试复跑通过：`test_qsa_tier_policy`、`test_qsa_kv_stream_pin_fallback`、
  `test_qsa_kv_stream_chunk_plan`、`test_qsa_rk4v4_i8`（均 exit 0）。
- 未运行 GPU（设备 ops 尚不存在，无法做 GPU parity）；未跑项目构建/nvcc。

## 5. 改动文件

- 新：`src/ops/softmax_attention/qsa/qsa_tree16.h`（host planner/reference/commit plan，
  `qsa_tree16_device_ready=false`）。
- 改：`src/models/qwen3_8_flash/execution/qsa_layer.cpp`（include + `Phase ph` 命名 + Verify tree binding
  守卫/明确 `logic_error`；其余未动）。
- 新：`tests/ops/softmax_attention/qsa/test_qsa_tree16.cpp`；`tests/ops/softmax_attention/qsa/tests.cmake`
  注册 `ninfer_qsa_tree16_test`。
- 新：本文件。
- 未改：`text.cpp`/`text.h`/`draft.cpp`/`target_verification.cpp`/`execution_context.h`/`tree16_*.h`
  （dflash-tree）、`qsa_stream_runtime.*`、原有 QSA prepare/indexer/GQA ops、`model_instance`/`program`/
  `engine`、`controller_recipe.h`、`build-win`/`release`/live。

## 6. Lead round 8 GPU 验证（task-66 streamed QSA Tree-16，2027-01-01）

- **实现摘要**（qsa-prompt，marker `qsa_tree16_streamed_device_ready=true`）：
  - Verify：QSA-owned shadow paged cache 覆盖每行 logical pages 0..ppr-1（ppr=ceil(4S/64)=32，
    rk4v4 ≈13.5 MiB / BF16 ≈34.3 MiB @8 lanes/40 layers/16 cols）；`qsa_tree16_stream_copy_prefix`
    从 stream authority 读前缀（tiered host：chunked `pin_blocks` ≤ window/2 →
    `window_device_base()`+`device_slot_table()`，每 chunk `record_window_release`；非 tiered：
    `host->device_view()`；device-resident：`state->slots()`）；`ops::qsa_prepare` 在 shadow 上
    stage `base..base+width-1` + raw records/rope；gather 到每行 column scratch；masked dense tree
    GQA 用 shadow 作前缀（BF16 `df2_tree16_attention_masked_bf16` / rk4v4
    `qsa_tree16_attention_masked_rk4v4`）+ sigmoid gate + output projection。verify 不写任何持久
    stream/index/tail。
  - Accept：`qsa_stream_tree_commit(runtime, layer, args, stream)`（`state/qsa_stream_runtime.cpp`）
    — D2H base/count/table rows；tiered 目标 4-token block pin + `mark_dirty_global`；KV 写 stream
    4-token block 布局（rk4v4 272-B staged cell 原样拷；BF16 每行 column scratch K BF16 / V FP16），
    host authority + device-slot write-through；只覆盖 accepted token（straddling block 前缀保留）；
    index leaf/coarse（Q8 默认；跨 base superblock 用 leaf-mean 回退）+ tail 状态；tiered
    `record_window_release`。
- **GPU 实测（build-win，262K/C8/rk4v4/q4native DFlash2 d12 + 262K recipe 自动开图）**：
  - short greedy（frontier+width ≤ 4*S）：`[qsa-tree16] layer=0..9 columns=13 batch=1 base0=42
    live0=13 mode=rk4v4-streamed-dense-equivalent`（2 轮 ×10 层 =20 行）；
    `stream_commit_kv layer=.. storage=rk4v4 columns=13 batch=1` 20 行、
    `stream_commit_index_tail layer=.. bits=8 coarse=1 columns=13 batch=1` 20 行；accept count=11/8；
    0 error。
  - long greedy（2328 prompt tokens > 4*S）：无 `[qsa-tree16]`、captured chain 回放，HTTP 200；
    short non-greedy：captured chain，HTTP 200。即超子集安全退化到 chain，不误入 tree。
  - 开图：Finish family captured（`batch_profiles=1 profiles=6`），tree-eligible 轮 `graph=0`
    （eager Finish bypass），其余轮 `graph=1`（captured 回放）。
- **CLI 对照**：streamed 262K/rk4v4 tree vs chain 24 greedy ids 首差 index 22（6558 vs 8722 near-tie
  翻转，与第 7 轮非 streamed rk4v4 tree 首差 22 相同）；bf16 非 streamed tree 24/24 与 chain 一致。
- **门禁**：`tools/gates/tree16_graph_serve_gate.py` PASS（report 留档
  `.temp/round8-gpu/tree16-graph-gate/`）；host `ninfer_qsa_tree16_test` OK（含 streamed ready）。
- **边界**：dense-equivalent 子集（base+live_T ≤ 4*S，S=512 → ≤2048 tokens）；长前缀不适用；eager
  only（captured 轮 chain）；all-attention-layers-indexed 布局；coarse superblock 跨 base 的
  leaf-mean 回退与 chain raw-pooled 存在已知差异；BF16 streamed 未在 GPU 单独跑（同逻辑由
  rk4v4 streamed 与 bf16 非 streamed 覆盖，host/编译通过）。
