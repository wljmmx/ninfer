# Tree-16 QSA tree-aware verify（indexed attention）— task-52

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

## 0. 结论（诚实状态）

| 项 | 状态 |
|---|---|
| QSA tree-aware 的 host 规划/参考/接受路径提交计划（祖先链、物理 staging cell、逻辑选择→物理 cell 重映射、append ancestors、dense/sparse 参考 attention、accept commit plan） | **已实现并有 host 测试**：`src/ops/softmax_attention/qsa/qsa_tree16.h` + `tests/.../test_qsa_tree16.cpp`（`ninfer_qsa_tree16_test`，PASS） |
| `qsa_mix` Verify 阶段的 tree binding 守卫/接口点 | **已实现**：绑定不匹配抛 `logic_error`；绑定合法但设备路径未就绪时抛明确的 `logic_error`（`qsa_tree16_device_ready == false`）。见 §2 |
| QSA tree-masked indexer selection / sparse GQA 的**设备 kernel** | **未实现**（本轮最大缺口）。ninfer 现有 `qsa_indexer*` / `qsa_sparse_gqa*` 都是 position-causal、block-id 寻址，无法表达“每个节点只看祖先 cell”；`strata/kernels/tree_verify_kernels.hpp` 的 `qsa_tree_*` 声明在 ninfer 没有实现。见 §3.1 |
| 中间节点只写 QSA 临时 slots/scratch、不写持久 KV/index/tail | **规划/契约已定**（物理 cell = base+column 的 scratch 布局）；设备 staging/scratch 分配与写入未实现，见 §3.2 |
| accept 后只提交 accepted path 的 QSA KV/index leaf/coarse/tail | **host commit plan + 原地 apply 参考已实现**（`qsa_tree16_build_commit_plan` / `qsa_tree16_apply_commit`）；dflash-tree 确认本轮不需 draft.cpp 接 QSA commit；设备路径提交 op 未实现，见 §3.3 |
| Gate `IndexedAttention` | **保持 chain 回退**（`qsa_tree16_device_ready == false`）；直到设备 ops 落地才可改 gate |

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
