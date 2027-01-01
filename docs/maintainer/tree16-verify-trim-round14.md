# Tree-16 verify 矩形 trim（Round 14, task-87）

工作树：`H:\TeleAgentWorks\perf-regress`（HEAD `d51a2539f` 起；与 ada-gdn task-88、qsa-prompt task-89
并行改动同树；未 commit、未跑 GPU、未做 MSVC 构建——lead 同步到 `H:\repo-current` 构建并跑 GPU A/B）。

目标：`NINFER_DF2_TREE16_TRIM`（opt-in，默认 off）在 CAL tree 路径 + EV 开启、`batch == 1`、EV 选出
`2 <= T < width = k + 1` 且非线性前缀回退时，把 Finish 的 target verify 矩形列数从 `width` 裁到
`W = T`，让 RMSNorm/投影/MLP/GDN projection/QSA verify/logits 等 width-wide 工作按 W 缩小；其余所有
路径（trim off、CAL/EV off、batch>1、T==width、EV 链回退、chain verifier）保持现有 `width = k+1`
行为逐位不变。默认值（CAL/EV/SINK）均未改动。

## 1. 改动文件（本 task）

- `src/ops/dflash2/dflash2_tree16.h`
  - `df2_tree16_trim_value_enabled(value)` / `df2_tree16_trim_enabled()`：读
    `NINFER_DF2_TREE16_TRIM`，默认 off，truthy `1/on/true`（与 EV 解析一致，`0/false/off/no` 为 off），
    进程内 static 缓存。
  - `df2_tree16_trim_rect_width(trim_on, cal_on, ev_on, batch_size, width, ev_nodes, linear_prefix)`：
    仅当 `trim_on && cal_on && ev_on && batch_size == 1 && !linear_prefix && 2 <= ev_nodes < width`
    时返回 `T`，否则返回 `width`。
- `src/ops/dflash2/pack_drafter.h`：仅注释（task-87：trim 轮 `max_columns = node_limit = T`）。
  `pack_drafter.cu` / `dflash2_tree16.cu` **无需改动**：现有 `build_tree16_verify_frame` 已按
  `columns = max_columns`、`slots = min(node_limit, tree_nodes_, columns)` 写 frame，传
  `max_columns = T, node_limit = T` 即得 `frame.columns = T、valid_nodes = T`、无 inert tail。
- `src/models/common/text_arch/execution/tree16_verify.h`
  - 新增 host helper `tree16_frame_columns_allowed(frame_columns, width, trim_round, batch_size)`：
    `frame_columns == width` 总是允许；trim 轮（trim+EV+CAL）且 `batch == 1`、`2 <= frame_columns < width`
    也允许（此时 `frame.columns` 即本轮 W）；其余拒绝。
- `src/models/common/text_arch/execution/draft.cpp`
  - `propose_dflash2_pack(...)` 把 `batch` 传给 `propose_dflash2_pack_one(...)`。
  - `propose_dflash2_pack_one`：EV 选宽后计算
    `tree16_rect_width = df2_tree16_trim_rect_width(trim_on, cal_on, ev_on, tree16_batch, k+1,
    tree16_have_plan ? tree16_verify_nodes : k+1, tree16_ev_chain)`，并调用
    `build_tree16_verify_frame(..., max_columns = tree16_rect_width, node_limit = tree16_verify_nodes)`。
    trim 轮两者都等于 EV 的 T；非 trim 轮仍为 `max_columns = width`、`node_limit = EV 宽度`（inert tail）。
    PROBE 行尾部追加 `trim=<rect width>`（旧字段前缀不变）。EV 读 plan 失败（`tree16_have_plan == false`）
    时回退 `width`，不会 trim。
  - Finish：
    - 新增 `std::int32_t tree_verify_width = width;`（本轮 verify 矩形宽；chain/回退保持 width）。
    - `facts.plan_fits` 的 frame 检查改用 `tree16_frame_columns_allowed(frame.columns, width,
      tree16_trim_round, batch_size)`；`tree16_trim_round = trim_enabled && ev_enabled && cal_enabled`。
      frame 被接受不等于已 trim：只有 `tree_ready.active && ensure_tree16_scratch` 成功后才设
      `tree_verify_width = (batch_size == 1 && !tree_frames.empty()) ? tree_frames[0].columns : width`。
      门禁/scratch 失败走原 chain 路径，`tree_verify_width` 仍为 width，矩形不裁小。
    - 活跃 tree staging 全部改用 `tree_verify_width`：parents 读回大小/行 stride、live clamp 上限、
      frame ids/positions/rope 的 D2D copy 长度（目标行偏移仍按容量 `row * width`，trim 只可能 batch=1
      第 0 行偏移 0）、`Tree16VerifyRow.columns = tree_verify_width`；KV scratch（`tree_kv_layer_stride_bytes`、
      `ensure_tree16_scratch(..., width, ...)`）仍按容量 width（T ≤ width，前 T 列写入，层 stride 不变）。
      `valid_columns` device 仍 H2D = live（trim 时 live = valid_nodes = T = W）；`tree16_ev_note_tree_round`
      记录 live = T（observe 语义不变）。
    - 构建 `TargetVerifyFrameView` 前定义 `tree_columns = tree_verify_width`、`tree_trim_active =
      !tree_forward_rows.empty() && tree_columns < width`，并取矩形视图（非 trim 时就是原张量）：
      `verify_ids/target_positions/target_rope` slice dim0 [0,W)；`target_hidden/target_logits`
      slice dim1 [0,W)；`target_tokens/licensed_tokens` slice dim0 [0,W)。`Tensor::is_contiguous` 忽略
      长度为 1 的维度，这些 {W,1} / {hidden,W,1} 视图保持容量 stride 但为 contiguous，`view({...})`
      （text.cpp `ids.view({columns})` 等）可用。`verify` 的 ids/cache_positions/rope_positions/
      target_hidden/target_logits/target_tokens/licensed_tokens 绑定这些视图；`mask_positions` 保持
      k+1（text.cpp 取 `min(width=W, mask_positions)=W`）；`valid_columns` 值 = W。
    - accept/commit 段（`if (!tree_forward_rows.empty())`）：`tree_path/tree_emitted` 分配 `{W, batch}`；
      `df2_tree16_accept_greedy` 的 target/tokens/columns 参数、probe 读回与循环、KV commit
      `df2_tree16_commit_kv_bf16(..., columns = W)`、GDN commit path 行 stride、QSA rk4v4/index-tail
      path（batch=1 行 0 起始）、`QsaStreamTreeCommitArgs.columns = W` 全部用 `tree_columns`。
      host egress `licensed_tokens` 行 0 写 [0, W)（行 0 偏移 0），counts/accepted 不变。
    - 未改 `decode.cpp`：完成阶段 host ingress/egress 宽度 stride 仍是 `width = k+1`；batch=1 行 0
      偏移 0，`count_i <= width`/`row_tokens = licensed_tokens + row*width`/`tree16_ev_observe_round`
      均不变；`tree16_eager_round` 预检仍用 width 做 QSA subset 上限（保守）。
- `src/models/common/text_arch/execution/text.cpp`（仅 `DFlashFeatureSink`，隐藏 width 假设所在地）
  - `begin(value)`：batch 模式允许源矩形宽度 = 完整 `batch_width * batch_size`，或 trim 情形
    `batch_size == 1 && 2 <= value.ne[1] < batch_width`；`active_tokens = value.ne[1]`。
  - `capture_layer(...)`：源宽度等于完整矩形时走原 `scatter_bf16_batch` 路径（逐位不变）；trim 时
    源为 `view({D,W,1})`，目标仍是 `pending_features` 的 `[D, batch_width, capacity]` 切片，但构造
    保留原 `nb` 的视图并令 `ne[1]=W, ne[2]=1` 后调用同一个 `scatter_bf16_batch`（wrapper 校验
    `destination.ne[1]==source.ne[1]`，kernel 实际使用 `nb` 的列/行 stride）→ 只把源矩形 [0,W) 列
    写入该 lane 的 pending_features 行；`valid_columns = live = W`。与未 trim 的 EV tree 轮（源
    宽度 width、`valid_columns = live = T`）写入的前 T 列内容一致；尾部列 [W,width) 两者都不写。
  - `capture_positions(...)`：batch 模式接受完整 `source.ne[0] == batch_width`，或 trim
    `batch_size == 1 && source.ne[1] == 1 && source.ne[0] == active_tokens`（trim cache_positions
    视图 {W,1}）。
  - 其余 `target_verify_batch_impl`/PLE/GDN/attention 路径已按 `ids.ne[0]` 动态取 width：trim 时
    width = W，`tree_ple` 检查 `binding.columns == width == W`、PLE window tokens/valid=W、
    GDN `tree16_gdn_plan_row(..., width = W)` + `tree16_gdn_verify(tree.columns = W)`。
- `src/models/common/text_arch/program/speculative/target_verification.cpp`：**无需改动**。tree accept
  已用 `frame.licensed_tokens.ne[0]` 作为 columns（trim 视图 ne[0]=W），并要求 `target_tokens.ne[0]`、
  `target_hidden.ne[1] == columns`、`target_hidden.ne[2] == rows`——trim 视图满足；`tree_binding.columns =
  frame.tree_forward[0].columns = W`；`df2_tree16_gather_hidden_bf16` 用 `target_hidden.ne[0]/columns=W`
  （列 stride 实际是 hidden，行 0 指针不变）；PLE `commit_verify_path(path, counts)` 用 W 行 path。
- `tests/ops/dflash2/test_tree16_trim.cpp`（新增）+ `tests/ops/dflash2/tests.cmake` 注册
  `ninfer_tree16_trim_test`。

未触碰：`qsa_layer.cpp`、`qsa_tree16*`、`qsa_stream_runtime*`、`tree16_gdn*`、`gdn_replay*`、
`round_buffers*`（由 ada-gdn task-88 / qsa-prompt task-89 负责，已同树落地并与本调用点对齐：
GDN 接受 `spec.width >= tree.columns && batch == 1`；QSA scratch 按 active W 容量复用、`info.columns=W`、
`QsaStreamTreeCommitArgs.columns=W`）。`decode.cpp`、`pack_drafter.cu`、`dflash2_tree16.cu` 无改动。

## 2. 与并行 owner 的契约/配合点

- **ada-gdn（task-88）**：`tree16_gdn_verify` 需接受 `spec.width = k+1 > tree.columns = W` 且
  `batch == 1`（record layer 按 [0,W) 切片、原 strides）；`tree16_gdn_commit_path` 需接受
  `licensed_count <= W <= spec.width`，fold 按 spec.width 行 stride 读 path/records。已核对
  `tree16_gdn.cpp` 新校验 `tree16_gdn_record_trim_allowed`/`tree16_gdn_trim_record_layer`/
  `tree16_gdn_commit_extent_allowed`，与 draft.cpp 传参（`width = tree_columns`、path stride W、
  commit rows batch=1）一致。
- **qsa-prompt（task-89）**：QSA tree verify 的 `width = active_sequence_width_ = ids.ne[0] = W`；
  `valid_columns` device 值必须 = W（draft 已写 live = T = W）；`qsa_tree16_acquire_scratch` 按 active W
  容量复用；`qsa_stream_tree_commit` 的 `args.columns = W`、path 行 stride W（batch=1 行 0 即 path[k]）；
  KV scratch 层 stride 仍按容量 width。已核对 docs 与调用点一致。
- **lead**：`decode.cpp` 未改；`gdn_replay*`/`round_buffers*` 未改。需同步并构建的文件（本 task）：
  `src/ops/dflash2/dflash2_tree16.h`、`src/ops/dflash2/pack_drafter.h`、
  `src/models/common/text_arch/execution/tree16_verify.h`、
  `src/models/common/text_arch/execution/draft.cpp`、
  `src/models/common/text_arch/execution/text.cpp`、
  `tests/ops/dflash2/test_tree16_trim.cpp`、`tests/ops/dflash2/tests.cmake`、
  `docs/maintainer/tree16-verify-trim-round14.md`（另加 ada-gdn/qsa-prompt 的 tree16_gdn.*、
  qsa_*、replay.cpp、test_qsa_tree16.cpp、test_tree16_gdn.cpp、test_gdn_replay_records.cpp 等）。

## 3. 默认不变 / batch=1 限制 / 未覆盖风险

- `NINFER_DF2_TREE16_TRIM` 默认 off；`NINFER_DF2_TREE16_CAL`、`_EV`、`_SINK` 默认不变，
  `kTree16CalAutoDefaultOn` 仍 false。trim off 或 EV/CAL off/batch>1/T==width/线性回退时矩形与旧版
  逐位相同（新增只有 host bool 判定与现有路径同样的视图别名）。
- 仅 `batch == 1`：多行 batch 各行 EV T 可不同，本轮不 trim（保持 width），留待后续任务。
- trim 的收益依赖 target verify 随 W 列缩放：text_arch 各层输入 `x`/hidden 列数为 `columns = W*batch`，
  logits/target_tokens 矩形 W 列，QSA/GDN/PLE/attention 均按 W 绑定；draft（Forward pack）不变。
- GDN replay record 平面仍按容量 `spec.width = k+1` 分配；tree16_gdn 侧写/读前 W 列（batch=1），
  尾部列 [W,width) 保持旧值（不参与 fold，licensed_count ≤ W）。
- `pending_features`（DFlashFeatureSink）尾部列 [W,width) 在 trim 与非 trim tree 轮都未被 scatter
  写入；下一轮 `prepare_ragged_prefix` 只取 count=accepted+1 ≤ W 列。如未来 tree 轮允许 count > W
  或非 tree 轮混用，需要额外清理尾部（当前不受影响）。
- QSA host metadata（`host_cache_positions/host_valid_columns/host_table_rows`）仅 captured body 使用；
  trim 轮是 eager tree 轮（Finish bypass capture），不走该分支；未搬运 host 镜像到 W。若未来允许
  trim 轮捕获化，需要同步裁剪这些 host 镜像。
- `tree_forward_rows[].columns = W`、`Tree16AttentionBinding.columns = W`、parents host stride W、
  GDN plan width W、KV commit columns W；`tree_kv_layer_stride_bytes` 与 scratch 仍为容量 width。
- 未跑 GPU / 未 MSVC 构建；GPU 数值一致性（accepted counts、输出 tokens、KV/GDN/QSA/PLE 状态与
  非 trim tree 轮应一致，仅速度不同）由 lead A/B 验证。

## 4. 测试

- 新增 `tests/ops/dflash2/test_tree16_trim.cpp`：
  - trim env 解析（null/空/0/false/OFF/no 为 off；1/on/true 为 on）；
  - `df2_tree16_trim_rect_width` 全表：CAL+EV+trim+batch=1 且 2<=T<width → T（逐 T 验证）；trim/CAL/EV
    任一 off、batch=2/8、T=0/1/width/width+1/17、linear-prefix 回退均返回 width；k=7 width=8 的
    T=6→6、T=8→8；
  - `tree16_frame_columns_allowed`：非 trim 仅接受 frame.columns==width；trim 轮 batch=1 接受
    2<=columns<width；拒绝 columns=0/1/14、batch>1、非 trim 窄 frame；
  - 裁剪 frame：`build_tree16_verify_frame(plan, max_columns=T=5, ...)` → columns=5、T=5、无 inert
    tail，ids/cache/RoPE/visible 与 plan 一致、ancestor 可见性保持、列>=T 不可见；同 plan 用
    max_columns=8 时仍保留 inert tail（非 trim 行为不变）；
  - accept 边界（active_T = W = T）：线性链 T=5 全匹配 → accepted=4（T-1）、licensed_count=5（W）、
    path 0..4、commit_positions=base+k、emitted 取 target；分支树 T=4 → path 0→1→3、accepted=2、
    licensed=3，节点 5（在 [0,T) 外）不被跟随；根 target 指向孙节点时只 license anchor（accepted=0）。
- g++ 13.3 host（`-std=c++20 -O2 -Wall -Wextra -I src -I src/ops/dflash2 -I include -I <CUDA include>`）：
  - `test_tree16_trim`: **OK**（trim env, W=T rect rule, frame-columns gate, trimmed frame geometry,
    accept boundaries）。
  - 回归：`test_tree16_ev_width` OK（含 observe feedback）；`test_tree16_state` OK（1,078,454 checks）；
    `test_tree16_verify_frame` OK；`test_tree16_plan` OK；`test_tree16_tail_sink` OK。
  - `git diff --check` clean（仅 LF/CRLF 提示）。
- MSVC/nvcc 目标 obj、`ninfer_tree16_trim_test` 目标与 `ninfer-serve.exe` 未在本 task 构建（lead 同步
  后构建；需重编 `draft.cpp.obj`、`text.cpp.obj`、`ninfer_tree16_trim_test`、`ninfer-serve.exe`）。
- 未跑 GPU。

## 5. GPU A/B 建议（lead）

环境同 round 12/13：262K/C8/rk4v4（或 1-state 配置），`--prefill-chunk 4096`，
`--spec dflash2 --draft-tokens 12`（或 7），fresh serve，clean `NINFER_*`，短 greedy 42/128 + 7K/64K。

- **A 链基线**：CAL 未设或 `=0`（EV/TRIM 任意）→ ref d12 120.1 tok/s / 29.7%，d7 131.3 / 45.7%。
- **B Tree-16 EV 无 trim**：`NINFER_DF2_TREE16_CAL=1 NINFER_DF2_TREE16_EV=1`（TRIM 未设/0）→
  现有 EV 参考（round 11：101.6/23.1% d12，111.0/39.2% d7；observe 后 round 13 数值以 lead 实测为准）。
- **C Tree-16 EV + trim（新）**：`NINFER_DF2_TREE16_CAL=1 NINFER_DF2_TREE16_EV=1
  NINFER_DF2_TREE16_TRIM=1 NINFER_DF2_TREE16_PROBE=1` →
  期望 PROBE 行出现 `ev=T ... trim=W`（W=T<k+1），未 trim 轮 `trim=13`（k=12 时）；期望 d12/d7 短
  greedy 相对 B 明显加速（估算 T=8 时 verify width-wide 工作减 ~38%，整轮约 −15~20%，即 d7 111 向
  链 131 靠近、有 trim 后应接近或超过链），accept 率与 B 基本一致（权重/状态更新不变），7K/64K
  应不变（无 tree 轮）。检查：
  - `[tree16] accept row=0 count=.. path=.. tokens=..` 与 B 的 accepted counts/tokens 一致；
  - `[qsa-tree-t]`/`[tree16] observe ...` 日志中 columns=W；无 GDN `record plane`/QSA shape 错误；
  - 输出文本/token 与 B 一致（同 seed/greedy），KV/GDN/QSA/PLE 状态跨轮正确；
  - `NINFER_SPEC_ROUND_TIMING=1`/`NINFER_DFLASH_PHASE_TIMER` 对比 B/C 的 verify 段耗时。
- **D 调参**：`NINFER_DF2_TREE16_EV_MAXT=16`（更大 T）、`_BASE_MS/_STEP_MS/_GDN_MS/_HYST/_CAL`
  配合 observe；`NINFER_DF2_TREE16_TRIM=0` 关闭 trim 随时可回退。
- **负向**：TRIM=1 但 CAL 未设/0（仍链）；TRIM=1 CAL=1 EV=0（满宽树，无 trim）；非 greedy/grammar
  （链）；`--draft-tokens 7`（width=8，EV cap 8，T=8 不 trim → `trim=8`）与 d12（trim=W）。
- 1-state/ArenaCovered 配置下若短轮有 trim 收益，可与 round 13 的 137–150 tok/s 基线对比记录。

## 6. 残余/后续

- batch>1 trim：需要共同矩形宽 max T 与多行临时张量/egress 回写，本轮不做。
- trim 轮 read_tree16_plan D2H+sync 仍在（EV 既有）；后续可合并/去除。
- QSA host 镜像/`pending_features` 尾部清理仅在捕获化或 count>W 时需要考虑（当前不受影响）。
- 若 A/B 有效，再由 lead 决定是否翻转 CAL 默认（需同步 decode.cpp bypass 预检与 model_instance
  scratch 请求到 auto gate，另见 round 11/13 文档）；本 task 不改默认。
