# Round 14（2027-01-01）：Tree-16 verify 矩形 trim（opt-in，batch==1）实现与 GPU A/B

承接 round 13 残余项：Tree-16 的 verify 矩形在 EV 选出 T<width(k+1) 时仍按 width 列计算（[T,width)
为 inert tail）。本轮实现 opt-in 裁剪 `NINFER_DF2_TREE16_TRIM=1`：仅当 CAL tree 路径 + EV 同时启用、
`batch==1`（单活跃 lane）、EV 选 T 且 `2<=T<width`、非线性前缀链回退时，整个 Finish target verify
矩形列数裁为 **W=T**（frame.columns=T、valid_nodes=T、无 inert tail）；其余所有情况（batch>1、
T==width、EV/chain 回退、TRIM 未设/0、CAL off）逐位保持原 width=k+1 行为。

默认不变：Tree-16 off（`NINFER_DF2_TREE16_CAL` 未设=off）、EV off、TRIM off、SINK off、hybrid
Finish capture off；draft tokens k7、1-state guard ArenaCovered、wide on、controller auto。

## 1. 实现（三 owner 并行 + lead 集成）

### 1.1 核心路径（dflash-tree，task-87）
- `dflash2_tree16.h`：`df2_tree16_trim_enabled()`（NINFER_DF2_TREE16_TRIM，默认 off）与纯函数
  `df2_tree16_trim_rect_width(trim,cal,ev,batch,width,ev_nodes,linear_prefix)`。
- `draft.cpp` propose：trim 轮 `build_tree16_verify_frame(max_columns=W, node_limit=T)` →
  `vf_columns_=T`、`valid_nodes=T`；PROBE 行追加 `trim=<rect>`。
- `draft.cpp` Finish：`facts.plan_fits` 用 `tree16_frame_columns_allowed` 允许 trim 轮
  `2<=columns<width`；仅 `tree_ready.active && scratch_ok` 后设 `tree_verify_width=W`，门禁/scratch
  回退仍走 width。staging 的 parents/live clamp/ids·pos·rope D2D copy 长度与
  `Tree16VerifyRow.columns` 用 W；tree KV 层 stride 与容量仍按 width。
- `TargetVerifyFrameView` 用 batch==1 连续视图：verify_ids/cache_positions/rope、target_hidden、
  target_logits（dim1 [0,W)）、target_tokens、licensed_tokens（dim0 [0,W)）；host_valid 镜像 row0=W；
  device valid_columns=live=W（QSA prepare 的 valid 掩码）。
- accept/commit：tree_path/tree_emitted `{W,batch}`、`df2_tree16_accept_greedy` columns=W、KV commit
  columns=W、GDN commit path 行 stride=W、`QsaStreamTreeCommitArgs.columns=W`。
- `text.cpp`：仅 `DFlashFeatureSink` 隐藏的 width 假设（begin/capture_layer/capture_positions 接受
  trim 矩形 W，scatter 只写 pending_features 的 [0,W) 列，布局/stride 不变）。
- `pack_drafter.h` 仅注释；`target_verification.cpp`/`decode.cpp` 无需改动（accept columns 由
  `licensed_tokens.ne[0]` 推导=W；decode batch==1 行 0 偏移 0）。

### 1.2 GDN replay records（ada-gdn，task-88）
- `tree16_gdn.cpp/.h`：`tree16_gdn_record_trim_allowed(spec_width, columns, batch)` 允许
  `spec.width>=columns`，但 `spec.width!=columns` 仅 `batch==1`；`tree16_gdn_trim_record_layer`
  把 `records->layer()` 的 conv/key/value/gate 沿宽度轴切到 `[0,W)`（保留原指针/所有 nb stride；
  batch=1 时前 W 列地址与 full-width capture 完全一致）；commit extent helper 同界。
- `replay.cpp`：capture 包装增加 `batch>1` 时 record 平面必须密集 stride 的防御性检查（narrowed
  plane 仅 batch==1），**未改任何 kernel**。fold path 已按 `records.spec.width` 行宽与 `path[k]`
  寻址，`licensed_count<=W<=spec.width` 原生成立。

### 1.3 QSA tree verify / stream commit（qsa-prompt，task-89）
- `qsa_tree16.h`：新增纯 host `QsaTree16ScratchLayout` + `qsa_tree16_scratch_layout(...)`（原 acquire
  布局数学单一事实源）。
- `qsa_tree16_ops.cu` `qsa_tree16_acquire_scratch`：**容量复用** —— 按 `columns=16` 预留容量；仅
  存储/head 不兼容或容量不足时 `cudaFree+cudaMalloc`，否则复用同一分配并按 active W 重算全部 view
  偏移与 `holder.view.columns=W`（消除 EV 逐轮 W 变化导致的 cudaFree 同步抖动）；**未改 kernel**。
- `qsa_stream_runtime.*`、`qsa_layer.cpp`：核对后仅加注释；`qsa_tree16_stream_info().columns` 始终
  跟随 active W，`qsa_stream_tree_commit` 的 `args.columns=W` 校验与 meta cache（key 含 columns）、
  `count<=columns`、path `base+k` 自洽；paged/streamed commit kernel 均用 `scratch.columns=W`。

## 2. 测试 / 构建

- 构建（`H:\repo-current`，MSVC sm_89，`build-win`）：`ninfer-serve/ninfer/ninfer-perplexity/ninfer_bench`
  与全部 tree/gdn/qsa 测试 13:34:48–13:35:14 链接成功（exit 0）。
- Host/测试结果（全部 PASS）：
  - 新增 `ninfer_tree16_trim_test`：trim env、W=T 规则全表、frame-columns gate、trimmed frame
    columns=T/T=T/无 inert tail/visible 保持、accept 边界（线性 T=5→accepted=4/licensed=5/path
    0..4/commit base+k；分支 T=4→0→1→3 accepted=2 licensed=3；非子 target 只 license anchor）。
  - `ninfer_tree16_ev_width`、`tree16_state`（1,078,454）、`tree16_verify_frame`、`tree16_plan`、
    `tree16_tail_sink`、`tree16_round_cache`（65）、`qsa_tree16`（含新增 trimmed W<16 frame/plan/
    remap/reference/commit 与 scratch layout 容量复用前提）、`dflash2_finish_graph_hybrid`、
    `prefill_staging_policy`、`verify_host_leg_switch`、`gdn_replay_records`、GPU
    `gdn_replay_fold`（`OK gdn_replay_fold`）全部通过。

## 3. GPU A/B（短 greedy 42/128，clean env，fresh serve，`perf_round14_trim.py`）

| arm | prompt A decode / accept | prompt B decode / accept | EV 分布 / chain fallback | commit columns |
|---|---|---|---|---|
| chain_d7 | 121.9 / 45.7% (96/210) | 96.5 / 40.3% (93/231) | - | - |
| tree_d7 (满宽) | 88.8 / 39.3% (92/234) | 74.8 / 29.8% (85/285) | {8:71} | 8 |
| ev_d7 | 96.0 / 37.7% (92/244) | 100.1 / 37.4% (91/243) | {3:1,4:31,6:11,8:25}, ch22 | 8 only |
| **evtrim_d7** | **103.6 / 40.9% (94/230)** | **94.0 / 30.5% (86/282)** | {3:1,4:44,6:14,8:13}, ch22 | 4/6/8 |
| chain_d12 | 120.9 / 29.7% (98/330) | 90.0 / 20.7% (89/429) | - | - |
| tree_d12 (满宽) | 84.6 / 24.7% (93/377) | 73.3 / 22.1% (90/407) | {13:63} | 13 |
| ev_d12 | 96.0 / 22.5% (92/408) | 95.2 / 22.3% (92/413) | {3:1,4:38,6:5,8:22}, ch21 | 13 only |
| **evtrim_d12** | **105.7 / 23.0% (92/400)** | **105.5 / 22.5% (92/409)** | {3:1,4:33,6:3,8:28}, ch18 | 4/6/8 |

- PROBE `trim=` 与 `[qsa-tree16] stream_commit_kv ... columns=4/6/8` 证明 trim 轮实际按 W=T 执行；
  untrimmed EV 臂 commit 恒为 width（8/13）。
- **round 时长**（`[tree16] observe` 中位数，含 draft+verify+accept）：
  - d7：T=4 untrimmed 30.4ms(n=23) → trimmed(W=4) 29.0ms(n=33)（约 −5%）；T=6 35.5→34.8；
    T=8（不裁）37.4→37.6。
  - d12：T=4 untrimmed 29.9ms(n=28) → trimmed(W=4) **23.0ms(n=23)（−23%）**；T=8（W=8）36.9→34.1
    （−7.6%）；T=8 untrimmed 仍按 W=13 计算。
- 结论：**trim 收益取决于 W 相对 width 的缩小幅度**：d12（width=13）EV 常用 T=4/8，trim 后短测
  decode 从 96.0/95.2 提升到 **105.7/105.5（约 +10%）**，accept 基本不变（23.0/22.5% vs 22.5/22.3%）；
  d7（width=8）仅 T=4/6 被裁（−5%/−2%），且 EV observe 观察到更便宜的 T=4 后选择分布改变
  （4:31→44，8:25→13）导致 A/B 一升一降（+8%/−6%），整体中性。round 13 估算的 ~20% 上限对应
  d12 width 13→8/4 的 round 节省（实测 T=4 轮 −23%），被固定开销（draft/GDN/QSA/PLE/experts）
  摊薄后整请求约 +10%。
- 仍低于 chain 短 prompt A（d12：105.7 vs 120.9；d7：103.6 vs 121.9）→ **Tree-16/EV/TRIM 默认
  保持 off**，trim 仅作为 `NINFER_DF2_TREE16_TRIM=1` + CAL + EV 的 opt-in 选项。

## 4. 正确性 / 稳定性验证（`perf_round14_verify.py`）

- 每臂 fresh serve：顺序 greedy 请求（prompt A/B 各 128 tokens、重复 prompt、math 16 tokens）、
  9,963-token 长 prompt（8 tokens，30,000 字符）、2 并发短请求（各 64 tokens）、并发后再请求：
  - ev_d7 / evtrim_d7 / ev_d12 / evtrim_d12 全部健康，无 shape/record/QSA/CUDA 错误，无崩溃；
    2 并发轮（batch=2）不 trim，保持 full-width commit。
- **输出确定性观察**（完整 message JSON 的 sha256）：
  - chain_d7、chain_d12 的重复请求逐位一致（a1==a2）。
  - 未 trim 的 ev_d7 两次独立进程：run1 a1=a97d/b1=9b9d，run3 a1=7fa9（==chain_d7 a1）/b1 同
    9b9d、a2=5452（run1 a2=a97d）；未 trim 的 ev_d12 run1/run3 a1/a2 相同（4a8d/bd2f），但 b1
    不同（8924 vs 75de）。即 **Tree-16 EV 模式本身在跨运行时就可能给出不同的 greedy token**：
    EV 的 observe 用实测 round ms/accept 反馈选择 T，T 序列随运行抖动；不同 T/接受数改变每轮
    GDN/QSA state 提交的分组（verify 的 DFS 状态与 accept 的 fold 重放在 FP 非结合下舍入不同），
    从而后续 token 偶发分歧。这并非本轮 trim 引入，也不是状态/commit 错误：所有请求有效、
    accepted 未坍塌，且与 chain 输出可重合（ev_d7 run3 a1 == chain_d7 a1 7fa9…；evtrim_d12 a2
    == chain_d12 a1/a2 2bde…）。
  - trim 额外使 verify 矩形宽度 W=T 随 EV 选择变化，不同 W 还会触发不同的线性/GEMM 分派路径
    （宽度依赖数值），因此 trim 开启后 greedy 输出同样不保证与未 trim/chain 逐位一致。
  - 结论：trim 是 opt-in 的**数值近似换速度**选项；需要逐位一致/可复现的场景保持 TRIM off
    且使用 chain（Tree-16 off，默认）。后续可评估宽度无关的 projection 分派、EV 固定 T 或
    关闭 timing observe 以恢复确定性。
- 长 prompt 未触发 trim（QSA dense-subset 门禁/链回退按预期），fallback chain 正常。

## 5. 发布

- Round 14 commits：见 `manifest.json` task223 与 GitHub release **v1.4.7-rtx4090**；默认行为与
  v1.4.6 完全一致，新增 opt-in trim。
- live 重启 v1.4.7（engine pid 86556，同一默认参数，draft tokens 7、1-state guard ArenaCovered）：
  启动时短 greedy 42/128 为 118.4 / 123.0 tok/s（45.7%）、denied=0；空闲约 7 分钟 state lanes
  8→1 后自动切 1-state（`guard=arena-covered arena=232 cover=208 keep=0 need=1324` →
  `runtime resize 16384→32768 / window→131072`，free 1663.6→1233.2 MiB），随后短 greedy 42/128
  为 **153.1 tok/s / 45.7%**，第二次（85.7% prefix cache 命中）125.7 tok/s / 36.8%；denied=0、
  wddm enter=0，runtime `slots=32768 / window=131072 / state_lanes=1`。

## 6. 残余

- trim 仅 `batch==1`；batch>1 的多 lane 混合 T 未裁剪（需要 per-row 矩形/stride 支持）。
- Tree-16 EV（含 trim）的 timing 驱动 T 选择会改变 state 提交分组/数值分派，greedy 输出跨运行
  可能不同；尚未做 PPL/24-id 数值门禁与宽度无关分派对齐。
- 长 prompt 下未 trim 的 EV 臂曾出现 `[wddm-governor] enter free≈709–840 MiB`。**round 15 核实
  更正**：这是 8-state 构造配置的稳态基线余量偏低（StateImage 第二 pass 约 581 MiB 未计入
  tier-plan、DFlash drafter 首次加载约 519 MiB、tree scratch 懒分配约 53 MiB（grant 70 MiB 已
  计入）、prefill staging arena 232 MiB），非 tree scratch/长 prefill 瞬时分配；evtrim 臂未触发
  是 LMCache 缓存命中混淆。详见 `round15-wddm-long-prefill-tree-round15.md`。
- `read_tree16_plan` D2H+sync、EV observe 初值偏置（首个 T=8 样本 122ms 抬高 ms[T]）等仍为后续项。
