# Tree-16 verify/commit 捕获化方案与捕获图差异审计（Round 11，task-82）

- 任务：`task-82`。只读审计与方案；未改 `src/`、未构建、未跑 GPU、未 commit。
- 日期：2027-01-01（Round 11）。
- ninfer 基线：`H:\repo-current`（junction → `H:\TeleAgentWorks\ninfer-4090-port\infer`），HEAD
  **`e13f1312c`** + Round 10 未提交工作树。Round 10 后当前默认：
  - `NINFER_DF2_TREE16_CAL` **默认 OFF**（`src/ops/dflash2/dflash2_tree16.h:44-72`；显式 truthy 才开）；
  - `NINFER_DFLASH2_FINISH_GRAPH_HYBRID` **默认 OFF**（`program/planning/graph_profiles.cpp:104-149`；
    默认 T=1 Finish eager）；
  - 当前 `DecodeGraphFamily` 的 DFlash2 Finish 图仍存在，仅在 `HYBRID=1` 时被请求/过滤；tree-eligible 轮
    `decode.cpp:2964-3070` 仍然绕过 Finish 图（`tree16_eager_round`）。
  - 行号按审计时工作树；Round 11 期间 `decode.cpp/graphs.cpp` 正在被 task-80（wddm-pin）修改，可能偏移。
- Strata 上游：本地 `H:\TeleAgentWorks\.temp\strata-official` 的 `origin/main` = v0.2.47（`03bfd7fa6`）；
  Round 10 抓到临时 bare 仓库 `H:\dshworkfiles\audit10\strata-v0248.git` 的 **v0.2.48 = `0ad1f3d24`**。
  本文所有 Strata 行号/文件均指 **v0.2.48**。Round 10 报告
  `docs/maintainer/strata-audit-round10-2027-01-01.md` 已确认：v0.2.48 **没有新增 Tree-16 专属提交**
  （`-G tree16` 仅 `44eeb59e`，TP=2 多卡）；本文审计的是 **v0.2.47 已有、v0.2.48 仍在的 tree 捕获实现**。
- 关联输入（只读）：`round10-hybrid-tree16-acceptance-prefill-2027-01-01.md`、
  `hybrid-finish-capture-round10-task74.md`、`tree16-cost-opt-round10.md`、`qsa-tree16-verify-2026-12-31.md`、
  `dflash2-tree16-capture-t65.md`、`dflash2-tree16-default-on-t63.md`、`three-tier-memory-design-2026-12-31.md`，
  以及 task-80 的任务说明（captured Finish T=1 慢的根因定位）。

## 0. Top 结论（先给答案）

1. **不要在 task-80 定位/修复 captured Finish T=1 慢之前实施 Tree-16 捕获或默认开启。**
   Round 10 的 A/B 已证明 **tree OFF 的短链 captured Finish 62.4 tok/s vs eager 117.4（-47%）**、
   7K 捕获桶 29.2 vs eager 74.9（-61%，accept 6.4% vs 17.9%）；而 `MAX_FRONTIER=2047`（7K/64K 都 eager）与
   `HYBRID=0` 对照显示 full-KV+trim 576 的 eager 代价仅约 -10~16%。captured Finish 本身在当前 ninfer 里
   是主要回退项。tree 捕获若建在同一个 Finish 捕获框架上，会把这一回退一起继承；即使独立建树图，
   没有修好 captured Finish 的根因，默认用户（tree OFF）已受回退，树图也无法默认启用。
   **task-80 是硬前置门禁。** 门禁建议见 §2。
2. **Strata 的“Tree-16 能捕获”与 ninfer 的 Finish 图不是同一种图。** Strata 捕获的是**按验证宽度 T
   (1..16) 的纯 verify 窗口图**（`exec_tree_[bank][T]`，pre-captured），树 parent/anc/DFS ops 和每节点
   step 都在 **mapped host staging** 里，由**图内 `copy_i32_from_mapped`** 注入 device；`commit_tree16` 是
   **另一张预捕获的 `commit_tree_exec_` 图**，host 完成 greedy walk 后写 mapped commit 表再 launch
   （`verify.cpp:6662-6908,7115-7130,8600-8695,8790-8875`）。它**没有 frontier 分桶包络**，图内没有 host
   readback/D2H 决策，也不强制 full-KV/trim 才能捕获（未全驻留时它用 host-served layer graph + device
   doorbell；`verify.cpp:7440-7790`）。这三条正好是 ninfer captured Finish T=1 慢的最可疑来源
   （见 §2.2），因此 **Strata 不能证明“captured Finish 在 T=1 一定不慢”**——它没有 eager verify 基线可比，
   graph 就是它唯一的 verify 路径，所有性能数字都在图上；它的经验是“图要窄、按 T 捕获、宿主决策在 Fig 外、
   元数据走 mapped”，而不是“任意 Finish 图都会快”。
3. **Tree-16 当前的真实成本大头是 GPU 计算，不只是 host sync / eager 编排。** Round 10 task-73 把
   QSA tree verify D2H+sync 10→1/轮、accept 10→1/轮后，短 greedy 吞吐 90.6→89.7（噪声内）；成本清单
   （`tree16-cost-opt-round10.md` §4.1）里 GDN per-node verify（4-copy DFS 单 token conv/recurrence）+
   accept 再跑一遍 GDN、O(base) masked dense attention、selector 重复 GEMM 是主要项。**捕获化只去掉
   eager launch/同步/部分 host 编排，不会消掉这些 kernel 计算**；预计单独捕获化的短期收益有限
   （但对将来默认树、以及让 verify+accept 进入图可测）。因此推荐先做 task-80，再做“低风险、非捕获”的
   tree 成本/元数据整理，最后才做捕获化。
4. **Strata 机制的精确可移植点（按价值/代价）：**
   - `stage_inputs`（`verify.cpp:7115-7130`）把树 plan 写成 mapped `h_tree_parent_`（2×kTreeCap：
     parent + `pack_tree16_dfs_ops` DFS ops）、`h_tree_anc_`、每节点 `h_step_`（pos8/n_kv/n_bid/width…）、
     `h_pos_`；`record_window` 图内 `copy_i32_from_mapped` 到 `d_tree_parent_/d_tree_anc_/step_/pos_`
     （`:2848-2866`）；kernel 直接读 device 的树数组（PLE `:3089`、GDN `:3752`、QSA indexer/attention
     `:4297-4359`）。**图按 T 复用，不按树形状捕获**。
   - `capture_commit_tree`（`:8600-8695`）图内 `copy_i32_from_mapped(d_tree_commit_,m_tree_commit_,
     64)`/`commit_`，随后 `gdn_tree_commit_layers`、QSA `qsa_tree_compact_kv_layers` +
     `qsa_tree_compact_idx_raw_layers` + `native_qsa_indexer_append_steps_layers`、PLE hist copy、tap
     compact；`commit_tree16`（`:8790-8875`）只写 mapped `h_tree_commit_`（n_keep,last_pos0,path[16]）
     和 `h_commit_`（n_keep,last path,positions）后 `cudaGraphLaunch(commit_tree_exec_)`。
   - 这些在 ninfer 侧对应的不是“照抄 Strata kernel”，而是：**tree 元数据先变成 host 可见的稳定
     plan/frame 输入；GDN/PLE/QSA 的 host 规划从 capture body 里移出；commit 所需的 counts/path 由
     device 直接消费；verify 图与 commit 图分开**。这是 3 个中等/大型改造，分阶段见 §5。
5. **推荐阶段**：`Stage 0 = task-80（必须先过门禁）` → `Stage A（host 可见树元数据 + 去掉 tree eager
   的 D2H/sync，仍不捕获）` → `Stage B（独立 tree verify+accept 图，commit 仍 eager，opt-in 默认 off）`
   → `Stage C（独立 commit 图：paged BF16/rk4v4；GDN/PLE 设备 counts）` → `Stage D（streamed QSA
   tree commit 捕获 + 多 batch/lane 泛化）`。每阶段独立 env、默认 off；tree 默认保持 OFF；不破
   `[1200,1300] MiB` 带；tree scratch 不变（仍 70 MiB，已有 grant 机制）；graph exec 额外 VRAM 必须
   入预算并与 640 MiB capture allowance / free_after / WDDM LOW 850 对照，不得靠砍 EC/KV 或降带硬凑。

## 1. Strata tree verify+commit 捕获实现（精确摘要）

### 1.1 图 bank 与捕获流程

- Verifier 有按宽度 T 的窗口图 bank：`exec_[2][kWindowMaxT+1]`、`exec_nr_`（host-index 对应变体），
  以及**独立的树图 bank** `exec_tree_`/`exec_tree_nr_`（`verify.cpp:6662-6671`：
  `is_tree=has_active_tree()` 时选 `exec_tree_*`）。commit 也有两张图：`commit_exec_` 与
  `commit_tree_exec_`（`verify.hpp:1037` 附近；`capture_commit` `:6910`；`capture_commit_tree` `:8600`）。
- `Verifier::capture(T, err)`（`verify.cpp:6662-6908`）：若该 bank/宽度的 `exec_t` 已存在直接返回；否则
  `cudaStreamBeginCapture` → `record_window(T, cs_, rerr)`（捕获整层 verify kernel 序列；`tree_rec_ = is_tree`）
  → `cudaStreamEndCapture` → `instantiate_evicting` → `cudaGraphUpload` + `cudaStreamSynchronize`
  （`:6902-6912`，显式 warm graph）。成功时记录 `bp_state_`（bitplane/graph 变体状态）等。
- `Verifier::capture_commit_tree`（`:8600-8695`）与 `capture_commit`（`:6910+`）同样用
  `cudaStreamBeginCapture`/`EndCapture`/instantiate，commit 只捕获一次。
- `Verifier::run_tree16(T, tree, pos0, ...)`（`:8700-8735`）：若 `tree.is_linear_prefix(T)`，直接 `run(T,
  tree.tok, ...)`（线性图/链路径）；否则 `active_tree16_=&tree` guard 后调用**同一个 `run(T, tree.tok,
  pos0, ...)`**。`run()`（`:7440+`）先 `capture(T, err)`，再 `has_active_tree() ? capture_commit_tree(err)
  : capture_commit(err)`（`:7490-7495`），再 `stage_inputs(T, tokens, pos0)`（`:7509`），然后 launch
  `exec_tree_*[sel_long_][T]`（`:7695-7720` 的 `run_exec` 选择与 `cudaGraphLaunch`）。
- 因此：**树 verify 与线性 verify 复用同一形状的按 T 窗口图，只是 bank 不同；图捕获时不需要知道本轮
  树形状**。commit 图同样是树/线性各一张，形状只由 batch/宽度/层几何决定。capture 的图内容不含
  Accept 后的 host 决策（见 1.3）。

### 1.2 `stage_inputs` 的 mapped staging 与图内注入

`verify.cpp:1608-1628` 分配 mapped staging（`mapped(bytes,&h_,&m_)` 同时给 host 指针和 device 可见的
mapped 指针，后续用 `cudaMemcpyAsync(..., cudaMemcpyHostToDevice)` 或从 pinned/mapped 拷到真实 device
数组；`*_from_mapped` helper 在 `:2848-2866` 调用，具体定义在 `verify.cpp` 前部 `:772+` 注释附近）。
树相关：

| mapped 缓冲 | 分配大小（`verify.cpp:1608-1628`） | `stage_inputs` 写入（`:7115-7130`） | 图内消费 |
|---|---|---|---|
| `h_tok_` | `T*4` | `h_tok_[t]=tokens[t]` | `copy_i32_from_mapped(tok_,m_tok_,T)` `:2848` |
| `h_step_` | `T*kStepCount*4` | 每节点 `kStepPos=pos0+t`、`kStepNKv=pos0`、`kStepNBid=pos0/idx_block`、`kStepWidth=min(qsa_selection_width(pos0), cap-(depth[t]+1))` | `copy_i32_from_mapped(step_,m_step_,T*kStepCount)` `:2865`；attention/QSA 读 runtime step |
| `h_pos_` | `T*(NH+NKV+IQ)*4` | 每节点 `pos_t=pos0+depth[t]` 写满 `h_pos_` 的 q/kv/indexer 位置 | `copy_i32_from_mapped(pos_,...)` `:2866` |
| `h_tree_parent_` | `2*kTreeCap*4` | 前半 `parent[t]`；后半 `pack_tree16_dfs_ops(parent,T,h_tree_parent_+kTreeCap)`（DFS 遍历 ops） | 图内 `copy_i32_from_mapped(d_tree_parent_,m_tree_parent_,2*kTreeCap)` `:2850` |
| `h_tree_anc_` | `kTreeCap*4` | `h_tree_anc_[t]=anc_mask[t]`（严格祖先|自身） | 图内 `copy_i32_from_mapped(d_tree_anc_,m_tree_anc_,T)` `:2851` |
| `h_tree_commit_` | `64*4` | 由 `commit_tree16` 在 accept 后写：`[0]=n_keep,[1]=last_pos0_,[2+k]=path[k]` | commit 图内 `copy_i32_from_mapped(d_tree_commit_,m_tree_commit_,64)` `:8619` |
| `h_commit_` | `(2+T)*4+16` | `commit_tree16` 写：`[0]=n_keep,[1]=path[n_keep-1],[2+t]=pos0+t` 或 -1 | commit 图内 copy 到 `commit_` `:8620` |
| `h_ple_` | `T*N*4` | `run()` 在 launch 前由 host 按树祖先路径算 PLE n-gram rows 并 `gather_batch` 写入（`:7523-7565` 进行树/线性两分支） | PLE 路径在 verify 图内消费；host gather 在图外 launch 前 |
| `h_out_`（Verifier 的，另一块） | `T*4+16` | 不是 selector 输出；是 verifier 的 mapped 输出区（host 在 verifier 外部读）。另：`Dflash2Drafter::last_tree16` 读的是 **drafter 自己的 `h_out_`** mapped 输出里 selector 写的 plan 槽（`tok/parent/depth/anc/reach`，`dflash2.cpp:1983-2000`），同样不需要额外 D2H；两者同名但不是同一缓冲 | 写回/读取 |
| `h_nf_/h_x_/h_ids_/h_w_/h_seq_` 等 | 按 T/长常量 | 其他 verify 输入（非树专用） | 图内 copy |

要点：
- 树元数据（parent/anc/DFS ops/每节点 pos/step/positions）**不是 kernel 捕获时冻结的 host 参数**，而是
  每轮由 host 写 mapped 内存、图内 copy 到 device 的**动态输入**；所以同一张宽度 T 的图可服务任意树形状
  （只要 T 相同；实际 T 等于验证窗口宽度 `tree.T`，树的实际节点数/尾列通过 `valid_nodes` 等 device 数据
  表达）。
- 图内核读 device 数组的位置（证明“树元数据是图输入”）：
  - PLE verify：`verify.cpp:3089` 调 PLE kernel 时传 `d_tree_parent_`（看 `:3089` 实参前的 `d_tree_parent_`）；
  - GDN verify：`verify.cpp:3752-3754` 传 `d_tree_parent_, d_tree_anc_` + `d_tree_parent_+kTreeCap`（DFS ops）；
  - QSA indexer/attention：`verify.cpp:4297,4307,4317,4334,4359` 传 `d_tree_anc_`（visible/ancestor mask）。
- PLE 的 n-gram hash rows 是 host 计算（`ngram_rows`，`:7523-7565`），`gather_batch` 在 host、launch 前；
  这是 Strata 把“host 可算但图内不能算”的 staging 放到图外的范例——ninfer 的 task-51 PLE tree 目前
  把这一步放在 eager body 内（见 §4）。

### 1.3 commit 图（`capture_commit_tree` / `commit_tree16`）

- `capture_commit_tree`（`verify.cpp:8600-8695`）捕获：
  1. `copy_i32_from_mapped(d_tree_commit_, m_tree_commit_, 64, cs_)` 与 `copy_i32_from_mapped(commit_,
     m_commit_, 2+MT, cs_)`（`:8619-8620`）；
  2. 遍历 GDN 层：`gdn_tree_commit_layers(ss.gdn_state, ..., d_tree_commit_, cs_)`（`:8634-8638`），
     传 **device 的 commit 表**（path/n_keep/pos0/source/dest 等由 mapped 表给出）；
  3. 遍历 QSA 层：`qsa_tree_compact_kv_layers(kvl,...)`、`qsa_tree_compact_idx_raw_layers(idx_raw_L_,...)`、
     `native_qsa_indexer_append_steps_layers(idx_raw_L_, ..., commit_+2, ...)`（`:8664-8698` 附近）；`QsaTreeKvLayers`
     填了 `st.k_pool/v_pool/k_q/v_q/k_scale/v_scale/k_q4/v_q4/page_table/host/mode`，即捕获路径处理
     paged/quant/host(QSA) 存储的 KV/索引 compact；
  4. PLE：`copy_indexed(ss.ple.hist, hist_snap_, HS, commit_+1, HS, cs_)`（`:8710` 附近）；
  5. taps：`tap_tree_compact(...)`；
  6. 结束 capture、instantiate 到 `commit_tree_exec_`。
- `commit_tree16`（`:8790-8875`）实际 launch 前的 host 工作只有：检查 `n_keep/last_t_/kTreeCap`；写 mapped
  `h_tree_commit_`/`h_commit_`；`cudaGraphLaunch(commit_tree_exec_, cs_)`；之后 `rewind_qsa_prefix`（QSA
  spare index 修复，见 Round 10 `da903005`）、可选等待/事件、host `ple_prev` 更新（`:8855-8872` 附近：
  `ss_->ple_prev` 从 `last_tokens_[path[k]]` 推进，**在 graph launch 之后 host 侧**；不参与捕获）。
- 宿主 greedy walk/accept 在 `generate.cpp` 的 server/CLI：`ver.run_tree16(...)` 读出 token 后在 host 走
  `walk_tree16_greedy`（`ubtree.hpp:478+`）得到 `path/n_keep`，再 `ver.commit_tree16(path, a+1)`。
  Strata 并不把 accept 决策放进 verify/commit 图。

### 1.4 Strata 图捕获如何避免 ninfer 式 T=1 回退

- **没有 eager verify 基线**：Strata 的 `run()` 一律 `capture(T)` 后 `cudaGraphLaunch`（无 `--no-graph`
  的 verify 分支；`STRATA_VERIFY_ASYNC_LAUNCH` 只是把 launch 放 helper thread，`:7700-7725`）。所以不存在
  “captured vs eager”同类实验可直接对照；它的全部实测吞吐都含捕获图路径。
- **按 T 而非 frontier 分桶**：图 key 只有 `T`（1..16/32）、`sel_long_`/`ar_off_`/`is_tree` 变体；没有
  `[0,96]/[97,511]/...` 这种 frontier bucket，也没有把 `profile.max` 烘进 attention 包络。运行时每节点
  的 `kStepPos/kStepNKv/kStepNBid/kStepWidth` 与 `pos_` 在 mapped staging 里每轮更新（`stage_inputs`），
  内核按运行时值循环；图不会为本轮 frontier 之外的“最大包络”做额外 KV/attention 工作。
- **verify 图只含 verify**：host greedy walk 在 `run_tree16` 返回后；accept 后的 KV/GDN/PLE/QSA 提交在
  `commit_tree16` 的独立图；host 侧的 `ple_prev`、commit 表写、`rewind_qsa_prefix` 都在图外。没有把
  “host 读回 counts/path → 决定 commit”塞进 verify 图。
- **显式 graph warm**：capture 后 `cudaGraphUpload` + `cudaStreamSynchronize`（`verify.cpp:6902-6912`），
  避免首轮 graph 冷启动/懒加载；图 eviction/prelaunch 也围绕复用（`prelaunch :7309-7335`、`evict_window_graph
  :10164-10200`、`drop_window_graphs :10140+`）。
- **host-served layers 也能在图里**：未全部专家驻留时，Strata 的图包含 device 侧 spin/wait + host 层
  服务 doorbell（`run()` 的 `ar_on()` 分支与 `h_flag_/h_seq_`、`dev_pcie_run`、`host_wait_at_least`；
  `:7620-7790`）；因此它不必为了“能捕获”强制 full-KV + EC trim。ninfer 的 T=1 Finish 图当前必须靠
  full-KV（+162 MiB KV，EC 12800→12224，trim 576）来清 KV residency guard；Round 10 A/E 对照表明这
  本身对短 decode 有约 -10~16% 代价，且 full-KV / kv page dial 74900 vs 8192 会改变专家/门铃与内存
  行为——这是 ninfer 特有的额外变量。
- **注意不要过度推论**：Strata 同样有可能的图代价（捕获时间、VRAM、仅按 T 捕获多张图、split TopK
  图驱逐、非全驻留时 doorbell 服务开销等），且它的 `STRATA_TOPK_SPLIT_AT`/eviction 表明图 VRAM 也要
  精心管理。Strata 不能证明 captured Finish 在 ninfer 的 T=1 Finish 上一定比 eager 快；它只证明
  **窄 verify 图 + 运行时 mapped 元数据 + 分开 commit + 不烘 frontier 包络** 是可行设计。

## 2. 与 task-80（captured Finish T=1 慢）的依赖审计

### 2.1 Round 10 数据回顾（必须尊重的门禁）

- d12/262K/C8/rk4v4，短 greedy 42/128（tree OFF）：`HYBRID=1, MAX_FRONTIER=2047`（捕获
  [0,96]/[97,511]/[512,2047]）captured Finish **62.4 tok/s** vs eager **117.4**（accept 均 29.7%）；
  即 captured Finish（含 full-KV+trim）比 eager 慢近 2 倍。
- 7K（7129 tokens，桶 [2048,8191]）：`MAX_FRONTIER=8191`（7K captured）**29.2 tok/s / 6.4% accept**；
  `32767` **27.6 / 6.4%**；`MAX_FRONTIER=2047`（7K eager，但 full-KV+trim+device index）**73.8–75.9 /
  19.9%**；`HYBRID=0`（eager auto KV cap）**74.9 / 17.9%**。E vs B 对比表明 **7K captured Finish 本身
  相对同 full-KV/trim 的 eager 多损失 ~60%**，不是 full-KV/trim 单独造成。
- 64K：E（2047，eager）55.0–55.8 vs HYBRID=0 55.6–56.9；证明长 frontier eager 分支正常。
- 当前 Round 10 工作树已经把 `HYBRID` 默认改回 **OFF**、tree 默认 **OFF**；task-80 仍在定位
  （`NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER` 默认 2047；`graph_profiles.cpp:104-122` 记了上述 A/B）。

### 2.2 ninfer captured Finish 与 Strata verify graph 的具体差异（交给 task-80 排查清单）

| 差异 | ninfer 当前 | Strata | 可能影响 |
|---|---|---|---|
| 捕获键/包络 | DFlash2 Finish 按 `dflash_graph_profiles` frontier 桶捕获，`profile.max_execution_frontier` 烘入 attention envelope；`graphs.cpp:1038-1048` 自己注释“single capacity-wide envelope made captured attention far more expensive than eager frontier-exact pass”；decode 选 `chosen->max` 作为 `finish_envelopes` 与 `target_envelope`（`decode.cpp:3103-3110`） | 图只按 T；每节点 `kStepPos/kStepNKv/kStepNBid/kStepWidth` + `pos_` 每轮 mapped→device；没有 frontier envelope 上限 | 短 42 prompt 落 [0,96]：captured 做 96 列 KV 基础长度，eager 只做 42（约 +129% attention 长度）；7K 落 8191 vs 7129（+15%）。**只有包的差不足以解释 7K 2.5x 慢**，但短链 -47% 里可能是主因之一。 |
| 捕获内容 | `capture(SpeculativePhase::Finish)` 录整个 `dflash_decode_batch_body` Finish 支（`graphs.cpp:1419`）：target verify + accept + PLE/QSA 预置、D2H egress copy 等；`capturing=true` 强制 tree env=false（`draft.cpp:2019-2021`），tree 轮 `finish=nullptr` eager（`decode.cpp:2964-3070`） | verify 窗口图仅含 verify kernel；host greedy walk 和图外；commit 是另一张图；PLE 行 host 在 launch 前 staging（verify.cpp:7523-7565） | 当前 Finish 图必须靠 host 预置 `spec_verify_device_prepare`/QSA pre-pin/PLE stage（`decode.cpp:3089-3265`），capture 时 `prepare_representative(code_warm.min,batch)` 的代表 ingress/PLE 窗口也可能影响图内容。task-80 应核对“captured 实际 kernel 数/形态” vs eager；若图比 eager 多做 pack/seat/PLE 准备、或代表窗口不匹配，则是直接原因。 |
| T=1 捕获前提 | 必须 `loop_graph_full_kv`：full KV（37450/37450，+162 MiB）+ EC trim 576（12800→12224）；`[graph] capture measured +627 MiB`（HYBRID 3 桶） | 不强制 full-KV/trim；host-served expert 层也可在 graph 内（doorbell） | full-KV/trim 的 eager 代价约 -10~16%（Round 10 A/E），不是 47%/61% 的全部，但改变 KV 页表/专家 seat/门铃组合与 graph 捕获占用，是 task-80 双因子之一。task-80 需要 e.g. full-KV+trim+**强制 eager**（现可用 `MAX_FRONTIER=0`？注意 0 也会阻止 full-KV graph 请求）与 captured 的干净对照；现有 env 组合不能完全隔离，可能需要诊断开关（task-80 写范围内）。 |
| egress/D2H | Finish body 末尾 `core::copy_bytes(&state.host_egress, frame.egress.data, ..., D2H, stream)`（`draft.cpp:2963`）；captured 时作为图内 D2H 节点，host 等 device_done 后读 | `h_out_` mapped/device 输出；host 在 verifier 返回后读；commit 表由 host 写 mapped | 若 D2H 节点让 graph completion 串行化/延迟 host，可能是固定每轮成本；应量 per-round 时间归属。 |
| PLE staging | 捕获 Finish 前 host `spec_ple_finish` 块做 `ple->stage().begin(window...)`（`decode.cpp:3180-3228`），capture body 内 `ple_window_preset()` 跳过 begin（`text.cpp:2626-2631`）；capture 时需要 `stage_spec_ple_window` / `prepare_representative` | PLE rows 在图外 host 算+`gather_batch` 到 `h_ple_`，图内只用 | 确认 captured 路径是否因 PLE host staging/worker wait/`capture_embedding` 拷贝而增加每轮开销。 |
| 图 host 调用 | `spec_verify_device_prepare` 在每次 captured round 前调用（`decode.cpp:3096-3103`），含“partition rebase, admission seed and its final stream sync”（`decode.cpp:2954-2959`），并可能等待 draft handoff；eager（finish==nullptr）路径不调用它（`decode.cpp:3106-3120` 跳过） | `run()` 的 host prelaunch/staging 也在图外，但 Strata 没有 full-KV/seat admission 这套；它有 `prelaunch` helper thread 与 host-served doorbell 设计 | 这段 host pre-stage + stream sync 是否在 captured 每轮引入不可接受延迟/同步（尤其 `prepare_representative` 产物与真实 seat 不一致导致 device seat kernel 空转/CPU doorbell）——task-80 需用 `NINFER_SPEC_ROUND_TIMING`/`NINFER_GRAPH_TRACE` 分解。 |

**结论**：现有证据指向 ninfer 的 Finish 捕获实现/前提（frontier 包络、full-KV+trim+seat 预置、monolithic
verify+accept 捕获）而不是“CUDA Graph 本身在 T=1 必然慢”；但 task-80 未完成前不能下最终结论，也没有
任何 Strata 证据支持现在直接上 tree 捕获。**Strata 的窄 verify 图 + mapped 元数据 + 分离 commit 是
tree 捕获的目标形态，但不应在现有 Finish 图慢路径上叠加。**

### 2.3 建议门禁（task-82 对依赖顺序的明确建议）

- **G0**：task-80 给出根因与修复/结论，并在同 prompt/同 binary 下证明 **tree OFF、captured Finish 的
  短链 ≥ eager**（至少 42/128 和 7K 两个点），且 accept 不回落；若证明 T=1 captured Finish 无收益，
  hybrid/Finish 图在 T=1 永久保持 OFF，则 tree 捕获的路线必须改为**独立窄图**（不复用 Finish 图），
  其优先级下调为“仅当未来 tree 默认恢复时再评估”。
- **G1**：在 G0 通过前，不做 tree 捕获实现/默认开启；可以做 Stage A（host 可见元数据、设备 plan、去掉
  tree eager D2H/sync），因为它对 eager tree 本身有独立价值，也是 G0 修复后捕获的前置。
- **G2**：即使 G0 通过，tree 捕获默认仍 **OFF**；需 G1 + Stage B/C 的 GPU A/B 证明 captured tree 的
  decode/accept 不差于 eager tree（且不改变 greedy/量化质量门禁），才考虑由 lead 决定默认。

## 3. 移植到 ninfer 的目标架构（建议）

不把 tree 塞进现有 `SpeculativePhase::Finish` 图（该图现在慢、且含 accept/D2H）。按 Strata 形态建
**独立 tree 图家族**（可先只 batch=1、width=k+1 固定）：

1. **Forward/Proposal（保持 eager）**：`propose_dflash2_pack_one` 的 `select_tree16` 产生 lane tree plan +
   `build_tree16_verify_frame` 写 lane frame device 数组。增加**mapped/pinned host 可见的 plan/frame
   meta**（由 device selector/frame builder 直接写 mapped 输出，或写入既有 draft handoff 的 D2H 后拷到
   稳定 host buffer）。host 在现有 `dflash_draft_handoff->ready.synchronize()`（`decode.cpp:3139/3154`）
   之后读取，**不新增同步**。host 用它完成：树木语验证资格（实际 live T）、QSA subset（base+live≤4S）、
   PLE 树 hash rows/base tails、GDN plan、QSA block table/stage positions/base、stream pin 列表。
2. **Pre-stage（decode.cpp，图外）**：在 Finish/tree 图 launch 前完成 host 侧工作：
   - PLE：用树 window 调 `ple->stage().begin(PleStepWindow{ids, slots, live, .tree=parents})`（`decode.cpp`
     现有 `spec_ple_finish` 块的树版本），上传/固定 PLE 所需的 device 缓冲（含 tree parent）；
   - QSA：扩展现有 `pre_pin_qsa_verify` 的树版本，为树 prefix/shadow 做 host-tier pin、block-table/
     stage-position/base-position/offsets 上传/清零、stream prefix copy 等（现散在 `qsa_layer.cpp:574-834`，
     需移到可重复调用的 pre-stage，或把这些 host 操作参数化从 body 中移除）；
   - GDN：把 host 算好的 `Tree16GdnRowPlan` 写成 **固定大小 device plan buffer**（每行 max 16 step：
     node、restore_slot、save_slot、valid；见 `tree16_gdn.h:130-200`），上传到稳定 device 地址；
   - tree frame：把每 lane frame 拷到 **row 稳定 device 缓冲**（或新增按 active_lanes 的 device 间接），
     保证捕获图不依赖 capture 时的 lane 选择；
   - tree meta：parent/anc/valid/positions/steps 写入 mapped host staging（若采用 Strata 式图内 copy）或
     直接 H2D 到稳定 device staging（图外，现有 `loop_cd_flags` 先例 `decode.cpp:3170-3176`）。
3. **Tree verify+accept 图（新图家族，per batch，宽度固定 k+1）**：capture body 只做：
   embedding → 目标层 verify（dense mask attention / QSA tree / GDN 树 / PLE 树）→ `df2_tree16_accept_greedy`
   → gather_hidden/scatter；写到固定 device `tree_path/emitted/accepted/licensed_counts/licensed_tokens`。
   - 无任何 host `cudaStreamSynchronize`/D2H/`std::vector` 依赖；“是否树”由选择图家族（decode host gate）
     决定，不在 captured body 里用 `capturing` 区分。
   - GDN verify 必须改为读 device plan buffer 的固定步骤/谓词执行（或新增 device 侧 DFS 调度 kernel），
     不能沿用在 host 上 `tree16_gdn_plan_row` 后按形状 launch 的循环；
   - PLE 用预置 window（`ple_window_preset()` 同类路径）与 device tree parent 缓冲，不在图内 `begin`/upload；
   - QSA tree 用预置 scratch/表/prefix，图内只跑 kernel；kernel 的 per-round 可变标量（base/max_table_row/
     live/visible）要改从 device metadata 数组读，或限制 capture 资格为固定几何（见 §4 风险）。
   - 不在该图内做 KV/GDN/PLE/QSA commit、不做 host egress D2H（egress 另由提交图/现有 copy 完成）。
4. **Tree commit 图（新图家族，per batch）**：读 device `tree_path/licensed_counts` 与稳定 tables：
   - KV：`df2_tree16_commit_kv_bf16` / `qsa_tree16_commit_kv`（host 按层记录进图，参数是 device 指针；
     消除 draft.cpp 重复 `accept_greedy`，直接使用 verify 图留下的 path/counts）；
   - GDN：`tree16_gdn_commit_path` 新 overload/kernel 读 device counts（`ops::gated_delta_net_replay_fold_path`
     的 row count 改为 device 读；不再 `cudaMemcpyAsync(host_counts)+cudaStreamSynchronize`）；
   - PLE：`PleTextStage::commit_path` 拆出 device-only 部分（`layers_[layer]->commit_path`，kernel
     `df2_tree16_ple_commit_path` 本来就读 device path/counts）；host 的 counts/path 校验、`tail_` 更新
     移到图外（类似 `PleProgramState::commit_verify_capture` + `finish_verify_after_graph` 的已有模式，
     `ple_state.cpp:65-105`）；host 从 egress accepted tokens/counts 推进 `tail_`；
   - QSA index tail `qsa_tree16_commit_index_tail`（device path/counts，已 capture-friendly）；
   - streamed QSA：见 Stage D，先保持 eager fallback。
5. **Host launch 顺序（每轮）**：Forward eager（proposal+tree plan）→ 等 draft handoff → host pre-stage
   （PLE/QSA/GDN/tree staging 上传）→ launch tree verify+accept 图 → launch tree commit 图（或同一 stream
   上的两张图）→ wait_decode_stream → 读 host egress（或 mapped）→ 推进 PLE/GDN host mirrors/输出 token。
   两张图都做 `cudaGraphUpload`+sync 预热；图捕获失败/资格不满足立即回退现有 eager tree 路径。

## 4. ninfer 现行代码 → 目标文件的精确 patch 清单

行号为当前工作树（HEAD `e13f1312c` + Round 10 未提交）近似值；函数名是稳定锚点。写范围仅本文件，
下列均为建议改动，不在本任务实施。

### 4.1 元数据/帧（Stage A 前置）

| 文件:函数/行 | 现状 | 目标改动 | 风险/量 |
|---|---|---|---|
| `src/ops/dflash2/pack_drafter.h/.cu`：`PackDrafter::select_tree16`（`.cu:1275`）、`build_tree16_verify_frame`（`:1383`）、`tree16_verify_frame(lane)`、`read_tree16_plan`（`:1346`） | selector/frame 写 device 槽/帧；`read_tree16_plan` 是诊断 D2H；host 只在 probe 时读 plan（`draft.cpp:1479-1490`）；`valid_nodes/parent` 在 draft.cpp 被 D2H | 增加**mapped/pinned host plan+frame meta 输出**（或把 plan/frame meta 写进 draft handoff 的 D2H/mapped 区）：`T`、`parent[16]`、`anc/visible[16]`、`depth/positions[16]`、`tok[16]`、`columns`；保留 device 帧数组；提供无额外 sync 的 host view 读取（在 draft handoff 完成后）。可加 `tree16_plan_host()`/`tree16_frame_host()`；`read_tree16_plan` 保留诊断。 | 中；mapped/pinned 写入需保证 selector/frame kernel 在 Forward 完成前可见（draft handoff event/等待已有；或改为 Forward egress 后的 pinned D2H/映射）；**不要新增同步**（Round 10 同步合并没有收益）。 |
| `src/models/common/text_arch/execution/tree16_verify.h`：`Tree16VerifyFrame`/`Tree16AttentionRow`/`Tree16AttentionBinding`（`:205-240` 附近） | binding 里 `parents_host`/`live_nodes_host` 是 host 规划用；dense attention 用 device frame `visible/valid_nodes`；`tree_forward_rows` 每轮 host 构造 | 新增 captured round 的 host/device 元数据 view：`Tree16RoundMetaView`（host 只读 plan + device `valid_nodes/parent/visible/positions` 指针），或把 binding 的 host 字段拆成“eager host-plan 字段”和“device-plan fields”；给 `Tree16VerifyRow` 增加 row 稳定 device 指针/valid 语义，不把 `live_nodes` host 字段作为 kernel 参数（只有 host plan 用）。 | 中；保持 eager API 兼容，新增 view 不改变已有调用。 |
| `src/models/common/text_arch/execution/tree16_state.h`：`Tree16VerifyModelFacts`/`tree16_round_readiness`（`:558`）、`Tree16CaptureRoundFacts`/`tree16_capture_bypass_eligible`（`:594-635`） | captured 明确要求 `!capturing`；tree facts 用 `qsa_subset_ok` 以 width 估值；`tree16_streamed_qsa_tree_supported` 等 | 新增 `Tree16CapturedRoundFacts/tree16_captured_round_eligible`（或扩展 `NINFER_DF2_TREE16_CAPTURE` 语义：0=off、1=verify-only、2=verify+commit；默认 off）；条件需加：mapped plan ready、GDN device-plan enabled、PLE preset 可树、QSA tree pre-stage ready、streamed=false（Stage D 才放开）、plan/frame 行缓冲就绪、headroom+graph grant、非 capture 的 QSA subset 以 width 判定；`capturing` 不再是硬排除项（由新 capture phase 控制）。 | 中；默认 off，所有旧事实/测试保持。 |
| `src/models/common/text_arch/program/round_buffers.h`：`DFlashDecodeIngress`（`:127`）/`DFlashDecodeEgress`（`:154`） | ingress 是 pinned struct，Forward 前 host 写、Forward 时 H2D；Finish 读 device ingress；egress 末尾 D2H；`tree_gdn_committed` host-only | 如需 host 每轮给 Finish 传树元数据：在 ingress/独立 round buffer 增加 tree plan 指针/偏移、`tree_columns/live` 或 device 行缓冲描述；不要把 `parent[16]` 放进已固定在 Forward 前填写的 ingress（Forward 结束后才有 plan；可在 Forward 后按 `loop_cd_flags` 先例 H2D/预置）；新增稳定 device `tree_path/emitted/accepted/counts`、`tree_gdn_plan`、`tree_rows_meta` 缓冲（在 workspace 固定、跨图共享）。 | 中；加字段影响 pinned layout、capture representative、docs/测试；注意与 task-67/80 的 round buffer/egress 改动协调。 |

### 4.2 verify 路径（Stage A/B）

| 文件:函数/行 | 现状（证据） | 目标改动 | 风险/量 |
|---|---|---|---|
| `src/models/common/text_arch/execution/draft.cpp`：`dflash_decode_batch_body`（`:1809-3000`）树 gate/readback（`:1989-2240`，`tree_live_pre` D2H `:2219`）、parents D2H（`:2258-2280`）、tree rows 构造（`:2305-2322`）、`TargetVerifyFrameView` 绑定（`:2324-2383`） | 捕获时 `facts.env_on = ... && !capturing`（`:2020`），故 tree 轮一定 eager；eager tree 每轮先 D2H `valid_nodes`+sync 再 D2H parents+sync；QSA subset 用实际 live | Stage A：改用 mapped/host plan 提供 `live/parents`，删除这两处 D2H+sync（或落到 pre-stage/draft handoff）；`facts.env_on` 由新 captured/tree mode 控制；`tree_forward_rows` 用稳定 row device 帧缓冲；eager 路径保持相同语义（gate 用 actual live 或 width 若等价）；Stage B：新增 `capture_tree_verify_accept` / `SpeculativePhase::TreeVerifyAccept` body 分支，只录树 verify+accept，不录 commit/D2H；`capturing` 不再禁用树。 | 大；需与 dflash-tree/qsa-prompt 现有改动协调；先做 Stage A 的 D2H 消除，Stage B 才改 capture body。 |
| `src/models/common/text_arch/execution/text.cpp`：`target_verify_batch` PLE 块（`:2588-2735`）、dense masked attention（`:3562-3610`）、GDN tree 验证（`:3798-4030`） | dense/QSA tree attention 已用 device frame 指针（`tr.cache_positions/visible/valid_nodes`, `tr.kv_k/kv_v`），无 host D2H；GDN tree 在 host 调 `tree16_gdn_plan_row`（`:3999-4020`）生成 `plans` 后按计划 host launch（`tree16_gdn.cpp:70-200`）；PLE tree 用 `parents_host` 做 `ple_tree16_hash_rows`（`ple_layer.cpp:641-668`） | dense attention：无需改 kernel，只需保证 row device frame 指针稳定、visible/valid 每轮更新；GDN：新增 device plan buffer 读取的 verify 路径（固定步骤循环/谓词），`tree16_gdn_plan_row` 只用于 host pre-stage 填 plan 缓冲（Stage A）或移 device（Stage B）；PLE：`window.tree` 由 host 在 launch 前预置（decode pre-stage），captured body 走 `ple_window_preset()` 分支；`tree_parent_` device buffer 每轮由 pre-stage 更新/映射。 | 大；GDN 是本方案最大 kernel 改造；PLE 需扩展 `pre-stage` API 与 `capture_embedding` 边界。 |
| `src/models/common/text_arch/execution/tree16_gdn.h/.cpp`：`Tree16GdnRowPlan`/`tree16_gdn_plan_row`（h:130-200）、`tree16_gdn_verify`（cpp:50-200，host 逐 row/step `cudaMemcpyAsync`+kernel）、`tree16_gdn_commit_path`（cpp:204-226） | verify 按 host plan 逐 step launch；commit 用 host `licensed_count` 构造 `GdnReplayPathFoldRow` 调 `gated_delta_net_replay_fold_path` | verify：新增 `Tree16GdnDevicePlan`（[batch][16] steps: node/restore/save/flags，device 可读）；新增/改 kernel 按 plan 固定最大步骤执行（每步 restore/save 用 device 谓词；或一个 kernel 遍历 DFS 栈），host capture body 循环固定 16 步或单持久 kernel；commit：新增 `tree16_gdn_commit_path_device(rows device path/counts...)`，`GdnReplayPathFoldRow` 的 count 从 device `licensed_counts` 读（修改 `ops::gated_delta_net` replay fold path 签名/新增 device-count 版本）；删除 draft.cpp 的 counts D2H+sync（`:2588-2598`）。 | 大；数值必须与现有 `tree16_gdn_verify`/commit 逐位一致（已验证的 GDN fold/gate 语义不可破坏）；先写 host parity 测试覆盖 4-copy DFS 计划→device plan 序列化。 |
| `src/models/common/text_arch/execution/ple_layer.cpp`：`PleTextStage::begin`（`:611-700`）、`PleLayerRuntime::apply`（`:299-307`）、`ensure_ready` tree parent 上传（`:780-788`）、`PleTextStage::commit_path`（`:920-975`）；`program/storage/ple_state.cpp`：`commit_verify_capture`/`commit_verify_path`（`:65-90`） | tree verify 在 body 内 `begin`（host hash rows/parents）+ `ensure_ready` 内 parent H2D；tree accept 内 `target_verification.cpp:126` 调 `commit_verify_path`（`PleTextStage::commit_path` 里 D2H counts/path + `cudaStreamSynchronize` `:938`）；chain 已有 capture-safe `commit_verify_capture` + `finish_verify_after_graph` 分离 | verify：decode pre-stage 用 mapped plan 构造 `PleStepWindow{...tree}` 调 `begin`；扩展 captured body 的 `ple_window_preset()` 分支支持 tree（device parent 缓冲由 pre-stage 更新；`df2_tree16_ple_conv_add_norm` 已读 device parent）；commit：拆 `PleTextStage::commit_path` 为 device-only（record `layers_[layer]->commit_path`，无 D2H）与 host tail 更新；`PleProgramState` 新增 `commit_verify_path_capture`（类似 `commit_verify_capture`）+ `finish_tree_verify_after_graph(accepted tokens/counts, slots)` 在图外从 egress 推进 `tail_`/`started_`；`target_accept` 树分支调用 capture 版本（由 window_capture/phase 分流）。 | 大；host tail 更新必须使用与 `ple_tree16_commit_tail` 相同的 tokens（注意 `window_ids_`/path vs egress emitted 的差异）；链路径不变。 |
| `src/models/qwen3_8_flash/execution/qsa_layer.cpp`：tree verify（`:445-935`），D2H metadata `:515-545`，scratch acquire/tables `:574-669`，stream prefix pin/copy `:690-750`，prepare/gather/attn `:760-910` | tree QSA 每轮 D2H base/live/table rows + sync；host 建 block_table/stage_positions/base/offsets 上传；host-tier `pin_blocks`/`record_window_release` 在 body 内；`qsa_tree16_acquire_scratch`/`qsa_tree16_record_layer_meta` 在 body；`df2_tree16_attention_masked_bf16`/rk4v4 用 device `visible/valid_nodes/cache_positions` | 新增可重复调用的**tree QSA pre-stage**（在 decode Finish pre-stage 调用）：用 host mapped plan + ingress 计算 base/table row/live、获取/固定 scratch、上传 block tables/stage_positions/base_positions、清零 offsets、host-tier pin 与 stream prefix copy（可 host 在图外 launch copy kernels）、记录 per-layer meta；captured body 里 tree 分支只按预置状态设置 kernel 参数/launch（无 D2H、无 `acquire_scratch` 新分配、无 pin）；QSA kernel 中随轮变化的标量（base/max_table_row/logical_pages/geometry）转 device metadata 或限制 capture 资格为固定最大几何；保证 `visible/valid_nodes/cache_positions` 来自稳定 row device 缓冲。 | 大；`qsa_layer.cpp` 当前被 qsa-prompt 修改（Round 10 round cache），需与 owner 协调；streamed shadow prefix/pin 是最大不确定项，Stage B 先只允许非 streamed BF16/rk4v4 paged。 |

### 4.3 commit 路径（Stage C）

| 文件:函数/行 | 现状 | 目标改动 | 风险/量 |
|---|---|---|---|
| `draft.cpp` tree commit 块（`:2397-2760`）：`df2_tree16_accept_greedy` 再算一遍 `:2434`，KV BF16 `:2571`，GDN counts D2H+sync `:2588-2606`，QSA rk4v4 `:2518-2535`，QSA index tail `:2625-2650`，stream commit `:2673-2715`，egress D2H `:2963` | 接受 kernel 在 `target_accept`（`target_verification.cpp:106`）与 draft.cpp 各跑一次；commit 的 loops host 按层/行 enqueue，输入多为 device path/counts，但 GDN 读 host counts、streamed commit host 有 D2H/tier ops；`core::copy_bytes` egress 在 body 末尾 | 让 `target_accept` 写共享稳定 device `tree_path/emitted/accepted/counts`，draft.cpp 不再重算 accept；Tree commit 图捕获 KV/GDN/QSA 层循环（固定张数、稳定指针）；GDN/PLE 用 device counts；QSA stream commit 移到 Stage D；egress D2H 用稳定的 mapped/egress 区（可保留图尾但需验证其成本，或移至 commit 图后 host wait）。 | 大；与 round10 qsa_stream_runtime 修改、task-80 `graphs.cpp/decode.cpp` 改动需顺序合并；先用 host tests 验证 commit 逐位（KV/GDN/PLE state hash、accepted tokens）。 |
| `src/models/common/text_arch/state/qsa_stream_runtime.cpp`：`qsa_stream_tree_commit`（`:1535-1665`） | 首次 layer 时 D2H base/counts/table_rows + `cudaStreamSynchronize`（`:1569-1589`），host 算/排序 `targets`，host-tier `pin_blocks`/`mark_dirty_global`（`:1619-1622`），device `qsa_tree16_stream_commit_kv`/`_index_tail`，`record_window_release`（`:1666`） | Stage D：host 在图外按 mapped plan/ingress 先算出保守 target blocks（按 full width/所有树列上界）并完成 pin/mark_dirty（或预先 pin 整窗口）；图内只录 device commit kernels，读 device path/counts；去掉 D2H meta cache/sync；`record_window_release` 在图外 launch 后；若 target 计算/释放必须 host 则保持 stream tree commit eager fallback，不能半捕获。 | 大；先统计短 greedy 下 streamed tree 的 verify/commit 占比（`NINFER_QSA_TREE_TIMING`/`NINFER_QSA_TREE_COMMIT_TIM...`），若小可不做；Stage B 默认排除 streamed。 |
| `src/models/common/text_arch/program/speculative/target_verification.cpp`：`target_accept` tree 分支（`:91-130`） | `tree_path` 为局部 `execution.work` tensor，丢弃后 draft.cpp 重算；树 PLE `commit_verify_path`（`:126`）host sync | 使用持久 device tree 输出缓冲；PLE 走 capture-safe `commit_verify_path_capture`；保留 eager 调用（`window_capture()==false`）逐位不变；`accept_trace` 等诊断仅 eager。 | 中；必须保证 chain capture 不回归（tree_rows 空路径不变）。 |

### 4.4 图家族/调度（Stage B/C）

| 文件:函数/行 | 现状 | 目标改动 | 风险/量 |
|---|---|---|---|
| `src/models/common/text_arch/program/decode.cpp`：Finish 选择 `:3080-3130`、tree bypass `:2964-3070`、pre-stage `:3139-3270`、body launch `:3268-3270` | `finish` 选中即 `spec_verify_device_prepare`+QSA pre-pin+PLE stage；tree-eligible 强制 `finish=nullptr` eager；hybrid 默认 off | 新增 tree 图选择：在 host 读取 mapped plan/资格后，选择 `speculative_tree_verify_graphs`（batch=1/width 固定）；tree pre-stage（PLE tree window/QSA tree tables/pin/GDN plan/frame row staging）在 launch 前执行；仍保留 `finish=nullptr` eager 回退（任何 pre-stage/资格失败）；env `NINFER_DF2_TREE16_CAPTURE`（0/1/verify/verify+commit，默认 0）控制；日志 `[tree16] captured verify.../eager fallback reason`。 | 大；与 task-80 正在编辑的同一文件冲突，建议 Stage B 在 task-80 合并后再动；pre-stage 必须可幂等重放失败。 |
| `src/models/common/text_arch/program/graphs.cpp`：DFlash Finish capture `:1389-1450`，新图家族 | 当前只捕获 `speculative_finish_graphs`（DFlash2 Finish verify+accept）；Startup capture 用 representative ingress/frontier | 新增 `speculative_tree_finish_graphs`（或 `tree_verify_graphs`，独立 family，可能再加 commit family），per batch=1（`batch_limit=1` 默认）捕获；capture 时安装 representative 树 plan/frame 元数据并设 `tree16` capture scope；捕获后 `instantiate_graph_family`/upload；树图不进入 chain Finish 的 profile 过滤/`cudaGraphExecUpdate` 路径（避免互相影响）；实例化 VRAM 纳入 `WddmGraphAdmission`/capture allowance；新增 `[spec-tree] captured...` 日志。 | 大；需要与 task-80 的 `graphs.cpp` 变更协调；树图 capture 失败必须 fall back eager 且释放实例。 |
| `program_impl.h`/`round_buffers.cpp`/`program_impl.cpp`：图族存储/round buffer 布局（`program_impl.h:852`、`round_buffers.cpp:244`） | 仅 `speculative_finish_graphs`/`round_graphs` 等；DFlash ingress/egress 单 struct | 增加树图 family 成员/状态；扩展 pinned ingress 或新增 tree round staging buffer；增大 PLE/QSA tree pre-stage 所需 workspace 布局；workspace plan/startup 定价新增固定 device 缓冲（<1 MiB 级）；测试 layout/尺寸。 | 中；改动面广但与 task-80/67 重叠，建议设计评审后再实施。 |
| `src/runtime/engine/model_instance.cpp`：`loop_graph_full_kv`/graph capture allowance（`:8195-8245`）、tree scratch grant（`:8588-8625`）、graph guard（`:8995-9050`） | T=1 捕获需要 full-KV+trim 576；tree scratch 70 MiB 只有在 [1200,1300] band 保持时 grant；图 capture allowance 640 MiB；当前 hybrid off | 不为 tree 捕获新增强制 full-KV/trim 或改 EC；新增 tree 图 family 的 executable VRAM 计入 capture allowance 并在超限时 fallback eager；tree scratch 仍按现有 grant；若 Stage B 复用 full-KV 图路径，则必须明确继承 trim/full-KV 成本并作为 A/B 因子；默认 19000/1300/1200 标准不变。 | 中；与 task-80/wddm-pin 冲突；数值/预算测试需覆盖。 |
| `src/models/common/text_arch/execution/tree16_state.h`/测试 `tests/ops/dflash2/test_tree16_state.cpp`、`tests/runtime/test_dflash2_finish_graph_hybrid.cpp` | 已有 captured-chain 负向门禁（`tree16_captured_chain_gate.py`）、tree readiness/capture bypass host tests、hybrid 默认 off/阈值测试 | 新增 host tests：tree capture 资格（plan ready、streamed=false、headroom、batch=1、width/full extent、GDN plan device、PLE preset）；mapped plan 读取无额外同步契约；commit 图输入计数 device；env 默认 off、显式值/回退；`tree16_capture_bypass_eligible` 与新模式互斥。 | 低-中；先做纯 host 测试，未构建/未 GPU 由 lead 验证。 |

## 5. 缓冲/预算

### 5.1 Mapped/pinned host 与 device staging

- Strata 的 mapped staging 总量（T=16、N=2048）：`h_tok 64B + h_step T*kStepCount*4（约 1–2 KiB）+
  h_pos T*(NH+NKV+IQ)*4（约 2–4 KiB）+ h_tree_parent 2*kTreeCap*4（≤512B）+ h_tree_anc kTreeCap*4（≤256B）+
  h_tree_commit 256B + h_commit ~128B + h_ple T*N*4（~128 KiB）+ h_out ~80B`，加上其他 loop/x/ids/w 缓冲，
  总 <~0.5 MiB；这些是 pinned/mapped host 页，不占 VRAM（映射页仅让 GPU 可见）。
- ninfer 建议：
  - mapped/pinned tree plan+frame meta：8 lanes ×（T/parent[16]/depth或positions[16]/visible[16]/tok[16]）
    ≈ 8×(16×4×4 + 16) ≈ 2–3 KiB；
  - PLE tree pre-stage（ids/valid/slots/hashes/parents）：`ple_tree16_hash_rows` 输出约
    `tokens*batch*kPleHeads*4`；按 kPleHeads=128、tokens=16、batch=8 约 64 KiB；host staging + 一
    device 副本 <~128 KiB；
  - GDN device plan buffer：[batch=8][16 steps] 每步 node/restore/save/flags ≈ 8×16×16B ≈ 2 KiB；
  - QSA tree scratch tables（block_tables[max_table_row+1][max_logical_pages]；dense subset
    `max_logical_pages=(4*S+63)/64`，S=512 → 32；max 64 rows → 64×32×4 = 8 KiB；stage_positions 16×8×4 =
    512B；base 32B；offsets 32B）<~16 KiB；
  - tree output staging `tree_path/tree_emitted/accepted/licensed_counts/licensed_tokens`：≈ 8×16×4×2 +
    8×4×3 ≈ 1.5 KiB，若放 device 固定缓冲则 ~2 KiB；
  - 总计新增 pinned/mapped + device staging **<~0.25 MiB**；不构成 VRAM 预算问题。
- **VRAM**：
  - tree scratch 仍为现有 70 MiB（Round 8 `[tier-plan] tree16 scratch requested=70 MiB granted=70 MiB`；
    `model_instance.cpp:8588-8625` 只在 `[1200,1300] MiB` band 保持且 EC 不降时 grant）。本方案不新增树
    scratch；streamed QSA shadow 的 `qsa_tree16_acquire_scratch` 已有（dense subset `4*S=2048`、32 pages/
    row 等几何，见 `qsa_layer.cpp:560-590`）。
  - **新增图 executable VRAM**：现有 Round 10 hybrid 3 桶捕获实测 `+627 MiB`（`model_instance.cpp:8227`
    注释；capture allowance 640 MiB，6 桶 +525.7 MiB / 3 桶更低）；当前默认 eager 无此占用。一张
    tree verify+accept 图（batch=1）和一张 commit 图的 executable 需实测，**不得假设小**（kernel 节点数
    与链 Finish 同量级，可能约 tens–hundreds MiB）。必须：
    * 在 `graphs.cpp` 的 `WddmGraphAdmission`/capture allowance（640 MiB 级）内定价；
    * 若捕获后 `free_after` 跌进 `[1200,1300] MiB` 带或 WDDM LOW 850 以下，**放弃捕获、保持 eager**；
    * 不靠增加 EC trim 或减少 full-KV KV pages 给树图腾地方（默认 19000 MiB host arena / full-pin /
      1300 MiB band 不变）；如果 Stage B 复用 full-KV T=1 捕获路径，它继承 +162 MiB KV、EC trim 576
      的既有代价（Round 10 已测），不能把该代价算成树捕获收益。
    * tree graph 捕获后写 `[spec-tree] capture measured +X MiB` 日志；A/B 记录 free_after、WDDM 慢窗、
      `[tier-plan]` 与 `[graph] capture measured`。
  - **结论**：mapped/staging 不破 1300 MiB 带；tree scratch 已由现有机制授权；**风险在 tree 图的可执行
    内存与是否必须走 full-KV/trim**。默认必须保守：capture 失败/预算不足自动回退 eager；任何默认
    开启需 lead 用 GPU A/B 证明净收益与 band 不破。

### 5.2 哪些 kernel 需要读 mapped/device 动态指针

- **不需要** kernel 直接读 mapped 主机内存的（只要 staging 到稳定 device 缓冲，图外 H2D/pre-stage）：
  - dense masked attention：`df2_tree16_attention_masked_bf16`（`text.cpp:3599`）读 `cache_positions/
    visible/valid_nodes` device 帧数组和 KV scratch；
  - QSA tree attention：`qsa_tree16_attention_masked_rk4v4` / `df2_tree16_attention_masked_bf16`
    （`qsa_layer.cpp:869-905`）读 device frame 的 `visible/valid_nodes/cache_positions`、device KV 列；
  - `df2_tree16_stage_kv_bf16`、`df2_tree16_gather_hidden_bf16`、`df2_tree16_accept_greedy`
    (`target_verification.cpp:106`/draft.cpp:2434) 读/写 device 缓冲（accept 的 ids/parent 是 device）；
  - `df2_tree16_commit_kv_bf16`、`qsa_tree16_commit_kv`、`qsa_tree16_commit_index_tail`、
    `qsa_tree16_stream_commit_kv`、`qsa_tree16_stream_commit_index_tail`、`df2_tree16_ple_commit_path`
    已读 device `path/counts`（PLE 的 `PleLayerRuntime::commit_path` 传 device path/counts，kernel 本身
    capture-friendly；host 包装里的 D2H 才要拆）。
- **需要新增 device 动态输入/改 kernel 的**：
  1. **GDN 树 verify**：`tree16_gdn_verify` 的 per-row `Tree16GdnRowPlan` 目前是 host 结构，kernel 逐
     step 由 host 调（`tree16_gdn.cpp:70-200`）；图内必须换成 device plan buffer → 新的固定步骤/谓词
     kernel（或持久 DFS kernel）。这是唯一必须改算法 kernel 的地方（PLE/QSA 已有 device 元数据，只是
     host 规划移出 body）。
  2. **GDN 树 commit**：`ops::gated_delta_net_replay_fold_path` 的 `GdnReplayPathFoldRow.licensed_count`
     是 host 值；需要新 overload/新 kernel 读 device `licensed_counts`（或接受 device plan）。
  3. **PLE tree verify 的 parent 数组**：`df2_tree16_ple_conv_add_norm` 已读 device `tree_parent`
     （`ple_layer.cpp:300`），但 `PleTextStage::ensure_ready` 从 host `window_tree_parents_` 上传
     （`:780-788`）；需在 pre-stage 每轮更新稳定 device parent 缓冲（或图内 copy mapped→device）；
     不需要改 kernel 签名，只要保证 pre-stage 先于图 replay。
  4. **QSA tree per-round 标量**：`qsa_layer.cpp` 目前把 base/live/table_rows/max_table_row/max_logical_pages
     等 host 值作为 kernel/scratch 几何参数（`:515-590,809-905`）。若图内每轮 base/live/table row 不同，
     需把这些变成 device step metadata（如 Strata 的 `kStepPos/kStepNKv/kStepNBid/kStepWidth`）或把
     capture 资格收紧到固定几何（base 在同一桶/固定 table row——不建议，重蹈 frontier 桶）。Stage B
     建议先只允许**固定 base/table row 形状**或要求这些参数进入 device 数组，不能把 capture 时 host
     值烘死。
  5. **commit 层循环**：KV/GDN/QSA 的 host `for(layer)` 可在 capture 时记录成图（每层 kernel 节点参数
     是稳定 device 指针）；但 `qsa_stream_tree_commit` 的 host D2H meta/`pin_blocks`/`mark_dirty_global`
     不能在图内；Stage D 前保持 streamed eager。
- **mapped 直接读**：Strata 的 mapped staging 是给图内 `copy_i32_from_mapped` 的源；ninfer 若严格照抄，
  则上述 device 帧数组/计划数组可由 mapped 源通过图内 copy 节点刷新（需 kernel 读 device 目标）；
  更简单的等价实现是**图外 H2D 到固定 device staging**（现有 `loop_cd_flags` 模式，`decode.cpp:3170-3176`），
  图内只读 device；两者都不需要 kernel 直接解引用 host mapped 指针（除 Strata 风格的 mapped 目标本身
  是 device-visible 地址）。建议先用图外 H2D（改动小、易验证），若每轮 H2D 调用开销可测且大于收益，
  再换成 Strata 式 mapped + 图内 copy。

## 6. 分阶段实施与验收

### Stage 0 — task-80 门禁（必须先完成；本任务只定义门禁）

- 前置：task-80 给出 captured Finish T=1 慢的根因与修复/结论；GPU A/B（lead）：
  `HYBRID=0`（eager）vs `HYBRID=1, MAX_FRONTIER=2047`（tree OFF，d12）短 42/128 与 7K（7K 应 eager）：
  captured 短链 decode **≥ eager 117.4 量级**（允许噪声，建议 ≥110 且 accept 29.7% 不变），7K eager
  不因 full-KV/trim 低于 70；并给出 full-KV+trim 576 的独立代价（若 >5–10%，需可调 trim/不强制 full-KV
  的图方案或结论保持 T=1 eager）。
- 若 task-80 结论是“T=1 Captured Finish 无益/不可修”，则 **tree 捕获不立项为默认路径**；仅保留
  Stage A 元数据/设备 plan 改造作为 eager tree 成本优化，Stage B/C 需改为独立窄图且仅 opt-in 实验。

### Stage A — host 可见树元数据 + 设备 plan（不捕获；默认不影响任何现有路径）

- 改动：§4.1 全部；§4.2 中 draft.cpp D2H 去除（或改 mapped）、GDN device plan 缓冲/pre-stage、
  PLE/QSA 的 host pre-stage 提取（接口化但可仍由 eager 调用）；默认 `NINFER_DF2_TREE16_CAPTURE=0`。
- 验收（host-only + lead GPU）：
  - 现有测试：`ninfer_tree16_state_test`（`tests/ops/dflash2/test_tree16_state.cpp`）、
    `test_tree16_round_cache` 等、`ninfer_dflash2_finish_graph_hybrid_test`、`ninfer_tree16_captured_chain_gate`
    （已有负向门禁，tree ON + captured 时必须仍走 chain/eager）；
  - 新 host 测试：mapped plan 读取无额外同步；device plan 与 host `tree16_gdn_plan_row` 序列化一致；
    PLE tree pre-stage/commit device-only host 测试（有/无 PLE 路径）；tree eligibility 不变；
  - GPU A/B（tree ON 显式 `NINFER_DF2_TREE16_CAL=1`，HYBRID=0）：短 greedy 42/128 d12/d7、7K/64K；
    对比 Stage A 前后输出/接受率逐位一致，decode 不降（目标小幅改善/不变）；日志无 D2H/sync 增量。
- 风险：改 `draft.cpp` 时与 dflash-tree 当前改动冲突；数值不变是硬门禁。

### Stage B — tree verify+accept 捕获（commit 仍 eager；默认 off）

- 改动：§4.5 新图家族 `speculative_tree_finish_graphs`（batch=1，非 streamed、BF16 paged 或 rk4v4
  dense-equivalent）；decode tree 选择/pre-stage；`graphs.cpp` capture；`tree16_state.h` facts/ENV
  `NINFER_DF2_TREE16_CAPTURE=verify`（或 `1`）；仍保留 eager fallback。
- 验收：
  - 负向：tree OFF 时零树图捕获、行为与 Stage A/默认捕获路径逐位同；tree ON 但资格不满足（streamed、
    多 batch、grammar、frontier+width>4S、headroom 不足、mapped plan 不可用）必须回退 eager 并打印原因；
  - 正向（GPU A/B，`NINFER_DF2_TREE16_CAL=1`，HYBRID=0，短 greedy 42/128，paged BF16 + rk4v4 各一组）：
    * 输出 greedy ids 与 eager tree 逐位一致（tree 本身非逐位 chain，但 capture 不能改数值；以 eager
      tree 为基准）；
    * captured tree decode **≥ eager tree**（当前 eager tree 约 89.7–92 tok/s / 24.7% d12）；若
      captured tree 仍低于 eager tree，停止 Stage C，报告差异；
    * accept 率与 eager tree 相同；
    * 启动日志 `[spec-tree] captured ... profiles=...`、free_after/band 正常；无 WDDM 慢窗。
  - 预期收益上限：Round 10 同步合并未提升吞吐，Stage B 可能仅有小幅收益；不要为“默认 ON”硬推。

### Stage C — tree commit 捕获（paged BF16/rk4v4；默认 off）

- 改动：§4.3：dispose 重复 accept、稳定 device tree path/counts；GDN/PLE device-count commit；KV/
  QSA index tail/KV 层循环进 commit 图；egress/host tail 更新图外；`NINFER_DF2_TREE16_CAPTURE=verify+commit`
  （或 `2`）；streamed 仍 eager。
- 验收：
  - 逐位：captured verify+commit 的 KV/GDN/PLE/QSA state hash、accepted tokens、greedy ids 与 eager tree
    完全一致（可复用 Round 7/8 的 state hash 与 `tree16_gdn_commit_round` 标记；注意 `tree_gdn_committed`
    egress flag 要由 capture 路径正确置位，避免 prefill pending fold 二次折叠）；
  - GPU A/B：captured tree decode ≥ eager tree，accept 相同；host `NINFER_DFLASH_PHASE_TIMER` /
    `NINFER_QSA_TREE_TIMING` 显示 commit 不再每层 sync；无额外 VRAM band 破坏；
  - 若 commit 图 executable VRAM 加 capture 后 > allowance，自动 fallback 到 Stage B（verify-only 或 eager）。

### Stage D — streamed QSA tree commit 捕获 + 泛化（batch>1/multi-lane）

- 改动：§4.3 的 `qsa_stream_tree_commit` host 预 pin/目标上界与设备 kernel 分离；`record_window_release`
  图外；QSA tree kernels 的 per-round 参数 device 化；batch>1/lane 泛化（如 graph key batch/lane 或
  device row indirection）。
- 验收：streamed QSA（rk4v4，262K 配置但短 frontier）tree ON captured vs eager：ids/state 一致、decode
  ≥ eager tree；7K/64K 仍 tree-ineligible 走 captured chain/eager 不变；C2/C4/C8 不回归；默认仍 off，
  是否默认由 lead 决定。

### 每阶段通用 GPU A/B 命令（lead 执行；本任务未跑）

- 构建（Round 10 同款）：`cmd /c "call H:\vs_ide\VC\Auxiliary\Build\vcvars64.bat >nul && ninja -C build-win
  ninfer-serve ninfer_dflash2_finish_graph_hybrid_test ninfer_tree16_state_test ..."`（按新测试目标名调整）。
- 固定参数（Round 10 基线）：`--max-context 262144 --max-concurrency 8 --prefill-chunk 4096 --kv-dtype
  rk4v4 --controller-mode auto --kv-capacity auto --kv-residency-slack-mib auto --kv-evict auto
  --wddm-evictable-budget --preserve-thinking --default-max-tokens 65536 --vision --spec dflash2
  --draft-tokens 12`；短 greedy 42→128、7K→48、64K→48；每臂新进程、干净 env。
- 臂：A `HYBRID=0, TREE=0`（eager chain）；B `HYBRID=0, TREE=1, CAPTURE=0`（eager tree）；C
  `TREE=1, CAPTURE=verify`；D `TREE=1, CAPTURE=verify+commit`；streamed 组 `--kv-streamed` 配置另跑
  `CAPTURE=D`（或 fallback 日志）。
- 记录：decode tok/s、accepted X/Y (%)、输出 ids/hash、`NINFER_SPEC_ROUND_TIMING`、`NINFER_DFLASH_PHASE_TIMER`
  （若树轮 eager）、`NINFER_QSA_TREE_TIMING`、`[tier-plan] free_after/EC/KV`、`[graph] capture measured`、
  WDDM 慢窗、`[tree16]` / `[spec-tree]` 日志；验收门禁见各 Stage。

## 7. 风险与未决

1. **task-80 根因未定**：captured Finish 在 T=1 短链/7K 的 -47%/-61% 尚未解释；如果它来自 CUDA Graph 在
   这套 Finish 体上的固有问题（而非包络/seat/full-KV），tree 捕获同样不会快。**在 G0 没通过前不做 Stage B**。
2. **树成本是计算主导**：Round 10 的同步合并 10→1 没有提升吞吐；GDN per-node verify+accept 重跑、
   O(base) masked attention、selector 重复 GEMM 才是主要成本（`tree16-cost-opt-round10.md` §4.1）。捕获化
   只能去掉 host 编排/launch 开销，**收益预期应保守**；若目标是短 greedy 默认体验，优先做 EV 宽度裁剪、
   GDN 树 verify/commit 优化、masked attention tiled、selector 复用投影，而不是先做捕获。
3. **捕获图 VRAM/时间**：tree verify/accept + commit 两张图 executable 可能 tens–hundreds MiB；现有
   `[graph] capture measured +627 MiB`（3 桶 hybrid）与 640 MiB allowance，加上 tree scratch 70 MiB 仍在
   band 内只是现有值；不得默认开启或砍 EC/KV/降 1300 带。
4. **streamed QSA tree commit** 的 host-tier `pin_blocks`/`mark_dirty_global`/D2H meta 是捕获最大不确定项，
   可能始终保持 eager fallback；Stage D 前不改默认。
5. **pointer 稳定性/多 lane**：ninfer 的 frame 是 per-lane；captured tree graph 必须 per-row 或 device
   indirection（active_lanes），不能烘死 capture 时的 lane 指针；workspace 地址、target_accept 局部
   `tree_path` 复用、egress 缓冲都要固定并做 capture-time/重放一致性测试。
6. **数学/数值一致性**：tree 本身相对 chain 已有非逐位舍入差（Round 8 §8.1），capture 不能新增数值
   差异；验收以 eager tree 为基准逐位/state hash，同时报告 chain 作为用户可见质量参考。GDN plan
   device 化、PLE commit 拆分、QSA pre-stage 任一改动都要做 parity tests。
7. **与并行任务冲突**：task-80（decode.cpp/graphs.cpp/model_instance.cpp）、task-73/79（draft.cpp/
   qsa_layer/qsa_stream_runtime/pack_drafter）、task-67（dflash-tree）等都在同一批文件；Stage A/B 必须
   在 task-80 合并、Round 11 现有改动收敛后再排期，避免图/ingress/round buffer 冲突。

## 8. 最终建议（给 lead）

- **Top 结论**：strata 的 tree 捕获是“窄 verify 图（按 T，mapped 元数据注入）+ 独立 commit 图 + host
  walk/commit 在图外”，不是 ninfer 当前“monolithic Verify+Accept Finish 图”的同类物；ninfer captured
  Finish 在 T=1 的慢应首先由 task-80 在 frontier 包络/full-KV+trim/seat pre-stage/PLE staging/D2H 这些
  ninfer 特有变量上定因。**在 task-80 证明 captured Finish（tree OFF）至少不慢于 eager 前，不建议实施
  Tree-16 捕获，更不建议默认开任何捕获图。**
- **若继续推进**：推荐顺序 `Stage 0 task-80 → Stage A（host 可见树元数据 + device GDN plan + PLE/QSA
  pre-stage 提取，仍 eager）→ Stage B（verify+accept 图，opt-in，commit eager）→ Stage C（commit 图，
  paged BF16/rk4v4）→ Stage D（streamed）`；每阶段默认 off、eager fallback、独立 A/B；树默认保持 OFF
  （Round 10 已为 OFF），除非 lead 另有明确产品决定。
- **不推荐**：现在复用 `speculative_finish_graphs`/`DecodeGraphFamily` 的 frontier 桶与 full-KV+trim 路径
  去捕获 tree 轮；把 mapped 元数据仅理解为“把几个 D2H 改 mapped”而忽略 GDN/PLE/QSA 的 host 规划、QSA
  streamed commit host-tier、per-row/lane 指针与图 VRAM 预算。
