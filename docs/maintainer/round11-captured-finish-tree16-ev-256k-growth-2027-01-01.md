# Round 11（2027-01-01）：captured Finish 根因、Tree-16 EV 宽度/自动门禁、≥256k d7 vs d12、growth-defer 验证

延续 round 10（v1.4.3-rtx4090）遗留的四项边界。仓库 master 起点 `7ba144dea`；本轮新增提交
见 §6。所有 GPU A/B 均为 build-win 新二进制（10:48:44 重链，含本轮全部改动）、干净 `NINFER_*`
环境、每臂新进程。

## 1. captured Finish 在 T=1 比 eager 慢：根因确认（task-80 wddm-pin + lead GPU 验证）

### 根因（代码 + 计时证据）

- captured Finish 的 target verify 走 `ffn.cpp` 的 **device-only verify placement**
  （`spec_verify_place`，由 `SpecVerifyGraphScope(finish != nullptr)` 打开）：每层
  `moe_pool_admit` → `moe_pool_seat` → `expand_split_from_device_batch` →
  `moe_split_mask_and3` → masked `routed_swiglu(AddResidual)`，并发布 mapped-host seat mirror、
  `moe_doorbell_wait_ready` 等待 host upload 线程把 changed experts 经 PCIe 上传进 GPU 池
  （ffn.cpp:1982–2060 / 3476–3513；日志 `[spec-verify] captured verify split layer:
  admit->seat->expand->mask3->masked routed_swiglu`）。
- 本模型 `[host] static host-leg feasible: complement=14640 <= host_slots=31447 (total=30720
  pool=16080)`：约一半专家属 host complement；宽 verify 每层 top_k×width = 8×13 = 104 route
  values 触发逐层换座 + 上传（`[poolupload-prepare]` 首轮 125–145 ms，之后 ~1.5 ms/轮），41 层
  ×~0.75 ms ≈ **+30–40 ms/轮**，与 frontier 无关。
- eager Finish（`finish == nullptr`）走 host-known split：`fetch_ids_only` + `ensure()` + GPU
  masked + `split_host_routed_ffn` CPU-half/merge；不做 device admit/seat/upload 循环，也跳过
  captured-only 的 `spec_verify_device_prepare`/`pre_pin_qsa_verify`/PLE stage/`UploadServerRound`；
  CPU-half 计算在 `dflash_decode_batch` 的 launch 段同步完成（~40–48 ms），GPU wait ≈0。
- 次要发现（未改，供参考）：`graphs.cpp` 每个 Finish profile 捕获前只
  `prepare_representative(code_warm.min=0,batch)`，使 QSA capture 时 `pass_visible_host=13` /
  `visible_blocks=4` / `direct_decision.union_bound=4`，所有桶都录 direct-capture；默认 2047
  短/7K 的 eager 也是 direct 所以不是当前主因，但 32767/262143 桶（eager demand）和 round 9
  64K 实验可能受影响，高阈值不应启用。

### GPU 诊断（d12，诊断 env：`NINFER_DFLASH_CAPTURE_TIMING=1` 等；绝对 decode 受诊断打印影响，臂间相对可比）

| arm | 短 42/128 decode / accept | 7K 7,129/48 decode / accept | 64K 64,555/48 decode / accept |
|---|---|---|---|
| A eager 基线（HYBRID off） | 79.1 / 29.7% (98/330) | 52.1 / 17.9% (31/173) | 39.5 / 12.7% (27/212) |
| B full-KV+trim576 + eager（HYBRID=1, MAX=1） | 77.9 / 29.7% | 44.1 / 15.2% (29/191) | 39.4 / 12.7% |
| C 短 captured（HYBRID=1, MAX=2047） | **44.1 / 29.7%** | 44.4 / 17.5% (30/171) | 42.2 / 12.7% |
| D = C + FORCE_EAGER=1（同捕获/显存布局，eager body） | **86.1 / 29.7%** | 45.0 / 15.2% (29/191) | 43.7 / 12.7% |
| E 7K captured（HYBRID=1, MAX=8191） | 44.4 / 29.7% | **17.8 / 17.5%** (30/171) | 41.5 / 12.7% |
| E2 = E + FORCE_EAGER=1 | 84.7 / 29.7% | **48.8 / 15.2%** (29/191) | 41.6 / 12.7% |

- `[spec-finish-t]`（`NINFER_DFLASH_CAPTURE_TIMING=1`）：captured（graph=1）短轮
  `prepare≈1.5–2.1 ms, prepin≈0.01, ple≈0.9–1.5, launch≈0.5–1.3, wait=35.8–77.0 ms`；7K captured
  轮 `wait=43.9–232.9 ms`；eager（graph=0）`launch=40–48 ms`（CPU-half 主机计算）、`wait=0.002 ms`。
  → 慢的是图内 device verify/seat-upload/doorbell 等待，不是 cudaGraphLaunch 本身，也不只是
  host 前置（prepare/prepin/ple 合计仅 ~3–5 ms）。
- C vs D、E vs E2 同布局对照：短 44.1 vs 86.1（-49%）、7K 17.8 vs 48.8（-64%）；B vs A 显示
  full-KV+trim576 自身只带来很小代价（短 79.1→77.9；64K 39.5→39.0；7K 受轨迹影响 52.1→44.1）。
- 7K accepted：E 17.5% (30/171) ≈ E2 15.2% (29/191) ≈ A 17.9%；round 10 观察到的 6.4% 未在本轮
  复现（不同 trajectory/drafted 轮数；短链 captured 与 eager accepted 逐位相同 98/330）。
- 结论：在 host-complement 占约一半专家的本模型上，T=1 captured Finish 结构性慢于 eager；
  **hybrid 默认继续保持 off（T=1 eager，device index）**，`NINFER_DFLASH2_FINISH_GRAPH_HYBRID=1`
  仅作 opt-in 实验。真正修复需要 `ffn.cpp`/`expert_stream.cpp` 提供 graph-safe 的
  host-complement 路径（例如图内读 mapped host alias，或重设计 seat/upload 预置），属 L 级改动，
  留待后续；高阈值桶（8191/32767/262143）在修复前不应启用。
- 本轮新增诊断/工具（默认行为不变）：`NINFER_DFLASH2_FINISH_GRAPH_FORCE_EAGER`（保留捕获布局
  强制 eager body，用于同内存对比）、`NINFER_DFLASH_CAPTURE_TIMING=1`（`[spec-finish-t]` 每轮
  分段时间）、`NINFER_POOL_ADMIT_CHECK=1`（captured 后 `graph_pool_admit_check`）。

## 2. Tree-16：Strata EV 宽度 + 自动门禁已移植；EV 提升 8–15% 但仍低于链，默认保持 OFF（task-81/82）

### 已落地（dflash-tree，默认行为不变：Tree-16 仍 OFF）

- `src/ops/dflash2/dflash2_tree16.h`：
  - 自动门禁 `df2_tree16_cal_allowed(explicit, draft_conf_positive, draft_tokens, greedy_no_grammar)
    = explicit || (!draft_conf_positive && draft_tokens>=8 && greedy_no_grammar)`；
    `kTree16CalAutoDefaultOn = false`（单点可翻）；显式 `NINFER_DF2_TREE16_CAL=0/1` 永远优先；
    未设 env 时 `df2_tree16_cal_enabled()` 返回该 flag（当前 false，与 round 10 同）。
  - EV 选择器（纯 host，`NINFER_DF2_TREE16_EV` 默认 off）：`Tree16EvSelector` 适配 Strata
    Rtx30SpecSelector —— 上下文桶 3072/12288、`est_ms(T)` 先验成本表 + GDN 拒绝惩罚、reach 驱动
    `choose_tree16_T`（palette {2,3,4,6,8}，`MAXT=16` 可放开 {12,16}，默认 max_width=8）、
    1.5% 迟滞、EWMA/树校准/1.6× spike 剔除/0.12ms floor `observe()`。env：
    `NINFER_DF2_TREE16_EV_MAXT/_HYST/_GDN_MS/_BASE_MS/_STEP_MS/_CAL`。
- `pack_drafter.{h,cu}`：`build_tree16_verify_frame(..., int node_limit=0)`，>0 时只激活前 T 个树
  节点（矩形列数仍 width=k+1，`[T,width)` inert tail，valid_nodes=T）。
- `draft.cpp`：每 lane `Tree16EvSelector`；proposal/Finish 的 tree 开关改用
  `df2_tree16_cal_round_enabled(...)`；EV=1 时用完整预算跑 selector 后按 EV 选 T，
  `ev_nodes<2 || plan.is_linear_prefix(ev_nodes)` 回退链（`invalidate_tree16_frame()`），否则
  `build_tree16_verify_frame(node_limit=ev_nodes)`；EV off 时行为与旧一致。PROBE 追加 `ev=T chain=0|1`。
- 测试：新增 `tests/ops/dflash2/test_tree16_ev_width.cpp`（palette/cap/max_width、reach 衰减、
  低 reach→2、默认 max_width=8、MAXT=16→16、GDN 惩罚、context buckets、迟滞、observe、auto gate
  各条件/显式优先/unset 默认 off、EV env 解析），注册 `ninfer_tree16_ev_width_test`；g++/MSVC/nvcc
  编译与既有 tree16 测试全过。
- 残余：EV=1 每行 Forward 多一次 `read_tree16_plan` D2H+sync；verify 矩形仍 width=k+1；`observe()`
  未接（无在线 ms[T]）；4090 先验未实测，由 env 调参。

### GPU A/B（短 greedy 42/128，两 prompt A=Fibonacci、B=sieve；GPU 暖机后复测；HYBRID=0）

| arm | prompt A decode / accept | prompt B decode / accept |
|---|---|---|
| chain d12（CAL=0） | 120.1 / 29.7% (98/330) | 90.2 / 20.7% (89/429) |
| tree d12 满宽（CAL=1） | 90.3 / 24.7% (93/377) | 81.8 / 22.1% (90/407) |
| **EV d12**（CAL=1 EV=1，默认 maxT=8） | **101.6 / 23.1%** (92/399) | **88.2 / 19.0%** (88/462) |
| EV d12（MAXT=16） | 100.9 / 22.4% (92/410) | 88.5 / 18.9% (87/460) |
| tree d7 满宽 | 103.3 / 39.3% (92/234) | 79.2 / 29.8% (85/285) |
| **EV d7** | **111.0 / 39.2%** (93/237) | **90.3 / 32.8%** (87/265) |

- EV 宽度分布（默认 maxT=8）：d12 `{3:2, 4:29, 6:25, 8:12}` + 19 次线性前缀回退链；
  d7 `{3:6, 4:23, 6:27, 8:13}` + 23 次回退。MAXT=16 时偶选 12。
- EV 相对满宽 Tree-16：decode 提升 **+12.5%**（d12 A）/ +8%（d12 B）/ +7.5%（d7 A）/ +14%（d7 B），
  d7 短 B accept +3pp；但相对链仍 **-15% decode、-6.6pp accept（d12）/-6.5pp（d7）**。
- 验收标准（accept ≥ 链−2pp 且 decode ≥ 链×90%）**未达成** → **Tree-16 默认保持 OFF**
  （`kTree16CalAutoDefaultOn=false`）；EV 作为 opt-in 保留（`NINFER_DF2_TREE16_CAL=1
  NINFER_DF2_TREE16_EV=1`），显著优于满宽 Tree-16。`NINFER_DF2_TREE16_SINK` 保持 off。

### Strata tree verify/commit 捕获化方案（task-82 audit-3，只读）

- Strata 的树图与 ninfer Finish 图不同：verify 按**验证宽度 T** 建独立树 bank 图
  （`exec_tree_[bank][T]`，capture 后 upload+sync 预热），mapped host staging
  （`h_tree_parent_`/`h_tree_anc_`/`h_step_`/`h_pos_`/`h_ple_`）由图内 `copy_i32_from_mapped`
  注入 device 数组；**没有 frontier 分桶包络**；commit 是独立预捕获 `commit_tree_exec_`（图内
  `gdn_tree_commit_layers`/`qsa_tree_compact_kv_layers`/PLE hist copy），host 只写 mapped
  commit 表后 `cudaGraphLaunch`；host greedy walk 在图外。Strata 没有 eager verify 基线。
- ninfer 迁移真正阻碍是 host 规划/调度而非 mapped buffer（<~0.25 MiB）：GDN tree verify 的
  host plan 逐 step launch（`tree16_gdn.cpp`，需 device plan 缓冲/kernel）、PLE tree commit 的
  D2H+sync（需仿 chain `commit_verify_capture`/`finish_verify_after_graph` 拆 device commit）、
  QSA tree verify 的每轮 D2H/pin/record_window_release、commit 的 GDN counts D2H+sync、per-lane
  tree frame 不能烘死指针；另树 scratch 70 MiB 已有，但捕获图 executable VRAM 需实测（hybrid
  3 桶实测 +627 MiB）。
- 推荐 **先过门禁 G0**（task-80 证明 tree OFF 时 captured Finish 短/7K ≥ eager 且 accept 不降）
  再进入 tree 捕获；阶段 Stage A（mapped 元数据/去 sync，仍 eager）→ B（独立 verify 图）→
  C（commit 图）→ D（streamed/paged 与多 batch）。审计判断：round 10 把 tree QSA verify/accept
  sync 10→1 吞吐未变，主成本在 GDN per-node/GDN accept 重跑、O(base) masked attention、selector
  重复 GEMM 等 GPU 计算，**捕获化收益可能有限**，不应为它牺牲 Tree-16 默认 OFF 或 1300 MiB 带。
  详见 `tree16-capture-plan-round11.md`。

## 3. d7 vs d12 在 ≥256k 上下文（task-84 lead GPU）：d7 仍全面胜出，console 默认 k7 保持

手动 serve（干净 env、dead LMCache endpoint、同 prompt、greedy、d12/d7、tree off、hybrid off）：

| prompt tokens | d12 prefill / TTFT / decode / accept | d7 prefill / TTFT / decode / accept |
|---|---|---|
| 230,242（QSA 文档 540k chars，out 48） | 2.95k / 78.9s / 49.7 tok/s / 13.1% (28/214) | 3.21k / 72.7s / 60.2 / 16.1% (24/149) |
| **257,774（602k chars，out 48，总 257,822）** | 2.85k / 90.9s / 58.2 / **11.5% (27/234)** | 3.12k / 83.3s / **66.6 / 20.1% (27/134)** |

- 在 ≥256k 上下文窗口（257,822 tokens），d7 的接受率（20.1% vs 11.5%）、decode（66.6 vs 58.2）、
  prefill（3.12k vs 2.85k）均优于 d12；230k 处同向。task50 的「k12 fastest at 262k」结论在本轮
  ≥256k 实测中不成立（至少在 257k prompt / 48 输出、当前代码与默认配置下）。console 默认
  `_Q4NATIVE_DFLASH2_LONG_DRAFT_DEFAULT=7` 保持；显式 `--draft-tokens` 仍优先。
- 最长 prompt 的 prefill 从 64k 的 ~3.9k 降到 ~2.9–3.2k（QSA window 32768 blocks < prompt
  ~57–64k blocks，host-tier demand 增多），属既有行为。

## 4. state-profile QSA growth defer：live 复现 + keep 公式修正 + 确定性 GPU 验证（task-83）

### live 现场（v1.4.3，旧 1682 公式）

- live 引擎（d7/tree off/hybrid off，10:20 启动）：空闲期 state lanes 8→…→2→1，pool headroom
  12782→12849→13341→13632；到 small band 后：
  `[state-profile] QSA resize deferred: reason=settling ...` → `device-headroom` →
  `[state-profile] QSA preflight refused: free=1436.2 MiB need_device=2155872256 need_host=3212836864
  staging_keep_mib=1682 state_lanes=1 target(slots=32768 window=131072)`（共 5 次，free
  1372–1509）→ retry-backoff/device-headroom 循环；`qsa_stream_slots=16384 /
  window_blocks=32768` 保持不变，pool 13632 / free≈1373–1537。随后冷 59,538-token prompt：
  **prefill 4.01k tok/s**（TTFT 15.4s，cache 0%），arena on 232 MiB，denied=0。日志副本
  `.temp/perf/live_round10_stateprofile_console.log`（428 行）。
- 设计确认：pool 在 defer 期间仍可上涨（floor 只在 at_target 分支生效；defer 时 free≈1373–1509
  远低于 2056/1904，EC 又永不缩容资助 growth）；prefill 快靠 232 MiB arena（need 208≤232 不再查
  free）与 task-77 兜底，现场 denied=0 / 4.01k 证明有效。

### tier-ssd 修正（默认值变更）

- keep 公式由「reserve 978 + budget cap 384 + margin 320 = 1682」改为
  「reserve 978 + **实际授予 arena** + margin 320」：v1.4.3 arena 232 → **keep = 1530 MiB**；
  无观测/显式 budget 才回退 1682。`need_device` = delta + old_layer + keep：16384→32768 为
  340+34+1530 = **1904 MiB**（1996488704 B）；4096→32768 为 595+8.5+1530 = 2133.5 MiB。
- 原因：1682 会过阻 armA 场景（state slots=2 时启动 QSA slots 回落 4096；旧公式 need 2285.5 >
  free 2170 → 错误 defer，prefill 退到 ~2.5–2.6k）；修正后 armA 4096 need 2133.5 ≤ free~2170
  → 允许 growth。
- 退避：preflight refusal 计数 + 复用 `qsa_state_profile_retry_delay_ms` 5s→10s→20s→40s→60s
  上限；preflight 行追加 `backoff=... refusals=...`；RetryBackoff 每周期只打印一次；成功/at_target/
  disable/恢复时清零。floor 自动跟随 keep（显式 env 仍优先）。
- 测试：`prefill_staging_policy` 新增 keep/need 与退避用例（含 live 2155872256/1996488704、
  armA 2396520448/2237136896、1→5000…5→60000），ALL PASS；g++/MSVC 语法与目标构建通过。

### GPU 验证（新 binary，d7，clean env）

| arm | 环境 | 观测 |
|---|---|---|
| defer | `STATE_IMAGE_DEVICE_SLOTS=2, QSA_STREAM_SLOTS=16384, EXPERT_CACHE_MB=13700` | start slots 16384/32768 lanes=2 pool 13623 free 1330；80s 后 lanes=1 free 1558：`QSA preflight refused: free=1555.6 MiB need_device=1979711488 need_host=3212836864 staging_keep_mib=1514 state_lanes=1 target(32768,131072) backoff=5000 ms refusals=1`；下一次 free=1470.6、backoff=10000 refusals=2；几何保持 16384/32768；冷 59,538 prompt **prefill 4.03k**（TTFT 15.4s，cache 0）；arena on **216 MiB**、denied=0 |
| growth | `STATE_IMAGE_DEVICE_SLOTS=2, QSA_STREAM_SLOTS=16384`（EC 12800） | start lanes=2 free 2211；small-state growth 于 free_before=2125.6 放行（≥1904）：slots 16384→32768、window→131072、free_after 2015.0；冷 59,538 prompt **prefill 3.84k**（TTFT 16.1s，cache 0）；arena on 232 MiB、denied=0 |

（defer 臂 arena 216 MiB 是因 EXPERT_CACHE_MB=13700 下该次 staging worst 更小；keep 自动为
978+216+320=1514，与公式一致。）

## 5. 本轮文件与测试

- task-80：`program/planning/graph_profiles.{h,cpp}`（FORCE_EAGER 解析）、`program/decode.cpp`
  （FORCE_EAGER 分支、`NINFER_DFLASH_CAPTURE_TIMING` 每轮分段日志、`NINFER_POOL_ADMIT_CHECK`）、
  `tests/runtime/test_dflash2_finish_graph_hybrid.cpp`、`docs/maintainer/captured-finish-t1-rootcause-round11.md`。
- task-81：`src/ops/dflash2/dflash2_tree16.h`（EV selector/自动门禁）、`pack_drafter.{h,cu}`
  （node_limit）、`execution/draft.cpp`（EV 接线/round gate/PROBE）、`tree16_verify.h` 注释、
  `tests/ops/dflash2/test_tree16_ev_width.cpp`、`tests/ops/dflash2/tests.cmake`、
  `docs/maintainer/tree16-ev-width-round11.md`。
- task-82：`docs/maintainer/tree16-capture-plan-round11.md`（只读审计）。
- task-83：`runtime/engine/engine_core.h`（keep 按实际 arena、退避、floor 跟随）、
  `execution/prefill_staging_policy.h`（`prefill_keep_mib`/`qsa_growth_need_device_bytes`）、
  `tests/runtime/test_prefill_staging_policy.cpp`、`docs/maintainer/prefill-growth-defer-verify-round11.md`。
- task-84：仅实测与文档（本节），无源码改动。
- Host 测试：`tree16_ev_width`、`tree16_state`(1,078,454)、`tree16_verify_frame`、`tree16_plan`、
  `tree16_tail_sink`、`tree16_round_cache`(65)、`qsa_tree16`、`dflash2_finish_graph_hybrid`
  （含 FORCE_EAGER 断言）、`prefill_staging_policy`（含 keep/need/退避）、`linear_topk_logz`(62)、
  `loop_index_placement`、`controller_recipe`、`cache_prefix_publish`、`prefill_merge_throughput`、
  `prefill_host_tier_serial`、`qsa_resize_refusal`。
- GPU 验证：captured Finish 6 臂（§1）、Tree-16 EV 6 臂（§2）、growth-defer 2 臂（§4）、
  256k d7/d12 2 组（§3）。

## 6. 默认值结论与残余

- **保持不变**：hybrid Finish capture 默认 off（T=1 eager + device index）；Tree-16 默认 off
  （EV/SINK/tree 捕获均为 opt-in）；console draft tokens k7；1300 MiB free band / 19000 MiB host
  arena / WDDM 850–1100 标准不变。
- **变更**：state-profile staging-keep 默认 1682 → **1530 MiB**（按实际授予 arena 计算）；
  preflight refusal 退避 5→10→20→40→60s；`[adaptive-seat-policy]` 已去重（round 10）。
- **提交/发布**：见 `manifest.json` task220 与 GitHub release（v1.4.4-rtx4090）。
- **残余/下一步**：
  1. captured Finish T=1 修复需 `ffn.cpp`/`expert_stream.cpp` graph-safe host-complement 验证
     路径（图内 mapped host alias 或 seat 预置），L 级；修复并通过 G0 前不做 tree 捕获。
  2. Tree-16 EV 仍低于链（-15% decode / -6.5pp accept）；后续可接在线 `ms[T]` observe、验证
     矩形裁剪、GDN/PLE/QSA device 侧优化，或按 audit-3 Stage A→D 评估捕获收益。
  3. `NINFER_DF2_TREE16_EV` 每行多一次 read_tree16_plan D2H+sync，可合并到 Finish 预检。
  4. 高阈值 hybrid 桶的 QSA direct-capture 记录问题（representative frontier=0）未改；高阈值
     继续不启用。
  5. delay 后的 backoff 日志现约 3 行/分钟（60s 上限），仍会在长时空闲时持续。
