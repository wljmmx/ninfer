# task-69：262K/C8 DFlash2 性能回退审计与最小恢复（QSA index host / loop full-KV / recipe）

- 日期：2027-01-01（task-69 round 9）。范围：`v1.2.1-rtx4090..HEAD`（HEAD `e13f1312c`），对照
  `v1.1.0-rtx4090`。仓库工作树当时还有其它 task 的 staged/untracked 改动（CMake/sm75/README/
  draft.cpp/tree16_state.h/pack_drafter.*/qsa_stream_runtime.cpp/qsa_layer.cpp/tests），本文与本次
  代码改动未触碰它们。
- 写范围：`src/core/controller_recipe.h`、`src/core/controller_mode.h`、
  `src/runtime/engine/model_instance.cpp`、`src/runtime/engine/engine_core.h`、
  `src/models/common/text_arch/program/program_impl.cpp`、`graphs.cpp`（只读，归 task-67）、
  `src/ops/gated_residual/wide_pair_policy.h`、`tests/`、`docs/maintainer`。
- 未跑 GPU、未提交、未部署。`graphs.cpp`/`draft.cpp`/`decode.cpp` 的 DFlash2/Finish/Tree16
  建议归 task-67（dflash-tree）；QSA runtime/诊断归 task-68（qsa-prompt）。
- 相关文档：task-68 `docs/maintainer/qsa-prefill-regression-2027-01-01.md`（未提交）；
  `three-tier-memory-design-2026-12-31.md` §16/§17；`qwen4-kv-streaming-design.md` §102/§108/§156；
  `qwen4-qsa-sparse-gqa-occupancy-redesign.md` §117；`unified-controller-recipe.md`。

## 0. 结论摘要

1. **主因（高置信）：v1.4.0 `cd081272f` 把 262K/C8 的 QSA index 平面从 Device 搬到 mapped pinned
   host，并且无条件作用于 auto-discover 的 T=1 bypass 默认路径。** v1.1/v1.2.1 recipe 写
   `NINFER_QSA_INDEX_LEAF_HOST=0`，262K 时 leaf+coarse 都在 Device；v1.4.0 删掉该默认，并在
   `discover_loop_adapter_for_artifact()` 与显式 adapter 分支对任意启动写 `LEAF_HOST=1`、
   `COARSE_HOST=1`。live 日志 `leaf_index_host=1 mapped_pinned_leaf_mib=660.0` /
   `coarse_index_host=1` 即此路径。indexer 每层每步跨 PCIe 读 host index；历史实测 leaf host 单独
   使 prefill -25%（1m/C1 16k prompt 7.34k→5.52k），95k prompt 2.0–2.1k→2.7–2.9k。
2. **联动项（同样来自 v1.4.0）：`edcf8c559` 的 full-KV 图驻留 + `cd081272f` 的固定 576 MiB
   expert-cache trim。** 它们是为「T=2 graph」服务的，却在 `loop.loaded()`（含 T=1 bypass）时
   无条件启用；与 T=1 的 v1.2.1 几何（device index、不强制 full KV、EC14000/12800 无 trim）不同。
   只把 index 搬回 Device 而不关 full-KV/trim 会 VRAM 超卖（见 §4.2 估算），因此本次联动修复。
3. **已落地的安全修复**：T=1 默认恢复 recipe 的 device leaf index、不请求 host index、不启用
   full-KV 覆盖/trim；只有启动实际请求 looped T>=2 时才走 host index + full-KV + trim 的现有
   T2 图计划。显式 operator env 永远优先。T=1 将回到 v1.2.1 的 eager regime（图 guard 因
   host-backed KV 跳过；v1.2.1 是 `graphs.cpp` forced-eager 门禁，原因不同、结果相同），预计
   free VRAM 约 1.4 GiB → ≥约 2.5 GiB（估算，见 §4.2）。
4. **独立/次因（需 GPU 验证，不阻塞主修复）**：
   - DFlash2 Finish 图 batch_limit=1（`441a8c313`，**v1.1.0 前就存在**，不是新差异）；C8 下
     batch 2..8 全 eager。A/B `NINFER_DFLASH2_FINISH_BATCH_MAX=0/2/4/8`（task-67）。
   - v1.4.0 Tree16 默认 ON 后每轮每 lane 的 selector/frame 与 Finish 预检 D2H+sync（task-67
     正在加 host-only 门禁，未落地）；A/B `NINFER_DF2_TREE16_CAL=0`、`NINFER_DF2_TREE16_CAPTURE=0`。
   - v1.3.0 `c4c813876` 把 tier-0 词表前缀 head 接入 DFlash2 proposal（Auto 默认 65,536/248,320
     行、hold 32）；可能影响接受率（候选，未 GPU 验证）。A/B `NINFER_MTP_TIER0_VOCAB=0`、
     `NINFER_MTP_TIER0_LOG=1`、`NINFER_DFLASH2_PACK_HEAD=linear`。
   - v1.4.0 `wide_fuse_red`/wide/NG4 默认 ON：只影响 HC T=9..32 宽验证窗口，预期中性/正向；
     A/B `NINFER_HC_BF16TC=0`（及 `_NG4=0`、`_FUSE_RED=0`）。
5. **确认不是 v1.2.1→HEAD 新变更**：auto-safe 阈值（22750/24300/22000）、C8 near state8 /
   EC12800 / QSA slots16384、`NINFER_CONTROLLER_ACTIVE_CONCURRENCY=8`、state<->EC/pool dial/
   prefill decode turns、host static seats/full pin/leg graph 配方、QSA streamed 默认与 slots/
   window、tier 预算标准（1300 band / WDDM 850–1100 / arena 19000 / headroom 1024）两版一致；
   live pool 12109 与 v1.2.1 的差异来自 576 trim，不是 engine_core 策略变更。

## 1. 现场基线与回退量

- 基线（用户）：`262K/C8/rk4v4/--prefill-chunk 4096 --spec dflash2 --draft-tokens 12`（或 7）在
  v1.1/v1.2 decode ~100 tok/s、prefill 3k+。
- 当前 live（v1.4.1）：长 agent prompt（49k–60k）decode **22–61 tok/s**、prefill **2.05–2.28k**、
  DFlash2 d12 接受率 **11–26%**（14–20% 居多）；短 greedy 42/32 54.4 tok/s（tree bypass eager）；
  短 non-greedy 16.9 tok/s。
- 启动日志：`[recipe] auto-safe: free_gpu_mib=23036 heavy=1 -> near (EC=12800 qsa=auto state=8
  chunk=4096)`；`[recipe] gate=default variant=q4native family_policy=q4native-resident-262k
  mode=auto C=8 ... 37 env defaults`；`[ctl] expert pool dial ceiling 12109 MiB`（后 14985/15222）；
  `[spec-finish] batch_limit=1 requested_batches=8 captured_batches=1 profiles=6`；
  `[qsa-stream] layers=10 blocks_per_row=65536 n_blocks=1048576 n_slots=16384 block_bytes=2176
  host_tiered=1 host_total_mib=21760 window_blocks=32768 pinned_window_mib=680`。
- v1.4.0 live MTP C8 快照（design doc §16.5）：`used=23159.9 MiB reserve=3116.73 free=1403.7
  expert_pool=12109.5 qsa_slots=16384`；短两次请求 2.39s/0.83s。
- stress C4 round7：`[loop] graph: KV fully resident 18725/18725 page(s) (+1042 MiB device);
  expert cache 14000 -> 13424 MiB (trim 576 MiB)`；`[host split] OVERCOMMITS FREE RAM`。

## 2. 版本时间线与提交证据

标签（git tag 核对）：`v1.1.0-rtx4090=f1e4bcfec`、`v1.2.0=ccae27db7`、`v1.2.1=17dfb31fc`、
`v1.3.0=b0907668c`、`v1.3.1=bccedac6a`、`v1.4.0=190151e50`、`v1.4.1=9d0955ee8`；HEAD
`e13f1312c`（仅 docs closeout 8）。

| 提交 | 日期 | 所在 tag | 内容/影响 |
|---|---|---|---|
| `441a8c313` | 2026-12-25 | v1.1.0 前 | `dflash2_finish_batch_limit` 默认 1；C8 Finish batch>1 eager。**pre-existing** |
| `c4c813876` | 2026-12-30 | v1.3.0+ | tier-0 词表前缀 head 接入 DFlash2 proposal（Auto 65536/hold32，Perf 131072/hold8）；接受率候选 |
| `b0907668c` | 2026-12-31 08:44 | v1.3.0+ | `restore stock graph decode and auto KV graph capture`：移除 loaded+bypass forced-eager 门禁；autoload 一度 opt-in（后恢复）；eager host-tier QSA pin；auto KV retry 0 headroom；262K static host-leg 默认回退 |
| `bccedac6a` | 2026-12-31 10:10 | v1.3.1+ | `262K/C8+1M auto KV capacity and three-tier KV closure`：自动容量声明 C×ctx 逻辑页，并加入 resident cap（多余 KV host-backed）、QSA dirty writeback、auto retry |
| `28752a39d` / `dc2577c4f` | 2026-12-31 11:05/11:19 | v1.4.0+ | 恢复 autoload 默认 ON / 随后 revert；最终由 `edcf8c559` 确定默认 ON + 默认 T1 |
| `edcf8c559` | 2026-12-31 11:36 | v1.4.0+ | 默认 T1（`NINFER_LOOP_DEFAULT_PASSES=1`）、T=2 容量；streamed-QSA 大 C8 上 `loop_graph_full_kv = loaded && use_cuda_graph` 强制 full-KV 驻留；trim 初版公式 = extra KV bytes + 384 MiB margin 向上 64 MiB（约 2377+384） |
| `cd081272f` | 2026-12-31 11:56 | v1.4.0+ | 删 recipe `NINFER_QSA_INDEX_LEAF_HOST=0`；discover 与显式 adapter 分支无条件 `LEAF_HOST=1`+`COARSE_HOST=1`；trim 改为固定 **576 MiB**（`NINFER_LOOP_GRAPH_EC_TRIM_MB` 可覆盖，0 关闭）。提交说明称默认 T1 不变，目的为 runtime T=2 full-KV graph |
| `190151e50` | 2026-12-31 23:09 | v1.4.0+ | closeout 7：Tree-16 默认 ON、wide/NG4/FUSE_RED 默认 ON、SSD resize 与 captured-tree gates |
| `9d0955ee8` | 2027-01-01 00:32 | v1.4.1 | round 8：DFlash2 streamed QSA + Tree-16 with graph；short greedy tree-eligible 轮 bypass Finish graph；长 262K 不在 tree 子集保持 captured chain |
| `e13f1312c` | 2027-01-01 | HEAD | docs closeout 8 |

## 3. 逐项审计（v1.2.1 vs HEAD）

### 3.1 `controller_recipe.h` / auto-safe

- auto-safe 阈值 `full_below_mib=22750.0`、`heavy_full_below_mib=24300.0`、`near_floor_mib=22000.0`
  在 `17dfb31fc/b0907668c/bccedac6a/190151e50/HEAD` 完全相同（当前 L172–174）。
- `recipe env` 名称集合 v1.2.1 vs HEAD 的**唯一差异**是 `QSA_INDEX_LEAF_HOST`（v1.2.1 有
  `add("NINFER_QSA_INDEX_LEAF_HOST","0")`，HEAD 被 `cd081272f` 删除）。其余 `HOST_STATIC_SEATS`
  （recipe 本就不发；family defaults 在找到 expert profile 时 `set_env_default`，v1.2.1 相同）、
  `HOST_LEG_GRAPH=1`、`HOST_LEG_GRAPH_BATCH=C`、`HOST_FULL_PIN=1`、`STATIC_PLACEMENT=1`、
  `KV_AUTO_LANE_TOKENS=262144`、`EXPERT_CACHE_MB`、`STATE_IMAGE_DEVICE_SLOTS`、
  `QSA_STREAM_SLOTS`（C8 不发→auto 16384）、`ALLOW_BIG_PREFILL_CHUNK=1`、
  `PREFILL_KEEP_TAIL_CAPTURE` 等两版一致。
- C8 near 几何（state8 / EC12800 / QSA slots16384）v1.2.1 已有（task-44/task-56）；v1.1.0 才是
  EC14000/state1。C8 `NINFER_CONTROLLER_ACTIVE_CONCURRENCY=8` 两版一致。
- 结论：auto-safe/recipe 本身不是新回退源；回归来自 recipe 少了一行 + model_instance 新增覆盖。

### 3.2 QSA index 平面位置（主因）

- v1.1.0/v1.2.1：recipe `LEAF_HOST=0`；family defaults 仅在 q8-only 且 C>=4 时
  `set_env_default LEAF_HOST=1`（被 recipe 的 0 压住），`COARSE_HOST=1` 仅 `max_context>262144`。
  所以 262K/C8 时 **leaf+coarse 都在 Device**（v1.2.1 无 discover 覆盖）。
- v1.3.1 `bccedac6a`：family defaults 仍设 LEAF_HOST=1（C>=4），但 recipe 仍写 0；discover 尚未
  设 host index。q4native 262K 仍是 device index。
- HEAD：`cd081272f` 删除 recipe 0；`discover_loop_adapter_for_artifact()`（L3555 起）在 auto-load
  发现 adapter 后无条件 `set_env_default(LEAF_HOST,"1")`、`set_env_default(COARSE_HOST,"1")`；
  `normalize_engine_options()` 的显式 `NINFER_LOOP_ADAPTER` 分支（L3578 起）同样无条件设。
  即使默认 T=1 bypass、即使容量只是 T=2 预留，也生效。
- 262K/C8 `n_blocks=1,048,576` 时 index 平面总量（task-68 §2/§3）：leaf keys 1280 MiB +
  leaf scales 40 MiB + coarse keys 320 MiB + coarse scales 10 MiB = **1650 MiB**，v1.2.1 在 VRAM，
  HEAD 默认在 mapped pinned host（live `mapped_pinned_leaf_mib=660.0`、`coarse_index_host=1`、
  `pinned_host_total_mib=1525.0`）。QSA indexer 的 coarse screening/leaf refine 每个 query、每层
  跨 PCIe 读 host。
- 历史性能证据：`qwen4-kv-streaming-design.md` §102 host leaf 单独使 1m/C1 16k prompt prefill
  7.34k→5.52k（-25%）、decode 109.7→88.5；§117 同 recipe 12k 5.44k→6.6k、95k 2.0–2.1k→2.7–2.9k；
  `qwen4-qsa-sparse-gqa-occupancy-redesign.md` §117 称 leaf host 是 8k 上下文悬崖。与当前
  prefill 3k+→2.05–2.28k、decode ~100→22–61 方向/量级吻合。**尚未 GPU A/B 确认本机幅度。**

### 3.3 LOOP autoload / full-KV / trim / 图捕获

- autoload 默认：v1.2.1 与 v1.4.0/HEAD 都是默认 ON（`b0907668c` 曾 opt-in，`28752a39d`/
  `edcf8c559` 恢复）；NINFER_LOOP_AUTOLOAD=0 可关。35B artifact 自动发现 sibling loop adapter。
- 启动深度：`edcf8c559` 起默认 `NINFER_LOOP_BYPASS=1`、`NINFER_LOOP_DEFAULT_PASSES=1`，容量
  `NINFER_LOOP_PASSES=2`；`loop_adapter_load()` 的 `cfg.default_passes` 默认=num_passes，但 discover
  写 default=1；`loop_runtime_from_env()` 在 BYPASS 非空且首字符非 '0' 时 `loop_set_bypass(true)`。
  因此默认 T=1，runtime `/control/loop t2` 才进入 loop；引擎在 bypass 时把 `loop_mode` 固定为 1，
  避免 controller mode 自动把 auto 提到 default_passes（engine.cpp L328 注释）。
- 图捕获：v1.2.1 `graphs.cpp` 在 `loop_adapter().loaded()` 且 `loop_adapter_bypass()` 时把
  `ordinary_batch_limit` 设为 0（T=1 无 captured schedule，forced eager）；`b0907668c`（v1.3.0）
  移除该门禁并恢复 stock graph/T1 图捕获（T1 bypass 捕获并重放当前 schedule；loop 切换释放并重捕获）。
- v1.3.1 `bccedac6a`：Automatic KV 容量声明 C×ctx 逻辑页，超过 `capacity_curve.minimum` 的页
  在 Device 放不下时由 Host arena/SSD backing 承担（`strides.resident_cap_page_groups`）。
  若 KV 有 host-backed 页，`model_instance.cpp` 图 guard（~L8973）打印
  `[graph] skipped: KV residency may need a Host fetch inside the step` 并关图（eager）。
- v1.4.0 `edcf8c559` + `cd081272f`：`loop_graph_full_kv = loop_adapter().loaded() &&
  options.use_cuda_graph`（在 streamed QSA + host tier 场景），覆盖回 full-KV 驻留（C4 stress
  日志 18725/18725、+1042 MiB device；C8 的额外 KV 页更多，具体以日志为准），并把 EC 扣
  576 MiB（HEAD 固定值）以保住 1300 band；index 移 host
  买单。**默认 T=1 bypass 也触发**，这是相对 v1.2.1 的新组合。
- live 图是开的（v1.4.1 日志有 host-leg allowance / graph capture；`[loop] graph: KV fully
  resident...`）；因此当前 T1 并非 v1.2.1 的 eager，而是「full-KV + trim + host index + graph ON」。

### 3.4 `engine_core.h`（active concurrency / state<->EC / pool dial / turns）

- 以下策略在 v1.2.1（`17dfb31fc`）已存在，HEAD 未改变默认：
  `[ctl] prefill decode quota`（L300）、`[ctl] engine active concurrency` / `active_concurrency_`、
  `[state-slot-major] idle shrink base`、`state<->EC dynamic eligible`、`[ctl] expert pool dial
  ceiling`（v1.2.1 L7675 / HEAD L8502）、state/EC credit、idle shrink 延迟 `20000 ms`、cooldown
  `60000 ms`（`expert_path_control.h` L205/207，v1.2.1 同）。相关提交 `2c9df32db`、`951489e52`、
  `bf32353b2`、`78d0a0d12`、`ba2959732` 均在 v1.2.0/v1.2.1 tag 内。
- HEAD `engine_core.h` 的新增主要是 telemetry/QSA resize/tier 接口；未改上述默认策略。
  live `[ctl] expert pool dial ceiling 12109 MiB` 的起点来自 576 trim（recipe EC12800→12224），
  之后动态升至 14985/15222；不是 v1.3/v1.4 新策略。
- 本次未修改 `engine_core.h`；无需 host 测试变更。

### 3.5 `program_impl.cpp` / `graphs.cpp` 图默认

- `program_impl.cpp` v1.2.1→HEAD 的 diff 多为 telemetry/SSD tier/WDDM/QSA epoch/loop/graph
  host-leg/static seat；`host_leg_graph_env_enabled()` 正确处理显式 "0"。除下述 Finish batch=1
  （pre-existing）和 task-67 的 Tree16/Finish 同步外，未发现 v1.2.1→HEAD 的新默认直接拖慢。
- `graphs.cpp::prepare_graphs` `finish_batch_limit = mtp ? max_concurrency :
  dflash2_finish_batch_limit(max_concurrency)`；`graph_profiles.cpp` L77–98：env unset/空→1，
  `=0`→max_concurrency，N→min(N,max)，非法→1+warn。`441a8c313`（v1.1.0 前）引入，**不是新差异**，
  但 C8 active concurrency=8 时 batch 2..8 Finish 全 eager（task-67 已确认 seat capacity 限制与
  `spec_capture_covered` 逐 batch 跳过逻辑）。
- 本次未改 `graphs.cpp`/`program_impl.cpp`。

### 3.6 `wide_pair_policy.h`（v1.4.0 默认 ON）

- `190151e50`（task-62）将 wide/NG4/FUSE_RED 设为 unset/空即 ON（`env_default_on`），HC T=9..32
  才走 `hc_fused_pair_wide`；显式 0/false/off/no 关闭。`max_tokens=32`、`hc_mix_scratch` 默认 ON
  由 text_prefill mix 决定，`general_capacity` 不变；小 chunk 最坏 +0.85 MiB，不改显存标准。
- DFlash2 d12 Finish batch1 width=13 会命中 wide，预期加速/中性；GPU A/B
  `NINFER_HC_BF16TC=0`（及 `_NG4=0`、`_FUSE_RED=0` 分项）。不是 prefill 3k+→2.2k 的主因假设。

### 3.7 tier 预算 / tier-0 vocab / Tree16 / round8（候选）

- `53b86d8f1`/`24470494a`（v1.4.0 前）：tier 预算未改标准（1300 band、WDDM 850–1100、
  arena 19000、auto headroom 1024）；live `[tier-plan]` C4 stress 显示 `ec_req=13424 ec_grant=13424`
  （explicit EC 未额外降），EC 降 576 来自 loop trim。不是首要。
- `c4c813876`（v1.3.0）：tier-0 前缀 head 接入 DFlash2 proposal（`draft.cpp` L1155/L1339、
  `text.cpp` L860、`layer_capture.h`）；Auto 65536 行/hold 32，Performance 131072/8；accepted
  token 超出 rows 才 hold 全头。v1.2.1 无此路径，可能影响接受率；**候选、未 GPU 验证**。
  A/B：`NINFER_MTP_TIER0_VOCAB=0`、`NINFER_MTP_TIER0_LOG=1`、`NINFER_DFLASH2_PACK_HEAD=linear`。
- Tree16（`190151e50` 默认 ON）：`df2_tree16_cal_enabled()` unset/truthy 默认 ON；
  `df2_tree16_scratch_requested` 对 DFlash2。`draft.cpp::propose_dflash2_pack_one` 每轮每 lane 跑
  `select_tree16`（quant_rows + gemm_half + selector + build_tree16_verify_frame），即使长前缀
  `frontier+width > 4*selection_blocks` 不 tree-eligible；Finish 预检在 facts.env_on 时逐行
  `valid_nodes` D2H + `cudaStreamSynchronize`（C8 batch>1 Finish 全 eager 时每轮逐行同步）。
  task-67（dflash-tree）确认正在修（host-only 预门禁），**尚未落地代码**，本报告不依赖其工作树
  改动；A/B `NINFER_DF2_TREE16_CAL=0`、`NINFER_DF2_TREE16_CAPTURE=0`。
- round8 `9d0955ee8`：`decode.cpp` L2957+ `tree16_eager_round` 仅对短 greedy tree-eligible 轮
  bypass Finish graph；长 262K 不在 streamed tree 子集（frontier+width>4*S），保持 captured chain，
  不是长请求主因。

### 3.8 结论表（默认生效值）

| 项 | v1.2.1 | HEAD（修复前） | 本次修复后默认 T=1 |
|---|---|---|---|
| recipe `QSA_INDEX_LEAF_HOST` | 0（显式） | 未设置 | 0（显式） |
| 262K/C8 leaf/coarse index | Device/Device | Host/Host（discover） | Device/Device |
| LOOP autoload / 启动 T | ON / T1 bypass | ON / T1 bypass | ON / T1 bypass |
| 图捕获 T1 | forced eager（graphs.cpp 门禁） | ON（full-KV 清 guard） | 关闭（KV host-backed guard skip；eager） |
| KV 驻留（T=2 容量） | 无自动 cap（v1.2.1） | full-KV（C4 stress 18725/18725，+1042 MiB；C8 更多） | 自动 cap=minimum（多余 host-backed） |
| EC（C8 near） | 12800 | 12800−576=12224（pool~12109） | 12800（无 trim） |
| state/active concurrency | 8/8 | 8/8 | 8/8 |
| auto-safe | 22750/24300/22000 | 相同 | 相同 |
| QSA slots/window | 16384 / 32768 | 16384 / 32768 | 16384 / 32768 |
| Finish batch limit | 1 | 1 | 1（task-67 候选） |
| wide/NG4/FUSE_RED | 默认 OFF | 默认 ON | 默认 ON（A/B 可关） |
| tier-0 vocab（DFlash2） | 无 | Auto ON（65536/32） | 同（候选 A/B） |
| Tree16 | 无 | 默认 ON | 同（task-67 修复中） |

## 4. 已落地代码修复（未提交）

### 4.1 改动

1. `src/core/controller_recipe.h` L591–597：恢复
   `add("NINFER_QSA_INDEX_LEAF_HOST", "0");`（v1.1–v1.3.1 一致）；注释说明 host 默认由
   model_instance 在 looped T>=2 时请求，显式 operator env 仍优先。
2. `src/core/controller_mode.h` L630–656：新增纯 host helper
   `loop_startup_looped_requested()`，复刻 `loop_runtime_from_env()` 的启动语义：
   `NINFER_LOOP_BYPASS` 非空且首字符非 '0' → false；否则容量 = `NINFER_LOOP_PASSES`（默认 2，
   非法/非数字按默认），`<2` → false；`NINFER_LOOP_DEFAULT_PASSES` 未设/空 → true（默认=容量
   >=2）；否则 >=2 才 true。auto-discover 写入的 `BYPASS=1`/`DEFAULT_PASSES=1` 会解析为 T=1。
3. `src/runtime/engine/model_instance.cpp`：
   - `discover_loop_adapter_for_artifact()` L3550–3558：仅当 `loop_startup_looped_requested()`
     时 `set_env_default LEAF_HOST/COARSE_HOST = "1"`；T=1 默认不设，让 recipe 的 0 生效。
   - `normalize_engine_options()` L3572–3581：显式 `NINFER_LOOP_ADAPTER` 分支加同一条件；显式
     adapter 无 bypass/default=1 时（默认深度=passes>=2）仍请求 host index。
   - `construct_model_once()` L7849–7871：把 `loop_graph_full_kv` 从
     `loop.loaded() && use_cuda_graph` 收紧为再要求
     `tier_env_truthy(LEAF_HOST) && tier_env_truthy(COARSE_HOST)`（两平面都在 mapped host）。
     这样 T=1 默认（device index）不会开启 full-KV 覆盖与 576 trim，而是走 bccedac6a 的自动
     resident cap，KV 多余页 host-backed → 图 guard 跳过 → eager，避免 VRAM 超卖；T>=2 或显式
     host-index 启动保持 v1.4.1 的 full-KV + trim + graph 行为不变。
   - 更新 discover 顶部与 full-KV 段注释以反映新条件。
4. 测试：
   - `tests/test_controller_recipe.cpp` L1019–1022、L1042–1045：断言 near/C8 recipe env 含
     `LEAF_HOST=0`、不含 `COARSE_HOST`（保持 family/loop 决定）；L1063–1093：helper 各 env 组合
     （显式 adapter 默认 T>=2、PASSES=4、PASSES=1、BYPASS=1+DEFAULT=2、BYPASS=0+DEFAULT=2/1、
     auto-discover DEFAULT=1）。
   - 新增 `tests/runtime/test_loop_index_placement.cpp`：用临时伪 artifact（`looped/*.safetensors`）
     调真实 `normalize_engine_options()`，覆盖 7 个场景：discover T1 默认不设 host；BYPASS=0+
     DEFAULT_PASSES=2 设 host；显式 LEAF=0 覆盖优先且 COARSE 仍设；显式 adapter 默认 looped 设
     host；显式 adapter BYPASS=1 / DEFAULT_PASSES=1 不设；AUTOLOAD=0 不设。
   - `tests/cmake/RuntimeTests.cmake` L156+：注册 `ninfer_loop_index_placement_test`
     （LIBRARIES `ninfer_engine ninfer_runtime_support ninfer_core`，同 normalize_repeatable）。

### 4.2 行为与显存估算（非实测）

- T=1 默认（修复后）：device leaf+coarse index（+1650 MiB vs live host），无 full-KV 覆盖
  （C8 释放 ≥1042 MiB 额外 KV device，C4 stress 日志值作下界；回落到 bccedac6a 自动 cap），
  无 576 trim（EC +576 MiB），净 **≥约 +1184 MiB free** → 由 live v1.4.0 快照 `free=1403.7`
  估算 **≥约 2.5 GiB** free；远离
  WDDM 慢窗（历史 free<300–350 MiB 慢）。实际值受 state/EC 动态、slots/state 分配影响，必须
  GPU 检查 `[qsa-stream] free_after_mib`/`[tier-plan]`。
- 图：T=1 时 `resolution.kv_host_residency_active` 为真（自动 cap 把 extra lanes KV 放 host），
  `model_instance.cpp` ~L8973 图 guard 关闭 `use_cuda_graph` 并打印 `[graph] skipped: KV
  residency may need a Host fetch inside the step` → eager。与 v1.2.1 的 forced-eager 结果一致
  （v1.2.1 因 graphs.cpp 门禁；这里因 KV host residency guard）。若 lead 希望 T=1 同时 graph
  ON + device index，需要另调 VRAM（例如更激进 trim/降 EC、或允许 full-KV+device index 的显存
  预算），本次未做。
- T>=2 启动（`NINFER_LOOP_BYPASS=0 NINFER_LOOP_DEFAULT_PASSES=2`，或显式 adapter 默认）：
  discover/显式分支设 host leaf+coarse → full-KV 覆盖 + trim + graph 与 v1.4.1 相同（仅
  `loop_graph_full_kv` 多要求 env 两平面 truthy；默认路径满足）。
- 显式 operator env：`LEAF_HOST=0`/`COARSE_HOST=0` 始终通过 `set_env_default` 保留；此时即使
  T>=2 或 looped，full-KV 条件要求两平面都 host，任一为 device 则不启用 full-KV 覆盖（安全
  退回自动 cap，可能图跳过）。A/B 时注意这是联动语义。
- **风险/边界**：
  1. 默认 T=1 启动后 runtime `/control/loop t2`：KV 计划已按 T=1 自动 cap（多余页 host-backed），
     运行时切换 T=2 仍能执行（eager），但不会得到 full-KV graph 计划；图重捕获预计跳过/回落
     eager（代码路径推断，未 GPU 验证）。若需要 runtime T2 图，要么显式 T2 启动，要么重新评估
     VRAM 取舍（cd081272f 的原目的即 runtime T2 graph）。
  2. `loop_graph_full_kv` 新条件用 env 两平面 truthy 判定；`NINFER_QSA_INDEX_COARSE=0`（无 coarse
     平面）时即使 T>=2 也不启用 full-KV（安全，但不复现原 T2 行为）；如需支持可再细化。
  3. 修复只针对 q4native recipe 默认路径与 LOOP host-index 默认；`apply_qsa_streamed_profile_defaults`
     对 C>=4 的 family `LEAF_HOST=1` 仍存在（recipe 0 优先；非 recipe 场景 v1.2.1 行为一致）。
  4. 未改 `wide_pair_policy.h`/`engine_core.h`/`program_impl.cpp`/`graphs.cpp`/`draft.cpp`/
     `decode.cpp`；DFlash2 次因与 task-67 的修复仍待落地与 GPU A/B。

### 4.3 主机验证

- `tests/test_controller_recipe.cpp`：MSVC 19.x `/std:c++20 /EHsc /O1` 独立编译（include
  `src`/`include`/CUDA 13.5），运行输出 `controller recipe: ok`，exit 0（含新增 helper/env 断言）。
- `cl /Zs`（语法检查，build-win-tests 同 flags，输出到默认无写入/仅语法）：修改后的
  `src/runtime/engine/model_instance.cpp` 通过；新增
  `tests/runtime/test_loop_index_placement.cpp` 通过。
- `git diff --check`：本次 4 个源文件/测试 + 新文件无空白错误；仓库 `README.md` 仍有其它 task 的
  untracked 冲突标记（未触碰）。
- **未做**：完整工程构建（build-win 正被 lead GPU 压测使用，未跑 ninja/CMake）、未链接/运行
  新增 `ninfer_loop_index_placement_test`（仅语法检查；需 lead 构建后运行）、未跑 GPU/服务/提交。

## 5. Lead GPU A/B 矩阵

统一建议：`--max-context 262144 --max-concurrency 8 --kv-dtype rk4v4 --spec dflash2
--draft-tokens 12`（或 7）`--prefill-chunk 4096`，固定 49k–60k greedy prompt 与 seed；每组记录
启动行（`[loop] auto-discovered`、`[qsa-stream] index_planes leaf=... coarse=...`、`host_tier`、
`free_after_mib`、`streamed_device_mib`、`window_mode`、`[qsa-tier-plan]`、`[tier-plan]`、
`[loop] graph`、`[spec-finish]`、`[graph] host-leg`）、prefill tok/s/TTFT、decode tok/s、DFlash2
accepted/round、WDDM 慢窗（GQA 数百 ms / 请求异常长）。

### 5.1 先在当前 v1.4.1 二进制（env 单因子；确认主因与 VRAM 边界）

| # | env（其余同默认） | 目的/预期 | 注意 |
|---|---|---|---|
| A0 | 无 | 复现 2.05–2.28k / 22–61；确认 `leaf/coarse index=host`、`KV fully resident` 行（页数/extra 以 C8 实测为准；C4 stress 为 18725/+1042）、`EC 12224`、`free≈1403` | 记录 `[qsa-stream] index_planes`（task-68 新增诊断行） |
| A1 | `NINFER_QSA_INDEX_LEAF_HOST=0` | leaf 回 Device（+1320 MiB），coarse 仍 host；主假设单因子 | free 预计 ~83 MiB？**危险**：当前 full-KV+trim 仍在，live 1403−1320≈83，可能触发 WDDM 慢窗/起不来；先 C1 或配合 A4 |
| A2 | `NINFER_QSA_INDEX_LEAF_HOST=0 NINFER_QSA_INDEX_COARSE_HOST=0` | leaf+coarse Device（+1650），v1.2.1 index 位置；但 full-KV/trim 仍开，VRAM 预计不足（1403−1650<0） | **务必先看 `[tier-plan]`/free**；可能被 tier gate 拒绝或慢窗；不要单独作为最终默认 |
| A3 | `NINFER_QSA_INDEX_LEAF_HOST=0 NINFER_QSA_INDEX_COARSE_HOST=1` | 仅 leaf host/coarse Device | 与 A1 对称；可拆分 coarse 贡献 |
| A4 | `NINFER_LOOP_GRAPH_EC_TRIM_MB=0`（保持 host index 默认） | 去掉 576 trim（EC 回 12800），free 预计 −576；隔离 trim/EC 影响 | 与 A1/A2 组合时显存更紧 |
| A5 | `NINFER_LOOP_AUTOLOAD=0` | stock 无 adapter：应无 `[loop]`、device index（recipe 0）、EC12800、无 full-KV 覆盖、自动 KV cap→图跳过 | 验证「无 loop 基线」；预期待机 eager + device index |
| A6 | `NINFER_LOOP_GRAPH_EC_TRIM_MB=1152`（或 2304） | 多扣 EC 换取 host index/full-KV 下更多 free；评估是否可在 T1 保 graph | 仅 A1/A3 等 host-index 组合有意义；A2 需关 full-KV（本次修复后或不改代码则无开关） |
| A7 | `NINFER_DFLASH2_FINISH_BATCH_MAX=0/2/4/8` | C8 Finish batch>1 eager→captured 覆盖；task-67 确认受 seat capacity 限制 | 与 A0/A1 分开；记录 `[spec-finish]` captured_batches |
| A8 | `NINFER_DF2_TREE16_CAL=0` / `NINFER_DF2_TREE16_CAPTURE=0` | 排除 Tree16 selector/Finish sync；预期长 262K 链验证不变但省 GPU 开销 | task-67 正在落地 host 预门禁 |
| A9 | `NINFER_MTP_TIER0_VOCAB=0`（另 `NINFER_MTP_TIER0_LOG=1`、`NINFER_DFLASH2_PACK_HEAD=linear`） | tier-0 前缀 head 对 DFlash2 接受率的影响（候选） | v1.3.0 c4c813876；未验证 |
| A10 | `NINFER_HC_BF16TC=0` / `NINFER_HC_BF16TC_NG4=0` / `NINFER_HC_BF16TC_FUSE_RED=0` | wide 默认 ON 的归因/关闭 | d12 width=13 命中 wide |
| A11 | `NINFER_HOST_STATIC_SEATS=0` | 若 family profile 触发默认 static seats，对比 dynamic（v1.3.0 记录 static 慢 12–17%） | recipe 不直接发；family defaults `!profile.empty()` 时 set default，v1.2.1 相同 |
| A12 | `NINFER_CONTROLLER_ACTIVE_CONCURRENCY=1` / `=4` / `=8` | 并发/内存档位敏感度 | 单请求 decode 看 C8 是否被共享带宽/池拖累 |
| A13 | `NINFER_EXPERT_CACHE_MB=12800`（配 A1/A2）、`NINFER_LOOP_GRAPH_EC_TRIM_MB=0`、`NINFER_STATE_IMAGE_DEVICE_SLOTS=1`（v1.1 near 模拟） | 显存取舍/旧档位 | 组合需逐项记录 `[tier-plan]` |
| A14 | `--no-cuda-graph` | 排除图/捕获变量，便于 `NINFER_QSA_TIME=1`；与 on 对照 | T1 修复后默认 eager，此开关对 T1 无差别；对 T2 有效 |
| A15 | `NINFER_QSA_STREAM_SLOTS=32768` / `NINFER_QSA_STREAMED=0`（先 C1/C2） | 60k decode verify union=15000 是否回 direct；paged rk4v4 device 基线（显存大，C8 不可行） | task-68 §5 A5/A6/A7；只做归因，不作默认 |
| A16 | `NINFER_QSA_INDEX_TIMING=1` / `NINFER_QSA_TIME=1` / `NINFER_QSA_TIER_EVENTS=1` / `NINFER_QSA_HOST_TIER_STATS=1` | 列明 host index 每层耗时与 route；仅诊断 | `NINFER_QSA_TIME` 需 --no-cuda-graph |

建议顺序：A0 → A5（对照）→ A1/A3（若 free 危险先只 C1/C4）→ A4/A6 → A7/A8/A9/A10 → A12/A13。
若 A1/A2 因显存受挫，先用较安全组合（`LEAF_HOST=0` + `COARSE_HOST=1` + `trim=0`/降 EC）观察
prefill 是否回升，再决定默认取舍。

### 5.2 构建本次修复后（新默认 T1）

| # | 启动/ env | 预期（需 GPU 验证） |
|---|---|---|
| B0 | 默认（auto-discover，T1 bypass） | recipe `LEAF_HOST=0`、discover 不设 host → `[qsa-stream] index_planes leaf=device coarse=device`；无 `[loop] graph: KV fully resident`（无 `[loop]` trim 行）；`[graph] skipped: KV residency may need a Host fetch` → eager；`free_after` 估算 ≥~2.5 GiB；prefill 预期显著回升（参考历史 3k+；decode 预期回 ~v1.2.1 的 ~100 区间，但受 DFlash2/Finish/Tree16 等次因影响，需实测） |
| B1 | B0 + `NINFER_QSA_INDEX_LEAF_HOST=1 NINFER_QSA_INDEX_COARSE_HOST=1`（显式覆盖） | 显式 host index；full-KV gate 满足 → 当前 v1.4.1 的 full-KV+trim+graph 行为（用于对照 A0） |
| B2 | B0 + `NINFER_LOOP_BYPASS=0 NINFER_LOOP_DEFAULT_PASSES=2` | T=2 启动：discover 设 host index → full-KV+trim+graph，验证 T2 图能力未回退 |
| B3 | B0 + `NINFER_QSA_INDEX_LEAF_HOST=0 NINFER_QSA_INDEX_COARSE_HOST=0` | 与 B0 相同 index，显式覆盖无害 |
| B4 | B0 + `NINFER_DF2_TREE16_CAL=0` / `NINFER_DFLASH2_FINISH_BATCH_MAX=0` 等 | 在 B0 恢复后测次因（task-67 落地后复测） |
| B5 | B2 启动后运行 `/control/loop t2`（或 `t1` 切回） | 确认 runtime 切换仍可用（eager 预期）；如失败/回退严重，报告并考虑显式 T2 启动或调 VRAM 预算 |

**不要**在未看 free_after/tier-plan 的情况下于 C8 直接跑 A1/A2（当前 full-KV+trim 仍在）；这是
本次同时收紧 `loop_graph_full_kv` 的原因。

## 6. 未决/残余

- 未跑 GPU：主因（host index）幅度、A/B 结果、B0 free_after/是否真 eager 均需 lead 实测；本次
  结论基于源码、历史实测与文档（task-68 §1–§7、qwen4 系列文档）。
- 新增 `tests/runtime/test_loop_index_placement.cpp` 仅 `cl /Zs` 语法通过，未完成工程构建/运行；
  `RuntimeTests.cmake` 目标名 `ninfer_loop_index_placement_test`，需要 lead 构建后执行。
- 默认 T1 下 runtime `/control/loop t2` 的图重捕获行为未 GPU 验证；KV 计划按 T1 自动 cap，
  T2 可能只能 eager。
- task-67（dflash-tree）的 Tree16 selector/Finish 预检 host 门禁、Finish batch>1 默认、tier-0
  vocab A/B 均未落地/未验证；本报告只列为候选并注明未提交状态。
- task-68 的 QSA 诊断与 qsa_layer 微优化在其工作树（未提交）；本报告引用其结论。
- 若 lead 决定默认保持 graph ON + device index，需要额外 VRAM 预算方案（提高 trim/降 EC/缩
  state slots 等），不是本次最小修复范围；A/B 结果出来前不改变显存标准。
