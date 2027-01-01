# Round 10 / task-74：T=1 device index + full-KV graph 的 hybrid Finish capture

- 日期：2027-01-01（round 10）。仓库 `H:\repo-current` 工作树（基于 master `a5cab64b9` 内容；
  主 worktree 另有 sm75 staged 改动，未触碰/未 commit/未 reset）。GPU 由 lead 独占，本任务
  未运行 serve/GPU。
- 背景：round 9 把 T=1 默认恢复为 device leaf+coarse index（`[qsa-stream] index_planes
  leaf=device coarse=device`）、自动 KV cap → `[graph] skipped: KV residency may need a Host
  fetch inside the step` → eager；prefill 3.58–3.74k、64k decode 57.8 tok/s。round 9 的
  Device-index + full-KV + trim(576) 实验证明图可捕获（`[graph] speculative family captured:
  backend=dflash2 ... profiles=6`，prefill 3.41–3.72k），但 49k–64k frontier 落入 capacity-wide
  `[32768,262143]` Finish profile 桶（捕获包络 262143），64k decode 25.7 tok/s（比 eager 慢一半）。
- 本任务：T=1 默认也允许 full-KV graph（保留 device index/trim 576），并按 frontier/包络阈值
  实现 hybrid Finish capture：短 frontier 捕获/重放，长 frontier 走 exact eager。

## 1. 已落地代码（未提交）

1. `src/models/common/text_arch/program/planning/graph_profiles.h` L24–41 /
   `graph_profiles.cpp` L102–149：新增纯 host 函数（供 capture/decode/model_instance 共用）：
   - `dflash2_finish_graph_hybrid_enabled()`：`NINFER_DFLASH2_FINISH_GRAPH_HYBRID` unset/空/
     非 falsy → ON；`0`/`false`/`off`/`no`（大小写不敏感）→ OFF（legacy 全捕获）。
   - `dflash2_finish_graph_max_frontier()`：`NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER`；默认
     **8191**；`0` → 不捕获/不重放任何 Finish profile（全 eager）；正整数 N → 阈值 N；非法/负数
     一次性 warning 后回退 8191；超出 uint32 截到 uint32 max（等价全捕获）。
   - `dflash2_finish_graph_frontier_allowed(frontier)`：hybrid OFF → true（全允许）；hybrid ON →
     `threshold > 0 && frontier <= threshold`。
   - `dflash2_finish_graph_capture_requested()`：hybrid ON 且 threshold > 0（T=1 full-KV graph
     请求条件）。
2. `src/runtime/engine/model_instance.cpp`：
   - include `program/planning/graph_profiles.h`。
   - L7858–7884 `loop_graph_full_kv` 条件由 `loop.loaded() && use_cuda_graph &&
     index_planes_host` 扩展为 `... && (index_planes_host || dflash2_hybrid_finish_graph)`；
     `dflash2_hybrid_finish_graph = options.speculative.backend == DFlash2 &&
     graph_feature_enabled("NINFER_SPEC_GRAPH") && dflash2_finish_graph_capture_requested()`。
     T=1 默认不再设置 host index，但 DFlash2 hybrid 会请求 full-KV 设备驻留，清除 KV residency
     graph guard，同时保留 device leaf+coarse index。新增启动日志：
     `[graph] hybrid: T=1 Device-index full-KV graph enabled for DFlash2 Finish (max_frontier=%u;
     wider frontiers run eagerly, NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER)`。
   - trim 默认仍为 **576 MiB**（`NINFER_LOOP_GRAPH_EC_TRIM_MB` 可覆盖，0 关闭；L8143 起日志不变）。
     round 9 实验（`df2_default`）已实测 device index + full-KV + trim 576 可捕获：
     `[loop] graph: KV fully resident 37450/37450 page(s) (+162 MiB device); expert cache 12800
     -> 12224 MiB (trim 576 MiB)`；`[tier-plan] ... free_after=6107`；
     `[qsa-stream] streamed_device_mib=2071.9 free_after_mib=3806.5`；
     `[graph] capture measured +525.7 MiB (allowance 640.0 MiB)`（6 profiles）。hybrid 后 profile
     更少，捕获占用更低。默认 576 初始保持不变，用现有 env 做 A/B。
3. `src/models/common/text_arch/program/graphs.cpp` L1057–1085 / L1388–1430 / L1513：
   - 先对完整 `forward_profiles`/`finish_profiles` 做 `validate_graph_profiles`（覆盖
     `[0, capacity-1]` 连续性校验不受过滤影响），再按 `frontier_allowed(profile.max)` 过滤
     DFlash2 Finish 捕获列表；过滤后 `profiles` 4/6（默认 8191）、5/6（32767）、0/6（0）或 6/6
     （hybrid off / ≥capacity-1）。避免为 capacity-wide 262K 桶捕获无用宽图。
   - 新增日志：`[spec-finish] hybrid capture: enabled=1 max_frontier=%u profiles=%zu/%zu
     (envelopes above the threshold are not captured and run eagerly)`；hybrid off 时
     `[spec-finish] hybrid capture: disabled (every DFlash2 Finish profile is captured)`。
   - `finish_profiles.empty()` 时跳过捕获循环；最终 family 为空且是 hybrid 阈值导致时打印专用
     `[graph] speculative family NOT captured: backend=dflash2 ... (hybrid max_frontier=%u leaves
     no Finish profile; all rounds run eagerly)`，不再误报 seat capacity。
4. `src/models/common/text_arch/program/decode.cpp` L3078–3130：DFlash2 Finish 图选择先按
   `dflash_graph_profiles` 找到覆盖 `maximum_frontier` 的 profile，再检查
   `dflash2_finish_graph_frontier_allowed(chosen->max)`（捕获包络 ≤ 阈值）。不满足时
   `finish` 保持 `nullptr`，**不调用** `spec_verify_device_prepare`（跳过 host pre-stage/stream
   sync），`finish_envelopes`/`target_envelope` 保持 exact eager 值，后续走与当前 eager 相同的
   Finish 路径。首次因阈值跳过时打印一次：
   `[spec-finish] hybrid: frontier=%u envelope_max=%u exceeds max_frontier=%u; DFlash2 Finish
   runs eagerly (no host pre-stage/sync)`。
5. `tests/runtime/test_dflash2_finish_graph_hybrid.cpp`（新）+ `tests/cmake/RuntimeTests.cmake`：
   host 单测覆盖 env 默认/falsy/truthy、阈值解析（0/8191/32767/262143/空/负/非法/超 uint32）、
   `frontier_allowed` 边界、`capture_requested` 语义、真实 262K DFlash2 6 桶 profile 列表及
   hybrid 过滤子集（默认 4 桶到 8191；32767 保留 5 桶；16383 仍 4 桶；0 为空；hybrid off 6 桶；
   7K 捕获、64K eager 等）。
6. `program_impl.cpp` 未改：`use_cuda_graph` 的初始化在 recipe `NINFER_HOST_LEG_GRAPH=1`
   下已为真，round 9 实验证明 model_instance 放开 full-KV 后即可捕获；本次只需清除 KV
   residency guard。

## 2. Env 语义/A-B 旋钮

| env | 默认 | 语义 |
|---|---|---|
| `NINFER_DFLASH2_FINISH_GRAPH_HYBRID` | ON（unset/空） | `0/false/off/no` → off：capture 不过滤（全桶捕获），且 T1 不请求 hybrid full-KV graph（回到 round 9 eager 基线；若显式 host-index/T≥2 仍 full-KV/全捕获） |
| `NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER` | 8191 | hybrid ON 时允许捕获/重放的 profile 包络上限。`0` → 全 eager，T1 不请求 full-KV graph；`8191` → 4/6 桶；`32767` → 5/6 桶（多捕获 8K–32K，64K 仍 eager）；`262143`（或更大）→ 6/6 桶（round 9 全捕获实验臂）；`16383` 因桶边界为 8191/32767 实际等同 8191；负数/非法 warning 回退 8191 |
| `NINFER_LOOP_GRAPH_EC_TRIM_MB` | 576 | 已有 env；T1 hybrid full-KV 与 T≥2 共用。0=不 trim（EC 12800，free −576 MiB）；更大值换更多 free；A/B 时检查 `[tier-plan] free_after`/WDDM |
| `NINFER_SPEC_GRAPH=0` | 捕获默认 ON | 显式 0 时 hybrid 不请求 full-KV graph（安全退回 eager） |
| `NINFER_LOOP_AUTOLOAD=0` | 默认 ON | 无 loop adapter → hybrid full-KV 不请求 → eager（本任务目标场景默认有 adapter） |

桶边界（`dflash_graph_profiles(DFlash2, 262144, 12)`）：
`[0,96] [97,511] [512,2047] [2048,8191] [8192,32767] [32768,262143]`。
默认 8191：捕获前 4 桶；7K prompt frontier（~7129–7177）用 `[2048,8191]` 捕获图；49k–64k
frontier 选 `[32768,262143]`，包络 262143 > 8191 → exact eager。

## 3. 预期启动/运行日志

默认（hybrid ON 8191，262K/C8/DFlash2 d12，device index）：
- `[recipe] NINFER_QSA_INDEX_LEAF_HOST=0`；`[qsa-stream] index_planes leaf=device coarse=device`
- `[graph] hybrid: T=1 Device-index full-KV graph enabled for DFlash2 Finish (max_frontier=8191; ...)`
- `[loop] graph: KV fully resident 37450/37450 page(s) (+162 MiB device); expert cache 12800 ->
  12224 MiB (trim 576 MiB, NINFER_LOOP_GRAPH_EC_TRIM_MB)`
- `[spec-finish] hybrid capture: enabled=1 max_frontier=8191 profiles=4/6 (... eager)`
- `[spec-finish] batch_limit=1 requested_batches=8 captured_batches=1 profiles=4 topologies=1 ...`
- `[graph] speculative family captured: backend=dflash2 mode=finish(verify+accept) loop_T=1 bypass=1
  batch_profiles=1 profiles=4 families=finish`
- 长 frontier 首次轮：`[spec-finish] hybrid: frontier=64555 envelope_max=262143 exceeds
  max_frontier=8191; DFlash2 Finish runs eagerly (no host pre-stage/sync)`
- `[tier-plan]` free/EC 与 round 9 实验同级（初始 free_after ~6107 MiB、QSA 后 free_after_mib
  ~3806 MiB；受机器/其他进程影响）；`[ctl] expert pool dial ceiling 12109 MiB`；不得出现
  `[tier-gate] VRAM rejected` 或 WDDM 慢窗。

Hybrid off（A/B 基线）：
- 无 `[graph] hybrid` 行；`[spec-finish] hybrid capture: disabled (every DFlash2 Finish profile is
  captured)` 不会打印（因为 prepare_graphs 未进入：`use_cuda_graph=false`）；
- `[graph] skipped: KV residency may need a Host fetch inside the step`；`index_planes device`；
  无 `[loop] graph: KV fully resident`；eager；预期 round 9 基线 prefill 3.58–3.74k、decode
  90.6/70.9/57.8（同 prompt/顺序）。
- `NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER=0`：同样不请求 full-KV graph，但 hybrid helper 为
  ON，`capture_requested=false` 导致 model_instance 走 eager；预期与 off 相同。

## 4. Lead GPU 验证步骤（本任务未跑 GPU）

统一启动参数（round 9 perf_ab.py 基线）：`--max-context 262144 --max-concurrency 8
--prefill-chunk 4096 --kv-dtype rk4v4 --controller-mode auto --kv-capacity auto
--kv-residency-slack-mib auto --kv-evict auto --wddm-evictable-budget --preserve-thinking
--max-pending-requests 16 --default-max-tokens 65536 --vision --spec dflash2 --draft-tokens 12`
（artifact/专家 profile 同 round 9）；每个 arm 必须**新起 serve 进程**，清空无关 `NINFER_*`，设置
`NINFER_GRAPH_TRACE=1`。固定 prompt 集：warmup、short greedy 42→128、7,129→48、64,555→48、
64,568→16（cache 续写）、64,555 temp1→48；记录每条请求 decode tok/s、prefill tok/s、TTFT、
`dflash2 accepted X/Y (%)`、cache、以及上面列出的启动/运行日志、`[tier-plan]`、`[ctl] expert
pool dial ceiling`、`[qsa-stream]` free、WDDM 慢窗。

建议 arm（单因子，先 1→2→3→4→5）：
1. **A 基线/hybrid off**：`NINFER_DFLASH2_FINISH_GRAPH_HYBRID=0`（或
   `NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER=0`）→ 期望 `[graph] skipped` + eager，prefill
   3.58–3.74k、decode 90.6/70.9/57.8、7k accept ~17.9%/64k ~12.7%（round 9 tree-off 参考；
   tree ON eager 以实测为准）。
2. **B 默认 hybrid 8191**：无 env → 期望 4/6 profiles、`[graph] speculative family captured ...
   profiles=4`、7k 走 `[2048,8191]` graph，64k `[spec-finish] hybrid: frontier=... exceeds ...`
   → eager。重点比较 prefill（应 ~3.4–3.7k）、64k decode（应恢复到 eager ~57.8 量级）、
   **7k/64k acceptance**（见 §5 硬门禁）。
3. **C 阈值 32767**：`NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER=32767` → 5/6 profiles；
   测 20k 左右中 prompt（如可行）+ 7k/64k；64k 仍 eager。
4. **D 全捕获控制**：`NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER=262143`（hybrid 仍 ON）→ 6/6
   profiles，复现 round 9 graph 实验臂（预期 64k decode ~25.7，仅作对照）。
5. **E 仅极短**：`NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER=2047` → 3/6 profiles；7k 与 64k
   都 eager（`[spec-finish] hybrid: ... exceeds max_frontier=2047`），但 full-KV+trim 仍启用：
   在 7k/64k 请求上就是「full-KV+trim+eager」对照臂，用于隔离 full-KV/trim 与 captured Finish。
6. **F trim A/B**：在 B 上加 `NINFER_LOOP_GRAPH_EC_TRIM_MB=0`（EC 12800，free −576）与
   `=1024`（EC 11776，free +448）；观察 `[tier-plan] free_after/ec_req/ec_grant`、WDDM、
   `[loop] graph` 日志。默认先保持 576。
7. 可选次因（task-67/72）：`NINFER_DFLASH2_FINISH_BATCH_MAX=0/2/4/8` 与 hybrid 分开测，
   避免混淆。

**四臂分解（现有 env 即可，不需要新开关）**：
- (a) `HYBRID=0`（或 `MAX_FRONTIER=0`）：eager + auto KV cap（device index、EC12800、
  kv page dial 8192）。
- (c) `MAX_FRONTIER=2047`：full-KV+trim+device index，7k/64k Finish eager（仅 ≤2047 捕获）。
- (b) `MAX_FRONTIER=8191`：full-KV+trim+device index，7k Finish captured（[2048,8191]），64k eager。
- (d) `MAX_FRONTIER=262143`：full-KV+trim+device index，7k/64k Finish 均 captured（64k 用
  capacity-wide 262143 包络）。
对比：**A vs E** = full-KV/trim/`kv page dial` 的影响（7k/64k 都是 eager Finish）；**E vs B**
= 7k captured Finish 的影响；**B/E vs D** = 64k captured Finish（262K 包络）的影响。
注意 (b)“hybrid 但不 full-KV”在当前架构下不可行：device index + auto KV cap 会让
`kv_host_residency_active=true`，`model_instance.cpp` 的 graph guard 直接关闭整步图捕获；
captured Finish 必须依赖 full-KV 清 guard，所以只能用 E 作为 full-KV+trim+eager 对照。
所有 arm 建议记录输出文本/hash（同 prompt/seed）以区分 greedy 轨迹分叉。

## 5. 接受率硬门禁（dflash-tree task-67/72 证据，未最终定因）

dflash-tree（task-72）对比 `.temp/perf/runs/df2_default`（round 9 graph 捕获实验臂）与
eager 臂：7k prompt（7,129）accepted 24/254=**9.4%** vs eager 31/173=**17.9%**；64k prompt
18/307=5.9%、22/262=8.4% vs eager 27/212=12.7%；短 42 token 24.7% vs tree-off 29.7%。
后续核对（2027-01-01 09:4x）补充：`df2_default` 还叠加了 full-KV+trim（日志
`[loop] graph: KV fully resident 37450/37450 (+162 MiB); EC 12800 -> 12224 (trim 576)`、
`kv page dial 74900`），最终 eager 默认是 `[graph] skipped: KV residency...`、`kv page dial
8192`、EC=12800；因此 7k 9.4%/64k 5.9–8.4% 是 **full-KV+trim + captured Finish + 不同
greedy 轨迹**的混合，不能单独归因 captured Finish。最终 eager 默认 7k 19.9%、64k 12.7%；
tree off 17.9%/12.7%。另外 `DecodeGraphFamily::install()`（graphs.cpp:254–275）在
`installed_profile != index` 时用 `cudaGraphExecUpdate` 切换到 `select(batch,frontier)` 的
profile definition（失败才 instantiate），所以并非停留在 [0,96] 包络的旧 bug；7k 确实用
[2048,8191] 的 8191 包络。tier-0 前缀 head 在本 artifact 已禁用；Tree16 只在 ≤2048 短前缀
生效（7k/64k 无 `[qsa-tree16]`）；draft window=2048 是长上下文接受率低的已知固有原因。
**因此 GPU 验证必须把 7k prompt 的 acceptance 与 hybrid off/eager 对比作为硬门禁**，并优先
按上面的四臂分解（A/E/B/D）跑 7k+64k 并记录输出文本/hash：
- 若默认 8191 复现 7k acceptance 明显下降（例如 17–18% → 9–10%）或 decode 34 vs 70+，则
  **不要**启用默认 8191；先用臂 E（2047）或 `NINFER_DFLASH2_FINISH_GRAPH_HYBRID=0` 保持 eager，
  并把现象反馈给 dflash-tree/lead（可能需修 captured Finish 数值一致性或接受策略后再默认开图）。
- 若 7k acceptance 与 eager 一致，hybrid 8191 可在保留 64k eager 的同时为 ≤8191 frontier 提供
  捕获图；仍建议比较 E/A 以量化 graph 对 7k 的净收益。

## 6. 验证结果（本任务）

- 构建（lead 指定命令）：`cmd /c "call H:\vs_ide\VC\Auxiliary\Build\vcvars64.bat >nul && ninja -C
  build-win ninfer_dflash2_finish_graph_hybrid_test"` exit 0；
  `ninja -C build-win ninfer-serve` exit 0（编译 `graph_profiles.cpp`/`graphs.cpp`/`decode.cpp`/
  `model_instance.cpp`，链接 `apps/ninfer-serve.exe`；仅有既有 warning）。
- Host 测试（均 exit 0）：`ninfer_dflash2_finish_graph_hybrid_test` → `dflash2 finish graph
  hybrid: ok`；`ninfer_loop_index_placement_test` → `loop index placement: ok`；
  `ninfer_controller_recipe_test` → `controller recipe: ok`。
- `git diff --check`（本任务 6 个修改文件 + 新测试）无空白错误。
- 未运行 GPU/serve、未 commit、未部署。

## 7. 风险/边界

- 默认 8191 会改变 T=1 默认行为（开启 full-KV+trim 576+graph 4 桶）；接受率/7k 性能未经本机
  GPU 验证，若复现 dflash-tree 的 acceptance 下降，需按 §5 降阈值/关 hybrid。
- 同一 hybrid 默认也作用于 T≥2/host-index DFlash2 场景（长 frontier 同样 eager）；要恢复
  T≥2 全捕获需显式 `NINFER_DFLASH2_FINISH_GRAPH_HYBRID=0` 或大阈值（`262143`）。
- 阈值与现有桶边界耦合：`16383` 等同 `8191`；如需 16k/8k 中间粒度需改
  `dflash_graph_profiles` 增桶（本次未做，避免增加 graph 数量/捕获内存）。
- T=1 hybrid full-KV 依赖 LOOP adapter 已加载（默认 auto-discover）；`NINFER_LOOP_AUTOLOAD=0`
  或 `NINFER_SPEC_GRAPH=0` 时不请求 full-KV graph。
- trim 只有 `NINFER_LOOP_GRAPH_EC_TRIM_MB` 一个旋钮（与 T≥2 共用）；若 free 目标及 WDDM 在某
  机器上不稳定，先试 1024/0 并看 `[tier-plan]`/`[tier-gate]`，不要硬编码更大默认。
- 未优化 Finish batch>1（`NINFER_DFLASH2_FINISH_BATCH_MAX` 另行 A/B）与 Tree16 成本（task-73）。
