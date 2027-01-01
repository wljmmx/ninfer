# Round 16（2027-01-01）：残余评估 — 多并发 trim 是否需要修复、35B CLI 崩溃定位、其余残余状态

无源码改动、无新 release（版本仍 v1.4.8-rtx4090）；live 已重新拉起为 engine pid 101036（见 §5）。

## 1. 多并发（batch>1）trim 是否需要修复

**结论：不需要立即修复；这是可选的性能增强，不是正确性缺陷。**

- 默认配置（Tree-16/EV/TRIM 全 off）下多并发走 chain 验证，根本不涉及 trim；C8 并发本来就有
  chain batch 验证，round14 的 2 并发实测（顺序/重复/并发/并发后请求）全部正常，batch==2 轮次
  保持满宽 commit，无错误。
- TRIM 仅在显式 CAL=1 + EV=1 + TRIM=1 时生效；该模式下 `batch>1` 轮次自动回退到满宽 EV 树
  （frame.columns=width=k+1，行为正确，只是没有 trim 提速）。单用户单请求的 decode 轮次就是
  batch==1，trim 已经覆盖。
- 性能上 Tree-16/EV 仍低于 chain（round15 短 prompt A：d12 evtrim 110.5 vs chain 120.6；d7
  107.3 vs 124.8），所以目前推荐默认仍是 chain（Tree-16 off）。为并发多 lane 实现 batch>1 trim
  的代价高：需要紧凑矩形缓冲（ids/positions/hidden/vocab 级 logits 的 [*,W,batch] 布局，现有
  round buffers 是 width-stride 行 + 连续假设）、GDN record 平面 per-row stride（capture kernel
  现仅 batch==1 允许非密集行）、多 lane 混合 T 需取 W=max(T) 且小数 T 行补 inert tail（propose
  两阶段重建 frame）等；而收益仅在 EV+TRIM 被生产启用且并发>1 时出现。
- 建议触发条件：若后续 EV+TRIM 在单请求/并发上都稳定超过 chain 并考虑设为默认，再开 batch>1
  trim 专任务（先做全行相同 W 的保守版亦可）。
- 现有 round15 A/B 里 `evtrimobs0_*` 的 2 并发验证已覆盖 batch=2 回退路径（健康、无错）。

## 2. 35B q4native CLI 崩溃：已定位到 clean-env 全设备常驻专家路径（仍待专任务修复）

### 现象（v1.4.7/v1.4.8 build，`build-win\apps\ninfer.exe`）
- canonical q4native（`R:\model\qwen4_35b_a3b_q4native\...ninfer`）与 abliterated q4native
  （`R:\model\qwen4_35b_a3b_abliterated_q4native\...ninfer`）在 clean env 下执行
  `--prompt ... --max-new 24 --greedy --kv-dtype fp8 --max-context 1024 --print-token-ids`
  （或最小 smoke `--max-new 2`）均以 **0xC0000005 (-1073741819)** 退出、无 generated ids。
- 日志：`[tier-plan] mode=auto | vram: cap≈22079 fixed=20398 (weights=20013 workspace_graphs=301
  state=61 other=21) avail≈1680 band=[1200,1300] reserve=1680 ...`，随后 `[state-slot-major] pool
  max_slots=2 active_slots=2 slot_bytes=65011712 reserved=124.0 MiB` 后崩溃（无 profile env）；
  加 `NINFER_EXPERT_PROFILE` 后能走到 `engine ready | Qwen4-35B-A3B | weights 19.5 GiB`、
  `resolved prefill chunk=1024 ... Host=0 B`、`[ple] window: tokens=28 ...` 然后在首次
  prefill/forward 崩溃。已试：fp8/rk4v4 KV、`--no-cuda-graph`、`NINFER_EXPERT_PROFILE`、
  `NINFER_PREFILL_HOST_STAGE=1`、`--vision`、`--prefill-chunk 128/256/512`——全部仍崩溃。
- `ninfer-perplexity.exe` 同样崩溃（q4native 24-id/PPL 均无输出）；27B artifact CLI 正常
  （`ninfer.exe <27b> --prompt 'Say hi.' --max-new 2 ...` exit 0，ids `760 1156`）。

### 关键对照
- **35B e2** artifact（`R:\model\qwen4_35b_a3b_e2\...`，35.6GB > VRAM）：CLI 正常 exit 0、
  ids `760 1156`；tier-plan `fixed=2798 (weights=2413 ...) ec_req=1`——权重走 host-tier，
  设备仅 2.4GB，余量约 19.9GB。
- **35B q4native + `NINFER_EXPERT_CACHE_MB=13700`**：CLI 正常 exit 0，ids `760 1156`；
  `[budget] experts: gpu=18120 (13590 MiB) host_cache=12600 ...`、`[ctl] expert pool dial attached
  at 13623 MiB`、`summary planned device total 2.73 GiB`——走专家池/驻留路径后可运行。
- 但该 workaround 的数值**不是 clean-env 金标**：canonical q4native + cache env 的 24-id 为
  `760 1156 369 30506 1092 7701 310 381 449 23513 5020 883 2548 286 2414 2512 328 48 16451 19 12 18 20 33`
  ，
  PPL `overall 1441 0.162251 1.176155`；而 task126 clean-env 金标为 24-id
  `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`
  、PPL `overall 1441 0.161607 1.175399`（`.temp/release_final/final7_126_variant_gates.json`）。
  说明 cache env 改变了专家计算/取数数值路径，不能直接用来刷新 canonical 金标。

### 结论与建议
- 崩溃范围已收窄到 **35B q4native clean-env 全设备常驻专家（weights=20013 MiB、
  ec_req=0、avail≈1680 MiB、Host=0B）+ 首次 prefill** 路径；与 tree/trim/EV/round15 observe
  改动无关（no-spec CLI 不经过这些代码；27B/e2/cache-env 均可运行；serve 35B 同 artifact 正常且
  chain 输出逐位一致）。这是既有 CLI/规划路径回归（或内存边界问题），非本轮引入。
- 建议单开任务（owner：expert_stream/planner + 可让 wddm-pin 协助）：
  1) 用 `NINFER_EXPERT_CACHE_MB=0`/`ec_req=0` 复现并定位全设备常驻路径在 `[ple] window` 后
     首次 forward 的崩溃点（很可能是 workspace/prefill 分配失败后的空指针或 expert stream
     非池路径索引）；
  2) 确认 tier-plan 是否应在此几何下自动转 host-tier/专家池（E2 的 ec_req=1 正常），或需要
     为全设备常驻路径保留更多 workspace 余量；
  3) 修复后重跑 canonical 24-id/PPL clean-env 金标（q4native/precision/e2）与 trim 确定性对照。
- 当前 workaround 仅作为功能可用性参考：`NINFER_EXPERT_CACHE_MB=13700` 可让 q4native CLI 运行，
  但数值不等价于 clean-env 金标（trim/默认 release 仍以 serve 路径验证为准）。

## 3. trim vs untrim 宽度依赖数值差异
- 状态同 round15：OBSERVE=0 下可复现但 trim 与 untrim 输出不同（宽度依赖 GEMM 分派/舍入）；
  非状态错误；trim 默认 off，opt-in 使用需知悉；未做改动。

## 4. WDDM 稳态余量（StateImage 第二 pass 约 581 MiB 计价差）
- 状态同 round15（wddm-pin 报告）：不改默认策略/阈值；后续低风险 [mem-trace] 诊断 + 冷缓存
  重跑 evtrim；非低风险方向为 StateImage 第二 pass 按需映射/如实计价或 1-state/EC 权衡。本轮未改。

## 5. Live 状态（v1.4.8-rtx4090，engine pid 101036）
- 原先 14:34 启动的 pid 65960 在 CLI 调试期间被停止；14:52 重新拉起 v1.4.8（同参数，draft
  tokens 7，CAL/EV/TRIM off，guard ArenaCovered）：health ok、pool=12782.25 MiB、free≈1710 MiB、
  construction 几何 16384/32768、state lanes 8（随后自然缩容）。短 greedy 42/128 启动即
  **121.1 / 127.4 tok/s**、accept 45.7%、denied=0；此前 14:34 首次启动的 57 tok/s 低点复现为
  控制器 pool headroom 自动抬高（12782→13248→13535→13822）+ vision-reclaim 重排静态座
  （`graphs=none` / 30720 experts 重装 3.5s）的过渡窗口，本次重启未复现；继续观察 1-state
  自动切换（预期空闲约 7–8 分钟后 slots 16384→32768/window→131072、decode 回到 ~125–150）。
