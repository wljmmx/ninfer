# Round 18 / task-100：DFlash2 / MTP speculative host-launch 归因与提速杠杆

- 日期：2027-01-01（round 18）。工作树 `H:\TeleAgentWorks\perf-regress`，HEAD
  `54d85172e`（含 task-98 增量 QSA pin 及 console 改动）。**只读分析：未改源码、未跑 GPU、
  未 commit。**
- 证据：`H:\repo-current\.temp\perf\runs_round18\` 下 lead 的 run 日志（截至 20:07 本地，
  含分析期间新完成的 `s1_mtp_k3_nohr_short`、`s1_mtp_k3_nohr_ec11_short`、
  `s8_d6_mtpenv_short`、`s8_d5_short`），以及 `docs/maintainer/round18-*`、
  `captured-finish-fix-round12.md` 与 HEAD 源码。
- 任务给定目标：MTP/DFlash2 ON >130 tok/s 且 accept >22%；C8 单 lane ≥60；no-spec
  state=1 ≥130。当前 DFlash2 k6 108K cached 70.7 tok/s / accept 22.2%；MTP k3 默认
  （KV host-residency，无 whole-step graph）短 98.9/91.1 / accept 64.3/59.6%。

## 0. 结论摘要（TL;DR）

1. **DFlash2 108K k6 eager Finish 的 ~32 ms 是 host 逐层提交时间，不是 GPU 等待。**
   `s1_d6_long_probe` 62 轮 `launch` 平均 32.41 ms（24.09–42.85），`wait=0.001 ms`，
   `graph=0`，`prepare/prepin/ple/upload=0`；`[spec-round]` 显示 `forward_queued` 只花
   0.18–0.30 ms（round 0 冷启动 7.18 ms），从 `ple_staged` 到 `finish_queued` 花 31–39 ms，
   `device_done` 仅 +0.02 ms。逐层证据（`s1_d7_probe`、`s1_grown_probe`，`columns=8`）：
   典型 `[layer]` 0.55–0.80 ms/层 = mixer 0.13–0.19（attn 0.11–0.15 + post 0.02–0.03，
   ple_apply 0.001）+ ffn 0.40–0.62；**ffn 中 ensure 0.20–0.40 ms/层**、route 0.10–0.20、
   mask/device/cpu 0.0、shared 0.05–0.10。40 层合计约 24–32 ms，占满 launch 的绝大部分；
   层外（PLE verify window、embedding、head/argmax/sampling、accept/commit、egress）约
   2–5 ms。QSA host prepare/pin 在增量 pin 之后仅约 1–3 ms/轮，不是主因（task-98 实测
   108K k6 69.6 vs 70.7，属噪声区间）。
2. **到 130 tok/s 需要 round ≤18 ms**（tokens/round = 1 + 6×22.2% ≈ 2.33），即从 32 ms
   砍掉约 14 ms。没有单一低风险开关能完成：最大两块是 **MoE ensure（8–16 ms）** 与 **逐层
   host 提交/LaunchGraphs 缺失**；PLE verify window 的分配+同步是次要但可做的代码修复；
   Finish whole-step graph 在长 frontier 上被 host-complement 专家与 full-KV 约束挡住。
3. **MTP merged Round graph 的捕获本身并不慢，问题在服务期显存压力。** 新日志显示
   `s1_mtp_k3_nohr_short`（EC=12800、NOHR、SPEC_COST=0、state=1）捕获 32 个 profile 仅
   ~0.33 s（t=0–334 ms），`capture measured +45.9 MiB`；但服务期 free 从 609 MiB 掉到
   351→302→275–341 MiB，触发 WDDM active，QSA host-tier resize（slots 4096→32768、
   window 32768→131072）被反复 defer，随后 governor 释放并重捕获图（t=3.52–3.75 s），
   **没有完成任何请求**。即 >90 s 的观感来自 WDDM 压力/重捕获/QSA resize 卡住，而不是
   捕获工作量。EC 降到 11000 后（`s1_mtp_k3_nohr_ec11_short`）free 1845–1913 MiB、
   WDDM 不活跃、捕获 24 个 profile 仅 195 ms（+28.1 MiB），但短上下文 decode 只有
   69.7 / 57.2 tok/s（accept 83/129=64.3%、81/136=59.6%），**低于基线 MTP k3 的
   98.9/91.1**。全图化的 MTP 短上下文并不更快，需先补 no-graph 对照与长上下文测量，不能
   仅因捕获成功就默认打开。
4. **杠杆排序**（收益/风险/工作量见 §3）：
   - P1（高收益/中风险）：MoE ensure 路径。先跑 `NINFER_ENSURE_SPLIT=1` 归因（现无该
     probe 日志）；`NINFER_VERIFY_HOST_LEG=1`（静态 host-alias，跳过 ensure）是现成开关但
     round 12 旧测量宽 verify 约 3× 回归（46 vs 122 tok/s），须按当前 k6/EC12800 重测；
     中期做 ensure_split 减簿记或把 device-only 静态 placement 用于 eager。
   - P2（中收益/低-中风险）：eager PLE verify window 去掉每轮 2 次 `cudaMallocHost/free`
     和全 stream 同步，改用 host 已知 ids（anchor+drafts，captured 路径已这么做）+
     预分配 pinned + event 等待；预计 1–4 ms（需先加时钟确认，当前无直接测量）。
   - P3（潜在高收益/中高风险）：MTP merged Round graph 内存治理 + 长上下文 A/B；短上下文
     已实测退化 30%，长上下文未测；host-complement 设备 seat/upload 服务每轮成本待隔离。
   - P4（低-中收益/高风险）：DFlash2 Finish 捕获。`HYBRID=0` 默认；长 frontier 选桶
     `chosen->max=262143`，默认阈值 2047 拒绝；提高阈值还需 `NOHR`（full-KV）与
     `VERIFY_HOST_LEG=1` 或 `ALLOW_HOST_COMPLEMENT=1`，分别对应 host-alias 慢或每层
     seat/upload +30–40 ms/轮（round 11/12）。短期（≤2047）hybrid 可对照，但不解决 108K。
   - P5（低-中收益/中风险）：LayerGraphs 扩展到 wide verify（columns≤8）。当前 verify
     走 split 分支根本不进 LayerGraphs；仅当联合 `VERIFY_HOST_LEG` 时能省 routed_swiglu
     的 host 构造（约 0.05–0.1 ms/层 ×40 ≈ 2–4 ms），设备端 host-alias 成本仍在。
   - P6（低）：减 k/width、CPU split 并发、kernel fusion。本日志 `[ffn]` 的
     mask/device/cpu 全为 0（CPU half 未承接路由），并发不可用；mixer 每层仅
     0.11–0.15 ms，融合空间有限。减 width 会直接减少 tokens/round。

## 1. 证据与 launch 归因

### 1.1 端到端时间线（DFlash2 k6 长上下文）

`s1_d6_long_probe`（state=1、QSA 已增长到 slots 32768 / window 131072）与
`s1_d6_long_inc`（增量 pin）各 62 轮：

| run | launch avg / min / max (ms) | wait (ms) | graph | prepare/prepin/ple/upload |
|---|---|---|---|---|
| s1_d6_long_probe | 32.41 / 24.09 / 42.85 | 0.001 | 0 | 全 0 |
| s1_d6_long_inc | 31.89 / 22.75 / 42.90 | 0.001 | 0 | 全 0 |

`[spec-round]`（capture_timing 关闭时只有它）：`forward_queued` 0.18–0.30 ms（round 0
7.18）；`finish_prepare_done` +0.002–0.006；`draft_ready` +0.002；`qsa_prepin_done`
+0.002；`ple_staged` +0.002；**`finish_queued` +31–39 ms**；`device_done` +0.02 ms。
`[spec-finish-t]` 的 `launch` 就是从 `ple_staged` 到 `finish_queued`+`spec_verify` 的宿主
墙钟，包含整个 eager `target_verify` 的逐层提交与层外工作；`wait` 只测之后
`wait_decode_stream`，GPU 早在 host 提交期间完成，所以近似 0。

### 1.2 逐层归因（`NINFER_STAGE_TIMING=1`，DFlash2 columns=8）

`s1_d7_probe`（d7，state=1，长请求 108K）与 `s1_grown_probe`（QSA grown 131072）：
稳态 `[layer]` 0.55–0.80 ms/层；冷/长窗口会出现 0.9–1.36 ms/层的尖峰。

| 分量 | 稳态（ms/层） | 冷/长尖峰（ms/层） | 说明 |
|---|---|---|---|
| mixer 合计 | 0.13–0.19 | 0.19–0.29 | attn ≈0.11–0.15，post ≈0.02–0.03，ple_apply ≈0.001 |
| ffn 合计 | 0.40–0.62 | 0.75–1.10 | 占层时间约 2/3 |
| ├ route | 0.10–0.20 | 0.20–0.40 | 路由 GEMM/ids 读回等 |
| ├ ensure | 0.20–0.40 | 0.50–0.70 | **最大单项**，split 路径动态占位/上传簿记 |
| ├ mask/device/cpu | 0.0 | 0.0 | CPU half 无路由；device 无单独计时 |
| └ shared | 0.05–0.10 | 0.0–0.10 | shared expert 等 |

40 层外推：稳态约 40×(0.13+0.45)=23 ms；尖峰 40×(0.20+0.9)=44 ms，与 launch 的
24–43 ms 分布一致。`s1_d7_probe` 的 done 行：req#3 冷 108K/16 tok decode 77.1
（accept 9/26=34.6%）；req#4 冷 108K/64 tok decode 91.3（42/134=31.3%）；req#5 100%
cached 64 tok decode 59.8（32/206=15.5%）——accept 与 frontier/缓存状态强相关，
70.7/22.2 是长 cached 场景的代表值。

### 1.3 代码路径（HEAD 54d85172e）

- `program/decode.cpp` 3113–3184：DFlash2 Finish graph 选择。`use_cuda_graph` 为真时按
  `dflash_graph_profiles` 选覆盖 `maximum_frontier` 的桶；`hybrid_rejects_profile` 由
  `dflash2_finish_graph_frontier_allowed(chosen->max)` 决定（默认 hybrid 关，阈值 2047）；
  `covers_profile` 才调用 `spec_verify_device_prepare` 并 `install()`，否则 `finish=nullptr`。
- `program/decode.cpp` 3285–3316：captured 路径的 PLE verify window 由 host 侧从
  `dflash_host_ingress->anchors` + `schedule_state.host_drafts` 构造 ids/slots/valid 后
  `ple->stage().begin()`；3199–3206 在 `finish!=nullptr || loop_cd_gating` 时先
  `dflash_draft_handoff->ready.synchronize()`。
- `program/decode.cpp` 3327–3369：`SpecVerifyGraphScope` 包裹
  `execution::dflash_decode_batch(...Finish)`，之后 `wait_decode_stream`、
  `[spec-finish-t]`。
- `execution/text.cpp` 2658–2726（`target_verify_batch_impl`）：eager 路径（非
  `ple_window_preset()`）每轮现场 `PinnedHostBuffer id_storage/valid_storage`
  （`PinnedHostBuffer` 构造即 `cudaMallocHost`，析构 `cudaFreeHost`，见 `core/arena.cu`
  302–323）、两次 D2H 拷贝、**`cudaStreamSynchronize(stream)`**（text.cpp:2696），再
  `ple_->stage().begin(window, ...)`。由于 DFlash2 的 Forward 是 draft-only 且与 Finish
  同一 stream，此次同步同时等待 Forward 的 GPU draft 工作完成，把 GPU 时间藏进了 host
  `launch` 计时。之后 `run_layers(Phase::Verify)`（text.cpp 2730）40 层，再接
  head/argmax/mask/sampling 与 accept/commit/egress。
- `execution/ffn.cpp` 3184 `split_moe_ffn`：q4native split banks；3288 行
  `resident = force_resident || !streaming || fully_resident() || host_leg_decode(columns)`。
  基线 `gpu=17040`、`total=30720`、`host complement=13680`，`fully_resident()` 假；
  `host_leg_decode(8)` 因宽 verify 默认被拒（`expert_stream.cpp` 4389–4430：
  `verification_wide = columns>1 && verification_pass(); if (verification_wide &&
  !verify_host_leg_enabled()) return false;`）。于是走 split 分支：route ids D2H、
  `ensure(ids, top_k, columns=8, ...)`（ffn.cpp 4234 附近，`ensure_split` 见
  `expert_stream.cpp` 5219+）→ ensure 0.2–0.4 ms/层。`ensure` 的 `NINFER_ENSURE_SPLIT=1`
  探针（expert_stream.cpp 7727+ `EnsureProbe`）可给出 fetch/validate/needs/place/tally/
  resident/publish/required/upload/tail 分项，本轮日志未开启。
- 防回归结构：`model_instance.cpp` 8998–9110。`graph_ok` 先经 `want_graph`；
  `NINFER_SPEC_GRAPH` 等 spec graph 关闭时直接跳过（9005–9012）；非 every_layer 时需要
  host-leg 永久分区（`NINFER_HOST_LEG_GRAPH`+`NINFER_STATIC_PLACEMENT`+
  `NINFER_HOST_STATIC_SEATS`+`NINFER_HOST_FULL_PIN`+seat_plan_installed，9042–9058）；
  最后 **`resolution.kv_host_residency_active && use_cuda_graph` 会把图关掉**
  （9103–9110，日志 `[graph] skipped: KV residency may need a Host fetch inside the
  step`）。这就是默认 DFlash2 长上下文（KV host-residency）连普通 whole-step graph 都
  没有的原因；`NINFER_KV_NO_HOST_RESIDENCY=1`（3063–3084）才会放开，代价是 full-KV
  多占显存并抬高 GPU span（no-spec 对照：graph 恢复但 decode 61.1/42.7，慢于 66.5–68.1）。

### 1.4 既有探针与建议新增探针

已存在且本轮用到的：

- `NINFER_STAGE_TIMING=1`：`[layer]` / `[mixer]` / `[ffn]`（text.cpp 4909–4945、
  ffn.cpp 4808–4845）。
- 更细 FFN：`NINFER_SPLIT_TIMING`（ffn.cpp 4881）、`NINFER_GAP_SPLIT`（逐层 delta）、
  `NINFER_ROUTE_SPLIT`（route 分项）、`NINFER_ENSURE_SPLIT=1`（ensure 分项）、
  `NINFER_LAYER_GRAPH_DEBUG` / `NINFER_LAYER_GRAPH_REPORT`（ffn.cpp 5872/5888）。
- 投机轮：`NINFER_SPEC_ROUND_TIMING`（decode.cpp 2934，`[spec-round]`）、
  `NINFER_DFLASH_CAPTURE_TIMING`（decode.cpp 2951，`[spec-finish-t]`）、
  `NINFER_GRAPH_TRACE`（`[warm-ts]`/`[graph]`）、`NINFER_SPEC_CAPTURE_TRACE`（graphs.cpp
  1262/1339）、`NINFER_POOL_ADMIT_CHECK`（decode.cpp 3355）。
- QSA/路由：`NINFER_QSA_HOST_TIER_STATS`、`NINFER_HOST_ROUTE_PROBE`、
  `NINFER_QSA_OP_TIMING`（按既有 run 环境）。

本轮**没有**同时开启 `NINFER_STAGE_TIMING` 与 `NINFER_DFLASH_CAPTURE_TIMING` 的 run，
两类证据需跨 run 对照。要把 launch 内部的 ~32 ms 完全闭合，建议后续加（本轮不改源码）：

1. `draft.cpp` `dflash_decode_batch_body(Finish)`：tree facts/plan、staging、调用
   `target_verify_forward`、`target_accept`、commit、egress D2H 各一段宿主 clock。
2. `text.cpp` `target_verify_batch_impl`：embedding、QSA begin、PLE（alloc、D2H、sync、
   begin、opened 分开）、`run_layers`、tap/head/argmax/mask/sampling。
3. PLE 段可直接验证 §3 P2 的收益上限；`[ffn] ensure` 用 `NINFER_ENSURE_SPLIT=1` 一次
   跑到哪一子项在大头（fetch/validate/needs/place/upload）。

## 2. 为什么 MTP merged Round graph 的 ">90 s + free 334 MiB" 不是捕获慢

- `graphs.cpp` 1038–1042：`finish_batch_limit = mtp ? max_concurrency :
  dflash2_finish_batch_limit(...)`；MTP 的 `forward_profiles = mtp_graph_profiles(capacity,
  draft_window)`。`graph_profiles.cpp` 49–53：`causal_resource_profiles(capacity,
  2*draft_window)`；tiers 为 `kCausalVisibleTiers {128,512,2048,4096,8192,16384,32768}`
  （15–16 行），k=3 时 visible_offset=6，得到 7 个 tier 加末尾 `capacity-1=262143`，共
  **8 个 profile/批**。
- 批次过滤：`spec_capture_covered(batch)` = `spec_verify_device_columns_covered(
  (draft_window+1)*batch)`（graphs.cpp 1279–1282）。k3 下 verify 宽 4×batch：EC=12800
  （pool=17040）时 batch 1..4（宽 4/8/12/16）被覆盖 → 4×8=32 profiles；EC=11000
  （pool=14520）时 batch 1..3 → 24 profiles。即 C5–C8 的 MTP 轮不会走 merged Round
  graph（eager fallback），这不影响 C1 单 lane 目标。
- 每次捕获：`spec_verify_device_prepare` → `capture(Round)` → 逐 profile；最后
  `instantiate_graph_family`（graphs.cpp 1314–1372）。`[warm-ts]` 每个 profile ~7–10 ms。
- 实测：
  - `s1_mtp_k3_nohr_short`：首次捕获 32 profiles 在 t=0–334 ms 完成；
    `[graph] speculative family captured: ... batch_profiles=8 profiles=32 families=round`；
    `capture measured +45.9 MiB (allowance 656.0 MiB)`。随后 WDDM 压力（free=351.6 MiB
    < low=850）进入 active，释放 retained cache（free=302.1）、`expert_pool cannot shrink
    further: capacity=12782MiB floor=12782MiB`、释放 whole-step decode graphs 并在
    t=3523–3749 ms 重捕获 32 profiles；QSA resize `reason=wddm-active` 反复 defer；日志
    无任何 done 行（请求未完成）。
  - `s1_mtp_k3_nohr_ec11_short`（env：`NINFER_KV_NO_HOST_RESIDENCY=1`、
    `NINFER_MTP_SPEC_COST=0`、`NINFER_EXPERT_CACHE_MB=11000`、
    `NINFER_STATE_PROFILE_QSA=0`、`NINFER_STATE_IMAGE_DEVICE_SLOTS=1`）：24 profiles
    195 ms 捕获完成，+28.1 MiB；`qsa-stream free_after_mib=1845.1`，summary free
    1833–1913 MiB、`wddm_active=false`；tier0 图未捕获（无 65536-row 线性路由，回退 full
    head，属正常）；`[graph-update] failed ... fallback to instantiate` 是 profile 复用的
    正常回退，不是捕获失败。服务：req#2 decode 69.7 tok/s（mtp accepted 83/129=64.3%），
    req#3 57.2（81/136=59.6%），对比基线 MTP k3 98.9/91.1。`NINFER_STATE_PROFILE_QSA=0`
    使该臂未尝试 QSA 增长（summary `qsa_stream_slots=4096`），因此不能代表长上下文。
- 结论：捕获时间/显存增量（~0.2–0.35 s、28–46 MiB）都不是问题；**问题是 full-KV
  （默认 nohr 下 `kv: 37450 pages, 4435 MiB reserved`）叠加 12800 MiB EC 后服务期只剩
  0.3–0.6 GiB free，低于 WDDM 低水位 850/高水位 1100，触发压降、重捕获与 QSA resize
  长期 defer**。加上 merged Round 图每轮仍走 device-only verify placement + host-complement
  upload 服务（`spec_verify_place`，`graphs.cpp` 1328 的 `spec_verify_device_prepare`），
  短上下文已实测变慢约 30%；长上下文是否有收益、以及退化中"full-KV GPU span"与"每层
  seat/upload 服务"各占多少，需要补 `NINFER_MTP_GRAPH_ROUND=0`（或 `NINFER_SPEC_GRAPH=0`）
  的无图对照。

## 3. 可行杠杆与排序

### P1 MoE ensure（约 8–16 ms/轮，最大单项）

- 现状：verify columns=8 走 split 分支，`ensure_split` 每层做 host 侧 route 扫描/占位/
  上传簿记；0.2–0.4 ms/层。columns=1 的 no-spec/host-leg 路径 `ensure≈0.0` 是因为
  `host_leg_decode(1)` 为真走静态分区（`s1_nospec_nohr_short` `[ffn] ensure 0.0`）。
- 选项：
  1. **诊断先行**：`NINFER_SPLIT_TIMING=1 NINFER_ROUTE_SPLIT=1 NINFER_ENSURE_SPLIT=1`
     跑一枪长 k6，看 ensure 的 `needs/place/tally/publish/upload/tail` 哪项占 0.3 ms。
     若大头是 route id 读回/校验，可考虑复用 Forward 已知的 router 结果或异步管道；
     若是 upload/占位簿记，则需要结构改动。
  2. **`NINFER_VERIFY_HOST_LEG=1`（现成开关）**：宽 verify 走永久静态 host-leg 分区
     （`host_leg_decode` 对 verification_wide 放行，`moe_resident_static_partition`
     返回 true → split 的 resident 分支跳过 ensure；`ffn.cpp` 3627–3645）。省掉
     8–16 ms host，但 kernel 直接解引用 mapped host alias（PCIe）；round 12 在 T=1
     宽 verify 旧配置测得约 3× 回归（46 vs 122）。当前 k6/EC12800 下值得用长请求 A/B
     一次，预期 host launch 明显下降、decode 大概率仍低于 70（除非 GPU 侧被 Launch 隐藏）。
  3. **eager 复用 captured 的静态 device placement**：把 `spec_verify_place`
     （admit→seat→expand→mask3→masked routed_swiglu）从仅捕获路径扩到 eager，可避免 host
     ensure，但需要 doorbell 上传服务与 host-complement 每层重排上传；round 11 在 captured
     T=1 上实测每层 ~0.75 ms ×41 ≈ +30–40 ms/轮（还伴随 accept 下降），比 ensure 更贵。
     除非同时做到完全 device-resident（24 GB 放不下 30720×0.75 MiB≈23 GiB）或
     host-alias 足够快，否则不划算。
  4. **EC/静态比例调整**：EC 12800→14000+ 可让更多专家进 VRAM，减少 host-complement
     命中，但 free 只剩 ~0.3–0.6 GiB（nohr 下）或 ~2 GiB（默认 host-residency），加 EC
     会挤压 KV/WDDM；最多边际缓解 ensure，且 `ensure` 仍会为每次 verify 做簿记。
  5. **ensure_split 微优化**：若 probe 显示大量时间是 host 侧对 8×top_k=64 ids 的循环/
     推送，可尝试批量化或把校验下沉设备端；属中等工作量代码，收益上限 8–16 ms。

### P2 eager PLE verify window（约 1–4 ms，且去掉每轮分配抖动）

- 位置：`text.cpp` 2686–2696。每轮两个 `PinnedHostBuffer`（`cudaMallocHost` +
  `cudaFreeHost`）、两次 4–32 字节 D2H、一次 `cudaStreamSynchronize(stream)`。
- 改法（代码，未实施）：把 `schedule_state.host_drafts`/`anchors`/`proposal_extents`/
  `valid_columns` 的 host 值传进 `target_verify_batch_impl`（captured 路径在
  decode.cpp 3288–3311 已有完全相同的构造），或提供
  `PleStage::begin_host_ids()`；pinned 缓冲改为成员/静态复用（最大
  width×batch×4 B 与 batch×4 B，几十字节级）；同步改为等待 Forward 末尾记录的事件
  （`dflash_draft_handoff->ready`），或直接复用 captured 路径的
  `draft_handoff->ready.synchronize()`。
- 预期：消除每轮两次 pinned 分配的驱动抖动（分配成本可能 0.1–1 ms 级，需 probe 确认）
  和全 stream 同步换成事件等待；**不能消除等待 Forward draft 完成**（PLE host hash 需要
  drafts，captured 路径也同样等待），因此收益主要来自分配、两次额外 D2H 与同步范围，
  1–4 ms 量级；但它也消除一个潜在的 WDDM 驱动阻塞点。风险：必须严格保持 PLE window
  的 ids/valid/commit 语义（tree 默认关，但保持 `tree_ple`/batching 一致）。

### P3 MTP merged Round graph（内存治理 + 长上下文验证）

- 已达成的部分（新证据）：图能捕获、能回放（短请求有 mtp accepted 输出），捕获仅
  0.2–0.35 s、+28–46 MiB。默认配置唯一硬阻塞是服务期 free 0.3–0.6 GiB 触发 WDDM
  压力与 QSA resize defer。
- 解除内存压力的配置臂（见 §4 表）：
  - EC 12800→11000：+约 1.8 GiB free（实测 351→1845/1913 MiB），代价是 pool
    17040→14520 experts、host complement 13680→16200、capture batch 覆盖 4→3。
  - `NINFER_MTP_RESIDENT_EXPERTS=0`（recipe 默认 2）：释放 MTP drafter resident experts 的
    VRAM（具体 MiB 需启动日志确认；drafter 走流式可能略慢）。未在本轮日志验证。
  - 去掉 `--vision`（如果服务不接图像）：仅省 vision 权重/临时缓存，量级未测，低优先级。
  - QSA：长上下文需要保留 `NINFER_STATE_PROFILE_QSA` 默认（允许 slots 32768/window
    131072 增长），因此 EC 11000 臂必须去掉 `NINFER_STATE_PROFILE_QSA=0` 重跑，确认 resize
    在 free≈1.8 GiB 下能完成且不触发 WDDM。EC 12800 臂无论 state=1 与否 free 都不够。
  - 捕获成本本身不需要再优化（0.3 s、+46 MiB）；若未来要减，唯一直接手段是减少
    profile/批次数（代码加 `NINFER_MTP_GRAPH_*` 上限，或只捕 batch1），但当前收益不在
    这里，不建议先做。
- 必须补的对照：
  1. `MTP k3 + NOHR + SPEC_COST=0 + EC11000 + state=1`，**无图**（`NINFER_MTP_GRAPH_ROUND=0`
     或 `NINFER_SPEC_GRAPH=0`），短/长请求，隔离 full-KV GPU 成本与图/上传服务成本。
  2. 同配置有图，长请求（108K cached 与 cold），看 70.7 的长上下文瓶颈是否被消除。
  3. 加 `NINFER_VERIFY_HOST_LEG=1` 的宽 verify（columns=4）host-leg 变体，比较
     device seat/upload 服务 vs host-alias 读；round 12 在 DFlash2 宽 verify 上 host-alias
     很慢，MTP columns=4（4 行、top-8）可能不同，需实测。
  4. 若短上下文仍有 ~30% 退化而长上下文无收益，则该图族不应在 auto/performance 默认开；
     可仅作为长上下文或 idle 后按需切换，或继续走 host-residency eager（当前 MTP 98.9
     短、长未测）。

### P4 DFlash2 Finish 捕获 / hybrid（不解决 108K 的 32 ms）

- 现状：默认 `HYBRID=0`；即使 `HYBRID=1`，108K 的 `maximum_frontier` 落在
  `chosen->max=262143` 桶，`max_frontier` 默认 2047 时 `hybrid_rejects_profile=true`，
  日志一次 `[spec-finish] hybrid: frontier=... envelope_max=262143 exceeds max_frontier
  ... runs eagerly`；`finish=nullptr` → 跳过 prepare/prepin/PLE/upload，整轮 eager。
- 若 `HYBRID=1 NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER=262143`：还要
  `NINFER_KV_NO_HOST_RESIDENCY=1` 才能让 `use_cuda_graph` 不被 9103 关掉（hybrid 在
  model_instance 7967–7981 会把 full-KV 请求打开，但 9103 的 KV residency 守卫需 NOHR
  解除；且 `loop_graph_full_kv` 仅在 loop_adapter loaded 时生效，当前 DFlash2 常规路径
  不依赖它）。捕获侧还有两个门：
  - host-complement gate（graphs.cpp 1406–1448）：T=1、`loop_schedule_passes<=1` 且
    `!verify_host_leg_enabled()` 时，只要任何 routed stream 的
    `host_leg_host_experts()!=0`（本机 13680）就拒绝捕获并打印 `[spec-finish]
    host-complement gate ...`；`NINFER_DFLASH2_FINISH_GRAPH_ALLOW_HOST_COMPLEMENT=1`
    才强行捕获，回放时走 device-only seat/upload，round 11 实测 +30–40 ms/轮。
  - `NINFER_VERIFY_HOST_LEG=1` 可绕过 host-complement gate（静态 host-alias），但
    round 12 旧测量 wide verify 46 vs 122 tok/s；且 QSA 捕获代表 frontier=0 的高阈值桶
    问题（round 11/12 记录）仍未修。
- 因此：long 108K 的 captured Finish 在当前配置下要么被拒，要么慢；不建议把它当 130
  的主路径。值得单独做的短上下文实验：`HYBRID=1`（默认阈值 2047，保持 KV
  host-residency 会先被 9103 关图，所以还需 `NOHR=1`）短请求；round 10 旧测量 captured
  Finish 在短链 62.4 vs eager 117.4，说明回放慢于 eager，需先看当前版本是否已改变。
- `NINFER_DFLASH2_FINISH_BATCH_MAX` 默认 1（只捕 batch1），C8 需设 0/8；与单 lane 目标
  无关。`NINFER_DFLASH2_FINISH_GRAPH_FORCE_EAGER=1` 可在保留捕获族时强制 eager 对照。

### P5 LayerGraphs 扩展到 wide verify（columns≤8）

- 现状 `LayerGraphs`（ffn.cpp 1092+）：在 split 的 resident 分支只有
  `host_leg_layer_graph && host_leg_form && columns==1 && graphs.enabled() &&
  !window_capture()` 时包裹 `resident_run`（ffn.cpp 3700–3725）；streamed 全驻留尾部在
  5842 包裹；baseline verify 走 split 分支（非 resident），**完全不经过 LayerGraphs**。
- 因为 ensure 占 0.2–0.4 ms/层而 routed_swiglu 提交约 0.05–0.1 ms/层，即便扩展条件到
  columns≤8（配合 `VERIFY_HOST_LEG=1` 使 layers 走 resident/静态分区），host 侧最多省
  2–4 ms，device 侧 host-alias 变慢仍在；且每 bank 的 capture key 含 buffer 地址/形状/
  mask 代际（ffn.cpp 1104+ 注释），verify 宽度随 k 变化会新增捕获条目与显存。结论：
  收益不匹配 14 ms 缺口，优先级低于 P1/P2；只有在 host-leg 验证成功后作为增量优化。

### P6 其他

- **k/width**：DFlash2 k6→k5 把 verify 宽 7→6，只轻微减少 token 维 kernel/ensure 工作量，
  但 tokens/round 同步下降，host 每层固定开销（route/ensure 基础簿记）不按宽度线性减少，
  预计净负；MTP k3 的 verify 宽 4 本身已小，98.9 短的差距不在 width。
- **CPU split 并发**：本机日志 `[ffn]` mask/device/cpu 恒 0，说明 verify 路由全部经
  device 上传/驻留，CPU half 无工作，无可并发项；只有 host-complement 增加到一定程度或
  CPU split 策略变化时才相关。
- **kernel fusion**：mixer 0.13–0.19 ms/层（attn 0.11–0.15），40 层约 5–7 ms；即便融合
  省一半也仅 2–3 ms，且风险高。FFN 的 routed_swiglu 已是融合 kernel；真正的时间在
  host 簿记（ensure/route）而非 launch 数量。

## 4. MTP / DFlash2 A/B 臂与预期（供 lead 直接执行）

所有臂保持现有 r18 公共 args（`--spec ... --draft-tokens ... --kv-dtype rk4v4
--controller-mode auto --kv-capacity auto --kv-evict auto --wddm-evictable-budget
--preserve-thinking --default-max-tokens 65536`），仅列差异；baseline `[recipe]` 会注入
`NINFER_MTP_RESIDENT_EXPERTS=2` 等内部项。

| 臂 | 关键 env / args | 观测目标与预期 |
|---|---|---|
| M0（已有）MTP k3 默认 | 无 NOHR；KV host-residency | 短 98.9/91.1 accept 64.3/59.6；长上下文未测；whole-step graph 被 9103 关。 |
| M1（已有，失败观感） | `NINFER_KV_NO_HOST_RESIDENCY=1 NINFER_MTP_SPEC_COST=0` + state=1 | 捕获 32 profiles（0–334 ms，+45.9 MiB），但服务期 free 351→302→275–341 MiB、WDDM active、QSA resize 全 defer、重捕获 32 profiles；无请求完成。**不要重复该臂。** |
| M2（已有） | M1 + `NINFER_EXPERT_CACHE_MB=11000` + `NINFER_STATE_PROFILE_QSA=0` | 捕获 24 profiles（195 ms，+28.1 MiB），free 1.84–1.91 GiB，WDDM 不活跃，QSA 不增长；短 decode 69.7/57.2（accept 64.3/59.6）。 |
| M3 | M2 去掉 `NINFER_STATE_PROFILE_QSA=0`，其余同（EC11000、EC 不回升） | 预期 free 仍 >1.5 GiB，QSA 能增长到 slots 32768/window 131072；长上下文可用且不触发 WDDM；短 decode 仍应 ~70（非目标）。 |
| M4 | M3 + `NINFER_MTP_GRAPH_ROUND=0`（或 `NINFER_SPEC_GRAPH=0`） | 无图对照：分离 full-KV GPU span 与图/device-seat/upload 成本；若 M3≈M4 说明图没有收益，若 M4≫M3 说明图退化来自 host-complement 服务。预期 M4 短 decode 可能 >70 但 <98.9。 |
| M5 | M3 + `NINFER_MTP_RESIDENT_EXPERTS=0` | 释放 MTP drafter VRAM，可再把 EC 留在 11000 或回升；drafter 流式后短/长 decode 变化需测；预期 free 更高、WDDM 余量更大，decode 略降或持平。 |
| M6 | M3 + `NINFER_VERIFY_HOST_LEG=1`（可加 `NINFER_HOST_LEG_LAYER_GRAPH=1`） | wide verify columns=4 走静态 host-alias、跳过 device seat/upload；预期若 seat/upload 服务是退化主因则 decode 上升，若 PCIe alias 慢则下降；对照 round 12（46 vs 122）。 |
| M7 | M3 + `NINFER_STATE_IMAGE_DEVICE_SLOTS=1`（若已默认则确认）+ 去掉 `--vision` | 进一步 free 余量；`--vision` 只在无图像负载下测；预期影响 <0.5 GiB，作为二线保险。 |
| M8 | MTP k3 + `--max-concurrency 4`（或新增代码上限） | 仅当要验证 C8 捕获覆盖/内存时；C1 目标不需要；会牺牲 C8 lane≥60，不推荐默认。 |
| D1（已有/重测） | DFlash2 k6 `HYBRID=0`（默认）+ 长 108K | launch≈32 ms、decode 70.7/22.2（accept 达标，host 不达标）。 |
| D2 | D1 + `NINFER_VERIFY_HOST_LEG=1` | 省 ensure（8–16 ms），host launch 应下降；预期 decode 因 host-alias 宽 verify 而下降（旧 46 vs 122），用于确认当前 k6 是否仍如此；短/长各一。 |
| D3 | D1 + `NINFER_KV_NO_HOST_RESIDENCY=1`（无图） | 隔离 full-KV GPU 成本（no-spec 对照显示 -3~-6 tok/s）；预期 DFlash2 host 提交不变、decode 略降，证明单靠 NOHR 无用。 |
| D4 | D1 + `NOHR=1 HYBRID=1`（默认阈值 2047，batch_max 默认 1） | 仅短 frontier 命中；108K 应打印 `[spec-finish] hybrid ... exceeds max_frontier=2047` 并 eager。预期长无变化；短可能因 round 10 的 replay 慢而退化。 |
| D5 | D4 + `NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER=262143`（无 VERIFY_HOST_LEG） | 预期 `[spec-finish] host-complement gate ...` 拒绝捕获（13680 experts），长仍 eager；若加 `NINFER_DFLASH2_FINISH_GRAPH_ALLOW_HOST_COMPLEMENT=1` 则强捕但回放每层 seat/upload +30–40 ms/轮，decode 更低。仅作诊断，不建议运行长请求超过数轮。 |
| D6 | D5 + `NINFER_VERIFY_HOST_LEG=1` | 绕过 gate；预期长请求 host launch 降到图形启动量级，但 GPU/host-alias 与 QSA 代表 frontier 问题使 decode 大幅低于 70；用于验证“图化也不够快”的上界。 |
| D7（诊断，必做） | DFlash2 k6 长 108K + `NINFER_STAGE_TIMING=1 NINFER_GAP_SPLIT=1 NINFER_ROUTE_SPLIT=1 NINFER_ENSURE_SPLIT=1 NINFER_LAYER_GRAPH_REPORT=1 NINFER_SPEC_ROUND_TIMING=1 NINFER_DFLASH_CAPTURE_TIMING=1 NINFER_QSA_HOST_TIER_STATS=1 NINFER_HOST_ROUTE_PROBE=1` | 一个 run 同时拿到逐层/ensure 分项/轮边界/图选择/QSA；为 P1/P2 定预算，避免跨 run 拼数。 |

预期与决策含义：

- 如果 M3 长上下文在 108K cached 达不到 >130（甚至低于 M0 的 ~70.7），而 M4≈M3，说明
  full-KV MTP 图的瓶颈在 GPU，应停止全图化并保留 host-residency eager，把精力放到
  DFlash2 的 P1/P2 host 优化或 MTP 的 eager host 优化。
- 如果 M4 明显快于 M3（例如 >100），说明 host-complement 的 device seat/upload 服务是
  主因，优先做 M6（host-leg 宽 verify）或给 MTP Round 图加静态分区/席位优化；round 12
  的 host-alias 慢是 DFlash2 k7/宽 verify 旧配置，需以 M6 新数据为准。
- 如果 D3≈D1，说明 NOHR；如果 D4 短也不如 D1，则短 frontier hybrid 也不值得打开。
- 任何 WDDM 臂都应同时看 `[tier-plan]`、`[qsa-stream] streamed_device_mib/free_after_mib`、
  `[wddm-governor] pressure baseline saved/enter/release`、`[state-profile] QSA resize
  deferred`、`[graph] speculative family captured` 与 `[graph] capture measured`；本轮的
  `capture measured` 允许额度 656 MiB 远大于实测 28–46 MiB，不是内存矛盾点。

## 5. 残余问题 / 未验证项

- 没有同 run 的 DFlash2 长请求 `[layer]/[ffn]` 与 `[spec-finish-t]`；0.55–0.80 ms/层是
  d7/grown run 的值，d6 的 launch 略低（均值 32 vs 层外推 24–32），需要用 D7 闭合。
- eager PLE window（alloc/D2H/sync）的实际毫秒数未知；本文给的是机制与 1–4 ms 的
  保守估计，需加 §1.4 的时钟点。
- `ensure_split` 的 0.2–0.4 ms/层内部构成未知；`NINFER_ENSURE_SPLIT` 探查是 P1 的第一
  步，且要在长 k6 的 verify 轮中开启（短请求/预填充混杂会污染均值）。
- MTP k3 的长上下文（108K cached/cold）性能与 accept 未在基线 M0 或 M2/M3 上测过；
  130 tok/s 目标需要长上下文证据，短上下文 98.9 不能外推。
- EC 11000 臂是否在长上下文导致更多 host-complement 路由、QSA resize 后 free 是否仍
  安全，需要 M3 实测；`NINFER_MTP_RESIDENT_EXPERTS=0` 的实际释放量与 decode 影响也需
  启动日志确认。
- `spec_verify_device_prepare`/device-only seat/upload 服务在 MTP merged Round 图与
  DFlash2 captured Finish 中是同一套机制；本文对 round 11 的 +30–40 ms/轮只作历史引用，
  当前 HEAD 上是否因后续 host-leg 门禁/优化而变化需 M6/D6 数据。
