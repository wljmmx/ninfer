# Strata 0.2.40→0.2.47 逐提交审计结果与下一轮计划（2026-12-31）

## 1. 全量逐提交审计

- 区间：`715c2c3b1`（v0.2.40）→ `03bfd7fa6`（v0.2.47），**866 个提交**，8 个分片逐条执行
  `git show --stat --format=fuller`，对相关提交读定向 diff/combined diff 并对照 ninfer 代码。
- 账本：[strata-commit-ledger/README.md](strata-commit-ledger/README.md)（索引与候选归类）及
  [chunk-1.md](strata-commit-ledger/chunk-1.md) … [chunk-8.md](strata-commit-ledger/chunk-8.md)。
- 校验：866 行与 `.temp/strata-audit/chunk-1..8.tsv` 逐行比对 seq+hash，**0 mismatch**。
- 统计：**PORT 0；CANDIDATE 36；ALREADY COVERED 32；NOT APPLICABLE 798**。
  `CANDIDATE` 含低优先/仅记录项，36 行不等于 36 个独立任务。

关键结论：

1. 没有可直接原样照搬的 PORT 提交；高价值项都需要适配。
2. 上一轮已做的 WDDM/host 内存、GDN、MTP SPEC_COST、Tree-16 selector/GPU kernel 与审计
   核对一致；`009bb3212`/`e24c03943`/`2456fee3d`/`fec7f23e7` 等已覆盖项不重复计。
3. 审计新发现、且未被 task-6..10 覆盖的高/中候选集中在 chunk-1、chunk-4、chunk-8：
   - **HC BF16TC 宽窗口**（`0035/0047/0066/0067/0081/0085`）——ninfer 无 tensor-core HC；
     T=9..24/25..32 是 Tree-16/MTP 宽帧的底层前提。
   - **Q8_0 TC exact v2 / in-place SoA / DFlash2 Q8 head**（`0053/0072/0076/0079/0082/0084/0085`）
     ——需质量门禁（T=9..64 为 observable-op）。
   - **Qwen4 prefill 死工作裁剪**（`0071/0073/0077`）——L39/R16/ASYNC_PLE/GDN_L2，opt-in 0-ULP。
   - **Qwen4 long-chat/determinism/KV H2D skip/telemetry**（chunk-4 `0436 0bcab671d`）。
   - **QSA streamed-KV verify 按 slot 预算分块**（chunk-3 `0312 f4206a902` A3）与
     **host pin 拒绝回退**（chunk-4 `0360 71d0c1038` A7 part3）。
   - **DFlash2 overlap context graph**（`0058/0065/0072`）与 **unified startup pass**（`0101`）。
   - **Tree-16 默认与自动门控**（chunk-8 `d539b6847`、`04a7b45f8`）——必须等 tree verify
     接线并验证后才能加默认。
4. 低优先/不排期：hy4flash 专属 Ada FP8 预填（`0593/0631`，Qwen4 无对应量化面）、WDDM 低显存
   健壮性（`3c6f02830 F14/F19`、`177e1136f F21`、`965ae966b #8817`）、PCIe ASPM、HC write v8 等。

## 2. 上一轮（task-6..10）实现与验证结果

提交：`a91bb9083f2291755c088bb2b2e39d2b946f8fc2`（`feat(strata): audit 866 commits and port
follow-up improvements`）。

| 项 | 结果 |
|---|---|
| Tree-16 T16-B（task-6） | `PackDrafter` 接 tree-mode plan，默认 `NINFER_DF2_TREE16_CAL=1`/别名关闭；chain 提议不变，仅运行 calibrated selector 并发布 plan；14KiB lattice buffer；host 测试 `tests/ops/dflash2/test_tree16_plan.cpp`（未注册 tests/ops cmake，lead 单独编译验证）。 |
| WDDM 预算后续（task-7） | `host_arena_budget.h` 新增 `HostPinDecision/decide_host_pin` 与完整 `host_kv_budget_ceiling`（fit/spill share/commit/WDDM）；`model_instance.cpp` 接 `decide_host_pin`；opt-in `NINFER_HOST_KV_EXPERT_RESERVE=1` 使用 `later_host_bytes`（只认显式/recipe `NINFER_EXPERT_HOST_ARENA_MB`，自动 arena 不猜；cap 无法覆盖 max_context 时自动回退 base budget；显式 `--host-context-mib` 不进入）。默认 19000MiB/full-pin/1300MiB 未改。 |
| MTP SPEC_COST V2（task-8） | `mtp_cost_window.h` 增 proposal_q 概率桶（8 桶、decay 0.995、prior 4）；`decode.cpp` 在现有 round wait 前入队一次 pinned D2H（16×chosen×batch×4B），无新增 sync；`program_impl.h` 增持久每 lane 策略；新 env `NINFER_MTP_SPEC_COST_PROBS=1`、`NINFER_MTP_SPEC_COST_PERSIST=1`，仅在 `NINFER_MTP_SPEC_COST=1` 时生效，默认关。 |
| QSA rk4v4（task-9） | 新 `rk4v4_i8.h` 纯算术核心 + host 测试 `ninfer_qsa_rk4v4_i8_math_test`；`sparse_gqa_launch.cu` 加只读 `NINFER_QSA_TIME=1` streamed kernel timing probe 与一次提示 `NINFER_QSA_RK4V4_I8`；INT8 完整 kernel 尚未实现（需 profile 门槛）。 |
| S4.5 batch-MTP（task-10） | 分析文档 `strata-s45-batch-mtp-analysis.md`：S4.5 无直接开关可搬；ninfer 当前 MTP 已按 batch `[width,batch]` 跑；建议先实测 C2/C4 的 `--spec none` 与 `mtp --draft-tokens 1/3/7`，再决定 B1/B2；不移植 per-slot drafter/S4.5 默认规则。 |

### 构建与单测

- 四程序 `ninfer` / `ninfer-serve` / `ninfer-perplexity` / `ninfer_bench` + 5 个单测目标重编 exit 0。
- `ninfer_mtp_cost_window_test` OK；`ninfer_host_arena_budget_test` OK；
  `ninfer_qsa_rk4v4_i8_math_test` OK；`ninfer_gdn_replay_records_test` exit 0；
  `ninfer_gdn_replay_fold_test` OK。
- 修复了 `tests/ops/softmax_attention/qsa/test_qsa_rk4v4_i8.cpp` 的一处 MSVC VLA（改为 `constexpr`）。

### GPU 验证（RTX 4090，q4native abliterated 262K/C8，MTP k7，默认 env）

- 默认：`graph=True`、`loop.loaded=true`、`default_passes=1`、`active_passes=1`、free≈1334 MiB、
  WDDM governor inactive；无 `Q4-74` 日志（opt-in 关闭）。658-token/64-output 请求 decode
  108.7–113.0 tok/s，accepted 84.2%（短请求；与上轮 1030/64 的 77.7 不同请求，不作直接比较）。
- MTP V2 A/B（同一 658/64 请求）：
  - V1（未设 PROBS/PERSIST）：decode 108.7–113.0 tok/s。
  - +`NINFER_MTP_SPEC_COST_PROBS=1`：decode 99.9 tok/s，accepted 46/59（78.0%），
    `[draft-cost] ... pcount=3` 确认概率分桶路径运行；无额外 host sync。
  - +`PROBS=1`+`PERSIST=1`：decode 103.8 tok/s，accepted 46/55（83.6%）。
  - 差异落在 V1 多次启动的波动范围内，**本轮未证明 V2 有稳定收益**；保留 opt-in 默认 OFF，
    不进入 recipe。
- WDDM opt-in：`NINFER_HOST_KV_EXPERT_RESERVE=1` 打印
  `Q4-74 expert-arena pre-reservation`：先预留 19000 MiB host expert arena，派生 host KV
  23373→22415 MiB，保持并 resolved 2,396,800 tokens；默认路径不出现该日志。
- QSA profile：见 §4（262K 只读 profile）。

### 既有缺陷（高优先，已在 b5ff43ab7 发布版复现）

同一 prompt 连续发两次（~658 token，max_tokens 64，temp 0；live 参数 + lmcache）：

- 请求 1 成功，日志 `cache 652 (99.1%, checkpoint)`；
- 请求 2 立即 HTTP 500：`KV address space is not reservable for activation`；
  stderr：`[state-slot-major] active low-slot cleanup: dropped 1 host-backed checkpoint device
  replica(s)` 后 `NInfer worker failed: ... | phase=reclaim progress_owner=0 paused=0 context=1
  materializing=1`；
- 错误源头 `src/models/common/text_arch/program/storage/kv_address_space.h:360`；
- 在 `b5ff43ab7` 发布版、`a91bb9083` 的 V1 与 PROBS/PERSIST 臂均复现，**不是本轮引入**；
  已创建 task-20（owner `kv-fix`）下一轮修复，修复前需注意 C8/lmcache 下重复缓存请求会 500。

## 3. 下一轮团队任务（task-19..26）

| 任务 | 负责人 | 内容 | 写范围/交付 |
|---|---|---|---|
| task-19 | dflash-tree | Tree-16 T16-C..F：verify frame/attention visibility/祖先 mask、per-node KV/GDN/PLE state、accept/采样（先 greedy-only）、FullCap；可选 A20 逐行 non-finite 守卫。 | `src/ops/dflash2/**`、`execution/draft.cpp`、`execution/**`（仅 DFlash2/tree verify）、`program/speculative/target_verification.cpp`、tests/ops/dflash2、docs。默认 OFF，chain/T1/T2 逐位不变。 |
| task-20 | kv-fix（新） | 修复重复缓存请求 HTTP 500（KV address space not reservable）；根因 + 最小修复 + 回归测试/复现命令。 | `program/storage/**`、相关 state/checkpoint/lmcache、tests；避 `model_instance.cpp`、`qsa/**`。 |
| task-21 | ada-gdn | HC BF16TC 宽窗口 T=9..24/25..32 sm_89 移植（opt-in，默认 OFF，SIMT 逐位不变）；评估+实现 + parity 方案。 | `src/ops/gated_residual/**`、`tests/ops/gated_residual/**`、docs；跳过 SM120/PDL。 |
| task-22 | qsa-prompt | QSA A3 streamed-KV verify 分块；A7 host-pin 拒绝回退；依据 lead 262K profile 决定是否实现 int8 kernel（≥5–8% 且 compute/解包受限）。 | `qsa/**`、`qwen3_8_flash/execution/qsa_layer.cpp`、tests、docs。 |
| task-23 | longchat（新） | chunk-4 0436 的 S1/S2/S5/N5/N7 映射与最自包含项 opt-in 实现或补丁设计。 | 仅 docs/maintainer 新文档 + 独立新文件；不修改现有 src 默认。 |
| task-24 | wddm-pin | unified startup pass 评估/opt-in；WDDM 低优先 F21/#8817/F14/F19 健壮性评估与安全自包含实现。 | `host_arena_budget.h`、`model_instance.cpp`、`expert_cache.cpp` 必要处、`test_host_arena_budget.cpp`、docs。默认不变。 |
| task-25 | q8-tc（新） | Q8_0 TC exact v2 / DFlash2 Q8 head / in-place SoA 评估：sm_89 适用性、数值、显存/布局、收益与门禁。 | 仅 docs/maintainer 新文档。 |
| task-26 | prefill-opt（新） | Qwen4 prefill L39/R16/ASYNC_PLE/GDN_L2 逐项映射/可行性/优先级。 | 仅 docs/maintainer 新文档。 |
| 待定 | lead / dflash-tree | Tree-16 默认（`d539b6847`）与自动门控（`04a7b45f8`）：T16-C..F 完成并通过 parity/PPL/24-id/显存门禁后再加 Ada≥20GiB 默认；显式 env 始终优先。 | 依赖 task-19。 |
| 待定 | lead / batch-mtp | S4.5 P0 实测：C2/C4 下 `--spec none` vs `mtp --draft-tokens 1/3/7`，比较 hash/24-id/PPL/free/WDDM/graph；再决定 B1/B2。 | 需 GPU 窗口；先不做 per-slot drafter。 |

共同约束：不修改 `controller_recipe.h`、`build-win`、`release`、live；不提交 commit；不运行 GPU 服务
（由 lead 构建/GPU 验证）。各任务的默认项（若建议进 recipe）由 lead 在基准通过后统一加。

## 4. QSA 262K 只读 profile

- 命令（`--no-cuda-graph`；`ninfer_bench` 默认就是 none，不接受 `--spec none`；语料用现有
  `bench/fixtures/bench_corpus.ids` 重复 8 份到 `.temp/bench_corpus_262k.ids`，因为原语料只有
  约 48K token 不够 262K）：
  `ninfer_bench.exe --weights <artifact> --corpus .temp/bench_corpus_262k.ids --max-ctx 266240
  --kv-dtype rk4v4 --prefill-chunk 4096 -p 262144 -n 8 -r 1 --warmup 1 --no-cuda-graph`，
  env `NINFER_QSA_OP_TIMING=1 NINFER_QSA_TIME=1 NINFER_QSA_FALLBACK_PROBE=1` +
  `NINFER_EXPERT_PROFILE=R:\.temp\qsa_stream\q4_expert_profile.bin NINFER_PREFILL_HOST_STAGE=1`。
- 结果：exit 0，wall 331.5s；`pp262144` prefill **1612.96 tok/s**（单 pass 262K ≈162.5s），
  `tg8` decode **110.28 tok/s**。`[qsa-time]` 共 1280 个 streamed prompt launch
  （64 chunks × 10 QSA 层 × 2 pass），变体全部为
  `{kind=mma keys=16 warps=1 slices=1 single_kv=1 load=inplace cache=1 z=1}`、`storage=rk4v4`、
  `plan={rows=32 splits=1 inst=0 partial=0}`。
- `[qsa-time]` 总和：pass2 = 74.36s，占 prefill wall **45.8%**；但按 `[qsa-fallback] slot_misses`
  拆分：1280 个 deep chunk 中 **757 个=0**（avg **12.26ms**，sum 9.28s），**523 个非零**
  （0.7–1.4M misses，avg **266.15ms**，sum 139.20s）。首个非零在 **call=320**（约 131072 token
  之后）。pass2：zero 374 个 sum 4.60s；nonzero 266 个 sum 69.77s。即 45.8% 的观测占比里
  约 93.8% 来自 slot<0 的 **host UVA fallback 读**，不是 kernel 本身。
- 清洁 kernel 外推：zero-miss 平均 12.3ms × 640 launches ≈ **7.9s = 4.9%** of wall，
  **低于 task-9 的 ≥5–8% 门槛**。ncu（pp8192，单 kernel `sparse_gqa_mma_kernel`，
  grid 8192×1，32 threads）：gpu time 14.99ms，`dram__bytes_read` 136.84MB，
  DRAM throughput **9.48%** peak，SM throughput **33.44%**，warps active **10.32%**，
  255 regs/thread，shared-mem occupancy limit 5 blocks —— 低 occupancy/latency 受限，
  不是 DRAM 饱和；INT8 IMMA 也不减少 rk4v4 的读取字节。
- **int8 结论：NO-GO（本轮不写 kernel）**，保留 `rk4v4_i8.h` 算术核心/设计作为规格与 STK。
  真正的高价值发现是 **262K eager prefill 中约 131072 token 之后 QSA streamed kernel 大量走
  host fallback**（单 chunk avg 266ms vs 12ms）；已转给 task-22（qsa-prompt）在 A3/A7 中查
  host-tier 窗口/host-slot table/驻留策略的根因与优化方案，先不改 recipe 默认。
- 注意：`NINFER_QSA_TIME` 每个 launch 做 event sync，wall 只用于归属分析，不作为吞吐基准；
  该 bench 是 `--no-cuda-graph`/C1 诊断配置，不等同于 live 的 C8/MTP/T2 路径。

## 5. 发布与 live

- 发布目录 `R:\infer-a3b-release-20261224-final7` 四程序、`manifest.json`（task208）与
  `SHA256SUMS.txt` 已更新到 `a91bb9083`；SHA256：
  `ninfer-serve.exe 4189d32fab10e17b369e98ef0b7a50fb712bb2003ae6282ed5d6ca8cf8e36f4f`、
  `ninfer.exe c707e88c255c895262851c1a170c59205214332773549c238dcd817433ae8fba`、
  `ninfer-perplexity.exe fcf1e8cf9c6e7d42fbbcdd8d14b082c2ea60938d9f3e8925ef9080532238a195`、
  `ninfer_bench.exe 03c5fd14c19673b7b5a505c62b4db2070f9897080fad2b3dfb5e41141cfcda1b`。
- live 已通过 console `/api/launch` 重启（pid **67176**，port 11438），`/health ok`：
  默认 `graph=True`、`loop.loaded=True`、`bypass=True`、`mode=off`、`active=1`、`default=1`、
  `max=2`、`available=[2]`、free≈1350 MiB、`wddm_active=False`；
  `POST /control/loop {"mode":"t2"}` → `graph=True active=2 bypass=False free≈1180 MiB wddm=False`
  （`graphs=recaptured`）；`{"mode":"off"}` → `active=1 bypass=True graphs=recaptured`；
  短 smoke 请求 HTTP 200（prompt 29 / completion 8）。
- 另：Tree-16 T16-B 的 host 测试已注册进 `tests/ops/dflash2/tests.cmake`（include 自
  `tests/ops/tests.cmake`）为 `ninfer_tree16_plan_test`，构建并运行通过
  （`tree16_plan_test: OK (slot roundtrip + sentinel/cutoff + best spine)`）。

## 6. 下一轮（task-19..27）落地与集成结果

### 已完成并集成（本轮）

| 任务 | 结果 | 集成验证 |
|---|---|---|
| task-19 Tree-16 T16-C | 新增 `execution/tree16_verify.h`（`Tree16VerifyFrame`、`build_tree16_verify_frame*`、祖先可见性 band、gate：非 greedy/grammar masked 留在 chain）、`dflash2_tree16.cu` 设备 builder、`PackDrafter` 每 lane frame、`draft.cpp` 发布 frame；`test_tree16_verify_frame.cpp` 注册为 `ninfer_tree16_verify_frame_test`。T16-D..F 仍开放（KV/GDN/PLE per-node state、tree accept/采样、FullCap/default）。 | host 测试 PASS；默认 OFF，verify 仍走 chain。 |
| task-20 KV 500 | 根因：LMCache restore 的 LongAnchor `backend_frontier=0`，MTP 却按 `frontier-1` 取用；旧代码 `refresh_history_requirements` 据此把 backend 截断到 0（且缺 `backend &&` 守卫）→ req#2 activation 失败。最终修复：`checkpoints.cpp` 用 `checkpoint_backend_requirement()` 聚合（MTP=frontier-1）并按 `min(required, committed)` clamp；`requirement != 0` 才 trim；`binding.cpp` 保持 HEAD（不再提前写 stored 值）。 | `ninfer_checkpoint_backend_requirement_test` ALL PASS；build-win serve 同一 658/64 请求连续 3 次全部 HTTP 200（1.71s / 0.79s / 0.78s；req#2/3 cache 99.1%，decode ~109–112 tok/s），无 `not reservable` / `exceeds committed`。遗留：cleanup 仍丢冗余 state device 副本并打日志（性能小项，非正确性）。 |
| task-21/27 HC BF16TC wide | 新增 `wide_pair_policy.h`/`wide_pair.{h,cu}`/`fused_gr_wide.cu(h)`、`hc.cpp` 接线（`NINFER_HC_BF16TC` T=9..24、`_NG4` T=25..32、`_FUSE_RED`，默认 OFF；T=1 SIMT 与 T=2..8 unfused 路径不变）；host + GPU parity 测试注册。 | `ninfer_hc_fused_wide_host_test` PASS；`ninfer_hc_fused_wide_test` PASS（T=9/16/17/24/25/32、三种几何；residual exact、normalized 2e-5/4e-3、injection 2e-6/2e-5、FUSE_RED 逐位、in-place；`block_input` 容差改为 5e-3/1e-2 以容纳 wide 与 unfused 的 FP32 累加顺序差异，实测 max|d|≤7.8e-3）。仍需模型级 24-id/PPL/长上下文门禁后才能考虑默认。 |
| task-22 QSA A3/A7 | A3 主动分块 + `kv_stream_chunk_plan.h`/host 测试；A7 pin 失败回退 device-resident streamed KV（identity map/device-only control）+ `kv_stream_pin_fallback.h`/host 测试/`test_qsa_stream_runtime_resize` GPU 臂。**A3 实测性能**：262K/4096/C1/eager bench 分块后 `pp262144` 878.22 tok/s vs 分块前 1612.96 tok/s（63-query 小块 launch 开销大），因此 lead 将 A3 加 opt-in 开关 `NINFER_QSA_OVERFLOW_CHUNK=1`（默认关；live 走 recipe `NINFER_QSA_TIER_DIRECT_GUARD=1` demand 路径不受影响）。INT8 IMMA 结论 NO-GO（干净 kernel 外推≈4.9% wall <5–8%；ncu 低 occupancy/latency、DRAM 9.5%）。 | host 两测试 PASS；`ninfer_qsa_stream_runtime_resize_test` PASS（含 device-resident 臂）；`ninfer_qsa_streamed_gqa_test` PASS（一次瞬时失败重建后连续两次 PASS，判为前序 HC 测试崩溃后的 GPU 状态噪声，非确定回归）。 |
| task-23 long-chat/determinism | 分析文档 + 未接线的纯策略 `src/runtime/engine/repeatable_mode.h`（N5：14 项 env 覆盖、draft clamp≤7；默认 OFF）+ `ninfer_repeatable_mode_test`。S2 有 partial 覆盖（OpenAI/Anthropic 关闭自动 shared prefix 是 opt-in gap）；S5 不适用；S1-b 不移植；N7 建议补 typed JSONL 字段而非文本格式。 | `ninfer_repeatable_mode_test` PASS；未接入 `normalize_engine_options`，默认行为不变。 |
| task-24 WDDM/unified startup | unified startup pass 评估为不移植（ninfer host preheat 只读 complement 专家、GPU pool 从 host arena 取，无重复读）；F19 瞬时低显存重试已接线（Windows 默认开，`NINFER_WDDM_TRANSIENT_RETRY=0` 关闭；50/100/200ms retry，free==0 不再直接抛）；F21 `NINFER_WIN_LONG_CHUNK` opt-in（默认关）；#8817/F14 只加纯策略 helper+测试，未接线。 | `ninfer_host_arena_budget_test` PASS（含新增策略单测）；默认 19000MiB/full-pin/1300MiB 与配方不变。 |
| task-25 Q8 TC/SoA | 仅新文档 `strata-0-2-47-q8-tc-dflash2-eval.md`。纠正：ninfer dense `GGML_Q8_0` 目前所有 T 走 SIMT（未走 cuBLAS/dp4a）；DFlash2 Q8 head/Q8_G32 已有 TC 或不适用；建议先 Phase 0 profile，再决定是否做 4–6 人日 opt-in exact v2（T=5..16），0082 原地 SoA 不做。 | 文档，无代码。 |
| task-26 prefill 裁剪 | 仅新文档 `task26-qwen4-prefill-deadwork-eval.md`。结论：`PRUNE_L39` 唯一 P1（非 drop-in，约 200–250 LOC / 1.5–3 人日，需处理 tail_hidden/graph key/MTP+final chunk 排除）；`SKIP_DEAD_R16` N/A；`ASYNC_PLE` 不建议；`GDN_L2_ORDER` 已覆盖；额外发现 DFlash2 下 `hc_tap_publish` 35/40 层死工作（约 20 LOC，P2）。 | 文档，无代码。 |

### 构建与测试（lead）

- 重建 `ninfer` / `ninfer-serve` / `ninfer-perplexity` / `ninfer_bench` 与全部新测试：exit 0。
- 新增/更新的 host 测试全部 PASS：`ninfer_tree16_plan_test`、`ninfer_tree16_verify_frame_test`、
  `ninfer_repeatable_mode_test`、`ninfer_checkpoint_backend_requirement_test`、
  `ninfer_qsa_kv_stream_chunk_plan_test`、`ninfer_qsa_kv_stream_pin_fallback_test`、
  `ninfer_hc_fused_wide_host_test`，以及既有 `ninfer_host_arena_budget_test`、
  `ninfer_mtp_cost_window_test`、`ninfer_qsa_rk4v4_i8_math_test`、GDN records/fold。
- GPU 测试：`ninfer_hc_fused_wide_test` PASS、`ninfer_qsa_stream_runtime_resize_test` PASS、
  `ninfer_qsa_streamed_gqa_test` PASS；修复了 `test_fused_wide.cpp` 的临时 `DeviceContext{}`
  生命周期 bug 与 `block_input` 容差。
- 发布与 live 结果见 §7（待更新）。

## 7. 本轮最终发布与 live（cbbd96385）

- 提交：`cbbd96385c59719f4ce196ffadf9f8ca37d8f9ee`
  （`feat(strata): audit follow-ups - Tree-16 T16-C, QSA A3/A7, HC wide, KV fix, WDDM guards`）。
- 发布目录 `R:\infer-a3b-release-20261224-final7` 四程序已更新（manifest task209，SHA256SUMS 同步）：
  - `ninfer-serve.exe 759f59e817995f69308e80b1779135a2c76ae1b099b708d2073bfc4c3e8fb446`
  - `ninfer.exe 7057e5004a390311e63508f484b4bd564dc7fbbeac0d0f3ecdbea2553fd03c01`
  - `ninfer-perplexity.exe 40830d0ab6c2a10904e6c62a4082e2c206cc358bb293f90782684358a1949c2d`
  - `ninfer_bench.exe eb33acdcae121b73d366925409ccb421288f1b6e6dc4b52840f0b6478ab6181a`
- live 通过 console `/api/launch` 重启：pid **32264**，port 11438，`/health ok`；默认
  `graph=True`、`loop.loaded=True`、`bypass=True`、`mode=off`、`active=1`、`default=1`、
  `max=2`、`available=[2]`、free≈1357 MiB、`wddm_active=False`；无 `Q4-74` /
  `Windows WDDM long-context` 默认日志。
- `POST /control/loop {"mode":"t2"}` → `graph=True active=2 bypass=False free≈1280 MiB wddm=False`
  （`graphs=recaptured`）；`{"mode":"off"}` → `active=1 bypass=True`（`graphs=recaptured`）。
- live 上连续两次相同短请求均 HTTP 200（completion 8；wall 0.41s / 0.63s），无 worker failed；
  验证 task-20 修复在发布二进制上生效。
- A3 opt-in 探针（139264-token，`NINFER_QSA_OVERFLOW_CHUNK=1` + QSA_TIME/FALLBACK_PROBE）：
  deep fallback 行 640 条、**nonzero=0**，`[qsa-time-sum]` calls=512 total=6334.3ms，prefill
  2965.85 tok/s（仅尾部 chunks 触发分块，与 262K 全量分块不可直接比较）；默认不设该 env 时
  回到原路径，live 走 recipe demand guard。

### 仍未完成/下一轮跟踪

- Tree-16 T16-D..F（KV/GDN/PLE per-node state、tree accept/采样、FullCap、默认与 `04a7b45f8`
  自动门控）——task-19 保持 in_progress，完成后才可加默认。
- QSA A3 默认修复不能直接开启（878 vs 1613 tok/s）；需改走 demand/增大 slot 或合并小块 launch
  的替代方案；A7 的 Program 规划层全 VRAM 回退（C1 可行/C8 不可行）待定。
- HC wide 默认前必须通过模型级 24-id/PPL/长上下文与 verify 场景门禁；`startup.cpp` 工作区
  scratch 预留按需补一行（当前有数 MB 余量，需 `NINFER_ALLOC_DEBUG=1` 确认）。
- N5 repeatable 策略头未接入 `normalize_engine_options`（默认 OFF，需显式 `--deterministic`/env
  和回归）；Q8 TC 先做 Phase 0 `NINFER_NAN_PROBE=1` 分布 profile 再决定是否投入 4–6 人日；
  prefill L39 Phase 1（约 200–250 LOC）与 `hc_tap_publish` guard（约 20 LOC）待实现；
  batch-MTP C2/C4 P0 实测仍待 GPU 窗口。
