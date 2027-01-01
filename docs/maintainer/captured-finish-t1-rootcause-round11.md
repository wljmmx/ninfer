# Round 11 / task-80：DFlash2 captured Finish 在 T=1 比 eager 慢的根因定位

- 日期：2027-01-01（round 11）。仓库 `H:\repo-current` 工作树（基于 master `7ba144dea` 内容；
  round 10 默认 `NINFER_DFLASH2_FINISH_GRAPH_HYBRID` off、opt-in 阈值默认 2047）。本任务未跑
  GPU/serve、未 commit；GPU 由 lead 统一跑。
- 现场（round 10 GPU A/B）：tree OFF 短链 d12，hybrid=1+`MAX_FRONTIER=2047`（短 prompt 42→170
  落 [0,96]/[97,511] 捕获桶）short decode **62.4** tok/s、accept 29.7%（98/330） vs eager tree off
  **117.4**/29.7%（98/330）；7K prompt 在 [2048,8191] 桶 captured **29.2**/6.4% vs eager
  **74.9**/17.9%；78K/64K 在 hybrid=2047（7K/64K eager）下 short d12 75.5 vs eager 89.7、d7 91.0
  vs 102.3（full-KV+trim 576 代价）。captured 慢约 **+30–40 ms/轮**，且 7K accept 崩溃，短链
  accept 完全一样。

## 1. 结论（先给答案）

1. **主因（高置信，代码证据）：captured Finish 的 target verify 走了 `ffn.cpp` 的 device-only
   verify placement 路径（`spec_verify_place`），而 eager Finish 走 host-known split + CPU-half
   路径；前者每轮/每层把 host-complement 专家经 seat-upload 服务上传到 GPU 并等待 doorbell。**
   - `decode.cpp` 在 Finish 前后设置 `::SpecVerifyGraphScope verify_scope(finish != nullptr)`；
     `ffn.cpp` 只在 `spec_verify_graph()`（capture/重放）且 `verification_pass()`（text.cpp verify）
     时进入 `spec_verify_place`（`ffn.cpp:3476`）：
     `admit_launch`（`moe_pool_admit` 更新 wanted set）→ `moe_pool_seat`（移动专家 seat）→
     `expand_split_from_device_batch` → `moe_split_mask_and3` → masked `routed_swiglu`，并对每个
     layer slot<41 发布 mapped-host seat mirror 后执行 `moe_doorbell_wait_ready`
     （`ffn.cpp:1982–2060`，含 `[spec-verify] captured verify split layer: admit->seat->expand->
     mask3->masked routed_swiglu` 日志 `ffn.cpp:3511`）。GPU 侧等待 host upload 线程
     （`seat_upload_loop` → `split_seat_host_upload_layer`）把 changed experts 拷贝进 GPU 池。
   - 本机日志：`[host] static host-leg feasible: complement=14640 <= host_slots=31447
     (total=30720 pool=16080)`，即 GPU 池约 16080/30720 experts（每 bank ~134），**14640 个
     host complement 专家**。宽 verify 每层 `top_k * width = 8*13 = 104` 个 route value
     （`spec_verify_device_prepare` 每轮对 ~40 routed stream 做 `resync_split_set_from_seats`
     ×2、`ensure`/rebase、`admit_seed`）。device seat 路径每层都会把 wanted 专家换入 GPU 池并
     触发 host→GPU 上传；41 层 × 约 0.75 ms 的 seat-upload/doorbell 等待即 **~30 ms/轮**，与
     frontier 无关（短链 62.4 vs 117.4；7K 29.2 vs 74.9 量级吻合）。
   - eager Finish（`finish == nullptr`，`spec_verify_graph()==false`）在 `ffn.cpp` 走 generic
     split 分支：`fetch_ids_only` + `ensure()` + GPU masked（addressable）+ `split_host_routed_ffn`
     CPU half（missing）+ merge；不经 `spec_verify_place` 的 device admit/seat/upload 循环，也
     不调用 `spec_verify_device_prepare`、`pre_pin_qsa_verify`、`UploadServerRound`；因此快得多。
   - captured 路径额外在 host 侧串行化的步骤（仅 `finish != nullptr`）：
     `spec_verify_device_prepare`（`decode.cpp:3099`，含最终 `cudaStreamSynchronize` 等 Forward
     完成，见 `ffn.cpp:6008` 及 `NINFER_POOL_UPLOAD_TIMING` 计时）、`dflash_draft_handoff->ready
     .synchronize()`（L3148–3155）、`pre_pin_qsa_verify`（L3216–3230，10 层 host pin + mark
     dirty）、`ple->stage().begin(window, ..., defer_ready=false)`（L3233–3261，PLE verify
     window 在 host 准备/上传）、`UploadServerRound` start/stop（L3264–3283）。eager 也会在
     text.cpp verify 内打开 PLE window，但不需要 prepare/pre-pin/upload server；这些 host 步骤
     是 captured 路径的固定开销，需要用下方计时拆出占比。
2. **7K accept 下降不是「同一 body 的图重放噪声」**：短链 tree off captured 与 eager 的
   accepted 完全相同（98/330=29.7%），说明短 frontier 的 captured replay 数值一致；7K captured
   [2048,8191] 6.4% vs 同 full-KV+trim 的 eager 17.9–19.9%（`MAX_FRONTIER=2047`/`FORCE_EAGER`
   对照）。7K 与 eager 的 QSA 都走 direct（见 §2），PLE/verify ids 语义一致；差异最可能来自
   **MoE 数值路径不同**：captured device-placement 把所有 route 经 GPU seat upload 后做
   `MaskOnes` masked `routed_swiglu`（`MoeEpilogue::AddResidual`），eager split 路径把 host
   complement 交给 CPU half `split_host_routed_ffn`（`MaskZeros`）再 FP32 merge；精度/归约顺序
   不同，7K 的 greedy 轨迹被改变（短链可能 routes 全在 GPU 池/CPU half 为空，故 98/330 一致）。
   次可能：device admission/seat 在 7K 下漏/错放 route（`spec_verify_device_columns_covered`
   注释明确「no device drop check / round rollback yet」；`moe_pool_admit_kernel` 在
   `victim<0` 时 `continue` 丢 route）。本次已把 `graph_pool_admit_check` 接到 DFlash captured
   Finish 的完成后（仅 `NINFER_POOL_ADMIT_CHECK=1` 时），可用 `[pooladmit-check] mismatch`
   验证是否 admit 不一致；同时可比较输出文本/hash。
3. **次要问题（影响高阈值/旧实验，不是默认 2047 短/7K 主因）**：`graphs.cpp` 对每个 Finish
   profile 捕获前只调用一次 `prepare_representative(code_warm.min, batch)`，`code_warm` 是
   `forward_profiles.front()`（min=0,max=96），因此代表 ingress 的
   `execution_frontiers=0`、`proposal_extents=12`；`draft.cpp` 生成的 host metadata
   （`host_verify_positions=0..12`、`valid_columns=13`）在 capture 时被 QSA 用于决定
   `tier_window_direct`：capture 时 `pass_visible_host=13`、`visible_blocks=4`、
   `direct_decision.union_bound=4`，于是**所有 Finish profile 都记录 direct-capture 分支**
   （`qsa_layer.cpp:995–1065/1191`），而不是按桶/实际 frontier 的 demand 分支。默认
   `MAX_FRONTIER=2047`（或 8191 的 7K frontier）eager 本身也是 direct（7K visible_blocks
   ≈1786 ≤ window 32768/total_rows 16 = 2048），所以默认短/7K 的 QSA 分支匹配；但对
   `MAX_FRONTIER=32767/262143` 的 [8192,32767]/[32768,262143] 桶，eager 会用 demand 而 captured
   记录 direct（union_bound=4），再加上 capacity-wide 包络，round 9 的 64K captured 25.7 tok/s /
   5.9% accept 很可能包含此问题。**未在本轮修**：简单把代表 frontier 改为 `profile.max` 会让
   [2048,8191] 桶（profile max=8191，+width 后 visible_blocks≈2051>2048）错误地录成 demand，
   7K 实跑（7129→direct）反而不匹配；需要按 bucket 边界拆桶/单独验证 demand capture 的
   capture-safety 后才能改，故建议在修复前保持阈值 ≤8191（默认 2047）。
4. **不是 CUDA Graph launch 开销**：captured 慢是 graph 内 MoE device-placement/seat-upload
   body 与 captured-only host staging，不是 cudaGraphLaunch；`FORCE_EAGER` 臂可在同一 capture
   内存布局下用 eager body 对照验证。

## 2. 代码路径对比（当前工作树）

| 步骤 | eager Finish（`finish==nullptr`） | captured Finish（`finish!=nullptr`） |
|---|---|---|
| graph scope | `SpecVerifyGraphScope(false)`（`spec_verify_graph=false`） | `SpecVerifyGraphScope(true)`（`decode.cpp:3320` 附近） |
| host pre-stage | 无 `spec_verify_device_prepare`；`covers`/hybrid 判断后直接 eager | `spec_verify_device_prepare`（每轮 resync/ensure/admit_seed + stream sync）、`ready.synchronize()`、`pre_pin_qsa_verify`、PLE stage begin、`UploadServerRound` start/stop |
| target verify MoE | ffn `spec_verify_place=false`；generic split：`fetch_ids_only`(D2H+sync) + `ensure` + GPU masked + CPU half/merge | ffn `spec_verify_place=true`（`ffn.cpp:3476`）：admit→seat→expand→mask3→masked routed_swiglu；每层 `publish_mirror` + `moe_doorbell_wait_ready`（`ffn.cpp:2022–2060`）等 host seat-upload 服务 |
| expert pool | 16080 GPU slots + 14640 host complement；CPU half 可承接 missing | device seat 把 wanted 换入 GPU，changed host-complement 专家经 PCIe 上传；每轮重排 |
| PLE | text.cpp verify 内 D2H ids/valid + sync + `ple_->stage().begin` | decode.cpp PLE window（host drafts 构造 ids）+ `begin(defer_ready=false)`；graph 内 `target_verify` 用 preset，`finish_verify_after_graph` 收尾 |
| QSA | eager direct（7K visible_blocks 1786≤2048）或 demand（64K） | capture 时按 representative frontier=0 录 direct-capture（union_bound=4）；默认短/7K 同为 direct；高桶可能错录 |
| verify/accept 输入 | `speculative_prepare_verify_inputs` 的 device verify_ids 等；target accept 同 | 同一设备输入；PLE/host metadata 由 decode 构造；target accept 同 |

`[spec-verify] captured verify split layer: admit->seat->expand->mask3->masked routed_swiglu,
bank=0 tokens=13 top_k=8` 在 round 10 的 `v_hybrid2047`/`v_hybrid2047_tree_off` 日志出现，
eager 臂没有；`[host] static host-leg feasible: complement=14640 <= host_slots=31447
(total=30720 pool=16080)` 是本机 pool/complement 证据。

## 3. 本轮落地的诊断/AB 代码（未提交）

1. `src/models/common/text_arch/program/planning/graph_profiles.{h,cpp}`：
   `dflash2_finish_graph_replay_forced_eager()` 解析 `NINFER_DFLASH2_FINISH_GRAPH_FORCE_EAGER`
   （unset/空/0/false/off/no → off；truthy → on）。仅诊断：保留 captured family 与 T=1
   full-KV+trim 计划，但 decode 运行期强制 `finish=nullptr`（eager body），用于在**相同
   capture/显存布局**下对比 replay vs eager（尤其短 frontier 没有中间阈值可选）。
2. `src/models/common/text_arch/program/decode.cpp`：
   - 在 Finish 选择加入 `force_eager_replay` 分支：不调用 `spec_verify_device_prepare`，不
     install，`finish=nullptr`；首次打印
     `[spec-finish] hybrid diagnostic: NINFER_DFLASH2_FINISH_GRAPH_FORCE_EAGER keeps the captured
     family but runs DFlash2 Finish eagerly`。
   - 新增 `NINFER_DFLASH_CAPTURE_TIMING=1`：每轮打印
     `[spec-finish-t] round=<id> graph=<0|1> prepare=<ms> prepin=<ms> ple=<ms>
     upload_start=<ms> launch=<ms> wait=<ms> upload_stop=<ms>`；eager 臂的 prepare/prepin/ple/
     upload_start/upload_stop 为 0，`launch` 包含 eager 入队（含 PLE D2H sync 等），`wait` 为
     最终 stream 等待；captured 臂拆出 `spec_verify_device_prepare`（含等 Forward 完成）、
     QSA pre-pin、PLE stage、upload server start/stop、graph launch 与 device wait。
   - 在 captured Finish 等待/upload server stop 后，若 `NINFER_POOL_ADMIT_CHECK=1` 调用
     `execution::graph_pool_admit_check(device.stream)`（与 ordinary decode 已有钩子一致），
     输出 `[pooladmit-check] mismatch layer=... run=... dev_size=... sim_size=... bad=...` /
     `Checked=... failed=...`，用于验证 7K 是否 device admit 与 host 规则不一致/漏 route。
   - 默认行为不变：hybrid 仍默认 off、默认阈值 2047、T=1 eager；未改 `graphs.cpp`/`model_instance.cpp`/
     `program_impl.cpp` 的默认行为。
3. `tests/runtime/test_dflash2_finish_graph_hybrid.cpp`：`clear_finish_env` 清理 FORCE_EAGER；
   新增默认 off、falsy/truthy 解析断言，以及「FORCE_EAGER 单独不开启 hybrid」断言。
4. **未改（不在 task-80 写范围）**：`src/models/common/text_arch/execution/ffn.cpp` /
   `expert_stream.cpp` 的 device verify placement / seat-upload / CPU-half 路径。根因修复应落
   在这两个文件（见 §6 建议），当前只加诊断与默认保持 off。

## 4. GPU 验证步骤（lead 执行；每臂新进程、清空无关 NINFER_*）

统一启动参数同 round 9/10：`--max-context 262144 --max-concurrency 8 --prefill-chunk 4096
--kv-dtype rk4v4 --controller-mode auto --kv-capacity auto --kv-residency-slack-mib auto
--kv-evict auto --wddm-evictable-budget --preserve-thinking --max-pending-requests 16
--default-max-tokens 65536 --vision --spec dflash2 --draft-tokens 12`（或 d7）；prompt 集：
short 42→128、7K 7129→48、64K 64555→48（greedy），按需加 64,568→16。统一加
`NINFER_GRAPH_TRACE=1 NINFER_DFLASH_CAPTURE_TIMING=1 NINFER_SPEC_ROUND_TIMING=1
NINFER_POOL_UPLOAD_TIMING=1 NINFER_POOL_UPLOAD_TRACE=1 NINFER_PLE_TIMING=1`（性能臂不要加
`NINFER_POOL_ADMIT_CHECK`，它会每层 D2H+sync 放大耗时）。

### 4.1 A/B 臂（现有 env + 新 FORCE_EAGER）

| # | env | 语义/目的 |
|---|---|---|
| A | 无（hybrid default off）或 `NINFER_DFLASH2_FINISH_GRAPH_HYBRID=0` | round 9/10 默认：auto KV cap、EC12800、device index、eager Finish；基线 |
| B | `NINFER_DFLASH2_FINISH_GRAPH_HYBRID=1 NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER=1` | **full-KV+trim576、0/6 Finish profile、全 eager**：隔离 full-KV/trim 本身（短/7K/64K）。注意 `MAX_FRONTIER=0` 会使 `capture_requested=false` → 不请求 full-KV，与 A 相同；必须用正值 1 |
| C | `NINFER_DFLASH2_FINISH_GRAPH_HYBRID=1 NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER=2047` | full-KV+trim、3/6 profiles（[0,96]/[97,511]/[512,2047]）；短 captured，7K/64K eager |
| D | C + `NINFER_DFLASH2_FINISH_GRAPH_FORCE_EAGER=1` | 与 C 相同 capture/显存布局（3 profiles 仍捕获）但运行期强制 eager；C vs D 直接量化短链 captured replay vs eager body（同内存） |
| E | `HYBRID=1 MAX_FRONTIER=8191` | full-KV+trim、4/6 profiles，7K captured（[2048,8191]）；E vs C/D=7K captured 影响 |
| E2 | E + `FORCE_EAGER=1` | 同 E 显存布局、7K eager；E vs E2 最干净隔离 7K captured replay 影响 |
| F | `HYBRID=1 MAX_FRONTIER=262143`（或 32767） | 6/6（或 5/6）全桶捕获=round9 实验臂；64K captured 262K/32K 包络；仅作对照（预期慢/accept 低，含 §1.3 QSA 桶问题） |
| F2 | F + `FORCE_EAGER=1` | 同 F 显存布局、全 eager；64K 对照 |
| G | C + `NINFER_LOOP_GRAPH_EC_TRIM_MB=0` / `=1024` | trim A/B（EC 12800/11776），看 `[tier-plan]`/WDDM；默认 576 先保持 |

**最小根因组合**：A、B、C、D、E、E2（短链 C/D；7K E/E2；B 隔离 full-KV/trim）。
**第二次运行**：A/B/C/D/E/E2 + `NINFER_POOL_ADMIT_CHECK=1`（只挑一条短链 7K captured 与
eager 各一次，记录 `[pooladmit-check] mismatch`/`failed` 和输出文本/hash）；加 `NINFER_POOL_SEAT_LAYERS=1`
或 `=8` 的 bisect（诊断-only，输出可能不对，仅看耗时随层数是否近似线性下降，确认 seat/doorbell
成本；不要用于接受率结论）。

### 4.2 每臂记录/判读

启动/运行日志（按需 `Select-String`）：
- 启动：`[graph] hybrid: ...` / `[loop] graph: KV fully resident ... trim ...` /
  `[spec-finish] hybrid capture: enabled=1 max_frontier=... profiles=.../6` /
  `[graph] speculative family captured: backend=dflash2 ... profiles=...` /
  `[spec-verify] captured verify split layer: ...`（仅 captured 臂）/
  `[spec-finish] hybrid: frontier=... exceeds ...` /
  `[host] static host-leg feasible: complement=... pool=...`。
- 每轮：`[spec-finish-t] ... prepare/prepin/ple/upload_start/launch/wait/upload_stop` 与
  `[spec-round] ...`（cumulative stamps）；`[poolupload-prepare] call=... streams=... per-round
  ms=... (resync1 ... ensure ... resync2 ... seed ... sync ...)`；`[poolupload-t] layer_slot=...
  gen=... uploaded=... mvalues=...`（每层上传的专家数）；`[ple-open] ...`；
  `[pooladmit-check]`（仅 check 臂）；请求完成行的 `decode tok/s`、`dflash2 accepted X/Y (%)`、
  `prefill`、TTFT、cache、输出文本/hash。
- 判读：
  1. captured 臂 `[spec-finish-t] wait`（graph 内 GPU 时间）若比 eager `wait` 大 ~30–40ms/轮，且
     `prepare/prepin/ple/upload` 小 → 时间在 graph 内 device seat/upload/doorbell（与 §1 结论
     一致）；`[poolupload-t] uploaded` 每层达数十个专家 → 实锤 host-complement upload churn
     （~40 层 × 数十 × 768 KiB/轮）。
  2. 若 `prepare`/`ple` 占大头 → 先是 host pre-stage 串行化（`spec_verify_device_prepare` 的
     resync/ensure/admit_seed + sync、PLE staging），可在 decode.cpp/graphs.cpp 范畴优化；
     记录 `[poolupload-prepare]` 各段。
  3. `FORCE_EAGER` 臂（D/E2/F2）应与对应 eager 基线 A/B 的 time 接近（仅差 full-KV/trim 与
     capture memory 的少量影响）；若 D/E2 仍慢而同 B/A 快 → capture 显存布局/图内存本身
     影响 GPU，而非 replay body。
  4. 7K E vs E2：若 E accept 6.4% 复现而 E2 17.9–19.9%，且（captured 臂）短链 C accept
     98/330 与 D 相同，则接受率差异是 captured verify body 在 7K 的数值/轨迹问题
     （MoE all-GPU vs CPU-half 数值差异或 device admit/seat 漏 route）；用
     `[pooladmit-check]`/输出 hash 区分。若 admit mismatch 出现，优先修 ffn pool_admit/seat；
     若无 mismatch，优先比较 MoE 路径数值（CPU half/merge vs device seat masked AddResidual）。

## 5. 本轮验证状态

- `cl /Zs` 语法/类型检查（build-win 同 flags）：修改后的 `graph_profiles.cpp`、
  `decode.cpp`、`model_instance.cpp`（未改本轮但重建依赖）与
  `tests/runtime/test_dflash2_finish_graph_hybrid.cpp` 全部 exit 0（decode.cpp 仅既有 C4477
  warning）。
- `ninja -C build-win ninfer_dflash2_finish_graph_hybrid_test`：先因另一并行构建占用
  `ninfer_ops.lib`/`cmake_device_link.obj` 失败两次（LNK1104 / C1083 permission denied，不是源码
  错误）；并行 build 结束后重跑 exit 0，测试运行 **`dflash2 finish graph hybrid: ok`**（含
  新增 FORCE_EAGER env 断言）；另用独立 `cl` 编译 `graph_profiles.cpp` +
  `test_dflash2_finish_graph_hybrid.cpp` 并运行同样通过。
- `ninja -C build-win ninfer-serve` exit 0（并行 build 已按新源码重编 `decode.cpp`/
  `graph_profiles.cpp`/`model_instance.cpp` 并链接 `apps/ninfer-serve.exe`；再次 ninja 显示
  `no work to do`）。
- 未跑 GPU、未 commit。

## 6. 修复方向（超出 task-80 写范围，建议下轮/owner）

1. **首选：captured verify 不再走 device seat-upload 的 host-complement 换入路径**。在
   `ffn.cpp::split_moe_ffn`（`spec_verify_place` 分支）或 `expert_stream.cpp`：
   - 复用已有 capture-safe CPU-doorbell 路径（`CpuDoorbellRuntime::begin_graph` 的
     pack→signal ring→masked GPU→wait→merge，`o1_skip_armed` / graph-doorbell 分支）处理
     missing/host-complement experts，避免把 14640 host complement experts 每层经 PCIe 上传
     进 GPU seat；或
   - 为 T=1 verify 预计算/预上传 route union（每层 wanted 专家一次），使 seat 在整段 decode
     中 keep-resident，避免每层换座+重传；或
   - 若以上暂不可行，在 `graphs.cpp` 捕获阶段检测 routed pool 非 fully resident / host
     complement >0 时拒绝 DFlash2 Finish capture（opt-in hybrid 在 q4native 262K/C8 上自然
     退回 eager），不要默认开启 hybrid。
2. **次要：captured verify QSA host metadata/branch 按桶正确化**（`graphs.cpp` capture 时
   representative ingress frontier=0 问题）：需要拆桶/在 capture 前按 profile 设 ingress 并
   验证 demand 分支的 capture-safety；在解决前保持默认阈值 2047、避免 32767/262143 捕获。
3. **保底**：在上述修复并 GPU A/B 通过前，保持 `NINFER_DFLASH2_FINISH_GRAPH_HYBRID` 默认 off
   （当前默认），不把 7K/64K 桶纳入默认捕获；hybrid 仅作 opt-in 实验。
