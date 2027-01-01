# Round 12（2027-01-01）：1-state 配置未切换的原因、最快默认（ArenaCovered）、captured Finish host-leg 负结果

用户：继续推进完成；默认按最优速度设置；只有一个 state 时为何没切换到 1 个 state 的配置逻辑，解码应该约 130。

## 1. 为什么「只有一个 state」时没有切到 1-state 配置

- 默认 C8 启动时 `state_image_active_base_slots=8`，空闲缩容（`state-slot-major` active shrink）需要
  idle≥20s 且距上次变化≥60s，约 60s/步，**8→1 要 ~6–7 分钟**；中途看到 8→…→4 只是还在缩。
  缩容本身不改 QSA geometry。
- lanes 降到 ≤2 后 state-profile 目标计算本身是正确的：small band → `qsa_state_profile_target_for`
  → `band_slots=2`、`effective_blocks=2×65536=131072`、window=131072、slots=32768
  （C1/C2-equivalent）。
- **没切过去的直接原因**：round 10/11 为保护 prefill host staging arena 加入的 staging-keep 守卫。
  `state_profile_qsa_prefill_keep_mib()` = reserve 978 + 实际授予 arena（232 或 216）+ margin 320
  = **1530/1514 MiB**；device reserve = max(wddm_low+100=950, keep)=keep；
  `need_device = delta(340) + old_layer(34) + keep = 1904/1888 MiB`。live 空闲 free 只有
  1373–1600 MiB（EC pool 已被 state<->EC credit/headroom 涨到 13590–13632）→ 必然
  `[state-profile] QSA preflight refused: free=... need_device=1996488704 need_host=3212836864
  staging_keep_mib=1530 state_lanes=1 target(slots=32768 window=131072) backoff=5000 ms refusals=1`
  → 5→10→20→40→60s 退避，几何保持 16384/32768，**1-state target 永不应用**。
  live 现场（v1.4.4，`.temp/perf/live_round12_lanes1_console.log`）：lanes=1、slots 16384/window
  32768、pool 13590、free 1584–1668，refused 行即上述。
- 对照：如果启动时就只给 1 个 state（`NINFER_STATE_IMAGE_DEVICE_SLOTS=1`），free 高（~2400）→
  state-profile growth 自动放行（s1_auto 臂：slots 4096→32768、window→131072）。
- round 10/11 已经把 staging arena 从 200 → 232 MiB（+32 slack）、保留旧 arena、denied 3s 重试、
  不再永久 sticky；live staging worst per-layer need 208 ≤ arena 232/216，因此 arena 已授予后
  **不会重建/重新查 free**（live denied=0）。旧的全量 keep 守卫已过度保护。

## 2. 1-state 配置 vs construction 几何：短 decode 无差异，长 prefill 更好

手动 serve（d7、tree off、hybrid off、clean env；短 greedy 42/128 prompt A/B、冷长 59,538/8）：

| arm | 状态/几何 | short A decode/accept | short B decode/accept | long cold prefill / decode |
|---|---|---|---|---|
| fresh_default（lanes 8→7） | 16384/32768 | 126.1 / 45.7% | 105.5 / 40.3% | 3.85k / 119.3 |
| s1_geom16k（state=1，固定） | 16384/32768 | 124.8 / 45.7% | 84.8 / 40.3% | 3.56k / 110.5 |
| s1_geom32k（state=1，固定） | 32768/131072 | 124.6 / 45.7% | 106.0 / 40.3% | 3.84k / 85.9* |
| s1_auto（state=1，自动 growth） | 4096→32768/131072 | 127.2 / 45.7% | 107.7 / 40.3% | 3.90k / 118.0 |

\* long_cold 只有 8 个输出 token，decode 噪声大；short decode 约 **125–127 tok/s**（三种几何
无差异），长 prefill 在 32768/131072 几何下 **3.84–3.90k**，比 16384/32768 的 3.56k 高 ~8–10%
（128K-block pinned window 覆盖更长前缀）。live 暖机后 short greedy 128 实测 130.7–153.9
（GPU/主机状态波动 ±15–20%），即「约 130」水平。

## 3. Guard A/B（新 binary；live-like 低 free 场景）与默认选择

场景：`STATE_IMAGE_DEVICE_SLOTS=1 + QSA_STREAM_SLOTS=16384 + EXPERT_CACHE_MB=13700`
（pool≈13623、start free≈1570；short 128、冷长 59,538/8）：

| arm | guard 日志 | growth / 结果 | short A / B | long prefill / decode | denied |
|---|---|---|---|---|---|
| s1_live_full（默认 Full） | `guard=full arena=216 cover=208 covers=1 keep=1514 eff=1514 need=1979711488(1888)` | preflight refused free 1543/1493，几何保持 16384/32768 | 130.7/45.7%、106.6/40.3% | 4.00k / 116.9 | 0 |
| s1_live_guard_b（ArenaCovered） | `guard=arena-covered arena=216 cover=208 covers=1 keep=0 eff=950 need=1388314624(1324)` | **growth 放行**（free_before 1568.2→after 1229.2）：slots 16384→32768、window→131072、`[qsa-stream] runtime resize`、floor 0→1400 | 129.7/45.7%、108.1/40.3% | **3.99k** / 127.8 | 0 |
| s1_live_guard_a（Off） | `guard=off covers=1 keep=0 eff=950 need=1324` | growth 放行（free 1542.7→1202.9） | 128.8/45.7%、107.8/40.3% | 4.02k / 121.4 | 0 |
| s1_guard_b_arena200（b + slack 0） | `covers=0`（arena 184/200<208）→ keep=1482；`preflight refused free=1660.8 need=1946157056(1856) backoff=20000 refusals=3` | 仍 defer（安全边界） | — | — | 0 |

结论：**默认 `kDefaultStateProfileStagingGuard = ArenaCovered`**（round 12 起；`NINFER_STATE_PROFILE_QSA_STAGING_GUARD`
可覆盖：1/on/full=Full、0/off=Off、granted/arena/b/2=ArenaCovered）。arena 已授予且覆盖 worst
need（默认 cover 208 MiB，`NINFER_STATE_PROFILE_QSA_STAGING_ARENA_COVER_MIB`）时不再以 staging 为由
defer，1-state 配置（32768 slots / 131072 window）会在 lanes≤2 自动切换；arena 未覆盖/未授予/
sticky refused 时仍按 full keep 保护（边界臂验证仍 defer）。放宽后 prefill/短 decode 与 Full
持平（3.99k vs 4.00k；129.7 vs 130.7，噪声内），无 WDDM enter、denied=0。

## 4. 「默认按最优速度设置」最终默认

- `--draft-tokens 7`（console 自动补；64k/257k 接受率与 decode 均优于 d12）
- Tree-16 默认 **OFF**（显式 `NINFER_DF2_TREE16_CAL=1` 可开；EV/SINK opt-in）
- hybrid Finish capture 默认 **OFF**（T=1 eager + device QSA index；opt-in `NINFER_DFLASH2_FINISH_GRAPH_HYBRID=1`，
  阈值默认 2047，且见 §5 的 host-complement 自动门禁）
- state-profile QSA staging guard 默认 **ArenaCovered**（1-state 配置生效；见 §3）
- prefill host staging 默认 on（232/216 MiB arena + 32 slack/重试/保留旧 arena）
- wide BF16TC/NG4/FUSE_RED 默认 on（wide off 无收益）；controller auto；free band [1200,1300]、
  WDDM [850,1100]、19000 MiB host arena 标准不变。

## 5. captured Finish 修复尝试：mapped host-alias wide verify 更慢（task-85 wddm-pin+lead A/B）

- 新增 opt-in `NINFER_VERIFY_HOST_LEG`（默认 off）：wide verify（verification pass）复用永久
  host-leg 分区——pool core 在 VRAM、host-complement 专家由 kernel 经 mapped pinned host alias
  UVA 直接读取（`ExpertMatrixDeviceView.host_codes/host_offsets/host_flags`），不再走 device seat
  换座 + PCIe 上传 + doorbell；`ffn.cpp` 在 `static_partition` 下跳过 ensure()（capture 内无
  D2H/sync）；首次打印 `[verify-host-leg] wide verify uses the permanent host-leg partition`。
- 兜底门禁（graphs.cpp）：T=1、未开 `NINFER_VERIFY_HOST_LEG`、routed stream host complement>0 时
  **拒捕 DFlash2 Finish**（日志 `[spec-finish] host-complement gate: T=1 captured Finish disabled
  (host complement=... experts; set NINFER_VERIFY_HOST_LEG=1 ... or
  NINFER_DFLASH2_FINISH_GRAPH_ALLOW_HOST_COMPLEMENT=1 to override)` +
  `[graph] speculative family NOT captured ... host-complement gate`）；完全驻留池/T≥2/旧默认不受影响。
- GPU A/B（d12，诊断 env，clean env；short 42/128、7K 7129/48、64K 64555/48）：

| arm | short decode/accept | 7K decode/accept | 64K decode/accept | 说明 |
|---|---|---|---|---|
| A eager | 122.1 / 29.7% | 77.5 / 17.9% | 59.1 / 12.7% | launch 27–33ms |
| A2 eager + `VERIFY_HOST_LEG=1` | **46.4 / 29.7%** | **47.9 / 17.9%** | **25.1 / 12.7%** | launch 55–82ms；host-alias 读比 CPU-half 慢 2.6× |
| B gate（HYBRID=1, MAX=2047，不开 VHL） | 119.0 / 29.7% | 63.3 / 15.2% | 56.8 / 12.7% | 门禁触发：0 profiles、eager；full-KV+trim 略降 |
| C captured + VHL（HYBRID=1, MAX=2047, VHL=1） | 45.2 / 27.4% | 45.6 / 19.9% | 23.4 / 12.7% | graph=1 wait 42–43ms；仍慢 |
| D 7K captured + VHL（MAX=8191, VHL=1） | 45.3 / 27.4% | 48.1 / 19.9% | 23.4 / 12.7% | 7K captured 比旧 device-seat 17.8 快，但仍 < eager 77.5 |

- 结论：mapped pinned host alias 在 wide verify 的 GPU kernel 里逐专家跨 PCIe 读比 eager 的
  CPU-half 慢得多（short 46 vs 122；64K 25 vs 59），captured Finish 在本 host-complement 模型上
  仍无法超过 eager。**hybrid 默认保持 off；`NINFER_VERIFY_HOST_LEG` 默认 off（仅诊断/实验，
  不是收益项）；host-complement 自动门禁保留（防 hybrid opt-in 落到慢路径）**。真正的图内快路径
  需要把 host-complement 验证搬到 graph-safe 的多段 launch/CPU-half 或全驻留池（后续/或仅完全
  驻留场景启用）。新测试 `test_verify_host_leg_switch`（默认 off/falsy/truthy）PASS。

## 6. 文件/测试/发布

- task-84：`src/models/common/text_arch/execution/prefill_staging_policy.h`（StateProfileStagingGuard、
  默认 **ArenaCovered**、parse、arena covers/keep_applies）、`src/runtime/engine/engine_core.h`
  （keep 按 guard、guard 日志、退避/floor 跟随）、`tests/runtime/test_prefill_staging_policy.cpp`、
  `docs/maintainer/one-state-config-round12.md`；`NINFER_STATE_PROFILE_QSA_STAGING_GUARD` /
  `_STAGING_ARENA_COVER_MIB` env。
- task-85：`src/models/common/text_arch/execution/expert_stream.{h,cpp}`（`NINFER_VERIFY_HOST_LEG`）、
  `src/models/common/text_arch/execution/ffn.cpp`（static_partition/verify-host-leg）、
  `src/models/common/text_arch/program/graphs.cpp`（host-complement gate / ALLOW override）、
  `tests/runtime/test_verify_host_leg_switch.cpp`、`tests/cmake/RuntimeTests.cmake`、
  `docs/maintainer/captured-finish-fix-round12.md`。
- 测试：`prefill_staging_policy`（含 guard parse/cover/keep_applies/need 1324 用例）ALL PASS、
  `verify_host_leg_switch` PASS、`dflash2_finish_graph_hybrid` PASS、`tree16_ev_width` / tree16 /
  linear_topk_logz 等沿用 round 11 结果。
- 默认提交/发布：见 `manifest.json` task221、GitHub release **v1.4.5-rtx4090**。

## 7. 残余

- 完整 C1/C2 recipe（EC14900、state_image_slots 1、max_concurrency 1/2、keep_tail、lane_quantum
  等）属于启动/并发选择，运行时 state-profile 只切 QSA geometry；要完整 C1/C2 需以
  `--max-concurrency 1/2` 重启（本轮未改）。
- ArenaCovered 放宽后 free_after≈1200–1230；若更长时 prefill workspace 把 free 压到接近 WDDM
  low 850，可能触发 WDDM 轻压（本轮 0 次 enter，后续可观察）。cover 208 为当前 live 经验值。
- captured Finish 图内快路径（CPU-half/分段 graph-safe 或全驻留池门禁）仍待后续；当前用自动门禁
  保证不会误开慢路径。
- Tree-16 仍低于链（EV 已 opt-in）；`NINFER_VERIFY_HOST_LEG` 仅诊断用途。

## 8. Live 验证（v1.4.5-rtx4090，2027-01-01 11:47）

- 重启 live（console 94096 / engine **96272**，`--draft-tokens 7`，默认 Tree-16 off、hybrid off、
  guard=ArenaCovered；启动 state lanes=8、geometry 16384/32768）。空闲约 7 分钟后 state lanes
  8→…→1；`[state-profile] QSA staging guard=arena-covered arena=232 MiB cover=208 MiB covers=1
  staging_keep_mib=0 effective_keep_mib=950 need_device=1388314624` →
  `[qsa-stream] runtime resize: slots 16384 -> 32768, window 32768-32768 -> 131072-131072` →
  `QSA small-state growth ... free_before=1522.1 MiB free_after=1319.4 MiB`：
  **1-state 配置自动生效**（runtime `qsa_stream_slots=32768, qsa_stream_window_blocks=131072,
  state_image_active_base_slots=1`）。
- 随后实测：短 greedy 42/128 **150.2 tok/s / 45.7%**（首请求），第二次（85.7% prefix cache 命中）
  137.5 tok/s / 38.3%；冷长 66,670 tokens **prefill 4.16k tok/s / TTFT 16.7s**、decode 118.0；
  `prefill host staging arena on: 232 MiB`、denied=0、wddm enter=0；free≈1413 MiB、pool≈13521。
- 对比：默认 8-state 构造几何下 live 启动时短 greedy 为 112.6–131 tok/s、冷长 prefill 3.68–3.89k；
  1-state 配置生效后短 decode 回到 137–150 区间、长 prefill 4.16k。
