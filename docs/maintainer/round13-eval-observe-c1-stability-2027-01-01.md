# Round 13（2027-01-01）：1-state 配置稳定性/C1 对比、Tree-16 EV observe 接线、默认保持最优

延续 round 12（v1.4.5-rtx4090：`ArenaCovered` 默认使 1-state 配置自动生效）。本轮无默认行为回退，
默认仍为：draft tokens 7、Tree-16 off、hybrid Finish capture off、prefill host staging on、
staging guard ArenaCovered；新增 Tree-16 EV 在线 observe（opt-in）与 EV 验证数据。

## 1. 1-state 配置 live 鲁棒性（v1.4.5，pid 96272/96288）

- 空闲自然缩到 lanes=1 后自动切换：`QSA staging guard=arena-covered arena=232 MiB cover=208 MiB
  covers=1 staging_keep_mib=0 effective_keep_mib=950 need_device=1388314624` →
  `runtime resize slots 16384->32768, window 32768->131072` →
  `QSA small-state growth ... free_before=1522.1 free_after=1319.4`。runtime
  `qsa_stream_slots=32768 / window=131072 / state_lanes=1`。
- 切到 1-state 后短 greedy 42/128：150.2 tok/s / 45.7%（首请求），再测 137.5 / 38.3%（85.7%
  prefix cache 命中）；冷长 66,670 tokens prefill 4.16k / TTFT 16.7s。
- **超长 prompt**：186,864 tokens（out 16）在 1-state 32768/131072 下 **prefill 4.06k tok/s /
  TTFT 47.8s**、decode 65.1、accepted 28.1%；`prefill host staging budget denied`=0、
  `[wddm-governor] enter`=0；请求后 free≈1014 MiB（> WDDM low 850）、pool≈13699；几何保持
  32768/131072、state_lanes=1。
- **1↔多 state 往返**：3 个并发短请求 → state lanes 涨到 4 → `[state-profile] QSA resize
  deferred: reason=settling state_lanes=3 band=construction(3..) target(slots=16384
  window=32768)` → `[qsa-stream] runtime resize: slots 32768 -> 16384, window 131072-131072 ->
  32768-32768` → `QSA restore construction (C4/C8 QSA16K) state_lanes=4 ... free_after=1846.6 MiB`；
  runtime 16384/32768、pool 12864、free 1842。
- 之后再次空闲：lanes 8/4→…→2→1，第二次自动切换成功（`guard=arena-covered arena=232 ...
  free_before=1554.6 free_after=1220.4`，runtime 32768/131072、state_lanes=1）。
- 结论：1-state 配置在长 prompt（186k token）与高并发（3 并发）往返下稳定，无 staging denied、
  无 WDDM 压力；free 安全（>850 low；请求后 transient ~1014）。

## 2. 完整 C1 recipe（`--max-concurrency 1`）对比：与运行时 1-state 等效，无需额外默认

手动 serve（clean env，`--max-concurrency 1`，其它参数同 console；自动 recipe
`q4native-262k-c1`）：

- recipe：`auto-safe ... -> near (EC=14900 qsa=auto state=1 chunk=4096)`；`[tier-plan]` fixed=4204、
  reserve=4926；`[host] static seats: 11040 experts`；`[qsa-stream] layers=10 n_blocks=131072
  n_slots=51678 ... index_total_mib=165.0`、host window 131072（pinned 2720 MiB backing=ram）；
  runtime `qsa_stream_slots=51678 / window=131072 / state_lanes=1 / pool≈14800 / free≈1388`；
  arena 192 MiB。
- 请求：短 A 129.5 tok/s / 45.7%；短 B 111.0 / 40.3%；冷长 59,538 prefill 4.16k / decode 121.7。
- 对比运行时 1-state（C8 + ArenaCovered）：guard_b arm 短 A 129.7 / 45.7%、短 B 108.1 / 40.3%、
  冷长 prefill 3.99k；live 短 137–150、长 prefill 4.16k。两者在噪声内等效（C1 多出的 51678
  slots/EC14900 未带来可测 decode 收益；prefill 4.16k 在同一水平）。
- 结论：保持 C8 console 默认 + 运行时 state-profile 自动切 1-state 几何；完整 C1 recipe 仍是
  `--max-concurrency 1` 启动选项（如需强制单请求场景可用），不需要改默认。

## 3. Tree-16 EV 在线 observe（task-86 dflash-tree，opt-in）

- 实现：`dflash2_tree16.h` 新增 host-only `Tree16EvFeedback`（16-lane pending；
  `begin_round()/note_tree_round(lane,T)/observe_round(lane,selector,accepted,round_ms)` 一次性消费
  pending T 并调 `Tree16EvSelector::observe(T, round_ms, accepted, is_tree=true)`）；
  `tree16_state.h` 声明 `tree16_ev_round_begin/tree16_ev_note_tree_round/tree16_ev_observe_round`；
  `draft.cpp` Finish tree 成功后对每行 `live` 记 note；`decode.cpp` Forward 前 begin，行循环后用
  既有 `accepted_i` 与 `seconds*1000`（本轮整轮 wall）调 observe —— **无新增 D2H copy / CUDA
  event / sync**；`NINFER_DF2_TREE16_PROBE=1` 追加 `[tree16] observe lane=.. T=.. ms=.. accepted=..
  cal=..`。EV default off、Tree default off 不变。
- 测试：`test_tree16_ev_width.cpp` 新增 `test_observe_feedback`（pending 路由/清空消费/T<2 拒绝/
  ms EWMA 首样本 36.0/tree_cal EWMA/合成序列使宽度 4→3）；g++ host 测试 OK，MSVC/nvcc/serve 构建
  与既有 tree16 测试全 PASS。
- GPU A/B（短 greedy 42/128 prompt A/B，d7/d12，clean env；EV=1 现在带在线 observe）：

| arm | prompt A decode / accept | prompt B decode / accept | EV hist / chain fallback |
|---|---|---|---|
| chain d7（CAL=0） | 127.5 / 45.7% (96/210) | 107.7 / 40.3% (93/231) | — |
| tree d7 满宽（CAL=1） | 107.2 / 39.3% (92/234) | 80.1 / 29.8% (85/285) | {8:71} |
| **EV d7（EV=1 + observe）** | **103.7 / 34.7%** (90/259) | **91.5 / 34.4%** (89/259) | {2:1,3:2,4:14,6:22,8:34} / 17 |
| chain d12 | 121.9 / 29.7% (98/330) | 90.9 / 20.7% (89/429) | — |
| tree d12 满宽 | 92.3 / 24.7% (93/377) | 86.0 / 22.1% (90/407) | {13:63} |
| **EV d12（EV=1 + observe）** | **102.3 / 22.5%** (92/408) | **97.9 / 22.3%** (92/413) | {3:1,4:38,6:6,8:21} / 21 |

- 对比 round 11（EV 无在线 observe，静态成本表）：ev_d12 101.6/23.1 & 88.2/19.0 →
  now 102.3/22.5 & **97.9/22.3**（short B decode +11%、accept +3.3pp）；ev_d7 111.0/39.2 &
  90.3/32.8 → now 103.7/34.7 & 91.5/34.4（A 降、B decode/accept 升）。observe 使 EV 更“犹豫”
  （更多 T=2/4 与 chain fallback），总体仍低于链（d12 A 102.3 vs 121.9、accept -7.2pp；d7 A
  103.7 vs 127.5、accept -11pp）→ **Tree-16 默认保持 OFF；EV/SINK opt-in 不变**；observe 代码保留
  在 opt-in EV 路径中。
- verify 矩形宽度裁剪：**本轮未实现（硬阻塞）**。GDN 35B 有 30 个 GDN 层，
  `tree16_gdn_verify` 要求 `records->spec.width == tree.columns`，`GdnReplayRecordSpec.width` 由
  `core/gdn_replay_records.*` 固定为 round width（k+1），`tree16_gdn_commit_path` 按 spec.width
  校验 licensed_count 并读 record planes；此外 `round_buffers.cpp` 固定 `[columns,batch]` 等、
  QSA `qsa_tree16_*`/`QsaStreamTreeCommitArgs.columns=width` 契约、batch>1 各行 EV T 可不同。
  估算：k=12 width=13、EV T=8 → 列数减 38%，若 verify≈65% round、width-wide≈75–85% verify，
  约省 ~20% round（d12 101.6→~120–125、d7 111→~130+ 为上限）。建议后续单独任务（batch=1
  先行）覆盖 gdn records/round_buffers/target_verification/qsa 契约；本轮无 TRIM 臂。

## 4. 文件/测试/发布

- 本轮源码：`src/ops/dflash2/dflash2_tree16.h`、`src/models/common/text_arch/execution/tree16_state.h`、
  `src/models/common/text_arch/execution/draft.cpp`、`src/models/common/text_arch/program/decode.cpp`、
  `tests/ops/dflash2/test_tree16_ev_width.cpp`、`docs/maintainer/tree16-ev-observe-round13.md`、
  本文件。
- 测试：`tree16_ev_width`（含 observe feedback）、`tree16_state`（1,078,454）、`tree16_verify_frame`、
  `tree16_plan`、`tree16_tail_sink`、`tree16_round_cache`（65）、`qsa_tree16`、
  `dflash2_finish_graph_hybrid`、`prefill_staging_policy`、`verify_host_leg_switch` 全 PASS。
- 默认不变（d7、Tree-16 off、hybrid off、staging on、guard ArenaCovered、wide on、auto；
  free band/WDDM/19000MiB 标准不变）。
- 发布：commit 见 `manifest.json` task222 与 GitHub release **v1.4.6-rtx4090**。

## 5. 残余

- Tree-16 verify 矩形裁剪需跨 GDN/round_buffers/QSA/target_verification 的单开任务；EV 在线
  observe 已接但收益有限（Tree 默认 OFF）。
- captured Finish 在本 host-complement 模型上仍无图内快路径（host-leg 负结果，见 round 12）；
  保持默认 off + 门禁。
- 1-state 下 cover 208 MiB 为经验值；WDDM/长 prompt 观察正常（186k prompt、3 并发往返）。

## 6. Live 验证（v1.4.6-rtx4090，2027-01-01 12:25）

- 发布后 live 重启 v1.4.6（engine pid 74004，`--draft-tokens 7`，默认 Tree-16/hybrid off、
  guard=ArenaCovered）；启动时短 greedy 42/128 为 125.1 / 123.6 tok/s、45.7%、denied=0。
- 空闲约 7 分钟后 state lanes 8→1，自动切 1-state 再次生效：
  `QSA staging guard=arena-covered arena=232 MiB cover=208 MiB covers=1 staging_keep_mib=0
  effective_keep_mib=950 need_device=1388314624` →
  `runtime resize: slots 16384 -> 32768, window 32768 -> 131072` →
  `QSA small-state growth ... free_before=1651.5 MiB free_after=1239.6 MiB`；runtime
  `qsa_stream_slots=32768 / qsa_stream_window_blocks=131072 / state_image_active_base_slots=1`。
- 切 1-state 后短 greedy 42/128：**162.1 tok/s / 45.7%**（首请求），第二次（85.7% prefix cache
  命中）129.0 tok/s / 36.8%；denied=0、wddm enter=0；free≈1247 MiB、pool≈13782。
- **最终收尾复核（13:18）**：发布与资产校验通过——GitHub release v1.4.6-rtx4090 非草稿，资产
  `manifest.json`（sha256 2734647b…）与 `SHA256SUMS.txt`（sha256 aa53bf6c…）digest 与本地
  一致；release 目录 4 个 exe 哈希与 manifest `program_sha256` 一致，SHA256SUMS 140/140 通过；
  console 脚本与仓库一致且默认 draft 7。live engine pid 74004（仅此一个 ninfer-serve 进程，
  无 11439 监听）健康 `ok`、1-state（slots 32768 / window 131072 / lanes 1）、free≈1225 MiB、
  WDDM 未激活；空闲近 1 小时后短 greedy 仍为 126.8 / 129.8 tok/s（prefix cache 命中 85.7%）、
  36.8%，denied=0、wddm enter=0。perf-regress HEAD 76018fcc6 干净并与 origin/master 一致；
  本地 master 指向 76018fcc6；main worktree（sm75-2080ti）未被本轮改动。
