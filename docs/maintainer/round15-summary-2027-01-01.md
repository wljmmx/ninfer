# Round 15（2027-01-01）：trim 残余收尾 — EV observe 首样本偏置修复、OBSERVE 开关、确定性数值对照、WDDM 低点根因核实

承接 round 14 残余。默认不变：Tree-16/EV/TRIM/SINK off、kTree16CalAutoDefaultOn=false、draft
tokens k7、1-state guard ArenaCovered、wide on、controller auto；free band/WDDM/19000MiB 标准不变。
新增 **`NINFER_DF2_TREE16_EV_OBSERVE` 默认 on**（`0/false/off/no` 关闭 observe，仅静态成本选 T →
给定 plan 确定性；用于数值门禁/复现性；默认行为仍是 observe on，仅修首样本偏置）。

## 1. 代码改动（dflash-tree，task-90）

- `dflash2_tree16.h`：
  - `df2_tree16_ev_observe_value_enabled()` / `df2_tree16_ev_observe_enabled()`（env 默认 on）。
  - `Tree16EvSelector` 新增 `warm[kCtxBuckets][kMaxN+1]`：每个 (bucket,T) 的**第一条** ms 样本只
    标记 warm-up、不进 `ms[T]`/不计 obs（accept/miss EWMA 照旧先更新）；第二条样本才锚定
    `ms[T]=round_ms` 并 obs=1；之后走原 EWMA（alpha obs<4 ? 0.35 : 0.12）、1.6× 尖峰过滤、
    ms[T-1]+12 跳变过滤、未观测宽度 re-anchor、0.12ms floor。选宽策略（palette/max_width=8/
    hysteresis/cal prior/GDN penalty）未改。
  - `Tree16EvFeedback::observe_round(..., bool observe_enabled=true)`：false 时仍消费/清空 pending
    但不调 `selector.observe()`、返回 false（ms/accept EWMA/last_T_ 全不变）。
- `draft.cpp`：`tree16_ev_observe_round` 读取 OBSERVE 开关；PROBE `[tree16] observe` 行追加
  `msT=.. n=..`（warm-up 可见：ms 大但 msT 保持先验、n=0）；OBSERVE off 且有 pending 时打印
  `skipped=1`。
- `pack_drafter.cu`：`read_tree16_plan` 持久 **pinned host staging**（`cudaHostAlloc` +
  placement-new，析构 `cudaFreeHost`；失败回退 pageable），5 路 D2H 仍**一次 sync**；EV off 时不读
  plan（仅 PROBE 诊断读一次）。每行 Forward 一次 sync 保留（EV choose_tree16_T 是 host 决策，
  frame 的 max_columns/node_limit 必须在 select 后由 host 给出，不能读旧 plan；彻底去除需设备侧
  EV 决策/Forward 批量化重排，列后续）。
- `test_tree16_ev_width.cpp`：新增 OBSERVE env 全表、warm-up/锚点/EWMA/尖峰、feedback 首轮
  warm-up+第二轮锚定、OBSERVE=0 8 轮 pending 消费但 selector 不变/重复 choose 恒 T=4/两 fresh
  selector 状态一致、冷启动 T=8 148→37→39(→100 被 1.6× 拒)、T=4 32→29、bucket1 独立 warm-up。
- `test_tree16_trim.cpp`、`tree16_state.h`、`decode.cpp`、`pack_drafter.h` 未改（trim 回归）。

## 2. 构建 / 测试

- 构建（`H:\repo-current`，MSVC sm_89，14:23:08–14:23:16）：`ninfer-serve`/`ninfer`/
  `ninfer-perplexity`/`ninfer_bench` + 测试 exit 0。
- Host 测试 PASS：`ninfer_tree16_ev_width_test`（含新 OBSERVE/warm-up 断言）、`tree16_trim`、
  `tree16_state`（1,078,454）、`tree16_verify_frame`、`tree16_plan`、`tree16_tail_sink`、
  `tree16_round_cache`（65）、`qsa_tree16`、`dflash2_finish_graph_hybrid`、
  `prefill_staging_policy`；此前 `gdn_replay_records`/`gdn_replay_fold`(GPU) PASS 未受本轮影响。

## 3. GPU A/B（短 greedy 42/128，clean env，fresh serve，`perf_round15_trim.py`）

| arm | prompt A decode / accept | prompt B decode / accept | EV 分布 / chain fallback | trim 列 / commit cols |
|---|---|---|---|---|
| chain_d7 | 124.8 / 45.7% (96/210) | 103.4 / 40.3% (93/231) | - | - |
| ev_d7 (observe on 修复后) | 109.0 / 39.7% (93/234) | 86.0 / 33.2% (87/262) | {3:1,4:24,6:18,8:26}, ch23 | 8 only |
| **evtrim_d7** | **107.3 / 34.8% (89/256)** | **86.5 / 29.0% (83/286)** | {3:1,4:42,6:5,8:26}, ch18 | 4:33,6:2,8:39 |
| evobs0_d7 | 107.9 / 39.2% (93/237) | 89.4 / 32.8% (87/265) | {3:6,4:23,6:27,8:13}, ch23 | 8 only |
| evtrimobs0_d7 | 103.0 / 35.0% (90/257) | 91.3 / 30.4% (86/283) | {2:1,3:4,4:34,6:27,8:10}, ch25 | 3:1,4:24,6:20,8:31 |
| chain_d12 | 120.6 / 29.7% (98/330) | 90.2 / 20.7% (89/429) | - | - |
| ev_d12 | 99.3 / 22.5% (92/408) | 94.5 / 22.3% (92/413) | {3:1,4:37,6:5,8:23}, ch21 | 13 only |
| **evtrim_d12** | **110.5 / 21.8% (90/413)** | **113.2 / 22.5% (92/409)** | {3:1,4:48,6:5,8:11}, ch25 | 4:33,6:2,8:5,13:25 |
| evobs0_d12 | 101.7 / 23.1% (92/399) | 89.7 / 19.0% (88/462) | {3:2,4:29,6:25,8:12}, ch19 | 13 only |
| evtrimobs0_d12 | 105.8 / 21.1% (90/426) | 104.7 / 20.1% (89/442) | {3:4,4:30,6:25,8:10}, ch19 | 3:1,4:26,6:19,8:4,13:19 |

- **observe 修复验证**：evtrim_d7 日志首条 `[tree16] observe lane=0 T=8 ms=51.64 accepted=6
  cal=0.859 msT=34.00 n=0`（首样本被 warm-up 忽略，msT 仍先验 34）；随后 `T=8 ms=33.43 msT=33.43
  n=1` 锚定、`T=4 ms=24.69 msT=24.69 n=1`、`T=4 ms=26.02 msT=25.15 n=2`…；对比 round14 首个 T=8
  122–148ms 直接抬高 ms[8]。`evobs0_*` 臂 `[tree16] observe` 全部打印 `skipped=1`（obs=0，
  skipped=46/51/49/50），selector 静态。
- round 时长（`[tree16] observe` 中位数）：evtrim_d7 T=4(W=4) 29.0ms vs ev_d7 T=4(W=8) 31.1ms；
  T=8 35.9 vs 37.6；evtrim_d12 T=4(W=4) **22.9ms** vs ev_d12 T=4(W=13) 30.6ms（−25%）；T=8(W=8)
  34.4 vs 36.0。trim d12 的 round 节省在 observe 修复后仍成立（T=4 −25%）。
- A/B 结论：d12 ev 99.3/94.5 → **evtrim 110.5/113.2（+11%/+20%）**，accept 21.8/22.5% 与
  ev 22.5/22.3% 基本持平；d7 ev 109.0/86.0 vs evtrim 107.3/86.5（持平；observe 修复后不再出现
  round14 的 B 下降），仍低于 chain（d7 A 124.8、d12 A 120.6）→ **Tree-16/EV/TRIM 默认仍 off**。
  静态 EV（observe=0）下 trim d12 105.8/104.7 vs ev 101.7/89.7（+4%/+17%）。

## 4. 数值/确定性校验（`perf_round15_verify.py`，serve 路径）

- **OBSERVE=0 时同臂可复现**：evstat_d7/evtrimstat_d7/evstat_d12/evtrimstat_d12 的重复请求
  a1==a2（9387810a/0fef9166/2bde45d4/bd263463），chain_d7/d12 同样确定（7fa9691d/2bde45d4）。
  证明 observe 是 round14 跨运行输出差异的来源之一；`NINFER_DF2_TREE16_EV_OBSERVE=0` 可用作
  确定性/数值门禁开关。
- **trim vs untrim 数值差异仍在**（OBSERVE=0，T 策略静态相同）：evstat_d7 a1 9387810a vs
  evtrimstat_d7 a1 0fef9166；evstat_d12 a1 2bde45d4 vs evtrimstat_d12 bd263463；b1/并发也
  不同；而 math（297bcb20）与 9,963-token 长 prompt（d7 69bc5d7e / d12 fcfea516）两侧一致
  （长 prompt 走 chain/非 tree 路径）。说明矩形宽度 W 变化会触发宽度依赖的线性/GEMM 分派与
  舍入差异（不是状态/commit 错误：重复请求逐位可复现、无错误、accept 未坍塌）。
- 默认 chain 路径与 round14 构建逐位一致：chain_d7 a1 7fa9691d/b1 f50a94cd、chain_d12 a1
  2bde45d4/b1 cfa5d5d4 与 round14 verify 结果相同。
- **24-id/PPL 金标门禁（CLI）受阻**：`build-win\apps\ninfer.exe`（及 `ninfer-perplexity.exe`）
  对 35B q4native artifact（canonical `R:\model\qwen4_35b_a3b_q4native\...` 与 abliterated
  `qwen4_35b_a3b_abliterated_q4native`）在加载后 `[ple] window` 即 0xC0000005 崩溃（exit
  -1073741819），无任何 generated ids/overall 输出；已试 fp8/rk4v4 KV、--no-cuda-graph、
  NINFER_EXPERT_PROFILE、NINFER_PREFILL_HOST_STAGE=1 均复现；27B artifact CLI 正常（有 ids）。
  该崩溃在 no-spec CLI 路径，本轮未改该路径（round15 仅改 tree EV observe/pack_drafter plan
  读取；round14 亦仅 tree/draft/text sink），serve 路径同 artifact 正常且 chain 输出逐位一致。
  因此 canonical 24-id/PPL 默认金标本轮无法刷新；trim 的数值校验以 OBSERVE=0 的 serve 确定性
  对照为准。建议单开任务定位 35B CLI 崩溃（可能为既有问题：weights 19.5GiB 全驻留 VRAM +
  PLE/prefill 路径，或 PLE window 后的首次 forward）。

## 5. WDDM 低点根因核实（wddm-pin，task-91）

- 结论：**不改码，保持现状由 WDDM governor 安全处理**（band [1200,1300]、low=850/high=1100、
  staging reserve=978、KV SSD 余量、QSA host-tier 策略均不动；shrink 计算/idle 生效正确）。
- 根因：709–840 MiB 是**稳态基线余量偏低**，不是 tree scratch/长 prefill staging/pivot 的瞬时
  分配：
  - StateImage slot-major pool 1152 MiB（16×75,497,472B）比 tier-plan fixed state=571.4 MiB
    （8 张计价）多约 **581 MiB**（loop T=2 `+8 image slots` pass 的计价差，待 planner/loop owner
    确认是否由 state↔EC 动态额度覆盖）；
  - DFlash2 pack drafter 首次加载 ≈519 MiB（blob 386.6 + tmp 121.2 + rings ~10）；
  - tree16 scratch 已 grant 70 MiB 并计入 fixed workspace，运行时懒分配 d7≈52.8 / d12≈53.2 MiB；
  - prefill host staging arena 一次性 232 MiB；日志 `162.4 MiB/layer, 283 host experts/layer` 是
    每 40 次调用累计的**拷贝流量**，不是占用。
  - 合计 ≈1956 MiB + 0.25–0.43GiB 其他余量 → 正好 708.9–840.2；无 tree 的历史 eager 臂同样
    出现 727–838 MiB 低点（round10 eager 801/816、round11 794、verify3 838）。
- 时间线纠正：ev_d7 708.9 在冷 9,963-token prefill 期间（长 prefill 3.1s 足够 3×200ms 采样）；
  `[pivot] uploads=2903 (2177.2MB)` 在 enter **之后**（向已分配 EC pool 重新 materialise，不新增
  显存）；ev_d12 840.2 不在长 prompt 而在 req#4 短 prompt Tree-16 EV d12 decode 尾段；
  evtrim_d7/d12 未触发是 **LMCache 9957/9963 命中混淆**（无冷 prefill、`free_after` 高 60–124MiB），
  不能据此说 trim 消除压力。长 prompt 已回退 chain（无 `[tree16] rows=`；QSA dense subset 需
  base+live≤4×selection_blocks=2048，9963 远超）。
- 后续建议：低风险先加 `[mem-trace]` 诊断（engine-ready/warmup 后/首次 drafter/tree/arena 分配
  后/每请求边界打印 cudaMemGetInfo，闭合 0.25–0.43GiB 与基线差）；冷缓存重跑 evtrim 对照
  （确认 req#6 cache 0%、出现 `[stage]`、记录 QSA free_after）；非低风险方向为 StateImage 第二
  pass ~581MiB 按需映射/让 tier-plan 如实计入，或 1-state/EC 配置权衡（round13 186k prompt
  无 enter、free≈1014）。稳态 free 0.7–0.9GiB 低于 high=1100 可能反复 enter/release（每次
  失效 retained cache、idle repivot ≈0.4s、QSA slots 临时 16384→8192）。

详见 docs/maintainer/round15-wddm-long-prefill-tree-round15.md。

## 6. 残余（更新）

- trim 仍仅 batch==1（batch>1 混合 T 需紧凑矩形/行 stride 与 vocab 级 logits 缓冲，未做；设计
  上 round buffers width-stride 行与 kernel dense 契约使 batch>1 trim 代价高，单用户单请求
  batch==1 已覆盖）。
- trim vs 未 trim 的宽度依赖数值差异仍在（OBSERVE=0 下可复现但不同）；PPL/24-id 默认金标因
  35B CLI 崩溃未能本轮刷新（单开任务定位 CLI 崩溃）；trim 默认 off。
- WDDM 根因见 §5：稳态余量偏低（StateImage 第二 pass 计价差 ~581MiB 等）；保持现状，后续可选
  [mem-trace] 诊断/计价修正。
- read_tree16_plan 仍每行一次 sync（已改 pinned staging 降延迟）；彻底去 sync 需设备侧 EV 决策。

## 7. Live 验证（v1.4.8-rtx4090，2027-01-01 14:42）

- 发布后 live 重启 v1.4.8（engine pid 65960，同一默认参数：draft tokens 7、CAL/EV/TRIM off、
  guard ArenaCovered）；启动时 8-state 构造几何 16384/32768、健康 `ok`、denied=0。
- 启动阶段控制器按 free band 自动抬高 expert pool（12782→13248→13535→13822 MiB），每步触发
  `[vision-reclaim] ... static_host_seats=replanned, graphs=none` / `[host] runtime static seats
  disabled -> dynamic placement fallback` → 从 learned profile 重装 30720 experts（约 3.5s）；
  期间（14:34 首两个短请求）decode 仅 57.3/55.0 tok/s（host 静态座重排/热集 swaps=64）。这是
  控制器与 vision-reclaim 稳态调整，不是 v1.4.8 改码路径（默认 CAL/EV off 不经过 tree/EV 新代码）。
- 空闲约 8 分钟后 state lanes 8→1，1-state 自动切换再次生效：
  `QSA staging guard=arena-covered arena=232 MiB cover=208 MiB covers=1 staging_keep_mib=0
  effective_keep_mib=950 need_device=1388314624` →
  `runtime resize: slots 16384 -> 32768, window 32768 -> 131072` →
  `QSA small-state growth ... free_before=1587.3 MiB free_after=1248.2 MiB`；runtime
  `qsa_stream_slots=32768 / window=131072 / state_lanes=1`、pool=13821.75、free≈1207 MiB。
- 静态座恢复（`[host] runtime static seats enabled from learned profile: 120 banks,
  dynamic_slots=31447`）后短 greedy 42/128（85.7% prefix cache 命中）decode 122.8 / 126.2 tok/s、
  accepted 36.8%；denied=0、wddm enter=0。较 round14 live（153.1）低，主要差在 pool
  13822 vs 13521–13782 与热集/静态座重排后的机器窗口，未见错误或功能回归；后续可继续观察。
