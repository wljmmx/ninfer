# Round 10（2027-01-01）：hybrid capture、Tree-16 成本与 Strata、DFlash2 接受率复核、空闲后 prefill 定因

用户提出的四项（继 round 9 / v1.4.2-rtx4090 之后）：

1. 要同时保留 device index 与开图，需要 hybrid capture（短 frontier 捕获、长 frontier eager）。
2. Tree-16 默认 ON 短 greedy 约 25% 代价，如何优化调整？Strata 是否有相关优化？
3. DFlash2 d12 在 64k agent prompt 接受率仍只有 12–17%，此前约 26%，重新核实验证。
4. 旧 console/engine 冷 prefill 2.25–2.60k vs 重启后 3.68k 的「继承 env」解释未完全定因。

平台：RTX 4090 / sm_89，262K/C8/rk4v4/q4native abliterated，`--prefill-chunk 4096 --spec dflash2
--draft-tokens 12`，`--controller-mode auto --kv-capacity auto --kv-residency-slack-mib auto
--kv-evict auto --wddm-evictable-budget --preserve-thinking --default-max-tokens 65536 --vision`。
所有 A/B 均为干净 `NINFER_*` 环境、每臂新进程、同一 prompt 集（42 / 7,129 / 64,555 tokens，
greedy；`p50k_temp1` 为 temperature 1.0）。测试工具：`.temp/perf/perf_round10.py`（A/B 与
接受率）、`round10_geom_ab.py`、`round10_idle_ab.py`（prefill 定因）。

## 1. Hybrid capture（task-74 wddm-pin）：已实现，GPU A/B 后默认保持 eager，opt-in 开关保留

### 实现

- `program/planning/graph_profiles.{h,cpp}`：
  - `NINFER_DFLASH2_FINISH_GRAPH_HYBRID`：false/0/off/no/空/未设 → off（默认；T=1 保持 round 9
    eager，与旧行为逐位同）；truthy（1/true/on/yes）→ on：T=1 在保留 device leaf+coarse index 的
    前提下请求 full-KV graph 捕获，并按阈值过滤捕获的 Finish 桶、按捕获包络选择/回退。
  - `NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER`：hybrid on 时的最大捕获/重放包络，默认 **2047**
    （round 10 起；原实现默认 8191 会让 7K prompt 落入 [2048,8191] 捕获桶并大幅回退）；0 = 不捕获
    不重放（全 eager）；正数 N = N；非法/负值告警一次并回退默认。
  - 纯函数：`dflash2_finish_graph_hybrid_enabled()`、`..._max_frontier()`、
    `..._frontier_allowed(frontier)`、`..._capture_requested()`。
- `runtime/engine/model_instance.cpp`：`loop_graph_full_kv = loop.loaded() && use_cuda_graph &&
  (index_planes_host || (DFlash2 && spec_graph_enabled && capture_requested()))`。hybrid on 时 T=1
  保留 device index，仅清 KV residency graph guard；EC trim 仍默认 576 MiB
  （`NINFER_LOOP_GRAPH_EC_TRIM_MB` 可覆盖，0 关闭）。启动日志 `[graph] hybrid: T=1 Device-index
  full-KV graph enabled for DFlash2 Finish (max_frontier=...)`。
- `program/graphs.cpp`：先校验完整 profile 列表，再按阈值过滤 DFlash2 Finish 捕获桶；默认 2047
  → 捕获 3/6（[0,96]、[97,511]、[512,2047]），跳过 [2048,8191]、[8192,32767] 与 capacity-wide
  [32768,262143]；日志 `[spec-finish] hybrid capture: enabled=1 max_frontier=2047 profiles=3/6`。
- `program/decode.cpp`：先选 `chosen = dflash_graph_profiles` 中的桶，再判
  `frontier_allowed(chosen->max)`（捕获包络 ≤ 阈值）；拒绝时 `finish=nullptr`、不调用
  `spec_verify_device_prepare`（省 host pre-stage/sync），envelopes 保持 exact eager；首轮打印
  `[spec-finish] hybrid: frontier=... envelope_max=... exceeds max_frontier=...; runs eagerly`。
- 测试：`tests/runtime/test_dflash2_finish_graph_hybrid.cpp`（默认 off、truthy 开启、阈值
  0/2047/8191/32767/262143/非法/越界、真实 262K 6 桶过滤、7K/64K 判定）。

### GPU A/B（round 10 首轮 binary 09:43；d12，tree ON，greedy）

| arm | 短 42/128 decode / accept | 7K decode / accept | 64K decode / accept | 64K temp1 | 64K prefill |
|---|---|---|---|---|---|
| `HYBRID=0`（eager，auto KV cap，EC 12800） | 88.6 / 24.7% | **74.9 / 17.9%** | 50.7 / 11.3% | 59.2 / 15.2% | 3.00k\* |
| 默认 hybrid 8191（捕获 4/6） | 74.4 / 24.7% | **29.2 / 6.4%** | 58.1 / 12.7% | 59.1 / 12.6% | 3.44k |
| `MAX_FRONTIER=2047`（捕获 3/6） | 73.2 / 24.7% | 73.8 / 19.9% | 55.0 / 12.7% | 50.1 / 11.1% | 3.27k |
| `MAX_FRONTIER=32767`（捕获 5/6） | 73.3 / 24.7% | 27.6 / 6.4% | 53.4 / 12.7% | 55.2 / 13.4% | 3.28k |

\* 该臂 prefill 3.00k 是当时 staging arena 是否授予的波动（见 §4）；后续重跑 `HYBRID=0` 为 3.41k。

第二轮（含 Tree-16 同步合并的新 binary，d12/d7）：

| arm | 短 decode / accept | 7K decode / accept | 64K decode / accept | 64K temp1 |
|---|---|---|---|---|
| `HYBRID=0`，tree ON，d12 | 89.7 / 24.7% | 75.3 / 17.9% | 56.9 / 12.7% | 55.4 / 11.8% |
| `MAX_FRONTIER=2047`，tree ON，d12 | 75.5 / 24.7% | 75.9 / 19.9% | 55.8 / 12.7% | 58.9 / 14.3% |
| `MAX_FRONTIER=2047`，tree OFF，d12 | 62.4 / 29.7% | 55.2 / 13.6% | 55.6 / 12.7% | 57.4 / 13.0% |
| `HYBRID=0`，tree ON，d7 | 102.3 / 39.3% | 83.9 / 26.5% | 64.2 / 20.9% | 72.5 / 21.6% |
| `MAX_FRONTIER=2047`，tree ON，d7 | 91.0 / 38.0% | 72.9 / 23.1% | 65.8 / 20.9% | — |

观察与结论：

- 7K prompt（7,129 tokens）落入 [2048,8191] 桶；捕获该桶后 decode 从 74.9 掉到 29.2（8191）
  或 27.6（32767），accept 从 17.9% 掉到 6.4%；彻底排除了「仅 captured 数值分叉」的担心——这是
  性能/轨迹双重回退，必须不让该桶默认捕获。因此 opt-in 阈值默认改为 **2047**。
- 即使 2047（7K/64K 都 eager），T=1 full-KV graph 强制引入的 **full-KV + EC trim 576**
  （EC 12800→12224，KV 37450 页全驻留 +162 MiB）使短 greedy decode 仍比 eager 低约 10–16%
  （d12 89.7→75.5；d7 102.3→91.0）；tree OFF 时短链捕获重放 62.4 vs eager 117.4（-47%）——捕获
  的 Finish 图（[0,96]/[97,511]/[512,2047]）在 T=1 也比 eager 慢。
- 64K frontier 走 eager 后与 eager 完全同级（55.8 vs 56.9；d7 65.8 vs 64.2），证实 hybrid 的
  「长 frontier eager」分支工作正常，不再有 round 9 实验的 262K 包络 25.7 tok/s 问题。
- 结论：**默认 `HYBRID` 保持 off（T=1 eager，round 9 行为）**；hybrid 能力、阈值与日志保留，
  操作员可用 `NINFER_DFLASH2_FINISH_GRAPH_HYBRID=1`（+ `..._MAX_FRONTIER`）启用「短 frontier
  捕获、长 frontier eager」并保留 device index。后续若要默认开，需要先定位 captured Finish
  在 T=1 比 eager 慢的原因（host-leg/捕获路径/包络开销）并验证 short 收益；当前数据不支持默认开。

## 2. Tree-16 短 greedy 成本与 Strata（task-73 qsa-prompt、task-75 audit-3、task-78/79）

### 已落地：QSA tree verify / commit 的 host 读回与同步合并（默认生效，语义不变）

- `execution/tree16_state.h`：新增 `Tree16RoundMetaCache<Payload>`（ordinal 严格递增才命中；
  新 round 从 0 必重载；失败不 store）。
- `qwen3_8_flash/execution/qsa_layer.cpp` tree verify：per-layer `2*batch+1` D2H +
  `cudaStreamSynchronize` → **每轮仅首 indexed layer 一次**（key 含 tb/batch/width/streamed/
  rk4v4/kv_table_rows/行指针 + ordinal）；每层 3 H2D + 1 offsets memset → **每轮 4 次**
  （`qsa_prepare` 只读 offsets）。**verify 10→1 sync/轮、40→4 上传/轮**。
- `state/qsa_stream_runtime.cpp::qsa_stream_tree_commit`：每层 3 D2H + sync + targets 重建 →
  **每轮一次**；各层仍各自 `pin_blocks`/`mark_dirty_global`/`record_window_release`（host tier
  各层独立）。**accept 10→1 sync/轮**。
- 诊断 env（默认关）：`NINFER_QSA_TREE_TIMING=1` 打印 `[qsa-tree-t] layer=... meta=... upload=...
  prefix=... prepare=... gather=... attn=... out=... total=... meta_reused=0|1` 与
  `[qsa-tree-commit-t] ...`。
- 测试：`tests/ops/dflash2/test_tree16_round_cache.cpp`（65 checks，注册
  `ninfer_tree16_round_cache_test`），既有 tree16 测试全过。

### 实测：同步合并没有改变短 greedy 吞吐（说明同步不是主要成本）

- round 9（v1.4.2）：tree ON 短 greedy d12 = **90.6 tok/s / 24.7%**；tree OFF (`CAL=0`) =
  **122.7 / 29.7%**（-26%）。
- round 10 新 binary：`HYBRID=0` tree ON d12 = **89.7 / 24.7%**（与 90.6 噪声内），tree OFF 仍
  117.4 / 29.7%。
- d7 下：tree ON 短 = **102.3 / 39.3%**，tree OFF = **128.0 / 45.7%** → tree 成本 -20% decode、
  -6.4pp accept；7K/64K accepted 相同（12.7→20.9 随 d7 变化），长上下文无 tree 轮
  （`frontier+width > 4*S = 2048` 才不 eligible，7K/64K 0 行 `[qsa-tree16]`）。

### 接受率 24.7% vs 链 29.7% 的根因（qsa-prompt/dflash-tree）

- **selector 以 `log_z_tail=nullptr` 运行**（`pack_drafter.cu:1320` → `dflash2_tree16.cu:140-164`
  `p_in_top=1.0`，每行 top-16 被重新归一化为 1）。上游 Strata **默认 `tail_sink=true`**：先算
  excluded-tail 的全词表 log partition，按 `P(top16)=Z_top/(Z_top+exp(log_z_tail))` 缩放，压掉
  「次叉 chimera」。缺失时次叉 reach 被高估 → 树节点花在不会走的分支、主脊变短 → accepted/round
  3.21（树）vs 3.86（链）双降，与实测吻合。
- 修复接口（进行中，默认 opt-in `NINFER_DF2_TREE16_SINK=0`）：
  - task-79（qsa-prompt）：`ops::linear_topk` 两个 overload 末尾加 `Tensor* log_z_tail=nullptr`，
    在既有全词表扫描里 online logsumexp 输出 `m+log(max(s_all-s_top, 1e-7*s_all))`，不物化 logits；
    nullptr 时零开销/逐位不变；必要时改 `planning/startup.cpp` planner。
  - task-78（dflash-tree）：`PackDrafter::select_tree16` 末参加 `const float* log_z_tail=nullptr`
    并透传 kernel 已有分支；`draft.cpp` A16 路径分配 `FP32[real_columns]` 传入；Finish tree 预检
    的 `live_pre` 与 verify setup 的 parents D2H 合并为批量+单次 sync（3→1 sync/round）；新增
    `test_tree16_tail_sink`。
  - reference/tier0 路径暂留空（tier0 在本 artifact 因 head k=2048 禁用；默认 A16 路径覆盖）。
- **tail_sink GPU A/B（新 binary，短 greedy 42/128，两 prompt，HYBRID=0）**：

| arm | prompt A decode / accept | prompt B decode / accept |
|---|---|---|
| d12 SINK=0（默认） | 92.3 / 24.7% (93/377) | 85.3 / 22.1% (90/407) |
| d12 SINK=1 | 98.8 / 25.1% (95/378) | 83.9 / 22.1% (90/407) |
| d7 SINK=0（默认） | 105.5 / 39.3% (92/234) | 82.8 / 29.8% (85/285) |
| d7 SINK=1 | 94.8 / 33.2% (88/265) | 85.5 / 30.9% (86/278) |
| d7 chain (`CAL=0`) | 131.3 / 45.7% (96/210) | 107.9 / 40.3% (93/231) |
| d12 chain (`CAL=0`) | 125.2 / 29.7% (98/330) | 93.2 / 20.7% (89/429) |

  结论：`log_z_tail`（tail_sink）在本 artifact 上对短 greedy 接受率**无可见收益**（d12 中性；
  d7 略降），未关闭 Tree-16 与链的差距（d12 -5pp / -26% decode；d7 -6.4pp / -20% decode）。
  因此 `NINFER_DF2_TREE16_SINK` 保持默认 **off**（opt-in 保留）；tail_sink 不是该差距的主因，
  或上游的 reach/EV 宽度逻辑也需要同时移植才有意义。
- 其它成本点（未改，留给下一轮）：GDN per-node verify + accept 再跑一遍 GDN；masked dense
  attention 是 O(base) correctness-first kernel；streamed shadow prefix copy（各层 host tier
  独立 pin）；`select_tree16` 每 lane 每轮重复 `df2_quant_rows`+`hidden_projection` GEMM
  （~0.2%/轮，暂缓）；GDN counts 与 qsa_stream_tree_commit 的 host mirror 合并（需
  `qsa_stream_runtime.h` 加 3 个可选字段，本轮暂缓）。

### Strata 审计（task-75 audit-3，报告 `strata-audit-round10-2027-01-01.md`）

- 本地 `strata-official` origin 停在 v0.2.47；上游 main 已到 **v0.2.48**（277 commits）。v0.2.48
  **没有新增 Tree-16 专属优化/开关**。
- Tree-16 短 greedy 成本控制来自 v0.2.47 已有、ninfer 尚未接线的三件事：
  1. **自动门禁**：Strata `generate.cpp` 的 `df2_tree16_cal_allowed` 只在 `draft_conf <= 0 &&
     req_spec >= 8`（或显式 env）启用；Strata 控制层 Qwen4 DFlash2 默认 `--spec 6
     --draft-conf 0.35` → 默认下 Tree-16 自动 OFF。ninfer `dflash2_tree16.h` 目前无条件 ON（设计
     如此，round 8 收口），不看 draft_conf/spec。
  2. **EV 宽度裁剪**（`choose_cal_tree16_T` + `Rtx30SpecSelector`）：按每节点 reach 与在线
     `ms[T]` EWMA/上下文桶/GDN 拒绝惩罚/1.5% 滞回，在 {2,3,4,6,8,12,16} 中选宽——Strata 注释称
     「cutting cold CUDA graph captures and VRAM in half」。ninfer 只移植了 `Tree16WidthPolicy`
     枚举，生产固定满 16 节点。
  3. **Tree verify+commit 捕获化**：Strata 把 DFS ops/parent/anc/pos 写 mapped host buffer，图内
     `copy_i32_from_mapped` 注入，commit 用预捕获 `commit_tree_exec_` + mapped 表。ninfer 现在
     tree-eligible 轮绕过 Finish 图走 eager（`decode.cpp` `tree16_eager_round`），这是结构性差距
     （本轮 hybrid 的捕获 Finish 只覆盖非 tree 轮）。
- 其它可移植项：P1 `5cfeb00b` Ada sm_89 DFlash2 Q4/Q8 GEMM 调度表（`df2_q4_auto`/`df2_q8_auto`，
  ninfer 已有全部 variant case，只缺 sm_89 表；Strata 4090 实测 +0.49% TG / +0.63% PF，默认
  ON，bitwise 相同）；P1 idle→prefill 线索 `q4_tier_reset`（每请求后恢复首请求快照，默认 ON）；
  P1/P2 DFlash2 paged solo deferred taps（64-row pin 页，WDDM pinned 压力）；P2 split 图先让 VRAM、
  32-row 短 K-quant tile、PLE 批量融合、IQ4_NL gather 等。

### 默认调整：Tree-16 默认 OFF（round 10）

- 依据：本轮同步合并（10→1 sync）与 tail_sink 均未恢复短 greedy 性能；Tree-16 只在 ≤2048 短
  greedy 轮生效，而短 greedy 吞吐/接受率均低于链（d12 92.3/24.7% vs 链 125.2/29.7%；d7
  105.5/39.3% vs 链 131.3/45.7%），7K/64K 不受影响。
- 改动：`ops/dflash2/dflash2_tree16.h` 的 `df2_tree16_cal_value_enabled` 改为 unset/empty →
  **off**（chain）；显式 truthy（1/true/on/...）→ 开启 Tree-16；falsy/repeatable 仍禁用。更新
  `tests/ops/dflash2/test_tree16_state.cpp` 的默认断言与相关注释。`NINFER_DF2_TREE16_SINK` 仍
  默认 off。Tree scratch（~70 MiB）不再默认预留。
- 后续若移植 Strata 的 EV 宽度裁剪（Rtx30SpecSelector）+ tree verify/commit 捕获并验证短 greedy
  收益，可再评估默认开启。

## 3. DFlash2 d12 接受率复核（task-72 dflash-tree）：12–17% 不是回归，d7 是长上下文真实杠杆

### 历史与口径

- v1.2 时代（Dec 24 final6 / Dec 26 final7，同参数 d12/262K/C8/rk4v4/q4native abliterated）长输出
  实测接受率：final7-live-engine8.log（prompt 84.7k–124.7k）多数 **15–24%**（中位 19–20%），
  高值 32.5/34.8/26.8%，低值 12.1/13.3/13.8%；final6（non-abliterated）12.8–23.5%。
- 当前：64K doc prompt 12.7%、7K 19.9%、短 42/128 24.7%、live 4.2k thinking-high 160tok 17.0%
  —— 全部落在历史 d12 长输出区间内。
- 用户记忆的「~26%」可能来源：v1.3 时代 ct=8 短探针（prompt 132k–167k，如 `t89`/`c8`/`t45`
  日志 3/11=27.3%、4/11=36.4%、4/10=40%、5/6=83.3%）——max_tokens=8 时首轮 `extent=min(12,
  remaining-1=7)=7`，drafted 只有 6–16、仅 2–4 轮、方差极大且被预算截断抬高；或短 prompt 的
  d4/d8 旧日志（58.7%/47.1%）；或 final7 上沿。**不是 d12 64k 回归**。
- 口径未变：`dflash2 accepted X/Y (Z%)` = accepted draft tokens / drafted tokens = Σaccepted_i /
  Σextent（不含 root/bonus；extent==0 的 fallback 不计；tree 轮同口径，accepted_i ≤ extent=k）。
- 排除项：tier0 在本 artifact 被禁用（`[mtp-tier0] disabled ... k=2048` 需 2560）；Tree-16 只
  ≤2048；loop_cd gating 默认 T=1 bypass 不生效；`DecodeGraphFamily::install()` 会 update 到选中
  profile definition（非旧包络 bug）；wide 默认 ON 基本中性（见下）；v1.2.1→round9 无系统性下降
  改动。
- 长上下文低的本质：pack-native drafter 5 层、window=2048、ring=2064 → **只条件于最近 ~2048
  target context**，64k 长程信息不可见；且 d12 的 rows 8..15 是 16-row block 中未训练的扩展
  （d7/d8 只用训练 8-row 块）→ k 越大接受率越低。

### GPU A/B（eager，tree off 除注明；262K/C8/rk4v4，greedy）

| draft tokens | 短 42/128 decode / accept | 7K 7,129 decode / accept | 64K 64,555 decode / accept | 64K temp1 decode / accept |
|---|---|---|---|---|
| d12（tree off） | 117.4 / 29.7% | 73.6 / 17.9% | 55.6 / 12.7% | 54.0 / 11.5% |
| d8（tree off） | 113.8 / 42.0% | 78.3 / 25.8% | 56.1 / 18.5% | 57.6 / 19.4% |
| **d7（tree off）** | **122.5 / 45.7%** | **81.3 / 26.5%** | **65.1 / 20.9%** | **66.4 / 23.3%** |
| d7（tree ON，新 binary） | 102.3 / 39.3% | 83.9 / 26.5% | 64.2 / 20.9% | 72.5 / 21.6% |
| d12（tree off，wide off） | 116.2 / 27.6% | 70.8 / 18.7% | 60.0 / 13.4% | 63.9 / 14.3% |

- **杠杆一：`--draft-tokens 7`**（d7/d8 只用训练 8-row 块）。64K accept 12.7% → **20.9%**（+64%
  相对）、decode 55.6 → **65.1 tok/s**；7K accept 17.9% → **26.5%**（用户记忆 ~26% 在 d7 下于
  7K/长输出重新出现）；短 accept 29.7% → 45.7%。d8 介于两者之间（64K 18.5% / 56.1）。
  → 已把 console recipe 默认 `_Q4NATIVE_DFLASH2_LONG_DRAFT_DEFAULT` 从 12 改为 **7**
  （`tools/console/lmcache_console.py`，显式 `--draft-tokens` 仍优先）。注意 task50 曾在
  262k 上下文测得 k12 最快（67.2 tok/s、accept 16.4/16.8），本轮未测 ≥256k；≥256k 场景若发现
  d12 更优，应恢复或做成按上下文自适应。
- **杠杆二：wide BF16TC off 基本中性**（64K accept 13.4% vs 12.7%，decode 60.0 vs 55.6；短
  accept 27.6% vs 29.7%），不是 12–17% 的原因；无需改 wide 默认。
- **Tree tail_sink**（§2）只影响 ≤2048 短前缀接受率，不改变 64K 12–17% → d7/d8 才是长 agent
  场景的接受率杠杆。

## 4. 冷 prefill 2.3k vs 3.68k 定因（task-76 tier-ssd + task-77）：prefill host staging arena
一次性/粘滞拒绝，非旧 env

### 机制与证据

- live console.log（新 console/engine，干净 env）唯一一次 `[stage] prefill host staging budget
  denied`（L139677，09:26:14，req#6 开始后）：
  `free VRAM 771 MiB below arena 208 MiB + reserve 978 MiB - staying on host alias` →
  req#6 64,555 tokens 2.34k、req#9 2.35k、req#10 2.28k；此前 01:32 启动时 `[stage] prefill host
  staging arena on: 200 MiB`（L246），01:34 req#1/#2 = 3.68k。
- 代码：`execution/expert_stream.cpp::prefill_host_stage_ensure()` 在首次 wide prefill 层用
  `cudaMemGetInfo` 检查 `free >= capacity + reserve(978 MiB)`；不足则 `arena.refused = true` 并
  **永久粘滞**（thread_local），之后整个进程所有 prefill 走 host alias（mapped pinned host
  UVA 直接 PCIe 读 experts）→ 慢 ~36%，直到重启。decode 不走 staging，故短 decode 正常；cache
  命中不走整段 prefill 也正常。
- 空闲后 VRAM 占用为何变高：state 8→1 释放 ~1008 MiB，被 state<->EC credit 转成 expert pool
  12782→13588 MiB（+806 MiB）；小状态 state-profile QSA growth 16384→32768 slots（+340 MiB
  device；window 32768→131072 是 +2040 MiB pinned host，不占 device free，且 G3 臂证明 window
  不是原因）；WDDM 4 轮 pressure/recovery 恢复 grown baseline，并把 static seats 13680→14040
  → staging 每层 worst 200→208 MiB → 触发 ensure 重建（先 cudaFree 旧 arena）→ free 771 <
  208+978 → denied 粘滞。
- 旧 console/engine 的慢 prefill 不是「继承 env」本身：干净重启的新引擎空闲 8h 后同样复现；旧
  env 最多通过占用更多 VRAM 使首次 prefill 更易越过 1186 MiB 阈值。重启后恢复只是因为重启时
  free 更高、arena 在首次 prefill 时被授予。

### Lead 隔离臂（release v1.4.2 二进制，干净 env，全部同参数）

| arm | QSA slots/window（启动） | lanes | staging | 冷 prompt 结果 |
|---|---|---|---|---|
| G1 default | 16384 / 32768 | 8 | arena on 200 | 40,624 tok → **3.22k** |
| G3 window-only | 16384 / 131072 | 8 | arena on 200 | 62,662 tok → **3.23k**（window 非原因） |
| G2 slots-only | 32768 / 32768 | 8 | **denied**（free 1032） | 71,079 tok → **2.16k** |
| armC slots+window | 32768 / 131072 | 8 | **denied**（free 1004） | 41,733 tok → **2.15k** |
| armA（state slots=2） | 4096/32768 → idle 后 state-profile growth 32768/131072 | 2→1 | arena on（保持） | fresh 2.61k → after **3.56k** |
| armB（同上 + `STATE_PROFILE_QSA=0`） | 4096/32768 | 2→1 | arena on | fresh 2.58k → after 2.46k（小 slots 另有惩罚） |

### 修复

- `runtime/engine/engine_core.h`（tier-ssd）：staging 启用时，state-profile QSA growth 的 device
  headroom 预留 `max(wddm_low+100, staging_keep)`，`staging_keep = reserve 978 + staging budget
  384 + workspace margin 320 = 1682 MiB`（`NINFER_STATE_PROFILE_QSA_PREFILL_MARGIN_MIB` 可覆盖）；
  `state_profile_qsa_headroom_floor_mib` 默认取 max(1400,1682)，阻止小状态期间 EC headroom 继续
  吃 free；console 场景 free 1559.3 < 340+34+1682 → **defer growth**（几何保持 16384/32768）；
  armA 场景 free 2170.6 仍允许 growth（保留 3.56k）。
- `execution/expert_stream.cpp` + 新纯头 `execution/prefill_staging_policy.h`（tier-ssd）：
  - free-VRAM denied / cudaMalloc 失败不再永久 refused：设 `next_retry_ms`（默认 3000 ms，
    `NINFER_PREFILL_HOST_STAGE_RETRY_MS`），冷却期内不查询不打印，之后重试；need ≤ 现有容量的
    层继续用旧 arena staging；仅 process budget 超限/offset table 失败保持 sticky。
  - 重建/扩容：先算容量与 free；free 不足时**完全不动旧 arena**；free 足够时先 cudaMalloc 新
    buffer，成功后再 sync+free 旧 buffer；失败保留旧 buffer。
  - exact 容量默认 **+32 MiB slack**（`NINFER_PREFILL_HOST_STAGE_SLACK_MIB=32`，另有
    `_SLACK_PCT`）：启动 need 200→**232 MiB**，后续 static-seat 重排 208≤232 不再重建/检查；
    budget 384、reserve 978、WDDM low/high、free band 默认均未改。
  - denied 日志限频为每 retry 一条，格式保留 `... (retry in 3000 ms) - staying on host alias`。
  - 新增 `tests/runtime/test_prefill_staging_policy.cpp`（注册
    `ninfer_prefill_staging_policy_test`）。
- `runtime/engine/model_instance.cpp`（tier-ssd）：`[adaptive-seat-policy]` 改为首次/决策变化
  时打印（`NINFER_ADAPTIVE_SEAT_POLICY_LOG_PERIOD_MS` 可周期刷新），策略行为不变；验证日志中
  从 139k 行降到 2–4 行/进程。
- 新 binary 验证：`v_eager_default`、`v_d7_tree_on`、`v_d7_tree_off`、`v_hybrid*` 共 6 臂
  全部 `[stage] prefill host staging arena on: 232 MiB`（hybrid 臂 248 MiB）、**0 次 denied**、
  prefill 3.3–3.9k（64K）。空闲 8h 复现需长时间；`state-profile growth defer` 场景（free 1559）
  本轮未在 GPU 直接重现（需真实 EC 13588 状态），逻辑与纯策略测试覆盖，待 live 长时空闲观察。

## 5. 改动文件与测试（round 10）

- Hybrid（task-74）：`program/planning/graph_profiles.{h,cpp}`、`program/graphs.cpp`、
  `program/decode.cpp`、`runtime/engine/model_instance.cpp`、
  `tests/runtime/test_dflash2_finish_graph_hybrid.cpp`、`tests/cmake/RuntimeTests.cmake`；
  文档 `hybrid-finish-capture-round10-task74.md`。
- Tree-16 成本（task-73/78/79）：`execution/tree16_state.h`、`execution/qsa_layer.cpp`、
  `state/qsa_stream_runtime.cpp`、`ops/dflash2/dflash2_tree16.h`（默认 OFF）、
  `execution/tree16_verify.h`、`execution/draft.cpp`、`ops/dflash2/pack_drafter.{h,cu}`、
  `include/ninfer/ops/linear_topk.h`、`src/ops/linear_topk/**`（`log_z_tail` + `linear_topk_lse.*`）、
  `program/planning/startup.cpp`（两处 planner `with_log_z_tail=true`，+0.4–0.8 MiB）、
  `tests/ops/test_linear_topk.cu`、`tests/ops/test_linear_topk_logz.cpp`、
  `tests/ops/dflash2/test_tree16_round_cache.cpp`、`tests/ops/dflash2/test_tree16_tail_sink.cpp`、
  `tests/ops/dflash2/test_tree16_state.cpp`、`tests/ops/dflash2/tests.cmake`、`tests/ops/tests.cmake`、
  文档 `tree16-cost-opt-round10.md`、`tree16-tail-sink-round10.md`、`tree16-linear-topk-logz-round10.md`。
- 接受率复核（task-72）：仅文档 `dflash2-acceptance-reverify-round10.md`、`.temp/perf/accept-matrix.md`；
  console 默认 d7：`tools/console/lmcache_console.py`。
- Prefill 定因/修复（task-76/77）：`runtime/engine/engine_core.h`、`execution/expert_stream.cpp`、
  `execution/prefill_staging_policy.h`、`runtime/engine/model_instance.cpp`、
  `tests/runtime/test_prefill_staging_policy.cpp`、`tests/cmake/RuntimeTests.cmake`；文档
  `prefill-after-idle-round10.md`、`prefill-staging-arena-round10-task77.md`。
- Strata 审计（task-75）：文档 `strata-audit-round10-2027-01-01.md`（无源码改动）。
- Host 测试（本轮）：`dflash2_finish_graph_hybrid`（更新默认 off/2047 后 PASS）、
  `prefill_staging_policy` ALL PASS、`tree16_round_cache` OK(65)、`tree16_state` 1,078,454 checks、
  `tree16_tail_sink` OK、`linear_topk_logz` OK(62)、`loop_index_placement` / `controller_recipe` /
  `cache_prefix_publish` PASS；GPU `ninfer_linear_topk_test`（含 log_z_tail zero-tie 断言）OK。

## 6. 残余与下一步

- Tree-16：tail_sink（log_z_tail）GPU A/B 无收益（见 §2），默认已改为 OFF（显式
  `NINFER_DF2_TREE16_CAL=1` 可开）。下一步是 Strata 的 EV 宽度裁剪 + tree verify/commit 捕获，
  并重新 A/B 后再决定是否恢复默认开启。
- Captured Finish 在 T=1 比 eager 慢（7K 桶 29.2 vs 74.9；短链 62.4 vs 117.4）：需定位
  captured 路径（host-leg/包络/warm）后再考虑 hybrid 默认开启；当前默认 eager（HYBRID off）。
- d7 在 ≥256k 上下文 vs d12：task50 曾在 262k 测得 k12 更快；本轮只测到 64K prompt。≥256k 场景
  应复测或做按上下文自适应的 draft 长度。
- `state-profile QSA growth` 在 staging 启用时的 defer（1682 MiB 守卫）需在真实 EC 13588 + free
  ~1559 的现场验证（live 长时空闲后观察 `[state-profile] QSA preflight refused ... staging_keep_mib=1682`
  或几何保持 16384/32768 且 prefill 3.6k+）。
- GDN counts / `qsa_stream_tree_commit` host mirror 合并、`select_tree16` 共享投影 GEMM、
  Strata EV 宽度与 tree verify+commit 捕获、Ada sm_89 DFlash2 Q4/Q8 GEMM 调度表（+0.5%）留待
  下一轮。

## 7. 最终默认与 live 验证（2027-01-01，v1.4.3-rtx4090）

- 默认：`--draft-tokens 7`（console recipe 自动补，显式值优先）；hybrid Finish capture off
  （T=1 eager，device index；`NINFER_DFLASH2_FINISH_GRAPH_HYBRID=1` opt-in，阈值默认 2047）；
  Tree-16 off（`NINFER_DF2_TREE16_CAL=1` opt-in；SINK 默认 off）；prefill staging arena 232 MiB
  （slack 32 + 重试 + 保留旧 arena + 1682 MiB staging-keep 守卫）；`[adaptive-seat-policy]`
  每次进程 2–3 行。
- 最终默认烟测（build-win 同源二进制，clean env，d7）：短 greedy 42/128 **131.4 tok/s /
  45.7%**；7K 7,129 **86.4 / 26.5%**；64K 64,555 **67.0 / 20.9%**（prefill 3.96k；temp1 70.8 /
  21.1%，prefill 4.29k）；64K 续写 cache 命中 TTFT 737 ms。对比 round 9 默认（d12, tree ON）：
  90.6/24.7%、70.9/19.9%、57.8/12.7%。
- live（新 console 94096 + release v1.4.3 引擎 79888，`--draft-tokens 7`）：短 greedy 42/128
  **131.0 tok/s / 45.7%**；冷长 prompt 55,940 tokens **prefill 3.89k / TTFT 15.1s**（cache 0%，
  `[stage] prefill host staging arena on: 232 MiB`，`[stage] denied` 0 次）；续写 55,953 cache
  55,934 (100.0%, checkpoint) TTFT 632 ms；`[graph] skipped`、`index_planes leaf=device
  coarse=device`；adaptive-seat-policy 3 行。
- 发布：commit `a61f46290255920d5b824b6fe60d113325f3792d`（master）、tag
  `v1.4.3-rtx4090`、GitHub release
  https://github.com/wljmmx/ninfer/releases/tag/v1.4.3-rtx4090 （manifest task219、
  SHA256SUMS 140 行、console 脚本已同步 k7 默认）；`ninfer-serve.exe`
  `a21bd602c49485047d301dde4def4e3c3762699a4219bca86db9079f118bbc1e`。
