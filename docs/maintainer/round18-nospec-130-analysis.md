# Round 18 / task-99：state=1 无投机 decode 66→≥130 的 GPU/host 瓶颈与 bench tg128 185 对照（只读分析）

- 日期：2027-01-01。工作树：`H:\TeleAgentWorks\perf-regress`，`HEAD=54d85172e`（round 18 提交）。
- **本任务只读**：未改任何源码、未跑 GPU、未 commit；唯一新增是本文档。
- 证据来源：本工作树源码/文档；lead 的 round 18 实测日志（只读）
  `H:\repo-current\.temp\perf\runs_round18\<arm>\serve.log`、`summary.json`、`H:\repo-current\.temp\perf\r18_arm.py`；
  历史对照 `docs/maintainer/qwen4-262k-recipe-host-leg-graph-2026-12-31.md`、
  `docs/maintainer/qwen4-stock-decode-loop-autoload.md`、`docs/maintainer/qwen4-qsa-sparse-gqa-occupancy-redesign.md` §162/§184、
  `docs/maintainer/qwen4-35b-strata-port-audit.md`、`docs/maintainer/round12-one-state-config-hostleg-2027-01-01.md`、
  `docs/maintainer/round13-eval-observe-c1-stability-2027-01-01.md`。

---

## 0. 结论（先给答案）

1. **真正的瓶颈是 GPU 步体（body）≈13–15 ms/token，不是 host 的 10.5 ms，也不是 QSA pin / KV dummy 页扫描。**
   - eager 默认臂：`host_submit=10.5 ms gpu_span=13.3 ms wait=2.9 ms (token 13.4 ms)`，wait>0 且
     host+wait≈gpu_span ⇒ GPU 是节奏器。`[layer] 0.25–0.26 ms/layer (mixer 0.07 + ffn 0.18)` 是
     `steady_clock` **host 耗时**（`text.cpp:4919-4949`），×40≈10 ms = host_submit，**不是 GPU 时间**。
   - `NINFER_KV_NO_HOST_RESIDENCY=1` 让整步图捕获成功（`[graph] ordinary family captured`），
     host_submit→2.0–2.8 ms、wait 8–15 ms，但 `gpu_span` 仍然典型 12.7–18.6 ms（中位 ~14–15），
     decode 反而 61.1 / 42.7（eager 同配置 67.7 / 58.4）。图重放里没有 host 间隙，说明
     **捕获的 GPU 步体本身就是 13–15 ms**。要达到 130 必须 GPU ≤7.69 ms/token（185 = 5.4 ms）。
2. **QSA streamed 注意力在短上下文不是主项**：`NINFER_QSA_OP_TIMING=1`（`s1_nospec_qsaop`）每层
   `gpu: prep=0.02 idx=0.01–0.04 gqa=0.03–0.21 tail≈0 total=0.07–0.25 ms`（多数 0.10 ms），
   10 层合计 **≈1.0 ms/token**；host 每层 ≈0.11 ms（10 层 ≈1.1 ms）。KV dummy 页扫描
   （`stage_step_kv_pages`）/pin 只在 host 侧，no-hr 去掉它们后 GPU 不变。
3. **EC/专家池是明确可量化的次杠杆**：C8 state=1 默认 EC12800（pool 12782.25 MiB = 17040/30720
   seats，host static seats 13680）→ EC16000（pool 15977.25 MiB = 21240 seats，host 9480）
   `gpu_span` 13.3→**11.9–12.3 ms**，decode 66.5/57.8→**79.2/68.6**（+19%）。但只到 ~80，离 130 仍差 1.7×。
4. **bench 185 的配置不是 serve state=1 的配置**（§2）：bench 是 q4native clean-env、**专家全设备驻留**
   （`[tier-plan] weights=20013 MiB, ec_req=0, Host=0B`，无 ExpertStream/host-leg）、`--kv-dtype fp8` +
   `--max-ctx 8192`（< streamed-QSA 阈值，**非 streamed、无 QSA host tier**）、无 recipe/env、无
   LOOP adapter（185 测于 LOOP autoload 默认化之前）、KV 容量 8192 → logical==resident → **整步图捕获**。
   serve state=1 是 C8 recipe state=1 覆盖：EC12800、QSA streamed、rk4v4、host-leg 静态分区（≈45% 专家
   seat 在 host）、KV host residency 生效→**整步图被跳过**、LOOP autoload T=1 bypass 但**容量仍 T=2**。
5. **历史 §184（Dec 20 build `b785e264c`）在同一 EC16000、C1、streamed QSA slots65536/window524288、
   profile+静态 host-leg、整步图捕获下做到 `gpu_span≈7.36 ms`、decode 133.6–137.2（262K prompt!）；
   当前 build 的 EC16000 短 prompt 臂 GPU 已 11.9 ms。** 所以除 EC 外还有约 **+4.5 ms 的 GPU 步体
   回归** 发生在 Dec 20→Jan 1 之间（bench 5.4 → §184 7.36 的 +2 ms 可由 host-leg 读+streamed QSA
   ≈1–2 ms 解释；7.36 → 11.9–15 的 +4.5–6 ms 不能）。本轮日志只能排除 QSA slots/window、KV residency、
   QSA pin、token_fast 三 env；必须用 `NINFER_LAYER_GPU`+nsys/ncu 定位（§4 P0）。
6. **新发现（内存布局）**：C8 state=1 的 QSA index 平面是 **1320 MiB**（`n_blocks=table_rows(16)×
   blocks_per_row(65536)=1,048,576` 块 ×132 B ×10 层），而 C1（table_rows=2）只有 **165 MiB**。
   state=1 只用到 2 行却按 16 行分配，**多占 ~1.15 GiB VRAM**，直接压低了 EC（12800 而非 14900/16000）
   并吃掉 WDDM 余量。见 §3.5，建议代码按 active rows 分配/在 state-profile 切换时 resize。
7. **“完整 C1 recipe 只 26–34”是 host 节拍异常臂，不是 recipe 的稳定性质**：
   `c1_nospec_short` 与 `c1_nospec_3env_short` 的 `[tier-plan]/[host] static seats/[pivot]` 完全一致
   （EC14900、pool 14800.5 MiB=19680 seats、static seats 11040、profile、host-leg allowance），
   但慢臂 `host_submit=49.8–54.4 ms, gpu_span=49.8–55.6, wait=0.3–1.8 ms`（**host 节拍**），快臂
   `host_submit=10.3–10.5 ms, gpu_span=12.5–12.9, wait=2.2–2.5` → decode **75.1/62.7**。
   两臂只差 `MOE_TOKEN_FAST/Q5_C8/DEC_Q8_SHARED` 三个 env 与 QSA auto slots（52023 vs 65536），
   而 §184 明确：`NINFER_MOE_TOKEN_FAST=1` 在 C1 T=1 single-token 路径不生效、`Q5_C8` 仅 T=5..8、
   `DEC_Q8_SHARED` 仅 T==8（`qwen4-qsa-sparse-gqa-occupancy-redesign.md:7629-7631`）。因此这三个 env
   在 T=1 下应是 no-op；**慢臂更可能是共享机器 host CPU 争用/时钟造成的离群**（同一 run 内 req#2→#3
   也从 66.5→57.8 掉 13%，说明波动大）。需复测同配置两臂（顺序对调、各 2 次）再下结论，**不要把
   26–34 当配方结论，也不必先追这三 env**。

---

## 1. 关键时序语义（避免误读日志）

| 指标 | 来源 | 含义 |
|---|---|---|
| `host_submit` | `decode.cpp:1691-1693`（`NINFER_STAGE_TIMING`） | `wait_begin - start`：本步把全部 kernel 提交完的 **host wall**（含每层 `routed_swiglu` 的 host 组装、QSA prepare/pin、GDN/linear 组装） |
| `gpu_span` | `decode.cpp:1689` `cudaEventElapsedTime(stage_begin, stage_end)` | 流上两个事件之间的 **elapsed**。eager 下含 GPU 等 host 提交的空闲间隙；**整步图重放时无 host 间隙 ⇒ 就是 GPU 忙时** |
| `wait` | `decode.cpp:1685-1687` | `now - wait_begin`：host 提交完后等 GPU 收尾的时间；`token=host_submit+wait` |
| `[layer] x ms/layer columns=.. (mixer .. + ffn ..)` | `text.cpp:4919-4945` | `steady_clock` **host** 每层墙钟；`[mixer] ple_apply/attn/post` 同。不是 GPU |
| `[qsa-t] layer=.. host: prep/idx/gqa/tail | gpu: ...` | `qsa_layer.cpp:75-116`（`NINFER_QSA_OP_TIMING=1`） | 每 QSA 层 host 调用耗时与 **GPU 事件跨度**（`prep/idx/gqa/tail`）；每层末尾同步，会额外抬高整步 wall |
| `[qsa-host-prepare] ... total=.. direct=1` | `qsa_layer.cpp:1200-1209`（`NINFER_QSA_HOST_TIER_STATS=1`） | QSA host-tier direct 分支的 host 准备（pin+dirty）+ 准备 kernel 提交；短 ctx ≈0.02 ms/层，108K ≈0.13 ms/层（round18 summary §2） |
| `[host-route] host=%llu total=%llu` | `decode.cpp:1715-1733`（`NINFER_HOST_ROUTE_PROBE=1`） | **只统计 ggml_experts（precision/K-quant）**，`ggml_experts.cu:46-68`；q4native groupwise-int 路径不计数 → round18 各臂都是 `host=0 total=0`，**对 q4native 无用** |
| `stage_step_kv_pages` | `program/storage/sequence.cpp:1039-1053`、`ensure_sequence_kv_mapped` L963 | KV residency 的 host 页准备/扫描；只在 host 线程 + 可能的 H2D，不进 GPU span 的 kernel |

**因此**：`[layer] 0.25 ms/layer ×40 ≈10 ms` 只能说明 host_submit 的去向（mixer 0.07=attn 0.05+post 0.018，
ffn 0.18=MoE/共享专家/routed_swiglu host 提交），**不能拿来当 GPU 13 ms 的归因**。

---

## 2. bench tg128 185 / CLI 148 vs serve state=1 的完整差异

| 维度 | bench tg128 185（历史） | CLI 4K decode 148（历史） | serve state=1 C8 recipe（round18 实测） | 历史 §184 C1 262K（Dec20） |
|---|---|---|---|---|
| 二进制/配置 | `ninfer_bench`，clean env（无 `NINFER_*`、无 recipe） | `ninfer` clean env q4native | `ninfer-serve`，console/default 统一 q4native C8 recipe + `NINFER_STATE_IMAGE_DEVICE_SLOTS=1` + state-profile dwell/quiet=0 + `--spec none --vision` | C1 (`--max-concurrency 1`) + best envs（`NINFER_HL_PIN_INCREMENTAL=1` 等） |
| 专家驻留 | **全部设备驻留**：`[tier-plan] weights=20013 MiB, ec_req=0, avail≈1635–1680, Host=0B`；`RoutedMoeParameters::stream==nullptr`（无 ExpertStream/host-leg） | 同左（clean-env q4native） | EC=12800 → **pool 12782.25 MiB / 17040 seats**；静态 host-leg：**13680 experts 在 host**（44.5% seats）；`[pivot] streams=40 pool=17040 host=13680` | EC16000 → pool 21240 seats / host 9480（ncu §162：sysmem 读仅 1.3%，冷专家在 host） |
| host-leg/CPU half | 无 | 无 | `host_leg_decode(1)=true`（`STATIC_PLACEMENT=1`+profile→`HOST_STATIC_SEATS=1`+`HOST_FULL_PIN=1`+`HOST_LEG_GRAPH=1`）；decode 走 resident host-leg 形式 `routed_swiglu(ExpertSubset{})`，host 专家经 **mapped host alias（UVA/PCIe）** 由 GPU kernel 直读；**无 CPU half** | 同左 |
| QSA | `--max-ctx 8192`（< streamed 阈值 131072）⇒ **非 streamed** paged QSA + `--kv-dtype fp8` | 4K 非 streamed | **streamed**：`[qsa-stream] layers=10 blocks_per_row=65536 n_slots=32768(index 1320 MiB) window 131072 host_tiered=1 host_total=21760 MiB slots_total=680 MiB index_total=1320 MiB pinned window 2720 MiB backing=file`；rk4v4；KV 真实数据在 QsaStream host tier，paged plane 是 dummy | streamed，slots 65536 / window 524288，Device index（index≈165 MiB） |
| KV / 图 | kv capacity 8192 → logical==resident，非 tiered；**ordinary decode 整步图捕获**（`decode_path=cuda_graph`） | 整步图 | Automatic+streamed → `strides.resident_cap_page_groups=min_main` → `kv_req=20 MiB`（4096 页？按 loop 行），logical >> resident → `kv_host_residency_active=true` → **`[graph] skipped: KV residency may need a Host fetch inside the step`** → eager | C1 无 LOOP autoload 时代 logical==resident，图捕获；`host_submit 0.38–0.51 ms` |
| LOOP adapter | 185 测于 LOOP autoload 默认化之前；当前默认会从 `R:\model\loop\qwen4_35b_a3b` 自动发现 | 无 | **自动发现**：`[loop] auto-discovered ... stock T=1 bypass, default depth T=1, capacity T=2`；`[graph] capture schedule: loop_loaded=1 bypass=1 active=0 loop_T=1 capacity_T=2`。T=2 容量保留第二 StateImage/KV 表行/QSA 两行；T=1 bypass 仍被 KV residency 挡图（`model_instance.cpp:3498-3503` 注释） | 无（Dec 20 前） |
| 内存 | 权重 20013 MiB；无 state/vision/host-tier | 类似 | `fixed=3558`（weights 2413、workspace_graphs 1083、state 61），`ec_req=12800`，runtime free≈2538 MiB；QSA streamed device 1815.5 MiB；`[host] arena 19000 MiB` pinned | `fixed=3463`（C1 3env 臂，weights 2413、workspace_graphs 988、state 61）；EC14900；free≈2040–2298 |
| decode 结果 | tg128 **185 t/s（5.4 ms/token）**；pp4096 11.3k | 4K decode 148 | 短 greedy 42/128 **66.5 / 57.8**（另 68.1/58.6、66.8/57.1 噪声内） | 262K prompt decode **133.6–137.2**（`gpu_span≈7.36 ms`，host_submit 0.38–0.51 ms） |

> LOOP 对 8K bench 的影响（`qwen4-stock-decode-loop-autoload.md` §3）：无 LOOP 160.6–183.9；显式
> `NINFER_LOOP_AUTOLOAD=1` 132.9–173.5；T=2 几何把 sequence/KV 从 151.6/85.6 抬到 237.2/171.3 MiB。
> 262K T=1 bypass 下 LOOP 让 KV residency 永远生效（连 C1 也 `kv_req=20`、`[graph] skipped`），
> 这是 §184 之后新出现的差异之一；`NINFER_LOOP_AUTOLOAD=0` 在 round18 尚未测。

---

## 3. 13 ms GPU 与 10.5 ms host 的可量化归因

### 3.1 round18 各臂实测（全部来自 lead 的 `runs_round18/<arm>/serve.log`）

| 臂 | 关键配置（pool MiB / seats / host seats；QSA） | decode short_a / short_b | host_submit | gpu_span（8 轮窗） | 备注 |
|---|---|---|---|---|---|
| `s1_nospec_short` | C8 recipe state=1；EC12800，pool 12782.25=17040，host 13680；QSA 32768/131072；fixed 3558，free 2538 | **66.5 / 57.8** | 10.5–11.0 ms | 13.3（典型 13–15，偶发 20–30） | 默认基线；`[layer] 0.25 ms/layer (0.07+0.18)`、`[mixer] ple_apply 0.000 attn 0.050 post 0.017` |
| `s1_nospec_short_inc` | 同上 + task-98 增量 pin | 66.8 / 57.1 | 11.1–11.7 | 13.9 | 噪声内，task-98 无收益（符合预期，pin 非瓶颈） |
| `s1_nospec_hl_layer_graph` | 同上 + `HOST_LEG_LAYER_GRAPH=1` | 68.1 / 58.6 | 10.5 | 12.8 | +1–2%，只省 FFN host 组装 |
| `s1_nospec_ec160` | `EC=16000`、`STATE_PROFILE_QSA=0`；pool **15977.25=21240**，host 9480；QSA 2048–4096/32768；free 1323 | **79.2 / 68.6** | 10.6–11.1 | **11.9–12.3** | prefill 210–228（vs 152–162）；EC 是有效杠杆 |
| `c1_nospec_3env_short` | `--max-concurrency 1`，C1 recipe：EC14900 pool 14800.5=19680，host 11040；QSA 65536/131072；fixed 3463，free 2040；+ 3 token_fast env | **75.1 / 62.7** | 10.3–10.5 | 12.5–12.6 | 静态 host-leg/profile 齐全；图仍被 KV residency 跳过 |
| `c1_nospec_short` | 同上但无 3 env；QSA auto=52023 | 33.6 / 25.9 | **49.8–54.4** | 49.8–55.6 | **host 节拍离群**（wait 0.3–1.8）；非 recipe 稳定性质，见 §0.7 |
| `s1_nospec_nohr_short` | C8 state=1 + `KV_NO_HOST_RESIDENCY=1`；kv_req=0、fixed 3741、free 3404；**整步图捕获** | **61.1 / 42.7** | **2.0–2.8** | 12.7–18.6（典型 13–16） | 图体本身就是 ~14–15 ms；比 eager 更慢（该 run 噪声/图体） |
| `s1_nospec_nohr_nograph` | 同上 + `--no-cuda-graph`；QSA 4096/32768 | 67.7 / 58.4 | 10.3 | 13.1–15.0 | 与默认相同 → 图/几何不是 13 ms 的来源 |
| `s1_nospec_nohostleg` | `NINFER_HOST_LEG=0`（动态 split + CPU half） | 49.7 / 44.5 | 17.9–18.2 | 18.1–18.5 | `[layer] 0.88 ms/layer (mixer 0.06 + ffn 0.82)`；host+GPU 都更慢 |
| `s1_nospec_qsaop` | 默认 + `NINFER_QSA_OP_TIMING=1` | 61.0 / 53.2（仪器同步抬高） | 14.1–16.0 | 14.4–16.4 | 每层 `[qsa-t]` GPU ≈0.10 ms（见 §3.2） |

> 注：同一 run 内 req#2→#3 同为 128 输出、同一 prompt 类，decode 从 66.5→57.8（−13%）；`[stage]`
> 窗中偶发 20–30 ms 尖峰（各臂都有，包括图臂）。**<10% 的 A/B 差异不可信**，需重复/看分布；
> 这也解释了 C1 两臂的极端差异不应直接归因给三个 env。

### 3.2 GPU 13.3 ms 的去向（实测 + 定量约束）

1. **QSA streamed 注意力（10 层）≈1.0–1.2 ms**：`[qsa-t]` 每层 `gpu total=0.07–0.25 ms`（典型 0.10；gqa 0.03–0.21），
   10 层合计约 1.0 ms（42-token 上下文，visible_blocks=12）。长上下文会更高，但短 greedy 不是它。
2. **host-leg 专家读（mapped host alias）≈1–2 ms**：
   - 每 token 路由专家权重 ≈ 8/256 × 17.18 GiB = **0.537 GiB ≈ 577 MB**（8 experts/层 ×40 层；
     q4native 专家总 17.18 GiB，`strata-port-audit.md:851`；每层 3 个 matrix bank，120 banks/30720 seats）。
   - 若路由落到 host 的比例为 f，则 PCIe 时间 ≈ 577 MB·f / 25 GB/s ≈ **23·f ms**（f=0.1→2.3 ms）。
   - EC12800 时 host seat 占 44.5%（static seats 13680/30720）；但 profile 把热专家排在 pool 里，
     实际路由到 host 的比例远低于 seat 比例。实测 EC12800→EC16000 只省 1.4 ms（13.3→11.9），
     C1 EC14900（host 11040，36%）gpu 12.5 ms，与 EC16000 差 0.6 ms。⇒ **host-alias 读最多贡献 ~1–2 ms**，
     不是 13 ms 的主体，也解释了为什么 §162 ncu 里 sysmem 读只占 1.3%（冷专家被放到 host）。
3. **剩余 ~10–11 ms 是非 QSA 的 GPU 步体**：MoE routed_swiglu（device 部分）+ shared expert Q8 +
   LM head Q5 + 稠密 linear（GDN 的 qkvz/out、QSA 的 q/k/v/o 投影、PLE、HC mix/norm、GDN 递推）。
   bench（全设备驻留、非 streamed）这一整套是 **5.4 ms**；§184（Dec20，EC16000、图、262K prompt）
   这一整套 + QSA 总共 **7.36 ms**。当前 build 即使 EC16000、短上下文也要 11.9 ms ⇒ 有约
   **+4.5 ms 的代码生成期 GPU 步体回归**，与 EC/QSA/KV 几何无关（QSA slots/window A/B 与 no-graph 均已排除：
   `qwen4-stock-decode-loop-autoload.md:308-315`、`s1_nospec_nohr_nograph`）。
4. 当前 build 的 `[layer]`/host 侧只给 host 去向：mixer 0.07 ms/层（attn 0.05 + post 0.018 + ple 0），
   ffn 0.18 ms/层；QSA host-prepare 短 ctx 0.023 ms/层（`s1_nospec_short` 154 条 sum 3.53 ms / 154 ≈0.023）。
   host 10.5 ms 是 40 层逐 op 提交成本，**不是 GPU 时间**；整步图（host 2 ms）没有带来提速，因为
   GPU 13–15 ms 才是瓶颈。

### 3.3 host 10.5 ms 的组成（可量化）

- 40 层 × (mixer 0.07 + ffn 0.18) ≈ **10.0 ms** = host_submit（`[layer]`，默认臂）。
  - mixer 0.07 ms/层：attention/GDN 投影等 host 提交；QSA 层的 prepare+indexer+GQA+tail host 调用 ≈0.11 ms/层
    （`[qsa-t] host`，10 层 ≈1.1 ms/token，其中 pin+prepare 短 ctx 仅 0.023 ms/层）。
  - ffn 0.18 ms/层：`routed_swiglu` host 侧构造（40 层）+ 共享专家 + epilogue。
- `NINFER_HOST_LEG_LAYER_GRAPH=1` 只把 ffn 的 `routed_swiglu` host 构造换成层图重放 → 端到端 +1–2%；
  `HOST_LEG=0`（动态 split）host 0.82 ms/层（ffn）→ 18 ms。
- **结论**：host 10.5 ms 可被整步图/层图降到 2 ms 左右，但 GPU 13 ms 不变时 decode 仍 ~70（图臂 61/42.7 甚至更慢）。
  因此 host 侧改进（KV guard 解除、pin、层图）是**必要但不充分**；≥130 必须先处理 GPU 步体。

### 3.4 历史回归窗口（Dec 20 → now）候选

`git log b785e264c..HEAD` 触及 GPU decode 路径的提交（节选）：
`158cfbb2c`（console 自动加载 LOOP，随后 `b0907668c` 恢复 stock graph decode/auto KV capture）、
`ea609666e`（state 驱动 QSA active rows/窗口，Dec28）、`e1aeb6697`（QSA16K 默认/EC headroom，Dec26）、
`9c9ad10e5`（QSA demand plan，Dec27）、`bccedac6a`（262K/C8+1M auto KV capacity 与三 tier KV closure，Dec31）、
`cbbd96385`/`a91bb9083`/`07b3f2df4`/`965ab26f8`/`24470494a`（tier closeout：QSA A7、sparse_gqa_launch、
kv_stream/prepare 等）、`8387555ad`（Tree-16 GDN/PLE per-node、HC 2560-wide、linear.cpp）、
`190151e50`（Tree-16 default ON、**wide default ON**）、`54c1c42bd`（ple_layer.cpp）、
`2755e2201`/`29b0623de`（loop T>=2 text.cpp）、`3c2fbba66`（Windows timer tick stream wait）、
`fb2baf57b`（logging 门控）。

- QSA 相关提交（`cbbd96385`、`a91bb9083` 等）**不可能解释 +4.5 ms**，因为实测 QSA 全层仅 ≈1 ms。
- 重点嫌疑：**dense/GDN/PLE/HC/MoE 一侧的默认路径变化**（`linear.cpp` 的 wide 路径 / `ple_layer.cpp` /
  `text.cpp` 的 loop/PLE 调度 / `ffn.cpp` 的 host-leg 与 shared expert / LOOP T=2 容量对
  active-table/workspace 的影响）。必须用 §4 P0 的逐层 GPU 与 kernel 时间定位，不能继续靠猜。
- 已排除（本轮/前轮 A/B）：QSA stream slots/window（65536/524288 vs 32768/131072 无改善）、
  `--no-cuda-graph` vs 图（20.62 vs 20.56 ms，`qwen4-stock-decode-loop-autoload.md:248-255`；
  本轮 nohr 图 13–16 vs nohr 无图 13–15）、QSA pin 增量（task-98 66.8 vs 66.5）、
  `HOST_LEG_LAYER_GRAPH`（+1–2%）、KV dummy residency（no-hr 只降 host）、
  3 个 token_fast env（T=1 无效果；C1 两臂差异不能归因给它们）。

### 3.5 QSA index 平面按满表分配（新发现，内存侧）

- `qsa_stream_runtime.cpp:704-716`：`index_total_mib = indexed_layers × n_blocks × 132 B / 1 MiB`
  （`index_bits != 0` 时 q8/fp8；否则 256 B）。`n_blocks = table_rows × blocks_per_row`（同文件 L327-337），
  `table_rows = max_concurrency × loop_capacity`（C8 + LOOP T=2 ⇒ 16），`blocks_per_row=65536`（262K/4）。
- round18 实测 `[qsa-stream] layers=10 blocks_per_row=65536 n_blocks=1048576 n_slots=... index_total_mib=1320.0`
  （C8 state=1 各臂）；C1（table_rows=2，`n_blocks=131072`）`index_total_mib=165.0`（round13：
  `[qsa-stream] ... n_blocks=131072 n_slots=51678 ... index_total_mib=165.0`）。
- state=1 时只用到 2 行（`qsa_active_table_rows(table_rows=16, loop_capacity=2, active=1)` → rows=2），
  却按 16 行分配 index plane ⇒ **多占 1320−165 = 1155 MiB VRAM**。它直接使 C8 state=1 只能选 EC12800
  （free 2538 MiB）而不能像 C1/历史那样 EC14900/16000。
- 代码建议（另开 task）：QSA index plane 按 **active rows（state lanes × loop passes）** 分配，
  并挂到 state-profile QSA resize 事务上（与 slots/window 同一 idle 同步点，注意 captured 路径指针稳定/
  需要 recapture 或保持旧缓冲直到 swap）；若必须保持满表，至少让 C8 state=1 near 场景按 active rows
  申请并在 state grow 时重建。预期：state=1 释放 ~1.15 GiB → 同 free 下 EC 可抬到 ~13900–14500，
  即 §3.1 EC12800→16000 的一半左右收益（+0.7–1 ms GPU 及更长上下文 headroom），**仍不足以单独到 130**。
- 另：C1 的 `n_slots` auto solver 在 52023/65536 之间随启动时空闲显存漂移（`c1_nospec_short` 52023（1079.6 MiB）
  vs `c1_nospec_3env_short` 65536（1360 MiB）），A/B 必须显式 `NINFER_QSA_STREAM_SLOTS` 固定；
  C8 state=1 state-profile growth 后固定 32768/131072。

---

## 4. 可落地 A/B 与代码清单（按收益/风险排序）

### P0 诊断（不改默认；一次 quiet GPU 会话；只在 `--spec none` 短 greedy 42/128 上）

| ID | 命令/环境 | 看什么 | 目的 |
|---|---|---|---|
| D1 | `NINFER_KV_NO_HOST_RESIDENCY=1 NINFER_LAYER_GPU=1 NINFER_DECODE_GPU_GRAPH=1 NINFER_GRAPH_TRACE=1` + `NINFER_STAGE_TIMING=1`（默认 C8 state=1） | `[layer-gpu] total=... ms` 及 `layer=0..39 gpu=... ms`（`text.cpp:4378-4391`、`decode_graph.cpp:301-326`，24 次重放后打印） | 把 13–15 ms 拆到每层；对比 QSA 层（10）与 GDN 层（30），FFN/MoE vs mixer 的占比 |
| D2 | 在 D1 配置上逐个 `NINFER_SKIP_FFN=1` / `NINFER_SKIP_MIXER=1` / `NINFER_SKIP_QSA=1` / `NINFER_SKIP_GDN=1` / `NINFER_SKIP_HC=1`（`text.cpp:4604-4611`、L4815-4818，decode 诊断） | 各臂 `gpu_span`/decode 的下降量 | 直接测 FFN、mixer、QSA、GDN、HC 的 GPU 份额（差分） |
| D3 | `NINFER_QSA_OP_TIMING=1`（已测短 ctx ≈1.0 ms/token；108K 长上下文再测一次） | `[qsa-t]` gpu prep/idx/gqa/tail | 确认长上下文 QSA 占比（短 ctx 已排除主因） |
| D4 | `nsys profile -t cuda --cuda-graph-trace=node` 对 D1 图臂 32-token decode；kernel 汇总按族（routed token_gate_up/token_down、shared q8 gemv、q5 LM head、GDN q8、hc mix/norm、bf16 gemv、q8 simt、QSA kernels） | 每族 ms/token、inst/token | 与 bench 185 的 5.4 ms / §184 的 7.36 ms 逐族对照，定位 +4.5 ms 回归落在哪一族 |
| D5 | 同 D1 跑 `ncu --kernel-name regex:token_gate_up --launch-count 40 --cache-control none --clock-control none`，看 `lts__t_sectors_aperture_sysmem_op_read` / `lts__t_sectors_op_read`（`qwen4-qsa-sparse-greedy` §162 方法） | sysmem 读占比 | 量化 EC12800 下 host-alias 路由占比（`HOST_ROUTE_PROBE` 对 q4native 无效） |
| D6 | 记录 `nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu,utilization.gpu --format=csv -l 1`（跑 2 次短臂） | SM 时钟/功耗/温度/利用率 | 排除时钟/热/WDDM 干扰；同一臂 req#2→#3 掉 13% 需解释 |

### P1 配置 A/B（不改码；每臂重复 ≥2 次、顺序轮换；固定 `NINFER_EXPERT_PROFILE=R:\.temp\qsa_stream\q4_expert_profile.bin`）

| ID | 改动（相对默认 `s1_nospec_short`） | 预期 | 风险/注意 |
|---|---|---|---|
| A1 | `NINFER_EXPERT_CACHE_MB=16000`（实测 79.2/68.6，gpu 11.9）+ `NINFER_STATE_PROFILE_QSA=0`（free 1323）；可试 15200/15600 | +15–20% decode（已验证）；每 +1 GiB EC ≈ −0.4–0.5 ms gpu（本机 EC12800→16000 −1.4 ms） | free≥~1000 才安全；EC16000 时 WDDM 边缘（free 1323，运行时可能降）；不要叠 `--vision` 冷启动 |
| A2 | 真 C1：`--max-concurrency 1` + 显式 3 token_fast env（或不用）+ profile；`NINFER_QSA_STREAM_SLOTS` 固定 65536 或 32768（避免 auto 52023/65536 漂移）；EC14900 → 可试 15600/16000 | 实测 75.1/62.7（gpu 12.5–12.9）；EC↑ 后 ~82–88 | 图仍被 KV guard 跳过；prefill 变快（172–184 vs 152–162）；C1 两臂 26–34 需复测排除离群 |
| A3 | **A2 + `NINFER_LOOP_AUTOLOAD=0`**（去掉 T=2 容量：第二 StateImage/KV 表行/QSA 两行；`[graph]` 应变成 `ordinary family captured` + `host-leg allowance`） | host_submit 10.4→~0.5–2 ms；若 GPU 步体回归只来自 LOOP/T=2 或图路径，decode 可回到 §184 的 ~135；否则仍 ~80–90（GPU 11.9–12.9 不变） | **本轮未测、最值得测**；检查 `[graph] ordinary family captured`、`[hl-graph]`、`[tier-plan] kv_req`；C1 无 LOOP 是 §184 的原配置；输出 hash 需门禁 |
| A4 | 默认 C8 state=1 + `NINFER_LOOP_AUTOLOAD=0`（保留 8 lane KV 逻辑容量 → KV guard 仍跳过图，只省内存/去 T=2） | 预期小（free↑）；作 A3 的对照 | 同 A3 |
| A5 | `NINFER_QSA_STREAM_SLOTS=65536`（或 32768）+ `NINFER_QSA_HOST_TIER_WINDOW=131072` 固定，在 A1/A2 同 EC 下对照 | 短 ctx 应无差异（visible=12 blocks；§3.4 已排除）；只用于排除几何不确定性 | 长上下文才可能不同；65536 slots 多 680 MiB，注意 free |
| A6 | `NINFER_HOST_LEG=0` 或 `NINFER_HOST_STATIC_SEATS=0`（动态 split + CPU half） | 已测更差：49.7/44.5（host 18 ms、gpu 18.5、`[layer] 0.88 ms/layer ffn 0.82`）；仅作反证 | 不要用于默认；说明 host-leg 静态分区本身是正收益 |
| A7 | `NINFER_HOST_LEG_LAYER_GRAPH=1`（已测 68.1/58.6，+1–2%）、`NINFER_LAYER_GRAPH=0` | 仅 host 侧小收益；GPU 13 ms 不变 | host 不是节奏器 |
| A8 | `NINFER_PLE_PREFETCH=1`（recipe 默认置 0，`controller_recipe.h:590`；PLE 11.5 GiB 在 host，page cache/row_reader 路径）、`NINFER_TIER_PLE=0` 对照 | 若 PLE 行读在 GPU 侧等缺页，可省若干 ms；否则噪声 | 低风险；与 §184 配置差异之一（需核对 §184 当时 env） |
| A9 | `NINFER_QSA_INDEX_LEAF_HOST=1` + `NINFER_QSA_INDEX_COARSE_HOST=1`（把 1320 MiB index 挪到 mapped host；短 ctx visible 12 → PCIe 索引读很小）→ 释放 VRAM 可把 EC 提到 ~14000–14500 | 短 ctx 可能净赚（EC↑ + 少占 VRAM）；长 ctx（108K 27K blocks → 每层 3.6 MB 索引经 PCIe）预计变慢 | 仅诊断短场景的“内存换 EC”上限；长上下文/DFlash2 不要默认 |
| A10 | `NINFER_KV_NO_HOST_RESIDENCY=1`（图捕获；已测 61.1/42.7 更慢）与默认对照（D1 也用） | 只证明 host 10.5→2 ms 不是瓶颈；图体 13–15 仍不达标 | 不要作为默认（对真 paged-KV 场景全局放行 KV 有风险）；正式修法见 C2 |
| A11 | 去掉 `--vision`；或换用非 abliterated 模型（`R:\model\qwen4_35b_a3b_q4native`）同样短臂 | 排除 vision 对 workspace/显存与模型差异的影响 | 历史 §184 无 vision；但 decode 内核不应受 vision 影响，预期噪声 |
| A12 | `NINFER_CPU_DOORBELL=0 NINFER_CPU_DOORBELL_GRAPH=0`（图臂，`layer_capture.h:16-19` 默认 enabled；`decode.cpp:842-863`、`ffn.cpp:3353+`） | 图臂每 replay 会 `refresh_split_placement`（host 2 ms 内）；关掉验证图体是否被 doorbell 路径改写/拖慢 | 仅图臂有效（eager 不进入）；低风险 |

### P2 代码改动（另开 task；按对 ≥130 的必要性排序）

1. **定位并修 GPU 步体回归（最高优先，决定性）**：从 D1/D2/D4 结果决定。若某族（如 shared Q8/Q5/dense/GDN/PLE）
   回到 §184 水平，再评估 `NINFER_LOOP_AUTOLOAD=0`/LOOP/T=2 与 wide 默认（`190151e50`）/linear/Ple 提交是否元凶。
   在修好前，任何参数/图/EC 组合上限约 80–90 tok/s；要以 A3 作为“图但不是瓶颈”的验证臂。
2. **QSA index 平面按 active rows 分配/state-profile resize**（§3.5）：state=1 释放 1.15 GiB；
   目标：C8 state=1 同 free 下 EC 至少 14900（或 free +1.15 GiB），并改善长上下文/WDDM 余量。
   注意 captured 路径缓冲区指针稳定与 resize 同步点（复用 state-profile QSA resize 事务，空闲时执行并 recapture）。
3. **KV host-residency 对 dummy-only paged 平面不设 cap（task-97 §3.2 的正式版）**：
   `model_instance.cpp:7952-7985` 对 streamed QSA 且 `indexed_attention_layers==full_attention_layers`
   （真实 KV 全在 QSA host tier，paged plane 仅 dummy）不设 `resident_cap_page_groups`（或加显式 env），
   使 C8 state=1 无需 `KV_NO_HOST_RESIDENCY`（避免全驻留 dummy 的 +~81–163 MiB 代价）即可整步图捕获。
   收益：host_submit 10.5→~2 ms；但 GPU 13 ms 不变时不会超过 ~70–75 tok/s（图臂实测甚至更慢），
   因此它是 DFlash2/MTP 等 host-bound 路径的修复，不是 no-spec ≥130 的主杠杆。**不要用全局
   `NINFER_KV_NO_HOST_RESIDENCY=1` 当默认**（真 paged-KV 场景有风险）。
4. **controller_recipe 的 `token_fast` gate（低优先）**：`controller_recipe.h:402` 为 `concurrency>=2`，
   C1 不发射 3 个 token_fast env；§184 已证明 T=1 无效果，仅为卫生和未来 T>1 可考虑。**不要**为它
   改默认配方后再跑 26–34 的臂当验证。
5. **QSA host-tier / streamed**：短 ctx 已排除；长上下文（108K/262K）的 QSA GPU 占比用 D3 在长臂复核；
   若长上下文 GPU 也成瓶颈，再考虑 index/slots/window 与 demand 路径（task-97/98 已有 host 侧 pin 优化）。

---

## 5. 未决 / 局限

- 本任务未跑 GPU，所有 GPU 归因来自 lead round18 日志与历史文档；EC12800→16000 的 1.4 ms 差值含
  QSA_STATE_PROFILE=0（slots 32768/131072 → 2048–4096/32768）与时钟/窗口波动，A1 应分两项单独 A/B。
- 13–15 ms GPU 步体中约 10–11 ms 的非 QSA 部分未定位到具体 kernel 族（D1/D2/D4 是答案）；
  +4.5 ms 回归的候选提交列表来自 git 路径 churn，不是已证因果。
- C1 两臂（33.6/25.9 vs 75.1/62.7）需复测；若 3 env 差异可重复，它一定不是通过 kernel FAST 生效
  （T=1 不走 FAST），需另查 env 是否改动了别的路径/内存布局（当前日志未见差异，倾向 host 争用离群）。
- 历史 §184 是 262K prompt、Dec20 build、无 LOOP autoload；bench 185 更早。把它们当“同类可达到的上界”，
  不是同 build 的受控门禁。
- 输出 hash/数值门禁：A3/A4（LOOP off）与 A1/A2（EC/QSA 几何变化）都应带 24-id/短 greedy hash
  验证（T=1 bypass 输出应与 stock 相同；LOOP off 也是 stock 语义）。
