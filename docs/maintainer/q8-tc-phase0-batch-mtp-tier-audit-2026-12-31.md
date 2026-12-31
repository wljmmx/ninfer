# Q8 TC Phase 0 与 batch-MTP C2/C4 三层内存实测准备（task-32，2026-12-31）

状态：只读设计与可执行测量脚本，**未运行 GPU/未构建/未改任何默认/未提交**。新增仅：
`docs/maintainer/q8-tc-phase0-batch-mtp-tier-audit-2026-12-31.md` 与 `bench/tier_audit/`（测量/解析脚本与一个 standalone microbench 源）。
ninfer 工作仓：`H:\repo-current`，评估时 `HEAD 27f7ba00d`；Strata 参考：`03bfd7fa6`（v0.2.47）。

前置阅读：`three-tier-memory-design-2026-12-31.md`、`strata-0-2-47-q8-tc-dflash2-eval.md`、
`strata-s45-batch-mtp-analysis.md`、`qwen4-c8-1m-auto-three-tier-kv-2026-12-31.md`、
`kv-spill-legacy-three-tier-2026-12-31.md`、`unified-controller-recipe.md`。

## 0. 结论（TL;DR）

1. **Q8 TC 的 4–6 人日 opt-in exact v2：当前不批准，先做 Phase 0（约 0.5–1 人日）。**
   结构上有一个真实候选靶面：Qwen4 目标 Q8 权重是 `Q8_G32_FP16`（已有 BF16 TC，`q8_a16_mma.cuh`），
   但 MTP sidecar 的 8 个稠密矩阵是 raw `GGML_Q8_0`，经 `ops::linear` 的 dense 路径**全 T 走 SIMT**
   （见 `strata-0-2-47-q8-tc-dflash2-eval.md` §2.1 与 `ggml_linear.cu:1126-1140,1189-1334,1407-1453`）。
   MTP 宽帧下这些矩阵的列宽不是固定 1：alignment block 的 T 为 `(k+1)*batch`，AR step 的 T 为 `batch`
   （见 §1.3）；C8 下会出现 T=16/32/64 与 T=8，正好覆盖 exact v2（T=5..16）和 op m16n8k32（T=17..64）
   的一部分。若 Phase 0 实测 qtype24 的调用/MAC 占比与 SIMT 基线明显，exact v2 的 4–6 人日才可能划算；
   若 `--spec none` 下无 qtype24 dense 调用、MTP 不是 live、或 T≤4 占比高（exact v2 不覆盖），则应归档不排期。
   **不因“技术上能做”直接投入，也不能在没有 T 分布数据前宣称收益。**
2. **batch-MTP C2/C4 已天然是“每 lane 批量 draft”，不需要移植 S4.5 的 per-slot drafter。**
   真正待测的是 `--spec none` vs `--spec mtp --draft-tokens 1/3/7` 在 C2/C4 的净收益和层级占用；
   C2/C4 的 MTP 额外 KV 仅 `max_concurrency*ceil((k-1)/64)` 页（k1 为 0 页，k3/k7 每 lane 1 页/pass），
   成本主要是固定 MTP resident experts、图捕获和 per-lane StateImage/QSA/KV。
3. **源码可推导的 per-lane 层级失配（待 Phase 0/脚本证实）：**
   - **C2/C4 的 QSA pinned host window 与 lane 数反向**：262K、C=2/4 时 `n_blocks` 为 131072/262144
     （≤262144），`qsa_host_tier_window_cap` 回到 131072 blocks；QSA pinned window 为
     `131072×2176×10 ≈ 2720 MiB`（C2 全表、C4 半表），而 C8 262K 的 `n_blocks=524288`、窗口 cap 32768，
     pinned window 仅 `680 MiB`。按 lane 计 C2≈1360 MiB/lane、C4≈680 MiB/lane、C8≈85 MiB/lane；
     C2/C4 在 RAM 层远更“重”，C8 在 SSD 层远更“重”（见 §3.4）。
   - **C4 的 StateImage 基础槽仍是 state1**（C1/C2/C4 near 都是 state1 动态 grow；C8 near 预置 state8/8）。
     4-lane 并发突发时 C4 可能重复 task-43 的 `[state-slot-major] admission-pre grow deferred` 行为，
     使有效并发跌破 4；C2 风险较小但不能排除 grow 失败。
   - **QSA device slots 不按 lane 线性**：C2 没有显式 `NINFER_QSA_STREAM_SLOTS`，从历史默认 32768 起，
     由 task-28 的 budget-aware 逻辑在 VRAM 预算内可升到 `visible_need=65536`（即 C2 可能 32768–65536，
     16K–32K/lane；`qsa_tier_policy.h:171-220`、`qsa_stream_runtime.cpp:300-340`）；C4 由 q4native recipe
     锁定 16384（4K/lane）；C8 vision true-8 near=16384（2K/lane，非 vision C8=8192=1K/lane）。
     C2 的 slots 可能显著宽于 C4/C8，C4 的 4K/lane 在 262K 长上下文可能偏紧；实际
     `slots_source`/`slots_cover_visible`/`slot_misses`/demand 由脚本抓取。
   - **EC 每 lane 不一**：C2 near EC14900（7450/lane）、C4 near EC14000（3500/lane）、C8 near EC12800
     （1600/lane；live trim 后约 12224）。C4 的 EC 低于 C2 近一半但高于 C8；是否为 WDDM headroom
     的合理取舍，要看 free 最低值与 WDDM 计数，不能先验改默认。
   - **SSD 每 lane 相同但绝对量不同**：QSA backing 逻辑容量 `n_blocks×2176×10`：C2≈2720 MiB、
     C4≈5440 MiB、C8≈10880 MiB（C8+1M 才是 42.5 GiB）。当前 NTFS 上创建即 SetLength 占盘；
     C2/C4 的每 lane 盘占用与 C8 相同（≈1360 MiB/lane），但 C2/C4 同时把 100%/50% 的同一数据 pin 在
     RAM 窗口里（“RAM 重 + SSD 也整份占盘”），C8 只 pin 6.25%。这是统一 `TierBudgetPlan` 应解决的典型失配。
4. **先测 C2 再测 C4；不默认改任何阈值/预算，不把 MTP 自动策略放进 `controller_recipe.h`。**
   若 P0 显示 C2/C4 的 k1/k3 在逐位一致、无 WDDM 的前提下有稳定 ≥5% 净收益，再考虑 opt-in 的
   窄帧/StateImage 预置/窗口重配；C4+k7 通常无 Round graph 覆盖（seat capacity），不要用 C4+k7 单独下结论。

## 1. 已核实的测量面与代码依据

### 1.1 三层遥测在当前 HEAD 的实际可用字段

- **`GET /control/state` 已包含 `tiers`**：`src/serve/control.cpp:458-543` 输出
  `vram {used_mib, free_mib, target_free_mib, reserve_mib, expert_pool_mib, kv_device_mib,
  qsa_slots, qsa_slot_mib, state_images_mib, workspace_mib, graphs_mib}`、
  `ram {expert_arena_mib, expert_pinned_mib, expert_pageable_mib, host_kv_mib, host_kv_used_mib,
  qsa_window_mib, qsa_slot_table_mib, qsa_index_host_mib, state_host_mib, staging_mib}`、
  `ssd {dir, free_mib, headroom_mib, qsa_capacity_mib, qsa_allocated_mib, qsa_written_mib,
  spill_capacity_mib, spill_allocated_mib, spill_written_mib, stale_files}`、
  `policy` 与 `counters`（`control.cpp:520-570`；`/control/state` 注入在 `:654`）。
  **其中若干 SSD/RAM 字段当前可能为 null，并在 `tiers.unobserved` 列出**；脚本会原样保存
  `unobserved`，不把 null 当作 0。task-31/33/34 完成接线后同一脚本自动受益。
- **`/control/state` 其余层**：`runtime`（`configured/running/prefilling/decode_ready/waiting`、
  `state_image_active_base_slots/max_base_slots`、`expert_pool_mib`、`qsa_stream_enabled/slots/window_blocks`、
  `free_mib`、`wddm_active`；`control.cpp:431-455`）；`controller.wddm_governor`（`enabled, active,
  free_mib, pool_shrinks, recovery_pending, pool_restores, qsa_restores, graph_restores`；
  `control.cpp:420-428`）；`loop`（`loop_control_json`）。
- **serve 的 `--request-log-jsonl`**：`server_start` 含 `engine`（max_context/max_concurrency/
  speculative_backend/draft_window/proposal_head/context_cache 等）、`memory`（weights/sequence/workspace、
  kv_payload、host_context_capacity/occupied/reserved、host_state_occupied_slots、host_kv_occupied_bytes、
  cuda_graph 等）与 `environment`；`request_done` 含 `request.sampling.seed`、
  `result.generated_token_ids`、`result.prompt_tokens/completion_tokens`、
  `timings_seconds.{prepare,ttft,prefill,decode,total}`、`speculative.{backend,draft_window,rounds,
  drafted_tokens,accepted_tokens,fallback_steps,accepted_per_position}`、
  `engine_timing.decode.{host_exposed,device_wait,rounds}`（`src/serve/request_log.cpp:526-640,656-705`）。
  脚本用 `generated_token_ids` 生成跨臂可比的 greedy hash（不依赖文本解码）。
- **stderr 日志**（脚本原样归档并抽取）：`[tier-plan]`/`[plan] device|host|ssd`（`src/core/tier_plan.h:214-260`
  的 `TierPlan::report`；`[tier-plan] ssd` 来自 task-34 策略）；`[qsa-tier-plan] mode= slots= slots_source=
  slots_cover_visible= window= window_source= window_mib= ...`（`qsa_stream_runtime.cpp:341-355`）；
  `[qsa-stream] layers= blocks_per_row= n_blocks= n_slots= block_bytes= host_tiered= host_total_mib=
  slots_total_mib= index_total_mib=`（`:488-500`）；`[qsa-stream] host_tier ... pinned_window_mib=...
  pinned_host_total_mib=... backing=...`（`:550-556`）；`[qsa-tier] backing ... bytes=... MiB free_before=...`
  （`kv_stream_host_tier.cpp:255`）；`[host-kv] extents= pinned= budget=`（`program_impl.cpp:533`）；
  `[spill] auto capacity=...` / `[spill] opened...`（`kv-spill` 文档）；`[state-slot-major] ...`、
  `[wddm-governor] ...`、`[recipe] ...`、`[defaults] ...`。
- **OS 快照**：`scripts` 在启动前/ready/结束用 `nvidia-smi` 取显存 used/free/clock/power，
  用 `GlobalMemoryStatusEx`（Windows）取物理/commit 可用，`shutil.disk_usage` 取卷 free，
  并扫描 `%TEMP%`/`NINFER_QSA_HOST_TIER_DIR`/`NINFER_KV_SPILL_DIR`/`NINFER_TIER_SSD_DIR` 下的
  `ninfer_qsa_tier_*.bin`、`ninfer-kv-spill*.bin` 实际文件大小。**不在主 decode 窗口内轮询 nvidia-smi**
  以免扰动吞吐；主窗口只轻量轮询 `/control/state`（默认 500 ms）。

### 1.2 Q8 TC Phase 0 的探针覆盖与限制

- `NINFER_NAN_PROBE=1` 在 `src/ops/linear/linear.cpp:90-95` 打印
  `[linear] qtype=%d n=%d k=%d T=%d policy=%d`，覆盖**所有 `ops::linear` 调用**（含 MTP 的
  q/k/g/v、fc、shared expert 若走 `ops::linear`、attention output 若走 `ops::linear`）。
  另有 `gdn_input_proj.cpp:881` 的同名探针，但格式不同，不计入 qtype 统计。
- **重要限制**：`linear_add`、`linear_swiglu`、`linear_pair`、`dynamic_grouped_conv` 等 fused Op
  不经过 `linear.cpp` 的打印；它们消费的 `GGML_Q8_0` dense 权重**不会出现在 `[linear]` 行里**。
  因此 `[linear] qtype=24` 的 calls/MAC 是 qtype24 dense 的**下界**，不是完整权重流量。
  MTP 的 `attn_output` 可能走 `ops::linear` 或 `linear_add`（`text.cpp:3607-3611`）、shared expert
  可能走 `ops::linear` 或 `linear_swiglu`（`ffn.cpp:4687-4706,6279-6335`），所以若 Phase 0 显示
  qtype24 只有少数调用，仍需结合 artifact 的 8 个 GGML_Q8_0 dense 矩阵和 Nsight/其他日志判断，
  不能断言“dense Q8_0 完全没用到”。脚本同时记录全部 `[linear]` qtype 分布与 qtype24 的
  N/K/T 明细；结论不得超出探针覆盖。
- 运行探针时 `NINFER_NAN_PROBE=1` 自身有诊断开销，故 **census 用 `--probe`，性能基线/对比用不带
  probe 的独立 arm**（`run_q8_phase0.py --mode both` 或手工分开）。

### 1.3 MTP 宽帧下 qtype24 dense 的列宽（源码推导）

`TextContext::mtp_forward_core` 将 `[hidden,width,batch]` 展平成 `T=width*batch` 给线性层
（`text.cpp:1760-1783` 的 `hidden_flat`/`tokens=ids.ne[0]*ids.ne[1]`）；`round_buffers.cpp:163-175`
令 `window_columns = window + 1`，alignment block 为 `{window_columns,batch}`；AR step 的
`previous_batch` 为 `{1,batch}`（`program/speculative/mtp.cpp:548-556`）。因此对每个 MTP round：

- **alignment block** 的 dense linear 列数 `T_align = (k+1)*batch`；
- **AR steps** 每步列数 `T_ar = batch`，步数为 `max(k-1,0)`（k1 无 AR；k3 两步；k7 六步；循环条件
  `for step + 1 < k`，`mtp.cpp:533-563`）。

由此得到的**预期 T 表**（不是实测；m=8 个 qtype24 dense 矩阵，每个矩阵每步调用一次）：

| arm | alignment T | AR step T × 步数 | 每矩阵每 round 的列 token 合计 | exact v2（5..16）覆盖哪些 | op（9..64）覆盖哪些 |
|---|---:|---|---:|---|---|
| C2 + k1 | 4 | 0 | 4 | 无（T=4 需 SoA dp4a） | 无（op mode1 最小 9） |
| C2 + k3 | 8 | 2 × 2 | 12 | alignment T=8（8/12 列） | 无（AR T=2） |
| C2 + k7 | 16 | 2 × 6 | 28 | alignment T=16（16/28） | 无（AR T=2） |
| C4 + k1 | 8 | 0 | 8 | alignment T=8（全部） | 无 |
| C4 + k3 | 16 | 4 × 2 | 24 | alignment T=16（16/24） | 无（AR T=4） |
| C4 + k7 | 32 | 4 × 6 | 56 | 无 | alignment T=32（32/56） |
| C8 + k1 | 16 | 0 | 16 | alignment T=16（全部） | 无 |
| C8 + k3 | 32 | 8 × 2 | 48 | AR T=8（16/48） | alignment T=32（32/48） |
| C8 + k7 | 64 | 8 × 6 | 112 | AR T=8（48/112） | alignment T=64（64/112） |

补充：k1 时 `ar_steps` 缓冲取 `max(k-1,1)=1` 但循环 `step+1<k` 不执行（`mtp.cpp:533`）；
C8 `T=8/16` 命中 exact v2，T=32/64 只能 op；C2/C4 的 AR T=2/4 完全不覆盖，若该 part 占比高，
exact v2 的收益会更低。**结论：若 C8/C4 MTP 是目标，Phase 1 exact v2 仅覆盖部分列工作量，
不能忽略 Phase 2 op；若只做 exact v2，C8 k7 的优势只剩 AR 的 48/112（约 43%）。**
表中的 op 指默认的 `STRATA_Q8_TC_OP_M16N8K32=1`（9..64）；若用 mode=2 可覆盖 1..64
（仍是 observable，非 exact），但会扩大风险/测试面，不改变 exact v2 的覆盖结论。
`--spec none` 不进入 MTP drafter，预期 qtype24 dense 调用为 0（除非目标文本路径另有 raw Q8_0）。

### 1.4 C2/C4/C8 的 recipe 默认（代码事实，非实测）

| 参数 | C1/C2 near | C4 near | C8 near | 依据 |
|---|---|---|---|---|
| EC | 14900 MiB | 14000 MiB | 12800 MiB（live trim 后约 12224） | `model_instance.cpp:3160-3170`；`qwen4-35b-abliterated...` 文档 |
| StateImage 基础槽 | 1（动态 grow） | 1（动态 grow） | 8（true-8 预置） | `model_instance.cpp:3160-3170,6369-6371`；`unified-controller-recipe.md` C8 true-8 |
| QSA stream slots | C1/C2 无显式 env：历史默认 32768，VRAM 预算可升到 `visible_need=65536`（C2 可能 32768–65536） | 16384（q4native C4/262k 专用，显式 env） | vision true-8 near 16384；非 vision 8192 | `qsa_tier_policy.h:171-220`；`qsa_stream_runtime.cpp:300-340`；`controller_recipe.h:200-209`；`model_instance.cpp:6313-6351` |
| QSA window cap | n_blocks≤262144 → 131072 | 131072 | n_blocks>262144 → 32768 | `controller_mode.h:245-278` |
| QSA pinned window（按几何计算） | C2：131072×2176×10 ≈2720 MiB | C4：同 2720 MiB | C8 262K：32768×2176×10 ≈680 MiB | `qsa_stream_runtime.cpp:529-556` 公式；实际以日志为准 |
| QSA backing 逻辑量（按几何） | C2：131072×2176×10 ≈2720 MiB | C4：≈5440 MiB | C8 262K：≈10880 MiB（C8+1M 才是 42.5 GiB） | `qsa_stream_runtime.cpp:281-291`；`kv-spill` 文档 |
| 每 lane EC | ≈7450 MiB | ≈3500 MiB | ≈1600 MiB（trim 后≈1528） | 上层除以 C |
| 每 lane pinned window | ≈1360 MiB | ≈680 MiB | ≈85 MiB | 上层除以 C |
| MTP 额外 KV 页 | `C*ceil((k-1)/64)`；k1=0，k3/k7 每 lane 1 页/pass | 同 | 同 | `startup.cpp:224-232`；`strata-s45-batch-mtp-analysis.md` |

实际值以启动日志 `[recipe]`、`[defaults]`、`[qsa-tier-plan]`、`[qsa-stream] host_tier` 和
`/control/state.tiers` 为准；上表用于说明**结构性预期**与验收时该比对哪些字段。

## 2. Q8 TC Phase 0：脚本、命令与判读

### 2.1 新增脚本

```text
bench/tier_audit/
  run_serve_ab.py             # 单 arm：启动 serve、C 并发请求、轮询 /control/state、系统/SSD 快照、summary.json
  parse_q8_probe.py           # 解析 [linear] 行：qtype/N/K/T 分布、调用/MAC 占比、qtype24 明细
  run_q8_phase0.py            # C8 四个 arm 的 census/perf 编排 + 可选 microbench
  run_ggml_q8_microbench.py   # 编译并运行 standalone GGML Q8_0 SIMT baseline microbench
  ggml_q8_simt_microbench.cu  # 仅用 production ggml_gemv.cuh 的独立测量源（非 CMake target）
  summarize_tier_runs.py      # 多 arm 汇总 Markdown/CSV/JSON（含 hash 对照）
```

所有脚本只用 Python 标准库（`run_serve_ab.py` 的 Windows 内存读取用 `ctypes`；非 Windows 读
`/proc/meminfo`）。child 默认移除继承的 `NINFER_*`，只保留 `--env KEY=VALUE` 与 `--probe` 设置的变量；
`--inherit-env` 可保留外部环境。脚本不修改 artifact、engine 或任何配置文件；输出目录由调用者指定。

### 2.2 Phase 0 命令（C8，262K，census）

建议把输出放到仓库外或 `.temp/task32/`（示例路径 `H:\...\task32\phase0`）。先在仓库根目录确认
`ninfer-serve.exe` 与 artifact 路径（`R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer`
为当前 live 参考；以 lead 的实际 artifact 为准）：

```powershell
$serve = 'build-win\apps\ninfer-serve.exe'
$artifact = 'R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer'
$out = 'H:\dshworkfiles\.temp\task32\q8_phase0'

# 四个 C8 arm：none / mtp k1 / k3 / k7；NINFER_NAN_PROBE=1 由 --probe 设置。
# census 用短 max-tokens（32）足够覆盖至少一个完整 MTP draft round；不要把 census 当性能数字。
python bench\tier_audit\run_q8_phase0.py --serve $serve --artifact $artifact `
  --output $out --arms none,mtp:1,mtp:3,mtp:7 --mode census `
  --concurrency 8 --max-context 262144 --max-tokens 32 --rounds 1 --warmup-rounds 0 `
  --probe --microbench --nvcc nvcc --microbench-tokens 1,2,4,8,16,32,64
```

若 live console 带 `--vision`，在上述命令追加 `--vision`；C8 vision true-8 near 会得到
QSA 16384（非 vision 为 8192，见 §1.4）。要同时跑无 probe 的性能臂，可把 `--mode` 改 `both`
（`--perf-tokens 128` 控制性能臂长度），或分别调用 `run_serve_ab.py` 不加 `--probe`。
输出：`$out\census_<arm>_c8\server.log`（含 `[linear]`/`[recipe]`/`[qsa-*]`/`[plan]`/`[graph]`）、
`server.jsonl`、`telemetry.jsonl`、`summary.json`；总表 `phase0_summary.json`；
microbench `$out\microbench\microbench.json` 与 `ggml_q8_simt_n*_k*.csv`。

单 arm 的手工等价命令（便于排查）：

```powershell
python bench\tier_audit\run_serve_ab.py --serve $serve --artifact $artifact `
  --output "$out\c8_mtp7_probe" --concurrency 8 --spec mtp --draft-tokens 7 `
  --max-context 262144 --max-tokens 32 --rounds 1 --probe --overwrite
python bench\tier_audit\parse_q8_probe.py "$out\c8_mtp7_probe\server.log" `
  --json-out "$out\c8_mtp7_probe\q8_probe.json"
```

### 2.3 Phase 0 要看的字段与判读规则（预注册，避免事后挑数）

每个 arm 的 `summary.json`：

- `probe.by_qtype[*]`：各 qtype 的 `calls`、`call_share`、`logical_macs`、`mac_share`、`T_histogram`；
- `probe.qtype24`：`calls`、`call_share`、`mac_share`、`T_values`、`shapes`（N/K/T/calls、
  `weight_bytes_per_call`、`logical_weight_column_bytes`、`logical_macs`）。qtype24 的
  `logical_weight_column_bytes` 是“当前 SIMT 每列重读权重的逻辑字节”（按 34B/32 值），不是 DRAM 计数；
- `metrics`：decode 聚合/每请求 tok/s、TTFT、acceptance、token hashes（用于跨 arm 校验）；
- `system` 与 `control_state_final`/`telemetry.jsonl`：VRAM/RAM/SSD 三层的 ready/final/min 采样；
- `log_facts`：`[recipe]`/`[defaults]`/`[qsa-tier-plan]`/`[qsa-stream] host_tier`/`[qsa-tier] backing`/
  `[host-kv]`/`[spill]`/`[plan] device|host|ssd`/`[state-slot-major]`/`[wddm-governor]`/graph 行。

**建议的 go/no-go（由 lead 预注册，不改默认）**：

- **先看 `--spec none`**：若 `qtype24.calls == 0`（预期，目标 Qwen4 无 raw Q8_0 dense），则 Q8 TC 只
  能通过 MTP arm 获益；若 MTP 不是当前/live 目标，直接归档为“不排期/仅记录”，不进入 4–6 人日。
- **MTP arms**：记录 `qtype24.calls`、`mac_share`、`T_values` 与 `weight_column_bytes` 占比。由于
  `[linear]` 不覆盖 fused Op，**qtype24 的绝对值是下界**；可同时从 artifact 的 8 个 GGML_Q8_0 dense
  矩阵推导上界（若 qtype24 调用为 0 而 MTP 有 T=8/16/32/64 的矩阵调用，说明它们走 fused 路径，
  需另加可观测性再做决定）。
- **是否值得 4–6 人日**：只有同时满足以下条件才建议进入 Phase 1：
  1. MTP 的 dense GGML_Q8_0 是目标工作负载（MTP live 或 lead 明确要 MTP C2/C4/C8 收益），且
     qtype24 dense 可见调用/MAC 占比达到预注册阈值（建议先看是否 ≥5–10% 的 linear MACs 或
     端到端 decode 的同一量级；阈值由 lead 定，不在本任务擅自定默认）；
  2. 至少一个 MTP arm 的 **T 分布主要落在 5..16**（exact v2 可直接覆盖），或明确愿意为 T=17..64
     追加 Phase 2 op（否则 exact v2 单独收益有限；C8 k7 的 T=64 只能 op）；
  3. 独立 SIMT microbench 显示当前 `gemv_row<11>` 在对应 N/K/T 的每 token 时间/带宽有足够余量，
     预估 TC 收益扣除 Q8_1 量化与 BF16 epilogue 后仍正向；
  4. 默认 OFF 的 24-id/PPL/长上下文门禁方案已确认（见 §4）。
- **当前建议判定**：**有条件、倾向于“先不投入 4–6 人日”**。因为 4–6 人日买到的是 Phase 1 exact v2
  （T=5..16）的 opt-in 路径；如果目标场景是当前 live 的 DFlash2（不经过 raw Q8_0 dense），收益为 0；
  若目标变成 MTP C8，k7 的 64/112 列工作量仍需 Phase 2，成本更高（约 6–9 人日合计）。真正决定性的
  数据是 Phase 0 的 qtype24 T 分布与 microbench，而不是源码可推导的矩阵数。

### 2.4 SIMT 基线 microbench

`ggml_q8_simt_microbench.cu` 直接包含 `src/ops/linear/ggml/ggml_gemv.cuh`，复刻
`ggml_linear_kernel`（4 warps/block、warp/row、`gemv_row<11>`、BF16 输出），在真实 N/K/T 上用
CUDA events 取 median/min/mean；输入为合成合法 Q8_0 块（fp16 scale + int8 codes）和 BF16 激活。
它**不是**引擎目标、不连 cuBLAS、不改构建；由 `run_ggml_q8_microbench.py` 用 `nvcc` 编译到输出目录
（`--arch sm_89`，`-I src`），属于开发测量工具。命令：

```powershell
python bench\tier_audit\run_ggml_q8_microbench.py `
  --output "$out\microbench" --shapes 5120x5120,2048x5120 `
  --tokens 1,2,4,8,16,32,64 --warmup 5 --repeat 30 --nvcc nvcc --arch sm_89
```

`--shapes` 应替换为 Phase 0 `phase0_summary.json` 的 `observed_qtype24_shapes`（脚本已自动传入）；
若 Phase 0 未观察到 qtype24 shape，则不能凭空选 shape；可先用相邻已安装矩阵（如 5120×5120、
2048×5120）做机制参考，并在报告中标明不是实际调用流量。CSV 字段：
`rows,k,T,median_us,min_us,mean_us,logical_macs,weight_col_bytes`。

## 3. batch-MTP C2/C4 A/B 与三层占用采集

### 3.1 臂与命令

对 C2、C4 分别跑 4 个主臂：`--spec none`、`--spec mtp --draft-tokens 1`、`3`、`7`；
默认 clean env（不继承 `NINFER_*`）、`--no-prefix-reuse`、`--greedy`、`--controller-mode auto`、
`--kv-capacity auto`、`--kv-residency-slack-mib auto`、`--kv-evict auto`、rk4v4、262K、chunk4096、
max-pending 16、max-tokens 建议 128；每臂 1 个 warmup round（4 tokens，可选）+ 1 个主 round，
C 个并发请求同时发送（每个 lane 的 prompt 带唯一 `[request round=.. lane=..]` 后缀，公平但不共享前缀）。
**必须让 C 个 lane 同时 decode-ready**，否则 batch 会变成 1/2/3，不能代表 C2/C4
（参见 `strata-s45-batch-mtp-analysis.md:122`）。脚本用 barrier 同时发 C 个请求，并让请求有
足够 `max_completion_tokens`（默认 128）使 decode-ready 重叠。

```powershell
$root = 'H:\dshworkfiles\.temp\task32\batch_mtp'
$arms = @(@('none',0), @('mtp',1), @('mtp',3), @('mtp',7))
foreach ($C in 2,4) {
  foreach ($arm in $arms) {
    $spec = $arm[0]; $k = $arm[1]
    $name = if ($spec -eq 'none') { 'none' } else { "mtp$k" }
    $dir = Join-Path $root "c${C}_${name}"
    $args = @('bench\tier_audit\run_serve_ab.py', '--serve', $serve, '--artifact', $artifact,
      '--output', $dir, '--concurrency', "$C", '--spec', $spec,
      '--max-context','262144','--max-tokens','128','--rounds','1','--warmup-rounds','1',
      '--overwrite')
    if ($spec -ne 'none') { $args += @('--draft-tokens', "$k") }
    python @args
  }
}
python bench\tier_audit\summarize_tier_runs.py `
  "$root\c2_none" "$root\c2_mtp1" "$root\c2_mtp3" "$root\c2_mtp7" `
  "$root\c4_none" "$root\c4_mtp1" "$root\c4_mtp3" "$root\c4_mtp7" `
  --md-out "$root\summary.md" --csv-out "$root\summary.csv" --json-out "$root\summary.json"
```

说明：`--warmup-rounds 1` 让 StateImage/图捕获先完成，便于测稳态；要观察冷启动的 StateImage
grow 行为，用 `--warmup-rounds 0` 另跑一次（目录加 `_cold` 后缀），并在报告中区分 cold/steady。
若 live console 带 `--vision`，追加 `--vision` 另跑一整套；vision 下 C8 true-8 的 QSA 默认不同
（16384 vs 8192），但 C2/C4 的 QSA slots 不受 vision 影响（C4 专用 16384；C2 32768–65536）；StateImage
C2/C4 仍为 state1。不要在同一组 A/B 中混用 vision 开/关。

### 3.2 输出里要看什么/如何判定

`run_serve_ab.py` 的 `summary.json` 直接提供：

- **decode 吞吐**：`metrics.aggregate_decode_tok_s`（各请求 `completion_tokens-1` 之和除以
  `max(done)-min(first_token)`，first_token 由 server 的 `ttft` 反推）、
  `aggregate_completion_tok_s_wall`、每请求 `decode_tok_s`/`ttft_seconds` 中位数；原始逐请求在
  `requests[]`；建议同时用 `ninfer_bench` 做独立复核。
- **正确性**：`metrics.token_hashes`（按 seed→`generated_token_ids` 的 SHA-256）；
  `summarize_tier_runs.py` 在每个并发组内与 `--spec none` 比较，输出 `hash_match_vs_none`；
  另按 `canonical-benchmark.md:65-80` 跑 24-id 与 PPL（见 §4），以及 `--print-token-ids` 对照。
- **acceptance**：`metrics.drafted_tokens/accepted_tokens/acceptance_rate/speculative_rounds/
  fallback_steps`，逐请求 `speculative.accepted_per_position`。
- **VRAM/WDDM**：`control_state_final.runtime.free_mib`、`wddm_active`、`wddm.free_mib`、
  `wddm_governor.{pool_shrinks,pool_restores,qsa_restores,graph_restores}`、
  `system.before/ready/after.gpu.memory_free_mib/used_mib`；`telemetry.jsonl` 每个样本含
  `runtime.free_mib`、`tiers.vram.*`；`summary` 汇总 min telemetry free（脚本里 `free_mib_min_telemetry`）。
- **图状态**：`log_facts.spec_mtp_round_graph`（`[spec-mtp] round batch=.. graph=1/0` 计数）、
  `ordinary_family_captured`、`spec_verify_exceeds`、`spec_verify_no_capture`、`graph_skipped`、
  `merged_round_graph_queued`；`server_start.engine.cuda_graph` 只是请求值，不能替代运行日志。
  若 C4+k7 显示 `graph=0`/`[spec-verify] ... exceeds`，即为 seat capacity 不覆盖，按预期记录为
  “宽帧无图”，不要误判为性能数据。
- **per-lane KV / StateImage / QSA / host KV / spill / SSD**：
  - `control_state_final.runtime`：`running/prefilling/decode_ready/waiting`（真实并发）、
    `state_image_active_base_slots/max_base_slots`、`expert_pool_mib`、`qsa_stream_slots`、
    `qsa_stream_window_blocks`、`free_mib`、`wddm_active`。
  - `control_state_final.tiers`：`vram.*`、`ram.*`、`ssd.*`、`counters.*`；`unobserved` 列出尚未
    接线的字段（当前尤其 SSD 的 allocated/written 可能 null，task-34 接线后再填）。
  - `server_start.engine/memory`：`max_concurrency`、`kv_capacity`、`kv_cache`、`speculative_draft_window`、
    `device_state_slots/total_device_state_slots`、`memory.kv_payload_bytes`、
    `host_context_capacity/occupied/reserved`、`host_state_occupied_slots`、`host_kv_occupied_bytes`。
  - `log_facts.qsa_tier_plan/qsa_host_tier/qsa_layers/qsa_backing/host_kv/spill/state_slot_major/plan_device/
    plan_host/plan_ssd`：原始日志行（最多 40 行/类）；`system.after.tier_files` 是实际 SSD 文件大小列表。
  - 当前 `/control/state` 与 `request_done` **没有逐 lane 的 KV/StateImage/QSA slot 归属**；脚本能
    记录的是 per-arm 聚合 + 逐请求 timings/speculative/token hash。per-lane 细分需要 task-31 的
    typed JSONL/`tiers` 扩展或额外诊断（设计 §6.2）；报告不要把聚合值写成 per-lane 精确值。

### 3.3 C2/C4 层级失配判断（本轮静态分析结论，待脚本实测确认）

1. **C2/C4 pinned QSA window 过高，C8 过低（RAM/SSD 比例倒挂）**：
   - 262K 下 `blocks_per_row=262144/4=65536`；`n_blocks=table_rows×65536`（`qsa_stream_runtime.cpp:281-291`），
     C2/C4/C8 的 `n_blocks` 分别 131072/262144/524288。
   - `qsa_host_tier_window_cap(mode,n_blocks)` 在 `n_blocks<=262144` 时用 131072，否则 32768
     （`controller_mode.h:274-278`）。因此 C2/C4 pinned window 为 131072 blocks=2720 MiB，
     C8 262K 为 32768 blocks=680 MiB（按每层 2176B×10 层）。C2 的 2 lane 全表驻留 pinned RAM；
     C4 一半；C8 仅 1/16。C2/C4 的 pinned host RAM 按 lane 远高于 C8（1360/680 vs 85 MiB/lane）。
   - 同时 C2/C4 的 QSA backing 文件逻辑容量分别为 2720/5440 MiB（C8 10880 MiB）；NTFS 建文件即
     `SetLength` 全占（`kv-spill` 文档说明，task-34 的 sparse/lazy 尚未落地时尤其）。C2 相当于
     同一份 KV 在 pinned RAM 和 SSD 各占约 2.7 GiB；C4 为 2.7 GiB RAM + 5.4 GiB SSD。
     **候选优化方向（仅记录、不改默认）**：按可见前缀/活跃 lane 动态选 window，C2/C4 不一定需要
     131072 的 pinned window；待 `qsa-tier-plan` 的 `window`/`window_source`、`qsa-stream host_tier`
     的 `window_blocks`/`pinned_host_total_mib` 与系统可用内存确认。
2. **C2/C4 StateImage state1 可能限制 burst 并发**：
   - `model_instance.cpp:6369-6371` 对 `max_concurrency>=4 && max_context>=262144` 设基础
     StateImage=1（C1/C2/C4 同理）；C8 near true-8 由 recipe 预置 state8/8。C4 的 4 个 lane 要
     在突发时通过 `[state-slot-major] admission-pre grow` 从 1 动态扩到 4；如果 grow 被 headroom
     卡住（旧 C8 task-43 的先例），`running_requests` 会低于 4，decode 吞吐被人为压低。
   - C2 的 2 lane 只需 1→2，风险较低；C4 是首要观察对象。脚本记录 ready/after 的
     `state_image_active_base_slots/max_base_slots`、`running/prefilling/waiting` 与全部
     `[state-slot-major]` 行；若 C4 的 `running_requests` 长期 <4 或出现 grow deferred，这是独立的
     batch-MTP 性能限制（与 MTP 本身无关），不应把吞吐下降归因于 MTP。
3. **QSA device slots**：C2 从 32768 起、预算允许可升到 65536（`visible_need`；task-28 的
   budget-aware `qsa_plan_stream_residency`，见 `qsa_tier_policy.h:171-220`）；C4=16384、C8
   vision=16384（非 vision 8192）由边界 env/recipe 固定。按 lane：C2 16384–32768、C4 4096、
   C8 2048（vision）/1024（非 vision）。C2 的 slots 可能显著宽于 C4/C8（同时可能获得
   `slots_cover_visible=1` 的 direct 资格），C4 的 4096/lane 在长上下文可能偏紧。脚本记录
   `[qsa-tier-plan] slots= slots_source= slots_cover_visible= window= demand_expected=` 与
   `[qsa-stream] layers/...`、`control_state.runtime.qsa_stream_slots`/`telemetry` 中 slot 变化；
   若 C4 的 `slots_cover_visible=0`、`slot_misses`/demand 高或出现 demand resolver overflow，
   说明 C4 的 QSA 层级/窗口需重配。注意 262K 的 C2/C4/C8 都小于 `visible_need=65536`（direct 分支
   需额外资格），不要仅凭 `slot<s` 判断 bug；看 `[qsa-tier-plan]` 的 `demand_expected` 与运行计数。
4. **EC per lane**：C2 14900（7450/lane）、C4 14000（3500/lane）、C8 12800（1600/lane，trim 后
   更少）。C4 的 EC 明显低于 C2 但高于 C8；若 C4 的 WDDM free 有充足余量（脚本 min free 高、
   governor active=0），可把“C4 EC/StateImage/QSA 权衡”作为后续 opt-in 重配候选；若 free 低或
   WDDM 进入，保持保守。不要因 C2 的每 lane EC 高就自动提高 C4 默认。
5. **SSD 层**：QSA backing 每 lane 相同（2720/2=5440/4=10880/8=1360 MiB），但 C4 的 pinned
   window 更大，SSD 文件仍按全容量 `SetLength`；若 C2/C4 短请求只触碰少量块，SSD 占用是纯预留。
   脚本记录 `tiers.ssd.*`（可能部分 null）、`[qsa-tier] backing ... bytes=... free_before=...`、
   `[spill] auto capacity=...`/`[spill] opened` 与实际 `tier_files` 大小；用 `NINFER_QSA_HOST_TIER_DIR`
   / `NINFER_KV_SPILL_DIR` 指向独立测试目录可避免污染系统 temp（`--env` 传入）。
6. **测量结论如何用于决策**：对 C2/C4，若 `none` 与 `mtp k1/k3` 的 token hash 全部一致、无 WDDM
   active/pool shrink、free 最低值保持在约定带（[1200,1300] 或当前基线）且 MTP 聚合吞吐稳定
   ≥5%，才值得进一步做窄帧/StateImage 预置（opt-in）。若只有 C2 受益，只考虑 C2 的 opt-in；
   若 C4 的 MTP 收益被 state1/grow 或 QSA demand 抵消，先把 C4 层级参数作为独立实验（仍需三层
   预算求解），不要把“MTP 打开”和“层级重配”混成一个默认变更。

## 4. 数值与性能门禁（与本轮脚本配套）

1. **A/B 逐位**：C2/C4 每个 arm 的每个 seed 的 `generated_token_ids` hash 必须与同并发
   `--spec none` 相同（`summarize_tier_runs.py` 输出 `hash_match_vs_none`/`hash_mismatch_seeds`）；
   任何 mismatch 先查 lane 顺序/prompt 身份（同 seed 同 prompt），不能归咎于 run-to-run 噪声。
   C4+k7 若 `graph=0`/eager，仍需 hash 一致，只是性能解释不同。
2. **24-id / PPL**：按 `docs/maintainer/canonical-benchmark.md:65-80` 在相同 artifact/相同二进制上跑
   `--max-new 24 --greedy --kv-dtype rk4v4 --max-context 262144 --print-token-ids`（或该 artifact 的
   既定命令）和 `ninfer-perplexity --text .temp\p48\ppl_text.txt --context 512 --stride 256 --kv-dtype
   rk4v4`；记录 off/on（`--spec none` 与各 MTP arm 的 serve 输出 hash 之外，24-id/PPL 是 CLI 门禁）。
   当前 canonical 记录的 q4native 参考为 PPL `14.046418`、长上下文 PPL `22.372624`（旧口径，
   `canonical-benchmark.md:127-130`）；以当前 live artifact 自测为准。**MTP 是 verify/accept，
   greedy 输出应与 none 相同；PPL/24-id 应与 none 相同；不因 MTP 改变模型数值契约。**
3. **长上下文**：128K/262K 配置下至少完成 24-id 与一次 4K/长上下文 PPL；不要在 262K/C8 压测时
   同时运行 nvidia-smi 轮询/其他 GPU 任务；`/control/state` 的 `tiers.unobserved` 与 null 字段
   单独标注，不写成 0。
4. **clock/window**：吞吐在相同 clock window 内 A/B（`canonical-benchmark.md:92-103`），先跑一次
   热身，再重复跑；记录 `nvidia-smi` 的 SM clock/power、`system.before/ready/after`；不要把
   nsys 绝对 tok/s 当吞吐。
5. **默认不变**：本轮只新增文档/脚本，不修改 `controller_recipe.h`/`model_instance.cpp` 默认；
   任何 `NINFER_*` opt-in（例如未来的 narrow batch MTP 或 Q8 TC `NINFER_GGML_Q8_TC`）必须默认关，
   显式用户选择优先。

## 5. 风险与限制

- 上述 C2/C4/C8 层级数字是按代码几何推导的**预期值**，`/control/state.tiers` 部分字段尚未接线
  （`unobserved`），QSA backing 实际文件大小还受 `NINFER_QSA_HOST_TIER_DIR`/磁盘/失败回退影响；
  所有结论必须用 Phase 0 脚本在真机 GPU 上复核。
- `run_serve_ab.py` 通过 HTTP `/v1/chat/completions` 的 `generated_token_ids` 计算 hash；若某个
  版本的 serve 不返回该字段，脚本保留 client 文本 hash 但跨 arm 的 token-level 对比会失效，
  需改用 CLI `--print-token-ids` 或 request log；请先看 `summary.metrics.token_hashes` 非空。
- `[linear]` 探针不含 fused 线性 Op；qtype24 调用是下界。Phase 0 若观察到 qtype24=0 而 MTP
  实际有 dense Q8_0 工作，不应直接判“无 qtype24”，应先补充融合路径的探针/观测（不在本轮 src 范围）。
- microbench 是独立 helper，不参与 CMake；`nvcc` 版本/SM arch 与 `build-win`（CUDA 13.5/sm_89）一致，
  但结果只代表 `gemv_row<11>` 的生产设备码副本，不代表端到端；需由 lead 在同一 clock window
  与端到端 A/B 对照。
- 本轮未运行 GPU/构建，§0/§3 的“预期/判断”不是实测结果；所有脚本仅通过 `py_compile` 与
  `--dry-run`/合成数据解析验证。

## 6. 建议的 lead 执行顺序

1. 先跑 §2.2 的 `run_q8_phase0.py`（C8、none + mtp1/3/7、probe）与 §2.4 microbench；把
   `phase0_summary.json`、`microbench.json` 和实际 T 表回填本文与 q8-tc 评估文档。
2. 再跑 §3.1 的 C2/C4 4-arm A/B（先 steady 带 `--warmup-rounds 1`，再 cold `0`），用
   `summarize_tier_runs.py` 产出 `summary.md`；同时抓 `server.log` 的 `[recipe]/[qsa-tier-plan]/
   [qsa-stream] host_tier/[state-slot-major]` 与 `/control/state` 的 `tiers`。
3. 按 §2.3/§3.3 的判读决定：Q8 TC 若 Phase 0 不满足条件，归档不投入；batch-MTP 若 C2/C4 中
   k1/k3 在无 WDDM、hash 一致、稳定 ≥5% 下胜出，再单独立项做 opt-in 窄帧/StateImage 预置和
   三层预算内窗口/EC 重配，不直接改默认。
