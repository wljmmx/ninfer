# Round 18 / task-97：state=1 无 MTP/DFlash2 decode 路径分析与 ≥130 tok/s 恢复方案（只读调研）

- 日期：2027-01-01。工作树：`H:\TeleAgentWorks\perf-regress`。**本任务只读分析，未改任何源码/未跑 GPU/未 commit**；仅新增本文档。
- 基线：`HEAD=9c007b5bf`（round 17 收尾）。**注意：分析时该工作树另有 task-98（增量 pin）未提交改动**（`qsa_layer.cpp`、`decode.cpp`、
  `state/qsa_stream_runtime.h`、`kv_stream_host_tier.{h,cpp}`、`tests/.../test_qsa_eager_pin.cpp`）；下文的“基线门禁”指
  `9c007b5bf` 已提交代码，“task-98”指当前工作树里的那组改动（未提交、由其他任务落地）。本报告引用行号以分析时文件为准。
- 证据来源：用户/live 日志（`[graph] skipped: KV residency may need a Host fetch inside the step`；`[tier-plan] ... kv_req=20
  ec_req=12800`；长 110K DFlash2 d7 decode 40–52 tok/s，`decodehost`≈98%，`devwait`=0.287s；测基线 108K cached decode 65.9 /
  accept 18.2%），以及本工作树源码（`src/runtime/engine/model_instance.cpp`、`kv_capacity.cpp`、`state/decoder_state.cpp`、
  `program/{decode,graphs}.cpp`、`program/storage/sequence.cpp`、`execution/{qsa_layer,ffn,text}.cpp`、`core/controller_{mode,recipe}.h`、
  `serve/{operational_log,request_log}.cpp`）。

---

## 0. 结论（先给答案）

1. **no-spec state=1 decode 走的是 ordinary decode 的 eager body**（`decode.cpp::decode_ordinary_batch`，约 L800–1510）：
   `use_cuda_graph=false`（被 KV residency 守卫关掉）→ `ordinary_graphs` 不可用（`graphs.cpp::prepare_graphs` L281 `if
   (!use_cuda_graph) return;`）→ 整个 token body 逐层 host 提交。MTP round graph / DFlash2 pack+Finish 图不在本场景路径上。
   但 **FFN/MoE 的 per-layer 图（`LayerGraphs`，`NINFER_LAYER_GRAPH` 默认 on）仍在 eager body 内工作**：当
   `moe.stream->fully_resident()` 时每层一次 `graphs.run(...)`（`ffn.cpp:5848-5887`）；否则走 expert ensure/router/doorbell/host
   fetch 提交路径。因此“eager”不等于每个 kernel 都裸发，但 attention/GDN/QSA/PLE/linear/rmsnorm 仍逐层逐 op 提交。
2. **KV host-residency 是 live 被关图（以及 98% decodehost 的一部分）的直接原因，且对 streamed-QSA 35B 是“为一个假 KV 平面
   付真 residency”**：
   - streamed QSA 35B 的 `full_attention_layers` 计入 indexed attention（`text_core.cpp:62-68`，10 个 QSA 层 → 10），
     `plan_cache` 的 `streamed_qsa` 为真时每个 attention 层只分配 **dummy plane**（`decoder_state.cpp:94-101`，每层每
     page group 4×64×1×U8=256 B；真实 KV 在 `QsaStreamRuntime` 的 host tier/slots）。10 层 ⇒ **payload_stride = 2560 B/page group**。
   - `apply_qsa_streamed_profile_defaults` 默认 `NINFER_QSA_HOST_TIER=1`（`model_instance.cpp:6524`）。
   - KV 规划的特殊 cap（`model_instance.cpp:7938-7985`）：`Automatic && tiered_mode && qsa_streamed_enabled && host-tier on`
     时，除非 `loop_graph_full_kv`（= `loop_adapter().loaded() && options.use_cuda_graph && (index_planes_host ||
     dflash2_hybrid_finish_graph)`），否则 **`strides.resident_cap_page_groups = capacity_curve.minimum_main_page_groups`**
     （一条 lane 的 max_context 页数）。state=1 no-spec、默认 device index（recipe `NINFER_QSA_INDEX_LEAF_HOST=0`）、hybrid
     off ⇒ `loop_graph_full_kv=false` ⇒ 强制 cap。
   - 证据数字自洽：live `kv_req=20 MiB` = **8192 页 × 2560 B** ⇒ `minimum_main_page_groups=8192` ⇒ live
     `max_context=524288`（64-token page）。C8/512K 的自动 logical 页数 = 65536 + ceil(65536/7)=**~74,899 页**（对应 round10
     “kv page dial 74900”）；resident 被 cap 在 8192 → `resident != logical` → `out.kv_host_residency_active=true`
     （`model_instance.cpp:8077-8078`）。host KV payload=(74899−8192)×2560 B≈**163 MiB**（+执行表 ledger 约 9 MiB）。
   - 守卫（`model_instance.cpp:9101-9110`）：`residency_active && options.use_cuda_graph` →
     `[graph] skipped: KV residency may need a Host fetch inside the step`，`options.use_cuda_graph=false`，
     `planner.set_use_cuda_graph(false)`。**整步 decode 图（含状态切换后的 re-capture）全部关闭** → decode host submit 节奏器。
   - 连带：residency 生效还会安装 Host KV arena（`[kv-host]`）、设 `NINFER_KV_EVICT_WINDOW=logical`（`model_instance.cpp:9190-9202`），
     且 `page_in_active() && kv_arena_tiered()` 为真 ⇒ 每个 decode step 都跑 `stage_step_kv_pages`（`sequence.cpp:1046-1053`；
     对 streamed QSA 的 dummy 平面也做 host 页扫描/可能的 dummy 页 copy+sync；`ensure_sequence_kv_mapped` 仅对
     `kv_streamed_qsa()` 豁免了“tiered 必须整段可驻留”的抛错，见 `sequence.cpp:963`）。这一段是纯额外 decodehost 工作。
3. **让 KV 全 device 驻留、恢复整步 decode 图：最安全的即时 A/B 是关闭 paged-KV host residency**
   `NINFER_KV_NO_HOST_RESIDENCY=1`（或 `NINFER_KV_HOST_RESIDENCY=0`）。对 streamed-QSA 35B，dummy 平面全量常驻只需
   **+~163 MiB（C8/512K；C8/262K 约 +81 MiB）VRAM**，换来 `kv_host_residency_active=false`、`kv_arena_tiered()==false`、
   `[kv-host]`/`stage_step_kv_pages` 全部消失，守卫放行 → 若其它 `graph_ok` 条件满足（本场景 EC=12800 池可容纳全部专家 →
   `every_layer=true`）则 `prepare_graphs()` 捕获 ordinary decode 图，decode 回到 graph 节奏。
   **长期正确的代码路径**是在 `model_instance.cpp` 的 cap 块里把“streamed-QSA + 全部 attention 层都是 indexed（dummy-only）”
   排除在 resident cap 之外（或加 opt-in env），让 solver 自然得到 `resident==logical`；不要动其它真实 paged-KV 模型。
4. **第二个独立成本：QSA host-tier direct 分支的增量 pin 在基线 `9c007b5bf` 对 live 几何失效**：eager 与 captured 两条路径
   都要求 `window_blocks >= n_blocks` 才启用 `NINFER_HL_PIN_INCREMENTAL`（`qsa_layer.cpp` 基线 `incremental = eager_pin_incremental
   && tier->window_blocks() >= n_blocks`；`decode.cpp` 基线对每层 `window_blocks() < n_blocks` 直接置 incremental=false）。live
   `window=131072 < n_blocks=1,048,576`（blocks_per_row=65536 × table_rows=16），所以**每轮每层重建 O(rows×visible_blocks) 的
   pin 计划**：state=1 时 `qsa_active_table_rows(table_rows=16, loop_capacity=2, active_state_slots=1)` → pass=2 × lane=1 →
   rows=2（`controller_mode.h:357-384`）；110K token ⇒ visible_blocks≈27.5K；2×27.5K×10 层 ≈ **550K 个 pin 条目/轮**（eager
   与 captured pre-pin 同量级），`pin_blocks` 还要两遍扫描 + `slot_guard_` 写 + fence。**当前工作树里的 task-98 未提交改动
   正好修这个**（去掉 window≥n_blocks 门禁，改为按 `mapping_epoch`/window epoch/几何失效；eager 用 `qsa_eager_pin_incremental_step`，
   captured 用同一 epoch 逻辑），在 `visible_blocks ≤ window/rows` 的 normal token growth 下每层只 pin 尾部 1 block/4 token。
   **两项必须一起生效**才能让长上下文也受益：只恢复整步图而 incremental 仍失效，captured pre-pin 仍每 token 全量
   O(rows×visible) 扫描（host submit 照样高）；反之只有 incremental 而无图，eager 仍是逐层逐 op 提交。
   task-98 改动未提交，本轮只读不改；若它未进入最终构建，需要把等价修复补齐（或让 `NINFER_HL_PIN_INCREMENTAL` 真正对
   window<n_blocks 生效）。
5. **state=1 110K 能走 captured host-leg 直通路径**（恢复图后）：`decode.cpp` 的 QSA host-tier captured-step guard 要求
   `rows × ceil((pos+1)/4) ≤ window_blocks`；state=1 rows=2、110K ⇒ 2×27.5K=55K ≤ 131072 ✔；且 captured step 的 host 预 pin
   （decode.cpp ~L1317-1460）需要 task-98 的增量 pin。**C8 全并发长上下文（≥~8K–33K tokens/lane）不在该阈值内**：C8 时
   `rows=16`（8 lanes×2 passes）且 construction 几何 window=32768 → 阈值 32768/16=2048 blocks=8192 tokens/lane；超过后
   `decode.cpp` 的 captured-step guard 会逐步退 eager，且 `qsa_decide_direct` 的 `window_covers_prefix=false` → demand 分支。
   因此“C8 全并发单 lane≥60”在长上下文不能只靠恢复整步图；还需窗口/槽位或 demand 路径 host 成本/rows 计数的单独治理（§4）。
6. 未跑 GPU：所有结论基于源码/历史与 live 数字的交叉核对；实际增益由 lead 的 A/B 验证。

---

## 1. no-spec state=1 decode 实际路径与 host submit 组成

### 1.1 路径选择（谁在跑）

| 机制 | 位置/条件 | 在 state=1 no-spec 下的状态 |
|---|---|---|
| 整步 ordinary decode 图（`DecodeGraphExecutable`/`ordinary_graphs.covers`） | `decode.cpp:851-853`（`use_cuda_graph && !decode_graphs_released && covers(...)`）；`graphs.cpp:280-282`（`prepare_graphs` 在 `!use_cuda_graph` 直接 return） | **不可用**：KV residency 守卫把 `use_cuda_graph=false`（`model_instance.cpp:9103-9110`）→ 走 eager body（`decode.cpp` 的 eager 分支，逐层 `forward`） |
| MTP round graph / `mtp_round_graph_enabled` | `decode.cpp:2197-2198` | 无 MTP → 不经过 |
| DFlash2 pack + Finish graph / hybrid Finish | `decode.cpp:3102-3141`、`NINFER_DFLASH2_FINISH_GRAPH_HYBRID` | 无 DFlash2 → 不经过 |
| FFN/MoE per-layer 图（`LayerGraphs`） | `ffn.cpp:1189-1196`（`NINFER_LAYER_GRAPH` 默认 on）；`ffn.cpp:5732-5760`（all-resident tail）、`5842-5891`（fully_resident 分支 `graphs.run`）；`5733/5848` 需 `!window_capture()` | **可用**：本场景 EC=12800 池容纳全部专家（`[pivot] uploads=17040`，`[budget] experts gpu=…` 全驻留）→ `moe.stream->fully_resident()` 真，eager body 内每个 MoE 层一次 layer-graph replay；host 仍需构造/混 hash key（几行指针 mix）与一次 graph launch。若池不全驻留则回退 ensure/router/doorbell/host-fetch（带 stream sync，不可捕获）。 |
| QSA host-tier captured host pre-pin（decode.cpp ~L1317-1460） | 仅在整步图可执行时在 launch 前执行（pin 计划在 graph 外） | 图被 skipper → 不走；由 `qsa_layer.cpp` 内 eager direct 分支的 pin 代替 |

### 1.2 eager body 的 host submit 组成（逐 token）

`decode_ordinary_batch` 的 eager 分支：host 每 token 依次完成 KV 映射/eviction/residency staging、目标层循环（`text.cpp` 的
layer 循环：rmsnorm → HC mix → `attention_projection`（Q/K/V/gate linear 启动）→ mixer → PLE stage apply/commit → FFN/MoE →
…）、最终 norm/head/采样。具体：

- **QSA 层（10 个 indexed 层）**：`qsa_mix`（`qsa_layer.cpp`）：
  - host 侧 `qsa_decide_direct`（`qsa_tier_policy.h:61-128`）：`window_covers_prefix = pass_visible_host>0 &&
    total_rows>0 && total_rows<=window && visible_blocks<=window/total_rows`；state=1（rows=2）在 110K（visible 27.5K ≤
    131072/2=65536 blocks）→ conservative=true；union_bound=rows×read_cap(512) 若 ≤ n_slots(32768) → direct ok；否则
    `union_over_slots` → demand 分支。
  - direct 分支：**pin 计划**（`qsa_layer.cpp:1088-1180`）：基线 `9c007b5bf` 下 incremental 因 `window<n_blocks` 失效 → 每层
    重建并 `pin_blocks(rows×visible_blocks)`；有 task-98 后只 pin 每行新增尾 block；随后 `ops::qsa_prepare`（stream prepare
    启动：norm/RoPE/量化、写 stream slots/tail 等）、streamed indexer（coarse score/refine/select kernel 启动）、
    `sparse_gqa_stream`（GQA 读）启动、`sigmoid_mul`、`output projection`（linear / w4a8 / linear_add）。每层 host 要组装
    多组 launch 参数并提交（10 层 × 每层 ~6-10 个 op 组）。
  - demand 分支（C8 长上下文 / union 超槽位时）：resolver 分组、`qsa_stream_upload` 等 host 侧 pin/upload 计划，开销更大
    （`NINFER_QSA_TIER_EVENTS=1` 可看 `[qsa-route]`/`qsa-tier-ev`）。
- **GDN 层（35B 的 linear_attention 层，约 30 个）**：`gdn_mix`：rmsnorm、q/k/v/z 投影（多个 linear）、`causal_conv1d_silu`、
  `gated_delta_net` 递推、gated residual、out projection——每层多 op 逐发。
- **PLE**：每层 `ple_->stage().apply(...)` 与 `commit(...)`（`text.cpp:4651-4659`；recipe `NINFER_PLE_PREFETCH=0`），host 提交
  PLE 查表/写回 kernel。
- **FFN/MoE**：`ffn.cpp` 的 MoE 分支：若 `moe.stream->fully_resident()` 且 `LayerGraphs` on 且 `!window_capture()` →
  `graphs.run(bank, key, stream, moe_run)`（一个 per-layer 图），否则 `ExpertStream::ensure`/router/doorbell/host-leg/host fetch 等
  host 调用（含 `NINFER_CPU_DOORBELL` 路径）与逐 kernel 提交；resident 全驻留时每层一次 graph replay 是 host 侧主开销之一。
- **公共部分**：每层 rmsnorm/residual/HC（`hc_mix_into`）、最终 norm + argmax/采样；KV 映射 `ensure_sequence_kv_mapped`
  （`text_kv_addresses->ensure_mapped_to_tokens` 的设备侧 block-table 拷贝；residency 生效时还叠加 `apply_kv_eviction_window`
  与 `stage_step_kv_pages` 的 host 页扫描，见 §2）。
- **spec 后端（用户的长 110K DFlash2 d7 场景）**：MTP/DFlash2 本身在 `draft`/verify 里有 eager sync（模型守卫
  `model_instance.cpp:9001-9012`），且 Finish graph/hybrid 默认 off；这是与 no-spec 不同的另一条 eager 路径（layers + draft
  + verify + accept），其中 QSA host-tier pin/prepare/indexer/GQA 同样按上面逐层发生，所以 `decodehost` 占比同样高。

**与用户观测的对应**：`serve` 的 `[req]`/操作日志字段 `decodehost`=`decode_host_exposed_seconds`、`devwait`=
`device_wait_exposed_seconds`（`serve/operational_log.cpp:309-310`；逐请求 `decode_host_microseconds_per_round` 见
`serve/request_log.cpp:821-824`；累计点 `engine_metrics.inl:70`、`request_record.h:39/58/67`）。`decodehost≈98%` 表示
host 提交/同步是节奏器——与本场景“无整步图 + 逐层 QSA pin/prepare/indexer/GQA + GDN/PLE/linear 提交”一致；恢复整步图 +
task-98 增量 pin 后，`decodehost` 应显著下降，`devwait` 成为主要部分。

---

## 2. KV host-residency 为何 active（精确链条与数值）

### 2.1 代码链条

1. **dummy 平面的来源**：35B 的 attention 全为 `indexed_attention`（`full_attention_layers=10`、`indexed_attention_layers=10`）；
   `plan_cache`（`decoder_state.cpp:70-134`）在 `streamed_qsa = allow_streamed_qsa && qsa && qsa->indexed_layers==layers &&
   qsa_streamed_enabled(controller_mode(), capacity)` 真时，不分配真实 K/V 平面，只给每层一个 `{U8,4,1,256}` 占位
   （实际每层每 page group 4×64=256 B；真实 KV 由 `QsaStreamRuntime` 的 4-token-block host tier/slots 持有）。
2. **residency strides**（`startup.cpp:1938-1953`）：`full_attention_layers != 0` → 用 `build_sequence_candidate` 两点评测出
   `payload_bytes_per_resident_page_group`（streamed QSA 10 层 = **2560 B**）与 `ledger_bytes_per_logical_page_group`
   （block_tables + page_score/page_score_peak/page_score_recent 四张 I32 表 × table_rows；C8 时 rows 含 loop pass=16？见
   `startup.cpp:248-249` `loop_kv_rows = max_concurrency × loop_kv_passes`；ledger≈128 B/页起）。
3. **默认 host tier on**：`apply_qsa_streamed_profile_defaults`（`model_instance.cpp:6524`）`set_env_default("NINFER_QSA_HOST_TIER","1")`。
4. **resident cap**（`model_instance.cpp:7946-7985`）：`Automatic && tiered_mode && qsa_streamed_enabled` 且 `qsa_host_tier_on`
   时，`loop_graph_full_kv = loop_adapter().loaded() && options.use_cuda_graph && (index_planes_host ||
   dflash2_hybrid_finish_graph)`；默认 recipe 强制 device index（`controller_recipe.h:597` `NINFER_QSA_INDEX_LEAF_HOST=0`；
   coarse 未设 host），hybrid finish 默认 off，no-spec 无 DFlash2 ⇒ `dflash2_hybrid_finish_graph=false` ⇒
   `loop_graph_full_kv=false` ⇒ **`strides.resident_cap_page_groups = capacity_curve.minimum_main_page_groups`**（一条 lane 的
   max_context 页数；262K→4096，512K→8192）。注意该 cap 的条件里 `nine::loop::loop_adapter().loaded()` 对 35B q4native 为真
   （自动发现 loop adapter），但 `index_planes_host`/hybrid 不成立，所以仍走 cap。
5. **solver**（`kv_capacity.cpp:225-460`）：Automatic 声明 logical = `maximum_main_page_groups`（C8×max_context 自动页上界）；
   `resident_for(logical)` = `min(floor_pages + (available_runtime - fixed - ledger)/payload, logical)`，再被
   `resident_cap_page_groups`（8192）截断 → resident=8192 < logical≈74900 → `residency_active=true`。
6. **flag 与守卫**：`out.kv_host_residency_active = tiered.residency_active && resident != logical`（`model_instance.cpp:8077-8078`）；
   `model_instance.cpp:9101-9110` 打印 `[graph] skipped: KV residency may need a Host fetch inside the step` 并
   `options.use_cuda_graph=false` / `planner.set_use_cuda_graph(false)`。后续 `prepare_graphs()` 直接 return →
   ordinary/MTP/DFlash2/loop 整步图全部不捕获（`graphs.cpp:280-282`）。
7. **连带状态**：residency 生效时还会
   - `[kv-host] arena=… payload=… resident=…/…`（`program_impl.cpp:742-754`），创建 host KV arena（`host_kv_extents`）；
   - 设 `NINFER_KV_EVICT_WINDOW=logical`、`install_kv_eviction_window(0, logical)`（`model_instance.cpp:9190-9202`）；
   - `page_in_active()`（`sequence.cpp:710-712`：`kv_page_in_requested() && host_kv_extents != nullptr`，默认 on）与
     `kv_arena_tiered()`（`sequence.cpp:698-700`：resident < logical）为真 ⇒ `ensure_sequence_kv_mapped` 末尾
     `if (page_in_active() && kv_arena_tiered()) stage_step_kv_pages(...)`（`sequence.cpp:1046-1053`）每步都跑：
     host 侧 `page_in_addressed_pages` 扫描 live 页/keep 集合，必要时 dummy 页 H2D/D2H + stream sync；以及
     `apply_kv_eviction_window`（`sequence.cpp:1142-...`，窗口全开，不丢页但仍有 host 遍历）。
     对 streamed QSA 这些 paged 页**从未被 attention 读取**（真实 KV 在 QsaStreamRuntime），是纯额外 host 开销/同步源。

### 2.2 数值核对（live `kv_req=20`）

| 量 | 262K/C8 | 512K/C8（与 live `kv_req=20` 吻合） |
|---|---|---|
| page size | 64 tokens | 64 tokens |
| `minimum_main_page_groups`（resident cap） | 4096 | **8192** |
| payload_stride（10 dummy layers × 256 B） | 2560 B | 2560 B |
| **resident cap × payload = `kv_req`** | 10 MiB | **20 MiB** ✓（live `kv_req=20`） |
| 自动 logical = max pages（lane_tokens=max, C8） | ~37,451 | **~74,899**（round10 `kv page dial 74900`） |
| host KV payload = (logical−resident)×2560 | ~81 MiB | **~163 MiB** |
| 全量常驻相对当前多占 VRAM | ~81 MiB | **~163 MiB** |
| 全量常驻总 payload（logical×2560） | ~91 MiB | **~183 MiB** |

（ledger 表已按 logical 页数在固定项里计，与 resident 无关；exact 数字随 table_rows/loop passes 与固定项取整略有差异，以
`[tier-plan]` 为准。live 若 `max_context` 不是 512K，按同一公式换算。）

### 2.3 为什么它是“为假 KV 付 residency”

- `ensure_sequence_kv_mapped`（`sequence.cpp:956-1018`）对 `kv_streamed_qsa()` 只豁免了“tiered 必须整段可驻留”的抛错
  （L963 `if (kv_arena_tiered() && main != 0 && !kv_streamed_qsa())`）；但 `stage_step_kv_pages` 路径没豁免
  （L1046-1053），所以即便 dummy 平面，每步仍执行 residency 的页扫描/可能的 copy+sync。
- 更根本地，`model_instance.cpp:9103` 的守卫把 **paged KV 可能 host fetch** 等同于“整步图不可捕获”，而 streamed QSA 的
  真实 KV 在 `QsaStreamRuntime` 的 host tier/slots（它有自己的 graph 捕获协议：`window_capture()` + `capture_decode`
  + captured pre-pin，见 `qsa_layer.cpp:1004-1118`、`decode.cpp:829-893/1317-1460`）。因此对“全 attention 层都是 indexed 的
  streamed QSA 模型”，paged KV 的 residency 只是占位；不该成为整步图的门禁。

---

## 3. 恢复 KV 全 device 驻留 / decode graph 的可行方式（按安全性排序）

### 3.1 立即 A/B（不改码）：`NINFER_KV_NO_HOST_RESIDENCY=1`（或 `NINFER_KV_HOST_RESIDENCY=0`）

- 生效路径：`kv_host_residency_requested()`（`model_instance.cpp:3074-3084`）返回 false → `tiering_allowed=false`
  （L7784）→ `tiered_mode=false`（L7785-7786）→ `plan_kv_at` 走非 tiered `resolve_kv_capacity`（L8049-8055）：
  `kv_host_residency_active=false`（默认字段）；resident cap 块（L7952，要求 `tiered_mode`）不执行；`residency_slack=0`
  （L7988）；`finalize_sequence_plan_impl` 以 `resident=main_page_groups` 建全常驻计划（`startup.cpp:1957-2008`）；
  `[kv-host]` 不创建/不打印（`host_kv_payload_bytes=0`）；`kv_arena_tiered()==false` → `stage_step_kv_pages` 不再运行；
  `model_instance.cpp:9103` 守卫不触发 → `options.use_cuda_graph` 保持 true（前提：其它 `graph_ok` 条件满足，见 3.3）。
- **VRAM 代价（streamed QSA 35B，dummy 平面）**：全常驻 total payload ≈ logical×2560 B：C8/512K ~183 MiB、C8/262K ~91 MiB
  → 相对当前 resident 20/10 MiB **净增 ~163/~81 MiB**；另非 tiered 时 `residency_slack` 不再预留（原本 512 MiB~2 GiB 的
  规划性保留也不在预算里——注意这**不是**免费内存：free_after 会相应变化，见风险）。
- **日志变化（不要误读）**：非 tiered 分支返回的 `KvCapacityResolution` 只填 `main_page_groups/runtime_reservation_bytes` 等，
  `device_kv_payload_bytes` 保持 0 → `[tier-plan]` 会显示 `kv_req=0 kv_min=0`，KV 内存计入 `reserve`（`runtime_reservation`
  在 `vf.fixed_bytes` 的 `other`/`workspace_graphs` 账内）；`[kv-plan]`/`[kv-tier]`/`[qsa-stream]` 仍照常；`host_kv_grant=0`。
- **预期**：`[graph]` 开始捕获（`[graph] capture schedule: ...`；`[graph] skipped` 不再出现）；首 token 后 ordinary decode
  走 graph replay；`decodehost`（`serve` 的 `decode_host_exposed_seconds`/`decode_host_microseconds_per_round`）大幅下降，
  吞吐转向 GPU-bound。**但必须同时有 task-98 的增量 pin**，否则 captured pre-pin（`decode.cpp`）在 `window<n_blocks` 时仍
  每 token 每层全量 re-pin（见 §1/§0-4），收益被吃掉一大半（尤其 110K 长上下文）。
- **风险/注意**：
  1. 非 tiered 对真实 paged-KV 模型（非 streamed QSA、dense full-attention 多、长上下文 C8）会把真 KV 全放 VRAM：容量可能
     远超（GB 级），`resolve_kv_capacity` 的 Automatic 会降到 budget 内的 pages（可能低于 C8×max_context 的期望，或被
     `resolved < max_context` 拒绝）。**该 env 只应作为 streamed-QSA 35B 的 A/B**；其它场景不要直接默认。
  2. 失去 residency slack 的 512 MiB~2 GiB 预留 → free_after 可能进入 [1200,1300]/WDDM 敏感区；观察 `[tier-plan] free_after`、
     `[tier-gate]`（可能 trim EC/拒绝）、WDDM governor 日志；必要时配合 `NINFER_EXPERT_CACHE_MB` 下调/`NINFER_KV_RESIDENCY_SLACK_MB`
     并不控制非 tiered（不生效）；保持 free margin 靠 tier gate/EC。
  3. `graph_ok` 还需：`every_layer`（EC 池能容纳全部专家，即 `moe.stream->fully_resident()`/`all_experts_resident()`）或
     `host_leg_graph`/`window_graph_host_leg`/`o1_graph`（`model_instance.cpp:8970-9058`）。若全 KV 的 +163 MiB 把 EC 挤出
     全驻留（`[budget] experts` 或 `[tier-gate] ec_*` 变化），`every_layer` 变 false → 新的 `[graph] skipped: layer needs host
     fetch` → 需要显式 `NINFER_HOST_STATIC_SEATS=1`（+recipe 已有 `NINFER_HOST_LEG_GRAPH=1/NINFER_STATIC_PLACEMENT=1/NINFER_FULL_PIN=1`）
     或保持 EC≥全专家。另 no-spec 必须 `speculative_backend==None` 才不被 `9005-9012` 的 spec-eager 守卫关图。
  4. 恢复图后还有 `decode.cpp:893-...` 的 QSA captured-step guard：state=1（rows=2）阈值 `window/rows=131072/2=65536
     blocks=262144 tokens`，110K 在阈值内；更长（>262K）会自动该步 eager，属预期。
  5. 本 env 不影响 QSA 真实 KV 的 host tier（`NINFER_QSA_HOST_TIER=1`、slots 32768/window 131072 仍由 `QsaStreamRuntime`
     管理），也不影响 StateImage host tier；改变的是 paged(dummy) KV 的 residency 与整步图门禁。

### 3.2 推荐的代码路径（需另开 task；本轮只读未改）：streamed-QSA 的 dummy 平面不参与 residency cap

- 在 `model_instance.cpp` 的 cap 块（L7938-7985）加入“dummy-only”判定：当
  `qsa_streamed_enabled(controller_mode(), options.max_context)` 且 `qsa_host_tier_on` 且 **`indexed_attention_layers ==
  full_attention_layers`**（所有 attention 层都是 QSA indexed、没有需要真实 paged KV 的 dense full_attention 层；可从
  `instance->model->config().text` 读取，与 `decoder_state.cpp:81-83` 的 `streamed_qsa` 判定同义）时，**不设置
  `strides.resident_cap_page_groups`**（或设为 0）——并可选加 env（如 `NINFER_QSA_DUMMY_KV_FULL_RESIDENT=1`，先默认 off 做 A/B）。
  这样 `resolve_kv_capacity_with_residency` 在 `tier_minimum_residency` 下会得到 `resident = min(按预算可负担, logical)`；
  由于 dummy 全量仅 ~183 MiB（512K/C8），按可行预算 resident==logical → `kv_host_residency_active=false`，守卫放行；
  `host_payload=0` → 不建 host KV arena、不装 full evict window、`page_in_active()==false`、`stage_step_kv_pages` 消失，
  同时保留 residency 求解器对其它模型/其它几何的原有行为。
- 更稳妥：只在 **全量 dummy KV 可负担**时解除 cap（先用 `residency_device_bytes` 以 resident=logical 估算，与
  `available_runtime` 比较；不够就保留 cap）。否则 `[tier-gate]` 可能拒或挤 EC。
- 不建议只改守卫（`9103` 对 streamed QSA 豁免）而不改计划：那样 `kv_arena_tiered()` 仍 true、`stage_step_kv_pages` 仍每步
  跑（host 扫描 + 可能 dummy copy/sync），captured step 内仍可能有流同步风险，且 C8 多 lane dummy 页 absent 时行为不可控。
- 同样不建议用 `NINFER_QSA_INDEX_LEAF_HOST=1 NINFER_QSA_INDEX_COARSE_HOST=1` 绕过：它能让 `loop_graph_full_kv=true`（需
  loop adapter loaded）从而解除 cap 并全驻留 dummy KV、恢复图，但会把 35B 的 leaf/coarse index 平面搬回 mapped host
  （round 9/10 实测 host index 显著拖慢 prefill/decode、且占 pinned host）；只可作为“诊断臂”区分 residency 门禁与其他
  因素，不是最终方案。类似地 `NINFER_QSA_HOST_TIER=0` 会使 `qsa_host_tier_on=false` 而解除 cap，但 QSA streamed 退回
  non-tiered host pool 路径，不是 graph 友好的默认，不建议。
- DFlash2（110K d7 40–52 tok/s）：`NINFER_DFLASH2_FINISH_GRAPH_HYBRID=1`（+`NINFER_SPEC_GRAPH`）让
  `dflash2_hybrid_finish_graph=true` → `loop_graph_full_kv=true` → 同样解除 cap/全驻留 dummy KV（默认 device index 下也可），
  可恢复 hybrid Finish 捕获（仅 `max_frontier ≤ NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER` 默认 2047 的包络；110K prompt
  的前沿远超阈值 → Finish 仍走 eager，见 `decode.cpp:3124-3141`）；所以它只对“短前沿 hybrid”有用，不能给出 110K 长上下文
  的整步图收益；长 110K 的 DFlash2 需要 no-spec 同样的 full-KV 解法 + 其 spec 路径自身（draft/verify/Finish）的 host
  优化（非本 task 范围）。

### 3.3 `graph_ok` 的其它前置（确认不会成为下一个 blocker）

`model_instance.cpp:8970-9100`：`graph_ok = graph_requested && policy_controller().want_graph() && !NINFER_EXPERT_POOL_CYCLE`
且：
- spec backend != None 且未开 speculative_graph → 关图（no-spec 不触发；DFlash2/MTP 需要 spec graph 开关）；
- `!every_layer && !window_graph_host_leg && !o1_graph && !host_leg_graph` → 关图（“layer needs host fetch”）。本场景 35B
  q4native EC=12800 池容量 ≈ 17,040 experts×0.75 MiB=12,480 MiB ≤ 12,800 → `all_experts_resident()` 真（round15 live
  `[pivot] uploads=17040` 也表明 pool 持有全部专家）；若 full-KV 额外 163 MiB 使 EC trim 到不能全驻留，需 `NINFER_HOST_STATIC_SEATS=1`
  或调 EC/预算；
- `expert_pool_pinned = graph_ok; options.use_cuda_graph=graph_ok; planner.set_use_cuda_graph(graph_ok)`（L9074-9079）在
  KV guard 之前执行，KV guard 之后才 `options.use_cuda_graph=false`。因此 **清除 KV residency 后**，在 `every_layer` 成立时
  graph 会正常捕获；若之后仍看到 `[graph] skipped: layer needs host fetch`，按上条排查 EC/pool 是否因新增 KV 被挤小。

---

## 4. 另一瓶颈：QSA host-tier pin 的 O(rows×visible) 重建（基线 `9c007b5bf`）与 task-98

- **基线门禁**：`qsa_layer.cpp`（HEAD）eager direct：`incremental = eager_pin_incremental && tier->window_blocks() >=
  stream_runtime->n_blocks()`；`decode.cpp`（HEAD）captured pre-pin：对每层若 `window_blocks() < n_blocks()` 则
  `incremental=false`。live `n_blocks = blocks_per_row(65536) × table_rows(16) = 1,048,576`；state=1 几何 window=131072
  （或 C8 construction 32768）→ **恒失效**。于是每轮每层构造 `rows×visible_blocks` 个 globals 并 `pin_blocks`：
  state=1 110K：rows=2、visible≈27.5K → 55K globals/层 ×10 层=550K/轮；`pin_blocks` 两遍循环（new_needed/slot_guard）+
  已映射页还要 `publish_mapping()`（mapped 模式是 seq_cst fence；pageable 模式还会整表 H2D）；eager 与 captured pre-pin
  都在 host 上按轮执行——这正是 `decodehost` 高的另一个主因（与 lead 观察的 “每轮每层全量 pin O(visible_blocks)” 一致；
  仅 window 设到 ≥n_blocks 才启用 incremental 不现实：1048576 blocks × 2176 B × 10 层 ≈ 21.7 GiB pinned host，远超主机预算）。
- **task-98 未提交改动**（本工作树 `git diff`）：去掉 `window >= n_blocks` 门禁；`qsa_stream_runtime.h` 新增
  `QsaEagerPinCache` + `qsa_eager_pin_incremental_step(cache, tier_identity, window_epoch, table_rows, blocks_per_row,
  visible_blocks, passes, lane_slots, max_concurrency, pin, mapping_epoch_now)`：按 tier 指针/window epoch/
  `mapping_epoch`/行几何做 key，任何 eviction/resize/drop 使 `mapping_epoch` 变化即清前缀、下轮全量重 pin；pin 期间 epoch
  改变则不推进前缀；`kv_stream_host_tier.{h,cpp}` 新增 `mapping_epoch()`（`release_slot` 有 victim、`reset`/`drop`/
  `resize_window` 递增；新 slot 不递增）。`decode.cpp` captured 路径同样接入 per-layer mapping_epoch。这样当
  `visible_blocks ≤ window/total_rows` 时（normal token growth，不会 evict）每层只 pin 新尾部（约每 4 token 1 block），
  host pin 成本从 O(rows×visible) 降到 O(rows×新增)。
- 对 **state=1 110K**：rows=2、window=131072 ⇒ 阈值 65536 blocks=262144 tokens；110K 在阈值内 → 增量 pin 生效（每轮每层
  新增约 1-2 block）。这需要 task-98 进入构建；本报告只读不改。
- 对 **C8 全并发长上下文**：C8 时 `loop_capacity = loop_adapter().num_passes`（T=1 bypass 下仍计 2？`qsa_layer.cpp:1035-1045`
  用 `loop_now.num_passes`，未判断 bypass；`qsa_active_table_rows` → rows = active_state_slots×passes；state=8 时 rows=16
  （8 lanes×2 passes）；construction 几何 window=32768 ⇒ 阈值 32768/16=2048 blocks=8192 tokens/lane。超过 8K tokens/lane
  后 direct 的 `conservative=false`，`decode.cpp` captured-step guard 令该步 eager，eager `qsa_decide_direct` 的
  `window_covers_prefix=false` → `window_not_covered` → demand 分支（按 selected 块分组 pin/upload，host 成本与块数/层数
  相关，且 captured 时不能走 demand，所以逐步退 eager）。因此 **C8 全并发单 lane≥60 在长上下文不是“恢复 KV 图”就能
  单独解决**：需要（i）让 `active_rows` 在 T=1 bypass 时不再乘 passes（如果 bypass 语义下只用 row 0..7，可把 rows 从 16
  降到 8 → 阈值翻倍到 16384 blocks=65536 tokens/lane，仍是 110K 不够）；（ii）更大 window+slots（window 262144 = ~5.4 GiB
  pinned host，round9 文档；slots 32768 在 state=1 目标几何里已定，C8 时仍需 union≤slots；8 lanes×visible 27.5K=220K >
  32768，所以 110K 的 C8 直通不可能，必走 demand）或（iii）优化 demand 路径 host submit/合并每步每组 upload（可能是
  C8 60 tok/s 的关键）；（iv）full-KV（§3.1/3.2）先把整步图/无 staging 的收益拿到（对 ≤8192 tokens/lane 的 C8 步直接生效，
  对更长步把 eager 的 KV  residency staging 开销去掉）。这些是后续 task 方向，本 task 只读定位。
- 另：`qsa_active_table_rows` 对 T=1 bypass 仍按 `loop_capacity=loop_adapter().num_passes` 计 rows（`qsa_layer.cpp:1035-1045`），
  使 direct 阈值/union bound 对未用到的 pass>0 行也计数（state=1 时 rows=2 而非 1，阈值 262K vs 524K tokens；C8 时 16 vs 8）。
  若 bypass 时确实只有 pass 0 行有效，可考虑 `loop_adapter_bypass()` 时 passes=1（需确认 loop 写行语义；不是本轮改动）。

---

## 5. 隔离 serve A/B 方案（env/参数、观测、预期）

统一：state=1 固定（`NINFER_STATE_IMAGE_DEVICE_SLOTS=1` 或启动后等自动切到 state=1；QSA 几何 32768/131072）、no-spec
（不加载 MTP/DFlash2，backend none）、C8/Auto/262K 或 512K（与 live 一致，`NINFER_KV_AUTO_LANE_TOKENS` 由默认 max 生效）、
干净 recipe env。**每臂先抓启动行**：`[tier-plan]`（fixed/kv_req/kv_min/kv_grant/ec_grant/free_after）、`[kv-plan]`、
`[qsa-tier-plan]`、`[qsa-stream] host_tier window_blocks slots ...`、`[kv-host]`（有无）、`[graph]`（skipped/capture）、
`[loop]`（adapter loaded）、`[budget] experts gpu=`、`[layer-graph] enabled=`、`[qsa-policy]`；运行中抓 serve 的 `[req]`
`decodehost`/`devwait`、`decode_host_microseconds_per_round`、decode tok/s（short greedy 42/128 与 110K 长上下文各一组）。

| 臂 | 配置（相对基线只改列出的 env） | 观测/预期 | 目的/风险 |
|---|---|---|---|
| B0 | 默认（HEAD 9c007b5bf + 当前 recipe） | `[graph] skipped: KV residency...`；`[tier-plan] kv_req=20 kv_grant=20`、`[kv-host] ... resident=8192/74900`；`[qsa-stream] slots=32768 window_blocks=131072`；eager；`decodehost`≈98%；short/long decode 记基线 | 复现现场；确认 state=1、window<n_blocks、kv_req=20、host payload |
| B1 | `NINFER_KV_NO_HOST_RESIDENCY=1`（或 `NINFER_KV_HOST_RESIDENCY=0`） | 无 `[kv-host]`；`[tier-plan] kv_req=0 kv_min=0`（KV 记入 reserve/fixed，**不要误判为无 KV**），`ec_grant` 尽量仍 12800；`[graph]` 捕获（需 every_layer）；eager→graph；`decodehost` 崩塌、`devwait` 占比升；short state=1 期望 ≥130（GPU-bound）；110K 需同时有 task-98 增量 pin 才显著（否则 captured pre-pin 仍 O(visible)） | **最小改动验证 KV residency 门禁 + 全驻留 dummy KV**；风险：+~163 MiB(512K)/+~81 MiB(262K) VRAM、失去 residency slack、EC 若被挤小则 every_layer 变 false → 看是否出现下一个 `[graph] skipped: layer needs host fetch` |
| B2 | B1 + task-98 构建（当前工作树已含未提交改动；需 lead 纳入构建） | captured pre-pin 每层只 pin 尾部；`[layer-graph]` 仍 on；`decodehost` 进一步下降（尤其 110K） | **推荐组合**：full-KV 图 + 增量 pin；预期短/长都显著恢复；测 `decode_host_microseconds_per_round`、`decodehost`、tok/s |
| B3 | 仅 task-98（不加 B1） | 图仍被 KV residency 关；eager 下 pin 从 O(rows×visible) 降为 O(rows×tail)；`decodehost` 下降但仍有逐层提交 host | 隔离 pin 改进贡献 vs 整步图贡献 |
| B4 | `NINFER_HL_PIN_INCREMENTAL=0`（配 B1） | 捕获后每 token 每层全量 re-pin；`decodehost` 回升、长上下文更差 | 证明增量 pin 对 captured path 也必需（反证 O(visible) 成本） |
| B5 | `NINFER_QSA_INDEX_LEAF_HOST=1 NINFER_QSA_INDEX_COARSE_HOST=1`（保持 host tier on；loop adapter loaded） | 触发 `loop_graph_full_kv=true`（`[loop] graph: KV fully resident ...` 或跳过 cap）→ residency_active 清除、图恢复；但 host index 平面拖慢 prefill/decode、pinned host 增加 | 仅作“诊断臂”对照 B1 验证门禁机制；**不推荐作为最终默认** |
| B6 | `NINFER_DFLASH2_FINISH_GRAPH_HYBRID=1`（仅 DFlash2 d7 长上下文观察臂） | `dflash2_hybrid_finish_graph=true` → full-KV 解除 cap → 图/hybrid Finish 可用（前沿≤2047 才有 Finish 捕获；110K 仍 eager Finish） | 说明 hybrid 只解短前沿；110K DFlash2 需 no-spec 同款 full-KV + spec 路径 host 优化 |
| B7 | `NINFER_LAYER_GRAPH=0`（B0 或 B1 下） | eager 下 MoE 层图消失，FFN host 提交增加 → decodehost 上升 | 量化 LayerGraphs 在 eager 下的作用（默认 on 应保留） |
| B8 | 调 EC/geometry 边界：`NINFER_EXPERT_CACHE_MB` ±256、`NINFER_QSA_HOST_TIER_WINDOW=262144`（5.4GiB pinned，谨慎）、`NINFER_QSA_STREAM_SLOTS=65536`（+VRAM） | 看 full-KV 是否挤小 EC→every_layer；看 C8 直通阈值/union 是否放宽（272K window 5.4GiB；slots 65536 +340MiB） | 定位“全并发单 lane≥60”的 window/slots/EC 权衡；262144 window 仍是 C8 110K 的 demand 路径（rows 16×27.5K=440K > window），说明需更大 window 或 demand 优化 |

诊断 env 清单：`NINFER_GRAPH_TRACE=1`（捕获/跳过细节）、`NINFER_QSA_HOST_TIER_STATS=1`（`[qsa-host-batch]`/`[qsa-host-prepare]`）、
`NINFER_QSA_TIER_EVENTS=1`（`[qsa-route]`/`qsa-tier-ev` direct/demand+reason）、`NINFER_QSA_TIER_TIMING=1`、`NINFER_QSA_SYNC=1`、
`NINFER_QSA_OP_TIMING=1`、`NINFER_KV_PAGE_IN_TRACE=1`（看 tex/backend staging）、`NINFER_LAYER_GRAPH_REPORT=1`、
`NINFER_DFLASH_TIMING=1`（spec 臂）。serve 日志字段：`decodehost`、`devwait`、`decode_host_microseconds_per_round`、
`decode_host_microseconds_per_row_round`、`decode_rounds`（`serve/operational_log.cpp:309-310`、`serve/request_log.cpp:821-824`）。

**推荐顺序**：B0（复现）→ B1（确认 `[graph]` 捕获且 `decodehost` 下降；记录 free_after/ec_grant/是否有 layer-needs-host-fetch）
→ B2（同构建含 task-98；短/长 context 都测）→ B3/B4 归因 → B8 边界。若 B1 后仍 `[graph] skipped: layer needs host fetch`，
按 §3.3 查 EC 全驻留/static host seats；若 `[graph]` 捕获但长上下文无提升，查 task-98 是否在构建中（B4 反证）及
`decode.cpp:893` 的 QSA captured-step guard（rows×visible ≤ window）是否逐步退回 eager。

---

## 6. 量化预期（谨慎表述；最终以 GPU A/B 为准）

- **host 提交量**：B0 eager 每 token 10 层 QSA 各 ~6-10 组 op 启动 + 30 层 GDN 多 op + 30? 层 FFN（all-resident 时每层 1 次
  layer-graph replay + key hash）+ PLE + 公共 norm/线性/采样 + residency staging（每步 `stage_step_kv_pages` 扫描 live 页）。
  B1/B2 后整步图把 attention/GDN/QSA/PLE/linear/FFN 全部合为一次 graph launch（host 只做 graph replay + QSA captured
  pre-pin 的 tail + 采样/输出 D2H）；host 从“98%”降到次要项。
- **state=1 短上下文（无 spec）**：round12 的 eager 已测 125–153 tok/s（GPU/主机波动）；去掉逐层提交 + incremental 尾 pin
  后预计稳定高于 130（若 GPU 侧本身 <~7ms/token 则可能到 180–250+；需 A/B 实测）。
- **state=1 110K（无 spec）**：GPU 侧每 token 多了长前缀 QSA sparse GQA（visible 27.5K blocks 的读/选）与 30 层 GDN；host
  修复后预期显著高于当前，但是否 ≥130 取决于 GPU 侧（需实测；host 修复是必要条件非充分）。
- **C8 全并发长上下文**：除 B1/B2 外还受 demand 路径/窗口/槽位约束（§4）；单 lane≥60 需单独优化 demand 提交或窗口/槽位
  策略；本报告不承诺仅靠 KV 全驻留达标。
- **DFlash2 d7 110K**：需 full-KV 解法 + spec 路径自身的 draft/verify/Finish host 优化（hybrid 阈值 2047 对 110K 不覆盖）；
  预计 B1/B2 的 full-KV/无 staging 也会减少其 eager 路径的 KV host 开销，但主要瓶颈需另测（其 accept 18.2% 是另一维度）。

---

## 7. 未决/局限

- 本报告未改任何源码；`docs/maintainer/round18-state1-nospec-plan.md` 为唯一新增文件。未跑 GPU，数值/预期为静态推导 +
  live 日志核对；契约/行号基于分析时工作树（`HEAD 9c007b5bf` + task-98 未提交差异），若其它 agent 继续改动可能偏移。
- 需要 lead/实现者确认：(a) live `max_context` 是否确为 524288（由 kv_req=20=8192×2560 推出；若为 262K 则 kv_req 应为 10 MiB，
  公式同）；(b) live `[loop]` adapter 是否 loaded、`[tier-plan]` 是否有 `[loop] graph: KV fully resident` 行；
  (c) task-98 增量 pin 是否纳入本轮构建；(d) EC=12800 是否真的 all-experts-resident（看 `[budget] experts`/`every_layer`）；
  (e) 是否接受 +~81~163 MiB dummy KV VRAM 换整步图（若预算紧张，可优先做 §3.2 的“dummy-only 解除 cap”代码路径并在
  `[tier-gate]` 观察 EC/band）。
- `NINFER_KV_NO_HOST_RESIDENCY=1` 是全局关 paged-KV residency 的粗粒度开关，非 streamed-QSA 场景有真 KV 风险；
  正式修复应走 §3.2 的场景化 cap 解除（或增加专用 env），不要把 B1 作为所有场景默认。
