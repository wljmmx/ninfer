# QSA streamed-KV verify 分块 (A3) + host-pin 全驻留回退 (A7) + 262K host-fallback 根因 (task-22)

- 日期：2026-12-31。ninfer 工作树 `H:\TeleAgentWorks\ninfer-4090-port\ninfer`，HEAD `a91bb9083`
  （含 task-9/其他队友已提交代码；编写期间其他 task 仍在工作树中，本任务只动本文件列出的文件）。
- Strata 参考：`v0.2.47`（`03bfd7fa6`）；对照提交 `f4206a902`（chunk-3 0312，A3：streamed-KV verify 按
  slot 预算分块）与 `71d0c1038`（chunk-4 0360，仅 A7 part 3 `#10942`：host pin 被拒时清 `kv_resident`
  重试 KV 全驻留 VRAM）。
- 本任务未运行构建/GPU（lead 构建/压测）、未提交、未改 `model_instance.cpp` / `controller_recipe.h` /
  `build-win` / `release` / live。两个新 host 测试用独立 g++ 编译运行通过（见 §5），GPU/模型层改动待
  lead 构建验证。

## 0. 结论速览

| 项 | 结论 | 状态 |
|---|---|---|
| 262K `slot_misses≈1M` 根因 | **direct host-tier 分支整矩形 resolver overflow**：`n_slots=32768`，选中块并集从 131072 token 起 > pool，resolver 放弃、不 upload、GQA 读 `slot<0` host window；与 host-slot-table/窗口容量无关。**A3 chunking 修复** | 已定位（§1） |
| A3 `f4206a902` | `kv_stream_chunk_plan.h`（`kv_stream_max_rows_per_chunk`、`query_block_budget=cap+2`）+ `qsa_layer.cpp` 在 direct/非 tiered 分支按 `kv_chunk` 主动分块 resolve+upload+GQA + guard 预算 `+1→+2` + `[qsa-chunk]` 诊断 + `[qsa-time-sum]` 累计行 | **已实现**（§2，host 测试通过） |
| A7 part 3 `71d0c1038` | typed `KvStreamHostPinRefused` + `QsaStreamRuntime` 构造失败回退为设备驻留 KV（`n_slots=n_blocks`、identity residency map、无 host pool/tier、无 pinned control block）；`NINFER_QSA_DEVICE_RESIDENT=1` 强制、`NINFER_QSA_HOST_PIN_FALLBACK=0` 禁用、显式 `STREAM_SLOTS`/`HOST_TIER_WINDOW` 优先；qsa_layer prepare/attention 支持 device-only 写读；replay reset/checkpoint KV 适配 | **已实现**（§3，host 测试通过 + GPU 测试臂已加） |
| `43a8c2095` INT8 IMMA prompt kernel | lead 262K profile + ncu 判定 **NO-GO**：零 miss 基线仅约 4.9% wall，ncu 为低 occupancy/latency 受限而非 DRAM 饱和，INT8 不减少 rk4v4 读取字节 | 不写 kernel（结论记入 task-9 文档 §4.0） |
| lead 默认项 | 无 recipe 默认改动。建议 lead 用 A3 + 重新 profile；`NINFER_QSA_TIER_DIRECT_GUARD=1` / 更大的 `NINFER_QSA_STREAM_SLOTS` 是无需改代码的替代方案（§1.4） | — |

## 1. 262K `slot_misses` 根因（lead 的 profile：523/1280 launch 非零，首条在 call=320）

### 1.1 `slot_misses` 的语义

- `NINFER_QSA_FALLBACK_PROBE=1`（`src/ops/softmax_attention/qsa/sparse_gqa_launch.cu:631-647,770-780`）在
  streamed GQA 每次调用前清零一个 device 计数器并挂到 `a.debug_fallback_reads`；`sparse_gqa_addresses`
  （`sparse_gqa_tile.cuh:65-118`）每解析一个 4-token 块地址，`slot = stream_slots[global]`，`slot < 0`
  就 `atomicAdd(debug_fallback_reads, 1)`，并把该块地址指向 host 权威块（pinned window 的
  `host_slot_table[global]`，`NINFER_QSA_SAFE_HOST_FALLBACK=1`；或 legacy `window[global]`）。打印行
  `[qsa-fallback] tokens=%d batch=%d queries=%d slot_misses=%llu` 的 `slot_misses` 是**本次 GQA launch
  内所有 query × kv_head × 选中块地址中落到 host 读取的条数**（不是去重块数，也不是 host tier 的 eviction 数）。
- 一个 4096-token deep chunk launch：4096 queries × 2 kv_heads × ≈513 块（512 选中 + tail）≈ **4.2M**
  次地址访问；观测 0.7–1.4M miss ≈ 17–33% 的块读取走 UVA。每块 2176 B（rk4v4），1M miss ≈ 2.2 GB host
  读取（PCIe/系统内存）——与 266 ms/layer vs 12 ms/layer 的 20× 差一致。
- 非零 miss 的可能来源只有"GQA 读 `page_table[block] == -1`"：resolver overflow 后 `kv_stream_claim_misses`
  不修改 residency map、设 `ctl[3]=1`（`kv_stream.cu:16-23`），随后 upload 无事可做；direct 分支没有 overflow
  恢复。demand 分支的每个 accepted group 都先 resolve（不 overflow）再 upload 再 GQA，因此不会产生非零 miss
  （第一次整矩形 overflow 的 attempt 不会启动 GQA）。

### 1.2 为什么是 direct 分支、为什么在 131072 token 之后

- lead 的 `[qsa-time]` 恰好 1280 条 = 2 pass × 64 chunks × 10 QSA 层，说明每次 QSA 层只调用了 **一次**
  `qsa_sparse_gqa_streamed`（整个 4096-token chunk 矩形）；demand 分支的分组循环（`group` 从
  `NINFER_QSA_TIER_GROUP0=2048` 逐次减半直到 ≤ slots）会为每层产生多次 GQA 调用（`[qsa-time]` 会远超 1280）。
  所以该 bench 走的是 **tiered direct 分支**（`tier_window_direct == true`，host-tier 窗口覆盖 visible
  prefix，`conservative` 成立；`qsa_layer.cpp:426-450`）。
- direct 分支在 `qsa_layer.cpp`（原 :883-897，现 :999-1012）对整矩形调一次
  `kv_stream_resolve_qsa_serial(width, batch)`。`n_slots=32768` 来自默认 `min(n_blocks,32768)`（该 bench 未设
  `NINFER_QSA_STREAM_SLOTS`；bench 输出 `kv payload 20.3MiB` 与 `n_slots=32768`×2176 B×10 层 ≈ 680 MiB device
  slots 是两回事）。选中块并集随 visible prefix 增长：visible_blocks = ceil(tokens/4)。
  **token 131072 → visible_blocks 32768 ≤ n_slots（恰好可容纳，零 miss）；token 131076+ → visible_blocks
  32769+ > n_slots，resolver overflow**。`call=320 = 32 chunks × 10 层`，对应 chunk 32 从 token 131072
  开始（其 `pass_visible_host` 到 135168 → 33792 blocks > 32768），与观测的首条非零完全吻合。之后每个
  deep chunk 都 overflow，residency map 冻结在早期已驻留的 ≤32768 块上；GQA 的每个 query 仍有大量选中块
  不在 map 中 → 稳定的 ~0.7–1.4M host fallback。pass1 后半段与 pass2 同样，523/1280 ≈ direct 分支判定
  与每层 selection 重叠差异。
- **不是 host-slot-table 或窗口容量的问题**：direct 分支的 `tier_window_direct` 要求窗口覆盖整个 visible
  prefix（`visible_blocks <= window/total_rows`），窗口里映射有效；`kv_stream_upload_missed_window` 只会在
  `host_slot_table[block] < 0` 时失败，而可见块都在窗口内。host tier 配置（`NINFER_QSA_HOST_TIER=1` 默认
  由 `model_instance.cpp:6202` set_env_default）与 `SAFE_HOST_FALLBACK`（recipe :602）决定了"fallback 读的
  是正确且 pinned 的窗口块"——所以结果正确但非常慢；若没有 `SAFE_HOST_FALLBACK` 且 window < n_blocks，则
  legacy 偏移会读错/越界（另一个风险，但不是本 bench）。
- 为什么 `NINFER_QSA_TIER_DIRECT_GUARD` 没拦住：代码默认 **off**（`qsa_layer.cpp` static 初始化，只有
  controller recipe 把它设为 1，`src/core/controller_recipe.h:601`）。lead 的 bench 进程显然没有带上该
  recipe env（否则 direct 会在 `union_bound > n_slots` 时被改路由到 demand 分支，从而不会只有 1280 条
  `[qsa-time]`）。若走 console/live recipe 该 guard 生效，但 demand 分支自身有分组重试的额外 sync/probe
  成本（首次 2048→…→32 的多次 overflow sync，之后 hint=32 → 4096/32=128 次 resolve+upload+GQA/层）。
- 相关 env：`NINFER_QSA_STREAM_SLOTS`（n_slots；设 ≥ ceil(266240/4)=66560 可让 direct 整矩形并集必 ≤ slots，
  但 66560×2176×10 ≈ 1.45 GB device slots，而 bench 的 20.3 MiB kv payload 说明可用 VRAM 可能吃紧）、
  `NINFER_QSA_HOST_TIER_WINDOW`、`NINFER_QSA_NO_TIER_WINDOW_DIRECT=1`（强制不走 direct）、
  `NINFER_QSA_TIER_DIRECT_GUARD=1`（recipe 默认）、`NINFER_QSA_PREFILL_SPLITS`（>1 时 plan.partial=true，
  GQA 走 partial/merge 路线，kernel 不同）。

### 1.3 本任务 A3 的修复（§2）

direct 分支（以及非 tiered 全 pinned host pool 分支）在**保守并集上界 > n_slots** 时，按
`kv_chunk = kv_stream_max_rows_per_chunk(n_slots, selected_blocks)` 主动分块：bench 几何
`32768 / (512+2) = 63` 行/块，4096 行 → 66 块，每块并集上界 `63×514 = 32382 ≤ 32768`，resolver 不再 overflow，
`slot_misses=0`，GQA 读 device slots。旧行为只在并集上界 ≤ n_slots 时保持不变（token 131072 及以前）；
非零 miss 场景从"266 ms/layer host UVA"变为"66 次 63-query resolve+upload+GQA"。分块不改变数值：attention
逐 query 独立，每块的全部选中块在该块 GQA 前上传完毕，与一次能放下的整矩形 bit-identical。

### 1.4 lead 可先行的 A/B（不改代码，也不改 recipe）

1. 复现基线：`NINFER_QSA_TIME=1 NINFER_QSA_FALLBACK_PROBE=1`（应与 lead 已有数据一致）。
2. 对照（无需构建）：加 `NINFER_QSA_TIER_DIRECT_GUARD=1`，预期日志出现
   `[qsa-tier] NINFER_QSA_TIER_DIRECT_GUARD: ... routing ... through the demand path`，`[qsa-fallback]`
   全 0，`[qsa-time]` 条数 >1280（分组循环），GQA 总时间应大幅低于 69.77 s（但 demand 有分组 sync 开销，
   需实测与 A3 chunking 对比）。
3. "全 VRAM slots" 对照：`NINFER_QSA_STREAM_SLOTS=66560`（或 ≥ `ceil(max_ctx/4)*table_rows`），direct
   整矩形不再 overflow；代价 device slots +~0.73 GiB（相对 32768）——低显存场景可能触发 WDDM 压力，
   **不要**默认写进 recipe。
4. 应用 A3 后（lead 构建）：`NINFER_QSA_TIME=1 NINFER_QSA_TIER_EVENTS=1 NINFER_QSA_FALLBACK_PROBE=1`，
   预期出现 `[qsa-chunk] ... n_slots=32768 kv_chunk=63 ... branch=tier-direct -> slot-chunked ...`
   （前 64 次），`[qsa-fallback]` 全 `slot_misses=0`，`[qsa-time]` 条数 ≈640×66≈42K（>4096 上限后逐条
   不再打印，但 `[qsa-time-sum] calls=256/512/... total_ms=...` 每 256 次继续累计，可取其末值作 pass 总
   GQA kernel 时间）；与 guard=1 的 demand 路径、以及 `STREAM_SLOTS=66560` 的单次整矩形路径做 A/B。
   若 63-query chunk 的 GQA kernel 过小（126 CTA）导致 launch/latency 开销大，可再调
   `kv_stream_max_rows_per_chunk` 的预算或改用 demand 分组（属后续调参，不改默认）。

## 2. A3 实现（Strata `f4206a902`）

### 2.1 Strata 映射

| Strata（v0.2.47） | ninfer 映射 |
|---|---|
| `kv_stream.hpp:88-94` `kv_stream_max_rows_per_chunk(n_slots, cap, page_size)`：每 query ≤ `ceil(cap/page_size)+2` 块，`rows=n_slots/blocks_per_q`（≥1） | 新 `src/ops/softmax_attention/qsa/kv_stream_chunk_plan.h`：`kv_stream_max_rows_per_chunk(n_slots, selected_blocks)`（ninfer 的 residency 单位已是 4-token 块，无 page 除法）+ `kv_stream_query_block_budget(selected_blocks)=selected_blocks+2`（保留 +2 形状；精确读集是 ids + 1 tail，见 `kv_stream.cu:101-133`） |
| `verify.cpp:3826` `max_pages_per_q = ceil(cap/page_size)+1` → `+2` | `qsa_layer.cpp:455-460` direct guard 的 `per_query_cap` 改用 `kv_stream_query_block_budget(...)`；`kv_stream_demand_plan.h` 的精确 `+1` 契约不动（测试 `test_qsa_demand_group_plan.cpp:85` 仍断言 513） |
| `verify.cpp:4502-4523` 间接路径按 `kv_chunk` 分块 `qsa_kv_resolve` + `qsa_decode_attn_batch/split` | `qsa_layer.cpp:886-985` `streamed_chunked_attention` lambda：按 `(sb, t0..t0+len)` 切片 q/gate/out/positions/valid/table_rows/ids/counts，逐块 `kv_stream_resolve_qsa_serial` + `kv_stream_upload_missed_window`（tier direct）或 `kv_stream_resolve_qsa_step`（host pool）+ `qsa_sparse_gqa_streamed` |
| `verify.cpp:4535-4575` 直连路径 `kv_chunked = kv_chunk < n` 时才分块，否则保留整矩形 | `qsa_layer.cpp:899-921` `slot_chunked = kv_rows > kv_chunk && whole_union_bound > n_slots`；不触发时保留原单次 resolve+upload+单次 GQA（direct 分支 :999-1012、非 tiered :1280-1294） |
| 仅 direct 分支可在溢出后"无恢复"地走 host 读 | tiered direct 分支（:992-999）与非 tiered host-pool 分支（:1282-1284）都接入；demand 分支已有分组重试，不动 |
| — | `[qsa-chunk]` 一次性诊断（`NINFER_QSA_TIER_EVENTS` 时前 64 条，`qsa_layer.cpp:972-985`）记录 n_slots/kv_chunk/union_bound/branch |

### 2.2 关键代码

- `kv_stream_chunk_plan.h:36-55`：`kv_stream_query_block_budget`、`kv_stream_max_rows_per_chunk`。
- `qsa_layer.cpp:413`：保存 tiered prepare 的 `tier_visible_blocks`（供并集上界用）。
- `qsa_layer.cpp:455-460`：guard 预算 `+1→+2`（Strata `max_pages_per_q` 对应）。
- `qsa_layer.cpp:886-985`：slot 预算分块 lambda；`:992-999` direct 分支；`:1282-1284` host-pool 分支；
  `:1243-1247` 新增 `device_resident` 跳过 resolve/upload（§3）。
- `sparse_gqa_launch.cu:734-745`：新增 `[qsa-time-sum] streamed=1 calls=N total_ms=... avg_ms=...` 累计行
  （每 256 次；分块后 launch 数超过原 4096 条逐行上限仍可拿到总 kernel 时间）。
- `tests/ops/softmax_attention/qsa/test_qsa_kv_stream_chunk_plan.cpp`（新，注册
  `ninfer_qsa_kv_stream_chunk_plan_test`）：budget/rows 值、chunk×budget ≤ slots 且最大性、bench
  回归形状（32768/512→63、4096 行→66 块、131072 token 不触发 / 135168 token 触发）。

## 3. A7 part 3 实现（Strata `71d0c1038`，仅 `#10942`）

### 3.1 Strata 映射

- Strata `generate.cpp:10776-10803`：`session_init(...) == 0` 时，若 `o.kv_resident > 0 && main_skv_ptr == nullptr`
  （KV streaming 请求了 host 副本但 pin 失败），打印 `KV streaming host pin failed; retrying with KV fully
  resident in VRAM`，释放 session buffer、重置 `ss`、`o.kv_resident = 0`、`qsa_set_kv_resident(0)`、
  `qsa_set_kv_host_lazy(false)`，重新 `session_bytes/session_init(..., nullptr)`。
- ninfer 对应：`QsaStreamRuntime` 构造（`src/models/common/text_arch/state/qsa_stream_runtime.cpp`）就是
  streamed KV 的 session-init；host 权威是 tiered 的 `KvStreamHostTier`（pinned window + mapped slot table）
  或非 tiered 的 `KvStreamHostPool`（整块 mapped pinned host pool），另外 `KvStreamDeviceState` 的 resolver
  control block/miss 数组也是 `cudaHostAllocMapped`。这些 pin 被拒时原实现直接 `throw`（`kv_stream_host_tier.cpp`
  构造/resize、`kv_stream.cu:726-736,780-786`），`QsaStreamRuntime` 的 window 减半循环到 32768 后重抛。
- ninfer 的"KV 全驻留 VRAM"：**device-resident streamed KV**——`n_slots = n_blocks`，每个 4-token 块拥有
  自己的 device slot，identity residency map（`page_table[b]=b`、`slot_block[s]=s`），无 host pool、无 host tier、
  无 pinned control block；`qsa_prepare_streamed` 直接写 device slot，`qsa_sparse_gqa_streamed` 直接读 slots，
  不需要 resolver/upload。该模式不需要 Program 规划层改动：slot pool 本就由 `QsaStreamRuntime` 自己分配，
  索引平面/ tail / 状态布局不变。（若 device 放不下全部块——例如 C8 262K：16 rows×65536 blocks×2176 B×10 层
  ≈ **21.8 GiB**——重试失败并重抛原 pin 错误；C1 类 2 rows 262K ≈ **2.72 GiB** 才可能成功。更彻底的
  "回退到 paged KV 布局"需要 Program 重规划，属后续项，见 §4。）

### 3.2 环境变量与优先级（"显式 operator env 优先、默认不变"）

| env | 语义 | 默认 |
|---|---|---|
| `NINFER_QSA_DEVICE_RESIDENT` | `1/true/on/force`：**强制**从构造起用 device-resident 模式（显式覆盖）；`0/false/off/no` 或未设：否 | off |
| `NINFER_QSA_HOST_PIN_FALLBACK` | `0/false/off/no`：禁止 host pin 被拒后的自动重试；未设/空/真值：允许 | 允许（仅在失败路径生效） |
| `NINFER_QSA_STREAM_SLOTS` / `NINFER_QSA_HOST_TIER_WINDOW` | 任一显式设置 ⇒ 操作者已钉住 slot 数/窗口几何，**自动重试不静默覆盖**（`NINFER_QSA_DEVICE_RESIDENT=1` 仍可显式强制） | 未设 |

解析函数与纯策略：`src/ops/softmax_attention/qsa/kv_stream_pin_fallback.h`：`KvStreamHostPinRefused`、
`kv_stream_residency_policy_from_env()`、`KvStreamResidencyPolicy::allow_pin_fallback()` /
`use_device_resident_from_start()`、`kv_stream_device_resident_bytes()`。

### 3.3 实现点（文件/行号）

- 异常分类与构造回退：
  - `kv_stream_host_tier.cpp`：`#include kv_stream_pin_fallback.h`；构造的
    `cudaHostAllocMapped`/`cudaHostGetDevicePointer`/slot-table 分配失败与 `resize_window` 的 window
    分配/映射失败改抛 `KvStreamHostPinRefused`（消息文本不变，仍是 `runtime_error` 派生，现有 catch 兼容）。
  - `kv_stream.cu:726-736`：`KvStreamHostPool` 的 pin 失败改抛 `KvStreamHostPinRefused`；
    `kv_stream.cu:764-888`：`KvStreamDeviceState` 构造新增 `host_visible_control` 参数（false 时 ctl/miss
    数组用 `cudaMalloc`，`control_mapped_=false`、host 视图为空；析构/移动相应处理），新增
    `KvStreamDeviceState::reset_identity(stream)`（`kv_stream_identity_kernel`，:865-891；要求
    `n_slots == n_blocks`，写 page_table/slot_block identity、slot_ref=1、stamp/ctl/work=0）。
  - `kv_stream.h:95-125`：构造参数、`control_host_visible()`、`reset_identity()`、成员 `control_mapped_`。
- `qsa_stream_runtime.cpp`：
  - `QsaStreamLayerRuntime` 构造新增 `device_resident_mode`（`:117-133`）：host/host_tier 为 null，state 用
    `n_slots=n_blocks, host_visible_control=false`；构造尾 `:235-242` `reset_identity(nullptr)` + device sync。
  - `QsaStreamRuntime` 构造 `:301-386`：先按原逻辑尝试 host 路径（tiered 仍保留窗口 262144→131072→65536→32768
    的减半重试）；捕获 `KvStreamHostPinRefused` 且窗口到下限（或非 tiered）且策略允许时置
    `pin_fallback_pending`；`layers_.clear()` 后以 `n_slots=n_blocks, device_resident_mode=true` 重建全部层；
    日志 `[qsa-stream] KV host pin refused (A7 fallback); retrying with KV fully resident in device slots:
    n_slots=n_blocks=... layers=... slot_bytes_mib=...`（或 `NINFER_QSA_DEVICE_RESIDENT forced`）；重试失败则
    清空并重抛 `QSA stream runtime: device-resident KV retry failed: ... (host pin failure: ...)`；成功设
    `n_slots_ = n_blocks`、`device_resident_ = true`。`host_tiered` 日志改为 `(host_tiered && !device_resident_) ? 1 : 0`；
    `[qsa-policy]` 仅 host tiered 时打印。
  - `resize_capacity` `:547-557`：device-resident 模式拒绝 slot/window resize（两者皆 0 时返回当前容量）。
  - `reset_replay_state` `:699-712`：device-resident 层调用 `reset_identity(stream)`（而不是 cold `reset`，否则
    每个块都会变 host fallback）。
  - `copy_checkpoint_row_kv_to/from` `:923-941, 962-...`：device-resident 模式直接 `cudaMemcpy` device slot
    ↔ host buffer（identity map: slot = global block）；其它模式保持原 host tier/host pool 逻辑。
- `qsa_stream_runtime.h`：`QsaStreamLayerRuntime::device_resident` 成员 + 构造参数；`QsaStreamRuntime::device_resident()`
  与 `device_resident_`。
- `qsa_layer.cpp`：`stream_prepare` 对 device-resident 不传 host_blocks（`:374`）；`stream_gqa.host_data` 用
  `state->slots()` 占位（`:876-881`，永不走 host fallback）；resolve 分支新增 `else if (device_resident) {}`
  （`:1243-1247`，跳过 resolver/upload，`gqa_done` 保持 false 由外层整矩形 GQA 直接读 slots）。
- `prepare.cpp:154-161`：`device_only`（无 host_blocks/host_window/host_slot_table，但有 device_slots+slot_table）
  通过校验；`prepare_cache.cuh:355-364`：无 host 平面时 `host` 保持 null，只写 device slot（不再对
  `stream_host_blocks` 做空指针偏移）。
- 未改 `decode.cpp`：其对 `host_tier` 的使用全部由 `layer.tiered()` 守卫，device-resident 的 `tiered()==false`
  与现有非 tiered 分支同路。

### 3.4 限制与后续（需 lead 知晓）

- device-resident 回退只在 **构造/session-init** 触发（A7 part3）。`resize_window` 的 pin 失败已分类为
  `KvStreamHostPinRefused`，但运行时 resize 路径的回退（把运行时整体切到全驻留）未实现；resize 仍按原逻辑
  抛错（`resize_capacity` 在已有 device-resident runtime 上显式拒绝）。
- 回退会放弃 host tier 的按需分页与懒加载（`qsa_kv_host_lazy` 等语义在 ninfer 对应为 host tier/window 的
  内存优势）；只适合能放下的几何（C1/C2、小上下文）。C8 262K 的 21.8 GiB 必然 OOM → 重抛原错误（行为与
  以前一致）。
- 若需要"pin 失败 → 回退到 paged（非 streamed）KV 布局"：必须在 Program/规划层重跑 streamed 决策（
  `qsa_streamed_enabled` + `NINFER_QSA_STREAM_SLOTS`/KV 布局），涉及 `model_instance.cpp`（本任务禁止）与
  `decoder_state.cpp`/`qsa_stream_runtime.cpp` 的构造顺序；给出 patch 设计：在 `QsaStreamRuntime` 构造前
  捕获 pin 失败并向上抛一个 typed error，由 model_instance 在首次规划时以 `NINFER_QSA_STREAMED=0` 风格的
  paged KV 布局重试（paged KV VRAM 预算：C8/262K/2kv/rk4v4 ≈ 11.4 GiB，通常也放不下；C1 ≈ 1.4 GiB 可行）。
  这属于高风险规划重试，不建议本轮做。
- `QsaStreamLayerRuntime` 构造若在 index 平面分配后才 pin 失败，已有少量泄漏（构造抛异常不跑析构）是既有
  模式；回退路径会 `layers_.clear()` 释放已成功层，失败的半成品层不会重试（窗口减半/回退在上层）。
- A7 的 `mtp_slim_ring_arg=-1`、A8、A17/A24 等其它 `71d0c1038` 子项不在本任务（见 chunk-4 ledger 评估）。

## 4. 测试与验证

### 4.1 已运行（host，独立 g++，不入库）

```
g++ -std=c++20 -O2 -Wall -Wextra -I src tests\ops\softmax_attention\qsa\test_qsa_kv_stream_chunk_plan.cpp
  -> OK qsa_kv_stream_chunk_plan (budget=cap+2, 32768/512 -> 63 rows, 4096 rows -> 66 chunks, overflow threshold 131072 tokens)
g++ ... test_qsa_kv_stream_pin_fallback.cpp
  -> OK qsa_kv_stream_pin_fallback (default on failure only; explicit STREAM_SLOTS / HOST_TIER_WINDOW suppress;
     DEVICE_RESIDENT forces; C1 262K=2720.0 MiB C8 262K=21760.0 MiB)
```

两者已注册进 `tests/ops/softmax_attention/qsa/tests.cmake`（`ninfer_qsa_kv_stream_chunk_plan_test`、
`ninfer_qsa_kv_stream_pin_fallback_test`）。`rk4v4_i8.h` 的 host 测试（task-9）未受影响。

### 4.2 待 lead 构建/运行的验证

1. 编译 `sparse_gqa_launch.cu`、`qsa_stream_runtime.cpp`、`qsa_layer.cpp`、`kv_stream.cu`、
   `kv_stream_host_tier.cpp`、`prepare.cpp` 以及新增 host 测试与扩展后的
   `tests/models/qwen3_8_flash/test_qsa_stream_runtime_resize.cpp`（同 exe 内新增 device-resident 臂：
   `NINFER_QSA_DEVICE_RESIDENT=1` 构造 → 断言 `device_resident()/n_slots==n_blocks/host==nullptr/host_tier==nullptr/
   control_host_visible()==false`、page_table/slot_block identity、`reset_replay_state` 保持 identity、
   `resize_capacity` 抛 `logic_error`、checkpoint row KV 读回/恢复经 device slots）。
2. 回归：`ninfer_qsa_streamed_gqa_test`（bit-identical 参考臂）、`ninfer_qsa_sparse_gqa_plan_test`、
   `ninfer_qsa_streamed_layer_test`、`ninfer_qsa_demand_group_plan_test`——A3 只在并集上界 > slots 时改变
   执行路径，其余路径逐位不变；device-resident 只在 force/failure 时启用。
3. 262K 复测（§1.4）：S 3 条对照（A3 默认 / guard=1 / STREAM_SLOTS=66560）的 `[qsa-time-sum]` 总 GQA kernel
   时间、`[qsa-fallback] slot_misses`、TTFT。A3 后预期 slot_misses 全 0；需确认 63-query chunk 的 GQA 时间
   优于 266 ms/layer 的 fallback，并与 guard=1 的 demand 分组、以及"整矩形零 miss 理论值
   640×12.26 ms=7.85 s/pass"比较。
4. int8：不写 kernel；保留 `rk4v4_i8.h`/`test_qsa_rk4v4_i8.cpp`/task-9 文档（§4.0 已记 NO-GO 与 lead 数据）。

## 5. 改动文件清单（本任务）

- 新增：`src/ops/softmax_attention/qsa/kv_stream_chunk_plan.h`、
  `src/ops/softmax_attention/qsa/kv_stream_pin_fallback.h`、
  `tests/ops/softmax_attention/qsa/test_qsa_kv_stream_chunk_plan.cpp`、
  `tests/ops/softmax_attention/qsa/test_qsa_kv_stream_pin_fallback.cpp`、本文件。
- 修改：`src/ops/softmax_attention/qsa/kv_stream.h`、`kv_stream.cu`、`kv_stream_host_tier.cpp`、
  `prepare.cpp`、`prepare_cache.cuh`、`sparse_gqa_launch.cu`；
  `src/models/qwen3_8_flash/execution/qsa_layer.cpp`；
  `src/models/common/text_arch/state/qsa_stream_runtime.h`、`qsa_stream_runtime.cpp`；
  `tests/ops/softmax_attention/qsa/tests.cmake`；
  `tests/models/qwen3_8_flash/test_qsa_stream_runtime_resize.cpp`；
  `docs/maintainer/qsa-rk4v4-int8-prompt-attention-plan-2026-12-31.md`（§4.0 NO-GO 记录）。
- 未改：`controller_recipe.h`、`model_instance.cpp`、`graphs.cpp`、`build-win`、`release`、live、其他队友文件；
  未提交；未运行构建/GPU。

## 6. Lead 集成验证补充（2026-12-31）

- 构建与单测：`ninfer_qsa_kv_stream_chunk_plan_test`、`ninfer_qsa_kv_stream_pin_fallback_test`、
  `ninfer_qsa_stream_runtime_resize_test`（含 `NINFER_QSA_DEVICE_RESIDENT=1` GPU 臂）全部 PASS；
  `ninfer_qsa_streamed_gqa_test` 全用例 PASS（一次偶发 B=2 用例失败在重建后连续两次 PASS，
  判定为前序 HC 测试崩溃后的瞬时 GPU 状态，非确定性回归）。
- **A3 性能实测**：用当前 A3 代码跑 262K/4096/C1/eager bench：
  `pp262144` prefill **878.22 tok/s**，对比接入前 1612.96 tok/s 明显变慢（63-query 小块 × 66
  chunks/layer 的 launch/固定开销远大于 host UVA fallback 省下的时间）。A3 的零 slot_misses
  正确性成立，但默认开启会退化无 recipe 配置；因此 lead 在 `qsa_layer.cpp` 将分块条件加上
  **opt-in 开关 `NINFER_QSA_OVERFLOW_CHUNK=1`（默认关）**，默认回到原路径（live 由 recipe 的
  `NINFER_QSA_TIER_DIRECT_GUARD=1` 走 demand 路径，本就不触发此分块）。后续若要做默认修复，
  应优先改走 demand/增大 n_slots 或把小块 launch 合并，而不是默认开此保守分块。
- **A7**：pin 被拒时回退 device-resident streamed KV 的 QSA 侧实现与 GPU 测试通过；全 VRAM
  KV 的 Program 重规划（C8 262K ≈21.8 GiB 不可行、C1 ≈2.72 GiB 可行）仍需 lead 决定，未改默认。
- `NINFER_QSA_DEVICE_RESIDENT` / `NINFER_QSA_HOST_PIN_FALLBACK` 默认策略不变（仅失败路径/显式）。
