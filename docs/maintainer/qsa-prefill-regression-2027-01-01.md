# QSA streamed / prefill 3k+ 性能回退定位 — task-68

- 日期：2027-01-01（task-68 round 8/9）。基线 tags：`v1.1.0-rtx4090`=`f1e4bcfec`、
  `v1.2.0`=`ccae27db7`、`v1.2.1`=`17dfb31fc`、`v1.3.0`=`b0907668c`、`v1.3.1`=`bccedac6a`、
  `v1.4.0`=`190151e50`、`v1.4.1`=`9d0955ee8`；分析范围 `v1.2.1-rtx4090..HEAD`（HEAD 为
  `e13f1312c` 附近，工作树另有其他 agent 的 staged 改动，本文不改它们）。
- 写范围：`src/ops/softmax_attention/qsa/**`、`src/models/qwen3_8_flash/execution/qsa_layer.cpp`、
  `src/models/common/text_arch/state/qsa_stream_runtime.*`、`tests/ops/softmax_attention/qsa`、
  `docs/maintainer`。`controller_recipe.h`/`model_instance.cpp` 归 wddm-pin；`text.cpp`/plane
  merge 归其他 owner。未跑 GPU、未提交、未部署。
- 现场：当前 live `262K/C8/rk4v4/--prefill-chunk 4096/DFlash2 d12`，
  `[qsa-stream] layers=10 blocks_per_row=65536 n_blocks=1048576 n_slots=16384 block_bytes=2176
  host_tiered=1 host_total_mib=21760 window_blocks=32768 pinned_window_mib=680`，并有
  leaf_host/coarse_host 相关日志；长 prompt 49k–60k prefill 2.05–2.28k tok/s（TTFT 24–27s），
  基线 v1.1/v1.2 同参数 3k+ tok/s。第 7 轮 live 快照曾见 `kv_device_mib≈2670 MiB`。

## 1. 结论（先给答案）

1. **v1.1/v1.2.1 在 262K/C8 下默认就是 streamed，不是 paged**（源码见 §2）：
   `controller_mode.h:qsa_streamed_default` 的阈值（Stable≥262K / Performance≥64K /
   Auto≥131K）在 v1.1.0 与 HEAD 完全相同；`model_instance.cpp:
   apply_qsa_streamed_profile_defaults` 在 v1.1.0 已存在并设 `NINFER_QSA_HOST_TIER=1`、
   `NINFER_QSA_INDEX_Q8=1`、`NINFER_QSA_INDEX_COARSE=1`（q8-only）、C≥4 时 model 默认
   `LEAF_HOST=1`、>262K 时 `COARSE_HOST=1`；C8/262K 的 16K slots
   （`controller_recipe_c8_qsa_stream_slots_default`）也在 v1.2.1 已有；window=32768
   （`qsa_host_tier_policy` Auto large cap，n_blocks=1,048,576>262,144）两版相同。
2. **但 v1.1.0–v1.3.1 的 recipe 明确设 `add("NINFER_QSA_INDEX_LEAF_HOST", "0")`**
   （v1.2.1 位于 `src/core/controller_recipe.h` env defaults），显式 `set_env_default`
   覆盖 model 默认；且 `COARSE_HOST` 只在 max_context>262K 默认。因此 **v1.2.1 的
   262K/C8 streamed 场景：leaf Q8 + coarse Q8 都在 device（VRAM）**。
3. **v1.4.0 的 `cd081272f`（fix(loop): QSA index host + 576MiB EC trim for T2 graph）改变了这一点**：
   - 删除了 recipe 的 `NINFER_QSA_INDEX_LEAF_HOST=0`；
   - 在 `discover_loop_adapter_for_artifact`（35B artifact 自动发现 loop adapter，**即使
     stock T=1 默认 bypass**）以及显式 `NINFER_LOOP_ADAPTER` 分支，**无条件**
     `set_env_default("NINFER_QSA_INDEX_LEAF_HOST","1")` +
     `set_env_default("NINFER_QSA_INDEX_COARSE_HOST","1")`（显式 operator env 仍可覆盖）。
   - 结果（HEAD，262K/C8，10 层 Q8+coarse）：
     | 平面 | 大小（10 layers, n_blocks=1,048,576） | v1.2.1 | HEAD |
     |---|---|---|---|
     | leaf Q8 keys | 10×1,048,576×128 B = **1280 MiB** | device | **mapped pinned host**（C≥4 默认即 host；loop 下也一样） |
     | leaf scales | 10×1,048,576×4 B = 40 MiB | device | **host** |
     | coarse Q8 keys | 10×262,144×128 B = 320 MiB | device | **host**（loop adapter 默认；否则 device） |
     | coarse scales | 10×262,144×4 B = 10 MiB | device | **host**（同上） |
     | 合计 | **1650 MiB** | VRAM | pinned host（UVA） |
   - `qsa_indexer_streamed` 的 coarse screening（`cp_async` key tile 每个 query tile 重读）与
     leaf refine（每个 query 最多 2048 candidate ×128 B 直接读 leaf plane）以及
     `qsa_prepare_streamed` 的 leaf/coarse 写入，现在都跨 PCIe 访问 mapped pinned host；
     v1.2.1 在 VRAM。历史实测（`docs/maintainer/qwen4-kv-streaming-design.md` §102）已显示
     host leaf 单独就使 1m/C1 16k prompt prefill **7.34k→5.52k tok/s（-25%）**、decode
     109.7→88.5；本次 49–60k prompt 的 prefill 回退（3k+→2.05–2.28k）在量级上吻合，且
     C8 下 coarse 也在 host 时更重。
4. **第 7 轮 `kv_device_mib≈2670 MiB` 与当前 183 MiB 的差值（≈2.5 GiB）与「index 平面从
   device 搬到 host」高度一致**（1650 MiB index + 约 340–680 MiB slots/aux 差额）。注意
   2670 MiB **不可能是 C8×262K 的 paged rk4v4**：paged rk4v4 每 token/层 =
   2 heads×(128+8 K +128+8 V)=544 B，10 层=5440 B/token；1 行 262K = 1360 MiB、2 行 = 2720 MiB、
   8 行 = 10,880 MiB（≈10.6 GiB）。2670 MiB 只对应 **2 行 paged** 或 **streamed+device index**
   （slots 340 + leaf/scale 1320 + coarse/scale 330 ≈ 1990 MiB + aux）。请 lead 确认当时
   snapshot 的 concurrency/env；若当时设为 `NINFER_QSA_STREAMED=0` 且为 C2，则另需用
   `NINFER_QSA_STREAMED=0` A/B 区分「paged vs streamed」与「index host vs device」。
5. **根因修复在 wddm-pin 的 `controller_recipe.h`/`model_instance.cpp`**（不在本任务写范围）：
   恢复 stock/T=1 的 device index 默认（recipe `NINFER_QSA_INDEX_LEAF_HOST=0`；loop adapter
   的 `LEAF_HOST/COARSE_HOST=1` 仅在 **实际 loop T≥2**（`NINFER_LOOP_DEFAULT_PASSES>1` 或
   `NINFER_LOOP_PASSES>1`/显式 `NINFER_LOOP_ADAPTER`+passes）的 full-KV graph plan 时设置），
   把 host index 留给显式 env / VRAM 不足场景（1M 或 WDDM free<约 350MiB 的慢窗场景才需要，
   见 §5 风险）。

## 2. 版本证据（git show 逐 tag）

| tag | `qsa_streamed_default` Auto≥131072 | recipe `NINFER_QSA_INDEX_LEAF_HOST` | model_instance 默认 `LEAF_HOST` / `COARSE_HOST` | C8/262K slots / window |
|---|---|---|---|---|
| v1.1.0 `f1e4bcfec` | 是 | `add(...,"0")` | C≥4→1（但被 recipe 覆盖）/ >262K→1 | 16K / 32768 |
| v1.2.0 `ccae27db7` | 是 | `add(...,"0")` | 同上 | 16K / 32768 |
| v1.2.1 `17dfb31fc` | 是 | `add(...,"0")` | 同上 | 16K / 32768 |
| v1.3.0 `b0907668c` | 是 | `add(...,"0")` | 同上 | 16K / 32768 |
| v1.3.1 `bccedac6a` | 是 | `add(...,"0")` | 同上 | 16K / 32768 |
| v1.4.0 `190151e50` | 是 | **删除该行** | loop auto/explicit 分支无条件 `LEAF=1, COARSE=1`；C≥4→LEAF=1；>262K→COARSE=1 | 16K / 32768 |
| v1.4.1 `9d0955ee8` | 是 | 同 v1.4.0 | 同 v1.4.0 | 16K / 32768（+task-66 streamed tree verify 只影响短前缀 verify） |

- recipe 其他 QSA 项在 v1.2.1 与 HEAD 相同：`QSA_REFINE_SPLIT=16`、`QSA_TIER_GROUP0=2048`、
  `QSA_RESOLVE_PARALLEL=1`、`QSA_INDEX_WINDOW=256`、`QSA_REFINE_FAST=1`、
  `QSA_SAFE_HOST_FALLBACK=1`、`HL_PIN_INCREMENTAL=1`、`QSA_STREAM_SLOTS=32768`（被 C8
  family 16K 覆盖）。`QSA_TIER_DIRECT_GUARD=1` 在 v1.2.1 已有（当时由 qsa_layer 读取）；
  HEAD qsa_layer 不再读它（`qsa_decide_direct` 无条件执行等价规则），recipe 仍写该 env。
- `apply_qsa_streamed_profile_defaults` 在 v1.2.1 已包含 16K C8 knee（`controller_recipe_c8_`
  `qsa_stream_slots_default`），live 的 `[defaults] ... QSA stream slots -> 16384` 不是 v1.3/v1.4
  新增回退。
- v1.3/v1.4 的其他 defaults 变更（不属于我写范围，供 lead 归口）：HEAD model_instance 新增
  `NINFER_KV_AUTO_LANE_TOKENS=max`、`NINFER_LOOP_DEFAULT_PASSES=1`、`NINFER_MTP_SPEC_COST=1`、
  `NINFER_QSA_STREAM_SLOTS=8192`（仅 loop 且 C≤2 且 max_context≤8192 分支，不适用于 live
  C8/262K）；recipe 新增 `NINFER_HOST_STATIC_SEATS` 注释（不默认）等。`NINFER_LOOP_ADAPTER`
  自动发现本身在 v1.2.1 已有（capacity T=2，默认 T=1 bypass）。

### 2.1 关键提交归因（git log -S / diff）

| 提交 | tag | 变更 |
|---|---|---|
| `4c52fe15d` | < v1.1 | `qsa_streamed_default`（Auto≥131K 等阈值；v1.1–HEAD 未再变） |
| `4a8965d4a` | < v1.1 | `apply_qsa_streamed_profile_defaults`（host tier=1、Q8/COARSE、C≥4 leaf-host 默认） |
| `b0907668c` | v1.3.0 | stock graph decode/auto KV graph；eager `qsa_eager_pin_incremental_step` helper（仅 window≥n_blocks 生效） |
| `bccedac6a` | v1.3.1 | 262K/C8+1M 自动 KV 容量/三层 KV closure（qsa_layer +50、host-tier +189） |
| `965ab26f8` | v1.4.0 | closeout 3：QSA A7 layer2/3 **pageable window** fallback；SSD refusal mapping；tier telemetry |
| `53b86d8f1` | v1.4.0 | unified VRAM/RAM/SSD budget；`qsa_plan_stream_residency`；**`qsa_decide_direct` 成为默认 direct 规则**（取代 opt-in guard，但 recipe 仍写 `NINFER_QSA_TIER_DIRECT_GUARD=1` dead env）；tier stats |
| `24470494a` | v1.4.0 | closeout 4：hard VRAM gate；SSD tier wiring；**sparse backing**（`NINFER_QSA_HOST_TIER_SPARSE=1` opt-in）；Tree16 dense ops |
| `cd081272f` | v1.4.0 | **删除 recipe `NINFER_QSA_INDEX_LEAF_HOST=0`；loop auto/explicit 无条件 `LEAF_HOST=1`+`COARSE_HOST=1`**；576MiB EC trim（T2 graph 目的） |
| `cbbd96385` / `a91bb9083` | v1.4.0 | strata audit follow-ups：QSA A3/A7、rk4v4_i8 文件（未接入）、kv_stream/host-tier 周边 |
| `8387555ad`/`07b3f2df4`/`190151e50` | v1.4.0 | Tree-16 GDN/PLE/QSA tree 设备路径与默认 ON（verify-only 短前缀） |
| `9d0955ee8` | v1.4.1 | DFlash2 streamed QSA + Tree-16（streamed shadow verify/commit；只影响 ≤4S verify） |

## 3. 代码 diff 审计（v1.2.1..HEAD，按 prefill/decode 热路径）

### 3.1 `qsa_layer.cpp`（+817/-66，绝大部分是 task-55/64/66 tree verify 分支）
- **tree verify 分支**（diff 内 380–840 行）：仅 `ph == Phase::Verify && tree16_attention_ != nullptr
  && active_sequence_batch_ != 0`；49–60k prefill 是 Phase::Prefill，不进入；长前缀轮
  （frontier+16>2048）dflash-tree 的 gate 也不绑定。**非 49–60k prefill 回退原因**。
- **direct 路由**：v1.2.1 `direct_allowed = conservative && !no_tier_window_direct`（且
  recipe `QSA_TIER_DIRECT_GUARD=1` 时 width>1 且 union_bound>n_slots 会拒绝）。HEAD 改为
  `qsa_decide_direct`：window 覆盖前缀且 union_bound≤n_slots 才 direct，否则 demand；
  width=1 captured decode 例外保持 direct。长 C8 prefill（total_rows≈8–16，
  `window/total_rows`=2048–4096 blocks=8–16k tokens）在 49–60k 时 **两版都是 demand**；
  但 8–16k prefill 与长上下文 decode verify（width 13/16，union=min(visible,128×513)）在 HEAD
  可能被降级到 demand（v1.2.1 未覆盖 guard 时可能 direct）。A/B slots=32768 可恢复
  60k 处 union=15000≤32768 的 direct 条件（若 window 覆盖仍 false 则仍 demand）。
- **direct 分支 dirty**：HEAD 新增按 live token 的 `mark_dirty_global`（每层每 chunk
  width*batch 次 host 调用）。task-68 已安全去重为每 4-token block 一次（见 §6）。
  demand 分支的 pin+mark_dirty 在 v1.2.1 已有，HEAD 未改（diff 里是上下文）。
- **fallback prepare**：D2H 元数据改用 `PinnedHostBuffer`（改善，非回退）。
- `state_only` early-return（task-29 L39 prune）：仅 state_only pass；正常 prefill 不走。
- 其他：qsa_tier_stats_add、route log（`NINFER_QSA_TIER_EVENTS` 才打印）等，均轻量。

### 3.2 `src/ops/softmax_attention/qsa/**`
- `prepare.cpp`（+7）：仅增加 A7 device-only stream 分支校验；`prepare_cache.cuh`（+4）：仅
  `else if (a.stream_host_blocks != nullptr)` 保护 device-resident；热路径相同。
- `kv_stream.cu`（+77）：KvStreamHostPool/DeviceState 异常类型改为 `KvStreamHostPinRefused`、
  A7 device-resident 的 device-only control block + identity map kernel；**resolver/upload
  内核与默认路径不变**。
- `kv_stream.h`（+15）：A7/reset_identity 声明；`kv_stream_chunk_plan.h`（新增 54 行）：A3
  opt-in chunk 估算，默认不启用。
- `sparse_gqa_launch.cu`（+191）：仅增加 `NINFER_QSA_TIME` 计时（默认关闭、只 prompt 形状、
  会 sync）与 `NINFER_QSA_RK4V4_I8` 未实现提示；**默认 kernel 选择/launch 不变**；
  `rk4v4_i8.h` 新文件未接入；`sparse_gqa_streamed` 的 host_slot_table fallback 在 v1.2.1
  已有。`qsa_tier_stats.h`/`qsa_tier_policy.h` 新文件：direct 决策、residency planner、
  计数器（每层几次 atomic，非主因）。
- `prepare.cpp/.cuh`、`kv_stream.cu` 的 resolver/upload 无性能回退。

### 3.3 `src/ops/softmax_attention/qsa/kv_stream_host_tier.{h,cpp}`（1005 行 diff）
- **非 pageable 热路径与 v1.2.1 基本一致**：`pin_blocks`（先算 new_needed、必要时
  `wait_window_release` + 预留 victim、`pin_block_host` 挨个拷贝 backing→window）、
  `release_slot`（dirty victim memcpy 回 backing；v1.2.1 已有）、
  `upload_blocks_to_device`（`pin_blocks` + 每块 `cudaMemcpyAsync` H2D）在非 pageable 下
  没有任何新增拷贝/同步。
- **新增 pageable 模式**（A7 layer2 fallback/强制）：`pin_blocks` 对每个新 slot 做一次
  `cudaMemcpyAsync H2D`，且每次 `publish_mapping(stream)` 拷贝**整张 slot table**
  （n_blocks×4B=4 MiB）到 device；若 live 的 `window_mode=pageable`，这会是巨大回退。
  **请确认启动日志 `window_mode=default` 而非 `pageable`**。
- **新增 sparse backing**（`NINFER_QSA_HOST_TIER_SPARSE=1` 才 opt-in，`ssd_qsa_sparse_enabled`
  只认精确 "1"；默认 fixed）：sparse 下每次 dirty evict/flush 调
  `reserve_backing_growth` → `std::filesystem::space` 文件系统查询（逐 block！）；
  **默认不启用**；请确认 live 未设该 env。非 sparse 时 `reserve_backing_growth/
  commit_backing_written` 首行 early-return，仅剩少量计数器。
- 新增 SSD 统一目录规划（`plan_kv_stream_host_tier_backing`）、startup GC、A7 异常类型、
  容量 resize/flush 细节——startup/idle 路径，非每层 prefill。

### 3.4 `qsa_stream_runtime.{h,cpp}`
- 构造函数：v1.2.1 直接 `NINFER_QSA_STREAM_SLOTS`（0→min(n_blocks,32768)）+ window policy；
  HEAD 改为 `qsa_plan_stream_residency`（显式 env 优先、按 VRAM/pinned 预算、输出
  `[qsa-tier-plan]`）。live 的 `NINFER_QSA_STREAM_SLOTS=16384` 来自 C8 family default（env
  存在→explicit_slots=16384），window=32768 与 v1.2.1 相同；A7 pageable/device-resident
  重试只影响异常场景。
- **`index_key_bits_enabled()/index_coarse_enabled()/index_leaf_host_enabled()/
  index_coarse_host_enabled()` 函数与 v1.2.1 相同**——变化来自 env 默认（§2），不是 runtime
  代码。
- 新增启动日志（`[qsa-stream] host_tier ... leaf_host_mib= coarse_host_mib=...`）与 task-68
  新增的 `index_planes leaf=... coarse=...` 行（§6）。

### 3.5 非我 scope 的其他线索（交 owner）
- `controller_recipe.h` 的 `NINFER_QSA_TIER_DIRECT_GUARD=1` 仍写但 qsa_layer 已不读（dead env）。
- `text.cpp` prefill merge/chunk 默认、`engine_core`/wide 改动、`model_instance` 的
  `NINFER_HOST_STATIC_SEATS` 注释（明确不默认）等属于 wddm-pin/dflash-tree；recipe 的
  prefill env（`PREFILL_HOST_FULL/ALIAS/FAST_SET/KEEP_TAIL_CAPTURE`、chunk/merge）在
  controller_recipe diff 中未见改动，但请 wddm-pin 复核 engine/text 侧 v1.3/v1.4 提交
  （如 `b0907668c`、`edcf8c559`、`cd081272f`、`a91bb9083`、`53b86d8f1`、`24470494a`、
  `965ab26f8`）。
- 历史文档 `qwen4-kv-streaming-design.md` §102：host leaf 单独 prefill -25%（1m/C1 16k
  prompt 7.34k→5.52k）；§108：`HOST_TIER_WINDOW=262144` 直连虽避免 demand 但每 pass 重 pin
  整段前缀，1m 下 2.43k 反而慢于 chunk256 demand 的 3.51k；§156：device 显存 free<~300–350MiB
  会进入 WDDM 慢窗（GQA 数百 ms）。**因此 A/B 移回 device index 时必须同时看 free_after_mib**。

## 4. 诊断优先级

1. **【主因/高置信】v1.4.0 `cd081272f` 把 QSA index 平面（leaf Q8 1280+40 MiB；loop adapter 下
   还加 coarse 320+10 MiB）搬到 mapped pinned host**：prefill 每层每 chunk 的 indexer coarse
   score + refine leaf 读取 + prepare 写入都走 PCIe；v1.1–v1.3.1 recipe 强制 leaf=0 且
  262K coarse=device。live 日志的 `leaf_host_mib/coarse_host_mib`（或 `leaf_index_host=1`）
   可直接确认。
2. **【次因/混淆项】WDDM 显存余量**：若把 1650 MiB 移回 VRAM 使 `free_after_mib` 跌破
   ~300–350MiB，会触发 WDDM 慢窗（GPU 内核/提交变慢），可能抵消收益；这需要 A/B 看
   `free_after_mib`/`streamed_device_mib` 与 `kv_device_mib`。2670 MiB round-7 快照是否
   当时为 paged/更小 concurrency 需确认。
3. **【次因】streamed vs paged 基线差异**：若 v1.2.1 的 3k+ 实际是 `NINFER_QSA_STREAMED=0`
   （或 C1/C2），则 prefill 3k+ 是 paged device 路径，streamed demand+host-tier 本身在
   262K/C8 长 prompt 可能就只有 2.2k；需 `NINFER_QSA_STREAMED=0` 对照（显存可行性见 §5）。
4. **【可调项】`qsa_decide_direct`/slots/window**：影响 8–16k prefill 与长 decode verify
   是否 direct；`slots=32768` 可让 60k decode verify 的 union=15000 回到 direct；
   window=262144 才能让 prefill conservative 覆盖 60k，但历史表明全前缀重 pin 可能更慢且
   需 5.44 GiB pinned host。
5. **【排除项】** pageable fallback（若 `window_mode=pageable` 则改为首要嫌疑）、sparse
   backing（仅 opt-in）、tree-16 默认 ON（仅短前缀 verify）、rk4v4_i8（未接入）、
   prepare/refine/parallel recipe env（两版相同）。

## 5. Lead GPU A/B 矩阵（q4native rk4v4 262K/C8 DFlash2，greedy prompt 49k–60k，chunk 4096）

统一：`--max-context 262144 --max-concurrency 8 --kv-dtype rk4v4 --spec dflash2
--draft-tokens 7 --prefill-chunk 4096 --no-cuda-graph`（先 `--no-cuda-graph` 排除图捕获变量，
并便于 `NINFER_QSA_TIME`；之后可开图复核）。**每组记录**：启动行
`[loop] auto-discovered adapter`、`[qsa-stream] ... n_slots= window_mode= streamed_device_mib=
free_after_mib=`、`[qsa-stream] leaf_index_host=1`、`[qsa-stream] host_tier ... leaf_host_mib=
coarse_host_mib=`、`[qsa-stream] index_planes leaf=... coarse=...`、`[qsa-tier-plan]`、
`[kv-tier]`/replan 行、prefill tok/s、TTFT、decode tok/s、是否出现 WDDM 慢窗（GQA 数百 ms /
请求>60s）。

先做单因子（每次只改 env，固定同一 prompt/随机种子）：

| # | env（其余同基线） | 作用/预期 | 备注 |
|---|---|---|---|
| A0 | 无（默认） | 复现 2.05–2.28k；确认 `leaf_host_mib≈1320`、`coarse_host_mib≈330`、`window_mode=default` | 若 `window_mode=pageable` 先查 pin 拒绝原因 |
| A1 | `NINFER_QSA_INDEX_LEAF_HOST=0` | leaf 回 device（+1320 MiB VRAM），coarse 仍 host（若 loop 默认） | 主假设最关键单因子；预期 prefill 明显回升（历史上 -25% 为参考） |
| A2 | `NINFER_QSA_INDEX_LEAF_HOST=0 NINFER_QSA_INDEX_COARSE_HOST=0` | leaf+coarse 均 device（+1650 MiB VRAM） | 与 v1.2.1 等价；必须检查 `free_after_mib`≥~350MiB、无 WDDM 慢窗 |
| A3 | `NINFER_QSA_INDEX_LEAF_HOST=1 NINFER_QSA_INDEX_COARSE_HOST=0` | 仅 leaf host（coarse device） | 拆分 coarse 贡献；与 A1 对称 |
| A4 | `NINFER_QSA_INDEX_COARSE=0` | flat Q8；因 `host_leaf = coarse_enabled && leaf_host`，leaf 自动回 device，coarse 平面不分配 | selection 行为/质量变化；仅作归因，不作为交付默认 |
| A5 | `NINFER_QSA_STREAMED=0`（C1 262K 先；若 C8 需看显存） | 复现 paged rk4v4 device 基线（round-7 2670MiB 场景） | **显存**：paged rk4v4 = 5440 B/token（10 层）；1 row=1360 MiB、2 row=2720 MiB、8 row≈10.6 GiB、16 row≈21.2 GiB（仅 KV）；C8 8 行≈10.6GiB KV + device index 约 1.6GiB，24GB 上大概率需降 concurrency/expert pool，C1/C2 可行。若 A5@C1 达 3k+ 而 streamed@C1 只有 2.2k，则一部分回退是 streamed 路径本身。 |
| A6 | `NINFER_QSA_STREAM_SLOTS=32768` | device slots 16384→32768（+340 MiB VRAM）；60k decode verify union=15000≤32768 可回 direct（仍需 window 覆盖）；prefill union 15000 已在 16384 内，预期 prefill 变化小 | 查 `streamed_device_mib`/free；与 A1/A2 组合 |
| A7 | `NINFER_QSA_HOST_TIER_WINDOW=262144`（或 131072/65536） | 262144=5.44GiB pinned window/layer 总；仅 262144 使 49–60k 的 `visible_blocks≤window/total_rows`（16384 blocks=64k tokens）conservative=true → direct；但每层/chunk 重 pin 全前缀（历史 §108 更慢），且挤占 pinned RAM | 单独测；不建议作为默认，除非结合 slots=32768 且实测更快。 |
| A8 | `--prefill-chunk 2048` vs 4096 | demand 每 chunk blocks 减半、sync 次数加倍 | 判断 chunk 边界/upload 是否主导 |
| A9 | prefill merge on/off（请 wddm-pin 给 env/flag；`NINFER_PREFILL_LANE_QUANTUM` 等） | 归因 scheduler/merge | 不在我 scope |
| A10 | `NINFER_DF2_TREE16_CAL=0` | 排除 tree-16 默认 ON 影响（预期 49–60k 无变化） | 对照 |

诊断开关（观察用，生产默认关）：
- `NINFER_QSA_INDEX_TIMING=1`：indexer score/refine 分阶段计时（最能证明 host leaf/coarse
  成本；A0 vs A1/A2 的 refine/score 毫秒差）；
- `NINFER_QSA_TIME=1`（需 --no-cuda-graph）：streamed sparse GQA 每层计时；
- `NINFER_QSA_TIER_EVENTS=1`：`[qsa-route]` direct/demand/chunked + reason；
- `NINFER_QSA_HOST_TIER_STATS=1`：`[qsa-host-prepare]`、`[qsa-host-batch]` misses/bytes/window；
- `NINFER_QSA_SEL_STATS=1`：selection counts；`NINFER_QSA_REFINE_FAST=0` 仅归因。
- 同时看 `window_mode=default`（若 pageable：先测 `NINFER_QSA_HOST_TIER_WINDOW=16384` 或
  降 slots/state 以让 pinned alloc 成功；`NINFER_QSA_HOST_TIER_PAGEABLE=0` 不能强制成功，
  只是不主动走 pageable）。

建议顺序：A0 → A1 → A2（先 C1 确认 free/无慢窗，再 C8）→ A5@C1 → A6（配 A2）→ A8/A9/A10。
预期：**A1/A2 应显著恢复 prefill（≈2.8–3.2k+）**；若 A2 反而更慢，查 `free_after_mib`/
`streamed_device_mib`/WDDM 慢窗，此时说明需要「device leaf + 释放其它 VRAM」的组合
（例如降低 expert pool/state images）或仅在短 context 用 device index。

## 6. 本任务在写范围内落地的安全改动

1. `src/models/common/text_arch/state/qsa_stream_runtime.cpp`（仅诊断，不改变行为）：
   启动时新增
   `[qsa-stream] index_planes leaf=<host|device> coarse=<host|device> (host=mapped pinned UVA over
   PCIe; device=VRAM; leaf_host_env=<0|1> coarse_host_env=<0|1>)`，便于 A/B 直接确认 index
   平面位置；原有的 `[qsa-stream] host_tier ... leaf_host_mib= coarse_host_mib=` 保留。
2. `src/models/qwen3_8_flash/execution/qsa_layer.cpp`（安全微优化）：direct 分支的
   `mark_dirty_global` 由每个 live token 一次改为每个 4-token block 一次（相邻同 block 跳过；
   mark 幂等且与顺序无关），host 调用数约 ÷4，不改变一致性语义。
3. 编译/测试（我侧）：`g++ -std=c++20 -fsyntax-only`（含 CUDA include）`qsa_layer.cpp`、
   `qsa_stream_runtime.cpp` 均 exit 0；QSA host tests（`test_qsa_tree16`、`test_qsa_tier_policy`、
   `test_qsa_kv_stream_pin_fallback`、`test_qsa_kv_stream_chunk_plan`、`test_qsa_rk4v4_i8`）全部
   PASS；`git diff --check` 0。未编译完整工程/未跑 GPU。

## 7. 需要 wddm-pin/lead 落地的根因修复（非我写范围，建议 diff）

- `src/core/controller_recipe.h`：恢复
  `add("NINFER_QSA_INDEX_LEAF_HOST", "0");`（与 v1.1–v1.3.1 一致；显式 operator env 仍可覆盖）。
  如需 262K 也默认 coarse device，无需额外项（model_instance 只在 >262K 设 COARSE_HOST）。
- `src/runtime/engine/model_instance.cpp`：
  - `discover_loop_adapter_for_artifact` 中移除无条件 `set_env_default(...LEAF_HOST,"1")` /
    `set_env_default(...COARSE_HOST,"1")`，改为只在**默认/实际 loop passes >1** 时设置，
    例如：`const char* dp = std::getenv("NINFER_LOOP_DEFAULT_PASSES"); bool loop_t2 = dp &&
    std::atoi(dp) > 1;`（或 `NINFER_LOOP_PASSES`>1）才设；T=1 stock 不设。
  - `normalize_engine_options` 的显式 `NINFER_LOOP_ADAPTER` 分支同理：仅当请求 T≥2
    （passes/default>1）时设 LEAF/COARSE host；否则保留 recipe 的 device 默认。
  - 这样 35B T=1 live 保留 v1.2.1 的 device index 行为；T=2 full-KV graph plan 仍可在
    plan 阶段用 host index 通过 VRAM guard（该场景是 cd081272f 的原始目的）。
- 若 wddm-pin 暂时不改代码：GPU A/B 可先用 `NINFER_QSA_INDEX_LEAF_HOST=0
  NINFER_QSA_INDEX_COARSE_HOST=0` 验证并作为 live 临时 env 生效（注意 VRAM free 余量）。

## 8. 残余/未决

- 未跑 GPU：A/B 结果未出；主因判断基于源码/历史/文档实测（host leaf -25% prefill）。
- live 启动是否自动发现 loop adapter、`window_mode` 是否 default、`leaf_host_mib/coarse_host_mib`
  实际值、第 7 轮 2670MiB 快照的 concurrency/env 需 lead 确认。
- 若 A2 因 VRAM/WDDM 慢窗不可行，则需要在 device index（快 index）与释放 VRAM（避免慢窗）
  间取舍：可测「device leaf + host coarse」（A3 反向：LEAF_HOST=0 COARSE_HOST=1）、降低
  expert pool/state images、或只在 decode 用 device index 等（需更复杂策略，未实现）。
- `NINFER_QSA_STREAMED=0` 在 C8/262K 的显存可行性与 round-7 2670MiB 归属需 lead GPU 确认。
- v1.3/v1.4 非 QSA 文件（text/engine merge/graph/wide）的变更未逐行审计（not my scope），
  但 recipe 的 prefill/chunk env 未见变化。
