# QSA A7 Layer 2 pageable-window tier + Layer 3 Program 非 streamed 重规划（task-42 / task-45）

- 日期：2026-12-31。task-42 基线 HEAD `a9ba90b59`；**task-45 基线 HEAD `9e3f209e4`**（task-42 已由 commit
  `965ab26f8` 集成，`model_instance.cpp` 的 Layer-3 handler 已落地；工作树干净）。task-45 只改本文件 +
  `src/ops/softmax_attention/qsa/kv_stream_pin_fallback.h` + `src/models/common/text_arch/state/qsa_stream_runtime.cpp`
  + `tests/ops/softmax_attention/qsa/test_qsa_kv_stream_pin_fallback.cpp`（未跑 GPU/未提交）。
- 依据：`docs/maintainer/three-tier-memory-design-2026-12-31.md` §3.1/§4；前序 task-22（A3/A7）、task-28
  （三层策略，`docs/maintainer/qsa-three-tier-policy-2026-12-31.md`）、task-37（SSD 统一策略）、
  task-40（SSD grow refusal hardening，`KvStreamHostSsdRefused` + `try_*`）。
- task-42：`kv_stream_host_tier.cpp`、`qsa_stream_runtime.cpp`、`qsa_layer.cpp` 通过 g++ `-fsyntax-only`；
  4 个 host 测试（tier policy / pin fallback / chunk plan / rk4v4 i8）通过；CUDA 测试
  `test_qsa_stream_host_tier.cpp` / `test_qsa_kv_stream_host_upload.cpp` /
  `test_qsa_stream_runtime_resize.cpp` / `test_qsa_streamed_prepare.cpp`（需 `-I tests` 以找到
  `ops/op_tester.h`）通过 g++ `-fsyntax-only`；未改这些既有测试文件（除新增 pageable 臂的
  `test_qsa_stream_host_tier.cpp`）。
- task-45：新增确定性 Layer-3 测试钩子 `NINFER_QSA_TEST_FORCE_REPLAN=1`（§4.4）与 host 策略测试（通过，
  §5）；给 lead 的 pageable / hook GPU 命令与预判问题见 §3.1/§3.2。
- 未改 `controller_recipe.h` / `build-win` / `release` / live；`model_instance.cpp` 由 lead 在 task-42 后集成。

## 0. 结论速览

| 项 | 状态 |
|---|---|
| Layer 1 缩小 pinned window（262144→…→4096） | 前序已有，保留 |
| **Layer 2 pageable-window**：pinned window 分配/UVA 注册失败时改用 pageable host window + `cudaMalloc` device mirror（slot table 同样 pageable host + device mirror），保留 window 语义/统计/日志/SSD backing | **已实现**（`kv_stream_host_tier.{h,cpp}`、`qsa_stream_runtime.{h,cpp}`、`qsa_tier_stats.h`、`kv_stream_pin_fallback.h`） |
| **Layer 3 Program 非 streamed 重规划** | 运行时接口 `QsaStreamTierUnavailable`（`qsa_stream_runtime.h:30`）+ `qsa_stream_auto_replan_allowed_from_env()`（`kv_stream_pin_fallback.h:150`）；`model_instance.cpp` 已接线（commit `965ab26f8`，当前 `construct_model` catch：`model_instance.cpp:9301-9358`；`set_env_default` 返回 bool + `NINFER_QSA_STREAM_SLOTS_DEFAULTED` 标记 `:6377/:6476`）。§4 保留集成时的 patch 供参考 |
| **Layer 3 确定性测试钩子** | **task-45 已实现**：`NINFER_QSA_TEST_FORCE_REPLAN=1` 在 `QsaStreamRuntime` 构造完成（所有运行时回退成功）后抛 `QsaStreamTierUnavailable(replan_allowed=true)`（`qsa_stream_runtime.cpp:824-851`；helper `kv_stream_pin_fallback.h:173`），仅显式 opt-in 生效；见 §4.4 |
| 显式 operator env 优先 | 见 §3 表 |
| 默认 1300 MiB 带/预算标准 | 未改（`NINFER_QSA_TIER_RESERVE_MIB` 默认 1300；性能/自动预算逻辑不动） |
| 正常 pinned 路径逐位不变 | 是：`pageable_window=false` 时仍走原 `cudaHostAllocMapped` 分支、同一 `publish_mapping()` 仅 fence、同一 host 指针，无新增拷贝 |

## 1. Layer 2：pageable-window host tier

### 1.1 内存模型

`KvStreamHostTier` 新增构造参数 `bool pageable_window = false`（`kv_stream_host_tier.h:155`；第 5 个参数，前
4 个保持兼容），accessor `pageable_window()`（`:180`）。`QsaStreamLayerRuntime` 构造尾部新增
`bool pageable_window = false`（`qsa_stream_runtime.h:49`）并透传给 tier。

pageable 模式下（**不尝试任何 pinned 分配**）：
- `window_host_ = malloc(window_blocks * block_bytes)` —— 普通可换页 RAM。
- `window_device_ = cudaMalloc(window_blocks * block_bytes)` —— 设备端镜像；`window_device_base()` 返回它。
- `slot_table_host_ = malloc(n_blocks * 4)`、`slot_table_device_ = cudaMalloc(n_blocks * 4)`；
  `device_slot_table()` 返回设备镜像。
- backing（`>=512 MiB` 默认文件映射 / 小几何 malloc）与 task-37/40 的 SSD 逻辑完全复用，未改。
- 析构/移动构造/构造失败清理按 `pageable_window_`/`slot_table_mirrored_` 分别 `free`/`cudaFree` 或
  `cudaFreeHost`；移动源清空标志。
- 构造时打印一次（每进程）：`[qsa-tier] window_mode=pageable window_blocks=... window_mib=... mirror_mib=... slot_table_mib=...`（`cpp:474`）。

### 1.2 host↔mirror 同步点（语义与 pinned 版一致）

| 路径 | 处理 |
|---|---|
| `pin_block_host` / 公共 `pin_block` | host 从 backing 拷入 host window；公共单块 `pin_block` 在 pageable 下先 `cudaDeviceSynchronize()`，再 H2D 该 slot 并同步 `publish_mapping()`（测试/直接调用者用） |
| `pin_blocks(globals,count,stream)` | host 侧 pin 全部块（驱逐时按既有 `wait_window_release` 契约）、`publish_mapping(stream)`；对本次新 pin 的 slot 在 `stream` 上 `cudaMemcpyAsync` H2D（`nullptr` 流用同步 `cudaMemcpy`）。**stream 捕获期间跳过 H2D/表发布**：捕获 dry-run 不能 stage pageable 源；decode 每次 launch 前的 host pre-pin（capture 之外）会重新发布 mirror（见 §6 风险） |
| `publish_mapping(stream)` | 默认参数 `stream=nullptr`（兼容既有调用）。pageable 且 `slot_table_mirrored_` 时拷贝整张 slot table 到设备镜像；`stream=nullptr` 同步 `cudaMemcpy`，否则 `cudaMemcpyAsync`。捕获中跳过 |
| `upload_blocks_to_device` | pageable 下源改为 `window_device_` 镜像（`cudaMemcpyDeviceToDevice`）；pinned 版仍是 `window_host_` H2D |
| `release_slot`（脏 victim 驱逐） | 先 `reserve_backing_growth`（task-40 拒绝则抛出，**host window / mirror / dirty 标志都未动**）；成功后才从 mirror D2H 该 slot，再拷 backing、commit、清 dirty |
| `flush_block` | 先 reserve（拒绝则不变）；成功后在 pageable 下 `cudaDeviceSynchronize()` + D2H 该 slot 到 host window，再拷 backing。覆盖 checkpoint 导出（不保证调用方已同步） |
| `flush_all` | 先 `cudaDeviceSynchronize()`；每 slot 先 reserve，成功后 D2H 再拷 backing（部分失败语义与 task-40 一致） |
| `drop_window_mappings` | `flush_all()`（含 D2H）→ `reset()` → `publish_mapping()`（同步拷贝清空后的表）→ bump window epoch |
| `resize_window` | 开头已有 `cudaDeviceSynchronize()`；pageable 下新分配 `malloc` host + `cudaMalloc` mirror。旧窗口：读取前 D2H 所有已映射 slot；保留/驱逐拷贝逻辑不变；提交前把 retained slots H2D 到新 mirror；提交时释放旧 `cudaFree(window_device_)`+`free(window_host_)`；`publish_mapping()` 同步拷贝 slot table |
| `write_backing_block` | reserve → 写 backing → 若已映射写 host window 并 H2D 该 slot（checkpoint 恢复路径） |
| `window_block(slot)` | 仍返回 host window 指针；在 pageable 下它是 **host 侧副本**，GPU 写入后需经过 flush/evict/resize/`write_backing_block` 等 pull 点才反映设备 mirror 的最新字节。生产代码（`qsa_layer.cpp`/`decode.cpp`）不直接读它；测试在 pin/flush 后读取 |

`window_block()`/`device_slot_table()` 等访问器语义在 pinned 模式下完全不变。

### 1.3 runtime 选择/回退顺序

`QsaStreamRuntime` 构造（`qsa_stream_runtime.cpp:438` 起）：

1. `assert(!use_device_resident_from_start())`（`NINFER_QSA_DEVICE_RESIDENT=1` 仍最先强制 device-resident）。
2. `NINFER_QSA_HOST_TIER_PAGEABLE=1/true/on/force` 且 `host_tiered`：直接以 `residency.window_blocks` 构建全部 layer 为 pageable（日志 `host-tier pageable=1 reason=env_override window=... layers=...`）；失败抛 `QsaStreamTierUnavailable(..., replan_allowed=false)`（显式选择不自动重规划）。
3. 否则正常 pinned 路径：按既有阶梯缩 window（262144→131072→65536→32768→16384→8192→4096，`kQsaTierWindowFloorBlocks`）。
4. 在 floor 仍 `KvStreamHostPinRefused`：若 `pageable_policy.auto_fallback_allowed(residency_policy)`（默认自动；`NINFER_QSA_HOST_TIER_PAGEABLE=0` 或 `NINFER_QSA_HOST_PIN_FALLBACK=0` 时不自动），清空已建 layer、以 **当前 floor window** 重建全部 layer 为 pageable；成功则 `pageable_active=true`，日志 `host-tier pinned window refused ...; retrying with pageable/file host tier (window=...)` + `host-tier pageable=1 reason=pin_refused ...`；失败则记录 `pageable_failure` 并继续。
5. 若 `residency_policy.allow_pin_fallback()`：进入既有 A7 device-resident（全 VRAM）重试（仍受 `qsa_device_resident_fits` 与 `NINFER_QSA_DEVICE_RESIDENT=0` 约束）；`pin_failure` 带上 pageable 失败原因。
6. 若 pageable 尝试过但失败且 device-resident 不允许：抛 `QsaStreamTierUnavailable(what + "; pageable fallback failed: ...", auto_replan_allowed)`。
7. 其它（pageable 被显式禁用且 device-resident 不允许）：原样 `throw` pin-refused 错误。
8. device-resident 重试分配失败：`QsaStreamTierUnavailable("device-resident KV retry failed...", pin_fallback_pending && auto_replan_allowed)`。
9. device-resident fit 门拒绝（既有 `deny_reason` 分支）：`QsaStreamTierUnavailable(原消息, auto_replan_allowed)`。
10. 成功：`pageable_active` 时 `pageable_host_tier_=true`，统计 `pageable_tier_layers += indexed_layers`；自动回退（非 env_override）再 `pageable_fallbacks += 1`。

`QsaStreamRuntime::pageable_host_tier()`（`qsa_stream_runtime.h:174`）可查询最终模式；`QsaStreamLayerRuntime::host_tier->pageable_window()` 也可查。

### 1.4 日志 / 计数

- 新增/扩展（原有字段顺序不变，只在尾部追加）：
  - `[qsa-tier] window_mode=pageable ...`（构造首个 pageable tier 时一次）。
  - `[qsa-stream] host-tier pageable=1 reason=env_override|pin_refused window=... window_mib=... mirror_mib=... layers=...`
  - `[qsa-stream] layers=... ... index_total_mib=... window_mode=pageable|device-resident|default`
  - `[qsa-stream] host_tier window_blocks=... pinned_window_mib=0.0..0.0 slot_table_mib=... leaf_host_mib=... coarse_host_mib=... pinned_host_total_mib=... backing=... window_mode=pageable pageable_window_mib=... pageable_slot_table_mib=...`（pageable 时 pinned window/slot-table 不计入 pinned 总量；`window_block(s)`/`host_tier` 其余字段不变）
  - `[qsa-tier-stats] ... fallback_passes=... pageable_fallbacks=... pageable_tier_layers=...`（`NINFER_QSA_TIER_STATS=1`，每 64 pass）。
- `QsaTierCounters` 新原子计数：`pageable_fallbacks`、`pageable_tier_layers`（`qsa_tier_stats.h:29-30`，始终累加）。

## 2. 显式 env 优先级（最终）

| env | 行为 |
|---|---|
| `NINFER_QSA_STREAMED=0/1` | 既有；=0 不构造 streamed runtime；=1 不自动重规划（见 §4） |
| `NINFER_QSA_DEVICE_RESIDENT=1`（true/on/force） | 直接 device-resident（优先于 pageable；即使 pageable=1 也走全 VRAM）；失败不重规划 |
| `NINFER_QSA_DEVICE_RESIDENT=0`（false/off/no） | 禁止自动 device-resident 重试；不影响 pageable 回退；不阻止 Layer 3 重规划 |
| `NINFER_QSA_HOST_PIN_FALLBACK=0` | 禁止所有自动回退（pageable + device-resident）；不自动重规划（`qsa_stream_auto_replan_allowed_from_env()==false`） |
| `NINFER_QSA_HOST_TIER_PAGEABLE=1`（true/on/force） | 从开始强制 pageable-window（window = 预算计划窗口；仅 `host_tiered` 时有效）；失败不自动重规划 |
| `NINFER_QSA_HOST_TIER_PAGEABLE=0`（false/off/no） | 禁止自动 pageable 回退（仍可 device-resident）；自动重规划被阻断（显式 env 存在） |
| `NINFER_QSA_STREAM_SLOTS` / `NINFER_QSA_HOST_TIER_WINDOW` **operator 显式设置** | pageable 自动回退仍允许（保持 n_slots 与当前 window，仅改变 window 的存放方式）；device-resident 自动重试仍被禁止（不把 n_slots 改为 n_blocks）；Layer 3 自动重规划被禁止 |
| `NINFER_QSA_STREAM_SLOTS_DEFAULTED=1`（内部标记，非 operator 旋钮） | model_instance 的 streamed profile 默认（`apply_qsa_streamed_profile_defaults` 的 `set_env_default`）安装 `NINFER_QSA_STREAM_SLOTS` 时一并设置；使该默认不被当作显式 operator geometry（影响 `explicit_geometry` 与 `qsa_stream_auto_replan_allowed_from_env()`）。需 §4 的 model_instance patch 才会设置；未设置时默认场景仍按旧行为（pageable 自动回退仍可工作，device-resident/重规划在默认 C4+ 场景被 STREAM_SLOTS 阻断） |
| `NINFER_QSA_TEST_FORCE_REPLAN=1`（内部测试钩子，task-45） | 在 `QsaStreamRuntime` 所有运行时回退成功、构造收尾后抛 `QsaStreamTierUnavailable(replan_allowed=true)`，强制走 Layer 3 非 streamed 重规划（**绕过**下方/上面的自动重规划 env 门控，仅测试用）；unset 或 off 值关闭，默认路径不变。详见 §4.4 |
| `NINFER_QSA_TIER_RESERVE_MIB` | 默认 1300 未改 |

## 3. 统计/日志验证（lead 可跑，未由本任务运行）

host-only（独立 g++，已通过，见 §5）：
```
H:\dshworkfiles\qsa_i8_build\test_qsa_tier_policy.exe
H:\dshworkfiles\qsa_i8_build\test_qsa_kv_stream_pin_fallback.exe
H:\dshworkfiles\qsa_i8_build\test_qsa_kv_stream_chunk_plan.exe
H:\dshworkfiles\qsa_i8_build\test_qsa_rk4v4_i8.exe
```
C 轮构建后（lead）：`ctest -R "ninfer_qsa_(stream_host_tier|streamed_prepare|kv_stream_host_upload|tier_policy|kv_stream_pin_fallback)_test"` 或直接跑
`ninfer_qsa_stream_host_tier_test`（包含 task-40 refusal 块 + task-42 pageable 块，见 §5）。

GPU 验证臂（建议）：
```
# 1) 正常 pinned 路径逐位不变：不设新 env 跑 262K bench，对比已有 [qsa-tier-plan]/[qsa-stream]/[qsa-tier-stats] 日志
# 2) 强制 pageable 正确性：NINFER_QSA_HOST_TIER_PAGEABLE=1 跑同一 bench（日志 window_mode=pageable / pageable=1 reason=env_override）
# 3) 模拟 pinned 拒绝：在 24GB 卡上人为压低 pinned 可用量（或 driver 受限环境）观察
#    [qsa-stream] host-tier pinned window refused ... retrying with pageable/file host tier (window=4096)
#    [qsa-stream] host-tier pageable=1 reason=pin_refused ...
#    [qsa-tier-stats] pageable_fallbacks=... pageable_tier_layers=...
# 4) pageable + 捕获 decode：确认 host pre-pin 后 replay 正常（见 §6 风险 2）
```
预期（pageable 自动回退）：`[qsa-stream] host_tier ... pinned_window_mib=0.0..0.0 ... window_mode=pageable pageable_window_mib=<10*layers*4096*block_bytes MiB> pageable_slot_table_mib=<...>`；`backing=file|ram` 与 SSD 字段不变。

### 3.1 pageable GPU 实测命令（lead，task-45）

产物（已验证存在）：`R:\model\qwen4_35b_a3b_abliterated_q4native\qwen4_35b_a3b_abliterated_q4native.ninfer`。
二进制：用含 task-42 的 release（当前 `R:\infer-a3b-release-20261224-final7\infer-serve.exe`，manifest task212 =
commit `965ab26f8` 之后构建）；若用 console `/api/launch`，把下面的 env 加到 engine 启动环境（console 的
`NINFER_CONSOLE_TUNED=1` 43 个 tuned env 可保持）。**pageable 只需要 task-42 的二进制，无需 task-45 钩子**。

```powershell
# 基线（pinned，与现网同参）：不设 PAGEABLE，记录 [qsa-stream]/[qsa-tier-plan]/[qsa-tier-stats]
$env:NINFER_QSA_TIER_STATS   = "1"      # 每 64 QSA pass 打印 [qsa-tier-stats]
$env:NINFER_QSA_HOST_TIER_PAGEABLE = "1" # 本次实验：强制 pageable
# 可选：VRAM 紧张时把 pageable window 镜像从 680 MiB 降到 170 MiB/85 MiB（显式 window 优先）
# $env:NINFER_QSA_HOST_TIER_WINDOW = "8192"   # mirror = 10*8192*2176 B = 170.0 MiB
# $env:NINFER_QSA_HOST_TIER_WINDOW = "4096"   # mirror = 85.0 MiB
# 可选：若 free_after 进入慢区，照 WDDM 提示降 EC（例：17000 -> 15700）或关 vision/spec
# $env:NINFER_EXPERT_CACHE_MB = "15700"
& 'R:\infer-a3b-release-20261224-final7\ninfer-serve.exe' `
  'R:\model\qwen4_35b_a3b_abliterated_q4native\qwen4_35b_a3b_abliterated_q4native.ninfer' `
  --host 127.0.0.1 --port 11438 --max-context 262144 --max-concurrency 4 `
  --max-pending-requests 16 --prefill-chunk 4096 --kv-dtype rk4v4 --vision `
  --spec dflash2 --draft-tokens 4 --controller-mode auto --kv-capacity auto `
  --kv-residency-slack-mib auto --kv-evict auto --preserve-thinking `
  --default-max-tokens 32768 *> H:\TeleAgentWorks\qsa\.temp\task45\pageable-serve.log
```

（若怀疑图捕获与 mirror 的交互，可加 `--no-cuda-graph` 跑 eager 对照；见 §6 风险 2。）

期望日志字段（`pageable=1 reason=env_override`，window=32768、10 层、block_bytes=2176、n_blocks 由
`[tier-plan] ssd ... qsa_grant=...` 推得）：
```
[qsa-tier] window_mode=pageable window_blocks=32768 window_mib=680.0 mirror_mib=680.0 slot_table_mib=<...>
[qsa-stream] host-tier pageable=1 reason=env_override window=32768 window_mib=680.0 mirror_mib=680.0 layers=10
[qsa-stream] layers=... n_slots=... host_tiered=1 ... window_mode=pageable
[qsa-stream] host_tier window_blocks=32768..32768 pinned_window_mib=0.0..0.0 slot_table_mib=<...> leaf_host_mib=<...> coarse_host_mib=<...> pinned_host_total_mib=<...> backing=file window_mode=pageable pageable_window_mib=680.0 pageable_slot_table_mib=<40.0|...>
[qsa-tier-stats] ... pageable_fallbacks=0 pageable_tier_layers=10
```
- `pageable_window_mib = layers × window_blocks × block_bytes / 1048576`；默认 10×32768×2176 B = **680.0 MiB**。
  `pageable_slot_table_mib = layers × n_blocks × 4 / 1048576`：n_blocks=131072 → 5.0 MiB；n_blocks=1048576 →
  40.0 MiB（现网 C4 262K 的 `ssd qsa_grant=21760` 即 n_blocks≈1,048,576，slot-table mirror≈40 MiB）。
  `mirror_mib` 是 **VRAM** 占用（cudaMalloc），`window_mib` 是 pageable RAM 占用。
- env_override 属于 force（不是 auto fallback），所以 `pageable_fallbacks` 保持 0、`pageable_tier_layers=10`；
  自动回退（pin 被拒）才会 +1 `pageable_fallbacks`。
- 启动后：`/health ok`，发短 completion 确认 HTTP 200，记录 decode tok/s 与 pinned 基线对比。

**从代码可预判的问题（先给 lead 定位线索）**：
1. **pageable 并不省 VRAM**：window 镜像 + slot-table 镜像占 VRAM。默认 window=32768 → 680 MiB；若 operator/
   performance 预算把 window 抬到 131072 → 镜像 ≈**2724 MiB**，24GB 卡大概率 `cudaMalloc` 失败。失败路径：
   构造抛 `QsaStreamTierUnavailable(replan_allowed=false)`（`PAGEABLE` 显式），serve 启动失败并给出
    `... pageable host tier failed: ... pageable window device mirror allocation failed`，不会崩/不会静默。
   建议先按上面默认 32768 或显式 `NINFER_QSA_HOST_TIER_WINDOW=8192/4096` 运行。现网 C4 262K 的 free_after≈
   3116 MiB，加 720 MiB 镜像后预计 ≈2400 MiB（高于 slow-state warning 区，但若同时开 vision/spec 变紧）。
2. **pageable 会慢于 pinned**（fallback 路径，不要求等价）：`pin_blocks` 对每个新 pin 的 block 发一次 H2D
   （pageable 源可能 staging），`publish_mapping(stream)` 每次 `pin_blocks` 都整表 H2D（每层 n_blocks×4 B；
   n_blocks≈1M 时 4 MiB/层/次，10 层 decode 每步约 40 MiB H2D），evict/flush 多一次 D2H。预计 prefill 比 pinned
   慢得更多（每个 prefill chunk 新 pin 数百–数千 block/层）。若要优化（后续任务）：仅同步变更的 slot-table
   区间、或批量连续 slot 一次 H2D、或 pin 时对 window slot 做批量 staging；本轮不做。
3. **capture 交互**：`pin_blocks` 在 `cudaStreamIsCapturing(stream)` 为真时跳过 mirror H2D/表发布（pageable 源
   不能在 capture 中 staging），依赖每次 graph launch 前的 host pre-pin（`pre_pin_qsa_verify` /
   `decode.cpp:340/1436/1457`，均在 capture 外、同一 `device.stream`）重发。若 pageable + 图下输出异常
   （tok/s 正常但内容错乱），先加 `--no-cuda-graph` 对比：eager 正常而 graph 异常即说明某条图路径缺 pre-pin
   或流不一致（pinned 路径不受影响）。
4. **pinned 之外的 pinned 分配仍在**：C4/C8 streamed profile 默认开 `NINFER_QSA_INDEX_LEAF_HOST=1`（现网
   `ram.qsa_index_host_mib=1650`）与 `KvStreamDeviceState` ctl/miss 仍是 mapped-pinned。pageable 只替换 window+
   slot table；若测试目的是"完全无 pinned"，这两项不会消失（属 §6 风险 1，本轮未改）。若 leaf-host 的
   cudaHostAlloc 本身失败，`QsaStreamLayerRuntime` 构造抛普通 runtime_error（不是 `KvStreamHostPinRefused`），
   不会触发 pageable 回退——这是预期，需要后续把 index 平面也 pageable/device-only。

### 3.2 Layer 3 hook serve 触发命令（lead，task-45）

需要**包含 task-45 的新构建/新 release**（当前 task212 release 没有 `NINFER_QSA_TEST_FORCE_REPLAN`）。
建议先用 **C1**（`--max-concurrency 1`、可去 `--vision`/`--spec` 或用 `--no-cuda-graph` 降显存）提高非
streamed paged KV 重规划成功的概率；C4/C8 262K 的 paged KV host/VRAM 预算更大（C8 262K ≈11.4 GiB host KV），
失败时属预期，会打印 `fallback_failed`。

```powershell
$env:NINFER_QSA_TEST_FORCE_REPLAN = "1"   # 仅测试钩子；只在该进程内生效
$env:NINFER_QSA_TIER_STATS          = "1"
# 确保不要显式设置 PAGEABLE/DEVICE_RESIDENT=1；钩子本身强制 replan_allowed=true，显式 STREAMED=1 也会被
# 临时 scoped STREAMED=0 覆盖后重试（仅测试用，生产环境勿组合）。
& 'R:\infer-a3b-release-20261224-final7\ninfer-serve.exe' `
  'R:\model\qwen4_35b_a3b_abliterated_q4native\qwen4_35b_a3b_abliterated_q4native.ninfer' `
  --host 127.0.0.1 --port 11438 --max-context 262144 --max-concurrency 1 `
  --max-pending-requests 4 --prefill-chunk 4096 --kv-dtype rk4v4 `
  --controller-mode auto --kv-capacity auto --kv-residency-slack-mib auto --kv-evict auto `
  --preserve-thinking --default-max-tokens 32768 --no-cuda-graph `
  *> H:\TeleAgentWorks\qsa\.temp\task45\replan-hook-serve.log
```

（若 serve 需要 vision/spec 按现网同参也可保留；只是重试阶段显存/内存更紧。上面已去掉 `--vision`/
`--spec` 与图捕获，目的是先验证"重规划后 paged KV 能启动成功"。）

期望日志（按顺序）：
```
[qsa-tier-plan] mode=auto slots=... window=32768 ...
[qsa-stream] layers=... n_slots=... host_tiered=1 ... window_mode=default   # 第一次 streamed 构造成功
[qsa-stream] host_tier window_blocks=... ... window_mode=pinned ...
[qsa-stream] test_hook=NINFER_QSA_TEST_FORCE_REPLAN first_attempt_mode=pinned-host-tier layers=10 n_slots=...: throwing QsaStreamTierUnavailable(replan_allowed=1) for deterministic Layer-3 replan
[tier-plan] fallbacks=[ram_pin_refused->non_streamed_paged_kv] reason="QSA stream runtime: NINFER_QSA_TEST_FORCE_REPLAN=1 forced Layer-3 replan after all runtime fallbacks succeeded (test hook; simulated pin/budget exhaustion); first_attempt_mode=pinned-host-tier" max_context=262144 concurrency=1; retrying with non-streamed paged KV (host KV + SSD spill, TierBudgetPlan re-solve)
[tier-plan] ... kv_grant=... ec_grant=... used=... free_after=... rejected=0     # 第二次 construct_model_once 重新求解 TierBudgetPlan（非 streamed）
... 启动成功（/health ok），第二次没有 [qsa-tier-plan]/[qsa-stream]（STREAMED=0 → QsaStreamRuntime 提前返回）
```
若重试放不下：`[tier-plan] fallback_failed=[ram_pin_refused->non_streamed_paged_kv] reason="..."`，随后
`runtime_error: QSA streamed KV unavailable (...); non-streamed paged-KV replan failed: ...`。

钩子行为（§4.4）：`kv_stream_test_force_replan_from_env()` 解析 `1/true/on/force/yes/2` 为开，
unset/`0/false/off/no/n` 为关；`QsaStreamRuntime` 在全部 layer 构建完成、`[qsa-stream]` 日志与最终
`cudaDeviceSynchronize` 之后才检查（只读一次 static），因此**默认不设时路径不变**，设了则确定性地抛
`QsaStreamTierUnavailable(replan_allowed=true)`（不看 `qsa_stream_auto_replan_allowed_from_env()`，测试覆盖
显式 env 场景；不要在生产用）。第一次尝试的 pin/pageable/device-resident 分配在异常展开时全部释放（含
DELETE_ON_CLOSE backing 文件）。钩子只在 streamed QSA runtime 真正会构造时触发（`auto` 模式
`max_context>=131072`，或显式 `NINFER_QSA_STREAMED=1`/小于阈值时显式开）；若 `NINFER_QSA_STREAMED=0`
则本来就不走 streamed，钩子不触发。loop adapter 场景（`NINFER_LOOP_ADAPTER`）的非 streamed 重试预期失败
（legacy paged 布局不支持多 pass 表行），不要用它验钩子。

## 4. Layer 3：Program 非 streamed 重规划（model_instance.cpp 精确 patch）

**集成状态（task-45 时）**：本 patch 已由 lead 落地到 `model_instance.cpp`（commit `965ab26f8`，HEAD
`9e3f209e4`）：catch handler 在 `model_instance.cpp:9301-9358`，`set_env_default` 返回 bool 且两处
STREAM_SLOTS 默认设置 `NINFER_QSA_STREAM_SLOTS_DEFAULTED=1`（`:6377/:6476`）。下面代码保留为设计与
review 参考；行号以 task-42 提交时为准，当前请以仓库为准。

运行时已抛出 `models::text_arch::QsaStreamTierUnavailable`（`qsa_stream_runtime.h:30`，派生自
`std::runtime_error`，`replan_allowed()` 仅在自动路径为 true）。`construct_model()` 已经是所有
"重试一次"回退（expert streaming / resident expert fallback）的所在；QsaStreamRuntime 在
`create_program`→`PagedKVCache`（`decoder_state.cpp:252`）构造中抛出，未在中间层被吞掉（`create_program`
不 catch），因此异常会到达 `construct_model()`。`TierBudgetPlan` 在 `construct_model_once()` 内
（`solve_tier_budget`，当前 `model_instance.cpp:7790`）每次重新求解；临时置 `NINFER_QSA_STREAMED=0`
后 `qsa_streamed_enabled()` 为 false，`tier_input.ram.qsa_*` 块（`:7726`）跳过，走非 streamed paged KV 的
host KV + SSD spill 规划，1300 MiB reserve 逻辑不变。若该 paged plan 也放不下（C8 262K ≈11.4 GiB host KV
等），`construct_model_once` 会抛出，本 handler 转为合并错误上报，不会循环重试。

依赖：§2 的 `NINFER_QSA_STREAM_SLOTS_DEFAULTED` 标记（否则默认 C4+ 场景 `STREAM_SLOTS` 由 profile 默认
`set_env_default` 设置，会被 `qsa_stream_auto_replan_allowed_from_env()` 当作 operator geometry 而拒绝重规划）。

### 4.1 include（`model_instance.cpp` 顶部，当前 `:25-37` 的 text_arch 块之后）

```cpp
#include "models/common/text_arch/state/qsa_stream_runtime.h"
```

### 4.2 `set_env_default` 返回是否真正设置了默认（当前 `:3201` 声明、`:6277` 定义）

```cpp
// 声明
bool set_env_default(const char* name, const char* value);
```
```cpp
bool set_env_default(const char* name, const char* value) {
    if (std::getenv(name) != nullptr) { return false; }
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 0);
#endif
    return true;
}
```
其余调用点丢弃返回值不受影响。两处 `NINFER_QSA_STREAM_SLOTS` 默认（当前 `:6374` 与 `:6471`）：

```cpp
// :6374 (loop small-context)
if (set_env_default("NINFER_QSA_STREAM_SLOTS", "8192"))
    set_env_default("NINFER_QSA_STREAM_SLOTS_DEFAULTED", "1");
// :6471 (c>=4 profile knee)
if (set_env_default("NINFER_QSA_STREAM_SLOTS", std::to_string(qsa_slots).c_str()))
    set_env_default("NINFER_QSA_STREAM_SLOTS_DEFAULTED", "1");
```

### 4.3 `construct_model()` 新 catch handler（当前 `:9277-9280`，加在 `catch (const std::invalid_argument&)` 之前）

```cpp
ConstructedModel construct_model(EngineOptions& options, DeviceContext& device) {
    try {
        return construct_model_once(options, device);
    } catch (const models::text_arch::QsaStreamTierUnavailable& error) {
        // task-42 (A7 Layer 3): streamed QSA host tier exhausted its in-runtime fallbacks
        // (pinned shrink ladder -> pageable window -> device-resident fit gate). Replan the same
        // scene as non-streamed paged KV (host KV + SSD spill, same max_context). Explicit
        // operator storage/fallback envs are encoded in replan_allowed(); never override them.
        if (!error.replan_allowed()) throw;
        // Scoped NINFER_QSA_STREAMED=0: qsa_streamed_enabled() reads it at every planning site;
        // the partially materialized model unwinds here and construct_model_once() re-solves the
        // TierBudgetPlan for the paged-KV layout. Restore the operator env on scope exit.
        class ScopedNonStreamedQsa {
        public:
            ScopedNonStreamedQsa() {
                const char* v = std::getenv("NINFER_QSA_STREAMED");
                had_ = v != nullptr;
                if (had_) saved_ = v;
#if defined(_WIN32)
                _putenv_s("NINFER_QSA_STREAMED", "0");
#else
                setenv("NINFER_QSA_STREAMED", "0", 1);
#endif
            }
            ~ScopedNonStreamedQsa() {
#if defined(_WIN32)
                _putenv_s("NINFER_QSA_STREAMED", had_ ? saved_.c_str() : "");
#else
                if (had_) setenv("NINFER_QSA_STREAMED", saved_.c_str(), 1);
                else unsetenv("NINFER_QSA_STREAMED");
#endif
            }
            ScopedNonStreamedQsa(const ScopedNonStreamedQsa&) = delete;
            ScopedNonStreamedQsa& operator=(const ScopedNonStreamedQsa&) = delete;
        private:
            bool had_ = false;
            std::string saved_;
        } non_streamed_qsa;
        EngineOptions replanned = options;
        std::fprintf(stderr,
                     "[tier-plan] fallbacks=[ram_pin_refused->non_streamed_paged_kv] "
                     "reason=\"%s\" max_context=%u concurrency=%u; retrying with non-streamed "
                     "paged KV (host KV + SSD spill, TierBudgetPlan re-solve)\n",
                     error.what(), options.max_context, options.max_concurrency);
        std::fflush(stderr);
        try {
            auto constructed = construct_model_once(replanned, device);
            options = replanned;
            return constructed;
        } catch (const std::exception& retry_error) {
            std::fprintf(stderr,
                         "[tier-plan] fallback_failed=[ram_pin_refused->non_streamed_paged_kv] "
                         "reason=\"%s\"\n",
                         retry_error.what());
            std::fflush(stderr);
            throw std::runtime_error(
                std::string("QSA streamed KV unavailable (") + error.what() +
                "); non-streamed paged-KV replan failed: " + retry_error.what());
        }
    } catch (const std::invalid_argument& error) {
        ... // 原有 expert-streaming / KV-capacity fallbacks 不动
```

说明：
- `replan_allowed()` 为 false 的情形（显式 `NINFER_QSA_STREAMED` 任一值、`NINFER_QSA_DEVICE_RESIDENT=1`、
  `NINFER_QSA_HOST_TIER_PAGEABLE` 任一值、`NINFER_QSA_HOST_PIN_FALLBACK=0`、显式
  `NINFER_QSA_STREAM_SLOTS`/`NINFER_QSA_HOST_TIER_WINDOW`）直接 `throw` 原 typed error（仍是
  `std::runtime_error`，消息与旧版一致并附加 pageable 失败原因）；`is_active()` 等外层 `catch
  (invalid_argument)` 不受影响。
- 重试期间 `STREAMED=0`：`apply_qsa_streamed_profile_defaults` 因 `qsa_stream_profile==false` 提前返回；
  第一次尝试已写入的 streamed 默认 env（`NINFER_QSA_HOST_TIER=1`、`NINFER_QSA_INDEX_Q8/COARSE/...`、
  已 default 的 `NINFER_QSA_STREAM_SLOTS`）在非 streamed 路径不被读取/忽略，不需要回滚；operator 原本显式设置的
  值未被覆盖（`set_env_default` 只在未设置时写）。
- 日志标记：`[tier-plan] fallbacks=[ram_pin_refused->non_streamed_paged_kv] ...`；失败时
  `[tier-plan] fallback_failed=[...] reason="..."`。如需 telemetry，可在 `/control/state.tiers` 的 fallback 字段
  消费这两行（该字段属 telemetry task，本任务未接）。
- 未应用该 patch 时：运行时仍是 `QsaStreamTierUnavailable`（可被任何 `catch (std::exception&)` 捕获），不
  会崩溃或静默；只是不会自动重规划。

### 4.4 task-45：Layer 3 确定性测试钩子 `NINFER_QSA_TEST_FORCE_REPLAN`

- 位置：helper `kv_stream_test_force_replan_from_env()`（`src/ops/softmax_attention/qsa/kv_stream_pin_fallback.h:173`）
  + `QsaStreamRuntime` 构造末尾（`src/models/common/text_arch/state/qsa_stream_runtime.cpp:824-851`，在全部
  回退/日志与最终 `cudaDeviceSynchronize` 之后）。`static const bool qsa_test_force_replan` 每进程只解析
  一次；不设置时行为与 task-42 完全一致（默认路径不进入 hook 分支）。
- 触发：`NINFER_QSA_TEST_FORCE_REPLAN=1/true/on/force/yes/2`（unset/`0/false/off/no/n` = 关）。
  `QsaStreamRuntime` 构造成功（pinned window / pageable / device-resident 任一模式均可）后：
  - 打印 `[qsa-stream] test_hook=NINFER_QSA_TEST_FORCE_REPLAN first_attempt_mode=<pinned-host-tier|pageable|device-resident|host-pool> layers=<n> n_slots=<n>: throwing QsaStreamTierUnavailable(replan_allowed=1) for deterministic Layer-3 replan`；
  - 抛 `QsaStreamTierUnavailable("QSA stream runtime: NINFER_QSA_TEST_FORCE_REPLAN=1 forced Layer-3 replan after all runtime fallbacks succeeded (test hook; simulated pin/budget exhaustion); first_attempt_mode=<mode>", true)`。
- `replan_allowed` **恒为 true**（任务要求）：这是显式测试 override，绕过
  `qsa_stream_auto_replan_allowed_from_env()` 的显式 env 限制，因此即使 serve 命令带着显式
  `NINFER_QSA_STREAM_SLOTS`/`NINFER_QSA_STREAMED=1` 等也能触发 `model_instance.cpp:9304` 的 catch →
  scoped `NINFER_QSA_STREAMED=0` → `construct_model_once` 重试。生产路径（未设置钩子）仍严格按
  `replan_allowed()` 的 env 门控。**仅测试/诊断使用，不要写进 recipe/serve 默认 env**。
- 第一次尝试的分配在异常展开时释放（`layers_`/`host_tier`/backing `DELETE_ON_CLOSE` 文件等）；重试走
  `construct_model_once` 重新求解 `TierBudgetPlan` 并走非 streamed paged KV（host KV + SSD spill，同
  max_context，1300 MiB reserve 不变）；若放不下则 `[tier-plan] fallback_failed=[ram_pin_refused->non_streamed_paged_kv]`。
- 仅在 streamed QSA runtime 本来会被构造时触发（`qsa_streamed_enabled(controller_mode, max_context)`；
  auto 模式 `max_context>=131072`）。`NINFER_QSA_STREAMED=0` 时不会构造 → 钩子不触发（正常，本来就非
  streamed）。`NINFER_LOOP_ADAPTER` 场景的非 streamed 重试预期失败（legacy paged 布局不支持多 pass 表行）。

## 5. 测试

独立 g++ 编译（`H:\dshworkfiles\qsa_i8_build\`，headless host，无需 GPU）：
- `test_qsa_kv_stream_pin_fallback.cpp`（`pageable_policy()`、`auto_replan_policy()`、task-45 新增
  `force_replan_hook()`）：
  - pageable 默认/force=1/off=0、`HOST_PIN_FALLBACK=0` 阻断、显式 `STREAM_SLOTS` 不阻断 pageable、
    `DEVICE_RESIDENT=0` 不阻断 pageable、`STREAMED/DEVICE_RESIDENT=1/PAGEABLE/STREAM_SLOTS/WINDOW` 阻断
    auto replan、`STREAM_SLOTS_DEFAULTED=1` 标记不被当作显式 geometry。
  - task-45 `force_replan_hook()`：默认 off；`1/true/on/force/yes/2` 为 on；`0/false/False/off/no/n` 为 off；
    与 auto-replan env 门控相互独立（显式 `STREAMED=1` 下门控仍 false，但钩子 helper 仍 on——运行时据此传
    `replan_allowed=true`）；clear 后回到 off。
  - 输出（task-45 复跑，exit 0）：`OK qsa_kv_stream_pin_fallback (default on failure only; explicit STREAM_SLOTS / HOST_TIER_WINDOW suppress device-resident, not pageable; DEVICE_RESIDENT forces; PAGEABLE auto after ladder / forced=1 / off=0; auto-replan env gate; TEST_FORCE_REPLAN hook parse; C1 262K=2720.0 MiB C8 262K=21760.0 MiB)`。
- `test_qsa_tier_policy.cpp`、`test_qsa_kv_stream_chunk_plan.cpp`、`test_qsa_rk4v4_i8.cpp` 仍通过（未改断言）。
- `tests/ops/softmax_attention/qsa/test_qsa_stream_host_tier.cpp` 新增 task-42 pageable 块（:322 起，位于
  task-40 refusal 块 :501 之前）：
  - `KvStreamHostTier pt(10,64,3,nullptr,true)`：pageable 标志/几何；`write_backing_block` → `pin_block(0..2)`
    → `window_block`/`window_device_base`（D2H）字节一致 + `device_slot_table`（D2H）值正确；
    kernel 风格写 mirror → `flush_block` D2H 后 backing 正确；dirty victim（`mark_dirty_global(2)` +
    `pin_block(3)`）与 batch `pin_blocks({4,5},2,0)`（流 0 H2D 异步 + 表发布）驱逐后 backing/窗口/设备
    mirror 字节正确；`upload_blocks_to_device(...,0)`（pageable 下 mirror→device slots D2D）内容正确；
    `flush_all` D2H 后 backing 正确。
  - 独立 scope：`resize_window` 4→2 保留 2/驱逐 2，device 写入的 retained 字节进 host window、evicted 字节
    进 backing、新 mirror retained 字节正确；grow 2→5 保留映射；`drop_window_mappings` 后 flush retained
    到 backing、slot table host/device 清空、free_slots=5。
  - 注意：此测试需要 CUDA 运行时（lead 在 GPU 环境运行）；本任务只做了 g++ `-fsyntax-only`（exit 0）。
- task-45 复跑：`test_qsa_kv_stream_pin_fallback.cpp`（-O2 -Wall -Wextra，exit 0）；
  `qsa_stream_runtime.cpp` 在 task-45 修改后重新 `-fsyntax-only`（-Wall -Wextra，exit 0；仅 CUDA 头
  `__cdecl redefined` 既有警告）。
- 语法检查（g++ `-std=c++20 -fsyntax-only -I src -I include -I third_party -I <CUDA include>`）：
  `kv_stream_host_tier.cpp` exit 0、`qsa_stream_runtime.cpp` exit 0、`qsa_layer.cpp` exit 0；
  `test_qsa_stream_host_tier.cpp`/`test_qsa_kv_stream_host_upload.cpp`/`test_qsa_stream_runtime_resize.cpp`
  exit 0。

## 6. 残余 / 风险

1. **pinned 之外的分配仍可能是 mapped-pinned**：`KvStreamDeviceState` 的 ctl/miss 列表（`host_visible_control=true`）
   以及 index leaf/coarse host 平面（若开启）仍用 `cudaHostAllocMapped`。若这些也失败，`build_pageable_layers`
   失败 → 页面回退不适用 → 走既有 device-resident（host_visible_control=false）或 Layer 3/错误。本轮只把 window
   与 slot table 变为 pageable，符合任务范围；如需彻底无 pinned，需给 DeviceState 加 device-only ctl+D2H 路径
   （大改，未做）。
2. **stream 捕获期间的 pageable 镜像**：`pin_blocks` 在检测到 `cudaStreamIsCapturing(stream)` 时跳过
   H2D/表发布（捕获中不能从 pageable 源拷贝）。正确性依赖 decode 的 host pre-pin（`pre_pin_qsa_verify`、
   decode.cpp:340/1436/1457 的 `pin_blocks` 调用在每次 graph launch 前、capture 外执行）重新发布镜像与 slot 表。
   若未来新增一条"捕获后不 pre-pin 直接 replay"的 QSA 图路径，pageable 模式会读到旧 mirror；建议 lead 在
   pageable 捕获验证失败时检查是否所有图 launch 都有 host pre-pin。显式 `NINFER_QSA_HOST_TIER_PAGEABLE=1` 的
   性能/捕获行为也受此影响（正常 pinned 路径无此变化）。
3. **pageable 性能未测（task-45 给 lead 的预判）**：pageable window 每次 pin 新块多一次 H2D（pageable 源
   可能同步 staging），每次 `pin_blocks` 都整表 H2D slot-table（n_blocks≈1M 时 4 MiB/层/次，10 层≈40 MiB/
   decode step），每次 flush/evict/resize 多一次 D2H；是 fallback 路径，正常 pinned 路径零变化。预计
   prefill 比 pinned 慢得更多（每 chunk 新 pin 数百–数千 block/层）。`[qsa-tier] window_mode=pageable` 与
   `[qsa-tier-stats]` 可用于对照；未跑 GPU 基准。若实测退化不可接受，后续可做：只同步变动的 slot-table
   区间/只在新 pin 时发布、把 window slot 批量连续分配后一次 H2D、或 slot table 保持 mapped-pinned（
   40 MiB 小分配）。本轮不改。
4. **Layer 3 已接线（task-42 后由 lead 在 `965ab26f8` 落地）+ task-45 钩子**：`model_instance.cpp:9301-9358`
   catch `QsaStreamTierUnavailable` → scoped `NINFER_QSA_STREAMED=0` 重试；`set_env_default` 返回 bool +
   `NINFER_QSA_STREAM_SLOTS_DEFAULTED` 标记（`:6377/:6476`）。**GPU 端到端尚未实测**：task-45 的
   `NINFER_QSA_TEST_FORCE_REPLAN=1` 提供确定性触发（§3.2/§4.4）。预判风险：
   (a) C4/C8 262K 非 streamed paged KV 预算可能放不下（C8 262K host KV ≈11.4 GiB；重试会重新 TierBudgetPlan，
   失败时 `fallback_failed` + 合并错误，不循环）——先 C1 验证；
   (b) 第一次 `apply_qsa_streamed_profile_defaults` 写入的 streamed 默认 env（如 `NINFER_KV_AUTO_LANE_TOKENS=max`、
   `NINFER_STATE_IMAGE_DEVICE_SLOTS=1`、`NINFER_QSA_*`）在重试中保留；非 streamed 路径会忽略 QSA 专属项，但
   `NINFER_KV_AUTO_LANE_TOKENS=max` 会让非 streamed paged KV 按每 lane 完整 max_context 规划（更紧），这是
   paged 重试更容易失败的原因之一（若要放宽可在 catch 里同时临时还原该默认，本轮未做，需 lead 决定）；
   (c) `normalize_engine_options` 首次规划出的 expert cache/容量选择不会重跑，只重跑 `construct_model_once`，
   与已有 expert fallback 同一层次；
   (d) 钩子绕过 env 门控且会覆盖显式 `STREAMED=1`（仅测试用），不要用于生产/性能测试。
5. **checkpoint 导出同步开销**：pageable 下 `flush_block` 每块一次 `cudaDeviceSynchronize()`（pageable 专用；
   pinned 路径不变），只在 checkpoint 导出/fallback prepare 路径。
6. 运行时窗口 resize（`resize_capacity`）在 pageable 下会临时 D2H/H2D 所有已映射 slot，代价与 window 内容成正比；
   resize 本就有 device idle 契约，正常。
7. `NINFER_QSA_SSD_GROW_REFUSE_AFTER` 等 task-40 行为在 pageable 下同样有效（拒绝路径先 reserve，未动 mirror/
   host/dirty 标志）。
8. `NINFER_QSA_TEST_FORCE_REPLAN` 是内部测试钩子（不在 recipe/serve 默认可选 env 中）；task-45 之后若 lead
   需要自动化 gate，可把 §3.2 的 serve 命令 + 日志断言收进 `tools/gates`（本轮未加脚本）。

## 7. 本轮改动文件

- `src/ops/softmax_attention/qsa/kv_stream_pin_fallback.h`：`KvStreamPageablePolicy` / `kv_stream_pageable_policy_from_env()`
  / `qsa_stream_auto_replan_allowed_from_env()`；`explicit_geometry` 支持 `NINFER_QSA_STREAM_SLOTS_DEFAULTED` 标记。
- `src/ops/softmax_attention/qsa/kv_stream_host_tier.h/.cpp`（在 task-40 的 `KvStreamHostSsdRefused`/`try_*` 之上）：
  pageable window/slot-table 模式、镜像同步、析构/移动/清理、resize、日志、`publish_mapping(stream)`。
- `src/ops/softmax_attention/qsa/qsa_tier_stats.h`：`pageable_fallbacks` / `pageable_tier_layers` 计数与日志追加。
- `src/models/common/text_arch/state/qsa_stream_runtime.h/.cpp`：`QsaStreamTierUnavailable`、`pageable_window`
  参数/`pageable_host_tier()`、Layer 2 回退阶梯、typed 错误、日志/计数。
- `tests/ops/softmax_attention/qsa/test_qsa_stream_host_tier.cpp`：pageable GPU 测试臂。
- `tests/ops/softmax_attention/qsa/test_qsa_kv_stream_pin_fallback.cpp`：pageable/replan/default-marker 策略断言。
- task-45（本轮）：`kv_stream_pin_fallback.h` 新增 `kv_stream_test_force_replan_from_env()`；
  `qsa_stream_runtime.cpp` 构造末尾新增 `NINFER_QSA_TEST_FORCE_REPLAN` 钩子；`test_qsa_kv_stream_pin_fallback.cpp`
  新增 `force_replan_hook()`；本文件 §3.1/§3.2/§4.4/§5/§6 更新。
- 新增本文件。未改 `qsa_layer.cpp`（Layer 2 无需改它：它只用 `window_device_base()`/`device_slot_table()`）。
- 未改 `docs/maintainer/qsa-three-tier-policy-2026-12-31.md`（其 §3.2/§3.3 的设计由本文件 §1/§4 落地并取代）。
