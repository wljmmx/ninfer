# QSA A7 Layer 2 pageable-window tier + Layer 3 Program 非 streamed 重规划（task-42）

- 日期：2026-12-31。基线 HEAD `a9ba90b59`（工作树含其他 task 的未提交改动；本任务只改本文件 §7 列出的文件）。
- 依据：`docs/maintainer/three-tier-memory-design-2026-12-31.md` §3.1/§4；前序 task-22（A3/A7）、task-28
  （三层策略，`docs/maintainer/qsa-three-tier-policy-2026-12-31.md`）、task-37（SSD 统一策略）、
  task-40（SSD grow refusal hardening，`KvStreamHostSsdRefused` + `try_*`）。
- 未跑构建/GPU/未提交；`kv_stream_host_tier.cpp`、`qsa_stream_runtime.cpp`、`qsa_layer.cpp` 通过 g++
  `-fsyntax-only`；4 个 host 测试（tier policy / pin fallback / chunk plan / rk4v4 i8）通过；CUDA 测试
  `test_qsa_stream_host_tier.cpp` / `test_qsa_kv_stream_host_upload.cpp` /
  `test_qsa_stream_runtime_resize.cpp` / `test_qsa_streamed_prepare.cpp`（需 `-I tests` 以找到
  `ops/op_tester.h`）通过 g++ `-fsyntax-only`；本轮未改这些既有测试文件（除新增 pageable 臂的
  `test_qsa_stream_host_tier.cpp`）。
- 未改 `model_instance.cpp` / `controller_recipe.h` / `build-win` / `release` / live。

## 0. 结论速览

| 项 | 状态 |
|---|---|
| Layer 1 缩小 pinned window（262144→…→4096） | 前序已有，保留 |
| **Layer 2 pageable-window**：pinned window 分配/UVA 注册失败时改用 pageable host window + `cudaMalloc` device mirror（slot table 同样 pageable host + device mirror），保留 window 语义/统计/日志/SSD backing | **已实现**（`kv_stream_host_tier.{h,cpp}`、`qsa_stream_runtime.{h,cpp}`、`qsa_tier_stats.h`、`kv_stream_pin_fallback.h`） |
| **Layer 3 Program 非 streamed 重规划** | 运行时侧接口已实现：`QsaStreamTierUnavailable`（`qsa_stream_runtime.h:30`）+ `qsa_stream_auto_replan_allowed_from_env()`（`kv_stream_pin_fallback.h:150`）；`model_instance.cpp` 的精确 patch 见 §4（需 lead 应用，不在本任务写范围） |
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

## 4. Layer 3：Program 非 streamed 重规划（model_instance.cpp 精确 patch）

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

## 5. 测试

独立 g++ 编译（`H:\dshworkfiles\qsa_i8_build\`，headless host，无需 GPU）：
- `test_qsa_kv_stream_pin_fallback.cpp`（新增 `pageable_policy()` :153、`auto_replan_policy()` :213）：
  - pageable 默认/force=1/off=0、`HOST_PIN_FALLBACK=0` 阻断、显式 `STREAM_SLOTS` 不阻断 pageable、
    `DEVICE_RESIDENT=0` 不阻断 pageable、`STREAMED/DEVICE_RESIDENT=1/PAGEABLE/STREAM_SLOTS/WINDOW` 阻断
    auto replan、`STREAM_SLOTS_DEFAULTED=1` 标记不被当作显式 geometry。
  - 输出：`OK qsa_kv_stream_pin_fallback (default on failure only; explicit STREAM_SLOTS / HOST_TIER_WINDOW suppress; DEVICE_RESIDENT forces; PAGEABLE auto after ladder / forced=1 / off=0; C1 262K=2720.0 MiB C8 262K=21760.0 MiB)`。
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
3. **pageable 性能未测**：pageable window 每次 pin 新块多一次 H2D（pageable 源可能同步 staging），每次
   flush/evict/resize 多一次 D2H；是 fallback 路径，正常 pinned 路径零变化。`[qsa-tier] window_mode=pageable`
   与 `[qsa-tier-stats]` 可用于对照；未跑 GPU 基准。
4. **Layer 3 未接线**：`model_instance.cpp` patch 已在 §4 给出但未应用（写范围外）。另需 `set_env_default`
   返回值 + `NINFER_QSA_STREAM_SLOTS_DEFAULTED` 标记，否则默认 C4+ 场景（profile 默认 STREAM_SLOTS）会阻断
   自动 device-resident 与自动重规划（pageable 自动回退仍可用）。`normalize_engine_options` 首次规划出的
   expert cache/容量选择在重试中是否会随非 streamed 重新 normalize：patch 只重跑 `construct_model_once(replanned)`，
   与已有 expert fallback 同一层次；若 lead 需要更彻底的"从 normalize 重来"，可在 model_instance 外层再做一次。
5. **checkpoint 导出同步开销**：pageable 下 `flush_block` 每块一次 `cudaDeviceSynchronize()`（pageable 专用；
   pinned 路径不变），只在 checkpoint 导出/fallback prepare 路径。
6. 运行时窗口 resize（`resize_capacity`）在 pageable 下会临时 D2H/H2D 所有已映射 slot，代价与 window 内容成正比；
   resize 本就有 device idle 契约，正常。
7. `NINFER_QSA_SSD_GROW_REFUSE_AFTER` 等 task-40 行为在 pageable 下同样有效（拒绝路径先 reserve，未动 mirror/
   host/dirty 标志）。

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
- 新增本文件。未改 `qsa_layer.cpp`（Layer 2 无需改它：它只用 `window_device_base()`/`device_slot_table()`）。
- 未改 `docs/maintainer/qsa-three-tier-policy-2026-12-31.md`（其 §3.2/§3.3 的设计由本文件 §1/§4 落地并取代）。
