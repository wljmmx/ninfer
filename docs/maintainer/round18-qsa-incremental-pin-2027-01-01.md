# Round 18 / task-98：QSA host-tier 增量 pin 支持非全表窗口（mapping/eviction epoch）

- 工作树：`H:\TeleAgentWorks\perf-regress`（HEAD `9c007b5bf`；未 commit）。同步 5 个源文件到
  `H:\repo-current` 构建。未改显存/WDDM 默认、FFN、CLI。
- 文档：`docs/maintainer/round18-qsa-incremental-pin-2027-01-01.md`

## 0. 问题与目标

长上下文 decode 的 host 瓶颈已在 live 确认：110K DFlash2 d7 decode 40–52 tok/s，req#19
`decodehost 15.0s / devwait 0.287s`（host 占 98%）。受控基线 construction geometry（window
32768）108K cached decode 65.9 tok/s、accept 18.2%、decodehost 954ms/64tok。`NINFER_HL_PIN_INCREMENTAL=1`
（recipe 已设）原本只允许在 `window_blocks >= n_blocks`（32768/131072 >= 1,048,576 不成立）
时启用 eager/captured 增量 pin；live state=1 QSA `32768/131072` 下每轮每层仍重建
`rows × visible_blocks` 的 pin vector（108K≈27.1K blocks/row）并 `pin_blocks` 全量两遍扫描，
导致 eager QSA host-tier direct 分支（`qsa_layer.cpp` ~1090-1134）每 token 每层 O(visible)
host 工作。captured `decode.cpp` 的 host-leg pre-pin 同理。

本轮让增量 pin 在**非全表窗口**下也安全：为 `KvStreamHostTier` 增加 mapping/eviction epoch，
任何移除/重键已有窗口映射的动作都递增；增量缓存按 tier identity + process-wide window epoch +
tier mapping epoch + active row geometry 维护每行已 pin 的连续前缀，只 pin 新尾巴；epoch 变化
（外部 eviction 或本次 pin 内 eviction）清空缓存并在下一步回退全量 pin。

## 1. 改动

### 1.1 `src/ops/softmax_attention/qsa/kv_stream_host_tier.{h,cpp}`
- 新增公开只读 `std::uint64_t mapping_epoch() const noexcept`（私有成员 `mapping_epoch_`，
  move ctor/赋值携带并清零 moved-from）。
- **递增点**（任何已有窗口映射被移除/重键）：
  - `release_slot(slot)`：仅当 `slot_block_[slot] >= 0`（确有 live victim）时释放并
    `++mapping_epoch_`；空 slot 的 `release_slot`/新分配空闲 slot **不**递增（否则每个新
    block 都会动 epoch，增量永不生效）。`pin_block_host()` 的 victim 释放、`pin_blocks()` 的
    pre-reservation victim 释放都走这里，因此 `pin_blocks()` 内 eviction 也会递增。
  - `reset()`：清空全部 slot 映射时 `++mapping_epoch_`（constructor 首次 reset 与
    `drop_window_mappings()` 都覆盖；`drop_window_mappings()` 另有既有 `g_window_epoch` bump）。
  - `resize_window()`：新窗口提交成功后 `++mapping_epoch_`（即使保留映射保持 slot 索引，窗口
    geometry 已变，保守回退全量）。
  - `flush_block/flush_all` 只写回不清映射、`publish_mapping` 只发布映射，不递增。
- 未改变 `pin_blocks`/`pin_block_host` 的 eviction/flush/guard/stream 语义；epoch 是 host 线程
  普通 `uint64_t`（与 `pin_epoch_` 同约定，所有 pin/resize/drop 调用都在 engine worker/捕获
  pre-pin host 串行路径）。

### 1.2 `src/models/common/text_arch/state/qsa_stream_runtime.h`
- 新增 `struct QsaEagerPinCache { tier_identity, window_epoch, mapping_epoch, table_rows,
  blocks_per_row, passes, lane_slots, max_concurrency, prefix }`；
  `QsaStreamLayerRuntime` 用 `QsaEagerPinCache eager_pin_cache` 替换旧的
  `eager_pin_window_epoch/eager_pin_prefix`（旧字段只在 qsa_layer 使用）。
- 保留旧 `qsa_eager_pin_incremental_step(epoch, prefix, ...)` 签名（全表窗口无 eviction 语义，
  既有 host 测试仍原样通过）。
- 新增 eviction-aware 重载：
  `qsa_eager_pin_incremental_step(QsaEagerPinCache& cache, const void* tier_identity,
  window_epoch, table_rows, blocks_per_row, visible_blocks, passes, lane_slots,
  max_concurrency, pin, mapping_epoch_now)`：
  1. shape 判断：tier 指针、window epoch、mapping epoch（调用前读）、table_rows、
     blocks_per_row、passes、lane_slots、max_concurrency、prefix.size 全部一致才复用；
     任一变化 → `prefix.assign(table_rows, 0)`（全量重 pin）并提交新 key（先分配 prefix 再
     发布 key，bad_alloc 不会留下半重置状态）。
  2. 按 active rows/passes 只生成 `[prefix[row], visible_blocks)` 的 tail globals，调用
     `pin(globals,count)`（调用一次）。
  3. **pin 返回后重新读取 mapping epoch**：若与 pin 前不同（本次 pin 触发 eviction/其它
     row 被驱逐），清空全部 prefix 并记录新 epoch 后返回，不提交本次 advances；下一步
     prefix=0 → 全量重 pin。
  4. epoch 未变才把各 active row prefix 提升到 visible_blocks（与旧 helper 相同：short
     prefix/rollback 不降低 prefix，pin 抛异常时不推进，重试安全）。
- 语义：`NINFER_HL_PIN_INCREMENTAL` 仍默认 off（false 走原全量构建路径），recipe/console
  设 1 时启用；不再要求 `window_blocks >= n_blocks`。conservative direct 条件仍保证当前 active
  rows 的 `visible_blocks <= window_blocks / total_rows`，所以正常增长只 pin 每 token 新尾巴；
  非 conservative/capture 场景即使频繁 eviction，也只是每步清 cache→全量 pin（与旧行为同复杂度，
  且 pin_blocks 本身保证正确性）。

### 1.3 `src/models/qwen3_8_flash/execution/qsa_layer.cpp`
- eager direct 分支 `incremental = eager_pin_incremental`（去掉 `tier->window_blocks() >=
  stream_runtime->n_blocks()` gate）；调用新 helper，tier identity=`tier`，window
  epoch=`qsa_host_tier_window_epoch()`，mapping epoch getter=`tier->mapping_epoch()`，
  pin callback 仍 `tier->pin_blocks(globals,count,s)`。
- 保留非 incremental 的全量 `pins.reserve(total_rows*visible_blocks)` 路径与后续 dirty-mark
  逻辑不变；direct 之前的 `conservative` 判定未改；未改 route/demand 分支。
- 其它 qsa_layer 中 `pin_blocks` 调用（demand path `tier->pin_blocks(globals...)` 等）未改，
  它们同样会推进 tier mapping epoch，使任何增量缓存自动失效。

### 1.4 `src/models/common/text_arch/program/decode.cpp`（captured / host-leg pre-pin）
- 去掉 captured `incremental` 的“每个 tiered layer 必须 window_blocks >= n_blocks” gate。
- `PinPrefixState` 新增 `std::vector<std::uint64_t> mapping_epochs`（每 tiered layer 一项）；
  rebuild shape 时读取 `layer.host_tier->mapping_epoch()`；shape_ok 增加 sizes 校验。
- 每层 pin 前：若 `mapping_epochs[index] != layer.host_tier->mapping_epoch()`，清空该层 prefix
  （全量重 pin）并更新 epoch；pin 后若 mapping epoch 变化（pin_blocks 内 eviction，可能是本前缀
  较早 block 被驱逐），清空 prefix、更新 epoch 并 `continue`，不提交 advances；否则提交
  advances。tier 指针/窗口 epoch/table_rows/blocks_per_row 仍按旧 shape 校验；每层独立 epoch
  使其他层 eviction 不会误伤（每层一个 KvStreamHostTier）。
- 未改 `pin_plan` 生成、dirty mark、capture/prepare 其它路径。

### 1.5 `tests/ops/softmax_attention/qsa/test_qsa_eager_pin.cpp`
- 保留既有 5 组旧 helper 测试（旧签名/全表语义不变）。
- 新增 `eviction_aware_incremental_pin()`（6 组场景）：
  - partial window 首步全 pin、稳定 epoch 下增长只 pin tail；
  - pin 内 eviction（callback 递增 mapping epoch）：本次 tail 请求仍发出、prefix 清空并记录
    新 epoch；下一步全量重 pin；
  - 外部/另一 row 引起的 mapping epoch bump（visible 未增长）→ 全量重 pin；
  - window epoch bump → 全量重 pin；
  - tier identity 改变 → 全量重 pin；active row geometry（lanes 2→4）改变 → 全量重 pin；
  - pin 抛异常且同时 eviction：异常传播，下一步看到 epoch 变化做全量重 pin。

## 2. 测试与构建

- host 测试（g++，纯 header/无 GPU）：
  `g++ -std=c++20 -O2 -I src -I include -I third_party ... tests/ops/softmax_attention/qsa/test_qsa_eager_pin.cpp`
  → exit 0，运行输出 **`QSA eager pin cursor: PASS`**（含新 eviction-aware 场景）。
- MSVC 构建测试目标：`ninja -C build-win ninfer_qsa_eager_pin_test` exit 0；运行
  `build-win/tests/ninfer_qsa_eager_pin_test.exe` 输出 **`QSA eager pin cursor: PASS`** exit 0。
- 构建：源文件已同步到 `H:\repo-current`（`H:\repo-current` 与 `perf-regress` 目标 5 文件基线
  本一致，仅本轮差异；无 CMake 改动）。`ninja -C build-win ninfer-serve`：首次运行完成
  522 个 ninja step（含 `ninfer_ops/lib` 的 CUDA 目标重编与 host 目标编译；没有 CMake 重新
  生成/没有改 CMakeLists/CUDA 源），`src/ops/ninfer_ops.lib`（19:40:36）、
  `ninfer_model_runtime.lib`（19:40:46）、`ninfer_engine.lib`（19:40:47）/`ninfer_serve.lib`
  （19:40:53）均成功重编链接；最终 `apps/ninfer-serve.exe` 首次链接因 exe 被占用报 LNK1104，
  占用释放后重试 `ninja -C build-win ninfer-serve` exit 0，`apps/ninfer-serve.exe` 于
  **2027-01-01 19:41:26** 重链（475,464,704 bytes）。本轮只改了 5 个源文件，未触发/修改
  CMake 配置。
- 未 commit。

## 3. 风险与注意

- **正确性边界**：增量缓存只跳过已映射的连续前缀；`pin_blocks()` 仍会校验/映射每个请求的
  block，若 `pin_blocks()` 内任何 victim 释放（`release_slot` live mapping）则 epoch 前进，
  pin 后检测到即清空 prefix，下一步全量重 pin。所有映射移除路径已审计：`release_slot`（含
  pin_block_host/pin_blocks victims）、`reset()`、`resize_window()`；`drop_window_mappings`
  经 reset 覆盖。flush 不清映射、不递增。
- **保守性/性能**：partial window 下若每步都发生 eviction（例如 visible 超过窗口容量或大量
  陈旧映射占窗口），每步会先 tail pin、检测 epoch 变化清 cache、下一步全量 pin（额外一次
  pin_blocks 扫描）。这最多回到旧全量路径的量级，不会比旧行为更慢很多；live 108K
  window=131072、active rows 几行时 visible 总量远小于窗口，预期能持续增量。
- **non-conservative/capture 场景**：不依赖 direct 的 conservative 条件保证正确性；epoch 机制
  允许任何窗口大小，最坏退化为全量重 pin。captured 路径的 `pin_prefix_state` 是 static 缓存，
  已包含 tier 指针、window epoch、table geometry 校验 + 每层 mapping epoch；runtime 重建且
  指针复用由 window epoch（graphs.cpp capture generation bump）与各 tier mapping epoch 兜底。
- **线程/顺序**：eager qsa_layer 与 captured decode pre-pin 都在 engine worker/捕获 host 阶段
  串行调用同一 tier 的 pin/resize/drop；`mapping_epoch_` 普通 uint64_t 与既有 `pin_epoch_`
  约定一致。若未来并发调用 pin/drop，需要把 epoch 改为 atomic（本轮不改变现有锁/线程模型）。
- **向后兼容**：`NINFER_HL_PIN_INCREMENTAL=0`（默认）完全走原全量构建路径；旧 helper 签名
  保留，既有 host 测试零改动通过；不改变显存/WDDM/FFN/CLI 默认，不改变 QSA host-tier
  controller 策略、窗口几何或 pin_blocks 的 pin/evict 语义。
- **未验证**：GPU/live decode 性能未跑（由 lead 在 11439 串行验证）；`ninfer-serve` 增量构建
  结果见给 lead 的消息；captured 路径的增量收益需 GPU A/B 验证（重点 state=1 QSA
  32768/131072、window 131072<n_blocks）。

## 4. lead GPU 验证建议（11439）

1. 用 `H:\repo-current\build-win\apps\ninfer-serve.exe` 启动 live v1.4.8 同参数（q4native 262k、
   C8、DFlash2 d7、auto）后自动切 1-state（QSA 32768 slots / window 131072）：
   - 长上下文 108K/110K cached decode，先测 `NINFER_HL_PIN_INCREMENTAL=0`（旧全量）与
     `=1`（增量，recipe 默认 1）A/B；
   - 观察 `req#` done 行 `decodehost`、`devwait`、decode tok/s、dflash2 accepted；对照
     round18 证据：110K d7 decode 40–52 tok/s、req#19 decodehost 15.0s / devwait 0.287s，
     108K cached 基线 65.9 tok/s / decodehost 954ms/64tok；期望增量后 host decodehost 大幅下降、
     decode tok/s 回升，devwait 不恶化、accept 不变（或数值轨迹保持一致）。
2. 验证 correctness/无 stale KV：同一 prompt 输出 hash 与 `NINFER_HL_PIN_INCREMENTAL=0` 对比
   （greedy/固定 seed），multi-turn prefix cache 命中/恢复正常，长请求无 host-tier 读错/崩溃。
3. 验证 eviction 路径：构造窗口压力（较长上下文使 visible 接近 window 容量/多行/多并发、
   `state=1` 与 `state=8`、QSA 16K/32K、1-state 自动切换、resize/QSA 缩容/恢复）；观察无
   错配/崩溃，必要时用 NINFER_QSA_HOST_TIER_DEMAND/其它现有诊断确认 demand path 也推进
   mapping epoch。
4. A/B `NINFER_HL_PIN_INCREMENTAL=0`（默认旧行为）确认性能差异与回退；监控 `[qsa-tier]`
   日志、decodehost 时间、H2D/同步计数。
5. 回归：short greedy 42→128 ~120–135 tok/s；QSA host-tier controller 策略/几何不变；
   显存/WDDM free 不受影响（本轮未改显存/WDDM 代码）。
