# Round 17 / task-93：35B q4native clean-env CLI 0xC0000005 根因与修复

日期：2027-01-01。工作树：`H:\TeleAgentWorks\perf-regress`，基线 HEAD `64e1413be`
（v1.4.8 之后 clean）。未 commit、未跑 GPU、未做 MSVC 构建（lead 负责构建/GPU 验证）。

---

## 1. 根因（确定）

**round 12 提交 `b4284cc22` 在 `src/models/common/text_arch/execution/ffn.cpp` 的
`split_moe_ffn()` 中引入空指针解引用：全设备常驻专家（`RoutedMoeParameters::stream == nullptr`）
路径在第一次 MoE 层访问 `moe.stream->host_leg_decode(columns)`。**

崩溃点（修复前）`ffn.cpp` 原 L3626–3629（round 12 diff 把旧表达式的 `getenv` 提到后面）：

```cpp
// round 12 (b4284cc22) — buggy
const bool static_partition =
    moe.stream->host_leg_decode(columns) &&
    (std::getenv("NINFER_HOST_LEG_PREFILL") != nullptr ||
     (::verification_pass() && columns > 1 && verify_host_leg_enabled()));
```

round 12 之前的旧代码（v1.4.2 及更早）：

```cpp
// pre-round-12 — safe: getenv first short-circuits in clean env
const bool static_partition =
    std::getenv("NINFER_HOST_LEG_PREFILL") != nullptr && moe.stream->host_leg_decode(columns);
```

机制链：

1. `RoutedMoeParameters::stream` 的定义注释（`parameters.h` L116）明确：
   “non-null when the experts stream from the artifact instead of being resident.”
   `parameters.cpp` 的 resident 分支（L658–676 融合形式、L786–797 split 形式）直接返回
   `RoutedMoeParameters`，**不创建 stream**（`out.stream` 只在非 resident 的 L808 创建）。
2. 35B q4native clean-env CLI：`--max-context 1024` 不满足 controller recipe 的 262K 镜头
   （`model_instance.cpp` apply_controller_recipe_defaults 只对 262144 生效），无
   `NINFER_EXPERT_CACHE_MB` → `expert_cache_bytes=0` → tier-plan
   `fixed=20398 (weights=20013 workspace_graphs=301 state=61 other=21) avail≈1680
   ec_req=0 ... Host=0 B`；专家权重全部作为 weights 驻留 device（19.5GiB），
   `moe.stream == nullptr`。
3. `split_moe_ffn()`：`streaming = moe.stream != nullptr`（L3276）为 false；
   `resident = force_resident || !streaming || moe.stream->fully_resident() ||
   moe.stream->host_leg_decode(columns)`（L3287–3288）因 `!streaming` 为 true 短路进入
   `resident` 分支（不访问 stream）。随后原 L3627 在 clean env 下仍然先执行
   `moe.stream->host_leg_decode(columns)`（`&&` 左侧）→ `moe.stream` 为空 → 访问违例
   **0xC0000005 (-1073741819)**。
4. 该点位于 `run_layers()` 的 `Phase::Prefill` 第一层 MoE FFN：
   `text.cpp` L5396–5419 先打开 PLE window（打印 `[ple] window: tokens=28 ... table rows=448`），
   随后 L5444/L5452 `run_layers(x, Phase::Prefill, tap)` → 第一层 attention/FFN →
   `split_moe_ffn` 的 resident 分支崩溃。这正是日志顺序：无 profile env 时更早（warmup/
   first forward）崩溃；加 `NINFER_EXPERT_PROFILE` 后走到 `engine ready` + `[ple] window`
   后首次 forward 崩溃。
5. 回归点确认：`git log v1.4.2-rtx4090..v1.4.8-rtx4090 -- ffn.cpp` 只有 `b4284cc22`
   改过该文件（round 10 `a61f46290` 未改 ffn.cpp）；`b4284cc22` 的 ffn.cpp diff 仅
   `+16/-2`：把 `static_partition` 改成先 `moe.stream->host_leg_decode(columns)`，并增加
   verify-host-leg 诊断。无 spec CLI 不经过 Tree-16/EV/trim，所以与 round 13–15 无关。

### 为什么所有对照正好符合

- **E2 / host-tier**（`ec_req=1`，专家通过 host tier/ExpertStream 读取）：`moe.stream` 非空 →
  不崩溃（且数值路径不同）。
- **35B q4native + `NINFER_EXPERT_CACHE_MB=13700`**：创建 expert pool/ExpertStream →
  `moe.stream` 非空 → 不崩溃；但专家走池/驻留/可能 host 分区路径，数值不再是 clean-env
  全驻留路径金标（24-id 变成 precision 序列、PPL 0.162251/1.176155）。
- **27B**：dense/无 split MoE stream 路径，不触发。
- **serve 35B q4native**：recipe 设置 EC/host-tier，有 stream → 正常且 chain 一致。
- `--no-cuda-graph`、fp8/rk4v4、`--vision`、`--prefill-chunk 128/256/512`、
  `NINFER_PREFILL_HOST_STAGE=1`、`NINFER_EXPERT_PROFILE`：均不影响 `moe.stream==nullptr`
  与首次 MoE FFN，故全部复现。
- `ninfer-perplexity.exe` 同样走 clean-env 全驻留专家路径 → 同样崩溃。

---

## 2. 修复（最小、仅全驻留路径）

1. 新增纯 host 头 `src/models/common/text_arch/execution/moe_split_policy.h`（无 CUDA/IO）：
   ```cpp
   [[nodiscard]] inline constexpr bool moe_resident_static_partition(
       bool stream_present, bool host_leg_decode, const char* host_leg_prefill_env,
       bool verification_pass, bool verify_host_leg_enabled, int columns) noexcept {
       if (!stream_present || !host_leg_decode) { return false; }
       if (host_leg_prefill_env != nullptr) { return true; }
       return verification_pass && columns > 1 && verify_host_leg_enabled;
   }
   ```
   语义：`stream` 不存在（全驻留）→ 永不为 static partition（且调用方不会解引用
   `host_leg_decode`）；`stream` 存在时与原 round 12 语义一致（env 存在——即便空串，等价
   `getenv != nullptr`——或 wide verification + verify_host_leg）。
2. `src/models/common/text_arch/execution/ffn.cpp`：
   - L4 新增 include `moe_split_policy.h`。
   - 原 L3626–3629 → 新 L3630–3634：
     ```cpp
     const bool static_partition = moe_resident_static_partition(
         streaming, streaming ? moe.stream->host_leg_decode(columns) : false,
         std::getenv("NINFER_HOST_LEG_PREFILL"), ::verification_pass(),
         verify_host_leg_enabled(), columns);
     ```
     `streaming` 即 `moe.stream != nullptr`（L3276），三元表达式在 stream 为空时不会调用
     `host_leg_decode`；stream 非空时行为与 round 12 目标完全一致。
   - L3674 自适应计数条件加防御性前缀：
     ```cpp
     if (moe.stream != nullptr &&
         (columns <= 8 || (::verification_pass() && columns > 1)) &&
         ninfer::expert_route_adaptive_enabled() &&
         (static_partition || precision_variant || q4x_variant || q4native_host_leg)) {
     ```
     避免未来 precision/q4x 全驻留（stream 为空）+ adaptive enabled 时 L3679
     `moe.stream->adaptive_layer_index()` 再次空解引用；在当前 q4native clean 场景该块原本也
     不会进入（variant=q4native、host_leg_form=false），不改变行为。
3. **未改**：tier-plan/规划、weights/workspace/state 几何、expert_cache、host_expert_residency、
   app CLI 选项、`prefill_staging_policy.h`；未动 expert_stream/graphs/decode/tree16/GDN/QSA tree。
   因此：
   - clean-env q4native 恢复**全设备常驻专家**数值路径（weights 20013、ec_req=0、Host=0 B），
     即 task126 金标路径；**不需要** `NINFER_EXPERT_CACHE_MB=13700` workaround。
   - 有 ExpertStream 的场景（E2/precision host-tier、serve 配方、EC env）行为/数值不变。
   - 默认规划/显存数字不变（tier-plan 仍 fixed=20398/avail≈1680）；不降低 1300MiB 空闲标准。

---

## 3. Host 测试与验证（未跑 GPU / 未做 MSVC 构建）

- `tests/runtime/test_prefill_staging_policy.cpp` 新增 task-93 用例（使用已注册的
  `ninfer_prefill_staging_policy_test` 目标，未改 CMake）：
  - `moe_resident_static_partition(false,false,nullptr,false,false,1024)` → false（clean-env
    q4native/stream==null）；
  - false stream + host_leg_decode=true / env="1" → 仍 false（不会解引用）；
  - stream=true + host_leg_decode=true + env="1" → true；env=""（present-but-empty）→ true
    （保持 `getenv != nullptr` 语义）；
  - stream=true + host_leg_decode=true + env=null + verification_pass=true +
    verify_host_leg=true + columns=16 → true；columns=1 → false；verification_pass=false → false；
    verify_host_leg=false → false；
  - host_leg_decode=false（无论 env/verify）→ false；非 host-leg stream → false。
- g++（host，无 GPU）：
  - `g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror -I src tests/runtime/test_prefill_staging_policy.cpp`
    → exit 0，运行 `prefill_staging_policy: ALL PASS`。
  - `g++ -std=c++20 -fsyntax-only -I src -I include -I third_party -isystem <CUDA include>
    src/models/common/text_arch/execution/ffn.cpp` → exit 0（ffn.cpp 语法通过，无错误）。
  - `git diff --check` clean。
- 按 lead 指示未做 MSVC 构建、未 commit、未跑 GPU。
- `git status`：仅 `ffn.cpp`、`tests/runtime/test_prefill_staging_policy.cpp` 修改，新增
  `moe_split_policy.h`（与 wddm-pin 的 ffn.cpp 写并发已由 lead 协调，编辑前重读文件确认无冲突）。

---

## 4. GPU 验证步骤（交 lead）

1. lead 统一构建/重链 `ninfer.exe`、`ninfer-perplexity.exe`（以及 serve 回归目标）。
2. **canonical clean-env CLI（不再 crash，应恢复金标）**——完全不设 `NINFER_*` env、不用
   `NINFER_EXPERT_CACHE_MB`：
   ```
   build-win\apps\ninfer.exe R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer ^
     --prompt "<canonical 400-char audit-doc prompt>" --max-new 24 --greedy ^
     --kv-dtype fp8 --max-context 1024 --print-token-ids
   ```
   预期：
   - exit code 0（不再 0xC0000005），输出 `generated ids`：
     `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`；
   - 日志 tier-plan 仍为 `fixed=20398 (weights=20013 workspace_graphs=301 state=61 other=21)
     avail≈1680 ... ec_req=0 ... Host=0 B`（证明走的是原全驻留路径，不是 EC workaround）；
   - `[ple] window: tokens=...` 之后正常进入 prefill/forward 并退出，无访问违例；
   - 不设置 `NINFER_EXPERT_CACHE_MB`/`NINFER_EXPERT_PROFILE`（clean env；若加
     `NINFER_EXPERT_PROFILE` 也应不再 crash）。
3. **perplexity clean-env**：
   ```
   build-win\apps\ninfer-perplexity.exe R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer ^
     --text .temp\p48\ppl_text.txt --context 512 --stride 256 --kv-dtype fp8 --log-level warning
   ```
   预期不再崩溃，输出 `overall 1441 0.161607 1.175399`（task126 金标）。
4. 最小 smoke：`--max-new 2 --greedy --kv-dtype fp8 --max-context 1024 --print-token-ids`
   期望 exit 0、ids `760 1156`。
5. 对照/回归：
   - abliterated q4native（`R:\model\qwen4_35b_a3b_abliterated_q4native\...ninfer`）同样修复；
   - E2 artifact CLI 仍 exit 0、`760 1156`；27B CLI 正常；
   - serve 35B q4native 正常且 chain 输出不变；
   - 35B q4native + `NINFER_EXPERT_CACHE_MB=13700` 仍可运行（其 24-id/PPL 仍是 workaround 数值，
     不作为金标）；
   - 如要验证修复的窄范围：故障必须出现在 `ffn.cpp` L3630 这段；修复后 `moe.stream==nullptr`
     时 `static_partition=false`，直接走 `resident_run()` 的 `ops::routed_swiglu(..., experts=moe.routed, ...)`。
6. 金标注意：本次修复不改任何默认/规划/数值路径，只为全驻留专家恢复原有分支；若 GPU 上
   clean-env 24-id/PPL 仍偏离 task126 金标，则需另查（本任务只证实导致本次崩溃的 round12
   空指针回归；不再需要用 EC=13700 数值替代金标）。

---

## 5. 残余风险 / 说明

1. **默认无变化**：`ec_req=0` 全驻留 q4native 的规划照旧（weights=20013、avail≈1680）；
   修复只阻止空指针并走 `resident_run()`。如果未来需要把该几何自动转为 host-tier/专家池，
   属于规划策略变更（会改变数值路径/金标），本任务按 lead 指示未做。
2. **ffn.cpp 其他 `moe.stream->` 解引用审计**：resident 分支中其余访问均受
   `streaming`/`host_leg_form`/`moe.stream != nullptr` 保护（L3636/3638、L3718/3730、L3762）；
   L3287–3288 的 `resident` 表达式因 `!streaming` 短路；本次新增 L3674 的 `moe.stream != nullptr`
   防御覆盖自适应计数路径。split 分支本身只在 `streaming`（`moe.stream != nullptr`）时进入。
3. **全驻留路径的数值**：修复后 clean-env 应恢复 task126 金标路径；`NINFER_EXPERT_CACHE_MB=13700`
   的读数（0.162251/1.176155、24-id 变 precision 序列）是专家池/驻留 split 路径导致的，
   不是金标；验收请用 clean env 重新跑。
4. **`ninfer-perplexity.exe`** 与 `ninfer.exe` 共用 Engine/CLI 路径，应一并恢复；若 PPL 仍崩，
   请确认二进制已重链并看是否在 `[ple] window` 后同一位置。
5. **未做 MSVC/GPU 验证**：按 lead 分工由 lead 构建/跑 GPU；本任务只做 host 纯函数测试 +
   g++ `ffn.cpp` 语法检查。wddm-pin 并发写 ffn.cpp 已由 lead 通知避让；本任务只改这两处
   （L3630 段、L3674 条件）+ 新头 + 测试 + 文档，未 commit。
