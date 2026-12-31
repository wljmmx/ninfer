# task-61：captured Tree-16 负向门禁（graph capture 轮次保持 chain）

日期：2026-12-31。基线 `fec02c583`（工作树干净）。本轮只新增测试/门禁/文档，**未改 Tree-16 核心
逻辑**（`draft.cpp` / `tree16_*` / `qsa_tree16*` 归 dflash-tree / qsa-prompt；本轮工作树里这些
文件有并发改动，本任务未触碰）。

## 1. 判据（为什么 captured 轮次必须留在 chain）

`src/models/common/text_arch/execution/draft.cpp:1932` 在每次 DFlash2 verify 轮准备事实时写：

```cpp
facts.env_on = ninfer::dflash2::tree16_enabled() && !capturing;
```

`capturing == true` 的 CUDA-graph 捕获轮次因此永远以 `env_on=false` 进入
`tree16_round_readiness()`（`tree16_state.h:556`）：`tree16_verify_gate()` 的第一个判断就是
`if (!env_on) return Tree16VerifyGate::EnvOff;` → `tree16_state_gate()` 返回
`PolicyBlocked` → `readiness.active == false`，该轮走 chain verify 矩形。Tree-16 verify 的
staging/accept 需要 host readback（`cudaMemcpyAsync` D2H + `cudaStreamSynchronize`）并分配 tree
scratch，CUDA capture 内不允许，所以 captured 轮次保持 chain 是硬约束，不是可调策略。

## 2. 新增内容

### 2.1 host 测试 `tests/runtime/test_tree16_captured_chain.cpp`

纯 header（`tree16_state.h` / `tree16_verify.h`，无 Device/CUDA）测试，经
`tests/cmake/RuntimeTests.cmake` 注册为 `ninfer_tree16_captured_chain_test`（`tests/cmake` 不在
任务写范围，但 ctest 注册必须，仅尾部追加两段）。覆盖：

- 正对照：35B 形状（QSA/indexed dense-subset、GDN + PLE per-node、greedy、无 grammar、BF16
  paged KV、plan 适配）在 `env_on=true` 且 headroom = `plan.total_scratch_bytes` 时
  `tree16_round_readiness` 返回 `active=true`、policy `Ready`、state `Ready`。
- captured 形状：同一组 facts 置 `env_on=false`（即 `tree16_enabled() && !capturing` 在
  `capturing=true` 时的值）→ `active=false`、policy `EnvOff`、state `PolicyBlocked`，reason 等于
  `tree16_verify_gate_reason(EnvOff)` 且包含 `NINFER_DF2_TREE16_CAL` 与 `off`。
- `env_on` 是第一道门：额外 headroom（×1024）不能把 captured 轮救成 tree；即使同时
  non-greedy / grammar-masked / 超宽，`env_on=false` 仍归类 `EnvOff`。
- eager 兜底仍保持 chain（回归）：indexed tree 不支持 → `IndexedAttention`；non-greedy；grammar；
  GDN / PLE 不支持；headroom 少 1 字节 → `BudgetBlocked`。
- 开关语义：`df2_tree16_cal_value_enabled(nullptr)=true`（默认 ON）、`"1"` on、`"0"` off；
  `df2_tree16_scratch_requested(false, true)=false`（captured/off 不请求 scratch）、
  `(true,true)=true`、`(true,false)=false`（MTP/no-draft 不请求）。

运行结果：

```
g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror -I src -I include -I third_party \
    tests/runtime/test_tree16_captured_chain.cpp -o test_tree16_captured_chain.exe
-> tree16_captured_chain: ALL PASS
# MSVC /std:c++20 /utf-8 /W4 /EHsc /Zs: 该测试无 error
```

### 2.2 GPU 负向门禁 `tools/gates/tree16_captured_chain_gate.py`

stdlib-only Python 脚本；每次 arm 以 clean `NINFER_*` 环境启动 `ninfer.exe`（CLI），默认短 greedy
prompt、`--spec dflash2 --draft-tokens 7 --kv-dtype bf16 --max-context 2048 --max-new 64
--print-token-ids`、`NINFER_QSA_STREAMED=0`。四个 arm：

| arm | `NINFER_DF2_TREE16_CAL` | graph capture | 注意 |
|---|---|---|---|
| `captured_chain` | 0 | 允许（无 `--no-cuda-graph`） | 基线 ids |
| `captured_tree` | 1 | 允许 | **必须与 `captured_chain` ids 逐 token 相同** |
| `eager_chain` | 0 | `--no-cuda-graph` | 记录 |
| `eager_tree` | 1 | `--no-cuda-graph` + `NINFER_DF2_TREE16_PROBE=1` | 记录 DFlash2 tree 资格（`[tier-plan] tree16 scratch ... granted>0` + `[tree16] rows=`） |

所有 arm 设置 `NINFER_GRAPH_TRACE=1`（只影响诊断日志）以捕获启动日志
`[graph] speculative family captured: backend=dflash2 mode=finish(verify+accept) ...`。

硬断言（exit 1 on failure）：

1. `captured_chain` / `captured_tree` exit 0、无
   `NInfer worker failed|worker failed|CUDA error|cudaErrorStreamCapture|std::terminate|uncaught
   exception|logic_error|std::bad_alloc|out of memory` 行，且解析到非空 token ids（CLI 的
   `--print-token-ids` 把 `tokens  generated ids  <ids...>` 打到 stderr；脚本解析该行并兼容
   `ids:` 形式）。
2. 两个 captured arm 都出现 `[graph] speculative family captured: backend=dflash2`，且没有
   `[graph] skipped: speculative` / `[graph] disabled: speculative` /
   `[graph] speculative family NOT captured`。没有捕获时负向测试是空测，默认 FAIL；
   `--allow-no-capture` 可记录 SKIP。
3. `captured_tree.ids == captured_chain.ids`（逐 token；长度也相等）：tree 开关为 ON 时 captured
   轮输出仍与显式 chain 基线一致。
4. `captured_tree` 不得出现 `[tree16] scratch allocation failed`、`[tree16] verify frame build
   failed`、`[tree16] rows=`（captured arm 不设 PROBE）；否则说明 tree verify staging 曾试图在
   capture 内运行。

记录项：eager 两臂的 exit/ids/日志；eager_tree 的 `[tier-plan] tree16 scratch requested=… MiB
granted=… MiB`（`granted=0` 时含 `tree16_scratch_blocked_chain`）与 `[tree16] rows=` 探针行；
`--require-eager-tree-eligible` 可把“eager 轮次确实 tree-eligible（granted>0 且有 probe 行）”
升级为硬断言。为什么合法：若 captured 轮真的进入 Tree-16 verify，其 host readback/scratch
分配会触发 CUDA capture 错误（`cudaErrorStreamCaptureUnsupported`）或导致 capture marker 缺失，
脚本会失败；capture 成功 + 与 chain 基线 ids 逐 token 相同 + 无 tree verify staging 标记，即
captured 轮保持 chain 的负向证据。

输出：`<out>/report.json`、`report.md`、每个 arm 的 `*.stdout.txt` / `*.stderr.txt`。

## 3. lead 的 GPU 命令

前置：DFlash2 pack artifact、greedy、BF16 non-streamed QSA（脚本设 `NINFER_QSA_STREAMED=0`）、
短 prompt（frontier + live_T ≤ 4×selection_blocks，S=512 时为 2048；默认 `--max-context 2048`）；
artifact 需为可捕获全驻留 pack（否则 speculative graph skip，脚本按硬失败提示）。用仓库
GPU 互斥/主机守卫包裹（同其它 gate，如 `.temp/qsa_stream/bench_mutex.py`）：

```powershell
python tools/gates/tree16_captured_chain_gate.py `
  --exe build-win/apps/ninfer.exe `
  --artifact R:\model\<dflash2_pack>\<artifact>.ninfer `
  --out .temp\tree16-captured-gate
# 可选：--require-eager-tree-eligible  --prompt-file prompt.txt
#       --kv-dtype bf16 --max-context 2048 --max-new 64 --draft-tokens 7
```

预期：exit 0，`report.md` 中 `ok: true`、`capture active: true`、
`captured_tree == captured_chain ids: true`，`captured_tree` 的 tree verify markers 为空；
`report.json` 保留四臂命令/环境/ids/标记供审计。若选择 artifact 不能捕获（日志
`[graph] skipped` / `NOT captured`），脚本 exit 1 并指出空测；换全驻留 pack 或确认配置。

## 4. 本轮未做 / 边界

- 未跑 GPU（lead 统一控制 GPU，live 已为门禁停止）；未提交、未部署。
- 未改 Tree-16 核心逻辑（不在本任务写范围）；`tests/ops/dflash2/tree16_gpu_compare.ps1` 及
  `docs/maintainer/dflash2-tree16-default-on-t63.md` 由 dflash-tree 提供，与本门禁互补：前者比较
  eager chain/tree，本脚本专测 captured 轮次保持 chain。
- 脚本对 CLI 的 ids 解析跟随当前 `apps/cli/main.cpp` 的 stderr 格式
  (`tokens  generated ids  ...`)；若 CLI 输出格式改动需同步更新 `IDS_LINE_RE`。
