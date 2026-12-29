# Loop T≥2 执行质量修复：coda 门控、跨 pass 状态与捕获时序（2026-12-29）

## 结论

上一轮提交 `c9754ba8d` 阻止了 controller auto 在启动后把默认 bypass 的 T=1 静默改成 T=2，但没有修复
T≥2 本身的质量问题。本轮定位到三个独立缺陷并修复，它们叠加造成“T=2 + 服务端默认采样复读，而 greedy
或无适配器 T=1 正常”的现象：

1. **Dual-coda 的 per-token `</think>` 门控未接线**：`Qwen4-35B-A3B-Loop.safetensors` 的
   `meta.cd_omega` 全部为 `0.6484375`（不是旧文档所称的恒等 1.0）。`text.cpp` 的 coda 层 LoRA 走无门控
   `loop_lora_add_bf16`，导致首个 `</think>` 之后的 coda delta 被放大 1/0.6484375≈1.542 倍，污染
   pass-0 coda 及依赖它的多轮状态。
2. **额外 pass 丢失 `m_prev` 并跳过首个 cross-pass mixer**：`run_one_layer` 在 pass-1 的 first core step
   把 `run_workspace_entry` 与 `run_cross_pass_mixer` 写成 `if ... else if`，而 Strata 参考对二者分别调用；
   同时 pass-0 结束时的 residual 从未捕获到 `loop_mprev_`（旧代码只在 `loop_pass` 的 core_end 捕获，而
   `loop_pass` 从 pass≥1 开始）。结果额外 pass 的 mixer 读到清零的 `m_prev`，且 pass-1 的 workspace entry
   后没有跑 cross-pass mixer。该缺陷对 dual-coda 与 gated_workspace 的所有 Loop 模型都成立。
3. **请求进行中做专家池扩容 + 静态重规划/图重捕获**：`try_active_expert_pool_headroom_growth` 在仍有
   resident lane 持有 recurrent state 时允许立即重捕获；重捕获的 dry run 会清空 active StateImages，
   使随后解码偏离正常分布。带适配器的 T=1（bypass）在开启图时偶发复读，而 `--no-cuda-graph` 或 greedy
   正常，即由此触发。此外，自动加载适配器时初始化图捕获会 dry-run T≥2 的 ordinary/speculative 图，
   因缺少额外 pass 的 active 绑定而让显式 `NINFER_LOOP_BYPASS=0` 启动失败。

## 修复

- 新增 `src/models/common/text_arch/program/loop_cd_flags.h`：定义 dual-coda 门控是否启用的判定，以及
  从 token 序列判断 sticky `</think>` 已出现的辅助函数。
- `execution/text.cpp`：
  - `loop_lora_add_block` 在 pass-0 coda 层且门控启用时调用 `loop_lora_add_gated_bf16`；
  - 额外 pass 的 workspace entry 与 cross-pass mixer 改为两个独立步骤，首步先组合再应用 residual；
  - 每层末尾按 `step.save_mprev_after` 捕获 `loop_mprev_`，覆盖 pass-0 core_end 及后续 pass 的 core_end；
  - prefill 与普通 decode 计算 per-token sticky 标志并绑定到 `TextContext::active_loop_cd_flags_`；
  - loop 激活或门控启用时禁用 prefill layer-stack 图捕获（eager 执行，避免把每 chunk 的指针烘进图）。
- `program/decode.cpp`、`program/round_buffers.*`、`program/execution_context.h`、`program/prefill.cpp`：
  在 `OrdinaryDecodeIngress`/`PrefillBatchPass` 中传递 per-token 门控标志；ordinary decode 从
  `sequence.ledger` 推导 sticky 状态，merged prefill 按每行前缀状态 + chunk token 计算并写入平坦布局。
- `program/graphs.cpp`：加载适配器时 ordinary family 始终 cap 为 0；loop active（显式 T≥2 启动）时跳过
  speculative 图捕获与 warmup，使 `NINFER_LOOP_BYPASS=0` 可正常启动并按 eager recurrence 执行。
- `runtime/engine/engine_core.h`：`try_active_expert_pool_headroom_growth` 无条件把图重捕获延后到下一个
  全空闲窗口（`try_recapture_deferred_pool_graphs_idle`），不在 resident lane 存活时做 capture dry run。

默认行为不变：自动发现适配器仍以 `NINFER_LOOP_BYPASS=1` 启动即 T=1；T≥2 仍需显式
`/control/loop auto`/`tN`，或显式 `NINFER_LOOP_PASSES=N NINFER_LOOP_BYPASS=0`。本轮之后两者都可启动并
稳定执行。

## 验证

构建产物 `build-win/apps/ninfer-serve.exe`（SHA-256
`080653952D21147D11A923A5D63446BC41111CA905C76803D319A206FE184DE8`），隔离引擎（非 live 端口）复放
e532 step-8 请求（22 messages / 79 tools / 36,146 prompt tokens；`cached_tokens=0`、LMCache restore 打开但
header/checkpoint 均未命中）：

- **Qwen4 35B T=2 默认采样**（仅传 seed，不传 temperature；`--loop 2 --spec on --max-tokens 4000`）：
  seed 42/43/44 全部 `finish_reason=tool_calls`，completion 1,656 / 297 / 1,699，reasoning 4,294 / 339 /
  4,722 字符；无复读、无枚举重复。修复前同一请求在 T=2 默认采样下多次以 16,000 tokens 触顶并复读。
  最终二进制 seed42 复测：`tool_calls`，completion 460（reasoning 281），耗时 67.5s。
- **Qwen4 35B T=3 默认采样**（seed 42）：`tool_calls`，completion 562（reasoning 468），reasoning 1,526
  字符，耗时 109.1s。
- **Qwen4 35B 热缓存两轮 T=2**：第一轮算术得 756；第二轮以第一轮 assistant `content` +
  `reasoning_content` 重放并命中本地 checkpoint（`cached_tokens=610`，95.8% checkpoint），最终给出正确
  1529 并正常结束（详见最终复测产物 `.temp/policy-audit/round10/warm_t2_final.out` 与
  `warm_t2.response.json`）。
- **Qwen3.8-27B（gated_workspace v2）**：简单算术在 T=1/T=2/T=4/T=8 全部正确完成（结果均为 756，输出
  174–332 tokens）；1,200 字符累加任务在 T=2 正常以 `stop` 完成并给出正确总和 **5,648,869**；T=1/T=4/T=8
  在该 1,500-token 上限下因思考过长触顶（不是复读；T1 同样触顶）。
- **Flash-Next v3（gated_workspace）**：本轮当时使用本机 `qwen3_8_flash_next_iq3xxs_v6.ninfer` 及旧
  `_full` 模型，T=1 stock（无适配器）与 T=1/T=2/T=4/T=8 均输出乱码或错误结果（如“51 * 41 = 198”），
  当时不能作为 loop 回归证据。后续专项已定位为转换器遗漏独立注意力 q|gate 行去交错并重建 v7：
  旧语料 PPL 58.1452 → 1.17145，T1/T2/T4/T8 默认采样均正确得到 756；详见
  [flashnext-attention-qgate-2026-12-29.md](flashnext-attention-qgate-2026-12-29.md)。
  旧 v6、旧 IQ3 full 与旧 native_full 已删除（释放约 305.7 GiB），现在仅保留 v7 与 v7_full。
- `tools/gate.cmd quick`（`ninfer_kv_seam_test`）PASS；`node tools/console/test_console_control_state.mjs`、
  `python tools/console/test_console_env.py` PASS。

## 边界

- 未运行全量 base/precision/e2 gates；本轮为 Loop 执行路径与启动/捕获时序定向修复与验证。
- 非 dual-coda（gated_workspace）适配器的独立 `LoopCD-Hidden`（`loop_cd_omega != 0`）仍未接入运行时；
  本机 27B/Flash-Next 配置的 `loop_cd_omega` 为 `0.0`，本轮验证不受影响。请求级 `loop_cd_omega` 只进入
  loop key，不改变数值，后续若要启用需另接 CD-Hidden 的两缓冲（`R_m0`/`R_mprev`）与 prefill/decode
  调用。
- 本机 Flash-Next 旧 v6/full 的 stock T1 基线异常已在专项中修复并重建 v7；旧工件保留但不再被门禁引用，
  详见 [flashnext-attention-qgate-2026-12-29.md](flashnext-attention-qgate-2026-12-29.md)。
- 证据目录：`.temp/policy-audit/round9/mprevfix_*.result.json`、`final2_t2_seed42.result.json`、
  `fix27b_*.result.json`、`round10/`；原始引擎日志同名 `.engine.log`。相关历史文档中“cd_omega 恒等 1.0”
  的说法已被实际 adapter metadata 否定，以本文与 safetensors `meta.cd_omega` 为准。
