# task-29：P2 `hc_tap_publish` 目标层 guard + P1 opt-in `NINFER_PREFILL_PRUNE_L39=1`

- 依据：`docs/maintainer/three-tier-memory-design-2026-12-31.md`（§7 task-29）与
  `docs/maintainer/task26-qwen4-prefill-deadwork-eval.md`。
- 目标：L39 中间 chunk 只保留 `hc_mix_into` / `attention_projection` / indexer 投影 / `qsa_prepare`
  （以及 `qsa_tail_extract`），仍完整更新 VRAM slots / host pinned window / SSD backing 的 KV、index
  leaf/coarse、tail state；默认 OFF，无 prune 时逐位不变。
- 本任务未跑 GPU、未提交 commit。host predicate 测试已构建并运行；相关翻译单元（text.cpp、hc.cpp、
  program/prefill.cpp、qsa_layer.cpp）已用 build-win 的 MSVC 目标单独编译通过。

## 1. 变更文件

| 文件 | 变更 |
|---|---|
| `src/models/common/text_arch/execution/prefill_last_layer_prune.h` | 新增：纯 host predicate、env 解析、DFlash2 tap 层 membership 纯函数（task-29 唯一策略点，host 测试直接包含） |
| `src/models/common/text_arch/execution/text.h` | `PrefillChunkResult::last_layer_pruned`；`DFlashFeatureSink::wants_layer`；`qsa_mix(..., bool state_only = false)` 声明；`prune_last_layer_` 成员 |
| `src/models/common/text_arch/execution/text.cpp` | 每 chunk 计算 predicate 并绑定 `prune_last_layer_`；L39 调 `qsa_mix(..., state_only=true)`；prune 时跳过 post-attention combine / `mlp_tail` / 末次 `hc_combine` / tap / `final_hidden` / sample/logits/MTP/checkpoint 写回；`PrefillLayerGraphs` key 混入 prune 标志；`DFlashFeatureSink::wants_layer` 实现 |
| `src/models/common/text_arch/execution/hc.cpp` | **P2**：`hc_tap_publish` 在 `hc_flush_pending()` 后仅对 `draft->target_layer_ids` 中的层做低秩 HC fold，其余层直接返回（原实现 40 层中 35 层是死 fold） |
| `src/models/common/text_arch/program/prefill.cpp` | `copy_tail` / `tail_hidden_valid` 按 `result.last_layer_pruned` 门控：裁剪 chunk 不把未更新的 `prefill_hidden` 写入 `sequence.tail_hidden`，并保持 invalid；final/capture chunk 仍由完整路径发布 |
| `src/models/qwen3_8_flash/execution/qsa_layer.cpp` | qsa-prompt（task-28）按协调实现 **state_only hook**：`qsa_mix(..., bool state_only)`，在 prepare 完成后执行 `qsa_tail_extract`（cache/tail state）并在 indexer/选块/GQA/输出投影之前返回；本任务不修改该文件的其他逻辑 |
| `tests/runtime/test_prefill_last_layer_prune.cpp` + `tests/cmake/RuntimeTests.cmake` | 新增 host 单测 `ninfer_prefill_last_layer_prune_test`：env 默认/开关、11 个排除条件逐一关闭、Qwen4 tap 列表 membership（含末层 39 拒绝） |

## 2. P2：`hc_tap_publish` wants_layer guard

- 原状：`run_layers` 在 `Tap::enabled` 时对每个 `tap_visible` 层调用 `hc_tap_publish`；后者先
  `hc_flush_pending()`，然后只有 `block_input_taps && layer ∈ target_layer_ids` 才做 BlockInput fold，
  否则走 legacy fold（`block.post_attention_hc` + `hc_mix` 写 `hc_.input/hc_.injection`）。但
  `DFlashFeatureSink::capture_layer` 对非目标层直接 return，因此 40 层中只有 5 个 tap 层
  （Qwen4：19/23/27/31/35）的结果被读取，其余 35 层的低秩 HC fold 是死工作。
- 现在：`hc.cpp:244-265` 在 `hc_flush_pending()` 之后检查
  `draft && prefill_tap_reads_layer(std::span(draft->target_layer_ids), layer)`；不包含当前层就
  return。`prefill_tap_reads_layer` 在 `prefill_last_layer_prune.h`，与 prefill predicate 的
  "末层是否被 tap" 判断共用同一实现，并已由 host 单测覆盖。
- 语义：`hc_flush_pending()` 仍在早退之前执行，所以 `NINFER_HC_FUSED` 的 pending 合并不会丢；
  目标层的 BlockInput 路径与 legacy 回退路径均保持原样（包括 `NINFER_DFLASH2_TAP_STYLE` /
  `NINFER_DFLASH2_TAP_PAIR` 的 A/B 开关只作用于目标层）。`NullTap` 仍不进入该分支；未加载 DFlash2
  的模型没有 tap sink，行为不变。
- 预期收益：DFlash2 加载时 prefill 与 DFlash target verify 每轮少做 ~35 次低秩 HC mix；具体耗时需 GPU
  A/B 确认。数值应逐位不变（结果无人读取），由 DFlash2 draft/accept 与 PPL 门禁验证。

## 3. P1：`NINFER_PREFILL_PRUNE_L39=1`（默认 OFF）

### 3.1 开关与门控

- env：`NINFER_PREFILL_PRUNE_L39` 未设置、空串或以 `'0'` 开头为 OFF；其他非空值（文档口径 `=1`）为 ON。
  这是进程级 opt-in，默认不改变任何现有路径。
- predicate（`prefill_last_layer_prune.h`）要求全部满足：
  1. `opt_in`；
  2. `hc_enabled`（四流 HC，Qwen4Exp）；
  3. `last_layer_indexed`：最后一层的 `MixerKind == IndexedAttention`，且未设 `NINFER_QSA_FORCE_FULL`
     （dense arm 没有 KV/index 的 QSA prepare，不能裁）；
  4. `!request_mtp`：`prepare_mtp_prompt`（MTP 后端每 chunk 消费全宽 continuation frame `xf`）；
  5. `!final_chunk`：final chunk 要从 last column 的 `final_hidden` 采样 logits 并发布 tail hidden；
  6. `!head_sample`：评分/CausalScoring 的逐位置 head sample 出口；
  7. `!split_checkpoint`：该 chunk 恰好结束在 capture/rewrite 前沿（`split_rel > 0 && t0+len == split_rel`）；
  8. `!tap_reads_last_layer`：DFlash sink 的 `layers` 包含末层（配置解析本就拒绝，仍运行时防御）；
  9. `!loop_active`：loop adapter 载入且未 bypass；
  10. `!merged_or_batch`：`active_sequence_batch_ != 0`（merged/batch/verify；本 predicate 只在普通
      `prefill_impl` 内计算，verify 不会进入）；
  11. `!diagnostics`：`NINFER_NAN_PROBE` / `NINFER_RESIDUAL_DUMP` / `_LAYERS` / `_ONLY` 任一存在时
      关闭裁剪（这些探针在层内读取被裁剪的 hidden）。`NINFER_QSA_KV_DUMP` 不关闭裁剪：
      state_only 分支同样更新 KV/index/tail；qsa-prompt 已在 state_only 返回前补上 KV dump
      （非 streamed：main_key/main_value/main_key_scale/main_value_scale/index_key；两种路径都有
      tail_keys）。streamed/rk4v4 的 host window/backing 字节对照需另用 hash/probe（现有 dump
      在 streamed 下原本也只覆盖 tail_keys）。
- `prefill_impl` 在每次 chunk 开始处计算 `last_layer_pruned`，用 `ScopedValue<bool>` 绑定
  `prune_last_layer_`（`text.cpp:5123-5136`）；`run_layers` 只在 `prune_last_layer_ && indexed &&
  layer+1 == layers.size()` 时进入 state-only 分支（`text.cpp:4462`），其它层/phase 一律完整路径。

### 3.2 L39 state-only 路径做了什么

- 仍执行：`hc_mix_into(*block.input_hc)`（层输入 HC mix，`text.cpp:4548-4552`）；
  `qsa_mix(..., state_only=true)`：
  - `attention_projection` 写 Q/gate/K/V（当前单父 `attn_input_proj` 融合 Op，Phase 1 不拆）；
  - indexer q/k 投影；
  - `qsa_prepare` / `qsa_prepare_streamed`：归一化/RoPE、main KV append、index key append、
    tail/raw record 写（**streamed/tiered 的 pin/direct/demand/flush 逻辑原样复用**）；
  - `qsa_tail_extract`：把 raw index-key tail 写入 destination slot（tail state 权威更新）。
- 跳过（state_only 早退在 indexer/attention 之前）：dense 读、indexer 选块、sparse GQA、gate、输出投影；
  回到 `run_layers` 后跳过 post-attention `hc_combine`、整个 `mlp_tail`（MoE/FFN，含 router/shared/routed
  与专家传输）、末次 `hc_combine` 与 tap（`text.cpp:4579-...`、`4639-...`、`4710`、`4745`）。
  `prefill_gpu_mark(3/4)` 与 `PartitionProbe::ffn_end()` 在 prune 分支补齐，计时/probe 不悬空。
- `prefill_impl` 在 prune chunk 跳过 `final_hidden`、`xf`/`sample` 写回、logits/采样、MTP prefill 与
  checkpoint hidden 写回（`text.cpp:5328`），但仍执行 `tap.capture_positions` 与
  `tap.consume_prefill_chunk`（DFlash2 tap 19/23/27/31/35 已在前面完整层捕获；`capture_positions` 的
  complete mask 仍满足）。

### 3.3 三层 KV/index/tail 保真

裁剪只发生在 layer 39 的 **append 之后**部分，且状态写入全部复用既有 Op：

| 层 | 对象 | 裁剪 chunk 的执行 |
|---|---|---|
| VRAM | QSA device slots / page table / seen、tail state、index leaf/coarse（device 或 host-mapped 时） | `qsa_prepare_streamed`（原 tier direct/demand 分支）+ `qsa_tail_extract`；与未裁剪路径同一 kernel、同一输入 |
| RAM | host pinned window（dirty 标记）、slot table、index host 平面 | prepare 内的 `pin_blocks` / `qsa_prepare_streamed` 写 window / `flush_block` 原样保留（qsa_layer.cpp 的 tiered prepare 块整体执行，early return 只在其后） |
| SSD | backing file 映射页 | prepare 写入的页面仍经既有 pin/flush/OS page cache 路径落盘；无额外写回逻辑被跳过 |
| state | indexer tail（`raw_keys`/`first_rope`） | `qsa_tail_extract(before, read_records, valid_columns, destination_slots)` 在 state_only 分支执行 |

裁剪掉的只有 Q/indexer-q/选块/GQA/输出投影/FFN/residual-combine 这些**不写持久 state** 的计算。Q 侧
prepare 输出（`prepared_query`/`prepared_index_query`）在 state_only 路径仍由同一 prepare 产生，不参与
cache/tail 写，丢弃不影响 state。三层保真结论由后续 GPU 的 KV/index/tail 字节 hash 门禁确认。

### 3.4 `tail_hidden` 与 graph key

- `program/prefill.cpp:1353-1365`：`result.last_layer_pruned` 为真时跳过 `copy_tail` 并置
  `sequence.tail_hidden_valid = false`；否则保持原拷贝并置 true。最终 finalized chunk 与 capture frontier
  chunk 由 predicate 保证不裁，因此它们照常发布 `tail_hidden`（`program/prefill.cpp:1395-1396,1471` 的
  最终发布路径不变）。
- `text.cpp:5305`：`PrefillLayerGraphs` 的 FNV key 混入 `last_layer_pruned ? 1U : 0U`，pruned body 与
  full body 不会共用同一捕获图。注意 `PrefillLayerGraphs` 目前只保存一个 `exec_`，同一长度 chunk 的
  pruned/full 交替会在每个请求多 1–2 次 graph 重建；GPU 门禁需同时量该项开销，必要时后续扩成双槽缓存。

## 4. 已执行的 host 验证

```text
g++ -std=c++20 -Wall -Wextra -Werror -I src tests/runtime/test_prefill_last_layer_prune.cpp
  -> test_prefill_last_layer_prune: all checks passed

cmd /c "call H:\vs_ide\VC\Auxiliary\Build\vcvars64.bat && cmake --build build-win --target ninfer_prefill_last_layer_prune_test"
  -> build ok, tests\ninfer_prefill_last_layer_prune_test.exe all checks passed

ninja -C build-win <text.cpp.obj> <hc.cpp.obj> <program/prefill.cpp.obj> <qsa_layer.cpp.obj>
  -> 全部编译通过（exit 0）

* qsa_layer.cpp 的最终 state_only + KV dump 版本另以相同 MSVC 编译命令单独验证（exit 0）；
  qsa-prompt 也报告 g++ -fsyntax-only 通过。
```

未运行 GPU/服务；未做链接后的完整二进制运行（build-win 其余目标不属于本任务验收，且并行任务同时改动其
他文件；单个对象编译 + host 测试已覆盖本任务改动）。

## 5. GPU 门禁建议（lead 执行）

1. **默认关闭回归**：不设 `NINFER_PREFILL_PRUNE_L39` 时，24-id/PPL、短/长 prompt logits、DFlash2 draft
   接受计数与改动前逐位一致；`hc_tap_publish` guard 在 DFlash2 开启/关闭下都应逐位不变。
2. **P1 数值**（`NINFER_PREFILL_PRUNE_L39=1`）：
   - 每个 chunk 的 L39 main K/V cache、index leaf/coarse、indexer tail（`raw_keys`/`first_rope`）字节
     hash 与关闭时相同（非 streamed 与 rk4v4 + host tier + SSD backing 两种路径都测）；
   - final chunk logits/贪心 24-id、PPL 门禁、长上下文生成、DFlash2 固定 prompt draft/accept 一致；
   - MTP 后端下裁剪不得生效（日志计数为 0）；有 capture frontier 的 chunk 不裁；4K/单 chunk 裁 0。
3. **性能**（同二进制、开/关交错 ≥5 次取中位数）：
   - 32K（C1 no-spec；有 DFlash2 再报一组，chunk 按 live 配方）：prefill ms/tok/s，目标 prefill 墙钟
     下降约 1.5–3%；
   - 262K（live 配方，C1 为主，C4/C8 各报 TTFT/prefill tok/s）：目标 ≥1.5–2%；同时记录
     `NINFER_PREFILL_TIMING`、`[df] target tokens=...`、`NINFER_QSA_OP_TIMING`（prune chunk 的 L39
     `idx/gqa` 应为 0、`prep` 保留）与 graph capture 次数；
   - 4K/单 chunk 应无变化；decode 不受影响（裁剪只在普通 prefill）。
4. **P2 性能**：DFlash2 加载时 prefill 与 verify 的 `hc_mix` 调用数应减少约 35 次/轮；用 `[layer]` /
   `[df]` 分项与端到端 draft/accept 确认无回归。

## 6. 风险与未覆盖

- `tail_hidden` 语义是 Strata serve 无对应物的关键差异：若未来新增中间 chunk 的 tail_hidden 消费者，
  必须同步扩展 predicate，否则会把未更新帧当有效 hidden。当前返回路径已核对（final/capture 不裁）。
- `PrefillLayerGraphs` 单槽 recapture 成本未在 GPU 上量化。
- `NINFER_QSA_OP_TIMING`/`NINFER_QSA_TIER_TIMING` 下 state-only 分支对 tier event 的销毁与 timer 收尾由
  qsa-prompt 的实现负责；`NINFER_QSA_LAYER_DUMP` 在裁剪 chunk 上不会产生 layer 39 的 attention/query
  条目（这些输出按设计被跳过），`NINFER_QSA_KV_DUMP` 的 state 条目应保留用于字节对照。
- Phase 2（KV-only projection / 纯 state prepare 新 kernel）未实现，本任务保持已有融合投影与完整
  prepare，不新增 kernel。
