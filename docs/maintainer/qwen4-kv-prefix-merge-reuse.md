# Qwen4-35B-A3B KV 前缀合并复用（PLE history sidecar，2026-12-15）

用户目标（2026-12-15）：留在 RTX 4090 24GB，模型精度不变，c=4 / max_context=262k，
no-MTP decode 不低于 120–180 tok/s、prefill 不低于 6k。Strata 在本机可达标；要求对 KV 做合并复用。

## 1. 做了什么：KV checkpoint + PLE n-gram history 合并复用

Qwen4-35B-A3B 的 `ple_layer_ids=[1]`，PLE n-gram history 不在 StateImage 中（9 列 BF16
`[H*C,9,slots]`，每 slot 144 KiB，加 2-token hash tail）。此前 `ResourceManager::candidates()`
因 `Program::has_ple_history()` 禁用全部本地 prefix reuse；`binding.cpp` 对任何 restored context
直接抛 `PLE cannot resume a restored context`，所以相同/共享前缀的多个请求每次都冷 prefill、各自
占一份 KV。

本轮实现：

1. `models/common/ple.h` 新增 `PleSlotSnapshot` 及 `Stage::export_slot/import_slot`；
   `PleTextStage` 用异步 D2H/H2D 拷贝一个 lane 的完整 PLE n-gram history（所有 PLE 层）与
   `tail_/started_`（Qwen4-35B 144 KiB + 8B）。需要 mutable `history(layer)` accessor。
2. `CheckpointState` 加 `std::shared_ptr<const PleSlotSnapshot> ple` 侧车：
   - `publish_capture()`（正常 SharedPrefix/InputReplay capture）在发布 checkpoint 时快照当前
     lane 的 PLE 已提交历史；
   - `detach_checkpoint()`（请求结束时的 continuation checkpoint）同样快照——这是 84k 共享前缀
     首次复用能命中的 checkpoint；漏掉它会 500 `checkpoint carries no PLE n-gram history snapshot`。
3. `start_binding()` 对本地 `source` checkpoint：不再拒绝，而是把 checkpoint 的 PLE snapshot 导入
   目标 lane（`PleTextStage::import_slot`），再让请求继续剩余 suffix 的 prefill/decode。第三层
   外部 tier 图像仍不带 PLE snapshot，继续明确拒绝（外 cache 路径保持 off）。
4. `ResourceManager::candidates()` 允许本地 checkpoint 候选（包含 PLE）；external checkpoint
   cache restore 仍对 PLE 关闭，避免未带 sidecar 的第三层恢复。
5. 验证输出精确性：**84k q4native 冷请求 vs 先 prime 再复用同一 suffix、`enable_thinking:false`、
   greedy 64 out，content sha256 完全一致**（`ceffc3a49e55deb9`）。

## 2. 复用效果与实测

实测命令（q4native，显式长上下文路径）：

```
set NINFER_ALLOW_BIG_PREFILL_CHUNK=1
ninfer-serve.exe R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer ^
  --max-context 262144 --max-concurrency 4 --prefill-chunk 4096 --kv-dtype rk4v4 ^
  --kv-capacity 262144 --wddm-evictable-budget --preserve-thinking ^
  --controller-mode auto
```

`NINFER_ALLOW_BIG_PREFILL_CHUNK=1` 保留 chunk4096（q4native 家族默认 c>1 会 clamp 到 2048；2048
在 >~10k prompt 时本地 checkpoint 捕获没有命中、且混合中文 prefill 显著更慢；4096 下 20k/84k
均能命中）。`--kv-capacity 262144` 是 262k KV 目标显式给满。

- **84k 英文共享前缀（q4native，c4，kv 262144，no-spec，chunk4096）**：
  - prime（81,488 tokens，1 out）：TTFT 11.7s，prefill **7,003 tok/s**（首次冷）；之后一次相同
    配置的冷请求约 34.3s（2.4k tok/s）——见 §3 内存余量警告，不能宣称稳定 6k。
  - 4 条 suffix 并发（81.5k prompt，128 out）：`cached_tokens=81,482（100.0%, checkpoint）`；
    wall **2.23s**；TTFT 108–163ms（第 4 条排队 1.4s）；decode **107.7–133.4 tok/s**；total
    1.3–2.2s；GPU peak **24,027 / 24,564 MiB**。
  - 同配置 20k 共享前缀：prime 20,127 tokens 2.62s（**7.78k tok/s**）；4 suffix 全中
    `cached_tokens=20,121（99.9%）`；wall 1.27s；decode 111.8–137.3 tok/s。
  - 84k 混合（70% wikitext + 30% zhwiki）prime：34.6s（**2.33k tok/s**）；4 suffix 中
    80,565 tokens；wall 2.14s；decode 91.7–135.9 tok/s；GPU peak 24,032MiB。混合语料 prime 慢于
    英文（PLE/host 路径），cache 命中后 suffix 仍 91–136 tok/s。
- **KV 复用命中**：prime 的 continuation/SharedPrefix checkpoint 持有 84k 前缀的 KV 地址；
  4 条 suffix 通过 prefix fork 共享同一批物理 KV 页（checkpoint 的 PLE 状态同源导入），只对
  suffix 新增页占用；总 KV 设备池仍是 4096 pages/262,144 tokens。128 out 的 4 条 suffix
  total 1.3–2.2s（未复用冷 prefill 要 11–35s）。
- **门禁**：q4native 24-id
  `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`
  与 PPL **1.175399** 未变；precision PPL 1.177825 / 24-id 与 e2 24-id 亦未变（pre-push 门禁通过）。
- 说明：请求体应使用 `enable_thinking:false`（不是 `thinking:false`，后者 OpenAI 层不认，
  推理 token 会占满 16/128 预算）。输出精确性验证使用 `enable_thinking:false`。

## 3. 距“稳定长时间 c=4 kv262k 达标”还差什么

已经证明 KV 合并复用工作：84k 共享前缀后 4 suffix 的 prompt cache 命中 100%，prefill 实际只需
suffix（TTFT 100ms 级），decode 单 lane 约 108–133 tok/s，聚合约 4×（吞吐监控 >400），一次
c4 128-out 波 wall 2.2s。但严格按目标的 **冷 prefill ≥6k、decode 每 lane 120–180、长时间稳定**
验收仍有缺口：

1. **显存余量只有 ~0.5 GiB**（peak 24,027–24,032 / 24,564 MiB）。相同 84k 英文 prime 的冷 prefill
   在 7.0k 与 2.3k tok/s 间跳动（11.7s vs 34.3s），同机其他进程/工作区/KV 增长都可能触发 WDDM
   换页；这是稳定性风险。需要进一步压 VRAM（如 chunk 2048 但修复长前缀 checkpoint 捕获；减少
   state image 设备槽；动态 KV grow；或把 KV capacity auto 与 262k 的 headroom 压到 0）。
2. **混合中文预清热 prefill 只有 2.33k**（英文 7.0k），说明除 KV 外还有 PLE/host 路径瓶颈；
   cache 命中后的 suffix 不受影响（仍 92–136 tok/s）。若验收语料是中文/混合，冷 prefill 6k 尚未达。
3. **每 lane decode 107–133 tok/s**（部分 >120 部分略低）；若 120–180 指聚合则已远超（吞吐监控
   >400 tok/s）；若指单 lane 严格 ≥120，则还差最后 ~10–15%，可继续调 batch decode/kernel。
4. 仅验证了「先 prime 一次，再 4 suffix 同时并发」与 20k/84k 两种前缀；尚未做 1–4 小时 soak。
   `NINFER_ALLOW_BIG_PREFILL_CHUNK=1` + 显式 `--kv-capacity 262144` 是上述数字的条件；console
   长上下文 auto-line 仍默认 precision（避免把只有共享前缀才划算的 q4native 路径强加给独立
   长上下文请求；显式启动 q4native 可走本路径）。

## 4. 复现与后续

- 服务日志：`.temp/p48/s3977_q4_shared20k_chunk4096.log`（20k）、`s3978_q4_shared84k.log`
  （英文 84k，7k prefill）、`s3982_q4_shared84k_mixed.log`（混合 84k，2.33k prefill）、
  `s3984_prefix_correctness.log`（cold/reuse 内容一致）、`s3985...`（cap<maxctx 被拒）。
- 关键文件：`src/models/common/ple.h`、`src/models/common/text_arch/execution/ple_layer.{h,cpp}`、
  `src/models/common/text_arch/program/program_impl.h`、`transactions/capture.cpp`、
  `transactions/pause.cpp`、`transactions/binding.cpp`、
  `src/runtime/engine/context_cache/resource_manager.h`。
- 下一步（若继续追严格目标）：把 q4native chunk 2048 长前缀 capture 修好以释放 ~400MiB workspace
  余量；压 state-image 槽/动态 KV 容量；再做 84k 中文冷 prefill 的 PLE 路径分析；通过后做
  c4/kv262k 共享前缀长时间 soak（≥1h）并记录 WDDM/GC 抖动。
