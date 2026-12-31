# Strata v0.2.40 → v0.2.47 逐提交审计总账本

- 区间：`715c2c3b1`（v0.2.40，vendored pin）→ `03bfd7fa6`（v0.2.47，2026-12-30，engine/control 0.1.99）
- 提交总数：**866**（含合并提交；`git rev-list --reverse 715c2c3b1..v0.2.47^{}`）
- 输入分片：`.temp/strata-audit/chunk-1..8.tsv`（109/109/109/109/109/109/109/103）
- 方法：对每个提交执行 `git show --stat --format=fuller <hash>`，读取完整 message 与 changed files；
  对触及 Qwen4/CUDA/Windows/WDDM/MoE/GDN/QSA/spec/MTP/DFlash/expert/KV/quant/prefill/engine core 的提交
  再看定向 diff / combined diff，并对照 ninfer 现有实现与 task-1..10 的范围。合并提交核对
  `git diff-tree -c` / remerge-diff，避免把分支内容重复计为合并自身改动。
- 校验：8 个分片账本的表格行与对应 TSV 逐行比对 `seq` + `hash`，**866 行全部一致，0 mismatch**；
  seq 1..866 连续无重复。

## 各分片结论统计

| chunk | seq 范围 | 行数 | PORT | CANDIDATE | ALREADY COVERED | NOT APPLICABLE |
|---|---|---:|---:|---:|---:|---:|
| [chunk-1.md](chunk-1.md) | 0001–0109 | 109 | 0 | 23 | 0 | 86 |
| [chunk-2.md](chunk-2.md) | 0110–0218 | 109 | 0 | 0 | 3 | 106 |
| [chunk-3.md](chunk-3.md) | 0219–0327 | 109 | 0 | 1 | 1 | 107 |
| [chunk-4.md](chunk-4.md) | 0328–0436 | 109 | 0 | 3 | 19 | 87 |
| [chunk-5.md](chunk-5.md) | 0437–0545 | 109 | 0 | 0 | 3 | 106 |
| [chunk-6.md](chunk-6.md) | 0546–0654 | 109 | 0 | 2 | 2 | 105 |
| [chunk-7.md](chunk-7.md) | 0655–0763 | 109 | 0 | 0 | 3 | 106 |
| [chunk-8.md](chunk-8.md) | 0764–0866 | 103 | 0 | 7 | 1 | 95 |
| **合计** | 0001–0866 | **866** | **0** | **36** | **32** | **798** |

说明：`PORT` 表示可直接照搬的改动；0 条说明该区间没有“原样可搬”的提交，所有价值项均需适配或已有等价实现。
`CANDIDATE` 也包含低优先/仅记录项（例如 hy4flash 专属 FP8 预填、WDDM 低显存健壮性），并非都进入实现排期。

## 候选归类（36 个 CANDIDATE 行）

### 已在 task-1..10 内承接或已判定（不重复开任务）

- **Tree-16（0772 `b2f155e9c`）**：selector/GPU kernel 已在 task-4，drafter tree mode 在 task-6；
  tree verify/accept/sampler/graph 仍未接线（下一轮 task-19）。
- **Tree-16 默认与门控（0842 `d539b6847`、0865 `04a7b45f8`）**：Ampere/Ada ≥20 GiB 默认
  `STRATA_DF2_TREE16_CAL=1`，`--draft-conf > 0` 或 `req_spec < 8` 时自动关；必须在 tree verify
  接线完成并验证后才加默认（显式 env 始终优先）。
- **QSA INT8 prompt attention（0776 `43a8c2095`）**：task-9 已落地 rk4v4 算术核心、host 测试与
  `NINFER_QSA_TIME` 只读计时；INT8 kernel 需等 262K profile 判定（task-22）。
- **WDDM/host 内存（0745 `67c2a95ce`、0484 `e24c03943` 等）**：task-1/task-7 已移植；其余子项见
  conditional review 与 chunk-5 台账。
- **GDN batch commit（0779 `fec7f23e7`）**：ninfer `GdnReplayFoldPlan` 单 launch 已覆盖。
- **FP16-H16 QSA indexer（0781 `3a0641e4f`）**：ninfer indexer 为 FP32 全序、窗口 ≤256，不适用。

### 本轮新候选（已安排下一轮评估/实现）

1. **Qwen4 HC BF16TC 宽窗口（高/中）**：`0035 f85220444`、`0047 24f98b014`、`0066 9f99c1991`、
   `0067 e3c3e2a2b`、`0081 84576583c`、`0085 0a36b83b1`（`fused_gr.cu` T=9..24 / 25..32、
   FUSE_RED、SM120 部分不适用）。ninfer `gated_residual` 目前只有 SIMT BF16 GEMV，没有
   tensor-core HC；这是更宽验证窗口（Tree16/T16-C..F、MTP wide）的底层前提。→ task-21。
2. **Q8_0 TC exact v2 / in-place SoA 家族（中）**：`0053 ef4be8dd5`、`0072 c47540c1b`、
   `0076 1354e1e51`、`0079 28b67816d`、`0082 0852b5d21`、`0084 d12889f91`、`0085 0a36b83b1`
   （int8 exact TC、DFlash2 Q8 head、T=9..64、in-place SoA +0 MiB；T=9..64 为 observable-op，
   需质量门禁）。→ task-25（先评估/设计 + 可选 opt-in）。
3. **Qwen4 prefill 死工作裁剪（中）**：`0071 513c633fe`、`0073 f69cf77d2`、`0077 954c9f07b`
   （`STRATA_PF_PRUNE_L39`、`SKIP_DEAD_R16_UNPACK`、`ASYNC_PLE`、`GDN_L2_ORDER`，opt-in 0-ULP；
   Strata 32K 实测 L39+skip −35.7 ms）。需映射到 ninfer 自有 prefill/末层 tap。→ task-26。
4. **DFlash2 overlap context graph（中低）**：`0058 f90b0d333`、`0065 d5f9ea715`、
   `0072 c47540c1b`（T≤16/32 context graph、`draft_block_overlap_launch/finish`、wide commit
   graph）。ninfer DFlash2 是 eager；与 Tree16 后续相邻，先由 task-19 的 T16 工作完成后评估。
5. **Unified startup pass（中，仅启动时间）**：`0101 4cca98245`（整层只读一次同时喂 GPU cache
   与 RAM complement，`STRATA_UNIFIED_STARTUP` 默认开）。ninfer host preheat 与 GPU preload 分开；
   → task-24（与 WDDM 低优先项一起评估）。
6. **QSA streamed-KV verify 按 slot 预算分块（中）**：chunk-3 `0312 f4206a902` A3
   （`kv_stream_max_rows_per_chunk`、verify 分块 resolve/attend、`max_pages_per_q` +1→+2）。
   ninfer direct 分支超界会退回 host 读，无固定分块；→ task-22。
7. **Qwen4 long-chat/determinism/KV H2D skip/telemetry（中-高）**：chunk-4 `0436 0bcab671d`
   可移植子项 S1（≤4K 侧请求原地保留长对话 KV、conversation spill persist）、S2（system turn
   checkpoint 对齐）、S5（`prefill.cpp lm_run` 连续子块同段同层跳过重复 KV H2D staging，
   `STRATA_LM_KV_SKIP` 默认开）、N5（统一 `--deterministic`/`STRATA_REPEATABLE`）、N7 遥测。
   多卡与 release grid 不适用。→ task-23。
8. **host pin 拒绝回退（中）**：chunk-4 `0360 71d0c1038` 仅 A7 part 3——`session_init` 因 host pin
   被拒时清 `kv_resident` 重试为 KV 全驻留 VRAM；ninfer `qsa/kv_stream_host_tier.cpp` 失败直接
   throw。→ task-24（与 unified startup 一并评估）。
9. **Verifier >32 行逐行 non-finite 守卫（低-中）**：chunk-4 `0328 f9d15a26f` 仅 A20
   （`uint8_t nf_rows_[kVerifyMaxT]`）；可并入 Tree-16 verify 工作（task-19 备注）。
10. **hy4flash Ada FP8 预填（仅记录，不排期）**：chunk-6 `0593 de8e8dd1a`、`0631 6fb77d43b`
    为 Hy4.1 专属（BF16/Q8_0/IQ2/Q2_K 等量化面），v0.2.47 仅 opt-in；ninfer Qwen4 没有对应
    模型/量化面，不能直接搬，仅作 sm_89 预填研究参考。
11. **WDDM 低优先健壮性（仅记录）**：chunk-8 `0797 3c6f02830`（F14/F19 瞬时低显存退避重试/
    缩容后回升）、`0803 177e1136f` F21（Windows >100K 自动 prefill chunk 2048）、
    `0810 965ae966b` #8817（低显存主动驱逐/恢复前跳过）；ninfer 已有并发 2048 夹取与捕获失败
    回退 eager，待观察到 WDDM Event 153/启动瞬时 0 MiB 再考虑。→ task-24 记录评估。
12. **低优先单点**：`0064 bab18e905`（HC write cp.async）、`0078 14aee6ba0`（HC write v8）、
    `0102 e93a95ef5`（PCIe ASPM 唤醒探测）、`0046 ba54797d1`/`0061 199e021f3`（QSA
    `PA_I8_GATED`，q4_0 专用，task-9 已记录不适用）。

## 逐提交台账

各分片文件就是逐提交台账（每提交一行，含 seq、hash、subject、verdict、关键路径、证据）。
30 秒抽查某条：`Select-String -Path docs/maintainer/strata-commit-ledger/chunk-1.md -Pattern '^\\| 0035'`。

## 限制

- 账本基于 Strata 仓库 `git show` 与 ninfer HEAD `b5ff43ab7` + 当时未提交的 task-6..10 工作树；
  候选收益为代码/既有实测推断，除特别注明外**不是新测量值**。
- 合并提交的分支内容按 `rev-list` 顺序归到来源提交，不在合并行重复计候选；因此同一候选可能
  在多个 chunk 的台账中以“已覆盖/来源索引”出现，本 README 已去重归类。
- 未运行/未构建的审计项均标注为待 lead 验证；36 个 CANDIDATE 行不等同于 36 个独立任务。
