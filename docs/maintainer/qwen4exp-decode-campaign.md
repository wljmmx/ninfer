# Qwen4Exp 单流 decode 优化战役：收口报告（P2–P7）

> 周期：2026-12-05 → 2026-12-09。终态 HEAD：本报告所在提交（前一提交 `94c43dff0`）。
> 模型：Qwen3.8-Flash-Next（Qwen4Exp）IQ3_XXS，产物 `R:\model\qwen3_8_flash_next_iq3xxs\qwen3_8_flash_next_iq3xxs_v6.ninfer`。
> 本文件是 P11 的交付物：把已交付状态、验收数字、否证清单、限制与遗留项一次写清；逐项证据仍以
> `qwen4exp-decode-port-register.md`、`qwen4exp-decode-host-budget.md`、`qwen4exp-decode-handover.md` 为准。

## 0. 最终交付（2026-12-09 21:4x 回归）

| 项 | 结果 |
|---|---|
| decode 单流（canonical recipe，512 生成） | **99.8 / 100.6 / 100.5 tok/s（中位 100.5 ≥100）**，tail3 9.57–9.63 ms，212-id sha `4baf6cb2…` 三次逐位 |
| 4K prefill（4,052 token） | **2.01k tok/s**（model elapsed 2.1 s），首 token id 760 |
| 三模型门禁 `tools\gate3.ps1 -Model all -Ppl` | **GATE OK**：qwen4exp 23.1 / moe35b 220.6 / dense27b 49.4，24-id 全 exact；PPL **58.1452**，dump `e54f9cb1…` |
| 测试门禁 `tools\gate_tests.ps1` | **GATE OK (tests) 6/6 PASS** |
| 模型边界审计 | **0 violation(s)** |
| 27B 稠密 q56（P6.5） | 47.1 tok/s（29.4 → +60%），PPL 不变，96-id 逐位；整步 825 GB/s（82% 峰值） |

回归日志：`.temp/p48/p11_regression.log`。

## 1. canonical recipe（唯一交付配置）

环境（decode/4K 共用主体；low-fill 仅测量会话）：

```
NINFER_STATIC_PLACEMENT=1  NINFER_TIER_ALIAS=1  NINFER_HOST_STATIC_SEATS=1
NINFER_EXPERT_PROFILE=<repo>\.temp\p37\profile_long.bin
NINFER_UPLOAD_TURNS=8  NINFER_UPLOAD_STAGE=1  NINFER_EXPERT_LAYER_WINDOW=1
NINFER_MOE_ROW_BLOCK=64  NINFER_BUDGET_EXPERT_MB=19000  NINFER_WINDOW_GRAPH=1
NINFER_HOST_FILL_THREADS=2  NINFER_HOST_FILL_DEPTH=8      # 测量会话的 low-fill
```

CLI：`--startup-planning-headroom-mib 256` ⇒ 规划器落 **pool 18223**（vram = kv 443 + pool 18223 + safety 256）。
不要设置 legacy `NINFER_HOST_ARENA_GIB` / `NINFER_HOST_PIN_GIB`。512 锚点：`--prompt "The capital of France is"
--max-new 512 --greedy --kv-dtype fp8 --max-context 2048 --print-token-ids`。

## 2. 目标与达成

| 目标 | 起始 | 终态 | 结论 |
|---|---|---|---|
| decode 单流 ≥100 tok/s（P6.3） | 20.8 | **100.5（三次中位，逐位）** | **达成** |
| 4K prefill ≥3,000 tok/s（P7） | 1.19–1.22k | 1.92–2.01k（≈2.0 s） | **否证**：本架构地板 ≈2.0 s，见 §5 |
| 三模型 24-id 逐位 + PPL 锚定 | — | 全绿 | 达成 |
| 27B q56 提速（P6.5） | 29.4 | 47.1 | 达成 |

decode 从 20.8 到 100.5 的关键路径：window graph（每 token 一次图发射）→ static placement（永久分区 +
固定座位）→ startup planning headroom（pool 18223）→ low-fill 测量口径 → PLE 唤醒/两轮 I/O 死锁加固
（P4.2f/P4.2i）。host 腿实测只剩 0.2–0.4 ms/token，kernel 已带宽/指令饱和。

## 3. 逐线状态

| 线 | 结果 | 依据 |
|---|---|---|
| P2 引擎隔离 | **全部关闭**（P2.5/P2.6/P2.7 + P2.8a-c + P2.9；共享引擎命名空间 `qwen3_5`→`text_arch`，228 文件） | handover、register |
| P3 统一地址空间/字节 | **全部关闭**（P3.2 实测 5.81 MB/token H2D、P3.3 由 P3.7 profile 播种覆盖、P3.6 PLE 页排序+保活读、P3.7 Slice 1+2） | host-budget §25 |
| P4 decode 优化 | **全部关闭**：P4.1b 静态落座（canonical 使用）、P4.6a Slice A alias（canonical 使用；S3 不排期）、P4.8 预测环否证、P4.9 预测填充否证 | host-budget §26 |
| P5 发射合并 | **全部关闭**：P5.1 linear_group（−144/token）、P5.2 expand 3→1（−21）、P5.3 目标撤回 + 死桶清理；去发射数由 window graph 实现 | launch-fusion §9 |
| P6 decode 验收 | **通过**：三次 100.4/101.1/100.7（P6 轮）、三次 99.8/100.6/100.5（收口轮），中位 ≥100、ids 逐位 | p6_acceptance.txt、p11_regression |
| P7 prefill | **完成（否证）**：4K = 1.92–2.01k tok/s，地板 ≈2.0 s；16 条假设已否证 | v13-prefill-campaign-report.md |

## 4. 否证清单（防止重走）

- host 腿单独发布、静态整帧、整层 strip 图、异步发射（window graph 已消）、device 侧采样+gather（host 腿实测 ≈0.3 ms）、
  三类 ILP 形态（down 双槽 / gate-up 两行 / GEMV 两行）、q56 进一步微调（825 GB/s = 82% 峰值）、
  "启动期预捕获 band"（`prepare_graphs()` 已天然满足）、预测环（Δ=0.00±0.23）、预测驱动异步页填充
  （4K：base 1.92–1.93k vs plan 1.80k）、rank-major 静态帧（正确但 10.9 tok/s）。
- prefill 侧 16 条：字节不可减、来源不可换、时序不可叠、布局不可换、内核已是 Strata 0.55×（详见战役报告 §3）。

## 5. 已知限制

1. **prefill 地板 ≈2.0 s**：内核 886 ms + 每层 254 MB 主机腿 0.87 s，routing 依赖使两腿串行且共用同一 DDR5
   带宽。要更快只有换硬件（≥64 GB 可 pin 主机内存 / 更高带宽）或改数值（FP8 host tier，逐位门禁不允许）。
2. **机器状态漂移**：同 recipe 同二进制在不同 boot/温度下 decode 96–101 tok/s；A/B 必须配对、报告 Δ，绝对值要带状态。
3. **R: 卷（ZHITAI TiPlus9100）累积读后会降级**：preheat 可能 fail-fast（`lane read did not complete within
   60000 ms`），极端情况进程停在 finalizing target 变成 terminating 僵尸（需重启）。测量会话用 low-fill 可降低触发率。
4. **q56 长生成舍入分叉**：q5/q6 GEMV 与 folded MMA 的累加顺序不同，120-token 第二提示在 token 74 分叉
   （near-tie，PPL 不变）；逐位门禁仍用原生产物。
5. 27B 带投机 `--spec dflash2 --draft-tokens 3` 可达 101–102 tok/s，但非 greedy 逐位，只能作时延选项。

## 6. 遗留项（不属于本次收口）

| 项 | 状态 | 说明 |
|---|---|---|
| P9.2 逐 id 对拍（中英混排/代码块/`<tools>`/四档 effort/媒体占位） | **可执行（工具已通，待做 harness）** | 2026-12-09 复核：网络可用（PyPI/GitHub 均 200），`pip install --no-deps jinja2 tokenizers` 已成功装到 `.temp/p48/pydeps`（jinja2 3.1.6 / tokenizers 0.23.3），`Tokenizers.from_file(R:\model\qwen4exp\hf\tokenizer.json)` 已能编码出参考 id（示例 `Hello, 世界! …` → `9419 11 220 96748 0 687 …`）。剩余 = 引擎侧 prompt dump + Python 比对 harness（~0.5 天） |
| P9.3 模板渲染字节对拍 | **可执行（工具已通，待做 harness）** | jinja2 3.1.6 已装；HF 模板含 transformers 专有 `{% generation %}` 标签，去掉后即可渲染（首渲染报 `unknown tag 'generation'`，已知 workaround）。参考模板资源：`R:\model\qwen4exp\hf\chat_template.jinja`（9,004 B）、`R:\model\qwen3_8_27b_v3\gguf-resources\chat_template.jinja`（9,712 B）、产物模板 `.temp/p103/chat_template_v6.jinja`（10,776 B，含 effort 别名 high/max→xhigh、minimal→low）；P9.1（`reasoning_effort=off`）已完成并有单测。剩余 = 引擎侧字节导出 + 比对（~0.5 天） |
| P10.3 35B 退化输出根因 | **进行中** | v17 产物 96-id 非退化、PPL 42.4785；剩 llama.cpp 同 prompt 逐层数值对比（本机无构建） |
| P4.6a S3 设备侧寻址 | 不排期 | decode 已由图收敛为一次发射，prefill 侧等价物 P4.9 已否证 |

## 7. 复现

```powershell
# 构建
cd H:\TeleAgentWorks\repo
cmd /c "call H:\vs_ide\VC\Auxiliary\Build\vcvars64.bat > nul && cmake --build build-win --target ninfer ninfer-perplexity -j 12"

# 三模型 + PPL 门禁
powershell -NoProfile -ExecutionPolicy Bypass -File tools\gate3.ps1 -Model all -Ppl
powershell -NoProfile -ExecutionPolicy Bypass -File tools\gate_tests.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File tools\audit_model_boundaries.ps1

# canonical 512 decode（Python 驱动，脚本内含 recipe）
python .temp\p48\anchor_new_recipe.py 512

# 4K prefill（args 文件 + run4k.ps1，见 v13 战役报告 §7）
```

## 8. 证据索引

- `docs/maintainer/qwen4exp-decode-handover.md`（§0 状态、§1 recipe、§2 锚点）
- `docs/maintainer/qwen4exp-decode-host-budget.md`（§18 pool A/B、§20 斜坡、§21 P4.2i、§23 nsys 预算、§24 P6.5、§25 P2/P3/P4 收口、§26 P4.9 否证）
- `docs/maintainer/qwen4exp-decode-port-register.md`（全部条目行）
- `docs/maintainer/qwen4exp-decode-launch-fusion.md`（P5）
- `docs/maintainer/qwen4exp-decode-rank-tiering.md`（P3.7/P4.6a 实验史）
- `docs/maintainer/v13-prefill-campaign-report.md`（P7 16 条否证与地板推导）
- `.temp/p48/p11_regression.log`、`.temp/p48/p6_acceptance.txt`、`.temp/p48/anchor_512_headroom.log`
