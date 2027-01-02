# Round 20：Flash-Next IQ3 decode 模板、按模型推导 host pin 预算、投机 verify 默认走 mapped host alias（2027-01-02）

## 1. 结论

1. **host arena pin 预算改为按模型推导**（`host_pin_budget_derived`）：预算 = 模型自身的 host 补集
   `routed_ask`，仅在启动快照可测时被 host guard allowance（空闲物理 − 12 GiB）截断。固定 29 GiB
   Windows 默认值被移除。显式 `NINFER_HOST_ARENA_GIB` 仍覆盖预算，`NINFER_EXPERT_HOST_ARENA_MB`
   仍然最高优先；guard、1300 MiB band、WDDM 850/1100、触发线等既有标准全部不变。
   效果：MTP k7 bf16 clean env 从 23.5/23.6 → **49.0/51.6 tok/s**（完整 31017 MiB pin、static seats
   51586）；C8 fp8 clean env 从 13.2 → 单请求稳态 **56.8 tok/s**、8 路并发稳态聚合 **65.14 tok/s**。
2. **投机慢于无投机的主因是宽 verify 默认拒绝静态 host 分区**：`verify_host_leg_enabled()` 现在默认
   开启（`NINFER_VERIFY_HOST_LEG=0/false/off/no` 可回退）。宽 verify 直接读 pinned mapped host alias，
   并允许 T=1 Finish 图按 mapped-alias 形式捕获，不再每层 re-seat/upload host 补集。
   效果：DFlash2 d5 bf16 clean env 从 35.7/39.4 → **60.3/83.6 tok/s**（accept 61.7%）；MTP k7 bf16
   clean env → **60.1/61.0/72.3 tok/s**（accept 92.3%）。同 prompt 无投机稳态 **67.1 tok/s**。
3. **IQ3_XXS/IQ3_S 接入 v2 decode token 模板**（`ggml_group_dot32<9/10>` 复用 `dot32<9/10>`，gate/up
   与 down 均按 `tokens<=8` 选择模板）：数值逐位一致（PPL 与 24-id 贪心完全一致），但单 token
   host_exposed 没有下降（11.50 vs 11.49 ms）；只在 verify 宽度下有约 3–4% 收益（DFlash2 d5
   60.3/83.6 vs 关模板 57.2/80.3）。保留该模板，但不宣称它是 no-spec 提速来源。

## 2. 代码改动（基于 `cbb158d47`）

- `src/runtime/engine/host_arena_budget.h`：新增 `host_pin_budget_derived(model_ask, measurable, allowance)`。
- `src/runtime/engine/model_instance.cpp`：`lock_budget` 由固定 29 GiB 改为上述推导；新增 `[ctl] host pin
  budget: model-derived ...` 日志，区分显式 `NINFER_HOST_ARENA_GIB` 与推导臂。
- `tests/runtime/test_host_arena_budget.cpp`：新增 `test_model_derived_pin_budget`（大模型全额、紧机被
  allowance 截断、小模型保留自身 ask、快照不可测保留 ask、对 0..40 GiB 的 min(ask, allowance) 性质）。
- `src/ops/moe/ggml/ggml_experts.cu`：IQ3_XXS(9)/IQ3_S(10) 进入 v2 decode gate/up 与 down 模板。
- `src/models/common/text_arch/execution/expert_stream.{h,cpp}`：`verify_host_leg_enabled()` 默认 on。

单测：`ctest -R "host_arena_budget|expert_budget_default"` 2/2 通过。

## 3. 正式测试数据（clean env = 无任何 `NINFER_*`，新构建，Flash-Next v7 full 工件）

prompt：`Count from 1 to 20, one number per line, nothing else.`（69 prompt tokens / 95 output tokens，
输出 1..20 全部一致）。

| 配置 | req#1 | req#2 | req#3 | req#4 | accept |
|---|---|---|---|---|---|
| 无投机 fp8 C1 | 8.79s 墙钟 | 6.0s（预热） | **67.1 tok/s** | – | – |
| DFlash2 d5 bf16 默认 | 8.7s（decode 14.1） | 60.3 | **83.6** | – | 75/95=78.9% 首轮，71/115=61.7% 稳态 |
| MTP k7 bf16 默认 | 9.6s（decode 12.7） | 60.1 | 61.0 | **72.3** | 72/78=92.3% |

- DFlash2 d5 关 IQ3 v2 模板（`NINFER_GGML_UP_V2=0 NINFER_GGML_DOWN_V2=0`）：57.2 / 80.3 tok/s，accept 相同。
- MTP k7 推导预算日志：`[ctl] host pin budget: model-derived 31017 MiB`、`static seats: 51586`。
- C8 fp8 默认：`model-derived 30429 MiB (host complement 30429 MiB, guard allowance 32541 MiB)`、
  `static seats: 52740`；单请求稳态 56.8 tok/s；8 路并发 round1 聚合 65.14 tok/s（round0 冷启动 13.71）。
- 每轮 host/device（request-log）：无投机 steady host 11.50 ms / dev 4.94 ms；DFlash2 d5 steady host
  48.7–67.7 ms / dev 0.23 ms；MTP k7 steady host 57.8–69.7 ms / dev 1.3–1.5 ms。Round 19 的投机臂为
  host 94–104 ms、无投机 host 9.8 ms。
- 数值门禁：`ninfer-perplexity --text .temp/flashnext-fix/n4_q1_recovered.txt --context 4096 --stride 2048
  --kv-dtype fp8`：模板 on/off 均 **PPL 1.331066**（3293 scored，mean_nll 0.285980），完全一致。
  注意：Round 19 的 1.287579 用的是 3294-scored 的规范语料（`D:\infer-rtx4090\n4_q1.txt`，当前机器
  不存在），recovered 副本差 1 个 token，故绝对 PPL 不可与 1.287579 直接比；本轮的 on/off A/B 是同语料。
- CLI 贪心 24 id（`--prompt "Compute 27 * 43. Answer with the number only:" --max-new 24 --greedy
  --kv-dtype fp8 --max-context 1024 --print-token-ids`）：模板 on/off 生成 ids 完全相同
  `1596 1144 4087 1156 25 21902 220 17 22 348 220 19 18 13 21134 440 1324 1132 13 14235 1534 1132 1324 13`。

## 4. 残余与限制

- mapped host-alias verify 首次请求有一次性的分区装载/上传成本：DFlash2 首请求 8.7s、MTP 首请求 9.6s
  （旧默认 5.4–5.6s），稳态无影响；`NINFER_VERIFY_HOST_LEG=0` 可回退。
- MTP k7 稳态 72.3 tok/s 仅略高于无投机 67.1；DFlash2 d5 83.6 明显更高。MTP 接受率 92.3% 已接近上限，
  剩余受 host 补集读取（~68 ms/轮）限制，本轮未再改 kernel 布局。
- IQ3 v2 模板对单 token 解码为中性（host 11.50 vs 11.49 ms），v2 求值并非 no-spec 瓶颈。
- q4native clean-env 回归（13:03 补测，`--vision --kv-dtype fp8`）：预算 18432 MiB（derived）、
  pool 17491.5 MiB、req#2–3 **109.4 / 109.0 tok/s**（Round 19 为 106.9 / 110.3），输出 1..20 一致，
  无 `FATAL`/`wddm-governor enter`；本次 pin/verify 改动只在 `!residency && mapped_alias` 分支，未影响全常驻模型。
- 未重测：视觉、32K/262K、C8×长上下文（这些路径本轮未改代码；32K 启动在 Round 19 已验收）。
- 测试日志与 runs：`H:\repo-current\.temp\perf\runs_round20_*.log` 与 `runs_flashnext\fn20_*`。

## 5. 提交与 release

- 代码提交：`89d09507e`（`feat(flashnext): model-derived host pin budget; IQ3 v2 decode token templates; verify host-leg default on (round20)`），已推 `origin/master`；`H:\repo-current` 的 `master` ref 已同步到该提交。
- 本地 release `R:\infer-a3b-release-20261224-final7`：4 个 exe 已替换（`ninfer-serve.exe` sha256 `b037ed560607c0a3...`），`SHA256SUMS.txt` 已更新，`manifest.json` 备份为 `manifest.task232.bak.json` 后新增 `task233`（release `v1.4.12-rtx4090`）。未打 tag、未建 GitHub release；live 未重启。
