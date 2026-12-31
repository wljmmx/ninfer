# HC wide BF16-TC opt-in：三层门禁与 workspace 预留确认（task-30）

- **task-62 更新（2026-12-31）**：用户明确要求默认启用 wide/NG4/FUSE_RED；自 task-62 起
  `wide_pair_policy.h` 三个开关默认 ON，显式 `NINFER_HC_BF16TC*=0|false` 可关闭（NG4/FUSE_RED
  仍需 base）。本文以下为 task-30/49 时期“默认 OFF”历史记录；当前默认值、启动崩溃静态复核、
  影响评估与门禁命令见
  [hc-wide-task62-default-on-and-crash-review-2026-12-31.md](<hc-wide-task62-default-on-and-crash-review-2026-12-31.md>)。
- 任务：`task-30`（负责人 ada-gdn）；日期 2026-12-31。
- ninfer 工作仓：`H:\TeleAgentWorks\ninfer-4090-port\ninfer`（`H:\repo-current` 是指向它的 junction）。
  落笔时 HEAD `27f7ba00d`（`docs: three-tier VRAM/RAM/SSD memory design and task re-plan`）；工作树有并行任务的未提交改动
  （`text.cpp`、`model_instance.cpp`、`control.cpp`、`qsa_*`、`dflash2*` 等），本文只认领下面列出的文件。
- 设计依据：[three-tier-memory-design-2026-12-31.md](<three-tier-memory-design-2026-12-31.md>) §3.4/§4.2/§6/§7
  （HC wide scratch 显式列入 workspace 预算；历史 task-30 时期默认 OFF；GPU 由 lead 统一执行）。
- 写范围：`startup.cpp`（仅 scratch 预留）、新测试 `test_fused_wide_plan.cpp` + `tests.cmake` 注册、新脚本
  `tools/gates/hc_wide_three_tier_gates.py`、本文件。**未改** `controller_recipe.h`、`model_instance.cpp`、
  `execution/**`、`qsa/**`、`dflash2/**`；未跑项目构建、未跑 GPU、未提交。
- 开关默认值（task-62 起为 ON；显式 0/false 关闭）：`NINFER_HC_BF16TC`（T=9..24）、
  `NINFER_HC_BF16TC_NG4`（T=25..32，需 base）、`NINFER_HC_BF16TC_FUSE_RED`（融合 reduce，需 base）。
  历史 task-30 结论“过门禁前保持 OFF”已被 task-62 的用户要求取代；门禁脚本 unfused 臂需显式置 0。

## 0. 结论速览

| 项 | 结果 |
|---|---|
| startup.cpp 预留 | 已加（仅 env 开启时生效）：`hc_mix_scratch` 对每个矩形按可触达 wide token 上限取 `max(mix_scratch, hc_fused_pair_wide_workspace_bytes(hi))`；默认 OFF 时 plan 逐字节不变 |
| 预留是否“必要” | 数值上 2048×256 / 2560×320 的 wide scratch 是 mix 的 1.94× / 2.41×（≤849,920 B）；之前靠 `text_prefill`（chunk≥128 的 HC roots+mix，≈5.9–7.3 MB）的余量够用，但余量是偶然的。显式预留消除对其它 stage 的依赖，并落实设计 §3.4/§4.2；512×64 上 mix 已大于 wide（0.53×），`max` 保持 mix |
| host 验证（本轮已做） | `startup.cpp` MSVC 单 TU 编译 exit 0；新 host 测试 MSVC 编译 exit 0、g++ 独立构建运行 `fused wide plan: ok`；脚本 `py_compile`/`--help` exit 0 |
| GPU 验证 | **未跑**（按任务约束）。矩阵、脚本、`NINFER_ALLOC_DEBUG=1` 证明点见 §3–§5，由 lead 执行 |
| recipe 默认 | **保持 OFF**，未提议改 `controller_recipe.h` / `model_instance.cpp`；门禁清单见 §6 |

## 1. startup.cpp 改动（仅 scratch 预留）

文件：`src/models/common/text_arch/program/planning/startup.cpp`

- L14：`#include "ops/gated_residual/wide_pair.h"`（带入 `wide_policy::enabled/max_tokens/kMinTokens` 与
  `hc_fused_pair_wide_workspace_bytes`；policy 纯 host，无 CUDA 头依赖问题）。
- L583–605（`build_workspace_plan` 的 `hc_mix_scratch` lambda）：

```cpp
const bool hc_wide_planned = ops::detail::hc::wide_policy::enabled();   // plan-time snapshot
const auto hc_mix_scratch = [&](WorkspaceLayoutBuilder& layout,
                                const execution::HcParameters& hc, int first, int last) {
    std::size_t bytes = execution::hc_mix_workspace_capacity_bytes(hc.block_form(), first, last,
                                                                 device_execution);
    if (hc_wide_planned && hc.compact()) {
        const int first_wide = std::max(first, ops::detail::hc::wide_policy::kMinTokens); // 9
        const int last_wide  = std::min(last, ops::detail::hc::wide_policy::max_tokens()); // 24 / 32
        if (first_wide <= last_wide) {
            const std::size_t wide =
                ops::detail::hc::hc_fused_pair_wide_workspace_bytes(last_wide);
            bytes = std::max(bytes, wide);
        }
    }
    scratch(layout, bytes);
};
```

行为：

1. **默认 OFF**：`wide_policy::enabled()` 为 false → `bytes` 与改前完全相同、scope 结构不变、`general_capacity` 与所有
   `text_prefill / ordinary_round / mtp_prefill / mtp_round / dflash_*` 数字不变。
2. **env 开启**：对 `target_body` 中每个 block 的 `input_hc` 与 `post_attention_hc` 矩形（`first..last` 覆盖
   prefill `1..chunk`（含尾块）、ordinary `batch..batch`、MTP verify `batch*verify`、DFlash2 target
   `batch*verify` 等），把 `[max(first,9), min(last, max_tokens())]` 的最大 wide 字节数计入，取 mix/wide 较大者。
   `hc_fused_pair_wide_workspace_bytes` 随 token 单调递增，故用 `last_wide` 即可覆盖该矩形内所有 wide 列数。
3. **只有 compact 权重才计价**（`hc.compact()`，即 `HcMixWeights` / `down_fused`）：非 compact（Q5 separate form）
   时 `hc.cpp` 的 `hc_mix_into` 不会调用 wide（要求 `weights.compact()`），故不预留。
4. **范围正确性**：`TextContext::hc_combine` / `hc_mix_into` 只在主 target forward 的层循环里调用（`hc.cpp` L135/L67，
   `text.cpp` L4544/L4559/L4583/L4596/L4698）；MTP draft block 路径（`text.cpp` L1373–1390）直接用
   `ops::hc_combine_norm` + `hc_mix`，不经过 wide 接线，故 `mtp_hc_mix_scratch` 不预留 wide（不虚增 MTP plan）。
5. **env 语义**：plan 在启动时读一次 `enabled()`；运行期 policy 每次调用读 env。因此 **env 必须在进程启动前设置**；
   启动后中途把 `NINFER_HC_BF16TC` 从无到有地打开，会在无预留的 arena 上触发 wide scratch 分配（`alloc_bytes`
   超限抛 `bad_alloc`，不是 fallback）。这属于运行时切换开关的未支持场景，与其它启动期 env 契约一致；文档与脚本都按
   “每进程启动前设定 env”执行。

## 2. scratch 数值与 headroom（host 计算的精确值）

`wide` = `wide_policy::workspace_bytes(T,W,R)`（`part` 对齐 256 + `lo` 对齐 256）；`mix` =
`hc_mix_workspace_capacity_bytes(HcMixWeights, T, T)`，4090/sm89 Block 路由 `splits=8`：

| geometry | T | wide B | mix B | wide/mix |
|---|---:|---:|---:|---:|
| 512×64 | 9 / 16 / 24 / 32 | 11,264 / 19,456 / 29,184 / 38,912 | 20,992 / 36,864 / 55,296 / 73,728 | 0.53 |
| 2048×256 | 9 / 16 / 24 / 32 | 154,368 / 274,432 / 411,648 / 548,864 | 79,616 / 141,312 / 211,968 / 282,624 | 1.94 |
| 2560×320 | 9 / 16 / 24 / 32 | 239,360 / 424,960 / 637,440 / 849,920 | 99,328 / 176,128 / 264,192 / 352,256 | 2.41 |

- 最大 wide scratch = **849,920 B（2560×320，T=32）**；T=24（base 上限）为 637,440 B；T=16 为 424,960 B。
- 现有 `work_` 容量的来源：`general_capacity = max(text_prefill, ordinary_round, mtp_prefill, mtp_round,
  dflash_context, dflash_round, causal_score)`；`text_prefill` 的 `prefill_chunk` 必须是非零 128 的倍数，在最小
  chunk=128 时 HC roots + mix scratch 已约：
  - 2048×256：roots(residual+normalized+input+injection) 4,720,640 B + mix 1,130,496 B ≈ 5.58 MiB（再加 plan 末尾
    2 MiB slack）；
  - 2560×320：roots 5,900,288 B + mix 1,409,024 B ≈ 6.97 MiB（再加 2 MiB slack）。
  实际 `text_prefill` 还含 attention/GDN/FFN 等，容量更高；verify 帧在 `hc_mix_into` 时 live 只有 roots，free
  远大于 ≤0.81 MiB 的 wide scratch。这就是“当前 work_ 有余量”的来源。**显式预留后不再依赖它**。
- 几何对应真实产物：`2048×256` = Qwen4-35B-A3B（`qwen4_35b_a3b_q4native`、`qwen4_35b_a3b` precision，hidden 2048 /
  hc_lowrank 256）；`2560×320` = Qwen3.8-Flash-Next v7 full（hidden 2560 / hc_lowrank 320）。**512×64 是合成几何**，
  没有真实模型产物：其 GPU 覆盖走 op 测试 `ninfer_hc_fused_wide_test`（512×64/2048×256/2560×320 × T=9..32），
  plan 算术由新 host 测试覆盖。

## 3. Host 侧验证（本轮已执行，无 GPU）

1. **startup.cpp MSVC 单 TU 编译**（与 `build-win/compile_commands.json` 中 `ninfer_model_runtime` 的 hc/startup 条目同 flags，
   源/包含路径重定位到 live 仓，输出到 `%TEMP%\ada-gdn-task30`，不动 `build-win`）：

```
cl.exe /nologo /TP -DNINFER_ARCH_SM89=1 -DNINFER_ENABLE_K8V4=1 -DNOMINMAX -DWIN32_LEAN_AND_MEAN
  -I include -I src -I third_party/xgrammar/cpp -I third_party/llama-jinja -I third_party/xgrammar/include
  -external:I third_party/xgrammar/3rdparty/picojson -external:I <CUDA 13.5>/include -external:I <CUDA 13.5>/include/cccl
  -external:I third_party -external:I third_party/xgrammar/3rdparty/dlpack/include -external:W0
  /DWIN32 /D_WINDOWS /EHsc /O2 /Ob2 /DNDEBUG /std:c++latest -MD /utf-8 /Zc:preprocessor /O2 /Ob3 /Oi /Ot /arch:AVX2
  /Fo<temp>/startup.obj /Fd<temp>/startup.pdb /FS /c src/models/common/text_arch/program/planning/startup.cpp
```

   结果：**exit 0**（10.0 s，obj 1,087,399 B）；唯一输出是项目自带的 `D9025: overriding '/Ob2' with '/Ob3'`。
2. **新 host 测试** `tests/ops/gated_residual/test_fused_wide_plan.cpp`（189 行），在
   `tests/ops/gated_residual/tests.cmake` 注册为 `ninfer_hc_fused_wide_plan_test`（`LIBRARIES ninfer_ops`，host-only，
   无需 CUDA 设备）：
   - 覆盖 512×64 / 2048×256 / 2560×320，T=1..32：`hc_fused_pair_wide_workspace_bytes` 定义域（<9 返回 0）、与
     `wide_policy::workspace_bytes` 一致、256 对齐；`eligible` 在 base/NG4 下的 T 域；
   - 校验 2048×256/2560×320 上 wide>mix（预留的必要性）、512×64 上 wide≤mix、常量 274,432 / 548,864 / 424,960 /
     849,920 与上表一致；
   - 对 21 个矩形区间（`1..128`、`1..512`、`1..4096`、`9..16`、`1..16`、`16..16`、`17..24`、`25..32`、`1..32`、
     `4..12`、`1..8`、`33..64`、`7..25`、`8..8` 等）用暴力最大值核对 `startup.cpp` 的 clamp 规则
     `[max(first,9), min(last,max_tokens)]`；
   - 非法几何 1000×256 被 policy 拒绝且不计价；T<9 返回 0。
   - 结果：MSVC `/TP` 单 TU 编译 **exit 0**；用 g++ 独立构建（`mix/plan.cpp`、`mix/operands.cpp`、`core/layout.cpp`、
     `core/tensor.cpp`、`core/dtype.cpp`、`core/memory.cpp` + 一个仅提供 `hc_geometry()/set_hc_geometry` 与
     `hc_mix_workspace_capacity_bytes` 转调的临时 wrapper）运行：**exit 0，`fused wide plan: ok`**。说明：独立运行用的是
     `mix::capacity` 的真实实现（与 `ninfer_ops` 内同一份 plan/operands 源）；项目构建时测试直接链接 `ninfer_ops`，
     wrapper 不在仓库内。
3. **门禁脚本** `tools/gates/hc_wide_three_tier_gates.py`：`python -m py_compile` exit 0、`--help` exit 0；
   **未在本机执行**（需要 GPU 与模型产物）。
4. 任务 27 的 `hc.cpp` wide 接线仍在（L36/L73/L80/L142/L143），此前 MSVC 单 TU 编译 exit 0；其后 `hc.cpp` 被并行任务
   改过（工作树 M），本任务未触碰该文件。

## 4. GPU 门禁矩阵（由 lead 执行）

### 4.1 约定

- 每次运行前清空所有 `NINFER_*`，只加该 arm 的开关（脚本的 `clean_env` 已如此）；不要与其它 GPU 任务并发，按既有约定
  包一层 `.temp/qsa_stream/bench_mutex.py`（重上下文建议再包 `bench_guard.py`）。
- 二进制约：`build-win\apps\{ninfer,ninfer-perplexity,ninfer-serve}.exe` 或 `--exe-dir R:\infer-a3b-release-20261224-final7`
  （release 目录的 `ninfer.exe` 等；确保是含 task-27 接线的同一 build）。
- 产物默认：`q4native` → `R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer`（2048×256）；
  `flashnext` → `R:\model\qwen3_8_flash_next_iq3xxs_full\qwen3_8_flash_next_iq3xxs_v7_full.ninfer`（2560×320）。
  也可 `--artifact label=path --only-artifacts ...` 换 precision/其它产物。
- env 组记号：
  - **U**（unfused）= 无任何 HC env（等价默认；`NINFER_HC_FUSED` 也不设）
  - **W** = `NINFER_HC_BF16TC=1`
  - **WF** = `NINFER_HC_BF16TC=1` + `NINFER_HC_BF16TC_FUSE_RED=1`
  - **WN** = `NINFER_HC_BF16TC=1` + `NINFER_HC_BF16TC_NG4=1`
  - **WNF** = 三项全开（脚本 `WIDE_ALL`）

### 4.2 测试与命令

1. **单测**（项目构建后）：
   `ninfer_hc_fused_wide_host_test`（策略）、`ninfer_hc_fused_wide_plan_test`（新，plan 算术）、
   `ninfer_hc_fused_wide_test`（GPU：T=9/16/17/24/25/32 × 512×64/2048×256/2560×320；wide vs unfused 的
   residual/normalized/block_input/injection、FUSE_RED 逐位、injection alias），以及既有 `ninfer_hc_*` / `hc_mix*` 全绿。
2. **cli 套件**（24-id + 短/长 PPL 的自动矩阵）：
   `python tools\gates\hc_wide_three_tier_gates.py cli --out .temp\hc-wide-gates`（默认产物 q4native+flashnext；
   `--exe-dir` 选 release）。默认输出 `report.json` / `report.md`；加 `--require-wide-exact` 时把 U vs W 的 24-id 差异也作为
   硬失败。
3. **alloc 套件**（`NINFER_ALLOC_DEBUG=1`）：
   `python tools\gates\hc_wide_three_tier_gates.py alloc --out .temp\hc-wide-gates`
4. **serve 套件**（针 + 三层遥测 + 预热后 FUSE_RED 重放）：
   - MTP k7（live 默认）在 C1/C4/C8 的 live 风格扫描：
     `python .temp\qsa_stream\bench_mutex.py python tools\gates\hc_wide_three_tier_gates.py serve --out .temp\hc-wide-gates --contexts 32768,131072,262144 --concurrency 1,4,8 --serve-spec mtp --serve-draft 7 --serve-kv-dtype rk4v4`
     （C4/B4→T=32，wide 需 NG4；C8/B8→T=64 unfused；C1→T=8 unfused）。
   - C1 wide-active（DFlash2 d15→T=16；MTP k7 在 C1 只有 T=8）：
     同命令加 `--only-artifacts flashnext --concurrency 1 --serve-spec dflash2 --serve-draft 15 --serve-kv-dtype bf16`。
   - 其它可达宽帧：`--serve-spec dflash2 --serve-draft 8 --concurrency 2`（T=18）、draft 12 C2（T=26）、draft 15 C2（T=32）
     等（见 4.3 表）。
   - 若 live recipe 需要额外 serve flags（例如 `--host-context-mib`、`NINFER_*` 显式项），用 `--serve-arg` 逐项追加；
     脚本不会覆盖产物/recipe 的默认调参，只加上述命令行与 env。
5. **手跑等价的单条命令**（便于对照既有 golden）：
   - 24-id：`build-win\apps\ninfer.exe <artifact> --prompt "<gate_prompt_400.txt 前 400 字符>" --max-new 24 --greedy --kv-dtype fp8 --max-context 1024 --print-token-ids`
   - T=1 SIMT pair：接 `set NINFER_HC_FUSED=1`（vs 再加 `NINFER_HC_BF16TC=1` 等）。
   - T=8/T=7：加 `--spec mtp --draft-tokens 7` / `--spec dflash2 --draft-tokens 6`。
   - wide-active C1：加 `--spec dflash2 --draft-tokens 8|12|15`（verify=9|13|16）。
   - PPL 短：`build-win\apps\ninfer-perplexity.exe <artifact> --text .temp\p48\ppl_text.txt --context 512 --stride 256 --kv-dtype fp8 --log-level warning`
   - PPL 长：`--text D:\ninfer-4090\n4_q1.txt --context 4096 --stride 2048 --kv-dtype fp8 --log-level warning`
     （与既有长 PPL 门禁一致；`D:\infer-4090\n4_q1.txt` 存在，17,081 B）。

### 4.3 模型级门禁表（判据）

| # | 臂 / 达成的层宽 | env | 判据（硬/记录） |
|---|---|---|---|
| 1 | **T=1 解码**（无 spec） | U vs WNF；`NINFER_HC_FUSED=1` vs `NINFER_HC_FUSED=1`+WNF | **硬**：24-id 逐位相同（T=1 永不 wide-eligible；T=1 SIMT pair 代码未动） |
| 2 | **T=2..8 回归**：MTP k7 C1→T=8；DFlash2 d6 C1→T=7 | U vs WNF | **硬**：24-id 逐位相同 |
| 3 | **DFlash2 verify T=9/13/16**：draft 8/12/15，C1 | U / W / WF | 硬：WF≡W 逐位；W vs U 记录 ids 相等性与首个差异位（默认仅记录，`--require-wide-exact` 才硬；阈值由 lead 定） |
| 4 | **MTP k7 批 verify**：B1→8（边界）、B2→16（W）、B3→24（W base）、B4→32（W 在 T=32 不 eligible→回退 unfused；WN 才 wide） | U / W / WN / WNF | 硬：T=8、T=32 且仅 W（无 NG4）时 W≡U 逐位（验证“不 eligible 回退”）；B2/B3/B4 的 WN/WNF 记录与 U 差异；WF≡W |
| 5 | **T=25..32（NG4）模型可达组合**：T=25=(B5,d4)，26=(B2,d12)，27=(B3,d8)，28=(B4,d6)，30=(B2,d14)，32=(B4,d7) 或 (B2,d15) | U / WN / WNF | 29、31 不能分解为 `B*(d+1)`（B≤8,d≤15），无模型帧；由 op 测试 T=25/32 覆盖。其余记录差异，WN≡WF（FUSE_RED） |
| 6 | **Tree-16**：T=16 verify（C1） | U / W / WF | 当前 Tree-16 默认 blocked（task-19）；若 lead 的帧可用则同 #3；否则记录 skipped |
| 7 | **PPL 短/长**（ctx512/stride256；ctx4096/stride2048） | U vs WNF | **硬**：`overall` 数值逐位相同（PPL 走 512/4096 列的 prefill + 单列 decode，不经 T=9..32；若某次出现 9..32 尾块导致差异，必须记录并解释后再定阈值） |
| 8 | **needles 32K/128K/262K × C1/C4/C8** | U / W / WF（serve） | 硬：HTTP 200、每个响应含 needle（`ORION-7Q4`）、WF≡W 响应逐字相同、重放稳定；W vs U 的响应相等性记录（wide-active 允许私有累加序带来的差异） |
| 9 | **capture/replay + FUSE_RED** | WF（或 W vs WF） | 脚本对每个 arm 在预热（校准批次）后重复 `--repeats` 个相同批次：要求重放文本一致；预热时 FUSE_RED 计数器已分配、NG4 smem 属性已设置，后续 round 走捕获后的融合 reduce。若“首调用就在捕获内”则自动回退到独立 reduce（数值等同 WF 的独立 reduce） |
| 10 | **workspace / 分配** | alloc 套件 + serve 日志 | **硬**：无 `bad_alloc`/`[alloc] device arena wants`/`[alloc] layer ... failed`；`summary gpu workspace peak  used / capacity` 的 used ≤ capacity；`[stage] workspace:` 行存在且与 env-off 对比只出现 wide 预留带来的增量（或不变，若 prefill 仍主导） |

关于“wide 是否进 recipe 默认”的数值接受标准：由于 wide down/up 采用自己的 FP32 累加顺序（与 task-21 文档一致），
24-id 可能出现少量翻转；**阈值须在 promote 前由 lead 先确定**（例如：T=1/T=2..8 必须 0 差异；wide-active verify 的
24-id 差异 ≤N 个位置且 PPL Δ 在给定范围内；长上下文 needles all-hit；否则保持 OFF）。

### 4.4 `NINFER_ALLOC_DEBUG=1` 证明点与读取方法

1. **启动 plan**：`[stage] workspace: prefill <B1> round <B2> mtp_prefill <B3> mtp_round <B4> dflash_ctx <B5>
   dflash_round <B6> causal_score <B7> chunk <N>` 与 `[stage] workspace total=<B> text=<B> vision_cap=<B>`。
   比较 `alloc` 套件里 env off vs env on（WNF）的同产物臂：验证 `hc_wide_planned` 生效时 plan 变化只落在 HC scratch
   相关的 stage（可能因 prefill 仍主导而 total 不变，此时 `gpu workspace peak`/`[stage] layer ... mixer` 的 used 应显示
   余量充足）。
2. **运行期**：`[stage] layer 0 mixer start: used <U>` / `mixer end: used` 与 `>=90%` 时的
   `[stage] layer <n> mixer: used <U> of <C>`；任何超限都会打印 `[alloc] device arena wants <W> byte(s) at offset <O>,
   holds <C>` 或 `[alloc] layer <n> ... failed at columns=<T>: arena peak <P> of <C>`（脚本用正则抓取）。
3. **CLI summary**：`summary gpu workspace peak <used> / <capacity>`（`print_metric` 第 12/38 列固定宽度；
   脚本按列解析），以及 `free after startup`、`free after weights`、`gpu sequence used`。判据：used ≤ capacity；
   WNF arm 同样成立。
4. **T 覆盖**：CLI/alloc 套件覆盖 T=1、T=8（MTP k7 C1）、T=9（DFlash2 d8）、T=16（DFlash2 d15）；
   T=24/32 需批 verify，由 serve 套件（MTP k7 C3/C4 或 DFlash2 d7 C4 / d15 C2）在 `NINFER_ALLOC_DEBUG=1` 下运行并解析
   同一组行（脚本的 `clean_env` 会剥掉外部 `NINFER_*`，须加 `--serve-extra-env NINFER_ALLOC_DEBUG=1`）。`512×64` 无真实模型，由 op GPU 测试
   `ninfer_hc_fused_wide_test` 的几何扫描 + 本 host plan 测试覆盖。
5. **失败回退**：当 NG4 smem 属性不可用或宽路径返回 false 时，`hc_mix_into` 会走 flush+unfused；alloc 日志应显示
   后续 `[stage] layer ... mixer` 的 used 回到 mix 级别（无 bad_alloc）。若在 T=32 只开 `NINFER_HC_BF16TC=1`（无 NG4），
   应看到 wide 不触发、结果与 U 逐位相同（#4）。

## 5. 三层占用采集与 1300 带

脚本 `serve` 套件对每个 (artifact, context, concurrency, env) 记录：

| 层 | 采集 | 说明 |
|---|---|---|
| **VRAM** | `GET /control/state` 的 `runtime`（`configured_concurrency`、`expert_pool_mib`、`qsa_stream_slots/window_blocks`、`free_mib`=WDDM free、`wddm_active`）与 `tiers.vram`（`free_mib/used_mib/...`；当前 handler 填 `free_mib`（来自 WDDM）、`expert_pool_mib`、`kv_device_mib`、`qsa_slots/qsa_slot_mib`、`state_images_mib`、`workspace_mib`、`graphs_mib`，其余为 null 并列入 `unobserved`）；`nvidia-smi --query-gpu=memory.used,memory.total,memory.free` 在请求期间 1s 采样 | 请求后 idle 的 `runtime.free_mib`（= `tiers.vram.free_mib`）用于 1300 带检查：`--band-low 1200 --band-high 1300`，`--require-band` 时硬判；`wddm_active` 应为 false |
| **RAM** | `tiers.ram.*`（`host_kv_mib/host_kv_used_mib/qsa_window_mib/state_host_mib/staging_mib` 等；`expert_arena_mib/expert_pinned_mib/expert_pageable_mib/qsa_slot_table_mib/qsa_index_host_mib` 目前为 null，等 task-31/33 的引擎 getter）；引擎日志 `[host-context] budget: ... charged, lazily pinned ...`、`[host-context] pinned ... refused`、`[wddm-governor]`、`[spill] need/freed`；`report.json.host_telemetry` 记录套件前后物理可用 RAM 与磁盘余量 | 不新增 host 常驻：HC wide 只多占 `work_`（VRAM）；同请求前后 pinned/arena 不应因 wide 变化（对比 U vs WNF 的日志） |
| **SSD** | `tiers.ssd.*`（`dir/free_mib/headroom_mib/qsa_capacity_mib/qsa_allocated_mib/qsa_written_mib/spill_capacity_mib/spill_allocated_mib/spill_written_mib/stale_files`；当前多为 null，等 task-31/34/28 接线）；日志 `[qsa-tier] backing ...`、`[qsa-tier-plan] ...`、`[spill] auto capacity ...`；`host_telemetry` 的 out/temp 盘 free MiB 前后值 | HC wide 不创建任何 SSD 文件/常驻；SSD 变化应只来自 QSA/spill 既有路径；2 GiB headroom 语义不由本任务改动 |

- **1300 带**：设计文档不变量为 Auto expert-pool 稳态空闲显存约 [1200,1300] MiB、WDDM LOW/HIGH 850/1100 MiB。脚本在
  `--require-band` 时检查请求后 idle 的 `runtime.free_mib` 落在带内且 `wddm_active=false`；另看 nvidia-smi 采样最小值。
  若 lead 的 live 启动参数故意不是 auto 带（例如 repeatable/显式 EC），按实际 policy 记录并在门禁表里注明，不私自改默认。
- `/control/state` 的 `tiers`/`runtime` schema 以工作树当前的 `src/serve/control.cpp` 为准（并行任务可能补齐更多字段；
  脚本原样保存整份 JSON 并抽取已知字段，对 null 只记录不判失败，除 band 字段）。

## 6. 是否可进 recipe 默认

**结论：本轮不提议进 recipe 默认，保持 OFF（三个 env 都不设即旧行为）。未改 `controller_recipe.h`/`model_instance.cpp`。**
Promotion 前需由 lead 全部满足：

1. `ninfer_hc_fused_wide_plan_test`、`ninfer_hc_fused_wide_host_test`、`ninfer_hc_fused_wide_test` 及既有 HC/mix 套件全绿。
2. GPU 门禁表 #1–#10 的硬判据通过；wide-active 的 24-id/PPL 差异在 lead 事先书面确定的阈值内（推荐先求 0 差异；若有
   翻转需列出位置与原因）。
3. needles 32K/128K/262K × C1/C4/C8 命中、响应一致（U vs W / WF 记录）、三层占用不破 1300 带、WDDM inactive、
   host pinned/arena 与 SSD 无新增常驻。
4. capture/replay 预热后 FUSE_RED 逐位一致、重放稳定；`NINFER_ALLOC_DEBUG=1` 下 T=9..32（可达宽度）与 512×64 /
   2048×256 / 2560×320 无 bad_alloc、无意外 fallback。
5. 满足后由 lead 决定是否在 recipe 默认里打开（可先只开 base，NG4 仅在 T>24 帧可用时再开；FUSE_RED 单独门禁）。
   在此之前任何默认改动都不应引用 `hc_fused_pair_wide`。

## 7. 风险与注意事项

- **env 启动期语义**：plan 只在启动时读一次 `NINFER_HC_BF16TC`；运行中动态开关不在支持范围（见 §1.5）。脚本每次启动
  子进程前设置 env。
- **PPL 是否真的不经 wide**：PPL 的 prefill 以 512/4096 列窗口 + 单列 decode 运行；若实现改成分块且尾块落在 9..32，
  wide 会合法触发并带来微小 PPL 差，此时把 #7 的“逐位相同”改为记录差异并查 `[stage] workspace`/日志确认尾块宽度。
- **wide-active 数值**：down/up 的私有累加序可造成 BF16 翻转；在阈值确定前不要把 W 的结果当作 golden。
- **FUSE_RED 计数器**：per-stream 惰性分配（仅 eager 调用时）；捕获中首次调用且无计数器→自动走独立 reduce（正确但非融合
  reduce；预热后再捕获才会捕获融合 arm）；中途失败的 launch 可能留下非零计数器，属进程级故障（重开进程）。
- **NG4**：T=25..32 需要 NG4；T=32 只开 base 时 wide 不触发（回退 unfused），这是 #4 的硬检查之一。NG4 dynamic smem
  属性首调用在调用线程设置（非捕获安全关键；属性设置失败则 whole wide 返回 false 并回退）。
- **模型可达宽度**：C1 的 MTP k7 只到 T=8（不是 wide）；wide 的 T=9..16 在 C1 需要 DFlash2 draft≥8（或 Tree-16 16 节点，
  task-19）；T=17..32 需要批 verify（B×verify）或 DFlash2 draft 8..15 × 批；29/31 不可达（op 测试覆盖）。脚本的
  `verify_width = batch*(draft+1)` 已按此记录，不把 C1 MTP k7 误记成 wide。
- **并发/共享工作树**：`hc.cpp`、`control.cpp`、`model_instance.cpp`、`startup.cpp` 邻域有并行任务在改；本文件的
  startup 改动是唯一本任务写入 track 的文件。若 lead 合并/重放补丁时 `startup.cpp` 的 `hc_mix_scratch` 已被他人改过，
  保留两边的字节取 max 逻辑即可。
- **脚本未在 GPU 上跑过**：serve 套件的参数默认（`--kv-dtype rk4v4` 对 q4native、`bf16` 对 flashnext v7，按既有
  `loop_e2e.py` 与长上下文文档）可能需要 `--serve-arg` 覆盖；`--needle-tokens`/`--chars-per-token` 以 usage.prompt_tokens
  校准（最多两轮，目标=context−max_tokens−512）；如某产物/后端不支持 DFlash2 pack，相关 arm 记为 SKIP，门禁清单中保留
  缺口不冒充通过。

## 8. 复现与本轮命令记录

```text
# host
cl ... /c src\models\common\text_arch\program\planning\startup.cpp      -> exit 0 (D9025 only)
cl ... /c tests\ops\gated_residual\test_fused_wide_plan.cpp             -> exit 0
g++ ... test_fused_wide_plan.cpp mix\plan.cpp mix\operands.cpp core\{layout,tensor,dtype,memory}.cpp wrapper.cpp -> exit 0
.\test_fused_wide_plan.exe                                             -> "fused wide plan: ok", exit 0
python -m py_compile tools\gates\hc_wide_three_tier_gates.py           -> exit 0
python tools\gates\hc_wide_three_tier_gates.py --help                  -> exit 0

# GPU (lead; wrap with bench_mutex)
python tools\gates\hc_wide_three_tier_gates.py cli   --out .temp\hc-wide-gates
python tools\gates\hc_wide_three_tier_gates.py alloc --out .temp\hc-wide-gates
python tools\gates\hc_wide_three_tier_gates.py serve --out .temp\hc-wide-gates --contexts 32768,131072,262144 --concurrency 1,4,8 --serve-spec mtp --serve-draft 7 --serve-kv-dtype rk4v4
python tools\gates\hc_wide_three_tier_gates.py serve --out .temp\hc-wide-gates --only-artifacts flashnext --concurrency 1 --serve-spec dflash2 --serve-draft 15 --serve-kv-dtype bf16
```

---

## task-49 addendum (2026-12-31)

- **KV dtype**：cli/PPL/alloc 套件默认仍为 fp8；当某个 artifact/arm 的 attention 几何拒绝该 profile
  （flashnext 24q/2kv D256 报 `causal_softmax_attention workspace: ... served by BF16, rk8v4/rk4v4`）时，
  自动用 `--cli-kv-fallback`（默认 rk4v4）重试一次，替换写入 arm 记录（`kv_dtype` / `kv_fallback`）；
  重试仍失败判硬失败，不掩盖回归。`--artifact-kv flashnext=rk4v4` 可直接指定（serve 同样套用）。
- **host pinned allowance**：空闲物理 RAM 41 GB < 整块 pin 请求 ≈29.7 GB 属环境限制，不是 wide 回归。
  serve 启动/请求因 pinned allowance 特征失败时记 SKIP，保留 `report.host_telemetry`（前后物理可用 RAM、
  磁盘余量）与完整日志；运行措施见
  [hc-wide-task49-crash-fused2560-gate-followup-2026-12-31.md](<hc-wide-task49-crash-fused2560-gate-followup-2026-12-31.md>) §5。
- **wide_fuse_red 0xC0000005 / `NINFER_HC_FUSED` 2560×320**：见该文件 §2–§3（启动崩溃的静态论证 +
  WER/cdb/压测捕获命令；`fused_gr` 2560 实例化与 rank 320 支持，2048 路径不变，nvcc 编译 exit 0）。
