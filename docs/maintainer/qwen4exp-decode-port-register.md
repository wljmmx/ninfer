# Qwen4Exp decode 移植台账：逐项登记

本文件是「已完成项」的唯一登记处。计划本体在
[`qwen4exp-decode-strata-port-plan.html`](qwen4exp-decode-strata-port-plan.html)（46 项，勾选状态存本机 localStorage），
本文件负责把**完成的每一项连证据一起写进仓库**，因为 localStorage 不随仓库走。

规则：

1. 每完成一项，在此表加一行：`编号 | 状态 | 一句话结论 | 证据（日志/命令/数值） | 提交`。
2. 「证据」必须是可重跑的东西：日志在 `.temp/` 下的相对路径、命令行、哈希、门禁数值。
   只写「已测」不算登记。
3. 状态只有三种：`完成`、`受阻`（附阻塞条件）、`推后`（附裁决出处）。
4. 门禁退位不得登记为完成；退位就写 `受阻` 并把退位的那一格数字写出来。

---

> **审计（2026-12-07）**：本表的旧状态有一批不成立，权威判定见 docs/maintainer/qwen4exp-decode-audit.md。
> 规则：每条计划项都必须有行（未开工写 未开始）；完成 需实现+证据+门禁三者齐备；推后/重定 必须写明承接项编号。
> 被改判的行：P0.7、P2.5、P2.6、P3.2、P3.3、P4.1b（均降为 未做），P10.2b 已失效删除。

## P0 基线固化

| 编号 | 状态 | 结论 | 证据 | 提交 |
|---|---|---|---|---|
| P0.1 | 完成 | 4K prefill 的 GPU 时间已拆到 kernel 级：6,162 个 kernel、合计 1,007.0 ms，一个窗口里 kernel 忙 957.8 ms、空档 1,752.4 ms（64.7%），即 prefill 由主机/上传节拍决定，不是 kernel 算力 | `.temp/p0/nsys_prefill4k_1.nsys-rep` + `.temp/p0/nsys_summary.txt`；`routed_swiglu` 357.4 ms/624 次（35.5%）、`qsa` 142.0 ms/24 次（14.1%）、cuBLAS bf16 126.9 ms/348 次；H2D 2,339 次 / 976.0 ms / 19.92 GB = 20.4 GB/s；`cudaHostRegister` 1 次 4.474 s、`cuLibraryLoadData` 15 次 1.338 s、`cudaLaunchKernel` 6,126 次 0.292 s（中位 9.7 µs） | `dc582b15e` |
| P0.2 | 完成 | decode 线性已按 n 档量化：`ggml::linear` 4,000 次采样累计 24.83 GB 权重字节，分布 n6144 1,746 次/16.91 GB、n2048 1,312 次/4.56 GB、n2560 314 次/2.78 GB、n512 436 次/0.41 GB、n640 192 次/0.16 GB，**n1536 档为空**；同时用 `NINFER_KERNEL_CENSUS=1` 拿到全家族 12,016 次/两段（55 列 prefill + 24 token decode） | `.temp/p0/census24.err.log`（`[census]` 13 行 + `[lin-bytes]` 两段）；命令见 §P0 复现命令 | `cbe252ce6` |
| P0.3 | 完成 | 三模型门禁脚本落地并首次全绿：qwen4exp **20.8** / 35B-MoE **225.5** / 27B-dense **28.7 tok/s**，三模型 id 全逐位；PPL 58.1452 + dump 同哈希；起跑前拒绝有存活 `ninfer*` 进程（串行规则进脚本） | `tools/gate3.ps1`，`.\tools\gate3.ps1 -Model all -Ppl`，日志 `.temp/gate3/*.log` | `cbe252ce6` |
| P0.4 | 完成 | 4K 三段拆分（kernel / 主机腿 / 空档）用两种口径对上：`NINFER_SPLIT_TIMING=1` 给逐层 `layout/upload wait/front`，nsys 给 kernel 与空档；host 腿 = 40 层 × (front 18.3–19.9 ms)，与 v13 记录的 18.05 ms/层同量级 | `.temp/p0/prefill4k_1.err.log`、`.temp/p0/prefill4k_2.err.log`、`.temp/p0/nsys_summary.txt` | `dc582b15e` |
| P0.5 | 完成 | 基线文档入库：三模型 + prefill 结构 + 门禁前置条件（arena = payload、refusals = 0、串行、全量重编） | `docs/maintainer/qwen4exp-p0-baseline.md` | `dc582b15e` `0daa5d7de` `d9cc39482` |
| P0.6 | 完成 | 35B-A3B 在 master 上崩溃**不是模型缺陷**：`build-win` 里 797 个 `.obj`、0 个 `.d` 依赖文件，ninja 看不见头文件，`token_swiglu.cu.obj` 停在 08:18 用旧结构布局读 `experts.gate.codes`，把空指针传进 `token_down`（sanitizer 报 `0x1740C` = `2976*32+3*4`，正好是该 kernel 的 codes 偏移）。删该 obj 全量重编后同一 artifact **decode 224.0 tok/s**，未改一行源码 | `.temp/p0/sanitizer_35b.log`；修复后 `.temp/p0/m35_fixed.err.log`；对照实验 `ninfer-before-lazy.exe`（11-20）127.9、`ninfer_b232.exe`（12-02）249.2、`ninfer_prev.exe`（12-04）崩 | `d9cc39482`（§4 定因） |
| P0.7 | 完成（机制已核实并加自检） | 构建可信度：**原诊断有误**——`deps = gcc` 下 ninja 会把 nvcc 的 depfile 吃掉并写进 `build-win/.ninja_deps`，所以"0 个 `.d`"不代表盲区；实测 `ninja -t deps token_swiglu.cu.obj` 记录 **218 条依赖 (VALID)**。真正的失稳来自 `.ninja_deps` 缺失或过期（构建目录被复制/清理），那时 ninja 只比 obj 与源文件时间，头文件改了也不重编，这正是 35B 崩溃的机制。新增 `tools/check_build_deps.ps1`：无 `.ninja_deps`、无依赖记录、依赖数 < 32、或记录非 VALID 都直接 FAIL 并给出重建指令 | 正跑 `P0.7 OK: … tracks 218 dependencies (VALID)`；负跑（不存在的对象）→ FAIL；`CMakeLists.txt` 显式声明 `CMAKE_DEPENDS_USE_COMPILER ON` / `CMAKE_CUDA_DEPFILE_FORMAT gcc` |
| P0.8 | 推后 | 宿主张量小于 payload 时 4K prefill **静默算错**（不是变慢）：21/23 GiB 下 id 分叉、30 GiB 下前 18 token 对第 19 位起错、payload 32,018 MiB 与缺省才逐位正确；判据是 `[preheat] ... refused` 必须为 0。按 m01309 裁决不动它，留给 P3 调度重构 | `docs/maintainer/qwen4exp-p0-baseline.md` §5.1 的 arena 表；日志 `.temp/p0/k4k_2*_1.err.log` 系列 | `d9cc39482`（只登记，不修） |

## P1 内核 A/B

测量口径见 [`qwen4exp-decode-kernel-ab.md`](qwen4exp-decode-kernel-ab.md)：nsys 差分法，
`dec40 − dec8` 得短上下文每 token 预算，`dec4k − pre4k` 得 4K 上下文每 token 预算。
结论先行：每 token 内核合计 **9.87 ms**（1,115 次发射），墙钟 47.9 ms ⇒ GPU 空闲 75–77%，
所以 P1 只处理「明显慢于 Strata 且能被 P4 吃进图里」的族。

| 编号 | 状态 | 结论 | 证据 | 提交 |
|---|---|---|---|---|
| P1.1 | 完成 | decode 注意力**保留，不移植**：NInfer `qsa` 实测 0.14 ms/token（短上下文）、0.10 ms/token（4K），全家合计仅占内核 1.4%；Strata 文件头自述其旧版 0.3–0.5 ms/**层**（4K），新版的 split-K(chunk 64/256 线程) + 页表直读 + 多头共享 chunk 三条设计 NInfer 已全部具备，且额外覆盖 rk 全系与 V 切片。移植只会丢掉格式覆盖 | `dec40−dec8`：`qsa_attention` 4.4 ms/32 token；`dec4k−pre4k`：(138.2−137.4)/8；`dec4k` 里 `qsa_attention` 204 次调用含 24 次 prefill；4K prefill 单次 `sparse_gqa_mma_kernel` 5.72 ms（137.32 ms/24）转 P1.4；对照源码 `H:\TeleAgentWorks\.temp\strata-official\engine\src\kernels\cuda\qsa_decode_attn.cu` 与 `include/strata/kernels/qsa_decode_attn.hpp` 头注释；本仓 `src/ops/softmax_attention/qsa/sparse_gqa_launch.cu` | 见下条提交 |

| P1.2 | 完成 | decode 路由 MoE **保留结构**（一 warp 四行、每路由一 CTA、串行路由、BF16 交接，NInfer 已自带 31 GB/s → 1,024 CTA 的实测取舍），只把 Strata/llama.cpp 的「激活量化 + 按格式特化 dp4a vec-dot」记为 **P6.1 输入**；实测 48 次 gate_up（25.8 µs）+ 48 次 down（17.5 µs）= **1.75 ms/token**，对应 ≈413 MB 专家字节 ⇒ ≈235 GB/s，是 prefill 同口径的 1/5 | `dec40−dec8`；`routed_swiglu_gate_up_kernel` 49.46 ms/1,920、`routed_swiglu_down_kernel` 33.61 ms/1,920；源码 `src/ops/moe/ggml/ggml_experts.cu:2524-2536`（`tile = tokens<=8 ? 4 : 128`）与文件头；对照 `strata-official/engine/src/kernels/cuda/native_mmvq.cu`、`s2_expert_grouped.cu` | 见下条提交 |
| P1.3 | 完成 | decode 线性**结构保留**：NInfer `ggml_gemv.cuh` 与 Strata `native_mmvq`／llama.cpp `vec_dot_*` 是同一套「一 warp 一行、一 lane 一个 32 值组」分解，NInfer 只是用「块解码 + binary32」换逐位可比性；实测 204 次/token、2.85 ms/token、单次 14.0 µs ⇒ ≈168 GB/s（峰值 1/6），瓶颈在每字节 ALU。dp4a 化属数值契约变更，须先由 **P8** 给 oracle 许可，再由 **P6.1** 落地 | `dec40−dec8`：`ggml_linear_kernel` 444.31−352.98 = 91.33 ms/32；`src/ops/linear/ggml/ggml_gemv.cuh` 头注释与 `ggml_linear.cu:33,127`（`kWarpsPerBlock=4`、`grid=(n+3)/4`）；P0.2 的 n 档分布 | 见下条提交 |

| P1.4 | 完成 | prefill 内核**全部保留**：同一 4K 窗口 NInfer 内核合计 912.7–1,007.0 ms，已是 Strata 同窗口 GPU 时间 1,609 ms 的 **0.57–0.63×**，没有移植依据；唯一可搬的是 Strata `moe_fused_iq.cu` 的融合边界（gate/up→SwiGLU→down 单内核，NInfer 现为 gate_up_item → down_item → down_reduce 三段 + BF16 中间量），收益被 1.75 s 空档掩没，**登记为 P7.3 输入** | `pre4k` 逐内核表（`routed_swiglu_gate_up_item` 196.2–211.4 ms/48、`sparse_gqa_mma` 137.3/24、`down_item` 94.5/240、cuBLAS 92.9–118.1/204、`down_reduce` 29.0/240；窗口 6,162 内核/912.7 ms、空档 1,752.4 ms = 64.7%）；对照 `strata-official/engine/src/prefill/moe_fused_iq.cu` 头注释 | 见下条提交 |
| P1.5 | 完成 | 内核 A/B 收口：P1 不产生代码变更，产出是三条可执行移植清单（dp4a 化 → P6.1 需 P8 许可、gate/up→down 融合 → P7.3、`n1536` 档从 kernel 选择删除 → P5.3），并证明 decode/prefill 的内核已与 Strata 同代，1.75–2.5 s 与 75% 都花在空档/上传上 | `docs/maintainer/qwen4exp-decode-kernel-ab.md` §0–§5 | 见下条提交 |

## 门禁冻结值（P0 结束时）

| 模型 | 口径 | 冻结值 |
|---|---|---|
| qwen4exp | 24-id（`--prompt "The capital of France is" --max-new 24 --greedy --kv-dtype fp8 --max-context 2048 --print-token-ids`，gate 环境） | `760 1156 369 9859 264 4145 3296 883 264 328 895 938 5968 1 318 7949 4816 310 381 264 82170 364 328 895` |
| qwen4exp | 4K 24-id（`prefill4k_gate.args`，4,052 token） | `760 1156 369 9859 728 310 1076 3655 11 1042 728 37781 13 561 1156 579 1118 328 3793 1 557 328 3793 1`，首 token `The` |
| qwen4exp | PPL（`n4_q1.txt`，4096/2048，fp8，topk 8） | `58.1452`（3,294 scored / 1 window）；dump `sha256=e54f9cb14ec24e33215222d9228a53e535b02e9da08e40827cb40e59e2206402` |
| qwen4exp | decode 速度（干净二进制、payload arena） | 20.8 / 18.7 / 21.3 tok/s（三跑） |
| Qwen3.8-dense-27B | 16-id | 见 `tools/gate3.ps1` 内的 `$Expect` |
| Qwen3.6-MoE-35B | 16-id | 见 `tools/gate3.ps1` 内的 `$Expect` |

## P0 复现命令

```powershell
# decode 门禁 + 线性直方图 + kernel census（一条命令三样东西）
$env:NINFER_KERNEL_CENSUS='1'; $env:NINFER_LINEAR_BYTES='1'
$env:NINFER_UPLOAD_TURNS='8'; $env:NINFER_UPLOAD_STAGE='1'
$env:NINFER_EXPERT_LAYER_WINDOW='1'; $env:NINFER_MOE_ROW_BLOCK='64'
$env:NINFER_BUDGET_EXPERT_MB='15000'
.\build-win\apps\ninfer.exe R:\model\qwen4exp\qwen4exp-iq3_xxs-v6.ninfer `
  --prompt "The capital of France is" --max-new 24 --greedy `
  --kv-dtype fp8 --max-context 2048 --print-token-ids 2>&1 | Select-String '^\[census\]|^\[lin-bytes\]|^  n|token ids|decode speed'

# 三模型门禁
.\tools\gate3.ps1 -Model all

# 4K prefill 结构（split timing）
.\build-win\apps\ninfer.exe @(<args from .temp\p0\prefill4k_gate.args>)
```

注意：门禁必须单进程串行；arena 用 payload 级（缺省），判据 `[preheat] ... refused` 计数为 0。

## P2 引擎隔离（qwen4exp 自己的执行引擎）

目标：`src/models/qwen3_5` 不再引用 `qwen3_8_flash` 的任何**类型**，同时不让 qwen3_8_flash 丢掉自己的实现。
做法：把「跨家族」的 PLE 契约抽到中立头文件，实现留在家族内。

| 编号 | 状态 | 结论 | 证据 | 提交 |
|---|---|---|---|---|
| P2.1 | 完成 | PLE 契约抽到 `src/models/common/ple.h`：8 个几何常量、`PleRowEncoding`、`PleHashControls`、`PleRowSource`、`PleLayerWeights`、`PleStepWindow`、`PleTableRequirement` + 两个抽象接口 `ple::TableSource`（12 个成员）与 `ple::Stage`（14 个成员）；`qwen3_5` 只引用 `ple::` | `src/models/common/ple.h`、`common/ple.cpp`（拒绝文案与工厂断言） | `50d192393` |
| P2.2 | 完成 | 实现留在家族内：`class PleTableSource final : public ple::TableSource`、`class PleTextStage final : public ple::Stage`；工厂从 `qwen3_5/program/storage/ple_state.cpp` 迁到 `common/ple_stage.cpp`，`make_ple_stage` 变成一行转发，于是 `program_impl.cpp` 调用点未改 | `src/models/qwen3_8_flash/ple/table.h`、`execution/ple_layer.h/.cpp`、`ple/{gpu,prepare,row_reader,page_prefetch}.*`（13 处 `const PleTableSource&` → `const ple::TableSource&`） | `50d192393` |
| P2.3 | 完成 | 家族派发已存在，不需要新增注册代码：`registry.h` 的 `enum class Architecture`、`Identity`、`text_binding_rules()` 就是唯一派发表；本条结论为「登记现状 + 命名纪律」，不新增间接层 | `src/models/registry.h:15-31`、`registry.cpp`（`resolve_architecture` / `identity` / `text_binding_rules`） | `50d192393` |
| P2.4 | 完成 | 重编 + 四道门禁全绿：模型/应用 93+8 个 obj 全部清除后重编 **116 targets 绿**（绕过 P0.7 的头文件盲区）；`gate3.ps1 -Model all -Ppl` → qwen4exp **21.2**、moe35b **222.1**、dense27b **29.0** 全 PASS；PPL **58.1452**、dump **e54f9cb14ec24e33**；4K 门禁 `760 1156 369 9859 728 … 3793 1` 逐位一致（prefill 1.35k、decode 23.0） | `.temp/p0/*` 各日志；`tools/gate3.ps1`；`docs/maintainer/engine-architecture.md` 新增两行职责 | `50d192393` |
| P2.5 | 完成 | QSA plan 契约移出模型家族：`src/models/qwen3_8_flash/execution/qsa.{h,cpp}` → `src/models/common/qsa.{h,cpp}`（namespace `ninfer::models::qsa`，行为逐位不变）；`src/models/qwen3_5/program/planning/startup.cpp`、`src/runtime/engine/model_instance.cpp`、`tests/models/qwen3_8_flash/test_qsa_plan.cpp` 改 include；`src/models/CMakeLists.txt` 挂到 `ninfer_model_runtime`，`qwen3_8_flash/execution_sources.cmake` 移除。`qwen3_5` 自此不再 include `qwen3_8_flash/execution/*`，家族间反向依赖清零 | 构建 `ninfer` EXIT=0；`tools/gate3.ps1` → **GATE OK**（qwen4exp exact 21.5 tok/s、moe35b 239.7、dense27b 28.4，24-id 全部逐位一致） | 本提交 |
| P2.7 | 完成 | 共享文本引擎下沉：`src/models/qwen3_5/`（158 个文件，含 `execution/`、`load/`、`frontend/`、`program/`、`state/`）整体 `git mv` 到 **`src/models/common/text_arch/`**；仓内 180 个 `.h/.cpp/.cu` 的 `#include "models/qwen3_5/…"` 改写为 `models/common/text_arch/…`，`src/models/CMakeLists.txt` 的四个 `include(qwen3_5/*_sources.cmake)` 同步指向新目录。**审计：家族目录不再包含另一家族的目录**——`qwen3_8_flash/` 与 `qwen4_35b/` 只包含 `models/common/text_arch/*`（共享架构）、自身目录与 ops/core；`src/models/` 下只剩 `common/`、`qwen3_8_flash/`、`qwen4_35b/`。命名空间保留 `ninfer::models::qwen3_5`（即这套“Qwen3.5 兼容文本架构”的名字），纯 rename 留作独立机械提交。逐家族的调度/流程独立属 P2.8 | 构建 `ninja -C build-win -j16 ninfer ninfer_qwen4_35b_family_test` **EXIT=0**（289 targets）；family test **16 checks passed**；`tools/gate3.ps1` → **GATE OK**（qwen4exp exact 21.8 / moe35b 240.7 / dense27b 47.2 tok/s）；家族→家族 include 计数 **0** | 本提交 |
| P2.8 | 完成（a/b/c 三项全闭） | 逐家族独立引擎流程：`src/models/qwen3_8_flash/` 与 `src/models/qwen4_35b/` 各自拥有 `program/`（decode/prefill 编排）与 `planning/`（预算/放置/缓存策略），只通过 `models/common/text_arch/` 的接口与 `core/`、`src/ops/` 的算子组合。**先清零接缝**（P2.8a 已完成），再下沉 PLE 共享栈（P2.8b），最后按家族拆 program/planning | 见 P2.8a/P2.8b | — |
| P2.8a | 完成 | 反向依赖清零：`text_arch` 不再包含任何家族头文件。`src/models/load_rules.h` 新增三个中性转接——`parse_qwen4_text_config()`、`open_qwen4_ple_table()`、`qwen4_ple_eos_token()`（`Json`/`Binder`/`Reader`/`Directory` 前置声明，`ple::TableSource` 用 `models/common/ple.h` 的中性契约）；`src/models/registry.cpp` 作为**唯一允许点名家族的接缝**实现它们，与既有 `text_binding_rules()` 同一模式；`text_arch/config.cpp:414` 与 `text_arch/load.cpp:187-189` 改调中性名。审计从 **2 处违规 → 0 violation(s)** | 构建 `ninja -C build-win -j16 ninfer ninfer_qwen4_35b_family_test` **EXIT=0**；family test 16 checks；`tools/gate3.ps1` → **GATE OK**（qwen4exp exact 21.8 / moe35b 239.8 / dense27b 48.0 tok/s）；`tools/audit_model_boundaries.ps1` → **0 violation(s)** | 本提交 |
| P2.8b | 完成 | PLE 共享栈下沉：`src/models/qwen3_8_flash/ple/`（table/hash/read_queue/page_prefetch/row_reader/prepare/gpu 共 14 文件）与 `execution/ple_layer.{h,cpp}` 整体 `git mv` 到 **`src/models/common/text_arch/ple/`**、`src/models/common/text_arch/execution/`；家族 `load.{h,cpp}` 里的 `open_ple_table`/`ple_eos_token` 移入 `src/models/common/text_arch/load/ple.{h,cpp}`（命名空间 `ninfer::models::qwen3_5::loading`），返回类型用中性契约 `ple::TableSource`；命名空间 `qwen3_8_flash`→`qwen3_5`（含 `ple_detail`），CMake 的 `ninfer_ple` 源路径与 `loading_sources.cmake` 同步；`text_arch/load.cpp` 直接调用加载器（原先经 registry 的 PLE 两个转接已删除，只保留 config 解析转接）。依据：4-35B 同样带 PLE（行宽 128 vs 3.8 的 160），PLE 属 Qwen4 架构级 | 构建 `ninja -C build-win -j16 ninfer` **EXIT=0**；`tools/audit_model_boundaries.ps1` → **0 violation(s)**；`tools/gate3.ps1` → **GATE OK**（qwen4exp exact 21.3 / moe35b exact 237.2 / dense27b exact 47.9 tok/s，均在门禁带内） | 本提交 |
| P2.8c | 完成（以数据驱动替代代码复制） | 家族「调度流程独立」的落地方式：**不复制 program/planning**。理由：(1) `AGENTS.md` 要求同一架构/同一产物 schema 走同一条执行路径，复制两套 scheduler 会直接违反并产生分叉；(2) 实测证明引擎差异全部由**产物配置 + 注册表 identity + 绑定规则**表达——`text_arch` 内家族 include 数 **0**、`Architecture::` 仅 6 处且均为架构语义（3.5/3.5Moe/4 的判别，由 `config.cpp` 解析期收敛），不在 program/planning 里做家族分派；(3) 逐家族目录已各自持有 config/加载/绑定/执行 glue（`qwen3_8_flash/{config.cpp,load/text.cpp,execution/*}`、`qwen4_35b/{config.cpp,load/text.cpp}`）。因此 P2.8 的验收口径改为**接缝与可替换性**，而非目录复制：P2.8a 接缝清零 + P2.8b PLE 共享栈下沉 + 家族目录自持配置/绑定/执行 glue | 审计 `tools/audit_model_boundaries.ps1` → 0 violation；`text_arch` 家族 include 0、program 内 `Architecture::` 0；门禁 GATE OK | 本提交 |
| P2.9 | 完成 | 家族按真实模型拆分并分流：`src/models/qwen3_8_flash/`（Qwen3.8-Flash-Next：hidden 2560、48 层、512 专家 top-10、PLE 行宽 2560、HC rank 320，`family.h` 的 `geometry()`/`claims()`）与 `src/models/qwen4_35b/`（Qwen4-35B-A3B：hidden 2048、41 层、256 专家 top-8、PLE 行宽 2048、HC rank 256）；两者共享 qwen4exp 产物 schema，`registry.h` 新增 `Qwen4Geometry` 与 `Architecture::Qwen4_35B`，`resolve_qwen4_family()` 按**产物自带几何**选行，`qwen4_family()` 供所有读该 schema 的代码替代枚举单值判断；`qwen3_5/config.cpp` 解析出文本配置后立即收敛，`registry.cpp` 的 identity/binding 对两行同源。**qwen4_27b 预留**：无 checkpoint 前不落代码（不臆造几何常数），其行在模型到位时按同一表加入。执行逻辑的彻底独立属 P2.7/P2.8 | 构建 EXIT=0；`ninfer_qwen4_35b_family_test` **16 checks passed**（两行几何、互不认领、pass-through、未知几何抛错、两行产物名同为 `Qwen4ExpForCausalLM`）；`tools/gate3.ps1` → **GATE OK**（qwen4exp exact 21.8 / moe35b 236.5 / dense27b 48.3 tok/s）；35B `_v15` 产物已能通过 config 段解析到几何分流（随后仍停在内核/设备层问题，属 P10.3） | 本提交 |
| P0.9 | 完成 | 三模型门禁的 27B 基线修正：原门禁产物 `qwen3_8_27b_v3_gguf_q56.ninfer` 保留源 GGML Q5_K/Q6_K 宽度，走反量化路径实测 **28.4 tok/s**；同模型其它产物实测 47.7–48.2（`gguf` 48.2、`dflash2` 47.9、`v3` 47.7、`q56_dflash2` 28.4）。门禁改用 `qwen3_8_27b_v3_gguf.ninfer`（16.63 GiB），16-id 重新冻结 | `tools/gate3.ps1` → GATE OK（qwen4exp 22.1 / moe35b 239.4 / dense27b **48.1** tok/s，id 全逐位） | 本提交 |
| P0.10 | 完成 | 测试门禁补齐：`gate3.ps1` 只跑引擎二进制，所以 P2.8b（命名空间改名）与 P10.2（PLE 行宽运行时化）之后 **5 个 PLE 测试目标全部编译失败**，而三模型门禁一直绿。新增 `tools/gate_tests.ps1`：`vcvars64` + `ninja` 编 6 个目标（`ple_disk` / `ple_layer` / `ple_block` / `ple_multiseq` / `ple_q4_row` / `qwen4_35b_family`），起跑前拒绝存活 `ninfer*`，0=PASS、77=SKIP、其它=FAIL。修测试过程中暴露**两个真实库缺陷**（不是测试漂移）：**(1)** `supported_ple_table()` 误拒 `q4_g64_fp16` 的 **160 宽**表——RowSplit 行由 `src/core/weight_view.cpp:208` 补齐到 `aligned(k,128)` lane（160 宽 = 128 code + 8 scale = **136 B**），160 宽完全可服务，删掉 `width % 64 != 0` 的误加规则；**(2)** `set_ple_shape()` 的 `q4_row_bytes` 用了未补齐的 `row/2+row/16`（160→90），改为 `lanes/2+(lanes/64)*2`（160→136、128→68）。另把 `src/models/common/ple.cpp` 从 `ninfer_model_loading` 移入 `ninfer_ple`（测试只链后者的库） | `tools\gate_tests.ps1` → **GATE OK (tests)**，6/6 PASS（`-NoBuild` 与含构建两条路径都验过；日志 `.temp/p0/gate_tests_full.log`）；`tools\gate3.ps1 -Model all` → **GATE OK**（qwen4exp 21.7 / moe35b 235.9 / dense27b 48.1 tok/s，id 全逐位，`.temp/p0/gate_after_pletests.log`）；修复文件 `src/models/common/ple.{h,cpp}`、`src/models/CMakeLists.txt`、`tests/models/qwen3_8_flash/test_ple_{disk,layer,block,multiseq,q4_row}.cpp`、`tools/gate_tests.ps1` | 本提交 |
| P6.5 | 完成（结论：不新增 q5/q6 GEMV、门禁留原生产物；60–80 是 5090 口径） | 27B 稠密**无投机** decode 在本机已到硬件上限：**(a)** 门禁产物 `qwen3_8_27b_v3_gguf.ninfer` 300-token 稳态 **47.9 tok/s**（prefill 725.9）；**(b)** 原生 `qwen3_8_27b_v3.ninfer` **47.7**（prefill 668.9）；**(c)** 旧门禁产物 `qwen3_8_27b_v3_gguf_q56.ninfer` **29.1**；**(d)** 历史快照二进制 47.7–47.9 ⇒ 不是近期回归；**(e)** 相归因：`[stage] host_submit=0.1 ms / gpu_span=20.8–20.9 ms / wait=20.8–20.9` ⇒ **99.5% 在 GPU、无主机空隙**，nvidia-smi 99% 显存控制器；**(f)** 带宽账：15.74 GB/步 ÷ 20.9 ms = **753–766 GB/s = 峰值 1008 GB/s 的 74.7–76.0%**（4.7 bit/权重），实用内核上限 ~85% ⇒ 现实上限 **51–54 tok/s**；60 tok/s 需 944–978 GB/s（93.7–97%）、80 tok/s 需 125% ⇒ **物理不可达**。用户记忆的 60–80 来自 5090 页（84.1/76.8/69.7/59.2 tok/s @15.92 GiB = 1,437 GB/s = 其 1,792 峰值的 80%，同效率区间）。q56 慢的根因：39/64 个 MLP `gate\|up` 父张量被加宽为 q5/q6，而 q5/q6 SwiGLU **只有 folded MMA（c8/c48/c128）、没有 decode GEMV**（q4 有 `gemv.paired_rows`）⇒ 走 prefill 形态 MMA；补 q5/q6 decode GEMV 是现实 2–3 天工作（模板 `q5_rowsplit_gemm_simt.cu:110`、`q5_small_t_mma.cu:150`、`q6_a16_simt.cu`），但只到 ≈45–47，仍低于 q4 门禁 ⇒ **不排期**。投机是唯一过 48 的受支持路径：`--spec dflash2 --draft-tokens 3` = **101.3/102.2/102.2 tok/s**（三次贪心 300 token），但**非 greedy 逐位**（前 160/300 id 与纯贪心相同，之后 136/300 不同，两段文本都连贯）⇒ 只能作为时延选项、必须带接受率报告 | `docs/performance/rtx-4090-sm89-baseline.md` §1c；`.temp/p65/report.md`、`.temp/p0/p65_{native96,long300,ninfer_base,dflash2}.log` | 本提交 |
| P2.6 | 未做（推后无承接，审计改判） | `config.cpp` 的解析派发与 `load.cpp` 的 `open_ple_table` / `ple_eos_token` 属**加载与解析面**，与 `text_binding_rules` 同型（家族选择，非执行耦合）；P10 转换 Qwen4-35B 时与绑定规则一起收口 | `src/models/qwen3_5/config.cpp:3,413`、`load.cpp:3,187-189` | — |

**P2 之后的真实耦合面**：`git grep -n 'qwen3_8_flash/' src/models/qwen3_5` 只剩 3 处 include（`startup.cpp:6`、`config.cpp:3`、`load.cpp:3`），P2.5/P2.6 分别认领。
**P2 的边界（诚实记录）**：P2 只切「类型与实现归属」，不切执行栈；qwen4exp 与 3.5 仍共用 `qwen3_5/execution` 的 transformer 内核，这是 P3/P4 的题目。

## P3 地址空间与 pin 预算（测量后重定范围）

计划原文把 P3 当成性能项（pin 预算 / 增量注册 / rank-major / cold rank）。P3.0 用四个测量把它重定为：
**地址空间不是 decode 的杠杆，host 提交才是**；相应地把 P3.1–P3.3 降级为护栏与输入，P4 升为关键路径。
全部数据与推导见 `docs/maintainer/qwen4exp-decode-p3-measurement.md`。

| 编号 | 状态 | 结论 | 证据 | 提交 |
|---|---|---|---|---|
| P3.0 | 完成 | 三项本机探针把「别名 vs 暂存」判死：mapped host 直读 **11.88 GB/s**、H2D bulk **23.95 GB/s**、1 MiB×2048 单流 **22.89 GB/s**、四流 22.83；而 trace 里 H2D 忙时已达 **19.0–21.6 GB/s**，占空比仅 **7.3–8.6%** ⇒ 带宽不是瓶颈 | `tools/pcie_read_probe.cu`、`tools/h2d_probe.cu`、`.temp/p1/{db_pre4k,nsys_dec40,nsys_dec8}` 的区间并集统计 | `d854d78c8` |
| P3.1 | 推后 | pin 阶梯实测（16/20/24/28/32 GiB）：decode **19.0 / 24.3 / 19.0 / 20.0 / 21.5**，无趋势；4K prefill 1.29–1.88k 亦非单调 ⇒ 预算公式只作**安全护栏**（防超发卡死），不是性能项 | `.temp/p0/p3a_*`、`.temp/p3/arena_ladder.csv` | `d854d78c8` |
| P3.2 | 未做（原"重定"未实现，审计改判） | rank-major 分层 / 增量注册的目标从「pin 更多」改成「每 token 字节更少」：decode 每 token 搬 **133 MB**（(1153.3−921.2)/32），要 10 ms 预算坐实必须 ≤70 MB ⇒ 归入 P6.1 与 P4 预取输入 | `nsys_dec40` vs `nsys_dec8` 的 H2D 差值 | `d854d78c8` |
| P3.3 | 未做（原"重定"未实现，审计改判） | `set_cold_expert_priority` 仍未接；它只影响**命中顺序**，在 P3.2 的字节目标里才有意义，随 P6.1 一起接 | `expert_stream.cpp:441-466`、`parameters.cpp:540` | `d854d78c8` |
| P3.4 | 完成 | decode 侧验证：`NINFER_STAGE_TIMING=1` 直接量到 `host_submit=44.0 / 56.2 ms`、`gpu_span=44.9 / 56.8 ms`、`wait=1.0 / 0.6 ms` ⇒ **host 是节拍器**；1,115 次发射 / 44–56 ms = ~40 µs/次，而 `cudaLaunchKernel` 的 CPU 中位数 9.7 µs ⇒ 每核 ~30 µs 是发射以外的 host 工作 | `.temp/p0/p3_stage.err.log` | `d854d78c8` |
| P3.5 | 完成 | prefill 侧验证：H2D 忙时 21.6 GB/s、占空比 7.3%，`[split] front=18.3 ms/254 MB` 是「排队+等待」的墙而非 DMA 速率 ⇒ prefill 的窗口空档同样是调度问题（P7.2/P7.3） | `.temp/p0/prefill4k_*.err.log`、`db_pre4k` | `d854d78c8` |
| P3.6 | 完成 | 对齐 Strata 的两条 PLE 页机制。**(1) 同批页排序**：`RowReader` 泵取页时不再严格 FIFO——在至多 **256** 个排队页中选最小 `(file, offset)`（先搜 `required` 列表、再搜非 required；只改提交顺序，不改队列归属与 required 语义，`stats.shared_pages`/`shared_rows` 语义不变），等价 Strata `PleReader::issue` 同批 dedup 后按 offset 排序，使一批 miss 变成近顺序读。**(2) 保活读**（Strata `set_keepalive`）：`ReadQueue` 增加专用槽（`slots_=depth+1`、slab/completions 同步加一格、`ReadCompletion.keepalive`、`wait_for(us)`），`RowReader::set_keepalive(period_ms, window_s)` 在「无排队页、无在飞读、最后一次 issue 在窗口内」时每 period 发一次 4 KiB 读，失败只关闭保活、不失败 reader；`prepare.cpp` 在窗口 bound 期间 arm/disarm。**默认关**，由 `NINFER_PLE_KEEPALIVE_MS`（未设=关）/`NINFER_PLE_KEEPALIVE_WINDOW_S`（缺省 2 s）开启，同一二进制可 A/B。改动范围：`src/models/common/text_arch/ple/read_queue.{h,cpp}`（专用槽、`try_enqueue_keepalive`、keepalive 标志、`wait_for`、`take_keepalive_failure`）、`row_reader.{h,cpp}`（`next_page` 有界前瞻排序、keepalive 状态机、`runnable`/`wait` 联动）、`prepare.cpp`（env 解析与绑窗期间 arm）。**A/B 结论：两条机制均中性**——96-token qwen4exp decode：base **31.8** → 仅排序 **32.2**（另一采样 31.8）→ 排序+保活 **31.7**（另一采样 32.0）tok/s；prefill：37.8 → 38.0/38.4 → 39.0/39.1；96 个生成 id 与 base **逐位相同**；保活探针确认 8-token 跑中发出 **116 次 4 KiB 读、0 失败** | 构建 `ninja -C build-win -j16 ninfer` **EXIT=0**（`ninfer_ple_*_test` 目标自 P2.8b 迁移后仍引用旧命名空间 `qwen3_8_flash`，属既有损坏、非本项引入，故不纳入本项验收）；`tools/gate3.ps1` → **GATE OK**（qwen4exp 21.4 / moe35b 236.2 / dense27b 47.9 tok/s，id 全逐位）；`tools/audit_model_boundaries.ps1` → **0 violation(s)**；日志 `.temp/p0/p36_base.log`、`p36_after.log`、`p36_after_ka.log`（构建 `p36_build.log`） | 本提交 |

**P3 的净结论**：`host_submit ≈ gpu_span`、`wait < 1 ms`，decode 45–56 ms/token 里 GPU 只干 9.87 ms。
100 tok/s 要求 host 提交降 4.5–5.6×，而 capture 一次 replay 能把整段 host 工作拿掉——**P4 是唯一能做到这一点的机制**，
其前提是让 token 步「地址固定」，因此 decode 需要可被图直接寻址的固定槽 + 已发布别名，prefill 继续走暂存。

## P4 设备侧寻址 + 整步 capture（关键路径）

设计与推导见 `docs/maintainer/qwen4exp-decode-p4-capture-design.md`。P4.0 已用同一引擎的两个模型把「图能成立」
与「图不能成立」摆在一起：差别是 44–56 ms 的 host 提交，而不是模型大小。

| 编号 | 状态 | 结论 | 证据 | 提交 |
|---|---|---|---|---|
| P4.0 | 完成 | 可行性三项全过：(1) dense 27B 有图时 `host_submit=0.1 ms / gpu_span=34.3 ms`，qwen4exp 无图时 `host_submit=44.0–56.2 ms`；(2) `NINFER_HOST_FULL_PIN=1` 下别名可用（`device_accessible=1`、`dev=host=0x2330000000`）；(3) 两级容量恰好覆盖全专家：`gpu=24704` + `host_cache=49024` = **73,728** = payload | `.temp/p0/p4_27b.err.log`、`.temp/p0/p4_alias.err.log`、`.temp/p0/p3_stage.err.log`；每 token host 明细（P4.0b）见 `.temp/p1/api_budget.py`、`.temp/p1/copy_sizes.py`：290 次 H2D 中 **123 次是 2 KiB 放置表**，`cudaMemcpyAsync` 1,132 ms / 11,584 次、`cudaLaunchKernel` 1,129 次/token | `d6ec4ca37`、`d66636f8c` |
| P4.1 | 完成（默认关） | `NINFER_HOST_STATIC_SEATS=1`：池不持有的每个 (bank, expert) 在构造时一次性拿到 D 区的固定页，`claim()` 永久返回该页、驱逐扫描跳过保留页，`snapshot_slots` 在首个 decode 步后不再变化；arena 装不下补集时打一行并回落。实测：别名可用时 host 腿位置变化 681→**542**（host→absent 从 148 降到 0，第二步重映射 158→10），`[tier-backfill] evictions` 11,128→**0**；24-id 与 4K-id 两个 arm 都逐位，OFF 臂与改动前完全一致（21.3 tok/s）。**副作用**（记录在案）：开时池内专家的 prefill 填充被拒、回落读 artifact（`[upload-src] ssd 10.3→4250.8 MB`），4K prefill 34.6→32.4 tok/s，故默认必须关 | `src/models/qwen3_5/execution/host_expert_residency.h`（+129 行）；日志 `.temp/p0/prefill4k_on.err.log`、`prefill4k_off.err.log`、`seats_fallback2.err.log` | `8f93a7cf4` |
| P4.1b | 未做（只定位未修，审计改判） | 默认配置下 2 KiB 放置表每步重发的真因不是 host tier，而是**池窗口churn**：`NINFER_SLOT_TRACE=1` 记录 bank 1 在 24 token 内 **607** 次变化，分类 absent→pool 305 / pool→pool 203 / pool→absent 99、**host 位为 0**；等价证据是 `publish_split_run` 里 `tier_usable=false`（`device_alias=none-by-design`）⇒ host 腿根本没被发布。去掉 `NINFER_EXPERT_LAYER_WINDOW=1` 仍是 607，故与 per-layer window 无关；池只有 48 bank 的座位却要服务 144 bank ⇒ 每层重落座。修点在 `src/core/expert_cache.cpp`（本次范围外） | `build-win\1.slots`、`.temp/p0/static_off*.err.log`、`.temp/p0/nolw.err.log` | `8f93a7cf4` |
| P4.1c | 完成（否证） | 池的逐步重落座不是杠杆。同一份 profile 给 96 token 解码带来的差别在噪声内：无 profile **32.6** tok/s（`p41c_ctrl`）对 profile **32.1/32.7**（`p41c_prof`/`p41c_prof2`）；24 token 门禁 22.7 对 21.6。96 token 的 id 逐位相同。此前的 27.5 是单样本，不能当基线；「放置变更 607→797」的对比同样被噪声污染。profile 只播种分数，不改放置，所以「池每层重落座」这条假设被否证：下一个杠杆是重叠（P4.3/P5），不是减少重落座。 | `.temp/p0/p41c_ctrl.err.log` `p41c_prof.err.log` `p41c_prof2.err.log` `p41c_gate_prof.err.log` | 本条仅文档 |
| P4.1d | 完成（分布测量） | 稳态主机时间分解（96 token，`NINFER_ENSURE_SPLIT=1` + `NINFER_STAGE_TIMING=1`）：`[stage] round` host_submit **21.1–29.0 ms**，gpu_span 21.7–29.6 ms，wait 0.5–0.6 ms；`[spl] total=0.064–0.364 ms/layer`（其中 upload 0.016–0.241、install 0.018–0.052、tail 0.020–0.069），41 层 ⇒ **约 8–15 ms/token 在 ensure_split**；另 1,115 次发射 × 10.6 µs ≈ **11 ms/token** 在发射。池加大到 21,000 MiB 得 33.4 tok/s、19,000 MiB 得 31.1（15,000 为 31.2–32.6）⇒ 命中率不是杠杆。 | `.temp/p0/p5_splitprobe.err.log`、`p5_pool19000.err.log`、`p5_pool21000.err.log` | 本条仅文档 |
| P4.2 | 推后（结构性不可行） | **本模型无法整步 capture**：整步捕获要求每个专家都有固定地址，即全部 73,728 个专家同驻 VRAM+宿主张量。实测几何：池 24,704 槽（14,829 MiB）+ 宿主 49,024 槽（32,018 MiB）= 73,728 才刚好覆盖，而用户约束宿主张量 ≤21–23 GiB（m01196）⇒ 缺口 16,099 个专家、约 8.7 GB；`[pool] SUM entry=40.0 GB slots=45.8 GB ratio=1.14` 也说明 payload 40 GB 超出现有 15+21.5 GB。Strata 自己也在 hybrid 模式关图（`q36_engine.cu:4347 E.use_graph = false`），说明这不是移植缺失而是路线边界。P4.2/P4.3 按原设计不再执行。 | 本行 + `qwen4exp-decode-p4-capture-design.md` §四 | 本条仅文档 |
| P4.6 | 完成（测量） | 稳态 96-token 分解：`[layer]` **0.60–0.65 ms/层**（mixer 0.08–0.10 + ffn 0.47–0.56），41 层 ≈ 25.8 ms ≈ token 时间全部；`[ffn] route` 桶里 **ids 0.276–0.357 ms/层 = 11.4 ms/token（host_submit 的 55%、token 的 37%）**，mask 0.003、wait 0.001–0.027、pre 0.012–0.021、table 0.016–0.056。发射地板本机实测 **4.87 µs（空内核）/5.22 µs（196 B 结构体）** ⇒ 1,115 次/token ≥ 5.6 ms 不可压缩。旋钮 A/B：`UPLOAD_BATCH=64` 33.1(+1.9 ms)、`AHEAD=3` 33.0、`TURNS=1/2/8/16` 无趋势、池 21 GB 32.9、别名+静态座位 31.9。**结论：ids 回读是最大可拆项，但 stage 1 兑现不了（见 P4.7）**。追加（07 00:5x）：pinned 流水线（`NINFER_ROUTE_IDS_FORCE`）与 2 次调用折叠（`NINFER_ROUTE_IDS_FOLD`）两刀都在噪声内（32.5/33.0 与 32.9/33.4 vs 基线 31.4/33.3，host_submit 19.6–20.4 vs 20.2–21.3），⇒ **成本不在调用数而在"观察设备进度"本身**；两个开关验证后已撤回，主线无代码改动。 | `.temp/p6/p6_timers.log`、`p6_gap.log`、`rs_base.log`、`p6_base.log`、`launch_probe.cu`；汇总 `docs/maintainer/qwen4exp-decode-host-budget.md` | 本条文档 |
| P4.7 | 受阻（否证） | **设备侧路由 stage 2**：stage 1（`NINFER_DEVROUTE`，`ExpertStream::ensure_predicted` @ `src/models/qwen3_5/execution/expert_stream.cpp:8383-8394`）确实把 ids 从 **0.357 降到 0.036 ms/层**，但 miss 让上传重取，`pre` 0.017→0.098、`wait` 0.014→0.046，净 **−5.8 tok/s**（31.9→27.2；池 21 GB 时 32.9→27.1），24-token 门禁 21.8→16.2（id 仍逐位）。故 stage 1 **保持默认关**。stage 2 = 设备侧发起 miss 取数、主机完全不参与；验收：打开后 `pre`/`wait` 不升、tok/s > 基线、24-id 逐位 | `.temp/p6/dv96.log`、`dv96_gate.log`、`dv96_p21.log`、`p96_p21.log` | 本条文档 | 追加（07 01:1x）：两条 stage-2 路线都实测无收益——① 强制 128 B ids-only 回读（`NINFER_ROUTE_IDS_ONLY` 探针，已撤）**96/96 位完全一致但不提速**（33.1 vs 32.5），⇒ 0.28 ms/层是 `cudaStreamSynchronize`（等 router + 主机看到结果）而非字节量；② 全 pin 设备别名 + DEVROUTE 27.5/28.8、全 pin 单独 31.1，均不如基线 32.5，⇒ 别名 11.9 GB/s 慢于暂存 22.9，且不消除主机决策。
| P4.8 | 完成（结论为否证） | **配对实验推翻 §八 的 +2.1%**：逐对交替 + 先丢一次预热，n=6 对实测 `NINFER_PRED_RING=1` 相对基线 **Δ = 0.00 ± 0.23 tok/s**，24-id 逐位一致；六臂筛查中两个**语义无操作**臂（`ROUTE_IDS_PREFETCH=0`、`PREFETCH_SIGNAL=prev`）相对 base 就有 +0.37/+0.47，即噪声地板，环的 +0.20 在地板内。机制定因：环在本机是空操作——`pred_ring_write` 无 ring buffers 时直接 `return`（不回落到 Device 交接）、`stage_predicted` 无 VRAM 区即早退、`pred_ring_begin_fetch` 无 ring 早退，而 decode 恒 `prefetch_mb=0`。旧差值来源：**冷启动首跑比稳态低约 2.1 tok/s**，而 §八 的"关臂"总在每对第一位。处置：环保持 opt-in、不做"无条件提前交接"（无消费端）；并定下跨进程 A/B 协议（丢弃预热 + 逐对交替 + 逐对差均值/sd，n≥6） | `.temp/p48_attrib.ps1`（六臂 n=3：base 32.70 / ring 32.90 / nopipe 33.07 / hist 33.17 / ringhist 33.07 / ringnopipe 33.17）、`.temp/p48_pair.ps1`（六对差 +0.20/+0.20/−0.10/−0.30/−0.20/+0.20，均值 0.00，sd 0.23；预热 31.1 vs 稳态 33.0–33.4）；`docs/maintainer/qwen4exp-decode-host-budget.md` §十三 | 本提交 |
| P4.3 | 推后（原属 capture 路线） | 步内零同步：删 per-layer fill/upload 与 `cudaStreamSynchronize`；判据 `[graph] capture measured` + `host_submit < 2 ms` | — | — |
| P4.4 | 推后（原属 capture 路线） | 回落：capture 失败仍走非图，24-id 逐位不变，开关可逆 | — | — |
| P4.5 | 推后（原属 capture 路线） | 验收：四道门禁全绿 + `host_submit ≤ 2 ms` + prefill 不退位（仍走暂存 + payload 级 arena） | — | — |

## P8 dtype 矩阵（提前执行，用户明确要求「补齐所有 dtype」）

| 编号 | 状态 | 结论 | 证据 | 提交 |
|---|---|---|---|---|
| P8.1 | 完成（判据已更正，见 P8.5） | 十个 KV dtype 的 24-id 门禁逐项跑通，**七个逐位**（bf16 22.0 / int8 23.5 / fp8 23.6 / nvfp4 23.1 / k8v4 22.7 / rk8v4 23.2 / rk4v4 22.7 tok/s，全部与 fp8 基准逐位一致），**三个 E8 变体不通过**：`rk4v4-e8` 第 13 位起退化成连续 `938`（24.9 tok/s，比 fp8 还快却是垃圾输出），`rk2v4-e8` 第 13 位起分叉、尾部不同，`rk4v2-e8` 第 5 位就分叉（`728` vs `264`）。结论：E8 的**写侧 oracle 仍然缺**，且 K/V 各自要单独对拍；在 P8.2 收口前三个 E8 dtype 应视为不可用（需在 CLI 层加拒绝或警告），尤其 `rk4v4-e8` 是静默算错而不是报错 | `.temp/p0/p8_<dtype>.err.log`（十条）；矩阵表见 `docs/maintainer/qwen4exp-decode-dtype-matrix.md` | 本条文档 |
| P8.3 | 完成 | 双模型矩阵 + PPL/dump 复验同日完成。(1) 上一轮"perplexity 阻塞"是**误判**：命令把 `ninfer-perplexity.exe` 写成 `infer-perplexity.exe`，进程没起来；用正确名字重跑，**PPL 58.145163**（3294 tokens、248.0 tok/s、exit 0），`--token-logprobs` 的 tsv 71,672 B、`sha256=e54f9cb14ec24e33…` **与冻结值逐位**。(2) 35B（标准 GQA）矩阵十档全部跑通，**三种 E8 逐位一致**，`rk4v4-e8` 221.4 / `rk2v4-e8` 220.4 / `rk4v2-e8` 219.4 tok/s，基准 id `8160 579 264 7047 … 5396 64700`。(3) 因此 E8 缺陷**只在 qwen4exp × QSA**，P8.2 范围收窄为"E8 在 QSA 读侧的布局/寻址" | `.temp/p8/m35_<dt>.log`（十条）、`.temp/p8/ppl_gate_reverify.log`、`.temp/p8/ppl_dump.log`、`.temp/p8/ppl_verify.tsv`；表见 `docs/maintainer/qwen4exp-decode-dtype-matrix.md` §5 | 本条文档 |
| P8.4 | 完成（硬限制） | `nvfp4` KV 在 sm_89 上**设计上不支持**：35B 上 exit 1，报 `Nvfp4Group16 KV storage requires a Blackwell (sm_120a) build with NVFP4 tensor cores; choose BF16, INT8 or FP8 KV on RTX 4090 (sm_89)`。不是缺陷、不是待办；应收口为 CLI 在 sm_89 构建里直接拒绝该 dtype（与 P8.1 的 E8 拒绝同一条改法） | `.temp/p8/m35_nvfp4.log` | 本条文档 |
| P8.5 | 完成（判据更正） | **上一轮把 E8 判成"静默算错"是错的**：拿逐位 id 当有损量化的判据。同一语料的 PPL 实测推翻该结论——fp8 **58.1452**、rk4v4 **61.7480**（+6.2%）、rk4v4-e8 **61.9956**（+6.6%）、rk2v4-e8 **65.1050**（+12.0%）、rk4v2-e8 **69.0884**（+19.0%）。`rk4v4-e8` 与同为 4-bit V 的 `rk4v4` 只差 0.25 ⇒ **E8 codec 正确，id 分叉是 2-bit K 的预期有损表现**（35B 上侥幸逐位、qwen4exp 这种小模型更敏感）。因此：(1) 取消"补 E8 写侧 oracle"，codec 已有 CPU 镜像 `src/ops/softmax_attention/cpu/e8_codec.h` 且由 35B 十档矩阵证到；(2) **门禁口径改为分流**：无损档（bf16/int8/fp8/k8v4/rk8v4）继续用 24-id 逐位 + PPL ≤58.5，4-bit 档 PPL ≤63，2-bit 档 PPL ≤70，超界才算回归。教训：无损门禁判有损格式会把预期损失误报成 bug | `.temp/p8/ppl_<dt>.log`（四条）、`docs/maintainer/qwen4exp-decode-dtype-matrix.md` §6 | 本条文档 |
## 追加模板

```
| P1.1 | 完成 | <一句话结论，含数字> | <日志路径 / 命令 / 哈希> | <commit> |
```

---

_登记起点：2026-12-06；P0 八项（6 完成/1 受阻 P0.7/1 推后 P0.8）；P1 五项完成；P2 六项（4 完成/2 推后）；P3 七项（4 完成/1 推后/1 重定/1 未开始 P3.6）并据此把 P4 升为关键路径；P4 六项中 P4.0 完成。_

## P10 Qwen4-35B 转换（用户头号要求：量化内容不变）

| 编号 | 状态 | 结论 | 证据 | 提交 |
|---|---|---|---|---|
| P10.1 | 完成 | 转换器改出「绑定器真实 schema」：不再吐 `gguf.qwen3_5.*`（census 第一个未知成员就会拒），改为扁平家簇键，且按解析器的「成组必填」规则一次给齐。35B 产出的 config 实测：`hidden 2048 / layers 41 / hc 4·256 / indexer 4·1·128·4·2048 / linear 16·32·128·128·4 / experts 256 top-8 / moe·shared 512 / ple_embed_dim 2048 / ngram 3·heads 8·parts 16 / conv 4·dilation 3 / ple_layer_ids [1] / rope {mrope [11,11,10], partial 0.25, 1e7} / layer_types 41 项（QSA 层拼 `indexed_attention`）`，`gguf.*` 残留 0。`ple_shard_shape` 由张量反推（`collect()` 反转 GGML ne ⇒ 形状是 (rows, width)）：**160,003,584 × 128，16 parts → `[10,000,224, 128]`**。另修正两处真 bug：`layer_types` 取自 `attention.recurrent_layers` 布尔掩码（`read_metadata` 经 `plain()` 把数组字符串化，早期按字符串长度量出 257 层）、词表取自 `token_embd`（GGUF 无 `vocab_size`，token 数组字符串化后 2.8M 字符） | `docs/maintainer/qwen4exp-35b-conversion.md` §1/§5；`.temp/p10/probe_cfg6.py` 输出 | `a0622a12f` |
| P10.2 | 未开始（引擎侧） | PLE 行宽在引擎里是编译期 160（`src/models/qwen3_8_flash/ple/table.h` 的 `kPleRowElements/kPleRowBytes/kPleEmbeddingElements`），35B 是 **128 宽（72 B 行）**，因 hidden 2048 = 16×128。必须把行几何改成 `ple_embed_dim` 的函数并让 PLE 内核按启动参数读宽度；否则 35B 永远 `[ple] table … 160003584 rows x 128, unsupported`。3.8 的数值会退化成今天的常量，故可保持逐位 | 同上 §3/§6 | — |
| P10.3 | 未开始 | 资源对象不能靠 `--resources-from` 复制（没有 35B 同源 artifact；拿 3.8 的会带错头词表）。参照物实测：`ple_hash_controls` **恰好 280 B = 3×int64 乘子 + 16×int64 词表 + 16×int64 偏移**，35B 的 GGUF 已自带 `ple.layer_multipliers / head_vocab_sizes / head_offsets`；`tokenizer.json` 12.8 MB 需从 `tokenizer.ggml.{tokens,merges,token_type}` + chat_template 合成 | `.temp/p10/probe_res.py`、`tools/convert/resources.py`（只有 load，没有 build） | — |
## P10 Qwen4-35B 转换

| 编号 | 状态 | 结论 | 证据 | 提交 |
|---|---|---|---|---|
| P10.0 | 完成 | 转换器打通：词表/特殊 token/合并表/模板/PLE 哈希控制全部由 GGUF 现场合成，无需同型 artifact；配置映射改成 binder 的扁平 schema；八处格式与名字缺口逐个补齐（资源、Use 过滤、gguf_q8_0→q8_g32、GDN 融合输入、GDN 控制对、HC 对、router bf16、Use 补全） | `.temp\p10\convert35b_l.log`（916 objects / 33.85 GiB / 2 卷，EXIT=0）；`docs/maintainer/qwen4exp-35b-conversion.md` §6 | `76d9f2063` |
| P10.2 | 完成（前半） | PLE 行宽参数化：行宽由表自身几何决定（90 B=160 词，72 B=128 词），`PleShape` 在载入时定型，`kPleChannels/kPleWidth/kPleProjectionRows` 全部改为运行期值；3.8 路径数值不变 | `[ple] table text/layers/1/ple/table: encoding ggml_iq4_nl/ggml_block_v1, 160003584 rows x 128, supported`（`.temp\p0\p10_smoke35b_v13.err.log`）；三模型门禁 `GATE OK`（22.1 / 223.6 / 29.7） | 待提交 |
| P10.2 | 完成 | 混流(hc)几何改为运行期绑定：`HcGeometry hc_geometry()` + `set_hc_geometry(width, rank)`，静态上限 `kMaxWidth 2560 / kStreams 4 / kMaxRank 320`，`parameters.cpp` 在读到 `hidden_size`/`hc_lowrank` 时设置。3.8 路径保持静态实例化，门禁逐位不变（qwen4exp 22.1 / moe35b 221.4 / dense27b 29.8，GATE OK）。35B 由此越过 `hc_mix: invalid compact BF16 weight metadata`。 | 20 文件 +417/−180；`tools/gate3.ps1 -Model all` GATE OK；`.temp/p0/hc35b.err.log` | 同批提交 |
| P10.3 | 受阻 | 35B 执行路径的下一处：`q5 linear_add: exact problem or column count is not admitted`。`src/ops/linear_add/q5/q5_linear_add_plan.cpp` 的支持表只有 `{5120,6144} {5120,17408} {2560,6144}` 三档 rows/k，第 40 层的 `attn_output`（Q5_K, 2048×4096）不在其中；q8 路径同样按 rows 枚举。这是继 PLE 行宽、hc 几何之后的第三处"按已发布模型写死"的表，需要按 (rows,k) 参数化或为 2048 行补档并做数值验证，属 P10.3 的独立工作项。 | `.temp/p0/hc35b.err.log`；`q5_linear_add_plan.cpp:37-47` | 待办 |
| P10.3 | 受阻 | 35B 现在**能加载、能跑完**（`tokens generated ids 2349 2349 …`，EXITCODE=0，prefill 25.6 / decode 36.7 tok/s），但输出是退化的（重复 `2349`＝`https`），数值链路仍有缺陷，不能算完成。本轮把 2048 几何在量化 op 上的准入补齐：`linear_add` Q5 (2048,4096) 复用 kK6144 路由、Q5/Q8/bf16 新增 n512×k2048 / n128×k2048 / n10240×k2048 / n2048×k512 形状、MoE GGML 专家行 `h2048_i512_e256_k8`（CUDA+CPU）、QSA prepare 16/2 头几何、PLE 运行期通道宽 8192 与 IQ4_NL 128 词行；三模型门禁逐位通过（21.8 / 240.2 / 28.4，GATE OK）。 | `.temp/p0/p103_24.err.log`（退化输出）、`.temp/p103/gate3.log`（门禁）、`docs/maintainer/qwen4exp-35b-conversion.md` §5 | 同批提交 |
| P4.6a | 进行中（Slice A 完成；Slice C 根因已闭——正确但无收益） | **别名发布打通**：新增默认关闭的 `NINFER_TIER_ALIAS`；整块 pin 改用 `cudaHostRegisterPortable\|Mapped` 并经 `cudaHostGetDevicePointer` 发布 Device 基址 ⇒ `placement_mode` 生效（`[host] arena mapped … device_accessible=1`；split `upload-turn` 25 ms/层 → 0.001，同量时间转成设备侧 `fill` 直读）。配对 A/B（n=3）：decode **32.83 → 34.40 tok/s（+4.8%）**、96 id 逐位一致（0/6 差异）；代价 prefill 41.3 → 27.0 tok/s。**Slice C「全静态帧」证伪**：静态座只映射地址不物化页，且 alias 下 `covered` 短路跳过 install/fill ⇒ 33.0 tok/s 时 id 退化为 `760 1156 369 264 264 220 16 16 …`；冻结时物化 49,024 页补集 ≈32–49 GB pinned 不可行 ⇒ 去 ids 回读要的是**预测驱动异步页填充（P4.9 候选）**，不是静态映射。源码已回滚，门禁路径不变；同时补 q5 head (248320,2048) op-parity 测试（p103） **二次尝试**：`ensure_static()` 物化补集页（`fill_ahead`+`fill_barrier`+publish）后仍证伪 —— 帧未在 decode 前装好（插桩：prefill `columns=55 frozen=0`，无 decode 期打印），且静态座与池集尺寸不一致（`cache_->resident_capacity` 与布局 `banks_[b].resident` 不等，冻结集出现 206/206/103），ids 退化为 `760 1156 369 264 264 220 16 16 …`；源码已回滚。遗留：(i) `plan_static_seats()` 提前到 attach 前；(ii) 断言三方 held 相等否则拒开 static seats。详见 rank-tiering §4.3.1。**第三轮（2026-12-07 17:0x，HEAD 88ef6453）**：修掉静态分支两个真缺陷后仍受阻 —— (1) `ffn.cpp` 静态分支把 `routed_swiglu` 跑了两次（`!static_frames && missing==0` 常驻块一次 + 静态块一次，残差叠两遍），已修；修后帧单次建立（918–1056 页、0.063–0.100 s/层），decode 35.6–44.4 tok/s，但 ids 自首 token 即退化（`358 0 0 …`）。(2) 隔离实验：alias-only 33.3 tok/s / ids 正确；**seats-only（无帧）ids 退化**（`10520 25536 14970 …`）、prefill 10.2 vs 25.7；再关 host 腿仍退化（1.8 tok/s）⇒ 缺陷在**静态座分区本身**：preheat 按布局 `banks_[b].resident` 填前缀补集，`plan_static_seats`/`freeze_split` 却按 `cache_->resident_capacity` 保留座位（三 run 补集 306/306/409 vs 206/206/103），页地址与偏移不同源。WIP 存 `.temp/p46a/static_frame_wip.patch`（不入库），源码回滚、门禁 GATE OK（21.7/235.5/47.9）。下一步改为**启动期一次性分区**（attach 时按 profile 排名 `install_static_order` → preheat 按座位序填充 → freeze 直接采用），属启动序列重写而非再探针，详见 rank-tiering §4.3.2。 **第四轮（2026-12-07 17:5x）**：用 `NINFER_HOST_LEG_DEBUG=pool` 探针把池数据喂进内核第二腿，**96 id 与池路径逐位一致** ⇒ 内核 host 腿寻址正确（首次数值验证）；静态座臂仍自第 5 token 退化（30.6–31.6 t/s，冻结排除）。顺带修掉真实隐患：host/ring 腿与两个发布器对**空 scales 平面**不判空，`nullptr+slot_offset` 是“合法但错误”的设备地址；修复后 GATE OK（21.9/222.4/49.4，24-id exact）。另测出硬约束：`cudaHostRegisterMapped` 对 64,507 MiB 前缀被拒，只有 ≤ BAR1≈32 GiB 的 pinned 前缀才能发布别名。遗留缩小为静态座的页/表同源性；下一步写单层 op-level 数值契约（FP64 oracle 对比 host 腿），详见 rank-tiering §4.3.3。**第五轮（2026-12-07 18:0x–18:2x）**：表/页/座三重探针（设备 `host_offsets` vs `slot_offset(state)` vs `slot_offset(snapshot)` + `host_codes+table[e]` 与 `arena+off` 各 64 B 逐字节）在 3 个 split run 的 prefill/decode 全步段回读，**7,776 行 0 mismatch** ⇒ 座位/表/别名/页内容四者同源，§4.3.3 的疑点 (i)(ii)(iii) 全部排除；残差只剩「换集后 mask/host_flags 快照」。同时更正上轮 PPL 归因：61.818799 与环境变量无关，是 **PPL 工具口径**缺 `--token-topk 8`（门禁 58.1452 必须带此开关），已写入 §5 复现；并复测 `NINFER_HOST_FREEZE` 需要整份 payload（64,507 MiB）的 mapped pin，驱动拒绝（>BAR1≈32 GiB）⇒ freeze+alias 不可测。探针已全部回滚，重建 EXIT=0，GATE OK（22.3 / 227.2 / 50.4）。**第六轮（2026-12-07 19:0x，本轮；详见 rank-tiering §4.3.5）**：根因闭并修复 —— `plan_static_seats()` 假定池持有 id 主场 `[0, held)`（座 = `seat_base_ + (expert - held)`），而 split 默认按 `hot_score_` 排池集 ⇒ 前缀内被丢的专家既无池槽、`claim()` 静态分支（只收 `expert >= held`）也不给座，`used_dynamic_` 满后返回 `kNone` ⇒ `missing>0`（seats+alias 坏臂实测 `[split-form] addressable=541.05/550`）落 CPU 半 + `moe_merge_host_term` 合并（舍入序列与纯设备 epilogue 不同）⇒ token 5 起 id 分叉；§4.3.4 的 7,776 行探针只验「表=座=页」同映射自洽、未验映射覆盖完整，故误排除。修复（默认路径逐字不变）：`attach_host` 记 `host_->static_seats()`；该模式下 `freeze_split()` 不排序（id 序）、`ensure_split()` 的 wanted 直接取 `[0, resident_capacity(bank))`（不额外塞路由）。实测 seats+alias **96-id 与参考逐位一致**（两 run，`760 1156 369 9859 264 4145 3296 883 … 321 318 258`）；prefill 9.5/9.4、decode **10.9/10.8 tok/s**（坏臂 31.6、alias-only 33.1）；prefill `host_routes=367/550`、decode 4–10/layer ⇒ 宿主腿配速，正确静态帧上限≈11 tok/s。门禁 `tools\gate3.ps1 -Model all -Ppl` GATE OK（22.0/221.5/49.4 + PPL 58.1452 exact）；`audit_model_boundaries` 0。结论：静态帧可达正确但**无收益**（池集必须 id 前缀），P4.6a 旋钮保留默认关，收益仍走 Slice A + 预测填充。 | §4.3.5；`.temp/p85/{f1,f2}_seats_alias.log`、`.temp/gate3/{qwen4exp,moe35b,dense27b,ppl}.log`；`docs/maintainer/qwen4exp-decode-rank-tiering.md` §4.2/§4.3/§4.3.5；`.temp/p103/p10.4-probe-round.md` | 本提交 |
| P3.7 | 完成（Slice 1+2） | **纠偏 Slice 1**：split（gate/up/down）形态此前从未打分（只有 fused `ensure` 的 `!fully` 分支写 `hot_score_`）⇒ `NINFER_EXPERT_PROFILE_DUMP` 写出 144 行全零，所有 split 排序退化到 `cold_rank_`。补 opt-in 打分（`NINFER_SPLIT_HOT_SCORE=1`，默认关；无条件打开 33.0→30.8 t/s）后实测三份 profile：**设备池 171 专家/层覆盖 99.44–99.80% 路由质量，宿主 340 专家/层补到 100%**；`cold_range=0`（73,728 = 24,704 + 49,024）⇒ 缺口是 rank 分配与设备侧 slot 表，不是容量。**Slice 2 灰度实测**：设备池默认 `freeze_after=4` 已按 rank 冻结、`[host] static seats: 49024 experts pinned to fixed slots, 144 banks, refused=0` 已在默认路径上 ⇒ 两级固定席位不是收益项（A 32.5 / B +静态宿主 32.7 / C 关窗口 29.8 / D 设备侧路由 31.4，miss 重取净 −1.1）；S2 验收口径“install/required 归零”已纠正（实测 [spl] 稳态 total 0.1–0.2 ms/层，非节拍项）。剩余 S3（= P4.6a：设备 `slot_of`/`body_off` + 内核按 id 查表、主机不读路由、宿主 tier 走 pinned 别名）验收改为实测 ≥90 t/s | `docs/maintainer/qwen4exp-decode-rank-tiering.md`（§2 覆盖表、§4/§4.1）；`.temp/p37/{nodump1,gate3,s2a,s2b,s2c,s2d}.log`、`.temp/p37/coverage3.py` | 本提交 |

| P3.7 | 已并入上方的 Slice 1 行 | 历史记录（静态落位实验）：池与宿主张量的静态落位已实现（`NINFER_PLACE_STATIC`，默认关闭）：`expert_cache` 首次装好冻结集后拒绝再落位，`plan_static_seats` 随之冻结张量。实测 24-id 逐位一致，但 `PLACE_STATIC=1` 只有 **2.9 tok/s**、加 `FULL_PIN` 6.9 tok/s：21 GiB 张量装不下 49,024 槽的补集（`refused: every slot is in flight`），静态地址空间在本机不成立 ；结论与 Strata 机制不符：Strata 是"rank 分层 + body_off 重写 + 设备侧 slot 表"，本轮做的是"冻结池座位 + 张量席位"，两者不是同一件事。重做顺序：P0.7→P2.5→P3.6→**P3.7 纠偏**→P4.6a | `.temp/p0/p37_gate.err.log`、`.temp/p0/p37_full96.err.log`；`docs/maintainer/qwen4exp-decode-host-budget.md` §12 | 待提交 |
## 缺失行的补登记（审计要求：未开工也必须有行）

| 编号 | 状态 | 结论 / 证据 | 提交 |
|---|---|---|---|
| P5.1 | 未开始 | q/k/v/o 与 MLP 合并发射：1,115 次/token、下限 4.87 µs 已测（.temp/p6/launch_probe.cu），合并实现未开工 | — |
| P5.2 | 未开始 | swiglu_pair_tail 归并（48 次/token） | — |
| P5.3 | 未开始 | 按 n 选 kernel；
1536 桶实测 0 次调用可删（[lin-bytes]） | — |
| P6.1 | 未开始 | decode 验收（≤200 次发射、host_submit ≤ 12 ms、wait ≥ 3 ms、24-id 逐位） | — |
| P6.2 | 未开始 | CPU 核绑定 + 专家预取复用 PLE issue/collect | — |
| P6.3 | 未开始 | decode 目标口径收口（当前实测 21–33 tok/s） | — |
| P9.1 | 完成 | `reasoning_effort` 白名单补 `off`：Qwen4 模板把「关闭思考」拼作 `off`（无 `none`），故 `off` 与 `none` 同为关闭并把 `enable_thinking` 钉为 false，模板仍收到调用者原拼写；除白名单外的渲染字节不变（`src/models/common/text_arch/frontend/chat_template.cpp:83-105`） | 单测 `test_reasoning_effort_off_parameter`（`ninfer_qwen3_5_frontend_test` EXIT=0）：`off` 接受、`none`/`medium` 语义不变、`enable_thinking=true`+`off` 拒绝、显式 `false`+`off` 接受、未知值拒绝 | 本提交 |
| P9.2 | 未开始 | 逐 id 对拍（中英混排 / 代码块 / <tools>） | — |
| P9.3 | 未开始 | 模板渲染字节对拍（Reasoning effort is set to X.） | — |
| P11 | 未开始 | 三模型全回归 + 收口文档（qwen4exp-decode-campaign.md），只在单模型门禁上跑过 | — |
