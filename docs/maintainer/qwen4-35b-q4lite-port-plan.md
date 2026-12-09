# Qwen4-35B-A3B q4lite 移植计划（目录、构建目标、里程碑）

> 上游：Strata **v0.2.29**（tag `3f72fa2`，2026-12-08）。本机参照 0.1.71 (`8db8753d5`)。
> 目标产物：**`Qwen4-35B-A3B-UD-Q4_K_XL`**（本机 R: 已有两卷 GGUF + MTP sidecar）。验收目标：decode **180–250**、
> prefill **>5,000**（4K/16K 两口径都报）。审计与逐项清单见 `qwen4-35b-strata-port-audit.md`。

## 1. 目录边界（硬性规则）

- **Qwen4-35B 的一切专有代码只放 `src/models/qwen4_35b/`**：
  - `q4lite/`：q4lite 引擎移植（上游 `engine/src/q4lite/` + `engine/include/strata/q4lite/` 的适配副本）。
  - `frontend/`：**模型家族专用**聊天模板（从 GGUF `tokenizer.chat_template` 提取，11,373 B）、
    tokenizer 预切分配置（`tokenizer.ggml.pre = qwen4`）、模板/解析 glue。
  - `load/`：GGUF→trunk40/pack/MTP runtime 的转换与加载适配（对应上游 `terminal/tools/{qwen4_split_gguf,
    iq_pack,mtp_qwen4_rt,dflash2_pack}.py`）。
  - `config/`：qwen4exp 几何在该模型上的运行期参数（hidden 2048/40 文本层/256 专家 top-8/PLE 128/HC 4·256/GDN 16·32）。
- **不得改动/混入** `src/models/qwen3_8_flash/`（Qwen3.8-Flash-Next，即既有 qwen4exp 产物线）与
  `src/models/common/text_arch/` 的家族语义；共享层如需新接口，只加中性接口并在审计文档记录。
- **聊天模板是家族专用**：`src/models/qwen4_35b/frontend/chat_template.jinja` 只服务 Qwen4-35B；
  Qwen3.8-Flash-Next 的模板/前端保持原样。模板来源与哈希写入该目录 `README.md`。
- 现有 `ninfer` 二进制与门禁不动；q4lite 走**独立构建目标**（见下）。

## 2. 构建目标

- 新目标：`ninfer-q4lite`（app：`apps/ninfer-q4lite/main.cpp`，引擎：`src/models/qwen4_35b/q4lite/**`）。
- 复用：`src/models/common/text_arch/frontend/` 的 tokenizer 与模板引擎（Qwen4 模板经家族目录加载）、
  `src/core/`（device/artifact/arena）、`src/ops/` 中与模型无关的算子（按需）。
- 不引入上游的 SYCL/HIP/Metal 子路径；Windows/CUDA 13.5/sm_89 为唯一目标平台。
- CMake：`src/models/qwen4_35b/q4lite/CMakeLists.txt` 用上游同名文件适配；顶层 `CMakeLists.txt` 增
  `add_subdirectory`；`apps/ninfer-q4lite` 独立 target，`ninfer` 目标不链接 q4lite。
- 构建命令（参考上游）：
  ```
  cmake --build build-win --target ninfer-q4lite -j 12
  ```
  编译选项按上游 q4_lite 几何：`-DSTRATA_GEOMETRY=q4_lite` 等价宏改造为 `NINFER_Q4LITE` 编译定义；
  `STRATA_NATIVE_EXPERTS`/`STRATA_Q6K_EXPERTS` 等价为 `NINFER_Q4LITE_NATIVE_EXPERTS`/`..._Q6K_EXPERTS`
  （默认 ON，与原版行为一致）。

## 3. 移植顺序（对齐审计 Q4-xx）

1. **Q4-10..14 装载**：`q4_file/q4_manifest`（pack）+ trunk GGUF + dense GGUF + `--ple-gguf` PLE 表读入；
   单测：manifest 头、tensor 索引、GGUF 两卷分工（shard2 只有 `per_layer_token_embd`）。
2. **Q4-20..27 前向**：`Q4Engine::init/forward`（Mode A 部分驻留 + 显存预算）、40 层循环、PLE 层、prefill/batch。
3. **Q4-30..42 kernels**：GEMV → glue/hc → MoE i8 四形态 → GDN → QSA → router → PLE → KV 格式。
4. **Q4-50..53 Qwen4 MTP**：`nextn` sidecar → runtime（`mtp-rt-blk40`）→ `--spec 4 --spec-min-p 0.5`。
5. **Q4-60..66 Qwen4 DFlash2**：pack 加载、`--draft-tap block-input`、attention mode/mask、tree verify。
6. **Q4-70..74 spec/serve/CLI**；**Q4-80..83 模板**（本家族模板）；**Q4-90..95 sm89/CUDA13.5 调优**。

## 3.0 策略修订（2026-12-09 23:xx，用户明确）

**不再自建参考模型/参考二进制。直接按逻辑移植到我们的项目**，运行对象是既有产物
**`R:\model\qwen4_35b_a3b\qwen4_35b_a3b_ud_q4_k_xl_v17.ninfer`**。上游 v0.2.29 源码只作为
**移植来源**（`.temp/strata-0229/`，不入库）；如果确实需要运行 Strata，按要求用其源码 + 安装脚本，
不自行做 trunk40/pack/.strata 转换。

**本机基线（v17 产物，2026-12-09 23:xx 实测）**：

| 配置 | decode | prefill | 备注 |
|---|---|---|---|
| 默认 env | **31.8 tok/s** | 23.0 | 专家流式，host 腿重 |
| canonical 静态 flags（static placement + alias + static seats + window graph + low-fill + headroom 256） | **63.0 tok/s** | 140.5 | `[stage] gpu_span≈15.6 ms/token`；VRAM pool 18900 MiB、host arena 3240 MiB、host tier 4224 槽 |
| 上者 + 35B 64-token profile 播种 | 62.8 | 149.0 | profile 仅 64 token，近似 id 序，无额外收益 |

目标仍是 **decode 180–250、prefill >5,000**：63 → 180+ 的差距来自（a）每层 host 往返/上传 turn，
（b）expert/MoE 内核（上游 native int8 i8 路径 vs 我们的 GGML 解码），（c）QSA/GDN 内核，
（d）无 MTP 草稿。移植按 D1–D5（§3.2）推进。

## 3.0b 执行序（2026-12-09 23:xx，用户三任务）

- **D0 家族默认（完成）**：3.8-Flash-Next 与 Qwen4-35B 的 canonical 解码配方已内置为代码默认
  （详见 `qwen4exp-decode-handover.md` 家族默认配方节）：3.8 默认 decode 100.1 tok/s；35B v17 默认
  60.3（改前 31.8）；`NINFER_FAMILY_DEFAULTS=0` 可关。
- **D2 共享层复用**：3.8 与 35B 同属 qwen4exp 架构，expert stream/静态落座/mapped tier/window graph/PLE/
  spec 骨架/GGML 量化算子/QSA/GDN 均可复用（P10.2 已运行期化 PLE 行宽、HC 几何与 2048 形状）。
- **D3 专有移植（不能复用）**：q4lite native-int8 专家内核与 Mode-A 驻留/流式；Qwen4 MTP nextn 布局；
  Qwen4 DFlash2（pack/block-input tap/attention mode/tree verify）；家族聊天模板（已就位）。
- **D4 Loop**：移植上游 looped-core adapter（Q4-LOOP：`q4_loop`、`--loop*`、coda LoRA、pass 循环与图关闭）。
- **D5 调优**：sm89/CUDA13.5 + 目标：**无 MTP decode ≥180 tok/s、prefill ≥5,000**；带新 MTP/DFlash2 更高
  （外部参考：llama.cpp 4090 151/4,695；Strata 0.2.29 小量化 MTP/DFlash2 344→403）。

## 3.1 S1 进度（2026-12-09 22:xx）

- **上游源码已就绪**：v0.2.29 全树逐文件并行拉取完成，`.temp/strata-0229/`（**4,002/4,003 文件，81.5 MB**；
  唯一失败是 `engine/third_party/strata-gguf-py/gguf/py.typed` 空文件，无影响）。大包/整 tar 通道在本机被限速
  （GitHub 大文件 ~5–17 KB/s），raw.githubusercontent + 24 并发可行。
- **参考构建已配置**：`cmake -S engine/src/q4lite -B <build> -G Ninja -DCMAKE_BUILD_TYPE=Release
  -DQ4LITE_CUDA_ARCH=89`，CUDA **13.5.37** + MSVC **19.52** 主机编译器，几何 `q4_lite`（版本 0.1.77），
  目标 `strata-q4-lite`；**编译进行中**（86 个构建项）。
- **Windows 长路径陷阱（已定位并规避）**：在 `.temp\q4lite-build`（源路径 + CMake 生成的对象路径过长）下，
  `cicc.exe` 会以 `0xC0000374/0xC0000005` 崩溃（`nvcc error: '%CICC_PATH%\cicc' died`）；
  把 engine 树复制到短路径（`H:\q4s\engine`、构建目录 `H:\q4b`）后同一文件编译 **exit=0**。
  ⇒ 参考构建/后续移植构建一律使用短根路径（≤ 40 字符）。
- 下一步：构建完成后用本机 UD-Q4_K_XL 两卷跑 `qwen4_split_gguf.py` → `iq_pack.py --compat-bf16` →
  `mtp_qwen4_rt.py`，再运行 `strata-q4-lite` 复现 3090 级 **165 tok/s / 3,216 prefill**，随后在 4090 上冲 180+/5,000。

## 4. 里程碑与验收

| 阶段 | 内容 | 验收 |
|---|---|---|
| **S1 参考** | 拉取 v0.2.29 源码（`engine/`+`terminal/tools/`+docs），本机 CUDA13.5/sm89 构建 q4lite **参考二进制**（不接入 ninfer） | `strata-q4lite.exe --features` 可用；能加载本机 trunk40/pack/MTP rt |
| **S2 配方** | 用本机两卷 GGUF 生成 trunk40/pack/MTP rt；跑参考二进制 | 复现 3090 级 **165 tok/s / 3,216 prefill**；再在 4090 上冲 180+ / 5,000+ |
| **S3 接入** | 按 §3 顺序移植到 `src/models/qwen4_35b/q4lite/`，`ninfer-q4lite` 可运行 | 同产物 96-id/PPL 与参考一致；`ninfer` 三模型门禁不退化 |
| **S4 调优** | sm89/CUDA13.5 专项 + 复用 window graph/static placement 经验 | decode **180–250**、prefill **>5,000**（4K 与 16K 口径） |

## 5. 模型资产（本机，无需下载）

| 资产 | 路径 | 说明 |
|---|---|---|
| trunk shard1 | `R:\model\qwen4_35b_a3b\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (24.72 GB) | 911 tensors，含 `blk.40.*` MTP 头，`architecture=qwen4exp` |
| PLE shard2 | `R:\model\qwen4_35b_a3b\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` (11.52 GB) | 仅 `per_layer_token_embd.weight IQ4_NL [128,160003584]` |
| MTP sidecar | `R:\model\qwen4_35b_a3b\mtp-Qwen4-35B-A3B-Q8_0.gguf` (2.0 GB) | `mtp_qwen4_rt.py` → `mtp-rt-blk40` |
| mmproj | `R:\model\qwen4_35b_a3b\mmproj-BF16.gguf` | 视觉（可选，后续） |
| 旧对照产物 | `qwen4_35b_a3b_ud_q4_k_xl_v17.ninfer` (35.7 GB) | 与现有引擎对照 |

## 6. 依赖与风险

- 上游源码获取：本机 GitHub 大包通道限速（~5–17 KB/s），raw 并行可通；使用 `.temp/strata-0229/` 缓存，
  **不入库**；移植时把适配后的源文件放进 `src/models/qwen4_35b/q4lite/` 并保留上游版权头。
- 许可证：Strata MIT（保留 LICENSE 文本与来源说明）。
- CUDA 13.5/MSVC 14.52 与参考（CUDA 13.1/12.4、VS2022）差异：GPU 端 sm89 目标一致，编译期差异逐项记录。
- 正确性：上游跑分 speed-only；我们的验收叠加 96-id 逐位 + PPL（同产物），并用 3.8 三模型门禁保护共享层。

## 7. 提交约定

- 每个移植步骤一个提交，提交信息带 `q4lite:` 前缀与审计 ID（如 `q4lite(q4-32): port the MoE i8 dev/host kernels`）。
- 任何触及共享代码的改动必须同时跑 `tools\gate3.ps1 -Model all -Ppl` + `tools\gate_tests.ps1`。
- 本文件与 `qwen4-35b-strata-port-audit.md` 的状态列同步更新。
