# NInfer

> 精选检查点，单卡推理性能最大化。

[English](README.md) · **简体中文**

NInfer 是面向 Qwen3.5 Dense 与 MoE 架构、从零实现的 C++/CUDA 推理引擎，运行在单张
NVIDIA GeForce RTX 5090（Blackwell，`sm_120a`）或 RTX 4090（Ada，`sm_89`）上。它通过本地
CLI 或 OpenAI / Anthropic 兼容的 HTTP API 处理文本、图像与视频提示。运行时刻意保持专一：
一张 GPU、一个常驻模型、启动时固定的 1–8 条执行车道。

官方工件共七个。快速开始示例使用 Qwen3.8-27B NVFP4；在 RTX 4090 上请改用 groupwise-int
工件（`qwen3_8_27b.ninfer`），因为 NVFP4 张量核路径仅限 Blackwell。

| 模型 | 权重格式 | 工件 | 下载与模型卡 |
|---|---|---|---|
| Qwen3.6-27B | `groupwise-int` | `qwen3_6_27b.ninfer` | [Qwen3.6-27B](https://huggingface.co/neroued/Qwen3.6-27B-NInfer) |
| Qwen3.6-27B | `nvfp4` | `qwen3_6_27b_nvfp4.ninfer` | [Qwen3.6-27B NVFP4](https://huggingface.co/neroued/Qwen3.6-27B-nvfp4-NInfer) |
| Qwen3.8-27B | `groupwise-int` | `qwen3_8_27b.ninfer` | [Qwen3.8-27B](https://huggingface.co/neroued/Qwen3.8-27B-NInfer) |
| Qwen3.8-27B | `nvfp4` | `qwen3_8_27b_nvfp4.ninfer` | [Qwen3.8-27B NVFP4](https://huggingface.co/neroued/Qwen3.8-27B-nvfp4-NInfer) |
| Qwen3.6-35B-A3B | `groupwise-int` | `qwen3_6_35b_a3b.ninfer` | [Qwen3.6-35B-A3B](https://huggingface.co/neroued/Qwen3.6-35B-A3B-NInfer) |
| Qwen3.8-Flash-Next | 原生 `q4/q5/q8` | `qwen3_8_flash_next_v5_e2.ninfer` | [Qwen3.8-Flash-Next 模型卡](model-cards/Qwen3.8-Flash-Next-NInfer/README.md) |
| Qwen4-35B-A3B | GGUF `q4_k/q5_k/q6_k/q8_0` | `qwen4_35b_a3b.ninfer` (+ `.part-0001`) | [Qwen4-35B-A3B 模型卡](model-cards/Qwen4-35B-A3B-NInfer/README.md) |

每个 v3 `.ninfer` 工件都携带模型配置、编码权重、逻辑绑定与前端资源；运行时结合已实现的模型
与算子能力使用这些事实。你也可以[转换自己的权重](docs/weight-conversion.md)，复用官方配方
或选择其他受支持的格式组合。

当前引擎要求 v3 工件。既有的官方 v2 下载可以在本地
[升级](docs/weight-conversion.md#upgrade-an-existing-v2-artifact)，无需重新下载权重。

## RTX 4090 发布 — 2026-12-31（v1.3.0-rtx4090）

Windows RTX 4090 发布目录（`R:\infer-a3b-release-20261224-final7`）已为
[v1.3.0-rtx4090 GitHub 发布](https://github.com/wljmmx/ninfer/releases/tag/v1.3.0-rtx4090)
原地更新（GitHub 附件为 `manifest.json` 与 `SHA256SUMS.txt`；目录内包含匹配的二进制、控制台与文档）。
它建立在下方 v1.1.0-rtx4090 final7 线之上。

### 新增内容

- **解码 / LOOP 修复（v1.3.0）。** 同目录 LOOP 自动加载默认开启（`NINFER_LOOP_AUTOLOAD=0`
  或显式 `NINFER_LOOP_ADAPTER` 可退出/覆盖）。自动发现 adapter 以 T=1 bypass 启动，默认深度
  T=1（`NINFER_LOOP_DEFAULT_PASSES=1`，容量 T=2），因此 `/control/loop auto` 解析为 T=1，
  显式 `t2` 才运行期切换。LOOP 加载后在 streamed-QSA 大 C8 场景下，KV 规划让全部逻辑页
  驻留设备以通过图门禁，将 QSA index 平面移到映射 host 内存，并下调 expert cache 576 MiB
  （`NINFER_LOOP_GRAPH_EC_TRIM_MB` 可覆盖，0 关闭），使 T=1 与运行期 T=2 都能捕获/回放图且
  不触发 WDDM 压力。已加载 adapter 的 T=1 bypass 捕获并回放 stock 单 pass 图；
  `/control/loop off|t2|off` 释放/重折叠/重捕获并重放冻结请求；控制器模式自动刷新移到 worker
  异步执行（HTTP 不再阻塞等待；显式 loop 模式优先）。eager host-tier QSA 路径按
  `(layer, table row, window epoch)` 只 pin 新增前缀尾部。
- **`--kv-capacity auto` 自动捕获图。** 当默认 1024 MiB 自动 KV 容量 headroom 使 KV 锚点在
  WDDM 可回收预算下装不下（例如 8K serve 预加载 LOOP）时，规划器以同一预算、0 MiB headroom
  重试，保留全专家驻留、可捕获图的方案。8K serve 实测：stock auto 165.1 tok/s；autoload LOOP
  T1 bypass / T2 / T1 分别 142.6 / 92.3 / 146.2 tok/s，三次请求贪心输出相同且均捕获图；显式容量
  与非默认 headroom 行为不变。
- **262K q4native Generation 保持动态 host-fetch 路径。** 默认启用静态 host-leg seats 的候选
  实测更慢（C1 42.8/1675 对比动态 48.9/2013 tok/s；C4/C8 14.8/8.8），已回退；引擎能力保留给
  显式 env/profile。默认 clean C1 仍为 `[graph] skipped` / 动态 eager（短测 44.5-49.2、262K serve
  46-47 tok/s）；与历史约 7.3 ms 相比剩余的约 20 ms/token GPU 图体差距和后续实验已写入
  `docs/maintainer/qwen4-262k-recipe-host-leg-graph-2026-12-31.md`。
- **v1.2.1 之后还包含：** loop T>=2 投机验证/运行期迁移，以及 MTP tier-0 词表、自适应 draft 窗口
  与 eager warm 调优（manifest `task198`、`task199`；提交 `29b0623de..54c1c42bd`）。
- **Strata R1/R2 自适应热集进入默认控制器路径。** 命名的 `NINFER_EXPERT_PROFILE` 现在是初始座位
  种子（`adaptive=true`、phase `profiled`），不再是冻结放置。空闲轮次边界上，控制器维护逐层衰减的
  热度表，并按热度密度交换热集座位：候选/淘汰配对需通过 1.25× 迟滞余量与 `min_heat=2`，近期晋升
  的座位有 2 轮冷却，每轮交换预算按活跃车道平滑（配置默认 192；C2–C3 上限 96，C4–C15 上限 64，
  C16+ 上限 32）。R2 尺寸跟随当前动态 StateImage 车道数与当前驻留座位。`/control/state` 与控制台
  里的 `coverage` 是当前座位对最新同一热度表的覆盖率（live-like q4native：基线 63.2% → 64 次交换
  后 100%），不等同于独立在线命中率。
- **Prefill host staging：有界且 opt-in。** `NINFER_PREFILL_HOST_STAGE` 把路由到的 host-alias 专家
  拷入有界 device scratch arena（默认预算 384 MiB，`NINFER_PREFILL_HOST_STAGE_BUDGET_MIB`），同时
  保留 978 MiB 空闲显存余量（`NINFER_PREFILL_HOST_STAGE_RESERVE_MIB`；WDDM LOW 850 + 128）；空闲
  显存低于 arena + 余量时报 `budget-denied`，不冒险进入 WDDM 压力。本机 24 GB live-like 环境一直
  处于 budget-denied（空闲约 892–1,015 MiB）。DFlash2 verify 宽度的路由计入自适应热度采样，不再
  饿死 R2 表。
- **QSA / StateImage 运行时弹性与恢复。** 状态驱动的 QSA 活跃表行与 QSA slots/window 配置在
  Auto/Performance 默认开启（Stable 默认关闭，`=0` 可显式退出）；运行期 QSA resize、排队中的
  state-grow 优先、活跃安全 StateImage 收缩/增长以及 WDDM 压力恢复都通过 idle executor 接线。
  近期修复：单行 tier/LMCache 恢复与仅窗口 QSA resize 后的陈旧驻留重置、几何变化时丢弃保留上下文、
  恢复重捕获前先打开 StateImage capture slot、QSA-profile expert-cache headroom 下界 1400。
- **控制台模型页。** 中文优先的层级与折叠原始诊断：顶部唯一 `Concurrency` 并发窗口；合并的
  “运行资源与缓存”卡片（expert pool / KV / QSA）；staging 预算与用量分行；热集
  coverage/swaps/lanes/round 的紧凑 KPI；实时热集状态；动态预取/环决策与释放原因中文化。
- **动态预取区域：P0 长稳 → 实测关闭（P2）。** 在 live-like Qwen4-35B-A3B q4native（262k、
  C8、DFlash2 k12，short/medium/long/xlong 混合并发突发）上，P0 发送默认两臂 288 个请求、强制
  无 swap 两臂 224 个请求、滞回 45 个请求；全部 HTTP 200、请求错误 0、`cached_tokens=0`。默认
  两臂的所有 R2 轮都是 swap，coverage 0.676→0.96，region 始终 0。强制无 swap 臂中动态控制器
  依次 `0 → 31 → 0 → 1` 槽/bank：首开 31 槽占 134 槽池的 23%（cold 24.4%），实测命中率在
  1,286 万路由样本上最高 **0.70%**，coverage 反而 **0.7794 → 0.6954**，唯一完整 region=31
  配对周期略慢（26.27→26.88 s），释放 replan 还产生 34 次
  `[pivot] refused: installed partition lost` 并退化为 eager。因此自动试探（构造期自动 carve 与
  空闲轮次动态开关/尺寸控制器）默认关闭：显式 `NINFER_PREFETCH_SLOTS=N` 仍是受支持方式，
  `NINFER_PREFETCH_DYNAMIC=1` 仅作实验 opt-in。5% 冷份额门槛未调低，不进入 P1；低命中释放 +
  backoff 的 opt-in 闭环仍未得到 P0 验证。证据见
  [P0 长稳报告](docs/maintainer/p0-dynamic-prefetch-soak-2026-12-28.md) 与
  [控制台说明](tools/console/README.md)。
- **预测环与 grouped 路径保持 opt-in。** 35B 专家环已改用 H2048 routed 几何且 A/B 输出一致，
  但性能未验收；grouped-H2048 不默认开启（live q4native 走原生 `q4_q5_h2048_i512_e256_k8`；
  强制 precision GGML grouped 在 short/medium 上慢 2.5–15.4%）；ring2 在 q4native 上无几何，
  在 precision 上因显存压力崩速；device-admit ring 无实测 live 收益。V8–V13 接线审计记录：
  三级 host-tier 路径生效，而 SLRU 与 S/D/C/P 温区仅 fused 路径、live 35B 不启用。

### 验证与限制

- clean-env 下 q4native base（7 臂）、precision、e2 的 24-id 与 PPL 门禁在 P2 后全部通过：base
  24-id 为 `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`，
  PPL `0.161607/1.175399`；precision PPL `0.163670/1.177825`；e2 PPL `0.161579/1.175366`。
  控制台 state/loop/env 三套测试通过。
- 启动检查：默认 `[ctl] prefetch: region=0 … decision=auto-off
  reason="automatic prefetch trials disabled after P0 soak …"`；显式
  `NINFER_PREFETCH_SLOTS=8` → `region=8 … decision=env-override`。GitHub release 附
  manifest（含 task192）与 113 项 `SHA256SUMS.txt`；live 恢复 smoke HTTP 200、`/health` ok。
- **v1.2.1 修复：** 四流/loop 模型不再把 `4*hidden` 宽的状态镜像延续帧当成 `hidden` 宽的
  head 采样 hidden 传给 `sample_from_hidden`。此前的精确 frontier 前缀命中（例如重复的
  `max_tokens=1` prompt）会报 `sample_from_hidden requires BF16 [hidden,1]`，并让 worker 进入
  不可用状态。现在四流帧的精确 frontier 复用会被拒绝，回退到下一候选或正常 prefill；单流模型
  的零后缀复用保持不变。
- 如实保留：显式 `NINFER_PREFETCH_DYNAMIC=1` 实验的释放 replan 仍可能拒绝 pivot；长稳高换座
  节奏下出现既有的 WDDM 低显存 `decode graph recapture failed: bad allocation`（当时 region=0）；
  长稳使用固定多轮测试对话，顺序两臂的运行漂移大于 2%，无法证明 ≤2% 回归；SLRU、S/D 温区、
  ring2、专家环、grouped-H2048 在 live 35B 上继续保持 opt-in 或未启用。

### 基线发布 — v1.1.0-rtx4090（2026-12-25，final7）

Windows RTX 4090 线之前已从源码提交 `a8624ce79` 原地更新。这些是**控制器与引擎拥有的基础能力**：
没有环境变量功能配方，也没有按模型名单的 opt-in 列表；历史环境变量只保留为显式 `=0`
实验关闭口。

- **控制器拥有的动态内存。** 专家池把真实构造期 VMM ceiling 接入参数总线，并把 WDDM 压力作为
  输入：Auto/Performance 按实测 miss 成本增长，Stable 不增长，压力阻止/取消增长。对所有带静态
  host seat 几何的模型，static-seat shrink/grow/replan 默认开启，具备 lease 安全空闲窗口与
  defer/retry。实测 prefill host-alias excess 可以 park QSA stream-slot 降档，读取实际释放的
  slot 字节后才允许既有的 +512 MiB pool step。
- **QSA 运行时 resize。** QSA host-tier window 与 stream slots 不再只是构造期分配：映射 pinned
  window 可重建，device state 可在 idle executor 中整体换入。强制压力实测 49,152→32,768 slots、
  window 131,072→65,536，释放约 348 MiB，基线 token hash 与 acceptance 不变。
  `qsa_host_tier_policy(mode)` 掌握有界窗口 cap（Auto/Stable 131,072，大几何 32,768；
  Performance 131,072），不再由 console 常量固定。
- **通用图能力。** DFlash2 Finish（batch1 捕获）、六项 placement/doorbell/pool 服务、
  pool-node 融合与合并的 MTP Round 图是所有受支持后端的引擎默认。pool admission kernel 改为
  驱逐最低非 routed expert id，对齐 eager 放置；host-route 回落到 eager 区间
  （9,329→8,832），C1 prefill +2.9%。q4native 自然服务在**没有任何 graph 环境变量**下：
  C1 wall **1.938 对 eager 2.111 s（−8.2%）**，C4 **7.081 对 7.796 s（−9.2%）**，token
  hash/acceptance 完全一致。
- **验证与限制。** clean-env 三变体 24-id 与 PPL 门禁全部 rc0，构建与单元门禁通过。
  基线完整证据见 [task133 发布报告](docs/maintainer/task133-controller-base-capabilities-release.md)
  与 [release notes](docs/maintainer/qwen4-a3b-release-notes.md)。

## 近期更新（2026-12-26 → 2026-12-28）

`v1.2.1-rtx4090` 在 `v1.1.0-rtx4090` 之上新增：

- **控制器/热集**：Strata R1/R2 热度表与空闲边界热度密度换座；命名 profile 变为初始种子；R2 使用
  当前 StateImage 车道与当前驻留覆盖率；DFlash2 verify 宽度计入路由样本。
- **Prefill/内存**：路由到的 host-alias 专家 staging 到有界 device scratch（opt-in；默认 384 MiB
  arena、978 MiB 空闲显存余量）、route-union 溢出 device 座位借用、WDDM StateImage capture slot
  处理、QSA 陈旧驻留修复。
- **QSA/状态**：状态驱动 QSA 活跃行与 slots/window 默认（Auto/Performance；Stable 关闭；`=0` 退出）、
  经 idle executor 的运行期 QSA/pool/state resize、排队 state-grow 优先、活跃安全 StateImage
  收缩/增长与 WDDM 恢复。
- **控制台**：中文优先模型页、唯一并发窗口、合并的运行资源与缓存卡片、staging 预算/用量分行、
  紧凑 KPI 行、实时热集状态、折叠诊断与动态原因中文化。
- **预测/环**：动态预取区域运行期 resize（P0 后默认关闭）、35B 专家环 H2048 几何修复、
  grouped-H2048 与 ring2 复测结论、V8–V13 接线审计；显式环境覆盖继续 opt-in。
- **发布产物**：`manifest.json`（含 task192）、`SHA256SUMS.txt` 与更新后的控制台文档位于本地
  release 目录，并附加到 [v1.2.1-rtx4090 release](https://github.com/wljmmx/ninfer/releases/tag/v1.2.1-rtx4090)。


## 快速开始

NInfer 支持两种单卡目标：

- **RTX 5090（Blackwell，`sm_120a`）**——64 位 Linux（已验证）与完整格式矩阵，包含 NVFP4
  权重与 NVFP4 KV。
- **RTX 4090（Ada，`sm_89`）**——64 位 Linux 或 Windows（MSVC 2022 及以上）。全部
  groupwise-int 路径原生运行，另有经普通 FP8 张量核 MMA 的 FP8 权重，以及完整的 groupwise
  KV 集合：BF16 / INT8 / FP8 / K8V4，加上秩压缩家族（rk8v4、rk4v4、rk4v4-e8、rk2v4-e8、
  rk4v2-e8）。实测的逐布局表见 docs/zh-CN/kv-cache-and-eviction.md。NVFP4 权重与 NVFP4 KV
  需要 Blackwell 张量核，会以明确错误拒绝；在 RTX 4090 上请加载 groupwise-int 工件。

两种目标都需要支持所选架构的 CUDA 12.8 或更新版本、CMake 3.28 或更新版本、C++20 主机
编译器、Ninja、FFmpeg 开发库（`libavformat`、`libavcodec`、`libavutil`、`libswscale`）以及
`libcurl >= 7.85`。`sm_120a` 的验证开发工具链是 CUDA 13.1；`sm_89` 验证的是 CUDA 13.x。
构建只接受 `CMAKE_CUDA_ARCHITECTURES=89` 或 `120a`（默认 `89`）。

构建产品二进制：

```bash
git clone https://github.com/wljmmx/ninfer.git
cd ninfer

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build -j
```

Linux 上 FFmpeg 与 libcurl 开发包通过 `pkg-config` 解析。Windows 上推荐使用
[vcpkg](https://vcpkg.io) 清单模式与 `x64-windows` 三元组；`vcpkg.json` 固定了依赖集合：

```powershell
cmake -S . -B build-win -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CUDA_ARCHITECTURES=89 `
  -DCMAKE_TOOLCHAIN_FILE=<vcpkg-root>/scripts/buildsystems/vcpkg.cmake `
  -DVCPKG_TARGET_TRIPLET=x64-windows
cmake --build build-win -j
```

也可以显式提供外部 FFmpeg 构建（任何带头文件与导入库的共享 FFmpeg 均可）：

```powershell
cmake ... -DFFMPEG_INCLUDE_DIRS=<ffmpeg>/include `
          -DFFMPEG_LIBRARY_DIRS=<ffmpeg>/lib `
          -DFFMPEG_LIBRARIES="avformat;avcodec;avutil;swscale"
```

测试与基准默认不参与构建。`cmake --preset release` 配置相同的产品构建；`cmake --preset dev`
额外启用测试与基准，并查找 Python 3 解释器。`win-release` / `win-dev` 预设选择 RTX 4090 的
MSVC 布局。两个预设都使用 `build/`（或 `build-win/`），并显式重置构建选项。机器相关的编译器
与 Python 路径应写入被忽略的 `CMakeUserPresets.json`。
详见[构建组织与配置](docs/maintainer/build-system.md)。

没有安装目标；可从源码构建目录直接运行 NInfer。Windows RTX 4090 发布目录
（`R:\infer-a3b-release-20261224-final7`）是打包好的运行时；GitHub release 附
`manifest.json` 与 `SHA256SUMS.txt` 供校验。Python 工具独立于 CMake 运行；独立的 HBM 探测工具有自己的[构建命令](tools/README.md#standalone-hbm-probe)。

用 Hugging Face CLI 下载示例所需工件：

```bash
hf download neroued/Qwen3.8-27B-nvfp4-NInfer \
  qwen3_8_27b_nvfp4.ninfer \
  --local-dir models
```

启动一个带两条执行车道与前缀缓存的长驻文本/智能体服务：

```bash
./build/apps/ninfer-serve models/qwen3_8_27b_nvfp4.ninfer \
  --max-context 240000 \
  --kv-capacity 240000 \
  --max-concurrency 2 \
  --kv-dtype fp8 \
  --device-state-slots 2 \
  --spec mtp --draft-tokens 3 \
  --lm-head-draft \
  --preserve-thinking
```

每个请求有 240,000 token 的逻辑上限。共享的 240,000 token Device KV 池服务常驻请求与保留
前缀。请求随执行推进获取 KV 页；在压力下调度器可以暂停请求并在之后恢复。该配置额外提供两个
Device StateImage，以及默认共享 pinned Host 预算：8 GiB 加八个模型 StateImage，用于保留
状态、KV 与暂停快照。

发送一个 OpenAI 风格请求：

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{"role": "user", "content": "Reply with one short sentence."}],
    "max_tokens": 64
  }'
```

用 32,768 token 分配运行一次性 CLI 请求：

```bash
./build/apps/ninfer models/qwen3_8_27b_nvfp4.ninfer \
  --prompt "Explain prefill and decode, then give a concise conclusion." \
  --max-context 32768 \
  --max-new 8192 \
  --kv-dtype fp8 \
  --spec mtp --draft-tokens 3 \
  --lm-head-draft
```

回答内容写入 stdout。人类可读的启动/运行诊断，以及 CLI 自有的推理、计时、吞吐、内存与
投机解码报告写入 stderr；推理内容与结果报告保持无前缀的产品输出。在终端上，权重物化使用
一行临时进度条，随后是紧凑的 Engine-ready 摘要。重定向的 stderr 收到持续可读的进度，不含
终端控制序列。用 `--log-level debug` 获取完整启动细节。选项与本地输入错误仍保持直接命令
诊断。结构化图像/视频输入使用 `--messages FILE` 与 `--vision`；见 [CLI 指南](docs/cli.md)
与[已提交示例](examples/cli/)。

## 资源感知的长上下文复用

可复用检查点把 KV 与精确 token 前沿处的完整续写状态组合在一起。引擎保留已完成的会话端点
与稳定的输入边界，供多轮与智能体复用。未激活的检查点共享 Device 与 pinned Host 容量；
压力下先回收保留资源，再暂停常驻请求。被暂停的请求从快照恢复，或重放已提交 token 重建状态。

算法见[资源调度与上下文缓存](docs/maintainer/resource-scheduling-and-context-cache.md)；
[Serve TTFT 基准](tools/bench/ttft/)覆盖公共 HTTP 下的热复用、Host 恢复、逐出、共享前缀、
调度边界与多模态加载。

## 性能

已发布测量基于 RTX 5090。[性能索引](docs/performance.md)链接到逐模型运行记录与
[测量规则](docs/performance/methodology.md)。下表摘自这些详细结果。Qwen3.8 使用 FP8 E4M3
row-256 KV；Qwen3.6 使用 INT8 group-64 KV。

### 并发 MTP3 解码

饱和解码使用 CUDA Graphs、MTP3，每个活跃请求一次 8,192 token 生成。吞吐按实际解码 batch
等于配置并发的完整区间内的聚合已提交解码 token 计算。验收覆盖完整请求波次；这些速率是稳态
解码（tok/s）。

| 模型配置 | C=1 tok/s / 接受率 | C=2 tok/s / 接受率 | C=4 tok/s / 接受率 | C=8 tok/s / 接受率 |
|---|---:|---:|---:|---:|
| [Qwen3.6-27B](docs/performance/qwen3.6-27b.md#decode-saturation) `groupwise-int` | 185.8 / 68.2% | 247.0 / 69.0% | 309.5 / 68.4% | 535.0 / 68.3% |
| [Qwen3.6-27B](docs/performance/qwen3.6-27b.md#decode-saturation) `nvfp4` | 202.4 / 69.3% | 399.7 / 71.4% | 699.7 / 69.3% | 1,146.9 / 68.6% |
| [Qwen3.6-35B-A3B](docs/performance/qwen3.6-35b-a3b.md#decode-saturation) `groupwise-int` | 642.5 / 68.6% | 907.2 / 66.3% | 1,213.5 / 69.6% | 1,380.7 / 68.0% |
| [Qwen3.8-27B](docs/performance/qwen3.8-27b.md#decode-saturation) `groupwise-int` | 136.5 / 44.4% | 253.3 / 45.2% | 398.1 / 46.1% | 582.4 / 46.4% |
| [Qwen3.8-27B](docs/performance/qwen3.8-27b.md#decode-saturation) `nvfp4` | 147.7 / 46.2% | 291.0 / 48.7% | 522.2 / 45.8% | 922.4 / 46.1% |

### 单请求服务

串行服务语料使用 CUDA Graphs、1,024 token 预填充块与五个固定种子（预热后）。下表为每个已
发布配置保留一个短预填充、一个极端预填充与一个结构化输出 MTP3 点；完整上下文与场景矩阵
从下方各模型链接。

| 模型配置 | 7,680 token 预填充 | 260,096 token 预填充 | 结构化 MTP3 解码 |
|---|---:|---:|---:|
| [Qwen3.6-35B-A3B](docs/performance/qwen3.6-35b-a3b.md#single-request-speculative-decode) `groupwise-int` | 17,705.4 tok/s | 5,247.0 tok/s | 779.6 tok/s |
| [Qwen3.6-27B](docs/performance/qwen3.6-27b.md#single-request-speculative-decode) `groupwise-int` | 3,218.1 tok/s | 1,614.8 tok/s | 193.0 tok/s |
| [Qwen3.6-27B](docs/performance/qwen3.6-27b.md#single-request-speculative-decode) `nvfp4` | 11,191.5 tok/s | 2,510.6 tok/s | 252.2 tok/s |
| [Qwen3.8-27B](docs/performance/qwen3.8-27b.md#single-request-speculative-decode) `groupwise-int` | 3,331.9 tok/s | 2,139.4 tok/s | 214.7 tok/s |
| [Qwen3.8-27B](docs/performance/qwen3.8-27b.md#single-request-speculative-decode) `nvfp4` | 12,819.1 tok/s | 4,016.4 tok/s | 231.7 tok/s |

### RTX 4090（sm_89）基线

使用发布二进制（`R:\infer-a3b-release-20261224-final7\infer_bench.exe`）与 `R:\model` 工件，在单张 24 GB RTX 4090、
Windows 11、桌面共享该卡的条件下测量。Qwen3.8-27B 运行 MTP7/MTP4；Qwen3.6-35B-A3B 运行
自己的 DFlash 草稿模型。MoE 行把专家池固定在 19,456 MiB（全驻留）：自动曲线池会让部分专家
落到 CPU，实测单轮离散度可达 3.3 倍。DFlash 行达不到这个固定值——DFlash 的 KV 预留是 431 MiB，
无草稿时为 177 MiB，因此同一固定值实际解析为 18,685 MiB，仍有 423/10,240 个专家留在 host
层；表下的段落把这部分与草稿自身的开销分开。35B 列另有无投机的 8,192 token 点，便于对照有无
草稿 pass 的预填充与解码。

| `ninfer_bench` 用例 | Qwen3.8-27B | Qwen3.6-35B-A3B |
|---|---:|---:|
| `pp512`（INT8 KV，chunk 1024） | 预填充 2,531 tok/s | 预填充 8,671 tok/s |
| `pp2048` | 预填充 3,233 tok/s | 预填充 11,499 tok/s |
| `pp4096` | 预填充 3,215 tok/s | 预填充 11,434 tok/s |
| `pp32768+tg128`（spec 7，rk4v4-e8） | 2,643 / 232.1 tok/s（接受率 100%，长度 8.00） | 未测 ¹ |
| `pp2048+tg128`（spec 7，INT8 KV） | 3,309 / 223.8（接受率 88.0%，长度 7.11） | 2,225 / 522.8（接受率 88.0%，长度 7.11） |
| `pp2048+tg128`（MTP7，INT8 KV） | 3,309 / 223.8 | 5,315 / 471.1（接受率 88.0%） |
| `pp2048+tg128`（spec 7，rk4v4-e8） | 3,112 / 188.5（接受率 82.6%，长度 6.74） | 2,270 / 546.6（接受率 88.0%，长度 7.11） |
| `pp8192+tg128`（无投机，INT8 KV） | — | 12,377 / 236.1 |
| `pp8192+tg128`（无投机，rk4v4-e8） | — | 12,141 / 234.6 |
| `pp32768+tg128`（无投机，rk4v4-e8） | — | 724.5 / 45.4 |
| `tg128`（spec 4，rk4v4-e8） | 解码 65.1（接受率 23.0%，长度 1.91） | 解码 234.6（接受率 18.0%，长度 1.72） |
| `tg128`（无投机，INT8 KV） | 解码 45.7 | 解码 248.7 |

¹ 27B 行是长上下文参考；35B 的 32k 点按无投机实测（724.5 / 45.4），其 DFlash 变体不发布：
草稿把池挤出全驻留，同一命令实测在 40–2,910 tok/s 之间漂移。

35B 列有两个需要直说的性质。**DFlash 自身的预填充开销很小，表里那 4.6 倍是驻留问题，不是草稿。**
草稿的 context append（特征投影 + 六层 context K/V 投影 + key RMSNorm + RoPE + 草稿 KV append）
在 1,024 token 的块上实测 1.14 ms 与 0.99 ms，而目标块是 88–94 ms，即 1.2–1.4%；目标侧的特征
拷贝再加 0.2–0.4 ms。那 4.6 倍的来源是：DFlash 多出 528 MiB 草稿权重与 254 MiB 草稿 KV，在 24 GB
卡上这 782 MiB 超过了无草稿方案本来只剩 151 MiB 的余量（19,200 MiB 全驻留点之上），于是 423/10,240
个专家落到 host 层，每个路由到它们的层在那一块上走 split 路径。在**同一个池**（18,406 MiB，423 个
未驻留）下实测：无投机 1,731.6 tok/s，DFlash 1,849.0 tok/s——草稿在噪声内，表里的 2,225 tok/s
就是同一池状态。DFlash 仍在解码端收回（88% 接受率下 522–547 tok/s，无投机为 236–249），这才是
它的正当理由。此外 MoE 预填充随驻留程度变化：同一二进制在自动曲线池下 2k/4k 只测得 374–632 tok/s，
因为每层都有一部分落在 CPU 半边。

**35B 上的 MTP 也实测了，第一次的结论是"更差"——但差在 slot 宽度，不在草稿。** MTP 头多出第 41 个
专家 bank，其单专家 3.25 MiB，40 个主 bank 是 1.875 MiB；池原先把**所有** slot 按最宽 bank 计价，
于是需求 33.2 GiB 而卡只给 18.8 GiB，10,496 个专家只有 5,740 个驻留，实测 76 预填充 / 64 解码。
现在只要宽度确实分歧（相差四分之一以上；40 bank 的既有工件仍走扁平布局，其已记录的困惑度字节不变），
池就按每个 bank 自己的步长计价；设备端把 slot 号换算成地址的路径改用该 bank 的 stride 与 bias，
不再是单一步长相乘。驻留升到 10,344/10,496，同一命令实测 **5,315 预填充 / 471 解码**（接受率 88%）
——预填充比旧布局快 70 倍，解码仍略逊于 DFlash 的 522，因为草稿的驻留账单更小。

完整记录、命令行、逐布局精度表与上下文天花板流程：
[Qwen3.8-27B 基线](docs/performance/rtx-4090-sm89-baseline.md) ·
[Qwen3.6-35B-A3B 基线](docs/performance/rtx-4090-sm89-baseline-35b-a3b.md)。

解码受权重带宽约束，KV 布局对它影响小于 7%；布局选择本质是容量与精度的权衡。逐布局 PPL、
每 token 字节数与两种天花板流程见上述两个基线页。

## 评测

能力分数通过 NInfer 的 OpenAI 兼容服务路由测量，开启思考、MTP3 与 EvalScope 1.9.0
（0-shot，规则评分，每题一个样本）：

| 模型配置 | AIME 2025 | AIME 2026 | GPQA-Diamond | ERQA | RealWorldQA |
|---|---:|---:|---:|---:|---:|
| [Qwen3.6-27B groupwise-int](model-cards/Qwen3.6-27B-NInfer/README.md) | 86.67% | 93.33% | 86.87% | — | — |
| [Qwen3.6-27B NVFP4](model-cards/Qwen3.6-27B-nvfp4-NInfer/README.md) | 93.33% | 93.33% | 84.34% | — | — |
| [Qwen3.6-35B-A3B groupwise-int](model-cards/Qwen3.6-35B-A3B-NInfer/README.md) | 90.00% | 90.00% | 85.35% | — | — |
| [Qwen3.8-27B groupwise-int](model-cards/Qwen3.8-27B-NInfer/README.md) | 96.67% | 96.67% | 87.37% | 66.25% | 82.22% |
| [Qwen3.8-27B NVFP4](model-cards/Qwen3.8-27B-nvfp4-NInfer/README.md) | 96.67% | 96.67% | 90.40% | 66.25% | 83.53% |

Qwen3.6 各行使用温度 0.6 与 presence penalty 1.0；Qwen3.8 各行使用温度 1.0 与
presence penalty 0.0。多模态评测使用 `--vision` 与 81,920 token 上下文上限。文本评测使用
262,144 token，Qwen3.8-27B NVFP4 例外（252,928 token，以适配 RTX 5090 减去权重后的空间）。
每题一个样本；模型卡包含正确/总数与评测说明。

## 启动说明

GPU 驻留由进程启动时固定。`--spec` 选择投机解码驻留，`--vision` 独立选择视觉驻留。
Qwen3.6-35B-A3B DFlash 可与 Vision 组合；它加速多模态预填充之后的生成文本解码，而不是
视觉编码本身。

## Docker

在装有 NVIDIA Container Toolkit 的主机上构建运行时镜像：

```bash
docker build --tag ninfer:local .
```

挂载下载的模型并运行相同的示例服务配置：

```bash
docker run --rm \
  --gpus '"device=0"' \
  --publish 8080:8080 \
  --volume "$PWD/models:/models:ro" \
  ninfer:local \
  ninfer-serve /models/qwen3_8_27b_nvfp4.ninfer \
  --host 0.0.0.0 \
  --max-context 240000 \
  --kv-capacity 240000 \
  --max-concurrency 2 \
  --kv-dtype fp8 \
  --device-state-slots 2 \
  --spec mtp --draft-tokens 3 \
  --lm-head-draft \
  --preserve-thinking
```

## 能力与边界

官方工件提供以下能力，可选组件在启动时启用：

- 带思考与非思考提示模式的文本生成；
- 图像、多图、视频与混合多模态消息；
- 分块预填充、精确 batch CUDA Graph 解码，以及启动期固定批大小的批量解码；
- 草稿窗口一至五的 MTP 投机解码；
- BF16、INT8、FP8、NVFP4 与 K8V4 KV 存储；
- 离线因果困惑度评分；
- 私有与共享的精确前缀复用，带 Device/Host 状态与 KV 保留；
- 模型感知的采样默认值与显式采样器覆盖；
- OpenAI Responses Core、OpenAI Chat Completions 与 Anthropic Messages，包含流式、工具、
  本地响应状态、token 计数与用量记账。

35B-A3B 目标额外支持 DFlash：文本与图像/视频 Vision 提示下草稿窗口一至十五。带 DFlash2
伴生权重的 Qwen3.8-27B 工件支持 `--spec dflash2 --draft-tokens 7`，走同一 Text/Vision
Engine 路径，草稿数 1..15，提案头可选完整或优化版本。Qwen4-35B-A3B q4native 工件把
DFlash2 与 MTP 合在同一个逻辑工件里（两个 part 文件）；推荐 `--spec dflash2 --draft-tokens 7`
（支持 1..15；RTX 4090 live-like 服务实际使用 12 个 draft token），并走同一套控制器/热集/R2 路径。

产品边界保持刻意小：

- 每个 Engine 一张 RTX 5090 或 RTX 4090 与一个常驻模型；
- 一至八条常驻执行车道，带边界 FIFO 入口；
- 资源压力抢占，配合快照或 token 重放恢复；
- 无优先级/QoS、权重卸载、多 GPU 或分布式服务；
- 活跃请求与保留前缀共享一个启动期固定的 KV 池；
- 模型架构与格式/形状组合使用显式实现的原生路径；
- 解析出的工具调用返回给客户端；NInfer 不执行工具；
- 树内 C++ 头文件不作为已安装 SDK 分发。

`--max-context` 是每条序列的逻辑上限。`--kv-capacity` 决定活跃请求与保留前缀共享的
Main Text KV 池大小；`auto` 在启动期按权重之后剩余的内存解析最大合法容量，并保留 1 GiB
规划余量。显式容量在进程生命周期内固定。

## 文档

- [文档索引](docs/README.md)
- [CLI](docs/cli.md)
- [HTTP 服务](docs/serving.md)
- [性能](docs/performance.md)
- [RTX 4090 基线 — Qwen3.8-27B](docs/performance/rtx-4090-sm89-baseline.md)
- [RTX 4090 基线 — Qwen3.6-35B-A3B](docs/performance/rtx-4090-sm89-baseline-35b-a3b.md)
- [困惑度评测](docs/perplexity.md)
- [权重转换与自定义配方](docs/weight-conversion.md)
- [资源调度与上下文缓存](docs/maintainer/resource-scheduling-and-context-cache.md)
- [控制台与控制工作区](tools/console/README.md)
- [P0 动态预取长稳报告](docs/maintainer/p0-dynamic-prefetch-soak-2026-12-28.md)
- [v1.2.1-rtx4090 发布](https://github.com/wljmmx/ninfer/releases/tag/v1.2.1-rtx4090)
- [Serve TTFT 基准](tools/bench/ttft/)
- [CLI 示例](examples/cli/)
- [中文说明：KV 缓存与显存](docs/zh-CN/kv-cache-and-eviction.md)
- [中文说明：RTX 4090 发布说明](docs/zh-CN/release-notes-v1.0.0-rtx4090.md)
- [贡献指南](CONTRIBUTING.md)

运行相关 `--help` 获取当前选项契约。

## 支持

NInfer 是个人兴趣项目。如果你觉得它有用并希望支持其持续开发，可以
[在 Ko-fi 上支持本项目](https://ko-fi.com/neroued)。

支持完全自愿，不是购买或投资，不附带财务回报、承诺的服务或功能，也不包含项目决策权。
项目方向、优先级、技术选型与发布节奏仍由维护者独立决定。

## 许可

NInfer 以 [Apache License 2.0](LICENSE) 许可发布。

已发布工件派生自 [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B)、
[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)、
[Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)、
[Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) 与
[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)。Qwen3.6-27B NVFP4
工件还使用来自
[rdtand/Qwen3.6-27B-PrismaSCOUT-Blackwell-NVFP4-BF16-vllm](https://huggingface.co/rdtand/Qwen3.6-27B-PrismaSCOUT-Blackwell-NVFP4-BF16-vllm)
的固定打包权重。Qwen3.8-27B NVFP4 工件还使用来自
[unsloth/Qwen3.8-27B-NVFP4](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4) 的固定
混合 FP8/NVFP4 权重。Qwen4-35B-A3B 工件由 Unsloth 的 `Qwen4-35B-A3B-UD-Q4_K_XL` GGUF 转换
与 RadixArk DFlash2 draft pack（`RadixArk/Qwen4-35B-A3B-Dflash2`）构成。这些源仓库以
Apache-2.0 分发。内置依赖在 `third_party/` 下保留各自的许可证文件。
