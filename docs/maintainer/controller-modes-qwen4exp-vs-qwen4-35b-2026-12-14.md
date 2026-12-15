# 控制器三档（auto / performance / stable）在 qwen4exp 与 qwen4_35b_a3b 上的调控计划（2026-12-14）

范围说明：
- `qwen4exp` 按 `tools/gate3.ps1` / `apply_family_decode_defaults` 的口径取 **Qwen3.8-Flash-Next IQ3_XXS v6**
  （`R:\model\qwen3_8_flash_next_iq3xxs\qwen3_8_flash_next_iq3xxs_v6.ninfer`，`Architecture::Qwen4Exp`）。
  注：`docs/maintainer/qwen4-35b-strata-port-audit.md` §283 曾把它写作“27B dense / qwen3_8_27b_v3”，
  那是另一条 `dense27b` 线（架构 `Qwen3_5ForCausalLM`），不是 gate3 的 `qwen4exp`。
- `qwen4_35b_a3b` 指 `R:\model\qwen4_35b_a3b\qwen4_35b_a3b.ninfer`（precision，GGML 专家，`Architecture::Qwen4_35B`）；
  其 q4native 变体（`R:\model\qwen4_35b_a3b_q4native\...`）在差异处单独列出。当前 11438 上运行的正是 q4native。
- 本轮未另起引擎（11438 已有 serve 在跑、24 GB 卡/主机内存不能安全再起一个）；表中“实测”均注明来源，
  其余为代码路径（`src/core/controller_mode.h`、`src/core/capacity_bet.h`、`src/models/common/text_arch/execution/expert_path_control.h`、
  `src/runtime/engine/engine_core.h`、`src/runtime/engine/model_instance.cpp`）与既有日志口径。

> **2026-12-14 21:xx 修订（优先于下文旧描述）**：§1 表与 §3.1/§3.2 的 stable 旧描述（“关 KV tiering / KV 全 Device /
> 拒绝启动”）已过时。stable 现为 **host-backed**：`kv_host_tiering=true`、`device_state_images=2`（其余 StateImage 走
> Host 副本）、`all_device_images=false`，容量下注仍 KV-first（专家池拿剩余并走 host tier）；实测 precision 262k/c=4
> 可启动（startup 15.4 s、warmup 3.9 s、p27 4.3 s）。显式 `--controller-mode auto` 修复见 §6.2；q4native 长 prompt
> 超时（VRAM 超订/WDDM 换页）见 §6.3。指标表以 §6.1 为准。

## 1. 三档共享策略（与模型无关）

| 维度 | auto | performance | stable |
|---|---|---|---|
| KV host tiering（`kv_host_tiering`） | 开 | 开 | **关**：KV 必须全 Device，装不下就拒绝启动 |
| 物理 Device StateImage | 8（按 logical 截断） | 4 | 全部 logical（`all_device_images`，c=4 时 8 张、c=8 时 16 张、c=1 时 2 张） |
| prefill/decode 交错 | `MixedBatch`（仅记录） | `MixedBatchAggressive`（仅记录） | `SerialDecodeFirst`（仅记录） |
| decode 轮/每 prefill 轮（`decode_turns_per_prefill`） | 3 | 8 | 1 |
| 容量下注（`capacity_bet`） | 证据优先（miss 高→专家优先；p99 高→KV 优先；否则结构规则：池≥usable floor 才给 KV 目标，否则按比例 C） | 专家优先（pool 先拿，KV 拿剩余；`resident_kv_leg`=默认开时合法） | KV 优先（KV 先拿，pool 拿剩余，允许不足一窗） |
| 目标函数 λ(p99) / λ(miss) | 0.5 / 1.0 | 0.1 / 2.0 | 2.0 / 1.0（延迟权重 4×） |
| 并发执行器（串行/并行） | 32 层同意；tps<0.97×基线回退并 park | 32 层同意；tps<0.95×基线回退（容忍 5% 代价） | **只降不升**：static<80 且有 lanes 时第 1 个同意层即串行；禁止上升；跳过回退校验 |
| prefetch 执行器 | usefulness>0 即开；可 park | 同 auto，且 park 后空闲 8×32 层会重新探索 | usefulness≥0.10 才开，否则关；不重新探索 |
| expert pool 慢速拨盘 | 开，周期 60 s 窗口 | 开，周期 30 s | **禁用**（池保持初值，日志 `stable:disabled`） |
| KV 页慢速拨盘 | 开 | 开，周期减半 | **禁用**（KV 保持边界，日志 `stable:disabled`） |
| freeze（`ModeBundle.freeze`） | 保持初始策略（`NINFER_EXPERT_FREEZE`） | **禁用**：`freeze_after=0`，放置跟随路由 | 保持初始策略 |

补充：
- `prefill_decode_order` 目前只在策略结构里被记录/打印，**调度循环尚未按它分支**；已接线的是 P0-7
  `decode_turns_per_prefill`：每 pass 仍只跑 1 个 decode round，它只决定“decode 有等待时，prefill 轮多久放行一次”
  （3/8/1）。纯 decode 或纯 prefill 负载下三档无差别，差异只在混合负载。
- `capacity_bet` 的 A/B/C：A=专家全驻留、KV 让位；B=KV 优先；C=两边各让一点。默认 `resident_kv_leg` 由
  `NINFER_KV_PAGE_IN` 控制（默认开）。启动时没有实测信号，auto 走结构规则；运行中有 miss/p99 证据后可改变下注。
- 启动期决定（不会因运行中切档回滚）：KV host tiering、物理 StateImage 数、初始容量切分（pool/KV 字节）；
  运行期决定（`POST /control/mode` 立即生效）：并发执行器、prefetch 执行器、pool/KV 拨盘、freeze、decode/prefill 配额
  （`policy_controller().mode` 被更新；`mode_live` 置真）。

## 2. 两个模型的输入差异（控制器看到的东西）

| 项 | qwen4exp（Flash-Next IQ3_XXS v6） | qwen4_35b_a3b（precision） | q4native 变体（当前运行） |
|---|---|---|---|
| 架构/家族 | Qwen4ExpForCausalLM → Qwen4Exp | Qwen4ExpForCausalLM → Qwen4_35B | 同 Qwen4_35B |
| 层数（linear/indexed） | 48（36/12） | 40（30/10） | 40（30/10） |
| hidden / experts / top-k | 2560 / 512 / 10 | 2048 / 256 / 8 | 同 precision |
| 输出头 | 248320×2560 q5_g64，398 MiB | 248320×2048 q5_g64，318 MiB | 同 precision |
| PLE 表 | 320,001,536×160 `ggml_iq4_nl`，**27,466 MiB** | 160,003,584×128 `ggml_iq4_nl`，10,987 MiB | 同 precision |
| 专家矩阵（bank） | 48×3=144 banks / **73,728** 矩阵；IQ3/IQ2/IQ4 混合 GGML | 30,720 矩阵（q4_k 48 + q5_k 48 + q6_k 24） | 原生 groupwise int8：q4_g64×80 + q5_g64×40（设备常驻，无 host expert tier） |
| artifact | 70.59 GiB / 3 卷；**text-only**（无 vision/mtp/dflash2） | 38.25 GB（35.63 GiB）/ 2 卷；text+vision+mtp+dflash2 | 35.32 GB（32.89 GiB）/ 2 卷；text+vision+mtp+dflash2 |
| profile / 静态座 | `expert-profile.bin` 294,912 B → auto 静态座 | `expert-profile.bin` 122,880 B → auto 静态座 | **目录无 profile** → 日志 `profile not found - dynamic placement` |
| 家族默认（两者相同） | static placement、mapped host tier、window graph、19000 MiB expert budget、startup headroom 1024 MiB、upload turns 8、MoE row block 64、host-leg prefill/host freeze/grouped MMA16（GGML 专家） | 同左 | 同左（但非 GGML 专家，不设 host-leg prefill；c>1 时另有并发默认，见下） |
| 投机/视觉 | 无 MTP/DFlash2/vision 组件（`--spec` 不可用） | MTP+DFlash2+vision；`--lm-head-draft` 目前被丢弃（无 `text.proposal`）；DFlash2 用全量头 | 同 precision；spec 启用时 graph capture 被禁用 |

记录值（用于感知量级，随内存/pin allowance 变）：
- qwen4exp：host arena **32,018 MiB** / **49,024** host static seats / 144 banks；设备池 24,704 槽（较早 15–17 GB 预算时期）；
  19,000 MiB 预算下 pool 约 17.5–18.2 GiB（记录 18,223 MiB @ headroom 256）；`cold_range=0`（73,728 全覆盖）。
- 35B precision：静态座 host 计划 ask **26,973 MiB**；WSL/LMCache 运行时按 pin allowance 自动缩容到 **18,754 MiB**
  （routed 2,997 MiB、aux read-ahead 2,437 MiB）；早期 19,000 MiB 预算下记录 `[plan] device cap=20,197 MiB、
  expert_pool=17,019 MiB、kv_pages=2,154 MiB`、8 StateImage 共 515,244,032 B、tiering=1；host static seats 28,944 /
  unslotted 1,776（trim 前口径）。LMCache/WSL 占用主机内存时，专家冷 miss/流式比例会变高，这是 35B 与 qwen4exp 最直观的
  运行差异（qwen4exp 的主机 ask 更大 32 GB，trim 后冷专家更多）。
- 48 层/36 linear/12 indexed 的 qwen4exp 单张 StateImage 大于 35B（40/30/10）；同样 8/4/全量档位下自动多占约 0.1–0.2 GiB
  （按几何比例估算，未另起 v6 引擎实测）。

## 3. 三档在两模型上的实际计划

### 3.1 qwen4exp（Flash-Next v6）

- **auto（默认）**：KV tiering 开 + 8 张 StateImage（c=4 时；c=1 截断为 2）；容量结构下注（证据不足时 KV 目标需给专家池留
  usable floor，通常落到 C 或 B）；decode:prefill 放行比 3:1；并发 3% 回退；prefetch 探索；池/KV 拨盘 60 s；freeze 保持
  （家族默认 host freeze=1/静态座与 mapped alias 生效）。host 专家 tier 32 GB 量级，静态座 49k；PLE 27.5 GB 走 PLE 自身
  驻留路径（host/磁盘，不占设备池）。
- **performance**：4 张 StateImage（比 auto 省 ~0.3 GiB 设备）；专家优先下注（专家池先拿）；decode:prefill 8:1；并发允许
  5% 代价；prefetch park 后重新探索；池/KV 拨盘更快；**freeze 禁用**（专家放置跟随路由，不再静态冻结）；适合突发 decode。
  对 qwen4exp（专家 ask 巨大、host tier 大）风险是专家 miss/冷启动更依赖路由局部性，且失去 freeze 后 host 前缀不稳定。
- **stable**：**关 KV tiering**、全部 logical StateImage（c=4 时 8、c=8 时 16）；KV 优先下注；decode:prefill 1:1；
  并发只降不升（static<80 立刻串行）；prefetch 只认 usefulness≥0.10；池/KV 拨盘禁用（池/KV 保持启动初值）；freeze 保持。
  代价：无 KV 溢出时 262,144 上下文 + 24 GB 卡大概率拒绝启动；即使中等上下文，专家 host tier 仍在（stable 只关 KV 层，
  不关专家 host tier），所以 qwen4exp 的 32 GB host 专家 ask 仍存在。适合可预测的短/中上下文、低并发。
- 另：qwen4exp（GGML 专家）不会触发 q4native 的“默认 performance”规则；不传 `--controller-mode` 时默认 auto。

### 3.2 qwen4_35b_a3b（precision，GGML 专家）

- **auto（默认）**：同 3.1 的 auto；35B 层数少、StateImage 小（记录 64,405,504 B/张）、host ask 小（27 GB→trim 后 ~18.8 GB），
  24 GB 卡上余量相对 qwen4exp 大；c=8 记录：8 张 StateImage/515 MB、tiering=1、host_kv_budget ~25.6 GB；
  `[plan] device cap=20,197 MiB、expert_pool=17,019 MiB、kv_pages=2,154 MiB`。支持 MTP/DFlash2/vision；
  spec 下（precision 流式专家本来就跳过 capture）；无 spec c=1 保留 window graph。
- **performance**：同 3.1 的 4 张 StateImage、专家优先、8:1、5% 回退、freeze 禁用、拨盘加速；对 35B 同样把更多
  device 预算给专家池、减少 KV 驻留，适合 decode 突发/投机；DFlash2 用全量头（与上游 RTX 5090 配置 `proposal_head=full` 一致）。
- **stable**：关 KV tiering + 全 logical StateImage + KV 优先 + 1:1 + 只降不升 + 拨盘禁用 + freeze 保持；262,144 上下文下
  同样大几率拒绝启动（KV 全驻留 + 专家 host tier），中小上下文可用；专家 host tier 仍在，但不再有 KV 分层。
- 当前 `--lm-head-draft`：35B 产物无 `text.proposal`，控制台会丢弃该 flag（见 §303/§304）；MTP/DFlash2 用全量输出头。

### 3.3 q4native 变体与“auto 被 performance 顶掉”的现状（重要）

- 家族默认对 **非 GGML 专家（q4native）且 `max_concurrency>1` 且启用 context cache** 的情况，会以
  `set_env_default("NINFER_CONTROLLER_MODE", "performance")` 预设 **performance**（注释：“An explicit --controller-mode or
  NINFER_CONTROLLER_MODE still wins”）。
- 但 `generation_service.cpp:1496` 只在 `controller_mode != "auto"` 时调用 `set_controller_mode_initial(...)`；
  显式 `--controller-mode auto` 与“未指定”的默认值无法区分，**会被跳过**。于是 q4native c>1 + context cache 时：
  - `--controller-mode auto` → 实际运行 **performance**（本次 20:14:30 启动的 11438 就是如此：命令含 `--controller-mode auto`，
    日志却是 `[ctl] controller mode: performance (initial from NINFER_CONTROLLER_MODE)`）；
  - `--controller-mode stable|performance` → 生效；
  - 设环境变量 `NINFER_CONTROLLER_MODE=auto` → 生效（`set_env_default` 不覆盖已存在 env）。
- 当前运行实例（pid 12532，q4native，262144，c=4，rk4v4，dflash2 draft 12，vision）实际日志：
  `[defaults] profile not found - dynamic placement`（q4native 目录没有 `expert-profile.bin`，走动态放置；常驻专家本身不需要
  host 静态座）；`[ctl] controller mode: performance`；`anchor_slots=4`、`state_image_bytes=74,891,264`、
  `state_images=299,565,056`（=4 张，performance 档）、`maximum=18,725 pages`、`tiering=1`、
  `host_kv_budget=23,205,171,200 B`、`kv dial attached at 1510 page(s) (floor 378)`、`[graph] disabled: speculative decoding`。
  即：**页面显示/命令写的 auto 并未生效，当前是 4 张 StateImage + 专家优先 + decode:prefill 8:1 + freeze 禁用**。
- 若想真正以 auto 跑 q4native：启动前设 `NINFER_CONTROLLER_MODE=auto`，或修代码让显式 `--controller-mode auto` 也能被识别；
  `--controller-mode stable` 可用来强制 KV 全驻留（262k 下会拒绝启动，属预期）。

## 4. 相关差异清单（速查）

1. **模式差异**：auto=平衡/证据下注/8 图/3:1/3% 回退；performance=专家优先/4 图/8:1/5% 回退/freeze 禁用/拨盘加速/prefetch 重探；
   stable=无 KV tiering/全 logical 图/KV 优先/1:1/只降不升/拨盘禁用/prefetch≥10%。
2. **模型差异**：qwen4exp 48 层/512 专家/73,728 矩阵/PLE 27.5 GB/70.6 GiB/仅 text/无 spec+vision/无 profile 强制 performance 规则；
   35B precision 40 层/256 专家/30,720 矩阵/PLE 11 GB/38.25 GB（35.63 GiB）/含 vision+mtp+dflash2/profile 静态座/默认 auto；
   q4native 非 GGML 专家常驻 + 无 host expert tier + 无 profile（动态放置）+ c>1 默认 performance。
3. **可行性差异**：262k 上下文 + 24 GB 下，qwen4exp/35B 的 auto/performance 依赖 KV tiering；stable 关 tiering 会拒绝。
4. **启动 vs 运行**：切档只改运行期策略（并发/prefetch/拨盘/freeze/decode 配额）；StateImage 数、KV tiering、初始容量下注
   在启动时决定，运行中切档不会重新分配。
5. **当前实例**：q4native `--controller-mode auto` 实际 performance（见 3.3），需要 env 或代码修正。

## 5. 建议的后续修复（待用户选择）

- 修 `--controller-mode auto` 被跳过：让选项区分“显式 auto”与“未指定”（如 `options.h` 默认空串，未指定时让家族默认/env
  决定；显式 `auto` 走 `set_controller_mode_initial`），或家族默认只在没有显式 mode 时设 performance；补一条 serve/CLI 测试。
- （上游吸收 P0）`chat_template_kwargs.reasoning_effort="off"` → None（`translate.cpp:129-141`，2 行+测试）。
- （上游吸收 P0/P1）`--proposal-head full|optimized` 别名 + full-vocab Q4 proposal head 转换链（GGUF packer 生成 `text.proposal`）。
- （可选）把 `expert-profile.bin` 放到 q4native 目录，仅在需要 host 静态座回退时启用；常驻路径非必需。

## 6. 2026-12-14 21:xx 修订：stable host-backed、显式 auto 修复、q4native 长 prompt 超时

### 6.1 stable 新策略（覆盖 §1 表旧行）

| 维度 | 新 stable |
|---|---|
| KV host tiering | **开**（KV 页可分层到 Host，通过 page-in 读回） |
| 物理 Device StateImage | **2**（其余 logical StateImage 走 Host 副本；`all_device_images=false`） |
| decode:prefill | 1:1（仍为 `SerialDecodeFirst` / `decode_turns_per_prefill=1`） |
| 容量下注 | **KV-first**（KV 先拿目标，专家池拿剩余并走 host tier；两条腿都可溢到 Host） |
| 并发/预取/拨盘/freeze | 只降不升、prefetch≥0.10、池/KV 拨盘禁用、freeze 保持（不变） |

目的：不再因“KV 必须全 Device”而拒绝启动，尽量让专家与 KV 走 Host/分层，同时保留低并发/只降不升/1:1 的可预测性。
实测：
- precision 262k/c=4：`--controller-mode stable` 启动成功，startup 15.4 s、warmup 3.9 s、p27 4.3 s；
  `[plan] capacity choice=B(kv-first) | expert_pool_mb=10716 | kv_pages_mb=8137 | host tier 24,133 MiB |
  static seats 14,671/120 banks`。
- q4native 262k/c=4：`anchor_slots=2`、KV 2,275 页，可启动并服务 p27，但 warmup 1m16.8 s（该产物 20.1 GiB 常驻权重
  在 262k/24 GB 上的边缘问题，见 6.3；stable 只能允许分层，不能消除常驻权重）。
- q4native 短/中 prompt：`--controller-mode auto` 修复后 warmup ~19.7 s、p27 1.4 s（KV 1,890 页）。

### 6.2 显式 `--controller-mode auto` 修复

`LaunchOptions::controller_mode` 默认由 `"auto"` 改为空串（未指定）；`generation_service` 对非空值（含 `auto`）都调用
`set_controller_mode_initial`。q4native c>1+context cache 未显式指定时仍由 family defaults 默认 performance；显式
`auto` 现在生效。实测日志：`[ctl] controller mode: auto (initial from the command line)`，`anchor_slots=4`、
KV 1,890 页、p27 1.4 s（此前同命令实际是 performance + 1,510 页）。

### 6.3 q4native 长 prompt 超时 = 24 GB VRAM 超订（WDDM 换页），非调度器故障

20:14:30 控制台日志：req#2（prompt 93,978）`materializing 1` 59 s；req#4（90,406）预填首 chunk 后
`[hang] no scheduling pass for 20.4 s | phase=prefill step`；req#5 `[hang] ... 320.4 s`；全部 HTTP 499。
挂起时 GPU 3%/显存 6.5 GiB/51 W（进程仍在，权重已被 WDDM 换出）。q4native `weights 20.1 GiB` + `runtime 1.92 GiB`
+ 桌面/WSL/LMCache 已在 24 GB 边缘；KV 仅 1,510/18,725 页（8.1%）驻留，6.4 GiB 在 Host；`free 3.42 GiB` 是规划口径。
复现：同 artifact 8k 上下文 warmup 775 ms、16k >60 s；262k 下 p27/p695/p4119 可完成，p20k 卡死；chunk 4096→2048
后 warmup 7.3 s、p20k/90k 以 ~409 tok/s 推进（host 185–200% + GPU 交替，90k 约 7 min，客户端仍会超时）；
bench 小上下文 pp4096 9,043 tok/s、decode 187.6 tok/s；precision 262k/c=4 的 90k prompt 可完成（out64 57.6 s、
out1024 71.4 s）。

代码保护（`model_instance.cpp` family defaults）：
- q4native（`!ggml_expert_banks`）且 c>1：prefill chunk 一律 ≤2048（`NINFER_ALLOW_BIG_PREFILL_CHUNK=1` 可覆盖）；
- 同条件下 auto 物理 StateImage 8→4（`NINFER_STATE_IMAGE_DEVICE_SLOTS` 可覆盖；stable 仍 2）。
建议：262k/长 prompt 用 precision；q4native 用于短/中上下文（或降 `--max-context`/并发/关不用的 vision/spec）。

## 7. 2026-12-14 22:xx 更新：proposal head 已落地

两条 35B 产物现在都带 full-vocab Q4 proposal head（`text.proposal={"domain":"full"}`；`proposal/head`
[248320,2048] q4_g64 A16Only，用 `--proposal-head optimized` 或 legacy `--lm-head-draft` 选择；默认
`--proposal-head full` 用全量头）。因此 §2.2 表中“`--lm-head-draft` 目前被丢弃（无 text.proposal）”
已过时：precision 的 MTP k=3/5/7 接受率从 full 的 37.85/18.07/12.99% 提升到 **39.66/22.22/16.02%**；
q4native 上 optimized 与 full 基本持平（35.33/21.71/15.60 vs 34.95/22.87/16.50%），建议 q4native
继续用 full；DFlash2 pack-native 读全量头，full/optimized 接受率完全相同，保持 full。
控制台现在提供 `--proposal-head full|optimized`；无 `--spec` 或无 `text.proposal` 时自动丢弃 optimized
并写 note。另：q4native 的投机 greedy 输出与 no-spec 在 24 token 内不全逐位（full/optimized 都如此），
precision 逐位一致；见台账 §307.4。stable/auto/24GB 保护仍按 §6。

## 8. 2026-12-14 23:xx：控制器自动选线与 fill-aware 共享 KV

- **长 prompt（≥20k/direct max_context≥20480）自动走 precision**：console auto-line 把 q4native
  启动自动改到 sibling precision（写出 note），短上下文仍 q4native；precision 长上下文自动去 spec
  （verify batch 在 streamed experts 上乘 host fill）。这取代了之前“operator 按 prompt 长度手动
  选 precision/q4native”的说明。
- **shared KV auto 不再按 c×max_context 全预留**：第一 lane 全 max_context，每个额外 lane 32k
  agent 预算 + 8/7 prefix 储备；c4/262k → 411,968 tokens/6,437 pages、pool 15,128MiB。max_context
  ≤32k 不变；显式 --kv-capacity 仍可到 c×max_context；超共享上限的聚合 context 排队不丢。
- **page-in tri-state 统一**：model_instance/decoder_state 与 sequence/startup 都默认 on
  （NINFER_KV_PAGE_IN=0 或 NINFER_KV_NO_PAGE_IN=1 关）；capacity bet 现在真的打印并采用 A/B
  实测传输账单，precision c4/262k 选 B(kv-first)。
- 实测：precision c4/262k auto no-spec：p90k TTFT 21.1s/total 23.0s (64 out)，prefill 4.28k tok/s、
  decode 35.9 tok/s；4×20k 并发 24.7s 全完；4×90k 84.1s 全完（360k live tokens）。旧：q4native
  c4/262k 是 WDDM overcommit（23,977/24,564 MiB，warmup 6.5–130s/chunk，`addressed_missing=0`），
  precision+DFlash2 p90k decode 4–8 tok/s。详见台账 §308、release notes round 15。
- q4native 直连 c4/262k 仍是 resident-evict 配置，无安全 headroom；控制器/console 长上下文会换
  precision；direct CLI 请显式用 precision + `--spec none`（或 console）。

## 9. 2026-12-15 10:xx：native e2 路线落地

- Qwen4 有了 Qwen3.6 式 e2 产物：`R:\model\qwen4_35b_a3b_e2\qwen4_35b_a3b_e2.ninfer`（35,600,954,112 B，
  SHA `c1722bc0fe41ed386e23a022fe75e985919c6f502980beb3e27a4f051b700a3c`，30,720 per-expert 主专家，
  native q4_g64 gate/up + q5_g64 down，31,831 objects）。
- 引擎：Qwen4 family defaults 对 per-expert e2 **跳过**（static placement/pivot/mapped alias 仅
  `ggml_expert_banks`；`NINFER_STATIC_PLACEMENT=0` 真正 off）；Q5_G64 split CPU 半边已补；e2 不再需
  `NINFER_FAMILY_DEFAULTS=0`/`NINFER_HOST_FREEZE=1`；推荐 chunk 4096。24-id 与 precision 逐位一致，
  PPL 1.175366 vs 1.175399。
- 控制器：console auto-line 长上下文（`max_context>=20480`）优先 sibling `_e2.ninfer`（q4native/precision
  启动都先找 e2，找不到 fallback precision）；短上下文仍旧 q4native；长上下文自动去 spec。
- c4/262k 实测 native e2 vs precision：p27 2.49s vs 3.33s；p90k 19.0s vs 23.0s（TTFT 17.9 vs 21.1）；
  4×p20k 64out 19.9s vs 24.7s；4×p90k 16out 55.9s vs 84.1s；p5k 3.36s vs 1.83s（precision 仅在此短中段
  prefill 更快）。e2 startup ~35–38s、warmup ~5.5–6s；MTP3 p27 2.56s/117 ≈ no-spec；DFlash2 6.14s/83。

## 10. 2026-12-15 11:xx：真实长上下文复测，native e2 退回显式实验路线

真实 wikitext+zhwiki c=4/262k（auto KV, no-spec, chunk 4096）：混合 QA（20/45/64/86k tokens）e2 wall
355.6s vs precision **79.4s**；4×~84k/128 out e2 wall **509.7s**、TTFT 8m11–8m26、prefill
~640 tok/s aggregate，precision wall **124.2s**、TTFT 1m52–1m54、prefill 2.75–2.95k tok/s aggregate。
e2 decode 33.8–40.5 tok/s/lane 快于 precision 12.8–13.0，但 prefill 慢 4.3×，正常输出长度下 total
更慢。e2 稳定完成（GPU峰 23,860/24,564MiB、idle 70s 存活），但性能不可用。

原因：真实 4096-token chunk 路由几乎所有专家，e2 host complement ~35% 走 CPU split（q5 down 通用
BF16），~819 tok/s aggregate；synthetic `"hello "` 只路由热专家留在 GPU，之前 5k tok/s 是路由复用
假象。**console 长上下文 auto-line 已改回 `q4native -> precision`**；e2 显式启动仍可用且 auto-chunk
4096；放弃 e2 作为默认，直到补 CPU split 快路/线程或 host-leg 并用真实长文复测（见新文档
`qwen4-native-e2-real-long-context-validation.md`）。precision 4×84k total ~2m4，是当前推荐。

