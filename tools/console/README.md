# Local console

The single-machine operations front end for `ninfer-serve`: pick a model, start and stop the
engine, and read what the engine, LMCache and the GPU publish.

```bat
console.cmd                          :: engine defaults to http://127.0.0.1:11438
console.cmd http://127.0.0.1:9908    :: another serve instance
python lmcache_console.py --models-root D:\models
```

Then open **http://127.0.0.1:8099/**. Keep the window open; Ctrl+C stops it.

## Launching from the page

The page has no hard-coded model. It lists `.ninfer` files under the configured models roots
(`--models-root`, default `R:\model` and the release's own `..\model`), and asks this server to
start one. **选择目录…** opens the host's own folder picker, so a model that lives anywhere on
the machine can be reached: the chosen directory is added to the roots for this session, and a
directory holding exactly one `.ninfer` selects that file straight away.

| Route | Does |
|---|---|
| `GET /api/models.json?dir=<abs path>` | one level of directories and `.ninfer` files under a root |
| `POST /api/dialog/folder` | opens the host folder picker (`initial`), adds the result as a root |
| `POST /api/launch` | `{model, port, max_context, max_concurrency, prefill_chunk, kv_dtype, extra, console_env}` |
| `POST /api/launch/stop` | terminates the engine this server started |
| `GET /api/launch/status.json` | pid, uptime, the exact command line, and the log tail |

The picker is a native Windows dialog owned by the server process, which is why the console has to
run in an interactive desktop session. A browser cannot supply this: its directory chooser hands
back a sandboxed name, never the host path the engine needs.

The server parses every field, range-checks it, refuses a model outside the roots, and spawns
`ninfer-serve.exe` without a shell, so a value from the page can never become a command. One
child at a time: a second engine on the same GPU would corrupt every number the page reports.
A POST from another origin is refused; only this page may start a process.

## Optional standalone DSV41 sidecar

The page can also manage an optional **Strata DSV41** sidecar.  It is deliberately
separate from `ninfer-serve` (do not merge the engine into ninfer-serve) and is
never auto-started: when it is not started, none of its routes probe, spawn or
change the ninfer launcher, LMCache or GPU collectors.  `--dsv41-disable`
removes the capability entirely and makes the card read “已禁用”.

| Route | Does |
|---|---|
| `GET /api/dsv41/status.json` | enabled/running/pid/uptime/health/log tail plus the form defaults |
| `POST /api/dsv41/start` | validates and starts one sidecar (body below) |
| `POST /api/dsv41/stop` | sends Ctrl+Break to the console-created process group, waits, then falls back to `taskkill /T /F` |

Start body: `python`, `app_dir`, `exe`, `model`, `engram`, `port`,
`max_context`, `parallel`, `dspark`, `dspark_path`, `vision`, `mmproj_path`,
`guard`.  Defaults: port `18441`, **max_context `32768`**, **parallel `1`**,
DSpark/vision off, guard on.  DSpark/mmproj paths are auto-discovered beside
the selected model when empty; Engram is required (auto-discovered too).  The
sidecar always binds `127.0.0.1`.  The page refuses to start it while the
console-managed ninfer-serve is running, and `/api/launch` refuses while the
DSV41 sidecar is running (one GPU-resident engine at a time; this mutual
exclusion does not apply to `--dsv41-disable`).  The guard wraps the service
with the same safe floors as `tools/memory_guard.py` (6/8 GiB host,
128 MiB VRAM, 40 GiB RSS, 65 GiB tree commit) and disables the one-shot
timeout (`--timeout-sec 0`) for a daemon.

CLI defaults: `--dsv41-python`, `--dsv41-app`, `--dsv41-exe`, `--dsv41-model`,
`--dsv41-engram`, `--dsv41-dspark`, `--dsv41-mmproj`, `--dsv41-cuda-bin`,
`--dsv41-port`, `--dsv41-context`, `--dsv41-parallel`.  In a release console,
put the service package at `<console>\..\apps\strata-dsv41-service` or pass
`--dsv41-app`; the interpreter needs the service's `requirements.txt`
(`regex`, `jinja2`, `pillow`; `psutil` for the guard).

Tests: `python tools\console\test_dsv41_sidecar.py` (uses a stdlib fake
service, no GPU/engine) plus `test_console_env.py`, `test_console_loop.mjs`,
`test_console_control_state.mjs`.
Task-110 implementation/real-smoke evidence:
[dsv41-task110-console-sidecar.md](../../docs/maintainer/dsv41-task110-console-sidecar.md).

## Why it is a server and not a page

`lmcache_console.py` exists because LMCache's metrics endpoint sends no CORS headers, so a page
opened from `file://` cannot read it. Serving the page and the metrics from one origin removes
the need for a CORS exception, and lets the same origin carry the rest:

| Route | Source |
|---|---|
| `/api/lmcache.json` | LMCache Prometheus metrics, parsed into named fields |
| `/api/gpu.json` | NVML telemetry (power/clocks/temperature/fan/PCIe), sampled on a side thread |
| `/api/engine.json` | the engine's `/monitor/info|snapshot|events`, 1 Hz, one event subscription |
| `POST /api/control/{mode,freeze,loop,hot_set}` | forwarded verbatim to the engine's `/control/*` |

All of it is control-path only: it never touches a CUDA context, so it cannot move kernel timing,
PPL or the hash gates.

## 模型页信息架构（中文优先的 UI 优化）

模型页按“能不能接活 → 现在快不快 → 有没有堵车 → 热集/资源是否健康 → 原始诊断”组织，
不再把 16 张同权卡片和约 50 行引擎键名平铺在一页：

1. **实例状态条**：模型/实例选择、服务状态、控制模式（请求模式 → 生效模式；未确认时标明
   “启动初值”）、端口/运行时长。监控代理在线与引擎可服务分开表达；引擎未就绪时
   `/health`/状态机异常会触发首屏红色告警条（`i-health-alert`），不再只藏在小号“未就绪”标签里。
2. **4 个核心 KPI**（`#instTopGrid`，`grid g4`）：`Decode`（30s avg）、`Prefill`（30s avg）、
   `TTFT`（P50/P99 + Prefix hit）、`Concurrency`（running / configured + avail/waiting/prefill/decode）。
   顶部这一行按用户要求保持简洁英文；显存余量不再是独立 KPI，已并入运行资源卡的 `显存余量`
   行（`i-rt-free`，低于 978 MiB 或 WDDM 压力时数值标黄），WDDM 状态仍在同一卡展示。
   Decode/Prefill 的固定 130/620 归一化伪进度条已移除，只保留真实序列 sparkline。
3. **性能趋势与运行资源同排**（`#perfResourceGrid`）：左为紧凑双 Y 轴生成/预填充吞吐图
   （220px），中为 `动态资源 / 并发槽位`，右为 `缓存与 KV`，三卡等高对齐；<=1180px 时
   吞吐图独占一行、两张资源卡两列；<=760px 全部单列。其余旧序列
   （upload/cover/prefetch/publish/spill/capt/miss 已停报）不再污染“更多曲线”，该图默认折叠，
   仅保留真实上报的首字延迟 TTFT。
4. **运行资源与缓存（单一窗口）**：顶部 `Concurrency` 是唯一并发/排队窗口；`iRuntimeCard` 已合并
   原 `cacheKvCard`，不再有“动态资源 / 并发槽位”第二窗口，也不再重复 running/prefill/decode、
   available/C 等并发字段。卡内上半部展示 State 基础席位、专家池、QSA 流槽位/窗口、显存余量、
   WDDM 状态；下半部 KV 设备/KV 主机/LMCache L1 用标签左、数值右的紧凑行（LMCache L1 标为
   “内存缓存”并显示使用率）；旧 ExpertStream 指标收进折叠说明。
5. **热集与预取摘要**（`#hotSetSummaryCard`，中文摘要层）：热集运行中/已关闭/未上报、
   阶段、画像种子/自适应、覆盖率/基线/置信度、本轮换座/预算/延期/保护、当前 State 席位/
   来源/运行峰值、轮次/候选/淘汰；预取区域、预测源、pred_ring、expert_ring、
   device-admit/ring2 的自动决策、区域/计划/命中与中文原因；Host staging 状态、暂存区/
   峰值、预算/显存保留/已暂存/拒绝。摘要头部显示 `热集数据 HH:MM:SS · 实时`（控制面失败/
   超过 5 秒未更新时显示滞后/不可用）；底部 `h-kpi-gate` 明确说明当前是空闲可推进热集轮次，
   还是“有 N 个请求进行中（路由采样 X）；热集轮次只在空闲边界推进，数值暂时不变属正常”。
   控制面使用独立的 1 Hz 轮询（`setInterval(refreshLoopState, 1000)`，同时与引擎轮询共用
   in-flight guard，避免重叠请求）。`last_action=no-swap` 显示为“无需换座”。
6. **策略与控制器**：生效策略（模式、并发 C、冻结策略、加速路径 DFlash2/草稿 tokens、
   CUDA Graph）为整行单卡；温区四段/控制器判据等旧架构诊断收进高级诊断的“策略诊断”折叠卡。
7. **高级诊断**：策略诊断、`ctrlStateCard` 与 `strataCard` 均为默认折叠的 `<details>`，仍原样展示
   recipe / hot_set / WDDM / Strata / staging 的引擎键名与运行期热集写控件，稳定 DOM id 不变，
   便于对照 API 与排查。
8. **状态与空值语义**：`auto-off` 表示控制器判定关闭（不是故障）；`未上报` 表示源缺失；
   `—` 表示单字段无值；`0` 是已测到的零。`hit_rate=-1`（暂无命中样本）显示为“—/暂无样本”，
   不再误显示为 `-100.0%`。`last_switch_ms`/`last_action_ms` 原值只在诊断层出现，摘要展示
   人类可读的最近动作与轮耗时。

新增的摘要元素（`h-kpi-*`、`h-dec-*`、`h-staging-*`、`i-kpi-*`、`i-rt-free`、`i-health-alert`）全部只读
引擎自报，不在控制台本地估算。`tools/console/test_console_control_state.mjs` 覆盖中文摘要、
折叠结构、点击/写入契约与 `hit_rate=-1` 回归。支持 `?tab=inst#inst` 直接打开模型页便于
截图与排查。

### 预测 / 预取 / 环的自动判定口径

- **覆盖率 100% 的含义**：`coverage` 是当前实际座位集合对最新路由/热度分布的加权覆盖率，
  不是硬编码值；`baseline_coverage` 是安装当前 profile 时的覆盖率，`route_samples` 是样本量。
  它与选座共用同一份路由热度表（同源），表示“当前热度是否已被当前座位覆盖”，不等同于在
  独立留出样本上的在线命中率；在线命中/未命中另由预取 `hits/routes` 与运行时未命中计数器观测。
  live 实测 `baseline_coverage=63.2%`，经 R2 的 64 次专家换入后当前覆盖率为 100%，
  表示当前采样窗口内所有路由都命中热集，因此没有冷路由可预测；流量分布改变时会重新下降。
- **预取区域（P0 后默认关闭自动试探；显式 opt-in）**：**2026-12-28 P0 长稳后，自动预取
  试探与构造期自动 carve 都默认关闭**。默认运行（不设 `NINFER_PREFETCH_DYNAMIC`）下
  `region=0`、`decision=auto-off`，`reason` 为
  `automatic prefetch trials disabled after P0 soak (0.70% hit, negative net benefit); ...`；
  页面已中文化为“自动预取试探已在 P0 标定后关闭（实测命中率 0.70%、净收益为负）”。
  显式 `NINFER_PREFETCH_SLOTS=N` / `NINFER_PREFETCH_MODE` / `PRED_RING` / `PREFETCH_SIGNAL` /
  `PREFETCH_PREDICT` 覆盖仍优先执行，不受该门控影响；`NINFER_PREFETCH_DYNAMIC=1` 仅用于重新
  打开自动 carve + 空闲 R2 轮次动态 enable/resize 的实验（现为 opt-in）。
  - P0 实测（live-like q4native、C8、DFlash2 k12、short/medium/long/xlong 混合突发 + 空闲）：
    默认 off/dyn 各 144 请求、强制无 swap off/dyn 各 112 请求、滞回 45 请求，请求层全部 HTTP 200。
    默认两臂 18 cycles 的 R2 全是 swap 轮，region 全程 0；强制无 swap（`NINFER_HEAT_SWAP_BUDGET=0`
    + fallback 下限 0.4）时动态开 `0→31` 槽/bank（pool 134 的 23%，cold_ema 0.2445、lanes=8），
    实测命中率最高 **0.70%**（12.86M routes），coverage **0.7794→0.6954**；唯一完整 region=31
    周期配对 wall 26.27→26.88s（更慢）；释放由 rate-sized=0 触发（hit 0.7029% 高于 0.5%），
    并触发 **34 次 `[pivot] refused: installed partition lost`** 与 speculative 图转 eager。
    因此 P2：自动试探默认关闭，不进入 P1，也不调低 5% 冷份额门槛。
  - 保留的实验能力（需 `NINFER_PREFETCH_DYNAMIC=1`）：开启需连续 2 个空闲轮次 `cold_now ≥ 0.05`；
    尺寸按实际观察到的并发峰值 lanes（不是配置 C 上限）和 `decide_prefetch_slots` 计算，上限 pool/4；
    增长先从 free list 拿座位，不足时只驱逐新 top-held keep 集之外的 resident；静态 host 座位同步
    replan + materialize。关闭为覆盖恢复（`cold_now < 0.02` 连续 3 个空闲轮次）或 `hit_rate < 0.5%`
    且 `routes ≥ 4096`（1 个空闲轮次即释放，并 backoff 8 轮）；rate-sized 到 0 时也记录
    `rate-sized to 0 slots...` 原因并设置 backoff 8。**已知遗留**：释放 replan 后的 pivot refused
    尚未修复；低命中 1 轮释放 + backoff 8 的完整闭环在 P0 中未观测到（hit 先降到 0.4787% 但
    region=1 未在后续观测轮释放）。详细报告见
    `docs/maintainer/p0-dynamic-prefetch-soak-2026-12-28.md`。
  - 历史 V8/V12 与 V10：V10-48/49 已把预取 form/device placement 接通；V10 D-10 实测“把预取区调大”
    8 槽命中 1.44%、16 槽 1.69%，却分别占 1440/2880 MiB（需覆盖冷读 66%），因此判死。必须
    按证据小额试探、低命中立即关，而不是常开大区域；阈值/命中率均来自实测。
- **专家环（`NINFER_EXPERT_RING`）**：35B ring 路径原先用硬编码 H2560 构造分组表，而 35B
  hidden=2048；已改为按 `shape_kind(routed)` 选择 H2048。live-like serve 配置下 A/B
  （`NINFER_GGML_GROUPED_H2048=1`，ring on/off）输出完全一致，诊断日志确认
  `streaming ring enabled: shape=H2048 ... columns=4096`。但 35B grouped-H2048 路径本身仍是
  opt-in 且未做性能验收，所以专家环继续默认关闭，显式
  `NINFER_EXPERT_RING=1 NINFER_GGML_GROUPED_H2048=1` 才启用。
  2026-12-28 复测补充：live 的 `qwen4_35b_a3b_abliterated_q4native` expert 格式为
  `q4_g64_fp16`/`q5_g64_fp16`，走 `q4_q5_h2048_i512_e256_k8`（native 核），
  `NINFER_GGML_GROUPED_H2048` 对它不生效（live-like A/B 输出逐位一致、`[ring-probe]` 为 0 次）。
  真正 GGML 编码的 precision 35B（`qwen4_35b_a3b.ninfer`：ggml_q4_k/ggml_q5_k）默认 recipe
  通过 `NINFER_HOST_LEG_PREFILL=1` 自动设置 `NINFER_GGML_GROUPED=1`（f16-MMA grouped prefill），
  该分支在 `row_block_applies` 之前返回，所以 grouped-H2048 也不参与默认服务。强制
  `NINFER_FAMILY_DEFAULTS=0` 使 2560 次 prompt 调用实际走 grouped-H2048（off 0 次 / on 2560 次）后，
  真实多轮对话 309~22,820 tokens 的测量为：short −3.4%/−15.4%、medium −2.5%/−3.8%、
  long +0.6%/−1.2%、xlong +2.2%（单次，prompt tok/s），7 个会话中 5 个贪心输出改变；且该强制
  配置的 224–319 tok/s 远低于默认 precision recipe 的 2.3–4.5k tok/s。结论：不默认开启，
  保持 opt-in 实验开关；详见 `.temp/policy-audit/ROUND4_REPORT.md`。
- **ring2（`NINFER_RING2`）**：两层 VRAM ring 已接在 ExpertStream 的第三寻址腿
  （`ring_view_on_`），并非“未接线”；它需要固定的主机补集和较大 VRAM 环，历史测量未取得
  稳定净收益且成本高，因此默认关闭，`NINFER_RING2=1` 作为显式实验开关。2026-12-28 复测：
  - live 35B q4native（`q4_g64/q5_g64`，120 banks）用 live 同配置 + `NINFER_RING2=1`：启动日志
    `[ring2] no geometry: 0 contiguous runs for 120 banks - ring off`（`tier fill` 13680 rows 已跑，
    环未分配），此 artifact 上 ring2 无法启用。
  - precision 35B（GGML ggml_q4_k/q5_k）几何通过：171.5 MiB 环、120 banks 偏移表、`ring view PASS`、
    `stream: the third leg is wired`、`tier fill: 4604 rows`。但默认 recipe + `NINFER_RING2=1`
    实测使 VRAM 余量仅 42.7 MiB，触发 WDDM 压力（free=0.0 MiB）并把专家池从 17440 缩到
    16887 MiB、`[pivot] bank=0 refused`；真实对话 short 从 465–688 掉到 123/20.8 prompt tok/s
    （17.8/29.0 s），medium 从 2533.6 掉到 21.1 prompt tok/s（2.9 s → 160.5 s），decode 从
    72.6 掉到 6.4 tok/s；long/xlong 因退化严重中止。历史文档（v12 ledger 291/292、v13 handoff
    370–446 vs 804.6 tok/s、qsa-redesign 的 leafdev `no geometry`）只可作背景，旧数字已过时；
    当前实测支持继续默认关闭，`NINFER_RING2=1` 仅作显式实验，需先修好 ring 的显存预算/装机路径。

### 历史 V8–V13 设计在当前代码的接线状态（2026-12-28 审计）

- 原始设计在 `H:\TeleAgentWorks\35b-moe-plan-v8.html`（§2/§6/§13.2/§14）；V9
  （`35b-moe-plan-v9.html`）T007/T008/T159 是对表，V10（`35b-moe-plan-v10.html`）§8/V10-43..56、
  D-10..12 是预取/KV 增量，V11 只讲 QSA/Strata；V12/V13 是执行台账。
- **三级流水**（SSD→RAM→VRAM，分区不是副本）：`host_expert_residency.h` + `ExpertCache` 的
  router→host tier→artifact 路径已接线，是 host-tier 配方的默认架构；v13 §10 的 R1“池索引驻留”
  （把 ring2 的 `[0, ring_first)` 永久预载）仍未做，ring2 仍实验关。
- **SLRU 50/50**：只在 fused `ExpertStream::ensure()`（`expert_stream.cpp` 约 8136-8380）有实现；
  35B 三分支走 `ensure_split()`，没有 SLRU。fused 里 `auto_slru_` 默认 true，但 `lanes_seen_`
  只采 `tokens ≤ 8`，DFlash2 verify 宽度 13..104 不入样；且固定 profile 使 `frozen_=true`，
  `if (frozen_) ... else if (slru_active)` 根本不进 SLRU；`tier_plan.h` 的 `slru_band_mb` 恒 0；
  PLE 是 8-way LRU，不是 SLRU。另发现 SLRU seeding 的 protected 计数未同步（counter 可能下溢）。
- **固定 S/D 温区四段**（S 冻结条带、D 共享工作集、C second-chance、P read-ahead，v8 §14）：
  `host_expert_residency.h` 有实现，但 `expert_stream.cpp` 只在 `!split_banks_` 安装 static
  quota；三分支 `freeze_split()` 只冻结池放置、不安装 S 条带（日志明说单 quota 无法匹配三 run
  的不同补集）。second-chance 仅 `NINFER_HOST_FREEZE` 时默认 160/bank，否则 0（v8 Q53 实测约
  −1%，无正收益）；live q4native 不设 HOST_FREEZE，故 S/D/C/P 都不在 live 生效。
- **device-admit ring / staging**：`configure_ring()` 全树无调用者；ring 槽仅
  `NINFER_RING_DEVICE_ADMIT` 显式 opt-in 时构造期预留；staging 预算只是启动 headroom，
  没有独立 staging 缓存。结论：不是“全没接线”，但 live 35B split 路径只实际使用三级 host-tier
  + 池 + 动态预取；SLRU、S/D 温区、ring2 都需要先移植/修复到 split 路径才能用于 live。

## Control state, recipe, hot-set and WDDM (the "控制器 / 配方 / Hot-set / WDDM" card)

The card is rendered from `GET /api/control/state` (a verbatim proxy of the engine's
`/control/state`, refreshed once per second). It shows what the engine self-reports:

* **Recipe**: `enabled/applied`, `variant`, `family_policy`, `profile`, startup→active mode,
  concurrency / max_context / prefill_chunk, `auto_safe`, loop runtime/capture flags,
  `restart_required`, the live lane quantum / decode turns / order / freeze fields, and the
  full `startup_env_defaults` map.
* **Hot-set state machine** (`recipe.hot_set`): `phase` (bootstrap / learning / profiled /
  fallback_dynamic / fixed / off), `policy`, `adaptive`, `fallback`, variant/bucket/KV/mode,
  `coverage`, `baseline_coverage`, `confidence`, `low_windows`, `generation`, `switches`,
  `route_samples`, `last_switch_ms`, `profile`, `key`, `reason`, `pending`, `pending_action`,
  `applied`, `profiles` (discovered explicit-profile names), `env_locked`, `env_lock_reason`.
* **Strata R1/R2 heat policy** (`recipe.hot_set.strata`): `enabled`/`mode` (`round-boundary`,
   `fixed-profile`, `off`)/`reason`, config (`admit_margin`, `min_heat`, `cooldown_rounds`,
   `swap_budget`, `decay`, `prompt_weight`, `prompt_max_add`), `state_lanes`/`running_peak`/
   `lanes_source` (swap budget follows the current dynamic StateImage seat count; the running
   peak is only the fallback when no elastic state store exists), heat table (`round`, `heat_cells`,
   `heat_total`), each round's funnel (`candidates`, `victims`, `swaps_total`, `swaps_last`,
   `swap_budget_last`, `deferred`, `cooldown_protected`, `saturated`, `fallback`,
   `fallback_reason`), `prompt_warm` (`enabled` default false, `samples`, `layers`, `applied`),
   and the reused infrastructure + controller-decision snapshot:
   - `prefetch`: `region_slots_per_bank`, `lanes`, `routes`/`hits`/`hit_rate`, plus the controller
     decision (`decision` = auto-on/auto-off/env-override, `reason`, `cold_share_estimate`,
     `source` = prev/residual/off with `source_decision`/`source_reason`) and the runtime plan
     (`plan_armed`, `plan_slots_per_bank`, `plan_cutoff_layers`, `plan_delta_per_layer`,
     `plan_lanes`, `plan_reason`), which is recomputed every layer from the current dynamic
     StateImage lane count and the measured/estimated cold share.
   - `ring`: `pred_ring_armed`/`ring_slots`/`depth`, plus `pred_ring_decision`/`_reason`,
     `expert_ring_decision`/`_reason`, `device_admit_ring_decision`/`_reason`,
     `ring2_decision`/`_reason`. Experimental rings stay auto-off with their correctness/cost reason;
     environment variables remain explicit overrides.
   - `upload`: `pool_mib`/`uploads`/`fill_ahead_outstanding`/`async_upload`.
   - `last_action`, `last_action_ms`, `last_round_ms`.
* **Prefill host staging** (`recipe.hot_set.staging`): `env` (off/on/auto), `enabled`,
   `status` (disabled/active/refused/budget-denied), `reason`, persistent arena bytes/MiB and
   peak, cumulative staged bytes/experts/layers/copies, `refused`, `budget_denied`, last layer
   bytes/experts, and the process-wide `budget_mib` / `reserve_mib` safety-valve limits.
* **Loop**: persistent `mode`, current `active_passes`, `bypass`, capacity `max_passes` /
  `passes`, startup `default_passes` and the currently selectable `available_passes`. Startup
  auto-fit is visible through a reduced `max_passes` / filtered `available_passes` (the
  control endpoint has no separate auto-fit field). A per-request `loop_passes` (1..max_passes)
  is an API request-body field handled by the serve layer for that one request and restored
  afterwards; this console only sets the persistent mode (auto/off/tN) and never submits
  generation requests itself.
* **WDDM governor**: `enabled`, `active`, `free_mib`, `pool_shrinks`, plus the controller's
  requested vs effective mode, `live` / `mode_live`, `sequence` and `detail`. When WDDM pressure
  is active the effective mode can differ from the requested mode; the header buttons now follow
  `requested_mode` and the card shows both.

### Throughput observability (task62 / task63)

`/api/engine.json` rate fields are service-interval **wall** averages: idle, prefill wait and other
requests are in the denominator. The console labels them explicitly and never mixes them with a
single request's active-work speed.

* Top aggregate decode / prefill cards show **30 s wall avg incl. idle** as the primary number;
  the sub-line shows 15 s, the legacy 5 s window, **5 s band = 1 s min–max** (not a confidence
  interval) and the cumulative wall average. Until the 30 s window fills, the 30 s series falls
  back to 15 s then 5 s.
* The chart has separate series and labels: **decode/prefill 30 s wall avg** (default) and
  **decode/prefill 5 s wall avg** (selectable); the 5 s band shading is the 1 s min–max.
  `rate.basis=service_interval_wall`, `rate.idle_included=true`, `rolling_15s`, `rolling_30s`
  and `cumulative` are shown from the API payload.
* The "最近完成请求" line uses `request_completed.details`: prefill active =
  `computed_prefill_tokens / prefill_seconds`; decode active =
  `max(completion_tokens - 1, 0) / decode_seconds` (the first output token belongs to prefill).
  It shows prompt/output tokens, TTFT and total wall from the same event.

### Runtime hot-set controls (POST /api/control/hot_set)

The state card has real runtime controls, proxied at `/api/control/hot_set` to the engine's
`POST /control/hot_set`. The worker parks the request and applies it at the next idle boundary;
it never switches mid-request. The response returns the engine's own `{ok, accepted, queued,
applied, detail, hot_set}`, and the card shows `pending`, `pending_action`, `applied`, `reason`,
`generation`, `switches` and the updated `hot_set`.

| control | POST body | meaning |
|---|---|---|
| Adaptive on / off | `{"adaptive":true|false}` | stop / resume automatic hot-set learning and re-selection |
| Policy auto / off | `{"policy":"auto"|"off"}` | resume auto policy or freeze the current placement (no auto changes) |
| relearn | `{"action":"relearn"}` | reset route counts and return phase to learning, keeping current seats |
| reprofile | `{"action":"reprofile"}` | rebuild the hot set from current counts / enable static seats |
| fallback dynamic | `{"action":"fallback"}` | disable static seats and return to dynamic placement |
| explicit profile | `{"profile":"<name from hot_set.profiles>"}` | load that profile's rows, replan seats, preload, repivot, recapture |
| clear explicit profile | `{"profile":""}` | clear the explicit profile back to the auto controller path |

If startup env fixes the choice, `hot_set.env_locked=true` and the response is 409 with
`env_lock_reason`; all runtime buttons and the profile select are disabled and the lock is
shown. Invalid values are 400/409 from the engine and shown verbatim; a failed write never
pretends success. The API is served by the generation engine; whether adaptive hot-set is active
for a particular artifact is what `recipe.hot_set` (`variant`, `policy`, `phase`, `profiles`)
reports. A valid write can leave the state unchanged when that artifact has no adaptive seats.

### Current graph, vision, MTP and memory-tier behavior (task57/58/60/64/65/95/98/102/111/112; audit task63)

* **CUDA Graph is the engine's decision.** The console never auto-adds `--no-cuda-graph` for any
  context or concurrency; the checkbox is an explicit operator pass-through only. The state area
  reads `/monitor/info.configuration["engine.cuda_graph"]` (the earlier "未发布" placeholder was
  stale). The opt-in **tuned q4native 262k/C4 preset enables the MTP verify+accept graph only
  when `--spec mtp`** (9 keys: `NINFER_SPEC_GRAPH`, `NINFER_CPU_DOORBELL`,
  `NINFER_CPU_DOORBELL_GRAPH`, `NINFER_POOL_ADMIT`, `NINFER_POOL_SEAT`, `NINFER_POOL_UPLOAD`,
  `NINFER_AHEAD_BARRIER`, `NINFER_SKIP_DRAFT_AHEAD`, `NINFER_PUBLISH_FILL_WINDOW`). The engine
  still logs `[spec-graph] ... EXPERIMENTAL`; untuned runs, other models and DFlash2 keep eager
  target/spec decode (`engine.cuda_graph=false`, `[graph] disabled: speculative decoding (...)
  runs the draft path eagerly`). **DFlash2 has a separate draft-only pack-block CUDA graph
  that is ON by default for every normal DFlash2 run since task112** (`normalize_engine_options`
  + all controller recipe modes; log `[pack-graph] captured seq=... rows=16` for k12, `rows=8`
  for k6); `NINFER_DFLASH2_PACK_GRAPH=0` is the debug opt-out. The tuned console DFlash2 recipe
  records `=1` explicitly and an explicit operator `=0` still wins. After a vision pool replan
  graphs stay eager until restart.
  The state area also reads `speculative.backend` and labels the two scopes explicitly
  (task122): a DFlash2 `engine.cuda_graph=false` is **whole-step target/spec eager** while the
  separate pack-block draft graph stays default-on; for MTP the spec verify+accept graph is
  marked experimental and points at the old tuned preset + `NINFER_SPEC_GRAPH=1`. A bare
  `off` no longer implies there is no CUDA graph in the process.
* **Vision weights are host-resident by default** and are promoted to device on the first image
  request (singleflight, no promotion for text-only requests). The startup log shows
  `[vision] host-resident weights: ... device upload deferred to first image request`; the first
  image logs `[vision] promoted host-resident weights to device: ... resident for reuse`.
* **First-image reclaim (task60):** before that upload the engine logs one `[vision-reclaim]`
  state — either `... -> no shrink` when free memory already meets the guard, or
  `... -> shrink expert pool A -> B MiB` (replanning static host seats / graph recapture) followed
  by `... -> upload allowed`; if the guard still cannot make room, the request is refused
  (HTTP 503) at request level and the worker remains alive for text. `[vision-reclaim]` is a
  memory-protection log, not a measurement of an error or a promise to shrink when not needed.
  Task111 makes the resident-vision plan preflight the deferred upload need + free floor and
  take the host-expert fallback when no pool can be shrunk; shared-slot pool shrinks prune stale
  required keys, refresh the per-bank capacity hint and drop old residency before the static-seat
  replan. Vision pool replans keep decode eager because recapturing the replanned graph families
  faults. Do not treat an old "free=439" 503 or binding hang as expected: those were task111
  blockers, fixed in final6.
* **MTP + vision is supported.** Verified with MTP draft + vision: both image answers are
  `White`; the 120-bank reclaim profile is accepted before the MTP extension to 123 banks and
  static host seats are replanned after a shrink.
* **Vision-span checkpoint reuse is re-enabled by default (task65).** The task64 media-span
  refusal is now an explicit opt-out: `NINFER_VISION_PREFIX_REUSE=0` refuses checkpoints whose
  frontier includes vision tokens (text-only prefixes stay reusable). Set that operator env in
  the environment that starts the console/engine (the validated startup-env widget does not list
  this A/B knob). The root fix snapshots the
  local streamed-QSA row blocks for non-loop T1 checkpoints as well as loop checkpoints, so an
  intervening text request no longer leaves stale QSA rows for the next image. Verified default
  (no env): first image `White` cache0; same image after an intervening text request
  `White` **cache96**; a different red image `Red` **cache0** with no image collision; 24-id/PPL
  goldens exact. The "前缀命中" value is still `reused_prompt_tokens / prompt_tokens` from
  `/monitor` (0 on a first image; it rises on the repeated matching media span). Different
  images remain separate by their media digest — never read a hit across different images.
* **Memory tier (console tuned preset, opt-in):** with `--vision` or `--spec dflash2` and start
  free below 24300 MiB the measured safe near tier is EC14900/QSA slots49152/state1 (low tier
  EC14000/32768/state1 below 22000 MiB); full geometry is used only with real headroom and
  operator env always wins. Read `recipe.auto_safe` and the logged startup env as the actual
  applied geometry, not the label. **`NINFER_UPLOAD_ARENA_LEASE=1` is the normal engine default
  for all modes/backends since task112** (snapshot fallback; explicit `=0` opt-out); the tuned
  q4native tuple also records it. `NINFER_MTP_RESIDENT_EXPERTS=2` remains tuned-console-only
  (mode2 is inert without MTP draft banks; task98/102 design; task112 keeps it a P1
  controller-wire candidate because it needs Q8_0 banks + 816 MiB geometry). The 9-key graph
  env above is added only for `--spec mtp` and remains experimental. Q5 draft-head tile24 narrow
  (columns 9..24) was already the unconditional default (env is override only); QSA remains
  untouched/default off. Untuned returns `{}`; explicit operator env (e.g. `..._LEASE=0`,
  `..._PACK_GRAPH=0`, `..._RESIDENT_EXPERTS=0`, graph key `=0`) wins. With `--spec dflash2` and
  no explicit `--draft-tokens`, the tuned long-context recipe fills k12; explicit 1..15 values
  are untouched.

### Unified controller recipe and startup env controls

The launch form also keeps the startup environment variables (restart to apply) as the advanced
override path; it passes a validated `console_env` object to `/api/launch`:

| field | env | values |
|---|---|---|
| Controller recipe | `NINFER_CONTROLLER_RECIPE` | unset = gate `default` (q4native unified recipe on; precision / e2 / q4x keep old defaults), `1` = every recognized variant uses the recipe, `0` = off (rollback) |
| Adaptive | `NINFER_EXPERT_PROFILE_ADAPTIVE` | unset = console default fixed profile, explicit `1` on / `0` off (opts out of the default profile) |
| Profile policy | `NINFER_EXPERT_PROFILE_POLICY` | unset = console default fixed profile, explicit `auto` = static bucket/KV file policy, `off` = legacy discovery |
| Bucket seed | `NINFER_EXPERT_PROFILE_BUCKET` | `4k`, `32k`, `262k` (only with explicit `policy=auto`) |
| Explicit profile | `NINFER_EXPERT_PROFILE` | existing file path; wins over policy and disables adaptive by default (also opts out of the console default profile) |
| WDDM governor | `NINFER_WDDM_GOVERNOR` | unset = default on, `1` on, `0` opt-out |
| Prefill host staging | `NINFER_PREFILL_HOST_STAGE` | unset = console default `1` for the unified q4native 262k scene; `1`/`auto` on, `0`/`off` opt-out |
| Heat policy | `NINFER_HEAT_POLICY` | unset = on for the adaptive hot-set path; `0`/`1`/`auto` override (fixed/env-locked profile does not run it) |
| Prompt-warm prior | `NINFER_PROMPT_WARM` | unset/`0` = off (default); `1` = bounded prompt warm seed through the heat table |
| Enable legacy preset | `NINFER_CONSOLE_TUNED` | unset/`0` = off (default), `1` = manual legacy fallback; the page also sends `NINFER_CONTROLLER_RECIPE=0` |

The page's "Controller recipe" select is three-state: **auto** (default, the env is not sent;
engine gate `default` enables the unified recipe for q4native and leaves precision/e2/q4x on their
old defaults), **on** (`NINFER_CONTROLLER_RECIPE=1` for every recognized variant) and **off**
(`0`, rollback). The unified recipe owns the q4native auto-safe VRAM tier and the console-tuned
flags, so the console no longer applies `NINFER_CONSOLE_TUNED` or the old tuned env block by
default. The engine's unified code does not set the hot-set profile/policy/adaptive envs itself.

For the default unified q4native 262k C1/2/4/8 scene, the **console** fills
`NINFER_EXPERT_PROFILE` with the measured `q4_expert_profile.bin` (source
`.temp/qsa_stream/q4_expert_profile.bin`, or a release `profiles/q4_expert_profile.bin`) whenever
the page/operator did not explicitly set `NINFER_EXPERT_PROFILE`, `NINFER_EXPERT_PROFILE_POLICY`
or `NINFER_EXPERT_PROFILE_ADAPTIVE`. This keeps the hot-set fixed (`policy=fixed-env`,
`adaptive=false`, `dynamic=false`), host CPU low and EC stable (the unified auto-safe near C4
tier is EC14000). Any explicit value for one of those three knobs opts out of the injected
profile and is respected — e.g. explicit `NINFER_EXPERT_PROFILE_POLICY=auto` or
`NINFER_EXPERT_PROFILE_ADAPTIVE=1` allows the operator's learning/policy path. The console never
adds `NINFER_EXPERT_PROFILE_POLICY` or `NINFER_EXPERT_PROFILE_ADAPTIVE` itself.

The same unified q4native 262k scene also defaults `NINFER_PREFILL_HOST_STAGE=1`: routed
host-alias experts are copied into a bounded persistent device scratch arena (~248 MiB on the
35B q4native geometry) so wide prefill chunks do not read ~162-196 MiB/layer through the mapped
host alias. The engine enforces a process-wide arena budget (default 384 MiB) and a free-VRAM
reserve (default 978 MiB = WDDM low 850 + 128) before allocating, so the arena can never be the
allocation that leaves free memory in the WDDM low band; NINFER_PREFILL_HOST_STAGE=0/off (page
console_env or operator env) opts out. The legacy tuned preset keeps its own prefill recipe and
does not enable this default.

The "Legacy: 旧 q4native 262k/C4 调优预设" checkbox is a manual fallback only. Checking it sends
`NINFER_CONSOLE_TUNED=1` **and** `NINFER_CONTROLLER_RECIPE=0`, keeping the old fixed-profile path
exclusive (`policy=fixed-env`, `adaptive=false`). Saves from the pre-unified page
(`lUseTuned=true`, old localStorage schema) are migrated to legacy-off on load and never
automatically inject `NINFER_CONSOLE_TUNED`.

`/control/state.recipe` reports `gate` (`default`/`on`/`off`), `default_enabled`, `enabled`,
`unified`, `applied`, `auto_safe`, `auto_safe_tier`, `auto_safe_heavy`, `auto_safe_free_mib`,
`mtp_backend` and `dynamic` (the hot-set adaptive flag), which the model page displays directly.
With the default fixed profile `dynamic=false`; an explicit adaptive/policy choice can show
`dynamic=true`.

For the q4native 262k C1/2/4/8 scene with `--spec dflash2` and no explicit `--draft-tokens`, the
console fills the measured long-context draft default **k12** for the unified recipe (the same
default as the legacy tuned preset). An explicit operator `--draft-tokens` value is never capped.

### Operator-selected model artifact

At `max_context >= 20480` the console keeps the `.ninfer` artifact selected by the operator.
Precision is a supported long-context choice again (controller-managed auto-seed prior, docs
§257/§258); it is no longer rewritten to q4native by the old 2026-12-16 auto-line. A q4native
launch still gets the informational "q4native kept" note. The precision path is what lets the
state card show its `hot_set.policy=auto-seed` / `phase=profiled` and WDDM floor behavior.

Tests (CPU-only):

```bat
node tools\console\test_console_loop.mjs
node tools\console\test_console_control_state.mjs
python tools\console\test_console_env.py
```

## Honesty rules the page follows

* Every number on the page is a measurement. There is no simulated series, no synthetic request
  stream and no stand-in curve: when no engine is running the readings are `—` and the page says
  so. The earlier demo generator was deleted rather than relabelled.
* A failed poll marks a gap; the rate window restarts instead of interpolating.
* Quantities the engine does not publish stay `—`, not zero.
* Control writes are shown with the engine's own answer.

## Requirements

Python 3.10+ on `PATH`. Nothing else: the NVML read degrades to "absent" when the DLL is not
found, and the LMCache source is optional (start it only if LMCache runs on 18080).

## LMCache

LMCache runs **inside WSL** (a venv at `~/lmc-venv`, not a container). The panel's **启动 LMCache**
button runs `start_lmcache.cmd`, which maps itself into the WSL filesystem and runs
`l3_lmcache.sh`; the ports and chunk size are the contract with the engine:

| | |
|---|---|
| `6555` | ZMQ endpoint the engine defaults to (`tcp://127.0.0.1:6555`) |
| `18080` | HTTP metrics, what the panel above reads |
| `--chunk-size 128` | a checkpoint key is cut at whole 128-token chunks |

```
lmcache server --transport zmq --port 6555 --http-port 18080 \
    --supported-transfer-mode engine_driven \
    --chunk-size 128 --max-workers 4 --l1-size-gb 10 --eviction-policy LRU
```

The server detaches (`nohup`) and takes ~15-20 s to import torch, so the console decides "up" by
asking `18080/metrics`, not by watching the child; the panel says "启动中（torch 导入约 15s）"
until the socket answers. `stop` re-runs the script with `stop`, which kills the WSL-side process.
The engine still needs `NINFER_LMCACHE_RESTORE=1` and `NINFER_LMCACHE_ENDPOINT=tcp://127.0.0.1:6555`
in its own launcher (see `docs/lmcache.md`).
