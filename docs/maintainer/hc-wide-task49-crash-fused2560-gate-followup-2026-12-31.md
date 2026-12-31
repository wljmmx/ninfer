# HC wide task-49: 间歇性启动 0xC0000005 调查、`NINFER_HC_FUSED` 2560 扩展、门禁 dtype/pinned 修正

Date: 2026-12-31. Task `task-49` (closeout round 5). Baseline: ninfer HEAD `542d10ced` (clean tree).
No GPU run, no project build, no commit, no default change.

> **task-62 更新（2026-12-31）**：用户明确要求 HC wide/NG4/FUSE_RED 默认启用；task-62 已把
> `wide_pair_policy.h` 三个开关改为默认 ON（显式 `0/false/off/no` 关闭）。本文 §0 中“保持默认
> OFF”的结论是 task-49 的历史建议，已被覆盖；0xC0000005 仍无 dump，静态复核与最新复现/dump
> 命令见 [hc-wide-task62-default-on-and-crash-review-2026-12-31.md](<hc-wide-task62-default-on-and-crash-review-2026-12-31.md>)。

## 0. TL;DR

1. **0xC0000005（wide_fuse_red，262K/C4，日志停在 `[rope] scaling=...`）**：静态证据表明崩溃发生在
   **模型加载/启动期**，此时 HC wide / FUSE_RED 的 CUDA kernel 尚未运行；且在该配方下 `NINFER_HC_BF16TC*`
   对启动内存计划的增量被 prefill mix scratch 淹没（`general_capacity` 不变），env 开关不改变启动布局。
   **不能把该崩溃归因于 wide/FUSE_RED 内核**；现有信息无法定位到具体帧（两次重试未复现）。给 lead 的
   WER/cdb/压力循环捕获命令见 §2。保持默认 OFF，残余风险继续跟踪；若 dump 栈落在 wide/FUSE_RED 帧再修。
2. **`NINFER_HC_FUSED=1` 在 flashnext（2560×320）报 `fused_gr: only the 2048-wide geometry is
   instantiated`**：已扩展 `kernel/fused_gr.{cu,cuh}`：实例化 `<2560>`、`lo` 共享区扩到 `hc::kMaxRank`
   （320）、rank 上限从 256 提到 `kMaxRank`、按 width 2048/2560 分派。2048/rank≤256 的代码路径逐位不变；
   nvcc sm_89 编译检查 exit 0。`NINFER_HC_FUSED` 仍是 opt-in P1（默认 OFF），需 24-id/PPL 门禁。
3. **门禁脚本 fp8 几何**：`tools/gates/hc_wide_three_tier_gates.py` 的 cli/PPL/alloc 套件默认仍用 fp8；
   当 artifact 的 attention 几何拒绝该 profile（flashnext 24q/2kv D256：`causal_softmax_attention
   workspace: ... served by BF16, rk8v4/rk4v4`）时自动用 `--cli-kv-fallback`（默认 rk4v4）重试一次，并在 arm
   记录里写下替换说明；重试仍失败才是硬失败。`--artifact-kv flashnext=rk4v4` 可预先指定（serve 同样套用）。
4. **host pinned allowance** 是环境限制（空闲物理 RAM 41 GB < 整块 pin 请求 29.7 GB），与 wide 路径无关：
   脚本把因此失败的 serve arm 记为 SKIP 并保留 `report.host_telemetry`；措施见 §5。

## 1. 文件改动（本任务）

- `src/ops/gated_residual/kernel/fused_gr.cu`：width 2560 实例化；rank guard 256 → `hc::kMaxRank`（320）；
  未实例化 width 的报错改为 `(2048 or 2560)`。
- `src/ops/gated_residual/kernel/fused_gr.cuh`：`gr_up_kernel` 的 `__shared__ lo[256]` → `lo[hc::kMaxRank]`。
- `tools/gates/hc_wide_three_tier_gates.py`：KV dtype 回退/覆盖、pinned 环境 SKIP、docstring 更新。
- `docs/maintainer/hc-wide-task49-crash-fused2560-gate-followup-2026-12-31.md`（本文件）。
- `docs/maintainer/hc-wide-three-tier-gates-2026-12-31.md`：追加 task-49 addendum（dtype/pinned）。
- **未改**：`hc.cpp`、`execution/hc.*`、`wide_pair*`、`fused_gr_wide*`、`controller_recipe.h`、
  `model_instance.cpp`、任何默认值；未跑 GPU，未提交。

## 2. 0xC0000005 调查（静态 + lead 捕获方案）

### 2.1 事实

- 事故记录（`three-tier-memory-design-2026-12-31.md` §13.7）：round-4 重跑
  `serve`、abliterated q4native、262144/C4/MTP k7、recipe + vision + profile env +
  wddm-evictable-budget、repeats 0；`wide_fuse_red` 首次运行启动阶段 exit `3221225477 (0xC0000005)`，
  日志停在 `[rope] scaling=...` 之后；手工同参数 25s 内正常启动，单臂重跑 3/3 PASS，未复现。
- `[rope] scaling=...` 由 `src/models/common/text_arch/load.cpp:148-160` 打印（带 `fflush(stderr)`），
  处于 artifact 配置加载阶段；其后才构造 `Parameters`（`parameters.cpp`）、规划 workspace、分配
  StateImage / QSA host tier / 图等。**此时没有任何引擎 kernel 运行**，HC wide/FUSE_RED 只在层循环的
  `hc_mix_into`（Verify T=9..32）里启动，所以崩溃点不可能在 `hc_fused_pair_wide` /
  `fused_gr_wide_kernel*` / `fuse_counters` 内。
- 启动期 wide env 的唯一读取点是 `startup.cpp:589-600`（task-30 的预留）：
  `hc_wide_planned = wide_policy::enabled()`，对 `hc_mix_scratch` 的矩形把
  `bytes = max(mix_capacity, hc_fused_pair_wide_workspace_bytes(min(last, max_tokens())))`。
  - `prefill_chunk` 必为非零 128 倍数；在最小 chunk=128 时，2048×256 的 mix = 1,130,496 B、
    2560×320 的 mix = 1,409,024 B，均大于各自 wide 上限（548,864 / 849,920 B）→ **text_prefill 的
    hc scratch 永远不因 wide 增长**；plan 末尾还有 2 MiB slack。
  - verify/round 矩形（如 MTP k7 C4 → 32 列）的 mix(32) 小于 wide(32)（2048×256：282,624 vs
    548,864，+266,240 B；2560×320：352,256 vs 849,920，+497,664 B），但 `general_capacity` 是
    `max(text_prefill, ordinary_round, mtp_prefill, mtp_round, dflash_context, dflash_round,
    causal_score)`；262K 配方的 text_prefill（chunk≥1024：mix 数 MB–数十 MB 级）远大于 round plan，
    **最大项不变** → 启动 arena/VRAM 布局与 env off 相同。
  - 结论：对 262K/C4/MTP k7 配方，三个 wide env 开关在 `[rope]` 之后到首轮 verify 之前不改变任何启动
    分配/计划；wide_fuse_red 与 unfused/wide 的启动路径等价。崩溃更可能是该高压力启动配置
    （262K/C4 + vision + wddm budget + host pinned arena + 后台线程/驱动）下的既有间歇性问题
    （host 访问违例/竞态/驱动层），需要 dump 才能定帧。
- 仅凭“停在 `[rope]` 后”不能定位：stderr 最后一行只是最后一个 `fflush` 前的输出，之后到崩溃点的
  host 代码可能包含配置解析、模型加载、host/device 分配与 QSA/vision 资源准备。

### 2.2 lead 可执行的捕获命令（不改变默认）

1. **压测循环**（先取 GPU mutex；精确复现 round-4 的 wide_fuse_red 启动参数；逐次记录 exit code 与日志）。
   示例 PowerShell（把 `<...>` 换成 round-4 实际 serve 参数/日志目录；每轮清空 env 再设三个 wide 开关）：

```powershell
$repo = 'H:\TeleAgentWorks\ninfer-4090-port\ninfer'
$exe  = 'R:\infer-a3b-release-20261224-final7\ninfer-serve.exe'   # 或 build-win\apps（需含本 build）
$art  = 'R:\model\qwen4_35b_a3b_abliterated_q4native\qwen4_35b_a3b_abliterated_q4native.ninfer'
$logDir = Join-Path $repo '.temp\hc-wide-crash'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
for ($i = 1; $i -le 40; $i++) {
    $env:NINFER_HC_BF16TC='1'; $env:NINFER_HC_BF16TC_NG4='1'; $env:NINFER_HC_BF16TC_FUSE_RED='1'
    $env:NINFER_ALLOC_DEBUG='1'   # 同时保留 [stage] workspace 行做 env on/off 对比
    $log = Join-Path $logDir ("run_{0:D2}.log" -f $i)
    $p = Start-Process -FilePath $exe -ArgumentList @($art, '--host','127.0.0.1','--port','18441',
        '--max-context','262144','--max-concurrency','4', '--kv-dtype','rk4v4', '--spec','mtp',
        '--draft-tokens','7', '--controller-mode','auto', '<round-4 recipe/vision/profile args>') `
        -RedirectStandardError $log -PassThru -NoNewWindow
    Start-Sleep -Seconds 35   # 超过正常启动窗口；ready 后即可停掉
    if ($p.HasExited) {
        Write-Host ("run $i exited early code=0x{0:X8}" -f $p.ExitCode)
        if ($p.ExitCode -ne 0) { break }   # WER LocalDumps 应已生成 dump
    } else { Stop-Process -Id $p.Id -Force }
}
```

   用 `python .temp\qsa_stream\bench_mutex.py` 包住脚本，并建议外层再包 `bench_guard.py`。
2. **WER LocalDumps**（管理员；捕获 0xC0000005 的完整 dump，路径可换到 R:）：

```powershell
$k = 'HKLM:\SOFTWARE\Microsoft\Windows\Windows Error Reporting\LocalDumps\ninfer-serve.exe'
New-Item -Path $k -Force | Out-Null
New-ItemProperty -Path $k -Name DumpFolder -PropertyType ExpandString -Value 'R:\temp\hc-wide-crash\dumps' -Force
New-ItemProperty -Path $k -Name DumpType -PropertyType DWord -Value 2 -Force      # full dump
New-ItemProperty -Path $k -Name DumpCount -PropertyType DWord -Value 10 -Force
```

   之后重复 §2.2.1；崩溃时 `dumps\` 下出现 `*.dmp`。也可用 procdump 若已安装：
   `procdump -accepteula -ma -e 1 -f "" -x <dumpdir> ninfer-serve.exe <同一参数>`。
3. **cdb 分析 dump**（`H:\Windows Kits\10\Debuggers\x64\cdb.exe` 存在）：

```powershell
& 'H:\Windows Kits\10\Debuggers\x64\cdb.exe' -z .temp\hc-wide-crash\dumps\<file>.dmp `
   -c ".ecxr; kv; ~*k; lm; q" | Tee-Object -FilePath .temp\hc-wide-crash\cdb.txt
```

   - 栈里出现 `ninfer_serve+0xRVA` / `ninfer_serve!<symbol>+0xoff` 时，用
     `build-win\apps\ninfer-serve.map` 解析：x64 默认 ImageBase 0x140000000，`Rva+Base =
     0x140000000 + RVA`；在 map 中找号令地址 ≤ 崩溃地址的最近符号（`Address Publics by Value` 段）。
     `dumpbin /headers <exe>` 可确认 ImageBase。release 目录无 PDB，但 build-win 的 `.map` 对应同一
     build 时可用；若 build 与 map 不同，至少记录 `lm` 的模块时间戳与 RVA。
   - 也可在复现时直接用 cdb 启动：`cdb.exe -g -G -o <log> -c "g" <exe> <args>`（AV 时中断，随后
     `.ecxr; ~*k; q`）。
4. **对照启动计划**：分别在 env 全关 / `NINFER_HC_BF16TC=1` / 三个全开（均加 `NINFER_ALLOC_DEBUG=1`）下
   起 serve 到 ready 后退出，抓 `[stage] workspace: prefill ... round ... mtp_prefill ... mtp_round ...
   dflash_ctx ... dflash_round ... causal_score ... chunk ...` 与 `[stage] workspace total=...`。
   预期：**三者相同**（§2.1 的静态推演）。若不同，把三组数字与 `tree/budget` 日志附在报告里再判定。
5. 若 dump 栈落在 `hc_fused_pair_wide` / `fused_gr_wide` / `fuse_counters` / `startup.cpp` 的
   wide scratch 预留帧，则按栈修复；否则把崩溃归入既有启动/内存问题并附栈与模块版本。

## 3. `NINFER_HC_FUSED=1` 的 2560-wide（flashnext）支持

原报错来自 `src/ops/gated_residual/kernel/fused_gr.cu`：`launch_fused_gr_down/up` 只实例化 `Width=2048`，
并拒绝 `rank > 256`；`fused_gr.cuh` 的 `gr_up_kernel` 固定 `lo[256]`。flashnext 的 HC 几何是
width=2560、rank=320（hidden 2560 / hc_lowrank 320），同时撞上 width 与 rank 两个限制。

改动：

- `gr_up_kernel`：`__shared__ __align__(16) __nv_bfloat16 lo[hc::kMaxRank];`（320；2048 几何只用前 256 个，
  数值/循环不变）。
- `fused_gr.cu`：`down_launch<2560>` / `up_launch<2560>` 实例化；rank 上限改 `hc::kMaxRank`；
  分派 `args.width == 2048` → 2048、`== 2560` → 2560；其他 width 报错 `width is not instantiated
  (2048 or 2560)`。
- 资源检查：down 的 `xn[4*2560]` BF16 = 20,480 B（+`part`/`rs` ≈ 20.6 KB）< 48 KB 静态共享上限；
  up 的 `lo[320]` = 640 B；两者都是 256 线程单 CTA；rank 320 的 pair 行数 `rank+4=324`、up 的
  `k<rank` 循环都由运行时 rank 驱动，无固定 256 假设。`fused.cu` 无其它 2048 假设（`width/rank`
  全从 `hc_geometry()` 取）。
- **编译检查**：nvcc 13.5（`-std=c++20 --generate-code=arch=compute_89,code=[compute_89,sm_89]
  -rdc=true`，与项目一致的 flags）`fused_gr.cu` 与 `fused.cu` 均 **exit 0**。未跑 GPU。
- 语义：`NINFER_HC_FUSED` 是既有的 T=1 SIMT fused pair（P1，默认 OFF；`hc_fused_pair` 只接单列 T=1）。
  扩展后 flashnext 的 T=1 decode 在显式 `NINFER_HC_FUSED=1` 时不再抛错；其数值累加序与 unfused
  不同（P1 契约），仍需 24-id/PPL 门禁；2048×256 几何的 fused/unfused 路径逐位不变（只放宽上限与新增
  模板实例）。默认与 `controller_recipe.h` 未改。

## 4. 门禁脚本 dtype 修正（fp8 几何）

- 现象：flashnext（2560 hidden，attention 24 q heads / 2 kv heads / D256）配 `--kv-dtype fp8` 时报
  `causal_softmax_attention workspace: 24q/2kv D256 head geometry served by BF16, rk8v4/rk4v4...`
  ——是 **KV 表示与 attention 几何不匹配**，不是 HC wide 数值回归。
- `tools/gates/hc_wide_three_tier_gates.py`（task-49）：
  - cli/PPL/alloc 套件仍默认 `--kv-dtype fp8`（canonical q4native）；当该 arm 失败且输出匹配 KV 几何
    不支持的特征（`causal_softmax_attention workspace` / `head geometry served by` / `kv-dtype` /
    `rk8v4/rk4v4` 等）时，自动用 `--cli-kv-fallback`（默认 `rk4v4`）**重试一次**，重试日志另存
    `*.kv-rk4v4.log`，arm 记录写 `kv_dtype` 与 `kv_fallback` 说明（另加 `*_kv_fallback` info 记录）。
    重试成功才继续检查；重试仍失败仍是硬失败——不会用 dtype 回退掩盖真实回归。
  - `--artifact-kv label=kv_dtype`（可重复，如 `--artifact-kv flashnext=rk4v4`）直接指定该产物的
    KV dtype（cli/PPL/alloc 与 serve 都生效），避免先失败一次。
  - serve 套件的 per-artifact override 走同一 `ARTIFACT_KV`；未指定时仍用 `--serve-kv-dtype`
    （默认 rk4v4；flashnext 也可显式 `bf16`，与既有 loop_e2e 配方一致）。
  - `py_compile` 与 `--help` exit 0（未在 GPU 上执行）。

建议命令（lead）：

```powershell
python tools\gates\hc_wide_three_tier_gates.py cli   --out .temp\hc-wide-gates --artifact-kv flashnext=rk4v4
python tools\gates\hc_wide_three_tier_gates.py alloc --out .temp\hc-wide-gates --artifact-kv flashnext=rk4v4
python .temp\qsa_stream\bench_mutex.py python tools\gates\hc_wide_three_tier_gates.py serve `
   --out .temp\hc-wide-gates --contexts 32768,131072,262144 --concurrency 1,4,8 `
   --serve-spec mtp --serve-draft 7 --serve-kv-dtype rk4v4
```

## 5. host pinned allowance 环境限制与措施

- 现场：门禁运行时宿主机空闲物理 RAM 41 GB，而整块 host expert arena 的 pin 请求约 29.7 GB（19000 MiB
  arena + 其它 pinned 需求），`host_pin_allowance()` / WDDM 共享段上限或整块 pin 前置检查会拒绝/降级该
  请求（见 `src/runtime/engine/host_arena_budget.h:217`、`model_instance.cpp:1531-1660` 与
  `[host-context] pinned ... refused ... using pageable backing`）。这是**环境容量**，不是 HC wide
  路径的回归：wide 不新增任何 host 常驻，只有 ≤850 KiB 的 `work_` VRAM scratch。
- 脚本措施：serve 套件在启动失败或 HTTP 失败文本命中 pinned/整个 pin/free physical 特征时，把该 arm
  记 **SKIP（environment: host pinned allowance）**，保留 `report.host_telemetry`（前后物理可用 RAM、
  磁盘余量）与完整日志；不会计作 wide 失败。注意仍需先用 §2.2.1 的 WER/压测证明 0xC0000005 不是同一
  pinned 路径之外的崩溃。
- 运行措施（记录，不改默认）：门禁前释放局域网/浏览器/其它 GPU 任务占用，确保足够空闲物理 RAM；
  按 live recipe 的显式 pinned/host-arena 参数启动（显式 env 优先）；仅在门禁 arm 上可临时用
  `NINFER_EXPERT_HOST_ARENA_MB` 降低整块 pin 请求并记录该覆盖（不是默认改动，不用于验收 live recipe）；
  若仍不足，记录为 environment-limited 并在报告中标注哪些 context/concurrency 未测。

## 6. lead 需跑的 GPU 命令（汇总）

1. 崩溃捕获：§2.2 的压测 + WER LocalDumps + cdb；附 `[stage] workspace` env on/off 三组对照。
2. flashnext 2560-wide `NINFER_HC_FUSED`：
   - `set NINFER_HC_FUSED=1` + `ninfer.exe <flashnext v7 full> --prompt "<400>" --max-new 24 --greedy --kv-dtype rk4v4 --max-context 1024 --print-token-ids`；
   - 对照 env off（同一 build），记录 24-id；再对 `q4native`（2048×256）跑 `NINFER_HC_FUSED=1` 确认与
     改前一致；如需 PPL，用 `rk4v4`（短/长）。
3. 门禁：§4 的 cli/alloc/serve 命令（`--artifact-kv flashnext=rk4v4` 或让脚本自动回退并记录）。
4. 仍建议：对 `wide_fuse_red` 用 `NINFER_GDN_STATE_CHECK`/`NINFER_NAN_PROBE` 仅作参考，不替代 dump 栈。

## 7. 风险 / 限制

- 0xC0000005 未复现、无 dump/栈，本任务**不能**宣称已定位/修复；仅给出“非 wide 内核路径”的静态论证与
  捕获方案。保持默认 OFF。
- `fused_gr` 2560 实例化只做了 nvcc 编译检查；未在 4090 上验证数值/性能。2048 路径虽代码等价，仍需
  lead 的 24-id/PPL 对照确认。
- 门禁自动 dtype 回退只对明确的 KV-geometry 错误文本生效；其他错误仍直接判失败。serve 的 pinned SKIP
  依赖错误文本特征，真实 wide 崩溃不会被伪装成 SKIP（崩溃文本不含 pinned/allowance 词汇）。
- 脚本未在 GPU 上执行；`--serve-kv-dtype` 对 flashnext 可用 `rk4v4` 或 `bf16`（按 live 配方）。
