# task-62: `wide_fuse_red` 262K/C4 启动 0xC0000005 静态复核 + HC wide/NG4/FUSE_RED 默认启用

Date: 2026-12-31. Task `task-62` (round 7). Baseline HEAD `fec02c583` (clean tree at start).
No GPU run by this task, no commit, no deployment. Scope written:
`src/ops/gated_residual/**` (comments + `wide_pair_policy.h`), `tests/ops/gated_residual/**`,
`docs/maintainer/**`.

## 0. TL;DR

1. **0xC0000005 仍未定位到帧**（没有 dump）。静态复核确认崩溃日志里的 `[rope] scaling=...`
   是 `plan_load()` 的早期打印，之后到崩溃前还没有任何 HC/wide kernel、也没有 FUSE_RED counter
   分配；`NINFER_HC_BF16TC*` 三个变量在 `plan_load()` 和 `materialize_model()` 期间**完全未被读取**
   （唯一启动期读取点是 `startup.cpp` 的 `hc_mix_scratch`，发生在物化/前端初始化之后）。
   最值得优先排查的启动期并发是 `Engine::Impl` 的 **warmup thread**（`device_warmup_launch` 触发
   1.3 GB cubin 的驱动模块物化）与主线程 `construct_model()` 的 plan/bind/`cudaMalloc`/
   `cudaMallocHost` staging/`cudaEvent`/H2D 同时进行；其次是 262K/C4 + 19 GiB host pin +
   `--wddm-evictable-budget` 的高 host/Device 压力。两者都与 wide env 无关。
   给 lead 的压力复现、WER LocalDumps/cdb 命令与 `.temp/crash_watch.exe` 用法见 §2。
2. **默认启用已实现**：`wide_pair_policy.h` 的 `enabled()/ng4_enabled()/fuse_red_enabled()`
   默认均为 true（unset/empty 保持 ON）；显式 `0`/`false`/`off`/`no`（大小写不敏感）可关闭，
   NG4/FUSE_RED 仍要求 base 开启。host 测试已更新并通过（见 §4）。
3. **显存标准未改**：1300 band / WDDM 850/1100 / arena 19000 / auto headroom 1024 全部未动。
   startup 的 `hc_mix_scratch` 会因默认 ON 自动把 wide scratch 计入 `max(mix, wide)`；对
   262K/C4（chunk 4096）`text_prefill` 的 mix 远大于 wide，`general_capacity` 不变；只有
   chunk 很小（≤32 token 量级）的矩形最坏增加 266,240 B（2048×256 T=32）或 497,664 B
   （2560×320 T=32）。详见 §5。

## 1. 静态复核：加载/启动路径与 0xC0000005

### 1.1 事实与证据链（为什么不能归因到 wide/FUSE_RED）

- 事故：round-4 gate，`wide_fuse_red` 臂（显式 `NINFER_HC_BF16TC=1` + `_NG4=1` + `_FUSE_RED=1`），
  abliterated q4native、262144/C4、MTP k7、recipe + vision + profile env +
  `--wddm-evictable-budget`，首次启动 `exit 3221225477 (0xC0000005)`；日志停在
  `[rope] scaling=...`；同参数手工重试和单臂重跑 3/3 正常。
- round-6 复测：262K/C4 `wide_fuse_red` 启动压力 4/4 health=ok。
- round-7 当前（lead 执行）：`.temp/round7-gpu/wide-crash/progress.log` 显示 6 次迭代全部
  `healthy=True`（43–50 s/次），`iter_*.log` 都到达 `listening`/`engine ready`；没有 `*.dmp`。
  该脚本用 `.temp/crash_watch.exe` 捕获非 first-chance 异常（会忽略 `0xe06d7363` C++ 异常）。
- **打印点**：`[rope] scaling=...` 在 `src/models/common/text_arch/load.cpp:148-160` 的
  `plan_load()` 内，紧跟 `parse_config`。同一函数其后依次是：
  `NINFER_PLE_OFF`、`resolve_expert_priority`（metadata / `.conversion.json` /
  `NINFER_EXPERT_PRIORITY_FILE`）、`bind_resources`、`Bindings{stream_experts, expert_host_copy}`、
  DFlash2 pack 检测、`bind_text`、`bind_vision`、`bind_mtp`（完成后才打印 `[mtp] norm offset`）、
  `bind_draft`、`proposal`、`use` 绑定、`open_ple_table`、`binder.finish()`、
  `NINFER_MTP_RESIDENT_EXPERTS` 处理；然后 `materialize_model()`（`DeviceArena::cudaMalloc`、
  Host 对象读入/`read_divisors`、4×64 MiB `PinnedHostBuffer` staging、`cudaEventCreate`、
  直接读 + 异步 H2D 到 `device.transfer_stream`）。
  失败日志停在 rope 之后、`[mtp] norm offset`/`[ple] table ...`/`[defaults]` 之前，范围落在
  `plan_load` 的后半段（priority/binding）到物化开始之间；仅凭“最后一行”不能更细定位。
- **env 读取点**：`git grep NINFER_HC_BF16TC` 全仓只有
  `wide_pair_policy.h` → `startup.cpp:589`（`hc_mix_scratch`，planning 期）、
  `hc.cpp`（`hc_wide_eligible`，运行期）、`wide_pair.cu`/`fused_gr_wide.cuh`（kernel 启动路径）。
  `plan_load`/`materialize_model` 不读这些 env，因此 wide_fuse_red 与 unfused 在 `[rope]` 时点的
  执行路径完全相同。`FUSE_RED` 的 `fuse_counters()`（per-stream 1 KiB `cudaMalloc` + memset）
  也只在第一次真正调用 `hc_fused_pair_wide()` 时发生，不是启动加载。
- **启动期唯一并发**：`Engine::Impl` 构造函数在 `construct_model()` **之前**启动
  `warmup_thread`（`src/runtime/engine/engine.cpp:283-309`）：线程执行
  `device.bind_to_current_thread()` + `ops::detail::device_warmup_launch(device.stream)`
  （`src/ops/launcher/scalar.cu:37`，即 `device_warmup_kernel<<<1,1,0,stream>>>`，触发 1.3 GB
  sm_89 cubin 的 `cuLibraryLoadData` 物化）；主线程同时进行 model load/plan、host 读盘、
  `PinnedHostBuffer`（`cudaMallocHost`）staging、`cudaEventCreate`、`cudaMalloc` DeviceArena 和
  H2D 拷贝。warmup thread 直到 `construct_model()` + core 构造完成才 `join()`。
  这是启动/加载期唯一的跨线程 CUDA 活动，也是目前最具体的并发候选（驱动模块加载与大块
  host/device 分配在同一 VM/进程内存压力下重叠）。
- **内存/驱动压力**：262K/C4 recipe 在 round-7 日志中已有
  `[ctl] host split ... combined=41489 MiB - OVERCOMMITS FREE RAM`、
  `[budget] pinned split asks 147 MiB more than the device has; the pool gives way`，
  以及 19 GiB pinned arena、vision host-resident 267.7 MiB、token-embedding pinned 272.8 MiB、
  WDDM evictable budget 等高压条件。`DeviceArena`/`PinnedHostBuffer` 的失败都会抛
  `DeviceAllocationError`/`std::runtime_error`（不会直接 AV），所以真 AV 要么来自未检查的
  host 指针/越界，要么来自驱动/运行库内部（如 nvcuda/cudart）；需要 dump 才能区分。
- **对默认切换的含义**：当前没有证据表明默认启用 wide/NG4/FUSE_RED 会在加载期引入新风险；
  但也没有 dump 证明崩溃已修复。默认启用按用户要求执行，残余的偶发启动 AV 继续用 §2 的
  dump 方案跟踪。

### 1.2 候选根因排序（待 dump 验证）

1. **驱动/模块物化与 host 内存压力**：warmup thread 的 `cuLibraryLoadData` 与主线程
   materialize 的 pinned staging/H2D/分配并发；262K/C4 + 19 GiB pin + WDDM 预算放大压力。
   若 dump 栈落在 `nvcuda.dll`/`cudart`/`cuda*` 或 warmup thread，基本可归为此类。
2. **load/bind 阶段的 host 越界或空指针**：`[rope]` 后到 `bind_*`/`open_ple_table` 之间任何
   未见错误处理的访问；需要 cdb 的 `kv`/`~*k`/符号/RVA 栈定位。
3. **镜像/构建/环境瞬时因素**：同一二进制其它臂正常、两次重试正常，可能是机器瞬时压力、
   另一进程占用、驱动状态；不能排除。
4. 目前可排除：wide/FUSE_RED 内核本身（未运行）、NG4 动态 shared memory 门槛（kernel launch
   期才设置）、`fuse_counters`（首次 wide 调用才分配）。`startup.cpp` 的 wide workspace
   预留（见 §5）在 262K/C4 配方下不改变 `general_capacity`，不构成“加载期 AV”的直接解释。

## 2. Lead 执行的 GPU 压力复现与 dump 命令（本任务不执行）

> 系统级注册表/WER 修改只由 lead 执行；agent 不碰注册表、不跑 GPU。

### 2.1 现有非注册表工具（推荐先跑）

仓库已有 `.temp/crash_watch.exe`（自写 debugger：`DEBUG_ONLY_THIS_PROCESS`，
忽略 first-chance breakpoint/C++ exception，遇到非 first-chance 异常写 MiniDump 到
`NINFER_CRASH_DUMP_DIR`）和 `.temp/run-wide-crash-stress.ps1`（12 次循环，显式
`NINFER_HC_BF16TC=1/_NG4=1/_FUSE_RED=1`，参数为 262K/C4/MTP k7/vision/profile/
wddm-evictable-budget，每次等 `/health`，日志到 `.temp/round7-gpu/wide-crash/`）。

```powershell
$repo = 'H:\TeleAgentWorks\ninfer-4090-port\ninfer'
Set-Location $repo
# 历史 wide_fuse_red 臂（env 显式 1；脚本内部自己会设置）：
& .\.temp\run-wide-crash-stress.ps1
```

**默认启用后的版本**（不设三个 wide env，验证 default-on 路径；可复制脚本去掉 3 行 `$env:`，
或直接复用现成脚本并保持 env=1 验证同一 kernel 路径）。每次循环后保留
`.temp/round7-gpu/wide-crash/progress.log` 与 `iter_*.log`；若崩溃，`NINFER_CRASH_DUMP_DIR`
下应有 `ninfer-serve-*.dmp`。建议连续 40–100 次，并交替跑 `unfused`（显式三个 env=0）、
`wide`（base=1, NG4/FUSE_RED=0）、`default`（unset）以便对照。

### 2.2 WER LocalDumps（管理员 PowerShell；仅给 lead 执行）

```powershell
$k = 'HKLM:\SOFTWARE\Microsoft\Windows\Windows Error Reporting\LocalDumps\ninfer-serve.exe'
New-Item -Path $k -Force | Out-Null
New-ItemProperty -Path $k -Name DumpFolder -PropertyType ExpandString -Value 'R:\temp\hc-wide-crash\dumps' -Force
New-ItemProperty -Path $k -Name DumpType -PropertyType DWord -Value 2 -Force      # full dump
New-ItemProperty -Path $k -Name DumpCount -PropertyType DWord -Value 10 -Force
# 结束后清理（可选）：
# Remove-Item -Path $k -Recurse -Force
```

或 procdump（若已安装）：

```powershell
procdump -accepteula -ma -e 1 -f "" -x R:\temp\hc-wide-crash\dumps <infer-serve.exe> <同一组参数>
```

### 2.3 cdb 分析

```powershell
$dmp = 'R:\temp\hc-wide-crash\dumps\<file>.dmp'
& 'H:\Windows Kits\10\Debuggers\x64\cdb.exe' -z $dmp `
   -c ".ecxr; r; kv; ~*k; lm; .time; q" | Tee-Object -FilePath R:\temp\hc-wide-crash\cdb.txt
```

- 重点看 `~*k` 的所有线程（尤其 warmup thread 与主线程）、异常线程的 `kv`/栈帧模块名；
  若出现 `ninfer_serve+0xRVA`，可用同次构建的 `build-win\apps\infer-serve.map`
  （Address Publics by Value）解析：x64 ImageBase `0x140000000`，`RVA + 0x140000000`；
  用 `dumpbin /headers build-win\apps\infer-serve.exe` 确认 ImageBase。release 目录无 PDB，
  若 map 与二进制不同则记录 `lm` 的模块时间戳/RVA，至少确定模块。
- 也可直接 `cdb.exe -g -G -o <log> -c "g" <exe> <args>` 启动复现，AV 时 `.ecxr; ~*k; q`。

### 2.4 启动阶段追踪与 workspace 对照

- 在 serve 环境加 `NINFER_PLAN_TRACE=1`（逐 planning step 打印）、`NINFER_DEVICE_PROBE=1`
  （构造起止/权重后 free VRAM）、`NINFER_ALLOC_DEBUG=1`（`[stage] workspace` 行）：
  若日志能越过 `[rope]` 看到 `[mtp] norm offset`/`[ple] table`/`[defaults]`/`loading weights`，
  可把范围缩到 materialize/planning；若仍停在 rope，重点转向 bind_*（含 vision/MTP）或线程/驱动。
- 三分对照（off=`NINFER_HC_BF16TC=0`；on=`=1`+NG4/FUSE_RED=1；default=unset）抓
  `[stage] workspace: prefill ... round ... mtp_round ... dflash_round ...` 与
  `[tier-plan] ... workspace_graphs=...`：262K/C4/chunk 4096 的三组应相同（见 §5）。

## 3. 默认启用实现（task-62）

`src/ops/gated_residual/wide_pair_policy.h`：

| 开关 | 默认（unset/empty） | 显式关闭值 | 说明 |
|---|---|---|---|
| `NINFER_HC_BF16TC` | ON | `0*`、`false`、`off`、`no`（大小写不敏感） | base wide T=9..24；关闭时 NG4/FUSE_RED 均无效 |
| `NINFER_HC_BF16TC_NG4` | ON | 同上 | 需 base ON；ON 时 T=25..32 |
| `NINFER_HC_BF16TC_FUSE_RED` | ON | 同上 | 需 base ON；融合 down reduce（与 separate reduce 0-ULP 等价） |

- 新增 `ascii_iequals` / `env_explicitly_off` / `env_default_on`；`env_truthy` 也把
  `false/off/no` 视为 false（保留旧 `0*` 语义）。其他非空值（`1`、`true` 等）为 ON。
- `max_tokens()` 默认 32（NG4 默认 ON）；NG4 显式关时 24；base 显式关时 0。
- 仅改 `src/ops/gated_residual/wide_pair_policy.h`（policy）与同目录 `wide_pair.h/.cu`、
  `kernel/fused_gr_wide.{cu,cuh}` 的注释；**未改** `hc.cpp`/`startup.cpp`/`controller_recipe.h`/
  `model_instance.*`。它们的现有逻辑通过 `wide_policy::*` 自动跟随默认值。

## 4. Host 测试与检查

- `tests/ops/gated_residual/test_fused_wide_host.cpp`（已改并运行）：覆盖默认 ON
  （`enabled/ng4_enabled/fuse_red_enabled` 全 true，`max_tokens()==32`，T=9/16/24/25/32
  eligible、8/33 不 eligible）；base 的 `0`/`false`/`FALSE`/`Off`/`off`/`no`/`NO` 全部关闭；
  base=`true`/`1` 开启；NG4=`0`/`false` 回到 24、NG4=`1` 回到 32；FUSE_RED=`0`/`false` 保持
  wide 但关闭融合 reduce；base=`0` 时 FUSE_RED 无效；`env_truthy` 词表；几何/workspace 检查。
  独立 MSVC 编译运行：**`fused wide policy: ok`**。
- `tests/ops/gated_residual/test_fused_wide_plan.cpp`（已改，MSVC 编译通过；独立链接需
  `ninfer_ops`/`ninfer_core`，未在本任务单文件链接）：默认 ON 跑 `check_geometry(..., true)`
  （max 32）、NG4 显式 `0` 跑 base 24、NG4 `1` 跑 32、base `0` 无 wide 预留、unset 恢复 32；
  矩形/workspace 断言不变。
- `tests/ops/gated_residual/test_fused_wide.cpp`（GPU parity，已改 env）：每个 case 显式
  `NINFER_HC_BF16TC=1`，`NINFER_HC_BF16TC_NG4` = T>24 ? `1` : `0`，
  `NINFER_HC_BF16TC_FUSE_RED` = with_fuse_red ? `1` : `0`，避免新默认把“非融合”分支变成融合。
  未运行 GPU。
- **未改**默认显存标准（`tier_budget.h` 的 1300/850/1100/19000/1024 等常量未触碰）。

## 5. 默认切换影响评估与 GPU 门禁

### 5.1 数值/路径影响

- **T 选择域**：`hc.cpp::hc_combine` 仅对 `wide_policy::eligible(tokens)` 的列数（默认 9..32）
  延迟到 wide pair；T=1 仍走原有路径（`NINFER_HC_FUSED` 控制 SIMT fused；默认仍 OFF，
  它不在本任务默认范围内），prefill chunk >32（默认 chunk 通常 1024+/recipe 4096）不走 wide。
- **24-id greedy（no-spec 24 token）**：长 prompt + chunk >32 时 prefill/decode 均不命中
  wide，预期 ids 不变；只有短 prompt 或 chunk 尾部恰好 9..32 token 才可能走 wide。
  注意 MTP k7 的 verify 轮是 T=8（C1，<9，不 wide）、T=16/24/32（C2/C3/C4，wide），
  因此 `--spec mtp` 的 C4 验证轮会改走 wide（累积序不同，允许 BF16 小翻转，24-id 需实测）。
- **PPL**：常规长序列 chunk（≥128/1024）不走 wide；短 PPL 或最后不足 chunk 的尾段 9..32 token
  可能走 wide，PPL 可能有极小漂移（wide 用自身 FP32 累加序；residual/normalized 逐位一致，
  block_input 测试容差 5e-3/1e-2）。必须做 default-on vs 显式 off 的 PPL 对照。
- **C1/C4/C8**：decode T=1 不受影响。MTP k7：C1 验证 T=8（不 wide）、C4 T=32（NG4 wide）、
  C8 T=64（>32，不 wide）。DFlash2 的验证宽度按 draft 窗口：d6/d8 等落在 9..32 内的命中
  base/NG4，更大的不命中；需按 d6/d8/d12/d15 门禁。
- **DFlash2**：`hc_fused_pair_wide` 只在 `TextContext::hc_mix_into`（target verify）生效；
  DFlash2 target 验证宽度在 9..32 时走 wide；DFlash2 drafter 自身（MTP head / pack drafter）
  的 HC 不走 TextContext 的 wide 路径。需跑 d6/d8/d12/d15 的 greedy/PPL 对照与长上下文门禁。
- **MTP**：C2/C3/C4 的 verify（16/24/32）走 wide/NG4；C1（8）和 C8（64）不走；MTP draft head
  自身的 final HC 仍走 `mtp_hc_mix_scratch` 的现有 route（未改）。
- **FUSE_RED**：默认 ON 只改变 down reduce 的融合方式；GPU parity 测试声明与 separate reduce
  0-ULP 逐位相同。`fuse_counters` 在首次 eager wide 调用时为每个 stream `cudaMalloc` 256×4 B
  （不在 capture 中分配；capture 前未分配时自动回退 separate reduce）。默认 ON 后首次
  9..32 列 verify 会多一次 1 KiB VRAM 分配（不改变 1300/850/1100/19000/1024 标准）。
- **启动 workspace/显存**：`startup.cpp` 的 `hc_wide_planned = wide_policy::enabled()` 现在默认
  true；`hc_mix_scratch` 对每个矩形取 `max(mix_capacity, hc_fused_pair_wide_workspace_bytes(hi))`。
  2048×256：wide(T=32)=548,864 B，mix(T=32)≈282,624 B（+266,240 B 最坏）；2560×320：
  wide(T=32)=849,920 B，mix(T=32)≈352,256 B（+497,664 B 最坏）；512×64 的 mix 仍更大。
  对 262K/C4 recipe（chunk 4096）`general_capacity` 由 `text_prefill` 的 mix 决定（未变）；
  对 chunk 很小（≤32）的配置，workspace plan 可能比 OFF 多 ≤0.85 MiB，进而经既有 tier gate
  反映到 fixed/workspace 与 free_after；band 常量、reserve/EC/KV 规则未改。门禁时请对比
  env off / default 的 `[stage] workspace` 与 `[tier-plan]` 行，确认无意外降带/拒绝。

### 5.2 门禁脚本注意事项（tools/gates 不在本任务写范围）

`tools/gates/hc_wide_three_tier_gates.py` 的 `clean_env()` 会**删除所有继承的 `NINFER_*`**，
而 `unfused`/PPL `default` 臂的 extras 为空。默认 ON 后这些臂将变成 default-wide（而非
unfused），`unfused vs wide` 对照失效。Lead 需在脚本中定义例如：

```python
UNFUSED = ["NINFER_HC_BF16TC=0", "NINFER_HC_BF16TC_NG4=0", "NINFER_HC_BF16TC_FUSE_RED=0"]
```

并把它用于 `unfused`/PPL `default` 臂（或新增 `baseline_off` 臂；PPL 的 `default` 与
`wide_env` 现在等价，应改为 `UNFUSED` vs 默认/wide_all）。`wide` 臂
（`WIDE_BASE + NG4=1`）还应加 `NINFER_HC_BF16TC_FUSE_RED=0` 才能单独代表“无融合 reduce”，
`wide_fuse_red` 仍用 `WIDE_ALL`。脚本改好后的门禁命令：

```powershell
$repo = 'H:\TeleAgentWorks\ninfer-4090-port\ninfer'
Set-Location $repo
# 默认（unset）：wide + NG4 + FUSE_RED 全开；脚本各臂自带显式 env
Remove-Item Env:NINFER_HC_BF16TC,Env:NINFER_HC_BF16TC_NG4,Env:NINFER_HC_BF16TC_FUSE_RED -ErrorAction SilentlyContinue
python tools\gates\hc_wide_three_tier_gates.py cli   --out .temp\hc-wide-task62 --artifact-kv flashnext=rk4v4
python tools\gates\hc_wide_three_tier_gates.py alloc --out .temp\hc-wide-task62 --artifact-kv flashnext=rk4v4
python .temp\qsa_stream\bench_mutex.py python tools\gates\hc_wide_three_tier_gates.py serve `
   --out .temp\hc-wide-task62 --contexts 32768,131072,262144 --concurrency 1,4,8 `
   --serve-spec mtp --serve-draft 7 --serve-kv-dtype rk4v4
```

（脚本未更新前，可手工在 `ninfer.exe`/`ninfer-serve.exe` 外包 env：`unfused` 三变量=0；
`default` 三变量 unset；`wide` base=1, NG4=0, FUSE_RED=0；`wide+NG4` base=1, NG4=1,
FUSE_RED=0；`all` 三变量=1。对 262K/C4/MTP k7、DFlash2 d6/d8/d12/d15、C1/C4/C8 各跑
24-id/PPL 与 serve needle，并加 `NINFER_ALLOC_DEBUG=1` 抓 workspace 对照。）

### 5.3 Lead 的 GPU 验收清单

1. 无 env（default-on）与显式 `NINFER_HC_BF16TC=0` 的 q4native 24-id greedy 对照
   （长 prompt + 短 prompt 9..32 各一组）；若 24-id 不一致，记录首差 index 与 token。
2. PPL：default-on vs off，short/long（脚本 PPL 套件），记录 |Δ|（预期 0 或极小）。
3. 长上下文 needle：C1/C4/C8 × 32K/128K/262K（至少 C4 262K、C1/C8 32K），default-on 与 off。
4. MTP k7：C1（T=8 不 wide）/C2（T=16 base）/C4（T=32 NG4）/C8（T=64 不 wide）各跑一次；
   DFlash2 d6/d8/d12/d15 对照（wide 命中 T 区间）。
5. FUSE_RED 专项：default-on 与 wide-only（FUSE_RED=0）输出/PPL 应一致；确认首次
   `cudaMalloc` 1 KiB 不触发 capture 失败（capture 前未分配走 separate reduce）。
6. 启动压力：§2 循环 40–100 次 + WER/crash_watch；若抓到 dump，按栈定位（当前无 dump）。
7. 启动计划对照：off / default / all-env 三组 `[stage] workspace` 与 `[tier-plan]`，确认
   262K/C4 无变化且 band/拒绝原因未变。

## 6. 风险 / 限制

- 0xC0000005 未抓到 dump，**不能宣称已根因定位或修复**；默认启用是按用户要求推进，残余风险
  用 §2 的 WER/crash_watch 继续跟踪。若崩溃栈落在 wide/FUSE_RED/`fuse_counters` 帧，需回退
  `NINFER_HC_BF16TC=0` 并另案修复；当前静态证据表明启动加载期代码与 wide env 无关。
- `wide` 默认 ON 使 `NINFER_HC_FUSED`（T=1 SIMT fused）仍是 opt-in OFF（本任务未改它），
  也保留 unfused `hc_combine_norm + hc_mix` 作为显式 opt-out；三套路径的数值契约不同。
- 默认 ON 改变 `startup.cpp` 的 `hc_wide_planned` 值；在极小 chunk 场景 workspace 计划可增加
  ≤0.85 MiB。未改 tier budget 常量/规则，但仍需 GPU/alloc 门禁确认没有触发 tight/拒绝回归。
- `tools/gates/hc_wide_three_tier_gates.py` 的 unfused arm 语义需 lead 更新（§5.2），否则
  default ON 会把对照基线变成 wide；该文件不在本任务写范围。
- 本任务验证：`test_fused_wide_host.cpp` 独立 MSVC 编译运行 **`fused wide policy: ok`**；
  `test_fused_wide_plan.cpp`、`test_fused_wide.cpp`、`test_fused_wide_host.cpp` MSVC `/Zs` 均
  exit 0（plan 测试单文件链接需完整 `ninfer_ops/ninfer_core`，未单文件链接运行；GPU parity
  代码只改 env，未运行）；`nvcc 13.5` 编译 `wide_pair.cu` 与 `kernel/fused_gr_wide.cu`
  （sm_89, C++20, rdc）均 exit 0；`git diff --check` exit 0。未做完整项目构建、未跑 GPU、
  未提交/部署。

## Lead 续验（round 7 收尾）

- 门禁脚本更新：`tools/gates/hc_wide_three_tier_gates.py` 的 `unfused`/default 臂改为显式
  `WIDE_OFF`（`NINFER_HC_BF16TC=0/_NG4=0/_FUSE_RED=0`），`wide` 臂
  `NINFER_HC_BF16TC=1/_NG4=1/_FUSE_RED=0`，`wide_fuse_red`/`WIDE_ALL` 三开关全 1；
  所有 HC wide 对照臂同时固定 `NINFER_DF2_TREE16_CAL=0`（Tree-16 已默认 ON，隔离 wide
  数值对照）；`SERVE_ENV_MAP` 新增 `default: []` 用于验证未设 HC env 的默认启用。
- CLI wide-active 对照：DFlash2 d8/d12/d15（verify width 9/13/16，q4native，rk4v4，
  1024 context，24 greedy ids）在 off / wide / all(FUSE_RED) / default 四臂全部逐位一致。
- HC 32K/C4 serve 门禁：`default` 与 `wide_fuse_red` 两臂 6/6 PASS（各 4/4 HTTP 200、
  needle 4/4）；`ninfer_hc_fused_wide_test` GPU PASS（`OK geometry 2560x320 T=24/T=32`,
  `fused wide parity: OK`）。
- 启动压力（`.temp/crash_watch.exe` 调试启动 + MiniDumpWriteDump）：显式 wide_fuse_red
  262K/C4 12/12 启动健康；默认 env（不设 NINFER_HC_BF16TC*）另跑 12 轮（见设计文档 §16.5），
  均无 AV/dump。WER LocalDumps 注册需管理员权限，当前会话被拒绝；可用命令保留在本文件 §2。
- 结论：默认启用按用户要求落地；0xC0000005 仍未定位到根因（无 dump、24 轮启动压力未复现）。
  默认标准未改；如后续复现，可显式 `NINFER_HC_BF16TC=0` 关闭 wide 并保留 dump 继续定帧。
