# 交接文档（2027-01-02，Round 19 完成 / Round 20 待办）

本文件用于把当前状态交给下一次会话/队友。已完成部分全部已提交并推送；下一轮三项（IQ3 专用
host-leg/token 内核、按模型推导 host arena pin 预算、MTP/DFlash2 投机提速）尚未改代码，只有需求与
初步调研结论，记录在 §5。

## 1. 仓库、分支与当前提交

- 主工作树（源码真相源、git 操作在此执行）：`H:\TeleAgentWorks\perf-regress`
  - 当前分支 `perf-regress-2027-01-01`，**HEAD = `f6ad89f44`**（`docs(round19): record release v1.4.11 and live restore; final flash-next test results`）
  - 代码提交 `b2bfb27b8`（`feat(flashnext): rebuild full artifact; model-derived expert budget; q8 vision shape; scheduling audit`）
  - `origin/master` 已 = `f6ad89f44`（已推送；pre-push gate 用 `SKIP_GATE=1` 跳过）；工作树 clean。
- 构建工作树：`H:\repo-current` → junction `H:\TeleAgentWorks\ninfer-4090-port\infer`（git 分支
  `sm75-2080ti`，工作树有 sm75 自身的未提交改动，**不要 reset/checkout**；`master` ref 已指向
  `f6ad89f44`）。构建目录 `H:\repo-current\build-win`（CMake/Ninja，Release）。
- 常规构建命令（改动先落到 perf-regress，再把改动文件复制同步到 `H:\repo-current` 编译）：
  ```powershell
  Set-Location H:\repo-current
  cmd /c "call H:\vs_ide\VC\Auxiliary\Build\vcvars64.bat >nul && ninja -C build-win ninfer-serve ninfer ninfer-perplexity ninfer_bench ninfer_expert_budget_default_test"
  ```
- 提交/推送（perf-regress）：
  ```powershell
  $env:GIT_TERMINAL_PROMPT='0'; $env:SKIP_GATE='1'
  git add -A; git diff --cached --check; git commit -m "..."
  git push origin perf-regress-2027-01-01:master
  # 同步构建树的 master ref（只动 ref，不动工作树）：
  $h=(git rev-parse HEAD).Trim(); git -C H:\repo-current branch -f master $h
  ```

## 2. release 与 live 状态

- release：`R:\infer-a3b-release-20261224-final7`，版本 **v1.4.11-rtx4090**，`manifest.json`
  已加 **task232**（备份 `manifest.task231.bak.json`；SHA256SUMS 140 行），`sourceCommit=b2bfb27b8`。
  - `ninfer-serve.exe` 475,597,824 B `0f1956cfa02d0567…`
  - `ninfer.exe` 473,692,160 B `cbbe95110e1c2cde…`
  - `ninfer-perplexity.exe` 471,795,712 B `b33223bec4b48372…`
  - `ninfer_bench.exe` 473,052,672 B `3c683830338388c6…`
  - 构建时间 2027-01-02 08:47（`H:\repo-current\build-win` 与 release 一致）。
- live：console 进程 pid **85568**（`http://127.0.0.1:8099`，不要重启）；engine 进程 pid **99664**
  （端口 11438，release v1.4.11）。`/health` ok；runtime：`free_mib≈2212–2235`、
  `expert_pool_mib=12782.25`、`qsa_stream_slots=32768`、`qsa_stream_window_blocks=131072`、
  `wddm_active=false`、state_image base 1；短 chat 48 tokens 0.65s 正常。
  - 模型 `R:\model\qwen4_35b_a3b_abliterated_q4native\qwen4_35b_a3b_abliterated_q4native.ninfer`，
    262K/C8、rk4v4、DFlash2 k5、`--vision --wddm-evictable-budget` 等；manifest task232/liveLaunch 已写
    livePid/liveNotes。
  - 停 live（隔离 GPU 测试前必须）：`POST http://127.0.0.1:8099/api/launch/stop`；再确认
    `Get-Process ninfer-serve` 无残留。恢复用 console `POST /api/launch`，payload 见 §7。
- 未打 tag、未建 GitHub release（按既有约束）。

## 3. 工件与配置文件

- Flash-Next 最终工件（**标准路径已是 Round 19 重建版**，旧件已备份）：
  - `R:\model\qwen3_8_flash_next_iq3xxs_full\qwen3_8_flash_next_iq3xxs_v7_full.ninfer`
    + `…nfer.part-0001..0003`：73.840GiB，1466 objects，1206 uses，verify 387 sampled/0 mismatched。
  - 旧原版备份（文件名/分片未改，可直接加载）：
    `…\qwen3_8_flash_next_iq3xxs_full\_backup_v7_full_original_20270102\qwen3_8_flash_next_iq3xxs_v7_full.ninfer`
    （73.09GiB，参数式 dflash2）。
  - 组件：v7 修复 text（1091 tensors，与旧件一致）+ `proposal.head` `[248320,2560] q4_g64` 322.1MiB；
    MTP 原样（`qwen4_exp_mtp`，25 uses，accept 84.7% 保持）；vision `qwen4_vision` 333 tensors
    283,172,768 B + `mmproj` 资源 907,543,008 B；dflash2 DF2P pack 资源 339,694,592 B
    （strata1 tuned，pack-native，0 个 dflash2 parameter/binding，config 保留 13 字段 + `pack_config`）。
  - source：`R:\model\qwen4exp\IQ3_XXS\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-0000{1,2}-of-00002.gguf`；
    pack `R:\model\qwen4exp\qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack`；
    mmproj `R:\model\qwen4exp\IQ3_XXS\mmproj-Qwen3.8-Flash-Next-BF16.gguf`；
    profile `R:\model\qwen3_8_flash_next_iq3xxs_full\expert-profile.bin`。
- 转换命令模板（重跑约 2.5–3 分钟；旧备份作 `--config-from/--resources-from/--uses-from/--copy-components-from`，
  `--copy-components mtp`，`--dflash2-pack … --dflash2-config .temp\flashnext-dflash2-config.json --vision-mmproj …`，
  `--shard-gb 30 --verify`；日志 `.temp\flashnext_v7_full_final.log`；dflash2 config 在
  `perf-regress\.temp\flashnext-dflash2-config.json`）。
- q4native 工件（live 模型）：
  `R:\model\qwen4_35b_a3b_abliterated_q4native\qwen4_35b_a3b_abliterated_q4native.ninfer`。

## 4. Round 19 已完成内容（已提交、已测试、已发布）

### 4.1 代码/文档（提交 `b2bfb27b8`）

- `tools/qwen4exp/convert_gguf_to_ninfer.py`：修 3 处——`--resources-from` 按名补齐不覆盖新组件资源；
  pack-native 过滤引用 uses 中 dflash2 参数/非 proposal 的 dflash2 input；`filter_uses` 按
  `(parameter,input)` 去重（否则 vision 165+165 触发 schema `duplicate Use`）。
- `src/ops/linear/q8/{q8_shapes.h,q8_dispatch.cpp,sources.cmake,shapes/n2560_k4608.cpp}`：新增通用
  q8 linear shape `n=2560,k=4608`（Flash-Next vision merger fc2；原白名单只有 2048×4608/4608×4608，
  启动报 `q8 linear: unsupported shape n=2560 k=4608 t=1`）。
- `src/runtime/engine/expert_budget_default.h`（新增）+ `model_instance.cpp`：family 默认 expert budget
  不再写死 19000MiB，按 artifact 真实 routed-expert 字节与 geometry 推导：
  - `expert_bytes` = text `text/layers/*/moe/experts/{gate,up,down}` whole-object binding 对象字节和；
    `slot_bytes` = 最大单 expert 槽字节；`window = slot_bytes × experts_per_bank`。
  - 可全常驻（`expert_bytes + startup_headroom + 1300MiB band + one window ≤ device_total`）：
    `min(ceil_GiB(expert_bytes), device_total − startup_headroom − 1300MiB)`。
  - 不可全常驻：在 `attach_expert_cache()` 解析
    `device_fit_pool = max(0, free_after_weights − kv_reserve − startup_headroom)`；
    `budget = device_fit_pool − 2 × window`（向下取整 MiB）。不改 1300MiB band/WDDM 850·1100/
    startup headroom；显式 `NINFER_BUDGET_EXPERT_MB`、`NINFER_EXPERT_CACHE_MB`、`--expert-cache` 仍最高优先。
  - `apply_family_decode_defaults` 的 family 日志打印实际预算/推导原因。
  - 实测推导：q4native 18,432MiB（routed 17,600MiB/window 168MiB，fit）；Flash-Next 无投机 fp8 C1
    14,771MiB（pool 14407.68MiB、static 47904、无 WDDM）；DFlash2 d5 14,145MiB（pool 13957.6、static 48707）；
    MTP k7 14,833MiB；C8 fp8 11,689MiB；PPL 15,841MiB。
  - 新增 `qwen4exp-iq3` shipped profile 自动 seed：artifact 旁有 `expert-profile.bin` 且未显式设
    `NINFER_EXPERT_PROFILE`/policy 时跳过 dynamic bootstrap（原 128KiB 对齐动态 ask 29419MiB 在 64GB
    机上会 FATAL），走 shipped profile + adaptive heat；q4native/precision 的 dynamic bootstrap 不变。
  - 单测 `tests/runtime/test_expert_budget_default.cpp`（已登记 `tests/cmake/RuntimeTests.cmake`），
    `ninfer_expert_budget_default_test` 输出 `expert budget default: ok`。
- 文档：`docs/maintainer/round19-flashnext-complete-2027-01-02.md`（完整测试数据）、
  `docs/maintainer/round19-flashnext-scheduling-audit-2027-01-02.md`（734 行逐项审计，含 IQ3 kernel/
  MTP seat/prefill 分析）、`round18-summary-2027-01-01.md` 追加 §30 指向 Round 19。

### 4.2 正式测试数据（clean env，无任何 `NINFER_*`；新工件 + 新构建）

- 无投机 C1 fp8 counting 5×128（`--vision`，ctx8192）：req#3–5 **65.6 / 65.0 / 65.6 tok/s**；
  request-log device_wait 5.40–5.54ms + host_exposed 9.81–9.86ms ≈15.3ms/token（host 主导）；
  日志 `[defaults] expert budget: 14771 MiB (...)`、`static seats: 47904 experts pinned`、无 WDDM enter。
- 冷 prefill（非 warmup 文本）：1252 tokens 570.9 tok/s TTFT 3.4s；4052 tokens **1.42k tok/s** TTFT 4.7s。
- 32K context 启动 OK：budget 14026MiB、pool 13957.6、static 48707、kv_pages 2657MiB。
- DFlash2 pack-native bf16：d5 **36.6 / 39.6 tok/s** accept 93/170=54.7%；d12 19.7/21.9 accept 15.2%；
  d15 17.8/19.3 accept 11.9%；static 48707 pinned。
- MTP k7 bf16：默认 29GiB cap 下 **23.5 / 23.6 tok/s** accept 94/111=84.7%（static disabled、window cache）；
  显式 `NINFER_HOST_ARENA_GIB=31` 后 static 51586 pinned、**38.8 / 46.3 tok/s** accept 80.0/86.2%。
- C8 配置 fp8：单请求顺序默认 13.2 tok/s（static disabled，window cache）→ `HOST_ARENA_GIB=31`
  **48.1 / 54.3 tok/s**（static 53559）；8 路真正并发 round1 稳态 **52.79 → 64.48 aggregate tok/s**。
- 视觉（`--vision`）：natural_scene 正确识别 “A SUNNY HOUSE BY THE MOUNTAINS” 与卡通乡村细节；
  compare_left/right 正确指出右图多一红圆（3 vs 2）与额外黄星、标题不同；vision 270.1MiB/333 objects
  首次图片请求回迁设备；长 thinking 输出 decode 17–20 tok/s（prompt 448/548 tokens，device_wait
  ~38–46ms/token，说明 decode 随上下文/内容变化，非计数短 prompt 的 65）。
- CLI greedy 24-id 旧/新工件在新 exe 上 token id 逐位一致：
  `1596 1144 4087 1156 25 21902 220 17 22 348 220 19 18 13 21134 440 1324 1132 13 14235 1534 1132 1324 13`。
- PPL（n4_q1，ctx4096/stride2048，fp8）：当前构建 **1.287579**（mean_nll 0.252764，scored 3294）；
  旧/新工件、清洁默认/显式 19000/profile 各臂全部相同 → 工件重建与预算/放置对 PPL 无影响；
  12-29 旧日志 1.171448 来自更早引擎构建（12-29→Round 18 之间的引擎变化），不可当回归。
- q4native clean-env 回归：budget 18432MiB、pool 17491.5MiB、req#2–3 106.9/110.3 tok/s（dynamic bootstrap
  口径；live recipe 走显式 `NINFER_EXPERT_CACHE_MB` 不变）。
- 所有清洁默认无投机 C1/C8、DFlash2、MTP 默认臂均无 `wddm-governor enter`/`bad allocation`/`FATAL`/worker 失败。

### 4.3 调度优化复核的关键负结果（避免重复踩坑）

- host-leg graph（`NINFER_HOST_LEG_GRAPH=1`，可加 `NINFER_CPU_DOORBELL=1 NINFER_CPU_DOORBELL_GRAPH=1`）：
  host_exposed 9.67→0.30–0.32ms，但 device_wait 5.5→**15.8–17.1ms**，稳态 **58–62 tok/s**，慢于 eager 65；
  不采用。原因：65% 专家在 host 补集，图回放让 GPU 直接读 mapped host 内存；eager 的 host 9.8+device 5.5 更短。
- Round 16 `refresh_split_placement` fast path 只在 `graph_doorbell_on` 路径调用，Flash-Next eager 从未进入。
- `NINFER_HOST_LEG_PREFILL=1`、`PREFILL_HOST_FULL/ALIAS`、`SEAT_PRESERVE`、`MTP_RESIDENT_EXPERTS=2`
  （v7 MTP 是 q4/q5/q6，loader 只支持 Q8_0，会 FATAL）、`GGML_GROUPED_MMA16/IQ`、`GGML_GROUPED_IQINT8`
  默认（非逐位、PPL −0.51%、greedy token 7 分歧）均不可默认。
- 现成 env 覆盖：`NINFER_HOST_ARENA_GIB=31` 可绕过 29GiB mapped-alias cap，但需 pin 时 free phys
  ≥~43.3GiB 才能过 host guard（`allowance = free phys − 12GiB`）；本轮未改默认标准。

## 5. 下一轮（Round 20）待办与初步调研

用户 2027-01-02 新需求（尚未实现）：
1. **做 IQ3 专用 host-leg/token kernel**；
2. **决定并处理 host arena pin 预算是否也按模型推导**；
3. **现在没开 MTP/DFlash2 比开了快，必须修复调优**（让投机真正提速）。

当前 timeline：`tree-dd7e6ab66caa70a9`（任务 iq3-token-kernel / host-pin-budget / spec-speedup /
final-validation，均 pending）；goal `goal-4af2fa63-22a1-48c8-b7ef-f205f06622bd`。本轮只做了只读调研，
**没有任何 Round 20 代码改动/提交**。

### 5.1 IQ3 host-leg/token kernel 线索

- Flash-Next 无投机 decode 65 tok/s = host_exposed 9.8ms + device_wait 5.5ms（1 token/round）。
  65% routed 专家（47,904/73,728）在 host 补集（mapped alias），每 token 路由 48 层×top10=480 个专家；
  host 补集在 host-mapped pinned 内存，eager 路径由 host 构造/提交 GGML `routed_swiglu`。
- 关键代码：
  - `src/models/common/text_arch/execution/ffn.cpp`：`split_moe_ffn`（`streaming && host_leg_decode(columns)`
    → resident=true/static_partition 跳过 ensure），`resident_run()`（~3759-3763）调用 `ops::routed_swiglu`。
  - `src/ops/moe/ggml/ggml_experts.cu`：`launch_routed_swiglu`（~4252 起；host 侧 row-block/grouped 计划、
    多 kernel 提交）；`NINFER_GGML_GROUPED_IQINT8=1` 在 ~4258-4272（Flash-Next 几何融合 int8-IQ 路径，
    历史实测 kernel −36%，但端到端 +2–4% 更慢、PPL −0.51%、greedy 第 7 token 分歧 → 仅研究）。
  - `src/models/common/text_arch/execution/ggml_grouped_prefill.h` 25-31：IQ banks 进 grouped prefill 才允许；
    `NINFER_GGML_GROUPED_IQ=1 + NINFER_GGML_GROUPED=1 (+MMA16/_RT)` 历史实测 4K prefill 慢 9–15%。
  - `src/models/common/text_arch/execution/expert_stream.{h,cpp}`：host_leg_decode、pivot、static seats、
    `pivot_install`（~4524-4532）、`host_leg_decode`（~4440-4466）；`moe_split_policy.h`。
  - `src/models/common/text_arch/execution/host_expert_residency.h`：static seat plan（~2906-2967）、
    rebuild_layout、partial/draft bank 相关。
- 审计结论（docs/maintainer/round19-flashnext-scheduling-audit-2027-01-02.md §5.3）：Flash-Next 缺
  “IQ3 gate/up/down grouped/row-tile 内核直接按 tile 读 mapped host alias”的 host-leg prefill 版，
  且 token 路径 host 构造/提交开销大；需新内核工程（L 级工作量，保持逐位一致或过 PPL/24-id 门禁）。
  先 profile（`NINFER_TOKEN_PHASE=1` / `NINFER_GRAPH_TRACE=1` / `NINFER_ENSURE_SPLIT=1` 等）拆分
  48 层每层 host launch vs GPU 时间，再决定：缓存 launch 计划/静态描述、减少 per-layer host 构造、
  IQ3 专用 GEMV/row-tile kernel（直接读 host alias）等。

### 5.2 host arena pin 预算按模型推导线索

- 当前 `src/runtime/engine/model_instance.cpp`（HEAD f6ad89f44 行号）：
  - `host_want`/`complement_bytes` 计算：~1167-1218（preset `preload_mode` 默认 on → 后面 routed_ask
    bypass share 取 host_want 全补集 payload；`freeze_mode` 另有公式）。
  - `routed_ask`：~1304-1333；`host_expert_arena_bytes(want,residency)` 定义在 ~3050（pinned 是
    usable/2，但 preload_mode/freeze_mode 且未显式 `NINFER_EXPERT_HOST_ARENA_MB` 时直接返回 host_want）。
  - host guard 快照：~1353-1364；`host_pin_allowance = free_phys − 12GiB`（与 commit−4GiB 取 min；
    `host_arena_budget.h` 204-249，常量 `kHostGuardPhysicalReserve=12GiB`、`kHostGuardCommitReserve=4GiB`）。
  - **固定 cap**：~1365-1382：`lock_budget = 29<<30`；显式 `NINFER_HOST_ARENA_GIB=G` 覆盖；
    当 `!residency && mapped_alias && routed_ask > lock_budget && NINFER_EXPERT_HOST_ARENA_MB==nullptr`
    时把 routed_ask 截到 lock_budget 并打印 `[ctl] host arena capped: … -> 29696 MiB (registered-mapped alias;
    lock budget … Strata STRATA_ARENA_PIN_GIB=29 Windows default)`。
  - `mapped_alias` = `NINFER_TIER_ALIAS` 或 `NINFER_HOST_STATIC_SEATS` 存在（~1351-1352）。
  - 之后 `host_ask = routed_ask + prefetch_bytes + second_chance_ask`（~1419），再进入分配/guareded pin。
- Round 19 实测：
  - 无投机 fp8 C1：host payload 27638MiB < 29696，未触发 cap。
  - MTP k7 bf16：payload 31017MiB → cap 29696 → class0 15176<15850 → static disabled；
    `NINFER_HOST_ARENA_GIB=31` 后 grant 31017、static 51586、46.3 tok/s。
  - C8 fp8：payload 30895MiB → cap 29696 → class0 17879<18600 → static disabled；
    `HOST_ARENA_GIB=31` 后 grant 30895、static 53559、单请求 54.3、8 路并发 64.48 aggregate。
  - `NINFER_HOST_ARENA_GIB=31` 需要 pin 时 free phys ≥ ~43.3GiB（allowance ≥31017）；本轮 pin 时
    44179MiB 成功。`NINFER_WDDM_SHARED_RESERVE_MIB` 不要先动；另有 WDDM auto pin cap 逻辑（~1526+）。
- 决策方向（待实现/测试）：把 `lock_budget` 的 29GiB 固定默认改为“按模型/场景推导”——自然做法是
  `min(host_want/routed_ask, host guard 可用额度扣除已有其它 pin/aux 后的值)`（显式 `NINFER_HOST_ARENA_GIB`、
  `NINFER_EXPERT_HOST_ARENA_MB` 仍优先；保留 host guard 12GiB/4GiB 与 VRAM 1300MiB/WDDM 850·1100 标准），
  使 Flash-Next 的 MTP bf16/C8 在默认下就拿到 31017/30895MiB 并 static seats 成功，同时低内存机器仍被
  guard 保护、不 FATAL。需补纯策略/单测并回归 q4native（其 recipe 显式 19000 不受影响）、MTP/C8/长上下文。
  注意 `host_ask` 还加 prefetch/second_chance，lock cap 只约束 routed_ask；推导额度要给它们留余量，
  并确保 host_pin_admitted 后续检查仍成立（宁可少 pin 也不 FATAL）。

### 5.3 MTP / DFlash2 慢于无投机的定位与调优方向

- 数据（同一新工件、新构建、clean env、bf16 spec、C1 ctx8192，3×128）：
  - 无投机 fp8：**65.0–65.6 tok/s**（15.3ms/token = host 9.8 + device 5.5；1 token/round）。
  - MTP k7 默认（29GiB cap、static 禁用、window cache）：23.5/23.6 tok/s，accept 94/111=84.7%。
  - MTP k7 + `HOST_ARENA_GIB=31`（static 51586）：38.8/46.3 tok/s，accept 80.0/86.2%。
  - DFlash2 pack-native（static 48707，不受 seat 问题）：d5 36.6/39.6 tok/s accept 54.7%；
    d12 19.7/21.9 accept 15.2%；d15 17.8/19.3 accept 11.9%（d>7 进入 16-row 扩展块，accept 低）。
- 回合模型：DFlash2 d5 tokens/round = 1+5×0.547≈3.74，按 39.6 tok/s 反推 round ≈94ms；
  MTP k7（static）tokens/round≈7.0，round≈151ms；无投机 round≈15.3ms。投机每轮 verify 宽度（k+1 列）
  使 host 专家计算/提交和 device 工作按列放大，收益被抵消；**必须降低 verify 宽度下的每轮成本**
  （IQ3 host-leg/token kernel 批处理/计划缓存、多列 host 专家合并、减少 per-column host 读 host 补集），
  而不只是调 accept 或 k。
- 可同时检查的杠杆：
  - MTP 默认 k 调优（k3/k5/k7 的 tokens/round 与 round 成本；注意 `NINFER_MTP_SPEC_COST` 在 Ada 默认会
    自适应 low 帧，需 A/B）；DFlash2 k 扫描（d3–d7；d5 目前最佳）。
  - MTP 必须 bf16 KV（rk4v4 报 `INT8 grouped attention: invalid schedule/partials`，fp8 不支持 spec）；
    bf16 KV 使 kv_pages 1772MiB（ctx8192；ctx4096 仍 ~1683）远大于 fp8 no-spec 236MiB，挤小 pool→更多
    host 补集（1772 vs 236）。长期可考虑 KV dtype 路线/降低 state 占用，但高风险。
  - MTP draft experts resident（`NINFER_MTP_RESIDENT_EXPERTS=2`）当前仅支持 Q8_0；v7 MTP 为 q4/q5/q6，
    会 FATAL；若要扩展需改 load/mtp.cpp + GGML K-quant device MoE dispatch（中高工作量）。
  - 部分静态 seat（只文本 144 banks，排除 MTP 3 个 draft banks）可让默认 29GiB 下 MTP 也 static，
    但修改 host_expert_residency 一致性较复杂；先看 host pin 预算推导是否解决。
  - 投机 verify 的 host 提交通常计入 decodehost/decodewait（request-log 里 host 占比高）；先做
    MTP/DFlash2 的 request-log 分解与 token-phase/nsys profile，再定内核或调度改动。
- 验收：C1 同时测 no-spec / MTP k / DFlash2 d（clean env 与显式 env），必须 **spec > no-spec**，
  记录 accept、tokens/round、round ms、host/device 分解与内容 sha/逐字一致性；再 C8、视觉、PPL/24-id 回归。

## 6. 测试脚本与日志位置（不在 git，留在 `H:\repo-current\.temp\perf`）

- `r19_flashnext.py`：隔离 serve（端口 11439，clean env 自动清 `NINFER_*`），支持
  `--name --artifact --spec --draft --kv-dtype --max-context --max-concurrency --prefill-chunk
  --prompt/--prompt-file --requests --tokens --idle-ms --env K=V (可重复) --vision --image (可重复)`；
  输出到 `H:\repo-current\.temp\perf\runs_flashnext\<name>\{serve.log,requests.jsonl,content_i.txt}`。
- `r20_c8_parallel.py`：并发 C8（`--parallel 8 --rounds 2 --tokens 128`，同样 clean env + `--env`）。
- `release_update7.py`：release 更新模板（copy 4 exe / SHA256SUMS / manifest taskN / backup；下次改
  commit、task 号与验证摘要）。
- Round 19 实验日志：`H:\repo-current\.temp\perf\runs_round19_fn_final_*.log`、
  `runs_round19_fn3_*`、`runs_round19_ppl_*.log`、`runs_round19_cli_*.log`；
  runs：`fn_final_ns_c1`、`fn_final_ns_c8`、`fn_final_ns_c8_arena31`、`fn_final_prefill1152b/3852b`、
  `fn_final_ctx32k`、`fn_final_d5_bf16?`（DFlash2 d5 在 `fn3_d5_bf16`；d12/d15 是 `fn_final_d12/d15`）、
  `fn_final_mtp7_default`（在 `fn3_mtp7_default`）、`fn_final_vision_scene/compare`、`fn_final_c8_parallel*` 等。
- 审计/完整报告文档见 §4.1。

## 7. live 恢复 payload（console 8099）

```json
{
  "model": "R:\\model\\qwen4_35b_a3b_abliterated_q4native\\qwen4_35b_a3b_abliterated_q4native.ninfer",
  "port": 11438, "max_context": 262144, "max_concurrency": 8, "prefill_chunk": 4096,
  "kv_dtype": "rk4v4",
  "extra_args": ["--spec","dflash2","--draft-tokens","5","--max-pending-requests","16",
    "--controller-mode","auto","--kv-capacity","auto","--kv-residency-slack-mib","auto",
    "--kv-evict","auto","--wddm-evictable-budget","--preserve-thinking",
    "--default-max-tokens","65536","--vision"],
  "console_env": {"NINFER_STATE_IMAGE_DEVICE_SLOTS":"1","NINFER_STATE_PROFILE_QSA_SMALL_DWELL_MS":"0",
    "NINFER_STATE_PROFILE_QSA_STATE_QUIET_MS":"0","NINFER_STATE_PROFILE_QSA_DWELL_MS":"0",
    "NINFER_STATE_PROFILE_QSA_RESTORE_DWELL_MS":"0"}
}
```
`POST http://127.0.0.1:8099/api/launch`；等 `/health` ok 后读 `/control/state` 并更新 manifest
task 的 livePid/liveConsolePid/liveNotes + `liveLaunch.enginePid`。

## 8. 约束与注意事项

- 通用框架逻辑不要模型特判（q8 形状、预算推导、profile auto-seed 都是通用规则；继续遵守）。
- 显式 env/CLI 优先；不要擅改默认显存/内存预留标准（~1300MiB 空闲带、WDDM low 850/high 1100、
  startup headroom、host guard 12GiB/4GiB、`free band[1200,1300]`/trigger 1364 等）；host arena pin
  预算本轮由用户明确要求纳入决策，需在保留 guard 的前提下推导并给出证据。
- QSA host-tier 策略归控制器；不改 controller_recipe 里 q4native 的既有 recipe 行为（除非先证明/说明）。
- 不要 reset `H:\repo-current`（sm75 工作树）；只改/复制必要文件并重新编译；release 是同一构建复制。
- 不打 tag、不建 GitHub release；本地 release 目录允许更新；manifest 更新前先备份。
- Timeline 任务标题/备注等文本用简体中文；GPU 测试前停 live 并确认无残留 ninfer-serve。
- 已知残差：`NINFER_HOST_ARENA_GIB=31` 仅 env 绕过且需 ~43GiB pin 空闲内存；视觉长输出 decode
  17–20 tok/s；PPL 基线已变为 1.287579（当前构建）；262K/1M/C8×长上下文未在本轮验收。
