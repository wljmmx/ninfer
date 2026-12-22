# 六 artifact 的运行时显存溢出、KV 溢出与运行时状态切换能力（2026-12-22）

- 审计状态：**只读审计**；不发生 runtime 改动，不 build，不跑 GPU。基线 HEAD `308b8ce64`（final3, runtime build `ad35a24eb`，serve `93F6D851…`）；如非特指，数字来自 `.temp/stability_ttft/mx/` 的六 artifact 矩阵（final3 build；q4native/e2/Flash 为 `7e03fbb1e`，precision 为 `ad35a24eb`；见 `qwen4-variant-stability-matrix-2026-12-21.md`）。
- 六 artifact（下文短名）：`Q4-q4native`=`qwen4_35b_a3b_q4native.ninfer`，`Q4-precision`=`qwen4_35b_a3b.ninfer`，`Q4-e2`=`qwen4_35b_a3b_e2.ninfer`，`Q4X-IQ3`=`qwen3_8_flash_next_iq3xxs_full.ninfer`，`Q4X-e2v5`=`qwen3_8_flash_next_v5_e2.ninfer`，`Q4X-native`=`qwen3_8_flash_next_iq3xxs_native_full.ninfer`。
- 口径：矩阵的命令是 serve `--controller-mode auto --kv-capacity auto --kv-residency-slack-mib auto --kv-evict auto --wddm-evictable-budget --spec none --default-max-tokens 32 --max-context 262144`（Qwen4 三变体）或按 prompt 设 `max-context` 8192/33280/262144（Flash-Next），clean env 只加 `NINFER_CONTROLLER_RECIPE=1`（Qwen4 三变体）；**该 env 是 opt-in，不是默认**。无 recipe 的干净 q4native 见 `.temp/bench-regress/continuous/final3b_clean4k.err`。
- 关键结论：**六者都有 expert host tier（默认），并且都有 runtime artifact-SSD 读回/上传证据**；但 host 是 pinned 还是 pageable、有没有 CPU split、KV 是否在 RAM/SSD 溢出，并不相同。**没有任何 artifact 有已验证的 runtime KV→SSD 溢出**（`NINFER_KV_SPILL_MB` 代码路径在，但无端到端证据）；`NINFER_KV_TIER_DIR` 与 LMCache 是**跨进程前缀恢复**，不是显存不足时的 runtime spill。
- **更正（2026-12-22 10:xx，CPU-only 复核；task-17/lead）**：Qwen4Exp 三件（`Q4X-IQ3` / `Q4X-e2v5` /
  `Q4X-native`）**不是 `per_expert_objects`**——只有 `Q4-e2`（Qwen4-35B e2）打印
  `[defaults] ... per-expert native experts (e2); resident-expert family defaults skipped`；Qwen4Exp 三件
  打印 generic family defaults 行并有 `[pivot]` 输出。它们走 generic family defaults
  （`NINFER_STATIC_PLACEMENT=1`、`NINFER_TIER_ALIAS=1`、`NINFER_HOST_FULL_PIN=1`、
  `NINFER_QWEN4EXP_LEGACY_STATIC_SEATS=1`），QSA streamed 在 `max_context`≥128k 由 controller auto
  **本来就默认开启**。因此 task-17 的 `4a8965d4a`（删 per-expert 的 `NINFER_QSA_STREAMED=0` + QSA helper
  调 per-expert）**只影响 Q4-35B e2**，不改变 Qwen4Exp 三件的默认。下文的“Q4X e2v5/native 默认
  QSA_STREAMED=0（per-expert）”是审计时的误归因（第 2 节 QSA row / §5 的措辞已按此更正）；
  native 262k 的 static 几何不可行见 controller-wire 的 generic feasibility gate（主文档 §268，`e126e2cfe`）。

## 0. 结论（先回答用户的三个问题）

1. **runtime 显存不足时 expert 溢到 host RAM/SSD？** 六者都有可用的 host expert tier，且都在矩阵/干净运行里出现过 runtime upload 的 artifact-SSD 读回（`[upload-src]` 的 `ssd=`）。但 tier 形态不同：`Q4-q4native / Q4-precision / Q4-e2 / Q4X-IQ3` 是 **pinned host**；`Q4X-e2v5 / Q4X-native` 是 **pageable host**（`[ctl] host tier pin: pinned=0`），因为 payload 超过可用 RAM。**更正上一版结论：q4native 不是“无 host expert tier”。** 它在干净无 recipe、无 expert-profile 时也有 host tier（`NINFER_BUDGET_EXPERT_MB=19000` 默认 → `[ctl] host tier: mode=pinned payload=5440 MiB`、pool 16986 MiB、host slots 8160；`.temp/bench-regress/continuous/final3b_clean4k.err:62,78,83,89`）；带 recipe 的矩阵里是 pinned 19000 MiB、pool 15977 MiB、host slots 31447（`mx_qwen4_q4native_4k_c1.err:97,110,114,122`）。`[experts] ... host=0` 只表示没有 `HostExpertReader`，**不是没有 host tier**（`model_instance.cpp:574` 的 host_tier 是 `expert_host_source`；tier 自身由 `host_tier_wanted = short_pool && !streams.empty()` 建立，`:996-1008,1392`）。代码锚：默认 budget `:3871`；host tier 日志 `:1020-1033`。
2. **runtime 状态切换？** 不是六者统一具备。
   - `/control/mode` 的 live 调度字段对所有引擎是通用控制器能力，但 **recipe 启动 profile、WDDM governor、adaptive hot-set 只对 Qwen4 三变体的受支持 262k recipe 场景**生效（`NINFER_CONTROLLER_RECIPE=1` 且 recipe 实际 applied）。Flash-Next 三件在矩阵中为 `grep= n/a / wddm_free=-1`（无 recipe、无 governor、无 hot-set；adaptive gate 只 q4native/precision，`model_instance.cpp:2852-2858`）。
   - WDDM governor 在 final3：三 Qwen4 变体 `enabled=true`；precision `active=true, pool_shrinks=1`（18280→17807 floor），q4native/e2 在矩阵中 `active=false, pool_shrinks=0`（release notes:48-55；state0 JSON）。governor 是 **runtime**，可在低 free 时切 effective mode→stable、并发→1、释放 retained cache、idle 时缩 expert pool 并释放/重捕 whole-step decode graph；**pool 缩是一路直到重启**。startup `auto-safe` 只是 q4native 的启动期降档（§4）。
   - adaptive hot-set（final3，controller 状态机）：q4native 与 precision 默认 `adaptive=true`（q4native dynamic bootstrap→profiled；precision auto-seed prior→adaptive）；e2 `adaptive=false`；Flash-Next 被 gate 排除。属于 idle 边界重排 static seats，不是“扩容/缩容”即时切换。
3. **KV 显存不足溢出 RAM/SSD？**
   - **RAM**：有。QSA streamed 的 host tier 是主路径（q4native/precision 在 `max-context=262144` 时打开：10 QSA layers，`host_total_mib=1360`，`host_tiered=1`；4k prompt 也会因 max_context 阈值在启动时分配）；legacy `host_kv_store`（host context budget，默认取一半可用 RAM，lazy）也存在，q4native 262k 结束时 `[host-kv] extents=7 pinned=448 MiB`。但 `Q4-e2` 的 QSA streamed 默认关（per-expert 产物，`NINFER_QSA_STREAMED=0`），KV 全 Device（declared=4682=logical=resident）——**没有 KV overflow**；Q4X-e2v5/native 同理默认关；Q4X-IQ3 测试的 max_context=8192/33280 低于 auto 阈值 128k，KV 全 Device；**Flash-Next 262k 未测**。
   - **SSD**：**无已验证的 runtime KV→SSD spill**。`NINFER_KV_SPILL_MB` 在 `HostKVExtentStore` 上挂 `KVSpillFile`（`program_impl.cpp:384-405`），默认关；只作用于 legacy `host_kv_store`，**不作用于 QSA streamed host tier**；仓库中没有端到端运行证据（只有 unit `tests/test_kv_spill_file.cpp`）。
   - `NINFER_KV_TIER_DIR`（DiskKvTier）与 LMCache 都是**跨进程前缀恢复**（capture 时 store，新进程 restore），不是 VRAM 压力下的 spill。当前 task-13（stability-ttft）final3 实测 interim：**q4native、precision 的 LMCache T1/T2 通过；e2 与三个 Flash-Next 仍未跑完**（T1/T2 fresh restore；pass 的具体 cached/TTFT 以 task-13 最终报告为准）。`NINFER_KV_TIER_DIR` 不在 task-13 范围；旧 §188/190/207 只有 q4native 262k 的跨进程证据，六件全覆盖未做。

## 1. Expert 权重：VRAM / host RAM / artifact（SSD）/ CPU

默认来源：family defaults 对所有 Qwen4/Qwen4Exp 都设 `NINFER_BUDGET_EXPERT_MB=19000`（`model_instance.cpp:3871`，未显式命名 expert budget 时）；当 expert pool < 该 family 的专家总数（short_pool）就创建 host tier（`:996-1008,1392`）。`NINFER_EXPERT_HOST` 只控制是否用 `HostExpertReader`（`:2498-2500`），不是 host tier 开关。`NINFER_EXPERT_HOST_MODE` 可在 auto/pinned/pageable 中选择（`host_arena_budget.h`；pageable 在 payload 超过 RAM 时自动选中）。

| artifact | 默认设备 expert pool | host RAM tier（矩阵 4k C1，实测） | artifact SSD runtime 读回 | CPU 路径 |
|---|---:|---|---|---|
| **Q4-q4native** | clean（无 recipe/无 profile）：pool **16986 MiB**，host pinned **5440 MiB**，host slots 8160；有 recipe：pool **15977 MiB**，host pinned **19000 MiB**，host slots 31447 | pinned（两态都）。clean 4k 的 `[upload-src]` 累计 `ram=30388 MB, ssd=15056 MB`；recipe 4k 的 log 无 `[upload-src]` 行（不能据此说无读取，见注） | 有：clean 4k 累计 ssd 15056 MB | groupwise-int8 CPU 半路径存在；recipe 设 `NINFER_CPU_SPLIT_FAST=1`；通用 `NINFER_CPU_PATH_POLICY=on`+`NINFER_CPU_LEG_ACT=on` 是 opt-in（曾有负 A/B 6.38→2.48 tok/s） |
| **Q4-precision** | pool **18280 MiB** | pinned **26973 MiB**（routed 2997 + read-ahead 10656 + second-chance 13320）；host slots 38876（4316 routed + 15360 read-ahead）；40/40 layers | 有：4k 序列 `[upload-src]` 累计 `ram=0.000 MB, ssd=21449.610 MB`（272 轮前后） | host-leg（`NINFER_HOST_LEG_PREFILL=1` 默认；host alias 直接读，不是 CPU 计算）；host complement CPU-split 未作为默认；通用 CPU leg 仍 opt-in |
| **Q4-e2** | pool **15977 MiB**（`NINFER_QSA_STREAMED=0`；e2 per-expert） | pinned **6320 MiB**；host slots **9480**（4k 矩阵；比 release note 的 10,800/30,720=35% 小，随配置变化；均 <55%） | 有：4k 累计 `ram=19566 MB, ssd=3734 MB` | host complement 有 CPU split 半路径（release notes:1074-1076，native e2）；matrix 无显式 CPU 行；通用 CPU leg opt-in |
| **Q4X-IQ3** | pool **16208 MiB**（Qwen4Exp family；12 QSA） | pinned **25776 MiB**；host slots **44674**；host free 17.9–24.6 GB | 有且大：4k 累计 `ram=17086 MB, ssd=44082 MB`；prefill `[upload-src]` 主要来自 artifact | 通用 CPU leg opt-in；矩阵默认没有 CPU 半 |
| **Q4X-e2v5** | pool **16236 MiB**（per-expert e2；118GB artifact） | **pageable 57492 MiB**，pinned=0（先请求 pinned、payload 超过 RAM 后落 pageable）；host slots 57024；host free 仅 1.56–2.20 GB | 有：4k 累计 `ram=234904 MB, ssd=16007 MB`；4k host0=4，32k host0=20、hang=3 | 通用 CPU leg opt-in；e2 v5 未计入 host-leg 默认证据；**慢边界配置，非稳定生产** |
| **Q4X-native** | pool **16236 MiB**（native full per-expert） | **pageable 29696 MiB**（grant limited；payload 51417 MiB），pinned=0；host slots 32657；host free 20.9–21.6 GB | 有：4k 累计 `ram=95710 MB, ssd=75612 MB`；preheat arena refusal 60/61（非 fatal） | 通用 CPU leg opt-in；无 CPU 半默认证据 |

注：
- `[upload-src]` 的 `ram`/`ssd` 是**上传源**统计；`ram=0, ssd=...` 表示 GPU miss 的上传来自 artifact 映射，不表示 host tier 不存在（precision 的 host tier 是 pinned 26973 MiB）。recipe q4native 的 4k log 没有 `[upload-src]` 行，不能反过来证明零 SSD；它的 clean（非 recipe）4k 明确有 ssd 15056 MB。
- **host tier 是预先分配的 tiers，不是临时 OOM 才 spill**；运行时能改的是 WDDM governor 对 device pool 的 shrink（precision active），不是把任意新专家搬去 host。shrink 后 precision 的 host tier 不变（pin 26973，仍 40/40 layers），新 miss 的 GPU 上传依旧从 artifact SSD 来（`[upload-src] ssd`）；`host-leg` 负责 host 分区被设备直接寻址，CPU 半路径是另一条 opt-in。
- CPU：`NINFER_CPU_PATH_POLICY=on` + `NINFER_CPU_LEG_ACT=on` 是 exact 两个 env（`cpu_path_policy.h:106`、`expert_stream.cpp:5336-5340`），默认 off；`expert_stream.cpp:5329-5335` 记录过 policy+leg 6.38→2.48 tok/s 的负 A/B。不要把它写成“默认 CPU 溢出计算”。

## 2. KV：RAM / SSD 的机制、默认与否、适用范围

| 机制 | 它是什么 | 默认/opt-in；触发 | 六件证据 |
|---|---|---|---|
| QSA streamed `host tier` | QSA streamed 运行时把 4-token block 的 host authority（KV + QSA index planes）放在 host RAM；device 只留 slots/索引，按需读 | 由 `max_context` 与 controller mode 决定：auto ≥128k，stable ≥262k，performance ≥64k；`NINFER_QSA_STREAMED=0/1` 可覆盖。**不是按 free VRAM 动态触发**。**更正**：只有 per-expert 的 `Q4-e2` 曾默认 `NINFER_QSA_STREAMED=0`（family e2 默认，task-17 `4a8965d4a` 后也改为跟随 controller auto）；Qwen4Exp 三件不是 `per_expert_objects` → 走 generic family defaults，QSA streamed 在 ≥128k **本来就默认开启**（见顶部更正） | q4native/precision 在 262k：`[qsa-stream] layers=10 ... host_tiered=1 host_total_mib=1360.0`；4k/262k 的 max-context 都分配。e2：修前无 `[qsa-stream]`（默认关），262k KV 全 device；修后 262k 默认 streamed（§270）。Q4X-IQ3 的 max-context 8192/33280 低于阈值，无 stream；**Q4X 262k 当时未测**（auto≥128k 本来会开；后经 task-19 测得 host_tiered=1） |
| legacy `host_kv_store` / page-in | 分页 KV 的 host arena（默认 host-context budget≈可用 RAM 一半，lazy）；device KV 页池 < logical 时 demote，page-in 按需 | host context budget 默认有（日志 `[host-kv] ... budget=~25 GB lazy=on`）；`NINFER_KV_PAGE_IN` 默认 on（但要求 tiered arena + host budget；`program_impl.cpp:425-459`）；纯 paged QSA 路径（streamed 关闭时） | 矩阵 4k/32k 多为 `[host-kv] extents=0`（KV 全 device resident：Flash IQ3 4k declared=147=resident，32k 595=resident；e2 262k 4682=resident）。**q4native 262k 末 `[host-kv] extents=7 pinned=448 MiB`**；precision 262k 只看到 extents=0。不能写成“所有 artifact 都实际 KV spill” |
| `NINFER_KV_SPILL_MB`（+ `NINFER_KV_SPILL_DIR`） | 给 legacy `host_kv_store` 挂 `KVSpillFile`：host extent 不够时落盘，之后按需读回（**唯一 runtime KV→SSD 路径**） | **opt-in，默认关**；需要 host KV extent store 存在；只作用于 legacy host_kv（paged）路径，**QSA streamed host tier 不吃这个文件**；文件默认临时目录 `ninfer-kv-spill.bin`，容量由 env 给 | **无端到端证据**：docs/temp 未发现实际用它的 run；只有代码与单测 `tests/test_kv_spill_file.cpp`。不要宣称可用/已测。 |
| `NINFER_KV_TIER_DIR` / DiskKvTier | 第三层前缀缓存：capture 时把 checkpoint（KV+state 等）store 到目录；**新进程**可 restore 到 prefix（T1/T2/loop）；也可为更长 prompt 的前缀 note 命中 | **opt-in**（未设目录就没有 tier；构造时 selftest）；Qwen4Exp（PLE）需 `NINFER_TIER_PLE=1`，否则 store 跳过/restore 以 safe miss 拒绝；`NINFER_TIER_PLE` 在 q4native recipe 默认开，precision/e2 recipe 不自动给；spec backend 活跃时 `restore_for_cache` 拒绝 | 旧 §188/190/207：只有 **q4native 262k** 的 store→fresh restore（C1/C2 T1/T2；§207 C1/C2 T2 通过；与 LMCache hash 逐位同）。其余五件未验证，task-13 不覆盖。**不是 runtime spill**。 |
| LMCache（`NINFER_LMCACHE_RESTORE=1`、endpoint） | 外部 prefix cache：store 后由**另一进程** restore；T1 单轮前缀、T2 loop 前缀 | **opt-in**；需外部队列服务；Qwen4Exp 需 `NINFER_TIER_PLE=1` 带 PLE/QSA sidecar（recipe q4native 默认；precision/e2 需显式，Qwen4Exp 无 recipe 需显式）；spec backend 活跃时 `accepts_byte_records()` 拒绝（`resource_manager.h:299-307`） | task-13（final3 exe）interim：**q4native、precision T1/T2 过**（fresh cached≈3576，controls cached0）；e2 与三 Flash 尚未跑完。**不是 runtime spill**；当前代码有 store 与 restore 两条路径（`generation_service.cpp`），旧 `docs/lmcache.md:6` 的 "restore path only" 已过时。 |
| 本地 context/prefix cache | 同进程 idle checkpoints（含 device/host StateImage、KV snapshots）；用于 same_prefix/grow/new_suffix | 默认开启（session/state 配置）；不是跨进程，不是 VRAM 压力 spill | 矩阵里的 warm 0.1–0.19s 等是此机制。**不要把它与 DiskKvTier/LMCache 或 spill 混写。** |

补充：
- **StateImage / host state**：host context budget 也承载 StateImage host replicas、checkpoint snapshots（`[host-kv]` extents）；这是 prefix/state 缓存，不是“KV 溢出”。`[host-kv] extents=7`（q4native 262k）证据只能说明 host KV 区被用过，不能证明长时间 KV page-in soak。
- **QSA host tier 没有 SSD 第三层**；它的 host 不足问题在 1m/c8 的实验是换策略/降 slots（docs `qsa-1m-host-tier-architecture.md`），不是 `NINFER_KV_SPILL_MB`。
- `NINFER_KV_*` 的容量选项（host-context-mib 等）在六件矩阵中大多是 `host_payload=0`，说明这些 run 没有把 KV 放到 host；不能被“capability exists”误读为“已用”。

## 3. Runtime 状态切换（谁可切、切什么、何时只启动期）

| artifact | `NINFER_CONTROLLER_RECIPE` / recipe | `/control/mode` live 字段 | 启动期（restart_required） | WDDM governor（final3 矩阵） | adaptive hot-set | 启动 auto-safe |
|---|---|---|---|---|---|---|
| **Q4-q4native** | 262k、C1/2/4/8、Generation 且 `NINFER_CONTROLLER_RECIPE=1` → applied；设 EC/QSA slots/state images/chunk、host 19000、STATIC_PLACEMENT、CPU_SPLIT_FAST、TIER_PLE 等（`controller_recipe.h:309-360`） | mode/policy、freeze、并发、decode/prefill 配额、prefill_lane_quantum、decode_turns、order 等（`qwen4-qsa...:7694-7705`）；WDDM active 时 effective→stable/concurrency→1，恢复后还 requested | EC/`EXPERT_CACHE_MB`、QSA slots、state images、host tier window、ALLOW_BIG/chunk、KEEP_TAIL、STATIC/SEAT/HOST、QSA kernel split/window、token fast 等都不 live；`/control/state.recipe.restart_required` 列出；**没有运行时 resize** | 启用（enabled=true），矩阵里 **active=false, pool_shrinks=0**；压力低时可进，但未观察到 | **默认 on**；clean 无 recipe 也 on（bootstrap→profiled）；q4native 是状态机主对象 | q4native 才有的启动期 auto-safe（free<阈值时 EC16000→14000 等）；矩阵 auto_safe=false |
| **Q4-precision** | recipe 只给 `CONTROLLER_ACTIVE_CONCURRENCY` + `KEEP_TAIL_CAPTURE` 两个 env；host/GGML defaults 来自 family，不是 recipe | 同上（generic live）；/control/mode 可切 auto/perf/stable | 启动期字段来自 family defaults + profile；restart_required 只列 mode 间差异（主要是 keep_tail）；EC 等不随 mode resize | **enabled=true, active=true, pool_shrinks=1**：18280→17807 floor；shrink 后 reconcile/recapture；pool 只降不升直到重启（release notes:48-55） | **默认 on：auto-seed 4k profile → adaptive route-counts**（final3）；shrink 后 idle geometry reconcile | n/a（auto-safe 仅 q4native） |
| **Q4-e2** | recipe 也只给 concurrency+keep_tail；e2 family 默认 QSA_STREAMED=0、host complement | 同上 | 同上 + no static host seats / adaptive false | enabled=true，active=false，pool_shrinks=0（矩阵） | **不适用**（adaptive=false；no static host seats） | n/a |
| **Q4X-IQ3** | artifact 名不匹配 `qwen4_35b_a3b` → variant Unknown；`NINFER_CONTROLLER_RECIPE=1` ignored（只打印）；无 recipe profile | 只有通用 controller（未在矩阵验证 mode 切换）；无 recipe 快照 | 无可切换 recipe profile；host/QSA 由 family defaults | **无**（无 applied recipe；governor n/a） | **被 gate 排除**（`model_instance.cpp:2852-2858` 只 q4native/precision） | n/a |
| **Q4X-e2v5** | 同 IQ3：无 recipe / no governor / no hot-set | 同上（未验证） | 同上 | 无 | 无 | n/a |
| **Q4X-native** | 同 IQ3/e2v5 | 同上（未验证） | 同上 | 无 | 无 | n/a |

补充：
- 上述 recipe 的 `restart_required` 字段是 `/control/state` 对“当前 mode 的启动快照差异”的回显；`/control/mode` 不 resize EC/slots/StateImage；没有运行时改 OS env 或声称 resize。`qwen4-qsa...:7694-7705` 的记录是 recipe gate 初版；final3 的 WDDM governor / adaptive（final3 notes:29-55）盖在其上，不改变“启动字段不 live”的契约。
- **WDDM governor 的前提**：`NINFER_CONTROLLER_RECIPE` 且 recipe **实际 applied**（short-context launch 会打印 disabled）。它只在 recipe 支持的 262k Qwen4 场景出现；Flash-Next 无 recipe，`wddm_free=-1` 是 n/a，不是 0。Matrix state0 的 `controller.wddm_governor` 是证据（q4native/e2 enabled true active false，precision active true）。
- **adaptive hot-set** 在 final3 是 controller 状态机（不是 env-gated recipe）：q4native 默认 dynamic bootstrap→profiled；precision auto-seed prior→adaptive；e2/Flash 不在 gate。**运行时改 hot-set 的 HTTP API 是 task-12 的工作区改动，不在 final3（`308b8ce64`）**；final3 只有自动状态机 + env 覆盖（`NINFER_EXPERT_PROFILE*`）。
- **“auto-fit”** 启动 auto-safe 只对 q4native（`apply_controller_recipe_defaults` 内 `auto_safe && variant == Q4Native`，`model_instance.cpp:2409`；free_gpu<22750/22500 时降到 EC14000/slots32768/state1/chunk2048）；它不覆盖 precision/e2，也不是运行期。

## 4. 哪些是 runtime spill、哪些不是（最容易混的三件事）

| 类别 | 例子 | 触发/持久性 | 是否回答“显存不足 spill” |
|---|---|---|---|
| **runtime spill / tiering** | expert host tier（pinned/pageable）、GPU upload 从 host/artifact、QSA streamed host tier、legacy host_kv page-in、WDDM shrink/recapture | 同进程、运行时按需；host/artifact 预先配置；**跨请求保留** | **是**，但“hot tier 预分配”不是 OOM 临时动作；KV→SSD 未验证 |
| **跨进程 restore** | `NINFER_KV_TIER_DIR`（DiskKvTier）、LMCache T1/T2 | 新进程恢复 prefix checkpoint；非压力触发 | **不是**；它不能阻止当前进程 OOM，也不是 KV 页 demote 的目的地 |
| **prefix cache** | 本地 context/prefix cache、同进程 checkpoints、warm TTFT 0.1–0.2s | 同进程重用；idle/前缀命中 | **不是**；不要与 spill 混写 |
| **artifact SSD 读回** | `[upload-src] ssd=`（expert 权重从 artifact 映射读） | expert 上传/预取时 | 是 expert 的 SSD 来源，**不是 KV SSD spill** |
| **CPU 半路径** | `NINFER_CPU_PATH_POLICY`+`NINFER_CPU_LEG_ACT`（opt-in）；e2 35B host complement CPU split | CPU 计算路由专家 | **不是**“host 内存 spill”；不要和 host-leg（GPU 直接读 host alias）混写 |

## 5. 已知缺口 / 未测 / P0–P1 建议

**P0（不改代码就必须在文档/对外口径里修正）**
1. **删除“q4native 无 host expert tier / 全驻留”的旧说法**。final3 默认即有 host tier（clean 4k：pinned 5440 MiB/pool 16986/host slots 8160；recipe：pinned 19000/pool 15977/slots 31447）。这同时影响 porting plan 的 q4native 适用面（host-tier 的 CpuMoe/auto-KV/prompt-warm 不再“不适用”）；应在 plan/报告中引用本表。
2. **不要把“六件都具备 runtime KV→SSD spill”写成事实**。`NINFER_KV_SPILL_MB` 只有代码，没有 run；QSA streamed 没有 SSD 第三层；e2/Flash 的大多数测试 KV 全驻留，没有 spill 证据。
3. **LMCache 当前只到 q4native/precision**（task-13 interim 08:47）；e2 和三个 Flash 未完成，不能先宣称六件通过。`NINFER_TIER_PLE=1` 是 Qwen4Exp / precision/e2 的必要显式项（q4native recipe 默认给）；不能用 q4native 的通过推及其它。
4. **Flash-Next 262k 未测**（已知 free≈96MiB，≥20min prefill）；QSA streamed host tier 在 Q4X 上“代码会开”≠已验证。不要把 262k 无 spill 的证据用于 Q4X。
5. **Q4X-e2v5 不能作为稳定生产配置**：pageable 57,492MiB host、host free 1.56–2.20GB、4k host0=4、32k host0=20/hang3；native full 有 60/61 preheat arena refusal（非 fatal，但说明 host 供给边沿）。报告必须带边界。
6. **不是六件都有 adaptive/WDDM**：WDDM governor 仅 Qwen4 recipe 三件（precision active；q4native/e2 enabled inactive；Flash 无）；adaptive 仅 q4native/precision；e2/Flash 的 hot-set 不适用。运行时 hot-set API 在 final3 不存在（task-12 未提交）。

**P1（值得实测/小修，无要求立即做）**
1. **完成 task-13 LMCache 六件 T1/T2**，并单独为 `NINFER_KV_TIER_DIR` 做六件跨进程 store→fresh restore（不同目录、verification：cached tokens/content/PPL）；不要把 LMCache pass 当 DiskKvTier pass。
2. **`NINFER_KV_SPILL_MB` 端到端门**：选一个 legacy paged KV 变体（e2/e2v5/native 或短 max-context）强制 host budget 小、device KV 池小，验证 host→disk→page-in 的读回与输出；若短期不会做，保持“experimental/untested”，不要在 console/能力表里宣称为可用 spill。
3. **解释 precision 的 `host tier 26973 MiB pinned` 与 `[upload-src] ram=0, ssd=21.4GB` 的关系**：host 只供 host-leg/static seats、GPU 上传仍走 artifact？还是上传源统计的选择问题？这直接决定 host tier 的预算是否浪费/可调优。建议单列 A/B（需 GPU，排队）。
4. **如果要在长上下文/24GB 声称“显存不足也能继续”**：补 Q4X-IQ3 262k（QSA host tier）与 Q4X-e2v5/native 的 262k/1m 实测（**更正**：QSA streamed 在 ≥128k 对 Qwen4Exp 本来就默认开，不是“默认关时 legacy host_kv”），并记录 free/WDDM/host0。
5. **q4native clean（无 recipe）的 host tier 是默认 family budget 16000?/19000 的结果**：建议把 19000 budget 与 `[ctl] host tier` 的日志写进 release notes，避免“全驻留 20.1GiB”与“host 5440MiB”两种说法并存。并把 `NINFER_HOST_LEG_*`（GPU 读 host alias）与 CPU half 的概念写明。
6. **把 `docs/lmcache.md:6` 的 “restore path only” 更新**（当前代码有 store；task-13 有 T1/T2 证据）；`NINFER_KV_TIER_DIR` 的旧 q4native-only 证据要在文档里标注“不是六件覆盖”。

## 6. 证据索引（关键行）

- 源码：`src/runtime/engine/model_instance.cpp:574,996-1008,1392,2498-2500,2852-2858,3871`（host tier/short_pool/default budget/adaptive gate）；`src/runtime/engine/engine_core.h:4089-4110,4149-4243`（WDDM governor）；`src/core/controller_recipe.h:76-88,290-360`；`src/core/controller_mode.h:268-297`（streamed 阈值）；`src/models/common/text_arch/program/program_impl.cpp:244-250,384-405,425-459`（DiskKvTier、KV_SPILL、page-in）；`src/models/common/text_arch/program/storage/checkpoint_tier_adapter.h`；`src/models/common/text_arch/program/transactions/capture.cpp:640-724`；`src/models/common/text_arch/program/storage/host_kv_store.h:252`；`src/runtime/engine/context_cache/resource_manager.h:168-183,281-310`（PLE/LMCache gate）；`src/models/common/text_arch/execution/expert_stream.cpp:5336-5340,5329-5335`；`src/models/common/text_arch/execution/ffn.cpp:3062-3073,3326-3331`（host-leg 不是 CPU half）。
- 六件矩阵日志（`.temp/stability_ttft/mx/`，4k C1）：q4native `mx_qwen4_q4native_4k_c1.err:97,110,114,122`；precision `mx_qwen4_precision_4k_c1.err:64,86,90,92`；q4 e2 `mx_qwen4_e2_4k_c1.err:64,86,89,91,97`；IQ3 `mx_qwen4exp_iq3_4k_c1.err:61,83,87,94`；Q4X e2v5 `mx_qwen4exp_e2_4k_c1.err:61,80,84,86,92`；native `mx_qwen4exp_native_4k_c1.err:61,83,87,94`。对应 state0 JSON：`..._4k_c1.state0.json`（recipe/WDDM/hot_set 字段）。
- clean q4native 无 recipe：`.temp/bench-regress/continuous/final3b_clean4k.err:62,78,83,89,1223-1227`（host tier + adaptive 学习事件）；`.../final3b_clean4k.json`。
- WDDM/adaptive final3：`docs/maintainer/qwen4-a3b-release-notes.md:29-55`；矩阵 `qwen4-variant-stability-matrix-2026-12-21.md:136-159`。
- 旧 DiskKvTier/PLE 证据：`docs/maintainer/qwen4-qsa-sparse-gqa-occupancy-redesign.md:7872-7911`（旧 §188 Qwen4 输出不对的 blocker）、`:9134-9230`（§207 修复后 C1/C2 T2 pass）；task-13 interim（stability-ttft 2026-12-22 08:47）：q4native/precision LMCache T1/T2 过，e2/三个 Flash 未完成；`NINFER_KV_SPILL_MB`/`NINFER_KV_TIER_DIR` 不在 task-13。
- 旧 parser/状态：`.temp/cpu-path-prefetch-register.md:70`（`NINFER_KV_SPILL_MB` 是唯一挂文件开关）；`docs/maintainer/qwen4-qsa...:4042-4043`（KV host tier 不是 C8×262k 容量限制）。

## 7. 审计边界与文件差异

- 本文件仅新增；未改 runtime、未改其它 docs、未跑 GPU/bench。`NINFER_CONTROLLER_RECIPE` 的 recipe 行为是 final3 的 opt-in，六件矩阵的 Qwen4 三行都用了该 gate；clean q4native 的 host tier 结论来自 final3 干净 run，但它不是 recipe 与 adaptive 的完整六件复测。
- 与旧结论冲突处（**以本文件证据为准**）：(a) “q4native 无 host tier/全驻留”——错，final3 默认有 host tier（见 §0/§1）；(b) “Q4X e2 v5/native 是 GGML K-quant”——错（它们是 native per-expert q4_g64/q5_g64，见 task-14 notes）；(c) “六件都有 KV→SSD spill”——未验证；(d) “WDDM governor 六件都有”——仅 Qwen4 recipe 三件；(e) “host-leg = CPU 半”——错，host-leg 是 GPU 读 host alias；CPU half 是另一条 opt-in（`ffn.cpp:3062-3066`）。
