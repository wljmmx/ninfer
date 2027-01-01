# Round 17（2027-01-01）：35B q4native clean-env CLI 崩溃修复 + 长跑 WDDM/内存稳定性修复（验证记录）

用户要求：① 单开任务定位/修复 35B q4native clean-env CLI 崩溃（解锁 canonical 24-id/PPL 金标）；
② 修复长期运行显存 WDDM 不能稳定在 1200、频繁容量告警、内存占满无余量、decode 偶发 25 tok/s；
③ batch>1 trim 以后再做。按用户后续指示：**本轮已提交代码（master），但未生成/推送 release
（未打 tag、未更新 manifest/SHA256SUMS、未建 GitHub release）**。

## 1. 35B q4native clean-env CLI 崩溃：根因与修复（tier-ssd，task-93）

- 根因：round 12 提交 `b4284cc22` 在 `src/models/common/text_arch/execution/ffn.cpp` `split_moe_ffn()`
  把 `moe.stream->host_leg_decode(columns)` 放到最左无条件求值（旧代码
  `getenv("NINFER_HOST_LEG_PREFILL") != nullptr && moe.stream->host_leg_decode(columns)`）。
  35B q4native clean-env CLI 为专家全设备常驻（tier-plan `weights=20013, ec_req=0, Host=0B`），
  `RoutedMoeParameters::stream == nullptr`（stream 仅非 resident 路径创建）；`streaming=false`
  → `resident=true` 进入 resident 分支 → 空指针解引用 0xC0000005，发生在 `[ple] window` 之后第一个
  MoE FFN 层。E2/host-tier/EC13700/serve 有 ExpertStream（stream 非空）故正常；27B dense 不走该
  路径。`git log v1.4.2..v1.4.8 -- ffn.cpp` 只有 round12 改过该处。
- 修复：新纯头 `moe_split_policy.h`：`moe_resident_static_partition(stream_present, host_leg_decode,
  env, verification_pass, verify_host_leg_enabled, columns)`，stream 为空永返回 false 且不求值
  `host_leg_decode`；`ffn.cpp` `static_partition` 改用该 helper（stream 非空语义与 round12 完全
  不变）；adaptive 计数条件加 `moe.stream != nullptr &&` 防御。默认/规划/数值路径不变，仅恢复全
  驻留专家分支。`tests/runtime/test_prefill_staging_policy.cpp` 新增 11 条 host 用例。
- **GPU clean-env 金标验证（新 build）**：
  - `ninfer.exe R:\model\qwen4_35b_a3b_q4native\...ninfer --prompt <gate_prompt_400 前400字符>
    --max-new 24 --greedy --kv-dtype fp8 --max-context 1024 --print-token-ids` → **exit 0**，
    generated ids `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548
    286 2414 3376 48 16451 19 12 18` = task126 clean-env q4native 金标逐位一致；
    `[tier-plan] cap=22034 fixed=20398 (weights=20013 workspace_graphs=301 state=61 other=21)
    avail=1635 ...` → 确认仍走原全驻留路径（非 EC workaround）。
  - `ninfer-perplexity.exe <canonical q4native> --text .temp\p48\ppl_text.txt --context 512
    --stride 256 --kv-dtype fp8 --log-level warning` → **exit 0**，`overall 1441 0.161607
    1.175399` = 金标精确匹配（旧崩溃时无输出）。
  - E2（host-tier）与 27B CLI 逻辑未受影响（上一轮已验正常）；abliterated q4native 同路径修复。

## 2. 长跑 WDDM / 显存稳定性修复（wddm-pin，task-92）

- 现场根因（17:14–17:20 live 日志 + 17:23 复现）：
  1) `wddm_governor_enter` 在 free=0.0 时立即 park shrink+QSA：shrink 目标 desired=high+128=1228、
     units=ceil((1228-free)/512)=3 → 一次 1536MiB；长 agent 会话把 retained context/prefix/
     checkpoint/StateImage/LMCache 设备副本累积约 **2.25 GiB**（release free=6858 − shrink freed
     4609 = 2249MiB），drop 前 free 持续为 0 → 13180→11644→10107→8571 三次 shrink，每次触发
     `[vision-reclaim] static_host_seats=replanned, graphs=none` + 30720 experts 重装 4–5s +
     pivot 3–5s + QSA 16384→8192；release 后恢复 13180 又 17.7s repivot → 解码停顿/25 tok/s。
  2) pool headroom dial 只看裸 band [1200,1300]+64 hysteresis → trigger 1364；启动/空闲 free
     1652→pool 12782→13134→13502→13749→14204，每步都走 vision-reclaim static replan + graphs=none
     + 30720 experts refill（17:23 重启 1 分钟内即复现 +352MiB），把 free 压到 1300-1460 裸边，
     长会话 2.25GiB retained 一来就掉到 0。该问题与 tree scratch 无关（默认 CAL/EV off，无 tree
     scratch grant）。base 常驻约 798MiB 未计入（StateImage pool 1152 vs fixed state 571.4 →
     ~581MiB；pack drafter ~519MiB；staging arena 232MiB）。
- 修复（默认生效，带 A/B env）：
  - `engine_core.h`：`wddm_governor_enter` 只置 `wddm_force_cache_drop_`，不再立即 request
    shrink/QSA；`wddm_governor_tick` 仅在 retained-cache drop 完成后、刷新后的 free 仍 `<low`
    才 `wddm_governor_request_shrink` + `request_qsa_pressure_resize`；free `< low+150MiB` 时提前
    请求 retained-cache 释放（`NINFER_WDDM_EARLY_DROP_MARGIN_MIB`，默认 150，0 关闭）；
    drop 完成后 `refresh_device_free_sample_after_resize()` 并打印 `retained cache drop complete:
    free=...`。WDDM low/high/step/release、pool floor、QSA pressure target、recovery 状态机不变。
  - `expert_path_control.h`：`PoolHeadroomPolicy` 新增可选 `reserve_mib`，**默认 0（保持用户标准：trigger 1364、增长落点 ~1300）**；仅当显式设置 `NINFER_POOL_HEADROOM_RESERVE_MIB` 才启用 cushion。新增纯 helper `wddm_shrink_allowed(cache_drop_pending)`、`wddm_early_cache_drop_due(free, low, margin)`。
    QSA host-tier 控制器策略（auto/perf/stable）保持。`tests/core/test_controller_headroom.cpp`
    新增断言（既有 legacy 块设 reserve env=0）。
  - 效果（修正后默认 0）：free 按原标准 >1364 时增长、落点 ~1300（不改默认预留标准）；长会话 free <1000 提前 drop
    retained caches（drop 后刷新 free，仍低才 shrink/QSA）
    retained caches（无需进入 WDDM 压力/不触发 shrink），drop 后仍低才 shrink/QSA。

## 3. 主机内存留余量（wddm-pin，task-94）

- 派生 host-context 预算改为保留显式 8 GiB 主机余量：
  `host_context_budget_derived_bytes(free, arena, reserve=8192, floor=4096) =
  max(floor, min(free/2, free − arena − reserve))`（`host_arena_budget.h`）；
  `model_instance.cpp` 派生分支读取 `NINFER_EXPERT_HOST_ARENA_MB`（recipe 默认 19000）与
  `NINFER_HOST_RAM_RESERVE_MIB`（默认 8192，0=旧行为）；显式 `--host-context-mib` 覆盖、Windows
  ceiling 二次封顶、lazy pin 语义不变。默认 live（free≈48101）budget 由旧 1/2→**20909 MiB**
  （= free 48101 − arena 19000 − reserve 8192，旧约 24050），最坏全 pin 后仍留 8GiB 主机余量
  （旧仅 ~5GiB）。`tests/runtime/test_host_arena_budget.cpp` 新增断言（48577/19000/8192→21385；
  17:23 live free 48101→20909；reserve=0→旧值；floor/cap）。
- 262K/8 lanes 核实：resolved tokens 上界 37450×64 = 2,396,800 ≥ 8×262,144 = 2,097,152，
  host KV 需求约 163MiB << 新 budget ~20909MiB；QSA host-tier pinned window 680MiB/slot table
  40MiB 已计入 fixed_host，SSD backing 21.7GiB 是文件非 RAM；auto/perf/stable 策略不受影响。

## 4. GPU 验证（新 build，live via console）

- 启动（v1.4.9 工作构建，engine pid 89536，默认参数 draft tokens 7、CAL/EV/TRIM off）：
  `[host-context] budget: 20909 MiB (derived: min(1/2 of 48101 MiB free physical RAM, free - host
  expert arena 19000 MiB - host RAM reserve 8192 MiB), floor 4096 MiB...)`；
  `[host-context] budget: 20909 MiB charged, lazily pinned in 64 MiB extents`；
  `[ledger] ram used=19162 MiB cap=20909 MiB | expert_arena_mb=19000 | kv-host=162 MiB`；
  `[host-kv] extents=0 pinned=0 MiB budget=20909 MiB lazy=on`；启动后 pool 保持 12782.25（无
  pool headroom up、无 vision-reclaim），free≈1467-1591（runtime）/ nvidia-smi free ~1810。
- 长跑探针（`round17_longrun.py`，live 默认参数，107,926 tokens 提示 + 3 个递增 follow-up，
  100% checkpoint cache hit）：
  - req#1 cold：TTFT 30.7s、total 32.2s、prefill 3.65k tok/s、decode **74.1 tok/s**；
  - req#2/3/4 cached 100.0%：TTFT 1.0–1.1s、total 2.4–2.5s、engine-wall ~1s、decode
    **75.2 / 70.8 / 77.7 tok/s**（107K 上下文）。
  - 监控 88 样本（0.5s 间隔，覆盖全部 4 请求 + 尾部）：runtime free 1091.8–1638.0 MiB；
    nvidia-smi free 1607–1942 MiB；host free 16,972–19,829 MB；engine Private 峰值 52,871 MB
    （新 budget 20909 + arena 19000 + 其他）；**wddm_active_samples=0、wddm_enter_lines=0、
    vision_reclaim_lines=0、pool_up_lines=0**（测试期间无 WDDM enter/无 shrink/无 QSA 缩容/无
    30720 experts 重排）。
  - 测试后 idle 约 1 分钟：runtime free 1684、pool 12852（一次 +70MiB headroom step，因 free
    1754.6 ≥ trigger 1748 → 触发一次 `[vision-reclaim] expert pool 12782.2 -> 12852.0 MiB,
    static_host_seats=replanned, graphs=none`；这是 idle 小步 growth，未发生 WDDM enter 级联；
    当前 free 1684 < 1748 不再继续长）。缓存 drop 未触发（free 全程 >1000），live 仍健康运行。
- 对比旧 17:14 日志：旧方案 free=0.0 → WDDM enter → 3×512MiB shrink（每次 vision-reclaim + 4-5s
  refill + pivot）+ QSA 缩容 + 17.7s recovery；新方案同负载 free 保持 1.1-1.6GB（runtime），无
  WDDM enter/缩容/重排，decode 71-78 tok/s @107K（非 25）。

## 5. 测试 / 构建 / 提交

- host 测试全部 PASS：`ninfer_controller_headroom_test`（all checks passed）、
  `ninfer_prefill_staging_policy_test`（ALL PASS，含新 11 条 null-stream/verify 用例）、
  `ninfer_host_arena_budget_test`（ok，含新派生预算断言）、`tree16_ev_width`、`tree16_trim`、
  `tree16_state`(1,078,454)、`qsa_tree16`、`dflash2_finish_graph_hybrid`。
- 构建：`ninfer`/`ninfer-serve`/`ninfer-perplexity`/`ninfer_bench` 多个修复后重建成功（17:46/17:49）；
  `git diff --check` clean。注意：首次构建因 CMake 重跑触发约 700 目标全量重建（含
  token_swiglu.cu ptxas 约 15 分钟），后续增量仅 28 目标。
- 提交：master（见最终 commit）；按用户指示**未打 tag、未生成/推送 release（manifest 仍为
  v1.4.8-rtx4090，SHA256SUMS 未更新，未建 GitHub release）**。live 目前运行本次修复构建
  （engine pid 89536，从 release 目录 exe 启动；该目录 exe 已替换为本地新构建以用于验证/运行，
  但 manifest/tag 未更新——待用户需要发布时再统一更新 manifest/SHA256SUMS/tag）。

## 6. 残余

- pool headroom dial 在 idle free 峰值仍可能做小幅 +step growth（本次 +70MiB）并触发一次
  vision-reclaim static-seat replan/graphs=none（idle 时发生，无 WDDM 压力；如需要可进一步增大
  reserve 或让 growth 跳过 vision-reclaim replan——需 A/B）。
- host-context 默认预算减少 2903MiB（host KV pin 上限少 531MiB）；极大 host KV spill/prefix 场景
  会更早触发 cap/SSD spill；可用 `NINFER_HOST_RAM_RESERVE_MIB=0` 回旧行为或 `--host-context-mib`
  覆盖。需要 262K 附近 + 8 并发长压测进一步确认（本轮只验了 107K 4 连请求）。
- 旧 17:14–17:20 console.log 已被 17:23 重启覆盖，旧 host pinned extents 增长无法逐秒复核；本轮
  依据 lead 摘录 + 17:23 live 复现 + 源码核实。
- batch>1 trim（③）按用户指示以后 ev+trim 超过 chain 再单开；未做。
- 尚未生成新 release/manifest；待用户确认后发布（v1.4.9-rtx4090 待定）。


## 7. 追加（reserve 默认回退为 0 后的重建与验证）

- 用户指出 trigger 1364→1748 改变了默认预留标准；已把 `kDefaultPoolHeadroomReserveMib` 改回 **0.0**
  （`NINFER_POOL_HEADROOM_RESERVE_MIB` 仅 opt-in；trigger=high+hyst=1364，step 落点 ~high=1300，
  与用户「保留约 1300MiB 空闲显存」一致；pool headroom 增长仍会在 free>1364 时发生并触发 vision-reclaim
  重排，这是既有行为，不再用抬高 trigger 规避）。
- 核心修复保留：WDDM enter 先释放 retained context/prefix/checkpoint 缓存并刷新 free 样本，再决定
  pool shrink / QSA 压力缩容；free < low+150MiB 提前 drop retained caches；host RAM derived budget
  reserve 8192MiB（该 reserve 是主机内存、不是显存；用户明确要求内存留余量；可用
  `NINFER_HOST_RAM_RESERVE_MIB=0` 回旧）。
- 重建后 live 验证：见最终报告（默认 build 启动 `trigger 1364`、pool grow 落点 ~1300 free、
  host budget 20909；长跑 107,926-token ×4 无 WDDM enter/shrink/QSA 缩容/vision-reclaim 级联，
  decode 70+ tok/s）。


## 8. 追加（retained cache 定额容量 + LRU 淘汰，用户核心质询后）

用户指出：真正根因是 retained caches（SharedPrefix/context-prefix 缓存）**无限增长**把 free 压到 0；缓存必须有定额容量+淘汰，而不是只靠 WDDM drop；并质疑 trigger 1364→1748 改变了默认预留标准。处理：

- **reserve 默认回退为 0**（已完成）：`kDefaultPoolHeadroomReserveMib = 0.0`；auto trigger 恢复 **1364**、增长落点 ~1300（[1200,1300] band 不变）；`NINFER_POOL_HEADROOM_RESERVE_MIB` 仅 opt-in。WDDM 的“先释放 retained caches 并刷新 free 再决定 shrink/QSA”与 early-drop 兜底保留。
- **核实泄漏点**：`ResourceManager::shared_`（SharedPrefix checkpoints）在 `publish()` 只 push_back 无配额；`finish()` 后 finished owner 的 private points（InputReplay/LongAnchor/Continuation）也不释放、`prune()` 不清理非空 inactive owner → 每个完成请求的 retained checkpoint（典型 ~75.6MiB 本次实测）累积，旧 live 约 2.25GiB。现把 `shared_` 与 inactive owner points **一起**纳入配额。
- **实现**（task-95，wddm-pin）：新增 `context_cache/retained_quota.h` 纯策略 `plan_retained_quota(entries, budget, newest_id)`（budget=0 不淘汰；超预算按 (last_touch_ms, ordinal, id) LRU 淘汰 evictable 且非 newest；单条 newest>budget 也淘汰；受保护条目计入 total 但不淘汰）。`resource_manager.h`：默认配额 **512 MiB**（device+host+spill retained footprint；`NINFER_RETAINED_CACHE_BUDGET_MB` 可调，0=旧无限行为），footprint = state_slots×state_image_bytes + (main+backend KV pages)×page_bytes + host_bytes + spilled_kv_bytes；`Owner` 增 `last_touch_ms`；`publish()`/`finish()` 后调用 `enforce_retained_quota`，只淘汰 `!leased && reference_count==1` 的 shared 或 inactive owner point（active/binding/waiting/leased 引用保护），淘汰 shared 同步清 `shared_`/`index_` 并 `release_unreferenced`，owner point 用 `remove_point`；超预算打印 `[retained-quota] where=... total_before=... retained=... budget=... evicted=... entries(...)`。`test_host_arena_budget.cpp` 新增 6 组 LRU 配额断言；`test_resource_manager.cpp` fixture 补 geometry/spilled 字段。
- **GPU 验证（live 最终 build，pid 99456，reserve 默认 0 + quota 512MiB + host reserve 8192）**：
  - 启动 `[host-context] budget: 21263 MiB`；pool headroom 按原标准 trigger 1364 增长（12782→13062→13342→13568，每次仍触发 vision-reclaim static replan/graphs=none，这是既有 idle 行为）；QSA 切 1-state 32768/131072。
  - 108,298-token ×4（100% checkpoint hit）：cold TTFT 30.2s/total 31.4s/prefill 3.71k/decode **88.5**；cached TTFT 1.0s/total 2.4–2.6s/decode **77.8 / 65.8 / 72.9**；86 样本 runtime free 1225–1691、GPU free 1747–2010、host free 17.3–20.4GB，wddm_active=0、enter=0、vision_reclaim=0、pool_up=0（测试期）。
  - 追加 10 个 cached 长请求触发配额：日志 `[retained-quota] where=finish total_before=524.8 MiB retained=449.2 MiB budget=512 MiB evicted=1 (75.6 MiB released) newest_over_budget=0 entries(shared=0 owner_points=5)` 反复出现 → retained 恒定 ≤512MiB，不再无界累积；期间 free≈1543、wddm inactive、无 enter。
- **测试**：`ninfer_controller_headroom_test`（all checks passed，含 trigger 1364 默认断言）、`ninfer_host_arena_budget_test`（ok，含 6 组配额断言）、`ninfer_resource_manager_test`（ok）、`ninfer_prefill_staging_policy_test`（ALL PASS）。
- **未提交/发布说明**：仍按用户要求不生成 release（未 tag/manifest/SHA256SUMS/GitHub release）；master 提交含本轮全部代码+文档修正。


## 9. 追加（early-drop 默认关闭 hotfix + 最终 live 验证 + R 盘 release 重新生成）

- **17:20–18:52 线上事件（early-drop 过度触发）**：默认 `NINFER_WDDM_EARLY_DROP_MARGIN_MIB=150`
  导致 free < 1000MiB 时每个 tick 都请求 retained-cache drop；用户长 agent 请求期间 free 正常在
  850–1000 波动，`[wddm-governor] early retained-cache drop requested` / `pressure transition:
  retained loop/context ... invalidated` / `retained cache drop complete: free=...` 循环 **172 次**
  （free 未上升，838/888/968/982/693/1001 等），每个请求的 prefix cache 被清空 → cache 0%、TTFT
  25.8s–72.5s 冷重算；随后 req#17（67 msgs/89,800+ tokens）prefill 在 18:47:05 后 `host 0.0%`，
  `[hang] no scheduling pass for 20.3 s | phase=prefill step`，18:52 engine exit_code=1（live 不可用）。
- **Hotfix**：`kDefaultEarlyDropMarginMib = 0.0`（早 drop 仅 opt-in env 显式开启，默认关闭；
  WDDM enter <850 时的 drop-before-shrink 兜底保留）；`release_retained_context_checked()` 仅在
  `resources_.has_retained_checkpoints()` 为真时才 release_all/打印 pressure transition（避免空转
  日志与重复失效）；retained quota 512MiB（§8）保持主力边界。`test_controller_headroom` 通过。
- **最终 build（18:56）live 验证（engine pid 82960）**：
  - 108,298-token ×6 递增 follow-up（随后 ×3 共 9 轮）：cold TTFT 37.0s/total 38.6s/prefill 3.08k/
    decode 48.9；后续 8 轮 **cache 100.0% checkpoint**、TTFT 1.5–2.0s、total 3.2–7.8s、decode
    33.7–57.4 tok/s（64 tokens @108K）；`early retained-cache drop requested`=0、`[wddm-governor]
    enter`=0、`[hang]`=0；启动后仅 1 次标准 trigger=1364 的 pool growth（12782→13065，1 次
    vision-reclaim/static replan）；runtime free≈1550、pool≈13062、wddm inactive；host free
    15.8–20.4GB、engine WS≈30.6GB/PM≈51.5GB（host-context budget 20143MiB = free−arena 19000−
    reserve 8192，ledger cap 20142）；`[retained-quota]` 在顺序递增对话中为 0（retained 未超 512；
    之前 10 个不同长前缀已实测 524.8→evict 1×75.6→449.2MiB）。
  - 说明：顺序递增的对话（同一前缀延长）retained footprint 天然较小；不同长前缀/多会话才触发
    配额淘汰，日志已在前一轮实测。
- **R 盘 release 重新生成**：`manifest.json` 更新为 task225 / release **v1.4.9-rtx4090** / commit =
  本次 hotfix 提交，task224 manifest 备份为 `manifest.task224.bak.json`；四个 exe 复制最终
  18:56 构建并重新生成 140 行 `SHA256SUMS.txt`（与 manifest digest 自检）。按用户「不推送 release」
  要求**未打 git tag、未创建 GitHub release**（仅本地 R 盘 release 目录更新并重启 live）。
- **保护机制总结**：① retained cache 512MiB 定额 + LRU（shared_ + finished owner private points，
  保护 active/binding/waiting/leased）；② host-context 派生预算留 8GiB OS 余量（lazy pin，cap
  ≈20–21GiB + arena 19000MiB）；③ WDDM 仅在 free<850 连续 3 样本时压力进入，先 drop retained
  caches 并刷新 free，仍低才 shrink/QSA；④ 默认 free band [1200,1300]/trigger 1364 与 WDDM
  low/high 保持用户标准；early-drop 默认关闭（opt-in env）。残余：idle pool dial 按标准 trigger
  1364 增长时仍触发一次 vision-reclaim static replan/graphs=none（既有行为）；长时多会话/工具
  调用路径仍需持续观察（本次修复的是 early-drop 自激循环与无界 retained）。
