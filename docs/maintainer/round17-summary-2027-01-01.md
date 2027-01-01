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
  - `expert_path_control.h`：`PoolHeadroomPolicy` 新增 `reserve_mib`，默认 **384 MiB**
    （`NINFER_POOL_HEADROOM_RESERVE_MIB`，0=旧行为）；trigger = high+hyst+reserve（auto=1748），
    step = min(1024, free−high−reserve, ceiling−pool)，落点保留 high+reserve（1684）；新增纯
    helper `wddm_shrink_allowed(cache_drop_pending)`、`wddm_early_cache_drop_due(free, low, margin)`。
    QSA host-tier 控制器策略（auto/perf/stable）保持。`tests/core/test_controller_headroom.cpp`
    新增断言（既有 legacy 块设 reserve env=0）。
  - 效果：live 启动 free 1652.5 < trigger 1748 → 不再启动即 grow/vision-reclaim；free ≥1748 才
    小步 grow 且落点 ≥1684（高于用户 ~1300 目标，不降低预留）；长会话 free <1000 提前 drop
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
