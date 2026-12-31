# Qwen4 C8+1M 自动 KV 容量、三级 KV 与显存预留（2026-12-31）

本轮把 `--kv-capacity auto` 的容量/图捕获修复从 8K 推广到 262K 与 C8+1M，补齐
legacy paged KV 的 RAM→SSD 溢写闭环，并修复 QSA streamed host tier 的 dirty 回写契约。
同时按用户要求保留完整显存/内存/磁盘余量，不修改框架既有预留标准。

相关文档：

- `docs/maintainer/qsa-1m-host-tier-architecture.md`（QSA 三级 KV、dirty 契约、backing 路径）
- `docs/maintainer/kv-spill-legacy-three-tier-2026-12-31.md`（legacy KV spill 第三层）
- `docs/maintainer/qwen4-stock-decode-loop-autoload.md`（8K auto headroom 重试与图捕获）

## 1. 框架既有预留标准（本轮未修改）

| 标准 | 值 | 位置 |
|---|---|---|
| auto KV sizing headroom | **1024 MiB** | `include/ninfer/types.h` `kDefaultKvSizingHeadroomBytes` |
| tiered residency slack（C1 auto） | device/12 = **2046 MiB**（24GB 卡，clamp 512..4096 MiB） | `model_instance.cpp` `kv_residency_slack_bytes()` |
| residency slack（C>1 非 ggml 家族默认） | 512 MiB（`NINFER_KV_RESIDENCY_SLACK_MB=512`） | `apply_family_decode_defaults()` |
| startup planning headroom | 1024 MiB；C>1 非 ggml 家族默认 768 MiB | `kDefaultStartupPlanningHeadroomBytes`、`apply_family_decode_defaults()` |
| WDDM governor LOW / HIGH | **850 / 1100 MiB** | `[wddm-governor] init ...` |
| Auto expert-pool 稳态空闲带 | **[1200, 1300] MiB**（trigger 1364，60 s 窗口） | `expert_path_control.h` `pool_headroom_policy_for()` |
| QSA backing 磁盘余量 | 每层建文件前要求 `free >= 本层 bytes + 2 GiB` | `kv_stream_host_tier.cpp` `kBackingDiskHeadroomBytes` |

“保留约 1300M”对应的是 Auto expert-pool 的稳态空闲带高沿 1300 MiB（低沿 1200 MiB），
而不是 auto KV headroom 的默认值（1024 MiB）。本轮没有把任何默认值改成 512 MiB 等新数字。

## 2. `--kv-capacity auto` 的容量与 headroom 规则

### 2.1 headroom 降档重试（8K auto 图捕获场景）

默认 1024 MiB `automatic_headroom` 在 WDDM 可回收预算下装不下 KV 锚点时，保留原有的
降档重试，但**只降到让 `residency_slack + headroom >= 1300 MiB` 所需的程度**：

- C1 auto：slack = 2046 MiB ≥ 1300 MiB → 重试 headroom = 0（与 v1.3.0 行为一致）；实测
  8K stock `free 2.21 GiB`、8K LOOP autoload `free 2.06 GiB`，图捕获与请求均成功。
- C>1（slack 512 MiB）：重试 headroom = 1300 - 512 = **788 MiB**，计划 holdback 仍为
  1300 MiB；若 788 MiB 仍装不下则不重试（不再降到 0 而把预留压到 512 MiB）。
- 非 tiered（无 residency holdback）：1024 MiB 小于 1300 MiB，直接不重试。
- 显式 expert cache（如 q4native 262K recipe）会跳过 host-expert fallback；因此 C>1 场景
  是否会在降档后启动，取决于 788 MiB 是否装得下。本机实测的 8K、C8+1M、C8 262K 默认配置
  都不需要重试（8K 的 C1 用 0 MiB 重试），构建后需以真机日志确认。

日志：

```
[kv-tier] auto KV sizing: the plan does not fit with the default 1024 MiB automatic headroom;
retrying the same budget with 0 MiB headroom (residency slack 2046 MiB -> planned holdback 2046 MiB >= 1300 MiB band)
```

C>1（slack 512 MiB）若触发重试，打印：

```
[kv-tier] auto KV sizing: ... retrying the same budget with 788 MiB headroom
(residency slack 512 MiB -> planned holdback 1300 MiB >= 1300 MiB band)
```

显式 `--kv-capacity N`、非默认 `--kv-sizing-headroom-mib`、`NINFER_NO_WDDM_EVICTABLE` 行为不变。

注：8K LOOP autoload 在 T=2 首请求时仍会出现一次 WDDM 瞬时 free 613.7 MiB（< LOW 850），
这是既有 T=2 StateImage/graph 重捕获瞬时压力，由既有 WDDM governor 释放/重捕获图并失效
缓存处理（v1.3.0 文档已记录 669.1 MiB 同类事件）；启动后稳态空闲 2.06 GiB 仍在带以上。

### 2.2 streamed QSA 的自动逻辑容量覆盖 8×max_context

`apply_qsa_streamed_profile_defaults()` 末尾：当 `kv_capacity.mode == Automatic`、
`max_concurrency > 1` 且 `NINFER_KV_AUTO_LANE_TOKENS` 未显式设置时，默认
`NINFER_KV_AUTO_LANE_TOKENS=max`（每 lane 完整 max_context）。C8+1M 实测：

```
[defaults] streamed QSA auto KV: per-extra-lane budget -> full max_context (1048576 tokens; explicit NINFER_KV_AUTO_LANE_TOKENS wins)
[kv-plan] automatic lane budget: NINFER_KV_AUTO_LANE_TOKENS=max -> 1048576 tokens beyond the first lane (default 32768)
[kv-plan] lanes=8 ... maximum=149797 mode=auto tiering=1
```

`149,797 pages × 64 tokens = 9,587,008 tokens`，覆盖 8×1,048,576 = 8,388,608（余量来自额外
slots）。旧默认（额外 lane 32k）只有 maximum=22821 / 1,460,544 tokens（8×1M 的 17.4%）。
显式 env、显式容量、非 streamed 场景保持原行为。

### 2.3 streamed QSA 下 legacy 平面只保留最小显存常驻（本轮新增）

streamed QSA 的真实 KV 在 `QsaStreamRuntime` 的 host tier（见 §3），legacy paged plane 只是
每页 2560B 的辅助平面。自动逻辑容量扩到 8×1M 后，如果把这 149,797 页全部常驻显存会多花
约 310 MiB；实测 build3 C8+1M 请求后 free VRAM 从旧 build 的 1476.9 MiB 降到 **942.6 MiB**
（低于 [1200,1300] 带），并触发 expert pool 回收 270 MiB。

修复：`KvResidencyStrides::resident_cap_page_groups`（0=无上限）。`model_instance.cpp` 在
`Automatic + tiered + qsa_streamed_enabled(auto/1M) + NINFER_QSA_HOST_TIER 开启` 时把它设为
`capacity_curve.minimum_main_page_groups`（=每 lane max_context 页数，C8+1M 为 16384），
`resolve_kv_capacity_with_residency()` 在算 `host_payload_bytes` 之前截断 `resident`。
逻辑容量仍是 149,797 页；超出的页由既有 Host residency / `HostKVExtentStore` / 自动 SSD
spill 承载（host budget 约 23.3 GiB，需 ~341MB）。显式容量、非 tiered、非 streamed 场景
以及 `NINFER_QSA_HOST_TIER=0` 不受影响。

Host-budget 复核：cap 生效后 `resolve_kv_capacity_with_residency()` 会重新检查
`(logical - resident) <= available_host_bytes / payload`；auto 模式超限时下调 logical（低于
minimum 则拒绝），explicit 模式直接报错，不会产出“逻辑容量超出 Host 能承载”的计划。

build4 实测（C8+1M clean，8 并发 296-token prompt，8/8 HTTP 200，wall 14.2 s）：

```
[kv-tier] declared=149797 logical=149797 minimum=16384 resident=16384 | payload_stride=2560 ... 
          anchor_fixed=550580992 | device=592524032 host_payload=341537280 host_budget=23347949568 ...
[spill] auto capacity=646 MiB extent=2560 (lazy: created on first spill)
capacity | KV 9,587,008 tokens, unknown, auto | pages 16,384/149,797 | runtime 565.1 MiB | ...
```

- `/control/state` 的 WDDM free：启动后 **1898.3 MiB** → 请求后 **1567.5 MiB**（旧 build
  1953.2 → 1476.9；修复前中间版 1574.8 → 942.6）。请求后仍在 [1200,1300] 带以上，且
  expert pool 保持 16986.75 MiB 未缩。
- Device KV `device=592.5 MB`（旧 build 609.0 MB，修复前 934.1 MB）。

## 3. C8+1M 三级 KV 实测账

### 3.1 QSA 真 KV（QsaStreamRuntime，10 层，block_bytes=2176，n_blocks=2,097,152）

| 层 | 位置 | 大小 | 说明 |
|---|---|---|---|
| Device slots + 索引 | VRAM | **~331 MiB** | 8192 slots×2176B×10=170 MiB；page_table/seen 160 MiB |
| Pinned host window | RAM（pinned） | **680 MiB** | 32768 blocks×2176B×10 |
| Pinned slot table | RAM（pinned） | **80 MiB** | n_blocks×4×10 |
| leaf-host / coarse-host 索引 | RAM（pinned） | **2640 + 660 MiB** | `NINFER_QSA_INDEX_LEAF_HOST/COARSE_HOST` |
| Backing | SSD 文件映射 | **42.5 GiB** | 10 个 `%TEMP%\ninfer_qsa_tier_<pid>_<n>.bin`，`DELETE_ON_CLOSE` |

QSA pinned 合计 **4060 MiB**（日志 `[qsa-stream] host_tier ... pinned_host_total_mib=4060.0
backing=file path=...`）。42.5 GiB backing 是文件映射：热页由 OS page cache 作为 RAM 层，
压力时由内存管理器回收到 SSD，冷尾不占 commit；pinned 部分有界，不引入大 malloc。
backing 目录可用 `NINFER_QSA_HOST_TIER_DIR` 指向数据 SSD，每层建文件前检查
`free >= bytes + 2 GiB`，不足直接报路径/需求/可用并退出；正常退出或 Ctrl+C 后文件自动删除，
异常退出残留只告警不自动删。

### 3.2 Legacy paged KV（辅助平面）

- 逻辑容量 149,797 页（9,587,008 tokens）；Device 常驻 16,384 页 = **40 MiB payload**
  （device 合计 592.5 MB，含 anchor/StateImage/workspace）。
- 其余 133,413 页 = **~341 MB host payload**，由 `HostKVExtentStore` 从 Host arena 按需
  pin（`[host-kv] extents=1 pinned=64 MiB budget=22758 MiB lazy=on`）。
- 若 Host arena 也放不下，自动 lazy `KVSpillFile` 把 host-only extent 写到 SSD（容量
  `logical_kv_bytes + host_kv_payload_bytes` = 646 MiB；`NINFER_KV_SPILL_MB>0` 显式定容、
  `=0` 禁用、未设自动；未触发时不创建文件）。详见 kv-spill 文档。

### 3.3 资源余量实测

- GPU（24 GiB）：C8+1M 启动后 free 1898 MiB、8 并发短请求后 1567.5 MiB；无 WDDM enter、
  无 cudaError、无 fallback。
- RAM（64 GiB）：host-context budget = 空闲物理内存的 1/2（本次 23,044 MiB）并按 64 MiB
  extents 懒 pin；QSA pinned 4060 MiB；请求后系统可用物理内存 26.8 GB（旧 build 实测），
  `[qsa-stream] host_mem avail_phys_mib=... total_phys_mib=...` 启动时记录。
- Disk：QSA backing 42.5 GiB 放在系统盘 `%TEMP%`（本次 C: 76.5→34.0 GB），停止后自动恢复；
  每层 2 GiB headroom 检查；legacy spill lazy 未建文件。

## 4. QSA dirty 回写契约修复

`qsa_prepare_streamed` 通过 mapped pinned window 写 KV；`KvStreamHostTier::release_slot`
只在 `slot_dirty_==1` 时把被驱逐槽回写到 backing。此前 direct prepare 分支与 captured
replay 都不 mark dirty，跨过 window 边界（C8+1M/C8+262K auto：window 32768 blocks / 8 rows
→ direct 上限 4096 blocks = 16384 tokens/lane）后，下一次 demand 驱逐会丢最新 KV 字节。

修复：

1. `qsa_layer.cpp` direct 分支在 prepare 前按 host mirrors 的 `(table_row, position/4)` 对
   每层调 `mark_dirty_global`；mirrors 缺失时保守 `mark_all_mapped_dirty()` 并一次告警。
2. `decode.cpp` ordinary captured replay：在所有层 pin 之后、graph launch 之前，按 active
   rows 的 `(table_row, position/4)`（含 loop pass rows）mark dirty。
3. `decode.cpp` `pre_pin_qsa_verify`（MTP/DFlash captured verify replay）：新增
   `first_positions` 参数，按 `[first, last]` 区间 mark dirty，并覆盖 loop T>=2 的 pass rows
   （与 pin plan 的 `table_row + pass * max_concurrency` 一致）。

测试：`test_qsa_stream_host_tier.cpp` 覆盖 dirty 驱逐回写、clean  victims 不回写、
`mark_all_mapped_dirty`、缺失 backing dir 报错；数值门（每 lane >16384 tokens 跨边界 vs
大 window 对照）由 verifier 在真机运行。

## 5. QSA 分块与无稠密掩码（核查结论）

- 已实现按 Query window 分块：`indexer_plan()` 中 `window_tokens = min(tokens,
  max(1, indexer_window_queries()/batch))`，默认 `NINFER_QSA_INDEX_WINDOW=64`（上限 256）。
  q4native 262K 统一 recipe 会显式设 `NINFER_QSA_INDEX_WINDOW=256` 与
  `NINFER_QSA_REFINE_SPLIT=16`（1M 不套用该 recipe）。
  `allocate_indexer_workspace()` 只分配
  `scores[columns, window_tokens*batch]`（FP32）与
  `candidates[selected, partitions, rows]`（I64）；`launch_indexer/_streamed` 按
  `for (begin += window_tokens)` 逐窗口执行 score/partition/finish。
- 64K 单层默认（window=64，columns=16384，partitions=4，selected≤512）：
  scores = 4 MiB，candidates ≤ 1 MiB；窗口 256（q4native 262K recipe 的实际值）：
  scores 16 MiB + candidates ≤ 4 MiB（合计 ≤20 MiB）。
- 262K（columns=65536，partitions=16）：window=64 时 scores 16 MiB + candidates ≤4 MiB；
  recipe 的 window=256 时 scores 64 MiB + candidates ≤16 MiB（合计 ≤80 MiB）。
- 1M 单层默认：scores = 64 MiB，candidates ≤ 16 MiB（合计 80 MiB）；最大窗口 256：
  scores 256 MiB + candidates 64 MiB。均远低于用户引用的 36.5 GiB / 1.18 GiB。
- 不构造 `[B,S,S]` 布尔/整型掩码：索引器输出 `block_ids [selected, tokens, rows]` 直接传入
  `qsa_sparse_gqa` / `_streamed`（`sparse_gqa_arguments.cuh` 只读 ids/counts，无 mask 指针）。
  只有显式诊断 `NINFER_QSA_DENSE_READ`（非 streamed batch1）或短/无 indexer 的 dense arm
  才走稠密注意力；`NINFER_QSA_REFINE_SPLIT` 为可选优化，引擎默认关闭（q4native 262K
  recipe 设 16），开启时 workspace 只按 `4*selected*tokens*rows` 且仅在 arena 有余量时
  分配（如 prefill chunk 4096/batch1/selected 512 时约 32 MiB）。

## 6. 验证与残余风险

- 构建：`ninfer ninfer-perplexity ninfer-serve ninfer_bench` +
  `ninfer_kv_spill_file_test ninfer_kv_capacity_test ninfer_qsa_stream_host_tier_test
  ninfer_qsa_kv_stream_host_upload_test ninfer_qsa_eager_pin_test
  ninfer_qsa_stream_runtime_resize_test ninfer_controller_recipe_test`；ctest 7/7 PASS。
- 已验证（build4–build6，`H:\dshworkfiles\.temp\decode-diagnose\verify-c8-1m-*`）：
  8K auto stock/LOOP（free 2.21/2.11 GiB，graph captured，sha `9e3d0ce622e11e19`）；
  C8+1M clean 8/8 HTTP 200（wall 14.2–16.2 s；WDDM free 1898→1567 / 1849→1540 MiB
  （build4/6），build7 全冷请求 1896→1008 MiB（仍 > WDDM LOW 850，无 WDDM enter，
  StateImage 1/8→8/8、pool 16986.75 未变；旧 build 1477 MiB），pool 16986.75 /
  16935.75 MiB，无 spill 文件创建，temp 清理）；C1 262K / C1+LOOP T2 /
  C8 262K 回归（C1+LOOP T2 resident=4096 host_payload≈3MB，T1/T2/T1 sha
  cfa9cfbc/6399868d/cfa9cfbc；C8 262K 8/8 200 wall 3.70s，free 2194→2142 MiB）；
  `NINFER_QSA_HOST_TIER_DIR` 指向 R: 目录（日志 path、退出自动删除）、缺失目录启动报错并给出
  路径；QSA dirty 单 lane 强制窗口数值门（C1 262K `--no-cuda-graph`，85k chars/20,939
  tokens，Arm A window=4096 跨 direct→demand 边界 vs Arm B window=65536 无驱逐，冷/暖
  输出均 `f0222320d8eb0568`）；24-id precision（`--max-context 8192`，streamed-expert
  fallback）`760 1156 682 ... 4434 279` 与修前一致；q4native PPL(512/256) 1.175399。
  C8 多 lane 贪心存在既有多种 outcome（A/A2/B 每 lane sha 集合不同但 8/8 200），故数值门
  以确定性的单 lane 臂为准。
- **legacy spill 端到端已修复并通过**：根因是 `profiles/` 没有 bf16 的 measurement 时
  precision-seed 策略把全零 root `expert-profile.bin` 清掉、落到 dynamic bootstrap
  （无 route prior → host-only experts 每步跨 PCIe 取，24-token 请求 prefill 7.4 tok/s，
  14.7k prompt ~33 分钟）；另默认 harness 的 `NINFER_EXPERT_HOST_ARENA_MB=1024` 使
  complement 4292 > host routed slots ~1474，static host-leg 不可行 → dynamic window +
  unslotted + WDDM 压力停在 materializing。修复：precision 无直接候选时从 `profiles/`
  取同 bucket 最近实测 profile（fp8→int8→rk4v4）seed（`measured kv fallback for bf16`）；
  harness 用 `-KeepFamilyDefaults`（family host arena ~28884 MiB / static seats 4292）+
  `NINFER_LMCACHE_RESTORE=0` 使 req#2 冷路径。实测：req#1 8.0 s（prefill 3.21k tok/s）、
  req#2 3.4 s 出现 `[spill] need=82575360 freed=82575360 candidates=2`；pool dump
  `spilled_pages=205 spilled_bytes=268697600 fetched_pages=1`；spill 文件 267,386,880 B；
  `-HostMb 1024` 对照不 spill，两臂 r1 内容逐字一致（r2 在旧 Dec14 证据也有 run-to-run
  变化，不作逐位门）。
- 已知/残余：
  - 8K LOOP autoload T=2 首请求 WDDM 瞬时 free 602–614 MiB（既有机制处理），启动稳态
    2.06–2.11 GiB 在带以上。
  - C8×1M 真实 1M-token prompt 未在本轮逐 token 实测（仅短/中 prompt 8 并发 + 历史
    Round 116 300 波 2400 请求 soak）；QSA dirty 数值门覆盖 >16384 tokens/lane 的驱逐边界。
  - 持久化 checkpoint 恢复与冷 prefill 的输出 sha 不同是既有行为：HEAD release 与新
    build 恢复同一旧 state 都得到 `cef46a860541efa1`；新 build 冷/自恢复与旧 build 冷均为
    `cfa9cfbc83308002`（`verify-c8-1m-262-c1-head-release*.json`、`*-local-req1/req2.json`）。
  - legacy spill 首次建文件在 NTFS 会按全长占盘；写入前会检查 free + 2 GiB headroom。
  - QSA 262K/1M 默认不做整步图捕获（multi-lane graph 默认 off；C1 262K build4 实测仍
    `[graph] skipped: layer needs host fetch`，即便 q4native recipe 打印
    `NINFER_HOST_LEG_GRAPH=1` 等 env，静态 host-leg 条件未满足；属 expert-residency
    非 KV 问题，本轮未改）。
  - QSA streamed 的 captured replay pin/dirty 覆盖的是本机 24GB 上启用的 O1/host-leg
    ordinary graph 与 MTP/DFlash verify 路径；若在超大显存卡上 every_layer 使普通
    ordinary graph 或 PrefillLayerGraphs 在 QSA streamed 下启用，这两类 replay 目前没有
    host pre-pin/dirty 钩子（既有设计限制，本轮未改）。
