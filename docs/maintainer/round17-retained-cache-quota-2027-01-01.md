# Round 17 / task-95：Retained caches 定额容量 + LRU 淘汰

- 工作树：`H:\TeleAgentWorks\perf-regress`（HEAD `33b7e35ab` + lead 未提交的 reserve 默认回 0/doc
  改动；未 commit）。按要求未跑 GPU、未做 MSVC 工程构建（仅 `cl /Zs` 语法检查 + g++ 纯策略测试）。
- 本轮未改 `ffn.cpp` / `host_arena_budget.h` / tier 预算 / task-92 的 WDDM 逻辑；未把 pool
  reserve 默认改回 384（lead 已回 0，保留 opt-in env）。
- 改动文件：
  - `src/runtime/engine/context_cache/retained_quota.h`（新增，纯策略）
  - `src/runtime/engine/context_cache/resource_manager.h`
  - `tests/runtime/test_host_arena_budget.cpp`（新增纯配额断言）
  - `tests/runtime/test_resource_manager.cpp`（fixture 补齐 `checkpoint_geometry()` /
    `Summary.spilled_kv_bytes`，使真实配额代码可在既有 host 测试下编译）

## 0. 结论

真正根因（用户指出）成立：`ResourceManager::shared_` 在 `publish()`（SharedPrefix checkpoint）
只 `push_back`，**没有数量/字节配额**；`finish()` 只把 owner 标成 `active=false`，**finished owner
的 private points 仍留在 `owners_`**，`prune()` 只删除 `!active && points.empty()` 的 owner，
只有 reclaim 压力或 engine `release_all()`（WDDM/QSA/idle）才回收。长 agent 会话每个完成请求
留下的 SharedPrefix + private continuation points 无限累积；上一轮证据：旧 live WDDM enter
free=0 → shrink 释放 4609 MiB + release retained caches 后 `release free=6858 MiB`，
`6858 − 4609 = 2249 MiB ≈ 2.25 GiB` 只能是 retained context/prefix/checkpoint/LMCache 设备副本
累积（4 个长请求 ≈ 560 MiB/请求），把原本 ~1300 MiB 的 free 压到 0。

本轮实现：**显式 retained-cache 总字节配额（默认 512 MiB），publish/finish 即时按 LRU 淘汰**
SharedPrefix 条目与 finished owner 的 private points；不再只依赖 WDDM drop。
`NINFER_RETAINED_CACHE_BUDGET_MB` 可调，`0` 恢复旧行为；`finish()` 的 private points 已纳入配额
（见 §2），active owner 当前绑定的 points 仍受保护。

## 1. 配额公式、范围与默认值

### 1.1 单条目 footprint（bytes）
```
footprint(h) =
    state_slots         * checkpoint_geometry().state_image_bytes
  + main_kv_pages       * checkpoint_geometry().page_bytes
  + backend_kv_pages    * checkpoint_geometry().page_bytes
  + host_bytes          (Host-arena state / KV replicas)
  + spilled_kv_bytes    (SSD spill file replica)
```
数据来源：`Program::checkpoint_footprint({h})`（`ContextResourceUsage{state_slots, main_kv_pages,
backend_kv_pages, host_bytes}`，已区分 device/host/spilled）、`Program::checkpoint_summary(h).
spilled_kv_bytes`（task-35 单独报告 SSD spill 字节，避免与 host_bytes 重复）、
`Program::checkpoint_geometry()`（`page_bytes`、`state_image_bytes`，无需新增 Program API）。
说明：
- 逐 holder 求和是**保守上界**：多个 checkpoint 共享物理页/StateImage 时真实 union 更小；
  配额可能比真实 union 更早触发（宁可多淘汰，不超配额）。
- backend KV 用 main `page_bytes` 估算（draft/backend page stride 未单独暴露；通常远小于 main，
  主要影响极端 DFlash backend 场景，风险见 §4）。
- host state replica 通过 `host_bytes` 计入；SSD spill 字节通过 `spilled_kv_bytes` 计入（配额是
  device+host+spill 总保留 footprint，不只是 VRAM）。

### 1.2 配额范围
- `shared_` 中所有 valid SharedPrefix 条目；
- `owners_` 中 **`active == false`** 的 finished owner 的全部 `points`（InputReplay / LongAnchor /
  Continuation 等 private points）；
- `active == true` 的当前请求 owner points **不计入/受保护**（当前绑定不能淘汰）；
- `waiting_` 持有的 handle 不计入新条目，但若某条目被 waiting/lease/其他 holder 引用则
  `evictable=false`，永不淘汰；
- `reference_count(handle) == 1`（只有自身 holder，无 owner point/waiting）+ `!checkpoint_metadata
  .leased` 才可淘汰；owner point 需 `reference_count==1` 且 `!leased`；shared 条目需
  `reference_count==1` 且 `!leased`。

### 1.3 默认值与依据
- 默认 **512 MiB**（device+host+spill 总 retained footprint），在构造时读一次
  `NINFER_RETAINED_CACHE_BUDGET_MB`：
  - 未设/空：512；
  - `0`：禁用配额，回到旧无限 retention（A/B）；
  - 合法 MiB 数：该值；非法/负数：回退 512。
- 依据：旧 live 4 个 88K 长 agent 请求累积 ~2.25 GiB；512 MiB 约为其 23%，把 retained 设备
  占用限制在 free band 余量（~1300−850=450 MiB 级）附近，使长期 free 不再被压到 <850/0；
  正常一个 SharedPrefix checkpoint 总 footprint 约 150–200 MiB（state 74.9 MiB + host state
  replica ~75 MiB + 少量 KV/spill），512 MiB 可保留 ~2–3 个最近共享前缀供下一轮复用；
  private owner points 通常更旧/更多，会优先被 LRU 淘汰。
- 若单个刚发布的 shared 条目自身 footprint >512 MiB（极大的 loop/T=2/262K checkpoint），
  严格配额：**不保留该条目**（连同其它可淘汰项一起释放，日志 `newest_over_budget=1`）；
  若希望保留这样的单条前缀，可临时调大 `NINFER_RETAINED_CACHE_BUDGET_MB`。这样保证单条
  巨型 checkpoint 不能绕过配额（不会静默把 free 吃光）。

## 2. 实现（ResourceManager）

### 2.1 纯淘汰策略 `src/runtime/engine/context_cache/retained_quota.h`
- `RetainedQuotaEntry{id, bytes, last_touch_ms, ordinal, evictable}`；
- `plan_retained_quota(entries, budget_bytes, newest_id)`：
  - `budget==0` → 不淘汰（旧行为）；`total<=budget` → 不淘汰；
  - 候选 = `evictable && id != newest_id`，按 `(last_touch_ms, ordinal, id)` 升序（最旧优先；
    `last_touch_ms` 用 engine 单调 ms，ordinal/owner token 统一由会话的 `ordinal_` 生成，可比较）；
  - 逐条选入 `evict_ids` 直到 `remaining<=budget`；
  - 若仍超预算且 `newest` 存在、可淘汰、`newest.bytes > budget` → 也淘汰 newest 并置
    `newest_over_budget=true`；
  - 被保护条目（`evictable=false`）计入 total，但永不进入 evict_ids；若保护条目单独导致超预算，
    返回可淘汰的最多结果并保留剩余（由调用方日志暴露）。

### 2.2 `resource_manager.h`
- 新增静态 `retained_cache_budget_requested()` + 成员 `retained_cache_budget_bytes_`（构造时解析
  env，默认 512 MiB）。
- `Owner` 新增 `last_touch_ms`：`adopt()` 新 owner/复用 owner 均设为 `now_ms`；`publish()` 更新
  publisher owner 的 `last_touch_ms=now_ms`（与 `Shared::last_touch_ms` 同单位）；resumed
  `take_over` owner 同样刷新。shared 条目在 adopt 复用时已更新 `last_touch_ms`。
- `publish()`：SharedPrefix 新条目入 `shared_` + `index_` 后设 `newest_shared=handle`；无论
  shared 或 private 分支，在 `balance_reused(program)` 后调用
  `enforce_retained_quota(program, newest_shared, "publish")`。
- `finish()`：`owner->active=false`、session 更新、`prune`、`balance_reused` 后调用
  `enforce_retained_quota(program, std::nullopt, "finish")` —— **finished owner 的 points 从此按
  LRU 纳入配额**；被淘汰的 point 从 owner.points 移除（`remove_point`，最后引用时调用
  `program.release_checkpoint`），随后 `prune()` 自动删除 points 已空的 inactive owner。
- `enforce_retained_quota()`：
  - `enabled_ && retained_cache_budget_bytes_ !=0` 才生效；先 `prune(program)`；
  - 收集 `shared_` 条目 + 所有 inactive owner points，计算各自 footprint/`evictable`/LRU key；
    调用纯策略；
  - 淘汰 shared：从 `shared_` 删除 → 若 `catalog_reference_count==0` 则 `index_.erase` →
    `release_unreferenced(program, handle)`（`reference_count` 已确认仅 shared 自身持有且未 leased）；
  - 淘汰 owner point：`remove_point(program, owner, handle)`（只有最后引用才释放 Native
    checkpoint），owner 变空后由 `prune()` 清除；
  - 若超预算则打印一行日志（无论是否成功淘汰，evicted=0 表示全被保护/引用）：
    `[retained-quota] where=<publish|finish> total_before=... MiB retained=... MiB budget=... MiB
    evicted=<n> (<...> MiB released) newest_over_budget=<0|1> entries(shared=<n> owner_points=<n>)`
    （保留/淘汰/释放 MiB、条目数、budget 均可见，便于 live 验证）。
- **不破坏语义**：active owner/current binding、waiting/lease 引用、owner points 替换逻辑、
  `reclaim_order`/`retained_prefixes`/`victims`、`release_all` 均未改；淘汰只发生在
  `reference_count==1 && !leased` 的 inactive/shared 条目上；LMCache/外部记录不受影响
  （LMCache 仍可恢复被本地淘汰的前缀；无外部缓存时下一轮冷重算，可接受）。
- 验证 finished owner private points：**确认会累积**（finish 后 points 保留、owner 不清），
  本轮已将其与 shared_ 一起纳入默认 512 MiB 配额，避免“只限 shared_ 但 private points 继续
  泄漏”的漏洞。

## 3. 测试

- `g++ -std=c++20 -O2 -I src -I include tests/runtime/test_host_arena_budget.cpp -o ...`：
  exit 0；运行输出 **`ok`**。新增 `test_retained_cache_quota_lru()` 覆盖：
  - LRU：A/B 各300MiB（touch 100/200），C 300MiB newest touch300，budget500 → 淘汰 A、B，保留 C；
    total=900 报告正确；
  - 受保护最旧条目：protected A(300, touch10) + B(200,touch50)可淘汰 + C(200,touch300)newest，
    budget500 → 只淘汰 B，保护 A 与 newest C；
  - 单条 newest > budget：A100可淘汰 + newest C600，budget500 → 淘汰 A 与 C，
    `newest_over_budget=true`，remaining=0；
  - protected old 400 + newest 400，budget500 → 不淘汰 newest（其 400≤500），remaining=800，
    由调用方日志暴露超预算；
  - 相同 last_touch 用 ordinal 打破平局（ordinal 1 先于 2）；
  - budget=0 不淘汰（旧行为）；under-budget 不淘汰。
- `cl /Zs`（与 build-win 同 flags）：
  - `tests/runtime/test_resource_manager.cpp` exit 0（验证真实 `ResourceManager` 模板/新配额代码与
    更新后的 fixture 可解析）；
  - `tests/runtime/test_host_arena_budget.cpp` exit 0。
- `tests/runtime/test_resource_manager.cpp` fixture：新增 `Geometry checkpoint_geometry()`（默认
  `quota_page_bytes/quota_state_image_bytes=0`，新增可选字段供以后单测设置）与
  `Summary.spilled_kv_bytes=0`；既有测试行为不变（几何 0 时只按 host_bytes 计，远小于 512MiB）。
  该测试的完整链接需要工程 target `ninfer_resource_manager_test`（依赖 `ninfer_runtime_support` +
  CUDA），本次按要求未做 MSVC 工程构建/未链接；请 lead 构建并运行
  `ninfer_resource_manager_test`（以及 `ninfer_host_arena_budget_test`）。
- `git diff --check` exit 0；未跑 GPU、未 commit。

## 4. 默认影响与风险

- **默认行为变化**：retained 总 footprint >512 MiB 时，旧 shared prefixes 与 finished owner
  private points 会在 publish/finish 即时被 LRU 淘汰；最多保留 ~2–3 个最近共享前缀（视条目
  大小）。好处：长期运行 retained 有界，free 不会被累积压到 0/WDDM 低带，不再每次都靠 WDDM
  drop-before-shrink 兜底。
- **性能代价**：被淘汰前缀的下一轮若不能从 LMCache 命中，需要冷重算（TTFT 增加/prefix cache
  命中率下降）；这是有界缓存的正常取舍。`NINFER_RETAINED_CACHE_BUDGET_MB=0` 可回旧无限行为做
  A/B；调大（如 1024）可保留更多前缀但占用更多 free。
- **保护语义**：active 请求的 owner points、waiting_ 持有、leased checkpoint 永远不淘汰；若
  保护条目单独超过预算，日志 `retained=...>budget` 且 `evicted=0/部分` 显示，不会崩溃；需进一步
  排查是否有泄漏的 active owner/waiting 引用。
- **单条超大 newest > budget** 会被直接丢弃（不保留），日志 `newest_over_budget=1`；极端
  loop/T=2/262K 场景若希望保留需调大 env。
- **公式近似**：backend KV 用 main page_bytes；逐 holder 求和未做 alias 去重（保守，可能早淘汰
  一点）；未计入 active owner points（当前请求内存，请求内生命周期由既有机制管理）；未计入
  LMCache 进程外缓存。
- **并发**：ResourceManager 方法由 worker/提交线程按既有锁/串行约定调用；`enforce_retained_quota`
  只操作 manager 自身 vectors/program，无新增锁；publish 在提交线程、finish 在 worker，若两者
  并发已有既有纪律（本改动不改变调用点上下文）。
- **旧行为 A/B**：`NINFER_RETAINED_CACHE_BUDGET_MB=0` 时 `enforce_retained_quota` 直接返回，
  publish/finish 路径与旧版一致（除新增 `Owner::last_touch_ms` 字段赋值，无行为影响）。
- **未验证**：未跑 GPU/live；`test_resource_manager` 完整链接未跑（需 lead 工程构建）；实际
  footprint 数值需在 live 日志 `[retained-quota]` 中确认（见 §5）。

## 5. 后续 GPU 验证步骤

1. 构建 `ninfer-serve` 与 host 测试：`ninfer_resource_manager_test`、`ninfer_host_arena_budget_test`，
   全部通过（特别是 owner/waiting/lease 保护语义与既有 resource manager 测试）。
2. live 同参数启动（q4native 262k、C8、vision、draft7、controller auto、默认配额 512 MiB）：
   - 启动日志不出现 `[retained-quota]`（无 retained 超预算）或首次长请求后出现一行
     `[retained-quota] where=publish total_before=... retained=... budget=512 ... evicted=...`。
   - 长 agent 会话脚本：连续 4–8 个 88K/108K prompt（含 cache 命中/冷启动、可复现 17:14 序列），
     观察日志 `[retained-quota]` 的 `retained` 始终 ≤512 MiB（除 protected 单独超预算的警告），
     `evicted`/`released` 字节合理；`shared_/owner_points` 条目数不随请求数无界增长。
   - `cudaMemGetInfo` free / `[wddm-governor] enter`：期望不再出现 `enter free=0.0MiB` / 13180→
     11644→10107→8571 级联 / 17.7s recovery repivot；free 稳定在目标~1200–1300 以上；仍保留
     task-92 的 WDDM drop-before-shrink 作为兜底。
   - decode 吞吐：长 agent 请求中 decode 不应因 retained 占满降到 25 tok/s；短 greedy 与
     round15/17 基線 ~120–135 tok/s 对照。
3. A/B：`NINFER_RETAINED_CACHE_BUDGET_MB=0` 应复现旧行为（shared_/owners_ 无界累积、free
   逐步降到低带、WDDM enter 级联）；`NINFER_RETAINED_CACHE_BUDGET_MB=1024` 观察保留更多前缀时
   free 下降幅度，确认默认 512 的取舍。
4. 回归：多轮短对话/前缀复用命中率（LMCache 仍在时命中不丢）；`eventual cache 99.6%` 长请求
   仍可服务；owner resume/take_over、waiting/lease 保护用例；无 crash/无 503。

## 6. 后续可选（本轮不做）

- 把配额按目标 free band 动态调整（例如根据 `wddm_free_mib_` 在 256–768 MiB 间取值）或单独
  设备字节配额（当前为 device+host+spill 总 footprint）；需要 GPU 实测数据校准。
- 更精细的 alias 去重 footprint（用 `checkpoint_footprint(handles)` 对全部保留 handles 求 union
  作为配额依据，而不是逐 holder 求和）；可降低保守淘汰。
- 对 finished owner private points 增加“仅保留最近 N 个/每 owner 角色更严”的二级策略；当前
  LRU 配额已覆盖，若 live 发现 shared prefix 被 private points 抢预算可再调。
