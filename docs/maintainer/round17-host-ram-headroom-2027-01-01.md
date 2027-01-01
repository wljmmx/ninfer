# Round 17 / task-94：主机 RAM 显式余量 — 派生 host-context 预算加入 OS/LMCache 预留

- 工作树：`H:\TeleAgentWorks\perf-regress`（HEAD `64e1413be`，未 commit）。按要求未跑 GPU、
  未做 MSVC 工程构建（仅 `cl /Zs` 语法检查 + g++ 独立 host 测试）。
- 本轮改动（未触碰 task-92 的 engine_core.h 与 tier-ssd 的 ffn.cpp）：
  - `src/runtime/engine/host_arena_budget.h`
  - `src/runtime/engine/model_instance.cpp`（`normalize_engine_options` 派生 host-context 处）
  - `tests/runtime/test_host_arena_budget.cpp`
- 报告：本文档 `docs/maintainer/round17-host-ram-headroom-2027-01-01.md`。

## 0. 结论与默认预算数值

**派生 host-context 预算改为**
```
budget = max(floor_4GiB,
             min(free_host_physical / 2,
                 max(0, free_host_physical - host_expert_arena - host_ram_reserve)))
```
- `host_ram_reserve` 默认 **8192 MiB（8 GiB）**，env `NINFER_HOST_RAM_RESERVE_MIB` 可调；
  `0` 恢复旧行为（仅 free_host/2，无视 arena/reserve）；非法/空字符串回退 8192。
- `host_expert_arena` 取本进程环境的 `NINFER_EXPERT_HOST_ARENA_MB`（q4native 262k recipe 默认
  19000 MiB；显式 env 仍优先）。未命名 arena 时为 0，公式仍以 reserve 封顶。
- 仅作用于**派生默认**（`cache.host_capacity_bytes` 无值且 Generation 场景）；显式
  `--host-context-mib` / `ContextCacheOptions::host_capacity_bytes` 完全保持原语义，不进入此公式。
- 预算仍是 **lazy cap**：派生时不 pin/commit 任何内存；`[host-kv] extents=0 pinned=0` 直到实际
  页面到达；既有 Windows commit / WDDM shared-memory ceiling 与 construct-time tier-plan
  重解/回退（`host_context_budget_was_derived`）保留。
- 显存规则未变：~1300 free / WDDM low850 high1100 / band[1200,1300] / KV SSD 余量 /
  QSA host-tier auto·perf·stable 控制器策略全部不动。

live 数值（单位 MiB）：

| 场景 | free_host | arena | reserve | 旧预算（free/2） | 新预算 |
|---|---:|---:|---:|---:|---:|
| live v1.4.8 17:23 实测 | 48577 MiB | 19000 MiB | 8192 MiB | 24288 MiB（24288.5） | **21385 MiB**（48577−19000−8192） |
| live 17:14 日志 | 48997 MiB | 19000 MiB | 8192 MiB | 24498 MiB（24498.5） | **21805 MiB**（48997−19000−8192） |
| reserve=0（A/B） | 48577 MiB | 19000 MiB | 0 | 24288 MiB | 24288 MiB（旧行为） |
| 小内存盒（floor） | 30000 MiB | 19000 MiB | 8192 MiB | 15000 MiB | **4096 MiB**（floor 触发；floor 可压过 reserve） |
| 大内存盒（half 仍约束） | 60000 MiB | 19000 MiB | 8192 MiB | 30000 MiB | **30000 MiB** |

live 48577 下 `arena + budget = 19000 + 21385 = 40385 MiB`，恰为 `free_host − 8192`，即这两个
host 主子系统在最坏情况下全部 pin 满后仍给 Windows/LMCache/其他进程留 **8 GiB**（旧预算下
`19000+24288=43288`，只余 ~5 GiB，且 long-run pinned extents 继续增长就压到更低）。

## 1. 内存账与用户观察

### 1.1 旧 live（v1.4.8）实测
- 17:14 旧启动日志（已被 17:23 重启覆盖，按 lead/task 摘录）：`[host-context] budget: 24498 MiB
  (derived: 1/2 of 48997 MiB free physical RAM)`；`host expert arena 19000 MiB`（separate，
  recipe `NINFER_EXPERT_HOST_ARENA_MB=19000`，`NINFER_HOST_FULL_PIN=1` → pinned mapped 19000）；
  `host KV budget 23927 -> 21779 MiB`；`[ledger] ram used=19162 MiB cap=24498 | expert_arena_mb=19000
  | kv-host=162`；`host-context 24498 charged, lazily pinned in 64 MiB extents`。
- 17:23 新 live（pid 98980）实测：`free physical 48577 MiB` → `budget 24288 MiB`；`[host] arena
  allocated 19000 MiB`；`[ledger] ram used=19162 MiB cap=24288 | expert_arena_mb=19000 |
  kv-host=162`；host KV payload 仅 162.9 MiB（`[host-kv] extents=0 pinned=0 MiB budget=24288
  lazy=on`），QSA 固定 host claims：pinned window 680 MiB + slot table 20 MiB + index 0，
  media 1–2 GiB，token-embedding mapped 272.8 MiB，prefill staging arena 216–232 MiB（host capped），
  LMCache server/state sidecar 在进程外。
- lead 现场实测：engine `PrivateMemorySize64=50,896 MB / WorkingSet=28,875 MB`（64 GB 总内存），
  host free RAM 18.9 GB（启动时 free 48.5 GB），nvidia-smi/runtime free 正常；
  host budget 24.3 GB + arena 19 GB = 43.3 GB 的**上限**只留下 ~5 GB 主机余量；若长跑 host KV
  pinned extents/checkpoint sidecar 全部长到 cap，windows/LMCache/其他进程余量会被压到 <5 GB，
  与用户“内存也会全部占用，没有留余量”的长期体感一致。
- 说明：`host-context budget`（24288）是 charge/记账 cap，不是立即 pin 的 24 GB；17:23 启动点
  实际 `ledger ram used=19162 MiB`（19000 arena + 162 kv-host），所以当时 host free 18.9 GB 是
  “arena 19GB 已 pin + 其余未到”的结果。用户要求的是**上限层面留余量**（避免长跑 pinned 增长
  把 RAM 占满），因此本轮收紧的是派生 cap，而不是立即分配更多或减少当前 available。

### 1.2 新预算下的 host KV / 262K / 8-lane / QSA 解析
- 新派生 host-context budget = **21385 MiB**（48577 场景）。
- 构造期 `host_state_reserve = 8 * state_image_bytes = 8 * 74,891,264 B = 599,130,112 B =
  571.4 MiB`，所以 `base_host_kv_budget = 21385 - 571.4 = 20813.6 MiB`（日志显示 ~20813/20814 MiB）。
- 旧：base 23716 MiB，tier-plan ceiling 21345 MiB → grant 21345 MiB（`[tier-plan] ram ...
  host_kv_req=23716 host_kv_grant=21345 host_kv_ceiling=21345`）。
  新：auto budget 20814 MiB **小于** ceiling 21345 MiB → grant = 20814 MiB，不再被 later_host
  ceiling 截断（`host_kv_req=20814 host_kv_grant=20814 host_kv_ceiling=21345`），实际生效 host KV
  budget 比旧少约 **531 MiB**（21345→20814）。`[host-context] tier-plan host pre-reservation
  kept` 这行可能不再出现（因为 auto budget 已低于 ceiling、未被 further cap），但 `[tier-plan]`
  与 `[ledger]` 会显示新数值。
- 262K / 8 lanes / QSA host tier 仍可解析：
  - `[kv-plan] lanes=8 extra_slots=8 anchor_slots=8 ... maximum=37450 mode=auto tiering=1
    host_kv_budget=...`；`[kv-tier]` 的 37450 logical / 4096 resident 不变。
  - resolved tokens 上界 = 37450 page groups × 64 tokens/page = **2,396,800 tokens**；8 lanes ×
    262,144 = **2,097,152 tokens** < 2,396,800，且 ≥ max_context 262,144。
  - host KV 实际 payload（非驻留页）= (37450−4096) × 5120 B = 170,772,480 B = **162.9 MiB**；
    新 host KV budget 20,814 MiB 是该需求的 **128 倍**，完全不会限制 logical pages/resolved tokens。
    （host_kv_budget/5120 ≈ 4.26M page 容量 >> 37450。）
  - QSA streamed KV 的真实 KV 在 QSA host tier（pinned window 680 MiB + slot table 20 MiB 已在
    `fixed_host` 计价；21,760 MiB backing 是磁盘文件，不是 RAM）；QSA host-tier controller 的
    window/slots 策略（auto/perf/stable）只依赖 mode/max_context/`qsa-tier-plan`，不受 host-context
    budget 影响；QSA pinned claims 仍从 free_host 中优先扣除。
  - 因此新 cap 不改变 resolved tokens / KV logical capacity / QSA geometry，只把“host KV 最多可
    pin 的上限”从 ceiling 21345 调到 20814 MiB，并把记账/charged budget 从 24288 调到 21385 MiB。
- 显存账完全未触碰（本轮无 engine_core.h/ffn.cpp 修改；task-92 已完成的 WDDM drop-first/pool
  reserve 保持原样）。

## 2. 改动细节

### 2.1 `src/runtime/engine/host_arena_budget.h`
新增（纯 host、无可执行依赖，便于测试）：
- `kDefaultHostRamReserveMib = 8192`、`kDerivedHostContextFloorBytes = 4 GiB`。
- `host_ram_reserve_bytes_from_env()`：读 `NINFER_HOST_RAM_RESERVE_MIB`（MiB），未设/空=8192；
  解析失败回退 8192；`0` → 0（旧行为）；极大值饱和。
- `host_context_budget_derived_bytes(free_host_bytes, host_expert_arena_bytes, reserve_bytes,
  floor_bytes=4GiB)`：
  `free==0 → 0`；`half = free/2`；`claimed = sat_add(arena,reserve)`；
  `after = free>claimed ? free-claimed : 0`；`capped = min(half, after)`；`return max(floor, capped)`。
  纯函数已覆盖边界：free=0、reserve=0、floor、reserve 大于 free、饱和加法等。

### 2.2 `src/runtime/engine/model_instance.cpp`（`normalize_engine_options`，原 L3687-3737）
- 派生分支读取 `NINFER_EXPERT_HOST_ARENA_MB`（recipe 已在 `apply_controller_recipe_defaults`
  中 `set_env_default(..., "19000")`，先于本派生执行）与 `host_ram_reserve_bytes_from_env()`，
  `budget = host_context_budget_derived_bytes(free_host, host_arena_bytes, reserve, kFloor)`。
- 仍保留原有 Windows `host_kv_budget_ceiling` 二次封顶（若 ceiling < budget 则 cap 并打印
  `[host-context] budget capped`）；`cache.host_capacity_bytes = budget; host_context_budget_was_derived
  = true;` 不变。
- 启动日志更新为：
  `[host-context] budget: 21385 MiB (derived: min(1/2 of 48577 MiB free physical RAM, free - host
  expert arena 19000 MiB - host RAM reserve 8192 MiB), floor 4096 MiB; pre-arena figure - the
  tier-plan re-solves it with the host arena/QSA claims at construct; --host-context-mib overrides it)`
- 后续 construct 期 `host_context_budget`/`base_host_kv_budget`/tier-plan 自动沿用新值；显式路径
  (`has_value`) 未改；lazy pin / host_context_arena 未改；host KV payload/容量计算未改逻辑。

### 2.3 `tests/runtime/test_host_arena_budget.cpp`
新增 `test_host_context_budget_derived_ram_reserve()`（已加入 main）：验证
- 48577 MiB free、19000 arena、8192 reserve → **21385 MiB**；
- reserve=0 → `free/2`（旧值 24288.5 MiB，日志按 %.0f 显示 24288）；
- arena=0 且 half 更小时仍取 half；60000 free → 30000（half 仍约束）；
- 30000 free / 19000 arena / 8192 reserve → **4096 MiB**（floor 保留）；
- free=0 → 0；floor 显式 0 时 reserve 结果仍 21385。
既有 host_arena_ask / WDDM budget 测试未改。

## 3. 测试

- `g++ -std=c++20 -O2 -I src -I include tests/runtime/test_host_arena_budget.cpp -o ...`：exit 0；
  运行输出 **`ok`**（含新增 task-94 断言）。
- `cl /Zs`（与 build-win 同 flags，include/src/tests/third_party/CUDA）：
  - `src/runtime/engine/model_instance.cpp` exit 0；
  - `tests/runtime/test_host_arena_budget.cpp` exit 0。
- 未做 MSVC 工程构建/未跑 GPU/未 commit（按要求）；`git diff --check` 0。
- 工作树中 `engine_core.h`、`expert_path_control.h`、`tests/core/test_controller_headroom.cpp`、
  `ffn.cpp`、`tests/runtime/test_prefill_staging_policy.cpp` 等为 task-92/93 或其它 owner 的
  既有改动，本轮未改。

## 4. 默认影响与风险

- **预算/记账下降**：`[host-context] budget` 24288→**21385 MiB**（−2903 MiB）；`[ledger] ram cap`
  24288→21385 MiB；实际 host KV grant 21345→**20814 MiB**（−531 MiB）。host KV 实际 payload
  仅 162.9 MiB，128× 余量，resolved tokens（2,396,800 ≥ 8×262,144）与 262K 服务不变。
- **主机余量**：若未来 host KV/state/home 缓存把 budget 全部 pin 满，`arena + budget` 仍保证
  free physical ≥ 8192 MiB（旧行为只剩 ~5 GiB 且可更低）；实际常态因 budget lazy、host KV payload
  小，启动后 host free 仍接近实测 18.9 GB。Windows/LMCache/其他进程不再与 host KV 抢最后 5 GiB。
- **性能/容量风险**：host KV pin 上限少 531 MiB、budget 少 2.9 GiB；对 262K/8-lane/QSA 无影响
  （需求 163 MiB）；对极大 host KV spill/prefix 缓存（接近 20GB）场景可能更早触发 host cap /
  spill 到 SSD；本轮注释明确 `host_kv_budget_ceiling`/SSD spill 仍保留，如出现 host spill 上涨
  可用 `NINFER_HOST_RAM_RESERVE_MIB=4096` 或 `0` 放宽/回旧，或显式 `--host-context-mib`。
- **floor 边界**：极小内存盒（free_host−arena 后 <4 GiB）仍会保留 4096 MiB floor，此时 8 GiB
  reserve 可能无法完全满足；与旧 floor=4GiB 语义一致，文档明示。
- **显式覆盖**：`--host-context-mib`/ContextCacheOptions.host_capacity_bytes 显式路径完全不变
  （不会被 arena/reserve 改写，仍走原有 ceiling 报告）。
- **QSA host tier 策略**：window_blocks/slots/auto·perf·stable 规则未动；pinned window 680MiB、
  slot table 20MiB、host index 0 仍在 fixed_host 优先计价；qsa backing 21.7GiB 是 SSD 文件。
- **未验证项**：无 GPU 环境验证 `[host-context] budget` 实际启动日志与 262K 请求；旧 17:14 live
  日志被覆盖，无法确认长跑 host pinned extents 实际峰值；需 lead GPU 验证（§5）。

## 5. lead GPU 验证步骤

1. 同步构建 `ninfer-serve`（含 model_instance.cpp/host_arena_budget.h）。
2. 同 live v1.4.8 参数启动（64GB 盒、q4native 262k、C8、vision、draft7、controller auto）。
   期望启动日志：
   - `[host-context] budget: 21385 MiB (derived: min(1/2 of ~48577 MiB free physical RAM, free -
     host expert arena 19000 MiB - host RAM reserve 8192 MiB), floor 4096 MiB; ...)`（free_host
     随机器波动，budget = free−27192 MiB，>=4096）；
   - `[host-context] budget: 21385 MiB charged, lazily pinned in 64 MiB extents`；
   - `[host] arena allocated 19000 MiB`；
   - `[ledger] ram used=19162 MiB cap=21385 MiB | expert_arena_mb=19000 MiB | kv-host=162 MiB`；
   - `[host-kv] extents=0 pinned=0 MiB budget=21385 MiB lazy=on`（或新 cap）；
   - `[kv-plan] ... host_kv_budget=20814 MiB`；`[tier-plan] ... ram: ... host_kv_req=20814
     host_kv_grant=20814 host_kv_ceiling≈21345 ... host_kv_applied=20814 ...`；
     旧 `[host-context] tier-plan host pre-reservation kept ...` 行可能消失（auto budget 已低于
     ceiling；这是预期）；`[tier-plan]` 应仍 `resolved 2396800 tokens (37450 logical / 4096
     resident)` 且 `engine ready` / `capacity KV 2396800 tokens` 正常。
3. 运行一次 262K 附近长上下文（或 88K/186K + 8 lanes 并发）与短 greedy：确认请求可入队、
   prefill/decode 正常、无 KV residency 拒绝、无 QSA host-tier 策略/几何变化；`[kv-residency]`
   仍 resident 4096/37450、host_kv=162.9MiB。
4. 监控主机：启动后 free physical（预期仍 ~18.9GB；若 host KV 尚未 pin 不会立即减少）；长会话
   后 `[host-kv] extents/pinned`、`[ledger] ram used/cap`、Windows free RAM、engine Private/WS；
   若 host KV 接近 20GB，free 应稳定保持在 ≥8GB（旧行为会到 ~5GB）。
5. A/B：`NINFER_HOST_RAM_RESERVE_MIB=0` 启动应回到 `budget 24288 MiB` / `host_kv_grant 21345`
   （旧行为）；`NINFER_HOST_RAM_RESERVE_MIB=4096` 时 `free−19000−4096=25481 > half 24288.5`，
   half 仍约束 → budget 仍约 24288 MiB（等同旧值；只有 reserve > 5288.5 MiB 才会低于 half 而收紧）；
   若想放宽到旧值使用 0 即可。若显式
   `--host-context-mib 24000`：应不受 cap 影响、保持 24000 MiB（原有 ceiling 告警若适用仍打印）。
6. 回归：task-92 的 WDDM drop-first/pool reserve 行为不受影响（本轮未改 engine_core.h）；
   短/长 prompt、cache 命中、1-state 自动切换正常。

## 6. 后续可选

- 若后续 host KV payload 增长到接近 20GB 或引入更多 host tier 副本，可把 8 GiB reserve 纳入
  `host_context_arena` 的 eviction/回收策略（当前 arena 只增不减，lazy extents 在页面到达时 pin），
  或给 `host_arena_budget.h` 的 ceiling 计算同样追加显式 OS/LMCache 余量（当前只对派生 budget 做
  主子系统 cap；Windows commit/WDDM ceiling 已另有 3–6 GiB 保留）。
- 增加 `[host-trace]`/`[mem-trace]` 采样（可选）：启动/长会话前后打印 free host RAM、host-kv
  pinned、Private/WS，验证 8 GiB reserve 的实际效果；本轮无 GPU 日志故未加代码。
