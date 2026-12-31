# SSD 第三层统一策略（task-34）：目录 / 配额 / headroom / 启动 GC / sparse-lazy 决策

日期：2026-12-31。依据：`docs/maintainer/three-tier-memory-design-2026-12-31.md` §5、§8（task-34），
`docs/maintainer/qsa-1m-host-tier-architecture.md`（QSA backing 现状），
`docs/maintainer/kv-spill-legacy-three-tier-2026-12-31.md`（legacy spill 现状）。

状态：

- **纯策略头 + host 单测已完成并通过**：`src/runtime/engine/ssd_tier_policy.h`、
  `tests/runtime/test_ssd_tier_policy.cpp`（独立编译运行，未改共享 CMake；注册片段见 §10）。
- **本任务只新增上述两个文件 + 本文档**；没有修改 `kv_stream_host_tier.*`、`program_impl.*`、
  `model_instance.*`、`kv_spill_file.*`、`controller_recipe.h`、`build-win/release/live`，
  未运行构建/GPU，未提交。所有接线由 lead 按 §9 合并（与 task-28/task-31/task-33 的写范围协调）。
- 本文档把"策略决策"和"接线点"分开写：策略数学/分类规则已经在头文件里可测；接线点给出精确
  文件/函数/行为与顺序约束，特别是 **QSA sparse 必须配合"总逻辑容量"准入**（§6.4）。

## 0. 交付物与测试结果

| 文件 | 内容 |
|---|---|
| `src/runtime/engine/ssd_tier_policy.h` | 纯 C++17 header-only 策略：目录解析/路径安全、命名与解析、卷配额与 2 GiB headroom、增长前检查、sparse 策略选择、启动 GC 分类、`SsdTierStats`/`SsdCounters` schema、reason 名称 |
| `tests/runtime/test_ssd_tier_policy.cpp` | 独立 host 测试（无 GPU、不读写真实卷、不改进程 env；env 通过注入 lookup 提供） |
| `docs/maintainer/ssd-tier-policy-2026-12-31.md` | 本文档：决策记录、JSON schema、日志字段、精确接线点、风险 |

测试（2026-12-31，本机）：

```text
g++ (MinGW-W64 x86_64-ucrt-posix-seh, Brecht Sanders r3) 16.2.0
  g++ -std=c++17 -Wall -Wextra -Wpedantic -Werror -I src tests/runtime/test_ssd_tier_policy.cpp -o %TEMP%\ninfer_ssd_tier_policy_test.exe
  -> ok (exit 0)
  g++ -std=c++20 ... (same flags) -> ok (exit 0)
MSVC (VS 18 BuildTools, cl via vcvars64.bat)
  cl /nologo /std:c++17 /W4 /WX /EHsc /I src tests\runtime\test_ssd_tier_policy.cpp
  -> ok (exit 0)
git diff --check -- src/runtime/engine/ssd_tier_policy.h tests/runtime/test_ssd_tier_policy.cpp
  -> clean
```

覆盖用例（共 22 个测试函数，见测试 `main`）：目录优先级 QSA/legacy spill、run 子目录布局、
非法显式 env 不静默回退、路径安全、卷 key、命名构造/解析、配额 headroom 边界、多 store 共享卷、
显式容量不截断、auto 缩减与最小授予、独立卷、free 未知、增长检查边界、sparse 逐 MiB 写满序列、
free 未知下 optional vs required、sparse 策略选择、统一根 GC、显式旧目录 GC、保守 liveness、
reason/stats 名称与默认值。

## 1. 范围与硬不变量

本策略覆盖两个 SSD store：

| store (`SsdStoreKind`) | 现有实现 | 文件 |
|---|---|---|
| `qsa_backing` | QSA streamed host tier 的 pageable 后备（每层一个文件映射，≥512 MiB 才用文件） | `src/ops/softmax_attention/qsa/kv_stream_host_tier.{h,cpp}`，由 `QsaStreamRuntime` 每层构造 |
| `legacy_kv_spill` | legacy paged KV 的 `KVSpillFile`（host extent 放不下时 spill） | `src/core/kv_spill_file.{h,cpp}`、`src/models/common/text_arch/program/program_impl.cpp:334-409,539-619` |

不改变的不变量（与三层设计 §2 一致）：

1. **显式 operator env 永远优先**：目录 env、`NINFER_KV_SPILL_MB`、QSA 几何/窗口 env 等由 plan
   原样读取；plan 只做拒绝与报告（带 reason/shortfall），不悄悄截断或改写显式值。
2. **每个 store 建文件前仍保持 `free ≥ 容量 + 2 GiB` 语义**。统一后变成**每卷共享一个 2 GiB
   headroom**：`sum(各 store 获批逻辑容量) ≤ free − 2 GiB`。这是原语义的可配置超集（单 store 时
   完全等价；多 store 时不再需要"每个文件各自再留 2 GiB"），安全性不降低：固定长度按优先级
   逐个 `SetEndOfFile` 时，第 k 个 store 建文件时 `free_now − 2GiB ≥ 其容量` 必然成立（见 §4.3）。
3. **不允许静默覆盖旧槽、不允许写满目标卷**：legacy spill 仍 free-slot only；QSA dirty flush 在
   余量不足时拒绝写回并保留 pinned 数据，不丢失/不破坏权威层（§6.5）。
4. **默认预算不变**：19000 MiB host arena、full-pin=1、1300 MiB 显存带、QSA window 策略、
   `NINFER_QSA_HOST_TIER_WINDOW`、`NINFER_KV_SPILL_MB` 等均不在本策略内修改。
5. **默认行为兼容**：专用旧 env 的目录/文件名/固定名 harness 全部保持；新增环境
   `NINFER_TIER_SSD_DIR` 只作为旧 env 未设置时的统一根。

## 2. 目录、run 子目录与路径安全

### 2.1 优先级（每个 store 独立解析）

`resolve_ssd_store_dir(SsdDirRequest, env_lookup, context) -> SsdStoreDir`

| 优先级 | QSA backing 的目录来源 | legacy spill 的目录来源 | `source` | 布局 |
|---|---|---|---|---|
| 1 | `NINFER_QSA_HOST_TIER_DIR`（非空） | `NINFER_KV_SPILL_DIR`（非空） | `legacy_qsa_env` / `legacy_spill_env` | **保持历史平铺**：文件直接在该目录，无 run 子目录 |
| 2 | `NINFER_TIER_SSD_DIR`（非空） | `NINFER_TIER_SSD_DIR`（非空） | `unified_env` | `<root>/ninfer-run-<pid>/qsa/` 或 `<root>/ninfer-run-<pid>/legacy-spill/` |
| 3 | OS temp（`GetTempPathW` / `temp_directory_path`） | 同左 | `temp` | 同上的 run 子目录布局 |

要点：

- 两个旧 env 是**按 store 专用**的：只设 `NINFER_QSA_HOST_TIER_DIR` 不会影响 legacy spill（它继续
  走 unified/temp）；只设 `NINFER_KV_SPILL_DIR` 也不会影响 QSA。空字符串等同未设置（与现有
  `getenv && *value` 语义一致）。
- **统一目录**：`NINFER_TIER_SSD_DIR` 指向数据 SSD 根目录（推荐 R:；控制台提示由 console 侧做）。
  wiring 负责 `create_directories(<root>/ninfer-run-<pid>/<qsa|legacy-spill>)`；根目录本身必须
  已存在（与现有 `NINFER_QSA_HOST_TIER_DIR` 的"必须已存在"一致）。正常析构后空 run 目录可由
  退出路径或下次启动 GC 清理。
- **legacy 平铺兼容**：
  - `NINFER_QSA_HOST_TIER_DIR`：文件名保持 `ninfer_qsa_tier_<pid>_<serial>.bin`，直接放在该目录
    （现有 `test_qsa_stream_host_tier` 与运维脚本依赖此布局）。
  - `NINFER_KV_SPILL_DIR` 显式 `NINFER_KV_SPILL_MB>0`：保持固定名 `ninfer-kv-spill.bin`
    （`.temp/kv-regress/b2_spillfile.ps1` 依赖）。
  - auto 容量：文件名**新增 PID 字段** `ninfer-kv-spill-<pid>-<stamp>-<seq>.bin`
    （`ssd_kv_spill_auto_file_name`）；旧 2 字段名 `ninfer-kv-spill-<stamp>-<seq>.bin` 仍被解析器
    识别为"auto 但 owner 未知"（GC 只给隔离建议，不自动删）。现有 wildcard/README 只要求
    `ninfer-kv-spill-*.bin`，3 字段名兼容。
- 目录字符串规范化：去掉尾部多余分隔符（`C:\`、`/`、`\\` 这类纯根保持原样），join 使用根的
  分隔符风格（`ssd_join_path`）。

### 2.2 路径安全（`ssd_check_dir_path`）

拒绝以下输入（返回对应 `SsdPathSafety`）：

| 检查 | 说明 |
|---|---|
| 空 | `empty` |
| 非绝对路径 | 必须以 `X:\`/`X:/`、`\\`/`//`、`/` 开头；`C:relative` 视为相对，拒绝（`relative`） |
| `.` / `..` 组件 | 任何路径组件为 `.` 或 `..`（`dot_component`） |
| 控制字符 | `< 0x20` 或 `0x7f`（`control_character`） |
| 非法组件字符 | 组件内 `:`（ADS/盘符之外）、`< > " | ? *`（`invalid_character`）；总长 > 32767 |
| Windows 保留设备名 | `CON`、`PRN`、`AUX`、`NUL`、`COM1..9`、`LPT1..9`（大小写不敏感，带扩展名也算；`console` 不算） |

- 非法**显式** env：`resolve_ssd_store_dir` 返回 `ok=false`、`reason=unsafe_path` 或
  `invalid_directory`，`detail` 点名 env，**不会回退**到 unified/temp（显式优先 = 显式失败也可见）。
- temp 目录同样校验；为空/相对则拒绝（`invalid_directory`/`unsafe_path`）。
- `pid == 0` 是调用方错误（`invalid_argument`），不产生目录。
- 尚未支持 `\\?\` 扩展长度前缀（`?` 会被判非法）；建议数据 SSD 路径保持简短。长路径支持不在本轮。
- 策略不触碰文件系统：存在性/创建目录/写权限由 wiring 检查并带路径报错。

### 2.3 卷 key

`ssd_volume_key_from_dir(path)`：`C:\...`/`r:/...` → `C:`/`R:`（大写盘符）；UNC →
`//server/share`（小写）；POSIX 根或无法识别 → `/`。调用方若知道更准确的卷标识可自行覆盖
（例如挂载点/卷 GUID）。配额按 `volume_index` 分组，同一卷的 store 共享 headroom；不同卷互不影响。

## 3. 命名与解析（与 GC 共用）

| 名称 | 解析函数 | 规则 |
|---|---|---|
| `ninfer-run-<pid>` | `parse_ssd_run_dir_name` | 严格十进制，pid ∈ [1, 2^32−1] |
| `ninfer_qsa_tier_<pid>_<serial>.bin` | `parse_ssd_qsa_backing_name` | 两个严格十进制字段（serial 可 0，uint64）；pid ≠ 0；`_` 只能有一个 |
| `ninfer-kv-spill.bin` | `parse_ssd_kv_spill_name` → `fixed=true` | 显式容量的历史固定名 |
| `ninfer-kv-spill-<stamp>-<seq>.bin` | 同上 → `pid_known=false` | 旧 auto 名，**不可归属 PID** |
| `ninfer-kv-spill-<pid>-<stamp>-<seq>.bin` | 同上 → `pid_known=true` | 新 auto 名，PID 在首字段 |

构造器：`ssd_run_dir_name`、`ssd_qsa_backing_file_name`、`ssd_kv_spill_auto_file_name`。
任何字段不是纯数字、字段数不对、pid=0 或后缀不对都返回 `nullopt`（GC 视为无关文件）。

## 4. 卷配额与 headroom

### 4.1 输入/输出

```cpp
SsdVolumeFacts { free_known, free_bytes, headroom_bytes = 2 GiB };
SsdTierStoreRequest {
  store: qsa_backing | legacy_kv_spill,
  policy: explicit_capacity | required | automatic,
  requested_bytes,            // worst-case 逻辑容量（QSA: layers*n_blocks*block_bytes；spill: 自动公式/explicit MB）
  minimum_grant_bytes,        // automatic 最小可用授予（legacy spill = 1 个 extent）
  volume_index
};
SsdTierQuotaInput { allow_unmeasured_free=false, volumes[], stores[] };
plan_ssd_tier_quota(input) -> SsdTierQuotaPlan { volumes[], stores[] }   // stores 顺序与输入一致
plan_ssd_volume_quota(volume, stores, allow_unmeasured_free=false)        // 单卷便捷入口
```

输出每个卷：`free/headroom/usable(=max(0, free-headroom))/committed/remaining`。
每个 store：`requested, available, granted, shortfall, enabled, reduced, reason`。

### 4.2 分配顺序与规则（确定性）

处理顺序：**`explicit_capacity`（显式 env 容量）→ `required`（QSA backing）→ `automatic`
（auto legacy spill）**；同类内 QSA 先于 legacy spill；再按输入顺序稳定排序。

| policy | 可行时 | 不可行时 |
|---|---|---|
| `explicit_capacity`（`NINFER_KV_SPILL_MB>0`） | 全额授予 | `grant=0, enabled=false, reason=explicit_capacity_refused`，`shortfall = requested − available`；**绝不部分授予/静默改写** |
| `required`（QSA backing 文件映射） | 全额授予 | `grant=0, reason=free_low`，`shortfall = requested − available`；wiring 抛启动错误（保持现有语义） |
| `automatic`（未设 `NINFER_KV_SPILL_MB` 的 legacy auto） | `grant=min(request, available)`；全额时 `reason=none`；`0 < grant < request` 且 `grant ≥ minimum_grant_bytes` 时 `reduced=true, reason=automatic_reduced, shortfall=requested−grant` | `available==0` → `free_low`；`0 < available < minimum` → `minimum_grant_not_met`；均 `grant=0`，不占用量 |

- 每个 store `available = 该卷 usable − 之前已授予的 committed`；
  `committed += grant`；`remaining = max(0, usable − committed)`。
- `requested_bytes == 0` → `disabled`（不计错误）。
- `available_bytes` 总是给出决策前的可用量，便于日志/错误信息显示差距。
- QSA 只有**文件后备**才进入配额：`backing_bytes ≥ 512 MiB` 且 `NINFER_QSA_HOST_TIER_FILE != 0`
  （现有 `kv_stream_host_tier.cpp:178-181` 判据）；更小/`NINFER_QSA_HOST_TIER_FILE=0` 的 RAM
  后备不请求 SSD 配额。
- `allow_unmeasured_free=false`（默认）：`free_known=false` 时**所有请求** `grant=0,
  reason=free_unknown`（`shortfall=requested`）。`true`：按输入全额授予并标
  `reason=free_unknown_allowed`（warning，非 refusal），`committed` 仍累加、`remaining=0`。这是
  "空间查询失败时保守允许并 warning"的现有语义开关（QSA 旧代码在 `have_free=false` 时跳过检查；
  `KVSpillFile` 旧代码 warning 后继续），默认收紧为拒绝，lead 可按兼容性显式传 `true`。
- 多卷：`volumes[]` 各自独立求解；`stores[].volume_index` 越界 → `invalid_argument`，不授予。

### 4.3 与旧"每文件 free ≥ bytes + 2 GiB"的等价性证明

设某卷开始 free = F，授予容量 C1..Cn，`ΣCi ≤ F − H`（H=2 GiB）。固定长度 store 按同一优先级顺序
逐个 `SetEndOfFile`（实际占用 = 容量），第 k 个创建前卷 free = F − Σ_{i<k} Ci
（实际占用 ≤ 已授予容量，故 free 只会更多）。需要 `F − Σ_{i<k} Ci ≥ Ck + H`，即
`Σ_{i≤k} Ci ≤ F − H`，由总和约束成立。sparse store 创建时不占物理空间，写前再用 §5 检查实际
余量。因此统一后的"卷共享 2 GiB headroom"是旧单文件语义的安全超集。

### 4.4 失败 / 拒绝原因（`SsdReason`，日志/统计共用 `ssd_reason_name`）

| reason | 含义 | `ssd_reason_is_refusal` |
|---|---|---|
| `none` | 成功/无问题 | 否 |
| `disabled` | 请求容量为 0 / 未启用 | 否 |
| `invalid_argument` | 调用方事实非法（pid 0、volume_index 越界） | 是 |
| `invalid_directory` | 目录输入为空/空 temp | 是 |
| `unsafe_path` | 路径不安全（§2.2） | 是 |
| `free_unknown` | 卷余量不可测且未允许 | 是 |
| `free_unknown_allowed` | 不可测但按兼容开关放行（warning） | 否 |
| `free_low` | `free − headroom` 不足 | 是 |
| `store_full` | 增长超过该 store 逻辑容量（含运行时 flush） | 是 |
| `explicit_capacity_refused` | 显式容量放不下（不截断） | 是 |
| `automatic_reduced` | auto 被缩减但仍有可用授予（warning） | 否 |
| `minimum_grant_not_met` | auto 剩余空间不足最小授予 | 是 |
| `sparse_unsupported` / `sparse_disabled` | sparse 回退/关闭（warning，非拒绝） | 否 |

## 5. 增长前检查（物理分配/写前）

```cpp
SsdGrowthRequest { free_known, free_bytes, headroom_bytes,
                   store_logical_capacity_bytes, store_allocated_bytes, additional_bytes, required };
check_ssd_growth(request) -> SsdGrowthDecision { allowed, reason, warning,
                   free_after_bytes, store_allocated_after_bytes, shortfall_bytes };
```

判定顺序：

1. `additional_bytes == 0` → 允许（no-op）。
2. **逻辑容量限制**：`allocated + additional > logical_capacity` → 拒绝 `store_full`
   （即使 `required=true`；`shortfall = (allocated+additional) − capacity`），`allocated_after`
   保持原值。
3. `free_known == false`：`required=false` → 拒绝 `free_unknown`；`required=true` → 允许，
   `warning=true, reason=free_unknown_allowed`。
4. `usable = max(0, free − headroom)`；`additional > usable` → 拒绝 `free_low`，
   `shortfall = additional − usable`，`free_after` 报告会低于 headroom 的值，`allocated_after`
   保持原值。
5. 否则允许：`free_after = free − additional`，`allocated_after = allocated + additional`。

语义：

- `required=true` 用于**不能直接丢弃**的写（QSA dirty flush/checkpoint 写回）；`required=false`
  用于可选 spill。`required` 只影响"余量不可测"这一种情形；有实测余量时不足仍拒绝，由调用方
  保留 pinned 数据/让请求安全失败（§6.5）。
- 调用方在创建固定长度文件时用 `allocated=0, additional=容量` 做一次等价于旧
  `free ≥ capacity + 2 GiB` 的检查；sparse 文件创建时逻辑准入用 §4 的 plan，写回时用
  `additional = 本次新增块数 × block_bytes`（建议每层维护 `n_blocks` 位图，只对首次写回的块计数；
  保守做法是每次 flush 都按 `blocks × block_bytes` 计数，绝不会少算但可能过早拒绝）。

## 6. sparse / lazy 物理增长策略决策（QSA backing）

### 6.1 现状与问题

- C8+1M：10 层 × 2,097,152 块 × 2176 B = 45,634,027,520 B ≈ **42.5 GiB** 逻辑容量。
- 当前 `KvStreamHostTier` 构造：`CreateFileW` → `SetFilePointerEx` + `SetEndOfFile(full)` →
  `CreateFileMappingW` → `MapViewOfFile(full)`；NTFS 上 `SetEndOfFile` 立即按全长分配簇，4K 请求
  也要 42.5 GiB + 2 GiB 空闲。每层各自检查 `free ≥ bytes + 2 GiB`（`kv_stream_host_tier.cpp:188-259`）。
- 现有每层检查在固定布局下等价于总和检查（因为前面的 `SetEndOfFile` 真的吃掉了 free）；**一旦
  sparse 让创建不占空间，这个每层检查就失效**（10 层都看到几乎相同的 free）→ 必须改成 §6.4 的
  总逻辑准入。

### 6.2 候选方案对比

| 方案 | 虚拟地址连续性 / 现有代码改动 | 物理增长 | 启动占盘 | 拒绝/回收能力 | 兼容性/风险 | 结论 |
|---|---|---|---|---|---|---|
| **A. NTFS sparse + 固定长度映射**（`FSCTL_SET_SPARSE` + `SetEndOfFile(full logical)` + 现有 `CreateFileMappingW`/`MapViewOfFile` full） | 线性 `backing_ + global*block_bytes` 不变；kernel/host 路径不变 | 写入已映射区域时按簇（NTFS 默认 4 KiB）分配 | 0（仅元数据） | host 侧 write 前检查；写失败保留 pinned | 需要 NTFS/ReFS 支持 sparse；exFAT/网络盘/某些虚拟盘/EFS 下 `FSCTL_SET_SPARSE` 失败 → 固定回退；稀疏文件崩溃残留逻辑长度很大（`GetFileSize`）但物理小，GC/统计用物理 allocation；`GetDiskFreeSpaceExW` 反映物理分配而非逻辑长度 | **首选（默认）** |
| B. 256 MiB–1 GiB chunk 文件 | 破坏线性后备指针：`backing_block(global)` 需 chunk 表查找；flush/pin/写回/checkpoint 全要改；映射表与回收复杂 | 按 chunk 追加 | 0 | 每 chunk 检查 | 每次 flush 都要两次查表；GC 识别多文件；最坏情况仍需全部 chunk 可用，不能解决准入 | **否决（本轮）**；仅作为未来 sparse 不可用且固定装不下时的实验方向 |
| C. 固定 `SetLength`（现状） | 零改动 | 创建即分配全部 | 42.5 GiB | 创建前检查 | 行为成熟但 4K 请求占满数据 SSD | **回退路径**：sparse 不支持或 `NINFER_QSA_HOST_TIER_SPARSE=0` 时使用 |

**决策：QSA backing 采用 A（sparse 固定长度映射）为默认**，在卷不支持 sparse 或显式关闭时回退 C。
chunk 文件方案本轮不实现（记录于本节供未来评估）。

### 6.3 创建流程（wiring 修改 `kv_stream_host_tier.cpp:213-252`）

1. `CreateFileW(path, GENERIC_READ|GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_ALWAYS,
   FILE_ATTRIBUTE_TEMPORARY|FILE_FLAG_DELETE_ON_CLOSE, nullptr)`（不变）。
2. 若 `choose_qsa_backing_growth_policy(...)` 选择 `sparse_file`：
   `DeviceIoControl(file, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &returned, nullptr)`；
   - 成功：`sparse=true`。
   - 失败（`ERROR_INVALID_FUNCTION`/不支持/被拒绝）：记录一次
     `[qsa-tier] sparse unavailable ... fallback=fixed`，按固定布局继续；此时**必须**已有
     plan 的固定长度逻辑准入（§6.4），否则回到旧检查后抛错。
3. `SetFilePointerEx(size)` + `SetEndOfFile(size)`：逻辑长度始终是完整 backing 长度（sparse 设置
   必须在 `SetEndOfFile` **之前**，否则已分配簇不会被释放）。`SetFilePointerEx`/`SetEndOfFile`
   失败沿用现有清理/报错。
4. `CreateFileMappingW(file, ..., bytes)` + `MapViewOfFile(..., bytes)`（不变，full length）。
   映射失败、文件创建失败的清理路径不变（`CloseHandle` 会触发 DELETE_ON_CLOSE）。
5. 日志：`[qsa-tier] backing=file path=... bytes=... sparse=1|0 allocated_mib=... free_before=...
   headroom_mib=2048 grow=sparse|fixed`。
6. 统计 `qsa_allocated_mib`：Windows 用 `GetCompressedFileSizeW(path, &high)`（sparse 文件返回
   实际磁盘分配；在句柄上也可用 `GetFileInformationByHandleEx(FileStandardInfo)` 的
   `AllocationSize`）；`qsa_written_mib` 用 host 侧累计的首次写回块字节（逻辑写入量）。

### 6.4 准入（关键）：必须按"总逻辑容量"一次规划

sparse 让创建不占空间，所以旧的"每层 `free ≥ 本层 bytes + 2 GiB`"不再足够。wiring 必须在创建
任何层文件**之前**做一次总规划：

- `per_layer = n_blocks * block_bytes`；`total_logical = indexed_layers * per_layer`
  （由 `QsaStreamRuntime` 的 `indexed_layers` 与 `n_blocks_`/`block_bytes_` 得出；
  `qsa_stream_runtime.cpp` ctor，当前 host tier 构造在 `QsaStreamLayerRuntime` ctor 内执行）。
- `resolve_ssd_store_dir`（QSA store，pid=当前进程，serial 逐层递增）→ 若 `!ok` 抛带 `detail`
  的错误（保留现有 "backing directory does not exist..." 文案要点）。
- `free_bytes` 用 `GetDiskFreeSpaceExW(root)`；`plan_ssd_volume_quota`（可包含同卷 legacy spill
  请求，见 §9.3）对 `qsa_backing` 以 `policy=required, requested_bytes=total_logical` 求解。
  - `granted != total_logical`（`free_low` / `free_unknown`）：抛启动错误，信息含目录、需要
    MiB（含 headroom）、可用 MiB、reason；**不要**逐层重试/静默缩小 backing 容量。
  - 通过：把 `sparse` 决策、目录、每层逻辑容量、`admission_checked=true` 传给每层
    `KvStreamHostTier`，跳过其内部旧的每文件 free 检查（否则 sparse 下每层都通过但总和不成立；
    固定回退时总计已保证，逐层重检会错误地在第 2 层起失败）。
- 这样同时满足硬不变量"建文件前 free ≥ 容量 + 2 GiB"（总容量口径）与 4K 请求不占 42.5 GiB
  的验收目标。
- 若 lead 在接线完成前只改 sparse 而不做总规划：必须默认 `NINFER_QSA_HOST_TIER_SPARSE=0` 或先
  不合入 sparse 分支（否则是准入漏洞）。这是本任务标注的最高优先级接线风险。

### 6.5 写前余量检查与安全拒绝

`KvStreamHostTier` 写 backing 的位置全部是 host 侧 `memcpy`（kernel 只写 pinned window）：

- `release_slot`（`:443-447`，被 `pin_block`/`pin_blocks` 触发脏 victim flush）
- `flush_block`（`:552-556`）
- `flush_all`（`:560-...`）
- `resize_window` 中不再驻留块的 flush（`:634` 附近）
- `write_backing_block`（`:667-669`，QSA checkpoint restore 使用）

每处在拷贝前调用 `check_ssd_growth`：

```cpp
SsdGrowthRequest req;
req.free_known = ...; req.free_bytes = ...; req.headroom_bytes = kSsdTierHeadroomBytes;
req.store_logical_capacity_bytes = 本层逻辑容量;
req.store_allocated_bytes = 已首次写回块数 * block_bytes（或上层保守估计）;
req.additional_bytes = 本次新增块数 * block_bytes;
req.required = true;            // dirty QSA 数据不能静默丢弃
const auto d = check_ssd_growth(req);
```

- `allowed=false`：记录 `[qsa-tier] backing grow refused store=qsa reason=... need_mib=... free_mib=...
  headroom_mib=2048 shortfall_mib=...`，递增 `qsa_backing_grow_refusals`，**不写 backing、不清
  dirty、不释放 victim slot**：
  - `release_slot`/`pin_block`/`pin_blocks`：返回失败（-1 / 抛出），不淘汰该 victim；上层请求按
    现有 miss/错误路径安全失败；绝不能用 stale/zero backing 继续。
  - `flush_block`/`flush_all`：返回失败/抛出；`qsa_stream_runtime.cpp:935` checkpoint flush
    路径（`QSA checkpoint row`）需捕获并转为明确的 checkpoint 失败，而不是继续拷贝。
  - `drop_window_mappings`（`:571`，graph recapture 前调用）：当前签名 void 且
    `qsa_stream_runtime.cpp:693` 忽略结果；接线时改为可失败/抛错（或在余量不足时跳过 recapture
    并报错），不能丢 dirty 数据。`resize_window` 同理。
- 写前余量**不够时也可以选择不预检**而让 OS 写失败——**不可接受**：sparse 映射写入可能触发
  未处理异常/部分写，必须由 host 预检拒绝。
- `additional` 的保守估计：每层维护 `std::vector<std::uint64_t>` 位图（`ceil(n_blocks/64)`，C8+1M
  每层 256 KiB，10 层 2.5 MiB RAM，可接受）记录已写回块，首次写回才计入 `allocated`；无位图时
  按每次 flush 的块数计入（会高估，但不会漏）。
- 统计刷新：`qsa_allocated_mib` 用 `GetCompressedFileSizeW` 的真实分配采样（不是逻辑 length）。

### 6.6 legacy spill 的增长策略

- 本轮保持现状：**lazy 建文件 + 首次 spill 时固定长度**（`KVSpillFile` 构造做
  `free ≥ capacity + 2 GiB` 检查后 `resize_file` 全长）；4K 请求没有 legacy spill 需求时不建文件
  （已满足"4K 不占盘"的 legacy 部分）。
- 未来可选 `lazy_sparse`：与 QSA 同样的 `FSCTL_SET_SPARSE` + 固定逻辑长度，写前在
  `KVSpillFile::try_write`（`kv_spill_file.cpp:124-144`）里 `check_ssd_growth`（`additional =
  bytes.size()`, `required=false`）；拒绝时返回 `nullopt`，`spill()` 回滚并把页留在原层（已有
  异常安全契约）。本轮不实现，避免扩大 `KVSpillFile` 改动面。
- 自动容量可能被 plan 缩减（`automatic_reduced`）：wiring 用 `plan.stores[i].granted_bytes`
  作为 `enable_auto_spill` 的容量（仍向下取整到 extent），并在日志显示 `grant=`/`reason=`。

### 6.7 风险清单（sparse）

1. **文件系统不支持 sparse**：回退固定长度；若固定长度逻辑准入不足则启动拒绝（比现状更早、
   更清楚）。`FSCTL_SET_SPARSE` 在 EFS 加密目录/部分压缩目录可能失败；不尝试去压缩/加密属性。
2. **NTFS 簇分配粒度**：物理占用按 4 KiB 对齐，碎写可能产生比逻辑写入更多的分配；统计用
   `GetCompressedFileSizeW`，headroom 检查按逻辑增量是保守的（簇粒度下物理增量 ≤ 逻辑增量上界
   仅在整块写入对齐时严格；由于块大小 2176 B 非 4 KiB 对齐，跨块 flush 可能触及更多簇——建议
   `additional` 预算按 4 KiB 向上取整或留 1 个簇/块的余量；最坏 2 倍以内，2 GiB headroom 足够
   吸收，但统计应以物理 allocation 为准）。
3. **映射写入导致的隐式缺页/异常**：host 预检只覆盖 host memcpy；任何 GPU/kernel 直接写映射地址
   的新路径都会绕过检查，后续新增写路径必须走同一 `check_ssd_growth`。
4. **崩溃残留**：sparse 文件 DELETE_ON_CLOSE 进程死亡后留下；逻辑长度 42.5 GiB，但物理只有已写
   簇。GC 统计/回收用 allocation（`allocation_known` 字段）；`stale_files` 统计按 allocation
   记账，避免误以为需要 42.5 GiB。
5. **并发进程**：卷 free 在预检后被其他进程消耗，写入仍可能失败（映射写）；预检只能降低概率，
   不能替代 NTFS 的写错误处理。host 侧捕获 `SEH`/写失败不在本轮范围，记录为残余风险。
6. **`NINFER_QSA_HOST_TIER_FILE=0` / 小幅 context（<512 MiB backing）**：不用文件，不涉及 sparse。
7. **长路径/特殊盘**：见 §2.2；外置盘/网络盘上 `GetDiskFreeSpaceExW` 可能不准确或失败 → 默认
   `free_unknown` 拒绝（可显式 `allow_unmeasured_free=true` 恢复旧的 warning 放行）。

## 7. 启动 GC 规则

### 7.1 输入

宿主逐根目录枚举文件（只枚举文件，不枚举目录），交给纯函数：

```cpp
SsdGcRootInput { kind: unified | legacy_qsa_dir | legacy_spill_dir, root, files[] };
SsdGcFileEntry { relative_path, size_bytes, allocation_known, allocation_bytes };
SsdGcInput { current_pid, roots[] };
plan_ssd_gc(input, pid_alive_fn, ctx) -> SsdGcPlan { decisions[], stale_files, stale_bytes,
    live_files, live_bytes, unrelated_files, unrelated_bytes, owner_unknown_files,
    owner_unknown_bytes, fixed_name_files, stale_run_pids[] };
```

`SsdPidAliveFn(ctx, pid)`：返回 **true 当进程存在或无法判断**（access denied、瞬时错误、内核
PID 等）；**只有 OS 明确说 PID 不存在时才返回 false**。空回调 = 全部视为 alive（缺事实时绝不
删除）；`current_pid` 恒为 alive。这与现有 `sweep_stale_backing_files` 的
`OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)` + `GetLastError()==ERROR_INVALID_PARAMETER`
判定（`kv_stream_host_tier.cpp:120-131`）一致，wiring 直接复用该逻辑。

### 7.2 分类与动作

`allocation_known ? allocation_bytes : size_bytes` 作为 reclaimable 记账（sparse 用物理分配）。

| 路径形状 | 允许的根 | 动作 |
|---|---|---|
| `ninfer-run-<pid>/qsa/ninfer_qsa_tier_<pid>_<n>.bin`（pid 与目录一致） | 任意根 | PID live → `keep_live`；dead → `delete_stale`；不一致 → `keep_unrelated` |
| `ninfer-run-<pid>/legacy-spill/ninfer-kv-spill-<pid>-<stamp>-<seq>.bin` 或 `-<stamp>-<seq>.bin` 或 `ninfer-kv-spill.bin` | 任意根 | PID 继承 run 目录（3 字段名若带 pid 必须与目录一致，否则 unrelated）；live → `keep_live`；dead → `delete_stale`（私有 run 目录里的固定名也属本工具） |
| 平铺 `ninfer_qsa_tier_<pid>_<n>.bin` | `unified`、`legacy_qsa_dir` | live → `keep_live`；dead → `delete_stale`；`legacy_spill_dir` 中视为 unrelated |
| 平铺 `ninfer-kv-spill-<pid>-<stamp>-<seq>.bin` | `unified`、`legacy_spill_dir` | live → `keep_live`；dead → `delete_stale`；`legacy_qsa_dir` 中视为 unrelated |
| 平铺 `ninfer-kv-spill-<stamp>-<seq>.bin`（旧 2 字段，无 PID） | `unified`、`legacy_spill_dir` | `quarantine_owner_unknown`（仅建议隔离，**不删除**，不计入 stale_bytes/reclaimable） |
| 平铺 `ninfer-kv-spill.bin` | `unified`、`legacy_spill_dir` | `keep_fixed_name`（harness 可能正在用；永不自动删） |
| 其它一切（`notes.txt`、`README`、`ninfer-run-xxx/...`、名字不匹配、嵌套目录、XML/配置文件、`ninfer_qsa_tier_abc.bin` 等） | 任意 | `keep_unrelated` |

- `delete_stale` 与 `quarantine_owner_unknown` 的 decision 都带
  `quarantine_relative_path = "ninfer-quarantine/<relative_path>"`，供"隔离优先"模式使用。
- `stale_run_pids` 收集被标记删除文件的 dead run 目录 PID；wiring 在删除文件后仅当目录为空时
  `remove` 这些 run 目录（不要递归删除非空目录）。
- **显式目录不误删**：分类只按严格名字/形状；任何名字不符合上表的文件都不在删除集合。显式
  `NINFER_QSA_HOST_TIER_DIR` 下只会删 `ninfer_qsa_tier_<deadpid>_*.bin` 与 dead run 目录内的
  自有文件；显式 `NINFER_KV_SPILL_DIR` 下只会删 dead-PID 的 pid-tagged spill 与 dead run 目录
  文件；固定名与旧 2 字段名永不自动删。

### 7.3 执行顺序（wiring）

1. 在 `create_program` 之前（`model_instance.cpp:8312` 之前、第一次尝试即可；recovery 复用
   同一结果）或在 `QsaStreamRuntime` 首次创建 backing 文件前（`static std::once_flag`）执行一次：
   - 收集 roots：`NINFER_TIER_SSD_DIR`（若有）或 temp（`unified`）；`NINFER_QSA_HOST_TIER_DIR`
     （若有，`legacy_qsa_dir`）；`NINFER_KV_SPILL_DIR`（若有，`legacy_spill_dir`）；去重（同一
     目录被多个 env 指向时按更保守的 `unified`/`legacy_qsa_dir` 规则合并，避免 legacy spill 规则
     把 qsa 文件当无关或反之——建议同目录时以 `unified` 处理并保留平铺规则）。
   - 枚举每个 root 的一层/两层文件；对 `ninfer-run-<pid>` 目录解析 PID；用
     `GetCompressedFileSizeW` 取物理分配（失败则 `allocation_known=false`，用逻辑大小）。
   - `plan_ssd_gc` → 对 `delete_stale` 逐个 `std::filesystem::remove(ec)`（失败仅告警，不抛）；
     对 `quarantine_owner_unknown` 默认只打日志提示；若实现隔离开关（如
     `NINFER_SSD_GC_QUARANTINE=1`，新 opt-in env），则创建
     `<root>/ninfer-quarantine/...` 父目录并 `rename`（跨卷/已存在时退化为提示）。
   - 可选删除空的 `stale_run_pids` run 目录。
   - 记录 `[ssd-gc] root=... kind=... scanned=... live=... stale=... deleted=... reclaimed_mib=...
     owner_unknown=... unrelated=... fixed=...`；填充 `SsdTierStats.stale_files/stale_bytes/gc_*`。
2. GC 必须在配额规划与新建文件**之前**：残留文件占用的空间先释放，plan 看到的 free 才是可用
   的；QSA 旧的 `sweep_stale_backing_files`（`kv_stream_host_tier.cpp:107-150`）由统一 GC 取代
   （它只 warning、不删除，且只扫 QSA 目录）。
3. 正常退出：`delete_on_close`（QSA）与 `KVSpillFile` 析构已删文件；可顺带尝试删除空的
   `ninfer-run-<pid>` 目录（含 `qsa`/`legacy-spill` 空子目录）。

### 7.4 隔离（quarantine）建议

默认自动 GC 删除的是"严格自有 + PID 明确死亡"的文件；不确定归属的旧 2 字段 spill 文件和
`delete_stale` 都提供 `quarantine_relative_path`。操作建议：

- 保守模式（推荐首次上线）：所有 stale 候选都不删除，仅按 `quarantine_relative_path` 移入
  `ninfer-quarantine/<日期>/...`，保留一个 run 周期后人工/下次 GC 清理。
- 默认模式：`delete_stale` 直接删除；`quarantine_owner_unknown` 只日志提示路径。
- PID 复用：若旧文件 PID 被无关进程复用，会被判 live 保留（安全方向）；需要更精确可用文件
  mtime 与进程启动时间比较，本轮未纳入（纯策略只处理 PID）。

## 8. 统计 schema：`/control/state.tiers.ssd`

`SsdTierStats`（bytes 字段以字节存储，JSON 输出用 `_mib = bytes / 1048576.0` 的 number）映射：

| JSON 字段（`tiers.ssd.` 下） | 来源 | 说明 |
|---|---|---|
| `dir` | `SsdTierStats.dir` | 主（QSA）目录；不默认 run 时为根目录 |
| `dir_source` | `dir_source` | `legacy_qsa_env`/`legacy_spill_env`/`unified_env`/`temp` |
| `free_known` | `free_known` | 最近一次卷余量采样是否成功 |
| `free_mib` | `free_bytes` | 主卷（QSA 所在卷）最近 free；未知时省略或 null（建议 `free_known=false` 时给 `free_mib=0` 且带 flag） |
| `headroom_mib` | `headroom_bytes` | 恒 2048（除非显式覆盖） |
| `usable_mib` | `usable_bytes` | `max(0, free − headroom)` |
| `qsa_capacity_mib` | `qsa.logical_capacity_bytes` | QSA 获批最坏逻辑容量（设计 §6.1 原名） |
| `qsa_committed_mib` | `qsa.logical_capacity_bytes`（或 plan grant） | 与 capacity 同值；保留字段表示"已承诺" |
| `qsa_allocated_mib` | `qsa.allocated_bytes` | 物理分配（sparse 实际簇 / 固定=容量） |
| `qsa_written_mib` | `qsa.written_bytes` | 实际写回字节累计（首次写回/checkpoint 写） |
| `qsa_sparse` | `qsa.sparse` | sparse 是否生效 |
| `qsa_growth` | `qsa.growth_mode` | `sparse`/`fixed`/`lazy_fixed` |
| `qsa_dir` / `qsa_path` | `qsa.dir` / `qsa.path` | 目录 / 当前文件路径（空串表示未创建） |
| `qsa_refusal` | `qsa.refusal` | 最近 refusal/fallback reason（`none` 为健康） |
| `spill_capacity_mib` | `spill.logical_capacity_bytes` | legacy spill 逻辑容量（auto 可能被 reduced） |
| `spill_committed_mib` | 同 `spill.logical_capacity_bytes` | 已承诺容量 |
| `spill_allocated_mib` | `spill.allocated_bytes` | 物理分配（固定=容量，未创建=0） |
| `spill_written_mib` | `spill.written_bytes` | `KVSpillFile::spilled_bytes` |
| `spill_path` / `spill_enabled` / `spill_file_created` / `spill_automatic` / `spill_failed` | `Program::kv_spill_status()`（`checkpoint_export.cpp:325`）与 `SsdStoreStats` | 语义保持 legacy 文档 §4 |
| `spill_refusal` | `spill.refusal` | 最近 refusal（auto 不可用/容量不足等） |
| `stale_files` / `stale_bytes` | GC 发现的 `delete_stale` 数量/物理字节 | 启动 GC 结果（删除前计数） |
| `owner_unknown_files` / `owner_unknown_bytes` | GC 的 `quarantine_owner_unknown` | 仅建议隔离的文件 |
| `gc_live_files` | GC 的 `keep_live` | 存活/保留的自有文件 |
| `counters.qsa_backing_reads` / `qsa_backing_writes` | `SsdCounters` | backing 读/写回块数（新增计数） |
| `counters.qsa_backing_bytes_read` / `qsa_backing_bytes_written` | 同上 | 字节 |
| `counters.qsa_backing_grow_refusals` | 同上 | 写前检查拒绝次数 |
| `counters.spill_need` / `spill_freed` | 同上 | `[spill] need=... freed=...` 累计 |
| `counters.spill_writes` / `spill_grow_refusals` / `kv_restored` | 同上 | slot 写次数 / 增长拒绝 / 恢复字节（`restored_bytes`） |
| `counters.gc_removed_files` / `gc_removed_bytes` / `gc_quarantined_files` / `gc_quarantined_bytes` | 同上 | GC 实际动作 |

建议的完整 JSON 形状（`GET /control/state` 顶层加 `"tiers"`；task-31 负责 `/control/state.tiers`
整体与 typed JSONL，字段名以本表为准）：

```json
{
  "tiers": {
    "ssd": {
      "dir": "R:\\tier\\ninfer-run-1234\\qsa",
      "dir_source": "unified_env",
      "free_known": true,
      "free_mib": 123456.0,
      "headroom_mib": 2048.0,
      "usable_mib": 121408.0,
      "qsa_capacity_mib": 43520.0,
      "qsa_committed_mib": 43520.0,
      "qsa_allocated_mib": 512.0,
      "qsa_written_mib": 480.0,
      "qsa_sparse": true,
      "qsa_growth": "sparse",
      "qsa_dir": "R:\\tier\\ninfer-run-1234\\qsa",
      "qsa_path": "R:\\tier\\ninfer-run-1234\\qsa\\ninfer_qsa_tier_1234_0.bin",
      "qsa_refusal": "none",
      "spill_capacity_mib": 0.0,
      "spill_committed_mib": 0.0,
      "spill_allocated_mib": 0.0,
      "spill_written_mib": 0.0,
      "spill_path": "",
      "spill_refusal": "free_low",
      "stale_files": 0,
      "stale_bytes": 0,
      "owner_unknown_files": 0,
      "owner_unknown_bytes": 0,
      "gc_live_files": 3,
      "counters": {
        "qsa_backing_reads": 0,
        "qsa_backing_writes": 0,
        "qsa_backing_bytes_read": 0,
        "qsa_backing_bytes_written": 0,
        "qsa_backing_grow_refusals": 0,
        "spill_need": 0,
        "spill_freed": 0,
        "spill_writes": 0,
        "spill_grow_refusals": 0,
        "kv_restored": 0,
        "gc_removed_files": 0,
        "gc_removed_bytes": 0,
        "gc_quarantined_files": 0,
        "gc_quarantined_bytes": 0
      }
    }
  }
}
```

注意：设计 §6.1 的顶层字段（`dir`、`free_mib`、`headroom_mib`、`qsa_capacity_mib`、
`qsa_allocated_mib`、`qsa_written_mib`、`spill_capacity_mib`、`spill_allocated_mib`、
`spill_written_mib`、`stale_files`、`counters`）全部保留；新增字段是附加的。`dir/free_mib` 以
QSA 主卷为准，若 spill 在另一卷，其 `spill_*` 字段与 `spill.path` 单独看（也可在 `spill` 子对象
加 `free_mib`，见 `SsdStoreStats.free_bytes`）。

### 8.1 日志字段（key=value，统一前缀）

- 启动规划（`model_instance.cpp` `[plan] ssd` 位置，`attach_expert_cache` 早镜像或
  `create_program` 之前）：

  ```text
  [tier-plan] ssd dir=<qsa_dir> dir_source=<source> free_known=1 free_mib=... headroom_mib=2048
    usable_mib=... qsa_req_mib=... qsa_grant_mib=... qsa_reason=none
    spill_req_mib=... spill_grant_mib=... spill_reason=free_low committed_mib=... remaining_mib=...
  ```

- QSA backing 创建（`[qsa-tier]` 现有行扩展）：

  ```text
  [qsa-tier] backing=file path=... bytes=... sparse=1 allocated_mib=0.0 free_before=...
    headroom_mib=2048 grow=sparse
  ```

- 写前拒绝（新）：

  ```text
  [qsa-tier] backing grow refused store=qsa reason=free_low need_mib=... free_mib=...
    headroom_mib=2048 shortfall_mib=...
  [spill] grow refused store=legacy_kv_spill reason=free_low need_mib=... free_mib=...
    shortfall_mib=...
  ```

- GC（新）：

  ```text
  [ssd-gc] root=... kind=unified scanned=... live=... stale=... deleted=... reclaimed_mib=...
    owner_unknown=... unrelated=... fixed=... quarantine_suggested=...
  [ssd-gc] quarantine suggestion path=... -> ...
  ```

- legacy spill（扩展现有行）：`[spill] auto capacity=... extent=... file=... free=... headroom_mib=2048
  dir_source=... (lazy: created on first spill)`；`[spill] auto spill unavailable: ... reason=...`。

保持现有 pretty 日志字段不变，只追加；`[tier-plan]` 与 `/control/state.tiers.ssd` 同源
（`SsdTierStats` + plan）。

## 9. 给 lead 的精确接线点（不修改现有文件，由 lead 合并）

> 说明：行号基于当前工作树（HEAD fc65705a1 + 并发改动）；并发任务可能移动行号，以函数名/符号
> 为准。写范围协调：task-28 正在改 `qsa/**` 与 `qsa_layer.cpp`；task-31 正在改 `src/serve/**`；
> task-33 正在改 `model_instance.cpp`/`host_arena_budget.h`。以下接线建议由 lead 在它们之后合并。

### 9.1 `src/ops/softmax_attention/qsa/kv_stream_host_tier.cpp`（与 `.h`）

1. `#include "runtime/engine/ssd_tier_policy.h"`（如果 include root 为 `src/`；确认 ninja target
   的头文件路径；纯 header 无新依赖）。
2. 目录：用 `resolve_ssd_store_dir` 取代 `choose_backing_dir()`（`:66-92`）：
   - 构造 `SsdDirRequest{store=qsa_backing, pid=GetCurrentProcessId(), temp_dir=<GetTempPathW 的
     UTF-8>, qsa_file_serial=n}`；`lookup=&ssd_process_env`（或复用现有 env 读取）。
   - `!ok` → 抛错（带 `detail`；unsafe_path 等）。
   - 对 unified/temp：`std::filesystem::create_directories(directory, ec)`，失败带路径抛出；对显式
     legacy 目录保留"必须已存在"检查（现有 `GetFileAttributesW` 逻辑，可删或保留）。
   - 文件名/路径直接用 `dir.file_name`/`dir.file_path`，替换硬编码的 `L"ninfer_qsa_tier_" + pid + ...`
     （`:208-212`）与 `dir.wide + name`；保留 `FILE_FLAG_DELETE_ON_CLOSE` 与现有错误文案要点。
   - `BackingDir`/`widen_utf8` 可保留用于 Win32 宽字符转换（由 UTF-8 路径转 wide 后 CreateFileW）。
3. 启动 GC：删掉 `sweep_stale_backing_files` 调用（`:190-192`）改为 §7.3 的统一 GC（建议放
   `model_instance` `create_program` 之前；若暂不放那里，则在 `QsaStreamRuntime` ctor 首个文件
   创建前 `std::call_once` 执行，扫描 unified+legacy roots）。
4. sparse：在 `CreateFileW`（`:213`）之后、`SetFilePointerEx`/`SetEndOfFile`（`:220-228`）之前
   按 §6.3 插入 `FSCTL_SET_SPARSE`；`choose_qsa_backing_growth_policy(...)` 决定模式；
   `sparse` 失败回退 fixed 并记录日志。需要新增构造参数/内部配置把"已按总逻辑容量准入"传入
   （§6.4）：建议给 `KvStreamHostTier` 增加可选构造入参
   `struct KvStreamHostTierSsdPlan { std::string directory; bool sparse; bool admission_checked;
   std::uint64_t logical_capacity_bytes; }`（或在构造函数签名尾部加默认参数，保持旧调用兼容），
   由 `QsaStreamRuntime` 统一计算后传入；保持无参旧路径行为不变以便单测。
5. 写前检查：在 `release_slot`（`:443-447`）、`flush_block`（`:552-556`）、`flush_all`（`:560`）、
   `resize_window` flush（`:634` 附近）、`write_backing_block`（`:667-669`）的 `memcpy` 前调用
   `check_ssd_growth`，失败时按 §6.5 拒绝并记录；新增成员/计数器：
   `logical_capacity_`、`allocated_bytes_`、`sparse_`、`grow_refusals_`、
   `backing_reads_/writes_/bytes_*`，以及 `flush_all`/`drop_window_mappings`/`resize_window` 的
   失败传播（至少把 `drop_window_mappings` 改为返回 bool/抛错，或加 pre-check）。
6. 统计访问器：为 `KvStreamHostTier` 增加 `SsdStoreStats ssd_stats() const`（或字段访问器），
   由 `QsaStreamRuntime` 聚合；`QsaStreamRuntime` 已有 `qsa_stream_capacity()`（`qsa_stream_runtime.cpp:534`）
   与 `[qsa-stream] host_tier` 日志（`:550` 起）可加 `sparse=`/`allocated_mib=` 字段。

### 9.2 `src/models/common/text_arch/state/qsa_stream_runtime.cpp`（总逻辑准入）

1. 在 `QsaStreamRuntime` ctor（`QsaStreamLayerRuntime` 构造循环之前，当前 `:302` 起、host tier
   构造在 `:128` 的 `QsaStreamLayerRuntime` ctor 内）：
   - 计算 `indexed_layers`、`n_blocks_`、`block_bytes_` 与 `per_layer`、`total_logical`；判断是否
     文件后备（`per_layer >= 512 MiB` 且 `NINFER_QSA_HOST_TIER_FILE != 0`）。
   - 调 `resolve_ssd_store_dir` + 一次 `GetDiskFreeSpaceExW` + `plan_ssd_volume_quota`（含同卷
     spill 请求，若可拿到；否则至少 QSA `required` 请求，并让 spill 通过 §9.3 的 ledger 看到已
     承诺容量）。`granted != total_logical` → 抛启动错误（含 reason：`free_low`/`free_unknown`、
     目录、需要/可用 MiB、headroom 2048）。
   - 把目录/sparse 决策/`admission_checked=true` 传进 `QsaStreamLayerRuntime` →
     `KvStreamHostTier`（新增参数），各层不再自行查询 free/自行检查总容量。
2. `drop_host_tier_window_mappings`（`:690-696`）当前忽略 `drop_window_mappings()` 结果；若
   flush 可能因 SSD 余量不足失败，改为传播错误/记录并阻止 recapture（不要让 dirty 数据丢失）。
3. 日志：`[qsa-stream] host_tier ...` 行加 `ssd_dir=<qsa dir> sparse=<0|1> qsa_logical_mib=...
   free_mib=...`。

### 9.3 `src/models/common/text_arch/program/program_impl.cpp`（legacy spill，`:334-409`、`:539-619`）

1. 目录/文件名（`:544-562`）：用 `resolve_ssd_store_dir(SsdDirRequest{store=legacy_kv_spill,
   pid=GetCurrentProcessId(), temp_dir=temp_directory_path(), legacy_explicit_capacity=!auto_spill,
   spill_stamp=stamp, spill_sequence=seq}, ...)` 取代手写 `root` 与文件名拼接：
   - `!ok`：显式模式抛错（带 detail）；auto 模式打印 `[spill] auto spill unavailable: <detail>`
     并禁用（保持现有自动降级契约，`:612-618`）。
   - 显式 legacy 目录仍直接放 `ninfer-kv-spill.bin`；auto 用新 3 字段名（`SsdStoreDir.file_name`）；
     unified/temp 下自动进入 `ninfer-run-<pid>/legacy-spill/`（目录由 `KVSpillFile` 创建或 wiring
     `create_directories`）。
2. 配额（`:351-408` 计算容量后）：查询 `root` 卷 free（若所选为 unified/temp，查 `root` 或最近
   存在祖先，保持现有 best-effort 探测思路）；`plan_ssd_volume_quota`：
   - `NINFER_KV_SPILL_MB>0`：`explicit_capacity`，`requested=spill_capacity_bytes`（已 ≥ 1 extent）；
     若 `!enabled`（`explicit_capacity_refused`/`free_low`/`free_unknown`）→ 抛现有风格错误
     （"KV spill file needs X MiB free (...)"，消息可追加 `reason=`），保持显式启动失败语义。
   - 未设 env：`automatic`，`requested=spill_capacity_bytes`，`minimum_grant_bytes=spill_extent_bytes`；
     `granted_bytes` 作为 `enable_auto_spill(path, granted, extent)` 的容量（若 `reduced` 记日志
     `reason=automatic_reduced`；若 `!enabled` 打印 `[spill] auto spill unavailable: reason=...` 并
     不挂载）。
   - **关键**：与 QSA 同卷时 plan 必须看到 QSA 已承诺的逻辑容量，否则总和可能超过卷余量。建议
     引入小的进程/引擎级 `SsdTierLedger`（新文件如 `src/runtime/engine/ssd_tier_ledger.h`，或
     用 `ssd_tier_policy.h` 的配额函数 + 一个按 `volume_key` 记录 `committed_bytes`/最近 free 的
     互斥表）：QsaStreamRuntime 在总规划通过后 `commit(volume_key, qsa_grant)`；ProgramImpl spill
     用 `available = free − headroom − committed` 构造单卷 facts（等价于把已承诺量作为已占用）
     调 `plan_ssd_volume_quota` 后再 `commit(spill_grant)`。`model_instance` 的早镜像可选地只读
     该 ledger 或独立重算用于 `[tier-plan] ssd`。
3. 打开文件时仍保留 `KVSpillFile` 的 `free ≥ capacity + 2 GiB` 检查作为最后防线（固定长度）；
   auto 缩减后的容量若不足 2 GiB headroom 则在首次 spill 时按现有契约禁用并提示。
4. `[spill]` 日志追加 `dir_source=`、`headroom_mib=2048`、`grant=`/`reason=` 字段；保留现有文案
   前缀（`.temp/kv-regress` 脚本 grep `[spill] auto capacity=...`/`[spill] opened`）。

### 9.4 `src/core/kv_spill_file.{h,cpp}` 与 `src/models/common/text_arch/program/storage/checkpoint_export.cpp`

- 本轮不要求改 `KVSpillFile`；若 lead 要补 stats：`kv_spill_status()`（`checkpoint_export.cpp:325`）
  已有 `capacity_bytes/extent_bytes/file_created/failed/spilled_bytes/restored_bytes/file_size_bytes/
  path`，增加 `allocated_bytes`（`GetCompressedFileSizeW`，非 Windows 用 `file_size`）与
  `sparse`/`grow_refusals` 即可直接填 `SsdStoreStats.spill`；`file_size_bytes` 保持逻辑长度。
- 若后续做 legacy `lazy_sparse`（§6.6）：在 `KVSpillFile` 构造里 `FSCTL_SET_SPARSE` + `resize_file`
  不变；`try_write` 开头 `check_ssd_growth`（`additional=bytes.size()`，`required=false`），拒绝时
  返回 `nullopt`（不抛），保持 `spill()` 回滚契约。

### 9.5 `src/runtime/engine/model_instance.cpp`

1. 启动 GC：在 `create_program` 第一次调用前（当前 `:8312` 之前，`:8319`）执行一次 §7.3 的 GC
   （coordinate task-33 对 `model_instance.cpp` 的改动）；结果存入 instance/engine，供 stats 使用。
2. `[plan] ssd` 早镜像（`:1699-1730`）扩展：在保留现有 `KvSpillView` 行为/字段不变的前提下，用
   `resolve_ssd_store_dir` 算出 QSA/spill 目录与 source，查询 free，按 §8.1 打 `[tier-plan] ssd`
   行（QSA 请求量从模型几何/plan 可得则填，否则显示 `req=auto`；spill 用现有公式近似），并标出
   `free_low`/`free_unknown`/`explicit_capacity_refused`。注意此镜像只是**近似**，真实容量/路径/
   refusal 以 `Program::kv_spill_status()` 与 QSA tier 的实际 stats 为准（legacy 文档 §4 的结论）。
3. 把 `SsdTierStats` 暴露给 Engine：`Engine::ssd_tier_stats()`（Program 的 `kv_spill_status()` +
   `QsaStreamRuntime`/`QsaStreamHostTier` stats + GC 结果 + ledger 记录）。`Engine` 头文件
   `engine_core.h` 较大，建议由 lead 决定加一个轻量 struct 或复用现有 `qsa_stream_capacity()`。

### 9.6 `src/serve/`（task-31 协调，schema 以 §8 为准）

- `src/serve/control.h` 的 `RuntimeControlObservation` 加 `tiers.ssd` 所需字段（或直接放
  `SsdTierStats` 的 JSON 化结果），`control.cpp` `/control/state` handler（`:458-495`）在
  `out["runtime"]`/`out["tiers"]` 输出。与 task-31 的 `/control/state.tiers` 统一，避免两套字段；
  本任务只定义 schema，不改 `src/serve/**`。

### 9.7 测试注册（lead 写共享 CMake）

在 `tests/cmake/RuntimeTests.cmake` 末尾（`:102-105` 的 repeatable 测试之后）追加：

```cmake
# task-34: pure SSD third-tier policy (runtime/engine/ssd_tier_policy.h): directory priority and
# run subdirectories, volume quota with the shared 2 GiB headroom, pre-growth checks, sparse
# growth policy, startup GC classification and the /control/state.tiers.ssd stats schema.
# Header only (no Device, no volume, no env write), so every rule is pinned on host.
ninfer_add_test(ninfer_ssd_tier_policy_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_ssd_tier_policy.cpp")
```

无需额外 link 库（header-only，只用标准库）。

## 10. 与统一预算求解器（task-33）的接口约定

`tier_budget.h`（task-33，wddm-pin）在 SSD 步骤中可直接使用本头文件：

- 输入：每卷 `free_known/free_bytes/headroom_bytes`；QSA 请求（文件后备时 `required`，
  `requested=layers*n_blocks*block_bytes`）；legacy spill 请求（`NINFER_KV_SPILL_MB>0` →
  `explicit_capacity`，否则 `automatic`，`minimum_grant_bytes=extent`）。
- 调用 `plan_ssd_tier_quota`；把 `granted_bytes`/`reason`/`shortfall_bytes` 写入 `TierBudgetPlan`
  的 SSD 部分与 `[tier-plan]` 日志；`SsdTierStats` 对应 `/control/state.tiers.ssd`。
- 运行期 QSA flush / spill 增长用 `check_ssd_growth`（同一 headroom 常量）；不要把 SSD 逻辑容量
  计入 RAM 预算/`later_host_bytes`（OS page cache 是可回收 RAM 层，不固定预算，设计 §3.2/§5）。

## 11. 未覆盖项与后续

1. 现有文件未接线：本任务按约束只交付纯策略 + 测试 + 文档；sparse 默认开启必须与 §6.4 的总逻辑
   准入同时落地（否则保持 `NINFER_QSA_HOST_TIER_SPARSE=0`/不启用 sparse 分支）。
2. 统一 `SsdTierLedger`（跨 store 跨卷已承诺量）尚未实现；在 lead 接线前，QSA 与 legacy spill
   若各自独立 `GetDiskFreeSpaceExW` 规划，sparse 下会出现总和超卖（§9.3 关键风险）。
3. legacy spill 的 sparse 化（§6.6）与 `KVSpillFile` 的 `allocated_bytes`/`grow_refusals` 统计未做。
4. 隔离目录的自动迁移开关（`NINFER_SSD_GC_QUARANTINE`）、目录 mtime/进程启动时间防 PID 复用、
   `\\?\` 长路径支持均未实现（记录为后续）。
5. 端到端验收（lead/GPU 阶段）：4K 请求下 QSA backing 启动后 `GetCompressedFileSizeW` 仅少量
   簇（不再 42.5 GiB）；262K/C8 满写仍保留 ≥2 GiB；`NINFER_TIER_SSD_DIR` 运行后崩溃/Kill 再启动
   触发 GC 清理 `ninfer-run-<deadpid>`；显式 `NINFER_QSA_HOST_TIER_DIR` 目录内放无关文件不被删；
   legacy spill 自动容量与固定名 harness（`.temp/kv-regress/b2_spillfile.ps1`）行为不变；默认
   无 env 时 `%TEMP%` 出现 `ninfer-run-<pid>/{qsa,legacy-spill}` 且正常退出后清理。
6. 性能：sparse 写回按首次块计数与 `GetCompressedFileSizeW` 采样频率（建议每 flush 批次或每 1 s
   采样一次，不要每块调用）由 lead 在接线中衡量；预检 `GetDiskFreeSpaceExW` 同理按批次/缓存。

## 12. 决策清单（TL;DR）

1. 目录：每 store 旧专用 env > `NINFER_TIER_SSD_DIR` > temp；旧 env 保持平铺旧文件名；统一/temp
   用 `ninfer-run-<pid>/{qsa,legacy-spill}`；非法显式路径拒绝而不回退；auto spill 名加 PID 字段
   （旧 2 字段仍解析但不可归属）。
2. 配额：每卷 `sum(获批逻辑容量) ≤ free − 2 GiB`；显式容量与必需 store 只全给或拒绝，auto 可缩减
   （最小 1 extent）；优先级 explicit > required(QSA) > automatic(spill)；未知余量默认拒绝（兼容
   开关可 warning 放行）；多卷独立。
3. GC：严格名称/形状 + PID（目录或文件名）；live 保留、dead 的自有文件删除；旧 2 字段 spill 与
   dead 文件提供隔离路径建议但不强删；固定名 `ninfer-kv-spill.bin` 与一切无关文件永不删；GC 在
   规划/建文件前执行。
4. sparse：QSA 默认 sparse + 固定逻辑长度映射；创建前按总逻辑容量准入；写回前 `check_ssd_growth`
   拒绝则保留 pinned 数据安全失败；不支持时回退固定 SetLength（仍需总准入）；chunk 文件否决。
5. 统计：`SsdTierStats`/`SsdCounters` 为 `/control/state.tiers.ssd` 与 `[tier-plan] ssd` 的单一
   来源；保留设计 §6.1 全部字段名。

## 13. task-37 接线补记（2026-12-31 收尾轮）

本文档 §5.2/§6 的"sparse 默认开启"只是 task-34 的策略建议；**task-37 的实际接线改为显式
opt-in：仅 `NINFER_QSA_HOST_TIER_SPARSE=1` 才启用 sparse，默认关闭保持旧行为**（policy 头的
`ssd_qsa_sparse_enabled` 同步收紧为仅 `"1"`）。运行期接线、legacy spill 统一配额/目录、启动 GC
执行器、`KVSpillFile` 可选 sparse、stats/日志以及给 lead 的 model_instance 启动 GC /
`[tier-plan] ssd` patch 见
`docs/maintainer/ssd-tier-wiring-2026-12-31.md`。
