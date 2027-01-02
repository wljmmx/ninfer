# Round 19（2027-01-02）：Qwen4 调度流程整体优化对 Flash-Next 的可移植性审计（只读）

> 范围：只读审计。未改 `src/`、未 commit、未启动 GPU/live/构建。
> 代码基线：`H:\TeleAgentWorks\perf-regress` git master `e32690a29`（round18 docs 提交；源码 HEAD 与
> round18 release `68577bc6b` 同源，另含 §27/§28 的 `68577bc6b` capture-slot 修复）。
> 被测对象/实测数字：round18 §29（release `68577bc6b`，Flash-Next v7 full，64GB RAM / RTX 4090 24GB，
> C1、max-context 8192、fp8 无投机；MTP k7 用 bf16 KV）。
> **行号基准**：除特别注明外均为 `git HEAD = e32690a29`。审计期间工作树出现其他队友的未提交改动
> （`src/runtime/engine/model_instance.cpp`、新 `src/runtime/engine/expert_budget_default.h`、
> `src/ops/linear/q8/*`、`tools/qwen4exp/convert_gguf_to_ninfer.py`；**非本审计所为**）。
> `model_instance.cpp` 行号因此在工作树中漂移（`lock_budget` 1318→1365、cooldown 4127→4177、5270→5314、
> `window_graph_host_leg` 9175→9359、graph allowance 9235→9425、family defaults +~96 行）；
> 核对时按代码片段/HEAD 行号检索。工作树新增的模型推导 expert budget 与 §7-P2 方向一致，见该节并发说明。
> 判定口径：
> **A** = 已通用生效于 Flash-Next（给代码/日志证据）；
> **B** = 被门控排除或仅 q4native/native（K-quant/q4/q5 等）专属（给门控条件）；
> **C** = 与 Flash-Next（GGML IQ3 专家 / BF16 KV / 73GiB PLE 工件）不兼容或实测负收益；
> **D** = 未生效但可移植（给预期收益、风险、改动点）。

---

## 0. 结论（先看这里）

1. **Flash-Next 不是另一个 family，而是 `Architecture::Qwen4Exp` 的 `qwen4exp-iq3` 变体**
   （`src/models/registry.h:26`、`src/models/qwen3_8_flash/family.h:7-16`、
   `src/core/controller_recipe.h:80-92`）。因此 `apply_family_decode_defaults` 里 Qwen4Exp+GGML 的静态放置、
   mapped host alias、整块 pin、legacy static seats、prefill fast set / skip host fill 等默认**已经生效**（§2）。
2. **但它完全吃不到 unified q4native recipe**：默认 gate 只对 `Q4Native` 打开
   （`src/core/controller_recipe.h:143-147`）；显式 `NINFER_CONTROLLER_RECIPE=1` 时 qwen4exp 三个变体也在
   `src/core/controller_recipe.h:556-573` 提前 return，只下发 3 个 admission/capture 相关开关。
   因此 `NINFER_HOST_LEG_GRAPH(_BATCH)`、`NINFER_MTP_RESIDENT_EXPERTS=2`、`NINFER_PREFILL_HOST_FULL/ALIAS`、
   `NINFER_SEAT_PRESERVE`、`NINFER_HL_PIN_INCREMENTAL`、`NINFER_CPU_SPLIT_FAST` 等**一个都没有**下发给 Flash-Next。
3. **无投机 65 tok/s 的主因不是 Round16 的 `refresh_split_placement`，而是 decode 根本没有整步图**。
   ProgramImpl 的 `use_cuda_graph` 只在 `host_leg_graph_env_enabled()` 或
   `HOST_STATIC_SEATS==nullptr && ...` 时放行（`src/models/common/text_arch/program/program_impl.cpp:216-228`）。
   Flash-Next 用 profile 启动后 `NINFER_HOST_STATIC_SEATS=1` 被置位（`model_instance.cpp:7273-7276`），
   `NINFER_HOST_LEG_GRAPH` 又未下发 → 整步图被关闭，decode 走 **eager 的 host-leg resident 形式**：
   PLE host 窗口 + 48 层 `ops::routed_swiglu`（GGML `launch_routed_swiglu`）的 host 提交全部逐 token 在 CPU 上做，
   实测 `host_exposed 9.64-9.67ms + device_wait 5.53-5.83ms ≈ 15.2ms/token`。
   `NINFER_WINDOW_GRAPH=1` 虽由 family default 设置（`model_instance.cpp:6936`），但 ProgramImpl 的 window-graph
   分支要求 `NINFER_HOST_STATIC_SEATS == nullptr`（`program_impl.cpp:224-228`），对 static-seat 场景是**死路**。
   单开 `NINFER_HOST_LEG_GRAPH=1`（fp8 static 场景）即可让 ProgramImpl 放行并捕获 host-leg body；
   这是第一优先移植项（§4、§7-P1）。
4. **prefill 1.34k 的主因是“宽 prefill chunk 命中几乎全部 512 experts，而 device pool 只容 25824/73728 个
   expert 条目”导致的每层大会量上传/寻址**，默认已是 upload-turn split path；family 已有的
   `ENSURE_SKIP_RESID + PREFILL_FAST_SET(_STATIC) + PREFILL_SKIP_HOST_FILL`（+25%）已经生效。
   q4native 的 host-leg prefill（`PREFILL_HOST_FULL + PREFILL_HOST_ALIAS + HOST_FREEZE + GGML_GROUPED_MMA16`）
   是 35B K-quant 专属；**Flash-Next 开 `NINFER_HOST_LEG_PREFILL` 实测 4K prefill 从 ~2.0k 掉到 ~0.39k**
   （`model_instance.cpp:6905-6911`），不能直接开。prefill 不是“漏了某个安全开关”，剩余空间在 IQ3 专用
   host-leg/grouped 内核或接受上传受限（§5）。
5. **MTP bf16 的 static seats 不足，首先是一次 host arena 锁预算被 29 GiB 截断的问题**：
   实测 bf16 k7 的 host pin ask 恰为 **29696 MiB = 29 GiB**，与映射 alias 的
   `lock_budget = 29 << 30` 完全相等（`model_instance.cpp:1318-1334`）；`NINFER_EXPERT_HOST_ARENA_MB` 未设时
   ask 被 cap 到 29 GiB。class 0 `15176 < 15850` 缺 674 席，完全可能由这 ~0.5-1 GiB 的 cap 解释。
   第一手段是把锁预算提高 1-2 GiB（`NINFER_HOST_ARENA_GIB=30/31`，或显式
   `NINFER_EXPERT_HOST_ARENA_MB=...`，仍受 host guard `free phys − 12 GiB` 约束）；
   然后才是 `NINFER_BUDGET_EXPERT_MB=14800` 避免 WDDM、state slots 让位等。代码级备选是“只给文本层静态 seat、
   MTP draft banks 走动态窗口”的部分静态分区，或把 `NINFER_MTP_RESIDENT_EXPERTS` 扩展到 GGML K-quant
   （v7 的 MTP 是旧 converter 重编码的 q4/q5/q6 组，loader 只支持 Q8_0，`src/models/common/text_arch/load.cpp:271-303`）。
   详见 §6。
   > 并发工作树已出现 `expert_budget_default.h` + `model_instance.cpp` 的模型推导预算实现（未提交），
   > 即 §7-P2 正在由另一任务落地；本文仍按 HEAD 记录缺口、预期收益与验收方法，避免重复实现。
6. **默认路径与 Qwen4 的真实差距**：缺 unified recipe 的 auto-safe EC tier（默认仍 19000 → 请求期 free 掉到
   395-670 MiB < WDDM low 850 → static seats disabled → 14 tok/s）；缺 profile 自动 seed / 静态 seat 几何
   （clean env 走 dynamic bootstrap，128 KiB slot 对齐使 host ask 29419 > allowance 26372 → FATAL）；
   缺 host-leg decode 图（65 tok/s）；缺 MTP 的 seat/锁预算处理（20.8 tok/s）；DFlash2 是工件缺 DF2P pack
   resource（`src/models/common/text_arch/execution/draft.cpp:355`，另一队友在重建）。

---

## 1. 生效路径总览

### 1.1 身份与变体

| 项 | Flash-Next v7 full | 证据 |
|---|---|---|
| family | `Architecture::Qwen4Exp` | `src/models/registry.h:26`；`src/models/qwen3_8_flash/family.h:7-16`（hidden 2560 / 48 层 / 512 experts / top-10 / PLE 2560 / HC rank 320） |
| variant | `qwen4exp-iq3`（artifact 名含 `qwen3_8_flash_next`，不含 native/e2/v5） | `src/core/controller_recipe.h:80-92` |
| `ggml_expert_banks` | **true**（不为 false：判定看 artifact 中任一 `ggml_q4_k/q5_k/q6_k` 张量，文本共享专家/注意力已含） | `model_instance.cpp:6440-6463` |
| profile 文件 | `R:\model\qwen3_8_flash_next_iq3xxs_full\expert-profile.bin`（294912 B = 144 banks × 512 experts × 4 B，只含文本层；MTP 3 banks 由运行时扩展复制） | `qwen4exp-native-artifact-full.md:28`；`model_instance.cpp:2133-2147` |

### 1.2 默认已经生效（A）

| 默认 | 证据 | 对 Flash-Next 的效果 |
|---|---|---|
| `NINFER_STATIC_PLACEMENT=1`、`NINFER_TIER_ALIAS=1` | `model_instance.cpp:6823-6826` | GGML/mapped-host 常驻配方；pivot 必需 |
| `NINFER_HOST_FULL_PIN=1`、`NINFER_QWEN4EXP_LEGACY_STATIC_SEATS=1` | `model_instance.cpp:6836-6838` | mapped alias；prefill/decode 全生命周期保留 seat 分区（`expert_stream.cpp:5354-5373`） |
| `NINFER_ENSURE_SKIP_RESID=1`、`NINFER_PREFILL_FAST_SET=1`、`NINFER_PREFILL_FAST_SET_STATIC=1`、`NINFER_PREFILL_SKIP_HOST_FILL=1` | `model_instance.cpp:6858-6864` | 已把 Flash-Next 4K prefill 从 2070/2120 提到 2630/2610（audit 247/249，docs `qwen4-a3b-release-notes.md:1451`） |
| `NINFER_UPLOAD_TURNS=8`、`NINFER_UPLOAD_STAGE=1` | `model_instance.cpp:6866-6867` | 8 级 upload ring |
| `NINFER_EXPERT_LAYER_WINDOW=1`（仅 DFlash2 draft>8 置 0） | `model_instance.cpp:6873-6875` | 层窗口 |
| `NINFER_UPLOAD_ARENA_LEASE=1` | `model_instance.cpp:6889` | pinned/DMA-ready slot 的 token-owned lease direct-DMA |
| `NINFER_MOE_ROW_BLOCK=64` | `model_instance.cpp:6890` | GGML routed row-block |
| `NINFER_WINDOW_GRAPH=1` | `model_instance.cpp:6936` | 设计意图是整步图；但被 ProgramImpl:224-228 挡掉（见 §4），**实际未生效** |
| `NINFER_HOST_FILL_THREADS=2`、`NINFER_HOST_FILL_DEPTH=8` | `model_instance.cpp:7027-7028` | 主机填充 |
| expert budget 19000、startup headroom 768 MiB | `model_instance.cpp:7029`、`7036-7046` | 24GB/64GB 上 19000 会 overcommit（§3.3、§7-P2） |
| heat policy 默认 ON、swap budget 8192、smooth cap 默认 bypass、cooldown 3s/60s 条件 | `src/core/expert_heat_policy.h:30-52`；`model_instance.cpp:4127-4133`、`5270` | round18 §29 实测 coverage 0.5651→0.9415→0.9688，static=1 → **heat/自适应对 Flash-Next 已生效** |
| hot-set 变体含 `qwen4exp-iq3`，adaptive 默认 ON | `model_instance.cpp:7067-7070`、`7089-7095`、`7271` | 动态 bootstrap 可学；但默认不 seed profile（§1.3） |

> 说明：`NINFER_FAMILY_DEFAULTS=0` 是整套 family default 的总开关（`model_instance.cpp:6686-6687`）。

### 1.3 默认没有生效（B/D）

| 缺失 | 门控证据 | 后果 |
|---|---|---|
| unified q4native recipe 全部调优（HOST_LEG_GRAPH、HOST_LEG_GRAPH_BATCH=c、PREFILL_HOST_FULL/ALIAS、SEAT_PRESERVE、MTP_RESIDENT_EXPERTS=2、CPU_SPLIT_FAST、HL_PIN_INCREMENTAL、TOKEN_FAST/Q5_C8/DEC_Q8_SHARED、PREFILL_HOST_FULL 等） | 默认只 `Q4Native`：`controller_recipe.h:143-147`；显式 gate=1 时 qwen4exp 在 `:556-573` 提前 return（仅 `CONTROLLER_ACTIVE_CONCURRENCY`、`PREFILL_KEEP_TAIL_CAPTURE`、auto-safe 时 `QSA_STREAM_SLOTS=32768`） | decode eager、host-bound（§4）；MTP 无 seat 兜底（§6） |
| profile 自动 seed 与静态 seat 几何 | 无 `NINFER_EXPERT_PROFILE` 时 qwen4exp-iq3 走 dynamic bootstrap（`model_instance.cpp:7116-7137` 的 `variant != "precision"` 分支），profile 为空 → `HOST_STATIC_SEATS` 不置位（`:7273-7276`） | host slot 用 128 KiB 对齐（`host_expert_residency.h:863-876`），ask 29419 > allowance 26372 → clean env FATAL；有 profile 才 32 KiB 几何 ask 26707 |
| `NINFER_HOST_STATIC_GEOMETRY=1` 的默认注入 | 只在 `PREFILL_HOST_FULL && controller_recipe_enabled() && controller_recipe_startup().applied` 时设置（`model_instance.cpp:7129-7137`）；qwen4exp 两条都不满足 | 动态 bootstrap 也用 128 KiB 几何，ask 高 2.7 GiB |
| host-leg decode graph | `NINFER_HOST_LEG_GRAPH` 仅 q4native recipe 下发（`controller_recipe.h:610`）；ProgramImpl 无它且 `HOST_STATIC_SEATS!=nullptr` 时关闭图（`program_impl.cpp:216-228`） | 65 tok/s，host 9.6 ms/token |
| MTP seat 处理 | `NINFER_MTP_RESIDENT_EXPERTS=2` 仅 q4native recipe（`controller_recipe.h:609`），且 loader 仅支持 Q8_0 routed banks（`load.cpp:271-303`） | bf16 MTP static seats disabled → 20.8-21.6 tok/s |
| auto-safe EC/state/QSA tier | `controller_recipe_auto_safe_tier` 只对 `Q4Native`（`controller_recipe.h:184-190`）；Flash-Next 无 | 19000 默认 → WDDM pressure → static disabled → 14 tok/s |
| host-leg prefill（**有意不生效**） | `ggml_expert_banks && family == Qwen4_35B` 才自动开（`model_instance.cpp:6912-6935`）；Flash-Next 仅显式 env 才进 | 实测 4K 2.0k→0.39k，**不要开**（§5） |

---

## 2. 逐项判定表

### 2.1 expert 静态驻留 / placement / heat policy

| 项目 | 判定 | 证据与说明 |
|---|---|---|
| static placement + mapped tier alias（pivot 永久分区） | **A** | `model_instance.cpp:6823-6826`；`expert_stream.cpp:4399-4480`、`4565-4761`；round18 §29 只记录了 `static=1`，**没有引用 `[pivot]` 行**；pivot 是否成功需复现时看 `[pivot] streams=... pool=... host=...` 或 `[pivot] ... refused/fallback`（见 §4.1 注） |
| host full pin + legacy static seats（prefill 期间也保 seat） | **A** | `model_instance.cpp:6836-6838`；`expert_stream.cpp:5354-5373` |
| host static seats + profile complement + MTP 行扩展 | **A**（有 bf16 容量问题） | `model_instance.cpp:2103-2237`；`host_expert_residency.h:2906-2967`；MTP 行扩展 `model_instance.cpp:2133-2147`；bf16 下 class0 不足见 §6 |
| heat policy（热集自适应/swaps=8192） | **A** | `expert_heat_policy.h:30-52`；`model_instance.cpp:7067-7095`；round18 §29 coverage 0.5651→0.9688（static=1） |
| runtime 动态→static seat 升级 / replan / disable | **A**（generic） | `host_expert_residency.h:3547-3641`（enable_from_scores）、`:3655-3691`（disable）、`:3693-3702`（replan）；engine `apply_adaptive_hot_set_from_counts` 等 |
| cooldown 3s vs 60s 条件 | **A**（generic） | `model_instance.cpp:4127-4133`、`5270`：`program->has_captured_decode_graphs() ? 60000 : 3000`。当前 Flash-Next 无解码图 → 3s；**若启用 P1 host-leg graph，会切换成 60s**，短请求窗口内不再做 decode 热集适配（round18 §14/§15 的 3000ms 早适配收益将消失）。需显式 `NINFER_EXPERT_PROFILE_ADAPTIVE_COOLDOWN_MS=3000` 或调整策略（§7-P1） |
| `refresh_split_placement` per-run/global generation fast path（Round16，0.74→0.08ms） | **B（未到达）** | 只在 `graph_doorbell_on && executable` 时调用（`decode.cpp:1564-1569`）；`graph_doorbell_on` 需 `NINFER_CPU_DOORBELL + NINFER_CPU_DOORBELL_GRAPH`（`ffn.cpp:3394-3403`），二者只在 q4native recipe（`controller_recipe.h:648-650`）。Flash-Next 的 eager host-leg decode 走不到 refresh；**round18 §29 把它说成“GGML 路径未受益”不准确，实际是门控未进入** |
| decode 每 token `std::getenv` 提升为 static（Round16） | **A**（已生效但收益小） | `decode.cpp:831-851` 等；只去掉 µs 级开销，不能解释 9.6ms |
| `NINFER_MTP_RESIDENT_EXPERTS=2`（draft experts device-resident，q4native 864 MiB） | **B/C** | recipe 仅 q4native（`controller_recipe.h:609`）；loader 要求 GGML Q8_0 banks（`load.cpp:271-303`），v7 Flash-Next 的 MTP 是旧 converter 重编码的 q4/q5/q6 组（`qwen4exp-native-artifact-full.md:54`）。要移植需扩展 K-quant MTP resident binding（D，§6） |
| `NINFER_PREFILL_HOST_FULL`（load 时把全部专家填进 pinned host，prefill_full_resident） | **C** | 需要主机持有全量 expert 像（Flash-Next 补集 55200/73728、67.5 GiB，`model_instance.cpp:1160-1172`），29-30 GiB host arena 不可能；q4native recipe 专属（`:612`） |
| `NINFER_SEAT_PRESERVE`（prefill 复用保留页保护） | **C**（不需要） | Flash-Next `legacy_static_seats` 使 seat 分区在 prefill 也保持 active（`expert_stream.cpp:5354-5373`），不会 disarm；`SEAT_PRESERVE` 分支只在 disarm 后生效（`host_expert_residency.h:3333-3346`） |
| CPU-half / `NINFER_CPU_SPLIT_FAST` | **D（低优先）** | 仅 q4native recipe（`controller_recipe.h:618`）；CPU 路径通用（`src/ops/moe/routed_swiglu/cpu/entry.cpp:187-329`）。Flash-Next prefill 若确有 CPU half 路由可 A/B；本轮无测量，不建议先动 |

### 2.2 host tier / pinned / host arena / upload

| 项目 | 判定 | 证据与说明 |
|---|---|---|
| mapped pinned host tier（whole-block pin） | **A** | `model_instance.cpp:1287-1335`；round18 §29 host static seats 47904 pinned、ask 27638（fp8/14800） |
| 29 GiB mapped-alias lock budget（Strata 默认） | **D（MTP 关键限制）** | `model_instance.cpp:1318-1334`：`lock_budget = 29<<30`，仅当 `mapped_alias && routed_ask > lock_budget && NINFER_EXPERT_HOST_ARENA_MB==nullptr` 才 cap；bf16 MTP ask 恰为 29696 MiB（round18 §29）。提高 `NINFER_HOST_ARENA_GIB` 或显式 `NINFER_EXPERT_HOST_ARENA_MB` 可绕过，受 host guard 限制（§6） |
| host RAM guard（free phys−12 GiB / commit−4 GiB） | **A**（通用） | `host_arena_budget.h:204-231`；round18 §29 clean env 38662 MiB → allowance 26374 < ask 26707 FATAL；40225 MiB → 27937 成功 |
| derived host-context budget（预留 8 GiB） | **A** | `host_arena_budget.h:402-414`；`model_instance.cpp` 派生分支；round17 §3 默认 8 GiB reserve |
| upload turns=8 / upload stage | **A** | `model_instance.cpp:6866-6867`；`expert_cache.cpp:233-236`、`500` |
| upload arena lease（token-owned direct DMA） | **A**（pinned/DMA-ready slot） | `model_instance.cpp:6889`；`expert_cache.cpp:1768`；Flash-Next host tier 是 mapped pinned，满足前提 |
| prefill 主机填充跳过 / host fill threads/depth | **A** | `model_instance.cpp:6864`、`7027-7028`；`expert_stream.cpp:6905-6919` |
| host tier 的 `NINFER_PREFILL_HOST_ALIAS`（prefill 直接读 mapped alias，不上传） | **C** | 需要 `PREFILL_HOST_FULL` 覆盖全量（`expert_stream.cpp:5894-5911`、`4803-4811`）；Flash-Next 补集 67.5 GiB 放不进 host。host-leg prefill 的实测负收益见 §5 |
| `NINFER_HOST_FREEZE`（host 冻结/read-ahead） | **B/C** | 只在 `host_leg_prefill_family` 自动设（`model_instance.cpp:6912-6935`）；对 Flash-Next 实测会饿死 static host seats（`model_instance.cpp:6908-6910`） |

### 2.3 WDDM governor / 预算 / tier gate

| 项目 | 判定 | 证据与说明 |
|---|---|---|
| WDDM governor：先 drop retained/cache、刷新 free 再 shrink/QSA；early-drop 默认关；pool headroom 默认 reserve=0 | **A**（通用） | round17 §2/§7/§9；`engine_core.h`、`expert_path_control.h`；与 family 无关 |
| retained cache 512 MiB 定额 + LRU（含 finished owner points） | **A**（通用） | round17 §8；`context_cache/retained_quota.h`、`resource_manager.h`；长会话不再无界累积 |
| auto-safe EC / state / QSA tier（按启动 free VRAM 选 EC14000/12800/14900、state slots） | **B** | `controller_recipe.h:150-190` 仅 Q4Native；`controller_recipe_auto_safe_tier` 条件 `variant != Q4Native → Full`（`:184-190`）；Flash-Next 永远拿不到 |
| 默认 `NINFER_BUDGET_EXPERT_MB=19000` | **A 设置，但在此场景有害 → D** | `model_instance.cpp:7029`；round18 §29：19000 → 请求期 free 395-670 < WDDM low 850 → governor enter → `runtime static seats disabled` → 14.0-14.6 tok/s；显式 14800 → pool 14408、无 pressure、65 tok/s |
| `NINFER_KV_RESIDENCY_SLACK_MB=512` 的 `!ggml` 默认（C>1） | **B**（可显式 A/B） | `model_instance.cpp:7007-7014` 只对 `!ggml_expert_banks`；Flash-Next 走 auto device/12（≈2 GiB，`:3135`）。显式 env 仍可覆盖；降低可换更多 expert pool，但 2 GiB 是 WDDM 安全余量（`:3097-3120`），**不建议默认降** |
| 24 GB overcommit guard（C>1 时 chunk→2048、startup headroom 768、state slots→4、KV slack 512、QSA/状态） | **B** | `model_instance.cpp:6945-7026` 全部 `!ggml_expert_banks`，只服务 q4native；Flash-Next C>1 未测，若做 C4/C8 需要单独预算 |
| dummy-KV 全驻留 192 MiB 阈值（含 state slots≤2 条件） | **B（长上下文才相关）** | `model_instance.cpp` dummy KV 规则、`controller_recipe.h` 注释；只对 streamed-QSA 场景（max_context≥128k auto），C1/ctx8192 不触发 |
| `NINFER_STATE_IMAGE_DEVICE_SLOTS`（auto 默认；q4native C8 上限 4、1M/vision 1） | **B（默认）/ D（MTP 可 A/B）** | 默认逻辑在 `model_instance.cpp:6627-6648`、`:7016-7026`（后者 `!ggml`）。Flash-Next 可显式 `--state-slots 1`/env 释放 state 显存给 expert pool（§6） |

### 2.4 controller recipe / mode

| 项目 | 判定 | 证据与说明 |
|---|---|---|
| unified controller recipe 的 q4native 调优块 | **B** | 默认 gate `:143-147`；`build_controller_recipe_env` 的 q4native 块 `:576-663`；qwen4exp 早退 `:556-573` |
| 显式 `NINFER_CONTROLLER_RECIPE=1` 的 q4wen4exp 分支 | **B（仅 3 项）** | `controller_recipe.h:560-573`：`CONTROLLER_ACTIVE_CONCURRENCY`（auto-safe 时 1）、`PREFILL_KEEP_TAIL_CAPTURE`、auto-safe 时 `QSA_STREAM_SLOTS=32768`；仍无 q4native 调优 |
| controller mode auto/performance/stable 本身 | **A**（通用） | `controller_mode.h`；round18 §29 `controller auto`；C≥4/262k 的 state/QSA 策略与 q4native 共享 |
| C1–C8 recipe profiles、auto-safe near/low、token_fast（`MOE_TOKEN_FAST/Q5_C8/DEC_Q8_SHARED`） | **B/C** | profiles 只接受 1/2/4/8 且 variant 判 Q4Native（`controller_recipe.h`；round18 §7.2）；token_fast 是 q4native token kernel 专属；Flash-Next GGML 路径无这些 kernel |
| `NINFER_PLE_PREFETCH=0`（recipe） | **B**（未下发；效果未知） | `controller_recipe.h:617`；默认 PLE prefetch ON（`src/models/common/text_arch/ple/row_reader.cpp:335-347`）。Flash-Next PLE 表是 host-driven，是否因 prefetch 抢带宽变慢未知，可 A/B 但不作为首选 |
| `NINFER_HL_PIN_INCREMENTAL`（QSA host-tier 增量 pin） | **D（长上下文）** | recipe 仅 q4native（`:596`）；实现存在于 Qwen4Exp QSA（`src/models/qwen3_8_flash/execution/qsa_layer.cpp:1101`、`decode.cpp:1335-1344`）；只在 streamed QSA + host-tier 的 long-context 场景有意义 |

### 2.5 graphs / capture

| 项目 | 判定 | 证据与说明 |
|---|---|---|
| ordinary / window whole-step decode graph | **B（当前实际关闭）** | model_instance 允许 `window_graph_host_leg = NINFER_WINDOW_GRAPH && HOST_STATIC_SEATS`（`:9175-9177`），但 ProgramImpl 的 window 分支要求 `HOST_STATIC_SEATS == nullptr`（`program_impl.cpp:224-228`）→ 实际 `use_cuda_graph=false`；round18 §29 decode 是 eager |
| **host-leg whole-token decode graph**（`NINFER_HOST_LEG_GRAPH`） | **D（第一优先）** | `program_impl.cpp:49-55`（需 HOST_LEG_GRAPH+STATIC_PLACEMENT+HOST_STATIC_SEATS+HOST_FULL_PIN 全 truthy）、`:216-228`；`model_instance.cpp:9235-9260`（还需 static partition installed）；`graphs.cpp:333-355`、`:807-842`；`decode.cpp:845-851`、`:1606-1647`；hf graph preconditions 对 Flash-Next 全满足（仅缺 env）。预期与风险见 §4/§7-P1 |
| `NINFER_HOST_LEG_GRAPH_BATCH`（多 lane host-leg 捕获） | **D（第二步）** | `expert_stream.cpp:4408-4426`、`graphs.cpp:812-831`；q4native recipe 设 =c（`controller_recipe.h:611`）。Flash-Next 先验 C1；C2+ 需显式 batch 且注意 wider verify 的 PCIe 命中（`host_leg_decode` 注释 `expert_stream.cpp:4445-4459`） |
| `NINFER_HOST_LEG_LAYER_GRAPH`（单列 host-leg 层图，Round18 约 +1-2%） | **D（低优先）** | `ffn.cpp:3361-3369`、`:3779-3818`；默认 off；在 host-leg graph 已覆盖整步后意义下降 |
| graph-doorbell / O1 graph / CPU doorbell 三件套 | **B** | 需 `NINFER_CPU_DOORBELL(+_GRAPH)`/`NINFER_O1_GRAPH`（`controller_recipe.h:648-661`）；q4native recipe 专属；Flash-Next 的 host-leg resident 形式不需要 doorbell |
| decode 图捕获前打开 StateImage capture slot（`68577bc6b`） | **A**（generic，启用 P1 后才用得上） | `engine_core.h` 两处 release→recapture 前置清理；round18 §27 bad allocation 0 次、host 0.34-0.37ms |
| recapture 永久 skip 清 pending / deferred retry 循环修复（`5dd2a52b9`） | **A**（generic） | `program.cpp`、`program_impl.cpp`、`pool_graph_recapture_policy.h`；q4native 已验证；Flash-Next 开图后会走同一路径 |
| speculative/DFlash Finish 图、hybrid、Tree-16 捕获 | **B/C（DFlash2 当前不可用）** | `graphs.cpp:1437-1468`；`dflash2_finish_graph_hybrid` 默认 off（three-tier §19）；Tree-16 当前默认 off（`src/ops/dflash2/dflash2_tree16.h:74`）；v7 工件缺 DF2P pack（`draft.cpp:355`） |
| QSA host-tier captured pre-pin / window guard | **D（长上下文）** | `decode.cpp:909-950`、`:1263-1313`；仅 streamed QSA 场景 |

### 2.6 prefill admission / chunk / host-leg prefill

| 项目 | 判定 | 证据与说明 |
|---|---|---|
| prefill fast set / ensure skip resid / skip host fill（+25%） | **A** | `model_instance.cpp:6858-6864`；audit 247/249；round18 §29 的 1.34k 是在这些默认已生效之后 |
| upload turns=8 / arena lease（prefill 上传环） | **A** | `model_instance.cpp:6866-6867`、`:6889` |
| prefill chunk 默认 4096（wide） | **A** | `model_instance.cpp:6950-6968`（1024→4096/2048 的规则；C1 保持 4096；`!ggml` 才 2048） |
| startup headroom ≥768 MiB | **A** | `model_instance.cpp:6974-6977`、`7036-7046`；低于 768 的 prefill cliff 实测 |
| **host-leg prefill**（`NINFER_HOST_LEG_PREFILL`） | **C（实测严重负）** | family gate 只 Qwen4-35B（`model_instance.cpp:6912-6935`）；Flash-Next 如启用实测 4K 2.0k→0.39k，且 host freeze 的 read-ahead/second-chance 饿死 seats（`:6905-6911`）；代码路径 `expert_stream.cpp:4460-4473`、`ffn.cpp:3670-3684` |
| `NINFER_PREFILL_HOST_FULL/ALIAS/SEGMENTED` | **C** | 需全量 host 常驻或 alias（`model_instance.cpp:2054-2076`、`expert_stream.cpp:4803-4811`、`:5894-5911`）；Flash-Next host 装不下 67.5 GiB 补集 |
| GGML grouped prefill MMA16/RT（q4native K-quant） | **C** | `NINFER_GGML_GROUPED` + `..._MMA16(_RT)` 在 `model_instance.cpp:6924-6935` 仅随 HOST_LEG_PREFILL；`ggml_grouped_prefill.h:25-31` 仅 K-quant（IQ 需额外 `NINFER_GGML_GROUPED_IQ=1`，默认 off，且实测 4K 1760 vs 1860 更慢，docs `qwen4-qsa-sparse-gqa-occupancy-redesign.md:10228`） |
| GGML grouped IQINT8（Flash-Next 专用路径） | **C/D（低）** | `ggml_experts.cu:4258-4272`；opt-in `NINFER_GGML_GROUPED_IQINT8=1`；release notes：kernel −36% 但端到端 4K prefill 仅 +2-4%（噪声内）、PPL −0.51%、greedy 第 7 token 分歧，不默认（`qwen4-a3b-release-notes.md:1614-1616`、`:1818-1820`） |
| prefill staging arena budget-denied 可重试 / ArenaCovered guard | **A**（generic） | three-tier §19 Round10、§21 Round12；`expert_stream.cpp` 重试、`state_profile` guard；Flash-Next 也走该 staging 逻辑 |
| PLE prefill / PLE window | **A**（generic） | PLE 同为 Qwen4Exp 架构；host-driven PLE 的窗口/图约束见 §4 |

### 2.7 QSA streaming / slots / KV

| 项目 | 判定 | 证据与说明 |
|---|---|---|
| streamed QSA auto 档（QSA host tier、Q8+coarse index、slots/window） | **A（条件：长上下文）** | `apply_qsa_streamed_profile_defaults` (`model_instance.cpp:6477-6580`) 对所有 Qwen4Exp 生效；但 `qsa_streamed_enabled` auto 从 128k 起（`:6465-6472` 注释），C1/ctx8192 **不启用** |
| streamed fork 仅 bf16 / rk4v4 | **B** | `model_instance.cpp:6484-6487`；fp8 不能走 streamed QSA（fp8 仍可用于非 streamed 的短上下文/legacy paged KV） |
| QSA host-tier window/leaf pin 增量（q4native） | **B/D** | `NINFER_HL_PIN_INCREMENTAL` 仅 recipe；Flash-Next streamed 场景可 A/B（代码已在 Qwen4Exp QSA 中） |
| R4a mapped-host index | **C** | three-tier §10：108K prefill 2.72k/2.61k vs 设备 index 3.95-4.16k（−35%）；不作为默认 |
| R4b compact active-row index（`NINFER_QSA_INDEX_COMPACT_ROWS=1`） | **D（长上下文）** | three-tier §11/§12；默认 full；opt-in；q4native C1 262k：index 1650→206 MiB、start free +~1.3 GiB；compact+EC14500 no-spec 117→127-130（+10%）；1M/跨 bucket 部分门禁未跑。Flash-Next 需 streamed+bf16 场景验证 |
| QSA streaming slots（32768/131072、16K knee） | **B（recipe）/D（长上下文）** | 默认 q4native recipe/auto-safe 才下发（`controller_recipe.h:158-190`、`:583`）；Flash-Next 仅显式 `NINFER_CONTROLLER_RECIPE=1`+auto_safe 才得 `QSA_STREAM_SLOTS=32768`；ctx≥262k 时 `apply_qsa_streamed_profile_defaults` 自动抬 visible tokens（`:6530-6535`） |
| KV dtype / `--kv-dtype` | **A（fp8 常规）/ B（spec）** | fp8 常规 decode 实测；rk4v4/fp8 在 MTP 上失败（`src/ops/softmax_attention/dense/causal_cache/int8/template_launch.cuh:86` 的 `INT8 grouped attention: invalid schedule/partials`；fp8 同族 `fp8/template_launch.cuh:23`）→ bf16 必需 |
| KV host residency / spill / page-in / lazy host KV | **A**（generic） | round17/§15-16；与 family 无关；但 `!ggml` 的 slack clamp 只 q4native（§2.3） |

### 2.8 speculative（MTP / DFlash2 / Tree-16 / verify / cost）

| 项目 | 判定 | 证据与说明 |
|---|---|---|
| MTP k7 bf16 KV（Flash-Next 当前唯一可行 spec） | **B（被 dtype/seat 门控）** | rk4v4/fp8 不可用；bf16 下 host ask 29696、class0 15176<15850 → static seats disabled；decode 20.8-21.6 tok/s、accept 94/111=84.7%（round18 §29） |
| MTP device-only verify placement / speculative graph | **A（generic，当前被 seat 挡住）** | `ffn.cpp:3524-3563`（spec_verify_place + admit/seat/mask3）；`graphs.cpp` speculative family；它要求 split_banks（Flash-Next 是 split）与服务默认开启；但 static seats 关 + window cache 时不达收益；先解 §6 |
| `NINFER_VERIFY_HOST_LEG`（宽 verify 走 host alias） | **C** | q4native 实测更慢（three-tier §21：eager+host-leg 46.4/47.9/25.1 vs 122.1/77.5/59.1；round18 §8 launch 209.9ms 慢在 GPU routed_swiglu host-leg 形式）；默认 off，不要开 |
| DFlash2 pack-block CUDA graph（`NINFER_DFLASH2_PACK_GRAPH=1`） | **A（默认已置，工件缺 pack resource）** | `model_instance.cpp:6881-6883`；v7 缺 `resource/dflash2/pack` → `draft.cpp:355` FATAL；属工件重建（另一队友） |
| DFlash2 wide draft>8 的 layer window off | **A（默认已置）** | `model_instance.cpp:6868-6875` |
| DFlash2 k5/k7/k12、Tree-16（EV/trim/capture） | **B/C（当前不可用/默认 off）** | Tree-16 当前 `kTree16CalAutoDefaultOn=false`（`dflash2_tree16.h:74`）；DFlash2 工件缺 pack；一旦工件修复，Tree-16 仍是 opt-in（round10 默认改回 OFF，three-tier §19） |
| MTP cost-aware adaptive window（Ada sm89 `NINFER_MTP_SPEC_COST=1`） | **A（generic，默认自动）** | `model_instance.cpp:7301-7317`；MTP backend 自动；但需先有可用 bf16 KV + seat |
| `NINFER_MTP_RESIDENT_EXPERTS=2` | **B/C** | 见 §2.1、§6 |

### 2.9 state image / checkpoint / serve

| 项目 | 判定 | 证据与说明 |
|---|---|---|
| StateImage elastic / capture slot 前置清理 | **A**（generic；P1 后重要） | commit `68577bc6b`；`engine_core.h`；round18 §27 |
| recapture 循环修复 / pool_graph_recapture_policy | **A**（generic） | commit `5dd2a52b9`；round18 §10 |
| retained cache 512 MiB 配额 / LRU / checkpoint 口径 | **A** | round17 §8；`retained_quota.h`、`resource_manager.h` |
| serve request-log（`host_exposed_seconds`、`device_wait_seconds`）、`NINFER_TOKEN_PHASE` | **A** | `request_record.h`；`decode.cpp:1239-1262`（CPU 时钟安全；`NINFER_STAGE_TIMING` 破坏整步图不可用于稳态） |
| `--wddm-evictable-budget` / WDDM governor / pool dial | **A** | round17；round18 §29 用它跑 |

### 2.10 kernel 优化

| 项目 | 判定 | 证据与说明 |
|---|---|---|
| HC wide / wide_fuse_red / NG4 默认 ON（含 2560×320 几何，启动工作区 +≤0.85 MiB） | **A** | `src/ops/gated_residual/wide_pair_policy.h:7-17,73-92`；three-tier §14.4、§15.6（flashnext T=1 24-id 一致）、§16.2（2560x320 parity OK） |
| q4native HC schedule 变体（UP1/PrefetchDepth/Streaming） | **C** | round18 §28：逐位一致但无可测收益，已回退 |
| q4native token kernel 调优（TIGHT/DEDUP/PATHS/FAST） | **B** | round18 §23-24；q4native `token_swiglu.cu` 专属，Flash-Next GGML IQ3 不走 |
| QSA gqa/indexer 微优化（O1/Op timing） | **A（generic，无 Flash-Next 独立测量）** | round18 §22；几何/head 差异下收益未知 |
| GGML grouped IQ prefill / MMA16 / IQINT8 | **C/D（见 §2.6）** | 负结果或非逐位 |
| native q4_g64/q5_g64 专家（e2/native） | **C** | Flash-Next v7 full 是 IQ3_XXS GGML；native full 实测 −61% prefill/−74% decode（release notes §Qwen4Exp and Flash-Next artifacts） |
| `NINFER_GGML_NATIVE_Q8` 等 IQ 原生内核开关 | **B（默认 off；未评测 Flash-Next 性能线）** | `ggml_experts.cu:778-807`；不纳入本轮移植建议 |

---

## 3. Flash-Next 当前实际生效的默认（给运维/复现用）

以 round18 §29 命令（C1、ctx8192、controller auto、`--wddm-evictable-budget`、显式
`NINFER_EXPERT_PROFILE=...\expert-profile.bin`、`NINFER_BUDGET_EXPERT_MB=14800`）为例。
以下为**按日志格式整理的示意**（数值来自 round18 §29 与代码默认；带 `...` 或括号标注的行是格式示例/推断，
不是逐字日志）：

```
[defaults] family=Qwen4Exp: static placement + mapped host tier + window graph + 19000 MiB
           expert budget + default startup headroom; profile ...\expert-profile.bin
[host] static host-leg feasible: complement=47904 <= host_slots=47904   (推断; =补集/seat 数)
[host] static seat plan: profile complement, 144 banks, 47904 experts seated from ...expert-profile.bin
[host] static seats: 47904 experts pinned to fixed slots, 144 banks
[experts] host tier slots=... ...   # 槽数/形态见实际日志
[defaults] ... prefill fast set / skip host fill / ensure skip resid 已由 family block 设置
heat: [hot-set] swaps=... coverage 0.5651 -> 0.9415 -> 0.9688 (static=1)
```

（行内数字来自 round18 §29 与 `model_instance.cpp` 默认值；**不要**把 `[defaults]` 的 "window graph"
当作实际捕获成功——ProgramImpl 在实际捕获前关闭了它，见 §4。）

**没有生效**（clean env 或默认 recipe）：
`NINFER_HOST_LEG_GRAPH*`、`NINFER_MTP_RESIDENT_EXPERTS`、`NINFER_PREFILL_HOST_FULL/ALIAS`、
`NINFER_SEAT_PRESERVE`、`NINFER_HL_PIN_INCREMENTAL`、`NINFER_CPU_SPLIT_FAST`、
`NINFER_CONTROLLER_ACTIVE_CONCURRENCY`（recipe 的 auto-safe 值）、`NINFER_QSA_STREAM_SLOTS`（q4x auto-safe 值）、
auto-safe expert cache tier、token_fast 三件套、`NINFER_PLE_PREFETCH=0`。

---

## 4. 重点一：host_exposed ≈9.6 ms/token 的组成（Flash-Next）

### 4.1 代码路径结论

1. **decode 没有 CUDA graph**。时间线：
   - `apply_family_decode_defaults` 设置 `NINFER_STATIC_PLACEMENT=1`、`HOST_FULL_PIN=1`（`model_instance.cpp:6823-6838`）。
   - 显式 profile 使 `NINFER_HOST_STATIC_SEATS=1`（`model_instance.cpp:7273-7276`）。
   - model_instance 的 graph allowance 允许（`window_graph_host_leg = NINFER_WINDOW_GRAPH && HOST_STATIC_SEATS`，
     `:9175-9177`；`:9245` 不会因 `!every_layer` 拒绝）；graph_allowance 已计价。
   - **但 ProgramImpl 构造函数的实际判定**：
     `use_cuda_graph = plan.use_cuda_graph && (O1 || host_leg_graph_env_enabled() ||
     ((HOST_FREEZE==nullptr || FREEZE_GRAPH) && HOST_STATIC_SEATS==nullptr && (!ple || WINDOW_GRAPH)))`
     （`program_impl.cpp:216-228`）。`host_leg_graph_env_enabled()` 要求
     `HOST_LEG_GRAPH + STATIC_PLACEMENT + HOST_STATIC_SEATS + HOST_FULL_PIN` 全开（`:49-55`）。
     Flash-Next 缺的只有 `NINFER_HOST_LEG_GRAPH`；第二分支因 `HOST_STATIC_SEATS!=nullptr` 永久 false。
   - 结果：**无捕获、无图回放**；request-log 的 `host_exposed_seconds` 是纯 host 提交时间（含 PLE host 窗口），
     `device_wait_seconds` 是 GPU 等待/同步时间。
2. **eager host-leg resident 形式每 token 的 host 工作**：
   > 注：以下按“startup pivot 成功、`host_leg_decode(1)==true`”推演（`static=1` 且 profile complement 完整时
   > 应成立）。若实测启动日志出现 `[pivot] ... refused` 或 `[pivot] falling back to the dynamic split path`，
   > 则 decode 走的是动态 split：每层 route ids D2H+sync 与 ensure 的 host 时间同样计入 `host_exposed`；
   > 此时 P1 需先修通 pivot（`HOST_LEG_GRAPH=1` 会在 `graphs.cpp:338-354` 报
   > `capture skipped: static host-leg partition unavailable`）。复现时务必先抓这一行。
   - PLE（Qwen4Exp 独占的 n-gram 表）是 host-driven：host 上 hash、读表、上传；`ProgramImpl` 注释明确说
     PLE 会使图默认关闭，除非 `NINFER_WINDOW_GRAPH` 由 near-side staging 接管（`program_impl.cpp:205-210`、
     `decode.cpp:745-779`、`:1237-1261`）。round18-spec-hostlaunch-analysis 对 eager PLE 窗口估 **1-4 ms**
     （未实测拆分，该文档 §379 自注）。
   - 48 层 MoE：`split_moe_ffn` 判定 `streaming && host_leg_decode(columns)` →
     `resident=true`，`static_partition=true` 跳过 `ensure`（`ffn.cpp:3333-3336`、`3676-3684`），
     走 `resident_run()` → `ops::routed_swiglu`（`ffn.cpp:3759-3763`）。GGML IQ3 的
     `launch_routed_swiglu` 每层在 host 上做 row-block/grouped 计划、表构建/调度与多次 kernel 提交
     （`src/ops/moe/ggml/ggml_experts.cu:4337-4369`），144 个 expert banks × 48 层叠加。
   - 另有 36 GDN + 12 QSA 的 per-layer host 提交、QSA prep、PLE 以及 graph 能省掉的
     `routed_swiglu` host 结构构建。与 q4native 对照：q4native 在同一 host-leg 形式上，eager `[tphase]`
     launch 仅 0.92 ms/token（其中 refresh 0.74 ms），开图后 0.25 ms、`host_exposed 0.33-0.35`、
     PLE 0.06 ms（round18 §14/§25/§26）。Flash-Next 9.64-9.67 ms 明显多出的部分是
     **48 层 GGML `launch_routed_swiglu` 的 host 构造/提交 + eager PLE 窗口**，而不是
     q4native 的 refresh（后者根本未调用，§2.1）。
   - 量化验算：`9.64-9.67 + 5.53-5.83 = 15.2 ms`，`1/0.0152 ≈ 65.8 tok/s`，与 64.7-65.9 完全一致。

### 4.2 为什么 `NINFER_WINDOW_GRAPH=1` 没救

family default 已置 `NINFER_WINDOW_GRAPH=1`（`model_instance.cpp:6936`），但 ProgramImpl 的 window 分支要求
`NINFER_HOST_STATIC_SEATS == nullptr`（`program_impl.cpp:224-228`）。static-seat 场景天然不满足；
这是当前代码的**结构死角**。设计上给 static host-leg 的开关是 `NINFER_HOST_LEG_GRAPH`，它同时被
model_instance（allowance）、ProgramImpl（use_cuda_graph）、graphs.cpp（捕获前验证 `host_leg_decode(1)`）认可。

### 4.3 开 host-leg graph 后预期

- graph 捕获 whole-token decode body：PLE 在 near-side 用 capture embedding 固定地址 staging
  （`decode.cpp:1238-1260`、`context` `stage_ordinary_ple_window`）；回放不再执行
  `launch_routed_swiglu` 的 host 构造，每层只剩图 launch；host 侧只在图外做分区 re-arm
  （`decode.cpp:1606-1647`，稳态 rearm=0）与 QSA 窗口 pin（长上下文才需要）。
- 预期 `host_exposed` 从 **9.6 ms → ~0.4-1.0 ms**（q4native 实测 0.33-0.35 ms；Flash-Next 48 层 >40 层，保守值）。
  若 GPU 时间仍在 5.5-5.8 ms，token ≈ 6.0-7.0 ms → **约 140-165 tok/s**（乐观）或 120-150（P1 保留少量 PLE host）。
  这是**基于机制的推断**，尚未在 Flash-Next 上实测。
- 收益上限受 `device_wait 5.5-5.8 ms` 限制，之后若要 >170 tok/s 需 MoE IQ3 token kernel / QSA gqa 内核级优化
  （与 q4native >130 的结论同构）。
- **风险 A（热集）**：有捕获图后 cooldown 默认从 3000→60000（`model_instance.cpp:4127-4133`、`5270`）；
  Flash-Next 启动 round1 是 prefill 热样本（0.565→0.941），decode 路由适配要靠后续 round2；60s 会让短请求
  benchmark 看不到 round2。建议 P1 同时显式 `NINFER_EXPERT_PROFILE_ADAPTIVE_COOLDOWN_MS=3000`（或 10-15s）
  并在 idle 过渡时观察 recapture；round18 §27 的 capture-slot 前置清理已修 `bad allocation`。
- **风险 A2（pivot 前置条件）**：若 14800/profile 场景的 startup pivot 实际拒绝（日志 `[pivot] ... refused` /
  `falling back`），则 9.6ms 中的 route-readback/ensure 部分无法被 host-leg graph 捕获；P1 的前置条件是
  `[pivot]` 成功。round18 §29 未摘录 pivot 行，验证时必须先确认；必要时先修 seat 计划/补集不匹配
  （与 P4 的 seat 容量同源）。
- **风险 B（捕获失败）**：若 GGML IQ3 路径在捕获期间有非法同步/动态分配（例如某些
  `NINFER_GGML_NATIVE_Q8` 实验分支，默认 off），`prepare_graphs` 会失败并回退 eager；
  当前默认 eager 就是安全回退，因此**只增加 env 的启用风险**，失败不改变正确性（但会浪费启动时间与
  graph_allowance；allowance 本来已计价）。
- **风险 C（内存/规划）**：graph_allowance 已在 model_instance 允许时计入（`:9235-9269`），
  按理会多占本已预留的 ~48 MiB/家族；但需确认实际 `[tier-plan] workspace_graphs` 与启动 free 是否变化。
- **风险 D（数值/接受率）**：host-leg graph 回放的是同一 resident body，q4native 验证逐字一致；
  Flash-Next 需做 greedy 输出 sha + PPL/24-id 对照；MTP 宽 verify 不走 host-leg（`host_leg_decode>1` false），
  不受影响。

### 4.4 与 Round16/17 的关系

- Round16 的 `refresh_split_placement` fast path 只在 `graph_doorbell_on` 下调用（`decode.cpp:1564`），
  而 `NINFER_CPU_DOORBELL(_GRAPH)` 仅 q4native recipe 设置。**Flash-Next 从未进入该路径**，
  round18 §29 的“未显示对应收益”应修正为“门控未到达、无从受益”。
- Round16 的 `std::getenv` hoist 是 generic（`decode.cpp:831-851`），Flash-Next 已享受，但仅 µs 级。
- Round17 的 WDDM/retained quota 是 generic，已生效；但它们不能消除 `host_exposed`。

### 4.5 建议验证命令（不执行，仅列出）

```powershell
# 基线（round18 §29 同款）
$env:NINFER_EXPERT_PROFILE="R:\model\qwen3_8_flash_next_iq3xxs_full\expert-profile.bin"
$env:NINFER_BUDGET_EXPERT_MB="14800"
ninfer-serve.exe ... --max-concurrency 1 --max-context 8192 --controller-mode auto `
  --wddm-evictable-budget --spec none

# P1 实验臂（只加一个开关，先 C1）
$env:NINFER_HOST_LEG_GRAPH="1"
$env:NINFER_GRAPH_TRACE="1"          # 预期: [graph] ordinary family captured; [hl-graph] resident host-leg decode launch
$env:NINFER_TOKEN_PHASE="1"          # 纯 CPU 时钟; 看 launch/ple/sync 拆分
$env:NINFER_EXPERT_PROFILE_ADAPTIVE_COOLDOWN_MS="3000"   # 见 §4.3 风险A

# 对照检查
# - 先查启动: "[pivot] streams=... pool=... host=... uploads=..." 应出现，且无
#   "[pivot] ... refused" / "[pivot] falling back to the dynamic split path"；
#   "[host] static seats: ... pinned" 出现。若 pivot 拒绝，先修 seat/补集（见 §4.1 注、P4）
# - 启动日志出现 "[hl-graph] resident host-leg decode launch: lanes=1 ... (first graph launch)" 且无
#   "[graph] skipped: ..."；request-log host_exposed_seconds 应落到 <1.5ms、device_wait 保持 ~5.5-5.8ms
# - greedy 输出与基线逐字一致（count prompt 与 fox prompt 各 2 次）
# - 若图捕获失败，记录 [graph] capture 失败原因；退回基线 env 即恢复 eager
```

（`...` 处按 round18 隔离 serve 11439 的实际参数补齐；本文不重跑 GPU。）

---

## 5. 重点二：prefill 1.34k tok/s 的组成与 `HOST_LEG_PREFILL` 负结果

### 5.1 已生效

round18 §29 的 1.34k 是在以下默认全部生效后的数字（不是缺开关）：

- `ENSURE_SKIP_RESID`、`PREFILL_FAST_SET`、`PREFILL_FAST_SET_STATIC`、`PREFILL_SKIP_HOST_FILL`
  （`model_instance.cpp:6858-6864`；docs `qwen4-a3b-release-notes.md:1451` 的 4K +25%：2070/2120→2630/2610）。
- upload turns=8（`:6866`）、arena lease（`:6889`）、prefill staging arena 重试（three-tier §19）。
- 预填充 3852 tokens 在 C1 默认 chunk 4096 内是**一个 chunk**（`:6950-6968` 的默认），
  因此没有 chunk 切分/多轮 ensure 的额外开销。

### 5.2 宽 prefill 的路径与量级

1. `columns>1` 时 `host_leg_decode(columns)` 在无 `NINFER_HOST_LEG_PREFILL` 时返回 false
   （`expert_stream.cpp:4439-4473`）；`resident` 的 `force_resident/moe.stream->fully_resident()` 也不成立
   → 走 **split/upload-turn 路径**（`ffn.cpp:3335-3336`、`:3819-4249`）。
2. 每层先取 route ids 回 host：`ids_first` 走 `fetch_ids_only`（`ffn.cpp:4063`），
   随后 host `ensure`（`expert_stream.cpp:5267-...`）做 distinct set、ranking、claim/fill/install 与 upload。
3. 在 budget=14800 下 device pool 只有 25824/73728 个 expert 条目（host static seats 47904 = 补集；
   `model_instance.cpp` 的 `[host]` 日志；round18 §29）。一个 3852-token、top-10、512 experts 的 chunk，
   每层 route 数为 38,520，**几乎每个 expert 都会被路由到**（期望覆盖 512×(1-e^-75)≈512/层）。
   每层有 3 banks × 512 = 1,536 个 expert 条目；全模型 144 banks × 512 = 73,728 条目中 pool 只占
   25,824（每 bank 平均 ~179），即每层 pool 只容约 537 个，**约 1,000 个条目/层需来自 host 侧
   （上传或 alias 读）**；跨 48 层 ≈ 47,904 个条目，正好接近整个 host 补集（47904）。
4. 若这些条目经 upload ring 从 pinned host 拷入 pool/经 host alias 读，每层约 1000 entries × ~1.2 MiB
   ≈ 1.2 GiB/layer，48 层 ≈ 57 GiB 的 host→device 流动；实测 3852-token prefill 用时 ≈ 3852/1340 ≈ 2.87 s
   → 约 **20 GB/s**，与 PCIe Gen4 x16 单向有效带宽同一量级。**这解释 3852-token 1.34k、且 1152-token
   536 tok/s（同样 ~57 GiB 量级、2.15s，TTFT 4.1s 还含 ~2s startup/warmup）**。
   ⚠ 这是根据 pool/host 几何与实测时间做的量级推断，**不是 `[ffn]`/`[spl]` 实测拆分**；
   确认方法：开 `NINFER_ENSURE_SPLIT=1` 看 `[spl] upload/set/fill` 与 upload bytes，或 Nsight 看 H2D 总量。
5. 结论：prefill 主瓶颈是**“补集太大 + chunk 路由接近全专家 → 每层上传/读取整个 host 补集”**，
   不是 fast-set/host-fill 之类 CPU 统计开销（那些已优化并有 +25% 记录）。
   4K prefill 2.06k（12-21 IQ3 full）与 1.34k（v7 full）的对比不能直接相减（prompt、环境、release、
   artifact v7 均不同，round18 §29 已注明）。

### 5.3 为什么 q4native 的 host-leg prefill 配方不能直接套

- q4native 配方（`controller_recipe.h:610-618` 等）同时打开
  `HOST_LEG_GRAPH/GRAPH_BATCH`、`PREFILL_HOST_FULL`、`PREFILL_HOST_ALIAS`、`SEAT_PRESERVE`、
  `GGML_GROUPED_MMA16/RT`、`HOST_FREEZE`，把 35B K-quant 的全量 expert 像填进约 19-29 GiB host，
  prefill chunk 通过 mapped device alias 直接读 host 专家，**不做每 chunk 的 upload**；其 K-quant
  grouped/MMA16 内核按行块一次解码、多次复用 route。
- Flash-Next 如果只设 `NINFER_HOST_LEG_PREFILL=1`：
  - `host_leg_decode(columns>1)` 变 true（`expert_stream.cpp:4460-4466`）；
  - `ffn.cpp:3676-3684` 的 `static_partition=true` 跳过 ensure，直接 `resident_run` 调
    `launch_routed_swiglu`（GGML IQ3 token 内核，路径 `ggml_experts.cu:4252-...`）；
  - 它没有 q4native 的 grouped/MMA16 host-alias 专用预填充内核，**每个 (token, route) 通过 PCIe 重复读
    host-complement 专家**，于是 4K prefill 从 ~2.0k 崩到 **~0.39k**（`model_instance.cpp:6905-6911` 注释，
    当时 measured on Qwen4Exp IQ3）；同时 host freeze 的 read-ahead/second-chance 默认会饿死 static
    host seats，首次 verify 报 `no seat in bank`（同注释）。
- `NINFER_PREFILL_HOST_FULL` 对 Flash-Next 不可行：它需要把全部 73,728 条目（补集 55,200 / 67.5 GiB，
  `model_instance.cpp:1160-1172`）放进 host；本机 host arena 只有 27,638-29,696 MiB（fp8/bf16），
  装不下 67.5 GiB。即使只填能填的，也不满足 `prefill_full_resident_` 的全量映射语义
  （`host_expert_residency.h:3323-3331`）。
- IQ 专用替代内核：
  - `NINFER_GGML_GROUPED_IQ=1 + NINFER_GGML_GROUPED=1 (+_MMA16/_RT)` 才允许 IQ banks 进 grouped
    prefill（`ggml_grouped_prefill.h:25-31`），实测 4K prefill **比默认慢 ~9-15%**（1760 vs 1860，
    `qwen4-qsa-sparse-gqa-occupancy-redesign.md:10228`）→ 不采用。
  - `NINFER_GGML_GROUPED_IQINT8=1`（Flash-Next 几何专属融合 int8-IQ 路径，
    `ggml_experts.cu:4258-4272`）kernel −36% 但端到端 +2-4%（噪声内）、PPL −0.51%、
    greedy 第 7 token 分歧（release notes:1614-1616、1818-1820）→ 仅研究用，不默认。
- 因此 **prefill 没有安全的高收益开关可移植**；如果要把 Flash-Next prefill 做到 q4native 的 3-4k 量级，
  需要新内核工程：让 IQ3 gate/up/down 的 grouped/row-tile 内核能**直接按 tile 读 mapped host alias**
  （host-leg prefill 的 IQ 版），或者减少每层上传（更大 device pool 不可行，24GB 上池已受 KV/PLE/state 挤压）。
  预计 L 级工作量、必须保持逐位一致或过 PPL/24-id 门禁，不建议作为本轮低风险移植项。

### 5.4 验证/定位命令

```powershell
$env:NINFER_ENSURE_SPLIT="1"   # [spl] total/head/.../fill/install/upload/tail 与 upload bytes
$env:NINFER_GRAPH_TRACE="1"    # 启动/捕获阶段日志
# 不设 NINFER_HOST_LEG_PREFILL；设 NINFER_TOKEN_PHASE=1 只用于 decode；prefill 用 [spl]/[stage] 与 TTFT
```

看 `[spl] upload` 占用与 `[host]` 的 host slots/补集是否如 §5.2 估算；如 upload bytes ≈ 每层 ~1 GiB，
可锁定 PCIe/上传主因；若 `fill/install` 主导则是 host CPU 侧（再考虑 CPU split 等）。

---

## 6. 重点三：MTP bf16 host static seats 不足（class0 15176 < 15850）

### 6.1 现象与机理

- MTP k7 必须 bf16 KV（rk4v4 报 `INT8 grouped attention: invalid schedule/partials`，
  `src/ops/softmax_attention/dense/causal_cache/int8/template_launch.cuh:86`；fp8 spec 亦不支持）。
  bf16 KV 相比 fp8 使 device 侧 KV/MTP 状态更大 → device pool seats 减少 → host 补集增加；
  同时 host ask 从 fp8 的 27638 MiB 升到 **29696 MiB**。
- `29696 MiB = 29 × 1024`，**正好等于 `lock_budget = 29 << 30`**（`model_instance.cpp:1318`）。
  因为 `NINFER_TIER_ALIAS=1`/`NINFER_HOST_STATIC_SEATS=1` 使 `mapped_alias=true`（`:1304-1305`），
  且 Flash-Next 没有 `NINFER_EXPERT_HOST_ARENA_MB`（只有 q4native recipe 设 19000，`:604`），
  `routed_ask > lock_budget` 时被 cap 到 29 GiB（`:1324-1334`）。日志里正是 `host pin ask 29696MiB`。
- `plan_static_seats()` 要每个 class 的补集都装进该 class 的 dynamic slots，否则整体拒绝并回退 window cache
  （`host_expert_residency.h:2906-2967`，日志 `[host] static seats: disabled, class 0 holds 15176 slots for
  15850 complement experts`）。class0 缺 674 席，与“被 29 GiB cap 截掉的 host 容量”完全对应（量级：
  0.5-0.8 GiB，取决于该 class slot stride）。MTP 3 个 draft banks 与 bf16 的 pool 缩小共同把补集推高。
- 默认 budget 19000 时还叠加 WDDM pressure（free 645-757 < 850）→ pool 收缩/static seats 反复 disabled；
  budget 14800 消除了 WDDM，但 class0 仍 15176<15850。

### 6.2 Qwen4 的对策为何对 Flash-Next 不直接可用

| Qwen4 对策 | Flash-Next 现状 | 判定 |
|---|---|---|
| `NINFER_MTP_RESIDENT_EXPERTS=2`（recipe 默认；3×Q8_0 draft banks device-resident，q4native 864 MiB 量级） | recipe 不下发；loader `mtp_q8_expert_objects()` 要求 GGML Q8_0 routed banks，否则 FATAL（`load.cpp:271-303`）；v7 的 MTP 是旧 converter 重编码的 q4/q5/q6 组（`qwen4exp-native-artifact-full.md:54`） | **B/C**；扩展 K-quant MTP resident 是 **D**（不改算术，bind raw K-quant；需内核支持 + 预算重算；task72 已指出 mode-2 会改变池几何、需基线锚定） |
| q4native recipe 的 `NINFER_EXPERT_HOST_ARENA_MB=19000`（绕过 29 GiB cap） | Flash-Next 不设该 env → 29 GiB cap 生效 | **D（改大而非 19000）** |
| q4native 的动态→static seat 状态机/replan | 已 generic（§2.1），但要求 class 容量足够；对“容量差 674”无能为力 | A（已生效） |
| 35B host-leg prefill / freeze | 不适用（§5） | C |

### 6.3 可移植的修复手段（按代价从低到高）

1. **提高 host arena 锁预算（env-only，首选验证）**：
   - `NINFER_HOST_ARENA_GIB=30`（或 31/32，逐步）→ `lock_budget` 变大，ask 不再被 29 GiB 截断；
     或显式 `NINFER_EXPERT_HOST_ARENA_MB=30720`（内部路径 `model_instance.cpp:1389-1391` 的 `exact_size`，
     但 guard 失败会直接报错，不如先 GIB）。
   - 同时必须满足：host guard `free phys − 12 GiB` 与 commit headroom（`host_arena_budget.h:204-231`）。
     即 free phys 至少 ≈ ask(30-31 GiB)+12 GiB ≈ 42-43 GiB；本机 clean 状态约 42-44 GiB，
     属于**贴边可行但需 live 停止、关后台、优先 `--wddm-evictable-budget` 的窗口**。
   - 观察日志：`[ctl] host arena capped: ... -> 29696 MiB` 应消失；`[host] static seats: <N> experts pinned`
     不再出现 `class 0 ... disabled`；有 WDDM shared pin cap 日志时再评估
     `NINFER_WDDM_SHARED_RESERVE_MIB`（不要先动）。
   - 风险：host RAM 更紧（12 GiB OS 余量、KV host context、LMCache）；WDDM shared budget；
     guard FATAL；增大 host arena 也提高 pin 时间/启动时长。
2. **budget 与 state 显存让位（env-only A/B）**：
   - 必设/默认化 `NINFER_BUDGET_EXPERT_MB=14800`（避免 WDDM；见 §7-P2）。
   - `--state-slots 1` 或 `NINFER_STATE_IMAGE_DEVICE_SLOTS=1`：C1 单 lane 不需要多份 StateImage，
     释放 device 显存可增加 expert pool seats → 减少 host 补集/ask。q4native 的 state=1 启动已验证该方向
     （round18 §9、§12；`model_instance.cpp:6627-6648` 仅对 262k/C≥4 设 1，Flash-Next 可显式设）。
     需先看启动 `[tier-plan] fixed=... state=...` 与 state image 大小，确认能释放 ≥~0.3-0.8 GiB。
   - `NINFER_KV_RESIDENCY_SLACK_MB=512`（仅当 `kv_host_residency_active`/tiered 时生效，`:8177-8178`）：
     可把 2 GiB auto slack 降为 0.5 GiB → 更多 pool；但会逼近 WDDM low，风险高，**只在已经解决
     29 GiB cap 后的对照臂尝试**，不建议默认。
3. **代码级：部分静态 seat / 仅文本层静态分区（推荐的正交修复）**：
   - 让 host static seat plan 只要求文本 144 banks 的补集；MTP 的 3 个 draft banks 不占永久 seat，
     走 dynamic window/artifact。实现点：
     - 在 `HostExpertBankDesc` 增加 `draft_block`/`static_excluded` 标志（由 `model_instance` 在构造 descs 时
       按 `parameters.mtp` 的 stream 设置；`draft_block_` 已存在）；
     - `plan_static_seats()`（`host_expert_residency.h:2906-2967`）与
       `enable_static_seats_from_scores()`（`:3552-3652`）统计 class_seats 时排除 draft banks；
       `rebuild_layout()` 的 demand/unseated（`:2791-2859`）同步，给 draft banks 留一小段 dynamic tail
       （例如每 class 64-256 席），必要时把同样数量的最冷文本 expert 不纳入静态 seat（partial plan，
       它们回退 artifact/动态窗口）。
     - 不变量：`pivot_partition()` 本就过滤 `draft_block()`（`expert_stream.cpp:4568-4575`），
       `host_leg_decode()` 对 draft_block 恒 false（`:4440`、`:4455-4458`），所以 MTP draft 不会进入
       永久 host-leg 表；只影响 host 容量统计与窗口。需要保证 `pivot_install()` 的
       `set.size()==seats` 断言（`:4524-4532`）仍成立（文本池 seats 与文本 host plan 补集相等）。
   - 预期：class0 的 15850 补集只需 15176 文本席即可通过，或只牺牲少量冷文本 expert；
     MTP k7 从 20.8-21.6 tok/s 进到 static host-leg 路径（q4native 同场景 static vs dynamic 的差距是
     65 vs 14 tok/s 量级；Flash-Next MTP 具体值需实测，乐观 50-80 tok/s，accept 预计维持 84.7%）。
   - 风险：partial plan 的 seat 数必须与 `seat_class_total_`/`used_dynamic_`、`hold_slots`、prefill
     re-arm 全部一致；最容易出错的是 `set.size()==seats` 与热集 replan 时的补集重算。改动集中在 1 个头文件 +
     model_instance descs 构造，host 单测可覆盖。
4. **代码级/工件级：把 `NINFER_MTP_RESIDENT_EXPERTS=2` 扩展到 GGML K-quant**：
   - 需要 `load/mtp.cpp`/`load.cpp` 对 q4_k/q5_k/q6_k 的 raw device binding（或新增 policy），
     以及 device resident MoE 对 K-quant bank 的 dispatch（GGML token 内核本身支持这些格式，但 MTP 走的是
     哪条 dispatch/是否有 grouped 依赖需确认）。
   - 收益同 q4native：draft banks 从 host 补集移除；同时“池几何被改变”需显式基线，task72 已记录其
     q4native 经验（`task72-mtp-resident-draft-experts.md:433-444`、`:448-462`）。
   - 风险/工作量：中-高；可能改变 draft 数值/接受率；需 PPL/24-id/accept 对照。**若 env-only 30-31 GiB 能解，
     不建议先做这个**。
5. **KV dtype 路线**：让 Flash-Next 的 rk4v4/fp8 MTP grouped attention 可用（`int8`/`fp8` 模板
   schedule/partials 修复）→ 回到 fp8 KV（host ask 27638），无需 30+ GiB host。属内核工程，高风险；
   作为长期备选，不在本轮建议。
6. **DFlash2**：不受 MTP seat 问题影响，但 v7 缺 DF2P pack resource（`draft.cpp:355`）；
   工件重建后 DFlash2 的 draft 专家是另一套 drafter 权重（BF16），不走 512-expert bank 的补集，
   因此不会遇到同一 seat 数问题；可作为 MTP 不可用时的高价值替代路径。**不要让 DFlash2 与 MTP 同时竞争
   host seat**（两套 spec 的补集都要算）。

### 6.4 MTP 验证命令（建议顺序）

```powershell
# 0) 确认 bf16 KV + k7 的失败基线（应看到 class 0 15176 < 15850 / static seats disabled）
$env:NINFER_EXPERT_PROFILE="R:\model\qwen3_8_flash_next_iq3xxs_full\expert-profile.bin"
$env:NINFER_BUDGET_EXPERT_MB="14800"
$env:NINFER_HOST_ARENA_GIB="30"     # 1) 先只抬 cap: 30 -> 31
# $env:NINFER_EXPERT_HOST_ARENA_MB="30720"  # 或显式
# $env:NINFER_STATE_IMAGE_DEVICE_SLOTS="1"  # 2) 若仍差, state 让位
# $env:NINFER_KV_RESIDENCY_SLACK_MB="512"   # 3) 最后手段, 仅 tiered 时生效, WDDM 风险
ninfer-serve.exe ... --max-concurrency 1 --max-context 8192 --controller-mode auto `
  --kv-dtype bf16 --spec mtp --draft-tokens 7 --wddm-evictable-budget

# 关注日志:
#   [ctl] host arena capped ...                (应消失/数值变大)
#   [ctl] host tier: mode=pinned ... grant=...   (grant 是否 >= ask)
#   [host] static host-leg feasible: complement=... <= host_slots=...
#   [host] static seats: <N> experts pinned ...  (应出现, 而非 "disabled, class 0")
#   [host] runtime static seats disabled -> ...  (请求期不应出现)
# 指标: decode tok/s、accept 计数（预期 94/111=84.7% 不变）、free VRAM（避免 <850）、host free（>=12GiB 余量）
```

若 `NINFER_HOST_ARENA_GIB=31` 仍出现 `class 0 ... disabled`，转向 §6.3.3 的代码修复或
`NINFER_STATE_IMAGE_DEVICE_SLOTS=1` 组合；不要直接设置 `NINFER_HOST_LEG_PREFILL` 或 `NINFER_MTP_RESIDENT_EXPERTS=2`
（后者会在 loader 报 “requires GGML Q8_0 routed expert banks”）。

---

## 7. 最值得移植的 5 项（排序）

### P1（最高）为 static host-leg 场景默认/启用 `NINFER_HOST_LEG_GRAPH=1`

- **预期收益（机制推断）**：消除 eager 48 层 GGML MoE 的 host 构造/提交 + 图外 PLE 优化 → `host_exposed`
  9.6ms → ~0.4-1.0ms；在 device_wait 5.5-5.8ms 不变的前提下 token ≈ 6.0-7.0ms，
  **无投机 C1 从 64.7-65.9 tok/s 提升到约 120-165 tok/s（最可能 140-160）**。
  q4native 的同类改动（host 1.02→0.33ms，稳态 131→145 tok/s）是同机制实测证据。
- **改动点（最小）**：`apply_family_decode_defaults` 的 Qwen4Exp+ggml 块（`model_instance.cpp:6827-6865` 附近）增加
  `set_env_default("NINFER_HOST_LEG_GRAPH", "1")`（仅在 `!q4x_dynamic_scene` 且 GGML banks 时），
  并处理 `NINFER_HOST_LEG_GRAPH_BATCH`（C>1 可选 = max_concurrency，参照 recipe `controller_recipe.h:610-611`）。
  或仅发布 env 方案，先不改代码。
- **相关文件**：`src/runtime/engine/model_instance.cpp`（family default / graph allowance）、
  `src/models/common/text_arch/program/program_impl.cpp:216-228`（现有门控，无需改即可被 env 打开）、
  `src/models/common/text_arch/program/graphs.cpp:333-355,807-842`（捕获验证/批量）、
  `src/models/common/text_arch/program/decode.cpp:845-851,1606-1647`（launch/ream）、
  `src/models/common/text_arch/execution/ffn.cpp:3361-3418,3759-3818`（resident_run 可捕获性）。
- **风险**：GGML 路径捕获失败（eager 安全回退）；当前无图→3s cooldown 切换为 60s（显式设 3000ms）；
  hot-set replan 触发的 recapture（§27 修复已入）；C>1 未测；需确认 `[graph] skipped/captured` 与数值一致。
- **验证**：§4.5（C1 fp8/14800，基线 vs `HOST_LEG_GRAPH=1`，`NINFER_GRAPH_TRACE=1`、`NINFER_TOKEN_PHASE=1`；
  greedy sha 对照；再看 C2/C4/C8 与 MTP 在 P4 后）。

### P2（最高，面向默认可用性）为 `qwen4exp-iq3` 增加 VRAM-aware expert budget / auto-safe tier

- **并发状态（审计时观察，2027-01-02 08:45）**：另一任务已在工作树新增
  `src/runtime/engine/expert_budget_default.h`，并在 `model_instance.cpp` 接入“按 artifact routed expert 字节 +
  device 总显存推导预算”的实现（未提交；family default 不再固定 19000）。方向与本项一致，
  验收请以该任务为准；下面是 HEAD 缺口证据与独立验收口径。
- **预期收益（实测支撑）**：默认 19000 在 24GB/64GB 上 → 请求期 free 395-670 < 850 → WDDM governor →
  static seats disabled → **14.0-14.6 tok/s**；自定义 14800 → pool 14408、static=1、无 pressure →
  **64.7-65.9 tok/s**（4.6×）。这是不依赖 P1 的默认收益；P1 叠加后进入 140+ 区间。
- **改动点**：在 `apply_family_decode_defaults` 的 Qwen4Exp+ggml（非 dynamic scene）默认值里，把 19000 改为
  按启动 free VRAM / 模型权重与 KV 需求推导的 tier（至少 C1/ctx8192/24GB 选 14800；可复用
  `controller_recipe_auto_safe_tier` 的阈值思路但目前它只认 Q4Native），或直接把 qwen4exp-iq3 的
  recipe 分支扩为带 EC/state 的变体 profile（`controller_recipe.h:556-573` 不再只发 3 项）。
  环境变量仍优先；`NINFER_FAMILY_DEFAULTS=0` 保留退出。
- **相关文件**：`src/runtime/engine/model_instance.cpp:7029`；`src/core/controller_recipe.h:143-190,556-573`；
  可选 `src/runtime/engine/tier_budget.h` 的阈值逻辑。
- **风险**：不同 GPU 显存/模型变体（vision、MTP、DFlash2、bf16 KV）下最优 EC 不同；需要按
  `--wddm-evictable-budget` 与 free 推导，避免把 14800 写死到 48GB 卡；降低 EC 会缩小 pool → host 补集增大
  （prefill 上传量增大，见 §5）；需在 4090 24GB 上用默认与显式 14800 对照，并检查 MTP/DFlash2 场景。
- **验证**：默认（无 EC env）vs `NINFER_BUDGET_EXPERT_MB=14800` 的 5×128 counting run；
  日志 `[tier-plan] ... weights=...`、`[wddm-governor] enter` 计数为 0、`[host] static seats` 保持 pinned；
  request-log `free` 最低点 >850 MiB；再在 C4/C8、MTP k7、DFlash2 上回归。

### P3 为 `qwen4exp-iq3` 默认 seed `expert-profile.bin` 并启用 32 KiB static geometry（或等价 auto-seed）

- **预期收益（实测/机制）**：
  - clean env 无 profile：`profile not found - dynamic placement`，`HOST_STATIC_SEATS` 不置位 →
    slot 对齐 128 KiB（`host_expert_residency.h:863-876`）→ host pin ask **29419 MiB** > allowance 26372 →
    FATAL（round18 §29）；同时没有静态 seat plan、heat 无法把热集变成静态 seat。
  - 有 profile（或仅 32 KiB `NINFER_HOST_STATIC_GEOMETRY=1`）：ask **26707 MiB**（−2.7 GiB），
    free phys 约 ≥38.9 GiB 即可过 guard（round18 实测 40225 MiB → allowance 27937 成功）；
    static seat plan/heat/全图捕获（P1 后）都可用。
  - 因此在 64GB 机器上这是 **clean-env 从 FATAL 到可启动**、以及默认吃到 static seats/heat 的关键。
- **改动点**：
  - 在 `apply_family_decode_defaults` 的 Qwen4Exp+ggml 块中，若 artifact 目录有 `expert-profile.bin`
    且未显式设 `NINFER_EXPERT_PROFILE`，将其作为默认 profile 注入（`set_env_default`），或至少在
    dynamic bootstrap 分支（`model_instance.cpp:7116-7137`）为 qwen4exp-iq3 设
    `NINFER_HOST_STATIC_GEOMETRY=1`（当前只在 PREFILL_HOST_FULL+q4native recipe 时设，Flash-Next 永远不满足）。
  - 注意 `NINFER_EXPERT_PROFILE` 的 env_locked 语义（`model_instance.cpp:7074-7082`）：默认 seed 不应让
    第二次调用把它误判为 operator lock；建议用 `set_env_default` 并在 selection 里记录 `policy/auto-seed`
    （参照 precision 的 auto-seed 逻辑 `:7224-7243`）。
- **相关文件**：`model_instance.cpp:2110-2236`（seat plan/profile）、`:7116-7137`、`:7273-7276`；
  `host_expert_residency.h:863-876`；`controller_recipe.h` 无需改。
- **风险**：shipped profile 是 144 banks ×512（v6 文本路由统计），对 v7 文本/新 prompt 分布可能不是最优；
  auto-seed 后 heat 仍会在 idle 以 8192 swaps 重排（round18 §29 coverage 可达 0.94-0.97），但首次请求
  前可能已用 v6 排序；若 profile 过时，coverage 可能低于动态 bootstrap 的自学习。需要 A/B：
  seed profile vs 不 seed（但后者在 64GB 上可能 FATAL）；是否把 MTP 的 3 banks 行扩展也放进默认（已自动复制
  最后一层）。另：free phys 低于 ~38.9 GiB 时仍会 guard FATAL，不能完全消除环境要求。
- **验证**：clean env（不设 profile）vs `NINFER_HOST_STATIC_GEOMETRY=1`（仅几何臂）vs
  `NINFER_EXPERT_PROFILE=...`（完整臂）；比较 `[ctl] host tier ... plan=`、`host pin ask`、
  `[host] static seat plan`、`[experts] host tier`、`[defaults] family=... profile=...`；
  记录启动是否成功与 free phys；再做 5×128 decode（期望与 P2 后同量级）。

### P4 解决 MTP bf16 的 host seat 容量（先 env：锁预算 29→30-31 GiB；代码：partial static seats）

- **预期收益（实测+机制）**：class0 缺 674 席；按工作树新头注释的 Flash-Next 单 expert bank window
  ≈450 MiB/512≈0.88 MiB 估算，674 席 ≈ **593 MiB**（不同 class/对齐下 0.5-0.8 GiB）。
  把被 29 GiB cap 截断的 ask 放开后
  `plan_static_seats` 可通过 → `static seats` 恢复 → MTP k7 从 window-cache 的 **20.8-21.6 tok/s**
  回到 static host-leg 路径。参照 q4native 同机 static vs dynamic 的 65 vs 14 tok/s 量级，
  Flash-Next MTP 乐观可达 **50-80 tok/s**（accept 84.7% 保持；未实测，按机制推断）。
- **改动点**：先 env-only：
  `NINFER_HOST_ARENA_GIB=30/31`（`model_instance.cpp:1318-1334`）或 `NINFER_EXPERT_HOST_ARENA_MB=...`
  （`:1389-1391`），前提是 host guard `free phys −12GiB` 与 commit 余量满足；
  叠加 `NINFER_BUDGET_EXPERT_MB=14800`（P2）；可选 `NINFER_STATE_IMAGE_DEVICE_SLOTS=1`。
  若 cap 放开后仍差（或物理内存不允许）→ 代码改 `host_expert_residency.h`（`plan_static_seats`/
  `enable_static_seats_from_scores`/`rebuild_layout`）支持排除 MTP draft banks 的部分静态 seat，
  `model_instance.cpp` 构造 descs 时打标；长期可扩展 `NINFER_MTP_RESIDENT_EXPERTS` 到 GGML K-quant。
- **相关文件**：`src/runtime/engine/model_instance.cpp:1287-1395,1973-2044,2103-2236`；
  `src/models/common/text_arch/execution/host_expert_residency.h:2745-2967,3547-3702`；
  `src/models/common/text_arch/execution/expert_stream.cpp:4439-4480,4565-4761`；
  可选 `src/models/common/text_arch/load/mtp.cpp:32-53`、`load.cpp:271-303`。
- **风险**：host RAM 更紧（64GB 需 free phys ≥42-43 GiB；guard FATAL）；WDDM pin cap；
  MTP draft 若走 dynamic 可能每层从 artifact/窗口取专家，速度/数值需核对；partial seat 破坏
  `set.size()==seats` 断言的风险；`NINFER_MTP_RESIDENT_EXPERTS=2` 对 K-quant 会 FATAL，不要盲设。
- **验证**：§6.4；记录 `[ctl] host arena capped` 消失、`[host] static seats: <N> pinned` 出现、
  `[wddm-governor]` 无 enter、accept 94/111 不变；A/B 各 3 次 2.5s 间隔 k7，并跑 24-id/PPL（若工件支持）。

### P5（长上下文/条件性）把 R4b compact index + EC ceiling 策略带到 Flash-Next 的 streamed QSA 场景

- **预期收益（q4native 实测/机制）**：在 max_context≥128k（auto）且 bf16 KV 的 Flash-Next 场景，
  `NINFER_QSA_INDEX_COMPACT_ROWS=1` 可把 index rows 按 active-lane bucket 缩减（C1 2 行 vs 16 行），
  q4native 同几何省 ~1.44 GiB（index 1650→206 MiB）并让 `compact+EC14500` 的 no-spec 从
  117 提到 127-130 tok/s（+10%）。对 Flash-Next，释放的 VRAM 可让 expert pool 增大/减少 host 补集，
  间接改善本审计的 host-bound/上传瓶颈；**但 C1/ctx8192 当前不启用 streamed QSA，所以对本轮 65 tok/s
  无直接收益**，只对长上下文路线有价值。
- **改动点**：默认仍应 opt-in；先验证 Flash-Next（12 full-attn vs q4native 10 QSA 层、bf16 KV）
  在 262k auto streamed 下的 `[qsa-stream] index_rows=2/16`、free、prefill/decode；
  若通过，再把“释放出的 index VRAM 转 EC”的 ceiling/S1 策略（round18 §12 提到 S1 ceiling 固定 baseline，
  不会自动把 compact 释放转 EC）扩展到 Qwen4Exp；相关：`src/models/common/text_arch/state/qsa_stream_runtime.*`、
  QSA compact index 实现（commit a30d8257d）、`model_instance.cpp` QSA 默认/EC 预算、
  `tools/console` 启动 env（仅当要默认暴露）。
- **风险**：compact 的 1M/C8×1M 门禁未跑；active shrink 跨 bucket/merged prefill 未完整验证；
  QSA 索引设备算子在 bucket 变化时的 index geometry epoch 会使 retained checkpoint/prefix 失效
  （round18 §11 观察到 burst 增加 ~0.6s）；Flash-Next 12 层 QSA 的 index 几何与 q4native 不同，
  不能直接照搬 slots/window 数字；bf16 KV 的 streamed QSA fork 还需确认 262k 下内存预算。
- **验证**：262k C1 state=1 bf16、`NINFER_QSA_STREAMED=1` 自动/显式，compact=0/1 两臂；
  看启动 `[qsa-stream] index_total_mib`、`[tier-plan]`、短/长 prefill 与 decode、WDDM enter=0；
  再跑 C8 grow/shrink 与 1M smoke（仅 host 单测不替代 GPU 门禁）。

> 未列入前 5 但值得记录的低优先项：
> - 工作流/P1 配套：`NINFER_EXPERT_PROFILE_ADAPTIVE_COOLDOWN_MS=3000`（有图后否则默认 60s）；
> - `NINFER_HOST_LEG_GRAPH_BATCH` 扩到 C2-C8（需先测多 lane 的 host-leg 宽路由 PCIe 命中）；
> - `NINFER_HOST_LEG_LAYER_GRAPH=1`（有整步图后 +1-2%，可省）；
> - `NINFER_CPU_SPLIT_FAST=1`（仅当 `[spl]` 显示 prefill CPU half 显著）；
> - `NINFER_GGML_GROUPED_IQINT8=1` 仅研究（非逐位、+2-4%）。

---

## 8. Flash-Next 当前实际生效的默认 vs Qwen4（缺什么）

| 能力 | Qwen4 q4native（对照） | Flash-Next v7 full（当前） | 差距影响 |
|---|---|---|---|
| family schema | Qwen4_35B（GGML/precision 或 q4native） | Qwen4Exp（GGML IQ3） | 同族不同变体；Qwen4Exp 有 PLE/HC/2560 |
| unified controller recipe | q4native 默认 ON，含全部调优（`controller_recipe.h:576-663`） | **不适用**：默认 gate 排除、显式 gate=1 仅 3 项（`:143-147,556-573`） | 无 HOST_LEG_GRAPH、MTP resident、auto-safe EC、state slots 等 |
| expert budget | auto-safe EC 14000/12800/14900（按 free/档位） | 固定 19000（`model_instance.cpp:7029`） | 24GB 上 WDDM → 14 tok/s |
| host arena | recipe 显式 19000 MiB（`controller_recipe.h:604`） | 无显式；mapped-alias 29 GiB cap（`:1318-1334`） | bf16 MTP 被 cap 截断 → seat 不足 |
| MTP draft experts | `MTP_RESIDENT_EXPERTS=2`（Q8_0 device-resident，864 MiB 量级） | 无（recipe 不下发；loader 只支持 Q8_0） | 补集更大，bf16 下 static seats 失败 |
| host-leg decode graph | recipe 下发 `HOST_LEG_GRAPH=1`，BATCH=c（`:610-611`） | 无 → ProgramImpl 关闭图（`program_impl.cpp:216-228`） | 65 tok/s（host 9.6ms） |
| host-leg prefill | recipe 下发 `PREFILL_HOST_FULL/ALIAS`、`SEAT_PRESERVE`、`HOST_FREEZE`、GGML grouped MMA16（`:603-618`） | **有意不下发**（family gate 仅 Qwen4_35B，`model_instance.cpp:6912-6913`） | Flash-Next 打开反而 0.39k；不能移植 |
| prefill fast set/skip host fill/ensure skip resid | precision 等有通用值？q4native recipe 也带（`:613-615`） | family defaults 已置（`:6858-6864`，仅 Qwen4Exp+ggml） | **已对齐**（+25% 已领取） |
| static placement + mapped host + full pin | recipe/静态变体 | family defaults 已置（`:6823-6838`） | A |
| heat policy / swap 8192 / cooldown | recipe 默认不注入，但通用 ON | 同（`:7067-7095`） | A；有图后 cooldown 变 60s 需注意 |
| profile seed | q4native 默认 dynamic bootstrap + 运行时学习（宿主几何 19 GiB 配方，容量足够） | qwen4exp-iq3 默认 dynamic bootstrap，无 32 KiB 几何；需显式 profile | clean env FATAL；默认无 static seats |
| state image / QSA auto-safe | recipe 下发 state slots/QSA；C8 C1-C8 profile | 仅通用 auto（C1/8k 不管）；qwen4exp explicit recipe 只 auto-safe=1 + QSA slots 32768 | 长上下文/多 lane 无调优 |
| KV dtype | q4native MTP k7 rk4v4 可用；fp8 可用 | fp8 仅 no-spec；rk4v4/fp8 spec 失败 → bf16 | MTP 触发 bf16 → host ask+2 GiB → seats |
| DFlash2 | pack graph 默认；Tree16 默认 off；工件有 pack resource | pack graph 默认已置；**工件缺 DF2P pack resource** | DFlash2 不可用（工件问题） |
| token kernels | q4native `MOE_TOKEN_FAST/TIGHT/...` | GGML IQ3 token/grouped；IQINT8 opt-in 非逐位 | >130 之后需 IQ3 内核级优化 |
| QSA compact R4b / R4a / dummy-KV | opt-in compact；R4a 拒绝；dummy-KV 192MiB 对 streamed 小 state | 同代码但对 ctx8192 不触发；无 Flash-Next GPU 验证 | 长上下文机会 |

---

## 9. 明确不建议/不能直接搬的项目（负结果/不兼容）

1. `NINFER_HOST_LEG_PREFILL=1`（Flash-Next）：4K prefill 2.0k→0.39k；host freeze 饿死 seats
   （`model_instance.cpp:6905-6911`；`expert_stream.cpp:4460-4473`；`ffn.cpp:3670-3684`）。
2. `NINFER_PREFILL_HOST_FULL` / `PREFILL_HOST_ALIAS` / `PREFILL_SEGMENTED`：host 装不下 67.5 GiB 补集。
3. `NINFER_MTP_RESIDENT_EXPERTS=2`：loader 要求 GGML Q8_0，v7 MTP 是 q4/q5/q6；会 FATAL。
4. `NINFER_VERIFY_HOST_LEG=1`：宽 verify 经 host alias 的 PCIe 读取比 CPU-half/eager 慢 2-3×
   （three-tier §21；round18 §8 宽 verify host 提交虽少但 GPU 慢）。
5. `NINFER_GGML_GROUPED_IQ/_MMA16/_RT` 用于 Flash-Next（IQ）：K-quant grouped 默认路径不支持 IQ；
   IQ 需要 `_IQ` 且实测更慢 9-15%；`_IQINT8` 非逐位且端到端噪声内。
6. `NINFER_SEAT_PRESERVE`：Flash-Next legacy static seats 不 disarm，无作用点。
7. Round16 `refresh_split_placement` fast path：只在 graph-doorbell 下调用，Flash-Next 不进入。
8. q4native state/token/QSA recipe（`MOE_TOKEN_FAST`、`TIGHT`、`HL_PIN_INCREMENTAL` 等）直接照搬：
   q4native token kernel 专属；`HL_PIN_INCREMENTAL` 只在长上下文 streamed QSA host-tier 有意义。
9. R4a mapped-host QSA index：q4native 长上下文 prefill −35%；Flash-Next 同样不要。
10. Tree-16 默认启用：当前代码默认 off（`dflash2_tree16.h:74`）；DFlash2 工件缺 pack，且 Tree-16 在
    round10 因短 prompt 成本回退过；若 DFlash2 修复后要试，按 opt-in + EV/trim 门禁。
11. 把 `NINFER_HOST_ARENA_GIB` 无脑开到 >32 GiB：host guard（free−12 GiB）与 WDDM shared budget
    会 FATAL 或让桌面/其他进程饥饿；只在 clean 42-44 GiB、并观察 guard/capped 日志时小步试。

---

## 10. 复现/验证矩阵（只列计划，不执行）

| 目的 | 臂 | 关键 env/参数 | 预期/判据 |
|---|---|---|---|
| decode 基线 | round18 同款 | profile + `BUDGET_EXPERT_MB=14800`（fp8，C1/8k，spec none） | 65 tok/s、host 9.6ms、static=1、无 WDDM |
| **P1 图** | 基线 + `HOST_LEG_GRAPH=1` | `GRAPH_TRACE=1 TOKEN_PHASE=1 ADAPTIVE_COOLDOWN_MS=3000` | `[graph] ordinary family captured`/`[hl-graph] ... rearm=0`；host <1.5ms；greedy sha 一致；目标 ≥120-160 tok/s |
| P1 回退 | 去掉 HOST_LEG_GRAPH | — | 恢复 65 tok/s 基线；无残留图/崩溃 |
| **P2 EC** | 默认（无 EC env）vs 14800/14000 | 同基线 | 默认 14 tok/s（WDDM/static disabled）vs 14800 65；确认 free 最低 >850 |
| **P3 profile/几何** | clean（无 profile）vs `HOST_STATIC_GEOMETRY=1` vs 显式 profile | 记录 free phys | 无 profile FATAL（29419>allowance）；几何 26707；profile+static seats 成功（需 free≈40.2 GiB） |
| **P4 MTP** | bf16 k7 + 基线 EC14800 vs +`HOST_ARENA_GIB=30/31` | `--kv-dtype bf16 --spec mtp --draft-tokens 7` | `host arena capped` 消失、`static seats ... pinned` 出现、`class 0` 不再 disabled；decode 从 20.8 提升；accept 94/111 保持 |
| P4 代码臂 | partial static seats / MTP K-quant resident | 单独任务、host 单测 + GPU 门禁 | 文本 static seat 完整、draft 走动态不饿死；24-id/PPL/accept 对照 |
| **P5 QSA** | 262k C1 state1 bf16 compact=0 vs 1 | `QSA_INDEX_COMPACT_ROWS=1`、`QSA_STREAMED` auto | index 1650→~206 MiB 量级、free 增加、prefill/decode 不退化；再测 C8 grow/shrink |
| prefill 诊断 | 基线 + `ENSURE_SPLIT=1` | 3800/1150 token fox prompt | `[spl] upload`/fill/install 占比验证 §5.2 的 PCIe 估算；若 upload 主导，确认只走内核工程 |
| 数值门禁 | 所有 decode 臂 | greedy sha/PPL、24-id、MTP accept 计数 | 与基线逐位一致（MTP 接受数字不变）；PPL 同 |

---

## 11. 未验证 / 残余风险

- 本审计**未运行 GPU/live/构建**；所有“预期收益”除引用 round18/17 实测外，均为基于代码与已测量数值的
  机制推断，需按 §10 验证。
- Flash-Next 从 `NINFER_HOST_LEG_GRAPH=1` 到整步图捕获尚未跑过；最大技术不确定性是 GGML IQ3
  `launch_routed_swiglu` 录制到 CUDA graph 的可行性/内存（默认 eager 可回退；graph_allowance 已计价）。
- §4.3 的 host 拆分（PLE vs 48 层 GGML launch）未实测；建议先跑 `NINFER_TOKEN_PHASE=1` 得到 outside/ple/launch/sync，
  再决定是否还需 PLE 专项（`NINFER_WINDOW_GRAPH` 已置，但 ProgramImpl 条件需 P1 同时打开才能走 staged PLE）。
- prefill 的 57 GiB 估算是量级推断，未用 `[spl] upload bytes`/Nsight 实测；`[spl]` 需开 `ENSURE_SPLIT=1`。
- v7 MTP 的格式（q4/q5/q6 组）来自转换历史文档；若实际 artifact 的 MTP banks 是 Q8_0，则
  `NINFER_MTP_RESIDENT_EXPERTS=2` 可能可直接试，但会先被 recipe/格式门控；**上机前用 artifact metadata/loader
  日志确认**，不要盲设。`NINFER_MTP_RESIDENT_EXPERTS=2` 还会改变池几何（task72），需要基线锚定。
- MTP bf16 的 29696 MiB cap 解释与 class0 674 席缺口在数值上高度吻合，但未拿到当时完整
  `[ctl] host tier`/`[host]` 行；若 P4 env 放开 cap 仍不足，转 partial seat / state-slot 让位。
- Flash-Next 的 ctx8192 口径未触发 streamed QSA、R4b、dummy-KV 规则；P5 只对 ≥128k 长上下文有意义，
  不能把 q4native 的 262k 数字外推到 Flash-Next。
- 64GB 机器的 host guard 是硬限制：P3/P4 都需要 clean free phys 约 39-43 GiB；若 live/其他服务占用内存，
  只能降低 host pin/动态模式或走代码级部分 seat，不能绕过 guard（也不应绕过）。
- DFlash2 需另一队友修复工件缺 DF2P pack resource；修复后应重新评估 DFlash2 与 MTP 的 host seat 竞争。

---

## 附录 A：关键门控索引（file:line）

- family/variant：`src/models/registry.h:26`；`src/models/qwen3_8_flash/family.h:7-16`；
  `src/core/controller_recipe.h:62-92`。
- family defaults：`src/runtime/engine/model_instance.cpp:6682-6702`（入口/family）、
  `6807-6826`（static placement/tier alias）、`6827-6865`（Qwen4Exp 块、prefill fast set、skip host fill、host full pin）、
  `6866-6890`（upload turns/stage/lease/row block）、`6905-6935`（host-leg prefill 仅 35B）、
  `6936`（window graph）、`6945-7026`（`!ggml` 的并发/overcommit/QSA/state 默认）、
  `7029`（EC 19000）、`7036-7046`（headroom）、`7067-7095`（hot-set）、`7116-7137`（dynamic bootstrap）、
  `7273-7276`（profile→HOST_STATIC_SEATS）。
- graph 实际开关：`src/models/common/text_arch/program/program_impl.cpp:49-55,216-228,929-935`；
  `src/runtime/engine/model_instance.cpp:9175-9177,9235-9269`；
  `src/models/common/text_arch/program/graphs.cpp:329-355,786-842`；
  `src/models/common/text_arch/program/decode.cpp:845-851,909-950,1237-1261,1543-1647`。
- host 预算：`src/runtime/engine/model_instance.cpp:1287-1335`（29 GiB cap）、`1385-1391`（explicit arena）、
  `1473-1586`（host guard/pin 决策）；`src/runtime/engine/host_arena_budget.h:204-231,402-414`。
- seat 计划/容量：`src/models/common/text_arch/execution/host_expert_residency.h:2745-2859`（class/layout）、
  `2906-2967`（plan_static_seats）、`3547-3702`（runtime enable/disable/replan）、`863-876`（slot 对齐）。
- host-leg 形式/prefill：`src/models/common/text_arch/execution/expert_stream.cpp:4399-4480`（host_leg_decode）、
  `4565-4761`（pivot）、`5354-5373`（legacy seats）、`5460-5553`（wide prefill/seat window）、
  `6128-6610`（fast set）、`6880-6919`（host fill skip）。
- MoE 执行：`src/models/common/text_arch/execution/ffn.cpp:3325-3418`（resident/host-leg 分支）、
  `3524-3563`（verify device placement）、`3676-3684`（static_partition）、`3759-3818`（resident_run）；
  `src/ops/moe/ggml/ggml_experts.cu:4252-4284`（IQINT8/grouped 入口）、`4337-4369`（row-block/table 计划）。
- recipe：`src/core/controller_recipe.h:143-147`（gate）、`150-190`（auto-safe 仅 Q4Native）、
  `556-573`（qwen4exp 早退）、`576-663`（q4native flags，含 `HOST_LEG_GRAPH`/`MTP_RESIDENT_EXPERTS`/`PREFILL_HOST_FULL`）。
- heat：`src/core/expert_heat_policy.h:30-52,143-165,228-270`；`src/runtime/engine/model_instance.cpp:4127-4133,5270`。
- MTP/DFlash2：`src/models/common/text_arch/load.cpp:271-303`；`load/mtp.cpp:32-53`；
  `src/ops/softmax_attention/dense/causal_cache/int8/template_launch.cuh:86`；
  `fp8/template_launch.cuh:23`；`src/models/common/text_arch/execution/draft.cpp:355`；
  `src/ops/dflash2/dflash2_tree16.h:74`；`model_instance.cpp:6881-6883`。
- QSA/KV：`src/runtime/engine/model_instance.cpp:6465-6580`（auto profile）、`6484-6487`（bf16/rk4v4 only）、
  `6630-6679`（KV auto lane）；`src/models/qwen3_8_flash/execution/qsa_layer.cpp:1101`（HL pin incremental）；
  `src/core/controller_recipe.h:596`（recipe flag）。
- 文档：round18 §29（Flash-Next 实测）、§14/§25/§26/§27（host 图/launch/recapture）、§28（HC 负结果）；
  round17 §2/§3/§8/§9（WDDM/retained/host reserve）；three-tier §10/§11/§12/§17-§24（QSA/DFlash2/Tree16/state）；
  `qwen4-a3b-release-notes.md:1451`（Qwen4Exp +25% prefill）、`:1614-1616`/`:1818-1820`（IQINT8）；
  `qwen4-qsa-sparse-gqa-occupancy-redesign.md:10228`（IQ grouped 更慢）、`:10683-10705`（IQINT8 实测）；
  `qwen4exp-native-artifact-full.md:28,54`（profile/MTP 格式）；`task72-mtp-resident-draft-experts.md:448-462`（MTP resident Q8_0）。

*（本文件为唯一改动；未触碰 `src/`、构建、release、live。）*
