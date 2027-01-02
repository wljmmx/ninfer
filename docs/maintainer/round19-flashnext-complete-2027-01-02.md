# Round 19：Flash-Next v7 full 完整工件重建、按模型预算、调度优化复核与正式测试

日期：2027-01-02（Asia/Hong_Kong）。工作树：`H:\TeleAgentWorks\perf-regress`（从 `e32690a29` 起）。
被测模型：Qwen3.8-Flash-Next GSQ-RCO（2560×320，48 层 = 36 GDN + 12 full-attn，512 路由专家 IQ3_XXS GGML，
含 vision / MTP / DFlash2，248320 词表；工件 73.84GiB）。机器：RTX 4090 24GB（sm_89）+ 64GB RAM。

## 1. 工件重建（v7 full 补齐 DFlash2 / 视觉 / proposal）

- **最终工件**：`R:\model\qwen3_8_flash_next_iq3xxs_full\qwen3_8_flash_next_iq3xxs_v7_full.ninfer`
  （主文件 29.824GiB；`part-0001` 13.261GiB、`part-0002` 29.268GiB、`part-0003` 1.488GiB；合计
  **73.840GiB**）。旧 v7 full（73.09GiB，参数式 DFlash2 + 旧 vision 配置）整体移到
  `...\qwen3_8_flash_next_iq3xxs_full\_backup_v7_full_original_20270102\` 保留，文件名/分片未改。
- **重建方式**：`C:\Python314\python.exe tools\qwen4exp\convert_gguf_to_ninfer.py`，text 用
  `R:\model\qwen4exp\IQ3_XXS\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-0000{1,2}-of-00002.gguf`，
  `--config-from/--resources-from/--uses-from/--copy-components-from` 指向旧 v7 full 备份，
  `--copy-components mtp`，`--dflash2-pack R:\model\qwen4exp\qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack`，
  `--dflash2-config .temp\flashnext-dflash2-config.json`（从旧工件 dflash2 config 原样提取），
  `--vision-mmproj R:\model\qwen4exp\IQ3_XXS\mmproj-Qwen3.8-Flash-Next-BF16.gguf`，`--shard-gb 30 --verify`。
  日志：`.temp\flashnext_v7_full_final.log`（`objects=1466 payload=73.84 GiB files=4`；
  `verify: 387 sampled objects ..., 0 mismatched, 786 transformed objects not sampled`；EXIT=0）。
- **组件结果**（header JSON 校验，见 `.temp\flashnext_v7_full_rebuild_verify.txt` 旧名验证记录，最终件同构）：
  - `text`：与旧件 config/1091 tensor（id/shape/format/bytes/offset）相同；新增
    `proposal={"domain":"full"}` 与 `proposal.head` `[248320,2560] q4_g64_fp16`（322.1MiB，`row_split_k128_v1`）。
  - `mtp`：`qwen4_exp_mtp`，32 个对象/34 bindings/25 uses，与旧件逐值相同（MTP k7 仍 accept 94/111=84.7%）。
  - `vision`：`model_type=qwen4_vision`（17 成员，无 `deepstack_visual_indexes`/`hidden_act`），depth 27、
    hidden 1152、inter 4304、heads 16、out_hidden 2560；333 个 tensor 对象（283,172,768 B，与旧 vision 总字节相同）；
    resources = `mmproj`（raw mmproj GGUF，**907,543,008 B**，sha 与源文件一致）+ preprocessor/video
    preprocessor 两份 JSON（复用旧件同 sha）。旧件 vision 因把 `deepstack_visual_indexes`/`hidden_act`
    写进 config 且 from v5_e2，`--vision` 启动 FATAL；本次由 mmproj 重新展开后配置合法。
  - `dflash2`：保留旧 config 13 字段（无 `is_causal`/`attention_mode`，Flash-Next tap 为层完成输出），
    新增 `pack_config`（hidden 2560、layers 5、heads 32/8、head_dim 128、inter 7680、window 2048、
    rope_theta 10000、eps 1e-6、block 8、conv_group 16、conv_kernel 2、mask_token 248077、rank 256、
    top_k 16、taps 5,15,25,35,45、vocab 248320）；resources 仅 `pack` =
    `resource/dflash2/pack`（**339,694,592 B**，sha 与源 pack 一致）；0 个 dflash2 tensor/binding（pack-native）。
  - `uses`：共 **1206**（text 1014 / mtp 25 / vision 165 / proposal 2；没有 dflash2/* parameter，
    `proposal/head <- mtp/final_hidden` 与 `<- dflash2/final_hidden` 均在；`text/output_head <- mtp/final_hidden` 保留）。
    与 q4native pack-native 终件同构。`tools/artifact/reader.py` schema 校验通过。
- **转换器修复**（`tools/qwen4exp/convert_gguf_to_ninfer.py`，未提交前已 py_compile）：
  1) `--resources-from` 改为按 resource 名补齐：已由 `--vision-mmproj`/`--dflash2-pack` 安装且对象存在的
     mmproj/pack 不被引用件覆盖；text 资源仍整体复制；vision 额外保留旧的 preprocessor JSON（sha 同旧件）。
  2) pack-native（有 dflash2 组件但无 dflash2/* binding）时，过滤引用 uses 中 parameter 首段为 dflash2
     或 input 首段为 dflash2 的非 proposal 条目（proposal uses 由 `build_proposal_head` 生成）。
  3) `filter_uses` 按 `(parameter,input)` 去重：vision 新生成 165 条与引用 165 条同名，不去重会得到 330 条
     并触发 `src/artifact/schema.cpp:337` 的 `duplicate Use`。
- **引擎 q8 shape 补齐**（vision 加载必需，通用几何，非模型特判）：Flash-Next vision merger fc2 是
  `q8_g32_fp16 [2560,4608]`（out_hidden=2560），原 `kShapes` 只有 `[2048,4608]` 与 `[4608,4608]`，
  启动报 `q8 linear: unsupported shape n=2560 k=4608 t=1`。新增
  `src/ops/linear/q8/shapes/n2560_k4608.cpp`（与 n2048_k4608 同一 T 选择：≤14 或 ≤32 且 4 倍数→simt_r8_t4，
  ≤871→mma_r32_t128，其余→mma_r64_t128），并在 `q8_shapes.h`、`q8_dispatch.cpp`、`sources.cmake` 登记。
  `build-win` 增量构建 exit 0；二进制 2027-01-02 08:40 起可用。

## 2. 按模型推导专家预算（去掉写死 19000）

- 用户要求“不同模型应有不同预算，不要写死 19000”。新增纯算术头
  `src/runtime/engine/expert_budget_default.h`，`model_instance.cpp` 的 `apply_family_decode_defaults`
  不再写死 `NINFER_BUDGET_EXPERT_MB=19000`，改为由 artifact 真实 routed-expert 字节与 geometry 推导：
  - 事实：`expert_bytes` = text 组件 `text/layers/*/moe/experts/{gate,up,down}` whole-object binding
    对象字节总和；`slot_bytes` = 最大单 expert 槽字节；`window_bytes = slot_bytes × experts_per_bank`。
  - **可全常驻**（`expert_bytes + startup_headroom + 1300MiB steady band + one window ≤ device total`）：
    `budget = min(ceil_to_GiB(expert_bytes), floor_MiB(device_total − startup_headroom − 1300MiB))`。
  - **无法全常驻**：在 `attach_expert_cache()` 用实测事实解析：
    `device_fit_pool = max(0, free_after_weights − kv_reserve − startup_planning_headroom)`；
    `budget = device_fit_pool − 2 × window_bytes`（向下取整 MiB）。两个 expert window 作为 prefill
    staging / graph capture / WDDM 余量；既有 1300MiB 带、WDDM low 850/high 1100、startup headroom 未改。
  - 显式 `NINFER_BUDGET_EXPERT_MB`、`NINFER_EXPERT_CACHE_MB`、`--expert-cache` 等仍最高优先；
    `NINFER_FAMILY_DEFAULTS=0` 仍退出；per-expert/native e2 early-return 路径不进入本默认。
  - family 日志改为打印实际值/原因（不再写死 19000 文本）；`tests/runtime/test_expert_budget_default.cpp`
    覆盖两种模型事实、fit 边界、GiB 取整、2-window 余量、极小显存、空 facts；已登记
    `tests/cmake/RuntimeTests.cmake`，`ninfer_expert_budget_default_test` 通过（`expert budget default: ok`）。
- 实测推导值（本机 24GiB 设备）：
  - Qwen4-35B q4native：routed 17,600MiB、window 168MiB → fit → **ask 18,432MiB**（旧 19000）；
    clean env（无 recipe/profile）实测 `[defaults] ... expert budget 18432 MiB (derived: routed experts 17600 MiB fit ...)`，
    achieved pool 17491.5MiB；q4native 262k recipe/live 走显式 `NINFER_EXPERT_CACHE_MB`，行为不变。
  - Flash-Next v7 full：routed 40,925MiB、window 450MiB → 不 fit → 运行期 `device-fit pool − 900MiB`：
    - 无投机 fp8 C1 ctx8192：**14771MiB** → achieved pool **14407.68MiB**、static seats **47904 pinned**、无 WDDM pressure；
    - DFlash2 d5 bf16：**14145MiB** → pool 13957.6MiB、static seats **48707 pinned**；
    - MTP k7 bf16：**14833MiB** → pool 14322.75MiB，但 host ask 被 29GiB mapped-alias cap 截到 29696MiB，
      class0 15176 < 15850 → static seats disabled（见 §4）；
    - C8 fp8（配置并发 8）：**11689MiB** → pool 11256.16MiB，host payload 30895MiB 被截到 29696MiB，
      class0 17879 < 18600 → static seats disabled（见 §4）；
    - PPL 场景：15841MiB（static seats 45492）。
- 另一项默认可用性修复：在 profile 选择逻辑中，`qwen4exp-iq3` 变体若 artifact 旁存在 shipped
  `expert-profile.bin`（且未显式设 `NINFER_EXPERT_PROFILE`/policy），跳过原先的 dynamic bootstrap 分支，
  走 shipped profile（`policy=auto`、`phase=profiled`、adaptive heat 仍启用）；q4native/precision 的
  dynamic bootstrap 不变。效果：clean env（无任何 `NINFER_*`）在 64GB 机上不再因 dynamic 128KiB 对齐的
  host pin ask 29419MiB > guard allowance FATAL，默认即 static seats + heat policy。日志：
  `[defaults] ... profile R:\model\qwen3_8_flash_next_iq3xxs_full\expert-profile.bin`；
  显式 `NINFER_EXPERT_PROFILE` 仍优先。

## 3. Qwen4 调度流程整体优化复核（详见 round19-flashnext-scheduling-audit-2027-01-02.md）

- 复核范围：Round 1–18 的调度/执行/内存/投机/捕获优化（family defaults、unified controller recipe、
  static placement/heat、mapped host tier、upload turns/arena lease、WDDM governor、prefill fast set/
  skip host fill/ensure skip resid、graphs/capture、MTP/DFlash2、R4b compact index 等）。
- **已通用生效于 Flash-Next**（family defaults，`model_instance.cpp:6817-6890`）：static placement、
  mapped host tier alias、HOST_FULL_PIN、legacy static seats、ENSURE_SKIP_RESID、PREFILL_FAST_SET(_STATIC)、
  PREFILL_SKIP_HOST_FILL、UPLOAD_TURNS=8、UPLOAD_STAGE、EXPERT_LAYER_WINDOW、UPLOAD_ARENA_LEASE、
  MOE_ROW_BLOCK=64、window graph（但在 static seats 下不生效）、WDDM governor、upload async/staging 等。
- **被门控排除 / 不适用**：unified controller recipe（默认仅 Q4Native；qwen4exp 仅 3 项）、
  host-leg prefill 配方（`NINFER_HOST_LEG_PREFILL` + FREEZE + GGML_GROUPED_MMA16，Qwen4-35B 专属；
  Flash-Next 实测 4K prefill 2.0k→0.39k，禁开）、`PREFILL_HOST_FULL/ALIAS`、`SEAT_PRESERVE`、
  `MTP_RESIDENT_EXPERTS=2`（loader 仅 Q8_0；v7 MTP 为 q4/q5/q6，会 FATAL）、verify host-leg、
  GGML_GROUPED_IQ/MMA16 默认、IQINT8 默认（非逐位）、R4a、R4b（长上下文且默认 opt-in）。
- **重点实测（host-leg graph，P1 假设）**：审计预期给 static host-leg 开 `NINFER_HOST_LEG_GRAPH=1`
  可把 host 9.6ms 消掉、decode 到 140–160；实测（release 新构建 + 旧/新同文本工件，无投机 fp8 C1，
  budget 14800 或清洁默认 14771，profile）：
  - 仅 `HOST_LEG_GRAPH=1`（3×128）：req#3–4 decode **58.1 / 57.6 tok/s**；host_exposed 9.67→**0.32ms/token**，
    但 device_wait 5.5→**16.9–17.1ms/token**，净更慢（日志 `[hl-graph] resident host-leg decode launch: lanes=1 ...`，
    `[graph] capture exceeded the planned allowance by 4.3 MiB`）。
  - 加 `CPU_DOORBELL=1 CPU_DOORBELL_GRAPH=1`（5×128，默认 cooldown）：req#3–5 **62.1 / 62.2 / 62.0 tok/s**；
    host 0.30–0.32ms，device_wait **15.8–16.0ms**；prefix cache 在第 3 请求起恢复为 checkpoint 90.3%。
  - 原因：Flash-Next 是 GGML IQ3 主机补集（65% 专家在 host）；整步图只是把 CPU 启动/构造换成图回放，
    GPU 直接从映射主机内存读取这 65% 专家使 device 等待升到 ~16ms；eager 的 host 9.6ms + device 5.5ms
    ≈15.2ms 反而更短。**结论：不采用 host-leg graph 为 Flash-Next 默认**（审计 P1 预期被实测否定）。
  - Round 16 `refresh_split_placement` fast path 只在 `graph_doorbell_on` 路径调用，Flash-Next eager 从未进入；
    Round 16 getenv hoist 通用已生效（µs 级）。
- **prefill**：1.42k tok/s @4052 冷 prompt（本轮实测）仍为 upload/PCIe 主导；family fast-set/skip-host-fill
  (+25%) 已生效；无安全开关可再开；IQ3 专用 host-leg/grouped 新内核是后续方向。
- **MTP / C8 的 host 容量**：根因是 mapped-alias 的 `lock_budget = 29GiB`（`model_instance.cpp:1365`，
  Strata Windows 默认）把 host pin ask 截到 29696MiB。显式 operator env `NINFER_HOST_ARENA_GIB=31`
  把 lock 提到 31GiB（pin ask 31017/30895MiB；需 pin 时 free phys ≥ ~43.3GiB 过 host guard）：
  - MTP k7 bf16（清洁默认预算 + `NINFER_HOST_ARENA_GIB=31`）：static seats **51586 pinned**，
    req#2–3 decode **38.8 / 46.3 tok/s**，accept **92/115=80.0% / 94/109=86.2%**（默认 cap 下 23.5/23.6，
    accept 94/111=84.7%，window cache）。提升 ~2×，但仍低于无投机 65 tok/s（每轮 8 列 verify 的 host 代价）。
  - C8 配置 fp8（单请求顺序，`NINFER_HOST_ARENA_GIB=31`）：static seats **53559 pinned**，
    req#2–3 **48.1 / 54.3 tok/s**（默认 cap 下 class0 17879<18600 → window cache，**13.2 tok/s**）。
  - 8 路真正并发 C8（每轮 8 个并发 128-token 请求）：默认 cap 稳态 round1 **52.79 tok/s aggregate**
    （round0 冷 8.37）；`NINFER_HOST_ARENA_GIB=31` 稳态 **64.48 tok/s aggregate**（round0 冷 13.86）。
  - 未改动 29GiB 默认（保留既有无改动内存/WDDM 预留标准）；是否把按模型/按场景的 host arena 默认也
    “按模型推导”留给下一轮决策（当前只作为显式 operator env，已验证需要 ≥~43.3GiB pin 时空闲物理内存）。

## 4. 正式完整测试结果（新工件标准路径 + 新构建；clean env，无任何 `NINFER_*` 显式覆盖）

构建：`H:\repo-current\build-win`（Release，ninja），serve/ninfer/perplexity/bench 全链路构建 exit 0。
serve 参数（除注明外）：隔离端口 11439，`--kv-dtype fp8 --max-context 8192 --prefill-chunk 4096
--controller-mode auto --kv-capacity auto --kv-residency-slack-mib auto --kv-evict auto
--wddm-evictable-budget --preserve-thinking --max-pending-requests 16`；请求计数 prompt 72 tokens，
128 output tokens，请求间隔 2.5s；每次全新 serve。

| 测试 | 配置 | 结果 |
|---|---|---|
| 无投机 C1（5×128，`--vision`） | fp8，清洁默认 | req#1 15.2（启动/热集）、req#2 53.4、req#3–5 **65.6 / 65.0 / 65.6 tok/s**；稳态 request-log **device_wait 5.40–5.54ms + host_exposed 9.81–9.86ms ≈15.3ms/token**（host 仍主导）；日志 `[defaults] expert budget: 14771 MiB (...)`、`[host] static seats: 47904 experts pinned...`、无 `wddm-governor enter`；输出计数 1..N 正确 |
| 无投机 C8 配置（max-concurrency 8，单请求顺序 3–5×128，`--vision`） | fp8，清洁默认 | static seats disabled（class0 17879<18600）→ window cache；**13.2 tok/s** 稳态；request-log dev 0.55ms + host 75ms/token |
| 无投机 C8 配置 + `NINFER_HOST_ARENA_GIB=31`（同上） | fp8 | static seats 53559 pinned；req#2–3 **48.1 / 54.3 tok/s**（dev 7.6–10.0ms + host 10.8ms/token） |
| 8 路真正并发 C8（每轮 8×128） | fp8，默认 cap | round0 冷 **8.37**（142 tokens/16.96s）；round1 **52.79 tok/s aggregate**（1024 tokens/19.40s），每请求 decode 7.2–7.4 tok/s |
| 8 路真正并发 C8 + `NINFER_HOST_ARENA_GIB=31` | fp8 | round0 冷 **13.86**；round1 **64.48 tok/s aggregate**（1024/15.88s），每请求 8.5 tok/s |
| 冷 prefill（C1，`--vision`） | fp8，清洁默认，非 warmup 文本 | 1252 tokens：TTFT 3.4s、**570.9 tok/s**（prefill 3.3s）；4052 tokens：TTFT 4.7s、**1.42k tok/s**；cache 命中 0 |
| 32K context 启动 + 4K prompt | fp8，clean，`--max-context 32768` | 启动成功；预算 14026MiB→pool 13957.6MiB；static seats 48707 pinned；kv_pages 2657MiB；请求正常完成（该次请求因进程/缓存热命中 4045 tokens，仅作启动与路径验证；冷 prefill 见上一行） |
| MTP k7 bf16（3×128） | bf16，清洁默认 | req#2–3 **23.5 / 23.6 tok/s**，accept **94/111=84.7%**；static seats disabled（29GiB cap，class0 15176<15850），window cache |
| MTP k7 bf16 + `NINFER_HOST_ARENA_GIB=31` | bf16 | static seats 51586 pinned；req#2–3 **38.8 / 46.3 tok/s**，accept 92/115=80.0%、94/109=86.2% |
| DFlash2 d5 pack-native（3×128） | bf16，清洁默认 | 启动成功（`[dflash2] dflash2: DF2P pack artifact...`；`pack-native drafter: hidden=2560 layers=5 taps=5 heads=32/8 inter=7680 window=2048 rank=256`）；req#2–3 **36.6 / 39.6 tok/s**，accept **93/170=54.7%**；预算 14145→pool 13957.6、static seats 48707 pinned |
| DFlash2 d12（3×128） | bf16，清洁默认 | req#2–3 **19.7 / 21.9 tok/s**，accept **80/526=15.2%**；static seats 48707 pinned |
| DFlash2 d15（3×128） | bf16，清洁默认 | req#2–3 **17.8 / 19.3 tok/s**，accept **79/665=11.9%**；static seats 48707 pinned |
| 视觉：单图描述 | `--vision`，fp8，natural_scene.png，max_tokens 512 | prompt 448 tokens、TTFT 4.1s；输出正确识别标题 “A SUNNY HOUSE BY THE MOUNTAINS” 与卡通乡村场景细节；`[vision] promoted host-resident weights to device: 283172768 bytes (270.1 MiB) in 333 objects`；decode 17.3 tok/s（长 thinking） |
| 视觉：双图对比 | `--vision`，compare_left/right.png，max_tokens 512 | 输出正确指出右图多一个红圆（3 vs 2）与额外黄星、标题不同（"LEFT PANEL" vs "RIGHT PANEL"）；prompt 548、TTFT 4.6s、decode 19.7 tok/s |
| CLI greedy 24-id（旧 vs 新工件，同新 exe） | fp8，max-context 1024，`--greedy --print-token-ids` | 两边生成的 24 个 token id **完全相同**：`1596 1144 4087 1156 25 21902 220 17 22 348 220 19 18 13 21134 440 1324 1132 13 14235 1534 1132 1324 13` |
| PPL（ctx4096/stride2048，fp8） | 清洁默认（新工件 15841MiB，static 45492） | overall **1.287579**（mean_nll 0.252764，scored 3294 tokens，score 605.8 tok/s） |
| PPL 对照臂 | 旧备份工件 + 新 exe（显式 profile+14800）；新工件 + 显式 19000/profile | 均 **1.287579**（与清洁默认逐位相同）→ 工件重建/预算/放置对 PPL 无影响 |
| q4native 清洁默认回归（3×128，`--vision`） | fp8，无 recipe | `[defaults] ... expert budget 18432 MiB (derived: routed experts 17600 MiB fit ...)`；pool 17491.5MiB；req#2–3 **106.9 / 110.3 tok/s**（dynamic bootstrap 路径；与 live recipe 不同口径） |

说明：
- 旧 12-29 日志（`.temp\flashnext-fix\ppl_v7_full.log`）PPL 1.171448 由**当时旧引擎构建**得到；本轮在
  当前 release 代码/二进制上旧、新工件均 1.287579，差异只可能来自 12-29 之后至当前 HEAD 的引擎变更
  （12-29→Round 12–18），不是本次工件重建或预算改动引入；建议后续如需追溯 PPL 曲线，保留按构建版本对照。
- 视觉长输出 decode 17–20 tok/s 低于计数短 prompt 的 ~65 tok/s：该图像请求 prompt 448 tokens + 512
  output（thinking 占大部分）；request-log 显示 device_wait ~38–46ms/token + host ~11.6–12.5ms/token；
  说明 Flash-Next 的 decode 吞吐强烈依赖上下文/路由/生成内容，不是常量；短 prompt 的 65 tok/s 为
  “counting 72-token prompt、C1、fp8、ctx8192”口径。
- 所有清洁默认无投机 C1/C8、DFlash2 d5/d12/d15、MTP 默认臂均无 `wddm-governor enter`、无
  `bad allocation`、无 `FATAL`、无 worker 失败；静态 seats 情况如上表。

## 5. 本轮修改文件

- `tools/qwen4exp/convert_gguf_to_ninfer.py`（资源补齐、pack uses 过滤、uses 去重）
- `src/ops/linear/q8/q8_shapes.h`、`q8_dispatch.cpp`、`sources.cmake`、`shapes/n2560_k4608.cpp`（vision q8 形状）
- `src/runtime/engine/expert_budget_default.h`（新增）、`src/runtime/engine/model_instance.cpp`（预算推导 +
  qwen4exp-iq3 shipped profile 自动 seed）、`tests/runtime/test_expert_budget_default.cpp`（新增）、
  `tests/cmake/RuntimeTests.cmake`
- `docs/maintainer/round19-flashnext-scheduling-audit-2027-01-02.md`（新增，审计）
- 本文件；`round18-summary-2027-01-01.md` 追加 §30 指向本文件
- release/live 更新见 `R:\infer-a3b-release-20261224-final7\manifest.json` 的 task232（及既有 task231 保存）

## 7. 发布与 live 恢复

- 代码+文档提交：`b2bfb27b8`（`perf-regress-2027-01-01` → `origin/master` 已推送；12 files changed,
  1633 insertions(+), 15 deletions(-)）。
- release `R:\infer-a3b-release-20261224-final7` 更新为 **v1.4.11-rtx4090**（manifest task232；
  备份 `manifest.task231.bak.json`；SHA256SUMS 140 行）：
  - `ninfer-serve.exe` `0f1956cfa02d0567…`、`ninfer.exe` `cbbe95110e1c2cde…`、
    `ninfer-perplexity.exe` `b33223bec4b48372…`、`ninfer_bench.exe` `3c683830338388c6…`
    （即 08:47 构建产物；`build-win` 与 release 一致）。
- live qwen4 已由 console API 恢复：**engine pid 99664**（console pid 85568）、release exe 新版本、
  qwen4 abliterated q4native 262K/C8 rk4v4 DFlash2 k5 `--vision --wddm-evictable-budget`、state1；
  `/health` ok；runtime `free_mib=2212.7`、`expert_pool_mib=12782.25`、`qsa_stream_slots=32768`、
  `qsa_stream_window_blocks=131072`、`wddm_active=false`；短 chat 48 tokens 0.65s 输出 1..48 正常；
  manifest task232/liveLaunch 已写 livePid/liveConsolePid/liveNotes。

## 6. 残余限制与建议

1. **host 容量**：Flash-Next 65% 专家在 host（GGML IQ3），无投机 decode 的 host 提交（~9.8ms/token）+
   GPU 5.5ms 是当前 65 tok/s 的物理构成；host-leg graph 经实测不能降低总时延（GPU 读映射 host 内存
   15.8–17ms）。要显著提速需：扩大 device expert pool（需更多 VRAM/更小权重）或 IQ3 专用 host-leg/
   token kernel；投机路径（MTP/DFlash2）在 host-bound 下因每轮 verify 列成本高，当前 d5 39.6 tok/s、
   MTP k7（31GiB arena）46.3 tok/s 仍低于无投机 65。
2. **29GiB mapped-alias pin cap**：在 64GB 机上导致 MTP bf16 与 C8 配置 static seats 失败（默认回落
   window cache，显著变慢）。显式 `NINFER_HOST_ARENA_GIB=31` 可恢复 static seats（MTP k7 46.3、C8 单请求
   54.3、C8 8 并发 64.5 aggregate），但需要 pin 时空闲物理内存 ≥~43.3GiB；本轮未改默认标准。
3. DFlash2 d>7 进入 16-row 扩展块（未训练行），accept 掉到 15%/12%；d5 最优（54.7%）。MTP 对 Flash-Next
   仅 bf16 KV 可用（rk4v4 报 `INT8 grouped attention: invalid schedule/partials`）；`NINFER_MTP_RESIDENT_EXPERTS=2`
   对 v7 MTP（q4/q5/q6）会 FATAL，勿设。
4. 未跑：1M/C8×1M 长上下文、R4b compact index 的 Flash-Next 门禁（默认 opt-in 关）、完整 24-id/PPL
   gate 的跨构建历史对照。32K 启动通过；262K 及 C8×长上下文受 29GiB cap/host 内存限制未作为本轮验收。
5. 建议后续：评估按模型/场景推导 host arena pin 预算（而不是固定 29GiB）并纳入 host guard 的可行性；
   评估 Flash-Next IQ3 host-leg/token kernel；将 PPL 基线按构建重新记录（当前 1.287579 @n4_q1/current HEAD）。
