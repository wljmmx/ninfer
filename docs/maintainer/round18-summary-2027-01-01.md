# Round 18（2027-01-01）：decode 50t/s 回归/时序分析、C8 并发、state=1 无投机基线

用户：live 长期 ~50 tok/s，远低于单运行 110–135 与 v1.1 C8 state=1 ~100；要求完整解码时序分析，目标
C8 全并发单 lane ≥60、state=1 无 MTP/DFlash2 ≥130、开 MTP/DFlash2 更高且接受率 >22%。

## 1. 结论（实测，final build 9c007b5bf + round18 增量 pin）

- **live 长上下文 50→66–74**：live（state=8 启动后缩到 1）启动 `[tier-plan] fixed=5399 (state=571,
  workspace_graphs=2414)`、QSA 32768/131072 后 free≈1.2GiB；长请求+保留 checkpoint 触发 WDDM
  pressure（free=0 → pool 13735→12198→9126、static seats disabled/dynamic fallback），每轮 host 提交
  从 ~33ms 涨到 ~55ms → decode 40–52。改为 **state=1 启动 + 提前 QSA growth（dwell/quiet=0）**：
  fixed=4391、runtime free≈2.3–2.5GiB、pool 12782、无 WDDM；live 108K cached（DFlash2 k6）实测
  **66.4 / 73.6 tok/s**，accept **22.2 / 22.5%**，短 greedy 42/128 **127.2 tok/s / 48.7%**。
- **DFlash2 轮次是 host-submit 瓶颈**：`NINFER_SPEC_ROUND_TIMING`/`NINFER_DFLASH_CAPTURE_TIMING`
  实测 108K k6 每轮 `launch=24–43ms (avg 31.9–32.4)`、`wait=0.001ms`、prep/prepin/ple≈0.3ms；
  GPU 工作完全被 host 提交掩盖。每轮 tokens=1+k·accept ≈2.33；要 130 需轮时 ≤18ms，当前 32ms。
  QSA eager pin 增量只值 ~1.3ms/轮（见 §3），不是主因。
- **state=1 无投机（no-spec）**：短 greedy 42/128 实测 **66.5–68.1 / 57.1–58.6 tok/s**（q4native C8
  配方 state=1 QSA32768/131072）。stage：`host_submit≈10.5ms gpu_span≈13.3ms wait≈2.9ms`
  （token≈13.4ms）。`NINFER_KV_NO_HOST_RESIDENCY=1` 恢复了 ordinary 整步图（host_submit→2.0ms），
  但 GPU span 仍 13–15ms、decode 仅 61.1/42.7（更慢）；`NINFER_HOST_LEG_LAYER_GRAPH=1` 仅
  +1–2%；完整 C1 recipe（EC14900）缺 `MOE_TOKEN_FAST/Q5_C8/DEC_Q8_SHARED` 反而 26–34 tok/s。
  **130 tok/s 目标本轮未达**：当前 GPU 每 token ~13ms（host ~10.5ms）是结构性瓶颈，需 GPU kernel/
  host-leg 专家/QSA 路径优化；本轮只确认了原因与否定多个参数杠杆。
- **DFlash2 k6**：短 128.1/113.4 tok/s、accept 48.7/46.7%；108K cached 70.7 tok/s / **22.2%**
  （k7 同场景 70.1 / 20.8%），cold cached_1 79.3 / 28.3%。长上下文接受率 >22% 达成（k6）。
- **MTP k3**（默认 KV host residency、无整步图）：短 98.9/91.1 tok/s、accept 64.3/59.6%——
  接近 v1.1 的 ~100，但低于 DFlash2 k6/k7。MTP k3 + `NINFER_KV_NO_HOST_RESIDENCY=1` 整步图捕获
  很慢（batch 1..4 即 >90s）且 WDDM active free≈334MiB，未完成，不作为默认。
- **C8 全并发**：state=8 启动 + DFlash2 k6，8 个并发短 prompt（33 token，纯 decode，无 prefill
  重叠）全部完成，各 lane 活跃 decode **125.0 / 87.3 / 71.9 / 66.5 / 77.0 / 70.7 / 77.8 / 116.9
  tok/s（全部 ≥60）**，accept 37.7–64.8%。但 42–59 token prompt 并发冷启动时 prefill/decode 重叠，
  k7 各 lane 33–70（均值 ~51）、k6 state1 启动 44–73（均值 ~56）；state=1 启动首次 8 并发需
  4.6s 把 state 1→8 并 QSA restore（construction slots 4096/window32768），首轮有排队。
  因此「纯 C8 解码」达标；「并发冷 prefill 重叠窗口」与「state1 启动首次突发」仍有差距。

## 2. 关键时序证据

- live req#19（110,916 prompt, out 800）：decode 52.3 tok/s、accept 530/1883 (28.1%)，
  `decodehost 15.0s / devwait 0.287s`；req#20 40.6 tok/s，`decodehost 2.2s / devwait 39.6ms`。
  同时 `[wddm-governor] enter free=0.0`、pool 13735→12198→10662→9126、static seats 反复
  disabled→enabled。
- 受控 108K DFlash2：req#3 `[spec-finish-t] launch=25.8–40.3ms wait=0.001–0.002ms`；
  `[stage] round: host_submit=10.5ms gpu_span=13.3ms wait=2.9ms`（no-spec）。
- `[ffn]`/`[layer]`：no-spec columns=1 每层 mixer≈0.11ms + ffn≈0.23ms（总 0.34ms/layer）；
  DFlash2 columns=8 每层 mixer≈0.15 + ffn≈0.50（总 0.64ms/layer）。
- `[qsa-host-prepare]` direct 108K：每层 total≈0.13ms（含 54210 个 pin 条目）；10 层≈1.3ms/轮。

## 3. 本轮代码改动

- task-98（wddm-pin）：`kv_stream_host_tier.{h,cpp}` 增 `mapping_epoch()`（真实 victim 释放/
  reset/resize bump，空 slot 不 bump）；`qsa_stream_runtime.h` 新增 `QsaEagerPinCache` 与
  eviction-aware `qsa_eager_pin_incremental_step`（按 tier identity/window epoch/mapping epoch/
  row geometry 缓存每行已 pin 前缀，只 pin 尾；pin 内 eviction 清缓存下一步全量）；`qsa_layer.cpp`
  eager direct 去掉 `window>=n_blocks` gate 接新 helper；`decode.cpp` captured pre-pin 同样按每层
  mapping epoch 增量。host 测试 `ninfer_qsa_eager_pin_test` PASS（含 6 组新场景）。
  GPU A/B：state=1 no-spec 短 66.8/57.1（旧 66.5/57.8）；108K DFlash2 k6 69.6/22.2% vs 70.7/22.2%
  （噪声内）；**收益可忽略，正确性无回归**。
- `tools/console/lmcache_console.py`：`STARTUP_ENV_SPECS` 增加 5 个有界整型启动 knob
  （`NINFER_STATE_IMAGE_DEVICE_SLOTS` 1..8；`NINFER_STATE_PROFILE_QSA_(SMALL_DWELL_MS|STATE_QUIET_MS|
  DWELL_MS|RESTORE_DWELL_MS)` 0..600000），使 console API 可下发 state=1 启动与立即 QSA growth；
  release 副本同步。
- docs：`round18-spec-acceptance-plan.md`（task-96，k/MTP 证据表与 A/B 臂）、
  `round18-state1-nospec-plan.md`（task-97，KV host residency/图/状态路径）、
  `round18-qsa-incremental-pin-2027-01-01.md`（task-98）、本文件。

## 4. Live 重启配置与验证（engine pid 84488）

- 启动：`--spec dflash2 --draft-tokens 6`，console_env `NINFER_STATE_IMAGE_DEVICE_SLOTS=1` +
  4 个 state-profile QSA dwell/quiet=0。启动后 `QSA small-state growth slots 4096→32768,
  window 32768→131072`（free_before 3124 → after 2544），runtime state_lanes=1、pool=12782.25。
- live 实测：short greedy 42/128 **127.2 tok/s / accept 48.7%**；108,394 cold prefill 3.93k、
  decode 77.7 / 39.1%；108K cached（prompt 108,419 / 108,428）**66.4 / 73.6 tok/s，accept 22.2 /
  22.5%**、cache 108,402/108,413 (100.0% checkpoint)、TTFT 0.94–1.0s；free≈2272 MiB、
  pool 12782、WDDM inactive、host free 15.2GB、engine WS 32.7GB / PM 52.7GB。
- 注意：state=1 启动优先服务长上下文单路/顺序 agent；C8 纯并发短请求在标准 state=8 启动下达标
  （见 §1），live 当前 state=1 启动首次 8 并发有 1→8 grow 排队与 construction QSA 4096/32768。
- 未打 tag、未创建 GitHub release；R 盘 release 目录已复制新 exe（manifest 待 task226 更新）。

## 5. 仍未达 / 后续

- state=1 无投机 ≥130：当前 66–68（host 10.5ms + GPU 13ms）。需 kernel 级优化（host-leg 专家读/
  QSA streamed attention、或让 host-leg 全驻留/更大 expert pool），非本轮参数/增量 pin 可闭合。
- DFlash2/MTP 开启后 >130：DFlash2 短 128、长 70（host launch 32ms/轮）；MTP k3 短 99。整步图在
  host-leg 场景受 captured 慢路径与 WDDM 限制；后续需减少每轮 host launch（层图/融合/图捕获
  修复）或优化 verify 宽度与接受率（k6 已 >22%）。
- C8 冷启动 prefill 重叠窗口 per-lane 仍 33–73；需 prefill/decode 资源隔离开关或并发调度策略。


## 6. 追加（继续调查：k5/k6、MTP 图、state=1 no-spec 130 差距、PLE preset 负结果）

- DFlash2 长上下文扫描（108K cached，state=1，QSA 32768/131072）：
  - k7：70.1 tok/s / accept 20.8%；k6：70.7 / 22.2%；**k5：77.1 / 28.5%**；k4 短 115.9/96.5 更慢。
  - 短 42/128：k7 129.7/45.7%；k6 128.1/48.7%（B 113.4/46.7%）；**k5 130.0/108.8 tok/s，accept 58.0/52.6%**。
    `k5 + NINFER_DEVROUTE=1` 短 A **132.9**（B 111.9）、长 76.1（28.5%）——DEVROUTE 噪声级。
  - **live 改为 k5**（pid 23556，state=1，QSA 32768/131072，free≈2376MiB，pool 12782，WDDM off）。
- MTP k3 整步图：`NINFER_KV_NO_HOST_RESIDENCY=1 + MTP_SPEC_COST=0 + EC=11000 + STATE_PROFILE_QSA=0 + state=1`
  成功捕获 `speculative family captured backend=mtp mode=round profiles=24，+28.1MiB`、无 WDDM、free≈1.8GiB；
  但短 decode **69.7/57.2**（accept 64.3/59.6）低于 eager MTP k3 98.9/91.1（图内 host-leg GPU alias 慢）。
  MTP eager k3 未超过 DFlash2 k5；MTP/DFlash2 长期均未达 >130。
- state=1 无投机 ≥130 的进一步证据：
  - `NINFER_HOST_LEG=0`（动态 split）：短 49.7/44.5、host 18ms/gpu 18.5ms，更慢；static host-leg 是正收益。
  - EC 扫描（eager）：EC12800 66.5/57.8 gpu≈13.2ms；EC14900 75.1/62.7 gpu≈12.6；EC16000 79.2/68.6 gpu≈12.0ms/
    host≈10.9ms（每 +1GiB EC ≈ −0.4–0.5ms GPU；host_submit 仍 ~10.5–11ms）。
  - C1 + `NINFER_LOOP_AUTOLOAD=0` + `--kv-capacity 262144`（显式）：`[kv-tier] logical=4096 resident=4096`
    → `[graph] ordinary family captured`（loop_loaded=0，batches=1 profiles=8）：host_submit≈0.9–1.1ms，但 gpu_span
    仍 10.8–11.6ms、短 decode 87.3/67.8；canonical q4native artifact 同配置 86.7/81.1（非 artifact 差异）。
    C1 配方自动 KV 4682 页（resident 4096）会跳过图；修复三 env 的 C1 短 75.1/62.7，仍远低于 130。
  - 历史 §184（Dec20 build b785e264c，prompt 261,553，C1 EC16000/slots65536/window524288/图）为
    gpu_span 7.36ms / decode 133.6–137.2。当前同配置（C1+LOOP_AUTOLOAD=0+显式 kv262144+EC16000+slots65536）：
    短 89.8/82.0（gpu 9.2–10.8ms）；108K cached 94.2（gpu 8.7–12.6ms，prefill 2.45k、free624 偏紧、WDDM 未 enter）。
    → 12/20→现在存在约 **2–3ms GPU 步体回归**（`[decode-gpu] mean≈9.5–10ms`）；QSA 仅 ~1ms、pin/图/host 已排除；
    候选为 Dec26–31 的 linear/Q5/route/GDN/tier closeout 提交，需旧 build A/B 或逐项 revert 定位。
  - PLE verify window 预置（opt-in `NINFER_PLE_VERIFY_PRESET=1`）：k5 短 129.1/107.1（accept 不变）vs 130.0/108.8，
    launch 仍 24–48ms，无收益；未启用并已撤回该改动。
- 结论更新：C8 纯 decode、live 长上下文 66–77、DFlash2 accept>22% (k5 28.5%) 已达成；state=1 no-spec ≥130 与
  开启投机 >130 仍未达，当前最大可行动项是定位 12/20→现在 ~2–3ms GPU 步体回归（旧可跑 C1 7.36ms/135）。


## 7. 追加（20:32 用户口径修正后的实测）

用户 20:32 明确：无 MTP/DFlash2 时 state=1 decode>130、state=8>60 tok/s；开启后按 k12：state=1 180–220、state=8 单 lane 80–110、accept>22%；state 8→1 与 1→8 同 state 应同内存/WDDM/几何；prefill state1 3.8–4.1k、state8 1.8–2.5k；C1–C8 配置逐一核实。本机 RTX 4090 24GB，abliterated q4native（除特别说明）。

### 7.1 k12 / no-spec 基线（C8 recipe auto near，clean-env r18_arm.py）
| 臂 | 配置 | 短 42/128 & 45/128 decode / accept | 备注 |
|---|---|---|---|
| s8_d12_short | state8 启动，DFlash2 k12 | 126.8 / 93.7；29.7% / 20.7% | 短上下文 host-launch 受限 |
| s1_d12_short | state1 启动，DFlash2 k12 | 125.0 / 94.5；29.7% / 20.7% | QSA 小 state 生长 32768/131072 |
| s8_mtp12_short | state8，MTP k12 | 103.6 / 92.9；44.4% / 39.1% | |
| s8_nospec_short | state8，no-spec（auto KV） | 67.7 / 57.9 | auto KV cap→KV residency→整步图被跳过 |
| s8_long_prefill | state8，108,394 prompt | prefill **3.79k / 3.95k**；decode 79.7/81.3（k5） | 未退化（高于目标带 1.8–2.5k） |
| state1 long（s1_d5_long） | state1，108,394 prompt | prefill **3.95k / 4.21k** | 目标 3.8–4.1k 达标 |
| c8_d12_state8 | state8 启动，8 并发 k12（33 prompt） | per-lane decode **78.6/87.2/84.9/72.5/62.5/60.3/74.6/88.4**（均≈76.1）；accept 20.2–34.4% | 目标 80–110 未完全达 |

### 7.2 C1–C8 控制器配置审计（task-102，详见 round18-controller-c1c8-audit.md）
- C3/C5/C6/C7 当前不被统一 recipe 支持（controller_recipe_profile_for 只接受 1/2/4/8）→ 全部 recipe env 不下发，回落 EC=17000 legacy、无 HL_PIN_INCREMENTAL/token_fast/MTP 等；console unified 场景也排除它们。
- state1 启动的 QSA index 并不更小：C8 T=2 两种启动都是 table_rows=16、n_blocks=1,048,576、leaf 1320MiB + coarse 330MiB = 1650MiB 设备（recipe leaf device）。
- fixed=5399 vs 4391 的 1008MiB 差 = StateImage VMM 映射（8→16 slots×72 vs 1→2 slots×72）；state 缩容确实释放，但 `tiers.state_images_mib` 漏乘 loop passes（报 571/71，实际 1152/144）。
- 1→8 restore 4096 根因：qsa_construction_slots_ 记录的是启动实际值，C8 16K 启动默认依赖 effective_state_image_slots>=8，state1 启动 opt-out 后 construction 记成 4096/32768；必须用 recipe/场景 canonical 目标 + 当前 mode window。
- pool headroom 不对称：engine 把恒为 8 的 state_image_max_base_slots 传给 C8 true-8 cap helper；8→1 后 high_water>active 把 EC ceiling 抬到 VMM（实测 15999），把 state 释放的 1008MiB 吸进 EC；state1 启动则被错误 cap 卡在 12782 → free 2.3–2.5GiB。修复取 S1（ceiling 始终=启动 baseline，credit 仅 telemetry）。

### 7.3 12/20→now GPU 步体 "回归" 结论（task-103，详见 round18-gpu-step-regression-bisect.md）
- **无 kernel 回归**：旧 head_snapshot exe（Dec20 23:21，A05B6424）与 current（5DA3FA69）在相同配置下 gpu_span 都约 9.5–10.3ms（42-token chat prompt）。§184 的 6.7–9.0ms（均值≈7.3）在 current 上以 **wave 合成 prompt（~937 token）+ 显式 `--kv-capacity 262144`** 复现：gpu 7.0–7.6ms、decode≈135–147 tok/s。
- 42-token chat（代码生成）prompt 的 +2–4ms 全部在 **FFN routed MoE**：`NINFER_SKIP_FFN=1` 时 gpu 5.04ms（chat）/5.58ms（wave）相同；chat FFN≈6.7ms vs wave≈1.7–2.0ms。原因是静态 host-leg 分区里 79/bank host-complement 专家经 mapped host alias 的 PCIe 读；wave token 几乎全落 device 热集（177/bank），chat/code token 命中 host 专家多。
- **真实配置回归**：`--kv-capacity auto` 在 current 因 bccedac6a 的 `resident_cap_page_groups = minimum_main_page_groups`（C1: logical 4682 → resident 4096，仅 586 个 dummy 页 1.4MiB 被放 host）触发 `kv_host_residency_active` → `[graph] skipped: KV residency may need a Host fetch inside the step` → C1 auto eager host-paced 11–12ms/≈61 tok/s；old auto 全驻留可捕获 6.5–7.3ms。修复：streamed-QSA 全 indexed 且额外 dummy 页 device 代价 ≤ 阈值时不设 cap（见 §8）。

### 7.4 热集自适应实测（Q4Native，chat prompt）
- 默认 `NINFER_HEAT_SWAP_BUDGET=192`：static 模式 hot-set round1 swaps=192、coverage 0.786→0.837、decode 56–70（no-spec state1 C8 graph）。
- `NINFER_HEAT_SWAP_BUDGET=8192`：swaps=4143、coverage **0.7874→0.9882**、graph re-seat 后重新捕获（[graph] ordinary family captured；`[hot-set]` 显示 graphs=eager 只是瞬时状态）、`[decode-gpu]` mean 14.0→**8.0ms**、同 prompt 三连 decode **116.9/115.2/123.1 tok/s**（基线 56–70）；交替两种 prompt 第一族 120.4/117.9、第二族 84–88（coverage 0.988 固定后 switches=1）。这是 chat 工作负载接近 state=1 no-spec >130 的关键杠杆（需默认开启，待入 recipe env），并需配合 §8 的 dummy-KV 全驻留使 auto 默认也能捕获整步图。
- k12 投机仍受 host-launch 限制（eager Finish launch ≈30–36ms/轮，[layer] 0.53–0.62ms×40 columns=13；verify host-leg opt-in 实测更慢 46/23 tok/s）；PLE verify preset 无收益已撤回；host/GPU 全绑定 proof：DFlash2 k12 短 125–127 tok/s，accept 29.7%。

### 7.5 state 升降对称性基线（修复前，r18_sym.py）
- state1 启动（C8 recipe，state1/8，dwell=0）：startup free 2385MiB、pool 12782、QSA 4096→32768/32768→131072（small growth）、state image 实际 mapped 144MiB（telemetry 报 71）。
- 8 并发 burst（qsa 等待后）：lanes 1→2→8，queue 3.3–3.8s（后 5 lane），after_burst free 1279.5MiB、pool 12768、QSA 仍 32768/131072（burst 中 non-idle defer）；空闲后 `[state-profile] QSA restore construction ... slots 32768 -> 4096, window 131072 -> 32768 (free_before=-1.0 free_after=1859.8)` → **1→8 restore 成 4096/32768（应为标准 C8 16384/32768）**，与审计一致。
- 修复 Wave 1（wddm-pin）：canonical restore target（C8 near vision 16384/32768）＋ S1 EC/pool 对称（ceiling 固定 baseline）＋ telemetry 真实 mapped/index rows/active rows＋recipe C1..8/console 1..8＋dummy KV 192MiB 默认＋`NINFER_HEAT_SWAP_BUDGET=8192` recipe 默认（后续验证见 §8）。


## 8. Wave 1 修复后 GPU 验证（build 2027-01-01 21:25:02，475,470,848 B）

Wave 1：R1 canonical restore target（C8 near vision→16384/32768）＋ R2 S1 EC/pool 对称（ceiling=启动 baseline，credit 仅 telemetry）＋ R3 真实 telemetry（state_images_mib mapped、qsa_index_*、table_rows×passes）＋ R5 recipe C1..8＋ R6 console 1..8＋ dummy KV 全驻留阈值 192MiB＋ recipe 默认 `NINFER_HEAT_SWAP_BUDGET=8192`。host 单测全 PASS（controller_recipe/state_ec/headroom/telemetry/console）。GPU 实测（clean-env）：

### 8.1 dummy KV 全驻留（task-103 配置回归修复）
- C1 auto（--max-concurrency 1，no-spec，EC14900/state1）：`[kv-tier] streamed-QSA dummy KV: all 10 full-attention layers indexed, extra=586 page(s) x 5120 B = 3000320 B <= 201326592 B; keep all logical pages device-resident (host_payload=0; graph capture allowed)`；`[kv-tier] declared=4682 logical=4682 minimum=4096 resident=4682 ... host_payload=0`；`[graph] ordinary family captured: loop_T=1 bypass=1 batches=1 profiles=8 topologies=1`。auto 不再被 KV residency 挡图。
- C8/262k auto（--state-slots 1，no-spec）：extra=33354 页 ×5120B=170,772,480B ≤201,326,592B → `declared=37450 logical=37450 minimum=4096 resident=37450 host_payload=0`，`[graph] ordinary family captured: ... batches=8 profiles=64`；free≈2092MiB、pool=12782.25、WDDM off（191MiB 的 KV 全驻留由 192MiB 阈值放行，C8/1M 默认 650MiB 仍 cap）。

### 8.2 state=1 无投机（chat 42/128 prompt，连续请求，热集自适应后）— 新默认已生效
- **C1 auto（--max-concurrency 1，EC14900/state1，LOOP loaded）**：warmup 后 req#2（首真实请求，re-seat 前）82.7、req#3（re-seat 期间 eager 窗口）67.0；hot-set `swaps=3867 candidates=11040 victims=19680 budget=8192 coverage=0.8457->0.9926 static=1` 并重新捕获图后：req#4 **132.4**、req#5 113.1、req#6 **128.0** tok/s（交替两种 Python prompt），`[decode-gpu]` mean≈9.1ms。
- **C8 recipe state=1（--state-slots 1，EC12800/state1）**：hot-set swaps=4137 coverage 0.7876→0.9877；re-seat 前 req#2 72.7；re-seat+recapture 后 req#3 88.4（第二 prompt 族）、req#4 **118.2**、req#5 84.6、req#6 **117.7** tok/s；`[decode-gpu]` mean≈9.5ms；runtime free≈2092–2103MiB、pool 12782.25、QSA 32768/131072、WDDM off、lanes=1。
- 对比：修复前同 C8 state1 no-spec（auto KV graph 被挡/eager）66–68 tok/s；固定 profile + swap budget 192 仅 56–70。**state=1 无投机 chat prompt 现已达 113–132 tok/s（C1 auto）、C8 state1 85–118**；wave 合成 prompt 预计更高（§7.3 显示 chat 与 wave 差≈2.3ms 且集中在 FFN host-expert 命中，热集自适应覆盖 0.99 后该差缩小）。目标 >130 在 C1 auto 第一族 prompt 达到 128–132（仍在临界），C8 state1 尚差 ~10%，需 R4b index 释放后可提高 EC（device 专家 17040→更多）再收敛。
- 注意：hot-set re-seat 后需要一次 idle 图重捕获；背靠背无间隔请求的第 2 个请求可能撞上 eager 窗口（r18_arm 无间隔 short_a/short_b 实测 56/45，带 2.5s 间隔 r18_adapt 实测 113–132）。live 为交互式请求，有间隔；如需消除尾延迟，可后续让 re-seat 后同步重捕获或推迟到下一 idle。

### 8.3 state 对称性（8→1 与 1→8）验证
- 1→8 目标：`[state-profile] QSA canonical restore target slots=16384 window=32768 (startup construction slots=4096; ... state-profile construction band)` 已在 C8 state1 auto 日志出现（1 启动 construction=4096 opt-out 保留）；1→8 burst 后应 restore 到 16384/32768（待 sym_s1 复测确认）。
- 8→1 长观察（sym2_s8_shrink，idle-watch 430s）进行中：验证逐步 idle shrink 时 QSA 16384/32768 → (lanes=2) small 32768/131072、EC ceiling S1 保持 12782、free 收敛到 ~2.1GiB 与 state1 启动一致、telemetry state_images 144→1152（真实 mapped）。


### 8.4 8→1 全流程 idle shrink 实测（sym2_s8_shrink，build 21:25）与 state8 特例
- state8 启动：lanes=8、QSA 16384/32768、pool 12782.25、free 2233.6、state_mib(真实 mapped)=992、WDDM off。空闲后逐步 `[state-slot-major] idle shrink base=8->7 ... 2->1`：每步 released=124.0MiB，idle 阈值 20s + 60s 冷却（8→7 at 20107ms，7→6 at 80269ms，…，2→1 at 380759ms）；**pool 全程保持 12782.25（S1 fixed baseline；`state<->EC credit ... pool_ceiling=12782 ... credit telemetry only`）**、无 WDDM enter、state_mib 992→868→744→620→496→372→248→124 与 active 精确对应。最终 lanes=1：free **2426.8MiB**、pool 12782.25、state_mib 124、WDDM off；对比 state1 启动（C8 recipe state1）：free **2092–2103MiB**、pool 12782.25、state_mib 124/144、同 QSA 32768/131072（8→1 时 small-band QSA 目标在 lanes=2 出现但一直 `deferred: reason=settling`，因为默认 state quiet 未到且 run 结束；live 已设 dwell/quiet=0，两方向会同样收敛到 small target 32768/131072；QSA 构造值不会回到 4096 之外）。free 差 ~330MiB 来自 startup 时 16384 QSA/较小 pinned window 与运行时 small-state 32768/131072 的差异（8→1 到 lanes=2 若 QSA growth 完成 free 会再降 ~580MiB，与 state1 启动基本一致）。
- **state8 无投机特例（新发现）**：在 C8 state=8 启动（active_lanes=8）时，dummy-KV 全驻留 + 整步图捕获反而变慢：r18_arm short no-spec req1/2/3 = 80.6/51.0/40.1（ADAPTIVE=0 仍 90.9/53.5/40.6）；日志显示每请求前 5–6 轮图快（host_submit 1.1–1.4ms、gpu 9–14ms），随后落入慢 eager（host_submit 8–14ms、gpu 20–40ms）。同 build 设 `NINFER_KV_DUMMY_RESIDENT_MAX_MIB=16`（旧 cap，图跳过）→ 87.9/64.7/55.7，与修复前 86.8/67.7/57.9 一致。因此 dummy 全驻留规则限定 **启动有效物理 state base slots<=2**（state-profile small band：C1/C2/state override 1-2）才启用；state>=3 保持 minimum cap（eager，>60 目标保持）。C1 auto/C8 state1 auto 仍走图+自适应路径（113–132/85–132）。
- C1..C8 全部 healthy（C1..C8 逐 C 启动 + 短请求）：recipe 应用 C1 EC14900/state1、C2 EC14900/state1、C3/C4 EC14000/state1、C5-7 EC12800/state=c、C8 EC12800/state8；QSA n_blocks 131072/262144/393216/524288/655360/786432/917504/1048576，index 165/330/495/660/825/990/1155/1320MiB；短 DFlash2 k5 请求 decode 124–133 tok/s（accept 59.5%），WDDM off。C1/C2/C3/C4 hot-set 8192 swaps≈3200–4000 coverage→0.9986–0.9994；C5-8 active_lanes>=5 时 smooth cap 64 swaps/round coverage 0.71–0.85→0.75–0.86（预算被平滑上限限制，收益小）。


### 8.5 最终构建（2027-01-01 21:57:03，commit fb74380f9）验证 & live 恢复
- 用户要求：所有改动必须是通用框架逻辑，不得模型特殊口径。已把热集自适应默认 `configured_swaps=8192` 移到通用 `src/core/expert_heat_policy.h::Config`（所有模型/variant 统一，`NINFER_HEAT_SWAP_BUDGET` env 可覆盖，smooth_swap_budget 公式不变）；controller_recipe 不再注入该 env（计数恢复 C1=35/C2,4,8=38；Stable 34/37）。dummy-KV 规则在通用 controller_recipe.h/model_instance.cpp：streamed-QSA 全 indexed、extra bytes ≤192MiB、且启动有效物理 state base slots ≤2（small band）时保持全驻留让整步图捕获；state≥3 保留 minimum cap（图跳过、eager）。
- 最终构建 GPU 复测：C1 auto no-spec（42/128 chat，交替）修复后热集 `swaps=3867 coverage 0.8457->0.9926`、decode **134.6 / 112.4**（re-seat+recapture 后，之前 82.0/66.2）；C8 state1 auto no-spec **118.2/117.7**（第一族）/84.6–88.4（第二族）；C8 state8 auto no-spec（gate 保留 cap，eager）req1/2/3 = **81.2 / 63.1 / 53.0**（与修复前 86.8/67.7/57.9 同量级）；1→8 grow 日志显示 `QSA resize deferred: reason=settling state_lanes=3 band=construction(3..) target(slots=16384 window=32768)`（canonical 目标已生效；启动 state1 的 construction=4096 opt-out 保留）；state8 8→1 全流程 pool 保持 12782.25、WDDM off、telemetry state_mib 992→124、final free 2426.8MiB。
- **剩余缺口（诚实口径）**：k12 state1 仍 99–128 tok/s（eager Finish host-launch ≈30–36ms/轮主导），距 180–220 差 ~40–50%；需要 video verify host 提交优化/捕获路径（PLE preset、VERIFY_HOST_LEG 实测无效或更慢）。state8 单 lane k12（8 并发）56–88（mean≈68–70）距 80–110 差 ~15%；state8 no-spec 63/53 仅 borderline >60。QSA index/coarse 仍 16 行 1650MiB（R4b compact active rows 未做，state1 启动/8→1 同样；R4a mapped-host 桥接未做）。adaptive hot-set + DFlash2 host-complement-gated Finish 在 live 触发 deferred pool-graph recapture 循环（每次 idle 重试，塞住 QSA resize）→ 本轮 live 恢复用 `NINFER_EXPERT_PROFILE_ADAPTIVE=0 NINFER_HEAT_POLICY=0` 稳定运行（pid 57940，state1 QSA 32768/131072 free≈1952 pool 12782 k12 short 109.8 first req）；该循环需后续修复（recapture 跳过 speculative family 后应停止重试或 hot-set re-seat 不触发整体 recapture）。
- live：release 已更新为最终 exes（ninfer-serve d635b30a… 21:57:03；ninfer 4bbc6c2b…、perplexity b70e626b…、bench da95ea1b… 22:00），manifest task227/commit fb74380f9/SHA256SUMS 已更新；live pid 57940，console 8099，port 11438，model abliterated q4native，draft-tokens=12，state-slot override 1，dwell=0，adaptive/heat 关（稳定性 workaround），WDDM off。


## 9. QSA=4096/16K 与 prefill 回归定位（2027-01-01 22:25）

用户疑问：qsa=4096 是否太小、16K 更合适、解码优化是否导致 prefill 退化。实测结论：

1) **4096 只是启动构造瞬态**：C8 near vision 的 16K knee 默认原先要求 `effective_state_base_slots>=8`；operator `NINFER_STATE_IMAGE_DEVICE_SLOTS=1` 使其 opt-out → 构造回退 4096/32768；随后 state-profile small growth 在 idle 把 slots 4096→32768、window 32768→131072（live 日志已执行，free_before 3271.4→free_after 2691.7）。稳态 live 是 **32768/131072**（slot_mib 680，pinned window 2720MiB），不是 4096/16K。**16K（16384/32768）是 C8 true-8/state8 实测 knee**（task-56：8×100k vision 并发 makespan 4096/8192/16384=235.8/184.3/160.3s；state8 108K prefill 3.79–3.95k 达标）；state=1 的 small-band 目标是 C1/C2-equivalent 32768/131072（实测 prefill 3.95–4.30k）。若首请求在启动 growth 前到达，4096 构造（slots_cover_visible=0）可能拖慢 prefill → 已修：**C8 near vision 在 operator state override<8 时启动构造也直接是 16K knee 16384/32768**（移除 effective>=8 opt-out，显式 env 仍优先；full/low/non-vision 不变）。GPU 实测新 build：启动 `[qsa-tier-plan] slots=16384 slots_mib=340.0 window=32768`，随后 small growth `slots 16384 -> 32768, window 32768 -> 131072`；无论等待 growth 与否，state1+k5 108K prefill **3.83k/4.13k 与 3.87k/4.16k**。
2) **prefill 回归主因是 DFlash2 k12，不是解码/QSA 改动**（最终 build，state1，108,394/108,408 prompt）：
   - spec none：adaptive on prefill **3.95/4.21k**；adaptive off **4.05/4.30k**；adaptive off+KV cap16 **4.06/4.29k** → 我们的 dummy-KV 全驻留/图捕获/自适应默认对 prefill 无回归。
   - DFlash2 k5：**3.89/4.12k**（live 配置 adaptive off）；DFlash2 k12：**3.45/3.63k**（live 也 3.42/3.62k）。k12 触发 16-row pack block（日志 `[pack-graph] captured seq=0 rows=16` vs k5 `rows=8`；tier-plan workspace_graphs 1974 vs 1879，+95MiB；qsa vram_budget 2102 vs 2845）。prefill 变慢 ~12% 是 DFlash2 k>7 的 16-row 扩展块 prefill 特征/上下文成本，不是 QSA 4096、也不是本次 decode 改动。
   - 处置：live 改回 DFlash2 k5（保 prefill 3.8–4.1k，decode 长 cached 72.8–79.6；短请求 126 级），k12 仅作评估配置（prefill 3.45–3.67k）；k12 若要同时保 prefill，需要后续把 prefill 的 pack/feature 行宽与 decode draft 行数解耦（未做）。
3) live 稳定 workaround 仍保留（adaptive/heat off）：开启 adaptive hot-set 时，DFlash2 Finish host-complement gate 使 deferred pool-graph recapture 反复重试（`decode graph recapture skipped: no decode graph family captured` 但 pending 未清、QSA resize 因 capturing 反复 defer）；修复方向是跳过 recapture 时清 pending 或热集 re-seat 不触发整体 recapture。


## 10. recapture 循环修复 + R4a mapped-host 实测（2027-01-01 22:40）

- **recapture 重试循环已修（commit 5dd2a52b9）**：Program::recapture_decode_graphs_impl 的两处永久 skip 分支（static host-leg partition unavailable / `!has_captured_decode_graphs()`）置 `graph_recapture_disabled`；EngineCore 的 `try_recapture_deferred_pool_graphs_idle` 在 disabled/released 时清 `pool_graph_recapture_pending_`/retry_at 并打印一次 `deferred pool-graph recapture stopped: decode graph recapture permanently disabled (eager until restart)`，不再 5s 重试；`note_recapture_pending_if_released` 与其它 set-pending 点加 disabled 守卫；`state_profile_qsa_capturing` 改用纯 helper `pool_graph_recapture_policy.h`。host 测试 `ninfer_qsa_resize_refusal_test` 等全 PASS。
- GPU 验证（state1，DFlash2 k5，dummy-KV 全驻留/整步图捕获，adaptive hot-set ON）：`deferred pool-graph recapture starting` 计数 **0**、`QSA resize deferred: reason=capturing` 计数 **0**；hot-set round1 swaps=2286 coverage 0.7028→**1.0000**、round2 coverage 0.8905→0.9919；QSA 构造 16384/32768 → small growth 32768/131072 正常执行；短请求 decode 120.2/125.1/123.9/115.4/107.9，长 108K prefill **3.83k/4.16k**、decode 69.4/73.6/70.8；eager until restart（无整步图，仅 DFlash2 host-complement gate 下不重捕获）。
- **live 已重新开启 adaptive/heat**：pid 10988（release serve 22:31:21, sha 514b1c78…）。实测 live 日志 QSA 启动 16K→small growth 32768/131072；短请求 112.7/105.2（k5 accept 58.0/49.5%），长 108K prefill **3.80k/4.13k**、decode 66.2/75.5（accept 45.0%/33.3%）；free≈1577–1626MiB、pool 12782.25、WDDM off、hot-set gen3 coverage 0.9878；无 recapture 循环/Capturing defer。release manifest task227/commit 5dd2a52b9/SHA256SUMS 已更新。
- **R4a mapped-host 桥接实测（不作为默认）**：state1 启动 env `NINFER_QSA_INDEX_LEAF_HOST=1 NINFER_QSA_INDEX_COARSE_HOST=1`（`[qsa-stream] index_planes leaf=host coarse=host`）：index 1650MiB 释放为主机 pinned，start free 4462MiB（vs 1657MiB）、streamed_device_mib 751.9；但 108K prefill **2.72k/2.61k**（vs 设备 index 3.95–4.16k，PCIe 读索引 −35%），decode 长 98.6/57.0/70.9；且 pool 被 auto-safe 降到 12109（recipe 仍 C8 near EC12800 但 free 变化）。结论：R4a 对 prefill 不可接受，默认保持 device index；必须走 R4b compact active-row（设备内紧凑分配，释放 ~1444MiB 且不引入 PCIe 索引读）。task-104（qsa-prompt）正在做 R4b 只读设计/审计（docs/maintainer/round18-qsa-compact-index-plan.md），尚未改源码。


## 11. R4b opt-in（NINFER_QSA_INDEX_COMPACT_ROWS=1）首轮 GPU 验证（2027-01-01 23:45）

- 实现 commit 见 master（task-105，默认 off/full，opt-in 开关；qsa 代码+engine+planner+telemetry+1M 预算）。设计/实现文档 round18-qsa-compact-index-plan.md §9。
- 首测发现并修复：DFlash2 投机 capture 的 representative/warm batch>1 在 state1 bucket=1（2 行）时写到 compact row 2..7 越界 → cudaErrorIllegalAddress；修复为 compact 时 capture_batch_limit=min(max_concurrency,bucket)（只捕/预热可用行，grow 后自动补捕），并优化 index_row_base hoist/移位。修复 build 23:37:33。
- 修复后 GPU 结果（repo-current build）：
  - DFlash2 k5 state1 compact=1 短：healthy，decode 126.4/132.1/134.8，accept **95/160、95/160、98/142** 与非 compact（95/160、95/160）一致；k12 compact=1：decode 126.7/128.0，accept **100/319、99/326** 与非 compact（127.0/129.7，100/319、99/326）完全一致 → index 映射 bit-exact（accept 计数相同）。
  - no-spec k5 108K compact=1 long：prefill **3.78k/4.04k**（非 compact 同配置 3.83/4.16，−2~3% 边缘）、长 cached decode 82.5/71.0/69.0（非 compact 69–74，噪声内）；index_rows=2/16、leaf165+coarse41.2=206.2MiB、`priced into VRAM fixed other=206`、start free **3030.6MiB**（非 compact ~1657–1829MiB，+~1.3GiB）；end free 3122、pool 12782.25、WDDM off。
  - **运行中 1→8 grow compact=1（排队 burst 8）**：`admission-pre grow: QSA compact index geometry epoch change active=1 target=8; retained checkpoint/prefix cache entries invalidated` → `admission-pre grow active=1->8 queued=6` → `[graph] ordinary family captured ... batches=8 profiles=64`；burst wall 最大 ~4.4s（非 compact 之前约 3.3–3.8s，+~0.6s），after_burst lanes=8、free 2204.6、WDDM off；QSA slots 32768/131072（small growth 的 slots 在 non-idle 未变，idle 后 `QSA geometry change slots 32768->16384 window131072->32768 index_rows16->16`）；无 OOM/WDDM。
  - 1M（blocks_per_row=262144）仅 host 纯函数/planner 单测通过（state1 825MiB/state2 1650/state4 3300/state8 6600；1→8 grow index峰值 5857.5MiB + state images）；未做 1M GPU 长跑（SSD KV spill 场景待专门窗口验证）。
  - 剩余 GPU 门禁：active shrink 跨 bucket（5→4/4→3/3→2/2→1 或 idle shrink 8→1）与 retained cache 失效后 resident 请求正确性；merged prefill/continuous batch 跨 bucket；1M/C8×1M SSD spill 场景 prefill/decode 与 WDDM/OOM；默认 full 未把 index_device 计入 fixed（opt-in compact 才计，保持既有默认账目）。


## 12. R4b 追加 GPU 门禁（idle/active shrink）与 compact+EC 实验（2027-01-01 23:52）

- **state4 启动 compact=1 idle shrink 跨 bucket 验证**（v10_s4_shrink_compact，spec none，dwell0，adaptive off）：startup index_rows=8/16 mapped_lanes=4 → leaf 660MiB+coarse165=825MiB（[qsa-stream] index_total_mib=660.0；[tier-plan] priced into VRAM fixed 825.0），QSA 16384/32768；`active shrink base=4->3 sustained_low=20111ms resident=none released=124MiB index_rows_change=0 graphs=preserved`（同 bucket4）；`idle state resize: QSA compact index geometry epoch change target_lanes=2; retained checkpoint/prefix cache entries invalidated` → `idle shrink base=3->2` → QSA small growth slots 16384->32768 window 32768->131072 index_rows 4->4；再 `QSA compact index geometry epoch change target_lanes=1` → `idle shrink base=2->1` → index_rows=2；final lanes=1 free **3910.3MiB**、pool 12782.25、WDDM off，无 OOM/崩溃。跨 bucket 的 active shrink（如 5→4）未单独实跑，代码走同一 resize_state_image_slots→resize_index_rows 路径。
- **compact + 显式 EC 对 state1 no-spec chat 的影响**（r18_adapt same-prompt 128 tokens ×4，adaptive on，hot-set 8192）：
  - compact EC12800：req#4/#5 = **115.6/117.2**，coverage 0.8392→0.9936，free end 3752.2MiB、pool 12782.25。
  - compact EC14500：**126.9/130.5**，coverage 0.8526→0.9943，free end 2215.9MiB、pool 14463.75。
  - compact EC15000：119.7/115.7（prefill 287/289 vs 208/211，波动/输出路径差异；coverage 0.8728→0.9964），free end 2331.7、pool 14968.5。
  - 结论：compact 释放的 ~1.44GiB 让它可以在 state1 把 EC 从 12800 提到 14500 同时保留 free≈2.2GiB（不触发 WDDM），chat no-spec 约 +10%（117→127–130，接近 >130）；EC15000 未见进一步提升（需重复 A/B 确认噪声）。当前 S1 ceiling 仍固定在启动 baseline，不会自动把 compact 释放的 VRAM 转 EC；若要让默认吃到，需要改纯状态 EC ceiling 策略（对称、按 compact index 释放 + state credit，并保留 1M grow prefill reserve），属后续 controller 任务。
- 1M（blocks_per_row=262144）仍仅 host 单测/planner 验证；C8×1M 的 SSD KV spill 实际 GPU 场景、active shrink 跨 bucket、merged prefill/continuous batch 跨 bucket 仍待门禁。

## 13. 热集平滑预算通用默认改为全预算（task-106/107，2027-01-02 00:10）

- 代码（`src/core/expert_heat_policy.h` + `tests/test_controller_recipe.cpp`）：`Config::smooth_budget` 默认 **false = bypass** 平滑 active-slot cap，idle round 直接使用 `configured_swaps`（通用默认 8192）；仅 `NINFER_HEAT_SMOOTH_BUDGET=1` 恢复旧公式（C2..3 96、C4..15 64、C16+ 32）供 A/B/调试；unset/空/`0`/非法值均 bypass。所有模型/variant/场景通用，不改任何 slots/window/EC/三层资源语义。
- 原因：旧 cap 在 state8/C4-8 几何下每 idle round 只换 64 个专家（deferred 3308-4121），coverage 只从 ~0.84 升到 ~0.87-0.91；全预算一次换入 3372-4185 个专家（deferred 0），coverage→0.9936-0.9946。`[strata]` 记录 swap round 耗时 64 cap 1.70-2.24ms、全预算 1.83-1.99ms（无额外成本），且只在 idle state transition 的 round-boundary 执行。
- GPU A/B（repo-current build 23:54:50 opt-in 全预算 env=0 vs 默认 cap）：
  - state8 no-spec（short chat，同 prompt，128 tok，adaptive on）：cap 臂 `budget=64 swaps=64 coverage 0.8405->0.8722`，decode 63.8/63.0/68.7/70.9/69.1/81.2；全预算臂 `budget=8192 swaps=3372 deferred=0 coverage->0.9936`，热集生效前 64.4/62.1，生效后 **83.6/87.7/86.9/86.9**。两臂均出现 active shrink 8→7（resident=none，graphs preserved）。
  - state8 k12 单 lane：全预算 pre-shrink **119.7/131.9/135.7**（accept 100/319=31.3%、99/326=30.4%、101/303=33.3%），active shrink 8→7（resident=present）后 95.1/107.0/107.9（90/423=21.3%、93/388=24.0%、94/374=25.1%）；accept 计数与 cap 臂逐项相同（bit-exact）。cap 臂同 build pre-shrink 123.7/126.0/128.5，shrink 后 95.2/108.2/104.8（同 accept 计数）。
  - C8 8 并发 k12（state8 启动，预请求触发热集轮后 8 并发）：全预算 `swaps=4119 coverage 0.8813->0.9946`，单 lane decode 106.6/87.1/85.7/82.4/61.1/60.1/68.0/82.9（mean 79.2），accept 26.0/26.7/30.8/28.0/21.3/21.3/21.4/20.1%（合计 360/1536=23.4%），free end 1324.6MiB、WDDM off；cap 臂 run coverage 0.9081、mean ~67.3（较早同 build env=0 single sample mean 63.2；并发受输出长度/合并批影响，方差较大，但全预算无回退）。
- 新默认 build（repo-current `ninfer-serve.exe` 2027-01-02 00:03:24，`controller recipe: ok`）复测：
  - state8 no-spec 默认：热集前 60.7/59.3，热集后 **89.8/88.9/88.9/88.7**（coverage 0.8405->0.9936），active shrink 8→7 后仍 ~89。
  - state4 no-spec 默认 vs `NINFER_HEAT_SMOOTH_BUDGET=1`：默认热集后 **86.3/87.8/90.1/89.7**（coverage->0.9936）vs 旧 cap 69.1/73.3/68.9/81.5（coverage->0.8722）→ 多 lane 几何同样受益 +20-25%。
  - state1 no-spec 默认：121.8/108.4/108.8（coverage 0.7872->0.9876；state1 的 active_lanes=1 在旧公式下本来就是全预算，语义未变；live release 同场景 134.6/112.4）。
  - state8 k12 单 lane 新默认：**119.7/131.9/135.7** pre-shrink → 95.1/107.0/107.9 post-shrink，accept 同上（bit-exact）。
- k12 state1 host-launch 诊断（`v12_s1_d12_probe`，stage/ensure/spec-round 探针全开）：columns=13 时 `[ffn]` 0.65ms/layer（route 0.299ms，ensure 0.288ms，ensure 全部记在 `fetch` = route ids D2H + `cudaStreamSynchronize(stream)` + host count 循环）；mixer attn 0.22-0.49ms + post 0.03ms；`[spec-finish-t]` launch 29.6-40.2ms、wait 0.001-0.003ms，decode 117.8/121.7（探针开销）。即每轮 40 层的 ensure 同步点（~11-16ms GPU 等待+host）是下一步降低 eager Finish 提交时间的主要目标；GPU 单层耗时与 host 提交都需压到 ~0.55ms/layer 以下才可能达到 180-220 tok/s。
- 当前状态：live 已恢复为 release 旧构建（默认仍为旧 cap 行为，待 release 更新后吃到新默认）；R4b 仍为 opt-in。

## 14. k12 host-launch 优化（task-108，2027-01-02 00:59）

- 代码（`expert_stream.{h,cpp}` + `ffn.cpp` + `tests/runtime/test_verify_host_leg_switch.cpp`）：
  - `RouteIdsPipeline::issue` 从 4 次 CUDA API（eventRecord(router_done)+streamWaitEvent+memcpyAsync(copy stream)+eventRecord(landed)）改为 compute stream 上 `cudaMemcpyAsync(pinned)+cudaEventRecord(landed)` 两次 API；`[ids-pipe]` 计时显示 issue 实际仅 **~0.011ms**（capture 0.000/build 0.000/memcpy 0.010/event 0.001）。
  - 进程级 NINFER_* debug/开关 env 在 ffn/ensure 热路径从每层 `std::getenv` 改为 static 一次读取；修复 `devroute_debug_env`/`mask_count_env` 自引用静态初始化（原会恒 false）。
  - adaptive 路线计数单一来源：ffn 原先 fetch.ids 的 adaptive_note 循环删除，`ensure_split` 单次扫描以 `adaptive_count_weight=2` 记两条（host-leg/pinned 早退权重 1），总样本口径不变；ensure_split phase0 细分 probe `[spl-p0]`、`[ensure-covered]` 诊断（`NINFER_ENSURE_COVERED_DEBUG`）默认零开销。
  - `covered` 快速返回判定：不再因 `placement_mode` 无条件 false；placement_mode 下要求各 run 的 placement 已发布且 step/hot/prefetch generation 与 cache 当前一致，再加原有逐 route×run `expert_slot && offset` ready 检查；全部 route 已驻留时跳过 fill/install/upload/tail（池 slots 与已发布地址不变）。**回滚了一项实验**：verify-wide 改用 host static seat plan 补集作 device core 会导致 decode route 仅 ~65-90/104 驻留、其余落 host alias（PCIe），GPU 拖慢到 ffn 4ms/层、decode 18 tok/s（v14），已恢复 P4.6b 原条件（仅 decode_step_）。
- GPU 结果（repo-current build 00:27:42 phase1 / 00:46:47 phase2）：
  - phase1 探针臂（同 v12 env/args）：decode 117.8/121.7→**127.5/134.6**（accept 100/319、99/326 不变），launch avg 37.8→34.8，`[ffn]` cols13 0.65→0.593，`[route split]` pre 0.049→0.026。干净臂：126.9/132.6/134.7（原 127.0/129.7）。108K k5 长跑：prefill **3.80k/4.07k**，cached decode 82.8/80.0。
  - 探针分解纠正：`[ensure]` 的 fetch 桶=整个 ensure_split（split 形态在 ensure() 早退跳过 probe.mark(1)）；真实 `[spl]` 稳态 decode total≈0.19-0.28ms/层 = head/note/set ~0.015 + fill 0.02 + install 0.045 + upload 0.06-0.12 + tail 0.08；`[spl-p0]` entry/seats/capacity/paths/route/count≈0.01，other≈0.2。
  - 关键发现：热集 round 1 在启动/warmup 后完成（coverage 1.0000，但基于 prefill 热样本）；decode 期间默认显式 profile 的 device pool 对 verify 13 列 route 仍有 ~7/104 不 ready，因此 covered 仅偶尔命中；12s idle 后 `[hot-set]` **round=2** 用 decode 热样本重选（coverage 0.7825→0.9772），之后 `covered=1 ... ready=104/104/104`，`[spl]` 降到 **0.010–0.047ms/层**（fill/install/upload/tail=0），`[spec-finish-t]` launch 后段 20.5–29ms（avg last12 27.9ms），round≈33ms；v16 adapt2 req#7/#8 decode 121.0/127.3（accept 25.1/26.8%）。说明 `covered` + decode 适配热集可把 ensure 从 ~0.25 降到 ~0.01ms/层（~9ms/轮），但热集 round 2 只在足够 idle 后触发。
  - `NINFER_PREFETCH_PREDICT=0`：无收益（verify 路径 `predict_next!=nullptr` 使 `ids_pipeline=false`，仍走 blocking `fetch_ids_only`；decode 128.0/130.6，route split ids 0.275-0.348ms）。
  - 回归（build 00:46:47）：state8 no-spec 热集后 **96.4/98.4/95.1/97.8**（coverage 0.9936，active shrink 8→7 后仍 ~96-98）；state1 no-spec 123.0/113.0/111.3（coverage 0.9881）；108K k5 长跑 prefill 3.72-3.74k/4.01-4.02k，同热态 release 旧二进制 3.71k/4.00k → 无回归；长 cached decode release 73.5/79.2/71.7 → 新 build **83.2/85.7/82.1**（+12%）。
- 剩余杠杆：verify 每层 `fetch_ids_only` 的 ids_ms≈0.26-0.28ms 是阻塞 D2H（pageable 目标排空 compute stream 到 router）等待 GPU router/attention，不是 API 成本；~10-11ms/轮。下一步需让 verify 不必在 FFN 前等 router：评估将 RouteIdsPipeline 真正用于 verify（当前被 predict_next/pred_ring 条件禁用）或 DEVROUTE 预测放置对 verify 的可行性/预测 miss 重做代价；另评估让 decode 热集在首次 decode 后更早重选（现在要等 idle round 2）。目标 state1 k12 180-220 仍未达（当前 127-135 clean）。

## 15. Round 6：DEVROUTE verify 实验（弃用）与热集 cooldown 实验（2027-01-02 01:08）

- **DEVROUTE verify 实验**（临时改 `expert_stream.cpp`：`if (decode_step_)` 的预测记录扩展到 `verification_wide && NINFER_DEVROUTE`；GPU 后已完整回滚，仓库无该改动）：
  - 原因：`ensure_split` 只在 `decode_step_` 记录 `devroute_prediction_`，verify wide 的 `decode_step_=false`，所以 `NINFER_DEVROUTE=1` 在 k12 verify 上从未进入预测放置（前次无 `[devroute]` 行）。
  - 结果（v17_s1_d12_devroute2，build 01:03:46，state1 k12 2×128）：`[devroute] layer=... missed=0 still_missing=0`，累计 layers=2832、**missed_layers=0、misses=0**（上一轮 route 列表完全覆盖本轮 104 条 route）；但 decode **13.4 tok/s**、launch avg **336ms**，`[ffn]` 6.2–6.8ms/层、`mask`（ensure_predicted+miss kernel+verdict 等待）6.0–6.6ms，mixer attn 2.0–2.2ms。说明该路径的 host/verdict/放置代价远超收益，**不可用**；预测覆盖本身不是问题，问题在 devroute 分支实现（All-subset routed_swiglu + verdict 等待 + predicted ensure 每层重建）。默认行为未改。
- **热集 cooldown 实验**（现成 env `NINFER_EXPERT_PROFILE_ADAPTIVE_COOLDOWN_MS`，无代码改动；默认 60000ms，`model_instance.cpp` L5249）：
  - 默认 60s 使 startup round1（基于 prefill/warmup 热样本）后的解码适配 round2 要等 ~60s；短请求/2.5s 间隔的 benchmark 里 round2 不出现，covered 只偶尔命中。
  - state1 k12（v18_s1_d12_cool1s，`cooldown=1000`，4×128，2.5s 间隔）：请求间隙依次触发 round3/4/5/6（swaps 3648/609/882/1065，coverage 0.8376→0.9869 / 0.9820→0.9844 / …），`covered` 生效、`[spl]` 后段 0.010–0.068ms/层；decode **128.4**（req#2）→ **143.8**（req#3）→ **149.7**（req#4，accept 33.3%）；req#5 因 accept 降到 21.3% 为 104.6。launch 后段 19.8–41ms（均值仍受 accept 波动影响），相比默认 cooldown 下的 127–135 提升约 +8–11%。
  - state8 no-spec（v18_s8_nospec_cool1s，`cooldown=1000`，6×128）：热集前 64.2/63.7；round1 后 96.5，active shrink 8→7；round2（coverage 0.9824→0.9908）后 **99.5/100.2/101.8**（此前默认 cooldown 为 96.4/98.4/95.1/97.8）。
  - 观察：cooldown=1s 时每次 idle 间隙触发一次 hot-set（2ms swap 左右，未见 decode graph release/recapture 行）；是否下调通用默认 cooldown（例如 10-15s）或采用“启动后首次 decode 适配提前、之后保持 60s 节流”的通用策略，需要下一轮在 state1/state8/C1-C8/捕获图/长 prefill 上完整 A/B 后再决定；本轮未改默认。
- 仍未达：state1 k12 180–220（当前最好 149.7 在 cooldown=1s 下；默认 127–135）；主要剩余是每层 blocking route ids 等待 GPU router/attention（≈0.27ms/层）与 mixer 提交（≈0.2ms/层）。下一步：通用热集初始适配提前策略（安全的 cooldown/触发条件，避免捕获图反复释放）+ 继续寻找 verify 路由等待与 host 提交重叠/消除的可行路径（devroute 需重新设计 mask/verdict 路径才可再考虑）。

## 16. Round 7：RouteIdsPipeline 用于 verify 的两次实验（均回退）与 block_passes（2027-01-02 01:15）

- **实验 A：`NINFER_PREFILL_PLAN=1`（现成 env，无代码改动，state1 k12，cooldown=1000，4×128/2.5s 间隔）**：
  - `ids_pipeline` 门禁被 `(predict_next==nullptr || prefill_plan_enabled())` 绕过，verify 真正走 `RouteIdsPipeline`：`[ffn] route split` columns=13 `ids 0.004 | wait 0.122-0.185 | pre 0.023-0.026`，total **0.152–0.212ms/层**（默认 blocking 为 ids 0.26/wait 0.001/total ~0.29-0.36）。
  - 但该 env 同时让 `predict_enabled()==false && prefill_plan_enabled()==true` 生效，`predict_next_layer` 在 verify 每层也执行预测 router 额外 GPU 工作；decode 降到 **118.2 / 131.9 / 140.5 / 98.2**（cooldown=1s 基线同 prompt 为 143.8/149.7/104.6），launch 尾部更高。**未采用**（不能仅凭 route split 变短判断整体收益）。
- **实验 B：窄化 `ids_pipeline` 门禁（改 `ffn.cpp`：`predict_next` 非空但预测/预测环实际未启用时允许 pipeline，prefill_plan 语义不变）**，build 01:11:19，GPU 后已完整回滚（当前仓库 clean at `f839bdd3f`/code `78e57495e`）：
  - 默认臂（2×128）：route split columns=13 `ids 0.004-0.006 | wait 0.336-0.344 | total 0.375-0.378`，比原 blocking（ids 0.26+wait 0.001≈0.29）**更差 ~0.09ms/层**；decode 121.6/128.3（原 127.4/129.7），launch tail 26.1–28.2 为主但平均略升。
  - cooldown=1s 臂（4×128）：decode 137.3/143.0/99.5（基线 143.8/149.7/104.6），route wait 0.167-0.183。原因：`RouteIdsPipeline::consume_now` 的 `cudaEventSynchronize` 等的是 compute stream 上的 router+copy，GPU attention/router 执行时间并不会被 event 替代消除，event 等待反而比 pageable D2H 阻塞 + bounce 略贵；本质是 GPU 依赖而非 API 成本。
  - 结论：`RouteIdsPipeline` 不适合作为 verify 的加速路径（其原本用途是 prefill/非预测 decode 的跨层重叠）。
- **实验 C：`NINFER_DFLASH2_BLOCK_PASSES=2`（cooldown=1s，4×128）**：accept 计数与基线逐项相同（100/319、99/326、101/303、90/423），decode 140.9/147.5/105.6（基线 143.8/149.7/104.6），launch last10 22.4–47.4ms → **无收益**，未采用。
- **Round 7 结论与限制**：covered 生效后 k12 round≈33ms、launch 后段 20–29ms；tokens/round = 1 + k×accept（accept 30–33% → 4.6–5.0）；要达到 180–220 需 round ≤21–27ms 或更高接受率。每层 ~0.27ms 的 route 读回等待是 GPU attention+router 串行时间，无法靠换 D2H/event 形式消除；下一步需要 GPU kernel/attention 提速、可用的整步图/捕获执行形式，或提高 tokens/round（drafter/tree/接受率），以及把热集初始 decode 适配提前的通用策略（需先做多配置/捕获图安全 A/B）。本轮无代码改动（仅文档），live 保持 release 二进制运行。

## 17. Round 8：热集早期 decode 适配默认化 + live-style k5 达 196 tok/s（2027-01-02 01:32）

- **host-leg 宽 verify 归因**：`NINFER_VERIFY_HOST_LEG=1` 时 `[layer]` columns=13 只有 **0.12–0.13ms/层**（host 提交极快），但 `[spec-finish-t] launch` avg 209.9ms（host 跑在 GPU 前面，launch 计时包含了最后的 GPU 等待）→ 慢在 GPU 侧 routed_swiglu host-leg 形式（mapped host alias/flags 访问），不是 host 开销；不采用。
- **热集 cooldown 早期适配 A/B**（现成 env `NINFER_EXPERT_PROFILE_ADAPTIVE_COOLDOWN_MS`，默认 60000ms）：
  - release 二进制 k5（live 同款，state1，4×128，2.5s 间隔）：默认 **124.1/126.6/131.5/119.4**；cooldown=1000 **146.1/146.2/134.4**；cooldown=3000 **150.3/148.2/126.9**（req#2/#3/#4 accept 95/160、98/142、94/163 计数与 default 完全相同）。热集 round3/4/5/6 在请求间隙触发（coverage 0.8585→0.9935、0.9902→0.9914…）。
  - 当前 build（含 task-108）同一 A/B：DFlash2 k5 默认 cooldown 新 build **139.3/196.1/191.1/172.8**（accept 95/160、98/142、94/163；req#3/#4 round ≈20–23ms）；DFlash2 k12 clean 141.6/143.5（accept 30.4/33.3%）；state8 no-spec **96.4/95.8/96.9/100.8**（coverage 0.9936→round2 0.9908，active shrink 8→7 后仍 ~97–101）；state1 no-spec 119.3/119.1（与默认同量级）。
  - MTP：k3（SPEC_COST=0，cooldown=3000）**111.4→188.5/171.2/143.4**（accept 75% 左右）；MTP k12 固定宽帧 87.3/97.6/113.0/87.0；**MTP k12 默认自适应窗口 116.2→148.9/138.3/111.9**（accept 46–48.5%，实际多选 low=k6 帧，故不是有效 k12）；MTP k12 + NOHR=1 捕获图路径 15.8 tok/s（WDDM/图失败，弃）。
  - 默认配置下未见图释放/重捕（KV residency 使 whole-step graph 跳过；hot-set idle 过渡为 `graphs=eager prefix_cache=preserved`，每次 swap ~2ms）。
- **代码改动**：`src/runtime/engine/model_instance.cpp` 两处 `NINFER_EXPERT_PROFILE_ADAPTIVE_COOLDOWN_MS` 默认 60000→**3000ms**（通用框架默认，env 仍可覆盖；用于让启动 prefill 种子后的首次 decode 适配在下一个请求间 idle 触发）。构建四个 release 目标成功：ninfer-serve/ninfer 01:29:16–25、ninfer-perplexity 01:29:30、bench/ninfer_bench 01:29:35。
- **仍未达**：state1 **k12** 180–220 未达（DFlash2 k12 clean 最好 143.5；MTP k12 148.9 实为 low=6；MTP k3 188.5 但非 k12）。DFlash2 k5（live 实际配置）已进入 180–220 区间（191–196 tok/s，短 chat，accept 59–69%）。下一步：将已验证的 task-106/107/108 + cooldown 默认改动更新进 release 并重启 live；继续探索 k12 的 round 成本（每轮 columns=13 的 GPU/host 成本约 33–40ms）或接受率提升。
- **release 更新与 live 实测（2027-01-02 01:34）**：release 四个程序已更新到 commit `bdf3913ce`（manifest 备份 manifest.task227.bak.json；SHA256SUMS 更新；serve sha256 `162ed9c8d0222380…`、ninfer `83f4e25920b61ab8…`、perplexity `7d9b6e44f85a4c53…`、bench `9d575381265e36f1…`；manifest 新增 task228 并记录 livePid/liveConsolePid）。live 由 console API 重启：pid **98408**，release exe 2027-01-02 01:29:16，console pid 85568。live 实测（warmup + 4 条 short chat 128 tok，2.5s 间隔）：req#2–5 decode **128.1 / 134.5 / 164.8 / 179.4 tok/s**（accept 96/153、90/179、94/158、95/158），热集 round2–5 自动适配（generation 5、coverage 0.9903），free 1991.6MiB、pool 12782.25MiB、QSA 32768/131072、WDDM off；更新前同机 release 为 124–131 tok/s。R4b opt-in 默认仍关；1M/C8×1M GPU 门禁仍待。

## 18. Round 9：受控高接受率 prompt 下 k12 达成 180–220；no-spec state1 仍 ~121–125

- **受控 prompt**：`Count from 1 to 300, one number per line. Output only the numbers.`（42-token prompt，greedy 128 tok，prompt 可预测 → 接受率高）。使用 release bdf3913ce 同源构建（01:29:16）与默认 cooldown=3000。
- **DFlash2 k12 state1（C8 recipe，`--state-slots 1`）**：req#1–3 decode **192.8 / 196.9 / 219.3 tok/s**（accept **110/189=58.2%、109/201=54.2%、109/201=54.2%**，均 >22%）；req#1 cold prefill 192.8 亦达标，req#2/#3 有 85.7% prompt cache（checkpoint）。达到目标 **180–220**。同 prompt 用 `NINFER_STATE_PROFILE_QSA=0`（QSA 16K/32K construction）为 199.2/195.2/221.9，与 small 档 32K/131K 的 192.8/196.9/219.3 基本一致 → 之前 state8 单 lane 更快不是 QSA 窗口差异。
- **DFlash2 k12 state8 单 lane（`--state-slots 8`，同 prompt）**：decode **199.8 / 282.8 / 312.8 tok/s**，accept 110/189=58.2%；注意 req#2/#3 `cache 0%`（TTFT 314–325ms 含完整 prefill），server 的 decode 指标按 total-TTFT 计算，故高于 state1（state1 req#2/#3 有 checkpoint 命中 TTFT 93–97ms）；cold req#1 199.8、总墙 1.2s / 0.77s / 0.71s。均远高于 80–110 下限且 accept>22%；早期 Fibonacci 类 prompt 下 post-active-shrink 为 95–108 tok/s/accept 24–25%，落在目标带内。
- **无投机 state1**（同计数 prompt）：C8 recipe decode 113.5/121.1，C1 recipe（EC14900，`--max-concurrency 1`）118.5；开 `NINFER_HOST_LEG_LAYER_GRAPH=1`（host-leg 单列层图）后 C8 123.7/122.8/125.3、C1 123.5/121.3。**仍 <130**。隔离 serve 的 C1/部分首请求出现 total 2.4–2.9s 但 engine-wall 仅 0.4–0.5s（decode 指标被压低至 56 tok/s 左右），steady req#3–4 才回到 118–125。
- **探针对比**：计数 prompt k12 state1 与 state8 探针臂的 `[layer]` 均 0.45–0.46ms/层（mixer 0.14 + ffn 0.31–0.32）、launch 稳态 22–25ms，host 提交成本相同；state8 解码指标差异来自 prompt cache/TTFT 口径与 geometry 下 checkpoint 命中差异，不是 host 层成本变快。
- **状态**：live 已恢复为更新后的 release（pid **103296**，free 2133.6MiB、pool 12782.25MiB、QSA 32768/131072、WDDM off）；manifest task228 livePid 已更新。代码 master `f8a91503c`（文档）/代码 `bdf3913ce`，repo-current master 已同步。

## 19. Round 10：无投机 state1 时序探针与 >130 缺口（2027-01-02 01:48）

- **时序探针**（C8 state1 无投机，计数 prompt，`NINFER_STAGE_TIMING=1 NINFER_DECODE_GPU_GRAPH=1 NINFER_HOST_LEG_LAYER_GRAPH=1 NINFER_LAYER_GRAPH_REPORT=1`，v27）：decode 稳态 `[layer]` columns=1 **0.13–0.14ms/层**（mixer 0.03 + ffn 0.10；`[ffn]` route/ensure/mask/device/cpu=0、shared 0.1），40 层 host 提交约 **5.3ms/token**，layer graph `captures=40 replays=40`（每层 host_leg_form 包裹 routed_swiglu）；实际每 token 墙 ~8.1–8.2ms → **主要是 GPU/每 token 计算**（40 层 attention+MoE GEMM），host 提交已不是瓶颈。计数 prompt no-spec 稳态：C8 113.5/121.1（v24/v27），C1 118.5（v24 C1）。
- **组合尝试**：
  - C8 + `NINFER_HOST_LEG_LAYER_GRAPH=1`（v26）：123.7/122.8/125.3（req#1 有 2.9s total/0.5s engine-wall 的启动停顿）。
  - C1(EC14900) + `NINFER_HOST_LEG_LAYER_GRAPH=1`（v26）：123.5/121.3（req#1/#2 有 2.4–2.7s total 停顿）。
  - C1 + `NINFER_EXPERT_PROFILE_ADAPTIVE_COOLDOWN_MS=60000`（v30）：119.2/127.0；再加 layer graph 6 次请求（v31）：119.5/119.7/125.3/120.3（req#1/#2 仍 2.4–2.8s 停顿）。
  - compact R4b + EC14500 + layer graph（v28）：119.1/119.3（coverage 0.9999/1.0000），无增益。
  - C1 Fibonacci 256-token（v29，cooldown=3000）：72.5/116.4/61.5（req#1/#3 有 ~2s 停顿）。
- **发现的风险**：C1 no-spec 捕获 whole-step ordinary graph families=8；hot-set idle 过渡会触发 `release_decode_graphs_for_memory` + `recapture_decode_graphs_for_memory`，日志见多次 `decode graphs recaptured ... ordinary graph families=8`，其中一次 `decode graph recapture failed: bad allocation (eager until restart)`；首请求/重捕期间总墙多出 ~2s（decode 指标被压低到 56–61）。默认 cooldown=3000 会让这种重捕更频繁；live DFlash2（eager，无 decode graph family）不受影响，但 C1/no-spec 捕获图模式需要后续把“热集早期适配”限定在不触发捕获图频繁重捕的条件（或热集过渡不释放整步图）。
- **结论**：无投机 state1 稳态仍 **119–127 tok/s**（最好 127.0），未稳定 >130；剩余 ~0.4–0.8ms/token 在 GPU token 计算，需要 kernel/attention/MoE 级优化或更优执行形式。live 已恢复（pid **104208**，free 2132.5MiB、pool 12782.25MiB、QSA 32768/131072、WDDM off）；manifest task228 livePid 已更新。代码 master `9cc40d59a`（文档）/`bdf3913ce`（代码）。

## 20. Round 11：无投机 state1 GPU 层拆分 + 条件化热集 cooldown 消除捕获图反复重捕（2027-01-02 01:54）

- **GPU 层拆分**（C1 no-spec counting prompt，`NINFER_LAYER_GPU=1 NINFER_DECODE_GPU_GRAPH=1`，v33）：`[layer-gpu]` 每层 GPU 0.15–0.35ms；QSA 类层约 0.32–0.35ms、GDN 类约 0.16–0.18ms（约 10 个 QSA 层各多 ~0.15ms，合计 ~1.5ms/token），40 层合计 ~9ms；注意 `NINFER_DECODE_GPU_GRAPH=1` 每步 event sync 会拉低 GPU 时钟（step mean 8.4→15ms），只作相对拆分。无投机 state1 稳态最好 **127.3 tok/s**（C1 conditional 122.0/127.3），仍 <130；剩余缺口在 GPU token 计算（QSA 层 + MoE GEMV）。
- **条件化 cooldown（commit `727c29943`）**：`model_instance.cpp` 两处默认改为 `(program != nullptr && program->has_captured_decode_graphs()) ? 60000 : 3000`，env `NINFER_EXPERT_PROFILE_ADAPTIVE_COOLDOWN_MS` 仍显式优先。
  - C1 no-spec（有 whole-step ordinary graph families=8）：整个 4 请求 run 仅启动时释放/重捕一次，无反复重捕、无 `bad allocation`（此前 cooldown=3000 每次 idle 触发重捕）；steady **122.0/127.3**。
  - DFlash2 k5（eager，无捕获图）：仍每 2.5s 间隙适配：144.2/**200.0/187.9**/170.8 tok/s（accept 95/160、98/142、94/163 不变）。
  - 四个 release 目标已重建并更新 release（commit `727c29943`：serve sha256 `b5765f4a66c6dc85…`、ninfer `05b73169b898dca8…`、perplexity `94acd57b5733da84…`、bench `d514a4bbf1cef718…`；备份 manifest.task228.bak.json；新增 task229；SHA256SUMS 更新）。
  - live 已重启（pid **82236**，console 85568，release exe 01:53），实测短 chat（2.5s 间隔）：req#2–5 decode **127.3 / 138.4 / 174.7 / 190.3 tok/s**（accept 96/153=62.7%、90/179=50.3%、94/158=59.5%、95/158=60.1%），热集 generation 5、coverage 0.9892，free 2152.3MiB、pool 12782.25MiB、QSA 32768/131072、WDDM off；live 已稳定进入 180–220（k5）。
- **仍未达**：无投机 state1 >130（稳态 122–127）；R4b 1M/C8×1M GPU 门禁（opt-in 默认关）。

## 21. Round 12：无投机 state1 decode 快路径开关 A/B（未稳定过 130）

- C8 recipe 比 C1 多三个 decode 快路径 env（`NINFER_MOE_TOKEN_FAST=1`、`NINFER_Q5_C8=1`、`NINFER_DEC_Q8_SHARED=1`，仅 batch/token_fast profile 下发）。在 C1(EC14900)+whole-step graph 上显式开启三项，计数 prompt 128 token：
  - 4 请求：req#1/#2 55.0/54.6（启动图捕获/重捕 2s 停顿）；req#3 118.0；req#4 **130.4**。
  - 6 请求重复：req#1–6 = 57.3/56.8（启动停顿）、125.7/118.5/127.3/126.1（稳态 ~118–127，未稳定 >130）。
  - `NINFER_MOE_TOKEN_FAST=2`（depth-2 软件流水）：req#3–5 = 119.0/123.1/120.0，更慢。
- GPU 层计时（r11/r12）：`[layer-gpu]` 40 层合计 **9.41ms**（在 `NINFER_DECODE_GPU_GRAPH=1` 每步 sync 降频下；step mean 初始 8.4–8.9ms），QSA 类层 ~0.32–0.35ms、GDN 类 ~0.16–0.18ms；稳态 token 墙 ~8.0ms。无投机 state1 已达 config/host 层极限（host 提交 5.3ms 可与 GPU 重叠），>130 需要把 token GPU 时间从 ~8.0ms 降到 ≤7.69ms（−0.4~0.5ms，约 −5%），属 QSA attention / MoE GEMV kernel 级优化（如降低 QSA 层 ~0.15ms/层的额外开销）。
- 本轮无代码改动。live 已恢复 pid **32576**（free 2132.7MiB、pool 12782.25MiB、QSA 32768/131072、WDDM off；release 727c29943 不变），manifest task229 livePid 已更新。

## 22. Round 13：QSA Op GPU 拆分与 warmed C1 无投机复测（2027-01-02 02:02）

- **QSA Op GPU 计时**（C1 no-spec，`NINFER_QSA_OP_TIMING=1`，计数 prompt，32 token，v36）：QSA 层 `[qsa-t]` gpu 拆分 prep≈0.01ms、indexer≈0.01–0.02ms、**gqa 0.05–0.19ms**、tail≈0.02ms；host 侧 prep/idx/gqa 各 0.02–0.04ms。indexer 开销极小，短上下文裁 indexer 无收益；layer-gpu 中高值层（0.32–0.35ms）部分反映首个请求时 hot-set coverage 0.78 的 host-alias 专家读取与 gqa 波动，而非单纯 QSA 额外开销。
- **warmed C1 no-spec**（v38：warmup 8 tok + 8s idle 后 4×128，计数 prompt，C1 recipe 无 extra tokenfast 开关）：warmup req decode 123.2；随后 req#2/#3 仍出现 `devwait 2.0s`（whole-step graph capture/recapture + 首次 hot-set round1），decode 58.4/55.2；round1 coverage 0.7927→0.9993；req#4/#5 稳态 **129.1 / 122.9**（与之前 C1+tokenfast 6 请求的 125.7/118.5/127.3/126.1 及单次 130.4 一致）。
- 结论：无投机 state1 所有可用配置开关（C1/C8 recipe、token_fast=1/2、host-leg layer graph、whole-step graph、QSA 16K/32K vs 32K/131K、compact+EC14500、cooldown 3000/60000、warmup/空闲）均试过；稳态平台 **~119–129 tok/s**，单次最高 130.4（±4% 波动）。与 >130 目标差约 0–5%，根因是 token GPU 时间 ~8.0ms（要求 ≤7.69ms），需要 MoE GEMV / QSA gqa kernel 级优化，不是配置/调度/host 提交问题。
- 本轮无代码改动；live 已恢复 pid **91560**（free 2133MiB、pool 12782.25MiB、QSA 32768/131072、WDDM off；release 727c29943 不变），manifest task229 livePid 已更新。

## 23. Round 14：MoE token kernel 调优开关 A/B（均未稳定过 130）

- `token_swiglu.cu`（q4native decode token kernel）已有 opt-in 调优：`NINFER_MOE_TOKEN_TIGHT=1`（gate_up `__launch_bounds__(Paths*32,6)` → 48 warps/SM）、`NINFER_MOE_TOKEN_DEDUP=1`（按 expert 排序 route 调度）、`NINFER_MOE_TOKEN_SHARE=1`（同 expert 权重 shared staging，T=1 top8 互异时 group=1 预计无益未测）、`NINFER_MOE_TOKEN_PATHS=4`（alternate tiling，注释称 C8 默认 Contributions 更快）、`NINFER_MOE_DOWN_ROWS`。C8 recipe 默认 `MOE_TOKEN_FAST=1`（Paths=Contributions, Fast=1）。
- C8 no-spec state1 计数 prompt 4×128（req#1 均 ~49.6 启动停顿；req#2–4 稳态）：
  - `NINFER_MOE_TOKEN_TIGHT=1`：117.3 / 122.5 / **129.2**
  - `NINFER_MOE_TOKEN_DEDUP=1`：115.4 / 125.5 / 120.9
  - `NINFER_MOE_TOKEN_PATHS=4`：123.1 / 116.6 / 122.5
  - `NINFER_MOE_TOKEN_FAST=0`：120.2 / 124.3 / 119.8
  - 基线（C8 默认）：113.5 / 121.1（另一轮带 layer graph 122.8–125.3）
- 结论：四个变体均在 116–129 的 run-to-run 噪声内，TIGHT 单次 129.2 最好但无稳定 >130。结合 r12/r13：无投机 state1 稳态平台 ~119–129 tok/s（单次最高 130.4），token GPU ~8.0ms vs 目标 ≤7.69ms；所有配置/调度/host/kernel 开关（recipe、token_fast/PATHS/TIGHT/DEDUP、layer graph、whole-step graph、QSA 窗口、compact+EC、cooldown、warmup）已试尽，进一步提升需真正改写 MoE GEMV 或 QSA gqa kernel 以削减 ~5–8% GPU 时间，非本轮可完成的开关调优。
- 本轮无代码改动；live 已恢复 pid **85380**（free 2130.8MiB、pool 12782.25MiB、QSA 32768/131072、WDDM off；release 727c29943 不变），manifest task229 livePid 已更新。

## 24. Round 15：C8 无投机 cooldown 对照与 TIGHT 6 请求复测（确认平台 ~120–129）

- **C8 no-spec + `cooldown=60000`**（v40，计数 prompt，5×128）：稳态 req#2–5 = 124.1 / 115.9 / 117.7 / 117.5；与默认 cooldown=3000（C8 eager，tight 臂等 122–129）同量级，说明早期热集适配/间隙重排不是无投机 state1 的拖累（[pivot] 稳态 upload=0、materialise 0.1ms）。
- **默认 vs `NINFER_MOE_TOKEN_TIGHT=1` 6 请求对照**（v41，C8 no-spec，计数 prompt，128 token，2.5s 间隔）：
  - 默认：r1=49.8（启动停顿）r2=117.9 r3=118.6 r4=110.5 r5=124.2 r6=125.2 → r3+ 平均 **119.6**。
  - TIGHT=1：r1=50.0 r2=128.3 r3=118.1 r4=116.6 r5=117.8 r6=128.6 → r3+ 平均 **120.3**。
  - 无实质差异；此前 TIGHT 单次 129.2/130.4 属 run-to-run 噪声（约 ±4–5%）。
- 结论：无投机 state1 稳态平台 **~120–129 tok/s**；所有配置/recipe/kernel 开关与 cooldown/预热变体均已试尽，确认瓶颈为 GPU token 计算（MoE GEMV + QSA gqa + GDN/mixer，每 token ~8.0ms vs >130 需 ≤7.69ms）。超过 130 需要真正的 kernel 级优化（例如将 routed expert GEMV 或 QSA gqa 削 5–8%），属独立内核工程，不是本轮可完成的开关/调度调整。
- 本轮无代码改动；live 已恢复 pid **83332**（free 2134MiB、pool 12782.25MiB、QSA 32768/131072、WDDM off；release 727c29943 不变），manifest task229 livePid 已更新。

## 25. Round 16：graph decode 主机侧定位与优化（commit `593e4739d`；host 1.0→0.34ms/token，无投机 state1 稳态 125–135）

- **内核级剖析（nsys profile，eager 模式 `NINFER_ORDINARY_GRAPH=0`，两次 32/64 token 运行）**：稳态干净 token kernel 合计 ~5.8ms（eager 观测）；其中 MoE `token_gate_up` 仅在全驻留时 ~0.014ms/层（10MB/层→~714GB/s）、`token_down` ~0.0085ms/层（~765GB/s），HC `up_mma_mix`/`bf16_a16_gemv` ~6.6/6.2µs/次（~650GB/s）、LM head `q5_rowsplit_gemm_simt` 0.357ms（~940GB/s）——大量 kernel 已贴近带宽；慢 token 的 gate_up/down 从 0.014→0.07–0.26ms 是 **host/静态 seat 外的 MoE 专家（PCIe 读取）** 所致。nsys graph-node 模式不记录图回放 kernel 时长。`NINFER_STAGE_TIMING` 每轮 cudaEvent 会破坏整步图（v51 decode 降到 60），不能用于稳态；`NINFER_TOKEN_PHASE` 仅 CPU 时钟安全。
- **`[tphase]`（v52/v53，C8 no-spec 稳态图 decode）**：outside 0.07ms、ple 0.06ms、**launch 0.92ms**（其中 `refresh`=0.74ms、`batch`=0.17ms）、sync 5.9–6.5ms、book 0.02ms。request JSON 的 `decode.host_exposed_seconds` 优化前 **1.02ms/token**（device_wait 6.6–7.4ms）。
- **根因**：(1) `decode.cpp` 每步对 40 个 split MoE 流调用 `refresh_split_placement`，后者对 120 个 run（40 层×3 bank）各做 256 专家 pool slot 扫描 + host tier 快照 + 掩码表构建，即使静态 seat 下集合没有变化，仍耗 0.74ms/token；(2) `graph_doorbell` 循环内每层调用 `std::getenv("NINFER_MASK_COUNT")`，Windows `getenv` 遍历环境块 ~4µs/次 ×40 ≈0.16ms/token；另外 `decode_ordinary_batch` 还有 ~20 处每 token 的 `std::getenv`。
- **代码改动（commit `593e4739d`，通用无模型特判）**：
  - `expert_stream.{h,cpp}`：`Run` 记录上次发布的 host 代际（`pub_host_slot/pub_host_layout/pub_placement_host/pub_ring_active`）；`publish_split_run` 末尾记录 host 代际并 `refresh_all_fast_=false`（任何显式发布——prefill/非 placement/ring——都会使缓存失效）；`refresh_split_placement` 增加 per-run 代际 fast path（cache hot/step/prefetch + host bank slot/layout + placement_mode/ring/cpu_only 条件；dev 模式仍重新 hold slots）和 stream 级 all-fast 缓存（永久静态 host seats + 无 prefetch + 无 ring + host slot/layout 与 cache layout 全局代际未变时整段跳过）。
  - `program/decode.cpp`：`decode_ordinary_batch` 中的每 token 诊断 `std::getenv` 全部提升为 `static const`（`NINFER_MASK_COUNT` 从 40 次/token → 1 次，O1/GRAPH_TRACE/STAGE_TIMING/DEBUG_LATCH/TOKEN_PHASE/POOL_*/STATE_DUMP 等同样只读一次）。
- **实测效果（同一 release/构建、受控隔离 11439）**：
  - `[tphase]` launch 0.92→**0.25ms**（refresh 0.74→**0.08ms**，batch 0.16ms），host_exposed 1.02→**0.33–0.35ms/token**。
  - C8 no-spec state1（counting prompt，max-concurrency=8，state-slots=1，5×128，v65）：req#1 51.4（启动/图重捕），稳态 **129.6 / 134.8 / 134.7 / 125.0 tok/s（平均 131.0）**，device_wait 7.09–7.69ms/token；v54（优化中间版）稳态 134.7/129.6/133.7；v63 129.7/127.9/126.9/123.2。**已首次出现多个稳态 >134 的受控测量，但 GPU device_wait 存在 ~0.5ms run-to-run 波动，>130 仍非每次必达**。
  - 偶发 `[wddm-governor] decode graph recapture failed: bad allocation (eager until restart)` 会使该 run 后续请求走 eager（host ~7.5ms/token，decode 60–70），v64 命中一次；v65 同样出现该日志但 deferred recapture 成功、host 0.34ms。该问题为既有重捕时序风险，非本次改动引入。
  - state8 无投机（v64_s8，3×96）：req#3 **105.7 tok/s**（>60）。
  - DFlash2 k12 state1（3×128）：**197.1 / 197.2 / 220.2 tok/s**，accept 110/189=58.2%、109/201=54.2%、109/201=54.2%；k12 state8 单 lane（2×128）：**203.2 / 279.5 tok/s**，accept 110/189=58.2%（>22%）。
  - MTP k12（计数 prompt，2×128）：decode 115.0/144.2，accept 92/213=43.2% 与之前一致。
  - 等价性：贪心输出与旧 release（727c29943）**逐字一致**——no-spec 计数 96 token 内容 sha256 `85ea3b72ef23…` 相同；DFlash2 k5 128 token 内容 sha256 `6f4c10c59f5c…` 相同且 accept 105/110、103/115 不变；v57 DFlash2 k5 新/旧均一致。
- **release 更新到 `593e4739d`**（`release_update5.py`，备份 `manifest.task229.bak.json`，新增 `task230`，SHA256SUMS 140 行）：serve `1007b7a3c276500b…`、ninfer `b01a35c58078c3a7…`、perplexity `b2d3d8bc9dab5e0e…`、bench `bbc224b02bc87672…`。
- **live 已重启**：pid **82056**（console pid 85568，release exe 03:03），free 2145.6MiB、pool 12782.25MiB、QSA 32768/131072、WDDM off；DFlash2 k5 短 chat（2.5s 间隔）req#2–5 decode **131.3 / 140.5 / 178.0 / 181.7 tok/s**（accept 96/153=62.7%、90/179=50.3%、94/158=59.5%、95/158=60.1%），热集 generation 5、coverage 0.9892。manifest task230 livePid/liveNotes 已更新。
- **仍未达/下一步**：无投机 state1 >130 已到边界（host 不再是瓶颈；device_wait 7.1–7.7ms = GPU kernel/MoE host-seat 读取）。要稳定 >130 需再省 ~0.3ms GPU 时间（HC up/down 或 GDN/Q8 投影 kernel 优化）或降低偶发 eager 回退；R4b 1M/C8×1M GPU 门禁仍待（opt-in 默认关）。

## 26. Round 17：GPU 时钟爬坡发现与无投机 state1 >130 收口（2026-01-02 03:16）

- **排除实验**：`NINFER_HC_FUSED=1`（hc_fused_pair 实验路径）在 C8 no-spec 下严重变慢（decode 33.9–43.8 tok/s，device 22.8ms/token）且输出不等价（77 vs 135 字节），不可用，保留默认未启用。`NINFER_DEC_HC_UP8` 仅作用于 columns 5–8（decode batch 5–8），单 lane columns=1 不适用。HC down 的 `Bf16A16GemvSchedule<2,1,1,16,4,...>` 只有 260 warps（~2 warps/SM）；HC up `Folded16x16` 128 blocks（1/SM），均 ~635–687GB/s，若要继续压 GPU 时间可换更宽 schedule 或 Tokens=1 folded 变体（需新实例化/数值验证）。
- **关键新发现（`[tphase]` 全窗口，v63）**：C8 no-spec 稳态每个 2.5s idle 后的前 ~16 个 token 平均 sync **15–17ms**（GPU 空闲时钟 240–285MHz 爬升到 boost），随后稳态窗口 sync **5.9–6.9ms/token**；而 `decode tok/s` 是整条请求平均，128-token 请求把冷启动段平均进来（v65 128-token 稳态请求 129.6–134.8，device_wait 均值 7.1–7.7ms 含前段爬坡），导致此前"边界"误判。`device_wait_exposed` 的 `begin_wait→end_wait` 含 sync 后记账（~0.02ms）与 sync 本身（tphase book=0.02）；`NINFER_TOKEN_PHASE` 是纯 CPU 时钟，可安全用于图 decode。
- **收口测量（最终 release `593e4739d`，受控隔离 11439，无投机 state1，计数 prompt，idle 2.5s，4×256 tokens）**：
  - C8 recipe（max_concurrency=8）：req#1 45.0（启动/重捕+爬坡），req#2–4 **145.0 / 141.0 / 145.2 tok/s**；request-log device_wait 6.59/6.78/6.58 ms，host 0.32/0.33/0.32 ms（合计 ~6.9ms/token）。v65 同构建 128-token 5 请求稳态 129.6/134.8/134.7/125.0（含冷启动段，平均 131.0）。
  - C1 recipe（max_concurrency=1）：req#1 启动停顿，req#2–4 **133.0 / 146.3 / 148.3 tok/s**；device_wait 7.18/6.51/6.41 ms，host 0.36/0.35/0.36 ms。
  - 结论：无投机 state1 decode 稳态 **~6.4–6.9ms/token ≈ 140–155 tok/s**，**>130 目标达成**（此前 119–129 平台是 host 1.0ms/token + 请求内 GPU 时钟爬坡平均所致）；state8 无投机 105.7 tok/s（v64_s8 req#3）；DFlash2 k12 state1 197.1/197.2/220.2（accept 58.2/54.2/54.2%）、k12 state8 203.2/279.5（accept 58.2%）、MTP accept 92/213 不变；贪心输出与旧 release 逐字一致。
- 本轮无代码改动（release/代码保持 `593e4739d`，文档提交随后记录）。live 恢复由 console API 重启（见 manifest task230 livePid/liveNotes）。

## 27. 后续修复：idle 图重捕前打开 StateImage capture slot（commit `68577bc6b`，2026-01-02 07:23）

- **根因**：adaptive hot-set 的 idle 状态转换（`engine_core.h::apply_adaptive_hot_set_at_idle`，仅 seat 变化的 `adaptive://` 转换保留 retained contexts）先 `release_decode_graphs_for_memory()` 再直接 `recapture_decode_graphs_for_memory()`，**没有先打开可保留的 StateImage capture slot**。完成请求留下的 unreferenced DeviceOnly checkpoint replica 可占满 base slot；recapture dry run 的 `reserve_reset` 抛 `std::bad_alloc` → 日志 `[wddm-governor] decode graph recapture failed: bad allocation (eager until restart)`，引擎保持 eager（host ~7.5ms/token，decode 60–70 tok/s），随后才由 `try_recapture_deferred_pool_graphs_idle` 释放 checkpoint 副本重试成功（v64/v65 均见此序列；v64 的请求仍整段 eager）。QSA host-tier resize 路径（`resize_qsa_stream_capacity_checked`）同样存在无 slot 预清理的 release→recapture 序列。
- **修复（commit `68577bc6b`，`src/runtime/engine/engine_core.h`）**：在两处已持 `resize_mutex_/execution_mutex_/queue_mutex_` 且验证 idle 的调用点，release graphs 之前若 `decode_graphs_enabled() && state_image_elastic_enabled() && !state_image_recapture_slot_available()`，先调用已持锁的 `release_state_image_capture_slot_locked("hot-set idle transition" / "QSA host-tier resize")`（优先释放 host-backed checkpoint device replica，其次 unreferenced/unpinned DeviceOnly checkpoint），再执行原有 release/recapture。
- **验证（新构建，受控隔离 11439）**：
  - 两次全新 C8 no-spec state1 counting run（v69_a / v69_b，各 5×128）：`bad allocation` 计数 0；日志出现 `[ctl] hot-set idle transition: released 0 host-backed + 1 unreferenced DeviceOnly StateImage checkpoint replica(s) to open a capture slot`，随后 `[hot-set] idle state transition applied ... graphs=recaptured`；稳态请求 host_exposed **0.34–0.37 ms/token**、device_wait 7.2–7.9ms（128-token 请求含 GPU 时钟爬坡），req#2–5 全程图 decode。
  - 贪心输出与 `593e4739d` 构建**逐字一致**：v69_a/v69_b 各自 5 个 counting 128-token 输出 sha256 均为 `6f4c10c59f5c…`（与 v65 相同）；DFlash2 k5 两请求输出相同（sha `6f4c10c59f5c…`），accept 105/110=95.5%、103/115=89.6% 不变，decode 206.3/252.6 tok/s。
- **release 更新到 `68577bc6b`**（`release_update6.py`，备份 `manifest.task230.bak.json`，新增 `task231`，SHA256SUMS 140 行）：serve `0fc6dffcf21feede…`、ninfer `cea5dbd85e22cd01…`、perplexity `2923071f012de549…`、bench `5cd45b14ed41bf67…`。
- **live 已重启**：pid **105092**（console 85568，release exe 07:18），free **1976.6MiB**、pool 12782.25MiB、QSA 32768/131072、WDDM off；DFlash2 k5 短 chat req#2–5 decode **127.8 / 123.4 / 174.3 / 188.9 tok/s**（accept 96/153=62.7%、90/179=50.3%、94/158=59.5%、95/158=60.1% 不变），热集 generation 5、coverage 0.9892。manifest task231 livePid/liveNotes 已更新。
- 下一步：评估 HC down/up 内核调度（`Bf16A16GemvSchedule` 更宽 schedule / `Folded16x1`）以继续压缩稳态 GPU 步（当前 ~6.4–6.9ms/token，其中 HC 约 1.0ms @635–687GB/s）。

## 28. 后续评估：HC down/up 调度变体（均无可测收益，已回退，无代码改动，2026-01-02 07:35）

- 基线（release `68577bc6b`，C8 no-spec state1 counting 256-token 4 请求，v68）：req#2–4 device_wait **6.59 / 6.78 / 6.58 ms**、host 0.32–0.33ms、decode 145.0/141.0/145.2 tok/s；贪心输出 sha256 `af5309df65ee…`。
- 试验 1：`NINFER_DEC_HC_UP1=1` 使 columns=1 的 HC Up 从 `Folded16x16` 换为已实例化的 `Folded16x8`（16 token tile→8 token tile；同 K group/累加顺序，token-0 逐位一致；blocks 仍 128，但每 block 线程 256→128、warps 1024→512）。v70：输出逐字一致（sha `af5309df65ee…`），device_wait **6.73 / 6.61 / 7.00**、decode 141.3/144.0/136.5 → 无收益（略慢），已回退。
- 试验 2：HC Down `Bf16A16GemvSchedule` 改 `PrefetchDepth 1→2, PhaseUnroll 4→8`（不改累加链/顺序，逐位一致）。v71：输出逐字一致，device_wait **7.09 / 7.16 / 6.49**、decode 134.7（req#2）→ 无收益，已回退。
- 试验 3：HC Down `WeightCache::Default→Streaming`（权重跨 token 不在 L2 复用，避免缓存污染；逐位一致）。v72：输出逐字一致，device_wait **6.99 / 6.96 / 7.02** → 更慢，已回退。
- 结论：HC Up/Down 在现有调度下已接近该形状的有效带宽（~635–687GB/s），不改算术顺序的调度参数无可测收益；进一步提高需 `WarpsPerRow>1` 的 split-K（改变 fp32 归约顺序、非逐位一致，需 PPL/质量门禁）或重写 kernel。因目标（无投机 state1 >130，稳态 140–155 tok/s）已达成，不采用非逐位一致的调度改动。`perf-regress` 工作树恢复干净，release/live 保持 `68577bc6b`；live 已重新启动（pid **85404**，console 85568，free 2000.6MiB、pool 12782.25MiB、QSA 32768/131072、WDDM off；DFlash2 k5 短 chat req#4–5 decode 169.9/187.4 tok/s，accept 94/158=59.5%、95/158=60.1% 不变），manifest task231 livePid/liveNotes 已更新。

## 29. 后续核实：Flash-Next v7 full 当前性能（release `68577bc6b`，2026-01-02 07:52）

- **被测对象**：`R:\model\qwen3_8_flash_next_iq3xxs_full\qwen3_8_flash_next_iq3xxs_v7_full.ninfer`（Qwen3.8-Flash-Next GSQ-RCO，2560×320，48 层/36 GDN+12 full-attn，IQ3_XXS GGML 专家，含 vision/MTP/DFlash2；profile `...\expert-profile.bin`）。隔离 serve 11439，release exe `68577bc6b`，C1，max-context 8192，controller auto，`--wddm-evictable-budget`，无 `--vision`（vision config 未知成员 `deepstack_visual_indexes` 会启动失败）。
- **环境/启动限制（本机 64GB RAM，live 停后空闲约 42–44GiB）**：
  - clean env 缺 `NINFER_EXPERT_PROFILE` 时 family 走 `profile not found - dynamic placement`，host pin ask 29419MiB > allowance 26372MiB → FATAL；显式 `NINFER_EXPERT_PROFILE=R:\model\qwen3_8_flash_next_iq3xxs_full\expert-profile.bin` 后 ask 26707MiB（pool 15308、host static seats 46285 pinned）。Host memory guard = free phys − 12GiB：free phys 38662MiB 时 allowance 26374 < 26707 仍 FATAL；free phys 约 40225MiB 时 allowance 27937，启动成功。
  - **默认 budget 19000 + fp8 无投机**：启动成功（static seats 46285），但请求期间 free VRAM 掉到 395–670MiB < WDDM low 850 → governor enter，`runtime static seats disabled -> dynamic placement fallback`（static=0），decode 仅 **14.0–14.6 tok/s**（每请求重复 pressure）。
  - **测速用显式 env（非默认，仅本机环境绕过）**：`NINFER_EXPERT_PROFILE=...` + `NINFER_BUDGET_EXPERT_MB=14800` → expert pool 14408MiB、host static seats 47904 pinned、host ask 27638MiB、无 WDDM pressure enter，static=1。以下数字均基于该显式覆盖。
- **无投机 C1（kv fp8，counting prompt 72 tokens，5×128，idle 2.5s）**：req#1 15.4（启动/热集）、req#2 54.8、req#3–5 **64.8 / 64.7 / 65.9 tok/s**；request-log 稳态 **device_wait 5.53–5.83ms + host_exposed 9.64–9.67ms ≈ 15.2ms/token（host 提交受限）**。热集 round1 coverage 0.5651→0.9415、round2 →0.9688、round3 →0.9685（static=1）；输出正确（1\n2\n3…）。
- **无投机长 prompt prefill（fp8，C1，budget=14800）**：1152-token prompt TTFT 4.1s / prefill 536.4 tok/s；3852-token prompt TTFT 5.1s / **prefill 1.34k tok/s**（重复 fox 文本 prompt；与 12-21 IQ3 full 2.06k 的 prompt/环境/release 不同，不能直接相减）。
- **MTP k7（需 bf16 KV）**：`rk4v4` 不兼容（`INT8 grouped attention: invalid schedule/partials`），fp8 亦不支持 spec。budget=14800 时 host slots 不足（class 0 15176 < 15850 complement）→ static seats disabled，decode **20.8–21.6 tok/s**，accept 94/111=84.7%；默认 budget 19000 仍 static seats disabled（class 0 15037 < 15400；host pin ask 29696MiB），并出现 WDDM pressure enter（free 645–757MiB < 850），decode **19.7–21.9 tok/s**，accept 94/111=84.7%。即 MTP spec 在当前 64GB 机器的 host 槽容量下无法启用静态 seat，回退 window cache，~20–22 tok/s。
- **DFlash2 draft15（bf16）**：warmup 失败 `FATAL warmup failed | 2.5s | pack-native DFlash2 artifact has no DF2P pack resource`（draft 配置 `pack_native=true` 而工件无 `resource/dflash2/pack`；与 draft 数无关的配置级失败，draft 8 未再试）。当前 release 下 v7_full 的 DFlash2 不可用；12-29 旧文档的 DFlash2 30.0 tok/s 属当时引擎/工件的另一状态。
- **结论**：当前 Flash-Next v7 full 在最新 release 上（本机 64GB）受 **host 固定内存/GitHub 静态 seat 容量与 WDDM pressure** 限制明显：无投机稳态 ~65 tok/s（host_exposed ~9.6ms/token 主导，GPU device_wait 仅 5.5–5.8ms）；MTP k7 ~20–22 tok/s（static seats disabled）；DFlash2 因缺 DF2P pack resource 无法启动。Round 16/17 的 host placement refresh fast path 主要作用于 q4native 的 split groupwise-int 路径，Flash-Next 的 GGML 专家路径未显示对应收益（decode 仍 host-bound）；本次测量为 C1/ctx8192/短上下文口径，非完整 gate。live qwen4 已恢复（pid 69832，free 1962.9MiB、pool 12782.25MiB、QSA 32768/131072、WDDM off；manifest task231 livePid 更新）。

## 30. 后续（Round 19）：完整工件、按模型预算、调度优化复核与正式测试

Round 19 已重建 v7 full（DF2P pack + mmproj 展开视觉 + proposal head；`--vision` 与 DFlash2 均可用），
新增按模型推导 expert budget、qwen4exp-iq3 shipped profile 自动 seed、q8 vision shape；复核 Qwen4 调度
优化并实测 host-leg graph 对 Flash-Next 反而更慢（62 vs 65 tok/s，不采用）。完整数据、测试矩阵与残余
限制见 [round19-flashnext-complete-2027-01-02.md](round19-flashnext-complete-2027-01-02.md) 与
[round19-flashnext-scheduling-audit-2027-01-02.md](round19-flashnext-scheduling-audit-2027-01-02.md)。
