# Strata 0.2.37 源码核实：ninfer 移植与对比计划

- 日期：2026-12-22；状态：**计划/研究，不是代码移植，不含默认变更**。**当前仓库 HEAD `d2e456fac`；本次 docs 复核基线 `c2c3dabbb`**（task-25/26 的后续代码提交未纳入本 docs 复核）；含 task-17/18、task-21/T1a、task-22/T1b、task-24/R7 `f3ee696e5`、task-13/17/19/20 关闭与 task-23/task-28 docs；task-23 基线 `8234deeb5`；初版基于 final3 `308b8ce64`。
- Strata latest snapshot：`H:\TeleAgentWorks\.temp\strata-latest-7c98495a\Strata-7c98495a367b22cd968bb46f0a474058dbaf377b`（`7c98495a`，2026-12-21）；previous `strata-official` HEAD `1503ce9f3`。
- ninfer：`H:\TeleAgentWorks\ninfer-4090-port\ninfer`，**当前 HEAD `d2e456fac`（复核基线 `c2c3dabbb`）**；task-28 开始时 `94a7b0813`；task-23 基线 `8234deeb5`；final3 runtime `308b8ce64` / `ad35a24eb`。
- 输入证据：`.temp/strata_audit_qwen4.md`、`.temp/strata_audit_generic_flashnext.md`、`.temp/strata_generic_task14_review_notes.md`、`strata-release-0.2.37.md`、`strata-pr10502.md`、`strata-0.2.37-overhaul.patch`、`.temp/strata_t1/T1A_REPORT.md`、`.temp/strata_t1/T1B_REPORT.md`，以及 `docs/maintainer/qwen4-a3b-release-notes.md`、`qwen4-qsa-sparse-gqa-occupancy-redesign.md`（§260–279）、`runtime-spill-state-capability-2026-12-22.md`、`fp8-coverage.md`。
- 本计划由 `strata-qwen4-audit` 主笔；`strata-generic-audit` 已做交叉核对，下文已纳入其对 q4native/e2/Flash-Next 适用面的更正。**本任务只写 docs，没有 GPU/build/runtime 改动。**
- 口径：“源码核实”只确认路径、调用点、默认/opt-in 条件和数据面；“收益”凡未在本机测过，都是 Strata 自述或假设，不是我们的结果。**外部 Strata 数字只做假设来源，不作为我们的验收目标或 gate。**
- **最终启用政策（2026-12-22 用户指示，优先于本文件早先的“opt-in/default-off”措辞）**：所有移植任务最终目标都是 **零 env 必需**——**controller 根据证据/运行条件自动决策**，环境变量只保留为**显式覆盖、调试、opt-out**。A/B/原型阶段可以用 env 或 opt-in，但**不能以用户设 env 作为最终验收/交付形态**。下文 §3/§4/§6/§7 的最终目标据此更新；“显式 env 原型”只指实验，不是最终接受。

- **R5 layer-major：NO-GO（2026-12-22 task-37，见 §8.10）** — 不写代码；generic 设计保留 `.temp/strata_r5/R5_GENERIC_REDESIGN.md`。

---

## 0. 决策摘要

1. **0.2.37 的 4090 头牌数字不是我们的目标数字。** 4090 `Compact-v3` 的 2.24×/1.92× 是 `.strata` Q4S、Linux、`--kv int8`、DF2 的整栈成绩；不是 `.ninfer`，不是 GGUF。大增量主要来自 Q4S/q4_lite、Qwen4-35B 的 512 几何（`n_ff=512`）、QSA/GEMM 内核；不能外推到 q4native/precision/e2 或 Qwen4Exp。
2. **真正 shared-core、默认开、且能碰到我们 host-tier 的只有五类**：`CpuMoeMissPool`+PCIe share、自动 KV-spill/host pin ceiling、layer-major pp-pool 自动（重 spill+multi-chunk）、prompt-warm+零阻塞晋升、PLE 4-way→8-way LRU。它们都不是 4K 单 chunk 的端到端银弹；**其中 R4 CPU-miss 已 NO-GO、R6 auto-KV 已关闭（task-28），R7 PLE 已完成 auto/no-env**；R5 待 task27，R1/R2 为 task25。
3. **q4native 在 final3 有 host expert tier（task-16 更正，之前“无一般 host tier”的判断作废）。** 干净、无 recipe/无 profile 运行 `.temp/bench-regress/continuous/final3b_clean4k.err:62,78,83,89` 显示：family default 19000 MiB expert budget；`[ctl] host tier: mode=pinned payload=5440 MiB`；`[experts] pool=16986MiB host=0 arena=5440MiB`；`[experts] host tier slots=8160`；recipe 矩阵 `mx_qwen4_q4native_4k_c1.err:97,110,114,122` 有 pool=15977、pinned 19000 MiB、host slots=31447。源码：`NINFER_BUDGET_EXPERT_MB` 默认 19000（`model_instance.cpp:3871`），host tier 在 `short_pool` 时建（`:996-1008,1392`）。`[experts] host=0` 只表示没有 `HostExpertReader`，不是没有 host tier；`HostExpertReader` 由 `NINFER_EXPERT_HOST`/`expert_host_copy` 单独决定（`:2498-2500,313-318,574`）。**host tier 支持 prompt-warm/adaptive 的 A/B；但 `CpuMoeMissPool` 已随 R4 NO-GO 关闭、auto-KV 已随 R6 关闭，不能再列为可用项。** 不要再说“无 host tier/全驻留”；WDDM 仍可缩 pool，pool_frac/非驻留比例必须量；kernel 收益仍是单独一条线。详见 task-16 文档 `runtime-spill-state-capability-2026-12-22.md`。
4. **e2 不是 GGML K-quant。** e2 是 native per-expert `q4_g64/q5_g64` stream：30,720 个 per-expert 对象，host complement **10,800/30,720 = 35%**（release notes `:1034-1053,1074`；`model_instance.cpp:3369-3377`）。task-17/18 后：
   - **QSA streamed 默认开**（`4a8965d4a`）：262k C1 `host_tiered=1 host_total_mib=1360`、`streamed_device=791.9`、31,113-token prompt TTFT 18.0s / decode 41.7 tok/s；24-id/PPL 与 legacy 等价（主机 QSA host tier，仅要求显式 `NINFER_QSA_STREAMED=0` 回退）；
   - **adaptive 现在代码默认开**（task-18 Phase C：per-expert e2 初始化 identity + 动态 resident hot-set）；4k C1 recipe smoke：`state0 adaptive=true/bootstrap` → `state1 phase=profiled, profile=adaptive://dynamic-resident, switches=1, generation=2, coverage=1.0, route_samples=76160`；**无 static seats**，走 dynamic-resident adapter；QSA streamed 与 static 无依赖；性能是否有增益未 A/B（smoke 部分请求 wall 3.4–5.1s，不能宣称性能通过）；
   - `CpuMoeMissPool`/CPU split 曾是相关机制（32k complement 与 CPU split 半路径）；**R4/T1a NO-GO 已关闭，不再作为候选**；
   - **layer-major 不自动触发**（35% < 55% 门槛；只能显式开启/另议）；
   - PLE LRU 对 e2 适用（共享 RowReader）。
5. **Flash-Next（Qwen4Exp）**：v6 IQ3_XXS 约 70.59GiB、48 层（36 linear+12 QSA）、512 experts/top-10、PLE 27.5GB iq4_nl host tier；v5_e2 约 115.4GiB native q4/q5/q8，带 vision+MTP+DFlash2。**task-18 已关闭**：adaptive gate 六变体；**Q4X IQ3/e2v5/native 的 4k C1 learning→profiled `adaptive://dynamic-resident` 全部 GPU PASS**（task18 §279；IQ3 route77760/coverage1.0、e2v5 129600/0.9695、native 166080/0.997414；q4 e2 regression PASS）。**4K 当前实测 4052 token = 4050+2 chunk（`<2*chunk`，不会 layer-major）**。**4K 的 2.5k tok/s 没有可套用的 shared-core 直接加速项。** WDDM governor 六件 enabled（非 precision safe-floor=当前 pool 不缩）；Qwen4Exp native/e2v5 262k 走 **pageable dynamic window + 16GiB margin cap** 并 PASS；IQ3 262k static/pinned PASS（`free_after=58MiB`）；e2v5/native cap `free_after=0`、`host_total 1632`；完整 262k 真实长 prompt 仍未测；learning 后性能 cost 未 gate。
6. **task-23 的 T1c/T1d 结论**：**T1c** = 上述任务 17/18 后的状态；先前“e2/Flash adaptive 不适用、QSA streamed 关闭、Qwen4Exp 262k 未测”作废；**T1d** = Qwen4Exp 262k 的 host pin ceiling 足够容纳 1,632 MiB QSA host tier，瓶颈在 **device free 0–58 MiB**；把 QSA 32768 slots 降到 8192/4096 仅理论回收 **612/714 MiB**，且 8192 后仍低于 WDDM 700MiB 低水位、4096 的 full-262k prompt resolver 未验证。**R6 已关闭（T1d：不做；仅保留记录）**；**task-21/T1a = NO-GO（R4 关闭）**；**task-22/T1b 完成；task-24/R7 完成 auto/no-env 默认**；T2=task-25、T4=task-26、T5a=task-27 为下一波。
7. **T1a/R4 CPU-miss = NO-GO（zero-code，已关闭）**：`.temp/strata_t1/T1A_REPORT.md`（build `6812a9a86`）。IQ3 full 4K C1（maxctx 8192, maxnew 32）off/policy/both = **16.35 / 15.97 / 15.93 tok/s**（−2.3% / −2.6% = 噪声）；旧 6.38→2.48 崩塌本 build 未复现。reduced-memory diag（maxctx 4096, maxnew 16, `NINFER_SPLIT_TIMING=1`）auto 值：`layer-level=1/4145 (half=1 copy=4144)`、`acted=1 layer/4 routes`、`last m=2 m*=0.1`、`span=4732.4us@6 compute=3684.8us@6 per exp (5 GFLOPS)`；`cpu share routes=2/53613`。size-scoped span 实测使 m*=0.1（旧 global-min 57.8 µs→m*≈12 的误判已解释）→ auto 决策几乎总 copy，无 wall win；不再做 auto-default CPU-leg 实现。**C8 诊断缺失**（guard kill min_free 11922.2 < 12000，未重试）。per-quant CPU µs：v5_e2 6.8 µs/expert@t1、35B 44–62 µs/expert、IQ3 ggml ledger 4.7–5.1 ms/expert。**R4 关闭；§2/§3/§4 已按 NO-GO 更新。**
8. **T1b/R5 离线模拟已完成（task-22）**：`.temp/strata_t1/T1B_REPORT.md`。**precision 实测 32K union/sum=6.54×（417,199→63,806），95K（94,208-token 前缀）superchunk=6.59×（153,028→23,205；整段=17.96×）**；字节 32K 125.9→19.26 GiB/lane，95K 369.5→56.0 GiB/lane。**≥2× 停止规则不触发**。但 precision nonresident=5,549/30,720=**18.1% < Strata 55%**（spilled 4,578MiB≥4GiB）→ 按 Strata auto 门槛不触发。Flash-Next v6/v5_e2 的 host 指标过门槛（60.6%/76.5%），但**无真实 route trace**，仅 profile 估计 ≈8.0×；**需要 task-27/T5a 采集 32K/95K route histogram 后才谈 R5 auto**。最终目标仍 controller 自动阈值（no env），不能把 precision 变成永久用户 env-only；阈值/范围由 lead 依 T5a 与数值合同定义。
9. **R7 PLE RowReader = 已完成 auto/no-env 默认（task-24）**：`f3ee696e5` 将 8-way LRU 设为 controller auto（64MiB→58,254 sets×8=466,032 rows），预算不足自动回退 4-way；`NINFER_PLE_ROW_LRU` 仅 override/opt-out（unset=auto,0=RR4,1=force）。GPU 无 env：24-id `760 1156 682 8194…18`、PPL `1441 0.161607 1.175399` golden；`/control/state.recipe.ple_row_cache` mode=lru8/selection=auto/constructed=true；300k chars auto hit 80.229%（old RR 79.913%，explicit LRU 80.232%）；task-24 完成。
10. **task-18 学习闭环 / task-13,17,19,20 关闭**：Q4X IQ3/e2v5/native 的 4k C1 learning→`adaptive://dynamic-resident` **全部 PASS**（IQ3 route77760/coverage1.0/gen2/sw1；e2v5 129600/0.9695；native 166080/0.997414；q4 e2 regression PASS；q4native hot_set/env-lock PASS）。task-18 完成；task-13/17/19/20 关闭；**仅 Qwen4Exp e2v5 LMCache T2 未验证**（其余 T1 6/6、T2 5/6）。下一波：**T2=task-25（controller-wire）**、**T4=task-26（ffn-prefill）**、**T5a=task-27（prefill262）**；**R4/R6 关闭**。
11. **task-27/T5a 完成 + task-29 R5 Stage-0（2026-12-22 14:1x，CPU-only）**：T5a 真实 `[moehist]` 四臂：**v6 32K 7.091×（153,383→21,632）/ 95K superchunk 7.165×（432,078→60,303）；v5_e2 32K 7.496×（182,787→24,384）/ 95K superchunk 7.278×（523,754→71,966）**；全部 ≥2×（<2× 停止不触发）。auto 门槛：v6 nonresident 60.59%/61.70% + spilled 39,439/40,161 MiB ✓；v5_e2 77.34% + host_cache 6,798/6,829 MiB ✓；**precision 18.06% ✗ 只显式**。Stage-0：字节省 84.9–86.7%，但端到端只砍 ensure 份额（4K 实测 33.8%）→ **v6 32K 点估 ~1.41×（18.24 s→12.9 s）、区间 1.3–2.1×、上限 7.09×**；e2 s 未测。预注册合同（first-token KL mean≤0.01/max≤0.05、top1≥97%、|ΔPPL|≤0.10%、determinism、4K bit-exact、prefill≥1.15×）与最小原型（FlashNext v6 32K C1 env-only，先 Stage-0.5 量 s，s<0.25→NO-GO）见 §8 / `.temp/strata_r5/R5_STAGE0.md`。

---

### 0.2 task-23：T1c 当前状态与 T1d auto-KV 算术（只读，2026-12-22）

**T1c（适用面，task-23 基线 HEAD 8234deeb5；task-24 `f3ee696e5` 另注）**

| 变体 | 当前 host tier / QSA / adaptive（任务 17/18 后） | 仍缺的证据 |
|---|---|---|
| q4native | host tier 存在（clean pinned 5440MiB / slots 8160；recipe 19000 / 31447）；adaptive QSA streamed 既有 | 4K 全量 golden 回归（task-18 已过 q4native/precision static 24-id/PPL：`760 1156 682…` / PPL 0.161607/1.175399；precision 0.163670/1.177825）；host-tier 新 A/B 未做 |
| precision | host tier pinned 26973MiB；QSA streamed 既有（host_total 1360）；static seats/adaptive 既有；governor 唯一实际 shrink（18280→17807） | 无新；仍 262K cold 206.88s 基线 |
| q4 e2 | **QSA streamed 默认开**（task17 `4a8965d4a`；262k host_total 1360、streamed_device791.9、free2107.2）；**adaptive 代码默认开**、4k C1 已 profiled `adaptive://dynamic-resident`（route_samples 56320/76160 口径，switches1/gen2）；无 static seats；host tier pinned（4k 6320MiB/9480 slots，矩阵口径）；**task18 24-id/PPL/API six live PASS** | 性能 A/B 未做（部分请求 wall 3.4–5.1s）；262k 真 262k prompt 未验（当前 31k prompt）；task18 learning cost 未 gate |
| Qwen4Exp IQ3 | QSA streamed ≥128k 默认开（262k：host_total1632、streamed_device950.2、**free_after58.0**、host pinned28395）；task18 IQ3 262k C1 `PASS`（governor enabled、safe-floor=16208、无 shrink）；**4k learning PASS：`adaptive://dynamic-resident`，route77760、coverage1.0、gen2/sw1**（task18 §279）；**24-id/PPL off=on PASS** | 真 262k prompt 未测；learning 后性能 cost 未做 gate；full 262K 全套 gates 未全 |
| Qwen4Exp e2v5 | QSA streamed 默认开（262k：host_total1632、streamed950.2、**free_after0.0**）；task18 pageable dynamic + **16GiB margin cap**：free48440、cap32056、grant6055、payload56892、host_slots6002：262k C1 `PASS`（min_free34407.8，ready72.8s，dt14.6s）；**4k learning PASS：route129600、coverage0.9695、gen2/sw1**；**24-id/PPL off=on PASS** | 真 262k prompt 未测；pageable/慢边界；学习后性能 cost 未 gate；LMCache T2 未验证 |
| Qwen4Exp native | QSA streamed 默认开（262k：host_total1632、streamed950.2、**free_after0.0**）；pageable dynamic + 16GiB margin cap：free48581、cap32197、grant6072、payload54420、host_slots6309；262k C1 `PASS`（min_free40204.2，ready30.3s，dt6.89s）；**4k learning PASS：route166080、coverage0.997414、gen2/sw1**；**24-id/PPL off=on PASS** | 同上；static exact partition 不可行 → generic feasibility gate + pageable dynamic；真 262k prompt 未测；learning 后性能 cost 未 gate |

补充（task-18 完成 / task-24 完成；复核基线 c2c3dabbb，当前 HEAD d2e456fac）：WDDM governor 六件 enabled；**非 precision** 的 `adaptive_pool_floor_mib()` 返回 current pool 作为安全 floor，故 q4native/e2/Flash 不会 unsafe shrink（precision 仍 18280→17807）；Qwen4Exp native/e2v5 262k 的 pageable init 16GiB margin 来自 `06ff9ab30`（`NINFER_HOST_DYNAMIC_MARGIN_MIB` 默认 16384，clamp 8192..16384）；`task17` 的 QSA streamed 修复只影响 q4 e2，Qwen4Exp 三件原本就非 `per_expert_objects`。**adaptive 当前 code gate `model_instance.cpp:3234-3240` 已含六件、default adaptive 六件**；WDDM auto-safe 也扩到六件；Q4X recipe 在 `max_context>=4096` 被识别（只写 concurrency+keep_tail env，无 memory env）；`/control/hot_set` API 在 HEAD 六件可用（final3 无）。**R7 已由 task-24 完成：`f3ee696e5` 后 controller auto/no-env 默认 8-way LRU（64MiB→466,032 rows；小预算 auto-fallback 4-way）；`NINFER_PLE_ROW_LRU` 仅 override/opt-out；no-env 24-id/PPL golden、80.229% auto hit-rate。**（`6a88b6233` 是早期 env-gated 原型，已被 f3ee696e5 取代。）

**262k 证据不对称（重要）**：q4native/precision 有约 262k-token 的真实 prompt；**q4 e2 在 task17 后只有 max_context=262144 + 31,113 / 1,264-token prompt（streamed；修前 full262k 是 legacy paged、streamed off，不能算新默认）**；**Qwen4Exp 三件全部只测 1,293-token prompt + max_context262144**。所以文中所有“262k PASS”= **262k 配置**，不是 full 262k-token prompt 已通过。

**T1d（Qwen4Exp 262k auto-KV ceiling 算术；只用现有日志/常量，未新跑 GPU）**

当前 Qwen4Exp 262k 的 QSA 几何：12 layers、`n_blocks=65536`、`block_bytes=2176`、`n_slots=32768`（C1 默认 `min(n_blocks,32768)`，`qsa_stream_runtime.cpp:245-247`）：

| 项 | IQ3 262k 日志 | e2v5 262k cap | native 262k cap |
|---|---:|---:|---:|
| `host_total_mib` | 1632.0 | 1632.0 | 1632.0 |
| `slots_total_mib` | 816.0 | 816.0 | 816.0 |
| `index_total_mib`（leaf，不含 coarse；coarse 另 24.8） | 99.0（+coarse24.8） | 99.0 | 99.0 |
| `streamed_device_mib` | **950.2** | **950.2** | **950.2** |
| `free_after_mib` | floor run **58.0**（10:37）；cap_check run **50.3**（11:05） | **0.0** | **0.0** |
| host tier 形态/专家载荷 | pinned 28395MiB；free 47094，reserve8192 | pageable dynamic，grant6055，payload56892；free48440，margin16384 | pageable dynamic，grant6072，payload54420；free48581，margin16384 |
| host KV budget（legacy，非 pin ceiling；IQ3 floor/cap） | floor 25,928,927,232 / cap 26,660,435,968 B | 26,725,675,008 B | 26,753,138,688 B |

1. **host pin ceiling（决定 auto-KV 的 host 侧是否够）**：
   - IQ3：floor run（10:37，`free=47094`，free_after58.0）`47094 − expert payload 28395 − reserve 8192 = 10507 MiB` 可供 KV/state；QSA host 1632 占用后余 **8875 MiB**。cap_check run（11:05，`free=48496`，free_after50.3）为 `48496−28395−8192=11909 MiB`，扣 1632 后余 **10277 MiB**。按 Strata `compute_host_kv_pin_ceiling` 的 OS-only 口径（host total 64GB >34GB，`os_reserve=6144`）：floor run `47094 − (28395+6144)=12555`，扣 1632 后余 10923MiB；cap run 约 `13957−1632=12325MiB`。→ **1632MiB QSA host 足够**。
   - e2v5 / native：pageable dynamic 的 `grant` 只有 6055/6072MiB（不是 full payload），`free` 48440/48581，16GiB margin 下 cap 32056/32197。Strata OS-only ceiling（full payload 超过 avail 时 `ram_cap = avail − (os_reserve+2GiB)`，再取 40% share cap）约 **16918 / 16975 MiB**；QSA 1632 后余约 **15286 / 15343 MiB**。→ host 侧也不紧。
   - **WDDM/DXGI shared budget/usage 这些运行没有日志**（只看到 `host memory guard free/commit/allowance`，没有 DXGI 数字）；Strata 公式额外会取 `shared_budget − usage − 3GiB`，**不能声称已验证该上限**。但实证 QSA host 1632 在这些 run 已成功。**T1d 结论：host pin ceiling 不是 Qwen4Exp 262k 的瓶颈（OS-avail 口径 PASS）；WDDM 具体 cap 待读 DXGI 才能确认。**
   - **注意 residual 不是我们当前 declared host KV budget**：floor run `[ctl] host split` 的 `kv-host=25608 MiB` / `combined=54004 OVERCOMMITS FREE RAM`，cap_check run `kv-host=26306MiB` / `combined=54701 OVERCOMMITS FREE RAM`（cap_check `host_kv_budget=26,660,435,968 B`）。Strata-style ceiling 会把 host KV/state 限制在约 **10.5–11.9GiB**（含 QSA host 1,632，剩约 8.9–10.3GiB 给 host KV/state 等）。这是**安全上限/降低 overcommit**，不是“更多 VRAM/更多 KV”；不应把它当作当前 declared 25.6–26.3GiB 的额外预算。
2. **device headroom（真正瓶颈）**：`free_after` 58.0（IQ3）/0.0（e2v5/native），而 WDDM low=700MiB。`streamed_device 950.2 = slots816 + index/coarse/其他≈134.2`。
   - 每 32768→8192 slots：slots 816→204MiB，**理论回收 ≈612MiB** → `streamed_device≈338`，IQ3 `free_after≈662–670`（仍<700），e2v5/native≈612（<700）。
   - 32768→4096：slots 102MiB，**理论回收 ≈714MiB** → `streamed_device≈236`，IQ3 `free_after≈764–772`（刚过700），e2v5/native≈714（刚过700）。以上为按 slot 线性估算，未计其它固定 alloc。
   - **这不是安全实现**：Qwen4Exp 262k 目前只跑了 prompt≈1293 tokens；真 262k prompt 的 visible blocks=65536。q4 e2 task17 已明确警告 C1 `n_slots=32768` 对 visible=65536 有 resolver union 超 slots 风险（`q4...:11457-11461`，需 65536 slots 或 direct-guard/SAFE_HOST_FALLBACK）；**q4native recipe 使用 65536 slots**。把 slots 再降 8192/4096 更未验证。
3. **verdict/flags（R6）**：
   - **`HOST_PIN_OK`**：QSA host 1632MiB 在 IQ3/e2v5/native 的 OS-avail host ceiling 内（余 8.9–15.3GiB）；host 不是限制。
   - **`DEVICE_HEADROOM_FAIL`**：free_after 0–58MiB ≪ 700MiB；WDDM governor 会进 stable，但 safe-floor 阻止非 precision 缩专家 pool。
   - **`SLOT_SHRINK_THEORETICAL`**：若只从 32768 缩到 8192/4096，理论回收 612/714MiB；8192 不足以清 700 低水位，4096 也只是勉强，且有 full-prompt resolver 风险。
   - **`WDDM_CEILING_UNMEASURED`**：DXGI shared budget/usage 未在日志，Strata 的 WDDM term 不能算成已验证。
   - **`FULL_262K_PROMPT_UNVERIFIED`**：当前 Qwen4Exp 用例为 1293-token prompt + max_context262144；不是实际 262k prompt。
   - **裁定**：**R6 已关闭（task-28，2026-12-22）**，不做 M 原型、不写 runtime、不默认。T1d 算术与 flags 仅作记录；除非 lead 明确重启，否则不采用 `NINFER_QSA_STREAM_SLOTS` 实验。若复兴，A/B 才可用显式 env + full-262k prompt gate；最终必须 controller auto（no env），env 只作覆盖/调试/opt-out。Strata 的候选 W/host ceiling 公式在这里不会自动带来更大收益；我们的 QSA stream 已把 KV 放 host（仅 device slots 950MiB）。
   - **R6 在 §2/§4 的标记**：从“有 free 收益机会”改成“host OK、device tight、先不做”；其他变体（q4native/precision/q4 e2）自由 headroom 较大，优先级低于本条。

---

## 1. 已核实的变体事实（用于所有适用性判断）

| 变体 | 权重/执行现状（源码/文档） | 当前关键数字（final3） | 关键 gate |
|---|---|---|---|
| **q4native** | fused resident-expert 基础（native groupwise int8 + QSA streaming）+ **final3 有 host expert tier**（task-16 更正）：clean 19000MiB budget、pinned payload 5440MiB、pool 16986MiB、host slots 8160（`.temp/bench-regress/continuous/final3b_clean4k.err:62,78,83,89`）；recipe pool 15977、pinned 19000MiB、host slots 31447（`mx_qwen4_q4native_4k_c1.err:97,110,114,122`）。`model_instance.cpp:3871` 默认 `NINFER_BUDGET_EXPERT_MB=19000`，`:996-1008,1392` 在 `short_pool` 时建 host tier；`[experts] host=0` 仅表示无 `HostExpertReader`（`expert_host_copy`/`NINFER_EXPERT_HOST` 另由 `:2498-2500,313-318,574` 控制）。adaptive gate 含 q4native；pool_frac/非驻留比例需量；WDDM 可缩 pool | 4K C1 serve pp 4140 / dec 52.6；canonical clean pp 12380 / tg185；32K pp 7450 / dec 54.1；262K pp 7690 / dec 52.1，cold 34.08 s；20.1 GiB resident-expert 基础 | 24-id `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`；PPL 0.161607/1.175399 |
| **precision** | GGML K-quant experts + host tier；static seats + GGML host-leg；adaptive default（启动 seed prior，`ad35a24eb`）；WDDM 下 free 仅 ~228–248 MiB（262K） | 4K pp 1030 / dec 94.6；32K pp 3200 / dec 89.6；262K pp 1280 / dec 80.1，cold 206.88 s；host ~12.6 GiB free | 24-id `760 1156 369 30506 1092 7701 310 381 449 23513 5020 883 2548 286 2414 2512 328 48 16451 19 12 18 20 33`；PPL 0.163670/1.177825 |
| **e2** | **native per-expert q4_g64/q5_g64** stream（30,720 对象）；host complement **35%**；CPU split 已有；**task17 QSA streamed default on**（`4a8965d4a`）；**task18 adaptive default on**（dynamic-resident；无 static seats；4k C1 recipe `adaptive://dynamic-resident` profiled，route_samples76160）；host tier pinned（4k 6320MiB/9480 slots 口径）；WDDM governor enabled/safe-floor | task17 262k：host_tiered=1 host_total1360、streamed_device791.9、free2107.2；31,113 prompt TTFT18.0s/dec41.7；24-id/PPL与legacy等价；4K pp1190/dec56.5，32K pp1810/dec54.3；startup~35–38s | 24-id `760 1156 369 30506 1092 7701 310 381 449 23513 5020 593 3274 4108 883 2548 286 2414 3376 48 16451 19 12 18`；PPL 0.161579/1.175366 |
| **Qwen4Exp / Flash-Next v6 IQ3_XXS** | 70.59GiB；48 层（36 linear+12 QSA）；512 experts/top-10；host tier；PLE 27.5GB iq4_nl；无 MTP/DFlash2；**task18 learning PASS：route77760/coverage1.0/gen2/sw1→`adaptive://dynamic-resident`**；WDDM governor enabled/safe-floor=16208；262k static/pinned PASS；**24-id/PPL off=on PASS** | 4K ≈2.5k（249 后；4K 4052=4050+2 chunk）；32K 210.5 tok/s（249 前，未复测）；262k C1 PASS：host_total1632、streamed_device950.2、**free_after58.0**、host pinned28395、pool16208、ready78.4/dt7.28（旧build；cap build参考）；4K pass 约 23–32GB H2D | **24-id/PPL off=on PASS（task18）**；262k 仅 1293-token prompt，非真 262k prompt；learning cost 未 gate |
| **Qwen4Exp / Flash-Next v5_e2** | 115.4GiB native q4/q5/q8；含 vision+MTP+DFlash2；task18 pageable dynamic + **16GiB margin cap**；262k QSA streamed host_tiered1 host_total1632；**4k learning PASS：route129600/coverage0.9695/gen2/sw1→`adaptive://dynamic-resident`**；**24-id/PPL off=on PASS**；既有 DF2P 自有实现 | 262k cap：free48440、cap32056、grant6055、payload56892、host_slots6002、**free_after0.0**；C1 PASS（min_free34407.8、ready72.8/dt14.6）；4K prefill 瓶颈同 v6；262K 容量紧 | 同上；DFlash2 参考项不影响数值合同；LMCache T2 未验证；learning cost 未 gate |
| **Qwen4Exp / Flash-Next native full** | native per-expert q4/q5/q8；task18 **static exact partition 不可行** → generic feasibility gate + pageable dynamic；16GiB margin cap；262k PASS；**4k learning PASS：route166080/coverage0.997414/gen2/sw1**；**24-id/PPL off=on PASS** | 262k cap：free48581、cap32197、grant6072、payload54420、host_slots6309、**free_after0.0**；C1 PASS（min_free40204.2、ready30.3/dt6.89）；无 static pivot/preheat | 4K/32K full gates 未跑；不是 per_expert_objects（generic family defaults）；learning cost 未 gate |

**结论**：precision/q4native 是 prompt-warm/zero-stall 的第一批 A/B 对象；**e2 与 Qwen4Exp 三件的 adaptive learning 均已 GPU PASS（task18 §279），六件全部进入 T2=task25 候选**；**CPU-miss/R4 已 NO-GO 关闭，auto-KV/R6 已关闭**；Qwen4Exp 的 layer-major 仍需真实 route trace（task27/T5a）、precision 已有 6.54×/6.59× 实测但需 controller 阈值定义；q4native 的 kernel 研究表（QSA/GEMM/HC/DFlash2）仍保留。

### 1.1 已核实的关键门槛（直接决定是否适用）

- **CPU-miss（Strata）**：`pool_frac<0.99` 触发；100% resident 时 0 线程；只用于 decode/verify/batch，不作用于 4K prefill（`cpu_moe_pool.hpp:9-11,21-34`；`generate.cpp:19606-19645,19757-19824`）。**R4/T1a 已 NO-GO 关闭（task-21）；本节只作背景，不再把 q4native/e2/Flash 列为 CPU-miss 候选。**
- **CPU-miss（我们已有）**：默认 off；必须同时 `NINFER_CPU_PATH_POLICY=on`（`cpu_path_policy.h:106`，仅 `on/1`）与 `NINFER_CPU_LEG_ACT=on`（`expert_stream.cpp:5336-5340`，仅精确 `on`）才 actuate。**已有负 A/B：6.38 → 5.75（policy on/actuator off）→ 2.48 tok/s（both on），1389/~1550 层答“half”**（`expert_stream.cpp:5329-5335`）。这是红线：不得把 Strata 的 4.9× 当作我们的预期，必须先 env-only 验证现有 leg。
- **layer-major 自动（Strata）**：`prefill.cpp:13643-13667`；需 `n >= 2*chunk`（:13646）、单 stage、未显式设 env、`non_res*100 >= total*55` 且 `spilled >= 4000 MiB`（:13666）；auto-enable 在 :13674-13690，super-chunk 32768。**prefill only，不是 decode**。我们 4K 实测 4052<2*4050 → 不触发；e2 35% <55% → 不自动；**q4native final3 host tier clean slots=8160（30,720 矩阵约 26.6%）<55% → clean 不自动；recipe host slots=31447 已记录（task-16）**；**T1b：precision 6.54×/6.59× 实测（nonres18.1%<55%）；Flash v6/v5_e2 trace 缺失，task27**。
- **auto KV-spill（Strata）**：默认 ON（`STRATA_KV_AUTO_RESIDENT=0` 才关），候选 resident 环 65536/32768/16384/8192/min，host pin ceiling 计入 cgroup/WDDM commit/DXGI shared budget/AMDGPU TTM；单卡、auto cache、有 QSA；不是 UVA 带宽魔法（`kv_auto_spill.hpp:36-39,44-117,176-378`；`generate.cpp:9361-9617`）。我们的 KV 是自有 host tier/stream/controller，不是 UVA `--kv-resident` 环，不能照搬；增量是 ceiling 算术 + 联合候选评估。**task-17/18 后六件 262k 都可用 QSA streamed host tier**；**T1d 显示 Qwen4Exp 262k host ceiling OK、device free 0–58MiB；auto-KV 只理论回收 612–714MiB → R6 已关闭（task-28，§0.2）**。
- **prompt-warm（Strata）**：`seed_usage_from_prefill`（`async_promo.hpp:81-96`）归一化、weight=.5、单专家 cap +6；在 prompt 后 window 0 前调用（`generate.cpp:21338-21361`），`STRATA_ADAPT_PROMPT_WARM=0` 关。**task-18 已完成：六件 adaptive + learning 全部 GPU PASS**（q4 e2、Q4X IQ3/e2v5/native 均 `adaptive://dynamic-resident`）。prompt-warm 可对六件的 code path 做 A/B；**T2=task-25 下一波先 precision/q4native（有 host-tier 证据）再扩展**；不再有 learning gate 阻塞；**R6 已关闭，不阻塞 R1**。
- **zero-stall 晋升（Strata）**：`async_promo.hpp:34-135`（heat-density、1.25 滞回、min_heat=2、2 轮 cooldown、smooth swap 192→96/64/32）；`generate.cpp:20170-20182,20293-20438`（`STRATA_ADAPT_ZERO_STALL` 默认 on，仅 adaptive on + pinned source + 非 adapt_async/overlap + 非 deterministic）。我们 adaptive 只在 idle 边界做 static seat；无 window 级 async 预算/cooldown；需要结构改造。
- **PLE**：Strata `src/ngram/ple_reader.cpp:34-90,499`（8-way 真 LRU、`kMaxPrefetch` 32、软件预取、n≥2048 并行）；共享 `kernels/ngram.cpp:52-68,252-303,975-1130`。我们 `src/models/common/text_arch/ple/row_reader.cpp` 原为 `CacheSet{array<CacheEntry,4>; uint32_t next}` round-robin；**task-24 `f3ee696e5` 后 controller auto/no-env 默认 8-way LRU（64MiB→466,032 rows），预算不足自动 fallback 4-way；`NINFER_PLE_ROW_LRU` 仅 override/opt-out**；task-24 完成（旧 4-way 仅在 fallback/opt-out 保留）。所有 PLE 用户共享此 reader；不再需要 env。
- **W8A8 dense prefill（Strata）**：`src/prefill/gemm.cu:107,2414-2590`，per-row symmetric INT8，`run_w8a8_f16`/cuBLASLt；T≥16、beta=0、需 scratch；INT8 权重缓存默认上限 3GiB，但每个矩阵要求 `free_vram > entry + 3GiB`（:2455-2458）；非 bit-exact。它操作的是 Strata `W_blocks`（ggml 类型），不是我们的 native dense；我们 35B dense Q8 目前 A16，`fp8-coverage.md` 明说 47.9% FLOPs 无 A8 入口；已有 W4A8 为 Q4/Q5/27B 形状提供 int8 MMA。
- **QSA Ada 默认**：`nv_defaults.cpp:192-201` 为 `AD102_QSA=1,AD102_OPT=1,NV8211=1`；`qsa_select.cu:4332`（nq≤8）、`:4554,4633`（TC v2）、`:5321,5354`（wide v2/512 topk/AD102 262K 路径）；`PA_I8_TR`（`qsa_prompt_attn.cu:2326,7446`）只接受纯 INT8 K+V（不支持 rk4v4 hybrid、fp8）。`AD102_OPT` 是 GGML K-quant dense GEMV；对我们无用。QSA 选择/router 思路是 kernel 研究项，不是可直接抄。
- **VHEAD**：`kernels/vhead_bitplane.hpp:1-33`（头文件注释仍只写 Q8_0/Q6_K，已滞后）、`src/kernels/cuda/vhead_bitplane.cu:1002-1005`（实现支持 `Q8_0/Q6_K/Q4_K/Q5_K`）、`nv_defaults.cpp:209` 默认开（≥22GiB）；T≤16，精确 greedy argmax。**我们 v6 / 35B 各线路的 head 是 q5_g64（generic audit 核对；q4native 旧文档亦同）**，原 kernel 全部不适用；只有“hi+lo+残差 L2 上界”的算法可在做完 head 耗时 profile 后再评估，列为研究项。

---

## 2. 候选的变体适用性（先看这张表）

图例：**●** 直接适用/相关；**◐** 有条件/需要先验证或新接口；**○** 不适用/仅研究；**—** 不相关。

| 候选（§3 ID） | q4native | precision | e2 | Qwen4Exp v6 | Qwen4Exp v5_e2 | 说明 |
|---|---:|---:|---:|---:|---:|---|
| R1 prompt-warm usage | **●**（final3 host tier + adaptive gate） | **●** | **●**（task18 4k learning PASS） | **●**（task18 4k learning PASS） | **●**（task18 4k learning PASS） | precision/q4native 先做；e2/Q4X learning 已全 PASS，但性能 A/B 未做；T2=task-25 下一波 |
| R2 zero-stall 晋升 | **●**（host tier） | **●** | **●**（dynamic-resident，task18 PASS） | **●**（task18 PASS） | **●**（task18 PASS） | 同上；需 window 级自适应改造；all six learning/profiled 已证 |
| R3 W8A8 dense prefill | ◐（native dense；需新路径） | ◐ | ◐ | ◐（4K 目前 upload-bound，优先度低） | ◐ | 只 prefill T≥16；非 bit-exact；需 headroom/数值合同 |
| R4 CPU-miss + PCIe 校准 | ○ NO-GO | ○ NO-GO | ○ NO-GO | ○ NO-GO | ○ NO-GO | **T1a 已关闭（2026-12-22）= NO-GO**：IQ3 4K C1 off 16.35 / policy 15.97 / both 15.93 tok/s（噪声）；auto `half=1/4145`、`routes=2/53613`；无 wall win。报告 `.temp/strata_t1/T1A_REPORT.md`；C8 缺测。 |
| R5 layer-major pp-pool | **○ NO-GO（task-37，2026-12-22）** | ○ NO-GO | ○ NO-GO | ○ NO-GO | ○ NO-GO | **关闭 R5**：HC 四流状态 200.1MiB/chunk×8=1.56GiB vs 可用≤229MiB（device free 479.2−250）；2ch 400MiB 且 union/sum 1.946×<2×；v6/e2 皆 HC，precision18.06%<55%，q4native 不自动 → 无候选。见 §8.10 / R5_GENERIC_REDESIGN.md |
| R6 auto KV-spill + host ceiling | ○ CLOSED（T1d） | ○ CLOSED | ○ CLOSED | ○ CLOSED | ○ CLOSED | **R6 已关闭**（T1d host OK/device tight、只 612–714MiB 理论；不实现；§0.2） |
| R7 PLE 8-way LRU | **●** | **●** | **●** | **●** | **●** | 共享 RowReader；**f3ee696e5 auto/no-env 默认完成**；24-id/PPL golden 80.229%；task-24 完成 |
| R8 QSA AD102/NV8211 | ○（kernel 研究） | ◐（QSA kernel 研究） | ◐（QSA 共用） | ◐（12 QSA 层） | ◐ | 数据布局/selector 不同；无本机证据；P2 |
| R9 VHEAD q5_g64 概念 | ○（head q5_g64，不直接） | ○ | ○ | ○ | ○ | 只可做算法 PoC；无 head profile 不动 |
| R10 HC_BF16TC | **NO-GO**（BF16 compact 适用但严格 golden 不允许；见 §3 R10） | **NO-GO**（同样 BF16 compact，非 q5_g64） | **NO-GO**（同样 BF16 compact） | ◐（text HC BF16 compact [324,10240] 但 rank320 不满足 Strata `LR%128` guard，需改写；当前不做） | ○（text HC 全 q5_g64；IQ3/native 的 MTP/final-MTP q5_g64） | **lead 2026-12-22 NO-GO（严格 golden）**：三件 35B HC 均 BF16 compact；Qwen4Exp text 见右列；q4native 4K C1 潜力 +3–6% / C8 +1–2%；非 bit-exact；仅 lead 以后批准新数值合同且 R5/R9 解决再议（`.temp/strata_r10/R10_REPORT.md`） |

> **不要读错（task-18 关闭后）**：adaptive gate 已扩到六件（`e115eae24/ec78b9752/b84ad10a1`）；**Q4X IQ3/e2v5/native 与 q4 e2 的 4k learning→profiled `adaptive://dynamic-resident` 均已 GPU PASS**（task18 §279；具体 route_samples 见 §0 第9条）。**q4native 在 final3 有 host tier（task-16；见 §0 第3条/§1）**。**R4/R6 已关闭；R7 已完成 auto/no-env 默认。**

---

## 3. 排序候选（精确 source refs / call sites）

> 排序是**决策顺序**，不是“预期倍数”。R1/R2 是低风险先验；R3 是 35B prefill 的通用大项；**R4/R6 已关闭；R5 NO-GO（task-37，见 §8.10）；R7 完成 auto/no-env**；R8–R10 是研究项。每条在 §4 有 A/B 与 gate。

### R1 — prompt-warm 路由→adaptive usage（precision 先行）

- **Strata 源码**：`engine/include/strata/core/async_promo.hpp:49-53,81-96`（`seed_usage_from_prefill`: uniform 归一、weight=.5、max_add=6）；`engine/src/program/generate.cpp:20179-20181`（`STRATA_ADAPT_PROMPT_WARM` 默认 on）、`:21338-21361`（prompt 后、window 0 前调用）、`:31941-31951`（CLI 对应路径）。
- **我们的等价/缺口**：已有 `ModelInstance::apply_adaptive_hot_set_from_counts`（`src/runtime/engine/model_instance.cpp:2677`）和 route count（`expert_stream.cpp:4826,7238`；`ffn.cpp:3362,3675,4883`）；原 adaptive gate 在 `model_instance.cpp:2682,2856-2858`，**task-18 已完成**（`e115eae24/ec78b9752/b84ad10a1`；q4 e2、Q4X IQ3/e2v5/native 4k learning 全部 profiled `adaptive://dynamic-resident`，§279）；我们目前只有 decode 期计数，缺“prefill 每层 count → usage/seat prior”。普通 precision 已有 profile seed prior（`ad35a24eb`），但那是 profile 文件，不是本轮 prompt 的路由。
- **变体**：六件 **●**（task-18 学习已全 PASS）；**T2=task-25 下一波先 precision/q4native，e2/Q4X 随后**；性能 A/B 尚未做。
- **预期收益**：Strata 自述 Turn-1 decode +18–33%；我们只可当作**假设**，目标是把 precision 在“新 prompt 后首个 decode / dynamic bootstrap”的延迟缩短。**不是 prefill/TTFT 提速**；不会自动修 precision 262K 的 206s cold TTFT。
- **工作量/风险**：S–M；低–中（只改放置/计数；但 GPU/CPU 放置会改变 FP 顺序，必须跑 24-id/PPL，不能宣称 bit-exact 自动成立）。
- **前置**：per-layer prefill route 计数（现成 route union/split ensure 处可读，不能新增每 token D2H）；adaptive 已开启（六件 code path 已有、learning 全 PASS）；先确认是否已有等价“profile seed”可复用，避免重复计数。**R6 已关闭，不阻塞 R1；T2=task-25 下一波先 precision/q4native。**

### R2 — zero-stall 异步 hot-expert 晋升（precision 先行）

- **Strata 源码**：`engine/include/strata/core/async_promo.hpp:34-135`（`zero_stall_eligible`、`smooth_swap_budget`、`beats_victim`、`CooldownTracker`）；`engine/src/program/generate.cpp:20170-20182`（配置/资格）、`:20293-20438`（预算、candidate/victim、event fence + `apply_pending(false)`）。
- **我们的等价/缺口**：precision 的 host-tier 目前靠 static seats + idle 边界 reprioritize/rebuild（`model_instance.cpp:2848` 起 state machine、`:2677` from counts）；q4native 有 host tier；e2/Qwen4Exp 在 task-18 后是 **dynamic-resident**（每 bank 取 top held，`preset_window/set_resident_experts`；q4 e2 与 Q4X 三件 4k learning 均已 profiled PASS）。都没有 window 级 heat-density 候选/受害者、cooldown、按 active lanes 的平滑 copy 预算；也没有在 compute-fence 后非阻塞落地的现成策略。
- **变体**：六件 **●**（task18 learning 全 PASS；T2=task25 先 precision/q4native）。q4native 为 final3 host-tier+adaptive。
- **预期收益**：Strata 自述 −40.5% adapt stalls、Turn-1 +18–33%（只作假设）。对我们可能是 spill decode 的较大改善（precision 80–95 tok/s 区间尤其 32K/262K）；不能预设数量。
- **工作量/风险**：M–L；中（adapt stream/fence/拷贝生命周期、WDDM 激进取舍、并发 C8）；**前置**：R1 计数链路 + 现有 host-tier 异步接口测量；对齐 task-12 的 runtime API（不要并发改同一批文件）。

### R3 — PF_GEMM_W8A8 的 dense prefill 思路（全变体，非直接移植）

- **Strata 源码**：`engine/src/prefill/gemm.cu:107-228,2414-2590`（per-row FP16→INT8 量化、`run_w8a8_f16`/prequant、缓存/预算，`:2455-2458`）；`nv_defaults.cpp:191-198` 的 `PF_GEMM_W8A8=1`。
- **我们的等价/缺口**：`src/ops/w4a8/w4a8_gemm.cu` 已有 int8-A8 路径但只对 Q4/Q5/27B 形状、T%128；35B dense Q8/Q5 还是 A16（`docs/maintainer/fp8-coverage.md` 8 项、47.9% FLOPs 无 A8；35B lm_head 也 Q5/Q6）。W8A8 需新建 per-row symmetric INT8 dense weight 路径（或把 q8_g32/q5_g64 dequant+per-row quant 后送入已有 int8 MMA），不是抄 `gemm.cu` 的 ggml `W_blocks`。
- **变体**：q4native/precision/e2 **◐**（35B dense）；Qwen4Exp **◐**（4K 当前 upload-bound，generic audit 不列 P0；可能只在 compute-bound/大 T 有上限）；全变体都不影响 decode。
- **预期收益**：**理论上限**约 prefill +25–30%（dense 占约一半、INT8 TC 2×）；仅假设，未在本机验证。风险：24 GB 的 INT8 cache 需要约 1.3 GiB（Strata 的 3 GiB cap + `entry+3GiB` headroom），4K 可能需缩专家池，收益可能被抵消；有损。
- **工作量/风险**：M–H；中（数值合同 + 显存头寸）；**前置**：先测我们 4K/32K prefill 的 dense GEMM 耗时与 24GB headroom、确认 dense 权重的实际格式。**A/B 阶段可 env/opt-in；最终目标（若过数值/显存 gate）是 controller 自动决定是否启用 W8A8，用户无需 env；env 只作覆盖/调试/opt-out。**

### R4 — CpuMoeMissPool + per-window PCIe share 校准（T1a = NO-GO，已关闭）

> **T1a 裁定（2026-12-22，c1-decode）：R4 = NO-GO，zero-code 关闭。** 报告 `.temp/strata_t1/T1A_REPORT.md`：IQ3 full 4K C1（maxctx 8192, maxnew 32）off 16.35 / policy 15.97 / both 15.93 tok/s（−2.3% / −2.6% 噪声）；旧 6.38→2.48 崩塌未复现。reduced-memory diag（maxctx 4096, maxnew 16, `NINFER_SPLIT_TIMING=1`）both_t `layer-level=1/4145 (half=1 copy=4144)`、`acted=1 layer/4 routes`、`last m=2 m*=0.1`、`span=4732.4us@6 compute=3684.8us@6 per exp (5 GFLOPS)`；`cpu share routes=2/53613`，`est copy=70us vs cpu=1842us`。size-scoped span 解释旧 global-min 57.8 µs→m*≈12 的误判；auto 决策几乎总 copy → 无 wall win。**C8 诊断缺失**（guard kill 11922.2 < 12000，未重试），不宣称 C8。per-quant CPU µs：v5_e2 6.8 µs/expert@t1、35B 44–62 µs/expert、IQ3 ggml ledger 4.7–5.1 ms/expert。**本条目保留作源码/负 A/B 解释，不再进入实现或 T3。**

- **Strata 源码**：`engine/include/strata/core/cpu_moe_pool.hpp:9-11,21-143`（pool_frac<0.99、auto/off/fixed、link、batch cap）；`engine/src/core/cpu_moe_pool.cpp:80-193,235-304`；`engine/src/program/generate.cpp:19606-19645`（初始 plan/日志）、`:19757-19824`（pcie auto proxy/configure）、`:24374`（每窗口 step）、`:36884-36906`（CLI 初始 share）。
- **我们的等价/缺口**：`src/models/common/text_arch/execution/cpu_path_policy.h:31-40,106,280` 默认 off；`expert_stream.cpp:5336-5340` 需两个 env 才 actuate；`NINFER_CPU_LEG_ACT` 有负 A/B（`:5329-5335`，见 §1.1）；e2 已有 35% host complement + CPU split（release notes `:1034-1053,1074`）；precision 是 GGML host-leg；Flash-Next v6/v5_e2 host tier；**q4native 在 final3 有 host tier（task-16），因此也应纳入候选**，其 host 载荷/slots 见 §0 第3条/§1。
- **变体（已关闭）**：**NO-GO（T1a）**。原适用面：precision/e2/Flash-Next/q4native 的 decode/verify/batch（非 prefill）均已评估；不再推进。
- **预期收益**：Strata 25–40% spill 下 C1 up to 4.9×、C16 2.26×（他机）；**我们的 red flag 是现有 CPU leg 2.48 tok/s 的负 A/B**。先证明现有 leg 的 CPU µs/expert 与上传 µs；通过后才考虑移植策略，预期必须由本机 A/B 决定。
- **工作量/风险**：原估 M/中（CPU/GPU 舍入、CPU 争用、C8、WDDM）；**T1a 已完成（NO-GO）**：env-only A/B + CPU µs 微测已做、旧负 A/B 已解释；**不再做 controller auto 或内核移植**。

### R5 — layer-major pp-pool + 分组双缓冲（先离线模拟）

> **状态：NO-GO（2026-12-22，task-37 关闭；lead 决定）** — 详见 §8.10 与 `.temp/strata_r5/R5_GENERIC_REDESIGN.md`。真实 route trace（T5a）+ Stage-0/0.5/0.6 全过，但通用状态内存重算发现 **HC 四流状态 200.1 MiB/chunk ×8=1.56 GiB**，可用 device 仅 ≤229 MiB（479.2−250）→ 无可行 superchunk；不写代码、不默认。

- **Strata 源码**：`engine/src/prefill/prefill.cpp:13643-13667`（`n >= 2*T`），`:13666`（≥55% nonresident/≥4GiB），`:13674-13690`（auto-enable），`:12291-12300,12379-12410`（层内排序、双缓冲、group prefetch）；`engine/include/strata/prefill/pp_pool_tracker.hpp:24-145`；`:1853,3610-3614`（restore 免拷贝）；**已知非 bitwise**：`engine/include/strata/core/sm120_series.hpp:191-192`（“another summation order of the routed experts, so KL-checked, not bitwise”），`:214-216`（小卡路径同）。
- **我们的等价/缺口**：我们的 prefill 是 chunk 级（`src/models/common/text_arch/program/prefill.cpp:96-147`，chunk 调用；`prefill_chunk`）的 per-chunk host-tier fill；没有 layer-major/super-chunk（`src/` 的 `layer_major` 命中仅在 vendored `src/ops/dflash2/strata/core/sm120_series.hpp` 的 Strata DF2 头，不是执行路径）。4K 实测 4052<2×4050；e2 35%<55%；**q4native final3 有 host tier（clean 8160 slots；不能再说 resident/不触发，是否≥55% 需按 total 矩阵量）**；precision/FlashNext 的 32K+ 重 spill 才是对象。
- **T1b 结果（task-22 完成）**：**precision 32K 6.54×、95K（94,208 前缀）superchunk 6.59×**（整段17.96×），字节 32K 125.9→19.26GiB/lane、95K 369.5→56.0GiB/lane；**<2× 停止规则不触发**。但 precision nonresident=5,549/30,720=**18.1% < Strata 55%**（spilled4,578MiB≥4GiB）→ Strata auto 不触发，需要 lead 定义 controller 阈值/范围；不能把 precision 永久做成 env-only。**Flash-Next v6/v5_e2** host 指标过门槛（60.6%/76.5%，spilled39,439/36,799MiB），但**没有真实 per-chunk route trace**，仅 profile 估计≈8.0×；**task-27/T5a 已完成：v6 32K 7.091× / 95K sc 7.165×、v5_e2 32K 7.496× / 95K sc 7.278×（四臂真 [moehist]，均 ≥2×；auto 门槛 v6 60.59%/61.70% + 39.4/40.2 GiB、e2 77.34% + 6.8 GiB 均 ✓，precision 18.06% ✗）。Stage-0 结论/合同/原型设计见 §8 与 `.temp/strata_r5/R5_STAGE0.md`。**
- **变体**：precision **实测 6.54×/6.59×、需 controller 阈值**；FlashNext v6/v5_e2 **T5a 实测 7.091–7.496×（32K）/ 7.165–7.278×（95K sc）**；e2 ○自动（q4 e2 35%<55%）；q4native 需测不自动（host tier 26.6%）；**4K 无收益**。
- **预期收益**：Strata 2.05× 32K PP on spilled RX 7900 XT（非 4090/非我们）；最高的是长 prompt 的**重复 H2D 字节削减**。T1b 已完成；T5a 补了 Flash 真 trace。**Stage-0（task-29）：expert-form 字节省 84.9–86.7%（6.54–7.50×）；但 prefill 只算 ensure 份额 s（4K 实测 33.8%）→ v6 32K 点估 ~1.41×，s=0.5→1.75×，上限 7.09×；e2 s 未测。** T5 实现前需过 §8 的数值合同。
- **工作量/风险**：L–XL；高（GDN/QSA 状态跨 chunk、KV 写入顺序、PLE、prefix 语义、回滚；**且已知非 bit-exact**：层主序改变路由专家的求和顺序，Strata 自己也是 KL-checked；要新数值合同 + lead 批准，不能用 24-id/PPL 逐位当门槛）；**前置**：T1b 完成，Flash trace task27；**A/B 可 env 原型；最终若保留，必须 controller 自动阈值（no env）；阈值由 lead 按 T5a 结果定义。**Stage-0 合同见 §8（预注册：first-token KL mean≤0.01/max≤0.05、top1≥97%、|ΔPPL|≤0.10%、determinism、4K bit-exact、prefill≥1.15×）。先 32K 单流 FlashNext v6（precision 因 18.06%<55% 只显式、不进首原型），4K 必须不变。

### R6 — 自动 KV-spill 联合预算 + host pin ceiling（long context）

- **Strata 源码**：`engine/include/strata/program/kv_auto_spill.hpp:36-39,44-117,176-378`（默认 on、候选 W、lazy pin、host ceiling）；`engine/include/strata/program/kve3_auto.hpp:57-73`（另一个 opt-in）；`engine/src/program/generate.cpp:9361-9617`（call site、预算、WDDM/cgroup/TTM）。
- **我们的等价/缺口**：我们有 QSA `kv_stream` host-tier/分页/controller（`src/ops/softmax_attention/qsa/kv_stream*.cu,h`、`src/models/common/text_arch/state/qsa_stream_runtime.cpp`、`paged_kv_cache.cpp`）；不是 UVA `--kv-resident` 环，不能照搬候选 W。task-17/18 后六件 262k 都有 QSA streamed host tier（q4 e2 默认；Q4X 三件 PASS）。**T1d（§0.2）已算：Qwen4Exp 262k host ceiling 足够 1632MiB，device free 0–58MiB；把 slots 32768→8192/4096 仅理论回收 612/714MiB，且 8192 后仍<700、4096 的 full-262k prompt 未验；R6 已关闭、不实现。**
- **变体**：**R6 已关闭（全部 ○）**；本文仅保留 T1d 算术和原适用面记录，不再进入 M 原型/不再写 runtime。
- **预期收益**：容量/稳定性，避免全 KV 挤压 experts；Strata 3.78×/12.3× 是他机/他基线，不是我们的。**工作量 M，风险 M**（预算算错会 OOM/WDDM 换页；必须 fail-closed）。
- **状态**：**T1d 完成且 R6 已关闭（2026-12-22 task-28）**；不做 M 原型、不写 runtime；除非 lead 重启，A/B 才可用 `NINFER_QSA_STREAM_SLOTS` 显式实验 + `NINFER_QSA_TIER_DIRECT_GUARD=1`/`NINFER_QSA_SAFE_HOST_FALLBACK=1` + full-262k prompt gate。若复兴，最终必须 controller auto（no env）；不要替换我们 KV 分页；不要启用 opt-in 的 `STRATA_KV_EXPERT_BALANCE` 等价物。

### R7 — PLE RowReader 4-way round-robin → 8-way true LRU（已完成 auto/no-env，f3ee696e5）

- **Strata 源码**：`engine/src/ngram/ple_reader.cpp:34-90,499`（8-way set-assoc nibble LRU、`kMaxPrefetch` 16→32）；`engine/src/kernels/ngram.cpp:52-68,252-303,975-1130`（prefetch/并行 gather）。
- **我们的等价/缺口 / 状态**：`src/models/common/text_arch/ple/row_reader.cpp` 原为 4-way round-robin；**task-24 已完成**：
  - `f3ee696e5`（§275 addendum2）：**controller auto / no-env 默认 8-way LRU**（64MiB→58,254 sets×8=466,032 rows）；预算不足自动 fallback 4-way；`NINFER_PLE_ROW_LRU` 仅 override/opt-out（unset=auto, 0=RR4, 1=force）；`/control/state.recipe.ple_row_cache` mode=lru8/selection=auto/constructed=true。
  - GPU 无 env 门禁：24-id `760 1156 682 8194…18` golden；PPL `1441 0.161607 1.175399` golden；300k-char auto hit 80.229%（old RR 79.913%，explicit LRU 80.232%）；`6a88b6233` 的 env-gated 原型已被 f3ee696e5 取代。
- **变体**：q4native/precision/e2/FlashNext **●** 全部；**R7 完成**。
- **预期收益**：小而正（长 prompt hit +0.15–0.32pp；gates 已过）；Strata 无单列端到端数字。**工作量 XS，风险低**；已交付 auto/no-env，不再需要 A/B 或用户 env。

### R8 — QSA 选择：AD102_QSA / NV8211 的 topk/score 思路（研究）

- **Strata 源码**：`engine/src/kernels/cuda/qsa_select.cu:4332`（nq≤8）、`:4554,4633`（TC v2）、`:5321,5354`（wide v2/512-thread、AD102 `max_blocks==65538/nq<=6/active<=0`）；`engine/src/kernels/cuda/qsa_prompt_attn.cu:2326,7446`（PA_I8_TR，仅纯 INT8 K+V）。
- **我们的等价/缺口**：`src/ops/softmax_attention/qsa/indexer_score.cuh`（BF16 MMA）、`indexer_select.cuh`（分区 radix）、`indexer_arguments.cuh`；我们的 KV 是 rk4v4 hybrid / fp8，**PA_I8_TR 原 kernel 不适用**。QSA selector 在 262K 是 65,536 blocks；先 nsys 分解 selector 时间再决定是否借鉴 wide/512/AD102 路径。
- **变体**：Qwen4-35B 三线与 Qwen4Exp 12 QSA 层的 **QSA kernel 研究**；不是权重格式移植。**工作量 M，风险中**；无本机端到端证据；**P2，不进第一波**。

### R9 — VHEAD bit-plane 算法（q5_g64，仅研究 PoC）

- **Strata 源码**：`engine/include/strata/kernels/vhead_bitplane.hpp:1-33`（Q8_0/Q6_K/Q4_K/Q5_K、T≤16、精确 greedy argmax、hi4/lo + rho 上界）；`vhead_bitplane.cu`；`nv_defaults.cpp:209`（4090 默认开）。
- **我们的等价/缺口**：**所有相关 head 是 q5_g64**（generic audit 核对），不是 Strata 支持的 ggml 类型；原 kernel 不可直接用。我们 Q5 head GEMV 已 ~770–870 GB/s（旧 timing），C1 decode 中约 0.5–0.8ms；可做的是“q5_g64 的 hi4+lo1+L2 残差上界”算法 PoC，但 5-bit 省字节少于 Q8，收益估算仅约 2–4% greedy decode（未测）。仅 greedy T≤16、非采样路径；PPL/logits 不变、需 tie/NaN/精确 argmax gate。**工作量 M–H，风险中**；**先做 head profile + 格式确认，P2**。

### R10 — HC_BF16TC（2026-12-22 task-32 核实：三件 35B 均 BF16 compact → 严格 golden 下 NO-GO）

- **Strata 源码**：`engine/src/kernels/cuda/fused_gr.cu:6183-6529`（原生 BF16 HC norm+down+inject/up，m16n8k16）；guard `N%512==0 / LR%128==0 / BF_KC/WARPS==64 / BF_NKC*(PR+1)<=D`；`nv_defaults.cpp:194`。
- **核实（CPU-only，读 .ninfer directory JSON；`.temp/strata_r10/R10_REPORT.md`）**：**precision/q4native/e2 三个 35B 工件的 HC 全部是原生 BF16 compact**（`attention_hc`/`moe_hc` down+inject 同 parent `[260,8192]` bf16（down 256+inject 4），up `[8192,256]` bf16，norm `[8192]` bf16，final_hc 同；hidden=2048, hc_count=4, hc_lowrank=256；334 个 hc bindings 全 bf16）——**不是 “仅 precision BF16；q4native/e2 q5_g64”**（旧表述错误）。**Qwen4Exp**：IQ3 full / native full / v6 的 text HC 是 BF16 compact `[324,10240]`/`[10240,320]`（hidden=2560, rank=320），但 **rank320 不满足 Strata `LR%128==0` guard（320%128=64），原 kernel 不可直接用**；`v5_e2` text HC 全 q5_g64（不适用）；IQ3 full/native full 的 MTP/final-MTP HC q5_g64，v6 无 MTP。
- **我们的现状/收益**：`src/ops/gated_residual/mix` 的 down/up **已经是 BF16 m16n8k16**（`bf16_a16_mma` split-K8 + `up_mma_mix`）；缺的是 Strata 式 combine+norm+down+inject 融合。q4native controlled 4k C8 nsys：HC 全链 **1.313ms/round**（up 0.542 + down 0.518 + reduce 0.085 + combine_norm 0.168 + final 0.006 = batch8 busy 8.5%）；HC 权重 686MB/token → roofline ~0.76–0.81ms；**fused norm+down+inject 现实省 ~0.15–0.30ms/token**（全 HC 理论 max 0.3–0.55）。整轮潜力：**q4native 4K C1 185 tok/s +3–6%（乐观 10%）**，precision 4K C1 94.6 tok/s +1.5–3%，**C8 batch8 +1–2%**。
- **数值**：融合会改 RMS 归约顺序、归一化乘序（Strata 是 `bf16(R'*w_norm)` 后点积后乘 rsqrt；我们是 `bf16(R'*rs*w_norm)`）、split-K 合并顺序与 SiLU/sigmoid（expf vs `sigmoid_approx`）→ **非 bit-exact**；已有 P1 `NINFER_HC_FUSED=1`（1-CTA SIMT，慢 42 tok/s）实测 24-id 第 4 token 发散（normalized 个别 3.9e-3、block_input 1e-3~2e-3）。**lead 2026-12-22 决定：严格 golden 政策下 NO-GO，不实现 BF16TC 原型/不改 default/不跑 GPU**。仅当 lead 以后批准新数值合同（PPL/KL 容差）且更高优先 R5/R9 解决后再考虑（Phase A 可复用既有 `hc_fused_pair` 接线；Phase B 需 GPU GRANT）。

---

## 4. A/B、门禁与对比计划

### 4.1 通用规则（所有候选）

1. **先零代码/无 GPU/读-only**（T1），再写实验原型。**最终验收=零 env 必需：由 controller 自动决策；env 只作显式覆盖/调试/opt-out**（§0 最终启用政策）。A/B 可用 env-gated 开关。任何最终自动启用都要过数值/性能 gate 并由 lead 批准；**现在不实现**。
2. GPU 运行使用仓库的 `bench_mutex.py` 串行；每轮记录 A/B 同二进制、互斥顺序、ready/free VRAM、host0、OOM、CUDA error、TTFT、prefill tok/s、decode、C1/C2/C4/C8（适用时）。
3. **数值合同先写死**：
   - 纯放置/缓存（prompt-warm、zero-stall；CPU-miss/auto-KV 已关闭，仅历史；PLE LRU 已完成）先以对应 24-id/PPL **逐位**为门；若 CPU/GPU 混合导致不逐位，不能叫 bit-exact，必须由 lead 明确是否接受新数值合同（默认拒绝；若通过，最终由 controller 自动，no env）。
   - **layer-major 已知不是 bit-exact**：Strata 源码明确为“another summation order of the routed experts, so KL-checked, not bitwise”（`sm120_series.hpp:191-192,214-216`）。它不能走“24-id/PPL 逐位”门；必须单独立 **PPL/first-token KL 容差 + lead 审批** 的新数值合同，否则 R5 永不进入实现。
   - W8A8 / KQP-like 是**有损**：A/B 阶段可 opt-in，先 PPL/golden 门与误差预算；通过后才由 controller 自动决定（no env），不得靠“更快”跳过数值 gate。
   - VHEAD / QSA selector：只改 greedy/选择路径时，逐项保持输出与 logits/PPL；无法保持就停止。
4. **Strata 数字不是 gate**：4.90×/2.26×/3.78×/12.3×/2.05×/+18–33%/−40.5% 全是其它模型/卡/后端的自述。我们的接受标准是“本机 A/B 改善 + 现有 golden/PPL + 无 OOM/WDDM 换页 + 4K 不回退”。
5. **Qwen4Exp 门槛**：task-18 已记录 Q4X IQ3/e2v5/native 的 **24-id/PPL off=on PASS**（值见 task-18 §279/logs）；后续仍用 canonical/perplexity、同输入确定性重复、既有稳定/性能矩阵及 `doc_section_249.md` 4K 基线（2.5k，upload wait ~11–19ms/layer）。Qwen4Exp 的 host-tier 改动不得改变 4K 上传字节；若 4K 退化即停止。

### 4.2 既有 final3 golden（本机，作为回归门）

| 变体 | 24-id | PPL |
|---|---|---|
| q4native | `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18` | 0.161607 / 1.175399 |
| precision | `760 1156 369 30506 1092 7701 310 381 449 23513 5020 883 2548 286 2414 2512 328 48 16451 19 12 18 20 33` | 0.163670 / 1.177825 |
| e2 | `760 1156 369 30506 1092 7701 310 381 449 23513 5020 593 3274 4108 883 2548 286 2414 3376 48 16451 19 12 18` | 0.161579 / 1.175366 |

- canonical clean（q4native，final3）：`ninfer_bench.exe --weights <q4native> -p 4096 -n 128 --kv-dtype fp8 --max-ctx 8192 -r 3 --warmup 1`，run1 pp 12380.05±12.26 / tg 185.19±0.10，run2 pp 12366.29±28.05 / tg 185.19±0.23。4K 改动必须复测；不拿 Strata 的 5265/197.3 当目标。
- C4 loop parity 43/43（q4native）；q4native/precision/e2 24-id/PPL；C1 262K 单冷（precision 206.88s，注意 WDDM free 228–248MiB）；C8 只已有 q4native 4k 16/16 等最终 release 记录。不要把不同 build provenance 当同 exe 数据。

### 4.3 每项的 A/B 设计与停止条件

| 项 | 首批 A/B（变体/条件） | 关键指标 | 正确性/停止条件 |
|---|---|---|---|
| R1 prompt-warm | **T2=task25 下一波**：先 precision/q4native A/B；4K prompt（非 cached）后首个 decode 的 16/64 tokens；对比无 seed；再 32K/262K 长 prompt；**e2/Q4X learning 已全 PASS，可在 precision/q4native 后扩展** | host hit/coverage、host swap、Turn-1 decode、冷 TTFT（应不变）、WDDM | 24-id/PPL；若 placement 改数且不能逐位 → 不启用；若只有预热收益但很快衰减，记录 no win；不改 gate；**最终 controller auto，不靠用户 env** |
| R2 zero-stall | precision 和 q4native 的 32K/262K spill decode；C1（可选 C4）；measure adapt stalls/window、host/expert share、decode tok/s；与 R1 分开 A/B；e2/Q4X dynamic-resident 已 learning PASS，可后续扩展 | adapt stall ms、host0、decode、free | 24-id/PPL；失败/回滚安全；e2/Q4X learning 已 PASS，仍按 T2 顺序验证性能 |
| R3 W8A8 | q4native 4K/32K canonical prefill（首选，无 host 干扰）、precision 32K；e2 后续；**Qwen4Exp 不列首批**；T≥16、N/K 对齐、`entry+3GiB` headroom 记录 | prefill tok/s、dense 占比、VRAM/free、是否缩专家池、PPL | 有损：A/B 可 opt-in + PPL/golden 门槛；24GB 无 headroom 或 PPL 超预算 → 不启用；通过后 controller auto（no env）；decode 不变 |
| R4 CPU-miss | **T1a 已关闭 = NO-GO（zero-code）**；报告 `.temp/strata_t1/T1A_REPORT.md`：IQ3 4K C1 off 16.35 / policy 15.97 / both 15.93 tok/s（−2.3/−2.6% 噪声）；旧 6.38→2.48 崩未复现；auto `half=1/4145`、`routes=2/53613`、`m*=0.1`；无 wall win | CPU leg share、CPU µs/expert、upload µs、wall | **关闭 R4；不再实现 auto-default CPU leg**；C8 诊断缺失（guard kill 11922.2，未重试）；不再以 4.9× 为 gate |
| R5 layer-major | **NO-GO（task-37，2026-12-22）**：T1b/T5a/T36/T38/Stage-0 全过（v6 32K union/sum 7.091×；ensure .351–.385；upload-only .323–.363；R=2.94 → 预测 1.27–1.34×）但 HC 四流状态 1.56 GiB 装不下 → 关闭 | 证据保全：T1b/T5A/T36/T38/T37/T37B 报告 | **关闭 R5；不写代码/不默认/不 auto**；仅 lead/user 明确授权 out-of-core/压缩/重算 才重开 |
| R6 auto KV | **R6 已关闭（T1d，2026-12-22）**；不再做原型。保留记录：host OK、device free 0–58MiB、slot shrink 612–714MiB 仅理论；若 lead 重启再按 A/B env + full-262k gate | — | **CLOSED；不写 R6 代码**；不要替换 QSA host stream/host-tier |
| R7 PLE LRU | **task-24 完成**：`f3ee696e5` auto/no-env 默认 8-way LRU（64MiB→466,032 rows），小预算 fallback 4-way；env 仅 override/opt-out；no-env 24-id/PPL golden、auto 300k hit 80.229%；无 env A/B | hit-rate、decode、prefill、PPL | **已交付**；24-id/PPL 逐位；无需再 A/B/默认变更 |
| R8 QSA | 先 nsys 262K decode/selector 占比；再只对 Qwen4/precision 的 selector A/B；PA_I8_TR 不做（数据格式） | selector ms、decode、QSA mask、candidate | 24-id/PPL/seed deterministic；selector 选出 ids 必须保持或另立数值合同；无占比即停 |
| R9 VHEAD q5 | 先 head microprofile（C1/C8，0.5–0.8ms 假设）；只 greedy；A/B bit-plane 候选 vs Q5 GEMV；非 greedy 不碰 | argmax、candidate list、latency、PPL | T≤16 精确 argmax/tie/NaN；24-id/PPL；若 head <0.5ms 或无实质节省 → 停 |
| R10 HC BF16 | **NO-GO（lead 2026-12-22，严格 golden 政策）**；核实：三件 35B HC 均 BF16 compact（不是仅 precision/q5_g64）；Qwen4Exp IQ3/native/v6 text BF16 但 rank320 不满足 `LR%128` guard，v5_e2 q5_g64；旧 HC ~1.1–1.3ms/token；q4native 4K C1 潜力 +3–6%、C8 +1–2% | （若以后重启）HC ms、decode、PPL/KL | 非 bit-exact（RMS/SiLU/求和顺序）；严格 24-id/PPL 逐位即停；仅 lead 以后批准新数值合同且 R5/R9 解决再议；本轮不实现 |

### 4.4 对比（vs Strata 0.2.37）怎么写、不怎么写

| Strata 0.2.37 声明 | 我们采用的对比口径 | 不能做什么 |
|---|---|---|
| 4090 Compact-v3 4K/16K pp 5265/5591；dec 197.3/205.5/396.8 | 仅作为“他机/他格式”的上下文；我们的目标仍是 final3 基线 + 本机 A/B | 不能把 2.24×/1.92×/23.5% 写成 q4native/GGUF/.ninfer 的预测；不能直接拿 185 vs 197 做同口径 |
| CpuMoeMissPool C1 4.9×、C16 2.26× | **T1a 已做：NO-GO**（IQ3 4K C1 off 16.35 / policy 15.97 / both 15.93 tok/s 噪声；auto half 1/4145；无 wall win）；4.9× 仅作他机背景 | 不能把 4.9× 作为验收或默认；R4 已关闭 |
| layer-major 2.05× 32K PP（spilled RX 7900 XT） | **T1b：precision 实测 6.54×/6.59×**，但 nonres18.1%<55%；Flash v6/v5_e2 profile 估 ~8× 但 trace 缺失，T5a=task27 补 | 不能用于 4K、q4native、e2 自动（35%）、或未 spill 的 Flash-Next；不能把 union 降幅等同 TTFT 倍数 |
| auto-KV 3.78×（32GB CUDA 512K）、12.3× R9700 | **R6 已关闭（T1d）**：host ceiling 足够但不能自由增加；Qwen4Exp 262k free 58/0MiB、slots 收缩仅理论 612–714MiB | 不能套到我们已有 KV host tier/controller 的基线；不能把 host OK 写成 device OK；不再实现 |
| prompt-warm +18–33% Turn-1；zero-stall −40.5% | **T2=task25 下一波**：precision/q4native 先 A/B；task-18 learning 六件全 PASS，e2/Q4X 随后；看 host hit/Turn-1 decode 与 adapt stall | 不能把 Strata 数字当 gate；q4native 也必须以本机 A/B 为准 |
| Q4S/Q4_lite、KQP/AD102_OPT/VHEAD/PA_I8_TR 等 Ada 默认 | 见 §5；只做 kernel 研究或不做 | 不能把“默认开”当成“我们的数据面可用” |

---

## 5. 明确边界：不可移植、仅他后端、opt-in/无证据

### 5.1 Q4S / q4_lite-only（不是我们的 `.ninfer` 格式）

- `.strata` Q4S：`engine/src/kernels/cuda/q4s_expert.cu`（+657/−111；zero-I2F dp4a Q4S decode/verify、INT8 TC/HMMA prefill）、`STRATA_HAVE_Q4S` 路由（`engine/cmake/strata_geometry.cmake:72-83`）、Q4S pool/layout。**不要移植**。
- `STRATA_Q4_OPT` 构建边界：`engine/cmake/strata_geometry.cmake:45-53`（`STRATA_GEOMETRY=q4_lite` + CUDA/HIP 才定义）；`q4_opt.hpp:1-59`；`nv_defaults.cpp:203` 的 `QFUSE/SMALL_UNR` 现在只在 q4_lite 构建默认。**注意它不只在 `.strata`**：同一 q4_lite 构建跑 Qwen4 GGUF 也生效；但 `.ninfer` 不使用该构建/这批内核。`qsa_topk_policy`（`Q4_OPT` + opt-in）、`sh_q8_reuse`（需 QFUSE/native/non-Q4S）、Q4S PLE 512 栈也在此边界。
- `KQP_CUDA_FAST` 的 W2A8/W3A8/W4A8：`src/prefill/moe_fused_iq.cu:135-144` 的 `kKqDownGeo` 要求 down-K 是 256 倍数；Qwen4-35B `n_ff=512` 成立，Flash-Next `n_ff=640` 不成立；**我们的 groupwise q4/q5_g64 也不是 GGML K-quant 布局**，因此对我们全部不直接可用。`KQP_CUDA` exact 的共享 verify 也不是我们 kernel 的 drop-in。
- Q4S 的 4090 Compact-v3 2.24×/1.92× 是 `.strata` Q4S 整栈；不要作为 q4native 的短期目标。

### 5.2 HIP / SYCL / Metal-only（不要读成 CUDA 或我们的收益）

- RDNA23/XTX/Halo、`R9700_Q4*`/RPF/gfx11/gfx12/gfx103*、HIP VMM（本轮 `vmm.cpp` 仅 HIP；`STRATA_HIP_VMM`）、SYCL XMX/B70、Metal `FQ8_`/`MTLBinaryArchive`/M5/CDNA 等。Strata 的 4090 行以外 GPU 数字都不作为我们的凭据。
- “async VMM promotion”**不是** VMM API：它是 `async_promo.hpp` 的 pinned-host→VRAM 异步晋升策略；vmm.cpp 的 diff 是 HIP-only。`host_graph_launch` 也不是新的 host graph，是 `STRATA_VERIFY_ASYNC_LAUNCH=1` 的持久 worker（默认 off）。

### 5.3 默认 OFF / opt-in / 无本机证据（不要列 P0）

- `wide_lfuse_16`（`include/strata/core/wide_lfuse_16.hpp:1-16`；默认 CUDA `STRATA_WINDOW_MAX_T=8`，只有 wide build 才有 9..16）；`ar_router_exact`（`ar_router_exact.hpp:10`，strict opt-in）；`sh_q8_reuse`（`sh_q8_reuse.hpp:1-19`，需 QFUSE/native/non-Q4S/non-Hadamard）；`qsa_topk_policy`（`qsa_topk_policy.hpp:12-31`，Q4_OPT 且 Ada/68-SM Ampere，q4_lite-only）；`device_hits_plan` U70（`device_hits_plan.hpp:29-83`，`STRATA_DEVICE_PCIE_FILL=1`/`BATCH_U70=1`）；`host_graph_launch`（`host_graph_launch.hpp:25-59`，`STRATA_VERIFY_ASYNC_LAUNCH=1`）；`pcie_fetch_overlap`（`pcie_fetch_overlap.hpp:1-13`）；`pf_alias`（`pf_alias.hpp:1-24`）；`STRATA_KV_EXPERT_BALANCE`/`kve3_auto`（`kve3_auto.hpp:1-13`）。
- **无端到端证据**：上述全部在本机没有测量；Strata release 也没有 Flash-Next 对它们的数字。仅可作为后续按目标 regime 的研究项，本轮不进候选/不做默认。
- `DFlash2 #10459` 的 BF16 selector 是 `terminal/strata_control/drafting.py:1153-1168` 的**启动器选包默认**，不是引擎新默认；我们 DF2P 本就 BF16 selector；v6 无 DF2、v5_e2 只有参考价值；共享 DFlash2 多槽/shortlist 可作参考，不是本计划 shortlist。
- `STRATA_DF_PLE` 只 sm120/CUDA13；4090 不吃。4 GiB 0-slot 修复仅 4GB 卡；<23GiB Vision→CPU 默认不改变 4090。不要混进 4090 计划。
- `PA_I8_TR`（纯 INT8 K+V）与 VHEAD（GGML Q8_0/Q6_K/Q4_K/Q5_K）、AD102_OPT（GGML K-quant）不是我们的数据面；只保留概念研究（§3 R8/R9）。

---

## 6. 团队分工建议（lead 最终指派；当前不改 runtime）

> 这些是建议 owner/协作者，**不是本计划擅自指派**；lead 需按 task-12/13 占用与 bench_mutex 协调。**当前 task 板（2026-12-22 12:20 后 task-28 复核）**：task-21/T1a（c1-decode）**完成=NO-GO**；task-22/T1b（prefill262）**完成**；task-23/T1c+T1d **完成**；**task-24/R7（decode262）完成=auto/no-env 默认**；**task-25/T2（controller-wire）、task-26/T4（ffn-prefill）、task-27/T5a（prefill262）in_progress**；task-13/17/18/19/20 已关闭（e2v5 LMCache T2 unverified）；task-28 本刷新。不跑 GPU/build、不改 runtime。

| 阶段/工作包 | 建议 owner | 协作者/输入 | 交付/验收 | 前置/写入边界 |
|---|---|---|---|---|
| **T1a CPU-leg 先验（零代码）— 已完成 2026-12-22：NO-GO** | `c1-decode` | `strata-generic-audit`（设计/复核），`decode262`（C8 读数缺失） | **报告 `.temp/strata_t1/T1A_REPORT.md`**：IQ3 4K C1 off/policy/both 16.35/15.97/15.93 tok/s（噪声）；auto half=1/4145、acted 1 layer/4 routes、m*=0.1；无 wall win → **R4 关闭；不写 runtime** | 结论已出；C8 缺测（guard kill 11922.2）；不再追 T1a |
| **T1b layer-major 免费模拟 — 已完成（task-22）** | `prefill262` | `prefill-prof`、`strata-generic-audit` | **报告 `.temp/strata_t1/T1B_REPORT.md`：precision 32K 6.54×、95K superchunk 6.59×（125.9→19.26GiB/lane；369.5→56.0GiB/lane），<2× 不触发；nonres18.1%<Strata55%；Flash v6/v5_e2 profile 估 ~8× 但真实 trace 缺失** | T1b 完成；Flash trace → T5a/task27 |
| **T1c 适用面/样本确认（task-23，已完成本刷新）**：q4native/e2 host tier；e2/Flash adaptive + **task18 learning 四件全 PASS**；QSA streamed 六件；static feasibility/pageable margin cap；262k 证据不对称 | `strata-qwen4-audit` | `strata-generic-audit`（review）、`c1-decode`/`controller-wire`（读日志） | **结论见 §0.2**；后续只读更新；事实以 task-17/18 qsa 文档为准 | 只读；docs only |
| **T1d auto-KV ceiling 算术（task-23，已完成）→ R6 CLOSED** | `strata-qwen4-audit` | `strata-generic-audit`（review）、`c8kv`（auto-KV 原 owner） | **§0.2**：host OK（OS-only）/WDDM cap 未测；device free 0–58MiB；slot shrink 612/714MiB 只是理论；**R6 closed，不做** | 只读；不替换 KV；不写 runtime；不再启动 T6 |
| **T2 host-tier adaptive 第一波（R1+R2）— task-25** | `controller-wire`（in_progress） | `c1-decode`（A/B）、`decode262`（long decode）、`strata-generic-audit`（复核） | precedence：precision/q4native 先 A/B；**e2/Q4X learning 已全 PASS（task18 §279）**，随后扩展；A/B 可 env-gated，**最终 controller 自动决策（no env）**；不再改 adaptive gate（已六件） | 写 `model_instance.cpp`/`expert_stream.cpp`；task-25 in_progress；先 precision/q4native |
| **T3 CPU-miss 策略（R4）— 已关闭** | — | — | **T1a 结论 NO-GO（见 R4/T1a 报告）；不做 policy/auto-default，不写 runtime** | — |
| **T4 W8A8 dense prefill（R3）— task-26** | `ffn-prefill`（in_progress） | `prefill-kernel3`/`prefill262`、`strata-qwen4-audit`（数据格式）、`c1-decode`（gates） | task-26 先 profile 可行性/数值合同；4K/32K prefill A/B + PPL/显存头寸；A/B 可 opt-in，**过数值/显存 gate 后 controller auto（no env）** | 写 `src/ops/w4a8`/linear 等；先 profile dense；不与 T2/T5 同文件 |
| **T5 layer-major pp-pool（R5）— 待 T5a 后** | `prefill262` + `prefill-prof` | `ffn-prefill`、`c8-sched`、`strata-generic-audit` | **T1b 已完成**（precision 6.54×/6.59×）；**唯一硬缺口=Flash-Next 真实 route trace（T5a=task-27）**；之后 32K 单流原型；4K unchanged；非 bitwise 合同；**最终 controller 自动阈值（no env）** | 大范围 prefill/program；高风险；task-27 后定阈值 |
| **T5a Flash-Next 32K/95K route histogram（task-27）** | `prefill262`（完成） | `prefill-prof`（review）、`strata-generic-audit` | 采 v6/e2v5 真实 union/sum；补 T1b 唯一实测缺口；验证 auto 门槛；不默认改 | 需 GPU GRANT（bench_mutex+guard12000/16000）；先 CPU prep |
| **T6 auto-KV / host ceiling（R6）— 已关闭** | — | — | **R6 CLOSED（T1d）；不再进入 M 原型**；保留 §0.2 ceiling 记录 | 不要写 qsa/kv stream/model_instance；不替换 host tier |
| **T7 PLE LRU（R7，task-24）— 已完成 auto/no-env** | `decode262`（done） | `strata-qwen4-audit`（review） | **`f3ee696e5` auto/no-env 默认 8-way LRU，小预算 fallback 4-way；`NINFER_PLE_ROW_LRU` 仅 override/opt-out；no-env 24-id/PPL golden、auto hit80.229%；task-24 完成** | 单文件 `src/models/common/text_arch/ple/row_reader.cpp`；env 只 override/debug |
| **T8 QSA selector 研究（R8）** | 待 lead（建议 `prefill-kernel3` / `decode262`） | `strata-qwen4-audit`、`prefill262` | 先 nsys 证明 selector 占比；只有占比大才 A/B；PA_I8_TR 不做 | QSA kernels；单独评审；不与 T4 同文件 |
| **T9 VHEAD q5 PoC（R9）** | 待 lead（建议 `decode-nonmoe` + `moe-decode-kernel`） | `c1-decode`（reference）、`strata-qwen4-audit` | 先 head microprofile；仅 greedy；无显著收益就停；A/B 可 env，**最终 controller auto（no env）** | head/shape kernel；与 decode 任务协调 |
| **T10 HC BF16TC（R10）— NO-GO（task-32 完成）** | `decode-nonmoe`（完成） | `strata-qwen4-audit` review | **CPU-only 核实：三件 35B HC 全 BF16 compact；Qwen4Exp IQ3/native/v6 text BF16 但 rank320 不满足 LR%128；v5_e2 q5_g64；非 bit-exact；lead 决定严格 golden 下 NO-GO；不实现**（`.temp/strata_r10/R10_REPORT.md`） | 无代码/GPU；仅 lead 以后批准新数值合同且 R5/R9 解决再议 |
| **T11 门禁/发布** | `c1-decode` + `release-final` | 各 workstream owner | 每个候选独立 gate；只有 lead 批准才默认开；更新 release notes/矩阵 | 不替候选省 gate；使用 bench_mutex |

**当前动作**：task-21/T1a 完成=NO-GO、task-22/T1b 完成、task-24/R7 完成 auto/no-env；**R4/R6 关闭**。下一波：**T2=task-25（controller-wire）**、**T4=task-26（ffn-prefill）**、**T5a=task-27（prefill262）**均 in_progress。task-18 已完成（Q4X learning 全 PASS）；task-13/17/19/20 已关闭（e2v5 LMCache T2 未验证）。T3/T6 不再启动。

---

## 7. 结论与下一步（不实现）

- **已做（本任务 / task-28 刷新）**：源码核实（新/旧 snapshot、PR #10502、最新快照）、两条审计（Qwen4 CUDA 与 generic/FlashNext）、交叉核对（generic-audit；含 task-16 q4native host-tier、task-23 T1d correction）、**本次纳入 T1a/T1b 报告、R7 auto/no-env `f3ee696e5`、task-18 学习闭环、task-13/17/19/20 关闭**；**当前 HEAD `d2e456fac`，复核基线 `c2c3dabbb`**（task25/26 后续代码不在本次 docs 复核内）。本任务未运行 GPU/build；**task-17/18/21/22/24 的 runtime 代码/GPU 证据由其他 agent 落盘，已作为现状引用**。
- **T1c verdict**：六件 host tier + QSA streamed host tier（262k 配置）成立；**adaptive code gate 六件且 Q4X IQ3/e2v5/native 4k learning→profiled 全 PASS**（task18 §279）；WDDM governor 六件 enabled，**仅 precision 缩 pool**，非 precision safe-floor=current；Qwen4Exp native/e2v5 262k pageable dynamic + 16GiB margin cap PASS；IQ3 262k static pinned PASS；**262k 证据不对称，只有 q4native/precision 有约 full 262k-token prompt；e2 post-task17 只 31k/1264，Q4X 只 1293-token prompt**；**R7 task-24 完成：`f3ee696e5` auto/no-env 默认 LRU8，no-env gates PASS，auto hit 80.229%**。
- **T1d verdict/flags**：`HOST_PIN_OK`（QSA host 1632MiB 在 OS-only host ceiling 内；floor/cap residual 8.9–10.3GiB；WDDM DXGI cap 未测）/ `DEVICE_HEADROOM_FAIL`（free 0–58MiB << 700）/ `SLOT_SHRINK_THEORETICAL`（612–714MiB；8192 后仍<700；4096 仅勉强且 full-prompt 未验）/ `FULL_262K_PROMPT_UNVERIFIED` / `WDDM_CEILING_UNMEASURED` → **R6 已关闭（task-28）**。
- **T1b verdict（2026-12-22，prefill262，task-22 完成）**：`.temp/strata_t1/T1B_REPORT.md`：**precision 实测 32K union/sum=6.54×、95K（94,208 前缀）superchunk=6.59×**（125.9→19.26GiB/lane；369.5→56.0GiB/lane），**<2× 停止规则不触发**；但 precision nonresident=18.1%<Strata55%（spilled4,578MiB≥4GiB）。**Flash-Next v6/v5_e2 只过 host 门槛，真实 route trace 缺失，profile 估≈8×**；**T5a=task-27** 采集 32K/95K 真实 histogram 后才定 R5 auto/原型。**最终仍 controller auto threshold；不能把 precision 永久做成 env-only。**
- **T1a verdict（2026-12-22，c1-decode）**：**R4 CPU-miss = NO-GO，zero-code 关闭**。报告 `.temp/strata_t1/T1A_REPORT.md`：IQ3 full 4K C1（maxctx8192,maxnew32）off/policy/both = 16.35/15.97/15.93 tok/s（−2.3%/−2.6% 噪声）；旧 6.38→2.48 崩未复现；reduced-memory diag（maxctx4096,maxnew16,SPLIT_TIMING）`both_t` auto `layer-level=1/4145 (half=1 copy=4144)`、`acted=1 layer/4 routes`、`m*=0.1`、`span 4732.4us@6 compute 3684.8us@6 per exp (5 GFLOPS)`；`cpu share routes=2/53613`；auto 决策几乎总 copy → 无 wall win。**C8 诊断缺失**（guard kill 11922.2<12000，未重试）。per-quant CPU µs：v5_e2 6.8µs/exp@t1、35B 44–62µs/exp、IQ3 ggml ledger 4.7–5.1ms/exp。**T3 随 R4 关闭，不再做 auto-default CPU leg 或内核移植。**
- **下一步（按最终启用政策）**：**R4/R6 已关闭**；**R7 已交付 auto/no-env 默认**；**T1b 完成，R5 仅缺 Flash-Next 真实 route trace → T5a=task-27**；下一波 **T2=task-25（controller-wire）、T4=task-26（ffn-prefill）、T5a=task-27（prefill262）in_progress**。task-13/17/18/19/20 已关闭；仅 **Qwen4Exp e2v5 LMCache T2 未验证**（T1 6/6、T2 5/6）。A/B 可 env，但**不以用户设 env 作为最终验收**；最终 controller auto，env 仅覆盖/调试/opt-out。**不再写“e2/Flash adaptive 不适用”或“QSA streamed 默认关”。**
- **Q4native** 按 task-16 证据**同时**纳入 host-tier 通用候选（prompt-warm/zero-stall A/B；QSA host tier 默认；**CPU-miss 已随 R4 NO-GO 关闭、R6 auto-KV 已关闭**）与 kernel/QSA/DFlash2 共享研究；host-tier 通用收益不能预设，需以 final3/后续 A/B 为准。
- **文档后续**：若 T1 结论改变候选排序，更新本文件对应条目的“状态/结论”；实现后的实测数字另写 `qwen4-qsa-sparse-gqa-occupancy-redesign.md` 或新的 §，不要回填本计划的“预期”为实测。

---

### 参考索引（最短）

- Strata：`engine/include/strata/core/{cpu_moe_pool,async_promo,wide_lfuse_16,sh_q8_reuse,qsa_topk_policy,device_hits_plan,host_graph_launch,pf_alias,pcie_fetch_overlap}.hpp`；`engine/include/strata/program/{kv_auto_spill,kve3_auto}.hpp`；`engine/src/prefill/prefill.cpp:13643-13690,12291-12410`；`engine/src/prefill/gemm.cu:107,2414-2590`；`engine/src/program/generate.cpp:9361-9617,19606-19824,20170-20438,21338-21361`；`engine/src/ngram/ple_reader.cpp:34-90`；`engine/src/kernels/cuda/{qsa_select.cu,qsa_prompt_attn.cu,vhead_bitplane.cu,fused_gr.cu}`；`engine/src/kernels/ngram.cpp`；`engine/src/core/nv_defaults.cpp:171-209`。
- ninfer：`src/runtime/engine/model_instance.cpp:313-318,574,996-1008,1392,2498-2500,2677,2682,3234-3240,3369-3377,3415-3421,3871`；`src/models/common/text_arch/execution/{cpu_path_policy.h,expert_stream.cpp}`；`src/models/common/text_arch/ple/row_reader.cpp:101-104,325-339`；`src/models/common/text_arch/program/prefill.cpp:96-147`；`src/ops/softmax_attention/qsa/{indexer_score.cuh,indexer_select.cuh}`；`src/ops/w4a8/w4a8_gemm.cu`；`src/ops/gated_residual/mix`；`docs/maintainer/qwen4-a3b-release-notes.md`、`qwen4-qsa-sparse-gqa-occupancy-redesign.md`（§260-272）、`runtime-spill-state-capability-2026-12-22.md`、`fp8-coverage.md`。
- 审计/交叉核对：`.temp/strata_audit_qwen4.md`；`.temp/strata_audit_generic_flashnext.md`；`.temp/strata_generic_task14_review_notes.md`。

---

## 8. task-29 R5 Stage-0（2026-12-22，CPU-only）：T5a 结果 → 收益 / 预注册数值合同 / 最小原型设计

> 全文 `.temp/strata_r5/R5_STAGE0.md`，数字 `.temp/strata_r5/stage0_numbers.json`。本节只摘要；**本轮无 runtime/GPU**。

### 8.1 T5a 实测（task-27 完成；fresh bench sha `C575FA0A…`；48 层×512/top-10，chunk 4096）
| variant | 32K union/sum | 95K superchunk(32768) | 95K whole | nonresident | spilled(host_cache) | guard min_free / wall |
|---|---:|---:|---:|---:|---:|---|
| v6 | **7.091×**（153,383→21,632） | **7.165×**（432,078→60,303） | 19.744× | 60.59%/61.70% | 39,439/40,161 MiB | 13,086.1/13,720.8 MiB；37.6/65.2 s |
| v5_e2 | **7.496×**（182,787→24,384） | **7.278×**（523,754→71,966） | 21.428× | 77.34%/77.34% | 6,798/6,829 MiB | 35,842.9/36,161.4 MiB；109.7/305.3 s |
| precision（T1b, per lane） | 6.539× | 6.595× | 17.955× | 18.06% ✗ | 4,578 MiB | —（T1b） |

（`[moehist]`：tok Counter 只 4096，384/1104 条，L=48 断言过；`layer=seq%40` 已按调用顺序重排。95K = 23×4096。）

### 8.2 预期收益（阶段 0 结论）
- 流量（expert-form 字节，blob=v6 2,777,088 B / e2 3,932,160 B / precision 2,592,768 B per (layer,expert)）：
  v6 32K **396.7→55.9 GiB（−85.9%）**；v6 95K 1117.5→156.0 GiB；e2 32K **669.4→89.3 GiB（−86.7%）**；e2 95K 1918.0→263.5 GiB；
  precision 32K 125.9→19.26 GiB/lane、95K 369.5→56.0 GiB/lane。扣掉常驻份额后的“实际上传 ratio”仍是 ~6.4–7.4×。
- **端到端不是 7×**：只有 `ensure` 可砍。4K stage 实测 `ensure 22.6 / 66.78 ms/layer = 33.8%`（mixer 24.93、route 18.0 不动）。
  `speedup = 1/(1 − s·(1−1/ratio))`：s=0.34 → **1.41×**（v6 32K 18.24→12.9 s）；s=0.5→1.75×；s=0.6→2.06×；s=1 上限 7.09×。
  e2 s 未测（pageable host，32K 每 token 比 v6 慢 5.8× → s 可能更高：0.6→2.1×、0.8→3.2×）；precision 只有 ~18% 非驻留 → 实际收益小且不自动。
  **必须先做 Stage-0.5：用现有 env（`NINFER_STAGE_TIMING=1 NINFER_ROUTE_SPLIT=1 NINFER_EXPERT_TIMING=1`）量 v6 32K 的 s；s<0.25 → NO-GO（不写原型）。**

### 8.3 预注册 numeric contract（先写死，后测；details §4 of R5_STAGE0.md）
| gate | 阈值 |
|---|---|
| N1 first-token KL（32 条固定 32K prompt，第 1 生成 token 分布） | **mean ≤0.010 nats；p95 ≤0.020；max ≤0.050** |
| N2 top-1 agreement（同 prompt 集） | **≥97%（≥31/32）** |
| N3 PPL（必须用触发 layer-major 的配置，context≥8192 / chunk 4096；baseline 现测冻结） | **|ΔPPL|/PPL ≤0.10% 且 |Δ mean_nll| ≤0.004** |
| N4 determinism（每 arm 同配置 2 次） | token ids / top-k tsv / PPL **逐位相同** |
| N5 4K unchanged（4052 token、chunk4096 不触发）：24-id golden + PPL **58.445**（nll 4.068083, 3294 tok, `ppl_fix4`） | **逐位相同**；任何差 = fail |
| N6 性能（32K C1 bench `-p 32768 -r 3 --warmup 1`，A/B 交替） | **prefill speedup ≥1.15×（中位）**；decode tg32 退化 ≤2%；peak mem ≤+256MiB |
| N7 泄漏/安全 | 4K / q4native / precision / e2 不生效；无 crash/NaN；guard kill → STOP（guard 仍 12/16） |

- 外部 Strata 0.2.7：“first-token KL 0.0007–0.009、same top-1、2×A4000”**只作参照，不作 gate**；我们自己的 delta 未测 → 必须先量。
- 任一 gate fail → env 默认关、不写 controller auto；4K 变化视为 bug 回退；性能 <1.15× → NO-GO。

### 8.4 最小原型（Stage-1，仅批准后；env-only 默认 off）
- 范围：**只 FlashNext v6、32K、C1、chunk 4096、superchunk 32768（8×4096）、n≥8192**；4K（4052）/chunk 1024 一律不走；不 decode、不 loop、无多模态。
- seam：chunk loop `program/prefill.cpp:96-147`；layer loop `execution/text.cpp:~4090`；需把 `run_one_layer` 拆 mixer/router 半与 FFN 半
  → layer 外层：对 layer l、c=0..7 顺序跑 mixer/router 存 8 份 hidden（32768×2560 bf16 ≈160 MiB/份 ×2 ≈320 MiB，需核 activation 预算），
  再 `ensure(route union)` 一次，再 c=0..7 跑 FFN；然后 layer l+1。**主要风险/工作量在此拆分与跨 chunk 状态（QSA/GDN/PLE）顺序。**
- 显式 env（名字待 lead）`NINFER_PREFILL_LAYER_MAJOR=1`；default 无 env = 旧路径不变。
- 通过全部 N1–N7 + lead 批准后才谈 controller auto/no-env 默认；**最终形态必须 controller 自动（用户政策），env 只覆盖/调试/opt-out**。

### 8.5 controller auto（T5a 数据面建议）
- **v6 与 v5_e2 过现有 Strata 阈值**（55% nonresident / 4 GiB spilled）→ 可作 auto 候选（过 Stage-1 gates 后）；**precision 18.06% ✗ → 只显式**；
  4K 不触发；q4native 不在对象。95K 收益按 superchunk 算（7.17/7.28×），**不能拿整段 whole 19.7/21.4×**。

### 8.6 task-36 Stage-0.5 实测（2026-12-22 14:24，v6 32K C1；fresh bench `C575FA0A`；不改代码）

- 现有 env：`NINFER_STAGE_TIMING=1 NINFER_ROUTE_SPLIT=1 NINFER_EXPERT_TIMING=1`（+`NINFER_WARM_SECOND_CHANCE_SLOTS=0`），
  bench `-p 32768 -r 1 --warmup 0 --prefill-chunk 4096 --max-ctx 33280 --kv-dtype rk4v4 --no-cuda-graph`；
  guard rc0 killed=False min_free **12,059.8 MiB**（离 12000 地板 59.8 MiB），wall **36.4 s**，**1612.92 tok/s**（20.32 s）。
- **s = ensure / layer total = 0.385**（48 个 8-layer 窗口均值：layer 50.22 ms = mixer 2.13 + ffn 48.08；ensure **19.33**；
  route wait 28.47 是 host 等异步 GPU 的等待、不缩）；**稳态（去第一 chunk w0–5 冷启动）s=0.351**（layer 44.04、ensure 15.46；
  median window 0.331）。范围 0.34–0.39。
- **s≥0.25 → 过 Stage-0.5 gate；R5 不 NO-GO，可提 Stage-1（仍未写代码，等 lead 批）**。预测
  `speedup=1/(1−s·(1−1/7.091))`：**1.43×（s=0.351）–1.49×（s=0.385）**；实例 16.91 s→11.81 s / 19.28→12.90 s。
- 报告 `.temp/strata_r5/T36_STAGE05.md`、数字 `t36_numbers.json`、日志 `logs/t36_v6_32768_stage.*`、guard `guard_t36_v6_32k.json`。
- 下一步：lead 批准 Stage-1 后按 §8.4 / `R5_STAGE0.md` §5 的 env-only v6 32K C1 superchunk=32768 原型；过 N1–N7 前默认不变。

### 8.7 task-37 R5 Stage-1 CPU-only 设计（2026-12-22 14:3x）：内存预算/seam + 合同修订（无代码/无 GPU）

> 全文 `.temp/strata_r5/T37_MEMORY_SEAM.md`。**只设计，未写 runtime。**

- **seat-window 解决 union 座位**（prefill-prof blocker）：默认 `NINFER_EXPERT_LAYER_WINDOW` on → prefill `ensure_split` 的 `seat_window`
  令 `capacity=count_=512`（`expert_stream.cpp:4697-4700,5206`），`place_window`（`expert_cache.cpp:2583`）让一个 layer 的 3 个 bank 借
  class-mate 的 seats。v6 32K per-layer union mean 450.7 / **max 493 ≤512** → `ensure(union)` 合法（**先用 `NINFER_SPLIT_LAYER_TRACE=1` 验证
  `seats≥wanted`**，不行就停）。Stage-0 的 “6.35× 单次上传” 假设作废：union 可整体入座 → upload distinct 比 = 7.09×。
- **内存预算（T36 实测）**：host headroom 仅 **59.8 MiB**（min_free 12059.8 / floor 12000）→ **不新增任何 host 分配**；device free
  **479.2 MiB**（wddm governor 已在 low 700 以下；pool floor 16208 不可缩）；workspace 1.07 GiB；`roots.residual`=hidden 20 MiB/chunk。
  **只需 1 套 8×4096×2560 BF16 = 160 MiB**（in-place，不是 2×320），复用 chunk0 的 residual → **净增 ~140 MiB** + ids/coeff 2.5 + pos 0.3
  ≈ **+143 MiB < N6 的 +256 MiB**；放 device workspace（env on 时 plan 加 `superchunk_hidden`，workspace 1.07→~1.21 GiB；env off plan 不变）。
  preflight：加后显存余 <250 MiB 就停。**开放项：PLE window 需 8 chunk 同时活（`PleTextStage::device_bytes` 待 CPU 核）；未核前不写代码。**
- **s=ensure 是 upper bound**：先做 **Stage-0.6**（一次 GPU、无代码）：T36 同命令 + `NINFER_ENSURE_SPLIT=1`，读 `[spl] upload=` →
  `s_upload = upload/layer_total`；预注册 `s_upload<0.25 → NO-GO`，≥0.25 用它重算预测（<1.15× 仍 NO-GO）。
- **seam**：触发门 `env NINFER_PREFILL_LAYER_MAJOR && FlashNext v6 几何 (48层,H2560,I640,E512,K10) && chunk==4096 && T%4096==0 &&
  8192≤T≤32768 && base==0 && !split && !multimodal && 无 MTP && C1`（4K/1024/其它 variant 一律旧路径、零副作用，判在 alloc/reset 之前）。
  layer 外、chunk 内：在 chunk 序跑 mixer+**router-only** → 存 ids/coeff → `ensure(union)` 一次 → chunk 序 **ffn-apply**（跳过 ensure）。
  需把 `split_moe_ffn` 拆 router-only / apply-only（`ffn.cpp:3166,3172,3837,4058`）+ `ensure` 的 union 集合薄封装；**写 scope 需扩 ffn.cpp/expert_stream**。
  保持每 chunk routed_swiglu 调用与 token 序不变 → 期望接近 bit-exact，但 N1–N5 合同照跑。开放项：PLE window×8、positions、state 顺序、layer graph off。
- **合同 v2（review 后）**：N1 → **10 个 disjoint 32K slices**（corpus 327,680 / 32768 =10；mean≤0.010 nats, max≤0.050；top-8 union 归一化 +
  mass≥99% 否则全 logits）；N2 → **32/32 同 top1**（31/32 不足 97%）；N3 → **≥16K 固定长流**（16384 slice，context16384/chunk4096/stride 冻结）
  + baseline 现测；**ΔPPL≤0.10% 且 Δnll≤0.001**；N4 → **baseline×2 预检**（基线自身可重复性）；N5 → PPL 58.445 用原配置 **ctx4096/chunk1024/stride2048/
  kv fp8-e4m3-r256/n4_q1**，另加 **chunk4096 boundary bench**（显式 `--prefill-chunk 4096`）；N6 保持 **+256 MiB**（不要 320 假设）；
  N7 加：env 对 precision/q4native/e2 无副作用、4K 设 env 不触发、guard kill→STOP；-r 3 中位、warmup 不计（warmup 也走 layer-major）。
- **audit 修正**：T5a `spilled(host_cache)` 是 **proxy/lower bound**（源 `spilled_bytes` = 非驻留 `blob_bytes` 之和更大，两者都≥4GiB，结论仍 PASS；
  55% 门槛是代码，旧 15% 注释不算）；precision 18.06% = “不满足 Strata 55% auto 门槛；controller 阈值另由 lead 定”（非永久 env-only）；
  Strata KL 只 context（快照内含 0.0007–0.009 与 0.012–0.018 两种，不自洽，不能当 gate）；补 `pp_pool_tracker.hpp:1-145`、`prefill.hpp:115-118,398-453`、
  `prefill.cpp:10853-10855,10930,11258,12063,13644`、`sm120_series.hpp:203-226` 引用。
- **下一步**：lead review 本设计 → 批 Stage-0.6（`NINFER_ENSURE_SPLIT=1`）→ 过门再谈 Stage-1 代码。
- **PLE 量化（task-37 追加，写代码前已核）**：PLE 常数 channels=10240, projection_rows=12800 → 单窗 scratch
  `(12800+2*10240)*4096*2 = 260.0 MiB`；**8 窗同时 = 2.03 GiB 不可行**。PLE 仅 `ple_layer_ids=[1]` 一层（e2 conversion json；v6 log
  `text/layers/1/ple/table`）→ layer-major 在 layer1 的 chunk 循环里按 c=0..7 **逐 chunk 单窗复用**（同形 scratch 复用 → **PLE 无新增显存**，
  仍是现有 260 MiB）；需把 `PlePassWindow` begin/close 从 chunk 开始移到 layer1 chunk 迭代并核 commit/history/deferred。**总增量仍 ~+143 MiB**。

### 8.8 task-38 Stage-0.6 实测（2026-12-22 14:38，v6 32K C1，+`NINFER_ENSURE_SPLIT=1`，fresh bench C575FA0A，无代码）

- guard rc0 killed=False **min_free 13,244.2 MiB** / wall 32.1 s / bench **1773.35 tok/s**（18.48 s）；`[spl]`/`[layer]` 各 48 行。
- **s_upload := upload-turn / layer_total**（读 probe 位置：async-fill 主路径的 upload 计在 `upload-turn` s[13]；打印的 `upload` 槽 s[10]
  是本路径被跳过的 fallback 分支 ≈0.001 ms）：**all 0.3625（17.269/47.64）、steady(w6–47) 0.3229（13.736/42.54）**，
  window mean .3371 / median .3667 / range .167–.628（首 chunk .504）。`[spl]` total 18.08 几乎全为 upload-turn；
  `[ffn]` ensure 18.09/47.64=.380 与 T36 的 .351–.385 一致。
- **过门：s_upload 0.323–0.363 ≥0.25；pred = 1/(1−s·(1−1/7.091)) = 1.384×（steady）–1.452×（all） ≥1.15× →
  提出 Stage-1 code proposal（仍等 lead 批，未写代码）**。
- 报告 `.temp/strata_r5/T38_STAGE06.md` / `t38_numbers.json` / `logs/t36_v6_32768_upload.*` / `guard_t38_v6_32k_upload.json`；
  设计仍以 `.temp/strata_r5/T37_MEMORY_SEAM.md` 为准（PLE 单窗复用 260 MiB 无增量；总 +143 MiB；seat window 需 trace 验证）。

### 8.9 task-37 通用化重设计（2026-12-22 14:5x，CPU-only，代码暂停/0 src 改动）

> 全文 `.temp/strata_r5/R5_GENERIC_REDESIGN.md`。取代 T37 §5.1 的硬编码/硬排除。

- **修正 1（prefill-prof）**：真实 upload 缩减比不是 7.09×。T36 `[upload-src]` cum ram+ssd≈**164.36 GiB**（lower bound）vs sum_distinct blob 396.7 GiB
  → baseline 已因常驻复用只上传 ~41%；union=55.95 GiB → **R≈2.94×**（界 2.94–7.09）。预测重算：s_ensure .351–.385→**1.30–1.34×**；
  s_upload .323–.363→**1.27–1.31×**；报区间 [s_upload,s_ensure]=[0.323,0.385]。R=2.94 下 1.15× ⇔ s≥**0.20**（旧 .25 门偏保守，仍过）。
- **修正 2（新发现、最重）**：T37 的 +143 MiB 预算漏了 **HC 四流状态**。Qwen4Exp `hc_count=4`；`text_hc_roots` 每 chunk：
  residual 10240×4096 BF16=80 MiB、normalized 80、input 20、output 20、injection 0.06 → **200.1 MiB/chunk**（T37 只算 2560-wide hidden 20）。
  layer-major 要 8 chunks post-mixer 状态同时活 → **8×200=1.56 GiB**（最省也 residual 80×8=640 MiB）；
  可用 = device free 479.2 − preflight 250 = **≤229 MiB**（N6 +256 MiB）→ **G-F FAIL**。缩小 superchunk：2 chunks=8192 内存 400 MiB 仍超，
  且 union/sum 只有 **1.946×<2×**（T5a hist 重算：2ch 78,806 union；4ch 40,824=3.757×；8ch 21,632=7.091×）→ 无可行 superchunk。
  ⇒ **按准确状态预算，R5 对唯一过阈值的 HC 模型（v6/e2）不可行；precision 18.06% 不过 55%、q4native 不自动 → 当前无候选。**
  需 lead 裁：关闭 R5 / 授权状态重设计（研究级）/ 只非 HC（等同关闭）。**不能带错误预算写代码。**
- **通用资格（无名字/几何硬编码）**：G-A routed-MoE split pool 结构；G-B `superchunk 32768`、chunk|32768、n_chunks≥2、T≥8192 且 n≥2T、尾部<2 chunks 老路径；
  G-C 非驻留≥55% 且 spilled blob≥4 GiB；G-D union/sum≥2× 且收益比 R=实测 upload bytes/union bytes；G-E union 能 seat（`seats≥wanted` else fallback）；
  G-F **通用状态内存公式**（hidden + HC roots + taps + route ids；`workspace_peak_after≤before+256 MiB` 且 `free−state_total≥250 MiB`，host delta=0）；
  G-G 不排除 C>1/MTP/DFlash2/LOOP/multimodal/prefix（roadmap 见下）。
- **能力矩阵/阶段**：P1 v6 32K C1 chunk4096（仅 A/B 测试配置，不是边界）；P2 形状/PLE/prefix + e2v5 按阈值 next；P3 C>1（per-lane 独立 state ×C，preflight scaling）；
  P4 MTP/DFlash2 taps（按 chunk 序发 tap，主干 layer-major，draft 另跑）；P5 LOOP（`layer_schedule` 每 step 作外层；loop state ×chunks）/ multimodal（显式 chunk plan，变宽 chunk）。
  **最终 controller auto/no-env**（按 §1 runtime 谓词逐请求），`NINFER_PREFILL_LAYER_MAJOR` 仅 prototype override/opt-out。无 artifact 名/几何常量/feature 永久排除。
- N6 peak 度量明确：bench `memory:` workspace envelope、`[ledger] vram used/cap`、`nvidia-smi` min free 都报；+256MiB=envelope 峰值差，free-after≥250 独立 abort。
  N3 需先验证 PPL harness 真以 `--prefill-chunk 4096` 发 16384-wide prefill。
- 代码暂停（src 未改）；等 lead 对 HC 内存 + 通用设计 review。

### 8.10 R5 layer-major **NO-GO 关闭**（2026-12-22，task-37，lead 决定；**未写代码**）

- 证据链：T1b（precision 6.54×/6.59×，18.06%<55% 不自动）→ T5a 真实 `[moehist]`（v6 32K 7.091×、95K sc 7.165×、e2 32K 7.496×、95K sc 7.278×；nonresident v6 60.59/61.70%、e2 77.34%）
  → task-29 Stage-0（字节 −84.9–86.7%；4K ensure 份额 33.8%；预注册合同 N1–N7 v2）→ task-36 Stage-0.5（s_ensure 0.351–0.385）→ task-38 Stage-0.6
  （upload-turn s_upload 0.3229–0.3625，[s_upload,s_ensure]=[0.323,0.385]）→ prefill-prof 修正 **R=2.94×**（baseline `[upload-src]` cum 164.36 GiB vs sum 396.7 GiB，
  union 55.95 GiB）→ 预测 **1.27–1.34×**（N6≥1.15× 仍过；R=2.94 下阈值 s≥0.20）→ T37 通用状态内存重算发现 **HC 四流状态**。
- **HC state（决定性）**：Qwen4Exp `hc_count=4`；`text_hc_roots` 每 chunk：residual 10240×4096 BF16=80 MiB、normalized 80、input 20、output 20、injection 0.06
  → **200.1 MiB/chunk**（T37 的 +143 MiB 只算了 2560-wide hidden 20）；8 chunks = **1.56 GiB**（最省 residual-only 640 MiB）。
  可用 = device free 479.2 − preflight 250 = **≤229 MiB**（N6 +256 MiB）→ **G-F FAIL**。2 chunks(8192)=400 MiB 仍超且 union/sum=**1.946×<2×**
  （T5a hist：2ch union 78,806、4ch 40,824→3.757×、8ch 21,632→7.091×）；4ch=800 MiB；**无可行 superchunk**。
  v6/e2 皆 HC；precision 18.06%<55%；q4native 不自动 → **无候选同时过阈值+内存**。host 余量 59.8 MiB、pool floor 16208 不可缩 → 无现成空间。
- **结论：R5 = NO-GO（当前证据）；不写代码、不默认、不进 controller auto。** 仅当 lead/user 明确授权研究级 out-of-core/压缩/重算状态存储才重开（不是现在）。
- 通用设计（无 artifact 名/几何常量/feature 硬排除；runtime 门槛 G-A…G-G；能力矩阵 C>1/MTP/DFlash2/LOOP/prefix/multimodal/PLE/HC 的 roadmap；
  最终 controller auto/no-env、env 仅 prototype）保留：`.temp/strata_r5/R5_GENERIC_REDESIGN.md`。其它记录：`T1B_REPORT.md`、`T5A_RESULTS.md`、`T5A_PLAN.md`、
  `R5_STAGE0.md`、`T36_STAGE05.md`、`T38_STAGE06.md`、`T37_MEMORY_SEAM.md`（含 §10 PLE 量化）、`t1b_precision.json`、`t5a_*.result.json`、`t36_numbers.json`、`t38_numbers.json`。
- 合同 v2（N1–N7）未执行（无 prototype），保留为未来重启的预注册 gate。不改默认、不改 runtime（src 0 改动）。

