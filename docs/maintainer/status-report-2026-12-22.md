# Qwen4 / Qwen4Exp 状态与结果报告（截至 2026-12-22）

> **FINAL5 UPDATE (2026-12-23):** this baseline snapshot is superseded by final5. The current
> authoritative report is **`final-report-2026-12-23.md`** and the final5 section of
> `qwen4-a3b-release-notes.md` (code HEAD `9fc7ef42f`; packaging docs HEAD `78a5c33d0`; release
> `R:\infer-a3b-release-20261223-final5`; final4 removed after final5 verification). Includes
> P0d/P2-groundwork limits, task58/60 lazy vision + reclaim, task65 vision-span cache re-enabled,
> task62/63 throughput/console audit. The final4 addendum below is historical.

> **FINAL ADDENDUM — final4 (2026-12-22):** this file is the baseline snapshot at
> `acbc13eb7` (before tasks 29–49); its LMCache 5/6, “final3 still current / no final4”
> and task-number statements below are stale. The authoritative final status and final4
> release facts are in **`final-report-2026-12-22.md`** and the final4 section of
> `qwen4-a3b-release-notes.md` (HEAD `b51bfc7f5`; release
> `R:\infer-a3b-release-20261222-final4`). In particular: LMCache T1 6/6 + T2 6/6;
> generic adaptive-seat auto default enabled/validated (task49); task35 limited,
> task41 complete (T2-auto no-env still unverified); task44/45/46 limited historical
> arms; task18 six-artifact runtime switching complete.

- 仓库：`H:/TeleAgentWorks/ninfer-4090-port/ninfer`（`H:/TeleAgentWorks/infer-4090-port/infer` junction）
- 分支：`qsa-host-tier-batch-pager`
- 报告基线：`acbc13eb787d401d77d1328892f96f860cabb734`，worktree clean（仅本报告为新增 docs）
- 时间：2026-12-22 14:03 +08
- 任务板：**28/28 completed，0 in_progress**
- 验收总原则：默认/推荐路径应为 **零环境变量**；controller 自动判定。env 只作显式 override、debug、opt-out。GPU 验证必须单一 token，`bench_mutex` 外层 + `bench_guard` 内层（start-min 16 GiB，kill floor 12 GiB）；一次一 server。xing4.1 只用于简单前端/美术，核心内核/内存/调优不使用。

## 0. 已发布资产与当前构建

### final3 release（冻结，未改动）
- `R:/infer-a3b-release-20261222-final3`
- 28 files / 2,111,507,408 bytes
- manifest.json SHA256：`557d1ad7b7c87acc009c133700d8688f2cd16d46167caf30c56af5d630ac894f`
- SHA256SUMS.txt SHA256：`3f455920f546cc1d3a1dba99be72f1219bcb64736d8165b4cebc3cfa361fae09`
- released exe：
  - serve `93f6d85138a4aacfc1080e0ae97eb6ee8e97816788bb0f0a29ea50f2cb122378`
  - ninfer `13f0129cf07a7c428b330a9d1d1f33b52959da5cf6baf53ed8b01e6333f89536`
  - perplexity `958f217f391a4a0e8c384dc015b8d779420a7fd73a86fc715e5e871ad7772a93`
  - bench `6e945f06a9feab4936b3a96eb196101dc8afb65da1b435b801a8d06f5303cd01`

### 当前 build-win（包含本轮修复，尚未打包成新 release）
- ninfer.exe 13:11:16 `04d43ad5606a03f4e1775c54874dd3091287ca478954684a9338ddb30781c140`
- ninfer-serve.exe 13:04:36 `e1b4634f0cb09c922ab8844c8c2ef721f18eaed48734fb3371f979d999cc542a`
- ninfer-perplexity.exe 13:11:23 `1ec3d19c394090f788cefb56cb1397a9826910be75f860c78535c3abe187a20e`
- ninfer_bench.exe 12:53:23 `c575fa0a762e01b90cf9931f6569782e5b19815e6f713b957e6dedb4c91daefd`

## 1. 总体结论

### 已完成且成立
1. **KV VRAM→RAM：六件 262k 配置均进入 QSA host tier 并有 GPU 证据**
   - Q4-35B q4native/precision（task16既有）与 q4 e2（task17 默认开启）
   - Qwen4Exp IQ3 full / e2 v5 / native full（task19）
2. **运行时状态切换六件覆盖（task18，完成）**
   - 六种 variant 的 controller recipe、WDDM governor 自动启用、auto-safe
   - adaptive 六件代码/默认路径；Q4 e2、Qwen4Exp IQ3/e2v5/native 的 learning→profiled 均有 GPU 证据
   - `/control/hot_set` 六件 runtime API + console
   - q4 e2/Q4X 动态 hot-set（dynamic-resident）及 IQ3 static fallback；六件 24-id/PPL gates PASS
3. **PLE RowReader cache 改为 controller 自动 8-way true LRU（task24）**
   - 不再依赖 env；env 只 override/opt-out
   - 24-id/PPL 无 env 仍 golden；auto 300k-token hit 80.229%，bit-exact
4. **LMCache T1/T2：T1 6/6 PASS；T2 5/6 PASS**
   - 未通过项：Qwen4Exp e2v5 T2（内存 guard 限制，已留档）
5. **Strata 0.2.37 源码核实/移植计划、T1a/T1b/T1c/T1d、T5a、R7完成**
   - T5a 四臂真实 route-trace 全部取得；union 降幅 6.54–7.50×
   - T4/W8A8、T1a/R4、R1/R2、R6 已基于证据 NO-GO/暂不做

### 未完成 / 明确不做
- **Qwen4Exp e2v5 LMCache T2：UNVERIFIED**（四次尝试：两次 guard-kill、一次arena槽不足FATAL、一次arena8192 guard-kill）
- **R1 (prompt-warm carryover)、R2、R4 (CPU-miss)、R6 (auto-KV)、T4 W8A8：NO-GO/未采用**
- **R5 layer-major：未实现**；T5a证明字节降幅足够，但改变求和顺序、非 bit-exact，需新数值合同与批准
- **全套新构建尚未发新 release**；final3保持冻结

## 2. 覆盖与控制器任务（task 12–20）

| 任务 | 状态 | 结论/证据 |
|---|---|---|
| task-12 runtime `/control/hot_set` API | completed | `55a11b138`；GET pending/pending_action/applied/profiles/env_locked/env_lock_reason；POST adaptive/policy/action/profile；200/202/400/409；idle parked apply 后 pending 才解除。 |
| task-15 HTML console runtime controls | completed | `9a1e58266`；真实控件（adaptive、policy、relearn/reprofile、fallback、profile选/清）；live HTTP全过；env_locked 409禁用；task12 API验证。 |
| task-16 spill/state audit | completed | `692d16883` + corrections `fa95a72ad`；六件 host tier/自适应/内存状态缺口事实来源。 |
| task-17 KV VRAM→RAM host tier（Q4-35B） | completed | code `4a8965d4a`（删 per-expert QSA_STREAMED=0、per-expert提前应用 profile）；docs `41fedce70`、`3ea7d075b`、`aafa4a2ad`。e2 262k clean env：host_tiered=1 host_total1360MiB streamed_device791.9MiB free_after2107.2MiB；ready36.2s；1264→16 TTFT1.9s。streamed0 control仍 legacy paged；page-in `[qsa-host-batch] misses=6...`成立；24-id/PPL/golden、31k prompt18s通过。 |
| task-18 六件运行时状态切换 | completed | 最终 code `6812a9a86`，final docs `94a7b0813`（§261–279）。详见 §2.1。 |
| task-19 Qwen4Exp QSA host tier | completed | IQ3/e2v5/native 262k C1 全 PASS；详见 §2.2。 |
| task-13/20 LMCache T1/T2 六件覆盖 | completed（有已记录限制） | `2f3e9b317`（report `docs/maintainer/qwen4-lmcache-t1-t2-final3-2026-12-22.md` + §278）。T1 6/6；T2 5/6；e2v5 T2 unverified；no-env auto enable gap §5仍在。 |

### 2.1 task-18 最终证据
- 六变体：`q4native / precision / e2 / qwen4exp-iq3 / qwen4exp-e2 / qwen4exp-native`；recipe、WDDM governor、auto-safe、adaptive gate 六件。
- WDDM governor：六件 enabled；当前仅 precision 实际缩 pool（floor≈17807）；非 precision 用安全 floor=current pool、不破坏 seat geometry。
- 修复链（关键）：
  - `e115eae24`/`ec78b9752`/`b84ad10a1`：六 variant、universal governor、Q4X dynamic-resident、API六件、per-expert adaptive identity
  - `24c725aea`：non-precision safe pool floor，修 IQ3 262k shrink→pivot 失配（恢复 PASS）
  - `06ff9ab30` + `71072aead`：Q4X e2v5/native pageable dynamic scene、16GiB margin cap；禁止 pageable 全 payload preheat/pin
  - `b8b9ebbfc`/`9bd031d8c`：kMaxExperts 256→512、Q4X route count/states、route_samples early write；q4native hot_set 默认env误锁修复
  - `01a6bee8…` snapshot：IQ3 static seats不可用时 fall through dynamic-resident
- 六件 262k cap/static 结果：
  - **q4 e2**：host_tiered=1 host_total1360MiB；262k C1 clean env PASS；page-in统计成立。
  - **Qwen4Exp IQ3**：governor safe-floor 后 262k C1 PASS；ready27.2s/dt6.94s；min_free12416.9MiB。
  - **Qwen4Exp e2v5**：pageable dynamic `free48440 margin16384 cap32056 grant6055 payload56892`；262k C1 PASS；min_free34407.8MiB；ready72.8s/dt14.6s。
  - **Qwen4Exp native**：pageable dynamic `free48581 margin16384 cap32197 grant6072 payload54420`；262k C1 PASS；min_free40204.2MiB；ready30.3s/dt6.89s。
  - native static geometry：total 73728 / complement56544 / host slots30855 / pool17184 / combined48039 → exact static partition infeasible；generic feasibility gate skip preheat/seat plan/pivot，走 dynamic window。
- **adaptive/learning（最终验证）**：
  - q4 e2 4k C1：route_samples76160 → profiled `adaptive://dynamic-resident`，switches1/gen2/coverage1.0
  - Qwen4Exp e2v5 4k C1：`route_samples129600`、coverage0.96949、switches1/gen2、profiled
  - Qwen4Exp IQ3 4k C1 短序列：prime route42240 → same_prefix **profiled，route77760，switches1/gen2，coverage1.0**
  - Qwen4Exp native 4k C1：route166080、coverage0.997414、profiled
  - 备注：Q4X route_samples约2×计数；profiled 后 state reason仍显 collecting文案；learning后的性能cost未设门限判定（q4 e2 早期smoke 3.4–5.1s vs旧0.4–1s，未做性能A/B）。
- **六件 `/control/hot_set` API smoke PASS**：adaptive off/on、relearn、explicit profile(iq3/native)、reprofile(e2/e2v5)、fallback、policy off/auto、badprofile400；q4native maxctx8192 修复后 env_locked=false，Post全部200；显式 `NINFER_EXPERT_PROFILE_ADAPTIVE=0` 启动 → env_locked=true，POST全部409（回归通过）。
- **六件 24-id/PPL gates PASS**（最终 rebuild CLI）：
  - q4native 24-id golden；PPL 0.161607 / 1.175399
  - precision 24-id golden；PPL 0.163670 / 1.177825
  - e2 24-id golden；PPL 0.161579 / 1.175366
  - Qwen4Exp IQ3 PPL 4.247337 / 69.918953（新 baseline，无旧 golden）
  - Qwen4Exp e2v5 0.183985 / 1.201998
  - Qwen4Exp native 4.319931 / 75.183450
  - 24-id off=on identical（Qwen4Exp为新建 baseline）。
- task-18 board completed (rev5)，description记录已知限制。

### 2.2 task-19 Qwen4Exp KV host tier（262k C1 default）
- **IQ3 full**：min_free12416.9MiB，ready27.2s，dt6.94s，1293→16，error null；host_tiered=1；governor safe-floor；`min_free` guard PASS。
- **e2v5**：min_free34407.8MiB，ready72.8s，dt14.6s；`pageable dynamic window free48440 margin16384 cap32056 grant6055 payload56892`；static host-leg disabled complement56400 host_slots6002 total73728 pool17328。
- **native full**：min_free40204.2MiB，ready30.3s，dt6.89s；`free48581 margin16384 cap32197 grant6072 payload54420; lazy window, misses read artifact/SSD on demand`。
- 24-id off=on identical；PPL见§2.1。
- Residual：Qwen4Exp per-layer `NINFER_QSA_HOST_TIER_STATS`/`TIER_EVENTS` 的 page-in/demote 计数未收（只有Q4-35B e2有§270）；长prompt未跑；24-id为新建baseline。
- 重要更正：Qwen4Exp三件 **不是per_expert_objects**（只有Q4-35B e2是）；走generic family defaults（STATIC_PLACEMENT/HOST_FULL_PIN/QWEN4EXP_LEGACY_STATIC_SEATS）；`4a8965d4a`只影响Q4 e2，Qwen4Exp QSA streamed≥128k本来就默认。

### 2.3 task-13/20 LMCache
- **T1：6/6 PASS**（q4native/precision/e2 + IQ3/e2v5/native）
- **T2：5/6 PASS**
  - q4native/precision/e2、Qwen4Exp IQ3、Qwen4Exp native full
  - **Qwen4Exp e2v5 T2 UNVERIFIED**：
    - 93F6 guard-kill min11155.8
    - D93D guard-kill min10757.6（prefill54.7s）
    - 63E5 arena2048 warmup FATAL `host expert arena: every slot is in flight`（guard min34492.4 safe）
    - 63E5 arena8192 guard-kill min11586.4
  - 每次 passed T1/T2 都 fresh restore×2、cached一致：Qwen4 3583→3576；Flash 3571→3562；optout/off cached0。
- Provenance：93F6=Qwen4三件+IQ3+e2 T1；63E5=native全10phase（guard initial43595/min16060.4/307.2s）+e2最后尝试；D93D=e2 kill留档。
- Report §5明确：**LMCache 的 no-env/controller-auto enable 仍未接线**；本轮只完成验证覆盖，不是默认启用。无默认改动。

## 3. Strata 0.2.37 源码核实与移植任务（task 14, 21–28）

### task-14 / task-23 / task-28 — 源码核实、T1c/T1d、plan刷新
- task-14 已完成（`9152cd2c3`、`610d09e95`、`9aac4f2c8`、`134b0807f` 等），交付 `docs/maintainer/strata-0.2.37-porting-plan.md`、`.temp/strata_audit_qwen4.md`、`.temp/strata_audit_generic_flashnext.md`。
- task-23 已完成 `f913614df` + `5b17fdaca`：刷新适用面；T1d auto-KV ceiling算术。
  - host-only ceiling 是安全上限、不是更多VRAM：IQ3 residual 10.5–11.9GiB；当前 kv-host declared 25.6–26.3GiB且host split overcommit。
  - device free_after IQ3 58MiB、e2v5/native0MiB，均< WDDM low700；slot 32768→8192/4096仅回收612/714MiB；full-262k prompt未验。
  - verdict：R6 auto-KV 暂不做；仅条件实验。
- task-28 已完成 `5826b9f18`、`523fa5cc6`：清理 stale text；R4/R6关闭；R7 auto/no-env；下一波 T2/T4/T5a。
- 口径：Strata 0.2.37的2.24×/1.92×是 `.strata` Q4S+Linux+KV int8+DFlash2整栈，不是我们的 `.ninfer`/GGUF，不能外推；FlashNext只shared-core non-regression。

### task-21 / T1a — CPU-leg A/B → **NO-GO**
- IQ3 4K C1：off16.35tok/s → policy15.97（−2.3%）→ both15.93（−2.6%），无win。
- reduced-memory SPLIT_TIMING诊断：policy_t cpu share routes2/53613 (0.0%)；both_t cpu leg1/4145（half1/copy4144），last m=2, **m*=0.1**；decode off18.18 vs both16.38/policy16.43（噪声）。
- 旧负A/B（6.38→5.75→2.48）：旧global-min span57.8µs+EWMA1401µs→m*≈12把8–10miss层判half；现size-scoped span4.7–5.1ms/expert→m*=0.1→几乎全copy。
- C8诊断缺失：Block2 off臂guard-kill min11922.2<12000，未重试；C1证据已足够NO-GO。
- Commit `c2c3dabbb`（plan/final docs引用 `.temp/strata_t1/T1A_REPORT.md`）；task-21 completed。
- 结论：R4关闭，无需controller-auto实现。

### task-22 / T1b — layer-major离线模拟
- precision是唯一有逐chunk `[moehist]` 的变体：
  - 32K（8 lanes合计）：sum417,199 → union63,806 = **6.539×**
  - 95K lane1：153,028→23,205 =6.595×；lane2 155,507→23,473=6.625×
  - 字节（per lane）：32K125.9GiB→19.26GiB；95K369.5GiB→56.0GiB（整段union20.6GiB=17.96×，但实际形态是superchunk）
  - 逐层ratio 5.29–7.35
- Strata auto thresholds：
  - precision nonresident18.06% ✗（<55%），spilled4578MiB✓ → **不auto，仅显式**
  - FlashNext v6 nonresident60.59%✓/spilled39,439MiB✓；v5_e2 76.50%✓/36,799MiB✓ → 满足auto
- 当时FlashNext无真实route trace，只能profile估≈8×（未实测）；该缺口由task-27补齐。
- R5的“<2×停”不触发；但**非bitwise**，需PPL/first-token KL新数值合同+lead批准；未实现。

### task-27 / T5a — FlashNext真实route trace（四臂全部PASS）
bench：`ninfer_bench.exe` fresh `C575FA0A…`；`NINFER_MOE_ROUTE_STATS=1 + NINFER_MOE_ROUTE_HIST=1`；`--warmup 0 -p P --prefill-chunk4096 --no-cuda-graph`；guard12/16。

| variant | prompt | sum_distinct | union | superchunk union | ratio | nonresident | spilled | guard min_free / wall |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| v6 IQ3 | 32K | 153,383 | 21,632 | 21,632 | **7.091×** | 60.59% | 39,439MiB | 13086.1MiB / 37.6s |
| v5_e2 | 32K | 182,787 | 24,384 | 24,384 | **7.496×** | 77.34% | 6,798MiB | 35,842.9MiB /109.7s |
| v6 IQ3 | 95K | 432,078 | 21,884 | 60,303 | **7.165×** | 61.70% | 40,161MiB | 13,720.8MiB /65.2s |
| v5_e2 | 95K | 523,754 | 24,442 | 71,966 | **7.278×** | 77.34% | 6,829MiB | 36,161.4MiB /305.3s |

- 四臂 `[moehist]` 384/384/1104/1104，tok Counter只4096；L=48；bad_lines0；layer序列/映射断言全过。
- 95K 必须用superchunk ratio（7.165/7.278×），不能把whole union19.744/21.428×当实际形态。
- 结论：R5字节降幅6.54–7.50×≥2×；FlashNext auto阈值满足，precision auto不满足。**未实现、不改默认、非bitwise需新合同。**
- 最终 `T5A_RESULTS.md`、`T1B_REPORT.md` 在 `.temp/strata_t1/`；task-27 completed。

### task-24 / R7 — PLE RowReader auto8-way LRU（done）
- 初版 `6a88b6233` env-gated；`f3ee696e5` 自动/no-env默认：预算≥1152B→8-way true LRU；`[640,1152)`→4-way fallback；`NINFER_PLE_ROW_LRU` 仅override (0=optout,1=force)。`/control/state recipe.ple_row_cache` 有 mode/selection/ways/sets/rows_capacity/cache_bytes/constructed/reason。
- 64MiB：8-way 466,032 rows vs4-way419,428（+11.1%），CacheSet8=1152B。
- no-env gates（自动路径）：24-id golden、PPL1441 0.161607/1.175399；state `mode=lru8, selection=auto, constructed=true`；300k char hit80.229%（显式LRU80.232，旧RR79.913）；ids760 1156。
- 文档 `4aa1b8a54`; **SLRU 50/50 verdict**：仅expert_stream≥6 lanes使用；PLE上行是均匀hash、无scan污染、4-of-8 cap反降有效associativity；Strata上游也是8-way true LRU；**不做PLE SLRU**。
- 注意：task-24说明里“LRU8默认HIT延迟”以无env自动gate为准；历史env-gated测试数字仍在文档中。

### task-25 / Strata T2（R1+R2）→ **NO-GO**
- R1-1a threshold-scoped prior（`7a337d055`）；R1-1b independent prompt-prior gate（`1b11f4515`/`396bb7368`）；warmup-scope fix `eed76471e`；pageable gate fix `cd1d772fb`；cache preserve `b50f2ced0`；docs `d10d4dfb8`/`e9237884c`/`acbc13eb7`。
- **warmup修复后被真实prompt验证**：auto prior applied after req#1 done；prefill1,288,640 samples/cov0.9994；prompt_tokens4034（真实），req1 TTFT1.004s vs off0.949（回归修复）; state profiled adaptive://prompt-warm/gen2/sw1.
- **cache-preserve复测**：req2 cache4027做hit恢复；但 req2仍等待idle transition：auto TTFT0.854s/wall1.459s（prepare≈0.76s）vs off0.093/0.669 → 2-turn净负；req3 grow auto61.8vs52.2（+18.4% dec/wall−7.7%），不足以抵消。 
- R1-1b no-go；`NINFER_PROMPT_WARM`保持默认OFF（只有=1实验/A-B）；R1-2 park；R2-1不单独推进（同一idle transition未解）；R2-2 deferred。task25 completed rev5，docs `acbc13eb7` §286。
- Gates (b50 CLI) q4native/precision/e2全部PASS。

### task-26 / T4 W8A8 dense prefill → **NO-GO**
- dense Q8/Q5 = **58.6% GEMM FLOPs**（2.852GFLOP/token；权重1.433GB）但只占**chunk时间~12–13%**（≈41ms/325–345ms）；whole-prompt q4native 7.6%（4K）/14.1%（32K），precision1.1%/4.7%。
- 2×int8理论上限≈−4%~−7%，现实≈−3~−4%；precision几乎无意义。
- 24GB headroom：q4native free_after1.39–1.43GiB，precision0；1.3GiB cache放不下；`src/ops/w4a8` 是27B-only硬几何，35B需新g32-scaled int8 MMA。
- 有损：24-id/4k64可能变；需新数值合同+lead批准。
- 未跑nsys/kernel/GPU；report `docs/maintainer/t4-w8a8-dense-prefill-feasibility.md`，`d2e456fac`+`cd6b86285`；task26 completed NO-GO。

## 4. 历史任务（task 1–11）
- 全部completed，属之前的 C8/MoE/KV/loop 优化波次；本次未重启。
- task-11 route hot-set 的2026-12-21审计已记录：新profile 4k wall7.2→4.8s/round约11.7ms但262k prefill 819→410tok/s、route sync216–312ms/layer；**profile未采用，默认不变**；host-router device scratch未实现。task已completed（rejected/unresolved记录）。

## 5. 当前卡点与限制

1. **Qwen4Exp e2v5 LMCache T2 UNVERIFIED**
   - 原因：内存guard（12GiB floor）与启动/prefill峰值；不冒险降floor。
   - 已试4次（见§2.3）；无解则保持未验证，不虚报。
2. **LMCache no-env controller-auto 未接线**
   - task13 §5明确；当前验证覆盖不等于默认启用；需 controller-wire 接入自动检测/策略。
3. **R1 prompt-warm未采纳**
   - cache-preserve实现有效但 req2 idle transition阻塞约0.76s；2-turn净负；default OFF。
   - 如未来做异步transition，需重新A/B；当前no-go。
4. **Q4X learning 性能未定/可能负收益**
   - Q4X learning全PASS，但q4 e2早期adapter后部分wall3.4–5.1s vs旧0.4–1s；task18记录未做性能门限。route_samples≈2×；profiled后reason仍collecting。
5. **262k证据不对称**
   - Q4native/precision有约full 262k-token prompt；q4 e2在task17后只测31,113-token prompt与1,264-token prompt（此前有full262k legacy结果）；Qwen4Exp三件只测1,293-token prompt + max_context262144；e2v5/native task19也只测1,293-token prompt；**full-262k prompt未验证**；QSA full visible blocks65,536 vs C1 n_slots32768 (<65536)有resolver overflow风险。
6. **WDDM DXGI cap 未实测**；T1d HOST_PIN_OK为OS-only；DEVICE_HEADROOM_FAIL。
7. **R5 layer-major 未实现**
   - T5a union降幅够；但改变summation order、非bitwise；必须新PPL/first-token KL合同 + lead批准；尚未写代码。
8. **新构建尚未发布**：final3 release不含以上新fix/features；没有final4包。
9. **精度/风险**: T4 W8A8有损no-go；R4/R6 no-go；R1 no-go。PLE auto LRU是bit-exact且有正命中率但tiny（+0.15–0.32pp under pressure）。
10. **环境因素**：两次重启原因与host内存/大规模预填有关；当前制度=单一GPU token + guard12/16 + single builder；不使用xing core。

## 6. 待决策（lead / 用户）

1. **是否批准 R5 layer-major 下一步实现**
   - T5a四臂6.54–7.50×字节降；FlashNext满足auto阈值；precision不auto。
   - 代价：非bitwise，需新数值合同（PPL/first-token KL容差）、大范围prefill/program改动、新gates；风险高。
   - 选项：批准合同并立项 T5b 原型（FlashNext 32K优先） / 推迟 / 冻结。
2. **下一优先级**
   - 继续 R5；还是做R8 QSA selector nsys/R9 VHEAD q5/R10 HC BF16证据型研究；或冻结。
3. **Q4X learning 性能**
   - 是否专门做 performance A/B/优化（当前学习功能有，速度cost未判定；route_samples≈2×）。
4. **LMCache e2v5 T2**
   - 是否继续投入（更安全内存方案/更多guard窗口），或永久记录unverified；以及LMCache auto/no-env接线是否安排。
5. **新 release**
   - 是否基于当前HEAD进入 final4 QA/打包，还是继续改代码后再说。final3仍冻结。
6. **R2**（zero-stall）是否彻底关闭，或作为后置研究待R1异步seam可行时重开。

## 7. 当前资源与工作区
- 无 ninfer/ninfer-serve/ninfer-bench 进程；无GPU任务；所有子agent inactive；task board无in_progress。
- 当前分支 HEAD `acbc13eb7`（本报告新增docs除外），worktree clean。
- 无未提交runtime修改；无bench_mutex队列。

## 附：关键文档/报告索引
- `docs/maintainer/runtime-spill-state-capability-2026-12-22.md` — task16审计与更正
- `docs/maintainer/qwen4-lmcache-t1-t2-final3-2026-12-22.md` — task13/20 LMCache覆盖率
- `docs/maintainer/qwen4-qsa-sparse-gqa-occupancy-redesign.md` — §260–286 逐任务记录
- `docs/maintainer/strata-0.2.37-porting-plan.md` — Strata核实/计划/最终政策
- `docs/maintainer/t4-w8a8-dense-prefill-feasibility.md` — T4 NO-GO
- `.temp/strata_t1/T1A_REPORT.md`, `T1B_REPORT.md`, `T5A_RESULTS.md` — Strata T1a/T1b/T5a
- `.temp/strata_t2/R11B*_REPORT.md`, `.temp/strata_t2/PLAN.md` — R1/R2记录
- `.temp/kvqsa/task19_results.md` — Qwen4Exp host tier closure
- `.temp/qsa_stream/bench_guard.py` — memory watchdog
