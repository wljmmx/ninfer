# 2026-12-24 最终审计报告：MTP / DFlash2 / Strata DSV41 与性能收尾

> **任务112更新（20:30）：** `NINFER_DFLASH2_PACK_GRAPH` 已接入 engine 正常 DFlash2 默认（所有
> controller 模式，显式 `=0` 仅调试 override），`NINFER_UPLOAD_ARENA_LEASE` 已设为所有模式默认；
> 详见 [task112-env-audit.md](task112-env-audit.md) 与 inventory。本文下方关于 pack-block graph
> “default OFF / env-gated only”、arena lease 仅 tuned/仅 precision 的叙述是任务112之前的历史记录，
> 由该更新和 final7 release notes 覆盖。MTP mode2 仍 tuned-only；MTP graph 仍 experimental；
> QSA 保持 off。

## 0. 审计结论（先看这段）

**本轮高收益、低风险工作已经完成，不建议在当前证据下继续投入默认路径的 MTP/DFlash2 内核大改。**

已经落地并验证的主要收益：

1. **MTP graph 跨请求漂移**：根因是 host arena source 在 upload 期间可被 host fill 覆盖；`arena_image_copy` snapshot + token lease + direct DMA 修复，并恢复性能。
2. **MTP eager startup-warmup `cudaErrorLaunchFailure`**：根因是 `pivot_partition` 的 host-leg early return 跳过 decode settle，`pivot_install` 的 `place_window` 驱逐刚安装的 bank，device offsets 归零，layer0 FFN 读到 slot0，产生 wrong logits/NaN。根因修复已提交并验证。
3. **MTP mode2 private resident draft experts**：原始 GGML_Q8_0 resident路径 exact；已进入 tuned q4native MTP recipe。
4. **MTP graph 默认化（仅 tuned q4native `--spec mtp`）**：同 build 下 C1/C2/C4 显著更快，exact，24-id/PPL、free/WDDM通过。
5. **DFlash2 两项 exact 优化**：pack block CUDA graph（draft-only）和 Q5 head tile24 narrow default。
6. **Strata DSV41**：官方 v0.2.40 standalone engine 已 vendored、native Windows CUDA 构建成功，IQ1_S/IQ2_XXS、DSpark、Vision、host tests、process harness 和 long-context 做了第一轮验证。

**不建议继续投入：**

- QSA own-KV **默认开启**：oracle全通过，但 C1 +22%、C4 eager +3.7%、C4 graph仅parity，acceptance仅marginal改善；保持 env-gated OFF。
- DFlash2 大改写：bit-plane、65-chunk split、grouped-first verify、block GEMM/conv env、fixed-width Q4 GEMM 均已否证或无收益；剩余全流程上限低。
- 没有新的默认 MTP width-specialized/per-step events 项目：当前 tuned `draft_conf=0` 时 width 固定，且 graph 已有更高收益。

**仍需投入（仅当目标升级为“生产可用DSV41服务”）：**

- DSV41 production HTTP/OpenAI/Anthropic bridge、tokenizer/chat/tools、in-process `ninfer-serve` 集成；
- quality/parity（PPL/logits/KLD/accuracy）评估；
- 32K/1M 长上下文、DSpark+Vision 联合、DSpark+IQ2_XXS、CPU vision、HIP/Metal/SYCL；
- 如要把 DSV41 性能做成产品指标，再补更系统的同口径 benchmark。

**代码/任务状态**：分支 `qsa-host-tier-batch-pager`，worktree clean；任务板无 in-progress；final5/R release 未改，无新 release。

---

## 1. 本轮关键根因与修复

### 1.1 MTP graph C4/C2 跨请求漂移（task70）

**症状**：同进程第二个/并发第二个请求（时间顺序）漂移；C1单请求graph exact，C4并发最终约1/4漂移；多轮 probe 曾出现 lane/state slot、StateImage、scratch 等假线索。

**最终根因**：

- `HostExpertResidency::arena_image()` 返回的是 arena 内 raw pointer；
- 它只拿 `mutex_`，校验 range/slot/arena/stride，**不校验该 slot 当前 owner/key/generation**；
- host fill phase2 写 arena bytes 时用 `backfill_window_mutex_`，不持有 `mutex_`；
- `upload_one` 后续 hash/copy 期间 arena slot 可能被另一个 fill 覆盖；
- `uploads_settled()` 曾 wholesale 清 `in_flight_`，settle 条件漏掉 async-gate/picked-but-unsubmitted turn；
- 直接证据：
  - 同一 `(bank2, expert233)` 45 次 upload，只有 2 次 arena source 匹配 e233 artifact；
  - crash 前坏 seat 中 `e233 down slot460` 是 `e231` 的 image，owner=233、ready=1；
  - 另一次 `e244 gate slot7203` owner=244、bytes非244；
  - 全量强制重上传能令 C4 4/4 exact，但 wall 247s，不能上线。

**修复链**：

- `3536e52fd`：新增 `arena_image_copy`，双锁校验后复制到 caller private buffer；`upload_one` 改为从不可变 snapshot 上传。
- `ae4dc18c2`：引入 token-owned `ArenaLease`、per-slot refcount、ring sync/async per-token release；修复 async ring `ring_pending_bits` 漏记；probes改non-leasing；claim路径lease-aware；移除 wholesale settle。
- `a01a9b11d`：`NINFER_UPLOAD_ARENA_LEASE=1` 对 pinned/DMA-ready uploads 使用 validated lease direct DMA，消除 73–74 GiB snapshot copy。
- `c2114f814`：lease 路径进入 tuned q4native console recipe 与 Qwen4-35B precision family defaults；explicit `NINFER_UPLOAD_ARENA_LEASE=0` opt-out。
- `fbf250d2c`：撤除 MTP graph containment gate（graph仍 explicit env-only；default eager）。
- `56ece5c6a`：pivot root fix（见 1.2）。

**验证要点**：

- C4 graph 多轮 exact：4 goldens `f3b6713c…`/`efd884a1…`/`847685d7…`/`45837cb9…`；C1/C2/seq2 exact；24-id/PPL q4native+precision通过。
- 无 escape 正式构建 task91：C4 5/5 runs、20/20 responses exact；C2 3/3 runs、6/6 exact。
- `NINFER_UPLOAD_ARENA_LEASE=1` A/B（same binary, C4 q4native MTP graph）：
  - snapshot 30.74s均值；
  - lease direct DMA **27.55s均值（−3.19s，−10.4%）**；
  - 后续 tuned q4native default：C4 **27.08s均值**（早于 mode2+graph默认化前）。
- 24-id/PPL：
  - q4native `0.161607 / 1.175399`
  - precision `0.163670 / 1.177825`
- snapshot regression test、host arena lease test、synthetic ring lease test (42 leases/42 released, sync+async) 均PASS。

### 1.2 MTP eager startup-warmup `cudaErrorLaunchFailure`（task71/96/97）

**症状**：clean P2ac基线 4/82=4.9% crash；全部发生在startup warmup（无request），最后一行 `[pivot] uploads=6213` 后 `device.cu:202 CUDA_CHECK(cudaStreamSynchronize)`；nvlddmkm Event153×3；logits all NaN。

**定位链**：

1. 40个 T=1 host-leg layers 都 `query=0`；报错来自 `sampling_group_finalize_sample_kernel` 对非finite support 处理；
2. crash前lm_head logits all NaN；pass run finite；
3. `NINFER_NAN_PROBE`第一处传播NaN = **layer0 post-ffn-product / hc_.output**；
4. 默认window wiped state：mapped0=0、post-ensure及实际 `routed_swiglu` 入口 `view.offsets[e]=0`；
5. 根因：`ensure_split` 的 host-leg branch 在 `decode_pinned/settle_home_windows` 正常decode arm之前early return；`pivot_install` 以 `decode_pinned=false`、layer_window开启调用 `set_resident_experts` → 每bank `place_window` 驱逐刚安装的sets → `mapped0=0` → offsets全0 → T=1 FFN读slot0的bytes → finite wrong logits 或 all-NaN → sampling trap；
6. 请求最终hash仍可能exact，因为MTP verify columns=2走split path，`host_leg_decode(columns>1)`为false，不经过被wipe的 host-leg T=1路径；warmup T=1 FFN仍错误。

**最终修复**：

- `56ece5c6a`：`ExpertStream::pivot_partition` 在 drain/sync后、`pivot_install` loop前：
  - `cache_->set_decode_residency(true);`
  - `cache_->settle_home_windows();`
- 覆盖 ensure_split / pivot_experts_for_decode / startup / repivot 所有 caller。
- `pivot_state()==2` fast path与install/publish后加入 invariant gates：
  - `static_set_`专家都有slot
  - 无 publication `Absent`
  - 违反则 `host_leg_refused_` → dynamic fallback。
- 验证：
  - blocking+probe+nan stress **40/40 OK**；
  - default-window C1 hash `f3b6713c263e4b9e`，158/290；
  - C4 [f3b6713c, efd884a1, 847685d7, 45837cb9] exact；
  - 24-id/PPL `0.161607/1.175399`；
  - `[l0t1-entry] offsets non-zero`；mapped0=191；logits −14.625..25.125与WINDOW=0一致。
- 注意：该修复后仍建议持续观察，但当前修复build已验证通过；旧0/180结论曾因 recurrence撤回，最终以新的根因修复为准，不建议把历史0/180当做独立证据。

### 1.3 MTP port / mode2 / graph默认化

- `NINFER_MTP_RESIDENT_EXPERTS=2`：raw resident GGML_Q8_0，3 banks 816MiB，不转码、不promote。
- 结果：C1/C4 exact；24-id/PPL通过；mode1（q8_g32 transcode）被否证（C4 hash漂移），已拒绝。
- geometry无需单独pin：no-spec text-only本来使用相同40-bank/slot786432/pool14800/gpu19680 geometry；123-bank/21640-seat只在MTP占shared pool时存在。
- task98：mode2进入 tuned q4native near recipe；untuned default仍OFF。
- task100 P0 same-build（HEAD e0bfd2dd5，tuned mode2+lease）：
  - eager→graph：C1 6.69→4.17s，C2 14.13→8.74s，C4 19.56→15.34s；
  - exact/gates/free/gov0；
- task102：将9个MTP graph env加入 `_Q4NATIVE_MTP_GRAPH_ENV`，仅 `--spec mtp` + tuned q4native使用；全局tuned tuple不变；untuned default仍 `{}`；explicit env=0 优先；**mode2+graph为tuned q4native MTP默认**。
- 当前任务板：无 in-progress。

### 1.4 仍剩余 / 未 default 的 MTP 项

- **QSA own-KV draft attention**：已实现/验证（见 §3），因性能/acceptance无收益，**default OFF**；不再作为默认优化投入。
- width-specialized graph families / per-step events：只有在 draft confidence policy 真导致宽度变化才有价值；当前 tuned `draft_conf=0` 宽度固定（k3等），无此前提；不投入。
- 之前 `draft_conf/min_p` 仅有开关/A-B，默认0、无稳定收益，不是完整 upstream per-token min_p/cumulative early-stop。
- eager flake修复后端到端 MTP default仍是eager（graph为env-only/tuned explicit）。

---

## 2. DFlash2 / DFlash 剩余移植审计

### 2.1 已落地 exact 优化

1. **Pack block CUDA graph** `NINFER_DFLASH2_PACK_GRAPH=1`（default OFF；commit `5cae09884`）
   - k12 C1 eager window-off:
     - hash/acceptance同 control (`aeaae1a5e66a10e6`,168/1002)
     - mean decode 89.1→91.9 tok/s (+3.1%)
     - mean wall 4.263→4.150s (−2.6%)
     - mean draft phase 1.896→1.601ms/round (−15.6%)
   - k6 rows8 path captured, hash `f039c95befba5a50`, 157/584。
2. **Q5 draft head tile24 narrow default**（commit `830de7cc3`, 基于 `0b68694b8`）
   - 规则：`Q5Full columns 9..24 → tile24`；columns ≤8 → tile8；旧tile16分支移除。
   - 大范围1..24被否证：k3 graph 88.7→80.0 tok/s、4.322→4.875s（exact，但回归），所以k3保留tile8。
   - k12 eager最终：head median 0.586→0.470ms (−19.5%)；draft 1.502→1.381ms (−7.8%)；wall 4.291→4.197s；decode 89.5→91.7tok/s；hash/accepted exact。
   - C4所有hash/acceptance对照control一致；k3/k6保留tile8；widths9–15 exact；width16几何不可达（`kDFlashDecodeMaximumDrafts=15`，`real_columns=min(mask_columns, block_rows-1)=15`）。
   - 24-id/PPL `0.161607/1.175399` PASS。

### 2.2 已否证/关闭的候选

- **task73 grouped-first verify**：k12 C1 hash漂移 `aeaae1a5…`→`dcfa0fd3…`；accepted 168/1002→163/1076；verify per round 31.68→34.15ms（+7.8%）；decode 86.7→76.3tok/s；source已revert。
- **65-chunk split DFlash attention + fast merge**：hash漂移 `aeaae1a5…`→`7a2770e5…`；acceptance 168/1002→164/1071；block 0.645→0.635ms（−1.6%）；decode 89.3→87.8；reverted。
- **q5_g64 bit-plane top16 head**：真实CPU replay top16候选 mean 74,796行/ token（max132,375），union 162,217行（65.3%词表）；stage1 286MB + stage2 union 218MB ≈504MB >当前333.7MB single-pass，且额外resident 286MB； NO-GO，不再投入。
- **block GEMM/conv env tuning**：无exact win；`gemm_tc` attribution纠正为prompt-context而非steady block（`gemm_tc` 69.6%是prompt-context，steady block只有 `gemm4_rows`约0.18ms/round）。
- **C1 fixed-width/template-specialized Q4 GEMM**：主循环已无条件8列全unroll，WARPS/R/UNR编译期常量，ncols只epilogue；收益≈0，关闭。
- 大范围 C2–C5 rewrite（new Q4 GEMM design/fusion/KV fuse/further head） ceilings:
  - whole draft ~4.1% per round；block ~1.9%；steady block Q4 GEMM ~0.18ms ≈0.53%；head ~0.47ms ≈1.4%；context ~0.14ms ≈0.42%。
  - 明确 park，未经批准不投入。

### 2.3 DFlash2 建议

- 现在 **DFlash2默认优化已经拿到实际收益**（pack block graph+Q5 tile24 narrow），不再投入低ROI重写。
- 除非改变目标（例如要求“Strata DFlash2全量bit-plane/dense kernel parity”），否则不建议继续。
- 已实现的pack-block graph仍默认OFF（需 env）；是否要像MTP那样加入tuned preset是一个可选项（若做，需要把 pack graph加到tuned DFlash2 recipe并做 C1/C4、k3/k6/k12 gates）。当前没有 default。

---

## 3. Strata DSV41 完整移植/验证审计

### 3.1 Vendor / build

- 官方 Strata v0.2.40 source @ `715c2c3b1`（engine 0.1.91；DSV41 target 0.1.90 build id）
- `engines/strata-dsv41/`: 696 files / 8,458,536 B；691 upstream files与Git blobs byte-identical；licenses/notices/UPSTREAM.md/COMMIT/sha256；commit `d4ae9fd0c`
- Root CMake option `NINFER_BUILD_STRATA_DSV41` default OFF；isolated nested C++20 build
- Native Windows build:
  - VS BuildTools 18.13.1 / MSVC19.52.37032 / CMake4.4.4 / Ninja1.13.2 / CUDA13.5.37
  - configure 8.1s；build 41/41 actions
  - exe `build-strata-dsv41/strata-dsv41.exe` 29,425,152 B SHA256 `5CE38777…BA22`
  - `strata-dsv41 0.1.90 build 715c2c3b1`
- 无 WSL fallback，无上游 source patch。

### 3.2 功能验证

- **Upstream tests**: `STRATA_BUILD_TESTS=ON` build，CTest 3/3 PASS；未注册 `ds4_engram_overlapped_test` 单独PASS。
- **IQ1_S first token**: official direct GGUF 6 files; load13.0s; prompt1token367ms; decode16 tokens 2044ms **7.34 tok/s**；raw continuation `Hello`；DSpark/vision off；SSD-streamed:
  - 5.86GB dense；15.50GB experts in VRAM (2,395/15,360)；247MiB VRAM free；12,965 experts CPU lane；33.2GB RAM store；76% CPU-lane hit；253.2MB/token；Engram 12.8 rows/token。
- **IQ2_XXS**: complete official set loaded；20 tokens in3.678s **5.17 tok/s**；EOS；输出“Paris. Wait, that's wrong...The capital of France is Paris.<EOS>”。
- **DSpark on IQ1_S**: load48,526 tensors；50/50 drafts accepted over13 rounds；64-token decode **19.51 tok/s** vs non-DSpark warm13.64 tok/s（single sequential, not ABBA）；DSpark experts CPU/RAM7.23GB。
- **Vision**: mmproj tower CUDA0;32 blocks;319MiB;84×84 image→8 tokens144ms; natural raw question red upper half→`red`（随后重复）。limited grounding smoke，非VQA结果。
- **Tokenizer/process bridge**: temporary official tokenizer + `--serve` harness C1/C4 PASS；C1 48 tokens **13.81 tok/s**；C4 145 tokens/11.049s **13.12 tok/s aggregate**；CLI/C1/C4 common 48-token prefix identical。
- **Long context**:
  - 900 tokens prefill **66.71 tok/s**；subsequent decode **4.65 tok/s**
  - 4,100 tokens prefill **105.20 tok/s**；decode **4.20 tok/s**
  - repeated text，不representative Engram/cache。
- **Root-CMake wrapper**: throwaway configure；target strata-dsv41 built 41/41；version correct。

### 3.3 DSV41 明确 gaps（不能声称production parity）

- 无 production HTTP/OpenAI/Anthropic bridge；无 chat template/tools；未进 `ninfer-serve`
- 无 quality/parity（PPL/logits/KLD/accuracy）
- 无32K/1M context test；最长仅4,100 tokens
- 未测试 DSpark+vision 联合、DSpark on IQ2_XXS、CPU vision、DS4_DSPARK_VRAM=1、HIP/Metal/SYCL
- long-context性能会因expert cache thrash从~13.6 tok/s warm baseline降至4–5 tok/s
- 无production部署验证；process harness是临时的

### 3.4 DSV41 投资建议

- 功能可用性和多组件 smoke已经扎实；若目标是“能端到端服务/生产可用”，仍需投入 production bridge + quality/parity + long-context validation（中等/较大，但方向明确）。
- 若目标只是“官方源码可构建、可first-token、多量化/组件可跑”，当前已有足够证据，无需继续。
- 不建议为了“追赶所有上游feature”投入Q1_0 fork改造；Strata自身已支持IQ1_S/Q1_0，当前路线正确。

---

## 4. QSA own-KV 的投入决策

- 实现路径已完成（task100）：
  - q4lite selection reference
  - per-lane state / snapshot / rollback
  - planner/state/views/metadata/projection
  - QSA prepare norm convention Option A
  - VerifyAccept host egress copy
  - QSA attention helper wired and canary
  - sparse_gqa bug修复 `a2ca58100`（compiled N vs a.key_rows）
- Oracle验证：
  - `ninfer_qsa_sparse_gqa_test` **all 10 formats PASS**：bf16/rk4v4/fp8/int8/nvfp4/k8v4/rk8v4/rk4v4-e8/rk2v4-e8/rk4v2-e8
  - indexer top512 oracle PASS（histories 2047–2053、262144）
  - small 354-token FullPrefix dense vs QSA identical hash `6933310570e8ed4f`
  - long-context selection block_counts == min(512,(pos+1)/4)，T4096/T486/T4027 mismatches0
- 性能/质量（post-fix同fixture）：
  - C1 dense 4.21 vs QSA5.14（**+22%**）
  - C4 eager dense25.76 vs QSA26.71（+3.7%）
  - C4 graph both17.70（parity）
  - acceptance C1 46.4% vs47.2%；C4 dense631/1159=54.4% vs QSA635/1147=55.4%（marginal）
  - free_after约低60–130MiB（C4）；governor0
- 结论：**QSA default OFF**。质量增益不足，C1/eager更慢；不继续作为默认优化投入。保留env-gated能力供未来质量目标/上游新证据使用。
- 唯一 important caveat：不是完整 upstream end-to-end logits dump；oracle覆盖为format kernel + selection trace，不是上游端到端quality parity。

---

## 5. 剩余风险 / 未完成项 / 建议优先级

### P0（建议现在停止）
- MTP graph/mode2：已验证并纳入tuned recipe；无新默认投资。
- DFlash2：pack block graph+Q5 tile24 narrow已完成；大改写无ROI；无新默认投资。
- QSA：default OFF；不再优化default。
- QSA/DFlash2 backlog archived in docs; task board no in-progress.

### P1（只有产品目标才需要）
1. **Strata DSV41 productionization**：HTTP/OpenAI/Anthropic bridge、tokenizer/chat/tools、`ninfer-serve` integration（large）
2. **DSV41 quality/parity评估**：PPL/logits/KLD/accuracy；32K/1M；DSpark+vision联合、IQ2_XXS+DSpark等（medium/large）
3. **可选性能**：若要更系统的DSV41 API benchmark；当前long context因SSD expert cache thrash掉速显著（functional已证但有性能风险）

### P2（仅在需求变化时重开）
- MTP width-specialized graph families/per-step events：前提是 draft_conf policy really varies extent；当前k=3固定无收益。
- DFlash2 new GEMM rewrite：当前 ceiling <1–2% end-to-end，建议不投入。
- 任何 bit-plane/65-chunk/grouped-first verify：已有no-go，不重开。

---

## 6. 验证入口 / 关键文档（repo）

- MTP graph根因/修复/性能:
  - `docs/maintainer/task57-device-verify-p2.md` (P2bt/P2bu/P2bv etc)
  - `docs/maintainer/task100-mtp-port-backlog.md`
  - `docs/maintainer/task100-qsa-own-kv-reference.md`
- MTP eager flake:
  - `docs/maintainer/task71-mtp-eager-warmup-crash.md`
  - commit `56ece5c6a`, docs `933eb87b7`
- DFlash2:
  - `docs/maintainer/task101-dflash-backlog.md`
  - `docs/maintainer/task101-dflash-head-bitplane-design.md`
  - `docs/maintainer/task101-next-gemm-scope.md`
- Strata DSV41:
  - `docs/maintainer/dsv41-strata-reassessment-and-integration-plan.md`
  - `docs/maintainer/dsv41-complete-validation.md`
- Task board: no in-progress；审计前最终代码HEAD `73edabf26`；本报告随后单独提交（`docs: final audit report ...`）
- final5 / R release未动。

---

## 7. 最终判定

| 领域 | 状态 | 继续投入？ |
|---|---|---|
| MTP graph稳定性/arena根因 | FIXED + validated | 停止（已收口） |
| MTP eager warmup NaN | FIXED + validated | 停止（监测复发） |
| MTP mode2 private draft experts | exact + tuned recipe | 停止（已收口） |
| MTP graph性能默认化 | tuned q4native MTP default | 停止（已收口） |
| MTP wide-specialized/per-step | deferred | 只在 width 可变时 |
| DFlash2 pack block graph | exact + env-gated | 可选加入tuned preset，otherwise stop |
| Q5 tile24 narrow | exact default (9..24) | 已收口 |
| DFlash2 bit-plane/split/grouped/GEMM rewrite | rejected/parked | 不再投入 |
| QSA own-KV | implemented + oracle all formats PASS | 默认OFF，不投入default |
| Strata DSV41 core | build + components smoke PASS | 功能已证 |
| DSV41 production/quality/long-context | gaps | 只有产品化目标才继续 |
| DSV41 Qwen4 benchmark (task80) | completed | 已收口 |
| task101 DFlash2 | completed/parked | 低ROI停止 |

**一句话：当前证据支持“收口”：MTP/DFlash2默认性能优化已拿到高ROI收益；QSA与DFlash2大改写不建议继续投入；Strata DSV41只剩产品化/质量/长上下文的后续投资，而不是引擎移植缺口。**
