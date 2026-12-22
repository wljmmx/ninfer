# Qwen4 / Qwen4Exp — FINAL report (2026-12-22, final4)

> **Historical final4 report — superseded by final5 (2026-12-23).** See
> `final-report-2026-12-23.md` and the final5 section of `qwen4-a3b-release-notes.md`
> (code HEAD `9fc7ef42f`, packaging docs HEAD `78a5c33d0`, release
> `R:\infer-a3b-release-20261223-final5`). The final4 release directory was removed after
> final5 passed; this file is kept for carried-forward features/no-go history only.

- Repo: `H:/TeleAgentWorks/ninfer-4090-port/ninfer`, branch `qsa-host-tier-batch-pager`.
- Final release build: HEAD **`b51bfc7f5`** (`b51bfc7f533129404590a79c63811f6adcff6491`), clean tree.
  `b51bfc7f5` changes only `tests/test_controller_recipe.cpp` (universal-governor expectation);
  executable source is identical to `3606c53b5` (task49).
- Release: **`R:/infer-a3b-release-20261222-final4`** (new; final3 and all older dirs untouched).
- Baseline `docs/maintainer/status-report-2026-12-22.md` captured the state at `acbc13eb7` (before
  tasks 29–49). This file is the authoritative final status and supersedes its stale counts/limits.

## 1. Final4 gates (rebuilt from this HEAD)

Four exes were rebuilt 2026-12-22 17:03:07–17:03:22 +08:00; follow-up `ninja: no work to do`.

| program | SHA-256 |
|---|---|
| `ninfer.exe` | `c11517728d4e5557a9413e2bc404eb5bc522fbf79ab7a58231731f7cd8839160` |
| `ninfer-serve.exe` | `9cc7258dcb7a98ff8e1c62f08efa2e94f9492d0059012ba5b6fbf9b9eaccf1d3` |
| `ninfer-perplexity.exe` | `e8e94c51ef44c92bf45a2719159395ffa247827d14ef43ac59a053faace3b87f` |
| `ninfer_bench.exe` | `e2a214302fa43ff31d7de023abcdd5b8e3c026fa0c4377bfc636dc6de3291ea2` |

- **24-id/PPL goldens (clean env, bench_mutex + guard floor 8 GiB, min_free 14472.0 MiB, 86.1 s):**
  q4native `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`, PPL `0.161607 / 1.175399`;
  precision `760 1156 369 30506 1092 7701 310 381 449 23513 5020 883 2548 286 2414 2512 328 48 16451 19 12 18 20 33`, PPL `0.163670 / 1.177825`;
  e2 `760 1156 369 30506 1092 7701 310 381 449 23513 5020 593 3274 4108 883 2548 286 2414 3376 48 16451 19 12 18`, PPL `0.161579 / 1.175366`.
- **Canonical clean** (`-p4096 -n128 --kv-dtype fp8 --max-ctx8192 -r3 --warmup1`, guard+mux):
  run1 pp4096 **12389.59 ± 7.92** / tg128 **185.23 ± 0.17**; run2 **12309.46 ± 142.53** / **185.49 ± 0.26**. Decode restored to the ~185 clean level.
- **Console smoke:** `test_console_loop.mjs` → `console loop dropdown: ok`; `test_console_control_state.mjs`
  → `console recipe/hot_set state: ok`; `test_console_env.py` → `console startup env: ok`; inline
  scripts syntax ok (2).
- **Unit:** `controller recipe: ok` (after lead's `b51bfc7f5` test-only expectation update; previously
  the pre-task18 `no recipe gate means no runtime governor` assertion was stale), `kv_checkpoint: ALL OK`.
- Evidence: `.temp/release_final/final4_variant_gates.out` (+ `final4_variant_gates_guard.json`),
  `final4_bench_run{1,2}.log`, `final4_unit_*.log`; task49 no-env gates
  `.temp/controller_recipe/variant_gates_task49_default.json`.

## 2. Final state since final3

### 2.1 Generic adaptive-seat auto default (task44–49) — ENABLED and validated no-env

`NINFER_ADAPTIVE_SEAT_POLICY` unset/empty now means **auto**. The policy is generic runtime
cost/capability based — no variant name or fixed bucket constant. `static|dynamic|cost|log` remain
explicit override/debug/opt-out; legacy `NINFER_Q4X_IQ3_DYNAMIC_LEARN` compatibility is test-only.
Rules: dynamic unsupported → static/fallback; no static seats + dynamic supported → dynamic-resident;
static already installed with unknown static benefit → **keep static**; errors → static. Logs report
`mode`, `choice`, `applied` (actual effective), reason and inputs.

Validated no-env 4K C1 (guard floor 8): **precision auto keeps static** (10.91 s, route-counts,
no 139 s regression); **v6 IQ3 auto → dynamic-resident** (11.365 s; static control ~15.4 s);
**q4native → dynamic-resident** (5.559 s, static control 6.164 / dynamic 5.456); **v6 IQ3 32K auto →
dynamic** (19.183 s). task49 gates on q4native/precision/e2 exact goldens, no hardcoding.
- **Resolved bug:** the task46 forced-dynamic precision arm is 139.063 s vs 7.395 s static. Root was
  the early cost policy evaluating before prompt evidence / choosing dynamic when static was installed
  and static benefit unknown. task48 deferred evaluation until `route_samples>0` and made existing
  static + unknown benefit keep static; task49 enabled the default after validation. Precision
  **forced** `dynamic` remains the known slow boundary; auto never picks it for precision.
- **Limits:** 262K auto policy was not separately tested. task44/45/46 are retained as limited historical
  arms (hard-coded IQ3-4k default was rejected and reverted). Q4X route counts are ~2× counted and
  the reason string can lag the profiled phase. Dynamic-resident learning for long contexts/other
  variants was not gate-judged.

### 2.2 Six-artifact controller/state switching (task18) — COMPLETE

All six (`q4native/precision/e2/qwen4exp-iq3/qwen4exp-e2/qwen4exp-native`) have controller recipes,
WDDM governor enabled by default with safe pool floors (precision adaptive geometry floor ~17807 MiB;
non-precision safe floor), startup auto-safe, adaptive learning and runtime `/control/hot_set`.
Learning→profiled/dynamic-resident has GPU evidence for q4 e2, Qwen4Exp IQ3/e2v5/native; static
fallback when seats unavailable. Six-artifact gate results are recorded in docs §261–279.

### 2.3 Runtime hot-set API + HTML console (task12/15)

API: `GET state.recipe.hot_set` adds `pending/pending_action/applied/profiles/env_locked/env_lock_reason`;
`POST /control/hot_set` takes `adaptive`, `policy auto|off`, `action relearn|reprofile|fallback`,
`profile` (from `profiles`, `""` clears) and returns `ok/accepted/applied/queued/detail/hot_set`
(200/202/400/409). Console state card has real runtime buttons + profile select, shows
pending/applied/lock/generation/switches, disables on env lock, proxies via `/api/control/hot_set`;
startup env is the advanced opt-out. Live HTTP on the task12 build passed all controls, bad-profile
400, explicit profile fixed-runtime, fallback, and env-lock 409 (docs §262).

### 2.4 LMCache coverage and auto/no-env wiring

- **T1 6/6 and T2 6/6 PASS.** Last arm Qwen4Exp e2v5 T2 PASS with **L1=4**, arena8192, upload2,
  full 3571-token prompt, lead-authorized guard floor 8000 (min_free 8836.0 MiB, 500.2 s):
  restore1/2 cached 3562, optout/off cached 0. L1=1 stored but fresh restore missed; L1=4 fixed it.
  T1 6/6 includes q4native/precision/e2 and Qwen4Exp IQ3/e2v5/native; fresh processes ×2.
- **No-env auto T1 4/4 PASS (task41):** q4native recipe (cached 1249), Qwen4Exp e2v5 (1030), native
  (1030), IQ3 with **L1=1** (1030; L1=2 pin denied, guard-safe). Auto PLE for Qwen4Exp only after
  bounded TCP probe + successful configure; absent/optout safe; explicit `TIER_PLE=0`/`RESTORE=0`
  miss verified. State exposes `tier_ple_effective/basis/requested`, LMCache policy fields.
- **Limits:** **T2 no-env paired is unverified** (healthy auto state `t2_supported=false`,
  `requires_loop_adapter`; needs explicit loop adapter env, no auto loop selection; task40's e2v5 T2
  is an env/L1=4 result, not auto). Fake listener/forced absent wrong protocol takes ~30 s configure
  timeout (ready 43–45 s) then local fallback PLE-off. **task35 is limited** (L0/L1 compiled + unit
  probe; L2 auto PLE delivered by task41; full L2/L3 no-env policy not claimed). LMCache coverage is
  not a claim that every auto path is enabled by default.

### 2.5 Q4X learning performance and other advances

- **Q4X learning:** prefix cache preservation across adaptive seat-only transitions is effective;
  static IQ3 learning (preload + repivot) was net-negative; dynamic-resident candidate improved
  15.58 s → 11.56 s (≈baseline 11.55 s, coverage 1.0, cache preserved). The generic auto policy now
  picks dynamic for no-static v6 IQ3 and keeps static for precision.
- **PLE RowReader auto 8-way true LRU (task24):** no-env default at budget ≥1152 B, small-budget
  fallback 4-way; 64 MiB 466,032 rows vs 419,428, 300k hit 80.229%, +0.15–0.32 pp; bit-exact goldens;
  env override/opt-out only.
- **KV host tier universal (task17/19):** Q4-35B e2 default streamed QSA host tier fixed; all six
  artifacts have 262k-config host-tier evidence; Qwen4Exp pageable dynamic window avoids impossible
  static geometry and uses 16 GiB margin cap; 262K config is not a full-262K-token prompt.
- Final3 gains remain: Qwen4Exp 4K prefill +25%, precision seed prior, all-variant WDDM floor,
  console state panel, precision long-context artifact kept.

## 3. Closed / no-go records (no code/default)

- **R4** CpuMoeMissPool / PCIe share: T1a NO-GO (16.35/15.97/15.93 tok/s, no wall win; auto half only).
- **R5** layer-major: NO-GO (task37) — bytes promising (7.09× v6 32K) but HC four-stream state
  1.56 GiB > available device; non-bitwise.
- **R6** auto-KV: closed T1d — host ceiling arithmetic; device free 0–58 MiB; no safe auto.
- **R8** QSA selector: NO-GO/no implementation.
- **R9** VHEAD q5_g64: NO-GO — head only 0.36–0.50 ms, candidate bound fails (~85% after seed),
  ≤~1% round, q5_g64 unsupported upstream; task-39 offset bug corrected (artifact intact).
- **R10** HC BF16TC: NO-GO under strict golden — non-bit-exact RMS/SiLU/order; rank guard.
- **T4** W8A8 dense prefill: NO-GO — ceiling ~3–4%, 24 GB cache doesn't fit, lossy contract needed.
- **R1/R2** prompt-warm: NO-GO (cache preserved but idle transition ~0.76 s makes 2-turn net-negative,
  default OFF). **T1a/R4**, **T2/R1-1b**, **task33** (Q4X learning diag) limited/no-go records kept.
- **task44/45/46** limited historical arms; superseded by task48/49 precision bug fix and generic auto
  default (above). **task35** limited as above; **task41** complete with T2-auto limit.

## 4. Known final limits (carry forward)

- 262K auto seat policy not separately tested; 262K auto default evidence is 4K/32K plus task49 gates.
- LMCache T2 auto no-env paired unverified; fake/forced absent 30 s configure timeout; IQ3 auto T1
  requires L1=1; e2v5 T2 requires L1=4 + guard floor 8000.
- Full-262K-token prompts only claimed where measured (Q4native/precision prior matrices); Qwen4Exp
  and q4 e2 full-262K-token are not claimed (262k-config only). Qwen4Exp 24-id/PPL are new baselines.
- WDDM pool shrink is one-way until restart; auto-seat policy unknown static benefit keeps static.
  Q4X route samples ~2×, profiled reason wording lag.
- Previous loop/adaptive limits in release notes (T>8 rejected; no golden for 27B/FlashNext; 27B C8
  untested; Qwen4 dual-coda T>3 unavailable) remain.

## 5. Evidence index

- Release notes: `docs/maintainer/qwen4-a3b-release-notes.md` (final4 top section).
- Ledger: `docs/maintainer/qwen4-qsa-sparse-gqa-occupancy-redesign.md` §253–§309 (task18/41/44–49).
- LMCache matrix: `docs/maintainer/qwen4-lmcache-t1-t2-final3-2026-12-22.md` (+ task40 final addendum in ledger).
- Strata plan/no-gos: `docs/maintainer/strata-0.2.37-porting-plan.md`; R9 `docs/maintainer/r9-vhead-q5g64-preflight.md`;
  T4 `docs/maintainer/t4-w8a8-dense-prefill-feasibility.md`; task16 `docs/maintainer/runtime-spill-state-capability-2026-12-22.md`.
- Gate/default evidence: `.temp/controller_recipe/variant_gates_task49_default.json`;
  `.temp/release_final/final4_*`.

## 6. Final package facts

- Release: `R:\infer-a3b-release-20261222-final4` — 28 files, **2,111,793,649 bytes**.
- `manifest.json` SHA-256 **`de427d27a49bdfb0eafd3979c7619377558e5eb502015e46c21d0516a2f7d99c`**;
  `SHA256SUMS.txt` as originally packaged SHA-256 **`5de43db29a75f8e999cae414aaa0a95430da9f23c09c0771be4454a22eb115c3`**
  (27 checksummed files + itself; all 27 verified, 0 bad).
  After the final4 console hotfix (same executables/manifest), `SHA256SUMS.txt` is
  **`691e0363e80afe92bc5fe1b27433cf137e0a84974824980f84942047cf295326`**; see
  `final4-console-hotfix-2026-12-22.md`. The original value above is the pre-hotfix package record.
- Packaged-exe re-verification: 24-id/PPL q4native/precision/e2 all exact (guard min_free 14603.4 MiB,
  88.1 s); packaged `ninfer_bench.exe` canonical clean run pp4096 **12405.63 ± 17.88** /
  tg128 **185.93 ± 0.14** (guard min_free 44878.8 MiB, 10.4 s).
- Release docs snapshot: `.temp` gate evidence under `.temp/release_final/`; manifest snapshot in
  `docs/maintainer/qwen4-a3b-release-manifest.json`; release-notes snapshot SHA equals repo
  `docs/maintainer/qwen4-a3b-release-notes.md` (`6c8c0326d809732bc3e51ef637b457417f41ec2881dc57b97ce6fc8ef2b53ff8`).
