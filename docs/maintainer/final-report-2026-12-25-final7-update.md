# final7 in-place update report — 2026-12-25 (task119)

Task-119 release-final. User authorized an **in-place update of
`R:\infer-a3b-release-20261224-final7`** after task116 (DFlash2 wide-verify fix), task117
(abliterated UD-Q4_K_M conversion), task118 (Strata v0.2.41 audit → no vendor bump) and task120
(k=4 choice), plus task121 (shorter Chinese console copy). Final7 was previously released at
manifest SHA `67a18f6cc26ccf5df79ce8b3964dcaa9c38c852d4deebacef971879211735637`; pre-update backup
is `H:\TeleAgentWorks\qsa\.temp\release_final\final7_pre119_backup`. Final5/final6 were already
absent from R: at task119 start and were not touched/recreated.

Final source/console-fix HEAD before the docs commit: **`ea7f85bfcedfcb0eda30c60332d39f0342f84dae`**
(includes task116 `3e98e1641`, task121 `3abdb657f`, task117 converter `6d8d0f6bd`; docs commit
follows this report). Runtime exes were rebuilt from task116 source at 2026-12-24 23:39:29–45
+08 (`build_final7_task119.log`); task121 and the task119 console gate fix are console/docs only.

## Final7 updated package checksums

- **75 files, 2,143,289,987 bytes**, **74 SHA256SUMS entries all verify**, no unlisted files.
  `docs/` now 16 files (added task116 + task117 reports; release notes updated).
- **Manifest SHA-256 `e8b2adb88b5ef724a05ae1098058fc7d3dfa32c92d64260c11d30c8d0fc9224c`**.
- **SHA256SUMS.txt SHA-256 `d79c62029ce77050ba0b47ee6a271f29114357dfb5d5ff1c3057b7bf4cfd593e`**.
- Console `console.html` SHA-256 `c0e59bfb9b6e7ff9b38f68f44a4b951497c17b17dd0d7242d3c0c1ddf45d49b4`
  (task121); `lmcache_console.py` SHA-256
  `30a8d05ec10b7ff0b5d7866c1a4922d2fa3ff6e4ecddbe725e16c2a487457374` (task119 tuned-gate fix).
- DSV41 wheel/engine remain unchanged: wheel 77,141 B `fa5bddd5…3c1470`; engine 29,425,152 B
  `5ce38777…ba22`; no vendor bump (task118).

| program | bytes | mtime +08 | SHA-256 |
|---|---:|---|---|
| `ninfer.exe` | 467,438,592 | 23:39:29 | `cb342dcdc5f0415a3644b1c74175cb52e9fb647852a5afb218164492d26cee8a` |
| `ninfer-serve.exe` | 469,215,232 | 23:39:36 | `a23c178173f66f4307b5db624d9e165e38762ca15366139ef5069288cba5d6de` |
| `ninfer-perplexity.exe` | 465,540,608 | 23:39:41 | `fb5f8bc07247eaf49b603f25871c2daf323aabb59208513ef86a69a6c5212fbb` |
| `ninfer_bench.exe` | 466,796,032 | 23:39:45 | `0cad5f656c5cd4cb09a51b3b9c733c9033e6a0da01fd3db089372af485f1aa5d` |

## Changes included

- **task116 (`3e98e1641`)** — DFlash2 target verify rectangles width2..8 (k1..k7) were treated as
  decode steps and hit the slow fixed host-alias path; multi-column verify rectangles now use
  the wide-step seat-window/route-union path (no padding; k8/k9 and ordinary decode/prefill
  unchanged). Old/new pairs in `task116-dflash2-wide-verify.md` have identical hash and
  accepted/total (k1..k9, MTP k1/k3); k7 long-context decode 31.1→88.9 tok/s; k4 C1 curves
  4k/32k/80k/112k/160k = 116.9/110.3/95.9/109.1/91.0 tok/s, accepted/round 4.27/4.27/3.71/3.94/3.32.
  Report included in release docs.
- **task117 (`6d8d0f6bd`)** — converted artifact from SC117 abliterated UD-Q4_K_M. Result dir
  `R:\model\qwen4_35b_a3b_abliterated_q4native\` has only two files:
  `.ninfer` **21,029,692,928 B** SHA-256
  `958428b954b5cfab79eb3a9164caf35c74550c3b072b80cdd3a5b555ab62ae69`,
  `.ninfer.part-0001` **14,557,588,504 B** SHA-256
  `0597e0bf7ed5ba962f4954ef03554e9991bbef75914cc083779157343184effc`.
  1231 objects/1568 bindings/1038 uses, 33.14 GiB; components text, mtp, dflash2, vision,
  proposal. Text native experts = 80 q4_g64 + 40 q5_g64; `text.token_embd` is old q4native
  IQ4_NL table (new Q5_K token table crashes current engine); MTP = new block40 weights, QKV
  q8_g32, its Q5_K matrices widened to Q8_0 (raw Q5_K MTP crashes); DFlash2 = old base-model
  pack 405,419,008 B SHA `0396fbc9…1d29` + p48 config; vision = new mmproj 902,822,144 B SHA
  `db3c…a70e`. Converter `--verify`: 149 plain + 124 folded norm objects sampled, 0 mismatched;
  1087 transformed/authored objects not sample-verified. Report
  `docs/qwen4-35b-abliterated-ud-q4km-ninfer-2026-12-25.md` included in release docs.
  Valid SC117 shard hashes: shard1 93808e18…37f4a (Xunlei wrong-SHA 47fe0022…b981 was rejected,
  never used; valid copy via hf-cdn.sufy.com/Abel715 exact-oid mirror), shard2 419b9385…b4b4,
  mmproj db3c…a70e.
- **task118** — hold DSV41 vendor at v0.2.40/715c2c3b1. v0.2.41 is tag b931c3063; only SYCL
  files changed under `engine/src/dsv41`, no CUDA/CMake Windows change; 5 shared headers not
  included by vendored CUDA sources. No DSV41 rebuild/default/release vendor change.
- **task120** — DFlash2 draft **k=4** for 262k/C4 vision-on abliterated launch. Long-context
  80/112/160k C1 base-q4native curves: k4 mean98.7 vs k3 97.3, k6 94.3, k9 86.1; k3 is
  within-noise fallback. k4 depends on task116 fix (old width5 verify 115.2ms vs 31.5ms fixed).
- **task121 (`3abdb657f`)** — console HTML copy shortened/collapsed (Chinese UI wording, ~41%
  fewer note chars; no behavior/API/ID/class/defaults change). Console HTML included in final7.
- **task119 (`ea7f85bfc`)** — tuned-preset model gate fixed: old gate matched only
  `qwen4_35b_a3b_q4native`; abliterated `..._abliterated_q4native.ninfer` silently launched
  untuned. Now accepts `*_q4native.ninfer`; test added; test_console_env OK. Relaunched log shows
  `q4native 262k/C4 tuned preset applied (q4native-262k-c4, 43 env var(s))`,
  `NINFER_EXPERT_CACHE_MB=14900`, pack capture, engine ready weights2.36GiB.

## Final gates (task116 exes)

- **24-id/PPL exact**: q4native `1441 0.161607 1.175399`; precision `1441 0.163670 1.177825`;
  e2 `1441 0.161579 1.175366`; guard min_free11535.5MiB, killed=false, 97.7s.
- **Vision+MTP** PASS for untuned8192/C1 fp8, 4096/C1 fp8, 8192 nolease, tuned262144/C4 rk4v4:
  all 5 requests pass, white cache0 → text OK → same white cache96 → red cache0 → text OK;
  tuned image2 `' white'` still expected.
- **DFlash2 exact**: k4 C1 default hash `96475b5d9c09b7ef`, accepted142/451 (task116 expected),
  `[pack-graph] captured seq=0 rows=8`; explicit `PACK_GRAPH=0` same hash/acceptance, no capture
  (decode98.9 vs87.3 single-run noise, not a speed claim); k12 C1 golden `8fa33f12e1098a5e`,
  accepted159/1127, rows16.
- **Units/console/DSV41**: controller_recipe, arena lease/snapshot/ring-lease/MTP policy, kv
  checkpoint rc0; console loop/state/env + sidecar8 OK; inline syntax3; DSV41 80 tests OK.
  Packaged sidecar smoke after update PASS: safe defaults, health200 (service78276 engine43472),
  launch exclusion payload, stop1.14s, no process. Summary
  `.temp/release_final/final7u_sidecar_smoke/summary_console_smoke.json`.

## Live launch — LEFT RUNNING

- Console: **http://127.0.0.1:8099/** (0.0.0.0:8099), PID **18940**. Engine:
  **http://127.0.0.1:11438/** (0.0.0.0:11438), PID **77220**. Launched 02:44:50 +08, engine
  ready 02:45:02; log `H:\TeleAgentWorks\qsa\.temp\task119\final7-live-engine2.log` (external,
  not inside release). Launch status running=true/alive=true; `/health` → `{"status":"ok"}`.
- Command: final7 `ninfer-serve.exe` + abliterated `.ninfer`, `--host 0.0.0.0 --port 11438
  --max-context 262144 --max-concurrency 4 --max-pending-requests 16 --prefill-chunk 4096
  --kv-dtype rk4v4 --vision --spec dflash2 --draft-tokens 4 --controller-mode auto
  --kv-capacity auto --kv-residency-slack-mib auto --kv-evict auto --preserve-thinking
  --default-max-tokens 32768`; `NINFER_CONSOLE_TUNED=1`, tuned preset 43 envs applied, no
  `--no-cuda-graph`.
- Engine info max_context262144/max_concurrency4/resident_tokens262144; log
  `[pack-graph] captured seq=0 rows=8`, `[vision] host-resident weights 333 objects/267.7 MiB`;
  no WDDM governor entry/errors.
- Live requests: text `OK` (draft_n4 accepted2); vision sequence image1 `white` cache0 → text OK
  → same `white` cache96 → red `red` cache0 → text OK cached21. Long vision-on through live k4:
  **76,104 prompt tokens → `white`**, wall11.761s, prefill6679.7 tok/s, DFlash2 accepted2/4;
  **90,104 prompt tokens → `White`**, wall13.406s, prefill6905.8 tok/s, DFlash2 accepted2/4.
  These are single samples, not a benchmark; k4 works in the 80–112k band; k3 remains fallback.
  Results `.temp/task119/live_basic_results.json`, `live_long_results.json`,
  `live_long_results_90k.json`. No stop issued; console+engine left running.

## Non-claims / limits

- k4 chosen from single-rep base-q4native text C1 curves; abliterated weights/vision/C4 can shift
  the sweet spot. No k3 head-to-head long validation was run. DFlash2 pack graph default/exact is
  inherited (task112/116); pack graph default capture rows8 for k4. DFlash2 pack is old
  base-model drafter; MTP Q5_K→Q8_0 up-widened, not bit-exact original; token embed old IQ4_NL.
- task118 no vendor bump; v0.2.40/715c2c3b1 kept. DSV41 task108/110/112/116 non-claims carry
  forward (unsigned, Task Scheduler not SCM, dependencies not vendored, bounded quality/soak/
  long-context, DSpark no speed win, no exact 1M chat/vision). No new canonical benchmark.
- The wrong-SHA Xunlei shard1 file remains at the raw download dir; never use it. final5/final6
  absent before task119; not recreated. In-place final7 update was explicitly user-authorized;
  backup retains previous final7 state.

## Evidence index

`.temp/release_final/final7u_variant_gates.out`, `final7u_vision*`, `final7u_*` unit logs,
`.temp/task54/final7u_k4_*`, `final7u_k12_default`, `.temp/task119/` live logs/results,
`.temp/release_final/final7u_sidecar_smoke/`, `final7_task119_notes_section.md`; release
`manifest.json`, `SHA256SUMS.txt`, `docs/release-notes.md`, `docs/task116-dflash2-wide-verify.md`,
`docs/qwen4-35b-abliterated-ud-q4km-ninfer-2026-12-25.md`.
