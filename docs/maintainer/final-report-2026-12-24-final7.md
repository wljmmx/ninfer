# final7 release report — 2026-12-24

Task-113 release-final (task112 controller/default wiring). Runtime code
**`dbfb77af4ecbcf58ebccb537956b1d5688de774d`** (task112 on final6 runtime `53377caee`);
final7 docs/copy commit (this report + console README/HTML copy) is on top. Worktree clean at
delivery. Release: **`R:\infer-a3b-release-20261224-final7`**. Final6
`R:\infer-a3b-release-20261224-final6` was not modified by task113/final7.

> Note: the pre-existing idle final6 console (started outside this task) later wrote its own
> `console\console.log` into final6. Final6 `manifest.json` is still
> `47223c82…0249`, but that extra 34 MB log is not in its `SHA256SUMS.txt` (and final7 excludes
> it). Task113 did not delete or edit final6; lead may close that console/remove its log.

## Release shape and checksums

- **73 files, 2,143,259,696 bytes**, **72 SHA-256 entries all verify**, no unlisted files.
  4 programs, 13 runtime DLLs, `console/` 7 files, `docs/` 14 files (release notes, canonical,
  updated final-audit, 9 DSV41 docs, task112-env-audit, task112-env-inventory),
  `apps/strata-dsv41-service/`, `packages/strata_dsv41_service-0.1.0-py3-none-any.whl`,
  `build-strata-dsv41/strata-dsv41.exe`, `profiles/q4_expert_profile.bin`, `LICENSE`,
  `manifest.json`, `SHA256SUMS.txt`.
- **Manifest SHA-256 `67a18f6cc26ccf5df79ce8b3964dcaa9c38c852d4deebacef971879211735637`**.
- **SHA256SUMS.txt SHA-256 `3be12c4b0dafaf3e1d8f133b76afab8ea973d570a18e27a45365dc1c40927534`**.
- Wheel and engine unchanged: wheel 77,141 B `fa5bddd5…3c1470`; engine 29,425,152 B
  `5ce38777…ba22`. DSV41 app/tools/docs/wheel/engine carried unchanged from final6.

Final7 gate exes (rebuilt after task112; freshly linked 20:30:26–41 +08; log
`.temp/release_final/build_final7.log`):

| program | bytes | mtime +08 | SHA-256 |
|---|---:|---|---|
| `ninfer.exe` | 467,438,080 | 20:30:26 | `97e405ddc9bc075d3bcd0595f186706503f9505356aa035a7b7323d53503adf7` |
| `ninfer-serve.exe` | 469,214,720 | 20:30:32 | `27146745e357830b214e37692a4744b14143b0f6f734e73572899e914bacd15c` |
| `ninfer-perplexity.exe` | 465,540,096 | 20:30:36 | `062c7491c72db2c919dbb1e23023a5096099622501417bcc501789556f43ae97` |
| `ninfer_bench.exe` | 466,795,520 | 20:30:41 | `51ed533e06227350e88cc946295ef340429689aba5dbf326657a7a37a64aa1dd` |

Task112 reported its own freshly built serve `D12F47B5…CA28`; final7's frozen rebuild is
`27146745…d15c` from the same tree after all four targets were relinked at 20:30. Gate results
below are for the final7 binaries.

## Task112 — env audit and controller/default wiring

Task112 audited all direct `NINFER_*` read/default call sites in `src/` (**764 distinct names**;
inventory `docs/task112-env-inventory.tsv`, triage/plan `docs/task112-env-audit.md`; both in the
release docs). Triage: controller recipe env 31, new default/controller policy 2,
diagnostics/probes/timing 180, family/geometry knobs 65, experimental MTP/spec graph 8,
QSA/no-go 60, numeric/experiment/geometry 413, proven policy default (Q5 tile24 narrow) 1,
tuned/controller-wire candidate (MTP mode2) 1, tuned console preset env 3. Only proven defaults
promoted; numeric, probe/timing and experimental knobs remain debug/opt-in.

1. **`NINFER_DFLASH2_PACK_GRAPH` default ON for every normal DFlash2 run** — set by
   `normalize_engine_options` independent of the opt-in recipe gate, recorded by controller
   recipe env defaults for all modes, and recorded by the tuned console DFlash2 recipe
   (`_Q4NATIVE_DFLASH2_PACK_ENV`; MTP/no-spec do not get it). Explicit `=0` is the debug
   opt-out and is not overwritten by console defaults. Draft-only target decode stays eager
   (`engine.cuda_graph=false`). Perf basis: task101 k12 C1 exact mean draft −15.6%, decode
   +3.1%, wall −2.6%; task112 verified capture/exactness. Final7 single-run wall/decode samples
   are noise (C4 off sample faster) and are **not** a new speed claim.
2. **`NINFER_UPLOAD_ARENA_LEASE` default ON for all modes/backends** — no longer only q4native
   tuned/precision. Snapshot fallback reserved; explicit `=0` remains opt-out. Perf basis task95
   exact 12/12 and C4 mean 30.74→27.55 s. Final7 DFlash2 k6 C1 with
   `NINFER_ARENA_LEASE_TRACE=1` (no upload-lease value set) logged 6 `[arena-lease]` lines
   (first `n=1 bytes=0.53MB`, then 8192/4688.72MB, 16384/9397.86MB, …).
3. **Q5 draft-head tile24 narrow (columns 9..24)** confirmed already unconditional default;
   `NINFER_LINEAR_TOPK_Q5_TILE` is override only — no change.
4. **Not defaulted:** MTP mode2 (`NINFER_MTP_RESIDENT_EXPERTS=2`) stays tuned-console-only
   (needs Q8_0 banks + 816 MiB geometry; P1 candidate); MTP/spec 9-key graph stays experimental
   env-only, tuned q4native `--spec mtp` recipe only; QSA own-KV/offload stays OFF; numeric
   GEMM/attention/template experiments and diagnostics remain debug-only.
5. Console README and log-note copy updated for task112; tuned DFlash2 env assertion
   (`NINFER_DFLASH2_PACK_GRAPH=1`, explicit operator `=0` wins, MTP env has no pack graph,
   untuned `{}`) passes. README also records that arena lease is engine-default (not only tuned)
   and Q5 tile24 already default.

## Final7 gates (final7 binaries)

- **24-id/PPL exact** (q4native/precision/e2; bench_mutex + guard floor8000; min_free14015.6 MiB,
  killed=false, 94.1 s; `.temp/release_final/final7_variant_gates.out`):
  q4native `1441 0.161607 1.175399`; precision `1441 0.163670 1.177825`; e2
  `1441 0.161579 1.175366`; same 24-id lists as final5/6.
- **Vision+MTP regression PASS** for untuned 8192/C1 fp8, 4096/C1 fp8, 8192 nolease, tuned
  262144/C4 rk4v4 (all five requests exact): image1 `white` cache0 → text OK → same image
  `white` **cache96** → red ` red` **cache0** → text-after OK cached21. Guard min_free
  21093.0 / 21225.7 / 20938.5 / 15342.6 MiB, no kills. Tuned log: mode2
  `NINFER_MTP_RESIDENT_EXPERTS=2`, `[spec-graph] ... EXPERIMENTAL`, reclaim shrink
  14800.5→13776.0, upload allowed/promoted, graphs eager after static replan.
- **DFlash2 pack-graph default matrix PASS** (task54 q4native 262k tuned scene, `--eager`
  target graph, `NINFER_EXPERT_LAYER_WINDOW=0`, guard floor8000; tune harness JSON has no
  `NINFER_DFLASH2_PACK_GRAPH`, so capture came from engine default):
  - k12 C1 default hash `8fa33f12e1098a5e`, accepted 159/1127, `[pack-graph] captured
    seq=0 rows=16`; off same hash/acceptance, no capture; wall 4.513 vs 4.415 s, decode
    84.2 vs 84.1 tok/s (single sample noise).
  - k12 C4 all four content hashes same default/off (`8fa33f12…`, `1e84f30d…`, `3ff39d7b…`,
    `d5d9da31…`), same acceptance multiset {161/1097,192/749,159/1127,171/993} (order differs
    with completion order); default rows16, off none; wall_total 16.14 vs 16.24 s.
  - k6 C1 default hash `acf2262d4b574bc3`, accepted 74/258, rows8; off same hash/acceptance,
    no capture; wall 2.679 vs 2.674 s.
  - Arena trace run (k6 C1 default + `NINFER_ARENA_LEASE_TRACE=1`): 6 `[arena-lease]` lines and
    `[pack-graph] captured seq=0 rows=8`.
- **Unit/console:** `ninfer_controller_recipe_test` `controller recipe: ok`;
  `ninfer_host_arena_lease_test` rc0 (`lease=ok claim_skip=ok probe_nonleasing=ok token_release=ok
  legacy=ok`); `ninfer_arena_snapshot_test` rc0; `ninfer_expert_cache_ring_lease_test` rc0
  (leases42 sync/async ok); `ninfer_mtp_resident_policy_test` rc0; `ninfer_kv_checkpoint_test`
  `ALL OK`; console loop/state/env OK; sidecar 8 tests OK; inline syntax 3; DSV41 suite 80 tests
  OK (15.5 s, unchanged).
- **Packaged final7 sidecar smoke PASS:** release console auto-detected release app/exe/model/
  Engram/CUDA; defaults all safe (port18441, 32768, parallel1, guard on, DSpark/vision off);
  page HTTP200 `d41Card` + safe32K; start `{"port":63091}` → service PID74224, engine PID63908,
  health 200; `/api/launch` returned `DSV41 sidecar is running; stop it before starting
  ninfer-serve`; stop → HTTP200 `stopped:true`, `health_down:true`, 0.53 s, next status
  running false. Immediate end snapshot still showed PID63908 terminating; a fresh check ~10 s
  later had no `strata-dsv41.exe` and no `ninfer`/`strata` process. Outer guard killed=false,
  min_free42456.9 MiB,16.3 s (`.temp/release_final/final7_sidecar_smoke/`).
  Packaged `--dsv41-disable` status `enabled:false`, start503; invalid `app_dir` 400 with
  `service directory is not a DSV41 app checkout` and no process
  (`.temp/release_final/final7_console_error_smoke.json`).
- Package smoke artifacts (`console/dsv41-service.log`, app `__pycache__`) were removed before
  final checksum; re-run SHA verification has 72/72 valid entries and no unlisted files.
  Final7 docs include task112 audit+inventory and the final-audit supersession note.

## Non-claims / limits

- DFlash2 pack-block graph default is exact and capture-confirmed, but final7's single wall/decode
  samples plus task112's single-run samples are noisy (some off runs faster); do not quote them as
  a new gain. Task101/task112 multi-run numbers remain the perf evidence. DFlash2 target/spec graph
  stays eager; MTP graph is experimental and tuned-mtp-only; MTP mode2 stays tuned-only; QSA off.
- Task111 vision validation scope is the four listed configs only; no exact full-1M vision and no
  new DFlash2+vision run in final7. No new canonical benchmark is claimed for final7.
- DSV41 task108/110 non-claims carry forward unchanged: unsigned, Task Scheduler not Windows SCM,
  dependencies not vendored, bounded quality (24 prompts / 371 positions), 92 s soak, near-1M
  chat not exact full-1M, DSpark no speed win, Anthropic/vision gaps; defaults 32K/parallel1/
  DSpark+vision off. Final6 directory is not modified by final7 packaging; see header note about
  its pre-existing console log.

## Evidence index

- `.temp/release_final/final7_variant_gates.out`, `final7_guard*.json`,
  `final7_vision*_guard.json`, `final7_vision*/audit_results.json`.
- `.temp/task54/final7_pack_*.json/.err` and `final7_pack_*_guard.json`,
  `.temp/task54/final7_arena_trace_k6_c1.*`, `.temp/release_final/final7_arena_trace_k6_c1_guard.json`.
- `.temp/release_final/final7_sidecar_smoke/summary_console_smoke.json`,
  `final7_console_error_smoke.json`, `.temp/release_final/final7_*` test logs.
- Release `manifest.json`, `SHA256SUMS.txt`, `docs/release-notes.md`,
  `docs/task112-env-audit.md`, `docs/task112-env-inventory.tsv`.
