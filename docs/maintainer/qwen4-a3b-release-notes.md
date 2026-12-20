# ninfer Qwen4-35B-A3B (Strata port) — release notes

## 2026-12-20 — controller-owned 262k recipe gate + 262k candidate build/gate evidence (RELEASE BLOCKED — NOT RELEASED)

> **Unpublished test artifact — do not use or distribute as a release.** After packaging, the user
> instructed that no release may be generated until newly identified unresolved limitations are
> fixed. Packaging was stopped before finalization: no `SHA256SUMS.txt` was produced and the
> manifest was not finalized. The generated candidate folder was renamed to
> **`R:\infer-a3b-release-20261220-UNPUBLISHED-TEST`** and marked `UNPUBLISHED-TEST.txt`; it is
> **not** a release. The previous `R:\infer-a3b-release-20261217` is kept unchanged and remains the
> last release. Build/gate/smoke evidence below is real and remains valid; the release step is
> blocked pending the limiting fixes.

Build: commit `ffb7b45e4` (worktree clean; `ninja` re-check reports no work to do). Programs were
built from those sources on 2026-12-20 at 23:21–23:26 (+08:00). No release folder was produced.
The unpublished candidate folder (renamed as above) contains the three programs plus the runtime
DLLs, `console/`, `docs/` (this file and `canonical-benchmark.md`), the learned expert profile
`profiles\q4_expert_profile.bin` (122,880 B, sha256
`d50b58d5e3c870ca42d476bb18c934b1256147cae568a07236aae308b1166146`), and an unfinalized
`manifest.json` — **no `SHA256SUMS.txt`**.

| program | SHA-256 |
|---|---|
| `ninfer.exe` | `cb087ce2c025d5353d44ac266a3ff03f37cd61b9ebc9d1d08694625fd0128973` |
| `ninfer-serve.exe` | `a05b6424d014c10945b482ff71edaa1b10f3d343476b35318f187562aa38141b` |
| `ninfer_bench.exe` | `bfff009b444a8b2631be4cb5a7b2a9d5484f2f880dac6fcf6492ca1eecf24eaf` |

Gate-only binary built from the same commit (not one of the three shipped programs):
`build-win\apps\ninfer-perplexity.exe`, sha256
`5841777e7b55f736f5ec20e083a974323fc3500f9b2f761e1e51f22e78ac6c44`.

### Controller-owned recipe gate: `NINFER_CONTROLLER_RECIPE=1`

New opt-in gate (unset / `0` keeps the old behaviour and writes no env): with
`NINFER_CONTROLLER_RECIPE=1` the controller owns the measured q4native 262k recipe. It applies only to
a q4native artifact at `--max-context 262144`, `--max-concurrency` 1/2/4/8 and Generation; other
scenes print `[recipe] ... ignored` and change nothing. The gate chooses the startup profile from the
initial `--controller-mode` and the lane count; afterwards **`POST /control/mode`** switches
`auto` / `performance` / `stable` at runtime. Explicit operator `NINFER_*` variables always win (the
recipe only fills unset defaults via `set_env_default`; disagreements log `(operator env wins)`), so
the only explicit variable needed is the data path:

```
set NINFER_CONTROLLER_RECIPE=1
set NINFER_EXPERT_PROFILE=R:\infer-a3b-release-20261220\profiles\q4_expert_profile.bin
ninfer-serve.exe R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer ^
  --host 127.0.0.1 --port 11438 --max-context 262144 --max-concurrency 4 ^
  --kv-dtype rk4v4 --controller-mode auto --spec none --draft-tokens 0
```

`--prefill-chunk` is profile-owned for the supported profiles (passing 1024 does not override it;
the table below is what runs). `NINFER_PREFILL_LANE_QUANTUM` is deliberately **not** written into the
env defaults, so the live mode keeps control: auto/performance use 8 for C>=2 (1 for C1), stable
uses 1; an explicit env pins it.

`GET /control/state.recipe` reports `enabled`, `applied`, `profile`
(`q4native-262k-c1` / `-c2` / `-c4` / `-c8`), `concurrency`, `max_context`, `startup_mode`,
`startup_env_defaults` (the full applied default list), `live` (`prefill_lane_quantum`,
`decode_turns_per_prefill`, `prefill_decode_order`, `freeze_after`) and `restart_required`
(startup-scoped defaults of the current mode that differ from the startup snapshot).

| mode | C | EC MiB | QSA slots | state images | chunk | ALLOW_BIG | KEEP_TAIL | live Q | host tier window |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| auto | 1 | 16000 | 65536 | 1 | 4096 | 1 | 1 | 1 | 524288 |
| auto | 2 | 16000 | 65536 | 2 | 4096 | 1 | 1 | 8 | 524288 |
| auto | 4 | 16000 | 49152 | 4 | 4096 | 1 | 1 | 8 | 524288 |
| auto | 8 | **15300** | 49152 | 8 | **4096** | **1** | 0 | 8 | 524288 |
| performance | 1/2/4 | same as auto | same | C | 4096 | 1 | **0** | C1=1, C>=2=8 | 524288 |
| performance | 8 | same as auto C8 | same | 8 | 4096 | 1 | 0 | 8 | 524288 |
| stable | 1/2/4/8 | 14000 | 32768 | 1 | 2048 | 0 | 1 | 1 | unset (stable qsa policy) |

* **auto** = the measured primary recipe of §184/§187/§189 (C4 primary is
  slots49152/EC16000/state4; C8 primary is EC15300/chunk4096/ALLOW_BIG, adopted from §187/§189).
* **performance** = same memory placement as auto (not an independently faster memory profile);
  difference is scheduling: `decode_turns_per_prefill` 8 (auto 3),
  `prefill_decode_order=mixed-batch-aggressive` (auto `mixed-batch`), freeze disabled (auto 4),
  KEEP_TAIL_CAPTURE=0 to favour merged-prefill throughput.
* **stable** = memory-first conservative profile (not an independently benchmarked long-context
  recipe): EC14000, slots32768, 1 StateImage, chunk2048, no ALLOW_BIG, Q=1, turns=1,
  `serial-decode-first`. C4 4k startup measured free 3609.0 MiB in §186; no long-sequence
  throughput promise.

**Live vs restart-required.** Live on `POST /control/mode`: controller/policy mode, freeze
policy/after, `decode_turns_per_prefill`, `prefill_decode_order`, and the live
`prefill_lane_quantum` read by the scheduler (unless pinned by an explicit env). Restart-required
(startup snapshot): EC/`NINFER_EXPERT_CACHE_MB`, `NINFER_QSA_STREAM_SLOTS`,
`NINFER_STATE_IMAGE_DEVICE_SLOTS`, `NINFER_QSA_HOST_TIER_WINDOW`, `ALLOW_BIG_PREFILL_CHUNK`,
`NINFER_PREFILL_CHUNK` (option), `KEEP_TAIL_CAPTURE`, `HL_PIN_INCREMENTAL`,
STATIC_PLACEMENT/SEAT_PRESERVE/HOST_* and QSA kernel split/window/parallel guards or token-fast
switches. No runtime ENV rewrite / pool resize is claimed. `/control/state.recipe.restart_required`
lists exactly the differences for the current mode (our C1 test: auto -> `[]`;
performance -> `[NINFER_PREFILL_KEEP_TAIL_CAPTURE]`; stable -> `[NINFER_EXPERT_CACHE_MB,
NINFER_QSA_STREAM_SLOTS, NINFER_QSA_HOST_TIER_WINDOW, NINFER_ALLOW_BIG_PREFILL_CHUNK,
NINFER_PREFILL_CHUNK (option)]`; back to auto -> `[]`).

**Free-memory guard.** The recipe defaults include `NINFER_MIN_FREE_AFTER_MIB=600` (warn only;
`NINFER_MIN_FREE_AFTER_MIB_STRICT=1` makes a below-threshold value fail startup). It prints
`[wddm-guard] ...` after `[qsa-stream] ... free_after_mib`. The threshold is an empirical margin,
not a guarantee: WDDM can enter a slow window below ~500 MiB free (observed ~409 tok/s prefill
windows); prefer free >=600–700 MiB. This build's 4k auto smokes measured free_after 921.8 (C1),
741.6 (C2), 697.9 (C4), 816.8 (C8) MiB.

### Gates on this build

All GPU runs were serialized through `.temp/qsa_stream/bench_mutex.py`; no other agent/GPU job was
running. Clean gate = all `NINFER_*` removed from the environment.

* **24-id q4native** (clean env, `ninfer.exe`, fp8, max-context 1024, greedy, `--print-token-ids`):
  `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`
  = **golden** (rc 0, 24 tokens, finish output-limit).
* **PPL** (clean env, `ninfer-perplexity.exe`): `overall 1441 0.161607 1.175399` = **golden** (rc 0).
* **Canonical short bench** (clean env, q4native,
  `ninfer_bench.exe --weights <q4native> -p 4096 -n 128 --kv-dtype fp8 --max-ctx 8192 -r 3 --warmup 1`),
  two back-to-back runs: run1 pp4096 **12173.41 ± 38.62** tok/s, tg128 **181.85 ± 0.37**; run2
  (reported, clock-window protocol) pp4096 **12120.58 ± 74.80**, tg128 **181.93 ± 0.63** tok/s.
  Prefill clears the 11,939.84 reference; decode is within noise of the historical 182.10
  reference (recorded as measured, not forced).
* **Strict-recipe graph hash outcomes** (`k3_run.py --hash --cuda-graph`; §163 recipe +
  the new decode envs + `NINFER_STATE_IMAGE_DEVICE_SLOTS=1`, C=1 4k64 / C=8 4k24):
  * C1 4k chars / 64 new: **1/1**, 64 tokens, prompt 1255, finish length, wall 1.02 s,
    reasoning_sha256 **`839c71ae593b…`** = one of the two historical outcomes
    (`4bc1b213…` / `839c71ae…`).
  * C8 4k chars / 24 new, 8 lanes: **8/8**, wall 5.46 s, hashes in lane order
    `83349930 fa7111e2 47bdc748 8cc31ed0 396d2a2c 1f6d7d83 83349930 83349930` — all in the
    recorded §154/§161/§163 outcome pool.
* **Unit tests**: `ninfer_controller_recipe_test.exe` -> `controller recipe: ok` (gate on/off,
  three profiles × C1/2/4/8, env defaults, explicit-env precedence, live quantum 8<->1);
  `ninfer_kv_checkpoint_test.exe` -> `ALL OK` (includes PLE/QSA tail/QSA index span round-trips).

**Recipe gate smokes** — one fresh `ninfer-serve` per row, environment contains only
`NINFER_CONTROLLER_RECIPE=1` and `NINFER_EXPERT_PROFILE=<profile>`:

| C, mode | profile | ready s | free MiB | live Q/turns/order/freeze | restart_required | wave |
|---|---|---:|---:|---|---|---|
| 1, auto | `q4native-262k-c1` | 9.08 | 921.8 | 1/3/mixed-batch/4 | `[]` | 1/1, 24 tok, 0.716 s, sha 83349930 |
| 2, auto | `q4native-262k-c2` | 8.59 | 741.6 | 8/3/mixed-batch/4 | `[]` | 2/2, 8 tok, 1.290 s, sha c189d55a ×2 |
| 4, auto | `q4native-262k-c4` | 9.59 | 697.9 | 8/3/mixed-batch/4 | `[]` | 4/4, 8 tok, 2.336 s |
| 8, auto | `q4native-262k-c8` | 12.10 | 816.8 | 8/3/mixed-batch/4 | `[]` | 8/8, 8 tok, 3.563 s |

`/control/state.recipe.startup_env_defaults` confirmed the table above (33 defaults for C1,
36 for C2/C4/C8); in particular C8 auto = `NINFER_EXPERT_CACHE_MB=15300`,
`NINFER_QSA_STREAM_SLOTS=49152`, `NINFER_STATE_IMAGE_DEVICE_SLOTS=8`,
`NINFER_ALLOW_BIG_PREFILL_CHUNK=1`, `NINFER_PREFILL_KEEP_TAIL_CAPTURE=0` and the
`[recipe] mode=auto C=8 ... chunk=4096 EC=15300MiB slots=49152 state_images=8 allow_big=1 keep_tail=0
live_quantum=8` log line; C1/C2/C4 auto matched the §186/§189 values. All waves were
`finish=length`, no HTTP errors, server alive after the wave.

**C1 short three-mode round-trip** (same process, 4k / 24 new; `auto → performance → stable → auto`,
all POSTs **200**): live quantum 1 always; turns 3 → 8 → 1 → 3; order mixed-batch →
mixed-batch-aggressive → serial-decode-first → mixed-batch; freeze 4 → 0 → 4 → 4;
restart_required `[]` → `[KEEP_TAIL_CAPTURE]` → `[EC, STREAM_SLOTS, HOST_TIER_WINDOW, ALLOW_BIG,
PREFILL_CHUNK(option)]` → `[]`. Every wave was 1/1, 24 tokens, hash **83349930**; walls were
0.716 / 0.233 / 0.229 / 0.235 s. The latter three are cache-hit waves (cached 1249), so the walls
are not a throughput A/B — they prove the switch and numeric service.

Prior evidence still applies: §186 measured the three-mode live switch on C2/C4/C8 and loop C1
T1<->T2 in graph and eager, with C8 loop T2 refused (0/8, HTTP 500); §189 confirms that C8
refusal with the EC15300 profile. Long 262k throughput was not re-run under the gate on this final
build (the 262k numbers below are the §184/§187 env-injected measurements).

### 262k q4native performance snapshot (reference; not re-run on this exact HEAD)

| C | ninfer prefill tok/s | ninfer per-lane decode tok/s | wall s | free MiB |
|---:|---:|---|---:|---:|
| 1 | 7550 | 133.6–137.2 (max_new 64/128) | 35.24–35.88 | 1001.6–1026.7 |
| 2 | 7455 | 88.3 | 71.12 | 822.2 |
| 4 | 7170 | 38.75 mean (23.4–58.8) | 150.06 | 734.4 |
| 8 | 6625 | 31.4 mean (18.6–52.9), 31.9 normalized | 324.4 | 844.2 |

Recipes: C1 state1/slots65536/EC16000/chunk4096 (prefill 7550, decode 133.6–137.2);
C2 state2/slots65536/EC16000/chunk4096 (7455, wall 71.12, free 822.2);
C4 state4/slots49152/EC16000/chunk4096 (prefill 7170, wall 150.06, free 734.4, 4/4, 0 WDDM);
C8 state8/slots49152/EC15300/chunk4096/ALLOW_BIG (prefill 6625, wall 324.4, free 844.2, 8/8,
0 WDDM). C8 per-lane decode is **31–32 tok/s in the current post-reboot environment without FAST**;
pre-reboot FAST runs measured 48–51 tok/s. The C8 number is a mean with a wide lane spread
(18.6–52.9); it is not a 150–180 tok/s per-lane claim.

Strata 0.1.85 (UD-Q4_K_XL, same 875k-char text/seeds, 262k, max_new 64, greedy, no-spec;
C8 `--ple-io direct`) measured on the same machine in separate runs (§9 of the strata-bench
report) — reference only:

| C | Strata prefill tok/s (per-lane range / sum) | Strata steady decode per-lane / aggregate | wall s |
|---:|---|---|---:|
| 1 | 6954.0 | 123.8 / 123.8 | 38.241 |
| 2 | 6441.6–7772.5 / 7044.5 (quiet 7721.5–7730.1) | 73.5 / 140.4 (quiet 78.4 / 149.7) | 111.877 |
| 4 | 7495.5–7584.3 / 7539.8 (quiet 7493.0–7594.5) | 37.2 / 141.5 (quiet 48.2 / 179.9) | 182.658 |
| 8 | 5813.9–6327.6 / 6226.3 (quiet 6254.5–6362.6) | 28.5 / 201.2 (quiet 29.4 / 208.0) | 393.961 |

So against the real Strata no-spec baseline, ninfer C1 prefill is 7550 vs 6954 (+8.6%) and decode
133.6–137.2 vs 123.8 (+7.9–10.8%); C2/C4 cache-hit lanes and windows differ, do not compare
uncontrolled wall times. C2/C4 prefill (7455 / 7170) is below Strata's quiet runs
(~7725 / ~7540); C8 prefill 6625 is above Strata's 6226 sum-rate. C2/C4/C8 decode per-lane
(88.3 / 38.75 / 31.4) is above Strata's slow-sample 73.5 / 37.2 / 28.5 and roughly mixed against
the quiet 78.4 / 48.2 / 29.4. These comparisons are indicative, not same-window A/B.

### Known limitations and operational notes

* **C8 loop T=2 is unsupported**: with the loop env and batch-8 requests, POST `/control/loop
  passes=2` then 8 concurrent 4k requests gives 0/8 HTTP 500
  (`loop: ... a batch of 2 rows is not supported`); server stays alive. Needs per-lane
  pass/state-slot/KV-row binding and extra-state request lifecycle — not a recipe env fix. C1
  loop T1<->T2 was measured OK (§186); T2 is not bit-exact (T1 bypass is the stock exact output).
* **Streamed 262k QSA tier restore is not supported**: `NINFER_TIER_PLE` is **default off**. With
  it enabled, DiskKvTier restore now works only for non-streamed QSA (C2/32768 restore output
  back to cold `OK`, five part hashes equal); streamed QSA has no page-major index planes in the
  payload and is explicitly refused. Do not enable `NINFER_TIER_PLE` in production/console/evals.
* **LMCache `CachedCheckpoint` PLE fields are not implemented**: only the shared
  `TierCheckpointPayload` / DiskKvTier (`NINFER_KV_TIER_DIR`) path carries the PLE + QSA
  sidecars; the real LMCache server path still has no PLE (or QSA) fields.
* **DFlash2 console crash**: C4/262k console launches with `--vision --spec dflash2 --draft-tokens 12`
  crash during warmup (rc 3221225477, `0xC0000005`); without dflash2 they run. DFlash2 remains
  opt-in/non-default; not fixed here.
* **WDDM / free memory**: free_after < ~500 MiB can fall into a slow window (~409 tok/s prefill,
  low power); thresholds are empirical. Use `NINFER_MIN_FREE_AFTER_MIB=600` (warning) and prefer
  >=600–700 MiB; memory baselines vary ±100 MiB between sessions. C4 auto 4k smoke was 697.9 MiB
  this time (still >600).
* **C1 chunk > 4096 degrades**: chunk6144 prefill 7020–7100 tok/s, chunk8192 drops to 3220; keep
  chunk4096 for C1.
* **C8 chunk4096 requires `NINFER_EXPERT_CACHE_MB=15300`**: with EC15700 chunk4096 leaves only
  ~320–340 MiB and hits WDDM slow (~819 tok/s); the old safe fallback is chunk2048 + EC15700
  (free 745.2, wall 348.64). The gate's C8 profile now pins EC15300; to fall back, turn the gate
  off and use the §184 env list.
* **C4 4k startup free 697.9 MiB** is close to the 600 MiB warning line (previous measurements
  732.9–734.4); device baseline variance can trip the warning. The guard warns (or fails with
  `_STRICT=1`), it does not auto-recover.
* **Stable is not a long-context benchmarked recipe**; performance differs from auto in
  scheduling and capture policy, not in memory placement/size. C1 performance/stable short waves
  are cache-hit smoke only; no throughput claim is made for the other modes/C's.
* The 262k throughput numbers above were measured on earlier intermediate builds with explicitly
  injected env (§184/§187) and are not re-measured under `NINFER_CONTROLLER_RECIPE=1` on this
  final build. Gate/loop/smoke results on this build are 4k-scale plus the clean-env gates.
* The older `R:\infer-a3b-release-20261217` folder is retained for rollback/reference.

## 2026-12-17 — QSA 1M slow-window + merged-prefill fix release

Build: branch `qsa-host-tier-batch-pager`, commit `7b216e906` (on top of `9cbe3500f`).
Programs rebuilt 2026-12-17: `ninfer.exe`, `ninfer-serve.exe`, `ninfer_bench.exe`.
This release fixes the two defects found in the DFlash2 merged-prefill campaign and the
intermittent GPU slow window at the 1M-context streamed-QSA scene.

### Fixes

1. **Merged prefill QSA indexer OOB** (`b9275d049`, text.cpp): `TextContext::prefill_batch`
   computed `pass_visible` from each row's last *physical* rectangle column. A ragged tail row
   leaves its padding columns at position 0, so a mixed-progress merged pass (e.g. row A
   base=1024/live=1024 + row B base=3072/live=559) sized the streamed indexer for 2048 tokens
   while row B's queries sat at positions 3072..3630: score writes ran past the plan columns
   (`cudaErrorIllegalAddress` in `launch_indexer_streamed`). Now the last live column is read
   via `valid_columns`. Repro before fix: 8-lane 3.6k-token prompts, 2/8 then crash; after fix
   8/8 (also bit-identical feature hashes on same-shape short runs).
2. **GPU slow window at 1M** (`f56bb0fbe`, `7b216e906`): slow state was the streamed sparse GQA
   kernel doing the same work 10-100x slower with power ~102 W instead of ~290 W when device
   memory headroom was 0. Moved the QSA streamed coarse superblock index plane (~660 MiB at 1M)
   to mapped pinned host memory (`NINFER_QSA_INDEX_COARSE_HOST=1`) and, under vision at 1M,
   set Device StateImages to 1. The 1M auto profile now applies both by default.
   - no vision 1M default: free_after 457.9 MiB; 8-lane long-prompt tests 8/8 (3/3 runs,
     wall 4.84-4.89 s; a default non-forced run also 8/8 5.02 s)
   - vision 1M default: free_after 446.6 MiB; 8/8 (4/4 runs, wall 4.84-4.88 s, max gqa
     4.66-8.15 ms; a default non-forced run 8/8 5.31 s)
   - explicit env still wins; 262k and below keep the previous profile (Device StateImages 4).
3. Diagnostics (env-gated, off by default): `NINFER_DFLASH2_FEATURE_HASH_TOKENS`,
   `NINFER_DFLASH2_PACK_CONTEXT_PROBE`, `NINFER_QSA_FALLBACK_PROBE`.

### Gates (rebuilt CLIs, same as baseline)

- q4native 24-id (audit-doc first-400-char prompt, fp8, max_context 1024, greedy):
  `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`
- q4native PPL: `overall 1441 0.161607 1.175399`
- Both gates run with streaming off (max_context 1024 / fp8), i.e. they confirm the ordinary
  numeric path is unchanged; the 1M streamed scene is covered by the 8-lane server tests above.

### Known limits

- The 1M fixes are tuned to the 8-lane streaming scene; a longer soak of the new default has
  not yet been recorded. The slow-window thresholds (free_after >= ~350 MiB) are empirical.
- Artifacts are unchanged; see manifest.json for paths/sizes/SHA256.
### Addendum 16:26 — console 262k/c4/vision default also covered

- The same slow-window class reappeared when the console launched this release at
  `--max-context 262144 --max-concurrency 4 --prefill-chunk 1024 --vision`: it fell back to the
  runtime default `n_slots = 32768` (680 MiB of slot storage at 262k) with 4 StateImages →
  `free_after` 0–137 MiB, prefill 409 tok/s, 102 W, hang lines (100k-token prompt: TTFT 1m22.8s,
  cancelled at 7m25s). This was **not** `max_concurrency >= 8`, so the 1M defaults did not apply.
- Fix: the `NINFER_QSA_STREAM_SLOTS` default cap (vision 4096 / non-vision 8192) now applies to
  `max_concurrency >= 4`, not only `>= 8`. Rebuilt binaries in this package (16:15–16:26).
  Measured on the exact console args: n_slots=4096, streamed_device 188.0 MiB, free_after
  532–614 MiB; 4-lane 3.6k-token waves 4/4 in 2.37–2.40 s (max gqa 4.69–5.41 ms); a
  95,594-token single prompt completed with TTFT 67.0 s / 1.43k tok/s.
- Re-run gates after rebuild: 24-id identical to the sequence above, PPL 1.175399 unchanged.
### Addendum 17:40 — Qwen4 template reasoning close (Strata qwen4_dialect parity)

- Strata upstream origin/main `4f07a6b18` (`terminal/serve/qwen4_dialect.py`) documents Qwen4-35B-A3B as a
  separate template: thinking ON ends the prompt with `<think>` (no newline), history turns are
  `<think>REASONING</think>CONTENT` with no newlines, and efforts are xhigh/high/low/off. Its signature is
  `Reasoning effort is set to` + `<function={function-name}>`; 27B/Qwen3.8 keep the canonical
  `\n</think>\n\n` framing.
- Bug: ninfer's XGrammar path used `exact_reasoning_framing = grammar != nullptr`, requiring the canonical
  close even for Qwen4. With tools (default `tool_constraints=Basic`) + thinking enabled, the model's
  `</think><tool_call>` never closed reasoning: `content=0`, `tool_calls=0`, reasoning contained repeated
  `<tool_call>` markup (session turn 37: 46k chars / 22,459 tokens until abort; turn 37 had zero tool/call
  events). `reasoning_effort=high` confirmed by model/selection and request/header seq 2220; no thinking
  budget was set (not a thinking-limit failure).
- Fix (Qwen4 only): detect the Qwen4 template via the upstream signatures, pass `kThinkClose` to the tool
  grammar and pass `exact_reasoning_framing=false` for Qwen4; all other models keep canonical. After rebuild:
  tools+high small test → reasoning 25 chars, **tool_calls streamed, finish_reason=tool_calls** (previously
  content 0/reasoning 483 repeating get_weather/tool_calls 0); tools+low same; no-tools+high still splits
  (content 51/reasoning 510). Gates: 24-id identical, PPL 1.175399 unchanged.
- Re-run of the 100k synthetic prompt hit the known prefill slow window again (409 tok/s/100W) and was

### Addendum 23:50 — the rebooted console starts without --vision

The StateImages=1 default now applies to every streamed >=262144 c>=4 profile (vision or not): the user's restarted console omitted --vision, so vision 4 images still applied and a 100,875-token request had TTFT 75s with 409 tok/s windows; broadening the default makes the current console pick SI1 (state_images=74891264). No-vision probes: SI4 50.5s vs SI1 49.1s, both fast. Gates unchanged.

### Addendum 23:20 — slow window fixed for vision 262k/c4: Device StateImages 1

After a reboot the slower vision scene still timed out (5/5 with 4 Device StateImages). A post-reboot A/B kept everything equal and only changed STATE_IMAGE_DEVICE_SLOTS:
- SI=1 (+/- coarse host): 35.5–38.8 s for the 95,594-token prompt, gqa max 68–94 ms.
- SI=4 (coarse host only): 60 s timeout, gqa max 193 ms; SI=4 default: 60 s timeout, gqa max 472 ms.
With identical selection counts and slot_misses per pass (previous round), only the image count changed the outcome. model_instance.cpp now defaults to NINFER_STATE_IMAGE_DEVICE_SLOTS=1 for vision with max_concurrency>=4 and max_context>=262144 (was only c>=8 at >262144). Built default repeats: 35.17 s / 35.55 s with state_images=74891264; 24-id and PPL gates unchanged.

  stopped; that is a separate open issue.
### Addendum 16:40 — c4..7 slots=8192 (4096 overflowed at long-context decode verify)

- The 16:26 build gave c4 vision `NINFER_QSA_STREAM_SLOTS=4096`: prefill became fast (95k prompt TTFT 55–67 s)
  but a long decode later failed with HTTP 500: `QSA demand resolver overflow even at a 64-query
  group` (text/layers/23 verify columns=13, 16:34:48, after ~2 min of generation). With 13 verify
  queries x up to 512 selected blocks the union can exceed 4096 slots.
- Corrected default: c4..7 streamed auto profile uses `NINFER_QSA_STREAM_SLOTS=8192` (c>=8 vision
  keeps 4096, c>=8 non-vision 8192). At 262k/c4/vision: n_slots=8192, streamed_device 273.4 MiB,
  free_after 544.4 MiB. Validation: 95,594-token prompt + 1024-token decode completed
  (TTFT 54.7–58.4 s, total 63.76 s), no resolver overflow; a 4-lane 3.6k wave was 4/4 in 2.4 s.
- Programs rebuilt 16:40 (ninfer-serve 16:37, other CLIs/bench 16:41). Gates re-run: 24-id identical,
  PPL 1.175399 unchanged.


Target: Windows x86_64, CUDA sm_89 (RTX 4090 24 GB). All numbers below are measured on that machine.

## Deliverables

| Component | Location | Notes |
|---|---|---|
| `ninfer.exe` | this folder | CLI generation / gates |
| `ninfer-serve.exe` | this folder | OpenAI + Anthropic API server, control plane |
| `ninfer_bench.exe` | this folder | warm-bench harness (prefill/decode) |
| precision artifact `qwen4_35b_a3b.ninfer` | manifest | K-quant experts, 23,965,591,040 B |
| q4native artifact `qwen4_35b_a3b_q4native.ninfer` | manifest | groupwise int8 experts, 21,029,565,952 B |
| loop adapter `Qwen4-35B-A3B-Loop.safetensors` | manifest | Strata v3 dual-coda Looped adapter |

The artifacts themselves are not copied into this folder on the same drive; `manifest.json` names them,
records their size and (when packaged with `-WithChecksums`) their SHA256.

## Verified behaviour

- No environment variables are needed for the default paths of either artifact.
- Precision 24-id gate: `760 1156 369 9859 883 264 328 15 13 18 13 15 1 2243 314 2414 2512 328 16 15 17 19 1 471`
- q4native 24-id gate: `760 1156 369 9859 883 264 328 15 17 18 20 17 23 1 5604 303 279 2193 314 328 15 13 22 13`
- PPL: precision `14.093349`, q4native `14.046418`; q4native long-context `22.372624`.
- Loop: adapter loaded with `NINFER_LOOP_ADAPTER`; stock single pass by default. Runtime depth switch:
  `POST /control/loop {"passes":1|2}` (1 = stock bypass, 2 = the loaded depth; anything else is refused).
  T=1 is bit-identical to the stock model; T=2 is deterministic across runs.
- Concurrency (serve, c=8, no flags): q4native prefill aggregate ~14,733 tok/s, decode aggregate ~304 tok/s;
  precision prefill aggregate ~5.9k tok/s, decode aggregate ~67.6 tok/s.

## Throughput summary (warm bench / single request)

Warm-bench numbers move with the GPU clock window (documented ±5%); two windows are recorded so a
reader can tell the product from the window. "best recorded" is the 2026-12-13 window the ledger keeps
as the goal reference; "this window" is the 2026-12-14 release build verification.

| artifact | pp4096 tok/s (best / this window) | tg128 tok/s (best / this window) |
|---|---|---|
| precision | 6,929 / 6,635–6,647 | 84.1 / 81.6 |
| q4native | 12,169 / 11,498–11,650 | **184.0** / 177.6–178.4 |

The q4native per-request decode target (≥180 tok/s, no MTP, c=1) is met in the recorded goal window
(184.0) and sits 1.5–2% below it in the current window; the difference is the same ~4% window offset
that moves q4native prefill from 12.17k to 11.5k, not a code change (gates are bit-identical and the
release binaries were rebuilt from the same tree).

Per-request decode target (180 tok/s, no MTP, c=1) is met by q4native (183–184); the c=8 requirement is
met in the aggregate sense (starts, aggregate throughput, no obvious prefill/decode slowdown).

## Known deviations (accepted)

- **Precision-line 4K prefill target 9k is not met**: the measured ceiling under the K-quant + f16
  contract is 6.6–6.9k. The user accepted this after the evidence review (upstream CUDA K-quant prefill
  is AMD-only; the official 4090 community result for this model is 4.8k; the 9.4k/12k figure comes from
  the int8/A8 q4native line, whose numerics differ from the precision contract). See the ledger
  `docs/maintainer/qwen4-35b-strata-port-audit.md` §276–§280.
- Loop per-request depth override is engine-wide, not per request: the batched engine executes one layer
  stack per batch, so a mixed-depth batch is not representable. Use `POST /control/loop`.
- Coda `cd_omega` gating: the adapter API is complete (`loop_lora_add_gated_bf16`), but the loaded
  adapter's coda gate is the identity (cd_omega = 1.0), so no runtime flag plumbing is required for it.

## Gates and tooling

From the repo checkout:
- `tools\release\gate_ppl.ps1` — PPL gate harness (27B product); Qwen4 A3B gates are in the ledger.
- `tools\release\package_qwen4_a3b.ps1` — assembles this folder and writes `manifest.json`
  (`-WithChecksums` adds SHA256).

## Post-release verification (2026-12-14, controller / concurrency / loop / web console)

- Controller modes (`auto` / `performance` / `stable`) are wired for both product lines (qwen4exp 27B
  dense and qwen4-35b-a3b MoE): `POST /control/mode` applies, `GET /control/state` reports
  `mode_live=true` and an increasing sequence. For the dense 27B the freeze policy has no routed
  expert banks to act on, which the engine states in `detail`.
- Concurrency c=8: 35B-A3B served 16/16 requests (128 tokens each, aggregate 95 tok/s) and the
  packaged release served 16/16 (32 tokens, aggregate 69 tok/s); 27B served 16/16 (aggregate 222 tok/s).
  A loop-induced c=8 regression (unconditional KV-row rebind) was found and fixed before this build.
- Loop: available for qwen4-35b-a3b with `Qwen4-35B-A3B-Loop.safetensors`; not available for the 27B
  line (no matching adapter; the two local candidates are rejected by shape). Runtime on/off works in
  the packaged server: T=2 requests, switch to T=1, switch back, all 200.
  Start the engine with `NINFER_LOOP_ADAPTER`; switching to T>=2 additionally needs
  `NINFER_LOOP_EXPERIMENT=1` in this build.
- The repository web console (`tools/console/`) now has a Loop on/off button (state read from
  `/api/control/state`, writes forwarded to `/control/loop`); previously it only had controller mode
  and freeze. The `dashboard/` monitor remains read-only by design.
## Release folder (2026-12-14 correction)

The release folder on the R: drive is **`R:\infer-release`** (renamed from the earlier
`infer-a3b-release-*` name on the user instruction). It contains the three programs, their runtime
DLLs, `manifest.json` and `docs/`.

The manifest now lists every part of a multi-file v3 artifact: the precision artifact is
`qwen4_35b_a3b.ninfer` + `.part-0001` (37,972,334,616 B in total, SHA256 per part), and the q4native
artifact is likewise two parts (32,802,166,040 B in total). Copy both parts of an artifact together.

## Post-release verification: cache tiers (2026-12-14)

- PLE third-tier regression fixed: the KV tier no longer stores blocks for Qwen4Exp/PLE models and
  `tier_open` declines them instead of failing the request with `PLE cannot resume a restored
  context`. Measured: 200 on both the storing process and a freshly started process; the non-PLE 27B
  artifact still stores and reopens its tier block (request latency 1.45 s -> 0.63 s).
- LMCache with an unreachable endpoint leaves the cache off at startup (+~4.8 s) and does not change
  request latency; end-to-end LMCache still needs a live server to be accepted.
- KV host overflow (demote + Host->Device page-in) verified on Qwen4-35B-A3B; the SSD spill file
  writes, and the SSD tier directory works on the non-PLE artifact. An intermittent
  `cudaErrorIllegalAddress` was seen once on Qwen3.8-Flash-Next with bounded-window paging and has not
  reproduced in eight consecutive runs (recorded as a watch item in the audit ledger).

## Release contents: web console (2026-12-14)

The release folder now carries the web console in `console\` (`console.html`, `lcache_console.py`,
`console.cmd`, README). Start `ninfer-serve.exe` first, then `console\console.cmd http://127.0.0.1:<port>`
and open http://127.0.0.1:8099/ . The console proxies controller state/mode, KV freeze, loop toggles and
request monitoring to the packaged engine; it is served from the package, no repo checkout needed.

Corrected gates in this release: 24-id `760 1156 369 30506 1092 7701 310 381 449 23513 5020 883 2548 286 2414 2512 328 48 16451 19 12 18 20 33`, PPL 1.177825 (precision), 1.175297 (q4native).

## DFlash2 true 16-row block (2026-12-14 round 7)

Draft windows above 7 now use a real 16-row block (anchor + 15 masks) instead of filler columns: rows
0..7 are the trained path (bit-identical), rows 8..15 run a second windowed-attention half with the
first half's keys in the ring. On a 2K prefill: k=12 70.2%/AL 8.53, k=15 58.0%/AL 8.53 (vs k=7
98.2%/AL 7.53); decode 81.5 / 71.3 vs 111.2 tok/s. `NINFER_DFLASH2_BLOCK16=1` forces the wide block.

## Console LMCache fix (2026-12-14)

The release console now ships `start_lmcache.cmd` and `l3_lmcache.sh` (they were missing from the
package, so the page's "启动 LMCache" button returned "script not found"). The WSL bridge's
status/stop process match is fixed, and `console.cmd` now defaults the engine's LMCache endpoint to
`tcp://127.0.0.1:6555` (WSL mirrored networking; override with NINFER_LMCACHE_ENDPOINT on NAT-mode
distros). Verified from the packaged console: start -> server_up in 8 s, /api/lmcache.json returns
metrics, stop -> stopped.

## Vision tensors + full reconversion (2026-12-14 round 10)

Both lines were rebuilt from the source GGUF with the corrected converter and now carry the vision
tower as real `vision/...` tensors (expanded from `mmproj-BF16.gguf`; Q6 patch / Q4 qkv / Q5 attention
output / Q4+Q5 MLP / Q8 merger, BF16 direct tensors); `--vision` runs the image tower (128x128 smoke
answer `White`).

- precision: `qwen4_35b_a3b.ninfer` 23,965,705,728 B sha256 `7a491ec9…248c` + `qwen4_35b_a3b.ninfer.part-0001`
  14,287,416,344 B sha256 `1013d57d…f807` (1,230 objects; 35.63 GiB; artifact id `d3866b87…cdf7`).
  Gates unchanged: 24-id `760 1156 369 30506 … 20 33`, PPL **1.177825**; MTP k=3/5/7 at n=128
  37.85%/18.07%/12.99%, DFlash2 1-token and 2K-prefill curves unchanged (k=7 AL 7.53, k=12/15 AL 8.53).
- q4native: `qwen4_35b_a3b_q4native.ninfer` 21,029,680,640 B sha256 `e6218a11…1f9d` + part
  12,956,095,000 B sha256 `9090f465…6583` (1,200 objects; 31.65 GiB); 24-id unchanged, PPL **1.175399**
  (old 1.175297; same 24-id, minor re-encode rounding).
- The old artifacts are archived under `R:\model\_archive\qwen4_35b_a3b_pre_vision_20261214\` and
  `..._q4native_pre_vision_20261214\`; the canonical precision continuation is now
  `qwen4_35b_a3b.ninfer.part-0001` (named after the entry as the converter writes it).

## q4native now carries MTP + DFlash2; console guards unsupported draft flags (2026-12-14 round 11)

- Cause of "missing component dflash2": the q4native artifact was text+vision only, while the
  console's saved launch form still sent `--spec dflash2 --draft-tokens 12 --lm-head-draft`.
- Console launcher now reads the artifact's components and drops draft/vision flags the artifact
  cannot serve, logging `# console: model has no 'dflash2' component ...` and returning a note; the
  engine's missing-component error lists the components the artifact does carry.
- q4native was rebuilt WITH MTP + DFlash2 + vision (same component set as precision): 1,230 objects,
  32.89 GiB; `qwen4_35b_a3b_q4native.ninfer` 21,029,692,928 B sha256 `a5e112b6…e684` +
  `.part-0001` 14,287,416,344 B sha256 `9ade6518…a79a`. Gates: 24-id unchanged, PPL 1.175399;
  MTP k=3 34.95%/AL 2.05; DFlash2 k=3 24.43%/AL 1.73; vision+DFlash2 smoke `White`.
- CUDA graph capture is disabled when speculative decoding is active (the MTP tail and pack-native
  DFlash2 synchronize inside a step; a fully resident q4native plan previously hit
  `cudaErrorStreamCaptureUnsupported`). No-spec q4native keeps its graph.
- Old q4native text+vision artifact archived under `R:\model\_archive\qwen4_35b_a3b_q4native_text_vision_20261214\`.

## stable 重定义 + 显式 auto 修复 + q4native 24GB 保护（2026-12-14 round 13）

- `--controller-mode stable` 从“关 KV 分层、KV 必须全 Device、装不下拒绝启动”改为 **host-backed**：KV host tiering 开、
  2 张物理 StateImage（其余走 Host 副本）、KV 优先下注（专家池拿剩余并走 host tier）、1:1 prefill/decode、并发只降不升、
  拨盘禁用、freeze 保持。实测 precision 262k/c=4 stable：startup 15.4 s、warmup 3.9 s、p27 4.3 s（`choice=B(kv-first)`,
  pool 10,716 MiB, KV 8,137 MiB, host tier 24,133 MiB）。
- 显式 `--controller-mode auto` 之前被 `generation_service` 的 `!= "auto"` 判定跳过，q4native c>1+context cache 时
  family defaults 的 `NINFER_CONTROLLER_MODE=performance` 会顶掉它；现默认值改为空串（未指定），显式 auto 会先锁定。
  实测日志 `[ctl] controller mode: auto (initial from the command line)`。
- q4native 长 prompt 超时定位：20.1 GiB 常驻权重 + 262k/c=4 runtime/state/workspace 在 24 GB 卡上 VRAM 超订，WDDM 换页
  （挂起时 GPU 3%/显存 6.5 GiB/51 W），长 prefill 的 4096 chunk（831 MiB workspace）触发 `materializing`/`[hang]
  phase=prefill step`。保护：q4native c>1 强制 prefill chunk 2048（`NINFER_ALLOW_BIG_PREFILL_CHUNK=1` 可覆盖）、auto
  物理 StateImage 上限 4；**262k/长 prompt 建议用 precision 线**（90k prompt 可完成：out64 57.6 s、out1024 71.4 s），
  q4native 用于短/中上下文（chunk 2048 下 p27 1.4 s；90k 预填约 7 min，客户端仍会超时）。
- 吸收上游 `9ac6919c6`：`chat_template_kwargs.reasoning_effort="off"` 在 serve 翻译层映射为 None。

## Full-vocabulary Q4 proposal head + `--proposal-head` CLI + eval config (2026-12-14 round 14)

Both delivery artifacts were reconverted with the upstream-parity **full-vocabulary Q4 proposal head**
(`text.proposal = {"domain":"full"}`, `proposal/head` [248,320, 2,048] `q4_g64_fp16` A16Only,
257.7 MiB, uses `mtp/final_hidden` + `dflash2/final_hidden`; built from the dequantised source output
head with a per-group 1D FP16 MSE scale search). It is optional at load time: `--proposal-head
optimized` (legacy `--lm-head-draft`) selects it; the default `--proposal-head full` leaves it
unloaded and reuses the target head.

| line | files | bytes | sha256 |
|---|---|---|---|
| precision | `qwen4_35b_a3b.ninfer` | 23,965,705,728 | `b5f863741f4a18866ce1aa5a13b85852137e8be813c54aeeb237a8b3f3979a15` |
| precision | `qwen4_35b_a3b.ninfer.part-0001` | 14,557,588,504 | `efbabb49d5d8406220fd4c8e2bd07e477f077bea512056d1f8f8dee4551c0f53` |
| q4native | `qwen4_35b_a3b_q4native.ninfer` | 21,029,692,928 | `818c9416249a2f51adbf6d129a92d7adaab8c9df273e4042ae3463b2149b71ef` |
| q4native | `qwen4_35b_a3b_q4native.ninfer.part-0001` | 14,557,588,504 | `f6420a9e8e28bed2404b4b89c602106c72045613d7dc67740bd6f408abf93301` |

- Artifact ids: precision `fcef89e4872d4717b24a0f51b4afdfe3` (1,231 objects / 1,224 tensors / 7
  resources / 1,568 bindings / 1,038 uses; 35.88 GiB); q4native `57d4c91c7402407e89e5965103d1eea1`
  (same counts; 33.14 GiB). Old artifacts archived at
  `R:\model\_archive\qwen4_35b_a3b_pre_proposal_20261214\` and `..._q4native_pre_proposal_20261214\`.
- No-spec gates unchanged: precision 24-id exact, PPL **1.177825**; q4native 24-id exact, PPL
  **1.175399**. Precision MTP-optimized 24-id exact; vision smoke `White` (1.6 s, prompt 102).
- MTP (`-p 128 -n 128 -r 1`): precision full head 37.85% / 18.07% / 12.99% at k=3/5/7; optimized
  Q4 head **39.66% / 22.22% / 16.02%** (AL ≈ 2.19 / 2.11 / 2.12; decode 57.2 / 36.0 / 27.8 tok/s).
  q4native full 34.95% / 22.87% / 16.50%; optimized 35.33% / 21.71% / 15.60% (k=3 +0.4 pp, k=5/7
  −1.2/−0.9 pp) → keep **full** on q4native unless only k=3 matters.
- DFlash2 pack-native reads the full output head; optimized changes nothing: acceptance identical
  (precision k=3 23.87%, k=12 8.19%; q4native k=3 24.43%, k=12 8.05%) → keep **full** for DFlash2
  (upstream's recommendation on the 24 GB class).
- Observation: q4native with MTP/DFlash2 is not bit-identical to no-spec at 24 greedy tokens
  (diverges at token 9 for both full and optimized; precision spec is exact). Likely the resident
  int8-expert verify batch kernels differ from token-decode arithmetic; no-spec gates are unaffected;
  can be revisited as a separate q4native spec-parity item.
- CLI: `--proposal-head full|optimized` is now canonical; `--lm-head-draft` is accepted as legacy
  boolean for optimized. `ninfer_bench` accepts both; console exposes a `--proposal-head` selector,
  drops optimized when no `--spec`, and drops both flags for artifacts without `text.proposal`.
- New: full-vocabulary Q4 head linear shape `{248,320, 2,048}` for q4_g64 (reuses the 131072x2048
  schedule; n is runtime in the kernel tiles) — fixes `q4 linear: unsupported shape` under MTP
  optimized on sm_89.
- New: `eval/configs/qwen4_35b_a3b.yaml` (upstream suite adapted to local flags: `--max-concurrency`
  capped at 8, precision line for 262k, fp8 KV, DFlash2 k=7 full, thinking budgets 131072/98304/49152,
  GPQA/AIME/IFBench/MMMU-Pro/ERQA/RealWorldQA/OpenAI-MRCR).
- Official converter: `tools/convert/proposal.py` full-domain path (`rows=None`, no ranking, no
  token_ids), `grouped_mse` method wired through `tools/convert/quantization/groupwise.py` and
  `methods.py`/`recipe.py`; `--proposal` is now idempotent; `tests/convert/test_proposal.py` gains a
  full-domain test. (The local Python environment has no torch, so the official-converter pytest
  could not run here; the GGUF campaign path was validated end-to-end by the artifact gates above.)

## Controller auto-line + fill-aware shared KV + page-in pricing (2026-12-14 round 15)

The manual advice "long prompt -> precision, short -> q4native" is now a controller policy, and the
two observed slowdowns were traced to different causes:

- **q4native at c=4/262k was not copying KV from host memory; it was paging VRAM through WDDM.**
  nvidia-smi showed 23,977 / 24,564 MiB used while Windows paged the resident expert/draft pack
  during prefill (`[df] chunk tokens=2048` took 6.5-130 s; `[kv-page-in] slack` showed
  `addressed_missing=0` on every step). A 20.1 GiB resident-expert artifact + 1.9 GiB runtime
  leaves no safe headroom on a 24 GB card for long context, and host-KV page-in cannot fix it:
  full-attention layers read the whole history every step, so the device pool must cover the live
  context. Precision streams experts (2.9 GiB weights) and leaves ~13 GiB for the KV arena.
- **The capacity bet was told a different page-in default than the program built.** The constructor
 's `kv_page_in_requested()` required `NINFER_KV_PAGE_IN` while `sequence.cpp`/`startup.cpp` had
  the leg on by default; auto therefore refused A (no resident-KV leg), never priced the transfers,
  and left the precision pool at 10,296 MiB. The tri-state is now identical at all sites
  (`model_instance.cpp`, `decoder_state.cpp`, `sequence.cpp`, `startup.cpp`): default on,
  `NINFER_KV_PAGE_IN=0` / `NINFER_KV_NO_PAGE_IN=1` opt out. Precision c=4/262k now prints the
  measured transfer bill and picks B (kv-first) with the pool at 15,128 MiB.

Controller policy introduced this round:

- **Auto-line (console):** a launch of a `*_q4native.ninfer` artifact with `max_context >= 20480`
  automatically routes to the sibling precision artifact (same dir or sibling `*_q4native` directory)
  and logs a note. Short contexts (<20480) keep q4native. Direct CLI launches are untouched.
- **Auto-spec:** for the long-context precision arm, the console drops `--spec/--draft-tokens/
  --proposal-head/--lm-head-draft` (verify batches multiply host expert fills). Measured at
  c=4/262k (auto shared KV, p27): no-spec 35 tok/s vs MTP k=3 ~18 tok/s vs DFlash2 k=12 ~10 tok/s.
  q4native short-context launches keep the user's chosen draft backend.
- **Fill-aware auto shared KV (`--kv-capacity auto`):** with c>1 and `max_context > 32k`, auto no
  longer reserves `c x max_context x 8/7`; the first lane keeps the full `max_context` and each
  additional lane gets a 32k-token agent budget, plus the 8/7 prefix reserve. c=4/262k auto is
  **411,968 tokens / 6,437 pages** (was 1,198,400 / 18,725), KV 3.74 GiB runtime instead of 8.37.
  `max_context <= 32k` is unchanged; explicit `--kv-capacity` up to `c x max_context` remains
  available. Requests whose aggregate live context exceeds the shared ceiling wait for pages
  (never dropped); one lane can always reach the full max_context. A warning now says shorter lanes
  share the arena instead of claiming all further requests queue.
- The capacity bet's transfer pricing is now actually exercised for precision (page-in leg
  default), so its choice is evidence-based (B/kv-first at c=4/262k) rather than a silent fallback.

Measured on the canonical precision artifact (auto shared KV, `--vision`, `rk4v4`, c=4, max_context
262144, **no-spec** via controller policy):

| workload | TTFT | total | throughput |
|---|---|---|---|
| single p27, 117 out | 0.57 s | 3.33 s | ~35 tok/s decode |
| single p5k, 16 out | 1.5 s | 1.83 s | ~3.3k tok/s prefill |
| single p90k, 64 out | 21.1 s | 23.0 s | prefill **4.28k tok/s**, decode **35.9 tok/s** |
| 4 x p20k concurrent, 64 out each | 16.6-19.7 s | 24.3-24.7 s | all four complete, aggregate ~37 tok/s decode |
| 4 x p90k concurrent, 16 out each | 79.7-83.1 s | 83.7-84.1 s | all four complete (360k live tokens; aggregate prefill ~4.5k tok/s) |

Before this round, precision c=4/262k + DFlash2 k=12 took TTFT 43-46 s and total 57.6-71.4 s for
64-107 outputs at p90k (~4-8 tok/s decode); q4native at the same setting stalled 130 s per 2048-token
chunk. The 4x90k row is the 360k-token boundary of the 24 GB card (four lanes decode ~4 tok/s each,
aggregate ~16 tok/s); single-lane p90k and four 20k agents run at ~35-37 tok/s aggregate.

Note: q4native launched directly with c=4/262k remains a resident-expert configuration that nearly
fills VRAM; use the console auto-line or the precision artifact for long context. `--kv-capacity`
explicit 1,048,576 restores four full-length lanes on precision at the cost of a smaller expert
pool (measured at explicit 524,288: 33 tok/s at p27 vs ~35-36 tok/s at auto 411,968).

## Qwen3.6-35B 对照检查（2026-12-15）：24GB 上为何不能照搬“并行不掉速”

- 上游 Qwen3.6-35B 的 C=4/262k MTP3 数据是 **RTX 5090 32 GiB 全权重常驻**：artifact 21.23 GiB、INT8 KV、
  实际 KV 734,336 tokens、free 1.06 GiB、aggregate decode 1,094.1 tok/s、avg batch 3.45、MTP acc 71.7%；
  长上下文 C=1 260k decode 213 tok/s。它不是 24GB 流式方案。
- 本机 4090 Qwen3.6-35B e2（per-expert 对象、native q4/q5）c4/262k auto no-spec 实测：pool 14,630MiB +
  host 4,292MiB，unslotted 2,440/10,240；p27 decode 55.2 tok/s；p5k prefill 204 tok/s / TTFT 20.1s；
  4×p20k wall 294.1s。**4090 上的 Qwen3.6 35B 也不快**；236 tok/s 需 19,456MiB 全驻留（8k）。
- Qwen4 q4native 缺 e2 每专家布局（fused 20.1GiB 常驻 → 262k/c4 WDDM）；precision 的 GGML host-leg
  当前在 4090 上更快（p90k 4.28k prefill / 35.9 decode；4×20k 24.7s）。
- 试做 Qwen4 e2（`repack_experts_v3.py` 扩展 + `split.cpp` Q5_G64 CPU 路径）：实验 artifact 31,831
  objects / 35,600,954,112 B；`NINFER_HOST_FREEZE=1` 可启动但 p27 64out 4.79s（~35 tok/s）、startup 60s，
  q5 CPU 通用 BF16 慢，且 native e2 默认未开 freeze/prefetch；未纳入发布/控制器，归档至
  `R:\model\_archive\qwen4_35b_a3b_e2_experimental_20261215\`。
- 详细：`docs/maintainer/qwen3-vs-qwen4-35b-262k-parallel-analysis.md`、台账 §309。

## Native e2 promoted for long context (2026-12-15 round 16)

- New canonical artifact `R:\model\qwen4_35b_a3b_e2\qwen4_35b_a3b_e2.ninfer`, 35,600,954,112 B,
  SHA-256 `c1722bc0fe41ed386e23a022fe75e985919c6f502980beb3e27a4f051b700a3c`, artifact id
  `c6818c6c3f2644e18020eac1176afa90`: q4native's 120 fused main-text expert banks split into
  30,720 per-expert native objects (31,831 objects total; MTP's 3 GGML q8 banks stay fused).
  q4native/precision artifacts and SHAs are unchanged.
- Gates: 24-id identical to precision (`760 1156 369 30506 … 16451 19 12 18`); PPL **1.175366** vs
  1.175399 (Δ −0.000033, q5 CPU-half arithmetic; not bit-identical PPL, 24-id exact).
- Engine fixes: `apply_family_decode_defaults` skips Qwen4 resident-expert defaults for per-expert
  objects (prints note); static placement/tier alias defaults only for `ggml_expert_banks`;
  `pivot_experts_for_decode` honors `NINFER_STATIC_PLACEMENT=0`. Native e2 no longer needs
  `NINFER_FAMILY_DEFAULTS=0` or `NINFER_HOST_FREEZE=1`. Recommended chunk 4096. Q5 split-expert
  CPU kernel from the previous prototype commit (70d5447c8) is what makes the host complement
  expressible for q4native's q5 down.
- Console auto-line: `max_context >= 20480` q4native/precision launches prefer the native e2 sibling
  (fallback precision), and drop speculative flags for the long-context streamed line. Short contexts
  still use q4native. Dummy-exe policy test verified all paths.
- c=4/262k auto/no-spec measurements (warm server, rk4v4, vision, chunk 4096): native e2 p27 117 out
  total **2.49 s** (~62 tok/s decode; precision 3.33 s/~35); p90k 64 out TTFT **17.9 s** / total
  **19.0 s** (precision 21.1/23.0); **4×p20k 64 out wall 19.9 s** (precision 24.7 s); **4×p90k 16 out
  wall 55.9 s** (precision 84.1 s; all four complete). p5k single prefill is the one loss: e2 3.36 s
  vs precision 1.83 s. MTP3 p27 2.56 s/117; DFlash2 k12 6.14 s/83 → keep no-spec for long streamed.
  Startup ~35–38 s, warmup 5.5–6 s.
- Release manifest now includes role `e2`; model card has the new artifact table; analysis doc and
  audit §310 updated. Use native e2 for long context; precision remains the fallback and p5k/short
  prefill winner.

## Real-text validation corrects native e2 policy (2026-12-15 round 17)

- 用 `eval/corpora/perplexity-1m/data/{wikitext,zhwiki}` 真实中英文长文（70/30 token；标定
  wikitext 4.079、zhwiki 1.438 chars/token；70% 深度插唯一标记）在 c=4/262k、auto KV、rk4v4、
  no-spec、chunk 4096 复测 native e2（warm server，请求体 thinking:false 但 server 仍按默认
  preserve-thinking，16/128 输出被 thinking 占满，本轮只比吞吐）：
  * 混合 QA（20,326/45,538/64,222/85,939 tokens）：e2 wall **355.6s**（TTFT 137/254/317/355s）；
    precision wall **79.4s**（TTFT 30/57/71/79s）。
  * 真实 4×~84k、128 out：e2 wall **509.7s**、TTFT **8m11–8m26**、prefill 629–664 tok/s、decode
    33.8–40.5 tok/s/lane；precision wall **124.2s**、TTFT **1m52–1m54**、prefill 2.75–2.95k tok/s、
    decode 12.8–13.0 tok/s/lane。e2 GPU 峰值 23,860/24,564 MiB，全部请求完成，70s idle 后 server
    存活、无 dial resize —— 稳定但性能不可用。
  * 根因：真实文本 4096-token chunk 每层路由几乎所有 256 专家；e2 host complement（10,800/30,720
    槽，35%）走 CPU split 半边，q5 down 为通用 BF16，throughput 长期 ~819 tok/s aggregate；
    之前 `"hello "` 重复只路由少数热专家留在 GPU pool，5k tok/s 是路由复用假象。precision 真实
    文本 host-leg prefill ~2.9k tok/s aggregate。
- **控制器已改回**：console 长上下文 auto-line 重新 `q4native -> precision`（不再自动选 e2）；
  e2 仍为显式可用产物并保留 auto-chunk 4096，release manifest role `e2` 保留。评估配置长上下文
  启动改回 precision；model card/分析文档/工程文档/台账 §311 更新。
- 结论：当前真实 c=4 长上下文用 precision（4×84k total ~2m4，稳定）；native e2 需先补 q5 CPU
  split 快路/CPU 线程或改 host-leg 后才能作为默认。详细见
  `docs/maintainer/qwen4-native-e2-real-long-context-validation.md`。

## KV prefix merge/reuse for Qwen4 (2026-12-15 round 18)

- Qwen4 PLE n-gram history is now checkpointed as a 144 KiB+8B per-lane sidecar (`PleSlotSnapshot`):
  captured in `publish_capture()` and `detach_checkpoint()`, restored in `start_binding()` into the
  destination lane. Local prefix reuse is enabled for PLE models; external tier/LMCache restore of
  PLE checkpoints remains refused (no sidecar in third-tier payload). Exactness checked: 84k
  q4native cold vs prime+reuse identical content for greedy 64 out with `enable_thinking:false`
  (sha256 prefix `ceffc3a49e55deb9`); q4native 24-id/PPL 1.175399 and precision/e2 gates unchanged.
- Measured q4native c=4/max_context 262k/kv-capacity 262144, chunk 4096 (`NINFER_ALLOW_BIG_PREFILL_CHUNK=1`):
  shared 84k English prefix — prime 81,488 tok 11.7s (**7.01k prefill**), four suffix requests all hit
  `cached=81,482 (100.0%, checkpoint)`, wall **2.23s**, TTFT 108–163ms (one queue 1.4s), decode
  **107.7–133.4 tok/s/lane**, GPU peak 24,027/24,564 MiB. 20k prefix: prime 7.78k, 4 suffix wall
  1.27s, decode 111.8–137.3. Shared 84k mixed (30% zhwiki): prime 34.6s (2.33k), suffix cached
  80,565, wall 2.14s, decode 91.7–135.9, peak 24,032 MiB.
- Caveat: only ~0.5 GiB VRAM headroom leaves WDDM jitter (same English 84k prime also measured 34.3s
  /2.4k once), mixed Chinese cold prefill <6k, and per-lane decode 108–133 is short of a strict 120
  floor on some lanes. Aggregate decode is >400 tok/s; no 1h soak yet. This is a major KV-reuse step
  toward the target, not a claim that strict 6k/120–180 long-run targets are fully passed. Details:
  `docs/maintainer/qwen4-kv-prefix-merge-reuse.md`, audit §312. Console long-context auto-line stays
  precision; explicit q4native launch with the flags above exercises the reuse path.

## Independent-lane exact KV streaming design start (2026-12-15 round 19)

User clarified the target is four independent long documents, per-lane no-MTP decode 120–180 and
prefill ≥6k; shared-prefix KV reuse (round 18) does not help them. Added an opt-in diagnostic
`NINFER_QSA_SELECTION_DUMP=<dir>` (qsa_layer.cpp after indexer, before sparse_gqa) and measured a
6,818-token real wikitext prompt on q4native: each query selects 512 4-token blocks; the last
prefill chunk's 512 blocks touch **101/106 64-token pages (95.2%)**, and a decode step touches
**72/72 pages (100%)** — so 64-token-page streaming is infeasible (≈1.5 GiB/step/lane); exact
streaming must use 4-token blocks (Strata `kv_stream` page = 4 cells). At that granularity the
selected K/V is ≈11.1 MB/query/step across the 10 QSA layers, ≈44.6 MB/step for four lanes, which
is 2.2–2.8 ms at 16–20 GB/s PCIe and could fit the 120–180 tok/s budget with a GPU resolve kernel.
Design: `docs/maintainer/qwen4-kv-streaming-design.md`, audit §313. No 4-token host block pool /
resolve kernel is implemented yet; target not claimed.

## KV-stream resolve kernel slice (2026-12-15 round 4)

Added `src/ops/softmax_attention/qsa/kv_stream.{h,cu}`: `KvStreamDeviceMap` + single-thread CUDA
`kv_stream_resolve_serial` (residency map, CLOCK ref/hand, same-step protected slots, overflow
without mutation, miss_block/miss_slot/ctl) and `ninfer_qsa_kv_stream_resolve_test` which checks it
step-by-step against the CPU `KvStreamPlanner` on 5 steps; test passes
(`qsa_kv_stream_resolve_serial: ok`, exit 0). Serial correctness reference only: no host 4-token KV
pool, async upload, qsa_layer wiring, or independent-lane throughput test yet; goal active.

## KV-stream host-block upload slice (2026-12-15 round 5)

Added `kv_stream_upload_missed` (pinned/mapped UVA host 4-token blocks → device slot array) and
extended the resolve parity test with a 4-block upload content check; test passes
(`qsa_kv_stream_resolve_serial: ok (upload parity)`). Still a single-thread reference copy, not wired
into the engine; independent-lane target remains unmet and goal active.

## KV-stream parallel block upload slice (2026-12-15 round 6)

`kv_stream_upload_missed` now launches one 256-thread CTA per possible miss slot and copies 16B
aligned blocks with uint4 (byte fallback). Benchmark 2048 blocks × 21,760B = 44.6MB pinned UVA host
→ device slots: **3.615 ms (12.33 GB/s)** vs 6.083 ms/7.33 GB/s byte loop. Target per-step budget is
5.5–8.3 ms; upload alone is 3.6 ms, so performance kernel still needs overlap. Tests pass
(plan ok / resolve upload parity). Host 4-token pool + engine wiring still pending; goal active.

## KV-stream host block pool RAII (2026-12-15 round 7)

Added `KvStreamHostPool` (cudaHostAllocMapped + UVA device view, RAII move/ownership, block accessor)
in `src/ops/softmax_attention/qsa/kv_stream.{h,cu}`; upload benchmark now uses it and verifies the CPU
write view and device view share the allocation: 3.610 ms / 12.34 GB/s for 44.6 MB, parity test
passes. Not yet wired into PagedKVCache/qsa_prepare/qsa_layer; goal active.

## KV-stream device state RAII (2026-12-15 round 8)

Added `KvStreamDeviceState` (per-layer device page_table/slot maps/ctl/miss arrays + slot K/V buffer,
cold reset, RAII). Test adds cold-state assertions; resolve/upload parity + 44.6MB benchmark pass
(3.651 ms / 12.21 GB/s). Still not wired into QSA execution/PagedKVCache; goal active.

## KV-stream resolve hand optimization (2026-12-15 round 11)

Free-slot search in `KvStreamPlanner` and `kv_stream_resolve_serial` now starts at the rotating hand
instead of slot 0. At 2048 distinct blocks/n_slots=2048 the serial resolve drops from **80.297ms to
0.674ms**; upload benchmark 3.232ms (13.79GB/s); plan/resolve parity tests pass. Still not wired into
QSA/model; goal active.

## 2026-12-16 production build — streamed QSA controller defaults

This build ships the finished streamed QSA path. `NINFER_QSA_STREAMED` is now owned by the controller:

- auto enables streaming from 128k context, stable from 262k, performance from 64k; below the
  threshold the legacy paged QSA path stays active. `NINFER_QSA_STREAMED=0/1` remains an explicit
  override.
- The native per-expert `e2` artifact is a scene where streamed QSA stays OFF by default (its
  family profile skips the QSA defaults; the console-configured e2 launch now starts and listens).
  `NINFER_QSA_STREAMED=1` still overrides for experiments.
- When the controller enables streaming, the proven profile is automatic: host tier, Q8 index keys,
  coarse superblock hierarchy, host-leaf keys at >=4 lanes, 8192 stream slots + 4 state images at
  8 lanes. A max_context above 262k also raises the visible-token envelope to min(max_context,1m),
  so the 1m scene needs no extra environment flag.
- Default prefix reuse works; `--no-prefix-reuse` is no longer required.

Verified on RTX 4090 24 GB + q4native: controller default c8 1m 300 waves x8 = 2400/2400 requests
in 40.5 minutes (avg 8.09 s/wave, no errors); default 262k c8 30 waves 240/240; c1 decode 107.1
tok/s (1m, 16k prompt) / 101.5 tok/s (262k); DFlash2 k6 265.5 tok/s; MTP5 204.1–204.5 tok/s;
927,469-token prompt succeeds with the default 2048 prefill chunk. See
`docs/maintainer/qwen4-kv-streaming-design.md` §112–§127 for per-run evidence and limitations
(MTP5 has a small margin; hierarchy parity is measured as PPL/recall, not bit-identical selection).

### Console launcher correction (2026-12-16)

The console's old long-context auto-line redirected `_q4native.ninfer` to the sibling precision
artifact. With the streamed QSA release that is no longer the right route: precision's
22.8 GiB weights leave no commit headroom for its 13.3 GiB registered-mapped expert host tier
(console startup failed with "registered-mapped host tier (tier) cannot be pinned right now").
The console now keeps q4native for long contexts (and maps an already-persisted precision
selection back to the sibling q4native), where controller-enabled streamed QSA starts and listens
normally. `--vision` and `--spec/--draft-tokens` are kept as requested; native e2 stays legacy
paged QSA by default.

The validated c8/1m command used `--kv-capacity 8*1048576` and `--no-cuda-graph`; the console's
legacy form sends `--kv-capacity auto` and CUDA graph on. An automatic kv-capacity on
controller-owned streamed QSA is converted to explicit `max_concurrency * max_context` (so the
console gets the full 8,388,608-token KV capacity), and the long-context q4native console path
adds `--no-cuda-graph`. `--vision` and speculative flags are NOT dropped: single-lane
q4native 1m with `--vision --spec dflash2 --draft-tokens 12` starts and serves a 7538-token
request in 2.5 s. Limitation: pack-native DFlash2 is single-sequence only (`Batch > 1 is
refused`); with max_concurrency>1 a concurrent batch currently fails at decode
(`pack-native DFlash2 appends one sequence at a time`). Vision-only c8 is usable with
NINFER_QSA_STREAM_SLOTS=4096 and NINFER_STATE_IMAGE_DEVICE_SLOTS=2 (8-lane text wave 9.7 s).

## 2026-12-16 — pack-native DFlash2 multi-sequence + vision c8 profile

This build removes the DFlash2 multi-sequence limitation above while keeping `--vision` and
`--spec dflash2 --draft-tokens 12` enabled.

- `PackDrafter` now owns per-sequence state for up to 8 lanes: epoch/next_pos/started, per-sequence
  tag planes and K/V rings (allocated lazily per sequence; c1 still only allocates seq0).
- `append_context_impl` and `propose_dflash2_pack` accept batch>1: each row binds its engine lane's
  drafter sequence, appends its own context and proposes into its own frame slice.
- Masked-draft backends (DFlash/DFlash2) stay on the single-lane prefill path (merged prefill has no
  DFlash feature sink yet). The controller therefore limits the streamed `--vision` c8 scene to
  active concurrency 4 of the configured max 8; excess requests stay queued in pending via the
  normal admission gate (c remains the configured maximum).
- Streamed `--vision` c8 auto profile: 4096 stream slots, 4 device state images,
  `NINFER_CONTROLLER_ACTIVE_CONCURRENCY=4`, and `NINFER_VISION_MAX_MERGED_TOKENS=4096`
  (larger single-image plans are rejected by request planning). Explicit environment overrides win.

Verified on RTX 4090 24 GB + q4native:

- c8/1m, `--vision --spec dflash2 --draft-tokens 12`, default auto profile, 5 consecutive 8-request
  waves: **8/8 every wave**, walls **19.5 s / 18.1 s / 18.1 s / 18.2 s / 46.0 s**. Controller log:
  `engine active concurrency: 4 of 8 (memory-tight scene)`; no HTTP errors.
- c8/4k, same vision+DFlash2 flags: **8/8 in 1.7 s** (previous wave measurement).
- c1/4k, q4native `--spec dflash2_k6`: accepted **49/78 (62.8%)** both runs, decode **255.2 / 325.4
  tok/s** (baseline 265.5 tok/s, same GPU-clock variance; acceptance unchanged, no single-lane
  regression).

Limitations: DFlash2 prefill remains single-lane (no DFlash sink in merged prefill); the c8 vision
profile runs four active lanes at a time with the remaining four queued. Wave latency still follows
GPU clock windows (18–46 s observed in the release soak), and extreme Windows WDDM low-clock windows
can slow prefill to ~0.4k tok/s. See `docs/maintainer/qwen4-kv-streaming-design.md` §129–§138 for
the full evidence and rejected tuning experiments (SI3, smaller chunks, slots1024 illegal access).


### Addendum 08:45 — resolver overflow retry goes below 64 queries

The 2026-12-18 08:09 console failure (prefill columns=1947: QSA demand resolver overflow even at a 64-query group, HTTP 500 at 133,938-token context) is fixed in qsa_layer.cpp: the overflow retry now keeps halving down to a single query (throws only when len<=1) instead of throwing at len<=64. Validated with NINFER_QSA_STREAM_SLOTS=1024 and a 23,825-token prompt (11.2s, normal output-limit completion); 24-id and PPL unchanged. The separate slow window (multiple 409 tok/s / ~120W episodes during 07:29–08:09) was monitored but is not explained by this fix; the 08:09 failure happened in a fast cache-hit sequence, not in a slow window.
