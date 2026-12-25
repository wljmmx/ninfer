# task143 — short-prompt v1 fallback, meaningful prefill merge, and hash-drift root boundary

Date: 2026-12-26. Source: `38282a071` (v1 fallback policy) + `2a9947add` (prefill merge).
Live after this release: default-on, graphs ON, LMCache v2/old-v1 readable, state image base4/active8.

## 1. Old v1 fallback first-hit TTFT (P1)

- 新进程旧 v1 309-token prompt 仍 must read compatibility data once, but short prompts no longer
  wait for a 299MB whole-object fallback:
  - prefetch observer reports v1 fallback begun/bytes; admission compares v1 fallback byte cost
    at ~60MiB/s with prompt cold-prefill time (`NINFER_QUEUE_PREFILL_RATE`, default1200 tok/s);
  - 309/2k token prompt skips waiting and goes straight to cold prefill; 16k+ prefixes still
    wait for v1 fallback;
  - abandoned prefetch continues in the background; fetch completes and the v1→v2 migration
    (and fill) still runs, so later requests use local/v2;
  - submit is lazy: no external prefetch until first admission sees no local candidate.
- Host tests: skip/wait policy, background finalize without import, no second fetch/fill.
- Live before this code (task142): old309 prompt req1 v1 fallback 5.4s, req2 local120ms,
  req3 96.3ms. After v2 migration already present in LMCache, P1 live req1 v2 primary hit
  ~1.3s (142MB), req2 90.5ms, req3 91.0ms. A true v1-only short prompt now skips by policy
  (host-tested; the live307 prompt no longer exercised v1 because migration already existed).
- Tuning overrides: `NINFER_LMCACHE_V1_MBPS`; no feature opt-in gate.

## 2. Prefill merge under default tuned C4 (P1)

Before: only 7+7 tail merged (14 tokens =0.05% of 29,111); 295 rejects: lane_count238,
mid_capture54, capture_pending3; debug fit `queued≤1, lanes=0` always because it used
runnable-filtered prefill_slots while advance_prefill_batch used all lanes.

Fixes (commit `2a9947add`):
- fit/candidate counts use the same all-lane set as advance_prefill_batch; DFlash pack 1024 row
  cap included; Program::prefill_merge_candidate_counts supplies boundary-clamped counts
  (DFlash 1024 cap, narrow path, capture frontier clamp frontier−cursor−1 keeping 1 token for
  normal single-lane capture);
- advance_prefill_batch prices those clamped counts and refuses fit.lanes<2; engine only calls
  it when fit.lanes>=2 && width>0; want_prefill_merge turns false after queued>=2 and
  merged_ms<=0 instead of latching on forever;
- prompt-frontier capture retained when next_capture frontier==prompt_tokens;
- KEEP_TAIL_CAPTURE remains default: merged pass stops before capture frontier, capture path
  remains, no repeat-prefix loss.

Fit-gate GPU result (A/F, KEEP=1, 26,771 prompt tokens, 24 HTTP200):
- **18,077/26,771 = 67.5% merged tokens**, 8 merged passes; lanes {2:3,3:3,4:2};
  width six×1024 (two rows=4 width1024 columns4096 wall907/770ms) +128×3 +16×2;
- debug fit now real: queued=4 pick1024 lanes4 ×2, queued3/3/2 real; no lanes0 execution;
- repeat prefix: same 910t prompt cached **903/910 (99.2%)**, prompt82.7ms, wall0.308s vs
  old release 92.7/81.5ms 901/908 — no regression;
- TTFT mean C4 4×4k 4.92s vs old5.34/4.29; C4 4×850 2.43 vs2.24/2.17; C2 1.25 vs1.19/1.21;
  holder+3×850 1.63 vs1.74/1.95 (better);
- continuous batching remains: max running4/prefilling4, 16 samples decode_ready>=1 and
  prefilling>=1; WDDM enter0; no illegal/CUDA error; 24id/PPL baseline match.
- KEEP=0: merge52.3% but repeat cached0/883, prompt wall565ms≈cold558ms (rejected). PACING:
  merge51.6 but TTFT no gain (not default). ADMIT_FIRST alone pins merge off (not used).
- Limitation: second F repeat was refused by host pinned-tier preflight (allowance18887/18940 <
  ask19000, page cache pending), not a code failure; one F result only.

## 3. Hash drift root boundary (harness, read-only)

- C1 serial same prompt×5 and 5 fresh prompts×2 cold passes: all token hashes equal, acceptance
  equal; state max1.
- C4/C2 concurrent: drift in all configurations, including graph/prefix/LMCache/DFlash/LOOP off,
  temperature0/seed123/neutral greedy; state image env=1 or4 does not matter.
- C4 max_concurrency=4 but `NINFER_CONTROLLER_ACTIVE_CONCURRENCY=1`: 5/5×4 prompts stable,
  even though state images grow to4. So state-slot count is not the cause; active concurrency>1 /
  multi-row decode is required.
- R5 diagnostics: no merged prefill, no DFlash/LOOP; decode batch rows=1/2/3 and lane composition
  vary by round; same prompt yields two stable token sequences. Likely batch-shape-dependent
  numeric reduction in multi-row MoE/GEMM/attention-QSA kernels (not sampling RNG, not cache,
  not DFlash, not graph). Next: first-divergence layer/logit-margin probe and deterministic
  ordered reduction for multi-row kernels.
- This is a correctness/reproducibility issue in the base engine; it is not fixed by task143.

## Residual

- cold C4 burst peak3 vs warm4 (prefetch startup fill; not a blocker; no ready barrier).
- first old v1 hit still one-time ~1-5s depending v2 migration availability; short prompt waits are
  skipped, long prefix v1 fallback still used; migration background.
- hash drift root boundary above; multi-row reduction fix pending.
