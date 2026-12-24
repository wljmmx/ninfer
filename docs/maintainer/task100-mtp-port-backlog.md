# task-100 — MTP Strata port: remaining backlog and priorities

Status: **CPU audit only; no build/GPU in this pass.** Task-99 holds the build/GPU token.
Do not claim Strata MTP parity: only the private resident draft-expert path (mode 2) is
validated and enabled for the tuned q4native near recipe; the graph remains an opt-in
experimental path and QSA/width/event work is not implemented.

## Validated so far

- **Mode 2 — raw resident GGML Q8_0 MTP experts** (`NINFER_MTP_RESIDENT_EXPERTS=2`): exact
  C1/C2/C4 against explicit opt-out, 24-id/PPL on q4native and precision, speed improved; enabled
  only in `_Q4NATIVE_C4_TUNED_ENV` (task-98, commits `01b2dd713` / `cfe795ed5`). Untuned
  default remains OFF; operator `=0` wins.
- **Host-leg prefill-pivot correctness fixes** and arena snapshot/lease fixes are in HEAD.
  Mode 2 was revalidated against those fixes.
- **MTP graph correctness**: task-91 (with arena snapshot) and task-95 (with lease) showed exact
  C1/seq2/C2/C4 graph arms; containment was removed after the source fix
  (`docs/maintainer/task57-device-verify-p2.md`, P2bs–P2bw). The graph is still opt-in/research,
  and those timings predate mode-2 becoming the tuned-runtime default.

## Remaining mechanisms

### P0 — first measurement: graph vs eager on current mode-2/tuned HEAD

Before spending code effort on graph width families, re-baseline the **existing** MTP graph on
the current HEAD with the tuned q4native recipe:

- graph env: `NINFER_SPEC_GRAPH=1` plus the CPU-doorbell / pool service set used by task-91/95;
- compare the same-build tuned mode-2 eager arm (C1/C2/C4) against graph at C1, C2 and C4;
- require exact hashes/acceptance, 24-id + PPL, free_after/WDDM logs and no graph capture failures.

Why first: task-95 graph C4 was ~27.1 s (mean, lease) while the later **eager mode-2** tuned
arm is ~19.9 s C4 (and C1 7.05 s, C2 14.34 s). Those are different builds/configurations, so they
are not a valid direct comparison; the measurement decides whether graph investment has headroom
at all. If graph is slower than mode-2 eager, shelve graph width/event work rather than adding
complexity to a path that cannot pay for itself.

### P1 — QSA own-KV draft attention (highest remaining architectural gap)

Current evidence:

- MTP's loader binds the indexer matrices but explicitly runs the draft mixer as **dense**
  attention: `src/models/common/text_arch/load/mtp.cpp:77-78` calls this a declared capability
  downgrade.
- The MTP forward path reads its own batch KV via `batch_mtp_kv_->batch_layer_view(...)` and calls
  generic `ops::causal_softmax_attention` (`src/models/common/text_arch/execution/text.cpp:1130`,
  `:1285`, etc.). At 262k this is the remaining context-linear draft-attention cost.
- Upstream has two relevant paths: core `MtpDrafter` uses a private `QsaState` with dedicated
  `qsa_decode_attn_batch` over its own KV (dense, optional ring), while q4lite's Qwen4 drafter
  adds indexer-based top-512-group selection plus tail. The intended Qwen4-35B semantic should be
  taken from the q4lite indexed layer, not assumed from the core path.

CPU prototype before any CUDA work:

1. Write a small CPU reference for the q4lite indexer selection rule (group scores, top-512
   complete groups, unfinished tail) and the accepted-prefix rollback. Compare selection counts
   and masks against the existing target-QSA implementation/data layout; test with synthetic
   scores and context <2048 where sparse selection must equal dense attention.
2. Define a per-lane MTP QSA state (KV + indexer state) that can be rolled back to the accepted
   count, keeping the existing dense arm as control. Reuse ninfer's target-QSA kernels/selection
   rather than importing q4lite wholesale.
3. Measure a dedicated **dense** QSA decode-attention arm first if the state layout permits it:
   it checks integration/timing without changing model semantics. Only then enable sparse indexer
   selection and validate against the upstream reference, not only against the current dense hash.

Gates: selection/layout reference exactness first; for dense arm exact C1/C2/C4 hashes/acceptance
vs current if mathematically equivalent (rounding may differ); for sparse arm compare against an
upstream/q4lite oracle and track acceptance at long context, plus 24-id/PPL. Speed gate at C1/C2/C4
near 262k. High effort/high risk; no code started.

### P2 — width-specialized graph families (conditional on P0)

Current code still uses one graph family per batch/frontier tier with fixed `draft_window`:
`mtp_graph_profiles(capacity, draft_window)` in
`src/models/common/text_arch/program/planning/graph_profiles.cpp:44-49`. The Round body still
consumes fixed `k` drafts; the only width variation is the host ingress `current_extents` mask.

Requirements before coding:

- P0 must show base MTP graph is worthwhile on mode-2 eager timing.
- Widths must actually vary. The tuned recipe currently leaves `draft_conf=0`; without confidence
  pruning every round is k=3, so a T=1..4 family would barely help. The current `draft_conf` is
  MTP per-column top-1 after all k steps (`speculative_round.cpp` kernel), not upstream's
  per-token `--spec-min-p` or q4lite cumulative window rule. Settle policy first.

Design sketch: key captured families by batch, frontier tier and actual target-verify width
`T ∈ [1,k+1]` (max extent across active lanes; smaller lanes masked), update
`mtp_causal_attention_envelopes`, capture only used widths, and select by the real ingress
extent before launch. Gate: exact vs eager for every used T, C1/C2/C4, 24-id/PPL; fallback to
the existing fixed-k/eager path on any profile/capture miss. Medium-high effort/risk; not started.

### P3 — per-step events / async chain (conditional)

Upstream core has per-step graphs/events and chain polling, but its big overlap consumer
(`--pipeline-windows`) is multi-GPU serve and unavailable on the single-4090 target. On one GPU,
per-step events only pay off when stopping early matters (confidence thresholds). Do not port
this before P2 and a real early-stop policy. Defer.

### P4 — policy and tree items (lower priority)

- Reconcile confidence semantics: our threshold is per-column top-1 after the full chain; upstream
  `--spec-min-p` stops MTP at the first low-probability draft, and upstream `--draft-conf` is
  DFlash2 cumulative (MTP has a separate cumulative option). Do not silently repurpose names.
- MTP tree is R9700-gated; fused batch-MTP is opt-in and relevant only to batch>1. Defer.

## Test/gate checklist for the next token holder

1. Build current HEAD (task-96 fixes included) with the task-72 parser/transcode tests and the
   console env test.
2. P0 graph-vs-mode2-eager: C1/C2/C4, exact hashes/acceptance, 24-id + PPL q4native/precision,
   free_after and governor count. This is the immediate next action.
3. Only if P0 passes, start P1 CPU reference/selection prototype or P2 width family with policy.
4. Keep tuned mode-2 enablement intact; any new arm is env-gated and default OFF until its own
   gates pass. No default/R/release changes.

## Bottom line

Only two task-68 items are now materially advanced: resident draft experts (mode 2) and the bug
fixes that made graph exact. **QSA own-KV draft attention, width-specialized graph families, and
per-step events are still unimplemented.** The cheapest measured decision is the graph-vs-mode2
rebenchmark; the largest expected remaining gain is QSA own-KV, but it needs a separate policy/
correctness track. Parity is not claimed.

## P0 measured result (2026-12-24): graph has substantial headroom with mode 2

Current HEAD `e0bfd2dd5`; build `ninfer-serve.exe` sha256
`7d874f1370f83b51fd4bc63fe779aa82b30f5dca9c24ae7b1820045f34f69ad`; tuned q4native near
recipe (mode 2 + lease) with the nine task-91/95 MTP graph env variables:
`NINFER_SPEC_GRAPH=1`, `NINFER_CPU_DOORBELL=1`, `NINFER_CPU_DOORBELL_GRAPH=1`,
`NINFER_POOL_ADMIT=1`, `NINFER_POOL_SEAT=1`, `NINFER_POOL_UPLOAD=1`,
`NINFER_AHEAD_BARRIER=1`, `NINFER_SKIP_DRAFT_AHEAD=1`, `NINFER_PUBLISH_FILL_WINDOW=1`.

| workload | tuned mode-2 eager | mode-2 + MTP graph | wall reduction | exactness |
|---|---:|---:|---:|---|
| C1 k3 | 6.69 s | 4.17 s | 37.7% | exact `f3b6713c`, 158/290 |
| C2 k3 | 14.13 s | 8.74 s | 38.1% | exact `f3b6713c`,`efd884a1` |
| C4 k3 | 19.56 s | 15.34 s | 21.6% | all four hashes exact, same tokens/acceptance |

The graph arms report `[graph] speculative family captured: backend=mtp mode=round` and the
existing EXPERIMENTAL warning; no capture refusal/fallback occurred. free_after: C1 2118.6 vs
1936.0 MiB, C2 1913.6 vs 1949.8, C4 1367.5 vs 1388.6 (all above guard); `governor_enter=0` all
arms. Current-build 24-id + PPL pass for both opt-out and mode 2 (`0.161607 / 1.175399`).

This reverses the provisional priority assumption: the **existing** graph is a large win even
after mode-2 private experts, so graph work is worth continuing. Next cheapest value is to make
the validated graph configuration a scoped default for the tuned q4native arm (after a repeated
C4/sequential and cold-start check), rather than adding width families. Width specialization
still has no payoff unless a confidence policy actually produces extents below k. QSA own-KV
remains the largest independent structural item. Evidence: `.temp/task72/t100_p0_summary.json`,
`.temp/task54/t100_*`.

## Next before a scoped tuned default (CPU preparation, not yet run)

The P0 result is one shot per batch; do not make the graph default from it alone. Once the
build/GPU token is free:

1. Repeat with a fresh server for C4 ×3, C2 ×2 and C1; add a C1 two-sequential-request arm.
   Require all golden hashes/token counts/acceptance, zero governor entries, successful graph
   capture (no "runs eagerly"/fallback warning) and free_after above the guard. The prepared
   harness is `.temp/task100/run_graph_default_validation.py` (CPU-compiled only; no run yet).
2. The scoped recipe change must add the nine-variable graph set only when the tuned q4native
   launch selects `--spec mtp`. Do **not** add the graph to the global tuned tuple: the default
   tuned q4native choice is DFlash2, and the doorbell/pool env variables must not leak into
   that arm. An operator's existing environment values must still win through
   `apply_console_startup_env`.
3. Add console-env unit coverage: tuned q4native+`--spec mtp` exposes the graph keys,
   tuned q4native without MTP does not, untuned returns `{}`, and explicit `NINFER_SPEC_GRAPH=0`
   (and the other graph-key opt-outs) wins. Only after those checks pass should the MTP-only
   graph tuple be enabled as the tuned q4native preset default.
4. Then move to P1 QSA own-KV draft attention. Keep mode-1 rejected and avoid graph-width/events
   work until a confidence policy produces actual sub-k widths.

The graph env set measured in P0 is exactly:
`NINFER_SPEC_GRAPH=1 NINFER_CPU_DOORBELL=1 NINFER_CPU_DOORBELL_GRAPH=1 NINFER_POOL_ADMIT=1
NINFER_POOL_SEAT=1 NINFER_POOL_UPLOAD=1 NINFER_AHEAD_BARRIER=1 NINFER_SKIP_DRAFT_AHEAD=1
NINFER_PUBLISH_FILL_WINDOW=1`.

## Task-102 validation: PASS, tuned MTP graph enabled (2026-12-24)

Harness `.temp/task100/run_graph_default_validation.py` passed all seven fresh-process arms on
HEAD `5cae09884`, tuned q4native near (mode 2 + lease) plus the nine MTP graph env values:

| arm | walls (s) | free_after (MiB) | governor | result |
|---|---:|---|---:|---|
| C4 ×3 | 15.42 / 15.37 / 15.70 | 1371.2 / 1370.0 / 1309.4 | 0 | all 4 goldens, tokens 256/256/165/147, same acceptance |
| C2 ×2 | 8.82 / 8.72 | 1952.2 / 1945.4 | 0 | both goldens, tokens 256/256, same acceptance |
| C1 | 4.17 | 1968.5 | 0 | golden `f3b6713c`, 256 tokens, 158/290 |
| C1 two sequential | 8.48 | 2165.8 | 0 | both goldens, 256/256, 158/290 + 145/328 |

All graph arms logged `[graph] speculative family captured: backend=mtp mode=round`; no
fallback/eager warning occurred. Current-build gates: q4native and precision 24-id/PPL pass
env-off and mode 2 (q4native PPL `0.161607 / 1.175399`; precision `0.163670 / 1.177825`).

Enabled implementation (task-102):

- `tools/console/lmcache_console.py` defines the MTP-only `_Q4NATIVE_MTP_GRAPH_ENV` with the
  nine measured settings and applies it only when `extra_args` selects `--spec mtp`; the global
  `_Q4NATIVE_C4_TUNED_ENV` is unchanged. Default-tuned DFlash2/no-spec do not receive the
  doorbell/pool settings; untuned runs still get `{}`.
- `tools/console/test_console_env.py` asserts tuned+mtp includes all nine keys, tuned DFlash2 and
  no-spec exclude them, untuned is empty, and explicit operator `0` for any key wins through
  `apply_console_startup_env`.
- The validation harness was run before enabling this scoped default. Mode 1 remains rejected.
  Binaries measured: `ninfer-serve.exe` `d0f9cbb4...`, `ninfer.exe` `23a9820d...`,
  `ninfer-perplexity.exe` `c64f6019...`.

Evidence: `.temp/task100/graph_default_validation.json`, `.temp/task72/t102_summary.json`.
