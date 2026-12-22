# task-53 — capture-safe speculative CUDA graphs (MTP / DFlash2)

> Env-gated opt-in: `NINFER_SPEC_GRAPH=1` keeps the user's graph intent through the speculative
> planning path and admits the fixed-address verify form. Everything else is default-off.

## Root cause of the a52153946 blanket eager gate

`model_instance.cpp` disabled `use_cuda_graph` for BOTH speculative backends before planning and
again in `graph_ok`. The graph families existed, but deleting those two lines alone still fails
capture with `cudaErrorStreamCaptureUnsupported`; the blockers found by running the candidate:

1. **PLE verify window** (`text.cpp::target_verify_batch_impl`, the old audit's text.cpp:1848):
   unconditional `ids`/`valid_columns` D2H + `cudaStreamSynchronize` + host `ple_->stage().begin()`
   for MTP Forward/Round and DFlash Forward today. Fixed by staging the verify window on the Host
   *before* the launch (Host ingress already carries anchors/drafts/extents for MTP and DFlash
   Finish), and a `ple_window_preset()` branch in verify that skips the readback and `begin`.
2. **PLE commit** (`PleProgramState::commit_verify` inside `target_accept`): D2H accepted counts +
   `cudaStreamSynchronize` + host `advance_tail`/`stage.end`. Fixed by splitting into
   `commit_verify_capture` (device commits only, captured) and `finish_verify_after_graph`
   (host tail + stage end after the graph completed, from the already-returned licensed counts).
3. **DFlash2 phase split**: Forward now carries the draft-only phase (pack-native context append +
   proposal + D2H drafts + ready event + verify input prep); Finish carries target verify + accept.
   DFlash2's capture is the Finish family (verify + accept), per frontier profile, with
   topology_class=0 so one executable per batch is reused (`install()` switches profiles).
   Draft proposal stays eager: its pack-native context append / `PackDrafter::context` read host
   state, take the per-round append length from the Device and `bind_sequence` lazily allocates
   rings. That draft-side capture is not attempted here.
4. **Permanent host-leg partition for wide verify**: verify is `draft_window+1` columns (batch
   flattened: width*batch up to 128). `host_leg_decode` now admits that width while
   `verification_pass()` (scoped by target_verify_batch_impl) and `NINFER_SPEC_GRAPH` are set, so
   the verify reads the permanent seat partition instead of the split path's host fetch/sync.
   `split_moe_ffn`'s `static_partition` also clamps `columns > 8` to skip `ensure()` (its tokens
   would otherwise be > kSplitSetUpdateTokens and reset the pivot inside capture).
5. **QSA host-tier verify metadata**: `target_verify_batch_impl` had no Host mirror of cache
   positions/valid columns/table rows, so qsa_layer took its D2H+sync fallback. `TargetVerifyFrameView`
   now carries optional Host mirrors (MTP/DFlash fill them from ingress) and binds them only while
   `window_capture()`; qsa_layer derives `pass_visible_host` from them (width>1, capture only) and
   takes the direct pinned-window branch. Runtime pre-pin (`pre_pin_qsa_verify` in decode.cpp) pins
   the verify rectangle's whole visible prefix per table row before each graph launch; if it does
   not fit the mapped window the round falls back to eager (demand paging), like the ordinary
   host-leg graph guard. `active_qsa_visible_tokens_` is deliberately NOT bound for verify: its GQA
   `pass_visible` must stay 0 (capacity envelope) or the captured kernel would scan only the
   representative rectangle's columns.
6. **PLE step scratch**: `PleLayerRuntime::ensure_step` cached arenas only for tokens==1; a verify
   rectangle (tokens=draft_window+1, batch 1..C) re-allocated `prefill_step_` per batch and
   `cudaMalloc` invalidates the capture. Tokens<=16 are now cached by (tokens,batch).
7. **MTP profile banks**: q4native+MTP has 123 expert banks, the shipped expert profile has 120, so
   the static seat plan fell back to id-prefix seats and pivot refused ("tier holds 256 experts but
   the pool has 191 seats"). Missing banks are now filled from the last complete layer's same-role
   profile row; the 123-bank pivot succeeds.
8. `PleProgramState::abort_window` inside a failed capture called `stage.end` → `record_consumed`
   (cudaEventRecord on a capturing stream) and masked the real exception; it is skipped under
   `window_capture()` and the real exception is reported.

## What was measured

- Build: candidate commit on qsa-host-tier-batch-pager; `ninfer-serve`, `ninfer`,
  `infer-perplexity` all rebuilt.
- **DFlash2 graph capture succeeds** (near tier EC14900/slots49152/state1, C1, k12, 4k chars/64new):
  `[graph] speculative family captured: backend=dflash2 mode=finish(verify+accept) ...`
  `capture measured +401..558 MiB (allowance 392 MiB)`.
  C1 4k/64: graph 79.6-80.1 tok/s vs eager 75.4 (same candidate, same geometry).
  C4 4k/64: graph 54.0/44.8/78.4/45.1 vs eager 47.1/54.0/40.3/73.5 (both arms hit WDDM governor
  once in this short run; per-request times are dominated by staggered TTFT).
  Content hash exactness: C1 all graph/eager runs (5) produced the same 243-char content hash
  `c3d7be7aa995522e`; C4 eager itself differs between identical runs (greedy/timing), graph is
  deterministic across two runs.
- **MTP graph capture succeeds** (`backend=mtp mode=round ... captured`), with the 123-bank pivot:
  `[pivot] streams=41 pool=21958 host=9530 uploads=21958 ...`. However the near-tier run then hits
  `cudaErrorLaunchFailure: unspecified launch failure` at the post-pivot sync — and the final4
  release exe does the same geometry MTP run with pivot refused (120-bank profile) and never
  becomes ready. MTP near-tier is a pre-existing failure, separate from capture; the MTP arm still
  needs a geometry where the pivot/eager path is healthy (or a follow-up) before validation.
- Standard no-spec graph path untouched by `NINFER_SPEC_GRAPH`; the existing capture guards still
  decide (controller / host-leg allowance).

## Enabling

`--cuda-graph` (or no `--no-cuda-graph`) + `NINFER_SPEC_GRAPH=1` in the task54 near env. Expected
markers: `[graph] speculative family captured: backend=dflash2 mode=finish(verify+accept) batch_profiles=4 ...`,
`[graph] capture measured ...`, and the absence of `[graph] disabled: speculative decoding ...`.
Eager A/B: add `--no-cuda-graph` (also `--eager` in task54_run.py).
