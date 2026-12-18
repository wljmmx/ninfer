# Qwen4-262k production goal (recorded 2026-12-18)

## Target (must hold at **262k long context**, not only short-context bench)

- Qwen4-35B-A3B **q4native** on RTX 4090 24GB:
  - decode **150–180 tok/s**
  - prefill **≥ 7k tok/s**
- Must be production-usable and must not regress the canonical short-context benchmark
  (`ninfer_bench --max-ctx 8192`: pp4096 11,939.84 tok/s, tg128 182.10 tok/s, measured 2026-12-18).
- Controller modes `auto / performance / stable` must be switchable **at runtime** via
  `POST /control/mode`; loop bypass must also be switchable at runtime.
- Applies to three artifacts: qwen4_35b_a3b_q4native (native fused), qwen4_35b_a3b (precision,
  GGML K-quant), qwen4_35b_a3b_e2 (per-expert native e2). Each must have its own wired/validated
  controller features.

## Where we are (measured 2026-12-18, 95,594 prompt, vision+mtp7 unless noted)

| config | prefill | decode |
|---|---:|---:|
| q4native auto + expert cache 17000MiB (current default) | 866.7 tok/s | 45–50 tok/s |
| q4native performance (same memory baseline) | 864.8 tok/s | 50.5 tok/s (12k prompt+64 out) |
| q4native stable (same, after QSA window unification) | 867.2 tok/s | 13.0 (2 out) |
| q4native expert cache 0 (all resident, max_context 262k) | 12k prompt → 120s timeout, startup free_after 0 | — |
| precision GGML host-leg (historical) | ~4.28k | ~35.9 tok/s |
| e2 real long context (historical) | 517–612 tok/s | 33.8–40.5 tok/s |

Gap: prefill needs ~8×, decode ~3–4×.

## What is wired today / what is missing

- **Wired/measured**: static_pct, no_miss_pct, capturable/capt_free/capt_ready are fed to the
  policy controller each layer (`ffn.cpp observe_coverage`). Runtime POST /control/mode works
  (200/202; state shows mode_live). Expert-cache/KV primary split is now mode-invariant (17000MiB
  for all three modes); stable's QSA host window was made equal to auto's so it no longer dies
  with `resolver overflow` at 95k.
- **Not wired for q4native**: host freeze (unarmed), prefetch ring (gate off, region0,
  second-chance0), static seats (no expert-profile.bin → dynamic placement), C/S warm
  partitions, graph actuator is shadow and console passes `--no-cuda-graph`.
- **Not wired for e2**: per_expert_objects early-returns from family defaults; no host-leg /
  freeze / prefetch defaults.
- **Precision**: retains old GGML host-leg/freeze defaults (not revalidated here).
- **Runtime switch**: apply_controller_mode → apply_pending_control only sets
  policy_controller().mode + controller_mode + freeze policy; it does not resize expert cache,
  KV pages, StateImages or reinit QSA host window. Current memory baseline is common so this
  is safe for expert cache, but StateImage count and any freeze/prefetch settings remain
  startup-only. Loop on/off has a control API (`/control/loop`) and must be covered by tests.
- **Blocker for freeze**: enabling NINFER_HOST_FREEZE=1 (+prefetch) makes host arena
  35,851MiB (freeze_s=full complement 134, freeze_d=8 per bank) and then fails:
  `NINFER_HOST_FREEZE requires a device-accessible pinned arena; the mapped allocation was
  refused (device_accessible=0)`. Need a bounded S/D freeze budget before freeze/prefetch/
  layer graph can come alive.

## Ordered backlog

1. [ ] Bounded host-freeze S/D design for q4native: cap freeze S/D and host_want,
   keep the freezes valid (no uncovered route must break correctness), map an arena small
   enough to fit. Add env knobs (e.g. NINFER_WARM_DYNAMIC_SLOTS) if needed.
2. [ ] Enable bounded freeze on q4native auto; verify startup, freeze_armed=true, static/
   no_miss/capt_ready reporting.
3. [ ] Wire static profile/static seats (or dynamic frozen set) and prefetch ring for q4native;
   enable layer graph where the streamed expert path permits (`NINFER_WINDOW_GRAPH`, capt_ready=100,
   static=100). Re-measure 262k prefill/decode against 7k/150–180.
4. [ ] Add C / S warm partitions (second chance) with bounded budgets; measure.
5. [ ] Same wiring and per-artifact benchmarks for precision and e2.
6. [ ] Runtime `POST /control/mode` must apply the mode's dynamic controls (freeze policy,
   prefetch, concurrency/prefill scheduling, dials) and be tested; document/handle what stays
   startup-only (StateImage counting etc.). Test runtime loop on/off via `/control/loop`.
7. [ ] Full validation: 24-id/PPL gates, canonical cfg benchmark, 262k benchmark, memory
   headroom (free ≥ ~1GiB), no timeout; package release and update manifest/notes.

## Immediate next change

`model_instance.cpp` freeze budget block (~line 841): make `freeze_s`/`freeze_d` bounded and
allow `host_want = (s+d)*streamed_stride_sum` to shrink; then try NINFER_HOST_FREEZE=1 on
q4native auto (first alone, then with bounded prefetch) and check `[freeze]` budget, host arena,
and startup. Do not enable unbounded freeze (startup fails).

## Notes

- The canonical short-context benchmark (`max-ctx 8192`, no env) still met target after all
  current changes (prefill 11,939.84, decode 182.10).
- Goal persisted in session goal `goal-19c6d3fc-f179-41dd-8171-ef238b596576`.

## Approved plan (user decision, 2026-12-18 23:00)

Option 1 (device-side frozen hot-set; miss stays on existing upload/host tier, no host CPU half) is
the priority to complete first. Option 2 (q4native host-side A8 compute kernels) is explicitly in
the plan as the next track. Option 3 (lower target / bigger GPU / switch to precision) is out of scope.

Progress so far on option 1:
- q4native's gate/up/down split path now feeds controller coverage/fetch/upload/miss (committed);
  decode cost measured: ~0.37-0.40ms/layer route fetch (~15-16ms/token), 8-27% coverage.
- Existing freeze_split gate triggers (with device_static_freeze condition, per-stream clock
  FREEZE=16) but crashes 0xC0000005 after `[freeze] bank=120 state=frozen ...`; so option 1 needs
  a NEW frozen-set path whose misses fall back to existing upload, not reuse freeze_split as-is.
Next implementation step for option 1: add explicit per-layer top-k device hot set selection +
frozen flag + upload-miss fallback; never call the host-complement-dependent freeze_split path.
