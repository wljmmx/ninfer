# task-112 — environment-variable audit and controller/default wiring

Scope: every direct NINFER_* env read/default call site in `src/` (regex extraction over
getenv/probe_env/env_*/set_env_default/_putenv_s); 764 distinct names, excluding compile-time
macros such as NINFER_ENABLE_NVFP4. Full machine-generated inventory:
[task112-env-inventory.tsv](task112-env-inventory.tsv). Classification is triage; notable
optimization decisions were reviewed manually against docs/maintainer final audit/task notes.

## Implemented in task-112
- `NINFER_DFLASH2_PACK_GRAPH`: **normal DFlash2 decode default = 1** for every controller mode
  (auto/performance/stable), independent of the opt-in controller-recipe gate; set by
  `normalize_engine_options`; controller recipe env defaults also record 1 for all modes;
  console tuned DFlash2 recipe records it. Explicit `=0` is the debug opt-out. Evidence:
  task101 k12 C1 exact +3.1% decode/-2.6% wall; task112 build verified `[pack-graph] captured`
  k12 rows16, k6 rows8, C4; default vs `=0` same hashes/acceptance at k12 C1 (`8fa33f12…`,
  `159/1127`) and C4.
- `NINFER_UPLOAD_ARENA_LEASE`: **normal engine default = 1** (all modes/backends), not only the
  q4native tuned console or Qwen4-35B precision family; snapshot fallback retained for
  pageable/capture turns. Explicit `=0` opt-out. Evidence: task95 exact 12/12, C4 mean
  30.74->27.55s; task112 trace confirms `[arena-lease]` active with no env; unit tests pass.
- Q5 draft-head tile24 narrow (columns 9..24) is already an **unconditional default** in
  `linear_topk.cpp`; `NINFER_LINEAR_TOPK_Q5_TILE` is only an override/debug knob. No change.
- `NINFER_MTP_RESIDENT_EXPERTS=2`: proven exact raw GGML Q8_0 (816 MiB, tuned q4native MTP;
  task72/98/100) but currently still tuned-console-only. **Controller-wire candidate P1**, not
  shipped globally: requires GGML_Q8_0 MTP banks (wrong artifact throws), adds 816 MiB device
  residency, and needs the fixed baseline geometry reservation before a general default.
- MTP/spec graph 9-key set (`NINFER_SPEC_GRAPH`, CPU_DOORBELL*, POOL_ADMIT/SEAT/UPLOAD,
  AHEAD_BARRIER, SKIP_DRAFT_AHEAD, PUBLISH_FILL_WINDOW): **experimental**; current code keeps
  spec graph env-only as the blanket eager gate; do not controller-default until repeated
  sequential/concurrent exactness is restored.
- QSA switches: **do not enable**; QSA own-KV is no-go default-off; QSA stream/slots/index are
  geometry/evidence-gated.

## Notable triage (counts and action)
- controller recipe env (opt-in gate; proven tuned set): **31** names
- default/controller policy (task112 engine default): **2** names
- diagnostic/probe/timing (debug only): **180** names
- engine/family default or geometry knob (reviewed; not a free switch): **65** names
- experimental (MTP/spec graph; not default): **8** names
- no-go/experimental (QSA; keep off unless explicit): **60** names
- numeric/experiment/geometry (explicit; not auto-enabled): **413** names
- proven policy default (tile24 narrow; env is debug override): **1** names
- proven tuned/controller-wire candidate (artifact/memory guard): **1** names
- tuned console preset env (proven opt-in set): **3** names

## Priority plan
1. P0 (done here): DFlash2 pack graph normal default + arena lease normal default + mode/
   opt-out tests; Q5 tile24 confirmed already default; gates + DFlash2 exactness verified.
2. P1: MTP mode2 controller policy guarded by Q8_0 artifact capability and fixed geometry;
   keep explicit env0 debug opt-out. Validate q4native/precision C1/C2/C4 MTP, free/WDDM and
   24-id/PPL before defaulting.
3. P1: promote remaining proven tuned-recipe exact switches (controller recipe env set) out of
   the opt-in console gate only after per-switch A/B and artifact/mode scoping.
4. P2/do-not-ship: MTP/spec graph 9-key group, draft_conf (no stable gain), QSA own-KV/
   QSA offload, kernel-template numeric experiments and broad GEMM rewrites stay opt-in/
   diagnostic.
5. Diagnostics/probes/timing/force flags remain debug-only; never default.

## Tests executed (task112 build D12F47B5, 20:22:24)
- ninfer_controller_recipe_test: ok (all modes env includes NINFER_DFLASH2_PACK_GRAPH=1)
- ninfer_host_arena_lease_test / arena_snapshot_test / expert_cache_ring_lease_test: pass
- ninfer_mtp_resident_policy_test: pass
- tools/console/test_console_env.py: ok (DFlash2 tuned env + explicit 0 opt-out)
- GPU: DFlash2 k12/k6/C4 pack-graph default capture (rows16/rows8/rows16), opt-out exact;
  arena-lease trace active; 24-id/PPL gates PASS (`760 ... 19 12 18`, 0.161607/1.175399).
