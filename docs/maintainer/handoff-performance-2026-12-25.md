# Performance handover — 2026-12-25 (after task126 / task127 deploy)

Handover for the follow-up dedicated performance-tuning effort. Source HEAD: **`e02f46a5f7e9aaaa5a6346e057c76c0971c30720`**
(task126; docs commit with this handover follows). Release: **`R:\infer-a3b-release-20261224-final7`**
(updated in place task127). This document records what is verified today; anything marked
proposal/backlog is **not** a shipped default.

## 1. Current deployment

- Console PID **18940** — http://127.0.0.1:8099/ (0.0.0.0:8099), unchanged from task119/122.
- Engine PID **72504** — http://127.0.0.1:11438/ (0.0.0.0:11438), restarted 08:39:04 +08,
  engine ready 08:39:14, `/health` ok, running/alive true.
- Artifact: `R:\model\qwen4_35b_a3b_abliterated_q4native\qwen4_35b_a3b_abliterated_q4native.ninfer`
  21,029,692,928 B SHA-256 `958428b954b5cfab79eb3a9164caf35c74550c3b072b80cdd3a5b555ab62ae69`
  plus `.part-0001` 14,557,588,504 B SHA-256
  `0597e0bf7ed5ba962f4954ef03554e9991bbef75914cc083779157343184effc`.
- Exact launch: `--host 0.0.0.0 --port 11438 --max-context 262144 --max-concurrency 4
  --max-pending-requests 16 --prefill-chunk 4096 --kv-dtype rk4v4 --vision --spec dflash2
  --draft-tokens 4 --controller-mode auto --kv-capacity auto --kv-residency-slack-mib auto
  --kv-evict auto --preserve-thinking --default-max-tokens 32768`; `NINFER_CONSOLE_TUNED=1`
  applies tuned q4native 262k/C4 preset (43 env vars; **EC14900**). No `--no-cuda-graph`.
- **DFlash2 Finish graph is OFF in this service**: the six graph envs are unset and no `--eager`
  flag is passed. Whole-step target/spec is eager because of the normal DFlash2 gate; the separate
  draft-only pack-block graph is default-on and captured (`[pack-graph] captured seq=0 rows=8`).
  **No DFlash2 Finish graph unless/until the roadmap gates below pass.**
- Tuned-prefix env contains `NINFER_DFLASH2_PACK_GRAPH=1`, `NINFER_UPLOAD_ARENA_LEASE=1`,
  `NINFER_MTP_RESIDENT_EXPERTS=2` (mode2 is tuned-only/inert without MTP banks); six Finish envs
  remain debug/opt-in only: `NINFER_SPEC_GRAPH`, `NINFER_CPU_DOORBELL`, `NINFER_CPU_DOORBELL_GRAPH`,
  `NINFER_POOL_ADMIT`, `NINFER_POOL_SEAT`, `NINFER_POOL_UPLOAD` (plus optional key spelling in
  task126 report).
- Latest launch log `H:\TeleAgentWorks\qsa\.temp\task119\final7-live-engine2.log` (new segment
  from 08:39:04): tuned preset applied 43 env, EC14900, weights2.36 GiB, host tier pinned
  payload6670/reserve8192/pool14800/grant19000 MiB, KV capacity1,198,400 tokens / 18,725 pages,
  runtime1.19 GiB, free20.1 GiB at ready; vision host-resident 280,664,992 B (267.7 MiB, 333
  objects); **0 `[pf-mirror]` lines** (task122 log gate); no WDDM governor enter in this launch.
- Exe hashes task126 rebuild: `ninfer` 6ad98b78…65da; `serve` 5b093ab2…4e4f; `perplexity`
  5de1c097…e1cb; `bench` 86fd95de…2803 (full hashes in manifest/release notes).
- Artifact caveats (task117): old q4native IQ4_NL token embedding (new Q5_K token table crashes
  engine); MTP new block40 weights QKV q8_g32, Q5_K matrices widened to Q8_0 (not bit-exact
  original); DFlash2 pack = old base-model pack 405,419,008 B `0396fbc9…1d29` + old p48 config;
  vision new mmproj `db3c…a70e` expanded to same 333-object component; converter
  `--verify` 149 plain +124 folded norm sampled 0 mismatched, 1087 transformed/authored objects
  not sample-verified. Source report `docs/qwen4-35b-abliterated-ud-q4km-ninfer-2026-12-25.md`.

## 2. Measured baseline (use these, not anecdotes)

### NInfer DFlash2 k4 (post-task116, C1, base q4native text unless stated)

- Task116 C1 curves (decode tok/s, near tier): k4 4k **116.9**, 32k **110.3**, 80k **95.9**,
  112k **109.1**, 160k **91.0**; accepted/round 4.27 / 4.27 / 3.71 / 3.94 / 3.32. Task120
  selected k4 (80/112/160 equal-weight mean 98.7 vs k3 97.3, k6 94.3, k9 86.1; k3 is
  within-noise fallback). Single-rep, C1, text-only.
- Task126 C4 bench eager k4 **82.9 tok/s** (near4 matrix); natural C1 server k4 eager **84.5**
  decode / wall4.44 s, hash exact `96475b5d9c09b7ef` accepted 142/451. These harnesses (near4
  bench vs natural server) differ; do not mix them in a regression claim.
- No-spec baseline: task116 4k **38.4 tok/s**; DFlash2 k9 4k control 151.6; final7 baseline
  39.1 for no-spec. DFlash2 is the current live mode; MTP is not live.
- Task119 live vision-on checks (same model/config as live): short sequence image1 white cache0
  → text OK → same white cache96 → red cache0 → text OK; **76,104 prompt tokens → `white`**,
  wall11.761 s, prefill6679.7 tok/s, DFlash2 2/4; **90,104 tokens → `White`**, wall13.406 s,
  prefill6905.8 tok/s, DFlash2 2/4. Single samples, not a benchmark; vision-on + C4.
- Task119 long/vision timings are on task119 exes; task126 exes add graph teardown/capture and
  graph-path changes only when the graph envs are on; default live path is unchanged except the
  task122 diagnostic gate. Do not relabel old timings as new.
- Task127/task126 quick recheck on rebuilt exes: q4native/precision/e2 24-id/PPL exact
  (`1441; 0.161607/1.175399, 0.163670/1.177825, 0.161579/1.175366`); console/sidecar/recipe OK.

### Canonical clean-bench caveat

The final6/final7-era clean canonical `ninfer_bench` reference is q4native **max_context8192,
C1, no vision, no spec**: pp4096 ≈ 11.0–11.1k tok/s, tg128 ≈ **185 tok/s** (final6 runs
11033.93 ±131.91 /185.30 ±0.67 and 11088.78 ±15.22/184.72 ±0.99). Final5 was 12337.52/185.40.
This is **not** comparable to the current 262144/C4/vision/tuned/host-tier DFlash2-k4 path:
the canonical number is a small-context, no-vision, no-spec, all-resident-ish baseline. Do not
quote 185 as the current live decode rate. No new canonical benchmark is claimed by task126/127.

### Strata v0.2.42 same-model result (task129; external comparison, not our release)

Strata v0.2.42 (engine 0.1.94) built q4_lite geometry, same abliterated UD-Q4_K_M payload
(trunk40 GGUF + PLE shard2 + mmproj), 262144 context, `--kv int8 --kv-resident 32768`,
`--expert-cache auto --prefill4096 --vram-reserve-mib512`; no specs (`--spec 2` = no draft).
Report `H:\dshworkfiles\strata-0242\REPORT.md` (copy in release docs
`strata-v0.2.42-qwen4-abliterated-REPORT.md`); build/provenance `PREFLIGHT.md` copy.

| arm | expert slots /10240 | resident | prefill tok/s/lane | steady decode | wall s |
|---|---:|---:|---:|---:|---:|
| C4 + vision | **7690 = 75.1%** (VRAM free 761 MiB) | NOT full | **7757.2** | **62.7/lane, agg237.8** | **175.92** |
| C1 + vision | **9255 = 90.4%** | not full | 7704.3 | 129.9 | 34.548 |
| C4 no vision | 7760 = 75.8% | not full | 7537.7 | 61.9/lane, agg231.0 | 182.452 |

- **At 24 GB, 262144/C4/vision the model is NOT fully resident in Strata:** 2,550 experts
  (~5.0 GB by average blob 1.97 MB) off-card; C1 misses 985. Official v0.2.42 source says all
  10,240 slots fit only on a **32 GB** card (16 GB≈5800). `v3 Compact` is a different base
  weight file (not abliterated), so not an apple-to-apple full-resident option.
- Vision is CPU/RAM in Strata (own tower, ~0.9 GB mmproj; does not consume VRAM); C4 vision vs
  no-vision differs ±3% noise (vision enabled but **no image was sent**; this is not an image
  quality test). PLE lock failed with error1314 then used touching-pages fallback; PLE table
  10.7 GiB RAM; PLE not a blocker. Ready load ~153 s C4 vision, not counted in wall.
- This is an external-engine measurement, not an NInfer result/default: do not claim Strata
  parity or that 32 GB/full residency is our current capability. Strata has no DFlash2 k4 in
  this arm (drafts 0/0), so compare architectures carefully.

## 3. Task126 — DFlash2 target-only Finish graph (source + results)

Commit `e02f46a5f`; evidence `.temp/task126/IMPLEMENTATION_AND_VALIDATION.md` and
`docs/task126-IMPLEMENTATION_AND_VALIDATION.md`; root-cause audit `task126-REPORT.md`.

- **Teardown 0xC0000005 root cause/fix:** `CpuDoorbellRuntime` background graph/seat-upload
  workers had no stop/join and held raw ExpertStream/Program pointers; Program destroyed while
  workers alive. Added stop/join, clear raw pointers, reset mapped state; ModelInstance destructor
  calls shutdown before members die. All 11 task123 graph bench arms originally crashed after
  JSON; task126 C1/C4 graph arms rc0, graceful server CTRL_BREAK graph k3 rc0 (accepted142/339).
- **Capture allowance root cause/fix:** plan charged 392 MiB (six topology classes ×64+8) but
  actual Finish topology is one executable per batch; measured up to 695 MiB C4 /742 C8. New
  DFlash2 allowance `640 + 32*(B-1)` = **C1 640 / C2 672 / C4 736 / C8 864 MiB**; final measured
  C1 472.6, C2 316.4, C4k1 588.3, C8 764.0 MiB (margins 167.4/355.6/147.7/100.0; historical max
  C4 695). C8 required test-only state slots8; C8 is not a normal release config.
- **Why target-only Finish was slower than post-task116 eager:** graph Finish uses old
  device-only `spec_verify_place` admit/seat/upload path, not task116's wide-step
  seat-window/route-union eager path. `spec_verify_device_prepare()` ran once/round: per ~40
  streams `admit_seed` did 40×3 H2D + **40 `cudaStreamSynchronize(nullptr)`**; `ensure()` on all
  40 did O(streams²) pivot validation (~2 ms); graph-only host costs include
  `dflash_draft_handoff->ready.synchronize()` before PLE staging, `pre_pin_qsa_verify`, and
  per-layer `split_seat_host_upload_layer` side-stream `cudaStreamSynchronize` in the CPU-doorbell
  service. Profile count is not per-k: C1 one topology/6 profiles, C4 four/24.
- **Performance fix partial:** persistent pinned per-layer staging, batched H2D on stream + one
  sync; one `ensure()` + cheap rebase for other streams; prepare dropped from ~2.95–3.04 ms to
  ~1.27–1.45 ms, ensure ~1.94→0.21 ms, seed ~0.8–0.95 ms remains. C1 k3 graph 103.09→109.28
  tok/s (eager 114.51) narrows gap from -9.1% to about -4.6%. Not enough for default.
- **Task126 final matrix:** C1 bench k1 +3.3%, k2 +2.6%, k3 −3.9%, k4 −3.3%, k5 −2.8%,
  k6 −4.6%, k7 −3.4%; natural C1 server wins 5/7 decode (k1 +11.4, k2 +7.6, k3 +3.0, k4 −5.3,
  k5 −3.7, k6 +9.7, k7 −0.5), all seven hashes exact; C4 bench **loses every k**
  (k1 −7.7, k2 −15.5, k3 −11.1, k4 −8.4, k5 −1.6 partial, k6 −19.6, k7 −19.8 partial;
  k5–7 mixed captured/eager due seat guard; acceptance mismatch/round count consistent with
  concurrent harness nondeterminism → **C4 exactness harness not deterministic**).
- Residual: e2 24-id first run `0xC0000005` after output, two clean reruns exact IDs; unrelated
  decode_graph_test link failure; current graph not approved for C4 or default. **Live stays
  Finish-off.**

## 4. Memory math / full residency

- Current live tuned near tier: `NINFER_EXPERT_CACHE_MB=14900` (actual host-tier log
  pool=14800 MiB), `NINFER_EXPERT_HOST_ARENA_MB` grant=19000 MiB pinned mapped; weights2.36 GiB
  dense; vision host-resident267.7 MiB/333 objects; KV capacity1,198,400 tokens (18,725 pages),
  runtime1.19 GiB; free20.1 GiB at ready. The tuned preset targets EC14900/QSA slots49152/
  state1 at start free<24300; full geometry EC16000/slots49152/state4 only above24300; low tier
  EC14000/32768/state1 below22000. Operators should read `/control/state` and logs, not the
  preset label. Full geometry was not claimed at 262k/C4/vision on 24 GB.
- Strata task129 proof: at C4/262k/vision only 7690/10240 experts (75.1%) fit VRAM; C1 90.4%;
  all 10240 requires 32 GB. Our tuned host-tier design deliberately keeps host arena + device
  pool instead of claiming full device residency. Strata vision is CPU/RAM; NInfer's vision
  host-resident weights then promote. Do not merge these memory accounting models.
- Finish graph allowance is separate from pool math: budget C1 640/C2 672/C4 736/C8 864 MiB must
  stay covered; actual capture is noisy; validate under bench_mutex/guard and WDDM/free.
- Canonical185 is 8k/C1/no-vision/no-spec; the live 262k/C4/vision path trades throughput for
  context/concurrency/vision and uses host-tier; compare only within matching geometry.

## 5. Prioritized roadmap to simultaneous target + draft graph (proposal; not shipped)

**Objective:** make a real whole-step target/draft graph coexist with the default DFlash2
pack-block draft graph and MTP spec graph, with real measured wins and no correctness/memory/
teardown regressions. Do **not** enable full-round graph until the three host-sync classes
(prepare/admit, PLE/handoff, mask/upload) are removed or overlapped.

**Phase 0 — freeze safety + deterministic harness (no default change).**
Keep six graph envs off; add deterministic C4 driver (prefix/cache off, per-request generated-id
hash, repeated eager baseline; current task54 C4 harness nondeterministic). Add standalone tests
for capture allowance and teardown (C1–C4; C8 test-only state slots). Re-run 24-id/PPL, exact
hash/acceptance per k, no crash; record capture maxima. Exit: harness reproducible, e2 transient
crash isolated.

**Phase 1 — target-only Finish graph (DFlash2) must beat post-task116 eager.**
(1) Replace per-round seed copies with one contiguous persistent pinned staging + batched H2D;
skip admit-shadow rebuild unless `NINFER_POOL_ADMIT_CHECK`. (2) Remove second
`resync_split_set_from_seats` on fast ensure. (3) Profile/remove graph-only host syncs:
`dflash_draft_handoff->ready.synchronize`, PLE `stage().begin`/pre-pin QSA verify. (4) Redesign
side-stream per-layer upload sync (`split_seat_host_upload_layer`; ~0.2–0.56ms/layer) with
overlap/device completion; `NINFER_POOL_DONE_DEVICE=1` alone measured slower (not adopted).
(5) Re-measure C1 k1–7, C4 k1–4 (no partial guards), natural server, C4 deterministic; gate:
same hash/acceptance; C1 bench k3–7 ≥ eager within noise; C4 all k ≥ eager; 24-id/PPL
exact; no crash; capture allowance margin; WDDM/free ok. Exit only then consider enabling
target-only Finish next to pack-block graph on a trial recipe (still env-gated).

**Phase 2 — full-round target+draft graph (DFlash2).** Only after Phase1: eliminate remaining
host syncs (prepare, PLE staging/handoff, QSA pre-pin, mask/doorbell, side-stream wait); prove
no host round-trip in captured pass; measure C1/C4 natural; gate exactness, teardown,
memory/capture, WDDM. A full-round graph that still has any of the three sync classes is not a
candidate.

**Phase 3 — MTP graph path.** Six-env tuned spec verify+accept graph remains experimental and
only tuned q4native `--spec mtp`; MTP mode2 is tuned-only P1 (needs Q8_0 banks +816 MiB geometry;
do not default globally). Validate C1/C2/C4 exactness/perf/memory, graceful teardown, capture
allowance, then compare with DFlash2 k4. Do not enable MTP/spec graph in live abliterated launch.

**Phase 4 — broader backlog (only with evidence/entry gate).** QSA own-KV/offload stays off
(no default without strong evidence); PLE/host-tier/adaptive hot-set (PLE LRU already default);
expert cache/geometry tradeoffs; canonical185 vs live memory tradeoff; Strata v0.2.42 same-model
results are a reference, not parity proof. Each candidate: bench_mutex + bench_guard
(`--min-free-mb 8000 --start-min-free-mb 16000 --poll-ms 250`), 24-id/PPL exact, exact
hash/acceptance, no WDDM pressure or capture overrun, deterministic C1/C4 repeated runs.

## 6. Commands / evidence

- Build: `H:\TeleAgentWorks\qsa\.temp\release_final\build_final.cmd` (4 apps); log
  `build_final7_task126.log`.
- Gates: `.temp/release_final/final7_126_variant_gates.py` (24-id/PPL q4native/precision/e2),
  `bench_mutex.py` + `bench_guard.py --min-free-mb 8000 --start-min-free-mb 16000 --poll-ms 250`.
- DFlash2 curves/acceptance: `.temp/task116/REPORT.md`, `.temp/task54/` JSONs; task126
  `.temp/task126/REPORT.md`, `IMPLEMENTATION_AND_VALIDATION.md`, `t126v2_*`, `t126_final_mem_*`,
  `.temp/task54/t126_final_srv_*`, `t126_srv_grace_graph_k3.json`, `t126_gate_*`.
- Task119 live: `.temp/task119/live_basic_results.json`, `live_long_results.json`,
  `live_long_results_90k.json`; load launch via `.temp/release_final/task119_launch.py`.
- Task126 live/task127: log `.temp/task119/final7-live-engine2.log`; manifest/SHA in release;
  task122 sanity helper `.temp/release_final/task122_sanity.py`; console `/api/launch/status.json`
  + `/api/engine.json` + direct `/health`.
- Strata v0.2.42: `H:\dshworkfiles\strata-0242\REPORT.md` (+ PREFLIGHT); copy in release docs.
- Task122 graph scope copy/tests: docs/task122...; console `engineGraphDisplayFromInfo`; six
  Finish envs documented in task126 IMPLEMENTATION report.

## 7. Caveats / non-claims

- Finish graph is **not** shipped as default/live; task126 fixes teardown and capture budgeting
  and improves the graph path but C4/C1 bench loss remains. Task126 e2 24-id transient
  0xC0000005 after output (two reruns exact) is residual risk; decode_graph_test link failure
  remains. No new canonical benchmark; no Strata parity claim; Strata task129 is external and
  no image was sent; all-10240 needs 32GB.
- Artifact caveats from task117 (old IQ4_NL token embed, widened MTP Q5_K→Q8_0, old base
  DFlash2 pack, new vision mmproj), DFlash2 k4 from task120 single-rep C1 text curves, live
  long vision samples single-run. DSV41 non-claims carry forward. Final5/final6 absent at task119
  start; old models untouched. Never use the wrong-SHA Xunlei shard1 file.

## 8. Post-handoff correction — task130 (2026-12-25)

Read `task130-prefill-accounting-and-graph-tuning.md` before using the old C4 prefill figures.
The task126 C4 benches under-reported prefill time because the merged prefill path never added
its wall time to `RequestControl::Prefill::elapsed_seconds`; `ninfer_bench` then divided the
prompt by a zero/short single-lane fragment and averaged only the non-zero samples. The 7–8k
“prefill” values were therefore not real: after accounting, C4 4K measures ~589 tok/s per lane
(~2.3–2.4k aggregate), matching the live ~2k experience; warm C1 4K is ~2.0k.

Task130 also batched the graph admission seed to one H2D copy per layer (seed host work
~1.29 → 0.36 ms/round), moved DFlash2 Finish preparation to overlap the eager draft pass, and
avoided starting the O1-only poller for spec graph paths. These do **not** yet make the Finish
or MTP graph beat eager: warmed C1/C4 DFlash2 still lose on total (C1 k4 graph decode 116.3
vs eager 122.7 tok/s; MTP C1 k3 graph 94.4 vs eager 105.2); only C1 k1 decode wins (+3.1%) but
prefill/total still lose. Natural-server C1 k4 graph/eager hashes and acceptance are exact
(`96475b5d9c09b7ef`, 142/451), gates exact. **Keep the six Finish envs off and pack-block graph
on; do not enable Finish/MTP graphs as a default on the evidence at this HEAD.** The full
measurements and remaining device-side/prefill-memory work are in the task130 report.

## 9. task131 follow-up — Strata prefill and opt-in graph wins

Read `task131-strata-prefill-and-graph-tuning.md`. Strata's 7757 C4 prefill is the sum of serial
per-prompt active rates over 261k-token prompts (`Σprompt_ms/wall=0.767`), not four simultaneous
lanes; the 4K 2k figure is a first/only-chunk figure. The largest confirmed lever is the expert
pool: EC14900→17000 raised C1 114,688-token prefill 3400→4810 tok/s (+41%) and 4K warm
1980→2624 (+32.5%); EC15700 + QSA slots32768 cut C4 4K bench total 10.29→9.15 s. Raising EC
blindly overcommits C4 (EC17000 state4 governor) and MTP (EC17000 WDDM), so keep it a gated
recipe (state1/C4 natural wall 8.88→8.35 s with EC15700, free 1852 MiB, governor 0).

Two opt-in graph improvements are now in source (both default off): `NINFER_POOL_NODE_FUSE=1`
cuts Finish-graph nodes 1817→1657 and improves natural C1 graph+eager decode 80.6→85.6 tok/s with
exact hash `96475b5d9c09b7ef` (142/451); `NINFER_MTP_GRAPH_ROUND=1` restores the merged Round
graph (94.4→98.1 tok/s bench; natural C1 91.5 vs eager 89.5, hash `64c3ffa335f705ec`, 148/319).
Controlled C4 warmed bench still favors eager for DFlash2, and MTP Round C2/C4 was not rerun; keep
the six graph envs off in live and treat these as opt-in wins, not a new default.

## 10. task132 correction — EC is controller-driven, not a default tier

Read `task132-controller-dynamic-pool-and-graph-followup.md`. The task131 EC15700/17000 A/B
is evidence about the pool's effect, not a proposal to hard-code a tier. The controller already
owns growth: `SlowPoolDial` steps +512 MiB on miss cost (Auto 60 s, Performance 30 s, Stable never
grows) through the idle resize contract; the tuned EC14900 start has a real VMM ceiling of
**15999 MiB** (startup now logs `attached at 14800 MiB (ceiling 15999 MiB)`). task132 wires the
actual ceiling into param_bus (replacing the stale 19456), feeds WDDM pressure into the dial so a
grow cannot land against pressure, and resets the dial epoch after a shrink. Downward q4native
shrink is still blocked by the static host seat floor and needs a seat replan; QSA slots/window
are still construction-time allocations.

Also: the shared-expert early-fill graph experiment regressed controlled C1/C4 arms and was
reverted; prefill host-tier union prewarm is only a documented hypothesis pending the
`NINFER_PREFILL_GPU/STAGE/SPLIT` diagnostic. Live remains restored final7 PID 79864; source
`build-win` contains the controller wiring, not a release/default change.

## 11. task133 final gate — controller-owned base capabilities

Everything above about env "opt-in" is superseded for the release: **controller and engine own
these as base capabilities; no env feature list in console/recipe**, only explicit `=0` opt-outs.
See `task133-controller-base-capabilities-release.md`. Static-seat WDDM shrink/grow is default
on all static-host-seat models, with `wait_for_progress` lease release and defer-retry; QSA
window/slots have a real runtime resize executor; alias excess trades QSA slots for a measured
pool step only under controller conditions. Graph services, node fuse, batch1-only Finish and
MTP Round are generic defaults for supported backends; admit-low kernel restores seat parity.
Natural C1/C4 both win with no graph env; C4 warmed bench is still +3–4% (recorded, not hidden)
and precision lacks static-placement prerequisites. Final HEAD and release metadata are in the
manifest; build/tests/24-id/PPL and live restore are in the manifest task133 block.
