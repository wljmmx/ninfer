# final7 in-place task126/127 deploy + task128 handover report — 2026-12-25

Deployed task126 (`e02f46a5f7e9aaaa5a6346e057c76c0971c30720`) into final7 in place after
task129 released the GPU; runtime source HEAD = e02f46a5f. Previous final7 manifest
`5c620791…bd234f`. Exes rebuilt 08:36:28–46 +08; docs/console for task126 are source/report
only (no console change). Final7 deployment includes task126 reports, task129 Strata report +
preflight, and task128 handover.

## Final7 package

- **82 files, 2,143,415,003 bytes**, **81 SHA256SUMS entries all verify**, no unlisted files.
  docs22; console unchanged from task122.
- **Manifest SHA-256 `5a712bd43000df13e52237fa639161a69ea57d87211feea36976f6f4411c7796`**.
- **SHA256SUMS.txt SHA-256 `7a79505144cca03c357a3af041e5b5d2ae941ad1a642424ae3e11dcabf6411ec`**.
- Exes: ninfer `6ad98b78fc23311f4cf0e3dd903b5498481fcc411fa4581488c59286f88565da`;
  serve `5b093ab2f4bf9cfcb5fdffc72aa67062cd2ae3241ac755d9d74e7246894b4e4f`;
  ppl `5de1c0972a17dc112cb49c494c00a9384c3f63ba01d9d292694badc4b02ee1cb`;
  bench `86fd95de489028e7bf371bab70db4f73c509c56602613ec6abca08c89e272803`.
- DSV41 unchanged: `fa5bddd5…3c1470` / `5ce38777…ba22`; artifact unchanged:
  `958428b9…ae69` + part `0597e0bf…effc`.

## Gates and live state

- 24-id/PPL post-task126 rebuild exact: q4native `1441 0.161607 1.175399`, precision
  `1441 0.163670 1.177825`, e2 `1441 0.161579 1.175366`; guard min_free14802.6 MiB,
  killed=false, 93.9 s. Console loop/state/env, sidecar8, recipe, inline3 OK.
- Live restart via console: stopped prior engine 76608 (lead had already stopped it); started
  task126 engine **72504** at 08:39:04 +08, ready 08:39:14. Console PID **18940** unchanged.
  `/health` ok; sanity chat `OK`; tuned preset applied 43 env (EC14900); `[pack-graph] captured
  seq=0 rows=8`; **0 `[pf-mirror]` lines**; **DFlash2 Finish graph OFF — six graph envs unset,
  no --eager, no Finish graph envs in launch**; no WDDM governor enter in this launch.
- Exact launch: abliterated `.ninfer`, 262144 context, C4, prefill4096, rk4v4, `--vision
  --spec dflash2 --draft-tokens 4 --controller-mode auto --kv-capacity auto
  --kv-residency-slack-mib auto --kv-evict auto --preserve-thinking --default-max-tokens 32768`.
  Left running (console http://127.0.0.1:8099/, engine http://127.0.0.1:11438/).
- Log `.temp/task119/final7-live-engine2.log` (08:39:04 segment).

## Task126 fix summary / non-approval

- Teardown: stop/join graph and seat-upload workers + pointer clearing before Program/member
  destruction; all graph bench arms rc0; graceful CTRL_BREAK server graph k3 rc0 (accepted142/339).
- Capture: budget 640+32*(B-1) = C1 640/C2 672/C4 736/C8 864 MiB; final measured C1 472.6,
  C2 316.4, C4k1 588.3, C8 764.0 (C8 test-only state slots8).
- Perf: prepare ~2.95–3.04→~1.27–1.45 ms, ensure ~1.94→0.21 ms via batched pinned staging,
  single ensure + cheap rebase. Still C1 bench k1/k2 win only (k3–k7 −2.8..−4.6%), natural C1
  5/7 wins, C4 bench loses every k (−7.7..−19.8%, k5–7 partial capture). Finish graph NOT
  approved/default/live; all six envs stay off.
- Residual: e2 24-id first task126 invocation 0xC0000005 after output; two clean reruns exact;
  task127 post-rebuild gate clean rc0. decode_graph_test link failure remains; C4 concurrent
  harness nondeterminism remains.

## Task128 handover / Strata task129

- `docs/maintainer/handoff-performance-2026-12-25.md` included in repo and release docs (docs22).
  It has current state/artifact/PIDs, measured baselines (DFlash2 k4 curves, no-spec, canonical185
  context caveat), task126 root cause/fix/results, memory math/full-residency, prioritized P0–P4
  roadmap for simultaneous target+draft graph (target-only Finish, full-round only after 3 host
  syncs/PLE/mask/handoff fixed; MTP six-env tuned spec graph), gates, commands/evidence,
  risks/non-claims.
- Strata v0.2.42 same-model (task129; external, not our release): C4+vision 7690/10240=75.1%
  resident (not full), prefill7757.2 tok/s/lane, decode62.7/lane agg237.8, wall175.92 s; C1
  vision 9255/10240=90.4%, prefill7704.3, decode129.9, wall34.548 s; C4 no-vision 7760 slots,
  prefill7537.7, decode61.9/agg231.0, wall182.452 s. Vision CPU/RAM only (enabled, no image
  sent); all10240 requires 32 GB; PLE lock error1314 fell back to touching pages. Report copy
  `docs/strata-v0.2.42-qwen4-abliterated-REPORT.md` + PREFLIGHT.
- Reports copied: docs/task126-REPORT.md, task126-IMPLEMENTATION_AND_VALIDATION.md, task129
  report/preflight, handover; release notes updated. No new canonical benchmark; all prior
  task117/119/122 limits carry forward. Source push to origin master fast-forward follows.
