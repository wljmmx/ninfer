# final7 in-place task122 report — 2026-12-25

Task-122 deploy (lead GO). Updated **`R:\infer-a3b-release-20261224-final7`** in place; stopped
live engine PID 78764 via console, rebuilt from current HEAD, ran quick gates/sanity, restarted
the abliterated service with the same arguments, left running. No task122 change to arithmetic
or defaults beyond the diagnostic log gate and console display.

- Runtime/source HEAD: **`583ae275de13ba02a305ba7299ed7910b45c0b39`** (task122 on task119
  `ea7f85bfc`, task117 `6d8d0f6bd`, task121 `3abdb657f`, task116 `3e98e1641`). Docs commit follows.
  Worktree clean before docs commit.
- Previous final7 manifest SHA: `e8b2adb88b5ef724a05ae1098058fc7d3dfa32c92d64260c11d30c8d0fc9224c`.
  Prior task119 backup remains `.temp/release_final/final7_pre119_backup`; final5/final6 absent at
  task119 start.

## Updated package checksums

- **77 files, 2,143,324,617 bytes**, **76 SHA256SUMS entries all verify**, no unlisted files.
  docs/17 (added task122 report); console adds `test_console_control_state.mjs`; release notes updated.
- **Manifest SHA-256 `5c6207912812681216c746cb6da3ccc2faddd26f1854177776b2889ba1bd234f`**.
- **SHA256SUMS.txt SHA-256 `02822e44172527bb4596bdcf3cd4a8d2fb966924d275d2f57d471cccced3307a`**.
- Exes rebuilt at 07:19:21–40 +08:

| program | bytes | mtime +08 | SHA-256 |
|---|---:|---|---|
| `ninfer.exe` | 467,439,616 | 07:19:21 | `66cb79c45435cf8ffdce0ff3f20d02136e4262b6281c4908d87d319b791fa54c` |
| `ninfer-serve.exe` | 469,215,744 | 07:19:31 | `6c39db3520359332d181394ee4c9c47379274403988f8ba3e827f3b992a0f3b1` |
| `ninfer-perplexity.exe` | 465,541,120 | 07:19:36 | `665b4d35134113a20e3777c2c86bd0949a86e63040529fabdc5b0bc9dab1422d` |
| `ninfer_bench.exe` | 466,797,056 | 07:19:40 | `50d66d2a877900c22b56a3a92a5083e4b932662e33966587b5487cfa0e1f0b90` |

- Console `console.html` SHA-256 `48b4b2173d633e3b4a938bcbb6103e795d11454f7a0a8060d22a18ca851baf21`
  (task122). DSV41 wheel/engine unchanged: `fa5bddd5…3c1470` / `5ce38777…ba22`.

## What task122 changed

- **pf-mirror summary is default off** (`ExpertStream::gh1_report`): historical every-8-call
  `[pf-mirror]` prints are now behind `NINFER_PF_MIRROR_LOG=1` (non-empty other than 0), with
  `NINFER_PF_MIRROR_LOG_EVERY` default64 and `NINFER_PF_MIRROR_LOG_MIN_MS` default1000 (0
  disables time gate). `sync_slot_mirror` sync remains unconditional/unchanged; disabled log
  skips only counter readbacks/print. No arithmetic/default change.
- **Console graph display**: `renderInstanceLive()` routes both graph cells through
  `engineGraphDisplayFromInfo()` and reads `speculative.backend`; DFlash2+`engine.cuda_graph=false`
  shows whole-step target/spec eager while the separate DFlash2 pack-block draft graph is
  default-on (`NINFER_DFLASH2_PACK_GRAPH=1`, =0 debug opt-out); MTP+false shows MTP target/spec
  eager and experimental old tuned-mtp-only spec graph; MTP+true marks experimental spec graph;
  no-spec keeps old wording. Page never adds `--no-cuda-graph`. Display only.
- `test_console_control_state.mjs` extended for DFlash2/MTP/no-spec/missing backend cases and
  packaged into `console/`; console README and task122 report included in `docs/`.

## Gates/sanity after task122 rebuild

- **24-id/PPL exact all three**: q4native `1441 0.161607 1.175399`; precision `1441 0.163670
  1.177825`; e2 `1441 0.161579 1.175366`; guard min_free15162.4 MiB, killed=false, 94.4 s.
- Console loop/state/env OK (including task122 graph-scope assertions); sidecar8 OK; recipe
  `controller recipe: ok`; inline scripts syntax3 OK.
- Live sanity after restart: `/health` → `{"status":"ok"}`; quick chat `OK`; console page HTTP200
  contains task122 `engineGraphDisplayFromInfo`; new launch log has **0** `[pf-mirror]` lines;
  tuned preset applied 43 env (`NINFER_EXPERT_CACHE_MB=14900`); `[pack-graph] captured seq=0
  rows=8`; no DFlash2 Finish graph enabled.

## Live service — left running

- Console PID **18940** unchanged, **http://127.0.0.1:8099/** (0.0.0.0:8099).
- Engine PID **76608**, **http://127.0.0.1:11438/** (0.0.0.0:11438); old PID 78764 stopped
  via `POST /api/launch/stop`; relaunched 07:22:08 +08, engine ready 07:22:19 +08; launch
  status running=true/alive=true; `/health` ok.
- Same abliterated model and args: `--max-context 262144 --max-concurrency 4 --prefill-chunk
  4096 --kv-dtype rk4v4 --vision --spec dflash2 --draft-tokens 4 --controller-mode auto
  --kv-capacity auto --kv-residency-slack-mib auto --kv-evict auto --preserve-thinking
  --default-max-tokens 32768`; tuned preset `NINFER_CONSOLE_TUNED=1` (43 envs); no
  `--no-cuda-graph`; DFlash2 Finish graph NOT enabled. Log
  `H:\TeleAgentWorks\qsa\.temp\task119\final7-live-engine2.log` (new launch segment; 0 pf-mirror
  lines).
- Task119 long-vision results (76,104→white, 90,104→White; DFlash2 2/4) were measured on the
  task119 exes; task122 exes differ only in the diagnostic logging gate and are not re-labelled
  as new benchmarks. No new canonical benchmark claimed.

## Limits

Task122 is diagnostic log gating + console display only; no arithmetic/default/perf change.
Task119/task117 limits carry forward (old IQ4_NL token embed, widened MTP Q5_K→Q8_0, old base
DFlash2 pack, k4 single-rep choice; DSV41 non-claims). The source push target is
`origin master` fast-forward; no branch/no force.
