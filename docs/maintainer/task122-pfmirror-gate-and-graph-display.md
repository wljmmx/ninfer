# task122 — [pf-mirror] log gate and explanatory CUDA Graph display

Date: 2026-12-25. Live final7 service PID 77220 (`R:\infer-a3b-release-20261224-final7`)
was left running; no GPU benchmark or service restart was performed for this task.

## [pf-mirror] summary is now opt-in

`ExpertStream::gh1_report()` previously copied the two device miss counters back to the host and
printed the `[pf-mirror] banks=...` summary once every 8 calls, on every production run. The
summary is diagnostic only. The slot-mirror synchronization (`sync_slot_mirror(stream)`) is still
unconditional and unchanged; a disabled log only skips the two counter read-backs and the print.

Knobs:

| variable | default | meaning |
|---|---|---|
| `NINFER_PF_MIRROR_LOG` | unset/off | `1` (or any non-empty value other than `0`) enables the summary |
| `NINFER_PF_MIRROR_LOG_EVERY` | `64` | print at most once every N `gh1_report()` calls (>=1) |
| `NINFER_PF_MIRROR_LOG_MIN_MS` | `1000` | minimum wall-clock interval between summaries; `0` disables the time gate |

Example: `NINFER_PF_MIRROR_LOG=1` gives at most one summary per 64 reports and per second.
Tight diagnostics can use `NINFER_PF_MIRROR_LOG=1 NINFER_PF_MIRROR_LOG_EVERY=8
NINFER_PF_MIRROR_LOG_MIN_MS=0`.

## Console graph status explains both scopes

`engine.cuda_graph` is the whole-step/target graph flag, not "any CUDA graph". In the live
control panel `renderInstanceLive()` now renders `p-graph` and `d-graph` through
`engineGraphDisplayFromInfo()`, which also reads `/monitor/info.configuration["speculative.backend"]`:

- **DFlash2 + `engine.cuda_graph=false`**: label says whole-step target/spec eager while the
  separate DFlash2 pack-block draft graph is default-on (`NINFER_DFLASH2_PACK_GRAPH=1`; `=0` is
  the debug opt-out only). This is the normal final7 DFlash2 configuration.
- **MTP + `engine.cuda_graph=false`**: label says MTP target/spec graph eager; the MTP spec
  verify+accept graph is experimental and requires the old tuned preset + `--spec mtp` +
  `NINFER_SPEC_GRAPH=1` (the other eight tuned preset keys are required too).
- **MTP + `engine.cuda_graph=true`**: marked as the experimental MTP spec verify+accept graph.
- No speculation / unknown backend: the original `engine.cuda_graph` on/off wording remains
  (with `backend=<name>` in the detail when published). Missing fields still read `未发布`.

The page still never adds `--no-cuda-graph`; this is display only. Tests:
`node tools/console/test_console_control_state.mjs` covers DFlash2/MTP/none/missing backend cases
and asserts the live renderer uses the explanatory helper for both graph cells.
