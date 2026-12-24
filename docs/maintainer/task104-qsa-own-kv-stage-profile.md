# task-104 — MTP QSA own-KV: per-stage cost and why C1 is slower

Status: analysis only; **QSA stays OFF by default**. No algorithm/default change.

## Instrumentation

Two opt-in diagnostics were added on top of the task-100 QSA path (zero work unless their env is
set):

- `NINFER_MTP_QSA_PROFILE=1`: CUDA events bracket the MTP QSA helper stages; each helper call
  records `iq` (indexquery projection), `ik` (index key projection), `prepare`
  (`qsa_prepare`), `indexer` (`qsa_indexer` top-512 selection), `sparse`
  (`qsa_sparse_gqa`), and `tail` (`qsa_tail_extract`). `prepare` is a fused op: it contains
  main query/key RMSNorm+RoPE and cache encode plus index-key norm/RoPE/grouping/tail;
  it cannot be split further without changing the kernel.
- `NINFER_MTP_QSA_SNAPSHOT_PROFILE=1`: host wall time of the Draft-phase per-lane tail D2H
  snapshot (`784` bytes/lane at C1), its `cudaStreamSynchronize`, and the H2D restore enqueue.
  This is measured **without** the helper event profiler so the snapshot wait is not hidden.

The helper profiler inserts `cudaEventSynchronize` after each helper call. Its `wait_ms` is an
instrumentation artifact and is not used below. GPU stage times are CUDA event elapsed times;
`submit_ms` is host time to submit the helper (not the sync wait). Wall numbers in the tables
come from separate un-profiled runs.

## C1 long request (prompt 4,034; MTP call width 4,027; 256 new tokens)

Event-profiled helper totals inside the measured request:

| stage | prefill (1 call) | decode (322 calls) | total |
|---|---:|---:|---:|
| index q projection | 0.089 ms | 2.156 ms | 2.245 ms |
| index k projection | 0.025 ms | 1.679 ms | 1.704 ms |
| `qsa_prepare` | 0.093 ms | 3.106 ms | 3.199 ms |
| `qsa_indexer` top-512 | 0.433 ms | 7.597 ms | 8.030 ms |
| `qsa_sparse_gqa` | 13.034 ms | 14.812 ms | 27.846 ms |
| `qsa_tail_extract` | 0.005 ms | 1.302 ms | 1.307 ms |
| **GPU total** | **13.680 ms** | **30.659 ms** | **44.339 ms** |
| host submit | 0.590 ms | 26.782 ms | **27.372 ms** |

Snapshot-only run (no helper event sync): 106 snapshots, `784` bytes/lane, total **27.904 ms**
(27.551 ms enqueue incl. pageable D2H + 0.353 ms sync); restore enqueue **0.804 ms**.

**Total explicit QSA-path cost: 100.4 ms = 1.95 % of the 5.14 s C1 wall.**

The displaced dense MTP path (from the full C1 nsys kernel names) is only **5.089 ms**
(int8-KV attention 2.83, qsa-merge/attn 0.90, q norm/RoPE 1.01, sigmoid 0.28, append 0.05;
for reference, QSA `prepare` absorbs the norm/RoPE work in its 3.20 ms). Net GPU cost is therefore
about 39 ms; the remainder of the direct cost is helper host submission and the tail snapshot.

### Short-context control (354-token prompt, 128 new tokens)

Same protocol, 347-token MTP call: 1 prefill call + 142 decode calls. GPU total **12.264 ms**
(prefill 0.279; decode: iq 0.945, ik 0.737, prepare 1.592, indexer 2.084, sparse 6.058,
tail 0.563), helper submit **13.387 ms**, 46 snapshots **6.063 ms** + restore **0.373 ms**
= **32.1 ms explicit cost (1.1 % of 2.81 s)**. Dense wall 2.79 s vs QSA 2.81 s, same output
hash `6933310570e8ed4f`, same acceptance 81/135.

## C1 / C4 / graph summary

| arm | dense wall | QSA wall | QSA helper GPU | helper submit | snap+restore | explicit total |
|---|---:|---:|---:|---:|---:|---:|
| C1 eager, long | 4.21 s | 5.14 s | 44.3 ms | 27.4 ms | 28.7 ms | **100 ms** (~2 %) |
| C1 eager, short | 2.79 s | 2.81 s | 12.3 ms | 13.4 ms | 6.4 ms | 32 ms (~1 %) |
| C4 eager | 25.76 s | 26.71 s | 176.4 ms | 98.7 ms | 62.4 ms | 337 ms (~1.3 %) |
| C4 graph | 17.70 s | 17.70 s | 179.4 ms | 99.9 ms | 66.4 ms | 346 ms (~2 %) |

C4 stage totals are across all four lanes/requests; the helper runs **per lane** (`batch=1` in
every call, 1,171 decode calls for C4): prefill `sparse_gqa` ~52–53 ms across four prompts;
decode totals ~120–124 ms. The snapshot path is 385 calls, 784 B each, ~63–66 ms total.
Governor entries: 0 on every run. Free-after is ~60–130 MiB lower for QSA at C4 (e.g. dense
~1.37 GiB vs QSA ~1.24–1.31 GiB; noisy owing allocator/workspace state).

## Why the C1 long wall is 0.93 s higher: target trajectory, not QSA compute

Full C1 nsys traces (same server/warmup shape; request hashes match the normal runs):

- total GPU kernel time **3,414.1 ms dense → 4,255.3 ms QSA (+841.3 ms)**;
- kernel instances **80,441 → 108,709 (+28,268)**;
- `token_gate_up` **2,847 → 3,907 (+1,060)**; `token_down` **2,767 → 3,827 (+1,060)**;
- NVTX GPU projection `decode.mtp.target`: **1,854 → 2,862 ms (+1,008 ms)**; draft range
  187 → 264 ms (+78 ms); per-request server log `decodehost` 2.6 → 3.5 s, `decodewait`
  stays ~0.2 s.
- QSA-exclusive kernel names total only **38.97 ms**; dense-only attention kernels total
  **5.09 ms**; event-profiled helper total 44.34 ms. The remaining ~800 ms is not QSA math.

The extra work is the shared target model's dynamically routed MoE/small-token path: once the
QSA draft produces a different accepted token sequence, the generated 256-token trajectory is
not the same as dense's; the target verify workload runs more small-token MoE kernels. This is
not a QSA-selection or attention-kernel defect. It also means the C1 long "QSA is +22 %" wall
comparison is **confounded by content/trajectory**, not a fixed QSA overhead.

Direct confirmation from identical-trajectory controls:

- **C1 max-new32** (same prompt): dense and QSA emitted the same hash `33f03258b1fd9d2e`, same
  acceptance 16/41, and walls were dense 1.77/2.00 s vs QSA 1.84/1.85 s — no QSA penalty.
- **short 354-token** (same hash `6933310570e8ed4f`, same acceptance): 2.79 vs 2.81 s.
- nsys smoke at 32 tokens had only +26 ms total GPU difference between arms (consistent with
  the measured QSA helper cost), not the +841 ms seen when the 256-token trajectories diverge.

## Memory / workspace

- Permanent MTP QSA index plane: **4,098 pages × 4 KiB = 16.0 MiB** at C1, **18,729 pages =
  73.2 MiB** at C4; plus 4×784 B tail slots at C4 (3.1 KiB) and tiny decode metadata.
- `qsa_roots` workspace at T=4,027: **45.3 MiB** (`index_query` 4.1, `index_key` 1.0,
  `attention` 33.0, `block_ids` 8.2, `block_counts` 0.02, `record_keys` 1.0,
  `record_rope` 0.05 MiB; these are shared/priced scratch, not extra per-lane copies).
  Indexer/sparse-GQA scratch was already priced in `mtp_qsa_scratch` (task-100).
- The allocations are arena pointer bumps per pass, not per-token `cudaMalloc`; the measured
  helper host submit is only 27 ms on C1. Observed free_after reduction at C4 is in the same
  60–130 MiB range as the index-plane deltas above, with allocator noise; no governor pressure.

## Verdict

The user-visible C1 regression is real for that generated trajectory, but low-level accounting
shows **QSA own-KV's direct work is only ~100 ms (2 %) of C1** and ~0.3 s (1–2 %) at C4. Even
making every QSA stage free would leave most of the C1 long gap, because it is in the target
verify trajectory/MoE work after the draft outputs diverge. Conversely, when the trajectory is
the same (matched 32, short prompt), QSA has no measurable wall penalty; C4 graph is parity.

**Decision: do not spend a slot micro-optimizing QSA attention kernels; keep `NINFER_MTP_QSA`
OFF by default.** The largest QSA-specific GPU pieces are sparse-GQA (27.8 ms C1, 112 ms C4)
and indexer top-512 (8 ms C1, 30 ms C4), followed by the 28/66 ms tail snapshot; all are too
small to explain the regression. A future attempt would need to address speculative-verify
trajectory determinism/content divergence (or large target-path savings), not QSA selection.

Evidence: `.temp/task72/t104_qsa_stage_profile_summary.json`,
`.temp/task72/t104_prof2_c1_qsa.err`, `.temp/task72/t104_snap_c1_qsa.err`,
`.temp/task72/t104_short_qsa_prof.err`, `.temp/task72/t104_prof_c4_eager_qsa.err`,
`.temp/task72/t104_prof_graph_c4_qsa.err`,
`.temp/task72/t104_nsys_c1_{dense,qsa}256.nsys-rep` and exported `*_cuda_gpu_kern_sum.csv`.
`NINFER_MTP_QSA_SELECT_TRACE` evidence from task-103 remains in
`.temp/task54/t100_mtp_select_trace.err`.
