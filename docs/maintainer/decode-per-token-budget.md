# Decode throughput: where the per-token time goes

Status of the single-stream decode target (100 tok/s on one sequence, no MTP) as measured on the
RTX 4090 box. Numbers are `[tok]`/`[stage]` from the engine's own counters unless a profiler is
named. Everything here is per **token**, 48 layers, Qwen4 27B IQ3_XXS.

## Shape of a token

| segment | ms | note |
|---|---|---|
| GPU busy | 12.8 | 1,060–1,272 kernel launches, measured with nsys kernel sums |
| GPU idle inside the round | ~5 | per-layer router → ids → host decision handoffs |
| host submit (`[stage] round`) | 17.7 | wall on the step thread: launches + route ids + ffn layout |

`host_submit ≈ gpu_span` (17.7 vs 18.2): the step thread is the pacer, and the GPU waits on it at
every layer boundary. The handoff is structural: layer L+1's expert GEMM cannot be enqueued until
L's router has produced ids **on the host**, because the host decides which experts are missing from
the device pool (73,728 experts do not fit: ~45 GB against 24 GB of VRAM).

## What is committed

| commit | change | measured |
|---|---|---|
| `e7a1dc812` | PLE deferred wait | −13.1 ms/token |
| `44a20e8ce` | device pool default 15,000 → 16,000 MiB | host-only bank 3 → 1, 16 → 27 tok/s |
| `36384bee9` | `NINFER_EXPERT_RESIDENCY=hot` (sticky windows for decode) | 38.2 → 27.5 ms/token steady |
| `96b57c632` | hot made default | 25.0 → 32.5 tok/s, prefill neutral |
| `6eb6a7271` | state-image slots 2 → 8 | 8-way 46.5 → 79.6 tok/s |
| `a28022dd1` | tier backfill `auto` (multi-round only) | single stream 0, c=8 +3.4 % |
| `b7ab36650` | probe `getenv` caching | −2.5 % host submit |
| `e2511b344` | `DEVROUTE` placement coverage fix | correctness only; the arm itself is not a win |
| `a657647b5` | **async upload hand-off** | decode 35.2/35.8 → 36.2/36.1 tok/s, prefill neutral |

### The async hand-off (`a657647b5`)

`submit_upload_turn` used to block in `stage_wait_blocks` until the preparer had copied the turn's
expert images into its pinned slab. It now hands the copies to the copy stream and parks that stream
on a **mapped-pinned word** the preparer stores (`cuStreamWaitValue32`, generation per slab), so the
fill runs under the previous layer's GPU work.

Two defects, both of which hung the process, are worth remembering:

* **A turn with no host work must stay synchronous.** If every source of a turn is already pinned
  there is nothing for the preparer to do, so a turn marked asynchronous waits on a word nobody
  stores. The mark now happens after the "has host work" check.
* **An event can only be waited on after it is recorded.** `cudaStreamWaitEvent` binds to the most
  recent record *at the time of the call*, so "queue the wait, then let another thread record" is a
  no-op. The signal has to be a memory word polled by the device; that is why the gate is a mapped
  pinned `uint32` and not an event.

`NINFER_UPLOAD_ASYNC=0` restores the blocking submit. `NINFER_ASYNC_TRACE=1` prints the flag address
and one line per gate; `NINFER_UNBUFFERED=1` (apps/cli) makes stderr line-buffered so a hang leaves
its tail in the log.

## What is excluded (measured, do not re-try)

| idea | why it fails |
|---|---|
| union freeze of the decode step's experts | pool is 171 seats/bank; the K-step union is 100 % dirty at every K ≥ 1; the union of 199 steps is 11.8 GiB and only an oracle (knowing all future routes) gives 0 dirty |
| `DEVROUTE` (device-side route consumption) | correctness fix works (`e2511b344`) but the arm is ±0 steady and −33 % on short runs: the covered fast path already skips 59 % of layers' layout, and the verdict + 38 % fallback eat the ids saving |
| event-based read-done gate | see above: an event cannot be waited on before it is recorded |
| shape-pipelined lockstep, zero-copy artifact banks, defer-reduce, prefetch at fill | see `v13-prefill-3500-review-and-plan.md` §11–§13 |

## Next levers, in order of expected size

### The `ggml_linear` 3× gap is reproduced, and it is not the kernel

`H:\dshworkfiles\bench_ggml_gemv.cu` runs the shipped `gemv_row<9>` itself (`gemv_v0`, same
`grid=(n+3)/4`, same 128 threads, same 4 warps per block) over a 3.9 GB DRAM-streamed buffer and gets
11.65 µs for n=6144/k=2560 (580 GB/s); the engine gets 30.02 µs for the same launch. So the kernel
body and the launch geometry are already the fast ones — the difference is in how the engine calls it,
and the candidates are alignment of the weight rows (the bench allocates a fresh 256-byte-aligned
buffer; the engine's rows sit inside a packed tensor), the concurrent copy stream, and the fact that
the engine re-reads a different 8.8 MB slice every call while the bench cycles a fixed footprint.
That is the first thing to measure next: run the same bench over a tensor carved from a real artifact
layer rather than a fresh allocation.

### The ceiling this arithmetic puts on the target

12.8 ms of GPU work per token is a hard ceiling of **78 tok/s** even if the host were free. 100 tok/s
is 10.0 ms, so the target needs **both**:

* `ggml_linear` 5.17 → ≈2.5 ms (its 193 GB/s of a 1,008 GB/s peak at 1.0 GB/token), and
* the per-layer sync gaps ≈5 → ≈0.5 ms, which means the host spends ≤10 ms per token: today 7.6 ms of
  it is 1,060–1,272 kernel launches alone.

Neither is a parameter. Anything that only trims the host leg moves the number by ~1 ms/token, which
is what the async hand-off above measured; the two items below are what the target actually needs.

1. **Kernel efficiency in `ggml_linear`** (5.17 ms/token, 193 GB/s of a 1,008 GB/s peak, while the
   same GEMV standalone reaches 580–717 GB/s). `ncu` replay aborts on this engine, so the next step
   is a code-read of `ggml_gemv.cuh`'s per-group decode against the standalone harness, not another
   parameter sweep (`kWarpsPerBlock` 1 vs 4 is already measured neutral-to-worse).
2. **Per-layer dense-segment graphs**: ~1,060 launches cost ~7.6 ms of host time; a graph per layer's
   dense prefix is the only way to take it without touching the split path's sync.
3. **Hide the router→ids gap**: with the upload hand-off asynchronous, the only remaining wall at the
   layer boundary is the router result. A speculative next-layer plan (P3m) is byte-neutral only if
   the prediction is cheaper than the route set, which it was not at 2.4×; re-measuring it after the
   hand-off change is cheap and is the last structural option before accepting the sync.

### Alignment is ruled out (measured)

The same bench with the weight pointer shifted by 0/8/16/64 bytes (H:\dshworkfiles\bench_off.cu, BENCH_OFF) gives gemv_v0 545.3 / 539.6 / 541.2 / 541.0 GB/s and the pure-read floor 622.1 / 553.2 / 525.7 / 557.0 GB/s. A misaligned row start is therefore not what makes the engine 3x slower. What is left is the concurrent copy stream (the decode token still moves ~80 MB of experts per token while these launches run) and the fact that the engine's activations are read from a different tensor each layer; the next measurement is the same bench with a copy stream running underneath.

### The concurrent copy stream is ruled out too (measured)

H:\dshworkfiles\bench_cc.cu runs the same gemv_v0 with a 64 MB host-to-device copy queued on a second stream for every iteration (BENCH_CC=1): 511.5 GB/s without and 544.7 GB/s with. A copy engine streaming underneath does not slow this kernel down, so the decode token's ~80 MB of expert H2D is not what makes the engine's launch 3x longer either.

Two hypotheses remain, and they are cheap to separate: (a) the engine's ow_bytes is padded past the encoding's payload (the kernel walks weights + warp * row_bytes, so padding is read and paid for), which would make the same launch touch more bytes than the 8.8 MB the bench assumes; (b) the 30.02 us is the engine's *average* over launches that include the tail-block columns=2 shapes. Printing ow_bytes against the encoding's payload size for the n=6144/k=2560 calls answers (a) in one run.

### ow_bytes padding is ruled out as well (source read)

src/ops/linear/ggml/ggml_linear.cu:121 computes launch.row_bytes = w.k / geometry.block * geometry.type_bytes - the encoding's own payload per row, not a padded stride. So the kernel reads exactly the 8.8 MB the bench assumes for n=6144/k=2560/IQ4_XS, and hypotheses (a) and (b) above are both closed: the launch geometry, the alignment, the copy engine, the row stride and the bytes moved all match the bench that measures 545 GB/s.

What is left is the *environment* the engine runs the launch in, and only two differences survive: the GPU is at a sustained-load clock state rather than boost (the bench runs in short bursts), and the launch shares the device with the rest of the decode step's kernels on other streams. Both are measurable with the tools already in hand - a clock sample during a decode run, and the same bench with a concurrent compute kernel instead of a copy.

### Clock state is ruled out (measured)


vidia-smi --query-gpu=clocks.sm sampled every 300 ms while the bench ran (4 samples, avg **2,021 MHz**) and while a decode ran (51 samples, avg **2,487 MHz**): the engine runs at a *higher* SM clock than the bench, so a sustained-load clock drop cannot explain 545 vs 193 GB/s.

That leaves one hypothesis standing: the launch shares the device with the rest of the decode step's kernels on other streams, so its wall duration is stretched by occupancy contention. It is also the only hypothesis that is consistent with everything measured so far, and it is directly testable - run the bench with a concurrent compute kernel (not a copy) and watch whether 545 GB/s falls toward 200. If it does, the conclusion for the target is that the per-launch bandwidth is not a kernel property at all: the decode step is limited by how many independent streams are competing for the same SMs, and the lever is serialising or fusing them, not tuning gemv_row.

## Where the linear time actually goes: launch shape, not the dot product

`NINFER_LINEAR_BYTES=1` counts what `ggml linear` asks the device to read (instrumented in
`prepare()` of `src/ops/linear/ggml/ggml_linear.cu`). A 200-token decode run reports, per token:

| rows n | calls/token | bytes/token | bytes/call |
|---|---|---|---|
| 6144 | 95.7 | 0.928 GB | 9.7 MB |
| 2048 | 71.8 | 0.250 GB | 3.5 MB |
| 2560 | 12.2 | 0.148 GB | 12.2 MB |
| 512  | 23.9 | 0.023 GB | 0.94 MB |
| total | 204 | 1.32 GB | 6.6 MB |

The same kernel, same buffer class, measured standalone at each of those shapes
(`H:\dshworkfiles\bench_cc.cu`, 108 MB buffer streamed from DRAM, 200 iterations):

| n | gemv_v0 | read_only |
|---|---|---|
| 6144 | 545 GB/s | 609 |
| 2560 | 415 | 271 |
| 2048 | 325 | 419 |
| 512  | **64** | 119 |

So the shipped 5.17 ms/token is not one slow dot product; it is a mixture whose per-launch
efficiency ranges from 545 GB/s down to 64 GB/s. Weighting the table above by bytes gives
1.70 + 0.77 + 0.36 + 0.35 = 3.18 ms of pure DRAM time, i.e. 62% of the measured 5.17 ms; the
rest is launch ramp and queueing.

Two hypotheses were tested and rejected before this one:

* SM contention. A dependency-chained FMA burn on a second stream, occupying 8 / 32 / 64 / 128
  SMs, drops the 6144 shape to 461 / 384 / 428 / 451 GB/s (85 / 70 / 74 / 81% of solo). Real,
  but nowhere near the 2x gap.
* Kernel choice. `gemv_v1` stages the 1 KB grid and 128 B sign tables in shared memory; it is
  not faster (11.79 vs 11.65 us at n=6144), so the IQ3_XXS code tables are not the limiter.

Next lever, in order of measured size: give the n<=2048 shapes more parallelism than one warp
per row (split-K across warps or blocks, then a shared reduce) - that bucket alone is 72
launches and 0.25 GB per token at 325 GB/s - and fold the 24 per-token n=512 launches
(63.6 GB/s, 0.35 ms) into their producers. Neither changes numerics if the reduce is ordered
the same way, which the 24-id gate and the 200-token id comparison can check.

### Split-K was tried in both forms; neither pays

Two shapes of split-K were measured against the shipped `gemv_v0` at every launch shape
(`H:\dshworkfiles\bench_cc.cu`, `BENCH_SPLIT` / `gemv_v3`):

* **Two-pass** (`gemv_v2`): chunk partials to global, then a reduce kernel. Always slower, even
  at `splits=1` (n=2048: 174 GB/s vs 346 for the shipped form). At 6-13 us per launch the second
  kernel costs more than the parallelism it buys.
* **In-block** (`gemv_v3`, four warps per row, one block per row, shared reduce): n=512
  81 -> 106 GB/s (+30%), n=2048 363 -> 346 (flat), n=2560 280 -> 386, n=6144 540 -> 504 (-7%).
  Applied as a small-n-only launch rule it buys roughly 0.1 ms of the 5.17 ms, and it needs a
  different geometry per shape.

Conclusion: the small-n shapes are bound by how many kernels the token needs, not by how each
kernel is shaped. Cutting that count is the launch/graph line, not a GEMV rewrite - which is also
what the 1,060-1,272 launches per token and the ~5 ms of inter-layer host gap already say.

### The missing 2 ms is not launch gap

From the profile (`H:\dshworkfiles\prof\p4200.sqlite`, 259,250 kernels): the gap between
consecutive `ggml_linear_kernel` launches has a median of **1.76 us** over the whole run
(69,560 samples). At 204 launches per token that is about **0.36 ms**, so inter-kernel gaps
cannot explain the difference between the 3.18 ms shape model and the measured 5.17 ms.

What is left is in-situ contention: during decode the upload stream keeps issuing DMA and the
other in-flight kernels share DRAM. The burn experiment puts that contention at 15-30% for an
SM-only antagonist, which brackets the deficit (5.17 / 3.18 = 1.63, i.e. +63% including ramp).
That makes the copy traffic, not the launch count, the next thing to measure - which is the same
place the "five of 27.7 ms are host, 12.8 ms are GPU, and the two overlap" observation points.
