# task-72 — MTP draft experts: private resident store, CPU sizing and design

Status: **mode 1 (q8_g32/q8_q8) failed exactness; mode 2 (raw GGML Q8_0) is built and passed
C1/C4 exactness plus 24-id/PPL, but remains default off because the shared text seat geometry
still regresses.** Mode 2 is a diagnostic/candidate arm, not an adopted default.
Chosen item: **private resident MTP draft experts**, before QSA draft attention.
No default, release or `R:` content changed. No graph selection/lifecycle file was edited.

## 1. Decision and why this item

The MTP draft FFN is an ordinary `RoutedMoeParameters` with an `ExpertStream`; it occupies expert
banks 120–122 in the same near-tier pool as the 40 text layers
(`src/models/common/text_arch/execution/parameters.cpp:729-731`,
`src/models/common/text_arch/execution/text.cpp:1159`). This caused two concrete costs:

- It consumes 3 × 106 = 318 shared device seats and is subject to route admission/seat/upload.
  During the task-57 graph work, capture left these seats churned; the following eager MTP AR
  step found 3/8 routes missing and crashed in the merge path. The temporary restore is at
  `src/models/common/text_arch/program/graphs.cpp:911-939`.
- Every draft step has to route through the generic near-tier machinery even though the whole
  Qwen4 MTP expert set is only 816 MiB on disk and 864 MiB in its runtime slot layout.

The task-70 owner is investigating graph cross-request state. This item can remove the draft
banks from the shared dynamic expert state **without changing graph selection or lifecycle**.
It also reuses existing ninfer resident-MoE and Q8 policy paths rather than porting q4lite.

QSA own-KV draft attention remains the next candidate. It was not chosen for this first step:
it needs a new private MTP QSA/indexer state and sparse attention integration, so it is a larger
semantic change than making the existing MTP experts resident.

## 2. Grounded sizing

`tools.artifact.inspect` was run offline on `R:\model\qwen4_35b_a3b\qwen4_35b_a3b.ninfer`
(CPU only) with `--objects --json`. Its MTP component contains three bank-wide expert objects:

| Object | Artifact format / shape | Bytes | MiB |
|---|---|---:|---:|
| `mtp.moe.experts.down.weight` | `ggml_q8_0`, `{524288, 512}` | 285,212,672 | 272.00 |
| `mtp.moe.experts.gate.weight` | `ggml_q8_0`, `{131072, 2048}` | 285,212,672 | 272.00 |
| `mtp.moe.experts.up.weight` | `ggml_q8_0`, `{131072, 2048}` | 285,212,672 | 272.00 |

Artifact total: **816.00 MiB**. This is the on-disk quantized representation, not the pool slot
size. The measured runtime layout is:

- draft-bank stride **1,179,648 B** (`1,152 KiB`) and capacity **106** per bank:
  `[spec-prepare] ... bank=120 bias=0 stride=1179648 cap=106 set=106` in
  `.temp/task54/t57_p2f_mtpgraph_c1_bias.err:251`;
- 256 experts per bank for the 123-bank MTP geometry: 31,488 / 123 = 256
  (`[pool] per-bank layout over 123 bank(s) ... 21958 of 31488 experts resident` in the near MTP
  startup logs).

Therefore a private all-resident store reserves:

```
3 banks × 256 experts × 1,179,648 B = 905,969,664 B = 864.00 MiB
```

The 318 draft seats currently inside the shared pool occupy
`3 × 106 × 1,179,648 = 375,128,064 B = 357.75 MiB`. Removing those banks from the pool while
adding the private store is a **net +530,841,600 B = +506.25 MiB**. If the pool allocation is not
shrunk, the conservative upper bound is **+864.00 MiB**.

### Current near-tier headroom

Near MTP runs used EC14900 / slots49152 / state1, 123 banks, 21,958 resident, 9,530 unslotted
and a 600 MiB minimum-free guard. Their measured `free_after_mib` was:

| Concurrency | Measured free_after MiB | After +506.25 MiB | After +864 MiB |
|---|---:|---:|---:|
| C1 (`t57_p2ac_mtp_c1_eager`) | 2686.5 | 2180.25 | 1822.50 |
| C2 (`t57_p2aa_mtp_c2_gate_rep`) | 2464.6 | 1958.35 | 1600.60 |
| C4 (`t57_p2aa_mtp_c4_gate`) | 2029.6 | 1523.35 | 1165.60 |

Every arithmetic result remains above 600 MiB. This is a CPU budget check, **not** an allocation
or acceptance result. It must be followed by an actual guarded startup and memory readback.

**Implemented-path correction (q8_g32 transcode):** 864 MiB is the old GGML Q8_0 runtime-slot
layout. The path now implemented transcodes the three whole-bank objects to `q8_g32` and reserves
their exact target geometry: 3 × 285,212,672 B = **816.00 MiB**. Thus the current implementation
adds 816 MiB (plus any 256-byte alignment gap before the first promoted bank), not 864 MiB; the
table above remains a conservative upper bound. The CPU accounting probe gives C1/C2/C4 free_after
after -816 MiB as 1870.50 / 1648.60 / 1213.60 MiB, all above the 600 MiB guard. If the pool
reclaims the old 357.75 MiB of draft seats, the net increase is 458.25 MiB. These remain
startup-planning arithmetic, not measured run results.

### Text capacity

The cut does not take a text seat. Today 21,958 resident includes 21,640 text seats plus 318
draft seats; the text pivot reports `pool=21640 host=9080`. After the change:

- text remains **21,640 device + 9,080 host**;
- MTP gets its own **768 resident experts**;
- the shared geometry goes from 123 to 120 banks, and the draft host complement (450 experts)
  is no longer part of the shared MTP bank plan.

The implementation must still enter these numbers into the memory planner; otherwise it would
reserve nothing for the private store and risk OOM. No reduction of `--ec`, text seats, or context
is acceptable as part of this change.

### CPU prototype

The offline prototype reads the artifact inspector output and checks the arithmetic above:

```
python .temp/task72/mtp_resident_plan.py
```

Output in `.temp/task72/mtp_resident_plan.out`:

```
artifact total: 855638016 B (816.00 MiB)
MTP resident seats: 3 x 256 x 1179648 = 905969664 B (864.00 MiB)
draft seats in shared pool now: 3 x 106 x 1179648 = 375128064 B (357.75 MiB)
net +VRAM if those shared seats are removed: 530841600 B (506.25 MiB)
C1: free_after=2686.5 -> shrink 2180.25 MiB / no-shrink 1822.50 MiB
C2: free_after=2464.6 -> shrink 1958.35 MiB / no-shrink 1600.60 MiB
C4: free_after=2029.6 -> shrink 1523.35 MiB / no-shrink 1165.60 MiB
text capacity check: total resident 21958 - 318 draft = 21640 text; text pivot host complement 9080
```

The second CPU probe reads the first 1,024 blocks of the real
`mtp.moe.experts.gate.weight` object and tests the Q8_0→q8_g32 mapping:

```
python .temp/task72/mtp_q8_transcode_probe.py
```

Output in `.temp/task72/mtp_q8_transcode_probe.out`:

```
sample: 1024 Q8_0 blocks -> separate codes/scales -> rebuild identical to source
mtp.moe.experts.gate.weight: rows=131072 cols=2048 groups/row=64
Q8_0 bytes=285212672; q8_g32 codes=268435456 (aligned 268435456) + scales=16777216 = 285212672; equal=True
```

This confirms for the real artifact that the transcode needs no requantisation and does not grow
the payload. It does not prove the device slab's extra padding or kernel correctness; those need
the builder/GPU gate.

## 3. Why the existing code can support it

`routed_moe` already has a resident branch for bank-wide weights:

- the fused form reads direct device banks at
  `src/models/common/text_arch/execution/parameters.cpp:577-590`;
- the Qwen4 three-bank form constructs `out.split`, then, if `resident`, installs direct
  `out.routed` banks and returns without creating an `ExpertStream`
  (`parameters.cpp:658-710`).
- `split_moe_ffn` defines `streaming = moe.stream != nullptr` and chooses the resident form when
  no stream is present (`src/models/common/text_arch/execution/ffn.cpp:3159-3171`). The MTP call
  still passes through the existing split path because `moe.split` is present
  (`ffn.cpp:5989-5992`); this gives a resident, no-admission form without a new expert kernel.

### Q8 encoding: one prerequisite for the q8_q8 path

The inspected artifact carries the MTP experts as `ggml_q8_0`. At present the CUDA dispatch sends
a GGML-block profile to its `ggml_h2048_i512_e256_k8` policy; the q8_q8 policy is selected only
for `Q8_G32_FP16`
(`src/ops/moe/routed_swiglu/cuda/dispatch.cpp:13-31`). Therefore the q8_q8 path is **not reachable
as-is** just by making those `ggml_q8_0` objects device-resident.

The converter already documents the required, non-requantising transcode: Q8_0 and q8_g32 hold
the same 32-value groups, int8 codes and fp16 scales, only interleaved in Q8_0 and separated into
aligned planes in q8_g32 (`tools/qwen4exp/convert_gguf_to_ninfer.py:645-681`). A MTP-only
materializer can perform this transcode and then feed the existing q8_q8 policy; it is a layout
change, not a new quantisation. The CPU prototype exercises this mapping on artifact bytes and
checks the code/scale bytes are unchanged. If the first build only implements the raw
`ggml_q8_0` resident form, that is a useful memory/state experiment but must be reported as the
GGML policy, not as q8_q8. The all-in-one fused Q8 submit path is a later optimisation; the
first resident prototype only needs the q8_q8 `routed_swiglu` policy.

What prevents this today is binding residency. `Bindings::stream_experts` is a model-wide choice
(`src/models/common/text_arch/load.cpp:143`);
`bind_moe` uses it to choose Streamed/Host/Device for every expert object
(`src/models/common/text_arch/load/text.cpp:106-110`). q4native needs text experts streamed, so
the MTP banks are also streamed and become banks 120–122. The MTP bind currently calls
`bind_block(...)` with the shared bindings (`src/models/common/text_arch/load/mtp.cpp:44-53`).

The narrow implementation target is therefore:

1. **Scope residency to the MTP component**, for example a task-72-owned `Bindings` copy or
   scoped override used only around the MTP block bind, behind an explicit env switch. Do not
   turn off `stream_experts` for text.
2. **Materialize the three MTP expert banks through the same conversion/layout path** the stream
   uses. The artifact stores `ggml_q8_0`, while the runtime slot stride is 1,179,648 B. A raw
   artifact-to-device copy is not sufficient evidence that the resident Q8 kernel can consume it.
   This is the main implementation unknown; if the binder's device residency does not perform the
   conversion, add a narrow MTP conversion/materialization helper rather than changing the text
   path.
3. With device parents present, `routed_moe`'s existing resident branch should return no stream.
   The draft-block mark is only called when a stream exists (`parameters.cpp:729-731`), so there
   should be no `draft_block()` stream to admit, seat, snapshot or restore. The graph cleanup at
   `graphs.cpp:911-939` already checks `stream != nullptr`; it becomes a no-op for MTP without
   editing graph lifecycle files.
4. Add 864 MiB to the pre-allocation memory plan and remove the 123→120 bank contribution. Keep
   the private slab address stable for the process lifetime.

Files expected to change later (not changed in this CPU-only step): the MTP bind/model-load hook,
the memory/budget planner, and possibly a new small materialization helper. Runtime `ffn.cpp`
dispatch should only need changes if GPU validation shows the resident branch does not cover a
MTP shape; graph selection/lifecycle remains owned by task-70.

## 4. Gates before enabling anything by default

1. **Builder gate:** clean build for the opt-in switch; no default/release changes.
2. **Startup/allocation gate:** at the same near geometry, log the private store as 768 experts /
   864 MiB; verify banks 120–122 are no longer reported as draft shared streams; verify
   `free_after` remains above the guarded floor. If not, stop and do not reduce text seats.
3. **Numerical gate:** MTP C1 and C4 at 262k against the same-build eager baseline: exact content
   hashes, accepted counts and generated tokens; 24-id and PPL on the rebuilt CLI/ppl binaries.
   The resident path may choose a different Q8 kernel schedule; do not assume bit equality.
4. **Performance gate:** same-build A/B, repeated, with phase timings; require a MTP improvement
   on C1 without C4 or text decode regression. Also run multiple sequential requests to see
   whether removing the shared draft-bank state helps the task-70 phenomenon — but do not claim a
   task-70 fix from this work.
5. **Fallback:** env default off until gates pass; the original shared-stream path is retained as
   the control. If the resident conversion/path cannot be validated, stop at this design rather
   than copying raw weights or weakening gates.

## 5. What was not done

- No runtime allocation or GPU run; no build.
- No change to `graphs.cpp`, `decode.cpp`, graph selection/lifecycle, ExpertStream admission,
  defaults, release binaries, or `R:`.
- No QSA sparse indexer/attention code.

## 6. Env-gated implementation WIP (not built)

The first CPU-only implementation pass is in the working tree, behind
`NINFER_MTP_RESIDENT_EXPERTS=1`; unset/0 is the original shared-stream bind. It has **not** been
compiled. The flow is:

1. `bind_mtp` temporarily binds only the MTP expert block as Host-retained when the env is on,
   restoring the shared `Bindings` state with an RAII guard. Text remains on its original plan.
2. `plan_load` finds the unique MTP Host objects whose artifact geometry is `GGML_Q8_0`, computes
   their `Q8_G32_FP16` row-split geometry and adds that exact promoted size to the existing
   `MaterializationPlan::device_capacity_bytes` reservation. This makes the normal startup budget
   include the resident store without touching graph or expert-pool planning.
3. `materialize_model` transcodes those retained Host banks into the reserved tail of the
   existing device arena and publishes device parents. It changes only those pending MTP
   references from Host to Device before binding views, so `routed_moe` sees device parents and
   takes its existing resident branch with no `ExpertStream`.
4. The core transcode is `src/core/q8_0_transcode.{h,cpp}`. It copies every 32-value group's two
   scale bytes and 32 code bytes to the native planes, zeros padding, and never changes values.
   `tests/core/test_q8_0_transcode.cpp` is the independent layout oracle for a future builder.

Expected observable log lines when enabled: the `[mtp] NINFER_MTP_RESIDENT_EXPERTS: reserved ...`
plan line and the `[mtp] promoted ... Q8_0 expert bank(s) to resident q8_g32 ...` materialization
line. Expected memory accounting is the 816 MiB promoted bank bytes reserved, while the MTP
`RoutedMoeParameters` has no stream and therefore contributes no banks 120–122 to the expert pool.
The subsequent pool sees the same text capacity target; actual free-headroom and text-seat
behavior remain to be measured under the builder/GPU gate.

Static review only so far: no compiler, test executable, or GPU run. The next token needed is a
clean builder slot for the new core source/test registration and the load/materializer paths,
then the GPU gate in §4. Do not enable the env for release/default before that evidence exists.

## 7. CPU-only review pass (after initial implementation)

- **Reservation alignment fixed.** The materializer allocates ordinary device objects first, so
  its arena cursor is the original device capacity. `plan_load` now computes promoted alignment
  from that capacity rather than from zero, and the materializer's capacity check starts from
  `arena_->used()`. This covers a non-256-aligned pre-existing capacity (the promoted payloads
  themselves are 256-aligned).
- **Fail-fast for wrong artifacts.** With the env on, every MTP Host expert binding must be a
  rank-two GGML Q8_0 bank. An MTP component with no Q8_0 routed bank now throws an explicit
  `ArtifactError` instead of leaving Host-bound references to the normal MoE builder. The list
  of promoted handles is computed once in `plan_load` and stored in the plan, so materialization
  does not re-read the environment or silently change its mind.
- **No automatic fallback.** A malformed/unsupported artifact or a promotion-capacity mismatch
  fails the load; it does not continue with partially Host-bound experts. Default-off is the
  fallback. A retry without the env is deliberate and requires a fresh load plan, because the
  memory reservation and bind residency must agree.
- **CPU accounting checked.** The real three objects each transcode from 285,212,672 B to the
  same 285,212,672 B; reservation is 855,638,016 B (816 MiB) before alignment. The new probe is
  `.temp/task72/mtp_q8g32_accounting.py/.out`.
- **CPU transcode checked.** The real-artifact probe and the new C++ test cover block→plane code
  and scale placement, padding, and both real bank shapes. The test has still not been compiled.

Remaining CPU blocker: none known in the design/static-review scope. The next required evidence
is a compiler run of the new core source/test and the load/materializer path, then GPU startup and
the exactness/headroom gates. The old GGML-slot 864 MiB measurement is not the current
whole-bank q8_g32 allocation size; do not use it to set the reservation.

## 8. Build/GPU test list

1. **Builder unit:** `ninfer_q8_0_transcode_test` (codes/scales/padding for shapes 3×64, 2×96 and
   both real 131072×2048 / 524288×512 bank shapes; 285,212,672-byte payload; invalid source
   rejection). Full compile includes the core/artifact/model-load changes.
2. **Default-off smoke:** no env, same near geometry: startup and model init match existing
   behavior; no `[mtp] ... reserved/promoted` lines; no graph/FFN/pool source semantic change.
3. **Env-on startup/memory:** `NINFER_MTP_RESIDENT_EXPERTS=1`, C1 near 262k: two `[mtp]` lines,
   the reservation accounts 816 MiB, promoted payload total is 855,638,016 B, text capacity stays
   21,640 device + 9,080 host, `free_after` remains above the guard, and banks 120–122 no longer
   appear in the shared draft-stream/pool plan.
4. **Env-on exactness:** same-build env-off vs env-on C1 and C4, MTP k3 at 262k: identical
   content hashes, acceptance counts and generated tokens; then 24-id + PPL on rebuilt
   `ninfer.exe` / `ninfer-perplexity.exe`.
5. **Env-on performance:** repeated same-build C1/C4 A/B; report decode, phase timing, upload
   service/waits and memory, not just a single throughput run. No default change from this gate.
6. **Failure path:** env-on against a non-Q8_0 MTP artifact (or synthetic unsupported geometry)
   returns the explicit `ArtifactError`; no partial Host-bound model is constructed. Do not
   weaken the capacity guard to make a too-small reservation pass.

## 9. Build/GPU result (2026-12-23): functional, accounting confirmed, exactness gate FAILED

The env path was built from the working tree with a Visual Studio developer environment (the
plain shell has no `INCLUDE`; this is the known toolchain issue, not a task-72 compile error).
The unit test passed:

```
q8_0 -> q8_g32: codes, scales and padding match the block-layout oracle
```

Binaries (same-build snapshot): `ninfer-serve.exe` sha256 `d34502b6...`, `ninfer.exe`
`f19b9172...`, `ninfer-perplexity.exe` `927daeb3...`. Artifact:
`R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer`.

### Startup/accounting

Both env-on C1 runs printed:

```
[mtp] NINFER_MTP_RESIDENT_EXPERTS: reserved 855638016 bytes (816.0 MiB) ... 3 Q8_0 bank(s)
[mtp] promoted 3 retained Q8_0 expert bank(s) to resident q8_g32 (855638016 bytes, 816.0 MiB)
```

So the 816 MiB reservation, transcode and promotion are confirmed. The shared stream/pool
changed as expected: env-off had 123 banks / 41 runtime banks / `pool=14677 MiB` / `gpu=21958`
seats; env-on had 120 banks / 40 runtime banks / `pool=14800 MiB` / `gpu=19680` seats. After the
text pivot, env-off was 21640 device + 9080 host text seats; env-on was 19680 device + 11040 host.
The private path therefore removed the three MTP banks but **also changed the planner's text
seat geometry, reducing text device seats by 1960**. That is a potential text regression in
capacity terms even though the default remains off; it must be addressed before adoption.

### Correctness (gates)

Both env-off and env-on passed the existing 24-id and PPL gates with the golden ids and
`0.161607 / 1.175399` (env-on label `t72_on`; logs `gate24_t72_on.log`, `gateppl_t72_on.log`).

**C1 (13500 chars, 256 new, near geometry)**

| arm | wall s | TTFT s | decode tok/s | content sha16 | MTP accepted |
|---|---:|---:|---:|---|---|
| env-off | 9.12 | 3.096 | 42.6 | `f3b6713c263e4b9e` | 158/290 |
| env-on | 6.97–7.34 | 1.45–1.52 | 44.1–46.5 | `f3b6713c263e4b9e` | 158/288 |

Content hash matches; accepted count matches but total draft count differs (288 vs 290).
Throughput is preliminary only: the exactness gate as specified includes acceptance.

**C4 (four concurrent requests)**

| arm | wall s | content hashes in request order | completion tokens | free_after MiB |
|---|---:|---|---|---:|
| env-off | 31.88 | `f3b6713c...`, `efd884a1...`, `847685d7...`, `45837cb9...` | 256,256,165,147 | 2086.0 |
| env-on run 1 | 25.60 | `f3b6713c...`, `951e22bb...`, `847685d7...`, `c3c52131...` | 256,256,165,256 | 1389.7 |
| env-on run 2 | 25.26 | same as env-on run 1 | same | 1387.0 |

Env-on is deterministic, but **two of four content hashes differ** from the same-build env-off
arm and one request runs to a different completion length. This fails the exact-hash/acceptance
gate. Do not enable the env by default and do not claim a speed win from this run: generated
tokens differ, so wall time is not an apples-to-apples throughput comparison.

### Root-cause direction

The artifact is Q8_0; the transcode preserves every code and scale, but the q8_q8 `routed_swiglu`
policy computes the dot products/accumulation in a different kernel order than the original
GGML Q8_0 policy. The C1 same-output/slightly-different-draft-attempt-count and deterministic
C4 divergence are consistent with a numerical kernel-order difference, not an encoder error.
Next CPU/build work should isolate this with MTP column logits and evaluate either (a) a
resident GGML-Q8_0 path that preserves the original policy, or (b) a bit-exact q8_q8 variant.
Also pin or account for the text device-seat geometry so enabling this cannot reduce text
capacity.

Evidence: `.temp/task72/t72_summary.json`, `.temp/task54/t72_env_{off,on}_*`,
`gates_t72_{off,on}.json`. No default/release/`R:` change.

## 10. Follow-up diagnosis from CPU-only source review

The C4 run changed **two independent things** relative to the env-off control:

1. the MTP draft experts changed from the GGML Q8_0 policy to the q8_q8 policy
   (`Q8_G32_FP16`); and
2. the shared expert pool changed from 123 to 120 banks, from `slot=1179648` to `786432`,
   and text after-pivot device seats from 21640 to 19680.

So that single C4 pair cannot attribute the drift to one of them by itself. Source inspection
does show that **q8_q8 is not numerically bit-equivalent to the original GGML Q8_0 path**:

- The GGML path quantises the activation to q8_1 inside `ggml_experts.cu`
  (`native_q8g::store_q8_1` around lines 684-698/745), then uses integer `dp4a` dot products
  `native_q8g::row_dot<8>` (`ggml_native_q8.cuh:221-229`, `:273-281`). Q8_0 Q8_1 activation
  rounding is part of its arithmetic.
- The q8_q8 path decodes each weight to FP32 (`code * half_scale`), keeps the input as BF16/FP32,
  and accumulates `fmaf` lane products (`token_swiglu.cu:286-322`, `simt.cuh:158-167`, and the
  down `dot_fp32_rows` path at `simt.cuh:236-249`). It does not quantise the activation to q8_1
  or reproduce the GGML accumulation order.

That is a sufficient, deterministic source of different draft logits and therefore a sufficient
explanation for the C1 draft-total change and C4 divergence. It also explains why the transcode
itself can be byte-exact while the upstream results still differ: the encoding is exact, the dot
policy is not. The text pool change remains a confound and a real capacity regression in its own
right. The current evidence does **not** prove that geometry alone was harmless, nor quantify how
much each contributed.

### Option (a): resident raw GGML Q8_0 — first path to try

This is mechanically simpler than the current transcoding path and preserves the original
kernel arithmetic:

- Bind only the MTP expert block with `stream_experts=false` (thus Device, not Host); the raw
  Q8_0 artifacts are then materialized as ordinary device objects, with 816 MiB and no transcode.
- `parameters.cpp:749` takes its resident branch when the parents are device-backed; the split
  path has a resident no-stream form at `ffn.cpp:3170` / `3554-3558`.
- The split path applies the shared expert separately at `ffn.cpp:4456-4460`, so the GGML
  entry's restriction that its fused shared term is not implemented (`routed_swiglu/cuda/
  entry.cpp:193-196`) does not block the split MTP form, which passes no term.
- `routed_swiglu` would select `ggml_h2048_i512_e256_k8` (because the parent format remains
  `GGML_Q8_0`); `ggml_experts.cu::bank_from` can consume the device codes/stride. No q8_q8 policy
  and no new kernel would be involved.

The code path exists, but it has not been built or run in this mode. It needs the same exactness
gate and a performance A/B. If it reproduces the original C4 hashes despite the new pool geometry,
that would isolate the q8_q8 arithmetic as the cause of the observed drift. If it still differs,
the geometry/placement change is implicated too and must be separated before blaming only q8_q8.

### Option (b): bit-exact q8_q8 plus seat geometry

- To make q8_q8 bit-exact would require reproducing the original GGML q8_1 activation
  quantisation and integer accumulation order inside the q8_q8 path—essentially a second
  arithmetic implementation of the GGML kernel. That is high effort and would give up the current
  q8_q8 kernel's numerical model; the existing q8_q8 speed must be re-benchmarked afterward.
- Separately, the pool planner must be anchored to the pre-change 123-bank layout (or an explicit
  equivalent baseline seat/geometry plan), otherwise enabling the feature silently removes 1960
  device text seats. Keeping the old geometry only for a diagnostic arm would let the q8_q8
  arithmetic be tested independently; it is not a substitute for fixing the capacity regression
  in the adopted path.

**Recommendation:** test option (a) first as an env-gated alternate mode (for example,
`NINFER_MTP_RESIDENT_POLICY=ggml_q8_0`), without changing defaults. It is the shortest route to
preserving arithmetic and may retain the residency benefit. Do not invest in a bit-exact q8_q8
kernel until that control establishes that q8_q8 is the cause and that its speed advantage is
worth reproducing. In parallel/independently, add a fixed baseline geometry reservation to the
pool planner before any resident-expert mode is considered for adoption.

## 11. Option (a) CPU-only implementation (2026-12-23, unbuilt)

`NINFER_MTP_RESIDENT_EXPERTS` is now an explicit mode; the default remains off:

| value | mode | binding/load behavior |
|---:|---|---|
| unset / 0 | Off | original shared-pool stream path |
| 1 | q8_g32 transcode | existing Host-copy → q8_g32 transcode → Device promote path |
| 2 | raw GGML Q8_0 | MTP expert block bound Device directly; raw artifact bytes; no Host copy, transcode, or promote |

The mode parser is `load/mtp_resident_policy.h` (pure CPU, unit-tested by
`tests/core/test_mtp_resident_policy.cpp`). `bind_mtp` sets `stream_experts=false` only for mode 2
inside its RAII scope, so `bind_moe` declares the MTP expert block Device and the normal
`materialize` path reserves and copies exactly the raw Q8_0 object bytes (816 MiB for the three Q8
experts). Mode 2 does not add the `mtp_q8_resident_objects` promotion list, so
`materialize_model` performs no Host promotion. The existing resident-MoE dispatch and GGML Q8_0
policy then see `GGML_Q8_0` parents and the split shared expert remains separate.

CPU-only checks done for this pass:

- parser unit test added for unset/0/1/2 and non-boolean values;
- existing `ninfer_q8_0_transcode_test` remains the mode-1 encoding oracle;
- no test/compile was run in this pass because task-73 holds the token.

**GPU gate plan (after token), keeping the text geometry deliberately unchanged from the
baseline to expose the confound rather than hide it:**

1. Build and run `ninfer_mtp_resident_policy_test` plus the existing Q8 transcode test.
2. Record `[experts] banks=... slot=... pool=...`, `[budget] experts: gpu=...`, `[pool]`,
   `[pivot] ... pool=... host=...`, and `[qsa-stream] ... free_after_mib=...` for mode 2; compare
   against the env-off baseline (123 banks, text 21640 device + 9080 host) and mode-1 arm
   (120 banks, text 19680 + 11040). No geometry pin is applied in this diagnostic arm.
3. C1/C4 exact hashes and accepted counts vs same-build env-off, plus 24-id and PPL. If mode 2
   reproduces env-off hashes despite the changed shared-pool geometry, q8_q8 activation rounding
   is isolated as the drift source; if it does not, geometry/placement also contributes.
4. Confirm the startup log has the mode-2 raw line and no `promoted`/`reserved ... transcode`
   lines. The raw mode must be built and tested before any adoption; it remains default off.

## 12. Mode 2 build/GPU result (2026-12-23): exactness PASS, geometry regression remains

Build from commit `68f700886`:

- parser test: `mtp resident policy: off/1=transcode/2=raw GGML Q8_0` PASS;
- transcode test: `q8_0 -> q8_g32: codes, scales and padding match the block-layout oracle` PASS;
- binaries: `ninfer-serve.exe` sha256 `9a780355...`, `ninfer.exe` `86a33ada...`,
  `ninfer-perplexity.exe` `160e8608...`.

Startup mode-2 log (no `promoted` or `reserved ... transcode` line):

```
[mtp] NINFER_MTP_RESIDENT_EXPERTS=2: raw GGML_Q8_0 device-resident for 3 bank(s),
      855638016 bytes (816.0 MiB); no Host copy, transcode or promote
```

`weights ready` grew from 2.42 GiB (env-off) to 3.22 GiB (mode 2), consistent with the raw
816 MiB resident block. The shared text geometry was **not pinned** in this diagnostic arm; mode 2
still reported 120 banks / `slot=786432` / `pool=14800 MiB` / `gpu=19680` seats and after-pivot
text **19680 device + 11040 host** (env-off: 123 banks, 41 runtime banks, 14677 MiB, 21958 gpu,
21640 + 9080). C1 free_after was 2036.4 / 2051.3 MiB (mode 2) vs 2348.5 MiB (off); C4 was
1175.1 / 1179.3 MiB vs 2072.4 MiB. `free_after` is not a clean 816 MiB subtraction because the
pool geometry and planner choice changed at the same time.

### Correctness

MTP k3, 13500 chars / 256 new, near geometry, C4 four concurrent requests:

| arm | content hashes in request order | completion tokens | accepted (sorted entries) |
|---|---|---|---|
| env-off | `f3b6713c`, `efd884a1`, `847685d7`, `45837cb9` | 256,256,165,147 | 84/189, 97/204, 145/328, 158/290 |
| mode 2 run 1 | same four | same four | same four |
| mode 2 run 2 | same four | same four | same four |

C1 is likewise exact: both env-off (158/290) and both mode-2 runs (158/290) produce
`f3b6713c263e4b9e` with 256 completion tokens. This **isolates the previous C4 drift to the
q8_q8 arithmetic**: raw resident GGML Q8_0 matches env-off despite the same 123→120 bank/text
geometry that accompanied the failed q8_q8 arm.

24-id and PPL pass both env-off and mode 2 with the same golden sequence and `0.161607 / 1.175399`.

### Observed timing (same build; not an adoption decision)

C1 wall 6.79 / 6.49 s for mode 2 vs 8.10 s env-off; decode 47.7 / 50.1 tok/s vs 46.9 tok/s.
C4 wall 20.20 / 19.99 s vs 27.58 s env-off. One env-off C4 sample only; these are promising but
limited samples. The exactness gate is passed; **do not enable by default yet** because the
text device-seat regression (21640→19680) remains unresolved, and baseline text throughput has not
been measured in this arm's changed geometry.

Next: pin/restore the old shared expert geometry (or otherwise prove the reduced text seats do
not regress text throughput), repeat the A/B, then decide whether mode 2 can become a default.
Mode 1 remains off and must not be adopted. Evidence: `.temp/task72/t72a2_summary.json`,
`.temp/task54/t72a2_*`, `gates_t72a2_{off,on}.json`.

## 13. Current arena-lease HEAD validation and geometry decision (2026-12-24)

Validated on HEAD `31b119c52` (task-90/93/94/95 arena-lease line), clean rebuild with the VS
developer environment. `ninfer_mtp_resident_policy_test` and `ninfer_q8_0_transcode_test` pass.
Binary hashes: `ninfer-serve.exe` `d9bd4206...`, `ninfer.exe` `5982d798...`,
`ninfer-perplexity.exe` `89daf3fb...`.

Mode 2 remains exactly equal to same-build env-off on C1, C4, and the text-heavy MTP k1 arm:

| arm | env-off hashes / tokens | mode 2 hashes / tokens | wall off → mode 2 |
|---|---|---|---|
| C1 k3 | `f3b6713c`, 256 | same | 9.75 → 7.65 s |
| C4 k3 | `f3b6713c`, `efd884a1`, `847685d7`, `45837cb9`; 256,256,165,147 | same | 32.29 → 21.71 s |
| C4 k1 | `32bc6f05`, `e5ff090a`, `3847040b`, `d1689964`; 256,256,148,113 | same | 28.85 → 19.00 s |

C1/C4 k3 acceptance entries also match the env-off arms. Both 24-id and PPL pass env-off and
mode 2 with the same golden result (`0.161607 / 1.175399`). One env-off C1 attempt crashed after
the second pivot with `cudaErrorLaunchFailure`; an immediate env-off retry passed with the expected
hash. This is the known task-71-tracked eager baseline flake, not a mode-2 run and not a task-72
change.

### Geometry decision: do not pin; measure and accept

The apparent 21640→19680 "text regression" is not a text-only regression:

- A **no-spec** C4 run on the same HEAD (no MTP component loaded, so no env involved) already
  reports the exact same text geometry as mode 2: 40 runtime banks, `slot=786432`, pool 14800 MiB,
  `gpu=19680`, and after pivot `pool=19680 host=11040`. Its C4 wall was 17.62 s. The `123`-bank /
  21640-seat arrangement exists only while the 3 MTP-wide banks are occupying the shared pool.
- Under MTP, mode 2 remains faster in both the k3 and the more text-heavy k1 workloads, with exact
  outputs and acceptance as shown above. Thus the seat change costs less than the removed draft
  pool churn. C4 free_after was 2032.2 MiB (off) vs 1109.1 MiB (mode 2), still above the 600 MiB
  guard.
- One mode-2 k1 run recorded `governor_enter=1` and free 1063.5 MiB (off: 2041.9 MiB, no governor);
  this is a headroom warning for long/multi-request runs, not an exactness failure. Keep the guard
  and recheck before enabling a default.

Decision: **no geometry pin is required for adoption of mode 2.** Text-only uses the 120-bank
geometry normally; mode 2 removes the exceptional 3-wide-bank overhead while improving
MTP C1/C4/k1 throughput. Keep the env **OFF by default** until the lead approves the default
change; mode 1 stays rejected. Evidence: `.temp/task72/t72b_summary.json`,
`.temp/task54/t72b_*`, `gates_t72b_{off,on}.json`.

## 14. Tuned q4native near recipe enablement (task-98, 2026-12-24)

The only enablement point is `_Q4NATIVE_C4_TUNED_ENV` in `tools/console/lmcache_console.py`:
the tuned q4native 262k/C4 preset now carries `NINFER_MTP_RESIDENT_EXPERTS=2`. The general
runtime has **no** `set_env_default` for this variable, and `q4native_console_tuned_env` returns
`{}` whenever the tuned recipe is disabled, so untuned/non-opt-in runs remain OFF. The existing
`apply_console_startup_env` precedence still makes an operator environment
`NINFER_MTP_RESIDENT_EXPERTS=0` win over the preset (and the page's explicit choice wins both).
`tools/console/test_console_env.py` covers both the tuned value 2 and the explicit-0 opt-out.

Validation was on task-96-fixed HEAD `5b9220aac`, with the tuned fixture updated to mirror the
console preset. `NINFER_MTP_RESIDENT_EXPERTS=0` was passed for the control arms.

| workload | tuned mode 2 wall | explicit opt-out wall | exactness |
|---|---:|---:|---|
| C1 k3 | 7.05 s | 8.61 s | same `f3b6713c`, 158/290, 256 tok |
| C2 k3 | 14.34 s | 17.50 s | same hashes `f3b6713c`,`efd884a1`; acceptance 158/290,145/328 |
| C4 k3 | 19.94 s | 28.93 s | same four hashes `f3b6713c`,`efd884a1`,`847685d7`,`45837cb9`; same token/acceptance results |

Tuned mode-2 logs show raw resident GGML Q8_0 (816 MiB, no promote) and the normal 40-bank
text geometry (19,680 device + 11,040 host). Opt-out logs show no raw-mode line and the old
123-bank / 41-runtime-bank geometry. `free_after` MiB — C1 tuned 2044.5 vs opt-out 2964.1;
C2 1944.5 vs 2643.1; C4 1366.5 vs 2068.8 (all above the 600 MiB guard). `governor_enter` was 0
in all six runs. Mode-1 was not used.

24-id and PPL pass on the current task-96 build for both opt-out and mode 2:
`q4native` `0.161607 / 1.175399`; precision `qwen4_35b_a3b.ninfer` golden ids and
`0.163670 / 1.177825` both match as well. The task72 parser, Q8 transcode, and console env tests
all pass.
Binaries: `ninfer-serve.exe` `e0523554...`, `ninfer.exe` `24f40154...`,
`ninfer-perplexity.exe` `5c3c8959...`.

Result: task-98 tuned recipe enablement is exact and faster across C1/C2/C4 with headroom
preserved. Untuned default remains off; explicit opt-out works. Evidence:
`.temp/task72/t98_summary.json`, `.temp/task54/t98_*`, `gates_t98_{off,on}.json`.
