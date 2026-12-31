# Strata v0.2.47 HC BF16 Tensor-Core wide windows (T=9..24 / NG4 T=25..32) — sm_89 port

- Task: `task-21` (follow-up to `task-2` GDN/prefill). Date: 2026-12-31.
- **task-62 更新（2026-12-31）**：operator 要求默认启用 HC wide/NG4/FUSE_RED；三个
  `NINFER_HC_BF16TC*` 开关现为默认 ON，显式 `0/false/off/no` 关闭（NG4/FUSE_RED 仍需 base）。
  下文 §1/§4 的“opt-in, default-OFF”描述为 task-21 历史；默认值变更、启动崩溃静态复核与
  GPU 门禁见
  [hc-wide-task62-default-on-and-crash-review-2026-12-31.md](<hc-wide-task62-default-on-and-crash-review-2026-12-31.md>)。
- ninfer tree: `H:\TeleAgentWorks\ninfer-4090-port\ninfer`, base HEAD `a91bb9083`.
- Strata reference: `H:\TeleAgentWorks\.temp\strata-official`, tag `v0.2.47` = `03bfd7fa6`.
- Commits audited and mapped:
  `f85220444` (wide T≤24), `24f98b014` (wide fixes), `9f99c1991` (NG4 T≤32),
  `e3c3e2a2b` (FUSE_RED), `84576583c` (SM120 256-CTA + T>32 chunking; only the
  shared argument checks reused), `0a36b83b1` (wide argument checks; non-Q4 SM120
  static_assert skipped).
- Constraints honoured: only `src/ops/gated_residual/**`, `tests/ops/gated_residual/**`
  and this new document were written. No `include/`, `src/models/**`, `controller_recipe.h`,
  `model_instance.cpp`, `build-win`, `release`, live, build or GPU run. Not committed.

## 1. Result in one paragraph

Strata's wide BF16 Tensor-Core HC path is now available as a **default-ON (task-62; explicit
`NINFER_HC_BF16TC*=0|false` opts out)**
fused pair inside `gated_residual`:

- `hc_fused_pair_wide(...)` in [wide_pair.cu](<H:/TeleAgentWorks/ninfer-4090-port/infer/src/ops/gated_residual/wide_pair.cu>)
  is the multi-column sibling of the existing one-column `hc_fused_pair`. It computes the
  full Block-form HC read per column (`R'` fold, grouped offset norm, down + inject,
  SiLU low-rank activation, up + sigmoid mean) in three GPU launches (prep →
  down → reduce → up, or prep → down-with-fused-reduce → up with `_FUSE_RED=1`).
- Env switches (task-62: default all ON; explicit `0/false/off/no` disables):
  `NINFER_HC_BF16TC` (T=9..24), `NINFER_HC_BF16TC_NG4` (T=25..32, requires the base switch),
  `NINFER_HC_BF16TC_FUSE_RED` (requires the base switch).
- **Not wired into the engine yet.** `hc.cpp` (`src/models/qwen3_8_flash/execution/hc.cpp`)
  is outside this task's write scope; §5 gives the exact ~25-line change. `text.cpp`
  needs no change. Until that lands, every existing route is byte-for-byte unchanged
  (T=1 one-column SIMT pair behind `NINFER_HC_FUSED`, unfused `hc_combine_norm` +
  `hc_mix` for T>1).
- The new CUDA translation units compile standalone for `sm_89` (CUDA 13.5, same flags
  as the project compile database): 0 spills; see §7. The host policy test was compiled
  and run with g++ and passes. No GPU execution was performed here.

## 2. Strata → ninfer mapping

| Strata commit | What it adds | Ported? | Where in ninfer |
|---|---|---|---|
| `f85220444` | Single-pass wide BF16TC HC for T=9..24: per-token `GrTokWide`/`GrMultiWide`, `gr_down_bf16_tc_wide_kernel<NG>` (NG=2/3), `gr_part_reduce_bf16_wide_kernel`, `gr_up_bf16_tc_wide_kernel<NG>`; dispatch only when `STRATA_HC_BF16TC=1` and no q8/s_down path | **Ported** (adapted to BF16 activations and ninfer's compact pair layout). q8_mixed / q8_cnt tail and Strata dispatch/stamp plumbing not needed | [fused_gr_wide.cu](<H:/TeleAgentWorks/ninfer-4090-port/infer/src/ops/gated_residual/kernel/fused_gr_wide.cu>) `prep_kernel` L92, `down_wide_kernel<NG,false>` L207, `reduce_wide_kernel` L393, `up_wide_kernel<NG>` L446, `launch` L666 |
| `24f98b014` | Wide fixes: q8_mixed null q8_cnt guard, launch returns real `cudaGetLastError` status, remove q8 on unsupported, `fused_gr_bf16tc_wide_active()`, gr_parity tolerance for BF16TC vs reference (`2e-4` rel) and graph-replay exactness | **Partially** — argument/error checks and the parity policy carried over; q8_mixed/verify h_step are Strata-specific (no q8 image in ninfer HC; wiring uses the existing verify rectangle) | Host validation in [wide_pair.cu](<H:/TeleAgentWorks/ninfer-4090-port/infer/src/ops/gated_residual/wide_pair.cu>) L60-129; test tolerances in [test_fused_wide.cpp](<H:/TeleAgentWorks/ninfer-4090-port/infer/tests/ops/gated_residual/test_fused_wide.cpp>) L123+ |
| `9f99c1991` | NG=4 T=25..32 opt-in: `GrMultiWide.a[32]` + 4 KiB static_assert, per-NG shared-memory struct and dynamic-shared-memory opt-in, `launch_bf16tc_wide_ng<NG>` with `cudaFuncSetAttribute`, masked token groups | **Ported** | [fused_gr_wide.cu](<H:/TeleAgentWorks/ninfer-4090-port/infer/src/ops/gated_residual/kernel/fused_gr_wide.cu>) `DownWideSmem<NG>` L145, `down_wide_kernel` L207, `ensure_down_smem<NG>` L575, `launch_ng<NG>` L628 |
| `e3c3e2a2b` | Opt-in 0-ULP fused reduction (`STRATA_HC_BF16TC_FUSE_RED=1`): last CTA of each row group reduces the split-K partials after a threadfence + per-rg atomic counter, spin-free, stock summation order; persistent self-resetting counter | **Ported** as `NINFER_HC_BF16TC_FUSE_RED=1`; counter is per-stream in ninfer, self-resetting, falls back to separate reduce while capturing if not preallocated | [fused_gr_wide.cu](<H:/TeleAgentWorks/ninfer-4090-port/infer/src/ops/gated_residual/kernel/fused_gr_wide.cu>) `down_wide_kernel<NG,true>` L207 + L359-391, `reduce_row_group` L170; counters in [wide_pair.cu](<H:/TeleAgentWorks/ninfer-4090-port/infer/src/ops/gated_residual/wide_pair.cu>) L27-57 |
| `84576583c` | Opt-in 256-CTA SM120 up (4-CTA DSM cluster), PDL variants, T>32 wide chunking (32+16/32+32) | **Skipped** as instructed: SM120 256-CTA/cluster, PDL (sm_90+), and T>32 chunking (ninfer's verify windows are ≤16 today; §4). Only the shared `bf16tc_wide_args_ok` checks informed host validation | — |
| `0a36b83b1` | Non-Q4 static_assert fix (SM120) and strict wide arg checks (R, lo, rs, mixed, w_norm non-null; pointers consistent; w_inject/inject_out pairing) | **Arg checks carried over** (non-null operands, consistent weights); SM120 static_assert skipped | [wide_pair.cu](<H:/TeleAgentWorks/ninfer-4090-port/infer/src/ops/gated_residual/wide_pair.cu>) L60-112, [fused_gr_wide.cu](<H:/TeleAgentWorks/ninfer-4090-port/infer/src/ops/gated_residual/kernel/fused_gr_wide.cu>) L666 |

### Geometry / layout mapping

- ninfer HC tensors use `ne[0]` as the contiguous axis, so a `[width, 4, T]` residual
  is memory-ordered `[token][stream][feature]`; `block_input` is `[token][feature]`,
  `injection` is `[token][4]`, `norm` is `[stream][feature]`, and each token owns a
  contiguous `4*width` slice. Strata's wide kernels already index per-token contiguous
  `R`/`w_norm` vectors, so the wide kernels use one `TokenArgs` pointer set per column
  (`residual + t*D`, `block + t*W`, `injection + t*4`, …).
- ninfer's compact BF16 weights are `pair = [rank+4, 4*width]` (rank down rows then four
  inject rows) and `up = [4*width, rank]` with row `stream*width+feature`; Strata's
  separate `w_down`/`w_inject` are therefore read from `pair` (down row `r` at
  `pair + r*D`, inject row `c` at `pair + (rank+c)*D`).
- Geometry is the runtime `hc_geometry()`: width a multiple of 512 up to 2560, rank a
  multiple of 64 up to 320. `BF_KC=512` is fixed (all valid widths are multiples of 512),
  `BF_NKC = 4*width/512`, `BF_RG64 = rank/64`; shared arrays are sized statically for
  the caps, so `rank=64/256/320` and `width=512/2048/2560` all work.

## 3. Numeric model

Strata's HC activations are FP32 and its norm weights are plain FP32; ninfer's are BF16
with the artifact's unit-offset norm (`1 + norm`). The port therefore keeps ninfer's
contract and only borrows Strata's tiling/tensor-core structure:

1. **Prep (fold + grouped offset norm)** mirrors `kernel/norm.cuh`'s
   `norm_kernel<Form::CombineNorm, 256>` exactly: one block per `(token, stream)`, the
   same pair-per-thread mapping (`pair = threadIdx.x + v*256`), the same
   `update<Form::CombineNorm>` (FP32 FMA plus the BF16 midpoint double-rounding repair),
   the same `block_reduce_sum<256>` order, the same
   `rsqrtf(total * (1/width) + eps)` and `__floats2bfloat162_rn(x * inverse * (1+w))`.
   For columns 9..32, `hc_combine_norm` routes through that same 256-thread kernel, so
   **`residual_out` and `normalized` are expected bit-identical to the unfused route**
   (asserted by the GPU test).
2. **Down** consumes the BF16 `normalized` and the BF16 `pair` with
   `mma.sync.m16n8k16.f32.bf16.bf16.f32`: per 512-column chunk, each of 8 warps owns a
   64-column slice, 4×16-row tiles per 64-row group, NG token groups of 8; splits are
   summed in the fixed warp order into `part[token][chunk][row]`. Inject rows (4 warps,
   scalar FP32 FMA per token) use the same partial layout.
3. **Reduce** sums the per-stream chunks (`for cs: pv = sum over chunks; total += pv`)
   and applies ninfer's scaling: `x = total*0.25`; `lo = BF16(x/(1+exp(-x)))`;
   `injection_out = 2/(1+exp(-x))`.
4. **Up** computes `sigmoid(up_row · lo)` for each stream/feature/token with the same
   m16n8k16 MMA (2-way K-half split, K half = rank/2, 16 feature rows per block × 4
   streams) and writes `BF16(sum_s sigmoid(acc) * normalized[d,s] / 4)`.

Differences from the existing **unfused** `hc_mix` are only the FP32 accumulation order
of the tensor-core dot products (and the 2-way K split in up), exactly like the existing
one-column `hc_fused_pair` is its own ordering. Differences from the existing
**one-column fused SIMT pair** are that prep uses the midpoint-repair fold and
materializes BF16 `normalized`, and down/up use MMA tiles. This is a private ordering of
the opt-in variant and must be gated by PPL / greedy ids / long-context needles, not
assumed bit-identical to the unfused path (the GPU test uses BF16 tolerances for
`block_input` and FP32 tolerance for `injection_out`, and checks `residual_out` /
`normalized` strictly). `FUSE_RED` is required to be 0-ULP identical to the separate
reduce path and the test checks that bitwise.

## 4. Relation to T=9..24 / 25..32, MTP wide frames and Tree-16

- ninfer's verify rectangle width is `draft_window + 1` and `draft_window` is capped at
  15 (`graph_profiles.cpp:57`), so the immediate production target of the wide path is
  **T=9..16** (draft windows 8..15, e.g. MTP k7 → T=8? then wider `--spec`/adaptive frames,
  DFlash2 finish windows and the Tree-16 tree up to 16 nodes all land in NG=2). T=9..16
  is the 16-token NG=2 kernel; T=17..24 uses NG=3.
- T=25..32 requires `NINFER_HC_BF16TC_NG4=1`; no current ninfer verify frame reaches it
  (Tree-16 is ≤16 nodes, MTP graph windows ≤16), but the NG=4 path is provided for
  parity with Strata's `STRATA_HC_BF16TC_NG4` and future wide/tree frames. T>32 chunking
  from `84576583c` is not ported; calls above 32 columns are declined and the caller
  keeps the existing route.
- T=1..8 remain on the existing routes (T=1 one-column fused SIMT pair when
  `NINFER_HC_FUSED`; T=2..8 unfused `hc_combine_norm` + `hc_mix`). Strata's base
  `STRATA_HC_BF16TC` kernels for T≤8 are not ported here; only the wide windows the
  task names.

## 5. Enabling and engine wiring (requires lead approval — outside write scope)

New module-internal API: [wide_pair.h](<H:/TeleAgentWorks/ninfer-4090-port/infer/src/ops/gated_residual/wide_pair.h>)
(`hc_fused_pair_wide`, `hc_fused_pair_wide_workspace_bytes`) and pure host policy in
[wide_pair_policy.h](<H:/TeleAgentWorks/ninfer-4090-port/infer/src/ops/gated_residual/wide_pair_policy.h>).
No public `include/` header was changed. The only engine change needed is in
`src/models/qwen3_8_flash/execution/hc.cpp` (no `text.cpp` change):

```cpp
// hc.cpp includes
#include "ops/gated_residual/wide_pair.h"

// hc_combine() (currently around line 101):
//   also defer for wide tokens when the opt-in is on. hc_flush_pending() already
//   views residual/normalized with hc_pending_tokens_, so a deferred wide pending
//   that never meets a compact mix is flushed through hc_combine_norm correctly.
const bool wide_pending =
    ops::detail::hc::wide_policy::eligible(tokens, ops::detail::hc::hc_geometry().width,
                                           ops::detail::hc::hc_geometry().rank);
if ((hc_fused_enabled() && mtp_ == nullptr && tokens == 1) || wide_pending) { ... }

// hc_mix_into() (currently around line 60), before the existing T==1 fast path:
if (hc_fused_pending_ && weights.compact() && hc_pending_product_.data != nullptr &&
    ops::detail::hc::wide_policy::eligible(tokens, ops::detail::hc::hc_geometry().width,
                                           ops::detail::hc::hc_geometry().rank)) {
    const ops::HcMixWeights mix_weights{*weights.down_fused, weights.up};
    if (ops::detail::hc::hc_fused_pair_wide(residual, hc_pending_product_, hc_.injection,
                                            norm_weight, config_.rms_norm_eps, mix_weights,
                                            work_, residual, normed, hc_.input, hc_.injection,
                                            ctx_.execution_view())) {
        hc_fused_pending_ = false;
        ... same verify_dump / nan_probe as the T==1 fast path ...
        return;
    }
}
```

The existing `NINFER_HC_FUSED` one-column path is unchanged; `NINFER_HC_BF16TC=1` alone
does not change any behavior until this wiring is added. If the wide call returns false
(opt-in off, columns out of range, or NG4 dynamic shared memory unavailable) it has not
touched any output, so the existing flush + unfused route runs.

Env reference: `NINFER_HC_BF16TC=1` enables T=9..24; add `NINFER_HC_BF16TC_NG4=1` for
T=25..32; add `NINFER_HC_BF16TC_FUSE_RED=1` for the fused reduce (requires base). No
`controller_recipe.h` default is proposed now; the wide path should stay opt-in until
PPL / 24-id / long-context gates pass. `NINFER_HC_BF16TC_FUSE_RED` counter rule: one
self-resetting counter set per CUDA stream, allocated lazily outside capture; a stream
that is capturing before its counter exists falls back to the separate reduce kernel.

## 6. Files and line map

- [src/ops/gated_residual/wide_pair_policy.h](<H:/TeleAgentWorks/ninfer-4090-port/infer/src/ops/gated_residual/wide_pair_policy.h>) — pure host policy: env switches, T domain, geometry, workspace layout (79 lines).
- [src/ops/gated_residual/wide_pair.h](<H:/TeleAgentWorks/ninfer-4090-port/infer/src/ops/gated_residual/wide_pair.h>) — module-internal `hc_fused_pair_wide` declaration, workspace query, contract comment.
- [src/ops/gated_residual/wide_pair.cu](<H:/TeleAgentWorks/ninfer-4090-port/infer/src/ops/gated_residual/wide_pair.cu>) — operand validation (same rules as `hc_combine_norm` + `hc_mix`, plus workspace disjointness), FUSE_RED stream counters, per-token `Args` build, launch and `CUDA_CHECK`.
- [src/ops/gated_residual/kernel/fused_gr_wide.cuh](<H:/TeleAgentWorks/ninfer-4090-port/infer/src/ops/gated_residual/kernel/fused_gr_wide.cuh>) — `TokenArgs`, `Args`, `launch` contract.
- [src/ops/gated_residual/kernel/fused_gr_wide.cu](<H:/TeleAgentWorks/ninfer-4090-port/infer/src/ops/gated_residual/kernel/fused_gr_wide.cu>) — `prep_kernel` (L92), `reduce_row_group` (L170), `down_wide_kernel<NG, FuseRed>` (L207), `reduce_wide_kernel` (L393), `up_wide_kernel<NG>` (L446), `ensure_down_smem` (L575), `launch_ng` (L628), `launch` (L666). `DownWideSmem<NG>` is 38,912 / 47,104 / 55,296 bytes for NG=2/3/4; only NG=4 needs `cudaFuncAttributeMaxDynamicSharedMemorySize` (opt-in ≥ 55,296 + 1024 on sm_89's 101,376).
- [src/ops/gated_residual/sources.cmake](<H:/TeleAgentWorks/ninfer-4090-port/infer/src/ops/gated_residual/sources.cmake>) — adds `wide_pair.cu` and `kernel/fused_gr_wide.cu`.
- [tests/ops/gated_residual/test_fused_wide_host.cpp](<H:/TeleAgentWorks/ninfer-4090-port/infer/tests/ops/gated_residual/test_fused_wide_host.cpp>) — host-only policy/geometry/workspace test.
- [tests/ops/gated_residual/test_fused_wide.cpp](<H:/TeleAgentWorks/ninfer-4090-port/infer/tests/ops/gated_residual/test_fused_wide.cpp>) — GPU parity test (T=9,16,17,24,25,32; widths 512/2048/2560; ranks 64/256/320; FUSE_RED and in-place injection alias checks).
- [tests/ops/gated_residual/tests.cmake](<H:/TeleAgentWorks/ninfer-4090-port/infer/tests/ops/gated_residual/tests.cmake>) — registers `ninfer_hc_fused_wide_host_test` and `ninfer_hc_fused_wide_test`.

## 7. Verification performed here and suggested GPU gates

Performed (no project build, no GPU):

- Standalone `g++ -std=c++20 -O1 -I src -I include tests/ops/gated_residual/test_fused_wide_host.cpp` → exit 0, ran: `fused wide policy: ok`.
- Standalone `nvcc -c` of `kernel/fused_gr_wide.cu`, `wide_pair.cu` and `test_fused_wide.cpp` with the project's sm_89 flags (CUDA 13.5, `-std=c++20`, `--generate-code=arch=compute_89,code=[compute_89,sm_89]`, `--split-compile=0`, `-rdc=true`, same include roots; outputs to a temp dir, not `build-win`): all exit 0. `fused_gr_wide.cu` ptxas: 0 spills; down kernels use 96–118 registers, up kernels 82–95; static shared 38,912 (NG2 down) / 47,104 (NG3 down) / 32,768 / 37,888 / 43,008 (up NG2/3/4); NG4 down uses 55,296 dynamic shared memory.

Suggested validation when lead builds/wires:

1. `ninfer_hc_fused_wide_host_test`: covers default OFF, base/NG4/FUSE_RED gating, T boundaries (8/9/24/25/32/33), geometry limits (width multiple 512 ≤2560, rank multiple 64 ≤320), workspace alignment/offsets.
2. `ninfer_hc_fused_wide_test` on RTX 4090 (Qwen4 geometry 2048×256 first): residual exact, normalized within 1 BF16 ULP (expected exact), block_input/injection within the mix criteria; FUSE_RED vs separate reduce bitwise; injection input==output bitwise; then the 512×64 and 2560×320 geometry sweeps (rank-320 covers the partial 32-column up K tail).
3. Existing gated-residual suite (`hc_*`, `hc_mix*`) must stay green; default paths were not edited.
4. Model gates after hc.cpp wiring: greedy 24-id gate and short PPL against the unfused route; long-context needles (32K/128K/262K, C1/C4/C8 as applicable) with `NINFER_HC_BF16TC=1` only vs `+NG4+FUSE_RED`; T=9..16 verify (MTP k7/DFlash2/Tree-16) token/greedy agreement; then decide default promotion. Because down/up have their own FP32 accumulation order, expect small BF16 flips rather than 0-ULP vs unfused; capture the acceptance threshold before promotion.
5. Performance: `NINFER_HC_OP_TIMING`/nsys around `hc_fused_pair_wide` vs `hc_combine_norm` + `hc_mix` at T=9..16 (and 25..32 if a frame is available). Strata reports the wide single-pass benefit grows with T because down/up weights are read once; the expected ninfer win is in decode verify rounds, not prefill chunks.

## 8. Risks / limitations

- **Opt-in only; not wired.** Until hc.cpp is updated, the new code is dead at runtime; docs and tests are the contract.
- **Numeric drift vs unfused** is allowed only by this opt-in's private ordering (same policy as the existing fused P1); gate with PPL/24-id/long-context. `residual_out`/`normalized` are intended bit-identical, but if a future compiler contracts the norm sum differently the test's BF16 tolerance still applies while the exact residual check remains.
- **FUSE_RED counters**: per-stream persistent device memory (256 unsigned per stream) allocated outside capture; a captured first call falls back to the separate reduce; an aborted/mid-failure launch can leave counters nonzero and should be treated as a process-level fault. Do not share one stream's counter set across concurrent streams.
- **NG4 shared memory**: needs `cudaFuncAttributeMaxDynamicSharedMemorySize` for 55,296 B; if the device cannot opt in, the wide call declines (false) and the caller must run the existing route. sm_89 opt-in is 101,376 B, so it fits; smaller devices are handled by the decline.
- **Skipped by instruction**: SM120 256-CTA/DSM cluster, PDL (sm_90+), T>32 chunking. `84576583c`'s T>32 slice reuse and `0a36b83b1`'s non-Q4 static_assert are not ported.
- **Geometry domain**: only widths 512..2560 multiple of 512 and ranks 64..320 multiple of 64; `hc_fused_pair_wide` returns false outside and on T outside 9..32. No changes to Q5 separate-weight (`HcSeparateMixWeights`) or final-mix forms; this is Block-form compact BF16 only, matching the existing `hc_fused_pair`.
