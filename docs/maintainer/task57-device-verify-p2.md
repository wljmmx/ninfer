# task-57 — P0 guard + P2 device-only verify placement (working notes)

> **Status at final5 HEAD (`9fc7ef42f`, 2026-12-23):** P0/P0d guard fixes
> (`07ad89498`, `0cfd84dbb`, `709c5cfcb`, `8b706780d`) and **only the P2 sizing
> groundwork** (`9fc7ef42f`) are committed. The full P2 device-only verify integration
> gates in this document are **not implemented and not claimed**; no speculative graph
> is enabled. `task65` (`ae1f4ab81`, vision-span checkpoint reuse after QSA streamed-row
> snapshot fix) is independent of this P2 work.

## P0 validated baseline (commit 709c5cfcb, P0d 8b706780d on top)

- `VerificationPassScope` marks the target-verify rectangle and the MTP alignment block;
  `ExpertStream::host_leg_decode` refuses wide verify (and `draft_block_` streams). Ordinary C4
  decode keeps the host-leg fast path (same column count as k3 verify, so the phase flag, not the
  column count, is the discriminator).
- The fused MTP draft block has its own `ExpertStream::draft_block_` flag (routed_moe with
  `layer == nullopt`). It is excluded from the permanent host-leg pivot (`pivot_partition` filters
  it), its `host_leg_decode` always returns false, and `ffn()`'s routed split path sets
  `MtpDraftBlockScope` while executing it.
- The q4native+MTP profile (120 banks) is extended by the last complete layer's same-role rows to
  the 123-bank seat plan at startup and (task-60) at vision reclaim.
- P0d hardening: `pivot_partition()` calls `cache_->wait_for_progress(stream)` and
  `cudaStreamSynchronize(stream)` before `pivot_install()` rewrites pool sets. Motivation: a rare
  (`1/3` reported by c1 once, not reproducible in 18 P0c + 10 P0d short MTP runs) warmup crash
  right after the first post-prefill pivot could be an in-flight prefill upload writing into a
  just-reassigned slot. Keep the hardening; do not claim it is proven to be that race's cause.

## P2 goal

Capture a whole speculative verify family (DFlash2 Finish / MTP Round) without the permanent
host-leg partition (which reads the host alias through PCIe for wide verify and regressed ~3x on
near tier), and without any host readback/ensure inside the capture.

The fast eager verify path is the split path's dynamic placement: route ids are read back on the
host, `ensure_split` selects the pool window and `prepare` uploads the missing experts. A whole
token graph cannot include those waits.

### Existing device-only prototype to extend

`CpuDoorbellRuntime` (`ffn.cpp`, ~1717+) already has per (layer, run) device state:

- `ops::moe_pool_admit`: advances the wanted set from GPU router ids.
- `ops::moe_pool_seat`: assigns pool slots/free list and emits placement.
- `ExpertStream::expand_split_from_device`: rewrites mask/offsets in the captured stream.
- `moe_pool_seat_publish_mirror` + `seat_upload_loop` + `split_seat_host_upload`: the mapped seat
  mirror and CPU upload service; a `moe_doorbell_graph_wait` node keeps the GEMM on the stream
  until the uploaded slot is done.
- Currently reachable only from the O1/doorbell capture branch (`ffn.cpp` ~3260-3291) and seeded
  only after an eager `ensure_split` when `graph_doorbell_on && columns == 1`.

### P2 first change (groundwork, this commit)

`AdmitLayer`/`seat_mirror_` were sized for 32 route ids and 40 layer slots. A verify rectangle
routes `top_k * columns` ids (k12 C4 = 8 * 52 = 416; a future C8 k12 = 832), and the fused MTP
draft block is the 41st layer slot (banks 120-122). We raised the fixed cap to 1024 ids and 41
slots (`kAdmitLayerSlots`, `kAdmitMaxIds`), including the seat mirror words
(`2624 + kAdmitMaxIds`), the mirror count (`41 * 3`), default `NINFER_POOL_SEAT_LAYERS` and
`seat_upload_streams_`. This is inert for the existing columns==1 prototype; it removes the
hard limits that would silently truncate a verify round's routes or skip MTP's draft banks.

## Required P2 integration gates (not yet implemented)

1. Enter the device-placement path for verify (`verification_pass()`), for `columns > 1`, with
   no host readback/ensure: use device admit/seat + mirror upload and a masked `routed_swiglu`
   with the refreshed `and3` masks. Recompute the mask **after** admit/seat (the current
   `mask_span` and3 is captured before `admit_launch`; do not rely on the stale mask).
2. Seed the admit state for the actual verify route shape on the host outside capture, and for
   every layer including the MTP draft block (`draft_block()` banks). Upload capacity and the
   doorbell work-ring must cover the verify miss set; do not silently drop a route.
3. MTP draft streams use `planned_tier` lazy `static_set_` after a pivot; the device path must
   keep the MTP banks' admission/seat state consistent with the text layers' permanent partition
   (or run the draft block through its own device placement).
4. Fallback at a round boundary if the ring/slots cannot cover the verify width; no mid-capture
   fallback. Verify exact acceptance/token content against eager, then 24-id/PPL gates.
5. Memory: the admission state grows by ~0.5 MB and the seat mirrors to ~1.8 MB; negligible
   against the expert pool, but verify must not allocate per-round device state or use host alias.

## Validation order after P2 code

- 4000/32 k3 MTP C1 eager: stable (10/10 after P0d); 13500/256 dec 52.1, acc 54.5% (P0d).
- DFlash2 eager C1 13500/256 dec 77.2, acc 16.8% (P0d); k12 columns13 stays on the split path.
- Then dev-only prototype: single layer admission/seat unit check vs eager masks; then DFlash2
  Finish capture C1/C4, MTP Round capture C1; compare acceptance and content hashes.
