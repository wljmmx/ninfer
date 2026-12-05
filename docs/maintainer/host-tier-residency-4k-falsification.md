# Host tier residency on the 4K prefill: the 190 MB/layer is a prefetch, not eviction

**Status: measured, premise falsified. No engine change made.** Tree stays at the campaign report
(`555a94ec0`); this note is the evidence for closing the "hold the host tier across layers"
objective. Reproduce with the runner and tags listed at the bottom.

## What was asked

"Make the host expert tier retain across layers within one prefill instead of evicting per layer, so
the 190 MB/layer artifact → arena fill (48 × = 8.9 GB) becomes a one-time working-set fill." Target:
4K prefill 2.1–2.2 s → ≤1.75 s, wall ≈8.6 → ≤8.2 s, gate bit-exact.

The premise carried three assumptions, each of which has a measurable signature:

1. something evicts seats between layers (`NINFER_EXPERT_LAYER_WINDOW=1` rolling, P0.6a gap
   eviction, or the tier's `routed_capacity`/grant fraction),
2. therefore the same experts are re-read, so the fill is churn,
3. therefore holding them would cut the 8.9 GB.

## What was measured

`NINFER_HOST_FILL_TRACE=1` prints one `[host-fill-io]` line per fill (285 of them over 144 banks on
the 4K prompt), with `bytes` = deep-read bytes only, `hits` = experts already resident, `hitmb` =
resident bytes skipped, and `spec` = the speculative (`fill_ahead`) leg.

Baseline, pinned, grant 19,521 MiB / 29,887 seats, prefill **2.19 s / 1.85k tok/s**, wall 8.7 s:

| leg | fills | experts | bytes | already resident |
|---|---|---|---|---|
| speculative (`spec=1`, `fill_ahead`) | 141 | 25,374 | 14,063 MB | — |
| own (`spec=0`, the layer's fill) | 144 | 25,836 | 9,390 MB | 8,949 experts / 4,986 MB |
| **total** | 285 | 51,210 (42,261 unique) | **23,454 MB** | |

Fill-thread time 1,466 ms at 16.78 GB/s. The per-layer total is flat, not declining — it is 437, 429,
623 MB for layers 0–2, 584/539/468 for 22–24, 483/548/571 for 45–47 (avg 488 MB = own 190.5 + ahead
299.2, exactly the report's decomposition).

The same binary with `NINFER_HOST_FILL_AHEAD=0` (no speculative leg, own fill only):

| leg | fills | experts | bytes | hits |
|---|---|---|---|---|
| own only | 144 | 25,836 | **14,375 MB** | **0** |

`hits = 0` on every one of the 144 banks is the decisive number: **across a whole 4K pass each
bank's expert set is read exactly once and never re-filled. There is no eviction and no re-read to
recover.** The 4,986 MB the baseline reports as "already resident" is entirely the ahead fill's
contribution — that is the only reuse in the pass, and it is reuse of a set that was guessed.

Raising the arena does not move a single byte. `NINFER_EXPERT_HOST_ARENA_MB=24000` (36,745 seats,
+6,858 slots):

```
fills=285 experts=51,210 jobs=42,261 bytes=23,454 MB banks=144     (identical to 19.5 GiB)
```

so capacity is not the limiter either — it was already not the limiter, and 2.0× the grant changes
nothing but cache. (That run's prefill fell to 1.31k tok/s / wall 10.9 s because a 24 GB pin squeezes
the 30 GB artifact's page cache — the same trap as report P5a.)

## Why the 8.9 GB exists

Cluster the waste directly:

```
pass minimum        = 48 × 254,435,328 B                = 11,647 MB   (the routes the uploader reads)
own fill                  (AHEAD=0)                     = 14,375 MB
speculative read never reused = 14,063 − 4,986          =  9,079 MB   = 48 × 189 MB  ← the 8.9 GB
pool-set widening  = 14,375 − 11,647                    =  2,729 MB
budget: 11,647 + 9,079 + 2,729                          = 23,455 MB   ✓ matches the trace
```

* **9,079 MB (the whole 8.9 GB claim) is the speculative `fill_ahead` leg read and never used.**
  `expert_stream.cpp:4950-5078` prefetches *this* layer's `distinct` ids into the *next* layer's
  bank, because the next layer's routes are unknowable there. Two independent 245-of-344 draws
  overlap by chance: 34.8–35.8 % reuse, i.e. 65 % of a 299 MB/layer guess is trash. It reads 14 GB
  to move 5 GB off the critical path.
* **2,729 MB is over-fill inside `distinct` itself**: the fill covers 538 experts a layer against the
  408 the uploader actually uploads (`keys=408 uploaded=408 bytes=254,435,328`), i.e. 179 filled per
  bank against 136 uploaded, so 6,252 experts a pass are read off the artifact and never copied. It
  is *not* the Ledger-113 `wanted` union: `NINFER_HOST_FILL_WANTED=0` (a temporary gate that drops
  `wanted[index]` from the candidates at `expert_stream.cpp:4834-4836`) measured **byte-identical**
  — 285 fills, 51,210 experts, 23,454 MB, 8,949 hits — so the extra 43/bank is already inside
  `distinct`. That gate changed nothing and was reverted; the tree carries no engine change. The
  uploader's key set is decided later (`upload_step`), so trimming the fill to it is not a
  local change.

Deleting the whole speculative leg (`AHEAD=0`) removes 9,079 MB of read — and is **not faster**.
Interleaved A/B, same binary, one pinned config per run (`pinned=19,013–19,558 MiB`, `src_ssd=0` on
every prefill line):

| pair | baseline ktok/s | AHEAD=0 ktok/s | Δ |
|---|---|---|---|
| 1 | 1.84 | 1.74 | +0.10 |
| 2 | 1.75 | 1.68 | +0.07 |
| 3 | 1.79 | 1.80 | −0.01 |

mean **+0.053 ktok/s** for the baseline (≈3 %, at the edge of run noise). Wall is mixed (8.4/8.9,
8.4/8.9, 8.5/8.3). The trade is visible in the per-layer split: `front=14.644 ms wait=4.324` with
ahead against `front=21.495 wait=2.798` without — the ahead leg hides ~7 ms of fill per layer behind
the upload drain, and that hidden time is worth about what the 5 GB of reuse buys on the critical
path. Removing the *useless* 65 % is not on offer: which 65 % is unknowable at fill time, and the
vote-ranked cap that tried to guess it is report P3y (negative).

### Noise floor — read the byte counts, not the 3 % deltas

Same binary, same pinned config, back to back: 4K prefill runs span **1.67–1.86 ktok/s (11 %)**. A
deliberately *no-op* build (an env gate that measured byte-identical fills) still produced a
uniform "+6 %" because the second arm of every pair came later and page cache had warmed. So the
A/B above is only usable because (a) arms alternate and (b) every pair prints the grant. Treat
`AHEAD=0 ≈ −3 %` as "at the noise edge, trend negative", and treat the deterministic numbers
(23,454 MB, 14,375 MB, `hits=0`, `bytes` unchanged at 2.0× grant) as the findings.

## Why residency cannot reach ≤1.75 s

Concurrency, not volume: the 8.9 GB is already off the critical path. The exposed host leg is the
254 MB/layer the uploader genuinely needs at 16.8 GB/s ≈ 15 ms/layer ≈ 720 ms a pass, against
886 ms of GPU kernels — the 2.0 s floor the campaign report already derived. Retention can only
remove a leg that is already hidden.

Capacity arithmetic, for the record: the pass touches 42,261 distinct (bank, expert) pairs
(23.45 GB) but only *needs* 25,836 (14.4 GB); the tier holds 29,903 seats (19.5 GiB). So the needed
set fits with 4,067 seats to spare and **zero seats are forced out** — that is why the own fill's
`hits = 0` is a statement of perfect retention, and why the 190 MB/layer must be paid: it is each
layer's unique expert set being read for the first time, once.

To reach Strata's shape (nothing filled inside the window) the tier would have to hold the whole
touched set before the window: 42,261 slots ≈ 23.5 GB of arena, and it would have to fill at engine
init — but the routes are not known until the prompt arrives. The only route-free prefill is the whole
expert complement: 144 banks (48 layers × 3) × ~333 experts = **32,018 MiB** — the artifact's entire
expert payload, i.e. **667 MiB per layer** (3 banks) and 31.3 GiB for all 48 layers, against a 19.5 GiB
arena (60 % short) and report P5a (a 32 GB pin measured *slower*: the 30 GB artifact's page cache
goes). Strata gets away with it because its complement is static
(`engine/src/core/expert_cache.cpp:790-801`, 39.97 GiB loaded at 5.97 GiB/s off-wall, 10,414 slots
prefilled in 1.3 s) — a shape this tier cannot copy without ≥64 GB of RAM or a static complement,
which a routed pool does not have.

**The device side has the same arithmetic.** One layer's routed set is 254,435,328 B = 242.6 MiB, so a
whole 4K pass is 48 × 242.6 = 11,647 MiB (11.4 GiB) — it *would* fit the 14,829 MiB device pool. But
the pool installs a new set per layer (`set_resident_experts(wanted[index])`), so it pays the same
11.4 GiB in 48 slices with a sync behind each: `[graph] skipped: layer needs host fetch (pool cannot
hold every layer; the split path's stream sync is illegal inside a capture)`. A pass-scoped device
ring would not move one byte over PCIe (each expert is copied once either way); it would only let the
48 slices be issued ahead of the layers instead of at their gates. That, not retention, is the leg
Strata buys with `stage[2]` + `ev_ready/ev_done`.

**Per-layer mandatory eviction: 0 bytes. Bytes that must be read per layer: 254.4 MB (needed) +
up to 299.2 MB (the current guess). Nothing to reclaim by holding.**

## Gates

* `[host] pinned prefix: pinned=19,568 / 18,637 MiB`, `[split] upload … src_ssd=0.0MB` on the 4K
  prefill in every run quoted above.
* 24-id gate, pinned, twice: `760 1156 369 9859 264 4145 3296 883 264 328 895 938 5968 1 318 7949
  4816 310 381 264 82170 364 328 895` — both bit-exact, first token id 760 (`The`).
* No engine change; nothing to regress.

## If someone wants the fill volume down anyway

`NINFER_HOST_FILL_AHEAD=0` is the one-line config that produces exactly the shape the objective
asked for — each expert read once a pass, cumulative fill 23.45 GB → 14.4 GB, no churn — at a
measured ~3 % prefill cost (2.19 → 2.25 s). It is a loss on the metric this campaign optimises, so
it is documented and not applied. `NINFER_HOST_FILL_AHEAD_CAP` / `=all` / `_PICK=id` are the
pre-existing controls; all were negative (report P3y, and `=all` re-evicts its own seats and brings
`src_ssd` back).

## Reproduce

```
$env:NINFER_EXPERT_HOST_MODE="pinned"        # grant then follows free RAM: print it in every run
$env:NINFER_UPLOAD_TURNS=8; $env:NINFER_UPLOAD_STAGE=1; $env:NINFER_EXPERT_LAYER_WINDOW=1
$env:NINFER_MOE_ROW_BLOCK=64; $env:NINFER_BUDGET_EXPERT_MB=15000; $env:NINFER_SPLIT_TIMING=1
$env:NINFER_HOST_FILL_TRACE=1                # one [host-fill-io] per fill
ninfer $(cat .temp/i139/fox4050.args)        # 4052 tokens, --max-new 1
```

Tags behind this note: `.temp/i139/{b0,b1,c1,a5}.err.log` (traced), `{b2,b3,b4,a1,a2,a3}` (clean A/B),
runner `.temp/i139/tier_retain/tr.ps1`, table `.temp/i139/tier_retain/ab1.txt`.
