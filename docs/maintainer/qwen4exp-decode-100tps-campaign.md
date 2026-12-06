# Qwen4Exp single-stream decode: the 100 tok/s campaign, opened

Status of the decode target for `R:\model\qwen4exp\qwen4exp-iq3_xxs-v6.ninfer` (Qwen3.8-Flash-Next,
the Qwen4Exp family), single sequence, **no MTP**, on the RTX 4090 box (sm_89 port). This document
opens the campaign: it records the measured starting point, the budget the target implies, the
gates, and the measurements that are in flight. Conclusions land here as they are measured; nothing
in this file is a projection unless it says so.

## The target, stated as arithmetic

100 tok/s on one stream is **10.0 ms per token**. Everything below is measured on this box for this
artifact unless marked otherwise.

## Starting point (measured 2026-12-06)

Command (the gate's shape; `.temp/i139/gate24.args`):

```
build-win/apps/ninfer.exe R:\model\qwen4exp\qwen4exp-iq3_xxs-v6.ninfer \
  --prompt "The capital of France is" --max-new 24 --greedy --kv-dtype fp8 \
  --max-context 2048 --print-token-ids
NINFER_UPLOAD_TURNS=8 NINFER_UPLOAD_STAGE=1 NINFER_EXPERT_LAYER_WINDOW=1 \
NINFER_MOE_ROW_BLOCK=64 NINFER_BUDGET_EXPERT_MB=15000
```

| what | value |
|---|---|
| decode | **20.1 tok/s** (19.9–20.1 over three runs) |
| `[stage] round` | `host_submit=48.1–50.7 ms gpu_span=48.9–51.3 ms wait=0.6–0.9 ms` |
| `[census]` per decode token | **2,024 kernel calls**: `ggml::linear` 1,632, `mix::up_mma_mix` 776, `ggml::routed_swiglu_gate_up` 384, `ggml::routed_swiglu_down` 384, `ggml::swiglu_pair_tail` 96 |
| per-token expert traffic | ≈20 MB/token H2D (6.4 GB cumulative over ≈330 tokens) plus on-demand SSD reads for deep tokens |
| pool / host tier | 24,704 of 73,728 experts resident; 49,024 host-tier slots pinned (32,018 MiB); no cold range |

### What the shape of the number says

`host_submit ≈ gpu_span` and `wait < 1 ms`: the step thread submits the token at the same rate the
Device drains it, so the GPU is not the pacer — the host is. The token also costs **2,024 launches**,
so the host time is dominated by per-launch cost (≈24 ms of the 48–51 ms is submission). This is a
**launch-count** problem before it is a kernel-efficiency problem, which is the opposite shape from
`decode-per-token-budget.md` (a different model there: 48 layers 27B IQ3_XXS, 18.2 ms GPU / 17.7 ms
host at ~27 ms/token). Numbers from that document must not be quoted for Q4Exp without relabelling.

### Two configurations that did not move the number

- `NINFER_BUDGET_EXPERT_MB=30000` (28,428 experts resident, 7,456 more than the gate budget):
  19.0 tok/s, i.e. no change. Cutting the host-fetch count does not help while the host is the pacer.
- `NINFER_HOST_TIER=off`: the variable is **not** an off switch — it re-asserts the tier
  (`src/models/qwen3_5/execution/expert_stream.cpp:5907`). The run at 19.3 tok/s was still a
  host-tier run, so this arm measured nothing and is not evidence either way. A proper no-tier arm
  needs the budget planner, not this variable.

### Anchors from the ledger, before any of this campaign's own numbers

Two earlier measurements fix what the machine can do and what the target really means. Both were
re-measured today rather than quoted, because every arm below depends on them:

- **Prefill is not host-bound.** The gate run prints `prefill speed 37.1 tok/s` for 57 prompt tokens
  in 1.5 s while the same run decodes at 21.7 tok/s. Prefill submits far more work per launch and
  reaches its bandwidth; decode submits 2,024 launches per token and does not. That is the same
  conclusion the `host_submit ≈ gpu_span` shape points at, from the other side.
- **Strata's no-drafter number on this box is higher than the plan assumed.** `ledger 95`
  (`src/runtime/engine/host_arena_budget.h:55-59`) records 39.97 GiB pageable + 14.70 GiB VRAM cache
  giving 92.7–95.0% hit and **86.2–95.5 tok/s** with no MTP. The portability work therefore has an
  operator-level target, not a hand-waved one: at 95% hit the same 6.8 GB/step is 6.8 ms and the
  remaining step cost is what separates 86 from 100.

### Arms measured today (2026-12-06, idle box, gate ids)

Every arm below was checked bit-for-bit against the gate ids
`760 1156 369 9859 264 4145 3296 883 264 328 895 938 5968 1 318 7949 4816 310 381 264 82170 364 328 895`.

| arm | decode | note |
|---|---|---|
| gate (pinned tier, CUDA graph requested) | 21.7 / 23.0 tok/s | idle box; the earlier 19.9–20.1 was measured with workers running |
| `--no-cuda-graph` | 22.1 / 22.9 tok/s | no effect: the graph was already skipped on this path |
| `NINFER_EXPERT_HOST_MODE=pageable` | **17.6 tok/s** | ids still exact; the pageable tier is slower than pinned for this artifact |

The graph arm confirms the structural lever cannot be bought with a flag — the capture is illegal on
the split path itself (`[graph] skipped` line above), so unfreezing it requires the split path to stop
doing a per-layer host fetch, which is the residency question, not a graph flag.

### A hazard found the hard way, and its rule

One run hung **after** the model was resident (`[experts] host tier slots=49024` printed, then no
token for four minutes) with the process at 35 GB RSS. It did not die on `taskkill` or
`Stop-Process`; it needed `NtTerminateProcess` through an `OpenProcess` handle. Root cause not yet
established — the candidate is the per-token H2D wait racing the host tier fill, which is exactly the
structure the split path has. **Rule for every remaining arm:** one `ninfer` process at a time, a hard
timeout on every run, and an assertion that no `ninfer` process survives the run. A hung run is
evidence, not an inconvenience, and must be reported with its last printed line.

### The CUDA graph is off on this path, by design

```
[graph] skipped: layer needs host fetch (pool cannot hold every layer; the split path's stream
sync is illegal inside a capture)
```

Every-stride capture of the whole token is the single largest structural lever (2,024 launches → 1),
and it is blocked by the split path's per-layer host fetch and its stream sync. Whether this is
*reachable* on 24,564 MiB for this artifact, and what the graph is worth today (`--no-cuda-graph`
A/B), is being measured — see the table below.

## Gates

Bitwise, for every change in this campaign:

- 24-id gate (gate run is **without** `--no-thinking`; adding it changes the ids, measured):
  `760 1156 369 9859 264 4145 3296 883 264 328 895 938 5968 1 318 7949 4816 310 381 264 82170 364 328 895`
- 4K prefill first token `The`, the same 24 ids; PPL `7.441868`; logits dump `e7ceb89dff4eb40b`;
  `[ring2] artifact=0`.

A performance change that moves an id is reverted, whatever it does to tok/s.

## Measurements in flight

| id | question | method |
|---|---|---|
| k1 | Which files are live on the Q4Exp per-token path, and where does the 48.9 ms gpu_span go per kernel family? | nsys decode window, CPU-side API trace, per-kernel table, gap accounting |
| k2 | How few launches can one token need, and what is the CUDA graph worth today? | `--no-cuda-graph` A/B, per-layer launch budget arithmetic, capture-legality analysis (file:line) |
| k3 | Does the 35B-A3B MoE path run today, can the Qwen4 35B GGUF be converted, and what operators/dtypes does the 35B need? | run `qwen3_6_35b_a3b.ninfer`, converter inventory, `src/ops/moe/operands.cpp` whitelist |
| k4 | Which KV dtypes (including the `rk*` family) and weight encodings actually work end-to-end, and which degrade silently? | one run per `--kv-dtype` value, whitelist vs observed behaviour |
| k5 | Which Strata decode mechanisms are portable here, item by item, on sm_89 with 24,564 MiB? | file:line pass over `H:\TeleAgentWorks\.temp\strata-official` |

The results land in the sections below as "Outcome: …", each with the command and the number that
produced it.

## Outcome (to be filled as measurements land)
