# Qwen4-35B-A3B q4native context defaults

Three context presets, one per KV/context class:

- `qwen4-35b-a3b-q4native-262k.json` — **measured** current 262k profile
- `qwen4-35b-a3b-q4native-512k.json` — memory-model candidate (not yet live A/B)
- `qwen4-35b-a3b-q4native-1m.json` — memory-model candidate (C1/C2 only; C4/C8 disabled by default)

Each file contains `tiers.c1`, `tiers.c2`, `tiers.c4`, `tiers.c8`. A tier carries its own
`max_concurrency`, `expert_cache_mb` (stable EC), and `prefill_chunk` (and may override a
common field, as the 262k C8 tier does for `state_image_device_slots`). Tiers with
`enabled: false` document the reason (RAM/headroom infeasible on this 24GB/65GB box under the
default 19GiB expert arena) and must not be advertised as supported defaults.

Output length is **not a per-concurrency setting**. `common.default_max_tokens` is a standalone
config default (262144, official thinking-mode max, same for C1/C2/C4/C8): an explicit request `max_tokens` wins; otherwise
the config default applies; config may override it, and `null` can mean a remaining-context
policy. Admission separately enforces the hard feasibility clamp
`effective <= max_context - prompt_tokens`; that clamp is **not** the default value and does not
make the default vary with prompt length. `max_tokens` does not preallocate memory: generated
tokens occupy KV/QSA sequence slots incrementally up to the shared max_context; the output text
buffer is small and separate. Thinking/reasoning tokens count inside `completion_tokens`, `max_tokens` and the same context window: 32K can be consumed entirely by thinking (observed live requests hit output limit at32000), Official Qwen4 defaults: reasoning_effort=high, thinking_budget=131072 (range1–262144; 1–4096 low,4097–131072 high,131073–262144 xhigh; effort alone retains131072; effort and budget cannot be combined). The presets leave thinking_budget unset by default (model-driven; no forced cap); explicit request/global thinking_budget overrides are supported. default_max_tokens=262144 (official thinking-mode output max); the combined completion is still limited by max_tokens. Local engine: generation.thinking_budget defaults unset; per-request OpenAI Chat top-level thinking_budget and Anthropic thinking.budget_tokens are both supported and override the global --default-thinking-budget; thinking_budget and reasoning_effort are mutually exclusive.

Common memory/engine policy in these files:

- QSA slots are **auto** (no fixed env literal): engine derives them from max_context / KV
  geometry, with state-slot-major trade and WDDM recovery. For the 262k C8 vision true-8
  auto-safe near default (state8/EC12800), task-56 resolves the engine default to **16384
  stream slots** (task-55: makespan 235.8→160.3 s, aggregate 3360→4942 tok/s, min WDDM free
  963.3 MiB, enter 0); C8 low/full and other contexts keep their original 4096/auto logic.
  The QSA host-tier window stays 32768 blocks.
- `qsa_visible_tokens` is the context ceiling (512k/1m auto-raise path).
- `expert_host_arena_mb=19000`, `kv_dtype=rk4v4`, `kv_capacity=auto`.
- `state_image_device_slots=1` for C1/C2/C4 (dynamic grow), fixed `q4_expert_profile.bin`
  baseline via console. The 262k C8 near tier is the task-44 true-8 exception:
  `state_image_device_slots=8` and `expert_cache_mb=12800` so all 8 lanes bind without the
  state-slot-major admission grow (EC13000/state8 measured min WDDM free 812.9 MiB; EC12800
  is expected to restore ~200 MiB of headroom).
- WDDM target band `target_free_mib` [1126,1229] with LOW=850 / HIGH=1100 MiB; HIGH is deliberately
  below the target band so a pressure entry can release again.
- EC values are estimated to hold the same ~1.1-1.2GiB free target for longer contexts by
  subtracting the per-concurrency QSA index growth from the 262k measured profile. 512k/1m
  require a fresh-launch/soak validation before being promoted from candidate to measured.

These files are configuration documents / presets. A launcher can map them to
`/api/launch` fields and env knobs; they do not alter engine behavior unless passed.

