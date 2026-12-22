# final4 console hotfix — 2026-12-22 19:5x

## What was found live

- The packaged `console/lmcache_console.py` looked for the q4native tuned profile only at the
  source-tree path `R:\.temp\qsa_stream\q4_expert_profile.bin`. The final4 package ships the same
  profile at `<release>\profiles\q4_expert_profile.bin` (same SHA-256
  `d50b58d5e3c870ca42d476bb18c934b1256147cae568a07236aae308b1166146`), so the tuned preset was
  silently skipped: `profile not found - dynamic placement`, chunk stayed 1024, no tuned env.
- After the profile path was fixed and the console restarted, the tuned preset applied, but the
  old launcher still added `--no-cuda-graph` for every q4native >=128k launch and the full tuned
  geometry was too large once vision+DFlash2 were present; auto-safe fell to
  EC14000/32768/state1 or full geometry entered WDDM low-memory mode.

## Fixes

- `14cf342f2` console resolves both source-tree and packaged-release profile locations.
- `7b9976ba8`/`0d74e761c` task51 console changes:
  - auto `--no-cuda-graph` only for q4native 1M/c8; q4native 262k C4 no longer forced eager.
  - DFlash2 draft remains configured by the operator; k12 retained (task50 A/B: k12 fastest in the
    old 262k scene; docs' 62.8%/301.8 was k6 at max_context4096/prompt361/max_new64).
  - memory tiering: with vision or DFlash2 and free<24300MiB, use near-full
    EC14900/QSA slots49152/state1; full EC16000/49152/state4 enters WDDM governor and is not safe
    at the measured free memory; below 22000MiB use low geometry. Operator env wins.
  - q4native 262k C4 with dflash2 still has the engine's design-time eager draft path:
    `[graph] disabled: speculative decoding (dflash2) runs the draft path eagerly`. No-spec uses
    CUDA graph; task52 measured C4 near no-spec decode 90.6 tok/s vs dflash2 k12 78.2;
    near no-spec C1 long 150,743-token prompt: TTFT 23.72s / prefill 6.39k tok/s / decode 96.7.
    Full geometry with no-spec still entered WDDM governor (free_after707.7 then free327.9);
    near tier measured free_after1415.7-1510.3, governor inactive, mode performance.

## Deployment

- Console file in `R:\infer-a3b-release-20261222-final4\console\lmcache_console.py` hotpatched from
  repo HEAD (`236d1a318`; includes 0d74e761c plus the explicit-draft pass-through change);
  original backed up at
  `H:\TeleAgentWorks\infer-4090-port\ninfer\.temp\final4_console_backup_20261222_1949.py`.
- Executables, manifest.json, profile, docs, etc. unchanged. Only SHA256SUMS line for
  `console\lmcache_console.py` updated to
  `32d5e93ff4183bcd23c20ca51527e91643c8be255e776e9c3c4aaadd6b7df98d`;
  new SHA256SUMS SHA-256
  `691e0363e80afe92bc5fe1b27433cf137e0a84974824980f84942047cf295326`.
- Console restarted with `NINFER_CONSOLE_TUNED=1`, q4native262k C4 vision dflash2 draft12,
  LMCache attached, `NINFER_TIER_PLE=0`; actual launch: chunk4096, no `--no-cuda-graph`, tuned preset
  40 env, near tier; `free_after_mib=1471.8`, WDDM inactive, mode auto; short smoke request
  19 tokens decode79.5 tok/s.
- The console's saved Speculative option remains DFlash2 k12. Task52 shows no-spec+CUDA graph is
  the faster route at 262k C4/long prompts; switching that default requires user confirmation.
- DFlash2 draft semantics fixed after user review: `--draft-tokens` is **not capped**; k12 is only
  the default when the flag is absent. Explicit operator values 1..15 pass through untouched.
