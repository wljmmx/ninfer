# Qwen4 / Qwen4Exp — FINAL5 report (2026-12-23)

- Repo: `H:/TeleAgentWorks/ninfer-4090-port/ninfer`, branch `qsa-host-tier-batch-pager`.
- Runtime code: **`9fc7ef42fed44f1b2d4351d560c40d2ae4cd73cf`** (task65 `ae1f4ab81` + P0d `8b706780d` + P2 sizing groundwork `9fc7ef42f`); packaging docs/copy HEAD **`78a5c33d0a6d93e6b1390cd588847858c01cb3f4`** (task66 on top; docs/copy only). Worktree clean at build.
- Release: **`R:\infer-a3b-release-20261223-final5`**. **Sole release directory under `R:\`**; the superseded `R:\infer-a3b-release-20261222-final4` was removed after final5 passed (see §6).
- Final4 report `final-report-2026-12-22.md` remains the carried-forward feature/no-go reference; final5 supersedes its release/status sections.

## 1. Clean build and final exe hashes

Full clean-first rebuild from the HEAD tree: 1168-step build, apps linked 2026-12-23 00:43:01–00:43:13 +08
(log `.temp/release_final/build_final5.log`; apps from clean object set, both unit exe rebuilt in
the same clean build at 00:37 and passing). No old final4 binary is included.

| program | bytes | mtime +08 | SHA-256 |
|---|---:|---|---|
| `ninfer.exe` | 467,109,888 | 00:43:01 | `a5888cb6ba63058d12418aceb0933dc6e517ae6d51ae52cf20a53aa72f901529` |
| `ninfer-serve.exe` | 468,885,504 | 00:43:05 | `a17aa8c33740f72273b56577929fc240092f298c277a1ce6beadc2737299110f` |
| `ninfer-perplexity.exe` | 465,209,856 | 00:43:09 | `f03629e4b6dcd5e9566378b18de14fa4c0ff2b7d2dfd64b6e58d6a086a8f1a85` |
| `ninfer_bench.exe` | 466,467,840 | 00:43:13 | `58deb842806e8b3ad409d3e8720a4db124af022a160749a0619cf538a01e9dac` |

## 2. Final5 gates (fresh build-win exes)

- **24-id/PPL — q4native, precision, e2 all exact** (clean env, bench_mutex + guard floor8000;
  min_free 14241.4 MiB, killed=false, 89.6 s; `.temp/release_final/final5_variant_gates.out` and
  `final5_gate_*` logs):
  - q4native: `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`;
    PPL `overall 1441 0.161607 1.175399`.
  - precision: `760 1156 369 30506 1092 7701 310 381 449 23513 5020 883 2548 286 2414 2512 328 48 16451 19 12 18 20 33`;
    PPL `overall 1441 0.163670 1.177825`.
  - e2: `760 1156 369 30506 1092 7701 310 381 449 23513 5020 593 3274 4108 883 2548 286 2414 3376 48 16451 19 12 18`;
    PPL `overall 1441 0.161579 1.175366`.
- **Vision smoke — PASS** (console launch, q4native max_context8192 C1 fp8, `--vision --spec mtp
  --draft-tokens 2 --no-thinking`; guard min_free 21380.5, killed=false, 26.8 s). Response
  `usage.prompt_tokens_details.cached_tokens`: image1 `white` cached0 (prompt103) →
  text_between `OK` → **same image2 `white` cache96** (0.089 s) → **different red image3 `Red`
  cache0** → text_after `OK` (cached21). Launch argv has **no `--no-cuda-graph`**. Logs:
  `[vision] host-resident weights ... deferred`, `[vision-reclaim] free=815.6 ... shrink expert
  pool 17692.0 -> 17180.0 MiB`, `... upload allowed (pool 17183.9)`, `[vision] promoted ...
  resident for reuse`, `[prefix-match] vision-span checkpoint reuse enabled frontier=96 prompt=103`,
  `[graph] disabled: speculative decoding (mtp) runs the draft path eagerly`.
  Evidence `.temp/release_final/final5_vision*`.
- **Canonical clean benchmark** (fresh `ninfer_bench.exe`, q4native, -p4096 -n128 --kv-dtype fp8
  --max-ctx8192 -r3 --warmup1): run1 pp4096 **12337.52 ± 139.50** / tg128 **185.40 ± 0.35**;
  run2 **12330.04 ± 142.15** / **185.53 ± 0.35**.
- **Console/throughput/no-auto-no-graph tests** (`.temp/release_final/final5_console_*.log`):
  test_console_loop `ok`, test_console_control_state `ok`, test_console_env `ok`, inline scripts
  syntax ok 2. These include task62 rate/helper assertions, task63/66 copy assertions, no-auto
  `--no-cuda-graph` and near-tier-guard coverage.
- **Unit tests from same clean build**: `ninfer_controller_recipe_test` → `controller recipe: ok`;
  `ninfer_kv_checkpoint_test` → `ALL OK` (`.temp/release_final/final5_unit_*.log`).

## 3. Packaged final5 verification

- Package after `finalize_release5.py` + release-notes snapshot update: **28 files,
  2,111,849,289 bytes**; 27 checksummed files + `SHA256SUMS.txt`; all 27 verified 0 bad.
- `manifest.json` SHA-256 **`cc3fd4b2ba3ad5e03f8d4a2bc91b11f8738c6b78e6930b74346b3a72396461b2`**
  (commit `9fc7ef42…`, docsCommit `78a5c33d0…`, release `2026-12-23-final5`, builtUtc
  `2026-12-22 16:43:01` UTC, 4 programs, expert profile
  `d50b58d5e3c870ca42d476bb18c934b1256147cae568a07236aae308b1166146`).
- `SHA256SUMS.txt` SHA-256 **`4ebdd8adcc3f2ebbd094538cb17ad58094ca7e38c7486e788e14d3bcccb3738d`**;
  `docs/release-notes.md` SHA-256 `45c5316acf3901bd2ab447b30d9d9c4373d1d760c5326280f2eb43dac6975695`
  (equals repo notes). Console files and canonical benchmark also equal repo.
- **Packaged-exe re-verification PASS**: packaged 24-id/PPL all three variants exact (guard
  min_free14206.8, killed=false, 89.4 s); packaged vision smoke same sequence exact — cached0 /
  cached96 (same image White) / cached0 (red Red) / text-after OK, guard min_free21075.7, 26.0 s,
  no `--no-cuda-graph`; packaged bench canonical clean run pp4096 **12380.88 ± 9.21** /
  tg128 **185.43 ± 0.17**. Logs `.temp/release_final/final5rel_*` and `final5_vision_packaged*`.

## 4. Scope / limits

- **P2 device-only verify is groundwork only; no speculative graph:** task57 P0/P0b/P0c/P0d guards
  and the 1024-id/41-slot admission/seat sizing are in; full device verify integration is not.
  MTP runs eager draft path; `engine.cuda_graph=false`; `14c6193aa` was reverted by `702edd3f0`.
  Console never auto-adds `--no-cuda-graph`.
- P0d hardening drains/synchronizes before host-leg pivot rewrites; the once-seen warmup flake was
  not reproduced in 18 P0c + 10 P0d short MTP runs. Not claimed as proven root cause; MTP eager
  stable.
- Task65 vision-span reuse is enabled by default (same image cache96/White; different image
  cache0/Red); `NINFER_VISION_PREFIX_REUSE=0` restores task64 refusal. Only same-media prefix
  reuse; no cross-image reuse.
- Task58 host-resident vision weights with first-image lazy singleflight promotion; task60 dynamic
  first-image reclaim (no-shrink / shrink 512MiB steps floor1024 / upload allowed / per-request
  HTTP503 on unserviceable pressure) are the current lazy-vision behavior.
- Carried limits from final4 remain: LMCache T2 no-env paired unverified; 262K auto seat policy not
  separately retested in this audit; R4/R5/R6/R8/R9/R10/T4 and R1/R2 no-go records; final4 section
  is the detailed historical reference. The final5 live vision smoke used q4native 8192/C1, not a
  262k C4 run.

## 5. Package file hash list

`SHA256SUMS.txt` covers exactly: 4 programs (`ninfer.exe`, `ninfer-serve.exe`, `ninfer-perplexity.exe`,
`ninfer_bench.exe`), 13 runtime DLLs, 6 console files, 2 docs (`release-notes.md`,
`canonical-benchmark.md`), `profiles\q4_expert_profile.bin`, `manifest.json` = 27 checksummed files.
Package inventory detail is in the release directory itself.

## 6. R-root cleanup evidence

- Before: `Get-ChildItem R:\ -Directory` contained `infer-a3b-release-20261222-final4` and newly
  created `infer-a3b-release-20261223-final5` (other five old release dirs already absent).
- The old final4 console server (`python.exe` pid 38840, cmdline
  `R:\infer-a3b-release-20261222-final4\console\lmcache_console.py`) held the final4 console
  directory; after final5 PASS it was stopped (38840) and an orphan WSL host whose cwd was
  `R:\infer-a3b-release-20261222-final4\console` (pid 43944) was terminated to release the handle.
  Then **only `R:\infer-a3b-release-20261222-final4` was removed** (path checked before deletion).
- After: R-root release dirs = **only `infer-a3b-release-20261223-final5`**; `R:\model`,
  `R:\Unsloth`, `R:\.temp`, `R:\_benchreg_tmp`, `R:\ncu-temp` still exist. No model/.temp/Unsloth
  content was deleted or modified.
