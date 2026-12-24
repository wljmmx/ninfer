# DSV41 validation: upstream tests, IQ2_XXS, DSpark, vision, process bridge, local performance

Date: 2026-12-24 (Asia/Hong_Kong). Task: `task-99`, owner `strata-port-reassess`.
Status: **completed on the local RTX 4090 (24 GiB) / 64 GiB RAM host; token released.** No vendored
upstream source was modified and no `.ninfer`/fork conversion was used.

## Result first

- The upstream test build (`-DSTRATA_BUILD_TESTS=ON`) succeeded. CTest ran 3/3 tests green,
  including the CUDA Q1_0 test. The unregistered Windows Engram overlap host test was compiled and
  passed separately.
- **IQ2_XXS** generated text from the complete official direct-GGUF set (five shards + Engram).
- **DSpark** loaded and drafted on IQ1_S: 50/50 offered drafts accepted over 13 rounds; the same
  prompt's 64-token decode was 19.51 tok/s versus 13.64 tok/s on the warm non-DSpark repeat.
- **Vision** loaded the 32-block mmproj tower on the 4090, encoded an 84×84 test image in 144 ms
  (8 tokens) and answered a raw image question with `red` (it then repeated the word). This is a
  limited grounding smoke, not a VQA benchmark.
- The **official `--serve` process boundary was exercised with the official tokenizer**: C1 and C4
  both worked; direct CLI, C1 serve, and C4 produced identical tokens for the common prefix.
- The root-CMake convenience target `strata-dsv41` was built successfully.
- All runs stayed **SSD-streamed**, not fully resident. Observed gains/losses are single-session
  measurements, not a controlled performance qualification.

## 1. Environment and integrity

- GPU: NVIDIA GeForce RTX 4090, 24,564 MiB; system RAM 64 GiB.
- Host Windows, MSVC 19.52.37032 x64, CMake 4.4.4, Ninja 1.13.2, CUDA 13.5.37.
- DSV41 executable: `build-strata-dsv41/strata-dsv41.exe`, version
  `strata-dsv41 0.1.90 build 715c2c3b1`, built from vendored commit `715c2c3b1` under task79.
- Dataset: complete, SHA-verified official IQ1_S (208.11 GiB) and IQ2_XXS (240.68 GiB) sets.
  IQ1_S runs use 5 shards + the IQ4_NL Engram table; optional DSpark/vision files are passed
  explicitly where tested. No `.ninfer` artifact exists or was used.
- No vendored source changed. All logs and harnesses cited below are under the ignored
  `H:\repo-current\.temp\task99\` directory.

## 2. Upstream tests

Configured a separate test tree with the same standalone source and
`-DSTRATA_BUILD_TESTS=ON -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89`.

```text
ctest --test-dir build-strata-dsv41-tests --output-on-failure
1/3 ds4_q10_test ............ Passed 0.05 sec   (host Q1_0/quantized arithmetic)
2/3 ds4_q10_cuda_test ....... Passed 0.23 sec   (GPU Q1_0 test)
3/3 ds4_mv_arch_test ........ Passed 0.03 sec   (host multi-vendor architecture policy)
100% tests passed out of 3; total 0.37 sec
```

The CMake test registry does not include `engine/tests/dsv41/ds4_engram_overlapped_test.cpp`.
Following its source-header build instructions, it was compiled separately with MSVC and run:
all five encode formats, batch sizes 1–512, direct/unbuffered NVMe mode and handle-leak checks
passed (`ALL TESTS PASSED`, exit 0). This was a CPU/NVMe test; the optional 256 MB `--bench`
profile was not run.

The compile-only trees contain no NInfer tests and the upstream CMake does not register the
HIP/Metal/SYCL tests on this CUDA host. Those backends remain unvalidated here.

## 3. Direct-GGUF runs

All commands use `--max-context 32768` and `--verbose`. The two optional features were disabled unless
named in the table. `tok/s` below is the engine's decode figure from its `decode:` line, not a
long-run serving benchmark.

| Run | Model / options | Load | Prompt | Decode | Key placement |
|---|---|---:|---:|---:|---|
| First smoke (task79) | IQ1_S; DSpark/vision off; `Hello` | 13.0 s | 1 tok, 367 ms | 16 tok, 2.044 s, 7.34 tok/s | 15.50 GB VRAM experts (2,395/15,360); 33.2 GB RAM store |
| Eiffel baseline, first | IQ1_S; DSpark/vision off; 11-token prompt | 13.1 s | 11 tok, 1.899 s | 64 tok, 5.145 s, **12.24 tok/s** | 15.50 GB VRAM experts; RAM store 32.6 GB; 90.9% RAM hit |
| Eiffel baseline, repeat | same (warm OS cache) | **6.9 s** | 11 tok, 1.856 s | 64 tok, 4.619 s, **13.64 tok/s** | same placement; 90.9% RAM hit |
| Eiffel with DSpark | IQ1_S + DSpark; vision off | 7.7 s | 11 tok, 1.874 s | 64 tok, 3.230 s, **19.51 tok/s** | DSpark 7.23 GB kept on CPU/RAM; main VRAM experts 14.21 GB; 88.0% RAM hit |
| Capital question | IQ2_XXS; DSpark/vision off; 5-token prompt | 13.5 s | 5 tok, 1.540 s | 20 tok (EOS), 3.678 s, 5.17 tok/s | 15.49 GB VRAM experts (1,756/15,360); 32.8 GB RAM store; 70.8% RAM hit |
| Vision, natural question | IQ1_S + mmproj Q8_0; DSpark off; 84×84 RGB, 8 image tok, 22 token prompt | 7.3 s | 22 tok, 2.460 s | 24 tok, 2.487 s, 9.25 tok/s | vision tower 319 MiB on CUDA0; VRAM experts 15.15 GB; 31.7 GB RAM store |
| Long prompt 900 | IQ1_S; DSpark/vision off; repeated 4049-char text | 7.1 s | 900 tok, 13.492 s, **66.71 tok/s** | 8 tok, 1.506 s, 4.65 tok/s | 43.8% RAM hit at decode; 454.3 MB/token read |
| Long prompt 4100 | same; repeated text | 6.9 s | 4,100 tok, 38.972 s, **105.20 tok/s** | 4 tok, 0.715 s, 4.20 tok/s | 26.4% RAM hit at decode; 573.5 MB/token read |

The first smoke and both Eiffel baseline runs show the same ~15.5 GB VRAM expert capacity.
Load time is cache-sensitive: the repeat run
loaded in 6.9 s vs 13.1 s for the first Eiffel run. DSpark's 19.51 tok/s versus 13.64 tok/s is a
single sequential sequence (cold baseline, DSpark, warm baseline), not counterbalanced ABBA;
do not treat it as a qualified speedup. It reported
13 rounds, 50 drafts offered, 50 accepted, 4.92 tokens per round, and drafting 62.85 ms/round.
On this host the drafter experts stayed in host RAM/CPU while main-trunk VRAM kept its full
14.21 GB; `DS4_DSPARK_VRAM=1` was not tested.

The IQ1_S/DSpark and IQ1_S/no-DSpark Eiffel outputs were the same 64-token sequence; the model
simply repeated the raw prompt text. The IQ2_XXS capital continuation was
` Paris. Wait, that's wrong. Let me correct: The capital of France is Paris.<EOS>`, stopping
after 20 tokens of its requested 32. These raw unprompted continuations are sanity checks, not
quality scores.

### Optional components

- **DSpark**: loaded 48,526 tensors from 7 files (`dspark=yes`), exit 0. Its own experts were
  placed on CPU/RAM (7.23 GB) and 13 drafts rounds were accepted 50/50 on the 64-token run.
  Its per-position acceptance was 11/11, 10/10, 10/10, 10/10, 9/9. Combined DSpark + vision and
  DSpark on IQ2_XXS were not tested.
- **Vision**: loaded 47,582 tensors from 7 files (`vision=yes`), 32 vision blocks on CUDA0
  (BF16 TC, 319 MiB), and encoded a synthetic 84×84 RGB image (red upper half, blue lower half,
  white centre) in 144 ms to 8 tokens. A first prompt phrasing ended at EOS immediately; the
  second (`<image>What is the color of the upper half of this image? Answer:`) produced `red`
  and then repeated it. This proves the direct image path and basic grounding, not general VQA
  quality. Vision + DSpark together and CPU vision mode were not tested.

## 4. Tokenizer/process bridge and C1/C4

A temporary Python validation harness (`bridge_client.py`) loaded the official tokenizer from
IQ1_S shard 1, generated token IDs, launched `strata-dsv41.exe --serve` with private stdin/stdout
pipes, parsed `READY`/`PP`/`T`/`DONE`, and detokenized the returned IDs with the same official
tokenizer. The harness is validation code under `.temp/task99/`, **not a committed production
bridge**. No OpenAI/Anthropic HTTP facade exists in the current NInfer tree for DSV41.

- **C1** (`READY 32768 stop`, prompt 11 tokens, `GEN 48`): 48 tokens, `DONE 48 11 1886.9 3476.6 ...`;
  decode 3.4766 s = **13.81 tok/s**; process wall from command to done 5.364 s including prefill.
- **C4** (`READY 32768 stop multi=4`, four prompts sent together; `GEN 48 rid=N ...`): all four
  completed. Per-request decode 9.168 s / 8.504 s / 7.442 s / 0.202 s; three produced 48
  tokens, one stopped at EOS after 1. Total **145 tokens in 11.049 s = 13.12 tok/s** wall
  aggregate. The long single-run requests took **5.24–6.45 tok/s each**, versus 13.81 tok/s
  for the matching C1 request (different prompts are not a strict speed comparison).
- Determinism across the boundary: the direct CLI's first 48 tokens, the C1 serve response,
  and request 1 of the C4 run were identical. This validates tokenization/detokenization,
  protocol framing, and the process boundary for this workload.

The `--serve` protocol is line-based and uses `GEN <max_new> [key=value ...] <ids>`; for
multi-conversation mode `rid=N` is a key after `max_new` and `T`/`PP`/`DONE` carry the rid.
The engine's source comments specify this contract at `ds4_main.cpp:9-23` and the parser is
`parse_gen`. The production bridge still needs HTTP request/responses, chat template, tool
calling, streaming and error mapping; none of those was added in this task.

## 5. Root CMake target and build artifacts

The optional root option was exercised in a throwaway tree
(`.temp/task99/wrapper-build`) with `-DNINFER_BUILD_STRATA_DSV41=ON`, CUDA 89 and NInfer apps/tests
off. Root configure took about 10.3 s and `cmake --build ... --target strata-dsv41` completed 41/41
actions. The resulting executable reports `strata-dsv41 0.1.90 build 715c2c3b1`. No GPU run was
needed for that wrapper check. Normal NInfer targets were not built or changed.

## 6. What this does and does not establish

Established:

- Native Windows CUDA 13.5 build from the untouched vendored source, including test targets and
  the optional CMake wrapper.
- Direct five-shard GGUF loading for both quant builds; IQ1_S includes Q1_0 tensors and ran
  successfully on the GPU.
- DSpark and vision are reachable from the same engine and work independently on IQ1_S.
- The official tokenizer plus `--serve` line protocol is a workable process boundary in C1 and C4.
- Actual local placement: dense trunk + hot experts in VRAM; most routed experts stay in files
  and the auto RAM store holds only tens of GB. Long prompts increased prefill speed in these
  runs but made the following decode much slower as the expert cache thrashed.

Not established / gaps:

1. **No quality or parity qualification.** Repeated/incorrect raw continuations appeared; no
   perplexity, logits, KLD, or answer accuracy was measured. No chat template was used in these
   runs.
2. **No full 32K or 1M context test.** The longest prompt was 4,100 tokens at `--max-context 32768`.
   It repeated one sentence, so Engram row-cache hit rates (99.7%) and expert reuse are
   unrepresentative of natural text.
3. **No controlled benchmark matrix.** Load/decode varied with OS cache; DSpark was one
   sequential cold-baseline/DSpark/warm-baseline sequence; C4 used different prompts and one
   EOS. No ABBA, repeated seeds, or p50/p95 latency.
4. **DSpark + vision combined**, DSpark on IQ2_XXS, CPU vision mode, and `DS4_DSPARK_VRAM=1`
   were not run. No `kv_resident`/KV-spill boundary was stressed.
5. **Production serving bridge is missing.** The tokenizer/process test harness is temporary.
   NInfer's actual `ninfer` / `ninfer-serve` remain Qwen-only; no integration tests exist there.
6. Upstream HIP/Metal/SYCL code paths and tests were not built or run; only CUDA 13.5/sm_89.

Logs: `.temp/task99/ctest.log`, `engram_test_run.log`, `iq2xxs.log`, `iq1_eiffel_nodspark*.log`,
`iq1_eiffel_dspark.log`, `iq1_vision*.log`, `iq1_long900.log`, `iq1_long4k.log`,
`serve_c1.*`, `serve_c4.*`, `wrapper_configure.log`, `wrapper_build.log`.
