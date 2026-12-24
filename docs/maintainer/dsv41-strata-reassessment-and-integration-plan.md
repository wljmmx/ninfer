# DeepSeek-V4.1-Flash-1214: DSV41 reassessment and official-engine integration plan

Date: 2026-12-23 (Asia/Hong_Kong); build evidence added 2026-12-24. Tasks: `task-78` reassessment
and `task-79` implementation.
Status: **official engine vendored and built natively; IQ1_S direct-GGUF first-token smoke passed.**
Follow-up validation (tests, IQ2_XXS, DSpark, vision, process bridge, local performance) is in
[dsv41-complete-validation.md](dsv41-complete-validation.md).

## Result and decision

The earlier claim that the fork needed "not rewriting dequant/MMA, just wiring" is withdrawn. The
vendored ggml Q1_0 arithmetic is real, but it is only a primitive. Making the fork's DSV41 path use
it crosses the fork's type registry, artifact vocabulary, converter, GPU bridge and dispatch,
CPU-expert path, runtime gate, and tests. The paused task-77 WIP is 15 modified files plus two new
CUDA files and had not been compiled.

The more important finding is that **official DSV41 is already a separate engine and executable**,
not a family inside the main `strata` executable. Strata 0.2.40's own release builder configures
`engine/src/dsv41` directly and builds target `strata-dsv41` ([CMakeLists.txt:1-24, 327-369](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/engine/src/dsv41/CMakeLists.txt#L1-L24),
[build.py:205-239](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/tools/packaging/dsv41/build.py#L205-L239)).
It therefore needs no reimplementation of its model math inside NInfer.

**Decision, per the user:** port the complete official v0.2.40 standalone DSV41 engine into the
current NInfer repository as a separate engine, preserving its structure so future Strata changes
can be diffed and imported. Keep local NInfer changes outside the imported files; localized kernel
tuning is a later, explicit delta. The fork route (adding Q1_0 to `iamwavecut/ninfer-all`) is
superseded and task-77 remains stopped. This is not "port DSV41 into NInfer's Qwen Engine"; it is
"vendor the separate official engine and integrate at its executable boundary".

## 1. What the evidence says

### 1.1 The official engine is separable, and source build is not a whole-Strata build

- The DSV41 CMake project supports direct configuration as its own source root and builds
  `strata-dsv41` from its own sources plus `strata_quant`, the host loader library, and the DSV41
  kernel library ([CMakeLists.txt:10-24, 90-185, 201-369](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/engine/src/dsv41/CMakeLists.txt#L10-L369)).
- The release builder uses exactly that source directory, `-DSTRATA_ENABLE_CUDA=ON`, and target
  `strata-dsv41`; Windows and Linux are both in its build matrix ([build.py:2-15, 37-41, 231-239, 284](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/tools/packaging/dsv41/build.py#L2-L15)).
- Strata's terminal treats the model as its own engine component, with executable
  `strata-dsv41.exe` and shape `dsv41` ([dsv41_family.py:19-25](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/terminal/strata_control/dsv41_family.py#L19-L25)).
  The optional parent-engine switch is off by default and just adds the same subproject
  ([engine/CMakeLists.txt:1441-1447](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/engine/CMakeLists.txt#L1441-L1447)).
  The release package for DSV41 does not build or use the main `strata` executable.

So Option A ("run the official engine first") does not require a full Strata build, and the chosen
source port can retain the official executable and runtime boundaries. It is not a new in-process
model family for NInfer's `Engine`.

### 1.2 Capability and model format

The current source — not the stale `docs/DEEPSEEK41.md` page — supports Q1_0, the other GSQ-RCO
types, Engram, DSpark-3 and vision:

- The GGUF type table includes Q1_0 as type 41, 128 values in 18 bytes, alongside
  IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS and MXFP8/MXFP4
  ([ds4_direct_gguf.cpp:28-55](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/engine/src/dsv41/ds4_direct_gguf.cpp#L28-L55)).
  The Q1_0 CUDA type and block shape are implemented in
  [ds4_iq.cu:58-70](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/engine/src/dsv41/ds4_iq.cu#L58-L70);
  the CPU Q1_0 lane is in `ds4_q10_cpu.*`, compiled by
  [CMakeLists.txt:149-183](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/engine/src/dsv41/CMakeLists.txt#L149-L183).
- The command line accepts `--model FILE.gguf|DIR`, `--engram`, `--dspark*`, `--mmproj`,
  `--max-context`, `--ssd-cache`, `--vision`, and the ordinary ID/generate/serve entry points
  ([ds4_main.cpp:115-124](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/engine/src/dsv41/ds4_main.cpp#L115-L124)).
  README lists the three GSQ-RCO sizes and the DSpark/Engram/vision companions
  ([README.md:31-41](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/README.md#L31-L41)).

**The official data path is direct multi-shard GGUF. No conversion is needed.** `--model` takes a
GGUF shard (or a directory); a split name `...-00001-of-00005.gguf` is expanded by
`discover_model_shards()` to the numbered shards in that directory
([ds4_direct_gguf.cpp:732-774](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/engine/src/dsv41/ds4_direct_gguf.cpp#L732-L774)).
The official control code describes this as "direct GGUF, no pack step"
([dsv41_family.py:1-5, 36-70](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/terminal/strata_control/dsv41_family.py#L1-L70)).
Engram is read directly as IQ4_NL/Q8_0 GGUF or the official MXFP8 safetensors shards
([ds4_direct_gguf.hpp:1-3](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/engine/src/dsv41/ds4_direct_gguf.hpp#L1-L3));
DSpark and vision are direct GGUF inputs. The old `--pack` CLI remains available for Maya-format
directories, but it is not required by the released five-shard set. This engine consumes neither an
NInfer `.ninfer` artifact nor a forked converter output. The fork converter must stay stopped.

### 1.3 This host can run it, but not fully resident

The host is an RTX 4090 with 24 GiB VRAM and 64 GiB RAM. Strata's own planner uses a 64 GiB RAM
floor and 11.5 GiB VRAM floor and recommends IQ1_S for this combination
([dsv41_fit.py:19-25, 66-80](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/terminal/strata_control/dsv41_fit.py#L19-L80)).
Its computed 32K plan for 24/64, DSpark on and vision on GPU is:

- GPU hot experts: **7.9 GiB**
- RAM expert overflow: **58.0 GiB**
- SSD expert overflow: **26.0 GiB**
- context 32768, parallel 1; Engram is separately streamed from NVMe

The planner's arithmetic is at
[dsv41_fit.py:126-169](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/terminal/strata_control/dsv41_fit.py#L126-L169).
IQ1_S backbone is 96.71 GiB and the full IQ1_S set including Engram/DSpark/vision is 208.11 GiB;
those totals exceed 64 GiB RAM + 24 GiB VRAM. Therefore this is a **functional/SSD-streaming
baseline**, not a claim of memory residency or competitive speed. First-token timing will depend
on NVMe and expert placement. Do not quote Strata numbers as NInfer performance.

At the time of the first inspection on 2026-12-23 the IQ1_S download was not complete. Both IQ1_S
and IQ2_XXS were subsequently completed as 9/9 files and SHA-verified; the only local conversion
watcher was stopped and no forked conversion was made. The run in section 5 uses the complete
official IQ1_S set directly.

### 1.4 Why the fork Q1_0 route is not merely "wiring"

The public fork has `GGUF_PTQ1_0 = 34` (PrismML ternary, 128 values/28 bytes), not GGUF Q1_0
type 41 ([qtype.h:61-65](H:/TeleAgentWorks/.temp/task74/infer-all/src/core/qtype.h#L61-L65)).
Its GGML bridge treats PTQ1_0 as dense-only and has no type-41 dispatch
([ggml_bridge.cu:1690-1696](H:/TeleAgentWorks/.temp/task74/infer-all/src/ops/linear/gguf/ggml_bridge.cu#L1690-L1696)).
Yet its vendored `third_party/ggml-quants` has `block_q1_0`, `vec_dot_q1_0_q8_1`, dequantize and
MMQ tiles. The paused WIP made the scope visible: 15 modified files (type registry, artifact
formats, converter, bridge header/source/vector, linear CMake, CPU expert, executor and tests) and
two new files (`ggml_mmq_q1_0.cu`, `ggml_vec_q1_0.cu`). Its state is not compiled or validated and
is not a base for this work.

The distinction matters: no new Q1_0 bit-level dequant/MMA formula may need to be written, but the
fork still needs new type identity, storage/layout handling, converter support, GPU/CPU dispatch,
MoE selection, allocation, and tests. The original "just wiring" wording understated the review
and maintenance cost, and that fork would need repeated customizations on a non-upstream tree.

### 1.5 Options

| Option | What it requires | Upstream tracking | Assessment |
|---|---|---|---|
| A. Run official `strata-dsv41` directly | Build/use its standalone target, direct GGUF | Exact upstream | Best first functional baseline; no port work, and no whole-`strata` build |
| B. Vendor the official standalone engine as a separate NInfer engine | Copy its CUDA target closure, license/notices, isolated build, later process bridge | Strong: pristine import plus tracked local patches | **Chosen.** Retains the official runtime/executable and gives a clean upstream diff |
| C. Add Q1_0 to the public fork | Registry, converter, artifact format, bridge/launcher, new decoder/CPU lane, runtime gate, tests | Weak: custom non-upstream tree | Rejected. More than arithmetic registration; conflicts with the stated preference |

## 2. Implemented integration boundary (task-79)

### 2.1 Vendored tree

The separate engine is under [`engines/strata-dsv41/`](../../engines/strata-dsv41/).
The import is wider than the minimal CUDA compile list so the upstream layout is readable and
future path references remain valid. The detailed manifest is
[UPSTREAM.md](../../engines/strata-dsv41/UPSTREAM.md).

| Imported path | Files | Bytes |
|---|---:|---:|
| `engine/src/dsv41/` | 77 | 2,844,538 |
| `engine/include/strata/` | 567 | 4,598,559 |
| `engine/src/quant/` | 36 | 714,593 |
| `engine/src/platform/io_priority.cpp` | 1 | 2,067 |
| `engine/tests/dsv41/` | 7 | 206,978 |
| `engine/third_party/strata-ggml/LICENSE` | 1 | 1,078 |
| `LICENSE` | 1 | 1,093 |
| `tools/packaging/dsv41/NOTICE-dsv41.txt` | 1 | 1,067 |

All 691 files (8,369,973 bytes) were compared byte-for-byte with the pinned source and are
unmodified. `UPSTREAM_COMMIT` records `715c2c3b1d19d4b87b1a930e20a3286d25765d11`; `UPSTREAM.sha256`
records a SHA-256 for every file in the subtree except itself.

**Notice gap found and closed.** Current upstream source headers still reference
`third_party/project-maya/NOTICE.md` and `LICENSE`, but that directory is absent at the pinned
commit: upstream removed it in `f1fce3286` and did not restore it with the engine. The vendor tree
restores exactly those two files from the parent of that official commit. They are Project Maya
MIT notices, not new terms. The quant layer's SIMD sources are derived from ggml-cpu (MIT), whose
notice is also included; DSV41 and vendor headers carry Project Maya/exllamav3 attribution
(`engine/src/quant/UPSTREAM.md` in the vendor tree). The NInfer root license remains Apache-2.0;
the imported MIT files retain their notices. A release-packaging review must keep those files.

No upstream source was changed. The vendor tree also contains no app, terminal, or Strata user
documentation, and no other model engine, model weights, tokenizer, or conversions.

### 2.2 Build isolation and optional target

NInfer's root build sets C++23 and global host/CUDA options, while DSV41's standalone CMake sets
C++20 and its own per-ISA compile options
([root CMakeLists.txt:49-58](../../CMakeLists.txt#L49-L58),
[DSV41 CMakeLists.txt:26-28, 120-169](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/engine/src/dsv41/CMakeLists.txt#L26-L28)).
The DSV41 target is therefore **not** an `add_subdirectory` of the NInfer configure. A parent
configure would leak NInfer's standards and global flags into a target that upstream does not test
that way and would distort the upstream quant arithmetic/config.

Added to the root [CMakeLists.txt:46-48, 134-173](../../CMakeLists.txt#L134-L173):

- `NINFER_BUILD_STRATA_DSV41`, default **OFF**.
- When ON, on-demand target `strata-dsv41` runs a nested CMake configure in
  `${CMAKE_BINARY_DIR}/strata-dsv41` from
  `engines/strata-dsv41/engine/src/dsv41`, with CUDA on, HIP off, upstream tests off,
  `STRATA_BUILD_ID=715c2c3b1`, and the NInfer-selected CUDA architecture (89 for the RTX 4090).
- The nested configure is a separate C++20 project; the target is not part of `ALL`. Default NInfer
  configure, Qwen targets, artifacts, and serving code are unchanged.

The equivalent direct build (Windows or WSL) is:

```powershell
cmake -S engines/strata-dsv41/engine/src/dsv41 -B build-strata-dsv41 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_ENABLE_HIP=OFF `
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_ID=715c2c3b1 -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-strata-dsv41 --target strata-dsv41 --parallel
```

Convenience helpers are [build-strata-dsv41.ps1](../../tools/build-strata-dsv41.ps1) (Windows;
run from a Visual Studio Developer PowerShell) and
[build-strata-dsv41.sh](../../tools/build-strata-dsv41.sh). They do not invoke or link NInfer.
Their builds have not been run in this task.

Observed local toolchain: CMake 4.4.4, CUDA 13.5, Visual Studio 2026 Build Tools, Ninja; GPU is
an RTX 4090 with 24 GiB. Upstream documents Visual Studio 2022 with CUDA 13.0-13.2 and Visual
Studio 2026 with CUDA 13.3+ ([SOURCE_INSTALL.md:40-45](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/docs/SOURCE_INSTALL.md#L40-L45)).
The host has a newer CUDA point release than the explicitly named Windows rows, so the source
build is plausible but **unverified**. Native Windows is the first choice; WSL is the fallback
only if the Windows toolchain blocks, not a requirement.

### 2.3 First baseline shape

1. Wait for a complete, hash-verified official set. IQ1_S is the official 24/64 recommendation.
2. Build the standalone `strata-dsv41` target when the build token is granted. No `.ninfer`
   conversion, no fork tool.
3. Sanity-check `--pack-info` and then generate from token IDs with `--ids ... --n ...`, using the
   official DeepSeek tokenizer. A minimal direct-GGUF invocation has the shape:

   ```text
   strata-dsv41.exe --model R:\model\deepseek-v41-flash-1214\IQ1_S\DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
     --engram R:\model\deepseek-v41-flash-1214\IQ1_S\DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf
     --max-context 32768 --dspark off --vision off
   ```

   Shard 1 is the trigger for the built-in shard discovery; all five shards must be present.
   `--engram` is explicit until path auto-selection is proven. DSpark and vision are held off for
   the first token baseline to separate the core engine from optional components; this is a
   deliberate baseline setting, not the official recommended mode.
4. Record stdout/stderr, startup/load latency, VRAM/RAM/SSD read behavior, generated IDs, and
   process exit. Only after that compare with IQ2_XXS or enable DSpark/vision. No speed claim
   before measurement.

### 2.4 Tokenizer and serving bridge (later, not part of this vendoring commit)

The engine accepts and emits **token IDs**; it does not own an OpenAI/Anthropic HTTP protocol or a
tokenizer. It already has a line-oriented `--serve` mode on stdin/stdout (`INFO`/`READY`, `GEN`,
`T`, `DONE`, `STOP`, `QUIT`) as documented in [ds4_main.cpp:9-23](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/engine/src/dsv41/ds4_main.cpp#L9-L23).
That executable boundary is the right seam:

- Keep the DSV41 process as the sole owner of its weights, CUDA context, KV/state, and scheduling.
  Do not link its classes into `ninfer_engine`, route its GGUFs through NInfer's `.ninfer` loader, or
  share Qwen execution graphs.
- Add a separate C++ process adapter for serving later; the official terminal's DSV41 adapter and
  `--serve` protocol are the behavioral reference. It must add DeepSeek tokenization and chat
  template handling; NInfer's Qwen text frontend is not presumed compatible.
- The first milestone is CLI/token IDs, not HTTP. An OpenAI/Anthropic facade, concurrency, tools,
  images, and NInfer `/control` integration need their own contract and tests. Until that bridge
  exists, `ninfer` and `ninfer-serve` remain Qwen-only and no default route changes.

### 2.5 Upstream tracking

- Baseline: one official commit, unmodified files, local `UPSTREAM.md` with source paths and hashes.
- To update: diff the selected upstream paths between the old and new commits, copy only files
  needed by DSV41 plus any new dependency, restore the notice gap if still present, then regenerate
  `UPSTREAM.sha256` and update `UPSTREAM_COMMIT`.
- Any NInfer-specific fix should first be a minimal patch kept outside the imported tree; if an
  imported file must change, record the exact upstream-relative path, reason, and tests in the
  update procedure. Do not re-run the fork's Q1_0 customization.
- Upstream's CUDA/HIP/Metal/SYCL directories are all copied, but only the CUDA target is in scope.
  Do not claim other backends are built or qualified from this host.

## 3. Remaining risks and gates

- **Build evidence is narrow.** A direct standalone build and one IQ1_S token smoke passed on
  2026-12-24 (section 5). The root-CMake convenience target, upstream host/GPU tests, IQ2_XXS,
  DSpark, vision, quality evaluation, and the HTTP bridge were not run.
- **Capacity.** IQ1_S full set is 208.11 GiB; the 24/64 host needs SSD expert streaming (26 GiB
  beyond the planner's VRAM+RAM placements) and a 103 GiB Engram read path. "It runs" is not "it
  fits" and is not a throughput result.
- **Artifact completion and repeatability.** Both official sets are now complete, but a first-token
  smoke is not a quality or throughput qualification. Do not use deleted partial files or a
  forked conversion.
- **Licensing/provenance.** MIT code imported into an Apache-2.0 repository; preserve all notices.
  The restored Project Maya notice and the ggml-cpu-derived quant notice are required
  release inputs. Have packaging treat this subtree as its own license unit.
- **Duplicate stacks by design.** DSV41 keeps its own quant, loader, sampler, vision, DSpark and
  Engram code. It does not reuse NInfer kernels. That is the price of upstream fidelity and is why
  in-process sharing should not be added opportunistically.
- **Bridge scope.** Tokenizer/chat-template/protocol parity is real work after the first token and
  should not be hidden inside the engine import. The NInfer product contracts in `AGENTS.md` will
  need a deliberate update when a second engine becomes a supported entry point.
- **Upstream drift.** Moving paths/flags are tracked by diff, not by merging the whole Strata
  repository. No global "latest" update should overwrite the vendored tree without review.

## 4. Next steps

1. The vendor manifest is committed at `d4ae9fd0c`; preserve that upstream baseline.
2. The direct native Windows build succeeded (section 5). No imported source was changed to make
   it build.
3. Before claiming stronger coverage, build upstream tests (`-DSTRATA_BUILD_TESTS=ON`) and run the
   supported host tests, then repeat with IQ2_XXS and with DSpark/vision explicitly enabled.
4. Design the tokenizer/process bridge as a separate follow-up; do not start fork Q1_0 edits or
   convert weights to `.ninfer`.

## 5. Build and first-token evidence (2026-12-24)

Task-79 received the build/GPU token on 2026-12-24. The native Windows build was performed in a
Visual Studio developer environment, without WSL and without changing the vendored source:

- Visual Studio BuildTools 18.13.1, MSVC `cl` 19.52.37032 x64, CMake 4.4.4, Ninja 1.13.2, CUDA
  toolkit/compiler 13.5.37.
- Configure command: the direct command in section 2.2 (CUDA on, HIP off, tests off,
  `STRATA_BUILD_ID=715c2c3b1`, CUDA architecture 89). Configure completed in 8.1 s.
- `cmake --build build-strata-dsv41 --target strata-dsv41 --parallel 8` completed 41/41 actions
  and linked `build-strata-dsv41/strata-dsv41.exe`, 29,425,152 bytes, SHA-256
  `5CE38777924A3C6E14122E0FE62B4EFCAA6B8D52DD9BC3EBE45F34DAB187BA22`.
- `strata-dsv41.exe --version` returned `strata-dsv41 0.1.90 build 715c2c3b1`.
- Compiler output carried CUDA-header code-page C4819 warnings and one unused-function warning in
  `ds4_kernels.cu`; there were no compile or link errors. No patches were needed.

The first-token run used the complete, SHA-verified IQ1_S direct-GGUF set (five shards plus the
Engram table), with DSpark and vision deliberately disabled for this core smoke:

```text
build-strata-dsv41\strata-dsv41.exe
  --model R:\model\deepseek-v41-flash-1214\IQ1_S\DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
  --engram R:\model\deepseek-v41-flash-1214\IQ1_S\DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf
  --max-context 32768 --dspark off --vision off --verbose --ids 19923 --n 16
```

The prompt ID `19923` is the decoded `Hello` token, generated from the official tokenizer in IQ1_S
shard 1. The process exited 0. Observed results:

- `ds4: direct GGUF loaded 47284 tensors from 6 file(s) (engram=IQ4_NL, dspark=no, vision=no)`.
- Weights loaded in 13.0 s (dense portion 4.0 s). Prompt processing: 1 token in 367 ms. Decode:
  16 tokens in 2044 ms, printed as **7.34 tok/s**.
- Generated IDs: `539,200,19923,201,200,19923,201,200,19923,201,200,19923,201,200,19923,201`.
  Decoded with the official tokenizer this is repeated `Hello` with whitespace; this is a raw
  continuation smoke, not a chat or quality result.
- Placement in this run: dense weights 5.86 GB, experts 15.50 GB (2,395 of 15,360) in VRAM,
  0.03 GB caches, 247 MiB VRAM free; 12,965 routed experts (82.8 GB) stayed in the CPU lane in
  the model files. The automatic RAM store held 33.2 GB (3,228 slots) and reported 76.0% CPU-lane
  expert-hit coverage in this short run, reading 253.2 MB per token. Engram read 48 rows for the
  prompt and 12.8 rows/token across decode, using a 256 MB row cache.
- This confirms the planner's constraint: it ran by reading experts from storage, not by holding
  the model in 64 GiB RAM + 24 GiB VRAM. DSpark and vision were off, so this is not their test
  and not the default full-feature mode.

Local logs: `H:\repo-current\.temp\task79\configure.log`, `build.log`, `first_token.log`.
The optional root-CMake target remains a convenience wrapper around this same standalone project;
the evidence here is from the documented direct configure/build, not from that wrapper.
