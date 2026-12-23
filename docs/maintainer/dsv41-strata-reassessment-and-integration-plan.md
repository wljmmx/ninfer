# DeepSeek-V4.1-Flash-1214: DSV41 reassessment and official-engine integration plan

Date: 2026-12-23 (Asia/Hong_Kong). Tasks: `task-78` reassessment and `task-79` implementation.
Status: **reassessment complete; the official engine is vendored; no configure, build, or GPU run yet.**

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

At the time of inspection the IQ1_S download was not complete (shard 4 was still a `.part`); the
converter watcher was stopped and downloads continue. The first run waits for complete, verified
official files, or uses the alternate complete IQ2_XXS set.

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

- **No build evidence yet.** CMake/Visual Studio/CUDA combinations, Windows linking, and actual
  executable behavior remain unverified. The first gate is a clean configure/build of the untouched
  upstream target and its host tests. A local toolchain error must be separated from engine bugs.
- **Capacity.** IQ1_S full set is 208.11 GiB; the 24/64 host needs SSD expert streaming (26 GiB
  beyond the planner's VRAM+RAM placements) and a 103 GiB Engram read path. "It runs" is not "it
  fits" and is not a throughput result.
- **Artifact completion.** The download is in progress; do not launch against partial files.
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

1. Finish the vendor manifest/commit review and preserve the exact upstream baseline.
2. When the build token is available, run a native Windows configure/build on the isolated source
   tree with CUDA architecture 89; collect the first compile/link failures before changing code.
3. Run the upstream host tests that the target provides (`ds4_q10_test`, `ds4_mv_arch_test`) and
   only then the first IQ1_S/IQ2_XXS token baseline on the 4090.
4. Design the tokenizer/process bridge as a separate follow-up; do not start fork Q1_0 edits or
   convert weights to `.ninfer`.
