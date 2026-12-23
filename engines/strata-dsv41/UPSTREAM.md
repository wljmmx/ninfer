# Vendored Strata DSV41 engine

This directory contains the standalone DeepSeek-V4.1-Flash-1214 engine from
[Strata](https://github.com/Niko1221/Strata), vendored as a **separate engine**. It is not part of
NInfer's Qwen model/runtime stack and does not use `.ninfer` artifacts.

## Upstream pin

- Repository: `https://github.com/Niko1221/Strata`
- Release: **v0.2.40**
- Commit: `715c2c3b1d19d4b87b1a930e20a3286d25765d11` (also in `UPSTREAM_COMMIT`)
- Export date: 2026-12-23 (Asia/Hong_Kong)
- Upstream build target: `strata-dsv41`
- Primary imported backend: NVIDIA CUDA; the complete `engine/src/dsv41` tree, including its HIP,
  Metal, SYCL, and vendor subdirectories, is present unchanged.

## Imported byte-for-byte

| Upstream path | Files | Bytes | Purpose |
|---|---:|---:|---|
| `engine/src/dsv41/` | 77 | 2,844,538 | Standalone engine, CLI, GGUF/safetensors loaders, CUDA kernels, backends |
| `engine/include/strata/` | 567 | 4,598,559 | Strata header tree used by DSV41 and its quant/platform dependencies |
| `engine/src/quant/` | 36 | 714,593 | CPU quant library used by the standalone target |
| `engine/src/platform/io_priority.cpp` | 1 | 2,067 | Windows/Linux I/O priority helper linked by the executable |
| `engine/tests/dsv41/` | 7 | 206,978 | Upstream DSV41 tests, retained for diff tracking and later validation |
| `engine/third_party/strata-ggml/LICENSE` | 1 | 1,078 | MIT notice for the ggml-cpu-derived quant sources |
| `LICENSE` | 1 | 1,093 | Upstream Strata MIT license |
| `tools/packaging/dsv41/NOTICE-dsv41.txt` | 1 | 1,067 | Upstream engine package notice |

Those 691 files (8,369,973 bytes) match the pinned commit's Git blobs byte-for-byte. The import is
deliberately wider than the CUDA linker input: `engine/include/strata/` and the non-CUDA backend
directories preserve the upstream layout and make later upstream structural changes easier to read
and compare. Only the CUDA standalone target is in scope for the first build.

## Restored third-party notice

At the pinned commit, DSV41 source headers still reference `third_party/project-maya/NOTICE.md`
and `LICENSE`, but that directory was removed by upstream commit `f1fce3286` and was not restored
when the engine returned. To keep the notice with the imported code, this vendor tree restores
exactly these two files from the parent of that official commit (`f1fce3286^`):

- `third_party/project-maya/LICENSE`
- `third_party/project-maya/NOTICE.md`

They are original Project Maya notices, not newly authored license terms. They are the only
third-party legal files added here. `engine/src/quant/UPSTREAM.md` records that the quant layer's
SIMD tiers are ported from ggml-cpu (MIT), and `engine/third_party/strata-ggml/LICENSE` is its
notice. DSV41 files also carry Project Maya and exllamav3 attribution in their headers.

NInfer's root license remains Apache-2.0. These imported MIT files retain their own MIT notices;
do not replace or remove them when redistributing this subtree.

## Local metadata and integrity

- `UPSTREAM_COMMIT` — the pinned 40-character upstream commit.
- `UPSTREAM.sha256` — SHA-256 of every file in this tree other than the manifest itself.
- `UPSTREAM.md` — this file.

No upstream source file has local modifications. Integration code lives outside this subtree
(top-level CMake option, build helper, and documentation). The upstream CMake project is:

```text
engines/strata-dsv41/engine/src/dsv41/CMakeLists.txt
```

and its executable target is `strata-dsv41`.

## Update procedure

1. Choose a new Strata release/commit and diff only the imported paths listed above, plus any new
   dependency they reference.
2. Replace the relevant files byte-for-byte from that commit; do not copy across the whole Strata
   repository, its other model engines, or its app/terminal.
3. Re-check missing notices and update `UPSTREAM_COMMIT`, `UPSTREAM.sha256`, and this file.
4. Keep local NInfer integration and any localized kernel tuning outside this tree, or record it
   explicitly as a patch. Do not edit imported files in place without updating this record.

Model weights and tokenizer/chat-template assets are **not** vendored here. The official GGUF
five-shard set, Engram table, DSpark drafter, and vision projector remain separate downloaded
artifacts.
