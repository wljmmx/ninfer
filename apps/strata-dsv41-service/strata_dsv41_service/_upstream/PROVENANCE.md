# Upstream tokenizer helpers (Strata v0.2.40)

These files are byte-for-byte copies from the official Strata repository at
commit `715c2c3b1d19d4b87b1a930e20a3286d25765d11` (the same commit recorded in
`engines/strata-dsv41/UPSTREAM_COMMIT`). They are **outside** the vendored
engine subtree and are not modified.

`__init__.py` is a local empty package marker (not an upstream file); the
upstream `.py` copies remain byte-identical.

| File here | Official path | SHA-256 |
|---|---|---|
| `strata_tokenizer.py` | `terminal/tools/strata_tokenizer.py` | `d12a0a81b6a12115362b5516371d67bd54bbcffd28ea9a1a7174a0686a563685` |
| `gguf_reader.py` | `terminal/tools/gguf_reader.py` | `57af877834016f2d84492c616965b7965b7d312dc51490402df8f1c449e95b2f` |
| `LICENSE-strata-MIT.txt` | `LICENSE` | MIT (Copyright 2026 Niko1221 and the Strata contributors) |

The upstream `.py` files carry CRLF line endings.  The local `.gitattributes`
(`* -text -whitespace`) keeps the committed blobs and every checkout
byte-identical; the SHA-256 values above are of the files as stored in Git.
The MIT license file's Git blob SHA-256 is
`949b9b0aada7476006469e58ee4ffb0e0f68c2d9137e90a356757b61a09d37f0`.

Why these two files: `strata_tokenizer.py` is Strata's reference implementation
of the DeepSeek-V4.1 tokenizer (byte-level BPE with the `joyai-llm` /
deepseek3 pre-tokenizer split), and `gguf_reader.py` is its metadata-only GGUF
reader. They are the tokenizer the upstream `--serve` clients use.

The Python package `regex` is required for the tokenizer's Unicode pre-tokenizer
pattern. No engine/CUDA code is involved in loading the tokenizer; it reads the
small first shard's GGUF header and never loads weights.

The vendored engine (`engines/strata-dsv41`) is unchanged and is not imported
as a Python package. Chat templates are **not** copied here: the service reads
`tokenizer.chat_template` from the model GGUF at startup so the exact template
that the GGUF was trained with is used (the official upstream fixture is an
older 1214 template and differs from the IQ1_S GGUF by three lines).
