# Upstream tokenizer helpers (Strata v0.2.49)

These files are byte-for-byte copies from the official Strata repository at
commit `3a78c82f1db91b6caccec3d5a8b0a4a284372aa0` (the same commit recorded in
`engines/strata-dsv41/UPSTREAM_COMMIT`). They are **outside** the vendored
engine subtree and are not modified.

`__init__.py` is a local empty package marker (not an upstream file); the
upstream `.py` copies remain byte-identical.

| File here | Official path | SHA-256 |
|---|---|---|
| `strata_tokenizer.py` | `terminal/tools/strata_tokenizer.py` | `d2800741e576efd309f5af518621f8e0b65054c6bb98d12badff3a8292c98075` |
| `gguf_reader.py` | `terminal/tools/gguf_reader.py` | `917c1c39227c9b0e97e179a47af98a097cf0d00886891559bde741be3f470332` |
| `LICENSE-strata-MIT.txt` | `LICENSE` | MIT (Copyright 2026 Niko1221 and the Strata contributors) |

The upstream `.py` files carry CRLF line endings (upstream is checked out with
`core.autocrlf=true`; the raw Git blobs are LF).  The local `.gitattributes`
(`* -text -whitespace`) keeps the committed blobs and every checkout
byte-identical; the SHA-256 values above are of those committed CRLF bytes,
which equal the upstream working-tree files (792 and 205 lines, respectively).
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
