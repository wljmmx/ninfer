"""DSV41 tokenizer access.

The official reference implementation lives in Strata's
``terminal/tools/strata_tokenizer.py`` and ``gguf_reader.py``; both are copied
byte-for-byte under ``_upstream/`` at upstream commit 3a78c82f1 (Strata
v0.2.49).  The tokenizer is loaded from the model's own shard-1 GGUF metadata
(``tokenizer.ggml.*``),
never from a separately trained or converted vocabulary.
"""

from __future__ import annotations

from pathlib import Path


def read_gguf_metadata(path: str | Path) -> dict:
    from ._upstream import gguf_reader

    return gguf_reader.GGUFFile(Path(path)).metadata


def load_tokenizer(path: str | Path):
    """Load the official byte-level BPE tokenizer from a GGUF file's metadata."""
    try:
        from ._upstream import strata_tokenizer
    except ImportError as exc:  # pragma: no cover - exercised only without requirements
        raise RuntimeError(
            "the DSV41 tokenizer needs the 'regex' package; install "
            "apps/strata-dsv41-service/requirements.txt"
        ) from exc
    tokenizer = strata_tokenizer.Tokenizer.from_gguf(Path(path))
    # Convenience attribute used by the service.  The official value is the
    # GGUF tokenizer.ggml.eos_token_id (1 for DeepSeek-V4.1-Flash-1214).
    tokenizer.eos_id = tokenizer_eos_id(tokenizer)
    return tokenizer


def tokenizer_eos_id(tokenizer) -> int:
    eos = getattr(tokenizer, "eos_id", None)
    if isinstance(eos, int):
        return eos
    special = getattr(tokenizer, "special_ids", None) or {}
    value = special.get("tokenizer.ggml.eos_token_id")
    if value is None:
        value = special.get("eos")
    return int(value) if value is not None else 1


def tokenizer_vocab_size(tokenizer) -> int | None:
    tokens = getattr(tokenizer, "tokens", None)
    try:
        return len(tokens) if tokens is not None else None
    except TypeError:
        return None
