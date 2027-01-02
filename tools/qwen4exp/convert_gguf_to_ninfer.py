#!/usr/bin/env python3

r"""Pack Qwen4Exp GGUF shards (plus dflash2 / MTP drafts) into a NInfer v3 container.

Every tensor keeps its original GGML encoding: nothing is dequantised or re-quantised.
Each tensor becomes a v3 `tensor` object whose `format` is the GGML type name
(`ggml_iq3_xxs`, `ggml_q6_k`, ...) and whose `layout` is `ggml_block_v1` - the contract being
"these bytes are the GGML block encoding, unchanged, for this shape and type". The engine must
have those format names registered before it can bind them; this tool only guarantees the file
is byte-faithful to the source.

Container layout: docs/maintainer/artifact-container.md - 32-byte entry header, UTF-8 JSON
directory, zero padding to 4096, logical payload split across `<entry>.part-NNNN` volumes.

Usage:
  python convert_gguf_to_ninfer.py \
      --text R:\model\qwen4exp\IQ3_XXS\...-00001-of-00002.gguf \
             R:\model\qwen4exp\IQ3_XXS\...-00002-of-00002.gguf \
      --dflash2 R:\model\qwen4exp\Qwen3.8-Flash-Next-DFlash2-BF16.gguf \
      --out R:\model\qwen4exp\qwen4exp-iq3_xxs.ninfer --verify
"""

from __future__ import annotations

import re

import argparse
import hashlib
import json
import ast
import os
import struct
import subprocess
import sys
import uuid

import numpy as np
from dataclasses import dataclass, field

# The development checkout. NINFER_GGUF_PY lets a conversion pick another gguf-py: the
# llama-latest snapshot is old and its reader/dequantiser are not compatible with current
# numpy ("'memmap' object is not callable", interpreter access violations on big tensors).
# Set it to an empty string to use the interpreter's installed gguf instead.
_gguf_py = os.environ.get("NINFER_GGUF_PY")
if _gguf_py is None:
    GGUF_PY = r"H:\TeleAgentWorks\.temp\repos\llama-latest\gguf-py"
elif _gguf_py in ("", "-"):
    # "explicitly none": use the interpreter's installed gguf (cmd cannot set an empty var).
    GGUF_PY = ""
else:
    GGUF_PY = _gguf_py
if GGUF_PY and GGUF_PY not in sys.path:
    sys.path.insert(0, GGUF_PY)
import gguf  # noqa: E402
import gguf.quants  # noqa: E402  (dequantize, for the one site whose permutation is inside a row)

ENTRY_MAGIC = b"NINFER\x00\x03"
PART_MAGIC = b"NINPRT\x00\x03"
HEADER = 32
ENTRY_ALIGN = 4096
OBJECT_ALIGN = 256
COPY_CHUNK = 8 << 20


@dataclass
class Source:
    path: str
    reader: object


@dataclass
class Obj:
    id: str
    kind: str
    shape: list | None
    fmt: str | None
    layout: str | None
    src: Source
    src_offset: int
    bytes: int
    offset: int = 0
    sha256: str = ""
    # Rank-1 F32 norms become bf16 on the way in: GGUF stores them F32, while the model's math asks
    # for bf16 (binder exact_format). This is a precision cast of a non-quantised vector, not a
    # requantisation, and it keeps the norm vectors in the representation the kernels expect.
    f32_to_bf16: bool = False
    # GGUF stores a conv1d kernel as [channels, kernel] (kernel values contiguous), while the model
    # wants [kernel, channels] in C order, so the element order has to be transposed on the way in.
    transpose: bool = False
    # F16 -> BF16: same two-byte width, but the model's conv kernels are bf16 operands.
    f16_to_bf16: bool = False
    # `w - 1`: a gamma the GGUF stores folded as `1 + w` while the engine's unit-offset norm adds
    # the one itself. The source element size and encoding are kept so the writer (and the verify
    # pass) can decode, subtract and re-round without inferring them from the target format.
    minus_one: bool = False
    src_elem: int = 0
    src_type: str = ""
    # Rows written in a permuted order: target row i takes source row row_map[i]-th of the source
    # rows (resolved across `segments`, so a merged parent rows-map works too). A row-permutation of
    # a block-quantised matrix moves whole rows, so the encoding survives untouched.
    row_map: list | None = None
    # A payload this tool authors rather than copies (value transforms a row permutation cannot
    # express: log(-A_log), a conv transpose, a column permutation inside quantised rows).
    blob: bytes | None = None
    # Objects assembled from more than one source range (the GDN control pair, which the model
    # addresses as one parent). Each entry is (source offset, byte count), written in order.
    segments: list | None = None


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def ggml_format_name(tensor_type: int) -> str:
    return "ggml_" + gguf.GGMLQuantizationType(tensor_type).name.lower()


# GGML types whose payload is byte-identical to a native ninfer format: the raw words in C order.
# Mapping them lets the existing loader read those tensors instead of needing a GGML decoder.
NATIVE_EQUIVALENT = {
    "BF16": ("bf16", "contiguous_le_v1"),
    "F32": ("fp32", "contiguous_le_v1"),
    "I32": ("int32", "contiguous_le_v1"),
}


def describe_format(tensor_type: int) -> tuple:
    name = gguf.GGMLQuantizationType(tensor_type).name
    if name in NATIVE_EQUIVALENT:
        return NATIVE_EQUIVALENT[name]
    return ggml_format_name(tensor_type), "ggml_block_v1"


# Gammas llama.cpp folds to `1 + w` on disk. The engine's unit-offset norms add that one back
# (`gain = 1 + weight`), so an artifact that copied these vectors verbatim would run every one of
# them at `2 + w` - roughly twice the model's gain on the residual streams. `gguf_views.Minus1` and
# `tools/convert/gguf_qwen4exp.py::_norm` are the same rule for the native converter, and the
# same-model artifact `qwen3_8_flash_next_v5_e2` stores exactly `bf16(gguf - 1)` for each of them
# (verified bit-exact at every spelling site). `ssm_norm` is deliberately absent: upstream's fold
# skips `linear_attn.norm.weight`, and that artifact matches the GGUF bit for bit.
FOLDED_NORMS = (
    "hc_attn_norm.weight",
    "hc_ffn_norm.weight",
    "output_hc_norm.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
    "indexer.q_norm.weight",
    "indexer.k_norm.weight",
    "ple_norm_key.weight",
    "ple_norm_query.weight",
    "ple_norm_conv.weight",
)


def bf16_round(values) -> bytes:
    """float32 -> bf16 bytes, round-to-nearest-even on the tie bit (the top half of the word)."""
    u32 = np.asarray(values, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16).tobytes()


def decode_float(raw: bytes, kind: str):
    """Decode a GGML float payload to float32 so a value transform can run on it."""
    if kind == "F32":
        return np.frombuffer(raw, dtype="<f4")
    if kind == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if kind == "BF16":
        return (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    raise ValueError(f"a folded norm is a float vector, not {kind}")


def dequant_matrix(obj: Obj):
    """Decode a GGML block-quantised matrix to float32 rows.

    Only the types a full-width consumer needs are implemented: the final HC projections are read by
    the a16 mixer, which has no ggml path, so the reference artifact stores them as bf16 even when
    the GGUF carries them quantised. Decoding and re-rounding keeps the values the quantiser chose.
    """
    import gguf  # noqa: F401  (the block layout constants are documented here, not imported)

    blocks = {"Q8_0": (34, 32), "Q5_K": (176, 256), "Q4_K": (144, 256), "Q6_K": (210, 256),
              "IQ4_XS": (136, 256), "IQ3_S": (110, 256)}
    kind = obj.src_type
    if kind not in blocks:
        raise ValueError(f"{obj.id}: no dequantiser for {kind}")
    block_bytes, group = blocks[kind]
    rows, cols = obj.shape[0], obj.shape[1]
    if cols % group:
        raise ValueError(f"{obj.id}: width {cols} is not a multiple of {group}")
    need = (rows * cols // group) * block_bytes
    with open(obj.src.path, "rb", buffering=0) as f:
        f.seek(obj.src_offset)
        raw = f.read(need)
    if len(raw) != need:
        raise IOError(f"short read for {obj.id}")

    if kind == "Q8_0":
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, block_bytes)
        scale = b[:, :2].view(np.float16).astype(np.float32)      # one fp16 scale per block
        q = b[:, 2:].view(np.int8).astype(np.float32)
        values = q * scale
        return values.reshape(rows, cols)

    import gguf.quants as Q
    qtype = getattr(Q.GGMLQuantizationType, kind)
    blocks_arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, block_bytes)
    return Q.dequantize(blocks_arr, qtype).astype(np.float32).reshape(rows, cols)


def plain(value):
    """numpy scalar/array -> JSON-safe Python value."""
    if isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", "replace")
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def read_metadata(source: Source) -> dict:
    out = {}
    for key, fld in source.reader.fields.items():
        try:
            out[key] = plain(fld.contents())
        except Exception:
            continue
    return out


def collect(source: Source, component: str) -> list:
    objs = []
    for t in source.reader.tensors:
        shape_c = [int(x) for x in reversed(list(t.shape))]  # GGML ne is column-major
        fmt, layout = describe_format(t.tensor_type)
        n_bytes = int(t.n_bytes)
        # Only norm vectors and conv1d kernels are cast: both are bf16 operands in the model
        # (rmsnorm / causal_conv1d accept BF16 only). Other rank-1 F32 vectors (gdn a_log, dt_bias)
        # are fp32 by contract and stay as they are.
        cast = fmt == "fp32" and ((len(shape_c) == 1 and "norm" in t.name)
                                  or t.name.endswith("conv1d.weight"))
        if cast:
            elements = 1
            for d in shape_c:
                elements *= d
            fmt, layout, n_bytes = "bf16", "contiguous_le_v1", elements * 2
        f16_cast = fmt == "ggml_f16"
        if f16_cast:
            fmt, layout = "bf16", "contiguous_le_v1"
        # A folded gamma is stored `1 + w` in the GGUF and `w` in the artifact, at whichever float
        # width the quantiser chose for it; the writer decodes that width, subtracts and re-rounds.
        # The draft shares the text blocks' `attn_q_norm`/`attn_k_norm` spelling but its own norms are
        # plain (`tools/convert/gguf_dflash.py`: `w * x / sqrt(mean + eps)`, no unit offset), so the
        # component decides, not the tensor name.
        folded = component == "text" and t.name.endswith(FOLDED_NORMS)
        # The source width of one element, before any cast: the transforms that read the payload back
        # (folded norms, the conv transpose, A_log) need to know how many bytes one element occupies
        # in the file, which the target format no longer says.
        source_elements = 1
        for d in shape_c:
            source_elements *= d
        src_elem = int(t.n_bytes) // max(1, source_elements)
        if folded:
            if len(shape_c) != 1:
                raise ValueError(f"{t.name}: a folded norm is a rank-1 vector, not {shape_c}")
            if fmt not in ("fp32", "bf16", "ggml_f16"):
                raise ValueError(f"{t.name}: folded norm has an unexpected encoding {fmt}")
            if src_elem * source_elements != int(t.n_bytes):
                raise ValueError(f"{t.name}: folded norm is not a whole number of elements")
            fmt, layout, n_bytes = "bf16", "contiguous_le_v1", source_elements * 2
            cast = False
        transpose = False
        if (t.name.endswith("conv1d.weight") and len(shape_c) == 2
                and shape_c[0] > shape_c[1] and 1 < shape_c[1] <= 8):
            # GGUF conv1d is [channels, kernel]; the model wants [kernel, channels].
            shape_c = [shape_c[1], shape_c[0]]
            transpose = True
        if t.name.endswith("ffn_gate_inp_shexp.weight") and len(shape_c) == 1:
            # The gate vector is a one-row matrix in the model's parameter shape.
            shape_c = [1, shape_c[0]]
        if len(shape_c) == 3 and "_exps" in t.name:
            # An expert bank is one [experts x rows, columns] matrix in the model's shape; GGML
            # stores it as [experts, rows, columns] contiguously, so this is a view, not a copy.
            shape_c = [shape_c[0] * shape_c[1], shape_c[2]]
        objs.append(Obj(id=f"{component}.{t.name}", kind="tensor", shape=shape_c,
                        fmt=fmt, layout=layout, f32_to_bf16=cast, transpose=transpose,
                        f16_to_bf16=f16_cast, minus_one=folded, src_elem=src_elem,
                        src_type=gguf.GGMLQuantizationType(t.tensor_type).name,
                        src=source, src_offset=int(t.data_offset), bytes=n_bytes))
    return objs


def text_config(metadata: dict) -> dict:
    """Map a GGUF's metadata onto the binder's config.

    The arch prefix is not fixed: the Qwen3.8-Flash-Next GGUFs spell their keys `qwen3_5.*`, while the
    released Qwen4-35B-A3B GGUFs (llama.cpp `qwen4exp`) spell the same fields `qwen4exp.*`. Both are
    the same model contract, so every lookup tries the known prefixes in turn and the extras are
    carried under one normalised prefix so nothing downstream has to care which file it came from.
    """
    PREFIXES = ("qwen3_5.", "qwen4exp.")

    def pick(suffix: str):
        for prefix in PREFIXES:
            key = prefix + suffix
            if key in metadata:
                return metadata[key]
        return None

    def num(*suffixes, default=0):
        for suffix in suffixes:
            value = pick(suffix)
            if value is not None:
                try:
                    return int(value)
                except Exception:
                    pass
        return default

    def real(suffix: str, default: float) -> float:
        value = pick(suffix)
        if value is None:
            return default
        try:
            return float(value)
        except Exception:
            return default

    cfg = {
        # The binder keys off this pair (src/models/qwen3_5/config.*); the GGUF artifact is a
        # Qwen3.8-Flash-Next target, which this repo names Qwen4Exp.
        "architectures": ["Qwen4ExpForCausalLM"],
        # The stored config-section name is the artifact schema, and the schema is immutable data
        # (src/models/registry.cpp: the engine accepts exactly `qwen4_exp_text` for this
        # architecture). The C++ family was renamed to Qwen3_8Flash (P2.7/P2.9), but that rename
        # must not leak into freshly written artifacts: v6..v15 all store `qwen4_exp_text`, and a
        # conversion carrying the new family name is refused at load ("unsupported
        # architecture/config pair", P103).
        "model_type": "qwen4_exp_text",
        "hidden_size": num("hidden_size", "embedding_length"),
        "num_hidden_layers": num("block_count"),
        "num_attention_heads": num("attention.head_count"),
        "num_key_value_heads": num("attention.head_count_kv"),
        "head_dim": num("attention.key_length"),
        "hidden_act": "silu",
        "vocab_size": num("vocab_size"),
        "max_position_embeddings": num("context_length"),
        "rms_norm_eps": real("attention.layer_norm_rms_epsilon", 1e-6),
        # rope_theta rides inside rope_parameters below: the binder's neutral schema has no bare
        # rope_theta member.
        # The GGUF always stores an `output.weight` next to `token_embd` (Q6_K vs IQ4_NL here), so
        # the two are not tied; the binder refuses a config that leaves the flag out.
        "tie_word_embeddings": pick("tie_word_embeddings") if pick("tie_word_embeddings") is not None else False,
    }
    # llama.cpp writes the fused MTP draft head as ONE extra GGUF block: `block_count` counts it and
    # the main GGUF carries the draft tensors under `blk.<block_count-1>` (`nextn.*` plus a copy of
    # the layer's own tensors). Reference conversion subtracts it (`tools/convert/gguf_qwen3_5.py:
    # 129-131`, comment `:282-283`), so a text model has `block_count - nextn_predict_layers`
    # layers; the draft is converted as its own component (`--mtp`), never as a text layer. Without
    # this subtraction the 35B artifact ran the draft block as a 41st text layer (P103).
    nextn = num("nextn_predict_layers")
    if nextn:
        if nextn >= cfg["num_hidden_layers"]:
            raise SystemExit(f"nextn_predict_layers {nextn} leaves no text layers in "
                             f"{cfg['num_hidden_layers']} blocks")
        print(f"text depth: {cfg['num_hidden_layers']} blocks - {nextn} MTP draft block(s) = "
              f"{cfg['num_hidden_layers'] - nextn} layers")
        cfg["num_hidden_layers"] -= nextn
    # `layer_types` is what expand_text() keys the per-layer tensor set off. The GGUFs carry it as a
    # boolean mask (`attention.recurrent_layers`: true = the SSM/linear layer), not as strings.
    # read_metadata() stores every field through plain(), which stringifies arrays: the mask arrives
    # as the text "[True, True, ...]". Parse it back instead of measuring the string's length (that
    # mistake produced 257 "layers" for a 41-layer model).
    def as_list(value):
        if isinstance(value, str):
            try:
                value = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                return None
        if value is None or not hasattr(value, "__len__"):
            return None
        return list(value)

    recurrent = as_list(pick("attention.recurrent_layers"))
    if recurrent:
        # The mask is a GGUF block fact like `block_count`: when the MTP head is fused into the text
        # file it covers the trailing draft block too, so trim it to the text depth before the
        # length check (the draft block's role is `indexed_attention`, which would otherwise land
        # in `layer_types` as a 41st text layer).
        recurrent = recurrent[: cfg["num_hidden_layers"]]
        if len(recurrent) == cfg["num_hidden_layers"]:
            # The family calls its sparse-attention layers `indexed_attention` (the artifact's own
            # spelling); `full_attention` selects a dense layer this architecture does not have.
            cfg["layer_types"] = ["linear_attention" if bool(x) else "indexed_attention" for x in recurrent]
    if len(cfg.get("layer_types") or []) != cfg["num_hidden_layers"]:
        raise SystemExit(f"layer_types: {len(cfg.get('layer_types') or [])} entries for "
                         f"{cfg['num_hidden_layers']} text layers: the GGUF carries no usable "
                         "`attention.recurrent_layers` mask")
    # The vocabulary is not in the metadata at all (the released Qwen4 GGUFs carry only the token
    # array, 2.8M characters of it once stringified), so main() takes it from token_embd instead.

    # The binder's text config is FLAT and family-owned (`src/models/text_core.cpp` plus
    # `src/models/qwen3_8_flash/text_config.cpp`): a single unknown member fails the census, so the
    # GGUF's `qwen4exp.*` fields must be mapped onto the exact names the parser reads. Each block of
    # extras is all-or-nothing in the parser: naming one field of a group requires the whole group.
    def put(name, key, default=None):
        value = pick(key)
        if value is None:
            value = default
        if value is None:
            return
        # gguf metadata comes back as numpy scalars, which json cannot serialise.
        if isinstance(value, (bool, str)):
            cfg[name] = value
            return
        try:
            cfg[name] = int(value)
        except (TypeError, ValueError):
            try:
                cfg[name] = float(value)
            except (TypeError, ValueError):
                cfg[name] = value

    sections = as_list(pick("rope.dimension_sections"))
    rope_count = num("rope.dimension_count")
    head_dim = cfg.get("head_dim") or 128
    cfg["rope_parameters"] = {
        "mrope_interleaved": True,
        "mrope_section": [int(x) for x in sections[:3]] if sections else [head_dim // 6] * 3,
        "partial_rotary_factor": (rope_count / head_dim) if rope_count else 1.0,
        "rope_theta": real("rope.freq_base", 10000000.0),
    }

    # Hyper-connections (the four-stream residual): required by this family, count must be four.
    put("hc_count", "hyper_connection.count")
    put("hc_lowrank", "hyper_connection.low_rank")

    # Sparse-attention indexer: five fields, all required together.
    put("indexer_n_heads", "attention.indexer.head_count")
    put("indexer_kv_heads", "indexer.head_count_kv", 1)
    put("indexer_head_dim", "attention.indexer.key_length")
    put("indexer_compress_ratio", "full_attention_interval")
    put("indexer_budget", "attention.indexer.top_k")

    # Linear (SSM) attention geometry.
    put("linear_conv_kernel_dim", "ssm.conv_kernel")
    put("linear_num_key_heads", "ssm.group_count")
    put("linear_key_head_dim", "ssm.state_size")
    put("linear_value_head_dim", "ssm.state_size")
    inner = num("ssm.inner_size")
    if inner is not None and cfg.get("linear_value_head_dim"):
        cfg["linear_num_value_heads"] = int(inner) // int(cfg["linear_value_head_dim"])

    # Mixture of experts.
    put("num_experts", "expert_count")
    put("num_experts_per_tok", "expert_used_count")
    put("moe_intermediate_size", "expert_feed_forward_length")
    put("shared_expert_intermediate_size", "expert_shared_feed_forward_length")

    cfg.setdefault("attention_bias", False)
    cfg.setdefault("mamba_ssm_dtype", "float32")
    cfg.setdefault("norm_topk_prob", True)
    cfg["output_gate_type"] = "sigmoid"

    # Per-layer embedding (the n-gram table). One token reads 16 rows (`kPleHeads`) of
    # `embedding_length_per_layer_input` elements that together make the hidden size, so the row width
    # is a model property (160 for the Qwen3.8, 128 for the 35B) and must never be assumed. The row
    # COUNT is a tensor fact, so main() fills `ple_shard_shape` after collect(); the parser wants the
    # whole PLE group named here, together.
    width = num("embedding_length_per_layer_input")
    if width is None:
        width = int(cfg["hidden_size"]) // 16
    heads = num("ple.heads_per_ngram", default=8)
    cfg["ple_embed_dim"] = int(width) * 16
    cfg["ngram_size"] = num("ple.ngram_size", default=3)
    cfg["heads_per_ngram"] = int(heads)
    cfg["split_ngram_parts"] = int(heads) * 2
    cfg["ple_conv_kernel_size"] = num("ple.conv_kernel", default=4)
    cfg["ple_conv_dilation"] = num("ple.conv_dilation", default=3)
    layers = as_list(pick("ple.layers"))
    cfg["ple_layer_ids"] = [int(x) for x in layers] if layers else [1]
    # The PLE n-gram hash marks "no history" with the model's own EOS id, and the GGUF names it
    # explicitly (`qwen4exp.ple.eos_token_id`: 248044 for the 35B - the pad token, NOT the tokenizer
    # EOS 248046). The binder's PLE loader reads the neutral text-config member `eos_token_id`
    # (`src/models/qwen3_8_flash/load.cpp`), which reference artifacts carry; without this mapping the
    # converted 35B artifact has no PLE table and startup stops at `text.ple_eos == -1`
    # (`src/models/common/ple_stage.cpp`).
    put("eos_token_id", "ple.eos_token_id")
    return cfg



QWEN_SPLIT_REGEX = (
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}|"
    " ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
)


def _metadata_list(metadata: dict, key: str):
    """A GGUF array as a Python list. read_metadata() stringifies every value through plain()."""
    value = metadata.get(key)
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return None
    if isinstance(value, (list, tuple)):
        return list(value)
    return None


def build_resources(metadata: dict, text_cfg: dict) -> dict:
    """Synthesise the five text resources a v3 artifact stores, from the GGUF alone.

    An artifact cannot be loaded without `tokenizer.json`, `tokenizer_config.json`,
    `chat_template.jinja`, `generation_config.json` and `ple_hash_controls`. They are small,
    model-versioned blobs a GGUF does carry the ingredients for (tokens, token types, merges, the
    chat template, and the PLE head layout), so there is no reason to require an artifact of the
    same model as `--resources-from` does.
    """
    tokens = _metadata_list(metadata, "tokenizer.ggml.tokens")
    if not tokens:
        return {}
    types = _metadata_list(metadata, "tokenizer.ggml.token_type") or []
    merges = _metadata_list(metadata, "tokenizer.ggml.merges") or []
    template = metadata.get("tokenizer.chat_template") or ""
    eos = int(metadata.get("tokenizer.ggml.eos_token_id") or (len(tokens) - 1))

    # The GGUF marks its special tokens with a type: 2 = CONTROL, 3 = USER_DEFINED. Everything from
    # the first special onward is an added token (that tail is contiguous in the Qwen4 vocabulary).
    special_first = None
    for i, t in enumerate(types[: len(tokens)]):
        if int(t) in (2, 3):
            special_first = i
            break
    if special_first is None:
        special_first = len(tokens)

    vocab = {str(tokens[i]): i for i in range(special_first)}
    # Ledger: the reference artifact marks the six inline tags as *not* special, so they survive
    # `skip_special_tokens` and the text a reader sees still contains them. The engine's frontend
    # requires exactly that for the reasoning tags (src/models/qwen3_5/frontend/frontend.cpp:586-605
    # decodes the canonical thinking control with skip_special_tokens and demands "</think>").
    inline_tags = {"<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
                   "<think>", "</think>"}
    added = [{"id": i, "content": str(tokens[i]), "single_word": False, "lstrip": False,
              "rstrip": False, "normalized": False,
              "special": str(tokens[i]) not in inline_tags}
             for i in range(special_first, len(tokens))
             if i < len(types) and int(types[i]) in (2, 3)]

    def bytelevel():
        return {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False,
                "use_regex": False}

    tokenizer = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": QWEN_SPLIT_REGEX}, "behavior": "Isolated",
             "invert": False},
            bytelevel()]},
        "post_processor": bytelevel(),
        "decoder": bytelevel(),
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "",
                  "end_of_word_suffix": "", "fuse_unk": False, "byte_fallback": False,
                  "ignore_merges": False, "vocab": vocab, "merges": [str(m) for m in merges]},
    }

    special_decoder = {str(a["id"]): {k: a[k] for k in
                                      ("content", "lstrip", "normalized", "rstrip", "single_word",
                                       "special")}
                       for a in added}
    # The pad token is the vocabulary's own `<|endoftext|>`, not the end-of-turn token: the engine
    # pads with it and refuses a config that repurposes something else.
    pad_id = next((i for i in range(special_first, len(tokens)) if str(tokens[i]) == "<|endoftext|>"),
                  eos)
    tokenizer_config = {
        "add_prefix_space": False,
        "added_tokens_decoder": special_decoder,
        "additional_special_tokens": [a["content"] for a in added if a["id"] != eos],
        "bos_token": None,
        "clean_up_tokenization_spaces": False,
        "eos_token": str(tokens[eos]) if eos < len(tokens) else None,
        "errors": "replace",
        "model_max_length": int(text_cfg.get("max_position_embeddings") or 0),
        "pad_token": str(tokens[pad_id]),
        "split_special_tokens": False,
        "tokenizer_class": "Qwen2Tokenizer",
        "unk_token": None,
        "add_bos_token": False,
        "pretokenize_regex": QWEN_SPLIT_REGEX,
    }
    generation = {
        "bos_token_id": pad_id,
        "do_sample": True,
        "eos_token_id": [eos],
        "pad_token_id": pad_id,
        "temperature": 1.0,
        "top_k": 20,
        "top_p": 0.95,
    }

    out = {
        "tokenizer.json": json.dumps(tokenizer, ensure_ascii=False).encode(),
        "tokenizer_config.json": json.dumps(tokenizer_config, ensure_ascii=False, indent=4).encode(),
        "chat_template.jinja": template.encode(),
        "generation_config.json": json.dumps(generation, ensure_ascii=False).encode(),
    }

    # PLE hash controls: 3 x int64 multipliers, 16 x int64 per-head vocabulary sizes, 16 x int64
    # row offsets. The GGUF carries all three arrays; the reader refuses a table without them.
    mult = _metadata_list(metadata, "qwen4exp.ple.layer_multipliers") or \
        _metadata_list(metadata, "qwen3_5.ple.layer_multipliers")
    sizes = _metadata_list(metadata, "qwen4exp.ple.head_vocab_sizes") or \
        _metadata_list(metadata, "qwen3_5.ple.head_vocab_sizes")
    offsets = _metadata_list(metadata, "qwen4exp.ple.head_offsets") or \
        _metadata_list(metadata, "qwen3_5.ple.head_offsets")
    if mult and sizes and offsets and len(mult) == 3 and len(sizes) == 16 and len(offsets) == 16:
        out["ple_hash_controls"] = struct.pack("<35q", *[int(x) for x in mult],
                                               *[int(x) for x in sizes], *[int(x) for x in offsets])
    return out


# The engine names every encoding it can bind (src/artifact/formats.cpp kFormats). A GGUF type
# outside that list cannot be carried verbatim: Q8_0 is the one the released Qwen4-35B uses heavily
# (413 objects), and the engine's own 8-bit encoding is q8_g32_fp16 in row_split_k128_v1, which is
# the same integers and the same fp16 scales in a plane layout - a transcoder, not a requantiser.
ENGINE_FORMATS = {
    "bf16", "fp32", "int32", "q4_g64_fp16", "q5_g64_fp16", "q6_g64_fp16", "q8_g32_fp16", "nvfp4",
    "fp8_e4m3fn_row_bf16", "nf4_g16_e4m3fn", "fp8_e4m3fn_block128x128_bf16",
    "fp8_e4m3fn_block64x64_bf16", "ggml_f16", "ggml_q4_k", "ggml_q5_k", "ggml_q6_k",
    "ggml_iq4_nl", "ggml_iq4_xs", "ggml_iq3_s", "ggml_iq3_xxs", "ggml_iq2_xxs", "ggml_iq2_xs",
    "ggml_iq2_s", "ggml_q2_0",
}


def transcode_q8_0(obj: Obj) -> Obj:
    """Q8_0 -> q8_g32_fp16 / row_split_k128_v1, keeping every code and every scale byte-identical.

    Q8_0 is 32 values per block: an fp16 scale then 32 signed bytes. The engine's q8_g32 form is the
    same grouping with the codes and the scales in separate, 256-byte aligned planes, so the numbers
    the quantiser chose survive untouched.
    """
    rows, cols = obj.shape[0], obj.shape[1]
    if cols % 32:
        raise ValueError(f"{obj.id}: width {cols} is not a multiple of 32")
    groups = cols // 32
    need = rows * groups * 34
    if obj.row_map is not None:
        # A row permutation an earlier pass asked for (the fused `attn_qkv_gate` parent): the
        # transcoder authors a fresh payload, so it has to apply the map itself; write_shard()'s
        # row_map branch never sees this object once the blob is set.
        raw = permuted_rows(obj)
        if len(raw) != need:
            raise ValueError(f"{obj.id}: permuted payload is {len(raw)} bytes, expected {need}")
    else:
        with open(obj.src.path, "rb", buffering=0) as f:
            f.seek(obj.src_offset)
            raw = f.read(need)
    if len(raw) != need:
        raise IOError(f"short read for {obj.id}")
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(rows * groups, 34)
    codes = blocks[:, 2:].reshape(rows, cols)                      # int8 as raw bytes
    scales = blocks[:, :2].reshape(rows, groups * 2)               # fp16 as raw bytes

    base = codes.tobytes()
    scale = scales.tobytes()
    plane = 256
    base_padded = base + b"\x00" * ((plane - len(base) % plane) % plane)
    payload = base_padded + scale
    return Obj(id=obj.id, kind="tensor", shape=[rows, cols], fmt="q8_g32_fp16",
               layout="row_split_k128_v1", src=None, src_offset=0, bytes=len(payload),
               blob=payload)


def to_bf16_matrix(obj: Obj) -> Obj:
    """F32 -> BF16 for a matrix the engine reads as a resident BF16 operand (the MoE router).

    A precision cast of a non-quantised payload, not a requantisation: the router multiplies the
    hidden state by these rows, and every existing artifact stores them bf16.
    """
    rows = obj.shape[0]
    elems = 1
    for dim in obj.shape:
        elems *= dim
    need = elems * 4
    with open(obj.src.path, "rb", buffering=0) as f:
        f.seek(obj.src_offset)
        raw = f.read(need)
    if len(raw) != need:
        raise IOError(f"short read for {obj.id}")
    u32 = np.frombuffer(raw, dtype=np.uint32).astype(np.uint64)
    bf = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16).tobytes()
    return Obj(id=obj.id, kind="tensor", shape=list(obj.shape), fmt="bf16",
               layout="contiguous_le_v1", src=None, src_offset=0, bytes=len(bf), blob=bf)


ROUTER_SUFFIXES = ("ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight")


def encode_q8_g32(matrix: "np.ndarray") -> tuple:
    """Quantise a float matrix to q8_g32 row-split (32-wide groups, one fp16 scale each).

    Only the last layer's attention takes this path: its projections are Q5_K in the GGUF, and the
    fused attention parent must have one encoding. Q5_K -> Q8 is a widening cast, not a loss.
    """
    rows, cols = matrix.shape
    if cols % 32:
        raise ValueError(f"q8 encode: width {cols} is not a multiple of 32")
    groups = cols // 32
    view = matrix.astype(np.float32).reshape(rows, groups, 32)
    amax = np.abs(view).max(axis=2)
    scale = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float16)
    codes = np.rint(view / scale.astype(np.float32)[:, :, None])
    codes = np.clip(codes, -127, 127).astype(np.int8)
    return codes.reshape(rows, cols).tobytes(), scale.tobytes()


def split_q8_planes(blob: bytes, rows: int, cols: int):
    """A q8_g32 row-split payload as (codes plane, scales plane)."""
    codes = rows * cols
    pad = (256 - codes % 256) % 256
    return blob[:codes], blob[codes + pad:]


def join_q8_planes(codes: bytes, scales: bytes) -> bytes:
    pad = (256 - len(codes) % 256) % 256
    return codes + b"\x00" * pad + scales


ATTN_FUSION = ("attn_q.weight", "attn_k.weight", "attn_v.weight")

# `ops::input_projection(..., attention=true)` builds one parent only for the geometries its fused
# forms were compiled for (`src/ops/weight_input.cpp:120-129`): dense {6144,5120}+{1024,5120} and
# MoE {4096,2048}+{512,2048}, keyed on the *query half* (half of attn_q's rows), kv rows and width.
# Every other geometry takes the separate-parent path (`weight_input.cpp:130-143`), which is the
# path Qwen3.8-Flash-Next is built for: its q/k/v are {6144,512}x2560 parts and the engine runs each
# projection on its own. Fusing a geometry the fused form does not register would bind 512x2560 q8
# parts that no q8 kernel implements ("q8 linear: unsupported shape n=512 k=2560 t=1").
FUSED_ATTENTION_GEOMETRIES = {(6144, 1024, 5120), (4096, 512, 2048)}


def fuse_attention_projection(objs: list, bindings: dict, heads: int, head_dim: int) -> tuple:
    """Fold q / k / gate / v into the one contiguous Q8 parent the fused attention form reads.

    llama.cpp keeps Qwen4's output gate inside `attn_q.weight` as a (2*Q, H) parent whose rows are
    **head-interleaved**: per head j, [j*2*d, j*2*d+d) is q and [j*2*d+d, j*2*d+2*d) is the gate.
    The engine's fused parent is [query head-major | key | gate head-major | value], so the q block is
    de-interleaved by head here (the previous global-half split silently swapped q and gate rows).
    Layers whose geometry the engine's fused form registers are folded. The rest keep one parent
    object, but get a row map that lays its rows out as [all query heads | all gate heads]: the
    artifact bindings still cut that parent into global halves, which is only correct after this
    de-interleave. Every byte of a fused payload is the one the quantiser produced: Q8_0 became
    q8_g32_fp16 without touching a code or a scale, and this only moves whole rows; wider sources are
    widened by `encode_q8_g32` only where a fused parent demands one encoding.
    """
    block = 2 * head_dim

    def deinterleave(codes_bytes, scales_bytes, rows: int, cols: int):
        groups = cols // 32
        codes = np.frombuffer(codes_bytes, dtype=np.int8).reshape(rows, cols)
        scales = np.frombuffer(scales_bytes, dtype=np.uint8).reshape(rows, groups * 2)
        q_rows = np.concatenate([codes[h * block:h * block + head_dim] for h in range(heads)])
        gate_rows = np.concatenate([codes[h * block + head_dim:(h + 1) * block]
                                    for h in range(heads)])
        q_scales = np.concatenate([scales[h * block:h * block + head_dim] for h in range(heads)])
        gate_scales = np.concatenate([scales[h * block + head_dim:(h + 1) * block]
                                      for h in range(heads)])
        return (q_rows.tobytes(), gate_rows.tobytes(),
                q_scales.tobytes(), gate_scales.tobytes())

    by_id = {o.id: o for o in objs}
    patched = dict(bindings)
    drop = set()
    added = []
    separate = 0
    for layer in range(512):
        prefix = f"text.blk.{layer}."
        ids = [prefix + name for name in ATTN_FUSION]
        if not all(pid in by_id for pid in ids):
            continue
        q, k, v = (by_id[pid] for pid in ids)
        q_rows, k_rows, v_rows = q.shape[0], k.shape[0], v.shape[0]
        cols = q.shape[1]
        half = q_rows // 2
        if half != heads * head_dim or q_rows != 2 * half:
            raise ValueError(f"{prefix}: attn_q rows {q_rows} are not {heads} heads x 2 x {head_dim}")
        if (half, k_rows, cols) not in FUSED_ATTENTION_GEOMETRIES:
            # `expand_text` binds query/output_gate as the first/second half of this parent. Move
            # whole rows so those two halves become head-major query and head-major gate; the raw
            # block rows stay untouched (the writer applies `row_map` before assembling shards).
            if q.blob is not None or q.row_map is not None:
                raise ValueError(f"{prefix}: separate attn_q already has authored payload/row map")
            q.row_map = (
                [h * block + r for h in range(heads) for r in range(head_dim)] +
                [h * block + head_dim + r for h in range(heads) for r in range(head_dim)]
            )
            separate += 1
            continue
        if any(o.fmt != "q8_g32_fp16" for o in (q, k, v)):
            # One encoding per parent. The GGUF's last layer keeps its attention in Q5_K, so those
            # four matrices are widened to q8 here and only there.
            planes = []
            for o in (q, k, v):
                rows, c = o.shape[0], o.shape[1]
                if o.fmt == "q8_g32_fp16":
                    planes.append(split_q8_planes(o.blob, rows, c))
                else:
                    f32 = dequant_matrix(o).astype(np.float32)
                    planes.append(encode_q8_g32(f32.reshape(rows, c)))
            (qc, qs), (kc, ks), (vc, vs) = planes
        else:
            qc, qs = split_q8_planes(q.blob, q_rows, cols)
            kc, ks = split_q8_planes(k.blob, k_rows, cols)
            vc, vs = split_q8_planes(v.blob, v_rows, cols)
        q_codes, g_codes, q_scales, g_scales = deinterleave(qc, qs, q_rows, cols)
        codes = q_codes + kc + g_codes + vc
        scales = q_scales + ks + g_scales + vs
        payload = join_q8_planes(codes, scales)
        rows_total = q_rows + k_rows + v_rows
        fused = Obj(id=f"{prefix}attn_qkv.weight", kind="tensor", shape=[rows_total, cols],
                    fmt="q8_g32_fp16", layout="row_split_k128_v1", src=None, src_offset=0,
                    bytes=len(payload), blob=payload)
        added.append(fused)
        row = cols
        at = 0
        for span_rows, name in ((half, "query"), (k_rows, "key"), (half, "output_gate"),
                                (v_rows, "value")):
            span = span_rows * row
            patched[f"text/layers/{layer}/attention/{name}"] = {
                "parts": [{"object": fused.id, "range": [at, at + span]}]}
            at += span
        drop.update(ids)
    kept = [o for o in objs if o.id not in drop] + added
    return kept, patched, len(added), separate


def reencode_routers(objs: list) -> list:
    """The router logits are read from a resident BF16 matrix; the GGUF stores them F32."""
    out = []
    for obj in objs:
        if (obj.kind == "tensor" and obj.fmt == "fp32" and obj.src is not None
                and obj.id.endswith(ROUTER_SUFFIXES)):
            out.append(to_bf16_matrix(obj))
        else:
            out.append(obj)
    return out


def reencode_unsupported(objs: list) -> tuple:
    """Replace every object whose encoding the engine cannot name; report what moved."""
    out, moved = [], {}
    for obj in objs:
        if obj.kind != "tensor" or obj.fmt in ENGINE_FORMATS or obj.blob is not None:
            out.append(obj)
            continue
        if obj.id.startswith("text.output_hc_"):
            # Kept in its GGML form: expand_text() widens these to bf16 for the a16 mixer.
            out.append(obj)
            continue
        if obj.fmt == "ggml_q8_0":
            out.append(transcode_q8_0(obj))
            moved["ggml_q8_0 -> q8_g32_fp16"] = moved.get("ggml_q8_0 -> q8_g32_fp16", 0) + 1
            continue
        raise ValueError(f"{obj.id}: no transcode from {obj.fmt} (the engine cannot bind it)")
    return out, moved


def complete_uses(uses: list, bindings: dict) -> list:
    """Fill in the permissions a differently-shaped model needs.

    The reference table is authored for a 48-layer model whose layer roles land on different indices
    than a 41-layer one, so a parameter can be carried with no permission of its own even though its
    role is the same. The shape of the permission (which activation feeds which parameter, at what
    policy) is a property of the role, so it is reused by suffix and re-instantiated at the layer
    that needs it.
    """
    have = {u["parameter"] for u in uses}
    template = {}
    for u in uses:
        parts = u["parameter"].split("/")
        if len(parts) < 4 or parts[0] != "text" or parts[1] != "layers":
            continue
        template.setdefault("/".join(parts[3:]), (u["input"].split("/", 3)[-1],
                                                   u.get("activation_policy", "A16Only")))
    out = list(uses)
    for name in bindings:
        if name in have:
            continue
        parts = name.split("/")
        if len(parts) < 4 or parts[0] != "text" or parts[1] != "layers":
            continue
        suffix = "/".join(parts[3:])
        if suffix not in template:
            continue
        input_suffix, policy = template[suffix]
        out.append({"parameter": name,
                    "input": f"text/layers/{parts[2]}/{input_suffix}",
                    "activation_policy": policy})
    return out


def plan(objs: list, shard_bytes: int):
    """Assign global offsets and cut volumes on object boundaries.

    Each volume also records its payload base: object offsets are global (a v3 directory has one
    payload space), so a volume must write `offset - base` bytes of padding, not `offset` - using
    the global value repeats the whole prefix in every volume.
    """
    offset = 0
    shards = []
    current = []
    base = 0
    used = 0
    for obj in objs:
        obj.offset = align_up(offset, OBJECT_ALIGN)
        offset = obj.offset + obj.bytes
        if used and used + obj.bytes > shard_bytes:
            # The next volume starts where this one actually ends (last object's end, alignment gap
            # included), because the logical payload is one continuous space.
            base_next = current[-1].offset + current[-1].bytes
            shards.append((base, current))
            base = base_next
            current = []
            used = 0
        current.append(obj)
        used += obj.bytes
    if current:
        shards.append((base, current))
    return shards, offset


def describe(obj: Obj) -> dict:
    if obj.kind == "tensor":
        return {"id": obj.id, "kind": "tensor", "shape": obj.shape, "format": obj.fmt,
                "layout": obj.layout, "offset": obj.offset, "bytes": obj.bytes}
    return {"id": obj.id, "kind": "resource", "encoding": "raw_bytes_v1",
            "offset": obj.offset, "bytes": obj.bytes}


def copy_range(src: Source, offset: int, length: int, dst, hasher) -> None:
    with open(src.path, "rb", buffering=0) as f:
        f.seek(offset)
        left = length
        while left:
            chunk = f.read(min(COPY_CHUNK, left))
            if not chunk:
                raise IOError(f"short read in {src.path}")
            dst.write(chunk)
            hasher.update(chunk)
            left -= len(chunk)


def write_shard(path: str, shard: list, base: int, final_size: int, index: int,
                artifact_id: bytes, payload_start: int, blob: bytes) -> None:
    written = 0
    with open(path, "wb") as f:
        if index == 0:
            f.write(ENTRY_MAGIC)
            f.write(struct.pack("<Q", len(blob)))
            f.write(artifact_id)
            f.write(blob)
            f.write(b"\x00" * (payload_start - HEADER - len(blob)))
        else:
            f.write(PART_MAGIC)
            f.write(struct.pack("<Q", index))
            f.write(artifact_id)
            f.write(b"\x00" * (ENTRY_ALIGN - HEADER))
        for obj in shard:
            local = obj.offset - base
            if local > written:
                f.write(b"\x00" * (local - written))
                written = local
            h = hashlib.sha256()
            if obj.blob is not None:
                f.write(obj.blob)
                h.update(obj.blob)
                written += len(obj.blob)
            elif obj.row_map is not None:
                data = permuted_rows(obj)
                f.write(data)
                h.update(data)
                written += len(data)
            elif obj.minus_one:
                src_len = obj.shape[0] * obj.src_elem
                with open(obj.src.path, "rb", buffering=0) as sf:
                    sf.seek(obj.src_offset)
                    raw = sf.read(src_len)
                if len(raw) != src_len:
                    raise IOError(f"short read for {obj.id}")
                # `w = (1 + w) - 1` before the bf16 rounding: the unit-offset norm adds the one
                # back, so the stored vector is the offset the model's gain was folded from.
                data = bf16_round(decode_float(raw, obj.src_type) - 1.0)
                f.write(data)
                h.update(data)
                written += len(data)
            elif obj.f32_to_bf16:
                src_len = obj.shape[0] * 4
                with open(obj.src.path, "rb", buffering=0) as sf:
                    sf.seek(obj.src_offset)
                    raw = sf.read(src_len)
                if len(raw) != src_len:
                    raise IOError(f"short read for {obj.id}")
                # bf16 is the top half of the fp32 word (round-to-nearest-even on the tie bit).
                u32 = np.frombuffer(raw, dtype=np.uint32).astype(np.uint64)
                bf = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16).tobytes()
                f.write(bf)
                h.update(bf)
                written += len(bf)
            elif obj.segments:
                for src_off, src_len in obj.segments:
                    copy_range(obj.src, src_off, src_len, f, h)
                    written += src_len
            elif obj.transpose:
                rows, cols = obj.shape          # target [kernel, channels]
                src_elem = 4 if obj.f32_to_bf16 else (obj.bytes // (rows * cols))
                src_bytes = rows * cols * src_elem
                with open(obj.src.path, "rb", buffering=0) as sf:
                    sf.seek(obj.src_offset)
                    raw = sf.read(src_bytes)
                if len(raw) != src_bytes:
                    raise IOError(f"short read for {obj.id}")
                src = np.frombuffer(raw, dtype={2: np.uint16, 4: np.uint32}[src_elem])
                arr = src.reshape(cols, rows).T
                if obj.f32_to_bf16 or obj.f16_to_bf16:
                    f32 = (arr.view(np.float32) if src_elem == 4
                           else arr.view(np.float16).astype(np.float32))
                    u32 = f32.view(np.uint32).astype(np.uint64)
                    arr = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16)
                data = arr.tobytes()
                f.write(data)
                h.update(data)
                written += len(data)
            else:
                copy_range(obj.src, obj.src_offset, obj.bytes, f, h)
                written += obj.bytes
            obj.sha256 = h.hexdigest()
        # The volume's declared payload covers the trailing alignment gap, and the reader checks the
        # file length against it, so the tail must be written out.
        if written < final_size:
            f.write(b"\x00" * (final_size - written))


def permuted_rows(obj: Obj) -> bytes:
    """Read the object's source rows and return them in `row_map` order.

    Whole rows move, so a block-quantised matrix keeps its encoding: a row is one or more complete
    blocks, and the object's declared byte count divides by its row count. The map is resolved over
    `segments` when the parent was assembled from more than one source range (the a|b control pair),
    which is why the lookup is a (segment, row) pair rather than a flat source offset.
    """
    rows = obj.shape[0]
    if obj.bytes % rows:
        raise ValueError(f"{obj.id}: {obj.bytes} bytes over {rows} rows is not row aligned")
    row_bytes = obj.bytes // rows
    spans = obj.segments if obj.segments else [(obj.src_offset, obj.bytes)]
    starts = []
    total = 0
    for _offset, length in spans:
        starts.append(total)
        if length % row_bytes:
            raise ValueError(f"{obj.id}: segment of {length} bytes is not row aligned")
        total += length // row_bytes
    if total != rows:
        raise ValueError(f"{obj.id}: segments hold {total} rows, the shape says {rows}")
    out = bytearray(obj.bytes)
    if obj.bytes <= (64 << 20):
        # One read per segment: a per-row seek over a 14 MiB matrix is ~10k syscalls for no reason.
        planes = []
        for offset, length in spans:
            planes.append(read_source_at(obj, offset, length))
        for target, source_row in enumerate(obj.row_map):
            segment = 0
            while segment + 1 < len(spans) and source_row >= starts[segment + 1]:
                segment += 1
            begin = (source_row - starts[segment]) * row_bytes
            out[target * row_bytes:(target + 1) * row_bytes] = \
                planes[segment][begin:begin + row_bytes]
        return bytes(out)
    with open(obj.src.path, "rb", buffering=0) as f:
        for target, source_row in enumerate(obj.row_map):
            segment = 0
            while segment + 1 < len(spans) and source_row >= starts[segment + 1]:
                segment += 1
            offset = spans[segment][0] + (source_row - starts[segment]) * row_bytes
            f.seek(offset)
            chunk = f.read(row_bytes)
            if len(chunk) != row_bytes:
                raise IOError(f"short read for {obj.id} row {source_row}")
            out[target * row_bytes:(target + 1) * row_bytes] = chunk
    return bytes(out)


def read_source_at(obj: Obj, offset: int, length: int) -> bytes:
    with open(obj.src.path, "rb", buffering=0) as f:
        f.seek(offset)
        raw = f.read(length)
    if len(raw) != length:
        raise IOError(f"short read for {obj.id}")
    return raw


def load_component_config(path: str, component: str = "text") -> dict:
    """Reuse a known-good component config from another artifact of the same model.

    The text config carries ~30 fields (layer_types, hc_*, indexer_*, linear_*), and every one of
    them is a property of the model rather than of the encoding, so the packed file should take them
    from the artifact that already loads rather than re-derive them from GGUF metadata.
    """
    with open(path, "rb") as f:
        if f.read(8) != ENTRY_MAGIC:
            raise ValueError(f"{path} is not a v3 entry")
        (json_bytes,) = struct.unpack("<Q", f.read(8))
        f.read(16)
        directory = json.loads(f.read(json_bytes).decode())
    return directory["components"][component]["config"]


def load_resources(path: str) -> dict:
    """Resource objects (tokenizer, templates, PLE hash controls) from an artifact of the same model.

    They are small, model-versioned blobs that GGUF does not carry; copying them keeps the packed
    file loadable without a second converter for tokenizer formats.
    """
    with open(path, "rb") as f:
        if f.read(8) != ENTRY_MAGIC:
            raise ValueError(f"{path} is not a v3 entry")
        (json_bytes,) = struct.unpack("<Q", f.read(8))
        f.read(16)
        directory = json.loads(f.read(json_bytes).decode())
    payload_start = align_up(HEADER + json_bytes, ENTRY_ALIGN)
    # Volume base offsets: a v3 artifact's object offsets are global over one payload space, so the
    # first volume's payload_bytes shifts every later volume. (The original version summed the
    # payloads of `files[1:]` and therefore pointed every lookup one volume too early.)
    bases = [0]
    for fdesc in directory["files"][:-1]:
        bases.append(bases[-1] + fdesc["payload_bytes"])
    by_id = {o["id"]: o for o in directory["objects"]}
    out: dict = {}
    for comp, rec in directory["components"].items():
        for name, rid in (rec.get("resources") or {}).items():
            o = by_id[rid]
            vol = len(bases) - 1
            for i, b in enumerate(bases):
                if b <= o["offset"] < b + directory["files"][i]["payload_bytes"]:
                    vol = i
                    break
            start = payload_start if vol == 0 else ENTRY_ALIGN
            # A resource in a continuation volume must be read from THAT file: the entry holds only
            # volume 0's bytes.
            volume_path = path if vol == 0 else os.path.join(os.path.dirname(os.path.abspath(path)),
                                                            directory["files"][vol]["path"])
            out.setdefault(comp, {})[name] = Obj(
                id=f"resource/{comp}/{name}", kind="resource", shape=None, fmt=None, layout=None,
                src=Source(volume_path, None), src_offset=start + (o["offset"] - bases[vol]),
                bytes=o["bytes"])
    return out


def load_artifact_tensor(path: str, object_id: str) -> tuple:
    """Read one tensor object's directory record and payload bytes from a v3 artifact.

    Used by `--token-embedding-from` to carry the same-model token table from a known-good
    artifact (the UD-Q4_K_M tier's Q5_K token table crashes the current Qwen4-35B engine; the
    q4native artifact's IQ4_NL table is the known-good host-resident form).
    """
    with open(path, "rb") as f:
        if f.read(8) != ENTRY_MAGIC:
            raise ValueError(f"{path} is not a v3 entry")
        (json_bytes,) = struct.unpack("<Q", f.read(8))
        f.read(16)
        directory = json.loads(f.read(json_bytes).decode())
    payload_start = align_up(HEADER + json_bytes, ENTRY_ALIGN)
    bases = [0]
    for fdesc in directory["files"][:-1]:
        bases.append(bases[-1] + fdesc["payload_bytes"])
    obj = next((o for o in directory["objects"] if o["id"] == object_id), None)
    if obj is None or obj.get("kind") != "tensor":
        raise ValueError(f"{path}: no tensor object {object_id!r}")
    vol = len(bases) - 1
    for i, b in enumerate(bases):
        if b <= obj["offset"] < b + directory["files"][i]["payload_bytes"]:
            vol = i
            break
    volume_path = path if vol == 0 else os.path.join(
        os.path.dirname(os.path.abspath(path)), directory["files"][vol]["path"])
    start = payload_start if vol == 0 else ENTRY_ALIGN
    off = start + (obj["offset"] - bases[vol])
    with open(volume_path, "rb") as f:
        f.seek(off)
        blob = f.read(obj["bytes"])
    if len(blob) != obj["bytes"]:
        raise IOError(f"{path}: short read for {object_id}")
    return obj, blob


def load_reference_components(path: str, wanted: str = "") -> tuple:
    """Copy whole non-text components (objects/bindings/config) from another v3 artifact.

    The draft/vision components are independent of the text encoding. v5_e2's `vision`, `mtp`
    and `dflash2` were built from the same Flash-Next assets by the quantising converter; carrying
    their exact payloads avoids re-deriving the Flash-Next MTP mapping in this GGUF-preserving
    converter (which only has the Qwen4-35B blk.40 MTP sidecar mapper). Resource objects are not
    copied here: `--resources-from <same artifact>` adds them for every component declared here.
    """
    with open(path, "rb") as f:
        if f.read(8) != ENTRY_MAGIC:
            raise ValueError(f"{path} is not a v3 entry")
        (json_bytes,) = struct.unpack("<Q", f.read(8))
        f.read(16)
        directory = json.loads(f.read(json_bytes).decode())
    payload_start = align_up(HEADER + json_bytes, ENTRY_ALIGN)
    bases = [0]
    for fdesc in directory["files"][:-1]:
        bases.append(bases[-1] + fdesc["payload_bytes"])
    names = [c for c in directory["components"] if c != "text"]
    if wanted:
        wanted_set = {x.strip() for x in wanted.split(",") if x.strip()}
        names = [c for c in names if c in wanted_set]
        missing = wanted_set - set(names)
        if missing:
            raise ValueError(f"{path}: no such non-text components {sorted(missing)}")
    components = {}
    bindings = {}
    wanted_ids = set()
    for comp in names:
        components[comp] = json.loads(json.dumps(directory["components"][comp]))
        for key, value in directory["bindings"].items():
            if key.split("/", 1)[0] != comp:
                continue
            bindings[key] = json.loads(json.dumps(value))
            if "object" in value:
                wanted_ids.add(value["object"])
            for part in value.get("parts", ()):
                wanted_ids.add(part["object"])
    by_id = {o["id"]: o for o in directory["objects"]}
    objs = []
    for oid in sorted(wanted_ids):
        o = by_id.get(oid)
        if o is None or o.get("kind") != "tensor":
            raise ValueError(f"{path}: referenced tensor object {oid!r} is missing")
        vol = len(bases) - 1
        for i, b in enumerate(bases):
            if b <= o["offset"] < b + directory["files"][i]["payload_bytes"]:
                vol = i
                break
        start = payload_start if vol == 0 else ENTRY_ALIGN
        volume_path = path if vol == 0 else os.path.join(
            os.path.dirname(os.path.abspath(path)), directory["files"][vol]["path"])
        objs.append(Obj(id=oid, kind="tensor", shape=list(o["shape"]), fmt=o["format"],
                        layout=o["layout"], src=Source(volume_path, None),
                        src_offset=start + (o["offset"] - bases[vol]), bytes=o["bytes"]))
    return components, bindings, objs


# Layer-level GGUF suffix -> logical parameter suffix. Verified against text/layers/0 (GDN) and
# text/layers/3 (indexed attention) of the same-model artifact.
COMMON_LAYER = {
    "hc_attn_norm.weight": "attention_hc/norm",
    "hc_attn_down.weight": "attention_hc/down",
    "hc_attn_up.weight": "attention_hc/up",
    "hc_attn_inject.weight": "attention_hc/inject",
    "hc_ffn_norm.weight": "moe_hc/norm",
    "hc_ffn_down.weight": "moe_hc/down",
    "hc_ffn_up.weight": "moe_hc/up",
    "hc_ffn_inject.weight": "moe_hc/inject",
    "ffn_gate_inp.weight": "moe/router",
    "ffn_gate_inp_shexp.weight": "moe/shared_score",
    "ffn_gate_exps.weight": "moe/experts/gate",
    "ffn_up_exps.weight": "moe/experts/up",
    "ffn_down_exps.weight": "moe/experts/down",
    "ffn_gate_shexp.weight": "moe/shared/gate",
    "ffn_up_shexp.weight": "moe/shared/up",
    "ffn_down_shexp.weight": "moe/shared/down",
    # PLE blocks (only the layers the config names carry them).
    "ple_conv1d.weight": "ple/convolution",
    "ple_key.weight": "ple/key",
    "ple_value.weight": "ple/value",
    "ple_norm_conv.weight": "ple/norm_conv",
    "ple_norm_key.weight": "ple/norm_key",
    "ple_norm_query.weight": "ple/norm_query",
}
GDN_LAYER = {
    "ssm_a": "gdn/a_log",
    "ssm_alpha.weight": "gdn/a_projection",
    "ssm_beta.weight": "gdn/b_projection",
    "ssm_conv1d.weight": "gdn/convolution",
    "ssm_dt.bias": "gdn/dt_bias",
    "ssm_norm.weight": "gdn/norm",
    "ssm_out.weight": "gdn/output",
    "attn_gate.weight": "gdn/z",
}
FULL_LAYER = {
    "attn_k.weight": "attention/key",
    "attn_v.weight": "attention/value",
    "attn_output.weight": "attention/output",
    "attn_q_norm.weight": "attention/query_norm",
    "attn_k_norm.weight": "attention/key_norm",
    "indexer.q_proj.weight": "attention/index_query",
    "indexer.k_proj.weight": "attention/index_key",
    "indexer.q_norm.weight": "attention/index_query_norm",
    "indexer.k_norm.weight": "attention/index_key_norm",
}
# Merged GGUF tensors, cut by rows. The logical suffix carries the layer family because that is how
# the binder names them (gdn/query on a linear-attention layer, attention/query on a full one).
# Ratios follow the element counts the reference artifact uses
# (GDN: 2048/2048/6144 of 10240; full attention: 6144/6144 of 12288).
MERGED = {
    "attn_qkv.weight": (("gdn/query", 0.2), ("gdn/key", 0.2), ("gdn/value", 0.6)),
    "attn_q.weight": (("attention/query", 0.5), ("attention/output_gate", 0.5)),
}
# Fusions the GGUF spells differently per release: Qwen4-35B stores the GDN input projection as one
# `attn_qkv_gate` tensor (query, key, value and the output gate) and the decay projections as one
# `ssm_beta_alpha` block. The cuts follow the declared head geometry, not a constant.
MERGED_EXTRA: dict = {}


def merged_pieces(name: str):
    """The row cuts for one merged tensor, or None when it is not merged on this model."""
    return MERGED_EXTRA.get(name, MERGED.get(name))


def plan_gdn_fusions(cfg: dict) -> dict:
    key_rows = int(cfg.get("linear_num_key_heads") or 0) * int(cfg.get("linear_key_head_dim") or 0)
    value_rows = int(cfg.get("linear_num_value_heads") or 0) * int(cfg.get("linear_value_head_dim") or 0)
    extra = {}
    if key_rows and value_rows:
        total = 2 * key_rows + 2 * value_rows
        extra["attn_qkv_gate.weight"] = (
            ("gdn/query", key_rows / total), ("gdn/key", key_rows / total),
            ("gdn/value", value_rows / total), ("gdn/z", value_rows / total))
    rank = int(cfg.get("ssm_time_step_rank") or 0)
    if rank:
        extra["ssm_beta_alpha.weight"] = (("gdn/b_projection", 0.5), ("gdn/a_projection", 0.5))
    return extra


def split_rows(obj: Obj, pieces) -> list:
    rows = obj.shape[0]
    row_bytes = obj.bytes // rows
    out = []
    start = 0
    for name, ratio in pieces:
        n = rows - start if name == pieces[-1][0] else int(rows * ratio)
        out.append(Obj(id=f"{obj.id}/{name}", kind="tensor", shape=[n, obj.shape[1]],
                       fmt=obj.fmt, layout=obj.layout, src=obj.src,
                       src_offset=obj.src_offset + start * row_bytes, bytes=n * row_bytes))
        start += n
    return out


def load_uses(path: str) -> list:
    """The computation-permission table (parameter x input x activation policy).

    It is a property of the model's math, not of the encoding, so the packed file takes it from the
    same-model artifact instead of restating it.
    """
    with open(path, "rb") as f:
        if f.read(8) != ENTRY_MAGIC:
            raise ValueError(f"{path} is not a v3 entry")
        (json_bytes,) = struct.unpack("<Q", f.read(8))
        f.read(16)
        return json.loads(f.read(json_bytes).decode())["uses"]


def filter_uses(uses: list, components: dict, bound=()) -> list:
    """Keep only entries this artifact can honour.

    The reference table covers every optional component (vision/mtp/dflash2) and every layer of the
    artifact it came from; an artifact that packs text only, or a smaller model, must not declare
    permissions for a parameter it does not carry. Both ends of an entry are checked: the loader
    resolves `input` as a parameter too, so keeping a text parameter fed by `dflash2/final_hidden`
    from a text-only artifact only defers the failure to load time ("missing parameter ...").

    A pack-native dflash2 (a DF2P `pack` resource, no `dflash2/...` bindings) carries no draft
    parameters, so the reference's parameter-draft uses for it must not be carried over; the
    regenerated proposal uses (`proposal/head <- dflash2/final_hidden`) are the pack's permissions.
    Duplicate `(parameter, input)` entries are skipped as well: a rebuilt component (expanded
    vision tower, regenerated proposal head) re-declares uses the reference may already carry, and
    the artifact schema rejects a duplicate Use.
    """
    comps = set(components)
    known = set(bound)
    pack_native = "dflash2" in comps and not any(k.startswith("dflash2/") for k in known)
    out = []
    seen = set()
    for u in uses:
        pcomp = u["parameter"].split("/")[0]
        # Proposal uses are added by build_proposal_head for whichever drafts this artifact carries.
        if (pack_native and pcomp != "proposal"
                and (pcomp == "dflash2" or u["input"].split("/")[0] == "dflash2")):
            continue
        # The proposal head lives inside the text component (`text.proposal`) but its binding is
        # named `proposal/...` (upstream spelling), so its first path segment is not a component
        # name: resolve it against the text component that declares the proposal domain.
        if pcomp == "proposal" and "proposal" in components.get("text", {}):
            pcomp = "text"
        if pcomp not in comps or u["input"].split("/")[0] not in comps:
            continue
        if known and u["parameter"] not in known:
            continue
        key = (u["parameter"], u["input"])
        if key in seen:
            continue
        seen.add(key)
        out.append(u)
    return out


DFLASH_TOP = {
    "selector_hidden.weight": "candidate_selector/hidden_projection",
    "selector_predecessor.weight": "candidate_selector/predecessor_codebook",
    "selector_successor.weight": "candidate_selector/successor_codebook",
    "fc.weight": "feature_projection",
    "enc.output_norm.weight": "context_norm",
    "output_norm.weight": "final_norm",
}
DFLASH_LAYER = {
    "attn_conv_base": "attention_conv/base_kernel",
    "attn_conv_proj.weight": "attention_conv/kernel_projection",
    "attn_norm.weight": "input_norm",
    "ffn_norm.weight": "post_attention_norm",
    "ffn_conv_base": "mlp_conv/base_kernel",
    "ffn_conv_proj.weight": "mlp_conv/kernel_projection",
    "ffn_down.weight": "mlp/down",
    "ffn_gate.weight": "mlp/gate",
    "ffn_up.weight": "mlp/up",
    "attn_q.weight": "attention/query",
    "attn_k.weight": "attention/key",
    "attn_v.weight": "attention/value",
    "attn_output.weight": "attention/output",
    "attn_q_norm.weight": "attention/query_norm",
    "attn_k_norm.weight": "attention/key_norm",
}


def bf16_draft_conv_bases(objs: list) -> list:
    """Author the draft's dynamic-conv base kernels as bf16.

    GGUF keeps these small kernels at F32 (`dflash2.blk.N.{attn,ffn}_conv_base`), while the model
    reads them through `Bindings::direct()` whose default format is bf16 - and the reference artifact
    stores them as bf16 too. Copying the fp32 bytes would produce an artifact the binder refuses
    ("representation does not match its mathematical value type"), so the payload is authored here:
    top half of the fp32 word, round-to-nearest-even on the tie bit.
    """
    for obj in objs:
        if not obj.id.endswith("_conv_base"):
            continue
        count = 1
        for dim in obj.shape:
            count *= dim
        src_len = count * 4
        with open(obj.src.path, "rb", buffering=0) as f:
            f.seek(obj.src_offset)
            raw = f.read(src_len)
        if len(raw) != src_len:
            raise IOError(f"short read for {obj.id}")
        u32 = np.frombuffer(raw, dtype=np.uint32).astype(np.uint64)
        obj.blob = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16).tobytes()
        obj.bytes = len(obj.blob)
        obj.fmt = "bf16"
    return objs


def expand_dflash(objs: list, component: str) -> tuple:
    """Bindings for a draft component's own tensor names (the DFlash2 layout)."""
    bindings = {}
    prefix = component + "."
    for obj in objs:
        name = obj.id[len(prefix):]
        if name.startswith("blk."):
            _, num, rest = name.split(".", 2)
            suffix = DFLASH_LAYER.get(rest)
            if suffix:
                bindings[f"{component}/layers/{int(num)}/{suffix}"] = {"object": obj.id}
            continue
        suffix = DFLASH_TOP.get(name)
        if suffix:
            bindings[f"{component}/{suffix}"] = {"object": obj.id}
    # q/k/v are three row blocks of ONE parent, exactly like the STACKED_PAIRS of the text form: the
    # draft's attention builds one projection out of them and `concatenate_rows` refuses a view whose
    # parts live in different parents ("native input requires one contiguous parent region"). The
    # reference artifact binds them as ranges of a single object, so the packed file has to as well.
    objs, bindings = merge_dflash_qkv(objs, bindings, component)
    # context_key/context_value are the same tensors as key/value (the reference artifact binds both
    # names to one identical range, not to a second copy), so they are aliases, not extra data.
    for source, alias in (("/attention/key", "/attention/context_key"),
                          ("/attention/value", "/attention/context_value")):
        for key, value in list(bindings.items()):
            if key.endswith(source):
                bindings[key[: -len(source)] + alias] = dict(value)
    return objs, bindings


def read_bf16_matrix(obj: Obj):
    """Read a bf16 tensor's source bytes as a row-major float32 matrix."""
    rows, cols = obj.shape[0], obj.shape[1]
    need = rows * cols * 2
    with open(obj.src.path, "rb", buffering=0) as f:
        f.seek(obj.src_offset)
        raw = f.read(need)
    if len(raw) != need:
        raise IOError(f"short read for {obj.id}")
    # bf16 is the top half of the fp32 word, so shifting the bits back up is exact.
    u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
    return (u16 << 16).view(np.float32).reshape(rows, cols)


# The draft attention/MLP projections the loader reads in the "native" form. Two of them are several
# row blocks of ONE parent (the reference artifact binds them as ranges of a single object, because
# `concatenate_rows` refuses a view whose parts live in different parents), and all four must be
# `q8_g32_fp16` in `row_split_k128_v1` ("QKV input projection: native form requires Q8").
DFLASH_FUSED = (
    (("attn_q.weight", "attn_k.weight", "attn_v.weight"), "attn_qkv",
     ("attention/query", "attention/key", "attention/value")),
    (("ffn_gate.weight", "ffn_up.weight"), "ffn_gate_up", ("mlp/gate", "mlp/up")),
)
DFLASH_Q8_SINGLE = (
    ("attn_output.weight", "attention/output"),
    ("ffn_down.weight", "mlp/down"),
)
# Top-level draft projections that have to be Q8 as well: `feature_projection` is [2560, 12800] (the
# five target layers' hidden states concatenated), and the bf16 dispatch is a fixed (n,k) whitelist
# that has no (2560, 12800) entry - while the q8 dispatch does (`Q8N2560K12800`). Packaging it as q8
# therefore runs on a shape the engine already implements instead of adding a kernel.
DFLASH_Q8_TOP = (("fc.weight", "feature_projection"),)


def merge_dflash_qkv(objs: list, bindings: dict, component: str) -> tuple:
    """Fold the draft's fused parents and re-encode its four native projections as Q8.

    Named for the first group it had to handle; it now covers both fused parents and the two single
    Q8 projections, because the loader refuses all four in any other form.
    """
    by_layer: dict = {}
    for obj in objs:
        name = obj.id[len(component) + 1:]
        if not name.startswith("blk."):
            continue
        _, num, rest = name.split(".", 2)
        by_layer.setdefault(int(num), {})[rest] = obj

    drop, added = set(), []

    def q8_payload(parts):
        stacked = np.concatenate([read_bf16_matrix(part) for part in parts], axis=0)
        return stacked, quantize_q8_row_split(stacked)

    for layer, parts_by_tag in by_layer.items():
        for tags, merged_suffix, bind_suffixes in DFLASH_FUSED:
            group = [parts_by_tag.get(tag) for tag in tags]
            if any(part is None for part in group):
                continue
            cols = group[0].shape[1]
            if any(part.shape[1] != cols for part in group):
                raise ValueError(f"{component}/layers/{layer}: {tags} differ in width, so they cannot "
                                 f"be one parent ({[p.shape for p in group]})")
            stacked, payload = q8_payload(group)
            rows = stacked.shape[0]
            merged = Obj(id=f"{component}.blk.{layer}.{merged_suffix}", kind="tensor",
                         shape=[rows, cols], fmt="q8_g32_fp16", layout="row_split_k128_v1",
                         src=group[0].src, src_offset=group[0].src_offset, bytes=len(payload),
                         blob=payload)
            first = 0
            for part, bind in zip(group, bind_suffixes):
                span = part.shape[0] * cols
                bindings[f"{component}/layers/{layer}/{bind}"] = {
                    "parts": [{"object": merged.id, "range": [first, first + span]}]}
                first += span
            added.append(merged)
            drop.update(part.id for part in group)
        for tag, bind in DFLASH_Q8_SINGLE:
            obj = parts_by_tag.get(tag)
            if obj is None:
                continue
            _, payload = q8_payload([obj])
            obj.blob = payload
            obj.bytes = len(payload)
            obj.fmt = "q8_g32_fp16"
            obj.layout = "row_split_k128_v1"
            bindings[f"{component}/layers/{layer}/{bind}"] = {"object": obj.id}
    # Top-level Q8 projections (see DFLASH_Q8_TOP).
    for tag, _bind in DFLASH_Q8_TOP:
        target = f"{component}.{tag}"
        for obj in objs:
            if obj.id != target:
                continue
            stacked, payload = q8_payload([obj])
            obj.blob = payload
            obj.bytes = len(payload)
            obj.fmt = "q8_g32_fp16"
            obj.layout = "row_split_k128_v1"
            bindings[f"{component}/{_bind}"] = {"object": obj.id}
    return [o for o in objs if o.id not in drop] + added, bindings


# Logical parameters the model addresses as two row blocks of ONE parent. Each entry is
# (first tensor suffix, second tensor suffix, merged object suffix, first binding, second binding).
# Verified against the same-model reference artifact: its bindings are `parts` ranges over a single
# object for exactly these pairs (gdn control [96,2560] and ple embedding [12800,2560]).
#
# The HC pairs are the compact form the Qwen4Exp path reads: `down` rows then `inject` rows of one
# BF16 parent, which is the [rank+streams, H*C] matrix `hc_mix`'s row-tail schedule decodes. The
# final HC has no injection stream, so it is not a pair and keeps `down` as its own object.
STACKED_PAIRS = (
    ("ssm_alpha", "ssm_beta", "gdn_control", "gdn/a_projection", "gdn/b_projection"),
    ("ple_key", "ple_value", "ple_embedding", "ple/key", "ple/value"),
    ("hc_attn_down", "hc_attn_inject", "hc_attn_pair", "attention_hc/down", "attention_hc/inject"),
    ("hc_ffn_down", "hc_ffn_inject", "hc_ffn_pair", "moe_hc/down", "moe_hc/inject"),
)


def merge_stacked_pairs(objs: list, bindings: dict) -> tuple:
    """Fold every two-block parameter into the single parent the model's ops require.

    `prepare_gdn_control_proj_weights` concatenates its A/B pair, the PLE gate reads `key` and
    `value` as two halves of one [H*C+H,H] projection, and `hc_mix` reads `down` plus its injection
    rows as one row-tailed matrix; all three refuse a pair that lives in two objects. GGUF keeps
    them apart, so each pair becomes one object holding the two byte ranges back to back, with the
    bindings addressing them as `parts` - the same shape the reference artifact uses. The row split
    is by element range, so it holds for quantised parents as long as both halves share one encoding
    and one column count.
    """
    by_suffix: dict = {}
    for obj in objs:
        for tag in {t[0] for t in STACKED_PAIRS} | {t[1] for t in STACKED_PAIRS}:
            if obj.id.endswith(f".{tag}.weight"):
                by_suffix.setdefault(obj.id[: -len(f".{tag}.weight")], {})[tag] = obj
    drop = set()
    added = []
    for prefix, parts in by_suffix.items():
        # The layer is the `blk.N` component, not the last dotted field: an HC pair's prefix ends in
        # `hc_attn`, which is what the tensor name carries after the block number.
        if ".blk." not in prefix:
            continue
        layer = int(prefix.rsplit(".blk.", 1)[1].split(".", 1)[0])
        for tag_a, tag_b, merged_name, key_a, key_b in STACKED_PAIRS:
            a, b = parts.get(tag_a), parts.get(tag_b)
            if a is None or b is None:
                continue
            if a.fmt != b.fmt or a.layout != b.layout or a.shape[1] != b.shape[1]:
                # A mixed encoding cannot be one parent: refuse loudly instead of packing a pair the
                # loader will reject later with a message that no longer names the cause.
                raise ValueError(f"{prefix}: {tag_a}/{tag_b} differ in encoding or width, so they "
                                 f"cannot be one parent ({a.fmt} {a.shape} vs {b.fmt} {b.shape})")
            cols = a.shape[1]
            span = a.shape[0] * cols
            merged = Obj(id=f"{prefix}.{merged_name}.weight", kind="tensor",
                         shape=[a.shape[0] + b.shape[0], cols], fmt=a.fmt, layout=a.layout,
                         src=a.src, src_offset=a.src_offset, bytes=a.bytes + b.bytes,
                         segments=[(a.src_offset, a.bytes), (b.src_offset, b.bytes)])
            bindings[f"text/layers/{layer}/{key_a}"] = {
                "parts": [{"object": merged.id, "range": [0, span]}]}
            bindings[f"text/layers/{layer}/{key_b}"] = {
                "parts": [{"object": merged.id, "range": [span, span + b.shape[0] * cols]}]}
            added.append(merged)
            drop.add(a.id)
            drop.add(b.id)
    kept = [o for o in objs if o.id not in drop] + added
    return kept, bindings


def gdn_tiling(cfg: dict) -> tuple:
    """The heads whose order llama.cpp and the engine disagree on, and the rows that carry them.

    `nk != nv` makes llama.cpp write the value-head axis tiled (llama.cpp's own
    `_LinearAttentionVReorderBase` reshapes it to `[key_head, head_in_group, head_dim]` and
    transposes the first two axes), while the engine indexes it grouped. `grouped_from_tiled` in
    `tools/convert/gguf_views.py` states the map: grouped head `g` sits at tiled position
    `(g % per_key) * key_heads + g // per_key`. Only the GDN layers of a tiled family need it; a
    model with `nk == nv` has one head per key head and the permutation is the identity.
    """
    nk = int(cfg.get("linear_num_key_heads", 0))
    nv = int(cfg.get("linear_num_value_heads", 0))
    dv = int(cfg.get("linear_value_head_dim", 0))
    if not nk or not nv or nk == nv:
        return None
    per_key = nv // nk
    heads = [(h % per_key) * nk + h // per_key for h in range(nv)]
    rows = [(h * dv + i) for h in heads for i in range(dv)]
    return heads, rows


def encode_q5_row_split(codes, scales, rows: int, width: int) -> bytes:
    """Pack `q5_g64_fp16` / `row_split_k128_v1` planes without torch.

    The layout is `tools/artifact/layouts.py:row_split_geometry` with `PLANE_ALIGNMENT = 256`:
    the base plane holds the low nibbles (two codes per byte, low first), the high plane one extra
    bit per code (64 codes of a group -> 8 bytes, code `i` contributing `1 << (i % 8)`), and the
    scale plane is fp16 per group. This function reproduces `encode_row_split` bit for bit; it is
    checked against the reference artifact's own head (248320 x 2560 q5): for 1,024 rows all three
    planes come back byte-identical, which is why the conversion stack does not need torch here.
    """
    group = 64
    k_pad = (width + 127) // 128 * 128
    groups = k_pad // group
    if groups * group != width:
        raise ValueError(f"q5 groups of 64 do not divide width {width}")
    base_row = groups * (group // 2)
    high_row = groups * (group * 1 // 8)
    scale_row = groups * 2
    base_bytes = rows * base_row
    high_off = (base_bytes + 255) // 256 * 256
    high_bytes = rows * high_row
    scale_off = high_off + (high_bytes + 255) // 256 * 256
    payload = bytearray(scale_off + rows * scale_row)

    unsigned = codes.astype(np.int16) & 0x0F
    base = (unsigned[:, :, 0::2] | (unsigned[:, :, 1::2] << 4)).astype(np.uint8)
    payload[:base_bytes] = base.reshape(rows, -1).tobytes()

    upper = ((codes.astype(np.int32) & 0x1F) >> 4).astype(np.uint8).reshape(rows, groups, 8, 8)
    high = (upper * (1 << np.arange(8, dtype=np.uint8))).sum(-1).astype(np.uint8)
    payload[high_off:high_off + high_bytes] = high.reshape(rows, -1).tobytes()

    payload[scale_off:scale_off + rows * scale_row] = np.ascontiguousarray(
        scales, dtype=np.float16).reshape(rows, -1).view(np.uint8).tobytes()
    return bytes(payload)


def quantize_q5_row_split(values) -> bytes:
    """Encode a float matrix as `q5_g64_fp16` / `row_split_k128_v1`.

    Used for the one site whose permutation is inside a quantised row (the GDN out projection) and
    for the text head, which `linear_topk` refuses in any other profile
    (`src/ops/linal_topk/linear_topk.cpp:resolve_profile`: Q5 with the full 248320 rows, or
    Q8/FP8/Q4 at the 5120-wide input geometry). Symmetric per-group scale, codes in [-16,15], the
    group size and plane order the engine's own reader and writer use.
    """
    values = np.ascontiguousarray(values, dtype=np.float32)
    rows, width = values.shape
    groups = width // 64
    if groups * 64 != width:
        raise ValueError(f"q5 groups of 64 do not divide width {width}")
    blocks = values.reshape(rows, groups, 64)
    scale = np.abs(blocks).max(axis=2, keepdims=True) / 15.0
    scale = np.where(scale > 0.0, scale, 1.0).astype(np.float32)
    codes = np.clip(np.rint(blocks / scale), -16, 15).astype(np.int8)
    return encode_q5_row_split(codes, scale[:, :, 0].astype(np.float16), rows, width)


def encode_q4_row_split(codes, scales, rows: int, width: int) -> bytes:
    """Pack `q4_g64_fp16` / `row_split_k128_v1` planes without torch.

    Same row-split container as the q5 form (`tools/artifact/layouts.py:row_split_geometry`):
    the base plane holds the low nibbles (two codes per byte, low first) and the scale plane is
    one binary16 multiplier per 64-value group. A 4-bit format has no high plane, so the scale
    plane starts at the first 256-aligned offset after the base plane.
    """
    group = 64
    k_pad = (width + 127) // 128 * 128
    groups = k_pad // group
    if groups * group != width:
        raise ValueError(f"q4 groups of 64 do not divide width {width}")
    base_row = groups * (group // 2)
    scale_row = groups * 2
    base_bytes = rows * base_row
    scale_off = (base_bytes + 255) // 256 * 256
    payload = bytearray(scale_off + rows * scale_row)

    unsigned = codes.astype(np.int16) & 0x0F
    base = (unsigned[:, :, 0::2] | (unsigned[:, :, 1::2] << 4)).astype(np.uint8)
    payload[:base_bytes] = base.reshape(rows, -1).tobytes()
    payload[scale_off:scale_off + rows * scale_row] = np.ascontiguousarray(
        scales, dtype=np.float16).reshape(rows, -1).view(np.uint8).tobytes()
    return bytes(payload)


def encode_q6_row_split(codes, scales, rows: int, width: int) -> bytes:
    """Pack `q6_g64_fp16` / `row_split_k128_v1` planes without torch.

    Same container as q4/q5: base plane low nibbles, a high plane holding the two extra bits
    per code (four codes per byte, code k contributing `high2 << (2*k)`, which is
    `tools/artifact/codecs/row_split.py:_pack_high_bits` for bits==6), and fp16 scales.
    """
    group = 64
    k_pad = (width + 127) // 128 * 128
    groups = k_pad // group
    if groups * group != width:
        raise ValueError(f"q6 groups of 64 do not divide width {width}")
    base_row = groups * (group // 2)
    high_row = groups * (group * 2 // 8)
    scale_row = groups * 2
    base_bytes = rows * base_row
    high_off = (base_bytes + 255) // 256 * 256
    high_bytes = rows * high_row
    scale_off = high_off + (high_bytes + 255) // 256 * 256
    payload = bytearray(scale_off + rows * scale_row)

    unsigned16 = codes.astype(np.int16) & 0x0F
    base = (unsigned16[:, :, 0::2] | (unsigned16[:, :, 1::2] << 4)).astype(np.uint8)
    payload[:base_bytes] = base.reshape(rows, -1).tobytes()

    upper = ((codes.astype(np.int32) & 0x3F) >> 4).astype(np.uint8)
    quads = upper.reshape(rows, groups, group // 4, 4)
    weights = (1 << (2 * np.arange(4, dtype=np.uint8))).astype(np.uint8)
    high = (quads * weights).sum(-1).astype(np.uint8)
    payload[high_off:high_off + high_bytes] = high.reshape(rows, -1).tobytes()

    payload[scale_off:scale_off + rows * scale_row] = np.ascontiguousarray(
        scales, dtype=np.float16).reshape(rows, -1).view(np.uint8).tobytes()
    return bytes(payload)


def quantize_q6_row_split(values) -> bytes:
    """Encode a float matrix as `q6_g64_fp16` / `row_split_k128_v1` (symmetric per-group scale)."""
    values = np.ascontiguousarray(values, dtype=np.float32)
    rows, width = values.shape
    groups = width // 64
    if groups * 64 != width:
        raise ValueError(f"q6 groups of 64 do not divide width {width}")
    blocks = values.reshape(rows, groups, 64)
    scale = np.abs(blocks).max(axis=2, keepdims=True) / 31.0
    scale = np.where(scale > 0.0, scale, 1.0).astype(np.float32)
    codes = np.clip(np.rint(blocks / scale), -32, 31).astype(np.int8)
    return encode_q6_row_split(codes, scale[:, :, 0].astype(np.float16), rows, width)


def quantize_q4_row_split(values) -> bytes:
    """Encode a float matrix as `q4_g64_fp16` / `row_split_k128_v1` (symmetric per-group scale)."""
    values = np.ascontiguousarray(values, dtype=np.float32)
    rows, width = values.shape
    groups = width // 64
    if groups * 64 != width:
        raise ValueError(f"q4 groups of 64 do not divide width {width}")
    blocks = values.reshape(rows, groups, 64)
    scale = np.abs(blocks).max(axis=2, keepdims=True) / 7.0
    scale = np.where(scale > 0.0, scale, 1.0).astype(np.float32)
    codes = np.clip(np.rint(blocks / scale), -8, 7).astype(np.int8)
    return encode_q4_row_split(codes, scale[:, :, 0].astype(np.float16), rows, width)


def quantize_q4_row_split_mse(values, row_chunk: int = 4096) -> bytes:
    """q4_g64 / row_split with a per-group MSE-optimal binary16 scale (upstream `grouped_mse`).

    The full-vocabulary Q4 proposal head is built from the source output head; abs-max scales let a
    single outlier pin the step for its whole 64-value group. Here each group scores a few scales
    (abs-max, shrunken abs-max and two fixed-point updates of sum(x*k)/sum(k*k)) in the stored
    binary16 arithmetic and keeps the one with the smallest squared reconstruction error. Codes are
    rounded against that stored scale, so the byte-level encoder is unchanged.
    """
    values = np.ascontiguousarray(values, dtype=np.float32)
    rows, width = values.shape
    groups = width // 64
    if groups * 64 != width:
        raise ValueError(f"q4 groups of 64 do not divide width {width}")
    blocks = values.reshape(rows, groups, 64)
    codes = np.empty((rows, groups, 64), dtype=np.int8)
    scales = np.empty((rows, groups), dtype=np.float16)
    min_subnormal = np.float16(2.0 ** -24)

    def canonical(candidate, amax):
        scale16 = candidate.astype(np.float16)
        under = (scale16 == 0) & (amax > 0)
        if under.any():
            scale16 = scale16.copy()
            scale16[under] = min_subnormal
        return scale16

    for begin in range(0, rows, row_chunk):
        end = min(rows, begin + row_chunk)
        x = blocks[begin:end]
        amax = np.abs(x).max(axis=2)
        safe = np.where(amax > 0, amax, 1.0).astype(np.float32)
        base = safe / 7.0
        candidates = [base * factor for factor in (1.0, 0.95, 0.90, 0.85, 0.80, 1.05)]
        scale = base
        for _ in range(2):
            k = np.clip(np.rint(x / scale[:, :, None]), -8, 7).astype(np.float32)
            numer = (x * k).sum(axis=2)
            denom = (k * k).sum(axis=2)
            updated = np.where(denom > 0, numer / np.where(denom > 0, denom, 1.0), scale)
            candidates.append(updated.astype(np.float32))
            scale = updated.astype(np.float32)
        best_mse = None
        best_codes = None
        best_scales = None
        for candidate in candidates:
            s16 = canonical(candidate, amax)
            s32 = s16.astype(np.float32)
            inv = np.where(s32 > 0, 1.0 / np.where(s32 > 0, s32, 1.0), 0.0).astype(np.float32)
            k = np.clip(np.rint(x * inv[:, :, None]), -8, 7).astype(np.int8)
            recon = k.astype(np.float32) * s32[:, :, None]
            mse = ((x - recon) ** 2).sum(axis=2)
            if best_mse is None:
                best_mse, best_codes, best_scales = mse, k, s16
            else:
                better = mse < best_mse
                best_mse = np.where(better, mse, best_mse)
                best_codes = np.where(better[:, :, None], k, best_codes)
                best_scales = np.where(better, s16, best_scales)
        zero = amax == 0
        if zero.any():
            best_codes = best_codes.copy()
            best_scales = best_scales.copy()
            best_codes[zero] = 0
            best_scales[zero] = np.float16(0.0)
        codes[begin:end] = best_codes
        scales[begin:end] = best_scales
    return encode_q4_row_split(codes, scales, rows, width)


def quantize_q8_row_split(values) -> bytes:
    """Encode a float matrix as `q8_g32_fp16` / `row_split_k128_v1`.

    The draft's QKV projection is read by `prepare_attn_input_proj_weights`, which requires
    `QType::Q8_G32_FP16` outright ("native form requires Q8") - a bf16 parent is refused before any
    head runs. The same-model reference artifact stores that parent at q8 in this very layout, so the
    draft's three bf16 matrices are quantised here: symmetric per-group scale over 32 values, codes in
    [-127, 127], packed by the repository's own row-split codec (the one the Q5 site already uses).
    """
    import torch
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from tools.artifact.codecs.row_split import encode_row_split

    values = np.ascontiguousarray(values, dtype=np.float32)
    rows, width = values.shape
    groups = width // 32
    if groups * 32 != width:
        raise ValueError(f"q8 groups of 32 do not divide width {width}")
    blocks = values.reshape(rows, groups, 32)
    scale = np.abs(blocks).max(axis=2, keepdims=True) / 127.0
    scale = np.where(scale > 0.0, scale, 1.0).astype(np.float32)
    codes = np.clip(np.rint(blocks / scale), -127, 127).astype(np.int8)
    return encode_row_split(torch.from_numpy(codes), torch.from_numpy(scale[:, :, 0].astype(np.float16)),
                            "q8_g32_fp16", (rows, width))


def reencode_text_head(objs: list, keep_values: bool = True) -> tuple:
    """Encode the LM head as `q5_g64_fp16` / `row_split_k128_v1` and return its dequantised values.

    `ops::linear_topk` - the top-k head path the speculative decoder uses - implements four head
    profiles and the GGUF block formats are none of them ("unsupported head profile (qtype=14 ...)").
    The reference artifact stores this head as q5 row-split, which is the profile the engine runs, so
    the values are dequantised from the source and re-encoded at the same 5 bits. The same values
    feed the optional full-vocabulary Q4 proposal head (`build_proposal_head`), so the head is read
    and dequantised once.
    """
    import gguf
    head_values = None
    # When no proposal head is requested the float32 [vocab, hidden] matrix (~2.5 GiB) is never
    # needed: dequantise+quantise in row chunks and keep only the q5 payload. This avoids the
    # 8-10 GiB peak of the whole-matrix path on a RAM-tight host.
    chunk_rows = 8192
    for obj in objs:
        if obj.id != "text.output.weight":
            continue
        rows, cols = obj.shape
        qtype = gguf.GGMLQuantizationType[obj.src_type]
        if keep_values:
            with open(obj.src.path, "rb", buffering=0) as f:
                f.seek(obj.src_offset)
                raw = f.read(obj.bytes)
            values = gguf.quants.dequantize(np.frombuffer(raw, dtype=np.uint8), qtype)
            values = np.asarray(values, dtype=np.float32).reshape(rows, cols)
            head_values = values
            payload = quantize_q5_row_split(values)
        else:
            total = _row_split_planes("q5_g64_fp16", rows, cols)
            payload_buf = bytearray(total["payload"])
            row_bytes = obj.bytes // rows
            with open(obj.src.path, "rb", buffering=0) as f:
                for start in range(0, rows, chunk_rows):
                    n = min(chunk_rows, rows - start)
                    f.seek(obj.src_offset + start * row_bytes)
                    raw = f.read(n * row_bytes)
                    if len(raw) != n * row_bytes:
                        raise IOError(f"short read for {obj.id} at row {start}")
                    values = gguf.quants.dequantize(np.frombuffer(raw, dtype=np.uint8), qtype)
                    values = np.asarray(values, dtype=np.float32).reshape(n, cols)
                    part = quantize_q5_row_split(values)
                    cp = _row_split_planes("q5_g64_fp16", n, cols)
                    payload_buf[start * cp["base_row"]:(start + n) * cp["base_row"]] = \
                        part[:cp["base_bytes"]]
                    if cp["high_bytes"]:
                        payload_buf[total["high_off"] + start * cp["high_row"]:
                                     total["high_off"] + (start + n) * cp["high_row"]] = \
                            part[cp["high_off"]:cp["high_off"] + cp["high_bytes"]]
                    payload_buf[total["scale_off"] + start * cp["scale_row"]:
                                 total["scale_off"] + (start + n) * cp["scale_row"]] = \
                        part[cp["scale_off"]:cp["scale_off"] + cp["scale_bytes"]]
            payload = bytes(payload_buf)
        obj.blob = payload
        obj.bytes = len(payload)
        obj.fmt = "q5_g64_fp16"
        obj.layout = "row_split_k128_v1"
    return objs, head_values


def build_proposal_head(head_values, components: dict, bindings: dict) -> tuple:
    """Add the optional full-vocabulary Q4 proposal head (upstream `--proposal` parity).

    `text.proposal = {"domain": "full"}` + `proposal/head` [vocab, hidden] q4_g64/A16Only + one Use
    per draft final-hidden input (`mtp/final_hidden`, `dflash2/final_hidden`). `--proposal-head
    optimized` (legacy `--lm-head-draft`) reads this head; the default `full` leaves it unloaded.
    For Qwen4 the head covers the complete vocabulary (all 248,320 rows; no ranking, no token_ids).
    """
    rows, width = int(head_values.shape[0]), int(head_values.shape[1])
    payload = quantize_q4_row_split_mse(head_values)
    obj = Obj(id="proposal.head", kind="tensor", shape=[rows, width], fmt="q4_g64_fp16",
              layout="row_split_k128_v1", src=None, src_offset=0, bytes=len(payload),
              blob=payload)
    bindings["proposal/head"] = {"object": "proposal.head"}
    components["text"]["proposal"] = {"domain": "full"}
    uses = []
    for comp in ("mtp", "dflash", "dflash2"):
        if comp in components:
            uses.append({"parameter": "proposal/head", "input": f"{comp}/final_hidden",
                         "activation_policy": "A16Only"})
    return [obj], uses


def override_shared_expert(objs: list, reference: str) -> int:
    """Replace the shared expert's three matrices with another artifact's higher-precision copy.

    Diagnostic only: the GGUF quantises this block to Q2_0 (down) and Q4_K (gate/up), and the shared
    term carries about as much of the block output as the routed experts do, so a 2-bit projector
    there is a candidate explanation for a coherent-looking but wrong model. Taking the same three
    matrices from the same-model artifact at q5 leaves every other tensor untouched, so the text
    either recovers (the file's quantisation is the limit) or it does not (the port still has a bug).
    """
    import torch

    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    import tools.artifact.reader as artifact_reader
    from tools.artifact.codecs.row_split import dequantize_row_split

    ref = artifact_reader.Artifact(reference)
    by_id = {o.id: o for o in objs}
    replaced = 0
    for layer in range(48):
        for role in ("gate", "up", "down"):
            obj = by_id.get(f"text.blk.{layer}.moe/shared/{role}")
            key = f"text/layers/{layer}/moe/shared/{role}"
            if obj is None or key not in ref.directory.bindings:
                continue
            binding = ref.directory.bindings[key]
            object_id = binding.get("object") or binding["parts"][0]["object"]
            source = ref.by_id[object_id]
            raw = ref.read_range(source.offset, source.bytes)
            if source.format.startswith(("q4_", "q5_", "q6_", "q8_")):
                values = dequantize_row_split(raw, source.format, tuple(source.shape)).float().numpy()
            elif source.format == "bf16":
                values = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
            else:
                raise SystemExit(f"{key}: unexpected format {source.format}")
            values = np.asarray(values, dtype=np.float32).reshape(tuple(source.shape))
            obj.blob = bf16_round(values.reshape(-1))
            obj.fmt, obj.layout = "bf16", "contiguous_le_v1"
            obj.shape = [int(d) for d in source.shape]
            obj.bytes = len(obj.blob)
            obj.transpose = False
            obj.f32_to_bf16 = False
            obj.f16_to_bf16 = False
            obj.minus_one = False
            obj.row_map = None
            obj.segments = None
            replaced += 1
    return replaced


def apply_gdn_tiling(objs: list, cfg: dict, layer_types: list) -> None:
    """Put the GDN value-head axis back in the order the engine's kernels index.

    Seven sites carry it, exactly the ones the native converter rewrites (`_gdn` in
    `tools/convert/gguf_qwen4exp.py`): the V rows of the fused q|k|v matrix, the z rows, the a/b
    control rows, A_log, dt_bias, the conv kernel's V channels and the out projection's columns.
    A row permutation moves whole rows, so those stay their original GGML encoding; the three sites
    that need a value transform (A_log is stored as `-exp(A_log)`, the conv needs a transpose, and
    the out projection permutes inside a row) are authored here.
    """
    tiling = gdn_tiling(cfg)
    if tiling is None:
        return
    heads, rows = tiling
    nv = len(heads)
    dv = len(rows) // nv
    nk = int(cfg["linear_num_key_heads"])
    q = nk * dv
    v = nv * dv
    hidden = int(cfg["hidden_size"])
    by_id = {o.id: o for o in objs}

    for layer, kind in enumerate(layer_types):
        if str(kind).lower() not in ("linear_attention", "gdn", "mamba"):
            continue
        prefix = f"text.blk.{layer}."

        # q | k | v: only the V block is tiled.
        obj = by_id.get(prefix + "attn_qkv.weight")
        if obj is not None:
            total = obj.shape[0]
            if total != 2 * q + v:
                raise ValueError(f"{obj.id}: q|k|v is {total} rows, expected {2 * q + v}")
            obj.row_map = list(range(2 * q)) + [2 * q + r for r in rows]

        obj = by_id.get(prefix + "attn_gate.weight")
        if obj is not None:
            if obj.shape[0] != v:
                raise ValueError(f"{obj.id}: z is {obj.shape[0]} rows, expected {v}")
            obj.row_map = list(rows)

        # The 35B GGUF fuses q|k|v|z into one `attn_qkv_gate` parent. Its V and Z row blocks carry
        # llama.cpp's tiled value-head order (llama.cpp's `_LinearAttentionVReorderBase` rewrites V
        # before `_merge_shared_input` concatenates the tensors), so both blocks are permuted here
        # while the q|k prefix keeps its order. The z block starts after the v block (2q + v), and
        # q and v differ in width on this release, so the cuts follow the declared head geometry.
        obj = by_id.get(prefix + "attn_qkv_gate.weight")
        if obj is not None:
            key_rows = nk * int(cfg.get("linear_key_head_dim") or dv)
            value_rows = nv * dv
            expected = 2 * key_rows + 2 * value_rows
            if obj.shape[0] != expected:
                raise ValueError(f"{obj.id}: q|k|v|z is {obj.shape[0]} rows, expected {expected}")
            obj.row_map = (list(range(2 * key_rows))
                           + [2 * key_rows + r for r in rows]
                           + [2 * key_rows + value_rows + r for r in rows])

        # The a|b control parent is [a(48) | b(48)] rows; each half is permuted on its own.
        obj = by_id.get(prefix + "gdn_control.weight")
        if obj is not None:
            if obj.shape[0] != 2 * nv:
                raise ValueError(f"{obj.id}: control is {obj.shape[0]} rows, expected {2 * nv}")
            control_rows = list(heads) + [nv + h for h in heads]
            if obj.blob is not None:
                # The fused `ssm_beta_alpha` spelling: expand_text() authored this parent as a bf16
                # blob (beta|alpha storage order corrected there), and write_shard() takes the blob
                # branch before the row_map branch, so a map set here would be silently dropped and
                # the control would stay tiled. Permute the two halves of the authored payload.
                row_bytes = len(obj.blob) // (2 * nv)
                if row_bytes * 2 * nv != len(obj.blob):
                    raise ValueError(f"{obj.id}: blob is not {2 * nv} whole rows")
                src = obj.blob
                out = bytearray(len(src))
                for i, r in enumerate(control_rows):
                    out[i * row_bytes:(i + 1) * row_bytes] = src[r * row_bytes:(r + 1) * row_bytes]
                obj.blob = bytes(out)
            else:
                obj.row_map = control_rows

        # A_log: llama.cpp stores `-exp(A_log)`, the engine applies `-exp(A_log)` itself.
        obj = by_id.get(prefix + "ssm_a")
        if obj is not None:
            raw = read_source(obj, obj.bytes)
            values = np.frombuffer(raw, dtype=np.float32)
            if not np.all(values < 0):
                raise ValueError(f"{obj.id}: ssm_a is not negative, so it is not -exp(A_log)")
            obj.blob = np.log(-values)[heads].astype(np.float32).tobytes()
            obj.bytes = len(obj.blob)

        obj = by_id.get(prefix + "ssm_dt.bias")
        if obj is not None:
            raw = read_source(obj, obj.bytes)
            values = np.frombuffer(raw, dtype=np.float32)
            obj.blob = values[heads].astype(np.float32).tobytes()
            obj.bytes = len(obj.blob)

        # The conv kernel is [channels, taps] in the GGUF and [taps, channels] in the model, with the
        # V channels tiled; bf16 is the operand type the conv kernels accept.
        obj = by_id.get(prefix + "ssm_conv1d.weight")
        if obj is not None:
            elements = obj.shape[0] * obj.shape[1]
            raw = read_source(obj, elements * obj.src_elem)
            values = np.frombuffer(raw, dtype=np.float32).reshape(2 * q + v, -1)
            taps = values.shape[1]
            tiled = np.concatenate([values[: 2 * q], values[2 * q:][rows]])
            obj.blob = bf16_round(tiled.T.reshape(-1))
            obj.fmt, obj.layout = "bf16", "contiguous_le_v1"
            obj.shape = [taps, 2 * q + v]
            obj.bytes = len(obj.blob)
            obj.transpose = False
            obj.src_elem = 0

        # The out projection's reduction axis is the value-head axis, so its permutation happens
        # inside each row: a block-quantised row cannot be reordered without re-encoding, and
        # re-encoding 4-bit codes would change the values. The decoded rows are stored bf16, which
        # is strictly wider than the codes they came from.
        obj = by_id.get(prefix + "ssm_out.weight")
        if obj is not None:
            if obj.fmt.startswith("ggml_"):
                raw = read_source(obj, obj.bytes)
                kind = gguf.GGMLQuantizationType[obj.src_type]
                values = gguf.quants.dequantize(np.frombuffer(raw, dtype=np.uint8), kind)
            else:
                raw = read_source(obj, obj.bytes)
                values = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32) \
                    if obj.fmt == "bf16" else np.frombuffer(raw, dtype=np.float32)
            values = np.asarray(values, dtype=np.float32).reshape(obj.shape[0], obj.shape[1])
            if values.shape[1] != v:
                raise ValueError(f"{obj.id}: out projection width {values.shape[1]}, expected {v}")
            obj.blob = quantize_q5_row_split(values[:, rows])
            obj.fmt, obj.layout = "q5_g64_fp16", "row_split_k128_v1"
            obj.bytes = len(obj.blob)


def read_source(obj: Obj, length: int) -> bytes:
    with open(obj.src.path, "rb", buffering=0) as f:
        f.seek(obj.src_offset)
        raw = f.read(length)
    if len(raw) != length:
        raise IOError(f"short read for {obj.id}")
    return raw


def expand_text(objs: list, layer_types: list, ple_layer_id: int = 1) -> tuple:
    """Cut merged tensors and return (objects, bindings) for the text component.

    A merged GGUF tensor becomes one object per logical parameter, so the bindings are plain
    1:1 references and the container needs no `parts` ranges.
    """
    out = []
    bindings = {}
    for obj in objs:
        name = obj.id[len("text."):]
        if name.startswith("blk."):
            _, num, rest = name.split(".", 2)
            layer = int(num)
            if layer >= len(layer_types):
                # Not a text layer: the GGUF's last block is the fused MTP draft head
                # (`nextn_predict_layers`), which text_config() already excluded from the layer
                # count. Its tensors belong to the `mtp` component (converted with `--mtp`), never
                # to the text model; running them as a text layer is the P103 defect.
                continue
            full = str(layer_types[layer]).lower() not in ("linear_attention", "gdn", "mamba")
            hc = re.match(r"hc_(attn|ffn)_(down_inject|up|norm)(\.weight)?$", rest)
            if hc:
                # The hyper-connection block: the engine reads the down projection and the inject
                # rows as one bf16 parent (`attention_hc/down` | `moe_hc/down` and `.../inject`),
                # exactly as the reference artifact stores it, and the mixer is an a16 op.
                family = "attention_hc" if hc.group(1) == "attn" else "moe_hc"
                piece = hc.group(2)
                if piece == "down_inject":
                    rows, cols = obj.shape[0], obj.shape[1]
                    inject = 4
                    down_rows = rows - inject
                    payload = bf16_round(dequant_matrix(obj))
                    pair = Obj(id=f"text.blk.{layer}.hc_{hc.group(1)}_pair.weight", kind="tensor",
                               shape=[rows, cols], fmt="bf16", layout="contiguous_le_v1",
                               src=None, src_offset=0, bytes=len(payload), blob=payload)
                    out.append(pair)
                    bindings[f"text/layers/{layer}/{family}/down"] = {
                        "parts": [{"object": pair.id, "range": [0, down_rows * cols]}]}
                    bindings[f"text/layers/{layer}/{family}/inject"] = {
                        "parts": [{"object": pair.id,
                                   "range": [down_rows * cols, rows * cols]}]}
                    continue
                suffix = "up" if piece == "up" else "norm"
                if obj.fmt != "bf16":
                    payload = bf16_round(dequant_matrix(obj))
                    wide = Obj(id=obj.id, kind="tensor", shape=list(obj.shape), fmt="bf16",
                               layout="contiguous_le_v1", src=None, src_offset=0, bytes=len(payload),
                               blob=payload)
                    out.append(wide)
                    bindings[f"text/layers/{layer}/{family}/{suffix}"] = {"object": wide.id}
                    continue
                out.append(obj)
                bindings[f"text/layers/{layer}/{family}/{suffix}"] = {"object": obj.id}
                continue
            if rest == "ssm_beta_alpha.weight":
                # The decay projections share one parent, as the reference artifact stores them: the
                # engine addresses `gdn/a_projection` and `gdn/b_projection` as row ranges of a single
                # bf16 control object, and the GGUF spells the fused tensor `beta_alpha`, so the halves
                # are bound in the order their names ask for rather than the order they are stored.
                rank = obj.shape[0] // 2
                cols = obj.shape[1]
                # GGUF stores `beta_alpha` (beta first); the model concatenates A then B and requires
                # that union to be contiguous inside one parent, so the halves are swapped once here.
                payload = bf16_round(dequant_matrix(obj))
                stride = cols * 2
                head, tail = payload[:rank * stride], payload[rank * stride:]
                payload = tail + head
                control = Obj(id=f"text.blk.{layer}.gdn_control.weight", kind="tensor",
                              shape=[obj.shape[0], cols], fmt="bf16", layout="contiguous_le_v1",
                              src=None, src_offset=0, bytes=len(payload), blob=payload)
                out.append(control)
                bindings[f"text/layers/{layer}/gdn/a_projection"] = {
                    "parts": [{"object": control.id, "range": [0, rank * cols]}]}
                bindings[f"text/layers/{layer}/gdn/b_projection"] = {
                    "parts": [{"object": control.id, "range": [rank * cols, 2 * rank * cols]}]}
                continue
            pieces_of = merged_pieces(rest)
            if pieces_of is not None:
                # The merged tensor stays ONE object: the GDN control and the attention row views
                # require a single parent and address their slices by element range, exactly as the
                # reference artifact does. Splitting into separate objects breaks that contract.
                rows = obj.shape[0]
                cols = obj.shape[1]
                start = 0
                pieces = pieces_of
                for i, (piece, ratio) in enumerate(pieces):
                    n = rows - start if i == len(pieces) - 1 else int(rows * ratio)
                    bindings[f"text/layers/{layer}/{piece}"] = {
                        "parts": [{"object": obj.id,
                                   "range": [start * cols, (start + n) * cols]}]}
                    start += n
                out.append(obj)
                continue
            suffix = dict(COMMON_LAYER, **(FULL_LAYER if full else GDN_LAYER)).get(rest)
            out.append(obj)
            if suffix:
                bindings[f"text/layers/{layer}/{suffix}"] = {"object": obj.id}
            continue
        if name.startswith("output_hc_") and obj.fmt != "bf16":
            # The a16 mixer reads these at full width; the reference stores them bf16 for the same reason.
            payload = bf16_round(dequant_matrix(obj))
            wide = Obj(id=obj.id, kind="tensor", shape=list(obj.shape), fmt="bf16",
                       layout="contiguous_le_v1", src=None, src_offset=0, bytes=len(payload),
                       blob=payload)
            out.append(wide)
            bindings["text/final_hc/" + name[len("output_hc_"):].split(".")[0]] = {"object": wide.id}
            continue
        out.append(obj)
        if name == "token_embd.weight":
            bindings["text/token_embedding"] = {"object": obj.id}
        elif name == "output.weight":
            bindings["text/output_head"] = {"object": obj.id}
        elif name.startswith("output_hc_"):
            bindings["text/final_hc/" + name[len("output_hc_"):].split(".")[0]] = {"object": obj.id}
        elif name.startswith("per_layer_token_embd"):
            # The PLE table belongs to the layer the config names as carrying it (layer 1 here).
            bindings[f"text/layers/{ple_layer_id}/ple/table"] = {"object": obj.id}
    return out, bindings


# GGUF block layout (encoded bytes, values per block) for the routed-expert encodings the
# Qwen4Exp v6 artifact mixes. The original table only had Q4_K/Q5_K/Q6_K, which made
# `--native-experts` fail on v6 (gate/up/down use seven different IQ/Q types). Values are the
# same `gguf.quants.GGML_QUANT_SIZES` pairs (elements, type_bytes) swapped to this table's order.
_EXPERT_BLOCKS = {
    "Q4_K": (144, 256), "Q5_K": (176, 256), "Q6_K": (210, 256),
    # Dynamic UD-Q4_K_M puts IQ4_XS in the first eight layers' gate/up expert banks; the
    # streamed native-expert encoder needs the same (bytes, elements) block table as gguf-py.
    "Q2_0": (18, 64), "IQ4_NL": (18, 32), "IQ4_XS": (136, 256),
    "IQ2_XXS": (66, 256), "IQ2_XS": (74, 256), "IQ2_S": (82, 256),
    "IQ3_XXS": (98, 256), "IQ3_S": (110, 256),
}


def _row_split_planes(fmt: str, rows: int, cols: int) -> dict:
    """The `row_split_k128_v1` plane offsets for a q4/q5 matrix (see tools/artifact/layouts.py)."""
    group = 64
    k_pad = (cols + 127) // 128 * 128
    groups = k_pad // group
    base_row = groups * (group // 2)
    if fmt == "q4_g64_fp16":
        high_row = 0
    elif fmt == "q5_g64_fp16":
        high_row = groups * (group * 1 // 8)
    elif fmt == "q6_g64_fp16":
        high_row = groups * (group * 2 // 8)
    else:
        raise ValueError(f"row_split planes: unsupported expert format {fmt}")
    scale_row = groups * 2
    base_bytes = rows * base_row
    high_off = (base_bytes + 255) // 256 * 256
    scale_off = high_off + (rows * high_row + 255) // 256 * 256
    return {
        "rows": rows, "cols": cols, "groups": groups, "base_row": base_row,
        "high_row": high_row, "scale_row": scale_row, "base_bytes": base_bytes,
        "high_off": high_off, "high_bytes": rows * high_row, "scale_off": scale_off,
        "scale_bytes": rows * scale_row,
        "payload": scale_off + rows * scale_row,
    }


def _quantize_chunk(values, target: str):
    """Symmetric per-group 4/5-bit codes and fp16 scales for one [n, cols] chunk."""
    n, cols = values.shape
    groups = cols // 64
    blocks = values.reshape(n, groups, 64)
    qmax = 7.0 if target == "q4_g64_fp16" else 15.0
    scale = np.abs(blocks).max(axis=2, keepdims=True) / qmax
    scale = np.where(scale > 0.0, scale, 1.0).astype(np.float32)
    lo = -8 if target == "q4_g64_fp16" else -16
    hi = 7 if target == "q4_g64_fp16" else 15
    codes = np.clip(np.rint(blocks / scale), lo, hi).astype(np.int8)
    return codes, scale[:, :, 0].astype(np.float16)


def requant_object_streaming(obj, target: str, rows_per_chunk: int = 65536) -> bytes:
    """Re-encode one GGML block-stream expert bank as a q4/q5 row-split payload."""
    import gguf.quants as Q

    rows, cols = int(obj.shape[0]), int(obj.shape[1])
    block_bytes, block_weights = _EXPERT_BLOCKS[obj.src_type]
    if cols % block_weights:
        raise ValueError(f"{obj.id}: width {cols} is not a multiple of {block_weights}")
    src_row_bytes = (cols // block_weights) * block_bytes
    planes = _row_split_planes(target, rows, cols)
    payload = bytearray(planes["payload"])
    cols_per_group = 64
    groups = planes["groups"]
    if target == "q4_g64_fp16":
        bits, qmax, lo, hi = 4, 7.0, -8, 7
    elif target == "q5_g64_fp16":
        bits, qmax, lo, hi = 5, 15.0, -16, 15
    elif target == "q6_g64_fp16":
        bits, qmax, lo, hi = 6, 31.0, -32, 31
    else:
        raise ValueError(f"requant: unsupported expert format {target}")
    high_bits = bits - 4
    mask = (1 << bits) - 1
    qtype = getattr(Q.GGMLQuantizationType, obj.src_type)
    with open(obj.src.path, "rb", buffering=0) as src:
        for start in range(0, rows, rows_per_chunk):
            n = min(rows_per_chunk, rows - start)
            src.seek(obj.src_offset + start * src_row_bytes)
            raw = src.read(n * src_row_bytes)
            if len(raw) != n * src_row_bytes:
                raise IOError(f"short read for {obj.id} at row {start}")
            blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, block_bytes)
            values = Q.dequantize(blocks, qtype).astype(np.float32).reshape(n, cols)
            grouped = values.reshape(n, groups, cols_per_group)
            scale = np.abs(grouped).max(axis=2, keepdims=True) / qmax
            scale = np.where(scale > 0.0, scale, 1.0).astype(np.float32)
            codes = np.clip(np.rint(grouped / scale), lo, hi).astype(np.int16)
            unsigned = codes & 0x0F
            base = (unsigned[:, :, 0::2] | (unsigned[:, :, 1::2] << 4)).astype(np.uint8)
            base_off = start * planes["base_row"]
            payload[base_off:base_off + n * planes["base_row"]] = base.reshape(n, -1).tobytes()
            if high_bits:
                upper = ((codes.astype(np.int32) & mask) >> 4).astype(np.uint8)
                if high_bits == 1:
                    unpacked = upper.reshape(n, groups, 8, 8)
                    weights = (1 << np.arange(8, dtype=np.uint8)).astype(np.uint8)
                    high = (unpacked * weights).sum(-1).astype(np.uint8)
                else:  # 2 extra bits: four codes per byte, code k at bit 2*k
                    unpacked = upper.reshape(n, groups, cols_per_group // 4, 4)
                    weights = (1 << (2 * np.arange(4, dtype=np.uint8))).astype(np.uint8)
                    high = (unpacked * weights).sum(-1).astype(np.uint8)
                high_off = planes["high_off"] + start * planes["high_row"]
                payload[high_off:high_off + n * planes["high_row"]] = high.reshape(n, -1).tobytes()
            scales = scale[:, :, 0].astype(np.float16)
            scale_off = planes["scale_off"] + start * planes["scale_row"]
            payload[scale_off:scale_off + n * planes["scale_row"]] = np.ascontiguousarray(
                scales).reshape(n, -1).view(np.uint8).tobytes()
            del raw, blocks, values, grouped, scale, codes, base
    return bytes(payload)


def requant_native_experts(objs: list, out_path: str) -> tuple:
    """Re-encode the routed-expert banks from GGML blocks to the engine's native groupwise form.

    The decode path's fast MoE kernels consume `q4_g64_fp16` (gate/up) and `q5_g64_fp16` (down)
    in `row_split_k128_v1`; the GGUF's Q4_K/Q5_K/Q6_K block streams take the generic GGML
    kernels instead. The shapes and object ids stay exactly as collected - only the encoding is
    rewritten - so the bindings and the expert offsets keep pointing at the same logical banks.
    """
    import gguf  # noqa: F401  (dequant_matrix owns the block layouts)

    import tempfile
    import concurrent.futures

    out = []
    counts = {}
    # A fixed payload directory makes the conversion resumable: every completed payload is
    # recorded in manifest.json and reused (with its target format and byte count) on a later
    # run, so changing only the down target only re-encodes the down banks.
    temp_dir = os.path.abspath(out_path) + ".payloads"
    os.makedirs(temp_dir, exist_ok=True)
    manifest_path = os.path.join(temp_dir, "manifest.json")
    manifest = {}
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except (OSError, ValueError):
            manifest = {}
    # The v6 IQ bank reencode is ~30 s per gate/up bank in one child. `NINFER_NATIVE_EXPERTS_JOBS`
    # runs independent banks through a thread pool of child processes (default 1: sequential).
    # Each child owns its output payload, so only the manifest/append below stays on this thread.
    try:
        jobs = max(1, int(os.environ.get("NINFER_NATIVE_EXPERTS_JOBS", "1")))
    except ValueError:
        jobs = 1
    out = [None] * len(objs)
    tasks = []
    for index, obj in enumerate(objs):
        oid = obj.id
        if oid.endswith((".ffn_gate_exps.weight", ".ffn_up_exps.weight")):
            target, encoder = "q4_g64_fp16", quantize_q4_row_split
        elif oid.endswith(".ffn_down_exps.weight"):
            # The official Qwen3.6-35B-A3B artifact stores down experts at q5, and the measured
            # 35B decode is ~3% faster with q5 than with q6 (the q4_q6 prefill path is also much
            # slower); q6 stays available through the encoder table below for experiments.
            target, encoder = "q5_g64_fp16", quantize_q5_row_split
        else:
            out[index] = obj
            continue
        print(f"requant {oid}: {obj.shape} {obj.src_type} -> {target}", flush=True)
        path = os.path.join(temp_dir, f"{index:05d}.bin")
        expected = _row_split_planes(target, int(obj.shape[0]), int(obj.shape[1]))["payload"]
        cached = manifest.get(oid)
        if (cached and cached.get("target") == target and cached.get("bytes") == expected
                and os.path.exists(path) and os.path.getsize(path) == expected):
            counts[target] = counts.get(target, 0) + 1
            out[index] = Obj(id=obj.id, kind="tensor", shape=list(obj.shape), fmt=target,
                             layout="row_split_k128_v1", src=Source(path, None), src_offset=0,
                             bytes=expected)
            continue
        tasks.append((index, obj, target, path, expected))

    def run_task(task):
        index, obj, target, path, expected = task
        oid = obj.id
        last = None
        for attempt in range(1, 7):
            cmd = [sys.executable, os.path.abspath(__file__), "--requant-one", oid,
                   "--requant-gguf", obj.src.path, "--requant-target", target,
                   "--requant-out", path]
            done = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            got = os.path.getsize(path) if os.path.exists(path) else -1
            if done.returncode == 0 and got == expected:
                last = None
                break
            last = (done.returncode, got)
            print(f"requant {oid}: child attempt {attempt} failed {last}, retrying", flush=True)
            if os.path.exists(path):
                os.remove(path)
        return task, last

    if tasks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = [pool.submit(run_task, task) for task in tasks]
            for future in concurrent.futures.as_completed(futures):
                task, last = future.result()
                index, obj, target, path, expected = task
                oid = obj.id
                if last is not None:
                    raise RuntimeError(f"requant {oid}: no child succeeded (last {last})")
                print(f"requant {oid}: {expected} bytes -> {os.path.basename(path)}", flush=True)
                manifest[oid] = {"target": target, "bytes": expected}
                with open(manifest_path, "w", encoding="utf-8") as f:
                    json.dump(manifest, f, indent=1, sort_keys=True)
                counts[target] = counts.get(target, 0) + 1
                out[index] = Obj(id=obj.id, kind="tensor", shape=list(obj.shape), fmt=target,
                                 layout="row_split_k128_v1", src=Source(path, None),
                                 src_offset=0, bytes=expected)
    print(f"native expert payloads: {sum(counts.values())} files in {temp_dir}", flush=True)
    return out, counts


def requant_worker(args) -> int:
    """`--requant-one OBJECT`: re-encode one expert bank and write its payload (child mode)."""
    import gguf as _gguf

    source = Source(args.requant_gguf, _gguf.GGUFReader(args.requant_gguf))
    targets = [o for o in collect(source, "text") if o.id == args.requant_one]
    if len(targets) != 1:
        print(f"requant worker: object {args.requant_one!r} not found ({len(targets)})",
              file=sys.stderr)
        return 2
    payload = requant_object_streaming(targets[0], args.requant_target)
    with open(args.requant_out, "wb") as f:
        f.write(payload)
    print(f"requant worker: {args.requant_one} {len(payload)} bytes", flush=True)
    return 0


def _raw_range(obj: Obj) -> bytes:
    # Authored objects (for example a widened MTP matrix) carry their bytes in `blob`; source-read
    # helpers used by later passes (`_ggml_from`, the Q8_0 column split) must see those too.
    if getattr(obj, "blob", None) is not None:
        return obj.blob
    with open(obj.src.path, "rb", buffering=0) as f:
        f.seek(obj.src_offset)
        return f.read(obj.bytes)


def _blob_object(object_id: str, shape, fmt: str, layout: str, payload: bytes) -> Obj:
    return Obj(id=object_id, kind="tensor", shape=list(shape), fmt=fmt, layout=layout,
               src=None, src_offset=0, bytes=len(payload), blob=payload)


def _bf16_matrix_object(object_id: str, values) -> Obj:
    values = np.ascontiguousarray(values, dtype=np.float32)
    return _blob_object(object_id, values.shape, "bf16", "contiguous_le_v1", bf16_round(values))


def _q8_codes_scales(obj: Obj):
    """Decode a GGML Q8_0 tensor into its int8 code bytes and raw fp16 scale words."""
    rows, cols = int(obj.shape[0]), int(obj.shape[1])
    if cols % 32:
        raise ValueError(f"{obj.id}: width {cols} is not a multiple of 32")
    groups = cols // 32
    raw = _raw_range(obj)
    if len(raw) != rows * groups * 34:
        raise IOError(f"short read for {obj.id}")
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(rows * groups, 34)
    return blocks[:, 2:].reshape(rows, cols), blocks[:, :2].reshape(rows, groups * 2)


def _q8_row_split_object(object_id: str, shape, codes, scales) -> Obj:
    base = np.ascontiguousarray(codes).tobytes()
    scale = np.ascontiguousarray(scales).tobytes()
    payload = base + b"\x00" * ((256 - len(base) % 256) % 256) + scale
    return _blob_object(object_id, shape, "q8_g32_fp16", "row_split_k128_v1", payload)


def _mtp_fused_attention(sidecar, bindings: dict, heads: int, head_dim: int) -> Obj:
    """attn_q + attn_k + attn_v -> one q8_g32 parent in the engine's row order
    (query, key, output_gate, value).

    The MTP sidecar's `blk.40.attn_q` is head-interleaved: per head j, rows
    [j*2*d, j*2*d+d) are q and [j*2*d+d, j*2*d+2*d) are the output gate (this is what
    Strata's `tools/mtp_qwen4_rt.py` writes straight into `self_attn.q_proj` and reads as
    q_full [2*head_dim, n_head]).  Unlike the main-model GGUF (whose `attn_q` the text
    conversion cuts into global halves), the draft parent de-interleaves by head before
    the engine's per-head query/gate views.
    """
    q, k, v = (sidecar.pop(name) for name in ("blk.40.attn_q.weight", "blk.40.attn_k.weight",
                                              "blk.40.attn_v.weight"))
    block = 2 * head_dim
    if all(obj.fmt == "ggml_q8_0" for obj in (q, k, v)):
        q_codes, q_scales = _q8_codes_scales(q)
        k_codes, k_scales = _q8_codes_scales(k)
        v_codes, v_scales = _q8_codes_scales(v)
        if q_codes.shape[0] != heads * block:
            raise ValueError(f"blk.40.attn_q has {q_codes.shape[0]} rows, expected {heads * block}")
        q_rows = np.concatenate([q_codes[h * block:h * block + head_dim] for h in range(heads)], axis=0)
        gate_rows = np.concatenate([q_codes[h * block + head_dim:(h + 1) * block]
                                    for h in range(heads)], axis=0)
        q_rows_s = np.concatenate([q_scales[h * block:h * block + head_dim] for h in range(heads)],
                                  axis=0)
        gate_rows_s = np.concatenate([q_scales[h * block + head_dim:(h + 1) * block]
                                      for h in range(heads)], axis=0)
        query_rows = q_rows.shape[0]
        key_rows = k_codes.shape[0]
        value_rows = v_codes.shape[0]
        codes = np.concatenate([q_rows, k_codes, gate_rows, v_codes], axis=0)
        scales = np.concatenate([q_rows_s, k_scales, gate_rows_s, v_scales], axis=0)
    else:
        # A dynamic tier (e.g. UD-Q4_K_M) stores the fused MTP block at Q5_K, which has no Q8_0
        # code plane to copy. The fused attention parent requires q8_g32, so dequantise the three
        # matrices, reorder their rows per head and widen to q8_g32 exactly like the text Q5_K
        # attention projection does in `fuse_attention_projection`.
        q_values = dequant_matrix(q)
        k_values = dequant_matrix(k)
        v_values = dequant_matrix(v)
        if q_values.shape[0] != heads * block:
            raise ValueError(f"blk.40.attn_q has {q_values.shape[0]} rows, expected {heads * block}")
        q_rows = np.concatenate([q_values[h * block:h * block + head_dim] for h in range(heads)], axis=0)
        gate_rows = np.concatenate([q_values[h * block + head_dim:(h + 1) * block]
                                    for h in range(heads)], axis=0)
        values = np.concatenate([q_rows, k_values, gate_rows, v_values], axis=0)
        code_bytes, scale_bytes = encode_q8_g32(values)
        codes = np.frombuffer(code_bytes, dtype=np.int8).reshape(values.shape)
        scales = np.frombuffer(scale_bytes, dtype="<f2").reshape(values.shape[0],
                                                                 values.shape[1] // 32)
        query_rows = q_rows.shape[0]
        key_rows = k_values.shape[0]
        value_rows = v_values.shape[0]
    fused = _q8_row_split_object("mtp.layers.0.attn_qkv.weight", codes.shape, codes, scales)
    h = int(q.shape[1])
    at = 0

    def part(name: str, rows: int) -> None:
        nonlocal at
        bindings[f"mtp/layers/0/attention/{name}"] = {
            "parts": [{"object": fused.id, "range": [at, at + rows * h]}]}
        at += rows * h

    part("query", query_rows)
    part("key", key_rows)
    part("output_gate", query_rows)
    part("value", value_rows)
    return fused


# sidecar tensor -> artifact parameter under mtp/layers/0/ (upstream mtp_qwen4_rt names)
MTP_LAYER_SIDE = {
    "blk.40.attn_q_norm.weight": "attention/query_norm",
    "blk.40.attn_k_norm.weight": "attention/key_norm",
    "blk.40.indexer.q_proj.weight": "attention/index_query",
    "blk.40.indexer.k_proj.weight": "attention/index_key",
    "blk.40.indexer.q_norm.weight": "attention/index_query_norm",
    "blk.40.indexer.k_norm.weight": "attention/index_key_norm",
    "blk.40.hc_attn_norm.weight": "attention_hc/norm",
    "blk.40.hc_ffn_norm.weight": "moe_hc/norm",
    "blk.40.ffn_gate_inp.weight": "moe/router",
    "blk.40.ffn_gate_inp_shexp.weight": "moe/shared_score",
    "blk.40.ffn_gate_shexp.weight": "moe/shared/gate",
    "blk.40.ffn_up_shexp.weight": "moe/shared/up",
    "blk.40.ffn_down_shexp.weight": "moe/shared/down",
    "blk.40.ffn_gate_exps.weight": "moe/experts/gate",
    "blk.40.ffn_up_exps.weight": "moe/experts/up",
    "blk.40.ffn_down_exps.weight": "moe/experts/down",
}

# sidecar -> mtp/ top level (upstream: pre_fc_norm_* / hyper_connection_mixer.*)
MTP_TOP_SIDE = {
    "blk.40.nextn.enorm.weight": ("embedding_norm", "norm"),
    "blk.40.nextn.hnorm.weight": ("hidden_norm", "norm"),
    "blk.40.nextn.hc_head_norm.weight": ("final_hc/norm", "norm"),
    "blk.40.nextn.hc_head_down.weight": ("final_hc/down", "bf16"),
    "blk.40.nextn.hc_head_up.weight": ("final_hc/up", "bf16"),
}


def _mtp_norm_object(obj: Obj, object_id: str) -> Obj:
    """F32 HF gain -> bf16 artifact value in the engine's offset form (gain - 1)."""
    elems = 1
    for dim in obj.shape:
        elems *= dim
    source_bytes = elems * int(getattr(obj, "src_elem", 4) or 4)
    with open(obj.src.path, "rb", buffering=0) as f:
        f.seek(obj.src_offset)
        raw = f.read(source_bytes)
    if len(raw) != source_bytes:
        raise IOError(f"short read for {obj.id}")
    values = np.frombuffer(raw, dtype="<f4").astype(np.float32) - 1.0
    return _blob_object(object_id, list(obj.shape), "bf16", "contiguous_le_v1",
                        bf16_round(values))


def _ggml_from(obj: Obj, object_id: str) -> Obj:
    """The same stored GGML blocks under a new id (a pure rename, bytes untouched)."""
    return Obj(id=object_id, kind="tensor", shape=list(obj.shape), fmt=obj.fmt, layout=obj.layout,
               src=obj.src, src_offset=obj.src_offset, bytes=obj.bytes,
               blob=getattr(obj, "blob", None))


def _q8_0_concat_rows(parts: list, object_id: str) -> Obj:
    """Concatenate Q8_0 rows of several tensors (all the same width) into one Q8_0 parent."""
    rows = 0
    cols = None
    chunks = []
    for obj in parts:
        r, c = int(obj.shape[0]), int(obj.shape[1])
        if cols is None:
            cols = c
        if c != cols:
            raise ValueError(f"{obj.id}: width {c} does not join {cols}")
        raw = obj.blob if obj.blob is not None else _raw_range(obj)
        need = r * (c // 32) * 34
        if len(raw) != need:
            raise IOError(f"{obj.id}: q8_0 row bytes {len(raw)} != {need}")
        chunks.append(raw)
        rows += r
    payload = b"".join(chunks)
    return Obj(id=object_id, kind="tensor", shape=[rows, cols], fmt="ggml_q8_0",
               layout="ggml_block_v1", src=None, src_offset=0, bytes=len(payload), blob=payload)


def _q8_0_split_columns(obj: Obj, first_cols: int, id_left: str, id_right: str):
    """Split a Q8_0 matrix along its columns (block aligned) into two Q8_0 matrices."""
    rows, cols = int(obj.shape[0]), int(obj.shape[1])
    if first_cols % 32 or cols % 32 or not 0 < first_cols < cols:
        raise ValueError(f"{obj.id}: q8_0 column split needs 32-aligned interior columns")
    raw = _raw_range(obj)
    row_bytes = (cols // 32) * 34
    left_bytes = (first_cols // 32) * 34
    if len(raw) != rows * row_bytes:
        raise IOError(f"{obj.id}: q8_0 payload {len(raw)} != {rows * row_bytes}")
    left = bytearray()
    right = bytearray()
    for r in range(rows):
        row = raw[r * row_bytes:(r + 1) * row_bytes]
        left += row[:left_bytes]
        right += row[left_bytes:]
    return (Obj(id=id_left, kind="tensor", shape=[rows, first_cols], fmt="ggml_q8_0",
                layout="ggml_block_v1", src=None, src_offset=0, bytes=len(left), blob=bytes(left)),
            Obj(id=id_right, kind="tensor", shape=[rows, cols - first_cols], fmt="ggml_q8_0",
                layout="ggml_block_v1", src=None, src_offset=0, bytes=len(right),
                blob=bytes(right)))


def _mtp_sidecar_obj(sidecar: dict, name: str) -> Obj:
    obj = sidecar.pop(name, None)
    if obj is None:
        raise ValueError(f"MTP sidecar is missing {name}")
    return obj


# The old UD-Q4_K_XL sidecar stores these matrices at Q8_0.  A dynamic UD-Q4_K_M tier stores the
# same MTP block inside the first *text* shard at Q5_K, which the Qwen4-35B engine cannot load in
# this component (it crashes at the first prefill even with --spec none).  Widen only these eight
# source matrices to Q8_0, the known-good surface; the QKV parent is handled separately above.
MTP_Q8_WIDEN = (
    "blk.40.attn_output.weight", "blk.40.ffn_gate_exps.weight",
    "blk.40.ffn_up_exps.weight", "blk.40.ffn_down_exps.weight",
    "blk.40.ffn_gate_shexp.weight", "blk.40.ffn_up_shexp.weight",
    "blk.40.ffn_down_shexp.weight", "blk.40.nextn.eh_proj.weight",
)


def _mtp_q8_0_from_lowbit(obj: Obj) -> Obj:
    """Widen a Q5_K MTP matrix to GGML Q8_0 blocks, dequantising then re-encoding.

    The storage values are read back at float32 and quantised symmetrically over 32-value groups
    (the same encoder the fused QKV parent uses).  This is an up-widening, not a lossless copy.
    """
    rows, cols = int(obj.shape[0]), int(obj.shape[1])
    if cols % 32:
        raise ValueError(f"{obj.id}: width {cols} is not a multiple of 32")
    groups = cols // 32
    print(f"MTP widen q5_k -> q8_0: {obj.id} {rows}x{cols}", flush=True)
    values = dequant_matrix(obj)
    code_bytes, scale_bytes = encode_q8_g32(values)
    codes = np.frombuffer(code_bytes, dtype=np.int8).reshape(rows, groups, 32)
    scales = np.frombuffer(scale_bytes, dtype="<f2").reshape(rows, groups)
    blocks = np.empty((rows, groups, 34), dtype=np.uint8)
    blocks[:, :, :2] = scales.view(np.uint8).reshape(rows, groups, 2)
    blocks[:, :, 2:] = codes.view(np.uint8)
    blob = np.ascontiguousarray(blocks).tobytes()
    return Obj(id=obj.id, kind="tensor", shape=[rows, cols], fmt="ggml_q8_0",
               layout="ggml_block_v1", src=None, src_offset=0, bytes=len(blob), blob=blob)


def _prepare_mtp_sidecar(sidecar: dict) -> dict:
    """Take only the fused blk.40 draft block from a shard, widening its dynamic Q5_K matrices."""
    sidecar = {name: obj for name, obj in sidecar.items() if name.startswith("blk.40.")}
    for name in MTP_Q8_WIDEN:
        obj = sidecar.get(name)
        if obj is not None and obj.fmt == "ggml_q5_k":
            sidecar[name] = _mtp_q8_0_from_lowbit(obj)
    return sidecar


def build_mtp_component(sidecar_path: str, text_cfg: dict) -> tuple:
    """Sidecar GGUF -> (objects, bindings, config) for the `mtp` component, precision preserved.

    `sidecar_path` may be a dedicated MTP sidecar or a full text shard that carries the fused
    blk.40 block (UD-Q4_K_M's first shard): only blk.40.* becomes this component.  Q8_0 MTP
    matrices keep their bytes; a dynamic tier's Q5_K matrices are widened to Q8_0 (above).

    Per-tensor dtypes follow the sidecar and the upstream terminal/tools/mtp_qwen4_rt.py mapping:
      * Q8_0 stays Q8_0 for the attention Q/K/V/O, the fused attention parent, the routed experts,
        the shared expert and the stem (fc_embedding / fc_hidden, column split of eh_proj);
      * the hyper-connection projections (hc_attn/hc_ffn up/down pairs, hc_head up/down) and the
        router / shared score widen to bf16 exactly as upstream does;
      * the norms keep the sidecar's own values as bf16 (engine representation).
    """
    import gguf as _gguf

    source = Source(sidecar_path, _gguf.GGUFReader(sidecar_path))
    sidecar = {obj.id[len("mtp."):]: obj for obj in collect(source, "mtp")}
    sidecar = _prepare_mtp_sidecar(sidecar)
    h = int(text_cfg["hidden_size"])
    lowrank = int(text_cfg.get("hc_lowrank") or 0)
    streams = int(text_cfg.get("hc_count") or 1)
    width = h * streams
    objs = []
    bindings = {}

    # attention: one fused q8_g32 parent in the text artifact's row order (query, key, gate,
    # value). The engine's fused input projection reads the native plane layout, so the sidecar's
    # Q8_0 blocks are transcoded here exactly like the text artifact's fused attention parents
    # (byte-identical codes and scales, only the plane order changes).
    objs.append(_mtp_fused_attention(sidecar, bindings, int(text_cfg["num_attention_heads"]), int(text_cfg["head_dim"])))

    out = _mtp_sidecar_obj(sidecar, "blk.40.attn_output.weight")
    objs.append(_ggml_from(out, "mtp.layers.0.attn_output.weight"))
    bindings["mtp/layers/0/attention/output"] = {"object": "mtp.layers.0.attn_output.weight"}

    # HC corrections: upstream widens these to bf16 (the sidecar stores them Q8_0)
    for side, prefix in (("attn", "attention_hc"), ("ffn", "moe_hc")):
        obj = _mtp_sidecar_obj(sidecar, f"blk.40.hc_{side}_down_inject.weight")
        values = dequant_matrix(obj)
        rows = int(values.shape[0])
        if rows != lowrank + streams:
            raise ValueError(f"hc_{side}_down_inject: {rows} rows is not lowrank+count")
        pair_id = f"mtp.layers.0.{prefix}_pair.weight"
        objs.append(_bf16_matrix_object(pair_id, values))
        bindings[f"mtp/layers/0/{prefix}/down"] = {
            "parts": [{"object": pair_id, "range": [0, lowrank * width]}]}
        bindings[f"mtp/layers/0/{prefix}/inject"] = {
            "parts": [{"object": pair_id, "range": [lowrank * width, rows * width]}]}
        up = _mtp_sidecar_obj(sidecar, f"blk.40.hc_{side}_up.weight")
        up_id = f"mtp.layers/0.{prefix}_up.weight"
        objs.append(_bf16_matrix_object(up_id, dequant_matrix(up)))
        bindings[f"mtp/layers/0/{prefix}/up"] = {"object": up_id}

    # the remaining per-layer tensors: keep Q8_0 as stored, cast the F32 scale/norm vectors to bf16
    for side_name, target in sorted(MTP_LAYER_SIDE.items()):
        obj = _mtp_sidecar_obj(sidecar, side_name)
        object_id = f"mtp.{target.replace('/', '.')}.weight"
        if obj.fmt == "ggml_q8_0":
            if "exps" in side_name or "shexp" in side_name:
                new = _ggml_from(obj, object_id)
            elif target.endswith("norm"):
                values = np.frombuffer(_raw_range(obj), dtype="<f4").reshape(-1)
                new = _blob_object(object_id, list(obj.shape), "bf16", "contiguous_le_v1",
                                   bf16_round(values))
            else:
                values = dequant_matrix(obj)
                new = _bf16_matrix_object(object_id, values)
        elif obj.fmt == "ggml_bf16":
            new = _ggml_from(obj, object_id)
        elif obj.fmt == "fp32":
            values = np.frombuffer(_raw_range(obj), dtype="<f4").reshape(obj.shape)
            new = _bf16_matrix_object(object_id, values)
        elif obj.fmt == "bf16":
            obj.id = object_id
            new = obj
        else:
            raise ValueError(f"{side_name}: unsupported MTP source format {obj.fmt}")
        objs.append(new)
        bindings[f"mtp/layers/0/{target}"] = {"object": object_id}

    # the draft stem: eh_proj [h, 2h] splits along columns, both halves stay Q8_0
    eh = _mtp_sidecar_obj(sidecar, "blk.40.nextn.eh_proj.weight")
    if int(eh.shape[0]) != h or int(eh.shape[1]) != 2 * h:
        raise ValueError(f"nextn.eh_proj: {eh.shape} is not [h, 2h] for h={h}")
    left, right = _q8_0_split_columns(eh, h, "mtp.fc_embedding.weight", "mtp.fc_hidden.weight")
    objs.append(left)
    objs.append(right)
    bindings["mtp/fc_embedding"] = {"object": left.id}
    bindings["mtp/fc_hidden"] = {"object": right.id}

    # the hc head (mixer after the block) and the two stem norms
    for side_name, (target, kind) in sorted(MTP_TOP_SIDE.items()):
        obj = _mtp_sidecar_obj(sidecar, side_name)
        object_id = f"mtp.{target.replace('/', '.')}.weight"
        if kind == "bf16":
            new = _bf16_matrix_object(object_id, dequant_matrix(obj))
        elif obj.fmt == "bf16":
            obj.id = object_id
            new = obj
        else:
            values = np.frombuffer(_raw_range(obj), dtype="<f4")
            new = _blob_object(object_id, [values.size], "bf16", "contiguous_le_v1",
                               bf16_round(values))
        objs.append(new)
        bindings[f"mtp/{target}"] = {"object": object_id}

    for skipped in ("token_embd.weight", "output.weight"):
        sidecar.pop(skipped, None)
    if sidecar:
        raise ValueError(f"unmapped MTP sidecar tensors: {sorted(sidecar)}")

    config = {"architectures": ["Qwen4ExpMTP"]}
    return objs, bindings, config


def mtp_uses_from_text(text_uses: list, layer: int = 3) -> list:
    """The draft block's permissions are the target's own full-attention layer's, renamed.

    Upstream keeps no separate permission table for Qwen4's draft block: the runtime reuses the
    text block's math, so the roles (and their activation policies) follow the layer the MTP block
    mirrors. Layer 3 is the first indexed-attention layer of Qwen4-35B-A3B.
    """
    prefix = f"text/layers/{layer}/"
    out = []
    for u in text_uses:
        parameter = u["parameter"]
        source = u["input"]
        if not parameter.startswith(prefix) or not source.startswith(prefix):
            continue
        out.append({"parameter": "mtp/layers/0/" + parameter[len(prefix):],
                    "input": "mtp/layers/0/" + source[len(prefix):],
                    "activation_policy": u.get("activation_policy", "A16Only")})
    out += [
        # the draft head writes the target's output head: one cross-component permission
        {"parameter": "text/output_head", "input": "mtp/final_hidden",
         "activation_policy": "A16Only"},
        {"parameter": "mtp/fc_embedding", "input": "mtp/normalized_embedding",
         "activation_policy": "A16Only"},
        {"parameter": "mtp/fc_hidden", "input": "mtp/normalized_hidden",
         "activation_policy": "A16Only"},
        {"parameter": "mtp/final_hc/down", "input": "mtp/final_hc/normalized_streams",
         "activation_policy": "A16Only"},
        {"parameter": "mtp/final_hc/up", "input": "mtp/final_hc/lowrank_activation",
         "activation_policy": "A16Only"},
    ]
    return out



def build_vision_component(objs: list, bindings: dict, uses: list, reader,
                           mmproj_path: str, text_hidden: int) -> dict:
    """Expand an mmproj GGUF into the vision tower's engine parameters.

    The Qwen4-35B-A3B delivery is the only one whose vision companion ships as an mmproj: the
    engine's VisionWeights reads named parameters, not an mmproj blob, so the tower is expanded
    here with the same formats the Qwen3.8/27B artifacts already use (patch Q6, qkv Q4, attention
    output Q5, MLP Q4/Q5, merger Q8, direct tensors BF16) and with the same llama.cpp name
    mapping (v.patch_embd frames stacked along the temporal axis, fused v.blk.N.attn_qkv split
    into query/key/value by row ranges, v.post_ln/mm.0/mm.2 as the merger).  The raw mmproj is
    still embedded as the component resource for provenance and for the fallback preprocessor
    config.
    """
    import gguf as _gguf
    meta = {}
    for key, fld in reader.fields.items():
        if key.startswith("GGUF."):
            continue
        try:
            meta[key] = fld.contents()
        except Exception:  # noqa: BLE001
            continue

    def num(key, default=0):
        try:
            return int(meta.get(key, default))
        except Exception:  # noqa: BLE001
            return default

    depth = num("clip.vision.block_count", 27)
    hidden = num("clip.vision.embedding_length", 1152)
    intermediate = num("clip.vision.feed_forward_length", 4304)
    heads = num("clip.vision.attention.head_count", 16)
    patch = num("clip.vision.patch_size", 16)
    temporal = 2
    merge = num("clip.vision.spatial_merge_size", 2)
    image_size = num("clip.vision.image_size", 768)
    tokens = {t.name: t for t in reader.tensors}

    def read(name):
        t = tokens.get(name)
        if t is None:
            raise ValueError(f"{mmproj_path}: no tensor {name!r}")
        kind = gguf.GGMLQuantizationType(t.tensor_type).name
        ne = [int(x) for x in t.shape]
        shape = tuple(reversed(ne))
        nbytes = int(t.n_bytes)
        with open(mmproj_path, "rb", buffering=0) as f:
            f.seek(int(t.data_offset))
            raw = f.read(nbytes)
        if len(raw) != nbytes:
            raise IOError(f"{mmproj_path}: short read {name}")
        values = decode_float(raw, kind)
        return np.asarray(values, dtype=np.float32).reshape(shape)

    def add(bind_name: str, shape, fmt: str, layout: str, payload: bytes):
        obj = Obj(id="vision." + bind_name.replace("/", ".").replace("_", "."), kind="tensor",
                  shape=[int(x) for x in shape], fmt=fmt, layout=layout, src=None,
                  src_offset=0, bytes=len(payload), blob=payload)
        objs.append(obj)
        return obj.id

    def direct(bind_name: str, values):
        values = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
        oid = add(bind_name, [int(values.size)], "bf16", "contiguous_le_v1",
                  bf16_round(values))
        bindings[bind_name] = {"object": oid}
        return oid

    def matrix(bind_name: str, values, fmt: str):
        values = np.ascontiguousarray(values, dtype=np.float32)
        shape = values.shape
        # row_split_k128_v1 pads the reduction axis to 128 on disk; the encoder wants the padded
        # rectangle (the fc2 widths are 4304, whose last group is partial).
        k_pad = (shape[1] + 127) // 128 * 128
        if k_pad != shape[1]:
            padded = np.zeros((shape[0], k_pad), dtype=np.float32)
            padded[:, :shape[1]] = values
            values = padded
        if fmt == "q4_g64_fp16":
            payload = quantize_q4_row_split(values)
        elif fmt == "q5_g64_fp16":
            payload = quantize_q5_row_split(values)
        elif fmt == "q6_g64_fp16":
            payload = quantize_q6_row_split(values)
        elif fmt == "q8_g32_fp16":
            codes, scales = encode_q8_g32(values)
            payload = join_q8_planes(codes, scales)
        else:
            raise ValueError(f"vision: unknown format {fmt}")
        oid = add(bind_name, shape, fmt, "row_split_k128_v1", payload)
        bindings[bind_name] = {"object": oid}
        return oid

    # ---- patch embedding: llama.cpp stores the temporal frames as separate convs.
    frame_names = [f"v.patch_embd.weight{'' if i == 0 else '.' + str(i)}" for i in range(temporal)]
    frames = [read(name) for name in frame_names]                  # (h, 3, patch, patch)
    stacked = np.stack(frames, axis=2).reshape(hidden, -1)          # (h, 3, temporal, p, p)
    matrix("vision/patch_embedding", stacked, "q6_g64_fp16")
    direct("vision/patch_embedding_bias", read("v.patch_embd.bias"))
    position = read("v.position_embd.weight")
    positions = int(position.shape[0])
    oid = add("vision/position_embedding", position.shape, "bf16", "contiguous_le_v1",
              bf16_round(position.reshape(-1)))
    bindings["vision/position_embedding"] = {"object": oid}

    vision_uses = [{"parameter": "vision/patch_embedding", "input": "vision/patch_input",
                    "activation_policy": "A16Only"}]
    for layer in range(depth):
        p = f"vision/layers/{layer}/"
        g = f"v.blk.{layer}."
        direct(p + "norm1_weight", read(g + "ln1.weight"))
        direct(p + "norm1_bias", read(g + "ln1.bias"))
        direct(p + "norm2_weight", read(g + "ln2.weight"))
        direct(p + "norm2_bias", read(g + "ln2.bias"))

        qkv = read(g + "attn_qkv.weight")                            # (3h, h)
        qkv_id = add(p + "attention/qkv", qkv.shape, "q4_g64_fp16", "row_split_k128_v1",
                     quantize_q4_row_split(np.ascontiguousarray(qkv, dtype=np.float32)))
        qkv_bias = read(g + "attn_qkv.bias").reshape(-1)             # (3h,)
        bias_id = add(p + "attention/qkv_bias", qkv_bias.shape, "bf16", "contiguous_le_v1",
                      bf16_round(qkv_bias))
        for j, role in enumerate(("query", "key", "value")):
            bindings[p + "attention/" + role] = {"parts": [{"object": qkv_id,
                                                            "range": [j * hidden * hidden,
                                                                      (j + 1) * hidden * hidden]}]}
            bindings[p + "attention/" + role + "_bias"] = {"parts": [{"object": bias_id,
                                                                      "range": [j * hidden,
                                                                                (j + 1) * hidden]}]}
            vision_uses.append({"parameter": p + "attention/" + role,
                                "input": p + "attention_input",
                                "activation_policy": "A16Only"})
        matrix(p + "attention/output", read(g + "attn_out.weight"), "q5_g64_fp16")
        direct(p + "attention/output_bias", read(g + "attn_out.bias"))
        vision_uses.append({"parameter": p + "attention/output",
                            "input": p + "attention_output", "activation_policy": "A16Only"})
        matrix(p + "mlp/fc1", read(g + "ffn_up.weight"), "q4_g64_fp16")
        direct(p + "mlp/fc1_bias", read(g + "ffn_up.bias"))
        matrix(p + "mlp/fc2", read(g + "ffn_down.weight"), "q5_g64_fp16")
        direct(p + "mlp/fc2_bias", read(g + "ffn_down.bias"))
        vision_uses.append({"parameter": p + "mlp/fc1", "input": p + "mlp_input",
                            "activation_policy": "A16Only"})
        vision_uses.append({"parameter": p + "mlp/fc2", "input": p + "mlp_activation",
                            "activation_policy": "A16Only"})

    merger = hidden * merge * merge
    direct("vision/merger/norm_weight", read("v.post_ln.weight"))
    direct("vision/merger/norm_bias", read("v.post_ln.bias"))
    matrix("vision/merger/fc1", read("mm.0.weight"), "q8_g32_fp16")
    direct("vision/merger/fc1_bias", read("mm.0.bias"))
    matrix("vision/merger/fc2", read("mm.2.weight"), "q8_g32_fp16")
    direct("vision/merger/fc2_bias", read("mm.2.bias"))
    vision_uses.append({"parameter": "vision/merger/fc1", "input": "vision/merger/input",
                        "activation_policy": "A16Only"})
    vision_uses.append({"parameter": "vision/merger/fc2", "input": "vision/merger/activation",
                        "activation_policy": "A16Only"})

    cfg = {
        "model_type": "qwen4_vision",
        "depth": depth,
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "num_heads": heads,
        "patch_size": patch,
        "temporal_patch_size": temporal,
        "spatial_merge_size": merge,
        "num_position_embeddings": positions,
        "in_channels": 3,
        "out_hidden_size": text_hidden,
        "projector_type": str(meta.get("clip.projector_type", "qwen3vl_merger")),
        "use_gelu": bool(meta.get("clip.use_gelu", True)),
        "image_size": image_size,
        "norm_eps": float(meta.get("clip.vision.attention.layer_norm_epsilon", 1e-6)),
        "dual_patch_embedding": True,
        "clip_metadata": {k: v for k, v in meta.items() if isinstance(v, (int, float, bool))},
    }
    uses.extend(vision_uses)
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser(description="Qwen4Exp GGUF -> NInfer v3")
    ap.add_argument("--text", nargs="+")
    ap.add_argument("--dflash2", nargs="*", default=[])
    ap.add_argument("--mtp", nargs="*", default=[])
    ap.add_argument("--out")
    ap.add_argument("--shard-gb", type=int, default=30)
    ap.add_argument("--config-from", default="",
                    help="artifact to copy the text component config from (same model)")
    ap.add_argument("--token-embedding-from", default="",
                    help="artifact to copy the text token-embedding table from (same-model "
                         "fallback; required when the GGUF table's encoding hits a loader bug, "
                         "e.g. UD-Q4_K_M's Q5_K token_embd, whose known-good form is the "
                         "q4native IQ4_NL table)")
    ap.add_argument("--draft-config-from", default="",
                    help="artifact to copy each draft component's config from (same model); without "
                         "it a draft carries only its architecture name, which the loader refuses "
                         "(the draft config is what says how many layers/heads the draft has)")
    ap.add_argument("--resources-from", default="",
                    help="artifact to copy component resources (tokenizer/templates/PLE) from")
    ap.add_argument("--uses-from", default="",
                    help="artifact to copy the uses table from (same model)")
    ap.add_argument("--copy-components-from", default="",
                    help="reference artifact whose non-text components (vision/mtp/dflash2) are "
                         "carried by exact payload copy; pair with --resources-from <same artifact>")
    ap.add_argument("--copy-components", default="",
                    help="comma-separated non-text components to copy (default: all in the reference)")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--shared-from", default="",
                    help="replace the shared expert with another artifact's higher-precision copy")
    ap.add_argument("--requant-one", default="", help=argparse.SUPPRESS)
    ap.add_argument("--requant-gguf", default="", help=argparse.SUPPRESS)
    ap.add_argument("--requant-target", default="", help=argparse.SUPPRESS)
    ap.add_argument("--requant-out", default="", help=argparse.SUPPRESS)
    ap.add_argument("--mtp-sidecar", default="",
                    help="Qwen4 MTP sidecar GGUF (blk.40 + nextn.*): pack it as the mtp component")
    ap.add_argument("--dflash2-pack", default="",
                    help="DF2P v1 pack (0.1.78 dflash2_pack.py): embed it as the dflash2 component")
    ap.add_argument("--dflash2-config", default="",
                    help="the DFlash2 checkpoint config.json that accompanies --dflash2-pack")
    ap.add_argument("--vision-mmproj", default="",
                    help="Qwen4 vision mmproj GGUF: embed it byte-exactly as the vision component")
    ap.add_argument("--native-experts", action="store_true",
                    help="re-encode the routed experts from GGML blocks to q4_g64/q5_g64 "
                         "row_split_k128_v1 (the decode MoE fast path)")
    ap.add_argument("--no-proposal", action="store_true",
                    help="do not add the full-vocabulary Q4 proposal head (default: add it when "
                         "mtp/dflash2 is present; --proposal-head optimized selects it)")
    args = ap.parse_args()

    if args.requant_one:
        return requant_worker(args)

    if not args.text or not args.out:
        ap.error("--text and --out are required")

    if not args.uses_from:
        print("warning: no --uses-from artifact: this output declares no uses table and the "
              "loader refuses it with 'missing Use <module>@<input>'; pass the same-model "
              "artifact this file replaces (v17 was first written without it and failed to load)")

    sources = {}

    def source(path: str) -> Source:
        if path not in sources:
            sources[path] = Source(path, gguf.GGUFReader(path))
        return sources[path]

    text_objs = []
    for path in args.text:
        text_objs += collect(source(path), "text")
    if args.config_from:
        text_cfg = load_component_config(args.config_from)
    else:
        text_cfg = text_config(read_metadata(source(args.text[0])))
    # The embedding is the authority on the vocabulary: a GGUF's token array can carry padding rows
    # the model does not embed, and an artifact whose vocab disagrees with token_embd will not load.
    for obj in text_objs:
        if obj.id == "text.token_embd.weight" and len(getattr(obj, "shape", [])) == 2:
            # GGML ne is column-major and collect() already reverses it: shape is (vocab, hidden),
            # so the vocabulary is the FIRST extent. Taking shape[1] silently wrote the hidden width
            # (2048) into vocab_size, which no loader would have caught until the head profile check.
            rows = int(obj.shape[0])
            if int(text_cfg.get("vocab_size") or 0) != rows:
                print(f"vocab_size {text_cfg.get('vocab_size')} -> {rows} (from token_embd)")
                text_cfg["vocab_size"] = rows
            break
    # The PLE row count is a tensor fact: collect() reverses GGML ne, so the shape is (rows, width).
    # `ple_shard_shape` records one shard of `split_ngram_parts`, and the parser multiplies them back
    # into the table's row count (PleConfig::table_rows()).
    for obj in text_objs:
        if obj.id == "text.per_layer_token_embd.weight" and len(getattr(obj, "shape", [])) == 2:
            rows, width = int(obj.shape[0]), int(obj.shape[1])
            parts = int(text_cfg.get("split_ngram_parts") or 1)
            if rows % parts:
                raise SystemExit("PLE rows %d do not split into %d parts" % (rows, parts))
            text_cfg["ple_shard_shape"] = [rows // parts, width]
            if int(text_cfg.get("ple_embed_dim") or 0) != width * 16:
                raise SystemExit("PLE width %d x 16 is not ple_embed_dim %d"
                                 % (width, int(text_cfg.get("ple_embed_dim") or 0)))
            print(f"ple table: {rows} rows x {width}, {parts} parts -> shard {text_cfg['ple_shard_shape']}")
            break
    MERGED_EXTRA.clear()
    MERGED_EXTRA.update(plan_gdn_fusions(text_cfg))
    text_objs, bindings = expand_text(text_objs, text_cfg.get("layer_types", []),
                                      int((text_cfg.get("ple") or {}).get("layer_ids", [1])[0]))
    if args.token_embedding_from:
        ref_obj, blob = load_artifact_tensor(args.token_embedding_from, "text.token_embd.weight")
        current = next((obj for obj in text_objs if obj.id == "text.token_embd.weight"), None)
        if current is None:
            raise SystemExit("--token-embedding-from: this conversion has no text.token_embd.weight")
        if list(ref_obj["shape"]) != list(current.shape):
            raise SystemExit(f"--token-embedding-from: shape {ref_obj['shape']} != "
                             f"{list(current.shape)} for text.token_embd.weight")
        shared = Obj(id=current.id, kind="tensor", shape=list(current.shape),
                     fmt=ref_obj["format"], layout=ref_obj["layout"], src=None, src_offset=0,
                     bytes=len(blob), blob=blob)
        text_objs = [shared if obj.id == current.id else obj for obj in text_objs]
        print(f"token embedding copied from {args.token_embedding_from}: "
              f"{shared.fmt} {shared.shape} ({len(blob) / 2**20:.1f} MiB)", flush=True)
    mtp_objs = []
    mtp_config = None
    mtp_uses = []
    if args.mtp_sidecar:
        mtp_objs, mtp_bindings, mtp_config = build_mtp_component(args.mtp_sidecar, text_cfg)
        bindings.update(mtp_bindings)
        text_uses_for_mtp = load_uses(args.uses_from) if args.uses_from else []
        mtp_uses = mtp_uses_from_text(text_uses_for_mtp, 3)
    text_objs, bindings = merge_stacked_pairs(text_objs, bindings)
    # The head has to be the row-split q5 profile `linear_topk` implements (see reencode_text_head).
    # The dequantised head values are kept for the optional Q4 proposal head built below.
    keep_head_values = (not args.no_proposal and
                        bool(args.mtp or args.dflash2 or args.mtp_sidecar or args.dflash2_pack))
    text_objs, head_values = reencode_text_head(text_objs, keep_values=keep_head_values)
    # The dequantised head is a float32 [vocab, hidden] array (~2.5 GiB for Qwen4Exp). It is only
    # read again to build the optional Q4 proposal head when a draft component is present. Release
    # it before the long expert requant/copy when this conversion has no draft, so the main process
    # does not keep a multi-GiB array pinned while the host is RAM-tight.
    if not (not args.no_proposal and
            (args.mtp or args.dflash2 or args.mtp_sidecar or args.dflash2_pack)):
        head_values = None
    # After the merge, so the a|b control parent is permuted as one 96-row object rather than as two
    # halves that the merge would then copy verbatim.
    apply_gdn_tiling(text_objs, text_cfg, text_cfg.get("layer_types", []))
    if args.shared_from:
        print(f"shared expert replaced: {override_shared_expert(text_objs, args.shared_from)} matrices")
    # Last, so every transform above still reads its GGUF source: only then is an encoding the engine
    # cannot name replaced by the equivalent one it can.
    text_objs = reencode_routers(text_objs)
    text_objs, moved = reencode_unsupported(text_objs)
    if args.native_experts:
        text_objs, native_counts = requant_native_experts(text_objs, args.out)
        print("native experts: " + ", ".join(f"{k} x{v}" for k, v in sorted(native_counts.items())))
    text_objs, bindings, fused_attn, separate_attn = fuse_attention_projection(text_objs, bindings, int(text_cfg["num_attention_heads"]), int(text_cfg["head_dim"]))
    if fused_attn:
        print(f"fused attention projections: {fused_attn} layers")
    if separate_attn:
        print(f"attention projections kept separate: {separate_attn} layers (geometry outside the "
              "engine's fused forms)")
    if moved:
        print("re-encoded for the engine: " + ", ".join(f"{k} x{v}" for k, v in sorted(moved.items())))
    objs = list(text_objs) + mtp_objs
    components = {"text": {"config": text_cfg}}
    if args.mtp_sidecar:
        components["mtp"] = {"config": mtp_config, "target": "text"}
    copied_uses_needed = False
    if args.copy_components_from:
        copied_components, copied_bindings, copied_objects = load_reference_components(
            args.copy_components_from, args.copy_components)
        overlap = sorted(set(copied_components) & set(components))
        if overlap:
            raise ValueError(f"--copy-components-from duplicates components {overlap}")
        components.update(copied_components)
        bindings.update(copied_bindings)
        objs += copied_objects
        copied_uses_needed = True
        print(f"copied components from reference: {', '.join(sorted(copied_components))} "
              f"({len(copied_objects)} objects, {len(copied_bindings)} bindings)")
    vision_uses = []
    if args.vision_mmproj:
        import gguf as _gguf
        _reader = _gguf.GGUFReader(args.vision_mmproj)
        _vision_cfg = build_vision_component(objs, bindings, vision_uses, _reader,
                                             args.vision_mmproj, int(text_cfg["hidden_size"]))
        with open(args.vision_mmproj, "rb") as vf:
            vision_bytes = vf.read()
        vid = "resource/vision/mmproj"
        objs.append(Obj(id=vid, kind="resource", shape=None, fmt=None, layout=None,
                        src=None, src_offset=0, bytes=len(vision_bytes), blob=vision_bytes))
        components["vision"] = {"config": _vision_cfg, "target": "text",
                                "resources": {"mmproj": vid}}
        print(f"expanded vision tower: {_vision_cfg['depth']} layers, hidden "
              f"{_vision_cfg['hidden_size']}, {len(vision_uses)} uses, "
              f"{len(vision_bytes)/2**20:.1f} MiB mmproj resource")
    if args.dflash2_pack:
        with open(args.dflash2_pack, "rb") as pf:
            pack_bytes = pf.read()
        if pack_bytes[:4] != b"DF2P":
            raise ValueError(f"{args.dflash2_pack}: not a DF2P pack")
        pack_cfg = {}
        index_len = int.from_bytes(pack_bytes[8:12], "little")
        for line in pack_bytes[12:12 + index_len].decode("utf-8", "replace").splitlines():
            fields = line.split()
            if len(fields) >= 3 and fields[0] == "cfg":
                pack_cfg[fields[1]] = " ".join(fields[2:])
        checkpoint_cfg = {}
        if args.dflash2_config:
            with open(args.dflash2_config, "r", encoding="utf-8") as cf:
                checkpoint_cfg = json.load(cf)
        rid = "resource/dflash2/pack"
        objs.append(Obj(id=rid, kind="resource", shape=None, fmt=None, layout=None,
                        src=None, src_offset=0, bytes=len(pack_bytes), blob=pack_bytes))
        checkpoint_cfg["pack_config"] = pack_cfg
        components["dflash2"] = {"config": checkpoint_cfg, "target": "text",
                                 "resources": {"pack": rid}}
        print(f"embedded DFlash2 pack: {len(pack_bytes)/2**20:.1f} MiB, cfg {sorted(pack_cfg)}")
    for flag, comp, arc in (("dflash2", "dflash2", "Qwen3_8DFlash2"),
                            ("mtp", "mtp", "Qwen3_5MTP")):
        for i, path in enumerate(getattr(args, flag)):
            name = comp if i == 0 else f"{comp}{i}"
            part = collect(source(path), name)
            if comp == "dflash2":
                # The draft's own conv kernels are fp32 in GGUF while the loader's `direct()` asks
                # for bf16 - the reference artifact stores bf16, and a copied fp32 payload is refused
                # at bind time ("representation does not match its mathematical value type"). Author
                # the bf16 payload here instead of copying the source bytes.
                part = bf16_draft_conv_bases(part)
                part, draft_bindings = expand_dflash(part, name)
                bindings.update(draft_bindings)
            objs += part
            config = {"architectures": [arc]}
            if args.draft_config_from:
                config = load_component_config(args.draft_config_from, name)
            components[name] = {"config": config, "target": "text"}
    # Full-vocabulary Q4 proposal head (optional at load time: `--proposal-head optimized` reads it,
    # the default `full` leaves it unloaded). Added when a draft head is present, matching upstream's
    # --proposal recipe for Qwen4; the head is [vocab, hidden] q4_g64/A16Only with MSE scales.
    proposal_objs = []
    proposal_uses = []
    if (not args.no_proposal and head_values is not None
            and any(c in components for c in ("mtp", "dflash2"))):
        proposal_objs, proposal_uses = build_proposal_head(head_values, components, bindings)
        objs += proposal_objs
        print(f"proposal head: {proposal_objs[0].shape} q4_g64 A16Only, "
              f"{proposal_objs[0].bytes/2**20:.1f} MiB, uses "
              f"{', '.join(u['input'] for u in proposal_uses)}")
    # Resources: from the same model's artifact when one exists, otherwise synthesised from the GGUF
    # (an artifact without them cannot be loaded at all).
    synthesised = {} if args.resources_from else build_resources(read_metadata(source(args.text[0])), text_cfg)
    for name, blob in synthesised.items():
        rid = f"resource/text/{name}"
        objs.append(Obj(id=rid, kind="resource", shape=None, fmt=None, layout=None,
                        src=None, src_offset=0, bytes=len(blob), blob=blob))
        components["text"].setdefault("resources", {})[name] = rid
    if synthesised:
        print(f"synthesised resources: {', '.join(sorted(synthesised))}")
    if args.resources_from:
        # Only add missing resource names: resources already installed from this run's own sources
        # (vision mmproj, dflash2 pack) must survive the reference copy. A copied component's
        # resources map is a placeholder whose objects were not copied, so an existing mapping is
        # kept only when the object it names is actually part of this artifact.
        installed = {o.id for o in objs if o.kind == "resource"}
        for comp, mapping in load_resources(args.resources_from).items():
            if comp not in components:
                continue
            resources = components[comp].setdefault("resources", {})
            for name, o in mapping.items():
                if name in resources and resources[name] in installed:
                    continue
                resources[name] = o.id
                objs.append(o)

    if not objs:
        print("no tensors collected", file=sys.stderr)
        return 2

    shards, payload_bytes = plan(objs, args.shard_gb << 30)
    entry_name = os.path.basename(args.out)
    files = []
    volumes = []
    for i, (base, shard) in enumerate(shards):
        # Declared size spans up to the last object's end, alignment gap included: the reader checks
        # object ranges against this total, and a sum of object bytes is short by the gaps.
        end = shard[-1].offset + shard[-1].bytes
        files.append({"path": None if i == 0 else f"{entry_name}.part-{i:04d}",
                      "payload_bytes": end - base})
        volumes.append((base, shard, end - base))

    artifact_id = uuid.uuid4().bytes
    reference_uses = load_uses(args.uses_from) if args.uses_from else []
    if not copied_uses_needed:
        # A text-only artifact must not claim the reference's optional draft/vision uses.
        reference_uses = [u for u in reference_uses
                          if u["parameter"].split("/")[0] == "text"
                          and u["input"].split("/")[0] == "text"]
    directory = {
        "components": components,
        "objects": [describe(o) for o in objs],
        "bindings": bindings,
        "uses": complete_uses(
            filter_uses(
                reference_uses + mtp_uses + vision_uses + proposal_uses,
                components, set(bindings)),
            bindings)
        if (args.uses_from or args.mtp_sidecar or args.vision_mmproj or proposal_uses
            or copied_uses_needed) else [],
        "files": files,
        "metadata": {"name": str(read_metadata(source(args.text[0])).get("general.name", "Qwen3.8-Flash-Next")),
                     "source": "gguf", "payload_bytes": payload_bytes},
        "provenance": {
            "converter": "tools/qwen4exp/convert_gguf_to_ninfer.py",
            "note": "GGML encodings preserved verbatim: format=ggml_<type>, layout=ggml_block_v1",
            **({"proposal_head": "full-vocabulary q4_g64_fp16 A16Only (1D FP16 MSE scales)"}
               if proposal_uses else {}),
            "sources": [{"path": p, "bytes": os.path.getsize(p)} for p in sources],
        },
    }
    blob = json.dumps(directory, ensure_ascii=False, separators=(",", ":")).encode()
    payload_start = align_up(HEADER + len(blob), ENTRY_ALIGN)

    out_dir = os.path.dirname(os.path.abspath(args.out)) or "."
    os.makedirs(out_dir, exist_ok=True)
    part_paths = [args.out] + [os.path.join(out_dir, f["path"]) for f in files[1:]]

    # The part_index in each continuation header is its files[] index.
    for index, (base, shard, final_size) in enumerate(volumes):
        write_shard(part_paths[index], shard, base, final_size, index, artifact_id,
                    payload_start if index == 0 else 0, blob if index == 0 else b"")

    total = sum(os.path.getsize(p) for p in part_paths)
    print(f"wrote {args.out}")
    print(f"  objects={len(objs)} payload={payload_bytes/2**30:.2f} GiB files={len(part_paths)} total={total/2**30:.2f} GiB")
    for o in objs[:3]:
        print(f"  {o.id}: {o.fmt} {o.shape} {o.bytes/2**20:.1f} MiB")

    if args.verify:
        bad = checked = skipped = 0
        # Objects the writer transformed (bf16 casts, conv transpose, folded norms) do not round-trip
        # to a simple byte copy of the source, and their on-disk bytes are produced by that transform;
        # the sampler reports them separately instead of pretending the copy check covers them.
        plain = [o for o in objs if not (o.transpose or o.f32_to_bf16 or o.f16_to_bf16
                                        or o.minus_one or o.row_map is not None
                                        or o.blob is not None)]
        skipped = len(objs) - len(plain)
        # The merged parents (gdn control, ple key|value, hc down|inject) are the objects this tool
        # authors rather than copies, so every one of them is checked, not just the periodic sample:
        # their byte order is a convention the engine depends on and nothing else verifies it.
        merged = [o for o in plain if o.segments]
        stride = max(1, len(plain) // 24)
        sample = merged + [o for i, o in enumerate(plain) if i % stride == 0 and not o.segments]
        # Locate objects through the same allocation the writer used. Deriving the volume from the
        # JSON payload spans re-derives a boundary the writer already decided, and the two disagree
        # for the object that starts exactly at a volume edge.
        placement = {}
        for vol, (base, shard, _size) in enumerate(volumes):
            for obj in shard:
                placement[obj.id] = (vol, base)
        for obj in sample:
            vol, base = placement[obj.id]
            start = payload_start if vol == 0 else ENTRY_ALIGN
            with open(part_paths[vol], "rb") as f:
                f.seek(start + (obj.offset - base))
                h = hashlib.sha256()
                left = obj.bytes
                while left:
                    chunk = f.read(min(COPY_CHUNK, left))
                    if not chunk:
                        break
                    h.update(chunk)
                    left -= len(chunk)
            checked += 1
            if h.hexdigest() != obj.sha256:
                bad += 1
                print(f"  MISMATCH {obj.id}", file=sys.stderr)
        # The folded gammas are the only objects whose value is rewritten rather than copied, so
        # every one of them is recomputed from its source and compared with the volume. A gain that
        # keeps its `1 +` is invisible in the shapes and fatal to every layer that consumes it.
        folded = [o for o in objs if o.minus_one]
        for obj in folded:
            src_len = obj.shape[0] * obj.src_elem
            with open(obj.src.path, "rb", buffering=0) as sf:
                sf.seek(obj.src_offset)
                raw = sf.read(src_len)
            expected = bf16_round(decode_float(raw, obj.src_type) - 1.0)
            vol, base = placement[obj.id]
            start = payload_start if vol == 0 else ENTRY_ALIGN
            with open(part_paths[vol], "rb") as f:
                f.seek(start + (obj.offset - base))
                got = f.read(len(expected))
            checked += 1
            if got != expected:
                bad += 1
                print(f"  MISMATCH {obj.id} (folded norm)", file=sys.stderr)
        # The GDN tiling rows are recomputed from the source and compared with the volume: the
        # permutation is invisible in the shapes and fatal to every linear-attention layer, so it gets
        # a content check, not just the placement the sampler checks.
        tiled = [o for o in objs if o.row_map is not None]
        for obj in tiled:
            expected = permuted_rows(obj)
            vol, base = placement[obj.id]
            start = payload_start if vol == 0 else ENTRY_ALIGN
            with open(part_paths[vol], "rb") as f:
                f.seek(start + (obj.offset - base))
                got = f.read(len(expected))
            checked += 1
            if got != expected:
                bad += 1
                print(f"  MISMATCH {obj.id} (row permutation)", file=sys.stderr)
        authored = len([o for o in objs if o.blob is not None])
        print(f"verify: {checked} sampled objects ({len(folded)} folded norms, {len(tiled)} row "
              f"permutations), {bad} mismatched, {skipped} transformed objects not sampled "
              f"({authored} authored payloads)")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
