"""Unit coverage for the qwen4exp GGUF->NInfer script's dynamic-tier fixes.

The full converter needs real multi-GiB shards; these tests build tiny tensors instead and cover the
pure pieces changed for UD-Q4_K_M: the IQ4_XS expert block table, Q5_K MTP widening/deinterleaving,
the fused-shard sidecar filter, and the v3 reference-tensor reader used by --token-embedding-from.
"""

from __future__ import annotations

import json
import os
import struct

import numpy as np
import pytest

pytest.importorskip("gguf")
import gguf  # noqa: E402
import gguf.quants as ggml_quants  # noqa: E402

# The script imports gguf when loaded; keep this independent of the developer checkout default.
os.environ.setdefault("NINFER_GGUF_PY", "-")
from tools.qwen4exp import convert_gguf_to_ninfer as convert  # noqa: E402

WIDTH = 256  # one Q5_K block per row


def _q5_k_block(scale: float) -> bytes:
    """A valid Q5_K block whose 256 dequantised values all equal `scale`."""
    block = bytearray(176)
    block[0:2] = np.float16(scale).tobytes()       # d
    block[2:4] = np.float16(0.0).tobytes()         # min
    # j<4: scale=q[j], min=q[j+4]; j>=4: scale=q[j+4], min=q[j].  All eight sub-blocks get
    # scale=1/min=0.
    block[4:16] = bytes([1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1])
    block[48:176] = bytes([1]) * 128              # low nibbles 1, high nibbles 0, qh 0
    return bytes(block)


def _q5_k_obj(tmp_path, object_id: str, row_values) -> object:
    raw = b"".join(_q5_k_block(float(v)) for v in row_values)
    path = tmp_path / (object_id.replace(".", "_") + ".raw")
    path.write_bytes(raw)
    return convert.Obj(id=object_id, kind="tensor", shape=[len(row_values), WIDTH],
                       fmt="ggml_q5_k", layout="ggml_block_v1", src=convert.Source(str(path), None),
                       src_offset=0, bytes=len(raw), src_type="Q5_K", src_elem=2)


def test_iq4_xs_expert_blocks_are_supported(tmp_path):
    assert convert._EXPERT_BLOCKS["IQ4_XS"] == (136, 256)
    rows, cols = 8, WIDTH
    raw = b"\x00" * (rows * (cols // 256) * 136)
    path = tmp_path / "iq4xs.raw"
    path.write_bytes(raw)
    obj = convert.Obj(id="text.blk.0.ffn_gate_exps.weight", kind="tensor", shape=[rows, cols],
                      fmt="ggml_iq4_xs", layout="ggml_block_v1",
                      src=convert.Source(str(path), None), src_offset=0, bytes=len(raw),
                      src_type="IQ4_XS", src_elem=2)
    payload = convert.requant_object_streaming(obj, "q4_g64_fp16")
    assert len(payload) == convert._row_split_planes("q4_g64_fp16", rows, cols)["payload"]


def test_q5_k_mtp_matrix_widens_to_q8_0_blocks(tmp_path):
    obj = _q5_k_obj(tmp_path, "mtp.blk.40.attn_output.weight", [1.0, 2.0, 3.0])
    wide = convert._mtp_q8_0_from_lowbit(obj)
    assert wide.fmt == "ggml_q8_0" and wide.shape == [3, WIDTH]
    assert wide.bytes == 3 * (WIDTH // 32) * 34
    # Blob-carrying objects must survive the rename and size helpers used after widening.
    assert convert._raw_range(wide) == wide.blob
    assert convert._ggml_from(wide, "renamed").blob == wide.blob
    blocks = np.frombuffer(wide.blob, dtype=np.uint8).reshape(3, (WIDTH // 32) * 34)
    values = ggml_quants.dequantize(blocks, gguf.GGMLQuantizationType.Q8_0)
    np.testing.assert_allclose(values[:, 0], [1.0, 2.0, 3.0], atol=0.01)


def test_prepare_mtp_sidecar_filters_full_shard_and_widens_q5k(tmp_path):
    wanted = _q5_k_obj(tmp_path, "blk.40.attn_output.weight", [1.0, 2.0])
    unrelated = _q5_k_obj(tmp_path, "blk.39.attn_output.weight", [3.0, 4.0])
    prepared = convert._prepare_mtp_sidecar({
        "blk.40.attn_output.weight": wanted,
        "blk.39.attn_output.weight": unrelated,
    })
    assert list(prepared) == ["blk.40.attn_output.weight"]
    assert prepared["blk.40.attn_output.weight"].fmt == "ggml_q8_0"


def test_mtp_q5k_qkv_is_deinterleaved_and_widened(tmp_path):
    heads, head_dim = 2, 2
    block = 2 * head_dim
    q_rows = heads * block
    q_values = list(range(1, q_rows + 1))           # rows 1..8
    k_values = list(range(11, 11 + heads * head_dim))   # 11..14
    v_values = list(range(21, 21 + heads * head_dim))   # 21..24
    q_obj = _q5_k_obj(tmp_path, "blk.40.attn_q.weight", q_values)
    k_obj = _q5_k_obj(tmp_path, "blk.40.attn_k.weight", k_values)
    v_obj = _q5_k_obj(tmp_path, "blk.40.attn_v.weight", v_values)
    q_matrix, k_matrix, v_matrix = (convert.dequant_matrix(o) for o in (q_obj, k_obj, v_obj))
    sidecar = {"blk.40.attn_q.weight": q_obj, "blk.40.attn_k.weight": k_obj,
               "blk.40.attn_v.weight": v_obj}
    bindings = {}
    fused = convert._mtp_fused_attention(sidecar, bindings, heads, head_dim)
    assert fused.fmt == "q8_g32_fp16" and fused.shape == [q_rows + 2 * heads * head_dim, WIDTH]
    # Engine order: query head-major, key, gate head-major, value.
    expected = np.concatenate([
        np.concatenate([q_matrix[h * block:h * block + head_dim] for h in range(heads)]),
        k_matrix,
        np.concatenate([q_matrix[h * block + head_dim:(h + 1) * block] for h in range(heads)]),
        v_matrix,
    ], axis=0)
    expected_codes, expected_scales = convert.encode_q8_g32(expected)
    codes, scales = convert.split_q8_planes(fused.blob, fused.shape[0], WIDTH)
    assert codes == expected_codes
    assert scales == expected_scales
    assert bindings["mtp/layers/0/attention/query"]["parts"][0]["object"] == fused.id


def test_separate_attention_qgate_parent_rows_are_deinterleaved(tmp_path):
    """Flash-Next's geometry misses FUSED_ATTENTION_GEOMETRIES: its single attn_q parent must still
    become [query head-major | gate head-major], because expand_text binds the two global halves."""
    heads, head_dim = 2, 2
    block = 2 * head_dim
    q_values = list(range(1, heads * block + 1))  # 8 interleaved rows
    q_obj = _q5_k_obj(tmp_path, "text.blk.3.attn_q.weight", q_values)
    k_obj = _q5_k_obj(tmp_path, "text.blk.3.attn_k.weight", [11, 12, 13, 14])
    v_obj = _q5_k_obj(tmp_path, "text.blk.3.attn_v.weight", [21, 22, 23, 24])
    bindings = {
        "text/layers/3/attention/query": {
            "parts": [{"object": q_obj.id, "range": [0, 4 * WIDTH]}]},
        "text/layers/3/attention/output_gate": {
            "parts": [{"object": q_obj.id, "range": [4 * WIDTH, 8 * WIDTH]}]},
    }
    objs, patched, fused, separate = convert.fuse_attention_projection(
        [q_obj, k_obj, v_obj], bindings, heads, head_dim)
    assert fused == 0 and separate == 1
    assert patched == bindings
    q_out = next(o for o in objs if o.id == q_obj.id)
    assert q_out.row_map == [0, 1, 4, 5, 2, 3, 6, 7]
    raw = q_out.blob if q_out.blob is not None else convert.read_source_at(
        q_out, q_out.src_offset, q_out.bytes)
    row_bytes = q_out.bytes // 8
    ordered = b"".join(raw[i * row_bytes:(i + 1) * row_bytes]
                       for i in q_out.row_map)
    assert ordered == convert.permuted_rows(q_out)


def test_load_artifact_tensor_reads_v3_reference(tmp_path):
    payload = bytes([1, 2, 3, 4])
    directory = {
        "files": [{"path": None, "payload_bytes": len(payload)}],
        "objects": [{"id": "text.token_embd.weight", "kind": "tensor", "shape": [2, 2],
                     "format": "bf16", "layout": "contiguous_le_v1", "offset": 0, "bytes": 4}],
    }
    blob = json.dumps(directory, separators=(",", ":")).encode()
    header = convert.ENTRY_MAGIC + struct.pack("<Q", len(blob)) + b"\x00" * 16 + blob
    padded = header + b"\x00" * (convert.ENTRY_ALIGN - len(header) % convert.ENTRY_ALIGN)
    artifact = tmp_path / "reference.ninfer"
    artifact.write_bytes(padded + payload)
    obj, data = convert.load_artifact_tensor(str(artifact), "text.token_embd.weight")
    assert obj["format"] == "bf16" and data == payload
    with pytest.raises(ValueError):
        convert.load_artifact_tensor(str(artifact), "text.missing.weight")
