"""Build a derived Qwen4-35B-A3B artifact whose dflash2 component is ninfer tensors.

The shipped artifact carries the upstream DF2P v1 pack as a raw resource (converter
`--dflash2-pack`), while the engine's DFlash2 draft path reads ninfer parameters.  The source
checkpoint is BF16, so re-encoding into the engine's formats costs no precision against the
checkpoint (audit doc §16.3).  This tool:

  * rewrites the directory JSON: keeps every existing object byte-for-byte in place, appends the
    new dflash2 tensor objects after the existing logical payload (so every existing object offset
    stays valid), adds their bindings/uses and keeps the existing dflash2 config;
  * merges the entry + continuation payloads into one entry file and appends the new payload.

q8_g32 (row_split_k128_v1) is used exactly where an op reads a q8 weight: mlp gate_up (linear
swiglu), mlp down and attention output (the dynamic-conv add requires q8 projections).  Everything
else stays BF16, which is the source's own representation.
"""

"""Reproduce: C:\Python314\python.exe tools\convert\repack_dflash2_component.py (stdlib + numpy; ~40 s).\n\nThe four paths below name the local inputs/output and are the only site-specific values.\n"""\n\nimport json
import struct
import sys
import time

import numpy as np

ENTRY = r"R:\model\qwen4_35b_a3b\qwen4_35b_a3b.ninfer"
PART = r"R:\model\qwen4_35b_a3b\qwen4_35b_a3b.ninfer.part-0001"
OUT = r"R:\model\qwen4_35b_a3b\_wtest\qwen4_35b_a3b_df2.ninfer"
SAFE = r"H:\dshworkfiles\Qwen4-35B-A3B-Dflash2\model.safetensors"

ENTRY_MAGIC = b"NINFER\x00\x03"
PART_MAGIC = b"NINPRT\x00\x03"
PAYLOAD_ALIGNMENT = 4096
TENSOR_ALIGNMENT = 256
GROUP = 32
K_ALIGN = 128
QMIN, QMAX = -127, 127
COPY_CHUNK = 64 << 20


def align_up(value, alignment):
    return (value + alignment - 1) // alignment * alignment


def log(msg):
    print(msg, flush=True)


class Safetensors:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_len))
            self.base = 8 + header_len
        header.pop("__metadata__", None)
        self.entries = header

    def names(self):
        return list(self.entries)

    def info(self, name):
        item = self.entries[name]
        return item["dtype"], tuple(item["shape"]), item["data_offsets"]

    def raw(self, name):
        dtype, shape, (begin, end) = self.info(name)
        with open(self.path, "rb") as f:
            f.seek(self.base + begin)
            data = f.read(end - begin)
        assert len(data) == end - begin, (name, len(data), end - begin)
        return dtype, shape, data

    def array(self, name):
        _, shape, data = self.raw(name)
        bits = np.frombuffer(data, dtype="<u2").astype(np.uint32)
        return (bits << 16).view(np.float32).reshape(shape)


def quantize_q8_row_split(weight):
    """Return the row_split_k128_v1 payload for a logical [n, k] BF16 matrix.

    Mirrors tools/convert/quantization/groupwise.py: canonical binary16 scale per 32-value group,
    codes rounded then clamped to [-127, 127], K padded with zero groups to a 128-tuple.
    """
    weight = weight.astype(np.float32)  # BF16 values are exactly representable in FP32.
    n, k = weight.shape
    k_pad = align_up(k, K_ALIGN)
    logical = np.zeros((n, k_pad), dtype=np.float32)
    logical[:, :k] = weight
    grouped = logical.reshape(n, k_pad // GROUP, GROUP)
    max_abs = np.abs(grouped).max(axis=2)
    raw = (max_abs.astype(np.float64) / float(QMAX)).astype(np.float32)
    scale = raw.astype(np.float16)
    underflow = (scale == 0) & (max_abs > 0)
    if underflow.any():
        scale = scale.copy()
        scale[underflow] = np.float16(2.0**-24)
    reciprocal = np.zeros_like(max_abs, dtype=np.float32)
    positive = scale > 0
    reciprocal[positive] = (1.0 / scale[positive].astype(np.float64)).astype(np.float32)
    scaled = grouped * reciprocal[:, :, None]
    codes = np.clip(np.rint(scaled), QMIN, QMAX).astype(np.int8)
    base = codes.reshape(n, k_pad).tobytes()
    base_bytes = n * k_pad
    high_offset = align_up(base_bytes, 256)
    groups = k_pad // GROUP
    scale_bytes = n * groups * 2
    payload = bytearray(high_offset + scale_bytes)
    payload[:base_bytes] = base
    payload[high_offset:high_offset + scale_bytes] = scale.astype("<f2").tobytes()
    return bytes(payload)


def author_dflash2(store):
    """Return (appended objects, payload bytes) for the Qwen4 DFlash2 draft component."""
    h = 2048
    layers = 5
    q_heads, kv_heads, head_dim = 16, 2, 128
    q_rows = q_heads * head_dim
    kv_rows = kv_heads * head_dim
    intermediate = 6144
    taps = 5
    vocab = 248320
    rank = 256
    conv_rows = 2 * 2 * (h // 16)  # two convolutions of two taps each, 16-wide groups

    objects = []
    payload = bytearray()

    def add_tensor(object_id, shape, format_name, layout, data):
        nonlocal payload
        pad = (-(len(payload))) % TENSOR_ALIGNMENT
        payload += b"\x00" * pad
        offset = len(payload)
        payload += data
        objects.append(
            {
                "id": object_id,
                "shape": [int(x) for x in shape],
                "format": format_name,
                "layout": layout,
                "offset": None,
                "bytes": len(data),
                "kind": "tensor",
            }
        )
        return object_id, offset

    def add_direct(object_id, shape, data):
        return add_tensor(object_id, shape, "bf16", "contiguous_le_v1", data)

    def bf16_bytes(name, shape):
        dtype, st_shape, data = store.raw(name)
        assert dtype == "BF16" and st_shape == tuple(shape), (name, dtype, st_shape, shape)
        return data

    def bf16_rows(name, shape, rows):
        dtype, st_shape, data = store.raw(name)
        assert dtype == "BF16" and st_shape == tuple(shape), (name, dtype, st_shape, shape)
        return data  # row-major bytes; concatenating row blocks is concatenating bytes

    bindings = {}
    uses = []

    def use(parameter, input_name):
        uses.append({"parameter": parameter, "input": input_name, "activation_policy": "A16Only"})

    def bind_object(parameter, object_id, shape):
        bindings[parameter] = {"object": object_id}
        return shape

    def bind_part(parameter, object_id, begin, end):
        bindings[parameter] = {"parts": [{"object": object_id, "range": [int(begin), int(end)]}]}

    # ---- top-level draft projections -----------------------------------------------------------
    fc_id, fc_off = add_direct("dflash2.tensors/fc", [h, taps * h],
                               bf16_bytes("fc.weight", [h, taps * h]))
    bind_object("dflash2/feature_projection", fc_id, [h, taps * h])
    use("dflash2/feature_projection", "dflash2/target_features")

    norm_id, norm_off = add_direct("dflash2.tensors/hidden_norm", [h],
                                   bf16_bytes("hidden_norm.weight", [h]))
    bind_object("dflash2/context_norm", norm_id, [h])
    final_id, final_off = add_direct("dflash2.tensors/final_norm", [h],
                                     bf16_bytes("norm.weight", [h]))
    bind_object("dflash2/final_norm", final_id, [h])

    # Shared draft head and the block's own taps read the target's matrices; the draft binds them
    # through the text component, only the use is new.
    use("text/output_head", "dflash2/final_hidden")

    # ---- selector ------------------------------------------------------------------------------
    sel_id, _ = add_direct("dflash2.tensors/selector_hidden_projection", [rank, h],
                           bf16_bytes("candidate_selector.hidden_projection.weight", [rank, h]))
    bind_object("dflash2/candidate_selector/hidden_projection", sel_id, [rank, h])
    use("dflash2/candidate_selector/hidden_projection", "dflash2/final_hidden")
    pred_id, _ = add_direct("dflash2.tensors/selector_predecessor", [vocab, rank],
                            bf16_bytes("candidate_selector.predecessor_codebook", [vocab, rank]))
    succ_id, _ = add_direct("dflash2.tensors/selector_successor", [vocab, rank],
                            bf16_bytes("candidate_selector.successor_codebook", [vocab, rank]))
    bind_object("dflash2/candidate_selector/predecessor_codebook", pred_id, [vocab, rank])
    bind_object("dflash2/candidate_selector/successor_codebook", succ_id, [vocab, rank])

    # ---- per layer -----------------------------------------------------------------------------
    for layer in range(layers):
        source = "layers.%d." % layer
        prefix = "dflash2/layers/%d/" % layer

        for norm_name, suffix in (("input_norm", "input_layernorm.weight"),
                                  ("post_attention_norm", "post_attention_layernorm.weight")):
            obj_id, _ = add_direct(prefix.replace("/", ".") + norm_name, [h],
                                   bf16_bytes(source + suffix, [h]))
            bind_object(prefix + norm_name, obj_id, [h])

        # One BF16 parent holds query rows, then key rows, then value rows; the context K/V entries
        # alias the key/value rows, exactly as the Flash-Next component does.
        q = bf16_rows(source + "self_attn.q_proj.weight", [q_rows, h], q_rows)
        k = bf16_rows(source + "self_attn.k_proj.weight", [kv_rows, h], kv_rows)
        v = bf16_rows(source + "self_attn.v_proj.weight", [kv_rows, h], kv_rows)
        qkv_id, _ = add_direct(prefix.replace("/", ".") + "qkv", [q_rows + 2 * kv_rows, h],
                               q + k + v)
        q_end = q_rows * h
        k_end = q_end + kv_rows * h
        v_end = k_end + kv_rows * h
        bind_part(prefix + "attention/query", qkv_id, 0, q_end)
        bind_part(prefix + "attention/key", qkv_id, q_end, k_end)
        bind_part(prefix + "attention/value", qkv_id, k_end, v_end)
        bind_part(prefix + "attention/context_key", qkv_id, q_end, k_end)
        bind_part(prefix + "attention/context_value", qkv_id, k_end, v_end)
        for role in ("query", "key", "value"):
            use(prefix + "attention/" + role, prefix + "query_projection_input")
        for role in ("context_key", "context_value"):
            use(prefix + "attention/" + role, "dflash2/context_input")

        for norm_name, suffix in (("attention/query_norm", "self_attn.q_norm.weight"),
                                  ("attention/key_norm", "self_attn.k_norm.weight")):
            obj_id, _ = add_direct(prefix.replace("/", ".") + norm_name.replace("/", "_"),
                                   [head_dim], bf16_bytes(source + suffix, [head_dim]))
            bind_object(prefix + norm_name, obj_id, [head_dim])

        # attention output: q8 (the dynamic-conv add reads it as a q8 projection).
        out_payload = quantize_q8_row_split(
            store.array(source + "self_attn.o_proj.weight").astype(np.float32))
        out_id, _ = add_tensor(prefix.replace("/", ".") + "o_proj", [h, q_rows],
                               "q8_g32_fp16", "row_split_k128_v1", out_payload)
        bind_object(prefix + "attention/output", out_id, [h, q_rows])
        use(prefix + "attention/output", prefix + "attention_output")

        # MLP gate/up parent: q8, gate rows then up rows.
        gate = store.array(source + "mlp.gate_proj.weight").astype(np.float32)
        up = store.array(source + "mlp.up_proj.weight").astype(np.float32)
        gate_up_payload = quantize_q8_row_split(np.concatenate([gate, up], axis=0))
        gate_up_id, _ = add_tensor(prefix.replace("/", ".") + "gate_up",
                                   [2 * intermediate, h], "q8_g32_fp16", "row_split_k128_v1",
                                   gate_up_payload)
        bind_part(prefix + "mlp/gate", gate_up_id, 0, intermediate * h)
        bind_part(prefix + "mlp/up", gate_up_id, intermediate * h, 2 * intermediate * h)
        use(prefix + "mlp/gate", prefix + "mlp_input")
        use(prefix + "mlp/up", prefix + "mlp_input")
        down_payload = quantize_q8_row_split(
            store.array(source + "mlp.down_proj.weight").astype(np.float32))
        down_id, _ = add_tensor(prefix.replace("/", ".") + "down", [h, intermediate],
                                "q8_g32_fp16", "row_split_k128_v1", down_payload)
        bind_object(prefix + "mlp/down", down_id, [h, intermediate])
        use(prefix + "mlp/down", prefix + "mlp_product")

        for branch in ("attention_conv", "mlp_conv"):
            base_id, _ = add_direct(prefix.replace("/", ".") + branch + "_base", [2, 2, h],
                                    bf16_bytes(source + branch + ".base_kernel", [2, 2, h]))
            bind_object(prefix + branch + "/base_kernel", base_id, [2, 2, h])
            proj_id, _ = add_direct(prefix.replace("/", ".") + branch + "_projection",
                                    [conv_rows, h],
                                    bf16_bytes(source + branch + ".kernel_projection.weight",
                                               [conv_rows, h]))
            bind_object(prefix + branch + "/kernel_projection", proj_id, [conv_rows, h])
            use(prefix + branch + "/kernel_projection", prefix + branch + "_input")

    return objects, bytes(payload), bindings, uses


def read_old():
    with open(ENTRY, "rb") as f:
        magic, json_len, artifact_id = struct.unpack("<8sQ16s", f.read(32))
        assert magic == ENTRY_MAGIC, magic
        directory = json.loads(f.read(json_len))
        file_bytes = f.seek(0, 2)
    entry_start = align_up(32 + json_len, PAYLOAD_ALIGNMENT)
    entry_payload = directory["files"][0]["payload_bytes"]
    assert entry_start + entry_payload == file_bytes, (entry_start, entry_payload, file_bytes)

    with open(PART, "rb") as f:
        part_magic, part_index, part_id = struct.unpack("<8sQ16s", f.read(32))
        assert part_magic == PART_MAGIC, part_magic
        assert part_index == 1 and part_id == artifact_id, (part_index, part_id.hex())
        part_bytes = f.seek(0, 2)
    part_start = PAYLOAD_ALIGNMENT
    part_payload = directory["files"][1]["payload_bytes"]
    assert part_start + part_payload == part_bytes, (part_start, part_payload, part_bytes)
    return artifact_id, directory, entry_start, entry_payload, part_start, part_payload


def main():
    started = time.time()
    artifact_id, directory, entry_start, entry_payload, part_start, part_payload = read_old()
    old_total = entry_payload + part_payload
    if directory.get("metadata", {}).get("payload_bytes") is not None:
        assert old_total == directory["metadata"]["payload_bytes"], (
            old_total, directory["metadata"]["payload_bytes"])
    log("old artifact: entry payload %d, part payload %d, total %d" %
        (entry_payload, part_payload, old_total))

    store = Safetensors(SAFE)
    objects, payload, new_bindings, new_uses = author_dflash2(store)
    log("authored %d dflash2 objects, %d bindings, %d uses, %.1f MiB payload" %
        (len(objects), len(new_bindings), len(new_uses), len(payload) / 2**20))

    # Object offsets are payload-relative; every pre-existing object keeps its offset because the
    # old payload is copied first, unchanged. The new objects follow, each aligned as they were
    # authored (add_tensor pads before every object, so a walk reproduces the positions).
    first_object_offset = align_up(old_total, TENSOR_ALIGNMENT)
    position = 0
    for item in objects:
        position = align_up(position, TENSOR_ALIGNMENT)
        item["offset"] = first_object_offset + position
        position += item["bytes"]
    new_total = first_object_offset + position
    head_pad = first_object_offset - old_total
    log("new payload total %d bytes (%.2f GiB), %d bytes of head padding" %
        (new_total, new_total / 2**30, head_pad))

    new_directory = dict(directory)
    new_directory["objects"] = list(directory["objects"]) + objects
    new_directory["bindings"] = dict(directory["bindings"])
    new_directory["bindings"].update(new_bindings)
    new_directory["uses"] = list(directory["uses"]) + new_uses
    new_directory["files"] = [{"path": None, "payload_bytes": new_total}]
    directory_json = json.dumps(new_directory, separators=(",", ":"), ensure_ascii=False).encode()
    log("new directory JSON: %d bytes (was %d)" % (len(directory_json), len(json.dumps(directory))))
    payload_start = align_up(32 + len(directory_json), PAYLOAD_ALIGNMENT)
    assert payload_start + new_total <= 0xFFFFFFFF_FFFFFFFF
    if payload_start + new_total > (1 << 63):
        raise SystemExit("output exceeds the artifact size range")

    with open(OUT, "wb") as out:
        out.write(ENTRY_MAGIC)
        out.write(struct.pack("<Q", len(directory_json)))
        out.write(artifact_id)
        out.write(directory_json)
        out.write(b"\x00" * (payload_start - 32 - len(directory_json)))
        # Old entry payload, then the old continuation payload: the logical payload order the
        # existing object offsets describe.
        with open(ENTRY, "rb") as f:
            f.seek(entry_start)
            remaining = entry_payload
            while remaining:
                chunk = f.read(min(COPY_CHUNK, remaining))
                if not chunk:
                    raise SystemExit("entry payload short read")
                out.write(chunk)
                remaining -= len(chunk)
        with open(PART, "rb") as f:
            f.seek(part_start)
            remaining = part_payload
            while remaining:
                chunk = f.read(min(COPY_CHUNK, remaining))
                if not chunk:
                    raise SystemExit("part payload short read")
                out.write(chunk)
                remaining -= len(chunk)
        out.write(b"\x00" * head_pad)
        out.write(payload)
        out.flush()
        written = out.tell()
    assert written == payload_start + new_total, (written, payload_start + new_total)
    log("wrote %s: %.2f GiB in %.1f s" %
        (OUT, written / 2**30, time.time() - started))
    return 0


if __name__ == "__main__":
    sys.exit(main())
