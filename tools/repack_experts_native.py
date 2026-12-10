#!/usr/bin/env python3
"""Rewrite the text MoE expert banks of a v3 artifact into native groupwise-int planes.

The artifact keeps everything else byte-for-byte (components, resources, MTP/DFlash2/vision,
uses and bindings), and rewrites only the objects whose format is an inbound GGML expert
encoding: ggml_q4_k -> q4_g64_fp16, ggml_q5_k -> q5_g64_fp16, ggml_q6_k -> q6_g64_fp16, all in
the row_split_k128_v1 layout the native token kernels read. Codes are re-quantised from the
GGML-dequantised values (half a native quantisation step); the rest of the model is untouched.

usage: repack_experts_native.py SOURCE.ninfer DESTINATION.ninfer [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.artifact.framing import HEADER, PAYLOAD_ALIGNMENT  # noqa: E402
from tools.artifact.layouts import row_split_geometry, PLANE_ALIGNMENT  # noqa: E402
from tools.artifact.reader import Artifact  # noqa: E402
from tools.artifact.schema import ResourceSpec, TensorSpec, plan_objects  # noqa: E402
from tools.artifact.writer import layout_directory  # noqa: E402
from tools.native_expert_encoder_probe import encode_planes, MAX_POS  # noqa: E402

MAGIC = b"NINFER\x00\x03"
NATIVE = {"ggml_q4_k": ("q4_g64_fp16", 4, 144), "ggml_q5_k": ("q5_g64_fp16", 5, 176),
          "ggml_q6_k": ("q6_g64_fp16", 6, 210)}


def read_description(path: Path) -> dict:
    with open(path, "rb") as handle:
        raw = handle.read(HEADER.size)
        magic, length, _ = HEADER.unpack(raw)
        if magic != MAGIC:
            raise SystemExit(f"{path}: not a v3 artifact")
        return json.loads(handle.read(length))


def f16(b: np.ndarray) -> float:
    return float(np.frombuffer(b.tobytes(), dtype=np.float16)[0])


def scale_min_k4(j: int, q: np.ndarray) -> tuple[int, int]:
    if j < 4:
        return int(q[j] & 63), int(q[j + 4] & 63)
    d = int((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4))
    m = int((q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    return d, m


def decode_block_groups(block: np.ndarray, kind: str) -> np.ndarray:
    """Decode one 256-value GGML block to floats (group order)."""
    out = np.empty(256, dtype=np.float32)
    if kind == "ggml_q4_k":
        d = f16(block[0:2])
        dmin = f16(block[2:4])
        qs = block[16:144]
        for gb in range(8):
            sc, m = scale_min_k4(gb, block[4:16])
            if gb < 4:
                codes = (qs[gb * 32:(gb + 1) * 32] & 0x0F).astype(np.float32)
            else:
                codes = (qs[(gb - 4) * 32:(gb - 3) * 32] >> 4).astype(np.float32)
            out[gb * 32:gb * 32 + 32] = d * sc * codes - dmin * m
    elif kind == "ggml_q5_k":
        d = f16(block[0:2])
        dmin = f16(block[2:4])
        qs = block[48:176]
        qh = block[16:48]
        for gb in range(8):
            sc, m = scale_min_k4(gb, block[4:16])
            q = qs[32 * (gb >> 1):32 * (gb >> 1) + 32]
            low = (q >> (4 * (gb & 1))) & 0x0F
            high = ((qh >> gb) & 1).astype(np.uint8) << 4
            out[gb * 32:gb * 32 + 32] = d * sc * (low | high).astype(np.float32) - dmin * m
    elif kind == "ggml_q6_k":
        d = f16(block[208:210])
        for gb in range(8):
            half = gb >> 2
            qg = gb & 3
            ql = block[64 * half:64 * half + 64]
            qh = block[128 + 32 * half:128 + 32 * half + 32]
            sc = block[192 + 8 * half:192 + 8 * half + 8].view(np.int8)
            shift = 0 if qg < 2 else 4
            off = 32 * (qg & 1)
            low = (ql[off:off + 32] >> shift) & 0x0F
            high = ((qh >> (2 * qg)) & 3).astype(np.uint8) << 4
            codes = (low | high).astype(np.int32) - 32
            base = gb * 32
            out[base:base + 16] = codes[:16].astype(np.float32) * (d * float(sc[2 * qg]))
            out[base + 16:base + 32] = codes[16:].astype(np.float32) * (d * float(sc[2 * qg + 1]))
    else:
        raise SystemExit(f"unsupported block kind {kind}")
    return out


def decode_matrix(raw: bytes, shape, kind: str) -> np.ndarray:
    n, k = int(shape[0]), int(shape[1])
    block_bytes = NATIVE[kind][2]
    blocks_per_row = k // 256
    row_bytes = blocks_per_row * block_bytes
    data = np.frombuffer(raw, dtype=np.uint8)
    out = np.empty((n, k), dtype=np.float32)
    for r in range(n):
        row = data[r * row_bytes:(r + 1) * row_bytes]
        vals = np.concatenate([decode_block_groups(row[b * block_bytes:(b + 1) * block_bytes], kind)
                               for b in range(blocks_per_row)])
        out[r] = vals
    return out


def encode_object(raw: bytes, shape, source_fmt: str) -> tuple[bytes, str]:
    target, bits, _ = NATIVE[source_fmt]
    x = decode_matrix(raw, shape, source_fmt)
    n, k = x.shape
    base_l, high_l, scale_l = [], [], []
    for r in range(n):
        base, high, scales, _ = encode_planes(x[r:r + 1], bits)
        base_l.append(base.ravel())
        high_l.append(high.ravel())
        scale_l.append(scales.ravel().view(np.uint8))
    geometry = row_split_geometry(target, shape)
    if geometry.payload_bytes != (geometry.base_bytes + geometry.high_bytes + geometry.scale_bytes):
        pass
    payload = bytearray(geometry.payload_bytes)
    base = np.concatenate(base_l) if base_l else np.zeros(0, np.uint8)
    high = np.concatenate(high_l) if high_l else np.zeros(0, np.uint8)
    scale = np.concatenate(scale_l) if scale_l else np.zeros(0, np.uint8)
    payload[geometry.base_offset:geometry.base_offset + len(base)] = base.tobytes()
    payload[geometry.high_offset:geometry.high_offset + len(high)] = high.tobytes()
    payload[geometry.scale_offset:geometry.scale_offset + len(scale)] = scale.tobytes()
    return bytes(payload), target


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("destination", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    description = read_description(args.source)
    objects = {obj["id"]: obj for obj in description["objects"]}
    targets = [obj for obj in description["objects"]
               if obj.get("kind") == "tensor" and obj.get("format") in NATIVE
               and obj["id"].startswith("text.") and "_exps" in obj["id"]]
    print(f"expert banks to convert: {len(targets)}")
    for obj in targets[:4]:
        print("  ", obj["id"], obj["format"], obj["shape"], obj["bytes"])

    target_ids = {t["id"] for t in targets}
    kept = [dict(obj) for obj in description["objects"]
            if obj.get("kind") != "tensor" or obj["id"] not in target_ids]
    original = {obj["id"]: obj for obj in targets}

    def align_up(value: int, alignment: int) -> int:
        return (value + alignment - 1) // alignment * alignment

    payload = 0
    for obj in description["objects"]:
        payload = max(payload, int(obj.get("offset", 0)) + int(obj.get("bytes", 0)))

    generated = []
    for obj in targets:
        target_fmt = NATIVE[obj["format"]][0]
        geometry = row_split_geometry(target_fmt, obj["shape"])
        if geometry.payload_bytes > int(obj["bytes"]):
            raise SystemExit(f"{obj['id']}: native payload does not fit its original range")
        generated.append({
            "id": obj["id"],
            "kind": "tensor",
            "shape": list(obj["shape"]),
            "format": target_fmt,
            "layout": "row_split_k128_v1",
            "offset": int(obj["offset"]),
            "bytes": geometry.payload_bytes,
        })
        original[obj["id"]] = obj
    planned = sorted(kept + generated, key=lambda o: int(o.get("offset", 0)))
    print(f"objects: {len(description['objects'])} -> {len(planned)}")
    print(f"payload bytes: {description['files'][0]['payload_bytes']} -> {payload}")
    if args.dry_run:
        return 0
    if args.destination.exists():
        raise SystemExit(f"{args.destination}: already exists")

    directory_description = {
        "components": description["components"],
        "objects": [obj.to_json() for obj in planned],
        "bindings": description["bindings"],
        "uses": description["uses"],
        "metadata": description.get("metadata", {}),
        "provenance": description.get("provenance", {}),
    }
    directory, encoded, payload_offset = layout_directory(
        args.destination.name, directory_description, payload, max_file_bytes=1 << 62)
    if len(directory.files) != 1:
        raise SystemExit("this box writes a single entry")

    reader = Artifact.open(args.source)
    temporary = args.destination.with_name(f".{args.destination.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(temporary, "wb", buffering=0) as handle:
            handle.write(HEADER.pack(MAGIC, len(encoded), uuid.uuid4().bytes))
            handle.write(encoded)
            for obj in planned:
                handle.seek(payload_offset + int(obj["offset"]))
                oid = obj["id"]
                if oid in original and obj.get("format") in {v[0] for v in NATIVE.values()}:
                    source = original[oid]
                    raw = b"".join(reader.iter_range(source["offset"], source["bytes"]))
                    data, _ = encode_object(raw, source["shape"], source["format"])
                    handle.write(data)
                else:
                    source = objects.get(oid)
                    if source is None:
                        raise SystemExit(f"{oid}: unknown object")
                    for chunk in reader.iter_range(source["offset"], source["bytes"]):
                        handle.write(chunk)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, args.destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    finally:
        reader.close()
    print(f"wrote {args.destination} ({args.destination.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
