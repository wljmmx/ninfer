#!/usr/bin/env python3
"""Write a fresh v3 artifact whose text MoE expert banks are native groupwise-int planes.

Unlike the in-place repacker this packs the whole payload again from scratch: unchanged objects
are copied compactly to new 4 KiB-aligned offsets, expert banks (ggml_q4_k/q5_k/q6_k) are decoded
and re-quantised into q4_g64_fp16/q5_g64_fp16/q6_g64_fp16 row_split_k128 planes. Bindings, uses,
components, resources and metadata are copied verbatim, so MTP / DFlash2 / vision / tools stay.

The destination is a single-file artifact (R: has room for it next to the current one).

usage: build_native_artifact.py SOURCE.ninfer DESTINATION.ninfer [--dry-run]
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
from tools.artifact.layouts import row_split_geometry  # noqa: E402
from tools.artifact.reader import Artifact  # noqa: E402
from tools.artifact.writer import layout_directory  # noqa: E402
from tools.native_bank_codec import decode_bank, encode_bank_planes  # noqa: E402

MAGIC = b"NINFER\x00\x03"
NATIVE = {"ggml_q4_k": ("q4_g64_fp16", 4, 144), "ggml_q5_k": ("q5_g64_fp16", 5, 176),
          "ggml_q6_k": ("q6_g64_fp16", 6, 210)}
ROW_CHUNK = 2048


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


def decode_block(block: np.ndarray, kind: str) -> np.ndarray:
    out = np.empty(256, dtype=np.float32)
    if kind == "ggml_q4_k":
        d = f16(block[0:2])
        dmin = f16(block[2:4])
        qs = block[16:144]
        for gb in range(8):
            sc, m = scale_min_k4(gb, block[4:16])
            codes = ((qs[gb * 32:(gb + 1) * 32] & 0x0F) if gb < 4
                     else (qs[(gb - 4) * 32:(gb - 3) * 32] >> 4)).astype(np.float32)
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


def encode_bank(raw: bytes, shape, source_fmt: str) -> bytes:
    target, bits, block_bytes = NATIVE[source_fmt]
    n, k = int(shape[0]), int(shape[1])
    geometry = row_split_geometry(target, shape)
    payload = bytearray(geometry.payload_bytes)
    base_row = geometry.base_row_bytes
    high_row = geometry.high_row_bytes
    scale_row = geometry.scale_row_bytes
    for start_row in range(0, n, ROW_CHUNK):
        rows = min(ROW_CHUNK, n - start_row)
        bpr = k // 256
        raw_chunk = raw[start_row * bpr * block_bytes:(start_row + rows) * bpr * block_bytes]
        x = decode_bank(raw_chunk, (rows, k), source_fmt)
        base, high, scale = encode_bank_planes(x, target)
        base_off = geometry.base_offset + start_row * base_row
        payload[base_off:base_off + len(base)] = base
        if high_row:
            high_off = geometry.high_offset + start_row * high_row
            payload[high_off:high_off + len(high)] = high
        scale_off = geometry.scale_offset + start_row * scale_row
        payload[scale_off:scale_off + len(scale)] = scale
    return bytes(payload)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("destination", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    description = read_description(args.source)
    source_paths = [args.source] + [
        args.source.with_name(f["path"]) for f in description["files"][1:]]
    print("source files:", [(p.name, p.stat().st_size) for p in source_paths])

    targets = {}
    objects = []
    source_by_id = {obj["id"]: obj for obj in description["objects"]}
    for obj in description["objects"]:
        entry = dict(obj)
        if (obj.get("kind") == "tensor" and obj.get("format") in NATIVE
                and obj["id"].startswith("text.") and "_exps" in obj["id"]):
            target_fmt = NATIVE[obj["format"]][0]
            geometry = row_split_geometry(target_fmt, obj["shape"])
            entry["format"] = target_fmt
            entry["layout"] = "row_split_k128_v1"
            entry["bytes"] = geometry.payload_bytes
            targets[obj["id"]] = obj
        objects.append(entry)

    cursor = 0
    for entry in objects:
        cursor = (cursor + PAYLOAD_ALIGNMENT - 1) // PAYLOAD_ALIGNMENT * PAYLOAD_ALIGNMENT
        entry["offset"] = cursor
        cursor += int(entry["bytes"])
    payload = cursor
    print(f"expert banks: {len(targets)}  objects: {len(objects)}")
    print(f"payload bytes: {description['files'][0]['payload_bytes']} (+ shard) -> {payload}")
    if args.dry_run:
        return 0
    if args.destination.exists():
        raise SystemExit(f"{args.destination}: already exists")

    # The native loader binds bank parameters as element ranges over the (now native) bank
    # objects: keep the fused parameter names and fan each into one range per expert.
    new_bindings = dict(description["bindings"])
    # Keep the fused parameter names (the uses graph refers to them) AND add the per-expert parts
    # bindings the native MoE parameter binder asks for; the banks stay split gate/up/down objects.

    expert_sizes = {}
    for oid in targets:
        o = targets[oid]
        E = 256
        rows = int(o["shape"][0]) // E
        k = int(o["shape"][1])
        expert_sizes[oid] = (rows * k, len(description["bindings"]))
    by_layer = {}
    for L in range(0, 128):
        gid = f"text.blk.{L}.ffn_gate_exps.weight"
        if gid not in targets:
            continue
        uid = f"text.blk.{L}.ffn_up_exps.weight"
        did = f"text.blk.{L}.ffn_down_exps.weight"
        for role, oid in (("gate", gid), ("up", uid), ("down", did)):
            rows, _ = expert_sizes[oid]
            parts = []
            for e in range(256):
                parts.append({"object": oid, "range": [e * rows, (e + 1) * rows]})
            fused = f"text/layers/{L}/moe/experts/{role}"
            for e in range(256):
                rows, _ = expert_sizes[oid]
                new_bindings[f"text/layers/{L}/moe/experts/{e}/{role}"] = {
                    "parts": [{"object": oid, "range": [e * rows, (e + 1) * rows]}]}
            if fused in new_bindings:
                del new_bindings[fused]

    # The per-expert parameter graph: the fused uses entries become 256 x 3 entries per layer.
    converted = set()
    for _oid in targets:
        if _oid.startswith("text.blk."):
            converted.add(int(_oid.split(".")[2]))
    skip_keys = set()
    fused_use = {}
    for u in description["uses"]:
        par = u.get("parameter") if isinstance(u, dict) else None
        if not par:
            continue
        for L in converted:
            for role in ("gate", "up", "down"):
                if par == f"text/layers/{L}/moe/experts/{role}":
                    skip_keys.add(par)
                    fused_use[par] = u
    new_uses = []
    for u in description["uses"]:
        if isinstance(u, dict) and u.get("parameter") in skip_keys:
            continue
        new_uses.append(u)
    for L in converted:
        for e in range(256):
            for role in ("gate", "up", "down"):
                src_u = fused_use.get(f"text/layers/{L}/moe/experts/{role}", {})
                policy = src_u.get("activation_policy", "A16Only")
                if role == "down":
                    input_name = f"text/layers/{L}/moe/experts/product"
                else:
                    input_name = src_u.get("input", "")
                new_uses.append({"parameter": f"text/layers/{L}/moe/experts/{e}/{role}",
                                 "input": input_name,
                                 "activation_policy": policy})

    directory_description = {
        "components": description["components"],
        "objects": objects,
        "bindings": new_bindings,
        "uses": new_uses,
        "metadata": description.get("metadata", {}),
        "provenance": description.get("provenance", {}),
    }
    directory, encoded, payload_offset = layout_directory(
        args.destination.name, directory_description, payload, max_file_bytes=1 << 62)
    if len(directory.files) != 1:
        raise SystemExit("single-file destination expected")

    reader = Artifact.open(args.source)
    temporary = args.destination.with_name(f".{args.destination.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(temporary, "wb", buffering=0) as handle:
            handle.write(HEADER.pack(MAGIC, len(encoded), uuid.uuid4().bytes))
            handle.write(encoded)
            done = 0
            for obj in objects:
                handle.seek(payload_offset + int(obj["offset"]))
                oid = obj["id"]
                if oid in targets:
                    src = targets[oid]
                    raw = b"".join(reader.iter_range(src["offset"], src["bytes"]))
                    try:
                        handle.write(encode_bank(raw, src["shape"], src["format"]))
                    except BaseException as exc:  # noqa: BLE001
                        raise SystemExit(
                            f"{oid}: shape={src['shape']} format={src['format']} "
                            f"raw={len(raw)}: {type(exc).__name__}: {exc}") from exc
                else:
                    src = source_by_id[oid]
                    for chunk in reader.iter_range(src["offset"], src["bytes"]):
                        handle.write(chunk)
                done += 1
                if done % 10 == 0:
                    print(f"  {done}/{len(objects)} objects", flush=True)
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
