#!/usr/bin/env python3
"""Build a native v3 artifact whose expert bindings follow the native loader contract:
one fused gate_up object per layer (each expert image = I gate rows then I up rows) and one down
object, with per-expert parts/range bindings like the same-geometry reference artifact.

Everything else is copied byte for byte. Mixed precision is preserved per layer.

usage: build_native_artifact_v2.py SOURCE.ninfer DEST.ninfer [--dry-run] [--layers N]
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
from tools.native_bank_codec import decode_bank, encode_bank_planes, NATIVE  # noqa: E402

MAGIC = b"NINFER\x00\x03"


def read_description(path: Path) -> dict:
    with open(path, "rb") as handle:
        raw = handle.read(HEADER.size)
        magic, length, _ = HEADER.unpack(raw)
        if magic != MAGIC:
            raise SystemExit(f"{path}: not a v3 artifact")
        return json.loads(handle.read(length))


def align(value: int, alignment: int = PAYLOAD_ALIGNMENT) -> int:
    return (value + alignment - 1) // alignment * alignment


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("destination", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--layers", type=int, default=0, help="limit layers for a smoke build")
    args = ap.parse_args()

    description = read_description(args.source)
    objects = {obj["id"]: obj for obj in description["objects"]}
    bindings = description["bindings"]
    if not isinstance(bindings, dict):
        raise SystemExit("this builder expects the dict binding form")
    layers = sorted({int(m.split(".")[2]) for i in objects
                     for m in [i] if i.startswith("text.blk.") and "ffn_gate_exps" in i})
    gate_ids = {L: f"text.blk.{L}.ffn_gate_exps.weight" for L in layers}
    up_ids = {L: f"text.blk.{L}.ffn_up_exps.weight" for L in layers}
    down_ids = {L: f"text.blk.{L}.ffn_down_exps.weight" for L in layers}
    for L in layers:
        for i in (gate_ids[L], up_ids[L], down_ids[L]):
            if i not in objects:
                raise SystemExit(f"missing {i}")
    if args.layers:
        layers = layers[: args.layers]

    # Which source objects are being replaced and by what.
    replace = {}
    new_objects = []
    new_bindings = dict(bindings)
    reader = Artifact.open(args.source)
    try:
        chosen = set(layers)
        for L in layers:
            g, u, d = objects[gate_ids[L]], objects[up_ids[L]], objects[down_ids[L]]
            I = int(g["shape"][0]) // 256
            H = int(g["shape"][1])
            E = 256
            gf, uf, df = g["format"], u["format"], d["format"]
            if gf != uf:
                raise SystemExit(f"layer {L}: gate {gf} != up {uf}")
            tg = NATIVE[gf][0]
            td = NATIVE[df][0]
            gu_shape = (E * 2 * I, H)
            d_shape = (E * H, I)
            gu_geo = row_split_geometry(tg, gu_shape)
            d_geo = row_split_geometry(td, d_shape)
            gu_payload = bytearray(gu_geo.payload_bytes)
            d_payload = bytearray(d_geo.payload_bytes)
            gb = NATIVE[gf][2]
            db = NATIVE[df][2]
            g_row = (H // 256) * gb
            d_row = (I // 256) * db
            for e in range(E):
                raw_g = b"".join(reader.iter_range(g["offset"] + e * I * g_row, I * g_row))
                raw_u = b"".join(reader.iter_range(u["offset"] + e * I * g_row, I * g_row))
                xg = decode_bank(raw_g, (I, H), gf)
                xu = decode_bank(raw_u, (I, H), uf)
                x = np.concatenate([xg, xu], axis=0)
                b_, h_, s_ = encode_bank_planes(x, tg)
                row0 = e * 2 * I
                off = gu_geo.base_offset + row0 * gu_geo.base_row_bytes
                gu_payload[off:off + len(b_)] = b_
                if gu_geo.high_row_bytes:
                    off = gu_geo.high_offset + row0 * gu_geo.high_row_bytes
                    gu_payload[off:off + len(h_)] = h_
                off = gu_geo.scale_offset + row0 * gu_geo.scale_row_bytes
                gu_payload[off:off + len(s_)] = s_

                raw_d = b"".join(reader.iter_range(d["offset"] + e * H * d_row, H * d_row))
                xd = decode_bank(raw_d, (H, I), df)
                b_, h_, s_ = encode_bank_planes(xd, td)
                row0 = e * H
                off = d_geo.base_offset + row0 * d_geo.base_row_bytes
                d_payload[off:off + len(b_)] = b_
                if d_geo.high_row_bytes:
                    off = d_geo.high_offset + row0 * d_geo.high_row_bytes
                    d_payload[off:off + len(h_)] = h_
                off = d_geo.scale_offset + row0 * d_geo.scale_row_bytes
                d_payload[off:off + len(s_)] = s_
            gu_name = f"native.layers.{L}.moe.experts.gate_up"
            d_name = f"native.layers.{L}.moe.experts.down"
            new_objects.append(dict(id=gu_name, kind="tensor", shape=list(gu_shape),
                                    format=tg, layout="row_split_k128_v1",
                                    bytes=gu_geo.payload_bytes, _payload=bytes(gu_payload)))
            new_objects.append(dict(id=d_name, kind="tensor", shape=list(d_shape),
                                    format=td, layout="row_split_k128_v1",
                                    bytes=d_geo.payload_bytes, _payload=bytes(d_payload)))
            replace[gate_ids[L]] = None
            replace[up_ids[L]] = None
            replace[down_ids[L]] = None
            for role, obj, rows, geo in (("gate", gu_name, I, gu_geo), ("up", gu_name, I, gu_geo),
                                         ("down", d_name, H, d_geo)):
                for e in range(E):
                    if role == "gate":
                        start = e * 2 * I
                        count = I
                        row_len = H
                    elif role == "up":
                        start = e * 2 * I + I
                        count = I
                        row_len = H
                    else:
                        start = e * H
                        count = H
                        row_len = I
                    # range is [begin, end) in LOGICAL ELEMENTS, not bytes
                    rng = [start * row_len, (start + count) * row_len]
                    key = f"text/layers/{L}/moe/experts/{e}/{role}"
                    new_bindings[key] = {"parts": [{"object": obj, "range": rng}]}
            for role in ("gate", "up", "down"):
                new_bindings.pop(f"text/layers/{L}/moe/experts/{role}", None)
        print(f"layers converted: {len(layers)}  new objects: {len(new_objects)}")
    finally:
        if args.dry_run or True:
            reader.close()

    kept = []
    for obj in description["objects"]:
        if obj["id"] in replace:
            continue
        kept.append(dict(obj))
    objects_all = kept + [{k: v for k, v in o.items() if not k.startswith("_")}
                          for o in new_objects]
    payload = 0
    for obj in objects_all:
        payload = max(payload, int(obj.get("offset", 0)) + int(obj.get("bytes", 0)))
    cursor = 0
    for obj in objects_all:
        cursor = align(cursor)
        obj["offset"] = cursor
        cursor += int(obj["bytes"])
    payload = cursor
    print(f"objects: {len(description['objects'])} -> {len(objects_all)}  payload: {payload}")
    if args.dry_run:
        return 0
    if args.destination.exists():
        raise SystemExit(f"{args.destination}: already exists")

    directory_description = {
        "components": description["components"],
        "objects": objects_all,
        "bindings": new_bindings,
        "uses": description["uses"],
        "metadata": description.get("metadata", {}),
        "provenance": description.get("provenance", {}),
    }
    directory, encoded, payload_offset = layout_directory(
        args.destination.name, directory_description, payload, max_file_bytes=1 << 62)
    if len(directory.files) != 1:
        raise SystemExit("single-file destination expected")

    payloads = {o["id"]: o["_payload"] for o in new_objects}
    source_by_id = {obj["id"]: obj for obj in description["objects"]}
    reader = Artifact.open(args.source)
    temporary = args.destination.with_name(f".{args.destination.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(temporary, "wb", buffering=0) as handle:
            handle.write(HEADER.pack(MAGIC, len(encoded), uuid.uuid4().bytes))
            handle.write(encoded)
            for n, obj in enumerate(objects_all):
                handle.seek(payload_offset + int(obj["offset"]))
                oid = obj["id"]
                if oid in payloads:
                    handle.write(payloads[oid])
                else:
                    src = source_by_id[oid]
                    for chunk in reader.iter_range(src["offset"], src["bytes"]):
                        handle.write(chunk)
                if n % 40 == 0:
                    print(f"  {n}/{len(objects_all)}", flush=True)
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
