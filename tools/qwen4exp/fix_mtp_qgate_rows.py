"""Repair the MTP draft layer's q|gate row order in an existing Qwen4-35B ninfer artifact.

Background: the Unsloth MTP sidecar stores `blk.40.attn_q.weight` as a (2*Q, H) parent whose rows
are head-interleaved - per head j, rows [j*2*d, j*2*d+d) are q and rows [j*2*d+d, j*2*d+2*d) are the
output gate. That is the layout Strata's `tools/mtp_qwen4_rt.py` writes unchanged into
`self_attn.q_proj` and its loader reads as `q_full [2*head_dim, n_head]`. The campaign converter that
built this artifact cut the sidecar into global halves instead (first Q rows "query", last Q rows
"output_gate"), so the draft layer's attention reads gate rows as queries for 8 of its 16 heads and
mixes the q/gate roles for the rest. This script rewrites only the MTP fused-attention parent

  source order (wrong):  [ q_rows[0:Q] | k | q_rows[Q:2Q] | v ]
  engine order (right):  [ q_head0 | ... | q_head15 | k | gate_head0 | ... | gate_head15 | v ]

on a COPY of the artifact, moving whole q8_g32 row records (codes + fp16 scales) in place. Object
offsets and the directory are untouched; the text model is not modified (its `attn_q` is global
halves - verified by PPL: patching the text parents the same way degraded PPL 14.09 -> 51.06 while
this MTP-only patch keeps PPL at 14.093349).

Usage:
  python tools/qwen4exp/fix_mtp_qgate_rows.py --src <artifact.ninfer> --out <patched.ninfer>
"""

import argparse
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, r"H:\TeleAgentWorks\repo")
from tools.artifact.reader import Artifact

HEADS = 16
HEAD_DIM = 256
KV_ROWS = 512
GROUP = 32


def payload_layout(artifact):
    """[(logical_begin, logical_end, file_path, payload_start_in_file)]"""
    files = []
    for i, record in enumerate(artifact.directory.files):
        path = artifact.path if i == 0 else artifact.path.parent / record.path
        files.append(str(path))
    off = artifact.payload_offset
    out, begin = [], 0
    for i, record in enumerate(artifact.directory.files):
        out.append((begin, begin + record.payload_bytes, files[i], off))
        begin += record.payload_bytes
        off = 4096
    return out


def locate(layout, logical):
    for begin, end, path, start in layout:
        if begin <= logical < end:
            return path, start + (logical - begin)
    raise ValueError("object lies outside every payload file")


def permutation():
    """New row r of the fused [query|key|gate|value] parent <- old row perm[r]."""
    half = HEADS * HEAD_DIM
    block = 2 * HEAD_DIM
    q_rows = [h * block + r for h in range(HEADS) for r in range(HEAD_DIM)]
    gate_rows = [h * block + HEAD_DIM + r for h in range(HEADS) for r in range(HEAD_DIM)]

    def artifact_row(sidecar_row):
        # artifact layout: query half at row 0, key at half, second half at half+KV_ROWS
        return sidecar_row if sidecar_row < half else half + KV_ROWS + (sidecar_row - half)

    perm = ([artifact_row(r) for r in q_rows]
            + list(range(half, half + KV_ROWS))
            + [artifact_row(r) for r in gate_rows]
            + list(range(half + KV_ROWS + half, half + KV_ROWS + half + KV_ROWS)))
    assert len(perm) == 2 * half + 2 * KV_ROWS
    return perm


def patch(path, file_off, rows, cols, perm):
    groups = cols // GROUP
    codes_bytes = rows * cols
    scale_bytes = rows * groups * 2
    pad = (256 - codes_bytes % 256) % 256
    with open(path, "r+b") as handle:
        handle.seek(file_off)
        payload = handle.read(codes_bytes + pad + scale_bytes)
        if len(payload) != codes_bytes + pad + scale_bytes:
            raise IOError("short object read")
        codes = np.frombuffer(payload[:codes_bytes], dtype=np.int8).reshape(rows, cols)
        scales = np.frombuffer(payload[codes_bytes + pad:], dtype=np.uint8)
        scales = scales.reshape(rows, groups * 2)
        order = np.asarray(perm, dtype=np.int64)
        patched = (np.ascontiguousarray(codes[order]).tobytes() + b"\x00" * pad +
                   np.ascontiguousarray(scales[order]).tobytes())
        handle.seek(file_off)
        handle.write(patched)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--all-attention", action="store_true",
                        help="patch every fused attention parent (text + MTP), not only MTP")
    args = parser.parse_args()

    source = Artifact(args.src)
    target_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(target_dir, exist_ok=True)
    shutil.copyfile(args.src, args.out)
    for record in source.directory.files[1:]:
        shutil.copyfile(str(source.path.parent / record.path),
                        os.path.join(target_dir, os.path.basename(record.path)))

    copy = Artifact(args.out)
    layout = payload_layout(copy)
    targets = {}
    for name, binding in copy.directory.bindings.items():
        match = name.endswith("/attention/query") if args.all_attention else (
            name.startswith("mtp/") and name.endswith("/attention/query"))
        if not match:
            continue
        if True:
            targets[binding["parts"][0]["object"]] = name
    objects = {obj.id: obj for obj in copy.directory.objects}
    perm = permutation()
    for object_id in sorted(targets):
        obj = objects[object_id]
        path, off = locate(layout, int(obj.offset))
        print("patch %s (%s +%d)" % (object_id, os.path.basename(path), off))
        patch(path, off, int(obj.shape[0]), int(obj.shape[1]), perm)
    copy.close()
    source.close()
    print("wrote", args.out)


if __name__ == "__main__":
    main()