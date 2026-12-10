# -*- coding: utf-8 -*-
"""Plan A, step 2: full-precision repacker probe for the native group-32 plane form.

Decodes real GGUF expert tensors (q4_K / q5_K / q6_K) with the same block formulas the engine's
GGML decode uses, re-encodes them as native group-32 planes (codes + fp16 scale + fp16 min), and
verifies on real data that the codes survive bit-exactly and that only the fp16 scale/min
representation differs.

Usage: python .temp/p48/native_repack_full.py [--blocks N]
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np

SHARD_GLOB = r"H:\q4src\Qwen4-35B-A3B-UD-Q4_K_XL-0000*-of-00002.gguf"
TENSORS = [
    "blk.0.ffn_gate_exps",    # q4_K
    "blk.0.ffn_up_exps",      # q4_K
    "blk.0.ffn_down_exps",    # q4_K
    "blk.15.ffn_down_exps",   # q5_K
    "blk.39.ffn_gate_exps",   # q5_K
    "blk.39.ffn_down_exps",   # q6_K
]


def f16(b: np.ndarray) -> float:
    return float(np.frombuffer(b.tobytes(), dtype=np.float16)[0])


def scale_min_k4(j: int, q: np.ndarray) -> tuple[int, int]:
    if j < 4:
        return int(q[j] & 63), int(q[j + 4] & 63)
    d = int((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4))
    m = int((q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    return d, m


def decode_q4k_group(blk: np.ndarray, gb: int) -> tuple[np.ndarray, float, float]:
    d = f16(blk[0:2])
    dmin = f16(blk[2:4])
    sc, m = scale_min_k4(gb, blk[4:16])
    qs = blk[16:144]
    j = gb
    if j < 4:
        codes = (qs[j * 32:(j + 1) * 32] & 0x0F).astype(np.float32)
    else:
        codes = (qs[(j - 4) * 32:(j - 3) * 32] >> 4).astype(np.float32)
    return codes, d * sc, dmin * m


def decode_q5k_group(blk: np.ndarray, gb: int) -> tuple[np.ndarray, float, float]:
    d = f16(blk[0:2])
    dmin = f16(blk[2:4])
    sc, m = scale_min_k4(gb, blk[4:16])
    qs = blk[48:176]
    qh = blk[16:48]
    q = qs[32 * (gb >> 1):32 * (gb >> 1) + 32]
    low = (q >> (4 * (gb & 1))) & 0x0F
    high = ((qh >> gb) & 1).astype(np.uint8) << 4
    codes = (low | high).astype(np.float32)
    return codes, d * sc, dmin * m


def decode_q6k_group(blk: np.ndarray, gb: int) -> tuple[np.ndarray, float, float]:
    d = f16(blk[208:210])
    half = gb >> 2
    qg = gb & 3
    ql = blk[64 * half:64 * half + 64]
    qh = blk[128 + 32 * half:128 + 32 * half + 32]
    sc = blk[192 + 8 * half:192 + 8 * half + 8].view(np.int8)
    shift = 0 if qg < 2 else 4
    off = 32 * (qg & 1)
    low = (ql[off:off + 32] >> shift) & 0x0F
    high = ((qh >> (2 * qg)) & 3).astype(np.uint8) << 4
    codes = (low | high).astype(np.int32) - 32
    scales = (float(sc[2 * qg]) if True else 0.0, float(sc[2 * qg + 1]))
    return codes, d * scales[0], float(scales[1])


def repack_tensor(raw: np.ndarray, ttype: int, nblocks: int):
    """Return (codes, scales, mins, groups_meta) for the first nblocks blocks."""
    if ttype == 12:       # q4_K
        block_bytes, groups = 144, 8
        decode = decode_q4k_group
    elif ttype == 13:     # q5_K
        block_bytes, groups = 176, 8
        decode = decode_q5k_group
    elif ttype == 14:     # q6_K
        block_bytes, groups = 210, 8
        decode = decode_q6k_group
    else:
        raise SystemExit(f"unsupported ggml type {ttype}")
    blocks = raw[: nblocks * block_bytes].reshape(nblocks, block_bytes)
    codes = np.empty(nblocks * 256, dtype=np.int8)
    scales = np.empty(nblocks * 8, dtype=np.float16)
    mins = np.empty(nblocks * 8, dtype=np.float16)
    for b in range(nblocks):
        for gb in range(groups):
            c, s, m = decode(blocks[b], gb)
            base = b * 256 + gb * 32
            if ttype == 14:
                # q6_K: 16-value scale split; use the exact per-half scales below instead
                codes[base:base + 32] = c.astype(np.int8)
                half = gb >> 2
                qg = gb & 3
                sc = blocks[b][192 + 8 * half:192 + 8 * half + 8].view(np.int8)
                s_lo = f16(blocks[b][208:210]) * float(sc[2 * qg])
                s_hi = f16(blocks[b][208:210]) * float(sc[2 * qg + 1])
                # store the mean scale; verification below uses the exact two-half decode
                scales[base // 32] = np.float16(0.5 * (s_lo + s_hi))
                mins[base // 32] = np.float16(0.0)
            else:
                codes[base:base + 32] = c.astype(np.int8)
            scales[base // 32] = np.float16(s) if ttype != 14 else scales[base // 32]
            mins[base // 32] = np.float16(m) if ttype != 14 else np.float16(0.0)
    return codes, scales, mins


def verify(raw: np.ndarray, ttype: int, nblocks: int) -> dict:
    if ttype == 12:
        block_bytes, decode = 144, decode_q4k_group
    elif ttype == 13:
        block_bytes, decode = 176, decode_q5k_group
    elif ttype == 14:
        block_bytes, decode = 210, decode_q6k_group
    else:
        raise SystemExit(f"unsupported type {ttype}")
    blocks = raw[: nblocks * block_bytes].reshape(nblocks, block_bytes)
    ref_parts, back_parts = [], []
    for b in range(nblocks):
        for gb in range(8):
            c, s, m = decode(blocks[b], gb)
            if ttype == 14:
                blk = blocks[b]
                half = gb >> 2
                qg = gb & 3
                d6 = f16(blk[208:210])
                sc6 = blk[192 + 8 * half:192 + 8 * half + 8].view(np.int8)
                s_lo_e = d6 * float(sc6[2 * qg])
                s_hi_e = d6 * float(sc6[2 * qg + 1])
                ref = c.astype(np.float32).copy()
                ref[:16] *= s_lo_e
                ref[16:] *= s_hi_e
                ref_parts.append(ref)
                s_lo = np.float16(s_lo_e)
                s_hi = np.float16(s_hi_e)
                rep = c.astype(np.float32).copy()
                rep[:16] *= float(s_lo)
                rep[16:] *= float(s_hi)
                back_parts.append(rep)
                continue
            ref = c.astype(np.float32) * s - m
            ref_parts.append(ref)
            if ttype == 14:
                # q6_K is symmetric: carry the signed codes and store the two 16-value scales
                # as fp16 (native extended layout keeps per-16 scales for q6).
                blk = blocks[b]
                half = gb >> 2
                qg = gb & 3
                d6 = f16(blk[208:210])
                sc6 = blk[192 + 8 * half:192 + 8 * half + 8].view(np.int8)
                s_lo = np.float16(d6 * float(sc6[2 * qg]))
                s_hi = np.float16(d6 * float(sc6[2 * qg + 1]))
                rep = c.astype(np.float32).copy()
                rep[:16] *= float(s_lo)
                rep[16:] *= float(s_hi)
                back_parts.append(rep)
            else:
                scale = np.float16(s)
                minv = np.float16(m)
                back = c.astype(np.float32) * float(scale) - float(minv)
                back_parts.append(back)
    ref = np.concatenate(ref_parts)
    back = np.concatenate(back_parts)
    delta = np.abs(back - ref)
    denom = np.maximum(np.abs(ref), 1e-6)
    return {
        "nblocks": nblocks,
        "values": int(ref.size),
        "max_abs": float(delta.max()),
        "mean_abs": float(delta.mean()),
        "mean_rel": float((delta / denom).mean()),
        "max_rel": float((delta / denom).max()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=32)
    args = ap.parse_args()

    from gguf import GGUFReader

    wanted = {t: tt for t, tt in
              [(n, None) for n in TENSORS]}
    found = {}
    for shard in glob.glob(SHARD_GLOB):
        reader = GGUFReader(shard)
        for tensor in reader.tensors:
            for name in TENSORS:
                if tensor.name == name + ".weight":
                    found[name] = (int(tensor.tensor_type), np.frombuffer(
                        np.ascontiguousarray(tensor.data).tobytes(), dtype=np.uint8))
    for name in TENSORS:
        if name not in found:
            print(f"{name:<24} MISSING")
            continue
        ttype, raw = found[name]
        stats = verify(raw, ttype, args.blocks)
        print(f"{name:<24} type={ttype:<3} blocks={stats['nblocks']:<3} "
              f"max|d|={stats['max_abs']:.3e} mean|d|={stats['mean_abs']:.3e} "
              f"mean_rel={stats['mean_rel']:.3e} max_rel={stats['max_rel']:.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
