#!/usr/bin/env python3
"""Vectorised numpy codec for the native groupwise-int expert banks.

decode_bank : GGML q4_K/q5_K/q6_K block stream (rows, k) -> float32 matrix, vectorised over blocks
encode_bank : float32 matrix -> q4_g64_fp16/q5_g64_fp16/q6_g64_fp16 row_split_k128 payload bytes
"""
from __future__ import annotations

import numpy as np

MAGIC_QK = 256
NATIVE = {"ggml_q4_k": ("q4_g64_fp16", 4, 144), "ggml_q5_k": ("q5_g64_fp16", 5, 176),
          "ggml_q6_k": ("q6_g64_fp16", 6, 210)}
MAX_POS = {4: 7, 5: 15, 6: 31}


def _f16(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a).view(np.float16).astype(np.float32)[..., 0]


def _scale_min(scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q = scales  # (..., 12) uint8
    out_s, out_m = [], []
    for j in range(8):
        if j < 4:
            s = q[..., j] & 63
            m = q[..., j + 4] & 63
        else:
            s = (q[..., j + 4] & 0x0F) | ((q[..., j - 4] >> 6) << 4)
            m = (q[..., j + 4] >> 4) | ((q[..., j] >> 6) << 4)
        out_s.append(s.astype(np.uint8))
        out_m.append(m.astype(np.uint8))
    return np.stack(out_s, axis=-1), np.stack(out_m, axis=-1)


def decode_bank(raw: bytes, shape, fmt: str) -> np.ndarray:
    rows, k = int(shape[0]), int(shape[1])
    block_bytes = NATIVE[fmt][2]
    bpr = k // MAGIC_QK
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(rows * bpr, block_bytes)
    blocks = blocks.reshape(rows, bpr, block_bytes)
    if fmt == "ggml_q4_k":
        d = _f16(blocks[:, :, 0:2])
        dmin = _f16(blocks[:, :, 2:4])
        sc, mn = _scale_min(blocks[:, :, 4:16])
        qs = blocks[:, :, 16:144]
        parts = []
        for gb in range(8):
            reg = qs[:, :, (gb % 4) * 32:(gb % 4) * 32 + 32]
            codes = (reg & 0x0F) if gb < 4 else (reg >> 4)
            codes = codes.astype(np.float32)
            val = (d[:, :, None] * sc[:, :, gb, None].astype(np.float32) * codes
                   - dmin[:, :, None] * mn[:, :, gb, None].astype(np.float32))
            parts.append(val)
        return np.concatenate(parts, axis=2).reshape(rows, k)
    if fmt == "ggml_q5_k":
        d = _f16(blocks[:, :, 0:2])
        dmin = _f16(blocks[:, :, 2:4])
        sc, mn = _scale_min(blocks[:, :, 4:16])
        qs = blocks[:, :, 48:176]
        qh = blocks[:, :, 16:48]
        parts = []
        for gb in range(8):
            reg = qs[:, :, (gb // 2) * 32:(gb // 2) * 32 + 32]
            low = (reg >> (4 * (gb & 1))) & 0x0F
            high = ((qh[:, :, 0:32] >> gb) & 1).astype(np.uint8) << 4
            codes = (low | high).astype(np.float32)
            val = (d[:, :, None] * sc[:, :, gb, None].astype(np.float32) * codes
                   - dmin[:, :, None] * mn[:, :, gb, None].astype(np.float32))
            parts.append(val)
        return np.concatenate(parts, axis=2).reshape(rows, k)
    if fmt == "ggml_q6_k":
        d = _f16(blocks[:, :, 208:210])
        parts = []
        for gb in range(8):
            half = gb >> 2
            qg = gb & 3
            ql = blocks[:, :, 64 * half:64 * half + 64]
            qh = blocks[:, :, 128 + 32 * half:128 + 32 * half + 64]
            sc = blocks[:, :, 192 + 8 * half:192 + 8 * half + 8].view(np.int8)
            shift = 0 if qg < 2 else 4
            off = 32 * (qg & 1)
            low = (ql[:, :, off:off + 32] >> shift) & 0x0F
            high = ((qh[:, :, 0:32] >> (2 * qg)) & 3).astype(np.uint8) << 4
            codes = (low | high).astype(np.float32) - 32.0
            s_lo = d * sc[:, :, 2 * qg].astype(np.float32)
            s_hi = d * sc[:, :, 2 * qg + 1].astype(np.float32)
            val_lo = codes[:, :, 0:16] * s_lo[:, :, None]
            val_hi = codes[:, :, 16:32] * s_hi[:, :, None]
            parts.append(np.concatenate([val_lo, val_hi], axis=2))
        return np.concatenate(parts, axis=2).reshape(rows, k)
    raise SystemExit(f"unsupported {fmt}")


def encode_bank_planes(x: np.ndarray, target: str):
    bits = {"q4_g64_fp16": 4, "q5_g64_fp16": 5, "q6_g64_fp16": 6}[target]
    rows, k = x.shape
    k_pad = (k + 127) // 128 * 128
    groups = k_pad // 64
    xp = np.zeros((rows, k_pad), dtype=np.float32)
    xp[:, :k] = x
    g = xp.reshape(rows, groups, 64)
    amax = np.max(np.abs(g), axis=2)
    scale = (amax / MAX_POS[bits]).astype(np.float16)
    scale_f = scale.astype(np.float32)
    safe = np.where(scale_f > 0, scale_f, 1.0)
    q = np.clip(np.round(g / safe[:, :, None]), -(1 << (bits - 1)), (1 << (bits - 1)) - 1)
    q = q.astype(np.int32)
    if bits == 4:
        code = (q + 8) ^ 8
    elif bits == 5:
        code = (q + 16) ^ 16
    else:
        code = (q + 32) ^ 32
    base = ((code[:, :, 0::2] & 0x0F) | ((code[:, :, 1::2] & 0x0F) << 4)).astype(np.uint8)
    for i in range(base.shape[2]):
        pass
    scale_bytes = scale.view(np.uint16).view(np.uint8)
    if bits == 5:
        hi = (code >> 4).astype(np.uint8)
        w = np.zeros((rows, groups, 8), dtype=np.uint8)
        for t in range(8):
            w[:, :, t // 8] = w[:, :, t // 8]
        # pair p = vi//2: bit 2*(p%4)+(vi%2)
        resh = hi.reshape(rows, groups, 8, 8)  # last dim: vi in 8-byte block
        bits_w = np.zeros(8, dtype=np.uint8)
        for vi in range(8):
            bits_w[vi] = 1 << vi
        high = np.zeros((rows, groups, 8), dtype=np.uint8)
        for j in range(8):
            val = np.zeros((rows, groups), dtype=np.uint8)
            for t in range(8):
                vi = j * 8 + t
                bitpos = 2 * ((vi // 2) % 4) + (vi % 2)
                val = val | (resh[:, :, j, t] << bitpos)
            high[:, :, j] = val
        return _planes(bits, rows, groups, base, high, scale_bytes)
    if bits == 6:
        hi = (code >> 4).astype(np.uint8)
        resh = hi.reshape(rows, groups, 16, 4)
        high = np.zeros((rows, groups, 16), dtype=np.uint8)
        for b in range(16):
            val = np.zeros((rows, groups), dtype=np.uint8)
            for t in range(4):
                val = val | (resh[:, :, b, t] << (2 * t))
            high[:, :, b] = val
        return _planes(bits, rows, groups, base, high, scale_bytes)
    return _planes(bits, rows, groups, base, np.zeros((rows, groups, 0), np.uint8),
                   scale_bytes)


def _planes(bits, rows, groups, base, high, scale_bytes):
    base_flat = base.reshape(rows, groups * 32)
    high_flat = (high.reshape(rows, groups * high.shape[2]) if bits != 4
                 else np.zeros((rows, 0), np.uint8))
    scale_flat = scale_bytes.reshape(rows, groups * 2)
    return base_flat.tobytes(), high_flat.tobytes(), scale_flat.tobytes()
