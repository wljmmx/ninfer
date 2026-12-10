# -*- coding: utf-8 -*-
"""Steps 1-3 for the native expert encoder: bit ordering from the engine's decode atoms, a numpy
encoder for q4_g64/q5_g64/q6_g64 row-split planes, and a round-trip self-check.

Ordering (from src/ops/common/quant/integer.cuh):
* q4: value i -> byte i//2, low nibble for even i, high nibble for odd i; nib = (s+8)^8.
* q5: same pair layout; high plane: pair p -> high[p//4], bit 2*(p%4) for even value,
  2*(p%4)+1 for odd value; code5 = (s+16)^16 (low nibble + 1 high bit).
* q6: value i -> codes[i//2] nibble; 2 high bits of code6=(s+32)^32 go to high plane bit
  2*i (little endian): high[(2*i)//8] bits (2*i)%8.
Scale: fp16 per 64-value group, symmetric amax / max_positive_code (7/15/31).
"""
from __future__ import annotations

import numpy as np

MAX_POS = {4: 7, 5: 15, 6: 31}


def quantize_group(x: np.ndarray, bits: int) -> tuple[np.ndarray, np.float16]:
    amax = float(np.max(np.abs(x)))
    scale = np.float16(amax / MAX_POS[bits] if amax > 0 else 1.0)
    q = np.round(x / float(scale)).astype(np.int32)
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    return np.clip(q, lo, hi), scale


def encode_planes(x: np.ndarray, bits: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """x: (n, k) float32; returns (base, high, scale planes, payload bytes)."""
    n, k = x.shape
    k_pad = (k + 127) // 128 * 128
    g = 64
    groups = k_pad // g
    base = np.zeros((n, groups * (g // 2)), dtype=np.uint8)
    high_bytes = 0 if bits == 4 else (g * (bits - 4) // 8)
    high = np.zeros((n, groups * high_bytes), dtype=np.uint8)
    scales = np.zeros((n, groups), dtype=np.uint16)
    xp = np.zeros((n, k_pad), dtype=np.float32)
    xp[:, :k] = x
    for r in range(n):
        for gi in range(groups):
            vals = xp[r, gi * g:(gi + 1) * g]
            q, sc = quantize_group(vals, bits)
            scales[r, gi] = int(sc.view(np.uint16))
            if bits == 4:
                code = (q + 8) ^ 8
            elif bits == 5:
                code = (q + 16) ^ 16
            else:
                code = (q + 32) ^ 32
            for vi in range(g):
                c = int(code[vi])
                b = vi // 2
                if vi % 2 == 0:
                    base[r, gi * 32 + b] |= c & 0x0F
                else:
                    base[r, gi * 32 + b] |= (c & 0x0F) << 4
                if bits == 5:
                    p = b  # pair index within group (0..31)
                    hbyte = gi * 8 + (p >> 2)
                    bit = 2 * (p & 3) + (vi % 2)
                    high[r, hbyte] |= ((c >> 4) & 1) << bit
                elif bits == 6:
                    hpos = 2 * vi
                    high[r, gi * 16 + (hpos >> 3)] |= ((c >> 4) & 3) << (hpos & 7)
    return base, high, scales, groups


def decode_planes(base, high, scales, bits, n, k) -> np.ndarray:
    k_pad = (k + 127) // 128 * 128
    groups = k_pad // 64
    out = np.zeros((n, k_pad), dtype=np.float32)
    for r in range(n):
        for gi in range(groups):
            sc_bits = int(scales[r, gi])
            sc = float(np.frombuffer(np.uint16(sc_bits).tobytes(), dtype=np.float16)[0])
            for vi in range(64):
                b = vi // 2
                byte = base[r, gi * 32 + b]
                nib = (byte & 0x0F) if vi % 2 == 0 else (byte >> 4)
                if bits == 4:
                    code = nib
                elif bits == 5:
                    p = b
                    hb = high[r, gi * 8 + (p >> 2)]
                    bit = 2 * (p & 3) + (vi % 2)
                    code = nib | (((hb >> bit) & 1) << 4)
                else:
                    hpos = 2 * vi
                    hb = high[r, gi * 16 + (hpos >> 3)]
                    code = nib | ((((hb >> (hpos & 7)) & 3)) << 4)
                bias = 1 << (bits - 1)
                s = (int(code) ^ bias) - bias
                out[r, gi * 64 + vi] = s * sc
    return out[:, :k]


def main() -> int:
    rng = np.random.default_rng(7)
    for bits, name in ((4, "q4_g64"), (5, "q5_g64"), (6, "q6_g64")):
        x = (rng.standard_normal((4, 512)) * 0.05).astype(np.float32)
        base, high, scales, groups = encode_planes(x, bits)
        back = decode_planes(base, high, scales, bits, 4, 512)
        err = np.abs(back - x)
        step = float(np.max(np.abs(x))) / MAX_POS[bits]
        print(f"{name}: payload/base={base.nbytes}B high={high.nbytes}B scale={scales.nbytes}B "
              f"max_err={err.max():.3e} mean_err={err.mean():.3e} quant_step={step:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
