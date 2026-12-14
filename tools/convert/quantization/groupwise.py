"""Grouped symmetric quantization used by NInfer artifact converters.

The persistent numeric format fixes the code range, group size, and binary16
scale.  Model-specific recipes decide which tensors use those formats; this
module only performs the registered numeric transform.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from tools.artifact.layouts import (
    row_split_geometry,
)
from tools.artifact.formats import QuantFormat, get_format

_FP16_MIN_SUBNORMAL = 2.0**-24


@dataclass(frozen=True, slots=True)
class QuantizedMatrix:
    """Physical code groups and binary16 scales for one logical matrix."""

    codes: torch.Tensor
    scales: torch.Tensor


def _canonical_scale_words(
    max_abs: torch.Tensor,
    qmax: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return canonical binary16 scales and binary32 reciprocals on the host.

    CUDA division is not correctly rounded at every binary16 scale boundary.
    The host oracle performs the specified division in binary64, explicitly
    rounds through binary32 and binary16, then computes the reciprocal in the
    same way.  A binary32 input divided by these small integer denominators has
    enough binary64 precision for the final binary32 rounding to be exact.
    """

    host_max = max_abs.detach().cpu().numpy().astype(np.float32, copy=False)
    if not np.isfinite(host_max).all():
        raise ValueError("grouped quantization source contains NaN or infinity")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        raw_scale = (host_max.astype(np.float64) / float(qmax)).astype(np.float32)
        scale = raw_scale.astype(np.float16)
    underflow = (scale == 0) & (host_max > 0)
    if underflow.any():
        scale = scale.copy()
        scale[underflow] = np.array(_FP16_MIN_SUBNORMAL, dtype=np.float16)
    if np.any((host_max > 0) & (~np.isfinite(scale) | (scale <= 0))):
        raise ValueError("grouped quantization scale is not finite and positive")

    reciprocal = np.zeros(host_max.shape, dtype=np.float32)
    positive = scale > 0
    reciprocal[positive] = (1.0 / scale[positive].astype(np.float64)).astype(np.float32)
    return torch.from_numpy(scale), torch.from_numpy(reciprocal)


def pick_device(preferred: str | torch.device = "cuda") -> torch.device:
    device = torch.device(preferred)
    if device.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return device


def quantize_matrix(
    weight: torch.Tensor,
    format: str | QuantFormat,
    *,
    device: str | torch.device | None = None,
) -> QuantizedMatrix:
    """Quantize logical ``[N,K]`` values, including registered K padding.

    Scales are rounded to binary16 before codes are selected because those are
    the exact scales consumed after loading.  Padding values are zero and do
    not affect a partially populated final group.
    """

    spec = get_format(format) if isinstance(format, str) else format
    if not isinstance(spec, QuantFormat):
        raise ValueError("grouped quantization requires a quantized numeric format")
    if weight.dim() != 2:
        raise ValueError(
            f"grouped quantization requires rank 2, got {tuple(weight.shape)}"
        )
    if not weight.dtype.is_floating_point:
        raise TypeError(f"weight must be floating point, got {weight.dtype}")

    geometry = row_split_geometry(spec, weight.shape)
    target = pick_device() if device is None else pick_device(device)
    logical = weight.detach().to(device=target, dtype=torch.float32)
    if geometry.k_pad != geometry.k:
        physical = torch.zeros(
            (geometry.n, geometry.k_pad), dtype=torch.float32, device=target
        )
        physical[:, : geometry.k].copy_(logical)
        logical = physical

    grouped = logical.reshape(geometry.n, geometry.groups_per_row, spec.group_size)
    max_abs = grouped.abs().amax(dim=2)
    host_scales, host_reciprocal = _canonical_scale_words(max_abs, spec.qmax)
    scales = host_scales.to(target)
    reciprocal = host_reciprocal.to(target)
    codes = torch.clamp(
        torch.round(grouped * reciprocal.unsqueeze(-1)), spec.qmin, spec.qmax
    ).to(torch.int8)
    return QuantizedMatrix(codes=codes, scales=scales)


def _canonical_from_scale(
    candidate: torch.Tensor, max_abs: torch.Tensor, target: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Round a candidate FP32 scale to the stored binary16 word and derive its reciprocal."""
    host_scale = candidate.detach().cpu().numpy().astype(np.float32)
    host_max = max_abs.detach().cpu().numpy().astype(np.float32)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        scale16 = host_scale.astype(np.float16)
    underflow = (scale16 == 0) & (host_max > 0)
    if underflow.any():
        scale16 = scale16.copy()
        scale16[underflow] = np.array(_FP16_MIN_SUBNORMAL, dtype=np.float16)
    scales = torch.from_numpy(scale16).to(target)
    reciprocal = torch.zeros(scales.shape, dtype=torch.float32, device=target)
    positive = scales.float() > 0
    reciprocal[positive] = 1.0 / scales.float()[positive]
    return scales, reciprocal


def quantize_matrix_mse(
    weight: torch.Tensor,
    format: str | QuantFormat,
    *,
    device: str | torch.device | None = None,
    rows_per_chunk: int = 4096,
) -> QuantizedMatrix:
    """Grouped symmetric quantization with a per-group MSE-optimal binary16 scale.

    ``quantize_matrix`` takes the abs-max scale, which is safe but not MSE-optimal: the largest
    magnitude in a group pins the step even when it is an outlier. The upstream Qwen4 proposal head
    (and the full-vocabulary Q4 draft head generally) is built with ``grouped_mse``: the stored
    binary16 scale is the one that minimises the group's squared reconstruction error. This is a 1D
    search over a few candidates per group (abs-max, shrunken abs-max and fixed-point updates of
    sum(x*k)/sum(k*k)); codes are then rounded against the chosen stored scale. It is exact in the
    stored-scale arithmetic: every candidate is rounded through binary16 before it is scored, so the
    chosen scale is the one the loader will actually apply.
    """
    spec = get_format(format) if isinstance(format, str) else format
    if not isinstance(spec, QuantFormat):
        raise ValueError("grouped quantization requires a quantized numeric format")
    if weight.dim() != 2:
        raise ValueError(
            f"grouped quantization requires rank 2, got {tuple(weight.shape)}"
        )
    if not weight.dtype.is_floating_point:
        raise TypeError(f"weight must be floating point, got {weight.dtype}")
    geometry = row_split_geometry(spec, weight.shape)
    target = pick_device() if device is None else pick_device(device)
    logical = weight.detach().to(device=target, dtype=torch.float32)
    if geometry.k_pad != geometry.k:
        physical = torch.zeros(
            (geometry.n, geometry.k_pad), dtype=torch.float32, device=target
        )
        physical[:, : geometry.k].copy_(logical)
        logical = physical
    grouped = logical.reshape(geometry.n, geometry.groups_per_row, spec.group_size)
    codes_out = torch.empty(
        grouped.shape, dtype=torch.int8, device=target
    )
    scales_out = torch.empty(
        (geometry.n, geometry.groups_per_row), dtype=torch.float16, device=target
    )

    def score(x: torch.Tensor, scales: torch.Tensor, max_abs: torch.Tensor):
        reciprocal = torch.zeros_like(scales, dtype=torch.float32)
        positive = scales > 0
        reciprocal[positive] = 1.0 / scales[positive]
        codes = torch.clamp(
            torch.round(x * reciprocal.unsqueeze(-1)), spec.qmin, spec.qmax
        ).to(torch.int8)
        residual = x - codes.float() * scales.unsqueeze(-1)
        mse = residual.pow(2).sum(dim=-1)
        return codes, mse

    for begin in range(0, geometry.n, rows_per_chunk):
        end = min(geometry.n, begin + rows_per_chunk)
        x = grouped[begin:end]
        max_abs = x.abs().amax(dim=2)
        safe = torch.where(max_abs > 0, max_abs, torch.ones_like(max_abs))
        base = safe / float(spec.qmax)
        best_scales, best_codes, best_mse = None, None, None
        candidates = [base * factor for factor in (1.0, 0.95, 0.90, 0.85, 0.80, 1.05)]
        scale = base
        for _ in range(2):
            codes, mse = score(x, scale, max_abs)
            numer = (x * codes.float()).sum(dim=-1)
            denom = (codes.float() * codes.float()).sum(dim=-1)
            updated = torch.where(denom > 0, numer / denom, scale)
            candidates.append(updated)
            scale = updated
        for candidate in candidates:
            scales, _ = _canonical_from_scale(candidate, max_abs, target)
            scales_f32 = scales.float()
            codes, mse = score(x, scales_f32, max_abs)
            if best_mse is None:
                best_scales, best_codes, best_mse = scales, codes, mse
            else:
                better = mse < best_mse
                best_mse = torch.where(better, mse, best_mse)
                best_scales = torch.where(better, scales, best_scales)
                best_codes = torch.where(better.unsqueeze(-1), codes, best_codes)
        codes_out[begin:end] = best_codes
        scales_out[begin:end] = best_scales
    return QuantizedMatrix(codes=codes_out, scales=scales_out)
