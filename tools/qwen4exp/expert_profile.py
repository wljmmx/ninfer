#!/usr/bin/env python3
"""Merge and evaluate ninfer expert routing profiles (P4.2d).

The engine's offline hot-set profile is written by NINFER_EXPERT_PROFILE_DUMP at process
exit (see `dump_profiles()` in
`src/models/common/text_arch/execution/expert_stream.cpp`): a headerless little-endian
float32 matrix, one row per expert-stream bank (gate/up/down per layer, in bank-id order)
and one float per expert id (the bank's routing frequency). `NINFER_EXPERT_PROFILE`
consumes it by ranking every row descending and freezing each run's top `capacity`.

One profile therefore describes one prompt at one generation length. A permanent seat
plan has to survive prompts and lengths it was not captured from, which is what this
tool builds and measures:

  * `merge`       elementwise-sum several dumps into one profile (the sum is still a
                  routing-frequency matrix, so the engine's ranking consumes it directly).
  * `coverage`    score a profile (or a merged one) against routing dumps from OTHER
                  runs: the fraction of a run's route mass that the profile's top-K seats
                  would hold. This is the quantity P4.2d's acceptance is written in.
  * `info`        print the matrix shape and per-row trip counts.

Shapes are not stored in the file. A 48-layer / 3-matrix / 512-expert artifact dumps
144 x 512 x 4 = 294,912 bytes; pass `--width` for a different expert count.

Usage:
  python tools/qwen4exp/expert_profile.py info .temp/p37/profile3.bin
  python tools/qwen4exp/expert_profile.py merge -o .temp/p42d/merged.bin \
      .temp/p37/profile3.bin .temp/p37/profile_long.bin .temp/p37/profile_compiler.bin
  python tools/qwen4exp/expert_profile.py coverage .temp/p42d/merged.bin \
      --routes .temp/p37/profile_long.bin --routes .temp/p37/profile_compiler.bin --k 171

CPU-only: this never loads a model, so it is safe to run while a GPU arm is not.
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

DEFAULT_WIDTH = 512
MATRICES_PER_LAYER = 3


def load_rows(path: Path, width: int) -> list[list[float]]:
    """Load one profile dump as rows of `width` little-endian float32 values."""
    raw = path.read_bytes()
    row_bytes = width * 4
    if row_bytes == 0 or len(raw) % row_bytes != 0:
        raise SystemExit(
            f"{path}: {len(raw)} bytes is not a whole number of {width}-float rows "
            f"(row = {row_bytes} bytes); pass --width for a different expert count"
        )
    if not raw:
        raise SystemExit(f"{path}: empty profile")
    fmt = f"<{width}f"
    return [list(struct.unpack_from(fmt, raw, offset)) for offset in range(0, len(raw), row_bytes)]


def write_rows(path: Path, rows: list[list[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        for row in rows:
            handle.write(struct.pack(f"<{len(row)}f", *row))


def command_info(args: argparse.Namespace) -> int:
    for name in args.files:
        path = Path(name)
        rows = load_rows(path, args.width)
        trip_rows = sum(1 for row in rows if sum(row) > 0)
        total = sum(sum(row) for row in rows)
        print(f"{path}: {len(rows)} rows x {args.width} experts, {trip_rows} rows with routing, "
              f"{total:.1f} routed-matrix count total")
        if args.banks and len(rows) > args.banks:
            first = [f"{sum(row):.0f}" for row in rows[:args.banks]]
            print(f"  first {args.banks} row totals: {' '.join(first)}")
    return 0


def command_merge(args: argparse.Namespace) -> int:
    inputs = [Path(name) for name in args.inputs]
    if not inputs:
        raise SystemExit("merge needs at least one input profile")
    width = args.width
    merged: list[list[float]] | None = None
    for path in inputs:
        rows = load_rows(path, width)
        if merged is None:
            merged = rows
            continue
        if len(rows) != len(merged):
            raise SystemExit(f"{path}: {len(rows)} rows, expected {len(merged)}; profiles must "
                             "come from the same artifact")
        for target, source in zip(merged, rows):
            for index, value in enumerate(source):
                target[index] += value
    assert merged is not None
    output = Path(args.output)
    if output.exists() and not args.force:
        raise SystemExit(f"{output} exists; pass --force to replace it")
    write_rows(output, merged)
    nonempty = sum(1 for row in merged if sum(row) > 0)
    print(f"merged {len(inputs)} profile(s) -> {output} "
          f"({len(merged)} rows x {width} experts, {nonempty} rows with routing)")
    return 0


def _top_indexes(row: list[float], k: int) -> list[int]:
    order = sorted(range(len(row)), key=lambda index: row[index], reverse=True)
    return order[: max(0, min(k, len(order)))]


def _coverage(rank_row: list[float], mass_row: list[float], k: int) -> float | None:
    total = sum(mass_row)
    if total <= 0:
        return None
    seated = set(_top_indexes(rank_row, k))
    return sum(mass_row[index] for index in seated) / total


def _layer_merged(rows: list[list[float]]) -> list[list[float]]:
    """Rank/mass per layer: max over the layer's gate/up/down matrices.

    The three matrices of one layer route to the same expert ids (the router decides who
    is hot, not the matrix), so this makes the per-layer coverage reading easier to compare
    with the P3.7 tables. The engine itself ranks each bank separately; `--per-matrix`
    reports that exact form.
    """
    layers: list[list[float]] = []
    for start in range(0, len(rows) - MATRICES_PER_LAYER + 1, MATRICES_PER_LAYER):
        group = rows[start:start + MATRICES_PER_LAYER]
        layers.append([max(values) for values in zip(*group)])
    return layers


def command_coverage(args: argparse.Namespace) -> int:
    profile = load_rows(Path(args.profile), args.width)
    routes = [load_rows(Path(name), args.width) for name in args.routes]
    for route_path, route_rows in zip(args.routes, routes):
        if len(route_rows) != len(profile):
            raise SystemExit(f"{route_path}: {len(route_rows)} rows, expected {len(profile)}")

    def collect(layer_merged: bool) -> tuple[float, float, int]:
        rank_rows = _layer_merged(profile) if layer_merged else profile
        values: list[float] = []
        for route_rows in routes:
            mass_rows = _layer_merged(route_rows) if layer_merged else route_rows
            for rank_row, mass_row in zip(rank_rows, mass_rows):
                value = _coverage(rank_row, mass_row, args.k)
                if value is not None:
                    values.append(value)
        if not values:
            return 0.0, 0.0, 0
        return sum(values) / len(values), min(values), len(values)

    layer_mean, layer_min, layer_count = collect(True)
    matrix_mean, matrix_min, matrix_count = collect(False)
    print(f"profile {args.profile} vs {len(routes)} route set(s), K={args.k}")
    print(f"  layer-merged : mean {layer_mean * 100:6.2f}%  min {layer_min * 100:6.2f}%  "
          f"({layer_count} layer readings)")
    print(f"  per-matrix   : mean {matrix_mean * 100:6.2f}%  min {matrix_min * 100:6.2f}%  "
          f"({matrix_count} bank readings)  [engine ranking form]")
    if args.require is not None:
        if layer_mean < args.require:
            print(f"FAIL: layer-merged coverage {layer_mean * 100:.2f}% < required "
                  f"{args.require * 100:.2f}%")
            return 1
        print(f"OK: layer-merged coverage {layer_mean * 100:.2f}% >= required "
              f"{args.require * 100:.2f}%")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH,
                        help=f"experts per bank row (default {DEFAULT_WIDTH})")
    parser.add_argument("--ballast-gib", type=float, default=2.5,
                        help="host ballast held for the process lifetime (default 2.5 GiB, "
                             "see the P4.2d protocol; pass 0 to disable)")
    subparsers = parser.add_subparsers(dest="command", required=True)

    info = subparsers.add_parser("info", help="shape and routing totals of profile dumps")
    info.add_argument("files", nargs="+")
    info.add_argument("--banks", type=int, default=0, help="also print the first N row totals")
    info.set_defaults(func=command_info)

    merge = subparsers.add_parser("merge", help="elementwise-sum profile dumps")
    merge.add_argument("-o", "--output", required=True)
    merge.add_argument("--force", action="store_true")
    merge.add_argument("inputs", nargs="+")
    merge.set_defaults(func=command_merge)

    coverage = subparsers.add_parser("coverage", help="score a profile against route dumps")
    coverage.add_argument("profile")
    coverage.add_argument("--routes", action="append", required=True,
                          help="routing dump from a run the profile was NOT captured from")
    coverage.add_argument("-k", "--k", type=int, default=171,
                          help="seats per layer considered (default 171, the P3.7 pool)")
    coverage.add_argument("--require", type=float, default=None,
                          help="fail unless mean layer-merged coverage reaches this fraction")
    coverage.set_defaults(func=command_coverage)
    return parser


def main(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)
    # P4.2d ballast. A dump is tiny (144x512 float32), but the runs that produce them are not:
    # without an explicit reserve a host memory peak surfaces as a `std::bad_alloc` in the middle
    # of a capture run and leaves a half-written dump. Holding 2.5 GiB for the whole process makes
    # that budget explicit and fails at startup instead, on the machine that cannot back it.
    if args.ballast_gib > 0.0:
        ballast = bytearray(int(args.ballast_gib * (1024 ** 3)))
        stride = 4096
        ballast[::stride] = b"\x01" * ((len(ballast) + stride - 1) // stride)
        # Held until main returns, i.e. across the whole merge/coverage run.
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
