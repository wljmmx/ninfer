#!/usr/bin/env python3
"""Compare greedy output and residual dumps of `--spec none` and `--spec mtp`.

Two subcommands, both offline (no GPU, stdlib only):

  ids-diff   NoneLog MtpLog
      Parse the `tokens      generated ids <...>` line from two CLI logs and report the
      common prefix, the first differing index (0-based), an alignment of the differing
      windows (difflib), and every mismatch index.

  dump-diff  NoneDir MtpDir [--layers 0,1,2,3]
      Compare `NINFER_RESIDUAL_DUMP` planes written by the first pass of each run. The
      MTP verify pass dumps `[rows, width]` planes (width = 8 for k7, or 4 with the
      adaptive low frame); ordinary decode dumps `[rows, 1]`. For every layer/stage
      present in both directories the MTP plane's column 0 is compared byte-for-byte
      with the single decode column, and the first differing layer/stage is reported.
      Use `--no-cuda-graph` with `NINFER_RESIDUAL_DUMP_ONLY=1` so both runs write their
      first verify-shaped pass (the dump synchronises the stream, which cannot happen
      inside a capture).

See docs/maintainer/mtp-greedy-vs-spec-none-divergence-2026-12-31.md for the commands.
"""
from __future__ import annotations

import argparse
import difflib
import re
import struct
import sys
from pathlib import Path

_GENERATED = re.compile(r"generated ids\s+(.*)$")
_DUMP = re.compile(r"res-l(\d+)-(.+)-(\d+)x(\d+)-(bf16|fp32)\.bin$")


def parse_ids(path: Path) -> list[int]:
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = _GENERATED.search(line)
        if m:
            return [int(tok) for tok in m.group(1).split()]
    raise SystemExit(f"no 'generated ids' line in {path}")


def cmd_ids(args: argparse.Namespace) -> int:
    none = parse_ids(Path(args.none_log))
    mtp = parse_ids(Path(args.mtp_log))
    limit = min(len(none), len(mtp))
    first = next((i for i in range(limit) if none[i] != mtp[i]), None)
    print(f"none: {len(none)} ids   mtp: {len(mtp)} ids")
    if first is None:
        print(f"identical on the common {limit} ids")
        return 0
    print(f"common prefix: {first} ids (indices 0..{first - 1})")
    print(f"first differing index: {first} (1-based token {first + 1})")
    print(f"  none[{first}]={none[first]}  mtp[{first}]={mtp[first]}")
    lo = max(0, first - 6)
    hi = min(limit, first + 24)
    print(f"none[{lo}:{hi}]: {' '.join(map(str, none[lo:hi]))}")
    print(f"mtp [{lo}:{hi}]: {' '.join(map(str, mtp[lo:hi]))}")
    sm = difflib.SequenceMatcher(a=none, b=mtp, autojunk=False)
    print("alignment around the first mismatch (none -> mtp):")
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if i2 < first - 2 or j1 > first + 80:
            continue
        print(f"  {tag}: none[{i1}:{i2}] -> mtp[{j1}:{j2}]")
    mismatches = [i for i in range(limit) if none[i] != mtp[i]]
    print(f"mismatched aligned indices: {len(mismatches)} of {limit} "
          f"(first={mismatches[0]}, last={mismatches[-1]})")
    return 1


def load_dumps(directory: Path) -> dict[tuple[int, str], tuple[int, int, int, Path]]:
    out: dict[tuple[int, str], tuple[int, int, int, Path]] = {}
    for path in sorted(directory.glob("res-l*-*.bin")):
        m = _DUMP.search(path.name)
        if not m:
            continue
        layer, stage = int(m.group(1)), m.group(2)
        rows, cols, width = int(m.group(3)), int(m.group(4)), 2 if m.group(5) == "bf16" else 4
        out[(layer, stage)] = (rows, cols, width, path)
    return out


def bf16_values(raw: bytes, limit: int) -> list[float]:
    out = []
    for i in range(0, min(len(raw), limit * 2), 2):
        bits = raw[i] | (raw[i + 1] << 8)
        out.append(struct.unpack("<f", struct.pack("<I", bits << 16))[0])
    return out


def cmd_dump(args: argparse.Namespace) -> int:
    none_dir, mtp_dir = Path(args.none_dir), Path(args.mtp_dir)
    none = load_dumps(none_dir)
    mtp = load_dumps(mtp_dir)
    if not none or not mtp:
        raise SystemExit(f"no residual dump planes found (none={len(none)}, mtp={len(mtp)})")
    layers = None
    if args.layers:
        layers = {int(x) for x in args.layers.split(",") if x.strip() != ""}
    common = sorted(set(none) & set(mtp), key=lambda k: (k[0], k[1]))
    if layers is not None:
        common = [k for k in common if k[0] in layers]
    if not common:
        raise SystemExit("no layer/stage present in both dump directories")
    first_diff = None
    for layer, stage in common:
        n_rows, n_cols, n_width, n_path = none[(layer, stage)]
        m_rows, m_cols, m_width, m_path = mtp[(layer, stage)]
        if n_rows != m_rows:
            print(f"l{layer} {stage}: row mismatch none={n_rows} mtp={m_rows} (skipped)")
            continue
        n_bytes = n_path.read_bytes()
        m_bytes = m_path.read_bytes()
        col_bytes = n_rows * n_width
        if len(n_bytes) < col_bytes or len(m_bytes) < col_bytes:
            print(f"l{layer} {stage}: short file (skipped)")
            continue
        a = n_bytes[:col_bytes]
        b = m_bytes[:col_bytes]  # column 0 of the verify rectangle, same rows
        if a == b:
            continue
        ndiff = sum(1 for x, y in zip(a, b) if x != y)
        detail = ""
        if n_width == 2:
            va, vb = bf16_values(a, n_rows), bf16_values(b, n_rows)
            delta = [abs(x - y) for x, y in zip(va, vb) if x == x and y == y]
            if delta:
                worst = max(range(len(delta)), key=lambda i: delta[i])
                detail = (f", max |bf16 delta|={delta[worst]:.6g} at row {worst} "
                          f"(none={va[worst]:.6g}, mtp={vb[worst]:.6g})")
        print(f"l{layer} {stage}: DIFF col0 (none {n_rows}x{n_cols}, mtp {m_rows}x{m_cols}), "
              f"{ndiff} differing bytes of {col_bytes}{detail}")
        if first_diff is None:
            first_diff = (layer, stage)
            print(f"first differing stage: layer {layer} {stage}")
            pos = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
            print(f"  first differing byte offset {pos} (bf16 row {pos // n_width}): "
                  f"none={a[pos:pos + 8].hex()} mtp={b[pos:pos + 8].hex()}")
    if first_diff is None:
        print(f"column 0 identical in all {len(common)} common layer/stage planes")
        return 0
    return 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ids-diff")
    p.add_argument("none_log")
    p.add_argument("mtp_log")
    p.set_defaults(func=cmd_ids)
    p = sub.add_parser("dump-diff")
    p.add_argument("none_dir")
    p.add_argument("mtp_dir")
    p.add_argument("--layers", default="")
    p.set_defaults(func=cmd_dump)
    args = ap.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
