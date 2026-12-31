#!/usr/bin/env python3
"""Build/run the standalone GGML Q8_0 SIMT baseline microbenchmark.

The .cu helper includes the production `ops/linear/ggml/ggml_gemv.cuh` and
repeats the shipped warp-per-row launch geometry (four warps per block, one
warp per output row, one lane per 32-value group). It is a development
instrument only; it is not a CMake target and it never changes engine code.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import shutil
import subprocess
import sys
from typing import Any

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
SOURCE = SCRIPT_DIR / "ggml_q8_simt_microbench.cu"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=pathlib.Path, required=True, help="directory for binary/CSV/JSON")
    parser.add_argument("--nvcc", default=os.environ.get("CUDACXX", "nvcc"))
    parser.add_argument("--arch", default="sm_89")
    parser.add_argument("--shapes", default="", help="comma-separated NxK list, e.g. 5120x5120,2048x5120")
    parser.add_argument("--tokens", default="1,2,4,8,16,32,64")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--bin", type=pathlib.Path, help="existing microbench executable")
    parser.add_argument("--no-build", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def parse_shapes(text: str) -> list[tuple[int, int]]:
    shapes: list[tuple[int, int]] = []
    for item in text.split(","):
        item = item.strip().lower()
        if not item:
            continue
        sep = "x" if "x" in item else "*"
        if sep not in item:
            raise SystemExit(f"bad shape {item!r}; expected NxK")
        left, right = item.split(sep, 1)
        shapes.append((int(left), int(right)))
    return shapes


def build(args: argparse.Namespace, binary: pathlib.Path) -> None:
    command = [
        args.nvcc, "-O3", "-std=c++20", f"-arch={args.arch}",
        "--expt-relaxed-constexpr", "-I", str(REPO_ROOT / "src"),
        str(SOURCE), "-o", str(binary),
    ]
    if args.dry_run:
        print("compile:", subprocess.list2cmdline(command))
        return
    completed = subprocess.run(command, cwd=str(REPO_ROOT), check=False)
    if completed.returncode != 0:
        raise SystemExit(f"nvcc failed with exit code {completed.returncode}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    shapes = parse_shapes(args.shapes)
    if not shapes:
        shapes = [(5120, 5120)]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    binary = (args.bin or (output / "ggml_q8_simt_microbench.exe")).resolve()
    if not args.no_build and not args.bin:
        build(args, binary)
    if args.dry_run:
        for n, k in shapes:
            run_cmd = [str(binary), "--rows", str(n), "--k", str(k), "--tokens", args.tokens,
                       "--warmup", str(args.warmup), "--repeat", str(args.repeat),
                       "--csv", str(output / f"ggml_q8_simt_n{n}_k{k}.csv")]
            print("run:", subprocess.list2cmdline(run_cmd))
        return 0
    if not binary.exists():
        raise SystemExit(f"microbench binary not found: {binary}; run without --no-build or pass --bin")

    rows: list[dict[str, Any]] = []
    for n, k in shapes:
        csv_path = output / f"ggml_q8_simt_n{n}_k{k}.csv"
        command = [
            str(binary), "--rows", str(n), "--k", str(k), "--tokens", args.tokens,
            "--warmup", str(args.warmup), "--repeat", str(args.repeat), "--csv", str(csv_path),
        ]
        completed = subprocess.run(command, cwd=str(REPO_ROOT), check=False)
        if completed.returncode != 0:
            raise SystemExit(f"microbench failed for {n}x{k} (exit {completed.returncode})")
        if csv_path.exists():
            with csv_path.open(newline="", encoding="utf-8") as handle:
                for item in csv.DictReader(handle):
                    row = {key: (float(value) if key not in ("rows", "k", "T") else int(float(value))) for key, value in item.items()}
                    row["rows"] = n
                    row["k"] = k
                    rows.append(row)
    payload = {"shapes": [{"n": n, "k": k} for n, k in shapes], "tokens": args.tokens, "arch": args.arch, "rows": rows}
    (output / "microbench.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {output / 'microbench.json'} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
