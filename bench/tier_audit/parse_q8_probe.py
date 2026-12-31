#!/usr/bin/env python3
"""Summarize NINFER_NAN_PROBE=1 `[linear]` lines by qtype / shape / token width.

`NINFER_NAN_PROBE=1` prints one line per public ops::linear call from
src/ops/linear/linear.cpp.  This parser is deliberately read-only and has no
third-party dependencies so the Phase-0 Q8 census runs on the lead's host next
to the existing serve runner.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

QTYPE_NAMES = {
    0: "q4_g64_fp16",
    1: "q5_g64_fp16",
    2: "q6_g64_fp16",
    3: "q8_g32_fp16",
    4: "bf16",
    5: "fp32",
    6: "int32",
    7: "nvfp4",
    8: "fp8_e4m3fn_row_bf16",
    24: "ggml_q8_0",
}

LINE_RE = re.compile(
    r"^\[linear\]\s+qtype=(\d+)\s+n=(\d+)\s+k=(\d+)\s+T=(\d+)\s+policy=(\d+)\s*$"
)


def parse_lines(lines: Iterable[str]) -> list[dict[str, int]]:
    records: list[dict[str, int]] = []
    for raw in lines:
        match = LINE_RE.match(raw.strip())
        if not match:
            continue
        qtype, n, k, tokens, policy = (int(value) for value in match.groups())
        records.append({"qtype": qtype, "n": n, "k": k, "T": tokens, "policy": policy})
    return records


def _weight_bytes_q8_0(n: int, k: int) -> int:
    """Bytes of the 34-byte/32-value GGML Q8_0 blocks of one [n,k] matrix."""
    if k % 32 != 0:
        return 0
    return n * (k // 32) * 34


def summarize_records(records: list[dict[str, int]], source: str = "") -> dict[str, Any]:
    calls_by_type: Counter[int] = Counter()
    macs_by_type: Counter[int] = Counter()
    t_by_type: dict[int, Counter[int]] = defaultdict(Counter)
    for record in records:
        qtype = record["qtype"]
        calls_by_type[qtype] += 1
        macs_by_type[qtype] += record["n"] * record["k"] * record["T"]
        t_by_type[qtype][record["T"]] += 1

    total_calls = len(records)
    total_macs = sum(macs_by_type.values())
    by_type = []
    for qtype in sorted(calls_by_type):
        by_type.append(
            {
                "qtype": qtype,
                "name": QTYPE_NAMES.get(qtype, f"unknown_{qtype}"),
                "calls": calls_by_type[qtype],
                "call_share": (calls_by_type[qtype] / total_calls) if total_calls else 0.0,
                "logical_macs": macs_by_type[qtype],
                "mac_share": (macs_by_type[qtype] / total_macs) if total_macs else 0.0,
                "T_histogram": {str(t): c for t, c in sorted(t_by_type[qtype].items())},
            }
        )

    q24 = [r for r in records if r["qtype"] == 24]
    shape_counts: Counter[tuple[int, int, int]] = Counter(
        (r["n"], r["k"], r["T"]) for r in q24
    )
    q24_by_t: Counter[int] = Counter(r["T"] for r in q24)
    q24_shapes = []
    for (n, k, tokens), count in sorted(shape_counts.items()):
        weight_bytes = _weight_bytes_q8_0(n, k)
        # The current SIMT kernel walks every column and rereads the row per
        # column; the column-scaled byte count is the logical weight traffic of
        # that arithmetic, not a DRAM measurement.
        col_weight_bytes = weight_bytes * tokens
        q24_shapes.append(
            {
                "n": n,
                "k": k,
                "T": tokens,
                "calls": count,
                "weight_bytes_per_call": weight_bytes,
                "logical_weight_column_bytes": col_weight_bytes * count,
                "logical_macs": n * k * tokens * count,
            }
        )

    q24_calls = len(q24)
    q24_macs = sum(r["n"] * r["k"] * r["T"] for r in q24)
    return {
        "source": source,
        "total_linear_calls": total_calls,
        "total_logical_macs": total_macs,
        "by_qtype": by_type,
        "qtype24": {
            "calls": q24_calls,
            "call_share": (q24_calls / total_calls) if total_calls else 0.0,
            "logical_macs": q24_macs,
            "mac_share": (q24_macs / total_macs) if total_macs else 0.0,
            "T_histogram": {str(t): c for t, c in sorted(q24_by_t.items())},
            "T_values": sorted(q24_by_t),
            "shapes": q24_shapes,
            "unique_shapes_nk": sorted({(s["n"], s["k"]) for s in q24_shapes}),
            "note": (
                "Probe covers ops::linear only; fused linear_add/linear_swiglu/"
                "linear_pair/dynamic_conv paths do not emit [linear] lines. "
                "qtype24 counts are a lower bound for dense GGML_Q8_0 usage."
            ),
        },
    }


def summarize_text(text: str, source: str = "") -> dict[str, Any]:
    return summarize_records(parse_lines(text.splitlines()), source)


def _iter_files(paths: Iterable[str]) -> Iterable[Path]:
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            for pattern in ("*.log", "*.txt", "*.out", "*.err"):
                yield from sorted(path.glob(pattern))
        else:
            yield path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="server log file(s) or directory")
    parser.add_argument("--json-out", type=Path, help="write the full JSON summary")
    parser.add_argument("--top", type=int, default=20, help="rows in the human table")
    args = parser.parse_args(argv)

    records: list[dict[str, int]] = []
    sources: list[str] = []
    for path in _iter_files(args.paths):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            print(f"warning: cannot read {path}: {exc}", file=sys.stderr)
            continue
        found = parse_lines(text.splitlines())
        if found:
            sources.append(str(path))
            records.extend(found)

    summary = summarize_records(records, ", ".join(sources))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"linear calls: {summary['total_linear_calls']}  files: {len(sources)}")
    print("qtype            calls   share    MAC share  T histogram")
    for row in summary["by_qtype"]:
        hist = ", ".join(
            f"{t}:{c}" for t, c in sorted(row["T_histogram"].items(), key=lambda kv: int(kv[0]))
        )
        print(
            f"{row['name']:<16} {row['calls']:>7}  {row['call_share'] * 100:6.2f}% "
            f"{row['mac_share'] * 100:8.2f}%  {hist}"
        )
    q24 = summary["qtype24"]
    print(
        f"qtype24 dense GGML_Q8_0: calls={q24['calls']} "
        f"call_share={q24['call_share'] * 100:.2f}% "
        f"mac_share={q24['mac_share'] * 100:.2f}% T={q24['T_values']}"
    )
    if q24["shapes"]:
        print("  N      K       T    calls    call-weight-MiB")
        for row in q24["shapes"][: args.top]:
            mib = row["logical_weight_column_bytes"] / (1024 * 1024)
            print(f"  {row['n']:<6} {row['k']:<7} {row['T']:<4} {row['calls']:>6}  {mib:>14.2f}")
        if len(q24["shapes"]) > args.top:
            print(f"  ... {len(q24['shapes']) - args.top} more shape rows (use --json-out)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
