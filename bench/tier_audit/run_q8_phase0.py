#!/usr/bin/env python3
"""Q8 TC Phase 0 census orchestrator (read-only; default remains untouched).

Runs the C8 262K serve arms `--spec none` and `--spec mtp --draft-tokens
1/3/7` with `NINFER_NAN_PROBE=1`, collects the qtype=24 dense GGML_Q8_0 N/K/T
distribution from each server log, and optionally builds/runs the standalone
SIMT baseline microbenchmark on the observed qtype24 shapes.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
from typing import Any

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", type=pathlib.Path, required=True)
    parser.add_argument("--artifact", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--arms", default="none,mtp:1,mtp:3,mtp:7",
                        help="comma list: none or mtp:K")
    parser.add_argument("--mode", choices=("census", "perf", "both"), default="census")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-context", type=int, default=262144)
    parser.add_argument("--max-tokens", type=int, default=32,
                        help="census: small main-token budget; perf: use --perf-tokens")
    parser.add_argument("--perf-tokens", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--warmup-rounds", type=int, default=0)
    parser.add_argument("--vision", action="store_true")
    parser.add_argument("--prompt-file", type=pathlib.Path)
    parser.add_argument("--env", action="append", default=[])
    parser.add_argument("--extra-arg", action="append", default=[])
    parser.add_argument("--microbench", action="store_true",
                        help="after census, build/run bench/tier_audit/ggml_q8_simt_microbench.cu on observed shapes")
    parser.add_argument("--microbench-tokens", default="1,2,4,8,16,32,64")
    parser.add_argument("--nvcc", default="nvcc")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def parse_arms(text: str) -> list[tuple[str, int]]:
    arms: list[tuple[str, int]] = []
    for item in text.split(","):
        item = item.strip().lower()
        if not item:
            continue
        if item == "none":
            arms.append(("none", 0))
            continue
        if item.startswith("mtp:"):
            arms.append(("mtp", int(item.split(":", 1)[1])))
            continue
        if item.startswith("dflash2:"):
            arms.append(("dflash2", int(item.split(":", 1)[1])))
            continue
        raise SystemExit(f"bad arm {item!r}; expected none, mtp:K, or dflash2:K")
    return arms


def arm_name(spec: str, draft: int) -> str:
    return spec if spec == "none" else f"{spec}{draft}"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    arms = parse_arms(args.arms)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    phases = ["census", "perf"] if args.mode == "both" else [args.mode]
    runner = SCRIPT_DIR / "run_serve_ab.py"
    results: list[dict[str, Any]] = []

    for phase in phases:
        for spec, draft in arms:
            label = arm_name(spec, draft)
            arm_dir = output / f"{phase}_{label}_c{args.concurrency}"
            command = [
                sys.executable, str(runner),
                "--serve", str(args.serve), "--artifact", str(args.artifact),
                "--output", str(arm_dir), "--concurrency", str(args.concurrency),
                "--spec", spec, "--max-context", str(args.max_context),
                "--max-tokens", str(args.max_tokens if phase == "census" else args.perf_tokens),
                "--rounds", str(args.rounds), "--warmup-rounds", str(args.warmup_rounds),
            ]
            if spec != "none":
                command.extend(["--draft-tokens", str(draft)])
            if phase == "census":
                command.append("--probe")
            if args.vision:
                command.append("--vision")
            if args.prompt_file:
                command.extend(["--prompt-file", str(args.prompt_file)])
            for item in args.env:
                command.extend(["--env", item])
            for item in args.extra_arg:
                command.extend(["--extra-arg", item])
            if args.overwrite:
                command.append("--overwrite")
            if args.dry_run:
                command.append("--dry-run")
            print("run:", subprocess.list2cmdline(command), flush=True)
            if args.dry_run:
                continue
            completed = subprocess.run(command, cwd=str(REPO_ROOT), check=False)
            summary_path = arm_dir / "summary.json"
            entry: dict[str, Any] = {
                "phase": phase, "arm": label, "spec": spec, "draft_tokens": draft,
                "concurrency": args.concurrency, "output": str(arm_dir),
                "returncode": completed.returncode, "summary_exists": summary_path.exists(),
            }
            if summary_path.exists():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                probe = summary.get("probe") or {}
                q24 = probe.get("qtype24") or {}
                entry.update({
                    "aggregate_decode_tok_s": (summary.get("metrics") or {}).get("aggregate_decode_tok_s"),
                    "acceptance_rate": (summary.get("metrics") or {}).get("acceptance_rate"),
                    "qtype24_calls": q24.get("calls"),
                    "qtype24_call_share": q24.get("call_share"),
                    "qtype24_mac_share": q24.get("mac_share"),
                    "qtype24_T_values": q24.get("T_values"),
                    "qtype24_shapes": q24.get("shapes"),
                })
            results.append(entry)
            if completed.returncode not in (0, 2):
                print(f"warning: arm {phase}/{label} returned {completed.returncode}", file=sys.stderr)

    observed_shapes: list[tuple[int, int]] = []
    for entry in results:
        for shape in entry.get("qtype24_shapes") or []:
            pair = (int(shape["n"]), int(shape["k"]))
            if pair not in observed_shapes:
                observed_shapes.append(pair)

    phase0 = {
        "command": "run_q8_phase0.py",
        "mode": args.mode,
        "concurrency": args.concurrency,
        "max_context": args.max_context,
        "arms": results,
        "observed_qtype24_shapes": [{"n": n, "k": k} for n, k in observed_shapes],
    }
    if not args.dry_run:
        (output / "phase0_summary.json").write_text(json.dumps(phase0, indent=2), encoding="utf-8")
        print(f"wrote {output / 'phase0_summary.json'}")

    if args.microbench and observed_shapes and not args.dry_run:
        shapes_text = ",".join(f"{n}x{k}" for n, k in observed_shapes)
        mb_command = [
            sys.executable, str(SCRIPT_DIR / "run_ggml_q8_microbench.py"),
            "--output", str(output / "microbench"),
            "--shapes", shapes_text, "--tokens", args.microbench_tokens,
            "--nvcc", args.nvcc,
        ]
        print("run:", subprocess.list2cmdline(mb_command), flush=True)
        subprocess.run(mb_command, cwd=str(REPO_ROOT), check=False)
    elif args.microbench and not args.dry_run:
        print("microbench skipped: no qtype24 dense shapes observed (probe covers ops::linear only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
