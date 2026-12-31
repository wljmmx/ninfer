#!/usr/bin/env python3
"""Aggregate run_serve_ab.py summary.json files into Markdown/CSV/JSON.

Primary grouping is (concurrency, spec, draft_tokens); every concurrency needs
a `--spec none` baseline arm for the greedy token-hash comparison.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
from collections import defaultdict
from typing import Any


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="summary.json files or run directories")
    parser.add_argument("--md-out", type=pathlib.Path)
    parser.add_argument("--csv-out", type=pathlib.Path)
    parser.add_argument("--json-out", type=pathlib.Path)
    return parser.parse_args(argv)


def load_summary(raw: str) -> dict[str, Any] | None:
    path = pathlib.Path(raw)
    if path.is_dir():
        path = path / "summary.json"
    if not path.exists():
        print(f"warning: missing {path}", file=sys.stderr)
        return None
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"warning: cannot parse {path}: {exc}", file=sys.stderr)
        return None
    summary["_path"] = str(path)
    return summary


def as_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def flat_min(telemetry: list[dict[str, Any]], getter) -> float | None:
    values = []
    for sample in telemetry:
        value = as_float(getter(sample))
        if value is not None:
            values.append(value)
    return min(values) if values else None


def flat_max(telemetry: list[dict[str, Any]], getter) -> float | None:
    values = []
    for sample in telemetry:
        value = as_float(getter(sample))
        if value is not None:
            values.append(value)
    return max(values) if values else None


def arm_label(config: dict[str, Any]) -> str:
    spec = config.get("spec", "none")
    if spec == "none":
        return "none"
    return f"{spec}{config.get('draft_tokens', 0)}"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summaries = [s for s in (load_summary(raw) for raw in args.paths) if s is not None]
    rows: list[dict[str, Any]] = []
    telemetry_cache: dict[str, list[dict[str, Any]]] = {}
    for summary in summaries:
        config = summary.get("config") or {}
        metrics = summary.get("metrics") or {}
        probe = summary.get("probe") or {}
        q24 = probe.get("qtype24") or {}
        state = summary.get("control_state_final") or {}
        runtime = state.get("runtime") or {}
        wddm = state.get("wddm") or (summary.get("controller") or {}).get("wddm_governor") or {}
        tiers = state.get("tiers") or {}
        system = summary.get("system") or {}
        after = system.get("after") or {}
        gpu = after.get("gpu") or {}
        log_facts = summary.get("log_facts") or {}
        rounds_graph = log_facts.get("spec_mtp_round_graph") or {}
        graph_1 = sum(int(counts.get("1", 0)) for counts in rounds_graph.values())
        graph_0 = sum(int(counts.get("0", 0)) for counts in rounds_graph.values())
        output = pathlib.Path(summary.get("_path", ".")).parent
        telemetry_path = output / "telemetry.jsonl"
        telemetry: list[dict[str, Any]] = []
        if telemetry_path.exists():
            for line in telemetry_path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    telemetry.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        telemetry_cache[summary["_path"]] = telemetry
        runtime_min_free = flat_min(telemetry, lambda s: ((s.get("state") or {}).get("runtime") or {}).get("free_mib"))
        qsa_slot_max = flat_max(telemetry, lambda s: ((s.get("state") or {}).get("runtime") or {}).get("qsa_stream_slots"))
        state_max = flat_max(telemetry, lambda s: ((s.get("state") or {}).get("runtime") or {}).get("state_image_active_base_slots"))
        tiers_vram = tiers.get("vram") or {}
        tiers_ram = tiers.get("ram") or {}
        tiers_ssd = tiers.get("ssd") or {}
        tier_files = after.get("tier_files") or []
        ssd_file_mib = sum(as_float(item.get("size_mib")) or 0.0 for item in tier_files)
        row = {
            "arm": arm_label(config),
            "concurrency": config.get("concurrency"),
            "spec": config.get("spec"),
            "draft_tokens": config.get("draft_tokens") if config.get("spec") != "none" else 0,
            "vision": config.get("vision"),
            "max_tokens": config.get("max_tokens"),
            "output": str(output),
            "aggregate_decode_tok_s": metrics.get("aggregate_decode_tok_s"),
            "per_request_decode_tok_s_median": metrics.get("per_request_decode_tok_s_median"),
            "ttft_seconds_median": metrics.get("per_request_ttft_seconds_median"),
            "acceptance_rate": metrics.get("acceptance_rate"),
            "drafted_tokens": metrics.get("drafted_tokens"),
            "accepted_tokens": metrics.get("accepted_tokens"),
            "speculative_rounds": metrics.get("speculative_rounds"),
            "fallback_steps": metrics.get("fallback_steps"),
            "main_requests": (summary.get("request_count") or {}).get("main"),
            "error": summary.get("error"),
            "unique_hashes": len(metrics.get("unique_token_hashes") or []),
            "token_hashes": metrics.get("token_hashes") or {},
            "qtype24_calls": q24.get("calls"),
            "qtype24_call_share": q24.get("call_share"),
            "qtype24_T_values": q24.get("T_values"),
            "free_mib_final": runtime.get("free_mib"),
            "free_mib_min_telemetry": runtime_min_free,
            "wddm_active": runtime.get("wddm_active"),
            "wddm_governor_active": wddm.get("active"),
            "wddm_governor_free_mib": wddm.get("free_mib"),
            "state_image_active_slots": runtime.get("state_image_active_base_slots"),
            "state_image_max_slots": runtime.get("state_image_max_base_slots"),
            "state_image_slots_max_telemetry": state_max,
            "expert_pool_mib": runtime.get("expert_pool_mib"),
            "qsa_stream_slots": runtime.get("qsa_stream_slots"),
            "qsa_stream_window_blocks": runtime.get("qsa_stream_window_blocks"),
            "tier_vram_free_mib": tiers_vram.get("free_mib"),
            "tier_expert_pool_mib": tiers_vram.get("expert_pool_mib"),
            "tier_kv_device_mib": tiers_vram.get("kv_device_mib"),
            "tier_state_images_mib": tiers_vram.get("state_images_mib"),
            "tier_workspace_mib": tiers_vram.get("workspace_mib"),
            "tier_graphs_mib": tiers_vram.get("graphs_mib"),
            "tier_host_kv_mib": tiers_ram.get("host_kv_mib"),
            "tier_host_kv_used_mib": tiers_ram.get("host_kv_used_mib"),
            "tier_qsa_window_mib": tiers_ram.get("qsa_window_mib"),
            "tier_expert_arena_mib": tiers_ram.get("expert_arena_mib"),
            "tier_expert_pinned_mib": tiers_ram.get("expert_pinned_mib"),
            "tier_staging_mib": tiers_ram.get("staging_mib"),
            "tier_ssd_qsa_capacity_mib": tiers_ssd.get("qsa_capacity_mib"),
            "tier_ssd_qsa_allocated_mib": tiers_ssd.get("qsa_allocated_mib"),
            "tier_ssd_spill_capacity_mib": tiers_ssd.get("spill_capacity_mib"),
            "ssd_tier_files_mib": ssd_file_mib,
            "ssd_tier_file_count": len(tier_files),
            "gpu_used_mib_after": gpu.get("memory_used_mib"),
            "gpu_free_mib_after": gpu.get("memory_free_mib"),
            "graph_1_rounds": graph_1,
            "graph_0_rounds": graph_0,
            "ordinary_family_captured": log_facts.get("ordinary_family_captured"),
            "spec_verify_exceeds": log_facts.get("spec_verify_exceeds"),
            "spec_verify_no_capture": log_facts.get("spec_verify_no_capture"),
            "graph_skipped": log_facts.get("graph_skipped"),
            "unobserved_tiers": tiers.get("unobserved"),
        }
        rows.append(row)

    rows.sort(key=lambda r: (r["concurrency"] or 0, r["spec"] != "none", r["draft_tokens"] or 0))
    baselines: dict[int, dict[str, Any]] = {}
    for row in rows:
        if row["spec"] == "none":
            baselines[int(row["concurrency"] or 0)] = row
    for row in rows:
        base = baselines.get(int(row["concurrency"] or 0)) if row["spec"] != "none" else row
        if base is None:
            row["hash_match_vs_none"] = None
            row["hash_mismatch_seeds"] = []
            continue
        mismatches = []
        for seed, digest in (row["token_hashes"] or {}).items():
            other = (base["token_hashes"] or {}).get(seed)
            if other is None or other != digest:
                mismatches.append(seed)
        row["hash_match_vs_none"] = (not mismatches) if row["spec"] != "none" else True
        row["hash_mismatch_seeds"] = mismatches

    detail = [{k: v for k, v in row.items() if k not in ("token_hashes",)} for row in rows]
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.csv_out:
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        fields = list(detail[0].keys()) if detail else []
        with args.csv_out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for row in detail:
                writer.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v) for k, v in row.items()})

    lines = [
        "| C | arm | decode tok/s | per-req median | accept | hash=none | free final/min | WDDM | state slots | QSA slots/window | EC MiB | graph 1/0 | q24 calls/T | SSD files MiB |",
        "|---:|---|---:|---:|---:|---|---:|---|---:|---|---:|---|---:|---:|",
    ]
    for row in detail:
        graph = f"{row['graph_1_rounds']}/{row['graph_0_rounds']}"
        free = f"{row['free_mib_final']}/{row['free_mib_min_telemetry']}"
        state = f"{row['state_image_active_slots']}/{row['state_image_max_slots']}"
        qsa = f"{row['qsa_stream_slots']}/{row['qsa_stream_window_blocks']}"
        hash_text = "—" if row["hash_match_vs_none"] is None else ("yes" if row["hash_match_vs_none"] else "NO")
        lines.append(
            f"| {row['concurrency']} | {row['arm']} | {row['aggregate_decode_tok_s'] if row['aggregate_decode_tok_s'] is None else round(row['aggregate_decode_tok_s'], 2)} "
            f"| {row['per_request_decode_tok_s_median'] if row['per_request_decode_tok_s_median'] is None else round(row['per_request_decode_tok_s_median'], 2)} "
            f"| {row['acceptance_rate'] if row['acceptance_rate'] is None else round(row['acceptance_rate'], 4)} | {hash_text} "
            f"| {free} | {row['wddm_governor_active']} | {state} | {qsa} | {row['expert_pool_mib']} | {graph} "
            f"| {row['qtype24_calls']}/{row['qtype24_T_values']} | {round(row['ssd_tier_files_mib'], 1)} |"
        )
    markdown = "\n".join(lines) + "\n"
    print(markdown, end="")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(markdown, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
