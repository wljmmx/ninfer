#!/usr/bin/env python3
"""Standalone hard multi-resource watchdog for the DSV41 service.

Monitors Windows available physical RAM, commit available, NVIDIA free VRAM,
and the whole child process tree's RSS/commit.  Kills the child tree before
exhaustion.  Run it outside the service/engine, for example:

  python tools/memory_guard.py --log guard.json -- python -m strata_dsv41_service ...

Recommended thresholds for this 24 GiB / 64 GiB host are the defaults below.
Needs NVIDIA's nvidia-smi (VRAM is skipped if it is unavailable) and psutil
(requirements-guard.txt).  This is Windows-specific (GlobalMemoryStatusEx,
taskkill).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

import psutil


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


_kernel32 = ctypes.windll.kernel32
_MIB = 1024.0 * 1024.0


def memory_status():
    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not _kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    return {
        "avail_phys_mb": status.ullAvailPhys / _MIB,
        "total_phys_mb": status.ullTotalPhys / _MIB,
        "commit_total_mb": status.ullTotalPageFile / _MIB,
        "commit_avail_mb": status.ullAvailPageFile / _MIB,
        "virtual_avail_mb": status.ullAvailVirtual / _MIB,
    }


def gpu_status():
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15,
        )
        line = r.stdout.strip().splitlines()[0]
        used, free, util = (float(x.strip()) for x in line.split(",")[:3])
        return {"vram_used_mb": used, "vram_free_mb": free, "gpu_util_pct": util}
    except Exception as exc:  # noqa: BLE001
        return {"vram_used_mb": None, "vram_free_mb": None, "gpu_util_pct": None,
                "gpu_error": str(exc)}


def tree_usage(root_pid):
    rss = commit = private = 0
    processes = []
    try:
        root = psutil.Process(root_pid)
        procs = [root]
        try:
            procs += root.children(recursive=True)
        except Exception:  # noqa: BLE001
            pass
        for proc in procs:
            try:
                info = proc.memory_info()
                rss += getattr(info, "rss", 0)
                commit += getattr(info, "pagefile", 0)
                private += getattr(info, "private", 0)
                processes.append((proc.pid, proc.name(),
                                  round(getattr(info, "rss", 0) / _MIB, 1),
                                  round(getattr(info, "pagefile", 0) / _MIB, 1)))
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass
    return {"tree_rss_mb": rss / _MIB, "tree_commit_mb": commit / _MIB,
            "tree_private_mb": private / _MIB, "processes": processes}


def disk_free_gb(path):
    try:
        usage = psutil.disk_usage(path)
        return round(usage.free / (1024.0 ** 3), 2)
    except Exception:  # noqa: BLE001
        return None


def kill_tree(pid):
    try:
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=30, check=False)
    except Exception:  # noqa: BLE001
        try:
            import os
            os.kill(pid, 9)
        except Exception:  # noqa: BLE001
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-avail-mb", type=float, default=6000.0)
    ap.add_argument("--min-commit-mb", type=float, default=8000.0)
    ap.add_argument("--min-vram-mb", type=float, default=128.0)
    ap.add_argument("--max-tree-rss-mb", type=float, default=40000.0)
    ap.add_argument("--max-tree-commit-mb", type=float, default=65000.0)
    ap.add_argument("--start-min-avail-mb", type=float, default=16000.0)
    ap.add_argument("--poll-ms", type=int, default=250)
    ap.add_argument("--sample-every-s", type=float, default=1.0)
    ap.add_argument("--timeout-sec", type=float, default=3600.0)
    ap.add_argument("--disk-path", default="R:\\",
                    help="record free space for this drive; empty disables disk sampling")
    ap.add_argument("--log", default="")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if not cmd:
        ap.error("missing command after --")

    initial_mem = memory_status()
    initial_gpu = gpu_status()
    record = {
        "command": cmd,
        "thresholds": {
            "min_avail_mb": args.min_avail_mb,
            "min_commit_mb": args.min_commit_mb,
            "min_vram_mb": args.min_vram_mb,
            "max_tree_rss_mb": args.max_tree_rss_mb,
            "max_tree_commit_mb": args.max_tree_commit_mb,
        },
        "initial_mem": initial_mem,
        "initial_gpu": initial_gpu,
        "started": False, "killed": False, "reason": "", "returncode": None,
        "min_avail_mb": round(initial_mem["avail_phys_mb"], 1),
        "min_commit_mb": round(initial_mem["commit_avail_mb"], 1),
        "min_vram_mb": initial_gpu.get("vram_free_mb"),
        "peak_tree_rss_mb": 0.0, "peak_tree_commit_mb": 0.0,
        "peak_vram_used_mb": initial_gpu.get("vram_used_mb"),
        "samples": [],
    }
    if initial_mem["avail_phys_mb"] < args.start_min_avail_mb:
        record["reason"] = (
            f"not started: avail {initial_mem['avail_phys_mb']:.0f} MiB < start floor "
            f"{args.start_min_avail_mb:.0f} MiB"
        )
        print(f"[ctx-guard] {record['reason']}", flush=True)
        _write(args.log, record)
        return 86

    t0 = time.monotonic()
    proc = subprocess.Popen(cmd)
    record["started"] = True
    record["child_pid"] = proc.pid
    next_sample = 0.0
    try:
        while proc.poll() is None:
            now = time.monotonic()
            mem = memory_status()
            gpu = gpu_status()
            tree = tree_usage(proc.pid)
            disk = disk_free_gb(args.disk_path) if args.disk_path else None
            record["min_avail_mb"] = round(min(record["min_avail_mb"], mem["avail_phys_mb"]), 1)
            record["min_commit_mb"] = round(min(record["min_commit_mb"], mem["commit_avail_mb"]), 1)
            if gpu.get("vram_free_mb") is not None:
                record["min_vram_mb"] = round(min(record["min_vram_mb"] if record["min_vram_mb"] is not None else gpu["vram_free_mb"], gpu["vram_free_mb"]), 1)
                record["peak_vram_used_mb"] = round(max(record["peak_vram_used_mb"] or 0, gpu["vram_used_mb"]), 1)
            record["peak_tree_rss_mb"] = round(max(record["peak_tree_rss_mb"], tree["tree_rss_mb"]), 1)
            record["peak_tree_commit_mb"] = round(max(record["peak_tree_commit_mb"], tree["tree_commit_mb"]), 1)
            if now - t0 >= next_sample:
                record["samples"].append({
                    "t": round(now - t0, 1),
                    "avail_mb": round(mem["avail_phys_mb"], 0),
                    "commit_avail_mb": round(mem["commit_avail_mb"], 0),
                    "vram_free_mb": gpu.get("vram_free_mb"),
                    "vram_used_mb": gpu.get("vram_used_mb"),
                    "tree_rss_mb": round(tree["tree_rss_mb"], 0),
                    "tree_commit_mb": round(tree["tree_commit_mb"], 0),
                    "disk_r_free_gb": disk,
                })
                next_sample = now - t0 + max(0.25, args.sample_every_s)
            reason = None
            if mem["avail_phys_mb"] < args.min_avail_mb:
                reason = f"avail {mem['avail_phys_mb']:.0f} MiB < {args.min_avail_mb:.0f}"
            elif mem["commit_avail_mb"] < args.min_commit_mb:
                reason = f"commit avail {mem['commit_avail_mb']:.0f} MiB < {args.min_commit_mb:.0f}"
            elif gpu.get("vram_free_mb") is not None and gpu["vram_free_mb"] < args.min_vram_mb:
                reason = f"VRAM free {gpu['vram_free_mb']:.0f} MiB < {args.min_vram_mb:.0f}"
            elif tree["tree_rss_mb"] > args.max_tree_rss_mb:
                reason = f"tree RSS {tree['tree_rss_mb']:.0f} MiB > {args.max_tree_rss_mb:.0f}"
            elif tree["tree_commit_mb"] > args.max_tree_commit_mb:
                reason = f"tree commit {tree['tree_commit_mb']:.0f} MiB > {args.max_tree_commit_mb:.0f}"
            elif args.timeout_sec and now - t0 >= args.timeout_sec:
                reason = f"timeout {args.timeout_sec:.0f}s"
            if reason:
                record["killed"] = True
                record["reason"] = reason
                print(f"[ctx-guard] {reason}; killing pid {proc.pid}", flush=True)
                kill_tree(proc.pid)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    kill_tree(proc.pid)
                break
            time.sleep(max(0.05, args.poll_ms / 1000.0))
        record["returncode"] = proc.poll()
    finally:
        record["elapsed_s"] = round(time.monotonic() - t0, 1)
        final_mem = memory_status()
        final_gpu = gpu_status()
        record["final_mem"] = final_mem
        record["final_gpu"] = final_gpu
        record["min_avail_mb"] = round(min(record["min_avail_mb"], final_mem["avail_phys_mb"]), 1)
        record["min_commit_mb"] = round(min(record["min_commit_mb"], final_mem["commit_avail_mb"]), 1)
        if final_gpu.get("vram_free_mb") is not None:
            record["min_vram_mb"] = round(min(record["min_vram_mb"] if record["min_vram_mb"] is not None else final_gpu["vram_free_mb"], final_gpu["vram_free_mb"]), 1)
        print(
            f"[ctx-guard] rc={record['returncode']} killed={record['killed']} "
            f"min_avail={record['min_avail_mb']} min_commit={record['min_commit_mb']} "
            f"min_vram={record['min_vram_mb']} peak_rss={record['peak_tree_rss_mb']} "
            f"peak_commit={record['peak_tree_commit_mb']} elapsed={record['elapsed_s']}s "
            + (f"reason={record['reason']}" if record["reason"] else ""),
            flush=True,
        )
        _write(args.log, record)
    return 124 if record["killed"] else (record["returncode"] if record["returncode"] is not None else 1)


def _write(path, record):
    if not path:
        return
    p = Path(path)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        print(f"[ctx-guard] could not write {p}: {exc}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
