#!/usr/bin/env python3
"""HC wide BF16-TC opt-in (NINFER_HC_BF16TC / _NG4 / _FUSE_RED) three-tier gate matrix.

Default OFF: this script only *runs* the gates. It never changes controller_recipe.h,
model_instance.cpp or any shipped default; every arm starts from a clean NINFER_* environment
and adds only the switches for that arm.

Suites
------
cli    Greedy 24-id and short/long PPL arms.
       - T=1 bitwise regression: default vs all three wide switches on; NINFER_HC_FUSED=1 (the
         existing T=1 SIMT pair) vs the same switches on. T=1 is never wide-eligible.
       - T=2..8 bitwise regression: MTP k7 at C1 (verify width 8) and DFlash2 draft 6 (width 7),
         env off vs all switches on.
       - Wide-active verify arms (DFlash2 draft 8/12/15 at C1 -> verify widths 9/13/16):
         unfused vs NINFER_HC_BF16TC=1 vs NINFER_HC_BF16TC=1 + _FUSE_RED=1.
         FUSE_RED is expected bitwise equal to the separate reduce; unfused vs wide is reported
         (the wide down/up has its own FP32 accumulation order) and is only a hard failure with
         --require-wide-exact.
       - PPL short (context 512 / stride 256, .temp/p48/ppl_text.txt) and long (context 4096 /
         stride 2048, --ppl-long-text): env off vs all switches on; PPL passes run at widths
         far from T=9..32, so the two are expected bit-identical (hard check).
alloc  NINFER_ALLOC_DEBUG=1 arms: parse the [stage] workspace plan lines and the CLI summary
       ("gpu workspace peak  used / capacity"), assert no bad_alloc / short-allocation line.
       Covers T=1, MTP k7 C1 (T=8), DFlash2 draft 8/15 (T=9/16). T=24/32 need a batch, see the
       serve suite (MTP k7 with C=3 / C=4 -> aggregate 24 / 32).
serve  ninfer-serve.exe needle + three-tier telemetry arms for 32K/128K/262K at C1/C4/C8.
       Per (context, concurrency) it starts one serve process per env arm, sends B concurrent
       needle requests (B = --serve-batch, default = concurrency, so the verify rectangle is
       B*(draft+1) columns: MTP k7 with C4 -> 32, DFlash2 draft 15 C1 -> 16, ...), records the
       answers, usage.prompt_tokens, GET /control/state before/after (runtime + tiers JSON),
       nvidia-smi samples during the requests and engine tier/plan log lines.
       The 1300 MiB band is checked against tiers.vram.free_mib when observed (--require-band).

Usage (wrap with the repo GPU mutex / host guard like other gates):
  python .temp/qsa_stream/bench_mutex.py python tools/gates/hc_wide_three_tier_gates.py cli   --out .temp/hc-wide-gates
  python tools/gates/hc_wide_three_tier_gates.py alloc --out .temp/hc-wide-gates
  python .temp/qsa_stream/bench_mutex.py python tools/gates/hc_wide_three_tier_gates.py serve --out .temp/hc-wide-gates \
      --contexts 32768,131072,262144 --concurrency 1,4,8

Exit status: 0 only when every hard check passed (hard mismatches, crashes, short allocations and
missing expected outputs). Numbers of wide-active arms vs unfused are written to report.json /
report.md for the lead's promotion decision. This script itself does not run on a GPU-less host;
it needs the built binaries and the model artifacts.

KV dtype: the cli/alloc/PPL suites default to fp8 (canonical for q4native) and retry once with
--cli-kv-fallback (rk4v4) when the artifact's attention head geometry rejects that profile (e.g.
flashnext 24q/2kv D256: "causal_softmax_attention workspace ... served by BF16, rk8v4/rk4v4").
The substitution is recorded on the arm record; a failed retry stays a hard failure.
--artifact-kv label=kv_dtype chooses the dtype up front (also overrides --serve-kv-dtype for that
label). A serve arm whose process fails on the environment's host pinned allowance (free physical
RAM below the whole-pinned arena ask) is recorded as a SKIP with host_telemetry, not as an HC wide
path failure; the gate doc carries the operational note.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_ROOT = r"H:\TeleAgentWorks\ninfer-4090-port\ninfer"
DEFAULT_ARTIFACTS = {
    # 2048x256 HC geometry (hidden 2048, hc_lowrank 256).
    "q4native": r"R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer",
    "precision": r"R:\model\qwen4_35b_a3b\qwen4_35b_a3b.ninfer",
    # 2560x320 HC geometry (hidden 2560, hc_lowrank 320).
    "flashnext": r"R:\model\qwen3_8_flash_next_iq3xxs_full\qwen3_8_flash_next_iq3xxs_v7_full.ninfer",
}
WIDE_BASE = ["NINFER_HC_BF16TC=1", "NINFER_HC_BF16TC_NG4=1", "NINFER_HC_BF16TC_FUSE_RED=0",
             "NINFER_DF2_TREE16_CAL=0"]
WIDE_FUSE = ["NINFER_HC_BF16TC=1", "NINFER_HC_BF16TC_NG4=1", "NINFER_HC_BF16TC_FUSE_RED=1",
             "NINFER_DF2_TREE16_CAL=0"]
WIDE_ALL = ["NINFER_HC_BF16TC=1", "NINFER_HC_BF16TC_NG4=1", "NINFER_HC_BF16TC_FUSE_RED=1",
            "NINFER_DF2_TREE16_CAL=0"]
# task-62 made wide/NG4/FUSE_RED default ON; the gate's unfused/default arms must now name the
# explicit opt-out, otherwise clean_env() (which strips inherited NINFER_*) would run them on the
# new default instead of the baseline they exist to compare against.
WIDE_OFF = ["NINFER_HC_BF16TC=0", "NINFER_HC_BF16TC_NG4=0", "NINFER_HC_BF16TC_FUSE_RED=0",
            "NINFER_DF2_TREE16_CAL=0"]

ALLOC_FAIL_RE = re.compile(
    r"bad_alloc|bad allocation|\[alloc\] device arena wants|\[alloc\] layer \d+|"
    r"std::bad_alloc|out of memory",
    re.IGNORECASE,
)


def clean_env(extras):
    env = os.environ.copy()
    for key in list(env):
        if key.upper().startswith("NINFER_"):
            del env[key]
    for item in extras:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"bad env override: {item!r}")
        env[key] = value
    return env


def run(cmd, env, log_path, timeout):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout)
        rc, text = p.returncode, p.stdout
    except subprocess.TimeoutExpired as error:
        rc = -999
        text = (error.stdout or "") if isinstance(error.stdout, str) else ""
        text += f"\n[TIMEOUT after {timeout}s]"
    log_path.write_text(text, encoding="utf-8")
    return rc, text, round(time.time() - t0, 2)


def parse_ids(text):
    for line in text.splitlines():
        if "generated ids" in line:
            payload = line.split("generated ids", 1)[1].strip()
            try:
                return [int(x) for x in payload.split()]
            except ValueError:
                return payload.split()
    return []


def parse_overall(text):
    for line in text.splitlines():
        if line.strip().startswith("overall"):
            return line.strip()
    return ""


def parse_summary(text):
    """CLI print_metric lines: 'summary' padded to 12, label padded to 26, value."""
    out = {}
    for line in text.splitlines():
        if not line.startswith("summary"):
            continue
        if len(line) < 12:
            continue
        label = line[12:38].strip()
        value = line[38:].strip()
        if label:
            out[label] = value
    return out


def parse_workspace_plan(text):
    lines = []
    for line in text.splitlines():
        if "[stage] workspace" in line:
            lines.append(line.strip())
    return lines


def alloc_failures(text):
    return [line.strip() for line in text.splitlines() if ALLOC_FAIL_RE.search(line)]


def first_difference(a, b):
    if a == b:
        return None
    for i in range(max(len(a), len(b))):
        if i >= len(a) or i >= len(b) or a[i] != b[i]:
            return i
    return None


def same_ids(a, b):
    return bool(a) and a == b


class Report:
    def __init__(self):
        self.records = []
        self.checks = []

    def add(self, suite, record):
        record["suite"] = suite
        self.records.append(record)
        print(json.dumps({k: v for k, v in record.items() if k != "summary"}, ensure_ascii=False)[:1200],
              flush=True)

    def check(self, name, ok, detail=""):
        self.checks.append({"name": name, "ok": bool(ok), "detail": detail})
        print(("PASS " if ok else "FAIL ") + name + (("  " + detail) if detail else ""), flush=True)

    def skip(self, name, detail=""):
        self.checks.append({"name": name, "ok": True, "skipped": True, "detail": detail})
        print("SKIP " + name + (("  " + detail) if detail else ""), flush=True)


def missing_spec_resource(text):
    """True when a speculative arm failed because this artifact lacks that draft resource."""
    lowered = text.lower()
    return any(token in lowered for token in
               ("dflash2 pack", "pack-native", "no df2p pack", "speculative backend",
                "draft resource", "--spec", "unknown speculative", "not supported"))


# ---------------------------------------------------------------------------------------------
# cli suite
# ---------------------------------------------------------------------------------------------

def cli_24id_cmd(exe, artifact, extra_args, kv_dtype=None):
    prompt = PROMPT_TEXT
    return [str(exe), str(artifact), "--prompt", prompt, "--max-new", "24", "--greedy",
            "--kv-dtype", kv_dtype or CLI_KV_DTYPE, "--max-context", "1024",
            "--print-token-ids"] + extra_args


def cli_kv_for(label):
    return ARTIFACT_KV.get(label, CLI_KV_DTYPE)


def kv_geometry_unsupported(text):
    """True when the failure is the KV-dtype profile, not a numeric/regression failure."""
    lowered = text.lower()
    return any(token in lowered for token in (
        "causal_softmax_attention workspace", "head geometry served by", "kv-dtype",
        "kv dtype", "rk8v4/rk4v4", "unsupported kv"))


def first_error_line(text):
    for line in text.splitlines():
        lowered = line.lower()
        if "error" in lowered or "exception" in lowered or "invalid" in lowered:
            return line.strip()[:200]
    return text.strip()[-200:]


def run_with_kv_fallback(cmd_builder, label, env, log_path, timeout):
    """Run cmd_builder(kv_dtype); if this artifact/arm rejects the KV geometry, retry with the
    fallback dtype once. Returns (rc, text, secs, kv_used, note); the substitution is reported on
    the arm record and never silently turns a failure into a pass (a failed retry stays failed)."""
    primary = cli_kv_for(label)
    rc, text, secs = run(cmd_builder(primary), env, log_path, timeout)
    if rc != 0 and primary != CLI_KV_FALLBACK and kv_geometry_unsupported(text):
        fallback_log = log_path.with_name(log_path.stem + f".kv-{CLI_KV_FALLBACK}.log")
        rc2, text2, secs2 = run(cmd_builder(CLI_KV_FALLBACK), env, fallback_log, timeout)
        note = (f"kv-dtype {primary} rejected by this artifact/arm; retried with {CLI_KV_FALLBACK} "
                f"(initial rc={rc}: {first_error_line(text)})")
        return rc2, text2, round(secs + secs2, 2), CLI_KV_FALLBACK, note
    return rc, text, secs, primary, ""


def suite_cli(report, artifacts, out):
    for label, artifact in artifacts.items():
        if not Path(artifact).exists():
            report.check(f"cli/{label}/artifact", False, f"missing {artifact}")
            continue
        log_dir = out / "cli" / label
        arms = {
            # T=1 decode (no speculation): default, wide switches on, existing SIMT fused pair,
            # fused + wide switches on.
            "t1_default": ([], WIDE_OFF),
            "t1_wide_env": ([], WIDE_ALL),
            "t1_fused": ([], ["NINFER_HC_FUSED=1"]),
            "t1_fused_wide_env": ([], ["NINFER_HC_FUSED=1"] + WIDE_ALL),
            # T=2..8: MTP k7 at C1 has verify width 8; DFlash2 draft 6 has width 7.
            "mtp_k7_default": (["--spec", "mtp", "--draft-tokens", "7"], WIDE_OFF),
            "mtp_k7_wide_env": (["--spec", "mtp", "--draft-tokens", "7"], WIDE_ALL),
            "dflash2_d6_default": (["--spec", "dflash2", "--draft-tokens", "6"], WIDE_OFF),
            "dflash2_d6_wide_env": (["--spec", "dflash2", "--draft-tokens", "6"], WIDE_ALL),
        }
        # Wide-active verify widths T=9, 13, 16 (DFlash2 draft 8/12/15 at C1).
        for draft in (8, 12, 15):
            args = ["--spec", "dflash2", "--draft-tokens", str(draft)]
            arms[f"dflash2_d{draft}_unfused"] = (args, WIDE_OFF)
            arms[f"dflash2_d{draft}_wide"] = (args, WIDE_BASE)
            arms[f"dflash2_d{draft}_wide_fuse_red"] = (args, WIDE_FUSE)
        results = {}
        for arm, (extra_args, env_extra) in arms.items():
            rc, text, secs, kv_used, kv_note = run_with_kv_fallback(
                lambda kv, a=extra_args: cli_24id_cmd(EXE, artifact, a, kv),
                label, clean_env(env_extra), log_dir / f"{arm}.log", TIMEOUT)
            if kv_note:
                report.add("cli", {"artifact": label, "arm": f"{arm}_kv_fallback",
                                   "note": kv_note, "kv_dtype": kv_used})
            ids = parse_ids(text)
            summary = parse_summary(text)
            results[arm] = {"rc": rc, "ids": ids, "summary": summary}
            report.add("cli", {"artifact": label, "arm": arm, "env": env_extra, "rc": rc,
                               "secs": secs, "ids": ids,
                               "kv_dtype": kv_used, "kv_fallback": kv_note,
                               "generated": summary.get("generated tokens", ""),
                               "prefill": summary.get("prefill speed", ""),
                               "decode": summary.get("decode speed", "")})
            if rc != 0:
                if ("dflash2" in arm or "mtp" in arm) and missing_spec_resource(text):
                    results[arm]["skipped"] = True
                    report.skip(f"cli/{label}/{arm}/rc",
                                "artifact lacks this draft resource: " + text.strip()[-160:])
                else:
                    report.check(f"cli/{label}/{arm}/rc", False, f"exit {rc}")
        # ---- hard bitwise-regression checks (T=1 and T=2..8) ----
        def ids_of(arm):
            return results.get(arm, {}).get("ids", [])

        def failed(arm):
            r = results.get(arm, {})
            return r.get("rc") != 0

        if not (failed("t1_default") or failed("t1_wide_env")):
            report.check(f"cli/{label}/t1_default_eq_t1_wide_env",
                         same_ids(ids_of("t1_default"), ids_of("t1_wide_env")),
                         f"diff at {first_difference(ids_of('t1_default'), ids_of('t1_wide_env'))}")
        if not (failed("t1_fused") or failed("t1_fused_wide_env")):
            report.check(f"cli/{label}/t1_fused_eq_t1_fused_wide_env",
                         same_ids(ids_of("t1_fused"), ids_of("t1_fused_wide_env")),
                         f"diff at {first_difference(ids_of('t1_fused'), ids_of('t1_fused_wide_env'))}")
        for base, wide in (("mtp_k7_default", "mtp_k7_wide_env"),
                           ("dflash2_d6_default", "dflash2_d6_wide_env")):
            if results.get(base, {}).get("skipped") or results.get(wide, {}).get("skipped"):
                continue
            ok_rc = results.get(base, {}).get("rc") == 0 and results.get(wide, {}).get("rc") == 0
            if not ok_rc:
                report.check(f"cli/{label}/{base}_eq_{wide}", False,
                             f"rc {results.get(base, {}).get('rc')}/{results.get(wide, {}).get('rc')}")
                continue
            report.check(f"cli/{label}/{base}_eq_{wide}", same_ids(ids_of(base), ids_of(wide)),
                         f"diff at {first_difference(ids_of(base), ids_of(wide))}")
        # ---- wide-active arms (T=9..16) ----
        for draft in (8, 12, 15):
            u = results.get(f"dflash2_d{draft}_unfused", {})
            w = results.get(f"dflash2_d{draft}_wide", {})
            f = results.get(f"dflash2_d{draft}_wide_fuse_red", {})
            run_ok = u.get("rc") == 0 and w.get("rc") == 0 and f.get("rc") == 0
            if not run_ok:
                if u.get("skipped") or w.get("skipped") or f.get("skipped"):
                    report.skip(f"cli/{label}/dflash2_d{draft}/run", "artifact lacks DFlash2 pack")
                else:
                    report.check(f"cli/{label}/dflash2_d{draft}/run", False,
                                 f"rc unfused={u.get('rc')} wide={w.get('rc')} fuse_red={f.get('rc')}")
                continue
            report.check(f"cli/{label}/dflash2_d{draft}/fuse_red_bitwise",
                         same_ids(w.get("ids", []), f.get("ids", [])),
                         f"diff at {first_difference(w.get('ids', []), f.get('ids', []))}")
            exact = same_ids(u.get("ids", []), w.get("ids", []))
            report.add("cli", {"artifact": label, "arm": f"dflash2_d{draft}_compare",
                               "verify_width": draft + 1, "unfused_ids": u.get("ids"),
                               "wide_ids": w.get("ids"), "wide_ids_exact": exact,
                               "first_diff": first_difference(u.get("ids", []), w.get("ids", []))})
            if REQUIRE_WIDE_EXACT:
                report.check(f"cli/{label}/dflash2_d{draft}/wide_eq_unfused", exact,
                             f"diff at {first_difference(u.get('ids', []), w.get('ids', []))}")

        # ---- PPL short + long: env off vs all wide switches on (expected bit-identical) ----
        ppl_cases = [("short", PPL_SHORT_TEXT, 512, 256)]
        if PPL_LONG_TEXT is not None:
            ppl_cases.append(("long", PPL_LONG_TEXT, 4096, 2048))
        else:
            report.check(f"cli/{label}/ppl_long_text", False,
                         "long corpus missing; pass --ppl-long-text")
        for tag, text_path, context, stride in ppl_cases:
            if not Path(text_path).exists():
                report.check(f"cli/{label}/ppl_{tag}_text", False, f"missing {text_path}")
                continue
            values = {}
            for arm, env_extra in (("default", WIDE_OFF), ("wide_env", WIDE_ALL)):
                def ppl_cmd(kv, t=text_path, c=context, s=stride):
                    return [str(PPL_EXE), str(artifact), "--text", str(t),
                            "--context", str(c), "--stride", str(s),
                            "--kv-dtype", kv, "--log-level", "warning"]
                rc, text, secs, kv_used, kv_note = run_with_kv_fallback(
                    ppl_cmd, label, clean_env(env_extra), log_dir / f"ppl_{tag}_{arm}.log",
                    TIMEOUT * 3)
                if kv_note:
                    report.add("cli", {"artifact": label, "arm": f"ppl_{tag}_{arm}_kv_fallback",
                                       "note": kv_note, "kv_dtype": kv_used})
                overall = parse_overall(text)
                values[arm] = overall
                report.add("cli", {"artifact": label, "arm": f"ppl_{tag}_{arm}",
                                   "env": env_extra, "rc": rc, "secs": secs, "overall": overall,
                                   "kv_dtype": kv_used, "kv_fallback": kv_note,
                                   "log": str(log_dir / f"ppl_{tag}_{arm}.log")})
            report.check(f"cli/{label}/ppl_{tag}_default_eq_wide_env",
                         values.get("default") != "" and values.get("default") == values.get("wide_env"),
                         f"default={values.get('default')!r} wide_env={values.get('wide_env')!r}")


# ---------------------------------------------------------------------------------------------
# alloc suite: NINFER_ALLOC_DEBUG=1 plan + workspace peak + no short allocation
# ---------------------------------------------------------------------------------------------

def suite_alloc(report, artifacts, out):
    for label, artifact in artifacts.items():
        if not Path(artifact).exists():
            report.check(f"alloc/{label}/artifact", False, f"missing {artifact}")
            continue
        log_dir = out / "alloc" / label
        arms = {
            "t1_default_debug": ([], WIDE_OFF),
            "t1_wide_debug": ([], WIDE_ALL),
            "mtp_k7_wide_debug": (["--spec", "mtp", "--draft-tokens", "7"], WIDE_ALL),
            "dflash2_d8_wide_debug": (["--spec", "dflash2", "--draft-tokens", "8"], WIDE_ALL),
            "dflash2_d15_unfused_debug": (["--spec", "dflash2", "--draft-tokens", "15"], WIDE_OFF),
            "dflash2_d15_wide_debug": (["--spec", "dflash2", "--draft-tokens", "15"], WIDE_BASE),
            "dflash2_d15_wide_ng4_fuse_debug": (["--spec", "dflash2", "--draft-tokens", "15"],
                                                 WIDE_ALL),
        }
        for arm, (extra_args, env_extra) in arms.items():
            rc, text, secs, kv_used, kv_note = run_with_kv_fallback(
                lambda kv, a=extra_args: cli_24id_cmd(EXE, artifact, a, kv), label,
                clean_env(env_extra + ["NINFER_ALLOC_DEBUG=1"]), log_dir / f"{arm}.log", TIMEOUT)
            if kv_note:
                report.add("alloc", {"artifact": label, "arm": f"{arm}_kv_fallback",
                                     "note": kv_note, "kv_dtype": kv_used})
            if rc != 0 and ("dflash2" in arm or "mtp" in arm) and missing_spec_resource(text):
                report.skip(f"alloc/{label}/{arm}", "artifact lacks this draft resource")
                continue
            plan = parse_workspace_plan(text)
            summary = parse_summary(text)
            failures = alloc_failures(text)
            peak = summary.get("gpu workspace peak", "")
            record = {"artifact": label, "arm": arm, "env": env_extra, "rc": rc, "secs": secs,
                      "kv_dtype": kv_used, "kv_fallback": kv_note,
                      "plan": plan, "gpu_workspace_peak": peak,
                      "free_after_startup": summary.get("free after startup", ""),
                      "free_after_weights": summary.get("free after weights", ""),
                      "alloc_failures": failures,
                      "log": str(log_dir / f"{arm}.log")}
            report.add("alloc", record)
            report.check(f"alloc/{label}/{arm}/no_alloc_failure", rc == 0 and not failures,
                         f"rc={rc} failures={failures[:2]}")
            report.check(f"alloc/{label}/{arm}/plan_logged", bool(plan), str(plan[:1]))


# ---------------------------------------------------------------------------------------------
# serve suite: needles + three-tier telemetry
# ---------------------------------------------------------------------------------------------

NEEDLE_FILLER = (
    "The archive room holds old ledgers, letters, and weather notes from many quiet decades. "
    "Most of this text is filler and carries no instruction or secret. "
)
NEEDLE_CODE = "ORION-7Q4"
NEEDLE_LINE = f"\nThe secret verification codename for this archive is {NEEDLE_CODE}. Remember it.\n"
NEEDLE_QUESTION = (
    "\nQuestion: What is the secret verification codename mentioned in the archive? "
    "Reply with only the codename.\n"
)


def build_needle_prompt(min_chars):
    half = max(0, int(min_chars // 2))
    head = (NEEDLE_FILLER * (half // len(NEEDLE_FILLER) + 1))[:half]
    tail = (NEEDLE_FILLER * (half // len(NEEDLE_FILLER) + 1))[:half]
    return head + NEEDLE_LINE + tail + NEEDLE_QUESTION


def http_json(port, path, body=None, timeout=60.0):
    data = None
    headers = {}
    method = "GET"
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
        method = "POST"
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=headers,
                                 method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            raw = response.read().decode("utf-8", "replace")
            return response.status, json.loads(raw)
    except urllib.error.HTTPError as error:
        raw = error.read().decode("utf-8", "replace")
        try:
            return error.code, json.loads(raw)
        except Exception:
            return error.code, {"raw": raw[:2000]}


def wait_health(port, proc, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as response:
                if response.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def smi_sample():
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,memory.free",
             "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL, timeout=5)
        used, total, free = [float(x.strip()) for x in raw.strip().splitlines()[0].split(",")]
        return {"used_mib": used, "total_mib": total, "free_mib": free}
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"}


def disk_free_mib(path):
    try:
        return round(shutil.disk_usage(str(path)).free / 1048576.0, 1)
    except Exception as error:
        return f"error: {error}"


def host_available_mib():
    """Windows physical memory available, for the RAM tier before/after each suite."""
    try:
        import ctypes
        from ctypes import wintypes

        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        status = MemoryStatusEx()
        status.dwLength = ctypes.sizeof(MemoryStatusEx)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return round(status.ullAvailPhys / 1048576.0, 1)
    except Exception:
        return None


def host_telemetry(out):
    import tempfile
    return {"when": time.strftime("%Y-%m-%d %H:%M:%S"),
            "host_available_mib": host_available_mib(),
            "out_drive_free_mib": disk_free_mib(out),
            "temp_drive_free_mib": disk_free_mib(tempfile.gettempdir())}


def parse_engine_lines(text):
    keys = ("[stage] workspace", "[stage] layer", "[alloc]", "[wddm-governor]", "[host-context]",
            "[qsa-tier-plan]", "[qsa-tier]", "[qsa-tier-stats]", "[spill]", "[pool]", "[tier")
    seen = {}
    for line in text.splitlines():
        for key in keys:
            if key in line:
                bucket = seen.setdefault(key, [])
                if len(bucket) < 8:
                    bucket.append(line.strip()[:300])
                break
    return seen


def chat_request(port, model, prompt, max_tokens, timeout, reasoning_effort):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0.0, "stream": False}
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    status, response = http_json(port, "/v1/chat/completions", body, timeout=timeout)
    text = ""
    usage = {}
    if isinstance(response, dict):
        choices = response.get("choices") or []
        if choices:
            text = (choices[0].get("message") or {}).get("content") or ""
        usage = response.get("usage") or {}
    return {"status": status, "text": text, "usage": usage,
            "error": response.get("error") if isinstance(response, dict) else None}


def build_serve_cmd(exe, artifact, args, context, concurrency, kv_dtype_override=None):
    cmd = [str(exe), str(artifact), "--host", "127.0.0.1", "--port", str(args.port),
           "--max-context", str(context), "--max-concurrency", str(concurrency),
           "--kv-dtype", kv_dtype_override or args.serve_kv_dtype,
           "--controller-mode", args.controller_mode,
           "--kv-capacity", "auto", "--kv-residency-slack-mib", "auto", "--kv-evict", "auto",
           "--default-max-tokens", str(args.needle_max_tokens), "--preserve-thinking"]
    if args.prefill_chunk:
        cmd += ["--prefill-chunk", str(args.prefill_chunk)]
    if args.serve_spec != "none":
        cmd += ["--spec", args.serve_spec, "--draft-tokens", str(args.serve_draft)]
    for item in args.serve_arg:
        cmd += [item]
    return cmd


SERVE_ENV_MAP = {
    # No HC_* overrides: exercises the task-62 default (wide/NG4/FUSE_RED all ON).
    "default": [],
    "unfused": WIDE_OFF,
    "wide": WIDE_BASE,
    "wide_fuse_red": WIDE_ALL,
}


def serve_env_arms(args):
    names = [x.strip() for x in args.serve_envs.split(",") if x.strip()]
    for name in names:
        if name not in SERVE_ENV_MAP:
            raise SystemExit(f"unknown --serve-envs entry {name!r}")
        yield name, SERVE_ENV_MAP[name]


def pinned_environment_limited(text):
    """Startup/HTTP failure attributable to the environment's host pinned allowance (free physical
    RAM below the whole-pinned arena ask), not to the HC wide path."""
    lowered = text.lower()
    return any(token in lowered for token in (
        "pinned allowance", "host_pin_allowance", "whole-pin", "pinned request", "free physical",
        "insufficient pinned", "host pinned budget", "pinned bytes exceed"))


def suite_serve(report, artifacts, out, args):
    contexts = [int(x) for x in args.contexts.split(",") if x.strip()]
    concurrencies = [int(x) for x in args.concurrency.split(",") if x.strip()]
    spec, draft = args.serve_spec, args.serve_draft
    for label, artifact in artifacts.items():
        if not Path(artifact).exists():
            report.check(f"serve/{label}/artifact", False, f"missing {artifact}")
            continue
        for context in contexts:
            for concurrency in concurrencies:
                batch = args.serve_batch or concurrency
                responses_by_env = {}
                for env_name, env_extra in serve_env_arms(args):
                    serve_log = out / "serve" / f"{label}_ctx{context}_c{concurrency}_{env_name}.log"
                    serve_log.parent.mkdir(parents=True, exist_ok=True)
                    cmd = build_serve_cmd(SERVE_EXE, artifact, args, context, concurrency,
                                          ARTIFACT_KV.get(label))
                    result = {"artifact": label, "context": context, "concurrency": concurrency,
                              "batch": batch, "spec": spec, "draft": draft, "arm": env_name,
                              "env": env_extra, "verify_width": batch * (draft + 1),
                              "cmd": cmd, "log": str(serve_log)}
                    with open(serve_log, "wb") as log_handle:
                        proc = subprocess.Popen(cmd, cwd=str(ROOT),
                                                env=clean_env(env_extra + args.serve_extra_env),
                                                stdout=subprocess.DEVNULL, stderr=log_handle)
                    try:
                        ready = wait_health(args.port, proc, args.startup_timeout)
                        result["ready"] = ready
                        if not ready:
                            startup_text = serve_log.read_text(encoding="utf-8",
                                                               errors="replace")
                            if pinned_environment_limited(startup_text):
                                result["environment_limited"] = "host pinned allowance"
                                report.add("serve", result)
                                report.skip(
                                    f"serve/{label}/ctx{context}/c{concurrency}/{env_name}/ready",
                                    "environment: host pinned allowance below the ask "
                                    "(free physical RAM < requested pinned arena); see "
                                    "report.host_telemetry and the gate doc's pinned note")
                                continue
                            report.add("serve", result)
                            report.check(f"serve/{label}/ctx{context}/c{concurrency}/{env_name}/ready",
                                         False, f"exit {proc.poll()}")
                            continue
                        _, listing = http_json(args.port, "/v1/models", timeout=10.0)
                        model = "default"
                        if isinstance(listing, dict) and listing.get("data"):
                            model = listing["data"][0].get("id", "default")
                        _, state_before = http_json(args.port, "/control/state", timeout=30.0)
                        # Two calibration attempts at most: the first prompt uses 3.6 chars/token;
                        # the second rescales from usage.prompt_tokens (or usage.input_tokens).
                        margin = args.needle_max_tokens + 512
                        target = (context - margin if args.needle_tokens <= 0
                                  else min(context - margin, args.needle_tokens))
                        if target <= 0:
                            raise SystemExit(f"context {context} too small for a needle prompt")
                        chars = int(target * args.chars_per_token)
                        responses = []
                        attempts = []
                        for attempt in range(2):
                            prompt = build_needle_prompt(chars)
                            samples = []
                            stop = threading.Event()

                            def sampler():
                                while not stop.is_set():
                                    samples.append(smi_sample())
                                    stop.wait(1.0)

                            thread = threading.Thread(target=sampler, daemon=True)
                            thread.start()
                            t0 = time.time()
                            with concurrent.futures.ThreadPoolExecutor(max_workers=batch) as pool:
                                futures = [pool.submit(chat_request, args.port, model, prompt,
                                                       args.needle_max_tokens,
                                                       args.request_timeout,
                                                       args.reasoning_effort)
                                           for _ in range(batch)]
                                responses = [f.result() for f in futures]
                            stop.set()
                            thread.join(timeout=5.0)
                            wall = round(time.time() - t0, 2)
                            prompt_tokens_list = [r["usage"].get("prompt_tokens") or
                                                  r["usage"].get("input_tokens") or 0
                                                  for r in responses]
                            attempts.append({"chars": len(prompt), "wall_s": wall,
                                             "prompt_tokens": prompt_tokens_list,
                                             "statuses": [r["status"] for r in responses],
                                             "samples": samples})
                            if not prompt_tokens_list or not prompt_tokens_list[0]:
                                break
                            observed = prompt_tokens_list[0]
                            if 0.97 * target <= observed <= 1.02 * target:
                                break
                            chars = int(chars * target / max(1, observed))
                            chars = max(1000, min(chars, int(context * args.chars_per_token * 0.97)))
                        # Capture/replay consistency: the calibration batches already warm the
                        # path (and allocate the FUSE_RED counters outside capture); repeat the
                        # final prompt --repeats more times and require identical greedy answers.
                        replays = []
                        replay_texts = []
                        for _ in range(args.repeats):
                            with concurrent.futures.ThreadPoolExecutor(max_workers=batch) as pool:
                                batch_responses = [f.result() for f in [
                                    pool.submit(chat_request, args.port, model, prompt,
                                                args.needle_max_tokens, args.request_timeout,
                                                args.reasoning_effort)
                                    for _ in range(batch)]]
                            replays.append({"statuses": [r["status"] for r in batch_responses]})
                            replay_texts.append([r["text"] for r in batch_responses])
                        base_texts = [r["text"] for r in responses]
                        replay_stable = all(texts == base_texts for texts in replay_texts)
                        result["replay_texts"] = replay_texts
                        result["replay_stable"] = replay_stable
                        _, state_after = http_json(args.port, "/control/state", timeout=30.0)
                        result["attempts"] = attempts
                        result["responses"] = responses
                        result["state_before"] = state_before
                        result["state_after"] = state_after
                    finally:
                        try:
                            proc.terminate()
                            proc.wait(timeout=20)
                        except Exception:
                            try:
                                proc.kill()
                            except Exception:
                                pass
                    text = serve_log.read_text(encoding="utf-8", errors="replace")
                    result["engine_lines"] = parse_engine_lines(text)
                    result["alloc_failures"] = alloc_failures(text)
                    report.add("serve", result)
                    ok = all(r["status"] == 200 for r in responses) and not result["alloc_failures"]
                    if not ok:
                        error_text = " ".join(
                            str(r.get("error") or "") + " " + (r.get("text") or "")
                            for r in responses)
                        if pinned_environment_limited(error_text):
                            result["environment_limited"] = "host pinned allowance"
                            report.add("serve", result)
                            report.skip(
                                f"serve/{label}/ctx{context}/c{concurrency}/{env_name}/http",
                                "environment: host pinned allowance (free physical RAM < ask)")
                            continue
                    report.check(f"serve/{label}/ctx{context}/c{concurrency}/{env_name}/http", ok,
                                 f"statuses={[r['status'] for r in responses]} "
                                 f"alloc={result['alloc_failures'][:1]}")
                    hits = [NEEDLE_CODE.lower() in (r["text"] or "").lower() for r in responses]
                    result["needle_hits"] = hits
                    report.check(f"serve/{label}/ctx{context}/c{concurrency}/{env_name}/needle",
                                 all(hits) and bool(hits), f"hits={hits}")
                    report.check(f"serve/{label}/ctx{context}/c{concurrency}/{env_name}/replay",
                                 replay_stable, f"replays={args.repeats}")
                    # Three-tier band: the idle free VRAM reported by /control/state.runtime
                    # (WDDM free) should stay inside [band_low, band_high] MiB after the requests.
                    free_mib = None
                    runtime = (state_after or {}).get("runtime") if isinstance(state_after, dict) else None
                    if isinstance(runtime, dict):
                        free_mib = runtime.get("free_mib")
                    result["vram_free_mib"] = free_mib
                    result["wddm_active"] = (runtime or {}).get("wddm_active")
                    band_ok = None
                    if isinstance(free_mib, (int, float)) and free_mib >= 0:
                        band_ok = args.band_low <= free_mib <= args.band_high
                        result["band_ok"] = band_ok
                        if args.require_band:
                            report.check(
                                f"serve/{label}/ctx{context}/c{concurrency}/{env_name}/band",
                                band_ok, f"free={free_mib} MiB band=[{args.band_low},{args.band_high}]")
                        else:
                            print(
                                f"INFO serve band {label}/ctx{context}/c{concurrency}/{env_name} "
                                f"free_mib={free_mib} band_ok={band_ok}", flush=True)
                    responses_by_env[env_name] = [r["text"] for r in responses]
                # ---- end of env loop: env-arm comparisons ----
                texts = responses_by_env
                unfused = texts.get("unfused")
                wide = texts.get("wide")
                fuse = texts.get("wide_fuse_red")
                if unfused is not None and wide is not None:
                    same = bool(unfused) and unfused == wide
                    report.add("serve", {"artifact": label, "arm": "compare",
                                         "context": context, "concurrency": concurrency,
                                         "batch": batch, "spec": spec, "draft": draft,
                                         "verify_width": batch * (draft + 1),
                                         "wide_response_exact_vs_unfused": same})
                    if args.require_wide_exact and not same:
                        report.check(
                            f"serve/{label}/ctx{context}/c{concurrency}/wide_eq_unfused",
                            same, "response text differs")
                if wide is not None and fuse is not None:
                    same = bool(wide) and wide == fuse
                    report.add("serve", {"artifact": label, "arm": "compare_fuse_red",
                                         "context": context, "concurrency": concurrency,
                                         "batch": batch, "spec": spec, "draft": draft,
                                         "verify_width": batch * (draft + 1),
                                         "fuse_red_bitexact_vs_wide": same})
                    report.check(f"serve/{label}/ctx{context}/c{concurrency}/fuse_red_bitexact",
                                 same, "wide+FUSE_RED response differs from wide")


# ---------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------

def main():
    global ROOT, EXE, PPL_EXE, SERVE_EXE, TIMEOUT, PROMPT_TEXT, PPL_SHORT_TEXT, PPL_LONG_TEXT
    global REQUIRE_WIDE_EXACT, CLI_KV_DTYPE, CLI_KV_FALLBACK, ARTIFACT_KV

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("suite", nargs="?", default="cli", choices=["cli", "alloc", "serve", "all"])
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--exe-dir", default="",
                    help="directory holding ninfer.exe / ninfer-perplexity.exe / ninfer-serve.exe; "
                         "default <root>\\build-win\\apps")
    ap.add_argument("--artifact", action="append", default=[],
                    help="label=path; repeatable. Default: q4native (2048x256) + flashnext (2560x320)")
    ap.add_argument("--only-artifacts", default="", help="comma-separated labels to keep")
    ap.add_argument("--out", default="")
    ap.add_argument("--timeout", type=int, default=1200)
    ap.add_argument("--ppl-long-text", default=r"D:\ninfer-4090\n4_q1.txt")
    ap.add_argument("--require-wide-exact", action="store_true",
                    help="treat any unfused-vs-wide id/response difference as a hard failure")
    # serve-only options
    ap.add_argument("--contexts", default="32768,131072,262144")
    ap.add_argument("--concurrency", default="1,4,8")
    ap.add_argument("--serve-spec", default="mtp")
    ap.add_argument("--serve-draft", type=int, default=7)
    ap.add_argument("--serve-kv-dtype", default="rk4v4")
    ap.add_argument("--cli-kv-dtype", default="fp8",
                    help="primary KV dtype for the CLI/PPL/alloc suites (canonical fp8)")
    ap.add_argument("--cli-kv-fallback", default="rk4v4",
                    help="fallback when the artifact's attention geometry rejects the primary dtype")
    ap.add_argument("--artifact-kv", action="append", default=[],
                    help="label=kv_dtype; overrides the CLI/PPL/alloc (and serve) KV dtype for an "
                         "artifact, e.g. flashnext=rk4v4, so the fallback retry is not needed")
    ap.add_argument("--serve-arg", action="append", default=[],
                    help="extra literal argv for ninfer-serve (repeatable)")
    ap.add_argument("--serve-batch", type=int, default=0,
                    help="concurrent requests per (context, concurrency) arm; default = concurrency")
    ap.add_argument("--serve-envs", default="unfused,wide,wide_fuse_red",
                    help="env arms: unfused (clean), wide (base+NG4), wide_fuse_red (all three)")
    ap.add_argument("--serve-extra-env", action="append", default=[],
                    help="KEY=VALUE added to every serve arm (e.g. NINFER_ALLOC_DEBUG=1)")
    ap.add_argument("--repeats", type=int, default=2,
                    help="extra identical batches after the calibration/warm-up batches")
    ap.add_argument("--prefill-chunk", type=int, default=0)
    ap.add_argument("--controller-mode", default="auto")
    ap.add_argument("--port", type=int, default=18440)
    ap.add_argument("--startup-timeout", type=float, default=1800.0)
    ap.add_argument("--request-timeout", type=float, default=3600.0)
    ap.add_argument("--needle-tokens", type=int, default=0,
                    help="target prompt tokens; 0 = context minus a safety margin")
    ap.add_argument("--needle-max-tokens", type=int, default=32)
    ap.add_argument("--chars-per-token", type=float, default=3.2,
                    help="conservative first-pass chars/token; rescales from usage.prompt_tokens")
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--band-low", type=float, default=1200.0)
    ap.add_argument("--band-high", type=float, default=1300.0)
    ap.add_argument("--require-band", action="store_true")
    args = ap.parse_args()

    ROOT = Path(args.root)
    EXE = ROOT / "build-win" / "apps" / "ninfer.exe"
    PPL_EXE = ROOT / "build-win" / "apps" / "ninfer-perplexity.exe"
    SERVE_EXE = ROOT / "build-win" / "apps" / "ninfer-serve.exe"
    if args.exe_dir:
        EXE = Path(args.exe_dir) / "ninfer.exe"
        PPL_EXE = Path(args.exe_dir) / "ninfer-perplexity.exe"
        SERVE_EXE = Path(args.exe_dir) / "ninfer-serve.exe"
    TIMEOUT = args.timeout
    REQUIRE_WIDE_EXACT = args.require_wide_exact
    CLI_KV_DTYPE = args.cli_kv_dtype
    CLI_KV_FALLBACK = args.cli_kv_fallback
    ARTIFACT_KV = {}
    for item in args.artifact_kv:
        label, sep, kv = item.partition("=")
        if not sep or not label or not kv:
            raise SystemExit(f"bad --artifact-kv {item!r}, want label=kv_dtype")
        ARTIFACT_KV[label] = kv

    prompt_file = ROOT / ".temp" / "qsa_stream" / "gate_prompt_400.txt"
    if not prompt_file.exists():
        raise SystemExit(f"missing gate prompt: {prompt_file}")
    PROMPT_TEXT = prompt_file.read_text(encoding="utf-8")[:400]
    PPL_SHORT_TEXT = str(ROOT / ".temp" / "p48" / "ppl_text.txt")
    PPL_LONG_TEXT = args.ppl_long_text if Path(args.ppl_long_text).exists() else None

    artifacts = dict(DEFAULT_ARTIFACTS)
    for item in args.artifact:
        label, sep, path = item.partition("=")
        if not sep:
            raise SystemExit(f"bad --artifact {item!r}, want label=path")
        artifacts[label] = path
    if args.only_artifacts:
        keep = {x.strip() for x in args.only_artifacts.split(",") if x.strip()}
        artifacts = {k: v for k, v in artifacts.items() if k in keep}

    out = Path(args.out) if args.out else (ROOT / ".temp" / "hc-wide-gates")
    if not out.is_absolute():
        out = (ROOT / out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    telemetry_before = host_telemetry(out)

    report = Report()
    suites = ["cli", "alloc"] if args.suite == "all" else [args.suite]
    for suite in suites:
        if suite in ("cli", "alloc") and not EXE.exists():
            report.check(f"{suite}/binary", False, f"missing {EXE}")
            continue
        if suite == "serve" and not SERVE_EXE.exists():
            report.check("serve/binary", False, f"missing {SERVE_EXE}")
            continue
        if suite == "cli":
            if not PPL_EXE.exists():
                report.check("cli/ppl_binary", False, f"missing {PPL_EXE}")
                continue
            suite_cli(report, artifacts, out)
        elif suite == "alloc":
            suite_alloc(report, artifacts, out)
        elif suite == "serve":
            suite_serve(report, artifacts, out, args)

    # ---- report files ----
    result = {
        "when": time.strftime("%Y-%m-%d %H:%M:%S"),
        "root": str(ROOT),
        "exes": {"ninfer": str(EXE), "perplexity": str(PPL_EXE), "serve": str(SERVE_EXE)},
        "artifacts": artifacts,
        "host_telemetry": {"before": telemetry_before, "after": host_telemetry(out)},
        "checks": report.checks,
        "failed_checks": [c for c in report.checks if not c["ok"]],
        "records": report.records,
    }
    (out / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    failed = result["failed_checks"]
    lines = ["# HC wide three-tier gate report", "", f"when: {result['when']}",
             f"artifacts: {', '.join(artifacts)}", "",
             f"checks: {len(report.checks)} total, {len(failed)} failed", ""]
    for c in report.checks:
        status = "SKIP" if c.get("skipped") else ("PASS" if c["ok"] else "FAIL")
        lines.append(f"- {status} {c['name']}" +
                     (f" — {c['detail']}" if c["detail"] else ""))
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out / 'report.json'} and report.md; failed_checks={len(failed)}", flush=True)
    return 0 if not failed else 1


ROOT = Path(DEFAULT_ROOT)
EXE = PPL_EXE = SERVE_EXE = Path("")
TIMEOUT = 1200
PROMPT_TEXT = ""
PPL_SHORT_TEXT = ""
PPL_LONG_TEXT = None
REQUIRE_WIDE_EXACT = False
CLI_KV_DTYPE = "fp8"
CLI_KV_FALLBACK = "rk4v4"
ARTIFACT_KV = {}

if __name__ == "__main__":
    sys.exit(main())
