r"""Serve the console and expose LMCache's Prometheus metrics to it as JSON.

Why this exists: LMCache's HTTP server sends no CORS headers, so a dashboard opened from
file:// cannot read http://127.0.0.1:18080/metrics directly. This serves the page and the
metrics from one origin, which also means the browser never needs a CORS exception.

Parsing happens here rather than in the page so the front end only has to read named fields,
and so the metric-name mapping lives next to the code that can be checked against the source.

Also serves /api/gpu.json: NVML telemetry (power / clocks / temperature / fan / clocks
event reasons, plus low-frequency PCIe throughput) sampled on a side thread. Everything is
a control-path read: it never touches a CUDA context and cannot affect kernel timing,
PPL or hash gates. Voltage is deliberately absent — nvml.dll exports no voltage symbol
and `nvidia-smi -q -d VOLTAGE` is empty on GeForce; power-limit plus the power-cap event
bits are the honest substitute.

And /api/engine.json: the engine's own /monitor/info|snapshot|events, polled at 1 Hz and
subscribed once for events from this same process (no second collector). Counters are
converted to rates here so the page only reads numbers; a failed poll marks a gap and the
page breaks the line instead of interpolating. When the engine is unreachable the payload
says so (ok=false plus a reason) and the page shows nothing rather than a stand-in: every
number on the page is a measurement, and "no engine" reads as "no data".

And /api/launch, /api/launch/stop, /api/launch/status.json, /api/models.json: start and stop
one ninfer-serve from the page. The page chooses a .ninfer file under a configured models root
and fills in the knobs; this process validates every field and spawns the engine without a shell,
so nothing the page sends can become a command. One child at a time — a second engine on the same
GPU would invalidate every number the page exists to show.

Usage:
    python lmcache_console.py [--port 8099] [--upstream http://127.0.0.1:18080/metrics]
                              [--engine http://127.0.0.1:11438] [--models-root R:\model]
"""

from __future__ import annotations

import argparse
import collections
import ctypes
import datetime
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading

import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Matches "name{labels} value" and "name value". Prometheus text format allows a trailing timestamp
# after the value, which we ignore.
SAMPLE = re.compile(r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+(?P<value>[^\s]+)")

# The metrics worth putting on a dashboard, grouped the way they will be displayed. Anything not
# listed here is still counted in "families" so a newly appearing metric is noticed rather than
# silently ignored.
GROUPS = {
    "l1": {
        "usage_ratio": "lmcache_mp_l1_usage_ratio",
        "memory_bytes": "lmcache_mp_l1_memory_usage_bytes",
        "staging_bytes": "lmcache_mp_l1_staging_bytes",
        "evict_ticks": "lmcache_mp_l1_eviction_loop_ticks_total",
    },
    "l2": {
        "store_adapters": "lmcache_mp_l2_store_adapters",
        "prefetch_adapters": "lmcache_mp_l2_prefetch_adapters",
    },
    "jobs": {
        "active_prefetch": "lmcache_mp_active_prefetch_jobs",
        "active_p2p_lookup": "lmcache_mp_active_p2p_lookup_jobs",
    },
    "events": {
        "queue_depth": "lmcache_mp_event_bus_queue_depth",
        "dropped": "lmcache_mp_event_bus_dropped_events_total",
        "log_depth": "lmcache_mp_kv_events_log_depth",
        "drain_lag_s": "lmcache_mp_event_bus_drain_lag_seconds",
    },
    "process": {
        "rss_bytes": "process_resident_memory_bytes",
        "cpu_seconds": "process_cpu_seconds_total",
        "open_fds": "process_open_fds",
    },
}

LOOKING_FOR = [
    "lmcache_mp_lookup_hit",
    "lmcache_mp_lookup_total",
    "lmcache_mp_retrieve_hit",
]


def parse_prometheus(text: str) -> tuple[dict[str, float], set[str]]:
    """Return {metric_name: summed value} and the set of every family present.

    Summing across label sets is deliberate: a dashboard row answers "how much in total", and the
    per-label split is not worth a second panel yet.
    """
    values: dict[str, float] = {}
    families: set[str] = set()
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = SAMPLE.match(line)
        if not match:
            continue
        name = match.group("name")
        families.add(name)
        try:
            value = float(match.group("value"))
        except ValueError:
            continue  # NaN / Inf as text; not useful on a gauge row
        values[name] = values.get(name, 0.0) + value
    return values, families


def build_snapshot(upstream: str, timeout: float = 3.0) -> dict:
    stamp = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    try:
        with urllib.request.urlopen(upstream, timeout=timeout) as response:
            text = response.read().decode("utf-8", "replace")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {"ok": False, "at": stamp, "upstream": upstream, "error": str(exc)}

    values, families = parse_prometheus(text)
    snapshot: dict = {"ok": True, "at": stamp, "upstream": upstream,
                      "samples": len(values), "families": sorted(families)}
    for group, mapping in GROUPS.items():
        snapshot[group] = {
            field: values.get(metric) for field, metric in mapping.items()
        }
    # Reported so the dashboard can say "尚未出现" instead of drawing a zero that means nothing.
    snapshot["hit_metrics_present"] = sorted(n for n in families if n.startswith("lmcache_mp_lookup"))
    snapshot["hit_metrics_missing"] = [n for n in LOOKING_FOR if n not in families]
    return snapshot


# ------------------------------------------------------------------ GPU (NVML)

# Measured on the RTX 4090 (driver 621.01): the scalar getters below cost microseconds per
# call; nvmlDeviceGetPcieThroughput blocks ~31 ms each because it waits for the driver's
# counter window, so it runs only every PCIE_EVERY ticks on this side thread and never
# inline with anything timing-sensitive.
NVML_EVENT_BITS = (
    (0x01, "gpu_idle"),
    (0x02, "applications_clocks"),
    (0x04, "sw_power_cap"),
    (0x08, "hw_power_cap"),
    (0x10, "sw_thermal_slowdown"),
    (0x20, "hw_thermal_slowdown"),
    (0x40, "hw_slowdown"),
    (0x80, "sync_boost"),
)


class NvmlMemory(ctypes.Structure):
    """nvmlMemory_t: three sizes in bytes."""

    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong),
                ("used", ctypes.c_ulonglong)]


class MemoryStatusEx(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def host_memory() -> dict:
    """System RAM as Windows reports it, in MiB.

    The page has to show physical VRAM and RAM while an engine owns the card. The engine
    publishes logical KV pages, not hardware counters, so the two panels used to go blank at
    exactly the moment a loaded engine made them interesting.
    """
    try:
        status = MemoryStatusEx()
        status.dwLength = ctypes.sizeof(MemoryStatusEx)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return {}
        mib = 1024.0 * 1024.0
        return {"total_mib": status.ullTotalPhys / mib,
                "avail_mib": status.ullAvailPhys / mib,
                "load_percent": float(status.dwMemoryLoad)}
    except Exception:  # noqa: BLE001 - a missing Win32 call must not take the console down
        return {}


class GpuCollector:
    """Samples NVML telemetry on a side thread and keeps a short history.

    Without nvmlInit_v2() every call returns NVML_ERROR_UNINITIALIZED instantly — the one
    trap here. When NVML is unusable the snapshot reports ok=false with a reason instead
    of fake zeros, and per-field failures leave that field absent for the same reason.
    """
    HISTORY = 60        # ~1 minute at 1 Hz
    PCIE_EVERY = 5      # every ~5 s; each call blocks ~31 ms on this thread

    ARGTYPES = {
        "nvmlDeviceGetHandleByIndex": [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)],
        "nvmlDeviceGetPowerUsage": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)],
        "nvmlDeviceGetClockInfo": [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)],
        "nvmlDeviceGetTemperature": [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)],
        "nvmlDeviceGetFanSpeed": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)],
        "nvmlDeviceGetCurrentClocksEventReasons": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulonglong)],
        "nvmlDeviceGetPowerManagementLimit": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)],
        "nvmlDeviceGetPcieThroughput": [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)],
        "nvmlDeviceGetMemoryInfo": [ctypes.c_void_p, ctypes.POINTER(NvmlMemory)],
    }
    REQUIRED = (
        "nvmlDeviceGetHandleByIndex",
        "nvmlDeviceGetPowerUsage",
        "nvmlDeviceGetClockInfo",
        "nvmlDeviceGetTemperature",
        "nvmlDeviceGetCurrentClocksEventReasons",
    )

    def __init__(self, interval: float = 1.0):
        self.interval = interval
        self.lock = threading.Lock()
        self.hist: dict[str, list[float]] = {k: [] for k in ("power", "sm", "mem", "temp", "fan")}
        self.current: dict = {}
        self.pcie: dict = {"at": None, "rx_kb": None, "tx_kb": None}
        self.power_limit_w: float | None = None
        self.reason: str | None = None
        self._ticks = 0
        self.nvml, self.handle = self._open()
        if self.nvml is not None:
            threading.Thread(target=self._loop, daemon=True).start()

    def _open(self):
        try:
            nvml = ctypes.CDLL("nvml.dll")
        except OSError as exc:
            self.reason = f"nvml.dll 不可用（{exc}）"
            return None, None
        init = getattr(nvml, "nvmlInit_v2", None)
        if init is None:
            self.reason = "nvmlInit_v2 未导出"
            return None, None
        init.restype = ctypes.c_uint
        if init() != 0:                                  # 0 == NVML_SUCCESS
            self.reason = "nvmlInit_v2 失败（无 NVIDIA 驱动？）"
            return None, None
        for name, argtypes in self.ARGTYPES.items():
            fn = getattr(nvml, name, None)
            if fn is None:
                if name in self.REQUIRED:
                    self.reason = f"{name} 未导出"
                    return None, None
                continue                                  # optional getter: skip quietly
            fn.restype = ctypes.c_uint
            fn.argtypes = argtypes
        handle = ctypes.c_void_p()
        if nvml.nvmlDeviceGetHandleByIndex(0, ctypes.byref(handle)) != 0:
            self.reason = "GetHandleByIndex 失败（无 NVIDIA GPU？）"
            return None, None
        return nvml, handle

    def _loop(self) -> None:
        nvml, h = self.nvml, self.handle
        u, ull = ctypes.c_uint(), ctypes.c_ulonglong()
        sm_type, mem_type, temp_gpu, pcie_rx, pcie_tx = 1, 2, 0, 0, 1
        while True:
            sample: dict = {}
            if nvml.nvmlDeviceGetPowerUsage(h, ctypes.byref(u)) == 0:
                sample["power"] = u.value / 1000.0
                if self.power_limit_w is None and hasattr(nvml, "nvmlDeviceGetPowerManagementLimit"):
                    if nvml.nvmlDeviceGetPowerManagementLimit(h, ctypes.byref(u)) == 0:
                        self.power_limit_w = u.value / 1000.0
            if nvml.nvmlDeviceGetClockInfo(h, sm_type, ctypes.byref(u)) == 0:
                sample["sm"] = u.value
            if nvml.nvmlDeviceGetClockInfo(h, mem_type, ctypes.byref(u)) == 0:
                sample["mem"] = u.value
            if nvml.nvmlDeviceGetTemperature(h, temp_gpu, ctypes.byref(u)) == 0:
                sample["temp"] = u.value
            if hasattr(nvml, "nvmlDeviceGetFanSpeed") and nvml.nvmlDeviceGetFanSpeed(h, ctypes.byref(u)) == 0:
                sample["fan"] = u.value
            if nvml.nvmlDeviceGetCurrentClocksEventReasons(h, ctypes.byref(ull)) == 0:
                sample["events"] = ull.value
            if hasattr(nvml, "nvmlDeviceGetMemoryInfo"):
                memory = NvmlMemory()
                if nvml.nvmlDeviceGetMemoryInfo(h, ctypes.byref(memory)) == 0 and memory.total:
                    # Physical VRAM, which the engine never publishes: it reports logical KV pages.
                    sample["vram_used_mib"]  = memory.used / 1048576.0
                    sample["vram_total_mib"] = memory.total / 1048576.0
            with self.lock:
                self.current = sample
                for key in ("power", "sm", "mem", "temp", "fan"):
                    if key in sample:
                        self.hist[key].append(sample[key])
                        if len(self.hist[key]) > self.HISTORY:
                            del self.hist[key][0]
            self._ticks += 1
            if self._ticks % self.PCIE_EVERY == 0 and hasattr(nvml, "nvmlDeviceGetPcieThroughput"):
                rx, tx = ctypes.c_uint(), ctypes.c_uint()
                ok_rx = nvml.nvmlDeviceGetPcieThroughput(h, pcie_rx, ctypes.byref(rx)) == 0
                ok_tx = nvml.nvmlDeviceGetPcieThroughput(h, pcie_tx, ctypes.byref(tx)) == 0
                if ok_rx or ok_tx:
                    with self.lock:
                        self.pcie = {
                            "at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                            "rx_kb": rx.value if ok_rx else None,
                            "tx_kb": tx.value if ok_tx else None,
                        }
            time.sleep(self.interval)

    def snapshot(self) -> dict:
        with self.lock:
            current = dict(self.current)
            hist = {k: list(v) for k, v in self.hist.items()}
            pcie = dict(self.pcie)
            limit = self.power_limit_w
        mask = current.get("events")
        active = [key for bit, key in NVML_EVENT_BITS if mask is not None and (mask & bit)]
        return {
            "ok": self.nvml is not None,
            "reason": self.reason,
            "at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "power_limit_w": limit,
            "current": current,
            "event_reasons": {"mask": mask, "active": active},
            "history": hist,
            "pcie": pcie,
            "ram": host_memory(),
            "samples": max((len(v) for v in hist.values()), default=0),
        }


def empty_rate_payload() -> dict:
    """Task-62: versioned shape even when no engine/rate is known yet."""
    window = {"window_seconds": None, "decode_tps": None, "prefill_tps": None}
    return {"basis": "service_interval_wall", "idle_included": True,
            "decode_tps": None, "prefill_tps": None, "window_seconds": None,
            "band": {"decode": None, "prefill": None, "ttft": None},
            "rolling_15s": dict(window), "rolling_30s": dict(window),
            "cumulative": dict(window)}


class EngineCollector:
    """Polls the engine's /monitor endpoints on this process's own threads.

    One process serves three sources (LMCache, NVML, engine). The engine poll is a
    control-path read like the others: /monitor/snapshot copies already-published counters,
    so a 1 Hz poll cannot perturb kernel timing, PPL or the hash gates.

    Rates come from differencing cumulative engine counters and the wall time between two
    polls of this side. Nothing is interpolated: a poll that fails twice in a row is recorded
    as a gap and the rate fields go None, which the page draws as a broken line. ONE missed
    poll is not a gap - the last good payload keeps being served, so the page repeats a point
    instead of drawing a break. Fields the engine does not publish stay absent rather than zero.
    """

    HISTORY = 64         # 1 Hz points kept for 5 s band + 15/30 s rolling wall averages
    EVENT_TAIL = 64      # events handed to the page per poll
    INFO_EVERY = 1.0     # /monitor/info is static; still polled at the same 1 Hz cadence
    WINDOW = 5.0         # engine's own throughput log uses a 5 s interval
    # Task-62: these are wall-clock service averages (idle/prefill wait included), not active-work
    # request speeds. Keep the 5 s value for compatibility and expose longer rolling windows from
    # the same 1 Hz samples (no extra polling, no per-token work).
    ROLLING_WINDOWS = (15.0, 30.0)
    # A single missed poll is normal (a busy control path). Breaking on it used to cost more than
    # the miss: _failed clears the rate history, so the next success needed a full 5 s window
    # again - one lost sample became a 6-7 s hole in the curve.
    FAILURES_BEFORE_BREAK = 3
    # /monitor/snapshot copies published counters and answers in single-digit milliseconds on an
    # idle engine, but it used to queue behind the worker's whole execution round: measured 4.4 s
    # inside a 6.0 s prefill and ~100 s for a 163k-token prompt. A 2.5 s budget turned that into a
    # false "engine down" and a blank block in the curve. The engine now publishes the gauges with
    # the stats (EngineCore::memory_summary), so this budget is a real timeout again - long enough
    # to absorb a stalled control path, short enough that three of them still fit in one 12 s gap.
    SNAPSHOT_TIMEOUT = 4.0

    def __init__(self, base: str, interval: float = 1.0, api_key: str | None = None):
        self.base = base.rstrip("/")
        self.interval = interval
        # Same credential the engine's own pre-routing handler checks; empty means the engine was
        # started without one (the local default), and no header is sent.
        self.api_key = api_key or ""
        self.lock = threading.Lock()
        self.data: dict = {}
        self.info: dict | None = None
        self.info_at = 0.0
        self.events: collections.deque = collections.deque(maxlen=256)
        self.history: collections.deque = collections.deque(maxlen=self.HISTORY)
        self.counter_hist: collections.deque = collections.deque(maxlen=self.HISTORY)
        self.prev: dict | None = None
        # Task-62 cumulative is since this collector's first good sample (or last engine restart);
        # it is a wall average too, so it includes any idle between requests after attach.
        self.cumulative_origin: dict | None = None
        self.failures = 0
        self.ok = False
        self.reason = "尚未采样"
        self.last_gap_reason = ""
        self.last_gap_reason = ""
        self.gaps = 0
        self.gap_seconds = 0.0
        self.last_success = 0.0
        self.down = False
        self.event_ok = False
        self.event_reason = "尚未连接"
        self.event_gaps = 0
        self.event_down = False
        self.samples = 0
        self._stop = threading.Event()
        threading.Thread(target=self._poll_loop, daemon=True).start()
        threading.Thread(target=self._events_loop, daemon=True).start()

    # -- transport -------------------------------------------------------
    def request(self, path: str, *, data: bytes | None = None, method: str | None = None,
                timeout: float = 2.5) -> urllib.request.Request:
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        if data is not None:
            headers["Content-Type"] = "application/json"
        return urllib.request.Request(self.base + path, data=data, headers=headers,
                                      method=method)

    def _get_json(self, path: str, timeout: float = 2.5) -> dict:
        with urllib.request.urlopen(self.request(path, timeout=timeout), timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8", "replace"))

    @staticmethod
    def _counter(value) -> float:
        return float(value) if isinstance(value, (int, float)) else 0.0

    # -- snapshot polling ------------------------------------------------
    def _sleep_until(self, deadline: float) -> None:
        """Sleep to a fixed phase so the cadence stays 1 Hz instead of 1 Hz + request time.

        Sleeping interval seconds AFTER the work makes every period longer than the interval; the
        page samples at a fixed 1 Hz, so the two clocks drift apart and the points the page draws
        stop lining up with the samples the console took.
        """
        delay = deadline - time.monotonic()
        if delay > 0:
            self._stop.wait(delay)

    def _poll_loop(self) -> None:
        while not self._stop.is_set():
            at = time.monotonic()
            try:
                # The engine publishes the memory gauges with the stats, so this read no longer
                # waits for the execution round (see SNAPSHOT_TIMEOUT).
                snapshot = self._get_json("/monitor/snapshot", timeout=self.SNAPSHOT_TIMEOUT)
                if not isinstance(snapshot, dict):
                    raise ValueError("snapshot is not an object")
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                self._failed(f"/monitor/snapshot: {exc}", at)
                self._sleep_until(at + self.interval)
                continue

            runtime = (snapshot.get("engine") or {}).get("runtime") or {}
            counters = {
                "prompt_tokens": self._counter(runtime.get("prompt_tokens")),
                "prefill_tokens": self._counter(runtime.get("computed_prefill_tokens")),
                "decode_tokens": self._counter(runtime.get("committed_decode_tokens")),
                "generated_tokens": self._counter(runtime.get("generated_tokens")),
                "decode_rounds": self._counter(runtime.get("decode_rounds")),
                "running_requests": self._counter(runtime.get("running_requests")),
                "prefilling_requests": self._counter(runtime.get("prefilling_requests")),
                "waiting_requests": self._counter(runtime.get("waiting_requests")),
            }
            service = snapshot.get("service") or {}
            ttft = service.get("ttft") or {}
            ttft_bins = ttft.get("bins") or []
            ttft_count = self._counter(sum(ttft_bins)) if ttft_bins else 0.0
            ttft_sum = self._counter(ttft.get("sum_seconds"))

            point = {"at": at, "decode": counters["decode_tokens"],
                     "prefill": counters["prefill_tokens"]}
            rate_1s = None
            raw = None
            if self.prev is not None:
                dt = at - self.prev["at"]
                if dt <= 0:
                    dt = 1e-3
                d_decode = counters["decode_tokens"] - self.prev["decode"]
                d_prefill = counters["prefill_tokens"] - self.prev["prefill"]
                if d_decode < 0 or d_prefill < 0:
                    # Counter went backwards: the engine restarted. Not a rate.
                    with self.lock:
                        self.gaps += 1
                    self.prev = None
                    self.history.clear()
                    self.counter_hist.clear()
                    point["decode_rate"] = None
                    point["prefill_rate"] = None
                else:
                    rate_1s = {
                        "decode_tps": d_decode / dt,
                        "prefill_tps": d_prefill / dt,
                        "ttft_ms": (1000.0 * (ttft_sum - self.prev["ttft_sum"]) /
                                    (ttft_count - self.prev["ttft_count"])
                                    if ttft_count > self.prev["ttft_count"] else None),
                    }
                    point["decode_rate"] = rate_1s["decode_tps"]
                    point["prefill_rate"] = rate_1s["prefill_tps"]
                    raw = {"window_seconds": dt, "decode_tokens": d_decode,
                           "prefill_tokens": d_prefill,
                           "ttft_samples": ttft_count - self.prev["ttft_count"],
                           "ttft_sum_seconds": ttft_sum - self.prev["ttft_sum"],
                           "basis": "service_interval_wall", "idle_included": True}
            else:
                point["decode_rate"] = None
                point["prefill_rate"] = None

            if self.prev is None:
                # First good sample, or the first after a counter reset/collector gap: cumulative
                # starts here so a restart never divides a new counter by an old baseline.
                self.cumulative_origin = {"at": at, "decode": counters["decode_tokens"],
                                          "prefill": counters["prefill_tokens"]}
            self.history.append(point)
            self.counter_hist.append(point)

            window = self._window_rate()
            rolling = self._rolling_rates()
            cumulative = self._cumulative_rate(at)
            self.prev = {"at": at, "decode": counters["decode_tokens"],
                         "prefill": counters["prefill_tokens"],
                         "ttft_sum": ttft_sum, "ttft_count": ttft_count}
            if self.down:
                self.down = False
            self.ok = True
            self.reason = ""
            self.failures = 0
            self.last_success = at
            self.samples += 1
            self._refresh_info(at)
            self._publish(snapshot, counters, service, window, rate_1s, raw, rolling, cumulative)
            self._sleep_until(at + self.interval)

    def _rate_window(self, seconds: float, include_band: bool = False) -> dict:
        """Wall-clock token rate over the newest `seconds` of 1 Hz counter samples.

        All values are SERVICE INTERVAL WALL AVERAGES: idle, queue/prefill wait and time spent on
        other requests are in the denominator. They are not active-work request speeds. The window
        is a TIME window, never a count of points: the deque holds more points than the window
        needs so a slow poll cannot silently stretch a declared window.
        """
        empty = {"window_seconds": None, "decode_tps": None, "prefill_tps": None}
        if include_band:
            empty["band"] = {"decode": None, "prefill": None, "ttft": None}
        if len(self.history) < 2:
            return empty
        newest = self.history[-1]
        cutoff = newest["at"] - seconds
        window = [p for p in self.history if p["at"] >= cutoff]
        # Start at the newest point at or before the cutoff so the reported span is the declared
        # window and never a shorter stretch that would over-read a burst.
        earlier = [p for p in self.history if p["at"] <= cutoff]
        if earlier:
            window = [earlier[-1], *window]
        span = (newest["at"] - window[0]["at"]) if len(window) > 1 else 0.0
        if include_band:
            decode_band = [p["decode_rate"] for p in window if p.get("decode_rate") is not None]
            prefill_band = [p["prefill_rate"] for p in window if p.get("prefill_rate") is not None]
            empty["band"] = {
                "decode": [min(decode_band), max(decode_band)] if decode_band else None,
                "prefill": [min(prefill_band), max(prefill_band)] if prefill_band else None,
                "ttft": None,
            }
        if span < seconds * 0.8:
            return {"window_seconds": span if span else None,
                    "decode_tps": None, "prefill_tps": None, **(
                        {"band": empty["band"]} if include_band else {})}
        oldest = window[0]
        result = {"window_seconds": span,
                  "decode_tps": (newest["decode"] - oldest["decode"]) / span,
                  "prefill_tps": (newest["prefill"] - oldest["prefill"]) / span}
        if include_band:
            result["band"] = empty["band"]
        return result

    def _rolling_rates(self) -> dict:
        return {f"rolling_{int(seconds)}s": self._rate_window(seconds)
                for seconds in self.ROLLING_WINDOWS}

    def _cumulative_rate(self, at: float) -> dict:
        """Cumulative wall average since this collector attached (reset after engine restart)."""
        origin = self.cumulative_origin
        newest = self.history[-1] if self.history else None
        span = (at - origin["at"]) if origin is not None else 0.0
        if origin is None or newest is None or span <= 0.0:
            return {"window_seconds": None, "decode_tps": None, "prefill_tps": None}
        return {"window_seconds": span,
                "decode_tps": (newest["decode"] - origin["decode"]) / span,
                "prefill_tps": (newest["prefill"] - origin["prefill"]) / span}

    def _window_rate(self) -> dict:
        """Legacy 5 s wall window plus its 1 s min/max band (kept for compatibility)."""
        window = self._rate_window(self.WINDOW, include_band=True)
        window["ttft_ms"] = None
        return window

    def _refresh_info(self, at: float) -> None:
        if self.info is not None and at - self.info_at < self.INFO_EVERY:
            return
        try:
            info = self._get_json("/monitor/info")
            if isinstance(info, dict):
                self.info = info
                self.info_at = at
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            pass  # identity is optional; the snapshot is the source of truth for numbers

    def _publish(self, snapshot: dict, counters: dict, service: dict, window: dict,
                 rate_1s: dict | None, raw: dict | None, rolling: dict | None = None,
                 cumulative: dict | None = None) -> None:
        empty_window = {"window_seconds": None, "decode_tps": None, "prefill_tps": None}
        rolling = rolling or {}
        with self.lock:
            self.data = {
                "ok": True,
                "at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                "base": self.base,
                "error": None,
                "info": self.info,
                "info_age_seconds": (round(time.monotonic() - self.info_at, 1)
                                     if self.info else None),
                "snapshot": snapshot,
                "counters": counters,
                "rate": {
                    # Task-62 semantics: all throughput values below are service-interval WALL
                    # averages (idle/prefill wait included). They are not active request speeds.
                    "basis": "service_interval_wall",
                    "idle_included": True,
                    "decode_tps_1s": (rate_1s or {}).get("decode_tps"),
                    "prefill_tps_1s": (rate_1s or {}).get("prefill_tps"),
                    "ttft_ms_1s": (rate_1s or {}).get("ttft_ms"),
                    # Legacy 5 s window: top-level numbers kept for compatibility. band is the
                    # min/max of the per-second (1 Hz) rates inside that window, not a CI.
                    "decode_tps": window["decode_tps"],
                    "prefill_tps": window["prefill_tps"],
                    "window_seconds": window["window_seconds"],
                    "band": window["band"],
                    "rolling_15s": rolling.get("rolling_15s") or dict(empty_window),
                    "rolling_30s": rolling.get("rolling_30s") or dict(empty_window),
                    # Cumulative wall average since this collector attached (resets on engine
                    # restart/counter rollback); window_seconds is its elapsed wall time.
                    "cumulative": cumulative or dict(empty_window),
                },
                "last_interval": raw,
                "service": service,
                "events": self._recent_events(),
                "recent_ttft_ms": self._recent_ttft_ms(),
                "health": {"samples": self.samples, "failures": self.failures,
                           "gaps": self.gaps, "gap_seconds": round(self.gap_seconds, 1),
                           "gap_reason": self.last_gap_reason or None,
                           "last_success_seconds_ago":
                               round(time.monotonic() - self.last_success, 1)
                               if self.last_success else None,
                           "event_ok": self.event_ok, "event_reason": self.event_reason,
                           "event_gaps": self.event_gaps,
                           "event_subscribers": self._event_slot("subscribers"),
                           "event_capacity": self._event_slot("capacity")},
            }

    def _event_slot(self, field: str):
        """The event fan-out's own slot count, as the engine reports it.

        Without it a 503 on /monitor/events has no explanation on screen: the panel can only say
        "event stream offline" while the engine is healthy. The engine now publishes the count in
        /monitor/info and evicts the oldest reader instead of refusing a fifth (see subscribe).
        """
        events = (self.info or {}).get("events") or {}
        return events.get(field)

    def _recent_events(self) -> list:
        return list(self.events)[-self.EVENT_TAIL:]

    def _recent_ttft_ms(self) -> list:
        """First-token observations from the last 15 s, in milliseconds.

        The histogram only carries buckets; the SSE events carry the exact per-request
        value, which is what the page plots and what the acceptance compares against the
        engine's own `ttft=` log line.
        """
        cutoff = (time.time() - 15.0) * 1000.0
        values = []
        for event in list(self.events):
            if event.get("kind") != "first_token":
                continue
            details = event.get("details") or {}
            seconds = details.get("ttft_seconds")
            if seconds is None or event.get("timestamp_unix_ms", 0) < cutoff:
                continue
            values.append(round(float(seconds) * 1000.0, 1))
        return values

    def _failed(self, reason: str, at: float) -> None:
        self.failures += 1
        self.reason = reason
        self.last_gap_reason = reason
        if self.failures < self.FAILURES_BEFORE_BREAK:
            # One miss: keep the last good payload (ok stays true, counters stay put) so the page
            # holds the previous point. The health block is refreshed on the held copy, so
            # last_success_seconds_ago keeps growing and the source bar says "采样滞后" after 3 s -
            # the hold is visible, not hidden.
            with self.lock:
                if self.data and self.data.get("ok"):
                    held = dict(self.data)
                    health = dict(held.get("health") or {})
                    health["failures"] = self.failures
                    health["last_success_seconds_ago"] = (
                        round(time.monotonic() - self.last_success, 1) if self.last_success else None)
                    health["stale"] = True
                    held["health"] = health
                    self.data = held
            return
        self.ok = False
        self.history.clear()
        self.counter_hist.clear()
        self.prev = None
        if not self.down:
            self.down = True
            self.gaps += 1
        if self.last_success:
            self.gap_seconds = at - self.last_success
        with self.lock:
            self.data = {
                "ok": False,
                "at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                "base": self.base,
                "error": reason,
                "info": self.info,
                "snapshot": None,
                "counters": None,
                "rate": empty_rate_payload(),
                "service": None,
                "events": self._recent_events(),
                "recent_ttft_ms": [],
                "health": {"samples": self.samples, "failures": self.failures,
                           "gaps": self.gaps, "gap_seconds": round(self.gap_seconds, 1),
                           "gap_reason": self.last_gap_reason or None,
                           "last_success_seconds_ago":
                               round(time.monotonic() - self.last_success, 1)
                               if self.last_success else None,
                           "event_ok": self.event_ok, "event_reason": self.event_reason,
                           "event_gaps": self.event_gaps,
                           "event_subscribers": self._event_slot("subscribers"),
                           "event_capacity": self._event_slot("capacity")},
            }

    # -- event subscription ----------------------------------------------
    def _events_loop(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            try:
                request = self.request("/monitor/events", timeout=30)
                request.add_header("Accept", "text/event-stream")
                with urllib.request.urlopen(request, timeout=30) as response:
                    backoff = 1.0
                    self.event_ok, self.event_reason, self.event_down = True, "", False
                    kind = None
                    for raw_line in response:
                        if self._stop.is_set():
                            return
                        line = raw_line.decode("utf-8", "replace").rstrip("\r\n")
                        if line.startswith("event:"):
                            kind = line[6:].strip()
                        elif line.startswith("data:"):
                            try:
                                payload = json.loads(line[5:].strip())
                            except ValueError:
                                continue
                            if not isinstance(payload, dict):
                                continue
                            payload.setdefault("kind", kind or "event")
                            with self.lock:
                                self.events.append(payload)
                        # blank line / ":" keep-alive need no handling
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                self.event_ok = False
                self.event_reason = f"/monitor/events: {exc}"
                if not self.event_down:
                    self.event_down = True
                    self.event_gaps += 1
                time.sleep(backoff)
                backoff = min(5.0, backoff * 1.5)

    # -- payload ---------------------------------------------------------
    def snapshot(self) -> dict:
        with self.lock:
            if self.data:
                return dict(self.data)
        return {"ok": False, "base": self.base, "error": self.reason,
                "rate": empty_rate_payload(),
                "events": [], "recent_ttft_ms": [], "service": None, "info": None,
                "snapshot": None}


def artifact_components(path: Path) -> set[str] | None:
    """The components a v3 .ninfer entry names in its directory JSON, or None if unreadable."""
    try:
        with open(path, "rb") as handle:
            magic = handle.read(8)
            if not magic.startswith(b"NINFER"):
                return None
            length = int.from_bytes(handle.read(8), "little")
            handle.read(16)
            raw = handle.read(length)
        directory = json.loads(raw.decode("utf-8", "replace"))
        return set(directory.get("components", {}))
    except (OSError, ValueError, MemoryError):
        return None


def artifact_has_proposal(path: Path) -> bool:
    """True when the text component carries the optimized proposal head (--lm-head-draft)."""
    try:
        with open(path, "rb") as handle:
            magic = handle.read(8)
            if not magic.startswith(b"NINFER"):
                return False
            length = int.from_bytes(handle.read(8), "little")
            handle.read(16)
            raw = handle.read(length)
        directory = json.loads(raw.decode("utf-8", "replace"))
        return "proposal" in directory.get("components", {}).get("text", {})
    except (OSError, ValueError, MemoryError):
        return False


# The tuned q4native 262k / C4 console scene (measured 2026-12-20, docs section 184).
#
# The console's recorded 2026-12-14 launch (q4native, max_context 262144, max_concurrency 4) prefills
# a 6015-token prompt in 5.5-6.5 s (0.9-1.1k tok/s) with the untuned auto defaults. The same prompt
# with the campaign's learned expert profile + tuned host/leg/prefill env set is 1.50 s cold
# (4.0k tok/s) and 0.14 s with cached 6008 on a repeat after the tail-capture fix. The C4 recipe
# now uses the measured 262k primary geometry (4 StateImages, 49152 stream slots, 16000 MiB expert
# cache, chunk4096; free 734.4 MiB, prefill 7170, docs 184) plus the c1-decode INCR/batch envs.
# Only the exact artifact/context/concurrency triple is touched, only env names the caller did not
# set and only when the learned profile exists. This is now **legacy opt-in only**: the default
# console path is the unified controller recipe (NINFER_CONTROLLER_RECIPE gate default, engine
# owned), which keeps the dynamic bootstrap -> learning -> profiled/fallback hot-set state
# machine. Opt in only with the legacy page checkbox or NINFER_CONSOLE_TUNED=1; selecting the old
# preset also sets NINFER_CONTROLLER_RECIPE=0 so the two recipe paths never run together.
_Q4NATIVE_C4_TUNED_ENV = (
    ("NINFER_CPU_SPLIT_FAST", "1"),
    ("NINFER_HL_PIN_INCREMENTAL", "1"),
    ("NINFER_MOE_TOKEN_FAST", "1"),
    ("NINFER_Q5_C8", "1"),
    ("NINFER_DEC_Q8_SHARED", "1"),
    ("NINFER_STATIC_PLACEMENT", "1"),
    ("NINFER_SEAT_PRESERVE", "1"),
    ("NINFER_EXPERT_HOST_ARENA_MB", "19000"),
    ("NINFER_HOST_FULL_PIN", "1"),
    # task-95: the validated token-owned arena lease direct-DMA upload path (C4 30.7 -> 27.6 s,
    # exact 12/12 + gates). It is only used for pinned, DMA-ready slots; pageable/capture turns
    # keep the snapshot. Operator env NINFER_UPLOAD_ARENA_LEASE=0 wins over this preset opt-out.
    ("NINFER_UPLOAD_ARENA_LEASE", "1"),
    # task-98: in this tuned q4native near scene the three MTP draft expert banks can be
    # device-resident as raw GGML Q8_0, preserving exact C1/C4 outputs while removing their
    # shared-pool churn. Untuned defaults and explicit NINFER_MTP_RESIDENT_EXPERTS=0 stay off.
    ("NINFER_MTP_RESIDENT_EXPERTS", "2"),
    ("NINFER_HOST_LEG_GRAPH", "1"),
    ("NINFER_HOST_LEG_GRAPH_BATCH", "4"),
    ("NINFER_PREFILL_HOST_FULL", "1"),
    ("NINFER_PREFILL_FAST_SET", "1"),
    ("NINFER_PREFILL_HOST_ALIAS", "1"),
    ("NINFER_QSA_INDEX_LEAF_HOST", "0"),
    ("NINFER_QSA_REFINE_SPLIT", "16"),
    ("NINFER_STATE_IMAGE_DEVICE_SLOTS", "4"),
    ("NINFER_CONTROLLER_ACTIVE_CONCURRENCY", "4"),
    ("NINFER_QSA_STREAM_SLOTS", "49152"),
    ("NINFER_KV_AUTO_LANE_TOKENS", "262144"),
    # The host-tier window is controller-owned (qsa_host_tier_policy(mode)); do not set
    # NINFER_QSA_HOST_TIER_WINDOW here - the old 524288 literal bypassed its bounded cap.
    ("NINFER_QSA_TIER_DIRECT_GUARD", "1"),
    ("NINFER_QSA_SAFE_HOST_FALLBACK", "1"),
    ("NINFER_EXPERT_CACHE_MB", "16000"),
    ("NINFER_QSA_TIER_GROUP0", "2048"),
    # Graph recipes need the tier window direct off (measured startup failure otherwise); the
    # console launch keeps CUDA graphs on for this scene.
    ("NINFER_QSA_NO_TIER_WINDOW_DIRECT", "0"),
    ("NINFER_PREFILL_FAST_SET_STATIC", "1"),
    ("NINFER_ENSURE_SKIP_RESID", "1"),
    ("NINFER_PLE_PREFETCH", "0"),
    ("NINFER_QSA_RESOLVE_PARALLEL", "1"),
    ("NINFER_QSA_INDEX_WINDOW", "256"),
    ("NINFER_QSA_REFINE_FAST", "1"),
    ("NINFER_QUEUE_PREFILL_RATE", "4000"),
    ("NINFER_MIN_FREE_AFTER_MIB", "600"),
    ("NINFER_PREFILL_LANE_QUANTUM", "8"),
    ("NINFER_ALLOW_BIG_PREFILL_CHUNK", "1"),
    # Measured on this scene: with prefill merge on, the near-tail capture group was folded away
    # (SharedPrefix 6008 never published) and an identical prompt re-ran the cold prefill. Keeping
    # it turns the repeat TTFT 5.7 s -> 0.14 s (cached 6008). The cost is that the chunk crossing
    # the capture runs single-lane instead of merged.
    ("NINFER_PREFILL_KEEP_TAIL_CAPTURE", "1"),
)

# task-102: the MTP-only subset of the tuned q4native near recipe. These nine keys are the exact
# set measured in task-100 P0; never add them to the global tuned tuple because the
# untuned/default q4native backend is DFlash2 and the doorbell/pool service must stay scoped to
# MTP. apply_console_startup_env still gives an explicit operator environment precedence.
_Q4NATIVE_MTP_GRAPH_ENV = (
    ("NINFER_SPEC_GRAPH", "1"),
    ("NINFER_CPU_DOORBELL", "1"),
    ("NINFER_CPU_DOORBELL_GRAPH", "1"),
    ("NINFER_POOL_ADMIT", "1"),
    ("NINFER_POOL_SEAT", "1"),
    ("NINFER_POOL_UPLOAD", "1"),
    ("NINFER_AHEAD_BARRIER", "1"),
    ("NINFER_SKIP_DRAFT_AHEAD", "1"),
    ("NINFER_PUBLISH_FILL_WINDOW", "1"),
)

# task-112: the pack-block CUDA graph is exact and is now the engine default for every DFlash2
# run; the tuned console records it explicitly for the measured DFlash2 recipe. Scope it to
# DFlash2 only (the other backends never read the pack drafter env), and an explicit operator
# NINFER_DFLASH2_PACK_GRAPH=0 still wins in apply_console_startup_env.
_Q4NATIVE_DFLASH2_PACK_ENV = (
    ("NINFER_DFLASH2_PACK_GRAPH", "1"),
)

# Task51 live validation disproved the shared-KV saving hypothesis: removing the full-lane
# setting gave 6,437 pages but kv_pages_mb≈1448 vs the full-lane 18,725 pages / kv_pages≈1264
# (the capacity planner reallocates the freed budget; net device memory was worse). Keep the
# full-lane KV setting and the original conservative auto-safe geometry threshold until a
# measured intermediate geometry is available.
# Round 10 (2027-01-01) GPU A/B on the 262K/C8/rk4v4 q4native DFlash2 scene (greedy, clean env):
# at a 64k-token prompt k7 measured accept 20.9% / decode 65.1 tok/s and k8 18.5% / 56.1, while
# k12 measured 12.7% / 55.6; at 7k: k7 26.5% / 81.3 vs k12 17.9% / 73.6; short 42/128: k7 45.7% /
# 122.5 vs k12 29.7% / 117.4. k7 uses only the trained rows 0..7 of the 16-row DFlash2 block, which
# is why it also raises acceptance (k12 rows 8..15 are an untrained extension). Task50's k12 result
# was measured at 262k context, so re-check >=256k prompts before switching long scenes back.
_Q4NATIVE_DFLASH2_LONG_DRAFT_DEFAULT = 7


def console_expert_profile_path() -> Path | None:
    """Measured q4native fixed expert profile in the source checkout or a packaged release."""
    here = Path(__file__).resolve()
    # Source checkout: <repo>/.temp/qsa_stream/q4_expert_profile.bin.
    # Packaged release: <release>/profiles/q4_expert_profile.bin (the release manifest copies it
    # there; the old source-tree-only lookup silently disabled the whole tuned preset).
    return next((p for p in (
        here.parents[2] / ".temp" / "qsa_stream" / "q4_expert_profile.bin",
        here.parents[1] / "profiles" / "q4_expert_profile.bin",
    ) if p.is_file()), None)


def console_recipe_gate(console_env: dict) -> str:
    """Effective NINFER_CONTROLLER_RECIPE gate for a launch with this console_env.

    Mirrors apply_console_recipe_compat: a page/env explicit gate wins; an operator
    NINFER_CONSOLE_TUNED=1 legacy launch is forced off; otherwise the engine default applies.
    """
    if "NINFER_CONTROLLER_RECIPE" in console_env:
        value = console_env.get("NINFER_CONTROLLER_RECIPE")
    else:
        value = os.environ.get("NINFER_CONTROLLER_RECIPE")
    text = str(value).strip() if value is not None else ""
    if text == "0":
        return "off"
    if text:
        return "on"
    legacy = console_env.get("NINFER_CONSOLE_TUNED")
    if legacy is None:
        legacy = os.environ.get("NINFER_CONSOLE_TUNED")
    if str(legacy).strip() == "1":
        return "off"
    return "default"


def unified_q4native_console_scene(model: str, max_context: int, max_concurrency: int,
                                   console_env: dict) -> bool:
    """True when the unified q4native 262k recipe owns this generation launch.

    Mirrors the engine's scene eligibility the console can see: q4native artifact, exactly
    262144 context, C in 1/2/4/8, family defaults not disabled, gate not off. The unified
    recipe is the default (gate unset) for this scene; precision/e2/q4x are not included.
    """
    name = Path(model).name.lower()
    q4native_artifact = "qwen4_35b_a3b" in name and "q4native" in name
    family_defaults = os.environ.get("NINFER_FAMILY_DEFAULTS")
    return (
        q4native_artifact
        and max_context == 262144
        and max_concurrency in (1, 2, 4, 8)
        and not (family_defaults is not None and family_defaults.strip() == "0")
        and console_recipe_gate(console_env) != "off"
    )


def unified_recipe_draft_default(model: str, max_context: int, max_concurrency: int,
                                 console_env: dict) -> bool:
    """Compatibility name for the DFlash2 draft-token default caller."""
    return unified_q4native_console_scene(model, max_context, max_concurrency, console_env)


def default_console_expert_profile(model: str, max_context: int, max_concurrency: int,
                                   console_env: dict, tuned: dict | None = None) -> dict:
    """Default the unified q4native 262k console scene to the measured fixed expert profile.

    The unified default dynamic hot-set learns on the host CPU and the EC can drift near the
    WDDM band; the existing q4_expert_profile.bin keeps the profile fixed and host cost low.
    Only the unified default q4native 262k scene is affected. Any explicit
    NINFER_EXPERT_PROFILE / NINFER_EXPERT_PROFILE_POLICY / NINFER_EXPERT_PROFILE_ADAPTIVE
    (page console_env or operator env) opts out; e.g. policy=auto or adaptive=1 still learns.
    The legacy tuned preset carries its own profile and is left untouched.
    """
    if tuned:
        return {}
    if not unified_q4native_console_scene(model, max_context, max_concurrency, console_env):
        return {}
    for name in ("NINFER_EXPERT_PROFILE", "NINFER_EXPERT_PROFILE_POLICY",
                 "NINFER_EXPERT_PROFILE_ADAPTIVE"):
        if console_env.get(name):
            return {}
        if (os.environ.get(name) or "").strip():
            return {}
    profile = console_expert_profile_path()
    if profile is None:
        return {}
    return {"NINFER_EXPERT_PROFILE": str(profile)}


def default_console_prefill_stage_env(model: str, max_context: int, max_concurrency: int,
                                      console_env: dict, tuned: dict | None = None) -> dict:
    """Default the unified q4native 262k scene to bounded prefill host staging.

    The routed host-alias experts are copied into a bounded persistent device scratch arena
    (~248 MiB for this family) so wide prefill chunks do not read ~162-196 MiB/layer through the
    mapped host alias. The engine enforces a process-wide arena budget (default 384 MiB) and a
    free-VRAM reserve (default 512 MiB) before allocating; NINFER_PREFILL_HOST_STAGE=0/off opts
    out, and an explicit value from page console_env or the operator environment always wins.
    The legacy tuned preset has its own prefill recipe and is left untouched.
    """
    if tuned:
        return {}
    if not unified_q4native_console_scene(model, max_context, max_concurrency, console_env):
        return {}
    if console_env.get("NINFER_PREFILL_HOST_STAGE"):
        return {}
    if (os.environ.get("NINFER_PREFILL_HOST_STAGE") or "").strip():
        return {}
    return {"NINFER_PREFILL_HOST_STAGE": "1"}


def cap_console_draft_tokens(extra: list[str], tuned: dict,
                             unified: bool = False) -> tuple[list[str], list[str]]:
    """Fill the q4native long-context DFlash2 draft default; never cap an explicit value.

    Round 10 (2027-01-01) measured k7 best on the q4native scene at 64k prompts: accept 20.9% and
    decode 65.1 tok/s (k8 18.5% / 56.1; k12 12.7% / 55.6, the k12 rows 8..15 of the 16-row draft
    block are an untrained extension). Task50 had measured k12 fastest at 262k context (C4 mean
    67.2 tok/s, acceptance 16.4/16.8); k7 is the default now and >=256k prompts should re-check
    that trade-off. k7 is only the default when the draft flag is absent: an explicit operator
    value (the launcher already validates 1..15) is passed through untouched. Applies to the
    legacy tuned preset (``tuned`` non-empty) and to the default unified q4native 262k scene
    (``unified``).
    """
    if not tuned and not unified:
        return extra, []
    spec = None
    for i, token in enumerate(extra):
        if token == "--spec" and i + 1 < len(extra):
            spec = extra[i + 1]
            break
    if spec != "dflash2":
        return extra, []
    out = list(extra)
    notes: list[str] = []
    draft_index = next((i for i, token in enumerate(out) if token == "--draft-tokens"), None)
    if draft_index is None:
        out.extend(["--draft-tokens", str(_Q4NATIVE_DFLASH2_LONG_DRAFT_DEFAULT)])
        source = "unified controller recipe" if unified and not tuned else "console tuned"
        notes.append(
            f"{source} draft default: DFlash2 q4native long-context draft length -> "
            f"k{_Q4NATIVE_DFLASH2_LONG_DRAFT_DEFAULT} (round 10: k7 trained 8-row block; k12 was "
            f"task50's 262k pick)")
        return out, notes
    return out, notes


def gpu_free_mib() -> float | None:
    """NVML free device memory, for the launch-time recipe safety check (None if unavailable)."""
    try:
        nvml = ctypes.CDLL("nvml.dll")
        init = getattr(nvml, "nvmlInit_v2", None)
        if init is None or init() != 0:
            return None
        get_handle = nvml.nvmlDeviceGetHandleByIndex
        get_handle.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
        get_handle.restype = ctypes.c_uint
        get_memory = nvml.nvmlDeviceGetMemoryInfo
        get_memory.argtypes = [ctypes.c_void_p, ctypes.POINTER(NvmlMemory)]
        get_memory.restype = ctypes.c_uint
        handle = ctypes.c_void_p()
        if get_handle(0, ctypes.byref(handle)) != 0:
            return None
        memory = NvmlMemory()
        if get_memory(handle, ctypes.byref(memory)) != 0:
            return None
        return memory.free / (1024.0 * 1024.0)
    except Exception:  # noqa: BLE001 - telemetry absence must not break a launch
        return None


def q4native_console_tuned_env(model: str, max_context: int, max_concurrency: int,
                                enable: bool | None = None,
                                extra_args: list[str] | None = None) -> dict:
    """Legacy opt-in env defaults for the measured q4native 262k C4 scene (empty otherwise).

    ``enable=None`` reads the operator env (only ``NINFER_CONSOLE_TUNED=1`` opts in). The page
    passes True only when its legacy "enable old preset" box is checked. The default console
    path is the unified controller recipe; this preset is the explicit rollback.
    """
    if enable is None:
        enable = os.environ.get("NINFER_CONSOLE_TUNED") == "1"
    if not enable:
        return {}
    # q4native artifacts keep the family prefix and the `_q4native.ninfer` suffix; the
    # abliterated re-encode (qwen4_35b_a3b_abliterated_q4native.ninfer) is the same
    # Qwen4-35B geometry/recipe and must get the same opt-in 262k/C4 tuned preset.
    if not Path(model).name.lower().endswith("_q4native.ninfer"):
        return {}
    # The tuned memory geometry is per-scene safe, not tied to one concurrency number.
    # C=2 uses the same conservative EC/QSA/state tiers as C=4 (it has fewer lanes and
    # therefore more headroom); C>4 is not a measured scene and is left to the controller.
    if max_context < 131072 or max_concurrency < 2 or max_concurrency > 4:
        return {}
    profile = console_expert_profile_path()
    if profile is None:
        return {}
    env = {"NINFER_EXPERT_PROFILE": str(profile)}
    env.update(dict(_Q4NATIVE_C4_TUNED_ENV))
    env["NINFER_TUNED_CONSOLE_PRESET"] = f"q4native-262k-c{max_concurrency}"
    # Auto-safe memory tiers measured on this scene (task51, guard6000, request-level):
    #  * full EC16000/slots49152/state4 + vision+DFlash2 at free≈22.2-22.8 GiB left
    #    free_after≈110-182 MiB -> WDDM governor entered stable/throttled; not safe;
    #  * EC15500 gave free_after819 but the governor still measured <700 during a request;
    #  * EC14900/slots49152/state1 kept governor inactive/free≈1167 and performance mode after
    #    a 3583-token request (TTFT1.26/wall1.53s); EC15000/15200 still triggered stable.
    # Vision+DFlash2 need a large reserve; only use full geometry when the start has ample
    # headroom (24 GiB card normally cannot reach it), otherwise the measured EC14900 near tier;
    # very low free keeps the conservative EC14000 low tier. Operator env still wins.
    args = list(extra_args or [])
    spec = None
    for i, token in enumerate(args):
        if token == "--spec" and i + 1 < len(args):
            spec = args[i + 1]
            break
    if spec == "mtp":
        env.update(dict(_Q4NATIVE_MTP_GRAPH_ENV))
    elif spec == "dflash2":
        env.update(dict(_Q4NATIVE_DFLASH2_PACK_ENV))
    heavy_extra = ("--vision" in args) or (spec == "dflash2")
    full_below = 24300.0 if heavy_extra else 22750.0
    free_mib = gpu_free_mib()
    if free_mib is not None and free_mib < full_below:
        if free_mib >= 22000.0:
            # C4 now dynamically holds up to four StateImage slots and runs async
            # LMCache prefetch. The old 14900 tier left <700 MiB transiently during
            # the 4x2k warm burst (WDDM invalidated the cache); 14500 keeps the whole
            # burst above low without WDDM. C2 has more headroom and keeps 14900.
            env["NINFER_EXPERT_CACHE_MB"] = "14500" if max_concurrency >= 4 else "14900"
            env["NINFER_QSA_STREAM_SLOTS"] = "49152"
            env["NINFER_STATE_IMAGE_DEVICE_SLOTS"] = "1"
            env["NINFER_CONSOLE_AUTO_SAFE"] = "1"
        else:
            env["NINFER_EXPERT_CACHE_MB"] = "14000"
            env["NINFER_QSA_STREAM_SLOTS"] = "32768"
            env["NINFER_STATE_IMAGE_DEVICE_SLOTS"] = "1"
            env["NINFER_CONSOLE_AUTO_SAFE"] = "1"
    return env


def apply_console_startup_env(env: dict, tuned: dict, console_env: dict) -> list[str]:
    """Apply the legacy tuned preset then the page's validated startup env overrides.

    Values already present in the console's own environment win over the *preset*; the page's
    explicit ``console_env`` choice is the operator's latest input and wins over both. Returns the
    preset names actually applied.
    """
    applied = [key for key in tuned if key not in env and key not in console_env]
    for key in applied:
        env[key] = tuned[key]
    for key, value in console_env.items():
        env[key] = value
    return applied


def apply_console_recipe_compat(env: dict, console_env: dict) -> bool:
    """Keep the legacy NINFER_CONSOLE_TUNED=1 preset on its own path.

    The unified controller recipe is the engine default; selecting the legacy preset must not
    also enable it. The page sends ``NINFER_CONTROLLER_RECIPE=0`` with the legacy checkbox; this
    helper covers direct API callers and an operator ``NINFER_CONSOLE_TUNED=1`` in the console
    process environment, while still letting an explicit 0/1 gate (from either env or page)
    win. Returns True when it filled the gate.
    """
    if env.get("NINFER_CONSOLE_TUNED") == "1" and "NINFER_CONTROLLER_RECIPE" not in env:
        env["NINFER_CONTROLLER_RECIPE"] = "0"
        return True
    return False


def console_long_context_model(model: Path, max_context: int) -> tuple[Path, list[str]]:
    """The operator's artifact is authoritative; long contexts never rewrite precision→q4native.

    Precision is a first-class long-context line again (controller auto-seed prior, docs
    257/258). Returns the model path unchanged plus informational notes for q4native only.
    """
    notes: list[str] = []
    if max_context >= 20480 and model.name.lower().endswith("_q4native.ninfer"):
        notes.append(
            f"controller auto-line: q4native kept for max_context {max_context} "
            "(streamed QSA default from 128k; validated 262k/1m path)")
    return model, notes


class Launcher:
    """Starts one ninfer-serve for the console, and only one.

    The page asks; this process decides. A model has to be an existing `.ninfer` file under one of
    the configured roots, every option is parsed and range-checked here instead of being forwarded
    as text, and the child is spawned without a shell, so no value the page sends can turn into a
    command. One child at a time: a second engine on the same GPU would distort every number the
    page exists to report.
    """

    KV_DTYPES = ("bf16", "int8", "fp8", "nvfp4", "k8v4", "rk8v4", "rk4v4", "rk4v4-e8",
                 "rk2v4-e8", "rk4v2-e8")
    LOG_TAIL = 60

    # The page offers these as checkboxes; this table is what decides. An option the table does not
    # know is refused rather than forwarded, so "extra arguments" stays a set of choices and never
    # becomes a second, unchecked command line.
    OPTION_SPECS: dict = {
        "--spec": ("enum", ("none", "mtp", "dflash", "dflash2")),
        "--draft-tokens": ("int", 1, 15),
        "--proposal-head": ("enum", ("full", "optimized")),
        # Legacy boolean spelling of --proposal-head optimized; kept so a stored preset still works.
        "--lm-head-draft": ("flag",),
        "--no-cuda-graph": ("flag",),
        "--max-pending-requests": ("int", 1, 64),
        "--pending-timeout-ms": ("int", 0, 600000),
        "--controller-mode": ("enum", ("auto", "stable", "performance")),
        "--device": ("int", 0, 15),
        "--kv-capacity": ("text", re.compile(r"^(auto|[0-9]{1,7})$")),
        "--no-prefix-reuse": ("flag",),
        "--device-state-slots": ("int", 0, 64),
        "--host-context-mib": ("int", 0, 1 << 20),
        "--kv-evict": ("enum", ("off", "on", "auto")),
        "--wddm-evictable-budget": ("flag",),
        "--kv-residency-slack-mib": ("text", re.compile(r"^(auto|[0-9]{1,5})$")),
        "--kv-idle-reclaim-ms": ("int", 0, 86400000),
        "--no-thinking": ("flag",),
        "--preserve-thinking": ("flag",),
        "--default-thinking-budget": ("int", 0, 262144),
        "--default-max-tokens": ("int", 1, 1 << 20),
        "--temperature": ("float_or_model", 0.0, 2.0),
        "--top-p": ("float_or_model", 0.0, 1.0),
        "--greedy": ("flag",),
        "--log-level": ("enum", ("trace", "debug", "info", "warning", "error", "critical", "off")),
        "--log-stats-interval-ms": ("int", 0, 3600000),
        "--vision": ("flag",),
    }

    # Startup-only hot-set / governor knobs the page may set. Like OPTION_SPECS this is a
    # whitelist: values are checked here, not forwarded as an unchecked environment blob. The
    # engine has no runtime endpoint for these (they are read when the model loads), so the page
    # labels them as "restart to apply".
    STARTUP_ENV_SPECS: dict = {
        "NINFER_EXPERT_PROFILE_ADAPTIVE": ("enum", ("0", "1")),
        "NINFER_EXPERT_PROFILE_POLICY": ("enum", ("auto", "off")),
        "NINFER_EXPERT_PROFILE_BUCKET": ("enum", ("4k", "32k", "262k")),
        "NINFER_EXPERT_PROFILE": ("profile",),
        "NINFER_WDDM_GOVERNOR": ("enum", ("0", "1")),
        # Prefill host-alias staging (bounded persistent scratch; default on for the unified
        # q4native 262k scene, explicit 0/off opts out). Heat policy is the adaptive-path ranking
        # rule; prompt-warm stays explicit opt-in (default off).
        "NINFER_PREFILL_HOST_STAGE": ("enum", ("0", "1", "auto", "off")),
        "NINFER_HEAT_POLICY": ("enum", ("0", "1", "auto")),
        "NINFER_PROMPT_WARM": ("enum", ("0", "1")),
        "NINFER_CONSOLE_TUNED": ("enum", ("0", "1")),
        "NINFER_CONTROLLER_RECIPE": ("enum", ("0", "1")),
        # Round 18: operator-selectable startup state-image count / state-profile QSA dwell
        # timings (used by the live state=1 launch to reach the 32768/131072 geometry before
        # the first long request). Bounded; unknown values still rejected.
        "NINFER_STATE_IMAGE_DEVICE_SLOTS": ("int", 1, 8),
        "NINFER_STATE_PROFILE_QSA_SMALL_DWELL_MS": ("int", 0, 600000),
        "NINFER_STATE_PROFILE_QSA_STATE_QUIET_MS": ("int", 0, 600000),
        "NINFER_STATE_PROFILE_QSA_DWELL_MS": ("int", 0, 600000),
        "NINFER_STATE_PROFILE_QSA_RESTORE_DWELL_MS": ("int", 0, 600000),
    }

    @classmethod
    def parse_console_env(cls, payload: dict) -> dict[str, str]:
        """Validate the page's optional startup env map against STARTUP_ENV_SPECS."""
        raw = payload.get("console_env")
        if raw in (None, "", {}):
            return {}
        if not isinstance(raw, dict):
            raise ValueError("console_env must be a JSON object")
        if len(raw) > len(cls.STARTUP_ENV_SPECS) + 2:
            raise ValueError("console_env has too many entries")
        out: dict[str, str] = {}
        for name, value in raw.items():
            name = str(name).strip()
            spec = cls.STARTUP_ENV_SPECS.get(name)
            if spec is None:
                raise ValueError(f"unknown startup env knob {name!r}")
            text = str(value).strip()
            if spec[0] == "enum":
                if text not in spec[1]:
                    raise ValueError(f"{name} must be one of {list(spec[1])}, got {text!r}")
            elif spec[0] == "int":
                try:
                    number = int(text)
                except ValueError:
                    raise ValueError(f"{name} must be an integer, got {text!r}") from None
                if number < spec[1] or number > spec[2]:
                    raise ValueError(f"{name} must be in [{spec[1]}, {spec[2]}], got {text!r}")
            elif spec[0] == "profile":
                if not text or len(text) > 4096 or "\n" in text or "\r" in text:
                    raise ValueError("NINFER_EXPERT_PROFILE must be one non-empty path line")
                if not Path(text).is_file():
                    raise ValueError("NINFER_EXPERT_PROFILE must name an existing profile file")
            out[name] = text
        return out

    def __init__(self, exe: Path, roots: list[Path], log_path: Path, attach,
                 lmcache_probe=None, engine_host: str = "127.0.0.1",
                 lmcache_endpoint: str = "tcp://127.0.0.1:6555",
                 engine_base: str = "") -> None:
        self.exe = exe
        # Where the engine this page reports on answers. It is known before anything is launched
        # (the console is told with --engine), and it is what lets an engine started outside this
        # page be reported as running instead of "未启动".
        self.engine_base = (engine_base or "").rstrip("/")
        self.engine_host = engine_host           # 127.0.0.1 default; 0.0.0.0 exposes the API on the LAN
        # The client reaches the WSL-side server through whichever address the operator names. On
        # this box the mirror-mode address is the fast one: 127.0.0.1 goes through the user-mode
        # relay, which is fine for a lookup and measurably slower for a 2.5 GB prefix.
        self.lmcache_endpoint = lmcache_endpoint
        self.roots = [root for root in roots if root.is_dir()]
        self.log_path = log_path
        self.attach = attach                     # give the collector the URL we just started
        self.lmcache_probe = lmcache_probe       # is the WSL-side LMCache answering right now?
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.args: list[str] = []
        self.port: int | None = None
        self.model = ""
        self.started_at = 0.0
        self.exit_code: int | None = None
        self.console_env: dict[str, str] = {}

    # -- roots -----------------------------------------------------------
    def add_root(self, raw: str) -> Path | None:
        """Remember a directory the operator picked in the host's own dialog.

        The page cannot name an absolute host path on its own: a browser directory chooser hands
        back a sandboxed name, never the real path, so the console asks the server to open the
        host picker and this is where the answer is accepted. A path that is not a directory is
        refused here rather than silently ignored.
        """
        if not raw:
            return None
        try:
            resolved = Path(raw).resolve()
        except OSError:
            return None
        if not resolved.is_dir():
            return None
        if resolved not in [root.resolve() for root in self.roots]:
            self.roots.append(resolved)
        return resolved

    # -- path handling ---------------------------------------------------
    def resolve(self, raw: str) -> Path | None:
        """A path the page named, resolved and required to stay inside a root."""
        if not raw:
            return None
        candidate = Path(raw)
        try:
            if not candidate.is_absolute():
                for root in self.roots:
                    inner = (root / raw.lstrip("\\/")).resolve()
                    if inner.exists():
                        candidate = inner
                        break
                else:
                    return None
            resolved = candidate.resolve()
        except OSError:
            return None
        for root in self.roots:
            try:
                resolved.relative_to(root.resolve())
                return resolved
            except ValueError:
                continue
        return None

    def browse(self, raw: str = "") -> dict:
        """List one level: the roots, then directories and .ninfer files beneath them."""
        raw = (raw or "").replace("\\", "/").strip("/")
        if not self.roots:
            return {"ok": False, "error": "no models root configured (--models-root)", "path": "",
                    "dirs": [], "models": []}
        if not raw:
            return {"ok": True, "path": "",
                    "roots": [{"name": str(root), "path": str(root)} for root in self.roots],
                    "dirs": [], "models": []}
        target = self.resolve(raw)
        if target is None or not target.is_dir():
            return {"ok": False, "error": f"not a directory under a models root: {raw}",
                    "path": raw, "dirs": [], "models": []}
        dirs, models = [], []
        try:
            for entry in sorted(target.iterdir(), key=lambda p: p.name.lower()):
                if entry.name.startswith("."):
                    continue
                if entry.is_dir():
                    dirs.append({"name": entry.name, "path": str(entry)})
                elif entry.suffix.lower() == ".ninfer":
                    models.append({"name": entry.name, "path": str(entry),
                                   "size_gib": round(entry.stat().st_size / 1073741824, 1)})
        except OSError as exc:
            return {"ok": False, "error": str(exc), "path": raw, "dirs": [], "models": []}
        parent = "" if target.resolve() in [root.resolve() for root in self.roots] \
            else str(target.parent)
        return {"ok": True, "path": str(target), "parent": parent, "dirs": dirs,
                "models": models}

    # -- process ---------------------------------------------------------
    @classmethod
    def _check_value(cls, name: str, spec: tuple, value: str) -> None:
        kind = spec[0]
        if kind == "int":
            if not re.fullmatch(r"-?[0-9]{1,9}", value):
                raise ValueError(f"{name} needs an integer, got {value!r}")
            number = int(value)
            if not spec[1] <= number <= spec[2]:
                raise ValueError(f"{name} must be within [{spec[1]}, {spec[2]}]")
        elif kind == "float_or_model":
            if value == "model":
                return
            try:
                number = float(value)
            except ValueError:
                raise ValueError(f"{name} needs a number or 'model', got {value!r}") from None
            if not spec[1] <= number <= spec[2]:
                raise ValueError(f"{name} must be within [{spec[1]}, {spec[2]}]")
        elif kind == "enum":
            if value not in spec[1]:
                raise ValueError(f"{name} must be one of {list(spec[1])}, got {value!r}")
        elif kind == "text":
            if not spec[1].match(value):
                raise ValueError(f"{name} does not accept {value!r}")

    @classmethod
    def extra_args(cls, payload: dict) -> list[str]:
        tokens = payload.get("extra_args")
        if tokens in (None, ""):
            return []
        if not isinstance(tokens, list) or len(tokens) > 48:
            raise ValueError("extra_args must be a list of at most 48 tokens")
        out: list[str] = []
        index = 0
        while index < len(tokens):
            name = str(tokens[index]).strip()
            spec = cls.OPTION_SPECS.get(name)
            if spec is None:
                raise ValueError(f"unknown option {name!r}: pick one from the console's list")
            if spec[0] == "flag":
                out.append(name)
                index += 1
                continue
            if index + 1 >= len(tokens):
                raise ValueError(f"{name} needs a value")
            value = str(tokens[index + 1]).strip()
            cls._check_value(name, spec, value)
            out.extend([name, value])
            index += 2
        return out

    @staticmethod
    def _int(payload: dict, key: str, default: int, low: int, high: int) -> int:
        value = payload.get(key, default)
        if value in (None, ""):
            return default
        try:
            number = int(value)
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be an integer")
        if not low <= number <= high:
            raise ValueError(f"{key} must be within [{low}, {high}]")
        return number

    def start(self, payload: dict) -> dict:
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                return {"ok": False, "error": f"an engine started here is still running "
                                              f"(pid {self.proc.pid}); stop it first"}
            if not self.exe.is_file():
                return {"ok": False, "error": f"ninfer-serve.exe not found: {self.exe}"}
            model = self.resolve(str(payload.get("model", "")))
            if model is None or model.suffix.lower() != ".ninfer" or not model.is_file():
                return {"ok": False, "error": "choose an existing .ninfer file under a models root"}
            try:
                port = self._int(payload, "port", 11438, 1024, 65535)
                max_context = self._int(payload, "max_context", 2048, 256, 1 << 20)
                concurrency = self._int(payload, "max_concurrency", 1, 1, 64)
                prefill_chunk = self._int(payload, "prefill_chunk", 1024, 64, 65536)
                kv_dtype = str(payload.get("kv_dtype") or "bf16").strip()
                if kv_dtype not in self.KV_DTYPES:
                    return {"ok": False, "error": f"kv_dtype must be one of {list(self.KV_DTYPES)}"}
                extra = self.extra_args(payload)
                console_env = self.parse_console_env(payload)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}

            # The artifact chosen by the operator is kept. Precision is now a first-class
            # long-context line again: the controller-managed seed prior makes 262k C1 finish
            # (TTFT ~210 s, docs 257/258; final3 gates PASS). The old 2026-12-16 auto-line silently
            # rewrote precision -> q4native for max_context >= 20480; that would now hide the
            # precision hot_set auto-seed state in the console and launch a different artifact.
            model, auto_notes = console_long_context_model(model, max_context)
            if "_e2" in model.name.lower():
                # Native e2 streams the host complement; the resident q4native chunk clamp does not
                # apply and 4096 was the measured best (p5k 3.36 s vs 4.48 s at 1024). Keep the
                # controller's choice explicit in the log.
                if prefill_chunk != 4096:
                    auto_notes.append(
                        f"controller auto-chunk: native e2 prefill_chunk {prefill_chunk} -> 4096 "
                        "(measured best; host-complement streaming)")
                    prefill_chunk = 4096
            streamed_long = (max_context >= 20480 and
                             not model.name.lower().endswith("_q4native.ninfer"))
            if streamed_long:
                spec_value = None
                for i, token in enumerate(extra):
                    if token == "--spec" and i + 1 < len(extra):
                        spec_value = extra[i + 1]
                        break
                if spec_value and spec_value != "none":
                    cleaned = []
                    i = 0
                    while i < len(extra):
                        token = extra[i]
                        if token in ("--spec", "--draft-tokens", "--proposal-head"):
                            i += 2
                            continue
                        if token == "--lm-head-draft":
                            i += 1
                            continue
                        cleaned.append(token)
                        i += 1
                    extra = cleaned
                    auto_notes.append(
                        "controller auto-spec: long-context streamed line (non-q4native: "
                        f"precision / native e2 / Qwen4Exp); dropped speculative flags --spec {spec_value} "
                        "(verify batches multiply host expert fills; no-spec gave the stable decode)")
            # Console never auto-adds --no-cuda-graph for any context/concurrency. An explicit
            # operator --no-cuda-graph flag is passed through unchanged; otherwise graph viability
            # (whole-layer/step graph, fallback if unsupported) belongs to the engine/controller.
            # The launch form remembers one option set across models, so switching from the
            # precision artifact to a text-only build used to hand it --spec dflash2 and fail in
            # the engine ("missing component dflash2"). Resolve the draft/vision flags against
            # what the artifact actually carries; drop what it cannot serve and say so in the log.
            notes: list[str] = list(auto_notes)
            components = artifact_components(model)
            if components is not None:
                spec_value = None
                for i, token in enumerate(extra):
                    if token == "--spec" and i + 1 < len(extra):
                        spec_value = extra[i + 1]
                        break
                if spec_value and spec_value != "none" and spec_value not in components:
                    cleaned = []
                    i = 0
                    while i < len(extra):
                        token = extra[i]
                        if token == "--spec":
                            i += 2
                            continue
                        if token == "--draft-tokens":
                            i += 2
                            continue
                        if token == "--lm-head-draft":
                            i += 1
                            continue
                        if token == "--proposal-head":
                            i += 2
                            continue
                        cleaned.append(token)
                        i += 1
                    extra = cleaned
                    notes.append(
                        f"model has no '{spec_value}' component (components: "
                        f"{', '.join(sorted(components))}); dropped --spec {spec_value} and its "
                        "draft flags; starting without speculative drafting")
                if "--vision" in extra and "vision" not in components:
                    extra = [token for token in extra if token != "--vision"]
                    notes.append("model has no 'vision' component; dropped --vision")
                proposal_value = None
                for i, token in enumerate(extra):
                    if token == "--proposal-head" and i + 1 < len(extra):
                        proposal_value = extra[i + 1]
                        break
                wants_proposal = proposal_value == "optimized" or "--lm-head-draft" in extra
                spec_active = bool(spec_value and spec_value != "none")
                if wants_proposal and not spec_active:
                    cleaned = []
                    i = 0
                    while i < len(extra):
                        token = extra[i]
                        if token == "--proposal-head":
                            i += 2
                            continue
                        if token == "--lm-head-draft":
                            i += 1
                            continue
                        cleaned.append(token)
                        i += 1
                    extra = cleaned
                    notes.append(
                        "proposal head needs a speculative backend; dropped --proposal-head "
                        "optimized/--lm-head-draft (no --spec mtp|dflash2)")
                elif wants_proposal and not artifact_has_proposal(model):
                    cleaned = []
                    i = 0
                    while i < len(extra):
                        token = extra[i]
                        if token == "--proposal-head":
                            i += 2
                            continue
                        if token == "--lm-head-draft":
                            i += 1
                            continue
                        cleaned.append(token)
                        i += 1
                    extra = cleaned
                    notes.append(
                        "model has no optimized proposal head (text.proposal); dropped "
                        "--proposal-head optimized/--lm-head-draft; the full output head is used")
            # A selected option wins over the value the page also fills in: passing the same flag
            # twice would leave the engine's parser to decide which copy counts.
            overridden = {token for token in extra if token.startswith("--")}
            # Legacy fallback only: the page no longer sends this unless the operator ticks the
            # legacy box; with it set, collectConsoleEnv forces NINFER_CONTROLLER_RECIPE=0.
            tuned_opt_in = console_env.get("NINFER_CONSOLE_TUNED")
            tuned = q4native_console_tuned_env(
                model.name, max_context, concurrency,
                enable=(tuned_opt_in == "1") if tuned_opt_in is not None else None,
                extra_args=extra)
            unified_dflash_default = unified_recipe_draft_default(
                model.name, max_context, concurrency, console_env)
            extra, draft_notes = cap_console_draft_tokens(
                extra, tuned, unified=unified_dflash_default)
            if draft_notes:
                notes.extend(draft_notes)
            # The tuned C4 recipe's measured cold-prefill win needs chunk 4096 (the console payload
            # default is 1024); an explicitly named --prefill-chunk or a non-default page value
            # still wins.
            if tuned and "--prefill-chunk" not in overridden and prefill_chunk == 1024:
                prefill_chunk = 4096
            base = [("--host", self.engine_host), ("--port", str(port)),
                    ("--max-context", str(max_context)),
                    ("--max-concurrency", str(concurrency)),
                    ("--max-pending-requests", "16"),
                    ("--prefill-chunk", str(prefill_chunk)),
                    ("--kv-dtype", kv_dtype)]
            flat: list[str] = []
            for flag, value in base:
                if flag in overridden:
                    continue
                flat.extend([flag, value])
            argv = [str(self.exe), str(model)] + flat + extra
            # A stale engine on this port is the most common startup failure; say so instead of
            # letting the child fail with "cannot bind" 20 lines into its config dump.
            probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            probe.settimeout(0.3)
            in_use = probe.connect_ex(("127.0.0.1", port)) == 0
            probe.close()
            if in_use:
                return {"ok": False, "error": f"port {port} is already in use (an engine from an earlier run is probably still listening); stop it or pick another port"}

            env = os.environ.copy()
            for key in ("NINFER_MODEL", "NINFER_QSA_SPARSE_GQA_QUANT_KV",
                        "NINFER_LMCACHE_RESTORE", "NINFER_LMCACHE_ENDPOINT",
                        "NINFER_LMCACHE_CHUNK_TOKENS"):
                env.pop(key, None)
            applied_tuned = apply_console_startup_env(env, tuned, console_env)
            if apply_console_recipe_compat(env, console_env):
                notes.append(
                    "console: legacy NINFER_CONSOLE_TUNED=1 -> NINFER_CONTROLLER_RECIPE=0 "
                    "(legacy path exclusive)")
            default_profile_env = default_console_expert_profile(
                model.name, max_context, concurrency, console_env, tuned=tuned)
            if default_profile_env:
                for key, value in default_profile_env.items():
                    env[key] = value
                notes.append(
                    "console: unified q4native 262k default fixed expert profile -> "
                    + default_profile_env["NINFER_EXPERT_PROFILE"])
            default_stage_env = default_console_prefill_stage_env(
                model.name, max_context, concurrency, console_env, tuned=tuned)
            if default_stage_env:
                for key, value in default_stage_env.items():
                    env[key] = value
                notes.append(
                    "console: unified q4native 262k prefill host staging default -> "
                    "NINFER_PREFILL_HOST_STAGE=1 (bounded arena; set 0/off to opt out)")
            if applied_tuned:
                notes.append(
                    "console: LEGACY q4native 262k/C4 tuned preset applied ("
                    + tuned.get("NINFER_TUNED_CONSOLE_PRESET", "tuned")
                    + f", {len(applied_tuned)} env var(s); legacy opt-in via NINFER_CONSOLE_TUNED=1)")
            if console_env:
                notes.append("console startup env: " + ", ".join(
                    f"{key}={value}" for key, value in sorted(console_env.items())))
            if payload.get("lmcache"):
                # Attach only when the server answers: an endpoint pointing at a dead port turns
                # every lookup into a timeout instead of saying what is missing.
                if not (self.lmcache_probe and self.lmcache_probe()):
                    return {"ok": False,
                            "error": "LMCache is not answering on 18080; start it first"}
                env["NINFER_LMCACHE_RESTORE"] = "1"
                env["NINFER_LMCACHE_ENDPOINT"] = self.lmcache_endpoint
                env["NINFER_LMCACHE_CHUNK_TOKENS"] = "128"

            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            handle = open(self.log_path, "wb", buffering=0)   # one run, one log
            handle.write(f"\n===== {datetime.datetime.now().astimezone().isoformat(timespec='seconds')}"
                         f" {' '.join(argv)}\n".encode("utf-8"))
            for note in notes:
                handle.write(f"# console: {note}\n".encode("utf-8"))
            flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            try:
                self.proc = subprocess.Popen(argv, cwd=str(self.exe.parent), env=env,
                                             stdout=handle, stderr=subprocess.STDOUT,
                                             stdin=subprocess.DEVNULL, creationflags=flags)
            except OSError as exc:
                return {"ok": False, "error": f"cannot start {self.exe}: {exc}"}
            finally:
                handle.close()
            self.args = argv
            self.port = port
            self.model = str(model)
            self.console_env = dict(console_env)
            self.started_at = time.time()
            self.exit_code = None
            self.attach(f"http://127.0.0.1:{port}")
            result = {"ok": True, "pid": self.proc.pid, "port": port, "model": str(model),
                      "command": subprocess.list2cmdline(argv),
                      "console_env": dict(console_env)}
            if notes:
                result["notes"] = notes
            return result

    def stop(self) -> dict:
        with self.lock:
            proc = self.proc
            if proc is None or proc.poll() is not None:
                # An engine this page did not start is still an engine: say who owns it instead of
                # claiming there is nothing there. Killing it from here would be the wrong authority.
                if self.engine_answers():
                    return {"ok": False,
                            "error": "该引擎不是由本控制台启动，请在启动它的终端或脚本中停止"}
                return {"ok": True, "note": "no engine started here is running"}
            # Ask before forcing: the child owns a CUDA context and its own log flush, so a console
            # break is a shutdown the engine can still answer. Terminate, then kill, only if it does
            # not take the request.
            how = "ctrl-break"
            try:
                os.kill(proc.pid, signal.CTRL_BREAK_EVENT)
                proc.wait(timeout=10)
            except (AttributeError, OSError, subprocess.TimeoutExpired):
                how = "terminate"
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    how = "kill"
                    proc.kill()
                    proc.wait(timeout=10)
            self.exit_code = proc.returncode
            return {"ok": True, "stopped": proc.pid, "exit_code": proc.returncode, "how": how}

    def log_tail(self) -> list[str]:
        try:
            with open(self.log_path, "rb") as handle:
                handle.seek(0, os.SEEK_END)
                size = handle.tell()
                handle.seek(max(0, size - 64 * 1024))
                text = handle.read().decode("utf-8", "replace")
        except OSError:
            return []
        return text.splitlines()[-self.LOG_TAIL:]

    def engine_answers(self, timeout: float = 1.0) -> bool:
        """True when an engine is serving on this launcher's port, whoever started it.

        Started from a script (or by a previous console) is still started. Reporting "未启动" while
        a 163k-serving engine listens on the port made the page blank the TTFT card and the request
        table - the one lie this panel cannot afford, because every other number was real.
        """
        base = self.engine_base
        if not base:
            # Before the first launch only the port is known (and it is None until then).
            base = f"http://127.0.0.1:{self.port}" if self.port else ""
        if not base:
            return False
        try:
            with urllib.request.urlopen(f"{base}/monitor/info", timeout=timeout) as response:
                return response.status == 200
        except Exception:  # noqa: BLE001 - an unreachable port is the normal "not running"
            return False

    def status(self) -> dict:
        proc = self.proc
        running = proc is not None and proc.poll() is None
        if proc is not None and not running:
            self.exit_code = proc.returncode
        # `managed` says who owns the process: this page (True) or somebody else (False). The page
        # shows the difference instead of pretending an externally started engine is stopped.
        managed = running
        external = False
        if not running and self.engine_answers():
            running = True
            external = True
        return {"ok": True, "running": running,
                "managed": managed,
                "external": external,
                "pid": proc.pid if proc else None,
                "alive": running,
                # `started` survives the exit: the page keeps a failed run's log on screen.
                "started": proc is not None,
                "exit_code": self.exit_code,
                "port": self.port,
                "model": self.model,
                "uptime_seconds": round(time.time() - self.started_at, 1) if managed else None,
                "command": subprocess.list2cmdline(self.args) if self.args else "",
                # The exact argv the engine was started with, kept after exit so a page
                # reload (or a stop followed by a start) can refill the form instead of
                # resetting it to the HTML defaults.
                "argv": list(self.args) if self.args else [],
                "console_env": dict(self.console_env),
                "log": self.log_tail()}


_PICK_LOCK = threading.Lock()

_LOCAL_HOSTS: set | None = None


def local_host_names() -> set:
    """Every IPv4/IPv6 name this host answers to, computed once.

    socket.gethostname() resolves to the interface addresses on Windows, which is what a browser
    on the LAN puts in Origin when it loads the page from http://<lan-ip>:8099.
    """
    global _LOCAL_HOSTS
    if _LOCAL_HOSTS is None:
        names = {"127.0.0.1", "localhost", "::1"}
        try:
            for info in socket.getaddrinfo(socket.gethostname(), None):
                names.add(info[4][0])
        except OSError:
            pass
        _LOCAL_HOSTS = names
    return _LOCAL_HOSTS


def pick_folder(initial: str = "") -> dict:
    """Open the host's own folder picker and return the absolute path the operator chose.

    A page cannot do this itself: the browser's directory chooser hands back a sandboxed name,
    never the host's real path, and the engine has to be started with the real one. So the window
    comes from this process — which means the console has to run in an interactive desktop session.
    """
    if not _PICK_LOCK.acquire(blocking=False):
        return {"ok": False, "busy": True, "error": "a folder picker is already open"}
    handle, out_path = tempfile.mkstemp(suffix=".txt", prefix="ninfer_pick_")
    os.close(handle)
    try:
        quoted_out = out_path.replace("'", "''")
        quoted_in = (initial or "").replace("'", "''")
        # The owner form is invisible, top-most and minimised: a dialog owned by a process with no
        # foreground window opens behind the browser, which reads as "the button does nothing".
        # Owning it with a top-most form is what puts it in front of the page that asked for it.
        script = "\n".join([
            "Add-Type -AssemblyName System.Windows.Forms | Out-Null",
            "$f = New-Object System.Windows.Forms.Form",
            "$f.TopMost = $true",
            "$f.ShowInTaskbar = $false",
            "$f.FormBorderStyle = 'None'",
            "$f.WindowState = [System.Windows.Forms.FormWindowState]::Minimized",
            "$f.Opacity = 0",
            "$d = New-Object System.Windows.Forms.FolderBrowserDialog",
            "$d.Description = '选择模型目录（.ninfer 所在目录）'",
            f"$d.SelectedPath = '{quoted_in}'",
            "$d.ShowNewFolderButton = $true",
            "$f.Show()",
            "$f.Activate()",
            "if ($d.ShowDialog($f) -eq [System.Windows.Forms.DialogResult]::OK) {",
            f"  [System.IO.File]::WriteAllText('{quoted_out}', $d.SelectedPath,",
            "    (New-Object System.Text.UTF8Encoding($false)))",
            "}",
            "$f.Dispose()",
        ])
        try:
            completed = subprocess.run(["powershell", "-NoProfile", "-STA", "-Command", script],
                                       capture_output=True, timeout=900,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "the folder picker stayed open for 15 minutes"}
        except OSError as exc:
            return {"ok": False, "error": f"cannot open the folder picker: {exc}"}
        try:
            chosen = Path(out_path).read_text(encoding="utf-8-sig", errors="replace").strip()
        except OSError:
            chosen = ""
        if not chosen:
            # A cancelled dialog writes nothing; so does a killed one, and neither is a failure.
            # Only a real PowerShell error (missing WinForms, policy block) is reported as one.
            errors = (completed.stderr or b"").decode("utf-8", "replace").strip()
            if errors:
                return {"ok": False, "error": errors[-400:]}
            return {"ok": False, "cancelled": True}
        return {"ok": True, "path": chosen}
    finally:
        try:
            os.unlink(out_path)
        except OSError:
            pass
        _PICK_LOCK.release()


class ScriptService:
    """Runs one operator script as a child, with a log and a stop path.

    The command lives in the script (start_lmcache.cmd), not in the page: the console only decides
    *when* to run it. Same rules as the engine launcher - one child, no shell, same-origin writes.
    """

    LOG_TAIL = 40

    def __init__(self, script: Path, log_path: Path, key: str,
                 probe_url: str | None = None) -> None:
        self.script = script
        self.log_path = log_path
        self.key = key
        # The LMCache server detaches inside WSL (nohup), so the child this process spawned exits
        # as soon as the script returns. Asking its socket is the only honest "is it up".
        self.probe_url = probe_url
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.started_at = 0.0
        self.exit_code: int | None = None

    def start(self) -> dict:
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                return {"ok": False, "error": f"{self.key} is already running (pid {self.proc.pid})"}
            if not self.script.is_file():
                return {"ok": False, "error": f"script not found: {self.script}"}
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            handle = open(self.log_path, "wb", buffering=0)   # one run, one log
            handle.write(f"\n===== {datetime.datetime.now().astimezone().isoformat(timespec='seconds')}"
                         f" {self.script.name}\n".encode("utf-8"))
            try:
                self.proc = subprocess.Popen(
                    ["cmd", "/c", str(self.script)], cwd=str(self.script.parent),
                    stdout=handle, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
            except OSError as exc:
                return {"ok": False, "error": f"cannot run {self.script}: {exc}"}
            finally:
                handle.close()
            self.started_at = time.time()
            self.exit_code = None
            return {"ok": True, "pid": self.proc.pid, "script": str(self.script)}

    def _probe(self) -> bool:
        if not self.probe_url:
            return False
        try:
            with urllib.request.urlopen(self.probe_url, timeout=1.5) as response:
                return 200 <= response.status < 300
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return False

    def stop(self) -> dict:
        with self.lock:
            proc = self.proc
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
                self.exit_code = proc.returncode
            # The server lives on the other side of the WSL boundary; the script owns the kill.
            note = ""
            try:
                done = subprocess.run(["cmd", "/c", str(self.script), "stop"], cwd=str(self.script.parent),
                                      capture_output=True, timeout=30)
                note = (done.stdout or b"").decode("utf-8", "replace").strip()
            except (OSError, subprocess.TimeoutExpired) as exc:
                return {"ok": False, "error": f"cannot stop {self.key}: {exc}"}
            return {"ok": True, "stopped": True, "note": note}

    def log_tail(self) -> list[str]:
        try:
            with open(self.log_path, "rb") as handle:
                handle.seek(0, os.SEEK_END)
                size = handle.tell()
                handle.seek(max(0, size - 32 * 1024))
                text = handle.read().decode("utf-8", "replace")
        except OSError:
            return []
        return text.splitlines()[-self.LOG_TAIL:]

    def status(self) -> dict:
        proc = self.proc
        child_alive = proc is not None and proc.poll() is None
        if proc is not None and not child_alive:
            self.exit_code = proc.returncode
        server_up = self._probe()
        return {"ok": True, "key": self.key, "running": child_alive or server_up,
                "server_up": server_up,
                "pid": proc.pid if child_alive else None,
                "exit_code": self.exit_code,
                "script": str(self.script),
                "uptime_seconds": round(time.time() - self.started_at, 1) if child_alive else None,
                "log": self.log_tail()}


class Dsv41Sidecar:
    """Optional standalone Strata DSV41 sidecar managed by the same console.

    This is deliberately *not* part of the ninfer-serve launcher: the user
    decision is to keep DSV41 as a separate sidecar.  It is off until the page
    starts it; when it is not started nothing here probes, spawns or changes the
    existing engine/LMCache paths.  Every page value is validated here and the
    child is spawned with an argv list (no shell).
    """

    LOG_TAIL = 80
    GUARD_FLAGS = (
        "--min-avail-mb", "6000", "--min-commit-mb", "8000", "--min-vram-mb", "128",
        "--max-tree-rss-mb", "40000", "--max-tree-commit-mb", "65000",
        "--start-min-avail-mb", "16000", "--timeout-sec", "0",
    )

    def __init__(self, defaults: dict, log_path: Path, guard_log_path: Path,
                 other_running=None) -> None:
        self.defaults = dict(defaults)
        self.log_path = Path(log_path)
        self.guard_log_path = Path(guard_log_path)
        self.other_running = other_running
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.settings: dict | None = None
        self.started_at = 0.0
        self.exit_code: int | None = None
        self.port: int | None = None

    def is_running(self) -> bool:
        proc = self.proc
        return proc is not None and proc.poll() is None

    def _tail(self) -> list[str]:
        try:
            with open(self.log_path, "rb") as handle:
                handle.seek(0, os.SEEK_END)
                size = handle.tell()
                handle.seek(max(0, size - 32 * 1024))
                text = handle.read().decode("utf-8", "replace")
        except OSError:
            return []
        return text.splitlines()[-self.LOG_TAIL:]

    @staticmethod
    def _answer(value, key: str, default: str) -> str:
        if value is None:
            value = default
        if not isinstance(value, str):
            raise ValueError(f"{key} must be a string path")
        return value.strip()

    @staticmethod
    def _flag(value, default: bool) -> bool:
        if value is None:
            return bool(default)
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)

    @staticmethod
    def _integer(value, key: str, default: int, low: int, high: int) -> int:
        if value in (None, ""):
            value = default
        try:
            number = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} must be an integer") from exc
        if not low <= number <= high:
            raise ValueError(f"{key} must be within [{low}, {high}]")
        return number

    @staticmethod
    def _discover(directory: Path, patterns: tuple[str, ...]) -> Path | None:
        for pattern in patterns:
            try:
                matches = sorted(p for p in directory.glob(pattern) if p.is_file())
            except OSError:
                matches = []
            if matches:
                return matches[0]
        return None

    def _plan(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise ValueError("body must be a JSON object")
        d = self.defaults
        python = self._answer(payload.get("python"), "python", str(d.get("python") or sys.executable))
        if not python:
            raise ValueError("python path is empty")
        py = Path(python)
        if not py.is_file():
            found = shutil.which(python)
            if not found:
                raise ValueError(f"python executable not found: {python}")
            py = Path(found)
        py = py.resolve()

        app = Path(self._answer(payload.get("app_dir"), "app_dir", str(d.get("app_dir") or "")))
        if not app.is_dir() or not (app / "strata_dsv41_service" / "__main__.py").is_file():
            raise ValueError(f"service directory is not a DSV41 app checkout: {app}")
        app = app.resolve()

        exe = Path(self._answer(payload.get("exe"), "exe", str(d.get("exe") or "")))
        if not exe.is_file() or not exe.name.lower().startswith("strata-dsv41"):
            raise ValueError(f"engine executable not found or not named strata-dsv41*: {exe}")
        exe = exe.resolve()

        model = Path(self._answer(payload.get("model"), "model", str(d.get("model") or "")))
        if not model.is_file() or model.suffix.lower() != ".gguf":
            raise ValueError(f"model GGUF not found: {model}")
        model = model.resolve()

        engram_raw = self._answer(payload.get("engram"), "engram", str(d.get("engram") or ""))
        engram = Path(engram_raw) if engram_raw else None
        if engram is None:
            engram = self._discover(model.parent, ("*Engram*.gguf", "*engram*.gguf"))
        if engram is None or not engram.is_file():
            raise ValueError("Engram GGUF not found; set the engram field")
        engram = engram.resolve()

        port = self._integer(payload.get("port"), "port", int(d.get("port", 18441)), 1024, 65535)
        max_context = self._integer(payload.get("max_context"), "max_context",
                                    int(d.get("max_context", 32768)), 1, 1048576)
        parallel = self._integer(payload.get("parallel"), "parallel",
                                 int(d.get("parallel", 1)), 1, 8)
        guard = self._flag(payload.get("guard"), d.get("guard", True))
        dspark = self._flag(payload.get("dspark"), d.get("dspark", False))
        vision = self._flag(payload.get("vision"), d.get("vision", False))

        dspark_path = None
        if dspark:
            raw = self._answer(payload.get("dspark_path"), "dspark_path",
                               str(d.get("dspark_path") or ""))
            dspark_path = Path(raw) if raw else self._discover(
                model.parent, ("dspark-*.gguf", "*dspark*.gguf"))
            if dspark_path is None or not dspark_path.is_file() or dspark_path.suffix.lower() != ".gguf":
                raise ValueError("DSpark GGUF not found; set dspark_path or disable DSpark")
            dspark_path = dspark_path.resolve()

        mmproj_path = None
        if vision:
            raw = self._answer(payload.get("mmproj_path"), "mmproj_path",
                               str(d.get("mmproj_path") or ""))
            mmproj_path = Path(raw) if raw else self._discover(
                model.parent, ("mmproj-*.gguf", "*mmproj*.gguf"))
            if mmproj_path is None or not mmproj_path.is_file() or mmproj_path.suffix.lower() != ".gguf":
                raise ValueError("mmproj GGUF not found; set mmproj_path or disable vision")
            mmproj_path = mmproj_path.resolve()

        cuda_bin = self._answer(payload.get("cuda_bin"), "cuda_bin",
                                str(d.get("cuda_bin") or ""))
        if cuda_bin and not Path(cuda_bin).is_dir():
            raise ValueError(f"cuda_bin directory not found: {cuda_bin}")

        service = [
            str(py), "-m", "strata_dsv41_service",
            "--model", str(model), "--engram", str(engram), "--exe", str(exe),
            "--host", "127.0.0.1", "--port", str(port),
            "--max-context", str(max_context), "--parallel", str(parallel),
            "--log-level", "INFO",
        ]
        if cuda_bin:
            service += ["--cuda-bin", str(Path(cuda_bin).resolve())]
        if dspark and dspark_path is not None:
            service += ["--dspark", str(dspark_path)]
        if vision and mmproj_path is not None:
            service += ["--mmproj", str(mmproj_path)]

        command = list(service)
        guard_script = app / "tools" / "memory_guard.py"
        if guard:
            if not guard_script.is_file():
                raise ValueError(f"memory guard not found: {guard_script}")
            command = [str(py), str(guard_script), *self.GUARD_FLAGS,
                       "--log", str(self.guard_log_path), "--", *service]
        settings = {
            "python": str(py), "app_dir": str(app), "exe": str(exe),
            "model": str(model), "engram": str(engram), "port": port,
            "max_context": max_context, "parallel": parallel, "guard": guard,
            "dspark": dspark, "dspark_path": str(dspark_path) if dspark_path else "",
            "vision": vision, "mmproj_path": str(mmproj_path) if mmproj_path else "",
            "cuda_bin": str(Path(cuda_bin).resolve()) if cuda_bin else "",
        }
        return {"command": command, "cwd": str(app), "settings": settings}

    def _health(self, timeout: float = 0.8) -> dict:
        if not self.port:
            return {"ok": False, "error": "no port configured"}
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{self.port}/health", timeout=timeout) as response:
                raw = response.read(64 * 1024)
                try:
                    payload = json.loads(raw.decode("utf-8", "replace"))
                except ValueError:
                    payload = None
                return {"ok": 200 <= response.status < 300, "http": response.status,
                        "payload": payload}
        except urllib.error.HTTPError as exc:
            try:
                raw = exc.read(64 * 1024)
                payload = json.loads(raw.decode("utf-8", "replace"))
            except Exception:  # noqa: BLE001
                payload = None
            return {"ok": False, "http": exc.code, "payload": payload}
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            return {"ok": False, "error": str(exc)}

    def status(self) -> dict:
        proc = self.proc
        running = proc is not None and proc.poll() is None
        if proc is not None and not running:
            self.exit_code = proc.returncode
        health = self._health() if running else None
        return {
            "ok": True, "enabled": True, "running": running,
            "pid": proc.pid if running else None,
            "port": self.port,
            "uptime_seconds": round(time.time() - self.started_at, 1) if running else None,
            "exit_code": self.exit_code,
            "health": health,
            "settings": self.settings,
            "defaults": self.defaults,
            "log": self._tail(),
            "log_path": str(self.log_path),
            "guard_log_path": str(self.guard_log_path),
        }

    def start(self, payload: dict) -> dict:
        with self.lock:
            if self.is_running():
                return {"ok": False, "error": f"DSV41 sidecar is already running (pid {self.proc.pid})"}
            if self.other_running is not None:
                try:
                    busy = bool(self.other_running())
                except Exception:  # noqa: BLE001
                    busy = False
                if busy:
                    return {"ok": False, "error": "ninfer-serve engine is running; stop it before starting the DSV41 sidecar"}
            try:
                plan = self._plan(payload)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            port = plan["settings"]["port"]
            probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                probe.bind(("127.0.0.1", port))
            except OSError as exc:
                return {"ok": False, "error": f"port {port} is not available: {exc}"}
            finally:
                probe.close()
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
            try:
                with open(self.log_path, "ab", buffering=0) as handle:
                    handle.write(
                        f"\n===== {datetime.datetime.now().astimezone().isoformat(timespec='seconds')}"
                        f" dsv41 sidecar\n".encode("utf-8"))
                    handle.write((subprocess.list2cmdline(plan["command"]) + "\n").encode("utf-8"))
                    env = dict(os.environ)
                    env["PYTHONUNBUFFERED"] = "1"
                    proc = subprocess.Popen(
                        plan["command"], cwd=plan["cwd"], env=env,
                        stdout=handle, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                        creationflags=flags,
                    )
            except OSError as exc:
                return {"ok": False, "error": f"cannot start DSV41 sidecar: {exc}"}
            self.proc = proc
            self.settings = plan["settings"]
            self.started_at = time.time()
            self.exit_code = None
            self.port = port
            return {"ok": True, "pid": proc.pid, "port": port, "settings": self.settings,
                    "command": subprocess.list2cmdline(plan["command"])}

    def stop(self) -> dict:
        with self.lock:
            proc = self.proc
            if proc is None:
                return {"ok": True, "stopped": False, "exit_code": self.exit_code}
            was_running = proc.poll() is None
            if was_running:
                try:
                    if os.name == "nt":
                        proc.send_signal(signal.CTRL_BREAK_EVENT)
                    else:
                        proc.terminate()
                except (OSError, ValueError):
                    pass
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    try:
                        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                                       capture_output=True, timeout=30)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        pass
            self.exit_code = proc.returncode
            port = self.port
            health_down = True
            if port and self.exit_code is not None:
                deadline = time.monotonic() + 30.0
                while time.monotonic() < deadline:
                    if not self._health(timeout=0.6).get("ok"):
                        break
                    time.sleep(0.5)
                else:
                    health_down = False
            return {"ok": True, "stopped": was_running, "exit_code": self.exit_code,
                    "health_down": health_down}


class Handler(BaseHTTPRequestHandler):
    page: Path = Path("console.html")
    upstream: str = "http://127.0.0.1:18080/metrics"
    gpu: GpuCollector | None = None
    engine: EngineCollector | None = None
    lmcache: ScriptService | None = None
    launcher: Launcher | None = None
    dsv41: Dsv41Sidecar | None = None

    def log_message(self, fmt: str, *args) -> None:  # keep the console quiet
        pass

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 (http.server naming)
        path, _, query = self.path.partition("?")
        if path in ("/", "/index.html", "/console.html"):
            try:
                body = self.page.read_bytes()
            except OSError as exc:
                self._send(500, f"cannot read {self.page}: {exc}".encode(), "text/plain; charset=utf-8")
                return
            self._send(200, body, "text/html; charset=utf-8")
            return
        if path == "/api/lmcache/status.json":
            body = self.lmcache.status() if self.lmcache is not None else {
                "ok": False, "running": False, "error": "lmcache launcher not configured"}
            self._send(200, json.dumps(body, ensure_ascii=False).encode(), "application/json")
            return
        if path == "/api/launch/status.json":
            body = self.launcher.status() if self.launcher is not None else {"ok": False, "running": False}
            self._send(200, json.dumps(body, ensure_ascii=False).encode(), "application/json")
            return
        if path == "/api/dsv41/status.json":
            if self.dsv41 is None:
                body = {"ok": True, "enabled": False, "running": False,
                        "error": "DSV41 sidecar disabled (--dsv41-disable)"}
            else:
                body = self.dsv41.status()
            self._send(200, json.dumps(body, ensure_ascii=False).encode(), "application/json")
            return
        if path == "/api/models.json":
            directory = urllib.parse.parse_qs(query).get("dir", [""])[0]
            body = (self.launcher.browse(directory) if self.launcher is not None
                    else {"ok": False, "error": "launcher not configured", "dirs": [], "models": []})
            self._send(200, json.dumps(body, ensure_ascii=False).encode(), "application/json")
            return
        if path == "/api/lmcache.json":
            snapshot = build_snapshot(self.upstream)
            self._send(200, json.dumps(snapshot, ensure_ascii=False).encode(), "application/json")
            return
        if path == "/api/gpu.json":
            body = self.gpu.snapshot() if self.gpu is not None else {"ok": False, "reason": "collector not started"}
            self._send(200, json.dumps(body, ensure_ascii=False).encode(), "application/json")
            return
        if path == "/api/engine.json":
            body = self.engine.snapshot() if self.engine is not None else {
                "ok": False, "error": "engine collector not started",
                "rate": empty_rate_payload()}
            self._send(200, json.dumps(body, ensure_ascii=False).encode(), "application/json")
            return
        if path == "/api/engine/snapshot.json":
            body = self.engine.snapshot() if self.engine is not None else {"ok": False}
            snapshot = body.get("snapshot")
            if not snapshot:
                self._send(503, json.dumps({"ok": False, "error": body.get("error")},
                                           ensure_ascii=False).encode(), "application/json")
                return
            self._send(200, json.dumps(snapshot, ensure_ascii=False).encode(), "application/json")
            return
        if path == "/api/engine/events.json":
            body = self.engine.snapshot() if self.engine is not None else {"events": []}
            self._send(200, json.dumps({"ok": body.get("ok", False),
                                        "events": body.get("events", [])},
                                       ensure_ascii=False).encode(), "application/json")
            return
        if path == "/api/metrics.txt":
            try:
                with urllib.request.urlopen(self.upstream, timeout=3.0) as response:
                    body = response.read()
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                self._send(502, str(exc).encode(), "text/plain; charset=utf-8")
                return
            self._send(200, body, "text/plain; charset=utf-8")
            return
        if path == "/api/control/state":
            # Read side of the control plane (loop and controller state). The engine answer is
            # forwarded unchanged; the page adopts it instead of keeping a local copy.
            engine = getattr(self, "engine", None)
            if engine is None:
                self._send(503, json.dumps({"ok": False, "error": "engine collector not started"},
                                           ensure_ascii=False).encode(), "application/json")
                return
            try:
                with urllib.request.urlopen(
                        engine.request("/control/state", method="GET", timeout=10.0),
                        timeout=10.0) as response:
                    payload = response.read()
                    status = response.status
            except urllib.error.HTTPError as exc:
                payload = exc.read()
                status = exc.code
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                self._send(502, json.dumps({"ok": False,
                                            "error": "engine unreachable: " + str(exc)},
                                           ensure_ascii=False).encode(), "application/json")
                return
            self._send(status, payload, "application/json")
            return
        self._send(404, b"not found", "text/plain; charset=utf-8")

    # -- T131: the control plane's write path ---------------------------------
    # The console is served from this origin, so its POSTs land here and are forwarded to the
    # engine's /control/* endpoints with the same credential the polls use. The engine's answer
    # (status and body) is returned unchanged: this proxy never re-writes a refusal into an OK.
    def _read_body(self) -> bytes:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        return self.rfile.read(length) if length > 0 else b"{}"

    def _same_origin(self) -> bool:
        """Starting a process is a local action; a page from another origin may not ask for it.

        The accepted set is "this machine's own addresses". It used to be loopback only, which was
        the whole story while the console could only be reached on 127.0.0.1; with --host 0.0.0.0
        the page is served from a LAN address and the same browser sends that address in Origin.
        A browser on another machine still is not in the set, so it cannot drive /api/launch.
        """
        origin = self.headers.get("Origin")
        if not origin:
            return True
        host = urllib.parse.urlsplit(origin).hostname or ""
        return host in local_host_names() or host == self.server.server_address[0]

    def do_POST(self) -> None:  # noqa: N802 (http.server naming)
        path = self.path.split("?", 1)[0]
        if path == "/api/dialog/folder":
            if not self._same_origin():
                self._send(403, json.dumps({"ok": False, "error": "cross-origin request refused"},
                                           ensure_ascii=False).encode(), "application/json")
                return
            if self.launcher is None:
                self._send(503, json.dumps({"ok": False, "error": "launcher not configured"},
                                           ensure_ascii=False).encode(), "application/json")
                return
            try:
                payload = json.loads(self._read_body().decode("utf-8", "replace") or "{}")
            except ValueError:
                payload = {}
            initial = (payload.get("initial") if isinstance(payload, dict) else "") or \
                (str(self.launcher.roots[0]) if self.launcher.roots else "")
            result = pick_folder(str(initial))
            if result.get("ok"):
                root = self.launcher.add_root(result["path"])
                if root is None:
                    result = {"ok": False, "error": "the chosen path is not a directory"}
                else:
                    result["browse"] = self.launcher.browse(str(root))
            self._send(200, json.dumps(result, ensure_ascii=False).encode(), "application/json")
            return
        if path in ("/api/lmcache/start", "/api/lmcache/stop"):
            if not self._same_origin():
                self._send(403, json.dumps({"ok": False, "error": "cross-origin request refused"},
                                           ensure_ascii=False).encode(), "application/json")
                return
            if self.lmcache is None:
                self._send(503, json.dumps({"ok": False, "error": "lmcache launcher not configured"},
                                           ensure_ascii=False).encode(), "application/json")
                return
            self._read_body()
            result = self.lmcache.start() if path.endswith("/start") else self.lmcache.stop()
            self._send(200 if result.get("ok") else 400,
                       json.dumps(result, ensure_ascii=False).encode(), "application/json")
            return
        if path in ("/api/dsv41/start", "/api/dsv41/stop"):
            if not self._same_origin():
                self._send(403, json.dumps({"ok": False, "error": "cross-origin launch refused"},
                                           ensure_ascii=False).encode(), "application/json")
                return
            if self.dsv41 is None:
                self._send(503, json.dumps(
                    {"ok": False, "error": "DSV41 sidecar disabled (--dsv41-disable)"},
                    ensure_ascii=False).encode(), "application/json")
                return
            body = self._read_body()
            if path == "/api/dsv41/stop":
                result = self.dsv41.stop()
            else:
                try:
                    payload = json.loads(body.decode("utf-8", "replace") or "{}")
                except ValueError:
                    payload = None
                if not isinstance(payload, dict):
                    self._send(400, json.dumps({"ok": False, "error": "body must be a JSON object"},
                                               ensure_ascii=False).encode(), "application/json")
                    return
                result = self.dsv41.start(payload)
            self._send(200 if result.get("ok") else 400,
                       json.dumps(result, ensure_ascii=False).encode(), "application/json")
            return
        if path in ("/api/launch", "/api/launch/stop"):
            if not self._same_origin():
                self._send(403, json.dumps({"ok": False, "error": "cross-origin launch refused"},
                                           ensure_ascii=False).encode(), "application/json")
                return
            if self.launcher is None:
                self._send(503, json.dumps({"ok": False, "error": "launcher not configured"},
                                           ensure_ascii=False).encode(), "application/json")
                return
            body = self._read_body()
            if path == "/api/launch/stop":
                result = self.launcher.stop()
            else:
                try:
                    payload = json.loads(body.decode("utf-8", "replace") or "{}")
                except ValueError:
                    payload = None
                if not isinstance(payload, dict):
                    self._send(400, json.dumps({"ok": False, "error": "body must be a JSON object"},
                                               ensure_ascii=False).encode(), "application/json")
                    return
                if self.dsv41 is not None and self.dsv41.is_running():
                    self._send(409, json.dumps(
                        {"ok": False, "error": "DSV41 sidecar is running; stop it before starting ninfer-serve"},
                        ensure_ascii=False).encode(), "application/json")
                    return
                result = self.launcher.start(payload)
            self._send(200 if result.get("ok") else 400,
                       json.dumps(result, ensure_ascii=False).encode(), "application/json")
            return
        routes = {
            "/api/control/mode": "/control/mode",
            "/api/control/freeze": "/control/freeze",
            "/api/control/loop": "/control/loop",
            "/api/control/hot_set": "/control/hot_set",
        }
        target = routes.get(path)
        if target is None:
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        engine = self.engine
        if engine is None:
            self._send(503, json.dumps(
                {"ok": False, "error": "engine collector not started"},
                ensure_ascii=False).encode(), "application/json")
            return
        body = self._read_body()
        try:
            # /control/loop may re-fold adapter weights (seconds on a slow disk); the runtime
            # hot-set write can load a profile's rows and replan seats at the next idle boundary.
            # Give both a longer proxy deadline than the cheap mode/freeze posts.
            timeout = 60.0 if target in ("/control/loop", "/control/hot_set") else 10.0
            with urllib.request.urlopen(
                    engine.request(target, data=body, method="POST", timeout=timeout),
                    timeout=timeout) as response:
                payload = response.read()
                status = response.status
        except urllib.error.HTTPError as exc:
            # A refusal (400 invalid mode/value, 500 engine error) belongs to the caller.
            payload = exc.read()
            status = exc.code
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            self._send(502, json.dumps(
                {"ok": False, "error": "engine unreachable: " + str(exc)},
                ensure_ascii=False).encode(), "application/json")
            return
        self._send(status, payload, "application/json")


class ConsoleServer(ThreadingHTTPServer):
    # On Windows SO_REUSEADDR means "another process may take this port", not "rebind after close":
    # two consoles then both listen on 8099 and requests land on whichever bound last, which reads
    # as a button that works sometimes. Refusing the second bind makes the stale instance obvious.
    allow_reuse_address = False


def main() -> int:
    parser = argparse.ArgumentParser(description="Console + LMCache metrics proxy")
    parser.add_argument("--port", type=int, default=8099)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--upstream", default="http://127.0.0.1:18080/metrics")
    parser.add_argument("--page", default=None, help="path to the console html")
    parser.add_argument("--gpu-interval", type=float, default=1.0, help="NVML sampling interval in seconds")
    parser.add_argument("--engine-host", default="127.0.0.1",
                        help="address the engine the panel starts binds to; 0.0.0.0 exposes it on "
                             "the LAN, 127.0.0.1 keeps it local to this machine")
    parser.add_argument("--lmcache-endpoint", default=os.environ.get("NINFER_LMCACHE_ENDPOINT")
                        or "tcp://127.0.0.1:6555",
                        help="LMCache server the engine connects to when the page ticks LMCache; "
                             "the mirror-network address (e.g. tcp://10.222.222.1:6555) is the fast "
                             "one, 127.0.0.1 goes through the user-mode relay")
    parser.add_argument("--engine", default="http://127.0.0.1:11438",
                        help="ninfer serve base URL; 'none' disables the engine source")
    parser.add_argument("--engine-key", default="",
                        help="API key for an engine started with one (sent as a Bearer token)")
    parser.add_argument("--models-root", action="append", default=None,
                        help="directory a model may be started from (repeatable; default R:\\model "
                             "and the release's own ../model)")
    parser.add_argument("--serve-exe", default=None,
                        help="ninfer-serve.exe to start (default: beside the console's ../..)")
    parser.add_argument("--log", default=None,
                        help="engine stdout/stderr log (default: console.log beside this script)")
    parser.add_argument("--dsv41-disable", action="store_true",
                        help="do not offer the optional standalone DSV41 sidecar (no routes/processes)")
    parser.add_argument("--dsv41-python", default=None,
                        help="Python with the DSV41 service dependencies (default: this console's Python)")
    parser.add_argument("--dsv41-app", default=None,
                        help="strata-dsv41-service app directory (default: auto-detected in the repo/release)")
    parser.add_argument("--dsv41-exe", default=None,
                        help="strata-dsv41.exe for the optional sidecar (default: build-strata-dsv41)")
    parser.add_argument("--dsv41-model", default=None,
                        help="DSV41 IQ1_S shard-1 GGUF (default: auto-detect under --models-root)")
    parser.add_argument("--dsv41-engram", default=None, help="DSV41 Engram GGUF (default: auto-discover)")
    parser.add_argument("--dsv41-dspark", default=None, help="default DSpark GGUF (checkbox still off by default)")
    parser.add_argument("--dsv41-mmproj", default=None, help="default vision mmproj GGUF (checkbox still off by default)")
    parser.add_argument("--dsv41-cuda-bin", default=None,
                        help="CUDA bin directory for the DSV41 engine (default: known v13.5 path if present)")
    parser.add_argument("--dsv41-port", type=int, default=18441,
                        help="default sidecar port (console never starts it automatically)")
    parser.add_argument("--dsv41-context", type=int, default=32768,
                        help="default sidecar max context (safe default 32768)")
    parser.add_argument("--dsv41-parallel", type=int, default=1,
                        help="default sidecar parallel conversations (safe default 1)")
    args = parser.parse_args()

    page = Path(args.page) if args.page else Path(__file__).resolve().parent / "console.html"
    if not page.is_file():
        print(f"console page not found: {page}", file=sys.stderr)
        return 2

    here = Path(__file__).resolve().parent
    root = here.parent.parent
    # The engine sits in a different place in every layout this file runs from: the release has
    # console\ beside ninfer-serve.exe (here.parent), the repo has tools\console and the binary under
    # build-win\apps, and a checkout that copied the console next to the release needs the same two.
    # Try each candidate instead of assuming one depth (the packaged console used to look for
    # R:\ninfer-serve.exe and reported a path error for a binary that was right next door).
    candidates = []
    if args.serve_exe:
        candidates.append(Path(args.serve_exe))
    candidates += [
        here / "ninfer-serve.exe",                 # console and engine in one folder
        here.parent / "ninfer-serve.exe",          # release: <root>\console\..\ninfer-serve.exe
        here.parent / "build-win" / "apps" / "ninfer-serve.exe",   # release with a build tree
        root / "ninfer-serve.exe",                 # repo root
        root / "build-win" / "apps" / "ninfer-serve.exe",           # repo build
    ]
    exe = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
    roots = [Path(item) for item in args.models_root] if args.models_root else \
        [Path("R:/model"), root.parent / "model"]
    log_path = Path(args.log) if args.log else Path(__file__).resolve().parent / "console.log"

    def attach(base: str) -> None:
        Handler.engine = EngineCollector(base, api_key=args.engine_key)

    Handler.page = page
    Handler.upstream = args.upstream
    Handler.gpu = GpuCollector(args.gpu_interval)
    Handler.engine = (EngineCollector(args.engine, api_key=args.engine_key)
                      if args.engine and args.engine != "none" else None)
    Handler.launcher = Launcher(exe, roots, log_path, attach,
                                lmcache_probe=lambda: bool(Handler.lmcache and Handler.lmcache._probe()),
                                engine_host=args.engine_host,
                                lmcache_endpoint=args.lmcache_endpoint,
                                engine_base="" if args.engine in (None, "", "none") else args.engine)
    Handler.lmcache = ScriptService(Path(__file__).resolve().parent / "start_lmcache.cmd",
                                   Path(__file__).resolve().parent / "lmcache-service.log",
                                   "lmcache", probe_url=args.upstream)
    if args.dsv41_disable:
        Handler.dsv41 = None
    else:
        def _first_file(candidates):
            for candidate in candidates:
                path = Path(candidate)
                if path.is_file():
                    return str(path.resolve())
            return ""

        app_candidates = [args.dsv41_app] if args.dsv41_app else [
            root / "apps" / "strata-dsv41-service",
            here.parent / "apps" / "strata-dsv41-service",
            here.parent / "strata-dsv41-service",
            here / "strata-dsv41-service",
            here / "apps" / "strata-dsv41-service",
        ]
        dsv41_app = ""
        for candidate in app_candidates:
            if candidate and (Path(candidate) / "strata_dsv41_service" / "__main__.py").is_file():
                dsv41_app = str(Path(candidate).resolve())
                break
        exe_candidates = [args.dsv41_exe] if args.dsv41_exe else [
            root / "build-strata-dsv41" / "strata-dsv41.exe",
            here.parent / "strata-dsv41.exe",
            here.parent / "build-strata-dsv41" / "strata-dsv41.exe",
            here.parent / "bin" / "strata-dsv41.exe",
            here / "strata-dsv41.exe",
        ]
        dsv41_exe = _first_file(c for c in exe_candidates if c)
        dsv41_model = args.dsv41_model or ""
        if not dsv41_model:
            for model_root in roots:
                for subdir in (Path("deepseek-v41-flash-1214") / "IQ1_S",
                               Path("deepseek-v41-flash-1214")):
                    candidate = model_root / subdir / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf"
                    if candidate.is_file():
                        dsv41_model = str(candidate.resolve())
                        break
                if dsv41_model:
                    break
        dsv41_cuda = args.dsv41_cuda_bin or os.environ.get("STRATA_DSV41_CUDA_BIN") or ""
        if not dsv41_cuda:
            known_cuda = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin")
            if known_cuda.is_dir():
                dsv41_cuda = str(known_cuda)
        Handler.dsv41 = Dsv41Sidecar(
            {
                "python": str(Path(args.dsv41_python or sys.executable)),
                "app_dir": dsv41_app, "exe": dsv41_exe, "model": dsv41_model,
                "engram": args.dsv41_engram or "", "port": args.dsv41_port,
                "max_context": args.dsv41_context, "parallel": args.dsv41_parallel,
                "guard": True, "dspark": False, "dspark_path": args.dsv41_dspark or "",
                "vision": False, "mmproj_path": args.dsv41_mmproj or "",
                "cuda_bin": dsv41_cuda,
            },
            log_path=Path(__file__).resolve().parent / "dsv41-service.log",
            guard_log_path=Path(__file__).resolve().parent / "dsv41-guard.json",
            other_running=lambda: bool(
                Handler.launcher is not None and Handler.launcher.status().get("running")),
        )
    try:
        server = ConsoleServer((args.host, args.port), Handler)
    except OSError as exc:
        print(f"cannot listen on {args.host}:{args.port}: {exc}", file=sys.stderr)
        print("another console is probably running; close it (or use --port) and start again",
              file=sys.stderr)
        return 3
    print(f"console  : http://{args.host}:{args.port}/")
    print(f"metrics  : http://{args.host}:{args.port}/api/lmcache.json  (upstream {args.upstream})")
    gpu_state = "NVML OK" if Handler.gpu.nvml is not None else f"NVML 不可用（{Handler.gpu.reason}）"
    print(f"gpu      : http://{args.host}:{args.port}/api/gpu.json  ({gpu_state})")
    print(f"engine   : http://{args.host}:{args.port}/api/engine.json  "
          f"({Handler.engine.base if Handler.engine else 'disabled'})")
    print(f"launcher : {exe}  (models roots: "
          f"{', '.join(str(r) for r in roots if r.is_dir()) or 'none'})")
    if Handler.dsv41 is None:
        print("dsv41    : disabled (--dsv41-disable)")
    else:
        print(f"dsv41    : optional sidecar, not auto-started (model: "
              f"{Handler.dsv41.defaults.get('model') or 'not found'}, "
              f"port: {Handler.dsv41.defaults.get('port')})")
    print("ctrl-c to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
