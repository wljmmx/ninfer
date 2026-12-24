#!/usr/bin/env python3
"""Unit tests for the optional DSV41 sidecar controller in lmcache_console.py.

Uses a stdlib-only fake stranded service package under a temp app dir, so no
GPU, real engine, or model is needed.  The fake handles SIGBREAK like the real
service, which also exercises the console's stop path.
"""
from __future__ import annotations

import json
import importlib.util
import socket
import shutil
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import lmcache_console as L  # noqa: E402

FAKE_MAIN = r'''
import argparse, json, os, signal, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
p = argparse.ArgumentParser()
for name in ("--port", "--model", "--engram", "--exe", "--host", "--log-level",
             "--max-context", "--parallel", "--dspark", "--mmproj", "--cuda-bin"):
    p.add_argument(name, default="")
a, unknown = p.parse_known_args()
stop = threading.Event()
for sig in (getattr(signal, "SIGBREAK", None), signal.SIGINT, signal.SIGTERM):
    if sig is not None:
        signal.signal(sig, lambda *_: stop.set())
class H(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        if self.path.startswith("/health"):
            body = json.dumps({"ok": True, "engine": {"pid": os.getpid(), "restarts": 0},
                               "max_context": a.max_context, "parallel": a.parallel,
                               "dspark": a.dspark, "mmproj": a.mmproj}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        else:
            self.send_response(404); self.end_headers()
srv = ThreadingHTTPServer(("127.0.0.1", int(a.port)), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
print("fake dsv41 ready " + a.port, flush=True)
while not stop.wait(0.2):
    pass
srv.shutdown(); srv.server_close()
'''


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class SidecarTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory(prefix="dsv41-console-test-", ignore_cleanup_errors=True)
        self.root = Path(self.td.name)
        self.app = self.root / "app"
        pkg = self.app / "strata_dsv41_service"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "__main__.py").write_text(FAKE_MAIN, encoding="utf-8")
        (self.app / "tools").mkdir()
        (self.app / "tools" / "memory_guard.py").write_text("# fake guard marker\n", encoding="utf-8")
        self.exe = self.root / "strata-dsv41.exe"
        self.exe.write_bytes(b"fake exe")
        self.model = self.root / "model.gguf"
        self.model.write_bytes(b"model")
        self.engram = self.root / "engram.gguf"
        self.engram.write_bytes(b"engram")
        (self.root / "dspark-test.gguf").write_bytes(b"dspark")
        (self.root / "mmproj-test.gguf").write_bytes(b"mmproj")
        self.port = free_port()
        self.defaults = {
            "python": sys.executable, "app_dir": str(self.app), "exe": str(self.exe),
            "model": str(self.model), "engram": str(self.engram), "port": self.port,
            "max_context": 32768, "parallel": 1, "guard": True, "dspark": False,
            "dspark_path": "", "vision": False, "mmproj_path": "", "cuda_bin": "",
        }
        self.sidecar = L.Dsv41Sidecar(
            self.defaults, log_path=self.root / "sidecar.log",
            guard_log_path=self.root / "guard.json",
        )

    def tearDown(self):
        try:
            if self.sidecar.proc is not None and self.sidecar.proc.poll() is None:
                self.sidecar.stop()
        finally:
            self.td.cleanup()

    def plan(self, **kwargs):
        payload = dict(self.defaults)
        payload.update(kwargs)
        return self.sidecar._plan(payload)

    def test_default_plan_guard_on_safe_defaults(self):
        plan = self.plan(guard=True)
        cmd = plan["command"]
        self.assertEqual(cmd[1], str(self.app / "tools" / "memory_guard.py"))
        self.assertIn("--timeout-sec", cmd)
        self.assertEqual(cmd[cmd.index("--timeout-sec") + 1], "0")
        self.assertEqual(cmd[cmd.index("--max-tree-commit-mb") + 1], "65000")
        self.assertEqual(cmd[cmd.index("--max-context") + 1], "32768")
        self.assertEqual(cmd[cmd.index("--parallel") + 1], "1")
        self.assertNotIn("--dspark", cmd)
        self.assertNotIn("--mmproj", cmd)
        self.assertEqual(plan["settings"]["guard"], True)
        self.assertEqual(plan["settings"]["max_context"], 32768)
        self.assertEqual(plan["settings"]["parallel"], 1)

    def test_guard_off_opt_in_dspark_vision_discovery(self):
        plan = self.plan(guard=False, dspark=True, vision=True)
        cmd = plan["command"]
        self.assertEqual(cmd[1], "-m")  # no guard wrapper
        self.assertEqual(cmd[cmd.index("--dspark") + 1], str(self.root / "dspark-test.gguf"))
        self.assertEqual(cmd[cmd.index("--mmproj") + 1], str(self.root / "mmproj-test.gguf"))
        self.assertFalse(plan["settings"]["guard"])
        self.assertNotIn("memory_guard", " ".join(cmd[:2]))

    def test_validation_rejects_bad_values(self):
        for payload in (
            {"parallel": 9}, {"max_context": 0}, {"port": 80},
            {"exe": str(self.root / "nope.exe")},
            {"model": str(self.root / "model.txt")},
            {"dspark": True, "dspark_path": str(self.root / "missing.gguf")},
        ):
            with self.assertRaises(ValueError):
                self.plan(**payload)

    def test_other_running_blocks_start(self):
        blocked = L.Dsv41Sidecar(self.defaults, log_path=self.root / "x.log",
                                 guard_log_path=self.root / "x.json",
                                 other_running=lambda: True)
        result = blocked.start(dict(self.defaults, guard=False))
        self.assertFalse(result["ok"])
        self.assertIn("ninfer-serve", result["error"])
        self.assertIsNone(blocked.proc)

    def test_start_status_health_stop(self):
        result = self.sidecar.start(dict(self.defaults, guard=False))
        self.assertTrue(result["ok"], result)
        try:
            deadline = time.monotonic() + 15
            st = {}
            while time.monotonic() < deadline:
                st = self.sidecar.status()
                if st["running"] and st.get("health", {}).get("ok"):
                    break
                time.sleep(0.15)
            self.assertTrue(st["running"], st)
            self.assertTrue(st["health"]["ok"], st)
            payload = st["health"]["payload"]
            self.assertEqual(payload["max_context"], "32768")
            self.assertEqual(payload["parallel"], "1")
            self.assertTrue(payload["engine"]["pid"])
            self.assertTrue(self.sidecar.is_running())
        finally:
            stopped = self.sidecar.stop()
        self.assertTrue(stopped["ok"], stopped)
        self.assertFalse(self.sidecar.is_running())
        self.assertIsNotNone(self.sidecar.exit_code)
        self.assertTrue(self.sidecar.log_path.is_file())
        self.assertIn("fake dsv41 ready", self.sidecar.log_path.read_text(encoding="utf-8", errors="replace"))
        # a second stop is a harmless no-op
        self.assertFalse(self.sidecar.stop()["stopped"])

    @unittest.skipUnless(
        importlib.util.find_spec("psutil") is not None
        and (HERE.parent.parent / "apps" / "strata-dsv41-service" / "tools" / "memory_guard.py").is_file(),
        "real memory_guard/psutil not available in this test interpreter",
    )
    def test_real_guard_wrapper_start_stop(self):
        shutil.copyfile(
            HERE.parent.parent / "apps" / "strata-dsv41-service" / "tools" / "memory_guard.py",
            self.app / "tools" / "memory_guard.py",
        )
        result = self.sidecar.start({})  # defaults: guard=True, safe 32K/parallel1
        self.assertTrue(result["ok"], result)
        deadline = time.monotonic() + 15
        st = {}
        while time.monotonic() < deadline:
            st = self.sidecar.status()
            if st["running"] and st.get("health", {}).get("ok"):
                break
            time.sleep(0.15)
        self.assertTrue(st["running"] and st["health"]["ok"], st)
        stopped = self.sidecar.stop()
        self.assertTrue(stopped["ok"] and stopped.get("health_down"), stopped)
        self.assertFalse(self.sidecar.is_running())
        time.sleep(0.5)  # let the Ctrl+Break'd child finish closing files before temp cleanup

    def test_disabled_status_route(self):
        from http.server import ThreadingHTTPServer

        class NoSidecar(L.Handler):
            dsv41 = None; gpu = None; engine = None; launcher = None; lmcache = None

        server = ThreadingHTTPServer(("127.0.0.1", 0), NoSidecar)
        import threading
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{server.server_address[1]}/api/dsv41/status.json", timeout=3) as r:
                payload = json.loads(r.read())
            self.assertEqual(payload["enabled"], False)
            self.assertFalse(payload["running"])
        finally:
            server.shutdown()
            server.server_close()

    def test_page_has_sidecar_controls_and_safe_ui_defaults(self):
        page = (HERE / "console.html").read_text(encoding="utf-8")
        for marker in ("d41Card", "d41UseGuard", "d41UseDspark", "d41UseVision",
                       "d41Start", "d41Stop", "/api/dsv41/start", "/api/dsv41/status.json"):
            self.assertIn(marker, page)
        self.assertIn('id="d41Port" type="number" value="18441"', page)
        self.assertIn('id="d41Ctx" type="number" value="32768"', page)
        self.assertIn('id="d41Par" type="number" value="1"', page)
        self.assertIn('id="d41UseGuard" checked', page)
        self.assertNotIn('id="d41UseDspark" checked', page)
        self.assertNotIn('id="d41UseVision" checked', page)


if __name__ == "__main__":
    unittest.main()
