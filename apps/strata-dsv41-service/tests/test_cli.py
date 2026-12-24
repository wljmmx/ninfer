from __future__ import annotations

import subprocess
import sys
import unittest

from helpers import APP_DIR, FAKE_ENGINE


class CliTests(unittest.TestCase):
    def test_version(self):
        result = subprocess.run(
            [sys.executable, "-m", "strata_dsv41_service", "--version"],
            cwd=str(APP_DIR), capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("strata-dsv41-service 0.1.0", result.stdout)

    def test_print_engine_command(self):
        result = subprocess.run(
            [sys.executable, "-m", "strata_dsv41_service",
             "--model", str(FAKE_ENGINE), "--exe", sys.executable,
             "--max-context", "16384", "--parallel", "2",
             "--extra-engine-arg=--ssd-cache=16", "--print-engine-command"],
            cwd=str(APP_DIR), capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        line = result.stdout.strip()
        self.assertIn("--model", line)
        self.assertIn("--serve", line)
        self.assertIn("--parallel 2", line)
        self.assertIn("--max-context 16384", line)
        self.assertIn("--ssd-cache=16", line)
        self.assertIn("--dspark off", line)
        self.assertIn("--vision off", line)

    def test_missing_engine_reports_clean_error(self):
        result = subprocess.run(
            [sys.executable, "-m", "strata_dsv41_service",
             "--model", str(FAKE_ENGINE), "--exe", str(APP_DIR / "missing.exe"), "--check"],
            cwd=str(APP_DIR), capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("engine executable not found", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

if __name__ == "__main__":
    unittest.main()
