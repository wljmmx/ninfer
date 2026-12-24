from __future__ import annotations

import subprocess
import sys
import unittest

from strata_dsv41_service import winjob


@unittest.skipUnless(sys.platform == "win32", "Windows Job Objects only")
class WinJobTests(unittest.TestCase):
    def test_kill_on_close_job_kills_child(self):
        job = winjob.create_job()
        if job is None:
            self.skipTest("CreateJobObjectW is unavailable in this environment")
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        try:
            handle = getattr(proc, "_handle", None)
            if not winjob.assign_process(job, handle):
                proc.kill()
                proc.wait(timeout=10)
                winjob.close_job(job)
                self.skipTest("AssignProcessToJobObject refused (nested-job policy?)")
            # Closing the last job handle with KILL_ON_JOB_CLOSE terminates the
            # child.  This is the path used if the service process dies hard.
            winjob.close_job(job)
            try:
                rc = proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
                self.fail("child survived closing a kill-on-close job")
            # Windows may report 0 for a job-terminated child; the property
            # being tested is that the 120 s sleeper ends promptly.
            self.assertIsNotNone(rc)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)


if __name__ == "__main__":
    unittest.main()
