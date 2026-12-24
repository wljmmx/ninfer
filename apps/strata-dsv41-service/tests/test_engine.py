from __future__ import annotations

import sys
import time
import unittest

from helpers import FAKE_ENGINE, comma_ids, test_config

from strata_dsv41_service.engine import EngineSupervisor, GenerationParams
from strata_dsv41_service.errors import EngineUnavailable


def make_engine(parallel=1, reply="abc", extra_args=None, **config_overrides):
    config = test_config(parallel=parallel, **config_overrides)
    argv = [
        sys.executable, str(FAKE_ENGINE), "--serve", "--parallel", str(parallel),
        "--reply-ids", comma_ids(reply),
    ] + list(extra_args or [])
    return EngineSupervisor(config, argv)


def drain(generation, timeout=5.0):
    tokens = []
    done = None
    error = None
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        event = generation.next_event(timeout=0.25)
        if event is None:
            continue
        if event.kind == "token":
            tokens.append(event.token)
        elif event.kind == "done":
            done = event.done
            break
        elif event.kind in ("error", "engine_error"):
            error = event
            break
    return tokens, done, error


class EngineSupervisorTests(unittest.TestCase):
    def test_single_mode_ready_and_generation(self):
        engine = make_engine()
        try:
            engine.start()
            self.assertTrue(engine.wait_until_ready(5.0))
            self.assertTrue(engine.ready)
            self.assertEqual(engine.state, "ready")
            self.assertEqual(engine.max_context, 32768)
            self.assertFalse(engine.multi)
            self.assertEqual(engine.capacity, 1)
            generation = engine.submit(
                [1, 2, 3], GenerationParams(max_new=8, temperature=1.0, top_p=1.0)
            )
            try:
                tokens, done, error = drain(generation)
            finally:
                generation.release()
            self.assertIsNone(error)
            self.assertEqual(tokens, [97, 98, 99])
            self.assertEqual(done.generated, 3)
            self.assertEqual(done.prompt, 3)
            self.assertEqual(done.finish, "length")
            # a second request works after the first releases its permit
            generation = engine.submit([4], GenerationParams(max_new=4))
            try:
                tokens, done, _ = drain(generation)
            finally:
                generation.release()
            self.assertEqual(tokens, [97, 98, 99])
        finally:
            engine.stop(timeout=2.0)
        self.assertEqual(engine.state, "stopped")
        self.assertFalse(engine.ready)
        self.assertIsNone(engine.snapshot()["pid"])

    def test_multi_mode_routes_rids_concurrently(self):
        engine = make_engine(parallel=2, reply="abcd", extra_args=["--delay-ms", "15"])
        try:
            engine.start()
            self.assertTrue(engine.wait_until_ready(5.0), engine.snapshot())
            self.assertTrue(engine.multi)
            self.assertEqual(engine.capacity, 2)
            first = engine.submit([1, 2], GenerationParams(max_new=4))
            second = engine.submit([3, 4, 5], GenerationParams(max_new=4))
            self.assertNotEqual(first.rid, second.rid)
            try:
                t1, d1, e1 = drain(first)
                t2, d2, e2 = drain(second)
            finally:
                first.release()
                second.release()
            self.assertIsNone(e1)
            self.assertIsNone(e2)
            self.assertEqual(t1, [97, 98, 99, 100])
            self.assertEqual(t2, [97, 98, 99, 100])
            self.assertEqual(d1.rid, first.rid)
            self.assertEqual(d2.rid, second.rid)
            self.assertEqual(d1.prompt, 2)
            self.assertEqual(d2.prompt, 3)
        finally:
            engine.stop(timeout=2.0)

    def test_cancel_one_rid_leaves_other_running(self):
        engine = make_engine(parallel=2, reply="abcdef", extra_args=["--delay-ms", "30"])
        try:
            engine.start()
            self.assertTrue(engine.wait_until_ready(5.0), engine.snapshot())
            first = engine.submit([1], GenerationParams(max_new=6))
            second = engine.submit([2], GenerationParams(max_new=6))
            try:
                # wait for at least one token from the first request, then cancel it
                first_token = first.next_event(timeout=5.0)
                self.assertIsNotNone(first_token)
                self.assertEqual(first_token.kind, "token")
                first.cancel()
                t1, d1, e1 = drain(first)
                t2, d2, e2 = drain(second)
            finally:
                first.release()
                second.release()
            self.assertIsNone(e1)
            self.assertIsNone(e2)
            self.assertEqual(d1.finish, "cancel")
            self.assertLess(len(t1), 6)
            self.assertEqual(d2.finish, "length")
            self.assertEqual(t2, list(b"abcdef"))
        finally:
            engine.stop(timeout=2.0)

    def test_single_mode_cancel_then_next_request(self):
        engine = make_engine(reply="abcdef", extra_args=["--delay-ms", "30"])
        try:
            engine.start()
            self.assertTrue(engine.wait_until_ready(5.0))
            generation = engine.submit([1], GenerationParams(max_new=6))
            try:
                self.assertIsNotNone(generation.next_event(timeout=5.0))
                generation.cancel()
                _tokens, done, error = drain(generation)
            finally:
                generation.release()
            self.assertIsNone(error)
            self.assertEqual(done.finish, "cancel")
            generation = engine.submit([2], GenerationParams(max_new=6))
            try:
                tokens, done, error = drain(generation)
            finally:
                generation.release()
            self.assertIsNone(error)
            self.assertEqual(done.finish, "length")
            self.assertEqual(tokens, list(b"abcdef"))
        finally:
            engine.stop(timeout=2.0)

    def test_restart_after_exit_and_recovery(self):
        engine = make_engine(reply="ab", extra_args=["--exit-after-requests", "1"],
                             restart=True, restart_backoff=0.05, restart_backoff_max=0.2)
        try:
            engine.start()
            self.assertTrue(engine.wait_until_ready(5.0))
            generation = engine.submit([1], GenerationParams(max_new=2))
            try:
                tokens, done, error = drain(generation)
            finally:
                generation.release()
            self.assertIsNone(error)
            self.assertEqual(tokens, list(b"ab"))
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                snap = engine.snapshot()
                if snap["restarts"] >= 1 and snap["ready"]:
                    break
                time.sleep(0.05)
            snap = engine.snapshot()
            self.assertGreaterEqual(snap["restarts"], 1, snap)
            self.assertTrue(snap["ready"], snap)
            generation = engine.submit([2], GenerationParams(max_new=2))
            try:
                tokens, done, error = drain(generation)
            finally:
                generation.release()
            self.assertIsNone(error)
            self.assertEqual(tokens, list(b"ab"))
        finally:
            engine.stop(timeout=2.0)

    def test_startup_failure_without_restart_is_unavailable(self):
        engine = make_engine(extra_args=["--crash-before-ready"], restart=False, startup_timeout=2.0)
        try:
            engine.start()
            self.assertFalse(engine.wait_until_ready(3.0))
            self.assertEqual(engine.state, "failed")
            with self.assertRaises(EngineUnavailable):
                engine.submit([1], GenerationParams(max_new=1))
        finally:
            engine.stop(timeout=2.0)

    def test_startup_timeout_kills_hung_engine(self):
        engine = make_engine(extra_args=["--hang-before-ready"], restart=False, startup_timeout=0.3)
        try:
            engine.start()
            start = time.monotonic()
            self.assertFalse(engine.wait_until_ready(3.0))
            self.assertLess(time.monotonic() - start, 2.5)
            self.assertEqual(engine.state, "failed")
        finally:
            engine.stop(timeout=1.0)

    def test_waiting_request_can_be_cancelled(self):
        engine = make_engine(parallel=2, reply="abc", extra_args=["--delay-ms", "40"])
        try:
            engine.start()
            self.assertTrue(engine.wait_until_ready(5.0), engine.snapshot())
            first = engine.submit([1], GenerationParams(max_new=3))
            second = engine.submit([2], GenerationParams(max_new=3))
            third_events = {"called": 0}

            def cancel_check():
                third_events["called"] += 1
                return True

            # capacity 2 is full; the third submission must see the cancel
            # predicate while waiting rather than reaching the engine.
            with self.assertRaises(Exception) as raised:
                engine.submit([3], GenerationParams(max_new=3), cancel_check=cancel_check)
            from strata_dsv41_service.errors import RequestCancelled
            self.assertIsInstance(raised.exception, RequestCancelled)
            self.assertGreaterEqual(third_events["called"], 1)
            try:
                drain(first)
                drain(second)
            finally:
                first.release()
                second.release()
        finally:
            engine.stop(timeout=2.0)

    def test_queue_timeout_returns_503_class_error_and_recovers(self):
        engine = make_engine(parallel=1, reply="abc", extra_args=["--delay-ms", "120"],
                             queue_timeout=0.25, max_queued=4)
        try:
            engine.start()
            self.assertTrue(engine.wait_until_ready(5.0), engine.snapshot())
            first = engine.submit([1], GenerationParams(max_new=3))
            try:
                start = time.monotonic()
                with self.assertRaises(EngineUnavailable) as raised:
                    engine.submit([2], GenerationParams(max_new=1))
                self.assertIn("timed out", str(raised.exception))
                self.assertGreaterEqual(time.monotonic() - start, 0.15)
                self.assertEqual(engine.waiting, 0)
                _tokens, done, error = drain(first)
                self.assertIsNone(error)
                self.assertEqual(done.finish, "length")
            finally:
                first.release()
            generation = engine.submit([3], GenerationParams(max_new=1))
            try:
                tokens, _done, error = drain(generation)
            finally:
                generation.release()
            self.assertIsNone(error)
            self.assertEqual(tokens, [97, 98, 99])
        finally:
            engine.stop(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
