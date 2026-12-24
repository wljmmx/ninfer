from __future__ import annotations

import unittest

from strata_dsv41_service.protocol import parse_line, parse_ready, parse_stat


class ProtocolTests(unittest.TestCase):
    def test_ready_single_and_multi(self):
        single = parse_ready("READY 32768 stop")
        self.assertIsNotNone(single)
        self.assertEqual(single.max_context, 32768)
        self.assertEqual(single.multi, 1)
        multi = parse_ready("READY 262144 stop multi=4")
        self.assertEqual(multi.max_context, 262144)
        self.assertEqual(multi.multi, 4)
        self.assertIsNone(parse_ready("INFO READY 1 stop"))

    def test_token_routing_single_and_multi(self):
        e = parse_line("T 19923", multi=False)
        self.assertEqual((e.kind, e.rid, e.token), ("token", None, 19923))
        e = parse_line("T 7 19923", multi=True)
        self.assertEqual((e.kind, e.rid, e.token), ("token", 7, 19923))
        self.assertIsNone(parse_line("STAT tok_s=1.0", multi=False))
        self.assertIsNone(parse_line("PP 0 5 2.0 1.0 0", multi=False))

    def test_done_single_and_multi(self):
        e = parse_line("DONE 48 11 1886.9 3476.6 stop 3 5 2 0 0", multi=False)
        self.assertEqual(e.kind, "done")
        d = e.done
        self.assertIsNone(d.rid)
        self.assertEqual((d.generated, d.prompt, d.finish), (48, 11, "stop"))
        self.assertAlmostEqual(d.prompt_ms, 1886.9)
        self.assertAlmostEqual(d.decode_ms, 3476.6)
        self.assertEqual((d.drafts_accepted, d.drafts_offered, d.reused), (3, 5, 2))

        e = parse_line("DONE 7 48 11 1886.9 3476.6 stop 3 5 2 0 0", multi=True)
        self.assertEqual(e.done.rid, 7)
        self.assertEqual(e.done.generated, 48)
        self.assertEqual(e.done.extra, ["0", "0"])

        # a future DONE with more trailing counters still parses
        e = parse_line("DONE 1 2 3.0 4.0 length 0 0 0 0 0 99", multi=False)
        self.assertEqual(e.done.generated, 1)
        self.assertEqual(e.done.extra[-1], "99")

    def test_err_routing_and_termination_contract(self):
        e = parse_line("ERR the prompt (10 tokens) and max_new 20 are more than the context 8", multi=False)
        self.assertEqual((e.kind, e.rid), ("error", None))
        self.assertIn("more than the context", e.message)
        e = parse_line("ERR 12 this engine runs several conversations: GEN needs rid=<id>", multi=True)
        self.assertEqual((e.kind, e.rid), ("error", 12))
        e = parse_line("ERR fatal GPU error: an illegal memory access was encountered", multi=False)
        self.assertEqual(e.kind, "engine_error")
        e = parse_line("ERR fatal GPU error: an illegal memory access was encountered", multi=True)
        # global multi error: no numeric rid, treated as broadcast by the supervisor
        self.assertEqual((e.kind, e.rid), ("error", None))

    def test_stat(self):
        stat = parse_stat("STAT tok_s=13.5 ms_tok=74.07 vram_hit=0.5 active=2")
        self.assertEqual(stat["tok_s"], "13.5")
        self.assertEqual(stat["active"], "2")
        self.assertIsNone(parse_stat("T 1"))


if __name__ == "__main__":
    unittest.main()
