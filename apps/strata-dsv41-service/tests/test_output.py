from __future__ import annotations

import unittest

from strata_dsv41_service.output import (
    IncrementalUTF8,
    OutputDecoder,
    StopMatcher,
    parse_dsml_calls,
)


def decode_tokens(decoder: OutputDecoder, pieces: list[bytes], finish: str = "length"):
    deltas: list[tuple[str, str]] = []
    calls = []
    decoder._on_delta = lambda kind, text: deltas.append((kind, text))
    decoder._on_tool_calls = lambda cs: calls.extend(cs)
    for piece in pieces:
        decoder.feed_token_bytes(piece)
    reason = decoder.finish(finish)
    return deltas, calls, reason


class IncrementalUtf8Tests(unittest.TestCase):
    def test_split_multibyte_character(self):
        data = "你好".encode("utf-8")
        dec = IncrementalUTF8()
        out = "".join(dec.feed(bytes([b])) for b in data) + dec.finish()
        self.assertEqual(out, "你好")

    def test_stop_matcher_holds_possible_prefix(self):
        m = StopMatcher(["END", "STOP"])
        out = m.feed("hello EN")
        self.assertEqual(out, "hello ")
        out += m.feed("D tail")
        self.assertEqual(out, "hello ")
        self.assertTrue(m.matched)
        self.assertEqual(m.feed("more"), "")
        self.assertEqual(m.flush(), "")

    def test_stop_matcher_no_match_flushes(self):
        m = StopMatcher(["XYZ"])
        self.assertEqual(m.feed("abcX"), "abc")
        self.assertEqual(m.flush(), "X")


class DecoderTests(unittest.TestCase):
    def test_think_split_and_content(self):
        deltas, calls, finish = decode_tokens(
            OutputDecoder(thinking=True, tools_enabled=False), [b"rea", b"son</thi", b"nk>answer"]
        )
        self.assertEqual("".join(t for k, t in deltas if k == "reasoning"), "reason")
        self.assertEqual("".join(t for k, t in deltas if k == "content"), "answer")
        self.assertEqual(calls, [])
        self.assertEqual(finish, "length")

    def test_length_finish(self):
        deltas, calls, finish = decode_tokens(
            OutputDecoder(thinking=False, tools_enabled=False), [b"abc"], finish="length"
        )
        self.assertEqual("".join(t for k, t in deltas if k == "content"), "abc")
        self.assertEqual(finish, "length")

    def test_eos_marker_not_special_here(self):
        # The server skips EOS ids before feeding bytes; the decoder handles any bytes.
        deltas, _, _ = decode_tokens(OutputDecoder(thinking=False, tools_enabled=False), [b"hi"])
        self.assertEqual("".join(t for k, t in deltas if k == "content"), "hi")

    def test_stop_sequence_across_tokens_sets_stop_finish(self):
        deltas, _, finish = decode_tokens(
            OutputDecoder(thinking=False, tools_enabled=False, stop_strings=["STOP"]),
            [b"hello ST", b"OP world"], finish="length",
        )
        self.assertEqual("".join(t for k, t in deltas if k == "content"), "hello ")
        self.assertEqual(finish, "stop")

    def test_thinking_tail_emitted_as_reasoning_at_finish(self):
        deltas, _, finish = decode_tokens(
            OutputDecoder(thinking=True, tools_enabled=False), [b"half thought"], finish="length"
        )
        self.assertEqual("".join(t for k, t in deltas if k == "reasoning"), "half thought")
        self.assertEqual("".join(t for k, t in deltas if k == "content"), "")

    def test_tool_call_parsing_non_streaming(self):
        text = (
            "reason</think>Let me check.\n"
            "<｜DSML｜ calls>\n"
            '<｜DSML｜ invoke name="get_weather">\n'
            '<｜DSML｜ parameter name="city" string="true">Paris</｜DSML｜ parameter>\n'
            '<｜DSML｜ parameter name="days" string="false">3</｜DSML｜ parameter>\n'
            '<｜DSML｜ parameter name="opts" string="false">{"a": [1, 2]}</｜DSML｜ parameter>\n'
            "</｜DSML｜ invoke>\n"
            "<｜DSML｜ invoke name=\"other\">\n"
            '<｜DSML｜ parameter name="x" string="true">text</｜DSML｜ parameter>\n'
            "</｜DSML｜ invoke>\n"
            "</｜DSML｜ calls>"
        )
        decoder = OutputDecoder(thinking=True, tools_enabled=True)
        deltas, calls = [], []
        decoder._on_delta = lambda kind, t: deltas.append((kind, t))
        decoder._on_tool_calls = lambda cs: calls.extend(cs)
        decoder.feed_token_bytes(text.encode("utf-8"))
        finish = decoder.finish("stop")
        self.assertEqual(finish, "tool_calls")
        content = "".join(t for k, t in deltas if k == "content")
        self.assertEqual(content, "Let me check.\n")
        self.assertEqual([c.name for c in calls], ["get_weather", "other"])
        self.assertEqual(calls[0].arguments, {"city": "Paris", "days": 3, "opts": {"a": [1, 2]}})
        self.assertEqual(calls[1].arguments, {"x": "text"})
        self.assertTrue(calls[0].id.startswith("call_"))
        self.assertNotEqual(calls[0].id, calls[1].id)

    def test_tool_markup_split_across_feed_is_held_but_not_lost(self):
        decoder = OutputDecoder(thinking=False, tools_enabled=True)
        deltas, calls = [], []
        decoder._on_delta = lambda kind, t: deltas.append((kind, t))
        decoder._on_tool_calls = lambda cs: calls.extend(cs)
        chunks = [
            "before <",
            "｜DSML",
            "｜ calls>\n" + '<｜DSML｜ invoke name="f">\n' +
            '<｜DSML｜ parameter name="a" string="true">v</｜DSML｜ parameter>\n' +
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>",
            " after",
        ]
        for c in chunks:
            decoder.feed_token_bytes(c.encode("utf-8"))
        finish = decoder.finish("stop")
        self.assertEqual(finish, "tool_calls")
        self.assertEqual([c.name for c in calls], ["f"])
        self.assertEqual(calls[0].arguments, {"a": "v"})
        self.assertEqual("".join(t for k, t in deltas if k == "content"), "before  after")

    def test_plain_lt_and_dsml_looking_text_pass_through(self):
        decoder = OutputDecoder(thinking=False, tools_enabled=True)
        deltas, calls = [], []
        decoder._on_delta = lambda kind, t: deltas.append((kind, t))
        decoder._on_tool_calls = lambda cs: calls.extend(cs)
        decoder.feed_token_bytes("a < b and <｜DSML｜ not_calls> z".encode("utf-8"))
        finish = decoder.finish("stop")
        self.assertEqual(finish, "stop")
        self.assertEqual(calls, [])
        self.assertEqual("".join(t for k, t in deltas if k == "content"),
                         "a < b and <｜DSML｜ not_calls> z")

    def test_parse_dsml_no_calls_leaves_text_untouched(self):
        content, calls = parse_dsml_calls("plain text\nwith newline")
        self.assertEqual(content, "plain text\nwith newline")
        self.assertEqual(calls, [])

    def test_cancel_finish(self):
        deltas, _, finish = decode_tokens(
            OutputDecoder(thinking=False, tools_enabled=False), [b"x"], finish="cancel"
        )
        self.assertEqual(finish, "cancelled")


if __name__ == "__main__":
    unittest.main()
