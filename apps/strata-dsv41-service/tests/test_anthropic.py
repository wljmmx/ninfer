from __future__ import annotations

import json
import unittest

from helpers import ServiceHarness

MODEL = "test-model"
TOOLS = [{
    "name": "get_weather",
    "description": "Get the weather by city",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}]


def anth_body(**extra):
    body = {
        "model": MODEL,
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}],
    }
    body.update(extra)
    return body


def make_harness(reply="hello"):
    # The fake engine's protocol DONE finish="stop" maps to Anthropic end_turn.
    return ServiceHarness(reply=reply, engine_args=["--finish", "stop"])


def sse_events(raw: bytes):
    """[(event_name, payload_dict), ...] for Anthropic SSE (event+data lines)."""
    events = []
    name = None
    for line in raw.decode("utf-8").splitlines():
        if line.startswith("event: "):
            name = line[len("event: "):]
        elif line.startswith("data: "):
            try:
                payload = json.loads(line[len("data: "):])
            except ValueError:
                payload = {"unparsed": line[len("data: "):]}
            events.append((name, payload))
            name = None
        elif line == "":
            pass
    return events


class AnthropicTests(unittest.TestCase):
    def test_nonstream_text_thinking_disabled(self):
        with make_harness("hello") as harness:
            status, headers, payload, raw = harness.json(
                "POST", "/v1/messages", anth_body(thinking={"type": "disabled"})
            )
            self.assertEqual(status, 200, raw)
            self.assertEqual(payload["type"], "message")
            self.assertEqual(payload["role"], "assistant")
            self.assertEqual(payload["model"], MODEL)
            self.assertEqual(payload["content"][0], {"type": "text", "text": "hello"})
            self.assertEqual(payload["stop_reason"], "end_turn")
            self.assertEqual(payload["usage"]["input_tokens"], 4)  # FakeTemplate's "P:hi"
            self.assertEqual(payload["usage"]["output_tokens"], 5)
            lower_headers = {k.lower(): v for k, v in headers.items()}
            self.assertIn("request-id", lower_headers)
            self.assertTrue(lower_headers["request-id"].startswith("req_"))

    def test_nonstream_thinking_on(self):
        with make_harness("reason</think>answer") as harness:
            status, _, payload, raw = harness.json("POST", "/v1/messages", anth_body(max_tokens=16))
            self.assertEqual(status, 200, raw)
            self.assertEqual(payload["content"][0]["type"], "thinking")
            self.assertEqual(payload["content"][0]["thinking"], "reason")
            self.assertEqual(payload["content"][1], {"type": "text", "text": "answer"})
            self.assertEqual(payload["stop_reason"], "end_turn")

    def test_nonstream_tool_use(self):
        reply = (
            "<｜DSML｜ calls>"
            '<｜DSML｜ invoke name="get_weather">'
            '<｜DSML｜ parameter name="city" string="true">Paris</｜DSML｜ parameter>'
            "</｜DSML｜ invoke>"
            "</｜DSML｜ calls>"
        )
        with make_harness(reply) as harness:
            body = anth_body(thinking={"type": "disabled"}, tools=TOOLS)
            status, _, payload, raw = harness.json("POST", "/v1/messages", body)
            self.assertEqual(status, 200, raw)
            blocks = payload["content"]
            tool = next(b for b in blocks if b["type"] == "tool_use")
            self.assertEqual(tool["name"], "get_weather")
            self.assertEqual(tool["input"], {"city": "Paris"})
            self.assertTrue(tool["id"].startswith("call_"))
            self.assertEqual(payload["stop_reason"], "tool_use")

    def test_tool_history_roundtrip(self):
        messages = [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "need a tool"},
                {"type": "tool_use", "id": "toolu_1", "name": "get_weather",
                 "input": {"city": "Paris"}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "sunny"},
                {"type": "text", "text": "So what is it?"},
            ]},
        ]
        with make_harness("sunny") as harness:
            status, _, payload, raw = harness.json(
                "POST", "/v1/messages",
                anth_body(messages=messages, tools=TOOLS, thinking={"type": "disabled"}),
            )
            self.assertEqual(status, 200, raw)
            self.assertEqual(payload["content"][0]["text"], "sunny")
            # The request was admitted and the tool history reached the template.
            self.assertEqual(payload["stop_reason"], "end_turn")

    def test_stream_text_events(self):
        with make_harness("abc") as harness:
            status, headers, raw = harness.request(
                "POST", "/v1/messages",
                anth_body(stream=True, thinking={"type": "disabled"}),
            )
            self.assertEqual(status, 200)
            self.assertIn("text/event-stream", headers.get("Content-Type", ""))
            self.assertIn("request-id", {k.lower() for k in headers})
            events = sse_events(raw)
            names = [name for name, _ in events]
            self.assertEqual(names[0], "message_start")
            self.assertEqual(names[-1], "message_stop")
            self.assertIn("message_delta", names)
            deltas = [p["delta"]["text"] for n, p in events if n == "content_block_delta"
                      and p["delta"].get("type") == "text_delta"]
            self.assertEqual("".join(deltas), "abc")
            starts = [p["content_block"] for n, p in events if n == "content_block_start"]
            self.assertEqual(starts[0]["type"], "text")
            delta_event = next(p for n, p in events if n == "message_delta")
            self.assertEqual(delta_event["delta"]["stop_reason"], "end_turn")
            self.assertEqual(delta_event["usage"]["output_tokens"], 3)
            self.assertNotIn(b"[DONE]", raw)

    def test_stream_thinking_events(self):
        with make_harness("reason</think>answer") as harness:
            status, _, raw = harness.request(
                "POST", "/v1/messages", anth_body(stream=True)
            )
            self.assertEqual(status, 200)
            events = sse_events(raw)
            starts = [p["content_block"] for n, p in events if n == "content_block_start"]
            self.assertEqual([b["type"] for b in starts], ["thinking", "text"])
            thought = "".join(p["delta"]["thinking"] for n, p in events
                              if n == "content_block_delta"
                              and p["delta"].get("type") == "thinking_delta")
            text = "".join(p["delta"]["text"] for n, p in events
                           if n == "content_block_delta"
                           and p["delta"].get("type") == "text_delta")
            self.assertEqual(thought, "reason")
            self.assertEqual(text, "answer")

    def test_stream_tool_events(self):
        reply = (
            "<｜DSML｜ calls>"
            '<｜DSML｜ invoke name="get_weather">'
            '<｜DSML｜ parameter name="city" string="true">Paris</｜DSML｜ parameter>'
            "</｜DSML｜ invoke>"
            "</｜DSML｜ calls>"
        )
        with make_harness(reply) as harness:
            status, _, raw = harness.request(
                "POST", "/v1/messages",
                anth_body(stream=True, thinking={"type": "disabled"}, tools=TOOLS),
            )
            self.assertEqual(status, 200)
            events = sse_events(raw)
            starts = [p["content_block"] for n, p in events if n == "content_block_start"]
            tool = next(b for b in starts if b["type"] == "tool_use")
            self.assertEqual(tool["name"], "get_weather")
            self.assertEqual(tool["input"], {})
            partial = "".join(p["delta"]["partial_json"] for n, p in events
                              if n == "content_block_delta"
                              and p["delta"].get("type") == "input_json_delta")
            self.assertEqual(json.loads(partial), {"city": "Paris"})
            md = next(p for n, p in events if n == "message_delta")
            self.assertEqual(md["delta"]["stop_reason"], "tool_use")

    def test_count_tokens(self):
        with make_harness() as harness:
            status, headers, payload, raw = harness.json(
                "POST", "/v1/messages/count_tokens",
                {"model": MODEL, "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(status, 200, raw)
            self.assertEqual(payload, {"input_tokens": 4})  # FakeTemplate's "P:hi"
            self.assertIn("request-id", {k.lower() for k in headers})

    def test_anthropic_error_shapes(self):
        with make_harness() as harness:
            status, headers, payload, raw = harness.json(
                "POST", "/v1/messages",
                {"model": MODEL, "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(status, 400, raw)
            self.assertEqual(payload["type"], "error")
            self.assertEqual(payload["error"]["type"], "invalid_request_error")
            self.assertIn("max_tokens", payload["error"]["message"])
            self.assertIn("request-id", {k.lower() for k in headers})

            status, _, payload, _ = harness.json(
                "POST", "/v1/messages",
                anth_body(model="nope", thinking={"type": "disabled"}),
            )
            self.assertEqual(status, 404)
            self.assertEqual(payload["error"]["type"], "not_found_error")

            status, _, payload, _ = harness.json(
                "POST", "/v1/messages",
                anth_body(messages=[{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
                ]}]),
            )
            self.assertEqual(status, 400)
            self.assertEqual(payload["type"], "error")
            self.assertEqual(payload["error"]["type"], "invalid_request_error")


if __name__ == "__main__":
    unittest.main()
