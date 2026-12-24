from __future__ import annotations

import http.client
import json
import socket
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from helpers import ServiceHarness, data_payloads, json_payloads

MODEL = "test-model"


def chat_body(text="hi", **extra):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": 16,
    }
    body.update(extra)
    return body


def no_thinking(**extra):
    return {"chat_template_kwargs": {"enable_thinking": False}, **extra}


class HealthAndDiscoveryTests(unittest.TestCase):
    def test_health_models_and_metrics(self):
        with ServiceHarness(extra_config={"api_key": "sekret"}) as harness:
            status, headers, payload, _ = harness.json("GET", "/health")
            self.assertEqual(status, 200)
            self.assertEqual(payload["status"], "ok")
            self.assertTrue(payload["engine"]["ready"])
            self.assertEqual(payload["max_context"], 32768)
            # /health is unauthenticated, even when an API key is configured
            self.assertEqual(payload["model"], MODEL)

            status, _, payload, _ = harness.json("GET", "/v1/models")
            self.assertEqual(status, 401)
            self.assertEqual(payload["error"]["code"], "invalid_api_key")

            auth = {"Authorization": "Bearer sekret"}
            status, headers, payload, _ = harness.json("GET", "/v1/models", headers=auth)
            self.assertEqual(status, 200)
            self.assertIn("x-request-id", {k.lower() for k in headers})
            self.assertEqual(payload["object"], "list")
            model = payload["data"][0]
            self.assertEqual(model["id"], MODEL)
            self.assertEqual(model["object"], "model")
            self.assertEqual(model["max_model_len"], 32768)
            self.assertEqual(model["owned_by"], "strata-dsv41")

            status, _, payload, _ = harness.json("GET", f"/v1/models/{MODEL}", headers=auth)
            self.assertEqual(status, 200)
            self.assertEqual(payload["id"], MODEL)
            status, _, payload, _ = harness.json("GET", "/v1/models/other", headers=auth)
            self.assertEqual(status, 404)
            self.assertEqual(payload["error"]["code"], "model_not_found")

            status, headers, payload, _ = harness.json("GET", "/metrics")
            self.assertEqual(status, 401)
            status, headers, payload, raw = harness.json("GET", "/metrics", headers=auth)
            self.assertEqual(status, 200)
            self.assertIn("text/plain", headers["Content-Type"])
            text = raw.decode("utf-8")
            self.assertIn("strata_dsv41_engine_ready 1", text)
            self.assertIn("strata_dsv41_requests_total", text)
            self.assertIn('strata_dsv41_service_info{version="0.1.0"} 1', text)

    def test_not_ready_health_503_and_generation_503(self):
        harness = ServiceHarness(engine_args=["--ready-delay-ms", "400"])
        try:
            harness.start(wait_ready=False)
            # wait until the HTTP server is up
            deadline = time.monotonic() + 3
            payload = None
            while time.monotonic() < deadline:
                try:
                    status, _, payload, _ = harness.json("GET", "/health")
                    break
                except OSError:
                    time.sleep(0.05)
            self.assertIsNotNone(payload)
            self.assertEqual(status, 503)
            self.assertEqual(payload["status"], "unavailable")
            status, headers, payload, _ = harness.json(
                "POST", "/v1/chat/completions", chat_body(), headers={"Content-Type": "application/json"}
            )
            self.assertEqual(status, 503)
            self.assertEqual(payload["error"]["code"], "model_not_ready")
            self.assertTrue(harness.engine.wait_until_ready(5.0), harness.engine.snapshot())
            status, _, payload, _ = harness.json(
                "POST", "/v1/chat/completions", chat_body(**no_thinking()), headers={"Content-Type": "application/json"}
            )
            self.assertEqual(status, 200, payload)
        finally:
            harness.stop()


class OpenAIRequestTests(unittest.TestCase):
    def test_completions_non_streaming(self):
        with ServiceHarness(reply="hello world") as harness:
            status, headers, payload, raw = harness.json(
                "POST", "/v1/completions",
                {"model": MODEL, "prompt": "hi", "max_tokens": 16},
            )
            self.assertEqual(status, 200, raw)
            self.assertEqual(payload["object"], "text_completion")
            self.assertEqual(payload["model"], MODEL)
            self.assertEqual(payload["choices"][0]["text"], "hello world")
            self.assertEqual(payload["choices"][0]["finish_reason"], "length")
            self.assertEqual(payload["usage"]["prompt_tokens"], 2)
            self.assertEqual(payload["usage"]["completion_tokens"], 11)
            self.assertEqual(payload["usage"]["total_tokens"], 13)
            self.assertEqual(payload["timings"]["predicted_n"], 11)
            self.assertIn("x-request-id", {k.lower() for k in headers})

    def test_chat_non_streaming_thinking_off(self):
        with ServiceHarness(reply="hello") as harness:
            status, _, payload, raw = harness.json(
                "POST", "/v1/chat/completions", chat_body(**no_thinking())
            )
            self.assertEqual(status, 200, raw)
            self.assertEqual(payload["object"], "chat.completion")
            choice = payload["choices"][0]
            self.assertEqual(choice["finish_reason"], "length")
            self.assertEqual(choice["message"]["role"], "assistant")
            self.assertEqual(choice["message"]["content"], "hello")
            self.assertNotIn("reasoning_content", choice["message"])
            self.assertEqual(payload["usage"]["prompt_tokens"], 4)  # b"P:hi"
            self.assertEqual(payload["usage"]["completion_tokens"], 5)

    def test_chat_non_streaming_thinking_split(self):
        with ServiceHarness(reply="thinking...\n</think>the answer") as harness:
            status, _, payload, raw = harness.json("POST", "/v1/chat/completions", chat_body())
            self.assertEqual(status, 200, raw)
            message = payload["choices"][0]["message"]
            self.assertEqual(message["content"], "the answer")
            self.assertEqual(message["reasoning_content"], "thinking...\n")

    def test_chat_streaming_and_done_contract(self):
        with ServiceHarness(reply="abc") as harness:
            status, headers, lines = harness.stream(
                "/v1/chat/completions", chat_body(stream=True, **no_thinking())
            )
            self.assertEqual(status, 200)
            self.assertIn("text/event-stream", headers["Content-Type"])
            self.assertIn("x-request-id", {k.lower() for k in headers})
            self.assertEqual(lines[-1], "data: [DONE]")
            payloads = json_payloads(lines)
            self.assertEqual(payloads[0]["choices"][0]["delta"], {"role": "assistant", "content": ""})
            content = "".join(
                p["choices"][0]["delta"].get("content", "")
                for p in payloads[1:-1]
                if p.get("choices")
            )
            self.assertEqual(content, "abc")
            final = payloads[-1]
            self.assertEqual(final["choices"][0]["finish_reason"], "length")
            self.assertIn("timings", final)
            self.assertNotIn("usage", final)
            self.assertTrue(all(p["object"] == "chat.completion.chunk" for p in payloads))

    def test_chat_streaming_include_usage(self):
        with ServiceHarness(reply="abcd") as harness:
            status, _, lines = harness.stream(
                "/v1/chat/completions",
                chat_body(stream=True, stream_options={"include_usage": True}, **no_thinking()),
            )
            self.assertEqual(status, 200)
            payloads = json_payloads(lines)
            usage_chunks = [p for p in payloads if not p.get("choices")]
            self.assertEqual(len(usage_chunks), 1)
            self.assertEqual(usage_chunks[0]["usage"]["completion_tokens"], 4)
            self.assertEqual(usage_chunks[0]["usage"]["prompt_tokens"], 4)
            self.assertIn("timings", usage_chunks[0])
            finish = [p for p in payloads if p.get("choices") and p["choices"][0]["finish_reason"]]
            self.assertEqual(len(finish), 1)
            self.assertNotIn("timings", finish[0])
            self.assertEqual(lines[-1], "data: [DONE]")

    def test_chat_streaming_tool_calls_and_reasoning(self):
        reply = (
            "need a tool</think>Let me check.\n"
            "<｜DSML｜ calls>\n"
            '<｜DSML｜ invoke name="get_weather">\n'
            '<｜DSML｜ parameter name="city" string="true">Paris</｜DSML｜ parameter>\n'
            "</｜DSML｜ invoke>\n"
            "</｜DSML｜ calls>"
        )
        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather", "description": "weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }]
        with ServiceHarness(reply=reply) as harness:
            status, _, lines = harness.stream(
                "/v1/chat/completions",
                chat_body(stream=True, tools=tools),
                timeout=10,
            )
            self.assertEqual(status, 200)
            payloads = json_payloads(lines)
            reasoning = "".join(
                p["choices"][0]["delta"].get("reasoning_content", "")
                for p in payloads if p.get("choices")
            )
            self.assertEqual(reasoning, "need a tool")
            content = "".join(
                p["choices"][0]["delta"].get("content", "")
                for p in payloads if p.get("choices")
            )
            self.assertEqual(content, "Let me check.\n")
            calls = [
                item
                for p in payloads if p.get("choices")
                for item in p["choices"][0]["delta"].get("tool_calls", [])
            ]
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["index"], 0)
            self.assertEqual(calls[0]["type"], "function")
            self.assertEqual(calls[0]["function"]["name"], "get_weather")
            self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Paris"})
            finish = [p for p in payloads if p.get("choices") and p["choices"][0]["finish_reason"]]
            self.assertEqual(finish[-1]["choices"][0]["finish_reason"], "tool_calls")
            self.assertEqual(lines[-1], "data: [DONE]")

    def test_chat_non_streaming_tool_calls(self):
        reply = (
            "reason</think>"
            "<｜DSML｜ calls>"
            '<｜DSML｜ invoke name="get_weather">'
            '<｜DSML｜ parameter name="city" string="true">Paris</｜DSML｜ parameter>'
            '<｜DSML｜ parameter name="days" string="false">3</｜DSML｜ parameter>'
            "</｜DSML｜ invoke>"
            "</｜DSML｜ calls>"
        )
        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
        with ServiceHarness(reply=reply) as harness:
            status, _, payload, raw = harness.json(
                "POST", "/v1/chat/completions", chat_body(tools=tools)
            )
            self.assertEqual(status, 200, raw)
            choice = payload["choices"][0]
            self.assertEqual(choice["finish_reason"], "tool_calls")
            message = choice["message"]
            self.assertIsNone(message["content"])
            self.assertEqual(message["reasoning_content"], "reason")
            call = message["tool_calls"][0]
            self.assertEqual(call["type"], "function")
            self.assertEqual(call["function"]["name"], "get_weather")
            self.assertEqual(json.loads(call["function"]["arguments"]), {"city": "Paris", "days": 3})

    def test_stop_sequence_suppresses_text_and_sets_stop_finish(self):
        with ServiceHarness(reply="hello STOP world") as harness:
            status, _, payload, raw = harness.json(
                "POST", "/v1/chat/completions",
                chat_body(stop=["STOP"], **no_thinking()),
            )
            self.assertEqual(status, 200, raw)
            self.assertEqual(payload["choices"][0]["message"]["content"], "hello ")
            self.assertEqual(payload["choices"][0]["finish_reason"], "stop")


class OpenAIStreamingExtrasTests(unittest.TestCase):
    def test_completions_streaming(self):
        with ServiceHarness(reply="abc") as harness:
            status, _, lines = harness.stream(
                "/v1/completions",
                {"model": MODEL, "prompt": "hi", "max_tokens": 8, "stream": True},
            )
            self.assertEqual(status, 200)
            payloads = json_payloads(lines)
            self.assertEqual(payloads[0]["object"], "text_completion")
            text = "".join(p["choices"][0]["text"] for p in payloads if p.get("choices"))
            self.assertEqual(text, "abc")
            finish = [p for p in payloads if p.get("choices") and p["choices"][0]["finish_reason"]]
            self.assertEqual(finish[-1]["choices"][0]["finish_reason"], "length")
            self.assertEqual(lines[-1], "data: [DONE]")

    def test_sse_keepalive_during_silent_generation(self):
        harness = ServiceHarness(reply="abc", extra_config={"sse_keepalive": 0.05},
                                 engine_args=["--delay-ms", "200"])
        try:
            harness.start()
            status, _, lines = harness.stream(
                "/v1/chat/completions", chat_body(stream=True, **no_thinking()), timeout=10
            )
            self.assertEqual(status, 200)
            self.assertIn(": keep-alive", lines)
            self.assertEqual(lines[-1], "data: [DONE]")
        finally:
            harness.stop()


class ErrorPathTests(unittest.TestCase):
    def test_invalid_json_and_validation_errors(self):
        with ServiceHarness() as harness:
            conn = http.client.HTTPConnection(harness.host, harness.port, timeout=5)
            conn.request("POST", "/v1/chat/completions", body=b"{not-json",
                         headers={"Content-Type": "application/json"})
            response = conn.getresponse()
            payload = json.loads(response.read())
            conn.close()
            self.assertEqual(response.status, 400)
            self.assertEqual(payload["error"]["code"], "invalid_json")

            cases = [
                (chat_body(messages=[]), 400, "invalid_messages"),
                (chat_body(messages=[{"role": "bogus", "content": "x"}]), 400, "invalid_messages"),
                (chat_body(n=2), 400, "unsupported_parameter"),
                (chat_body(logprobs=True), 400, "unsupported_parameter"),
                (chat_body(logit_bias={"1": 2}), 400, "unsupported_parameter"),
                (chat_body(max_tokens=0, **no_thinking()), 400, "invalid_value"),
                (chat_body(max_tokens=40000, **no_thinking()), 400, "context_length_exceeded"),
                (chat_body(model="nope", **no_thinking()), 404, "model_not_found"),
                (chat_body(response_format={"type": "json_object"}), 400, "unsupported_parameter"),
                (chat_body(tool_choice="required", tools=[{"type": "function", "function": {"name": "x"}}]),
                 400, "unsupported_tool_choice"),
                (chat_body(parallel_tool_calls=False), 400, "unsupported_parameter"),
                (chat_body(messages=[{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
                ]}]), 400, "vision_not_supported"),
                (chat_body(messages=[{"role": "assistant", "content": "x",
                                       "tool_calls": [{"id": "a", "type": "function",
                                                        "function": {"name": "f", "arguments": "not-json"}}]}]),
                 400, "invalid_tool_arguments"),
                ({"model": MODEL, "messages": [{"role": "user", "content": "x"}],
                  "chat_template_kwargs": {"bogus": True}}, 400, "unsupported_parameter"),
                ({"model": MODEL, "messages": [{"role": "user", "content": "x"}],
                  "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "high"}},
                 400, "conflicting_template_option"),
            ]
            for body, expected_status, expected_code in cases:
                status, headers, payload, raw = harness.json("POST", "/v1/chat/completions", body)
                self.assertEqual(status, expected_status, (body, raw))
                self.assertEqual(payload["error"]["code"], expected_code, (body, payload))
                self.assertIn("x-request-id", {k.lower() for k in headers})

            status, _, payload, _ = harness.json("POST", "/v1/responses", {"model": MODEL})
            self.assertEqual(status, 501)
            self.assertEqual(payload["error"]["code"], "not_implemented")
            status, _, payload, _ = harness.json("GET", "/v1/nope")
            self.assertEqual(status, 404)
            self.assertEqual(payload["error"]["code"], "not_found")

    def test_engine_error_non_stream_and_stream(self):
        with ServiceHarness(engine_args=["--err-message", "scripted failure"]) as harness:
            status, _, payload, raw = harness.json(
                "POST", "/v1/chat/completions", chat_body(**no_thinking())
            )
            self.assertEqual(status, 500, raw)
            self.assertEqual(payload["error"]["code"], "engine_error")
            self.assertIn("scripted failure", payload["error"]["message"])

            status, _, lines = harness.stream(
                "/v1/chat/completions", chat_body(stream=True, **no_thinking())
            )
            self.assertEqual(status, 200)
            payloads = json_payloads(lines)
            self.assertIn("error", payloads[-1])
            self.assertEqual(lines[-1], "data: [DONE]")
            # the engine is still usable after a request-scoped ERR
            self.assertTrue(harness.engine.ready)

    def test_engine_crash_mid_stream_gives_error_event_and_restarts(self):
        harness = ServiceHarness(reply="abcdef", engine_args=["--crash-after-tokens", "2"])
        try:
            harness.start()
            status, _, lines = harness.stream(
                "/v1/chat/completions", chat_body(stream=True, **no_thinking()), timeout=10
            )
            self.assertEqual(status, 200)
            payloads = json_payloads(lines)
            self.assertTrue(any("error" in p for p in payloads), payloads)
            self.assertEqual(lines[-1], "data: [DONE]")

            def recovered():
                snap = harness.engine.snapshot()
                return snap["restarts"] >= 1 and snap["ready"]

            self.assertTrue(harness.wait_until(recovered, timeout=6.0), harness.engine.snapshot())
        finally:
            harness.stop()

    def test_client_disconnect_sends_stop_and_releases_slot(self):
        harness = ServiceHarness(reply="abcdefghijklmnopqrst", extra_config={"sse_keepalive": 0.05},
                                 engine_args=["--delay-ms", "30"])
        try:
            harness.start()
            body = json.dumps(chat_body(stream=True, **no_thinking())).encode("utf-8")
            request = (
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                + f"Host: {harness.host}:{harness.port}\r\n".encode()
                + b"Content-Type: application/json\r\n"
                + f"Content-Length: {len(body)}\r\n".encode()
                + b"Connection: close\r\n\r\n"
                + body
            )
            sock = socket.create_connection((harness.host, harness.port), timeout=5)
            sock.sendall(request)
            sock.settimeout(3)
            received = b""
            while b"data:" not in received or len(received) < 400:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                received += chunk
            sock.close()
            self.assertIn(b"data:", received)

            def saw_stop():
                return any(entry["kind"] == "cmd" and
                           (entry["line"] == "STOP" or entry["line"].startswith("STOP "))
                           for entry in harness.read_record())

            self.assertTrue(harness.wait_until(saw_stop, timeout=5.0), harness.read_record())
            self.assertTrue(harness.wait_until(lambda: harness.engine.active == 0, timeout=5.0))
            # a normal request still works after the cancelled stream
            status, _, payload, raw = harness.json(
                "POST", "/v1/chat/completions", chat_body(**no_thinking())
            )
            self.assertEqual(status, 200, raw)
            self.assertEqual(payload["choices"][0]["message"]["content"],
                             "abcdefghijklmnopqrst")
        finally:
            harness.stop()


class ReliabilityTests(unittest.TestCase):
    def test_oversized_body_is_413(self):
        with ServiceHarness(extra_config={"max_body_bytes": 128}) as harness:
            status, _, payload, raw = harness.json(
                "POST", "/v1/chat/completions", chat_body(**no_thinking())
            )
            self.assertEqual(status, 413, raw)
            self.assertEqual(payload["error"]["code"], "request_too_large")
            status, _, payload, raw = harness.json(
                "POST", "/v1/chat/completions",
                {"model": MODEL, "messages": [{"role": "user", "content": "hi"}],
                 "max_tokens": 4},
            )
            self.assertEqual(status, 200, raw)

    def test_slow_partial_body_hits_client_timeout_and_service_recovers(self):
        with ServiceHarness(extra_config={"client_timeout": 0.4}) as harness:
            sock = socket.create_connection((harness.host, harness.port), timeout=5)
            sock.sendall(
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: {harness.host}:{harness.port}\r\n"
                f"Content-Type: application/json\r\nContent-Length: 100\r\n"
                f"Connection: close\r\n\r\n{{\"model\":".encode("utf-8")
            )
            sock.settimeout(5)
            t0 = time.monotonic()
            data = b""
            try:
                while True:
                    try:
                        chunk = sock.recv(4096)
                    except socket.timeout:
                        break
                    if not chunk:
                        break
                    data += chunk
            finally:
                sock.close()
            # The server closes a stalled connection on its socket timeout.
            self.assertLess(time.monotonic() - t0, 4.0)
            self.assertEqual(data, b"")
            status, _, payload, raw = harness.json(
                "POST", "/v1/chat/completions", chat_body(**no_thinking())
            )
            self.assertEqual(status, 200, raw)

    def test_queue_timeout_returns_503_then_recovers(self):
        harness = ServiceHarness(
            reply="abc", engine_args=["--delay-ms", "400"],
            extra_config={"queue_timeout": 0.15, "max_queued": 4},
        )
        try:
            harness.start()
            with ThreadPoolExecutor(max_workers=1) as pool:
                first = pool.submit(harness.json, "POST", "/v1/chat/completions",
                                    chat_body(**no_thinking()))
                self.assertTrue(harness.wait_until(
                    lambda: harness.engine.active >= 1, timeout=5.0))
                status, _, payload, raw = harness.json(
                    "POST", "/v1/chat/completions", chat_body(**no_thinking())
                )
                self.assertEqual(status, 503, raw)
                self.assertEqual(payload["error"]["code"], "model_not_ready")
                self.assertIn("timed out", payload["error"]["message"])
                first_status, _, first_payload, first_raw = first.result(timeout=20)
                self.assertEqual(first_status, 200, first_raw)
                self.assertEqual(first_payload["choices"][0]["message"]["content"], "abc")
            status, _, payload, raw = harness.json(
                "POST", "/v1/chat/completions", chat_body(max_tokens=4, **no_thinking())
            )
            self.assertEqual(status, 200, raw)
        finally:
            harness.stop()


if __name__ == "__main__":
    unittest.main()
