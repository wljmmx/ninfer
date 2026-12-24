"""Optional CPU integration with the real IQ1_S GGUF tokenizer/template (no CUDA)."""

from __future__ import annotations

import os
import unittest
from pathlib import Path

from strata_dsv41_service.chat import ChatTemplate, load_template_source
from strata_dsv41_service.output import OutputDecoder
from strata_dsv41_service.tokenizer import load_tokenizer, read_gguf_metadata, tokenizer_eos_id

DEFAULT_GGUF = Path(
    r"R:\model\deepseek-v41-flash-1214\IQ1_S"
    r"\DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf"
)


class RealAssetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = Path(os.environ.get("DSV41_TEST_GGUF", str(DEFAULT_GGUF)))
        if not cls.path.is_file():
            raise unittest.SkipTest(f"real DSV41 shard 1 not found: {cls.path}")
        try:
            cls.metadata = read_gguf_metadata(cls.path)
            cls.source = load_template_source(cls.metadata)
            cls.template = ChatTemplate(cls.source)
            cls.tokenizer = load_tokenizer(cls.path)
        except RuntimeError as exc:
            raise unittest.SkipTest(f"real tokenizer dependencies unavailable: {exc}") from exc

    def test_gguf_tokenizer_identity(self):
        md = self.metadata
        self.assertEqual(md.get("tokenizer.ggml.model"), "gpt2")
        self.assertEqual(md.get("tokenizer.ggml.pre"), "joyai-llm")
        self.assertEqual(tokenizer_eos_id(self.tokenizer), 1)
        self.assertGreater(len(md["tokenizer.ggml.tokens"]), 100000)
        self.assertGreater(len(md["tokenizer.ggml.merges"]), 100000)
        # The template is read from the model GGUF, not a vendored fixture.
        self.assertIn("<｜DSML｜ calls>", self.source)
        self.assertIn('msg.get("content_blocks")', self.source)

    def test_roundtrip_ascii_unicode_and_emoji(self):
        samples = [
            "Hello, world!",
            "Write a short paragraph about the Eiffel Tower.",
            "你好，世界",
            "مرحبا",
            "e\u0301 combining marks",
            "\U0001f600\U0001f680 flags \U0001f1fa\U0001f1f8",
            "1234567890\n\tcode()",
            "  leading and trailing  ",
        ]
        for text in samples:
            ids = self.tokenizer.encode(text, parse_special=False)
            self.assertEqual(self.tokenizer.decode(ids), text, repr(text))

    def test_prompt_rendering_and_special_tokenization(self):
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]
        rendered = self.template.render(messages, tools=None, add_generation_prompt=True)
        self.assertTrue(rendered.startswith("<｜begin▁of▁sentence｜>"))
        self.assertIn("<｜System｜>", rendered)
        self.assertIn("<｜User｜>Hello", rendered)
        self.assertTrue(rendered.endswith("<｜Assistant｜><think>"))
        ids = self.tokenizer.encode(rendered, parse_special=True)
        self.assertEqual(ids[0], int(self.metadata.get("tokenizer.ggml.bos_token_id", 0)))
        self.assertGreater(len(ids), 5)

        rendered_off = self.template.render(
            messages, tools=None, add_generation_prompt=True, enable_thinking=False
        )
        self.assertTrue(rendered_off.endswith("</think>"), rendered_off[-100:])
        ids_off = self.tokenizer.encode(rendered_off, parse_special=True)
        self.assertGreater(len(ids_off), 5)

    def test_tools_are_rendered_into_prompt(self):
        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather lookup",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]
        rendered = self.template.render(
            [{"role": "user", "content": "Weather in Paris?"}],
            tools=tools, add_generation_prompt=True,
        )
        self.assertIn("### Available Tool Schemas", rendered)
        self.assertIn('"name": "get_weather"', rendered)
        self.assertIn('<｜DSML｜ calls>', rendered)
        ids = self.tokenizer.encode(rendered, parse_special=True)
        self.assertGreater(len(ids), 20)

    def test_history_tool_arguments_render_without_json_string_error(self):
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "reasoning_content": "thinking",
             "tool_calls": [{"id": "call_1", "type": "function",
                             "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
        ]
        rendered = self.template.render(messages, tools=[{
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object"}},
        }], add_generation_prompt=True)
        self.assertIn("thinking</think>", rendered)
        self.assertIn('<｜DSML｜ parameter name="city" string="true">Paris', rendered)
        self.assertIn("<tool_result>sunny</tool_result>", rendered)

    def test_real_tokenizer_bytes_through_output_decoder(self):
        text = "reason</think>你好<｜DSML｜ calls><｜DSML｜ invoke name=\"f\"><｜DSML｜ parameter name=\"x\" string=\"true\">值</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
        ids = self.tokenizer.encode(text, parse_special=True)
        decoder = OutputDecoder(thinking=True, tools_enabled=True)
        deltas, calls = [], []
        decoder._on_delta = lambda kind, value: deltas.append((kind, value))
        decoder._on_tool_calls = lambda cs: calls.extend(cs)
        for token_id in ids:
            if token_id == tokenizer_eos_id(self.tokenizer):
                continue
            decoder.feed_token_bytes(self.tokenizer.token_bytes(token_id))
        finish = decoder.finish("stop")
        self.assertEqual("".join(t for k, t in deltas if k == "reasoning"), "reason")
        self.assertEqual("".join(t for k, t in deltas if k == "content"), "你好")
        self.assertEqual(finish, "tool_calls")
        self.assertEqual(calls[0].name, "f")
        self.assertEqual(calls[0].arguments, {"x": "值"})

    def test_http_with_real_tokenizer_and_template(self):
        """Optional full path: real GGUF tokenizer+template -> fake --serve -> HTTP."""
        from helpers import ServiceHarness

        reply = "Paris"
        reply_ids = self.tokenizer.encode(reply, parse_special=False)
        harness = ServiceHarness(
            reply_ids=reply_ids, tokenizer=self.tokenizer, template=self.template
        )
        try:
            harness.start()
            status, _, payload, raw = harness.json(
                "POST", "/v1/chat/completions",
                {"model": "test-model",
                 "messages": [{"role": "user", "content": "Capital of France?"}],
                 "max_tokens": 8,
                 "chat_template_kwargs": {"enable_thinking": False}},
            )
            self.assertEqual(status, 200, raw)
            self.assertEqual(payload["choices"][0]["message"]["content"], reply)
            self.assertGreater(payload["usage"]["prompt_tokens"], 5)
            self.assertEqual(payload["usage"]["completion_tokens"], len(reply_ids))
        finally:
            harness.stop()


if __name__ == "__main__":
    unittest.main()
