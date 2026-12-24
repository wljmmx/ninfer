from __future__ import annotations

import base64
import io
import json
import tempfile
import unittest
from pathlib import Path

from helpers import ByteTokenizer, ServiceHarness, test_config
from test_http import chat_body, MODEL

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:  # pragma: no cover
    HAS_PIL = False

from strata_dsv41_service.vision import (
    IMAGE_TOKEN_STR,
    build_dsi,
    find_image_token_id,
    fit_size,
    read_image_source,
    span_length,
)

IMAGE_TOKEN_ID = 129264


class VisionByteTokenizer(ByteTokenizer):
    """Byte tokenizer + the real image placeholder id used by the template."""

    def __init__(self):
        super().__init__()
        self.ids = {IMAGE_TOKEN_STR: IMAGE_TOKEN_ID}
        self.tokens = list(range(256)) + [IMAGE_TOKEN_STR]

    def encode(self, text: str, parse_special: bool = False) -> list[int]:
        pieces = text.split(IMAGE_TOKEN_STR)
        out: list[int] = []
        for i, piece in enumerate(pieces):
            if i:
                out.append(IMAGE_TOKEN_ID)
            out.extend(piece.encode("utf-8"))
        return out


class VisionTemplate:
    """Renders image content blocks as the template's literal image placeholder."""

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        last = messages[-1] if messages else {}
        content = last.get("content", "")
        if isinstance(content, str):
            return content
        out = []
        for part in content:
            if part.get("type") == "image_url":
                out.append(IMAGE_TOKEN_STR)
            elif part.get("type") == "text":
                out.append(part.get("text", ""))
        return "".join(out)


def png_data_url(width=84, height=84) -> str:
    image = Image.new("RGB", (width, height), (255, 0, 0))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return "data:image/png;base64," + encoded


class VisionGeometryTests(unittest.TestCase):
    def test_geometry_matches_documented_tower_span(self):
        # task99: an 84x84 picture is 8 image tokens on this tower.
        self.assertEqual(span_length(84, 84), 8)
        self.assertEqual(fit_size(84, 84), (84, 84))
        w, h = fit_size(4000, 3000, 1024)
        self.assertEqual(w % 42, 0)
        self.assertEqual(h % 42, 0)
        self.assertLessEqual(span_length(w, h), 1024)

    def test_image_token_lookup(self):
        tokenizer = VisionByteTokenizer()
        self.assertEqual(find_image_token_id(tokenizer), IMAGE_TOKEN_ID)
        self.assertEqual(find_image_token_id(ByteTokenizer()), 129264)

    def test_data_url_reader(self):
        raw = read_image_source(png_data_url())
        self.assertTrue(raw.startswith(b"\x89PNG"))
        with self.assertRaises(Exception):
            read_image_source("data:image/png;not-base64,AAAA")
        with self.assertRaises(Exception):
            read_image_source("file:///etc/passwd")


@unittest.skipUnless(HAS_PIL, "Pillow is needed for the vision bridge tests")
class VisionHttpTests(unittest.TestCase):
    def test_openai_image_url_to_geni_and_cleanup(self):
        with tempfile.TemporaryDirectory(prefix="dsv41-vision-test-") as td:
            root = Path(td)
            dummy_mmproj = root / "mmproj.gguf"
            dummy_mmproj.write_bytes(b"x")
            config_overrides = {"mmproj": dummy_mmproj, "vision_tmp_dir": root / "dsi"}
            harness = ServiceHarness(
                reply="red", tokenizer=VisionByteTokenizer(), template=VisionTemplate(),
                extra_config=config_overrides,
            )
            try:
                harness.start()
                body = chat_body(**{
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What is the color of this image?"},
                            {"type": "image_url", "image_url": {"url": png_data_url()}},
                        ],
                    }],
                })
                status, _, payload, raw = harness.json("POST", "/v1/chat/completions", body)
                self.assertEqual(status, 200, raw)
                self.assertEqual(payload["choices"][0]["message"]["content"], "red")
                records = harness.read_record()
                commands = [e["line"] for e in records if e["kind"] == "cmd"]
                gen = next((line for line in commands if line.startswith("GENI ")), None)
                self.assertIsNotNone(gen, commands)
                self.assertIn(".dsi", gen)
                meta = [json.loads(e["line"]) for e in records if e["kind"] == "meta"]
                self.assertTrue(meta and meta[0]["exists"], meta)
                self.assertEqual(meta[0]["magic"], "DSI1")
                self.assertGreater(meta[0]["size"], 20)
                # The per-request DSI temp file is removed after the request.
                self.assertEqual(list((root / "dsi").glob("*.dsi")), [])
            finally:
                harness.stop()

    def test_invalid_image_is_400_and_cleans_up(self):
        with tempfile.TemporaryDirectory(prefix="dsv41-vision-test-") as td:
            root = Path(td)
            mmproj = root / "mmproj.gguf"
            mmproj.write_bytes(b"x")
            harness = ServiceHarness(
                reply="red", tokenizer=VisionByteTokenizer(), template=VisionTemplate(),
                extra_config={"mmproj": mmproj, "vision_tmp_dir": root / "dsi"},
            )
            try:
                harness.start()
                body = chat_body(**{
                    "messages": [{"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    ]}],
                })
                status, _, payload, raw = harness.json("POST", "/v1/chat/completions", body)
                self.assertEqual(status, 400, raw)
                self.assertEqual(payload["error"]["code"], "invalid_image")
                self.assertEqual(list((root / "dsi").glob("*.dsi")), [])
            finally:
                harness.stop()

    def test_image_without_mmproj_is_rejected(self):
        harness = ServiceHarness(reply="red", tokenizer=VisionByteTokenizer(), template=VisionTemplate())
        try:
            harness.start()
            body = chat_body(**{
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": png_data_url()}},
                ]}],
            })
            status, _, payload, raw = harness.json("POST", "/v1/chat/completions", body)
            self.assertEqual(status, 400, raw)
            self.assertEqual(payload["error"]["code"], "vision_not_supported")
        finally:
            harness.stop()

    def test_anthropic_base64_image_to_geni_and_cleanup(self):
        with tempfile.TemporaryDirectory(prefix="dsv41-vision-test-") as td:
            root = Path(td)
            mmproj = root / "mmproj.gguf"
            mmproj.write_bytes(b"x")
            harness = ServiceHarness(
                reply="red", tokenizer=VisionByteTokenizer(), template=VisionTemplate(),
                extra_config={"mmproj": mmproj, "vision_tmp_dir": root / "dsi"},
            )
            try:
                harness.start()
                b64 = base64.b64encode(
                    base64.b64decode(png_data_url().split(",", 1)[1])
                ).decode("ascii")
                body = {
                    "model": MODEL,
                    "max_tokens": 16,
                    "thinking": {"type": "disabled"},
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "image", "source": {
                                "type": "base64", "media_type": "image/png", "data": b64}},
                            {"type": "text", "text": "What color is this?"},
                        ],
                    }],
                }
                status, _, payload, raw = harness.json("POST", "/v1/messages", body)
                self.assertEqual(status, 200, raw)
                self.assertEqual(payload["content"][0], {"type": "text", "text": "red"})
                commands = [e["line"] for e in harness.read_record() if e["kind"] == "cmd"]
                self.assertTrue(any(line.startswith("GENI ") for line in commands), commands)
                self.assertEqual(list((root / "dsi").glob("*.dsi")), [])
                # count_tokens must also expand image tokens and clean up its DSI file
                status, _, payload, raw = harness.json(
                    "POST", "/v1/messages/count_tokens", body
                )
                self.assertEqual(status, 200, raw)
                self.assertGreater(payload["input_tokens"], 8)
                self.assertEqual(list((root / "dsi").glob("*.dsi")), [])
            finally:
                harness.stop()

    def test_build_dsi_expands_placeholder_and_writes_valid_header(self):
        with tempfile.TemporaryDirectory(prefix="dsv41-vision-test-") as td:
            raw = base64.b64decode(png_data_url().split(",", 1)[1])
            ids = [1, IMAGE_TOKEN_ID, 2]
            expanded, path = build_dsi(ids, IMAGE_TOKEN_ID, [raw], tmp_dir=td)
            try:
                self.assertEqual(len(expanded), 1 + 8 + 1)
                self.assertEqual(expanded[0], 1)
                self.assertEqual(expanded[-1], 2)
                self.assertTrue(all(t == IMAGE_TOKEN_ID for t in expanded[1:-1]))
                data = Path(path).read_bytes()
                self.assertEqual(data[:4], b"DSI1")
                self.assertGreater(len(data), 20)
            finally:
                Path(path).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
