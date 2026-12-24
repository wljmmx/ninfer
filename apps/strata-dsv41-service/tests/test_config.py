from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from helpers import APP_DIR, FAKE_ENGINE

from strata_dsv41_service.config import (
    ServiceConfig,
    build_parser,
    command_line,
    config_from_args,
    engine_argv,
    resolve_tokenizer_gguf,
    validate_config,
)


class ConfigTests(unittest.TestCase):
    def _parse(self, *extra):
        parser = build_parser()
        return config_from_args(parser.parse_args([
            "--model", str(FAKE_ENGINE), "--exe", sys.executable, *extra,
        ]))

    def test_engine_argv_defaults_off_for_optional_components(self):
        config = self._parse("--extra-engine-arg=--threads", "--extra-engine-arg=on")
        argv = engine_argv(config)
        self.assertEqual(argv[0], sys.executable)
        self.assertIn("--model", argv)
        self.assertEqual(argv[argv.index("--dspark") + 1], "off")
        self.assertEqual(argv[argv.index("--vision") + 1], "off")
        self.assertIn("--serve", argv)
        self.assertEqual(argv[argv.index("--parallel") + 1], "1")
        self.assertEqual(argv[-2:], ["--threads", "on"])
        self.assertIn("--serve", command_line(argv))

    def test_dspark_vision_and_extra_args(self):
        with tempfile.TemporaryDirectory() as td:
            dspark = Path(td) / "dspark.gguf"
            mmproj = Path(td) / "mmproj.gguf"
            dspark.write_bytes(b"x")
            mmproj.write_bytes(b"x")
            config = self._parse(
                "--dspark", str(dspark), "--mmproj", str(mmproj),
                "--vision-mode", "gpu", "--vision-resident",
                "--max-context", "65536", "--parallel", "2", "--verbose",
            )
            argv = engine_argv(config)
            self.assertIn("--dspark-gguf", argv)
            self.assertEqual(argv[argv.index("--dspark-gguf") + 1], str(dspark))
            self.assertEqual(argv[argv.index("--mmproj") + 1], str(mmproj))
            self.assertEqual(argv[argv.index("--vision") + 1], "on")
            self.assertEqual(argv[argv.index("--vision-mode") + 1], "gpu")
            self.assertIn("--vision-resident", argv)
            self.assertEqual(argv[argv.index("--max-context") + 1], "65536")
            self.assertEqual(argv[argv.index("--parallel") + 1], "2")
            self.assertIn("--verbose", argv)

    def test_dspark_auto_is_forwarded(self):
        config = self._parse("--dspark", "auto")
        argv = engine_argv(config)
        self.assertEqual(argv[argv.index("--dspark") + 1], "auto")
        self.assertNotIn("--dspark-gguf", argv)

    def test_validate_config_accepts_fake_paths_and_rejects_missing_exe(self):
        config = self._parse()
        validate_config(config)
        bad = ServiceConfig(**{**config.__dict__, "exe": APP_DIR / "does-not-exist.exe"})
        from strata_dsv41_service.config import ConfigError
        with self.assertRaises(ConfigError):
            validate_config(bad)

    def test_tokenizer_shard_discovery(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf").write_bytes(b"1")
            (root / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00002-of-00005.gguf").write_bytes(b"2")
            (root / "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf").write_bytes(b"e")
            (root / "mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf").write_bytes(b"m")
            config = ServiceConfig(model=root, exe=Path(sys.executable))
            resolved = resolve_tokenizer_gguf(config)
            self.assertEqual(resolved.name, "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf")

            explicit = ServiceConfig(model=root, exe=Path(sys.executable),
                                     tokenizer_gguf=root / "mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf")
            self.assertEqual(resolve_tokenizer_gguf(explicit).name, "mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf")

    def test_validation_of_bounds(self):
        from strata_dsv41_service.config import ConfigError
        config = self._parse("--parallel", "65")
        with self.assertRaises(ConfigError):
            validate_config(config)
        config = self._parse("--port", "70000")
        with self.assertRaises(ConfigError):
            validate_config(config)


if __name__ == "__main__":
    unittest.main()
