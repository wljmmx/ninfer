"""CLI entry point: ``python -m strata_dsv41_service --model ...``."""

from __future__ import annotations

import json
import logging
import signal
import sys
import threading
import time
from pathlib import Path

from . import SERVICE_NAME, __version__
from .chat import ChatTemplate, load_template_source
from .config import (
    ConfigError,
    build_parser,
    command_line,
    config_from_args,
    describe,
    engine_argv,
    resolve_tokenizer_gguf,
    validate_config,
)
from .engine import EngineSupervisor
from .server import serve_runtime
from .tokenizer import load_tokenizer, read_gguf_metadata, tokenizer_eos_id, tokenizer_vocab_size

LOGGER = logging.getLogger("strata_dsv41_service")


def setup_logging(config) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if config.log_file is not None:
        try:
            config.log_file.parent.mkdir(parents=True, exist_ok=True)
            handlers.append(logging.FileHandler(config.log_file, encoding="utf-8"))
        except OSError as exc:
            print(f"warning: could not open --log-file {config.log_file}: {exc}", file=sys.stderr)
    logging.basicConfig(
        level=getattr(logging, config.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )


def load_assets(config):
    """Load the official tokenizer and the model's baked chat template (CPU only)."""
    tokenizer_path = resolve_tokenizer_gguf(config)
    metadata = read_gguf_metadata(tokenizer_path)
    template_source = load_template_source(metadata, config.chat_template)
    template = ChatTemplate(template_source)
    tokenizer = load_tokenizer(tokenizer_path)
    return tokenizer_path, tokenizer, template, metadata, template_source


def _asset_summary(config, tokenizer_path, tokenizer, template_source, metadata) -> dict:
    return {
        **describe(config),
        "tokenizer_gguf": str(tokenizer_path),
        "vocab_size": tokenizer_vocab_size(tokenizer),
        "eos_id": tokenizer_eos_id(tokenizer),
        "tokenizer_pre": metadata.get("tokenizer.ggml.pre"),
        "template_chars": len(template_source),
        "template_source": "override" if config.chat_template is not None else "gguf:tokenizer.chat_template",
        "engine_command": command_line(engine_argv(config)),
    }


def run_service(config) -> int:
    tokenizer_path, tokenizer, template, metadata, template_source = load_assets(config)
    argv = engine_argv(config)
    engine = EngineSupervisor(config, argv)
    server, context = serve_runtime(config, engine, tokenizer, template)

    stop_event = threading.Event()

    def handle_signal(signum, _frame):
        LOGGER.info("received signal %s; shutting down", signum)
        stop_event.set()

    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is not None:
            try:
                signal.signal(sig, handle_signal)
            except (ValueError, OSError):
                pass

    server_thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.25},
        name="dsv41-http-server",
        daemon=True,
    )
    server_thread.start()
    engine.start()
    LOGGER.info(
        "listening on http://%s:%d (model_id=%s, max_context=%d, parallel=%d, api_key=%s)",
        config.host, config.port, config.model_id, config.max_context, config.parallel,
        "set" if config.api_key else "disabled",
    )
    LOGGER.info("engine command: %s", command_line(argv))
    if config.verbose:
        LOGGER.info("tokenizer: %s (vocab=%s, eos=%s, template=%d chars from %s)",
                    tokenizer_path, tokenizer_vocab_size(tokenizer), tokenizer_eos_id(tokenizer),
                    len(template_source), "override" if config.chat_template else "GGUF")
    try:
        while not stop_event.is_set():
            stop_event.wait(timeout=0.5)
    except KeyboardInterrupt:
        stop_event.set()
    LOGGER.info("stopping HTTP server")
    try:
        server.shutdown()
        server.server_close()
    except Exception:  # noqa: BLE001
        LOGGER.exception("HTTP server shutdown error")
    if server_thread.is_alive():
        server_thread.join(timeout=5.0)
    LOGGER.info("stopping engine")
    try:
        engine.stop(timeout=float(config.stop_timeout) + 5.0)
    except Exception:  # noqa: BLE001
        LOGGER.exception("engine shutdown error")
    LOGGER.info("shutdown complete")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = config_from_args(args)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if config.print_engine_command:
        print(command_line(engine_argv(config)))
        return 0

    setup_logging(config)
    try:
        validate_config(config)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if config.check:
        try:
            tokenizer_path, tokenizer, _template, metadata, template_source = load_assets(config)
        except Exception as exc:  # noqa: BLE001
            print(f"error: preflight failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(
            _asset_summary(config, tokenizer_path, tokenizer, template_source, metadata),
            ensure_ascii=False, indent=2,
        ))
        return 0

    try:
        return run_service(config)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: could not start service: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        logging.getLogger("strata_dsv41_service").exception("fatal service error")
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
