"""Command-line configuration, validation and engine argv construction."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from . import SERVICE_NAME, __version__

DEFAULT_MODEL_ID = "deepseek-v4.1-flash-1214"
DEFAULT_MAX_CONTEXT = 32768
DEFAULT_MAX_TOKENS = 1024


class ConfigError(ValueError):
    pass


@dataclass
class ServiceConfig:
    model: Path
    exe: Path
    engram: Path | None = None
    dspark: str = "off"
    mmproj: Path | None = None
    vision_mode: str | None = None
    vision_resident: bool = False
    vision_tmp_dir: Path | None = None
    max_context: int = DEFAULT_MAX_CONTEXT
    parallel: int = 1
    host: str = "127.0.0.1"
    port: int = 8080
    model_id: str = DEFAULT_MODEL_ID
    api_key: str | None = None
    max_body_bytes: int = 16 * 1024 * 1024
    default_max_tokens: int = DEFAULT_MAX_TOKENS
    max_stop_sequences: int = 4
    max_stop_chars: int = 1024
    startup_timeout: float = 1800.0
    stop_timeout: float = 20.0
    queue_timeout: float = 300.0
    max_queued: int = 64
    client_timeout: float = 60.0
    sse_keepalive: float = 5.0
    restart: bool = True
    restart_backoff: float = 1.0
    restart_backoff_max: float = 30.0
    engine_args: list[str] = field(default_factory=list)
    verbose: bool = False
    cuda_bin: str | None = None
    tokenizer_gguf: Path | None = None
    chat_template: Path | None = None
    log_level: str = "INFO"
    log_file: Path | None = None
    check: bool = False
    print_engine_command: bool = False


def repo_root() -> Path:
    # .../apps/strata-dsv41-service/strata_dsv41_service/config.py -> repo root
    return Path(__file__).resolve().parents[3]


def default_exe() -> Path:
    env = os.environ.get("STRATA_DSV41_EXE")
    if env:
        return Path(env)
    root = repo_root() / "build-strata-dsv41"
    win = root / "strata-dsv41.exe"
    if win.exists() or os.name == "nt":
        return win
    return root / "strata-dsv41"


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected an integer") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def _nonnegative_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a number") from exc
    if value < 0:
        raise argparse.ArgumentTypeError("expected a non-negative number")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="strata-dsv41-service",
        description=(
            "Standalone OpenAI-compatible HTTP service for the vendored Strata DSV41 engine "
            "(unmodified engines/strata-dsv41)."
        ),
    )
    parser.add_argument("--version", action="version", version=f"{SERVICE_NAME} {__version__}")
    parser.add_argument("--model", required=True, type=Path,
                        help="GGUF shard 1 (or model directory) passed to strata-dsv41 --model")
    parser.add_argument("--exe", type=Path, default=default_exe(),
                        help="strata-dsv41 executable (default: build-strata-dsv41/strata-dsv41.exe)")
    parser.add_argument("--engram", type=Path,
                        help="Engram GGUF (e.g. DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf)")
    parser.add_argument("--dspark", default="off",
                        help="'off' (default), 'auto' (engine sidecar discovery), or a DSpark GGUF path")
    parser.add_argument("--mmproj", type=Path,
                        help="vision mmproj GGUF; enables --vision on (HTTP image requests are not yet exposed)")
    parser.add_argument("--vision-mode", choices=("auto", "cpu", "gpu"),
                        help="pass --vision-mode only when given")
    parser.add_argument("--vision-resident", action="store_true",
                        help="pass --vision-resident (keep the vision tower on the GPU between pictures)")
    parser.add_argument("--vision-tmp-dir", type=Path,
                        help="directory for per-request DSI temp files (default: system temp; no spaces in path)")
    parser.add_argument("--max-context", type=_positive_int, default=DEFAULT_MAX_CONTEXT,
                        help=f"engine --max-context (default {DEFAULT_MAX_CONTEXT})")
    parser.add_argument("--parallel", type=_positive_int, default=1,
                        help="engine --parallel and HTTP generation concurrency (default 1)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID,
                        help=f"advertised model id (default {DEFAULT_MODEL_ID})")
    parser.add_argument("--api-key", default=os.environ.get("DSV41_SERVICE_API_KEY"),
                        help="optional bearer key; env DSV41_SERVICE_API_KEY is also read "
                             "(GET /health stays unauthenticated). Empty means no auth")
    parser.add_argument("--max-body-bytes", type=_positive_int, default=16 * 1024 * 1024)
    parser.add_argument("--default-max-tokens", type=_positive_int, default=DEFAULT_MAX_TOKENS,
                        help="max_tokens/max_completion_tokens when the request omits it")
    parser.add_argument("--startup-timeout", type=_nonnegative_float, default=1800.0,
                        help="seconds to wait for READY before restarting/killing (default 1800)")
    parser.add_argument("--stop-timeout", type=_nonnegative_float, default=20.0,
                        help="seconds to wait for DONE after STOP / QUIT (default 20)")
    parser.add_argument("--queue-timeout", type=_nonnegative_float, default=300.0,
                        help="seconds a request may wait for a concurrency slot (0 disables; default 300)")
    parser.add_argument("--max-queued", type=_positive_int, default=64,
                        help="maximum requests waiting for a concurrency slot (default 64)")
    parser.add_argument("--client-timeout", type=_nonnegative_float, default=60.0,
                        help="socket read/write timeout for a client connection in seconds (default 60; > 0)")
    parser.add_argument("--sse-keepalive", type=_nonnegative_float, default=5.0,
                        help="seconds without events before an SSE ': keep-alive' comment (default 5)")
    parser.add_argument("--no-restart", action="store_true", help="do not restart the engine after an exit")
    parser.add_argument("--restart-backoff", type=_nonnegative_float, default=1.0)
    parser.add_argument("--restart-backoff-max", type=_nonnegative_float, default=30.0)
    parser.add_argument("--extra-engine-arg", action="append", default=[], metavar="ARG",
                        help="extra engine argv token(s), appended after the wrapper's flags; repeatable")
    parser.add_argument("--verbose", action="store_true", help="forward engine stderr lines at INFO")
    parser.add_argument("--cuda-bin", help="directory prepended to PATH for the engine process")
    parser.add_argument("--tokenizer-gguf", type=Path,
                        help="GGUF whose tokenizer.* metadata is used (default: --model shard 1)")
    parser.add_argument("--chat-template", type=Path,
                        help="override tokenizer.chat_template from the GGUF (debug/known-compatible only)")
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    parser.add_argument("--log-file", type=Path, help="also append service logs to this file")
    parser.add_argument("--check", action="store_true",
                        help="load tokenizer + chat template, print a summary, and exit without starting the engine")
    parser.add_argument("--print-engine-command", action="store_true",
                        help="print the engine argv that would run and exit")
    return parser


def config_from_args(args: argparse.Namespace) -> ServiceConfig:
    api_key = args.api_key
    if api_key == "":
        api_key = None
    return ServiceConfig(
        model=Path(args.model),
        exe=Path(args.exe),
        engram=Path(args.engram) if args.engram else None,
        dspark=str(args.dspark),
        mmproj=Path(args.mmproj) if args.mmproj else None,
        vision_mode=args.vision_mode,
        vision_resident=bool(args.vision_resident),
        vision_tmp_dir=Path(args.vision_tmp_dir) if args.vision_tmp_dir else None,
        max_context=int(args.max_context),
        parallel=int(args.parallel),
        host=str(args.host),
        port=int(args.port),
        model_id=str(args.model_id),
        api_key=api_key,
        max_body_bytes=int(args.max_body_bytes),
        default_max_tokens=int(args.default_max_tokens),
        startup_timeout=float(args.startup_timeout),
        stop_timeout=float(args.stop_timeout),
        queue_timeout=float(args.queue_timeout),
        max_queued=int(args.max_queued),
        client_timeout=float(args.client_timeout),
        sse_keepalive=float(args.sse_keepalive),
        restart=not args.no_restart,
        restart_backoff=float(args.restart_backoff),
        restart_backoff_max=float(args.restart_backoff_max),
        engine_args=list(args.extra_engine_arg or []),
        verbose=bool(args.verbose),
        cuda_bin=args.cuda_bin,
        tokenizer_gguf=Path(args.tokenizer_gguf) if args.tokenizer_gguf else None,
        chat_template=Path(args.chat_template) if args.chat_template else None,
        log_level=str(args.log_level),
        log_file=Path(args.log_file) if args.log_file else None,
        check=bool(args.check),
        print_engine_command=bool(args.print_engine_command),
    )


_SHARD1 = re.compile(r"-00001-of-\d+\.gguf$", re.IGNORECASE)
_COMPANION_WORDS = ("dspark", "mmproj", "engram")


def resolve_tokenizer_gguf(config: ServiceConfig) -> Path:
    if config.tokenizer_gguf is not None:
        return config.tokenizer_gguf
    if config.model.is_file():
        return config.model
    if config.model.is_dir():
        candidates = sorted(
            p for p in config.model.iterdir()
            if p.is_file() and p.suffix.lower() == ".gguf"
            and not any(word in p.name.lower() for word in _COMPANION_WORDS)
        )
        numbered = [p for p in candidates if _SHARD1.search(p.name)]
        if numbered:
            return numbered[0]
        if len(candidates) == 1:
            return candidates[0]
        raise ConfigError(
            f"could not select the model shard for the tokenizer in {config.model}; "
            "pass --tokenizer-gguf explicitly"
        )
    raise ConfigError(f"--model does not exist: {config.model}")


def validate_config(config: ServiceConfig) -> None:
    if not str(config.model_id):
        raise ConfigError("--model-id must be non-empty")
    if not 0 <= config.port <= 65535:
        raise ConfigError("--port must be in 0..65535")
    if config.parallel < 1 or config.parallel > 64:
        raise ConfigError("--parallel must be in 1..64")
    if config.max_context < 1:
        raise ConfigError("--max-context must be positive")
    if config.client_timeout <= 0:
        raise ConfigError("--client-timeout must be greater than 0")
    if config.restart_backoff_max < config.restart_backoff:
        raise ConfigError("--restart-backoff-max must be >= --restart-backoff")
    if not config.exe.is_file():
        raise ConfigError(
            f"engine executable not found: {config.exe}; build it with tools/build-strata-dsv41.ps1 "
            "or pass --exe"
        )
    if not config.model.exists():
        raise ConfigError(f"--model does not exist: {config.model}")
    if config.engram is not None and not config.engram.exists():
        raise ConfigError(f"--engram does not exist: {config.engram}")
    if config.mmproj is not None and not config.mmproj.exists():
        raise ConfigError(f"--mmproj does not exist: {config.mmproj}")
    if config.chat_template is not None and not config.chat_template.exists():
        raise ConfigError(f"--chat-template does not exist: {config.chat_template}")
    if config.vision_tmp_dir is not None and any(ch.isspace() for ch in str(config.vision_tmp_dir)):
        raise ConfigError("--vision-tmp-dir must not contain whitespace (DSI1 paths are a single GENI token)")
    if config.dspark not in ("off", "auto"):
        if not Path(config.dspark).exists():
            raise ConfigError(f"--dspark must be 'off', 'auto', or an existing GGUF path: {config.dspark}")
    tok = resolve_tokenizer_gguf(config)
    if not tok.is_file():
        raise ConfigError(f"tokenizer GGUF not found: {tok}")
    if config.cuda_bin and not Path(config.cuda_bin).is_dir():
        raise ConfigError(f"--cuda-bin is not a directory: {config.cuda_bin}")


def engine_argv(config: ServiceConfig) -> list[str]:
    argv: list[str] = [str(config.exe), "--model", str(config.model)]
    if config.engram is not None:
        argv += ["--engram", str(config.engram)]
    if config.dspark == "off":
        argv += ["--dspark", "off"]
    elif config.dspark == "auto":
        argv += ["--dspark", "auto"]
    else:
        argv += ["--dspark-gguf", str(config.dspark)]
    if config.mmproj is not None:
        argv += ["--mmproj", str(config.mmproj), "--vision", "on"]
        if config.vision_mode is not None:
            argv += ["--vision-mode", str(config.vision_mode)]
        if config.vision_resident:
            argv += ["--vision-resident"]
    else:
        argv += ["--vision", "off"]
    argv += [
        "--max-context", str(config.max_context),
        "--serve",
        "--parallel", str(config.parallel),
    ]
    if config.verbose:
        argv += ["--verbose"]
    # Operator escape hatch: extra flags come last so they can override the
    # wrapper's defaults for advanced engine placement/cache knobs.
    argv += list(config.engine_args)
    return argv


def command_line(argv: list[str]) -> str:
    return subprocess.list2cmdline(argv) if os.name == "nt" else " ".join(argv)


def describe(config: ServiceConfig) -> dict:
    return {
        "service": SERVICE_NAME,
        "version": __version__,
        "model": str(config.model),
        "model_id": config.model_id,
        "exe": str(config.exe),
        "engram": str(config.engram) if config.engram else None,
        "dspark": config.dspark,
        "mmproj": str(config.mmproj) if config.mmproj else None,
        "vision_mode": config.vision_mode,
        "vision_resident": config.vision_resident,
        "max_context": config.max_context,
        "parallel": config.parallel,
        "host": config.host,
        "port": config.port,
        "restart": config.restart,
        "api_key_set": bool(config.api_key),
    }
