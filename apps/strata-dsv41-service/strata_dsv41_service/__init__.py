"""Standalone HTTP service for the vendored Strata DSV41 engine.

The engine remains an unmodified upstream executable under ``engines/strata-dsv41``.
This package is a local wrapper only: it owns tokenization, chat rendering, the
OpenAI-compatible HTTP surface, request lifecycle and process supervision.
"""

__version__ = "0.1.0"

SERVICE_NAME = "strata-dsv41-service"
