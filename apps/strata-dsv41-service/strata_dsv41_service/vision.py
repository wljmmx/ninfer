"""Small local vision bridge for the DSV41 engine's ``GENI``/DSI1 protocol.

The upstream engine reads pictures through its own vision tower; the wrapper
only has to turn a client image into the engine's DSI1 binary and expand the
``<｜deepseek_image｜>`` prompt token to the tower's token span.  The geometry
(patch 14, merge 3, at most 1024 tokens per picture) and image preparation are
copied from the observable behavior of Strata's official
``terminal/serve/ds_pictures.py`` (MIT); Pillow is an optional runtime
dependency of this module.
"""

from __future__ import annotations

import base64
import io
import os
import struct
import tempfile
import urllib.request
from pathlib import Path

PATCH = 14
MERGE = 3
MAX_TOKENS = 1024
MIN_PIXELS = 0
PICTURE_FORMATS = ("JPEG", "PNG", "GIF", "BMP", "WEBP", "TIFF", "AVIF")
IMAGE_TOKEN_STR = "<｜deepseek_image｜>"
FALLBACK_IMAGE_TOKEN_ID = 129264


class VisionError(ValueError):
    pass


def find_image_token_id(tokenizer) -> int:
    """The token id for the template's image placeholder (DeepSeek = 129264)."""
    ids = getattr(tokenizer, "ids", None) or {}
    value = ids.get(IMAGE_TOKEN_STR) if hasattr(ids, "get") else None
    if isinstance(value, int):
        return value
    return FALLBACK_IMAGE_TOKEN_ID


def span_length(width: int, height: int, patch: int = PATCH, merge: int = MERGE) -> int:
    gh, gw = height // patch, width // patch
    n_h, n_w = -(-gh // merge), -(-gw // merge)
    return n_h * (n_w + 1) + 2


def fit_size(width: int, height: int, max_tokens: int = MAX_TOKENS, min_pixels: int = MIN_PIXELS,
             patch: int = PATCH, merge: int = MERGE) -> tuple[int, int]:
    cell = patch * merge
    if width <= 0 or height <= 0:
        raise VisionError("the image has no size")

    def snap(scale: float) -> tuple[int, int]:
        return (max(cell, int(round(width * scale / cell)) * cell),
                max(cell, int(round(height * scale / cell)) * cell))

    scale = 1.0
    if width * height < min_pixels:
        scale = (min_pixels / (width * height)) ** 0.5
    w, h = snap(scale)
    while span_length(w, h, patch, merge) > max_tokens:
        scale *= 0.95
        w, h = snap(scale)
        if w == cell and h == cell:
            break
    return w, h


def _decode_image(data: bytes):
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:  # pragma: no cover
        raise VisionError(
            "image input needs Pillow; install apps/strata-dsv41-service/requirements.txt"
        ) from exc
    try:
        image = Image.open(io.BytesIO(data), formats=PICTURE_FORMATS)
        image.load()
        image = ImageOps.exif_transpose(image)
    except Exception as exc:  # noqa: BLE001 - any decode failure is the image's
        raise VisionError(f"the image could not be read ({exc})") from None
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        image = image.convert("RGBA")
        background = Image.new("RGB", image.size, (255, 255, 255))
        background.paste(image, mask=image.split()[-1])
        return background
    return image if image.mode == "RGB" else image.convert("RGB")


def prepare_image(data: bytes) -> tuple[int, int, bytes]:
    """Decode, EXIF-upright, flatten transparency, and resize one picture."""
    image = _decode_image(data)
    width, height = fit_size(image.width, image.height)
    if (width, height) != image.size:
        from PIL import Image
        image = image.resize((width, height), Image.LANCZOS)
    return width, height, image.tobytes()


def read_image_source(source: str, *, max_bytes: int = 16 * 1024 * 1024,
                      timeout: float = 15.0) -> bytes:
    """Read a data: base64 URL or an http(s) image URL with a size cap."""
    if not isinstance(source, str) or not source:
        raise VisionError("image_url.url must be a non-empty string")
    if source.startswith("data:"):
        header, separator, payload = source.partition(",")
        if not separator or ";base64" not in header.lower():
            raise VisionError("only base64 data: URLs are supported for image_url")
        try:
            raw = base64.b64decode(payload, validate=False)
        except Exception as exc:  # noqa: BLE001
            raise VisionError(f"invalid base64 image data: {exc}") from None
    elif source.startswith("http://") or source.startswith("https://"):
        try:
            request = urllib.request.Request(source, headers={"User-Agent": "strata-dsv41-service"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                length = response.headers.get("Content-Length")
                if length is not None:
                    try:
                        if int(length) > max_bytes:
                            raise VisionError(f"image is larger than {max_bytes} bytes")
                    except ValueError:
                        pass
                raw = response.read(max_bytes + 1)
        except VisionError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise VisionError(f"could not fetch image_url: {exc}") from None
    else:
        raise VisionError("image_url.url must be a data: base64 URL or an http(s) URL")
    if len(raw) > max_bytes:
        raise VisionError(f"image is larger than {max_bytes} bytes")
    return raw


def build_dsi(prompt_ids: list[int], image_token_id: int, pictures: list[bytes],
              tmp_dir: str | os.PathLike | None = None) -> tuple[list[int], str]:
    """Expand the image placeholder(s) and write the engine's DSI1 file.

    Returns (expanded_prompt_ids, dsi_path).  The caller owns the temp file and
    must delete it after the generation finishes.
    """
    marks = [i for i, token in enumerate(prompt_ids) if token == image_token_id]
    if len(marks) != len(pictures):
        raise VisionError("the prompt and its images do not match")
    out: list[int] = []
    entries: list[tuple[int, int, int, bytes]] = []
    last = 0
    for position, data in zip(marks, pictures):
        width, height, rgb = prepare_image(data)
        out += prompt_ids[last:position]
        entries.append((len(out), width, height, rgb))
        out += [image_token_id] * span_length(width, height)
        last = position + 1
    out += prompt_ids[last:]
    target = Path(tmp_dir) if tmp_dir else Path(tempfile.gettempdir())
    target.mkdir(parents=True, exist_ok=True)
    fd, path = tempfile.mkstemp(prefix="strata-dsv41-dsi-", suffix=".dsi", dir=str(target))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(b"DSI1" + struct.pack("<i", len(entries)))
            for start, width, height, rgb in entries:
                handle.write(struct.pack("<qii", start, width, height) + rgb)
    except Exception:
        try:
            os.unlink(path)
        except OSError:
            pass
        raise
    if " " in path or "\t" in path:
        # GENI carries the file as one space-delimited token.
        try:
            os.unlink(path)
        except OSError:
            pass
        raise VisionError("the DSI temp path contains whitespace; choose --vision-tmp-dir without spaces")
    return out, path
