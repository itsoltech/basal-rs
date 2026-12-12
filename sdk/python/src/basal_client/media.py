"""Inline media inputs and optional multipart files for /v1/basal."""

from base64 import b64encode
from collections.abc import Sequence
from io import BytesIO
import json
import mimetypes
from os import PathLike
from pathlib import Path
import re
from typing import BinaryIO, Literal

from .types import DecisionRequest, MediaInput

_FileSource = str | PathLike[str] | bytes | bytearray | memoryview | BinaryIO
MediaFile = _FileSource | tuple[_FileSource, str]
_Parts = list[tuple[str, tuple[str | None, bytes, str]]]
_MAX_BYTES = 20 * 1024 * 1024


def _media(kind: Literal["image", "audio"], data: bytes | str) -> MediaInput:
    if kind not in ("image", "audio"):
        raise ValueError("media type must be image or audio")
    if isinstance(data, bytes):
        data = b64encode(data).decode("ascii")
    if not isinstance(data, str) or not data.strip() or data[:8].lower().startswith(("http://", "https://")):
        raise ValueError("media data must be nonempty bytes, base64 or a data URL")
    return {"type": kind, "data": data}


def image(data: bytes | str) -> MediaInput:
    """An image encoded as bytes, base64 or a data URL; server validates the format."""
    return _media("image", data)


def audio(data: bytes | str) -> MediaInput:
    """Audio encoded as bytes, base64 or a data URL; server validates the format."""
    return _media("audio", data)


def _media_type(name: str, data: bytes) -> str | None:
    guessed = mimetypes.guess_type(name)[0] if name else None
    if guessed and guessed.startswith(("image/", "audio/")):
        return guessed
    for signature, content_type in (
        (b"\x89PNG\r\n\x1a\n", "image/png"), (b"\xff\xd8\xff", "image/jpeg"),
        (b"GIF8", "image/gif"), (b"BM", "image/bmp"), (b"II*\0", "image/tiff"), (b"MM\0*", "image/tiff"),
        (b"fLaC", "audio/flac"), (b"OggS", "audio/ogg"), (b"ID3", "audio/mpeg"),
        (b"\xff\xfb", "audio/mpeg"), (b"\xff\xf3", "audio/mpeg"), (b"\xff\xf2", "audio/mpeg"),
    ):
        if data.startswith(signature):
            return content_type
    if data.startswith(b"RIFF"):
        return {b"WAVE": "audio/wav", b"WEBP": "image/webp"}.get(data[8:12])
    if data[4:8] == b"ftyp":
        brand = data[8:12]
        if brand in (b"avif", b"avis"):
            return "image/avif"
        if brand in (b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx"):
            return "image/heic"
        if brand in (b"mif1", b"msf1"):
            return "image/heif"
    return None


def _read_file(stream: BinaryIO) -> bytes:
    # A binary stream may return fewer bytes than requested before EOF.
    buffer = BytesIO()
    while buffer.tell() <= _MAX_BYTES:
        chunk = stream.read(min(_MAX_BYTES + 1 - buffer.tell(), 64 * 1024))
        if not isinstance(chunk, bytes):
            raise TypeError("media files must be opened in binary mode")
        if not chunk:
            break
        buffer.write(chunk)
    return buffer.getvalue()


def _media_part(index: int, item: MediaFile) -> tuple[str, bytes, str]:
    content_type = None
    if isinstance(item, tuple):
        item, content_type = item
    name = ""
    if isinstance(item, (str, PathLike)):
        path = Path(item)
        name = path.name
        with path.open("rb") as stream:
            data = _read_file(stream)
    elif isinstance(item, (bytes, bytearray, memoryview)):
        if memoryview(item).nbytes > _MAX_BYTES:
            raise ValueError("each media file must be at most 20 MiB")
        data = bytes(item)
    else:
        if not callable(getattr(item, "read", None)):
            raise TypeError("expected a path, bytes or binary file")
        data = _read_file(item)
        if isinstance(filename := getattr(item, "name", None), str):
            name = Path(filename).name
    if not 0 < len(data) <= _MAX_BYTES:
        raise ValueError("each media file must contain 1 byte to 20 MiB")
    if content_type is None:
        content_type = _media_type(name, data)
    if not isinstance(content_type, str) or not re.fullmatch(r"(?:image|audio)/[A-Za-z0-9.+_-]+", content_type):
        raise ValueError(f'files[{index}] requires an image or audio type, e.g. (file, "image/png")')
    # The server needs only the content type. Keep local file names private.
    return f"media{index}", data, content_type


def _multipart(request: DecisionRequest, files: Sequence[MediaFile]) -> _Parts:
    if isinstance(files, (str, bytes, bytearray, memoryview)):
        raise TypeError("files must be a sequence of media files")
    if len(files) + len(request.get("media") or []) > 8:
        raise ValueError("media and files may contain at most 8 inputs in total")
    body = json.dumps(request, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    parts: _Parts = [("request", (None, body, "application/json"))]
    for index, item in enumerate(files):
        parts.append(("media", _media_part(index, item)))
    return parts
