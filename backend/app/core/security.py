"""Security helpers: API key check, filename sanitizing, safe archive extraction, image validation."""
from __future__ import annotations

import hmac
import io
import re
import stat
import unicodedata
import zipfile
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Iterator

from app.core.exceptions import PayloadTooLarge, SecurityViolation

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
_SAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


def check_api_key(expected: str | None, provided: str | None) -> bool:
    if not expected:
        return True
    if not provided:
        return False
    return hmac.compare_digest(expected.encode(), provided.encode())


def sanitize_filename(name: str, max_length: int = 120) -> str:
    """Strip directories and unsafe characters from a user-provided file name."""
    name = unicodedata.normalize("NFKC", name).replace("\\", "/").split("/")[-1]
    name = _SAFE_CHARS.sub("_", name).strip("._") or "file"
    if len(name) > max_length:
        stem, dot, ext = name.rpartition(".")
        name = (stem[: max_length - len(ext) - 1] + "." + ext) if dot else name[:max_length]
    return name


def safe_relative_path(raw: str) -> PurePosixPath:
    """Normalize an archive member path and reject traversal / absolute paths."""
    raw = raw.replace("\\", "/")
    if raw.startswith("/") or re.match(r"^[A-Za-z]:", raw):
        raise SecurityViolation(f"Absolute path in archive: {raw!r}")
    parts = [p for p in raw.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise SecurityViolation(f"Path traversal in archive: {raw!r}")
    if not parts:
        raise SecurityViolation("Empty path in archive")
    return PurePosixPath(*parts)


def is_image_name(name: str) -> bool:
    return PurePosixPath(name.lower()).suffix in IMAGE_EXTENSIONS


@dataclass(frozen=True)
class ArchiveMember:
    path: PurePosixPath
    data: bytes


def iter_zip_members(
    data: bytes | io.BufferedIOBase,
    *,
    max_files: int,
    max_total_bytes: int,
    max_ratio: float = 200.0,
) -> Iterator[ArchiveMember]:
    """Yield regular files from a ZIP archive, guarding against zip-slip, symlinks and zip bombs.

    Nothing is written to disk here: the caller decides where validated content goes.
    """
    source = io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else data
    try:
        archive = zipfile.ZipFile(source)
    except zipfile.BadZipFile as exc:
        raise SecurityViolation("Invalid ZIP archive") from exc
    with archive:
        infos = [i for i in archive.infolist() if not i.is_dir()]
        if len(infos) > max_files:
            raise PayloadTooLarge(f"Archive contains {len(infos)} files (limit {max_files})")
        declared = sum(i.file_size for i in infos)
        if declared > max_total_bytes:
            raise PayloadTooLarge(f"Archive expands to {declared} bytes (limit {max_total_bytes})")
        total = 0
        for info in infos:
            mode = (info.external_attr >> 16) & 0o170000
            if mode and stat.S_ISLNK(mode):
                raise SecurityViolation(f"Symlink in archive: {info.filename!r}")
            path = safe_relative_path(info.filename)
            if path.parts[0] == "__MACOSX" or path.name.startswith("._"):
                continue
            if info.compress_size and info.file_size / max(info.compress_size, 1) > max_ratio:
                raise SecurityViolation(f"Suspicious compression ratio for {info.filename!r}")
            with archive.open(info) as fh:
                # Read with an explicit cap: never trust the declared size alone.
                content = fh.read(info.file_size + 1)
            if len(content) > info.file_size:
                raise SecurityViolation(f"Size mismatch for {info.filename!r}")
            total += len(content)
            if total > max_total_bytes:
                raise PayloadTooLarge("Archive expands beyond the configured limit")
            yield ArchiveMember(path=path, data=content)


def validate_image_bytes(data: bytes, max_pixels: int) -> tuple[int, int, str]:
    """Fully decode an image to prove it is a real image. Returns (width, height, format)."""
    from PIL import Image, UnidentifiedImageError

    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
        with Image.open(io.BytesIO(data)) as img:
            width, height = img.size
            fmt = (img.format or "").lower()
            img.load()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise SecurityViolation(f"Not a valid image: {exc}") from exc
    if width * height > max_pixels:
        raise PayloadTooLarge("Image too large")
    return width, height, fmt
