"""Locate and open exported model packages (directory or .zip)."""
from __future__ import annotations

import atexit
import shutil
import stat
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from vision_runtime.exceptions import ModelLoadError
from vision_runtime.manifest import Manifest, load_manifest

MANIFEST_NAME = "manifest.json"
_MAX_UNCOMPRESSED = 8 * 1024**3  # 8 GiB safety cap


@dataclass
class ModelPackage:
    root: Path
    manifest: Manifest
    model_path: Path
    metadata: dict
    _tempdir: Path | None = None

    def cleanup(self) -> None:
        if self._tempdir and self._tempdir.exists():
            shutil.rmtree(self._tempdir, ignore_errors=True)


def _safe_member(name: str) -> PurePosixPath:
    name = name.replace("\\", "/")
    path = PurePosixPath(name)
    if name.startswith("/") or (len(name) > 1 and name[1] == ":") or ".." in path.parts:
        raise ModelLoadError(f"Unsafe path in model archive: {name!r}")
    return path


def extract_zip(archive: Path, target: Path) -> None:
    """Extract a zip archive, rejecting path traversal, absolute paths and symlinks."""
    try:
        zf = zipfile.ZipFile(archive)
    except zipfile.BadZipFile as exc:
        raise ModelLoadError(f"Not a valid zip archive: {archive}") from exc
    with zf:
        total = 0
        target = target.resolve()
        for info in zf.infolist():
            rel = _safe_member(info.filename)
            mode = (info.external_attr >> 16) & 0o170000
            if mode and stat.S_ISLNK(mode):
                raise ModelLoadError(f"Symlinks are not allowed in model archives: {info.filename!r}")
            dest = (target / Path(*rel.parts)).resolve() if rel.parts else target
            if dest != target and target not in dest.parents:
                raise ModelLoadError(f"Unsafe path in model archive: {info.filename!r}")
            if info.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            total += info.file_size
            if total > _MAX_UNCOMPRESSED:
                raise ModelLoadError("Model archive is too large once extracted")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, dest.open("wb") as out:
                shutil.copyfileobj(src, out)


def _find_root(directory: Path) -> Path:
    if (directory / MANIFEST_NAME).is_file():
        return directory
    children = [p for p in directory.iterdir() if not p.name.startswith((".", "__MACOSX"))]
    dirs = [p for p in children if p.is_dir()]
    if len(dirs) == 1 and (dirs[0] / MANIFEST_NAME).is_file():
        return dirs[0]
    raise ModelLoadError(
        f"No {MANIFEST_NAME} found in {directory} (expected at the root or inside a single top-level folder)"
    )


def open_package(path: str | Path) -> ModelPackage:
    path = Path(path).expanduser()
    if not path.exists():
        raise ModelLoadError(f"Model path does not exist: {path}")
    tempdir: Path | None = None
    if path.is_file():
        if path.name == MANIFEST_NAME:
            path = path.parent
        elif zipfile.is_zipfile(path):
            tempdir = Path(tempfile.mkdtemp(prefix="vision_runtime_"))
            atexit.register(shutil.rmtree, tempdir, True)
            extract_zip(path, tempdir)
            path = tempdir
        else:
            raise ModelLoadError(f"Expected a model directory, manifest.json or .zip archive, got: {path}")
    root = _find_root(path)
    manifest = load_manifest(root / MANIFEST_NAME)
    model_rel = _safe_member(manifest.model_file)
    model_path = (root / Path(*model_rel.parts)).resolve()
    if root.resolve() not in model_path.parents:
        raise ModelLoadError(f"model_file escapes the package directory: {manifest.model_file!r}")
    if not model_path.is_file():
        raise ModelLoadError(f"Model file {manifest.model_file!r} referenced by the manifest is missing in {root}")
    metadata: dict = {}
    meta_file = root / "metadata.json"
    if meta_file.is_file():
        import json

        try:
            metadata = json.loads(meta_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            metadata = {}
    return ModelPackage(root=root, manifest=manifest, model_path=model_path, metadata=metadata, _tempdir=tempdir)
