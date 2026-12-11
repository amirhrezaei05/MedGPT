"""Persistent registry for original visual assets extracted from documents.

Storage layout (relative to artifacts_dir)::

    courses/<course_id>/figures/<document_id>/
        manifest.json
        original/<asset_id>.<extension>

The registry stores original image bytes and a JSON manifest. It does not
perform image decoding, OCR, medical classification, or figure/text matching.
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from nano_notebooklm.ingest.multimodal.models import (
    FigureAsset,
    FigureManifest,
    FigureOccurrence,
)


_ALLOWED_MIME_EXTENSIONS: dict[str, str] = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/gif": ".gif",
    "image/tiff": ".tiff",
    "image/webp": ".webp",
    "image/bmp": ".bmp",
    "image/jp2": ".jp2",
}

_MIME_ALIASES = {
    "image/jpg": "image/jpeg",
    "image/x-png": "image/png",
    "image/x-tiff": "image/tiff",
}


def _safe_segment(value: str, field_name: str) -> str:
    """Validate a single path segment without restricting course naming."""
    if (
        not value
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
        or "\x00" in value
        or any(ord(char) < 32 for char in value)
    ):
        raise ValueError(f"{field_name} must be a simple path-safe identifier")
    return value


def _sniff_mime(data: bytes) -> str | None:
    """Identify common raster formats from their signatures, without Pillow."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data.startswith((b"II*\x00", b"MM\x00*")):
        return "image/tiff"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith(b"BM"):
        return "image/bmp"
    if len(data) >= 12 and data[4:12] == b"jP  \r\n\x87\n":
        return "image/jp2"
    return None


def _atomic_write(path: Path, data: bytes) -> None:
    """Write bytes via a same-directory temporary file and atomic replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _occurrence_id(
    *,
    page: int | None,
    slide: int | None,
    bbox: tuple[float, float, float, float] | None,
    caption: str | None,
) -> str:
    identity = json.dumps(
        {
            "page": page,
            "slide": slide,
            "bbox": bbox,
            "caption": caption.strip() if caption else None,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]


class FigureRegistry:
    """Store original image assets and per-document metadata manifests.

    Args:
        artifacts_dir: Same root passed to ``KBStore`` (normally the
            configured ARTIFACTS_DIR), not the course input directory.

    The first implementation is synchronous and intended to be called from
    the existing ingestion worker. Writes are atomic, but callers should avoid
    concurrent writes to the same document manifest until a locking strategy
    is added in a later phase.
    """

    def __init__(self, artifacts_dir: str | Path):
        self.artifacts_dir = Path(artifacts_dir).expanduser().resolve()

    def _course_root(self, course_id: str) -> Path:
        course_id = _safe_segment(course_id, "course_id")
        return self.artifacts_dir / "courses" / course_id

    def _document_root(self, course_id: str, document_id: str) -> Path:
        document_id = _safe_segment(document_id, "document_id")
        return self._course_root(course_id) / "figures" / document_id

    def manifest_path(self, course_id: str, document_id: str) -> Path:
        return self._document_root(course_id, document_id) / "manifest.json"

    def load_manifest(self, course_id: str, document_id: str) -> FigureManifest:
        """Load a document manifest, or return an empty one if absent."""
        path = self.manifest_path(course_id, document_id)
        if not path.exists():
            return FigureManifest(course_id=course_id, document_id=document_id)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            return FigureManifest.model_validate(payload)
        except (OSError, json.JSONDecodeError, ValidationError) as exc:
            raise ValueError(f"Could not read figure manifest {path}: {exc}") from exc

    def register_bytes(
        self,
        *,
        course_id: str,
        document_id: str,
        source_file: str,
        data: bytes,
        mime_type: str | None = None,
        page: int | None = None,
        slide: int | None = None,
        bbox: tuple[float, float, float, float] | None = None,
        caption: str | None = None,
        surrounding_text: str | None = None,
        extraction_method: str = "unknown",
        width: int | None = None,
        height: int | None = None,
    ) -> FigureAsset:
        """Persist an image and register its placement in a document.

        Identical bytes within the same document share one stored asset. Each
        distinct page/slide placement is retained in ``occurrences``.
        """
        _safe_segment(course_id, "course_id")
        _safe_segment(document_id, "document_id")
        if not source_file or not source_file.strip():
            raise ValueError("source_file must not be empty")
        if not isinstance(data, bytes) or not data:
            raise ValueError("data must be non-empty bytes")

        detected = _sniff_mime(data)
        requested = _MIME_ALIASES.get(mime_type or "", mime_type)
        if requested is None:
            guessed, _ = mimetypes.guess_type(source_file)
            requested = _MIME_ALIASES.get(guessed or "", guessed)
        final_mime = detected or requested
        if final_mime not in _ALLOWED_MIME_EXTENSIONS:
            raise ValueError(
                "Unsupported or unrecognized raster image format; "
                "provide a supported image byte stream (PNG, JPEG, GIF, TIFF, WEBP, BMP, JP2)"
            )
        if requested and requested in _ALLOWED_MIME_EXTENSIONS and detected and requested != detected:
            raise ValueError(
                f"Provided mime_type {requested!r} does not match image bytes ({detected!r})"
            )

        digest = hashlib.sha256(data).hexdigest()
        asset_id = "fig_" + hashlib.sha256(
            f"{document_id}:{digest}".encode("utf-8")
        ).hexdigest()[:20]
        occurrence = FigureOccurrence(
            occurrence_id=_occurrence_id(page=page, slide=slide, bbox=bbox, caption=caption),
            page=page,
            slide=slide,
            bbox=bbox,
            caption=caption,
            surrounding_text=surrounding_text,
        )

        manifest = self.load_manifest(course_id, document_id)
        existing = next((item for item in manifest.assets if item.asset_id == asset_id), None)

        if existing is None:
            extension = _ALLOWED_MIME_EXTENSIONS[final_mime]
            relative_path = Path("figures") / document_id / "original" / f"{asset_id}{extension}"
            asset_path = relative_path.as_posix()
            absolute_asset_path = self._course_root(course_id) / relative_path
            _atomic_write(absolute_asset_path, data)
            asset = FigureAsset(
                asset_id=asset_id,
                course_id=course_id,
                document_id=document_id,
                source_file=source_file,
                asset_path=asset_path,
                sha256=digest,
                mime_type=final_mime,
                width=width,
                height=height,
                byte_size=len(data),
                extraction_method=extraction_method or "unknown",
                occurrences=[occurrence],
            )
            manifest.assets.append(asset)
        else:
            # Do not create a second binary for the same content in this
            # document. Preserve every distinct placement as an occurrence.
            if existing.sha256 != digest:
                raise RuntimeError("asset ID collision: stored hash does not match")
            known = {item.occurrence_id for item in existing.occurrences}
            if occurrence.occurrence_id not in known:
                existing.occurrences.append(occurrence)
            else:
                for index, old in enumerate(existing.occurrences):
                    if old.occurrence_id == occurrence.occurrence_id:
                        existing.occurrences[index] = old.model_copy(
                            update={
                                "caption": occurrence.caption or old.caption,
                                "surrounding_text": occurrence.surrounding_text or old.surrounding_text,
                            }
                        )
                        break
            if existing.width is None and width is not None:
                existing.width = width
            if existing.height is None and height is not None:
                existing.height = height
            if existing.extraction_method == "unknown" and extraction_method:
                existing.extraction_method = extraction_method
            existing.updated_at = datetime.now(timezone.utc)
            asset = existing

        manifest.updated_at = datetime.now(timezone.utc)
        self._save_manifest(manifest, self.manifest_path(course_id, document_id))
        return asset

    def get_asset(self, course_id: str, document_id: str, asset_id: str) -> FigureAsset | None:
        """Return one asset from a document manifest, if present."""
        _safe_segment(asset_id, "asset_id")
        manifest = self.load_manifest(course_id, document_id)
        return next((item for item in manifest.assets if item.asset_id == asset_id), None)

    def list_assets(self, course_id: str, document_id: str) -> list[FigureAsset]:
        """Return all registered assets for one document."""
        return list(self.load_manifest(course_id, document_id).assets)

    def asset_file_path(self, course_id: str, asset: FigureAsset) -> Path:
        """Resolve a registry-generated relative path under the course root."""
        if asset.course_id != course_id:
            raise ValueError("asset belongs to a different course")
        relative = Path(asset.asset_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsafe asset_path")
        root = self._course_root(course_id).resolve()
        resolved = (root / relative).resolve()
        if not resolved.is_relative_to(root):
            raise ValueError("asset path escapes course artifact directory")
        return resolved

    @staticmethod
    def _save_manifest(manifest: FigureManifest, path: Path) -> None:
        payload = json.dumps(
            manifest.model_dump(mode="json"),
            ensure_ascii=False,
            indent=2,
        ).encode("utf-8")
        _atomic_write(path, payload)
