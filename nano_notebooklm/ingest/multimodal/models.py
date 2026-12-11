"""Data models for persistent visual assets extracted from course documents.

These models deliberately describe *where an image came from*, not what it
means. Medical modality classification and interpretation belong to later
vision-analysis stages.
"""

from __future__ import annotations

from datetime import datetime, timezone
from math import isfinite
from pathlib import PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class FigureOccurrence(BaseModel):
    """One placement of an image in a source document.

    A single binary image can occur more than once in a document. Keeping
    placements separately prevents deduplication from losing page provenance.
    Coordinates use the source extractor's coordinate system (for example,
    PyMuPDF page coordinates); they are not normalized by this model.
    """

    model_config = ConfigDict(extra="forbid")

    occurrence_id: str = Field(min_length=1)
    page: int | None = Field(default=None, ge=1)
    slide: int | None = Field(default=None, ge=1)
    bbox: tuple[float, float, float, float] | None = None
    caption: str | None = None
    surrounding_text: str | None = None

    @field_validator("bbox")
    @classmethod
    def validate_bbox(
        cls, value: tuple[float, float, float, float] | None
    ) -> tuple[float, float, float, float] | None:
        if value is None:
            return value
        if not all(isfinite(v) for v in value):
            raise ValueError("bbox coordinates must be finite numbers")
        x0, y0, x1, y1 = value
        if x1 < x0 or y1 < y0:
            raise ValueError("bbox must be ordered as (x0, y0, x1, y1)")
        return value


class FigureAsset(BaseModel):
    """Persistent original image plus all known source-document placements."""

    model_config = ConfigDict(extra="forbid")

    asset_id: str = Field(min_length=1)
    course_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    source_file: str = Field(min_length=1)

    # POSIX-style path relative to artifacts/courses/<course_id>/.
    # The registry generates this value; callers must not use it as an
    # arbitrary filesystem destination.
    asset_path: str = Field(min_length=1)

    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    mime_type: Literal[
        "image/png",
        "image/jpeg",
        "image/gif",
        "image/tiff",
        "image/webp",
        "image/bmp",
        "image/jp2",
    ]
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    byte_size: int = Field(ge=1)
    extraction_method: str = Field(default="unknown", min_length=1)

    occurrences: list[FigureOccurrence] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("asset_path")
    @classmethod
    def validate_relative_asset_path(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or "\\" in value:
            raise ValueError("asset_path must be a safe relative path")
        return value

    @model_validator(mode="after")
    def validate_unique_occurrences(self) -> "FigureAsset":
        ids = [occurrence.occurrence_id for occurrence in self.occurrences]
        if len(ids) != len(set(ids)):
            raise ValueError("occurrence_id values must be unique within an asset")
        return self


class FigureManifest(BaseModel):
    """Versioned per-document manifest stored alongside original assets."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = Field(default=1, ge=1)
    course_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    assets: list[FigureAsset] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="after")
    def validate_asset_ownership(self) -> "FigureManifest":
        for asset in self.assets:
            if asset.course_id != self.course_id:
                raise ValueError("asset course_id does not match manifest")
            if asset.document_id != self.document_id:
                raise ValueError("asset document_id does not match manifest")
        ids = [asset.asset_id for asset in self.assets]
        if len(ids) != len(set(ids)):
            raise ValueError("asset_id values must be unique within a manifest")
        return self
