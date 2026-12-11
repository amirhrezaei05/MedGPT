"""Multimodal document-ingestion primitives.

The package currently provides visual-asset metadata and persistent storage.
Document-specific extraction is added in subsequent implementation phases.
"""

from nano_notebooklm.ingest.multimodal.models import (
    FigureAsset,
    FigureManifest,
    FigureOccurrence,
)
from nano_notebooklm.ingest.multimodal.registry import FigureRegistry

__all__ = [
    "FigureAsset",
    "FigureManifest",
    "FigureOccurrence",
    "FigureRegistry",
]
