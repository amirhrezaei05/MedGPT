"""Multimodal document-ingestion primitives."""

from nano_notebooklm.ingest.multimodal.models import (
    FigureAsset,
    FigureManifest,
    FigureOccurrence,
)
from nano_notebooklm.ingest.multimodal.registry import FigureRegistry
from nano_notebooklm.ingest.multimodal.pdf_figures import (
    ExtractedPDFFigure,
    extract_pdf_figures,
)

__all__ = [
    "FigureAsset",
    "FigureManifest",
    "FigureOccurrence",
    "FigureRegistry",
    "ExtractedPDFFigure",
    "extract_pdf_figures",
]
