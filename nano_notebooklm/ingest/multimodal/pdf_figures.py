"""Extract original raster figures and their PDF-page context."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExtractedPDFFigure:
    data: bytes
    mime_type: str
    page: int
    bbox: tuple[float, float, float, float]
    width: int | None
    height: int | None
    caption: str | None
    surrounding_text: str | None


def extract_pdf_figures(filepath: str | Path) -> list[ExtractedPDFFigure]:
    """Return each placed raster image with its original page and nearby text.

    Vector artwork is preserved as a page snapshot when the page has drawing
    operations but no embedded raster images. Images smaller than 16 px in
    either dimension are ignored as likely masks or decorative artifacts.
    Repeated images remain separate placements; the registry deduplicates the
    bytes while preserving those placements.
    """
    import fitz

    doc = fitz.open(str(filepath))
    found: list[ExtractedPDFFigure] = []
    try:
        for page_index, page in enumerate(doc):
            page_figure_count = len(found)
            text_blocks = [
                (fitz.Rect(b[:4]), str(b[4]).strip())
                for b in page.get_text("blocks")
                if len(b) > 4 and isinstance(b[4], str) and b[4].strip()
            ]
            for image in page.get_images(full=True):
                xref = int(image[0])
                try:
                    extracted = doc.extract_image(xref)
                    width, height = int(extracted["width"]), int(extracted["height"])
                    if width < 16 or height < 16:
                        continue
                    data = extracted["image"]
                    mime = f"image/{extracted['ext'].lower()}"
                    if mime in {"image/jpg", "image/jpeg"}:
                        mime = "image/jpeg"
                    if mime not in {
                        "image/png", "image/jpeg", "image/gif", "image/tiff",
                        "image/webp", "image/bmp", "image/jp2",
                    }:
                        continue
                except (KeyError, ValueError, RuntimeError):
                    continue

                for rect in page.get_image_rects(xref):
                    if rect.is_empty or rect.is_infinite:
                        continue
                    nearby = []
                    for block_rect, text in text_blocks:
                        # Prefer captions sharing the figure's horizontal span
                        # and close vertically; retain nearby labels for ECGs.
                        overlap = max(0.0, min(rect.x1, block_rect.x1) - max(rect.x0, block_rect.x0))
                        horizontal = overlap / max(1.0, min(rect.width, block_rect.width))
                        vertical_gap = max(block_rect.y0 - rect.y1, rect.y0 - block_rect.y1, 0.0)
                        if vertical_gap <= max(48.0, rect.height * 0.25) and (horizontal >= 0.2 or block_rect.intersects(rect)):
                            nearby.append((vertical_gap, block_rect.y0 >= rect.y1, text))
                    nearby.sort(key=lambda item: (item[0], not item[1]))
                    context = " ".join(item[2] for item in nearby[:4]) or None
                    caption = next(
                        (item[2] for item in nearby if item[1] and len(item[2]) <= 240),
                        None,
                    )
                    found.append(ExtractedPDFFigure(
                        data=data,
                        mime_type=mime,
                        page=page_index + 1,
                        bbox=(float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)),
                        width=width,
                        height=height,
                        caption=caption,
                        surrounding_text=context,
                    ))

            # Vector-only ECG traces, chamber diagrams, and callout arrows
            # have no image xref. Preserve a page snapshot when such artwork
            # is present so those pages still have a visual asset.
            if len(found) == page_figure_count and page.get_drawings():
                pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                rect = page.rect
                page_text = " ".join(text for _, text in text_blocks) or None
                found.append(ExtractedPDFFigure(
                    data=pixmap.tobytes("png"),
                    mime_type="image/png",
                    page=page_index + 1,
                    bbox=(float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)),
                    width=pixmap.width,
                    height=pixmap.height,
                    caption="Rendered page visual (vector artwork)",
                    surrounding_text=page_text,
                ))
    finally:
        doc.close()
    return found
