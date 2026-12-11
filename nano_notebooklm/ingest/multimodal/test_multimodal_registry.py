from __future__ import annotations

import json
from pathlib import Path

import pytest

from nano_notebooklm.ingest.multimodal import FigureRegistry


# Valid minimal PNG signature plus a small payload. The registry intentionally
# validates file type by signature, not by decoding pixel dimensions.
PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"phase-one-test-payload"


def test_register_writes_original_and_manifest(tmp_path: Path):
    registry = FigureRegistry(tmp_path)
    asset = registry.register_bytes(
        course_id="cardiology",
        document_id="doc1234567890abcd",
        source_file="lectures/week_01.pdf",
        data=PNG_BYTES,
        page=18,
        bbox=(10, 20, 300, 240),
        caption="Pericardial effusion",
        surrounding_text="Fluid may appear as an anechoic space.",
        extraction_method="pymupdf",
        width=640,
        height=480,
    )

    image_path = registry.asset_file_path("cardiology", asset)
    assert image_path.is_file()
    assert image_path.read_bytes() == PNG_BYTES
    assert asset.mime_type == "image/png"
    assert asset.width == 640
    assert asset.height == 480
    assert asset.occurrences[0].page == 18

    manifest_path = registry.manifest_path("cardiology", "doc1234567890abcd")
    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert saved["schema_version"] == 1
    assert saved["assets"][0]["sha256"] == asset.sha256


def test_duplicate_bytes_share_binary_but_keep_distinct_occurrences(tmp_path: Path):
    registry = FigureRegistry(tmp_path)
    first = registry.register_bytes(
        course_id="cardiology",
        document_id="doc1234567890abcd",
        source_file="lecture.pdf",
        data=PNG_BYTES,
        page=3,
        caption="Figure A",
    )
    second = registry.register_bytes(
        course_id="cardiology",
        document_id="doc1234567890abcd",
        source_file="lecture.pdf",
        data=PNG_BYTES,
        page=7,
        caption="Figure B",
    )

    assert first.asset_id == second.asset_id
    assert len(registry.list_assets("cardiology", "doc1234567890abcd")) == 1
    assert {item.page for item in second.occurrences} == {3, 7}
    assert registry.asset_file_path("cardiology", second).read_bytes() == PNG_BYTES


def test_repeated_same_occurrence_is_idempotent(tmp_path: Path):
    registry = FigureRegistry(tmp_path)
    kwargs = dict(
        course_id="cardiology",
        document_id="doc1234567890abcd",
        source_file="lecture.pdf",
        data=PNG_BYTES,
        page=3,
        bbox=(1, 2, 30, 40),
        caption="Figure A",
    )
    first = registry.register_bytes(**kwargs)
    second = registry.register_bytes(**kwargs)
    assert first.asset_id == second.asset_id
    assert len(second.occurrences) == 1


def test_rejects_path_traversal(tmp_path: Path):
    registry = FigureRegistry(tmp_path)
    with pytest.raises(ValueError, match="path-safe"):
        registry.register_bytes(
            course_id="../outside",
            document_id="doc1234567890abcd",
            source_file="lecture.pdf",
            data=PNG_BYTES,
        )


def test_rejects_unknown_or_non_image_bytes(tmp_path: Path):
    registry = FigureRegistry(tmp_path)
    with pytest.raises(ValueError, match="Unsupported or unrecognized"):
        registry.register_bytes(
            course_id="cardiology",
            document_id="doc1234567890abcd",
            source_file="notes.txt",
            data=b"this is not an image",
        )


def test_rejects_mime_signature_mismatch(tmp_path: Path):
    registry = FigureRegistry(tmp_path)
    with pytest.raises(ValueError, match="does not match"):
        registry.register_bytes(
            course_id="cardiology",
            document_id="doc1234567890abcd",
            source_file="lecture.png",
            data=PNG_BYTES,
            mime_type="image/jpeg",
        )


def test_rejects_invalid_bbox(tmp_path: Path):
    registry = FigureRegistry(tmp_path)
    with pytest.raises(ValueError, match="bbox"):
        registry.register_bytes(
            course_id="cardiology",
            document_id="doc1234567890abcd",
            source_file="lecture.png",
            data=PNG_BYTES,
            page=1,
            bbox=(10, 20, 5, 30),
        )
