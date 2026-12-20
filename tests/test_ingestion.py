"""Tests for upload validation and page loading."""

import io

import pytest
from PIL import Image

from idp.ingestion import IngestionError, load_document, validate_upload


def _png(width=200, height=100) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(buffer, "PNG")
    return buffer.getvalue()


def test_rejects_unsupported_extension():
    with pytest.raises(IngestionError, match="unsupported type"):
        validate_upload("notes.docx", b"PK\x03\x04")


def test_rejects_empty_file():
    with pytest.raises(IngestionError, match="empty"):
        validate_upload("scan.png", b"")


def test_rejects_wrong_signature():
    with pytest.raises(IngestionError, match="does not look like"):
        validate_upload("fake.pdf", b"hello world")


def test_rejects_oversized_file(monkeypatch):
    from idp import ingestion

    monkeypatch.setattr(ingestion.settings.__class__, "max_file_bytes",
                        property(lambda self: 10))
    with pytest.raises(IngestionError, match="limit"):
        validate_upload("scan.png", _png())


def test_loads_png_as_single_page():
    document = load_document("scan.png", _png())
    assert document.content_type == "image/png"
    assert len(document.pages) == 1
    assert document.pages[0].image.shape == (100, 200, 3)
    assert len(document.sha256) == 64


def test_rejects_tiny_image():
    with pytest.raises(IngestionError, match="too small"):
        load_document("dot.png", _png(10, 10))


def test_digital_pdf_keeps_text_layer(invoice_pdf):
    document = load_document("invoice.pdf", invoice_pdf)
    page = document.pages[0]
    assert page.has_text_layer
    assert any(w.text == "INV-2026-00123" for w in page.text_layer)


def test_corrupt_pdf_is_rejected():
    with pytest.raises(IngestionError):
        load_document("broken.pdf", b"%PDF-1.4 garbage")
