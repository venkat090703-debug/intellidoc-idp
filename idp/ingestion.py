"""Document ingestion: validate an upload and turn it into pages.

A *page* is either an image (numpy BGR array) or, for digital PDFs, the
words of the PDF text layer. The OCR router later decides which engine
handles which page.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from idp.config import settings

# File signatures ("magic bytes") - the extension alone can lie.
_MAGIC = {
    ".pdf": [b"%PDF"],
    ".png": [b"\x89PNG\r\n\x1a\n"],
    ".jpg": [b"\xff\xd8\xff"],
    ".jpeg": [b"\xff\xd8\xff"],
}
# A PDF page needs at least this many text-layer characters to skip OCR.
MIN_TEXT_LAYER_CHARS = 20


class IngestionError(ValueError):
    """Raised when an upload is rejected; the message is user-facing."""


@dataclass
class PdfWord:
    """A word from a PDF text layer, already scaled to image pixels."""

    text: str
    bbox: tuple[int, int, int, int]


@dataclass
class LoadedPage:
    """One page ready for OCR."""

    page_number: int
    image: np.ndarray  # BGR
    text_layer: list[PdfWord] = field(default_factory=list)

    @property
    def has_text_layer(self) -> bool:
        """True for digital PDF pages that carry real text."""
        chars = sum(len(w.text) for w in self.text_layer)
        return chars >= MIN_TEXT_LAYER_CHARS


@dataclass
class LoadedDocument:
    """A validated upload plus its pages."""

    filename: str
    content_type: str
    size_bytes: int
    sha256: str
    pages: list[LoadedPage]


def validate_upload(filename: str, data: bytes) -> str:
    """Check name, size and signature of an upload.

    Args:
        filename: Original file name (used for the extension).
        data: Raw file bytes.

    Returns:
        The normalised lower-case extension, e.g. ``".pdf"``.

    Raises:
        IngestionError: If the file is empty, too big, of an unsupported
            type, or its content does not match its extension.
    """
    ext = Path(filename).suffix.lower()
    if ext not in settings.allowed_extensions:
        allowed = ", ".join(settings.allowed_extensions)
        raise IngestionError(
            f"'{filename}': unsupported type '{ext or 'none'}'. "
            f"Allowed: {allowed}.")
    if not data:
        raise IngestionError(f"'{filename}' is empty.")
    if len(data) > settings.max_file_bytes:
        size_mb = len(data) / 1024 / 1024
        raise IngestionError(
            f"'{filename}' is {size_mb:.1f} MB; the limit is "
            f"{settings.max_file_mb:g} MB.")
    if not any(data.startswith(sig) for sig in _MAGIC[ext]):
        raise IngestionError(
            f"'{filename}' does not look like a real {ext} file.")
    return ext


def _pil_to_bgr(image: Image.Image) -> np.ndarray:
    """Convert a PIL image (any mode) to an OpenCV BGR array."""
    image = ImageOps.exif_transpose(image)  # honour phone-camera rotation
    rgb = np.array(image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _load_image(data: bytes, filename: str) -> list[LoadedPage]:
    """Decode a PNG/JPG upload into a single page."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            bgr = _pil_to_bgr(image)
    except (UnidentifiedImageError, OSError) as exc:
        raise IngestionError(f"'{filename}' cannot be read as an image: "
                             f"{exc}") from exc
    if min(bgr.shape[:2]) < 50:
        raise IngestionError(f"'{filename}' is too small to read "
                             f"({bgr.shape[1]}x{bgr.shape[0]} px).")
    return [LoadedPage(page_number=1, image=bgr)]


def _load_pdf(data: bytes, filename: str) -> list[LoadedPage]:
    """Render every PDF page and collect its text layer, if any."""
    import pymupdf as fitz  # imported lazily because it is heavy

    try:
        pdf = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:  # PyMuPDF raises several exception types
        raise IngestionError(f"'{filename}' is not a readable PDF: "
                             f"{exc}") from exc
    with pdf:
        if pdf.needs_pass:
            raise IngestionError(f"'{filename}' is password protected.")
        if pdf.page_count == 0:
            raise IngestionError(f"'{filename}' has no pages.")
        if pdf.page_count > settings.max_pages:
            raise IngestionError(
                f"'{filename}' has {pdf.page_count} pages; the limit is "
                f"{settings.max_pages}.")
        zoom = settings.pdf_render_dpi / 72.0
        pages = []
        for index, page in enumerate(pdf, start=1):
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom),
                                  alpha=False)
            rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, pix.n)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            words = [
                PdfWord(text=w[4], bbox=(int(w[0] * zoom), int(w[1] * zoom),
                                         int(w[2] * zoom), int(w[3] * zoom)))
                for w in page.get_text("words") if w[4].strip()]
            pages.append(LoadedPage(page_number=index, image=bgr,
                                    text_layer=words))
    return pages


def load_document(filename: str, data: bytes) -> LoadedDocument:
    """Validate an upload and load all of its pages.

    Args:
        filename: Original file name.
        data: Raw file bytes.

    Returns:
        A :class:`LoadedDocument` with one :class:`LoadedPage` per page.

    Raises:
        IngestionError: When the file fails validation or cannot be read.
    """
    ext = validate_upload(filename, data)
    if ext == ".pdf":
        pages = _load_pdf(data, filename)
        content_type = "application/pdf"
    else:
        pages = _load_image(data, filename)
        content_type = "image/png" if ext == ".png" else "image/jpeg"
    return LoadedDocument(
        filename=Path(filename).name,
        content_type=content_type,
        size_bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        pages=pages,
    )
