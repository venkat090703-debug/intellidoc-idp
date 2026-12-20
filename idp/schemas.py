"""Data structures shared by every layer of the pipeline.

Plain dataclasses keep the core free of web-framework dependencies;
``to_dict`` methods give JSON-ready output for the API, the UI and the
database.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

BBox = tuple[int, int, int, int]  # x0, y0, x1, y1 in page-image pixels


def needs_attention(status: str, message: str = "") -> bool:
    """True for a field a human should check.

    Low-confidence (``review``) and rule-breaking (``invalid``) fields
    always count; ``missing`` counts only for required fields, which the
    validator marks with a message.
    """
    return status in {"review", "invalid"} or (status == "missing"
                                                and bool(message))


@dataclass
class OCRWord:
    """One recognised piece of text with its box and confidence (0-1)."""

    text: str
    confidence: float
    bbox: BBox


@dataclass
class OCRLine:
    """Words that sit on the same visual line, in reading order."""

    words: list[OCRWord]

    @property
    def text(self) -> str:
        """Line text. Big horizontal gaps become two spaces (columns)."""
        if not self.words:
            return ""
        parts = [self.words[0].text]
        for prev, word in zip(self.words, self.words[1:], strict=False):
            height = max(1, prev.bbox[3] - prev.bbox[1])
            gap = word.bbox[0] - prev.bbox[2]
            parts.append("  " if gap > 1.5 * height else " ")
            parts.append(word.text)
        return "".join(parts)

    @property
    def confidence(self) -> float:
        """Mean word confidence of the line."""
        if not self.words:
            return 0.0
        return sum(w.confidence for w in self.words) / len(self.words)

    @property
    def bbox(self) -> BBox:
        """Box that encloses every word of the line."""
        return (min(w.bbox[0] for w in self.words),
                min(w.bbox[1] for w in self.words),
                max(w.bbox[2] for w in self.words),
                max(w.bbox[3] for w in self.words))


@dataclass
class PageResult:
    """OCR output for one page."""

    page_number: int
    engine: str
    lines: list[OCRLine]
    width: int
    height: int
    skew_angle: float = 0.0
    rereads: int = 0  # low-confidence lines re-read by a second opinion

    @property
    def text(self) -> str:
        """Page text with one OCR line per text line."""
        return "\n".join(line.text for line in self.lines)

    @property
    def mean_confidence(self) -> float:
        """Mean word confidence over the page (0 when empty)."""
        words = [w for line in self.lines for w in line.words]
        if not words:
            return 0.0
        return sum(w.confidence for w in words) / len(words)


@dataclass
class ExtractedField:
    """One structured field pulled out of a document."""

    name: str
    value: Any
    confidence: float
    method: str  # rule | transformer | spacy | rule+model | heuristic
    status: str = "ok"  # ok | review | missing | invalid | verified
    page: int | None = None
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dictionary."""
        data = asdict(self)
        data["confidence"] = round(float(self.confidence), 3)
        return data


@dataclass
class ValidationIssue:
    """A business-rule problem found during post-processing."""

    field: str
    severity: str  # error | warning | info
    message: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-ready dictionary."""
        return asdict(self)


@dataclass
class DocumentResult:
    """Everything the pipeline produced for one uploaded document."""

    filename: str
    doc_type: str
    doc_type_confidence: float
    pages: list[PageResult]
    raw_text: str
    cleaned_text: str
    fields: list[ExtractedField]
    issues: list[ValidationIssue] = field(default_factory=list)
    entities: list[dict[str, Any]] = field(default_factory=list)
    processing_ms: int = 0
    document_id: str | None = None
    timings: dict[str, int] = field(default_factory=dict)  # ms per stage
    # In-memory only (never serialised): page images and preprocessing
    # steps for the UI, keyed by page number.
    debug: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def ocr_engine(self) -> str:
        """Engines used, e.g. ``easyocr`` or ``pdf-text+easyocr``."""
        engines = sorted({page.engine for page in self.pages})
        return "+".join(engines) if engines else "none"

    @property
    def needs_review(self) -> bool:
        """True when any field or rule needs a human to look at it."""
        return (any(needs_attention(f.status, f.message)
                    for f in self.fields)
                or any(i.severity == "error" for i in self.issues))

    @property
    def mean_ocr_confidence(self) -> float:
        """Average OCR confidence across all pages."""
        if not self.pages:
            return 0.0
        return sum(p.mean_confidence for p in self.pages) / len(self.pages)

    def field_map(self) -> dict[str, Any]:
        """Return ``{field name: value}`` for quick lookups and exports."""
        return {f.name: f.value for f in self.fields}

    def to_dict(self, include_boxes: bool = False) -> dict[str, Any]:
        """Return a JSON-ready summary (optionally with OCR boxes)."""
        data: dict[str, Any] = {
            "document_id": self.document_id,
            "filename": self.filename,
            "doc_type": self.doc_type,
            "doc_type_confidence": round(self.doc_type_confidence, 3),
            "ocr_engine": self.ocr_engine,
            "page_count": len(self.pages),
            "mean_ocr_confidence": round(self.mean_ocr_confidence, 3),
            "needs_review": self.needs_review,
            "processing_ms": self.processing_ms,
            "timings_ms": self.timings,
            "ocr_rereads": sum(p.rereads for p in self.pages),
            "fields": [f.to_dict() for f in self.fields],
            "issues": [i.to_dict() for i in self.issues],
            "entities": self.entities,
            "raw_text": self.raw_text,
            "cleaned_text": self.cleaned_text,
        }
        if include_boxes:
            data["pages"] = [
                {"page_number": p.page_number, "engine": p.engine,
                 "width": p.width, "height": p.height,
                 "skew_angle": p.skew_angle,
                 "lines": [{"text": ln.text,
                            "confidence": round(ln.confidence, 3),
                            "bbox": list(ln.bbox)} for ln in p.lines]}
                for p in self.pages]
        return data
