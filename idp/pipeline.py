"""End-to-end document pipeline (no persistence).

    bytes -> ingestion -> [per page: preprocessing -> OCR] -> cleaning
          -> classification -> NER -> field extraction -> validation

Use :class:`DocumentPipeline` directly for notebooks and scripts, or
``idp.service`` when results should also be stored.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field

from idp.classifier import classify
from idp.cleaning import clean_text
from idp.config import settings
from idp.extraction import extract_entities, extract_fields
from idp.ingestion import load_document
from idp.ocr import run_ocr
from idp.preprocessing import PreprocessOptions
from idp.schemas import DocumentResult, PageResult, ValidationIssue
from idp.validation import validate

log = logging.getLogger(__name__)


@dataclass
class PipelineOptions:
    """User-selectable options for one processing run."""

    ocr_engine: str = settings.ocr_engine
    languages: list[str] = field(
        default_factory=lambda: list(settings.ocr_languages))
    preprocess: PreprocessOptions = field(default_factory=PreprocessOptions)
    doc_type: str | None = None  # force a type instead of classifying
    use_spacy: bool = True
    use_transformer: bool = True
    review_threshold: float = settings.review_threshold


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def make_confidence_lookup(pages: list[PageResult]):
    """Return a function giving the OCR confidence of a value.

    The value is searched (ignoring case, spaces and punctuation) in the
    OCR lines; the confidence of the first containing line is returned,
    or the document mean when the value spans lines.
    """
    lines = [(_normalise(line.text), line.confidence)
             for page in pages for line in page.lines]
    confidences = [conf for _, conf in lines]
    mean = sum(confidences) / len(confidences) if confidences else 0.0

    def lookup(value: str) -> float:
        key = _normalise(value)
        if not key:
            return mean
        for text, conf in lines:
            if key in text:
                return conf
        return mean

    return lookup


class DocumentPipeline:
    """Runs every processing stage for a single document."""

    def __init__(self, options: PipelineOptions | None = None) -> None:
        self.options = options or PipelineOptions()

    def process(self, filename: str, data: bytes) -> DocumentResult:
        """Process one uploaded file.

        Args:
            filename: Original file name (extension decides the loader).
            data: Raw bytes of the file.

        Returns:
            A :class:`DocumentResult`. ``result.debug`` holds the page
            images and preprocessing steps for display.

        Raises:
            idp.ingestion.IngestionError: Invalid or unreadable upload.
            idp.ocr.OCRError: No usable OCR engine / OCR failure.
        """
        start = time.perf_counter()
        opts = self.options
        document = load_document(filename, data)

        pages: list[PageResult] = []
        debug: dict = {"steps": {}, "images": {}}
        for page in document.pages:
            result, steps = run_ocr(page, opts.ocr_engine, opts.languages,
                                    opts.preprocess)
            pages.append(result)
            debug["steps"][page.page_number] = steps
            # boxes are in the coordinates of the last preprocessing step
            debug["images"][page.page_number] = (
                list(steps.values())[-1] if steps else page.image)
        raw_text = "\n\n".join(p.text for p in pages)
        cleaned = clean_text(raw_text)

        if opts.doc_type:
            doc_type, type_conf = opts.doc_type, 1.0
        else:
            doc_type, type_conf = classify(cleaned)

        entities = extract_entities(cleaned, opts.use_spacy,
                                    opts.use_transformer)
        fields = extract_fields(doc_type, cleaned, entities,
                                make_confidence_lookup(pages))
        issues = validate(doc_type, fields, opts.review_threshold)
        if pages and all(not p.lines for p in pages):
            issues.insert(0, ValidationIssue(
                "document", "error", "No text was found. The image may be "
                "blank, too blurry or in an unsupported language."))

        elapsed = int((time.perf_counter() - start) * 1000)
        log.info("Processed %s as %s in %d ms", filename, doc_type, elapsed)
        return DocumentResult(
            filename=document.filename, doc_type=doc_type,
            doc_type_confidence=type_conf, pages=pages, raw_text=raw_text,
            cleaned_text=cleaned, fields=fields, issues=issues,
            entities=entities, processing_ms=elapsed,
            debug={**debug, "sha256": document.sha256,
                   "content_type": document.content_type,
                   "size_bytes": document.size_bytes})


def process_file(path: str, options: PipelineOptions | None = None,
                 ) -> DocumentResult:
    """Read a file from disk and run the pipeline (handy in notebooks)."""
    from pathlib import Path

    file_path = Path(path)
    return DocumentPipeline(options).process(file_path.name,
                                             file_path.read_bytes())
