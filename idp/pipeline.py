"""End-to-end document pipeline (no persistence).

    bytes -> ingestion -> [per page: preprocessing -> OCR] -> cleaning
          -> classification -> NER -> field extraction -> validation

Use :class:`DocumentPipeline` directly for notebooks and scripts, or
``idp.service`` when results should also be stored.
"""

from __future__ import annotations

import copy
import hashlib
import logging
import re
import threading
import time
from collections import OrderedDict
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
    second_opinion: bool = True  # re-read low-confidence OCR lines
    use_cache: bool = True  # reuse the result of an identical upload

    def cache_key(self, sha256: str) -> str:
        """Identity of (file content, options) for the result cache."""
        return f"{sha256}:{self!r}"


# Results of recent documents keyed by file hash + options. A re-upload
# of the same file (common when users retry) returns instantly.
_CACHE: OrderedDict[str, DocumentResult] = OrderedDict()
_CACHE_SIZE = 16  # results hold page images, keep memory bounded
_CACHE_LOCK = threading.Lock()


def clear_cache() -> None:
    """Forget all cached results (used by tests and the UI)."""
    with _CACHE_LOCK:
        _CACHE.clear()


def warm_up(languages: list[str] | None = None) -> dict[str, float]:
    """Load every model once so the first real document is fast.

    Loads the classifier, both NER models, the primary OCR engine and
    the second-opinion engine. Safe to call more than once.

    Returns:
        Seconds spent loading each component.
    """
    import numpy as np

    from idp.extraction.ner import get_spacy, get_transformer
    from idp.ocr.router import choose_engine, get_engine, second_opinion_engine

    languages = languages or list(settings.ocr_languages)
    timings: dict[str, float] = {}

    def timed(name, func):
        start = time.perf_counter()
        try:
            func()
        except Exception as exc:  # warm-up must never break the app
            log.warning("Warm-up of %s failed: %s", name, exc)
        timings[name] = round(time.perf_counter() - start, 2)

    blank = np.full((64, 256, 3), 255, np.uint8)
    timed("classifier", lambda: classify("invoice number total amount"))
    timed("transformer_ner", lambda: get_transformer().available)
    timed("spacy_ner", lambda: get_spacy().available)
    try:
        primary = choose_engine("auto", languages)
    except Exception:  # no engine installed at all
        return timings
    timed(f"ocr_{primary}",
          lambda: get_engine(primary, languages).read_words(blank))
    second = second_opinion_engine(primary, languages)
    if second is not None:
        timed(f"ocr_{second.name}", lambda: second.read_words(blank))
    return timings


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
        """Create a pipeline.

        Args:
            options: Processing options; defaults to :class:`PipelineOptions`.
        """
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
        timings: dict[str, int] = {}
        clock = [time.perf_counter()]

        def lap(stage: str) -> None:
            now = time.perf_counter()
            timings[stage] = int((now - clock[0]) * 1000)
            clock[0] = now

        key = opts.cache_key(hashlib.sha256(data).hexdigest())
        if opts.use_cache:
            with _CACHE_LOCK:
                cached = _CACHE.get(key)
                if cached is not None:
                    _CACHE.move_to_end(key)
            if cached is not None:
                result = copy.deepcopy(cached)
                result.filename = filename
                result.document_id = None
                result.debug["cache_hit"] = True
                result.debug["original_ms"] = cached.processing_ms
                result.processing_ms = int(
                    (time.perf_counter() - start) * 1000)
                result.timings = {"cache": result.processing_ms}
                log.info("Cache hit for %s", filename)
                return result

        document = load_document(filename, data)
        lap("ingestion")

        pages: list[PageResult] = []
        debug: dict = {"steps": {}, "images": {}}
        for page in document.pages:
            result, steps = run_ocr(page, opts.ocr_engine, opts.languages,
                                    opts.preprocess, opts.second_opinion)
            pages.append(result)
            debug["steps"][page.page_number] = steps
            # boxes are in the coordinates of the last preprocessing step
            debug["images"][page.page_number] = (
                list(steps.values())[-1] if steps else page.image)
        lap("preprocess_ocr")
        raw_text = "\n\n".join(p.text for p in pages)
        cleaned = clean_text(raw_text)
        lap("cleaning")

        if opts.doc_type:
            doc_type, type_conf = opts.doc_type, 1.0
        else:
            doc_type, type_conf = classify(cleaned)
        lap("classification")

        entities = extract_entities(cleaned, opts.use_spacy,
                                    opts.use_transformer)
        lap("ner")
        fields = extract_fields(doc_type, cleaned, entities,
                                make_confidence_lookup(pages))
        lap("extraction")
        issues = validate(doc_type, fields, opts.review_threshold)
        if pages and all(not p.lines for p in pages):
            issues.insert(0, ValidationIssue(
                "document", "error", "No text was found. The image may be "
                "blank, too blurry or in an unsupported language."))
        lap("validation")

        elapsed = int((time.perf_counter() - start) * 1000)
        log.info("Processed %s as %s in %d ms", filename, doc_type, elapsed)
        result = DocumentResult(
            filename=document.filename, doc_type=doc_type,
            doc_type_confidence=type_conf, pages=pages, raw_text=raw_text,
            cleaned_text=cleaned, fields=fields, issues=issues,
            entities=entities, processing_ms=elapsed, timings=timings,
            debug={**debug, "sha256": document.sha256,
                   "content_type": document.content_type,
                   "size_bytes": document.size_bytes})
        if opts.use_cache:
            with _CACHE_LOCK:
                _CACHE[key] = copy.deepcopy(result)
                while len(_CACHE) > _CACHE_SIZE:
                    _CACHE.popitem(last=False)
        return result


def process_file(path: str, options: PipelineOptions | None = None,
                 ) -> DocumentResult:
    """Read a file from disk and run the pipeline (handy in notebooks)."""
    from pathlib import Path

    file_path = Path(path)
    return DocumentPipeline(options).process(file_path.name,
                                             file_path.read_bytes())
