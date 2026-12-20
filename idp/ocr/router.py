"""Route each page to the best available OCR engine.

Routing rules (engine = "auto"):

1. A digital PDF page with a text layer -> ``pdf-text`` (exact text,
   no OCR needed, confidence 1.0).
2. English documents -> RapidOCR (PP-OCR on ONNX, ~10x faster than
   EasyOCR on CPU and more accurate in our evaluation).
3. Other languages, or when RapidOCR is missing -> Tesseract if its
   binary is installed, otherwise EasyOCR (80+ languages).

After the first pass, lines read with low confidence get a **second
opinion** (:func:`reread_low_confidence`): the line is cropped,
enlarged 2x and read again by the same engine and by a different one;
the reading most of the readers agree on wins.

A specific engine name forces that engine for image pages; digital PDF
pages still use their text layer.
"""

from __future__ import annotations

import re

import cv2
import numpy as np

from idp.config import settings
from idp.ingestion import LoadedPage
from idp.ocr.base import OCREngine, OCRError, group_into_lines
from idp.ocr.easyocr_engine import EasyOCREngine
from idp.ocr.rapidocr_engine import (SUPPORTED_LANGUAGES, RapidOCREngine,
                                     rapidocr_installed)
from idp.ocr.tesseract_engine import TesseractEngine, tesseract_available
from idp.preprocessing import PreprocessOptions, preprocess
from idp.schemas import OCRLine, OCRWord, PageResult

# Lines below this confidence are re-read (at most MAX_REREADS per page).
REREAD_THRESHOLD = 0.85
MAX_REREADS = 12
_ENGINES = {"rapidocr": RapidOCREngine, "tesseract": TesseractEngine,
            "easyocr": EasyOCREngine}


def _easyocr_installed() -> bool:
    try:
        import easyocr  # noqa: F401
    except ImportError:
        return False
    return True


def available_engines() -> list[str]:
    """Names of the OCR engines that can run here, fastest first."""
    engines = []
    if rapidocr_installed():
        engines.append("rapidocr")
    if tesseract_available():
        engines.append("tesseract")
    if _easyocr_installed():
        engines.append("easyocr")
    return engines


def choose_engine(name: str, languages: list[str]) -> str:
    """Resolve ``auto`` to a concrete engine name for these languages."""
    available = available_engines()
    name = (name or "auto").lower()
    if name != "auto":
        if name not in _ENGINES:
            raise OCRError(f"Unknown OCR engine '{name}'.")
        if name not in available:
            raise OCRError(f"OCR engine '{name}' is not installed here.")
        return name
    if not available:
        raise OCRError("No OCR engine is installed. Install RapidOCR "
                       "('pip install rapidocr'), EasyOCR or Tesseract.")
    latin_only = set(languages) <= SUPPORTED_LANGUAGES
    for candidate in available:
        if candidate == "rapidocr" and not latin_only:
            continue  # bundled model reads English/Chinese only
        return candidate
    return available[0]


def get_engine(name: str = "auto",
               languages: list[str] | None = None) -> OCREngine:
    """Return an OCR engine instance (see :func:`choose_engine`).

    Raises:
        OCRError: If the requested engine (or any engine) is unavailable.
    """
    languages = languages or settings.ocr_languages
    return _ENGINES[choose_engine(name, languages)](languages)


def second_opinion_engine(primary: str,
                          languages: list[str]) -> OCREngine | None:
    """A different installed engine for re-reading, or None."""
    for name in available_engines():
        if name == primary:
            continue
        if name == "rapidocr" and not set(languages) <= SUPPORTED_LANGUAGES:
            continue
        return _ENGINES[name](languages)
    return None


def _normalise(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def _read_crop(engine: OCREngine, image: np.ndarray, box, scale: float,
               ) -> OCRLine | None:
    """Read a (padded, enlarged) crop and map boxes back to the page."""
    x0, y0, x1, y1 = box
    pad = max(4, (y1 - y0) // 3)
    h, w = image.shape[:2]
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(w, x1 + pad), min(h, y1 + pad)
    crop = cv2.resize(image[y0:y1, x0:x1], None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_CUBIC)
    try:
        words = engine.read_words(crop)
    except OCRError:
        return None
    if not words:
        return None
    def back(bbox: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        return (int(x0 + bbox[0] / scale), int(y0 + bbox[1] / scale),
                int(x0 + bbox[2] / scale), int(y0 + bbox[3] / scale))

    mapped = [OCRWord(wd.text, wd.confidence, back(wd.bbox))
              for wd in words]
    return OCRLine(sorted(mapped, key=lambda wd: wd.bbox[0]))


def reread_low_confidence(lines: list[OCRLine], image: np.ndarray,
                          primary: OCREngine,
                          secondary: OCREngine | None) -> int:
    """Re-read weak lines and keep the reading the readers agree on.

    Candidates per weak line: the original reading, the primary engine
    on a 2x crop, and the secondary engine on the same crop. If two
    candidates give the same text (ignoring spaces/case) that text wins;
    otherwise the most confident candidate wins.

    Args:
        lines: OCR lines of a page (modified in place).
        image: The preprocessed page image the boxes refer to.
        primary: Engine that produced ``lines``.
        secondary: Optional different engine for a second opinion.

    Returns:
        Number of lines whose text was changed.
    """
    weak = sorted((i for i, ln in enumerate(lines)
                   if ln.confidence < REREAD_THRESHOLD),
                  key=lambda i: lines[i].confidence)[:MAX_REREADS]
    changed = 0
    for index in weak:
        original = lines[index]
        candidates = [original]
        for engine in (primary, secondary):
            if engine is not None:
                reading = _read_crop(engine, image, original.bbox, 2.0)
                if reading is not None:
                    candidates.append(reading)
        if len(candidates) == 1:
            continue
        keys = [_normalise(c.text) for c in candidates]
        voted = [c for c, k in zip(candidates, keys, strict=True)
                 if keys.count(k) >= 2]
        pool = voted or candidates
        best = max(pool, key=lambda c: c.confidence)
        if best is not original and best.text != original.text:
            if voted:  # agreement is strong evidence
                for word in best.words:
                    word.confidence = max(word.confidence,
                                          original.confidence, 0.9)
            lines[index] = best
            changed += 1
    return changed


def _text_layer_result(page: LoadedPage) -> PageResult:
    """Build a PageResult straight from a PDF text layer."""
    words = [OCRWord(text=w.text, confidence=1.0, bbox=w.bbox)
             for w in page.text_layer]
    height, width = page.image.shape[:2]
    return PageResult(page_number=page.page_number, engine="pdf-text",
                      lines=group_into_lines(words), width=width,
                      height=height)


def run_ocr(page: LoadedPage, engine_name: str = "auto",
            languages: list[str] | None = None,
            options: PreprocessOptions | None = None,
            second_opinion: bool = True) -> tuple[PageResult, dict]:
    """OCR one page using the routing rules above.

    Args:
        page: A loaded page (image and optional text layer).
        engine_name: ``auto``, ``rapidocr``, ``tesseract`` or ``easyocr``.
        languages: OCR languages.
        options: Preprocessing options for image pages.
        second_opinion: Re-read low-confidence lines (more accurate,
            a little slower on poor scans).

    Returns:
        ``(page_result, preprocessing_steps)`` - the steps dictionary is
        empty for text-layer pages.
    """
    if page.has_text_layer:
        return _text_layer_result(page), {}
    languages = languages or settings.ocr_languages
    engine = get_engine(engine_name, languages)
    prep = preprocess(page.image, options)
    lines = engine.read_lines(prep.image)
    rereads = 0
    if second_opinion and lines:
        rereads = reread_low_confidence(
            lines, prep.image, engine,
            second_opinion_engine(engine.name, languages))
    height, width = prep.image.shape[:2]
    result = PageResult(page_number=page.page_number, engine=engine.name,
                        lines=lines, width=width, height=height,
                        skew_angle=prep.skew_angle, rereads=rereads)
    return result, prep.steps
