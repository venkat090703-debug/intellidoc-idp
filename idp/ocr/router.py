"""Route each page to the best available OCR engine.

Routing rules (engine = "auto"):

1. A digital PDF page with a text layer -> ``pdf-text`` (exact text,
   no OCR needed, confidence 1.0).
2. Otherwise Tesseract when its binary is installed (fast on CPU).
3. Otherwise EasyOCR (deep learning, no system dependency).

A specific engine name ("easyocr" / "tesseract") forces that engine for
image pages; digital PDF pages still use their text layer.
"""

from __future__ import annotations

from idp.config import settings
from idp.ingestion import LoadedPage
from idp.ocr.base import OCREngine, OCRError, group_into_lines
from idp.ocr.easyocr_engine import EasyOCREngine
from idp.ocr.tesseract_engine import TesseractEngine, tesseract_available
from idp.preprocessing import PreprocessOptions, preprocess
from idp.schemas import OCRWord, PageResult


def _easyocr_installed() -> bool:
    try:
        import easyocr  # noqa: F401
    except ImportError:
        return False
    return True


def available_engines() -> list[str]:
    """Names of the OCR engines that can run in this environment."""
    engines = []
    if tesseract_available():
        engines.append("tesseract")
    if _easyocr_installed():
        engines.append("easyocr")
    return engines


def get_engine(name: str = "auto",
               languages: list[str] | None = None) -> OCREngine:
    """Return an OCR engine instance.

    Args:
        name: ``auto``, ``tesseract`` or ``easyocr``.
        languages: ISO language codes, e.g. ``["en", "hi"]``.

    Raises:
        OCRError: If the requested engine (or any engine) is unavailable.
    """
    languages = languages or settings.ocr_languages
    name = (name or "auto").lower()
    available = available_engines()
    if name == "auto":
        if not available:
            raise OCRError("No OCR engine is installed. Install EasyOCR "
                           "('pip install easyocr') or Tesseract.")
        name = available[0]
    if name == "tesseract":
        if "tesseract" not in available:
            raise OCRError("Tesseract is not installed on this machine.")
        return TesseractEngine(languages)
    if name == "easyocr":
        if "easyocr" not in available:
            raise OCRError("EasyOCR is not installed on this machine.")
        return EasyOCREngine(languages)
    raise OCRError(f"Unknown OCR engine '{name}'.")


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
            ) -> tuple[PageResult, dict]:
    """OCR one page using the routing rules above.

    Args:
        page: A loaded page (image and optional text layer).
        engine_name: ``auto``, ``tesseract`` or ``easyocr``.
        languages: OCR languages.
        options: Preprocessing options for image pages.

    Returns:
        ``(page_result, preprocessing_steps)`` - the steps dictionary is
        empty for text-layer pages.
    """
    if page.has_text_layer:
        return _text_layer_result(page), {}
    engine = get_engine(engine_name, languages)
    prep = preprocess(page.image, options)
    lines = engine.read_lines(prep.image)
    height, width = prep.image.shape[:2]
    result = PageResult(page_number=page.page_number, engine=engine.name,
                        lines=lines, width=width, height=height,
                        skew_angle=prep.skew_angle)
    return result, prep.steps
