"""Tesseract engine (classic LSTM OCR, fast on CPU)."""

from __future__ import annotations

import shutil

import numpy as np

from idp.config import settings
from idp.ocr.base import OCREngine, OCRError
from idp.schemas import OCRWord

# ISO 639-1 codes used in the UI -> Tesseract language pack names.
TESSERACT_LANGS = {"en": "eng", "hi": "hin", "ta": "tam", "te": "tel",
                   "kn": "kan", "ml": "mal", "mr": "mar", "bn": "ben",
                   "fr": "fra", "de": "deu", "es": "spa"}


def tesseract_available() -> bool:
    """Return True when pytesseract and the tesseract binary exist."""
    try:
        import pytesseract
    except ImportError:
        return False
    if settings.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
        return True
    return shutil.which("tesseract") is not None


class TesseractEngine(OCREngine):
    """Wraps :func:`pytesseract.image_to_data` (word-level output)."""

    name = "tesseract"

    def __init__(self, languages: list[str] | None = None) -> None:
        """Configure the engine.

        Args:
            languages: ISO codes, mapped to Tesseract names
                (``en`` -> ``eng``).
        """
        codes = [TESSERACT_LANGS.get(lang, lang)
                 for lang in (languages or ["en"])]
        self.lang = "+".join(codes)

    def read_words(self, image: np.ndarray) -> list[OCRWord]:
        """Run Tesseract and return words with confidences in [0, 1]."""
        if not tesseract_available():
            raise OCRError("Tesseract binary not found. Install it "
                           "(apt install tesseract-ocr) or set "
                           "TESSERACT_CMD.")
        import pytesseract

        try:
            data = pytesseract.image_to_data(
                image, lang=self.lang, config="--psm 3",
                output_type=pytesseract.Output.DICT)
        except pytesseract.TesseractError as exc:
            raise OCRError(f"Tesseract failed: {exc}") from exc
        words = []
        for i, text in enumerate(data["text"]):
            conf = float(data["conf"][i])
            if not str(text).strip() or conf < 0:
                continue
            x, y = data["left"][i], data["top"][i]
            w, h = data["width"][i], data["height"][i]
            words.append(OCRWord(text=str(text).strip(),
                                 confidence=conf / 100.0,
                                 bbox=(x, y, x + w, y + h)))
        return words
