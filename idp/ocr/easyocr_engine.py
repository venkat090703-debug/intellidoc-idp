"""EasyOCR engine (deep learning: CRAFT detector + CRNN recogniser)."""

from __future__ import annotations

import threading

import numpy as np

from idp.ocr.base import OCREngine, OCRError
from idp.schemas import OCRWord

_READERS: dict[tuple[str, ...], object] = {}
_LOCK = threading.Lock()


def _get_reader(languages: tuple[str, ...]):
    """Load (once) and cache an EasyOCR reader for a language set."""
    with _LOCK:
        if languages not in _READERS:
            try:
                import easyocr
            except ImportError as exc:
                raise OCRError("EasyOCR is not installed. Run "
                               "'pip install easyocr'.") from exc
            try:
                _READERS[languages] = easyocr.Reader(
                    list(languages), gpu=False, verbose=False)
            except Exception as exc:  # download / model errors
                raise OCRError(f"Could not load EasyOCR for languages "
                               f"{list(languages)}: {exc}") from exc
        return _READERS[languages]


class EasyOCREngine(OCREngine):
    """Wraps :mod:`easyocr`; models are downloaded on first use."""

    name = "easyocr"

    def __init__(self, languages: list[str] | None = None) -> None:
        """Configure the engine.

        Args:
            languages: ISO language codes, e.g. ``["en", "hi"]``.
        """
        self.languages = tuple(languages or ["en"])

    def read_words(self, image: np.ndarray) -> list[OCRWord]:
        """Run detection + recognition and return text boxes."""
        reader = _get_reader(self.languages)
        try:
            # lower detection thresholds keep isolated single characters
            # (e.g. a "2" in a Qty column) that the defaults drop
            results = reader.readtext(image, paragraph=False,
                                      width_ths=0.5, decoder="greedy",
                                      min_size=5, text_threshold=0.6,
                                      low_text=0.3)
        except Exception as exc:
            raise OCRError(f"EasyOCR failed: {exc}") from exc
        words = []
        for points, text, conf in results:
            xs = [int(p[0]) for p in points]
            ys = [int(p[1]) for p in points]
            words.append(OCRWord(text=str(text).strip(),
                                 confidence=float(conf),
                                 bbox=(min(xs), min(ys), max(xs), max(ys))))
        return words
