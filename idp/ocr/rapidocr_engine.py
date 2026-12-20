"""RapidOCR engine: PaddleOCR (PP-OCR) models on ONNX Runtime.

Why it is the default English engine: its DBNet text detector is far
lighter than EasyOCR's CRAFT, so a page takes ~3 s on a laptop CPU
instead of ~30 s, and in our evaluation it is also more accurate (it
keeps dots, slashes and single digits that EasyOCR drops). The ONNX
models ship inside the pip package - nothing is downloaded at runtime
and no system install is needed.
"""

from __future__ import annotations

import logging
import threading

import numpy as np

from idp.ocr.base import OCREngine, OCRError
from idp.schemas import OCRWord

_ENGINE = None
_LOCK = threading.Lock()
# Languages the bundled recognition model reads (Latin script + Chinese).
SUPPORTED_LANGUAGES = {"en"}


def rapidocr_installed() -> bool:
    """Return True when the ``rapidocr`` package can be imported."""
    try:
        import rapidocr  # noqa: F401
    except ImportError:
        return False
    return True


def _get_engine():
    """Load (once) and cache the RapidOCR pipeline."""
    global _ENGINE
    with _LOCK:
        if _ENGINE is None:
            try:
                from rapidocr import RapidOCR

                # RapidOCR logs every model path at INFO level
                logging.getLogger("RapidOCR").setLevel(logging.WARNING)
                _ENGINE = RapidOCR(params={"Global.log_level": "warning"})
            except Exception as exc:  # missing package / broken model
                raise OCRError(f"Could not load RapidOCR: {exc}") from exc
        return _ENGINE


class RapidOCREngine(OCREngine):
    """Wraps :class:`rapidocr.RapidOCR` (detection + recognition)."""

    name = "rapidocr"

    def __init__(self, languages: list[str] | None = None) -> None:
        """Configure the engine.

        Args:
            languages: ISO language codes; RapidOCR uses the English/Chinese
                model, other scripts are routed to Tesseract/EasyOCR.
        """
        self.languages = languages or ["en"]

    def read_words(self, image: np.ndarray) -> list[OCRWord]:
        """Detect and recognise text boxes in ``image``."""
        engine = _get_engine()
        try:
            output = engine(image)
        except Exception as exc:
            raise OCRError(f"RapidOCR failed: {exc}") from exc
        if output.boxes is None or output.txts is None:
            return []  # blank page
        words = []
        for points, text, score in zip(output.boxes, output.txts,
                                       output.scores, strict=False):
            xs = [int(p[0]) for p in points]
            ys = [int(p[1]) for p in points]
            words.append(OCRWord(text=str(text).strip(),
                                 confidence=float(score),
                                 bbox=(min(xs), min(ys), max(xs), max(ys))))
        return words
