"""Tests for OCR routing, second-opinion voting and the result cache."""

import numpy as np
import pytest

from idp.ocr import router
from idp.ocr.base import OCREngine
from idp.pipeline import DocumentPipeline, PipelineOptions, clear_cache
from idp.schemas import OCRLine, OCRWord


class FakeEngine(OCREngine):
    """Returns a fixed reading for every crop."""

    def __init__(self, name, text, conf):
        self.name, self.text, self.conf = name, text, conf

    def read_words(self, image):
        return [OCRWord(self.text, self.conf, (0, 0, 40, 10))]


def _weak_line(text="Total: 73,E 652.12", conf=0.5):
    return OCRLine([OCRWord(text, conf, (10, 10, 200, 30))])


def test_auto_prefers_rapidocr_for_english(monkeypatch):
    monkeypatch.setattr(router, "available_engines",
                        lambda: ["rapidocr", "easyocr"])
    assert router.choose_engine("auto", ["en"]) == "rapidocr"
    # Hindi is not in RapidOCR's bundled model -> EasyOCR
    assert router.choose_engine("auto", ["en", "hi"]) == "easyocr"


def test_unknown_or_missing_engine_is_rejected(monkeypatch):
    monkeypatch.setattr(router, "available_engines", lambda: ["easyocr"])
    with pytest.raises(router.OCRError):
        router.choose_engine("tesseract", ["en"])
    with pytest.raises(router.OCRError):
        router.choose_engine("magic", ["en"])


def test_second_opinions_that_agree_replace_a_weak_line():
    image = np.full((60, 300), 255, np.uint8)
    lines = [_weak_line()]
    primary = FakeEngine("rapidocr", "Total: 73,652.12", 0.8)
    secondary = FakeEngine("easyocr", "Total:  73,652.12", 0.6)
    assert router.reread_low_confidence(lines, image, primary,
                                        secondary) == 1
    assert lines[0].text == "Total: 73,652.12"
    assert lines[0].confidence >= 0.9  # agreement raises confidence


def test_disagreeing_less_confident_rereads_keep_original():
    image = np.full((60, 300), 255, np.uint8)
    lines = [_weak_line(conf=0.7)]
    primary = FakeEngine("rapidocr", "something else", 0.4)
    secondary = FakeEngine("easyocr", "another thing", 0.3)
    assert router.reread_low_confidence(lines, image, primary,
                                        secondary) == 0
    assert lines[0].text == "Total: 73,E 652.12"


def test_confident_lines_are_not_reread():
    image = np.full((60, 300), 255, np.uint8)
    lines = [_weak_line(conf=0.99)]
    engine = FakeEngine("rapidocr", "changed", 1.0)
    assert router.reread_low_confidence(lines, image, engine, None) == 0


def test_identical_upload_is_served_from_cache(invoice_pdf):
    clear_cache()
    pipeline = DocumentPipeline(PipelineOptions(doc_type="invoice"))
    first = pipeline.process("a.pdf", invoice_pdf)
    second = pipeline.process("b.pdf", invoice_pdf)
    assert not first.debug.get("cache_hit")
    assert second.debug["cache_hit"] and second.filename == "b.pdf"
    assert second.field_map() == first.field_map()
    assert set(first.timings) >= {"ingestion", "preprocess_ocr", "ner",
                                  "extraction", "validation"}
    # changing an option must not reuse the cached result
    other = DocumentPipeline(PipelineOptions(doc_type="report")).process(
        "c.pdf", invoice_pdf)
    assert not other.debug.get("cache_hit")
