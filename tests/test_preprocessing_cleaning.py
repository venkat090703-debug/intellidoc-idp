"""Tests for OpenCV preprocessing and text cleaning."""

import cv2
import numpy as np
import pytest

from idp.cleaning import clean_text, fix_digit_confusions
from idp.preprocessing import (PreprocessOptions, estimate_skew, preprocess,
                               resize_for_ocr, rotate)


def _text_page() -> np.ndarray:
    page = np.full((900, 1200), 255, np.uint8)
    for i in range(14):
        cv2.putText(page, "INVOICE NUMBER 12345 TOTAL AMOUNT DUE",
                    (60, 80 + i * 55), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 2)
    return page


@pytest.mark.parametrize("angle", [-3.0, 0.0, 2.5])
def test_deskew_recovers_rotation(angle):
    skewed = rotate(_text_page(), angle)
    # rotating back by the estimate must undo the skew
    assert estimate_skew(skewed) == pytest.approx(-angle, abs=0.6)


def test_resize_upscales_small_images():
    small = np.zeros((300, 400, 3), np.uint8)
    assert resize_for_ocr(small).shape[1] == 1000


def test_preprocess_records_steps():
    page = cv2.cvtColor(_text_page(), cv2.COLOR_GRAY2BGR)
    result = preprocess(page, PreprocessOptions(
        threshold=True, denoise_only_if_noisy=False))
    assert list(result.steps) == ["original", "resized", "grayscale",
                                  "denoised", "deskewed", "thresholded"]
    assert result.image.ndim == 2
    assert set(np.unique(result.image)) <= {0, 255}


def test_denoise_skipped_on_clean_page_but_run_on_noisy_one():
    clean = cv2.cvtColor(_text_page(), cv2.COLOR_GRAY2BGR)
    assert "denoised" not in preprocess(clean).steps
    rng = np.random.default_rng(0)
    noisy = np.clip(clean + rng.normal(0, 25, clean.shape), 0, 255)
    result = preprocess(noisy.astype(np.uint8))
    assert "denoised" in result.steps
    assert result.noise_level > 1.5


def test_clean_text_normalises_noise():
    raw = "Invoice  No :INV-1\n\n|||\nTotal\u2014Amount:  Rs. 1,2O0.00 \u2022"
    cleaned = clean_text(raw)
    assert cleaned.splitlines() == ["Invoice  No: INV-1",
                                    "Total-Amount:  Rs. 1,200.00 -"]


def test_digit_fixes_only_inside_numbers():
    assert fix_digit_confusions("1O0") == "100"
    assert clean_text("PAN: ABCDE1234F") == "PAN: ABCDE1234F"
