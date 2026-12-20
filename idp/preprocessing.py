"""Image preprocessing with OpenCV to improve OCR accuracy.

Steps (each can be switched off):

1. resize      - upscale small images so characters are ~20-30 px tall
2. grayscale   - drop colour information
3. denoise     - remove scanner speckle (non-local means); skipped
                 automatically on clean images, where it only costs time
4. deskew      - straighten slightly rotated scans
5. threshold   - adaptive binarisation for uneven lighting (optional)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

# Images narrower than this are upscaled before OCR.
MIN_WIDTH = 1000
# Very large images are downscaled to keep OCR fast.
MAX_WIDTH = 2500
# Mean |pixel - 3x3 median| above which an image counts as noisy.
# Clean renders/scans measure ~0.8-1.3, phone photos/noisy scans 2+.
NOISE_THRESHOLD = 1.5


@dataclass
class PreprocessOptions:
    """Which preprocessing steps to run."""

    resize: bool = True
    grayscale: bool = True
    denoise: bool = True
    denoise_only_if_noisy: bool = True  # skip the ~1 s step on clean pages
    deskew: bool = True
    threshold: bool = False  # EasyOCR reads grayscale better than binary


@dataclass
class PreprocessResult:
    """Final image plus the intermediate images for the UI."""

    image: np.ndarray
    skew_angle: float
    steps: dict[str, np.ndarray] = field(default_factory=dict)
    noise_level: float = 0.0


def resize_for_ocr(image: np.ndarray) -> np.ndarray:
    """Scale the image so its width is within [MIN_WIDTH, MAX_WIDTH]."""
    height, width = image.shape[:2]
    if width < MIN_WIDTH:
        scale = MIN_WIDTH / width
        interp = cv2.INTER_CUBIC
    elif width > MAX_WIDTH:
        scale = MAX_WIDTH / width
        interp = cv2.INTER_AREA
    else:
        return image
    return cv2.resize(image, (int(width * scale), int(height * scale)),
                      interpolation=interp)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert BGR to single-channel grayscale (no-op if already gray)."""
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def estimate_noise(gray: np.ndarray) -> float:
    """Mean absolute difference to a 3x3 median-filtered copy.

    Speckle noise changes many pixels that a median filter removes, so
    the value is low for clean pages and high for grainy scans.
    """
    return float(np.mean(cv2.absdiff(gray, cv2.medianBlur(gray, 3))))


def denoise(gray: np.ndarray) -> np.ndarray:
    """Remove speckle noise while keeping character edges sharp."""
    return cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7,
                                    searchWindowSize=21)


def estimate_skew(gray: np.ndarray, max_angle: float = 8.0,
                  step: float = 0.25) -> float:
    """Estimate the text skew angle with a projection-profile search.

    The image is binarised and rotated over a range of candidate angles.
    When text lines are horizontal, the row sums alternate sharply
    between ink and paper, so their variance peaks at the true angle.

    Args:
        gray: Grayscale page image.
        max_angle: Largest skew (degrees) to search in each direction.
        step: Search resolution in degrees.

    Returns:
        The angle (degrees) to rotate the image by to straighten it.
    """
    small = gray
    if gray.shape[1] > 800:  # work on a small copy for speed
        scale = 800 / gray.shape[1]
        small = cv2.resize(gray, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_AREA)
    _, binary = cv2.threshold(small, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if cv2.countNonZero(binary) < 50:  # blank page
        return 0.0
    h, w = binary.shape
    center = (w / 2, h / 2)

    def score(angle: float) -> float:
        matrix = cv2.getRotationMatrix2D(center, float(angle), 1.0)
        rotated = cv2.warpAffine(binary, matrix, (w, h),
                                 flags=cv2.INTER_NEAREST, borderValue=0)
        return float(np.var(rotated.sum(axis=1)))

    # coarse-to-fine: 1-degree steps, then ``step`` around the best one
    coarse = np.arange(-max_angle, max_angle + 1, 1.0)
    best_angle = max(coarse, key=score)
    fine = np.arange(best_angle - 1, best_angle + 1 + step, step)
    best_angle = float(max(fine, key=score))
    return round(best_angle, 2)


def rotate(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate around the centre, padding the corners with white."""
    if abs(angle) < 0.1:
        return image
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    border = 255 if image.ndim == 2 else (255, 255, 255)
    return cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def adaptive_threshold(gray: np.ndarray) -> np.ndarray:
    """Binarise with a local (Gaussian) threshold - robust to shadows."""
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 31, 15)


def preprocess(image: np.ndarray,
               options: PreprocessOptions | None = None) -> PreprocessResult:
    """Run the enabled preprocessing steps on a BGR page image.

    Args:
        image: BGR (or grayscale) page image.
        options: Which steps to run; defaults to all but thresholding.

    Returns:
        A :class:`PreprocessResult` with the final image, the detected
        skew angle and every intermediate image keyed by step name.
    """
    options = options or PreprocessOptions()
    steps: dict[str, np.ndarray] = {"original": image}
    current = image
    if options.resize:
        current = resize_for_ocr(current)
        steps["resized"] = current
    if options.grayscale or options.denoise or options.threshold:
        current = to_grayscale(current)
        steps["grayscale"] = current
    noise = estimate_noise(to_grayscale(current))
    if options.denoise and (not options.denoise_only_if_noisy
                            or noise > NOISE_THRESHOLD):
        current = denoise(current)
        steps["denoised"] = current
    angle = 0.0
    if options.deskew:
        angle = estimate_skew(to_grayscale(current))
        current = rotate(current, angle)
        steps["deskewed"] = current
    if options.threshold:
        current = adaptive_threshold(to_grayscale(current))
        steps["thresholded"] = current
    return PreprocessResult(image=current, skew_angle=angle, steps=steps,
                            noise_level=round(noise, 2))
