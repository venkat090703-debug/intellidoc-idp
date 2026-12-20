"""Common OCR interface and line-grouping helper."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from idp.schemas import OCRLine, OCRWord


class OCRError(RuntimeError):
    """Raised when an OCR engine cannot be loaded or fails."""


class OCREngine(ABC):
    """Every OCR engine turns an image into words with boxes."""

    name: str = "base"

    @abstractmethod
    def read_words(self, image: np.ndarray) -> list[OCRWord]:
        """Recognise text in ``image`` (BGR or grayscale)."""

    def read_lines(self, image: np.ndarray) -> list[OCRLine]:
        """Recognise text and group it into reading-order lines."""
        return group_into_lines(self.read_words(image))


def group_into_lines(words: list[OCRWord]) -> list[OCRLine]:
    """Group word boxes into text lines in reading order.

    Two boxes belong to the same line when their vertical centres are
    closer than half of the smaller box height. Lines are sorted top to
    bottom and words inside a line left to right.

    Args:
        words: Words in any order.

    Returns:
        A list of :class:`OCRLine` objects.
    """
    words = [w for w in words if w.text.strip()]
    words.sort(key=lambda w: (w.bbox[1] + w.bbox[3]) / 2)
    lines: list[list[OCRWord]] = []
    for word in words:
        centre = (word.bbox[1] + word.bbox[3]) / 2
        height = word.bbox[3] - word.bbox[1]
        placed = False
        for line in reversed(lines[-3:]):  # only recent lines can match
            ref = line[-1]
            ref_centre = (ref.bbox[1] + ref.bbox[3]) / 2
            ref_height = ref.bbox[3] - ref.bbox[1]
            if abs(centre - ref_centre) < 0.5 * min(height, ref_height):
                line.append(word)
                placed = True
                break
        if not placed:
            lines.append([word])
    result = [OCRLine(words=sorted(line, key=lambda w: w.bbox[0]))
              for line in lines]
    result.sort(key=lambda ln: ln.bbox[1])
    return result
