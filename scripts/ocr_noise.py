"""OCR-style noise used for data augmentation.

Models trained only on perfect text break on real OCR output, so the
training scripts randomly corrupt words the way OCR engines do
(look-alike characters, dropped/duplicated letters, case flips).
"""

from __future__ import annotations

import random

CONFUSIONS = {"0": "O", "O": "0", "1": "l", "l": "1", "I": "1", "5": "S",
              "S": "5", "8": "B", "B": "8", "e": "c", "c": "e", "m": "rn",
              "rn": "m", "a": "o", "g": "q", ",": ".", ".": ","}


def noisy_word(word: str, rate: float = 0.08,
               rng: random.Random | None = None) -> str:
    """Corrupt one word with probability ``rate`` (never returns empty)."""
    rng = rng or random
    if len(word) < 2 or rng.random() > rate:
        return word
    i = rng.randrange(len(word))
    op = rng.random()
    if op < 0.5 and word[i] in CONFUSIONS:
        return word[:i] + CONFUSIONS[word[i]] + word[i + 1:]
    if op < 0.7:
        return word[:i] + word[i + 1:] or word
    if op < 0.85:
        return word[:i] + word[i] + word[i:]
    return word[:i] + word[i].swapcase() + word[i + 1:]


def noisy_text(text: str, rate: float = 0.08,
               rng: random.Random | None = None) -> str:
    """Apply :func:`noisy_word` to every word, keeping line breaks."""
    return "\n".join(" ".join(noisy_word(w, rate, rng) for w in line.split())
                     for line in text.splitlines())
