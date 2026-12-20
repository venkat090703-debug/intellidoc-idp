"""Text cleaning and normalisation of raw OCR output.

The goal is consistent input for the NLP layer without destroying
information: line breaks and column gaps (two spaces) are kept because
the rule-based extractors rely on them.
"""

from __future__ import annotations

import re
import unicodedata

# Typographic characters OCR engines like to produce -> plain ASCII.
_CHAR_MAP = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u00a0": " ",
    "\u2022": "-", "\u00b7": "-", "\uff1a": ":", "\u00a6": "|",
})
# Characters that are never useful in business documents.
_NOISE_CHARS = re.compile(r"[^\w\s.,:;@#&%/()\-+'\"$₹€£|*=?!]")
# Lines made only of punctuation / box-drawing leftovers.
_JUNK_LINE = re.compile(r"^[\W_]{1,}$")
# Letters OCR commonly confuses with digits, fixed only inside numbers.
_DIGIT_FIXES = {"O": "0", "o": "0", "D": "0", "I": "1", "l": "1",
                "|": "1", "S": "5", "B": "8", "Z": "2"}
_NUMBERISH = re.compile(r"(?<![A-Za-z])(\d[\dOoDIl|SBZ,.]*\d)(?![A-Za-z])")


def normalize_unicode(text: str) -> str:
    """Apply NFKC normalisation and map typographic characters to ASCII."""
    return unicodedata.normalize("NFKC", text).translate(_CHAR_MAP)


def fix_digit_confusions(token: str) -> str:
    """Replace look-alike letters inside a number (``1O0`` -> ``100``)."""
    return "".join(_DIGIT_FIXES.get(ch, ch) for ch in token)


def clean_line(line: str) -> str:
    """Clean one line while keeping column gaps (two spaces)."""
    line = _NOISE_CHARS.sub(" ", line)
    line = _NUMBERISH.sub(lambda m: fix_digit_confusions(m.group(1)), line)
    line = re.sub(r"[ \t]+:", ":", line)           # "No :X" -> "No:X"
    line = re.sub(r":(?=[A-Za-z])", ": ", line)    # "No:INV" -> "No: INV"
    line = re.sub(r"\t", "  ", line)
    line = re.sub(r" {3,}", "  ", line)            # long runs -> column gap
    return line.strip(" |")


def clean_text(raw: str) -> str:
    """Clean full OCR text.

    Steps: unicode normalisation, noise-character removal, digit
    look-alike fixes, spacing normalisation, removal of empty and
    junk-only lines.

    Args:
        raw: Text straight from OCR (lines separated by ``\\n``).

    Returns:
        The cleaned text, one line per non-empty source line.
    """
    text = normalize_unicode(raw)
    lines = []
    for line in text.splitlines():
        cleaned = clean_line(line)
        if cleaned and not _JUNK_LINE.match(cleaned):
            lines.append(cleaned)
    return "\n".join(lines)


def flat_text(text: str) -> str:
    """Single-line version of ``text`` (for models that ignore layout)."""
    return re.sub(r"\s+", " ", text).strip()
