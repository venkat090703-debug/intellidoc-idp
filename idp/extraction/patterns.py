"""Regular expressions and parsers for structured values.

Rule-based patterns are very precise for well-formatted values such as
e-mails, ID numbers, dates and money amounts, so the extractor tries
them before (and together with) the ML models.
"""

from __future__ import annotations

import re
from datetime import date, datetime

EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
PHONE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{2,5}\)?[\s-]?)?\d{3,5}[\s-]?\d{4,5}"
    r"(?!\w)")
URL = re.compile(r"\b(?:https?://|www\.)\S+|\b(?:linkedin|github)\.com/\S+",
                 re.I)
PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
AADHAAR = re.compile(r"\b[2-9]\d{3}\s?\d{4}\s?\d{4}\b")
PASSPORT = re.compile(r"\b[A-PR-WY][1-9]\d{6}\b")
GSTIN = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b")
IFSC = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")
PINCODE = re.compile(r"\b[1-9]\d{2}\s?\d{3}\b")
CURRENCY = r"(?:₹|Rs\.?|INR|\$|USD|€|EUR|£|GBP)"
AMOUNT = re.compile(
    rf"(?P<cur>{CURRENCY})?\s?(?P<num>\d{{1,3}}(?:,\d{{2,3}})+(?:\.\d{{1,2}})?"
    rf"|\d+\.\d{{1,2}}|\d+)(?:\s?(?P<cur2>{CURRENCY}))?", re.I)

_MONTHS = ("jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|"
           "january|february|march|april|june|july|august|september|"
           "october|november|december")
DATE = re.compile(
    r"\b(?:\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}"            # 12/03/2024
    r"|\d{4}[/.-]\d{1,2}[/.-]\d{1,2}"                   # 2024-03-12
    rf"|\d{{1,2}}(?:st|nd|rd|th)?\s(?:{_MONTHS})\.?,?\s\d{{4}}"  # 12 Mar 2024
    rf"|(?:{_MONTHS})\.?\s\d{{1,2}}(?:st|nd|rd|th)?,?\s\d{{4}})\b",  # Mar 12
    re.I)

_DATE_FORMATS = ("%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%y", "%d-%m-%y",
                 "%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d", "%d %b %Y", "%d %B %Y",
                 "%b %d %Y", "%B %d %Y", "%b %d, %Y", "%B %d, %Y",
                 "%d %b, %Y", "%d %B, %Y")


def parse_date(text: str) -> date | None:
    """Parse common date formats (day-first, as used in India/Europe).

    Args:
        text: A date string such as ``12/03/2024`` or ``12 Mar 2024``.

    Returns:
        A :class:`datetime.date`, or ``None`` when it cannot be parsed.
    """
    cleaned = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", text.strip(), flags=re.I)
    cleaned = re.sub(r"\bsept\b", "Sep", cleaned, flags=re.I)
    cleaned = cleaned.replace(".", " ").strip() if re.search(
        r"[A-Za-z]", cleaned) else cleaned
    cleaned = re.sub(r"\s+", " ", cleaned)
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    return None


def find_dates(text: str) -> list[tuple[str, date]]:
    """Return every ``(original text, parsed date)`` found in ``text``."""
    found = []
    for match in DATE.finditer(text):
        parsed = parse_date(match.group(0))
        if parsed:
            found.append((match.group(0), parsed))
    return found


def parse_amount(text: str) -> float | None:
    """Parse ``₹ 1,23,456.50`` / ``$1,234.5`` / ``1234`` into a float."""
    match = AMOUNT.search(text)
    if not match:
        return None
    try:
        return float(match.group("num").replace(",", ""))
    except ValueError:
        return None


def detect_currency(text: str) -> str | None:
    """Return an ISO currency code for the first symbol in ``text``."""
    table = [(r"₹|Rs\.?|INR", "INR"), (r"\$|USD", "USD"),
             (r"€|EUR", "EUR"), (r"£|GBP", "GBP")]
    for pattern, code in table:
        if re.search(pattern, text):
            return code
    return None


# --- position-aware repair of structured IDs -------------------------------
# Template letters: D = digit, L = letter, A = either, other = literal.
ID_TEMPLATES = {"PAN": ("LLLLLDDDDL", PAN),
                "GSTIN": ("DDLLLLLDDDDLAZA", GSTIN)}
_TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2",
             "S": "5", "G": "6", "B": "8", "T": "7"}
_TO_LETTER = {v: k for k, v in _TO_DIGIT.items() if k not in "QDLT"}


def repair_id(value: str, kind: str) -> str | None:
    """Fix OCR look-alikes using the known layout of an ID number.

    Example: GSTIN ``O2BOWLW45398726`` -> ``02BOWLW4539B7Z6`` because
    position 1 must be a digit (O -> 0), 12 a letter (8 -> B) and 14 the
    literal ``Z`` (2 -> Z).

    Args:
        value: OCR'd ID (spaces are ignored).
        kind: ``PAN`` or ``GSTIN``.

    Returns:
        The repaired ID if it then matches the official pattern, else
        ``None``.
    """
    template, regex = ID_TEMPLATES[kind]
    value = re.sub(r"\s", "", value).upper()
    if len(value) != len(template):
        return None
    chars = []
    for ch, slot in zip(value, template, strict=True):
        if slot == "D":
            ch = _TO_DIGIT.get(ch, ch)
        elif slot == "L":
            ch = _TO_LETTER.get(ch, ch)
        elif slot not in "A":
            ch = slot  # literal such as the GSTIN 'Z'
        chars.append(ch)
    repaired = "".join(chars)
    return repaired if regex.fullmatch(repaired) else None


_TLDS = r"(com|in|org|net|io|co\.in|co\.uk|edu|gov\.in)"


def repair_email(text: str) -> str | None:
    """Rebuild an e-mail address damaged by OCR.

    OCR often drops dots and reads them as spaces, and reads ``0`` as
    ``O`` next to digits: ``keya dave6O@outlookcom`` ->
    ``keya.dave60@outlook.com``.

    Returns:
        The repaired address if it is then valid, else ``None``.
    """
    if "@" not in text:
        return None
    local, _, domain = text.strip().partition("@")
    local = re.sub(r"\s+", ".", local.strip().split("  ")[-1])
    local = re.sub(r"(?<=\d)[Oo]|[Oo](?=\d)", "0", local)
    # domain words: the first one plus following TLD-like words
    # ("outlook com Phone: ..." -> "outlook.com"), stop at the next column
    tokens = domain.replace("|", " ").split()
    parts = tokens[:1]
    for token in tokens[1:]:
        token = token.strip(".,;")
        if not re.fullmatch(_TLDS, token, flags=re.I):
            break
        parts.append(token)
    domain = ".".join(parts).rstrip(".,;:")
    if "." not in domain:
        domain = re.sub(rf"(?<=[a-z]){_TLDS}$", r".\1", domain, flags=re.I)
    candidate = f"{local}@{domain}".lower()
    return candidate if EMAIL.fullmatch(candidate) else None


def repair_slashes(value: str) -> str:
    """Restore ``/`` read as ``I``/``l``/``1``/``|`` in IDs like POL/2026/1."""
    if "/" not in value:
        return value
    return re.sub(r"(?<=[A-Z])[Il1|](?=\d{4}/)", "/", value)


# --- checksums ------------------------------------------------------------
_VERHOEFF_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_VERHOEFF_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]
_VERHOEFF_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_valid(number: str) -> bool:
    """Check the Verhoeff checksum used by 12-digit Aadhaar numbers."""
    digits = re.sub(r"\D", "", number)
    if not digits:
        return False
    check = 0
    for i, ch in enumerate(reversed(digits)):
        check = _VERHOEFF_D[check][_VERHOEFF_P[i % 8][int(ch)]]
    return check == 0


def verhoeff_check_digit(number: str) -> str:
    """Return the Verhoeff check digit to append to ``number``."""
    check = 0
    for i, ch in enumerate(reversed(re.sub(r"\D", "", number))):
        check = _VERHOEFF_D[check][_VERHOEFF_P[(i + 1) % 8][int(ch)]]
    return str(_VERHOEFF_INV[check])
