"""Rule-based extraction: label/value lookup, tables and keyword lists.

These helpers know nothing about document types; ``extractor.py`` calls
them with the field specs of ``fields.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from idp.extraction import patterns as pt

# A label must start a line or a column cell (after a two-space gap).
_CELL_START = r"(?:^|(?<=  ))"
_SEPARATOR = r"\s*(?:[:#=]|\bno\b\.?|-)?\s*"
_ID_TOKEN = re.compile(r"[A-Z0-9][A-Z0-9/\-]{2,}[A-Z0-9]", re.I)


@dataclass
class RuleMatch:
    """A value found by a rule, with the line it came from."""

    value: object
    raw: str
    line_index: int
    confidence: float


def _label_regex(label: str) -> re.Pattern:
    words = r"\s+".join(re.escape(part) for part in label.split())
    return re.compile(_CELL_START + r"(?<!sub )" + words + r"(?![\w'])"
                      + _SEPARATOR + r"(?P<rest>.*)$", re.I)


def coerce_value(kind: str, text: str) -> tuple[object, str] | None:
    """Turn the text after a label into a typed value.

    Args:
        kind: Field kind from :class:`FieldSpec`.
        text: Text that follows the label (one cell).

    Returns:
        ``(value, raw matched text)`` or ``None`` when the text does not
        hold a value of that kind.
    """
    text = text.strip(" :-#|")
    if not text:
        return None
    if kind == "date":
        match = pt.DATE.match(text)
        if match and (parsed := pt.parse_date(match.group(0))):
            return parsed.isoformat(), match.group(0)
        return None
    if kind == "amount":
        # skip rate hints such as "(18%):" or "@ 18%" before the amount
        text = re.sub(r"^(?:\([^)]*\)|@?\s*\d+(?:\.\d+)?\s*%)\s*:?\s*", "",
                      text)
        # OCR noise inside a number: "73,E 652.12" -> "73,652.12"
        text = re.sub(r"(\d,)\s?[A-Za-z]?\s?(?=\d{2,3}\b)", r"\1", text)
        match = pt.AMOUNT.match(text)
        if match and any(ch.isdigit() for ch in match.group(0)):
            return float(match.group("num").replace(",", "")), match.group(0)
        return None
    if kind == "id":
        match = _ID_TOKEN.match(text.replace(" ", "")
                                if re.fullmatch(r"[\d ]{12,14}", text)
                                else text)
        if match and any(ch.isdigit() for ch in match.group(0)):
            return match.group(0).upper(), match.group(0)
        return None
    if kind == "email":
        match = pt.EMAIL.search(text)
        return (match.group(0).lower(), match.group(0)) if match else None
    if kind == "phone":
        match = pt.PHONE.search(text)
        if match and len(re.sub(r"\D", "", match.group(0))) >= 10:
            return match.group(0).strip(), match.group(0)
        return None
    if kind == "number":
        match = re.match(r"\d+(?:\.\d+)?", text)
        return (float(match.group(0)), match.group(0)) if match else None
    # free text: refuse values that are obviously another label
    if re.match(r"^[A-Za-z ]{2,25}:", text):
        return None
    return text, text


def find_labeled_value(lines: list[str], labels: tuple[str, ...],
                       kind: str, prefer_last: bool = False,
                       ) -> RuleMatch | None:
    """Find the value printed after one of ``labels``.

    The value is the rest of the label's cell; if the cell is empty the
    next line is used (block layouts such as ``Bill To:`` + name).
    Labels are tried in priority order.

    Args:
        lines: Cleaned document lines.
        labels: Candidate labels, most specific first.
        kind: Expected value kind (see :func:`coerce_value`).
        prefer_last: Take the last match (e.g. "Total" near the bottom).

    Returns:
        A :class:`RuleMatch` or ``None``.
    """
    for rank, label in enumerate(labels):
        regex = _label_regex(label)
        matches = []
        for index, line in enumerate(lines):
            found = regex.search(line)
            if not found:
                continue
            cell = found.group("rest").split("  ")[0]
            coerced = coerce_value(kind, cell)
            if coerced is None and not cell.strip(" :") \
                    and index + 1 < len(lines):
                coerced = coerce_value(kind, lines[index + 1].split("  ")[0])
            if coerced is not None:
                value, raw = coerced
                # generic labels ("date", "total") are a little less sure
                conf = 0.95 if len(label) > 5 else 0.85
                matches.append(RuleMatch(value, raw, index,
                                         conf - 0.02 * rank))
        if matches:
            return matches[-1] if prefer_last else matches[0]
    return None


# --- tables -----------------------------------------------------------------
_ITEM_ROW = re.compile(
    r"^(?:\d{1,3}[.)]?\s+)?(?P<desc>.*?[A-Za-z].*?)\s+(?P<qty>\d+(?:\.\d+)?)"
    r"\s+(?:x\s+)?(?:₹|Rs\.?|\$|€)?\s?(?P<price>\d[\d,]*\.\d{2})"
    r"\s+(?:₹|Rs\.?|\$|€)?\s?(?P<amount>\d[\d,]*\.\d{2})\s*$")
# Row whose quantity column was lost by OCR: description, price, amount
_ITEM_ROW_NO_QTY = re.compile(
    r"^(?:\d{1,3}[.)]?\s+)?(?P<desc>.*?[A-Za-z].*?)\s+"
    r"(?P<price>\d[\d,]*\.\d{2})\s+(?P<amount>\d[\d,]*\.\d{2})\s*$")
_TABLE_END = re.compile(r"\b(sub\s?total|total|tax|gst|amount due)\b", re.I)


def extract_line_items(lines: list[str]) -> list[dict]:
    """Parse invoice line items (description, qty, unit price, amount).

    Rows after a header containing "description"/"item" and "qty" are
    read until a subtotal/total line. Each row's ``qty x price`` is
    compared with its amount to set a per-row ``consistent`` flag.

    Args:
        lines: Cleaned document lines.

    Returns:
        A list of dictionaries, one per line item.
    """
    items = []
    in_table = False
    for line in lines:
        lower = line.lower()
        if not in_table:
            # header row; tolerant to OCR errors in "Qty" (e.g. "aty")
            if re.search(r"\b(description|item|particulars)\b", lower) and \
                    re.search(r"\b(qty|quantity|amount|price|rate)\b",
                              lower):
                in_table = True
            continue
        if _TABLE_END.search(line) and not _ITEM_ROW.match(line):
            break
        row = re.sub(r"\s+", " ", line)
        match = _ITEM_ROW.match(row)
        if match:
            qty = float(match.group("qty"))
        else:
            match = _ITEM_ROW_NO_QTY.match(row)
            if not match:
                continue
            qty = None  # infer from amount / price below
        price = float(match.group("price").replace(",", ""))
        amount = float(match.group("amount").replace(",", ""))
        if qty is None:
            qty = round(amount / price) if price else 0.0
        items.append({
            "description": match.group("desc").strip(" -|"),
            "quantity": qty,
            "unit_price": price,
            "amount": amount,
            "consistent": abs(qty * price - amount) <= max(1.0,
                                                           0.01 * amount),
        })
    return items


# --- keyword lists (resume / medical) --------------------------------------
SKILLS = (
    "Python", "Java", "JavaScript", "TypeScript", "C++", "C#", "Rust",
    "SQL", "MySQL", "PostgreSQL", "MongoDB", "Excel", "Power BI", "Tableau",
    "Machine Learning", "Deep Learning", "NLP", "Computer Vision",
    "TensorFlow", "PyTorch", "Keras", "scikit-learn", "Pandas", "NumPy",
    "Spark", "Hadoop", "AWS", "Azure", "GCP", "Docker", "Kubernetes", "Git",
    "Linux", "FastAPI", "Flask", "Django", "React", "Angular", "Node.js",
    "HTML", "CSS", "REST API", "Streamlit", "OpenCV", "Data Analysis",
    "Statistics", "Communication", "Leadership", "Project Management",
    "Agile", "Scrum", "Jira", "Selenium", "DevOps", "CI/CD", "Terraform",
    "Accounting", "Tally", "SAP", "Salesforce", "Figma", "Photoshop",
    "Digital Marketing", "SEO", "Content Writing", "Customer Service",
)
DEGREES = re.compile(
    r"\b(B\.?\s?Tech|M\.?\s?Tech|B\.?E\.?|M\.?E\.?|B\.?\s?Sc|M\.?\s?Sc|B\.?\s?Com|"
    r"M\.?\s?Com|BCA|MCA|BBA|MBA|Ph\.?\s?D|Bachelor(?:'s)? of [A-Za-z ]+|"
    r"Master(?:'s)? of [A-Za-z ]+|Diploma in [A-Za-z ]+|HSC|SSC|"
    r"Higher Secondary|12th|10th)\b", re.I)


def find_skills(text: str) -> list[str]:
    """Return known skills mentioned in ``text`` (case-insensitive)."""
    lower = text.lower()
    found = []
    for skill in SKILLS:
        pattern = r"(?<![\w+#.])" + re.escape(skill.lower()) + r"(?![\w+#])"
        if re.search(pattern, lower):
            found.append(skill)
    return found


def find_education(lines: list[str]) -> list[str]:
    """Return lines that mention a degree or qualification."""
    return [line.strip() for line in lines if DEGREES.search(line)][:6]


def find_experience_years(text: str) -> float | None:
    """Read total experience, e.g. "5+ years of experience" -> 5.0."""
    match = re.search(r"(\d{1,2}(?:\.\d)?)\s*\+?\s*(?:years|yrs)\b", text,
                      re.I)
    return float(match.group(1)) if match else None


def section_lines(lines: list[str], heading: str,
                  stop_words: tuple[str, ...]) -> list[str]:
    """Lines below a heading such as "Prescription" until the next one."""
    collected: list[str] = []
    active = False
    for line in lines:
        lower = line.lower().strip(": ")
        if re.match(rf"^{heading}\b", lower):
            active = True
            rest = line.split(":", 1)[1].strip() if ":" in line else ""
            if rest:
                collected.append(rest)
            continue
        if active:
            if any(lower.startswith(word) for word in stop_words):
                break
            collected.append(line.strip(" -*"))
    return [c for c in collected if c]
