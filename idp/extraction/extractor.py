"""Field extraction: combine rule-based patterns with NER models.

Strategy per field (hybrid extraction):

1. **Rules first** - label/value lookup and regexes give precise values
   for structured fields (numbers, dates, amounts, IDs).
2. **Model agreement** - if an NER entity of the expected type overlaps
   the rule value, confidence is raised (method ``rule+model``).
3. **Model fallback** - if no rule fires, the best NER entity of the
   expected type is used with a reduced confidence.

Every value's confidence is finally scaled by the OCR confidence of the
line it was read from, so blurry scans produce lower confidences.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from idp.extraction import patterns as pt
from idp.extraction import rules
from idp.extraction.fields import FieldSpec, specs_for
from idp.schemas import ExtractedField

OcrConfidenceFn = Callable[[str], float]
# a person's name: 1-4 capitalised words, initials such as "M" allowed
_NAME_CELL = re.compile(r"^[A-Z][A-Za-z.'-]*(?:\s[A-Z][A-Za-z.'-]*){0,3}$")
# words that show a top line is a job title or heading, not a name
_NOT_NAME = frozenset("""
    about me profile resume curriculum vitae cv summary objective contact
    details personal information professional experience education skills
    portfolio github linkedin career executive engineer manager analyst
    developer accountant intern consultant officer assistant specialist
    designer scientist architect lead head director administrator
    associate trainee coordinator clerk technician supervisor auditor
    representative finance accounts process quality checker spoc senior
    junior fresher graduate student teacher professor doctor nurse sales
    marketing hr
""".split())
_COMPANY = re.compile(
    r"\b(pvt|private|ltd|limited|llp|inc|corp(oration)?|co\.|company|"
    r"enterprises|solutions|traders|industries|technologies|services|"
    r"group)\b", re.I)
_UTILITY = re.compile(
    r"\b(power|electric\w*|energy|water|gas|board|corporation|"
    r"discom|telecom|broadband|fibernet|networks?)\b", re.I)
_GENDERS = {"m": "Male", "male": "Male", "f": "Female", "female": "Female",
            "o": "Other", "other": "Other", "transgender": "Other"}


def _overlaps(value: str, entity_text: str) -> bool:
    a, b = value.lower().strip(), entity_text.lower().strip()
    return bool(a and b) and (a in b or b in a)


class FieldExtractor:
    """Extract the fields of one document type from cleaned text."""

    def __init__(self, doc_type: str, text: str, entities: list[dict],
                 ocr_confidence: OcrConfidenceFn | None = None) -> None:
        """Prepare one document for extraction.

        Args:
            doc_type: Document type key (see ``FIELD_SPECS``).
            text: Cleaned document text.
            entities: NER entities (``text``, ``label``, ``start``, ``end``,
                ``score``, ``source``).
            ocr_confidence: Maps raw text to the OCR confidence of the line it
                came from; defaults to 1.0 for everything.
        """
        self.doc_type = doc_type
        self.text = text
        self.lines = [ln for ln in text.splitlines() if ln.strip()]
        self.entities = sorted(entities, key=lambda e: e["start"])
        self.ocr_confidence = ocr_confidence or (lambda _raw: 1.0)
        self._used_entities: set[str] = set()

    # ------------------------------------------------------------------ api
    def extract(self) -> list[ExtractedField]:
        """Return one :class:`ExtractedField` per spec of the doc type."""
        results = []
        for spec in specs_for(self.doc_type):
            handler = getattr(self, f"_field_{spec.name}", None)
            if handler is None:
                handler = getattr(self, f"_kind_{spec.kind}", None)
            found = handler(spec) if handler else None
            if found is None:
                found = self._labeled(spec)
            if found is None and spec.ner_label:
                found = self._from_entities(spec)
            if found is None:
                found = ExtractedField(spec.name, None, 0.0, "none",
                                       status="missing")
            results.append(found)
        return results

    # -------------------------------------------------------------- helpers
    def _make(self, spec: FieldSpec, value, raw: str, conf: float,
              method: str) -> ExtractedField:
        """Build a field, applying model agreement and OCR confidence."""
        if spec.ner_label and isinstance(value, str):
            for ent in self.entities:
                if ent["label"] == spec.ner_label and \
                        _overlaps(value, ent["text"]):
                    conf = min(0.99, conf + 0.05)
                    method = f"{method}+model"
                    self._used_entities.add(ent["text"].lower())
                    break
        conf *= max(0.3, self.ocr_confidence(str(raw)))
        return ExtractedField(spec.name, value, round(conf, 3), method)

    def _labeled(self, spec: FieldSpec) -> ExtractedField | None:
        if not spec.labels:
            return None
        match = rules.find_labeled_value(
            self.lines, spec.labels, spec.kind,
            prefer_last=spec.kind == "amount")
        if match is None:
            return None
        value = match.value
        method, conf = "rule", match.confidence
        if spec.name == "gender" and isinstance(value, str):
            value = _GENDERS.get(value.split()[0].lower().strip("."), value)
        repaired = self._repair_id(spec.name, value)
        if repaired:
            value, method, conf = repaired, "rule+repair", conf * 0.95
        return self._make(spec, value, match.raw, conf, method)

    def _repair_id(self, name: str, value) -> str | None:
        """Repair OCR look-alikes in ID values (None = no fix needed)."""
        if not isinstance(value, str):
            return None
        slashed = pt.repair_slashes(value)
        if slashed != value:
            return slashed
        kind = "GSTIN" if name == "vendor_gstin" else (
            "PAN" if name == "id_number" and len(value) == 10 else None)
        if kind is None or pt.ID_TEMPLATES[kind][1].fullmatch(value):
            return None
        return pt.repair_id(value, kind)

    def _from_entities(self, spec: FieldSpec) -> ExtractedField | None:
        """Fallback: the best unused NER entity of the expected label."""
        candidates = [e for e in self.entities
                      if e["label"] == spec.ner_label
                      and e["text"].lower() not in self._used_entities
                      and len(e["text"]) > 2]
        if not candidates:
            return None
        # prefer the fine-tuned model, then the earliest mention
        candidates.sort(key=lambda e: (e["source"] != "transformer",
                                       e["start"]))
        best = candidates[0]
        self._used_entities.add(best["text"].lower())
        conf = best["score"] * 0.75
        conf *= max(0.3, self.ocr_confidence(best["text"]))
        return ExtractedField(spec.name, best["text"], round(conf, 3),
                              best["source"])

    def _entity_texts(self, label: str, limit: int = 10) -> list[str]:
        seen: list[str] = []
        for ent in self.entities:
            if ent["label"] == label and ent["text"] not in seen \
                    and len(ent["text"]) > 2:
                seen.append(ent["text"])
        return seen[:limit]

    def _list_field(self, spec: FieldSpec, values: list, conf: float,
                    method: str) -> ExtractedField | None:
        if not values:
            return None
        return ExtractedField(spec.name, values, conf, method)

    # ----------------------------------------------------- kind handlers
    def _kind_email(self, spec: FieldSpec) -> ExtractedField | None:
        found = self._labeled(spec)
        if found:
            return found
        match = pt.EMAIL.search(self.text)
        if match:
            return self._make(spec, match.group(0).lower(), match.group(0),
                              0.95, "rule")
        # OCR damaged the address: repair the text around an "@"
        for line in self.lines:
            if "@" not in line:
                continue
            cell = next(c for c in line.split("  ") if "@" in c)
            cell = re.sub(r"^.*?\b(e-?mail|email id)\s*:?\s*", "", cell,
                          flags=re.I)
            repaired = pt.repair_email(cell)
            if repaired:
                return self._make(spec, repaired, cell, 0.8, "rule+repair")
        return None

    def _kind_phone(self, spec: FieldSpec) -> ExtractedField | None:
        found = self._labeled(spec)
        if found:
            return found
        for match in pt.PHONE.finditer(self.text):
            digits = re.sub(r"\D", "", match.group(0))
            if 10 <= len(digits) <= 13:
                return self._make(spec, match.group(0).strip(),
                                  match.group(0), 0.85, "rule")
        return None

    # ---------------------------------------------------- field handlers
    def _field_line_items(self, spec: FieldSpec) -> ExtractedField | None:
        items = rules.extract_line_items(self.lines)
        if not items:
            return None
        share_ok = sum(i["consistent"] for i in items) / len(items)
        return ExtractedField(spec.name, items, round(0.6 + 0.35 * share_ok,
                                                      3), "rule")

    def _field_currency(self, spec: FieldSpec) -> ExtractedField | None:
        code = pt.detect_currency(self.text)
        return ExtractedField(spec.name, code, 0.9, "rule") if code else None

    def _field_id_number(self, spec: FieldSpec) -> ExtractedField | None:
        found = self._labeled(spec)
        if found and self.doc_type != "id_card":
            return found
        for regex in (pt.PAN, pt.AADHAAR, pt.PASSPORT):
            match = regex.search(self.text)
            if match:
                value = match.group(0).replace(" ", "")
                if found and found.value == value:
                    found.method = "rule+pattern"
                    found.confidence = min(0.99, found.confidence + 0.04)
                    return found
                if not found:
                    return self._make(spec, value, match.group(0), 0.9,
                                      "rule")
        return found

    def _field_vendor_name(self, spec: FieldSpec) -> ExtractedField | None:
        """Label first; else a company-like line in the letterhead."""
        found = self._labeled(spec)
        if found:
            return found
        for line in self.lines[:5]:
            if re.match(r"^bill(ed)?\s+to\b", line, re.I):
                break
            candidate = line.split("  ")[0].strip()
            if _COMPANY.search(candidate) and ":" not in candidate:
                return self._make(spec, candidate, candidate, 0.75,
                                  "heuristic")
        return None

    def _field_provider(self, spec: FieldSpec) -> ExtractedField | None:
        """Utility provider: label first; else the letterhead line."""
        found = self._labeled(spec)
        if found:
            return found
        for line in self.lines[:4]:
            candidate = rules.cells(line)[0] if rules.cells(line) else ""
            if ":" in candidate or re.search(r"\bbill\b", candidate, re.I):
                continue
            if _UTILITY.search(candidate) or _COMPANY.search(candidate):
                return self._make(spec, candidate, candidate, 0.8,
                                  "heuristic")
        return None

    def _field_bill_date(self, spec: FieldSpec) -> ExtractedField | None:
        """Bill date: label first; else the first date near the top.

        Scanned receipts often glue the label to other text
        ("INVNo49019 02/09/26"), so the fallback takes the first date in
        the header with a low confidence, which sends it to review.
        """
        found = self._labeled(spec)
        if found:
            return found
        for line in self.lines[:12]:
            for match in pt.DATE.finditer(line):
                coerced = rules.coerce_value("date", match.group(0))
                if coerced:
                    return self._make(spec, coerced[0], match.group(0),
                                      0.6, "heuristic")
        return None

    def _field_amount_due(self, spec: FieldSpec) -> ExtractedField | None:
        """Amount due: label first; else the last net/total line amount.

        Handles OCR-damaged labels such as "NET =R $s. 957.50" by taking
        the decimal amount that ends the last net/total/payable line.
        """
        found = self._labeled(spec)
        if found:
            return found
        for line in reversed(self.lines):
            if not re.search(r"\b(net|total|payable|amount)\b", line,
                             re.I):
                continue
            match = re.search(r"(\d[\d,]*\.\d{2})\s*$", line)
            if match:
                value = float(match.group(1).replace(",", ""))
                return self._make(spec, value, line, 0.6, "heuristic")
        return None

    def _field_id_type(self, spec: FieldSpec) -> ExtractedField | None:
        found = self._labeled(spec)
        if found:
            return found
        for regex, name in ((pt.PAN, "PAN"), (pt.AADHAAR, "Aadhaar"),
                            (pt.PASSPORT, "Passport")):
            if regex.search(self.text):
                return ExtractedField(spec.name, name, 0.75, "pattern")
        return None

    def _field_name(self, spec: FieldSpec) -> ExtractedField | None:
        """Pick the candidate's name from the top of a resume.

        Every cell of the first lines is a candidate if it looks like a
        name (1-4 capitalised words) and contains no job-title or heading
        word, so "FINANCE EXECUTIVE" or "About Me" are never chosen.
        Candidates matching the e-mail address or a PERSON entity win;
        otherwise the highest one on the page is used.
        """
        if self.doc_type != "resume":
            return None  # label lookup handles ID cards
        best: tuple[float, str] | None = None
        for index, line in enumerate(self.lines[:8]):
            for cell in rules.cells(line):
                score = self._name_score(cell, index)
                if score is not None and (best is None or score > best[0]):
                    best = (score, cell)
        if best is None:
            return None
        score, name = best
        conf = 0.88 if score >= 1.0 else 0.72
        return self._make(spec, name, name, conf, "heuristic")

    def _name_score(self, cell: str, index: int) -> float | None:
        """Score one name candidate (``None`` = not a name)."""
        if not _NAME_CELL.match(cell) or rules.DEGREES.search(cell):
            return None
        words = [w.strip(".'-").lower() for w in cell.split()]
        if any(w in _NOT_NAME for w in words) or \
                not any(len(w) >= 3 for w in words):
            return None
        email = pt.EMAIL.search(self.text)
        local = email.group(0).split("@")[0].lower() if email else ""
        in_email = any(len(w) >= 3 and w[:5] in local for w in words)
        is_person = any(e["label"] == "PERSON" and _overlaps(cell, e["text"])
                        for e in self.entities)
        if len(words) == 1 and not (in_email or is_person):
            return None
        return (0.6 * in_email + 0.5 * is_person + 0.5
                - 0.05 * index)

    def _field_location(self, spec: FieldSpec) -> ExtractedField:
        """Location: label, then a known city, then a sane NER address.

        The NER fallback is only accepted when it reads like a place
        (letters, no long digit runs), so a phone number can never be
        returned as a location.
        """
        found = self._labeled(spec)
        if found:
            return found
        place = rules.find_location(self.lines[:25])
        if place:
            return self._make(spec, place, place, 0.78, "rule")
        found = self._from_entities(spec)
        if found and isinstance(found.value, str) and \
                sum(c.isalpha() for c in found.value) >= 3 and \
                not re.search(r"\d{5,}", found.value):
            return found
        return ExtractedField(spec.name, None, 0.0, "none",
                              status="missing")

    def _field_experience_years(self, spec: FieldSpec):
        years = rules.find_experience_years(self.text)
        if years is None:
            return None
        return ExtractedField(spec.name, years, 0.8, "rule")

    def _field_skills(self, spec: FieldSpec) -> ExtractedField | None:
        return self._list_field(spec, rules.find_skills(self.text), 0.85,
                                "keyword")

    def _field_education(self, spec: FieldSpec) -> ExtractedField | None:
        return self._list_field(spec, rules.find_education(self.lines), 0.8,
                                "rule")

    def _field_organizations(self, spec: FieldSpec):
        orgs = self._entity_texts("ORG")
        return self._list_field(spec, orgs, 0.7, "ner")

    def _field_links(self, spec: FieldSpec) -> ExtractedField | None:
        links = [m.group(0).rstrip(".,") for m in pt.URL.finditer(self.text)]
        return self._list_field(spec, links, 0.9, "rule")

    def _field_prescriptions(self, spec: FieldSpec):
        lines = rules.section_lines(
            self.lines, r"(prescription|rx|medication|medicines)",
            ("test", "lab", "advice", "follow", "doctor", "signature",
             "investigation", "next visit"))
        return self._list_field(spec, lines[:10], 0.75, "section")

    def _field_test_results(self, spec: FieldSpec):
        lines = rules.section_lines(
            self.lines, r"(test results|lab results|investigations)",
            ("prescription", "rx", "advice", "follow", "doctor",
             "signature", "next visit", "medication"))
        return self._list_field(spec, lines[:10], 0.75, "section")

    def _field_title(self, spec: FieldSpec) -> ExtractedField | None:
        for line in self.lines[:5]:
            words = line.split()
            if len(words) >= 2 and not pt.DATE.search(line) and \
                    ":" not in line:
                return self._make(spec, line.strip(), line, 0.75,
                                  "heuristic")
        return None

    def _field_key_figures(self, spec: FieldSpec):
        figures = [ln for ln in self.lines
                   if re.search(r"\d+(?:\.\d+)?\s?%|₹|Rs\.?|\$|INR", ln)]
        return self._list_field(spec, figures[:8], 0.7, "rule")

    # unknown documents: generic entity lists ----------------------------
    def _field_people(self, spec):
        return self._list_field(spec, self._entity_texts("PERSON"), 0.7,
                                "ner")

    def _field_dates(self, spec):
        dates = [d.isoformat() for _, d in pt.find_dates(self.text)]
        return self._list_field(spec, sorted(set(dates)), 0.85, "rule")

    def _field_amounts(self, spec):
        amounts = [m.group(0).strip() for m in pt.AMOUNT.finditer(self.text)
                   if m.group("cur") or m.group("cur2")]
        return self._list_field(spec, amounts[:10], 0.8, "rule")

    def _field_emails(self, spec):
        emails = sorted({m.group(0).lower()
                         for m in pt.EMAIL.finditer(self.text)})
        return self._list_field(spec, emails, 0.95, "rule")

    def _field_phones(self, spec):
        phones = [m.group(0).strip() for m in pt.PHONE.finditer(self.text)
                  if 10 <= len(re.sub(r"\D", "", m.group(0))) <= 13]
        return self._list_field(spec, phones, 0.85, "rule")


def extract_fields(doc_type: str, text: str, entities: list[dict],
                   ocr_confidence: OcrConfidenceFn | None = None,
                   ) -> list[ExtractedField]:
    """Convenience wrapper around :class:`FieldExtractor`.

    Args:
        doc_type: Document type key (see ``fields.FIELD_SPECS``).
        text: Cleaned document text.
        entities: NER entities from :func:`ner.extract_entities`.
        ocr_confidence: Function giving the OCR confidence of a value.

    Returns:
        A list of extracted fields (missing ones included).
    """
    return FieldExtractor(doc_type, text, entities, ocr_confidence).extract()
