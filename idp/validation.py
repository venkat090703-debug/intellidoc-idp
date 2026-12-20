"""Post-processing and business-rule validation.

Checks applied to the extracted fields:

* required fields present
* dates are real, plausible and in a sensible order
* amounts are positive numbers and invoice totals add up
* ID numbers match their official format (PAN, Aadhaar + Verhoeff
  checksum, passport, GSTIN)
* e-mail / phone formats
* low-confidence values -> status ``review`` (highlighted in the UI)
"""

from __future__ import annotations

import re
from datetime import date

from idp.config import settings
from idp.extraction import patterns as pt
from idp.extraction.fields import specs_for
from idp.schemas import ExtractedField, ValidationIssue


def _as_date(value) -> date | None:
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            return None
    return None


def _flag(field: ExtractedField, status: str, message: str,
          issues: list[ValidationIssue], severity: str) -> None:
    field.status = status
    field.message = message
    issues.append(ValidationIssue(field.name, severity, message))


def _check_id(field: ExtractedField, id_type: str | None,
              issues: list[ValidationIssue]) -> None:
    value = str(field.value).replace(" ", "").upper()
    kind = (id_type or "").lower()
    if "pan" in kind or (not kind and pt.PAN.fullmatch(value)):
        if not pt.PAN.fullmatch(value):
            _flag(field, "invalid", "PAN must look like ABCDE1234F.",
                  issues, "error")
    elif "aadhaar" in kind or re.fullmatch(r"\d{12}", value):
        if not re.fullmatch(r"[2-9]\d{11}", value):
            _flag(field, "invalid", "Aadhaar must be 12 digits.", issues,
                  "error")
        elif not pt.verhoeff_valid(value):
            _flag(field, "invalid", "Aadhaar checksum (Verhoeff) failed - "
                  "likely an OCR error.", issues, "error")
    elif "passport" in kind and not pt.PASSPORT.fullmatch(value):
        _flag(field, "invalid", "Passport number must be a letter + 7 "
              "digits.", issues, "error")


def validate(doc_type: str, fields: list[ExtractedField],
             review_threshold: float | None = None,
             today: date | None = None) -> list[ValidationIssue]:
    """Validate fields in place and return the list of issues.

    Each field's ``status`` becomes ``ok``, ``review`` (low confidence),
    ``missing`` (required but absent) or ``invalid`` (broken rule).

    Args:
        doc_type: Document type key.
        fields: Extracted fields (modified in place).
        review_threshold: Confidence below which a field needs review.
        today: Reference date (injectable for tests).

    Returns:
        A list of :class:`ValidationIssue`.
    """
    threshold = settings.review_threshold if review_threshold is None \
        else review_threshold
    today = today or date.today()
    specs = {spec.name: spec for spec in specs_for(doc_type)}
    by_name = {f.name: f for f in fields}
    issues: list[ValidationIssue] = []

    for field in fields:
        spec = specs.get(field.name)
        if spec is None:
            continue
        if field.value in (None, "", []):
            if spec.required:
                _flag(field, "missing", f"Required field '{spec.label}' "
                      "was not found.", issues, "error")
            else:
                field.status = "missing"
            continue
        field.status = "ok"
        if spec.kind == "date":
            parsed = _as_date(field.value)
            if parsed is None:
                _flag(field, "invalid", "Not a valid date.", issues, "error")
            elif parsed.year < 1900 or (parsed > today and field.name in
                                        {"date_of_birth", "visit_date",
                                         "report_date"}):
                _flag(field, "invalid", f"Implausible date {parsed}.",
                      issues, "error")
        elif spec.kind == "amount":
            if not isinstance(field.value, (int, float)) or field.value < 0:
                _flag(field, "invalid", "Amount must be a positive number.",
                      issues, "error")
        elif spec.kind == "email" and not pt.EMAIL.fullmatch(
                str(field.value)):
            _flag(field, "invalid", "Invalid e-mail address.", issues,
                  "warning")
        elif spec.kind == "phone":
            digits = re.sub(r"\D", "", str(field.value))
            if not 10 <= len(digits) <= 13:
                _flag(field, "invalid", "Phone number must have 10-13 "
                      "digits.", issues, "warning")
        if field.name == "id_number":
            id_type = by_name.get("id_type")
            _check_id(field, id_type.value if id_type else None, issues)
        if field.name == "vendor_gstin" and not pt.GSTIN.fullmatch(
                str(field.value)):
            _flag(field, "invalid", "GSTIN format is invalid.", issues,
                  "warning")
        if field.status == "ok" and field.confidence < threshold:
            field.status = "review"
            field.message = (f"Low confidence ({field.confidence:.0%}) - "
                             "please verify.")

    issues.extend(_cross_field_checks(doc_type, by_name, today))
    return issues


def _cross_field_checks(doc_type: str, by_name: dict[str, ExtractedField],
                        today: date) -> list[ValidationIssue]:
    """Rules that involve more than one field."""
    issues: list[ValidationIssue] = []

    def value(name):
        field = by_name.get(name)
        return field.value if field else None

    if doc_type == "invoice":
        subtotal, tax, total = (value("subtotal"), value("tax_amount"),
                                value("total_amount"))
        items = value("line_items") or []
        if items and isinstance(subtotal, (int, float)):
            item_sum = round(sum(i["amount"] for i in items), 2)
            if abs(item_sum - subtotal) > max(1.0, 0.01 * subtotal):
                issues.append(ValidationIssue(
                    "line_items", "warning",
                    f"Line items add up to {item_sum:,.2f} but subtotal is "
                    f"{subtotal:,.2f}."))
        if all(isinstance(v, (int, float)) for v in (subtotal, tax, total)):
            if abs(subtotal + tax - total) > max(1.0, 0.01 * total):
                issues.append(ValidationIssue(
                    "total_amount", "error",
                    f"Subtotal + tax = {subtotal + tax:,.2f} does not match "
                    f"total {total:,.2f}."))
                by_name["total_amount"].status = "review"
        inv, due = _as_date(value("invoice_date")), _as_date(value("due_date"))
        if inv and due and due < inv:
            issues.append(ValidationIssue("due_date", "warning",
                                          "Due date is before invoice date."))
    if doc_type in {"id_card", "application_form"}:
        dob = _as_date(value("date_of_birth"))
        if dob:
            age = (today - dob).days / 365.25
            if not 0 <= age <= 120:
                issues.append(ValidationIssue("date_of_birth", "error",
                                              f"Age {age:.0f} is not "
                                              "plausible."))
            elif age < 18 and doc_type == "id_card":
                issues.append(ValidationIssue("date_of_birth", "info",
                                              "Holder is a minor."))
    if doc_type == "insurance_claim":
        adm = _as_date(value("admission_date"))
        dis = _as_date(value("discharge_date"))
        if adm and dis and dis < adm:
            issues.append(ValidationIssue("discharge_date", "error",
                                          "Discharge is before admission."))
    return issues
