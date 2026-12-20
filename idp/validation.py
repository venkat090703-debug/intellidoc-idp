"""Post-processing and business-rule validation.

Checks applied to the extracted fields:

* required fields present
* dates are real, plausible and in a sensible order
* amounts are positive numbers and invoice totals add up
* ID numbers match their official format (PAN, Aadhaar + Verhoeff
  checksum, passport, GSTIN)
* e-mail / phone formats
* low-confidence values -> status ``review`` (highlighted in the UI)
* invoice amount reconciliation: when subtotal, tax, total and line
  items disagree, the one value that breaks the arithmetic is inferred
  from the others (status ``review``, method ``inferred``)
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


# Common GST / VAT rates used to judge which amount is plausible.
TAX_RATES = (0.03, 0.05, 0.10, 0.12, 0.18, 0.20, 0.28)


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(1.0, 0.005 * max(abs(a), abs(b)))


def _number(field: ExtractedField | None) -> float | None:
    if field is None or isinstance(field.value, bool):
        return None
    return field.value if isinstance(field.value, (int, float)) else None


def reconcile_invoice_amounts(by_name: dict[str, ExtractedField],
                              ) -> list[ValidationIssue]:
    """Repair the one invoice amount that breaks the arithmetic.

    Rules, applied in order:

    1. Subtotal missing or wrong, but the (self-consistent) line items
       plus tax equal the total -> subtotal = sum of line items.
    2. Subtotal + tax != total: if the printed tax is a plausible rate
       of the subtotal but ``total - subtotal`` is not, the total was
       misread -> total = subtotal + tax; the reverse fixes the tax.
    3. Total missing -> subtotal + tax.

    Every inferred value keeps the OCR reading in its message and is
    marked for review, so a human always confirms the change.
    """
    issues: list[ValidationIssue] = []
    sub_f = by_name.get("subtotal")
    tax_f = by_name.get("tax_amount")
    tot_f = by_name.get("total_amount")
    items_f = by_name.get("line_items")
    sub, tax, tot = _number(sub_f), _number(tax_f), _number(tot_f)
    items = items_f.value if items_f and items_f.value else []
    item_sum = (round(sum(i["amount"] for i in items), 2)
                if items and all(i.get("consistent") for i in items)
                else None)

    def infer(field: ExtractedField, new: float, why: str) -> float:
        old = field.value
        field.value = round(new, 2)
        field.method = "inferred"
        field.confidence = 0.7
        field.message = f"Inferred from {why} (OCR read: {old})."
        issues.append(ValidationIssue(field.name, "warning", field.message))
        return field.value

    if (item_sum is not None and sub_f is not None
            and (sub is None or not _close(sub, item_sum))
            and (sub is None or (tax is not None and tot is not None
                                 and _close(item_sum + tax, tot)))):
        sub = infer(sub_f, item_sum, "the sum of the line items")
    if sub is not None and tax is not None and tot is not None \
            and not _close(sub + tax, tot):
        tax_plausible = any(_close(tax, sub * r) for r in TAX_RATES)
        implied_plausible = any(_close(tot - sub, sub * r)
                                for r in TAX_RATES)
        if tax_plausible and not implied_plausible:
            infer(tot_f, sub + tax, "subtotal + tax")
        elif implied_plausible and not tax_plausible:
            infer(tax_f, tot - sub, "total - subtotal")
    elif tot is None and tot_f is not None and sub is not None \
            and tax is not None:
        infer(tot_f, sub + tax, "subtotal + tax")
    return issues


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
    if doc_type == "invoice":
        issues.extend(reconcile_invoice_amounts(by_name))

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
        field.status = "review" if field.method == "inferred" else "ok"
        if spec.kind == "date":
            parsed = _as_date(field.value)
            if parsed is None:
                _flag(field, "invalid", "Not a valid date.", issues, "error")
            elif parsed.year < 1900 or (parsed > today and field.name in
                                        {"date_of_birth", "visit_date",
                                         "report_date", "bill_date"}):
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
    if doc_type == "utility_bill":
        issues.extend(_utility_bill_checks(value, today))
    if doc_type == "insurance_claim":
        adm = _as_date(value("admission_date"))
        dis = _as_date(value("discharge_date"))
        if adm and dis and dis < adm:
            issues.append(ValidationIssue("discharge_date", "error",
                                          "Discharge is before admission."))
    return issues


# KYC rules commonly accept a utility bill as proof of address only if
# it is recent (most banks ask for one issued in the last 2-3 months).
ADDRESS_PROOF_MAX_DAYS = 90


def _utility_bill_checks(value, today: date) -> list[ValidationIssue]:
    """Due date order and address-proof freshness of a utility bill.

    Args:
        value: Callable returning a field's value by name.
        today: Reference date.

    Returns:
        Issues found (possibly empty).
    """
    issues: list[ValidationIssue] = []
    billed, due = _as_date(value("bill_date")), _as_date(value("due_date"))
    if billed and due and due < billed:
        issues.append(ValidationIssue("due_date", "warning",
                                      "Due date is before bill date."))
    if billed and 0 <= (today - billed).days and \
            (today - billed).days > ADDRESS_PROOF_MAX_DAYS:
        issues.append(ValidationIssue(
            "bill_date", "info",
            f"Bill is {(today - billed).days} days old; KYC usually needs "
            f"an address proof issued in the last "
            f"{ADDRESS_PROOF_MAX_DAYS} days."))
    return issues
