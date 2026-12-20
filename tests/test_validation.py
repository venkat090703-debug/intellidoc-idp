"""Tests for business-rule validation."""

from datetime import date

from idp.extraction import patterns as pt
from idp.schemas import ExtractedField
from idp.validation import validate


def _field(name, value, conf=0.95):
    return ExtractedField(name, value, conf, "rule")


def test_missing_required_field_is_error():
    fields = [_field("invoice_number", None, 0.0),
              _field("total_amount", 100.0)]
    issues = validate("invoice", fields)
    assert fields[0].status == "missing"
    assert any(i.field == "invoice_number" and i.severity == "error"
               for i in issues)


def test_low_confidence_needs_review():
    fields = [_field("invoice_number", "INV-1", 0.4)]
    validate("invoice", fields, review_threshold=0.6)
    assert fields[0].status == "review"


def test_invoice_totals_must_add_up():
    # 7 % and the implied 50 % are not standard rates: nothing can be
    # inferred safely, so the mismatch must be reported
    fields = [_field("subtotal", 100.0), _field("tax_amount", 7.0),
              _field("total_amount", 150.0)]
    issues = validate("invoice", fields)
    assert any("does not match" in i.message for i in issues)
    fields[2].value = 107.0
    fields[2].status = "ok"
    assert not any("does not match" in i.message
                   for i in validate("invoice", fields))


def test_aadhaar_checksum():
    body = "98765432101"
    good = body + pt.verhoeff_check_digit(body)
    bad = body + str((int(pt.verhoeff_check_digit(body)) + 1) % 10)
    for number, expected in ((good, "ok"), (bad, "invalid")):
        fields = [_field("id_type", "Aadhaar"), _field("id_number", number)]
        validate("id_card", fields)
        assert fields[1].status == expected


def test_pan_format():
    fields = [_field("id_type", "PAN"), _field("id_number", "ABCDE12345")]
    validate("id_card", fields)
    assert fields[1].status == "invalid"


def test_future_birth_date_is_invalid():
    fields = [_field("date_of_birth", "2090-01-01")]
    validate("id_card", fields, today=date(2026, 12, 20))
    assert fields[0].status == "invalid"


def test_discharge_before_admission():
    fields = [_field("admission_date", "2026-05-10"),
              _field("discharge_date", "2026-05-01")]
    issues = validate("insurance_claim", fields)
    assert any(i.field == "discharge_date" for i in issues)


def test_misread_total_is_inferred_from_subtotal_and_tax():
    fields = [_field("subtotal", 70144.88), _field("tax_amount", 3507.24),
              _field("total_amount", 73.0)]
    validate("invoice", fields)
    total = fields[2]
    assert total.value == 73652.12
    assert total.method == "inferred" and total.status == "review"
    assert "73.0" in total.message


def test_misread_tax_is_inferred_from_total():
    fields = [_field("subtotal", 1000.0), _field("tax_amount", 1.8),
              _field("total_amount", 1180.0)]
    validate("invoice", fields)
    assert fields[1].value == 180.0


def test_subtotal_inferred_from_consistent_line_items():
    items = [{"amount": 600.0, "consistent": True},
             {"amount": 400.0, "consistent": True}]
    fields = [_field("line_items", items), _field("subtotal", 100.0),
              _field("tax_amount", 180.0), _field("total_amount", 1180.0)]
    validate("invoice", fields)
    assert fields[1].value == 1000.0


def test_consistent_invoice_is_left_alone():
    fields = [_field("subtotal", 1000.0), _field("tax_amount", 180.0),
              _field("total_amount", 1180.0)]
    issues = validate("invoice", fields)
    assert all(f.method == "rule" and f.status == "ok" for f in fields)
    assert not issues
