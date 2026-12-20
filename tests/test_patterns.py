"""Tests for regex patterns, parsers and checksums."""

from datetime import date

import pytest

from idp.extraction import patterns as pt


@pytest.mark.parametrize("text,expected", [
    ("15/03/2026", date(2026, 3, 15)),
    ("15-03-2026", date(2026, 3, 15)),
    ("2026-03-15", date(2026, 3, 15)),
    ("15 Mar 2026", date(2026, 3, 15)),
    ("March 15, 2026", date(2026, 3, 15)),
    ("15th March 2026", date(2026, 3, 15)),
])
def test_parse_date_formats(text, expected):
    assert pt.parse_date(text) == expected


def test_parse_date_rejects_garbage():
    assert pt.parse_date("31/02/2026") is None
    assert pt.parse_date("hello") is None


@pytest.mark.parametrize("text,expected", [
    ("Rs. 1,23,456.50", 123456.5),
    ("$1,234.5", 1234.5),
    ("INR 999", 999.0),
])
def test_parse_amount(text, expected):
    assert pt.parse_amount(text) == expected


def test_currency_detection():
    assert pt.detect_currency("Total Rs. 100") == "INR"
    assert pt.detect_currency("USD 45,000.00") == "USD"
    assert pt.detect_currency("no money") is None


def test_verhoeff_round_trip():
    body = "23456789012"
    number = body + pt.verhoeff_check_digit(body)
    assert pt.verhoeff_valid(number)
    wrong = number[:-1] + str((int(number[-1]) + 1) % 10)
    assert not pt.verhoeff_valid(wrong)


def test_id_patterns():
    assert pt.PAN.fullmatch("ABCPE1234F")
    assert pt.GSTIN.fullmatch("27ABCDE1234F1Z5")
    assert pt.PASSPORT.fullmatch("K1234567")
    assert pt.EMAIL.search("mail me: a.b@example.co.in").group(0) == \
        "a.b@example.co.in"


def test_repair_id_fixes_ocr_lookalikes():
    assert pt.repair_id("O2BOWLW45398726", "GSTIN") == "02BOWLW4539B7Z6"
    assert pt.repair_id("ABCDE12З4F", "PAN") is None  # Cyrillic: no fix
    assert pt.repair_id("A8CDE1234F", "PAN") == "ABCDE1234F"
    assert pt.repair_id("TOO-SHORT", "PAN") is None


def test_repair_email_and_slashes():
    assert pt.repair_email("keya dave6O@outlookcom") == \
        "keya.dave60@outlook.com"
    assert pt.repair_email("neel sampath4@outlook com Phone: +91-84027") \
        == "neel.sampath4@outlook.com"
    assert pt.repair_email("no at sign") is None
    assert pt.repair_slashes("POLI2026/306968") == "POL/2026/306968"
    assert pt.repair_slashes("INV-2024-0001") == "INV-2024-0001"
