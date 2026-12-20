"""Rule-based extraction on generated documents of every type.

The synthetic generator gives exact ground truth, so the extractor must
recover the key fields from clean text without any ML model.
"""

import random

import pytest
from faker import Faker

from idp.extraction import extract_fields
from idp.extraction.rules import extract_line_items, find_labeled_value
from scripts.generate_dataset import BUILDERS

KEY_FIELDS = {
    "invoice": ["invoice_number", "invoice_date", "due_date",
                "vendor_gstin", "subtotal", "tax_amount", "total_amount",
                "customer_name"],
    "id_card": ["id_type", "id_number", "name", "date_of_birth", "gender"],
    "resume": ["name", "email", "experience_years", "location"],
    "insurance_claim": ["claim_number", "policy_number", "claimant_name",
                        "hospital_name", "admission_date", "discharge_date",
                        "diagnosis", "claim_amount"],
    "medical_record": ["patient_name", "patient_id", "age", "gender",
                       "visit_date", "doctor_name", "diagnosis"],
    "shipping_document": ["document_number", "ship_date", "shipper",
                          "consignee", "port_of_loading",
                          "port_of_discharge", "invoice_value"],
    "application_form": ["application_number", "scheme", "applicant_name",
                         "date_of_birth", "gender", "address",
                         "application_date", "email"],
    "report": ["title", "organization", "report_date", "author"],
    "utility_bill": ["provider", "account_number", "bill_number",
                     "bill_date", "due_date", "customer_name",
                     "service_address", "billing_period", "units_consumed",
                     "amount_due"],
}


@pytest.mark.parametrize("doc_type", sorted(BUILDERS))
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6])
def test_rules_recover_key_fields(doc_type, seed):
    random.seed(seed)
    Faker.seed(seed)
    doc = BUILDERS[doc_type]()
    text, _ = doc.text_and_entities()
    found = {f.name: f.value for f in extract_fields(doc_type, text, [])}
    for name in KEY_FIELDS[doc_type]:
        if name not in doc.fields:  # e.g. LPG memos have no due date
            continue
        expected = doc.fields[name]
        got = found.get(name)
        if isinstance(expected, str) and name not in {"id_number"}:
            assert str(got).lower() == expected.lower(), (name, text)
        elif name == "id_number":
            assert got == expected.replace(" ", ""), (name, text)
        else:
            assert got == expected, (name, text)


def test_invoice_line_items_are_parsed():
    random.seed(5)
    doc = BUILDERS["invoice"]()
    text, _ = doc.text_and_entities()
    items = extract_line_items(text.splitlines())
    assert [i["amount"] for i in items] == \
        [i["amount"] for i in doc.fields["line_items"]]
    assert all(i["consistent"] for i in items)


def test_labels_must_start_a_cell():
    lines = ["Father's Name: Ravi Kumar", "Name: Asha Kumar"]
    match = find_labeled_value(lines, ("name",), "text")
    assert match.value == "Asha Kumar"


def test_subtotal_is_not_taken_as_total():
    lines = ["Sub Total: 100.00", "Total: 118.00"]
    match = find_labeled_value(lines, ("total",), "amount", prefer_last=True)
    assert match.value == 118.0


def test_value_on_next_line_for_block_labels():
    lines = ["Bill To:", "Zenith Traders", "5, Hill Road"]
    match = find_labeled_value(lines, ("bill to",), "text")
    assert match.value == "Zenith Traders"


def test_ner_fallback_used_when_no_rule():
    text = "Some report text without labels"
    entities = [{"text": "Priya Sharma", "label": "PERSON", "start": 0,
                 "end": 12, "score": 0.9, "source": "transformer"}]
    fields = {f.name: f for f in extract_fields("unknown", text, entities)}
    assert fields["people"].value == ["Priya Sharma"]


def test_amount_with_ocr_noise_inside_number():
    lines = ["Subtotal: INR 70,144.88", "Total Amount: INR 73,E 652.12"]
    match = find_labeled_value(lines, ("total amount",), "amount")
    assert match.value == 73652.12


def test_table_header_tolerates_misread_qty():
    lines = ["Description  aty  Unit Price  Amount",
             "Laptop Stand  10  5,077.37  50,773.70",
             "Subtotal: INR 50,773.70"]
    items = extract_line_items(lines)
    assert items[0]["quantity"] == 10 and items[0]["consistent"]


def test_line_item_without_qty_infers_quantity():
    lines = ["#  Description  Qty  Unit Price  Amount",
             "Office Chair  14,438.07  28,876.14",
             "Subtotal: INR 28,876.14"]
    items = extract_line_items(lines)
    assert items[0]["quantity"] == 2 and items[0]["consistent"]


# two-column resume as PDF text extraction delivers it: the columns of
# one row are joined by two or more spaces
TWO_COLUMN_RESUME = """ANITHA K
FINANCE EXECUTIVE
About Me
Currently working as Finance  EXPERIENCE
Executive in a private company.  ACME TRADERS PRIVATE LIMITED
+91 9876543210  April'2024 - Present.
anitha.k92@example.com  I work as an Executive - Finance.
Gandhi Nagar, Adyar,
Invoice Raising & Verification, along with GST Filing,
Chennai - 20
LANGUAGE
EDUCATION
English  STELLA MARIS COLLEGE
Tamil  M. Com Banking and Insurance Management
2020 - 2022 passed out with 68%
B. Com Bank Management
HSC (2017) 87%
"""


def _resume_fields(text: str) -> dict:
    return {f.name: f for f in extract_fields("resume", text, [])}


def test_resume_name_is_not_a_job_title():
    fields = _resume_fields(TWO_COLUMN_RESUME)
    assert fields["name"].value == "ANITHA K"


def test_resume_name_prefers_email_match_over_heading():
    text = "CURRICULUM VITAE\nRavi Kumar\nravi.kumar@example.com\n"
    assert _resume_fields(text)["name"].value == "Ravi Kumar"


def test_resume_education_ignores_other_column_and_about_me():
    education = _resume_fields(TWO_COLUMN_RESUME)["education"].value
    assert education == ["M. Com Banking and Insurance Management",
                         "B. Com Bank Management", "HSC (2017) 87%"]


def test_resume_education_skips_sentences_and_keeps_year():
    text = ("Ravi Kumar\nravi@example.com\n"
            "experience backed by a B.Com in Accounting and a strong base"
            " for compliance work.\nB.COM  2024\n")
    assert _resume_fields(text)["education"].value == ["B.COM (2024)"]


def test_resume_location_rebuilds_wrapped_address():
    fields = _resume_fields(TWO_COLUMN_RESUME)
    assert fields["location"].value == "Gandhi Nagar, Adyar, Chennai - 20"


def test_resume_location_never_a_phone_number():
    text = "Ravi Kumar  9876543210\nravi@example.com\n"
    entities = [{"text": "9876543210", "label": "ADDRESS", "start": 12,
                 "end": 22, "score": 0.9, "source": "transformer"}]
    fields = {f.name: f for f in extract_fields("resume", text, entities)}
    assert fields["location"].value is None


def test_lpg_cash_memo_fields():
    random.seed(0)
    Faker.seed(0)
    from scripts.generate_dataset import make_lpg_cash_memo

    doc = make_lpg_cash_memo()
    text, _ = doc.text_and_entities()
    found = {f.name: f.value for f in extract_fields("utility_bill", text,
                                                     [])}
    for name, expected in doc.fields.items():
        if isinstance(expected, str):
            assert str(found[name]).lower() == expected.lower(), name
        else:
            assert found[name] == expected, name


def test_noisy_receipt_falls_back_to_date_and_net_amount():
    text = ("CITY GAS AGENCY\nORNo45485  INVNo49019 02/09/26\n"
            "BASE RATE  911.90\nCGST (2.50Z)  22.80\n"
            "NET  =R $s.  957.50\n")
    found = {f.name: f for f in extract_fields("utility_bill", text, [])}
    assert found["bill_date"].value == "2026-09-02"
    assert found["amount_due"].value == 957.50
    assert found["amount_due"].confidence < 0.7  # sent to review
    assert found["provider"].value == "CITY GAS AGENCY"
