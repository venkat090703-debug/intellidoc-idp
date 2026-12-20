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
}


@pytest.mark.parametrize("doc_type", sorted(BUILDERS))
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_rules_recover_key_fields(doc_type, seed):
    random.seed(seed)
    Faker.seed(seed)
    doc = BUILDERS[doc_type]()
    text, _ = doc.text_and_entities()
    found = {f.name: f.value for f in extract_fields(doc_type, text, [])}
    for name in KEY_FIELDS[doc_type]:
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
