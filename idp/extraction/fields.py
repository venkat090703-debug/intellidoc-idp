"""Field schema: which fields each document type should produce.

The same specification drives extraction, validation (required
fields, value types), the UI tables and the synthetic dataset's ground
truth, so it lives in one place.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FieldSpec:
    """Describes one output field.

    Attributes:
        name: Machine name used in JSON / database.
        label: Human readable label for the UI.
        kind: ``text`` | ``date`` | ``amount`` | ``id`` | ``number`` |
            ``list`` | ``table`` | ``email`` | ``phone``.
        required: Missing required fields are flagged for review.
        labels: Text labels that precede the value on the document.
        ner_label: NER entity label usable as a fallback source.
    """

    name: str
    label: str
    kind: str = "text"
    required: bool = False
    labels: tuple[str, ...] = ()
    ner_label: str | None = None


F = FieldSpec  # short alias to keep the tables below readable

DOC_TYPE_LABELS = {
    "invoice": "Invoice",
    "id_card": "ID Card (KYC)",
    "resume": "Resume / CV",
    "insurance_claim": "Insurance Claim",
    "medical_record": "Medical Record",
    "shipping_document": "Shipping / Logistics",
    "application_form": "Government Application Form",
    "report": "Business Report",
    "utility_bill": "Utility Bill (Address Proof)",
    "unknown": "Unknown Document",
}

FIELD_SPECS: dict[str, list[FieldSpec]] = {
    "invoice": [
        F("invoice_number", "Invoice Number", "id", True,
          ("invoice no", "invoice number", "invoice #", "inv no",
           "invoice id", "bill no")),
        F("invoice_date", "Invoice Date", "date", True,
          ("invoice date", "date of issue", "bill date", "dated")),
        F("due_date", "Due Date", "date", False, ("due date", "payment due")),
        F("vendor_name", "Vendor", "text", True,
          ("from", "seller", "vendor", "sold by"), "ORG"),
        F("vendor_gstin", "Vendor GSTIN", "id", False, ("gstin", "gst no")),
        F("customer_name", "Bill To", "text", False,
          ("bill to", "billed to", "customer", "buyer"), "ORG"),
        F("subtotal", "Subtotal", "amount", False, ("subtotal", "sub total")),
        F("tax_amount", "Tax", "amount", False,
          ("gst", "tax", "igst", "vat")),
        F("total_amount", "Total Amount", "amount", True,
          ("grand total", "total amount", "amount due", "total due",
           "total")),
        F("currency", "Currency", "text"),
        F("line_items", "Line Items", "table"),
    ],
    "id_card": [
        F("id_type", "ID Type", "text", True, ("id type", "document type")),
        F("id_number", "ID Number", "id", True,
          ("id number", "id no", "pan", "aadhaar no", "aadhaar number",
           "passport no", "card no")),
        F("name", "Name", "text", True, ("name", "full name"), "PERSON"),
        F("father_name", "Father's Name", "text", False,
          ("father's name", "father name", "s/o", "d/o")),
        F("date_of_birth", "Date of Birth", "date", True,
          ("date of birth", "dob", "birth date")),
        F("gender", "Gender", "text", False, ("gender", "sex")),
        F("address", "Address", "text", False, ("address",), "ADDRESS"),
    ],
    "resume": [
        F("name", "Candidate Name", "text", True, (), "PERSON"),
        F("email", "Email", "email", True, ("email", "e-mail")),
        F("phone", "Phone", "phone", False, ("phone", "mobile", "contact")),
        F("location", "Location", "text", False, ("location", "address"),
          "ADDRESS"),
        F("experience_years", "Experience (years)", "number"),
        F("skills", "Skills", "list"),
        F("education", "Education", "list"),
        F("organizations", "Organizations", "list", False, (), "ORG"),
        F("links", "Links", "list"),
    ],
    "insurance_claim": [
        F("claim_number", "Claim Number", "id", False,
          ("claim no", "claim number", "claim id")),
        F("policy_number", "Policy Number", "id", True,
          ("policy no", "policy number")),
        F("claimant_name", "Claimant / Patient", "text", True,
          ("claimant name", "insured name", "patient name", "name of insured",
           "claimant"), "PERSON"),
        F("hospital_name", "Hospital", "text", False,
          ("hospital name", "hospital"), "ORG"),
        F("admission_date", "Admission Date", "date", False,
          ("date of admission", "admission date")),
        F("discharge_date", "Discharge Date", "date", False,
          ("date of discharge", "discharge date")),
        F("diagnosis", "Diagnosis", "text", False, ("diagnosis",)),
        F("claim_amount", "Claim Amount", "amount", True,
          ("claim amount", "amount claimed", "total claimed")),
    ],
    "medical_record": [
        F("patient_name", "Patient Name", "text", True,
          ("patient name", "patient"), "PERSON"),
        F("patient_id", "Patient ID", "id", False,
          ("patient id", "mrn", "uhid", "reg no")),
        F("age", "Age", "number", False, ("age",)),
        F("gender", "Gender", "text", False, ("gender", "sex")),
        F("visit_date", "Visit Date", "date", True,
          ("visit date", "date of visit", "date")),
        F("doctor_name", "Doctor", "text", False,
          ("consulting doctor", "doctor", "physician"), "PERSON"),
        F("diagnosis", "Diagnosis", "text", True, ("diagnosis",)),
        F("prescriptions", "Prescriptions", "list"),
        F("test_results", "Test Results", "list"),
    ],
    "shipping_document": [
        F("document_number", "B/L / Shipment No", "id", True,
          ("bill of lading no", "b/l no", "bil no", "b l no", "b1l no",
           "shipment no", "awb no",
           "delivery note no", "consignment no")),
        F("ship_date", "Shipment Date", "date", False,
          ("shipment date", "date of shipment", "ship date", "date")),
        F("shipper", "Shipper", "text", False, ("shipper", "consignor"),
          "ORG"),
        F("consignee", "Consignee", "text", True, ("consignee",), "ORG"),
        F("port_of_loading", "Port of Loading", "text", False,
          ("port of loading", "origin")),
        F("port_of_discharge", "Port of Discharge", "text", False,
          ("port of discharge", "destination")),
        F("invoice_value", "Invoice Value", "amount", False,
          ("invoice value", "declared value", "value")),
        F("gross_weight", "Gross Weight", "text", False,
          ("gross weight", "weight")),
    ],
    "application_form": [
        F("application_number", "Application No", "id", True,
          ("application no", "application number", "reference no")),
        F("scheme", "Service / Scheme", "text", False,
          ("service applied for", "scheme", "service")),
        F("applicant_name", "Applicant Name", "text", True,
          ("applicant name", "name of applicant", "full name", "name"),
          "PERSON"),
        F("date_of_birth", "Date of Birth", "date", False,
          ("date of birth", "dob")),
        F("gender", "Gender", "text", False, ("gender",)),
        F("address", "Address", "text", False,
          ("residential address", "address"), "ADDRESS"),
        F("phone", "Phone", "phone", False, ("mobile", "phone")),
        F("email", "Email", "email", False, ("email",)),
        F("application_date", "Application Date", "date", False,
          ("date of application", "application date", "date")),
    ],
    "utility_bill": [
        F("provider", "Provider", "text", True,
          ("provider", "supplier", "board"), "ORG"),
        F("account_number", "Consumer / Account No", "id", True,
          ("consumer no", "consumer number", "account no",
           "account number", "customer id", "service no", "ca no")),
        F("bill_number", "Bill No", "id", False,
          ("bill no", "bill number", "cash memo no", "memo no",
           "invoice no")),
        F("bill_date", "Bill Date", "date", True,
          ("bill date", "date of bill", "bill issue date", "issue date",
           "date")),
        F("due_date", "Due Date", "date", False,
          ("due date", "pay by", "last date")),
        F("customer_name", "Customer Name", "text", True,
          ("customer name", "consumer name", "details of receiver",
           "name"), "PERSON"),
        F("service_address", "Service Address", "text", True,
          ("service address", "supply address", "address"), "ADDRESS"),
        F("billing_period", "Billing Period", "text", False,
          ("billing period", "bill period", "period")),
        F("units_consumed", "Units Consumed", "text", False,
          ("units consumed", "consumption", "units", "data used",
           "quantity")),
        F("amount_due", "Amount Due", "amount", True,
          ("total amount due", "amount due", "net payable",
           "amount payable", "total payable", "net amount")),
    ],
    "report": [
        F("title", "Title", "text", True),
        F("report_date", "Report Date", "date", False,
          ("report date", "date", "dated")),
        F("author", "Author", "text", False,
          ("prepared by", "author", "submitted by"), "PERSON"),
        F("organization", "Organization", "text", False,
          ("organization", "organisation", "company"), "ORG"),
        F("key_figures", "Key Figures", "list"),
    ],
    "unknown": [
        F("people", "People", "list", False, (), "PERSON"),
        F("organizations", "Organizations", "list", False, (), "ORG"),
        F("dates", "Dates", "list"),
        F("amounts", "Amounts", "list"),
        F("emails", "Emails", "list"),
        F("phones", "Phones", "list"),
    ],
}


def specs_for(doc_type: str) -> list[FieldSpec]:
    """Return the field specs of a document type (``unknown`` fallback)."""
    return FIELD_SPECS.get(doc_type, FIELD_SPECS["unknown"])
