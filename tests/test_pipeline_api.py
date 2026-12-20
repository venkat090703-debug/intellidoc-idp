"""End-to-end tests: pipeline, persistence and REST API.

A digital PDF is used so no OCR engine is needed (text-layer route).
"""

from fastapi.testclient import TestClient

from api.main import app
from idp.database import DocumentRepository
from idp.ocr.base import group_into_lines
from idp.pipeline import DocumentPipeline, PipelineOptions
from idp.schemas import OCRWord
from idp.service import process_and_store

client = TestClient(app)


def test_line_grouping_orders_words():
    words = [OCRWord("World", 0.9, (120, 10, 200, 30)),
             OCRWord("Second", 0.9, (10, 50, 90, 70)),
             OCRWord("Hello", 0.9, (10, 12, 100, 31))]
    lines = group_into_lines(words)
    assert [ln.text for ln in lines] == ["Hello World", "Second"]


def test_pipeline_on_digital_pdf(invoice_pdf):
    result = DocumentPipeline(PipelineOptions(doc_type="invoice")).process(
        "invoice.pdf", invoice_pdf)
    fields = result.field_map()
    assert result.ocr_engine == "pdf-text"
    assert fields["invoice_number"] == "INV-2026-00123"
    assert fields["invoice_date"] == "2026-03-15"
    assert fields["total_amount"] == 14160.0
    assert fields["vendor_gstin"] == "27ABCDE1234F1Z5"
    assert len(fields["line_items"]) == 2
    assert not [i for i in result.issues if i.severity == "error"]


def test_service_persists_result(invoice_pdf):
    result = process_and_store("invoice.pdf", invoice_pdf,
                               PipelineOptions(doc_type="invoice"))
    stored = DocumentRepository().get(result.document_id)
    assert stored["filename"] == "invoice.pdf"
    assert stored["storage_uri"].startswith("local://")
    names = {f["name"]: f["value"] for f in stored["fields"]}
    assert names["total_amount"] == 14160.0


def test_api_full_lifecycle(invoice_pdf):
    assert client.get("/health").json()["status"] == "ok"

    response = client.post(
        "/api/v1/documents",
        files=[("files", ("invoice.pdf", invoice_pdf, "application/pdf")),
               ("files", ("bad.txt", b"nope", "text/plain"))],
        data={"doc_type": "invoice"})
    assert response.status_code == 200
    body = response.json()
    assert len(body["results"]) == 1 and len(body["errors"]) == 1
    doc_id = body["results"][0]["document_id"]

    listing = client.get("/api/v1/documents", params={"doc_type":
                                                      "invoice"}).json()
    assert any(d["document_id"] == doc_id for d in listing)

    patched = client.patch(f"/api/v1/documents/{doc_id}/fields/customer_name",
                           json={"value": "Zenith Traders Pvt Ltd"}).json()
    field = next(f for f in patched["fields"]
                 if f["name"] == "customer_name")
    assert field["status"] == "verified"
    assert field["value"] == "Zenith Traders Pvt Ltd"

    assert client.get(f"/api/v1/documents/{doc_id}/file").content == \
        invoice_pdf
    assert client.delete(f"/api/v1/documents/{doc_id}").status_code == 200
    assert client.get(f"/api/v1/documents/{doc_id}").status_code == 404


def test_api_rejects_only_bad_files():
    response = client.post("/api/v1/documents",
                           files=[("files", ("x.exe", b"MZ", "app/x"))])
    assert response.status_code == 422


def test_review_notes_explain_flagged_documents(invoice_pdf):
    result = process_and_store("invoice.pdf", invoice_pdf,
                               PipelineOptions(doc_type="invoice",
                                               review_threshold=0.999))
    repo = DocumentRepository()
    notes = repo.review_notes([result.document_id])
    assert result.needs_review
    assert notes[result.document_id]
    fields = [name for name, _ in notes[result.document_id]]
    assert len(fields) == len(set(fields))  # each field reported once
    assert all(reason for _, reason in notes[result.document_id])
    assert repo.review_notes([]) == {}
