"""Test configuration: isolate the database and storage in a temp folder.

Environment variables must be set before ``idp.config`` is imported, so
this happens at module import time of conftest (pytest loads it first).
"""

import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_TMP = Path(tempfile.mkdtemp(prefix="idp_tests_"))
atexit.register(shutil.rmtree, _TMP, ignore_errors=True)
os.environ["DATABASE_URL"] = f"sqlite:///{(_TMP / 'test.db').as_posix()}"
os.environ["IDP_LOCAL_STORAGE_DIR"] = str(_TMP / "uploads")
os.environ["IDP_STORAGE"] = "local"
# keep unit tests fast and deterministic: models are tested separately
os.environ.setdefault("IDP_USE_TRANSFORMER", "0")
os.environ.setdefault("IDP_USE_SPACY", "0")
os.environ.setdefault("IDP_WARM_UP", "0")

import pytest  # noqa: E402


def make_text_pdf(lines: list[str]) -> bytes:
    """Build a small digital PDF (with a text layer) in memory."""
    import pymupdf as fitz

    pdf = fitz.open()
    page = pdf.new_page(width=595, height=842)
    y = 60
    for line in lines:
        page.insert_text((50, y), line, fontsize=11)
        y += 20
    data = pdf.tobytes()
    pdf.close()
    return data


INVOICE_LINES = [
    "TAX INVOICE",
    "Acme Global Pvt Ltd",
    "12, MG Road, Pune - 411001",
    "GSTIN: 27ABCDE1234F1Z5",
    "Invoice No: INV-2026-00123",
    "Invoice Date: 15/03/2026",
    "Due Date: 14/04/2026",
    "Bill To:",
    "Zenith Traders",
    "#   Description   Qty   Unit Price   Amount",
    "1   Office Chair   2   4,500.00   9,000.00",
    "2   Desk Lamp   3   1,000.00   3,000.00",
    "Subtotal: Rs. 12,000.00",
    "GST (18%): Rs. 2,160.00",
    "Total Amount: Rs. 14,160.00",
]


@pytest.fixture
def invoice_pdf() -> bytes:
    """A digital invoice PDF that needs no OCR engine."""
    return make_text_pdf(INVOICE_LINES)
