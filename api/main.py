"""FastAPI REST backend of IntelliDoc IDP.

Run locally::

    uvicorn api.main:app --reload --port 8000

Interactive docs: http://localhost:8000/docs

Endpoints
---------
GET    /health                               liveness + available engines
POST   /api/v1/documents                     upload 1..n files and process
GET    /api/v1/documents                     list processed documents
GET    /api/v1/documents/stats               counts per type / review
GET    /api/v1/documents/{id}                full result
GET    /api/v1/documents/{id}/file           original file
PATCH  /api/v1/documents/{id}/fields/{name}  reviewer correction
DELETE /api/v1/documents/{id}                delete document + file
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Body, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from idp import __version__
from idp.config import settings
from idp.database import DocumentRepository
from idp.extraction.fields import DOC_TYPE_LABELS
from idp.ingestion import IngestionError
from idp.ocr import OCRError, available_engines
from idp.pipeline import PipelineOptions, warm_up
from idp.service import delete_document, process_and_store
from idp.storage import StorageError, get_storage

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("idp.api")

MAX_FILES_PER_REQUEST = 10
_MODELS_READY = threading.Event()


def _warm_up() -> None:
    timings = warm_up()
    log.info("Models loaded: %s", timings)
    _MODELS_READY.set()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Load models in the background so the first request is fast."""
    if os.getenv("IDP_WARM_UP", "1") != "0":
        threading.Thread(target=_warm_up, name="idp-warm-up",
                         daemon=True).start()
    yield


app = FastAPI(
    lifespan=lifespan,
    title="IntelliDoc IDP API",
    version=__version__,
    description="Upload invoices, ID cards, resumes, claims, medical "
                "records, shipping documents, forms and reports; get "
                "structured, validated fields back.",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])


@app.get("/health", tags=["system"])
def health() -> dict[str, Any]:
    """Liveness probe that also reports the available OCR engines."""
    return {"status": "ok", "version": __version__,
            "ocr_engines": available_engines(),
            "storage": settings.storage_backend,
            "database": settings.database_url.split(":", 1)[0],
            "models_ready": _MODELS_READY.is_set()}


@app.post("/api/v1/documents", tags=["documents"])
async def upload_documents(
    files: list[UploadFile] = File(..., description="PDF / PNG / JPG"),
    ocr_engine: str = Form("auto"),
    languages: str = Form("en", description="Comma separated, e.g. en,hi"),
    doc_type: str | None = Form(None, description="Skip classification"),
    second_opinion: bool = Form(True, description="Re-read weak lines"),
) -> dict[str, Any]:
    """Process up to 10 documents. Each file succeeds or fails on its own."""
    if len(files) > MAX_FILES_PER_REQUEST:
        raise HTTPException(413, f"At most {MAX_FILES_PER_REQUEST} files "
                                 "per request.")
    if doc_type and doc_type not in DOC_TYPE_LABELS:
        raise HTTPException(422, f"Unknown doc_type '{doc_type}'.")
    options = PipelineOptions(
        ocr_engine=ocr_engine,
        languages=[lang.strip() for lang in languages.split(",")
                   if lang.strip()] or ["en"],
        doc_type=doc_type or None, second_opinion=second_opinion)
    results, errors = [], []
    for upload in files:
        name = upload.filename or "upload"
        data = await upload.read(settings.max_file_bytes + 1)
        try:
            # OCR is CPU-bound: keep the event loop free
            result = await run_in_threadpool(process_and_store, name, data,
                                             options)
            results.append(result.to_dict(include_boxes=True))
        except (IngestionError, OCRError) as exc:
            errors.append({"filename": name, "error": str(exc)})
        except Exception as exc:  # never return a bare 500 for one file
            log.exception("Unexpected failure on %s", name)
            errors.append({"filename": name,
                           "error": f"Internal error: {exc}"})
    if not results and errors:
        raise HTTPException(422, detail={"errors": errors})
    return {"results": results, "errors": errors}


@app.get("/api/v1/documents", tags=["documents"])
def list_documents(doc_type: str | None = None,
                   needs_review: bool | None = None,
                   limit: int = Query(50, ge=1, le=500),
                   offset: int = Query(0, ge=0)) -> list[dict]:
    """List processed documents, newest first."""
    return DocumentRepository().list(doc_type, needs_review, limit, offset)


@app.get("/api/v1/documents/stats", tags=["documents"])
def document_stats() -> dict:
    """Totals per document type and number needing review."""
    return DocumentRepository().stats()


@app.get("/api/v1/documents/{document_id}", tags=["documents"])
def get_document(document_id: str) -> dict:
    """Return the stored result of one document."""
    document = DocumentRepository().get(document_id)
    if document is None:
        raise HTTPException(404, "Document not found.")
    return document


@app.get("/api/v1/documents/{document_id}/file", tags=["documents"])
def get_document_file(document_id: str) -> Response:
    """Download the original uploaded file."""
    document = DocumentRepository().get(document_id)
    if document is None or not document.get("storage_uri"):
        raise HTTPException(404, "File not found.")
    try:
        data = get_storage().load(document["storage_uri"])
    except StorageError as exc:
        raise HTTPException(404, str(exc)) from exc
    media = "application/pdf" if document["filename"].lower().endswith(
        ".pdf") else "image/*"
    return Response(content=data, media_type=media, headers={
        "Content-Disposition": f'inline; filename="{document["filename"]}"'})


@app.patch("/api/v1/documents/{document_id}/fields/{field_name}",
           tags=["review"])
def correct_field(document_id: str, field_name: str,
                  value: Any = Body(..., embed=True)) -> dict:
    """Save a human correction; the field becomes ``verified``."""
    if not DocumentRepository().update_field(document_id, field_name, value):
        raise HTTPException(404, "Document or field not found.")
    return DocumentRepository().get(document_id)


@app.delete("/api/v1/documents/{document_id}", tags=["documents"])
def remove_document(document_id: str) -> dict:
    """Delete a document, its fields and its stored file."""
    if not delete_document(document_id):
        raise HTTPException(404, "Document not found.")
    return {"deleted": document_id}
