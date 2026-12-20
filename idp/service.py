"""Business-logic layer shared by the FastAPI backend and the Streamlit UI.

``process_and_store`` = run the pipeline, save the original file
(local/S3) and save the structured result (SQLite/PostgreSQL).
"""

from __future__ import annotations

import logging
import uuid

from idp.database import DocumentRepository
from idp.pipeline import DocumentPipeline, PipelineOptions
from idp.schemas import DocumentResult, ValidationIssue
from idp.storage import StorageError, get_storage

log = logging.getLogger(__name__)


def process_and_store(filename: str, data: bytes,
                      options: PipelineOptions | None = None,
                      persist: bool = True) -> DocumentResult:
    """Process one document and (optionally) persist file and result.

    Storage or database problems never lose the extraction result: they
    are logged and reported as a warning issue on the result instead.

    Args:
        filename: Original file name.
        data: File bytes.
        options: Pipeline options.
        persist: Save to storage + database when True.

    Returns:
        The :class:`DocumentResult` with ``document_id`` set when saved.

    Raises:
        IngestionError / OCRError: propagated from the pipeline.
    """
    result = DocumentPipeline(options).process(filename, data)
    if not persist:
        return result
    repo = DocumentRepository()
    try:  # audit hint: the same file was submitted before
        previous = repo.find_by_sha256(result.debug.get("sha256", ""))
    except Exception:  # database down: handled again below
        previous = None
    if previous:
        result.issues.append(ValidationIssue(
            "document", "info",
            f"Identical file already processed on "
            f"{previous['created_at'][:16].replace('T', ' ')} as "
            f"'{previous['filename']}' (id {previous['document_id'][:8]})."))
    document_id = str(uuid.uuid4())
    uri = None
    try:
        uri = get_storage().save(document_id, filename, data,
                                 result.debug.get("content_type", ""))
    except StorageError as exc:
        log.error("Storage failed for %s: %s", filename, exc)
        result.issues.append(ValidationIssue(
            "storage", "warning", f"Original file not stored: {exc}"))
    try:
        result.document_id = repo.save(result, uri, document_id)
    except Exception as exc:  # database down / misconfigured
        log.error("Database save failed for %s: %s", filename, exc)
        result.issues.append(ValidationIssue(
            "database", "warning", f"Result not saved to database: {exc}"))
    return result


def delete_document(document_id: str) -> bool:
    """Delete a document's database rows and its stored file."""
    uri = DocumentRepository().delete(document_id)
    if uri is None:
        return False
    if uri:
        try:
            get_storage().delete(uri)
        except StorageError as exc:
            log.warning("Could not delete stored file %s: %s", uri, exc)
    return True
