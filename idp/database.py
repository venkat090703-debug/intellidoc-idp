"""Relational storage of extraction results (SQLAlchemy 2.0).

SQLite is used by default (zero setup); set ``DATABASE_URL`` to a
PostgreSQL URL (e.g. Amazon RDS) for production - the schema is the
same.

Schema::

    documents            one row per processed upload (audit trail)
      id, filename, sha256, storage_uri, doc_type, status, ...
    extracted_fields     one row per field (easy to query / report on)
      id, document_id -> documents.id, name, value_json, confidence,
      method, status, corrected_value_json, reviewed_at
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from sqlalchemy import (Boolean, DateTime, Float, ForeignKey, Integer, String,
                        Text, create_engine, func, select)
from sqlalchemy.orm import (DeclarativeBase, Mapped, Session, mapped_column,
                            relationship, sessionmaker)

from idp.config import settings
from idp.schemas import DocumentResult, needs_attention


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base class for the ORM models."""


class DocumentRecord(Base):
    """A processed document."""

    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True,
                                    default=lambda: str(uuid.uuid4()))
    filename: Mapped[str] = mapped_column(String(255))
    content_type: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int] = mapped_column(Integer)
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    storage_uri: Mapped[str | None] = mapped_column(String(512))
    doc_type: Mapped[str] = mapped_column(String(32), index=True)
    doc_type_confidence: Mapped[float] = mapped_column(Float)
    ocr_engine: Mapped[str] = mapped_column(String(64))
    page_count: Mapped[int] = mapped_column(Integer)
    mean_ocr_confidence: Mapped[float] = mapped_column(Float)
    needs_review: Mapped[bool] = mapped_column(Boolean, index=True)
    status: Mapped[str] = mapped_column(String(16), default="processed")
    raw_text: Mapped[str] = mapped_column(Text)
    cleaned_text: Mapped[str] = mapped_column(Text)
    issues_json: Mapped[str] = mapped_column(Text, default="[]")
    entities_json: Mapped[str] = mapped_column(Text, default="[]")
    processing_ms: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, index=True)

    fields: Mapped[list[FieldRecord]] = relationship(
        back_populates="document", cascade="all, delete-orphan",
        order_by="FieldRecord.position")


class FieldRecord(Base):
    """One extracted field of a document."""

    __tablename__ = "extracted_fields"

    id: Mapped[int] = mapped_column(Integer, primary_key=True,
                                    autoincrement=True)
    document_id: Mapped[str] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    position: Mapped[int] = mapped_column(Integer)
    name: Mapped[str] = mapped_column(String(64), index=True)
    value_json: Mapped[str] = mapped_column(Text)
    confidence: Mapped[float] = mapped_column(Float)
    method: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16))
    message: Mapped[str] = mapped_column(Text, default="")
    corrected_value_json: Mapped[str | None] = mapped_column(Text)
    reviewed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True))

    document: Mapped[DocumentRecord] = relationship(back_populates="fields")

    @property
    def value(self):
        """Corrected value if a reviewer changed it, else the original."""
        raw = self.corrected_value_json or self.value_json
        return json.loads(raw)


@lru_cache(maxsize=4)
def get_engine(url: str | None = None):
    """Create (once) the SQLAlchemy engine and the tables."""
    url = url or settings.database_url
    kwargs = {}
    if url.startswith("sqlite"):
        db_file = url.removeprefix("sqlite:///")
        if db_file and db_file != ":memory:":
            Path(db_file).parent.mkdir(parents=True, exist_ok=True)
        kwargs["connect_args"] = {"check_same_thread": False}
    engine = create_engine(url, pool_pre_ping=True, **kwargs)
    Base.metadata.create_all(engine)
    return engine


def get_session(url: str | None = None) -> Session:
    """Open a new ORM session (use as a context manager)."""
    return sessionmaker(bind=get_engine(url), expire_on_commit=False)()


class DocumentRepository:
    """All database reads/writes in one place."""

    def __init__(self, url: str | None = None) -> None:
        """Create a repository.

        Args:
            url: SQLAlchemy URL; ``None`` uses ``settings.database_url``.
        """
        self.url = url

    def save(self, result: DocumentResult, storage_uri: str | None,
             document_id: str | None = None) -> str:
        """Persist a pipeline result and return its document id."""
        debug = result.debug
        record = DocumentRecord(
            id=document_id or str(uuid.uuid4()),
            filename=result.filename,
            content_type=debug.get("content_type", "application/octet"),
            size_bytes=debug.get("size_bytes", 0),
            sha256=debug.get("sha256", ""),
            storage_uri=storage_uri,
            doc_type=result.doc_type,
            doc_type_confidence=result.doc_type_confidence,
            ocr_engine=result.ocr_engine,
            page_count=len(result.pages),
            mean_ocr_confidence=result.mean_ocr_confidence,
            needs_review=result.needs_review,
            status="needs_review" if result.needs_review else "processed",
            raw_text=result.raw_text,
            cleaned_text=result.cleaned_text,
            issues_json=json.dumps([i.to_dict() for i in result.issues]),
            entities_json=json.dumps(result.entities),
            processing_ms=result.processing_ms,
        )
        for position, field in enumerate(result.fields):
            record.fields.append(FieldRecord(
                position=position, name=field.name,
                value_json=json.dumps(field.value, default=str),
                confidence=float(field.confidence), method=field.method,
                status=field.status, message=field.message))
        with get_session(self.url) as session:
            session.add(record)
            session.commit()
        return record.id

    def get(self, document_id: str) -> dict | None:
        """Return one document with its fields as a dictionary."""
        with get_session(self.url) as session:
            record = session.get(DocumentRecord, document_id)
            return self.to_dict(record, full=True) if record else None

    def list(self, doc_type: str | None = None, needs_review: bool | None
             = None, limit: int = 50, offset: int = 0) -> list[dict]:
        """List recent documents (newest first) with optional filters."""
        query = select(DocumentRecord).order_by(
            DocumentRecord.created_at.desc())
        if doc_type:
            query = query.where(DocumentRecord.doc_type == doc_type)
        if needs_review is not None:
            query = query.where(DocumentRecord.needs_review == needs_review)
        with get_session(self.url) as session:
            rows = session.scalars(query.limit(limit).offset(offset)).all()
            return [self.to_dict(row) for row in rows]

    def find_by_sha256(self, sha256: str) -> dict | None:
        """Most recent earlier upload with identical content, if any."""
        query = (select(DocumentRecord)
                 .where(DocumentRecord.sha256 == sha256)
                 .order_by(DocumentRecord.created_at.desc()).limit(1))
        with get_session(self.url) as session:
            row = session.scalars(query).first()
            return self.to_dict(row) if row else None

    def review_notes(self, document_ids: list[str]
                     ) -> dict[str, list[tuple[str, str]]]:
        """Why each document needs review: ``(field, reason)`` pairs.

        Covers fields that are low-confidence, invalid or missing with a
        message, plus document-level validation errors (one entry per
        field, so a missing field is not reported twice).
        """
        notes: dict[str, list[tuple[str, str]]] = {i: [] for i in
                                                    document_ids}
        if not document_ids:
            return notes
        with get_session(self.url) as session:
            fields = session.scalars(select(FieldRecord).where(
                FieldRecord.document_id.in_(document_ids))
                .order_by(FieldRecord.position)).all()
            for f in fields:
                if not needs_attention(f.status, f.message):
                    continue
                reason = f.message or (
                    f"confidence {f.confidence:.0%} is below the review "
                    "threshold" if f.status == "review" else f.status)
                notes[f.document_id].append((f.name, reason))
            docs = session.scalars(select(DocumentRecord).where(
                DocumentRecord.id.in_(document_ids))).all()
            for doc in docs:
                seen = {name for name, _ in notes[doc.id]}
                for issue in json.loads(doc.issues_json or "[]"):
                    field = issue.get("field", "document")
                    if issue.get("severity") == "error" and field not in seen:
                        notes[doc.id].append((field, issue.get("message", "")))
                        seen.add(field)
        return notes

    def stats(self) -> dict:
        """Counts per document type and review status."""
        with get_session(self.url) as session:
            per_type = dict(session.execute(
                select(DocumentRecord.doc_type, func.count())
                .group_by(DocumentRecord.doc_type)).all())
            review = session.scalar(select(func.count()).where(
                DocumentRecord.needs_review.is_(True))) or 0
        return {"total": sum(per_type.values()), "by_type": per_type,
                "needs_review": review}

    def update_field(self, document_id: str, name: str, value) -> bool:
        """Store a reviewer's correction and mark the field verified."""
        with get_session(self.url) as session:
            field = session.scalar(select(FieldRecord).where(
                FieldRecord.document_id == document_id,
                FieldRecord.name == name))
            if field is None:
                return False
            field.corrected_value_json = json.dumps(value, default=str)
            field.status = "verified"
            field.reviewed_at = _now()
            document = session.get(DocumentRecord, document_id)
            document.needs_review = any(
                needs_attention(f.status, f.message)
                for f in document.fields)
            document.status = "needs_review" if document.needs_review \
                else "reviewed"
            session.commit()
            return True

    def delete(self, document_id: str) -> str | None:
        """Delete a document; returns its storage URI (or None)."""
        with get_session(self.url) as session:
            record = session.get(DocumentRecord, document_id)
            if record is None:
                return None
            uri = record.storage_uri
            session.delete(record)
            session.commit()
            return uri or ""

    @staticmethod
    def to_dict(record: DocumentRecord, full: bool = False) -> dict:
        """Serialise a document row (``full`` adds fields and text)."""
        data = {
            "document_id": record.id, "filename": record.filename,
            "doc_type": record.doc_type,
            "doc_type_confidence": round(record.doc_type_confidence, 3),
            "ocr_engine": record.ocr_engine, "page_count": record.page_count,
            "mean_ocr_confidence": round(record.mean_ocr_confidence, 3),
            "needs_review": record.needs_review, "status": record.status,
            "processing_ms": record.processing_ms,
            "created_at": record.created_at.isoformat(),
            "storage_uri": record.storage_uri, "sha256": record.sha256,
        }
        if full:
            data["fields"] = [{
                "name": f.name, "value": f.value,
                "original_value": json.loads(f.value_json),
                "confidence": round(f.confidence, 3), "method": f.method,
                "status": f.status, "message": f.message,
                "reviewed_at": f.reviewed_at.isoformat()
                if f.reviewed_at else None} for f in record.fields]
            data["issues"] = json.loads(record.issues_json)
            data["entities"] = json.loads(record.entities_json)
            data["raw_text"] = record.raw_text
            data["cleaned_text"] = record.cleaned_text
        return data
