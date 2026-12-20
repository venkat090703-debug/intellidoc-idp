"""Raw document storage: local folder (default) or Amazon S3.

Select with ``IDP_STORAGE=local|s3``. S3 needs ``IDP_S3_BUCKET`` and the
usual AWS credentials (environment variables, ~/.aws or an IAM role).
Files are stored under ``<prefix>/<yyyy>/<mm>/<document id>/<name>`` so
they are easy to audit and to expire with lifecycle rules.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from idp.config import settings


class StorageError(RuntimeError):
    """Raised when a file cannot be saved or read."""


def _safe_name(filename: str) -> str:
    """Strip folders and unusual characters from a user file name."""
    name = Path(filename).name
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)[:120] or "document"


def object_key(document_id: str, filename: str, prefix: str = "") -> str:
    """Build the storage key of a document."""
    now = datetime.now(timezone.utc)
    return f"{prefix}{now:%Y/%m}/{document_id}/{_safe_name(filename)}"


class Storage(ABC):
    """Common interface of storage backends."""

    @abstractmethod
    def save(self, document_id: str, filename: str, data: bytes,
             content_type: str) -> str:
        """Store bytes and return a URI (``file://`` or ``s3://``)."""

    @abstractmethod
    def load(self, uri: str) -> bytes:
        """Return the bytes stored at ``uri``."""

    @abstractmethod
    def delete(self, uri: str) -> None:
        """Remove the object at ``uri`` (no error if already gone)."""


class LocalStorage(Storage):
    """Stores files under a local directory."""

    def __init__(self, root: Path | None = None) -> None:
        """Store files below ``root``.

        Args:
            root: Folder; defaults to ``settings.local_storage_dir``.
        """
        self.root = Path(root or settings.local_storage_dir)

    def _path(self, uri: str) -> Path:
        relative = uri.removeprefix("local://")
        path = (self.root / relative).resolve()
        if self.root.resolve() not in path.parents:
            raise StorageError("Path escapes the storage folder.")
        return path

    def save(self, document_id, filename, data, content_type) -> str:
        """Write ``data`` to disk and return its ``local://`` URI."""
        key = object_key(document_id, filename)
        path = self.root / key
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        except OSError as exc:
            raise StorageError(f"Could not save file: {exc}") from exc
        return f"local://{key}"

    def load(self, uri: str) -> bytes:
        """Read the file at ``uri``; raises :class:`StorageError`."""
        try:
            return self._path(uri).read_bytes()
        except OSError as exc:
            raise StorageError(f"Could not read {uri}: {exc}") from exc

    def delete(self, uri: str) -> None:
        """Delete the file at ``uri`` (no error if it is gone)."""
        path = self._path(uri)
        path.unlink(missing_ok=True)


class S3Storage(Storage):
    """Stores files in an S3 bucket (server-side encrypted)."""

    def __init__(self, bucket: str | None = None,
                 prefix: str | None = None) -> None:
        """Connect to an S3 bucket.

        Args:
            bucket: Bucket name; defaults to ``IDP_S3_BUCKET``.
            prefix: Key prefix; defaults to ``IDP_S3_PREFIX``.

        Raises:
            StorageError: If no bucket is configured.
        """
        import boto3

        self.bucket = bucket or settings.s3_bucket
        if not self.bucket:
            raise StorageError("IDP_S3_BUCKET is not set.")
        self.prefix = prefix if prefix is not None else settings.s3_prefix
        self.client = boto3.client("s3", region_name=settings.aws_region)

    def _key(self, uri: str) -> str:
        return uri.removeprefix(f"s3://{self.bucket}/")

    def save(self, document_id, filename, data, content_type) -> str:
        """Upload ``data`` (AES256 encrypted) and return its ``s3://`` URI."""
        key = object_key(document_id, filename, self.prefix)
        try:
            self.client.put_object(Bucket=self.bucket, Key=key, Body=data,
                                   ContentType=content_type,
                                   ServerSideEncryption="AES256")
        except Exception as exc:  # botocore errors
            raise StorageError(f"S3 upload failed: {exc}") from exc
        return f"s3://{self.bucket}/{key}"

    def load(self, uri: str) -> bytes:
        """Download the object at ``uri``; raises :class:`StorageError`."""
        try:
            obj = self.client.get_object(Bucket=self.bucket,
                                         Key=self._key(uri))
            return obj["Body"].read()
        except Exception as exc:
            raise StorageError(f"S3 download failed: {exc}") from exc

    def delete(self, uri: str) -> None:
        """Delete the object at ``uri``; raises :class:`StorageError`."""
        try:
            self.client.delete_object(Bucket=self.bucket, Key=self._key(uri))
        except Exception as exc:
            raise StorageError(f"S3 delete failed: {exc}") from exc


@lru_cache(maxsize=1)
def get_storage() -> Storage:
    """Return the configured storage backend (cached)."""
    if settings.storage_backend.lower() == "s3":
        return S3Storage()
    return LocalStorage()
