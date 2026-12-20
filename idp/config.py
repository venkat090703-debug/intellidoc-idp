"""Central configuration, read once from environment variables.

Every setting has a safe default so the project runs with zero
configuration on any OS. Put overrides in a ``.env`` file (see
``.env.example``) or in the hosting platform's secrets.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # python-dotenv is optional at runtime
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover - dotenv is in requirements
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Quieter third-party libraries (Windows symlink notice, tokenizer threads)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _env_bool(name: str, default: bool) -> bool:
    """Read a boolean environment variable ("1", "true", "yes" = True)."""
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_list(name: str, default: str) -> list[str]:
    """Read a comma separated environment variable into a list."""
    raw = os.getenv(name, default)
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    """All tunable settings of the system."""

    # --- ingestion limits -------------------------------------------------
    max_file_mb: float = float(os.getenv("IDP_MAX_FILE_MB", "10"))
    max_pages: int = int(os.getenv("IDP_MAX_PAGES", "10"))
    allowed_extensions: tuple[str, ...] = (".pdf", ".png", ".jpg", ".jpeg")

    # --- OCR ----------------------------------------------------------------
    # "auto" picks the PDF text layer when present, then Tesseract if the
    # binary is installed, then EasyOCR.
    ocr_engine: str = os.getenv("IDP_OCR_ENGINE", "auto")
    ocr_languages: list[str] = field(
        default_factory=lambda: _env_list("IDP_OCR_LANGUAGES", "en"))
    pdf_render_dpi: int = int(os.getenv("IDP_PDF_DPI", "200"))
    tesseract_cmd: str | None = os.getenv("TESSERACT_CMD")

    # --- NLP ----------------------------------------------------------------
    spacy_model: str = os.getenv("IDP_SPACY_MODEL", "en_core_web_sm")
    transformer_ner_dir: Path = Path(os.getenv(
        "IDP_TRANSFORMER_NER_DIR",
        str(PROJECT_ROOT / "models" / "transformer_ner")))
    classifier_path: Path = Path(os.getenv(
        "IDP_CLASSIFIER_PATH",
        str(PROJECT_ROOT / "models" / "doc_classifier.joblib")))
    use_spacy: bool = _env_bool("IDP_USE_SPACY", True)
    use_transformer: bool = _env_bool("IDP_USE_TRANSFORMER", True)

    # --- validation ---------------------------------------------------------
    # Fields whose confidence is below this are flagged for manual review.
    review_threshold: float = float(os.getenv("IDP_REVIEW_THRESHOLD", "0.6"))

    # --- persistence --------------------------------------------------------
    database_url: str = os.getenv(
        "DATABASE_URL",
        f"sqlite:///{(PROJECT_ROOT / 'data' / 'idp.db').as_posix()}")
    storage_backend: str = os.getenv("IDP_STORAGE", "local")  # local | s3
    local_storage_dir: Path = Path(os.getenv(
        "IDP_LOCAL_STORAGE_DIR", str(PROJECT_ROOT / "data" / "uploads")))
    s3_bucket: str | None = os.getenv("IDP_S3_BUCKET")
    s3_prefix: str = os.getenv("IDP_S3_PREFIX", "documents/")
    aws_region: str = os.getenv("AWS_DEFAULT_REGION", "ap-south-1")

    # --- API ----------------------------------------------------------------
    api_url: str | None = os.getenv("IDP_API_URL")  # used by the Streamlit UI

    @property
    def max_file_bytes(self) -> int:
        """Maximum upload size in bytes."""
        return int(self.max_file_mb * 1024 * 1024)


settings = Settings()
