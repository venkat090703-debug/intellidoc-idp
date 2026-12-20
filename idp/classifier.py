"""Document-type classification.

Primary: a TF-IDF + Logistic Regression model trained by
``scripts/train_classifier.py`` (word and character n-grams, so it
tolerates OCR spelling noise). Fallback: keyword scoring, used when the
model file is missing so the app still works.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path

from idp.config import settings

log = logging.getLogger(__name__)

# Weighted keywords per type for the rule-based fallback.
KEYWORDS: dict[str, dict[str, float]] = {
    "invoice": {"invoice": 3, "bill to": 2, "gstin": 1.5, "subtotal": 2,
                "qty": 1, "amount due": 2, "tax invoice": 3, "due date": 1},
    "id_card": {"date of birth": 2, "dob": 2, "aadhaar": 3, "permanent "
                "account number": 3, "passport": 2, "identity card": 3,
                "id number": 2, "father": 1, "gender": 1},
    "resume": {"experience": 2, "skills": 2, "education": 2,
               "curriculum vitae": 3, "resume": 3, "projects": 1,
               "certifications": 1, "objective": 1, "linkedin": 1},
    "insurance_claim": {"claim": 3, "policy": 2, "insured": 2,
                        "hospital": 1, "admission": 1, "discharge": 1,
                        "tpa": 2},
    "medical_record": {"patient": 2, "diagnosis": 2, "prescription": 3,
                       "rx": 1, "doctor": 1, "test results": 2, "mg": 1,
                       "blood pressure": 1},
    "shipping_document": {"bill of lading": 4, "consignee": 3,
                          "shipper": 2, "port of loading": 3, "vessel": 2,
                          "gross weight": 2, "delivery note": 3,
                          "container": 1},
    "application_form": {"application": 3, "applicant": 3,
                         "declaration": 2, "signature of applicant": 2,
                         "scheme": 1, "certificate": 1},
    "report": {"report": 3, "executive summary": 3, "quarter": 1,
               "analysis": 1, "conclusion": 2, "recommendations": 2,
               "prepared by": 1},
    "utility_bill": {"consumer no": 3, "units consumed": 3,
                     "billing period": 3, "electricity": 2, "tariff": 2,
                     "meter": 2, "kwh": 2, "arrears": 2, "water bill": 3,
                     "gas bill": 3, "broadband": 2, "service address": 2,
                     "lpg": 3, "cylinder": 2, "gas agency": 3,
                     "refill": 2, "cash memo": 2},
}


def keyword_scores(text: str) -> dict[str, float]:
    """Score each type by weighted keyword hits in ``text``."""
    lower = text.lower()
    scores = {}
    for doc_type, words in KEYWORDS.items():
        scores[doc_type] = sum(
            weight * min(3, len(re.findall(rf"\b{re.escape(w)}\b", lower)))
            for w, weight in words.items())
    return scores


def classify_by_keywords(text: str) -> tuple[str, float]:
    """Rule-based classification; returns ``(type, confidence)``."""
    scores = keyword_scores(text)
    total = sum(scores.values())
    best = max(scores, key=scores.get)
    if total == 0 or scores[best] < 3:
        return "unknown", 0.0
    return best, round(scores[best] / total, 3)


@lru_cache(maxsize=1)
def _load_model(path: str):
    if not Path(path).exists():
        log.info("Classifier model %s not found; using keywords.", path)
        return None
    try:
        import joblib

        return joblib.load(path)
    except Exception as exc:  # corrupted / incompatible pickle
        log.warning("Could not load classifier %s: %s", path, exc)
        return None


def classify(text: str, min_confidence: float = 0.35) -> tuple[str, float]:
    """Predict the document type of ``text``.

    Args:
        text: Cleaned document text.
        min_confidence: Below this probability the type is ``unknown``.

    Returns:
        ``(doc_type, confidence)``.
    """
    if len(text.strip()) < 15:
        return "unknown", 0.0
    model = _load_model(str(settings.classifier_path))
    if model is None:
        return classify_by_keywords(text)
    probabilities = model.predict_proba([text])[0]
    best = int(probabilities.argmax())
    confidence = float(probabilities[best])
    if confidence < min_confidence:
        return "unknown", round(confidence, 3)
    return str(model.classes_[best]), round(confidence, 3)
