"""Train the document-type classifier (TF-IDF + Logistic Regression).

Features: word 1-2 grams + character 3-5 grams (robust to OCR typos).
Training texts are augmented with OCR-style noise. Metrics are written
to ``reports/classifier_metrics.json``.

Usage::

    python -m scripts.train_classifier
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.ocr_noise import noisy_text  # noqa: E402

DATA = ROOT / "data" / "synthetic" / "train.jsonl"
MODEL_PATH = ROOT / "models" / "doc_classifier.joblib"
REPORT_PATH = ROOT / "reports" / "classifier_metrics.json"


def build_model() -> Pipeline:
    """Create the untrained scikit-learn pipeline."""
    features = FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                  sublinear_tf=True, lowercase=True)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                  min_df=3, sublinear_tf=True,
                                  max_features=40000)),
    ])
    return Pipeline([("features", features),
                     ("clf", LogisticRegression(max_iter=2000, alpha=0.2))])


def main() -> None:
    """Train TF-IDF + LogisticRegression and save model + metrics."""
    rng = random.Random(7)
    records = [json.loads(line) for line in DATA.read_text(
        encoding="utf-8").splitlines()]
    texts = [r["text"] for r in records]
    labels = [r["doc_type"] for r in records]
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=42)
    # augmentation: every training text once clean, once OCR-noisy
    x_aug = x_train + [noisy_text(t, 0.12, rng) for t in x_train]
    y_aug = y_train + y_train
    # tiny "unknown"-style texts teach the model to stay unsure
    model = build_model().fit(x_aug, y_aug)

    x_test_noisy = [noisy_text(t, 0.12, rng) for t in x_test]
    predictions = model.predict(x_test_noisy)
    metrics = {
        "train_size": len(x_aug), "test_size": len(x_test),
        "accuracy_noisy_test": round(accuracy_score(y_test, predictions), 4),
        "macro_f1_noisy_test": round(f1_score(y_test, predictions,
                                              average="macro"), 4),
        "report": classification_report(y_test, predictions,
                                         output_dict=True, zero_division=0),
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)
    REPORT_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(classification_report(y_test, predictions, zero_division=0))
    print(f"saved {MODEL_PATH} (accuracy on noisy test = "
          f"{metrics['accuracy_noisy_test']:.3f})")


if __name__ == "__main__":
    main()
