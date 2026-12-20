"""Evaluate the full pipeline on the rendered evaluation set.

For every file in ``data/synthetic/eval`` the complete pipeline runs
(ingestion -> OCR -> NLP -> validation) and its output is compared with
the ground truth written by ``generate_dataset.py``.

Metrics
-------
* document-type classification accuracy
* OCR text similarity (1 - normalised character edit ratio)
* field accuracy per document type, per field and per input format
  (dates/amounts/IDs exact, names/addresses fuzzy >= 0.85, lists by
  recall of the expected items)

Usage::

    python -m scripts.evaluate [--limit 24] [--engine easyocr]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from idp.extraction.fields import specs_for  # noqa: E402
from idp.pipeline import PipelineOptions, process_file  # noqa: E402

EVAL_DIR = ROOT / "data" / "synthetic" / "eval"
REPORT_DIR = ROOT / "reports"


def _norm(value) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def similarity(a, b) -> float:
    """Character-level similarity of two strings in [0, 1]."""
    return SequenceMatcher(None, _norm(a), _norm(b)).ratio()


def field_score(kind: str, expected, predicted) -> float:
    """Score one predicted field against its ground truth (0..1)."""
    if predicted in (None, "", []):
        return 0.0
    if kind in {"amount", "number"}:
        try:
            return float(abs(float(predicted) - float(expected)) < 0.011)
        except (TypeError, ValueError):
            return 0.0
    if kind in {"date", "id", "email"}:
        return float(_norm(predicted).replace(" ", "")
                     == _norm(expected).replace(" ", ""))
    if kind == "phone":
        return float(re.sub(r"\D", "", str(predicted))[-10:]
                     == re.sub(r"\D", "", str(expected))[-10:])
    if kind == "table":
        expected_amounts = sorted(round(i["amount"], 2) for i in expected)
        got = sorted(round(i["amount"], 2) for i in predicted)
        hits = sum(1 for a in expected_amounts if a in got)
        return hits / max(len(expected_amounts), len(got))
    if kind == "list":
        hits = sum(1 for item in expected
                   if any(similarity(item, p) >= 0.85 or
                          _norm(item) in _norm(p) for p in predicted))
        return hits / len(expected) if expected else 1.0
    return float(similarity(expected, predicted) >= 0.85)


def main() -> None:
    """Run the pipeline on the eval set and write the reports."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--engine", default="auto")
    args = parser.parse_args()

    labels = [json.loads(line) for line in (EVAL_DIR / "labels.jsonl")
              .read_text(encoding="utf-8").splitlines()]
    if args.limit:
        labels = labels[:args.limit]
    options = PipelineOptions(ocr_engine=args.engine)

    per_type = defaultdict(list)
    per_field = defaultdict(list)
    per_format = defaultdict(list)
    rows, type_hits, similarities, timings = [], 0, [], []
    for index, label in enumerate(labels, 1):
        start = time.perf_counter()
        result = process_file(str(EVAL_DIR / label["file"]), options)
        timings.append(time.perf_counter() - start)
        type_ok = result.doc_type == label["doc_type"]
        type_hits += type_ok
        text_sim = similarity(label["text"], result.cleaned_text)
        similarities.append(text_sim)

        # score fields with the *true* type's schema so a wrong
        # classification counts as missed fields
        predicted = result.field_map() if type_ok else {}
        kinds = {s.name: s.kind for s in specs_for(label["doc_type"])}
        scores = {}
        for name, expected in label["fields"].items():
            score = field_score(kinds.get(name, "text"), expected,
                                predicted.get(name))
            scores[name] = round(score, 3)
            per_field[f"{label['doc_type']}.{name}"].append(score)
            per_type[label["doc_type"]].append(score)
            per_format[label["format"]].append(score)
        doc_score = sum(scores.values()) / len(scores)
        rows.append({"file": label["file"], "format": label["format"],
                     "doc_type": label["doc_type"],
                     "predicted_type": result.doc_type,
                     "ocr_engine": result.ocr_engine,
                     "text_similarity": round(text_sim, 3),
                     "field_accuracy": round(doc_score, 3),
                     "seconds": round(timings[-1], 2),
                     "field_scores": scores})
        print(f"[{index}/{len(labels)}] {label['file']}: type "
              f"{'OK' if type_ok else 'WRONG ' + result.doc_type}, "
              f"fields {doc_score:.0%}, text {text_sim:.0%}, "
              f"{timings[-1]:.1f}s")

    def mean(values):
        return round(sum(values) / len(values), 4) if values else 0.0

    all_scores = [s for scores in per_type.values() for s in scores]
    summary = {
        "documents": len(labels),
        "classification_accuracy": round(type_hits / len(labels), 4),
        "mean_text_similarity": mean(similarities),
        "overall_field_accuracy": mean(all_scores),
        "mean_seconds_per_document": mean(timings),
        "field_accuracy_by_type": {k: mean(v) for k, v in per_type.items()},
        "field_accuracy_by_format": {k: mean(v)
                                     for k, v in per_format.items()},
        "field_accuracy_by_field": {k: mean(v) for k, v in
                                    sorted(per_field.items())},
    }
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "evaluation.json").write_text(
        json.dumps({"summary": summary, "documents": rows}, indent=2),
        encoding="utf-8")
    write_markdown(summary)
    print(json.dumps({k: v for k, v in summary.items()
                      if k != "field_accuracy_by_field"}, indent=2))


def write_markdown(summary: dict) -> None:
    """Write a human-readable ``reports/evaluation.md``."""
    lines = ["# Pipeline evaluation", "",
             f"Documents: **{summary['documents']}**  ",
             "Document-type accuracy: "
             f"**{summary['classification_accuracy']:.1%}**  ",
             f"Overall field accuracy: "
             f"**{summary['overall_field_accuracy']:.1%}**  ",
             f"OCR text similarity: "
             f"**{summary['mean_text_similarity']:.1%}**  ",
             f"Mean time per document: "
             f"**{summary['mean_seconds_per_document']:.1f} s**", "",
             "## Field accuracy by document type", "",
             "| Document type | Accuracy |", "|---|---|"]
    lines += [f"| {k} | {v:.1%} |"
              for k, v in summary["field_accuracy_by_type"].items()]
    lines += ["", "## Field accuracy by input format", "",
              "| Format | Accuracy |", "|---|---|"]
    lines += [f"| {k} | {v:.1%} |"
              for k, v in summary["field_accuracy_by_format"].items()]
    lines += ["", "## Field accuracy by field", "", "| Field | Accuracy |",
              "|---|---|"]
    lines += [f"| {k} | {v:.1%} |"
              for k, v in summary["field_accuracy_by_field"].items()]
    (REPORT_DIR / "evaluation.md").write_text("\n".join(lines) + "\n",
                                              encoding="utf-8")


if __name__ == "__main__":
    main()
