"""Fine-tune a small BERT for document-field NER (token classification).

Labels (BIO scheme): PERSON, ORG, DATE, AMOUNT, ADDRESS, ID.

* Base model: ``sentence-transformers/all-MiniLM-L6-v2`` - a 6-layer
  MiniLM/BERT encoder (22M parameters, safetensors weights). Small enough
  to fine-tune on a laptop CPU and to deploy on free hosting. Pass
  ``--base distilbert/distilbert-base-cased`` (or any HF encoder with
  safetensors weights) for a bigger model.
* Training data: ``data/synthetic/train.jsonl`` with OCR-style noise
  added to the words (labels stay aligned because noise is per word).
* Output: ``models/transformer_ner`` (+ ``reports/ner_metrics.json``
  with entity-level precision / recall / F1 on a held-out split).

Usage::

    python -m scripts.train_transformer_ner --epochs 3
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                          DataCollatorForTokenClassification,
                          get_linear_schedule_with_warmup)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.ocr_noise import noisy_word  # noqa: E402

DATA = ROOT / "data" / "synthetic" / "train.jsonl"
OUT_DIR = ROOT / "models" / "transformer_ner"
REPORT = ROOT / "reports" / "ner_metrics.json"
ENTITY_TYPES = ["PERSON", "ORG", "DATE", "AMOUNT", "ADDRESS", "ID"]
LABELS = ["O"] + [f"{p}-{t}" for t in ENTITY_TYPES for p in ("B", "I")]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
MAX_WORDS = 120  # must match idp.extraction.ner.TransformerNER


def load_base_model(base: str):
    """Load the pretrained encoder with a new token-classification head.

    Only checkpoints in the safe ``safetensors`` format are accepted
    (``use_safetensors=True``), so no pickled code is ever executed.
    """
    return AutoModelForTokenClassification.from_pretrained(
        base, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
        label2id=LABEL2ID, use_safetensors=True)


def to_word_tags(text: str, entities: list[list]) -> tuple[list, list]:
    """Split text into words and give each word a BIO tag."""
    words, tags = [], []
    for match in re.finditer(r"\S+", text):
        start, end = match.span()
        tag = "O"
        for ent_start, ent_end, label in entities:
            if start >= ent_start and end <= ent_end:
                tag = ("B-" if start == ent_start else "I-") + label
                break
        words.append(match.group(0))
        tags.append(tag)
    return words, tags


def make_examples(records: list[dict], noise: float,
                  rng: random.Random) -> list[tuple[list, list]]:
    """Chunk documents into <= MAX_WORDS word sequences."""
    examples = []
    for record in records:
        words, tags = to_word_tags(record["text"], record["entities"])
        if noise:
            words = [noisy_word(w, noise, rng) for w in words]
        for i in range(0, len(words), MAX_WORDS):
            examples.append((words[i:i + MAX_WORDS], tags[i:i + MAX_WORDS]))
    return examples


def encode(tokenizer, examples):
    """Tokenise and align labels to the first sub-token of each word."""
    features = []
    for words, tags in examples:
        enc = tokenizer(words, is_split_into_words=True, truncation=True,
                        max_length=512)
        labels, previous = [], None
        for word_id in enc.word_ids():
            if word_id is None or word_id == previous:
                labels.append(-100)  # ignored by the loss
            else:
                labels.append(LABEL2ID[tags[word_id]])
            previous = word_id
        enc["labels"] = labels
        features.append(dict(enc))
    return features


def spans(tags: list[str]) -> set[tuple[int, int, str]]:
    """Convert a BIO tag list into a set of (start, end, type) spans."""
    found, start, kind = set(), None, None
    for i, tag in enumerate(tags + ["O"]):
        if tag == "O" or tag.startswith("B-") or (
                tag.startswith("I-") and tag[2:] != kind):
            if start is not None:
                found.add((start, i, kind))
            start, kind = (i, tag[2:]) if tag != "O" else (None, None)
    return found


def evaluate(model, tokenizer, examples) -> dict:
    """Entity-level precision / recall / F1 (exact span match)."""
    model.eval()
    tp, fp, fn = Counter(), Counter(), Counter()
    with torch.no_grad():
        for words, tags in examples:
            enc = tokenizer(words, is_split_into_words=True,
                            truncation=True, max_length=512,
                            return_tensors="pt")
            pred_ids = model(**enc).logits.argmax(-1)[0].tolist()
            pred, seen = ["O"] * len(words), set()
            for tok, word_id in enumerate(enc.word_ids(0)):
                if word_id is not None and word_id not in seen:
                    seen.add(word_id)
                    pred[word_id] = LABELS[pred_ids[tok]]
            gold_spans, pred_spans = spans(tags), spans(pred)
            for span in pred_spans:
                (tp if span in gold_spans else fp)[span[2]] += 1
            for span in gold_spans - pred_spans:
                fn[span[2]] += 1
    report = {}
    for kind in ENTITY_TYPES + ["micro"]:
        t = sum(tp.values()) if kind == "micro" else tp[kind]
        p_ = sum(fp.values()) if kind == "micro" else fp[kind]
        n = sum(fn.values()) if kind == "micro" else fn[kind]
        precision = t / (t + p_) if t + p_ else 0.0
        recall = t / (t + n) if t + n else 0.0
        f1 = 2 * precision * recall / (precision + recall) \
            if precision + recall else 0.0
        report[kind] = {"precision": round(precision, 4),
                        "recall": round(recall, 4), "f1": round(f1, 4),
                        "support": t + n}
    return report


def main() -> None:
    """Fine-tune the token classifier and save it with metrics."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--base",
                        default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--noise", type=float, default=0.08)
    parser.add_argument("--docs", type=int, default=600,
                        help="documents to use (CPU time grows linearly)")
    args = parser.parse_args()

    torch.manual_seed(13)
    rng = random.Random(13)
    records = [json.loads(line) for line in DATA.read_text(
        encoding="utf-8").splitlines()]
    rng.shuffle(records)
    records = records[:args.docs]
    split = int(len(records) * 0.85)
    train_examples = make_examples(records[:split], args.noise, rng)
    test_examples = make_examples(records[split:], args.noise, rng)
    print(f"{len(train_examples)} train / {len(test_examples)} test chunks")

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForTokenClassification.from_pretrained(
        args.base, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id=LABEL2ID)
    collator = DataCollatorForTokenClassification(tokenizer)
    loader = DataLoader(encode(tokenizer, train_examples),
                        batch_size=args.batch, shuffle=True,
                        collate_fn=collator)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=0.01)
    total_steps = len(loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(0.1 * total_steps), total_steps)

    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for step, batch in enumerate(loader, 1):
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            running += loss.item()
            if step % 10 == 0:
                print(f"  epoch {epoch} step {step}/{len(loader)} "
                      f"loss {running / step:.4f}", flush=True)
        print(f"epoch {epoch}: loss {running / len(loader):.4f} "
              f"({time.time() - start:.0f}s)")

    metrics = evaluate(model, tokenizer, test_examples)
    print(json.dumps(metrics, indent=2))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # half precision halves the file size (~45 MB) with no accuracy loss;
    # the app loads it back as float32
    model.to(torch.float16).save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({
        "base_model": args.base, "epochs": args.epochs, "lr": args.lr,
        "train_chunks": len(train_examples),
        "test_chunks": len(test_examples),
        "train_seconds": round(time.time() - start), "entity_metrics":
        metrics}, indent=2), encoding="utf-8")
    print(f"saved model to {OUT_DIR}")


if __name__ == "__main__":
    main()
