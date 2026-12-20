"""Named Entity Recognition backends.

* :class:`SpacyNER` - pretrained spaCy pipeline (PERSON, ORG, DATE...).
* :class:`TransformerNER` - a MiniLM (BERT) token-classification model
  that we fine-tuned on document fields
  (see ``scripts/train_transformer_ner.py``).

Both return the same entity dictionaries so the extractor can merge
them. Models are loaded lazily and cached; if a model is missing the
backend reports itself as unavailable instead of crashing the pipeline.
"""

from __future__ import annotations

import logging
import threading
from functools import lru_cache
from pathlib import Path

from idp.config import settings

log = logging.getLogger(__name__)

# spaCy labels -> project labels
_SPACY_MAP = {"PERSON": "PERSON", "ORG": "ORG", "DATE": "DATE",
              "MONEY": "AMOUNT", "GPE": "LOCATION", "LOC": "LOCATION",
              "FAC": "LOCATION"}
_LOCK = threading.Lock()


def _entity(text: str, label: str, start: int, end: int, score: float,
            source: str) -> dict:
    return {"text": text.strip(), "label": label, "start": start,
            "end": end, "score": round(float(score), 3), "source": source}


class SpacyNER:
    """Pretrained spaCy NER (``en_core_web_sm`` by default)."""

    source = "spacy"

    def __init__(self, model_name: str | None = None) -> None:
        """Create a lazy spaCy wrapper (the model loads on first use).

        Args:
            model_name: spaCy package name; defaults to
                ``settings.spacy_model``.
        """
        self.model_name = model_name or settings.spacy_model
        self._nlp = None
        self.error: str | None = None

    def _load(self):
        if self._nlp is None and self.error is None:
            with _LOCK:
                try:
                    import spacy

                    self._nlp = spacy.load(
                        self.model_name,
                        disable=["parser", "lemmatizer", "textcat"])
                except Exception as exc:  # missing model / package
                    self.error = f"spaCy model unavailable: {exc}"
                    log.warning(self.error)
        return self._nlp

    @property
    def available(self) -> bool:
        """True when the spaCy model could be loaded."""
        return self._load() is not None

    def extract(self, text: str) -> list[dict]:
        """Return entities found in ``text`` (empty list when unavailable).

        spaCy gives no per-entity probability, so a fixed prior of 0.7
        is used as its score.
        """
        nlp = self._load()
        if nlp is None or not text.strip():
            return []
        doc = nlp(text[:100_000])  # guard against huge inputs
        return [_entity(ent.text, _SPACY_MAP[ent.label_], ent.start_char,
                        ent.end_char, 0.7, self.source)
                for ent in doc.ents if ent.label_ in _SPACY_MAP
                and "\n" not in ent.text.strip()]


class TransformerNER:
    """Fine-tuned BERT token classifier for document fields."""

    source = "transformer"

    def __init__(self, model_dir: Path | None = None) -> None:
        """Create a lazy wrapper for the fine-tuned token classifier.

        Args:
            model_dir: Folder with ``config.json`` / weights / tokenizer;
                defaults to ``settings.transformer_ner_dir``.
        """
        self.model_dir = Path(model_dir or settings.transformer_ner_dir)
        self._model = None
        self._tokenizer = None
        self.error: str | None = None

    def _load(self):
        if self._model is None and self.error is None:
            with _LOCK:
                if not (self.model_dir / "config.json").exists():
                    self.error = (f"No fine-tuned model in {self.model_dir}; "
                                  "run scripts/train_transformer_ner.py")
                    log.info(self.error)
                    return None
                try:
                    from transformers import (AutoModelForTokenClassification,
                                              AutoTokenizer)
                    from transformers.utils import logging as hf_logging

                    hf_logging.set_verbosity_error()
                    hf_logging.disable_progress_bar()

                    self._tokenizer = AutoTokenizer.from_pretrained(
                        self.model_dir)
                    import torch

                    # weights are stored in float16 to keep the file small
                    self._model = AutoModelForTokenClassification\
                        .from_pretrained(self.model_dir,
                                         dtype=torch.float32).eval()
                except Exception as exc:  # torch/transformers missing
                    self.error = f"Transformer NER unavailable: {exc}"
                    log.warning(self.error)
        return self._model

    @property
    def available(self) -> bool:
        """True when the fine-tuned model could be loaded."""
        return self._load() is not None

    def extract(self, text: str, max_words: int = 120) -> list[dict]:
        """Tag ``text`` line-chunk by line-chunk and merge BIO spans.

        Args:
            text: Cleaned document text.
            max_words: Words per model call (keeps inputs < 512 tokens).

        Returns:
            Entity dictionaries with character offsets into ``text``.
        """
        model = self._load()
        if model is None or not text.strip():
            return []
        import re

        import torch

        words = [(m.group(0), m.start(), m.end())
                 for m in re.finditer(r"\S+", text)]
        id2label = model.config.id2label
        entities: list[dict] = []
        for chunk_start in range(0, len(words), max_words):
            chunk = words[chunk_start:chunk_start + max_words]
            enc = self._tokenizer([w for w, _, _ in chunk],
                                  is_split_into_words=True,
                                  truncation=True, max_length=512,
                                  return_tensors="pt")
            with torch.no_grad():
                probs = model(**enc).logits.softmax(-1)[0]
            word_ids = enc.word_ids(0)
            tags: dict[int, tuple[str, float]] = {}
            for tok_index, word_index in enumerate(word_ids):
                if word_index is None or word_index in tags:
                    continue  # label only the first sub-token of a word
                score, label_id = probs[tok_index].max(-1)
                tags[word_index] = (id2label[int(label_id)], float(score))
            entities.extend(self._merge(chunk, tags, text))
        return entities

    def _merge(self, chunk, tags, text) -> list[dict]:
        """Join B-/I- tagged words into entity spans."""
        spans: list[dict] = []
        current = None
        for index, (_, start, end) in enumerate(chunk):
            tag, score = tags.get(index, ("O", 0.0))
            if tag == "O":
                current = None
                continue
            prefix, label = tag.split("-", 1)
            same_line = current is not None and \
                "\n" not in text[current["end"]:start]
            if prefix == "I" and current and current["label"] == label \
                    and same_line:
                current["end"] = end
                current["scores"].append(score)
            else:
                current = {"label": label, "start": start, "end": end,
                           "scores": [score]}
                spans.append(current)
        return [_entity(text[s["start"]:s["end"]], s["label"], s["start"],
                        s["end"], sum(s["scores"]) / len(s["scores"]),
                        self.source) for s in spans]


@lru_cache(maxsize=1)
def get_spacy() -> SpacyNER:
    """Shared spaCy backend instance."""
    return SpacyNER()


@lru_cache(maxsize=1)
def get_transformer() -> TransformerNER:
    """Shared transformer backend instance."""
    return TransformerNER()


def extract_entities(text: str, use_spacy: bool = True,
                     use_transformer: bool = True) -> list[dict]:
    """Run every enabled and available NER backend on ``text``."""
    entities: list[dict] = []
    if use_transformer and settings.use_transformer:
        entities.extend(get_transformer().extract(text))
    if use_spacy and settings.use_spacy:
        entities.extend(get_spacy().extract(text))
    return entities
