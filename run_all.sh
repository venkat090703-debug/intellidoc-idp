#!/usr/bin/env bash
# Rebuild everything on Linux/macOS: dataset -> models -> tests -> evaluation
set -euo pipefail
cd "$(dirname "$0")"
python -m scripts.generate_dataset --train 1200 --eval 48
python -m scripts.train_classifier
python -m scripts.train_transformer_ner --epochs 3
python -m ruff check .
python -m pytest -q
python -m scripts.evaluate
