# IntelliDoc IDP — Intelligent Document Processing

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://venkat090703-debug-intellidoc-idp-app-xliypj.streamlit.app/)

**Live demo:** https://venkat090703-debug-intellidoc-idp-app-xliypj.streamlit.app/
(Streamlit Community Cloud; if the app was asleep, click *"Yes, get this
app back up"* and wait about a minute while the models load).

Turn **invoices, KYC ID cards, utility bills (address proof), resumes,
insurance claims, medical records, shipping documents, government forms
and business reports**
(PDF / JPG / PNG) into **validated, structured data** using OCR, NLP and
deep learning — with a Streamlit web app, a FastAPI REST backend, a
database, cloud storage and Docker/AWS deployment.

> GUVI × HCL final project — *Intelligent Document Processing System
> using NLP, Computer Vision and Cloud Deployment*.

![pipeline](https://img.shields.io/badge/OCR-RapidOCR%20%7C%20Tesseract%20%7C%20EasyOCR-blue)
![nlp](https://img.shields.io/badge/NER-fine--tuned%20BERT%20%2B%20spaCy-green)
![api](https://img.shields.io/badge/API-FastAPI-teal)
![ui](https://img.shields.io/badge/UI-Streamlit-red)

---

## Features

* **Multi-format ingestion** — PDF (digital and scanned, multi-page),
  JPG, PNG; type, size, signature and readability checks; batch upload.
* **OpenCV preprocessing** — resize, grayscale, denoise, deskew
  (projection profile), adaptive threshold; every step viewable in the UI.
* **Dynamic OCR routing** — PDF text layer → RapidOCR (English, ONNX,
  ~5× faster than EasyOCR) → Tesseract → EasyOCR, with word bounding
  boxes and confidences. **Second opinion:** low-confidence lines are
  re-read (enlarged crop + second engine) and the readings vote;
  multilingual OCR (English, Hindi,
  Tamil, Telugu, Kannada, Marathi, Bengali, French, German, Spanish).
  See [Language support](#language-support) — field extraction is
  English-only.
* **Document classification** — TF-IDF + Logistic Regression trained
  with OCR-noise augmentation (keyword fallback).
* **Hybrid entity extraction** — regex/label rules + **fine-tuned
  transformer (MiniLM/BERT) token classifier** (PERSON, ORG, DATE, AMOUNT, ADDRESS, ID) + spaCy
  NER; invoice line-item table parsing.
* **OCR error repair** — position-aware fixes for PAN/GSTIN (O↔0,
  B↔8, Z↔2), damaged e-mails, "/" read as "I", stray letters in amounts,
  missing table quantities inferred from price × qty = amount.
* **Speed** — models pre-loaded at start-up, denoising only when the
  image is actually noisy, coarse-to-fine deskew, a result cache for
  re-uploaded files (same SHA-256 → instant), per-stage timings shown in
  the UI and returned by the API (`timings_ms`).
* **Amount reconciliation** — when OCR misses or garbles an invoice
  total / tax, it is recomputed from line items and a standard GST rate
  and marked "inferred" for review.
* **Business-rule validation** — required fields, date sanity, totals
  (subtotal + tax = total, line items = subtotal), PAN / GSTIN /
  passport formats, **Aadhaar Verhoeff checksum**, e-mail / phone.
* **Confidence & human review** — per-field confidence (rule prior ×
  OCR confidence, boosted when rule and model agree); low-confidence
  fields highlighted; corrections saved with an audit trail.
* **Persistence** — original files in local storage or **Amazon S3**;
  results in **SQLite** or **PostgreSQL / Amazon RDS** (SQLAlchemy).
* **REST API** — upload, list, get, download, correct, delete.
* **Deployment** — Streamlit Community Cloud, Hugging Face Spaces,
  Docker, docker-compose (Postgres + API + UI), AWS EC2 / ECS.

## Supported documents and fields

| Type | Fields |
|---|---|
| Invoice | invoice no, invoice/due date, vendor, vendor GSTIN, bill-to, subtotal, tax, total, currency, **line items** |
| ID card (KYC) | ID type (PAN/Aadhaar/Passport), ID number, name, father's name, DOB, gender, address |
| Utility bill (KYC address proof) | provider, consumer/account no, bill no, bill date, due date, customer name, service address, billing period, units consumed, amount due — flags bills older than 90 days as address proof |
| Resume | name, e-mail, phone, location, years of experience, skills, education, organisations, links |
| Insurance claim | claim no, policy no, claimant, hospital, admission/discharge dates, diagnosis, claim amount |
| Medical record | patient name/ID, age, gender, visit date, doctor, diagnosis, prescriptions, test results |
| Shipping document | B/L / delivery note no, date, shipper, consignee, ports, invoice value, gross weight |
| Application form | application no, service, applicant, DOB, gender, address, phone, e-mail, date |
| Report | title, date, author, organisation, key figures |
| Unknown | people, organisations, dates, amounts, e-mails, phones |

Resumes are often laid out in two columns, which PDF text extraction
reads as one line with the columns joined by wide gaps. The resume rules
therefore work **per cell**. A name may contain initials ("Priya K"),
and job titles or headings ("FINANCE EXECUTIVE", "About Me") are never
taken as the name. A name that matches the e-mail address wins.
Education keeps only the degree cells, so a language from the next
column or a summary sentence does not leak in.

### Language support

| Stage | Languages |
|---|---|
| OCR (reading the text) | 10: English, Hindi, Tamil, Telugu, Kannada, Marathi, Bengali, French, German, Spanish. Choose them on the Scan page or with `IDP_OCR_LANGUAGES`. |
| Classification, field extraction, NER | **English only.** The keywords, label rules, regexes, spaCy `en_core_web_sm` and the fine-tuned MiniLM model are all English. |

A Hindi or Tamil document is therefore read correctly, and its text can
be downloaded. Its fields are found only where the labels or values are
in English: bilingual forms, numbers, dates, IDs, e-mails and amounts.
Supporting another language needs that language's label keywords in
`idp/extraction/fields.py`, plus a multilingual NER model such as
`xlm-roberta-base` fine-tuned with `scripts/train_transformer_ner.py`.

---

## Architecture / workflow

```
            ┌──────────────┐        ┌──────────────────┐
 Browser ──▶│ Streamlit UI │──(opt)▶│ FastAPI REST API │
            │   app.py     │        │   api/main.py    │
            └──────┬───────┘        └────────┬─────────┘
                   └──────────┬──────────────┘
                              ▼
                 idp/service.py  process_and_store()
                              │
   ┌──────────────────────────┼─────────────────────────────────────┐
   │ idp/pipeline.py                                                │
   │  1 ingestion.py      validate + load pages (PyMuPDF / Pillow)  │
   │  2 preprocessing.py  resize, gray, denoise, deskew, threshold  │
   │  3 ocr/router.py     pdf-text │ RapidOCR │ Tesseract │ EasyOCR │
   │  4 cleaning.py       normalise text                            │
   │  5 classifier.py     document type                             │
   │  6 extraction/       rules + fine-tuned MiniLM + spaCy         │
   │  7 validation.py     business rules, confidence → review       │
   └──────────────────────────┬─────────────────────────────────────┘
                 ┌────────────┴────────────┐
                 ▼                         ▼
        storage.py (local / S3)   database.py (SQLite / PostgreSQL)
```

## Project structure

```
IntelliDoc_IDP/
├── app.py                     Streamlit entry point (page router)
├── views/                     UI pages: home, scan, vault, insights, codex
├── ui/                        theme (CSS), SVG artwork, HUD widgets, logic
├── static/fonts/              bundled Orbitron / Chakra Petch / JetBrains Mono
├── api/main.py                FastAPI backend
├── idp/                       core package (one module per stage)
│   ├── config.py  schemas.py  ingestion.py  preprocessing.py
│   ├── cleaning.py  classifier.py  validation.py  pipeline.py
│   ├── service.py  storage.py  database.py
│   ├── ocr/        base.py  rapidocr_engine.py  easyocr_engine.py
│   │               tesseract_engine.py  router.py
│   └── extraction/ fields.py  patterns.py  rules.py  ner.py  extractor.py
├── scripts/
│   ├── generate_dataset.py    synthetic labelled documents
│   ├── train_classifier.py    TF-IDF + Logistic Regression
│   ├── train_transformer_ner.py  BERT fine-tuning (token classification)
│   ├── evaluate.py            end-to-end accuracy report
│   ├── run_notebook.py        executes the demo notebook with this venv
│   └── ocr_noise.py           OCR-style data augmentation
├── models/                    trained classifier + fine-tuned MiniLM NER
├── data/samples/              one demo document per type
├── reports/                   evaluation / classifier / NER metrics
├── notebooks/IDP_demo.ipynb   the pipeline in action, stage by stage
├── tests/                     pytest suite (unit + API integration)
├── deploy/AWS.md              EC2 / ECS / S3 / RDS deployment guide
├── Dockerfile  docker-compose.yml  packages.txt  .streamlit/config.toml
├── requirements.txt  requirements-dev.txt  pyproject.toml  .env.example
├── run_app.ps1  run_api.ps1  run_tests.ps1  run_all.ps1  run_all.sh
├── README.md
```

---

## Setup

Requirements: **Python 3.10 – 3.13**, Git. Optional: Tesseract
(`apt install tesseract-ocr` / [Windows installer](https://github.com/UB-Mannheim/tesseract/wiki)) —
without it RapidOCR (English) and EasyOCR (other languages) are used.

```bash
git clone https://github.com/<your-user>/intellidoc-idp.git
cd intellidoc-idp
python -m venv .venv
# Windows: .\.venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt     # tests, lint, notebook, data generator
cp .env.example .env                    # optional settings
```

The trained models are committed in `models/`, so the app works right
away. To rebuild everything (dataset → models → tests → evaluation):

```bash
./run_all.sh          # Windows: .\run_all.ps1
```

## Usage

**Web app**

```bash
streamlit run app.py                     # http://localhost:8501
```

A cyber-HUD interface with five pages, each in its own colour world:

| Page | Colours | What it does |
|---|---|---|
| **Home** | graphite / black | animated command deck; four module buttons only |
| **Scan Lab** | cyan | upload or pick samples → **Initiate scan**; report, OCR overlay, fields, corrections, downloads |
| **Data Vault** | violet | every stored document, filters, record inspector, corrections |
| **Insights** | amber | charts of processed documents + benchmark accuracy |
| **Codex** | emerald | what the app is and how the pipeline works |

* **Review explanations** — hover (desktop) or tap (phone) a `REVIEW ?`,
  `INVALID ?` or `MISSING ?` status chip to see exactly what to check.
* **Delay alert** — if a scan runs clearly longer than usual (or the
  models are still loading), a pop-up and a banner explain why.
* **Mobile ready** — tables turn into cards, tiles and charts stack with
  even spacing, the nav bar collapses to icons.
* **Page transitions** — each page has its own entrance effect (CRT
  power-on, scanner sweep, hologram, bar curtain, terminal boot).
* Extracted fields are shown as status-coloured cards.
* Fonts are bundled (`static/fonts/`), so the look works offline too.

**REST API**

```bash
uvicorn api.main:app --reload --port 8000   # docs: http://localhost:8000/docs
curl -F "files=@data/samples/sample_invoice.jpg" http://localhost:8000/api/v1/documents
```

**Python**

```python
from idp.pipeline import process_file
result = process_file("data/samples/sample_invoice.jpg")
print(result.doc_type, result.field_map())
```

**Full stack with Docker** (PostgreSQL + API + UI)

```bash
docker compose up --build
```

## Tests and code quality

```bash
python -m ruff check .     # PEP 8 (79-char lines), imports, naming, bugbear
python -m pytest -q        # unit + integration tests (temp DB/storage)
```

## Results

End-to-end evaluation on 54 unseen generated documents (9 types × clean
PNG, simulated phone/scanner JPG, digital PDF) — `python -m scripts.evaluate`,
full tables in [reports/evaluation.md](reports/evaluation.md):

| Metric | Result |
|---|---|
| Document-type classification accuracy | **100 %** |
| Field extraction accuracy (all fields) | **100 %** on this set (previous 48-doc set: 99.7 %; v1: 98.2 %) |
| OCR text similarity vs. ground truth | **99.97 %** |
| Field accuracy — digital PDF / clean PNG / noisy scan JPG | 100 % / 100 % / 100 % (previous set: JPG 99.2 %) |
| Fine-tuned NER (MiniLM) entity F1, noisy hold-out | **96.7 %** ([reports/ner_metrics.json](reports/ner_metrics.json)) |
| Classifier accuracy on OCR-noisy hold-out | 100 % ([reports/classifier_metrics.json](reports/classifier_metrics.json)) |
| Mean time per document (CPU, all formats) | **3.2 s** (v1 with EasyOCR: 18.2 s) |
| Time per image page (RapidOCR) / digital PDF / repeat upload | ~4–6 s / 0.4 s / <0.05 s |

On earlier random sets the misses were single fields on noisy JPG scans
(a GSTIN or an insurance-claim field), so expect about 99.7 % rather than
a guaranteed 100 %. The validator flags such fields
(format / checksum / totals) so a reviewer can correct them in the UI.

> Numbers are on synthetic documents with exact ground truth; real-world
> documents with unseen layouts will score lower on layout-dependent
> fields, which is what the confidence + review workflow is for.

## Data

* `scripts/generate_dataset.py` creates the labelled data (Faker
  `en_IN`): 1,350 training texts with entity spans, 54 rendered
  evaluation files (clean PNG, simulated scans as JPG, digital PDF) and
  one sample per type. All people, companies and ID numbers are fake;
  ID cards are printed as **SPECIMEN**.
* Real datasets from the brief can be used directly with
  `process_file()`: [Kaggle invoices](https://www.kaggle.com/search?q=invoice+dataset),
  [Kaggle resumes](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset),
  [RVL-CDIP](https://huggingface.co/datasets/aharley/rvl_cdip) (document
  classes for training the classifier).

## Deployment

* **Streamlit Community Cloud** (live, see the link at the top) — New
  app → this repo → `app.py`, Python 3.13 (`packages.txt` installs
  Tesseract, `requirements.txt` the CPU stack).
* **Hugging Face Spaces** — Docker Space using the `Dockerfile` with
  `app_port: 8501` (Docker Spaces need a PRO plan since 2026).
* **AWS** — EC2 + docker compose, S3 for documents, RDS PostgreSQL, or
  ECS Fargate with auto-scaling: see **[deploy/AWS.md](deploy/AWS.md)**.

## Configuration

All settings are environment variables (see `.env.example`):
`IDP_OCR_ENGINE`, `IDP_OCR_LANGUAGES`, `IDP_MAX_FILE_MB`,
`IDP_MAX_PAGES`, `IDP_REVIEW_THRESHOLD`, `DATABASE_URL`, `IDP_STORAGE`,
`IDP_S3_BUCKET`, `IDP_API_URL`, `TESSERACT_CMD`, …

## Tech stack

OpenCV · EasyOCR · Tesseract · PyMuPDF · Pillow · PyTorch · Hugging
Face Transformers (MiniLM fine-tuning) · spaCy · scikit-learn · FastAPI ·
Streamlit · SQLAlchemy (SQLite / PostgreSQL) · boto3 (S3) · Docker ·
pytest · ruff

