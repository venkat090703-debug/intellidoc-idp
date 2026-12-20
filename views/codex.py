"""Codex - what IntelliDoc is and how it works (emerald world)."""

from __future__ import annotations

import json

import streamlit as st

from idp.config import PROJECT_ROOT
from idp.extraction.fields import DOC_TYPE_LABELS, specs_for
from idp.ocr import available_engines
from ui import art
from ui import components as ui
from ui.core import start_warm_up
from ui.theme import apply_theme

P = apply_theme("codex")
ui.navbar()
ui.page_header("CODEX · MOD-04", "Codex",
               "What IntelliDoc is, how a document travels through it and "
               "how to use it.", "ABOUT ▸ PIPELINE ▸ GUIDE")

CODEX_CSS = """
.brief{font-size:1.02rem;line-height:1.7;color:#d6efe4;}
.brief b{color:var(--acc);font-weight:600;}
.brief p{margin:0 0 .8rem;}
.flow{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));
  gap:2.1rem var(--gap);counter-reset:stage;}
.node{position:relative;padding:1rem .95rem .95rem;min-height:150px;
  border:1px solid rgba(0,255,156,.4);background:rgba(0,20,13,.78);
  display:flex;flex-direction:column;gap:.4rem;}
.node::before{counter-increment:stage;content:"0" counter(stage);
  position:absolute;top:-.7rem;left:.8rem;padding:.05rem .45rem;
  font-family:var(--font-m);font-size:.62rem;letter-spacing:.1em;
  color:#001208;background:var(--acc);}
.node .ico{color:var(--acc);}
.node h5{margin:0 !important;padding:0 !important;font-size:.8rem !important;
  letter-spacing:.14em;text-transform:uppercase;color:#fff;}
.node p{margin:0;color:var(--ink);font-size:.84rem;line-height:1.45;}
.node code{font-size:.66rem;color:var(--acc2);background:none;padding:0;}
.node::after{content:"";position:absolute;top:50%;right:calc(-1 * var(--gap));
  width:var(--gap);height:2px;background:linear-gradient(90deg,var(--acc),
  transparent);}
.node:nth-child(4)::after{top:auto;bottom:-2.1rem;right:50%;width:2px;
  height:2.1rem;background:linear-gradient(180deg,var(--acc),transparent);}
.node:nth-child(8)::after{display:none;}
.flow .node:nth-child(5){grid-column:4;grid-row:2;}
.flow .node:nth-child(6){grid-column:3;grid-row:2;}
.flow .node:nth-child(7){grid-column:2;grid-row:2;}
.flow .node:nth-child(8){grid-column:1;grid-row:2;}
.flow .node:nth-child(5)::after,.flow .node:nth-child(6)::after,
.flow .node:nth-child(7)::after{right:auto;left:calc(-1 * var(--gap));
  background:linear-gradient(270deg,var(--acc),transparent);}
.classes{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));
  gap:var(--gap);}
.cls{padding:.9rem;border:1px solid rgba(0,255,156,.28);
  background:rgba(0,18,12,.7);display:flex;flex-direction:column;gap:.35rem;}
.cls .ico{color:var(--acc);}
.cls b{font-family:var(--font-d);font-size:.72rem;letter-spacing:.12em;
  text-transform:uppercase;color:#fff;}
.cls span{font-family:var(--font-m);font-size:.66rem;color:var(--ink);
  line-height:1.5;}
.steps{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));
  gap:var(--gap);}
.step{padding:1rem;border-left:3px solid var(--acc);
  background:rgba(0,255,156,.05);}
.step i{font-style:normal;font-family:var(--font-d);font-size:1.6rem;
  color:var(--acc);display:block;line-height:1;}
.step b{display:block;font-family:var(--font-d);font-size:.76rem;
  letter-spacing:.14em;text-transform:uppercase;margin:.5rem 0 .3rem;}
.step span{color:var(--ink);font-size:.88rem;line-height:1.5;}
.stack{display:flex;flex-wrap:wrap;gap:.55rem;justify-content:center;}
.stack span{font-family:var(--font-m);font-size:.7rem;letter-spacing:.08em;
  padding:.35rem .7rem;border:1px solid rgba(0,255,156,.35);color:#cfeee0;
  background:rgba(0,255,156,.05);}
.stack span b{color:var(--acc);font-weight:400;margin-right:.35rem;}
@media (max-width:900px){
  .flow,.classes{grid-template-columns:repeat(2,minmax(0,1fr));}
  .flow .node:nth-child(n){grid-column:auto;grid-row:auto;}
  .node::after{display:none !important;}
}
@media (max-width:700px){
  .flow,.classes,.steps{grid-template-columns:1fr;}
  .flow{gap:1.4rem;}
  .node{min-height:0;}
  .node:not(:last-child)::after{display:block !important;top:auto;
    bottom:-1.4rem;left:1.4rem;right:auto;width:2px;height:1.4rem;
    background:linear-gradient(180deg,var(--acc),transparent);}
  .brief{font-size:.95rem;}
}
"""

STAGES = [
    ("ingest", "Ingestion", "Checks file type, size, signature and pages; "
     "renders PDF pages.", "ingestion.py"),
    ("preprocess", "Preprocess", "Resize, grayscale, denoise only if noisy, "
     "deskew, threshold.", "preprocessing.py"),
    ("ocr", "OCR router", "PDF text layer → RapidOCR → Tesseract → EasyOCR, "
     "+ second opinion.", "ocr/router.py"),
    ("clean", "Cleaning", "Unicode, look-alike digits, spacing and noise "
     "repaired.", "cleaning.py"),
    ("classify", "Classify", "TF-IDF + logistic regression picks one of 8 "
     "document classes.", "classifier.py"),
    ("ner", "Extract", "Label rules + fine-tuned MiniLM NER + spaCy find "
     "the fields.", "extraction/"),
    ("validate", "Validate", "Formats, checksums (Verhoeff), dates, totals "
     "& reconciliation.", "validation.py"),
    ("store", "Store", "Files to local / S3, results to SQLite / "
     "PostgreSQL, ready for review.", "database.py"),
]

STACK = [("OCR", "RapidOCR · EasyOCR · Tesseract"), ("VISION", "OpenCV"),
         ("PDF", "PyMuPDF"), ("NLP", "spaCy · Transformers · MiniLM"),
         ("ML", "scikit-learn · PyTorch"), ("API", "FastAPI"),
         ("UI", "Streamlit · Altair"), ("DB", "SQLAlchemy"),
         ("CLOUD", "Docker · AWS S3 / EC2")]

ui.render(f"<style>{CODEX_CSS}</style>")

# ---------------------------------------------------------------- brief ---
left, right = st.columns(2)
with left, st.container(key="panel_brief"):
    ui.section("What is IntelliDoc", "ABT-01")
    ui.render(
        "<div class='brief'><p><b>IntelliDoc</b> is an intelligent document "
        "processing system. It reads scanned or digital documents — "
        "invoices, ID cards, utility bills, resumes, insurance claims, "
        "medical records, shipping papers, application forms and reports "
        "— and turns them "
        "into <b>clean, validated, structured data</b>.</p><p>It combines "
        "<b>computer vision</b> (image clean-up), <b>OCR</b> (reading text), "
        "<b>machine learning</b> (document classification), <b>deep "
        "learning NER</b> (finding names, dates, amounts, IDs) and "
        "<b>business rules</b> (checking that the data makes sense). "
        "Anything uncertain is flagged so a person reviews only what "
        "matters.</p></div>")

with right, st.container(key="panel_glance"):
    ui.section("At a glance", "ABT-02")
    report = PROJECT_ROOT / "reports" / "evaluation.json"
    summary = (json.loads(report.read_text(encoding="utf-8"))
               .get("summary", {}) if report.exists() else {})
    ui.tiles([
        ("Document classes", str(len(DOC_TYPE_LABELS) - 1),
         "auto-detected"),
        ("Field accuracy", f"{summary.get('overall_field_accuracy', 0):.1%}",
         f"{summary.get('documents', 0)}-document benchmark"),
        ("Classification", f"{summary.get('classification_accuracy', 0):.0%}",
         "document type"),
        ("Speed", f"{summary.get('mean_seconds_per_document', 0):.1f}"
                  "<small>s</small>", "per document, CPU"),
    ], columns=2)

# ------------------------------------------------------------- pipeline ---
with st.container(key="panel_flow"):
    ui.section("How it works · the pipeline", "PIP-03")
    nodes = "".join(
        f"<div class='node'><span class='ico'>{art.icon(ico, P.acc, 26)}"
        f"</span><h5>{ui.esc(name)}</h5><p>{ui.esc(desc)}</p>"
        f"<code>idp/{ui.esc(src)}</code></div>"
        for ico, name, desc, src in STAGES)
    ui.render(f"<div class='flow'>{nodes}</div>")

# -------------------------------------------------------------- classes ---
with st.container(key="panel_classes"):
    ui.section("Document classes & key fields", "CLS-04")
    cards = ""
    for key, name in DOC_TYPE_LABELS.items():
        if key == "unknown":
            continue
        fields = ", ".join(s.label for s in specs_for(key)[:4])
        cards += (f"<div class='cls'><span class='ico'>"
                  f"{art.icon(key, P.acc, 24)}</span><b>{ui.esc(name)}</b>"
                  f"<span>{ui.esc(fields)}</span></div>")
    ui.render(f"<div class='classes'>{cards}</div>")

# ---------------------------------------------------------------- guide ---
with st.container(key="panel_guide"):
    ui.section("Using the app", "USE-05")
    ui.render(
        "<div class='steps'>"
        "<div class='step'><i>01</i><b>Scan</b><span>Open the Scan Lab, "
        "upload PDFs / photos or pick samples and press Initiate scan. A "
        "pop-up tells you if a scan takes longer than usual.</span></div>"
        "<div class='step'><i>02</i><b>Verify</b><span>Fields are coloured "
        "by status. Hover or tap a REVIEW chip to see exactly what to "
        "check, then fix it under Review &amp; correct.</span></div>"
        "<div class='step'><i>03</i><b>Use the data</b><span>Download "
        "JSON / CSV, browse and correct stored records in the Vault and "
        "follow accuracy and speed in Insights.</span></div></div>")

# ---------------------------------------------------------------- stack ---
left2, right2 = st.columns(2)
with left2, st.container(key="panel_stack"):
    ui.section("Technology stack", "TEC-06")
    ui.render("<div class='stack'>" + "".join(
        f"<span><b>{a}</b>{ui.esc(b)}</span>" for a, b in STACK) + "</div>")
with right2, st.container(key="panel_system"):
    ui.section("This system", "SYS-07")
    state = start_warm_up()
    engines = available_engines()
    ui.tiles([
        ("OCR engines", str(len(engines)), " · ".join(engines) or "none"),
        ("Models", "READY" if state["done"] else "LOADING",
         f"{sum(state['timings'].values()):.0f}s load" if state["done"]
         else "background warm-up"),
    ])
