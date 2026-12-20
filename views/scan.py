"""Scan Lab - upload, configure and process documents (cyan world)."""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from idp.config import settings
from idp.database import DocumentRepository
from idp.extraction.fields import DOC_TYPE_LABELS
from idp.ocr import available_engines
from idp.pipeline import PipelineOptions
from idp.preprocessing import PreprocessOptions
from ui import components as ui
from ui.core import (
    SAMPLES_DIR,
    STAGE_LABELS,
    clear_results,
    document_review_lines,
    field_labels,
    field_review_lines,
    format_value,
    process_files,
    start_warm_up,
)
from ui.theme import apply_theme

P = apply_theme("scan")
LANGUAGES = {"English": "en", "Hindi": "hi", "Tamil": "ta", "Telugu": "te",
             "Kannada": "kn", "Marathi": "mr", "Bengali": "bn",
             "French": "fr", "German": "de", "Spanish": "es"}

ui.navbar()
ui.page_header("SCAN-LAB · MOD-01", "Scan Lab",
               "Feed documents to the scanner. OCR, classification, entity "
               "extraction and validation run automatically.",
               "INPUT ▸ PROCESS ▸ VERIFY")


# ------------------------------------------------------------ telemetry ---
@st.fragment(run_every=3 if not start_warm_up()["done"] else None)
def telemetry() -> None:
    """Live status strip; refreshes itself while the models load."""
    state = start_warm_up()
    if state["done"]:
        models = "READY"
        hint = f"loaded in {sum(state['timings'].values()):.0f}s"
    else:
        models = "LOADING"
        hint = "warming up in background…"
    engines = available_engines()
    ui.tiles([
        ("Neural models", models, hint),
        ("OCR engines", str(len(engines)), " · ".join(engines) or "none"),
        ("Storage", settings.storage_backend.upper(), "original files"),
        ("Database", settings.database_url.split(":", 1)[0].upper(),
         "results & reviews"),
    ])


telemetry()


# --------------------------------------------------------- input panels ---
left, right = st.columns(2)
with left, st.container(key="panel_input"):
    ui.section("Document feed", "IN-01")
    uploads = st.file_uploader(
        "Upload documents (PDF, PNG, JPG)",
        type=["pdf", "png", "jpg", "jpeg"], accept_multiple_files=True,
        key=f"uploader_{st.session_state['uploader_key']}",
        help=f"Max {settings.max_file_mb:g} MB per file, "
             f"{settings.max_pages} pages per PDF.")
    samples = sorted(p.name for p in SAMPLES_DIR.glob("sample_*"))
    chosen_samples = st.multiselect(
        "…or load sample documents", samples,
        placeholder="Pick one or more samples") if samples else []
    b1, b2 = st.columns(2)
    run = b1.button("Initiate scan", type="primary", width="stretch",
                    icon=":material/radar:",
                    disabled=not uploads and not chosen_samples)
    b2.button("Purge results", on_click=clear_results, width="stretch",
              icon=":material/delete_sweep:")

with right, st.container(key="panel_config"):
    ui.section("Scanner parameters", "CFG-02")
    use_api = False
    if settings.api_url:
        use_api = st.toggle("Use FastAPI backend", value=True,
                            help=settings.api_url)
    c1, c2 = st.columns(2)
    engine = c1.selectbox(
        "OCR engine", ["auto"] + available_engines(),
        help="auto: PDF text layer if present; English → RapidOCR "
             "(fastest); other languages → Tesseract / EasyOCR")
    type_names = ["Auto-detect"] + [DOC_TYPE_LABELS[k] for k in
                                    DOC_TYPE_LABELS if k != "unknown"]
    chosen = c2.selectbox("Document type", type_names)
    doc_type = None if chosen == "Auto-detect" else next(
        k for k, v in DOC_TYPE_LABELS.items() if v == chosen)
    c3, c4 = st.columns(2)
    langs = c3.multiselect("Languages", list(LANGUAGES), default=["English"],
                           help="EasyOCR downloads extra language models "
                                "on first use.")
    threshold = c4.slider("Review threshold", 0.0, 1.0,
                          settings.review_threshold, 0.05,
                          help="Fields below this confidence are flagged "
                               "for manual review.")
    t1, t2, t3 = st.columns(3)
    second = t1.toggle("2nd opinion", value=True,
                       help="Re-read low-confidence lines with an enlarged "
                            "crop and a second engine; keep the agreed text.")
    use_cache = t2.toggle("Cache", value=True,
                          help="A re-uploaded identical file returns "
                               "instantly.")
    persist = t3.toggle("Save to DB", value=True,
                        help="Store results in the Vault.")
    with st.expander("Image preprocessing pipeline"):
        p1, p2 = st.columns(2)
        prep = PreprocessOptions(
            resize=p1.checkbox("Resize", True),
            grayscale=p2.checkbox("Grayscale", True),
            denoise=p1.checkbox("Denoise (only if noisy)", True),
            deskew=p2.checkbox("Deskew", True),
            threshold=p1.checkbox("Adaptive threshold", False))

options = PipelineOptions(
    ocr_engine=engine, languages=[LANGUAGES[x] for x in langs] or ["en"],
    preprocess=prep, doc_type=doc_type, review_threshold=threshold,
    second_opinion=second, use_cache=use_cache)

if run:
    files = [(f.name, f.getvalue()) for f in uploads or []]
    files += [(name, (SAMPLES_DIR / name).read_bytes())
              for name in chosen_samples]
    st.session_state["results"] = []
    st.session_state["errors"] = []
    process_files(files, options, persist, use_api)


# -------------------------------------------------------------- results ---
def batch_report(results: list[dict]) -> None:
    """Summary tiles, per-document table and combined downloads."""
    n = len(results)
    n_review = sum(r["data"]["needs_review"] for r in results)
    seconds = sum(r["data"]["processing_ms"] for r in results) / 1000
    conf = sum(r["data"]["mean_ocr_confidence"] for r in results) / n
    ui.section("Extraction report", "OUT-03")
    ui.tiles([("Documents", str(n), "processed this run"),
              ("Need review", str(n_review), "tap a status to see why"),
              ("Avg. time", f"{seconds / n:.1f}<small>s</small>",
               "per document"),
              ("Avg. OCR conf.", f"{conf:.0%}", "all pages")])
    rows, field_rows = [], []
    for item in results:
        data = item["data"]
        found = sum(f["value"] not in (None, "", []) for f in data["fields"])
        reasons = document_review_lines(data)
        status = (ui.tip_chip("review", "What needs review", reasons)
                  if data["needs_review"] else ui.chip("ok", "clear"))
        rows.append({
            "file": f'<span class="strong">{ui.esc(data["filename"])}</span>',
            "type": ui.esc(DOC_TYPE_LABELS.get(data["doc_type"],
                                               data["doc_type"])),
            "conf": ui.bar(data["doc_type_confidence"]),
            "fields": f"{found}/{len(data['fields'])}",
            "status": status,
            "time": f"{data['processing_ms'] / 1000:.1f}s"
                    + (" ⚡" if data.get("cache_hit") else ""),
        })
        for f in data["fields"]:
            field_rows.append({"file": data["filename"],
                               "doc_type": data["doc_type"],
                               "field": f["name"],
                               "value": format_value(f["value"]),
                               "confidence": f["confidence"],
                               "status": f["status"],
                               "note": f.get("message", "")})
    ui.holo_table([("file", "File"), ("type", "Type"),
                   ("conf", "Type confidence"), ("fields", "Fields"),
                   ("status", "Status"), ("time", "Time")], rows,
                  hint="Hover or tap a REVIEW status to see what to check."
                  if n_review else None)
    export = [{k: v for k, v in r["data"].items()
               if k not in {"pages", "cache_hit"}} for r in results]
    d1, d2 = st.columns(2)
    d1.download_button("All results · JSON",
                       json.dumps(export, indent=2, default=str),
                       "intellidoc_results.json", "application/json",
                       width="stretch", key="all_json",
                       icon=":material/data_object:")
    d2.download_button("All fields · CSV",
                       pd.DataFrame(field_rows).to_csv(index=False),
                       "intellidoc_fields.csv", "text/csv",
                       width="stretch", key="all_csv",
                       icon=":material/table:")


def fields_table(data: dict, threshold: float) -> list[dict]:
    """Extracted fields with explanatory status chips; returns raw rows."""
    labels = field_labels(data["doc_type"])
    rows, raw = [], []
    for f in data["fields"]:
        label = labels.get(f["name"], f["name"])
        title, lines = field_review_lines(f, label, threshold)
        status = (ui.tip_chip(f["status"], title, lines)
                  if f["status"] != "ok" else ui.chip("ok"))
        rows.append({"field": f'<span class="strong">{ui.esc(label)}</span>',
                     "value": ui.esc(format_value(f["value"])) or
                     '<span class="dim">—</span>',
                     "conf": ui.bar(f["confidence"]),
                     "method": f'<span class="dim nw">'
                               f'{ui.esc(f["method"])}</span>',
                     "status": status})
        raw.append({"Field": label, "key": f["name"],
                    "Value": format_value(f["value"]),
                    "Status": f["status"]})
    ui.holo_table([("field", "Field"), ("value", "Value"),
                   ("conf", "Confidence"), ("method", "Method"),
                   ("status", "Status")], rows,
                  hint="Hover or tap a status chip marked ? for details.")
    return raw


def review_editor(data: dict, raw: list[dict], index: int) -> None:
    """Popover to correct flagged fields; saved as verified."""
    frame = pd.DataFrame(raw)
    editable = frame[frame["Status"].isin(["review", "missing", "invalid"])
                     & ~frame["key"].isin(["line_items"])]
    if editable.empty:
        return
    with st.popover("Review & correct fields", icon=":material/edit_note:",
                    width="stretch"):
        edited = st.data_editor(
            editable[["Field", "key", "Value"]], hide_index=True,
            disabled=["Field", "key"], key=f"editor_{index}",
            column_config={"key": None}, width="stretch")
        if st.button("Save corrections", key=f"save_{index}",
                     type="primary", width="stretch"):
            changed = edited[edited["Value"] != editable["Value"]]
            for _, row in changed.iterrows():
                DocumentRepository().update_field(
                    data["document_id"], row["key"], row["Value"])
            st.toast(f"Saved {len(changed)} correction(s) – fields marked "
                     "verified.")


def timing_chart(data: dict) -> None:
    """Seconds per pipeline stage."""
    timings = data.get("timings_ms") or {}
    if not timings:
        st.caption("No timing information.")
        return
    frame = pd.DataFrame({"stage": [STAGE_LABELS.get(k, k) for k in timings],
                          "seconds": [v / 1000 for v in timings.values()]})
    chart = alt.Chart(frame).mark_bar(
        cornerRadiusEnd=2, color=alt.Gradient(
            gradient="linear", x1=0, x2=1, y1=0, y2=0,
            stops=[alt.GradientStop(color=P.acc2, offset=0),
                   alt.GradientStop(color=P.acc, offset=1)])).encode(
        x=alt.X("seconds:Q", title="SECONDS"),
        y=alt.Y("stage:N", sort=None, title=None),
        tooltip=["stage", alt.Tooltip("seconds:Q", format=".2f")])
    ui.show_chart(chart, P, height=max(160, 34 * len(frame)))


def show_document(item: dict) -> None:
    """Annotated page image(s), or the original upload in API mode."""
    images = item["images"]
    if images:
        pages = sorted(images)
        page = pages[0] if len(pages) == 1 else st.select_slider(
            "Page", pages, key=f"page_{item['filename']}")
        st.image(images[page], caption="OCR boxes · cyan ≥ 80 % · amber "
                 "≥ 50 % · red < 50 % confidence", width="stretch")
        steps = item["steps"].get(page) or {}
        if steps:
            info = next((p for p in item["data"].get("pages", [])
                         if p["page_number"] == page), None)
            angle = f" · deskew {info['skew_angle']}°" if info else ""
            with st.expander(f"Preprocessing stages{angle}"):
                cols = st.columns(2)
                for i, (name, img) in enumerate(steps.items()):
                    cols[i % 2].image(img, caption=name, width="stretch")
    elif item.get("original") and not item["filename"].lower().endswith(
            ".pdf"):
        st.image(item["original"], width="stretch")
    else:
        st.caption("Preview not available for this file.")


def show_result(item: dict, index: int) -> None:
    """One processed document."""
    data = item["data"]
    review = data["needs_review"]
    label = DOC_TYPE_LABELS.get(data["doc_type"], data["doc_type"])
    title = f"{'REVIEW' if review else 'CLEAR'} · {data['filename']} · " \
            f"{label}"
    with st.expander(title, expanded=index == 0,
                     icon=":material/warning:" if review
                     else ":material/verified:"):
        ui.tiles([
            ("Type conf.", f"{data['doc_type_confidence']:.0%}", label),
            ("OCR engine", ui.esc(data["ocr_engine"]), "router choice"),
            ("OCR conf.", f"{data['mean_ocr_confidence']:.0%}", "mean"),
            ("Pages", str(data["page_count"]), "scanned"),
            ("Re-read", str(data.get("ocr_rereads", 0)), "2nd-opinion lines"),
            ("Time", f"{data['processing_ms'] / 1000:.1f}<small>s</small>",
             "cache hit ⚡" if data.get("cache_hit") else "end-to-end"),
        ])
        issues = [(i["severity"], i["field"], i["message"])
                  for i in data["issues"]]
        if not issues and not review:
            issues = [("ok", "Validation", "All fields passed validation.")]
        ui.signals(issues)

        left_col, right_col = st.columns(2)
        with left_col:
            ui.section("Visual · OCR overlay", "VIS")
            show_document(item)
        with right_col:
            ui.section("Extracted fields", "DAT")
            raw = fields_table(data, item.get("threshold",
                                              settings.review_threshold))
            items = next((f["value"] for f in data["fields"]
                          if f["name"] == "line_items" and f["value"]), None)
            if items:
                ui.section("Line items", "TBL")
                cols = list(items[0])
                ui.holo_table([(c, c.replace("_", " ")) for c in cols],
                              [{c: ui.esc(format_value(r.get(c)))
                                for c in cols} for r in items])
            if data.get("document_id"):
                review_editor(data, raw, index)

        tabs = st.tabs(["Cleaned text", "Raw OCR", "Entities", "Timing",
                        "JSON"])
        tabs[0].text_area("Cleaned text", data["cleaned_text"], height=240,
                          key=f"clean_{index}", label_visibility="collapsed")
        tabs[1].text_area("Raw OCR text", data["raw_text"], height=240,
                          key=f"raw_{index}", label_visibility="collapsed")
        with tabs[2]:
            if data["entities"]:
                ents = data["entities"][:60]
                ui.holo_table(
                    [("text", "Text"), ("label", "Entity"),
                     ("source", "Model")],
                    [{"text": ui.esc(e.get("text", "")),
                      "label": ui.chip("verified", e.get("label", "")),
                      "source": ui.esc(e.get("source", ""))} for e in ents])
            else:
                st.caption("No entities (NER models unavailable).")
        with tabs[3]:
            timing_chart(data)
        export = {k: v for k, v in data.items()
                  if k not in {"pages", "cache_hit"}}
        tabs[4].json(export, expanded=False)

        stem = Path(data["filename"]).stem
        d1, d2 = st.columns(2)
        d1.download_button("Download JSON",
                           json.dumps(export, indent=2, default=str),
                           f"{stem}_extracted.json", "application/json",
                           key=f"json_{index}", width="stretch",
                           icon=":material/download:")
        d2.download_button("Download CSV",
                           pd.DataFrame(raw).drop(columns=["key"])
                           .to_csv(index=False),
                           f"{stem}_fields.csv", "text/csv",
                           key=f"csv_{index}", width="stretch",
                           icon=":material/download:")


if st.session_state["errors"]:
    ui.signals([("error", "Scan failed", e)
                for e in st.session_state["errors"]])

results = st.session_state["results"]
if results:
    batch_report(results)
    for i, result in enumerate(results):
        show_result(result, i)
else:
    ui.empty_state("scan", "Scanner idle",
                   "Upload documents or pick samples, then Initiate scan.",
                   P.acc)
