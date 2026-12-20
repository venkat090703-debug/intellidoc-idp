"""IntelliDoc IDP - Streamlit user interface.

Run::

    streamlit run app.py

By default the UI calls the pipeline in-process (one service, ideal for
Streamlit Community Cloud / Hugging Face Spaces). Set ``IDP_API_URL``
(e.g. ``http://localhost:8000``) to make it talk to the FastAPI backend
instead - the deployment used on AWS with docker-compose.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import requests
import streamlit as st

from idp.config import PROJECT_ROOT, settings
from idp.database import DocumentRepository
from idp.extraction.fields import DOC_TYPE_LABELS, specs_for
from idp.ingestion import IngestionError
from idp.ocr import OCRError, available_engines
from idp.pipeline import PipelineOptions, warm_up
from idp.preprocessing import PreprocessOptions
from idp.service import process_and_store

st.set_page_config(page_title="IntelliDoc IDP", page_icon="📄",
                   layout="wide")

SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
LANGUAGES = {"English": "en", "Hindi": "hi", "Tamil": "ta", "Telugu": "te",
             "Kannada": "kn", "Marathi": "mr", "Bengali": "bn",
             "French": "fr", "German": "de", "Spanish": "es"}
STATUS_STYLE = {"ok": "#d1f2d9", "verified": "#cfe3ff", "review": "#fff1c2",
                "missing": "#f1f1f1", "invalid": "#ffd6d6"}
PREVIEW_WIDTH = 1000  # px; larger page images are shrunk before display
STAGE_LABELS = {"ingestion": "Ingestion", "preprocess_ocr": "Preprocess + OCR",
                "cleaning": "Cleaning", "classification": "Classification",
                "ner": "NER", "extraction": "Extraction",
                "validation": "Validation", "cache": "Cache lookup"}


# ------------------------------------------------------------ warm-up ---
@st.cache_resource(show_spinner=False)
def start_warm_up() -> dict:
    """Load all models once per server in a background thread.

    The first visitor no longer waits ~30-60 s on their first document:
    models load while they choose files. Processing simply waits on the
    model locks if it starts before loading has finished.
    """
    state: dict = {"done": False, "timings": {}, "started": time.time()}

    def run() -> None:
        state["timings"] = warm_up()
        state["done"] = True

    threading.Thread(target=run, name="idp-warm-up", daemon=True).start()
    return state


# ------------------------------------------------------------ helpers ---
def init_state() -> None:
    """Create the session keys the app relies on."""
    st.session_state.setdefault("results", [])
    st.session_state.setdefault("errors", [])
    st.session_state.setdefault("uploader_key", 0)


def clear_results() -> None:
    """Clear button: forget results and reset the file uploader."""
    st.session_state["results"] = []
    st.session_state["errors"] = []
    st.session_state["uploader_key"] += 1


def shrink(image: np.ndarray) -> np.ndarray:
    """Downscale wide images for display (less data sent to the browser)."""
    width = image.shape[1]
    if width <= PREVIEW_WIDTH:
        return image
    scale = PREVIEW_WIDTH / width
    return cv2.resize(image, None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_AREA)


def draw_boxes(image: np.ndarray, page: dict) -> np.ndarray:
    """Draw OCR line boxes coloured by confidence (green/orange/red)."""
    canvas = image.copy()
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    for line in page["lines"]:
        conf = line["confidence"]
        color = (40, 170, 60) if conf >= 0.8 else (
            (0, 150, 255) if conf >= 0.5 else (40, 40, 220))
        x0, y0, x1, y1 = line["bbox"]
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2)
    return shrink(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))


def to_rgb(image: np.ndarray) -> np.ndarray:
    """OpenCV BGR / gray image -> RGB for st.image."""
    if image.ndim == 2:
        return shrink(image)
    return shrink(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def format_value(value) -> str:
    """Readable cell text for any field value."""
    if value is None:
        return ""
    if isinstance(value, list):
        if value and isinstance(value[0], dict):
            return f"{len(value)} line items (see table)"
        return "; ".join(str(v) for v in value)
    if isinstance(value, float):
        return f"{value:,.2f}" if not value.is_integer() else f"{value:,.0f}"
    return str(value)


def fields_frame(data: dict) -> pd.DataFrame:
    """Turn a result's fields into a display table."""
    labels = {s.name: s.label for s in specs_for(data["doc_type"])}
    return pd.DataFrame([{
        "Field": labels.get(f["name"], f["name"]),
        "key": f["name"],
        "Value": format_value(f["value"]),
        "Confidence": float(f["confidence"]),
        "Method": f["method"],
        "Status": f["status"],
        "Note": f.get("message", ""),
    } for f in data["fields"]])


def style_status(frame: pd.DataFrame):
    """Highlight rows that need attention."""
    def row_style(row):
        color = STATUS_STYLE.get(row["Status"], "white")
        return [f"background-color: {color}"] * len(row)
    return frame.style.apply(row_style, axis=1)


# --------------------------------------------------- processing modes ---
def process_local(files, options: PipelineOptions, persist: bool) -> None:
    """Run the pipeline in this process (default mode)."""
    progress = st.progress(0.0, text="Starting...")
    started = time.perf_counter()
    for index, (name, data) in enumerate(files, 1):
        done = index - 1
        eta = ""
        if done:
            per_doc = (time.perf_counter() - started) / done
            eta = f" · about {per_doc * (len(files) - done):.0f}s left"
        progress.progress(done / len(files),
                          text=f"Processing {name} ({index}/{len(files)})"
                               f"{eta}")
        try:
            result = process_and_store(name, data, options, persist)
        except (IngestionError, OCRError) as exc:
            st.session_state["errors"].append(f"{name}: {exc}")
            continue
        except Exception as exc:  # keep the app alive for other files
            st.session_state["errors"].append(
                f"{name}: unexpected error - {exc}")
            continue
        payload = result.to_dict(include_boxes=True)
        payload["cache_hit"] = bool(result.debug.get("cache_hit"))
        images = {}
        for page in payload["pages"]:
            img = result.debug["images"].get(page["page_number"])
            if img is not None:
                images[page["page_number"]] = draw_boxes(img, page)
        steps = {num: {name: to_rgb(img) for name, img in step.items()}
                 for num, step in result.debug["steps"].items()}
        st.session_state["results"].append(
            {"data": payload, "images": images, "steps": steps,
             "original": data, "filename": name})
    progress.progress(1.0, text="Done")


def process_remote(files, options: PipelineOptions) -> None:
    """Send the files to the FastAPI backend."""
    upload = [("files", (name, data)) for name, data in files]
    form = {"ocr_engine": options.ocr_engine,
            "languages": ",".join(options.languages),
            "doc_type": options.doc_type or "",
            "second_opinion": str(options.second_opinion).lower()}
    try:
        with st.spinner("Waiting for the API..."):
            response = requests.post(
                f"{settings.api_url.rstrip('/')}/api/v1/documents",
                files=upload, data=form, timeout=600)
    except requests.RequestException as exc:
        st.session_state["errors"].append(f"API not reachable: {exc}")
        return
    body = response.json() if response.headers.get(
        "content-type", "").startswith("application/json") else {}
    if response.status_code != 200:
        detail = body.get("detail", response.text)
        st.session_state["errors"].append(f"API error: {detail}")
        return
    originals = dict(files)
    for item in body.get("results", []):
        st.session_state["results"].append(
            {"data": item, "images": {}, "steps": {},
             "original": originals.get(item["filename"]),
             "filename": item["filename"]})
    for err in body.get("errors", []):
        st.session_state["errors"].append(
            f"{err['filename']}: {err['error']}")


# ------------------------------------------------------------- views ----
def sidebar() -> tuple[PipelineOptions, bool, bool]:
    """Sidebar controls; returns options, persist flag and API mode."""
    st.sidebar.header("Settings")
    use_api = False
    if settings.api_url:
        use_api = st.sidebar.toggle("Use FastAPI backend", value=True,
                                    help=settings.api_url)
    engines = available_engines()
    engine = st.sidebar.selectbox(
        "OCR engine", ["auto"] + engines,
        help="auto: PDF text layer if present; English -> RapidOCR "
             "(fastest); other languages -> Tesseract / EasyOCR")
    if not engines and not use_api:
        st.sidebar.error("No OCR engine installed - only digital PDFs "
                         "can be read.")
    langs = st.sidebar.multiselect(
        "Document languages", list(LANGUAGES), default=["English"],
        help="EasyOCR downloads extra language models on first use.")
    type_names = ["Auto-detect"] + [DOC_TYPE_LABELS[k] for k in
                                    DOC_TYPE_LABELS if k != "unknown"]
    chosen = st.sidebar.selectbox("Document type", type_names)
    doc_type = None if chosen == "Auto-detect" else next(
        k for k, v in DOC_TYPE_LABELS.items() if v == chosen)
    with st.sidebar.expander("Image preprocessing"):
        prep = PreprocessOptions(
            resize=st.checkbox("Resize", True),
            grayscale=st.checkbox("Grayscale", True),
            denoise=st.checkbox("Denoise", True),
            deskew=st.checkbox("Deskew", True),
            threshold=st.checkbox("Adaptive threshold", False))
    threshold = st.sidebar.slider("Review threshold", 0.0, 1.0,
                                  settings.review_threshold, 0.05,
                                  help="Fields below this confidence are "
                                       "highlighted for manual review.")
    second = st.sidebar.toggle(
        "Second opinion on weak lines", value=True,
        help="Re-read low-confidence lines (enlarged crop, second engine) "
             "and keep the reading the engines agree on.")
    use_cache = st.sidebar.toggle(
        "Reuse results of identical files", value=True,
        help="A re-uploaded file with the same settings returns instantly.")
    persist = st.sidebar.toggle("Save to database", value=True)
    st.sidebar.caption(f"Storage: `{settings.storage_backend}` · DB: "
                       f"`{settings.database_url.split(':', 1)[0]}`")
    options = PipelineOptions(
        ocr_engine=engine, languages=[LANGUAGES[x] for x in langs] or ["en"],
        preprocess=prep, doc_type=doc_type, review_threshold=threshold,
        second_opinion=second, use_cache=use_cache)
    show_model_status()
    return options, persist, use_api


def show_model_status() -> None:
    """Sidebar badge: are the models loaded yet?"""
    state = start_warm_up()
    if state["done"]:
        total = sum(state["timings"].values())
        st.sidebar.success(f"Models ready (loaded in {total:.0f}s)")
    else:
        waited = time.time() - state["started"]
        st.sidebar.info(f"Loading models in the background... "
                        f"({waited:.0f}s). You can upload meanwhile.")


def show_result(item: dict, index: int) -> None:
    """Render one processed document."""
    data = item["data"]
    review = data["needs_review"]
    title = (f"{'⚠️' if review else '✅'} {data['filename']} — "
             f"{DOC_TYPE_LABELS.get(data['doc_type'], data['doc_type'])}")
    with st.expander(title, expanded=index == 0):
        cols = st.columns(6)
        cols[0].metric("Type confidence",
                       f"{data['doc_type_confidence']:.0%}")
        cols[1].metric("OCR engine", data["ocr_engine"])
        cols[2].metric("OCR confidence",
                       f"{data['mean_ocr_confidence']:.0%}")
        cols[3].metric("Pages", data["page_count"])
        cols[4].metric("Re-read lines", data.get("ocr_rereads", 0),
                       help="Low-confidence lines checked by a second "
                            "opinion")
        cols[5].metric("Time", f"{data['processing_ms'] / 1000:.1f}s")
        if data.get("cache_hit"):
            st.caption("⚡ Identical file processed earlier - result reused "
                       "from cache.")

        for issue in data["issues"]:
            show = {"error": st.error, "warning": st.warning}.get(
                issue["severity"], st.info)
            show(f"**{issue['field']}** — {issue['message']}")
        if not data["issues"] and not review:
            st.success("All fields passed validation.")

        left, right = st.columns([1, 1.25])
        with left:
            show_document(item)
        with right:
            st.markdown("##### Extracted fields")
            frame = fields_frame(data)
            st.dataframe(
                style_status(frame.drop(columns=["key"])),
                hide_index=True, width="stretch",
                column_config={"Confidence": st.column_config.ProgressColumn(
                    "Confidence", min_value=0.0, max_value=1.0,
                    format="%.2f")})
            st.caption("🟩 ok  🟨 review (low confidence)  🟥 invalid  "
                       "⬜ missing  🟦 verified")
            items = next((f["value"] for f in data["fields"]
                          if f["name"] == "line_items" and f["value"]), None)
            if items:
                st.markdown("##### Line items")
                st.dataframe(pd.DataFrame(items), hide_index=True,
                             width="stretch")
            if data.get("document_id"):
                review_editor(data, frame, index)

        text_tabs = st.tabs(["Cleaned text", "Raw OCR text", "Entities",
                             "Timing", "JSON"])
        text_tabs[0].text_area("Cleaned text", data["cleaned_text"],
                               height=260, key=f"clean_{index}",
                               label_visibility="collapsed")
        text_tabs[1].text_area("Raw OCR text", data["raw_text"], height=260,
                               key=f"raw_{index}",
                               label_visibility="collapsed")
        if data["entities"]:
            text_tabs[2].dataframe(pd.DataFrame(data["entities"]),
                                   hide_index=True, width="stretch")
        else:
            text_tabs[2].info("No entities (NER models unavailable).")
        timings = data.get("timings_ms") or {}
        if timings:
            series = pd.Series({STAGE_LABELS.get(k, k): v / 1000
                                for k, v in timings.items()},
                               name="seconds")
            text_tabs[3].bar_chart(series, horizontal=True)
        else:
            text_tabs[3].info("No timing information.")
        export = {k: v for k, v in data.items()
                  if k not in {"pages", "cache_hit"}}
        text_tabs[4].json(export, expanded=False)

        stem = Path(data["filename"]).stem
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Download JSON",
                           json.dumps(export, indent=2, default=str),
                           f"{stem}_extracted.json", "application/json",
                           key=f"json_{index}", width="stretch")
        d2.download_button("⬇️ Download CSV",
                           frame.drop(columns=["key"]).to_csv(index=False),
                           f"{stem}_fields.csv", "text/csv",
                           key=f"csv_{index}", width="stretch")


def batch_summary(results: list[dict]) -> None:
    """One row per document plus combined downloads for the batch."""
    rows, field_rows = [], []
    for item in results:
        data = item["data"]
        found = sum(f["value"] not in (None, "", []) for f in data["fields"])
        flagged = sum(f["status"] in {"review", "invalid"}
                      for f in data["fields"])
        rows.append({
            "File": data["filename"],
            "Type": DOC_TYPE_LABELS.get(data["doc_type"], data["doc_type"]),
            "Type conf.": data["doc_type_confidence"],
            "Fields found": f"{found}/{len(data['fields'])}",
            "Flagged": flagged,
            "Status": "⚠️ review" if data["needs_review"] else "✅ ok",
            "Seconds": round(data["processing_ms"] / 1000, 2),
        })
        for f in data["fields"]:
            field_rows.append({"file": data["filename"],
                               "doc_type": data["doc_type"],
                               "field": f["name"],
                               "value": format_value(f["value"]),
                               "confidence": f["confidence"],
                               "status": f["status"]})
    if len(results) > 1:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={"Type conf.":
                                    st.column_config.ProgressColumn(
                                        min_value=0.0, max_value=1.0,
                                        format="%.2f")})
    export = [{k: v for k, v in r["data"].items()
               if k not in {"pages", "cache_hit"}} for r in results]
    c1, c2, _ = st.columns([1, 1, 2])
    c1.download_button("⬇️ All results (JSON)",
                       json.dumps(export, indent=2, default=str),
                       "intellidoc_results.json", "application/json",
                       width="stretch", key="all_json")
    c2.download_button("⬇️ All fields (CSV)",
                       pd.DataFrame(field_rows).to_csv(index=False),
                       "intellidoc_fields.csv", "text/csv",
                       width="stretch", key="all_csv")


def show_document(item: dict) -> None:
    """Annotated page image(s), or the original upload in API mode."""
    images = item["images"]
    if images:
        pages = sorted(images)
        page = pages[0] if len(pages) == 1 else st.select_slider(
            "Page", pages, key=f"page_{item['filename']}")
        st.image(images[page], caption="OCR boxes: green ≥ 80%, orange "
                 "≥ 50%, red < 50% confidence", width="stretch")
        steps = item["steps"].get(page) or {}
        if steps:
            with st.expander("Preprocessing steps"):
                cols = st.columns(min(3, len(steps)))
                for i, (name, img) in enumerate(steps.items()):
                    cols[i % len(cols)].image(img, caption=name,
                                              width="stretch")
            item_data = item.get("data", {})
            page_info = next((p for p in item_data.get("pages", [])
                              if p["page_number"] == page), None)
            if page_info is not None:
                st.caption(f"Deskew angle: {page_info['skew_angle']}°")
    elif item.get("original") and not item["filename"].lower().endswith(
            ".pdf"):
        st.image(item["original"], width="stretch")
    else:
        st.info("Preview not available for this file.")


def review_editor(data: dict, frame: pd.DataFrame, index: int) -> None:
    """Let a reviewer correct simple fields and save them."""
    editable = frame[frame["Status"].isin(["review", "missing", "invalid"])
                     & ~frame["key"].isin(["line_items"])]
    if editable.empty:
        return
    with st.popover("✏️ Review & correct fields"):
        edited = st.data_editor(
            editable[["Field", "key", "Value"]], hide_index=True,
            disabled=["Field", "key"], key=f"editor_{index}",
            column_config={"key": None})
        if st.button("Save corrections", key=f"save_{index}"):
            changed = edited[edited["Value"] != editable["Value"]]
            for _, row in changed.iterrows():
                DocumentRepository().update_field(
                    data["document_id"], row["key"], row["Value"])
            st.success(f"Saved {len(changed)} correction(s) - fields "
                       "marked as verified.")


def history_tab() -> None:
    """Browse documents stored in the database."""
    repo = DocumentRepository()
    try:
        stats = repo.stats()
    except Exception as exc:
        st.error(f"Database not reachable: {exc}")
        return
    cols = st.columns(3)
    cols[0].metric("Documents processed", stats["total"])
    cols[1].metric("Need review", stats["needs_review"])
    cols[2].metric("Document types", len(stats["by_type"]))
    if not stats["total"]:
        st.info("No documents stored yet - process some on the first tab.")
        return
    st.bar_chart(pd.Series(stats["by_type"], name="documents"))
    f1, f2 = st.columns(2)
    type_filter = f1.selectbox("Filter by type",
                               ["All"] + sorted(stats["by_type"]))
    review_only = f2.toggle("Only documents needing review")
    rows = repo.list(None if type_filter == "All" else type_filter,
                     True if review_only else None, limit=200)
    table = pd.DataFrame(rows)
    st.dataframe(table[["created_at", "filename", "doc_type", "status",
                        "mean_ocr_confidence", "ocr_engine",
                        "processing_ms", "document_id"]],
                 hide_index=True, width="stretch")
    chosen = st.selectbox("Open document", table["document_id"],
                          format_func=lambda i: table.set_index(
                              "document_id").loc[i, "filename"])
    if chosen:
        record = repo.get(chosen)
        st.dataframe(pd.DataFrame(record["fields"])[
            ["name", "value", "confidence", "method", "status",
             "reviewed_at"]].astype({"value": str}), hide_index=True,
            width="stretch")


def about_tab() -> None:
    """Short explanation of the pipeline for evaluators."""
    st.markdown("""
### How it works
```
Upload (PDF / JPG / PNG)
 1 Ingestion     type, size, signature, page checks
 2 Preprocessing resize, grayscale, denoise, deskew, threshold
 3 OCR router    PDF text layer | RapidOCR | Tesseract | EasyOCR
                 + second opinion on low-confidence lines
 4 Cleaning      unicode, noise, digit look-alikes, spacing
 5 Classifier    TF-IDF + Logistic Regression
 6 Extraction    regex rules + fine-tuned MiniLM NER + spaCy NER
 7 Validation    formats, checksums, totals (with reconciliation), dates
 8 Persistence   local / S3 files + SQLite / PostgreSQL
```
**Document types:** invoices, KYC ID cards (PAN / Aadhaar / passport),
resumes, insurance claims, medical records, shipping documents,
government application forms and business reports.
""")
    st.write("OCR engines available here:", available_engines() or "none")
    state = start_warm_up()
    if state["done"]:
        st.write("Model load times (s):", state["timings"])


def main() -> None:
    init_state()
    options, persist, use_api = sidebar()
    st.title("📄 IntelliDoc — Intelligent Document Processing")
    st.caption("OCR + NLP + Deep Learning: turn invoices, IDs, resumes, "
               "claims and more into validated structured data.")
    tab_process, tab_history, tab_about = st.tabs(
        ["Process documents", "History", "About"])

    with tab_process:
        uploads = st.file_uploader(
            "Upload documents (PDF, PNG, JPG)", type=["pdf", "png", "jpg",
                                                     "jpeg"],
            accept_multiple_files=True,
            key=f"uploader_{st.session_state['uploader_key']}",
            help=f"Max {settings.max_file_mb:g} MB per file, "
                 f"{settings.max_pages} pages per PDF.")
        samples = sorted(p.name for p in SAMPLES_DIR.glob("sample_*"))
        chosen_samples = st.multiselect("...or try sample documents",
                                        samples) if samples else []
        c1, c2, _ = st.columns([1, 1, 3])
        run = c1.button("🚀 Process", type="primary",
                        width="stretch",
                        disabled=not uploads and not chosen_samples)
        c2.button("🧹 Clear", on_click=clear_results,
                  width="stretch")
        if run:
            files = [(f.name, f.getvalue()) for f in uploads or []]
            files += [(name, (SAMPLES_DIR / name).read_bytes())
                      for name in chosen_samples]
            st.session_state["results"] = []
            st.session_state["errors"] = []
            if use_api:
                process_remote(files, options)
            else:
                process_local(files, options, persist)

        for error in st.session_state["errors"]:
            st.error(error)
        results = st.session_state["results"]
        if results:
            n_review = sum(r["data"]["needs_review"] for r in results)
            st.subheader(f"Results: {len(results)} document(s), "
                         f"{n_review} need review")
            batch_summary(results)
            for index, item in enumerate(results):
                show_result(item, index)

    with tab_history:
        history_tab()
    with tab_about:
        about_tab()


if __name__ == "__main__":
    main()
