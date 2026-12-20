"""Non-visual logic shared by the pages: warm-up, processing, helpers.

Processing runs each document in a worker thread while the page thread
watches the clock. When a document takes clearly longer than the ones
before it (or than a sensible default), a pop-up toast plus an inline
banner tell the user why and that the scan is still running.
"""

from __future__ import annotations

import concurrent.futures as cf
import threading
import time
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np
import requests
import streamlit as st

from idp.config import PROJECT_ROOT, settings
from idp.extraction.fields import specs_for
from idp.ingestion import IngestionError
from idp.ocr import OCRError
from idp.pipeline import PipelineOptions, warm_up
from idp.service import process_and_store
from ui.components import delay_banner

SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
PREVIEW_WIDTH = 1000          # px; larger page images are shrunk
DEFAULT_SECONDS = 8.0         # expected time of a first scan (warm models)
MIN_DELAY_SECONDS = 12.0      # never warn before this
STAGE_LABELS = {"ingestion": "Ingestion", "preprocess_ocr": "Preprocess + OCR",
                "cleaning": "Cleaning", "classification": "Classification",
                "ner": "NER", "extraction": "Extraction",
                "validation": "Validation", "cache": "Cache lookup"}


# ------------------------------------------------------------- warm-up ---
@st.cache_resource(show_spinner=False)
def start_warm_up() -> dict:
    """Load all models once per server, in a background thread."""
    state: dict = {"done": False, "timings": {}, "started": time.time()}

    def run() -> None:
        state["timings"] = warm_up()
        state["done"] = True

    threading.Thread(target=run, name="idp-warm-up", daemon=True).start()
    return state


def init_state() -> None:
    """Session keys used across pages."""
    st.session_state.setdefault("results", [])
    st.session_state.setdefault("errors", [])
    st.session_state.setdefault("uploader_key", 0)
    st.session_state.setdefault("avg_seconds", DEFAULT_SECONDS)


def clear_results() -> None:
    """Forget results and reset the uploader."""
    st.session_state["results"] = []
    st.session_state["errors"] = []
    st.session_state["uploader_key"] += 1


# -------------------------------------------------------------- images ---
def shrink(image: np.ndarray) -> np.ndarray:
    """Downscale wide images for display."""
    width = image.shape[1]
    if width <= PREVIEW_WIDTH:
        return image
    scale = PREVIEW_WIDTH / width
    return cv2.resize(image, None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_AREA)


def draw_boxes(image: np.ndarray, page: dict) -> np.ndarray:
    """OCR line boxes: cyan >= 80 %, amber >= 50 %, red below."""
    canvas = image.copy()
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    for line in page["lines"]:
        conf = line["confidence"]
        color = (255, 229, 0) if conf >= 0.8 else (
            (32, 176, 255) if conf >= 0.5 else (112, 84, 255))
        x0, y0, x1, y1 = line["bbox"]
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2)
    return shrink(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))


def to_rgb(image: np.ndarray) -> np.ndarray:
    """OpenCV BGR / gray -> RGB for st.image."""
    if image.ndim == 2:
        return shrink(image)
    return shrink(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


# -------------------------------------------------------------- values ---
def format_value(value: Any) -> str:
    """Readable text for any field value."""
    if value is None:
        return ""
    if isinstance(value, list):
        if value and isinstance(value[0], dict):
            return f"{len(value)} line items"
        return "; ".join(str(v) for v in value)
    if isinstance(value, float):
        return f"{value:,.2f}" if not value.is_integer() else f"{value:,.0f}"
    return str(value)


def field_labels(doc_type: str) -> dict[str, str]:
    """Field name -> human label for a document type."""
    return {s.name: s.label for s in specs_for(doc_type)}


def field_review_lines(field: dict, label: str,
                       threshold: float) -> tuple[str, list[str]]:
    """Tooltip title and lines explaining what to check for a field."""
    status, message = field["status"], field.get("message") or ""
    conf = float(field.get("confidence") or 0)
    if status == "review":
        why = message or (f"OCR/extraction confidence {conf:.0%} is below "
                          f"the {threshold:.0%} review threshold.")
        return "Needs review", [
            why, f"Compare “{label}” with the document image.",
            "Fix it under Review & correct if it is wrong."]
    if status == "invalid":
        return "Invalid value", [
            message or "The value breaks a format or business rule.",
            f"Check the characters of “{label}” (O/0, I/1, B/8 …).",
            "Correct it under Review & correct."]
    if status == "missing":
        return "Not found", [
            message or f"“{label}” was not found in the document.",
            "Add it manually if the document contains it."]
    if status == "verified":
        return "Verified", ["Corrected or confirmed by a reviewer."]
    return "", []


def document_review_lines(data: dict) -> list[str]:
    """Why a processed document needs review (batch table tooltip)."""
    labels = field_labels(data["doc_type"])
    lines = []
    for f in data["fields"]:
        if f["status"] in {"review", "invalid"} or (
                f["status"] == "missing" and f.get("message")):
            reason = f.get("message") or (
                f"low confidence ({float(f['confidence']):.0%})")
            lines.append(f"{labels.get(f['name'], f['name'])}: {reason}")
    seen = {f["name"] for f in data["fields"]
            if f["status"] in {"review", "invalid"} or (
                f["status"] == "missing" and f.get("message"))}
    lines += [f"{labels.get(i['field'], i['field'])}: {i['message']}"
              for i in data["issues"]
              if i["severity"] == "error" and i["field"] not in seen]
    return lines


# ---------------------------------------------------------- processing ---
def _watch(task: Callable[[], Any], name: str, step: int, total: int,
           progress, banner, warn_after: float, models_ready: bool) -> Any:
    """Run ``task`` in a thread; update progress; warn when it is slow."""
    pool = cf.ThreadPoolExecutor(max_workers=1)
    future = pool.submit(task)
    started = time.perf_counter()
    warned = False
    try:
        while True:
            try:
                return future.result(timeout=0.3)
            except cf.TimeoutError:
                pass
            elapsed = time.perf_counter() - started
            progress.progress(
                min(0.99, (step + min(elapsed / max(warn_after, 1), 0.9))
                    / total),
                text=f"SCANNING {name} · {step + 1}/{total} · "
                     f"{elapsed:.0f}s")
            if not warned and elapsed > warn_after:
                warned = True
                reason = ("the AI models are still loading for the first "
                          "time" if not models_ready else
                          "large or noisy pages need extra OCR passes, or "
                          "the CPU is busy")
                st.toast(f"⏳ {name} is taking longer than usual "
                         f"({elapsed:.0f}s) – {reason}. Still working…",
                         duration="long")
                banner.html(delay_banner(
                    "Response delayed",
                    f"{name} is taking longer than usual: {reason}. "
                    "Nothing is wrong – please keep this page open."))
    finally:
        pool.shutdown(wait=False)
        banner.empty()


def process_files(files: list[tuple[str, bytes]], options: PipelineOptions,
                  persist: bool, use_api: bool) -> None:
    """Process uploads (in-process or via the API) into session state."""
    models_ready = start_warm_up()["done"] or use_api
    if not models_ready:
        st.toast("🧠 AI models are still warming up – the first scan will "
                 "take longer than usual.", duration="long")
    progress = st.progress(0.0, text="INITIALISING SCANNER…")
    banner = st.empty()
    if use_api:
        _process_remote(files, options, progress, banner)
        progress.progress(1.0, text="SCAN COMPLETE")
        return
    for step, (name, data) in enumerate(files):
        avg = st.session_state["avg_seconds"]
        warn_after = max(MIN_DELAY_SECONDS, 2.2 * avg)
        if not models_ready:
            warn_after = MIN_DELAY_SECONDS

        def task(name=name, data=data):
            return process_and_store(name, data, options, persist)

        started = time.perf_counter()
        try:
            result = _watch(task, name, step, len(files), progress, banner,
                            warn_after, models_ready)
        except (IngestionError, OCRError) as exc:
            st.session_state["errors"].append(f"{name}: {exc}")
            continue
        except Exception as exc:  # keep going with the other files
            st.session_state["errors"].append(
                f"{name}: unexpected error - {exc}")
            continue
        seconds = time.perf_counter() - started
        if not result.debug.get("cache_hit"):
            st.session_state["avg_seconds"] = 0.6 * avg + 0.4 * seconds
        models_ready = True
        payload = result.to_dict(include_boxes=True)
        payload["cache_hit"] = bool(result.debug.get("cache_hit"))
        images = {}
        for page in payload["pages"]:
            img = result.debug["images"].get(page["page_number"])
            if img is not None:
                images[page["page_number"]] = draw_boxes(img, page)
        steps = {num: {label: to_rgb(img) for label, img in step_imgs.items()}
                 for num, step_imgs in result.debug["steps"].items()}
        st.session_state["results"].append(
            {"data": payload, "images": images, "steps": steps,
             "original": data, "filename": name,
             "threshold": options.review_threshold})
    progress.progress(1.0, text="SCAN COMPLETE")


def _process_remote(files, options: PipelineOptions, progress,
                    banner) -> None:
    """Send the files to the FastAPI backend (with the same delay alert)."""
    upload = [("files", (name, data)) for name, data in files]
    form = {"ocr_engine": options.ocr_engine,
            "languages": ",".join(options.languages),
            "doc_type": options.doc_type or "",
            "second_opinion": str(options.second_opinion).lower()}

    def task():
        return requests.post(
            f"{settings.api_url.rstrip('/')}/api/v1/documents",
            files=upload, data=form, timeout=600)

    warn_after = max(MIN_DELAY_SECONDS,
                     2.2 * st.session_state["avg_seconds"] * len(files))
    try:
        response = _watch(task, f"{len(files)} file(s)", 0, 1, progress,
                          banner, warn_after, True)
    except requests.RequestException as exc:
        st.session_state["errors"].append(f"API not reachable: {exc}")
        return
    body = response.json() if response.headers.get(
        "content-type", "").startswith("application/json") else {}
    if response.status_code != 200:
        st.session_state["errors"].append(
            f"API error: {body.get('detail', response.text)}")
        return
    originals = dict(files)
    for item in body.get("results", []):
        st.session_state["results"].append(
            {"data": item, "images": {}, "steps": {},
             "original": originals.get(item["filename"]),
             "filename": item["filename"],
             "threshold": options.review_threshold})
    for err in body.get("errors", []):
        st.session_state["errors"].append(
            f"{err['filename']}: {err['error']}")
