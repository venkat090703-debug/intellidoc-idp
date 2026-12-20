"""Insights - analytics of processed documents (amber world)."""

from __future__ import annotations

import json

import altair as alt
import pandas as pd
import streamlit as st

from idp.config import PROJECT_ROOT
from idp.database import DocumentRepository
from idp.extraction.fields import DOC_TYPE_LABELS
from ui import components as ui
from ui.theme import apply_theme

P = apply_theme("insights")
ui.navbar()
ui.page_header("INSIGHTS · MOD-03", "Insights",
               "Telemetry of everything the scanner has processed, plus the "
               "benchmark accuracy of the models.",
               "MEASURE ▸ COMPARE ▸ IMPROVE")

EVAL = PROJECT_ROOT / "reports" / "evaluation.json"
SCALE = [P.acc, P.acc2, "#ffd98a", "#ff8f5a", "#ffe9c2", "#c46a1a",
         "#ffcf4d", "#ff7a33"]
HEIGHT = 240


def gradient_bar() -> alt.Gradient:
    """Left-to-right gradient in the page's accent colours."""
    return alt.Gradient(gradient="linear", x1=0, x2=1, y1=0, y2=0,
                        stops=[alt.GradientStop(color=P.acc2, offset=0),
                               alt.GradientStop(color=P.acc, offset=1)])


def panel(key: str, title: str, code: str):
    """Chart panel container with a section label."""
    box = st.container(key=f"panel_{key}")
    with box:
        ui.section(title, code)
    return box


def label(doc_type: str) -> str:
    """Human-readable label for a document type key."""
    return DOC_TYPE_LABELS.get(doc_type, doc_type)


@st.cache_data(ttl=10, show_spinner=False)
def load_rows() -> list[dict]:
    """Recent documents (cached briefly so the page renders fast)."""
    return DocumentRepository().list(limit=1000)


try:
    rows = load_rows()
except Exception as exc:
    ui.signals([("error", "Database not reachable", str(exc))])
    rows = []

frame = pd.DataFrame(rows)
if not frame.empty:
    frame["type"] = frame["doc_type"].map(label)
    frame["seconds"] = frame["processing_ms"] / 1000
    frame["created"] = pd.to_datetime(frame["created_at"], utc=True,
                                      format="mixed")
    ui.tiles([
        ("Documents", str(len(frame)), "processed & stored"),
        ("Avg. OCR conf.", f"{frame['mean_ocr_confidence'].mean():.0%}",
         "across documents"),
        ("Avg. time", f"{frame['seconds'].mean():.1f}<small>s</small>",
         f"median {frame['seconds'].median():.1f}s"),
        ("Review rate", f"{frame['needs_review'].mean():.0%}",
         "flagged for a human"),
    ])
    row1 = st.columns(2)
    with row1[0], panel("types", "Documents by class", "CH-01"):
        counts = frame.groupby("type").size().reset_index(name="documents")
        ui.show_chart(alt.Chart(counts).mark_bar(
            color=gradient_bar(), cornerRadiusEnd=2).encode(
            x=alt.X("documents:Q", title="DOCUMENTS",
                    axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("type:N", sort="-x", title=None),
            tooltip=["type", "documents"]), P, HEIGHT)
    with row1[1], panel("status", "Review status", "CH-02"):
        status = (frame["needs_review"].map({True: "Needs review",
                                             False: "Clear"})
                  .value_counts().reset_index())
        status.columns = ["status", "documents"]
        ui.show_chart(alt.Chart(status).mark_arc(
            innerRadius=58, outerRadius=96, stroke="#120800",
            strokeWidth=2).encode(
            theta="documents:Q",
            color=alt.Color("status:N", title=None,
                            scale=alt.Scale(domain=["Clear", "Needs review"],
                                            range=[P.acc, "#ff5470"])),
            tooltip=["status", "documents"]), P, HEIGHT)
    row2 = st.columns(2)
    with row2[0], panel("trend", "Processing time trend", "CH-03"):
        trend = frame.sort_values("created")
        base = alt.Chart(trend).encode(
            x=alt.X("created:T", title="SCANNED AT"),
            y=alt.Y("seconds:Q", title="SECONDS"),
            tooltip=["filename", alt.Tooltip("seconds:Q", format=".1f"),
                     "ocr_engine"])
        ui.show_chart(base.mark_area(
            line={"color": P.acc}, color=alt.Gradient(
                gradient="linear", x1=0, x2=0, y1=1, y2=0,
                stops=[alt.GradientStop(color="rgba(255,176,32,0)",
                                        offset=0),
                       alt.GradientStop(color="rgba(255,176,32,0.45)",
                                        offset=1)]),
            interpolate="monotone") + base.mark_point(
            color=P.acc, filled=True, size=36), P, HEIGHT)
    with row2[1], panel("ocrconf", "OCR confidence by class", "CH-04"):
        conf = (frame.groupby("type")["mean_ocr_confidence"].mean()
                .reset_index(name="confidence"))
        ui.show_chart(alt.Chart(conf).mark_bar(
            color=gradient_bar(), cornerRadiusEnd=2).encode(
            x=alt.X("confidence:Q", title="MEAN OCR CONFIDENCE",
                    scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format="%")),
            y=alt.Y("type:N", sort="-x", title=None),
            tooltip=["type", alt.Tooltip("confidence:Q", format=".1%")]),
            P, HEIGHT)
else:
    ui.empty_state("insights", "No live telemetry yet",
                   "Scan documents with “Save to DB” on to populate these "
                   "charts. Benchmarks below are always available.", P.acc)

# ------------------------------------------------------------ benchmark ---
if EVAL.exists():
    report = json.loads(EVAL.read_text(encoding="utf-8"))
    summary = report.get("summary", report)
    ui.tiles([
        ("Benchmark docs", str(summary.get("documents", "—")),
         "unseen test set"),
        ("Classification", f"{summary.get('classification_accuracy', 0):.0%}",
         "document type"),
        ("Field accuracy", f"{summary.get('overall_field_accuracy', 0):.1%}",
         "all extracted fields"),
        ("Speed", f"{summary.get('mean_seconds_per_document', 0):.1f}"
                  "<small>s</small>", "mean per document"),
    ])
    row3 = st.columns(2)
    by_type = summary.get("field_accuracy_by_type", {})
    by_format = summary.get("field_accuracy_by_format", {})
    floor = min([0.9, *by_type.values(), *by_format.values()]) - 0.02
    floor = max(0.0, round(floor, 2))
    with row3[0], panel("bench_type", "Field accuracy by class", "BM-01"):
        bt = pd.DataFrame({"type": [label(k) for k in by_type],
                           "accuracy": list(by_type.values())})
        ui.show_chart(alt.Chart(bt).mark_bar(
            color=gradient_bar(), cornerRadiusEnd=2).encode(
            x=alt.X("accuracy:Q", title="FIELD ACCURACY",
                    scale=alt.Scale(domain=[floor, 1], clamp=True),
                    axis=alt.Axis(format="%")),
            y=alt.Y("type:N", sort="-x", title=None),
            tooltip=["type", alt.Tooltip("accuracy:Q", format=".1%")]),
            P, HEIGHT)
    with row3[1], panel("bench_format", "Accuracy by input format", "BM-02"):
        bf = pd.DataFrame({"format": [k.upper() for k in by_format],
                           "accuracy": list(by_format.values())})
        ui.show_chart(alt.Chart(bf).mark_bar(
            cornerRadiusEnd=2, size=38).encode(
            x=alt.X("format:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("accuracy:Q", title="FIELD ACCURACY",
                    scale=alt.Scale(domain=[floor, 1], clamp=True),
                    axis=alt.Axis(format="%")),
            color=alt.Color("format:N", legend=None,
                            scale=alt.Scale(range=SCALE)),
            tooltip=["format", alt.Tooltip("accuracy:Q", format=".1%")]),
            P, HEIGHT)
