"""Data Vault - archive of processed documents (violet world)."""

from __future__ import annotations

import json
from datetime import datetime

import pandas as pd
import streamlit as st

from idp.config import settings
from idp.database import DocumentRepository
from idp.extraction.fields import DOC_TYPE_LABELS
from ui import components as ui
from ui.core import field_labels, field_review_lines, format_value
from ui.theme import apply_theme

P = apply_theme("vault")
ui.navbar()
ui.page_header("DATA-VAULT · MOD-02", "Data Vault",
               "Every scanned document, its extracted fields and review "
               "trail — stored and searchable.", "ARCHIVE ▸ INSPECT ▸ CORRECT")

repo = DocumentRepository()
try:
    stats = repo.stats()
except Exception as exc:  # database down / misconfigured
    ui.signals([("error", "Database not reachable", str(exc))])
    st.stop()

total, review = stats["total"], stats["needs_review"]
ui.tiles([("Stored documents", str(total), "in the vault"),
          ("Need review", str(review), "flagged by validation"),
          ("Clear", str(total - review), "passed all checks"),
          ("Document classes", str(len(stats["by_type"])), "detected types")])

if not total:
    ui.empty_state("vault", "Vault is empty",
                   "Process documents in the Scan Lab with “Save to DB” on.",
                   P.acc)
    st.page_link("views/scan.py", label="Go to Scan Lab",
                 icon=":material/document_scanner:")
    st.stop()


def stamp(iso: str) -> str:
    """Short local timestamp."""
    try:
        return datetime.fromisoformat(iso).strftime("%d %b %H:%M")
    except ValueError:
        return iso[:16]


# --------------------------------------------------------------- filter ---
with st.container(key="panel_filter"):
    ui.section("Query console", "QRY-01")
    f1, f2, f3 = st.columns(3)
    type_names = {"All": None} | {
        DOC_TYPE_LABELS.get(k, k): k for k in sorted(stats["by_type"])}
    type_filter = type_names[f1.selectbox("Document type", list(type_names))]
    status_filter = f2.selectbox("Status", ["All", "Needs review", "Clear"])
    search = f3.text_input("Search file name", placeholder="e.g. invoice")

needs = {"All": None, "Needs review": True, "Clear": False}[status_filter]
rows = repo.list(type_filter, needs, limit=200)
if search:
    rows = [r for r in rows if search.lower() in r["filename"].lower()]

# ---------------------------------------------------------------- table ---
with st.container(key="panel_records"):
    ui.section(f"Records · {len(rows)} shown", "REC-02")
    if not rows:
        ui.empty_state("review", "No match", "No documents fit the filters.",
                       P.acc)
    else:
        shown = rows[:60]
        notes = repo.review_notes([r["document_id"] for r in shown
                                   if r["needs_review"]])
        table = []
        for r in shown:
            if r["needs_review"]:
                names = field_labels(r["doc_type"])
                lines = [f"{names.get(f, f)}: {why}"
                         for f, why in notes.get(r["document_id"], [])]
                status = ui.tip_chip("review", "What needs review",
                                     lines or ["Low-confidence fields – "
                                               "open the record below."])
            elif r["status"] == "reviewed":
                status = ui.chip("verified", "reviewed")
            else:
                status = ui.chip("ok", "clear")
            table.append({
                "time": f'<span class="dim">{stamp(r["created_at"])}</span>',
                "file": f'<span class="strong">{ui.esc(r["filename"])}</span>',
                "type": ui.esc(DOC_TYPE_LABELS.get(r["doc_type"],
                                                   r["doc_type"])),
                "ocr": ui.bar(r["mean_ocr_confidence"]),
                "engine": f'<span class="dim">{ui.esc(r["ocr_engine"])}'
                          '</span>',
                "status": status,
            })
        ui.holo_table([("time", "Scanned"), ("file", "File"),
                       ("type", "Type"), ("ocr", "OCR conf."),
                       ("engine", "Engine"), ("status", "Status")], table,
                      hint="Hover or tap a REVIEW status to see what has "
                           "to be checked." if any(r["needs_review"]
                                                   for r in shown) else None)
        if len(rows) > len(shown):
            st.caption(f"Showing the newest {len(shown)} of {len(rows)} – "
                       "narrow the filters to see others.")

if not rows:
    st.stop()

# ------------------------------------------------------------ inspector ---
with st.container(key="panel_inspect"):
    ui.section("Record inspector", "INS-03")
    by_id = {r["document_id"]: r for r in rows}
    chosen = st.selectbox(
        "Open document", list(by_id),
        format_func=lambda i: f"{by_id[i]['filename']} · "
                              f"{stamp(by_id[i]['created_at'])}")
    record = repo.get(chosen) if chosen else None
    if record:
        labels = field_labels(record["doc_type"])
        ui.tiles([
            ("Type", ui.esc(DOC_TYPE_LABELS.get(record["doc_type"],
                                                record["doc_type"])),
             f"{record['doc_type_confidence']:.0%} confidence"),
            ("OCR conf.", f"{record['mean_ocr_confidence']:.0%}",
             ui.esc(record["ocr_engine"])),
            ("Pages", str(record["page_count"]), "scanned"),
            ("Time", f"{record['processing_ms'] / 1000:.1f}<small>s</small>",
             "processing"),
        ])
        ui.signals([(i["severity"], i["field"], i["message"])
                    for i in record.get("issues", [])])
        fields, editable = [], []
        for f in record["fields"]:
            label = labels.get(f["name"], f["name"])
            title, lines = field_review_lines(f, label,
                                              settings.review_threshold)
            fields.append({
                "field": f'<span class="strong">{ui.esc(label)}</span>',
                "value": ui.esc(format_value(f["value"])) or
                '<span class="dim">—</span>',
                "conf": ui.bar(f["confidence"]),
                "status": ui.tip_chip(f["status"], title, lines)
                if f["status"] != "ok" else ui.chip("ok"),
            })
            if f["status"] in {"review", "missing", "invalid"} and \
                    f["name"] != "line_items":
                editable.append({"Field": label, "key": f["name"],
                                 "Value": format_value(f["value"])})
        ui.holo_table([("field", "Field"), ("value", "Value"),
                       ("conf", "Confidence"), ("status", "Status")], fields)
        c1, c2 = st.columns(2)
        with c1:
            if editable:
                with st.popover("Correct flagged fields",
                                icon=":material/edit_note:", width="stretch"):
                    frame = pd.DataFrame(editable)
                    edited = st.data_editor(
                        frame, hide_index=True, disabled=["Field", "key"],
                        column_config={"key": None}, key="vault_editor",
                        width="stretch")
                    if st.button("Save corrections", type="primary",
                                 width="stretch", key="vault_save"):
                        changed = edited[edited["Value"] != frame["Value"]]
                        for _, row in changed.iterrows():
                            repo.update_field(chosen, row["key"], row["Value"])
                        st.toast(f"Saved {len(changed)} correction(s).")
                        st.rerun()
            else:
                ui.signals([("ok", "Review", "Nothing left to correct.")])
        c2.download_button(
            "Export record · JSON", json.dumps(record, indent=2, default=str),
            f"{record['filename']}_record.json", "application/json",
            width="stretch", icon=":material/download:")
