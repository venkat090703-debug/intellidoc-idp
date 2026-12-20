"""Extracted fields shown as a grid of cards (Scan Lab and Vault).

A table squeezed into half the page broke labels mid-word ("Candi /
date Name") and stacked long values into tall, narrow cells. Cards give
every field room: label and status on top, the value in large type, and
confidence + extraction method underneath. List values (skills,
education, prescriptions, ...) and long text span the full width.
"""

from __future__ import annotations

from ui import components as ui
from ui.core import field_labels, field_review_lines, format_value
from ui.theme import STATUS_COLORS

LONG_TEXT = 48  # characters; longer values get a full-width card


def _value_html(value) -> tuple[str, bool]:
    """Value markup and whether the card should be full width."""
    if value in (None, "", []):
        return '<span class="dim">Not found</span>', False
    if isinstance(value, list):
        if value and isinstance(value[0], dict):
            return (f'{len(value)} line items <span class="dim">· see '
                    'table below</span>', False)
        items = "".join(f"<li>{ui.esc(v)}</li>" for v in value)
        return f"<ul>{items}</ul>", len(value) > 2 or any(
            len(str(v)) > 24 for v in value)
    text = format_value(value)
    return ui.esc(text), len(text) > LONG_TEXT


def field_cards(fields: list[dict], doc_type: str,
                threshold: float) -> None:
    """Render the fields of one document as status-coloured cards."""
    labels = field_labels(doc_type)
    cards = []
    for f in fields:
        label = labels.get(f["name"], f["name"])
        status = f["status"]
        title, lines = field_review_lines(f, label, threshold)
        chip = (ui.tip_chip(status, title, lines) if status != "ok"
                else ui.chip("ok"))
        value, wide = _value_html(f["value"])
        conf = max(0.0, min(1.0, float(f.get("confidence") or 0)))
        color = STATUS_COLORS.get(status, "#8b95a5")
        cards.append(
            f'<div class="fcard{" wide" if wide else ""}" '
            f'style="--sc:{color}"><div class="fc-top">'
            f'<span class="fc-label">{ui.esc(label)}</span>{chip}</div>'
            f'<div class="fc-value">{value}</div><div class="fc-foot">'
            f'<div class="bar"><i style="width:{conf * 100:.0f}%"></i></div>'
            f'<span class="fc-meta">{conf:.0%} · {ui.esc(f["method"])}'
            f'</span></div></div>')
    ui.render(f'<div class="fgrid">{"".join(cards)}</div>'
              '<div class="holo-hint">Hover or tap a status marked ? to see '
              'what to check.</div>')
