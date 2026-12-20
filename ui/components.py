"""Reusable HUD widgets rendered as HTML (styled by ``ui.theme``).

Tables are HTML rather than ``st.dataframe`` so that a status cell can
explain itself: hovering (desktop) or tapping (mobile, via ``tabindex``
focus) a "review" / "invalid" / "missing" chip opens a panel saying what
has to be checked. On narrow screens the same table re-flows into one
card per row, so nothing scrolls sideways on a phone.
"""

from __future__ import annotations

import html
from collections.abc import Iterable, Sequence

import altair as alt
import streamlit as st

from ui import art
from ui.theme import STATUS_COLORS, Palette

NAV = [  # key, file, label, icon
    ("home", "views/home.py", "Home", ":material/home:"),
    ("scan", "views/scan.py", "Scan Lab", ":material/document_scanner:"),
    ("vault", "views/vault.py", "Vault", ":material/inventory_2:"),
    ("insights", "views/insights.py", "Insights", ":material/monitoring:"),
    ("codex", "views/codex.py", "Codex", ":material/hub:"),
]


def esc(value: object) -> str:
    """HTML-escape text (``$`` too, so nothing is read as LaTeX)."""
    text = html.escape(str(value), quote=True)
    return text.replace("$", "&#36;").replace("\n", "<br>")


def render(markup: str) -> None:
    """Render trusted HTML built by this module."""
    st.html(markup)


# ------------------------------------------------------------ structure ---
def navbar() -> None:
    """Top navigation shown on every page except home."""
    with st.container(horizontal=True, key="navbar",
                      horizontal_alignment="center", gap="small"):
        for _, path, label, icon in NAV:
            st.page_link(path, label=label, icon=icon)


def page_header(code: str, title: str, subtitle: str, tag: str) -> None:
    """Centred page title block with kicker and rule."""
    render(f"""<div class="hdr"><div class="hdr-kicker"><span class="dot">
</span>SYS://INTELLIDOC/{esc(code)}</div><h1 class="hdr-title">{esc(title)}
</h1><p class="hdr-sub">{esc(subtitle)}</p><div class="hdr-rule"><i></i>
<span>{esc(tag)}</span><i></i></div></div>""")


def section(title: str, code: str) -> None:
    """Section label: ``[CODE] TITLE ────``."""
    render(f'<div class="sec"><span class="sec-code">{esc(code)}</span>'
           f'<span class="sec-title">{esc(title)}</span><i></i></div>')


def tiles(items: Sequence[tuple[str, str, str]],
          columns: int | None = None) -> None:
    """Grid of stat tiles: (label, value, hint). Value may contain HTML.

    ``columns`` fixes the column count (e.g. 2 for a 2 x 2 block inside a
    half-width panel); by default all tiles share one row.
    """
    cells = "".join(
        f'<div class="tile"><div class="tile-label">{esc(label)}</div>'
        f'<div class="tile-value">{value}</div>'
        f'<div class="tile-hint">{esc(hint)}</div></div>'
        for label, value, hint in items)
    n = columns or len(items)
    render(f'<div class="tiles n{n}" style="--n:{n}">{cells}</div>')


SIGNAL_KINDS = {"error": ("#ff5470", "validate"),
                "warning": ("#ffd166", "review"),
                "info": ("#5ab8ff", "bolt"),
                "ok": ("#3dffa8", "validate")}


def signals(items: Iterable[tuple[str, str, str]]) -> None:
    """Stacked alert boxes: (kind, title, message)."""
    boxes = []
    for kind, title, message in items:
        color, ico = SIGNAL_KINDS.get(kind, SIGNAL_KINDS["info"])
        boxes.append(
            f'<div class="signal" style="--sc:{color}"><span class="sig-ico">'
            f'{art.icon(ico, color, 20)}</span><div><b>{esc(title)}</b>'
            f'{esc(message)}</div></div>')
    if boxes:
        render(f'<div class="signals">{"".join(boxes)}</div>')


def empty_state(icon_name: str, title: str, text: str, color: str) -> None:
    """Placeholder panel when there is nothing to show yet."""
    render(f'<div class="empty">{art.icon(icon_name, color, 46, 1.2)}'
           f'<h4>{esc(title)}</h4><p>{esc(text)}</p></div>')


def delay_banner(title: str, text: str) -> str:
    """HTML of the 'taking longer than usual' banner."""
    return (f'<div class="delay"><div class="spinner"></div><div>'
            f'<b>{esc(title)}</b><span>{esc(text)}</span></div></div>')


# --------------------------------------------------------------- cells ---
def bar(value: float) -> str:
    """Confidence bar cell (0..1)."""
    pct = max(0.0, min(1.0, float(value or 0))) * 100
    return (f'<div class="bar"><i style="width:{pct:.0f}%"></i></div>'
            f'<span class="bar-num">{pct:.0f}%</span>')


def chip(status: str, label: str | None = None) -> str:
    """Status chip without explanation."""
    color = STATUS_COLORS.get(status, "#8b95a5")
    return (f'<span class="chip" style="--cc:{color}">'
            f'{esc(label or status)}</span>')


def tip_chip(status: str, title: str, lines: Sequence[str],
             label: str | None = None) -> str:
    """Status chip that reveals ``lines`` on hover / tap."""
    if not lines:
        return chip(status, label)
    color = STATUS_COLORS.get(status, "#ffd166")
    items = "".join(f"<li>{esc(x)}</li>" for x in lines[:8])
    more = (f"<li>+{len(lines) - 8} more</li>" if len(lines) > 8 else "")
    return (f'<span class="tip" tabindex="0" role="button" '
            f'aria-label="{esc(title)}" style="--cc:{color}">'
            f'<span class="chip" style="--cc:{color}">{esc(label or status)}'
            f'</span><span class="tip-body" role="tooltip"><b>{esc(title)}</b>'
            f'<ul>{items}{more}</ul></span></span>')


def holo_table(columns: Sequence[tuple[str, str]], rows: Sequence[dict],
               hint: str | None = None) -> None:
    """HTML table. ``columns`` = (key, header); cells are trusted HTML."""
    head = "".join(f"<th>{esc(label)}</th>" for _, label in columns)
    body = "".join(
        "<tr>" + "".join(
            f'<td data-label="{esc(label)}">{row.get(key, "")}</td>'
            for key, label in columns) + "</tr>"
        for row in rows)
    note = f'<div class="holo-hint">{esc(hint)}</div>' if hint else ""
    render(f'<div class="holo-wrap"><table class="holo"><thead><tr>{head}'
           f'</tr></thead><tbody>{body}</tbody></table>{note}</div>')


# --------------------------------------------------------------- charts ---
def style_chart(chart: alt.Chart, p: Palette,
                height: int = 250) -> alt.Chart:
    """Apply the page palette and fonts to an Altair chart."""
    return (chart.properties(height=height, width="container")
            .configure(background="transparent", padding=6)
            .configure_view(stroke=None)
            .configure_axis(labelFont="JetBrains Mono", labelFontSize=10,
                            labelColor="#aeb9c6", titleFont="Orbitron",
                            titleFontSize=9, titleColor=p.acc,
                            gridColor="rgba(255,255,255,0.07)",
                            domainColor="rgba(255,255,255,0.18)",
                            tickColor="rgba(255,255,255,0.18)",
                            labelLimit=140)
            .configure_legend(labelFont="JetBrains Mono", labelColor="#cfd8e3",
                              titleFont="Orbitron", titleColor=p.acc,
                              labelFontSize=10, orient="bottom")
            .configure_title(font="Orbitron", color="#fff"))


def show_chart(chart: alt.Chart, p: Palette, height: int = 250) -> None:
    """Render a themed chart full width."""
    st.altair_chart(style_chart(chart, p, height), width="stretch",
                    theme=None)
