"""Headless UI tests of the multi-page Streamlit app (AppTest).

A digital sample PDF is processed so the test needs no OCR engine.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from ui import components as ui
from ui.core import document_review_lines, field_review_lines
from ui.theme import PALETTES, page_css

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")
SAMPLE = "sample_resume.pdf"
PAGES = ["views/scan.py", "views/vault.py", "views/insights.py",
         "views/codex.py"]


@pytest.fixture
def app() -> AppTest:
    test = AppTest.from_file(APP, default_timeout=180)
    test.run()
    assert not test.exception
    return test


def html_text(app: AppTest) -> str:
    return " ".join(str(h.proto.body) for h in app.get("html"))


def test_home_has_only_module_buttons(app):
    assert [b.label for b in app.button] == [
        "Open Scan Lab", "Open Data Vault", "Open Insights", "Open Codex"]
    assert not app.text_input and not app.selectbox


def test_home_button_opens_page(app):
    app.button(key="go_codex").click().run()
    assert not app.exception
    assert "How it works" in html_text(app)


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(app, page):
    app.switch_page(page).run()
    assert not app.exception
    assert not app.error


def test_process_sample_document(app):
    if not (ROOT / "data" / "samples" / SAMPLE).exists():
        pytest.skip("samples not generated")
    app.switch_page("views/scan.py").run()
    app.multiselect[0].select(SAMPLE).run()
    next(b for b in app.button if "Initiate" in b.label).click().run()
    assert not app.exception
    assert "Extraction report" in html_text(app)
    assert any("Resume" in e.label for e in app.expander)


def test_every_page_has_its_own_colours():
    accents = {p.acc for p in PALETTES.values()}
    backgrounds = {p.bg for p in PALETTES.values()}
    assert len(accents) == len(PALETTES) == len(backgrounds)
    assert "#000" in PALETTES["home"].bg  # home stays black / grey
    for page in PALETTES:
        css = page_css(page)
        assert "%ACC%" not in css and PALETTES[page].acc in css


def test_review_chip_explains_itself():
    field = {"name": "total", "status": "review", "confidence": 0.41,
             "message": ""}
    title, lines = field_review_lines(field, "Total amount", 0.6)
    assert title == "Needs review"
    assert "41%" in lines[0] and "60%" in lines[0]
    markup = ui.tip_chip("review", title, lines)
    assert 'tabindex="0"' in markup  # focusable -> works on touch
    assert "tip-body" in markup and "Total amount" in markup


def test_document_review_lines_lists_flagged_fields():
    data = {"doc_type": "invoice", "issues": [
        {"field": "total", "severity": "error", "message": "mismatch"}],
        "fields": [
            {"name": "invoice_number", "status": "invalid",
             "confidence": 0.9, "message": "bad format"},
            {"name": "vendor_name", "status": "ok", "confidence": 0.9,
             "message": ""}]}
    lines = document_review_lines(data)
    assert any("bad format" in x for x in lines)
    assert any("mismatch" in x for x in lines)
    assert not any("vendor" in x.lower() for x in lines)


def test_html_escaping_blocks_markup_and_latex():
    assert ui.esc("<b>$5 & $6</b>") == \
        "&lt;b&gt;&#36;5 &amp; &#36;6&lt;/b&gt;"


def test_slow_scan_shows_delay_popup():
    def page():
        import time

        import streamlit as st

        from ui.core import _watch

        progress, banner = st.progress(0.0), st.empty()
        result = _watch(lambda: time.sleep(1.2) or "done", "slow.pdf", 0, 1,
                        progress, banner, warn_after=0.4, models_ready=True)
        st.write(result)

    test = AppTest.from_function(page, default_timeout=30)
    test.run()
    assert not test.exception
    assert any("taking longer than usual" in t.value for t in test.toast)
    assert test.markdown[-1].value == "done"


def test_every_page_has_its_own_transition():
    from ui.theme import TRANSITIONS

    assert set(TRANSITIONS) == set(PALETTES)
    names = set()
    for page, (css, markup) in TRANSITIONS.items():
        assert "pgx" in markup
        entry = css.split("%CONTENT%{animation:")[1].split()[0]
        names.add(entry)
        assert entry in page_css(page)
    assert len(names) == len(TRANSITIONS)  # no two pages animate alike


def test_field_cards_give_long_values_full_width():
    from ui.fields import _value_html

    html, wide = _value_html(["M.Com Banking and Insurance Management",
                              "B.Com Bank Management"])
    assert wide and html.count("<li>") == 2
    assert _value_html("Excel")[1] is False
    assert "Not found" in _value_html(None)[0]
