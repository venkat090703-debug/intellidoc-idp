"""Headless UI test of the Streamlit app (streamlit.testing.AppTest).

A digital sample PDF is processed so the test needs no OCR engine.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
SAMPLE = "sample_resume.pdf"


@pytest.fixture
def app() -> AppTest:
    test = AppTest.from_file(APP, default_timeout=120)
    test.run()
    assert not test.exception
    return test


def test_app_starts_with_three_tabs(app):
    assert [t.label for t in app.tabs] == ["Process documents", "History",
                                           "About"]
    assert app.button[0].disabled  # nothing selected yet


def test_process_sample_document(app):
    if not (Path(APP).parent / "data" / "samples" / SAMPLE).exists():
        pytest.skip("samples not generated")
    app.multiselect[0].select(SAMPLE).run()
    process = next(b for b in app.button if "Process" in b.label)
    process.click().run()
    assert not app.exception
    assert not app.error, [e.value for e in app.error]
    subheaders = [s.value for s in app.subheader]
    assert any("1 document(s)" in s for s in subheaders)
    assert any("Resume" in e.label for e in app.expander)
