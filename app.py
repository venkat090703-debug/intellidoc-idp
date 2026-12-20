"""IntelliDoc IDP - Streamlit user interface (multi-page).

Run::

    streamlit run app.py

Pages (``views/``), each with its own colour world:

* Home      graphite / black command deck - module buttons only
* Scan Lab  cyan      - upload, configure and process documents
* Vault     violet    - stored documents, review notes, corrections
* Insights  amber     - analytics of processed documents + benchmarks
* Codex     emerald   - what the app is and how it works

By default the pipeline runs in-process. Set ``IDP_API_URL`` (e.g.
``http://localhost:8000``) to let the Scan Lab call the FastAPI backend.
"""

from __future__ import annotations

import streamlit as st

from ui.core import init_state, start_warm_up

st.set_page_config(page_title="IntelliDoc · Neural Document Scanner",
                   page_icon=":material/document_scanner:", layout="wide",
                   initial_sidebar_state="collapsed")

PAGES = [
    st.Page("views/home.py", title="Home", icon=":material/home:",
            default=True),
    st.Page("views/scan.py", title="Scan Lab", url_path="scan",
            icon=":material/document_scanner:"),
    st.Page("views/vault.py", title="Vault", url_path="vault",
            icon=":material/inventory_2:"),
    st.Page("views/insights.py", title="Insights", url_path="insights",
            icon=":material/monitoring:"),
    st.Page("views/codex.py", title="Codex", url_path="codex",
            icon=":material/hub:"),
]


def main() -> None:
    """Start the app: session state, model warm-up, page router."""
    init_state()
    start_warm_up()  # models load in the background while users browse
    st.navigation(PAGES, position="hidden").run()


main()
