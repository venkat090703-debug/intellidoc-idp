"""Execute ``notebooks/IDP_demo.ipynb`` with *this* Python interpreter.

A plain ``jupyter nbconvert --execute`` may start a kernel from another
Python installation (whatever ``python`` is first on PATH), which lacks
the project's libraries. This script writes a temporary kernel spec that
points at ``sys.executable`` and runs the notebook in place.

Usage::

    python -m scripts.run_notebook
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "IDP_demo.ipynb"


def main() -> None:
    """Execute the notebook in place with the project's venv kernel."""
    with tempfile.TemporaryDirectory() as tmp:
        spec_dir = Path(tmp) / "kernels" / "idp-venv"
        spec_dir.mkdir(parents=True)
        (spec_dir / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f",
                     "{connection_file}"],
            "display_name": "Python 3 (IntelliDoc)", "language": "python"}))
        os.environ["JUPYTER_PATH"] = tmp
        notebook = nbformat.read(NOTEBOOK, as_version=4)
        client = NotebookClient(notebook, timeout=1200,
                                kernel_name="idp-venv",
                                resources={"metadata": {
                                    "path": str(NOTEBOOK.parent)}})
        client.execute()
    # keep the generic kernel name so the notebook opens anywhere
    notebook.metadata["kernelspec"] = {"display_name": "Python 3",
                                       "language": "python",
                                       "name": "python3"}
    nbformat.write(notebook, NOTEBOOK)
    print(f"executed {NOTEBOOK}")


if __name__ == "__main__":
    main()
