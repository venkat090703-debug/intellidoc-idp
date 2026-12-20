# Start the Streamlit UI (http://localhost:8501)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
& .\.venv\Scripts\python.exe -m streamlit run app.py
