# Start the FastAPI backend (http://localhost:8000/docs)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
& .\.venv\Scripts\python.exe -m uvicorn api.main:app --reload --port 8000
