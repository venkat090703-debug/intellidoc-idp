# IntelliDoc IDP - one image for both the API and the Streamlit UI.
#   docker build -t intellidoc-idp .
#   docker run -p 8501:8501 intellidoc-idp                         # UI
#   docker run -p 8000:8000 intellidoc-idp \
#       uvicorn api.main:app --host 0.0.0.0 --port 8000             # API
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    EASYOCR_MODULE_PATH=/app/.easyocr

# Tesseract OCR + OpenCV runtime libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr tesseract-ocr-eng tesseract-ocr-hin \
        libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
# Download EasyOCR's English models at build time -> fast container start
RUN python -c "import easyocr; easyocr.Reader(['en'], gpu=False, verbose=False)" \
    && useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8501 8000
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
