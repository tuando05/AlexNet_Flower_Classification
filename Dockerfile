FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN pip install --upgrade pip && \
    pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu && \
    pip install pillow==12.3.0 numpy==2.5.2 fastapi==0.141.1 "uvicorn[standard]==0.53.0" python-multipart==0.0.32 Jinja2==3.1.6

COPY config.py ./
COPY src/ ./src/
COPY app/ ./app/
COPY samples/ ./samples/

RUN mkdir -p /app/checkpoints

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
