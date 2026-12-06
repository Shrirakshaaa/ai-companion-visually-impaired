FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install system OCR and TTS dependencies for full edge execution
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    espeak \
    libespeak1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE ./
COPY config ./config
COPY data ./data
COPY scripts ./scripts
COPY src ./src

RUN pip install --no-cache-dir -e .

ENTRYPOINT ["ai-companion"]
CMD ["demo"]
