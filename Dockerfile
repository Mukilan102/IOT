# Stage 1: Build React + Vite Operations Dashboard
FROM node:20-slim AS frontend-builder

WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# Stage 2: Python 3.12 Runtime with FastAPI & Pretrained Artifacts
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib_cache

WORKDIR /app

# Create non-root user
RUN useradd --create-home --shell /bin/bash appuser

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY app/ ./app/
COPY scripts/ ./scripts/
COPY artifacts/ ./artifacts/
COPY reports/ ./reports/
COPY data/ ./data/
COPY --from=frontend-builder /frontend/dist ./frontend/dist

# Ensure artifacts exist even if built from a clean clone without local *.joblib
RUN if [ ! -f artifacts/chiller_01_model.joblib ]; then \
        python scripts/generate_data.py && python scripts/train_and_evaluate.py; \
    fi && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
