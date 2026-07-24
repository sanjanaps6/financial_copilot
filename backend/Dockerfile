# ── API image: FastAPI backend ────────────────────────────────────────────
FROM python:3.11-slim

WORKDIR /app

# install deps first (better layer caching — only reruns if requirements change)
COPY requirements.txt backend/requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-api.txt

# copy the domain core + backend code
COPY modules ./modules
COPY backend ./backend

# the SQLite DB lives in a mounted volume so data survives restarts
RUN mkdir -p /data
ENV DATABASE_URL=sqlite:////data/financial_copilot.db

EXPOSE 8000
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
