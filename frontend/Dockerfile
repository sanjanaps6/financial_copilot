# ── Client image: thin Streamlit UI ───────────────────────────────────────
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# the client rebuilds charts from the API feed, so it needs the shared helpers
COPY modules ./modules
COPY frontend ./frontend

EXPOSE 8501
CMD ["streamlit", "run", "frontend/client_app.py", \
     "--server.port=8501", "--server.address=0.0.0.0"]
