"""
FastAPI application entrypoint.

Run from the project root (financial_copilot/) so the domain core `modules/`
is importable:

    uvicorn backend.app.main:app --reload

Interactive API docs: http://localhost:8000/docs
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from .db import init_db
from .routers import analytics, auth, uploads


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()          # create tables on startup
    yield


app = FastAPI(
    title="GenAI Financial Analyst Copilot API",
    version="1.0.0",
    description="Multi-user financial analysis service with persistent history, "
                "ML anomaly detection, and RAG-backed Q&A.",
    lifespan=lifespan,
)


@app.get("/health", tags=["health"])
def health():
    return {"status": "ok"}


app.include_router(auth.router)
app.include_router(uploads.router)
app.include_router(analytics.router)
