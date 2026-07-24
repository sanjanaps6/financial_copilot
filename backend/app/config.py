"""Application configuration (env-driven)."""

import os


class Settings:
    # Database — SQLite by default; point at Postgres with DATABASE_URL.
    # e.g. postgresql+psycopg://user:pass@localhost/financial_copilot
    DATABASE_URL: str = os.environ.get(
        "DATABASE_URL",
        "sqlite:///" + os.path.join(os.path.dirname(__file__), os.pardir, "financial_copilot.db"),
    )

    # Auth
    JWT_SECRET: str = os.environ.get("JWT_SECRET", "dev-secret-change-me")
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.environ.get("ACCESS_TOKEN_EXPIRE_MINUTES", "1440"))

    # LLM / RAG (consumed by the domain core via env)
    OLLAMA_BASE: str = os.environ.get("OLLAMA_BASE", "http://localhost:11434")


settings = Settings()
