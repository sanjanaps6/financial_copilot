"""Pydantic schemas for request/response bodies."""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict


# ── Auth ─────────────────────────────────────────────────────────────────────
class UserCreate(BaseModel):
    username: str
    password: str


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UserOut(BaseModel):
    id: int
    username: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


# ── Uploads / transactions ───────────────────────────────────────────────────
class UploadOut(BaseModel):
    id: int
    filenames: str
    num_new: int
    num_total: int
    uploaded_at: datetime

    model_config = ConfigDict(from_attributes=True)


class TransactionOut(BaseModel):
    txn_id: str
    date: datetime
    category: str
    amount: float
    transaction_type: str
    is_anomaly: bool
    anomaly_score: float
    anomaly_reason: str
    source_file: str

    model_config = ConfigDict(from_attributes=True)


# ── Analytics ────────────────────────────────────────────────────────────────
class Metrics(BaseModel):
    num_transactions: int
    total_income: float
    total_expenses: float
    net_savings: float
    savings_rate: float
    top_expense_category: Optional[str] = None
    anomaly_count: int


# ── Chat ─────────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    question: str
    model: Optional[str] = None
    years: Optional[list[int]] = None
    use_agent: Optional[bool] = False


class ChatResponse(BaseModel):
    answer: str
    mode: str = "rag"
    tools_used: list[str] = []


class MessageOut(BaseModel):
    role: str
    content: str
    mode: Optional[str] = None
    tools_used: Optional[str] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ForecastPoint(BaseModel):
    month: str
    expense: float


class CategoryPrediction(BaseModel):
    category: str
    predicted: float


class ForecastResponse(BaseModel):
    history: list[ForecastPoint]
    forecast: list[ForecastPoint]
    by_category_next: list[CategoryPrediction]
    next_month_total: float
    method: str
