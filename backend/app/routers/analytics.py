"""Transactions, metrics, anomalies, dismissals, chat, and years endpoints.

All read endpoints accept optional ?years=YYYY (repeatable) to scope results to
one or more calendar years. Omit for the user's full combined history.
"""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from ..adapters.repositories import (
    SqlDismissalRepository, SqlMessageRepository, SqlTransactionRepository,
)
from ..db import get_db
from ..deps import get_current_user
from ..models import Transaction
from ..schemas import (
    ChatRequest, ChatResponse, ForecastResponse, MessageOut, Metrics, TransactionOut,
)
from ..services import agent, analytics, chat, forecast

router = APIRouter(tags=["analytics"])


def _year_filter(q, years):
    from sqlalchemy import extract
    if years:
        q = q.where(extract("year", Transaction.date).in_(years))
    return q


@router.get("/forecast", response_model=ForecastResponse)
def forecast_endpoint(years: list[int] | None = Query(None), horizon: int = 3,
                      user=Depends(get_current_user), db: Session = Depends(get_db)):
    return forecast.forecast_for_user(
        user.id, SqlTransactionRepository(db), years, max(1, min(horizon, 12))
    )


@router.get("/years", response_model=list[int])
def years(user=Depends(get_current_user), db: Session = Depends(get_db)):
    return SqlTransactionRepository(db).available_years(user.id)


@router.get("/transactions", response_model=list[TransactionOut])
def transactions(years: list[int] | None = Query(None), user=Depends(get_current_user),
                 db: Session = Depends(get_db)):
    from sqlalchemy import select
    q = select(Transaction).where(Transaction.user_id == user.id)
    q = _year_filter(q, years).order_by(Transaction.date.desc())
    return db.scalars(q).all()


@router.get("/metrics", response_model=Metrics)
def metrics(years: list[int] | None = Query(None), user=Depends(get_current_user),
            db: Session = Depends(get_db)):
    return analytics.metrics_for_user(
        user.id, SqlTransactionRepository(db), SqlDismissalRepository(db), years
    )


@router.get("/anomalies", response_model=list[TransactionOut])
def anomalies(years: list[int] | None = Query(None), user=Depends(get_current_user),
              db: Session = Depends(get_db)):
    return analytics.anomalies_for_user(
        user.id, SqlTransactionRepository(db), SqlDismissalRepository(db), years
    )


@router.post("/anomalies/{txn_id}/dismiss", status_code=204)
def dismiss(txn_id: str, user=Depends(get_current_user), db: Session = Depends(get_db)):
    SqlDismissalRepository(db).add(user.id, txn_id)


@router.delete("/anomalies/{txn_id}/dismiss", status_code=204)
def undismiss(txn_id: str, user=Depends(get_current_user), db: Session = Depends(get_db)):
    SqlDismissalRepository(db).remove(user.id, txn_id)


@router.post("/chat", response_model=ChatResponse)
def ask(body: ChatRequest, user=Depends(get_current_user), db: Session = Depends(get_db)):
    if body.use_agent:
        result = agent.answer(
            user.id, body.question, body.model,
            SqlTransactionRepository(db), SqlDismissalRepository(db), body.years,
        )
        ans, mode, tools_used = result["answer"], result["mode"], result["tools_used"]
    else:
        ans = chat.answer(
            user.id, body.question, body.model,
            SqlTransactionRepository(db), SqlDismissalRepository(db), body.years,
        )
        mode, tools_used = "rag", []

    # persist the exchange so history survives refresh / new devices
    msgs = SqlMessageRepository(db)
    msgs.add(user.id, "user", body.question)
    msgs.add(user.id, "assistant", ans, mode, tools_used)
    return ChatResponse(answer=ans, mode=mode, tools_used=tools_used)


@router.get("/messages", response_model=list[MessageOut])
def messages(user=Depends(get_current_user), db: Session = Depends(get_db)):
    return SqlMessageRepository(db).list_for_user(user.id)


@router.delete("/messages", status_code=204)
def clear_messages(user=Depends(get_current_user), db: Session = Depends(get_db)):
    SqlMessageRepository(db).clear(user.id)
