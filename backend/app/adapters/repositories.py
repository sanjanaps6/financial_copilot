"""SQLAlchemy implementations of the repository ports."""

import pandas as pd
from sqlalchemy import extract, select
from sqlalchemy.orm import Session

from ..models import Dismissal, Transaction, Upload, User


class SqlUserRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_username(self, username: str):
        return self.db.scalar(select(User).where(User.username == username))

    def create(self, username: str, password_hash: str, salt: str):
        user = User(username=username, password_hash=password_hash, salt=salt)
        self.db.add(user)
        self.db.commit()
        self.db.refresh(user)
        return user


class SqlTransactionRepository:
    def __init__(self, db: Session):
        self.db = db

    def existing_txn_ids(self, user_id: int) -> set[str]:
        rows = self.db.execute(
            select(Transaction.txn_id).where(Transaction.user_id == user_id)
        ).all()
        return {r[0] for r in rows}

    def add_many(self, user_id: int, upload_id: int, rows: list[dict]) -> int:
        existing = self.existing_txn_ids(user_id)
        added = 0
        for r in rows:
            if r["txn_id"] in existing:
                continue
            self.db.add(Transaction(
                user_id=user_id, upload_id=upload_id, txn_id=r["txn_id"],
                date=r["date"], category=r["category"], amount=float(r["amount"]),
                transaction_type=r["transaction_type"],
                source_file=r.get("source_file", ""),
            ))
            existing.add(r["txn_id"])
            added += 1
        self.db.commit()
        return added

    def load_df(self, user_id: int, years: list[int] | None = None) -> pd.DataFrame:
        q = select(Transaction).where(Transaction.user_id == user_id)
        if years:
            q = q.where(extract("year", Transaction.date).in_(years))
        rows = self.db.scalars(q.order_by(Transaction.date)).all()
        cols = ["date", "category", "amount", "transaction_type",
                "txn_id", "is_anomaly", "anomaly_score", "anomaly_reason", "source_file"]
        if not rows:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame([{
            "date": r.date, "category": r.category, "amount": r.amount,
            "transaction_type": r.transaction_type, "txn_id": r.txn_id,
            "is_anomaly": r.is_anomaly, "anomaly_score": r.anomaly_score,
            "anomaly_reason": r.anomaly_reason, "source_file": r.source_file,
        } for r in rows])

    def available_years(self, user_id: int) -> list[int]:
        rows = self.db.execute(
            select(extract("year", Transaction.date)).where(Transaction.user_id == user_id).distinct()
        ).all()
        return sorted({int(r[0]) for r in rows})

    def update_anomaly_flags(self, user_id: int, flags: dict) -> None:
        """flags: {txn_id: {"is_anomaly", "anomaly_score", "anomaly_reason"}}"""
        rows = self.db.scalars(
            select(Transaction).where(Transaction.user_id == user_id)
        ).all()
        for r in rows:
            f = flags.get(r.txn_id)
            if f:
                r.is_anomaly = bool(f["is_anomaly"])
                r.anomaly_score = float(f.get("anomaly_score", 0.0))
                r.anomaly_reason = str(f.get("anomaly_reason", ""))
        self.db.commit()

    def count(self, user_id: int, upload_id: int | None = None) -> int:
        q = self.db.query(Transaction).filter(Transaction.user_id == user_id)
        if upload_id is not None:
            q = q.filter(Transaction.upload_id == upload_id)
        return q.count()


class SqlUploadRepository:
    def __init__(self, db: Session):
        self.db = db

    def create(self, user_id: int, filenames: str, num_new: int, num_total: int):
        up = Upload(user_id=user_id, filenames=filenames, num_new=num_new, num_total=num_total)
        self.db.add(up)
        self.db.commit()
        self.db.refresh(up)
        return up

    def set_counts(self, upload, num_new: int, num_total: int):
        upload.num_new = num_new
        upload.num_total = num_total
        self.db.commit()
        self.db.refresh(upload)
        return upload

    def list_for_user(self, user_id: int) -> list:
        return self.db.scalars(
            select(Upload).where(Upload.user_id == user_id).order_by(Upload.uploaded_at.desc())
        ).all()


class SqlDismissalRepository:
    def __init__(self, db: Session):
        self.db = db

    def dismissed_ids(self, user_id: int) -> set[str]:
        rows = self.db.execute(
            select(Dismissal.txn_id).where(Dismissal.user_id == user_id)
        ).all()
        return {r[0] for r in rows}

    def add(self, user_id: int, txn_id: str) -> None:
        if not self.db.scalar(
            select(Dismissal).where(Dismissal.user_id == user_id, Dismissal.txn_id == txn_id)
        ):
            self.db.add(Dismissal(user_id=user_id, txn_id=txn_id))
            self.db.commit()

    def remove(self, user_id: int, txn_id: str) -> None:
        obj = self.db.scalar(
            select(Dismissal).where(Dismissal.user_id == user_id, Dismissal.txn_id == txn_id)
        )
        if obj:
            self.db.delete(obj)
            self.db.commit()


class SqlMessageRepository:
    def __init__(self, db: Session):
        self.db = db

    def add(self, user_id: int, role: str, content: str, mode: str | None = None,
            tools_used: list[str] | None = None):
        from ..models import Message
        self.db.add(Message(user_id=user_id, role=role, content=content, mode=mode,
                            tools_used=",".join(tools_used) if tools_used else None))
        self.db.commit()

    def list_for_user(self, user_id: int):
        from ..models import Message
        return self.db.scalars(
            select(Message).where(Message.user_id == user_id).order_by(Message.created_at)
        ).all()

    def clear(self, user_id: int):
        from ..models import Message
        self.db.query(Message).filter(Message.user_id == user_id).delete()
        self.db.commit()
