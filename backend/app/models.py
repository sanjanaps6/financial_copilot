"""ORM models — users, upload history, persisted transactions, dismissals.

Persisting transactions per user is what lets spending be tracked *over time*
across many uploads, instead of living in one in-memory DataFrame.
"""

from datetime import datetime

from sqlalchemy import (
    Boolean, Column, DateTime, Float, ForeignKey, Integer, String,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship

from .db import Base


class User(Base):
    __tablename__ = "users"
    id            = Column(Integer, primary_key=True)
    username      = Column(String(64), unique=True, nullable=False, index=True)
    password_hash = Column(String(256), nullable=False)
    salt          = Column(String(64), nullable=False)
    created_at    = Column(DateTime, default=datetime.utcnow)

    uploads      = relationship("Upload", back_populates="user", cascade="all, delete-orphan")
    transactions = relationship("Transaction", back_populates="user", cascade="all, delete-orphan")
    dismissals   = relationship("Dismissal", back_populates="user", cascade="all, delete-orphan")


class Upload(Base):
    __tablename__ = "uploads"
    id            = Column(Integer, primary_key=True)
    user_id       = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    filenames     = Column(String(1024), nullable=False)   # comma-separated
    num_new       = Column(Integer, default=0)             # rows newly added
    num_total     = Column(Integer, default=0)             # user's total after this upload
    uploaded_at   = Column(DateTime, default=datetime.utcnow)

    user = relationship("User", back_populates="uploads")


class Transaction(Base):
    __tablename__ = "transactions"
    __table_args__ = (
        # a transaction is unique per user by its content hash — re-uploading
        # the same statement will not create duplicates
        UniqueConstraint("user_id", "txn_id", name="uix_user_txn"),
    )
    id               = Column(Integer, primary_key=True)
    user_id          = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    upload_id        = Column(Integer, ForeignKey("uploads.id"), nullable=True)
    txn_id           = Column(String(32), nullable=False, index=True)
    date             = Column(DateTime, nullable=False)
    category         = Column(String(128), nullable=False)
    amount           = Column(Float, nullable=False)
    transaction_type = Column(String(16), nullable=False)
    is_anomaly       = Column(Boolean, default=False)
    anomaly_score    = Column(Float, default=0.0)
    anomaly_reason   = Column(String(256), default="")
    source_file      = Column(String(256), default="")

    user = relationship("User", back_populates="transactions")


class Dismissal(Base):
    __tablename__ = "dismissals"
    __table_args__ = (UniqueConstraint("user_id", "txn_id", name="uix_user_dismissal"),)
    id         = Column(Integer, primary_key=True)
    user_id    = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    txn_id     = Column(String(32), nullable=False, index=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    user = relationship("User", back_populates="dismissals")


class Message(Base):
    __tablename__ = "messages"
    id         = Column(Integer, primary_key=True)
    user_id    = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    role       = Column(String(16), nullable=False)     # "user" | "assistant"
    content    = Column(String, nullable=False)
    mode       = Column(String(16), nullable=True)      # "tool_call" | "direct" | "fallback" | "rag"
    tools_used = Column(String(256), nullable=True)      # comma-separated tool names, if any
    created_at = Column(DateTime, default=datetime.utcnow)

    user = relationship("User")
