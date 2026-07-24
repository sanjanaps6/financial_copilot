"""Database engine, session factory, and Base."""

from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from .config import settings

# check_same_thread only matters for SQLite; harmless to pass conditionally.
_connect_args = {"check_same_thread": False} if settings.DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(settings.DATABASE_URL, connect_args=_connect_args, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
Base = declarative_base()


def init_db() -> None:
    """Create all tables (if missing), then patch in any columns that were
    added to a model after the table already existed — there is no Alembic
    here, and create_all() does not alter existing tables. This keeps a dev
    SQLite file working across iterative schema changes without needing to
    wipe it every time."""
    from . import models  # noqa: F401
    Base.metadata.create_all(bind=engine)
    _sync_missing_columns()


def init_db() -> None:
    """Create all tables (if missing), then best-effort patch in any columns
    added to a model after the table already existed. A failure here must NEVER
    take down the app, so the whole sync is guarded."""
    from . import models  # noqa: F401
    Base.metadata.create_all(bind=engine)
    try:
        _sync_missing_columns()
    except Exception:
        pass  # migration is a convenience, not a hard requirement


def _sqlite_type(col) -> str:
    """A safe SQL type string for ALTER TABLE ADD COLUMN. Compiling arbitrary
    SQLAlchemy types can raise, so map to broad SQL affinities defensively."""
    try:
        return col.type.compile(engine.dialect)
    except Exception:
        py = getattr(col.type, "python_type", str)
        try:
            pt = py
        except Exception:
            pt = str
        if pt in (int, bool):
            return "INTEGER"
        if pt is float:
            return "REAL"
        return "TEXT"


def _sync_missing_columns() -> None:
    from sqlalchemy import inspect, text
    insp = inspect(engine)
    tables = insp.get_table_names()
    for table in Base.metadata.tables.values():
        if table.name not in tables:
            continue
        existing = {c["name"] for c in insp.get_columns(table.name)}
        for col in table.columns:
            if col.name in existing:
                continue
            col_type = _sqlite_type(col)
            try:
                with engine.begin() as conn:          # isolate each add
                    conn.execute(text(
                        f'ALTER TABLE "{table.name}" ADD COLUMN "{col.name}" {col_type}'
                    ))
            except Exception:
                continue  # one bad column never blocks the rest


def get_db():
    """FastAPI dependency: yields a session and always closes it."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
