"""Upload endpoints — ingest statements and view upload history."""

import io

from fastapi import APIRouter, Depends, HTTPException, UploadFile
from sqlalchemy.orm import Session

from ..adapters.repositories import SqlTransactionRepository, SqlUploadRepository
from ..db import get_db
from ..deps import get_current_user
from ..schemas import UploadOut
from ..services import ingestion

router = APIRouter(prefix="/uploads", tags=["uploads"])


class _UploadShim:
    """Adapt Starlette's UploadFile to the file-like interface parse_files expects.

    Reads the whole upload into an in-memory BytesIO. This avoids relying on
    SpooledTemporaryFile methods (e.g. .seekable(), which does not exist on
    Python 3.10) that pandas/openpyxl call while reading the file.
    """
    def __init__(self, uf: UploadFile):
        self.name = uf.filename
        uf.file.seek(0)
        self._buf = io.BytesIO(uf.file.read())

    def read(self, *a):
        return self._buf.read(*a)

    def seek(self, *a):
        return self._buf.seek(*a)

    def __getattr__(self, n):
        return getattr(self._buf, n)


@router.post("", status_code=201)
def upload(files: list[UploadFile], user=Depends(get_current_user), db: Session = Depends(get_db)):
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")
    txn_repo = SqlTransactionRepository(db)
    upload_repo = SqlUploadRepository(db)
    try:
        result = ingestion.ingest(
            [_UploadShim(f) for f in files], user.id, txn_repo, upload_repo
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not process upload: {exc}")
    return result


@router.get("", response_model=list[UploadOut])
def list_uploads(user=Depends(get_current_user), db: Session = Depends(get_db)):
    return SqlUploadRepository(db).list_for_user(user.id)


@router.delete("/all", status_code=204)
def reset_all_data(user=Depends(get_current_user), db: Session = Depends(get_db)):
    """Delete all of the current user's transactions, uploads, and dismissals."""
    from ..models import Transaction, Upload, Dismissal, Message
    for model in (Transaction, Dismissal, Upload, Message):
        db.query(model).filter(model.user_id == user.id).delete()
    db.commit()
