"""Authentication endpoints."""

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session

from ..adapters.repositories import SqlUserRepository
from ..db import get_db
from ..deps import get_current_user
from ..schemas import Token, UserCreate, UserOut
from ..security import create_access_token, hash_password, verify_password

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register", response_model=UserOut, status_code=201)
def register(body: UserCreate, db: Session = Depends(get_db)):
    repo = SqlUserRepository(db)
    if repo.get_by_username(body.username):
        raise HTTPException(status_code=400, detail="Username already taken")
    pw_hash, salt = hash_password(body.password)
    return repo.create(body.username, pw_hash, salt)


@router.post("/login", response_model=Token)
def login(form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    user = SqlUserRepository(db).get_by_username(form.username)
    if not user or not verify_password(form.password, user.password_hash, user.salt):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return Token(access_token=create_access_token(user.username))


@router.get("/me", response_model=UserOut)
def me(user=Depends(get_current_user)):
    return user
