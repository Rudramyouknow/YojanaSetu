"""
Sarkar Yojana — Auth Backend (SQLite)
──────────────────────────────────────
Stack  : FastAPI + SQLite (built-in) + JWT (python-jose) + bcrypt (passlib)
Port   : 8001  (keeps 8000 free for your existing agent_backend.py)
DB file: sarkar_yojana.db  (auto-created in same folder)

Install (only 4 packages — no database server needed!):
    pip install fastapi uvicorn passlib[bcrypt] python-jose[cryptography] python-dotenv

Run:
    python auth_backend.py
"""

import os
import sqlite3
from datetime import datetime, timedelta, timezone
from contextlib import contextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from pydantic import BaseModel
#from passlib.context import CryptContext
from jose import JWTError, jwt
from dotenv import load_dotenv

# ── Load .env ──────────────────────────────────────────────────────────────────
load_dotenv()

# ── Config ─────────────────────────────────────────────────────────────────────
SECRET_KEY   = os.getenv("JWT_SECRET_KEY", "change-this-secret-in-production!")
ALGORITHM    = "HS256"
TOKEN_EXPIRE = int(os.getenv("TOKEN_EXPIRE_DAYS", 7)) * 60 * 24   # minutes
AUTH_PORT    = int(os.getenv("AUTH_PORT", 8001))
DB_PATH      = os.getenv("DB_PATH", "sarkar_yojana.db")

# ── Security helpers ───────────────────────────────────────────────────────────
import bcrypt
bearer = HTTPBearer()

def hash_password(plain: str) -> str:
    return bcrypt.hashpw(plain.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')

def verify_password(plain: str, hashed: str) -> bool:
    return bcrypt.checkpw(plain.encode('utf-8'), hashed.encode('utf-8'))


def create_token(payload: dict) -> str:
    data = payload.copy()
    data["exp"] = datetime.now(timezone.utc) + timedelta(minutes=TOKEN_EXPIRE)
    return jwt.encode(data, SECRET_KEY, algorithm=ALGORITHM)


def decode_token(credentials: HTTPAuthorizationCredentials = Depends(bearer)) -> dict:
    try:
        payload = jwt.decode(credentials.credentials, SECRET_KEY, algorithms=[ALGORITHM])
        if not payload.get("sub"):
            raise HTTPException(status_code=401, detail="Invalid token payload")
        return payload
    except JWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token is invalid or has expired",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


# ── SQLite helpers ─────────────────────────────────────────────────────────────
@contextmanager
def get_db():
    """Yield a SQLite connection with row_factory for dict-like rows."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create tables if they don't exist. Runs once at startup."""
    with get_db() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id            INTEGER  PRIMARY KEY AUTOINCREMENT,
                full_name     TEXT     NOT NULL,
                email         TEXT     UNIQUE NOT NULL,
                password_hash TEXT     NOT NULL,
                state         TEXT     DEFAULT '',
                is_active     INTEGER  NOT NULL DEFAULT 1,
                created_at    DATETIME DEFAULT (datetime('now')),
                last_login    DATETIME
            );

            CREATE TABLE IF NOT EXISTS sessions (
                id         INTEGER  PRIMARY KEY AUTOINCREMENT,
                user_id    INTEGER  NOT NULL,
                created_at DATETIME DEFAULT (datetime('now')),
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );
        """)
    print(f"✅  SQLite database ready → {Path(DB_PATH).resolve()}")


# ── Pydantic models ────────────────────────────────────────────────────────────
class RegisterIn(BaseModel):
    full_name: str
    email    : str
    password : str
    state    : str = ""


class LoginIn(BaseModel):
    email   : str
    password: str


# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "Sarkar Yojana — Auth Service (SQLite)",
    description = "Register · Login · JWT auth — zero database setup required",
    version     = "1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.post("/auth/register", status_code=201, summary="Register a new user")
def register(body: RegisterIn):
    if len(body.full_name.strip()) < 2:
        raise HTTPException(400, "Full name is too short")
    if "@" not in body.email or "." not in body.email:
        raise HTTPException(400, "Invalid email address")
    if len(body.password) < 6:
        raise HTTPException(400, "Password must be at least 6 characters")

    with get_db() as conn:
        existing = conn.execute(
            "SELECT id FROM users WHERE email = ?", (body.email.lower(),)
        ).fetchone()
        if existing:
            raise HTTPException(409, "This email is already registered. Please sign in.")

        hashed = hash_password(body.password)
        cur = conn.execute(
            "INSERT INTO users (full_name, email, password_hash, state) VALUES (?, ?, ?, ?)",
            (body.full_name.strip(), body.email.lower(), hashed, body.state),
        )
        user_id = cur.lastrowid
        conn.execute("INSERT INTO sessions (user_id) VALUES (?)", (user_id,))

    token = create_token({"sub": body.email.lower(), "user_id": user_id, "name": body.full_name.strip()})
    return {
        "access_token": token,
        "token_type"  : "bearer",
        "user": {"id": user_id, "full_name": body.full_name.strip(), "email": body.email.lower(), "state": body.state},
    }


@app.post("/auth/login", summary="Login and receive JWT token")
def login(body: LoginIn):
    with get_db() as conn:
        user = conn.execute(
            "SELECT * FROM users WHERE email = ?", (body.email.lower(),)
        ).fetchone()
        if not user or not verify_password(body.password, user["password_hash"]):
            raise HTTPException(401, "Incorrect email or password")
        if not user["is_active"]:
            raise HTTPException(403, "Account is deactivated. Contact support.")
        conn.execute("UPDATE users SET last_login = datetime('now') WHERE id = ?", (user["id"],))
        conn.execute("INSERT INTO sessions (user_id) VALUES (?)", (user["id"],))

    token = create_token({"sub": user["email"], "user_id": user["id"], "name": user["full_name"]})
    return {
        "access_token": token,
        "token_type"  : "bearer",
        "user": {"id": user["id"], "full_name": user["full_name"], "email": user["email"], "state": user["state"] or ""},
    }


@app.get("/auth/me", summary="Get current user profile (requires token)")
def get_me(payload: dict = Depends(decode_token)):
    with get_db() as conn:
        user = conn.execute(
            "SELECT id, full_name, email, state, created_at, last_login FROM users WHERE email = ?",
            (payload["sub"],)
        ).fetchone()
    if not user:
        raise HTTPException(404, "User not found")
    return {
        "id": user["id"], "full_name": user["full_name"], "email": user["email"],
        "state": user["state"] or "", "created_at": user["created_at"], "last_login": user["last_login"],
    }


@app.post("/auth/logout", summary="Logout (client discards token)")
def logout(_: dict = Depends(decode_token)):
    return {"message": "Logged out successfully"}


@app.get("/health", summary="Health check")
def health():
    db_ok = Path(DB_PATH).exists()
    return {
        "status": "ok",
        "database": "sqlite · connected" if db_ok else "sqlite · initialising",
        "db_file": str(Path(DB_PATH).resolve()),
        "service": "sarkar-yojana-auth",
    }


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    print("🔧  Initialising SQLite database…")
    init_db()
    print(f"\n🚀  Auth server → http://0.0.0.0:{AUTH_PORT}")
    print(f"📖  Swagger docs → http://localhost:{AUTH_PORT}/docs")
    print(f"💾  Database file → {Path(DB_PATH).resolve()}\n")
    uvicorn.run(app, host="0.0.0.0", port=AUTH_PORT, reload=False)