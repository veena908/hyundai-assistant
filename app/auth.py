"""Email + password authentication with server-side sessions.

- Passwords are hashed with bcrypt.
- Session tokens are random; only their SHA-256 hash is stored.
- The token travels in an HttpOnly, SameSite=Strict cookie.
- Repeated failed logins are throttled per email and per client IP.
"""
import hashlib
import re
import secrets
import threading
import time
from datetime import datetime, timedelta, timezone

import bcrypt
from fastapi import HTTPException, Request

from .config import SESSION_TTL_HOURS
from .db import connect, now_iso

SESSION_COOKIE = "hy_session"
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MIN_PASSWORD_LEN = 8
# Used so a login for an unknown email takes as long as one for a known email.
_DUMMY_HASH = bcrypt.hashpw(b"timing-equaliser", bcrypt.gensalt()).decode()


def normalize_email(email: str) -> str:
    return (email or "").strip().lower()


def validate_credentials(email: str, password: str) -> None:
    if not EMAIL_RE.match(email) or len(email) > 254:
        raise HTTPException(400, "Enter a valid email address.")
    password = password or ""
    if len(password) < MIN_PASSWORD_LEN:
        raise HTTPException(400, f"Password must be at least {MIN_PASSWORD_LEN} characters.")
    if not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password):
        raise HTTPException(400, "Password must contain both letters and numbers.")
    if len(password.encode()) > 72:
        raise HTTPException(400, "Password must be at most 72 bytes.")


def clean_name(full_name: str) -> str:
    name = re.sub(r"\s+", " ", (full_name or "").strip())
    if not 2 <= len(name) <= 80:
        raise HTTPException(400, "Enter your full name (2–80 characters).")
    return name


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt(rounds=12)).decode()


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode(), password_hash.encode())
    except ValueError:
        return False


def create_user(email: str, password: str, full_name: str) -> int:
    email = normalize_email(email)
    name = clean_name(full_name)
    validate_credentials(email, password)
    with connect() as conn:
        if conn.execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone():
            raise HTTPException(409, "An account with this email already exists. Sign in instead.")
        cur = conn.execute(
            "INSERT INTO users (email, full_name, password_hash, created_at) VALUES (?, ?, ?, ?)",
            (email, name, hash_password(password), now_iso()),
        )
        return cur.lastrowid


def user_count() -> int:
    with connect() as conn:
        return conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]


# ---- login throttling -------------------------------------------------------
_FAIL_WINDOW = 15 * 60
_MAX_FAILS = 5
_failures: dict[str, list[float]] = {}
_fail_lock = threading.Lock()


def _recent(key: str) -> list[float]:
    cutoff = time.time() - _FAIL_WINDOW
    hits = [t for t in _failures.get(key, []) if t > cutoff]
    _failures[key] = hits
    return hits


def check_throttle(email: str, ip: str) -> None:
    with _fail_lock:
        if len(_recent("e:" + email)) >= _MAX_FAILS or len(_recent("ip:" + ip)) >= _MAX_FAILS * 4:
            raise HTTPException(429, "Too many failed sign-in attempts. Try again in 15 minutes.")


def record_failure(email: str, ip: str) -> None:
    with _fail_lock:
        for key in ("e:" + email, "ip:" + ip):
            _recent(key).append(time.time())


def clear_failures(email: str) -> None:
    with _fail_lock:
        _failures.pop("e:" + email, None)


def authenticate(email: str, password: str) -> int | None:
    email = normalize_email(email)
    with connect() as conn:
        row = conn.execute("SELECT id, password_hash FROM users WHERE email = ?", (email,)).fetchone()
    if row is None:
        verify_password(password or "", _DUMMY_HASH)
        return None
    return row["id"] if verify_password(password or "", row["password_hash"]) else None


# ---- sessions ---------------------------------------------------------------
def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_session(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    expires = datetime.now(timezone.utc) + timedelta(hours=SESSION_TTL_HOURS)
    with connect() as conn:
        conn.execute("DELETE FROM sessions WHERE expires_at < ?", (now_iso(),))
        conn.execute(
            "INSERT INTO sessions (token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
            (_hash_token(token), user_id, now_iso(), expires.replace(microsecond=0).isoformat()),
        )
    return token


def delete_session(token: str) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM sessions WHERE token_hash = ?", (_hash_token(token),))


def user_from_request(request: Request) -> dict | None:
    token = request.cookies.get(SESSION_COOKIE)
    if not token:
        return None
    with connect() as conn:
        row = conn.execute(
            """SELECT u.id, u.email, u.full_name FROM sessions s JOIN users u ON u.id = s.user_id
               WHERE s.token_hash = ? AND s.expires_at > ?""",
            (_hash_token(token), now_iso()),
        ).fetchone()
    return dict(row) if row else None


def require_user(request: Request) -> dict:
    """FastAPI dependency: the signed-in user, or 401."""
    user = user_from_request(request)
    if user is None:
        raise HTTPException(401, "Sign in required.")
    return user
