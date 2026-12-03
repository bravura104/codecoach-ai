"""User accounts: registration, sign-in and cookie sessions (stdlib only).

- Passwords: scrypt with a per-user random salt.
- Sessions: random 256-bit token in an HttpOnly cookie; only its SHA-256 is stored.
- Storage: SQLite file (`CODECOACH_DB`, default data/users.db).
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import threading
import time
from contextlib import closing

DB_PATH = os.environ.get("CODECOACH_DB", "data/users.db")
SESSION_TTL_SECONDS = 7 * 24 * 3600
COOKIE_NAME = "codecoach_session"
MAX_FAILED_ATTEMPTS = 5
LOCKOUT_SECONDS = 300

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_failed: dict[str, tuple[int, float]] = {}
_failed_lock = threading.Lock()


class AuthError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message = message
        self.status = status


def _connect() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with closing(_connect()) as conn, conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                expires_at REAL NOT NULL
            );
            """
        )


def _hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${digest.hex()}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        _, salt_hex, digest_hex = stored.split("$")
    except ValueError:
        return False
    candidate = _hash_password(password, bytes.fromhex(salt_hex)).split("$")[2]
    return hmac.compare_digest(candidate, digest_hex)


def _normalize_email(email: str) -> str:
    return email.strip().lower()


def register(email: str, password: str, name: str) -> dict:
    email, name = _normalize_email(email), name.strip()
    if not _EMAIL_RE.match(email) or len(email) > 254:
        raise AuthError("Please enter a valid email address.")
    if not 1 <= len(name) <= 80:
        raise AuthError("Name must be 1-80 characters.")
    if len(password) < 8:
        raise AuthError("Password must be at least 8 characters.")
    if len(password) > 256:
        raise AuthError("Password is too long.")
    try:
        with closing(_connect()) as conn, conn:
            cur = conn.execute(
                "INSERT INTO users (email, name, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (email, name, _hash_password(password), time.time()),
            )
            user_id = cur.lastrowid
    except sqlite3.IntegrityError:
        raise AuthError("An account with this email already exists.", 409)
    return {"id": user_id, "email": email, "name": name}


def _check_lockout(email: str) -> None:
    with _failed_lock:
        count, last = _failed.get(email, (0, 0.0))
        if count >= MAX_FAILED_ATTEMPTS:
            if time.time() - last < LOCKOUT_SECONDS:
                raise AuthError("Too many failed attempts. Try again in a few minutes.", 429)
            _failed.pop(email, None)


def _record_failure(email: str) -> None:
    with _failed_lock:
        count, _ = _failed.get(email, (0, 0.0))
        _failed[email] = (count + 1, time.time())


def authenticate(email: str, password: str) -> dict:
    email = _normalize_email(email)
    _check_lockout(email)
    with closing(_connect()) as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    # Always hash so response time doesn't reveal whether the email exists.
    stored = row["password_hash"] if row else _hash_password("dummy-password")
    ok = _verify_password(password[:256], stored) and row is not None
    if not ok:
        _record_failure(email)
        raise AuthError("Invalid email or password.", 401)
    with _failed_lock:
        _failed.pop(email, None)
    return {"id": row["id"], "email": row["email"], "name": row["name"]}


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_session(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    with closing(_connect()) as conn, conn:
        conn.execute("DELETE FROM sessions WHERE expires_at < ?", (time.time(),))
        conn.execute(
            "INSERT INTO sessions (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
            (_token_hash(token), user_id, time.time() + SESSION_TTL_SECONDS),
        )
    return token


def user_for_token(token: str | None) -> dict | None:
    if not token:
        return None
    with closing(_connect()) as conn:
        row = conn.execute(
            "SELECT u.id, u.email, u.name FROM sessions s JOIN users u ON u.id = s.user_id "
            "WHERE s.token_hash = ? AND s.expires_at > ?",
            (_token_hash(token), time.time()),
        ).fetchone()
    return dict(row) if row else None


def delete_session(token: str | None) -> None:
    if not token:
        return
    with closing(_connect()) as conn, conn:
        conn.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))
