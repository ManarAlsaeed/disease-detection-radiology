"""User accounts for the public demo.

When DATABASE_URL is configured, users and phone tokens live in Supabase PostgreSQL,
so they survive Streamlit Community Cloud restarts and sleeps. On a developer laptop
without DATABASE_URL, the existing SQLite fallback keeps local tests and workflows
working. Passwords are stored only as salted PBKDF2-SHA256 hashes.
"""
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timedelta

import db

AUTH_ENABLED = os.environ.get("XRAY_AUTH", "0") == "1"

USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,30}$")
MIN_PASSWORD = 8
HASH_ROUNDS = 200_000
TOKEN_HOURS = 12
MAX_CASES_PER_USER = 100


class AuthError(ValueError):
    """Message can be shown to the user as is."""


def _database_url():
    """Read the secret without requiring it to be present in local development."""
    value = os.environ.get("DATABASE_URL")
    if value:
        return value
    try:
        import streamlit as st
        return st.secrets.get("DATABASE_URL")
    except Exception:
        return None


@contextmanager
def _pg_conn():
    """Open a short-lived, SSL PostgreSQL connection to Supabase."""
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ImportError as exc:
        raise RuntimeError(
            "PostgreSQL support is missing. Add psycopg[binary] to app/requirements.txt."
        ) from exc
    url = _database_url()
    if not url:
        raise RuntimeError(
            "DATABASE_URL is missing. Add it under Streamlit Cloud → App settings → Secrets."
        )
    conn = psycopg.connect(url, sslmode="require", row_factory=dict_row)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def _sqlite_conn():
    c = sqlite3.connect(db.DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def _use_postgres():
    return bool(_database_url())


def init_auth():
    """Create/verify account tables in Supabase, or SQLite for local development."""
    if _use_postgres():
        with _pg_conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS public.users (
                username text PRIMARY KEY,
                password_salt text NOT NULL,
                password_hash text NOT NULL,
                created_at timestamptz NOT NULL DEFAULT now()
            )""")
            c.execute("""CREATE TABLE IF NOT EXISTS public.tokens (
                token text PRIMARY KEY,
                username text NOT NULL REFERENCES public.users(username) ON DELETE CASCADE,
                expires_at timestamptz NOT NULL
            )""")
        return

    # Never silently fall back to ephemeral SQLite on the hosted public demo.
    if os.environ.get("XRAY_AUTH", "0") == "1":
        raise RuntimeError(
            "XRAY_AUTH is enabled but DATABASE_URL is missing. Configure the Supabase "
            "connection string in Streamlit Cloud → App settings → Secrets."
        )
    db.init_db()
    with closing(_sqlite_conn()) as c, c:
        c.execute("""CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY COLLATE NOCASE,
            salt TEXT, pw_hash TEXT, created_at TEXT)""")
        c.execute("""CREATE TABLE IF NOT EXISTS tokens (
            token TEXT PRIMARY KEY, username TEXT, expires_at TEXT)""")


def _hash(password, salt):
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode(), bytes.fromhex(salt), HASH_ROUNDS
    ).hex()


def create_user(username, password):
    """Sign up. Returns the username. Raises AuthError with a readable message."""
    username = (username or "").strip()
    if not USERNAME_RE.match(username):
        raise AuthError("Username: 3-30 characters, only letters, numbers, _ . -")
    if len(password or "") < MIN_PASSWORD:
        raise AuthError(f"Password must be at least {MIN_PASSWORD} characters.")

    # Canonical lowercase usernames make account names case-insensitive on both backends.
    username = username.lower()
    salt = secrets.token_hex(16)
    pw_hash = _hash(password, salt)
    try:
        if _use_postgres():
            with _pg_conn() as c:
                c.execute(
                    """INSERT INTO public.users
                       (username, password_salt, password_hash)
                       VALUES (%s, %s, %s)""",
                    (username, salt, pw_hash),
                )
        else:
            with closing(_sqlite_conn()) as c, c:
                c.execute("INSERT INTO users VALUES (?,?,?,?)",
                          (username, salt, pw_hash, db.now_iso()))
    except Exception as exc:
        # Translate only duplicate-key errors; surface connectivity/schema errors clearly.
        if _use_postgres():
            try:
                from psycopg.errors import UniqueViolation
                if isinstance(exc, UniqueViolation):
                    raise AuthError("This username is taken. Please choose another one.") from exc
            except ImportError:
                pass
        elif isinstance(exc, sqlite3.IntegrityError):
            raise AuthError("This username is taken. Please choose another one.") from exc
        raise
    return username


def check_login(username, password):
    """Returns the stored username if the password is right, otherwise None."""
    username = (username or "").strip().lower()
    if _use_postgres():
        with _pg_conn() as c:
            row = c.execute(
                """SELECT username, password_salt, password_hash
                   FROM public.users WHERE username = %s""",
                (username,),
            ).fetchone()
        if row is None:
            _hash(password or "", secrets.token_hex(16))
            return None
        ok = hmac.compare_digest(
            _hash(password or "", row["password_salt"]), row["password_hash"]
        )
        return row["username"] if ok else None

    with closing(_sqlite_conn()) as c:
        row = c.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
    if row is None:
        _hash(password or "", secrets.token_hex(16))
        return None
    ok = hmac.compare_digest(_hash(password or "", row["salt"]), row["pw_hash"])
    return row["username"] if ok else None


def new_token(username, hours=TOKEN_HOURS):
    """Random token for the phone page / API (valid for some hours)."""
    token = secrets.token_urlsafe(24)
    expires = datetime.now().astimezone() + timedelta(hours=hours)
    if _use_postgres():
        with _pg_conn() as c:
            c.execute("DELETE FROM public.tokens WHERE expires_at < now()")
            c.execute(
                "INSERT INTO public.tokens (token, username, expires_at) VALUES (%s, %s, %s)",
                (token, username, expires),
            )
    else:
        with closing(_sqlite_conn()) as c, c:
            c.execute("DELETE FROM tokens WHERE expires_at < ?", (db.now_iso(),))
            c.execute("INSERT INTO tokens VALUES (?,?,?)",
                      (token, username, expires.isoformat(timespec="seconds")))
    return token


def user_for_token(token):
    """Username of a valid token, otherwise None."""
    if not token:
        return None
    if _use_postgres():
        with _pg_conn() as c:
            row = c.execute(
                """SELECT username FROM public.tokens
                   WHERE token = %s AND expires_at > now()""",
                (token,),
            ).fetchone()
        return row["username"] if row else None

    with closing(_sqlite_conn()) as c:
        row = c.execute("SELECT username, expires_at FROM tokens WHERE token=?",
                        (token,)).fetchone()
    if row is None or datetime.fromisoformat(row["expires_at"]) < datetime.now().astimezone():
        return None
    return row["username"]


def check_quota(owner):
    """Raise AuthError if this user already has too many cases (online demo only)."""
    if owner is not None and db.count_cases(owner) >= MAX_CASES_PER_USER:
        raise AuthError(
            f"Demo limit: {MAX_CASES_PER_USER} cases per account. Please remove some cases first."
        )
