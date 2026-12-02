# -*- coding: utf-8 -*-
"""Приложение: SQLite база, HMAC псевдонимизация, роли, одит.

Правила:
  * ЕГН НЕ се пази в базата. Пази се HMAC-SHA256(таен ключ, ЕГН) като patient.token.
  * Паролите са PBKDF2-SHA256 със сол; сесиите са случайни токени в базата.
  * Одитът е append-only (SQLite тригери забраняват UPDATE/DELETE).
"""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import os
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone

APP_DIR = os.path.dirname(os.path.abspath(__file__))
KEY_PATH = os.path.join(APP_DIR, ".hmac_key")
DEFAULT_DB = os.path.join(APP_DIR, "app.db")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime | None = None) -> str:
    return (dt or utcnow()).astimezone(timezone.utc).isoformat()


def load_key() -> bytes:
    """Ключът за HMAC: env MEDICAL_HMAC_KEY, иначе app/.hmac_key (генерира се веднъж)."""
    env = os.environ.get("MEDICAL_HMAC_KEY")
    if env:
        return env.encode("utf-8")
    if os.path.exists(KEY_PATH):
        with open(KEY_PATH, "rb") as f:
            return f.read()
    key = secrets.token_bytes(32)
    os.makedirs(os.path.dirname(KEY_PATH), exist_ok=True)
    with open(KEY_PATH, "wb") as f:
        f.write(key)
    try:
        os.chmod(KEY_PATH, 0o600)
    except OSError:
        pass
    return key


def patient_token(egn: str, key: bytes | None = None) -> str:
    """Стабилен токен за търсене; ЕГН-то не се пази. Изисква 10 цифри."""
    digits = "".join(c for c in str(egn) if c.isdigit())
    if len(digits) != 10:
        raise ValueError("ЕГН трябва да е 10 цифри")
    return hmac.new(key or load_key(), digits.encode("ascii"), hashlib.sha256).hexdigest()


def mask_egn(egn: str | None) -> str:
    if not egn:
        return "----------"
    digits = "".join(c for c in str(egn) if c.isdigit())
    return "*" * max(0, len(digits) - 4) + digits[-4:]


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return f"{salt.hex()}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, hash_hex = stored.split("$", 1)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), 200_000)
        return hmac.compare_digest(dk.hex(), hash_hex)
    except Exception:
        return False


SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('admin', 'doctor')),
    display_name TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    token TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS patients (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    token TEXT UNIQUE NOT NULL,
    display_name TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS access (
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    patient_id INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    PRIMARY KEY (user_id, patient_id)
);

CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER REFERENCES patients(id) ON DELETE SET NULL,
    uploaded_by INTEGER NOT NULL REFERENCES users(id),
    original_name TEXT,
    stored_path TEXT NOT NULL,
    sha256 TEXT,
    status TEXT NOT NULL DEFAULT 'processing',
    ocr_text_redacted TEXT,
    fields_json TEXT,
    specialty TEXT,
    review INTEGER NOT NULL DEFAULT 1,
    quality_json TEXT,
    created_at TEXT NOT NULL,
    processed_at TEXT
);

CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    actor_id INTEGER REFERENCES users(id),
    action TEXT NOT NULL,
    patient_id INTEGER REFERENCES patients(id),
    document_id INTEGER REFERENCES documents(id),
    ip TEXT,
    detail TEXT
);

CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit
BEGIN SELECT RAISE(ABORT, 'audit is append-only'); END;

CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit
BEGIN SELECT RAISE(ABORT, 'audit is append-only'); END;

CREATE INDEX IF NOT EXISTS idx_documents_patient ON documents(patient_id);
CREATE INDEX IF NOT EXISTS idx_documents_uploader ON documents(uploaded_by);
CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit(ts);
"""


class Database:
    def __init__(self, path: str = DEFAULT_DB):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with contextlib.closing(self.conn()) as c:
            c.executescript(SCHEMA)
            cols = {r[1] for r in c.execute("PRAGMA table_info(documents)")}
            if "quality_json" not in cols:
                c.execute("ALTER TABLE documents ADD COLUMN quality_json TEXT")
            c.commit()

    def conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path, timeout=30)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys=ON")
        return c

    @contextlib.contextmanager
    def db(self):
        c = self.conn()
        try:
            yield c
            c.commit()
        except Exception:
            c.rollback()
            raise
        finally:
            c.close()

    # ---------------------------------------------------------------- users/sessions
    def create_user(self, username: str, password: str, role: str = "doctor", display_name: str = "") -> dict:
        with self.db() as c:
            c.execute("INSERT INTO users(username, password_hash, role, display_name, created_at) "
                      "VALUES(?,?,?,?,?) ON CONFLICT(username) DO NOTHING",
                      (username, hash_password(password), role, display_name, iso()))
        return dict(self.get_user_by_name(username))

    def get_user_by_name(self, username: str) -> sqlite3.Row | None:
        with self.db() as c:
            return c.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()

    def get_user(self, user_id: int) -> sqlite3.Row | None:
        with self.db() as c:
            return c.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()

    def create_session(self, user_id: int, hours: int = 8) -> str:
        token = secrets.token_urlsafe(32)
        now = utcnow()
        with self.db() as c:
            c.execute("DELETE FROM sessions WHERE expires_at < ?", (iso(now),))
            c.execute("INSERT INTO sessions(token, user_id, created_at, expires_at) VALUES(?,?,?,?)",
                      (token, user_id, iso(now), iso(now + timedelta(hours=hours))))
        return token

    def get_session(self, token: str) -> sqlite3.Row | None:
        if not token:
            return None
        with self.db() as c:
            row = c.execute("SELECT u.* FROM sessions s JOIN users u ON u.id=s.user_id "
                            "WHERE s.token=? AND s.expires_at > ?", (token, iso())).fetchone()
        return row

    def delete_session(self, token: str) -> None:
        with self.db() as c:
            c.execute("DELETE FROM sessions WHERE token=?", (token,))

    # ---------------------------------------------------------------- patients/access
    def get_patient_by_token(self, token: str) -> sqlite3.Row | None:
        with self.db() as c:
            return c.execute("SELECT * FROM patients WHERE token=?", (token,)).fetchone()

    def get_patient(self, patient_id: int) -> sqlite3.Row | None:
        with self.db() as c:
            return c.execute("SELECT * FROM patients WHERE id=?", (patient_id,)).fetchone()

    def get_or_create_patient(self, token: str, display_name: str = "") -> int:
        with self.db() as c:
            row = c.execute("SELECT id FROM patients WHERE token=?", (token,)).fetchone()
            if row:
                if display_name:
                    c.execute("UPDATE patients SET display_name=? WHERE id=? AND (display_name IS NULL OR display_name='')",
                              (display_name, row["id"]))
                return int(row["id"])
            cur = c.execute("INSERT INTO patients(token, display_name, created_at) VALUES(?,?,?)",
                            (token, display_name, iso()))
            return int(cur.lastrowid)

    def grant_access(self, user_id: int, patient_id: int) -> None:
        with self.db() as c:
            c.execute("INSERT OR IGNORE INTO access(user_id, patient_id) VALUES(?,?)", (user_id, patient_id))

    def can_access(self, user: sqlite3.Row, patient_id: int | None) -> bool:
        if user is None:
            return False
        if user["role"] == "admin":
            return True
        if patient_id is None:
            return False
        with self.db() as c:
            return c.execute("SELECT 1 FROM access WHERE user_id=? AND patient_id=?",
                             (user["id"], patient_id)).fetchone() is not None

    # ---------------------------------------------------------------- documents
    def create_document(self, uploaded_by: int, original_name: str, stored_path: str, sha256: str) -> int:
        with self.db() as c:
            cur = c.execute("INSERT INTO documents(patient_id, uploaded_by, original_name, stored_path, sha256, "
                            "status, review, created_at) VALUES(NULL,?,?,?,?,'processing',1,?)",
                            (uploaded_by, original_name, stored_path, sha256, iso()))
            return int(cur.lastrowid)

    def update_document(self, doc_id: int, **kw) -> None:
        allowed = {"patient_id", "status", "ocr_text_redacted", "fields_json", "specialty", "review",
                   "quality_json", "processed_at"}
        sets, vals = [], []
        for k, v in kw.items():
            if k not in allowed:
                raise ValueError(f"field not allowed: {k}")
            sets.append(f"{k}=?"); vals.append(v)
        if not sets:
            return
        vals.append(doc_id)
        with self.db() as c:
            c.execute(f"UPDATE documents SET {', '.join(sets)} WHERE id=?", vals)

    def get_document(self, doc_id: int) -> sqlite3.Row | None:
        with self.db() as c:
            return c.execute("SELECT d.*, p.display_name AS patient_name, u.username AS uploader "
                             "FROM documents d LEFT JOIN patients p ON p.id=d.patient_id "
                             "LEFT JOIN users u ON u.id=d.uploaded_by WHERE d.id=?", (doc_id,)).fetchone()

    def can_view(self, user: sqlite3.Row, doc: sqlite3.Row) -> bool:
        if user is None or doc is None:
            return False
        if user["role"] == "admin" or doc["uploaded_by"] == user["id"]:
            return True
        return self.can_access(user, doc["patient_id"])

    def list_documents(self, user: sqlite3.Row, limit: int = 100) -> list[sqlite3.Row]:
        with self.db() as c:
            if user["role"] == "admin":
                return c.execute("SELECT d.*, p.display_name AS patient_name FROM documents d "
                                 "LEFT JOIN patients p ON p.id=d.patient_id ORDER BY d.id DESC LIMIT ?",
                                 (limit,)).fetchall()
            return c.execute("SELECT d.*, p.display_name AS patient_name FROM documents d "
                             "LEFT JOIN patients p ON p.id=d.patient_id "
                             "WHERE d.uploaded_by=? OR d.patient_id IN "
                             "(SELECT patient_id FROM access WHERE user_id=?) "
                             "ORDER BY d.id DESC LIMIT ?",
                             (user["id"], user["id"], limit)).fetchall()

    def list_patient_documents(self, patient_id: int) -> list[sqlite3.Row]:
        with self.db() as c:
            return c.execute("SELECT d.*, p.display_name AS patient_name FROM documents d "
                             "LEFT JOIN patients p ON p.id=d.patient_id "
                             "WHERE d.patient_id=? ORDER BY d.id DESC", (patient_id,)).fetchall()

    def stats(self, user: sqlite3.Row) -> dict:
        if user["role"] == "admin":
            where, params = "1=1", ()
        else:
            where = "(d.uploaded_by=? OR d.patient_id IN (SELECT patient_id FROM access WHERE user_id=?))"
            params = (user["id"], user["id"])
        with self.db() as c:
            total = c.execute(f"SELECT COUNT(*) FROM documents d WHERE {where}", params).fetchone()[0]
            review = c.execute(f"SELECT COUNT(*) FROM documents d WHERE {where} AND d.review=1",
                               params).fetchone()[0]
            processing = c.execute(f"SELECT COUNT(*) FROM documents d WHERE {where} AND d.status='processing'",
                                   params).fetchone()[0]
            patients = c.execute(f"SELECT COUNT(DISTINCT d.patient_id) FROM documents d WHERE {where} "
                                 f"AND d.patient_id IS NOT NULL", params).fetchone()[0]
        return dict(total=int(total), review=int(review), processing=int(processing), patients=int(patients))

    # ---------------------------------------------------------------- audit
    def audit(self, actor_id: int | None, action: str, patient_id: int | None = None,
              document_id: int | None = None, ip: str = "", detail: str = "") -> None:
        with self.db() as c:
            c.execute("INSERT INTO audit(ts, actor_id, action, patient_id, document_id, ip, detail) "
                      "VALUES(?,?,?,?,?,?,?)", (iso(), actor_id, action, patient_id, document_id, ip, detail))

    def list_audit(self, limit: int = 200) -> list[sqlite3.Row]:
        with self.db() as c:
            return c.execute("SELECT a.*, u.username AS actor, p.display_name AS patient_name FROM audit a "
                             "LEFT JOIN users u ON u.id=a.actor_id LEFT JOIN patients p ON p.id=a.patient_id "
                             "ORDER BY a.id DESC LIMIT ?", (limit,)).fetchall()
