"""로컬 SQLite 인증(admin/user) · 질문 통계(question_logs) · HITL 이력 저장소 (auth_stats_db.py)

외부 IdP 연동 없이 100% 로컬 SQLite + PBKDF2-SHA256 해시 + HMAC-SHA256 서명 토큰으로 동작한다.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from advisor_common import SQLITE_PATH

AUTH_SECRET = os.environ.get("ADVISOR_AUTH_SECRET", "change-this-local-secret-key")
TOKEN_TTL_SECONDS = 60 * 60 * 12  # 12시간


def _hash_password(password: str, salt: str | None = None) -> str:
    salt_val = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_val.encode("utf-8"), 120_000)
    return f"pbkdf2_sha256${salt_val}${dk.hex()}"


def _verify_password(password: str, stored: str) -> bool:
    parts = stored.split("$")
    if len(parts) != 3 or parts[0] != "pbkdf2_sha256":
        return False
    expected = _hash_password(password, salt=parts[1])
    return hmac.compare_digest(expected, stored)


def create_access_token(username: str, role: str) -> str:
    header = base64.urlsafe_b64encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode()).decode().rstrip("=")
    payload_obj = {
        "sub": username,
        "role": role,
        "iat": int(time.time()),
        "exp": int(time.time()) + TOKEN_TTL_SECONDS,
    }
    payload = base64.urlsafe_b64encode(json.dumps(payload_obj).encode()).decode().rstrip("=")
    signing_input = f"{header}.{payload}".encode("utf-8")
    sig = base64.urlsafe_b64encode(hmac.new(AUTH_SECRET.encode("utf-8"), signing_input, hashlib.sha256).digest()).decode().rstrip("=")
    return f"{header}.{payload}.{sig}"


def verify_access_token(token: str) -> dict[str, Any] | None:
    try:
        header, payload, sig = token.split(".")
        signing_input = f"{header}.{payload}".encode("utf-8")
        expected = base64.urlsafe_b64encode(hmac.new(AUTH_SECRET.encode("utf-8"), signing_input, hashlib.sha256).digest()).decode().rstrip("=")
        if not hmac.compare_digest(sig, expected):
            return None
        padded = payload + "=" * (-len(payload) % 4)
        data = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
        if int(data.get("exp", 0)) < int(time.time()):
            return None
        return data
    except Exception:
        return None


class LocalAdvisorDB:
    """SQLite 기반 로컬 계정·질문 통계·HITL 감사 이력 관리자."""

    def __init__(self, db_path: str | None = None) -> None:
        self.db_path = db_path or SQLITE_PATH
        parent = os.path.dirname(self.db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._init_schema()
        self._seed_default_users()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('admin', 'user')),
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS question_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    username TEXT NOT NULL,
                    role TEXT NOT NULL,
                    question TEXT NOT NULL,
                    input_type TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    judgment TEXT NOT NULL,
                    is_hold INTEGER NOT NULL DEFAULT 0,
                    is_retry INTEGER NOT NULL DEFAULT 0,
                    used_suggestion INTEGER NOT NULL DEFAULT 0,
                    faithfulness REAL,
                    answer_relevancy REAL,
                    context_precision REAL,
                    seconds REAL NOT NULL DEFAULT 0.0
                );
                CREATE TABLE IF NOT EXISTS figure_hitl_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    evd_code TEXT NOT NULL,
                    reviewer TEXT NOT NULL,
                    action TEXT NOT NULL,
                    before_caption TEXT,
                    after_caption TEXT,
                    bundle_version TEXT NOT NULL
                );
                """
            )

    def _seed_default_users(self) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        defaults = [
            ("admin", os.environ.get("ADVISOR_DEFAULT_ADMIN_PW", "admin1234!"), "admin"),
            ("user", os.environ.get("ADVISOR_DEFAULT_USER_PW", "user1234!"), "user"),
        ]
        with self._connect() as conn:
            for username, raw_pw, role in defaults:
                exists = conn.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone()
                if not exists:
                    conn.execute(
                        "INSERT INTO users(username, password_hash, role, created_at) VALUES (?, ?, ?, ?)",
                        (username, _hash_password(raw_pw), role, now_iso),
                    )

    def authenticate(self, username: str, password: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT username, password_hash, role FROM users WHERE username = ?", (username,)).fetchone()
        if not row or not _verify_password(password, row["password_hash"]):
            return None
        return {
            "username": row["username"],
            "role": row["role"],
            "access_token": create_access_token(row["username"], row["role"]),
            "token_type": "bearer",
        }

    def log_question(
        self,
        username: str,
        role: str,
        question: str,
        input_type: str,
        intent: str,
        judgment: str,
        seconds: float,
        is_retry: bool = False,
        used_suggestion: bool = False,
        ragas_scores: dict[str, float] | None = None,
    ) -> int:
        now_iso = datetime.now(timezone.utc).isoformat()
        is_hold = 1 if judgment in ("GREY", "UNK") else 0
        scores = ragas_scores or {}
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO question_logs(
                    created_at, username, role, question, input_type, intent, judgment,
                    is_hold, is_retry, used_suggestion,
                    faithfulness, answer_relevancy, context_precision, seconds
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_iso,
                    username,
                    role,
                    question,
                    input_type,
                    intent,
                    judgment,
                    is_hold,
                    1 if is_retry else 0,
                    1 if used_suggestion else 0,
                    scores.get("faithfulness"),
                    scores.get("answer_relevancy"),
                    scores.get("context_precision"),
                    round(float(seconds), 2),
                ),
            )
            return int(cur.lastrowid)

    def log_figure_hitl(
        self,
        evd_code: str,
        reviewer: str,
        action: str,
        before_caption: str,
        after_caption: str,
        bundle_version: str,
    ) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO figure_hitl_logs(
                    created_at, evd_code, reviewer, action, before_caption, after_caption, bundle_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (now_iso, evd_code, reviewer, action, before_caption, after_caption, bundle_version),
            )

    def get_question_stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) AS cnt FROM question_logs").fetchone()["cnt"]
            by_intent = conn.execute(
                """
                SELECT intent,
                       COUNT(*) AS count,
                       ROUND(AVG(is_hold) * 100.0, 1) AS hold_rate,
                       ROUND(AVG(is_retry) * 100.0, 1) AS retry_rate,
                       ROUND(AVG(seconds), 2) AS avg_seconds,
                       ROUND(AVG(COALESCE(answer_relevancy, 0.8)), 3) AS avg_relevancy
                FROM question_logs
                GROUP BY intent
                ORDER BY hold_rate DESC, retry_rate DESC, count DESC
                """
            ).fetchall()
            by_input_type = conn.execute(
                """
                SELECT input_type, COUNT(*) AS count
                FROM question_logs
                GROUP BY input_type
                ORDER BY count DESC
                """
            ).fetchall()
            by_role = conn.execute(
                """
                SELECT role, COUNT(*) AS count, ROUND(AVG(is_hold) * 100.0, 1) AS hold_rate
                FROM question_logs
                GROUP BY role
                """
            ).fetchall()

        return {
            "total_questions": total,
            "by_intent": [dict(r) for r in by_intent],
            "by_input_type": [dict(r) for r in by_input_type],
            "by_role": [dict(r) for r in by_role],
        }


_db_singleton: LocalAdvisorDB | None = None


def get_db() -> LocalAdvisorDB:
    global _db_singleton
    if _db_singleton is None:
        _db_singleton = LocalAdvisorDB()
    return _db_singleton
