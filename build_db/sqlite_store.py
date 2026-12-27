"""Layer 1 — SQLite 정형 DB (advisor_index.sqlite, 임베딩 제외).

용어 사전·판정기준 메타·근거 원장·청크 원문·그림 HITL 큐·빌드 이력·인덱스 상태를 담는다.
팩 원본은 건드리지 않고, 사람 검토(HITL) 결과는 이 DB에만 누적한다.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS terms_dict (
    term_key TEXT PRIMARY KEY,
    term TEXT NOT NULL,
    term_norm TEXT NOT NULL,
    polarity TEXT NOT NULL,
    grade INTEGER,
    status TEXT,
    criterion_id TEXT NOT NULL,
    criterion_name TEXT,
    category TEXT,
    it_judgment TEXT,
    is_judgment TEXT,
    source_doc TEXT,
    source_loc TEXT,
    version TEXT
);
CREATE INDEX IF NOT EXISTS idx_terms_norm ON terms_dict(term_norm);
CREATE INDEX IF NOT EXISTS idx_terms_criterion ON terms_dict(criterion_id);

CREATE TABLE IF NOT EXISTS criteria_meta (
    criterion_id TEXT PRIMARY KEY,
    chunk_id TEXT NOT NULL,
    version TEXT NOT NULL,
    data_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evidence_catalog (
    evd_code TEXT PRIMARY KEY,
    doc_id TEXT,
    doc_type TEXT,
    legal_status TEXT,
    data_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_evidence_type ON evidence_catalog(doc_type, legal_status);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT,
    doc_type TEXT NOT NULL,
    legal_status TEXT,
    evd_code TEXT,
    criterion_id TEXT,
    version TEXT,
    hitl_status TEXT,
    page INTEGER,
    source_label TEXT,
    text TEXT NOT NULL,
    meta_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_type ON chunks(doc_type, legal_status);

CREATE TABLE IF NOT EXISTS figure_hitl_queue (
    evd_code TEXT PRIMARY KEY,
    doc_id TEXT,
    legal_status TEXT,
    page INTEGER,
    section TEXT,
    figure_type TEXT,
    reason TEXT,
    suggested_caption TEXT,
    approved_caption TEXT,
    structure_summary TEXT,
    keywords_json TEXT,
    thumbnail_path TEXT,
    hitl_status TEXT,
    reviewer TEXT,
    reviewed_at TEXT
);

CREATE TABLE IF NOT EXISTS build_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    pack_id TEXT NOT NULL,
    criteria_version TEXT NOT NULL,
    chunks_sha256 TEXT NOT NULL,
    terms_sha256 TEXT NOT NULL,
    embed_backend TEXT NOT NULL,
    embed_model TEXT NOT NULL,
    embed_dim INTEGER NOT NULL,
    vector_backend TEXT NOT NULL,
    tokenizer TEXT NOT NULL,
    counts_json TEXT NOT NULL,
    built_at TEXT NOT NULL,
    bundle_version TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS index_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class IndexDB:
    """advisor_index.sqlite 접근 도우미. 연결은 작업마다 열고 반드시 닫는다(Windows 파일 잠금 예방)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ------------------------------------------------------------ 상태 값
    def get_state(self, key: str, default: str | None = None) -> str | None:
        with self.connect() as conn:
            row = conn.execute("SELECT value FROM index_state WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    def set_state(self, key: str, value: str, conn: sqlite3.Connection | None = None) -> None:
        sql = "INSERT INTO index_state(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value"
        if conn is not None:
            conn.execute(sql, (key, value))
            return
        with self.connect() as c:
            c.execute(sql, (key, value))

    def last_build(self) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM build_runs ORDER BY run_id DESC LIMIT 1").fetchone()
        if not row:
            return None
        data = dict(row)
        data["counts"] = json.loads(data.pop("counts_json"))
        return data

    # ------------------------------------------------------------ 일괄 읽기 (서버 기동 시 메모리 적재)
    def all_terms(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM terms_dict ORDER BY term_key")]

    def all_criteria(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT data_json FROM criteria_meta ORDER BY criterion_id").fetchall()
        return [json.loads(r["data_json"]) for r in rows]

    def all_evidence(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT data_json FROM evidence_catalog ORDER BY evd_code").fetchall()
        return [json.loads(r["data_json"]) for r in rows]

    def all_chunks(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM chunks ORDER BY chunk_id").fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["meta"] = json.loads(item.pop("meta_json"))
            out.append(item)
        return out

    def all_figures(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM figure_hitl_queue ORDER BY doc_id, page, evd_code").fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["keywords"] = json.loads(item.pop("keywords_json") or "[]")
            out.append(item)
        return out

    def counts(self) -> dict[str, int]:
        with self.connect() as conn:
            def one(sql: str) -> int:
                return int(conn.execute(sql).fetchone()[0])

            return {
                "terms": one("SELECT COUNT(*) FROM terms_dict"),
                "criteria": one("SELECT COUNT(*) FROM criteria_meta"),
                "evidence": one("SELECT COUNT(*) FROM evidence_catalog"),
                "chunks_total": one("SELECT COUNT(*) FROM chunks"),
                "chunks_criteria": one("SELECT COUNT(*) FROM chunks WHERE doc_type = 'judgment_rule'"),
                "chunks_figure": one("SELECT COUNT(*) FROM chunks WHERE doc_type = 'figure'"),
                "figure_queue": one("SELECT COUNT(*) FROM figure_hitl_queue"),
                "figure_approved": one(
                    "SELECT COUNT(*) FROM figure_hitl_queue WHERE hitl_status IN ('approved', 'corrected')"
                ),
            }
