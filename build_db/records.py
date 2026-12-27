"""팩 레코드 → 인덱스 청크 레코드 변환 규칙 (records.py).

청크 레코드 형식: {chunk_id, doc_id, doc_type, legal_status, evd_code, criterion_id, version,
                  hitl_status, page, source_label, text, meta}
- 기준 청크(judgment_rule): text 그대로, 절대 재분할하지 않음
- 원문 청크: chunk_id = evd_code (figure_placeholder는 승인 전까지 색인하지 않음)
- 그림 청크: 사람이 승인한 캡션만 색인
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

CRITERIA_SCALAR_FIELDS = (
    "doc_id", "doc_type", "legal_status", "criterion_id", "criterion_name", "version", "category",
    "it_judgment", "is_judgment", "default_it", "default_is", "invest_item", "target", "evidence_grade",
    "hitl_status", "hitl_reviewer", "guideline_year",
)
CRITERIA_LIST_FIELDS = ("evd_codes", "reference_evd_codes", "keywords", "exclude_keywords", "accounts")
SKIP_RAW_KINDS = ("figure_placeholder",)


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def doc_title(documents: list[dict[str, Any]], doc_id: str) -> str:
    for doc in documents:
        if doc.get("doc_id") == doc_id:
            return doc.get("title") or doc_id
    return doc_id


def source_label(rec: dict[str, Any], documents: list[dict[str, Any]]) -> str:
    doc_type = rec.get("doc_type")
    if doc_type == "judgment_rule":
        return f"[자체 기준] {rec.get('criterion_id')} {rec.get('criterion_name', '')} ({rec.get('version')})"
    title = doc_title(documents, rec.get("doc_id", ""))
    evd = rec.get("evd_code", "")
    page = rec.get("page")
    if doc_type == "figure":
        prefix = "[참고·그림 사람 검증]" if rec.get("legal_status") == "reference" else "[그림 사람 검증]"
        return f"{prefix} {title} p.{page} [{evd}]"
    if doc_type == "faq":
        match = re.search(r"Q0*(\d+)$", evd)
        qno = f" Q{match.group(1)}" if match else ""
        return f"{title}{qno} p.{page} [{evd}]"
    if rec.get("legal_status") == "reference":
        return f"[참고·실무교육] {title} p.{page} [{evd}]"
    return f"{title} p.{page} [{evd}]"


def criteria_record(crit: dict[str, Any], documents: list[dict[str, Any]]) -> dict[str, Any]:
    meta: dict[str, Any] = {k: crit.get(k) for k in CRITERIA_SCALAR_FIELDS}
    for key in CRITERIA_LIST_FIELDS:
        meta[key] = list(crit.get(key) or [])
    rec = {
        "chunk_id": crit["chunk_id"],
        "doc_id": crit.get("doc_id"),
        "doc_type": "judgment_rule",
        "legal_status": None,
        "evd_code": None,
        "criterion_id": crit["criterion_id"],
        "criterion_name": crit.get("criterion_name"),
        "version": crit.get("version"),
        "hitl_status": crit.get("hitl_status"),
        "page": None,
        "text": crit["text"],
        "meta": meta,
    }
    rec["source_label"] = source_label(rec, documents)
    return rec


def raw_record(chunk: dict[str, Any], documents: list[dict[str, Any]]) -> dict[str, Any] | None:
    if chunk.get("chunk_kind") in SKIP_RAW_KINDS:
        return None
    meta = {
        k: chunk.get(k)
        for k in ("doc_id", "doc_type", "legal_status", "guideline_year", "page", "printed_page", "section",
                  "chunk_kind", "hitl_status", "evd_code")
    }
    rec = {
        "chunk_id": chunk["evd_code"],
        "doc_id": chunk.get("doc_id"),
        "doc_type": chunk.get("doc_type"),
        "legal_status": chunk.get("legal_status"),
        "evd_code": chunk["evd_code"],
        "criterion_id": None,
        "version": None,
        "hitl_status": chunk.get("hitl_status"),
        "page": chunk.get("page"),
        "text": chunk["text"],
        "meta": meta,
    }
    rec["source_label"] = source_label(rec, documents)
    return rec


def figure_record(fig: dict[str, Any], text: str, documents: list[dict[str, Any]]) -> dict[str, Any]:
    meta = {
        "doc_id": fig.get("doc_id"),
        "doc_type": "figure",
        "legal_status": fig.get("legal_status"),
        "page": fig.get("page"),
        "section": fig.get("section"),
        "figure_type": fig.get("figure_type"),
        "hitl_status": fig.get("hitl_status"),
        "evd_code": fig["evd_code"],
        "reviewer": fig.get("reviewer"),
    }
    rec = {
        "chunk_id": fig["evd_code"],
        "doc_id": fig.get("doc_id"),
        "doc_type": "figure",
        "legal_status": fig.get("legal_status"),
        "evd_code": fig["evd_code"],
        "criterion_id": None,
        "version": None,
        "hitl_status": fig.get("hitl_status"),
        "page": fig.get("page"),
        "text": text,
        "meta": meta,
    }
    rec["source_label"] = source_label(rec, documents)
    return rec


def vector_meta(rec: dict[str, Any]) -> dict[str, Any]:
    meta = dict(rec.get("meta") or {})
    for key in ("doc_id", "doc_type", "legal_status", "evd_code", "criterion_id", "version", "hitl_status", "page"):
        meta[key] = rec.get(key)
    meta["text_sha"] = text_sha(rec["text"])
    return meta


def bm25_text(rec: dict[str, Any]) -> str:
    """BM25 색인 본문: 기준 청크는 text + keywords(약어·하위품목 보강)."""
    if rec.get("doc_type") == "judgment_rule":
        keywords = (rec.get("meta") or {}).get("keywords") or []
        return rec["text"] + "\n" + " ".join(keywords)
    return rec["text"]
