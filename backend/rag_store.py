"""다층 로컬 인덱스 어댑터 (rag_store.py).

BuildDB.py가 만든 인덱스(VECTORSTORE_DIR)를 열어 그래프·API에 제공한다.
인덱스가 없거나 현재 데이터 팩(해시·버전)과 다르면 기동 시 자동으로 빌드한다.
하드코딩된 시드 데이터는 쓰지 않는다 — 모든 용어·기준·근거는 data/pack의 표준 데이터 팩에서 온다.
"""

from __future__ import annotations

import csv
import os
import re
import sys
from typing import Any

from advisor_common import DATA_DIR, VECTORSTORE_DIR, log_line

ADVISOR_ROOT = os.environ.get("ADVISOR_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
if ADVISOR_ROOT not in sys.path:
    sys.path.insert(0, ADVISOR_ROOT)

from build_db.BuildDB import build_index, index_is_current  # noqa: E402
from build_db.local_index import LocalIndex  # noqa: E402
from build_db.presets import PRESET_NAMES  # noqa: E402
from build_db.term_matcher import judgment_label, normalize_term  # noqa: E402

PACK_DIR = os.environ.get("ADVISOR_PACK_DIR", os.path.join(DATA_DIR, "pack", "KISA_2025.2"))
FILTER_PRESETS = PRESET_NAMES
_CRIT_CHUNK_RE = re.compile(r"^CRIT-.+-v[\d.]+-(.+)$", re.IGNORECASE)

__all__ = ["AdvisorKnowledgeStore", "get_store", "normalize_term", "judgment_label", "tokenize_ko", "FILTER_PRESETS"]


def tokenize_ko(text: str) -> list[str]:
    """간단·결정론적 한글/영문 토큰화 (RAGAS 근사 지표 등 보조 용도)."""
    tokens = re.findall(r"[가-힣A-Za-z0-9]{2,}", text.lower())
    return list(dict.fromkeys(tokens))


class AdvisorKnowledgeStore:
    """Layer 1(용어·기준·근거·그림 HITL) + Layer 2/3(필터·하이브리드 검색) 통합 접근자."""

    def __init__(
        self,
        index_dir: str | None = None,
        pack_dir: str | None = None,
        auto_build: bool = True,
        embed_backend: str | None = None,
    ) -> None:
        self.index_dir = index_dir or VECTORSTORE_DIR
        self.pack_dir = pack_dir or PACK_DIR
        if auto_build and not index_is_current(self.index_dir, self.pack_dir):
            log_line(f"[rag_store] 인덱스가 없거나 팩과 달라 자동 빌드합니다 → {self.index_dir}")
            build_index(self.pack_dir, self.index_dir, embed_backend=embed_backend, log=log_line)
        self.index = LocalIndex(self.index_dir)

    # ------------------------------------------------------------ 버전 · manifest
    @property
    def bundle_version(self) -> str:
        return self.index.bundle_version

    @property
    def manifest(self) -> dict[str, Any]:
        data = dict(self.index.local_manifest())
        data["documents"] = self.index.run_documents()
        return data

    def runtime_info(self) -> dict[str, Any]:
        run = self.index.run
        return {
            "pack_id": run["pack_id"],
            "criteria_version": run["criteria_version"],
            "bundle_version": self.bundle_version,
            "embed_backend": run["embed_backend"],
            "embed_model": run["embed_model"],
            "vector_backend": run["vector_backend"],
            "tokenizer": run["tokenizer"],
            "dense_enabled": self.index.dense_enabled,
        }

    # ------------------------------------------------------------ Layer 1: 용어 사전 · 기준
    def lookup_terms(self, query: str) -> list[dict[str, Any]]:
        """질문에서 사전 용어를 찾는다 (정확·최장일치, include/exclude 모두 반환)."""
        return self.index.match_terms(query)

    def resolve_candidates(self, matched: list[dict[str, Any]]) -> dict[str, Any]:
        return self.index.resolve(matched)

    def get_criterion(self, criterion_id: str) -> dict[str, Any] | None:
        crit = self.index.criteria.get(criterion_id)
        return dict(crit) if crit else None

    def criterion_doc(self, criterion_id: str) -> dict[str, Any] | None:
        chunk_id = self.index.criteria_chunk_ids.get(criterion_id)
        rec = self.index.chunks.get(chunk_id) if chunk_id else None
        return self.index.chunk_doc(rec, score=1.0) if rec else None

    def evidence_doc(self, evd_code: str) -> dict[str, Any] | None:
        rec = self.index.chunks.get(evd_code)
        return self.index.chunk_doc(rec, score=0.9) if rec else None

    # ------------------------------------------------------------ Layer 1: 근거 원장 (GET /evidence/{code})
    def has_evidence(self, code: str) -> bool:
        return self.get_evidence(code) is not None

    def get_evidence(self, code: str) -> dict[str, Any] | None:
        key = code.strip()
        upper = key.upper()
        evidence_key = key if key in self.index.evidence else upper
        if evidence_key in self.index.evidence:
            item = dict(self.index.evidence[evidence_key])
            item["linked_criteria"] = sorted(
                cid for cid, c in self.index.criteria.items()
                if evidence_key in (c.get("evd_codes") or []) or evidence_key in (c.get("reference_evd_codes") or [])
            )
            return item
        fig = self.index.figures.get(key) or self.index.figures.get(upper)
        if fig:
            approved = fig.get("hitl_status") in ("approved", "corrected")
            return {
                "evd_code": fig["evd_code"],
                "doc_id": fig.get("doc_id"),
                "doc_type": "figure",
                "legal_status": fig.get("legal_status"),
                "page": fig.get("page"),
                "section": fig.get("section"),
                "title": f"[그림] {fig.get('section') or ''} p.{fig.get('page')}",
                "summary": fig.get("approved_caption") or fig.get("suggested_caption"),
                "trust_level": "human_verified" if approved else "pending_review",
                "hitl_status": fig.get("hitl_status"),
                "reviewer": fig.get("reviewer"),
                "source_thumbnail": fig.get("thumbnail_path"),
            }
        match = _CRIT_CHUNK_RE.match(key)
        crit = self.index.criteria.get(match.group(1).upper() if match else upper)
        if crit:
            return {
                "evd_code": crit["chunk_id"],
                "criterion_id": crit["criterion_id"],
                "doc_id": crit.get("doc_id"),
                "doc_type": "judgment_rule",
                "legal_status": None,
                "title": f"[자체 기준] {crit['criterion_id']} {crit.get('criterion_name')}",
                "summary": crit.get("condition") or crit.get("category"),
                "trust_level": "self_criteria",
                "hitl_status": crit.get("hitl_status"),
                "reviewer": crit.get("hitl_reviewer"),
                "version": crit.get("version"),
                "it_judgment": crit.get("it_judgment"),
                "is_judgment": crit.get("is_judgment"),
                "linked_evd_codes": crit.get("evd_codes") or [],
                "reference_evd_codes": crit.get("reference_evd_codes") or [],
            }
        return None

    def list_evidences(self) -> list[dict[str, Any]]:
        return [
            {k: e.get(k) for k in ("evd_code", "doc_id", "doc_type", "legal_status", "page", "title")}
            for e in self.index.evidence.values()
        ]

    # ------------------------------------------------------------ Layer 2/3: 필터 + 하이브리드 검색
    def search_chunks(self, queries: list[str], preset: str = "with_criteria", top_k: int = 5,
                      term_text: str | None = None) -> list[dict[str, Any]]:
        return self.index.search(queries, preset=preset, top_k=top_k, term_text=term_text)

    # ------------------------------------------------------------ S-05 그림 HITL 큐 & 증분 반영
    def list_figures(self) -> list[dict[str, Any]]:
        sources = {doc["doc_id"]: doc["file_name"] for doc in self.index.run_documents()}
        out = []
        for fig in self.index.figures.values():
            item = dict(fig)
            item["source_file"] = sources.get(fig["doc_id"])
            item["source_thumbnail"] = fig.get("thumbnail_path")
            out.append(item)
        return out

    def get_figure(self, evd_code: str) -> dict[str, Any] | None:
        fig = self.index.figures.get(evd_code)
        return dict(fig) if fig else None

    def upsert_figure_hitl(
        self,
        evd_code: str,
        caption: str,
        structure_summary: str,
        keywords: list[str],
        reviewer: str,
        action: str = "corrected",
    ) -> dict[str, Any]:
        """S-05 승인 결과를 SQLite·벡터·BM25에 증분 반영하고 로컬 번들 버전을 올린다(재시작 후에도 유지)."""
        result = self.index.upsert_figure(evd_code, caption, structure_summary, keywords, reviewer, action)
        log_line(f"[HITL 재색인] {evd_code} ({result['hitl_status']}) → bundle_version={result['bundle_version']}")
        return result

    # ------------------------------------------------------------ Tool Calling: 가상 전표 집계
    def calculate_synthetic_summary(self, keyword: str = "") -> dict[str, Any]:
        """가상 회계 샘플(파일 있으면 CSV, 없으면 내장 가상 시드)에서 결정론적으로 금액을 집계한다."""
        csv_path = os.path.join(DATA_DIR, "synthetic", "sample-ledger-synthetic.csv")
        rows: list[dict[str, Any]] = []
        source_name = "builtin-synthetic-ledger"

        if os.path.exists(csv_path):
            source_name = os.path.basename(csv_path)
            with open(csv_path, encoding="utf-8-sig", newline="") as f:
                rows = [dict(r) for r in csv.DictReader(f)]
        else:
            rows = [
                {"구분": "비용", "계정과목": "지급수수료", "적요": "통합보안관제 용역비", "부서": "정보보호팀", "금액": 240000000},
                {"구분": "비용", "계정과목": "통신비", "적요": "보안관제 전용회선 이용료", "부서": "정보보호팀", "금액": 30000000},
                {"구분": "자산(감가상각)", "계정과목": "소프트웨어", "적요": "방화벽·IPS 보안솔루션 상각비", "부서": "정보보호팀", "금액": 45000000},
                {"구분": "자산(감가상각)", "계정과목": "기계장치", "적요": "전산실 서버 장비 감가상각비", "부서": "IT운영팀", "금액": 120000000},
                {"구분": "비용", "계정과목": "교육훈련비", "적요": "정보보호 전문 교육훈련비", "부서": "정보보호팀", "금액": 11000000},
            ]

        total_amount = 0
        matched_items: list[dict[str, Any]] = []
        kw_low = keyword.strip().lower()

        for row in rows:
            row_text = " ".join(str(v) for v in row.values()).lower()
            if kw_low and kw_low not in row_text:
                continue
            amount = 0
            for col in ("금액", "amount", "취득가액", "발생금액", "차변금액"):
                raw_val = row.get(col)
                if raw_val is not None and str(raw_val).strip():
                    digits = re.sub(r"[^\d-]", "", str(raw_val))
                    if digits and digits != "-":
                        amount = int(digits)
                        break
            total_amount += amount
            matched_items.append({"row": row, "amount": amount})

        return {
            "file": source_name,
            "keyword": keyword,
            "matched_rows": len(matched_items),
            "total_amount": total_amount,
            "items": matched_items[:5],
        }


_store_singleton: AdvisorKnowledgeStore | None = None


def get_store() -> AdvisorKnowledgeStore:
    global _store_singleton
    if _store_singleton is None:
        _store_singleton = AdvisorKnowledgeStore()
    return _store_singleton
