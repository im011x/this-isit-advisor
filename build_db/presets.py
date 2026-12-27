"""강제 Metadata Filter 프리셋 3종 (검색 계층 공통 규칙).

- official_only : 공식 근거만 (guideline·faq, legal_status=current). 자체 기준·참고자료 0건 보장
- with_criteria : 공식 근거 + 자체 기준(judgment_rule) + 사람 검증 완료 그림
- with_reference: with_criteria + 실무교육 참고자료(legal_status=reference, '참고' 배지 강제)
"""

from __future__ import annotations

from typing import Any

PRESET_NAMES = ("official_only", "with_criteria", "with_reference")
DEFAULT_PRESET = "with_criteria"
OFFICIAL_DOC_TYPES = ("guideline", "faq")
APPROVED_HITL = ("approved", "corrected")


def normalize_preset(preset: str | None) -> str:
    return preset if preset in PRESET_NAMES else DEFAULT_PRESET


def matches_preset(meta: dict[str, Any], preset: str | None) -> bool:
    """청크 메타데이터가 프리셋 조건을 만족하는지 판단한다 (numpy·BM25 경로 공통)."""
    preset = normalize_preset(preset)
    doc_type = meta.get("doc_type") or ""
    legal_status = meta.get("legal_status") or ""
    hitl_status = meta.get("hitl_status") or ""

    official = legal_status == "current" and doc_type in OFFICIAL_DOC_TYPES
    if preset == "official_only":
        return official

    criteria = doc_type == "judgment_rule"
    approved_figure = doc_type == "figure" and hitl_status in APPROVED_HITL and legal_status == "current"
    if preset == "with_criteria":
        return official or criteria or approved_figure

    reference = legal_status == "reference" and (
        doc_type == "training" or (doc_type == "figure" and hitl_status in APPROVED_HITL)
    )
    return official or criteria or approved_figure or reference


def chroma_where(preset: str | None) -> dict[str, Any]:
    """ChromaDB where 조건으로 같은 프리셋을 표현한다."""
    preset = normalize_preset(preset)
    official = {"$and": [{"legal_status": "current"}, {"doc_type": {"$in": list(OFFICIAL_DOC_TYPES)}}]}
    if preset == "official_only":
        return official

    approved_figure = {
        "$and": [
            {"doc_type": "figure"},
            {"hitl_status": {"$in": list(APPROVED_HITL)}},
            {"legal_status": "current"},
        ]
    }
    criteria = {"doc_type": "judgment_rule"}
    if preset == "with_criteria":
        return {"$or": [official, criteria, approved_figure]}

    reference = {"$and": [{"legal_status": "reference"}, {"doc_type": {"$in": ["training", "figure"]}}]}
    return {"$or": [official, criteria, approved_figure, reference]}
