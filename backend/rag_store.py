"""다층 로컬 인덱스 어댑터 (rag_store.py)

build_db 모듈이 본격 구축되기 전에도 MVP가 즉시 동작하도록 공개 가이드라인·FAQ·자체 기준
시드 데이터로 Layer 1(정형 용어사전·근거원장·그림 HITL 큐) + Layer 2/3(Metadata Filter·Hybrid 검색)
인터페이스를 제공한다. 추후 build_db가 생성한 vectorstore/가 존재하면 동일 인터페이스로 연결된다.
"""

from __future__ import annotations

import csv
import os
import re
from datetime import datetime, timezone
from typing import Any

from advisor_common import DATA_DIR, log_line

# 강제 Metadata Filter 프리셋 3종
FILTER_PRESETS: dict[str, dict[str, Any]] = {
    "official_only": {
        "doc_types": {"guideline", "faq", "notice"},
        "legal_statuses": {"current"},
        "allow_figure_approved": False,
    },
    "with_criteria": {
        "doc_types": {"guideline", "faq", "notice", "judgment_rule", "figure"},
        "legal_statuses": {"current", None, ""},
        "allow_figure_approved": True,
    },
    "with_reference": {
        "doc_types": {"guideline", "faq", "notice", "judgment_rule", "figure", "training"},
        "legal_statuses": {"current", "reference", None, ""},
        "allow_figure_approved": True,
    },
}


def normalize_term(text: str) -> str:
    return re.sub(r"\s+", "", text.strip().lower())


def tokenize_ko(text: str) -> list[str]:
    """간단·결정론적 한글/영문 토큰화 (kiwipiepy 미설치 CI 환경 호환)."""
    tokens = re.findall(r"[가-힣A-Za-z0-9]{2,}", text.lower())
    return list(dict.fromkeys(tokens))


class AdvisorKnowledgeStore:
    """Layer 1(용어·근거·그림 HITL) + Layer 2/3(필터·하이브리드 검색) 통합 저장소."""

    def __init__(self) -> None:
        self.bundle_version = "v1.0-mvp-seed"
        self.manifest: dict[str, Any] = {
            "pack_id": "KISA_2025.2",
            "bundle_version": self.bundle_version,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "documents": [
                {"doc_id": "guideline-2025", "doc_type": "guideline", "legal_status": "current", "year": 2025},
                {"doc_id": "faq-2025", "doc_type": "faq", "legal_status": "current", "year": 2025},
                {"doc_id": "criteria-v1.0", "doc_type": "judgment_rule", "legal_status": None, "year": 2025},
            ],
        }
        self._terms: list[dict[str, Any]] = []
        self._evidences: dict[str, dict[str, Any]] = {}
        self._chunks: list[dict[str, Any]] = []
        self._figures: dict[str, dict[str, Any]] = {}
        self._seed_public_corpus()

    def _seed_public_corpus(self) -> None:
        """캡스톤 시연 및 단위 테스트용 공개 KISA 가이드라인·FAQ·자체 기준 시드를 적재한다."""
        self._terms = [
            {
                "term_key": "IS-02-007|include|CCTV",
                "term": "CCTV",
                "term_norm": "cctv",
                "polarity": "include",
                "grade": 1,
                "criterion_id": "IS-02-007",
                "criterion_name": "물리적 보안 설비(CCTV·출입통제)",
                "it_judgment": "Y",
                "is_judgment": "P",
                "default_it": "Y",
                "default_is": "N",
                "condition": "정보보호 자산 보호 목적 증빙 가능 시 IS 인정, 미증빙 시 IT만 인정(영상촬영·일반 방범 제외)",
                "evd_codes": ["EVD-GDL-2025-p059-01", "EVD-GDL-2025-p060-01"],
                "com_code": "COM-00041",
            },
            {
                "term_key": "IT-02-012|include|에어컨",
                "term": "에어컨",
                "term_norm": "에어컨",
                "polarity": "include",
                "grade": 1,
                "criterion_id": "IT-02-012",
                "criterion_name": "전산실 항온항습기·냉방설비(조건부)",
                "it_judgment": "P",
                "is_judgment": "N",
                "default_it": "N",
                "default_is": "N",
                "condition": "서버실·전산실 전용 항온항습·냉방설비로 증빙 시 IT 검토, 일반 사무실·복리후생용은 불인정(NOT)",
                "evd_codes": ["EVD-GDL-2025-p059-01", "EVD-GDL-2025-p090-01"],
                "com_code": "COM-00018",
            },
            {
                "term_key": "IS-08-001|include|보안관제 전용회선",
                "term": "보안관제 전용회선",
                "term_norm": "보안관제전용회선",
                "polarity": "include",
                "grade": 1,
                "criterion_id": "IS-08-001",
                "criterion_name": "정보보호 관련 통신회선 이용료",
                "it_judgment": "Y",
                "is_judgment": "Y",
                "default_it": "Y",
                "default_is": "Y",
                "condition": "보안관제·침해대응 전용 회선으로 목적이 분리된 경우 IS 인정",
                "evd_codes": ["EVD-GDL-2025-p060-01", "EVD-FAQ-2025-Q042"],
                "com_code": "COM-00052",
            },
            {
                "term_key": "IT-08-001|include|인터넷회선비",
                "term": "인터넷회선비",
                "term_norm": "인터넷회선비",
                "polarity": "include",
                "grade": 1,
                "criterion_id": "IT-08-001",
                "criterion_name": "정보기술 통신회선 이용료",
                "it_judgment": "Y",
                "is_judgment": "N",
                "default_it": "Y",
                "default_is": "N",
                "condition": "일반 업무용 인터넷·전용회선은 IT 투자액에 포함(IS 제외)",
                "evd_codes": ["EVD-GDL-2025-p059-01"],
                "com_code": "COM-00053",
            },
            {
                "term_key": "EX-009|exclude|스마트냉장고",
                "term": "스마트냉장고",
                "term_norm": "스마트냉장고",
                "polarity": "exclude",
                "grade": 2,
                "criterion_id": "EX-009",
                "criterion_name": "생활가전·복리후생 설비(공시 제외)",
                "it_judgment": "N",
                "is_judgment": "N",
                "default_it": "N",
                "default_is": "N",
                "condition": "구내식당·휴게실 등 복리후생 목적 생활가전은 스마트 기능이 있어도 IT/IS 불인정",
                "evd_codes": ["EVD-GDL-2025-p059-01"],
                "com_code": "COM-00077",
            },
            {
                "term_key": "IS-07-001|include|정보보호 교육훈련비",
                "term": "정보보호 교육훈련비",
                "term_norm": "정보보호교육훈련비",
                "polarity": "include",
                "grade": 1,
                "criterion_id": "IS-07-001",
                "criterion_name": "정보보호 교육·훈련비",
                "it_judgment": "Y",
                "is_judgment": "Y",
                "default_it": "Y",
                "default_is": "Y",
                "condition": "정보보호 전문교육·보안 인식제고 교육은 IS 인정, 일반 직무·어학·법정의무(성희롱 등) 교육은 제외",
                "evd_codes": ["EVD-GDL-2025-p060-01", "EVD-FAQ-2025-Q068"],
                "com_code": "COM-00064",
            },
            {
                "term_key": "EX-017|include|AEO",
                "term": "AEO",
                "term_norm": "aeo",
                "polarity": "include",
                "grade": 1,
                "criterion_id": "EX-017",
                "criterion_name": "IT·IS와 무관한 인증(환경·안전·AEO 등)",
                "it_judgment": "N",
                "is_judgment": "N",
                "default_it": "N",
                "default_is": "N",
                "condition": "정보보호 인증(ISMS-P, ISO27001 등) 외 수출입안전관리(AEO)·환경·품질 인증은 공시 제외",
                "evd_codes": ["EVD-FAQ-2025-Q076"],
                "com_code": "COM-00079",
            },
        ]

        self._evidences = {
            "EVD-GDL-2025-p059-01": {
                "evd_code": "EVD-GDL-2025-p059-01",
                "doc_id": "guideline-2025",
                "doc_type": "guideline",
                "legal_status": "current",
                "guideline_year": 2025,
                "page": 59,
                "section": "Ⅱ. 공시내용 작성 방법 > 정보기술부문 자산 및 서비스 분류 예시",
                "title": "정보기술부문 인정·불인정 및 부대설비 기준 (p.59)",
                "summary": "정보기술부문은 포괄적으로 산정하되, 영상촬영·음향·소방설비 및 일반 생활가전·복리후생 설비는 전산실용이라도 불인정. 전산실 전용 항온항습 설비는 증빙 시 IT 검토.",
                "trust_level": "official_doc",
                "hitl_status": "auto",
                "source_thumbnail": None,
                "used_in_cases": ["CASE-2026-000101", "CASE-2026-000104"],
            },
            "EVD-GDL-2025-p060-01": {
                "evd_code": "EVD-GDL-2025-p060-01",
                "doc_id": "guideline-2025",
                "doc_type": "guideline",
                "legal_status": "current",
                "guideline_year": 2025,
                "page": 60,
                "section": "Ⅱ. 공시내용 작성 방법 > 정보보호부문 자산 및 서비스 분류 예시",
                "title": "물리적 보안(CCTV)·보안관제 회선·정보보호 교육 인정 기준 (p.60)",
                "summary": "CCTV·바이오인식·출입통제 등 물리보안은 정보보호 자산 보안 목적이 증빙될 때만 IS 인정, 증빙이 어려우면 IS에서 제외하되 IT로 인정. 보안관제 전용회선·정보보호 교육비는 IS 인정.",
                "trust_level": "official_doc",
                "hitl_status": "auto",
                "source_thumbnail": None,
                "used_in_cases": ["CASE-2026-000102", "CASE-2026-000103"],
            },
            "EVD-GDL-2025-p090-01": {
                "evd_code": "EVD-GDL-2025-p090-01",
                "doc_id": "guideline-2025",
                "doc_type": "guideline",
                "legal_status": "current",
                "guideline_year": 2025,
                "page": 90,
                "section": "첨부 1 정보기술부문 자산 분류표",
                "title": "첨부 1 전산실 기반설비·컴퓨팅 장비 분류표 (p.90)",
                "summary": "서버·스토리지·네트워크 장비 및 전산실 전용 무정전전원장치(UPS)·항온항습기 등 전산 기반설비 분류 기준.",
                "trust_level": "official_doc",
                "hitl_status": "auto",
                "source_thumbnail": None,
                "used_in_cases": ["CASE-2026-000101"],
            },
            "EVD-FAQ-2025-Q042": {
                "evd_code": "EVD-FAQ-2025-Q042",
                "doc_id": "faq-2025",
                "doc_type": "faq",
                "legal_status": "current",
                "guideline_year": 2025,
                "page": 24,
                "section": "03 투자_비용",
                "title": "FAQ Q42. 보안관제 전용회선과 일반 인터넷회선 구분",
                "summary": "보안관제·침해사고 대응 전용으로 분리 계약된 회선은 IS 통신회선 이용료로 인정하며, 일반 업무용 인터넷회선은 IT 통신회선 이용료로 분류한다.",
                "trust_level": "official_doc",
                "hitl_status": "auto",
                "source_thumbnail": None,
                "used_in_cases": ["CASE-2026-000103"],
            },
            "EVD-FAQ-2025-Q068": {
                "evd_code": "EVD-FAQ-2025-Q068",
                "doc_id": "faq-2025",
                "doc_type": "faq",
                "legal_status": "current",
                "guideline_year": 2025,
                "page": 38,
                "section": "03 투자_비용",
                "title": "FAQ Q68. 정보보호 교육훈련비 인정 범위",
                "summary": "정보보호 전문 교육, 보안 자격 취득, 전사 정보보호 인식제고 교육 비용은 IS 투자액에 포함한다. 일반 직무교육·리더십·어학 교육은 제외한다.",
                "trust_level": "official_doc",
                "hitl_status": "auto",
                "source_thumbnail": None,
                "used_in_cases": ["CASE-2026-000105"],
            },
            "EVD-FAQ-2025-Q076": {
                "evd_code": "EVD-FAQ-2025-Q076",
                "doc_id": "faq-2025",
                "doc_type": "faq",
                "legal_status": "current",
                "guideline_year": 2025,
                "page": 43,
                "section": "06 인증_평가_점검",
                "title": "FAQ Q76. AEO 등 IT·정보보호와 무관한 인증 비용",
                "summary": "AEO(수출입안전관리 우수업체), 환경(ISO14001), 품질(ISO9001) 인증 비용은 정보보호 공시 투자액(IT/IS)에 포함하지 않는다.",
                "trust_level": "official_doc",
                "hitl_status": "auto",
                "source_thumbnail": None,
                "used_in_cases": ["CASE-2026-000106"],
            },
            "EVD-GDL-2025-p010-01": {
                "evd_code": "EVD-GDL-2025-p010-01",
                "doc_id": "guideline-2025",
                "doc_type": "guideline",
                "legal_status": "current",
                "guideline_year": 2025,
                "page": 10,
                "section": "Ⅰ. 총칙 > 정보보호 공시 제도 개요 및 의무 대상",
                "title": "정보보호 공시 제도 개요·일정·의무 대상 (p.10)",
                "summary": "정보보호 공시는 매년 6월 30일까지 KISA 정보보호 공시 포털에 제출하며, 매출액·일평균 이용자 수 등 법정 기준 충족 기업은 의무 공시 대상이다(법률 자문이 아닌 정보 제공).",
                "trust_level": "official_doc",
                "hitl_status": "auto",
                "source_thumbnail": None,
                "used_in_cases": [],
            },
            "EVD-GDL-2025-p059-F01": {
                "evd_code": "EVD-GDL-2025-p059-F01",
                "doc_id": "guideline-2025",
                "doc_type": "figure",
                "legal_status": "current",
                "guideline_year": 2025,
                "page": 59,
                "section": "Ⅱ. 공시내용 작성 방법 > 분류 예시 도표",
                "title": "[그림] 정보기술·정보보호 부문 분류 비교 도표 (p.59)",
                "summary": "가이드라인 p.59의 IT/IS 분류 예시 표 시각자료 (HITL 검토 대기)",
                "trust_level": "official_doc",
                "hitl_status": "pending",
                "source_thumbnail": "figures/guideline-2025_p059.png",
                "used_in_cases": [],
            },
        }

        self._figures = {
            "EVD-GDL-2025-p059-F01": {
                "evd_code": "EVD-GDL-2025-p059-F01",
                "doc_id": "guideline-2025",
                "page": 59,
                "section": "Ⅱ. 공시내용 작성 방법 > 분류 예시 도표",
                "figure_type": "table",
                "suggested_caption": "p.59 정보기술부문 자산 및 서비스 인정/불인정 분류 예시 표 (초안)",
                "approved_caption": "",
                "structure_summary": "열: 구분 | 인정 예시 | 불인정 예시 (영상촬영·음향·소방설비 제외)",
                "keywords": ["전산실", "항온항습기", "CCTV", "불인정", "분류표"],
                "hitl_status": "pending",
                "reviewer": None,
                "reviewed_at": None,
                "source_thumbnail": "figures/guideline-2025_p059.png",
            },
        }

        self._chunks = [
            {
                "chunk_id": "EVD-GDL-2025-p059-01",
                "evd_code": "EVD-GDL-2025-p059-01",
                "doc_id": "guideline-2025",
                "doc_type": "guideline",
                "legal_status": "current",
                "guideline_year": 2025,
                "page": 59,
                "source": "정보보호_공시_가이드라인(2025.2) p.59 [EVD-GDL-2025-p059-01]",
                "hitl_status": "auto",
                "content": (
                    "[공식 가이드라인 2025.2 p.59] 정보기술부문은 포괄적으로 산정한다. "
                    "전산실·서버실 전용 항온항습기 및 냉방설비 설치비는 전산장비 가동 유지 목적이 증빙되면 IT 투자액으로 검토 가능하나, "
                    "일반 사무실 에어컨이나 구내식당 스마트냉장고 같은 생활가전, 영상촬영·음향·소방설비는 전산실용이라도 불인정한다."
                ),
            },
            {
                "chunk_id": "EVD-GDL-2025-p060-01",
                "evd_code": "EVD-GDL-2025-p060-01",
                "doc_id": "guideline-2025",
                "doc_type": "guideline",
                "legal_status": "current",
                "guideline_year": 2025,
                "page": 60,
                "source": "정보보호_공시_가이드라인(2025.2) p.60 [EVD-GDL-2025-p060-01]",
                "hitl_status": "auto",
                "content": (
                    "[공식 가이드라인 2025.2 p.60] 물리적 보안 제품·서비스(CCTV, 바이오 인식, 출입통제)는 "
                    "정보보호 자산 보안 목적이 증빙 가능할 때만 정보보호부문(IS)으로 인정한다. "
                    "증빙이 어려우면 IS에서 제외하되 정보기술부문(IT)으로 인정한다. "
                    "보안관제 전용회선 이용료와 정보보호 교육훈련비는 IS 투자액에 포함한다."
                ),
            },
            {
                "chunk_id": "EVD-FAQ-2025-Q042",
                "evd_code": "EVD-FAQ-2025-Q042",
                "doc_id": "faq-2025",
                "doc_type": "faq",
                "legal_status": "current",
                "guideline_year": 2025,
                "page": 24,
                "source": "정보보호_공시_FAQ_사례집(2025.2) Q42 [EVD-FAQ-2025-Q042]",
                "hitl_status": "auto",
                "content": (
                    "[공식 FAQ Q42] 보안관제 전용회선 이용료와 일반 인터넷회선비 구분: "
                    "보안관제·침해대응 전용으로 분리된 통신회선 이용료는 정보보호(IS) 투자액에 포함하며, "
                    "일반 업무용 인터넷회선비는 정보기술(IT) 투자액으로만 분류한다."
                ),
            },
            {
                "chunk_id": "EVD-FAQ-2025-Q068",
                "evd_code": "EVD-FAQ-2025-Q068",
                "doc_id": "faq-2025",
                "doc_type": "faq",
                "legal_status": "current",
                "guideline_year": 2025,
                "page": 38,
                "source": "정보보호_공시_FAQ_사례집(2025.2) Q68 [EVD-FAQ-2025-Q068]",
                "hitl_status": "auto",
                "content": (
                    "[공식 FAQ Q68] 정보보호 교육훈련비는 정보보호 전문교육·보안 인식제고 교육에 한해 IS 비용으로 인정된다. "
                    "일반 직무교육, 어학, 리더십 교육은 IT/IS 공시 투자액에서 제외한다."
                ),
            },
            {
                "chunk_id": "EVD-FAQ-2025-Q076",
                "evd_code": "EVD-FAQ-2025-Q076",
                "doc_id": "faq-2025",
                "doc_type": "faq",
                "legal_status": "current",
                "guideline_year": 2025,
                "page": 43,
                "source": "정보보호_공시_FAQ_사례집(2025.2) Q76 [EVD-FAQ-2025-Q076]",
                "hitl_status": "auto",
                "content": (
                    "[공식 FAQ Q76] AEO(수출입안전관리 우수업체), 환경(ISO14001), 안전·품질 인증 비용은 "
                    "정보보호 및 정보기술 투자와 무관하므로 IT·IS 투자액에 포함하지 않는다."
                ),
            },
            {
                "chunk_id": "EVD-GDL-2025-p010-01",
                "evd_code": "EVD-GDL-2025-p010-01",
                "doc_id": "guideline-2025",
                "doc_type": "guideline",
                "legal_status": "current",
                "guideline_year": 2025,
                "page": 10,
                "source": "정보보호_공시_가이드라인(2025.2) p.10 [EVD-GDL-2025-p010-01]",
                "hitl_status": "auto",
                "content": (
                    "[공식 가이드라인 2025.2 p.10] 정보보호 공시 제도 개요: 의무 공시 대상 기업은 매년 6월 30일까지 "
                    "정보보호 투자·인력·인증·활동 현황을 공시해야 한다. 일정·대상 기준은 개정될 수 있으므로 기준 시점을 확인해야 하며 "
                    "본 안내는 법률 자문이 아닌 정보 제공이다."
                ),
            },
            {
                "chunk_id": "CRIT-KISA_2025.2-v1.0-EX-017",
                "evd_code": "EVD-FAQ-2025-Q076",
                "criterion_id": "EX-017",
                "doc_id": "criteria-kisa_2025.2-v1.0",
                "doc_type": "judgment_rule",
                "legal_status": None,
                "guideline_year": 2025,
                "page": None,
                "source": "[자체 기준] EX-017 IT·IS와 무관한 인증 (EVD-FAQ-2025-Q076)",
                "hitl_status": "approved",
                "content": (
                    "[자체 기준 EX-017] IT·IS와 무관한 인증(환경·안전·AEO 등): "
                    "판정 IT=N, IS=N → 해당없음(EX). 해당 용어: AEO, ISO9001, ISO14001. "
                    "근거 코드: EVD-FAQ-2025-Q076."
                ),
            },
            {
                "chunk_id": "CRIT-KISA_2025.2-v1.0-IS-02-007",
                "evd_code": "EVD-GDL-2025-p060-01",
                "criterion_id": "IS-02-007",
                "doc_id": "criteria-kisa_2025.2-v1.0",
                "doc_type": "judgment_rule",
                "legal_status": None,
                "guideline_year": 2025,
                "page": None,
                "source": "[자체 기준] IS-02-007 물리적 보안 설비(CCTV) (EVD-GDL-2025-p060-01)",
                "hitl_status": "approved",
                "content": (
                    "[자체 기준 IS-02-007] CCTV·출입통제·바이오인식: 판정 IT=Y, IS=P(보류·증빙 조건부). "
                    "정보보호 자산 보안 목적 증빙 시 IS 인정, 미증빙 시 IT만 인정. 근거 코드: EVD-GDL-2025-p060-01."
                ),
            },
            {
                "chunk_id": "EVD-EDU-2026-p045-01",
                "evd_code": "EVD-EDU-2026-p045-01",
                "doc_id": "training-2026",
                "doc_type": "training",
                "legal_status": "reference",
                "guideline_year": 2026,
                "page": 45,
                "source": "[참고] 실무교육자료(2026) p.45 [EVD-EDU-2026-p045-01]",
                "hitl_status": "auto",
                "content": (
                    "[참고·실무교육 p.45] 회계 정합성 간소화 3단계: 시산표 총계 대사 → IT/보안 계정 선택 → 원장 합계 일치 확인."
                ),
            },
        ]

    # ---------------------------------------------------------------- Layer 1: 용어 사전 조회
    def lookup_terms(self, query: str) -> list[dict[str, Any]]:
        """질문 문자열에서 정규화 정확 일치 및 최장일치 포함 용어를 반환한다."""
        norm_q = normalize_term(query)
        matched = []
        for row in self._terms:
            if row["term_norm"] and (row["term_norm"] == norm_q or row["term_norm"] in norm_q):
                matched.append(dict(row))
        # 가장 긴 용어가 먼저 오도록 정렬 (최장일치 원칙)
        matched.sort(key=lambda item: len(item["term_norm"]), reverse=True)
        return matched

    # ---------------------------------------------------------------- Layer 1: 근거 사전 조회
    def get_evidence(self, code: str) -> dict[str, Any] | None:
        code_clean = code.strip().upper()
        if code_clean in self._evidences:
            return dict(self._evidences[code_clean])
        # COM- 코드 조회 지원
        for row in self._terms:
            if row.get("com_code", "").upper() == code_clean:
                return {
                    "evd_code": code_clean,
                    "doc_id": "common-dictionary",
                    "doc_type": "dictionary",
                    "legal_status": None,
                    "guideline_year": 2025,
                    "page": None,
                    "section": row["criterion_name"],
                    "title": f"{code_clean} {row['term']}",
                    "summary": row["condition"],
                    "trust_level": "self_criteria",
                    "hitl_status": "approved",
                    "linked_evd_codes": row["evd_codes"],
                    "source_thumbnail": None,
                }
        return None

    def list_evidences(self) -> list[dict[str, Any]]:
        return [dict(v) for v in self._evidences.values()]

    # ---------------------------------------------------------------- Layer 2/3: 필터 + 하이브리드 검색
    def _matches_preset(self, chunk: dict[str, Any], preset: str) -> bool:
        rule = FILTER_PRESETS.get(preset, FILTER_PRESETS["with_criteria"])
        doc_type = chunk.get("doc_type")
        legal_status = chunk.get("legal_status")

        if doc_type not in rule["doc_types"]:
            return False
        if doc_type == "figure":
            return rule["allow_figure_approved"] and chunk.get("hitl_status") in ("approved", "corrected")
        if doc_type == "judgment_rule":
            return True
        return legal_status in rule["legal_statuses"]

    def search_chunks(
        self,
        queries: list[str],
        preset: str = "with_criteria",
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Metadata Filter 프리셋을 선행 적용한 뒤 키워드·문자 겹침 기반 하이브리드 점수로 검색한다."""
        all_tokens: list[str] = []
        for q in queries:
            all_tokens.extend(tokenize_ko(q))
        query_tokens = list(dict.fromkeys(all_tokens))

        scored: list[dict[str, Any]] = []
        for chunk in self._chunks:
            if not self._matches_preset(chunk, preset):
                continue
            content_low = chunk["content"].lower()
            chunk_tokens = set(tokenize_ko(chunk["content"]))
            hits = sum(1 for tok in query_tokens if tok in chunk_tokens or tok in content_low)
            if hits == 0:
                continue
            base_score = min(0.99, 0.35 + 0.15 * hits)
            if chunk.get("doc_type") == "figure" and chunk.get("hitl_status") in ("approved", "corrected"):
                base_score = min(0.99, base_score + 0.12)
            scored.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "evd_code": chunk.get("evd_code", ""),
                    "criterion_id": chunk.get("criterion_id"),
                    "content": chunk["content"],
                    "source": chunk["source"],
                    "doc_type": chunk["doc_type"],
                    "legal_status": chunk.get("legal_status"),
                    "hitl_status": chunk.get("hitl_status", "auto"),
                    "score": round(base_score, 4),
                    "query": queries[0] if queries else "",
                }
            )

        scored.sort(key=lambda d: d["score"], reverse=True)
        return scored[:top_k]

    # ---------------------------------------------------------------- S-05 그림 HITL 큐 & 증분 반영
    def list_figures(self) -> list[dict[str, Any]]:
        return [dict(v) for v in self._figures.values()]

    def upsert_figure_hitl(
        self,
        evd_code: str,
        caption: str,
        structure_summary: str,
        keywords: list[str],
        reviewer: str,
        action: str = "corrected",
    ) -> dict[str, Any]:
        """S-05 그림 HITL 승인·수정 결과를 즉시 로컬 청크에 반영하고 번들 버전을 갱신한다."""
        now_iso = datetime.now(timezone.utc).isoformat()
        fig = self._figures.get(evd_code)
        if fig is None:
            fig = {
                "evd_code": evd_code,
                "doc_id": "guideline-2025",
                "page": 59,
                "section": "사용자 등록 그림",
                "figure_type": "table",
                "suggested_caption": caption,
                "source_thumbnail": f"figures/{evd_code}.png",
            }
            self._figures[evd_code] = fig

        status = "approved" if action == "approved" else "corrected"
        fig["approved_caption"] = caption.strip()
        fig["structure_summary"] = structure_summary.strip()
        fig["keywords"] = [kw.strip() for kw in keywords if kw.strip()]
        fig["hitl_status"] = status
        fig["reviewer"] = reviewer
        fig["reviewed_at"] = now_iso

        # 근거 사전 동기화
        if evd_code in self._evidences:
            self._evidences[evd_code]["summary"] = fig["approved_caption"]
            self._evidences[evd_code]["hitl_status"] = status
            self._evidences[evd_code]["trust_level"] = "human_verified"

        # 검색 청크 멱등 upsert
        chunk_text = (
            f"[사람 검증 완료 그림 {evd_code}] {fig['approved_caption']} "
            f"| 구조: {fig['structure_summary']} | 키워드: {', '.join(fig['keywords'])}"
        )
        new_chunk = {
            "chunk_id": evd_code,
            "evd_code": evd_code,
            "doc_id": fig["doc_id"],
            "doc_type": "figure",
            "legal_status": "current",
            "guideline_year": 2025,
            "page": fig.get("page"),
            "source": f"[그림 HITL 검증완료] {fig['doc_id']} p.{fig.get('page')} [{evd_code}]",
            "hitl_status": status,
            "content": chunk_text,
        }
        self._chunks = [c for c in self._chunks if c["chunk_id"] != evd_code]
        self._chunks.append(new_chunk)

        # 로컬 번들 버전 갱신
        minor = int(self.bundle_version.split(".")[1].split("-")[0]) + 1 if "." in self.bundle_version else 1
        self.bundle_version = f"v1.{minor}-hitl"
        self.manifest["bundle_version"] = self.bundle_version
        self.manifest["updated_at"] = now_iso
        log_line(f"[HITL 재색인] {evd_code} ({status}) → bundle_version={self.bundle_version}")
        return dict(fig)

    # ---------------------------------------------------------------- Tool Calling: 가상 전표 집계
    def calculate_synthetic_summary(self, keyword: str = "") -> dict[str, Any]:
        """가상 회계 샘플(파일 있으면 CSV, 없으면 내장 시드)에서 결정론적으로 금액을 집계한다."""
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
