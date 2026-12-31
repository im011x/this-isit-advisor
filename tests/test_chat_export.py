"""대화 기록 Word(.docx) 내보내기 및 SVG→PNG 변환 단위 테스트."""

from datetime import datetime
import io
from pathlib import Path
import re
import sys
import zipfile

from docx import Document
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "frontend", ROOT / "backend", ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import advisor_test_env  # noqa: E402,F401
from chat_export import (  # noqa: E402
    build_chat_docx,
    build_chat_plain_text,
    build_mailto_url,
    make_export_filename,
    make_mail_subject,
)
from main import api  # noqa: E402
from path_view import execution_svg, judgment_svg  # noqa: E402


def _all_docx_text(raw: bytes) -> str:
    doc = Document(io.BytesIO(raw))
    chunks = [p.text for p in doc.paragraphs]
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                chunks.append(cell.text)
    return "\n".join(chunks)


def test_make_export_filename_format():
    name = make_export_filename(datetime(2026, 12, 29, 21, 30, 5))
    assert name == "ThisISIT_chat_20261229_2130.docx"
    assert re.fullmatch(r"ThisISIT_chat_\d{8}_\d{4}\.docx", name)


def test_build_chat_docx_with_mixed_turns_diagrams_and_step_details():
    exec_svg = execution_svg(
        ["intent_router", "plan_actions", "execute_actions", "analyze_query", "term_lookup", "retrieval", "verify_evidence", "generate_answer", "show_result"]
    )
    judg_svg = judgment_svg(
        {
            "judgment": "IT",
            "trace": {
                "candidates": [
                    {
                        "criterion_id": "IT-02-002",
                        "criterion_name": "서버실 기반 설비",
                        "it_judgment": "Y",
                        "is_judgment": "N",
                    }
                ]
            },
        }
    )

    history = [
        {"role": "user", "text": "서버실 에어컨 설치비는 IT 투자액인가요?"},
        {
            "role": "assistant",
            "data": {
                "judgment": "IT",
                "confidence": 0.85,
                "seconds": 1.25,
                "answer": (
                    "### 결론\n"
                    "**결론: 예 (Yes)** — `IT` 투자액에 해당합니다.\n\n"
                    "> 서버실 전용 항온항습·에어컨 설비는 포함 가능합니다.\n\n"
                    "- **근거 요약**: 기반 설비 비용\n"
                    "1. 전용 공간 여부 확인\n"
                ),
                "evidence_codes": ["EVD-GDL-2025-p060-01", "EVD-FAQ-2025-Q020"],
                "trace": {
                    "q_path": ["Q1 범위 확인", "Q2 기반설비 판별"],
                    "rejected_alternatives": ["일반 냉방 설비"],
                    "counterexample": "사무실용 벽걸이 에어컨은 제외",
                    "conflicts": ["설치 위치 확인 필요"],
                    "bundle_version": "v1.1",
                    "model": "qwen3.5:4b",
                    "diagrams": {
                        "views": [
                            {
                                "intent": "I",
                                "status": "done",
                                "nodes": ["intent_router", "retrieval", "reranking"],
                                "steps": ["의도·맥락 확인", "근거 검색", "재순위"],
                                "execution": exec_svg,
                                "judgment": judg_svg,
                                "step_details": {
                                    "intent_router": {
                                        "summary": "항목 판별(I) 의도로 분류",
                                        "candidates": ["후보 확장: 서버실 항온항습기 설치비"],
                                        "metrics": {"router": 0.042},
                                    },
                                    "retrieval": {
                                        "summary": "다채널 검색 완료 (2건)",
                                        "docs": [
                                            {
                                                "code": "EVD-GDL-2025-p060-01",
                                                "score": 0.812,
                                                "channels": ["vector", "bm25"],
                                                "matched_queries": ["서버실 에어컨 설치비"],
                                                "snippet": "전산실 냉방 설비는 IT 투자 포함",
                                            }
                                        ],
                                    },
                                    "reranking": {
                                        "summary": "재순위 및 탈락 처리",
                                        "selected": [
                                            {
                                                "code": "EVD-GDL-2025-p060-01",
                                                "score": 0.812,
                                                "rerank_score": 0.945,
                                                "channels": ["vector"],
                                                "snippet": "상위 근거로 유지",
                                            }
                                        ],
                                        "dropped": [
                                            {
                                                "code": "EVD-REF-001",
                                                "score": 0.21,
                                                "reason": "임계 점수 미달",
                                            }
                                        ],
                                        "excerpt": "재순위 모델이 상위 1건을 선택했습니다.",
                                    },
                                },
                            }
                        ]
                    },
                },
            },
        },
        {"role": "user", "text": "특수문자 <script>&\"test\"\x0b 포함 질문\n↳ 선택: **예**"},
        {
            "role": "assistant",
            "data": {
                "seconds": 0.08,
                "pending": [{"id": "p1", "prompt": "대상 기업 유형을 선택해 주세요.", "options": ["일반 기업"]}],
                "answer": "대상 기업 유형을 선택해 주세요.",
            },
        },
        {"role": "user", "text": "오류 발생 테스트"},
        {
            "role": "assistant",
            "data": {
                "error": "timeout 발생",
                "seconds": 3.4,
            },
        },
    ]

    raw = build_chat_docx(
        history,
        username="user",
        role="user",
        filter_preset="with_criteria",
        response_mode="자동",
        health={"bundle_version": "v1.1", "model": "qwen3.5:4b"},
        exported_at=datetime(2026, 12, 29, 21, 30, 0),
    )

    with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
        assert zf.testzip() is None
        names = set(zf.namelist())
        assert "word/media/diagram_1.png" in names
        assert "word/media/diagram_2.png" in names
        assert zf.read("word/media/diagram_1.png").startswith(b"\x89PNG\r\n\x1a\n")
        assert zf.read("word/media/diagram_2.png").startswith(b"\x89PNG\r\n\x1a\n")

    doc = Document(io.BytesIO(raw))
    assert len(doc.inline_shapes) == 2

    text = _all_docx_text(raw)
    for expected in (
        "This ISIT Advisor 상담 대화 기록",
        "2026-12-29 21:30:00",
        "user (user)",
        "3건",
        "공식 문서 + 자체 기준",
        "자동",
        "v1.1 · qwen3.5:4b",
        "문의 #1",
        "1.25초",
        "판정: IT (신뢰도 85%)",
        "서버실 에어컨 설치비는 IT 투자액인가요?",
        "결론: 예 (Yes)",
        "EVD-GDL-2025-p060-01",
        "Q1 범위 확인 → Q2 기반설비 판별",
        "일반 냉방 설비",
        "사무실용 벽걸이 에어컨은 제외",
        "설치 위치 확인 필요",
        "판별 과정 · 실행 순서 상세",
        "전체 실행 경로 그림",
        "판정 과정 그림",
        "의도·맥락 확인 → 근거 검색 → 재순위",
        "단계별 사용 데이터 상세",
        "항목 판별(I) 의도로 분류",
        "후보 확장: 서버실 항온항습기 설치비",
        "router=0.042s",
        "vector, bm25",
        "서버실 에어컨 설치비",
        "0.812 → 0.945",
        "임계 점수 미달",
        "재순위 모델이 상위 1건을 선택했습니다.",
        "문의 #2",
        "확인 대기",
        "0.08초",
        '<script>&"test"',
        "문의 #3",
        "오류",
        "3.40초",
        "timeout 발생",
    ):
        assert expected in text, f"missing: {expected}"


def test_build_chat_docx_empty_history():
    raw = build_chat_docx([], username="admin", role="admin")
    with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
        assert zf.testzip() is None
    text = _all_docx_text(raw)
    assert "This ISIT Advisor 상담 대화 기록" in text
    assert "저장된 대화 내용이 없습니다." in text


def test_build_chat_plain_text():
    plain = build_chat_plain_text(
        [
            {"role": "user", "text": "CCTV 질문"},
            {
                "role": "assistant",
                "data": {
                    "answer": "보안 목적 CCTV는 IS 비용입니다.",
                    "judgment": "IS",
                    "confidence": 0.9,
                    "seconds": 0.5,
                    "evidence_codes": ["EVD-FAQ-2025-Q001"],
                    "trace": {"diagrams": {"views": [{"steps": ["의도 확인", "근거 검색"]}]}},
                },
            },
        ],
        username="user",
        role="user",
        exported_at=datetime(2026, 12, 29, 21, 30, 0),
    )
    assert "문의 #1" in plain
    assert "CCTV 질문" in plain
    assert "EVD-FAQ-2025-Q001" in plain
    assert "의도 확인 → 근거 검색" in plain


def test_render_svg_png_endpoint():
    client = TestClient(api)
    svg = execution_svg(["intent_router", "plan_actions", "show_result"])
    resp = client.post("/render/svg-png", json={"svg": svg, "scale": 1.2})
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"
    assert resp.content.startswith(b"\x89PNG\r\n\x1a\n")

    bad = client.post("/render/svg-png", json={"svg": "not-an-svg"})
    assert bad.status_code == 400


def test_mail_subject_and_mailto_url():
    subj = make_mail_subject(datetime(2026, 12, 29, 22, 10, 0))
    assert subj == "[This ISIT Advisor] 정보보호 공시 상담 대화 기록 (2026-12-29 22:10)"

    url = build_mailto_url("a@example.com\r\n", "제목 테스트\n둘째줄", "본문 내용", max_body_chars=100)
    assert url.startswith("mailto:a@example.com?subject=")
    assert "+" not in url.split("?", 1)[1]
    assert "%20" in url
    assert "\r" not in url and "\n" not in url

    long_url = build_mailto_url("a@example.com", "제목", "가" * 200, max_body_chars=50)
    assert "Word" in __import__("urllib.parse").parse.unquote(long_url)
