"""단건 RAGAS 핵심 3지표 로컬 평가 + 질문 개선 선택지 HITL (ragas_single.py)

지표 3종:
  1) faithfulness      : 답변 내용이 인용 근거 조각(contexts)에 충실한지
  2) answer_relevancy  : 질문의 구체성과 답변 적합도
  3) context_precision : 검색된 근거 조각 중 질문과 관련 있는 비율

외부 상용 API 호출 없이 100% 로컬 계산(기준선 대비 상대 진단)으로 동작한다.
"""

from __future__ import annotations

from typing import Any

from rag_store import tokenize_ko

BASELINE = {
    "faithfulness": 0.82,
    "answer_relevancy": 0.80,
    "context_precision": 0.78,
}


def evaluate_single_ragas(
    question: str,
    answer: str,
    contexts: list[str],
    evidence_codes: list[str] | None = None,
) -> dict[str, Any]:
    """단건 질의·답변·근거 조각에 대해 핵심 3지표와 상대 진단, 질문 개선 선택지를 생성한다."""
    q_tokens = set(tokenize_ko(question))
    a_tokens = set(tokenize_ko(answer))
    ctx_tokens: set[str] = set()
    relevant_ctx_count = 0

    for ctx in contexts:
        c_toks = set(tokenize_ko(ctx))
        ctx_tokens.update(c_toks)
        if q_tokens and (len(q_tokens & c_toks) >= 1):
            relevant_ctx_count += 1

    # 1) Faithfulness: 답변 토큰이 근거 조각에 포함되는 비율 + 근거코드 존재 보정
    if a_tokens and ctx_tokens:
        overlap_ratio = len(a_tokens & ctx_tokens) / max(1, len(a_tokens))
        evd_bonus = 0.25 if (evidence_codes and len(evidence_codes) > 0) else 0.0
        faithfulness = min(0.98, round(0.45 + overlap_ratio * 0.55 + evd_bonus, 3))
    else:
        faithfulness = 0.40

    # 2) Answer Relevancy: 질문 구체성(길이·맥락 키워드) + 질문-답변 토큰 겹침
    context_hints = {"서버실", "전산실", "사무실", "구내식당", "계정", "부서", "자산", "비용", "증빙", "투자액", "2025", "2026"}
    has_context = bool(q_tokens & context_hints)
    qa_overlap = len(q_tokens & a_tokens) / max(1, len(q_tokens)) if q_tokens else 0.0
    if len(question.strip()) <= 12 or not has_context:
        answer_relevancy = min(0.72, round(0.42 + qa_overlap * 0.30, 3))
    else:
        answer_relevancy = min(0.97, round(0.68 + qa_overlap * 0.28, 3))

    # 3) Context Precision: 검색된 근거 중 질문과 관련 있는 근거 비율
    if contexts:
        context_precision = round(relevant_ctx_count / len(contexts), 3)
    else:
        context_precision = 0.0

    scores = {
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
        "context_precision": context_precision,
    }

    diagnostics: list[str] = []
    suggestions: list[dict[str, str]] = []

    if answer_relevancy < BASELINE["answer_relevancy"]:
        diagnostics.append(
            f"Answer Relevancy({answer_relevancy:.2f})가 기준선({BASELINE['answer_relevancy']:.2f})보다 낮습니다. "
            "설치 장소·계정과목·사용 목적 등 맥락을 추가하면 판별 정확도가 높아집니다."
        )
        base_q = question.strip().rstrip("?").rstrip("요").strip()
        suggestions.extend(
            [
                {
                    "label": "설치 장소·전용 목적 명시 (서버실/전산실)",
                    "improved_question": f"서버실(전산실) 전용 {base_q}는 IT 투자액에 포함되나요?",
                    "reason": "장소·용도 맥락 추가로 Q2/Q3 경계 판별 명확화",
                },
                {
                    "label": "일반 사무·복리후생 용도 비교 질문으로 구체화",
                    "improved_question": f"일반 사무실용 {base_q}와 전산실용의 IT·IS 분류 기준 차이는 무엇인가요?",
                    "reason": "인정/불인정 대조 조건 명시",
                },
                {
                    "label": "2025년 가이드라인 증빙 조건 포함",
                    "improved_question": f"2025년 KISA 가이드라인 기준으로 {base_q}의 인정 조건과 필요 증빙은 무엇인가요?",
                    "reason": "기준 연도와 증빙 요건 명시",
                },
            ]
        )

    if context_precision < BASELINE["context_precision"]:
        diagnostics.append(
            f"Context Precision({context_precision:.2f})가 기준선({BASELINE['context_precision']:.2f})보다 낮습니다. "
            "공식 근거 전용(official_only) 필터 또는 핵심 용어 특정을 권장합니다."
        )

    if faithfulness < BASELINE["faithfulness"]:
        diagnostics.append(
            f"Faithfulness({faithfulness:.2f})가 기준선({BASELINE['faithfulness']:.2f})보다 낮습니다. "
            "인용된 EVD 근거 원문을 확인하거나 답변 범위를 축소하세요."
        )

    passed = all(scores[k] >= BASELINE[k] for k in BASELINE)
    if passed:
        diagnostics.append("핵심 3지표 모두 기준선 이상으로 양호합니다.")

    return {
        "scores": scores,
        "baseline": dict(BASELINE),
        "passed": passed,
        "diagnostics": diagnostics,
        "suggestions": suggestions,
    }
