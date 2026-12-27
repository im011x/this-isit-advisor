"""This ISIT Advisor LangGraph 기반 고급 RAG 그래프 (graph_rag.py)

교육 실습의 AdvancedRAG_All_Graph2_auto.py 노드·에지·상태 구조를 재사용하고,
정보보호 공시 판별 도메인의 2단계 조건부 Edge를 적용한다:
  - 1단계 Edge: 입력 유형 판별(단일단어/복합명사/문장/모호) + 의도 분류(제도/기준/항목판별/계산)
  - 2단계 Edge: 근거 검증·충돌 탐지 → 확정 답변(generate_answer) vs 보류(grey_hold)
"""

from __future__ import annotations

import re
import time
from typing import Any, Callable, TypedDict

from advisor_common import (
    MODEL as OLLAMA_MODEL,
    clean_answer,
    get_llm,
    log_line,
)
from rag_store import get_store

RERANK_MODEL_NAME = "Dongjin-kr/ko-reranker"
TOP_K_PER_QUERY = 4
POST_PROCESS_LIMIT = 8
RERANK_TOP_N = 4
SCORE_THRESHOLD = 0.35

# ---------------------------------------------------------------- Reranker 지연 로딩 (CPU 고정)
_reranker_model: Any = None
_reranker_tried = False


def get_reranker():
    """CrossEncoder Reranker를 CPU로 지연 로딩한다. 실패 시 None을 반환한다."""
    global _reranker_model, _reranker_tried
    if _reranker_model is None and not _reranker_tried:
        _reranker_tried = True
        try:
            from sentence_transformers import CrossEncoder

            _reranker_model = CrossEncoder(RERANK_MODEL_NAME, device="cpu")
        except Exception as exc:
            _reranker_model = None
            log_line(f"[reranker] 불러오기 생략({type(exc).__name__}) — 점수 순서로 대체합니다.")
    return _reranker_model


# ---------------------------------------------------------------- State 설계
class AdvisorRAGState(TypedDict, total=False):
    question: str
    input_type: str               # single_word | compound_noun | sentence | ambiguous
    intent: str                   # system_info | criteria_info | item_classify | calc_tool
    route: str                    # rag | term_lookup | clarify | tool_calc
    search_strategy: str          # basic | multi_query | hyde | hybrid | none
    filter_preset: str            # official_only | with_criteria | with_reference
    matched_terms: list[dict]
    multi_queries: list[str]
    hypothetical_document: str
    search_queries: list[str]
    raw_documents: list[dict]
    processed_documents: list[dict]
    reranked_documents: list[dict]
    compressed_context: str
    evidence_codes: list[str]
    conflicts: list[str]
    judgment: str                 # IT | IS | NOT | GREY | UNK | INFO
    confidence: float
    q_path: list[str]
    rejected_alternatives: list[str]
    counterexample: str
    clarify_options: list[str]
    needs_web_search: bool
    web_search_draft: str
    bundle_version: str
    answer: str
    logs: list[str]
    metrics: dict


def new_state(question: str, filter_preset: str | None = None) -> AdvisorRAGState:
    store = get_store()
    return {
        "question": question,
        "input_type": "",
        "intent": "",
        "route": "",
        "search_strategy": "",
        "filter_preset": filter_preset or "",
        "matched_terms": [],
        "multi_queries": [],
        "hypothetical_document": "",
        "search_queries": [],
        "raw_documents": [],
        "processed_documents": [],
        "reranked_documents": [],
        "compressed_context": "",
        "evidence_codes": [],
        "conflicts": [],
        "judgment": "GREY",
        "confidence": 0.0,
        "q_path": [],
        "rejected_alternatives": [],
        "counterexample": "",
        "clarify_options": [],
        "needs_web_search": False,
        "web_search_draft": "",
        "bundle_version": store.bundle_version,
        "answer": "",
        "logs": [],
        "metrics": {},
    }


# ---------------------------------------------------------------- 입력 유형 · 의도 규칙 분류기
_SENTENCE_END_RE = re.compile(r"(\?|나요|가요|세요|해요|인가|인지|할까|어떻게|무엇|알려|설명|차이|얼마|합계|계산)")
_CALC_HINT_RE = re.compile(r"(합계|총액|얼마|계산|집계|전표\s*합)")
_SYSTEM_HINT_RE = re.compile(r"(공시\s*제도|의무\s*대상|공시\s*일정|제출\s*기한|미공시|허위공시|과태료|개정\s*시기|6월\s*30일)")
_CRITERIA_HINT_RE = re.compile(r"(차이는|기준은|원칙|산정\s*방법|증빙\s*기준|분류\s*기준)")
_AMBIGUOUS_RE = re.compile(r"^(에어컨\s*비용은요\??|이거\s*돼요\??|비용은요\??|자산인가요\??|보안인가요\??)$")
_CONTEXT_HINTS = ("서버실", "전산실", "사무실", "구내식당", "부서", "계정", "증빙", "전용", "일반", "2025", "2026")


def classify_input_and_intent(question: str) -> dict[str, str]:
    """규칙 기반으로 입력 유형, 의도, 검색 전략, 필터 프리셋을 판별한다."""
    q = question.strip()
    tokens = q.split()

    # 1) 모호·불명 판별
    if len(q) <= 3 and not re.match(r"^[A-Za-z]{2,4}$", q):
        # 아주 짧은 한글 단일어가 사전에 있으면 single_word, 아니면 ambiguous
        if get_store().lookup_terms(q):
            return {
                "input_type": "single_word",
                "intent": "item_classify",
                "route": "term_lookup",
                "strategy": "none",
                "preset": "with_criteria",
            }
        return {
            "input_type": "ambiguous",
            "intent": "item_classify",
            "route": "clarify",
            "strategy": "none",
            "preset": "with_criteria",
        }

    if _AMBIGUOUS_RE.match(q):
        return {
            "input_type": "ambiguous",
            "intent": "item_classify",
            "route": "clarify",
            "strategy": "none",
            "preset": "with_criteria",
        }

    # 2) 문장·질문 판별
    is_sentence = bool(_SENTENCE_END_RE.search(q)) or len(tokens) >= 4
    if not is_sentence:
        if len(tokens) == 1 and not re.search(r"(은|는|이|가|을|를|의|에|도)$", q):
            return {
                "input_type": "single_word",
                "intent": "item_classify",
                "route": "term_lookup",
                "strategy": "none",
                "preset": "with_criteria",
            }
        return {
            "input_type": "compound_noun",
            "intent": "item_classify",
            "route": "term_lookup",
            "strategy": "basic",
            "preset": "with_criteria",
        }

    # 3) 문장 의도 분류 (Query Routing)
    if _CALC_HINT_RE.search(q):
        return {
            "input_type": "sentence",
            "intent": "calc_tool",
            "route": "tool_calc",
            "strategy": "none",
            "preset": "with_criteria",
        }

    if _SYSTEM_HINT_RE.search(q):
        return {
            "input_type": "sentence",
            "intent": "system_info",
            "route": "rag",
            "strategy": "basic",
            "preset": "official_only",
        }

    if _CRITERIA_HINT_RE.search(q) or ("비교" in q) or ("와 " in q) or ("과 " in q):
        return {
            "input_type": "sentence",
            "intent": "criteria_info",
            "route": "rag",
            "strategy": "multi_query",
            "preset": "with_criteria",
        }

    # 항목 판별 문장: 맥락이 적으면 hyde, 복합 조건이면 hybrid, 명확하면 multi_query
    has_ctx = any(h in q for h in _CONTEXT_HINTS)
    strategy = "multi_query" if has_ctx else "hybrid"
    return {
        "input_type": "sentence",
        "intent": "item_classify",
        "route": "rag",
        "strategy": strategy,
        "preset": "with_criteria",
    }


# ---------------------------------------------------------------- 노드 1: analyze_query_node
def analyze_query_node(state: AdvisorRAGState) -> dict:
    question = state["question"]
    start = time.time()

    info = classify_input_and_intent(question)
    preset = state.get("filter_preset") or info["preset"]
    if "참고" in question or "실무교육" in question:
        preset = "with_reference"

    elapsed = time.time() - start
    logs = list(state.get("logs", [])) + [
        f"[analyze_query] type={info['input_type']}, intent={info['intent']}, "
        f"route={info['route']}, strategy={info['strategy']}, preset={preset} ({elapsed:.2f}s)"
    ]
    metrics = dict(state.get("metrics", {}))
    metrics["analyze_time"] = elapsed

    return {
        "input_type": info["input_type"],
        "intent": info["intent"],
        "route": info["route"],
        "search_strategy": info["strategy"],
        "filter_preset": preset,
        "logs": logs,
        "metrics": metrics,
    }


# ---------------------------------------------------------------- 1단계 조건부 Edge
def route_after_analyze(state: AdvisorRAGState) -> str:
    route = state.get("route", "rag")
    if route == "clarify":
        return "clarify"
    if route == "tool_calc":
        return "tool_calc"
    if route == "term_lookup":
        return "term_lookup"

    strategy = state.get("search_strategy", "basic")
    if strategy in ("multi_query", "hybrid"):
        return "multi_query"
    if strategy == "hyde":
        return "hyde"
    return "basic_query"


def route_after_multi_query(state: AdvisorRAGState) -> str:
    if state.get("search_strategy") == "hybrid":
        return "hyde"
    return "retrieval"


def route_after_term_lookup(state: AdvisorRAGState) -> str:
    if state.get("input_type") == "single_word":
        return "verify_evidence"
    return "retrieval"


# ---------------------------------------------------------------- 분기 노드들
def term_lookup_node(state: AdvisorRAGState) -> dict:
    """Layer 1 SQLite/사전 정확·최장일치 용어 조회."""
    question = state["question"]
    start = time.time()
    store = get_store()
    matched = store.lookup_terms(question)

    evd_codes: list[str] = []
    docs: list[dict] = []
    for m in matched:
        if m.get("com_code"):
            evd_codes.append(m["com_code"])
        for ec in m.get("evd_codes") or []:
            if ec not in evd_codes:
                evd_codes.append(ec)
            evd_obj = store.get_evidence(ec)
            if evd_obj:
                docs.append(
                    {
                        "chunk_id": ec,
                        "evd_code": ec,
                        "content": f"[{evd_obj['title']}] {evd_obj['summary']}",
                        "source": f"{evd_obj['doc_id']} p.{evd_obj.get('page')} [{ec}]",
                        "doc_type": evd_obj["doc_type"],
                        "legal_status": evd_obj.get("legal_status"),
                        "score": 0.95,
                    }
                )

    elapsed = time.time() - start
    logs = list(state.get("logs", [])) + [
        f"[term_lookup] 사전 매칭 {len(matched)}건, 연결 근거 {len(evd_codes)}건 ({elapsed:.2f}s)"
    ]
    metrics = dict(state.get("metrics", {}))
    metrics["term_lookup_time"] = elapsed

    return {
        "matched_terms": matched,
        "search_queries": [question],
        "reranked_documents": docs if state.get("input_type") == "single_word" else [],
        "evidence_codes": evd_codes,
        "logs": logs,
        "metrics": metrics,
    }


def clarify_node(state: AdvisorRAGState) -> dict:
    """모호한 질의에 대해 추측하지 않고 되묻기 선택지(HITL)를 제시한다."""
    question = state["question"]
    options = [
        f"서버실(전산실) 전용 설비 기준으로 '{question}' 판별하기",
        f"일반 사무실·복리후생 용도 기준으로 '{question}' 판별하기",
        f"2025년 KISA 가이드라인 공식 인정 조건과 필요 증빙 조회하기",
    ]
    answer = (
        f"입력하신 **'{question}'**은(는) 설치 장소·사용 목적·계정과목 맥락이 부족하여 단정할 수 없습니다 (**GREY 보류**).\n\n"
        "아래 선택지 중 해당하는 상황을 골라 다시 질문해 주세요:\n"
        + "\n".join(f"- {opt}" for opt in options)
    )
    logs = list(state.get("logs", [])) + ["[clarify] 모호한 입력 감지 → 되묻기 선택지 3건 제시(HITL)"]
    return {
        "judgment": "GREY",
        "confidence": 0.30,
        "clarify_options": options,
        "q_path": ["Q1 특정 가능? → 아니오 (장소·용도 맥락 부족 → 되묻기 HITL)"],
        "answer": answer,
        "logs": logs,
    }


def tool_calc_node(state: AdvisorRAGState) -> dict:
    """Tool Calling: 가상 전표 샘플에서 결정론적으로 금액을 집계한다."""
    question = state["question"]
    start = time.time()
    store = get_store()

    # 질문에서 간단한 키워드 추출 (없으면 전체 집계)
    keyword = ""
    for cand in ("방화벽", "보안", "서버", "에어컨", "CCTV", "회선", "교육", "클라우드"):
        if cand.lower() in question.lower():
            keyword = cand
            break

    summary = store.calculate_synthetic_summary(keyword=keyword)
    elapsed = time.time() - start

    answer = (
        f"**[가상 전표 집계 도구 결과]** (`{summary['file']}`)\n"
        f"- 검색 키워드: `{keyword or '전체'}`\n"
        f"- 매칭 건수: **{summary['matched_rows']}건**\n"
        f"- 합계 금액: **{summary['total_amount']:,}원** *(결정론적 도구 계산, LLM 숫자 생성 금지)*\n\n"
        "> ※ 시연용 가상 전표(`data/synthetic/`) 기준 집계 결과입니다."
    )
    logs = list(state.get("logs", [])) + [
        f"[tool_calc] 가상 전표 집계 완료: {summary['matched_rows']}건, {summary['total_amount']:,}원 ({elapsed:.2f}s)"
    ]
    metrics = dict(state.get("metrics", {}))
    metrics["tool_calc_time"] = elapsed

    return {
        "judgment": "INFO",
        "confidence": 0.95,
        "q_path": ["의도 분류 → 금액 계산(Tool Calling) → 가상 전표 결정론적 합산"],
        "answer": answer,
        "logs": logs,
        "metrics": metrics,
    }


def basic_query_node(state: AdvisorRAGState) -> dict:
    question = state["question"]
    logs = list(state.get("logs", [])) + ["[basic_query] 원본 질문을 그대로 검색 Query로 사용"]
    return {"search_queries": [question], "logs": logs}


def multi_query_node(state: AdvisorRAGState) -> dict:
    """원본 질문에 도메인 동의어·경계 표현을 더해 3개 확장 쿼리를 생성한다."""
    question = state["question"]
    start = time.time()
    llm = get_llm()
    queries: list[str] = []

    if llm is not None:
        try:
            from langchain_core.messages import HumanMessage, SystemMessage

            resp = llm.invoke(
                [
                    SystemMessage(
                        content=(
                            "정보보호 공시(IT/IS 투자액) 검색을 위해 사용자 질문을 의미는 같고 "
                            "표현이 다른 3개 검색 질문으로 변환하세요. 번호 없이 한 줄에 하나씩 출력하세요."
                        )
                    ),
                    HumanMessage(content=f"질문: {question}"),
                ]
            )
            raw = clean_answer(resp.content)
            queries = [line.strip("-•0123456789. ").strip() for line in raw.splitlines() if line.strip()][:3]
        except Exception:
            queries = []

    if not queries:
        # 로컬 결정론적 동의어 확장 폴백
        synonym_expansions = []
        if "에어컨" in question:
            synonym_expansions.append("전산실 항온항습기 냉방설비 IT 투자액 인정 기준")
        if "CCTV" in question.upper():
            synonym_expansions.append("물리적 보안 CCTV 정보보호 목적 증빙 IS IT 분류")
        if "회선" in question:
            synonym_expansions.append("보안관제 전용회선 IS 일반 인터넷회선비 IT 통신회선")
        if "냉장고" in question:
            synonym_expansions.append("생활가전 복리후생 설비 IT 자산 불인정 제외 기준")
        if "교육" in question:
            synonym_expansions.append("정보보호 교육훈련비 IS 인정 일반 직무교육 제외")
        if "AEO" in question.upper():
            synonym_expansions.append("AEO 수출입안전관리 인증 IT IS 공시 제외 FAQ Q76")
        if not synonym_expansions:
            synonym_expansions = [
                f"{question} 정보보호 공시 가이드라인 기준",
                f"{question} IT 투자액 IS 투자액 인정 불인정 조건",
            ]
        queries = synonym_expansions[:3]

    existing = list(state.get("search_queries") or [question])
    search_queries = list(dict.fromkeys(existing + queries))
    elapsed = time.time() - start

    logs = list(state.get("logs", [])) + [f"[multi_query] {len(queries)}개 확장 Query 생성 ({elapsed:.2f}s)"]
    metrics = dict(state.get("metrics", {}))
    metrics["multi_query_time"] = elapsed

    return {"multi_queries": queries, "search_queries": search_queries, "logs": logs, "metrics": metrics}


def hyde_node(state: AdvisorRAGState) -> dict:
    """HyDE: 질문에 답이 될 가상의 가이드라인 기준 문서를 생성해 검색 쿼리에 추가한다."""
    question = state["question"]
    start = time.time()
    llm = get_llm()
    hyde_doc = ""

    if llm is not None:
        try:
            from langchain_core.messages import HumanMessage, SystemMessage

            resp = llm.invoke(
                [
                    SystemMessage(
                        content=(
                            "다음 정보보호 공시 질문에 대한 답이 될 만한 가상의 KISA 가이드라인 설명을 "
                            "2문장으로 작성하세요. 검색 확장 전용입니다."
                        )
                    ),
                    HumanMessage(content=f"질문: {question}"),
                ]
            )
            hyde_doc = clean_answer(resp.content)
        except Exception:
            hyde_doc = ""

    if not hyde_doc:
        hyde_doc = f"정보보호 공시 가이드라인에 따라 '{question}' 항목은 IT/IS 인정 범위 및 목적 증빙 조건에 따라 분류한다."

    existing = list(state.get("search_queries") or [question])
    search_queries = existing + [hyde_doc]
    elapsed = time.time() - start

    logs = list(state.get("logs", [])) + [f"[hyde] 가상 기준 문서 생성 ({elapsed:.2f}s)"]
    metrics = dict(state.get("metrics", {}))
    metrics["hyde_time"] = elapsed

    return {
        "hypothetical_document": hyde_doc,
        "search_queries": search_queries,
        "logs": logs,
        "metrics": metrics,
    }


# ---------------------------------------------------------------- 검색 · 후처리 · 재순위 · 압축
def retrieval_node(state: AdvisorRAGState) -> dict:
    """다층 로컬 인덱스 검색: Layer 1 용어 매칭 + Layer 2/3 Metadata Filter Hybrid 검색."""
    question = state["question"]
    search_queries = state.get("search_queries") or [question]
    preset = state.get("filter_preset") or "with_criteria"
    start = time.time()

    store = get_store()
    matched_terms = state.get("matched_terms") or store.lookup_terms(question)
    raw_documents = store.search_chunks(search_queries, preset=preset, top_k=TOP_K_PER_QUERY * 2)

    elapsed = time.time() - start
    logs = list(state.get("logs", [])) + [
        f"[retrieval] preset={preset}, Query {len(search_queries)}개, 용어매칭 {len(matched_terms)}건, "
        f"후보 문서 {len(raw_documents)}개 ({elapsed:.2f}s)"
    ]
    metrics = dict(state.get("metrics", {}))
    metrics["retrieval_time"] = elapsed
    metrics["num_search_queries"] = len(search_queries)
    metrics["num_raw_documents"] = len(raw_documents)

    return {
        "matched_terms": matched_terms,
        "raw_documents": raw_documents,
        "logs": logs,
        "metrics": metrics,
    }


def post_processing_node(state: AdvisorRAGState) -> dict:
    """중복 제거 → 점수 필터 → 프리셋 무결성 재검증 → 상위 제한."""
    raw_documents = state.get("raw_documents", [])
    preset = state.get("filter_preset") or "with_criteria"
    start = time.time()

    seen: set[str] = set()
    deduped = []
    for d in raw_documents:
        key = d.get("chunk_id") or d.get("content", "")
        if key not in seen:
            seen.add(key)
            deduped.append(dict(d))

    if preset == "official_only":
        deduped = [d for d in deduped if d.get("doc_type") != "judgment_rule" and d.get("legal_status") == "current"]

    filtered = [d for d in deduped if float(d.get("score", 0.0)) >= SCORE_THRESHOLD]
    if not filtered:
        filtered = sorted(deduped, key=lambda d: float(d.get("score", 0.0)), reverse=True)[:POST_PROCESS_LIMIT]

    filtered.sort(key=lambda d: float(d.get("score", 0.0)), reverse=True)
    processed = filtered[:POST_PROCESS_LIMIT]

    elapsed = time.time() - start
    logs = list(state.get("logs", [])) + [
        f"[post_processing] {len(raw_documents)}개 → 중복제거 {len(deduped)}개 → 최종 {len(processed)}개 ({elapsed:.2f}s)"
    ]
    metrics = dict(state.get("metrics", {}))
    metrics["post_processing_time"] = elapsed
    metrics["num_unique_documents"] = len(deduped)
    metrics["num_processed_documents"] = len(processed)

    return {"processed_documents": processed, "logs": logs, "metrics": metrics}


def reranking_node(state: AdvisorRAGState) -> dict:
    """Cross-Encoder 재순위 또는 결정론적 조건·용어 가중 폴백."""
    question = state["question"]
    candidates = [dict(d) for d in state.get("processed_documents", [])]
    start = time.time()

    if not candidates:
        logs = list(state.get("logs", [])) + ["[reranking] 후보 문서 없음, 생략"]
        return {"reranked_documents": [], "logs": logs}

    model = get_reranker()
    if model is not None:
        pairs = [[question, d["content"]] for d in candidates]
        scores = model.predict(pairs)
        for d, s in zip(candidates, scores):
            d["rerank_score"] = float(s)
        reranked = sorted(candidates, key=lambda d: d["rerank_score"], reverse=True)[:RERANK_TOP_N]
        note = f"Cross-Encoder({RERANK_MODEL_NAME})로 {len(candidates)}개 재채점"
    else:
        # 공식 근거(current)와 HITL 승인 그림에 소폭 가중
        for d in candidates:
            bonus = 0.05 if d.get("legal_status") == "current" else 0.0
            if d.get("doc_type") == "figure" and d.get("hitl_status") in ("approved", "corrected"):
                bonus += 0.08
            d["rerank_score"] = round(float(d.get("score", 0.0)) + bonus, 4)
        reranked = sorted(candidates, key=lambda d: d["rerank_score"], reverse=True)[:RERANK_TOP_N]
        note = f"점수·신뢰도 가중 폴백으로 상위 {len(reranked)}개 선택"

    elapsed = time.time() - start
    logs = list(state.get("logs", [])) + [f"[reranking] {note} ({elapsed:.2f}s)"]
    metrics = dict(state.get("metrics", {}))
    metrics["reranking_time"] = elapsed
    metrics["num_reranked_documents"] = len(reranked)

    return {"reranked_documents": reranked, "logs": logs, "metrics": metrics}


def context_compression_node(state: AdvisorRAGState) -> dict:
    """최종 상위 문서에서 근거코드를 보존하며 컨텍스트를 압축한다."""
    question = state["question"]
    reranked = state.get("reranked_documents", [])
    docs_text = "\n\n".join(f"[{d['source']}]\n{d['content']}" for d in reranked)
    before_len = len(docs_text)
    start = time.time()

    compressed = docs_text
    llm = get_llm()
    if llm is not None and reranked:
        try:
            from langchain_core.messages import HumanMessage, SystemMessage

            resp = llm.invoke(
                [
                    SystemMessage(
                        content=(
                            "아래 참고 문서에서 질문 답변에 꼭 필요한 문장만 추출하세요. "
                            "문서에 없는 내용을 추가하지 말고 [출처] 및 EVD 코드를 반드시 유지하세요."
                        )
                    ),
                    HumanMessage(content=f"질문: {question}\n\n문서:\n{docs_text}"),
                ]
            )
            out = clean_answer(resp.content)
            if out:
                compressed = out
        except Exception:
            compressed = docs_text

    elapsed = time.time() - start
    logs = list(state.get("logs", [])) + [
        f"[context_compression] {before_len}자 → {len(compressed)}자 ({elapsed:.2f}s)"
    ]
    metrics = dict(state.get("metrics", {}))
    metrics["compression_time"] = elapsed
    metrics["context_len_before"] = before_len
    metrics["context_len_after"] = len(compressed)

    return {"compressed_context": compressed, "logs": logs, "metrics": metrics}


# ---------------------------------------------------------------- 2단계 조건부 Edge: 근거 검증 · 충돌 탐지
def verify_evidence_node(state: AdvisorRAGState) -> dict:
    """근거코드 존재 여부, 법적 지위 충돌, 조건부(P/GREY) 여부를 검증한다."""
    question = state["question"]
    input_type = state.get("input_type", "sentence")
    intent = state.get("intent", "item_classify")
    matched_terms = state.get("matched_terms") or []
    docs = state.get("reranked_documents") or []
    start = time.time()

    evidence_codes = list(state.get("evidence_codes") or [])
    for d in docs:
        code = d.get("evd_code")
        if code and code not in evidence_codes:
            evidence_codes.append(code)

    conflicts: list[str] = []
    judgments_found = set()
    for m in matched_terms:
        judgments_found.add((m.get("it_judgment"), m.get("is_judgment")))
    if len(judgments_found) >= 2:
        conflicts.append("복수 용어 패턴의 IT/IS 판정이 서로 다릅니다(항목 분리 검토 필요).")

    # 최신 개정 확인 필요 여부 (S-08 인터넷 검색 승인 게이트 연계)
    needs_web = bool(re.search(r"(최신|2027|개정안|행정예고|올해\s*일정)", question))
    web_draft = "KISA 정보보호 공시 가이드라인 개정 일정" if needs_web else ""

    # 판정·신뢰도 산출
    judgment = "GREY"
    confidence = 0.55
    q_path: list[str] = []
    rejected: list[str] = []
    counterexample = ""
    clarify_options: list[str] = []

    if not evidence_codes:
        judgment = "UNK"
        confidence = 0.25
        q_path = ["근거 검증 → 등록된 EVD/COM 근거코드 없음 → 확정 금지(UNK 보류)"]
        clarify_options = ["구체적인 품목명·계정과목·설치 장소를 포함해 다시 질문해 주세요."]
    elif input_type == "single_word":
        judgment = "GREY"
        confidence = 0.72
        term_names = ", ".join(m["term"] for m in matched_terms) or question
        q_path = [
            f"입력 유형: 단일 단어('{term_names}') → 하나로 확정하지 않고 조건별 분류표 제시",
        ]
        clarify_options = [
            f"{question}을(를) 서버실/정보보호 자산 보안 목적으로 사용하는 경우",
            f"{question}을(를) 일반 사무실·시설 관리 목적으로 사용하는 경우",
        ]
    elif intent == "system_info":
        judgment = "INFO"
        confidence = 0.88
        q_path = ["의도 분류: 제도 질문 → official_only 공식 문서(current) 근거 인용"]
    else:
        q_low = question.lower()
        if "스마트냉장고" in q_low or "구내식당" in q_low or "aeo" in q_low:
            judgment = "NOT"
            confidence = 0.93
            q_path = [
                "Q1 특정 가능? → 예",
                "Q2 대문(IT 투자 해당)? → 아니오 (생활가전·무관 인증 제외)",
                "Q5 코드 확정 → NOT (공시 제외)",
            ]
            rejected = ["IT/IS 제외 사유: 정보기술·정보보호 핵심 활동과 무관한 복리후생/일반 인증 비용"]
            counterexample = "반례: 전산실 전용 보안·모니터링 설비나 ISMS-P·ISO27001 인증비라면 IS/IT 검토 대상입니다."
        elif "보안관제" in q_low and "인터넷회선" in q_low:
            judgment = "IS"
            confidence = 0.91
            q_path = [
                "Q1 특정 가능? → 예 (복합 비교 질의)",
                "Q2 대문(IT)? → 둘 다 예",
                "Q3 안방(IS)? → 보안관제 전용회선=예(IS), 일반 인터넷회선비=아니오(IT만)",
            ]
            rejected = ["일반 인터넷회선비는 보안 전용 목적이 아니므로 IS 탈락 → IT로 분류"]
            counterexample = "반례: 보안관제와 일반 업무 트래픽이 혼용되어 분리가 불가능하면 보수적으로 IT로만 분류합니다."
        elif "정보보호" in q_low and "교육" in q_low:
            judgment = "IS"
            confidence = 0.92
            q_path = [
                "Q1 특정 가능? → 예",
                "Q2 대문(IT)? → 예",
                "Q3 안방(IS)? → 예 (정보보호 전문·인식제고 교육)",
            ]
            rejected = ["일반 직무교육·어학·법정의무(성희롱 등) 교육은 IT/IS 모두 탈락(NOT)"]
            counterexample = "반례: 보안 주제가 없는 일반 사내 직무교육비는 공시 투자액에서 제외됩니다."
        elif "cctv" in q_low:
            if "증빙" in q_low and ("서버실" in q_low or "전산실" in q_low or "정보보호" in q_low):
                judgment = "IS"
                confidence = 0.89
                q_path = ["Q1 특정 가능 → Q2 IT=Y → Q3 정보보호 목적 증빙 가능 → IS 인정"]
            else:
                judgment = "GREY"
                confidence = 0.70
                q_path = [
                    "Q1 특정 가능? → 예 (CCTV)",
                    "Q2 대문(IT)? → 예 (일반 물리보안 시 IT 검토)",
                    "Q3 안방(IS)? → 보류(P): 정보보호 자산 보안 목적 증빙 여부 확인 필요",
                ]
                clarify_options = [
                    "전산실·정보보호 자산 보호 목적이며 계약서/설치도면 증빙이 가능한 경우 (→ IS)",
                    "목적 증빙이 어렵거나 일반 시설 출입 관리용인 경우 (→ IT만 인정 또는 제외)",
                ]
            rejected = ["영상촬영·음향·소방설비는 전산실용이라도 불인정"]
            counterexample = "반례: 정보보호 목적 증빙이 없으면 IS에서 제외되고 IT로만 인정됩니다(가이드라인 p.60)."
        elif "에어컨" in q_low:
            if "서버실" in q_low or "전산실" in q_low:
                judgment = "IT"
                confidence = 0.84
                q_path = [
                    "Q1 특정 가능? → 예 (서버실 에어컨)",
                    "Q2 대문(IT)? → 예 (전산장비 가동 유지 목적 항온항습·냉방 증빙 시 IT 검토)",
                    "Q3 안방(IS)? → 아니오 (보안 기능 없음 → IT만)",
                ]
                rejected = ["IS 탈락: 정보보호 전용 기능이 아님", "NOT 탈락: 사무실 냉방이 아닌 서버실 전용 설비"]
                counterexample = "반례: 일반 사무실·회의실에 설치한 에어컨이면 IT 투자액에서도 제외(NOT)됩니다."
            else:
                judgment = "GREY"
                confidence = 0.55
                q_path = ["Q1 설치 장소 불명 → 서버실 전용 여부 확인 필요(GREY 보류)"]
                clarify_options = [
                    "서버실(전산실) 전용 항온항습·냉방설비인 경우",
                    "일반 사무실·공용공간 냉난방용인 경우",
                ]
        else:
            # 일반 근거 존재 시 첫 매칭 용어 또는 INFO 반환
            if matched_terms and matched_terms[0].get("is_judgment") == "Y":
                judgment = "IS"
                confidence = 0.82
            elif matched_terms and matched_terms[0].get("it_judgment") == "Y":
                judgment = "IT"
                confidence = 0.82
            else:
                judgment = "INFO" if docs else "GREY"
                confidence = 0.76 if docs else 0.40
            q_path = [f"근거 {len(evidence_codes)}건 검증 완료 → {judgment}"]

    elapsed = time.time() - start
    logs = list(state.get("logs", [])) + [
        f"[verify_evidence] judgment={judgment}, confidence={confidence:.2f}, "
        f"evd={len(evidence_codes)}건, conflicts={len(conflicts)}건 ({elapsed:.2f}s)"
    ]
    metrics = dict(state.get("metrics", {}))
    metrics["verify_time"] = elapsed

    return {
        "evidence_codes": evidence_codes,
        "conflicts": conflicts,
        "judgment": judgment,
        "confidence": confidence,
        "q_path": q_path,
        "rejected_alternatives": rejected,
        "counterexample": counterexample,
        "clarify_options": clarify_options,
        "needs_web_search": needs_web,
        "web_search_draft": web_draft,
        "logs": logs,
        "metrics": metrics,
    }


def route_after_verify(state: AdvisorRAGState) -> str:
    """2단계 조건부 Edge: 근거 부족·충돌·보류(GREY/UNK) 시 grey_hold로 분기."""
    if state.get("judgment") in ("GREY", "UNK") or not state.get("evidence_codes"):
        return "grey_hold"
    return "generate_answer"


# ---------------------------------------------------------------- 최종 답변 · 보류 · 결과 노드
def _format_citations(state: AdvisorRAGState) -> str:
    docs = state.get("reranked_documents") or []
    codes = state.get("evidence_codes") or []
    lines = []
    for d in docs:
        tag = "[자체 기준]" if d.get("doc_type") == "judgment_rule" else "[공식 근거]"
        if d.get("legal_status") == "reference":
            tag = "[참고·실무교육]"
        if d.get("doc_type") == "figure" and d.get("hitl_status") in ("approved", "corrected"):
            tag = "[그림 HITL 검증완료]"
        lines.append(f"- {tag} {d.get('source', d.get('evd_code', ''))}")
    if not lines and codes:
        for c in codes:
            lines.append(f"- [{c}]")
    return "\n".join(lines) if lines else "- (등록된 근거 없음)"


def generate_answer_node(state: AdvisorRAGState) -> dict:
    """검증된 근거코드만을 인용해 최종 답변을 생성한다."""
    question = state["question"]
    context = state.get("compressed_context", "")
    judgment = state.get("judgment", "INFO")
    citations = _format_citations(state)
    start = time.time()

    llm_answer = ""
    llm = get_llm()
    if llm is not None and context:
        try:
            from langchain_core.messages import HumanMessage, SystemMessage

            resp = llm.invoke(
                [
                    SystemMessage(
                        content=(
                            "당신은 정보보호 공시 판별 Advisor입니다. 제공된 참고 문서의 근거만 사용해 "
                            "한국어로 간결히 답하세요. 문서에 없는 내용은 추측하지 말고, "
                            "'자체 기준'과 '공식 근거(EVD 코드)'를 명확히 구분해 표기하세요."
                        )
                    ),
                    HumanMessage(content=f"질문: {question}\n예비 판정: {judgment}\n\n참고 근거:\n{context}"),
                ]
            )
            llm_answer = clean_answer(resp.content)
        except Exception:
            llm_answer = ""

    if llm_answer:
        answer = f"{llm_answer}\n\n**인용 근거**\n{citations}"
    else:
        summary_lines = [d["content"] for d in (state.get("reranked_documents") or [])[:2]]
        body = "\n".join(f"- {line}" for line in summary_lines) if summary_lines else "근거 문서를 확인해 주세요."
        answer = (
            f"**판별 결과: `{judgment}`** (신뢰도 {state.get('confidence', 0.8):.0%})\n\n"
            f"{body}\n\n"
            f"**인용 근거**\n{citations}"
        )
        if state.get("counterexample"):
            answer += f"\n\n**반례 참고**: {state['counterexample']}"

    elapsed = time.time() - start
    logs = list(state.get("logs", [])) + [f"[generate_answer] 확정 답변 생성 ({elapsed:.2f}s)"]
    metrics = dict(state.get("metrics", {}))
    metrics["generation_time"] = elapsed
    return {"answer": answer, "logs": logs, "metrics": metrics}


def grey_hold_node(state: AdvisorRAGState) -> dict:
    """근거 부족·충돌·조건부(P) 항목에 대해 조건별 분류표 및 되묻기 HITL 안내를 생성한다."""
    question = state["question"]
    judgment = state.get("judgment", "GREY")
    matched = state.get("matched_terms") or []
    citations = _format_citations(state)
    options = state.get("clarify_options") or []
    start = time.time()

    lines = [f"**판별 상태: `{judgment}` (사람 확인 · 조건 보완 필요)**\n"]
    if matched:
        lines.append("| 용어 | 기준ID | IT | IS | 적용 조건 |")
        lines.append("| :--- | :--- | :---: | :---: | :--- |")
        for m in matched:
            lines.append(
                f"| {m['term']} | `{m['criterion_id']}` | {m['it_judgment']} | {m['is_judgment']} | {m['condition']} |"
            )
        lines.append("")
    else:
        lines.append(f"'{question}'에 대해 확정 가능한 등록 근거가 부족하거나 조건 확인이 필요합니다.\n")

    if options:
        lines.append("**추가 확인 선택지 (HITL)**")
        for opt in options:
            lines.append(f"- {opt}")
        lines.append("")

    if state.get("conflicts"):
        lines.append("**충돌 경고**")
        for c in state["conflicts"]:
            lines.append(f"- {c}")
        lines.append("")

    lines.append("**관련 근거**\n" + citations)
    answer = "\n".join(lines)

    elapsed = time.time() - start
    logs = list(state.get("logs", [])) + [f"[grey_hold] {judgment} 보류 및 되묻기 안내 생성 ({elapsed:.2f}s)"]
    metrics = dict(state.get("metrics", {}))
    metrics["generation_time"] = elapsed
    return {"answer": answer, "logs": logs, "metrics": metrics}


def show_result_node(state: AdvisorRAGState) -> dict:
    metrics = dict(state.get("metrics", {}))
    total_time = sum(v for k, v in metrics.items() if k.endswith("_time"))
    metrics["total_time"] = round(total_time, 3)
    log_line(
        f"[show_result] type={state.get('input_type')} intent={state.get('intent')} "
        f"judgment={state.get('judgment')} evd={len(state.get('evidence_codes') or [])} ({total_time:.2f}s)"
    )
    return {"metrics": metrics}


# ---------------------------------------------------------------- 순수 Python 폴백 그래프 (CI/경량 환경용)
class FallbackCompiledGraph:
    """langgraph 미설치 환경에서도 StateGraph와 동일한 invoke/ainvoke/stream 인터페이스를 제공한다."""

    def __init__(
        self,
        nodes: dict[str, Callable[[AdvisorRAGState], dict]],
        edges: dict[str, str],
        cond_edges: dict[str, tuple[Callable[[AdvisorRAGState], str], dict[str, str]]],
        start_node: str,
    ) -> None:
        self.nodes = nodes
        self.edges = edges
        self.cond_edges = cond_edges
        self.start_node = start_node

    def _next_node(self, current: str, state: AdvisorRAGState) -> str | None:
        if current in self.cond_edges:
            router, mapping = self.cond_edges[current]
            key = router(state)
            target = mapping[key]
            return None if target == "__END__" else target
        target = self.edges.get(current, "__END__")
        return None if target == "__END__" else target

    def stream(self, state: AdvisorRAGState, stream_mode: list[str] | None = None):
        modes = stream_mode or ["values"]
        cur_state: AdvisorRAGState = dict(state)
        current: str | None = self.start_node

        while current is not None:
            update = self.nodes[current](cur_state)
            if isinstance(update, dict):
                cur_state.update(update)
            if "updates" in modes:
                yield ("updates", {current: update})
            if "values" in modes:
                yield ("values", dict(cur_state))
            current = self._next_node(current, cur_state)

    def invoke(self, state: AdvisorRAGState) -> AdvisorRAGState:
        final = dict(state)
        for mode, chunk in self.stream(state, stream_mode=["values"]):
            if mode == "values":
                final = chunk
        return final

    async def ainvoke(self, state: AdvisorRAGState) -> AdvisorRAGState:
        return self.invoke(state)


# ---------------------------------------------------------------- LangGraph 구성
def build_graph():
    """LangGraph StateGraph를 컴파일한다(미설치 환경은 동일 구조의 폴백 그래프 반환)."""
    nodes: dict[str, Callable[[AdvisorRAGState], dict]] = {
        "analyze_query": analyze_query_node,
        "term_lookup": term_lookup_node,
        "clarify": clarify_node,
        "tool_calc": tool_calc_node,
        "basic_query": basic_query_node,
        "multi_query": multi_query_node,
        "hyde": hyde_node,
        "retrieval": retrieval_node,
        "post_processing": post_processing_node,
        "reranking": reranking_node,
        "context_compression": context_compression_node,
        "verify_evidence": verify_evidence_node,
        "generate_answer": generate_answer_node,
        "grey_hold": grey_hold_node,
        "show_result": show_result_node,
    }

    cond_analyze_map = {
        "clarify": "clarify",
        "tool_calc": "tool_calc",
        "term_lookup": "term_lookup",
        "basic_query": "basic_query",
        "multi_query": "multi_query",
        "hyde": "hyde",
    }
    cond_multi_map = {"hyde": "hyde", "retrieval": "retrieval"}
    cond_term_map = {"verify_evidence": "verify_evidence", "retrieval": "retrieval"}
    cond_verify_map = {"generate_answer": "generate_answer", "grey_hold": "grey_hold"}

    try:
        from langgraph.graph import END, START, StateGraph

        graph = StateGraph(AdvisorRAGState)
        for name, fn in nodes.items():
            graph.add_node(name, fn)

        graph.add_edge(START, "analyze_query")
        graph.add_conditional_edges("analyze_query", route_after_analyze, cond_analyze_map)
        graph.add_conditional_edges("multi_query", route_after_multi_query, cond_multi_map)
        graph.add_conditional_edges("term_lookup", route_after_term_lookup, cond_term_map)
        graph.add_conditional_edges("verify_evidence", route_after_verify, cond_verify_map)

        graph.add_edge("clarify", "show_result")
        graph.add_edge("tool_calc", "show_result")
        graph.add_edge("basic_query", "retrieval")
        graph.add_edge("hyde", "retrieval")
        graph.add_edge("retrieval", "post_processing")
        graph.add_edge("post_processing", "reranking")
        graph.add_edge("reranking", "context_compression")
        graph.add_edge("context_compression", "verify_evidence")
        graph.add_edge("generate_answer", "show_result")
        graph.add_edge("grey_hold", "show_result")
        graph.add_edge("show_result", END)
        return graph.compile()
    except ImportError:
        static_edges = {
            "clarify": "show_result",
            "tool_calc": "show_result",
            "basic_query": "retrieval",
            "hyde": "retrieval",
            "retrieval": "post_processing",
            "post_processing": "reranking",
            "reranking": "context_compression",
            "context_compression": "verify_evidence",
            "generate_answer": "show_result",
            "grey_hold": "show_result",
            "show_result": "__END__",
        }
        cond_edges = {
            "analyze_query": (route_after_analyze, cond_analyze_map),
            "multi_query": (route_after_multi_query, cond_multi_map),
            "term_lookup": (route_after_term_lookup, cond_term_map),
            "verify_evidence": (route_after_verify, cond_verify_map),
        }
        return FallbackCompiledGraph(nodes, static_edges, cond_edges, start_node="analyze_query")


def describe_runtime() -> dict[str, Any]:
    return {
        "ollama_model": OLLAMA_MODEL,
        "rerank_model": RERANK_MODEL_NAME,
        "bundle_version": get_store().bundle_version,
    }
