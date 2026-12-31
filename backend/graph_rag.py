"""This ISIT Advisor LangGraph 기반 고급 RAG 그래프 (graph_rag.py)

교육 실습의 AdvancedRAG_All_Graph2_auto.py 노드·에지·상태 구조를 재사용하고,
정보보호 공시 판별 도메인의 2단계 조건부 Edge를 적용한다:
  - 1단계 Edge: 입력 유형 판별(단일단어/복합명사/문장/모호) + 의도 분류(제도/기준/항목판별/계산)
  - 2단계 Edge: 근거 검증·충돌 탐지 → 확정 답변(generate_answer) vs 보류(grey_hold)
"""

from __future__ import annotations

import os
import re
import time
from typing import Any, Callable, TypedDict

from advisor_common import (
    MODEL as OLLAMA_MODEL,
    clean_answer,
    get_llm,
    log_line,
)
from rag_store import get_store, judgment_label
from response_policy import clarification_choices
from build_db.presets import matches_preset
from account_match import find_account_match, is_account_name
from faq_conclusion import get_faq_conclusion
from faq_match import find_faq_match, format_faq_answer, subject_of
from semantic_match import SEMANTIC_CONFIDENCE, find_semantic_match

RERANK_MODEL_NAME = os.environ.get("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
USE_RERANKER = os.environ.get("USE_RERANKER", "false").lower() in ("1", "true", "yes", "on")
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
    if not USE_RERANKER:
        return None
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
    prepared_analysis: dict
    question: str
    input_type: str               # single_word | compound_noun | sentence | ambiguous
    intent: str                   # system_info | criteria_info | item_classify | calc_tool
    route: str                    # rag | term_lookup | clarify | tool_calc | faq
    search_strategy: str          # basic | multi_query | hyde | hybrid | none
    filter_preset: str            # official_only | with_criteria | with_reference
    matched_terms: list[dict]
    account: dict                 # 제외 계정과목 판정 (없으면 빈 dict)
    faq: dict                     # 같은 질문의 FAQ와 주체 비교 결과 (없으면 빈 dict)
    semantic: dict                # 사전 미등록 품목의 유사 용어 판정 (없으면 빈 dict)
    candidates: list[dict]        # 기준표 후보 (criterion_id·IT/IS 판정·확인조건·근거코드)
    items: list[dict]             # 항목(용어)별 판정
    reference_codes: list[str]    # 참고 근거(실무교육) — 확정 근거 아님
    multi_queries: list[str]
    multi_query_source: str
    hypothetical_document: str
    hyde_source: str
    search_queries: list[str]
    raw_documents: list[dict]
    processed_documents: list[dict]
    dropped_post_docs: list[dict]
    reranked_documents: list[dict]
    dropped_rerank_docs: list[dict]
    rerank_method: str
    compressed_context: str
    compression_stats: dict
    evidence_codes: list[str]
    conflicts: list[str]
    judgment: str                 # IT | IS | NOT | SPLIT | GREY | UNK | INFO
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
        "account": {},
        "faq": {},
        "semantic": {},
        "candidates": [],
        "items": [],
        "reference_codes": [],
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
_CALC_HINT_RE = re.compile(r"(합계|총액|얼마(?!나\s*(?:인정|포함|반영|해당))|계산(?!서)|집계|전표\s*합)")
_SYSTEM_HINT_RE = re.compile(r"(공시\s*제도|의무\s*대상|공시\s*일정|제출\s*기한|미공시|허위공시|과태료|개정\s*시기|6월\s*30일)")
_CRITERIA_HINT_RE = re.compile(r"(차이는|기준은|원칙|산정\s*방법|증빙\s*기준|분류\s*기준)")
# 문의(가이드라인 검색)와 판별(IT·IS 판정)을 답변 유형으로 구분하는 단서
# 1) 자료·서식·방법·이유를 묻는 말: 판별 표현이 함께 있어도 문의로 본다
_INQUIRY_STRONG_RE = re.compile(
    r"((어떤|무슨|어느)\s*(형태의?\s*|종류의?\s*)?(자료|서류|증빙|인증서|양식|서식|방식|식으로|절차)"
    r"|(자료|서류|증빙|양식|절차)\S*\s*(무엇|뭐|뭔|필요|있어야|제출)"
    r"|어떻게\s*(산정|산출|계산|작성|기재|제출|지정|신고|준비)"
    r"|(산정|산출|계산|작성|기재|제출|신고)\S*\s*(방법|어떻게)"
    r"|이유는|이유가|왜\s|제출해도|비식별)"
)
# 2) IT·IS 인정 여부를 묻는 말
_JUDGE_RE = re.compile(
    r"(인정|포함|해당|들어가|볼\s*수|보아야|봐야|분류|계상|산입|잡아야|추가할\s*수|산정할\s*수|(투자|자산|비용|IT|IS)\s*(인가|인지|이야|야\?|맞))"
)
# 3) 판별 표현이 있어도 대상이 투자 항목이 아니라 인력 수·지정 현황·인증 실적·검증 절차인 경우
_NON_ITEM_TOPIC_RE = re.compile(
    r"(임직원\s*수|일용직|하청|CISO|CPO|투입\s*공수|투입\s*인원|인증\s*실적|인증\s*내용|인증\s*수수료|사전\s*점검|검증\s*(대상|기간|내용|데이터)"
    r"|활동(에|으로|을))",
    re.IGNORECASE,
)
_ITEM_TARGET_RE = re.compile(r"(투자|자산|비용|구입비|인건비|이용료|사용료)")
# 4) 판별 표현이 없을 때만 문의로 보는 약한 단서
_INQUIRY_WEAK_RE = re.compile(
    r"(산정|산출|제출|신고|날인|표기|표시|기재|작성|절차|방법|기간(?!통신)|기한|언제|누가|누구|필수|의무|검증|사전\s*점검|공시\S*\s*해야|공시해도)"
)


def is_guideline_inquiry(question: str) -> bool:
    """IT·IS 판정이 아니라 제도·절차·자료·산정 방법의 설명을 원하는 문의인지 판단한다."""
    if _INQUIRY_STRONG_RE.search(question):
        return True
    if _NON_ITEM_TOPIC_RE.search(question) and not _ITEM_TARGET_RE.search(question):
        return True
    if _CALC_HINT_RE.search(question):
        return False
    return not _JUDGE_RE.search(question) and bool(_INQUIRY_WEAK_RE.search(question))


_AMBIGUOUS_RE = re.compile(r"^(이거\s*돼요\??|비용은요\??|자산인가요\??|보안인가요\??|이것도\s*되나요\??)$")
AMBIGUOUS_MAX_LEN = 15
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

    # 짧은 질문인데 사전 용어·제도·계산·기준 단서가 모두 없으면 추측하지 않고 되묻는다
    if (
        len(q) <= AMBIGUOUS_MAX_LEN
        and not get_store().lookup_terms(q)
        and not (_SYSTEM_HINT_RE.search(q) or _CALC_HINT_RE.search(q) or _CRITERIA_HINT_RE.search(q))
        and not (_SENTENCE_END_RE.search(q) and is_guideline_inquiry(q))
    ):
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
    # 제도·절차·자료 문의는 판정하지 않고 가이드라인·FAQ를 검색한다 (금액 계산·판별보다 먼저 확인)
    if _SYSTEM_HINT_RE.search(q) or is_guideline_inquiry(q):
        return {
            "input_type": "sentence",
            "intent": "system_info",
            "route": "rag",
            "strategy": "basic",
            "preset": "official_only",
        }

    if _CALC_HINT_RE.search(q):
        return {
            "input_type": "sentence",
            "intent": "calc_tool",
            "route": "tool_calc",
            "strategy": "none",
            "preset": "with_criteria",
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
    if state.get("prepared_analysis"):
        return state["prepared_analysis"]
    question = state["question"]
    start = time.time()

    info = classify_input_and_intent(question)
    preset = state.get("filter_preset") or info["preset"]
    if "참고" in question or "실무교육" in question:
        preset = "with_reference"
    elif info["intent"] == "system_info" and preset == "with_criteria":
        # 화면은 기본 프리셋(with_criteria)을 항상 보내므로, 문의에서는 자체 기준을 빼고 공식 근거만 검색한다
        preset = "official_only"

    # 사전으로 특정되지 않으면 제외 계정과목을 먼저 보고, 그다음 벡터가 비슷한 사전 용어로 판정을 시도한다
    account: dict = {}
    semantic: dict = {}
    faq = (find_faq_match(get_store(), question) or {}) if info["input_type"] == "sentence" else {}
    if faq:
        info = {**info, "route": "faq", "strategy": "none"}
    elif info["intent"] == "item_classify":
        store = get_store()
        resolved = store.resolve_candidates(store.lookup_terms(question))
        if not resolved["candidates"]:
            vetoed = {v["criterion_id"] for v in resolved["vetoed"]}
            account = find_account_match(store, question, vetoed) or {}
            if not account and not is_account_name(store, question):
                semantic = find_semantic_match(store, question, vetoed) or {}
        if (account or semantic) and info["route"] == "clarify":
            info = {
                **info,
                "input_type": "compound_noun" if " " in question.strip() else "single_word",
                "route": "term_lookup",
                "strategy": "basic",
            }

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
        "account": account,
        "faq": faq,
        "semantic": semantic,
        "logs": logs,
        "metrics": metrics,
    }


# ---------------------------------------------------------------- 1단계 조건부 Edge
def route_after_analyze(state: AdvisorRAGState) -> str:
    route = state.get("route", "rag")
    if route == "faq":
        return "faq_answer"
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
    """Layer 1 용어 사전 정확·최장일치 조회 → 기준 후보와 연결 근거(EVD) 원문을 붙인다."""
    question = state["question"]
    preset = state.get("filter_preset") or "with_criteria"
    start = time.time()
    store = get_store()
    matched = store.lookup_terms(question)
    resolved = store.resolve_candidates(matched)
    docs = _evidence_docs(store, resolved["candidates"], preset)

    elapsed = time.time() - start
    logs = list(state.get("logs", [])) + [
        f"[term_lookup] 사전 매칭 {len(matched)}건 → 기준 후보 {len(resolved['candidates'])}건, "
        f"제외 규칙 {len(resolved['vetoed'])}건 ({elapsed:.2f}s)"
    ]
    metrics = dict(state.get("metrics", {}))
    metrics["term_lookup_time"] = elapsed

    return {
        "matched_terms": matched,
        "search_queries": [question],
        "reranked_documents": docs if state.get("input_type") == "single_word" else [],
        "logs": logs,
        "metrics": metrics,
    }


def clarify_node(state: AdvisorRAGState) -> dict:
    """모호한 질의에 대해 추측하지 않고 되묻기 선택지(HITL)를 제시한다."""
    question = state["question"]
    options = [query for _, query in clarification_choices(question, []).values()]
    answer = f"**{question}**에 대해 어떤 내용을 확인할까요?"
    logs = list(state.get("logs", [])) + ["[clarify] 모호한 입력 감지 → 되묻기 선택지 제시(HITL)"]
    return {
        "judgment": "GREY",
        "confidence": 0.30,
        "clarify_options": options,
        "q_path": ["Q1 특정 가능? → 아니오 (사전 미등록·맥락 부족 → 되묻기 HITL)"],
        "answer": answer,
        "logs": logs,
    }


_EVD_CODE_RE = re.compile(r"\[*\s*(EVD-[A-Za-z0-9-]+)\s*\]*")
# LLM이 IT·IS 약어를 반대로 풀어 쓰지 않도록 판정의 뜻을 문장으로 넘긴다
_JUDGMENT_MEANING = {
    "IT": "정보기술 투자로 인정된다. 정보보호 투자로는 인정되지 않는다.",
    "IS": "정보보호 투자로 인정된다. 정보기술 투자에도 포함된다.",
    "NOT": "정보기술 투자와 정보보호 투자 어느 쪽으로도 인정되지 않는다.",
    "SPLIT": "항목마다 판정이 다르다. 표의 항목별 판정을 따른다.",
}


def drop_unknown_codes(text: str) -> str:
    """LLM이 지어낸 근거코드(근거 원장에 없는 EVD 코드)를 답변에서 지운다."""
    store = get_store()
    return _EVD_CODE_RE.sub(lambda m: m.group(0) if store.has_evidence(m.group(1)) else "", text).strip()


def faq_answer_node(state: AdvisorRAGState) -> dict:
    """FAQ와 같은 질문: 주체가 같으면 원문 그대로, 다르면 로컬 LLM 추정, 없으면 되묻는다."""
    question = state["question"]
    faq = state["faq"]
    start = time.time()
    store = get_store()
    faq_doc = store.evidence_doc(faq["evd_code"])
    docs = [faq_doc]
    quote = f"**FAQ 원문** — {faq_doc['source']}\n\n> **Q. {faq['faq_question']}**\n>\n{format_faq_answer(faq['faq_answer'])}"
    update: dict[str, Any] = {}

    if faq["mode"] == "same":
        conclusion = get_faq_conclusion(faq["evd_code"], faq["faq_question"], faq["faq_answer"])
        if conclusion is not None:
            judgment, confidence = conclusion["judgment"], 0.9
            q_path = [f"FAQ에 같은 질문이 있음 → {faq['evd_code']} 결론({conclusion['label']}) + 원문으로 답변 (LLM이 고쳐 쓰지 않음)"]
            answer = f"{conclusion['line']}\n\n{quote}"
        else:
            judgment, confidence = "INFO", 0.9
            q_path = [f"FAQ에 같은 질문이 있음 → {faq['evd_code']} 원문으로 답변 (LLM이 고쳐 쓰지 않음)"]
            answer = quote
    elif faq["mode"] == "unknown":
        judgment, confidence = "GREY", 0.3
        q_path = [f"FAQ에 같은 질문이 있음({faq['evd_code']}) → 사업자 유형에 따라 답이 다름 → 유형 확인 필요"]
        update["clarify_options"] = [f"기간통신사업자의 경우, {faq['core']}", f"일반 기업의 경우, {faq['core']}"]
        answer = (
            "**사업자 유형을 확인해 주세요.** 이 질문은 기간통신사업자인지 일반 기업인지에 따라 답이 달라질 수 있습니다. "
            f"아래 FAQ는 **기간통신사업자** 기준의 질문입니다.\n\n{quote}"
        )
    else:
        judgment, confidence = "INFO", 0.5
        subject = faq["subject"]
        found = store.search_chunks([f"{subject} {faq['core']}", faq["core"]], preset="official_only", top_k=RERANK_TOP_N)
        docs = _dedupe_docs([faq_doc, *found])
        q_path = [
            f"FAQ에 같은 질문이 있지만({faq['evd_code']}) 기간통신사업자 기준 → '{subject}'에 그대로 적용할 수 없음",
            "공식 근거를 바탕으로 로컬 LLM이 추정 → 사람 확인 필요, 필요하면 승인 후 외부 검색(S-08)",
        ]
        # 검색어는 공개된 FAQ 문구로만 만들어 사용자가 적은 회사 이름이 나가지 않게 한다
        update["needs_web_search"] = True
        update["web_search_draft"] = f"정보보호 공시 일반 기업 {faq['core']}"
        estimate = _estimate_for_subject(question, subject, docs)
        if not estimate:
            judgment, confidence = "GREY", 0.3
            estimate = "로컬 LLM을 사용할 수 없어 추정하지 못했습니다. 아래 FAQ 원문을 참고해 직접 확인해 주세요."
        answer = (
            f"> ⚠️ **로컬 LLM 추정 · 사람 확인 필요** — 같은 내용의 FAQ는 기간통신사업자 기준이라 "
            f"'{subject}'에는 답이 다를 수 있습니다.\n\n{estimate}\n\n{quote}"
        )

    citations = _format_citations({"reranked_documents": docs})
    elapsed = time.time() - start
    logs = list(state.get("logs", [])) + [f"[faq_answer] {faq['evd_code']} mode={faq['mode']} ({elapsed:.2f}s)"]
    metrics = dict(state.get("metrics", {}))
    metrics["generation_time"] = elapsed
    return {
        **update,
        "judgment": judgment,
        "confidence": confidence,
        "q_path": q_path,
        "reranked_documents": docs,
        "evidence_codes": [d["evd_code"] for d in docs if d.get("evd_code")],
        "answer": f"{answer}\n\n**인용 근거**\n{citations}",
        "logs": logs,
        "metrics": metrics,
    }


def _estimate_for_subject(question: str, subject: str, docs: list[dict]) -> str:
    """기간통신사업자용 FAQ를 다른 주체의 질문에 맞게 해석한다. LLM이 없으면 빈 문자열."""
    llm = get_llm()
    if llm is None:
        return ""
    context = "\n\n".join(f"[{d['source']}]\n{d['content']}" for d in docs)
    try:
        from langchain_core.messages import HumanMessage, SystemMessage

        resp = llm.invoke(
            [
                SystemMessage(
                    content=(
                        "당신은 정보보호 공시 안내 Advisor입니다. 질문한 주체는 기간통신사업자가 아닙니다. 제공된 근거만 사용해 답하세요.\n"
                        "1. 근거에서 '일반사업자'에 해당하는 내용과, 주체를 밝히지 않은 공통 내용을 찾아 답하세요. "
                        "구축과 임차처럼 경우가 나뉘면 빠뜨리지 말고 경우별로 한 줄씩 쓰고, 제외되는 항목도 적으세요.\n"
                        "2. '기간통신사업자'에게만 적용되는 비율·자료·예외는 이 주체에 적용하지 마세요.\n"
                        "3. 이 주체에 대한 설명이 근거에 없는 부분은 '근거에서 확인되지 않음'이라고 쓰세요.\n"
                        "4. 한국어로 5문장 이내로 쓰고, 근거코드는 적지 마세요. 근거 목록은 따로 표시됩니다."
                    )
                ),
                HumanMessage(content=f"질문 주체: {subject}\n질문: {question}\n\n근거:\n{context}"),
            ]
        )
        return drop_unknown_codes(clean_answer(resp.content))
    except Exception:
        return ""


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
        "> ※ 시연용 가상 전표(실제 기업 데이터 아님) 기준 집계 결과입니다."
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
        multi_query_source = "용어 사전·규칙 폴백"
        # 로컬 결정론적 확장 폴백: 용어 사전의 같은 기준 동의어·하위품목으로 확장 (질문별 하드코딩 없음)
        store = get_store()
        resolved = store.resolve_candidates(store.lookup_terms(question))
        expansions = []
        for cand in resolved["candidates"][:3]:
            crit = store.get_criterion(cand["criterion_id"]) or {}
            synonyms = [k for k in (crit.get("keywords") or []) if k not in cand["terms"]][:4]
            expansions.append(" ".join([crit.get("criterion_name") or "", *synonyms, "정보기술 정보보호 투자액"]).strip())
        if not expansions:
            expansions = [
                f"{question} 정보보호 공시 가이드라인 기준",
                f"{question} 정보기술 정보보호 투자액 인정 불인정 조건",
            ]
        queries = expansions[:3]
    else:
        multi_query_source = "로컬 LLM"

    existing = list(state.get("search_queries") or [question])
    search_queries = list(dict.fromkeys(existing + queries))
    elapsed = time.time() - start

    logs = list(state.get("logs", [])) + [f"[multi_query] {len(queries)}개 확장 Query 생성 ({elapsed:.2f}s)"]
    metrics = dict(state.get("metrics", {}))
    metrics["multi_query_time"] = elapsed

    return {
        "multi_queries": queries,
        "multi_query_source": multi_query_source,
        "search_queries": search_queries,
        "logs": logs,
        "metrics": metrics,
    }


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
        hyde_source = "결정론적 폴백"
        hyde_doc = f"정보보호 공시 가이드라인에 따라 '{question}' 항목은 IT/IS 인정 범위 및 목적 증빙 조건에 따라 분류한다."
    else:
        hyde_source = "로컬 LLM"

    existing = list(state.get("search_queries") or [question])
    search_queries = existing + [hyde_doc]
    elapsed = time.time() - start

    logs = list(state.get("logs", [])) + [f"[hyde] 가상 기준 문서 생성 ({elapsed:.2f}s)"]
    metrics = dict(state.get("metrics", {}))
    metrics["hyde_time"] = elapsed

    return {
        "hypothetical_document": hyde_doc,
        "hyde_source": hyde_source,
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
    raw_documents = store.search_chunks(search_queries, preset=preset, top_k=TOP_K_PER_QUERY * 2, term_text=question)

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

    def _drop_entry(doc: dict, reason: str) -> dict:
        return {
            "evd_code": doc.get("evd_code") or doc.get("chunk_id") or "",
            "source": doc.get("source") or doc.get("evd_code") or "",
            "score": round(float(doc.get("score", 0.0)), 4),
            "reason": reason,
        }

    seen: set[str] = set()
    deduped = []
    dropped_post: list[dict] = []
    for d in raw_documents:
        key = d.get("chunk_id") or d.get("content", "")
        if key not in seen:
            seen.add(key)
            deduped.append(dict(d))
        else:
            dropped_post.append(_drop_entry(d, "중복 제거"))

    if preset == "official_only":
        kept = []
        for d in deduped:
            if d.get("doc_type") != "judgment_rule" and d.get("legal_status") == "current":
                kept.append(d)
            else:
                dropped_post.append(_drop_entry(d, "공식 문서 범위 외"))
        deduped = kept

    filtered = [d for d in deduped if float(d.get("score", 0.0)) >= SCORE_THRESHOLD]
    if filtered:
        for d in deduped:
            if float(d.get("score", 0.0)) < SCORE_THRESHOLD:
                dropped_post.append(_drop_entry(d, f"점수 임계값({SCORE_THRESHOLD}) 미만"))
    else:
        filtered = sorted(deduped, key=lambda d: float(d.get("score", 0.0)), reverse=True)

    filtered.sort(key=lambda d: float(d.get("score", 0.0)), reverse=True)
    processed = filtered[:POST_PROCESS_LIMIT]
    for d in filtered[POST_PROCESS_LIMIT:]:
        dropped_post.append(_drop_entry(d, f"상위 {POST_PROCESS_LIMIT}건 제한 밖"))

    elapsed = time.time() - start
    logs = list(state.get("logs", [])) + [
        f"[post_processing] {len(raw_documents)}개 → 중복제거 {len(deduped)}개 → 최종 {len(processed)}개 ({elapsed:.2f}s)"
    ]
    metrics = dict(state.get("metrics", {}))
    metrics["post_processing_time"] = elapsed
    metrics["num_unique_documents"] = len(deduped)
    metrics["num_processed_documents"] = len(processed)

    return {
        "processed_documents": processed,
        "dropped_post_docs": dropped_post[:8],
        "logs": logs,
        "metrics": metrics,
    }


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
        ranked_all = sorted(candidates, key=lambda d: d["rerank_score"], reverse=True)
        rerank_method = f"Cross-Encoder({RERANK_MODEL_NAME})"
        note = f"{rerank_method}로 {len(candidates)}개 재채점"
    else:
        # 공식 근거(current)와 HITL 승인 그림에 소폭 가중
        for d in candidates:
            bonus = 0.05 if d.get("legal_status") == "current" else 0.0
            if d.get("doc_type") == "figure" and d.get("hitl_status") in ("approved", "corrected"):
                bonus += 0.08
            d["rerank_score"] = round(float(d.get("score", 0.0)) + bonus, 4)
        ranked_all = sorted(candidates, key=lambda d: d["rerank_score"], reverse=True)
        rerank_method = "점수·신뢰도 가중 폴백"
        note = f"{rerank_method}으로 상위 {min(len(ranked_all), RERANK_TOP_N)}개 선택"

    reranked = ranked_all[:RERANK_TOP_N]
    dropped_rerank = [
        {
            "evd_code": d.get("evd_code") or d.get("chunk_id") or "",
            "source": d.get("source") or d.get("evd_code") or "",
            "score": round(float(d.get("score", 0.0)), 4),
            "rerank_score": round(float(d.get("rerank_score", 0.0)), 4),
            "reason": f"재순위 상위 {RERANK_TOP_N}건 밖",
        }
        for d in ranked_all[RERANK_TOP_N:]
    ]

    elapsed = time.time() - start
    logs = list(state.get("logs", [])) + [f"[reranking] {note} ({elapsed:.2f}s)"]
    metrics = dict(state.get("metrics", {}))
    metrics["reranking_time"] = elapsed
    metrics["num_reranked_documents"] = len(reranked)

    return {
        "reranked_documents": reranked,
        "dropped_rerank_docs": dropped_rerank[:8],
        "rerank_method": rerank_method,
        "logs": logs,
        "metrics": metrics,
    }


def context_compression_node(state: AdvisorRAGState) -> dict:
    """최종 상위 문서에서 근거코드를 보존하며 컨텍스트를 압축한다."""
    question = state["question"]
    reranked = state.get("reranked_documents", [])
    docs_text = "\n\n".join(f"[{d['source']}]\n{d['content']}" for d in reranked)
    before_len = len(docs_text)
    start = time.time()

    compressed = docs_text
    used_llm = False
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
                used_llm = True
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

    return {
        "compressed_context": compressed,
        "compression_stats": {
            "before_len": before_len,
            "after_len": len(compressed),
            "method": "로컬 LLM 압축" if used_llm else "원문 유지",
        },
        "logs": logs,
        "metrics": metrics,
    }


# ---------------------------------------------------------------- 근거 결합 · 판정 도우미 (기준표 데이터 기반)
_YN_LABEL = {"Y": "예", "N": "아니오"}


def _dedupe_docs(docs: list[dict]) -> list[dict]:
    seen: set[str] = set()
    out = []
    for d in docs:
        key = d.get("chunk_id") or d.get("content", "")
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def _evidence_docs(store: Any, candidates: list[dict], preset: str, per_criterion: int = 2) -> list[dict]:
    """기준 후보의 자체 기준 청크 + 연결된 공식 근거(EVD) 원문을 붙인다 (Parent/EVD 조인)."""
    docs: list[dict] = []
    for cand in candidates:
        if preset != "official_only":
            crit_doc = store.criterion_doc(cand["criterion_id"])
            if crit_doc:
                docs.append(crit_doc)
        for code in cand.get("evd_codes", [])[:per_criterion]:
            doc = store.evidence_doc(code)
            if doc and matches_preset(doc, preset):
                docs.append(doc)
        if preset == "with_reference":
            for code in cand.get("reference_evd_codes", [])[:1]:
                doc = store.evidence_doc(code)
                if doc:
                    docs.append(doc)
    return _dedupe_docs(docs)


def _yn(value: str | None, condition: str | None) -> str:
    value = (value or "").upper()
    if value == "P":
        return f"보류(P) — 확인조건: {condition or '기준표 참조'}"
    return _YN_LABEL.get(value, value or "-")


def _condition_options(cand: dict) -> list[str]:
    """P(보류) 기준의 확인조건 충족/미충족 분기를 기준표 값으로 만든다."""
    it_j, is_j = (cand.get("it_judgment") or "").upper(), (cand.get("is_judgment") or "").upper()
    sat_it = "Y" if it_j in ("Y", "P") else "N"
    sat_is = "Y" if is_j in ("Y", "P") else "N"
    def_it = cand.get("default_it") or ("Y" if it_j == "Y" else "N")
    def_is = cand.get("default_is") or ("Y" if is_j == "Y" else "N")

    return [
        f"[{cand['criterion_id']}] 확인조건 충족 — {cand.get('condition') or '기준표 확인조건'} → {judgment_label(sat_it, sat_is)}",
        f"[{cand['criterion_id']}] 확인 불가·증빙 없음 → 기본값 IT={def_it}, IS={def_is} → {judgment_label(def_it, def_is)}",
    ]


def _confidence(candidates: list[dict], judgment: str, n_codes: int) -> float:
    """결정론적 신뢰도: 용어 등급(1순위 원문 0.9 / 2순위 확인 0.8) − 보류·분리 감점, 공식 근거 없으면 상한 0.4."""
    if judgment == "UNK":
        return 0.2
    grades = [g for c in candidates for g in c.get("grades", [])]
    base = 0.9 if grades and all(g == 1 for g in grades) else 0.8
    if judgment == "GREY":
        base -= 0.3
    elif judgment == "SPLIT":
        base -= 0.05
    if n_codes == 0:
        base = min(base, 0.4)
    return round(base, 2)


def _criterion_candidate(store: Any, criterion_id: str, name: str, matched_by: str) -> tuple[list[dict], list[dict]]:
    """사전 밖에서 찾은 기준(제외 계정·유사 용어)을 후보·항목 형식으로 바꾼다. 판정값은 기준표에서 그대로 가져온다."""
    crit = store.get_criterion(criterion_id)
    if not crit:
        return [], []
    cand = {k: crit.get(k) for k in ("criterion_id", "criterion_name", "chunk_id", "it_judgment", "is_judgment",
                                     "condition", "default_it", "default_is", "note")}
    cand.update(
        label=judgment_label(crit.get("it_judgment"), crit.get("is_judgment")),
        evd_codes=list(crit.get("evd_codes") or []),
        reference_evd_codes=list(crit.get("reference_evd_codes") or []),
        terms=[matched_by],
        grades=[],
    )
    item = {"term": name, "terms": [name], "criteria": [cand["criterion_id"]],
            "label": cand["label"], "ambiguous": False}
    return [cand], [item]


# ---------------------------------------------------------------- 2단계 조건부 Edge: 근거 검증 · 충돌 탐지
def verify_evidence_node(state: AdvisorRAGState) -> dict:
    """기준표(it_judgment·is_judgment·condition) + 등록 근거코드만으로 판정하고 충돌·보류를 가린다."""
    question = state["question"]
    input_type = state.get("input_type", "sentence")
    intent = state.get("intent", "item_classify")
    preset = state.get("filter_preset") or "with_criteria"
    store = get_store()
    start = time.time()

    matched = state.get("matched_terms") or store.lookup_terms(question)
    resolved = store.resolve_candidates(matched)
    candidates = resolved["candidates"]
    items = resolved["items"]
    vetoed = resolved["vetoed"]
    semantic = state.get("semantic") or {}
    account = state.get("account") or {}
    if candidates:
        account, semantic = {}, {}
    elif account:
        name = account["account"]
        candidates, items = _criterion_candidate(store, account["criterion_id"], name, f"계정과목 {name}")
    elif semantic:
        similar = ", ".join(n["term"] for n in semantic["neighbors"])
        candidates, items = _criterion_candidate(
            store, semantic["criterion_id"], semantic["item"], f"{semantic['item']} ≈ {similar}"
        )
    # 단일 단어라도 기준이 하나로 특정되면 기준표 판정을 따른다. 여러 기준에 걸릴 때만 보류한다
    hold_single = input_type == "single_word" and len(candidates) != 1
    docs = list(state.get("reranked_documents") or [])

    needs_web = bool(re.search(r"(최신|2027|개정안|행정예고|올해\s*일정)", question))
    web_draft = "KISA 정보보호 공시 가이드라인 개정 일정" if needs_web else ""

    judgment = "GREY"
    q_path: list[str] = []
    rejected = [
        f"{v['criterion_id']} {v.get('criterion_name') or ''}: '{', '.join(v['terms'])}'은(는) 이 기준의 제외 용어 → 탈락"
        for v in vetoed
    ]
    counterexample = ""
    clarify_options: list[str] = []
    conflicts: list[str] = []

    if intent == "system_info":
        official = [d for d in docs if d.get("legal_status") == "current" and d.get("doc_type") in ("guideline", "faq")]
        judgment = "INFO" if official else "UNK"
        q_path = ["의도 분류: 제도 질문 → official_only(가이드라인·FAQ current) 공식 근거만 인용"]
        candidates, items, vetoed, rejected = [], [], [], []
    elif not candidates:
        crit_docs = [d for d in docs if d.get("doc_type") == "judgment_rule"][:3]
        if intent == "criteria_info" and docs:
            judgment = "INFO"
            q_path = ["기준 질문 → 사전 등록 품목 없음 → 검색된 근거 요약만 제공(판정 없음)"]
        else:
            judgment = "GREY" if docs else "UNK"
            q_path = ["Q1 특정 가능? → 용어 사전에 등록된 품목이 없음 → 검색 기반 후보만 제시(확정 금지)"]
            for d in crit_docs:
                crit = store.get_criterion(d.get("criterion_id") or "") or {}
                if crit:
                    clarify_options.append(
                        f"{crit['criterion_id']} {crit.get('criterion_name')}에 해당하는 경우 "
                        f"(IT={crit.get('it_judgment')}, IS={crit.get('is_judgment')})"
                    )
            if not clarify_options:
                clarify_options.extend(query for _, query in clarification_choices(question, []).values())
    else:
        docs = _dedupe_docs(_evidence_docs(store, candidates, preset) + docs)
        by_id = {c["criterion_id"]: c for c in candidates}
        labels = [item["label"] for item in items]
        if hold_single:
            judgment = "GREY"
        elif len(set(labels)) == 1:
            judgment = labels[0]
        elif "GREY" in labels:
            judgment = "GREY"
        else:
            judgment = "SPLIT"

        if hold_single:
            q_path.append("입력 유형: 단일 단어 → 하나로 확정하지 않고 기준별 조건표 제시")
        elif input_type == "single_word":
            q_path.append("입력 유형: 단일 단어 → 기준이 하나로 특정되어 일반적인 용도를 전제로 판정")
        if account:
            q_path.append(f"용어 사전에는 없지만 기준표의 제외 계정과목 '{account['account']}'과 일치 → 계정 기준으로 판정")
        if semantic:
            near = ", ".join(f"{n['term']}({n['score']:.2f})" for n in semantic["neighbors"])
            q_path.append(f"사전 미등록 품목 '{semantic['item']}' → 유사 용어 {near}의 판정이 모두 {semantic['label']} → 유사 판정(추정)")
        for cand in candidates:
            q_path.extend(
                [
                    f"Q1 특정 가능? → 예: '{', '.join(dict.fromkeys(cand['terms']))}' → {cand['criterion_id']} "
                    f"{cand['criterion_name']} (자체 기준)",
                    f"Q2 정보기술(IT) 해당? → {_yn(cand['it_judgment'], cand.get('condition'))}",
                    f"Q3 정보보호(IS) 해당? → {_yn(cand['is_judgment'], cand.get('condition'))}",
                    f"Q5 판정 → {cand['label']}",
                ]
            )
            if cand["label"] == "GREY":
                clarify_options.extend(_condition_options(cand))
            elif hold_single:
                clarify_options.append(
                    f"[{cand['criterion_id']}] {cand['criterion_name']} 용도로 쓰는 경우 → {cand['label']}"
                )

        for item in items:
            if item.get("ambiguous"):
                names = " · ".join(f"{cid}({by_id[cid]['label']})" for cid in item["criteria"])
                conflicts.append(f"'{item['term']}'이(가) 여러 기준에 걸립니다: {names} → 계정·부서·목적으로 선택 필요")
        if judgment == "SPLIT":
            q_path.append("항목별 판정이 서로 다름 → 하나로 합치지 않고 항목별로 분리해 안내")

        notes = [c["note"] for c in candidates if c.get("note")]
        if notes:
            counterexample = f"기준 비고({candidates[0]['criterion_id']}): {notes[0]}"

    # 근거코드 검증: 등록된 코드만 인용, 참고(reference) 코드는 확정 근거와 분리
    evidence_codes: list[str] = []
    reference_codes: list[str] = []
    for d in docs:
        code = d.get("evd_code")
        if not code or not store.has_evidence(code):
            continue
        target = reference_codes if d.get("legal_status") == "reference" else evidence_codes
        if code not in target:
            target.append(code)
    for cand in candidates:
        for code in cand.get("evd_codes", []):
            if store.has_evidence(code) and code not in evidence_codes:
                evidence_codes.append(code)
        for code in cand.get("reference_evd_codes", []):
            if store.has_evidence(code) and code not in reference_codes:
                reference_codes.append(code)

    if judgment in ("IT", "IS", "NOT", "SPLIT") and not evidence_codes:
        q_path.append("근거 검증 → 등록된 공식 근거코드 없음 → 확정 금지(GREY)")
        judgment = "GREY"
    confidence = _confidence(candidates, judgment, len(evidence_codes)) if candidates else (
        0.8 if judgment == "INFO" and evidence_codes else (0.35 if judgment == "GREY" else 0.2)
    )

    if semantic:
        confidence = min(confidence, SEMANTIC_CONFIDENCE)

    elapsed = time.time() - start
    logs = list(state.get("logs", [])) + [
        f"[verify_evidence] judgment={judgment}, confidence={confidence:.2f}, 후보 {len(candidates)}건, "
        f"evd={len(evidence_codes)}건, 참고 {len(reference_codes)}건, conflicts={len(conflicts)}건 ({elapsed:.2f}s)"
    ]
    metrics = dict(state.get("metrics", {}))
    metrics["verify_time"] = elapsed

    return {
        "matched_terms": matched,
        "candidates": candidates,
        "items": items,
        "reranked_documents": docs,
        "evidence_codes": evidence_codes,
        "reference_codes": reference_codes,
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
def _citation_tag(d: dict) -> str:
    if d.get("doc_type") == "judgment_rule":
        return "[자체 기준]"
    if d.get("doc_type") == "figure" and d.get("hitl_status") in ("approved", "corrected"):
        return "[그림 사람 검증]"
    if d.get("legal_status") == "reference":
        return "[참고·실무교육]"
    return "[공식 근거]"


def _format_citations(state: AdvisorRAGState) -> str:
    docs = state.get("reranked_documents") or []
    lines = []
    for d in docs:
        source = d.get("source", d.get("evd_code", ""))
        tag = _citation_tag(d)
        lines.append(f"- {source}" if source.startswith(tag) else f"- {tag} {source}")
    shown = {d.get("evd_code") for d in docs}
    extra = [c for c in (state.get("evidence_codes") or []) if c not in shown]
    if extra:
        lines.append("- [공식 근거 추가] " + ", ".join(extra))
    refs = [c for c in (state.get("reference_codes") or []) if c not in shown]
    if refs:
        lines.append("- [참고·확정 근거 아님] " + ", ".join(refs))
    return "\n".join(lines) if lines else "- (등록된 근거 없음)"


def _candidate_table(state: AdvisorRAGState) -> list[str]:
    candidates = state.get("candidates") or []
    if not candidates:
        return []
    lines = [
        "| 기준ID | 기준명 | 걸린 용어 | IT | IS | 판정 | 확인조건 · 증빙 없을 때 기본값 |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :--- |",
    ]
    for c in candidates:
        cond = c.get("condition") or "-"
        if c.get("default_it") or c.get("default_is"):
            cond += f" (기본값 IT={c.get('default_it') or '-'}, IS={c.get('default_is') or '-'})"
        lines.append(
            f"| `{c['criterion_id']}` | {c['criterion_name']} | {', '.join(dict.fromkeys(c['terms']))} | "
            f"{c['it_judgment']} | {c['is_judgment']} | **{c['label']}** | {cond} |"
        )
    lines.append("")
    return lines


def _assumption_notice(state: AdvisorRAGState) -> str:
    """유사 판정·단일 단어 판정이 어떤 전제로 나왔는지 답변 맨 위에 알린다."""
    candidates = state.get("candidates") or []
    semantic = state.get("semantic") or {}
    if semantic and candidates:
        near = ", ".join(f"{n['term']}({n['score']:.2f})" for n in semantic["neighbors"])
        return (
            f"> ⚠️ **유사 용어 기반 추정 · 사람 확인 필요** — '{semantic['item']}'은(는) 용어 사전에 없어 "
            f"비슷한 용어의 판정을 적용했습니다: {near}\n\n"
        )
    account = state.get("account") or {}
    if account and candidates:
        return (
            f"> **계정과목 기준 판정** — '{account['account']}'은(는) 기준표의 제외 계정과목입니다. "
            "실제로 산 품목이 따로 있으면 품목명으로 다시 질문해 주세요.\n\n"
        )
    if state.get("input_type") == "single_word" and len(candidates) == 1 and candidates[0].get("label") != "GREY":
        return "> 단어만 입력되어 **일반적인 용도**를 전제로 판정했습니다. 용도가 다르면 장소·목적을 함께 적어 주세요.\n\n"
    return ""


def generate_answer_node(state: AdvisorRAGState) -> dict:
    """검증된 근거코드만을 인용해 최종 답변을 생성한다."""
    question = state["question"]
    context = state.get("compressed_context", "")
    judgment = state.get("judgment", "INFO")
    citations = _format_citations(state)
    table = _candidate_table(state)
    start = time.time()

    if state.get("intent") == "system_info":
        system_prompt = (
            "당신은 정보보호 공시 안내 Advisor입니다. 제공된 가이드라인·FAQ 근거만 사용해 질문에 한국어로 간결히 답하세요. "
            "IT/IS 판정은 하지 말고, 문서에 없는 내용은 추측하지 마세요. 근거에 있는 조건과 예외는 빠뜨리지 말고, "
            "문장 끝에 EVD 코드를 적으세요."
        )
        user_prompt = f"질문: {question}\n\n참고 근거:\n{context}"
    else:
        system_prompt = (
            "당신은 정보보호 공시 판별 Advisor입니다. 아래 '기준표 판정'을 바꾸지 말고, 제공된 근거만 사용해 "
            "한국어로 간결히 설명하세요. 문서에 없는 내용은 추측하지 말고, '자체 기준'과 '공식 근거(EVD 코드)'를 "
            "구분해 표기하세요."
        )
        if subject_of(question) == "general":
            system_prompt += " 질문한 주체는 기간통신사업자가 아니므로 기간통신사업자에게만 적용되는 비율·예외(예: 전용회선 50%)는 적용하지 마세요."
        user_prompt = (
            f"질문: {question}\n기준표 판정: {judgment} — {_JUDGMENT_MEANING.get(judgment, '')}\n"
            + "\n".join(table)
            + f"\n{state.get('counterexample', '')}\n\n참고 근거:\n{context}"
        )

    llm_answer = ""
    llm = get_llm()
    if llm is not None and (context or table):
        try:
            from langchain_core.messages import HumanMessage, SystemMessage

            resp = llm.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_prompt),
                ]
            )
            llm_answer = drop_unknown_codes(clean_answer(resp.content))
        except Exception:
            llm_answer = ""

    header = f"**판별 결과: `{judgment}`** (신뢰도 {state.get('confidence', 0.0):.0%})\n\n" + _assumption_notice(state)
    if llm_answer:
        answer = header + "\n" + "\n".join(table) + f"\n{llm_answer}\n\n**인용 근거**\n{citations}"
    else:
        if table:
            body = "\n".join(table)
        else:
            summary_lines = [d["content"][:300] for d in (state.get("reranked_documents") or [])[:2]]
            body = "\n".join(f"- {line}" for line in summary_lines) if summary_lines else "근거 문서를 확인해 주세요."
        answer = f"{header}\n{body}\n\n**인용 근거**\n{citations}"
    if state.get("counterexample"):
        answer += f"\n\n**반례·비고**: {state['counterexample']}"

    elapsed = time.time() - start
    logs = list(state.get("logs", [])) + [f"[generate_answer] 확정 답변 생성 ({elapsed:.2f}s)"]
    metrics = dict(state.get("metrics", {}))
    metrics["generation_time"] = elapsed
    return {"answer": answer, "logs": logs, "metrics": metrics}


def grey_hold_node(state: AdvisorRAGState) -> dict:
    """근거 부족·충돌·조건부(P) 항목에 대해 기준별 조건표 및 되묻기 HITL 안내를 생성한다."""
    question = state["question"]
    judgment = state.get("judgment", "GREY")
    citations = _format_citations(state)
    options = state.get("clarify_options") or []
    start = time.time()

    lines = [f"**판별 상태: `{judgment}` (사람 확인 · 조건 보완 필요)**\n"]
    notice = _assumption_notice(state)
    if notice:
        lines.append(notice)
    table = _candidate_table(state)
    if table:
        lines.extend(table)
    else:
        lines.append(f"'{question}'에 대해 확정 가능한 등록 기준이 없거나 근거가 부족합니다.\n")

    if options:
        lines.append("**추가 확인 선택지 (HITL)**")
        lines.extend(f"- {opt}" for opt in options)
        lines.append("")

    if state.get("conflicts"):
        lines.append("**충돌 경고**")
        lines.extend(f"- {c}" for c in state["conflicts"])
        lines.append("")

    if state.get("rejected_alternatives"):
        lines.append("**탈락 대안**")
        lines.extend(f"- {r}" for r in state["rejected_alternatives"])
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
        "faq_answer": faq_answer_node,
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
        "faq_answer": "faq_answer",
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
        graph.add_edge("faq_answer", "show_result")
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
            "faq_answer": "show_result",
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
