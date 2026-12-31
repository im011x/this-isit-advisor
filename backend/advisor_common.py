"""This ISIT Advisor 공통 설정 · 로컬 Ollama 모델 · 교육 표준 로그 함수 (advisor_common.py)

- 로컬 LLM 전용 (외부 상용 API 호출 금지)
- 로그 함수: log_title, log_call, log_result, log_note, log_line, one_line, check_port
- 그래프 결과 변환: NODE_LABELS, final_payload, node_message
"""

from __future__ import annotations

import os
import re
import socket
import sys
import time
from typing import Any

# ---------------------------------------------------------------- 포트 · 주소 · 모델 설정
BACKEND_PORT = int(os.environ.get("BACKEND_PORT", "8017"))
BACKEND_URL = os.environ.get("BACKEND_URL", f"http://127.0.0.1:{BACKEND_PORT}")

MODEL = os.environ.get("OLLAMA_MODEL", "qwen3.5:4b")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "bge-m3")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "qwen3.5:9b")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "8192"))
USE_LOCAL_LLM = os.environ.get("USE_LOCAL_LLM", "true").lower() in ("1", "true", "yes", "on")

DATA_DIR = os.environ.get(
    "DATA_DIR",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data")),
)
VECTORSTORE_DIR = os.environ.get(
    "VECTORSTORE_DIR",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "vectorstore")),
)
SQLITE_PATH = os.environ.get(
    "SQLITE_PATH",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "advisor_local.sqlite3")),
)

# ---------------------------------------------------------------- 대표 시연 · 평가 질문
SAMPLE_QUESTIONS = [
    "서버실 항온항습기 구입비는 IT 투자액에 들어가나요?",
    "CCTV 구매비는 정보보호 투자로 인정되나요?",
    "보안관제 서비스 이용료와 인터넷 회선료는 각각 어떻게 분류하나요?",
    "AEO 인증 비용은 IT·IS 투자에 포함되나요?",
    "정보보호 교육 비용은 IS 비용으로 인정되나요?",
    "정보보호 교육 중 제공한 다과비도 IS 비용으로 인정되나요?",
    "CCTV",
    "에어컨 비용은요?",
]

# ---------------------------------------------------------------- 로컬 LLM 지연 로딩 (외부 API 금지)
THINK_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL)
_llm_instance: Any = None
_embeddings_instance: Any = None


def clean_answer(text: Any) -> str:
    """답변 문자열에 <think>...</think> 블록이 섞여 있으면 제거한다."""
    return THINK_PATTERN.sub("", str(text)).strip()


def get_llm():
    """로컬 Ollama Chat 모델을 지연 로딩한다. 비활성화/미설치 시 None을 반환한다."""
    global _llm_instance
    if not USE_LOCAL_LLM:
        return None
    if _llm_instance is None:
        try:
            from langchain_ollama import ChatOllama

            _llm_instance = ChatOllama(
                model=MODEL,
                temperature=0,
                base_url=OLLAMA_URL,
                num_ctx=NUM_CTX,
                reasoning=False,
                num_predict=1024,
                keep_alive="15m",
            )
        except Exception as exc:
            log_note(f"로컬 LLM 초기화 생략({type(exc).__name__}): 결정론적 템플릿 폴백으로 동작합니다.")
            return None
    return _llm_instance


def get_embeddings():
    """로컬 Ollama 임베딩 모델을 지연 로딩한다. 비활성화/미설치 시 None을 반환한다."""
    global _embeddings_instance
    if not USE_LOCAL_LLM:
        return None
    if _embeddings_instance is None:
        try:
            from langchain_ollama import OllamaEmbeddings

            _embeddings_instance = OllamaEmbeddings(
                model=EMBEDDING_MODEL,
                base_url=OLLAMA_URL,
            )
        except Exception:
            return None
    return _embeddings_instance


# ---------------------------------------------------------------- 교육 표준 로그 함수
clock = {"start": time.time()}


def now() -> str:
    """현재 시각 'HH:MM:SS'."""
    return time.strftime("%H:%M:%S")


def log_title(no: str, title: str, about: str) -> None:
    print()
    print("=" * 72)
    print(f"[{no}] {title}")
    print(f"  무엇을: {about}")
    print("=" * 72, flush=True)


def log_call(name: str, **inputs: Any) -> None:
    print("[호출] " + name)
    for key, value in inputs.items():
        print(f"[입력] {key} = {value!r}")
    clock["start"] = time.time()


def log_result(*lines: Any) -> None:
    print("[결과] (" + format(time.time() - clock["start"], ".1f") + "초)")
    for line in lines:
        print("       " + str(line))
    sys.stdout.flush()


def log_note(text: str) -> None:
    print("  ※ " + text, flush=True)


def log_line(text: str) -> None:
    """시각을 붙인 한 줄 로그."""
    print(f"[{now()}] {text}", flush=True)


def one_line(text: Any, limit: int = 90) -> str:
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[:limit] + "..."


# ---------------------------------------------------------------- 그래프 노드 라벨 · 결과 변환
NODE_LABELS = {
    "intent_router": "의도·맥락 확인",
    "plan_actions": "실행 조건 점검",
    "execute_actions": "작업별 처리",
    "analyze_query": "1단계 Edge: 입력 유형·의도·전략 분석",
    "term_lookup": "Layer 1 용어 사전 정확·형태소 조회",
    "clarify": "되묻기 HITL 선택지 생성",
    "faq_answer": "FAQ 같은 질문 · 주체 확인",
    "tool_calc": "Tool Calling: 가상 전표·집계 계산",
    "basic_query": "검색 전략: 원본 질문",
    "multi_query": "Multi-Query 용어 확장",
    "hyde": "HyDE 가상 기준문 생성",
    "retrieval": "다층 인덱스 검색 (Metadata Filter + Hybrid)",
    "post_processing": "후처리 (중복·점수·프리셋 필터)",
    "reranking": "재순위 (Cross-Encoder / 조건 가중)",
    "context_compression": "근거 압축 (EVD 코드 보존)",
    "verify_evidence": "2단계 Edge: 근거 검증 · 충돌 탐지",
    "generate_answer": "최종 답변 생성 (근거코드 구분 인용)",
    "grey_hold": "GREY / UNK 보류 · 되묻기 안내",
    "show_result": "결과 및 추적 정보 정리",
}


def _doc_brief(d: dict[str, Any]) -> dict[str, Any]:
    """단계별 trace에 넣을 가벼운 문서 요약."""
    return {
        "code": d.get("evd_code") or d.get("chunk_id") or "",
        "source": d.get("source") or d.get("evd_code") or "",
        "score": round(float(d.get("score", 0.0)), 4),
        "rerank_score": round(float(d["rerank_score"]), 4) if "rerank_score" in d else None,
        "channels": list(d.get("channels") or []),
        "matched_queries": list(d.get("matched_queries") or []),
        "snippet": one_line(d.get("content", ""), 120),
    }


def _drop_brief(d: dict[str, Any]) -> dict[str, Any]:
    return {
        "code": d.get("evd_code") or d.get("code") or "",
        "source": d.get("source") or d.get("evd_code") or "",
        "score": round(float(d.get("score", 0.0)), 4),
        "rerank_score": round(float(d["rerank_score"]), 4) if d.get("rerank_score") is not None else None,
        "reason": d.get("reason", ""),
    }


def build_rag_step_details(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """하위 RAG 그래프 각 노드의 사용 데이터 · 선택 · 탈락 요약을 만든다."""
    raw_docs = state.get("raw_documents") or []
    proc_docs = state.get("processed_documents") or []
    rerank_docs = state.get("reranked_documents") or []
    dropped_post = state.get("dropped_post_docs") or []
    dropped_rerank = state.get("dropped_rerank_docs") or []
    matched_terms = state.get("matched_terms") or []
    term_names = list(dict.fromkeys(str(t.get("term", "")) for t in matched_terms if t.get("term")))
    candidates = state.get("candidates") or []
    rejected = state.get("rejected_alternatives") or []
    conflicts = state.get("conflicts") or []
    evidence_codes = state.get("evidence_codes") or []
    search_queries = state.get("search_queries") or []
    multi_queries = state.get("multi_queries") or []
    hyde_doc = state.get("hypothetical_document") or ""
    faq = state.get("faq") or {}
    account = state.get("account") or {}
    semantic = state.get("semantic") or {}
    q_path = state.get("q_path") or []
    clarify_options = state.get("clarify_options") or []
    metrics = state.get("metrics") or {}
    comp_stats = state.get("compression_stats") or {}

    def _contrib_count(query_text: str) -> int:
        return sum(1 for d in rerank_docs if query_text in (d.get("matched_queries") or []))

    # 1) analyze_query
    signals = []
    if faq:
        signals.append(f"FAQ 매칭({faq.get('evd_code')}, mode={faq.get('mode')})")
    if account:
        signals.append(f"제외 계정({account.get('account')})")
    if semantic:
        signals.append(f"유사 용어({semantic.get('item')})")
    analyze_cands = [
        f"입력유형: `{state.get('input_type')}` · 의도: `{state.get('intent')}` · 경로: `{state.get('route')}` · 전략: `{state.get('search_strategy')}` · 범위: `{state.get('filter_preset')}`"
    ]
    if term_names:
        analyze_cands.append("감지 용어: " + ", ".join(term_names[:8]))
    analyze_cands.extend(signals)

    details: dict[str, dict[str, Any]] = {
        "analyze_query": {
            "summary": f"유형 {state.get('input_type') or '-'} · 전략 {state.get('search_strategy') or '-'} · 용어 {len(term_names)}건",
            "candidates": analyze_cands,
        },
        "clarify": {
            "summary": f"되묻기 선택지 {len(clarify_options)}개 제시",
            "candidates": list(clarify_options),
        },
        "faq_answer": {
            "summary": f"FAQ {faq.get('evd_code') or '-'} · mode={faq.get('mode') or '-'} · 판정 {state.get('judgment') or '-'}",
            "candidates": [f"질문: {one_line(faq.get('faq_question', ''), 120)}"] if faq.get("faq_question") else [],
            "selected": list(evidence_codes[:8]),
        },
        "tool_calc": {
            "summary": next((ln for ln in (state.get("logs") or []) if "[tool_calc]" in ln), "가상 전표 결정론적 집계 완료"),
        },
        "term_lookup": {
            "summary": f"용어 {len(term_names)}건 · 기준 후보 {len(candidates)}건 · 탈락 {len(rejected)}건",
            "selected": [
                f"`{c.get('criterion_id')}` {c.get('criterion_name')} → **{c.get('label')}** (용어: {', '.join(dict.fromkeys(c.get('terms') or []))})"
                for c in candidates[:8]
            ],
            "dropped": list(rejected[:8]),
        },
        "basic_query": {
            "summary": f"원본 질문 {len(search_queries)}건을 그대로 검색 쿼리로 사용",
            "candidates": [f"[원본] {one_line(q, 140)}" for q in search_queries[:4]],
        },
        "multi_query": {
            "summary": f"{state.get('multi_query_source') or '확장'} · 확장 {len(multi_queries)}개 (총 검색 쿼리 {len(search_queries)}개)",
            "candidates": [
                (
                    f"[{'원본' if q == state.get('question') else ('가상문' if hyde_doc and q == hyde_doc else f'확장 {i}')}] "
                    f"{one_line(q, 140)} — "
                    + (f"**최종 근거 {_contrib_count(q)}건 기여**" if _contrib_count(q) else "최종 선택 미기여")
                )
                for i, q in enumerate(search_queries[:6])
            ],
        },
        "hyde": {
            "summary": f"{state.get('hyde_source') or '생성'} · 가상 기준문 "
                       + (f"최종 근거 {_contrib_count(hyde_doc)}건 기여" if hyde_doc and _contrib_count(hyde_doc) else "최종 선택 미기여"),
            "excerpt": one_line(hyde_doc, 240) if hyde_doc else "",
        },
        "retrieval": {
            "summary": f"범위 `{state.get('filter_preset') or 'with_criteria'}` · 쿼리 {len(search_queries)}개 → 후보 {len(raw_docs)}건 조회",
            "docs": [_doc_brief(d) for d in raw_docs[:8]],
        },
        "post_processing": {
            "summary": f"{len(raw_docs)}건 → {len(proc_docs)}건 유지 (탈락 기록 {len(dropped_post)}건)",
            "selected": [_doc_brief(d) for d in proc_docs[:8]],
            "dropped": [_drop_brief(d) for d in dropped_post[:8]],
        },
        "reranking": {
            "summary": f"{state.get('rerank_method') or '재순위'} · {len(proc_docs)}건 → 상위 {len(rerank_docs)}건 선택 (탈락 {len(dropped_rerank)}건)",
            "selected": [_doc_brief(d) for d in rerank_docs[:8]],
            "dropped": [_drop_brief(d) for d in dropped_rerank[:8]],
        },
        "context_compression": {
            "summary": f"{comp_stats.get('method') or '원문 유지'} · {comp_stats.get('before_len', metrics.get('context_len_before', 0))}자 → {comp_stats.get('after_len', metrics.get('context_len_after', 0))}자",
            "excerpt": one_line(state.get("compressed_context", ""), 240),
        },
        "verify_evidence": {
            "summary": f"판정 `{state.get('judgment')}` · 신뢰도 {round(float(state.get('confidence', 0.0)) * 100)}% · 근거 {len(evidence_codes)}건",
            "candidates": list(q_path[:8]),
            "selected": list(evidence_codes[:8]),
            "dropped": [f"충돌: {c}" for c in conflicts[:4]] + list(rejected[:4]),
        },
        "generate_answer": {
            "summary": f"확정 판정 `{state.get('judgment')}` 답변 생성 (인용 {len(evidence_codes)}건)",
            "selected": list(evidence_codes[:8]),
        },
        "grey_hold": {
            "summary": f"보류 `{state.get('judgment')}` 안내 · 선택지 {len(clarify_options)}개 · 충돌 {len(conflicts)}건",
            "candidates": list(clarify_options[:8]),
            "dropped": [f"충돌: {c}" for c in conflicts[:4]],
            "selected": list(evidence_codes[:8]),
        },
        "show_result": {
            "summary": f"총 처리 시간 {metrics.get('total_time', 0):.2f}초 · 최종 판정 `{state.get('judgment')}`",
            "metrics": {
                k: round(float(v), 3)
                for k, v in metrics.items()
                if k.endswith("_time") and isinstance(v, (int, float))
            },
        },
    }
    return details


def final_payload(state: dict[str, Any], seconds: float) -> dict[str, Any]:
    """LangGraph 최종 State에서 API·화면 응답에 필요한 필드를 정리한다."""
    documents = state.get("reranked_documents") or state.get("processed_documents") or []
    evidence_codes = sorted({d["evd_code"] for d in documents if d.get("evd_code")})
    for code in state.get("evidence_codes") or []:
        if code and code not in evidence_codes:
            evidence_codes.append(code)

    return {
        "question": state.get("question", ""),
        "answer": state.get("answer", ""),
        "input_type": state.get("input_type", "sentence"),
        "intent": state.get("intent", "item_classify"),
        "route": state.get("route", "rag"),
        "strategy": state.get("search_strategy", "basic"),
        "filter_preset": state.get("filter_preset", "with_criteria"),
        "judgment": state.get("judgment", "GREY"),
        "confidence": round(float(state.get("confidence", 0.0)), 2),
        "evidence_codes": evidence_codes,
        "sources": sorted({d.get("source", d.get("evd_code", "unknown")) for d in documents}),
        "contexts": [d.get("content", "") for d in documents],
        "trace": {
            "q_path": state.get("q_path") or [],
            "rejected_alternatives": state.get("rejected_alternatives") or [],
            "counterexample": state.get("counterexample", ""),
            "conflicts": state.get("conflicts") or [],
            "clarify_options": state.get("clarify_options") or [],
            "candidates": [
                {k: c.get(k) for k in ("criterion_id", "criterion_name", "it_judgment", "is_judgment", "label",
                                       "condition", "default_it", "default_is", "terms", "evd_codes")}
                for c in (state.get("candidates") or [])
            ],
            "items": state.get("items") or [],
            "account": state.get("account") or {},
            "semantic": state.get("semantic") or {},
            "reference_codes": state.get("reference_codes") or [],
            "needs_web_search": bool(state.get("needs_web_search", False)),
            "web_search_draft": state.get("web_search_draft", ""),
            "bundle_version": state.get("bundle_version", ""),
            "model": MODEL if USE_LOCAL_LLM else "deterministic-fallback",
            "logs": state.get("logs") or [],
            "step_details": build_rag_step_details(state),
        },
        "seconds": round(seconds, 2),
    }


def node_message(update: dict[str, Any]) -> str:
    """노드가 State.logs에 남긴 마지막 요약 줄을 꺼낸다."""
    logs = update.get("logs") or []
    if logs:
        return logs[-1]
    total = (update.get("metrics") or {}).get("total_time")
    return f"노드 시간 합계 {total:.2f}초" if total is not None else ""


# ---------------------------------------------------------------- 포트 사전 검사
def check_port(port: int) -> None:
    """서버 기동 전 포트가 이미 사용 중인지 검사한다."""
    if "BACKEND_PORT" not in os.environ:
        print(
            f"※ BACKEND_PORT를 지정하지 않아 기본값 {port} 으로 켭니다. "
            "본인 포트로 켜려면: BACKEND_PORT=8017 python main.py",
            flush=True,
        )
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("0.0.0.0", port))
            return
        except OSError:
            pass

    p = str(port)
    print("\n" + "!" * 72)
    print(f"[포트 사용 중] {p} 포트를 이미 다른 프로그램이 쓰고 있어 서버를 켤 수 없습니다.")
    print(f"  Linux/Mac : lsof -i :{p}  →  kill -9 [PID]")
    print(f"  Windows   : netstat -ano | findstr :{p}  →  taskkill /PID [PID] /F")
    print("!" * 72 + "\n", flush=True)
    sys.exit(1)
