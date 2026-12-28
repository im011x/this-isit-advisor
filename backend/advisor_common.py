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
