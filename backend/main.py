"""This ISIT Advisor FastAPI 백엔드 서버 (main.py)

Test4_1_server.py의 REST + SSE 스트리밍 패턴과 교육 표준 로그 함수를 계승한다.
실행:
  - 직접 실행: cd backend && BACKEND_PORT=8017 python main.py
  - Uvicorn : cd backend && uvicorn main:api --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from advisor_common import (
    BACKEND_PORT,
    DATA_DIR,
    EMBEDDING_MODEL,
    MODEL,
    NODE_LABELS,
    OLLAMA_URL,
    SAMPLE_QUESTIONS,
    check_port,
    final_payload,
    log_call,
    log_line,
    log_result,
    log_title,
    node_message,
)
from auth_stats_db import get_db, verify_access_token
from graph_diagram import add_diagrams
from graph_rag import RERANK_MODEL_NAME, build_graph, new_state
from rag_store import get_store
from ragas_single import evaluate_single_ragas

# 서버 기동 시 LangGraph 1회 컴파일
rag_graph = build_graph()


# ---------------------------------------------------------------- 요청 · 응답 스키마
class LoginRequest(BaseModel):
    username: str = Field(..., examples=["user"])
    password: str = Field(..., examples=["user1234!"])


class ChatRequest(BaseModel):
    question: str = Field(..., description="정보보호 공시 질의", examples=[SAMPLE_QUESTIONS[0]])
    filter_preset: str | None = Field(default=None, description="official_only | with_criteria | with_reference")
    username: str = Field(default="anonymous")
    role: str = Field(default="user")
    is_retry: bool = Field(default=False)
    used_suggestion: bool = Field(default=False)


class ClassifyRequest(BaseModel):
    item_text: str = Field(..., description="전표 적요 또는 자산명", examples=["서버실 에어컨 설치비"])
    account: str = Field(default="", description="계정과목(선택)")
    department: str = Field(default="", description="부서명(선택)")
    filter_preset: str = Field(default="with_criteria")


class ChatResponse(BaseModel):
    question: str
    answer: str
    input_type: str
    intent: str
    route: str
    strategy: str
    filter_preset: str
    judgment: str
    confidence: float
    evidence_codes: list[str]
    sources: list[str]
    contexts: list[str]
    trace: dict[str, Any]
    seconds: float


class FigureHitlRequest(BaseModel):
    evd_code: str = Field(..., examples=["EVD-GDL-2025-p059-F01"])
    caption: str = Field(..., description="사람이 수정·승인한 그림 캡션")
    structure_summary: str = Field(default="", description="표/흐름도 구조 요약")
    keywords: list[str] = Field(default_factory=list)
    reviewer: str = Field(default="admin")
    action: str = Field(default="corrected", description="approved | corrected")


class RagasSingleRequest(BaseModel):
    question: str
    answer: str
    contexts: list[str] = Field(default_factory=list)
    evidence_codes: list[str] = Field(default_factory=list)


api = FastAPI(
    title="This ISIT Advisor API",
    description=(
        "정보보호 공시 IT/IS 판별 · 근거 검증 로컬 LLM RAG Agent API. "
        "/chat · /chat_async · /chat/stream(SSE) · /classify · /evidence/{code} · /hitl/figures · /eval/ragas · /stats/questions"
    ),
    version="1.0.0",
)


# ---------------------------------------------------------------- 공통 도우미 (Test4_1_server.py 계승)
def check_question(question_text: str) -> str:
    question = question_text.strip()
    if not question:
        raise HTTPException(status_code=400, detail="질문을 입력해주세요.")
    return question


def sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _record_question_log(request: ChatRequest, payload: dict[str, Any]) -> None:
    try:
        get_db().log_question(
            username=request.username or "anonymous",
            role=request.role or "user",
            question=payload["question"],
            input_type=payload["input_type"],
            intent=payload["intent"],
            judgment=payload["judgment"],
            seconds=payload["seconds"],
            is_retry=request.is_retry,
            used_suggestion=request.used_suggestion,
        )
    except Exception as exc:
        log_line(f"[경고] 질문 통계 기록 실패: {type(exc).__name__}")


def event_stream(request: ChatRequest):
    question = check_question(request.question)
    started = time.perf_counter()
    last_node_time = started
    state = new_state(question, filter_preset=request.filter_preset)
    visited: list[str] = []  # 판별 과정 그림에 표시할 실행 노드 순서

    yield sse_event("start", {"question": question, "bundle_version": state.get("bundle_version")})

    try:
        for mode, chunk in rag_graph.stream(state, stream_mode=["updates", "values"]):
            if mode == "values":
                state = chunk
            elif mode == "updates":
                for node, update in chunk.items():
                    visited.append(node)
                    if isinstance(update, dict):
                        state.update(update)
                    now_ts = time.perf_counter()
                    log_line(f"[보냄] node {node} ({now_ts - last_node_time:.2f}초)")
                    yield sse_event(
                        "node",
                        {
                            "node": node,
                            "label": NODE_LABELS.get(node, node),
                            "message": node_message(update if isinstance(update, dict) else {}),
                            "seconds": round(now_ts - last_node_time, 2),
                        },
                    )
                    last_node_time = now_ts

        elapsed = time.perf_counter() - started
        payload = add_diagrams(final_payload(state, elapsed), rag_graph, visited)
        _record_question_log(request, payload)
        log_line(f"[응답] {elapsed:.2f}초 · 판정 {payload['judgment']} · 전략 {payload['strategy']}")
        yield sse_event("done", payload)
    except Exception as exc:
        log_line(f"[오류] SSE 처리 실패: {exc}")
        yield sse_event("error", {"message": str(exc)})


# ---------------------------------------------------------------- 엔드포인트
@api.get("/health", summary="서버 상태 확인")
def health():
    store = get_store()
    return {
        "status": "ok",
        "port": BACKEND_PORT,
        "bundle_version": store.bundle_version,
        "ollama_url": OLLAMA_URL,
        "model": MODEL,
        "index": store.runtime_info(),
        "host": os.environ.get("HOSTNAME", ""),
    }


@api.post("/auth/login", summary="S-01 로컬 로그인 (SQLite)")
def login(request: LoginRequest):
    result = get_db().authenticate(request.username.strip(), request.password)
    if not result:
        raise HTTPException(status_code=401, detail="아이디 또는 비밀번호가 올바르지 않습니다.")
    log_line(f"[로그인] user={result['username']} role={result['role']}")
    return result


@api.get("/auth/verify", summary="토큰 유효성 확인")
def verify_token(token: str):
    payload = verify_access_token(token)
    if not payload:
        raise HTTPException(status_code=401, detail="유효하지 않거나 만료된 토큰입니다.")
    return {"valid": True, "user": payload}


@api.post("/chat", response_model=ChatResponse, summary="S-02 동기 질의")
def chat(request: ChatRequest):
    question = check_question(request.question)
    log_line(f"[요청] /chat {question}")

    started = time.perf_counter()
    result = rag_graph.invoke(new_state(question, filter_preset=request.filter_preset))
    elapsed = time.perf_counter() - started
    payload = final_payload(result, elapsed)
    _record_question_log(request, payload)

    log_line(f"[응답] {elapsed:.2f}초 · 판정 {payload['judgment']} · 전략 {payload['strategy']}")
    return ChatResponse(**payload)


@api.post("/chat_async", response_model=ChatResponse, summary="S-02 비동기 질의")
async def chat_async(request: ChatRequest):
    question = check_question(request.question)
    log_line(f"[요청] /chat_async {question}")

    started = time.perf_counter()
    result = await rag_graph.ainvoke(new_state(question, filter_preset=request.filter_preset))
    elapsed = time.perf_counter() - started
    payload = final_payload(result, elapsed)
    _record_question_log(request, payload)

    log_line(f"[응답] {elapsed:.2f}초 · 판정 {payload['judgment']} · 전략 {payload['strategy']}")
    return ChatResponse(**payload)


@api.post("/chat/stream", summary="S-02 SSE 스트리밍 질의")
@api.post("/chat_stream", include_in_schema=False)
def chat_stream(request: ChatRequest):
    question = check_question(request.question)
    log_line(f"[요청] /chat/stream {question}")
    return StreamingResponse(event_stream(request), media_type="text/event-stream")


@api.post("/classify", response_model=ChatResponse, summary="항목 단건 판별 REST")
def classify(request: ClassifyRequest):
    parts = [request.item_text.strip()]
    if request.account.strip():
        parts.append(f"(계정: {request.account.strip()})")
    if request.department.strip():
        parts.append(f"(부서: {request.department.strip()})")
    combined = " ".join(p for p in parts if p)
    question = check_question(combined)
    log_line(f"[요청] /classify {question}")

    started = time.perf_counter()
    result = rag_graph.invoke(new_state(question, filter_preset=request.filter_preset))
    elapsed = time.perf_counter() - started
    payload = final_payload(result, elapsed)
    log_line(f"[응답] /classify {elapsed:.2f}초 · 판정 {payload['judgment']}")
    return ChatResponse(**payload)


@api.get("/evidence", summary="S-04 등록된 근거 사전 목록")
def list_evidences():
    return {"items": get_store().list_evidences()}


@api.get("/evidence/{code}", summary="S-04 근거코드 조회 및 역추적")
def get_evidence(code: str):
    item = get_store().get_evidence(code)
    if not item:
        raise HTTPException(status_code=404, detail=f"등록되지 않은 근거코드입니다: {code}")
    return item


@api.get("/hitl/figures", summary="S-05 그림 HITL 검토 큐 조회")
def list_figure_hitl():
    store = get_store()
    return {"bundle_version": store.bundle_version, "items": store.list_figures()}


@api.get("/hitl/figures/{code}/page", response_class=Response, summary="그림 검토용 PDF 원본 페이지")
def get_figure_page(code: str):
    import pymupdf

    store = get_store()
    figure = store.get_figure(code)
    if figure is None:
        raise HTTPException(status_code=404, detail="그림 검토 큐에 없는 근거코드입니다.")

    document = next(
        (doc for doc in store.manifest.get("documents", []) if doc["doc_id"] == figure["doc_id"]),
        None,
    )
    if document is None:
        raise HTTPException(status_code=404, detail="팩에 등록된 원본 PDF가 없습니다.")

    raw_dir = (Path(DATA_DIR) / "raw").resolve()
    pdf_path = (raw_dir / document["file_name"]).resolve()
    if pdf_path.parent != raw_dir or pdf_path.suffix.lower() != ".pdf" or not pdf_path.is_file():
        raise HTTPException(status_code=404, detail="원본 PDF 파일을 찾을 수 없습니다.")

    try:
        with pymupdf.open(pdf_path) as pdf:
            page_number = figure["page"]
            if not 1 <= page_number <= pdf.page_count:
                raise HTTPException(status_code=404, detail="원본 PDF에 해당 페이지가 없습니다.")
            page = pdf[page_number - 1]
            image = page.get_pixmap(dpi=144, alpha=False).tobytes("png")
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=500, detail="원본 PDF 페이지를 렌더링할 수 없습니다.") from exc
    return Response(content=image, media_type="image/png")


@api.post("/hitl/figures", summary="S-05 그림 HITL 수정·승인 → 단건 재임베딩 · 버전 갱신")
def update_figure_hitl(request: FigureHitlRequest):
    store = get_store()
    current = store.get_figure(request.evd_code)
    if current is None:
        raise HTTPException(status_code=404, detail=f"그림 검토 큐에 없는 코드입니다: {request.evd_code}")
    before = current.get("approved_caption") or current.get("suggested_caption") or ""
    try:
        updated = store.upsert_figure_hitl(
            evd_code=request.evd_code,
            caption=request.caption,
            structure_summary=request.structure_summary,
            keywords=request.keywords,
            reviewer=request.reviewer,
            action=request.action,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    get_db().log_figure_hitl(
        evd_code=request.evd_code,
        reviewer=request.reviewer,
        action=request.action,
        before_caption=before,
        after_caption=request.caption,
        bundle_version=store.bundle_version,
    )
    return {"status": "ok", "bundle_version": store.bundle_version, "figure": updated}


@api.post("/eval/ragas", summary="S-06 단건 RAGAS 평가(핵심 3지표) + 질문 개선 선택지")
def eval_single_ragas(request: RagasSingleRequest):
    question = check_question(request.question)
    result = evaluate_single_ragas(
        question=question,
        answer=request.answer,
        contexts=request.contexts,
        evidence_codes=request.evidence_codes,
    )
    log_line(f"[RAGAS 단건] {question} → {result['scores']} (passed={result['passed']})")
    return result


@api.get("/stats/questions", summary="S-07 질문 유형별 어려움 통계")
def stats_questions():
    return get_db().get_question_stats()


@api.get("/admin/manifest", summary="S-09 현재 묶음 버전 및 문서 목록")
def admin_manifest():
    return get_store().manifest


if __name__ == "__main__":
    import uvicorn

    check_port(BACKEND_PORT)
    log_title(
        "Advisor-Backend",
        "This ISIT Advisor 백엔드: /health · /chat · /chat_async · /chat/stream · /classify · /evidence · /hitl/figures · /eval/ragas",
        "LangGraph 2단계 조건부 Edge와 로컬 다층 인덱스로 정보보호 공시 IT/IS 판별 및 근거 검증을 수행한다",
    )
    log_call(
        "서버 설정",
        answer_model=MODEL,
        embedding_model=EMBEDDING_MODEL,
        reranker=RERANK_MODEL_NAME + " (CPU)",
        ollama_url=OLLAMA_URL,
        port=BACKEND_PORT,
    )
    log_result(f"Swagger 화면: http://localhost:{BACKEND_PORT}/docs", "종료할 때는 Ctrl + C")
    uvicorn.run(api, host="0.0.0.0", port=BACKEND_PORT)
