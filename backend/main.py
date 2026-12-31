"""This ISIT Advisor FastAPI 백엔드 서버 (main.py)

Test4_1_server.py의 REST + SSE 스트리밍 패턴과 교육 표준 로그 함수를 계승한다.
실행:
  - 직접 실행: cd backend && BACKEND_PORT=8017 python main.py
  - Uvicorn : cd backend && uvicorn main:api --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import smtplib
import time
from pathlib import Path
from threading import Lock
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Header
from starlette.concurrency import run_in_threadpool

import dialogue_manager as sessions
from routing_graph import build_router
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
from mail_sender import MAX_ATTACHMENT_BYTES, is_smtp_configured, send_mail, smtp_config
from pdf_highlight import render_highlighted_page
from rag_store import get_store
from ragas_single import evaluate_single_ragas

# 서버 기동 시 LangGraph 1회 컴파일
rag_graph = build_graph()
ROUTING = os.getenv("INTENT_ROUTER_ENABLED", "false").lower() in ("true", "yes", "1", "on")
router_graph = build_router(rag_graph) if ROUTING else None


# ---------------------------------------------------------------- 요청 · 응답 스키마
class SvgRenderRequest(BaseModel):
    svg: str
    scale: float = Field(default=1.5, ge=0.5, le=2.5)


class MailSendRequest(BaseModel):
    to_email: str = Field(..., min_length=3, max_length=500)
    subject: str = Field(..., min_length=1, max_length=200)
    body: str = Field(default="", max_length=50_000)
    attachment_name: str = Field(default="", max_length=160)
    attachment_b64: str = Field(default="")


class LoginRequest(BaseModel):
    username: str = Field(..., examples=["user"])
    password: str = Field(..., examples=["user1234!"])


class ChatRequest(BaseModel):
    response_mode: Literal["auto", "full", "brief"] | None = None
    conversation_id: str | None = Field(None, max_length=64)
    request_id: str | None = Field(None, max_length=64)
    pending_id: str | None = Field(None, max_length=64)
    choice: str | None = Field(None, max_length=512)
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
    pending: list[dict] | None = None
    status: str | None = None
    action_results: list[dict] | None = None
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


def _require_login(auth: str):
    if not isinstance(auth, str) or not auth.startswith("Bearer "):
        raise HTTPException(401, "로그인이 필요합니다.")
    return verify_token(auth[7:])["user"]


def _owner(auth):
    if not ROUTING:
        raise HTTPException(409, "신규 라우터가 비활성화되어 있습니다.")
    if not isinstance(auth, str) or not auth.startswith("Bearer "):
        raise HTTPException(401, "로그인이 필요합니다.")
    return verify_token(auth[7:])["user"]


@api.post("/conversation")
def open_conversation(authorization: str = Header("")):
    return {"conversation_id": sessions.create(_owner(authorization)["sub"])}


@api.delete("/conversation/{key}")
def close_conversation(key: str, authorization: str = Header("")):
    sessions.lookup(key, _owner(authorization)["sub"], close=True)
    return {"closed": True}


def _session(req, auth):
    if not req.conversation_id:
        if req.pending_id or req.choice:
            raise HTTPException(409, "대화 번호가 필요합니다.")
        return None
    user = _owner(auth)
    req.username, req.role = user["sub"], user["role"]
    if bool(req.pending_id) != bool(req.choice):
        raise HTTPException(422, "확인 번호와 선택을 함께 보내 주세요.")
    if req.filter_preset not in (None, "with_criteria", "with_reference", "official_only"):
        raise HTTPException(422, "지원하지 않는 검색 범위입니다.")
    return sessions.lookup(req.conversation_id, user["sub"])


def _routed(req, session, notify=None):
    def process(dialogue):
        start = time.perf_counter()
        state = {"request": req, "dialogue": dialogue}
        visited = []
        for mode, chunk in router_graph.stream(state, stream_mode=["updates", "values"]):
            if mode == "values":
                state = chunk
            else:
                for node in chunk:
                    visited.append(node)
                    if notify:
                        notify(node)
        result = state["payload"]
        result["seconds"] = round(time.perf_counter() - start, 3)
        return add_diagrams(result, router_graph, visited)

    payload, fresh = session.run(req, process)
    if fresh and payload["status"] == "done":
        _record_question_log(req, payload)
    return payload


def routed_stream(req, session):
    from queue import SimpleQueue
    from threading import Thread

    events = SimpleQueue()

    def produce():
        try:
            result = _routed(req, session, lambda node: events.put(("node", {"node": node, "label": NODE_LABELS[node]})))
            events.put(("done", result))
        except HTTPException as exc:
            events.put(("error", {"message": exc.detail}))
        except Exception:
            events.put(("error", {"message": "질문 처리 중 오류가 발생했습니다."}))

    yield sse_event("start", {"question": req.question, "bundle_version": get_store().bundle_version})
    Thread(target=produce, daemon=True).start()
    while True:
        event, data = events.get()
        yield sse_event(event, data)
        if event in ("done", "error"):
            break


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
        "intent_router": ROUTING,
        "port": BACKEND_PORT,
        "bundle_version": store.bundle_version,
        "ollama_url": OLLAMA_URL,
        "model": MODEL,
        "index": store.runtime_info(),
        "host": os.environ.get("HOSTNAME", ""),
        "smtp_configured": is_smtp_configured(),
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


@api.post("/chat", response_model=ChatResponse, response_model_exclude_none=True, summary="S-02 동기 질의")
def chat(request: ChatRequest, authorization: str = Header("")):
    question = check_question(request.question)
    session = _session(request, authorization)
    if session:
        return _routed(request, session)
    log_line(f"[요청] /chat {question}")

    started = time.perf_counter()
    result = rag_graph.invoke(new_state(question, filter_preset=request.filter_preset))
    elapsed = time.perf_counter() - started
    payload = final_payload(result, elapsed)
    _record_question_log(request, payload)

    log_line(f"[응답] {elapsed:.2f}초 · 판정 {payload['judgment']} · 전략 {payload['strategy']}")
    return ChatResponse(**payload)


@api.post("/chat_async", response_model=ChatResponse, response_model_exclude_none=True, summary="S-02 비동기 질의")
async def chat_async(request: ChatRequest, authorization: str = Header("")):
    question = check_question(request.question)
    session = _session(request, authorization)
    if session:
        return await run_in_threadpool(_routed, request, session)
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
def chat_stream(request: ChatRequest, authorization: str = Header("")):
    question = check_question(request.question)
    session = _session(request, authorization)
    if session:
        return StreamingResponse(routed_stream(request, session), media_type="text/event-stream")
    log_line(f"[요청] /chat/stream {question}")
    return StreamingResponse(event_stream(request), media_type="text/event-stream")


@api.post("/classify", response_model=ChatResponse, response_model_exclude_none=True, summary="항목 단건 판별 REST")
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
    store = get_store()
    figure = store.get_figure(code)
    if figure is None:
        raise HTTPException(status_code=404, detail="그림 검토 큐에 없는 근거코드입니다.")

    return _pdf_page(store, figure, highlight=False)


@api.get("/evidence/{code}/page", response_class=Response, summary="인용 근거의 원본 PDF 페이지 이미지")
def get_evidence_page(code: str, q: str = "", terms: str = "", highlight: bool | None = None):
    store = get_store()
    item = store.get_evidence(code)
    if not item or not isinstance(item.get("page"), int):
        raise HTTPException(status_code=404, detail="이 근거에 연결된 원본 페이지가 없습니다.")
    term_list = [t.strip() for t in terms.split(",") if t.strip()]
    do_highlight = highlight if highlight is not None else bool(q.strip() or term_list)
    return _pdf_page(store, item, question=q, terms=term_list, highlight=do_highlight)


_pdf_lock = Lock()


def _pdf_page(store, item, question: str = "", terms: list[str] | tuple[str, ...] = (), highlight: bool = True):
    document = next(
        (doc for doc in store.manifest.get("documents", []) if doc["doc_id"] == item.get("doc_id")),
        None,
    )
    if document is None:
        raise HTTPException(status_code=404, detail="팩에 등록된 원본 PDF가 없습니다.")

    raw_dir = (Path(DATA_DIR) / "raw").resolve()
    pdf_path = (raw_dir / document["file_name"]).resolve()
    if pdf_path.parent != raw_dir or pdf_path.suffix.lower() != ".pdf" or not pdf_path.is_file():
        raise HTTPException(status_code=404, detail="원본 PDF 파일을 찾을 수 없습니다.")

    chunk_text = (store.index.chunks.get(item.get("evd_code", "")) or {}).get("text", "")
    try:
        with _pdf_lock:
            image, meta = render_highlighted_page(
                pdf_path,
                item["page"],
                item,
                chunk_text=chunk_text,
                question=question,
                terms=terms,
                store=store,
                highlight=highlight,
            )
    except IndexError as exc:
        raise HTTPException(status_code=404, detail="원본 PDF에 해당 페이지가 없습니다.") from exc
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=500, detail="원본 PDF 페이지를 렌더링할 수 없습니다.") from exc
    return Response(
        content=image,
        media_type="image/png",
        headers={
            "X-Highlight-Mode": meta["mode"],
            "X-Highlight-Boxes": str(meta["boxes"]),
            "X-Highlight-Keywords": str(meta["keywords"]),
        },
    )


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


@api.post("/render/svg-png", summary="SVG 판별 과정 그림을 PNG로 변환")
def render_svg_png(request: SvgRenderRequest):
    svg_text = (request.svg or "").strip()
    if not svg_text.startswith("<svg") or len(svg_text) > 500_000:
        raise HTTPException(status_code=400, detail="유효한 SVG 문자열이 아닙니다.")
    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf  # type: ignore[no-redef]
    scale = min(max(float(request.scale), 0.5), 2.5)
    try:
        doc = pymupdf.open(stream=svg_text.encode("utf-8"), filetype="svg")
        try:
            pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(scale, scale))
            return Response(content=pix.tobytes("png"), media_type="image/png")
        finally:
            doc.close()
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"SVG 변환 실패: {exc}")


@api.get("/mail/status", summary="서버 SMTP 메일 발송 설정 여부 확인")
def mail_status():
    configured = is_smtp_configured()
    return {
        "configured": configured,
        "from_addr": smtp_config()["from_addr"] if configured else "",
    }


@api.post("/mail/send", summary="대화 기록 메일 발송 (Word .docx 첨부 지원)")
def mail_send(request: MailSendRequest, authorization: str = Header("")):
    user = _require_login(authorization)
    if not is_smtp_configured():
        raise HTTPException(
            status_code=503,
            detail="서버에 SMTP 메일 설정이 되어 있지 않습니다. .env에 SMTP_HOST, SMTP_USER, SMTP_PASSWORD를 설정해 주세요.",
        )
    attachment_bytes = b""
    if request.attachment_b64:
        try:
            attachment_bytes = base64.b64decode(request.attachment_b64, validate=True)
        except (ValueError, binascii.Error):
            raise HTTPException(status_code=422, detail="첨부 파일 인코딩이 올바르지 않습니다.")
        if len(attachment_bytes) > MAX_ATTACHMENT_BYTES:
            raise HTTPException(status_code=413, detail="첨부 파일 크기가 10MB 제한을 초과했습니다.")
    try:
        result = send_mail(
            to_email=request.to_email,
            subject=request.subject,
            body=request.body,
            attachment_name=request.attachment_name,
            attachment_bytes=attachment_bytes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except smtplib.SMTPAuthenticationError:
        raise HTTPException(
            status_code=502,
            detail="SMTP 로그인에 실패했습니다. 메일 계정과 앱 비밀번호를 확인해 주세요.",
        )
    except (smtplib.SMTPException, OSError) as exc:
        raise HTTPException(status_code=502, detail=f"메일 서버 연결/발송 실패: {exc}")
    log_line(
        f"[메일 발송] user={user.get('sub', '-')} to={','.join(result['recipients'])} "
        f"file={result['attachment'] or '-'}"
    )
    return result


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
