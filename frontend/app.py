"""This ISIT Advisor Streamlit 프론트엔드 (app.py)

모바일 퍼스트(세로 1열 · st.expander) 일반 사용자 화면 + 관리자/LLMOps 화면(S-01~S-09).
실행: BACKEND_URL=http://127.0.0.1:8017 streamlit run app.py --server.port 8517
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

import requests
import streamlit as st

from sse_client import check_server, handle_event, stream_chat

BACKEND_URL = os.environ.get("BACKEND_URL", "http://127.0.0.1:8017")

SAMPLE_QUESTIONS = [
    "서버실 에어컨 설치비는 IT 투자액에 들어가나요?",
    "CCTV 구매비는 정보보호 투자로 인정되나요?",
    "보안관제 전용회선 이용료와 일반 인터넷회선비는 어떻게 다르게 분류하나요?",
    "스마트냉장고를 구내식당에 설치했는데 IT 자산으로 잡아야 하나요?",
    "정보보호 교육훈련비는 IS 비용으로 인정되나요? 일반 직무교육과 차이는요?",
    "AEO 인증 비용은 IT·IS 투자에 포함되나요?",
    "에어컨 비용은요?",
]

st.set_page_config(page_title="This ISIT Advisor", page_icon="🛡️", layout="centered")


def _init_session() -> None:
    defaults = {
        "auth": None,
        "history": [],
        "pending_question": "",
        "prev_ragas": None,
        "last_ragas": None,
        "filter_preset": "with_criteria",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def render_login() -> None:
    """S-01 로컬 로그인 화면."""
    st.title("🛡️ This ISIT Advisor")
    st.caption("정보보호 공시 IT·IS 투자액 판별 · 근거 검증 로컬 LLM RAG Agent")
    with st.form("login_form"):
        username = st.text_input("아이디", value="user", placeholder="admin 또는 user")
        password = st.text_input("비밀번호", value="user1234!", type="password")
        submitted = st.form_submit_button("로컬 로그인", use_container_width=True)
    if submitted:
        try:
            resp = requests.post(
                f"{BACKEND_URL}/auth/login",
                json={"username": username, "password": password},
                timeout=5,
            )
            if resp.status_code == 200:
                st.session_state.auth = resp.json()
                st.rerun()
            else:
                st.error(resp.json().get("detail", "로그인 실패"))
        except requests.RequestException as exc:
            st.error(f"백엔드 서버에 연결할 수 없습니다: {exc}")
    st.info("기본 테스트 계정: `user / user1234!` (일반 사용자) · `admin / admin1234!` (관리자/검토자)")


def _run_question(question: str, is_retry: bool = False, used_suggestion: bool = False) -> dict[str, Any]:
    auth = st.session_state.auth or {"username": "anonymous", "role": "user"}
    payload = {
        "question": question,
        "filter_preset": st.session_state.filter_preset,
        "username": auth["username"],
        "role": auth["role"],
        "is_retry": is_retry,
        "used_suggestion": used_suggestion,
    }
    status = st.status("고급 RAG 그래프 실행 중...", expanded=True)
    result: dict[str, Any] = {}
    asyncio.run(stream_chat(BACKEND_URL, payload, lambda ev, dt: handle_event(ev, dt, status, result)))
    return result


def _render_diagram(source: str, alt: str) -> None:
    """Mermaid 그림. Streamlit에 내장된 기능으로 그리므로 외부 사이트로 내용이 나가지 않는다."""
    if hasattr(st, "mermaid_chart"):
        st.mermaid_chart(source, alt=alt)
    else:
        st.caption("그림을 보려면 Streamlit을 최신 버전으로 올려 주세요. 아래는 그림 원본입니다.")
        st.code(source, language="mermaid")


def _render_result_card(res: dict[str, Any], idx: int) -> None:
    """모바일 퍼스트 1열 결과 카드 + S-03 추적 expander + S-06 단건 RAGAS."""
    if "answer" not in res:
        st.error("답변을 받지 못했습니다: " + str(res.get("error", "")))
        return

    st.markdown(res["answer"])
    codes = res.get("evidence_codes") or []
    st.caption(
        f"판정 `{res.get('judgment')}` · 신뢰도 `{int(res.get('confidence', 0) * 100)}%` · "
        f"유형 `{res.get('input_type')}` · 전략 `{res.get('strategy')}` · {res.get('seconds', 0)}초"
    )
    if codes:
        st.caption("근거코드: " + " · ".join(f"`{c}`" for c in codes))

    trace = res.get("trace") or {}
    with st.expander("S-03 결정 과정 · 근거 추적 펼치기", expanded=False):
        if trace.get("q_path"):
            st.markdown("**결정 경로 (Q1~Q5)**")
            for step in trace["q_path"]:
                st.markdown(f"- {step}")
        if trace.get("rejected_alternatives"):
            st.markdown("**탈락한 대안**")
            for alt in trace["rejected_alternatives"]:
                st.markdown(f"- {alt}")
        if trace.get("counterexample"):
            st.markdown(f"**반례**: {trace['counterexample']}")
        if trace.get("conflicts"):
            st.warning("충돌 경고: " + " / ".join(trace["conflicts"]))
        st.caption(f"번들 버전: `{trace.get('bundle_version')}` · 모델: `{trace.get('model')}`")

    diagrams = trace.get("diagrams") or {}
    if diagrams.get("judgment") or diagrams.get("execution"):
        if st.toggle("판별 과정 그림 보기", key=f"diagram_{idx}"):
            if diagrams.get("judgment"):
                st.markdown("**판정 과정**")
                _render_diagram(diagrams["judgment"], f"판정 과정: {res.get('judgment')}")
            if diagrams.get("execution"):
                st.markdown("**실행 경로 (LangGraph)**")
                st.caption("진한 색은 이번 질문이 지나간 단계, 회색은 건너뛴 단계입니다.")
                _render_diagram(diagrams["execution"], "LangGraph 실행 경로")

    # S-08 인터넷 검색 승인 게이트
    if trace.get("needs_web_search"):
        with st.expander("S-08 외부 검색 승인 게이트 (기업 맥락 제외)", expanded=True):
            draft = st.text_input("공개 검색어 초안", value=trace.get("web_search_draft", ""), key=f"web_{idx}")
            st.caption("검색 결과는 저신뢰 정보로 취급되며 근거 사전 등록·검증 전에는 인용하지 않습니다.")
            if st.button("외부 검색 승인 (브라우저 링크 생성)", key=f"web_btn_{idx}"):
                st.markdown(f"[승인된 공개 검색 열기](https://www.google.com/search?q={draft.replace(' ', '+')})")

    # 모호/보류 되묻기 선택지 버튼
    clarify_opts = trace.get("clarify_options") or []
    if clarify_opts:
        st.markdown("**되묻기 선택지 (클릭하여 재질문)**")
        for opt_i, opt in enumerate(clarify_opts):
            if st.button(opt, key=f"clarify_{idx}_{opt_i}", use_container_width=True):
                st.session_state.pending_question = opt
                st.rerun()

    # S-06 단건 RAGAS 평가 버튼
    if st.button("S-06 단건 RAGAS 평가 (핵심 3지표)", key=f"ragas_btn_{idx}", use_container_width=True):
        try:
            resp = requests.post(
                f"{BACKEND_URL}/eval/ragas",
                json={
                    "question": res["question"],
                    "answer": res["answer"],
                    "contexts": res.get("contexts") or [],
                    "evidence_codes": codes,
                },
                timeout=30,
            )
            if resp.status_code == 200:
                if st.session_state.last_ragas:
                    st.session_state.prev_ragas = st.session_state.last_ragas
                st.session_state.last_ragas = {"question": res["question"], **resp.json()}
        except requests.RequestException as exc:
            st.error(f"RAGAS 평가 오류: {exc}")


def render_chat_page() -> None:
    """S-02 메인 채팅 + S-06 단건 RAGAS 전/후 비교."""
    st.subheader("💬 정보보호 공시 판별 채팅 (S-02)")
    preset = st.selectbox(
        "검색 범위 프리셋 (Metadata Filter)",
        options=["with_criteria", "official_only", "with_reference"],
        format_func=lambda k: {
            "with_criteria": "기본 (공식 문서 + 자체 기준 + 승인 그림)",
            "official_only": "공식 근거 전용 (가이드라인·FAQ current만)",
            "with_reference": "참고 포함 (실무교육 참고자료 포함)",
        }[k],
        key="filter_preset",
    )
    st.caption(f"적용 프리셋: `{preset}`")

    with st.expander("대표 질문 빠르게 넣기", expanded=False):
        for i, q in enumerate(SAMPLE_QUESTIONS):
            if st.button(q, key=f"sample_{i}", use_container_width=True):
                st.session_state.pending_question = q
                st.rerun()

    for idx, msg in enumerate(st.session_state.history):
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["text"])
            else:
                _render_result_card(msg["data"], idx)

    # S-06 단건 RAGAS 결과 & 개선 선택지 재실행
    if st.session_state.last_ragas:
        r = st.session_state.last_ragas
        with st.expander("S-06 단건 RAGAS 평가 결과 & 질문 개선 HITL", expanded=True):
            scores = r["scores"]
            base = r["baseline"]
            st.markdown(
                f"- **Faithfulness**: `{scores['faithfulness']:.3f}` (기준선 {base['faithfulness']:.2f})\n"
                f"- **Answer Relevancy**: `{scores['answer_relevancy']:.3f}` (기준선 {base['answer_relevancy']:.2f})\n"
                f"- **Context Precision**: `{scores['context_precision']:.3f}` (기준선 {base['context_precision']:.2f})"
            )
            for d in r.get("diagnostics") or []:
                st.info(d)
            if st.session_state.prev_ragas:
                p_sc = st.session_state.prev_ragas["scores"]
                st.markdown("**전/후 지표 비교**")
                st.table(
                    [
                        {
                            "지표": k,
                            "이전": round(p_sc[k], 3),
                            "현재": round(scores[k], 3),
                            "변화": f"{scores[k] - p_sc[k]:+.3f}",
                        }
                        for k in ("faithfulness", "answer_relevancy", "context_precision")
                    ]
                )
            for s_i, sug in enumerate(r.get("suggestions") or []):
                if st.button(
                    f"개선안 재실행: {sug['label']}",
                    key=f"ragas_sug_{s_i}",
                    use_container_width=True,
                ):
                    st.session_state.pending_question = sug["improved_question"]
                    st.rerun()

    typed = st.chat_input("항목, 복합명사, 단일 단어 또는 제도 질문을 입력하세요")
    question = typed or st.session_state.pending_question
    if question:
        used_sug = bool(st.session_state.pending_question)
        st.session_state.pending_question = ""
        st.session_state.history.append({"role": "user", "text": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            res = _run_question(question, is_retry=used_sug, used_suggestion=used_sug)
            _render_result_card(res, len(st.session_state.history))
        st.session_state.history.append({"role": "assistant", "data": res})


def render_evidence_page() -> None:
    """S-04 근거 사전 조회."""
    st.subheader("📚 근거 사전 조회 (S-04)")
    code = st.text_input("근거코드 검색 (예: EVD-GDL-2025-p060-01, EVD-FAQ-2025-Q076, IS-02-007)")
    if st.button("코드 조회", use_container_width=True) and code.strip():
        resp = requests.get(f"{BACKEND_URL}/evidence/{code.strip()}", timeout=5)
        if resp.status_code == 200:
            st.json(resp.json())
        else:
            st.warning(resp.json().get("detail", "조회 결과 없음"))

    with st.expander("등록된 근거 목록 보기", expanded=True):
        resp = requests.get(f"{BACKEND_URL}/evidence", timeout=5)
        if resp.status_code == 200:
            for item in resp.json().get("items", []):
                st.markdown(f"- **`{item['evd_code']}`** ({item['doc_type']} / {item['legal_status']}) — {item['title']}")


def render_figure_hitl_page() -> None:
    """S-05 PDF 그림 HITL 검토 큐 (관리자)."""
    st.subheader("🖼️ PDF 그림 HITL 검토 큐 (S-05)")
    resp = requests.get(f"{BACKEND_URL}/hitl/figures", timeout=5)
    if resp.status_code != 200:
        st.error("그림 큐를 불러오지 못했습니다.")
        return
    data = resp.json()
    st.caption(f"현재 번들 버전: `{data.get('bundle_version')}`")
    figures = data.get("items", [])
    if not figures:
        st.info("검토할 그림이 없습니다.")
        return
    only_pending = st.toggle("검토 대기(pending)만 보기", value=True)
    pool = [f for f in figures if f.get("hitl_status") == "pending"] if only_pending else figures
    if not pool:
        st.success("검토 대기 그림이 없습니다.")
        return
    labels = {f"{f['evd_code']} · p.{f.get('page')} · {f.get('hitl_status')}": f for f in pool}
    fig = labels[st.selectbox(f"그림 선택 ({len(pool)}건)", list(labels))]
    try:
        preview = requests.get(f"{BACKEND_URL}/hitl/figures/{fig['evd_code']}/page", timeout=10)
        preview.raise_for_status()
        source = fig.get("source_file") or "원본 PDF"
        st.image(preview.content, caption=f"{source} · PDF {fig['page']}쪽", width="stretch")
    except requests.RequestException:
        st.warning("원본 PDF 페이지를 불러오지 못했습니다.")

    with st.form(f"fig_{fig['evd_code']}"):
        st.markdown(f"**`{fig['evd_code']}`** · p.{fig.get('page')} · 상태: `{fig.get('hitl_status')}`")
        caption = st.text_area(
            "캡션 수정/승인",
            value=fig.get("approved_caption") or fig.get("suggested_caption", ""),
        )
        structure = st.text_input("표/도식 구조 요약", value=fig.get("structure_summary", ""))
        kws = st.text_input("핵심 키워드 (쉼표 구분)", value=", ".join(fig.get("keywords") or []))
        if st.form_submit_button("수정·승인 후 단건 재임베딩", use_container_width=True):
            post = requests.post(
                f"{BACKEND_URL}/hitl/figures",
                json={
                    "evd_code": fig["evd_code"],
                    "caption": caption,
                    "structure_summary": structure,
                    "keywords": [x.strip() for x in kws.split(",") if x.strip()],
                    "reviewer": st.session_state.auth["username"],
                    "action": "corrected",
                },
                timeout=10,
            )
            if post.status_code == 200:
                st.success(f"재색인 완료! 새 번들 버전: {post.json().get('bundle_version')}")
                st.rerun()


def render_stats_and_admin_page() -> None:
    """S-07 질문 통계 & S-09 관리자 번들 확인."""
    st.subheader("📊 질문 통계 (S-07) & 관리자 (S-09)")
    st_resp = requests.get(f"{BACKEND_URL}/stats/questions", timeout=5)
    if st_resp.status_code == 200:
        stats = st_resp.json()
        st.metric("누적 질의 수", stats.get("total_questions", 0))
        if stats.get("by_intent"):
            st.markdown("**유형별 어려움 지표 (보류율·재질문율 순)**")
            st.table(stats["by_intent"])
        if stats.get("by_input_type"):
            st.markdown("**입력 형태별 분포**")
            st.table(stats["by_input_type"])

    m_resp = requests.get(f"{BACKEND_URL}/admin/manifest", timeout=5)
    if m_resp.status_code == 200:
        with st.expander("S-09 현재 번들 Manifest", expanded=False):
            st.json(m_resp.json())


def main() -> None:
    _init_session()
    health = check_server(BACKEND_URL)

    with st.sidebar:
        st.markdown("### 🛡️ This ISIT Advisor")
        if health:
            st.success(f"서버 연결됨 · `{health.get('bundle_version')}`")
        else:
            st.error(f"서버 미연결 · {BACKEND_URL}")

        if st.session_state.auth:
            user = st.session_state.auth
            st.caption(f"사용자: `{user['username']}` ({user['role']})")
            menus = ["S-02 메인 채팅", "S-04 근거 사전"]
            if user["role"] == "admin":
                menus += ["S-05 그림 HITL", "S-07/S-09 통계·관리"]
            page = st.radio("메뉴", menus)
            if st.button("로그아웃", use_container_width=True):
                st.session_state.auth = None
                st.rerun()
        else:
            page = "login"

    if not st.session_state.auth:
        render_login()
        return

    if page == "S-02 메인 채팅":
        render_chat_page()
    elif page == "S-04 근거 사전":
        render_evidence_page()
    elif page == "S-05 그림 HITL":
        render_figure_hitl_page()
    elif page == "S-07/S-09 통계·관리":
        render_stats_and_admin_page()


if __name__ == "__main__":
    main()
