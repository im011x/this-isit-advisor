"""This ISIT Advisor Streamlit 프론트엔드 (app.py)

모바일 퍼스트(세로 1열 · st.expander) 일반 사용자 화면 + 관리자/LLMOps 화면(S-01~S-09).
실행: BACKEND_URL=http://127.0.0.1:8017 streamlit run app.py --server.port 8517
"""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from uuid import uuid4
import os
import re
import time
from urllib.parse import quote
from typing import Any

import requests
import streamlit as st

from chat_export import (
    DOCX_MIME,
    build_chat_docx,
    build_chat_plain_text,
    build_mailto_url,
    make_export_filename,
    make_mail_subject,
)
from sse_client import check_server, handle_event, stream_chat

BACKEND_URL = os.environ.get("BACKEND_URL", "http://127.0.0.1:8017")

RESPONSE_MODES = {"자동": "auto", "종합 안내": "full", "판별만": "brief"}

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
        "conversation": "",
        "consumed": [],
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
    started = time.perf_counter()
    auth = st.session_state.auth or {"username": "anonymous", "role": "user"}
    payload = {
        "question": question,
        "filter_preset": None if st.session_state.filter_preset == "auto" else st.session_state.filter_preset,
        "username": auth["username"],
        "role": auth["role"],
        "is_retry": is_retry,
        "used_suggestion": used_suggestion,
    }
    session = st.session_state
    if session.routing:
        if not session.conversation:
            try:
                resp = requests.post(f"{BACKEND_URL}/conversation", headers=_headers(), timeout=5)
                resp.raise_for_status()
                session.conversation = resp.json()["conversation_id"]
            except requests.RequestException:
                return {
                    "error": "대화를 열 수 없습니다. 서버와 로그인 상태를 확인해 주세요.",
                    "seconds": round(time.perf_counter() - started, 2),
                }
        payload.update(conversation_id=session.conversation, request_id=uuid4().hex,
                       response_mode=RESPONSE_MODES[session.mode_picker])
        selection = session.pop("selection", None)
        if selection:
            payload.update(pending_id=selection[0], choice=selection[1])
    status = st.status("고급 RAG 그래프 실행 중...", expanded=True)
    result: dict[str, Any] = {}
    token = auth.get("access_token", "") if session.routing else ""
    asyncio.run(stream_chat(BACKEND_URL, payload, lambda ev, dt: handle_event(ev, dt, status, result), token=token))
    if session.routing and selection and "answer" in result:
        session.consumed.append(selection[0])
    if result.get("seconds") is None:
        result["seconds"] = round(time.perf_counter() - started, 2)
    return result


def _render_diagram(source: str, alt: str) -> None:
    """Mermaid 그림. Streamlit에 내장된 기능으로 그리므로 외부 사이트로 내용이 나가지 않는다."""
    if hasattr(st, "mermaid_chart"):
        st.mermaid_chart(source, alt=alt)
    else:
        st.caption("그림을 보려면 Streamlit을 최신 버전으로 올려 주세요. 아래는 그림 원본입니다.")
        st.code(source, language="mermaid")


def _headers():
    return {"Authorization": "Bearer " + st.session_state.auth["access_token"]}


def _reset_chat():
    if st.session_state.conversation:
        try:
            requests.delete(f"{BACKEND_URL}/conversation/{st.session_state.conversation}", headers=_headers(), timeout=5)
        except requests.RequestException:
            st.warning("서버 연결 실패로 이전 대화는 만료 시 삭제됩니다.")
    for key in ("conversation", "history", "consumed", "pending_question", "pending_display", "selection", "prev_ragas", "last_ragas", "mode_picker", "sync_mode", "suggested", "close_mobile_sidebar", "scroll_to_bottom", "scroll_seq"):
        st.session_state.pop(key, None)


def _busy():
    return bool(st.session_state.get("pending_question"))


def _edit_question(original, key, pending_id=None):
    with st.expander("질문 수정"):
        edited = st.text_area("수정할 질문", value=original, key=f"edit_{key}")
        if st.button("수정한 질문 보내기", key=f"send_edit_{key}", disabled=_busy() or not edited.strip()):
            if pending_id:
                st.session_state.selection = (pending_id, "질문 수정")
            st.session_state.pop("pending_display", None)
            st.session_state.pending_question = edited.strip()
            st.rerun()


def _pending_controls(res):
    for entry in res.get("pending") or []:
        key = entry["id"]
        if key in st.session_state.consumed:
            continue
        if entry["prompt"] not in res["answer"]:
            st.caption(entry["prompt"])
        for i, option in enumerate(entry["options"]):
            if option == "질문 수정" and entry["kind"] != "tool":
                _edit_question(res["question"], key, key)
                continue
            value = option
            if entry["kind"] == "expression":
                left = st.text_input("첫 번째 수", key="left_" + key)
                right = st.text_input("두 번째 수", key="right_" + key)
                value = f"{left.strip()} {entry['operator']} {right.strip()}"
            if st.button(option, key=f"{key}_{i}", disabled=_busy()):
                st.session_state.selection = (key, option)
                st.session_state.pending_question = value
                # 화면에는 버튼 글자(예·아니오) 대신 확인 중인 원래 질문과 선택을 함께 보여 준다.
                label = "입력" if entry["kind"] == "expression" else "선택"
                st.session_state.pending_display = f"{res['question']}  \n↳ {label}: **{value}**"
                st.rerun()


def _load_source(code, page=False):
    url = f"{BACKEND_URL}/evidence/{quote(code, safe='')}" + ("/page" if page else "")
    response = requests.get(url, timeout=15)
    response.raise_for_status()
    return response.content if page else response.json()


def _load_source_page(code, question="", terms=(), highlight=True):
    url = f"{BACKEND_URL}/evidence/{quote(code, safe='')}/page"
    params = {"q": question, "terms": ",".join(terms), "highlight": "true" if highlight else "false"}
    response = requests.get(url, params=params, timeout=15)
    response.raise_for_status()
    return response.content, dict(response.headers)


@st.dialog("인용 근거 확인", width="large")
def _show_source(code, question="", terms=()):
    try:
        item = _load_source(code)
        if item.get("criterion_id"):
            st.markdown(f"**{item['title']}**")
            st.write(item.get("summary") or "등록된 자체 판정 기준입니다.")
            links = list(dict.fromkeys(item.get("linked_evd_codes") or []))
            if not links:
                st.info("이 자체 기준에 연결된 공식 문서가 없습니다.")
                return
            code = st.selectbox("연결된 공식 근거", links, key="source_" + code, filter_mode=None)
            item = _load_source(code)
        if not item.get("page"):
            st.info("이 근거에 연결된 PDF 페이지가 없습니다.")
            return
        if item.get("legal_status") == "reference":
            st.info("참고 자료입니다. 확정 판정 근거로 사용하지 않습니다.")
        page = item["page"]
        label = f"PDF {page}페이지"
        if item.get("printed_page") and item["printed_page"] != page:
            label += f" · 인쇄본 {item['printed_page']}쪽"
        st.write(item.get("source_file") or item.get("title") or code)
        st.caption(f"{label} · {code}")
        show_box = st.toggle("관련 부분 표시", value=True, key=f"hl_{code}")
        image, headers = _load_source_page(code, question=question, terms=terms, highlight=show_box)
        h = {k.lower(): v for k, v in headers.items()}
        if show_box and h.get("x-highlight-mode") == "faq":
            kw_note = " · 🟨 노란 표시: 핵심어" if int(h.get("x-highlight-keywords", "0")) > 0 else ""
            st.caption(f"🟥 빨간 테두리: 인용된 FAQ 문항{kw_note}")
        elif show_box and h.get("x-highlight-mode") == "keyword":
            st.caption("🟥 빨간 테두리: 핵심어가 포함된 줄 · 🟨 노란 표시: 질문 핵심어")
        elif show_box and item.get("doc_type") != "figure":
            st.caption("이 페이지에서 일치하는 글자 위치를 찾지 못해 원본 페이지를 표시합니다.")
        st.image(image, width="stretch")
        st.download_button("페이지 이미지 저장", image, file_name=f"{code}.png", mime="image/png", on_click="ignore")
    except (requests.RequestException, ValueError):
        st.warning("원본 페이지를 열 수 없습니다. 근거 코드와 PDF 등록 상태를 확인해 주세요.")


def _render_answer(res, idx):
    """Turn generated citation rows into controls without altering the stored answer."""
    remaining = set(res.get("evidence_codes") or [])
    remaining.update(res.get("trace", {}).get("reference_codes") or [])
    question = res.get("question") or ""
    terms = []
    for cand in res.get("trace", {}).get("candidates") or []:
        terms.extend(cand.get("terms") or [])
    sem_item = (res.get("trace", {}).get("semantic") or {}).get("item")
    if sem_item:
        terms.append(sem_item)
    terms = list(dict.fromkeys(str(t).strip() for t in terms if str(t).strip()))
    lines = []
    in_sources = False
    index = 0

    def source_button(code, label):
        nonlocal index
        index += 1
        remaining.discard(code)
        if st.button(label, key=f"source_{idx}_{index}", icon=":material/description:", type="tertiary"):
            _show_source(code, question=question, terms=terms)

    for line in res["answer"].splitlines():
        if line.strip() in ("**인용 근거**", "**관련 근거**"):
            in_sources = True
        elif in_sources and line.startswith("- "):
            codes = re.findall(r"\bEVD-[A-Za-z0-9_-]+", line)
            rule = re.match(r"- \[자체 기준\] ([A-Za-z]+-\d+-\d+)", line)
            if codes or rule:
                if lines:
                    st.markdown("\n".join(lines))
                    lines.clear()
                if rule:
                    source_button(rule[1], line[2:])
                else:
                    for code in codes:
                        label = line[2:] if len(codes) == 1 else line[2:].split("]")[0] + "] " + code
                        source_button(code, label)
                continue
        else:
            in_sources = False
        lines.append(line)
    if lines:
        st.markdown("\n".join(lines))
    if remaining:
        st.caption("추가 근거")
        for code in sorted(remaining.copy()):
            source_button(code, code)


def _show_paths(trace, idx, judgment):
    diagrams = trace.get("diagrams") or {}
    views = diagrams.get("views") or []
    if not views and not diagrams.get("execution") and not diagrams.get("judgment"):
        return
    if not st.toggle("판별 과정 그림 보기", key=f"diagram_{idx}"):
        return
    if not views:
        for key in ("execution", "judgment"):
            if diagrams.get(key):
                _render_diagram(diagrams[key], f"처리 과정 · {judgment}")
        return
    labels = {"I": "항목 판별", "S": "제도 안내", "M": "산정", "D": "개념", "V": "자료 검증", "X": "담당자",
              "C": "계산", "L": "장부", "W": "날씨", "F": "환율", "P": "응답 방식", "U": "사용법", "G": "인사", "O": "범위 외"}
    statuses = {"waiting": "선택 대기", "needs_input": "정보 필요", "blocked": "차단", "simulated": "모의 응답",
                "needs_file": "자료 필요", "unavailable": "정보 없음", "unverified": "근거 부족", "done": "처리 완료"}
    n = 0
    if len(views) > 1:
        names = [f"{i+1}. {labels.get(v['intent'], '작업')}" for i, v in enumerate(views)]
        n = st.radio("작업별 경로", range(len(views)), format_func=names.__getitem__, horizontal=True, key=f"flow_{idx}")
    view = views[n]
    status = statuses.get(view["status"], "")
    st.markdown("**전체 실행 경로**" + (f" · {status}" if status else ""))
    st.caption("번호와 청록색 실선을 따라가면 이번 작업의 처리 순서가 보입니다. 회색 점선은 거치지 않은 경로입니다.")
    for key, title in (("execution", "실행 경로"), ("judgment", "판정 과정")):
        svg = view.get(key)
        if not svg:
            continue
        if key == "judgment":
            st.markdown("**판정 과정**")
        st.image(svg, width="stretch")
        st.download_button(f"{title} 그림 저장", svg, file_name=f"{key}-{idx}-{n+1}.svg", mime="image/svg+xml",
                           key=f"diagram_save_{idx}_{n}_{key}", on_click="ignore")
    with st.expander("실행 순서 · 단계별 사용 데이터 보기"):
        st.write(" → ".join(view["steps"]))
        details = view.get("step_details") or trace.get("step_details") or {}
        if details:
            for step_num, (node_id, step_label) in enumerate(zip(view["nodes"], view["steps"]), start=1):
                info = details.get(node_id)
                if not info:
                    continue
                st.markdown(f"**{step_num}. {step_label}** — {info.get('summary', '')}")
                if info.get("candidates"):
                    for c in info["candidates"]:
                        st.markdown(f"- {c}")
                if info.get("docs"):
                    st.dataframe(
                        [
                            {
                                "근거코드": d.get("code", ""),
                                "점수": d.get("score", 0),
                                "채널": ", ".join(d.get("channels") or []),
                                "출처 쿼리": " / ".join(q[:40] for q in (d.get("matched_queries") or [])),
                                "요약": d.get("snippet", ""),
                            }
                            for d in info["docs"]
                        ],
                        hide_index=True,
                        width="stretch",
                    )
                if info.get("selected"):
                    sel = info["selected"]
                    st.caption("선택 · 유지 항목")
                    if isinstance(sel[0], dict):
                        st.dataframe(
                            [
                                {
                                    "근거코드": d.get("code", ""),
                                    "점수": f"{d.get('score', 0)} → {d['rerank_score']}" if d.get("rerank_score") is not None else str(d.get("score", 0)),
                                    "채널": ", ".join(d.get("channels") or []),
                                    "요약": d.get("snippet", ""),
                                }
                                for d in sel
                            ],
                            hide_index=True,
                            width="stretch",
                        )
                    else:
                        for item in sel:
                            st.markdown(f"- {item}")
                if info.get("dropped"):
                    drp = info["dropped"]
                    st.caption("탈락 · 제외 항목")
                    if isinstance(drp[0], dict):
                        st.dataframe(
                            [
                                {
                                    "근거코드": d.get("code", ""),
                                    "점수": d.get("score", 0),
                                    "탈락 사유": d.get("reason", ""),
                                }
                                for d in drp
                            ],
                            hide_index=True,
                            width="stretch",
                        )
                    else:
                        for item in drp:
                            st.markdown(f"- {item}")
                if info.get("excerpt"):
                    st.caption(info["excerpt"])
                if info.get("metrics"):
                    st.caption("단계별 소요 시간: " + " · ".join(f"{k}={v:.3f}s" for k, v in info["metrics"].items()))


def _render_result_card(res: dict[str, Any], idx: int) -> None:
    """모바일 퍼스트 1열 결과 카드 + S-03 추적 expander + S-06 단건 RAGAS."""
    if "answer" not in res:
        st.error("답변을 받지 못했습니다: " + str(res.get("error", "")))
        return

    _render_answer(res, idx)
    if res.get("pending") and st.session_state.routing:
        _pending_controls(res)
        if not res.get("action_results"):
            _show_paths(res.get("trace", {}), idx, None)
            return
    codes = res.get("evidence_codes") or []
    st.caption(
        f"판정 `{res.get('judgment')}` · 신뢰도 `{int(res.get('confidence', 0) * 100)}%` · "
        f"유형 `{res.get('input_type')}` · 전략 `{res.get('strategy')}` · {res.get('seconds', 0)}초"
    )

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

    _show_paths(trace, idx, res.get("judgment"))

    # S-08 인터넷 검색 승인 게이트
    if trace.get("needs_web_search"):
        with st.expander("S-08 외부 검색 승인 게이트 (기업 맥락 제외)", expanded=True):
            draft = st.text_input("공개 검색어 초안", value=trace.get("web_search_draft", ""), key=f"web_{idx}")
            st.caption("검색 결과는 저신뢰 정보로 취급되며 근거 사전 등록·검증 전에는 인용하지 않습니다.")
            if st.button("외부 검색 승인 (브라우저 링크 생성)", key=f"web_btn_{idx}"):
                st.markdown(f"[승인된 공개 검색 열기](https://www.google.com/search?q={draft.replace(' ', '+')})")

    # 모호/보류 되묻기 선택지 버튼
    clarify_opts = trace.get("clarify_options") or []
    alternate = trace.get("alternate_subject")
    if alternate:
        if st.button(f"{alternate['label']} 기준으로 확인", key=f"subject_{idx}", disabled=_busy()):
            st.session_state.pending_question = alternate["question"]
            st.rerun()
    if clarify_opts:
        st.markdown("**확인할 항목을 선택해 주세요.**")
        for opt_i, opt in enumerate(clarify_opts):
            if st.button(opt, key=f"clarify_{idx}_{opt_i}", disabled=_busy(), use_container_width=True):
                st.session_state.pending_question = opt
                st.rerun()

    if alternate or clarify_opts:
        _edit_question(res["question"], f"result_{idx}")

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


def _inject_close_mobile_sidebar(nonce: int) -> None:
    """모바일·좁은 화면에서 대표 질문을 입력창에 넣은 뒤 왼쪽 패널을 닫고 입력창으로 포커스를 옮긴다."""
    st.html(
        f"""
        <script data-advisor-sidebar-close="{nonce}">
        (() => {{
            const closeMobile = () => {{
                if (window.innerWidth <= 992) {{
                    const btn = document.querySelector('[data-testid="stSidebarCollapseButton"] button')
                        || document.querySelector('[data-testid="stSidebarHeader"] button');
                    if (btn) btn.click();
                }}
            }};
            closeMobile();
            setTimeout(() => {{
                const ta = document.querySelector('[data-testid="stChatInputTextArea"]');
                if (ta) {{
                    ta.focus({{ preventScroll: true }});
                    try {{
                        const n = ta.value.length;
                        ta.setSelectionRange(n, n);
                    }} catch (_) {{}}
                }}
            }}, 140);
        }})();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def _inject_auto_scroll(nonce: int, observe: bool = False) -> None:
    """질문 전송·응답 진행 중 메인 스크롤 영역을 하단으로 이동시킨다 (사용자가 위로 올리면 멈춤)."""
    observe_js = "true" if observe else "false"
    st.html(
        f"""
        <script data-advisor-scroll="{nonce}">
        (() => {{
            if (window.__advisorScrollObs) {{
                window.__advisorScrollObs.disconnect();
                window.__advisorScrollObs = null;
            }}
            const getScroller = () =>
                document.querySelector('[data-testid="stMain"]')
                || document.querySelector('[data-testid="stAppViewContainer"]')
                || document.scrollingElement
                || document.documentElement;
            const scrollDown = (behavior = "smooth") => {{
                const el = getScroller();
                if (!el) return;
                el.scrollTo({{ top: el.scrollHeight, behavior }});
            }};
            requestAnimationFrame(() => scrollDown("smooth"));
            setTimeout(() => scrollDown("smooth"), 120);
            if ({observe_js}) {{
                let userScrolledUp = false;
                const onUserScroll = () => {{
                    const el = getScroller();
                    if (!el) return;
                    const gap = el.scrollHeight - el.scrollTop - el.clientHeight;
                    userScrolledUp = gap > 160;
                }};
                const scroller = getScroller();
                if (scroller) {{
                    scroller.addEventListener("wheel", onUserScroll, {{ passive: true }});
                    scroller.addEventListener("touchmove", onUserScroll, {{ passive: true }});
                }}
                const target = document.querySelector('[data-testid="stMainBlockContainer"]') || document.body;
                const obs = new MutationObserver(() => {{
                    if (!userScrolledUp) scrollDown("smooth");
                }});
                obs.observe(target, {{ childList: true, subtree: true, characterData: true }});
                window.__advisorScrollObs = obs;
                setTimeout(() => {{
                    if (window.__advisorScrollObs === obs) {{
                        obs.disconnect();
                        window.__advisorScrollObs = null;
                    }}
                    if (scroller) {{
                        scroller.removeEventListener("wheel", onUserScroll);
                        scroller.removeEventListener("touchmove", onUserScroll);
                    }}
                }}, 25000);
            }}
        }})();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def render_chat_controls() -> None:
    """로그인 후 왼쪽 패널에 표시하는 대표 질문 및 대화 설정."""
    with st.expander("대표 질문 빠르게 넣기", expanded=False):
        if not st.session_state.routing:
            for i, question in enumerate(SAMPLE_QUESTIONS):
                if st.button(question, key=f"sample_{i}", disabled=_busy(), use_container_width=True):
                    st.session_state.question_input = question
                    st.session_state.close_mobile_sidebar = st.session_state.get("close_mobile_sidebar", 0) + 1
                    st.toast("선택한 질문을 입력창에 넣었습니다. 수정 후 전송해 주세요.")
        else:
            catalog = json.loads(Path(__file__).with_name("questions.json").read_text(encoding="utf-8"))
            category = st.selectbox("질문 유형", list(catalog), disabled=_busy(), filter_mode=None)
            questions = catalog[category]
            with st.container(height=310, key="question_list"):
                sample = st.radio(
                    f"구체적인 질문 · {len(questions)}개", questions, index=None,
                    key=f"question_group_{list(catalog).index(category)}", disabled=_busy(),
                )
            if st.button("선택한 질문 입력창에 넣기", disabled=_busy() or sample is None, width="stretch"):
                st.session_state.question_input = sample
                st.session_state.close_mobile_sidebar = st.session_state.get("close_mobile_sidebar", 0) + 1
                st.toast("선택한 질문을 입력창에 넣었습니다. 수정 후 전송해 주세요.")
            st.caption("누르면 왼쪽 패널이 닫히고(모바일) 아래 입력창에 들어갑니다.")

    with st.container(key="advisor_settings_bottom"):
        st.markdown("#### 대화 설정")
        if "routing_start" not in st.session_state and st.session_state.routing:
            st.session_state.filter_preset = "auto"
            st.session_state.routing_start = True
        if not st.session_state.routing and st.session_state.filter_preset == "auto":
            st.session_state.filter_preset = "with_criteria"
        st.selectbox(
            "검색 범위",
            help="자동 선택은 질문 유형에 맞춰 자료를 고릅니다. 직접 지정한 범위는 이후 질문에도 적용됩니다.",
            options=(["auto"] if st.session_state.routing else []) + ["with_criteria", "official_only", "with_reference"],
            format_func=lambda k: {
                "auto": "질문에 맞게 자동 선택",
                "with_criteria": "공식 문서 + 자체 기준",
                "official_only": "공식 문서만",
                "with_reference": "교육자료까지 포함",
            }[k],
            key="filter_preset", disabled=_busy(), filter_mode=None,
        )

        if st.session_state.routing:
            if "sync_mode" in st.session_state:
                st.session_state.mode_picker = st.session_state.pop("sync_mode")
            st.selectbox("응답 방식", list(RESPONSE_MODES), key="mode_picker", disabled=_busy(), filter_mode=None,
                         help="다음 질문부터 적용됩니다. 자동으로 돌아가면 이전 선호와 반복 횟수를 유지합니다.")


def _turn(number):
    shade = "white" if number % 2 == 0 else "gray"
    return st.container(key=f"chat_turn_{shade}_{number}", gap=None)


def _format_elapsed(seconds: Any) -> str:
    if seconds is None:
        return ""
    try:
        sec = max(0.0, float(seconds))
    except (TypeError, ValueError):
        return ""
    if sec >= 60:
        mins = int(sec // 60)
        rem = sec - mins * 60
        return f"{mins}분 {rem:.1f}초"
    if sec >= 10:
        return f"{sec:.1f}초"
    return f"{sec:.2f}초"


def _render_turn_header(number: int, assistant_data: dict[str, Any] | None = None) -> None:
    """각 문의·답변 세트의 상단에 세트 번호와 응답 소요시간을 표시한다."""
    if assistant_data is None:
        timing = "⏱ 응답 중…"
    else:
        elapsed = _format_elapsed(assistant_data.get("seconds"))
        if "answer" not in assistant_data:
            timing = f"⏱ 오류 · {elapsed}" if elapsed else "⏱ 오류"
        elif assistant_data.get("pending"):
            timing = f"⏱ 확인 대기 · {elapsed}" if elapsed else "⏱ 확인 대기"
        else:
            timing = f"⏱ 응답 {elapsed}" if elapsed else "⏱ 완료"
    st.html(
        f'<div class="advisor-turn-header">'
        f'<span class="advisor-turn-badge">문의 #{number + 1}</span>'
        f'<span class="advisor-turn-time">{timing}</span>'
        f'</div>'
    )


def render_chat_page() -> None:
    """S-02 대화와 S-06 단건 평가."""
    st.subheader("정보보호 공시 상담")
    st.html("""
        <style>
        [class*="st-key-chat_turn_"] {
            border-radius: 14px;
            padding: .5rem clamp(.55rem, 1.5vw, 1.25rem) .65rem;
            background-color: transparent;
            border: 1px solid rgba(100, 116, 139, .30);
            border-left: 4px solid #15968c;
            margin-bottom: .75rem;
        }
        [class*="st-key-chat_turn_gray_"] {
            background-color: rgba(100, 116, 139, .14);
            background-color: color-mix(in srgb, currentColor 9%, transparent);
            border-color: rgba(100, 116, 139, .40);
            border-left: 4px solid #64748b;
        }
        .advisor-turn-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: .5rem;
            flex-wrap: wrap;
            padding-bottom: .35rem;
            margin-bottom: .25rem;
            border-bottom: 1px dashed rgba(128, 140, 155, .32);
            font-size: .82rem;
            line-height: 1.3;
        }
        .advisor-turn-badge {
            display: inline-flex;
            align-items: center;
            font-weight: 700;
            padding: .12rem .55rem;
            border-radius: 999px;
            background: rgba(21, 150, 140, .14);
            color: inherit;
            border: 1px solid rgba(21, 150, 140, .35);
        }
        [class*="st-key-chat_turn_gray_"] .advisor-turn-badge {
            background: rgba(100, 116, 139, .18);
            border-color: rgba(100, 116, 139, .42);
        }
        .advisor-turn-time {
            font-size: .8rem;
            font-variant-numeric: tabular-nums;
            opacity: .88;
            white-space: nowrap;
        }
        [class*="st-key-chat_turn_"] [data-testid="stChatMessage"] {
            background: transparent;
        }
        [class*="st-key-chat_turn_"] [data-testid="stMarkdownContainer"],
        [class*="st-key-chat_turn_"] [data-testid="stMarkdownContainer"] p,
        [class*="st-key-chat_turn_"] [data-testid="stMarkdownContainer"] li,
        [class*="st-key-chat_turn_"] blockquote {
            color: inherit;
        }
        [class*="st-key-chat_turn_"] blockquote {
            opacity: 1;
            border-left: 3px solid #15968c;
            padding-left: .75rem;
        }
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p {
            color: inherit;
            opacity: .85;
        }
        </style>
    """)
    history = st.session_state.history
    for start in range(0, len(history), 2):
        turn_msgs = history[start:start + 2]
        assistant_data = next((m.get("data") for m in turn_msgs if m.get("role") == "assistant"), None)
        with _turn(start // 2):
            _render_turn_header(start // 2, assistant_data)
            for idx, msg in enumerate(turn_msgs, start):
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
                    key=f"ragas_sug_{s_i}", disabled=_busy(),
                    use_container_width=True,
                ):
                    st.session_state.suggested = True
                    st.session_state.pending_question = sug["improved_question"]
                    st.rerun()

    if _busy():
        st.chat_input("답변 작성 중…", key="waiting_input", disabled=True)
    else:
        typed = st.chat_input("여기에 품목명이나 공시 관련 질문을 입력하세요", key="question_input")
        if typed and typed.strip():
            st.session_state.pending_question = typed.strip()
            st.rerun()
    close_nonce = st.session_state.pop("close_mobile_sidebar", 0)
    if close_nonce:
        _inject_close_mobile_sidebar(close_nonce)
    scroll_nonce = st.session_state.pop("scroll_to_bottom", 0)
    if scroll_nonce:
        _inject_auto_scroll(scroll_nonce, observe=False)


def _process_pending_question():
    session = st.session_state
    question = session.pending_question
    display = session.pop("pending_display", None) or question  # 확인 응답이면 원래 질문 + 선택
    used_sug = session.pop("suggested", False)
    try:
        turn_no = len(session.history) // 2
        with _turn(turn_no):
            _render_turn_header(turn_no, None)
            with st.chat_message("user"):
                st.markdown(display)
            scroll_nonce = session.get("scroll_seq", 0) + 1
            session.scroll_seq = scroll_nonce
            _inject_auto_scroll(scroll_nonce, observe=True)
            with st.chat_message("assistant"):
                result = _run_question(question, is_retry=used_sug, used_suggestion=used_sug)
        session.history.extend([{"role": "user", "text": display}, {"role": "assistant", "data": result}])
        final_nonce = session.get("scroll_seq", 0) + 1
        session.scroll_seq = final_nonce
        session.scroll_to_bottom = final_nonce
        preference = result.get("trace", {}).get("routing", {}).get("preference")
        for label, mode in RESPONSE_MODES.items():
            if mode == preference and label != session.get("mode_picker"):
                session.sync_mode = label
    finally:
        session.pending_question = ""
    st.rerun()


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


@st.cache_data(show_spinner=False, max_entries=128)
def _render_svg_to_png(svg: str) -> bytes | None:
    """백엔드 PyMuPDF로 판별 과정 SVG 그림을 Word 삽입용 PNG로 변환한다."""
    if not svg or not svg.strip().startswith("<svg"):
        return None
    try:
        resp = requests.post(
            f"{BACKEND_URL}/render/svg-png",
            json={"svg": svg, "scale": 1.5},
            timeout=5,
        )
        if resp.status_code == 200 and resp.content.startswith(b"\x89PNG"):
            return resp.content
    except requests.RequestException:
        return None
    return None


@st.dialog("대화 메일 보내기", width="large")
def _show_mail_dialog(health: dict[str, Any] | None) -> None:
    history = st.session_state.get("history") or []
    user = st.session_state.auth or {}
    if not history:
        st.info("보낼 대화 내용이 없습니다.")
        return

    turn_count = (len(history) + 1) // 2
    filename = make_export_filename()
    st.caption(f"현재 대화 {turn_count}건(판별 과정 그림·실행 순서 상세 포함)을 메일로 보냅니다.")

    to_email = st.text_input(
        "받는 사람 이메일",
        key="mail_to_input",
        placeholder="name@company.com (여러 명은 쉼표로 구분)",
    )
    subject = st.text_input("메일 제목", value=make_mail_subject(), key="mail_subject_input")
    note = st.text_area(
        "추가 메모 (선택)",
        height=80,
        placeholder="예: IT·IS 투자 판별 상담 결과 공유드립니다.",
        key="mail_note_input",
    )
    attach_docx = st.checkbox(f"Word 문서 자동 첨부 ({filename})", value=True, key="mail_attach_docx")

    plain_body = build_chat_plain_text(
        history,
        username=user.get("username", ""),
        role=user.get("role", ""),
    )
    if note.strip():
        plain_body = note.strip() + "\n\n" + plain_body

    smtp_ok = bool((health or {}).get("smtp_configured"))
    if not smtp_ok:
        st.info(
            "서버 SMTP가 아직 설정되지 않아 바로 보내기는 비활성화되어 있습니다. "
            "`.env`에 `SMTP_HOST`, `SMTP_USER`, `SMTP_PASSWORD`를 등록하면 "
            "클릭 한 번으로 Word(`.docx`) 파일이 자동 첨부되어 발송됩니다."
        )
    if st.button(
        "서버로 바로 보내기 (Word 자동 첨부)",
        type="primary",
        use_container_width=True,
        icon=":material/send:",
        disabled=not smtp_ok or not to_email.strip() or not subject.strip(),
        key="mail_send_smtp_btn",
    ):
        docx_bytes = (
            build_chat_docx(
                history,
                username=user.get("username", ""),
                role=user.get("role", ""),
                filter_preset=st.session_state.get("filter_preset", ""),
                response_mode=st.session_state.get("mode_picker", ""),
                health=health,
                svg_to_png=_render_svg_to_png,
            )
            if attach_docx
            else b""
        )
        payload = {
            "to_email": to_email.strip(),
            "subject": subject.strip(),
            "body": plain_body,
            "attachment_name": filename if attach_docx else "",
            "attachment_b64": base64.b64encode(docx_bytes).decode("ascii") if docx_bytes else "",
        }
        try:
            resp = requests.post(
                f"{BACKEND_URL}/mail/send",
                headers=_headers(),
                json=payload,
                timeout=30,
            )
            if resp.status_code == 200:
                sent_info = resp.json()
                targets = ", ".join(sent_info.get("recipients") or [to_email.strip()])
                st.success(f"메일을 보냈습니다 → {targets}")
            else:
                try:
                    detail = resp.json().get("detail", resp.text)
                except ValueError:
                    detail = resp.text
                st.error(f"메일 발송 실패 ({resp.status_code}): {detail}")
        except requests.RequestException as exc:
            st.error(f"서버 연결 오류로 메일을 보내지 못했습니다: {exc}")

    st.divider()
    mailto_url = build_mailto_url(to_email, subject, plain_body)
    st.link_button(
        "내 메일 앱으로 열기 (본문 자동 입력)",
        mailto_url,
        use_container_width=True,
        icon=":material/mail:",
    )
    st.caption(
        "브라우저 보안 정책상 로컬 메일 앱에는 파일이 자동 첨부되지 않고 본문 텍스트만 채워집니다. "
        "그림·표가 포함된 Word 파일이 필요하면 아래 버튼으로 함께 내려받아 첨부해 주세요."
    )
    docx_preview_bytes = build_chat_docx(
        history,
        username=user.get("username", ""),
        role=user.get("role", ""),
        filter_preset=st.session_state.get("filter_preset", ""),
        response_mode=st.session_state.get("mode_picker", ""),
        health=health,
        svg_to_png=_render_svg_to_png,
    )
    st.download_button(
        "Word(.docx) 파일 같이 받기",
        data=docx_preview_bytes,
        file_name=filename,
        mime=DOCX_MIME,
        key="mail_dialog_docx_dl",
        use_container_width=True,
        icon=":material/download:",
        on_click="ignore",
    )


def render_bottom_bar(health) -> None:
    user = st.session_state.auth
    menus = ["S-02 메인 채팅", "S-04 근거 사전"]
    if user["role"] == "admin":
        menus += ["S-05 그림 HITL", "S-07/S-09 통계·관리"]

    st.html("""
        <style>
        [data-testid="stMainBlockContainer"] {
            max-width: 100%;
            padding: 3.75rem clamp(1rem, 3vw, 3rem) 2rem;
        }
        [data-testid="stBottomBlockContainer"] {
            max-width: 100%;
            padding-inline: clamp(1rem, 3vw, 3rem);
        }
        [data-testid="stBottomBlockContainer"] [data-testid="stChatInput"] {
            border-radius: 1.25rem;
            outline: 2px solid #15968c;
            outline-offset: 1px;
            box-shadow: 0 3px 12px rgb(13 148 136 / 12%);
        }
        [data-testid="stBottomBlockContainer"] [data-testid="stChatInputTextArea"] {
            max-height: min(40vh, 15rem) !important;
            line-height: 1.5;
            resize: vertical;
        }
        @supports (field-sizing: content) {
            [data-testid="stBottomBlockContainer"] [data-testid="stChatInputTextArea"] {
                field-sizing: content;
                height: auto !important;
                min-height: 2.5rem;
                overflow-y: auto !important;
            }
        }
        [data-testid="stBottomBlockContainer"] [data-testid="stChatInput"]:focus-within {
            outline: 3px solid #0d9488;
            box-shadow: 0 0 0 7px rgb(20 184 166 / 17%);
        }
        [data-testid="stBottomBlockContainer"] [data-testid="stChatInput"]:has(textarea:disabled) {
            outline: 1px solid rgb(128 140 155 / 55%);
            box-shadow: none;
        }
        [data-testid="stBottomBlockContainer"] [data-testid="stChatInput"]:has(textarea:disabled)
        [data-testid="stChatInputSubmitButton"] {
            width: auto;
            min-width: 5rem;
            opacity: 1;
            cursor: progress;
        }
        [data-testid="stBottomBlockContainer"] [data-testid="stChatInput"]:has(textarea:disabled)
        [data-testid="stChatInputSubmitButton"] > * { display: none; }
        [data-testid="stBottomBlockContainer"] [data-testid="stChatInput"]:has(textarea:disabled)
        [data-testid="stChatInputSubmitButton"]::after {
            content: "진행 중";
            font-size: .85rem;
            white-space: nowrap;
        }
        .st-key-question_list [data-testid="stRadio"] label {
            align-items: flex-start;
            padding-block: .3rem;
        }
        .st-key-question_list [data-testid="stRadio"] label p {
            white-space: normal;
            overflow-wrap: anywhere;
            word-break: keep-all;
            line-height: 1.55;
        }
        .st-key-advisor_navigation {
            border-top: 1px solid rgba(128, 140, 155, .3);
            padding-top: .4rem;
            overflow-x: auto;
        }
        .st-key-advisor_navigation [data-testid="stHorizontalBlock"] {
            flex-wrap: nowrap;
            min-width: 56rem;
        }
        .st-key-advisor_navigation [data-testid="stColumn"] {
            min-width: 0;
            white-space: nowrap;
        }
        .st-key-advisor_navigation [data-testid="stCaptionContainer"] p {
            overflow: hidden;
            text-overflow: ellipsis;
        }
        @media (max-width: 768px) {
            [data-testid="stBottomBlockContainer"] {
                padding-top: .35rem;
                padding-bottom: .5rem;
            }
            .st-key-advisor_navigation {
                overflow: visible;
                padding-top: .35rem;
            }
            .st-key-advisor_navigation [data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
                min-width: 0 !important;
                width: 100% !important;
                gap: .35rem .4rem !important;
                align-items: center !important;
            }
            .st-key-advisor_navigation [data-testid="stColumn"]:has([data-testid="stSelectbox"]) {
                order: 1;
                flex: 1 1 45% !important;
                width: auto !important;
                min-width: 9.5rem !important;
            }
            .st-key-advisor_navigation:has([data-testid="stDownloadButton"])
            [data-testid="stColumn"]:has([data-testid="stSelectbox"]) {
                flex: 1 1 100% !important;
                min-width: 100% !important;
            }
            .st-key-advisor_navigation [data-testid="stColumn"]:has([data-testid="stButton"], [data-testid="stDownloadButton"]) {
                order: 2;
                flex: 0 0 auto !important;
                width: auto !important;
                min-width: max-content !important;
            }
            .st-key-advisor_navigation:has([data-testid="stDownloadButton"])
            [data-testid="stColumn"]:has([data-testid="stButton"], [data-testid="stDownloadButton"]) {
                flex: 1 1 auto !important;
            }
            .st-key-advisor_navigation [data-testid="stColumn"]:has([data-testid="stButton"], [data-testid="stDownloadButton"]) button {
                padding-inline: .5rem !important;
                font-size: .82rem !important;
            }
            .st-key-advisor_navigation [data-testid="stColumn"]:has([data-testid="stCaptionContainer"]) {
                order: 3;
                flex: 1 1 calc(50% - .3rem) !important;
                width: auto !important;
                min-width: 0 !important;
            }
            .st-key-advisor_navigation [data-testid="stCaptionContainer"] p {
                font-size: .75rem;
                margin-bottom: 0;
            }
        }
        @media (max-width: 520px) {
            .st-key-advisor_navigation:has([data-testid="stDownloadButton"])
            [data-testid="stColumn"]:has([data-testid="stButton"], [data-testid="stDownloadButton"]) {
                flex: 1 1 calc(50% - .3rem) !important;
                min-width: 0 !important;
            }
        }
        [data-testid="stSidebarContent"]:has(.st-key-advisor_chat_settings) {
            display: flex;
            flex-direction: column;
        }
        [data-testid="stSidebarUserContent"]:has(.st-key-advisor_chat_settings) {
            padding-top: .5rem;
            padding-bottom: 1.25rem;
            flex: 1 1 auto;
            display: flex;
            flex-direction: column;
        }
        [data-testid="stSidebarUserContent"]:has(.st-key-advisor_chat_settings) > *,
        [data-testid="stSidebarUserContent"]:has(.st-key-advisor_chat_settings) > * > [data-testid="stVerticalBlock"],
        [data-testid="stSidebarUserContent"] :has(> .st-key-advisor_chat_settings),
        .st-key-advisor_chat_settings {
            flex: 1 1 auto;
            display: flex;
            flex-direction: column;
        }
        .st-key-advisor_chat_settings > :has(.st-key-advisor_settings_bottom) {
            margin-top: auto !important;
            flex: 0 0 auto !important;
        }
        .st-key-advisor_settings_bottom {
            margin-top: auto;
            padding-top: .75rem;
            border-top: 1px solid rgba(128, 140, 155, .28);
        }
        </style>
    """)
    with st.bottom, st.container(key="advisor_navigation"):
        if st.session_state.get("advisor_page", menus[0]) == menus[0]:
            server, account, new_chat, save_chat, send_mail, menu, logout = st.columns(
                [1.2, 1.3, 1.15, 1.25, 1.3, 2.2, 1.05], vertical_alignment="center"
            )
            if new_chat.button("새 대화", disabled=_busy(), use_container_width=True, icon=":material/add:"):
                _reset_chat()
                st.rerun()
            history = st.session_state.get("history") or []
            docx_data = (
                build_chat_docx(
                    history,
                    username=user.get("username", ""),
                    role=user.get("role", ""),
                    filter_preset=st.session_state.get("filter_preset", ""),
                    response_mode=st.session_state.get("mode_picker", ""),
                    health=health,
                    svg_to_png=_render_svg_to_png,
                )
                if history
                else b""
            )
            save_chat.download_button(
                "대화 저장",
                data=docx_data,
                file_name=make_export_filename(),
                mime=DOCX_MIME,
                key="save_chat_docx",
                disabled=_busy() or not history,
                use_container_width=True,
                icon=":material/download:",
                on_click="ignore",
                help="현재 대화(판별과정 그림·실행 데이터 포함)를 Word(.docx) 문서로 내 기기에 저장합니다." if history else "저장할 대화가 없습니다.",
            )
            if send_mail.button(
                "메일 보내기",
                disabled=_busy() or not history,
                use_container_width=True,
                icon=":material/mail:",
                help="현재 대화를 메일로 보냅니다." if history else "보낼 대화가 없습니다.",
            ):
                _show_mail_dialog(health)
        else:
            server, account, menu, logout = st.columns([1.45, 1.6, 2.6, 1.15], vertical_alignment="center")
        server.caption("🟢 서버 연결됨" if health else "🔴 서버 미연결", help=(health or {}).get("bundle_version"))
        account.caption(f"로그인 ID · {user['username']}", help=user["role"])
        menu.selectbox("메뉴", menus, key="advisor_page", disabled=_busy(), label_visibility="collapsed", filter_mode=None)
        if logout.button("로그아웃", disabled=_busy(), use_container_width=True):
            _reset_chat()
            st.session_state.clear()
            st.rerun()


def main() -> None:
    _init_session()
    health = check_server(BACKEND_URL)
    if not st.session_state.auth:
        if not health:
            st.error("서버에 연결할 수 없습니다.")
        render_login()
        return

    st.sidebar.subheader("🛡️ This ISIT Advisor")
    page = st.session_state.get("advisor_page", "S-02 메인 채팅")
    if not health and st.session_state.conversation:
        st.error("서버에 연결할 수 없습니다. 대화는 유지됩니다.")
        st.button("다시 연결")
        render_bottom_bar(health)
        return
    st.session_state.routing = bool(health and health.get("intent_router"))
    if not st.session_state.routing and st.session_state.conversation:
        _reset_chat()
        st.rerun()

    # Keep the current choices when the settings widgets are hidden on another page.
    for key in ("filter_preset", "mode_picker"):
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]
    if page == "S-02 메인 채팅":
        with st.sidebar, st.container(key="advisor_chat_settings"):
            render_chat_controls()
        render_chat_page()
    elif page == "S-04 근거 사전":
        render_evidence_page()
    elif page == "S-05 그림 HITL":
        render_figure_hitl_page()
    elif page == "S-07/S-09 통계·관리":
        render_stats_and_admin_page()

    render_bottom_bar(health)
    if page == "S-02 메인 채팅" and _busy():
        _process_pending_question()


if __name__ == "__main__":
    main()
