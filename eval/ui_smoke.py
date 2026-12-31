"""Isolated Streamlit + local API smoke test on a random loopback port."""
import os
import socket
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

import streamlit as st

import uvicorn
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "frontend")]
os.environ["INTENT_ROUTER_ENABLED"] = "true"
import advisor_test_env  # noqa: E402,F401
from main import api  # noqa: E402


def check(app):
    assert not app.exception and not app.error, (list(app.exception), list(app.error))


def click(app, text):
    next(b for b in app.button if b.label == text).click().run()
    check(app)


def smoke():
    app = AppTest.from_file(str(ROOT / "frontend/app.py"), default_timeout=30).run()
    assert not app.sidebar.selectbox and not app.chat_input
    click(app, "로컬 로그인")
    assert [w.label for w in app.sidebar.selectbox] == ["질문 유형", "검색 범위", "응답 방식"]
    assert all(
        w.proto.filter_mode
        == w.proto.DESCRIPTOR.fields_by_name["filter_mode"].enum_type.values_by_name["FILTER_MODE_NONE"].number
        for w in app.sidebar.selectbox
    )
    assert [w.label for w in app.bottom.selectbox] == ["메뉴"] and len(app.chat_input) == 1
    assert "This ISIT Advisor" in app.sidebar.subheader[0].value
    assert not app.main.selectbox and not app.main.radio
    assert len(app.sidebar.radio) == 1 and app.sidebar.radio[0].value is None
    assert next(b for b in app.sidebar.button if b.label == "선택한 질문 입력창에 넣기").disabled
    assert "로그아웃" in [w.label for w in app.bottom.button]
    assert "서버 연결됨" in app.bottom.caption[0].value and "로그인 ID" in app.bottom.caption[1].value
    assert "새 대화" not in [w.label for w in app.sidebar.button]
    assert [w.label for w in app.bottom.button] == ["새 대화", "메일 보내기", "로그아웃"]
    save_btn = next(b for b in app.bottom.get("download_button") if b.label == "대화 저장")
    assert save_btn.disabled is True
    mail_btn = next(b for b in app.bottom.button if b.label == "메일 보내기")
    assert mail_btn.disabled is True
    assert "응답 방식 적용" not in [w.label for w in app.button]
    app.sidebar.selectbox[2].select("판별만").run()
    check(app)
    assert not app.session_state["conversation"] and not app.session_state["history"]
    app.sidebar.selectbox[1].select("with_criteria").run()
    check(app)
    app.bottom.selectbox[0].select("S-04 근거 사전").run()
    check(app)
    assert not app.sidebar.selectbox and not app.chat_input
    assert "새 대화" not in [w.label for w in app.bottom.button]
    assert "메일 보내기" not in [w.label for w in app.bottom.button]
    assert "대화 저장" not in [b.label for b in app.bottom.get("download_button")]
    app.bottom.selectbox[0].select("S-02 메인 채팅").run()
    check(app)
    assert app.sidebar.selectbox[1].value == "with_criteria"
    for text in ("CCTV", "임차료도요?"):
        app.chat_input[0].set_value(text).run()
        check(app)
    assert len(app.session_state["history"]) == 4 and not app.chat_input[0].disabled
    save_btn = next(b for b in app.bottom.get("download_button") if b.label == "대화 저장")
    assert save_btn.disabled is False
    mail_btn = next(b for b in app.bottom.button if b.label == "메일 보내기")
    assert mail_btn.disabled is False
    mail_btn.click().run()
    check(app)
    assert any(b.label == "서버로 바로 보내기 (Word 자동 첨부)" for b in app.button)
    assert any(b.label == "Word(.docx) 파일 같이 받기" for b in app.get("download_button"))
    app.run()
    check(app)
    for i, key in enumerate(("chat_turn_white_0", "chat_turn_gray_1"), start=1):
        pair = app.main.get_by_key(key)
        assert [msg.name for msg in pair.chat_message] == ["user", "assistant"]
        hdr = "".join(h.value for h in pair.get("html"))
        assert f"문의 #{i}" in hdr and "초" in hdr, hdr
    assert app.session_state["history"][1]["data"]["trace"]["routing"]["mode"] == "brief"
    app.sidebar.selectbox[2].select("자동").run()
    check(app)
    assert len(app.session_state["history"]) == 4
    assert app.session_state["history"][1]["data"]["filter_preset"] == "with_criteria"
    click(app, "예")
    pair3 = app.main.get_by_key("chat_turn_white_2")
    assert len(pair3.chat_message) == 2
    hdr3 = "".join(h.value for h in pair3.get("html"))
    assert "문의 #3" in hdr3 and "초" in hdr3, hdr3
    assert "CCTV" in app.session_state["history"][-1]["data"]["question"]
    shown = app.session_state["history"][-2]["text"]  # 버튼 글자가 아니라 원래 질문을 표시
    assert shown != "예" and "임차료도요?" in shown and "선택: **예**" in shown
    app.chat_input[0].set_value("가상 장부 서버 합계").run()
    click(app, "시연용 가상 전표")
    assert "매칭 건수" in app.session_state["history"][-1]["data"]["answer"]
    click(app, "새 대화")
    assert not app.session_state["history"]
    app.chat_input[0].set_value("PC").run()
    check(app)
    assert len(app.main.get_by_key("chat_turn_white_0").chat_message) == 2
    app.toggle[-1].set_value(True).run()
    check(app)
    assert {"실행 경로 그림 저장", "판정 과정 그림 저장"} <= {b.label for b in app.get("download_button")}
    pc_details = app.session_state["history"][-1]["data"]["trace"]["diagrams"]["views"][0]["step_details"]
    assert "intent_router" in pc_details and "term_lookup" in pc_details
    app.toggle[-1].set_value(False).run()
    for prefix in ["EVD-GDL-", "EVD-FAQ-", "IT-02-002"]:
        source = next(b for b in app.button if prefix in b.label)
        click(app, source.label)
        assert any("PDF " in c.value for c in app.caption)
        assert app.get("download_button")
        app.run()

    click(app, "새 대화")
    app.sidebar.selectbox[0].select("통신·네트워크와 인프라").run()
    longest = max(app.sidebar.radio[0].options, key=len)
    assert len(longest) == 113 and longest.endswith("산정할 수 있나요?")
    app.sidebar.radio[0].set_value(longest).run()
    check(app)
    assert app.sidebar.radio[0].value == longest and not app.session_state["history"]
    question = next(x for x in app.sidebar.radio[0].options if "전용회선 구축 관련" in x)
    app.sidebar.radio[0].set_value(question).run()
    click(app, "선택한 질문 입력창에 넣기")
    assert not app.session_state["history"]
    assert app.chat_input[0].proto.value == question and app.chat_input[0].proto.set_value is True
    app.chat_input[0].set_value(question).run()
    check(app)
    data = app.session_state["history"][-1]["data"]
    assert data["evidence_codes"] == ["EVD-FAQ-2025-Q005"] and not data["pending"]
    assert "일반 기업 기준으로 확인" in [w.label for w in app.button]
    assert app.text_area[-1].value == question
    app.text_area[-1].set_value(question.split(", ", 1)[1]).run()
    click(app, "수정한 질문 보내기")
    assert app.session_state["history"][-1]["data"]["pending"][0]["options"] == ["기간통신사업자", "일반 기업", "질문 수정"]
    click(app, "기간통신사업자")
    assert "FAQ 원문" in app.session_state["history"][-1]["data"]["answer"]

    app.sidebar.selectbox[0].select("장비·설비와 IT 자산").run()
    radio_q = "휴대용 무전기를 정보기술 자산으로 볼 수 있나요?"
    app.sidebar.radio[0].set_value(radio_q).run()
    prev_len = len(app.session_state["history"])
    click(app, "선택한 질문 입력창에 넣기")
    assert len(app.session_state["history"]) == prev_len
    assert app.chat_input[0].proto.value == radio_q and app.chat_input[0].proto.set_value is True
    edited_q = radio_q + " "
    app.chat_input[0].set_value(edited_q).run()
    check(app)
    assert app.session_state["history"][-2]["text"] == edited_q.strip()
    data = app.session_state["history"][-1]["data"]
    assert data["judgment"] == "NOT" and data["evidence_codes"] == ["EVD-FAQ-2025-Q028"]
    assert "**결론: 아니오 (No)**" in data["answer"] and "FAQ 원문" in data["answer"]

    click(app, "새 대화")
    app.chat_input[0].set_value("임차료도요?").run()
    check(app)
    choices = app.session_state["history"][-1]["data"]["pending"][0]["options"]
    assert choices[-1] == "질문 수정" and app.text_area[-1].value == "임차료도요?"
    click(app, "보안 장비 관련 비용")
    resolved = app.session_state["history"][-1]["data"]
    assert "보안 장비" in resolved["question"] and not resolved["pending"]
    assert app.session_state["history"][-2]["text"].startswith("임차료도요?")

    async def failed_stream(url, payload, callback, token=""):
        callback("error", {"message": "시험용 연결 오류"})

    with patch("sse_client.stream_chat", failed_stream), patch("streamlit.chat_input", wraps=st.chat_input) as field:
        app.chat_input[0].set_value("연결 오류 테스트").run()
        assert any(call.kwargs.get("disabled") and "답변 작성 중" in call.args[0] for call in field.call_args_list)
        assert app.error and not app.chat_input[0].disabled
    err_idx = len(app.session_state["history"]) // 2 - 1
    err_key = f"chat_turn_{'white' if err_idx % 2 == 0 else 'gray'}_{err_idx}"
    err_hdr = "".join(h.value for h in app.main.get_by_key(err_key).get("html"))
    assert f"문의 #{err_idx + 1}" in err_hdr and "오류" in err_hdr and "초" in err_hdr, err_hdr
    click(app, "새 대화")
    click(app, "로그아웃")
    assert not app.session_state["auth"] and not app.sidebar.selectbox and not app.bottom.selectbox
    print("UI PASS")


if __name__ == "__main__":
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        os.environ["BACKEND_URL"] = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(api, log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                time.sleep(0.05)
            assert server.started
            smoke()
        finally:
            server.should_exit = True
            thread.join(5)
