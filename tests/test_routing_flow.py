"""Synthetic dialogue and real ASGI endpoints. No Ollama or external data."""
import json
from uuid import uuid4

import advisor_test_env  # noqa: F401
import pytest
from fastapi.testclient import TestClient

import main
import dialogue_manager as sessions
from auth_stats_db import create_access_token
from routing_graph import build_router


def auth(name):
    return {"Authorization": "Bearer " + create_access_token(name, "user")}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "ROUTING", True)
    monkeypatch.setattr(main, "router_graph", build_router(main.rag_graph))
    with TestClient(main.api, headers=auth("pilot")) as c:
        c.sid = c.post("/conversation").json()["conversation_id"]
        yield c
        c.delete("/conversation/" + c.sid)


def body(c, q, **extra):
    return {"question": q, "request_id": uuid4().hex, "conversation_id": c.sid, **extra}


def ask(c, q, path="/chat", **extra):
    response = c.post(path, json=body(c, q, **extra))
    assert response.status_code == 200, response.text
    return response.json()


def reply(c, p, option, q=None):
    return ask(c, q or option, pending_id=p["id"], choice=option)


@pytest.mark.parametrize("fallback", [False, True])
def test_context(client, monkeypatch, fallback):
    monkeypatch.setattr(main, "router_graph", build_router(main.rag_graph, fallback))
    first = ask(client, "CCTV", filter_preset="with_criteria")
    assert first["evidence_codes"]
    p = ask(client, "유지보수비도요?")["pending"][0]
    assert p["kind"] == "context"
    assert ask(client, "12 * 3", "/chat_async")["answer"].endswith("36")
    assert "CCTV" in reply(client, p, "예")["question"]
    assert client.post("/chat", json=body(client, "예", pending_id=p["id"], choice="예")).status_code == 409


def test_reject_edit_and_isolation(client):
    ask(client, "PMS")
    p = ask(client, "임차료도요?")["pending"][0]
    assert client.post("/chat", headers=auth("other"), json=body(client, "예", pending_id=p["id"], choice="예")).status_code == 404
    edit = reply(client, p, "아니오")["pending"][0]
    result = reply(client, edit, "질문 수정", "4 + 7")
    assert result["answer"].endswith("11") and "PMS" not in result["question"]


def test_topic_choice(client):
    ask(client, "PMS")
    ask(client, "CCTV")
    p = ask(client, "임차료도요?")["pending"][0]
    assert p["kind"] == "topic"
    assert reply(client, p, "PMS")["pending"][0]["kind"] == "context"


def test_modes(client):
    for q in ["PC", "PMS"]:
        assert ask(client, q)["trace"]["routing"]["mode"] == "full"
    for q in ["CCTV", "PC"]:
        p = ask(client, q)["pending"][0]
        assert p["kind"] == "mode"
        reply(client, p, "판별만")
    ask(client, "종합 안내")
    ask(client, "자동")
    assert ask(client, "PMS")["trace"]["routing"]["mode"] == "brief"
    d = sessions.lookup(client.sid, "pilot").dialogue
    assert (d.count, d.brief_votes) == (5, 2)


def test_tools(client):
    assert "0으로" in ask(client, "9/0")["answer"]
    assert ask(client, "실험 장부 서버 합계")["action_results"][0]["status"] == "blocked"
    p = ask(client, "가상 장부 서버 합계")["pending"][0]
    assert "매칭 건수" in reply(client, p, "시연용 가상 전표")["answer"]
    assert ask(client, "날씨")["action_results"][0]["status"] == "needs_input"
    p = ask(client, "부산시 날씨")["pending"][0]
    assert "취소" in reply(client, p, "취소")["answer"]
    p = ask(client, "USD 환율")["pending"][0]
    assert "모의 응답" in reply(client, p, "모의 조회 허용")["answer"]


def test_multi_and_scope(client):
    r = ask(client, "제출 의무를 알려주고 파일 누락 열도 확인해 줘", filter_preset="with_criteria")
    assert r["filter_preset"] == "with_criteria" and r["status"] == "partial"
    assert [a["intent"] for a in r["action_results"]] == ["S", "V"]
    assert r["action_results"][1]["status"] == "needs_file"
    if r["action_results"][0]["status"] == "unverified":
        assert not r["evidence_codes"] and "근거" in r["answer"]
    r = ask(client, "담당자를 알려주고 정정 신청 절차를 설명해 줘")
    assert [a["intent"] for a in r["action_results"]] == ["S", "X"]
    assert "사내" in r["answer"] and r["filter_preset"] == "official_only"


@pytest.mark.parametrize("path", ["/chat_stream", "/chat/stream"])
def test_stream_and_replay(client, path):
    req = body(client, "12 + 30")
    r = client.post(path, json=req)
    assert "event: node" in r.text and "event: done" in r.text
    result = json.loads(r.text.split("event: done\ndata: ")[1])
    assert result["answer"].endswith("42")
    assert client.post("/chat", json=req).json() == result
    assert client.post("/chat", json=dict(req, question="3+3")).status_code == 409


def test_session_expiry(client):
    assert client.post("/conversation", headers={"Authorization": ""}).status_code == 401
    sessions.lookup(client.sid, "pilot").expires = 0
    assert client.post("/chat", json=body(client, "1+2")).status_code == 409
    assert client.delete("/conversation/" + client.sid).status_code == 200
    assert client.post("/chat", json=body(client, "1+2")).status_code == 404


def test_legacy(client, monkeypatch):
    monkeypatch.setattr(main, "ROUTING", False)
    assert client.post("/conversation").status_code == 409
    assert "pending" not in client.post("/chat", json={"question": "CCTV"}).json()
    assert "pending" not in client.post("/classify", json={"item_text": "CCTV"}).json()


def test_context_is_not_permission(client):
    ask(client, "가상 서버 구입비는 정보보호 투자 항목인가요?")
    p = ask(client, "가상 장부 집계도요?")["pending"][0]
    assert p["kind"] == "context"
    approved = reply(client, p, "예")
    assert approved["pending"][0]["kind"] == "tool"
    assert "매칭 건수" not in approved["answer"]


def test_scope_and_no_context(client):
    assert ask(client, "임차료도요?")["pending"][0]["kind"] == "clarify"
    r = ask(client, "실무교육 참고자료 중 공시 제출 의무는?", filter_preset="official_only")
    assert r["filter_preset"] == "official_only"
    assert all(not c.startswith("CMP-") for c in r["evidence_codes"])


def test_business_boundaries(client):
    ask(client, "외주 계약 공수 산정 방법은 무엇인가요?")
    p = ask(client, "계약서에 수치가 없어요")["pending"][0]
    assert p["kind"] == "context"
    reply(client, p, "아니오")
    r = ask(client, "원본 전표의 대변 금액도 음수입니다")
    assert "대조" in r["answer"] and "단정" in r["answer"]
    assert ask(client, "사내 구매 담당자를 찾아 줘")["action_results"][0]["status"] == "unavailable"


def test_role_clarification(client):
    ask(client, "CPO 공시 기재 방법이 무엇인가요?")
    pending = ask(client, "아니요 지사까지 세 명이에요")["pending"][0]
    assert pending["kind"] == "roles"
    assert "실무자 포함" in reply(client, pending, "실무자 포함")["question"]


def test_multiple_commands_and_expired_tool(client):
    p = ask(client, "부산시 날씨")["pending"][0]
    d = sessions.lookup(client.sid, "pilot").dialogue
    d.pending[p["id"]]["expires"] = 0
    req = body(client, "모의 조회 허용", pending_id=p["id"], choice="모의 조회 허용")
    assert client.post("/chat", json=req).status_code == 409
    assert ask(client, "앞으로 판별만 보여 줘")["action_results"][0]["intent"] == "P"
    assert ask(client, "PC")["trace"]["routing"]["mode"] == "brief"
    assert ask(client, "PC 자세히 설명해 주세요")["trace"]["routing"]["mode"] == "full"


def test_router_diagram(client):
    from graph_diagram import ROUTER_LABELS

    result = ask(client, "6 - 4")
    diagram = result["trace"]["diagrams"]["execution"]
    assert set(main.router_graph.get_graph().nodes) - {"__start__", "__end__"} == set(ROUTER_LABELS)
    assert all(label in diagram for label in ROUTER_LABELS.values())


def test_request_preference_without_control_question(client):
    r = ask(client, "PC", response_mode="brief")
    assert r["trace"]["routing"]["mode"] == "brief"
    assert r["question"] == "PC"
    d = sessions.lookup(client.sid, "pilot").dialogue
    assert d.count == 1 and d.topics == ["PC"]
    r = ask(client, "PMS", response_mode="auto")
    assert r["trace"]["routing"]["mode"] == "full"
    assert sessions.lookup(client.sid, "pilot").dialogue.count == 2
    assert ask(client, "CCTV", response_mode="full")["trace"]["routing"]["mode"] == "full"
    assert client.post("/chat", json=body(client, "PC", response_mode="bad")).status_code == 422


def test_selected_faq_and_subject_choices(client, monkeypatch):
    import routing_graph

    core = "전용회선 구축 관련 자산 또는 임차 비용 모두 정보기술 부문 투자액에 포함되나요?"
    q = "기간통신사업자의 경우, " + core
    ask(client, "PC")
    monkeypatch.setattr(routing_graph, "route_question", lambda *a, **kw: pytest.fail("FAQ must not require model clarification"))
    r = ask(client, q)
    assert r["route"] == "faq" and r["status"] == "done" and not r["pending"]
    assert r["evidence_codes"] == ["EVD-FAQ-2025-Q005"]
    assert "FAQ 원문" in r["answer"] and "선로설비" in r["answer"]
    assert r["trace"]["alternate_subject"]["label"] == "일반 기업"
    for choice in ("기간통신사업자", "일반 기업", "질문 수정"):
        entry = ask(client, core, filter_preset="official_only")["pending"][0]
        assert entry["options"] == ["기간통신사업자", "일반 기업", "질문 수정"]
        result = reply(client, entry, choice, q if choice == "질문 수정" else None)
        assert result["filter_preset"] == "official_only"
        assert result["route"] == "faq" and not result["pending"]
        assert ("사람 확인 필요" in result["answer"]) == (choice == "일반 기업")


@pytest.mark.parametrize("question,first", [
    ("임차료도요?", "서버·전산 장비 관련 비용"),
    ("전용회선도요?", "회선 구축 자산의 IT 투자 포함 여부"),
    ("인건비도요?", "인력 산정 대상"),
    ("그건요?", "IT·정보보호 투자 해당 여부"),
])
def test_clarify_without_faq(client, question, first):
    r = ask(client, question, filter_preset="with_reference")
    p = r["pending"][0]
    assert p["kind"] == "clarify" and p["options"][0] == first
    assert p["options"][-1] == "질문 수정" and len(p["options"]) >= 3
    resolved = reply(client, p, first)
    assert question in resolved["question"] and not resolved["pending"]
    assert resolved["filter_preset"] == "with_reference"
    assert resolved["trace"]["routing"]["reason"] == "user_choice"


def test_rejection_offers_choices(client):
    ask(client, "PC")
    p = ask(client, "유지보수비도요?")["pending"][0]
    options = reply(client, p, "아니오")["pending"][0]
    assert options["options"][-1] == "질문 수정"
    assert "보안 장비 관련 비용" in options["options"]
    result = reply(client, options, "보안 장비 관련 비용")
    assert "PC" not in result["question"]


def test_parameter_selection_needs_separate_consent(client):
    for q, choice in [("날씨", "서울시"), ("환율", "USD"), ("가상 장부 합계", "서버")]:
        item = ask(client, q)["pending"][0]
        assert item["options"][-1] == "질문 수정"
        selected = reply(client, item, choice)
        assert selected["pending"][0]["kind"] == "tool"
        assert selected["action_results"][0]["status"] == "waiting"


def test_edit_last_and_prefilled_question(client):
    p = ask(client, "회선도요?")["pending"][0]
    assert p["options"][-1] == "질문 수정"
    assert reply(client, p, "질문 수정", "27 / 9")["answer"].endswith("3")


def test_nested_execution_views(client):
    from path_view import EDGES

    result = ask(client, "PC")
    view = result["trace"]["diagrams"]["views"][0]
    assert view["nodes"][:4] == ["intent_router", "plan_actions", "execute_actions", "analyze_query"]
    assert "verify_evidence" in view["nodes"] and view["nodes"][-1] == "show_result"
    assert "IT-02-002" in view["judgment"]
    assert all(edge in EDGES for edge in zip(view["nodes"], view["nodes"][1:]))
    result = ask(client, "제출 의무와 파일 누락 여부를 확인해 줘")
    first, second = result["trace"]["diagrams"]["views"]
    assert first["intent"] == "S" and "analyze_query" in first["nodes"]
    assert second["intent"] == "V" and second["nodes"][-1] == "direct"
    assert "analyze_query" not in second["nodes"] and not second["judgment"]
    pending = ask(client, "유지보수비도요?")["trace"]["diagrams"]["views"][0]
    assert pending["nodes"][-1] == "wait" and "retrieval" not in pending["nodes"]
