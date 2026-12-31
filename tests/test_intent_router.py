"""공개 FAQ 및 가상 응답으로 모델·네트워크 없이 라우터를 검사한다."""
import json
from unittest.mock import Mock

import advisor_test_env  # noqa: F401
import httpx
import pytest

import intent_router as router
from faq_match import split_faq
from rag_store import get_store


def output(code, need="independent", intents=None):
    return Mock(return_value=json.dumps(dict(primary=code, intents=intents or [code], context_need=need)))


@pytest.mark.parametrize("code", list("ISMVXDCLWFPUGOA"))
def test_supported_codes(code):
    decision = router.route_question("CCTV", predict=output(code, "missing" if code == "A" else "independent"))
    assert decision.selected.primary == code
    assert decision.rule.primary == "I"
    assert decision.reason == ("agree" if code == "I" else "context" if code == "A" else "model")


def test_history_does_not_force_restore():
    result = router.route_question("신청은 언제 하나요?", "장비 구매 상담", predict=output("S"))
    assert result.selected.context_need == "independent"


@pytest.mark.parametrize("history,expected", [("", "missing"), ("사무실 키오스크 판별", "restore")])
def test_history(history, expected):
    result = router.route_question("임차료도요?", history, predict=output("I", "restore"))
    assert result.model.context_need == "restore"
    assert result.selected.context_need == expected


def test_faq_conflict_and_multiple():
    faq = get_store().index.chunks["EVD-FAQ-2025-Q005"]
    q = split_faq(faq["text"])[0]
    rule, exact = router.legacy_prediction(q)
    assert exact and rule.primary in ("I", "S")
    other = "I" if rule.primary == "S" else "S"
    guarded = router.route_question(q, predict=output(other))
    assert guarded.reason == "exact_faq" and guarded.selected == rule
    multi = router.route_question(q, predict=output(other, intents=[other, "V"]))
    assert multi.reason == "multiple" and multi.selected.intents == (other, "V")


def test_tool_plan_only():
    result = router.route_question("엔화 환율로 30엔을 원화로 환산해 줘", predict=output("F", intents=["F", "C"]))
    assert result.selected.tool_candidates == ("get_fx_rate", "calculate")


@pytest.mark.parametrize("raw", [
    "invalid", "null", output("Z").return_value, output("A").return_value,
    output("I", intents=["S"]).return_value, output("I", intents=["I", "I"]).return_value,
    '{"primary":"C","intents":["C"],"context_need":"independent","approved":true}',
])
def test_invalid(raw):
    result = router.route_question("CCTV", predict=Mock(return_value=raw))
    assert result.reason == "invalid_output" and result.model is None and result.selected == result.rule


@pytest.mark.parametrize("error,reason", [(httpx.ReadTimeout("late"), "timeout"), (httpx.ConnectError("offline"), "unavailable")])
def test_failures(error, reason):
    result = router.route_question("CCTV", predict=Mock(side_effect=error))
    assert result.reason == reason and result.selected == result.rule


def test_disabled(monkeypatch):
    monkeypatch.setattr(router.settings, "USE_LOCAL_LLM", False)
    predictor = Mock()
    monkeypatch.setattr(router, "ollama_predict", predictor)
    assert router.route_question("CCTV").reason == "disabled"
    predictor.assert_not_called()


def test_http_contract(monkeypatch):
    monkeypatch.setattr(router.settings, "USE_LOCAL_LLM", True)
    original = httpx.Client

    def respond(request):
        data = json.loads(request.content)
        assert request.url.path.endswith("/api/chat")
        assert data["stream"] is False and data["format"]["additionalProperties"] is False
        assert json.loads(data["messages"][1]["content"]) == {"question": "CCTV", "context": "기존 주제"}
        assert request.extensions["timeout"]["read"] == 3
        return httpx.Response(200, json={"message": {"content": output("I").return_value}})

    monkeypatch.setattr(httpx, "Client", lambda **kw: original(transport=httpx.MockTransport(respond), **kw))
    assert router.route_question("CCTV", "기존 주제", timeout=3).reason == "agree"


@pytest.mark.parametrize("question,timeout", [(" ", 8), ("CCTV", 0), ("CCTV", float("nan"))])
def test_reject_bad_input(question, timeout):
    predictor = Mock()
    with pytest.raises(ValueError):
        router.route_question(question, timeout=timeout, predict=predictor)
    predictor.assert_not_called()


def test_partial_faq_cannot_override(monkeypatch):
    import graph_rag
    partial = {"intent": "system_info", "route": "faq", "faq": {"faq_question": "제출 시기는?"}}
    monkeypatch.setattr(graph_rag, "analyze_query_node", Mock(return_value=partial))
    result = router.route_question("제출 시기는? 라우터도 투자 항목인가요?", predict=output("I"))
    assert not result.exact_faq and result.selected.primary == "I"
